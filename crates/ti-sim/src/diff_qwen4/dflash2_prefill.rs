use std::collections::BTreeSet;
use ti_format::gguf::GgmlType;
use ti_qwen4::cpu_iq::{matmul_q8_1_r4_packed_ptr, matmul_q8_1_raw_packed_ptr, matmul_q8k_r4_packed_ptr, matmul_q8k_raw_packed_ptr, Qwen4CpuPool};
use ti_qwen4::dflash2::{dequant_row_to_f64, dflash2_build_context_f64, dflash2_forward_f64, encode_df2p_pack, parse_df2p_header, quant_q4_0_matrix, quant_q8_0_matrix, Dflash2Config, Dflash2DraftVocab, Dflash2Dtype, Dflash2Pack, Dflash2VocabMap, DFLASH2_CTX_VOCAB_EXTRA};
use ti_qwen4::moe::{minimax_cpu_take_count, plan_minimax_cpu_prefill_split, plan_sparse_cpu_prefill_offload, uses_q8_1_activation, OwnedCpuMoe, PrefillSplitRates};
use ti_qwen4::quants::{dot_row_q8_k_scalar, f32_to_bf16, quantize_row_q8_1, quantize_row_q8_k, BlockQ8K, BlockQ8_1, QK2_0, QK4_NL, QK8_1, QK_K};
use ti_qwen4::repack_r4::{matmul_iq1_m_r4_scalar, matmul_iq2_s_r4_scalar, matmul_iq2_xs_r4_scalar, matmul_iq2_xxs_r4_scalar, matmul_iq3_s_r4_scalar, matmul_iq3_xxs_r4_scalar, matmul_iq4_nl_r4_scalar, matmul_iq4_xs_r4_scalar, matmul_q2_0_r4_scalar, r4_matrix_bytes, repack_matrix_to_r4, BlockIq1MR4, BlockIq2SR4, BlockIq2XsR4, BlockIq2XxsR4, BlockIq3SR4, BlockIq3XxsR4, BlockIq4NlR4, BlockIq4XsR4, BlockQ20R4};
use crate::harness::{
    check_close_f64, check_invariant, par_join, phys_cores, sim_threads, try_par_map_indexed,
    with_pinned_pool, SimFailure, SimRng,
};
use crate::oracle_quants::independent_dequant_f64;
use super::quants_r4::{dot_f64_q8_1, dot_f64_q8k, make_quant_matrix};
use super::SUITE;

fn encode_dflash2_synth_tensor(
    rng: &mut SimRng,
    dtype: Dflash2Dtype,
    rows: usize,
    cols: usize,
    scale: f32,
    unit_center: bool,
) -> Vec<u8> {
    let n = rows * cols;
    let mut vals = Vec::with_capacity(n);
    for _ in 0..n {
        let v = if unit_center {
            1.0 + rng.signed_f32(scale)
        } else {
            rng.signed_f32(scale)
        };
        vals.push(v);
    }
    match dtype {
        Dflash2Dtype::F32 => {
            let mut out = Vec::with_capacity(n * 4);
            for v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
        Dflash2Dtype::Bf16 => {
            let mut out = Vec::with_capacity(n * 2);
            for v in vals {
                out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            out
        }
        Dflash2Dtype::Q8_0 => quant_q8_0_matrix(&vals, rows, cols),
        Dflash2Dtype::Q4_0 => quant_q4_0_matrix(&vals, rows, cols),
    }
}

fn build_mini_dflash2_pack(
    rng: &mut SimRng,
    mat_dt: Dflash2Dtype,
    cb_dt: Dflash2Dtype,
    causal: bool,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rope_theta: f64,
) -> Result<(Dflash2Config, Vec<u8>, Vec<(String, Vec<u8>)>), String> {
    let cfg = Dflash2Config {
        hidden: 32,
        layers: 2,
        heads,
        kv_heads,
        head_dim,
        inter: 64,
        window: 16,
        rope_theta,
        eps: 1e-6,
        block: 8,
        conv_group: 8,
        conv_kernel: 2,
        mask_token: 47,
        rank: 256,
        top_k: 16,
        taps: vec![1, 3],
        vocab: 48,
        causal,
        source: Some("ti-sim-mini".to_string()),
    };
    let n = cfg.hidden;
    let q_dim = cfg.heads * cfg.head_dim;
    let kv_dim = cfg.kv_heads * cfg.head_dim;
    let conv_proj_r = cfg.conv_proj_rows();
    let conv_base_r = 2 * cfg.conv_kernel;

    let mut owned: Vec<(String, Dflash2Dtype, usize, usize, Vec<u8>)> = Vec::new();
    let mut push_t = |name: String, dt: Dflash2Dtype, r: usize, c: usize, sc: f32, unit: bool| {
        let data = encode_dflash2_synth_tensor(rng, dt, r, c, sc, unit);
        owned.push((name, dt, r, c, data));
    };

    push_t("fc.weight".to_string(), mat_dt, n, cfg.tap_dim(), 0.25, false);
    push_t("hidden_norm.weight".to_string(), Dflash2Dtype::F32, n, 1, 0.1, true);
    push_t("norm.weight".to_string(), Dflash2Dtype::F32, n, 1, 0.1, true);
    for l in 0..cfg.layers {
        let p = format!("layers.{l}.");
        push_t(format!("{p}self_attn.q_proj.weight"), mat_dt, q_dim, n, 0.2, false);
        push_t(format!("{p}self_attn.k_proj.weight"), mat_dt, kv_dim, n, 0.2, false);
        push_t(format!("{p}self_attn.v_proj.weight"), mat_dt, kv_dim, n, 0.2, false);
        push_t(format!("{p}self_attn.o_proj.weight"), mat_dt, n, q_dim, 0.2, false);
        push_t(format!("{p}self_attn.q_norm.weight"), Dflash2Dtype::F32, cfg.head_dim, 1, 0.1, true);
        push_t(format!("{p}self_attn.k_norm.weight"), Dflash2Dtype::F32, cfg.head_dim, 1, 0.1, true);
        push_t(format!("{p}mlp.gate_proj.weight"), mat_dt, cfg.inter, n, 0.2, false);
        push_t(format!("{p}mlp.up_proj.weight"), mat_dt, cfg.inter, n, 0.2, false);
        push_t(format!("{p}mlp.down_proj.weight"), mat_dt, n, cfg.inter, 0.2, false);
        push_t(
            format!("{p}attention_conv.kernel_projection.weight"),
            mat_dt,
            conv_proj_r,
            n,
            0.15,
            false,
        );
        push_t(
            format!("{p}attention_conv.base_kernel"),
            Dflash2Dtype::F32,
            conv_base_r,
            n,
            0.15,
            false,
        );
        push_t(
            format!("{p}mlp_conv.kernel_projection.weight"),
            mat_dt,
            conv_proj_r,
            n,
            0.15,
            false,
        );
        push_t(
            format!("{p}mlp_conv.base_kernel"),
            Dflash2Dtype::F32,
            conv_base_r,
            n,
            0.15,
            false,
        );
        push_t(format!("{p}input_layernorm.weight"), Dflash2Dtype::F32, n, 1, 0.1, true);
        push_t(
            format!("{p}post_attention_layernorm.weight"),
            Dflash2Dtype::F32,
            n,
            1,
            0.1,
            true,
        );
    }
    push_t(
        "candidate_selector.hidden_projection.weight".to_string(),
        mat_dt,
        cfg.rank,
        n,
        0.25,
        false,
    );
    push_t(
        "candidate_selector.predecessor_codebook".to_string(),
        cb_dt,
        cfg.vocab,
        cfg.rank,
        0.3,
        false,
    );
    push_t(
        "candidate_selector.successor_codebook".to_string(),
        cb_dt,
        cfg.vocab,
        cfg.rank,
        0.3,
        false,
    );

    let refs: Vec<(&str, Dflash2Dtype, usize, usize, &[u8])> = owned
        .iter()
        .map(|(name, dt, r, c, b)| (name.as_str(), *dt, *r, *c, b.as_slice()))
        .collect();
    let encoded = encode_df2p_pack(&cfg, &refs)?;
    let expected: Vec<(String, Vec<u8>)> = owned
        .into_iter()
        .map(|(name, _, _, _, b)| (name, b))
        .collect();
    Ok((cfg, encoded, expected))
}

pub(super) fn run_wave13_pure(
    seed: u64,
    is_heavy: bool,
) -> Result<(u64, Option<SimRng>), SimFailure> {
    let scenario = "wave13_q8_1_m1_to_m8_dep_dag_and_dflash2_oracle";
    let mut rng = SimRng::new(seed ^ 0x4100_0009);
    let mut checks = 0u64;

    let n_rows = 8usize;
    let k_cols = 640usize;
    let nb_q8 = k_cols / QK8_1;
    for (ti, &ty) in [GgmlType::IQ4_NL, GgmlType::Q2_0].iter().enumerate() {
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
            let mut out_vnni = vec![0.0f32; m * n_rows];
            let mut out_sca = vec![0.0f32; m * n_rows];
            let mut out_raw = vec![0.0f32; m * n_rows];
            matmul_q8_1_r4_packed_ptr(
                ty,
                r4.as_ptr(),
                k_cols,
                0,
                n_rows,
                y_packed.as_ptr(),
                m,
                out_vnni.as_mut_ptr(),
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
                    out_sca.as_mut_ptr(),
                    n_rows,
                ),
                GgmlType::Q2_0 => matmul_q2_0_r4_scalar(
                    r4.as_ptr() as *const BlockQ20R4,
                    k_cols / QK2_0,
                    0,
                    n_rows,
                    y_packed.as_ptr(),
                    m,
                    out_sca.as_mut_ptr(),
                    n_rows,
                ),
                _ => unreachable!(),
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
                        ((ti << 12) | (m << 8) | idx) as u64,
                        &format!("{ty:?} ff=640 M={m} R4-AVX512 vs R4-scalar"),
                        out_vnni[idx] as f64,
                        out_sca[idx] as f64,
                        tol,
                        1e-4,
                    )?;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((ti << 12) | (m << 8) | idx) as u64,
                        &format!("{ty:?} ff=640 M={m} R4-AVX512 vs raw"),
                        out_vnni[idx] as f64,
                        out_raw[idx] as f64,
                        tol,
                        1e-4,
                    )?;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((ti << 12) | (m << 8) | idx) as u64,
                        &format!("{ty:?} ff=640 M={m} R4-AVX512 vs f64 oracle"),
                        out_vnni[idx] as f64,
                        exp,
                        tol,
                        1e-4,
                    )?;
                }
            }
            checks += 1;
        }
    }

    let dtype_pairs = [
        (Dflash2Dtype::Q4_0, Dflash2Dtype::Q4_0),
        (Dflash2Dtype::Q8_0, Dflash2Dtype::Bf16),
        (Dflash2Dtype::F32, Dflash2Dtype::F32),
    ];
    for (pi, &(mat_dt, cb_dt)) in dtype_pairs.iter().enumerate() {
        let (cfg, encoded, expected_tensors) =
            build_mini_dflash2_pack(&mut rng, mat_dt, cb_dt, false, 4, 2, 8, 10_000.0)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, (100 + pi) as u64, "encode_df2p_pack", e))?;
        let hdr = parse_df2p_header(&encoded)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, (100 + pi) as u64, "parse_df2p_header", e))?;
        let pack = Dflash2Pack::from_bytes(&encoded)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, (100 + pi) as u64, "Dflash2Pack::from_bytes", e))?;

        let all_aligned = hdr.data_offset % 4096 == 0
            && hdr.tensors.iter().all(|t| t.offset % 256 == 0)
            && hdr.layout.matrix_dtype == mat_dt
            && hdr.layout.codebook_dtype == cb_dt
            && hdr.layout.fc.tiled_on_gpu == matches!(mat_dt, Dflash2Dtype::Q4_0 | Dflash2Dtype::Q8_0)
            && !hdr.layout.sel_pred_cb.tiled_on_gpu
            && !hdr.layout.sel_succ_cb.tiled_on_gpu;
        let bytes_match = expected_tensors.iter().all(|(name, exp_b)| {
            pack.tensor_bytes(name)
                .is_ok_and(|(_, got_b)| got_b == exp_b.as_slice())
        });
        check_invariant(
            SUITE,
            scenario,
            seed,
            (100 + pi) as u64,
            hdr.cfg == cfg
                && hdr.tensors.len() == expected_tensors.len()
                && all_aligned
                && bytes_match,
            "DF2P encode/parse/from_bytes roundtrip preserves config, alignment, tiled flags, and bit-exact tensors",
            || format!("pi={pi} aligned={all_aligned} bytes_match={bytes_match}"),
        )?;
        checks += 1;

        if pi == 0 {
            let mut bad_magic = encoded.clone();
            bad_magic[0] = b'X';
            let mut bad_ver = encoded.clone();
            bad_ver[4..8].copy_from_slice(&99u32.to_le_bytes());
            let truncated = &encoded[..encoded.len() - 1];
            check_invariant(
                SUITE,
                scenario,
                seed,
                110,
                parse_df2p_header(&bad_magic).is_err()
                    && parse_df2p_header(&bad_ver).is_err()
                    && Dflash2Pack::from_bytes(truncated).is_err()
                    && parse_df2p_header(&encoded[..8]).is_err(),
                "DF2P parser rejects bad magic, bad version, truncated payload, and short header",
                || "malformed DF2P unexpectedly accepted".to_string(),
            )?;
            checks += 1;
        }

        let n_ctx = 6usize;
        let taps: Vec<f64> = (0..n_ctx * cfg.tap_dim())
            .map(|_| rng.signed_f32(0.5) as f64)
            .collect();
        let ctx = dflash2_build_context_f64(&pack, &taps, n_ctx)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, (120 + pi) as u64, "dflash2_build_context_f64", e))?;
        let ctx_ok = ctx.n_ctx == n_ctx
            && ctx.kc.len() == cfg.layers
            && ctx.vc.len() == cfg.layers
            && ctx.kc.iter().all(|v| v.len() == n_ctx * cfg.kv_heads * cfg.head_dim && v.iter().all(|x| x.is_finite()))
            && ctx.vc.iter().all(|v| v.len() == n_ctx * cfg.kv_heads * cfg.head_dim && v.iter().all(|x| x.is_finite()));

        let emb_table: Vec<Vec<f64>> = (0..cfg.vocab)
            .map(|_| (0..cfg.hidden).map(|_| rng.signed_f32(0.4) as f64).collect())
            .collect();
        let lm_head: Vec<Vec<f64>> = (0..cfg.vocab)
            .map(|_| (0..cfg.hidden).map(|_| rng.signed_f32(0.25) as f64).collect())
            .collect();
        let anchor_tok = rng.next_usize(cfg.vocab - 1) as i32;
        let dv: Vec<i32> = (0..24).map(|i| ((i * 2) % cfg.vocab) as i32).collect();
        let mut dv_bytes = Vec::with_capacity(dv.len() * 4);
        for &id in &dv {
            dv_bytes.extend_from_slice(&id.to_le_bytes());
        }
        let dv_parsed = Dflash2DraftVocab::from_bytes(&dv_bytes, cfg.vocab)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, (121 + pi) as u64, "Dflash2DraftVocab::from_bytes", e))?;
        let mut bad_dv = dv_bytes.clone();
        bad_dv[0..4].copy_from_slice(&(cfg.vocab as i32).to_le_bytes());
        let dv_guards_ok = dv_parsed.ids == dv
            && Dflash2DraftVocab::from_bytes(&bad_dv, cfg.vocab).is_err()
            && Dflash2DraftVocab::from_bytes(&[1, 2, 3], cfg.vocab).is_err()
            && Dflash2DraftVocab::from_bytes(&[], cfg.vocab).is_err();

        let full_logits_fn = |h: &[f64]| -> Vec<f64> {
            lm_head
                .iter()
                .map(|row| row.iter().zip(h.iter()).map(|(a, b)| a * b).sum())
                .collect()
        };
        let pruned_logits_fn = |h: &[f64]| -> Vec<f64> {
            dv.iter()
                .map(|&tid| lm_head[tid as usize].iter().zip(h.iter()).map(|(a, b)| a * b).sum())
                .collect()
        };

        let out_full_a = dflash2_forward_f64(
            &pack,
            &ctx,
            n_ctx,
            anchor_tok,
            cfg.block,
            |tid| emb_table[tid as usize].clone(),
            full_logits_fn,
            None,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, (122 + pi) as u64, "dflash2_forward_f64 full a", e))?;
        let out_full_b = dflash2_forward_f64(
            &pack,
            &ctx,
            n_ctx,
            anchor_tok,
            cfg.block,
            |tid| emb_table[tid as usize].clone(),
            full_logits_fn,
            None,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, (123 + pi) as u64, "dflash2_forward_f64 full b", e))?;
        let out_pruned_short = dflash2_forward_f64(
            &pack,
            &ctx,
            n_ctx,
            anchor_tok,
            cfg.block,
            |tid| emb_table[tid as usize].clone(),
            pruned_logits_fn,
            Some(&dv),
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, (124 + pi) as u64, "dflash2_forward_f64 pruned short", e))?;
        let out_pruned_full = dflash2_forward_f64(
            &pack,
            &ctx,
            n_ctx,
            anchor_tok,
            cfg.block,
            |tid| emb_table[tid as usize].clone(),
            full_logits_fn,
            Some(&dv),
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, (125 + pi) as u64, "dflash2_forward_f64 pruned full", e))?;

        let det_ok = out_full_a.path == out_full_b.path
            && out_full_a.top1 == out_full_b.top1
            && out_full_a.probs == out_full_b.probs
            && out_full_a.final_hidden == out_full_b.final_hidden;
        let pruned_ok = out_pruned_short.path == out_pruned_full.path
            && out_pruned_short.top1 == out_pruned_full.top1
            && out_pruned_short.probs == out_pruned_full.probs
            && out_pruned_short.path.len() == cfg.block - 1
            && out_pruned_short.path.iter().all(|t| dv.contains(t))
            && out_pruned_short.probs.iter().all(|&p| p.is_finite() && p > 0.0 && p <= 1.0);

        let lay = pack.layout();
        let hp_raw = pack.slice_ref(lay.sel_hidden_proj);
        let hp_rb = lay.sel_hidden_proj.dtype.row_bytes(cfg.hidden).unwrap();
        let pred_raw = pack.slice_ref(lay.sel_pred_cb);
        let pred_rb = lay.sel_pred_cb.dtype.row_bytes(cfg.rank).unwrap();
        let succ_raw = pack.slice_ref(lay.sel_succ_cb);
        let succ_rb = lay.sel_succ_cb.dtype.row_bytes(cfg.rank).unwrap();
        let mut hp_row_buf = vec![0.0f64; cfg.hidden];
        let mut a_buf = vec![0.0f64; cfg.rank];
        let mut b_buf = vec![0.0f64; cfg.rank];
        let mut ref_pred = anchor_tok;
        let mut bil_match = true;
        for step_i in 0..(cfg.block - 1) {
            let h_i = &out_full_a.final_hidden[(step_i + 1) * cfg.hidden..(step_i + 2) * cfg.hidden];
            let mut pairs: Vec<(i32, f64)> = full_logits_fn(h_i)
                .into_iter()
                .enumerate()
                .map(|(tid, v)| (tid as i32, v))
                .collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            pairs.truncate(cfg.top_k);
            if pairs[0].0 != out_full_a.top1[step_i] {
                bil_match = false;
                break;
            }
            let pr = ref_pred as usize;
            dequant_row_to_f64(
                lay.sel_pred_cb.dtype,
                &pred_raw[pr * pred_rb..(pr + 1) * pred_rb],
                cfg.rank,
                &mut a_buf,
            );
            let mut q_sel = vec![0.0f64; cfg.rank];
            for r in 0..cfg.rank {
                dequant_row_to_f64(
                    lay.sel_hidden_proj.dtype,
                    &hp_raw[r * hp_rb..(r + 1) * hp_rb],
                    cfg.hidden,
                    &mut hp_row_buf,
                );
                let mut proj = 0.0f64;
                for c in 0..cfg.hidden {
                    proj += hp_row_buf[c] * h_i[c];
                }
                q_sel[r] = a_buf[r] * proj;
            }
            let mut best_tid = pairs[0].0;
            let mut best_s = f64::NEG_INFINITY;
            let mut scores = Vec::with_capacity(pairs.len());
            for &(tid, unary) in &pairs {
                let sr = tid as usize;
                dequant_row_to_f64(
                    lay.sel_succ_cb.dtype,
                    &succ_raw[sr * succ_rb..(sr + 1) * succ_rb],
                    cfg.rank,
                    &mut b_buf,
                );
                let bil: f64 = b_buf.iter().zip(q_sel.iter()).map(|(x, y)| x * y).sum();
                let sc = unary + bil;
                scores.push(sc);
                if sc > best_s {
                    best_s = sc;
                    best_tid = tid;
                }
            }
            let z: f64 = scores.iter().map(|&sc| (sc - best_s).exp()).sum();
            let exp_prob = 1.0 / z;
            if best_tid != out_full_a.path[step_i] || (exp_prob - out_full_a.probs[step_i]).abs() > 1e-12 {
                bil_match = false;
                break;
            }
            ref_pred = best_tid;
        }

        check_invariant(
            SUITE,
            scenario,
            seed,
            (130 + pi) as u64,
            ctx_ok && dv_guards_ok && det_ok && pruned_ok && bil_match,
            "dflash2_build_context_f64 and dflash2_forward_f64 match independent rank-256 bilinear top-16 oracle across full and pruned draft vocab",
            || format!("pi={pi} ctx={ctx_ok} dv={dv_guards_ok} det={det_ok} pruned={pruned_ok} bil={bil_match}"),
        )?;
        checks += 1;
    }

    if !is_heavy {
        return Ok((checks, None));
    }

    Ok((checks, Some(rng)))
}

struct Wave13CfgPrep {
    ci: usize,
    d: usize,
    ff: usize,
    g_ty: GgmlType,
    u_ty: GgmlType,
    d_ty: GgmlType,
    g_buf: Vec<u8>,
    u_buf: Vec<u8>,
    d_buf: Vec<u8>,
    moe_r4: OwnedCpuMoe,
    batches: Vec<(usize, Vec<f32>, Vec<(usize, usize, f32)>)>,
}

struct Wave13SeedPrep {
    seed: u64,
    cfgs: Vec<Wave13CfgPrep>,
}

struct Wave13CfgVerify {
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
    batch_outs: Vec<(Vec<f32>, Vec<Vec<f32>>)>,
}

struct Wave13SeedVerify {
    seed: u64,
    cfgs: Vec<Wave13CfgVerify>,
}

fn prepare_wave13_moe_seed(seed: u64, mut rng: SimRng) -> Result<Wave13SeedPrep, SimFailure> {
    let scenario = "wave13_q8_1_m1_to_m8_dep_dag_and_dflash2_oracle";
    let moe_cfgs = [
        (256usize, 640usize, 4usize, GgmlType::IQ2_S, GgmlType::IQ3_S, GgmlType::Q2_0),
        (256, 640, 4, GgmlType::IQ3_XXS, GgmlType::IQ4_XS, GgmlType::IQ4_NL),
    ];
    let mut cfgs = Vec::with_capacity(moe_cfgs.len());
    for (ci, &(d, ff, n_exp, g_ty, u_ty, d_ty)) in moe_cfgs.iter().enumerate() {
        let g_buf = make_quant_matrix(&mut rng, g_ty, n_exp * ff, d);
        let u_buf = make_quant_matrix(&mut rng, u_ty, n_exp * ff, d);
        let d_buf = make_quant_matrix(&mut rng, d_ty, n_exp * d, ff);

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
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, (200 + ci) as u64, "new_synthetic_layer dep_dag", e))?;

        let mut batches = Vec::with_capacity(5);
        for &nt in &[2usize, 3, 4, 5, 8] {
            let x_batch: Vec<f32> = (0..nt * d).map(|_| rng.signed_f32(0.4)).collect();
            let mut jobs = Vec::with_capacity(nt * 2);
            for t in 0..nt {
                if nt == 4 && t == 2 {
                    continue;
                }
                let e0 = 0usize;
                let e1 = 1 + ((t + (seed as usize)) % (n_exp - 1));
                jobs.push((t, e0, 0.65f32));
                jobs.push((t, e1, 0.35f32));
            }
            batches.push((nt, x_batch, jobs));
        }
        cfgs.push(Wave13CfgPrep {
            ci,
            d,
            ff,
            g_ty,
            u_ty,
            d_ty,
            g_buf,
            u_buf,
            d_buf,
            moe_r4,
            batches,
        });
    }
    Ok(Wave13SeedPrep { seed, cfgs })
}

fn eval_wave13_moe_pool(
    preps: Vec<Wave13SeedPrep>,
    pool: &Qwen4CpuPool,
) -> Vec<Wave13SeedVerify> {
    let mut verified = Vec::with_capacity(preps.len());
    for sp in preps {
        let mut cfgs = Vec::with_capacity(sp.cfgs.len());
        for mut cp in sp.cfgs {
            let mut batch_outs = Vec::with_capacity(cp.batches.len());
            for &(nt, ref x_batch, ref jobs) in &cp.batches {
                let mut out_batch = vec![99.0f32; nt * cp.d];
                cp.moe_r4
                    .dispatch
                    .eval_layer_batch(pool, 0, x_batch, nt, jobs, &mut out_batch);
                let mut out_m1s = Vec::with_capacity(nt);
                for t in 0..nt {
                    let tok_jobs: Vec<(usize, f32)> = jobs
                        .iter()
                        .filter(|&&(jt, _, _)| jt == t)
                        .map(|&(_, e, w)| (e, w))
                        .collect();
                    let mut out_m1 = vec![0.0f32; cp.d];
                    if !tok_jobs.is_empty() {
                        cp.moe_r4.dispatch.eval_layer_decode(
                            pool,
                            0,
                            &x_batch[t * cp.d..(t + 1) * cp.d],
                            &tok_jobs,
                            &mut out_m1,
                        );
                    }
                    out_m1s.push(out_m1);
                }
                batch_outs.push((out_batch, out_m1s));
            }
            drop(cp.moe_r4);
            cfgs.push(Wave13CfgVerify {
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
        verified.push(Wave13SeedVerify { seed: sp.seed, cfgs });
    }
    verified
}

fn verify_wave13_moe_seed(sp: &Wave13SeedVerify) -> Result<u64, SimFailure> {
    let scenario = "wave13_q8_1_m1_to_m8_dep_dag_and_dflash2_oracle";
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

        for (&(nt, ref x_batch, ref jobs), &(ref out_batch, ref out_m1s)) in
            cp.batches.iter().zip(cp.batch_outs.iter())
        {
            for t in 0..nt {
                let out_m1 = &out_m1s[t];
                let mut cached_ties: Option<Vec<(usize, Vec<(usize, f64)>)>> = None;
                for r in 0..d {
                    let got = out_batch[t * d + r] as f64;
                    let exp = out_m1[r] as f64;
                    if got.is_finite() && exp.is_finite() && (got - exp).abs() <= 2e-4 + 1e-4 * exp.abs() {
                        continue;
                    }
                    if cached_ties.is_none() {
                        let tok_jobs: Vec<(usize, f32)> = jobs
                            .iter()
                            .filter(|&&(jt, _, _)| jt == t)
                            .map(|&(_, e, w)| (e, w))
                            .collect();
                        let mut x_q8 = vec![BlockQ8K::default(); d / QK_K];
                        quantize_row_q8_k(&x_batch[t * d..(t + 1) * d], &mut x_q8);
                        let mut per_exp = Vec::new();
                        let mut mid_f32 = vec![0.0f32; ff];
                        for &(eid, wt) in &tok_jobs {
                            let g_exp = &cp.g_buf[eid * g_mat..(eid + 1) * g_mat];
                            let u_exp = &cp.u_buf[eid * u_mat..(eid + 1) * u_mat];
                            for k in 0..ff {
                                let gv = dot_row_q8_k_scalar(g_ty, &g_exp[k * g_rb..(k + 1) * g_rb], &x_q8);
                                let uv = dot_row_q8_k_scalar(u_ty, &u_exp[k * u_rb..(k + 1) * u_rb], &x_q8);
                                mid_f32[k] = (gv / (1.0f32 + (-gv).exp())) * uv;
                            }
                            let mut mid_q8 = vec![BlockQ8_1::default(); ff / QK8_1];
                            quantize_row_q8_1(&mid_f32, &mut mid_q8);
                            let mut ties = Vec::new();
                            for k in 0..ff {
                                let bd = mid_q8[k / QK8_1].d as f64;
                                if bd > 0.0 {
                                    let frac = ((mid_f32[k] as f64) / bd).fract().abs();
                                    if (frac - 0.5).abs() < 2e-2 {
                                        ties.push((k, (wt as f64).abs() * bd));
                                    }
                                }
                            }
                            if !ties.is_empty() {
                                per_exp.push((eid, ties));
                            }
                        }
                        cached_ties = Some(per_exp);
                    }
                    let mut tie_slack = 0.0f64;
                    if let Some(ref per_exp) = cached_ties {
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
                        ((ci << 14) | (nt << 10) | (t << 8) | r) as u64,
                        &format!("DepExpert DAG T={nt} cfg{ci} ({g_ty:?}/{u_ty:?}/{d_ty:?}) tok={t} vs M=1"),
                        got,
                        exp,
                        2e-4 + tie_slack,
                        1e-4,
                    )?;
                }
            }
            checks += 1;
        }
    }

    Ok(checks)
}

pub(super) fn run_wave13_moe_batch(jobs: Vec<(u64, SimRng)>) -> Result<u64, SimFailure> {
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

    let mut cur_preps: Vec<Wave13SeedPrep> =
        try_par_map_indexed(chunks[0].len(), sim_threads(), |i| {
            prepare_wave13_moe_seed(chunks[0][i].0, chunks[0][i].1.clone())
        })?;
    let mut prev_done: Option<Vec<Wave13SeedVerify>> = None;
    let mut total_checks = 0u64;

    for ci in 0..chunks.len() {
        let next_chunk = chunks.get(ci + 1);
        let prev_to_verify = prev_done.take();
        let cur_batch = std::mem::take(&mut cur_preps);
        let (cur_verified, (prev_checks, next_preps_res)) = par_join(
            || {
                with_pinned_pool(pool_nt, || {
                    let pool = Qwen4CpuPool::new(pool_nt);
                    eval_wave13_moe_pool(cur_batch, &pool)
                })
            },
            || {
                let prev_res = if let Some(p_ver) = prev_to_verify {
                    try_par_map_indexed(p_ver.len(), sim_threads(), |i| {
                        verify_wave13_moe_seed(&p_ver[i])
                    })
                    .map(|v| v.into_iter().sum::<u64>())
                } else {
                    Ok(0u64)
                };
                let next_res = if let Some(nc) = next_chunk {
                    try_par_map_indexed(nc.len(), sim_threads(), |i| {
                        prepare_wave13_moe_seed(nc[i].0, nc[i].1.clone())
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
            verify_wave13_moe_seed(&p_ver[i])
        })?;
        total_checks += verified.into_iter().sum::<u64>();
    }

    Ok(total_checks)
}

pub(super) fn run_wave14_pure(
    seed: u64,
    is_heavy: bool,
) -> Result<(u64, Option<SimRng>), SimFailure> {
    let scenario = "wave14_dflash2_causal_vocabmap_r4_m3_m6_minimax_and_router_q4";
    let mut rng = SimRng::new(seed ^ 0x4100_0014);
    let mut checks = 0u64;

    let (cfg_c, enc_c, exp_c) = build_mini_dflash2_pack(
        &mut rng,
        Dflash2Dtype::Q4_0,
        Dflash2Dtype::Q4_0,
        true,
        8,
        1,
        4,
        10_000_000.0,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "encode causal DF2P", e))?;
    let hdr_c = parse_df2p_header(&enc_c)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "parse causal DF2P", e))?;
    let pack_c = Dflash2Pack::from_bytes(&enc_c)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "load causal DF2P", e))?;
    let mut cfg_nc = cfg_c.clone();
    cfg_nc.causal = false;
    let refs_nc: Vec<(&str, Dflash2Dtype, usize, usize, &[u8])> = hdr_c
        .tensors
        .iter()
        .zip(exp_c.iter())
        .map(|(t, (_, b))| (t.name.as_str(), t.dtype, t.rows, t.cols, b.as_slice()))
        .collect();
    let enc_nc = encode_df2p_pack(&cfg_nc, &refs_nc)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "encode non-causal mirror", e))?;
    let pack_nc = Dflash2Pack::from_bytes(&enc_nc)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "load non-causal mirror", e))?;

    let mut bad_causal_hdr = enc_c.clone();
    let hdr_str = String::from_utf8_lossy(&enc_c[12..hdr_c.data_offset as usize]).into_owned();
    let bad_str = hdr_str.replace("cfg causal 1", "cfg causal 2");
    if bad_str.len() == hdr_str.len() {
        bad_causal_hdr[12..hdr_c.data_offset as usize].copy_from_slice(bad_str.as_bytes());
    }
    let bad_causal_err = parse_df2p_header(&bad_causal_hdr).is_err();

    let n_ctx = 5usize;
    let taps: Vec<f64> = (0..n_ctx * cfg_c.tap_dim())
        .map(|_| rng.signed_f32(0.5) as f64)
        .collect();
    let ctx_c = dflash2_build_context_f64(&pack_c, &taps, n_ctx)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "build causal ctx", e))?;
    let ctx_nc = dflash2_build_context_f64(&pack_nc, &taps, n_ctx)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 7, "build non-causal ctx", e))?;
    let emb_table: Vec<Vec<f64>> = (0..cfg_c.vocab)
        .map(|_| (0..cfg_c.hidden).map(|_| rng.signed_f32(0.4) as f64).collect())
        .collect();
    let lm_head: Vec<Vec<f64>> = (0..cfg_c.vocab)
        .map(|_| (0..cfg_c.hidden).map(|_| rng.signed_f32(0.25) as f64).collect())
        .collect();
    let anchor_tok = rng.next_usize(cfg_c.vocab - 1) as i32;
    let logits_fn = |h: &[f64]| -> Vec<f64> {
        lm_head
            .iter()
            .map(|row| row.iter().zip(h.iter()).map(|(a, b)| a * b).sum())
            .collect()
    };

    let c_b4 = dflash2_forward_f64(
        &pack_c,
        &ctx_c,
        n_ctx,
        anchor_tok,
        4,
        |tid| emb_table[tid as usize].clone(),
        logits_fn,
        None,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "causal b4", e))?;
    let c_b8 = dflash2_forward_f64(
        &pack_c,
        &ctx_c,
        n_ctx,
        anchor_tok,
        8,
        |tid| emb_table[tid as usize].clone(),
        logits_fn,
        None,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "causal b8", e))?;
    let nc_b4 = dflash2_forward_f64(
        &pack_nc,
        &ctx_nc,
        n_ctx,
        anchor_tok,
        4,
        |tid| emb_table[tid as usize].clone(),
        logits_fn,
        None,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "non-causal b4", e))?;
    let nc_b8 = dflash2_forward_f64(
        &pack_nc,
        &ctx_nc,
        n_ctx,
        anchor_tok,
        8,
        |tid| emb_table[tid as usize].clone(),
        logits_fn,
        None,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 11, "non-causal b8", e))?;

    let prefix_elems = 4 * cfg_c.hidden;
    let causal_prefix_exact = c_b4.final_hidden[..prefix_elems]
        .iter()
        .zip(c_b8.final_hidden[..prefix_elems].iter())
        .all(|(a, b)| (a - b).abs() <= 1e-12)
        && c_b4.path[..3] == c_b8.path[..3]
        && c_b4.top1[..3] == c_b8.top1[..3]
        && c_b4.probs[..3]
            .iter()
            .zip(c_b8.probs[..3].iter())
            .all(|(a, b)| (a - b).abs() <= 1e-12);
    let bidir_diff = nc_b4.final_hidden[..prefix_elems]
        .iter()
        .zip(nc_b8.final_hidden[..prefix_elems].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    check_invariant(
        SUITE,
        scenario,
        seed,
        12,
        hdr_c.cfg == cfg_c
            && hdr_c.cfg.causal
            && !pack_nc.cfg().causal
            && bad_causal_err
            && causal_prefix_exact
            && bidir_diff > 1e-6,
        "DF2P causal=true (8:1 GQA, rope_theta=1e7) enforces strict causal prefix invariance while causal=false attends bidirectionally",
        || {
            format!(
                "causal={} bad_err={bad_causal_err} prefix_exact={causal_prefix_exact} bidir_diff={bidir_diff:.3e}",
                hdr_c.cfg.causal
            )
        },
    )?;
    checks += 1;

    let vm_vocab = 4096usize;
    let vm_extra = 16usize;
    let base_ids: Vec<i32> = (0..32).map(|i| (i * 5) as i32).collect();
    let mut vmap = Dflash2VocabMap::new(&base_ids, vm_vocab, vm_extra);
    let init_dirty = vmap.take_dirty_range();
    let second_dirty = vmap.take_dirty_range();
    let mut base_set: BTreeSet<i32> = base_ids.iter().copied().collect();
    let mut dyn_ring: Vec<i32> = vec![-1; vm_extra];
    let mut cursor = 0usize;
    let mut dyn_len = 0usize;
    let mut vmap_ok = DFLASH2_CTX_VOCAB_EXTRA == 1024
        && vmap.base_len() == base_ids.len()
        && vmap.total_cap() == base_ids.len() + vm_extra
        && vmap.active_len() == base_ids.len()
        && init_dirty == Some((0, base_ids.len() + vm_extra))
        && second_dirty.is_none();

    for round in 0..8usize {
        let mut batch = Vec::with_capacity(10);
        for _ in 0..8 {
            batch.push(rng.range_i32(0, vm_vocab as i32 - 1));
        }
        batch.push(-1);
        batch.push(vm_vocab as i32 + round as i32);
        let mut exp_added = 0usize;
        let mut exp_lo = usize::MAX;
        let mut exp_hi = 0usize;
        for &tok in &batch {
            if tok < 0 || (tok as usize) >= vm_vocab {
                continue;
            }
            if base_set.contains(&tok) || dyn_ring.contains(&tok) {
                continue;
            }
            let slot = base_ids.len() + cursor;
            dyn_ring[cursor] = tok;
            cursor = (cursor + 1) % vm_extra;
            if dyn_len < vm_extra {
                dyn_len += 1;
            }
            exp_lo = exp_lo.min(slot);
            exp_hi = exp_hi.max(slot + 1);
            exp_added += 1;
        }
        let got_added = vmap.observe_tokens(&batch);
        let got_dirty = vmap.take_dirty_range();
        let exp_dirty = if exp_added > 0 { Some((exp_lo, exp_hi)) } else { None };
        let ids_match = vmap.ids()[..base_ids.len()] == base_ids[..]
            && vmap.ids()[base_ids.len()..] == dyn_ring[..];
        let mut contains_match = !vmap.contains(-1) && !vmap.contains(vm_vocab as i32);
        for &b in &base_ids {
            contains_match &= vmap.contains(b);
        }
        for &d in &dyn_ring {
            if d >= 0 {
                contains_match &= vmap.contains(d);
            }
        }
        for _ in 0..24 {
            let t = rng.range_i32(0, vm_vocab as i32 - 1);
            let exp_c = base_set.contains(&t) || dyn_ring.contains(&t);
            if vmap.contains(t) != exp_c {
                contains_match = false;
            }
        }
        if got_added != exp_added
            || got_dirty != exp_dirty
            || vmap.active_len() != base_ids.len() + dyn_len
            || !ids_match
            || !contains_match
        {
            vmap_ok = false;
            break;
        }
    }
    let prev_dyn = vmap.active_len() - vmap.base_len();
    vmap.clear_dynamic();
    let clear_dirty = vmap.take_dirty_range();
    let clear_ok = vmap.active_len() == vmap.base_len()
        && vmap.ids()[vmap.base_len()..].iter().all(|&x| x == -1)
        && base_ids.iter().all(|&b| vmap.contains(b))
        && dyn_ring.iter().filter(|&&d| d >= 0 && !base_set.contains(&d)).all(|&d| !vmap.contains(d))
        && clear_dirty == if prev_dyn > 0 { Some((base_ids.len(), base_ids.len() + prev_dyn)) } else { None };
    let vmap_1024 = Dflash2VocabMap::new(&base_ids, 248_320, DFLASH2_CTX_VOCAB_EXTRA);
    base_set.clear();
    check_invariant(
        SUITE,
        scenario,
        seed,
        20,
        vmap_ok
            && clear_ok
            && vmap_1024.total_cap() == base_ids.len() + DFLASH2_CTX_VOCAB_EXTRA,
        "Dflash2VocabMap tracks +1024 dynamic ctx rows, ring evictions, dirty ranges, and clear_dynamic exact vs oracle",
        || format!("vmap_ok={vmap_ok} clear_ok={clear_ok} cap={}", vmap_1024.total_cap()),
    )?;
    checks += 1;

    let n_rows = 8usize;
    let k_cols = 256usize;
    let nb_k = k_cols / QK_K;
    let nb_1 = k_cols / QK8_1;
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
    for (ti, &ty) in all_r4_types.iter().enumerate() {
        if !is_heavy && !matches!(ty, GgmlType::IQ1_M | GgmlType::IQ2_S | GgmlType::IQ3_S | GgmlType::IQ4_NL | GgmlType::Q2_0) {
            continue;
        }
        let raw = make_quant_matrix(&mut rng, ty, n_rows, k_cols);
        let r4_bytes = r4_matrix_bytes(ty, n_rows, k_cols).expect("valid r4 bytes");
        let mut r4 = vec![0u8; r4_bytes];
        repack_matrix_to_r4(ty, &raw, n_rows, k_cols, &mut r4);
        let rb = ty.nbytes(k_cols).unwrap();
        let oracle_rows: Vec<Vec<f64>> = (0..n_rows)
            .map(|r| independent_dequant_f64(ty, &raw[r * rb..(r + 1) * rb], k_cols))
            .collect();
        for &m in &[3usize, 6usize] {
            let mut out_vnni = vec![0.0f32; m * n_rows];
            let mut out_sca = vec![0.0f32; m * n_rows];
            let mut out_raw = vec![0.0f32; m * n_rows];
            if uses_q8_1_activation(ty) {
                let mut y_packed = vec![BlockQ8_1::default(); m * nb_1];
                for t in 0..m {
                    let x: Vec<f32> = (0..k_cols).map(|_| rng.signed_f32(1.0)).collect();
                    quantize_row_q8_1(&x, &mut y_packed[t * nb_1..(t + 1) * nb_1]);
                }
                matmul_q8_1_r4_packed_ptr(
                    ty,
                    r4.as_ptr(),
                    k_cols,
                    0,
                    n_rows,
                    y_packed.as_ptr(),
                    m,
                    out_vnni.as_mut_ptr(),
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
                        out_sca.as_mut_ptr(),
                        n_rows,
                    ),
                    GgmlType::Q2_0 => matmul_q2_0_r4_scalar(
                        r4.as_ptr() as *const BlockQ20R4,
                        k_cols / QK2_0,
                        0,
                        n_rows,
                        y_packed.as_ptr(),
                        m,
                        out_sca.as_mut_ptr(),
                        n_rows,
                    ),
                    _ => unreachable!(),
                }
                for t in 0..m {
                    let yb = &y_packed[t * nb_1..(t + 1) * nb_1];
                    for r in 0..n_rows {
                        let idx = t * n_rows + r;
                        let (exp, l1) = dot_f64_q8_1(&oracle_rows[r], yb);
                        let tol = 1e-4 + 2e-6 * l1;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((ti << 10) | (m << 6) | idx) as u64,
                            &format!("{ty:?} M={m} R4-AVX512 vs R4-scalar"),
                            out_vnni[idx] as f64,
                            out_sca[idx] as f64,
                            tol,
                            1e-4,
                        )?;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((ti << 10) | (m << 6) | idx) as u64,
                            &format!("{ty:?} M={m} R4-AVX512 vs raw/f64"),
                            out_vnni[idx] as f64,
                            exp,
                            tol,
                            1e-4,
                        )?;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((ti << 10) | (m << 6) | idx) as u64,
                            &format!("{ty:?} M={m} R4-AVX512 vs raw"),
                            out_vnni[idx] as f64,
                            out_raw[idx] as f64,
                            tol,
                            1e-4,
                        )?;
                    }
                }
            } else {
                let mut y_packed = vec![BlockQ8K::default(); m * nb_k];
                for t in 0..m {
                    let x: Vec<f32> = (0..k_cols).map(|_| rng.signed_f32(1.0)).collect();
                    quantize_row_q8_k(&x, &mut y_packed[t * nb_k..(t + 1) * nb_k]);
                }
                matmul_q8k_r4_packed_ptr(
                    ty,
                    r4.as_ptr(),
                    k_cols,
                    0,
                    n_rows,
                    y_packed.as_ptr(),
                    m,
                    out_vnni.as_mut_ptr(),
                    n_rows,
                );
                matmul_q8k_raw_packed_ptr(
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
                    GgmlType::IQ1_M => matmul_iq1_m_r4_scalar(
                        r4.as_ptr() as *const BlockIq1MR4,
                        nb_k,
                        0,
                        n_rows,
                        y_packed.as_ptr(),
                        m,
                        out_sca.as_mut_ptr(),
                        n_rows,
                    ),
                    GgmlType::IQ2_XXS => matmul_iq2_xxs_r4_scalar(
                        r4.as_ptr() as *const BlockIq2XxsR4,
                        nb_k,
                        0,
                        n_rows,
                        y_packed.as_ptr(),
                        m,
                        out_sca.as_mut_ptr(),
                        n_rows,
                    ),
                    GgmlType::IQ2_XS => matmul_iq2_xs_r4_scalar(
                        r4.as_ptr() as *const BlockIq2XsR4,
                        nb_k,
                        0,
                        n_rows,
                        y_packed.as_ptr(),
                        m,
                        out_sca.as_mut_ptr(),
                        n_rows,
                    ),
                    GgmlType::IQ2_S => matmul_iq2_s_r4_scalar(
                        r4.as_ptr() as *const BlockIq2SR4,
                        nb_k,
                        0,
                        n_rows,
                        y_packed.as_ptr(),
                        m,
                        out_sca.as_mut_ptr(),
                        n_rows,
                    ),
                    GgmlType::IQ3_XXS => matmul_iq3_xxs_r4_scalar(
                        r4.as_ptr() as *const BlockIq3XxsR4,
                        nb_k,
                        0,
                        n_rows,
                        y_packed.as_ptr(),
                        m,
                        out_sca.as_mut_ptr(),
                        n_rows,
                    ),
                    GgmlType::IQ3_S => matmul_iq3_s_r4_scalar(
                        r4.as_ptr() as *const BlockIq3SR4,
                        nb_k,
                        0,
                        n_rows,
                        y_packed.as_ptr(),
                        m,
                        out_sca.as_mut_ptr(),
                        n_rows,
                    ),
                    GgmlType::IQ4_XS => matmul_iq4_xs_r4_scalar(
                        r4.as_ptr() as *const BlockIq4XsR4,
                        nb_k,
                        0,
                        n_rows,
                        y_packed.as_ptr(),
                        m,
                        out_sca.as_mut_ptr(),
                        n_rows,
                    ),
                    _ => unreachable!(),
                }
                for t in 0..m {
                    let yb = &y_packed[t * nb_k..(t + 1) * nb_k];
                    for r in 0..n_rows {
                        let idx = t * n_rows + r;
                        let (exp, l1) = dot_f64_q8k(&oracle_rows[r], yb);
                        let tol = 1e-4 + 2e-6 * l1;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((ti << 10) | (m << 6) | idx) as u64,
                            &format!("{ty:?} M={m} R4-AVX512 vs R4-scalar"),
                            out_vnni[idx] as f64,
                            out_sca[idx] as f64,
                            tol,
                            1e-4,
                        )?;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((ti << 10) | (m << 6) | idx) as u64,
                            &format!("{ty:?} M={m} R4-AVX512 vs f64 oracle"),
                            out_vnni[idx] as f64,
                            exp,
                            tol,
                            1e-4,
                        )?;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((ti << 10) | (m << 6) | idx) as u64,
                            &format!("{ty:?} M={m} R4-AVX512 vs raw"),
                            out_vnni[idx] as f64,
                            out_raw[idx] as f64,
                            tol,
                            1e-4,
                        )?;
                    }
                }
            }
            checks += 1;
        }
    }

    let rates = PrefillSplitRates::for_workers(12, 11.5);
    let edge_rates = PrefillSplitRates::for_workers(0, f64::NAN);
    let n_cold = rng.range_usize(16, 96);
    let blob_bytes = 2_600_000usize;
    let mut cold: Vec<(usize, usize)> = Vec::with_capacity(n_cold);
    for idx in 0..n_cold {
        let rows = if rng.chance(1, 5) {
            rng.range_usize(33, 128)
        } else {
            rng.range_usize(1, 32)
        };
        cold.push((idx * 3 + 1, rows));
    }
    let (cpu_eids, gpu_eids) = plan_minimax_cpu_prefill_split(&cold, blob_bytes, rates);
    let mut seen_eids = BTreeSet::new();
    let mut row_map = std::collections::BTreeMap::new();
    for &(eid, r) in &cold {
        row_map.insert(eid, r);
    }
    let mut disjoint_complete = cpu_eids.len() + gpu_eids.len() == cold.len();
    let mut cpu_rows_sum = 0usize;
    let mut cpu_max_row = 0usize;
    let mut cpu_sorted = true;
    let mut prev_pair = (0usize, 0usize);
    for &eid in &cpu_eids {
        disjoint_complete &= seen_eids.insert(eid);
        let r = *row_map.get(&eid).unwrap_or(&usize::MAX);
        cpu_rows_sum += r;
        cpu_max_row = cpu_max_row.max(r);
        if (r, eid) < prev_pair {
            cpu_sorted = false;
        }
        prev_pair = (r, eid);
    }
    let mut min_elig_gpu_row = usize::MAX;
    for &eid in &gpu_eids {
        disjoint_complete &= seen_eids.insert(eid);
        let r = *row_map.get(&eid).unwrap_or(&usize::MAX);
        if r <= rates.max_rows_per_expert {
            min_elig_gpu_row = min_elig_gpu_row.min(r);
        }
    }
    let mut elig_rows: Vec<usize> = cold
        .iter()
        .filter(|&&(_, r)| r <= rates.max_rows_per_expert)
        .map(|&(_, r)| r)
        .collect();
    elig_rows.sort_unstable();
    let mut oracle_k = 0usize;
    let mut oracle_best = (n_cold as f64) * (blob_bytes as f64) / rates.card_bytes_per_ms;
    let mut cum_r = 0usize;
    for (i, &r) in elig_rows.iter().enumerate() {
        cum_r += r;
        if cum_r > rates.max_total_cpu_rows {
            break;
        }
        let k = i + 1;
        let t_g = ((n_cold - k) as f64) * (blob_bytes as f64) / rates.card_bytes_per_ms;
        let t_c = (k as f64) * (blob_bytes as f64) / rates.cpu_bytes_per_ms
            + (cum_r as f64) * rates.cpu_ms_per_row;
        let ms = t_g.max(t_c);
        if ms < oracle_best {
            oracle_best = ms;
            oracle_k = k;
        }
    }
    let mut faster_cpu = rates;
    faster_cpu.cpu_bytes_per_ms *= 1.5;
    let mut faster_card = rates;
    faster_card.card_bytes_per_ms *= 1.5;
    let k_base = minimax_cpu_take_count(rates, blob_bytes as f64, n_cold, &elig_rows);
    let k_fast_cpu = minimax_cpu_take_count(faster_cpu, blob_bytes as f64, n_cold, &elig_rows);
    let k_fast_card = minimax_cpu_take_count(faster_card, blob_bytes as f64, n_cold, &elig_rows);
    let empty_split = plan_minimax_cpu_prefill_split(&[], blob_bytes, rates);
    let nan_take = minimax_cpu_take_count(rates, f64::NAN, n_cold, &elig_rows);
    check_invariant(
        SUITE,
        scenario,
        seed,
        30,
        edge_rates.cpu_bytes_per_ms > 0.0
            && edge_rates.card_bytes_per_ms > 0.0
            && disjoint_complete
            && seen_eids.len() == cold.len()
            && cpu_sorted
            && cpu_max_row <= rates.max_rows_per_expert
            && cpu_rows_sum <= rates.max_total_cpu_rows
            && cpu_max_row <= min_elig_gpu_row
            && cpu_eids.len() == oracle_k
            && k_base == oracle_k
            && k_fast_cpu >= k_base
            && k_fast_card <= k_base
            && empty_split.0.is_empty()
            && empty_split.1.is_empty()
            && nan_take == 0,
        "plan_minimax_cpu_prefill_split matches pure-f64 minimax oracle, respects row caps, orders fewest-rows-first, and is monotonic in CPU/PCIe BW",
        || {
            format!(
                "disjoint={disjoint_complete} sorted={cpu_sorted} k=({},{oracle_k}) mono=({k_fast_card}<={k_base}<={k_fast_cpu}) rows=({cpu_max_row},{cpu_rows_sum})",
                cpu_eids.len()
            )
        },
    )?;
    checks += 1;

    let r_embd = 256usize;
    let r_nb = r_embd / QK8_1;
    let r_exp = 32usize;
    let r_tok = 3usize;
    let mut w_f32 = vec![0.0f32; r_exp * r_embd];
    for v in &mut w_f32 {
        *v = rng.signed_f32(0.5);
    }
    let mut x_f32 = vec![0.0f32; r_tok * r_embd];
    for v in &mut x_f32 {
        *v = rng.signed_f32(0.8);
    }
    let dom_e = rng.next_usize(r_exp);
    for j in 0..r_embd {
        w_f32[dom_e * r_embd + j] = x_f32[j] * 0.75;
    }
    let mut rq = vec![0u8; r_exp * (r_embd / 2)];
    let mut rs = vec![0.0f32; r_exp * r_nb];
    for e in 0..r_exp {
        let src_row = &w_f32[e * r_embd..(e + 1) * r_embd];
        let q_row = &mut rq[e * (r_embd / 2)..(e + 1) * (r_embd / 2)];
        let s_row = &mut rs[e * r_nb..(e + 1) * r_nb];
        for b in 0..r_nb {
            let src = &src_row[b * QK8_1..(b + 1) * QK8_1];
            let mut amax = 0.0f32;
            for &v in src {
                let av = v.abs();
                if av > amax {
                    amax = av;
                }
            }
            let sc = amax / 7.0f32;
            s_row[b] = sc;
            let isc = if sc > 0.0 { 1.0f32 / sc } else { 0.0 };
            let dst = &mut q_row[b * 16..(b + 1) * 16];
            for j in 0..16 {
                let q0 = ((src[j] * isc).round_ties_even() as i32 + 8).clamp(0, 15) as u8;
                let q1 = ((src[j + 16] * isc).round_ties_even() as i32 + 8).clamp(0, 15) as u8;
                dst[j] = q0 | (q1 << 4);
            }
        }
    }
    let mut x_q8 = vec![BlockQ8_1::default(); r_tok * r_nb];
    for t in 0..r_tok {
        quantize_row_q8_1(&x_f32[t * r_embd..(t + 1) * r_embd], &mut x_q8[t * r_nb..(t + 1) * r_nb]);
    }
    let mut dot_ab = 0.0f64;
    let mut norm_a2 = 0.0f64;
    let mut norm_b2 = 0.0f64;
    let mut err2 = 0.0f64;
    let mut top1_tok0 = 0usize;
    let mut top1_val = f64::NEG_INFINITY;
    for t in 0..r_tok {
        let xr = &x_q8[t * r_nb..(t + 1) * r_nb];
        let xf = &x_f32[t * r_embd..(t + 1) * r_embd];
        for e in 0..r_exp {
            let r_q = &rq[e * (r_embd / 2)..(e + 1) * (r_embd / 2)];
            let r_s = &rs[e * r_nb..(e + 1) * r_nb];
            let mut q4_sum = 0.0f32;
            for b in 0..r_nb {
                let sw = r_s[b];
                let q16 = &r_q[b * 16..b * 16 + 16];
                let xb = &xr[b];
                let mut isum = 0i32;
                for j in 0..16 {
                    let byte = q16[j];
                    isum += (byte & 0x0f) as i32 * xb.qs[j] as i32;
                    isum += (byte >> 4) as i32 * xb.qs[j + 16] as i32;
                }
                q4_sum += sw * (xb.d * isum as f32 - 8.0 * xb.hx);
            }
            let mut ref_sum = 0.0f64;
            for j in 0..r_embd {
                ref_sum += (w_f32[e * r_embd + j] as f64) * (xf[j] as f64);
            }
            let got = q4_sum as f64;
            dot_ab += got * ref_sum;
            norm_a2 += got * got;
            norm_b2 += ref_sum * ref_sum;
            err2 += (got - ref_sum) * (got - ref_sum);
            if t == 0 && got > top1_val {
                top1_val = got;
                top1_tok0 = e;
            }
        }
    }
    let cos_sim = dot_ab / (norm_a2.sqrt() * norm_b2.sqrt()).max(1e-12);
    let rel_l2 = (err2 / norm_b2.max(1e-12)).sqrt();
    check_invariant(
        SUITE,
        scenario,
        seed,
        40,
        cos_sim >= 0.985 && rel_l2 <= 0.16 && top1_tok0 == dom_e,
        "RouterWarmTable Q4xQ8_1 dot formula maintains >=0.985 cosine similarity, <=0.16 rel_l2, and exact top-1 expert hit",
        || format!("cos={cos_sim:.5} rel_l2={rel_l2:.5} top1={top1_tok0} dom={dom_e}"),
    )?;
    checks += 1;

    if !is_heavy {
        return Ok((checks, None));
    }

    Ok((checks, Some(rng)))
}

struct Wave14SeedPrep {
    seed: u64,
    g_buf: Vec<u8>,
    u_buf: Vec<u8>,
    d_buf: Vec<u8>,
    moe: OwnedCpuMoe,
    batches: Vec<(usize, Vec<f32>, Vec<(usize, usize, f32)>)>,
}

struct Wave14SeedVerify {
    seed: u64,
    g_buf: Vec<u8>,
    u_buf: Vec<u8>,
    d_buf: Vec<u8>,
    batches: Vec<(usize, Vec<f32>, Vec<(usize, usize, f32)>)>,
    batch_outs: Vec<(Vec<f32>, Vec<Vec<f32>>)>,
}

fn prepare_wave14_moe_seed(seed: u64, mut rng: SimRng) -> Result<Wave14SeedPrep, SimFailure> {
    let scenario = "wave14_dflash2_causal_vocabmap_r4_m3_m6_minimax_and_router_q4";
    let d = 256usize;
    let ff = 512usize;
    let n_exp = 4usize;
    let g_buf = make_quant_matrix(&mut rng, GgmlType::IQ2_S, n_exp * ff, d);
    let u_buf = make_quant_matrix(&mut rng, GgmlType::IQ3_S, n_exp * ff, d);
    let d_buf = make_quant_matrix(&mut rng, GgmlType::IQ4_NL, n_exp * d, ff);
    let mut moe = OwnedCpuMoe::new_synthetic_layer(
        d,
        ff,
        n_exp,
        2,
        GgmlType::IQ2_S,
        g_buf.clone(),
        GgmlType::IQ3_S,
        u_buf.clone(),
        GgmlType::IQ4_NL,
        d_buf.clone(),
        true,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 50, "OwnedCpuMoe m6", e))?;
    moe.dispatch.sync_warm_residency(|_, eid| eid == 0);
    let mut batches = Vec::with_capacity(2);
    for &nt in &[3usize, 6usize] {
        let x_batch: Vec<f32> = (0..nt * d).map(|_| rng.signed_f32(0.4)).collect();
        let mut jobs = Vec::with_capacity(nt * 2);
        for t in 0..nt {
            jobs.push((t, 0usize, 0.6f32));
            jobs.push((t, 1 + (t % (n_exp - 1)), 0.4f32));
        }
        batches.push((nt, x_batch, jobs));
    }
    Ok(Wave14SeedPrep {
        seed,
        g_buf,
        u_buf,
        d_buf,
        moe,
        batches,
    })
}

fn eval_wave14_moe_pool(
    preps: Vec<Wave14SeedPrep>,
    pool: &Qwen4CpuPool,
) -> Vec<Wave14SeedVerify> {
    let d = 256usize;
    let mut verified = Vec::with_capacity(preps.len());
    for mut sp in preps {
        let mut batch_outs = Vec::with_capacity(sp.batches.len());
        for &(nt, ref x_batch, ref jobs) in &sp.batches {
            let mut out_batch = vec![0.0f32; nt * d];
            sp.moe
                .dispatch
                .eval_layer_batch(pool, 0, x_batch, nt, jobs, &mut out_batch);
            let mut out_m1s = Vec::with_capacity(nt);
            for t in 0..nt {
                let tok_jobs: Vec<(usize, f32)> = jobs
                    .iter()
                    .filter(|&&(jt, _, _)| jt == t)
                    .map(|&(_, e, w)| (e, w))
                    .collect();
                let mut out_m1 = vec![0.0f32; d];
                sp.moe.dispatch.eval_layer_decode(
                    pool,
                    0,
                    &x_batch[t * d..(t + 1) * d],
                    &tok_jobs,
                    &mut out_m1,
                );
                out_m1s.push(out_m1);
            }
            batch_outs.push((out_batch, out_m1s));
        }
        drop(sp.moe);
        verified.push(Wave14SeedVerify {
            seed: sp.seed,
            g_buf: sp.g_buf,
            u_buf: sp.u_buf,
            d_buf: sp.d_buf,
            batches: sp.batches,
            batch_outs,
        });
    }
    verified
}

fn verify_wave14_moe_seed(sp: &Wave14SeedVerify) -> Result<u64, SimFailure> {
    let scenario = "wave14_dflash2_causal_vocabmap_r4_m3_m6_minimax_and_router_q4";
    let seed = sp.seed;
    let d = 256usize;
    let ff = 512usize;
    let g_rb = GgmlType::IQ2_S.nbytes(d).unwrap();
    let u_rb = GgmlType::IQ3_S.nbytes(d).unwrap();
    let d_rb = GgmlType::IQ4_NL.nbytes(ff).unwrap();
    let g_mat = ff * g_rb;
    let u_mat = ff * u_rb;
    let d_mat = d * d_rb;
    let mut checks = 0u64;

    for (&(nt, ref x_batch, ref jobs), &(ref out_batch, ref out_m1s)) in
        sp.batches.iter().zip(sp.batch_outs.iter())
    {
        for t in 0..nt {
            let out_m1 = &out_m1s[t];
            let mut cached_ties: Option<Vec<(usize, Vec<(usize, f64)>)>> = None;
            for r in 0..d {
                let got = out_batch[t * d + r] as f64;
                let exp = out_m1[r] as f64;
                if got.is_finite() && exp.is_finite() && (got - exp).abs() <= 2e-4 + 1e-4 * exp.abs() {
                    continue;
                }
                if cached_ties.is_none() {
                    let tok_jobs: Vec<(usize, f32)> = jobs
                        .iter()
                        .filter(|&&(jt, _, _)| jt == t)
                        .map(|&(_, e, w)| (e, w))
                        .collect();
                    let mut x_q8 = vec![BlockQ8K::default(); d / QK_K];
                    quantize_row_q8_k(&x_batch[t * d..(t + 1) * d], &mut x_q8);
                    let mut per_exp = Vec::new();
                    let mut mid_f32 = vec![0.0f32; ff];
                    for &(eid, wt) in &tok_jobs {
                        let g_exp = &sp.g_buf[eid * g_mat..(eid + 1) * g_mat];
                        let u_exp = &sp.u_buf[eid * u_mat..(eid + 1) * u_mat];
                        for k in 0..ff {
                            let gv = dot_row_q8_k_scalar(
                                GgmlType::IQ2_S,
                                &g_exp[k * g_rb..(k + 1) * g_rb],
                                &x_q8,
                            );
                            let uv = dot_row_q8_k_scalar(
                                GgmlType::IQ3_S,
                                &u_exp[k * u_rb..(k + 1) * u_rb],
                                &x_q8,
                            );
                            mid_f32[k] = (gv / (1.0f32 + (-gv).exp())) * uv;
                        }
                        let mut mid_q8 = vec![BlockQ8_1::default(); ff / QK8_1];
                        quantize_row_q8_1(&mid_f32, &mut mid_q8);
                        let mut ties = Vec::new();
                        for k in 0..ff {
                            let bd = mid_q8[k / QK8_1].d as f64;
                            if bd > 0.0 {
                                let frac = ((mid_f32[k] as f64) / bd).fract().abs();
                                if (frac - 0.5).abs() < 2e-2 {
                                    ties.push((k, (wt as f64).abs() * bd));
                                }
                            }
                        }
                        if !ties.is_empty() {
                            per_exp.push((eid, ties));
                        }
                    }
                    cached_ties = Some(per_exp);
                }
                let mut tie_slack = 0.0f64;
                if let Some(ref per_exp) = cached_ties {
                    for (eid, ties) in per_exp {
                        let d_exp = &sp.d_buf[*eid * d_mat..(*eid + 1) * d_mat];
                        let dw = independent_dequant_f64(
                            GgmlType::IQ4_NL,
                            &d_exp[r * d_rb..(r + 1) * d_rb],
                            ff,
                        );
                        for &(k, scale_wt) in ties {
                            tie_slack += scale_wt * dw[k].abs();
                        }
                    }
                }
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    ((50 + nt * 8 + t) << 8 | r) as u64,
                    &format!("OwnedCpuMoe eval_layer_batch nt={nt} tok={t} vs M=1 (4:1 taper)"),
                    got,
                    exp,
                    2e-4 + tie_slack,
                    1e-4,
                )?;
            }
        }
        checks += 1;
    }

    Ok(checks)
}

pub(super) fn run_wave14_moe_batch(jobs: Vec<(u64, SimRng)>) -> Result<u64, SimFailure> {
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

    let mut cur_preps: Vec<Wave14SeedPrep> =
        try_par_map_indexed(chunks[0].len(), sim_threads(), |i| {
            prepare_wave14_moe_seed(chunks[0][i].0, chunks[0][i].1.clone())
        })?;
    let mut prev_done: Option<Vec<Wave14SeedVerify>> = None;
    let mut total_checks = 0u64;

    for ci in 0..chunks.len() {
        let next_chunk = chunks.get(ci + 1);
        let prev_to_verify = prev_done.take();
        let cur_batch = std::mem::take(&mut cur_preps);
        let (cur_verified, (prev_checks, next_preps_res)) = par_join(
            || {
                with_pinned_pool(pool_nt, || {
                    let pool = Qwen4CpuPool::new(pool_nt);
                    eval_wave14_moe_pool(cur_batch, &pool)
                })
            },
            || {
                let prev_res = if let Some(p_ver) = prev_to_verify {
                    try_par_map_indexed(p_ver.len(), sim_threads(), |i| {
                        verify_wave14_moe_seed(&p_ver[i])
                    })
                    .map(|v| v.into_iter().sum::<u64>())
                } else {
                    Ok(0u64)
                };
                let next_res = if let Some(nc) = next_chunk {
                    try_par_map_indexed(nc.len(), sim_threads(), |i| {
                        prepare_wave14_moe_seed(nc[i].0, nc[i].1.clone())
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
            verify_wave14_moe_seed(&p_ver[i])
        })?;
        total_checks += verified.into_iter().sum::<u64>();
    }

    Ok(total_checks)
}

pub(super) fn run_wave15_prefill_split_and_r4_span_diff(seed: u64, is_heavy: bool) -> Result<u64, SimFailure> {
    let scenario = "wave15_prefill_split_and_r4_span_diff";
    let mut rng = SimRng::new(seed ^ 0x57A1_5F02);
    let mut checks = 0u64;

    let d = 4096usize;
    let blob_bytes = 6usize * 1024 * 1024;
    let n_cold = 24 + rng.next_usize(40);
    let cold_counts: Vec<(usize, usize)> = (0..n_cold)
        .map(|i| (i * 2 + 1, 1 + rng.next_usize(64)))
        .collect();

    let mut large_m_zero_cpu = true;
    for &m in &[4096usize, 8192, 16384] {
        for &zc in &[false, true] {
            let rates = PrefillSplitRates::for_prefill_layer(12, 12.26, m, d, zc);
            let (cpu_eids, pcie_eids) =
                plan_minimax_cpu_prefill_split(&cold_counts, blob_bytes, rates);
            if !rates.disable_cpu
                || rates.max_rows_per_expert != 0
                || rates.max_total_cpu_rows != 0
                || !cpu_eids.is_empty()
                || pcie_eids.len() != cold_counts.len()
            {
                large_m_zero_cpu = false;
                break;
            }
        }
    }

    let mut small_m_ok = true;
    for &m in &[64usize, 256, 1024] {
        let r_copy = PrefillSplitRates::for_prefill_layer(12, 12.26, m, d, false);
        let r_zc = PrefillSplitRates::for_prefill_layer(12, 12.26, m, d, true);
        let (c_copy, p_copy) = plan_minimax_cpu_prefill_split(&cold_counts, blob_bytes, r_copy);
        let (c_zc, p_zc) = plan_minimax_cpu_prefill_split(&cold_counts, blob_bytes, r_zc);
        let mut union_zc = BTreeSet::new();
        for &eid in p_zc.iter().chain(c_zc.iter()) {
            union_zc.insert(eid);
        }
        if r_copy.disable_cpu
            || r_zc.disable_cpu
            || r_zc.cpu_xfer_d2h_ms <= 0.0
            || r_zc.cpu_xfer_h2d_ms <= 0.0
            || r_zc.card_bytes_per_ms <= r_copy.card_bytes_per_ms
            || p_zc.len() + c_zc.len() != cold_counts.len()
            || union_zc.len() != cold_counts.len()
            || p_copy.len() + c_copy.len() != cold_counts.len()
            || c_zc.len() > c_copy.len()
        {
            small_m_ok = false;
            break;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        large_m_zero_cpu && small_m_ok,
        "PrefillSplitRates::for_prefill_layer routes m>=4096 to 0% CPU MoE and keeps zero-copy R4 <= copy CPU share at small m",
        || format!("large_m_zero_cpu={large_m_zero_cpu} small_m_ok={small_m_ok}"),
    )?;
    checks += 1;

    let sp_m = 4096usize;
    let sp_max_u = 1024usize;
    let sp_stride = 4usize * 1024 * 1024;
    let sp_d = 4096usize;
    let sp_workers = 12usize;
    let sp_pcie = 12.26f64;
    let mut sparse_vecs: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
    let n_small = 18 + rng.next_usize(12);
    for i in 0..n_small {
        let n_rows = 2 + rng.next_usize(6);
        let mut rows = Vec::with_capacity(n_rows);
        for _ in 0..n_rows {
            let tok = rng.next_usize(256);
            let w = 0.05 + rng.next_f32() * 0.9;
            rows.push((tok, w));
        }
        sparse_vecs.push((i * 2, rows));
    }
    for j in 0..48usize {
        let n_rows = 40 + rng.next_usize(40);
        let mut rows = Vec::with_capacity(n_rows);
        for _ in 0..n_rows {
            let tok = rng.next_usize(sp_m);
            rows.push((tok, 0.25));
        }
        sparse_vecs.push((200 + j, rows));
    }
    let sparse_refs: Vec<(usize, &[(usize, f32)])> = sparse_vecs
        .iter()
        .map(|(eid, v)| (*eid, v.as_slice()))
        .collect();
    let plan = plan_sparse_cpu_prefill_offload(
        &sparse_refs,
        sp_m,
        sp_max_u,
        sp_stride,
        sp_d,
        sp_workers,
        sp_pcie,
    );
    let idx_sorted = plan.cpu_cold_indices.windows(2).all(|w| w[0] < w[1])
        && plan.cpu_cold_indices.iter().all(|&ci| ci < sparse_refs.len())
        && !plan.cpu_cold_indices.is_empty()
        && plan.cpu_cold_indices.len() < sparse_refs.len();
    let uniq_sorted = plan.unique_tokens.windows(2).all(|w| w[0] < w[1])
        && plan
            .unique_tokens
            .iter()
            .all(|&t| t >= 0 && (t as usize) < sp_m)
        && plan.unique_tokens.len() <= (sp_m / 2).min(sp_max_u);
    let saved_bytes = plan.cpu_cold_indices.len() * sp_stride;
    let u_bytes = plan.unique_tokens.len() * sp_d * 4;
    let net_pcie_ok = saved_bytes > u_bytes * 2;
    let rem_cold = sparse_refs.len() - plan.cpu_cold_indices.len();
    let pcie_b_per_ms = sp_pcie * 1.0e6;
    let rem_dma_ms = (rem_cold as f64) * (sp_stride as f64) / pcie_b_per_ms;
    let d2h_ms = (u_bytes as f64) * 1.15 / pcie_b_per_ms;
    let cpu_b_per_ms = ((sp_workers as f64) * 5.0).min(56.0) * 1.0e6;
    let cpu_ms = (saved_bytes as f64) / cpu_b_per_ms + (plan.remapped_jobs.len() as f64) * 0.015;
    let cpu_budget_ok = d2h_ms + cpu_ms <= 0.85 * rem_dma_ms + 1e-6;

    let mut expected_jobs: Vec<(usize, usize, u32)> = Vec::new();
    for &ci in &plan.cpu_cold_indices {
        let (eid, toks) = sparse_refs[ci];
        for &(t, w) in toks {
            if t < sp_m {
                expected_jobs.push((t, eid, w.to_bits()));
            }
        }
    }
    let mut got_jobs: Vec<(usize, usize, u32)> = Vec::with_capacity(plan.remapped_jobs.len());
    let mut remap_in_bounds = true;
    for &(compact_idx, eid, w) in &plan.remapped_jobs {
        if compact_idx >= plan.unique_tokens.len() {
            remap_in_bounds = false;
            break;
        }
        got_jobs.push((plan.unique_tokens[compact_idx] as usize, eid, w.to_bits()));
    }
    expected_jobs.sort_unstable();
    got_jobs.sort_unstable();
    let remap_exact = remap_in_bounds && got_jobs == expected_jobs;

    let mut dense_vecs: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
    for i in 0..8usize {
        let rows: Vec<(usize, f32)> = (0..512).map(|t| ((i * 512 + t) % sp_m, 0.5)).collect();
        dense_vecs.push((i, rows));
    }
    let dense_refs: Vec<(usize, &[(usize, f32)])> = dense_vecs
        .iter()
        .map(|(eid, v)| (*eid, v.as_slice()))
        .collect();
    let dense_plan = plan_sparse_cpu_prefill_offload(
        &dense_refs,
        sp_m,
        sp_max_u,
        sp_stride,
        sp_d,
        sp_workers,
        sp_pcie,
    );
    let edge_empty = plan_sparse_cpu_prefill_offload(&sparse_refs[..1], sp_m, sp_max_u, sp_stride, sp_d, sp_workers, sp_pcie)
        .cpu_cold_indices
        .is_empty()
        && plan_sparse_cpu_prefill_offload(&sparse_refs, sp_m, 0, sp_stride, sp_d, sp_workers, sp_pcie)
            .cpu_cold_indices
            .is_empty()
        && plan_sparse_cpu_prefill_offload(&sparse_refs, sp_m, sp_max_u, 0, sp_d, sp_workers, sp_pcie)
            .cpu_cold_indices
            .is_empty()
        && dense_plan.cpu_cold_indices.is_empty();
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        idx_sorted && uniq_sorted && net_pcie_ok && cpu_budget_ok && remap_exact && edge_empty,
        "plan_sparse_cpu_prefill_offload guarantees positive net PCIe margin, <=0.85x CPU budget, exact token remapping, and empty fallback on dense/edge inputs",
        || {
            format!(
                "idx={idx_sorted} uniq={uniq_sorted} pcie={net_pcie_ok} cpu={cpu_budget_ok} remap={remap_exact} edge={edge_empty} k={} u={}",
                plan.cpu_cold_indices.len(),
                plan.unique_tokens.len()
            )
        },
    )?;
    checks += 1;

    if is_heavy {
        let all_9: [(GgmlType, GgmlType, GgmlType); 3] = [
            (GgmlType::IQ3_S, GgmlType::IQ3_XXS, GgmlType::IQ4_XS),
            (GgmlType::IQ2_S, GgmlType::IQ2_XS, GgmlType::IQ2_XXS),
            (GgmlType::IQ1_M, GgmlType::IQ4_NL, GgmlType::Q2_0),
        ];
        let kd = 256usize;
        let ff = 256usize;
        let n_exp = 4usize;
        for (ti, &(g_ty, u_ty, d_ty)) in all_9.iter().enumerate() {
            let g_buf = make_quant_matrix(&mut rng, g_ty, n_exp * ff, kd);
            let u_buf = make_quant_matrix(&mut rng, u_ty, n_exp * ff, kd);
            let d_buf = make_quant_matrix(&mut rng, d_ty, n_exp * kd, ff);
            let moe = OwnedCpuMoe::new_synthetic_layer(
                kd, ff, n_exp, 2, g_ty, g_buf, u_ty, u_buf, d_ty, d_buf, true,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, (10 + ti) as u64, "build r4 moe", e))?;
            let store = moe.dispatch.r4_store().ok_or_else(|| {
                SimFailure::new(SUITE, scenario, seed, (10 + ti) as u64, "missing r4 store", "none")
            })?;
            let max_span = store.max_expert_r4_span_bytes();
            let g_exp_bytes = r4_matrix_bytes(g_ty, ff, kd).unwrap();
            let u_exp_bytes = r4_matrix_bytes(u_ty, ff, kd).unwrap();
            let d_exp_bytes = r4_matrix_bytes(d_ty, kd, ff).unwrap();
            let mut spans_ok = max_span > 0 && store.expert_r4_ptrs(0, n_exp).is_none();
            for eid in 0..n_exp {
                let Some(sp) = store.expert_r4_ptrs(0, eid) else {
                    spans_ok = false;
                    break;
                };
                let base = sp.base as usize;
                let g_addr = sp.gate as usize;
                let u_addr = sp.up as usize;
                let d_addr = sp.down as usize;
                if base == 0
                    || base % 256 != 0
                    || g_addr != base
                    || sp.up_off % 256 != 0
                    || sp.down_off % 256 != 0
                    || u_addr != base + sp.up_off
                    || d_addr != base + sp.down_off
                    || sp.gate_bytes != g_exp_bytes
                    || sp.up_bytes != u_exp_bytes
                    || sp.down_bytes != d_exp_bytes
                    || sp.up_off < sp.gate_bytes
                    || sp.down_off < sp.up_off + sp.up_bytes
                    || sp.down_off + sp.down_bytes > sp.total_bytes
                    || sp.total_bytes % 256 != 0
                    || sp.total_bytes > max_span
                    || sp.gate_ty != g_ty
                    || sp.up_ty != u_ty
                    || sp.down_ty != d_ty
                    || sp.pinned
                {
                    spans_ok = false;
                    break;
                }
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                (10 + ti) as u64,
                spans_ok,
                "R4ExpertStore::expert_r4_ptrs exposes contiguous 256B-aligned (gate,up,down) spans for all 9 R4 quants",
                || format!("triad=({g_ty:?},{u_ty:?},{d_ty:?}) max_span={max_span}"),
            )?;
            checks += 1;
        }
    }

    Ok(checks)
}
