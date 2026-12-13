use std::ffi::c_void;

use ti_cuda::{CudaContext, CudaStream};
use ti_format::gguf::GgmlType;

use ti_qwen4::dflash2::{
    dflash2_build_context_f64, dflash2_build_context_with_mode, dflash2_forward_f64,
    dflash2_forward_with_mode, encode_df2p_pack, quant_q4_0_matrix, quant_q8_0_matrix,
    Dflash2Config, Dflash2DraftVocab, Dflash2Dtype, Dflash2OracleMode, Dflash2Pack,
    Dflash2RingLog,
};
use ti_qwen4::quants::dequantize_row_f32_any;
use ti_qwen4::runtime::dflash2_gpu::{
    dflash2_cb_dtype_code, launch_dflash2_draft_graph_body, launch_dflash2_fc_part,
    launch_dflash2_ingest_h_ctx, launch_dflash2_linear, launch_dflash2_rmsnorm_q8_1,
    Dflash2GpuState, Dflash2StepParams,
};
use ti_qwen4::runtime::{
    BatchSegDesc, BatchStepDesc, CompactLogitsWire, DevWeight, Kernels, MoeGroupDesc, MoeTopKDesc,
    Q8_1_BLOCK_BYTES,
};
use ti_qwen4::state::{GdnCommitLayerDesc, PleCommitLayerDesc, QsaCommitLayerDesc};

fn df2_synth_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15u64;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let u = s.wrapping_mul(0x2545_f491_4f6c_dd1du64);
        let f = (((u >> 40) as f32) / 16_777_216.0f32) * 2.0f32 - 1.0f32;
        out.push(f * scale);
    }
    out
}

fn df2_encode_f32_le(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn df2_encode_mat(dt: Dflash2Dtype, vals: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    match dt {
        Dflash2Dtype::Q4_0 => quant_q4_0_matrix(vals, rows, cols),
        Dflash2Dtype::Q8_0 => quant_q8_0_matrix(vals, rows, cols),
        Dflash2Dtype::F32 => df2_encode_f32_le(vals),
        Dflash2Dtype::Bf16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                let u = (v.to_bits() >> 16) as u16;
                out.extend_from_slice(&u.to_le_bytes());
            }
            out
        }
    }
}

fn df2_repack_q8_0_soa(raw: &[u8]) -> Vec<u8> {
    let n_blks = raw.len() / 34;
    let mut out = vec![0u8; raw.len()];
    let (qs_all, d_all) = out.split_at_mut(n_blks * 32);
    for b in 0..n_blks {
        let src = &raw[b * 34..(b + 1) * 34];
        d_all[b * 2..b * 2 + 2].copy_from_slice(&src[0..2]);
        qs_all[b * 32..(b + 1) * 32].copy_from_slice(&src[2..34]);
    }
    out
}

pub(super) fn verify_wave13_phase13b_dflash2_gpu(
    ctx: &CudaContext,
    k: &Kernels,
    stream: &CudaStream,
) -> Result<(), String> {
    let cases = [
        (Dflash2Dtype::Q4_0, Dflash2Dtype::Q4_0, true, true, false),
        (Dflash2Dtype::Q8_0, Dflash2Dtype::F32, false, true, false),
        (Dflash2Dtype::F32, Dflash2Dtype::F32, false, false, false),
        (Dflash2Dtype::Q4_0, Dflash2Dtype::Q4_0, true, false, true),
    ];
    for (ci, &(mat_dt, cb_dt, use_pruned, do_log_roundtrip, causal)) in cases.iter().enumerate() {
        let cfg = Dflash2Config {
            hidden: 64,
            layers: 2,
            heads: 4,
            kv_heads: 2,
            head_dim: 32,
            inter: 128,
            window: 16,
            rope_theta: 10000.0,
            eps: 1e-6,
            block: 8,
            conv_group: 16,
            conv_kernel: 2,
            mask_token: 7,
            rank: 32,
            top_k: 8,
            taps: vec![0, 1],
            vocab: 64,
            causal,
            source: Some("self-test".to_string()),
        };
        let n = cfg.hidden;
        let q_dim = cfg.heads * cfg.head_dim;
        let kv_dim = cfg.kv_heads * cfg.head_dim;
        let cpr = cfg.conv_proj_rows();
        let cbr = 2 * cfg.conv_kernel;
        let s0 = 0x51a7_0000u64 + (ci as u64) * 1009;

        let mut owned: Vec<(String, Dflash2Dtype, usize, usize, Vec<u8>)> = Vec::new();
        owned.push((
            "fc.weight".to_string(),
            mat_dt,
            n,
            cfg.tap_dim(),
            df2_encode_mat(mat_dt, &df2_synth_vec(s0 + 1, n * cfg.tap_dim(), 0.25), n, cfg.tap_dim()),
        ));
        let mut ones_n = vec![1.0f32; n];
        for (i, v) in ones_n.iter_mut().enumerate() {
            *v = 0.85 + 0.005 * (i as f32);
        }
        owned.push(("hidden_norm.weight".to_string(), Dflash2Dtype::F32, n, 1, df2_encode_f32_le(&ones_n)));
        owned.push(("norm.weight".to_string(), Dflash2Dtype::F32, n, 1, df2_encode_f32_le(&ones_n)));

        for l in 0..cfg.layers {
            let p = format!("layers.{l}.");
            let ls = s0 + 100 + (l as u64) * 37;
            owned.push((format!("{p}self_attn.q_proj.weight"), mat_dt, q_dim, n, df2_encode_mat(mat_dt, &df2_synth_vec(ls + 1, q_dim * n, 0.2), q_dim, n)));
            owned.push((format!("{p}self_attn.k_proj.weight"), mat_dt, kv_dim, n, df2_encode_mat(mat_dt, &df2_synth_vec(ls + 2, kv_dim * n, 0.2), kv_dim, n)));
            owned.push((format!("{p}self_attn.v_proj.weight"), mat_dt, kv_dim, n, df2_encode_mat(mat_dt, &df2_synth_vec(ls + 3, kv_dim * n, 0.2), kv_dim, n)));
            owned.push((format!("{p}self_attn.o_proj.weight"), mat_dt, n, q_dim, df2_encode_mat(mat_dt, &df2_synth_vec(ls + 4, n * q_dim, 0.2), n, q_dim)));
            let qn_v: Vec<f32> = (0..cfg.head_dim).map(|i| 0.9 + 0.004 * (i as f32)).collect();
            owned.push((format!("{p}self_attn.q_norm.weight"), Dflash2Dtype::F32, cfg.head_dim, 1, df2_encode_f32_le(&qn_v)));
            owned.push((format!("{p}self_attn.k_norm.weight"), Dflash2Dtype::F32, cfg.head_dim, 1, df2_encode_f32_le(&qn_v)));
            owned.push((format!("{p}mlp.gate_proj.weight"), mat_dt, cfg.inter, n, df2_encode_mat(mat_dt, &df2_synth_vec(ls + 5, cfg.inter * n, 0.2), cfg.inter, n)));
            owned.push((format!("{p}mlp.up_proj.weight"), mat_dt, cfg.inter, n, df2_encode_mat(mat_dt, &df2_synth_vec(ls + 6, cfg.inter * n, 0.2), cfg.inter, n)));
            owned.push((format!("{p}mlp.down_proj.weight"), mat_dt, n, cfg.inter, df2_encode_mat(mat_dt, &df2_synth_vec(ls + 7, n * cfg.inter, 0.2), n, cfg.inter)));
            owned.push((format!("{p}attention_conv.kernel_projection.weight"), mat_dt, cpr, n, df2_encode_mat(mat_dt, &df2_synth_vec(ls + 8, cpr * n, 0.15), cpr, n)));
            owned.push((format!("{p}attention_conv.base_kernel"), Dflash2Dtype::F32, cbr, n, df2_encode_f32_le(&df2_synth_vec(ls + 9, cbr * n, 0.35))));
            owned.push((format!("{p}mlp_conv.kernel_projection.weight"), mat_dt, cpr, n, df2_encode_mat(mat_dt, &df2_synth_vec(ls + 10, cpr * n, 0.15), cpr, n)));
            owned.push((format!("{p}mlp_conv.base_kernel"), Dflash2Dtype::F32, cbr, n, df2_encode_f32_le(&df2_synth_vec(ls + 11, cbr * n, 0.35))));
            owned.push((format!("{p}input_layernorm.weight"), Dflash2Dtype::F32, n, 1, df2_encode_f32_le(&ones_n)));
            owned.push((format!("{p}post_attention_layernorm.weight"), Dflash2Dtype::F32, n, 1, df2_encode_f32_le(&ones_n)));
        }

        owned.push((
            "candidate_selector.hidden_projection.weight".to_string(),
            mat_dt,
            cfg.rank,
            n,
            df2_encode_mat(mat_dt, &df2_synth_vec(s0 + 501, cfg.rank * n, 0.4), cfg.rank, n),
        ));
        owned.push((
            "candidate_selector.predecessor_codebook".to_string(),
            cb_dt,
            cfg.vocab,
            cfg.rank,
            df2_encode_mat(cb_dt, &df2_synth_vec(s0 + 502, cfg.vocab * cfg.rank, 0.6), cfg.vocab, cfg.rank),
        ));
        owned.push((
            "candidate_selector.successor_codebook".to_string(),
            cb_dt,
            cfg.vocab,
            cfg.rank,
            df2_encode_mat(cb_dt, &df2_synth_vec(s0 + 503, cfg.vocab * cfg.rank, 0.6), cfg.vocab, cfg.rank),
        ));

        let refs: Vec<(&str, Dflash2Dtype, usize, usize, &[u8])> = owned
            .iter()
            .map(|(nm, dt, r, c, b)| (nm.as_str(), *dt, *r, *c, b.as_slice()))
            .collect();
        let pack_bytes = encode_df2p_pack(&cfg, &refs)?;
        let pack = Dflash2Pack::from_bytes(&pack_bytes)?;

        let dv = if use_pruned {
            let ids: Vec<i32> = (0..40).map(|i| ((i * 3 + 1) % cfg.vocab) as i32).collect();
            Some(Dflash2DraftVocab { ids })
        } else {
            None
        };

        let df_gpu = Dflash2GpuState::from_pack(ctx, &pack, dv.as_ref(), 1, 64, stream)?;

        let emb_f32 = df2_synth_vec(s0 + 601, cfg.vocab * n, 0.5);
        let emb_buf = ctx.alloc_bytes(emb_f32.len() * 4)?;
        emb_buf.upload_async(&emb_f32, stream)?;
        let token_embd = DevWeight {
            buf: emb_buf,
            ty: GgmlType::F32,
            is_q8_soa: false,
            n_rows: cfg.vocab,
            n_cols: n,
        };

        let head_raw_f32 = df2_synth_vec(s0 + 602, cfg.vocab * n, 0.9);
        let (output_weight, head_ref_f64): (DevWeight, Vec<f64>) = if use_pruned {
            let q8_raw = quant_q8_0_matrix(&head_raw_f32, cfg.vocab, n);
            let mut ref_f64 = vec![0.0f64; cfg.vocab * n];
            let rb = (n / 32) * 34;
            for r in 0..cfg.vocab {
                let mut row_f32 = vec![0.0f32; n];
                dequantize_row_f32_any(GgmlType::Q8_0, &q8_raw[r * rb..(r + 1) * rb], &mut row_f32);
                for c in 0..n {
                    ref_f64[r * n + c] = row_f32[c] as f64;
                }
            }
            let q8_soa = df2_repack_q8_0_soa(&q8_raw);
            let wbuf = ctx.alloc_bytes(q8_soa.len())?;
            wbuf.upload_async(&q8_soa, stream)?;
            (
                DevWeight {
                    buf: wbuf,
                    ty: GgmlType::Q8_0,
                    is_q8_soa: true,
                    n_rows: cfg.vocab,
                    n_cols: n,
                },
                ref_f64,
            )
        } else {
            let wbuf = ctx.alloc_bytes(head_raw_f32.len() * 4)?;
            wbuf.upload_async(&head_raw_f32, stream)?;
            (
                DevWeight {
                    buf: wbuf,
                    ty: GgmlType::F32,
                    is_q8_soa: false,
                    n_rows: cfg.vocab,
                    n_cols: n,
                },
                head_raw_f32.iter().map(|&v| v as f64).collect(),
            )
        };

        let n_ctx = 18usize;
        let taps_f32 = df2_synth_vec(s0 + 701, n_ctx * cfg.tap_dim(), 0.45);
        let taps_f64: Vec<f64> = taps_f32.iter().map(|&v| v as f64).collect();
        let ctx_f64 = dflash2_build_context_f64(&pack, &taps_f64, n_ctx)?;

        let pre_m = 12usize;
        let d_tap_part = ctx.alloc_bytes(pre_m * n * 4)?;
        let d_tap_part_q8 = ctx.alloc_bytes(pre_m * (n / 32) * Q8_1_BLOCK_BYTES)?;
        for ts in 0..cfg.taps.len() {
            let mut slice_ts = vec![0.0f32; pre_m * n];
            for t in 0..pre_m {
                let src_off = t * cfg.tap_dim() + ts * n;
                slice_ts[t * n..(t + 1) * n].copy_from_slice(&taps_f32[src_off..src_off + n]);
            }
            d_tap_part.upload_async(&slice_ts, stream)?;
            if df_gpu.layout.fc.dtype != Dflash2Dtype::F32 {
                let n_blks = (pre_m * n) / 32;
                let mut src = d_tap_part.as_device_ptr();
                let mut dst = d_tap_part_q8.as_device_ptr();
                let mut rows_i = pre_m as i32;
                let mut ki = n as i32;
                let mut p = [
                    &mut src as *mut u64 as *mut c_void,
                    &mut dst as *mut u64 as *mut c_void,
                    &mut rows_i as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_quantize_q8_1(x, dst, rows, K) ABI.
                unsafe {
                    k.quantize_q8_1.launch(
                        (((n_blks + 3) / 4) as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            }
            launch_dflash2_fc_part(
                k,
                df_gpu.blob.as_device_ptr(),
                df_gpu.layout.fc,
                d_tap_part.as_device_ptr(),
                d_tap_part_q8.as_device_ptr(),
                df_gpu.fc_accum_f32.as_device_ptr(),
                pre_m,
                ts * n,
                n,
                ts > 0,
                stream,
            )?;
        }
        launch_dflash2_rmsnorm_q8_1(
            k,
            df_gpu.fc_accum_f32.as_device_ptr(),
            df_gpu.tensor_ptr(df_gpu.layout.hidden_norm),
            df_gpu.h_buf.as_device_ptr(),
            df_gpu.xn_q8.as_device_ptr(),
            pre_m,
            n,
            cfg.eps as f32,
            stream,
        )?;
        let nb = n / 32;
        if do_log_roundtrip {
            {
                let mut hf = df_gpu.h_buf.as_device_ptr();
                let mut oq = df_gpu.log_q_dev.as_device_ptr();
                let mut od = df_gpu.log_d_dev.as_device_ptr();
                let mut mi = pre_m as i32;
                let mut hi = n as i32;
                let mut p = [
                    &mut hf as *mut u64 as *mut c_void,
                    &mut oq as *mut u64 as *mut c_void,
                    &mut od as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut hi as *mut i32 as *mut c_void,
                ];
                let gx = (((pre_m * nb) + 3) / 4) as u32;
                // SAFETY: Argument types match k_dflash2_pack_log_q8_0 ABI.
                unsafe {
                    k.dflash2_pack_log_q8_0
                        .launch((gx, 1, 1), (128, 1, 1), 0, stream, &mut p)?;
                }
            }
            let mut h_q = vec![0i8; pre_m * n];
            let mut h_d = vec![0.0f32; pre_m * nb];
            df_gpu.log_q_dev.download_at_async(0, &mut h_q, stream)?;
            df_gpu.log_d_dev.download_at_async(0, &mut h_d, stream)?;
            stream.synchronize()?;

            let mut log = Dflash2RingLog::new(n, cfg.window, 1 << 20);
            let pre_toks: Vec<i32> = (0..pre_m as i32).collect();
            log.append_committed_tokens(&pre_toks, 0);
            for r in 0..pre_m {
                log.record_logged_row(
                    r as i64,
                    &h_q[r * n..(r + 1) * n],
                    &h_d[r * nb..(r + 1) * nb],
                );
            }
            let rebuild_pos: Vec<i32> = (0..pre_m as i32).collect();
            let (rq, rd) = log.gather_rebuild_rows(&rebuild_pos)?;
            df_gpu.log_q_dev.upload_at_async(0, &rq, stream)?;
            df_gpu.log_d_dev.upload_at_async(0, &rd, stream)?;
            df_gpu.rebuild_pos_dev.upload_at_async(0, &rebuild_pos, stream)?;
            {
                let mut iq = df_gpu.log_q_dev.as_device_ptr();
                let mut id = df_gpu.log_d_dev.as_device_ptr();
                let mut of = df_gpu.h_buf.as_device_ptr();
                let mut oq = df_gpu.xn_q8.as_device_ptr();
                let mut mi = pre_m as i32;
                let mut hi = n as i32;
                let mut p = [
                    &mut iq as *mut u64 as *mut c_void,
                    &mut id as *mut u64 as *mut c_void,
                    &mut of as *mut u64 as *mut c_void,
                    &mut oq as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut hi as *mut i32 as *mut c_void,
                ];
                let gx = (((pre_m * nb) + 3) / 4) as u32;
                // SAFETY: Argument types match k_dflash2_unpack_log_q8_0 ABI.
                unsafe {
                    k.dflash2_unpack_log_q8_0
                        .launch((gx, 1, 1), (128, 1, 1), 0, stream, &mut p)?;
                }
            }
            launch_dflash2_ingest_h_ctx(
                &df_gpu,
                k,
                df_gpu.h_buf.as_device_ptr(),
                df_gpu.xn_q8.as_device_ptr(),
                pre_m,
                df_gpu.rebuild_pos_dev.as_device_ptr(),
                0,
                stream,
            )?;
        } else {
            launch_dflash2_ingest_h_ctx(
                &df_gpu,
                k,
                df_gpu.h_buf.as_device_ptr(),
                df_gpu.xn_q8.as_device_ptr(),
                pre_m,
                0,
                0,
                stream,
            )?;
        }

        let rem_m = n_ctx - pre_m;
        let d_rem_taps = ctx.alloc_bytes(rem_m * cfg.tap_dim() * 4)?;
        d_rem_taps.upload_async(&taps_f32[pre_m * cfg.tap_dim()..], stream)?;
        if df_gpu.layout.fc.dtype != Dflash2Dtype::F32 {
            let tap_dim = cfg.tap_dim();
            let n_blks = (rem_m * tap_dim) / 32;
            let mut src = d_rem_taps.as_device_ptr();
            let mut dst = df_gpu.taps_q8_tmp.as_device_ptr();
            let mut rows_i = rem_m as i32;
            let mut ki = tap_dim as i32;
            let mut p = [
                &mut src as *mut u64 as *mut c_void,
                &mut dst as *mut u64 as *mut c_void,
                &mut rows_i as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_quantize_q8_1(x, dst, rows, K) ABI.
            unsafe {
                k.quantize_q8_1.launch(
                    (((n_blks + 3) / 4) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        launch_dflash2_linear(
            k,
            df_gpu.blob.as_device_ptr(),
            df_gpu.layout.fc,
            d_rem_taps.as_device_ptr(),
            df_gpu.taps_q8_tmp.as_device_ptr(),
            df_gpu.xn_f32.as_device_ptr(),
            rem_m,
            stream,
        )?;
        launch_dflash2_rmsnorm_q8_1(
            k,
            df_gpu.xn_f32.as_device_ptr(),
            df_gpu.tensor_ptr(df_gpu.layout.hidden_norm),
            df_gpu.h_buf.as_device_ptr(),
            df_gpu.xn_q8.as_device_ptr(),
            rem_m,
            n,
            cfg.eps as f32,
            stream,
        )?;
        launch_dflash2_ingest_h_ctx(
            &df_gpu,
            k,
            df_gpu.h_buf.as_device_ptr(),
            df_gpu.xn_q8.as_device_ptr(),
            rem_m,
            0,
            pre_m,
            stream,
        )?;

        let anchor_tok = 3i32;
        let block_size = 8usize;
        let draft_rows = block_size - 1;
        let c_lo = n_ctx.saturating_sub(cfg.window.saturating_sub(1));
        let c_len = n_ctx - c_lo;
        let mut step = Dflash2StepParams {
            tok_ids: [cfg.mask_token; 8],
            start_pos: n_ctx as i32,
            c_lo: c_lo as i32,
            c_len: c_len as i32,
            anchor_tok,
            pad: [0, if causal { 1 } else { 0 }, 0, 0],
        };
        step.tok_ids[0] = anchor_tok;
        df_gpu.step_params.upload_async(&[step], stream)?;

        let fallback_logits = ctx.alloc_bytes(draft_rows * cfg.vocab * 4)?;
        stream.begin_capture()?;
        let cap_res = launch_dflash2_draft_graph_body(
            &df_gpu,
            k,
            &token_embd,
            &output_weight,
            block_size,
            fallback_logits.as_device_ptr(),
            stream,
        );
        if let Err(e) = cap_res {
            let _ = stream.end_capture_instantiate();
            return Err(e);
        }
        let exec = stream.end_capture_instantiate()?;
        exec.launch(stream)?;

        let mut got_h = vec![0.0f32; block_size * n];
        let mut got_path = vec![0i32; draft_rows];
        let mut got_top1 = vec![0i32; draft_rows];
        let mut got_probs = vec![0.0f32; draft_rows];
        df_gpu.final_h_f32.download_async(&mut got_h, stream)?;
        df_gpu.out_path.download_async(&mut got_path, stream)?;
        df_gpu.out_top1.download_async(&mut got_top1, stream)?;
        df_gpu.out_probs.download_async(&mut got_probs, stream)?;
        stream.synchronize()?;

        let embed_fn = |tok: i32| -> Vec<f64> {
            let r = tok as usize;
            emb_f32[r * n..(r + 1) * n]
                .iter()
                .map(|&v| v as f64)
                .collect()
        };
        let head_fn = |h_row: &[f64]| -> Vec<f64> {
            let mut lg = vec![0.0f64; cfg.vocab];
            for v in 0..cfg.vocab {
                let mut acc = 0.0f64;
                for c in 0..n {
                    acc += h_row[c] * head_ref_f64[v * n + c];
                }
                lg[v] = acc;
            }
            lg
        };

        let oracle_f64 = dflash2_forward_f64(
            &pack,
            &ctx_f64,
            n_ctx,
            anchor_tok,
            block_size,
            embed_fn,
            head_fn,
            dv.as_ref().map(|d| d.ids.as_slice()),
        )?;

        let oracle_strict = if mat_dt == Dflash2Dtype::F32 && !do_log_roundtrip {
            oracle_f64.clone()
        } else {
            let q8_mode = Dflash2OracleMode::GpuQ8_1 {
                log_roundtrip_prefix: if do_log_roundtrip { pre_m } else { 0 },
                quantize_head_act: use_pruned,
            };
            let ctx_q8 = dflash2_build_context_with_mode(&pack, &taps_f64, n_ctx, q8_mode)?;
            dflash2_forward_with_mode(
                &pack,
                &ctx_q8,
                n_ctx,
                anchor_tok,
                block_size,
                embed_fn,
                head_fn,
                dv.as_ref().map(|d| d.ids.as_slice()),
                q8_mode,
            )?
        };

        let mut sq_err_strict = 0.0f64;
        let mut sq_ref_strict = 0.0f64;
        let mut sq_err_f64 = 0.0f64;
        let mut sq_ref_f64 = 0.0f64;
        for i in 0..got_h.len() {
            let es = got_h[i] as f64 - oracle_strict.final_hidden[i];
            sq_err_strict += es * es;
            sq_ref_strict += oracle_strict.final_hidden[i] * oracle_strict.final_hidden[i];
            let ef = got_h[i] as f64 - oracle_f64.final_hidden[i];
            sq_err_f64 += ef * ef;
            sq_ref_f64 += oracle_f64.final_hidden[i] * oracle_f64.final_hidden[i];
        }
        let rel_l2_strict = (sq_err_strict / sq_ref_strict.max(1e-12)).sqrt();
        let rel_l2_f64 = (sq_err_f64 / sq_ref_f64.max(1e-12)).sqrt();
        if rel_l2_strict > 1e-3 {
            return Err(format!(
                "dflash2_gpu case={ci} ({mat_dt:?}/{cb_dt:?} pruned={use_pruned}) strict rel_l2={rel_l2_strict:.3e} > 1e-3"
            ));
        }
        if rel_l2_f64 > 6e-2 {
            return Err(format!(
                "dflash2_gpu case={ci} ({mat_dt:?}/{cb_dt:?} pruned={use_pruned}) f64 sanity rel_l2={rel_l2_f64:.3e} > 6e-2"
            ));
        }
        if got_top1 != oracle_strict.top1 || got_path != oracle_strict.path {
            return Err(format!(
                "dflash2_gpu case={ci} token mismatch got_top1={got_top1:?} ref_top1={:?} got_path={got_path:?} ref_path={:?}",
                oracle_strict.top1, oracle_strict.path
            ));
        }
        for i in 0..draft_rows {
            let dp = ((got_probs[i] as f64) - oracle_strict.probs[i]).abs();
            if dp > 2e-3 {
                return Err(format!(
                    "dflash2_gpu case={ci} prob[{i}] mismatch got={} ref={}",
                    got_probs[i], oracle_strict.probs[i]
                ));
            }
        }
    }
    Ok(())
}

pub(super) fn verify_wave13b_zero_replay_and_mt80(
    ctx: &CudaContext,
    k: &Kernels,
    stream: &CudaStream,
) -> Result<(), String> {
    {
        let h_k = 2usize;
        let h_v = 4usize;
        let conv_ch = (2 * h_k + h_v) * 128;
        let m_full = 7usize;
        let n_keep = 3usize;
        let eps = 1e-6f32;
        let s_elems = h_v * 128 * 128;
        let c_elems = 3 * conv_ch;

        let s_init = df2_synth_vec(0x7101, s_elems, 0.25);
        let c_init = df2_synth_vec(0x7102, c_elems, 0.35);
        let qkv_in = df2_synth_vec(0x7103, m_full * conv_ch, 0.4);
        let beta_raw = df2_synth_vec(0x7104, m_full * h_v, 0.8);
        let alpha_raw = df2_synth_vec(0x7105, m_full * h_v, 0.6);
        let conv_w = df2_synth_vec(0x7106, conv_ch * 4, 0.3);
        let dt_bias = df2_synth_vec(0x7107, h_v, 0.2);
        let ssm_a: Vec<f32> = (0..h_v).map(|i| -0.15 - 0.07 * i as f32).collect();

        let d_s_live = ctx.alloc_bytes(s_elems * 4)?;
        let d_c_live = ctx.alloc_bytes(c_elems * 4)?;
        let d_s_sh = ctx.alloc_bytes(s_elems * 4)?;
        let d_c_sh = ctx.alloc_bytes(c_elems * 4)?;
        let d_qkv_in = ctx.alloc_bytes(m_full * conv_ch * 4)?;
        let d_beta_raw = ctx.alloc_bytes(m_full * h_v * 4)?;
        let d_alpha_raw = ctx.alloc_bytes(m_full * h_v * 4)?;
        let d_cw = ctx.alloc_bytes(conv_ch * 4 * 4)?;
        let d_db = ctx.alloc_bytes(h_v * 4)?;
        let d_sa = ctx.alloc_bytes(h_v * 4)?;
        let d_qkv_silu = ctx.alloc_bytes(m_full * conv_ch * 4)?;
        let d_beta = ctx.alloc_bytes(m_full * h_v * 4)?;
        let d_g = ctx.alloc_bytes(m_full * h_v * 4)?;
        let d_o = ctx.alloc_bytes(m_full * h_v * 128 * 4)?;

        d_qkv_in.upload_async(&qkv_in, stream)?;
        d_beta_raw.upload_async(&beta_raw, stream)?;
        d_alpha_raw.upload_async(&alpha_raw, stream)?;
        d_cw.upload_async(&conv_w, stream)?;
        d_db.upload_async(&dt_bias, stream)?;
        d_sa.upload_async(&ssm_a, stream)?;

        let run_gdn_steps = |steps: usize, st: &CudaStream| -> Result<(), String> {
            let grid_conv = ((conv_ch + 255) / 256) as u32;
            {
                let mut qi = d_qkv_in.as_device_ptr();
                let mut cw = d_cw.as_device_ptr();
                let mut cs = d_c_live.as_device_ptr();
                let mut qo = d_qkv_silu.as_device_ptr();
                let mut mi = steps as i32;
                let mut cc = conv_ch as i32;
                let mut p = [
                    &mut qi as *mut u64 as *mut c_void,
                    &mut cw as *mut u64 as *mut c_void,
                    &mut cs as *mut u64 as *mut c_void,
                    &mut qo as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut cc as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_gdn_conv1d_silu ABI.
                unsafe {
                    k.gdn_conv1d_silu
                        .launch((grid_conv, 1, 1), (256, 1, 1), 0, st, &mut p)?;
                }
            }
            {
                let mut qs = d_qkv_silu.as_device_ptr();
                let mut br = d_beta_raw.as_device_ptr();
                let mut ar = d_alpha_raw.as_device_ptr();
                let mut db = d_db.as_device_ptr();
                let mut sa = d_sa.as_device_ptr();
                let mut bo = d_beta.as_device_ptr();
                let mut go = d_g.as_device_ptr();
                let mut mi = steps as i32;
                let mut hki = h_k as i32;
                let mut hvi = h_v as i32;
                let mut cc = conv_ch as i32;
                let mut ep = eps;
                let mut p = [
                    &mut qs as *mut u64 as *mut c_void,
                    &mut br as *mut u64 as *mut c_void,
                    &mut ar as *mut u64 as *mut c_void,
                    &mut db as *mut u64 as *mut c_void,
                    &mut sa as *mut u64 as *mut c_void,
                    &mut bo as *mut u64 as *mut c_void,
                    &mut go as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut hki as *mut i32 as *mut c_void,
                    &mut hvi as *mut i32 as *mut c_void,
                    &mut cc as *mut i32 as *mut c_void,
                    &mut ep as *mut f32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_gdn_l2norm_qk_and_gates ABI.
                unsafe {
                    k.gdn_l2norm_qk_and_gates.launch(
                        ((2 * h_k + 1) as u32, steps as u32, 1),
                        (128, 1, 1),
                        0,
                        st,
                        &mut p,
                    )?;
                }
            }
            for t in 0..steps {
                let mut qs = d_qkv_silu.as_device_ptr();
                let mut bo = d_beta.as_device_ptr();
                let mut go = d_g.as_device_ptr();
                let mut sp = d_s_live.as_device_ptr();
                let mut oo = d_o.as_device_ptr();
                let mut ti = t as i32;
                let mut hki = h_k as i32;
                let mut hvi = h_v as i32;
                let mut cc = conv_ch as i32;
                let mut rm = 0i32;
                let mut p = [
                    &mut qs as *mut u64 as *mut c_void,
                    &mut bo as *mut u64 as *mut c_void,
                    &mut go as *mut u64 as *mut c_void,
                    &mut sp as *mut u64 as *mut c_void,
                    &mut oo as *mut u64 as *mut c_void,
                    &mut ti as *mut i32 as *mut c_void,
                    &mut hki as *mut i32 as *mut c_void,
                    &mut hvi as *mut i32 as *mut c_void,
                    &mut cc as *mut i32 as *mut c_void,
                    &mut rm as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_gdn_state_update_step ABI.
                unsafe {
                    k.gdn_state_update_step.launch(
                        ((h_v * 4) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        st,
                        &mut p,
                    )?;
                }
            }
            Ok(())
        };

        d_s_live.upload_async(&s_init, stream)?;
        d_c_live.upload_async(&c_init, stream)?;
        run_gdn_steps(n_keep, stream)?;
        let mut ref_s = vec![0.0f32; s_elems];
        let mut ref_c = vec![0.0f32; c_elems];
        d_s_live.download_async(&mut ref_s, stream)?;
        d_c_live.download_async(&mut ref_c, stream)?;
        stream.synchronize()?;

        d_s_live.upload_async(&s_init, stream)?;
        d_c_live.upload_async(&c_init, stream)?;
        d_s_sh.copy_from_dev_async(0, d_s_live.as_device_ptr(), s_elems * 4, stream)?;
        d_c_sh.copy_from_dev_async(0, d_c_live.as_device_ptr(), c_elems * 4, stream)?;
        run_gdn_steps(m_full, stream)?;

        let mut dirty_s = vec![0.0f32; s_elems];
        d_s_live.download_async(&mut dirty_s, stream)?;
        stream.synchronize()?;
        let dirty_diff = dirty_s
            .iter()
            .zip(ref_s.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        if dirty_diff <= 1e-4 {
            return Err(format!(
                "wave13b gdn_replay precondition failed: dirty_diff={dirty_diff}"
            ));
        }

        stream.begin_capture()?;
        let cap_res = (|| -> Result<(), String> {
            d_s_live.copy_from_dev_async(0, d_s_sh.as_device_ptr(), s_elems * 4, stream)?;
            d_c_live.copy_from_dev_async(0, d_c_sh.as_device_ptr(), c_elems * 4, stream)?;
            run_gdn_steps(n_keep, stream)
        })();
        if let Err(e) = cap_res {
            let _ = stream.end_capture_instantiate();
            return Err(e);
        }
        let exec = stream.end_capture_instantiate()?;
        exec.launch(stream)?;

        let mut got_s = vec![0.0f32; s_elems];
        let mut got_c = vec![0.0f32; c_elems];
        d_s_live.download_async(&mut got_s, stream)?;
        d_c_live.download_async(&mut got_c, stream)?;
        stream.synchronize()?;

        let max_s_diff = got_s
            .iter()
            .zip(ref_s.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        let max_c_diff = got_c
            .iter()
            .zip(ref_c.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        if max_s_diff > 1e-5 || max_c_diff > 1e-5 {
            return Err(format!(
                "wave13b gdn_replay parity failed max_s_diff={max_s_diff:.3e} max_c_diff={max_c_diff:.3e}"
            ));
        }
    }

    {
        let hc_dim = 512usize;
        let m_full = 7usize;
        let n_keep = 3usize;
        let h_elems = 9 * hc_dim;
        let hist_init = df2_synth_vec(0x7201, h_elems, 0.3);
        let normed = df2_synth_vec(0x7202, m_full * hc_dim, 0.4);
        let gated = df2_synth_vec(0x7203, m_full * hc_dim, 0.25);
        let conv_w = df2_synth_vec(0x7204, hc_dim * 4, 0.2);

        let d_h_live = ctx.alloc_bytes(h_elems * 4)?;
        let d_h_sh = ctx.alloc_bytes(h_elems * 4)?;
        let d_norm = ctx.alloc_bytes(m_full * hc_dim * 4)?;
        let d_gate = ctx.alloc_bytes(m_full * hc_dim * 4)?;
        let d_cw = ctx.alloc_bytes(hc_dim * 4 * 4)?;
        let d_rh = ctx.alloc_bytes(m_full * hc_dim * 4)?;

        d_norm.upload_async(&normed, stream)?;
        d_gate.upload_async(&gated, stream)?;
        d_cw.upload_async(&conv_w, stream)?;
        d_rh.memset_zero_async(0, m_full * hc_dim * 4, stream)?;

        let run_ple = |steps: usize, g_ptr: u64| -> Result<(), String> {
            let mut no = d_norm.as_device_ptr();
            let mut go = g_ptr;
            let mut cw = d_cw.as_device_ptr();
            let mut hs = d_h_live.as_device_ptr();
            let mut rh = d_rh.as_device_ptr();
            let mut mi = steps as i32;
            let mut ch = hc_dim as i32;
            let mut p = [
                &mut no as *mut u64 as *mut c_void,
                &mut go as *mut u64 as *mut c_void,
                &mut cw as *mut u64 as *mut c_void,
                &mut hs as *mut u64 as *mut c_void,
                &mut rh as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ch as *mut i32 as *mut c_void,
            ];
            let gx = ((hc_dim + 255) / 256) as u32;
            // SAFETY: Argument types match k_ple_dilated_conv_add ABI.
            unsafe {
                k.ple_dilated_conv_add
                    .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut p)
            }
        };

        d_h_live.upload_async(&hist_init, stream)?;
        run_ple(n_keep, d_gate.as_device_ptr())?;
        let mut ref_h = vec![0.0f32; h_elems];
        d_h_live.download_async(&mut ref_h, stream)?;
        stream.synchronize()?;

        d_h_live.upload_async(&hist_init, stream)?;
        d_h_sh.copy_from_dev_async(0, d_h_live.as_device_ptr(), h_elems * 4, stream)?;
        run_ple(m_full, d_gate.as_device_ptr())?;
        d_h_live.copy_from_dev_async(0, d_h_sh.as_device_ptr(), h_elems * 4, stream)?;
        run_ple(n_keep, d_norm.as_device_ptr())?;

        let mut got_h = vec![0.0f32; h_elems];
        d_h_live.download_async(&mut got_h, stream)?;
        stream.synchronize()?;
        let max_ple_diff = got_h
            .iter()
            .zip(ref_h.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        if max_ple_diff > 1e-5 {
            return Err(format!(
                "wave13b ple_replay parity failed max_ple_diff={max_ple_diff:.3e}"
            ));
        }
    }

    {
        let m_mt = 8usize;
        let k_top = 10usize;
        let total = m_mt * k_top;
        let d_dim = 256usize;
        let n_exp = 128usize;

        let mut ids = vec![0i32; total];
        let mut wts = vec![0.0f32; total];
        for i in 0..total {
            ids[i] = if i < 70 {
                i as i32
            } else if i < 77 {
                (i - 70) as i32
            } else {
                (100 + (i - 77)) as i32
            };
            wts[i] = 0.05 + 0.003 * (i as f32);
        }
        let mut g_tbl = vec![0u64; n_exp];
        let mut u_tbl = vec![0u64; n_exp];
        let mut d_tbl = vec![0u64; n_exp];
        for e in 0..80 {
            g_tbl[e] = 0x1000_0000 + (e as u64) * 64;
            u_tbl[e] = 0x2000_0000 + (e as u64) * 64;
            d_tbl[e] = 0x3000_0000 + (e as u64) * 64;
        }
        let x_in = df2_synth_vec(0x7301, m_mt * d_dim, 0.5);

        let d_x = ctx.alloc_bytes(m_mt * d_dim * 4)?;
        let d_ids = ctx.alloc_bytes(total * 4)?;
        let d_wts = ctx.alloc_bytes(total * 4)?;
        let d_gt = ctx.alloc_bytes(n_exp * 8)?;
        let d_ut = ctx.alloc_bytes(n_exp * 8)?;
        let d_dt = ctx.alloc_bytes(n_exp * 8)?;
        let d_grps = ctx.alloc_bytes((total + 1) * core::mem::size_of::<MoeGroupDesc>())?;
        let d_xo = ctx.alloc_bytes(m_mt * d_dim * 4)?;
        let d_io = ctx.alloc_bytes(total * 4)?;
        let d_wo = ctx.alloc_bytes(total * 4)?;
        let d_seq = ctx.alloc_bytes(4)?;

        d_x.upload_async(&x_in, stream)?;
        d_ids.upload_async(&ids, stream)?;
        d_wts.upload_async(&wts, stream)?;
        d_gt.upload_async(&g_tbl, stream)?;
        d_ut.upload_async(&u_tbl, stream)?;
        d_dt.upload_async(&d_tbl, stream)?;
        d_seq.upload_async(&[5u32], stream)?;
        d_xo.memset_zero_async(0, m_mt * d_dim * 4, stream)?;

        {
            let mut xp = d_x.as_device_ptr();
            let mut ip = d_ids.as_device_ptr();
            let mut wp = d_wts.as_device_ptr();
            let mut gt = d_gt.as_device_ptr();
            let mut ut = d_ut.as_device_ptr();
            let mut dt = d_dt.as_device_ptr();
            let mut gp = d_grps.as_device_ptr();
            let mut xo = d_xo.as_device_ptr();
            let mut io = d_io.as_device_ptr();
            let mut wo = d_wo.as_device_ptr();
            let mut sq = d_seq.as_device_ptr();
            let mut mi = m_mt as i32;
            let mut di = d_dim as i32;
            let mut ki = k_top as i32;
            let mut p = [
                &mut xp as *mut u64 as *mut c_void,
                &mut ip as *mut u64 as *mut c_void,
                &mut wp as *mut u64 as *mut c_void,
                &mut gt as *mut u64 as *mut c_void,
                &mut ut as *mut u64 as *mut c_void,
                &mut dt as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut xo as *mut u64 as *mut c_void,
                &mut io as *mut u64 as *mut c_void,
                &mut wo as *mut u64 as *mut c_void,
                &mut sq as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_doorbell_publish_res_mt ABI.
            unsafe {
                k.doorbell_publish_res_mt
                    .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }

        let mut got_grps = vec![MoeGroupDesc::default(); total + 1];
        let gbytes = (total + 1) * core::mem::size_of::<MoeGroupDesc>();
        // SAFETY: MoeGroupDesc is repr(C) POD matching device struct layout.
        let gslice =
            unsafe { core::slice::from_raw_parts_mut(got_grps.as_mut_ptr() as *mut u8, gbytes) };
        d_grps.download_async(gslice, stream)?;
        let mut got_xo = vec![0.0f32; m_mt * d_dim];
        let mut got_io = vec![0i32; total];
        let mut got_wo = vec![0.0f32; total];
        let mut got_seq = [0u32; 1];
        d_xo.download_async(&mut got_xo, stream)?;
        d_io.download_async(&mut got_io, stream)?;
        d_wo.download_async(&mut got_wo, stream)?;
        d_seq.download_async(&mut got_seq, stream)?;
        stream.synchronize()?;

        if got_seq[0] != 6
            || got_grps[total].m_cnt != 70
            || got_grps[total].mid_base != 1
            || got_io != ids
            || got_wo != wts
            || got_xo != x_in
        {
            return Err(format!(
                "wave13b doorbell_publish_res_mt M=8 K=10 mismatch seq={} n_g={} miss={}",
                got_seq[0], got_grps[total].m_cnt, got_grps[total].mid_base
            ));
        }
        let mut tot_cnt = 0i32;
        for gi in 0..70 {
            if got_grps[gi].mid_base != tot_cnt {
                return Err(format!(
                    "wave13b doorbell_publish_res_mt mid_base mismatch gi={gi} got={} exp={tot_cnt}",
                    got_grps[gi].mid_base
                ));
            }
            tot_cnt += got_grps[gi].m_cnt;
        }
        if tot_cnt != 77 {
            return Err(format!(
                "wave13b doorbell_publish_res_mt resident count={tot_cnt} != 77"
            ));
        }

        let ids_all_res: Vec<i32> = (0..total as i32).collect();
        d_ids.upload_async(&ids_all_res, stream)?;
        {
            let mut ip = d_ids.as_device_ptr();
            let mut wp = d_wts.as_device_ptr();
            let mut gt = d_gt.as_device_ptr();
            let mut ut = d_ut.as_device_ptr();
            let mut dt = d_dt.as_device_ptr();
            let mut gp = d_grps.as_device_ptr();
            let mut mi = m_mt as i32;
            let mut ki = k_top as i32;
            let mut p = [
                &mut ip as *mut u64 as *mut c_void,
                &mut wp as *mut u64 as *mut c_void,
                &mut gt as *mut u64 as *mut c_void,
                &mut ut as *mut u64 as *mut c_void,
                &mut dt as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_moe_build_resident_groups ABI.
            unsafe {
                k.moe_build_resident_groups
                    .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }
        // SAFETY: MoeGroupDesc is repr(C) POD matching device struct layout.
        let gslice2 =
            unsafe { core::slice::from_raw_parts_mut(got_grps.as_mut_ptr() as *mut u8, gbytes) };
        d_grps.download_async(gslice2, stream)?;
        stream.synchronize()?;
        if got_grps[total].m_cnt != 80 || got_grps[79].mid_base != 79 || got_grps[79].m_cnt != 1 {
            return Err(format!(
                "wave13b moe_build_resident_groups M=8 K=10 mismatch n_g={} last=({},{})",
                got_grps[total].m_cnt, got_grps[79].mid_base, got_grps[79].m_cnt
            ));
        }
    }
    Ok(())
}

pub(super) fn verify_wave14a_kernels(
    ctx: &CudaContext,
    k: &Kernels,
    stream: &CudaStream,
) -> Result<(), String> {
    {
        let h_k = 2usize;
        let h_v = 4usize;
        let conv_ch = (2 * h_k + h_v) * 128;
        let m_full = 4usize;
        let n_keep = 2usize;
        let eps = 1e-6f32;
        let s_elems = h_v * 128 * 128;
        let c_elems = 3 * conv_ch;
        let hc_dim = 256usize;
        let ple_hist_elems = 9 * hc_dim;
        let start_pos = 3i32;

        let s_init = df2_synth_vec(0x1401, s_elems, 0.25);
        let c_init = df2_synth_vec(0x1402, c_elems, 0.35);
        let qkv_in = df2_synth_vec(0x1403, m_full * conv_ch, 0.4);
        let beta_raw = df2_synth_vec(0x1404, m_full * h_v, 0.8);
        let alpha_raw = df2_synth_vec(0x1405, m_full * h_v, 0.6);
        let conv_w = df2_synth_vec(0x1406, conv_ch * 4, 0.3);
        let dt_bias = df2_synth_vec(0x1407, h_v, 0.2);
        let ssm_a: Vec<f32> = (0..h_v).map(|i| -0.15 - 0.07 * i as f32).collect();
        let ple_hist_init = df2_synth_vec(0x1408, ple_hist_elems, 0.3);
        let ple_normed = df2_synth_vec(0x1409, m_full * hc_dim, 0.4);
        let qsa_ring_init = df2_synth_vec(0x140a, 4 * 128, 0.25);
        let qsa_k_raw = df2_synth_vec(0x140b, m_full * 128, 0.35);

        let d_s_live = ctx.alloc_bytes(s_elems * 4)?;
        let d_c_live = ctx.alloc_bytes(c_elems * 4)?;
        let d_qkv_in = ctx.alloc_bytes(m_full * conv_ch * 4)?;
        let d_beta_raw = ctx.alloc_bytes(m_full * h_v * 4)?;
        let d_alpha_raw = ctx.alloc_bytes(m_full * h_v * 4)?;
        let d_cw = ctx.alloc_bytes(conv_ch * 4 * 4)?;
        let d_db = ctx.alloc_bytes(h_v * 4)?;
        let d_sa = ctx.alloc_bytes(h_v * 4)?;
        let d_qkv_silu = ctx.alloc_bytes(m_full * conv_ch * 4)?;
        let d_beta = ctx.alloc_bytes(m_full * h_v * 4)?;
        let d_g = ctx.alloc_bytes(m_full * h_v * 4)?;
        let d_o = ctx.alloc_bytes(m_full * h_v * 128 * 4)?;

        let d_rep_qkv = ctx.alloc_bytes(8 * conv_ch * 4)?;
        let d_rep_beta = ctx.alloc_bytes(8 * h_v * 4)?;
        let d_rep_alpha = ctx.alloc_bytes(8 * h_v * 4)?;
        let d_beta_all = ctx.alloc_bytes(8 * h_v * 4)?;
        let d_g_all = ctx.alloc_bytes(8 * h_v * 4)?;

        let d_ple_hist = ctx.alloc_bytes(ple_hist_elems * 4)?;
        let d_ple_norm = ctx.alloc_bytes(m_full * hc_dim * 4)?;
        let d_qsa_ring = ctx.alloc_bytes(4 * 128 * 4)?;
        let d_qsa_k_raw = ctx.alloc_bytes(m_full * 128 * 4)?;

        d_qkv_in.upload_async(&qkv_in, stream)?;
        d_beta_raw.upload_async(&beta_raw, stream)?;
        d_alpha_raw.upload_async(&alpha_raw, stream)?;
        d_cw.upload_async(&conv_w, stream)?;
        d_db.upload_async(&dt_bias, stream)?;
        d_sa.upload_async(&ssm_a, stream)?;
        d_ple_hist.upload_async(&ple_hist_init, stream)?;
        d_ple_norm.upload_async(&ple_normed, stream)?;
        d_qsa_ring.upload_async(&qsa_ring_init, stream)?;
        d_qsa_k_raw.upload_async(&qsa_k_raw, stream)?;

        let run_ref_mut = |steps: usize| -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
            d_s_live.upload_async(&s_init, stream)?;
            d_c_live.upload_async(&c_init, stream)?;
            let grid_conv = ((conv_ch + 255) / 256) as u32;
            {
                let mut qi = d_qkv_in.as_device_ptr();
                let mut cw = d_cw.as_device_ptr();
                let mut cs = d_c_live.as_device_ptr();
                let mut qo = d_qkv_silu.as_device_ptr();
                let mut mi = steps as i32;
                let mut cc = conv_ch as i32;
                let mut p = [
                    &mut qi as *mut u64 as *mut c_void,
                    &mut cw as *mut u64 as *mut c_void,
                    &mut cs as *mut u64 as *mut c_void,
                    &mut qo as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut cc as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_gdn_conv1d_silu ABI.
                unsafe {
                    k.gdn_conv1d_silu
                        .launch((grid_conv, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }
            {
                let mut qs = d_qkv_silu.as_device_ptr();
                let mut br = d_beta_raw.as_device_ptr();
                let mut ar = d_alpha_raw.as_device_ptr();
                let mut db = d_db.as_device_ptr();
                let mut sa = d_sa.as_device_ptr();
                let mut bo = d_beta.as_device_ptr();
                let mut go = d_g.as_device_ptr();
                let mut mi = steps as i32;
                let mut hki = h_k as i32;
                let mut hvi = h_v as i32;
                let mut cc = conv_ch as i32;
                let mut ep = eps;
                let mut p = [
                    &mut qs as *mut u64 as *mut c_void,
                    &mut br as *mut u64 as *mut c_void,
                    &mut ar as *mut u64 as *mut c_void,
                    &mut db as *mut u64 as *mut c_void,
                    &mut sa as *mut u64 as *mut c_void,
                    &mut bo as *mut u64 as *mut c_void,
                    &mut go as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut hki as *mut i32 as *mut c_void,
                    &mut hvi as *mut i32 as *mut c_void,
                    &mut cc as *mut i32 as *mut c_void,
                    &mut ep as *mut f32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_gdn_l2norm_qk_and_gates ABI.
                unsafe {
                    k.gdn_l2norm_qk_and_gates.launch(
                        ((2 * h_k + 1) as u32, steps as u32, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            }
            for t in 0..steps {
                let mut qs = d_qkv_silu.as_device_ptr();
                let mut bo = d_beta.as_device_ptr();
                let mut go = d_g.as_device_ptr();
                let mut sp = d_s_live.as_device_ptr();
                let mut oo = d_o.as_device_ptr();
                let mut ti = t as i32;
                let mut hki = h_k as i32;
                let mut hvi = h_v as i32;
                let mut cc = conv_ch as i32;
                let mut rm = 0i32;
                let mut p = [
                    &mut qs as *mut u64 as *mut c_void,
                    &mut bo as *mut u64 as *mut c_void,
                    &mut go as *mut u64 as *mut c_void,
                    &mut sp as *mut u64 as *mut c_void,
                    &mut oo as *mut u64 as *mut c_void,
                    &mut ti as *mut i32 as *mut c_void,
                    &mut hki as *mut i32 as *mut c_void,
                    &mut hvi as *mut i32 as *mut c_void,
                    &mut cc as *mut i32 as *mut c_void,
                    &mut rm as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_gdn_state_update_step ABI.
                unsafe {
                    k.gdn_state_update_step.launch(
                        ((h_v * 4) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            }
            let mut out_s = vec![0.0f32; s_elems];
            let mut out_c = vec![0.0f32; c_elems];
            let mut out_o = vec![0.0f32; steps * h_v * 128];
            d_s_live.download_async(&mut out_s, stream)?;
            d_c_live.download_async(&mut out_c, stream)?;
            d_o.download_at_async(0, &mut out_o, stream)?;
            stream.synchronize()?;
            Ok((out_s, out_c, out_o))
        };

        let (_, _, ref_o_4) = run_ref_mut(m_full)?;
        let (ref_s_2, ref_c_2, _) = run_ref_mut(n_keep)?;

        d_s_live.upload_async(&s_init, stream)?;
        d_c_live.upload_async(&c_init, stream)?;
        let mut desc = BatchStepDesc::default();
        desc.n_segs = 1;
        desc.segs[0] = BatchSegDesc {
            slot_id: 0,
            row_off: 0,
            row_len: m_full as i32,
            start_pos,
            write_back: 0,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        let d_desc = ctx.alloc_bytes(core::mem::size_of::<BatchStepDesc>())?;
        d_desc.upload_async(&[desc], stream)?;
        let d_s_ptrs = ctx.alloc_bytes(8)?;
        let d_c_ptrs = ctx.alloc_bytes(8)?;
        let d_rq_ptrs = ctx.alloc_bytes(8)?;
        let d_rb_ptrs = ctx.alloc_bytes(8)?;
        let d_ra_ptrs = ctx.alloc_bytes(8)?;
        d_s_ptrs.upload_async(&[d_s_live.as_device_ptr()], stream)?;
        d_c_ptrs.upload_async(&[d_c_live.as_device_ptr()], stream)?;
        d_rq_ptrs.upload_async(&[d_rep_qkv.as_device_ptr()], stream)?;
        d_rb_ptrs.upload_async(&[d_rep_beta.as_device_ptr()], stream)?;
        d_ra_ptrs.upload_async(&[d_rep_alpha.as_device_ptr()], stream)?;

        {
            let mut qi = d_qkv_in.as_device_ptr();
            let mut cw = d_cw.as_device_ptr();
            let mut cp = d_c_ptrs.as_device_ptr();
            let mut rp = d_rq_ptrs.as_device_ptr();
            let mut qo = d_qkv_silu.as_device_ptr();
            let mut dp = d_desc.as_device_ptr();
            let mut cc = conv_ch as i32;
            let mut p = [
                &mut qi as *mut u64 as *mut c_void,
                &mut cw as *mut u64 as *mut c_void,
                &mut cp as *mut u64 as *mut c_void,
                &mut rp as *mut u64 as *mut c_void,
                &mut qo as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
            ];
            let gx = ((conv_ch + 255) / 256) as u32;
            // SAFETY: Argument types match k_gdn_conv1d_silu_segs ABI.
            unsafe {
                k.gdn_conv1d_silu_segs
                    .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }
        {
            let mut br = d_beta_raw.as_device_ptr();
            let mut ar = d_alpha_raw.as_device_ptr();
            let mut bp = d_rb_ptrs.as_device_ptr();
            let mut ap = d_ra_ptrs.as_device_ptr();
            let mut dp = d_desc.as_device_ptr();
            let mut hvi = h_v as i32;
            let mut p = [
                &mut br as *mut u64 as *mut c_void,
                &mut ar as *mut u64 as *mut c_void,
                &mut bp as *mut u64 as *mut c_void,
                &mut ap as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_save_gates_segs ABI.
            unsafe {
                k.gdn_save_gates_segs
                    .launch((1, 1, 1), (128, 1, 1), 0, stream, &mut p)?;
            }
        }
        {
            let mut qs = d_qkv_silu.as_device_ptr();
            let mut br = d_beta_raw.as_device_ptr();
            let mut ar = d_alpha_raw.as_device_ptr();
            let mut db = d_db.as_device_ptr();
            let mut sa = d_sa.as_device_ptr();
            let mut bo = d_beta.as_device_ptr();
            let mut go = d_g.as_device_ptr();
            let mut mi = m_full as i32;
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut cc = conv_ch as i32;
            let mut ep = eps;
            let mut p = [
                &mut qs as *mut u64 as *mut c_void,
                &mut br as *mut u64 as *mut c_void,
                &mut ar as *mut u64 as *mut c_void,
                &mut db as *mut u64 as *mut c_void,
                &mut sa as *mut u64 as *mut c_void,
                &mut bo as *mut u64 as *mut c_void,
                &mut go as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hki as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
                &mut ep as *mut f32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_l2norm_qk_and_gates ABI.
            unsafe {
                k.gdn_l2norm_qk_and_gates.launch(
                    ((2 * h_k + 1) as u32, m_full as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut qs = d_qkv_silu.as_device_ptr();
            let mut bo = d_beta.as_device_ptr();
            let mut go = d_g.as_device_ptr();
            let mut sp = d_s_ptrs.as_device_ptr();
            let mut oo = d_o.as_device_ptr();
            let mut dp = d_desc.as_device_ptr();
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut cc = conv_ch as i32;
            let mut rm = 0i32;
            let mut p = [
                &mut qs as *mut u64 as *mut c_void,
                &mut bo as *mut u64 as *mut c_void,
                &mut go as *mut u64 as *mut c_void,
                &mut sp as *mut u64 as *mut c_void,
                &mut oo as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut hki as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
                &mut rm as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_window_verify_segs ABI.
            unsafe {
                k.gdn_window_verify_segs.launch(
                    ((h_v * 4) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        let mut s_after_verify = vec![0.0f32; s_elems];
        let mut c_after_verify = vec![0.0f32; c_elems];
        let mut got_o_4 = vec![0.0f32; m_full * h_v * 128];
        d_s_live.download_async(&mut s_after_verify, stream)?;
        d_c_live.download_async(&mut c_after_verify, stream)?;
        d_o.download_async(&mut got_o_4, stream)?;
        stream.synchronize()?;
        if s_after_verify != s_init || c_after_verify != c_init {
            return Err("wave14a non-mutating gdn_window_verify mutated live state".to_string());
        }
        let max_o_diff = got_o_4
            .iter()
            .zip(ref_o_4.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        if max_o_diff > 1e-5 {
            return Err(format!(
                "wave14a gdn_window_verify_segs parity failed max_diff={max_o_diff:.3e}"
            ));
        }

        let gdn_desc = GdnCommitLayerDesc {
            qkv_in_ptr: d_rep_qkv.as_device_ptr(),
            conv_w_ptr: d_cw.as_device_ptr(),
            conv_state_ptr: d_c_live.as_device_ptr(),
            beta_raw_ptr: d_rep_beta.as_device_ptr(),
            alpha_raw_ptr: d_rep_alpha.as_device_ptr(),
            dt_bias_ptr: d_db.as_device_ptr(),
            ssm_a_ptr: d_sa.as_device_ptr(),
            s_state_ptr: d_s_live.as_device_ptr(),
        };
        let ple_desc = PleCommitLayerDesc {
            normed_ptr: d_ple_norm.as_device_ptr(),
            hist_state_ptr: d_ple_hist.as_device_ptr(),
        };
        let qsa_desc = QsaCommitLayerDesc {
            k_idx_raw_ptr: d_qsa_k_raw.as_device_ptr(),
            k_raw_ring_ptr: d_qsa_ring.as_device_ptr(),
        };
        let qsa_null = QsaCommitLayerDesc::default();
        let d_gdn_descs = ctx.alloc_bytes(core::mem::size_of::<GdnCommitLayerDesc>())?;
        let d_ple_descs = ctx.alloc_bytes(core::mem::size_of::<PleCommitLayerDesc>())?;
        let d_qsa_descs = ctx.alloc_bytes(2 * core::mem::size_of::<QsaCommitLayerDesc>())?;
        d_gdn_descs.upload_async(&[gdn_desc], stream)?;
        d_ple_descs.upload_async(&[ple_desc], stream)?;
        d_qsa_descs.upload_async(&[qsa_desc, qsa_null], stream)?;

        {
            let mut lp = d_gdn_descs.as_device_ptr();
            let mut bp = d_beta_all.as_device_ptr();
            let mut gp = d_g_all.as_device_ptr();
            let mut dk = 0u64;
            let mut nk = n_keep as i32;
            let mut ng = 1i32;
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut cc = conv_ch as i32;
            let mut ep = eps;
            let mut p = [
                &mut lp as *mut u64 as *mut c_void,
                &mut bp as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut dk as *mut u64 as *mut c_void,
                &mut nk as *mut i32 as *mut c_void,
                &mut ng as *mut i32 as *mut c_void,
                &mut hki as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
                &mut ep as *mut f32 as *mut c_void,
            ];
            let gx = (2 * h_k + h_v + 1) as u32;
            // SAFETY: Argument types match k_gdn_commit_conv_l2_layers ABI.
            unsafe {
                k.gdn_commit_conv_l2_layers
                    .launch((gx, 1, 1), (128, 1, 1), 0, stream, &mut p)?;
            }
        }
        {
            let mut lp = d_gdn_descs.as_device_ptr();
            let mut bp = d_beta_all.as_device_ptr();
            let mut gp = d_g_all.as_device_ptr();
            let mut dk = 0u64;
            let mut nk = n_keep as i32;
            let mut ng = 1i32;
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut cc = conv_ch as i32;
            let mut rm = 0i32;
            let mut p = [
                &mut lp as *mut u64 as *mut c_void,
                &mut bp as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut dk as *mut u64 as *mut c_void,
                &mut nk as *mut i32 as *mut c_void,
                &mut ng as *mut i32 as *mut c_void,
                &mut hki as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
                &mut rm as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_commit_state_layers ABI.
            unsafe {
                k.gdn_commit_state_layers.launch(
                    ((h_v * 4) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut pp = d_ple_descs.as_device_ptr();
            let mut qp = d_qsa_descs.as_device_ptr();
            let mut dk = 0u64;
            let mut nk = n_keep as i32;
            let mut sp = start_pos;
            let mut np = 1i32;
            let mut nq = 2i32;
            let mut ch = hc_dim as i32;
            let mut p = [
                &mut pp as *mut u64 as *mut c_void,
                &mut qp as *mut u64 as *mut c_void,
                &mut dk as *mut u64 as *mut c_void,
                &mut nk as *mut i32 as *mut c_void,
                &mut sp as *mut i32 as *mut c_void,
                &mut np as *mut i32 as *mut c_void,
                &mut nq as *mut i32 as *mut c_void,
                &mut ch as *mut i32 as *mut c_void,
            ];
            let gx = ((hc_dim + 255) / 256) as u32;
            // SAFETY: Argument types match k_spec_commit_ple_qsa_layers ABI.
            unsafe {
                k.spec_commit_ple_qsa_layers
                    .launch((gx, 3, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }

        let mut got_s_2 = vec![0.0f32; s_elems];
        let mut got_c_2 = vec![0.0f32; c_elems];
        let mut got_ple = vec![0.0f32; ple_hist_elems];
        let mut got_qsa = vec![0.0f32; 4 * 128];
        d_s_live.download_async(&mut got_s_2, stream)?;
        d_c_live.download_async(&mut got_c_2, stream)?;
        d_ple_hist.download_async(&mut got_ple, stream)?;
        d_qsa_ring.download_async(&mut got_qsa, stream)?;
        stream.synchronize()?;

        let max_s_diff = got_s_2
            .iter()
            .zip(ref_s_2.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        let max_c_diff = got_c_2
            .iter()
            .zip(ref_c_2.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        if max_s_diff > 1e-5 || max_c_diff > 1e-6 {
            return Err(format!(
                "wave14a 3-launch GDN commit mismatch max_s={max_s_diff:.3e} max_c={max_c_diff:.3e}"
            ));
        }
        let mut ref_ple = ple_hist_init.clone();
        for t in 0..n_keep {
            for k_i in 0..8 {
                let src0 = (k_i + 1) * hc_dim;
                let dst0 = k_i * hc_dim;
                ref_ple.copy_within(src0..src0 + hc_dim, dst0);
            }
            ref_ple[8 * hc_dim..9 * hc_dim]
                .copy_from_slice(&ple_normed[t * hc_dim..(t + 1) * hc_dim]);
        }
        if got_ple != ref_ple {
            return Err("wave14a spec_commit_ple_qsa PLE history mismatch".to_string());
        }
        let mut ref_qsa = qsa_ring_init.clone();
        for t in 0..n_keep {
            let sl = ((start_pos as usize) + t) & 3;
            ref_qsa[sl * 128..(sl + 1) * 128]
                .copy_from_slice(&qsa_k_raw[t * 128..(t + 1) * 128]);
        }
        if got_qsa != ref_qsa {
            return Err("wave14a spec_commit_ple_qsa QSA k_ring mismatch".to_string());
        }
    }

    {
        let n_q = 2usize;
        let n_blocks = 40_000usize;
        let k_blk = 512usize;
        let n_parts = (n_blocks + 4095) / 4096;
        let n_g1 = (n_parts + 7) / 8;
        let mut scores = vec![0.0f32; n_q * n_blocks];
        let mut st = 0x142a_9913_5577_1123u64;
        for (i, v) in scores.iter_mut().enumerate() {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((st >> 33) as f32) / (u32::MAX as f32);
            *v = if i % 97 == 0 { 0.5 } else { (u - 0.1) * 12.0 };
        }
        let d_scores = ctx.alloc_bytes(scores.len() * 4)?;
        let d_k0 = ctx.alloc_bytes(n_q * n_parts * k_blk * 8)?;
        let d_k1 = ctx.alloc_bytes(n_q * n_g1 * k_blk * 8)?;
        let d_blks = ctx.alloc_bytes(n_q * k_blk * 4)?;
        d_scores.upload_async(&scores, stream)?;

        {
            let mut sp = d_scores.as_device_ptr();
            let mut kp = d_k0.as_device_ptr();
            let mut dp = 0u64;
            let mut nqi = n_q as i32;
            let mut nbi = n_blocks as i32;
            let mut ssi = n_blocks as i32;
            let mut npi = n_parts as i32;
            let mut kbi = k_blk as i32;
            let mut p = [
                &mut sp as *mut u64 as *mut c_void,
                &mut kp as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut nqi as *mut i32 as *mut c_void,
                &mut nbi as *mut i32 as *mut c_void,
                &mut ssi as *mut i32 as *mut c_void,
                &mut npi as *mut i32 as *mut c_void,
                &mut kbi as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_topk_part_s1 ABI.
            unsafe {
                k.qsa_idx_topk_part_s1.launch(
                    (n_parts as u32, n_q as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut ip = d_k0.as_device_ptr();
            let mut op = d_k1.as_device_ptr();
            let mut bp = 0u64;
            let mut cp = 0u64;
            let mut dp = 0u64;
            let mut nqi = n_q as i32;
            let mut nii = n_parts as i32;
            let mut noi = n_g1 as i32;
            let mut kbi = k_blk as i32;
            let mut qpf = 0i32;
            let mut p = [
                &mut ip as *mut u64 as *mut c_void,
                &mut op as *mut u64 as *mut c_void,
                &mut bp as *mut u64 as *mut c_void,
                &mut cp as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut nqi as *mut i32 as *mut c_void,
                &mut nii as *mut i32 as *mut c_void,
                &mut noi as *mut i32 as *mut c_void,
                &mut kbi as *mut i32 as *mut c_void,
                &mut qpf as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_topk_part_merge ABI.
            unsafe {
                k.qsa_idx_topk_part_merge.launch(
                    (n_g1 as u32, n_q as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut ip = d_k1.as_device_ptr();
            let mut op = 0u64;
            let mut bp = d_blks.as_device_ptr();
            let mut cp = 0u64;
            let mut dp = 0u64;
            let mut nqi = n_q as i32;
            let mut nii = n_g1 as i32;
            let mut noi = 1i32;
            let mut kbi = k_blk as i32;
            let mut qpf = 0i32;
            let mut p = [
                &mut ip as *mut u64 as *mut c_void,
                &mut op as *mut u64 as *mut c_void,
                &mut bp as *mut u64 as *mut c_void,
                &mut cp as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut nqi as *mut i32 as *mut c_void,
                &mut nii as *mut i32 as *mut c_void,
                &mut noi as *mut i32 as *mut c_void,
                &mut kbi as *mut i32 as *mut c_void,
                &mut qpf as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_topk_part_merge ABI.
            unsafe {
                k.qsa_idx_topk_part_merge.launch(
                    (1, n_q as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        let mut got_blks = vec![0i32; n_q * k_blk];
        d_blks.download_async(&mut got_blks, stream)?;
        stream.synchronize()?;

        for q in 0..n_q {
            let row = &scores[q * n_blocks..(q + 1) * n_blocks];
            let mut ref_idx: Vec<usize> = (0..n_blocks).collect();
            ref_idx.sort_unstable_by(|&a, &b| {
                row[b].total_cmp(&row[a]).then_with(|| a.cmp(&b))
            });
            let mut ref_set: Vec<i32> = ref_idx[..k_blk].iter().map(|&x| x as i32).collect();
            let mut got_set: Vec<i32> = got_blks[q * k_blk..(q + 1) * k_blk].to_vec();
            ref_set.sort_unstable();
            got_set.sort_unstable();
            if got_set != ref_set {
                return Err(format!(
                    "wave14a qsa_idx_topk_part exact top-512 mismatch for query {q}"
                ));
            }
        }

        let n_b_cell = 12_000usize;
        let q_pos_cell = (n_b_cell * 4 + 2) as i32;
        let n_p_cell = (n_b_cell + 4095) / 4096;
        let mut desc_c = BatchStepDesc::default();
        desc_c.row_pos[0] = q_pos_cell;
        let d_desc_c = ctx.alloc_bytes(core::mem::size_of::<BatchStepDesc>())?;
        d_desc_c.upload_async(&[desc_c], stream)?;
        let d_cells = ctx.alloc_bytes(2051 * 4)?;
        {
            let mut sp = d_scores.as_device_ptr();
            let mut kp = d_k0.as_device_ptr();
            let mut dp = d_desc_c.as_device_ptr();
            let mut nqi = 1i32;
            let mut nbi = 0i32;
            let mut ssi = n_blocks as i32;
            let mut npi = n_p_cell as i32;
            let mut kbi = k_blk as i32;
            let mut p = [
                &mut sp as *mut u64 as *mut c_void,
                &mut kp as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut nqi as *mut i32 as *mut c_void,
                &mut nbi as *mut i32 as *mut c_void,
                &mut ssi as *mut i32 as *mut c_void,
                &mut npi as *mut i32 as *mut c_void,
                &mut kbi as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_topk_part_s1 ABI.
            unsafe {
                k.qsa_idx_topk_part_s1.launch(
                    (n_p_cell as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut ip = d_k0.as_device_ptr();
            let mut op = 0u64;
            let mut bp = 0u64;
            let mut cp = d_cells.as_device_ptr();
            let mut dp = d_desc_c.as_device_ptr();
            let mut nqi = 1i32;
            let mut nii = n_p_cell as i32;
            let mut noi = 1i32;
            let mut kbi = k_blk as i32;
            let mut qpf = 0i32;
            let mut p = [
                &mut ip as *mut u64 as *mut c_void,
                &mut op as *mut u64 as *mut c_void,
                &mut bp as *mut u64 as *mut c_void,
                &mut cp as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut nqi as *mut i32 as *mut c_void,
                &mut nii as *mut i32 as *mut c_void,
                &mut noi as *mut i32 as *mut c_void,
                &mut kbi as *mut i32 as *mut c_void,
                &mut qpf as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_topk_part_merge ABI.
            unsafe {
                k.qsa_idx_topk_part_merge
                    .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }
        let mut got_cells = vec![0i32; 2051];
        d_cells.download_async(&mut got_cells, stream)?;
        stream.synchronize()?;
        if got_cells[2048] != 48_000 || got_cells[2049] != 48_001 || got_cells[2050] != 48_002 {
            return Err(format!(
                "wave14a qsa_idx_topk_part tail cells mismatch: {:?}",
                &got_cells[2048..2051]
            ));
        }
    }

    {
        let m_rows = 3usize;
        let vocab = 8192usize;
        let n_parts = 32usize;
        let logits = df2_synth_vec(0x1431, m_rows * vocab, 5.5);
        let d_logits = ctx.alloc_bytes(logits.len() * 4)?;
        d_logits.upload_async(&logits, stream)?;

        let mut desc = BatchStepDesc::default();
        desc.inv_temps[0] = 0.0;
        desc.inv_temps[1] = 1.25;
        desc.inv_temps[2] = 0.7;
        desc.top_k_req = 64;
        let d_desc = ctx.alloc_bytes(core::mem::size_of::<BatchStepDesc>())?;
        d_desc.upload_async(&[desc], stream)?;

        let d_pmax = ctx.alloc_bytes(m_rows * n_parts * 4)?;
        let d_psum = ctx.alloc_bytes(m_rows * n_parts * 4)?;
        let d_pids = ctx.alloc_bytes(m_rows * n_parts * 64 * 4)?;
        let d_pvals = ctx.alloc_bytes(m_rows * n_parts * 64 * 4)?;
        let mut h_wire = ctx.alloc_mapped_pinned_bytes(
            m_rows * core::mem::size_of::<CompactLogitsWire>(),
        )?;
        h_wire.as_mut_slice().fill(0);

        {
            let mut lp = d_logits.as_device_ptr();
            let mut dp = d_desc.as_device_ptr();
            let mut pm = d_pmax.as_device_ptr();
            let mut ps = d_psum.as_device_ptr();
            let mut pi = d_pids.as_device_ptr();
            let mut pv = d_pvals.as_device_ptr();
            let mut mi = m_rows as i32;
            let mut vi = vocab as i32;
            let mut p = [
                &mut lp as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut pm as *mut u64 as *mut c_void,
                &mut ps as *mut u64 as *mut c_void,
                &mut pi as *mut u64 as *mut c_void,
                &mut pv as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut vi as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_logits_topk64_z_s1 ABI.
            unsafe {
                k.logits_topk64_z_s1.launch(
                    (n_parts as u32, m_rows as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut pm = d_pmax.as_device_ptr();
            let mut ps = d_psum.as_device_ptr();
            let mut pi = d_pids.as_device_ptr();
            let mut pv = d_pvals.as_device_ptr();
            let mut dp = d_desc.as_device_ptr();
            let mut op = h_wire.as_device_ptr();
            let mut mi = m_rows as i32;
            let mut np = n_parts as i32;
            let mut p = [
                &mut pm as *mut u64 as *mut c_void,
                &mut ps as *mut u64 as *mut c_void,
                &mut pi as *mut u64 as *mut c_void,
                &mut pv as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut op as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut np as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_logits_topk64_z_s2 ABI.
            unsafe {
                k.logits_topk64_z_s2.launch(
                    (m_rows as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        stream.synchronize()?;

        for r in 0..m_rows {
            // SAFETY: h_wire holds m_rows aligned CompactLogitsWire structs after synchronize.
            let w = unsafe { &*(h_wire.as_slice().as_ptr() as *const CompactLogitsWire).add(r) };
            let row = &logits[r * vocab..(r + 1) * vocab];
            let mut order: Vec<usize> = (0..vocab).collect();
            order.sort_unstable_by(|&a, &b| {
                row[b].total_cmp(&row[a]).then_with(|| a.cmp(&b))
            });
            let inv_t = desc.inv_temps[r];
            if inv_t <= 0.0 {
                if w.count != 1 || w.ids[0] != order[0] as i32 || (w.max_logit - row[order[0]]).abs() > 1e-6 {
                    return Err(format!(
                        "wave14a logits_topk64 greedy row {r} mismatch got=({},{},{}) ref=({},{})",
                        w.count, w.ids[0], w.max_logit, order[0], row[order[0]]
                    ));
                }
            } else {
                if w.count != 64 {
                    return Err(format!("wave14a logits_topk64 row {r} count={} != 64", w.count));
                }
                for i in 0..64 {
                    if w.ids[i] != order[i] as i32 || (w.vals[i] - row[order[i]]).abs() > 1e-6 {
                        return Err(format!(
                            "wave14a logits_topk64 row {r} rank {i} mismatch got=({},{}) ref=({},{})",
                            w.ids[i], w.vals[i], order[i], row[order[i]]
                        ));
                    }
                }
                let max_l = row[order[0]] as f64;
                let mut z_ref = 0.0f64;
                for &v in row {
                    z_ref += (((v as f64) - max_l) * (inv_t as f64)).exp();
                }
                let rel_z = (w.sum_exp_all - z_ref).abs() / z_ref.max(1e-12);
                if rel_z > 5e-4 {
                    return Err(format!(
                        "wave14a logits_topk64 row {r} sum_exp_all rel_err={rel_z:.3e} got={} ref={z_ref}",
                        w.sum_exp_all
                    ));
                }
            }
        }
    }

    {
        let m_b = 2usize;
        let h_q = 8usize;
        let h_kv = 2usize;
        let hd = 256usize;
        let n_rot = 64usize;
        let n_splits = 4usize;
        let max_len = 16usize;
        let row_stride = h_kv * 2 * 272;
        let kv_bytes = max_len * row_stride;

        let q_full = df2_synth_vec(0x1441, m_b * h_q * 2 * hd, 0.5);
        let k_in = df2_synth_vec(0x1442, m_b * h_kv * hd, 0.5);
        let v_in = df2_synth_vec(0x1443, m_b * h_kv * hd, 0.5);
        let q_nw = df2_synth_vec(0x1444, hd, 0.8);
        let k_nw = df2_synth_vec(0x1445, hd, 0.8);

        let d_qfull = ctx.alloc_bytes(q_full.len() * 4)?;
        let d_kin = ctx.alloc_bytes(k_in.len() * 4)?;
        let d_vin = ctx.alloc_bytes(v_in.len() * 4)?;
        let d_qnw = ctx.alloc_bytes(hd * 4)?;
        let d_knw = ctx.alloc_bytes(hd * 4)?;
        let d_qout = ctx.alloc_bytes(m_b * h_q * hd * 4)?;
        let d_gate = ctx.alloc_bytes(m_b * h_q * hd * 4)?;
        let d_kv0 = ctx.alloc_bytes(kv_bytes)?;
        let d_kv1 = ctx.alloc_bytes(kv_bytes)?;
        let d_part_o = ctx.alloc_bytes(m_b * h_q * n_splits * hd * 4)?;
        let d_part_ml = ctx.alloc_bytes(m_b * h_q * n_splits * 2 * 4)?;
        let d_out_b = ctx.alloc_bytes(m_b * h_q * hd * 4)?;
        let d_out_s = ctx.alloc_bytes(h_q * hd * 4)?;
        let d_step = ctx.alloc_bytes(4)?;

        d_qfull.upload_async(&q_full, stream)?;
        d_kin.upload_async(&k_in, stream)?;
        d_vin.upload_async(&v_in, stream)?;
        d_qnw.upload_async(&q_nw, stream)?;
        d_knw.upload_async(&k_nw, stream)?;

        let d_vram_ptrs = ctx.alloc_bytes(2 * 8)?;
        let d_zero_ptrs = ctx.alloc_bytes(2 * 8)?;
        d_vram_ptrs.upload_async(&[d_kv0.as_device_ptr(), d_kv1.as_device_ptr()], stream)?;
        d_zero_ptrs.upload_async(&[0u64, 0u64], stream)?;

        let mut out_rot0 = vec![0.0f32; m_b * h_q * hd];
        let mut out_rot1 = vec![0.0f32; m_b * h_q * hd];
        for kv_rot in [0i32, 1i32] {
            d_kv0.memset_zero_async(0, kv_bytes, stream)?;
            d_kv1.memset_zero_async(0, kv_bytes, stream)?;
            for fill_p in 0..9i32 {
                let mut desc_f = BatchStepDesc::default();
                desc_f.row_slot[0] = 0;
                desc_f.row_pos[0] = fill_p.min(4);
                desc_f.row_slot[1] = 1;
                desc_f.row_pos[1] = fill_p;
                let d_df = ctx.alloc_bytes(core::mem::size_of::<BatchStepDesc>())?;
                d_df.upload_async(&[desc_f], stream)?;
                let mut qf = d_qfull.as_device_ptr();
                let mut ki = d_kin.as_device_ptr();
                let mut vi = d_vin.as_device_ptr();
                let mut qn = d_qnw.as_device_ptr();
                let mut kn = d_knw.as_device_ptr();
                let mut qo = d_qout.as_device_ptr();
                let mut go = d_gate.as_device_ptr();
                let mut vp = d_vram_ptrs.as_device_ptr();
                let mut hp = d_zero_ptrs.as_device_ptr();
                let mut pp = d_zero_ptrs.as_device_ptr();
                let mut dp = d_df.as_device_ptr();
                let mut mi = m_b as i32;
                let mut hqi = h_q as i32;
                let mut hkvi = h_kv as i32;
                let mut hdi = hd as i32;
                let mut nri = n_rot as i32;
                let mut th = 10000.0f32;
                let mut ep = 1e-6f32;
                let mut rn = 1i32;
                let mut kr = kv_rot;
                let mut p = [
                    &mut qf as *mut u64 as *mut c_void,
                    &mut ki as *mut u64 as *mut c_void,
                    &mut vi as *mut u64 as *mut c_void,
                    &mut qn as *mut u64 as *mut c_void,
                    &mut kn as *mut u64 as *mut c_void,
                    &mut qo as *mut u64 as *mut c_void,
                    &mut go as *mut u64 as *mut c_void,
                    &mut vp as *mut u64 as *mut c_void,
                    &mut hp as *mut u64 as *mut c_void,
                    &mut pp as *mut u64 as *mut c_void,
                    &mut dp as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut hqi as *mut i32 as *mut c_void,
                    &mut hkvi as *mut i32 as *mut c_void,
                    &mut hdi as *mut i32 as *mut c_void,
                    &mut nri as *mut i32 as *mut c_void,
                    &mut th as *mut f32 as *mut c_void,
                    &mut ep as *mut f32 as *mut c_void,
                    &mut rn as *mut i32 as *mut c_void,
                    &mut kr as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_prep_qkv_write_q8_segs ABI.
                unsafe {
                    k.qsa_prep_qkv_write_q8_segs.launch(
                        ((h_q + h_kv) as u32, m_b as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            }
            let mut desc_d = BatchStepDesc::default();
            desc_d.row_slot[0] = 0;
            desc_d.row_pos[0] = 5;
            desc_d.row_slot[1] = 1;
            desc_d.row_pos[1] = 9;
            let d_dd = ctx.alloc_bytes(core::mem::size_of::<BatchStepDesc>())?;
            d_dd.upload_async(&[desc_d], stream)?;

            {
                let mut qf = d_qfull.as_device_ptr();
                let mut ki = d_kin.as_device_ptr();
                let mut vi = d_vin.as_device_ptr();
                let mut qn = d_qnw.as_device_ptr();
                let mut kn = d_knw.as_device_ptr();
                let mut qo = d_qout.as_device_ptr();
                let mut go = d_gate.as_device_ptr();
                let mut vp = d_vram_ptrs.as_device_ptr();
                let mut hp = d_zero_ptrs.as_device_ptr();
                let mut pp = d_zero_ptrs.as_device_ptr();
                let mut dp = d_dd.as_device_ptr();
                let mut mi = m_b as i32;
                let mut hqi = h_q as i32;
                let mut hkvi = h_kv as i32;
                let mut hdi = hd as i32;
                let mut nri = n_rot as i32;
                let mut th = 10000.0f32;
                let mut ep = 1e-6f32;
                let mut rn = 1i32;
                let mut kr = kv_rot;
                let mut p = [
                    &mut qf as *mut u64 as *mut c_void,
                    &mut ki as *mut u64 as *mut c_void,
                    &mut vi as *mut u64 as *mut c_void,
                    &mut qn as *mut u64 as *mut c_void,
                    &mut kn as *mut u64 as *mut c_void,
                    &mut qo as *mut u64 as *mut c_void,
                    &mut go as *mut u64 as *mut c_void,
                    &mut vp as *mut u64 as *mut c_void,
                    &mut hp as *mut u64 as *mut c_void,
                    &mut pp as *mut u64 as *mut c_void,
                    &mut dp as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut hqi as *mut i32 as *mut c_void,
                    &mut hkvi as *mut i32 as *mut c_void,
                    &mut hdi as *mut i32 as *mut c_void,
                    &mut nri as *mut i32 as *mut c_void,
                    &mut th as *mut f32 as *mut c_void,
                    &mut ep as *mut f32 as *mut c_void,
                    &mut rn as *mut i32 as *mut c_void,
                    &mut kr as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_prep_qkv_write_q8_segs ABI.
                unsafe {
                    k.qsa_prep_qkv_write_q8_segs.launch(
                        ((h_q + h_kv) as u32, m_b as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            }
            {
                let mut qp = d_qout.as_device_ptr();
                let mut vp = d_vram_ptrs.as_device_ptr();
                let mut hp = d_zero_ptrs.as_device_ptr();
                let mut pp = d_zero_ptrs.as_device_ptr();
                let mut cp = 0u64;
                let mut dp = d_dd.as_device_ptr();
                let mut po = d_part_o.as_device_ptr();
                let mut pml = d_part_ml.as_device_ptr();
                let mut mi = m_b as i32;
                let mut hqi = h_q as i32;
                let mut hkvi = h_kv as i32;
                let mut nc = 2051i32;
                let mut ns = n_splits as i32;
                let mut p = [
                    &mut qp as *mut u64 as *mut c_void,
                    &mut vp as *mut u64 as *mut c_void,
                    &mut hp as *mut u64 as *mut c_void,
                    &mut pp as *mut u64 as *mut c_void,
                    &mut cp as *mut u64 as *mut c_void,
                    &mut dp as *mut u64 as *mut c_void,
                    &mut po as *mut u64 as *mut c_void,
                    &mut pml as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut hqi as *mut i32 as *mut c_void,
                    &mut hkvi as *mut i32 as *mut c_void,
                    &mut nc as *mut i32 as *mut c_void,
                    &mut ns as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_decode_q8_gqa_splitk_batched ABI.
                unsafe {
                    k.qsa_decode_q8_gqa_splitk_batched.launch(
                        (h_kv as u32, n_splits as u32, m_b as u32),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            }
            {
                let mut po = d_part_o.as_device_ptr();
                let mut pml = d_part_ml.as_device_ptr();
                let mut gp = d_gate.as_device_ptr();
                let mut of = d_out_b.as_device_ptr();
                let mut oq = 0u64;
                let mut mi = m_b as i32;
                let mut hqi = h_q as i32;
                let mut ns = n_splits as i32;
                let mut kr = kv_rot;
                let mut p = [
                    &mut po as *mut u64 as *mut c_void,
                    &mut pml as *mut u64 as *mut c_void,
                    &mut gp as *mut u64 as *mut c_void,
                    &mut of as *mut u64 as *mut c_void,
                    &mut oq as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut hqi as *mut i32 as *mut c_void,
                    &mut ns as *mut i32 as *mut c_void,
                    &mut kr as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_split_reduce_gate_q8_batched ABI.
                unsafe {
                    k.qsa_split_reduce_gate_q8_batched.launch(
                        (h_q as u32, m_b as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            }
            if kv_rot == 0 {
                d_out_b.download_async(&mut out_rot0, stream)?;
                stream.synchronize()?;
                for t in 0..m_b {
                    let kv_ptr = if t == 0 {
                        d_kv0.as_device_ptr()
                    } else {
                        d_kv1.as_device_ptr()
                    };
                    let step_v = if t == 0 { 5i32 } else { 9i32 };
                    d_step.upload_async(&[step_v], stream)?;
                    {
                        let mut qp = d_qout.as_device_ptr() + (t * h_q * hd * 4) as u64;
                        let mut kp = kv_ptr;
                        let mut hp = 0u64;
                        let mut pp = 0u64;
                        let mut cp = 0u64;
                        let mut sp = d_step.as_device_ptr();
                        let mut po = d_part_o.as_device_ptr();
                        let mut pml = d_part_ml.as_device_ptr();
                        let mut hqi = h_q as i32;
                        let mut hkvi = h_kv as i32;
                        let mut nc = 2051i32;
                        let mut ns = n_splits as i32;
                        let mut p = [
                            &mut qp as *mut u64 as *mut c_void,
                            &mut kp as *mut u64 as *mut c_void,
                            &mut hp as *mut u64 as *mut c_void,
                            &mut pp as *mut u64 as *mut c_void,
                            &mut cp as *mut u64 as *mut c_void,
                            &mut sp as *mut u64 as *mut c_void,
                            &mut po as *mut u64 as *mut c_void,
                            &mut pml as *mut u64 as *mut c_void,
                            &mut hqi as *mut i32 as *mut c_void,
                            &mut hkvi as *mut i32 as *mut c_void,
                            &mut nc as *mut i32 as *mut c_void,
                            &mut ns as *mut i32 as *mut c_void,
                        ];
                        // SAFETY: Argument types match k_qsa_decode_q8_gqa_splitk ABI.
                        unsafe {
                            k.qsa_decode_q8_gqa_splitk.launch(
                                (h_kv as u32, n_splits as u32, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut p,
                            )?;
                        }
                    }
                    {
                        let mut po = d_part_o.as_device_ptr();
                        let mut pml = d_part_ml.as_device_ptr();
                        let mut gp = d_gate.as_device_ptr() + (t * h_q * hd * 4) as u64;
                        let mut of = d_out_s.as_device_ptr();
                        let mut oq = 0u64;
                        let mut hqi = h_q as i32;
                        let mut ns = n_splits as i32;
                        let mut p = [
                            &mut po as *mut u64 as *mut c_void,
                            &mut pml as *mut u64 as *mut c_void,
                            &mut gp as *mut u64 as *mut c_void,
                            &mut of as *mut u64 as *mut c_void,
                            &mut oq as *mut u64 as *mut c_void,
                            &mut hqi as *mut i32 as *mut c_void,
                            &mut ns as *mut i32 as *mut c_void,
                        ];
                        // SAFETY: Argument types match k_qsa_split_reduce_gate_q8 ABI.
                        unsafe {
                            k.qsa_split_reduce_gate_q8.launch(
                                (h_q as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut p,
                            )?;
                        }
                    }
                    let mut ref_t = vec![0.0f32; h_q * hd];
                    d_out_s.download_async(&mut ref_t, stream)?;
                    stream.synchronize()?;
                    let got_t = &out_rot0[t * h_q * hd..(t + 1) * h_q * hd];
                    let md = got_t
                        .iter()
                        .zip(ref_t.iter())
                        .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
                    if md > 1e-5 {
                        return Err(format!(
                            "wave14a qsa_decode_batched slot {t} parity failed max_diff={md:.3e}"
                        ));
                    }
                }
                let split_cap = m_b * n_splits;
                let mut desc_p = desc_d;
                desc_p.row_qsa_splits[0] = 1;
                desc_p.row_qsa_split_off[0] = 0;
                desc_p.row_qsa_splits[1] = (split_cap - 1) as i32;
                desc_p.row_qsa_split_off[1] = 1;
                d_dd.upload_async(&[desc_p], stream)?;
                {
                    let mut qp = d_qout.as_device_ptr();
                    let mut vp = d_vram_ptrs.as_device_ptr();
                    let mut hp = d_zero_ptrs.as_device_ptr();
                    let mut pp = d_zero_ptrs.as_device_ptr();
                    let mut cp = 0u64;
                    let mut dp = d_dd.as_device_ptr();
                    let mut po = d_part_o.as_device_ptr();
                    let mut pml = d_part_ml.as_device_ptr();
                    let mut mi = m_b as i32;
                    let mut hqi = h_q as i32;
                    let mut hkvi = h_kv as i32;
                    let mut nc = 2051i32;
                    let mut sc = split_cap as i32;
                    let mut p = [
                        &mut qp as *mut u64 as *mut c_void,
                        &mut vp as *mut u64 as *mut c_void,
                        &mut hp as *mut u64 as *mut c_void,
                        &mut pp as *mut u64 as *mut c_void,
                        &mut cp as *mut u64 as *mut c_void,
                        &mut dp as *mut u64 as *mut c_void,
                        &mut po as *mut u64 as *mut c_void,
                        &mut pml as *mut u64 as *mut c_void,
                        &mut mi as *mut i32 as *mut c_void,
                        &mut hqi as *mut i32 as *mut c_void,
                        &mut hkvi as *mut i32 as *mut c_void,
                        &mut nc as *mut i32 as *mut c_void,
                        &mut sc as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_qsa_decode_q8_gqa_splitk_profile ABI.
                    unsafe {
                        k.qsa_decode_q8_gqa_splitk_profile.launch(
                            (h_kv as u32, split_cap as u32, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut p,
                        )?;
                    }
                }
                {
                    let mut po = d_part_o.as_device_ptr();
                    let mut pml = d_part_ml.as_device_ptr();
                    let mut gp = d_gate.as_device_ptr();
                    let mut dp = d_dd.as_device_ptr();
                    let mut of = d_out_b.as_device_ptr();
                    let mut oq = 0u64;
                    let mut mi = m_b as i32;
                    let mut hqi = h_q as i32;
                    let mut sc = split_cap as i32;
                    let mut kr = 0i32;
                    let mut p = [
                        &mut po as *mut u64 as *mut c_void,
                        &mut pml as *mut u64 as *mut c_void,
                        &mut gp as *mut u64 as *mut c_void,
                        &mut dp as *mut u64 as *mut c_void,
                        &mut of as *mut u64 as *mut c_void,
                        &mut oq as *mut u64 as *mut c_void,
                        &mut mi as *mut i32 as *mut c_void,
                        &mut hqi as *mut i32 as *mut c_void,
                        &mut sc as *mut i32 as *mut c_void,
                        &mut kr as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_qsa_split_reduce_gate_q8_profile ABI.
                    unsafe {
                        k.qsa_split_reduce_gate_q8_profile.launch(
                            (h_q as u32, m_b as u32, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut p,
                        )?;
                    }
                }
                let mut out_prof = vec![0.0f32; m_b * h_q * hd];
                d_out_b.download_async(&mut out_prof, stream)?;
                stream.synchronize()?;
                let md_prof = out_prof
                    .iter()
                    .zip(out_rot0.iter())
                    .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
                if md_prof > 1e-5 {
                    return Err(format!(
                        "wave14a qsa_decode_profile asymmetric split parity failed max_diff={md_prof:.3e}"
                    ));
                }
            } else {
                d_out_b.download_async(&mut out_rot1, stream)?;
                stream.synchronize()?;
            }
        }
        let mut sq_e = 0.0f64;
        let mut sq_r = 0.0f64;
        for (&a, &b) in out_rot1.iter().zip(out_rot0.iter()) {
            let d = (a - b) as f64;
            sq_e += d * d;
            sq_r += (b as f64) * (b as f64);
        }
        let rel_rot = (sq_e / sq_r.max(1e-12)).sqrt();
        if rel_rot > 3e-2 {
            return Err(format!(
                "wave14a qsa_decode_batched kv_rot=1 FWHT identity failed rel_l2={rel_rot:.3e}"
            ));
        }
    }

    {
        let vocab = 64usize;
        let rank = 32usize;
        let k_sel = 8usize;
        let draft_rows = 4usize;
        let pred_f32 = df2_synth_vec(0x1451, vocab * rank, 0.7);
        let succ_f32 = df2_synth_vec(0x1452, vocab * rank, 0.7);
        let pred_q4 = quant_q4_0_matrix(&pred_f32, vocab, rank);
        let succ_q4 = quant_q4_0_matrix(&succ_f32, vocab, rank);
        let rb = Dflash2Dtype::Q4_0.row_bytes(rank)?;
        let mut tok_to_short = vec![-1i32; vocab];
        let mut short_pred = Vec::<u8>::with_capacity((vocab / 2) * rb);
        let mut short_succ = Vec::<u8>::with_capacity((vocab / 2) * rb);
        for v in (0..vocab).step_by(2) {
            tok_to_short[v] = (v / 2) as i32;
            short_pred.extend_from_slice(&pred_q4[v * rb..(v + 1) * rb]);
            short_succ.extend_from_slice(&succ_q4[v * rb..(v + 1) * rb]);
        }

        let sel_hp = df2_synth_vec(0x1453, draft_rows * rank, 0.5);
        let mut top_ids = vec![0i32; draft_rows * k_sel];
        let mut top_vals = vec![0.0f32; draft_rows * k_sel];
        for i in 0..draft_rows {
            for j in 0..k_sel {
                top_ids[i * k_sel + j] = ((i * 7 + j * 3 + 1) % vocab) as i32;
                top_vals[i * k_sel + j] = 2.0 - 0.15 * (j as f32) + 0.03 * (i as f32);
            }
        }
        let step = Dflash2StepParams {
            tok_ids: [3; 8],
            start_pos: 10,
            c_lo: 0,
            c_len: 10,
            anchor_tok: 3,
            pad: [0; 4],
        };

        let d_step = ctx.alloc_bytes(core::mem::size_of::<Dflash2StepParams>())?;
        let d_pred_full = ctx.alloc_bytes(pred_q4.len())?;
        let d_succ_full = ctx.alloc_bytes(succ_q4.len())?;
        let d_pred_sh = ctx.alloc_bytes(short_pred.len())?;
        let d_succ_sh = ctx.alloc_bytes(short_succ.len())?;
        let mut h_pred = ctx.alloc_mapped_pinned_bytes(pred_q4.len())?;
        let mut h_succ = ctx.alloc_mapped_pinned_bytes(succ_q4.len())?;
        h_pred.as_mut_slice().copy_from_slice(&pred_q4);
        h_succ.as_mut_slice().copy_from_slice(&succ_q4);
        let d_t2s = ctx.alloc_bytes(vocab * 4)?;
        let d_hp = ctx.alloc_bytes(sel_hp.len() * 4)?;
        let d_tids = ctx.alloc_bytes(top_ids.len() * 4)?;
        let d_tvals = ctx.alloc_bytes(top_vals.len() * 4)?;
        let d_p_ref = ctx.alloc_bytes(draft_rows * 4)?;
        let d_t1_ref = ctx.alloc_bytes(draft_rows * 4)?;
        let d_pr_ref = ctx.alloc_bytes(draft_rows * 4)?;
        let d_p_sh = ctx.alloc_bytes(draft_rows * 4)?;
        let d_t1_sh = ctx.alloc_bytes(draft_rows * 4)?;
        let d_pr_sh = ctx.alloc_bytes(draft_rows * 4)?;

        d_step.upload_async(&[step], stream)?;
        d_pred_full.upload_async(&pred_q4, stream)?;
        d_succ_full.upload_async(&succ_q4, stream)?;
        d_pred_sh.upload_async(&short_pred, stream)?;
        d_succ_sh.upload_async(&short_succ, stream)?;
        d_t2s.upload_async(&tok_to_short, stream)?;
        d_hp.upload_async(&sel_hp, stream)?;
        d_tids.upload_async(&top_ids, stream)?;
        d_tvals.upload_async(&top_vals, stream)?;

        let cb_code = dflash2_cb_dtype_code(Dflash2Dtype::Q4_0);
        {
            let mut sp = d_step.as_device_ptr();
            let mut pc = d_pred_full.as_device_ptr();
            let mut sc = d_succ_full.as_device_ptr();
            let mut hp = d_hp.as_device_ptr();
            let mut ti = d_tids.as_device_ptr();
            let mut tv = d_tvals.as_device_ptr();
            let mut op = d_p_ref.as_device_ptr();
            let mut ot = d_t1_ref.as_device_ptr();
            let mut or = d_pr_ref.as_device_ptr();
            let mut dr = draft_rows as i32;
            let mut rk = rank as i32;
            let mut ks = k_sel as i32;
            let mut cd = cb_code;
            let mut p = [
                &mut sp as *mut u64 as *mut c_void,
                &mut pc as *mut u64 as *mut c_void,
                &mut sc as *mut u64 as *mut c_void,
                &mut hp as *mut u64 as *mut c_void,
                &mut ti as *mut u64 as *mut c_void,
                &mut tv as *mut u64 as *mut c_void,
                &mut op as *mut u64 as *mut c_void,
                &mut ot as *mut u64 as *mut c_void,
                &mut or as *mut u64 as *mut c_void,
                &mut dr as *mut i32 as *mut c_void,
                &mut rk as *mut i32 as *mut c_void,
                &mut ks as *mut i32 as *mut c_void,
                &mut cd as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_dflash2_select_path ABI.
            unsafe {
                k.dflash2_select_path
                    .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }
        {
            let mut sp = d_step.as_device_ptr();
            let mut spc = d_pred_sh.as_device_ptr();
            let mut ssc = d_succ_sh.as_device_ptr();
            let mut hpc = h_pred.as_device_ptr();
            let mut hsc = h_succ.as_device_ptr();
            let mut t2s = d_t2s.as_device_ptr();
            let mut hp = d_hp.as_device_ptr();
            let mut ti = d_tids.as_device_ptr();
            let mut tv = d_tvals.as_device_ptr();
            let mut op = d_p_sh.as_device_ptr();
            let mut ot = d_t1_sh.as_device_ptr();
            let mut or = d_pr_sh.as_device_ptr();
            let mut dr = draft_rows as i32;
            let mut rk = rank as i32;
            let mut ks = k_sel as i32;
            let mut cd = cb_code;
            let mut p = [
                &mut sp as *mut u64 as *mut c_void,
                &mut spc as *mut u64 as *mut c_void,
                &mut ssc as *mut u64 as *mut c_void,
                &mut hpc as *mut u64 as *mut c_void,
                &mut hsc as *mut u64 as *mut c_void,
                &mut t2s as *mut u64 as *mut c_void,
                &mut hp as *mut u64 as *mut c_void,
                &mut ti as *mut u64 as *mut c_void,
                &mut tv as *mut u64 as *mut c_void,
                &mut op as *mut u64 as *mut c_void,
                &mut ot as *mut u64 as *mut c_void,
                &mut or as *mut u64 as *mut c_void,
                &mut dr as *mut i32 as *mut c_void,
                &mut rk as *mut i32 as *mut c_void,
                &mut ks as *mut i32 as *mut c_void,
                &mut cd as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_dflash2_select_path_shortlist ABI.
            unsafe {
                k.dflash2_select_path_shortlist
                    .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }
        let mut p_ref = vec![0i32; draft_rows];
        let mut t1_ref = vec![0i32; draft_rows];
        let mut pr_ref = vec![0.0f32; draft_rows];
        let mut p_sh = vec![0i32; draft_rows];
        let mut t1_sh = vec![0i32; draft_rows];
        let mut pr_sh = vec![0.0f32; draft_rows];
        d_p_ref.download_async(&mut p_ref, stream)?;
        d_t1_ref.download_async(&mut t1_ref, stream)?;
        d_pr_ref.download_async(&mut pr_ref, stream)?;
        d_p_sh.download_async(&mut p_sh, stream)?;
        d_t1_sh.download_async(&mut t1_sh, stream)?;
        d_pr_sh.download_async(&mut pr_sh, stream)?;
        stream.synchronize()?;
        let max_pr = pr_sh
            .iter()
            .zip(pr_ref.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        if p_sh != p_ref || t1_sh != t1_ref || max_pr > 1e-6 {
            return Err(format!(
                "wave14a dflash2_select_path_shortlist mismatch path={p_sh:?}/{p_ref:?} max_pr={max_pr:.3e}"
            ));
        }
    }

    {
        let d_dim = 512usize;
        let m_mt = 3usize;
        let total = m_mt * d_dim;
        let base_v = df2_synth_vec(0x1461, total, 1.0);
        let cpu_v = df2_synth_vec(0x1462, total, 0.5);
        let fetch_v = df2_synth_vec(0x1463, total, 0.25);

        let d_dst = ctx.alloc_bytes(total * 4)?;
        let d_fetch = ctx.alloc_bytes(total * 4)?;
        let mut h_cpu = ctx.alloc_mapped_pinned_bytes(total * 4)?;
        // SAFETY: h_cpu is 4-byte aligned with length total * 4.
        unsafe {
            core::ptr::copy_nonoverlapping(
                cpu_v.as_ptr() as *const u8,
                h_cpu.as_mut_slice().as_mut_ptr(),
                total * 4,
            );
        }
        d_fetch.upload_async(&fetch_v, stream)?;
        let mut h_flag = ctx.alloc_mapped_pinned_bytes(16)?;
        let d_desc_m1 = ctx.alloc_bytes(core::mem::size_of::<MoeTopKDesc>())?;
        let mut topk_desc = MoeTopKDesc::default();
        topk_desc.n_hits = 6;
        d_desc_m1.upload_async(&[topk_desc], stream)?;
        let d_grps = ctx.alloc_bytes(2 * core::mem::size_of::<MoeGroupDesc>())?;
        let mut g_sent = [MoeGroupDesc::default(); 2];
        g_sent[1].mid_base = 1;
        // SAFETY: MoeGroupDesc is repr(C) POD.
        let g_bytes = unsafe {
            core::slice::from_raw_parts(
                g_sent.as_ptr() as *const u8,
                2 * core::mem::size_of::<MoeGroupDesc>(),
            )
        };
        d_grps.upload_async(g_bytes, stream)?;

        for fetch_active in [0u32, 1u32] {
            let flags = [0u32, 0u32, 0u32, fetch_active];
            // SAFETY: h_flag holds 4 u32 words.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    flags.as_ptr() as *const u8,
                    h_flag.as_mut_slice().as_mut_ptr(),
                    16,
                );
            }
            d_dst.upload_async(&base_v, stream)?;
            {
                let mut dst = d_dst.as_device_ptr();
                let mut sc = h_cpu.as_device_ptr();
                let mut sf = d_fetch.as_device_ptr();
                let mut fl = h_flag.as_device_ptr();
                let mut dp = d_desc_m1.as_device_ptr();
                let mut di = d_dim as i32;
                let mut kt = 8i32;
                let mut p = [
                    &mut dst as *mut u64 as *mut c_void,
                    &mut sc as *mut u64 as *mut c_void,
                    &mut sf as *mut u64 as *mut c_void,
                    &mut fl as *mut u64 as *mut c_void,
                    &mut dp as *mut u64 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                    &mut kt as *mut i32 as *mut c_void,
                ];
                let gx = (((d_dim / 4) + 255) / 256) as u32;
                // SAFETY: Argument types match k_add_from_mapped_and_fetch_m1 ABI.
                unsafe {
                    k.add_from_mapped_and_fetch_m1
                        .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }
            let mut got1 = vec![0.0f32; d_dim];
            d_dst.download_at_async(0, &mut got1, stream)?;
            stream.synchronize()?;
            for i in 0..d_dim {
                let exp = base_v[i] + cpu_v[i] + if fetch_active != 0 { fetch_v[i] } else { 0.0 };
                if (got1[i] - exp).abs() > 1e-6 {
                    return Err(format!(
                        "wave14a add_from_mapped_and_fetch_m1 flag={fetch_active} i={i} got={} exp={exp}",
                        got1[i]
                    ));
                }
            }

            d_dst.upload_async(&base_v, stream)?;
            {
                let mut dst = d_dst.as_device_ptr();
                let mut sc = h_cpu.as_device_ptr();
                let mut sf = d_fetch.as_device_ptr();
                let mut fl = h_flag.as_device_ptr();
                let mut gp = d_grps.as_device_ptr();
                let mut si = 1i32;
                let mut tf = total as i32;
                let mut p = [
                    &mut dst as *mut u64 as *mut c_void,
                    &mut sc as *mut u64 as *mut c_void,
                    &mut sf as *mut u64 as *mut c_void,
                    &mut fl as *mut u64 as *mut c_void,
                    &mut gp as *mut u64 as *mut c_void,
                    &mut si as *mut i32 as *mut c_void,
                    &mut tf as *mut i32 as *mut c_void,
                ];
                let gx = (((total / 4) + 255) / 256) as u32;
                // SAFETY: Argument types match k_add_from_mapped_and_fetch_mt ABI.
                unsafe {
                    k.add_from_mapped_and_fetch_mt
                        .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }
            let mut got_mt = vec![0.0f32; total];
            d_dst.download_async(&mut got_mt, stream)?;
            stream.synchronize()?;
            for i in 0..total {
                let exp = base_v[i] + cpu_v[i] + if fetch_active != 0 { fetch_v[i] } else { 0.0 };
                if (got_mt[i] - exp).abs() > 1e-6 {
                    return Err(format!(
                        "wave14a add_from_mapped_and_fetch_mt flag={fetch_active} i={i} got={} exp={exp}",
                        got_mt[i]
                    ));
                }
            }
        }

        let n_tail = d_dim + 3;
        d_dst.upload_async(&base_v, stream)?;
        {
            let mut dst = d_dst.as_device_ptr();
            let mut sc = h_cpu.as_device_ptr();
            let mut ni = n_tail as i32;
            let mut p = [
                &mut dst as *mut u64 as *mut c_void,
                &mut sc as *mut u64 as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
            ];
            let gx = (((n_tail >> 2) + 255) / 256).max(1) as u32;
            // SAFETY: Argument types match k_add_inplace_from_mapped ABI.
            unsafe {
                k.add_inplace_from_mapped
                    .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }
        let mut got_in = vec![0.0f32; total];
        d_dst.download_async(&mut got_in, stream)?;
        stream.synchronize()?;
        for i in 0..total {
            let exp = if i < n_tail {
                base_v[i] + cpu_v[i]
            } else {
                base_v[i]
            };
            if (got_in[i] - exp).abs() > 1e-6 {
                return Err(format!(
                    "wave14a add_inplace_from_mapped i={i} got={} exp={exp}",
                    got_in[i]
                ));
            }
        }

        let sc_ids = [2i32, 0i32];
        let d_sc_ids = ctx.alloc_bytes(sc_ids.len() * 4)?;
        d_sc_ids.upload_async(&sc_ids, stream)?;
        d_dst.upload_async(&base_v, stream)?;
        {
            let mut sc = h_cpu.as_device_ptr();
            let mut ids = d_sc_ids.as_device_ptr();
            let mut wts = 0u64;
            let mut dst = d_dst.as_device_ptr();
            let mut mi = sc_ids.len() as i32;
            let mut di = d_dim as i32;
            let mut p = [
                &mut sc as *mut u64 as *mut c_void,
                &mut ids as *mut u64 as *mut c_void,
                &mut wts as *mut u64 as *mut c_void,
                &mut dst as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
            ];
            let gx = (((sc_ids.len() * (d_dim / 4)) + 255) / 256) as u32;
            // SAFETY: Argument types match k_scatter_add_rows_from_mapped ABI.
            unsafe {
                k.scatter_add_rows_from_mapped
                    .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }
        let mut got_sc = vec![0.0f32; total];
        d_dst.download_async(&mut got_sc, stream)?;
        stream.synchronize()?;
        for r in 0..m_mt {
            for j in 0..d_dim {
                let idx = r * d_dim + j;
                let extra = if r == 2 {
                    cpu_v[j]
                } else if r == 0 {
                    cpu_v[d_dim + j]
                } else {
                    0.0
                };
                let exp = base_v[idx] + extra;
                if (got_sc[idx] - exp).abs() > 1e-6 {
                    return Err(format!(
                        "wave14a scatter_add_rows_from_mapped r={r} j={j} got={} exp={exp}",
                        got_sc[idx]
                    ));
                }
            }
        }
    }
    Ok(())
}
