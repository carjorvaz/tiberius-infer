use ti_cpu::gguf_kquant::{
    dequantize_row_any, f16_to_f32, f32_to_bf16, f32_to_f16, quantize_row_q4_0_gguf,
    quantize_row_q8_0_gguf, repack_kquant_to_r4_vec, BLOCK_IQ4_XS_BYTES, BLOCK_Q2_K_BYTES,
    BLOCK_Q3_K_BYTES, BLOCK_Q4_0_BYTES, BLOCK_Q4_K_BYTES, BLOCK_Q5_K_BYTES, BLOCK_Q6_K_BYTES,
    BLOCK_Q8_0_BYTES,
};
use ti_cuda::{CudaContext, CudaStream};
use ti_format::gguf::GgmlType;
use ti_hy4::gguf::ptx::{
    validate_smem_caps, Hy4GgufPtx, Hy4gCompactLogitsScratchLayout, Hy4gCompactTopK64Wire,
    Hy4gHist1024ScratchLayout, Hy4gHist1024Wire, Hy4gMoeFmt, Hy4gMoeGroupDesc,
    HY4G_BLOCK_Q8_1_BYTES,
};

fn lcg(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let bits = ((*state >> 40) as u32) as f32 / (1u32 << 24) as f32;
    bits * 2.0 - 1.0
}

fn check_rel_l2(label: &str, got: &[f32], want: &[f32], tol: f64) -> Result<(), String> {
    if got.len() != want.len() {
        return Err(format!("{label}: len {} != {}", got.len(), want.len()));
    }
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut max_abs = 0.0f64;
    for (&g, &w) in got.iter().zip(want.iter()) {
        if !g.is_finite() {
            return Err(format!("{label}: non-finite output {g}"));
        }
        let d = (g as f64) - (w as f64);
        num += d * d;
        den += (w as f64) * (w as f64);
        if d.abs() > max_abs {
            max_abs = d.abs();
        }
    }
    let rel = if den > 1e-18 {
        (num / den).sqrt()
    } else {
        num.sqrt()
    };
    if rel > tol {
        return Err(format!(
            "{label}: rel_l2={rel:.6e} > tol={tol:.6e} (max_abs={max_abs:.6e})"
        ));
    }
    Ok(())
}

fn next_u8_lcg(st: &mut u64) -> u8 {
    *st = st
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*st >> 56) as u8
}

fn make_synthetic_kquant_blocks(dtype: GgmlType, n: usize, k: usize, seed: u64) -> Vec<u8> {
    let mut st = seed;
    let (bs, bb) = match dtype {
        GgmlType::Q2_K => (256usize, BLOCK_Q2_K_BYTES),
        GgmlType::Q3_K => (256usize, BLOCK_Q3_K_BYTES),
        GgmlType::Q4_K => (256usize, BLOCK_Q4_K_BYTES),
        GgmlType::Q5_K => (256usize, BLOCK_Q5_K_BYTES),
        GgmlType::Q6_K => (256usize, BLOCK_Q6_K_BYTES),
        GgmlType::IQ4_XS => (256usize, BLOCK_IQ4_XS_BYTES),
        GgmlType::Q8_0 => (32usize, BLOCK_Q8_0_BYTES),
        GgmlType::Q4_0 => (32usize, BLOCK_Q4_0_BYTES),
        _ => (1usize, 4usize),
    };
    let nb = (n * k) / bs;
    let mut out = vec![0u8; nb * bb];
    for bi in 0..nb {
        let blk = &mut out[bi * bb..(bi + 1) * bb];
        match dtype {
            GgmlType::Q2_K => {
                for b in &mut blk[..80] {
                    *b = next_u8_lcg(&mut st);
                }
                let d_bits = f32_to_f16(0.015 + (next_u8_lcg(&mut st) as f32) * 0.0005);
                let dm_bits = f32_to_f16(0.008 + (next_u8_lcg(&mut st) as f32) * 0.0003);
                blk[80..82].copy_from_slice(&d_bits.to_le_bytes());
                blk[82..84].copy_from_slice(&dm_bits.to_le_bytes());
            }
            GgmlType::Q3_K => {
                for b in &mut blk[..108] {
                    *b = next_u8_lcg(&mut st);
                }
                let d_bits = f32_to_f16(0.002 + (next_u8_lcg(&mut st) as f32) * 0.00008);
                blk[108..110].copy_from_slice(&d_bits.to_le_bytes());
            }
            GgmlType::Q4_K | GgmlType::Q5_K => {
                let d_bits = f32_to_f16(0.01 + (next_u8_lcg(&mut st) as f32) * 0.0004);
                let dm_bits = f32_to_f16(0.005 + (next_u8_lcg(&mut st) as f32) * 0.0002);
                blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                blk[2..4].copy_from_slice(&dm_bits.to_le_bytes());
                for b in &mut blk[4..] {
                    *b = next_u8_lcg(&mut st);
                }
            }
            GgmlType::Q6_K => {
                for b in &mut blk[..208] {
                    *b = next_u8_lcg(&mut st);
                }
                let d_bits = f32_to_f16(0.0002 + (next_u8_lcg(&mut st) as f32) * 0.00001);
                blk[208..210].copy_from_slice(&d_bits.to_le_bytes());
            }
            GgmlType::IQ4_XS => {
                let d_bits = f32_to_f16(0.0004 + (next_u8_lcg(&mut st) as f32) * 0.00002);
                blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                for b in &mut blk[2..] {
                    *b = next_u8_lcg(&mut st);
                }
            }
            GgmlType::Q8_0 => {
                let mut vals = [0.0f32; 32];
                for v in &mut vals {
                    *v = lcg(&mut st);
                }
                quantize_row_q8_0_gguf(&vals, blk);
            }
            GgmlType::Q4_0 => {
                let mut vals = [0.0f32; 32];
                for v in &mut vals {
                    *v = lcg(&mut st);
                }
                quantize_row_q4_0_gguf(&vals, blk);
            }
            _ => {}
        }
    }
    out
}

fn dequant_matrix(dtype: GgmlType, raw: &[u8], n: usize, k: usize) -> Result<Vec<f32>, String> {
    let row_bytes = raw.len() / n;
    let mut out = vec![0.0f32; n * k];
    for r in 0..n {
        dequantize_row_any(
            dtype,
            &raw[r * row_bytes..(r + 1) * row_bytes],
            &mut out[r * k..(r + 1) * k],
        )?;
    }
    Ok(out)
}

fn matmul_ref_f64(w: &[f32], x: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; m * n];
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = 0.0f64;
            for ki in 0..k {
                acc += (w[ni * k + ki] as f64) * (x[mi * k + ki] as f64);
            }
            y[mi * n + ni] = acc as f32;
        }
    }
    y
}

fn test_embed_and_replicate(
    cu_ctx: &CudaContext,
    ptx: &Hy4GgufPtx,
    stream: &CudaStream,
) -> Result<(), String> {
    let vocab = 16usize;
    let hid = 256usize;
    let ids: [i32; 3] = [2, 11, 5];
    let d_ids = cu_ctx.alloc_bytes(ids.len() * 4)?;
    d_ids.upload_async(&ids, stream)?;
    let d_out = cu_ctx.alloc_bytes(ids.len() * 4 * hid * 4)?;

    for dtype in [
        GgmlType::Q8_0,
        GgmlType::Q2_K,
        GgmlType::Q3_K,
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
    ] {
        let raw = make_synthetic_kquant_blocks(dtype, vocab, hid, 0x101 + dtype as u64);
        let deq = dequant_matrix(dtype, &raw, vocab, hid)?;
        let d_w = cu_ctx.alloc_bytes(raw.len())?;
        d_w.upload_async(&raw, stream)?;
        ptx.embed_lookup(
            dtype,
            d_w.as_device_ptr(),
            d_ids.as_device_ptr(),
            d_out.as_device_ptr(),
            ids.len(),
            hid,
            4,
            stream,
        )?;
        let mut got = vec![0.0f32; ids.len() * 4 * hid];
        d_out.download_async(&mut got, stream)?;
        stream.synchronize()?;
        let mut want = vec![0.0f32; ids.len() * 4 * hid];
        for (mi, &tok) in ids.iter().enumerate() {
            let src = &deq[tok as usize * hid..(tok as usize + 1) * hid];
            for s in 0..4 {
                want[(mi * 4 + s) * hid..(mi * 4 + s + 1) * hid].copy_from_slice(src);
            }
        }
        check_rel_l2(&format!("embed_{dtype:?}"), &got, &want, 1e-5)?;
    }

    let mut st = 0x202u64;
    let src_f32: Vec<f32> = (0..ids.len() * hid).map(|_| lcg(&mut st)).collect();
    let d_src = cu_ctx.alloc_bytes(src_f32.len() * 4)?;
    d_src.upload_async(&src_f32, stream)?;
    ptx.replicate_hc(
        d_src.as_device_ptr(),
        d_out.as_device_ptr(),
        ids.len(),
        hid,
        4,
        stream,
    )?;
    let mut got_rep = vec![0.0f32; ids.len() * 4 * hid];
    d_out.download_async(&mut got_rep, stream)?;
    stream.synchronize()?;
    for mi in 0..ids.len() {
        for s in 0..4 {
            let slice = &got_rep[(mi * 4 + s) * hid..(mi * 4 + s + 1) * hid];
            if slice != &src_f32[mi * hid..(mi + 1) * hid] {
                return Err("replicate_hc mismatch".to_string());
            }
        }
    }
    Ok(())
}

fn test_gemv_and_dequant(
    cu_ctx: &CudaContext,
    ptx: &Hy4GgufPtx,
    stream: &CudaStream,
) -> Result<(), String> {
    let n = 48usize;
    let k = 512usize;
    let m_max = 36usize;
    let mut st = 0x303u64;
    let x_f32: Vec<f32> = (0..m_max * k).map(|_| lcg(&mut st)).collect();
    let d_x = cu_ctx.alloc_bytes(x_f32.len() * 4)?;
    d_x.upload_async(&x_f32, stream)?;
    let d_xq8 = cu_ctx.alloc_bytes(m_max * (k / 32) * HY4G_BLOCK_Q8_1_BYTES)?;
    ptx.quantize_q8_1(d_x.as_device_ptr(), d_xq8.as_device_ptr(), m_max, k, stream)?;
    let d_y = cu_ctx.alloc_bytes(m_max * n * 4)?;
    let d_f16 = cu_ctx.alloc_bytes(n * k * 2)?;

    for dtype in [
        GgmlType::Q8_0,
        GgmlType::Q2_K,
        GgmlType::Q3_K,
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::Q4_0,
        GgmlType::IQ4_XS,
    ] {
        let raw = make_synthetic_kquant_blocks(dtype, n, k, 0x400 + dtype as u64);
        let deq = dequant_matrix(dtype, &raw, n, k)?;
        let d_w = cu_ctx.alloc_bytes(raw.len())?;
        d_w.upload_async(&raw, stream)?;

        for m in [1usize, 3, 7] {
            ptx.gemv_quant_q8_1(
                dtype,
                false,
                d_w.as_device_ptr(),
                d_xq8.as_device_ptr(),
                d_y.as_device_ptr(),
                m,
                n,
                k,
                stream,
            )?;
            let mut got = vec![0.0f32; m * n];
            d_y.download_at_async(0, &mut got, stream)?;
            stream.synchronize()?;
            let want = matmul_ref_f64(&deq, &x_f32[..m * k], m, n, k);
            check_rel_l2(&format!("gemv_{dtype:?}_m{m}"), &got, &want, 2.5e-2)?;
        }

        ptx.dequant_to_f16(
            dtype,
            false,
            d_w.as_device_ptr(),
            d_f16.as_device_ptr(),
            n,
            k,
            stream,
        )?;
        let mut got_u16 = vec![0u16; n * k];
        d_f16.download_async(&mut got_u16, stream)?;
        stream.synchronize()?;
        let got_f32: Vec<f32> = got_u16.iter().map(|&h| f16_to_f32(h)).collect();
        check_rel_l2(&format!("dequant_{dtype:?}_f16"), &got_f32, &deq, 2.0e-3)?;

        if matches!(
            dtype,
            GgmlType::Q8_0
                | GgmlType::Q2_K
                | GgmlType::Q3_K
                | GgmlType::Q4_K
                | GgmlType::Q5_K
                | GgmlType::Q6_K
                | GgmlType::IQ4_XS
        ) {
            let r4_bytes = repack_kquant_to_r4_vec(dtype, &raw, n, k)?;
            let d_r4 = cu_ctx.alloc_bytes(r4_bytes.len())?;
            d_r4.upload_async(&r4_bytes, stream)?;
            ptx.dequant_r4_to_f16(dtype, d_r4.as_device_ptr(), d_f16.as_device_ptr(), n, k, stream)?;
            let mut got_r4_u16 = vec![0u16; n * k];
            d_f16.download_async(&mut got_r4_u16, stream)?;
            stream.synchronize()?;
            if got_r4_u16 != got_u16 {
                let first_diff = got_r4_u16
                    .iter()
                    .zip(got_u16.iter())
                    .position(|(a, b)| a != b)
                    .unwrap_or(0);
                return Err(format!(
                    "dequant_{dtype:?}_r4_f16 mismatch at idx={first_diff}: got=0x{:04x} want=0x{:04x}",
                    got_r4_u16[first_diff], got_u16[first_diff]
                ));
            }
        }

        if dtype == GgmlType::Q8_0 {
            let d_soa = cu_ctx.alloc_bytes(raw.len())?;
            ptx.repack_q8_0_to_soa(d_w.as_device_ptr(), d_soa.as_device_ptr(), n, k, stream)?;
            ptx.gemv_quant_q8_1(
                GgmlType::Q8_0,
                true,
                d_soa.as_device_ptr(),
                d_xq8.as_device_ptr(),
                d_y.as_device_ptr(),
                5,
                n,
                k,
                stream,
            )?;
            let mut got_soa = vec![0.0f32; 5 * n];
            d_y.download_at_async(0, &mut got_soa, stream)?;
            stream.synchronize()?;
            let want = matmul_ref_f64(&deq, &x_f32[..5 * k], 5, n, k);
            check_rel_l2("gemv_q8_0_soa_m5", &got_soa, &want, 2.5e-2)?;

            for m in [1usize, 4, 7, 36] {
                ptx.gemv_q8_0_f32(
                    false,
                    d_w.as_device_ptr(),
                    d_x.as_device_ptr(),
                    d_y.as_device_ptr(),
                    m,
                    n,
                    k,
                    stream,
                )?;
                let mut got_raw_f32 = vec![0.0f32; m * n];
                d_y.download_at_async(0, &mut got_raw_f32, stream)?;
                ptx.gemv_q8_0_f32(
                    true,
                    d_soa.as_device_ptr(),
                    d_x.as_device_ptr(),
                    d_y.as_device_ptr(),
                    m,
                    n,
                    k,
                    stream,
                )?;
                let mut got_soa_f32 = vec![0.0f32; m * n];
                d_y.download_at_async(0, &mut got_soa_f32, stream)?;
                stream.synchronize()?;
                let want_m = matmul_ref_f64(&deq, &x_f32[..m * k], m, n, k);
                check_rel_l2(&format!("gemv_q8_0_f32_m{m}"), &got_raw_f32, &want_m, 1e-4)?;
                check_rel_l2(&format!("gemv_q8_0_soa_f32_m{m}"), &got_soa_f32, &want_m, 1e-4)?;
                if got_raw_f32
                    .iter()
                    .zip(got_soa_f32.iter())
                    .any(|(a, b)| a.to_bits() != b.to_bits())
                {
                    return Err(format!("gemv_q8_0_f32 raw vs soa not bit-exact at m={m}"));
                }
                if m == 36 {
                    let x_tail_ptr = d_x.as_device_ptr() + (32 * k * 4) as u64;
                    ptx.gemv_q8_0_f32(
                        true,
                        d_soa.as_device_ptr(),
                        x_tail_ptr,
                        d_y.as_device_ptr(),
                        4,
                        n,
                        k,
                        stream,
                    )?;
                    let mut got_tail4 = vec![0.0f32; 4 * n];
                    d_y.download_at_async(0, &mut got_tail4, stream)?;
                    stream.synchronize()?;
                    let slice36 = &got_soa_f32[32 * n..36 * n];
                    if slice36
                        .iter()
                        .zip(got_tail4.iter())
                        .any(|(a, b)| a.to_bits() != b.to_bits())
                    {
                        return Err(
                            "gemv_q8_0_soa_f32 m=36 tail rows 32..36 != m=4 bit-exact".to_string()
                        );
                    }
                }
            }
        }
    }

    let w_f32: Vec<f32> = (0..n * k).map(|_| lcg(&mut st)).collect();
    let w_bf16: Vec<u16> = w_f32.iter().map(|&v| f32_to_bf16(v)).collect();
    let w_bf16_deq: Vec<f32> = w_bf16
        .iter()
        .map(|&u| f32::from_bits((u as u32) << 16))
        .collect();
    let d_wbf = cu_ctx.alloc_bytes(w_bf16.len() * 2)?;
    d_wbf.upload_async(&w_bf16, stream)?;
    for m in [1usize, 5, 7] {
        ptx.gemv_float_f32(
            GgmlType::BF16,
            d_wbf.as_device_ptr(),
            d_x.as_device_ptr(),
            d_y.as_device_ptr(),
            m,
            n,
            k,
            stream,
        )?;
        let mut got = vec![0.0f32; m * n];
        d_y.download_at_async(0, &mut got, stream)?;
        stream.synchronize()?;
        let want = matmul_ref_f64(&w_bf16_deq, &x_f32[..m * k], m, n, k);
        check_rel_l2(&format!("gemv_bf16_m{m}"), &got, &want, 1e-4)?;
    }

    let d_wf32 = cu_ctx.alloc_bytes(w_f32.len() * 4)?;
    d_wf32.upload_async(&w_f32, stream)?;
    ptx.gemv_float_f32(
        GgmlType::F32,
        d_wf32.as_device_ptr(),
        d_x.as_device_ptr(),
        d_y.as_device_ptr(),
        4,
        n,
        k,
        stream,
    )?;
    let mut got_f32 = vec![0.0f32; 4 * n];
    d_y.download_at_async(0, &mut got_f32, stream)?;
    stream.synchronize()?;
    let want_f32 = matmul_ref_f64(&w_f32, &x_f32[..4 * k], 4, n, k);
    check_rel_l2("gemv_f32_m4", &got_f32, &want_f32, 1e-4)?;
    Ok(())
}

fn test_mla_split_kb_vb(
    cu_ctx: &CudaContext,
    ptx: &Hy4GgufPtx,
    stream: &CudaStream,
) -> Result<(), String> {
    let m = 2usize;
    let nh = 4usize;
    let qk_nope = 192usize;
    let kv_lora = 512usize;
    let v_head = 256usize;
    let theta = 10_000.0f32;
    let pos: [i32; 2] = [3, 17];
    let mut st = 0x505u64;

    let q_b: Vec<f32> = (0..m * nh * (qk_nope + 64)).map(|_| lcg(&mut st)).collect();
    let kb_raw = make_synthetic_kquant_blocks(GgmlType::Q8_0, nh * kv_lora, qk_nope, 0x506);
    let kb_deq = dequant_matrix(GgmlType::Q8_0, &kb_raw, nh * kv_lora, qk_nope)?;
    let d_qb = cu_ctx.alloc_bytes(q_b.len() * 4)?;
    let d_kb = cu_ctx.alloc_bytes(kb_raw.len())?;
    let d_pos = cu_ctx.alloc_bytes(pos.len() * 4)?;
    let d_qabs = cu_ctx.alloc_bytes(m * nh * (kv_lora + 64) * 4)?;
    d_qb.upload_async(&q_b, stream)?;
    d_kb.upload_async(&kb_raw, stream)?;
    d_pos.upload_async(&pos, stream)?;

    ptx.mla_prep_q(
        GgmlType::Q8_0,
        d_qb.as_device_ptr(),
        d_kb.as_device_ptr(),
        d_pos.as_device_ptr(),
        d_qabs.as_device_ptr(),
        m,
        nh,
        qk_nope,
        kv_lora,
        theta,
        stream,
    )?;
    let mut got_qabs = vec![0.0f32; m * nh * (kv_lora + 64)];
    d_qabs.download_async(&mut got_qabs, stream)?;
    stream.synchronize()?;

    let mut want_qabs = vec![0.0f32; m * nh * (kv_lora + 64)];
    for mi in 0..m {
        for h in 0..nh {
            let qr = &q_b[(mi * nh + h) * (qk_nope + 64)..];
            let dst = &mut want_qabs[(mi * nh + h) * (kv_lora + 64)..];
            for r in 0..kv_lora {
                let mut acc = 0.0f64;
                let w = &kb_deq[(h * kv_lora + r) * qk_nope..];
                for k in 0..qk_nope {
                    acc += (w[k] as f64) * (qr[k] as f64);
                }
                dst[r] = acc as f32;
            }
            for pair in 0..32 {
                let freq = (-((2 * pair) as f64 / 64.0) * (theta as f64).ln()).exp();
                let ang = (pos[mi] as f64) * freq;
                let (sn, cs) = ang.sin_cos();
                let x0 = qr[qk_nope + 2 * pair] as f64;
                let x1 = qr[qk_nope + 2 * pair + 1] as f64;
                dst[kv_lora + 2 * pair] = (x0 * cs - x1 * sn) as f32;
                dst[kv_lora + 2 * pair + 1] = (x0 * sn + x1 * cs) as f32;
            }
        }
    }
    check_rel_l2("mla_prep_q_q8_0", &got_qabs, &want_qabs, 2.5e-2)?;

    let ctx: Vec<f32> = (0..m * nh * kv_lora).map(|_| lcg(&mut st)).collect();
    let gate: Vec<f32> = (0..m * nh * v_head).map(|_| lcg(&mut st)).collect();
    let d_ctx = cu_ctx.alloc_bytes(ctx.len() * 4)?;
    let d_gate = cu_ctx.alloc_bytes(gate.len() * 4)?;
    d_ctx.upload_async(&ctx, stream)?;
    d_gate.upload_async(&gate, stream)?;

    for vb_dt in [GgmlType::Q8_0, GgmlType::Q4_K] {
        let vb_raw = make_synthetic_kquant_blocks(vb_dt, nh * v_head, kv_lora, 0x510 + vb_dt as u64);
        let vb_deq = dequant_matrix(vb_dt, &vb_raw, nh * v_head, kv_lora)?;
        let d_vb = cu_ctx.alloc_bytes(vb_raw.len())?;
        d_vb.upload_async(&vb_raw, stream)?;
        ptx.mla_vup_gate(
            vb_dt,
            d_ctx.as_device_ptr(),
            d_vb.as_device_ptr(),
            d_gate.as_device_ptr(),
            d_qb.as_device_ptr(),
            m,
            nh,
            v_head,
            kv_lora,
            stream,
        )?;
        let mut got_v = vec![0.0f32; m * nh * v_head];
        d_qb.download_async(&mut got_v, stream)?;
        stream.synchronize()?;
        let mut want_v = vec![0.0f32; m * nh * v_head];
        for mi in 0..m {
            for h in 0..nh {
                let cr = &ctx[(mi * nh + h) * kv_lora..];
                let gr = &gate[(mi * nh + h) * v_head..];
                let dst = &mut want_v[(mi * nh + h) * v_head..];
                for r in 0..v_head {
                    let mut acc = 0.0f64;
                    let w = &vb_deq[(h * v_head + r) * kv_lora..];
                    for k in 0..kv_lora {
                        acc += (w[k] as f64) * (cr[k] as f64);
                    }
                    let sg = 1.0f64 / (1.0f64 + (-(gr[r] as f64)).exp());
                    dst[r] = (acc * sg) as f32;
                }
            }
        }
        check_rel_l2(&format!("mla_vup_gate_{vb_dt:?}"), &got_v, &want_v, 2.5e-2)?;
    }
    Ok(())
}

fn test_engram_tok_major(
    cu_ctx: &CudaContext,
    ptx: &Hy4GgufPtx,
    stream: &CudaStream,
) -> Result<(), String> {
    let m = 2usize;
    let n_cols = 16usize;
    let ple_dim = 96usize;
    let mut st = 0x606u64;

    let raw_f32: Vec<f32> = (0..m * n_cols * ple_dim).map(|_| lcg(&mut st)).collect();
    let lnw: Vec<f32> = (0..n_cols * ple_dim)
        .map(|_| 0.8 + 0.4 * lcg(&mut st))
        .collect();
    let valid: Vec<u8> = (0..m * n_cols)
        .map(|i| if i % 5 == 0 { 0u8 } else { 1u8 })
        .collect();
    let d_raw = cu_ctx.alloc_bytes(raw_f32.len() * 4)?;
    let d_lnw = cu_ctx.alloc_bytes(lnw.len() * 4)?;
    let d_val = cu_ctx.alloc_bytes(valid.len())?;
    let d_er = cu_ctx.alloc_bytes(m * n_cols * ple_dim * 4)?;
    d_raw.upload_async(&raw_f32, stream)?;
    d_lnw.upload_async(&lnw, stream)?;
    d_val.upload_async(&valid, stream)?;
    ptx.engram_rows(
        d_raw.as_device_ptr(),
        d_lnw.as_device_ptr(),
        d_val.as_device_ptr(),
        d_er.as_device_ptr(),
        m,
        n_cols,
        ple_dim,
        stream,
    )?;
    let mut got_er = vec![0.0f32; m * n_cols * ple_dim];
    d_er.download_async(&mut got_er, stream)?;
    stream.synchronize()?;

    let mut want_er = vec![0.0f32; m * n_cols * ple_dim];
    for mi in 0..m {
        for c in 0..n_cols {
            let src = &raw_f32[(mi * n_cols + c) * ple_dim..(mi * n_cols + c + 1) * ple_dim];
            let dst = &mut want_er[(mi * n_cols + c) * ple_dim..(mi * n_cols + c + 1) * ple_dim];
            let ss: f64 = src.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let inv = 1.0f64 / (ss / ple_dim as f64 + 1.1920929e-7f64).sqrt();
            let vm = if valid[mi * n_cols + c] != 0 { 1.0 } else { 0.0 };
            for i in 0..ple_dim {
                dst[i] = ((src[i] as f64) * inv * (lnw[c * ple_dim + i] as f64) * vm) as f32;
            }
        }
    }
    check_rel_l2("engram_rows_f32", &got_er, &want_er, 1e-5)?;

    for hid in [256usize, 3072usize] {
        let mut x: Vec<f32> = (0..m * 4 * hid).map(|_| lcg(&mut st)).collect();
        let kv_tm: Vec<f32> = (0..m * 5 * hid).map(|_| lcg(&mut st)).collect();
        let kvb: Vec<f32> = (0..5 * hid).map(|_| 0.1 * lcg(&mut st)).collect();
        let egate: Vec<f32> = (0..4 * hid).map(|_| 0.5 + 0.2 * lcg(&mut st)).collect();
        let pre_gamma: Vec<f32> = (0..hid).map(|_| 0.9 + 0.2 * lcg(&mut st)).collect();
        let hcs: Vec<f32> = (0..4 * hid).map(|_| 0.2 * lcg(&mut st)).collect();
        let d_x = cu_ctx.alloc_bytes(x.len() * 4)?;
        let d_kv = cu_ctx.alloc_bytes(kv_tm.len() * 4)?;
        let d_kvb = cu_ctx.alloc_bytes(kvb.len() * 4)?;
        let d_eg = cu_ctx.alloc_bytes(egate.len() * 4)?;
        let d_pg = cu_ctx.alloc_bytes(pre_gamma.len() * 4)?;
        let d_hc = cu_ctx.alloc_bytes(hcs.len() * 4)?;
        d_x.upload_async(&x, stream)?;
        d_kv.upload_async(&kv_tm, stream)?;
        d_kvb.upload_async(&kvb, stream)?;
        d_eg.upload_async(&egate, stream)?;
        d_pg.upload_async(&pre_gamma, stream)?;
        d_hc.upload_async(&hcs, stream)?;
        ptx.engram_apply(
            d_x.as_device_ptr(),
            d_kv.as_device_ptr(),
            d_kvb.as_device_ptr(),
            d_eg.as_device_ptr(),
            d_pg.as_device_ptr(),
            d_hc.as_device_ptr(),
            d_val.as_device_ptr(),
            m,
            hid,
            n_cols,
            stream,
        )?;
        let mut got_x = vec![0.0f32; x.len()];
        d_x.download_async(&mut got_x, stream)?;
        stream.synchronize()?;

        for mi in 0..m {
            for j in 0..4 {
                let xs = &mut x[(mi * 4 + j) * hid..(mi * 4 + j + 1) * hid];
                let key = &kv_tm[(mi * 5 + j) * hid..(mi * 5 + j + 1) * hid];
                let val = &kv_tm[(mi * 5 + 4) * hid..(mi * 5 + 5) * hid];
                let mut sx = 0.0f64;
                let mut sk = 0.0f64;
                let mut sv = 0.0f64;
                let mut rdot = 0.0f64;
                for d in 0..hid {
                    let a = xs[d] as f64;
                    let k = key[d] as f64 + kvb[j * hid + d] as f64;
                    let v = val[d] as f64 + kvb[4 * hid + d] as f64;
                    sx += a * a;
                    sk += k * k;
                    sv += v * v;
                    rdot += a * k * egate[j * hid + d] as f64;
                }
                let eps = 1.1920929e-7f64;
                let xi = 1.0 / (sx / hid as f64 + eps).sqrt();
                let ki = 1.0 / (sk / hid as f64 + eps).sqrt();
                let vi = 1.0 / (sv / hid as f64 + eps).sqrt();
                let dot = (rdot * xi * ki) / (hid as f64).sqrt();
                let mag = dot.abs().max(1e-6).sqrt();
                let gate = 1.0 / (1.0 + (-(if dot < 0.0 { -mag } else { mag })).exp());
                for d in 0..hid {
                    let v = val[d] as f64 + kvb[4 * hid + d] as f64;
                    xs[d] = (xs[d] as f64
                        + (v * vi * pre_gamma[d] as f64) * (gate + hcs[j * hid + d] as f64))
                        as f32;
                }
            }
        }
        check_rel_l2(&format!("engram_apply_hid{hid}"), &got_x, &x, 1e-4)?;
    }
    Ok(())
}

fn test_router_and_moe_soa16(
    cu_ctx: &CudaContext,
    ptx: &Hy4GgufPtx,
    stream: &CudaStream,
) -> Result<(), String> {
    let e = 512usize;
    let k_top = 16usize;
    let m = 2usize;
    let scale = 3.998f32;
    let mut st = 0x707u64;
    let mut logits = vec![-25.0f32; m * e];
    for i in 0..e {
        logits[i] = lcg(&mut st) * 3.0;
    }
    let bias: Vec<f32> = (0..e).map(|_| lcg(&mut st) * 0.1).collect();
    let steer: Vec<f32> = (0..e).map(|_| lcg(&mut st) * 0.25).collect();
    let d_lg = cu_ctx.alloc_bytes(logits.len() * 4)?;
    let d_b = cu_ctx.alloc_bytes(bias.len() * 4)?;
    let d_st = cu_ctx.alloc_bytes(steer.len() * 4)?;
    let d_idx = cu_ctx.alloc_bytes(m * k_top * 4)?;
    let d_wt = cu_ctx.alloc_bytes(m * k_top * 4)?;
    d_lg.upload_async(&logits, stream)?;
    d_b.upload_async(&bias, stream)?;
    d_st.upload_async(&steer, stream)?;

    ptx.router_topk_warp(
        d_lg.as_device_ptr(),
        d_b.as_device_ptr(),
        0,
        0.0,
        d_idx.as_device_ptr(),
        d_wt.as_device_ptr(),
        e,
        k_top,
        scale,
        m,
        stream,
    )?;
    let mut idx_a = vec![0i32; m * k_top];
    let mut wt_a = vec![0.0f32; m * k_top];
    d_idx.download_async(&mut idx_a, stream)?;
    d_wt.download_async(&mut wt_a, stream)?;

    ptx.router_topk_warp(
        d_lg.as_device_ptr(),
        d_b.as_device_ptr(),
        d_st.as_device_ptr(),
        0.0,
        d_idx.as_device_ptr(),
        d_wt.as_device_ptr(),
        e,
        k_top,
        scale,
        m,
        stream,
    )?;
    let mut idx_b = vec![0i32; m * k_top];
    let mut wt_b = vec![0.0f32; m * k_top];
    d_idx.download_async(&mut idx_b, stream)?;
    d_wt.download_async(&mut wt_b, stream)?;
    stream.synchronize()?;
    if idx_a != idx_b || wt_a.iter().zip(&wt_b).any(|(a, b)| a.to_bits() != b.to_bits()) {
        return Err("router steer_strength=0.0 is not bit-exact no-op".to_string());
    }
    let row1_sum: f32 = wt_a[k_top..2 * k_top].iter().sum();
    if !row1_sum.is_finite() || row1_sum > 0.05 {
        return Err(format!(
            "router 2^-14 floor check failed on tiny logits: sum={row1_sum}"
        ));
    }

    let d = 256usize;
    let ff = 256usize;
    let x_f32: Vec<f32> = (0..m * d).map(|_| lcg(&mut st) * 3.0).collect();
    let d_x = cu_ctx.alloc_bytes(x_f32.len() * 4)?;
    d_x.upload_async(&x_f32, stream)?;
    let d_xq8 = cu_ctx.alloc_bytes(m * (d / 32) * HY4G_BLOCK_Q8_1_BYTES)?;
    ptx.quantize_q8_1(d_x.as_device_ptr(), d_xq8.as_device_ptr(), m, d, stream)?;
    let d_mid = cu_ctx.alloc_bytes(m * ff * 4)?;
    let d_mid_q8 = cu_ctx.alloc_bytes(m * (ff / 32) * HY4G_BLOCK_Q8_1_BYTES)?;
    let d_ypairs = cu_ctx.alloc_bytes(m * d * 4)?;
    let d_dst = cu_ctx.alloc_bytes(m * d * 4)?;
    let d_f16 = cu_ctx.alloc_bytes(ff * d * 2)?;

    for (g_dt, u_dt, dn_dt, label) in [
        (GgmlType::Q2_K, GgmlType::Q2_K, GgmlType::Q2_K, "Q2_K"),
        (GgmlType::Q3_K, GgmlType::Q3_K, GgmlType::Q3_K, "Q3_K"),
        (GgmlType::Q4_K, GgmlType::Q4_K, GgmlType::Q4_K, "Q4_K"),
        (GgmlType::Q5_K, GgmlType::Q5_K, GgmlType::Q5_K, "Q5_K"),
        (GgmlType::Q6_K, GgmlType::Q6_K, GgmlType::Q6_K, "Q6_K"),
        (GgmlType::IQ4_XS, GgmlType::IQ4_XS, GgmlType::IQ4_XS, "IQ4_XS"),
        (GgmlType::Q2_K, GgmlType::Q2_K, GgmlType::Q3_K, "Q2K_Q2K_Q3K"),
        (GgmlType::Q2_K, GgmlType::Q3_K, GgmlType::Q4_K, "Q2K_Q3K_Q4K"),
    ] {
        let g_raw = make_synthetic_kquant_blocks(g_dt, ff, d, 0x800 + g_dt as u64);
        let u_raw = make_synthetic_kquant_blocks(u_dt, ff, d, 0x810 + u_dt as u64);
        let dn_raw = make_synthetic_kquant_blocks(dn_dt, d, ff, 0x820 + dn_dt as u64);
        let g_deq = dequant_matrix(g_dt, &g_raw, ff, d)?;
        let u_deq = dequant_matrix(u_dt, &u_raw, ff, d)?;
        let dn_deq = dequant_matrix(dn_dt, &dn_raw, d, ff)?;
        let d_g = cu_ctx.alloc_bytes(g_raw.len())?;
        let d_u = cu_ctx.alloc_bytes(u_raw.len())?;
        let d_dn = cu_ctx.alloc_bytes(dn_raw.len())?;
        let d_g_s = cu_ctx.alloc_bytes(g_raw.len())?;
        let d_u_s = cu_ctx.alloc_bytes(u_raw.len())?;
        let d_dn_s = cu_ctx.alloc_bytes(dn_raw.len())?;
        d_g.upload_async(&g_raw, stream)?;
        d_u.upload_async(&u_raw, stream)?;
        d_dn.upload_async(&dn_raw, stream)?;

        ptx.repack_soa16(g_dt, d_g.as_device_ptr(), d_g_s.as_device_ptr(), ff, d, stream)?;
        ptx.repack_soa16(u_dt, d_u.as_device_ptr(), d_u_s.as_device_ptr(), ff, d, stream)?;
        ptx.repack_soa16(dn_dt, d_dn.as_device_ptr(), d_dn_s.as_device_ptr(), d, ff, stream)?;

        if g_dt == u_dt && u_dt == dn_dt {
            ptx.dequant_to_f16(
                g_dt,
                true,
                d_g_s.as_device_ptr(),
                d_f16.as_device_ptr(),
                ff,
                d,
                stream,
            )?;
            let mut got_s16 = vec![0u16; ff * d];
            d_f16.download_async(&mut got_s16, stream)?;
            stream.synchronize()?;
            let got_sf32: Vec<f32> = got_s16.iter().map(|&h| f16_to_f32(h)).collect();
            check_rel_l2(&format!("dequant_soa16_{label}"), &got_sf32, &g_deq, 2.0e-3)?;
        }

        let mut desc = Hy4gMoeGroupDesc {
            gate_ptr: d_g_s.as_device_ptr(),
            up_ptr: d_u_s.as_device_ptr(),
            down_ptr: d_dn_s.as_device_ptr(),
            m_cnt: m as i32,
            mid_base: 0,
            tok_ids: [0; 8],
            weights: [0.0; 8],
        };
        desc.tok_ids[0] = 0;
        desc.tok_ids[1] = 1;
        desc.weights[0] = 0.7;
        desc.weights[1] = 1.3;
        let d_desc = cu_ctx.alloc_bytes(core::mem::size_of::<Hy4gMoeGroupDesc>())?;
        d_desc.upload_async(&[desc], stream)?;
        let g_fmt = Hy4gMoeFmt::from_ggml(g_dt, true)?;
        let u_fmt = Hy4gMoeFmt::from_ggml(u_dt, true)?;
        let dn_fmt = Hy4gMoeFmt::from_ggml(dn_dt, true)?;
        ptx.moe_grouped_gu_swiglu10(
            d_desc.as_device_ptr(),
            d_xq8.as_device_ptr(),
            d_x.as_device_ptr(),
            d_mid.as_device_ptr(),
            1,
            ff,
            d,
            g_fmt,
            u_fmt,
            stream,
        )?;
        ptx.quantize_q8_1(d_mid.as_device_ptr(), d_mid_q8.as_device_ptr(), m, ff, stream)?;
        ptx.moe_grouped_down_pairs(
            d_desc.as_device_ptr(),
            d_mid_q8.as_device_ptr(),
            d_mid.as_device_ptr(),
            d_ypairs.as_device_ptr(),
            1,
            d,
            ff,
            dn_fmt,
            stream,
        )?;
        let d_pm = cu_ctx.alloc_bytes(m * 4)?;
        let d_pw = cu_ctx.alloc_bytes(m * 4)?;
        d_pm.upload_async(&[0i32, 1i32], stream)?;
        d_pw.upload_async(&[0.7f32, 1.3f32], stream)?;
        d_dst.memset_zero_async(0, d_dst.bytes(), stream)?;
        ptx.moe_reduce_pairs(
            d_ypairs.as_device_ptr(),
            d_pm.as_device_ptr(),
            d_pw.as_device_ptr(),
            d_dst.as_device_ptr(),
            m,
            1,
            d,
            stream,
        )?;
        let mut got_dst = vec![0.0f32; m * d];
        d_dst.download_async(&mut got_dst, stream)?;
        stream.synchronize()?;

        let g_ref = matmul_ref_f64(&g_deq, &x_f32, m, ff, d);
        let u_ref = matmul_ref_f64(&u_deq, &x_f32, m, ff, d);
        let mut mid_ref = vec![0.0f32; m * ff];
        for i in 0..m * ff {
            let g = g_ref[i] as f64;
            let u = u_ref[i] as f64;
            let si = (g / (1.0 + (-g).exp())).min(10.0);
            let uc = u.clamp(-10.0, 10.0);
            mid_ref[i] = (si * uc) as f32;
        }
        let mut dn_ref = matmul_ref_f64(&dn_deq, &mid_ref, m, d, ff);
        for v in &mut dn_ref[..d] {
            *v *= 0.7;
        }
        for v in &mut dn_ref[d..] {
            *v *= 1.3;
        }
        check_rel_l2(&format!("moe_soa16_{label}"), &got_dst, &dn_ref, 3.5e-2)?;
    }
    Ok(())
}

fn test_dfly21_and_logits(
    cu_ctx: &CudaContext,
    ptx: &Hy4GgufPtx,
    stream: &CudaStream,
) -> Result<(), String> {
    let d = 256usize;
    let rank = 128usize;
    let b = 4usize;
    let vocab = 4096usize;
    let mut st = 0x909u64;

    let embed0: Vec<f32> = (0..d).map(|_| lcg(&mut st)).collect();
    let target_h: Vec<f32> = (0..d).map(|_| lcg(&mut st)).collect();
    let enorm: Vec<f32> = (0..d).map(|_| 0.8 + 0.3 * lcg(&mut st)).collect();
    let hnorm: Vec<f32> = (0..d).map(|_| 0.8 + 0.3 * lcg(&mut st)).collect();
    let mut blocks: Vec<f32> = (0..b * d).map(|_| lcg(&mut st)).collect();
    let fused: Vec<f32> = (0..d).map(|_| lcg(&mut st)).collect();
    let g0: Vec<f32> = (0..d).map(|_| lcg(&mut st)).collect();
    let g1: Vec<f32> = (0..d).map(|_| lcg(&mut st)).collect();
    let g2: Vec<f32> = (0..d).map(|_| lcg(&mut st)).collect();
    let d_e0 = cu_ctx.alloc_bytes(d * 4)?;
    let d_th = cu_ctx.alloc_bytes(d * 4)?;
    let d_en = cu_ctx.alloc_bytes(d * 4)?;
    let d_hn = cu_ctx.alloc_bytes(d * 4)?;
    let d_cat_f32 = cu_ctx.alloc_bytes(2 * d * 4)?;
    let d_cat_q8 = cu_ctx.alloc_bytes((2 * d / 32) * HY4G_BLOCK_Q8_1_BYTES)?;
    let d_blk = cu_ctx.alloc_bytes(b * d * 4)?;
    let d_fus = cu_ctx.alloc_bytes(d * 4)?;
    let d_g0 = cu_ctx.alloc_bytes(d * 4)?;
    let d_g1 = cu_ctx.alloc_bytes(d * 4)?;
    let d_g2 = cu_ctx.alloc_bytes(d * 4)?;
    d_e0.upload_async(&embed0, stream)?;
    d_th.upload_async(&target_h, stream)?;
    d_en.upload_async(&enorm, stream)?;
    d_hn.upload_async(&hnorm, stream)?;
    d_blk.upload_async(&blocks, stream)?;
    d_fus.upload_async(&fused, stream)?;
    d_g0.upload_async(&g0, stream)?;
    d_g1.upload_async(&g1, stream)?;
    d_g2.upload_async(&g2, stream)?;

    ptx.dfly21_fuse012_prep_q8(
        d_e0.as_device_ptr(),
        d_th.as_device_ptr(),
        d_en.as_device_ptr(),
        d_hn.as_device_ptr(),
        d_cat_f32.as_device_ptr(),
        d_cat_q8.as_device_ptr(),
        d,
        1e-5,
        stream,
    )?;
    ptx.dfly21_fuse012_add(
        d_blk.as_device_ptr(),
        d_fus.as_device_ptr(),
        d_g0.as_device_ptr(),
        d_g1.as_device_ptr(),
        d_g2.as_device_ptr(),
        b,
        d,
        stream,
    )?;
    let mut got_blk = vec![0.0f32; b * d];
    d_blk.download_async(&mut got_blk, stream)?;
    stream.synchronize()?;
    for i in 0..d {
        blocks[i] += g0[i] * fused[i];
        blocks[d + i] += g1[i] * fused[i];
        blocks[2 * d + i] += g2[i] * fused[i];
    }
    check_rel_l2("dfly21_fuse012_add", &got_blk, &blocks, 1e-5)?;

    let lc_low: Vec<f32> = (0..rank).map(|_| lcg(&mut st)).collect();
    let conf_w: Vec<f32> = (0..d + rank).map(|_| lcg(&mut st) * 0.2).collect();
    let conf_b = 0.35f32;
    let slot_scale = 0.75f32;
    let d_lc = cu_ctx.alloc_bytes(rank * 4)?;
    let d_lc_q8 = cu_ctx.alloc_bytes((rank / 32) * HY4G_BLOCK_Q8_1_BYTES)?;
    let d_cw = cu_ctx.alloc_bytes((d + rank) * 4)?;
    let d_conf = cu_ctx.alloc_bytes(4)?;
    d_lc.upload_async(&lc_low, stream)?;
    d_cw.upload_async(&conf_w, stream)?;

    ptx.dfly21_lc_scale_q8(
        d_lc.as_device_ptr(),
        d_lc_q8.as_device_ptr(),
        slot_scale,
        rank,
        stream,
    )?;
    ptx.dfly21_conf_lc(
        d_th.as_device_ptr(),
        d_lc.as_device_ptr(),
        d_cw.as_device_ptr(),
        conf_b,
        d_conf.as_device_ptr(),
        d,
        rank,
        stream,
    )?;
    let mut got_conf = [0.0f32; 1];
    d_conf.download_async(&mut got_conf, stream)?;
    stream.synchronize()?;
    let mut cdot = conf_b as f64;
    for i in 0..d {
        cdot += (conf_w[i] as f64) * (target_h[i] as f64);
    }
    for i in 0..rank {
        cdot += (conf_w[d + i] as f64) * ((lc_low[i] * slot_scale) as f64);
    }
    let want_conf = (1.0 / (1.0 + (-cdot).exp())) as f32;
    if (got_conf[0] - want_conf).abs() > 1e-4 {
        return Err(format!(
            "dfly21_conf_lc mismatch: got={} want={want_conf}",
            got_conf[0]
        ));
    }

    let base_logits: Vec<f32> = (0..vocab).map(|_| lcg(&mut st) * 4.0).collect();
    let out_proj_raw = make_synthetic_kquant_blocks(GgmlType::Q8_0, vocab, rank, 0x999);
    let out_proj_deq = dequant_matrix(GgmlType::Q8_0, &out_proj_raw, vocab, rank)?;
    let d_base = cu_ctx.alloc_bytes(vocab * 4)?;
    let d_op = cu_ctx.alloc_bytes(out_proj_raw.len())?;
    let d_outl = cu_ctx.alloc_bytes(vocab * 4)?;
    d_base.upload_async(&base_logits, stream)?;
    d_op.upload_async(&out_proj_raw, stream)?;
    ptx.dfly21_add_out_proj(
        GgmlType::Q8_0,
        d_base.as_device_ptr(),
        d_op.as_device_ptr(),
        d_lc_q8.as_device_ptr(),
        d_outl.as_device_ptr(),
        vocab,
        rank,
        stream,
    )?;
    let mut got_outl = vec![0.0f32; vocab];
    d_outl.download_async(&mut got_outl, stream)?;
    stream.synchronize()?;
    let scaled_lc: Vec<f32> = lc_low.iter().map(|&v| v * slot_scale).collect();
    let delta = matmul_ref_f64(&out_proj_deq, &scaled_lc, 1, vocab, rank);
    let want_outl: Vec<f32> = base_logits
        .iter()
        .zip(&delta)
        .map(|(&b0, &dl)| b0 + dl)
        .collect();
    check_rel_l2("dfly21_add_out_proj_q8_0", &got_outl, &want_outl, 2.5e-2)?;

    let mut logits_rows = vec![-12.0f32; 2 * vocab];
    logits_rows[37] = 14.0;
    logits_rows[105] = 13.0;
    logits_rows[512] = 12.2;
    for i in 0..vocab {
        logits_rows[vocab + i] = 0.0;
    }
    let d_lrows = cu_ctx.alloc_bytes(logits_rows.len() * 4)?;
    d_lrows.upload_async(&logits_rows, stream)?;

    let topk_layout = Hy4gCompactLogitsScratchLayout::for_max_rows(2);
    let d_tk_sc = cu_ctx.alloc_bytes(topk_layout.total_bytes)?;
    let d_tk_out = cu_ctx.alloc_bytes(2 * core::mem::size_of::<Hy4gCompactTopK64Wire>())?;
    ptx.logits_topk64_z(
        d_lrows.as_device_ptr(),
        0,
        1.0,
        d_tk_sc.as_device_ptr(),
        topk_layout,
        d_tk_out.as_device_ptr(),
        2,
        vocab,
        stream,
    )?;
    let mut tk_wires = [Hy4gCompactTopK64Wire::default(); 2];
    d_tk_out.download_async(&mut tk_wires, stream)?;
    stream.synchronize()?;
    let (p0, z0) = tk_wires[0].to_pairs_and_z(vocab);
    if p0.is_empty() || p0[0].0 != 37 || !(z0 > 1.0) {
        return Err(format!("logits_topk64_z row0 bad: p0={:?} z0={z0}", p0.first()));
    }

    let h_layout = Hy4gHist1024ScratchLayout::for_max_rows(2);
    let d_h_sc = cu_ctx.alloc_bytes(h_layout.total_bytes)?;
    let d_h_out = cu_ctx.alloc_bytes(2 * core::mem::size_of::<Hy4gHist1024Wire>())?;
    ptx.logits_hist1024(
        d_lrows.as_device_ptr(),
        0,
        0,
        0,
        1.0,
        0.90,
        0,
        d_h_sc.as_device_ptr(),
        h_layout,
        d_h_out.as_device_ptr(),
        2,
        vocab,
        stream,
    )?;
    let mut h_wires = vec![Hy4gHist1024Wire::default(); 2];
    d_h_out.download_async(&mut h_wires, stream)?;
    stream.synchronize()?;
    if h_wires[0].is_overflow() {
        return Err("logits_hist1024 row0 (peaked) unexpectedly overflowed".to_string());
    }
    if !h_wires[1].is_overflow() {
        return Err("logits_hist1024 row1 (flat 4096) did not set overflow=1".to_string());
    }
    let (hp0, hz0) = h_wires[0]
        .to_pairs_and_z(vocab)
        .ok_or_else(|| "logits_hist1024 row0 returned None".to_string())?;
    if !hp0.iter().any(|&(id, _)| id == 37) || ((hz0 - z0).abs() / z0) > 1e-4 {
        return Err(format!(
            "logits_hist1024 row0 mismatch: len={} hz0={hz0} z0={z0}",
            hp0.len()
        ));
    }

    let d_am = cu_ctx.alloc_bytes(2 * 4)?;
    let mut h_am = cu_ctx.alloc_pinned_bytes(64)?;
    ptx.argmax_f32(
        d_lrows.as_device_ptr(),
        d_am.as_device_ptr(),
        0,
        vocab,
        2,
        stream,
    )?;
    {
        // SAFETY: h_am holds 64 pinned bytes >= 2 i32 elements.
        let ids = unsafe { core::slice::from_raw_parts_mut(h_am.as_mut_ptr() as *mut i32, 2) };
        d_am.download_at_async(0, ids, stream)?;
        stream.synchronize()?;
        if ids[0] != 37 || ids[1] != 0 {
            return Err(format!("argmax_f32 4B DtoH mismatch: got {:?}", ids));
        }
    }

    let g_am = stream.capture_graph(|s| {
        ptx.argmax_f32(
            d_lrows.as_device_ptr(),
            d_am.as_device_ptr(),
            0,
            vocab,
            2,
            s,
        )
    })?;
    d_am.memset_zero_async(0, d_am.bytes(), stream)?;
    g_am.launch(stream)?;
    {
        // SAFETY: h_am holds 64 pinned bytes >= 2 i32 elements.
        let ids = unsafe { core::slice::from_raw_parts_mut(h_am.as_mut_ptr() as *mut i32, 2) };
        d_am.download_at_async(0, ids, stream)?;
        stream.synchronize()?;
        if ids[0] != 37 || ids[1] != 0 {
            return Err(format!("argmax_f32 graph replay mismatch: got {:?}", ids));
        }
    }
    Ok(())
}

fn test_mla_swa_attn_ring_cap(
    cu_ctx: &CudaContext,
    ptx: &Hy4GgufPtx,
    stream: &CudaStream,
) -> Result<(), String> {
    let nh = 16usize;
    let window = 512usize;
    let ring_cap = 768usize;
    let n_rings = 2usize;
    let ring_id = 1usize;
    let m = 3usize;
    let seq_lens = [36i32, 540i32, 790i32];
    let swa_rings = [ring_id as i32; 3];
    let mut st = 0xA112u64;

    let qa: Vec<f32> = (0..m * nh * 576).map(|_| lcg(&mut st) * 0.5).collect();
    let sinks: Vec<f32> = (0..nh).map(|_| lcg(&mut st) * 0.3).collect();
    let total_slots = n_rings * ring_cap;
    let mut kv_f32_slots = vec![0.0f32; total_slots * 576];
    for s in 0..ring_cap {
        let base = (ring_id * ring_cap + s) * 576;
        for c in 0..576 {
            kv_f32_slots[base + c] = lcg(&mut st) * 0.5;
        }
    }

    let mut cache_f16 = vec![0u16; total_slots * 576];
    let mut kv_f16_deq = vec![0.0f32; total_slots * 576];
    for i in 0..cache_f16.len() {
        let h = f32_to_f16(kv_f32_slots[i]);
        cache_f16[i] = h;
        kv_f16_deq[i] = f16_to_f32(h);
    }

    let mut cache_q8 = vec![0u8; total_slots * 656];
    let mut kv_q8_deq = vec![0.0f32; total_slots * 576];
    for s in 0..total_slots {
        let src = &kv_f32_slots[s * 576..(s + 1) * 576];
        let dst = &mut cache_q8[s * 656..(s + 1) * 656];
        let deq = &mut kv_q8_deq[s * 576..(s + 1) * 576];
        for g in 0..8 {
            let mut amax = 0.0f32;
            for j in 0..64 {
                amax = amax.max(src[g * 64 + j].abs());
            }
            let sc = if amax > 1e-12 { amax / 127.0 } else { 1.0 };
            let isc = if amax > 1e-12 { 127.0 / amax } else { 0.0 };
            let sc_h = f32_to_f16(sc);
            let sc_f = f16_to_f32(sc_h);
            dst[512 + g * 2..512 + g * 2 + 2].copy_from_slice(&sc_h.to_le_bytes());
            for j in 0..64 {
                let q = (src[g * 64 + j] * isc).round().clamp(-127.0, 127.0) as i8;
                dst[g * 64 + j] = q as u8;
                deq[g * 64 + j] = (q as f32) * sc_f;
            }
        }
        for j in 0..64 {
            let h = f32_to_f16(src[512 + j]);
            dst[528 + j * 2..528 + j * 2 + 2].copy_from_slice(&h.to_le_bytes());
            deq[512 + j] = f16_to_f32(h);
        }
    }

    let ref_attn = |kv_deq: &[f32]| -> Vec<f32> {
        let mut out = vec![0.0f32; m * nh * 512];
        for mi in 0..m {
            let pos = (seq_lens[mi] - 1) as usize;
            let lo = (pos + 1).saturating_sub(window);
            let base_slot = (swa_rings[mi] as usize) * ring_cap;
            for h in 0..nh {
                let q = &qa[(mi * nh + h) * 576..(mi * nh + h + 1) * 576];
                let mut scores = Vec::with_capacity(pos + 1 - lo);
                let mut mx = sinks[h] as f64;
                for kp in lo..=pos {
                    let slot = base_slot + (kp % ring_cap);
                    let k = &kv_deq[slot * 576..(slot + 1) * 576];
                    let mut dot = 0.0f64;
                    for c in 0..576 {
                        dot += (q[c] as f64) * (k[c] as f64);
                    }
                    let sc = dot * 0.0625;
                    if sc > mx {
                        mx = sc;
                    }
                    scores.push((slot, sc));
                }
                let mut denom = ((sinks[h] as f64) - mx).exp();
                let mut acc = [0.0f64; 512];
                for &(slot, sc) in &scores {
                    let p = (sc - mx).exp();
                    denom += p;
                    let v = &kv_deq[slot * 576..slot * 576 + 512];
                    for c in 0..512 {
                        acc[c] += p * (v[c] as f64);
                    }
                }
                let dst = &mut out[(mi * nh + h) * 512..(mi * nh + h + 1) * 512];
                for c in 0..512 {
                    dst[c] = (acc[c] / denom) as f32;
                }
            }
        }
        out
    };

    let d_qa = cu_ctx.alloc_bytes(qa.len() * 4)?;
    let d_sinks = cu_ctx.alloc_bytes(sinks.len() * 4)?;
    let d_rings = cu_ctx.alloc_bytes(swa_rings.len() * 4)?;
    let d_sl = cu_ctx.alloc_bytes(seq_lens.len() * 4)?;
    let d_ctx = cu_ctx.alloc_bytes(m * nh * 512 * 4)?;
    let d_part_acc = cu_ctx.alloc_bytes(m * nh * 2 * 512 * 4)?;
    let d_part_m = cu_ctx.alloc_bytes(m * nh * 2 * 4)?;
    let d_part_l = cu_ctx.alloc_bytes(m * nh * 2 * 4)?;
    d_qa.upload_async(&qa, stream)?;
    d_sinks.upload_async(&sinks, stream)?;
    d_rings.upload_async(&swa_rings, stream)?;
    d_sl.upload_async(&seq_lens, stream)?;

    for kv_q8 in [false, true] {
        let d_cache = if kv_q8 {
            let b = cu_ctx.alloc_bytes(cache_q8.len())?;
            b.upload_async(&cache_q8, stream)?;
            b
        } else {
            let b = cu_ctx.alloc_bytes(cache_f16.len() * 2)?;
            b.upload_async(&cache_f16, stream)?;
            b
        };
        let want = if kv_q8 {
            ref_attn(&kv_q8_deq)
        } else {
            ref_attn(&kv_f16_deq)
        };
        ptx.mla_swa_attn_tc_split(
            d_qa.as_device_ptr(),
            d_cache.as_device_ptr(),
            d_sinks.as_device_ptr(),
            d_ctx.as_device_ptr(),
            d_part_acc.as_device_ptr(),
            d_part_m.as_device_ptr(),
            d_part_l.as_device_ptr(),
            d_rings.as_device_ptr(),
            d_sl.as_device_ptr(),
            window,
            ring_cap,
            kv_q8,
            false,
            nh,
            m,
            1,
            stream,
        )?;
        let mut got = vec![0.0f32; m * nh * 512];
        d_ctx.download_async(&mut got, stream)?;
        stream.synchronize()?;
        check_rel_l2(
            if kv_q8 {
                "mla_swa_attn_ring768_q8_s1"
            } else {
                "mla_swa_attn_ring768_f16_s1"
            },
            &got,
            &want,
            5.0e-3,
        )?;

        ptx.mla_swa_attn_tc_split(
            d_qa.as_device_ptr(),
            d_cache.as_device_ptr(),
            d_sinks.as_device_ptr(),
            d_ctx.as_device_ptr(),
            d_part_acc.as_device_ptr(),
            d_part_m.as_device_ptr(),
            d_part_l.as_device_ptr(),
            d_rings.as_device_ptr(),
            d_sl.as_device_ptr(),
            window,
            ring_cap,
            kv_q8,
            false,
            nh,
            m,
            2,
            stream,
        )?;
        let mut p_acc = vec![0.0f32; m * nh * 2 * 512];
        let mut p_m = vec![0.0f32; m * nh * 2];
        let mut p_l = vec![0.0f32; m * nh * 2];
        d_part_acc.download_async(&mut p_acc, stream)?;
        d_part_m.download_async(&mut p_m, stream)?;
        d_part_l.download_async(&mut p_l, stream)?;
        stream.synchronize()?;
        let mut got_s2 = vec![0.0f32; m * nh * 512];
        for mi in 0..m {
            for h in 0..nh {
                let s0 = (mi * nh + h) * 2;
                let s1 = s0 + 1;
                let gm = (p_m[s0] as f64).max(p_m[s1] as f64);
                let w0 = if p_l[s0] > 0.0 {
                    (p_l[s0] as f64) * ((p_m[s0] as f64) - gm).exp()
                } else {
                    0.0
                };
                let w1 = if p_l[s1] > 0.0 {
                    (p_l[s1] as f64) * ((p_m[s1] as f64) - gm).exp()
                } else {
                    0.0
                };
                let inv = if w0 + w1 > 0.0 { 1.0 / (w0 + w1) } else { 0.0 };
                let dst = &mut got_s2[(mi * nh + h) * 512..(mi * nh + h + 1) * 512];
                for c in 0..512 {
                    dst[c] = (((p_acc[s0 * 512 + c] as f64) * w0
                        + (p_acc[s1 * 512 + c] as f64) * w1)
                        * inv) as f32;
                }
            }
        }
        check_rel_l2(
            if kv_q8 {
                "mla_swa_attn_ring768_q8_s2"
            } else {
                "mla_swa_attn_ring768_f16_s2"
            },
            &got_s2,
            &want,
            5.0e-3,
        )?;
    }
    Ok(())
}

pub fn run_hy4_gguf_kernel_self_tests() -> Result<(), String> {
    validate_smem_caps()?;
    let ctx = CudaContext::new(0)?;
    let stream = ctx.new_stream()?;
    let ptx = Hy4GgufPtx::load(&ctx)?;

    test_embed_and_replicate(&ctx, &ptx, &stream)?;
    eprintln!("[hy4-gguf-self-test] embed (Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K) + replicate_hc PASS");
    test_gemv_and_dequant(&ctx, &ptx, &stream)?;
    eprintln!("[hy4-gguf-self-test] gemv + dequant_f16/r4 (Q8_0/SoA/Q8_0_f32/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q4_0/IQ4_XS/BF16/F32) PASS");
    test_mla_split_kb_vb(&ctx, &ptx, &stream)?;
    eprintln!("[hy4-gguf-self-test] mla_prep_q + mla_vup_gate (Q8_0/Q4_K, in-place Q alias) PASS");
    test_mla_swa_attn_ring_cap(&ctx, &ptx, &stream)?;
    eprintln!("[hy4-gguf-self-test] mla_swa_attn_tc_split (window=512, ring_cap=768, F16/Q8, split=1/2) PASS");
    test_engram_tok_major(&ctx, &ptx, &stream)?;
    eprintln!("[hy4-gguf-self-test] engram_rows + token-major engram_apply PASS");
    test_router_and_moe_soa16(&ctx, &ptx, &stream)?;
    eprintln!("[hy4-gguf-self-test] router (2^-14 floor + steer=0 no-op) + SoA16 grouped MoE (Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_XS + mixed) PASS");
    test_dfly21_and_logits(&ctx, &ptx, &stream)?;
    eprintln!("[hy4-gguf-self-test] dfly21 (fuse012 + lc + conf + out_proj) + topk64_z + hist1024 + argmax_4B + graph replay PASS");
    Ok(())
}
