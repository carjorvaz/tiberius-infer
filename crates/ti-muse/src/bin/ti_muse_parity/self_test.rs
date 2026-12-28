use std::path::{Path, PathBuf};

use ti_cuda::cublas::CublasHandle;
use ti_cuda::{CudaContext, CudaStream};
use ti_format::gguf::{GgmlType, GGUF_MAGIC};
use ti_muse::config::{
    muse_swa_ring_slots, MuseKvQuant, MuseRuntimeConfig, MuseTokenEmbdPolicy, MUSE_DEFAULT_SWA,
};
use ti_muse::forward_cpu::dflash2_conv_cpu;
use ti_muse::ptx::{
    MuseDflash2StepParams, MusePtx, MUSE_BLOCK_Q8_1_BYTES, MUSE_DFLASH2_CB_Q4_0,
    MUSE_LOGITS_TOPK_MAX,
};
use ti_muse::quants::{
    apply_rope_neox_inplace, apply_rope_norm_inplace, dequantize_row_any, f16_to_f32, f32_to_f16,
    gemv_any_f32, quantize_row_q4_0, quantize_row_q4_k, quantize_row_q8_0, rmsnorm,
    rmsnorm_no_weight, sigmoid_f32, silu_f32, softmax_inplace,
};
use ti_muse::runtime::gpu_weights::{MuseGemmCtx, MuseGpuMatrix, PinnedUploadStager};
use ti_muse::runtime::{MuseRuntime, PREFILL_CHUNK_MAX};

struct Lcg {
    state: u64,
}

impl Lcg {
    fn new(seed: u64) -> Self {
        Self { state: seed | 1 }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.state
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
}

fn rel_l2(got: &[f32], expected: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&a, &b) in got.iter().zip(expected.iter()) {
        let d = (a as f64) - (b as f64);
        num += d * d;
        den += (b as f64) * (b as f64);
    }
    (num / (den + 1e-12)).sqrt()
}

fn max_abs(got: &[f32], expected: &[f32]) -> f32 {
    let mut m = 0.0f32;
    for (&a, &b) in got.iter().zip(expected.iter()) {
        let d = (a - b).abs();
        if d > m {
            m = d;
        }
    }
    m
}

fn check_finite(label: &str, v: &[f32]) -> Result<(), String> {
    for (i, &x) in v.iter().enumerate() {
        if !x.is_finite() {
            return Err(format!("{label}: non-finite value {x} at {i}"));
        }
    }
    Ok(())
}

fn test_norms_rope_act(ctx: &CudaContext, ptx: &MusePtx, stream: &CudaStream) -> Result<(), String> {
    let mut rng = Lcg::new(101);
    let m = 4usize;
    let dim = 256usize;
    let eps = 1e-5f32;
    let post_eps = 1e-8f32;

    let x: Vec<f32> = (0..m * dim).map(|_| rng.next_f32(1.5)).collect();
    let w: Vec<f32> = (0..dim).map(|_| 0.5 + rng.next_f32(0.4)).collect();
    let h0: Vec<f32> = (0..m * dim).map(|_| rng.next_f32(1.0)).collect();

    let d_x = ctx.alloc_bytes(x.len() * 4)?;
    let d_w = ctx.alloc_bytes(w.len() * 4)?;
    let d_y = ctx.alloc_bytes(x.len() * 4)?;
    let d_h = ctx.alloc_bytes(h0.len() * 4)?;
    let d_norm_out = ctx.alloc_bytes(x.len() * 4)?;
    d_x.upload_async(&x, stream)?;
    d_w.upload_async(&w, stream)?;
    d_h.upload_async(&h0, stream)?;

    ptx.rmsnorm_f32(d_x.as_device_ptr(), 0, d_y.as_device_ptr(), m, dim, eps, stream)?;
    let mut y_got = vec![0.0f32; m * dim];
    d_y.download_async(&mut y_got, stream)?;
    stream.synchronize()?;
    let mut y_ref = vec![0.0f32; m * dim];
    for r in 0..m {
        rmsnorm_no_weight(&x[r * dim..(r + 1) * dim], eps, &mut y_ref[r * dim..(r + 1) * dim])?;
    }
    let err = rel_l2(&y_got, &y_ref);
    if err > 1e-5 {
        return Err(format!("rmsnorm_f32 weightless rel_l2={err:.3e} > 1e-5"));
    }

    ptx.rmsnorm_res_add_f32(
        d_x.as_device_ptr(),
        d_w.as_device_ptr(),
        d_h.as_device_ptr(),
        d_norm_out.as_device_ptr(),
        m,
        dim,
        post_eps,
        stream,
    )?;
    let mut h_got = vec![0.0f32; m * dim];
    let mut n_got = vec![0.0f32; m * dim];
    d_h.download_async(&mut h_got, stream)?;
    d_norm_out.download_async(&mut n_got, stream)?;
    stream.synchronize()?;
    let mut h_ref = h0.clone();
    let mut n_ref = vec![0.0f32; m * dim];
    for r in 0..m {
        rmsnorm(
            &x[r * dim..(r + 1) * dim],
            &w,
            post_eps,
            &mut n_ref[r * dim..(r + 1) * dim],
        )?;
        for c in 0..dim {
            h_ref[r * dim + c] += n_ref[r * dim + c];
        }
    }
    if rel_l2(&n_got, &n_ref) > 1e-5 || rel_l2(&h_got, &h_ref) > 1e-5 {
        return Err(format!(
            "rmsnorm_res_add_f32(1e-8) mismatch: norm={:.3e}, h={:.3e}",
            rel_l2(&n_got, &n_ref),
            rel_l2(&h_got, &h_ref)
        ));
    }

    let nh = 4usize;
    let nkv = 2usize;
    let hd = 64usize;
    let q_init: Vec<f32> = (0..m * nh * hd).map(|_| rng.next_f32(1.0)).collect();
    let k_init: Vec<f32> = (0..m * nkv * hd).map(|_| rng.next_f32(1.0)).collect();
    let qn: Vec<f32> = (0..hd).map(|_| 1.0 + rng.next_f32(0.2)).collect();
    let kn: Vec<f32> = (0..hd).map(|_| 1.0 + rng.next_f32(0.2)).collect();
    let pos_vec = [0i32, 3, 17, 1024];

    let d_q = ctx.alloc_bytes(q_init.len() * 4)?;
    let d_k = ctx.alloc_bytes(k_init.len() * 4)?;
    let d_qn = ctx.alloc_bytes(hd * 4)?;
    let d_kn = ctx.alloc_bytes(hd * 4)?;
    let d_pos = ctx.alloc_bytes(m * 4)?;
    d_qn.upload_async(&qn, stream)?;
    d_kn.upload_async(&kn, stream)?;
    d_pos.upload_async(&pos_vec, stream)?;

    for apply_rope in [true, false] {
        d_q.upload_async(&q_init, stream)?;
        d_k.upload_async(&k_init, stream)?;
        ptx.qk_norm_rope_norm_f32(
            d_q.as_device_ptr(),
            d_k.as_device_ptr(),
            d_qn.as_device_ptr(),
            d_kn.as_device_ptr(),
            d_pos.as_device_ptr(),
            0,
            m,
            nh,
            nkv,
            hd,
            apply_rope,
            eps,
            500_000.0,
            stream,
        )?;
        let mut q_got = vec![0.0f32; q_init.len()];
        let mut k_got = vec![0.0f32; k_init.len()];
        d_q.download_async(&mut q_got, stream)?;
        d_k.download_async(&mut k_got, stream)?;
        stream.synchronize()?;

        let mut q_ref = q_init.clone();
        let mut k_ref = k_init.clone();
        for t in 0..m {
            for h in 0..nh {
                let sl = &mut q_ref[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                let mut tmp = vec![0.0f32; hd];
                rmsnorm(sl, &qn, eps, &mut tmp)?;
                sl.copy_from_slice(&tmp);
                if apply_rope {
                    apply_rope_norm_inplace(sl, pos_vec[t] as usize, 500_000.0)?;
                }
            }
            for h in 0..nkv {
                let sl = &mut k_ref[(t * nkv + h) * hd..(t * nkv + h + 1) * hd];
                let mut tmp = vec![0.0f32; hd];
                rmsnorm(sl, &kn, eps, &mut tmp)?;
                sl.copy_from_slice(&tmp);
                if apply_rope {
                    apply_rope_norm_inplace(sl, pos_vec[t] as usize, 500_000.0)?;
                }
            }
        }
        if rel_l2(&q_got, &q_ref) > 1e-4 || rel_l2(&k_got, &k_ref) > 1e-4 {
            return Err(format!(
                "qk_norm_rope_norm_f32(rope={apply_rope}) mismatch: q={:.3e}, k={:.3e}",
                rel_l2(&q_got, &q_ref),
                rel_l2(&k_got, &k_ref)
            ));
        }
    }

    d_q.upload_async(&q_init, stream)?;
    d_k.upload_async(&k_init, stream)?;
    ptx.qk_norm_rope_neox_f32(
        d_q.as_device_ptr(),
        d_k.as_device_ptr(),
        d_qn.as_device_ptr(),
        d_kn.as_device_ptr(),
        d_pos.as_device_ptr(),
        0,
        m,
        nh,
        nkv,
        hd,
        eps,
        500_000.0,
        stream,
    )?;
    let mut q_got = vec![0.0f32; q_init.len()];
    d_q.download_async(&mut q_got, stream)?;
    stream.synchronize()?;
    let mut q_ref = q_init.clone();
    for t in 0..m {
        for h in 0..nh {
            let sl = &mut q_ref[(t * nh + h) * hd..(t * nh + h + 1) * hd];
            let mut tmp = vec![0.0f32; hd];
            rmsnorm(sl, &qn, eps, &mut tmp)?;
            sl.copy_from_slice(&tmp);
            apply_rope_neox_inplace(sl, pos_vec[t] as usize, 500_000.0)?;
        }
    }
    if rel_l2(&q_got, &q_ref) > 1e-4 {
        return Err(format!(
            "qk_norm_rope_neox_f32 mismatch: q={:.3e}",
            rel_l2(&q_got, &q_ref)
        ));
    }

    let sdpa: Vec<f32> = (0..m * dim).map(|_| rng.next_f32(1.0)).collect();
    let gate: Vec<f32> = (0..m * dim).map(|_| rng.next_f32(2.0)).collect();
    let d_sdpa = ctx.alloc_bytes(sdpa.len() * 4)?;
    let d_gate = ctx.alloc_bytes(gate.len() * 4)?;
    let d_out_f32 = ctx.alloc_bytes(sdpa.len() * 4)?;
    let d_gsig = ctx.alloc_bytes(sdpa.len() * 4)?;
    let d_q8 = ctx.alloc_bytes(m * (dim / 32) * MUSE_BLOCK_Q8_1_BYTES)?;
    d_sdpa.upload_async(&sdpa, stream)?;
    d_gate.upload_async(&gate, stream)?;
    ptx.attn_gate_sigmoid_mul_q8_1(
        d_sdpa.as_device_ptr(),
        d_gate.as_device_ptr(),
        d_out_f32.as_device_ptr(),
        d_gsig.as_device_ptr(),
        d_q8.as_device_ptr(),
        m,
        dim,
        stream,
    )?;
    let mut g_got = vec![0.0f32; m * dim];
    let mut s_got = vec![0.0f32; m * dim];
    d_out_f32.download_async(&mut g_got, stream)?;
    d_gsig.download_async(&mut s_got, stream)?;
    stream.synchronize()?;
    let s_ref: Vec<f32> = gate.iter().map(|&v| sigmoid_f32(v)).collect();
    let g_ref: Vec<f32> = sdpa.iter().zip(s_ref.iter()).map(|(&a, &b)| a * b).collect();
    if rel_l2(&g_got, &g_ref) > 1e-5 || rel_l2(&s_got, &s_ref) > 1e-5 {
        return Err("attn_gate_sigmoid_mul_q8_1 mismatch".to_string());
    }

    ptx.swiglu_q8_1(
        d_gate.as_device_ptr(),
        d_sdpa.as_device_ptr(),
        d_out_f32.as_device_ptr(),
        d_q8.as_device_ptr(),
        m,
        dim,
        stream,
    )?;
    let mut sw_got = vec![0.0f32; m * dim];
    d_out_f32.download_async(&mut sw_got, stream)?;
    stream.synchronize()?;
    let sw_ref: Vec<f32> = gate
        .iter()
        .zip(sdpa.iter())
        .map(|(&g, &u)| silu_f32(g) * u)
        .collect();
    if rel_l2(&sw_got, &sw_ref) > 1e-5 {
        return Err(format!(
            "swiglu_q8_1 rel_l2={:.3e} > 1e-5",
            rel_l2(&sw_got, &sw_ref)
        ));
    }

    Ok(())
}

fn test_gemv_and_int8_tc(ctx: &CudaContext, ptx: &MusePtx, stream: &CudaStream) -> Result<(), String> {
    let mut rng = Lcg::new(202);
    let k = 512usize;
    let n = 128usize;

    let mut w_q4k = vec![0u8; n * (k / 256) * 144];
    let mut w_up_q4k = vec![0u8; n * (k / 256) * 144];
    let mut w_q4_0 = vec![0u8; n * (k / 32) * 18];
    let mut w_q8_0 = vec![0u8; n * (k / 32) * 34];
    let mut row_f = vec![0.0f32; k];
    for r in 0..n {
        for v in &mut row_f {
            *v = rng.next_f32(0.5);
        }
        quantize_row_q4_k(&row_f, &mut w_q4k[r * (k / 256) * 144..(r + 1) * (k / 256) * 144])?;
        quantize_row_q4_0(&row_f, &mut w_q4_0[r * (k / 32) * 18..(r + 1) * (k / 32) * 18])?;
        quantize_row_q8_0(&row_f, &mut w_q8_0[r * (k / 32) * 34..(r + 1) * (k / 32) * 34])?;
        for v in &mut row_f {
            *v = rng.next_f32(0.5);
        }
        quantize_row_q4_k(
            &row_f,
            &mut w_up_q4k[r * (k / 256) * 144..(r + 1) * (k / 256) * 144],
        )?;
    }

    let d_wq4k = ctx.alloc_bytes(w_q4k.len())?;
    let d_wup_q4k = ctx.alloc_bytes(w_up_q4k.len())?;
    let d_wq40 = ctx.alloc_bytes(w_q4_0.len())?;
    let d_wq40_soa = ctx.alloc_bytes(w_q4_0.len())?;
    let d_wq80 = ctx.alloc_bytes(w_q8_0.len())?;
    d_wq4k.upload_async(&w_q4k, stream)?;
    d_wup_q4k.upload_async(&w_up_q4k, stream)?;
    d_wq40.upload_async(&w_q4_0, stream)?;
    d_wq80.upload_async(&w_q8_0, stream)?;
    ptx.repack_q4_0_to_soa(
        d_wq40.as_device_ptr(),
        d_wq40_soa.as_device_ptr(),
        (n * (k / 32)) as u64,
        stream,
    )?;

    for &m in &[1usize, 4, 12, 48] {
        let x: Vec<f32> = (0..m * k).map(|_| rng.next_f32(1.0)).collect();
        let d_x = ctx.alloc_bytes(x.len() * 4)?;
        let d_xq8 = ctx.alloc_bytes(m * (k / 32) * MUSE_BLOCK_Q8_1_BYTES)?;
        let d_y = ctx.alloc_bytes(m * n * 4)?;
        d_x.upload_async(&x, stream)?;
        ptx.quantize_q8_1(d_x.as_device_ptr(), d_xq8.as_device_ptr(), m, k, stream)?;

        let mut ref_q4k = vec![0.0f32; m * n];
        let mut ref_q40 = vec![0.0f32; m * n];
        let mut ref_q80 = vec![0.0f32; m * n];
        for r in 0..m {
            gemv_any_f32(
                GgmlType::Q4_K,
                &w_q4k,
                n,
                k,
                &x[r * k..(r + 1) * k],
                &mut ref_q4k[r * n..(r + 1) * n],
            )?;
            gemv_any_f32(
                GgmlType::Q4_0,
                &w_q4_0,
                n,
                k,
                &x[r * k..(r + 1) * k],
                &mut ref_q40[r * n..(r + 1) * n],
            )?;
            gemv_any_f32(
                GgmlType::Q8_0,
                &w_q8_0,
                n,
                k,
                &x[r * k..(r + 1) * k],
                &mut ref_q80[r * n..(r + 1) * n],
            )?;
        }

        let mut got = vec![0.0f32; m * n];
        if m <= 4 {
            ptx.gemv_q4_k_q8_1(
                d_wq4k.as_device_ptr(),
                d_xq8.as_device_ptr(),
                d_y.as_device_ptr(),
                m,
                n,
                k,
                stream,
            )?;
            d_y.download_async(&mut got, stream)?;
            stream.synchronize()?;
            if rel_l2(&got, &ref_q4k) > 2e-2 {
                return Err(format!(
                    "gemv_q4_k_q8_1(m={m}) rel_l2={:.4} > 2e-2",
                    rel_l2(&got, &ref_q4k)
                ));
            }

            ptx.gemv_q4_0_q8_1(
                d_wq40.as_device_ptr(),
                d_xq8.as_device_ptr(),
                d_y.as_device_ptr(),
                m,
                n,
                k,
                stream,
            )?;
            d_y.download_async(&mut got, stream)?;
            stream.synchronize()?;
            if rel_l2(&got, &ref_q40) > 2e-2 {
                return Err(format!(
                    "gemv_q4_0_q8_1(m={m}) rel_l2={:.4} > 2e-2",
                    rel_l2(&got, &ref_q40)
                ));
            }

            ptx.gemv_q4_0_soa_q8_1(
                d_wq40_soa.as_device_ptr(),
                d_xq8.as_device_ptr(),
                d_y.as_device_ptr(),
                m,
                n,
                k,
                stream,
            )?;
            d_y.download_async(&mut got, stream)?;
            stream.synchronize()?;
            if rel_l2(&got, &ref_q40) > 2e-2 {
                return Err(format!(
                    "gemv_q4_0_soa_q8_1(m={m}) rel_l2={:.4} > 2e-2",
                    rel_l2(&got, &ref_q40)
                ));
            }

            ptx.gemv_q8_0_q8_1(
                d_wq80.as_device_ptr(),
                d_xq8.as_device_ptr(),
                d_y.as_device_ptr(),
                m,
                n,
                k,
                stream,
            )?;
            d_y.download_async(&mut got, stream)?;
            stream.synchronize()?;
            if rel_l2(&got, &ref_q80) > 2e-2 {
                return Err(format!(
                    "gemv_q8_0_q8_1(m={m}) rel_l2={:.4} > 2e-2",
                    rel_l2(&got, &ref_q80)
                ));
            }
        } else {
            ptx.gemm_q4_k_q8_1_i8tc(
                d_wq4k.as_device_ptr(),
                d_xq8.as_device_ptr(),
                d_y.as_device_ptr(),
                m,
                n,
                k,
                stream,
            )?;
            d_y.download_async(&mut got, stream)?;
            stream.synchronize()?;
            if rel_l2(&got, &ref_q4k) > 2e-2 {
                return Err(format!(
                    "gemm_q4_k_q8_1_i8tc(m={m}) rel_l2={:.4} > 2e-2",
                    rel_l2(&got, &ref_q4k)
                ));
            }

            ptx.gemm_q4_0_q8_1_i8tc(
                d_wq40.as_device_ptr(),
                d_xq8.as_device_ptr(),
                d_y.as_device_ptr(),
                m,
                n,
                k,
                stream,
            )?;
            d_y.download_async(&mut got, stream)?;
            stream.synchronize()?;
            if rel_l2(&got, &ref_q40) > 2e-2 {
                return Err(format!(
                    "gemm_q4_0_q8_1_i8tc(m={m}) rel_l2={:.4} > 2e-2",
                    rel_l2(&got, &ref_q40)
                ));
            }

            ptx.gemm_q4_0_soa_q8_1_i8tc(
                d_wq40_soa.as_device_ptr(),
                d_xq8.as_device_ptr(),
                d_y.as_device_ptr(),
                m,
                n,
                k,
                stream,
            )?;
            d_y.download_async(&mut got, stream)?;
            stream.synchronize()?;
            if rel_l2(&got, &ref_q40) > 2e-2 {
                return Err(format!(
                    "gemm_q4_0_soa_q8_1_i8tc(m={m}) rel_l2={:.4} > 2e-2",
                    rel_l2(&got, &ref_q40)
                ));
            }

            let d_mid_q8 = ctx.alloc_bytes(m * (n / 32) * MUSE_BLOCK_Q8_1_BYTES)?;
            ptx.gemm_q4_k_swiglu_q8_1_i8tc(
                d_wq4k.as_device_ptr(),
                d_wup_q4k.as_device_ptr(),
                d_xq8.as_device_ptr(),
                d_y.as_device_ptr(),
                d_mid_q8.as_device_ptr(),
                m,
                n,
                k,
                stream,
            )?;
            d_y.download_async(&mut got, stream)?;
            stream.synchronize()?;
            let mut ref_up = vec![0.0f32; m * n];
            for r in 0..m {
                gemv_any_f32(
                    GgmlType::Q4_K,
                    &w_up_q4k,
                    n,
                    k,
                    &x[r * k..(r + 1) * k],
                    &mut ref_up[r * n..(r + 1) * n],
                )?;
            }
            let ref_sw: Vec<f32> = ref_q4k
                .iter()
                .zip(ref_up.iter())
                .map(|(&g, &u)| silu_f32(g) * u)
                .collect();
            if rel_l2(&got, &ref_sw) > 3e-2 {
                return Err(format!(
                    "gemm_q4_k_swiglu_q8_1_i8tc(m={m}) rel_l2={:.4} > 3e-2",
                    rel_l2(&got, &ref_sw)
                ));
            }
        }
    }

    let muse_m = 34usize;
    let muse_n = 128usize;
    let muse_k = 6656usize;
    let mut mw_gate = vec![0u8; muse_n * (muse_k / 256) * 144];
    let mut mw_up = vec![0u8; muse_n * (muse_k / 256) * 144];
    let mut mrow = vec![0.0f32; muse_k];
    for r in 0..muse_n {
        for v in &mut mrow {
            *v = rng.next_f32(0.4);
        }
        quantize_row_q4_k(
            &mrow,
            &mut mw_gate[r * (muse_k / 256) * 144..(r + 1) * (muse_k / 256) * 144],
        )?;
        for v in &mut mrow {
            *v = rng.next_f32(0.4);
        }
        quantize_row_q4_k(
            &mrow,
            &mut mw_up[r * (muse_k / 256) * 144..(r + 1) * (muse_k / 256) * 144],
        )?;
    }
    let mx: Vec<f32> = (0..muse_m * muse_k).map(|_| rng.next_f32(1.0)).collect();
    let d_mw_gate = ctx.alloc_bytes(mw_gate.len())?;
    let d_mw_up = ctx.alloc_bytes(mw_up.len())?;
    let d_mx = ctx.alloc_bytes(mx.len() * 4)?;
    let mx_q8_row_bytes = (muse_k / 32) * MUSE_BLOCK_Q8_1_BYTES;
    let d_mx_q8 = ctx.alloc_bytes(muse_m * mx_q8_row_bytes)?;
    let d_my_ref_g = ctx.alloc_bytes(muse_m * muse_n * 4)?;
    let d_my_ref_u = ctx.alloc_bytes(muse_m * muse_n * 4)?;
    let d_my_tc = ctx.alloc_bytes(muse_m * muse_n * 4)?;
    let d_my_sw_q8 = ctx.alloc_bytes(muse_m * (muse_n / 32) * MUSE_BLOCK_Q8_1_BYTES)?;
    d_mw_gate.upload_async(&mw_gate, stream)?;
    d_mw_up.upload_async(&mw_up, stream)?;
    d_mx.upload_async(&mx, stream)?;
    ptx.quantize_q8_1(d_mx.as_device_ptr(), d_mx_q8.as_device_ptr(), muse_m, muse_k, stream)?;
    for r in 0..muse_m {
        let x_ptr = d_mx_q8.as_device_ptr() + (r * mx_q8_row_bytes) as u64;
        let y_off = (r * muse_n * 4) as u64;
        ptx.gemv_q4_k_q8_1(
            d_mw_gate.as_device_ptr(),
            x_ptr,
            d_my_ref_g.as_device_ptr() + y_off,
            1,
            muse_n,
            muse_k,
            stream,
        )?;
        ptx.gemv_q4_k_q8_1(
            d_mw_up.as_device_ptr(),
            x_ptr,
            d_my_ref_u.as_device_ptr() + y_off,
            1,
            muse_n,
            muse_k,
            stream,
        )?;
    }
    ptx.gemm_q4_k_q8_1_i8tc(
        d_mw_gate.as_device_ptr(),
        d_mx_q8.as_device_ptr(),
        d_my_tc.as_device_ptr(),
        muse_m,
        muse_n,
        muse_k,
        stream,
    )?;
    let mut my_ref_g = vec![0.0f32; muse_m * muse_n];
    let mut my_ref_u = vec![0.0f32; muse_m * muse_n];
    let mut my_tc = vec![0.0f32; muse_m * muse_n];
    d_my_ref_g.download_async(&mut my_ref_g, stream)?;
    d_my_ref_u.download_async(&mut my_ref_u, stream)?;
    d_my_tc.download_async(&mut my_tc, stream)?;
    stream.synchronize()?;
    let i8tc_err = rel_l2(&my_tc, &my_ref_g);
    if i8tc_err > 1e-4 {
        return Err(format!(
            "gemm_q4_k_q8_1_i8tc vs gemv_q4_k_q8_1(m={muse_m}, K={muse_k}) rel_l2={i8tc_err:.3e} > 1e-4"
        ));
    }

    ptx.gemm_q4_k_swiglu_q8_1_i8tc(
        d_mw_gate.as_device_ptr(),
        d_mw_up.as_device_ptr(),
        d_mx_q8.as_device_ptr(),
        d_my_tc.as_device_ptr(),
        d_my_sw_q8.as_device_ptr(),
        muse_m,
        muse_n,
        muse_k,
        stream,
    )?;
    d_my_tc.download_async(&mut my_tc, stream)?;
    stream.synchronize()?;
    let my_ref_sw: Vec<f32> = my_ref_g
        .iter()
        .zip(my_ref_u.iter())
        .map(|(&g, &u)| silu_f32(g) * u)
        .collect();
    let sw_err = rel_l2(&my_tc, &my_ref_sw);
    if sw_err > 1e-4 {
        return Err(format!(
            "gemm_q4_k_swiglu_q8_1_i8tc vs gemv_q4_k_q8_1(m={muse_m}, K={muse_k}) rel_l2={sw_err:.3e} > 1e-4"
        ));
    }

    for &mt in &[2usize, 4, 8, 12, 16] {
        ptx.gemv_q4_k_q8_1(
            d_mw_gate.as_device_ptr(),
            d_mx_q8.as_device_ptr(),
            d_my_tc.as_device_ptr(),
            mt,
            muse_n,
            muse_k,
            stream,
        )?;
        let mut mt_got = vec![0.0f32; mt * muse_n];
        d_my_tc.download_async(&mut mt_got, stream)?;
        stream.synchronize()?;
        let mt_err = rel_l2(&mt_got, &my_ref_g[..mt * muse_n]);
        if mt_err > 1e-4 {
            return Err(format!(
                "gemv_q4_k_q8_1(m={mt}, K={muse_k}) vs m=1 rel_l2={mt_err:.3e} > 1e-4"
            ));
        }
    }

    for &rm in &[5usize, 8, 12, 16] {
        ptx.gemm_q4_k_q8_1_reg_m16(
            d_mw_gate.as_device_ptr(),
            d_mx_q8.as_device_ptr(),
            d_my_tc.as_device_ptr(),
            rm,
            muse_n,
            muse_k,
            stream,
        )?;
        let mut rm_got = vec![0.0f32; rm * muse_n];
        d_my_tc.download_async(&mut rm_got, stream)?;
        stream.synchronize()?;
        let rm_err = rel_l2(&rm_got, &my_ref_g[..rm * muse_n]);
        if rm_err > 1e-4 {
            return Err(format!(
                "gemm_q4_k_q8_1_reg_m16(m={rm}, K={muse_k}) vs m=1 rel_l2={rm_err:.3e} > 1e-4"
            ));
        }
    }

    for &sw_m in &[1usize, 3, 4, 6, 8, 12, 16] {
        ptx.gemv_q4_k_swiglu_q8_1_mt(
            d_mw_gate.as_device_ptr(),
            d_mw_up.as_device_ptr(),
            d_mx_q8.as_device_ptr(),
            d_my_tc.as_device_ptr(),
            d_my_sw_q8.as_device_ptr(),
            sw_m,
            muse_n,
            muse_k,
            stream,
        )?;
        let mut sw_got = vec![0.0f32; sw_m * muse_n];
        d_my_tc.download_async(&mut sw_got, stream)?;
        stream.synchronize()?;
        let sw_mt_err = rel_l2(&sw_got, &my_ref_sw[..sw_m * muse_n]);
        if sw_mt_err > 1e-4 {
            return Err(format!(
                "gemv_q4_k_swiglu_q8_1_mt(m={sw_m}, K={muse_k}) vs m=1 rel_l2={sw_mt_err:.3e} > 1e-4"
            ));
        }
    }

    let mt16_m = 16usize;
    let x16: Vec<f32> = (0..mt16_m * k).map(|_| rng.next_f32(1.0)).collect();
    let d_x16 = ctx.alloc_bytes(x16.len() * 4)?;
    let d_x16_q8 = ctx.alloc_bytes(mt16_m * (k / 32) * MUSE_BLOCK_Q8_1_BYTES)?;
    let d_y16 = ctx.alloc_bytes(mt16_m * n * 4)?;
    let d_y16_ref = ctx.alloc_bytes(mt16_m * n * 4)?;
    d_x16.upload_async(&x16, stream)?;
    ptx.quantize_q8_1(d_x16.as_device_ptr(), d_x16_q8.as_device_ptr(), mt16_m, k, stream)?;
    let q8_row_b = (k / 32) * MUSE_BLOCK_Q8_1_BYTES;
    let w_q5k = synth_quant_matrix(&mut rng, GgmlType::Q5_K, n, k)?;
    let w_q6k = synth_quant_matrix(&mut rng, GgmlType::Q6_K, n, k)?;
    let d_wq5k = ctx.alloc_bytes(w_q5k.len())?;
    let d_wq6k = ctx.alloc_bytes(w_q6k.len())?;
    d_wq5k.upload_async(&w_q5k, stream)?;
    d_wq6k.upload_async(&w_q6k, stream)?;
    let mt16_cases: [(&str, GgmlType, u64, bool); 5] = [
        ("q4_0", GgmlType::Q4_0, d_wq40.as_device_ptr(), false),
        ("q4_0_soa", GgmlType::Q4_0, d_wq40_soa.as_device_ptr(), true),
        ("q8_0", GgmlType::Q8_0, d_wq80.as_device_ptr(), false),
        ("q5_k", GgmlType::Q5_K, d_wq5k.as_device_ptr(), false),
        ("q6_k", GgmlType::Q6_K, d_wq6k.as_device_ptr(), false),
    ];
    for &(label, ty, w_ptr, is_soa) in &mt16_cases {
        for r in 0..mt16_m {
            let xp = d_x16_q8.as_device_ptr() + (r * q8_row_b) as u64;
            let yp = d_y16_ref.as_device_ptr() + (r * n * 4) as u64;
            match (ty, is_soa) {
                (GgmlType::Q4_0, false) => ptx.gemv_q4_0_q8_1(w_ptr, xp, yp, 1, n, k, stream)?,
                (GgmlType::Q4_0, true) => ptx.gemv_q4_0_soa_q8_1(w_ptr, xp, yp, 1, n, k, stream)?,
                (GgmlType::Q8_0, _) => ptx.gemv_q8_0_q8_1(w_ptr, xp, yp, 1, n, k, stream)?,
                (GgmlType::Q5_K, _) => ptx.gemv_q5_k_q8_1(w_ptr, xp, yp, 1, n, k, stream)?,
                (GgmlType::Q6_K, _) => ptx.gemv_q6_k_q8_1(w_ptr, xp, yp, 1, n, k, stream)?,
                _ => return Err(format!("unexpected mt16 case {label}")),
            }
        }
        let mut ref1 = vec![0.0f32; mt16_m * n];
        d_y16_ref.download_async(&mut ref1, stream)?;
        stream.synchronize()?;
        for &tm in &[8usize, 12, 16] {
            match (ty, is_soa) {
                (GgmlType::Q4_0, false) => {
                    ptx.gemv_q4_0_q8_1(w_ptr, d_x16_q8.as_device_ptr(), d_y16.as_device_ptr(), tm, n, k, stream)?;
                }
                (GgmlType::Q4_0, true) => {
                    ptx.gemv_q4_0_soa_q8_1(w_ptr, d_x16_q8.as_device_ptr(), d_y16.as_device_ptr(), tm, n, k, stream)?;
                }
                (GgmlType::Q8_0, _) => {
                    ptx.gemv_q8_0_q8_1(w_ptr, d_x16_q8.as_device_ptr(), d_y16.as_device_ptr(), tm, n, k, stream)?;
                }
                (GgmlType::Q5_K, _) => {
                    ptx.gemv_q5_k_q8_1(w_ptr, d_x16_q8.as_device_ptr(), d_y16.as_device_ptr(), tm, n, k, stream)?;
                }
                (GgmlType::Q6_K, _) => {
                    ptx.gemv_q6_k_q8_1(w_ptr, d_x16_q8.as_device_ptr(), d_y16.as_device_ptr(), tm, n, k, stream)?;
                }
                _ => return Err(format!("unexpected mt16 case {label}")),
            }
            let mut got_tm = vec![0.0f32; tm * n];
            d_y16.download_async(&mut got_tm, stream)?;
            stream.synchronize()?;
            let err = rel_l2(&got_tm, &ref1[..tm * n]);
            if err > 1e-4 {
                return Err(format!(
                    "gemv_{label}_q8_1(m={tm}) vs m=1 rel_l2={err:.3e} > 1e-4"
                ));
            }
        }
    }

    Ok(())
}

fn synth_quant_matrix(
    rng: &mut Lcg,
    ty: GgmlType,
    rows: usize,
    cols: usize,
) -> Result<Vec<u8>, String> {
    let row_b = ty.nbytes(cols).map_err(|e| e.to_string())?;
    let blk_elems = match ty {
        GgmlType::Q2_0 => 64usize,
        GgmlType::Q4_0 | GgmlType::Q8_0 => 32usize,
        _ => 256usize,
    };
    let blk_b = ty.nbytes(blk_elems).map_err(|e| e.to_string())?;
    let nb = cols / blk_elems;
    let mut raw = vec![0u8; rows * row_b];
    let scales_f16: [u16; 8] = [0x2800, 0x2a00, 0x2c00, 0x2e00, 0x3000, 0x3200, 0xa800, 0xac00];
    for r in 0..rows {
        for b in 0..nb {
            let off = r * row_b + b * blk_b;
            let blk = &mut raw[off..off + blk_b];
            for byte in blk.iter_mut() {
                *byte = (rng.next_u64() >> 56) as u8;
            }
            let d_bits = scales_f16[(rng.next_u64() as usize) & 7];
            let dm_bits = scales_f16[((rng.next_u64() >> 8) as usize) & 7];
            match ty {
                GgmlType::Q4_K | GgmlType::Q5_K => {
                    blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                    blk[2..4].copy_from_slice(&dm_bits.to_le_bytes());
                }
                GgmlType::Q6_K => {
                    blk[208..210].copy_from_slice(&d_bits.to_le_bytes());
                }
                GgmlType::Q2_K => {
                    blk[80..82].copy_from_slice(&d_bits.to_le_bytes());
                    blk[82..84].copy_from_slice(&dm_bits.to_le_bytes());
                }
                GgmlType::Q3_K => {
                    blk[108..110].copy_from_slice(&d_bits.to_le_bytes());
                }
                GgmlType::IQ1_M => {
                    for s_idx in 0..4usize {
                        let o = 48 + s_idx * 2;
                        let lo12 = u16::from_le_bytes([blk[o], blk[o + 1]]) & 0x0fff;
                        let nib = (d_bits >> (4 * s_idx)) & 0x000f;
                        let word = lo12 | (nib << 12);
                        blk[o..o + 2].copy_from_slice(&word.to_le_bytes());
                    }
                }
                GgmlType::IQ1_S
                | GgmlType::IQ2_XXS
                | GgmlType::IQ2_XS
                | GgmlType::IQ2_S
                | GgmlType::IQ3_XXS
                | GgmlType::IQ3_S
                | GgmlType::IQ4_XS
                | GgmlType::Q2_0 => {
                    blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                }
                other => return Err(format!("synth_quant_matrix unsupported {other:?}")),
            }
        }
    }
    Ok(raw)
}

fn test_gsq_rco_all_11_dtypes(
    ctx: &CudaContext,
    ptx: &MusePtx,
    stream: &CudaStream,
) -> Result<(), String> {
    let mut rng = Lcg::new(2626);
    let k = 512usize;
    let n = 64usize;
    let m_max = 32usize;
    let x: Vec<f32> = (0..m_max * k).map(|_| rng.next_f32(1.0)).collect();
    let d_x = ctx.alloc_bytes(x.len() * 4)?;
    let q8_row_b = (k / 32) * MUSE_BLOCK_Q8_1_BYTES;
    let d_xq8 = ctx.alloc_bytes(m_max * q8_row_b)?;
    let d_x_f16 = ctx.alloc_bytes(m_max * k * 2)?;
    let d_w_f16 = ctx.alloc_bytes(n * k * 2)?;
    let d_y = ctx.alloc_bytes(m_max * n * 4)?;
    let d_y_m1 = ctx.alloc_bytes(16 * n * 4)?;
    d_x.upload_async(&x, stream)?;
    ptx.quantize_q8_1(d_x.as_device_ptr(), d_xq8.as_device_ptr(), m_max, k, stream)?;

    let cublas = CublasHandle::new().ok();
    let gemm_ctx = MuseGemmCtx {
        cublas: cublas.as_ref(),
        d_x_f16: d_x_f16.as_device_ptr(),
        d_w_f16: d_w_f16.as_device_ptr(),
        w_f16_max_elems: n * k,
        x_f16_max_elems: m_max * k,
        use_int8_tc: true,
        prefer_f16_tc_prefill: true,
        allow_cublas: cublas.is_some(),
    };

    let dtypes: [GgmlType; 11] = [
        GgmlType::IQ3_S,
        GgmlType::IQ3_XXS,
        GgmlType::Q3_K,
        GgmlType::IQ4_XS,
        GgmlType::Q2_K,
        GgmlType::IQ2_S,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_XXS,
        GgmlType::IQ1_M,
        GgmlType::IQ1_S,
        GgmlType::Q2_0,
    ];

    for &ty in &dtypes {
        let raw = synth_quant_matrix(&mut rng, ty, n, k)?;
        let row_b = ty.nbytes(k).map_err(|e| e.to_string())?;
        let mut cpu_w = vec![0.0f32; n * k];
        for r in 0..n {
            dequantize_row_any(ty, &raw[r * row_b..(r + 1) * row_b], &mut cpu_w[r * k..(r + 1) * k])?;
        }
        check_finite(&format!("cpu dequant {ty:?}"), &cpu_w)?;

        let mut vram_used = 0usize;
        let mat = MuseGpuMatrix::upload_raw(
            ctx,
            stream,
            ty,
            n,
            k,
            &raw,
            &mut vram_used,
            64 * 1024 * 1024,
        )?;
        if mat.ty != ty {
            return Err(format!("MuseGpuMatrix fell back from {ty:?} to {:?}", mat.ty));
        }

        match ty {
            GgmlType::IQ3_S => ptx.iq3_s_to_f16(mat.as_device_ptr(), d_w_f16.as_device_ptr(), n, k, stream)?,
            GgmlType::IQ3_XXS => ptx.iq3_xxs_to_f16(mat.as_device_ptr(), d_w_f16.as_device_ptr(), n, k, stream)?,
            GgmlType::Q3_K => ptx.q3_k_to_f16(mat.as_device_ptr(), d_w_f16.as_device_ptr(), n, k, stream)?,
            GgmlType::IQ4_XS => ptx.iq4_xs_to_f16(mat.as_device_ptr(), d_w_f16.as_device_ptr(), n, k, stream)?,
            GgmlType::Q2_K => ptx.q2_k_to_f16(mat.as_device_ptr(), d_w_f16.as_device_ptr(), n, k, stream)?,
            GgmlType::IQ2_S => ptx.iq2_s_to_f16(mat.as_device_ptr(), d_w_f16.as_device_ptr(), n, k, stream)?,
            GgmlType::IQ2_XS => ptx.iq2_xs_to_f16(mat.as_device_ptr(), d_w_f16.as_device_ptr(), n, k, stream)?,
            GgmlType::IQ2_XXS => ptx.iq2_xxs_to_f16(mat.as_device_ptr(), d_w_f16.as_device_ptr(), n, k, stream)?,
            GgmlType::IQ1_M => ptx.iq1_m_to_f16(mat.as_device_ptr(), d_w_f16.as_device_ptr(), n, k, stream)?,
            GgmlType::IQ1_S => ptx.iq1_s_to_f16(mat.as_device_ptr(), d_w_f16.as_device_ptr(), n, k, stream)?,
            GgmlType::Q2_0 => ptx.q2_0_to_f16(mat.as_device_ptr(), d_w_f16.as_device_ptr(), n, k, stream)?,
            _ => return Err(format!("unexpected GSQ-RCO dtype {ty:?}")),
        }
        let mut gpu_w_u16 = vec![0u16; n * k];
        d_w_f16.download_async(&mut gpu_w_u16, stream)?;
        stream.synchronize()?;
        let gpu_w_f32: Vec<f32> = gpu_w_u16.iter().map(|&h| f16_to_f32(h)).collect();
        let dq_err = rel_l2(&gpu_w_f32, &cpu_w);
        if dq_err > 1e-3 {
            return Err(format!("{ty:?}_to_f16 vs CPU dequant rel_l2={dq_err:.3e} > 1e-3"));
        }

        let mut cpu_y = vec![0.0f32; m_max * n];
        for r in 0..m_max {
            gemv_any_f32(
                ty,
                &raw,
                n,
                k,
                &x[r * k..(r + 1) * k],
                &mut cpu_y[r * n..(r + 1) * n],
            )?;
        }

        for r in 0..16usize {
            let xp = d_xq8.as_device_ptr() + (r * q8_row_b) as u64;
            let yp = d_y_m1.as_device_ptr() + (r * n * 4) as u64;
            mat.matmul_from_q8_1(ptx, &gemm_ctx, 0, xp, yp, 1, stream)?;
        }
        let mut gpu_m1 = vec![0.0f32; 16 * n];
        d_y_m1.download_async(&mut gpu_m1, stream)?;
        stream.synchronize()?;
        let m1_cpu_err = rel_l2(&gpu_m1, &cpu_y[..16 * n]);
        if m1_cpu_err > 2.5e-2 {
            return Err(format!(
                "gemv_{ty:?}_q8_1(m=1) vs CPU rel_l2={m1_cpu_err:.4} > 2.5e-2"
            ));
        }

        for &tm in &[4usize, 8, 12, 16] {
            mat.matmul_from_q8_1(
                ptx,
                &gemm_ctx,
                d_x.as_device_ptr(),
                d_xq8.as_device_ptr(),
                d_y.as_device_ptr(),
                tm,
                stream,
            )?;
            let mut got = vec![0.0f32; tm * n];
            d_y.download_async(&mut got, stream)?;
            stream.synchronize()?;
            let err_m1 = rel_l2(&got, &gpu_m1[..tm * n]);
            if err_m1 > 1e-4 {
                return Err(format!(
                    "gemv_{ty:?}_q8_1(m={tm}) vs m=1 rel_l2={err_m1:.3e} > 1e-4"
                ));
            }
            let err_cpu = rel_l2(&got, &cpu_y[..tm * n]);
            if err_cpu > 2.5e-2 {
                return Err(format!(
                    "gemv_{ty:?}_q8_1(m={tm}) vs CPU rel_l2={err_cpu:.4} > 2.5e-2"
                ));
            }
        }

        if gemm_ctx.cublas.is_some() {
            mat.matmul_from_q8_1(
                ptx,
                &gemm_ctx,
                d_x.as_device_ptr(),
                d_xq8.as_device_ptr(),
                d_y.as_device_ptr(),
                m_max,
                stream,
            )?;
            let mut got_tc = vec![0.0f32; m_max * n];
            d_y.download_async(&mut got_tc, stream)?;
            stream.synchronize()?;
            let tc_err = rel_l2(&got_tc, &cpu_y);
            if tc_err > 1e-2 {
                return Err(format!(
                    "gemm_{ty:?}_f16_tc(m={m_max}) vs CPU rel_l2={tc_err:.4} > 1e-2"
                ));
            }
        }
    }

    let odd_n = 63usize;
    let odd_k = 768usize;
    let odd_m_max = 16usize;
    let odd_x: Vec<f32> = (0..odd_m_max * odd_k).map(|_| rng.next_f32(1.0)).collect();
    let d_odd_x = ctx.alloc_bytes(odd_x.len() * 4)?;
    let odd_q8_row_b = (odd_k / 32) * MUSE_BLOCK_Q8_1_BYTES;
    let d_odd_xq8 = ctx.alloc_bytes(odd_m_max * odd_q8_row_b)?;
    let d_odd_y = ctx.alloc_bytes(odd_m_max * odd_n * 4)?;
    let d_odd_y_m1 = ctx.alloc_bytes(odd_m_max * odd_n * 4)?;
    d_odd_x.upload_async(&odd_x, stream)?;
    ptx.quantize_q8_1(
        d_odd_x.as_device_ptr(),
        d_odd_xq8.as_device_ptr(),
        odd_m_max,
        odd_k,
        stream,
    )?;

    let odd_dtypes: [GgmlType; 7] = [
        GgmlType::Q4_K,
        GgmlType::IQ3_S,
        GgmlType::IQ3_XXS,
        GgmlType::Q3_K,
        GgmlType::IQ4_XS,
        GgmlType::Q2_K,
        GgmlType::IQ2_S,
    ];
    for &ty in &odd_dtypes {
        let raw = synth_quant_matrix(&mut rng, ty, odd_n, odd_k)?;
        let mut vram_used = 0usize;
        let mat = MuseGpuMatrix::upload_raw(
            ctx,
            stream,
            ty,
            odd_n,
            odd_k,
            &raw,
            &mut vram_used,
            64 * 1024 * 1024,
        )?;
        let mut cpu_y = vec![0.0f32; odd_m_max * odd_n];
        for r in 0..odd_m_max {
            gemv_any_f32(
                ty,
                &raw,
                odd_n,
                odd_k,
                &odd_x[r * odd_k..(r + 1) * odd_k],
                &mut cpu_y[r * odd_n..(r + 1) * odd_n],
            )?;
        }
        for r in 0..odd_m_max {
            let xp = d_odd_xq8.as_device_ptr() + (r * odd_q8_row_b) as u64;
            let yp = d_odd_y_m1.as_device_ptr() + (r * odd_n * 4) as u64;
            mat.matmul_from_q8_1(ptx, &gemm_ctx, 0, xp, yp, 1, stream)?;
        }
        let mut gpu_m1 = vec![0.0f32; odd_m_max * odd_n];
        d_odd_y_m1.download_async(&mut gpu_m1, stream)?;
        stream.synchronize()?;
        let m1_err = rel_l2(&gpu_m1, &cpu_y);
        if m1_err > 2.5e-2 {
            return Err(format!(
                "odd-dim gemv_{ty:?}_q8_1(m=1, n={odd_n}, k={odd_k}) vs CPU rel_l2={m1_err:.4} > 2.5e-2"
            ));
        }
        for &tm in &[4usize, 8, 16] {
            mat.matmul_from_q8_1(
                ptx,
                &gemm_ctx,
                d_odd_x.as_device_ptr(),
                d_odd_xq8.as_device_ptr(),
                d_odd_y.as_device_ptr(),
                tm,
                stream,
            )?;
            let mut got = vec![0.0f32; tm * odd_n];
            d_odd_y.download_async(&mut got, stream)?;
            stream.synchronize()?;
            let err_m1 = rel_l2(&got, &gpu_m1[..tm * odd_n]);
            if err_m1 > 1e-4 {
                return Err(format!(
                    "odd-dim gemv_{ty:?}_q8_1(m={tm}, n={odd_n}, k={odd_k}) vs m=1 rel_l2={err_m1:.3e} > 1e-4"
                ));
            }
            let err_cpu = rel_l2(&got, &cpu_y[..tm * odd_n]);
            if err_cpu > 2.5e-2 {
                return Err(format!(
                    "odd-dim gemv_{ty:?}_q8_1(m={tm}, n={odd_n}, k={odd_k}) vs CPU rel_l2={err_cpu:.4} > 2.5e-2"
                ));
            }
        }
    }

    if !MuseTokenEmbdPolicy::Auto.should_host_stage(GgmlType::BF16, 2_565 * 1024 * 1024, false) {
        return Err("MuseTokenEmbdPolicy::Auto must host-stage BF16 token_embd".to_string());
    }

    Ok(())
}

fn test_gqa_and_head(ctx: &CudaContext, ptx: &MusePtx, stream: &CudaStream) -> Result<(), String> {
    let mut rng = Lcg::new(303);
    let seq = 24usize;
    let nh = 16usize;
    let nkv = 2usize;
    let hd = 64usize;
    let window = 12usize;
    let ring = 20usize;
    let gqa = nh / nkv;
    let scale = 1.0f32 / (hd as f32).sqrt();

    let q_all: Vec<f32> = (0..seq * nh * hd).map(|_| rng.next_f32(0.8)).collect();
    let k_all: Vec<f32> = (0..seq * nkv * hd).map(|_| rng.next_f32(0.8)).collect();
    let v_all: Vec<f32> = (0..seq * nkv * hd).map(|_| rng.next_f32(0.8)).collect();
    let pos_all: Vec<i32> = (0..seq).map(|i| i as i32).collect();

    let d_q = ctx.alloc_bytes(q_all.len() * 4)?;
    let d_k = ctx.alloc_bytes(k_all.len() * 4)?;
    let d_v = ctx.alloc_bytes(v_all.len() * 4)?;
    let d_pos = ctx.alloc_bytes(seq * 4)?;
    let d_out = ctx.alloc_bytes(q_all.len() * 4)?;
    let d_pm = ctx.alloc_bytes(seq * nh * 16 * 4)?;
    let d_pl = ctx.alloc_bytes(seq * nh * 16 * 4)?;
    let d_po = ctx.alloc_bytes(seq * nh * 16 * hd * 4)?;
    let kv_f16_bytes = ring * nkv * hd * 2;
    let kv_q8_bytes = ring * nkv * (hd / 32) * 34;
    let d_kf16 = ctx.alloc_bytes(kv_f16_bytes)?;
    let d_vf16 = ctx.alloc_bytes(kv_f16_bytes)?;
    let d_kq8 = ctx.alloc_bytes(kv_q8_bytes)?;
    let d_vq8 = ctx.alloc_bytes(kv_q8_bytes)?;
    d_q.upload_async(&q_all, stream)?;
    d_k.upload_async(&k_all, stream)?;
    d_v.upload_async(&v_all, stream)?;
    d_pos.upload_async(&pos_all, stream)?;

    let stride_bytes = (nkv * hd * 4) as u64;
    for &(off, len) in &[(0usize, 16usize), (16usize, seq - 16)] {
        let k_ptr = d_k.as_device_ptr() + (off as u64) * stride_bytes;
        let v_ptr = d_v.as_device_ptr() + (off as u64) * stride_bytes;
        let p_ptr = d_pos.as_device_ptr() + (off * 4) as u64;
        ptx.kv_append_f16(
            k_ptr,
            v_ptr,
            d_kf16.as_device_ptr(),
            d_vf16.as_device_ptr(),
            p_ptr,
            0,
            len,
            nkv,
            hd,
            ring,
            stream,
        )?;
        ptx.kv_append_q8_0(
            k_ptr,
            v_ptr,
            d_kq8.as_device_ptr(),
            d_vq8.as_device_ptr(),
            p_ptr,
            0,
            len,
            nkv,
            hd,
            ring,
            stream,
        )?;
    }

    let mut ref_last = vec![0.0f32; nh * hd];
    let q_pos = seq - 1;
    let k_lo = q_pos.saturating_sub(window - 1);
    for h in 0..nh {
        let kvh = h / gqa;
        let qh = &q_all[(q_pos * nh + h) * hd..(q_pos * nh + h + 1) * hd];
        let mut sc = Vec::with_capacity(q_pos - k_lo + 1);
        for kp in k_lo..=q_pos {
            let kh = &k_all[(kp * nkv + kvh) * hd..(kp * nkv + kvh + 1) * hd];
            let dot: f32 = qh.iter().zip(kh.iter()).map(|(&a, &b)| a * b).sum();
            sc.push(dot * scale);
        }
        softmax_inplace(&mut sc);
        for (idx, kp) in (k_lo..=q_pos).enumerate() {
            let vh = &v_all[(kp * nkv + kvh) * hd..(kp * nkv + kvh + 1) * hd];
            for j in 0..hd {
                ref_last[h * hd + j] += sc[idx] * vh[j];
            }
        }
    }

    let q_last_ptr = d_q.as_device_ptr() + ((q_pos * nh * hd) * 4) as u64;
    let pos_last_ptr = d_pos.as_device_ptr() + (q_pos * 4) as u64;
    for &splits in &[1usize, 4, 16] {
        ptx.gqa_attn_f16_mh8(
            q_last_ptr,
            d_kf16.as_device_ptr(),
            d_vf16.as_device_ptr(),
            0,
            0,
            pos_last_ptr,
            0,
            d_out.as_device_ptr(),
            d_pm.as_device_ptr(),
            d_pl.as_device_ptr(),
            d_po.as_device_ptr(),
            1,
            nh,
            nkv,
            hd,
            window,
            ring,
            splits,
            stream,
        )?;
        let mut got = vec![0.0f32; nh * hd];
        d_out.download_async(&mut got, stream)?;
        stream.synchronize()?;
        if rel_l2(&got, &ref_last) > 5e-3 {
            return Err(format!(
                "gqa_attn_f16_mh8(splits={splits}) rel_l2={:.4} > 5e-3",
                rel_l2(&got, &ref_last)
            ));
        }

        ptx.gqa_attn_q8_0_mh8(
            q_last_ptr,
            d_kq8.as_device_ptr(),
            d_vq8.as_device_ptr(),
            0,
            0,
            pos_last_ptr,
            0,
            d_out.as_device_ptr(),
            d_pm.as_device_ptr(),
            d_pl.as_device_ptr(),
            d_po.as_device_ptr(),
            1,
            nh,
            nkv,
            hd,
            window,
            ring,
            splits,
            stream,
        )?;
        d_out.download_async(&mut got, stream)?;
        stream.synchronize()?;
        if rel_l2(&got, &ref_last) > 2.5e-2 {
            return Err(format!(
                "gqa_attn_q8_0_mh8(splits={splits}) rel_l2={:.4} > 2.5e-2",
                rel_l2(&got, &ref_last)
            ));
        }
    }

    let pf_seq = 36usize;
    let pf_ring = 48usize;
    let pf_q: Vec<f32> = (0..pf_seq * nh * hd).map(|_| rng.next_f32(0.8)).collect();
    let pf_k: Vec<f32> = (0..pf_seq * nkv * hd).map(|_| rng.next_f32(0.8)).collect();
    let pf_v: Vec<f32> = (0..pf_seq * nkv * hd).map(|_| rng.next_f32(0.8)).collect();
    let pf_pos: Vec<i32> = (0..pf_seq).map(|i| i as i32).collect();
    let d_pf_q = ctx.alloc_bytes(pf_q.len() * 4)?;
    let d_pf_k = ctx.alloc_bytes(pf_k.len() * 4)?;
    let d_pf_v = ctx.alloc_bytes(pf_v.len() * 4)?;
    let d_pf_pos = ctx.alloc_bytes(pf_seq * 4)?;
    let d_pf_out = ctx.alloc_bytes(pf_q.len() * 4)?;
    let d_pf_kf16 = ctx.alloc_bytes(pf_ring * nkv * hd * 2)?;
    let d_pf_vf16 = ctx.alloc_bytes(pf_ring * nkv * hd * 2)?;
    let d_pf_kq8 = ctx.alloc_bytes(pf_ring * nkv * (hd / 32) * 34)?;
    let d_pf_vq8 = ctx.alloc_bytes(pf_ring * nkv * (hd / 32) * 34)?;
    d_pf_q.upload_async(&pf_q, stream)?;
    d_pf_k.upload_async(&pf_k, stream)?;
    d_pf_v.upload_async(&pf_v, stream)?;
    d_pf_pos.upload_async(&pf_pos, stream)?;
    ptx.kv_append_f16(
        d_pf_k.as_device_ptr(),
        d_pf_v.as_device_ptr(),
        d_pf_kf16.as_device_ptr(),
        d_pf_vf16.as_device_ptr(),
        d_pf_pos.as_device_ptr(),
        0,
        pf_seq,
        nkv,
        hd,
        pf_ring,
        stream,
    )?;
    ptx.kv_append_q8_0(
        d_pf_k.as_device_ptr(),
        d_pf_v.as_device_ptr(),
        d_pf_kq8.as_device_ptr(),
        d_pf_vq8.as_device_ptr(),
        d_pf_pos.as_device_ptr(),
        0,
        pf_seq,
        nkv,
        hd,
        pf_ring,
        stream,
    )?;
    for &pf_win in &[0usize, window] {
        let mut pf_ref = vec![0.0f32; pf_seq * nh * hd];
        for qp in 0..pf_seq {
            let lo = if pf_win > 0 {
                qp.saturating_sub(pf_win - 1)
            } else {
                0
            };
            for h in 0..nh {
                let kvh = h / gqa;
                let qh = &pf_q[(qp * nh + h) * hd..(qp * nh + h + 1) * hd];
                let mut sc = Vec::with_capacity(qp - lo + 1);
                for kp in lo..=qp {
                    let kh = &pf_k[(kp * nkv + kvh) * hd..(kp * nkv + kvh + 1) * hd];
                    let dot: f32 = qh.iter().zip(kh.iter()).map(|(&a, &b)| a * b).sum();
                    sc.push(dot * scale);
                }
                softmax_inplace(&mut sc);
                for (idx, kp) in (lo..=qp).enumerate() {
                    let vh = &pf_v[(kp * nkv + kvh) * hd..(kp * nkv + kvh + 1) * hd];
                    for j in 0..hd {
                        pf_ref[(qp * nh + h) * hd + j] += sc[idx] * vh[j];
                    }
                }
            }
        }
        let mut pf_got = vec![0.0f32; pf_q.len()];
        ptx.gqa_prefill_f16(
            d_pf_q.as_device_ptr(),
            d_pf_kf16.as_device_ptr(),
            d_pf_vf16.as_device_ptr(),
            d_pf_pos.as_device_ptr(),
            0,
            d_pf_out.as_device_ptr(),
            pf_seq,
            nh,
            nkv,
            hd,
            pf_win,
            pf_ring,
            stream,
        )?;
        d_pf_out.download_async(&mut pf_got, stream)?;
        stream.synchronize()?;
        if rel_l2(&pf_got, &pf_ref) > 5e-3 {
            return Err(format!(
                "gqa_prefill_f16(win={pf_win}) rel_l2={:.4} > 5e-3",
                rel_l2(&pf_got, &pf_ref)
            ));
        }

        ptx.gqa_prefill_q8_0(
            d_pf_q.as_device_ptr(),
            d_pf_kq8.as_device_ptr(),
            d_pf_vq8.as_device_ptr(),
            d_pf_pos.as_device_ptr(),
            0,
            d_pf_out.as_device_ptr(),
            pf_seq,
            nh,
            nkv,
            hd,
            pf_win,
            pf_ring,
            stream,
        )?;
        d_pf_out.download_async(&mut pf_got, stream)?;
        stream.synchronize()?;
        if rel_l2(&pf_got, &pf_ref) > 2.5e-2 {
            return Err(format!(
                "gqa_prefill_q8_0(win={pf_win}) rel_l2={:.4} > 2.5e-2",
                rel_l2(&pf_got, &pf_ref)
            ));
        }
    }

    let m_seq = 64usize;
    let m_ring = 80usize;
    let m_nh = 32usize;
    let m_nkv = 2usize;
    let m_hd = 128usize;
    let mq: Vec<f32> = (0..m_seq * m_nh * m_hd).map(|_| rng.next_f32(3.5)).collect();
    let mk: Vec<f32> = (0..m_seq * m_nkv * m_hd).map(|_| rng.next_f32(1.2)).collect();
    let mv: Vec<f32> = (0..m_seq * m_nkv * m_hd).map(|_| rng.next_f32(1.2)).collect();
    let mpos: Vec<i32> = (0..m_seq).map(|i| i as i32).collect();
    let d_mq = ctx.alloc_bytes(mq.len() * 4)?;
    let d_mk = ctx.alloc_bytes(mk.len() * 4)?;
    let d_mv = ctx.alloc_bytes(mv.len() * 4)?;
    let d_mpos = ctx.alloc_bytes(m_seq * 4)?;
    let d_mout_pf = ctx.alloc_bytes(mq.len() * 4)?;
    let d_mout_ref = ctx.alloc_bytes(mq.len() * 4)?;
    let d_mpm = ctx.alloc_bytes(m_seq * m_nh * 4)?;
    let d_mpl = ctx.alloc_bytes(m_seq * m_nh * 4)?;
    let d_mpo = ctx.alloc_bytes(m_seq * m_nh * m_hd * 4)?;
    let d_mk_f16 = ctx.alloc_bytes(m_ring * m_nkv * m_hd * 2)?;
    let d_mv_f16 = ctx.alloc_bytes(m_ring * m_nkv * m_hd * 2)?;
    let d_mk_q8 = ctx.alloc_bytes(m_ring * m_nkv * (m_hd / 32) * 34)?;
    let d_mv_q8 = ctx.alloc_bytes(m_ring * m_nkv * (m_hd / 32) * 34)?;
    d_mq.upload_async(&mq, stream)?;
    d_mk.upload_async(&mk, stream)?;
    d_mv.upload_async(&mv, stream)?;
    d_mpos.upload_async(&mpos, stream)?;
    ptx.kv_append_f16(
        d_mk.as_device_ptr(),
        d_mv.as_device_ptr(),
        d_mk_f16.as_device_ptr(),
        d_mv_f16.as_device_ptr(),
        d_mpos.as_device_ptr(),
        0,
        m_seq,
        m_nkv,
        m_hd,
        m_ring,
        stream,
    )?;
    ptx.kv_append_q8_0(
        d_mk.as_device_ptr(),
        d_mv.as_device_ptr(),
        d_mk_q8.as_device_ptr(),
        d_mv_q8.as_device_ptr(),
        d_mpos.as_device_ptr(),
        0,
        m_seq,
        m_nkv,
        m_hd,
        m_ring,
        stream,
    )?;
    let mut got_pf = vec![0.0f32; mq.len()];
    let mut got_ref = vec![0.0f32; mq.len()];
    for &m_win in &[0usize, 16usize] {
        ptx.gqa_prefill_q8_0(
            d_mq.as_device_ptr(),
            d_mk_q8.as_device_ptr(),
            d_mv_q8.as_device_ptr(),
            d_mpos.as_device_ptr(),
            0,
            d_mout_pf.as_device_ptr(),
            m_seq,
            m_nh,
            m_nkv,
            m_hd,
            m_win,
            m_ring,
            stream,
        )?;
        ptx.gqa_attn_q8_0_mh8_scalar(
            d_mq.as_device_ptr(),
            d_mk_q8.as_device_ptr(),
            d_mv_q8.as_device_ptr(),
            0,
            0,
            d_mpos.as_device_ptr(),
            0,
            d_mout_ref.as_device_ptr(),
            d_mpm.as_device_ptr(),
            d_mpl.as_device_ptr(),
            d_mpo.as_device_ptr(),
            m_seq,
            m_nh,
            m_nkv,
            m_hd,
            m_win,
            m_ring,
            1,
            stream,
        )?;
        d_mout_pf.download_async(&mut got_pf, stream)?;
        d_mout_ref.download_async(&mut got_ref, stream)?;
        stream.synchronize()?;
        let q8_err = rel_l2(&got_pf, &got_ref);
        if q8_err > 1e-3 {
            return Err(format!(
                "gqa_prefill_q8_0 vs mh8_scalar(hd={m_hd}, nh={m_nh}, nkv={m_nkv}, m={m_seq}, win={m_win}) rel_l2={q8_err:.3e} > 1e-3"
            ));
        }

        ptx.gqa_prefill_f16(
            d_mq.as_device_ptr(),
            d_mk_f16.as_device_ptr(),
            d_mv_f16.as_device_ptr(),
            d_mpos.as_device_ptr(),
            0,
            d_mout_pf.as_device_ptr(),
            m_seq,
            m_nh,
            m_nkv,
            m_hd,
            m_win,
            m_ring,
            stream,
        )?;
        ptx.gqa_attn_f16_mh8_scalar(
            d_mq.as_device_ptr(),
            d_mk_f16.as_device_ptr(),
            d_mv_f16.as_device_ptr(),
            0,
            0,
            d_mpos.as_device_ptr(),
            0,
            d_mout_ref.as_device_ptr(),
            d_mpm.as_device_ptr(),
            d_mpl.as_device_ptr(),
            d_mpo.as_device_ptr(),
            m_seq,
            m_nh,
            m_nkv,
            m_hd,
            m_win,
            m_ring,
            1,
            stream,
        )?;
        d_mout_pf.download_async(&mut got_pf, stream)?;
        d_mout_ref.download_async(&mut got_ref, stream)?;
        stream.synchronize()?;
        let f16_err = rel_l2(&got_pf, &got_ref);
        if f16_err > 1e-3 {
            return Err(format!(
                "gqa_prefill_f16 vs mh8_scalar(hd={m_hd}, nh={m_nh}, nkv={m_nkv}, m={m_seq}, win={m_win}) rel_l2={f16_err:.3e} > 1e-3"
            ));
        }
    }

    let d_vpm = ctx.alloc_bytes(16 * m_nh * 16 * 4)?;
    let d_vpl = ctx.alloc_bytes(16 * m_nh * 16 * 4)?;
    let d_vpo = ctx.alloc_bytes(16 * m_nh * 16 * m_hd * 4)?;
    let v_start = m_seq - 16;
    for &m_win in &[0usize, 16usize] {
        for &vm in &[2usize, 4, 8, 12, 16] {
            let q_ptr = d_mq.as_device_ptr() + ((v_start * m_nh * m_hd) * 4) as u64;
            let p_ptr = d_mpos.as_device_ptr() + (v_start * 4) as u64;
            let mut v_got = vec![0.0f32; vm * m_nh * m_hd];
            let mut v_ref = vec![0.0f32; vm * m_nh * m_hd];
            for &v_sp in &[1usize, 4, 8, 16] {
                ptx.gqa_verify_q8_0_mh8(
                    q_ptr,
                    d_mk_q8.as_device_ptr(),
                    d_mv_q8.as_device_ptr(),
                    p_ptr,
                    0,
                    d_mout_pf.as_device_ptr(),
                    d_vpm.as_device_ptr(),
                    d_vpl.as_device_ptr(),
                    d_vpo.as_device_ptr(),
                    vm,
                    m_nh,
                    m_nkv,
                    m_hd,
                    m_win,
                    m_ring,
                    v_sp,
                    stream,
                )?;
                ptx.gqa_attn_q8_0_mh8_scalar(
                    q_ptr,
                    d_mk_q8.as_device_ptr(),
                    d_mv_q8.as_device_ptr(),
                    0,
                    0,
                    p_ptr,
                    0,
                    d_mout_ref.as_device_ptr(),
                    d_vpm.as_device_ptr(),
                    d_vpl.as_device_ptr(),
                    d_vpo.as_device_ptr(),
                    vm,
                    m_nh,
                    m_nkv,
                    m_hd,
                    m_win,
                    m_ring,
                    1,
                    stream,
                )?;
                d_mout_pf.download_async(&mut v_got, stream)?;
                d_mout_ref.download_async(&mut v_ref, stream)?;
                stream.synchronize()?;
                let verr_q8 = rel_l2(&v_got, &v_ref);
                if verr_q8 > 1e-4 {
                    return Err(format!(
                        "gqa_verify_q8_0_mh8 vs scalar(m={vm}, splits={v_sp}, win={m_win}) rel_l2={verr_q8:.3e} > 1e-4"
                    ));
                }

                ptx.gqa_verify_f16_mh8(
                    q_ptr,
                    d_mk_f16.as_device_ptr(),
                    d_mv_f16.as_device_ptr(),
                    p_ptr,
                    0,
                    d_mout_pf.as_device_ptr(),
                    d_vpm.as_device_ptr(),
                    d_vpl.as_device_ptr(),
                    d_vpo.as_device_ptr(),
                    vm,
                    m_nh,
                    m_nkv,
                    m_hd,
                    m_win,
                    m_ring,
                    v_sp,
                    stream,
                )?;
                ptx.gqa_attn_f16_mh8_scalar(
                    q_ptr,
                    d_mk_f16.as_device_ptr(),
                    d_mv_f16.as_device_ptr(),
                    0,
                    0,
                    p_ptr,
                    0,
                    d_mout_ref.as_device_ptr(),
                    d_vpm.as_device_ptr(),
                    d_vpl.as_device_ptr(),
                    d_vpo.as_device_ptr(),
                    vm,
                    m_nh,
                    m_nkv,
                    m_hd,
                    m_win,
                    m_ring,
                    1,
                    stream,
                )?;
                d_mout_pf.download_async(&mut v_got, stream)?;
                d_mout_ref.download_async(&mut v_ref, stream)?;
                stream.synchronize()?;
                let verr_f16 = rel_l2(&v_got, &v_ref);
                if verr_f16 > 1e-4 {
                    return Err(format!(
                        "gqa_verify_f16_mh8 vs scalar(m={vm}, splits={v_sp}, win={m_win}) rel_l2={verr_f16:.3e} > 1e-4"
                    ));
                }
            }
        }
    }

    let prod_ring = muse_swa_ring_slots(MUSE_DEFAULT_SWA, 32_768);
    if prod_ring < MUSE_DEFAULT_SWA + PREFILL_CHUNK_MAX {
        return Err(format!(
            "SWA ring invariant violated: prod_ring={prod_ring} < window+chunk={}",
            MUSE_DEFAULT_SWA + PREFILL_CHUNK_MAX
        ));
    }
    let w_win = 64usize;
    let w_chunk = 64usize;
    let w_seq = w_win + 2 * w_chunk;
    let w_ring = w_win + w_chunk;
    let wq: Vec<f32> = (0..w_seq * m_nh * m_hd).map(|_| rng.next_f32(2.0)).collect();
    let wk: Vec<f32> = (0..w_seq * m_nkv * m_hd).map(|_| rng.next_f32(1.0)).collect();
    let wv: Vec<f32> = (0..w_seq * m_nkv * m_hd).map(|_| rng.next_f32(1.0)).collect();
    let wpos: Vec<i32> = (0..w_seq).map(|i| i as i32).collect();
    let d_wq = ctx.alloc_bytes(wq.len() * 4)?;
    let d_wk = ctx.alloc_bytes(wk.len() * 4)?;
    let d_wv = ctx.alloc_bytes(wv.len() * 4)?;
    let d_wpos = ctx.alloc_bytes(w_seq * 4)?;
    let d_wout_ring = ctx.alloc_bytes(w_chunk * m_nh * m_hd * 4)?;
    let d_wout_lin = ctx.alloc_bytes(w_chunk * m_nh * m_hd * 4)?;
    let d_wk_ring_q8 = ctx.alloc_bytes(w_ring * m_nkv * (m_hd / 32) * 34)?;
    let d_wv_ring_q8 = ctx.alloc_bytes(w_ring * m_nkv * (m_hd / 32) * 34)?;
    let d_wk_lin_q8 = ctx.alloc_bytes(w_seq * m_nkv * (m_hd / 32) * 34)?;
    let d_wv_lin_q8 = ctx.alloc_bytes(w_seq * m_nkv * (m_hd / 32) * 34)?;
    d_wq.upload_async(&wq, stream)?;
    d_wk.upload_async(&wk, stream)?;
    d_wv.upload_async(&wv, stream)?;
    d_wpos.upload_async(&wpos, stream)?;
    ptx.kv_append_q8_0(
        d_wk.as_device_ptr(),
        d_wv.as_device_ptr(),
        d_wk_lin_q8.as_device_ptr(),
        d_wv_lin_q8.as_device_ptr(),
        d_wpos.as_device_ptr(),
        0,
        w_seq,
        m_nkv,
        m_hd,
        0,
        stream,
    )?;
    let w_kv_stride = (m_nkv * m_hd * 4) as u64;
    let w_q_stride = (m_nh * m_hd * 4) as u64;
    let mut w_got_ring = vec![0.0f32; w_chunk * m_nh * m_hd];
    let mut w_got_lin = vec![0.0f32; w_chunk * m_nh * m_hd];
    for c_idx in 0..3usize {
        let off = c_idx * w_chunk;
        ptx.kv_append_q8_0(
            d_wk.as_device_ptr() + (off as u64) * w_kv_stride,
            d_wv.as_device_ptr() + (off as u64) * w_kv_stride,
            d_wk_ring_q8.as_device_ptr(),
            d_wv_ring_q8.as_device_ptr(),
            d_wpos.as_device_ptr() + (off * 4) as u64,
            0,
            w_chunk,
            m_nkv,
            m_hd,
            w_ring,
            stream,
        )?;
        ptx.gqa_prefill_q8_0(
            d_wq.as_device_ptr() + (off as u64) * w_q_stride,
            d_wk_ring_q8.as_device_ptr(),
            d_wv_ring_q8.as_device_ptr(),
            d_wpos.as_device_ptr() + (off * 4) as u64,
            0,
            d_wout_ring.as_device_ptr(),
            w_chunk,
            m_nh,
            m_nkv,
            m_hd,
            w_win,
            w_ring,
            stream,
        )?;
        ptx.gqa_attn_q8_0_mh8_scalar(
            d_wq.as_device_ptr() + (off as u64) * w_q_stride,
            d_wk_lin_q8.as_device_ptr(),
            d_wv_lin_q8.as_device_ptr(),
            0,
            0,
            d_wpos.as_device_ptr() + (off * 4) as u64,
            0,
            d_wout_lin.as_device_ptr(),
            d_mpm.as_device_ptr(),
            d_mpl.as_device_ptr(),
            d_mpo.as_device_ptr(),
            w_chunk,
            m_nh,
            m_nkv,
            m_hd,
            w_win,
            0,
            1,
            stream,
        )?;
        d_wout_ring.download_async(&mut w_got_ring, stream)?;
        d_wout_lin.download_async(&mut w_got_lin, stream)?;
        stream.synchronize()?;
        let wrap_err = rel_l2(&w_got_ring, &w_got_lin);
        if wrap_err > 1e-3 {
            return Err(format!(
                "chunked SWA wrap regression chunk={c_idx} (win={w_win}, chunk={w_chunk}, ring={w_ring}) rel_l2={wrap_err:.3e} > 1e-3"
            ));
        }
    }

    let vocab = 2048usize;
    let logits: Vec<f32> = (0..vocab).map(|_| rng.next_f32(15.0)).collect();
    let d_l = ctx.alloc_bytes(vocab * 4)?;
    let d_pv = ctx.alloc_bytes(64 * 4)?;
    let d_pi = ctx.alloc_bytes(64 * 4)?;
    let d_ps = ctx.alloc_bytes(64 * 4)?;
    let d_tok = ctx.alloc_bytes(4)?;
    let d_val = ctx.alloc_bytes(4)?;
    let d_prob = ctx.alloc_bytes(4)?;
    d_l.upload_async(&logits, stream)?;
    let lscale = 0.196_116_14f32;
    let cap = 20.0f32;
    ptx.logit_scale_softcap_f32(d_l.as_device_ptr(), vocab as u64, lscale, cap, stream)?;
    ptx.argmax_prob_logits(
        d_l.as_device_ptr(),
        d_pv.as_device_ptr(),
        d_pi.as_device_ptr(),
        d_ps.as_device_ptr(),
        d_tok.as_device_ptr(),
        d_val.as_device_ptr(),
        d_prob.as_device_ptr(),
        1,
        vocab,
        64,
        stream,
    )?;
    let mut got_l = vec![0.0f32; vocab];
    let mut got_tok = [0i32; 1];
    d_l.download_async(&mut got_l, stream)?;
    d_tok.download_async(&mut got_tok, stream)?;
    stream.synchronize()?;
    let ref_l: Vec<f32> = logits
        .iter()
        .map(|&v| cap * ((v * lscale) / cap).tanh())
        .collect();
    if rel_l2(&got_l, &ref_l) > 1e-5 {
        return Err(format!(
            "logit_scale_softcap_f32 rel_l2={:.3e} > 1e-5",
            rel_l2(&got_l, &ref_l)
        ));
    }
    let ref_best = ref_l
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(i, _)| i as i32)
        .unwrap_or(0);
    if got_tok[0] != ref_best {
        return Err(format!(
            "argmax_prob_logits mismatch: got={} ref={ref_best}",
            got_tok[0]
        ));
    }

    let inv_t = 1.0f32 / 0.6f32;
    let d_inv_t = ctx.alloc_bytes(4)?;
    d_inv_t.upload_async(&[inv_t], stream)?;
    ptx.argmax_prob_logits_inv_t(
        d_l.as_device_ptr(),
        d_inv_t.as_device_ptr(),
        d_pv.as_device_ptr(),
        d_pi.as_device_ptr(),
        d_ps.as_device_ptr(),
        d_tok.as_device_ptr(),
        d_val.as_device_ptr(),
        d_prob.as_device_ptr(),
        1,
        vocab,
        64,
        stream,
    )?;
    let mut got_prob = [0.0f32; 1];
    d_tok.download_async(&mut got_tok, stream)?;
    d_prob.download_async(&mut got_prob, stream)?;
    stream.synchronize()?;
    let ref_max = ref_l[ref_best as usize];
    let mut ref_z = 0.0f64;
    for &v in &ref_l {
        ref_z += (((v - ref_max) * inv_t) as f64).exp();
    }
    let got_z = if got_prob[0] > 0.0 {
        1.0 / (got_prob[0] as f64)
    } else {
        0.0
    };
    let z_rel_err = ((got_z - ref_z) / ref_z.max(1e-12)).abs();
    if got_tok[0] != ref_best || z_rel_err > 1e-3 {
        return Err(format!(
            "argmax_prob_logits_inv_t mismatch: tok={}/{ref_best} got_z={got_z:.6} ref_z={ref_z:.6} rel_err={z_rel_err:.3e}",
            got_tok[0]
        ));
    }

    let top_k = MUSE_LOGITS_TOPK_MAX;
    let tk_blocks = 32usize;
    let d_tk_pv = ctx.alloc_bytes(tk_blocks * top_k * 4)?;
    let d_tk_pi = ctx.alloc_bytes(tk_blocks * top_k * 4)?;
    let d_tk_ov = ctx.alloc_bytes(top_k * 4)?;
    let d_tk_oi = ctx.alloc_bytes(top_k * 4)?;
    ptx.logits_topk(
        d_l.as_device_ptr(),
        d_tk_pv.as_device_ptr(),
        d_tk_pi.as_device_ptr(),
        d_tk_ov.as_device_ptr(),
        d_tk_oi.as_device_ptr(),
        1,
        vocab,
        top_k,
        tk_blocks,
        stream,
    )?;
    let mut got_tk_v = vec![0.0f32; top_k];
    let mut got_tk_i = vec![-1i32; top_k];
    d_tk_ov.download_async(&mut got_tk_v, stream)?;
    d_tk_oi.download_async(&mut got_tk_i, stream)?;
    stream.synchronize()?;
    let mut ref_sorted: Vec<(usize, f32)> = ref_l.iter().copied().enumerate().collect();
    ref_sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ref_sorted.truncate(top_k);
    for r in 0..top_k {
        let (exp_id, exp_val) = ref_sorted[r];
        if got_tk_i[r] != exp_id as i32 || (got_tk_v[r] - exp_val).abs() > 1e-4 {
            return Err(format!(
                "logits_topk mismatch at rank {r}: got=({}, {:.6}) ref=({exp_id}, {exp_val:.6})",
                got_tk_i[r], got_tk_v[r]
            ));
        }
    }

    test_wave_a10_hist1024(ctx, ptx, stream)?;
    Ok(())
}

fn test_wave_a10_hist1024(
    ctx: &CudaContext,
    ptx: &MusePtx,
    stream: &CudaStream,
) -> Result<(), String> {
    use ti_muse::ptx::{MuseHist1024Wire, MUSE_HIST1024_MAX_CANDS, MUSE_HIST1024_PARTS};

    let vocab = 8192usize;
    let m = 4usize;
    let mut logits = vec![-25.0f32; m * vocab];
    let mut rng = 0xa10e_1570_cafe_5678u64;
    let mut next_u64 = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    for pos in 0..vocab {
        let u = ((next_u64() >> 40) as f32) / ((1u64 << 24) as f32);
        logits[pos] = -12.0 + 4.0 * u;
        logits[vocab + pos] = -8.0 + 3.0 * u;
        logits[2 * vocab + pos] = -10.0 + 6.0 * u;
        logits[3 * vocab + pos] = if pos < 4096 { 2.0f32 } else { -30.0f32 };
    }
    for k in 0..24 {
        logits[k * 137] = 6.0 - (k as f32) * 0.18;
    }
    logits[vocab + 2025] = 9.5f32;
    for k in 0..160 {
        logits[2 * vocab + k * 41] = 8.0 - (k as f32) * 0.035;
    }

    let inv_temps = [1.0f32 / 0.7f32, 0.0f32, 1.0f32 / 0.8f32, 1.0f32];
    let top_ps = [0.90f32, 1.0f32, 1.0f32, 0.95f32];
    let top_ks = [0u32, 1u32, 128u32, 0u32];

    let d_logits = ctx.alloc_bytes(m * vocab * 4)?;
    let d_inv = ctx.alloc_bytes(m * 4)?;
    let d_tp = ctx.alloc_bytes(m * 4)?;
    let d_tk = ctx.alloc_bytes(m * 4)?;
    let d_pm = ctx.alloc_bytes(m * MUSE_HIST1024_PARTS * 4)?;
    let d_ps = ctx.alloc_bytes(m * MUSE_HIST1024_PARTS * 8)?;
    let d_pbi = ctx.alloc_bytes(m * MUSE_HIST1024_PARTS * 4)?;
    let d_out = ctx.alloc_bytes(m * core::mem::size_of::<MuseHist1024Wire>())?;
    d_logits.upload_async(&logits, stream)?;
    d_inv.upload_async(&inv_temps, stream)?;
    d_tp.upload_async(&top_ps, stream)?;
    d_tk.upload_async(&top_ks, stream)?;

    ptx.logits_hist1024(
        d_logits.as_device_ptr(),
        d_inv.as_device_ptr(),
        d_tp.as_device_ptr(),
        d_tk.as_device_ptr(),
        0.0,
        1.0,
        0,
        d_pm.as_device_ptr(),
        d_ps.as_device_ptr(),
        d_pbi.as_device_ptr(),
        d_out.as_device_ptr(),
        m,
        vocab,
        MUSE_HIST1024_PARTS,
        stream,
    )?;
    let mut out = vec![MuseHist1024Wire::default(); m];
    d_out.download_async(&mut out, stream)?;
    stream.synchronize()?;

    let (mut p0, z0) = out[0]
        .to_pairs_and_z(vocab)
        .ok_or("muse hist1024 row 0 unexpectedly overflowed")?;
    p0.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let max0 = logits[..vocab]
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let ref_z0: f64 = logits[..vocab]
        .iter()
        .map(|&v| (((v as f64) - (max0 as f64)) * (inv_temps[0] as f64)).exp())
        .sum();
    if ((z0 - ref_z0).abs() / ref_z0.max(1e-12)) > 1e-6 {
        return Err(format!("muse hist1024 row 0 Z mismatch: gpu={z0} ref={ref_z0}"));
    }
    let kept0: f64 = p0
        .iter()
        .map(|&(_, v)| (((v as f64) - (max0 as f64)) * (inv_temps[0] as f64)).exp())
        .sum();
    if kept0 < 0.9001f64 * ref_z0 || p0[0].0 != 0 {
        return Err(format!("muse hist1024 row 0 coverage fail: kept={kept0} ref={ref_z0}"));
    }

    let (p1, _) = out[1]
        .to_pairs_and_z(vocab)
        .ok_or("muse hist1024 row 1 greedy failed")?;
    if p1.len() != 1 || p1[0].0 != 2025 || p1[0].1.to_bits() != 9.5f32.to_bits() {
        return Err(format!("muse hist1024 row 1 greedy mismatch: {p1:?}"));
    }

    let (mut p2, _) = out[2]
        .to_pairs_and_z(vocab)
        .ok_or("muse hist1024 row 2 top_k=128 overflowed")?;
    if p2.len() < 128 || p2.len() > MUSE_HIST1024_MAX_CANDS {
        return Err(format!("muse hist1024 row 2 bad count {}", p2.len()));
    }
    p2.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut ref2: Vec<(usize, f32)> = logits[2 * vocab..3 * vocab]
        .iter()
        .copied()
        .enumerate()
        .collect();
    ref2.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for k in 0..128 {
        if p2[k].0 != ref2[k].0 || p2[k].1.to_bits() != ref2[k].1.to_bits() {
            return Err(format!("muse hist1024 row 2 top_k mismatch at {k}"));
        }
    }

    if !out[3].is_overflow() || out[3].to_pairs_and_z(vocab).is_some() {
        return Err("muse hist1024 row 3 expected overflow".to_string());
    }
    eprintln!(
        "[self-test] wave_a10 k_muse_logits_hist1024_s1/s2 (peaked cnt={}, greedy, top_k=128 cnt={}, overflow=4096) PASS",
        p0.len(),
        p2.len(),
    );
    Ok(())
}

fn test_dflash2_kernels(ctx: &CudaContext, ptx: &MusePtx, stream: &CudaStream) -> Result<(), String> {
    let mut rng = Lcg::new(404);
    let b = 6usize;
    let d = 128usize;
    let ks = 2usize;
    let gs = 16usize;
    let groups = d / gs;
    let proj_dim = 2 * ks * groups;

    let x: Vec<f32> = (0..b * d).map(|_| rng.next_f32(1.0)).collect();
    let dyn_all: Vec<f32> = (0..b * proj_dim).map(|_| rng.next_f32(0.4)).collect();
    let base: Vec<f32> = (0..2 * ks * d).map(|_| rng.next_f32(0.5)).collect();
    let h0: Vec<f32> = (0..b * d).map(|_| rng.next_f32(1.0)).collect();

    let d_x = ctx.alloc_bytes(x.len() * 4)?;
    let d_dyn = ctx.alloc_bytes(dyn_all.len() * 4)?;
    let d_base = ctx.alloc_bytes(base.len() * 4)?;
    let d_y = ctx.alloc_bytes(x.len() * 4)?;
    let d_yq8 = ctx.alloc_bytes(b * (d / 32) * MUSE_BLOCK_Q8_1_BYTES)?;
    let d_h = ctx.alloc_bytes(h0.len() * 4)?;
    d_x.upload_async(&x, stream)?;
    d_dyn.upload_async(&dyn_all, stream)?;
    d_base.upload_async(&base, stream)?;
    d_h.upload_async(&h0, stream)?;

    ptx.dflash2_conv_prep_q8_1(
        d_x.as_device_ptr(),
        d_dyn.as_device_ptr(),
        d_base.as_device_ptr(),
        d_y.as_device_ptr(),
        d_yq8.as_device_ptr(),
        b,
        d,
        ks,
        gs,
        stream,
    )?;
    let mut y_got = vec![0.0f32; b * d];
    d_y.download_async(&mut y_got, stream)?;
    stream.synchronize()?;
    let y_ref = dflash2_conv_cpu(&x, &dyn_all, &base, b, d, ks, gs, 0)?;
    if rel_l2(&y_got, &y_ref) > 1e-5 {
        return Err(format!(
            "dflash2_conv_prep_q8_1 rel_l2={:.3e} > 1e-5",
            rel_l2(&y_got, &y_ref)
        ));
    }

    ptx.dflash2_conv_finish_add(
        d_x.as_device_ptr(),
        d_dyn.as_device_ptr(),
        d_base.as_device_ptr(),
        d_h.as_device_ptr(),
        b,
        d,
        ks,
        gs,
        stream,
    )?;
    let mut h_got = vec![0.0f32; b * d];
    d_h.download_async(&mut h_got, stream)?;
    stream.synchronize()?;
    let conv1 = dflash2_conv_cpu(&x, &dyn_all, &base, b, d, ks, gs, 1)?;
    let h_ref: Vec<f32> = h0.iter().zip(conv1.iter()).map(|(&a, &c)| a + c).collect();
    if rel_l2(&h_got, &h_ref) > 1e-5 {
        return Err(format!(
            "dflash2_conv_finish_add rel_l2={:.3e} > 1e-5",
            rel_l2(&h_got, &h_ref)
        ));
    }

    let draft_rows = 4usize;
    let vocab = 128usize;
    let rank = 64usize;
    let k_sel = 8usize;
    let logits: Vec<f32> = (0..draft_rows * vocab).map(|_| rng.next_f32(5.0)).collect();
    let sel_hp: Vec<f32> = (0..draft_rows * rank).map(|_| rng.next_f32(0.5)).collect();
    let mut pred_cb = vec![0u8; vocab * (rank / 32) * 18];
    let mut succ_cb = vec![0u8; vocab * (rank / 32) * 18];
    let mut row_tmp = vec![0.0f32; rank];
    for v in 0..vocab {
        for r in &mut row_tmp {
            *r = rng.next_f32(0.3);
        }
        quantize_row_q4_0(&row_tmp, &mut pred_cb[v * (rank / 32) * 18..(v + 1) * (rank / 32) * 18])?;
        for r in &mut row_tmp {
            *r = rng.next_f32(0.3);
        }
        quantize_row_q4_0(&row_tmp, &mut succ_cb[v * (rank / 32) * 18..(v + 1) * (rank / 32) * 18])?;
    }
    let mut sp = MuseDflash2StepParams::default();
    sp.anchor_tok = 7;

    let d_l = ctx.alloc_bytes(logits.len() * 4)?;
    let d_hp = ctx.alloc_bytes(sel_hp.len() * 4)?;
    let d_pred = ctx.alloc_bytes(pred_cb.len())?;
    let d_succ = ctx.alloc_bytes(succ_cb.len())?;
    let d_sp = ctx.alloc_bytes(core::mem::size_of::<MuseDflash2StepParams>())?;
    let d_pids = ctx.alloc_bytes(draft_rows * 4 * k_sel * 4)?;
    let d_pvals = ctx.alloc_bytes(draft_rows * 4 * k_sel * 4)?;
    let d_tids = ctx.alloc_bytes(draft_rows * k_sel * 4)?;
    let d_tvals = ctx.alloc_bytes(draft_rows * k_sel * 4)?;
    let d_path = ctx.alloc_bytes(draft_rows * 4)?;
    let d_top1 = ctx.alloc_bytes(draft_rows * 4)?;
    let d_probs = ctx.alloc_bytes(draft_rows * 4)?;

    d_l.upload_async(&logits, stream)?;
    d_hp.upload_async(&sel_hp, stream)?;
    d_pred.upload_async(&pred_cb, stream)?;
    d_succ.upload_async(&succ_cb, stream)?;
    d_sp.upload_async(core::slice::from_ref(&sp), stream)?;

    ptx.dflash2_topk(
        d_l.as_device_ptr(),
        0,
        d_pids.as_device_ptr(),
        d_pvals.as_device_ptr(),
        d_tids.as_device_ptr(),
        d_tvals.as_device_ptr(),
        draft_rows,
        vocab,
        k_sel,
        4,
        stream,
    )?;
    ptx.dflash2_select_path(
        d_sp.as_device_ptr(),
        d_pred.as_device_ptr(),
        d_succ.as_device_ptr(),
        d_hp.as_device_ptr(),
        d_tids.as_device_ptr(),
        d_tvals.as_device_ptr(),
        d_path.as_device_ptr(),
        d_top1.as_device_ptr(),
        d_probs.as_device_ptr(),
        draft_rows,
        rank,
        k_sel,
        MUSE_DFLASH2_CB_Q4_0,
        stream,
    )?;
    let mut got_path = vec![0i32; draft_rows];
    let mut got_probs = vec![0.0f32; draft_rows];
    d_path.download_async(&mut got_path, stream)?;
    d_probs.download_async(&mut got_probs, stream)?;
    stream.synchronize()?;
    check_finite("dflash2_select_path probs", &got_probs)?;
    for &t in &got_path {
        if t < 0 || (t as usize) >= vocab {
            return Err(format!("dflash2_select_path produced out-of-vocab token {t}"));
        }
    }

    Ok(())
}

enum KvVal {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    BoolArr(Vec<bool>),
    U32Arr(Vec<u32>),
}

struct TensorRec {
    name: String,
    dims: Vec<u64>,
    ty: GgmlType,
    data: Vec<u8>,
}

struct MiniGguf {
    kvs: Vec<(String, KvVal)>,
    tensors: Vec<TensorRec>,
}

impl MiniGguf {
    fn new() -> Self {
        Self {
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }

    fn u32(&mut self, k: &str, v: u32) {
        self.kvs.push((k.to_string(), KvVal::U32(v)));
    }

    fn f32(&mut self, k: &str, v: f32) {
        self.kvs.push((k.to_string(), KvVal::F32(v)));
    }

    fn bool(&mut self, k: &str, v: bool) {
        self.kvs.push((k.to_string(), KvVal::Bool(v)));
    }

    fn str(&mut self, k: &str, v: &str) {
        self.kvs.push((k.to_string(), KvVal::Str(v.to_string())));
    }

    fn bool_arr(&mut self, k: &str, v: Vec<bool>) {
        self.kvs.push((k.to_string(), KvVal::BoolArr(v)));
    }

    fn u32_arr(&mut self, k: &str, v: Vec<u32>) {
        self.kvs.push((k.to_string(), KvVal::U32Arr(v)));
    }

    fn tensor(&mut self, name: impl Into<String>, dims: Vec<u64>, ty: GgmlType, data: Vec<u8>) {
        self.tensors.push(TensorRec {
            name: name.into(),
            dims,
            ty,
            data,
        });
    }

    fn write_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn finish(self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&GGUF_MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());
        for (k, v) in &self.kvs {
            Self::write_str(&mut out, k);
            match v {
                KvVal::U32(x) => {
                    out.extend_from_slice(&4u32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                KvVal::F32(x) => {
                    out.extend_from_slice(&6u32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                KvVal::Bool(b) => {
                    out.extend_from_slice(&7u32.to_le_bytes());
                    out.push(u8::from(*b));
                }
                KvVal::Str(s) => {
                    out.extend_from_slice(&8u32.to_le_bytes());
                    Self::write_str(&mut out, s);
                }
                KvVal::BoolArr(a) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&7u32.to_le_bytes());
                    out.extend_from_slice(&(a.len() as u64).to_le_bytes());
                    for &b in a {
                        out.push(u8::from(b));
                    }
                }
                KvVal::U32Arr(a) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&4u32.to_le_bytes());
                    out.extend_from_slice(&(a.len() as u64).to_le_bytes());
                    for &x in a {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
            }
        }
        let align = 32usize;
        let mut rel = 0usize;
        let mut offs = Vec::with_capacity(self.tensors.len());
        for t in &self.tensors {
            let a = rel.next_multiple_of(align);
            offs.push(a);
            rel = a + t.data.len();
        }
        for (t, &off) in self.tensors.iter().zip(offs.iter()) {
            Self::write_str(&mut out, &t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &dim in &t.dims {
                out.extend_from_slice(&dim.to_le_bytes());
            }
            out.extend_from_slice(&(t.ty as u32).to_le_bytes());
            out.extend_from_slice(&(off as u64).to_le_bytes());
        }
        let data_start = out.len().next_multiple_of(align);
        out.resize(data_start, 0);
        for (t, &off) in self.tensors.iter().zip(offs.iter()) {
            let target = data_start + off;
            if out.len() < target {
                out.resize(target, 0);
            }
            out.extend_from_slice(&t.data);
        }
        out
    }
}

fn rand_f32_bytes(rng: &mut Lcg, n: usize, base: f32, scale: f32) -> Vec<u8> {
    let mut b = Vec::with_capacity(n * 4);
    for _ in 0..n {
        b.extend_from_slice(&(base + rng.next_f32(scale)).to_le_bytes());
    }
    b
}

fn rand_q4k_matrix(rng: &mut Lcg, rows: usize, cols: usize, scale: f32) -> Result<Vec<u8>, String> {
    let row_b = (cols / 256) * 144;
    let mut out = vec![0u8; rows * row_b];
    let mut tmp = vec![0.0f32; cols];
    for r in 0..rows {
        for v in &mut tmp {
            *v = rng.next_f32(scale);
        }
        quantize_row_q4_k(&tmp, &mut out[r * row_b..(r + 1) * row_b])?;
    }
    Ok(out)
}

fn rand_q4_0_matrix(rng: &mut Lcg, rows: usize, cols: usize, scale: f32) -> Result<Vec<u8>, String> {
    let row_b = (cols / 32) * 18;
    let mut out = vec![0u8; rows * row_b];
    let mut tmp = vec![0.0f32; cols];
    for r in 0..rows {
        for v in &mut tmp {
            *v = rng.next_f32(scale);
        }
        quantize_row_q4_0(&tmp, &mut out[r * row_b..(r + 1) * row_b])?;
    }
    Ok(out)
}

fn rand_q8_0_matrix(rng: &mut Lcg, rows: usize, cols: usize, scale: f32) -> Result<Vec<u8>, String> {
    let row_b = (cols / 32) * 34;
    let mut out = vec![0u8; rows * row_b];
    let mut tmp = vec![0.0f32; cols];
    for r in 0..rows {
        for v in &mut tmp {
            *v = rng.next_f32(scale);
        }
        quantize_row_q8_0(&tmp, &mut out[r * row_b..(r + 1) * row_b])?;
    }
    Ok(out)
}

struct TempPathGuard(PathBuf);

impl Drop for TempPathGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn write_synthetic_target_and_dflash2(
    target_path: &Path,
    dflash_path: &Path,
) -> Result<(), String> {
    let mut rng = Lcg::new(909);
    let n_layers = 4usize;
    let d = 256usize;
    let ff = 512usize;
    let nh = 8usize;
    let nkv = 2usize;
    let hd = 32usize;
    let qd = nh * hd;
    let kvd = nkv * hd;
    let vocab = 128usize;

    let mut tg = MiniGguf::new();
    tg.str("general.architecture", "muse-glimmer");
    tg.u32("muse-glimmer.block_count", n_layers as u32);
    tg.u32("muse-glimmer.embedding_length", d as u32);
    tg.u32("muse-glimmer.feed_forward_length", ff as u32);
    tg.u32("muse-glimmer.attention.head_count", nh as u32);
    tg.u32("muse-glimmer.attention.head_count_kv", nkv as u32);
    tg.u32("muse-glimmer.attention.key_length", hd as u32);
    tg.u32("muse-glimmer.attention.value_length", hd as u32);
    tg.u32("muse-glimmer.context_length", 512);
    tg.f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5);
    tg.f32("muse-glimmer.rope.freq_base", 500_000.0);
    tg.f32("muse-glimmer.rope.freq_base_swa", 500_000.0);
    tg.u32("muse-glimmer.attention.sliding_window", 16);
    tg.bool_arr("muse-glimmer.attention.sliding_window_pattern", vec![true, true, true, false]);
    tg.f32("muse-glimmer.logit_scale", 0.25);
    tg.f32("muse-glimmer.final_logit_softcapping", 20.0);
    tg.u32("tokenizer.ggml.bos_token_id", 1);
    tg.u32("tokenizer.ggml.eos_token_id", 2);
    tg.u32("tokenizer.ggml.padding_token_id", 0);

    tg.tensor(
        "token_embd.weight",
        vec![d as u64, vocab as u64],
        GgmlType::Q8_0,
        rand_q8_0_matrix(&mut rng, vocab, d, 0.35)?,
    );
    tg.tensor(
        "output.weight",
        vec![d as u64, vocab as u64],
        GgmlType::Q4_K,
        rand_q4k_matrix(&mut rng, vocab, d, 0.25)?,
    );
    tg.tensor(
        "output_norm.weight",
        vec![d as u64],
        GgmlType::F32,
        rand_f32_bytes(&mut rng, d, 1.0, 0.1),
    );
    for il in 0..n_layers {
        let p = format!("blk.{il}");
        tg.tensor(format!("{p}.attn_norm.weight"), vec![d as u64], GgmlType::F32, rand_f32_bytes(&mut rng, d, 1.0, 0.1));
        tg.tensor(format!("{p}.post_attention_norm.weight"), vec![d as u64], GgmlType::F32, rand_f32_bytes(&mut rng, d, 1.0, 0.1));
        tg.tensor(format!("{p}.attn_q.weight"), vec![d as u64, qd as u64], GgmlType::Q4_K, rand_q4k_matrix(&mut rng, qd, d, 0.12)?);
        tg.tensor(format!("{p}.attn_k.weight"), vec![d as u64, kvd as u64], GgmlType::Q4_K, rand_q4k_matrix(&mut rng, kvd, d, 0.12)?);
        tg.tensor(format!("{p}.attn_v.weight"), vec![d as u64, kvd as u64], GgmlType::Q4_K, rand_q4k_matrix(&mut rng, kvd, d, 0.12)?);
        tg.tensor(format!("{p}.attn_gate.weight"), vec![d as u64, qd as u64], GgmlType::Q4_K, rand_q4k_matrix(&mut rng, qd, d, 0.12)?);
        tg.tensor(format!("{p}.attn_output.weight"), vec![qd as u64, d as u64], GgmlType::Q4_K, rand_q4k_matrix(&mut rng, d, qd, 0.12)?);
        tg.tensor(format!("{p}.attn_q_norm.weight"), vec![hd as u64], GgmlType::F32, rand_f32_bytes(&mut rng, hd, 1.0, 0.1));
        tg.tensor(format!("{p}.attn_k_norm.weight"), vec![hd as u64], GgmlType::F32, rand_f32_bytes(&mut rng, hd, 1.0, 0.1));
        tg.tensor(format!("{p}.ffn_norm.weight"), vec![d as u64], GgmlType::F32, rand_f32_bytes(&mut rng, d, 1.0, 0.1));
        tg.tensor(format!("{p}.post_ffw_norm.weight"), vec![d as u64], GgmlType::F32, rand_f32_bytes(&mut rng, d, 1.0, 0.1));
        tg.tensor(format!("{p}.ffn_gate.weight"), vec![d as u64, ff as u64], GgmlType::Q4_K, rand_q4k_matrix(&mut rng, ff, d, 0.12)?);
        tg.tensor(format!("{p}.ffn_up.weight"), vec![d as u64, ff as u64], GgmlType::Q4_K, rand_q4k_matrix(&mut rng, ff, d, 0.12)?);
        tg.tensor(format!("{p}.ffn_down.weight"), vec![ff as u64, d as u64], GgmlType::Q4_K, rand_q4k_matrix(&mut rng, d, ff, 0.12)?);
    }
    std::fs::write(target_path, tg.finish())
        .map_err(|e| format!("write synthetic target GGUF: {e}"))?;

    let df_layers = 2usize;
    let conv_k = 2usize;
    let conv_g = 16usize;
    let conv_proj = 2 * conv_k * (d / conv_g);
    let rank = 32usize;
    let top_k = 8usize;
    let target_layers = vec![1u32, 3u32];

    let mut df = MiniGguf::new();
    df.str("general.architecture", "dflash");
    df.u32("dflash.block_count", df_layers as u32);
    df.u32("dflash.embedding_length", d as u32);
    df.u32("dflash.feed_forward_length", ff as u32);
    df.u32("dflash.attention.head_count", nh as u32);
    df.u32("dflash.attention.head_count_kv", nkv as u32);
    df.u32("dflash.attention.key_length", hd as u32);
    df.u32("dflash.attention.value_length", hd as u32);
    df.u32("dflash.context_length", 512);
    df.f32("dflash.attention.layer_norm_rms_epsilon", 1e-5);
    df.f32("dflash.rope.freq_base", 500_000.0);
    df.u32("dflash.attention.sliding_window", 16);
    df.bool_arr("dflash.attention.sliding_window_pattern", vec![true; df_layers]);
    df.bool("dflash.attention.causal", false);
    df.u32("dflash.block_size", 8);
    df.u32("dflash.conv_kernel_size", conv_k as u32);
    df.u32("dflash.conv_group_size", conv_g as u32);
    df.u32("dflash.selector_rank", rank as u32);
    df.u32("dflash.selector_top_k", top_k as u32);
    df.u32_arr("dflash.target_layers", target_layers.clone());
    df.u32("tokenizer.ggml.mask_token_id", 3);

    let fc_in = target_layers.len() * d;
    df.tensor("enc.output_norm.weight", vec![d as u64], GgmlType::F32, rand_f32_bytes(&mut rng, d, 1.0, 0.1));
    df.tensor("output_norm.weight", vec![d as u64], GgmlType::F32, rand_f32_bytes(&mut rng, d, 1.0, 0.1));
    df.tensor("fc.weight", vec![fc_in as u64, d as u64], GgmlType::Q4_0, rand_q4_0_matrix(&mut rng, d, fc_in, 0.12)?);
    df.tensor("selector_hidden.weight", vec![d as u64, rank as u64], GgmlType::Q4_0, rand_q4_0_matrix(&mut rng, rank, d, 0.12)?);
    df.tensor("selector_predecessor.weight", vec![rank as u64, vocab as u64], GgmlType::Q4_0, rand_q4_0_matrix(&mut rng, vocab, rank, 0.12)?);
    df.tensor("selector_successor.weight", vec![rank as u64, vocab as u64], GgmlType::Q4_0, rand_q4_0_matrix(&mut rng, vocab, rank, 0.12)?);

    for il in 0..df_layers {
        let p = format!("blk.{il}");
        df.tensor(format!("{p}.attn_norm.weight"), vec![d as u64], GgmlType::F32, rand_f32_bytes(&mut rng, d, 1.0, 0.1));
        df.tensor(format!("{p}.ffn_norm.weight"), vec![d as u64], GgmlType::F32, rand_f32_bytes(&mut rng, d, 1.0, 0.1));
        df.tensor(format!("{p}.attn_q_norm.weight"), vec![hd as u64], GgmlType::F32, rand_f32_bytes(&mut rng, hd, 1.0, 0.1));
        df.tensor(format!("{p}.attn_k_norm.weight"), vec![hd as u64], GgmlType::F32, rand_f32_bytes(&mut rng, hd, 1.0, 0.1));
        df.tensor(format!("{p}.attn_q.weight"), vec![d as u64, qd as u64], GgmlType::Q4_0, rand_q4_0_matrix(&mut rng, qd, d, 0.12)?);
        df.tensor(format!("{p}.attn_k.weight"), vec![d as u64, kvd as u64], GgmlType::Q4_0, rand_q4_0_matrix(&mut rng, kvd, d, 0.12)?);
        df.tensor(format!("{p}.attn_v.weight"), vec![d as u64, kvd as u64], GgmlType::Q4_0, rand_q4_0_matrix(&mut rng, kvd, d, 0.12)?);
        df.tensor(format!("{p}.attn_output.weight"), vec![qd as u64, d as u64], GgmlType::Q4_0, rand_q4_0_matrix(&mut rng, d, qd, 0.12)?);
        df.tensor(format!("{p}.attn_conv_base"), vec![d as u64, conv_k as u64, 2], GgmlType::F32, rand_f32_bytes(&mut rng, d * conv_k * 2, 0.25, 0.1));
        df.tensor(format!("{p}.attn_conv_proj.weight"), vec![d as u64, conv_proj as u64], GgmlType::Q4_0, rand_q4_0_matrix(&mut rng, conv_proj, d, 0.12)?);
        df.tensor(format!("{p}.ffn_gate.weight"), vec![d as u64, ff as u64], GgmlType::Q4_0, rand_q4_0_matrix(&mut rng, ff, d, 0.12)?);
        df.tensor(format!("{p}.ffn_up.weight"), vec![d as u64, ff as u64], GgmlType::Q4_0, rand_q4_0_matrix(&mut rng, ff, d, 0.12)?);
        df.tensor(format!("{p}.ffn_down.weight"), vec![ff as u64, d as u64], GgmlType::Q4_0, rand_q4_0_matrix(&mut rng, d, ff, 0.12)?);
        df.tensor(format!("{p}.ffn_conv_base"), vec![d as u64, conv_k as u64, 2], GgmlType::F32, rand_f32_bytes(&mut rng, d * conv_k * 2, 0.25, 0.1));
        df.tensor(format!("{p}.ffn_conv_proj.weight"), vec![d as u64, conv_proj as u64], GgmlType::Q4_0, rand_q4_0_matrix(&mut rng, conv_proj, d, 0.12)?);
    }
    std::fs::write(dflash_path, df.finish())
        .map_err(|e| format!("write synthetic DFlash2 GGUF: {e}"))?;

    Ok(())
}

fn test_wave_a12_ptxgen_and_lora(ctx: &CudaContext, stream: &CudaStream) -> Result<(), String> {
    let ptx_gen = MusePtx::load_with_ptxgen(ctx, true)?;
    let ptx_leg = MusePtx::load_with_ptxgen(ctx, false)?;
    if !ptx_gen.ptxgen_active() {
        return Err("MusePtx::load_with_ptxgen(true) did not activate ti-ptxgen".to_string());
    }
    if ptx_leg.ptxgen_active() {
        return Err("MusePtx::load_with_ptxgen(false) unexpectedly activated ti-ptxgen".to_string());
    }

    let mut rng = Lcg::new(1212);
    let k = 512usize;
    let n = 64usize;
    let m_max = 16usize;
    let x_f32: Vec<f32> = (0..m_max * k).map(|_| rng.next_f32(1.0)).collect();
    let d_x = ctx.alloc_bytes(x_f32.len() * 4)?;
    let d_xq8 = ctx.alloc_bytes(m_max * (k / 32) * MUSE_BLOCK_Q8_1_BYTES)?;
    d_x.upload_async(&x_f32, stream)?;
    ptx_leg.quantize_q8_1(d_x.as_device_ptr(), d_xq8.as_device_ptr(), m_max, k, stream)?;

    let w_q4k = synth_quant_matrix(&mut rng, GgmlType::Q4_K, n, k)?;
    let w_q5k = synth_quant_matrix(&mut rng, GgmlType::Q5_K, n, k)?;
    let w_q6k = synth_quant_matrix(&mut rng, GgmlType::Q6_K, n, k)?;
    let mut w_q80 = vec![0u8; n * GgmlType::Q8_0.nbytes(k).map_err(|e| e.to_string())?];
    let q80_rb = GgmlType::Q8_0.nbytes(k).map_err(|e| e.to_string())?;
    for r in 0..n {
        let row: Vec<f32> = (0..k).map(|_| rng.next_f32(0.5)).collect();
        quantize_row_q8_0(&row, &mut w_q80[r * q80_rb..(r + 1) * q80_rb])?;
    }

    let d_wq4k = ctx.alloc_bytes(w_q4k.len())?;
    let d_wq5k = ctx.alloc_bytes(w_q5k.len())?;
    let d_wq6k = ctx.alloc_bytes(w_q6k.len())?;
    let d_wq80 = ctx.alloc_bytes(w_q80.len())?;
    d_wq4k.upload_async(&w_q4k, stream)?;
    d_wq5k.upload_async(&w_q5k, stream)?;
    d_wq6k.upload_async(&w_q6k, stream)?;
    d_wq80.upload_async(&w_q80, stream)?;

    let d_y_gen = ctx.alloc_bytes(m_max * n * 4)?;
    let d_y_leg = ctx.alloc_bytes(m_max * n * 4)?;
    let mut got_gen = vec![0.0f32; m_max * n];
    let mut got_leg = vec![0.0f32; m_max * n];

    ptx_gen.gemv_q4_k_q8_1_m1(d_wq4k.as_device_ptr(), d_xq8.as_device_ptr(), d_y_gen.as_device_ptr(), n, k, stream)?;
    ptx_leg.gemv_q4_k_q8_1_m1(d_wq4k.as_device_ptr(), d_xq8.as_device_ptr(), d_y_leg.as_device_ptr(), n, k, stream)?;
    d_y_gen.download_at_async(0, &mut got_gen[..n], stream)?;
    d_y_leg.download_at_async(0, &mut got_leg[..n], stream)?;
    stream.synchronize()?;
    check_finite("ptxgen_q4k_m1", &got_gen[..n])?;
    if rel_l2(&got_gen[..n], &got_leg[..n]) > 1e-4 {
        return Err(format!("ptxgen q4_k m=1 drift rel_l2={:.3e}", rel_l2(&got_gen[..n], &got_leg[..n])));
    }

    for &m in &[1usize, 2, 4, 6, 8, 16] {
        ptx_gen.ptxgen_gemv_q4_k_q8_1_mt(d_wq4k.as_device_ptr(), d_xq8.as_device_ptr(), d_y_gen.as_device_ptr(), m, n, k, stream)?;
        ptx_leg.gemv_q4_k_q8_1(d_wq4k.as_device_ptr(), d_xq8.as_device_ptr(), d_y_leg.as_device_ptr(), m, n, k, stream)?;
        d_y_gen.download_at_async(0, &mut got_gen[..m * n], stream)?;
        d_y_leg.download_at_async(0, &mut got_leg[..m * n], stream)?;
        stream.synchronize()?;
        if rel_l2(&got_gen[..m * n], &got_leg[..m * n]) > 1e-4 {
            return Err(format!(
                "ptxgen q4_k mt(m={m}) drift rel_l2={:.3e}",
                rel_l2(&got_gen[..m * n], &got_leg[..m * n])
            ));
        }
    }

    ptx_gen.gemv_q5_k_q8_1(d_wq5k.as_device_ptr(), d_xq8.as_device_ptr(), d_y_gen.as_device_ptr(), 1, n, k, stream)?;
    ptx_leg.gemv_q5_k_q8_1(d_wq5k.as_device_ptr(), d_xq8.as_device_ptr(), d_y_leg.as_device_ptr(), 1, n, k, stream)?;
    d_y_gen.download_at_async(0, &mut got_gen[..n], stream)?;
    d_y_leg.download_at_async(0, &mut got_leg[..n], stream)?;
    stream.synchronize()?;
    if rel_l2(&got_gen[..n], &got_leg[..n]) > 1e-4 {
        return Err(format!("ptxgen q5_k m=1 drift rel_l2={:.3e}", rel_l2(&got_gen[..n], &got_leg[..n])));
    }

    ptx_gen.gemv_q6_k_q8_1(d_wq6k.as_device_ptr(), d_xq8.as_device_ptr(), d_y_gen.as_device_ptr(), 1, n, k, stream)?;
    ptx_leg.gemv_q6_k_q8_1(d_wq6k.as_device_ptr(), d_xq8.as_device_ptr(), d_y_leg.as_device_ptr(), 1, n, k, stream)?;
    d_y_gen.download_at_async(0, &mut got_gen[..n], stream)?;
    d_y_leg.download_at_async(0, &mut got_leg[..n], stream)?;
    stream.synchronize()?;
    if rel_l2(&got_gen[..n], &got_leg[..n]) > 1e-4 {
        return Err(format!("ptxgen q6_k m=1 drift rel_l2={:.3e}", rel_l2(&got_gen[..n], &got_leg[..n])));
    }

    ptx_gen.gemv_q8_0_q8_1(d_wq80.as_device_ptr(), d_xq8.as_device_ptr(), d_y_gen.as_device_ptr(), 1, n, k, stream)?;
    ptx_leg.gemv_q8_0_q8_1(d_wq80.as_device_ptr(), d_xq8.as_device_ptr(), d_y_leg.as_device_ptr(), 1, n, k, stream)?;
    d_y_gen.download_at_async(0, &mut got_gen[..n], stream)?;
    d_y_leg.download_at_async(0, &mut got_leg[..n], stream)?;
    stream.synchronize()?;
    if rel_l2(&got_gen[..n], &got_leg[..n]) > 1e-4 {
        return Err(format!("ptxgen q8_0 m=1 drift rel_l2={:.3e}", rel_l2(&got_gen[..n], &got_leg[..n])));
    }

    let nq = 64usize;
    let nk = 32usize;
    let nv = 32usize;
    let ng = 64usize;
    let w_q = synth_quant_matrix(&mut rng, GgmlType::Q4_K, nq, k)?;
    let w_k = synth_quant_matrix(&mut rng, GgmlType::Q4_K, nk, k)?;
    let w_v = synth_quant_matrix(&mut rng, GgmlType::Q4_K, nv, k)?;
    let w_g = synth_quant_matrix(&mut rng, GgmlType::Q4_K, ng, k)?;
    let d_wq = ctx.alloc_bytes(w_q.len())?;
    let d_wk = ctx.alloc_bytes(w_k.len())?;
    let d_wv = ctx.alloc_bytes(w_v.len())?;
    let d_wg = ctx.alloc_bytes(w_g.len())?;
    d_wq.upload_async(&w_q, stream)?;
    d_wk.upload_async(&w_k, stream)?;
    d_wv.upload_async(&w_v, stream)?;
    d_wg.upload_async(&w_g, stream)?;
    let d_yq = ctx.alloc_bytes(m_max * nq * 4)?;
    let d_yk = ctx.alloc_bytes(m_max * nk * 4)?;
    let d_yv = ctx.alloc_bytes(m_max * nv * 4)?;
    let d_yg = ctx.alloc_bytes(m_max * ng * 4)?;
    let d_yref = ctx.alloc_bytes(m_max * nq * 4)?;
    for &(bq, bk, bv, bg) in &[(nq, nk, nv, ng), (35usize, 17usize, 19usize, 33usize)] {
        for &m in &[1usize, 4, 6, 8] {
            ptx_gen.ptxgen_hfused_qkvg_q4_k(
                d_wq.as_device_ptr(),
                d_wk.as_device_ptr(),
                d_wv.as_device_ptr(),
                d_wg.as_device_ptr(),
                d_xq8.as_device_ptr(),
                d_yq.as_device_ptr(),
                d_yk.as_device_ptr(),
                d_yv.as_device_ptr(),
                d_yg.as_device_ptr(),
                bq,
                bk,
                bv,
                bg,
                m,
                k,
                stream,
            )?;
            let branches: [(&str, u64, usize); 4] = [
                ("q", d_wq.as_device_ptr(), bq),
                ("k", d_wk.as_device_ptr(), bk),
                ("v", d_wv.as_device_ptr(), bv),
                ("g", d_wg.as_device_ptr(), bg),
            ];
            for (lbl, wp, bn) in branches {
                ptx_leg.gemv_q4_k_q8_1(wp, d_xq8.as_device_ptr(), d_yref.as_device_ptr(), m, bn, k, stream)?;
                let mut y_got = vec![0.0f32; m * bn];
                let mut y_exp = vec![0.0f32; m * bn];
                let buf_y = match lbl {
                    "q" => &d_yq,
                    "k" => &d_yk,
                    "v" => &d_yv,
                    _ => &d_yg,
                };
                buf_y.download_at_async(0, &mut y_got, stream)?;
                d_yref.download_at_async(0, &mut y_exp, stream)?;
                stream.synchronize()?;
                if rel_l2(&y_got, &y_exp) > 1e-4 {
                    return Err(format!(
                        "ptxgen hfused_qkvg branch={lbl} bn={bn} m={m} drift rel_l2={:.3e}",
                        rel_l2(&y_got, &y_exp)
                    ));
                }
            }
        }
    }

    let d_mid_f32_gen = ctx.alloc_bytes(m_max * nq * 4)?;
    let d_mid_f32_leg = ctx.alloc_bytes(m_max * nq * 4)?;
    let d_mid_q8_gen = ctx.alloc_bytes(m_max * (nq / 32) * MUSE_BLOCK_Q8_1_BYTES)?;
    let d_mid_q8_leg = ctx.alloc_bytes(m_max * (nq / 32) * MUSE_BLOCK_Q8_1_BYTES)?;
    for &m in &[1usize, 4, 6, 8] {
        ptx_gen.ptxgen_gate_up_swiglu_q8_q4_k(
            d_wq.as_device_ptr(),
            d_wg.as_device_ptr(),
            d_xq8.as_device_ptr(),
            d_mid_f32_gen.as_device_ptr(),
            d_mid_q8_gen.as_device_ptr(),
            m,
            nq,
            k,
            stream,
        )?;
        ptx_leg.gemv_q4_k_q8_1(d_wq.as_device_ptr(), d_xq8.as_device_ptr(), d_yq.as_device_ptr(), m, nq, k, stream)?;
        ptx_leg.gemv_q4_k_q8_1(d_wg.as_device_ptr(), d_xq8.as_device_ptr(), d_yg.as_device_ptr(), m, nq, k, stream)?;
        ptx_leg.swiglu_q8_1(
            d_yq.as_device_ptr(),
            d_yg.as_device_ptr(),
            d_mid_f32_leg.as_device_ptr(),
            d_mid_q8_leg.as_device_ptr(),
            m,
            nq,
            stream,
        )?;
        let mut g_f = vec![0.0f32; m * nq];
        let mut l_f = vec![0.0f32; m * nq];
        d_mid_f32_gen.download_at_async(0, &mut g_f, stream)?;
        d_mid_f32_leg.download_at_async(0, &mut l_f, stream)?;
        stream.synchronize()?;
        if rel_l2(&g_f, &l_f) > 5e-4 {
            return Err(format!(
                "ptxgen gate_up_swiglu m={m} rel_l2={:.3e} > 5e-4",
                rel_l2(&g_f, &l_f)
            ));
        }
    }

    for &m in &[1usize, 4, 6, 8, 16] {
        ptx_leg.gemv_q4_k_swiglu_q8_1_mt(
            d_wq.as_device_ptr(),
            d_wg.as_device_ptr(),
            d_xq8.as_device_ptr(),
            d_mid_f32_gen.as_device_ptr(),
            d_mid_q8_gen.as_device_ptr(),
            m,
            nq,
            k,
            stream,
        )?;
        ptx_leg.gemv_q4_k_q8_1(d_wq.as_device_ptr(), d_xq8.as_device_ptr(), d_yq.as_device_ptr(), m, nq, k, stream)?;
        ptx_leg.gemv_q4_k_q8_1(d_wg.as_device_ptr(), d_xq8.as_device_ptr(), d_yg.as_device_ptr(), m, nq, k, stream)?;
        ptx_leg.swiglu_q8_1(
            d_yq.as_device_ptr(),
            d_yg.as_device_ptr(),
            d_mid_f32_leg.as_device_ptr(),
            d_mid_q8_leg.as_device_ptr(),
            m,
            nq,
            stream,
        )?;
        let mut g_f = vec![0.0f32; m * nq];
        let mut l_f = vec![0.0f32; m * nq];
        d_mid_f32_gen.download_at_async(0, &mut g_f, stream)?;
        d_mid_f32_leg.download_at_async(0, &mut l_f, stream)?;
        stream.synchronize()?;
        if rel_l2(&g_f, &l_f) > 5e-4 {
            return Err(format!(
                "legacy fused gemv_q4_k_swiglu_q8_1_mt m={m} rel_l2={:.3e} > 5e-4",
                rel_l2(&g_f, &l_f)
            ));
        }
    }

    let drn_m = 2usize;
    let drn_n = 256usize;
    let drn_eps = 1e-5f32;
    let w_down = synth_quant_matrix(&mut rng, GgmlType::Q4_K, drn_n, k)?;
    let h_init: Vec<f32> = (0..drn_m * drn_n).map(|_| rng.next_f32(1.0)).collect();
    let norm_w: Vec<f32> = (0..drn_n).map(|_| 0.8 + rng.next_f32(0.3)).collect();
    let d_wdown = ctx.alloc_bytes(w_down.len())?;
    let d_h_io = ctx.alloc_bytes(h_init.len() * 4)?;
    let d_nw = ctx.alloc_bytes(norm_w.len() * 4)?;
    let d_drn_f32 = ctx.alloc_bytes(h_init.len() * 4)?;
    let d_drn_q8 = ctx.alloc_bytes(drn_m * (drn_n / 32) * MUSE_BLOCK_Q8_1_BYTES)?;
    let d_down_ref = ctx.alloc_bytes(h_init.len() * 4)?;
    d_wdown.upload_async(&w_down, stream)?;
    d_h_io.upload_async(&h_init, stream)?;
    d_nw.upload_async(&norm_w, stream)?;
    ptx_gen.ptxgen_down_res_norm_q8_q4_k(
        d_wdown.as_device_ptr(),
        d_xq8.as_device_ptr(),
        d_h_io.as_device_ptr(),
        d_nw.as_device_ptr(),
        d_drn_f32.as_device_ptr(),
        d_drn_q8.as_device_ptr(),
        drn_m,
        drn_n,
        k,
        drn_eps,
        stream,
    )?;
    ptx_leg.gemv_q4_k_q8_1(
        d_wdown.as_device_ptr(),
        d_xq8.as_device_ptr(),
        d_down_ref.as_device_ptr(),
        drn_m,
        drn_n,
        k,
        stream,
    )?;
    let mut h_got = vec![0.0f32; drn_m * drn_n];
    let mut out_got = vec![0.0f32; drn_m * drn_n];
    let mut down_leg = vec![0.0f32; drn_m * drn_n];
    d_h_io.download_async(&mut h_got, stream)?;
    d_drn_f32.download_async(&mut out_got, stream)?;
    d_down_ref.download_async(&mut down_leg, stream)?;
    stream.synchronize()?;
    let mut h_ref = vec![0.0f32; drn_m * drn_n];
    let mut out_ref = vec![0.0f32; drn_m * drn_n];
    for r in 0..drn_m {
        for c in 0..drn_n {
            h_ref[r * drn_n + c] = h_init[r * drn_n + c] + down_leg[r * drn_n + c];
        }
        rmsnorm(
            &h_ref[r * drn_n..(r + 1) * drn_n],
            &norm_w,
            drn_eps,
            &mut out_ref[r * drn_n..(r + 1) * drn_n],
        )?;
    }
    if rel_l2(&h_got, &h_ref) > 5e-4 || rel_l2(&out_got, &out_ref) > 5e-4 {
        return Err(format!(
            "ptxgen down_res_norm drift: h={:.3e}, out={:.3e}",
            rel_l2(&h_got, &h_ref),
            rel_l2(&out_got, &out_ref)
        ));
    }

    let mk_layers = 5usize;
    let mk_tiles = 8usize;
    let mk_d = 1024usize;
    let mk_state_init: Vec<f32> = (0..mk_d).map(|i| (i as f32) * 0.25 - 17.5).collect();
    let d_mk_state = ctx.alloc_bytes(mk_d * 4)?;
    let d_mk_ready = ctx.alloc_bytes(mk_tiles * 4)?;
    let d_mk_bar = ctx.alloc_bytes(4)?;
    let d_mk_cred = ctx.alloc_bytes(4)?;
    d_mk_state.upload_async(&mk_state_init, stream)?;
    d_mk_ready.upload_async(&vec![0u32; mk_tiles], stream)?;
    d_mk_bar.upload_async(&[0u32], stream)?;
    d_mk_cred.upload_async(&[0u32], stream)?;
    ptx_gen.ptxgen_dflash2_persistent(
        d_mk_state.as_device_ptr(),
        d_mk_ready.as_device_ptr(),
        d_mk_bar.as_device_ptr(),
        d_mk_cred.as_device_ptr(),
        mk_layers,
        mk_tiles,
        mk_d,
        stream,
    )?;
    let mut mk_state_out = vec![0.0f32; mk_d];
    let mut mk_ready_out = vec![0u32; mk_tiles];
    let mut mk_bar_out = [0u32; 1];
    let mut mk_cred_out = [0u32; 1];
    d_mk_state.download_async(&mut mk_state_out, stream)?;
    d_mk_ready.download_async(&mut mk_ready_out, stream)?;
    d_mk_bar.download_async(&mut mk_bar_out, stream)?;
    d_mk_cred.download_async(&mut mk_cred_out, stream)?;
    stream.synchronize()?;
    for (i, (&a, &b)) in mk_state_out.iter().zip(mk_state_init.iter()).enumerate() {
        if a.to_bits() != b.to_bits() {
            return Err(format!("ptxgen dflash2_persistent state mismatch at {i}"));
        }
    }
    if mk_ready_out.iter().any(|&v| v != mk_layers as u32)
        || mk_bar_out[0] != (mk_layers as u32) * 68
        || mk_cred_out[0] != mk_layers as u32
    {
        return Err(format!(
            "ptxgen dflash2_persistent counters mismatch: ready={mk_ready_out:?} bar={} cred={}",
            mk_bar_out[0], mk_cred_out[0]
        ));
    }

    let lm = 4usize;
    let lk = 512usize;
    let ln = 256usize;
    let lrank = 32usize;
    let lx: Vec<f32> = (0..lm * lk).map(|_| rng.next_f32(1.0)).collect();
    let la_f16: Vec<u16> = (0..lrank * lk).map(|_| f32_to_f16(rng.next_f32(0.25))).collect();
    let lb_f16: Vec<u16> = (0..ln * lrank).map(|_| f32_to_f16(rng.next_f32(0.25))).collect();
    let ly_init: Vec<f32> = (0..lm * ln).map(|_| rng.next_f32(2.0)).collect();
    let zero_scales = [0.0f32; 4];
    let mixed_scales = [0.0f32, 0.625f32, 1.0f32, 0.0f32];

    let mut ly_ref = ly_init.clone();
    for r in 0..lm {
        let sc = mixed_scales[r] as f64;
        if sc == 0.0 {
            continue;
        }
        let mut h = [0.0f64; 32];
        for ri in 0..lrank {
            let mut acc = 0.0f64;
            for c in 0..lk {
                acc += (lx[r * lk + c] as f64) * (f16_to_f32(la_f16[ri * lk + c]) as f64);
            }
            h[ri] = acc;
        }
        for o in 0..ln {
            let mut delta = 0.0f64;
            for ri in 0..lrank {
                delta += h[ri] * (f16_to_f32(lb_f16[o * lrank + ri]) as f64);
            }
            ly_ref[r * ln + o] = ((ly_init[r * ln + o] as f64) + sc * delta) as f32;
        }
    }

    let d_lx = ctx.alloc_bytes(lx.len() * 4)?;
    let d_la = ctx.alloc_bytes(la_f16.len() * 2)?;
    let d_lb = ctx.alloc_bytes(lb_f16.len() * 2)?;
    let d_ly = ctx.alloc_bytes(ly_init.len() * 4)?;
    let d_lsc = ctx.alloc_bytes(lm * 4)?;
    d_lx.upload_async(&lx, stream)?;
    d_la.upload_async(&la_f16, stream)?;
    d_lb.upload_async(&lb_f16, stream)?;

    for (label, ptx_inst) in [("ptxgen", &ptx_gen), ("legacy", &ptx_leg)] {
        d_ly.upload_async(&ly_init, stream)?;
        d_lsc.upload_async(&zero_scales, stream)?;
        ptx_inst.lora_low_rank_add_f16_r32(
            d_lx.as_device_ptr(),
            d_la.as_device_ptr(),
            d_lb.as_device_ptr(),
            d_ly.as_device_ptr(),
            d_lsc.as_device_ptr(),
            lm,
            ln,
            lk,
            lrank,
            0.0,
            stream,
        )?;
        let mut got_zero = vec![0.0f32; lm * ln];
        d_ly.download_async(&mut got_zero, stream)?;
        stream.synchronize()?;
        for (i, (&g, &e)) in got_zero.iter().zip(ly_init.iter()).enumerate() {
            if g.to_bits() != e.to_bits() {
                return Err(format!(
                    "lora r=32 {label} scale=0.0 not bit-exact at {i}: got={g:#x?} exp={e:#x?}",
                    g = g.to_bits(),
                    e = e.to_bits()
                ));
            }
        }

        d_ly.upload_async(&ly_init, stream)?;
        d_lsc.upload_async(&mixed_scales, stream)?;
        ptx_inst.lora_low_rank_add_f16_r32(
            d_lx.as_device_ptr(),
            d_la.as_device_ptr(),
            d_lb.as_device_ptr(),
            d_ly.as_device_ptr(),
            d_lsc.as_device_ptr(),
            lm,
            ln,
            lk,
            lrank,
            0.0,
            stream,
        )?;
        let mut got_mix = vec![0.0f32; lm * ln];
        d_ly.download_async(&mut got_mix, stream)?;
        stream.synchronize()?;
        for r in [0usize, 3] {
            for c in 0..ln {
                let idx = r * ln + c;
                if got_mix[idx].to_bits() != ly_init[idx].to_bits() {
                    return Err(format!(
                        "lora r=32 {label} mixed row={r} scale=0.0 mutated at col={c}"
                    ));
                }
            }
        }
        let err = rel_l2(&got_mix, &ly_ref);
        let ma = max_abs(&got_mix, &ly_ref);
        if err > 1e-4 || ma > 1e-3 {
            return Err(format!(
                "lora r=32 {label} vs pure-f64 mismatch: rel_l2={err:.3e}, max_abs={ma:.3e}"
            ));
        }
    }

    let lm2_max = 16usize;
    let lx2: Vec<f32> = (0..lm2_max * lk).map(|_| rng.next_f32(1.0)).collect();
    let mut ly2_init: Vec<f32> = (0..lm2_max * ln).map(|_| rng.next_f32(2.0)).collect();
    for r in 0..lm2_max {
        ly2_init[r * ln] = -0.0f32;
    }
    let d_lx2 = ctx.alloc_bytes(lx2.len() * 4)?;
    let d_ly2 = ctx.alloc_bytes(ly2_init.len() * 4)?;
    let d_lh2 = ctx.alloc_bytes(lm2_max * lrank * 4)?;
    let d_lsc2 = ctx.alloc_bytes(lm2_max * 4)?;
    d_lx2.upload_async(&lx2, stream)?;

    for &lm2 in &[1usize, 4, 6, 16] {
        let zero_sc2 = vec![0.0f32; lm2];
        let mix_sc2: Vec<f32> = (0..lm2)
            .map(|r| match r % 4 {
                0 => 0.0f32,
                1 => 0.625f32,
                2 => 1.0f32,
                _ => 0.0f32,
            })
            .collect();
        let mut ly2_ref = ly2_init[..lm2 * ln].to_vec();
        for r in 0..lm2 {
            let sc = mix_sc2[r] as f64;
            if sc == 0.0 {
                continue;
            }
            let mut h = [0.0f64; 32];
            for ri in 0..lrank {
                let mut acc = 0.0f64;
                for c in 0..lk {
                    acc += (lx2[r * lk + c] as f64) * (f16_to_f32(la_f16[ri * lk + c]) as f64);
                }
                h[ri] = acc;
            }
            for o in 0..ln {
                let mut delta = 0.0f64;
                for ri in 0..lrank {
                    delta += h[ri] * (f16_to_f32(lb_f16[o * lrank + ri]) as f64);
                }
                ly2_ref[r * ln + o] = ((ly2_init[r * ln + o] as f64) + sc * delta) as f32;
            }
        }
        for (label, ptx_inst) in [("ptxgen", &ptx_gen), ("legacy", &ptx_leg)] {
            d_ly2.upload_at_async(0, &ly2_init[..lm2 * ln], stream)?;
            d_lsc2.upload_at_async(0, &zero_sc2, stream)?;
            ptx_inst.lora_2stage_add_f16_r32(
                d_lx2.as_device_ptr(),
                d_la.as_device_ptr(),
                d_lb.as_device_ptr(),
                d_lh2.as_device_ptr(),
                d_ly2.as_device_ptr(),
                d_lsc2.as_device_ptr(),
                lm2,
                ln,
                lk,
                lrank,
                0.0,
                stream,
            )?;
            let mut got_z = vec![0.0f32; lm2 * ln];
            d_ly2.download_at_async(0, &mut got_z, stream)?;
            stream.synchronize()?;
            for (i, (&g, &e)) in got_z.iter().zip(ly2_init[..lm2 * ln].iter()).enumerate() {
                if g.to_bits() != e.to_bits() {
                    return Err(format!(
                        "lora 2-stage {label} m={lm2} scale=0.0 not bit-exact at {i}"
                    ));
                }
            }

            d_ly2.upload_at_async(0, &ly2_init[..lm2 * ln], stream)?;
            d_lsc2.upload_at_async(0, &mix_sc2, stream)?;
            ptx_inst.lora_2stage_add_f16_r32(
                d_lx2.as_device_ptr(),
                d_la.as_device_ptr(),
                d_lb.as_device_ptr(),
                d_lh2.as_device_ptr(),
                d_ly2.as_device_ptr(),
                d_lsc2.as_device_ptr(),
                lm2,
                ln,
                lk,
                lrank,
                0.0,
                stream,
            )?;
            let mut got_m = vec![0.0f32; lm2 * ln];
            d_ly2.download_at_async(0, &mut got_m, stream)?;
            stream.synchronize()?;
            for r in 0..lm2 {
                if mix_sc2[r] == 0.0 {
                    for c in 0..ln {
                        let idx = r * ln + c;
                        if got_m[idx].to_bits() != ly2_init[idx].to_bits() {
                            return Err(format!(
                                "lora 2-stage {label} m={lm2} row={r} scale=0.0 mutated at col={c}"
                            ));
                        }
                    }
                }
            }
            let err = rel_l2(&got_m, &ly2_ref);
            let ma = max_abs(&got_m, &ly2_ref);
            if err > 1e-4 || ma > 1e-3 {
                return Err(format!(
                    "lora 2-stage {label} m={lm2} vs pure-f64 mismatch: rel_l2={err:.3e}, max_abs={ma:.3e}"
                ));
            }
        }
    }

    let mut stager = PinnedUploadStager::with_total_bytes(ctx, 256 * 1024)?;
    let staged_len = 300 * 1024usize;
    let staged_src: Vec<u8> = (0..staged_len).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
    let d_staged = ctx.alloc_bytes(staged_len)?;
    stager.upload_slice(&d_staged, &staged_src, stream)?;
    stager.drain()?;
    let mut staged_got = vec![0u8; staged_len];
    d_staged.download_async(&mut staged_got, stream)?;
    stream.synchronize()?;
    if staged_got != staged_src {
        return Err("PinnedUploadStager multi-chunk round-trip mismatch".to_string());
    }

    Ok(())
}

pub fn run_gpu_kernel_self_test(device_ordinal: i32) -> Result<(), String> {
    {
        let ctx = CudaContext::new(device_ordinal)?;
        let ptx = MusePtx::load(&ctx)?;
        let stream = ctx.new_stream()?;

        test_norms_rope_act(&ctx, &ptx, &stream)?;
        eprintln!("[self-test] norms + NORM/NEOX RoPE + gate/SwiGLU PASS");

        test_gemv_and_int8_tc(&ctx, &ptx, &stream)?;
        eprintln!("[self-test] Q4_K/Q4_0/Q8_0/Q5_K/Q6_K GEMV(m<=16) + INT8 TC + fused SwiGLU(mt4/8/16) PASS");

        test_gsq_rco_all_11_dtypes(&ctx, &ptx, &stream)?;
        eprintln!("[self-test] all 11 GSQ-RCO dtypes GEMV(m=1..16) + *_to_f16 + cuBLAS F16 TC + BF16 host embd PASS");

        test_gqa_and_head(&ctx, &ptx, &stream)?;
        eprintln!("[self-test] GQA Q8_0/F16 (verify m<=16 split-K=1..16) + softcap + argmax PASS");

        test_dflash2_kernels(&ctx, &ptx, &stream)?;
        eprintln!("[self-test] DFlash-2 conv + topk + Q4_0 selector path PASS");

        test_wave_a12_ptxgen_and_lora(&ctx, &stream)?;
        eprintln!("[self-test] Wave A12 ti-ptxgen (Q4_K/Q5_K/Q6_K/Q8_0 + hfused QKVG + SwiGLU + DownResNorm + DFlash2 persistent) + r=32 LoRA PASS");

        stream.synchronize()?;
    }

    let pid = std::process::id();
    let target_guard = TempPathGuard(std::env::temp_dir().join(format!("ti_muse_st_{pid}_tgt.gguf")));
    let dflash_guard = TempPathGuard(std::env::temp_dir().join(format!("ti_muse_st_{pid}_df2.gguf")));
    write_synthetic_target_and_dflash2(&target_guard.0, &dflash_guard.0)?;

    let prompt = [1i32, 5, 11, 23, 42, 7, 19, 31];
    let max_tokens = 12usize;

    let mut cpu_cfg = MuseRuntimeConfig::default();
    cpu_cfg.max_context = 128;
    cpu_cfg.max_slots = 2;
    cpu_cfg.enable_dflash2 = true;
    cpu_cfg.dflash2_n_max = 7;
    cpu_cfg.deterministic = true;
    let mut cpu_rt =
        MuseRuntime::open_cpu_fallback(&target_guard.0, Some(&dflash_guard.0), cpu_cfg)?;
    let cpu_run = cpu_rt.generate_greedy(&prompt, max_tokens, true)?;
    let cpu_df = cpu_rt.generate_greedy_dflash2(&prompt, max_tokens, 5)?;
    if cpu_df.output_ids != cpu_run.output_ids {
        return Err(format!(
            "CPU DFlash2 lossless mismatch: df={:?} vs base={:?}",
            cpu_df.output_ids, cpu_run.output_ids
        ));
    }
    drop(cpu_rt);

    let (gpu_eager_logits, gpu_eager_ids) = {
        let mut eager_cfg = MuseRuntimeConfig::default();
        eager_cfg.max_context = 128;
        eager_cfg.max_slots = 2;
        eager_cfg.kv_quant = MuseKvQuant::F16;
        eager_cfg.host_stage_token_embd = false;
        eager_cfg.enable_cuda_graphs = false;
        eager_cfg.enable_dflash2 = true;
        eager_cfg.dflash2_n_max = 7;
        eager_cfg.deterministic = true;
        let mut rt = MuseRuntime::open_on_device(
            &target_guard.0,
            Some(&dflash_guard.0),
            eager_cfg,
            4096,
            device_ordinal,
        )?;
        let g_ckpt = rt.generate_greedy(&prompt, 1, true)?;
        let l2 = rel_l2(&g_ckpt.step0_logits, &cpu_run.step0_logits);
        if l2 > 2.5e-2 {
            return Err(format!("E2E GPU-vs-CPU step0 logits rel_l2={l2:.4} > 2.5e-2"));
        }
        let g_run = rt.generate_greedy(&prompt, max_tokens, false)?;
        let g_df = rt.generate_greedy_dflash2(&prompt, max_tokens, 5)?;
        if g_df.output_ids != g_run.output_ids {
            return Err(format!(
                "GPU eager DFlash2 lossless mismatch: df={:?} vs base={:?}",
                g_df.output_ids, g_run.output_ids
            ));
        }
        (g_run.step0_logits, g_run.output_ids)
    };
    eprintln!("[self-test] E2E synthetic GPU-vs-CPU + eager DFlash-2 lossless PASS");

    {
        let mut graph_cfg = MuseRuntimeConfig::default();
        graph_cfg.max_context = 128;
        graph_cfg.max_slots = 2;
        graph_cfg.kv_quant = MuseKvQuant::F16;
        graph_cfg.host_stage_token_embd = false;
        graph_cfg.enable_cuda_graphs = true;
        graph_cfg.enable_dflash2 = true;
        graph_cfg.dflash2_n_max = 7;
        graph_cfg.deterministic = true;
        let mut rt = MuseRuntime::open_on_device(
            &target_guard.0,
            Some(&dflash_guard.0),
            graph_cfg,
            4096,
            device_ordinal,
        )?;
        let g_run = rt.generate_greedy(&prompt, max_tokens, false)?;
        let md = max_abs(&g_run.step0_logits, &gpu_eager_logits);
        if md > 0.0 || g_run.output_ids != gpu_eager_ids {
            return Err(format!(
                "CUDA Graphs vs eager drift: max_abs={md:.3e}, graph_ids={:?}, eager_ids={:?}",
                g_run.output_ids, gpu_eager_ids
            ));
        }
        let g_df = rt.generate_greedy_dflash2(&prompt, max_tokens, 5)?;
        if g_df.output_ids != g_run.output_ids {
            return Err(format!(
                "GPU graphs DFlash2 lossless mismatch: df={:?} vs base={:?}",
                g_df.output_ids, g_run.output_ids
            ));
        }
        if rt.cuda_graph_count() == 0 {
            return Err("expected >= 1 captured CUDA graph in self-test".to_string());
        }
        eprintln!(
            "[self-test] CUDA Graphs bit-exact (max_diff=0.0, graphs={}) + DFlash-2 lossless PASS",
            rt.cuda_graph_count()
        );
    }

    Ok(())
}

pub fn run_cpu_self_test() -> Result<(), String> {
    let pid = std::process::id();
    let target_guard = TempPathGuard(std::env::temp_dir().join(format!("ti_muse_cpu_{pid}_tgt.gguf")));
    let dflash_guard = TempPathGuard(std::env::temp_dir().join(format!("ti_muse_cpu_{pid}_df2.gguf")));
    write_synthetic_target_and_dflash2(&target_guard.0, &dflash_guard.0)?;

    let mut cfg = MuseRuntimeConfig::default();
    cfg.max_context = 128;
    cfg.max_slots = 2;
    cfg.enable_dflash2 = true;
    cfg.dflash2_n_max = 7;
    cfg.deterministic = true;
    let mut rt = MuseRuntime::open_cpu_fallback(&target_guard.0, Some(&dflash_guard.0), cfg)?;
    let prompt = [1i32, 5, 11, 23, 42, 7];
    let base = rt.generate_greedy(&prompt, 8, true)?;
    let df = rt.generate_greedy_dflash2(&prompt, 8, 5)?;
    if df.output_ids != base.output_ids {
        return Err(format!(
            "CPU self-test DFlash2 mismatch: {:?} vs {:?}",
            df.output_ids, base.output_ids
        ));
    }
    eprintln!(
        "[cpu-self-test] synthetic target + DFlash-2 lossless PASS ({} checkpoints, {} tokens)",
        base.checkpoints.len(),
        base.output_ids.len()
    );
    Ok(())
}
