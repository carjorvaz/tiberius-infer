use std::ffi::c_void;

use ti_cuda::cublas::{CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_32F};
use ti_cuda::{CudaContext, CudaStream};
use ti_format::gguf::GgmlType;

use ti_qwen4::quants::{dequantize_row_f32_any, f16_to_f32, f32_to_f16, QK8_1};
use ti_qwen4::runtime::{Kernels, Q8_1_BLOCK_BYTES};

use super::{fill_pseudo_random_bytes, sanitize_fp16_scales};

pub(super) fn verify_arch_kernels(
    ctx: &CudaContext,
    k: &Kernels,
    cublas: &ti_cuda::CublasHandle,
    stream: &CudaStream,
) -> Result<(), String> {
    let n_rows = 32usize;
    let k_cols = 320usize;
    let mut x_host = vec![0.0f32; k_cols];
    for (i, v) in x_host.iter_mut().enumerate() {
        *v = (((i * 23 + 17) % 83) as f32 - 41.0) * 0.03;
    }
    let mut w_bf16 = vec![0u16; n_rows * k_cols];
    let mut w_f32 = vec![0.0f32; n_rows * k_cols];
    for i in 0..n_rows * k_cols {
        let fv = (((i * 31 + 7) % 101) as f32 - 50.0) * 0.02;
        let bits = fv.to_bits() & 0xffff_0000;
        w_bf16[i] = (bits >> 16) as u16;
        w_f32[i] = f32::from_bits(bits);
    }
    let d_x = ctx.alloc_bytes(k_cols * 4)?;
    d_x.upload_async(&x_host, stream)?;
    let d_w = ctx.alloc_bytes(w_bf16.len() * 2)?;
    d_w.upload_async(&w_bf16, stream)?;
    let d_y = ctx.alloc_bytes(n_rows * 4)?;
    {
        let mut wp = d_w.as_device_ptr();
        let mut xp = d_x.as_device_ptr();
        let mut yp = d_y.as_device_ptr();
        let mut mi = 1i32;
        let mut ni = n_rows as i32;
        let mut ki = k_cols as i32;
        let mut p = [
            &mut wp as *mut u64 as *mut c_void,
            &mut xp as *mut u64 as *mut c_void,
            &mut yp as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut ni as *mut i32 as *mut c_void,
            &mut ki as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_gemv_bf16_f32 ABI (4 warps = 4 rows/CTA).
        unsafe { k.gemv_bf16.launch((((n_rows + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, stream, &mut p)? };
    }
    let mut y_gpu = vec![0.0f32; n_rows];
    d_y.download_async(&mut y_gpu, stream)?;
    stream.synchronize()?;
    for r in 0..n_rows {
        let mut ref_v = 0.0f64;
        for c in 0..k_cols {
            ref_v += (w_f32[r * k_cols + c] as f64) * (x_host[c] as f64);
        }
        let err = (y_gpu[r] as f64 - ref_v).abs();
        if err > 1e-3 {
            return Err(format!("BF16 GEMV parity failed row={r} gpu={} ref={ref_v}", y_gpu[r]));
        }
    }

    let d_dim = 256usize;
    let hc = 4usize;
    let hc_dim = d_dim * hc;
    let eps = 1e-6f32;
    let mut res_hc = vec![0.0f32; hc_dim];
    let mut w_norm = vec![0.0f32; hc_dim];
    let mut gate = vec![0.0f32; hc_dim];
    let mut block_out = vec![0.0f32; d_dim];
    let inject = [0.25f32, -0.5f32, 0.75f32, 0.0f32];
    for i in 0..hc_dim {
        res_hc[i] = (((i * 19 + 5) % 71) as f32 - 35.0) * 0.04;
        w_norm[i] = 0.8 + 0.05 * ((i * 7) % 13) as f32;
        gate[i] = (((i * 13 + 3) % 59) as f32 - 29.0) * 0.06;
    }
    for i in 0..d_dim {
        block_out[i] = (((i * 11 + 9) % 47) as f32 - 23.0) * 0.05;
    }
    let d_res = ctx.alloc_bytes(hc_dim * 4)?;
    let d_wn = ctx.alloc_bytes(hc_dim * 4)?;
    let d_xn = ctx.alloc_bytes(hc_dim * 4)?;
    let d_xnq = ctx.alloc_bytes((hc_dim / 32) * Q8_1_BLOCK_BYTES)?;
    let d_gt = ctx.alloc_bytes(hc_dim * 4)?;
    let d_mf = ctx.alloc_bytes(d_dim * 4)?;
    let d_mq = ctx.alloc_bytes((d_dim / 32) * Q8_1_BLOCK_BYTES)?;
    let d_bo = ctx.alloc_bytes(d_dim * 4)?;
    let d_inj = ctx.alloc_bytes(hc * 4)?;
    d_res.upload_async(&res_hc, stream)?;
    d_wn.upload_async(&w_norm, stream)?;
    d_gt.upload_async(&gate, stream)?;
    d_bo.upload_async(&block_out, stream)?;
    d_inj.upload_async(&inject, stream)?;
    {
        let mut r = d_res.as_device_ptr();
        let mut w = d_wn.as_device_ptr();
        let mut yf = d_xn.as_device_ptr();
        let mut yq = d_xnq.as_device_ptr();
        let mut mi = 1i32;
        let mut di = d_dim as i32;
        let mut hci = hc as i32;
        let mut ep = eps;
        let mut p = [
            &mut r as *mut u64 as *mut c_void,
            &mut w as *mut u64 as *mut c_void,
            &mut yf as *mut u64 as *mut c_void,
            &mut yq as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
            &mut hci as *mut i32 as *mut c_void,
            &mut ep as *mut f32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_hc_grouped_rmsnorm_q8_1 ABI.
        unsafe { k.hc_grouped_rmsnorm_q8_1.launch((hc as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)? };
        let mut gp = d_gt.as_device_ptr();
        let mut mf = d_mf.as_device_ptr();
        let mut mq = d_mq.as_device_ptr();
        let mut p2 = [
            &mut yf as *mut u64 as *mut c_void,
            &mut gp as *mut u64 as *mut c_void,
            &mut mf as *mut u64 as *mut c_void,
            &mut mq as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
            &mut hci as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_hc_mix_q8_1 ABI.
        unsafe { k.hc_mix_q8_1.launch((((d_dim / 32 + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, stream, &mut p2)? };
        let mut bo = d_bo.as_device_ptr();
        let mut inj = d_inj.as_device_ptr();
        let mut p3 = [
            &mut r as *mut u64 as *mut c_void,
            &mut bo as *mut u64 as *mut c_void,
            &mut inj as *mut u64 as *mut c_void,
            &mut w as *mut u64 as *mut c_void,
            &mut yf as *mut u64 as *mut c_void,
            &mut yq as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
            &mut hci as *mut i32 as *mut c_void,
            &mut ep as *mut f32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_hc_combine_grouped_rmsnorm_q8_1 ABI.
        unsafe { k.hc_combine_grouped_rmsnorm_q8_1.launch((hc as u32, 1, 1), (256, 1, 1), 0, stream, &mut p3)? };
    }
    let mut mf_gpu = vec![0.0f32; d_dim];
    let mut xn2_gpu = vec![0.0f32; hc_dim];
    d_mf.download_async(&mut mf_gpu, stream)?;
    d_xn.download_async(&mut xn2_gpu, stream)?;
    stream.synchronize()?;
    let mut xn_ref = vec![0.0f64; hc_dim];
    for c in 0..hc {
        let mut ss = 0.0f64;
        for j in 0..d_dim {
            let v = res_hc[c * d_dim + j] as f64;
            ss += v * v;
        }
        let inv = (ss / d_dim as f64 + eps as f64).sqrt().recip();
        for j in 0..d_dim {
            xn_ref[c * d_dim + j] = (res_hc[c * d_dim + j] as f64) * inv * (w_norm[c * d_dim + j] as f64);
        }
    }
    for j in 0..d_dim {
        let mut acc = 0.0f64;
        for c in 0..hc {
            let g = gate[c * d_dim + j] as f64;
            let sig = 1.0 / (1.0 + (-g).exp());
            acc += xn_ref[c * d_dim + j] * sig;
        }
        let ref_m = acc / hc as f64;
        if (mf_gpu[j] as f64 - ref_m).abs() > 1e-4 {
            return Err(format!("HC mix parity failed j={j} gpu={} ref={ref_m}", mf_gpu[j]));
        }
    }
    for c in 0..hc {
        let w_inj = 2.0 / (1.0 + (-(inject[c] as f64)).exp());
        let mut ss = 0.0f64;
        let mut comb = vec![0.0f64; d_dim];
        for j in 0..d_dim {
            let v = res_hc[c * d_dim + j] as f64 + w_inj * block_out[j] as f64;
            comb[j] = v;
            ss += v * v;
        }
        let inv = (ss / d_dim as f64 + eps as f64).sqrt().recip();
        for j in 0..d_dim {
            let ref_x = comb[j] * inv * w_norm[c * d_dim + j] as f64;
            if (xn2_gpu[c * d_dim + j] as f64 - ref_x).abs() > 1e-4 {
                return Err(format!("HC combine_norm parity failed c={c} j={j}"));
            }
        }
    }

    for &m_hc in &[7usize, 8usize] {
        let qfn_d = 2560usize;
        let qfn_hc = 4usize;
        let qfn_hc_dim = qfn_d * qfn_hc;
        let mut xn_mt = vec![0.0f32; m_hc * qfn_hc_dim];
        let mut gt_mt = vec![0.0f32; m_hc * qfn_hc_dim];
        for i in 0..m_hc * qfn_hc_dim {
            xn_mt[i] = (((i * 23 + m_hc * 11 + 5) % 83) as f32 - 41.0) * 0.03;
            gt_mt[i] = (((i * 17 + m_hc * 7 + 3) % 67) as f32 - 33.0) * 0.05;
        }
        let d_xn_mt = ctx.alloc_bytes(xn_mt.len() * 4)?;
        let d_gt_mt = ctx.alloc_bytes(gt_mt.len() * 4)?;
        let d_mf_mt = ctx.alloc_bytes(m_hc * qfn_d * 4)?;
        let d_mq_mt = ctx.alloc_bytes(m_hc * (qfn_d / 32) * Q8_1_BLOCK_BYTES)?;
        d_xn_mt.upload_async(&xn_mt, stream)?;
        d_gt_mt.upload_async(&gt_mt, stream)?;
        {
            let mut xnp = d_xn_mt.as_device_ptr();
            let mut gp = d_gt_mt.as_device_ptr();
            let mut mf = d_mf_mt.as_device_ptr();
            let mut mq = d_mq_mt.as_device_ptr();
            let mut mi = m_hc as i32;
            let mut di = qfn_d as i32;
            let mut hci = qfn_hc as i32;
            let mut p_mt = [
                &mut xnp as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut mf as *mut u64 as *mut c_void,
                &mut mq as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
            ];
            let gx = ((m_hc * (qfn_d / 32) + 3) / 4) as u32;
            // SAFETY: Argument types and grid match k_hc_mix_q8_1 ABI at QFN shape (2560, hc=4).
            unsafe { k.hc_mix_q8_1.launch((gx, 1, 1), (128, 1, 1), 0, stream, &mut p_mt)? };
        }
        let mut mf_mt_gpu = vec![0.0f32; m_hc * qfn_d];
        let mut mq_mt_raw = vec![0u8; m_hc * (qfn_d / 32) * Q8_1_BLOCK_BYTES];
        d_mf_mt.download_async(&mut mf_mt_gpu, stream)?;
        d_mq_mt.download_async(&mut mq_mt_raw, stream)?;
        stream.synchronize()?;
        for t in 0..m_hc {
            let mut ref_row = vec![0.0f64; qfn_d];
            for j in 0..qfn_d {
                let mut acc = 0.0f64;
                for c in 0..qfn_hc {
                    let idx = (t * qfn_hc + c) * qfn_d + j;
                    let sig = 1.0 / (1.0 + (-(gt_mt[idx] as f64)).exp());
                    acc += (xn_mt[idx] as f64) * sig;
                }
                let ref_m = acc / qfn_hc as f64;
                ref_row[j] = ref_m;
                let got = mf_mt_gpu[t * qfn_d + j] as f64;
                if (got - ref_m).abs() > 1e-4 * ref_m.abs().max(1.0) {
                    return Err(format!(
                        "QFN HC mix parity failed M={m_hc} t={t} j={j} gpu={got} ref={ref_m}"
                    ));
                }
            }
            for b in 0..(qfn_d / 32) {
                let blk_off = (t * (qfn_d / 32) + b) * Q8_1_BLOCK_BYTES;
                let dq = f32::from_le_bytes([
                    mq_mt_raw[blk_off],
                    mq_mt_raw[blk_off + 1],
                    mq_mt_raw[blk_off + 2],
                    mq_mt_raw[blk_off + 3],
                ]);
                let mut amax = 0.0f64;
                for lane in 0..32 {
                    amax = amax.max(ref_row[b * 32 + lane].abs());
                }
                let tol = (amax * 0.02).max(1e-3);
                for lane in 0..32 {
                    let qv = mq_mt_raw[blk_off + 8 + lane] as i8 as f64;
                    let recon = qv * (dq as f64);
                    if (recon - ref_row[b * 32 + lane]).abs() > tol {
                        return Err(format!(
                            "QFN HC mix Q8_1 parity failed M={m_hc} t={t} b={b} lane={lane} recon={recon} ref={}",
                            ref_row[b * 32 + lane]
                        ));
                    }
                }
            }
        }
    }

    let m_ple = 12usize;
    let mut ple_kr = vec![0.0f32; m_ple * hc_dim];
    let mut ple_rh = vec![0.0f32; m_ple * hc_dim];
    let mut ple_v = vec![0.0f32; m_ple * d_dim];
    let mut ple_cw = vec![0.0f32; hc_dim * 4];
    for i in 0..m_ple * hc_dim {
        ple_kr[i] = (((i * 17 + 3) % 67) as f32 - 33.0) * 0.03;
        ple_rh[i] = (((i * 13 + 7) % 61) as f32 - 30.0) * 0.03;
    }
    for i in 0..m_ple * d_dim {
        ple_v[i] = (((i * 29 + 11) % 53) as f32 - 26.0) * 0.03;
    }
    for i in 0..hc_dim * 4 {
        ple_cw[i] = (((i * 7 + 5) % 43) as f32 - 21.0) * 0.04;
    }
    let d_pkr = ctx.alloc_bytes(ple_kr.len() * 4)?;
    let d_prh = ctx.alloc_bytes(ple_rh.len() * 4)?;
    let d_pv = ctx.alloc_bytes(ple_v.len() * 4)?;
    let d_pgo = ctx.alloc_bytes(ple_rh.len() * 4)?;
    let d_pno = ctx.alloc_bytes(ple_rh.len() * 4)?;
    let d_pcw = ctx.alloc_bytes(ple_cw.len() * 4)?;
    let d_phs = ctx.alloc_bytes(9 * hc_dim * 4)?;
    d_pkr.upload_async(&ple_kr, stream)?;
    d_prh.upload_async(&ple_rh, stream)?;
    d_pv.upload_async(&ple_v, stream)?;
    d_pcw.upload_async(&ple_cw, stream)?;
    d_phs.memset_zero_async(0, 9 * hc_dim * 4, stream)?;
    {
        let mut kr = d_pkr.as_device_ptr();
        let mut rh = d_prh.as_device_ptr();
        let mut pv = d_pv.as_device_ptr();
        let mut wk = d_wn.as_device_ptr();
        let mut wq = d_wn.as_device_ptr();
        let mut wc = d_wn.as_device_ptr();
        let mut go = d_pgo.as_device_ptr();
        let mut no = d_pno.as_device_ptr();
        let mut mi = m_ple as i32;
        let mut di = d_dim as i32;
        let mut hci = hc as i32;
        let mut ep = eps;
        let mut p1 = [
            &mut kr as *mut u64 as *mut c_void,
            &mut rh as *mut u64 as *mut c_void,
            &mut pv as *mut u64 as *mut c_void,
            &mut wk as *mut u64 as *mut c_void,
            &mut wq as *mut u64 as *mut c_void,
            &mut wc as *mut u64 as *mut c_void,
            &mut go as *mut u64 as *mut c_void,
            &mut no as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
            &mut hci as *mut i32 as *mut c_void,
            &mut ep as *mut f32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_ple_norm_dot_gate ABI.
        unsafe { k.ple_norm_dot_gate.launch(((m_ple * hc) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p1)? };
        let mut cw = d_pcw.as_device_ptr();
        let mut hs = d_phs.as_device_ptr();
        let mut ch = hc_dim as i32;
        let mut p2 = [
            &mut no as *mut u64 as *mut c_void,
            &mut go as *mut u64 as *mut c_void,
            &mut cw as *mut u64 as *mut c_void,
            &mut hs as *mut u64 as *mut c_void,
            &mut rh as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut ch as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_ple_dilated_conv_add ABI.
        unsafe { k.ple_dilated_conv_add.launch((((hc_dim + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p2)? };
    }
    let mut prh_gpu = vec![0.0f32; m_ple * hc_dim];
    d_prh.download_async(&mut prh_gpu, stream)?;
    stream.synchronize()?;
    let mut gated_cpu = vec![0.0f64; m_ple * hc_dim];
    let mut norm_cpu = vec![0.0f64; m_ple * hc_dim];
    for t in 0..m_ple {
        for c in 0..hc {
            let base = (t * hc + c) * d_dim;
            let (mut sk, mut sq) = (0.0f64, 0.0f64);
            for j in 0..d_dim {
                let kv = ple_kr[base + j] as f64;
                let qv = ple_rh[base + j] as f64;
                sk += kv * kv;
                sq += qv * qv;
            }
            let ik = (sk / d_dim as f64 + eps as f64).sqrt().recip();
            let iq = (sq / d_dim as f64 + eps as f64).sqrt().recip();
            let mut dot = 0.0f64;
            for j in 0..d_dim {
                let w = w_norm[c * d_dim + j] as f64;
                dot += (ple_kr[base + j] as f64 * ik * w) * (ple_rh[base + j] as f64 * iq * w);
            }
            let s = dot / (d_dim as f64).sqrt();
            let sgn = if s > 0.0 { 1.0 } else if s < 0.0 { -1.0 } else { 0.0 };
            let g = 1.0 / (1.0 + (-(sgn * s.abs().max(1e-6).sqrt())).exp());
            let mut sg = 0.0f64;
            for j in 0..d_dim {
                let gv = ple_v[t * d_dim + j] as f64 * g;
                gated_cpu[base + j] = gv;
                sg += gv * gv;
            }
            let ig = (sg / d_dim as f64 + eps as f64).sqrt().recip();
            for j in 0..d_dim {
                norm_cpu[base + j] = gated_cpu[base + j] * ig * w_norm[c * d_dim + j] as f64;
            }
        }
    }
    for t in 0..m_ple {
        for ch in 0..hc_dim {
            let x0 = if t >= 9 { norm_cpu[(t - 9) * hc_dim + ch] } else { 0.0 };
            let x1 = if t >= 6 { norm_cpu[(t - 6) * hc_dim + ch] } else { 0.0 };
            let x2 = if t >= 3 { norm_cpu[(t - 3) * hc_dim + ch] } else { 0.0 };
            let x3 = norm_cpu[t * hc_dim + ch];
            let conv = ple_cw[ch * 4] as f64 * x0
                + ple_cw[ch * 4 + 1] as f64 * x1
                + ple_cw[ch * 4 + 2] as f64 * x2
                + ple_cw[ch * 4 + 3] as f64 * x3;
            let silu = conv / (1.0 + (-conv).exp());
            let ref_out = ple_rh[t * hc_dim + ch] as f64 + gated_cpu[t * hc_dim + ch] + silu;
            if (prh_gpu[t * hc_dim + ch] as f64 - ref_out).abs() > 2e-4 {
                return Err(format!("PLE parity failed t={t} ch={ch} gpu={} ref={ref_out}", prh_gpu[t * hc_dim + ch]));
            }
        }
    }

    let m_qsa = 16usize;
    let h_q = 4usize;
    let h_kv = 2usize;
    let hd = 256usize;
    let n_rot = 64usize;
    let theta = 10_000_000.0f32;
    let mut q_full = vec![0.0f32; m_qsa * h_q * 2 * hd];
    let mut k_in = vec![0.0f32; m_qsa * h_kv * hd];
    let mut v_in = vec![0.0f32; m_qsa * h_kv * hd];
    let mut qnw = vec![0.0f32; hd];
    let mut knw = vec![0.0f32; hd];
    for i in 0..q_full.len() { q_full[i] = (((i * 19 + 3) % 73) as f32 - 36.0) * 0.03; }
    for i in 0..k_in.len() { k_in[i] = (((i * 23 + 7) % 67) as f32 - 33.0) * 0.03; }
    for i in 0..v_in.len() { v_in[i] = (((i * 29 + 11) % 61) as f32 - 30.0) * 0.03; }
    for i in 0..hd { qnw[i] = 0.9 + 0.02 * (i % 11) as f32; knw[i] = 1.1 - 0.02 * (i % 9) as f32; }
    let d_qf = ctx.alloc_bytes(q_full.len() * 4)?;
    let d_ki = ctx.alloc_bytes(k_in.len() * 4)?;
    let d_vi = ctx.alloc_bytes(v_in.len() * 4)?;
    let d_qnw = ctx.alloc_bytes(hd * 4)?;
    let d_knw = ctx.alloc_bytes(hd * 4)?;
    let d_qo = ctx.alloc_bytes(m_qsa * h_q * hd * 4)?;
    let d_go = ctx.alloc_bytes(m_qsa * h_q * hd * 4)?;
    let d_kv = ctx.alloc_bytes(m_qsa * h_kv * 2 * 272)?;
    let d_po = ctx.alloc_bytes(h_q * 4 * hd * 4)?;
    let d_pml = ctx.alloc_bytes(h_q * 4 * 2 * 4)?;
    let d_ao = ctx.alloc_bytes(h_q * hd * 4)?;
    d_qf.upload_async(&q_full, stream)?;
    d_ki.upload_async(&k_in, stream)?;
    d_vi.upload_async(&v_in, stream)?;
    d_qnw.upload_async(&qnw, stream)?;
    d_knw.upload_async(&knw, stream)?;
    {
        let mut qf = d_qf.as_device_ptr();
        let mut ki = d_ki.as_device_ptr();
        let mut vi = d_vi.as_device_ptr();
        let mut qn = d_qnw.as_device_ptr();
        let mut kn = d_knw.as_device_ptr();
        let mut qo = d_qo.as_device_ptr();
        let mut go = d_go.as_device_ptr();
        let mut kv = d_kv.as_device_ptr();
        let mut mi = m_qsa as i32;
        let mut sp = 0i32;
        let mut hqi = h_q as i32;
        let mut hkvi = h_kv as i32;
        let mut hdi = hd as i32;
        let mut nr = n_rot as i32;
        let mut th = theta;
        let mut ep = eps;
        let mut neox = 1i32;
        let mut p1 = [
            &mut qf as *mut u64 as *mut c_void,
            &mut ki as *mut u64 as *mut c_void,
            &mut vi as *mut u64 as *mut c_void,
            &mut qn as *mut u64 as *mut c_void,
            &mut kn as *mut u64 as *mut c_void,
            &mut qo as *mut u64 as *mut c_void,
            &mut go as *mut u64 as *mut c_void,
            &mut kv as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut sp as *mut i32 as *mut c_void,
            &mut hqi as *mut i32 as *mut c_void,
            &mut hkvi as *mut i32 as *mut c_void,
            &mut hdi as *mut i32 as *mut c_void,
            &mut nr as *mut i32 as *mut c_void,
            &mut th as *mut f32 as *mut c_void,
            &mut ep as *mut f32 as *mut c_void,
            &mut neox as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_qsa_prep_qkv_write_q8 ABI.
        unsafe { k.qsa_prep_qkv_write_q8.launch(((h_q + h_kv) as u32, m_qsa as u32, 1), (256, 1, 1), 0, stream, &mut p1)? };

        let last_t = m_qsa - 1;
        let mut qlast = qo + (last_t * h_q * hd * 4) as u64;
        let mut glast = go + (last_t * h_q * hd * 4) as u64;
        let mut cp = 0u64;
        let mut po = d_po.as_device_ptr();
        let mut pml = d_pml.as_device_ptr();
        let mut nc = m_qsa as i32;
        let mut ns = 2i32;
        let mut p2 = [
            &mut qlast as *mut u64 as *mut c_void,
            &mut kv as *mut u64 as *mut c_void,
            &mut cp as *mut u64 as *mut c_void,
            &mut po as *mut u64 as *mut c_void,
            &mut pml as *mut u64 as *mut c_void,
            &mut hqi as *mut i32 as *mut c_void,
            &mut hkvi as *mut i32 as *mut c_void,
            &mut nc as *mut i32 as *mut c_void,
            &mut ns as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_qsa_decode_q8_splitk ABI.
        unsafe { k.qsa_decode_q8_splitk.launch((h_q as u32, 2, 1), (256, 1, 1), 0, stream, &mut p2)? };
        let mut ao = d_ao.as_device_ptr();
        let mut oq = 0u64;
        let mut p3 = [
            &mut po as *mut u64 as *mut c_void,
            &mut pml as *mut u64 as *mut c_void,
            &mut glast as *mut u64 as *mut c_void,
            &mut ao as *mut u64 as *mut c_void,
            &mut oq as *mut u64 as *mut c_void,
            &mut hqi as *mut i32 as *mut c_void,
            &mut ns as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_qsa_split_reduce_gate_q8 ABI.
        unsafe { k.qsa_split_reduce_gate_q8.launch((h_q as u32, 1, 1), (256, 1, 1), 0, stream, &mut p3)? };
    }
    let mut ao_gpu = vec![0.0f32; h_q * hd];
    d_ao.download_async(&mut ao_gpu, stream)?;
    stream.synchronize()?;
    let norm_rope = |vec: &[f32], nw: &[f32], pos: usize| -> Vec<f64> {
        let mut ss = 0.0f64;
        for &v in vec { ss += (v as f64) * (v as f64); }
        let inv = (ss / hd as f64 + eps as f64).sqrt().recip();
        let mut tmp = vec![0.0f64; hd];
        for i in 0..hd { tmp[i] = (vec[i] as f64) * inv * (nw[i] as f64); }
        let mut out = tmp.clone();
        let half = n_rot / 2;
        for p in 0..half {
            let freq = (theta as f64).powf(-2.0 * (p as f64) / (n_rot as f64));
            let ang = (pos as f64) * freq;
            let (s, c) = ang.sin_cos();
            out[p] = tmp[p] * c - tmp[p + half] * s;
            out[p + half] = tmp[p] * s + tmp[p + half] * c;
        }
        out
    };
    let mut k_rot_all = vec![Vec::new(); m_qsa * h_kv];
    for t in 0..m_qsa {
        for hkv in 0..h_kv {
            let ks = &k_in[(t * h_kv + hkv) * hd..(t * h_kv + hkv + 1) * hd];
            k_rot_all[t * h_kv + hkv] = norm_rope(ks, &knw, t);
        }
    }
    let last_t = m_qsa - 1;
    let grp = h_q / h_kv;
    for hq in 0..h_q {
        let hkv = hq / grp;
        let qsrc = &q_full[(last_t * h_q + hq) * 2 * hd..];
        let qv = norm_rope(&qsrc[..hd], &qnw, last_t);
        let gv = &qsrc[hd..2 * hd];
        let mut scores = vec![0.0f64; m_qsa];
        let mut mx = f64::NEG_INFINITY;
        for t in 0..m_qsa {
            let mut dot = 0.0f64;
            for i in 0..hd { dot += qv[i] * k_rot_all[t * h_kv + hkv][i]; }
            scores[t] = dot * 0.0625;
            if scores[t] > mx { mx = scores[t]; }
        }
        let mut sum_p = 0.0f64;
        for t in 0..m_qsa { scores[t] = (scores[t] - mx).exp(); sum_p += scores[t]; }
        for i in 0..hd {
            let mut acc = 0.0f64;
            for t in 0..m_qsa {
                acc += (scores[t] / sum_p) * v_in[(t * h_kv + hkv) * hd + i] as f64;
            }
            let sig = 1.0 / (1.0 + (-(gv[i] as f64)).exp());
            let ref_o = acc * sig;
            if (ao_gpu[hq * hd + i] as f64 - ref_o).abs() > 2e-2 {
                return Err(format!("QSA decode parity failed hq={hq} i={i} gpu={} ref={ref_o}", ao_gpu[hq * hd + i]));
            }
        }
    }

    {
        let d_qf16 = ctx.alloc_bytes(m_qsa * h_q * hd * 2)?;
        let n4 = (m_qsa * h_q * hd + 3) / 4;
        let mut s_p = d_qo.as_device_ptr();
        let mut d_p = d_qf16.as_device_ptr();
        let mut n_p = (m_qsa * h_q * hd) as i32;
        let mut pf = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut n_p as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_f32_to_f16 ABI.
        unsafe { k.f32_to_f16.launch((((n4 + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut pf)? };

        let kv_tile = 8usize;
        let d_kt = ctx.alloc_bytes(h_kv * kv_tile * hd * 2)?;
        let d_vt = ctx.alloc_bytes(h_kv * kv_tile * hd * 2)?;
        let d_st = ctx.alloc_bytes(h_q * m_qsa * kv_tile * 4)?;
        let d_pt = ctx.alloc_bytes(h_q * m_qsa * kv_tile * 2)?;
        let d_oa = ctx.alloc_bytes(h_q * m_qsa * hd * 4)?;
        let d_ma = ctx.alloc_bytes(h_q * m_qsa * 4)?;
        let d_la = ctx.alloc_bytes(h_q * m_qsa * 4)?;
        let d_pout = ctx.alloc_bytes(m_qsa * h_q * hd * 4)?;
        d_oa.memset_zero_async(0, h_q * m_qsa * hd * 4, stream)?;
        d_la.memset_zero_async(0, h_q * m_qsa * 4, stream)?;
        let neg = vec![-1e30f32; h_q * m_qsa];
        d_ma.upload_async(&neg, stream)?;

        let q_rot_dim = h_q * hd;
        for ks in (0..m_qsa).step_by(kv_tile) {
            let nt = (m_qsa - ks).min(kv_tile);
            let mut kvp = d_kv.as_device_ptr();
            let mut kf = d_kt.as_device_ptr();
            let mut vf = d_vt.as_device_ptr();
            let mut sc = ks as i32;
            let mut nti = nt as i32;
            let mut hkvi = h_kv as i32;
            let mut p1 = [
                &mut kvp as *mut u64 as *mut c_void,
                &mut kf as *mut u64 as *mut c_void,
                &mut vf as *mut u64 as *mut c_void,
                &mut sc as *mut i32 as *mut c_void,
                &mut nti as *mut i32 as *mut c_void,
                &mut hkvi as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_dequant_kv_tile_f16 ABI.
            unsafe { k.qsa_dequant_kv_tile_f16.launch((nt as u32, h_kv as u32, 1), (256, 1, 1), 0, stream, &mut p1)? };

            for hkv in 0..h_kv {
                let hq0 = hkv * grp;
                cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_T, CUBLAS_OP_N, nt, m_qsa, hd, 0.0625,
                    d_kt.as_device_ptr() + (hkv * nt * hd * 2) as u64, hd, 0,
                    d_qf16.as_device_ptr() + (hq0 * hd * 2) as u64, q_rot_dim, hd as i64,
                    0.0, d_st.as_device_ptr() + (hq0 * m_qsa * nt * 4) as u64, CUDA_R_32F, nt, (m_qsa * nt) as i64, grp, stream,
                )?;
            }
            let mut stp = d_st.as_device_ptr();
            let mut ptp = d_pt.as_device_ptr();
            let mut oap = d_oa.as_device_ptr();
            let mut map = d_ma.as_device_ptr();
            let mut lap = d_la.as_device_ptr();
            let mut aop = 0u64;
            let mut mi = m_qsa as i32;
            let mut hqi = h_q as i32;
            let mut sqp = 0i32;
            let mut skp = ks as i32;
            let mut nki = nt as i32;
            let mut p2 = [
                &mut stp as *mut u64 as *mut c_void,
                &mut ptp as *mut u64 as *mut c_void,
                &mut oap as *mut u64 as *mut c_void,
                &mut map as *mut u64 as *mut c_void,
                &mut lap as *mut u64 as *mut c_void,
                &mut aop as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hqi as *mut i32 as *mut c_void,
                &mut sqp as *mut i32 as *mut c_void,
                &mut skp as *mut i32 as *mut c_void,
                &mut nki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_prefill_softmax_tile ABI.
            unsafe { k.qsa_prefill_softmax_tile.launch((m_qsa as u32, h_q as u32, 1), (256, 1, 1), 0, stream, &mut p2)? };

            for hkv in 0..h_kv {
                let hq0 = hkv * grp;
                cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_N, CUBLAS_OP_N, hd, m_qsa, nt, 1.0,
                    d_vt.as_device_ptr() + (hkv * nt * hd * 2) as u64, hd, 0,
                    d_pt.as_device_ptr() + (hq0 * m_qsa * nt * 2) as u64, nt, (m_qsa * nt) as i64,
                    1.0, d_oa.as_device_ptr() + (hq0 * m_qsa * hd * 4) as u64, CUDA_R_32F, hd, (m_qsa * hd) as i64, grp, stream,
                )?;
            }
        }
        let mut oap = d_oa.as_device_ptr();
        let mut lap = d_la.as_device_ptr();
        let mut gp = d_go.as_device_ptr();
        let mut ofp = d_pout.as_device_ptr();
        let mut mi = m_qsa as i32;
        let mut hqi = h_q as i32;
        let mut p3 = [
            &mut oap as *mut u64 as *mut c_void,
            &mut lap as *mut u64 as *mut c_void,
            &mut gp as *mut u64 as *mut c_void,
            &mut ofp as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut hqi as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_qsa_prefill_finish_gate ABI.
        unsafe { k.qsa_prefill_finish_gate.launch((m_qsa as u32, h_q as u32, 1), (256, 1, 1), 0, stream, &mut p3)? };

        let mut pout = vec![0.0f32; m_qsa * h_q * hd];
        d_pout.download_async(&mut pout, stream)?;
        stream.synchronize()?;
        for hq in 0..h_q {
            for i in 0..hd {
                let a = pout[(last_t * h_q + hq) * hd + i];
                let b = ao_gpu[hq * hd + i];
                if (a - b).abs() > 1e-2 {
                    return Err(format!("QSA prefill vs decode parity failed hq={hq} i={i} prefill={a} decode={b}"));
                }
            }
        }
    }

    verify_arch_kernels_extra(ctx, k, cublas, stream)
}

fn verify_arch_kernels_extra(
    ctx: &CudaContext,
    k: &Kernels,
    cublas: &ti_cuda::CublasHandle,
    stream: &CudaStream,
) -> Result<(), String> {
    let eps = 1e-6f32;
    {
        let n_rows = 32usize;
        let k_cols = 256usize;
        let rb = GgmlType::Q8_0.nbytes(k_cols).map_err(|e| e.to_string())?;
        let mut raw = vec![0u8; n_rows * rb];
        fill_pseudo_random_bytes(0x5050, &mut raw);
        sanitize_fp16_scales(GgmlType::Q8_0, &mut raw, k_cols);
        let n_blks = raw.len() / 34;
        let mut soa = vec![0u8; raw.len()];
        let (qs_all, d_all) = soa.split_at_mut(n_blks * 32);
        for b in 0..n_blks {
            let src = &raw[b * 34..(b + 1) * 34];
            d_all[b * 2..b * 2 + 2].copy_from_slice(&src[0..2]);
            qs_all[b * 32..(b + 1) * 32].copy_from_slice(&src[2..34]);
        }
        let mut x = vec![0.0f32; k_cols];
        for (i, v) in x.iter_mut().enumerate() {
            *v = (((i * 17 + 5) % 89) as f32 - 44.0) * 0.03;
        }
        let d_w = ctx.alloc_bytes(soa.len())?;
        d_w.upload_async(&soa, stream)?;
        let d_x = ctx.alloc_bytes(k_cols * 4)?;
        d_x.upload_async(&x, stream)?;
        let d_xq = ctx.alloc_bytes((k_cols / QK8_1) * Q8_1_BLOCK_BYTES)?;
        let d_y = ctx.alloc_bytes(n_rows * 4)?;
        let d_f16 = ctx.alloc_bytes(n_rows * k_cols * 2)?;
        {
            let mut xp = d_x.as_device_ptr();
            let mut qp = d_xq.as_device_ptr();
            let mut r = 1i32;
            let mut ki = k_cols as i32;
            let mut p0 = [
                &mut xp as *mut u64 as *mut c_void,
                &mut qp as *mut u64 as *mut c_void,
                &mut r as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            let mut wp = d_w.as_device_ptr();
            let mut yp = d_y.as_device_ptr();
            let mut ni = n_rows as i32;
            let mut p1 = [
                &mut wp as *mut u64 as *mut c_void,
                &mut qp as *mut u64 as *mut c_void,
                &mut yp as *mut u64 as *mut c_void,
                &mut r as *mut i32 as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            let mut dp = d_f16.as_device_ptr();
            let mut p2 = [
                &mut wp as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_quantize_q8_1, k_gemv_q8_0_soa_q8_1, k_dequant_q8_0_soa_f16 ABIs.
            unsafe {
                k.quantize_q8_1.launch((2, 1, 1), (128, 1, 1), 0, stream, &mut p0)?;
                k.gemv_q8_0_soa.launch((((n_rows + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p1)?;
                k.dequant_q8_0_soa_f16.launch((((n_blks + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p2)?;
            }
        }
        let mut y_gpu = vec![0.0f32; n_rows];
        let mut f16_gpu = vec![0u16; n_rows * k_cols];
        d_y.download_async(&mut y_gpu, stream)?;
        d_f16.download_async(&mut f16_gpu, stream)?;
        stream.synchronize()?;
        let mut row_f32 = vec![0.0f32; k_cols];
        let (mut en, mut ed) = (0.0f64, 1e-6f64);
        for r in 0..n_rows {
            dequantize_row_f32_any(GgmlType::Q8_0, &raw[r * rb..(r + 1) * rb], &mut row_f32);
            let mut acc = 0.0f64;
            for c in 0..k_cols {
                acc += row_f32[c] as f64 * x[c] as f64;
                let dq = f16_to_f32(f16_gpu[r * k_cols + c]);
                if (dq - row_f32[c]).abs() > 1e-2 * row_f32[c].abs().max(1.0) {
                    return Err(format!("Q8_0 SoA dequant parity failed r={r} c={c} gpu={dq} ref={}", row_f32[c]));
                }
            }
            let diff = y_gpu[r] as f64 - acc;
            en += diff * diff;
            ed += acc * acc;
        }
        if (en / ed).sqrt() > 0.02 {
            return Err(format!("Q8_0 SoA GEMV parity failed rel_err={:.5}", (en / ed).sqrt()));
        }
    }

    {
        let m = 6usize;
        let h_k = 2usize;
        let h_v = 4usize;
        let conv_ch = (2 * h_k + h_v) * 128;
        let mut qkv_in = vec![0.0f32; m * conv_ch];
        let mut conv_w = vec![0.0f32; conv_ch * 4];
        let mut beta_raw = vec![0.0f32; m * h_v];
        let mut alpha_raw = vec![0.0f32; m * h_v];
        let mut dt_bias = vec![0.0f32; h_v];
        let mut ssm_a = vec![0.0f32; h_v];
        let mut z_in = vec![0.0f32; m * h_v * 128];
        let mut ssm_norm = vec![0.0f32; 128];
        for i in 0..qkv_in.len() { qkv_in[i] = (((i * 19 + 3) % 59) as f32 - 29.0) * 0.04; }
        for i in 0..conv_w.len() { conv_w[i] = (((i * 13 + 7) % 41) as f32 - 20.0) * 0.03; }
        for i in 0..m * h_v {
            beta_raw[i] = (((i * 11 + 5) % 31) as f32 - 15.0) * 0.1;
            alpha_raw[i] = (((i * 7 + 3) % 29) as f32 - 14.0) * 0.1;
        }
        for h in 0..h_v { dt_bias[h] = -0.3 + 0.2 * h as f32; ssm_a[h] = -1.5 - 0.5 * h as f32; }
        for i in 0..z_in.len() { z_in[i] = (((i * 23 + 11) % 67) as f32 - 33.0) * 0.05; }
        for i in 0..128 { ssm_norm[i] = 0.8 + 0.03 * (i % 13) as f32; }

        let d_qi = ctx.alloc_bytes(qkv_in.len() * 4)?;
        let d_cw = ctx.alloc_bytes(conv_w.len() * 4)?;
        let d_cs = ctx.alloc_bytes(3 * conv_ch * 4)?;
        let d_qo = ctx.alloc_bytes(qkv_in.len() * 4)?;
        let d_br = ctx.alloc_bytes(beta_raw.len() * 4)?;
        let d_ar = ctx.alloc_bytes(alpha_raw.len() * 4)?;
        let d_db = ctx.alloc_bytes(dt_bias.len() * 4)?;
        let d_sa = ctx.alloc_bytes(ssm_a.len() * 4)?;
        let d_bo = ctx.alloc_bytes(beta_raw.len() * 4)?;
        let d_go = ctx.alloc_bytes(alpha_raw.len() * 4)?;
        let d_z = ctx.alloc_bytes(z_in.len() * 4)?;
        let d_sn = ctx.alloc_bytes(128 * 4)?;
        let d_gn = ctx.alloc_bytes(z_in.len() * 4)?;
        let d_gnq = ctx.alloc_bytes((z_in.len() / 32) * Q8_1_BLOCK_BYTES)?;
        d_qi.upload_async(&qkv_in, stream)?;
        d_cw.upload_async(&conv_w, stream)?;
        d_cs.memset_zero_async(0, 3 * conv_ch * 4, stream)?;
        d_br.upload_async(&beta_raw, stream)?;
        d_ar.upload_async(&alpha_raw, stream)?;
        d_db.upload_async(&dt_bias, stream)?;
        d_sa.upload_async(&ssm_a, stream)?;
        d_z.upload_async(&z_in, stream)?;
        d_sn.upload_async(&ssm_norm, stream)?;
        {
            let mut qi = d_qi.as_device_ptr();
            let mut cw = d_cw.as_device_ptr();
            let mut cs = d_cs.as_device_ptr();
            let mut qo = d_qo.as_device_ptr();
            let mut mi = m as i32;
            let mut cc = conv_ch as i32;
            let mut p1 = [
                &mut qi as *mut u64 as *mut c_void,
                &mut cw as *mut u64 as *mut c_void,
                &mut cs as *mut u64 as *mut c_void,
                &mut qo as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
            ];
            let mut br = d_br.as_device_ptr();
            let mut ar = d_ar.as_device_ptr();
            let mut db = d_db.as_device_ptr();
            let mut sa = d_sa.as_device_ptr();
            let mut bo = d_bo.as_device_ptr();
            let mut go = d_go.as_device_ptr();
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut ep = eps;
            let mut p2 = [
                &mut qo as *mut u64 as *mut c_void,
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
            let mut oi = d_z.as_device_ptr();
            let mut zi = d_z.as_device_ptr();
            let mut sn = d_sn.as_device_ptr();
            let mut yf = d_gn.as_device_ptr();
            let mut yq = d_gnq.as_device_ptr();
            let mut gsilu = 0i32;
            let mut p3 = [
                &mut oi as *mut u64 as *mut c_void,
                &mut zi as *mut u64 as *mut c_void,
                &mut sn as *mut u64 as *mut c_void,
                &mut yf as *mut u64 as *mut c_void,
                &mut yq as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut ep as *mut f32 as *mut c_void,
                &mut gsilu as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_{conv1d_silu,l2norm_qk_and_gates,gated_rmsnorm_q8_1} ABIs.
            unsafe {
                k.gdn_conv1d_silu.launch((((conv_ch + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p1)?;
                k.gdn_l2norm_qk_and_gates.launch(((2 * h_k + 1) as u32, m as u32, 1), (128, 1, 1), 0, stream, &mut p2)?;
                k.gdn_gated_rmsnorm_q8_1.launch(((m * h_v) as u32, 1, 1), (128, 1, 1), 0, stream, &mut p3)?;
            }
        }
        let mut qo_gpu = vec![0.0f32; m * conv_ch];
        let mut bo_gpu = vec![0.0f32; m * h_v];
        let mut go_gpu = vec![0.0f32; m * h_v];
        let mut gn_gpu = vec![0.0f32; m * h_v * 128];
        d_qo.download_async(&mut qo_gpu, stream)?;
        d_bo.download_async(&mut bo_gpu, stream)?;
        d_go.download_async(&mut go_gpu, stream)?;
        d_gn.download_async(&mut gn_gpu, stream)?;
        stream.synchronize()?;

        let mut qo_ref = vec![0.0f64; m * conv_ch];
        for ch in 0..conv_ch {
            let (mut s0, mut s1, mut s2) = (0.0f64, 0.0f64, 0.0f64);
            let w0 = conv_w[ch * 4] as f64;
            let w1 = conv_w[ch * 4 + 1] as f64;
            let w2 = conv_w[ch * 4 + 2] as f64;
            let w3 = conv_w[ch * 4 + 3] as f64;
            for t in 0..m {
                let x = qkv_in[t * conv_ch + ch] as f64;
                let c = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
                qo_ref[t * conv_ch + ch] = c / (1.0 + (-c).exp());
                s0 = s1;
                s1 = s2;
                s2 = x;
            }
        }
        for t in 0..m {
            for item in 0..2 * h_k {
                let base = t * conv_ch + item * 128;
                let mut ss = 0.0f64;
                for j in 0..128 { ss += qo_ref[base + j] * qo_ref[base + j]; }
                let inv = (ss + eps as f64).sqrt().recip();
                for j in 0..128 { qo_ref[base + j] *= inv; }
            }
            for hv in 0..h_v {
                let idx = t * h_v + hv;
                let b_ref = 1.0 / (1.0 + (-(beta_raw[idx] as f64)).exp());
                let a = alpha_raw[idx] as f64 + dt_bias[hv] as f64;
                let sp = if a > 20.0 { a } else { (1.0 + a.exp()).ln() };
                let g_ref = sp * ssm_a[hv] as f64;
                if (bo_gpu[idx] as f64 - b_ref).abs() > 1e-4 || (go_gpu[idx] as f64 - g_ref).abs() > 1e-4 {
                    return Err(format!("GDN gates parity failed idx={idx}"));
                }
            }
        }
        for i in 0..m * conv_ch {
            if (qo_gpu[i] as f64 - qo_ref[i]).abs() > 2e-4 {
                return Err(format!("GDN conv1d+l2norm parity failed i={i} gpu={} ref={}", qo_gpu[i], qo_ref[i]));
            }
        }
        for th in 0..m * h_v {
            let mut ss = 0.0f64;
            for j in 0..128 { let v = z_in[th * 128 + j] as f64; ss += v * v; }
            let inv = (ss / 128.0 + eps as f64).sqrt().recip();
            for j in 0..128 {
                let v = z_in[th * 128 + j] as f64;
                let sig = 1.0 / (1.0 + (-v).exp());
                let r = v * inv * ssm_norm[j] as f64 * sig;
                if (gn_gpu[th * 128 + j] as f64 - r).abs() > 2e-4 {
                    return Err(format!("GDN gated_rmsnorm parity failed th={th} j={j}"));
                }
            }
        }
    }

    {
        let m = 4usize;
        let d_dim = 256usize;
        let e_cnt = 512usize;
        let k_top = 10usize;
        let mut logits = vec![0.0f32; m * e_cnt];
        for t in 0..m {
            for e in 0..e_cnt {
                logits[t * e_cnt + e] = (((t * 131 + e * 37 + 17) % 1009) as f32 - 504.0) * 0.015;
            }
        }
        let d_lg = ctx.alloc_bytes(logits.len() * 4)?;
        let d_ids = ctx.alloc_bytes(m * k_top * 4)?;
        let d_wts = ctx.alloc_bytes(m * k_top * 4)?;
        d_lg.upload_async(&logits, stream)?;
        {
            let mut lp = d_lg.as_device_ptr();
            let mut ip = d_ids.as_device_ptr();
            let mut wp = d_wts.as_device_ptr();
            let mut mi = m as i32;
            let mut ei = e_cnt as i32;
            let mut ki = k_top as i32;
            let mut p = [
                &mut lp as *mut u64 as *mut c_void,
                &mut ip as *mut u64 as *mut c_void,
                &mut wp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ei as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_moe_route_softmax_topk ABI.
            unsafe { k.moe_route_softmax_topk.launch((m as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)? };
        }
        let mut ids_gpu = vec![0i32; m * k_top];
        let mut wts_gpu = vec![0.0f32; m * k_top];
        d_ids.download_async(&mut ids_gpu, stream)?;
        d_wts.download_async(&mut wts_gpu, stream)?;
        stream.synchronize()?;
        for t in 0..m {
            let row = &logits[t * e_cnt..(t + 1) * e_cnt];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let mut probs: Vec<(usize, f64)> = row.iter().enumerate().map(|(e, &v)| (e, (v as f64 - mx).exp())).collect();
            let s: f64 = probs.iter().map(|&(_, v)| v).sum();
            for p in &mut probs { p.1 /= s; }
            probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let wsum: f64 = probs[..k_top].iter().map(|&(_, v)| v).sum();
            for ki in 0..k_top {
                if ids_gpu[t * k_top + ki] as usize != probs[ki].0 {
                    return Err(format!("MoE route topk id mismatch t={t} k={ki}"));
                }
                let wr = probs[ki].1 / wsum;
                if (wts_gpu[t * k_top + ki] as f64 - wr).abs() > 1e-4 {
                    return Err(format!("MoE route topk wt mismatch t={t} k={ki}"));
                }
            }
        }

        let mut src_f32 = vec![0.0f32; m * d_dim];
        let mut dst_acc = vec![0.0f32; m * d_dim];
        for i in 0..m * d_dim {
            src_f32[i] = (((i * 17 + 3) % 79) as f32 - 39.0) * 0.04;
            dst_acc[i] = (((i * 29 + 11) % 61) as f32 - 30.0) * 0.02;
        }
        let g_ids = [2i32, 0i32, 3i32];
        let g_wts = [0.4f32, 0.25f32, 0.35f32];
        let d_src = ctx.alloc_bytes(m * d_dim * 4)?;
        let d_gid = ctx.alloc_bytes(g_ids.len() * 4)?;
        let d_gwt = ctx.alloc_bytes(g_wts.len() * 4)?;
        let d_gf16 = ctx.alloc_bytes(g_ids.len() * d_dim * 2)?;
        let d_dn = ctx.alloc_bytes(g_ids.len() * d_dim * 4)?;
        let d_acc = ctx.alloc_bytes(m * d_dim * 4)?;
        d_src.upload_async(&src_f32, stream)?;
        d_gid.upload_async(&g_ids, stream)?;
        d_gwt.upload_async(&g_wts, stream)?;
        d_acc.upload_async(&dst_acc, stream)?;
        let mut dn_vals = vec![0.0f32; g_ids.len() * d_dim];
        for i in 0..dn_vals.len() { dn_vals[i] = (((i * 13 + 7) % 53) as f32 - 26.0) * 0.05; }
        d_dn.upload_async(&dn_vals, stream)?;
        {
            let mut sp = d_src.as_device_ptr();
            let mut ip = d_gid.as_device_ptr();
            let mut fp = d_gf16.as_device_ptr();
            let mut mi = g_ids.len() as i32;
            let mut di = d_dim as i32;
            let mut p1 = [
                &mut sp as *mut u64 as *mut c_void,
                &mut ip as *mut u64 as *mut c_void,
                &mut fp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
            ];
            let mut dp = d_dn.as_device_ptr();
            let mut wp = d_gwt.as_device_ptr();
            let mut ap = d_acc.as_device_ptr();
            let mut p2 = [
                &mut dp as *mut u64 as *mut c_void,
                &mut ip as *mut u64 as *mut c_void,
                &mut wp as *mut u64 as *mut c_void,
                &mut ap as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
            ];
            let gx = (((g_ids.len() * (d_dim / 4)) + 255) / 256) as u32;
            // SAFETY: Argument types match k_gather_rows_f32_to_f16 and k_scatter_add_rows_f32 ABIs.
            unsafe {
                k.gather_rows_f32_to_f16.launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut p1)?;
                k.scatter_add_rows_f32.launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut p2)?;
            }
        }
        let mut gf16_gpu = vec![0u16; g_ids.len() * d_dim];
        let mut acc_gpu = vec![0.0f32; m * d_dim];
        d_gf16.download_async(&mut gf16_gpu, stream)?;
        d_acc.download_async(&mut acc_gpu, stream)?;
        stream.synchronize()?;
        let mut acc_ref = dst_acc.clone();
        for (r, &t) in g_ids.iter().enumerate() {
            let tu = t as usize;
            for j in 0..d_dim {
                let got = f16_to_f32(gf16_gpu[r * d_dim + j]);
                let exp = f16_to_f32(f32_to_f16(src_f32[tu * d_dim + j]));
                if (got - exp).abs() > 1e-4 {
                    return Err(format!("gather_rows_f32_to_f16 mismatch r={r} j={j}"));
                }
                acc_ref[tu * d_dim + j] += dn_vals[r * d_dim + j] * g_wts[r];
            }
        }
        for i in 0..m * d_dim {
            if (acc_gpu[i] - acc_ref[i]).abs() > 1e-4 {
                return Err(format!("scatter_add_rows_f32 mismatch i={i} gpu={} ref={}", acc_gpu[i], acc_ref[i]));
            }
        }
    }

    {
        let m_idx = 12usize;
        let n_rot = 64usize;
        let theta = 10_000_000.0f32;
        let mut qi_raw = vec![0.0f32; m_idx * 512];
        let mut ki_raw = vec![0.0f32; m_idx * 128];
        let mut iqn = vec![0.0f32; 128];
        let mut ikn = vec![0.0f32; 128];
        for i in 0..qi_raw.len() { qi_raw[i] = (((i * 23 + 5) % 67) as f32 - 33.0) * 0.04; }
        for i in 0..ki_raw.len() { ki_raw[i] = (((i * 19 + 11) % 61) as f32 - 30.0) * 0.04; }
        for i in 0..128 { iqn[i] = 0.85 + 0.02 * (i % 13) as f32; ikn[i] = 1.05 - 0.015 * (i % 11) as f32; }
        let d_qir = ctx.alloc_bytes(qi_raw.len() * 4)?;
        let d_kir = ctx.alloc_bytes(ki_raw.len() * 4)?;
        let d_iqn = ctx.alloc_bytes(128 * 4)?;
        let d_ikn = ctx.alloc_bytes(128 * 4)?;
        let d_ring = ctx.alloc_bytes(4 * 128 * 4)?;
        let d_pool = ctx.alloc_bytes((m_idx / 4) * 128 * 2)?;
        let d_qio = ctx.alloc_bytes(qi_raw.len() * 4)?;
        let d_sc = ctx.alloc_bytes((m_idx / 4) * 4)?;
        d_qir.upload_async(&qi_raw, stream)?;
        d_kir.upload_async(&ki_raw, stream)?;
        d_iqn.upload_async(&iqn, stream)?;
        d_ikn.upload_async(&ikn, stream)?;
        d_ring.memset_zero_async(0, 4 * 128 * 4, stream)?;
        {
            let mut qir = d_qir.as_device_ptr();
            let mut kir = d_kir.as_device_ptr();
            let mut qn = d_iqn.as_device_ptr();
            let mut kn = d_ikn.as_device_ptr();
            let mut rg = d_ring.as_device_ptr();
            let mut pl = d_pool.as_device_ptr();
            let mut qo = d_qio.as_device_ptr();
            let mut mi = m_idx as i32;
            let mut sp = 0i32;
            let mut nr = n_rot as i32;
            let mut th = theta;
            let mut ep = eps;
            let mut neox = 1i32;
            let mut p1 = [
                &mut qir as *mut u64 as *mut c_void,
                &mut kir as *mut u64 as *mut c_void,
                &mut qn as *mut u64 as *mut c_void,
                &mut kn as *mut u64 as *mut c_void,
                &mut rg as *mut u64 as *mut c_void,
                &mut pl as *mut u64 as *mut c_void,
                &mut qo as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut sp as *mut i32 as *mut c_void,
                &mut nr as *mut i32 as *mut c_void,
                &mut th as *mut f32 as *mut c_void,
                &mut ep as *mut f32 as *mut c_void,
                &mut neox as *mut i32 as *mut c_void,
            ];
            let mut qlast = qo + ((m_idx - 1) * 512 * 4) as u64;
            let mut sc = d_sc.as_device_ptr();
            let mut nb = (m_idx / 4) as i32;
            let mut qp = (m_idx - 1) as i32;
            let mut p2 = [
                &mut qlast as *mut u64 as *mut c_void,
                &mut pl as *mut u64 as *mut c_void,
                &mut sc as *mut u64 as *mut c_void,
                &mut nb as *mut i32 as *mut c_void,
                &mut qp as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_prep_q_and_pool_k and k_qsa_idx_score_blocks ABIs.
            unsafe {
                k.qsa_idx_prep_q_and_pool_k.launch((5, m_idx as u32, 1), (128, 1, 1), 0, stream, &mut p1)?;
                k.qsa_idx_score_blocks.launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p2)?;
            }
        }
        let mut sc_gpu = vec![0.0f32; m_idx / 4];
        d_sc.download_async(&mut sc_gpu, stream)?;
        stream.synchronize()?;
        let norm_rope128 = |v: &[f64], nw: &[f32], pos: usize| -> Vec<f64> {
            let ss: f64 = v.iter().map(|&x| x * x).sum();
            let inv = (ss / 128.0 + eps as f64).sqrt().recip();
            let mut tmp = vec![0.0f64; 128];
            for i in 0..128 { tmp[i] = v[i] * inv * nw[i] as f64; }
            let mut out = tmp.clone();
            let half = n_rot / 2;
            for p in 0..half {
                let freq = (theta as f64).powf(-2.0 * p as f64 / n_rot as f64);
                let (s, c) = ((pos as f64) * freq).sin_cos();
                out[p] = tmp[p] * c - tmp[p + half] * s;
                out[p + half] = tmp[p] * s + tmp[p + half] * c;
            }
            out
        };
        let mut q_heads = Vec::with_capacity(4);
        for h in 0..4 {
            let v: Vec<f64> = qi_raw[(m_idx - 1) * 512 + h * 128..(m_idx - 1) * 512 + (h + 1) * 128]
                .iter().map(|&x| x as f64).collect();
            q_heads.push(norm_rope128(&v, &iqn, m_idx - 1));
        }
        for b in 0..m_idx / 4 {
            let mut mean_k = vec![0.0f64; 128];
            for s in 0..4 {
                for j in 0..128 { mean_k[j] += 0.25 * ki_raw[(b * 4 + s) * 128 + j] as f64; }
            }
            let kp = norm_rope128(&mean_k, &ikn, b * 4);
            let mut ref_sc = 0.0f64;
            for qh in &q_heads {
                let d: f64 = qh.iter().zip(kp.iter()).map(|(&a, &b)| a * b).sum();
                if d > 0.0 { ref_sc += d; }
            }
            if (sc_gpu[b] as f64 - ref_sc).abs() > 2e-2 * ref_sc.abs().max(1.0) {
                return Err(format!("QSA idx score_blocks mismatch b={b} gpu={} ref={ref_sc}", sc_gpu[b]));
            }
        }

        let n_kv = 5003usize;
        let q_pos = n_kv - 1;
        let n_blocks = n_kv / 4;
        let k_blk = 512usize;
        let mut scores = vec![0.0f32; n_blocks];
        for b in 0..n_blocks {
            scores[b] = (((b * 7919 + 104729) % 10007) as f32) * 0.001;
        }
        let d_sa = ctx.alloc_bytes(n_blocks * 4)?;
        let d_sb = ctx.alloc_bytes(n_blocks * 4)?;
        let d_ia = ctx.alloc_bytes(n_blocks * 4)?;
        let d_ib = ctx.alloc_bytes(n_blocks * 4)?;
        let d_cells = ctx.alloc_bytes((k_blk * 4 + 3) * 4)?;
        d_sa.upload_async(&scores, stream)?;
        {
            let n_segs = (n_blocks + 1023) / 1024;
            let mut isc = d_sa.as_device_ptr();
            let mut iid = 0u64;
            let mut osc = d_sb.as_device_ptr();
            let mut oid = d_ib.as_device_ptr();
            let mut ni = n_blocks as i32;
            let mut kpc = k_blk as i32;
            let mut p1 = [
                &mut isc as *mut u64 as *mut c_void,
                &mut iid as *mut u64 as *mut c_void,
                &mut osc as *mut u64 as *mut c_void,
                &mut oid as *mut u64 as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
                &mut kpc as *mut i32 as *mut c_void,
            ];
            let mut ni2 = (n_segs * k_blk) as i32;
            let mut oc = d_cells.as_device_ptr();
            let mut qp = q_pos as i32;
            let mut p2 = [
                &mut osc as *mut u64 as *mut c_void,
                &mut oid as *mut u64 as *mut c_void,
                &mut oc as *mut u64 as *mut c_void,
                &mut ni2 as *mut i32 as *mut c_void,
                &mut kpc as *mut i32 as *mut c_void,
                &mut qp as *mut i32 as *mut c_void,
            ];
            let _ = d_ia.as_device_ptr();
            // SAFETY: Argument types match k_qsa_idx_topk_pass1 and k_qsa_idx_topk_expand ABIs.
            unsafe {
                k.qsa_idx_topk_pass1.launch((n_segs as u32, 1, 1), (256, 1, 1), 0, stream, &mut p1)?;
                k.qsa_idx_topk_expand.launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p2)?;
            }
        }
        let mut cells_gpu = vec![0i32; k_blk * 4 + 3];
        d_cells.download_async(&mut cells_gpu, stream)?;
        stream.synchronize()?;
        let mut ref_blks: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
        ref_blks.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for i in 0..k_blk {
            let b = ref_blks[i].0 as i32;
            for j in 0..4 {
                if cells_gpu[i * 4 + j] != b * 4 + j as i32 {
                    return Err(format!("QSA idx topk mismatch i={i} j={j} got={} exp={}", cells_gpu[i * 4 + j], b * 4 + j as i32));
                }
            }
        }
        if cells_gpu[k_blk * 4] != 5000 || cells_gpu[k_blk * 4 + 1] != 5001 || cells_gpu[k_blk * 4 + 2] != 5002 {
            return Err(format!("QSA idx tail cells mismatch: {:?}", &cells_gpu[k_blk * 4..]));
        }
    }

    {
        for &(n_rows, k_cols, m_batch) in &[
            (320usize, 256usize, 1usize),
            (48usize, 260usize, 3usize),
            (320usize, 10_240usize, 7usize),
            (320usize, 10_240usize, 8usize),
            (4usize, 10_240usize, 7usize),
            (4usize, 10_240usize, 8usize),
            (10_240usize, 320usize, 7usize),
            (10_240usize, 320usize, 8usize),
        ] {
            let mut w_bf16 = vec![0u16; n_rows * k_cols];
            let mut x_f32 = vec![0.0f32; m_batch * k_cols];
            for (i, w) in w_bf16.iter_mut().enumerate() {
                let v = (((i * 29 + 7) % 97) as f32 - 48.0) * 0.025;
                *w = (v.to_bits() >> 16) as u16;
            }
            for (i, v) in x_f32.iter_mut().enumerate() {
                *v = (((i * 19 + 3) % 73) as f32 - 36.0) * 0.03;
            }
            let d_w = ctx.alloc_bytes(w_bf16.len() * 2)?;
            let d_x = ctx.alloc_bytes(x_f32.len() * 4)?;
            let d_y = ctx.alloc_bytes(m_batch * n_rows * 4)?;
            d_w.upload_async(&w_bf16, stream)?;
            d_x.upload_async(&x_f32, stream)?;
            {
                let mut wp = d_w.as_device_ptr();
                let mut xp = d_x.as_device_ptr();
                let mut yp = d_y.as_device_ptr();
                let mut mi = m_batch as i32;
                let mut ni = n_rows as i32;
                let mut ki = k_cols as i32;
                let mut p = [
                    &mut wp as *mut u64 as *mut c_void,
                    &mut xp as *mut u64 as *mut c_void,
                    &mut yp as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                let gx = ((n_rows + 3) / 4) as u32;
                // SAFETY: Argument types and grid match k_gemv_bf16_f32 ABI (4 warps = 4 rows/CTA).
                unsafe { k.gemv_bf16.launch((gx, 1, 1), (128, 1, 1), 0, stream, &mut p)? };
            }
            let mut y_gpu = vec![0.0f32; m_batch * n_rows];
            d_y.download_async(&mut y_gpu, stream)?;
            stream.synchronize()?;
            for t in 0..m_batch {
                for r in 0..n_rows {
                    let mut acc = 0.0f64;
                    for c in 0..k_cols {
                        let wv = f32::from_bits((w_bf16[r * k_cols + c] as u32) << 16) as f64;
                        acc += wv * x_f32[t * k_cols + c] as f64;
                    }
                    let got = y_gpu[t * n_rows + r] as f64;
                    if (got - acc).abs() > 1e-3 * acc.abs().max(1.0) {
                        return Err(format!("BF16 GEMV parity failed N={n_rows} K={k_cols} M={m_batch} t={t} r={r} gpu={got} ref={acc}"));
                    }
                }
            }
        }

        let n_sw = 643usize;
        let mut g_in = vec![0.0f32; n_sw];
        let mut u_in = vec![0.0f32; n_sw];
        for i in 0..n_sw {
            g_in[i] = (((i * 31 + 5) % 83) as f32 - 41.0) * 0.08;
            u_in[i] = (((i * 17 + 13) % 71) as f32 - 35.0) * 0.05;
        }
        let d_g = ctx.alloc_bytes(n_sw * 4)?;
        let d_u = ctx.alloc_bytes(n_sw * 4)?;
        let d_o = ctx.alloc_bytes(n_sw * 2)?;
        d_g.upload_async(&g_in, stream)?;
        d_u.upload_async(&u_in, stream)?;
        {
            let mut gp = d_g.as_device_ptr();
            let mut up = d_u.as_device_ptr();
            let mut op = d_o.as_device_ptr();
            let mut ni = n_sw as i32;
            let mut p = [
                &mut gp as *mut u64 as *mut c_void,
                &mut up as *mut u64 as *mut c_void,
                &mut op as *mut u64 as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
            ];
            let gx = ((((n_sw + 3) / 4) + 255) / 256) as u32;
            // SAFETY: Argument types match k_swiglu_f32_to_f16 ABI.
            unsafe { k.swiglu_f32_to_f16.launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut p)? };
        }
        let mut out_f16 = vec![0u16; n_sw];
        d_o.download_async(&mut out_f16, stream)?;
        stream.synchronize()?;
        for i in 0..n_sw {
            let g = g_in[i] as f64;
            let exp = ((g / (1.0 + (-g).exp())) * u_in[i] as f64) as f32;
            let ref_h = f16_to_f32(f32_to_f16(exp));
            let got = f16_to_f32(out_f16[i]);
            if (got - ref_h).abs() > 2e-3 * ref_h.abs().max(1.0) {
                return Err(format!("swiglu_f32_to_f16 parity failed i={i} gpu={got} ref={ref_h}"));
            }
        }
    }

    {
        for &(case_id, n_rows, k_cols) in &[(0usize, 320usize, 1024usize), (1, 256, 320), (2, 48, 260)] {
            let mut w_bf16 = vec![0u16; n_rows * k_cols];
            let mut x_f32 = vec![0.0f32; k_cols];
            for (i, w) in w_bf16.iter_mut().enumerate() {
                let v = (((i * 31 + 11) % 97) as f32 - 48.0) * 0.02;
                *w = (v.to_bits() >> 16) as u16;
            }
            for (i, v) in x_f32.iter_mut().enumerate() {
                *v = (((i * 19 + 5) % 79) as f32 - 39.0) * 0.025;
            }
            let d_w = ctx.alloc_bytes(w_bf16.len() * 2)?;
            let d_x = ctx.alloc_bytes(x_f32.len() * 4)?;
            let d_y = ctx.alloc_bytes(n_rows * 4)?;
            d_w.upload_async(&w_bf16, stream)?;
            d_x.upload_async(&x_f32, stream)?;
            let mut wp = d_w.as_device_ptr();
            let mut xp = d_x.as_device_ptr();
            let mut yp = d_y.as_device_ptr();
            let mut ni = n_rows as i32;
            let mut ki = k_cols as i32;
            let mut p = [
                &mut wp as *mut u64 as *mut c_void,
                &mut xp as *mut u64 as *mut c_void,
                &mut yp as *mut u64 as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            match case_id {
                0 => {
                    // SAFETY: Argument types and alignment match k_gemv_bf16_f32_m1_row1 ABI.
                    unsafe { k.gemv_bf16_m1_row1.launch((n_rows as u32, 1, 1), (128, 1, 1), 0, stream, &mut p)? };
                }
                1 => {
                    // SAFETY: Argument types and alignment match k_gemv_bf16_f32_m1_sub8 ABI.
                    unsafe { k.gemv_bf16_m1_sub8.launch((((n_rows + 15) / 16) as u32, 1, 1), (128, 1, 1), 0, stream, &mut p)? };
                }
                _ => {
                    // SAFETY: Argument types match k_gemv_bf16_f32_m1_w4 ABI.
                    unsafe { k.gemv_bf16_m1_w4.launch((((n_rows + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, stream, &mut p)? };
                }
            }
            let mut y_gpu = vec![0.0f32; n_rows];
            d_y.download_async(&mut y_gpu, stream)?;
            stream.synchronize()?;
            for r in 0..n_rows {
                let mut acc = 0.0f64;
                for c in 0..k_cols {
                    let wv = f32::from_bits((w_bf16[r * k_cols + c] as u32) << 16) as f64;
                    acc += wv * x_f32[c] as f64;
                }
                let got = y_gpu[r] as f64;
                if (got - acc).abs() > 1e-3 * acc.abs().max(1.0) {
                    return Err(format!("BF16 m1 case={case_id} parity failed r={r} gpu={got} ref={acc}"));
                }
            }
        }

        let n_rows = 35usize;
        let k_cols = 512usize;
        let mut x_f32 = vec![0.0f32; k_cols];
        for (i, v) in x_f32.iter_mut().enumerate() {
            *v = (((i * 23 + 7) % 83) as f32 - 41.0) * 0.03;
        }
        let d_x = ctx.alloc_bytes(k_cols * 4)?;
        let d_xq8 = ctx.alloc_bytes((k_cols / 32) * Q8_1_BLOCK_BYTES)?;
        d_x.upload_async(&x_f32, stream)?;
        {
            let mut xp = d_x.as_device_ptr();
            let mut qp = d_xq8.as_device_ptr();
            let mut ri = 1i32;
            let mut ki = k_cols as i32;
            let mut p = [
                &mut xp as *mut u64 as *mut c_void,
                &mut qp as *mut u64 as *mut c_void,
                &mut ri as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_quantize_q8_1 ABI.
            unsafe { k.quantize_q8_1.launch((((k_cols / 32 + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, stream, &mut p)? };
        }
        let d_y_ref = ctx.alloc_bytes(n_rows * 4)?;
        let d_y_m1 = ctx.alloc_bytes(n_rows * 4)?;
        for &(ty, seed) in &[
            (GgmlType::Q6_K, 0x6101u64),
            (GgmlType::Q5_K, 0x5101u64),
            (GgmlType::Q4_K, 0x4101u64),
            (GgmlType::IQ4_XS, 0x4201u64),
            (GgmlType::Q2_0, 0x2201u64),
        ] {
            let rb = ty.nbytes(k_cols).map_err(|e| e.to_string())?;
            let mut raw = vec![0u8; n_rows * rb];
            fill_pseudo_random_bytes(seed, &mut raw);
            sanitize_fp16_scales(ty, &mut raw, k_cols);
            let d_w = ctx.alloc_bytes(raw.len())?;
            d_w.upload_async(&raw, stream)?;
            let mut wp = d_w.as_device_ptr();
            let mut qp = d_xq8.as_device_ptr();
            let mut yrp = d_y_ref.as_device_ptr();
            let mut ymp = d_y_m1.as_device_ptr();
            let mut mi = 1i32;
            let mut ni = n_rows as i32;
            let mut ki = k_cols as i32;
            let mut p_ref = [
                &mut wp as *mut u64 as *mut c_void,
                &mut qp as *mut u64 as *mut c_void,
                &mut yrp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            let (f_ref, f_m1) = match ty {
                GgmlType::Q6_K => (&k.gemv_q6_k, &k.gemv_q6_k_m1),
                GgmlType::Q5_K => (&k.gemv_q5_k, &k.gemv_q5_k_m1),
                GgmlType::Q4_K => (&k.gemv_q4_k, &k.gemv_q4_k_m1),
                GgmlType::IQ4_XS => (&k.gemv_iq4_xs, &k.gemv_iq4_xs_m1),
                GgmlType::Q2_0 => (&k.gemv_q2_0, &k.gemv_q2_0_m1),
                _ => unreachable!(),
            };
            // SAFETY: Argument types match k_gemv_*_q8_1 ABI.
            unsafe { f_ref.launch((((n_rows + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p_ref)? };
            let mut p_m1 = [
                &mut wp as *mut u64 as *mut c_void,
                &mut qp as *mut u64 as *mut c_void,
                &mut ymp as *mut u64 as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gemv_*_q8_1_m1 ABI.
            unsafe { f_m1.launch((((n_rows + 15) / 16) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p_m1)? };
            let mut y_ref = vec![0.0f32; n_rows];
            let mut y_m1 = vec![0.0f32; n_rows];
            d_y_ref.download_async(&mut y_ref, stream)?;
            d_y_m1.download_async(&mut y_m1, stream)?;
            stream.synchronize()?;
            for r in 0..n_rows {
                let diff = (y_ref[r] - y_m1[r]).abs();
                if diff > 1e-4 * y_ref[r].abs().max(1.0) {
                    return Err(format!("{ty:?} m1 parity failed r={r} m1={} ref={}", y_m1[r], y_ref[r]));
                }
            }
        }
    }

    {
        let e_n = 512usize;
        let k_top = 10usize;
        let m_r = 2usize;
        let mut r_logits = vec![0.0f32; m_r * e_n];
        for t in 0..m_r {
            for e in 0..e_n {
                r_logits[t * e_n + e] = (((t * 53 + e * 37 + 13) % 97) as f32 - 48.0) * 0.05;
            }
        }
        let d_rl = ctx.alloc_bytes(r_logits.len() * 4)?;
        let d_ids = ctx.alloc_bytes(m_r * k_top * 4)?;
        let d_wts = ctx.alloc_bytes(m_r * k_top * 4)?;
        d_rl.upload_async(&r_logits, stream)?;
        {
            let mut lp = d_rl.as_device_ptr();
            let mut ip = d_ids.as_device_ptr();
            let mut wp = d_wts.as_device_ptr();
            let mut mi = m_r as i32;
            let mut ei = e_n as i32;
            let mut ki = k_top as i32;
            let mut p = [
                &mut lp as *mut u64 as *mut c_void,
                &mut ip as *mut u64 as *mut c_void,
                &mut wp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ei as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_moe_route_softmax_topk ABI.
            unsafe { k.moe_route_softmax_topk.launch((m_r as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)? };
        }
        let mut g_ids = vec![0i32; m_r * k_top];
        let mut g_wts = vec![0.0f32; m_r * k_top];
        d_ids.download_async(&mut g_ids, stream)?;
        d_wts.download_async(&mut g_wts, stream)?;
        stream.synchronize()?;
        for t in 0..m_r {
            let row = &r_logits[t * e_n..(t + 1) * e_n];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|&x| (x - mx).exp()).collect();
            let esum: f32 = exps.iter().sum();
            let mut pairs: Vec<(f32, usize)> = exps.iter().enumerate().map(|(i, &v)| (v / esum, i)).collect();
            pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let wsum: f32 = pairs[..k_top].iter().map(|p| p.0).sum();
            for j in 0..k_top {
                if g_ids[t * k_top + j] != pairs[j].1 as i32 {
                    return Err(format!("moe_route topk id mismatch t={t} j={j} gpu={} ref={}", g_ids[t * k_top + j], pairs[j].1));
                }
                let ref_w = pairs[j].0 / wsum;
                if (g_wts[t * k_top + j] - ref_w).abs() > 1e-4 {
                    return Err(format!("moe_route topk wt mismatch t={t} j={j} gpu={} ref={ref_w}", g_wts[t * k_top + j]));
                }
            }
        }
    }

    {
        for &(m_r, e_n, k_top) in &[
            (1usize, 64usize, 4usize),
            (4usize, 128usize, 8usize),
            (8usize, 256usize, 8usize),
            (8usize, 512usize, 10usize),
            (3usize, 300usize, 8usize),
        ] {
            let mut r_logits = vec![0.0f32; m_r * e_n];
            for t in 0..m_r {
                for e in 0..e_n {
                    r_logits[t * e_n + e] = if t == 0 && e % 17 == 0 {
                        1.25f32
                    } else if t == m_r - 1 {
                        0.0f32
                    } else {
                        (((t * 67 + e * 41 + 19) % 101) as f32 - 50.0) * 0.06
                    };
                }
            }
            let d_rl = ctx.alloc_bytes(r_logits.len() * 4)?;
            let d_ids_ref = ctx.alloc_bytes(m_r * k_top * 4)?;
            let d_wts_ref = ctx.alloc_bytes(m_r * k_top * 4)?;
            let d_ids_warp = ctx.alloc_bytes(m_r * k_top * 4)?;
            let d_wts_warp = ctx.alloc_bytes(m_r * k_top * 4)?;
            d_rl.upload_async(&r_logits, stream)?;
            {
                let mut lp = d_rl.as_device_ptr();
                let mut ip_r = d_ids_ref.as_device_ptr();
                let mut wp_r = d_wts_ref.as_device_ptr();
                let mut ip_w = d_ids_warp.as_device_ptr();
                let mut wp_w = d_wts_warp.as_device_ptr();
                let mut mi = m_r as i32;
                let mut ei = e_n as i32;
                let mut ki = k_top as i32;
                let mut p_ref = [
                    &mut lp as *mut u64 as *mut c_void,
                    &mut ip_r as *mut u64 as *mut c_void,
                    &mut wp_r as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut ei as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_route_softmax_topk ABI.
                unsafe {
                    k.moe_route_softmax_topk.launch(
                        (m_r as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut p_ref,
                    )?;
                }
                let mut p_warp = [
                    &mut lp as *mut u64 as *mut c_void,
                    &mut ip_w as *mut u64 as *mut c_void,
                    &mut wp_w as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut ei as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_route_softmax_topk_warp ABI (0 B SMEM, 1 warp/row).
                unsafe {
                    k.moe_route_softmax_topk_warp.launch(
                        (m_r as u32, 1, 1),
                        (32, 1, 1),
                        0,
                        stream,
                        &mut p_warp,
                    )?;
                }
            }
            let mut ids_ref = vec![0i32; m_r * k_top];
            let mut wts_ref = vec![0.0f32; m_r * k_top];
            let mut ids_warp = vec![0i32; m_r * k_top];
            let mut wts_warp = vec![0.0f32; m_r * k_top];
            d_ids_ref.download_async(&mut ids_ref, stream)?;
            d_wts_ref.download_async(&mut wts_ref, stream)?;
            d_ids_warp.download_async(&mut ids_warp, stream)?;
            d_wts_warp.download_async(&mut wts_warp, stream)?;
            stream.synchronize()?;
            for idx in 0..m_r * k_top {
                if ids_warp[idx] != ids_ref[idx] {
                    return Err(format!(
                        "moe_route_warp id mismatch m={m_r} e={e_n} k={k_top} idx={idx} warp={} ref={}",
                        ids_warp[idx], ids_ref[idx]
                    ));
                }
                if (wts_warp[idx] - wts_ref[idx]).abs() > 1e-6 {
                    return Err(format!(
                        "moe_route_warp wt mismatch m={m_r} e={e_n} k={k_top} idx={idx} warp={} ref={}",
                        wts_warp[idx], wts_ref[idx]
                    ));
                }
            }
        }
    }

    {
        let vocab = 1024usize;
        let mut lg0 = vec![-2.0f32; vocab];
        let mut lg1 = vec![-2.0f32; vocab];
        lg0[317] = 5.5f32;
        lg1[742] = 6.25f32;
        let d_lg0 = ctx.alloc_bytes(vocab * 4)?;
        let d_lg1 = ctx.alloc_bytes(vocab * 4)?;
        let d_pm = ctx.alloc_bytes(68 * 4)?;
        let d_ps = ctx.alloc_bytes(68 * 4)?;
        let d_pi = ctx.alloc_bytes(68 * 4)?;
        let m_step = ctx.alloc_mapped_pinned_bytes(256)?;
        let d_tok = ctx.alloc_bytes(16)?;
        let d_step = ctx.alloc_bytes(16)?;
        d_lg0.upload_async(&lg0, stream)?;
        d_lg1.upload_async(&lg1, stream)?;
        d_tok.upload_async(&[11i32], stream)?;
        d_step.upload_async(&[41i32], stream)?;

        let run_argmax = |d_lg_ptr: u64, out_off: u64| -> Result<(), String> {
            let mut lp = d_lg_ptr;
            let mut pm = d_pm.as_device_ptr();
            let mut ps = d_ps.as_device_ptr();
            let mut pi = d_pi.as_device_ptr();
            let mut vi = vocab as i32;
            let mut p1 = [
                &mut lp as *mut u64 as *mut c_void,
                &mut pm as *mut u64 as *mut c_void,
                &mut ps as *mut u64 as *mut c_void,
                &mut pi as *mut u64 as *mut c_void,
                &mut vi as *mut i32 as *mut c_void,
            ];
            let mut out = m_step.as_device_ptr() + out_off;
            let mut np = 68i32;
            let mut p2 = [
                &mut pm as *mut u64 as *mut c_void,
                &mut ps as *mut u64 as *mut c_void,
                &mut pi as *mut u64 as *mut c_void,
                &mut out as *mut u64 as *mut c_void,
                &mut np as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_argmax_top1_prob_s1 and k_argmax_top1_prob_s2 ABIs.
            unsafe {
                k.argmax_top1_prob_s1.launch((68, 1, 1), (256, 1, 1), 0, stream, &mut p1)?;
                k.argmax_top1_prob_s2.launch((1, 1, 1), (128, 1, 1), 0, stream, &mut p2)
            }
        };
        let run_chain = |prev_off: u64| -> Result<(), String> {
            let mut prev = m_step.as_device_ptr() + prev_off;
            let mut tp = d_tok.as_device_ptr();
            let mut sp = d_step.as_device_ptr();
            let mut p = [
                &mut prev as *mut u64 as *mut c_void,
                &mut tp as *mut u64 as *mut c_void,
                &mut sp as *mut u64 as *mut c_void,
            ];
            // SAFETY: Argument types match k_chain_continue_step ABI.
            unsafe { k.chain_continue_step.launch((1, 1, 1), (1, 1, 1), 0, stream, &mut p) }
        };

        run_argmax(d_lg0.as_device_ptr(), 64)?;
        run_chain(64)?;
        run_argmax(d_lg1.as_device_ptr(), 80)?;
        run_chain(80)?;
        let mut tok_got = [0i32; 1];
        let mut step_got = [0i32; 1];
        d_tok.download_async(&mut tok_got, stream)?;
        d_step.download_async(&mut step_got, stream)?;
        stream.synchronize()?;
        if tok_got[0] != 742 || step_got[0] != 43 {
            return Err(format!(
                "k_chain_continue_step mismatch tok={} step={} (exp 742, 43)",
                tok_got[0], step_got[0]
            ));
        }
    }

    {
        let n_kv = 5003usize;
        let g_m = 16usize;
        let start_pos = n_kv - g_m;
        let n_blocks = n_kv / 4;
        let k_blk = 512usize;
        let h_q = 8usize;
        let h_kv = 2usize;
        let hd = 256usize;
        let grp = h_q / h_kv;
        let q_rot_dim = h_q * hd;

        let mut k_pool_h = vec![0u16; n_blocks * 128];
        for (i, v) in k_pool_h.iter_mut().enumerate() {
            let f = (((i * 29 + 7) % 101) as f32 - 50.0) * 0.015;
            *v = f32_to_f16(f);
        }
        let mut q_idx_h = vec![0.0f32; g_m * 512];
        for (i, v) in q_idx_h.iter_mut().enumerate() {
            *v = (((i * 19 + 11) % 89) as f32 - 44.0) * 0.02;
        }
        let mut q_rot_h = vec![0.0f32; g_m * q_rot_dim];
        let mut gate_h = vec![0.0f32; g_m * q_rot_dim];
        for i in 0..q_rot_h.len() {
            q_rot_h[i] = (((i * 17 + 3) % 73) as f32 - 36.0) * 0.008;
            gate_h[i] = (((i * 23 + 9) % 67) as f32 - 33.0) * 0.04;
        }
        let row_stride = h_kv * 2 * 272;
        let mut kv_raw = vec![0u8; n_kv * row_stride];
        for pos in 0..n_kv {
            for hkv in 0..h_kv {
                for is_v in 0..2usize {
                    let base = pos * row_stride + (is_v * h_kv + hkv) * 272;
                    for b in 0..8usize {
                        let scale = 0.002f32 * (1.0 + ((pos * 7 + hkv * 13 + is_v * 5 + b) % 9) as f32 * 0.1);
                        let dh = f32_to_f16(scale).to_le_bytes();
                        kv_raw[base + b * 34] = dh[0];
                        kv_raw[base + b * 34 + 1] = dh[1];
                        for j in 0..32usize {
                            let qv = (((pos * 31 + hkv * 17 + is_v * 11 + b * 19 + j * 13) % 199) as i32 - 99) as i8;
                            kv_raw[base + b * 34 + 2 + j] = qv as u8;
                        }
                    }
                }
            }
        }

        let d_kv = ctx.alloc_bytes(kv_raw.len())?;
        let d_kpool = ctx.alloc_bytes(k_pool_h.len() * 2)?;
        let d_qidx = ctx.alloc_bytes(q_idx_h.len() * 4)?;
        let d_qrot = ctx.alloc_bytes(q_rot_h.len() * 4)?;
        let d_gate = ctx.alloc_bytes(gate_h.len() * 4)?;
        d_kv.upload_async(&kv_raw, stream)?;
        d_kpool.upload_async(&k_pool_h, stream)?;
        d_qidx.upload_async(&q_idx_h, stream)?;
        d_qrot.upload_async(&q_rot_h, stream)?;
        d_gate.upload_async(&gate_h, stream)?;

        let max_pass1 = (((n_blocks + 1023) / 1024) * k_blk).max(1024);
        let d_sc_a = ctx.alloc_bytes(8 * n_blocks * 4)?;
        let d_sc_b = ctx.alloc_bytes(8 * max_pass1 * 4)?;
        let d_id_a = ctx.alloc_bytes(8 * max_pass1 * 4)?;
        let d_id_b = ctx.alloc_bytes(8 * max_pass1 * 4)?;
        let d_gblks = ctx.alloc_bytes(g_m * k_blk * 4)?;

        for sub_q in (0..g_m).step_by(8) {
            let sub_m = (g_m - sub_q).min(8);
            {
                let mut qp = d_qidx.as_device_ptr() + (sub_q * 512 * 4) as u64;
                let mut kp = d_kpool.as_device_ptr();
                let mut so = d_sc_a.as_device_ptr();
                let mut nqi = sub_m as i32;
                let mut nbi = n_blocks as i32;
                let mut sqp = (start_pos + sub_q) as i32;
                let mut p = [
                    &mut qp as *mut u64 as *mut c_void,
                    &mut kp as *mut u64 as *mut c_void,
                    &mut so as *mut u64 as *mut c_void,
                    &mut nqi as *mut i32 as *mut c_void,
                    &mut nbi as *mut i32 as *mut c_void,
                    &mut sqp as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_idx_score_blocks_batch ABI.
                unsafe { k.qsa_idx_score_blocks_batch.launch((((n_blocks + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)? };
            }
            let mut cur_n = n_blocks;
            let mut cur_stride = n_blocks;
            let mut cur_sc = d_sc_a.as_device_ptr();
            let mut cur_id = 0u64;
            let mut next_sc = d_sc_b.as_device_ptr();
            let mut next_id = d_id_b.as_device_ptr();
            while cur_n > 1024 {
                let n_segs = (cur_n + 1023) / 1024;
                let next_n = n_segs * k_blk;
                let mut isc = cur_sc;
                let mut iid = cur_id;
                let mut osc = next_sc;
                let mut oid = next_id;
                let mut ni = cur_n as i32;
                let mut ist = cur_stride as i32;
                let mut kpc = k_blk as i32;
                let mut ost = next_n as i32;
                let mut p = [
                    &mut isc as *mut u64 as *mut c_void,
                    &mut iid as *mut u64 as *mut c_void,
                    &mut osc as *mut u64 as *mut c_void,
                    &mut oid as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ist as *mut i32 as *mut c_void,
                    &mut kpc as *mut i32 as *mut c_void,
                    &mut ost as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_idx_topk_pass1_batch ABI.
                unsafe { k.qsa_idx_topk_pass1_batch.launch((n_segs as u32, sub_m as u32, 1), (256, 1, 1), 0, stream, &mut p)? };
                cur_n = next_n;
                cur_stride = next_n;
                let prev_sc = cur_sc;
                let prev_id = if cur_id == 0 { d_id_a.as_device_ptr() } else { cur_id };
                cur_sc = next_sc;
                cur_id = next_id;
                next_sc = prev_sc;
                next_id = prev_id;
            }
            {
                let mut isc = cur_sc;
                let mut iid = cur_id;
                let mut ob = d_gblks.as_device_ptr() + (sub_q * k_blk * 4) as u64;
                let mut ni = cur_n as i32;
                let mut ist = cur_stride as i32;
                let mut kb = k_blk as i32;
                let mut p = [
                    &mut isc as *mut u64 as *mut c_void,
                    &mut iid as *mut u64 as *mut c_void,
                    &mut ob as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ist as *mut i32 as *mut c_void,
                    &mut kb as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_idx_topk_blks_batch ABI.
                unsafe { k.qsa_idx_topk_blks_batch.launch((1, sub_m as u32, 1), (256, 1, 1), 0, stream, &mut p)? };
            }
        }
        let mut gblks_h = vec![0i32; g_m * k_blk];
        d_gblks.download_async(&mut gblks_h, stream)?;
        stream.synchronize()?;

        let mut stamp = vec![0u32; n_blocks + 2];
        let mut pos_map = vec![0usize; n_blocks + 2];
        let mut union_blks: Vec<i32> = Vec::new();
        let mut union_masks: Vec<u32> = Vec::new();
        for qi in 0..g_m {
            let qbit = 1u32 << qi;
            for &b_raw in &gblks_h[qi * k_blk..(qi + 1) * k_blk] {
                if b_raw < 0 {
                    continue;
                }
                let b = b_raw as usize;
                if stamp[b] == 0 {
                    stamp[b] = 1;
                    pos_map[b] = union_blks.len();
                    union_blks.push(b_raw);
                    union_masks.extend_from_slice(&[0u32; 4]);
                }
                let base = pos_map[b] * 4;
                for sub in 0..4 {
                    union_masks[base + sub] |= qbit;
                }
            }
            let q_pos = start_pos + qi;
            let tail_start = (q_pos + 1) & !3;
            if tail_start <= q_pos {
                let tb = tail_start >> 2;
                if stamp[tb] == 0 {
                    stamp[tb] = 1;
                    pos_map[tb] = union_blks.len();
                    union_blks.push(tb as i32);
                    union_masks.extend_from_slice(&[0u32; 4]);
                }
                let base = pos_map[tb] * 4;
                for c in tail_start..=q_pos {
                    union_masks[base + (c & 3)] |= qbit;
                }
            }
        }
        let u_cnt = union_blks.len();
        let d_ub = ctx.alloc_bytes(u_cnt * 4)?;
        let d_um = ctx.alloc_bytes(u_cnt * 16)?;
        d_ub.upload_async(&union_blks, stream)?;
        d_um.upload_async(&union_masks, stream)?;

        let d_qf16 = ctx.alloc_bytes(g_m * q_rot_dim * 2)?;
        {
            let mut s_p = d_qrot.as_device_ptr();
            let mut d_p = d_qf16.as_device_ptr();
            let mut n_p = (g_m * q_rot_dim) as i32;
            let mut pf = [
                &mut s_p as *mut u64 as *mut c_void,
                &mut d_p as *mut u64 as *mut c_void,
                &mut n_p as *mut i32 as *mut c_void,
            ];
            let gx = ((((g_m * q_rot_dim + 3) / 4) + 255) / 256) as u32;
            // SAFETY: Argument types match k_f32_to_f16 ABI.
            unsafe { k.f32_to_f16.launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut pf)? };
        }
        let d_kt = ctx.alloc_bytes(h_kv * 256 * hd * 2)?;
        let d_vt = ctx.alloc_bytes(h_kv * 256 * hd * 2)?;
        let d_st = ctx.alloc_bytes(h_q * g_m * 256 * 4)?;
        let d_pt = ctx.alloc_bytes(h_q * g_m * 256 * 2)?;
        let d_oa = ctx.alloc_bytes(h_q * g_m * hd * 4)?;
        let d_ma = ctx.alloc_bytes(h_q * g_m * 4)?;
        let d_la = ctx.alloc_bytes(h_q * g_m * 4)?;
        let d_bout = ctx.alloc_bytes(g_m * q_rot_dim * 4)?;
        d_oa.memset_zero_async(0, h_q * g_m * hd * 4, stream)?;
        d_la.memset_zero_async(0, h_q * g_m * 4, stream)?;
        d_ma.upload_async(&vec![-1e30f32; h_q * g_m], stream)?;

        let mut u0 = 0usize;
        while u0 < u_cnt {
            let u_tile = (u_cnt - u0).min(64);
            let n_tile = u_tile * 4;
            {
                let mut kvp = d_kv.as_device_ptr();
                let mut ubp = d_ub.as_device_ptr();
                let mut kf = d_kt.as_device_ptr();
                let mut vf = d_vt.as_device_ptr();
                let mut u0i = u0 as i32;
                let mut nti = n_tile as i32;
                let mut hkvi = h_kv as i32;
                let mut maxp = n_kv as i32;
                let mut p = [
                    &mut kvp as *mut u64 as *mut c_void,
                    &mut ubp as *mut u64 as *mut c_void,
                    &mut kf as *mut u64 as *mut c_void,
                    &mut vf as *mut u64 as *mut c_void,
                    &mut u0i as *mut i32 as *mut c_void,
                    &mut nti as *mut i32 as *mut c_void,
                    &mut hkvi as *mut i32 as *mut c_void,
                    &mut maxp as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_dequant_kv_indexed_f16 ABI.
                unsafe { k.qsa_dequant_kv_indexed_f16.launch((n_tile as u32, h_kv as u32, 1), (256, 1, 1), 0, stream, &mut p)? };
            }
            for hkv in 0..h_kv {
                let hq0 = hkv * grp;
                cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_T, CUBLAS_OP_N, n_tile, g_m, hd, 0.0625,
                    d_kt.as_device_ptr() + (hkv * n_tile * hd * 2) as u64, hd, 0,
                    d_qf16.as_device_ptr() + (hq0 * hd * 2) as u64, q_rot_dim, hd as i64,
                    0.0, d_st.as_device_ptr() + (hq0 * g_m * n_tile * 4) as u64, CUDA_R_32F, n_tile, (g_m * n_tile) as i64, grp, stream,
                )?;
            }
            {
                let mut stp = d_st.as_device_ptr();
                let mut cmp = d_um.as_device_ptr() + (u0 * 16) as u64;
                let mut ptp = d_pt.as_device_ptr();
                let mut oap = d_oa.as_device_ptr();
                let mut map = d_ma.as_device_ptr();
                let mut lap = d_la.as_device_ptr();
                let mut mi = g_m as i32;
                let mut hqi = h_q as i32;
                let mut nki = n_tile as i32;
                let mut p = [
                    &mut stp as *mut u64 as *mut c_void,
                    &mut cmp as *mut u64 as *mut c_void,
                    &mut ptp as *mut u64 as *mut c_void,
                    &mut oap as *mut u64 as *mut c_void,
                    &mut map as *mut u64 as *mut c_void,
                    &mut lap as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut hqi as *mut i32 as *mut c_void,
                    &mut nki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_prefill_softmax_tile_masked ABI.
                unsafe { k.qsa_prefill_softmax_tile_masked.launch((g_m as u32, h_q as u32, 1), (256, 1, 1), 0, stream, &mut p)? };
            }
            for hkv in 0..h_kv {
                let hq0 = hkv * grp;
                cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_N, CUBLAS_OP_N, hd, g_m, n_tile, 1.0,
                    d_vt.as_device_ptr() + (hkv * n_tile * hd * 2) as u64, hd, 0,
                    d_pt.as_device_ptr() + (hq0 * g_m * n_tile * 2) as u64, n_tile, (g_m * n_tile) as i64,
                    1.0, d_oa.as_device_ptr() + (hq0 * g_m * hd * 4) as u64, CUDA_R_32F, hd, (g_m * hd) as i64, grp, stream,
                )?;
            }
            u0 += u_tile;
        }
        {
            let mut oap = d_oa.as_device_ptr();
            let mut lap = d_la.as_device_ptr();
            let mut gp = d_gate.as_device_ptr();
            let mut ofp = d_bout.as_device_ptr();
            let mut mi = g_m as i32;
            let mut hqi = h_q as i32;
            let mut p = [
                &mut oap as *mut u64 as *mut c_void,
                &mut lap as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut ofp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hqi as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_prefill_finish_gate ABI.
            unsafe { k.qsa_prefill_finish_gate.launch((g_m as u32, h_q as u32, 1), (256, 1, 1), 0, stream, &mut p)? };
        }
        let mut batch_out = vec![0.0f32; g_m * q_rot_dim];
        d_bout.download_async(&mut batch_out, stream)?;

        let d_cells = ctx.alloc_bytes((k_blk * 4 + 3) * 4)?;
        let d_po = ctx.alloc_bytes(h_q * 8 * hd * 4)?;
        let d_pml = ctx.alloc_bytes(h_q * 8 * 2 * 4)?;
        let d_sout = ctx.alloc_bytes(q_rot_dim * 4)?;
        let mut single_out = vec![0.0f32; q_rot_dim];
        for qi in 0..g_m {
            let q_pos = start_pos + qi;
            let nb_q = (q_pos + 1) / 4;
            {
                let mut qp = d_qidx.as_device_ptr() + (qi * 512 * 4) as u64;
                let mut kp = d_kpool.as_device_ptr();
                let mut so = d_sc_a.as_device_ptr();
                let mut nbi = nb_q as i32;
                let mut qpi = q_pos as i32;
                let mut p = [
                    &mut qp as *mut u64 as *mut c_void,
                    &mut kp as *mut u64 as *mut c_void,
                    &mut so as *mut u64 as *mut c_void,
                    &mut nbi as *mut i32 as *mut c_void,
                    &mut qpi as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_idx_score_blocks ABI.
                unsafe { k.qsa_idx_score_blocks.launch((((nb_q + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)? };
            }
            let n_segs = (nb_q + 1023) / 1024;
            {
                let mut isc = d_sc_a.as_device_ptr();
                let mut iid = 0u64;
                let mut osc = d_sc_b.as_device_ptr();
                let mut oid = d_id_b.as_device_ptr();
                let mut ni = nb_q as i32;
                let mut kpc = k_blk as i32;
                let mut p = [
                    &mut isc as *mut u64 as *mut c_void,
                    &mut iid as *mut u64 as *mut c_void,
                    &mut osc as *mut u64 as *mut c_void,
                    &mut oid as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut kpc as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_idx_topk_pass1 ABI.
                unsafe { k.qsa_idx_topk_pass1.launch((n_segs as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)? };
            }
            {
                let mut isc = d_sc_b.as_device_ptr();
                let mut iid = d_id_b.as_device_ptr();
                let mut oc = d_cells.as_device_ptr();
                let mut ni = (n_segs * k_blk) as i32;
                let mut kb = k_blk as i32;
                let mut qpi = q_pos as i32;
                let mut p = [
                    &mut isc as *mut u64 as *mut c_void,
                    &mut iid as *mut u64 as *mut c_void,
                    &mut oc as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut kb as *mut i32 as *mut c_void,
                    &mut qpi as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_idx_topk_expand ABI.
                unsafe { k.qsa_idx_topk_expand.launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p)? };
            }
            let n_cells = k_blk * 4 + 3;
            {
                let mut qp = d_qrot.as_device_ptr() + (qi * q_rot_dim * 4) as u64;
                let mut kvp = d_kv.as_device_ptr();
                let mut cp = d_cells.as_device_ptr();
                let mut po = d_po.as_device_ptr();
                let mut pml = d_pml.as_device_ptr();
                let mut hqi = h_q as i32;
                let mut hkvi = h_kv as i32;
                let mut nci = n_cells as i32;
                let mut nsi = 8i32;
                let mut sc = 0.0625f32;
                let mut p = [
                    &mut qp as *mut u64 as *mut c_void,
                    &mut kvp as *mut u64 as *mut c_void,
                    &mut cp as *mut u64 as *mut c_void,
                    &mut po as *mut u64 as *mut c_void,
                    &mut pml as *mut u64 as *mut c_void,
                    &mut hqi as *mut i32 as *mut c_void,
                    &mut hkvi as *mut i32 as *mut c_void,
                    &mut nci as *mut i32 as *mut c_void,
                    &mut nsi as *mut i32 as *mut c_void,
                    &mut sc as *mut f32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_decode_q8_splitk ABI.
                unsafe { k.qsa_decode_q8_splitk.launch((h_q as u32, 8, 1), (256, 1, 1), 0, stream, &mut p)? };
            }
            {
                let mut po = d_po.as_device_ptr();
                let mut pml = d_pml.as_device_ptr();
                let mut gp = d_gate.as_device_ptr() + (qi * q_rot_dim * 4) as u64;
                let mut of = d_sout.as_device_ptr();
                let mut oq = 0u64;
                let mut hqi = h_q as i32;
                let mut nsi = 8i32;
                let mut p = [
                    &mut po as *mut u64 as *mut c_void,
                    &mut pml as *mut u64 as *mut c_void,
                    &mut gp as *mut u64 as *mut c_void,
                    &mut of as *mut u64 as *mut c_void,
                    &mut oq as *mut u64 as *mut c_void,
                    &mut hqi as *mut i32 as *mut c_void,
                    &mut nsi as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_split_reduce_gate_q8 ABI.
                unsafe { k.qsa_split_reduce_gate_q8.launch((h_q as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)? };
            }
            d_sout.download_async(&mut single_out, stream)?;
            stream.synchronize()?;
            for idx in 0..q_rot_dim {
                let got = batch_out[qi * q_rot_dim + idx];
                let expected = single_out[idx];
                if (got - expected).abs() > 1e-3 {
                    return Err(format!(
                        "BUG-4 batched sparse QSA parity failed qi={qi} idx={idx} batch={got} single={expected}"
                    ));
                }
            }
        }
    }

    super::wave12_13a::verify_wave12_sm75_kernels(ctx, k, stream)?;

    {
        let m = 2usize;
        let h_v = 4usize;
        let eps = 1e-6f32;
        let mut o_host = vec![0.0f32; m * h_v * 128];
        let mut z_host = vec![0.0f32; m * h_v * 128];
        let mut sn_host = vec![0.0f32; 128];
        for (i, v) in o_host.iter_mut().enumerate() {
            *v = ((i as f32 * 0.173).sin()) * 0.8;
        }
        for (i, v) in z_host.iter_mut().enumerate() {
            *v = ((i as f32 * 0.231).cos()) * 1.5;
        }
        for (i, v) in sn_host.iter_mut().enumerate() {
            *v = 0.75 + 0.01 * (i as f32);
        }
        let d_o = ctx.alloc_bytes(o_host.len() * 4)?;
        let d_z = ctx.alloc_bytes(z_host.len() * 4)?;
        let d_sn = ctx.alloc_bytes(sn_host.len() * 4)?;
        let d_yf = ctx.alloc_bytes(o_host.len() * 4)?;
        d_o.upload_async(&o_host, stream)?;
        d_z.upload_async(&z_host, stream)?;
        d_sn.upload_async(&sn_host, stream)?;
        {
            let mut oi = d_o.as_device_ptr();
            let mut zi = d_z.as_device_ptr();
            let mut sn = d_sn.as_device_ptr();
            let mut yf = d_yf.as_device_ptr();
            let mut yq = 0u64;
            let mut mi = m as i32;
            let mut hvi = h_v as i32;
            let mut ep = eps;
            let mut gsilu = 1i32;
            let mut p = [
                &mut oi as *mut u64 as *mut c_void,
                &mut zi as *mut u64 as *mut c_void,
                &mut sn as *mut u64 as *mut c_void,
                &mut yf as *mut u64 as *mut c_void,
                &mut yq as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut ep as *mut f32 as *mut c_void,
                &mut gsilu as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_gated_rmsnorm_q8_1(..., gate_silu=1) ABI.
            unsafe {
                k.gdn_gated_rmsnorm_q8_1.launch(
                    ((m * h_v) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        let mut gpu_y = vec![0.0f32; o_host.len()];
        d_yf.download_async(&mut gpu_y, stream)?;
        stream.synchronize()?;
        let mut ref_head = [0.0f32; 128];
        for r in 0..(m * h_v) {
            let off = r * 128;
            ti_qwen4::cpu_ref::gdn_gated_rmsnorm_step(
                &o_host[off..off + 128],
                &z_host[off..off + 128],
                &sn_host,
                eps,
                true,
                &mut ref_head,
            );
            for c in 0..128 {
                let diff = (gpu_y[off + c] - ref_head[c]).abs();
                if diff > 1e-4 * ref_head[c].abs().max(1.0) {
                    return Err(format!(
                        "waveA13A gdn gate_silu=1 parity failed r={r} c={c} gpu={} ref={}",
                        gpu_y[off + c],
                        ref_head[c]
                    ));
                }
            }
        }

        let v = 512usize;
        let d = 128usize;
        let m_scr = 2usize;
        let k_sel = 8usize;
        let mut w_f32 = vec![0.0f32; v * d];
        for r in 0..v {
            let sign_bias = if r % 19 == 0 { 1.2f32 } else { 0.15f32 };
            for c in 0..d {
                let s = if ((r * 31 + c * 17) & 1) == 0 { 1.0f32 } else { -1.0f32 };
                w_f32[r * d + c] = sign_bias * s + 0.02 * (((r + c) % 7) as f32 - 3.0);
            }
        }
        let mut x_scr = vec![0.0f32; m_scr * d];
        for r in 0..m_scr {
            for c in 0..d {
                let s = if (((r * 19) * 31 + c * 17) & 1) == 0 { 1.0f32 } else { -1.0f32 };
                x_scr[r * d + c] = s * (0.5 + 0.01 * (c as f32));
            }
        }
        let meta = ti_qwen4::draft_head_1bit::DraftHead1BitMeta::from_f32_rows(&w_f32, v, d)?;
        let dev = ti_qwen4::runtime::DraftHead1BitDev::upload(ctx, &meta, stream)?;
        let d_xs = ctx.alloc_bytes(x_scr.len() * 4)?;
        d_xs.upload_async(&x_scr, stream)?;
        {
            let mut xp = d_xs.as_device_ptr();
            let mut xs = dev.x_sum.as_device_ptr();
            let mut xn = dev.x_norm.as_device_ptr();
            let mut mi = m_scr as i32;
            let mut di = d as i32;
            let mut p1 = [
                &mut xp as *mut u64 as *mut c_void,
                &mut xs as *mut u64 as *mut c_void,
                &mut xn as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_dflash2_1bit_row_stats ABI.
            unsafe {
                k.dflash2_1bit_row_stats.launch(
                    (m_scr as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p1,
                )?;
            }
            let mut sb = dev.sign_bits.as_device_ptr();
            let mut mu = dev.row_mu.as_device_ptr();
            let mut sc = dev.row_scale.as_device_ptr();
            let mut ew = dev.row_err_w.as_device_ptr();
            let mut lb = dev.row_lb.as_device_ptr();
            let mut ub = dev.row_ub.as_device_ptr();
            let mut bm = dev.blk_max_ub.as_device_ptr();
            let mut vi = v as i32;
            let mut p2 = [
                &mut sb as *mut u64 as *mut c_void,
                &mut mu as *mut u64 as *mut c_void,
                &mut sc as *mut u64 as *mut c_void,
                &mut ew as *mut u64 as *mut c_void,
                &mut xp as *mut u64 as *mut c_void,
                &mut xs as *mut u64 as *mut c_void,
                &mut xn as *mut u64 as *mut c_void,
                &mut lb as *mut u64 as *mut c_void,
                &mut ub as *mut u64 as *mut c_void,
                &mut bm as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut vi as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_dflash2_1bit_screen_blocks ABI.
            unsafe {
                k.dflash2_1bit_screen_blocks.launch(
                    (dev.n_blocks as u32, m_scr as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p2,
                )?;
            }
            let mut cid = dev.cand_ids.as_device_ptr();
            let mut ccnt = dev.cand_count_mapped.as_device_ptr();
            let mut nbi = dev.n_blocks as i32;
            let mut ksi = k_sel as i32;
            let mut capi = dev.cand_cap as i32;
            let mut p3 = [
                &mut lb as *mut u64 as *mut c_void,
                &mut ub as *mut u64 as *mut c_void,
                &mut bm as *mut u64 as *mut c_void,
                &mut cid as *mut u64 as *mut c_void,
                &mut ccnt as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut vi as *mut i32 as *mut c_void,
                &mut nbi as *mut i32 as *mut c_void,
                &mut ksi as *mut i32 as *mut c_void,
                &mut capi as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_dflash2_1bit_collect_cands ABI.
            unsafe {
                k.dflash2_1bit_collect_cands
                    .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p3)?;
            }
        }
        stream.synchronize()?;
        // SAFETY: stream synchronized after k_dflash2_1bit_collect_cands wrote cand_count_mapped[0].
        let cnt = unsafe { core::ptr::read_volatile(dev.cand_count_mapped.as_ptr() as *const i32) };
        if cnt <= 0 || (cnt as usize) > dev.cand_cap {
            return Err(format!("waveA13A 1bit draft head invalid cand_count={cnt}"));
        }
        let mut cands = vec![0i32; cnt as usize];
        dev.cand_ids.download_at_async(0, &mut cands, stream)?;
        stream.synchronize()?;
        for r in 0..m_scr {
            let mut exact: Vec<(usize, f32)> = (0..v)
                .map(|row| {
                    let mut acc = 0.0f64;
                    for c in 0..d {
                        acc += (w_f32[row * d + c] as f64) * (x_scr[r * d + c] as f64);
                    }
                    (row, acc as f32)
                })
                .collect();
            exact.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for &(top_row, _) in exact.iter().take(k_sel) {
                if !cands.contains(&(top_row as i32)) {
                    return Err(format!(
                        "waveA13A 1bit draft head missed exact top-{k_sel} row={top_row} for m={r}"
                    ));
                }
            }
        }
    }

    Ok(())
}

