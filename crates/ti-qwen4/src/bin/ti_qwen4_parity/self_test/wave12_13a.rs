use std::ffi::c_void;

use ti_cuda::{CudaContext, CudaStream};
use ti_format::gguf::GgmlType;

use ti_qwen4::mtp::argmax_and_top1_prob;
use ti_qwen4::quants::{dequantize_row_f32_any, f32_to_f16};
use ti_qwen4::runtime::{
    Kernels, MoeGroupDesc, Qwen4Runtime, ARGMAX_PARTS, Q8_1_BLOCK_BYTES,
    QSA_PROMPT_ATTN_SMEM_BYTES, QSA_TOPK_SAMPLE_BATCH_SMEM_BYTES,
    QSA_TOPK_SAMPLE_STEP_SMEM_BYTES,
};
use ti_qwen4::tables::{IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID};

use super::{fill_pseudo_random_bytes, sanitize_fp16_scales};

pub(super) fn verify_wave12_sm75_kernels(
    ctx: &CudaContext,
    k: &Kernels,
    stream: &CudaStream,
) -> Result<(), String> {
    {
        let n_vecs = 6usize;
        let mut x0 = vec![0.0f32; n_vecs * 256];
        for (i, v) in x0.iter_mut().enumerate() {
            *v = (((i * 41 + 17) % 101) as f32 - 50.0) * 0.03;
        }
        let d_x = ctx.alloc_bytes(x0.len() * 4)?;
        d_x.upload_async(&x0, stream)?;
        let mut xp = d_x.as_device_ptr();
        let mut nv = n_vecs as i32;
        let mut p = [
            &mut xp as *mut u64 as *mut c_void,
            &mut nv as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_fwht256_inplace ABI.
        unsafe {
            k.fwht256_inplace.launch((n_vecs as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            k.fwht256_inplace.launch((n_vecs as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
        }
        let mut x2 = vec![0.0f32; x0.len()];
        d_x.download_async(&mut x2, stream)?;
        stream.synchronize()?;
        for i in 0..x0.len() {
            if (x2[i] - x0[i]).abs() > 1e-4 {
                return Err(format!("fwht256 involution failed i={i} got={} ref={}", x2[i], x0[i]));
            }
        }
    }

    {
        let d_dim = 128usize;
        let hc = 4usize;
        let hc_lr = 64usize;
        let mut w_bf16 = vec![0u16; hc * d_dim * hc_lr];
        let mut lo_f32 = vec![0.0f32; hc_lr];
        let mut xn_f32 = vec![0.0f32; hc * d_dim];
        for (i, w) in w_bf16.iter_mut().enumerate() {
            let v = (((i * 29 + 7) % 89) as f32 - 44.0) * 0.025;
            *w = (v.to_bits() >> 16) as u16;
        }
        for (i, v) in lo_f32.iter_mut().enumerate() {
            *v = (((i * 19 + 3) % 67) as f32 - 33.0) * 0.04;
        }
        for (i, v) in xn_f32.iter_mut().enumerate() {
            *v = (((i * 37 + 13) % 97) as f32 - 48.0) * 0.03;
        }
        let d_w = ctx.alloc_bytes(w_bf16.len() * 2)?;
        let d_lo = ctx.alloc_bytes(lo_f32.len() * 4)?;
        let d_xn = ctx.alloc_bytes(xn_f32.len() * 4)?;
        let d_mf = ctx.alloc_bytes(d_dim * 4)?;
        let d_mq = ctx.alloc_bytes((d_dim / 32) * Q8_1_BLOCK_BYTES)?;
        d_w.upload_async(&w_bf16, stream)?;
        d_lo.upload_async(&lo_f32, stream)?;
        d_xn.upload_async(&xn_f32, stream)?;
        {
            let mut wp = d_w.as_device_ptr();
            let mut lp = d_lo.as_device_ptr();
            let mut xnp = d_xn.as_device_ptr();
            let mut mfp = d_mf.as_device_ptr();
            let mut mqp = d_mq.as_device_ptr();
            let mut di = d_dim as i32;
            let mut hci = hc as i32;
            let mut lri = hc_lr as i32;
            let mut p = [
                &mut wp as *mut u64 as *mut c_void,
                &mut lp as *mut u64 as *mut c_void,
                &mut xnp as *mut u64 as *mut c_void,
                &mut mfp as *mut u64 as *mut c_void,
                &mut mqp as *mut u64 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut lri as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_hc_up_mix_bf16_q8_1_m1 ABI.
            unsafe {
                k.hc_up_mix_bf16_q8_1_m1.launch(
                    ((d_dim / 32) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        let mut got = vec![0.0f32; d_dim];
        d_mf.download_async(&mut got, stream)?;
        stream.synchronize()?;
        for j in 0..d_dim {
            let mut sum = 0.0f64;
            for c in 0..hc {
                let row = c * d_dim + j;
                let mut g = 0.0f64;
                for kk in 0..hc_lr {
                    let wv = f32::from_bits((w_bf16[row * hc_lr + kk] as u32) << 16) as f64;
                    g += wv * lo_f32[kk] as f64;
                }
                let sg = 1.0 / (1.0 + (-g).exp());
                sum += xn_f32[row] as f64 * sg;
            }
            let r_val = (sum / hc as f64) as f32;
            if (got[j] - r_val).abs() > 1e-3 * r_val.abs().max(1.0) {
                return Err(format!("hc_up_mix_bf16 parity failed j={j} gpu={} ref={r_val}", got[j]));
            }
        }
    }

    {
        let h_k = 2usize;
        let h_v = 4usize;
        let conv_ch = (2 * h_k + h_v) * 128;
        let eps = 1e-6f32;
        let mut qkv_in = vec![0.0f32; conv_ch];
        let mut conv_w = vec![0.0f32; conv_ch * 4];
        let mut conv_s = vec![0.0f32; 3 * conv_ch];
        let mut beta_raw = vec![0.0f32; h_v];
        let mut alpha_raw = vec![0.0f32; h_v];
        let mut dt_bias = vec![0.0f32; h_v];
        let mut ssm_a = vec![0.0f32; h_v];
        let mut z_in = vec![0.0f32; h_v * 128];
        let mut ssm_norm = vec![0.0f32; 128];
        let mut s_init = vec![0.0f32; h_v * 16384];
        for (i, v) in qkv_in.iter_mut().enumerate() {
            *v = (((i * 23 + 5) % 83) as f32 - 41.0) * 0.02;
        }
        for (i, v) in conv_w.iter_mut().enumerate() {
            *v = (((i * 17 + 11) % 71) as f32 - 35.0) * 0.015;
        }
        for (i, v) in conv_s.iter_mut().enumerate() {
            *v = (((i * 13 + 3) % 61) as f32 - 30.0) * 0.02;
        }
        for i in 0..h_v {
            beta_raw[i] = -0.3 + 0.25 * i as f32;
            alpha_raw[i] = -0.5 + 0.2 * i as f32;
            dt_bias[i] = 0.1 * (i as f32 + 1.0);
            ssm_a[i] = -0.15 - 0.05 * i as f32;
        }
        for (i, v) in z_in.iter_mut().enumerate() {
            *v = (((i * 31 + 9) % 73) as f32 - 36.0) * 0.04;
        }
        for (i, v) in ssm_norm.iter_mut().enumerate() {
            *v = 0.8 + 0.004 * i as f32;
        }
        for (i, v) in s_init.iter_mut().enumerate() {
            *v = (((i * 43 + 7) % 101) as f32 - 50.0) * 0.005;
        }

        let d_qi = ctx.alloc_bytes(qkv_in.len() * 4)?;
        let d_cw = ctx.alloc_bytes(conv_w.len() * 4)?;
        let d_cs1 = ctx.alloc_bytes(conv_s.len() * 4)?;
        let d_cs2 = ctx.alloc_bytes(conv_s.len() * 4)?;
        let d_qo1 = ctx.alloc_bytes(conv_ch * 4)?;
        let d_qo2 = ctx.alloc_bytes(conv_ch * 4)?;
        let d_br = ctx.alloc_bytes(h_v * 4)?;
        let d_ar = ctx.alloc_bytes(h_v * 4)?;
        let d_db = ctx.alloc_bytes(h_v * 4)?;
        let d_sa = ctx.alloc_bytes(h_v * 4)?;
        let d_b1 = ctx.alloc_bytes(h_v * 4)?;
        let d_g1 = ctx.alloc_bytes(h_v * 4)?;
        let d_b2 = ctx.alloc_bytes(h_v * 4)?;
        let d_g2 = ctx.alloc_bytes(h_v * 4)?;
        let d_z = ctx.alloc_bytes(z_in.len() * 4)?;
        let d_sn = ctx.alloc_bytes(ssm_norm.len() * 4)?;
        let d_s1 = ctx.alloc_bytes(s_init.len() * 4)?;
        let d_s2 = ctx.alloc_bytes(s_init.len() * 4)?;
        let d_y1 = ctx.alloc_bytes(h_v * 128 * 4)?;
        let d_y2 = ctx.alloc_bytes(h_v * 128 * 4)?;
        let d_yq = ctx.alloc_bytes((h_v * 4) * Q8_1_BLOCK_BYTES)?;

        d_qi.upload_async(&qkv_in, stream)?;
        d_cw.upload_async(&conv_w, stream)?;
        d_cs1.upload_async(&conv_s, stream)?;
        d_cs2.upload_async(&conv_s, stream)?;
        d_br.upload_async(&beta_raw, stream)?;
        d_ar.upload_async(&alpha_raw, stream)?;
        d_db.upload_async(&dt_bias, stream)?;
        d_sa.upload_async(&ssm_a, stream)?;
        d_z.upload_async(&z_in, stream)?;
        d_sn.upload_async(&ssm_norm, stream)?;
        d_s1.upload_async(&s_init, stream)?;
        d_s2.upload_async(&s_init, stream)?;

        {
            let mut qi = d_qi.as_device_ptr();
            let mut cw = d_cw.as_device_ptr();
            let mut cs = d_cs1.as_device_ptr();
            let mut qo = d_qo1.as_device_ptr();
            let mut mi = 1i32;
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
                k.gdn_conv1d_silu.launch(
                    (((conv_ch + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
            let mut br = d_br.as_device_ptr();
            let mut ar = d_ar.as_device_ptr();
            let mut db = d_db.as_device_ptr();
            let mut sa = d_sa.as_device_ptr();
            let mut bo = d_b1.as_device_ptr();
            let mut go = d_g1.as_device_ptr();
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut e = eps;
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
                &mut e as *mut f32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_l2norm_qk_and_gates ABI.
            unsafe {
                k.gdn_l2norm_qk_and_gates.launch(
                    ((2 * h_k + 1) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p2,
                )?;
            }
            let mut sp = d_s1.as_device_ptr();
            let mut oo = d_y1.as_device_ptr();
            let mut ti = 0i32;
            let mut rm = 0i32;
            let mut p3 = [
                &mut qo as *mut u64 as *mut c_void,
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
                    &mut p3,
                )?;
            }
            let mut zi = d_z.as_device_ptr();
            let mut sn = d_sn.as_device_ptr();
            let mut yq = 0u64;
            let mut gsilu = 0i32;
            let mut p4 = [
                &mut oo as *mut u64 as *mut c_void,
                &mut zi as *mut u64 as *mut c_void,
                &mut sn as *mut u64 as *mut c_void,
                &mut oo as *mut u64 as *mut c_void,
                &mut yq as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut e as *mut f32 as *mut c_void,
                &mut gsilu as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_gated_rmsnorm_q8_1 ABI.
            unsafe {
                k.gdn_gated_rmsnorm_q8_1.launch((h_v as u32, 1, 1), (128, 1, 1), 0, stream, &mut p4)?;
            }
        }

        {
            let mut qi = d_qi.as_device_ptr();
            let mut cw = d_cw.as_device_ptr();
            let mut cs = d_cs2.as_device_ptr();
            let mut qo = d_qo2.as_device_ptr();
            let mut br = d_br.as_device_ptr();
            let mut ar = d_ar.as_device_ptr();
            let mut db = d_db.as_device_ptr();
            let mut sa = d_sa.as_device_ptr();
            let mut bo = d_b2.as_device_ptr();
            let mut go = d_g2.as_device_ptr();
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut cc = conv_ch as i32;
            let mut e = eps;
            let mut p1 = [
                &mut qi as *mut u64 as *mut c_void,
                &mut cw as *mut u64 as *mut c_void,
                &mut cs as *mut u64 as *mut c_void,
                &mut qo as *mut u64 as *mut c_void,
                &mut br as *mut u64 as *mut c_void,
                &mut ar as *mut u64 as *mut c_void,
                &mut db as *mut u64 as *mut c_void,
                &mut sa as *mut u64 as *mut c_void,
                &mut bo as *mut u64 as *mut c_void,
                &mut go as *mut u64 as *mut c_void,
                &mut hki as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
                &mut e as *mut f32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_conv1d_silu_l2_gates_m1 ABI.
            unsafe {
                k.gdn_conv1d_silu_l2_gates_m1.launch(
                    ((2 * h_k + h_v + 1) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p1,
                )?;
            }
            let mut zi = d_z.as_device_ptr();
            let mut sn = d_sn.as_device_ptr();
            let mut sp = d_s2.as_device_ptr();
            let mut yf = d_y2.as_device_ptr();
            let mut yq = d_yq.as_device_ptr();
            let mut gsilu = 0i32;
            let mut p2 = [
                &mut qo as *mut u64 as *mut c_void,
                &mut bo as *mut u64 as *mut c_void,
                &mut go as *mut u64 as *mut c_void,
                &mut zi as *mut u64 as *mut c_void,
                &mut sn as *mut u64 as *mut c_void,
                &mut sp as *mut u64 as *mut c_void,
                &mut yf as *mut u64 as *mut c_void,
                &mut yq as *mut u64 as *mut c_void,
                &mut hki as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
                &mut e as *mut f32 as *mut c_void,
                &mut gsilu as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_step_norm_gate_q8_m1 ABI.
            unsafe {
                k.gdn_step_norm_gate_q8_m1.launch(
                    (h_v as u32, 1, 1),
                    (512, 1, 1),
                    0,
                    stream,
                    &mut p2,
                )?;
            }
        }
        let mut y1 = vec![0.0f32; h_v * 128];
        let mut y2 = vec![0.0f32; h_v * 128];
        d_y1.download_async(&mut y1, stream)?;
        d_y2.download_async(&mut y2, stream)?;
        stream.synchronize()?;
        for i in 0..y1.len() {
            if (y1[i] - y2[i]).abs() > 1e-4 * y1[i].abs().max(1.0) {
                return Err(format!("fused GDN m1 parity failed i={i} fused={} ref={}", y2[i], y1[i]));
            }
        }
    }

    {
        let m_len = 77usize;
        let h_k = 2usize;
        let h_v = 4usize;
        let conv_ch = (2 * h_k + h_v) * 128;
        let n_chunks = (m_len + 31) / 32;
        let mut qkv = vec![0.0f32; m_len * conv_ch];
        let mut beta = vec![0.0f32; m_len * h_v];
        let mut g_dec = vec![0.0f32; m_len * h_v];
        let mut s_init = vec![0.0f32; h_v * 16384];
        for t in 0..m_len {
            for hk in 0..h_k {
                let mut nq = 0.0f32;
                let mut nk = 0.0f32;
                for d_i in 0..128 {
                    let qv = ((((t * 17 + hk * 31 + d_i * 7) % 61) as f32) - 30.0) * 0.03;
                    let kv = ((((t * 13 + hk * 29 + d_i * 11) % 67) as f32) - 33.0) * 0.03;
                    qkv[t * conv_ch + hk * 128 + d_i] = qv;
                    qkv[t * conv_ch + (h_k + hk) * 128 + d_i] = kv;
                    nq += qv * qv;
                    nk += kv * kv;
                }
                let iq = (nq + 1e-6).sqrt().recip();
                let ik = (nk + 1e-6).sqrt().recip();
                for d_i in 0..128 {
                    qkv[t * conv_ch + hk * 128 + d_i] *= iq;
                    qkv[t * conv_ch + (h_k + hk) * 128 + d_i] *= ik;
                }
            }
            for hv in 0..h_v {
                for d_i in 0..128 {
                    qkv[t * conv_ch + (2 * h_k + hv) * 128 + d_i] =
                        ((((t * 19 + hv * 23 + d_i * 5) % 53) as f32) - 26.0) * 0.025;
                }
                beta[t * h_v + hv] = 0.15 + 0.07 * ((t + hv) % 5) as f32;
                g_dec[t * h_v + hv] = -0.02 - 0.015 * ((t * 3 + hv) % 7) as f32;
            }
        }
        for (i, v) in s_init.iter_mut().enumerate() {
            *v = (((i * 19 + 5) % 79) as f32 - 39.0) * 0.004;
        }

        let d_qkv = ctx.alloc_bytes(qkv.len() * 4)?;
        let d_b = ctx.alloc_bytes(beta.len() * 4)?;
        let d_g = ctx.alloc_bytes(g_dec.len() * 4)?;
        let d_s_ref = ctx.alloc_bytes(s_init.len() * 4)?;
        let d_s_wy = ctx.alloc_bytes(s_init.len() * 4)?;
        let d_o_ref = ctx.alloc_bytes(m_len * h_v * 128 * 4)?;
        let d_o_wy = ctx.alloc_bytes(m_len * h_v * 128 * 4)?;
        let d_w = ctx.alloc_bytes(n_chunks * h_v * 32 * 128 * 4)?;
        let d_u = ctx.alloc_bytes(n_chunks * h_v * 32 * 128 * 4)?;
        let d_gcs = ctx.alloc_bytes(n_chunks * h_v * 32 * 4)?;
        let d_qk = ctx.alloc_bytes(n_chunks * h_v * 32 * 32 * 4)?;

        d_qkv.upload_async(&qkv, stream)?;
        d_b.upload_async(&beta, stream)?;
        d_g.upload_async(&g_dec, stream)?;
        d_s_ref.upload_async(&s_init, stream)?;
        d_s_wy.upload_async(&s_init, stream)?;

        for t in 0..m_len {
            let mut qs = d_qkv.as_device_ptr();
            let mut bo = d_b.as_device_ptr();
            let mut go = d_g.as_device_ptr();
            let mut sp = d_s_ref.as_device_ptr();
            let mut oo = d_o_ref.as_device_ptr();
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
        {
            let mut pq = d_qkv.as_device_ptr();
            let mut pb = d_b.as_device_ptr();
            let mut pg = d_g.as_device_ptr();
            let mut pw = d_w.as_device_ptr();
            let mut pu = d_u.as_device_ptr();
            let mut pgc = d_gcs.as_device_ptr();
            let mut pqk = d_qk.as_device_ptr();
            let mut mi = m_len as i32;
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut cc = conv_ch as i32;
            let mut p1 = [
                &mut pq as *mut u64 as *mut c_void,
                &mut pb as *mut u64 as *mut c_void,
                &mut pg as *mut u64 as *mut c_void,
                &mut pw as *mut u64 as *mut c_void,
                &mut pu as *mut u64 as *mut c_void,
                &mut pgc as *mut u64 as *mut c_void,
                &mut pqk as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hki as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_chunk_prep_32 ABI.
            unsafe {
                k.gdn_chunk_prep_32.launch(
                    (n_chunks as u32, h_v as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p1,
                )?;
            }
            let mut ps = d_s_wy.as_device_ptr();
            let mut po = d_o_wy.as_device_ptr();
            let mut p2 = [
                &mut pq as *mut u64 as *mut c_void,
                &mut pw as *mut u64 as *mut c_void,
                &mut pu as *mut u64 as *mut c_void,
                &mut pgc as *mut u64 as *mut c_void,
                &mut pqk as *mut u64 as *mut c_void,
                &mut ps as *mut u64 as *mut c_void,
                &mut po as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hki as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_chunk_scan_32 ABI.
            unsafe {
                k.gdn_chunk_scan_32.launch(
                    (h_v as u32, 8, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p2,
                )?;
            }
        }
        let mut o_ref = vec![0.0f32; m_len * h_v * 128];
        let mut o_wy = vec![0.0f32; m_len * h_v * 128];
        let mut s_ref = vec![0.0f32; s_init.len()];
        let mut s_wy = vec![0.0f32; s_init.len()];
        d_o_ref.download_async(&mut o_ref, stream)?;
        d_o_wy.download_async(&mut o_wy, stream)?;
        d_s_ref.download_async(&mut s_ref, stream)?;
        d_s_wy.download_async(&mut s_wy, stream)?;
        stream.synchronize()?;
        for i in 0..o_ref.len() {
            if (o_ref[i] - o_wy[i]).abs() > 2e-4 * o_ref[i].abs().max(1.0) {
                return Err(format!("gdn_chunk_32 o parity failed i={i} wy={} ref={}", o_wy[i], o_ref[i]));
            }
        }
        for i in 0..s_ref.len() {
            if (s_ref[i] - s_wy[i]).abs() > 2e-4 * s_ref[i].abs().max(1.0) {
                return Err(format!("gdn_chunk_32 S parity failed i={i} wy={} ref={}", s_wy[i], s_ref[i]));
            }
        }
    }

    {
        let n_kv = 137usize;
        let m_q = 4usize;
        let start_pos = n_kv - m_q;
        let h_q = 12usize;
        let h_kv = 1usize;
        let hd = 256usize;
        let row_bytes = h_kv * 2 * 272;
        let mut kv_raw = vec![0u8; n_kv * row_bytes];
        fill_pseudo_random_bytes(0x9123, &mut kv_raw);
        for row in kv_raw.chunks_exact_mut(row_bytes) {
            for b in 0..(h_kv * 2 * 8) {
                let off = b * 34;
                row[off..off + 2].copy_from_slice(&f32_to_f16(0.015).to_le_bytes());
            }
        }
        let mut q_host = vec![0.0f32; m_q * h_q * hd];
        let mut g_host = vec![0.0f32; m_q * h_q * hd];
        for i in 0..q_host.len() {
            q_host[i] = (((i * 29 + 11) % 79) as f32 - 39.0) * 0.03;
            g_host[i] = (((i * 17 + 7) % 67) as f32 - 33.0) * 0.04;
        }
        let d_kv = ctx.alloc_bytes(kv_raw.len())?;
        let d_q = ctx.alloc_bytes(q_host.len() * 4)?;
        let d_g = ctx.alloc_bytes(g_host.len() * 4)?;
        let d_tc_out = ctx.alloc_bytes(q_host.len() * 4)?;
        let d_gqa_po = ctx.alloc_bytes(h_q * 8 * hd * 4)?;
        let d_gqa_pml = ctx.alloc_bytes(h_q * 8 * 2 * 4)?;
        let d_gqa_out = ctx.alloc_bytes(h_q * hd * 4)?;
        let d_ref_out = ctx.alloc_bytes(h_q * hd * 4)?;
        d_kv.upload_async(&kv_raw, stream)?;
        d_q.upload_async(&q_host, stream)?;
        d_g.upload_async(&g_host, stream)?;

        {
            let mut qp = d_q.as_device_ptr();
            let mut gp = d_g.as_device_ptr();
            let mut kvp = d_kv.as_device_ptr();
            let mut hkvp = 0u64;
            let mut ptp = 0u64;
            let mut gbp = 0u64;
            let mut ao = d_tc_out.as_device_ptr();
            let mut mi = m_q as i32;
            let mut sp = start_pos as i32;
            let mut hqi = h_q as i32;
            let mut hkvi = h_kv as i32;
            let mut kb = 512i32;
            let mut p = [
                &mut qp as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut kvp as *mut u64 as *mut c_void,
                &mut hkvp as *mut u64 as *mut c_void,
                &mut ptp as *mut u64 as *mut c_void,
                &mut gbp as *mut u64 as *mut c_void,
                &mut ao as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut sp as *mut i32 as *mut c_void,
                &mut hqi as *mut i32 as *mut c_void,
                &mut hkvi as *mut i32 as *mut c_void,
                &mut kb as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_prompt_attn_tc_sm75 ABI.
            unsafe {
                k.qsa_prompt_attn_tc_sm75.launch(
                    (m_q as u32, h_kv as u32, 1),
                    (128, 1, 1),
                    QSA_PROMPT_ATTN_SMEM_BYTES,
                    stream,
                    &mut p,
                )?;
            }
        }
        let mut tc_out = vec![0.0f32; q_host.len()];
        d_tc_out.download_async(&mut tc_out, stream)?;

        let qi_last = m_q - 1;
        {
            let mut qp = d_q.as_device_ptr() + (qi_last * h_q * hd * 4) as u64;
            let mut kvp = d_kv.as_device_ptr();
            let mut hkvp = 0u64;
            let mut ptp = 0u64;
            let mut cp = 0u64;
            let mut dsp = 0u64;
            let mut po = d_gqa_po.as_device_ptr();
            let mut pml = d_gqa_pml.as_device_ptr();
            let mut hqi = h_q as i32;
            let mut hkvi = h_kv as i32;
            let mut nc = n_kv as i32;
            let mut ns = 8i32;
            let mut p = [
                &mut qp as *mut u64 as *mut c_void,
                &mut kvp as *mut u64 as *mut c_void,
                &mut hkvp as *mut u64 as *mut c_void,
                &mut ptp as *mut u64 as *mut c_void,
                &mut cp as *mut u64 as *mut c_void,
                &mut dsp as *mut u64 as *mut c_void,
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
                    (h_kv as u32, 8, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
            let mut gp = d_g.as_device_ptr() + (qi_last * h_q * hd * 4) as u64;
            let mut of = d_gqa_out.as_device_ptr();
            let mut oq = 0u64;
            let mut p2 = [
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
                k.qsa_split_reduce_gate_q8.launch((h_q as u32, 1, 1), (256, 1, 1), 0, stream, &mut p2)?;
            }

            let mut p3 = [
                &mut qp as *mut u64 as *mut c_void,
                &mut kvp as *mut u64 as *mut c_void,
                &mut cp as *mut u64 as *mut c_void,
                &mut po as *mut u64 as *mut c_void,
                &mut pml as *mut u64 as *mut c_void,
                &mut hqi as *mut i32 as *mut c_void,
                &mut hkvi as *mut i32 as *mut c_void,
                &mut nc as *mut i32 as *mut c_void,
                &mut ns as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_decode_q8_splitk ABI.
            unsafe {
                k.qsa_decode_q8_splitk.launch((h_q as u32, 8, 1), (256, 1, 1), 0, stream, &mut p3)?;
            }
            let mut of_r = d_ref_out.as_device_ptr();
            let mut p4 = [
                &mut po as *mut u64 as *mut c_void,
                &mut pml as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut of_r as *mut u64 as *mut c_void,
                &mut oq as *mut u64 as *mut c_void,
                &mut hqi as *mut i32 as *mut c_void,
                &mut ns as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_split_reduce_gate_q8 ABI.
            unsafe {
                k.qsa_split_reduce_gate_q8.launch((h_q as u32, 1, 1), (256, 1, 1), 0, stream, &mut p4)?;
            }
        }
        let mut gqa_out = vec![0.0f32; h_q * hd];
        let mut ref_out = vec![0.0f32; h_q * hd];
        d_gqa_out.download_async(&mut gqa_out, stream)?;
        d_ref_out.download_async(&mut ref_out, stream)?;
        stream.synchronize()?;
        for i in 0..(h_q * hd) {
            if (gqa_out[i] - ref_out[i]).abs() > 1e-4 {
                return Err(format!("qsa_decode_gqa parity failed i={i} gqa={} ref={}", gqa_out[i], ref_out[i]));
            }
            let tc_v = tc_out[qi_last * h_q * hd + i];
            if (tc_v - ref_out[i]).abs() > 3e-3 * ref_out[i].abs().max(1.0) {
                return Err(format!("qsa_prompt_attn_tc parity failed i={i} tc={tc_v} ref={}", ref_out[i]));
            }
        }
    }

    {
        let n_blocks = 2300usize;
        let k_blk = 512usize;
        let mut scores = vec![0.0f32; n_blocks];
        for (i, s) in scores.iter_mut().enumerate() {
            *s = (((i * 199 + 37) % 2309) as f32) * 0.01 - 5.0;
        }
        let d_sc = ctx.alloc_bytes(n_blocks * 4)?;
        let d_blks = ctx.alloc_bytes(k_blk * 4)?;
        let d_cells = ctx.alloc_bytes((k_blk * 4 + 3) * 4)?;
        d_sc.upload_async(&scores, stream)?;
        {
            let mut sc = d_sc.as_device_ptr();
            let mut ob = d_blks.as_device_ptr();
            let mut nq = 1i32;
            let mut nb = n_blocks as i32;
            let mut st = n_blocks as i32;
            let mut kb = k_blk as i32;
            let mut p = [
                &mut sc as *mut u64 as *mut c_void,
                &mut ob as *mut u64 as *mut c_void,
                &mut nq as *mut i32 as *mut c_void,
                &mut nb as *mut i32 as *mut c_void,
                &mut st as *mut i32 as *mut c_void,
                &mut kb as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_topk_sample_batch ABI.
            unsafe {
                k.qsa_idx_topk_sample_batch.launch(
                    (1, 1, 1),
                    (256, 1, 1),
                    QSA_TOPK_SAMPLE_BATCH_SMEM_BYTES,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut sc = d_sc.as_device_ptr();
            let mut oc = d_cells.as_device_ptr();
            let mut dsp = 0u64;
            let mut kb = k_blk as i32;
            let mut qfb = (n_blocks * 4 + 1) as i32;
            let mut p = [
                &mut sc as *mut u64 as *mut c_void,
                &mut oc as *mut u64 as *mut c_void,
                &mut dsp as *mut u64 as *mut c_void,
                &mut kb as *mut i32 as *mut c_void,
                &mut qfb as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_topk_sample_step ABI.
            unsafe {
                k.qsa_idx_topk_sample_step.launch(
                    (1, 1, 1),
                    (256, 1, 1),
                    QSA_TOPK_SAMPLE_STEP_SMEM_BYTES,
                    stream,
                    &mut p,
                )?;
            }
        }
        let mut got_blks = vec![0i32; k_blk];
        let mut got_cells = vec![0i32; k_blk * 4 + 3];
        d_blks.download_async(&mut got_blks, stream)?;
        d_cells.download_async(&mut got_cells, stream)?;
        stream.synchronize()?;
        let mut sorted = scores.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let kth = sorted[k_blk - 1];
        let mut seen = vec![false; n_blocks];
        for &b in &got_blks {
            if b < 0 || (b as usize) >= n_blocks || seen[b as usize] || scores[b as usize] < kth {
                return Err(format!("topk_sample_batch invalid blk={b} kth={kth}"));
            }
            seen[b as usize] = true;
        }
        if got_cells[k_blk * 4] != (n_blocks * 4) as i32
            || got_cells[k_blk * 4 + 1] != (n_blocks * 4 + 1) as i32
            || got_cells[k_blk * 4 + 2] != -1
        {
            return Err("topk_sample_step tail cell mismatch".to_string());
        }
    }

    {
        let n_blocks = 62_500usize;
        let k_blk = 512usize;
        let mut scores = vec![0.0f32; n_blocks];
        for (i, s) in scores.iter_mut().enumerate() {
            *s = (((i * 2654435761usize) >> 12) % 100_003) as f32 * 0.001 - 25.0;
        }
        let d_sc = ctx.alloc_bytes(n_blocks * 4)?;
        let d_blks = ctx.alloc_bytes(k_blk * 4)?;
        d_sc.upload_async(&scores, stream)?;
        let mut sc = d_sc.as_device_ptr();
        let mut ob = d_blks.as_device_ptr();
        let mut nq = 1i32;
        let mut nb = n_blocks as i32;
        let mut st = n_blocks as i32;
        let mut kb = k_blk as i32;
        let mut p = [
            &mut sc as *mut u64 as *mut c_void,
            &mut ob as *mut u64 as *mut c_void,
            &mut nq as *mut i32 as *mut c_void,
            &mut nb as *mut i32 as *mut c_void,
            &mut st as *mut i32 as *mut c_void,
            &mut kb as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_qsa_idx_topk_sample_batch ABI.
        unsafe {
            k.qsa_idx_topk_sample_batch.launch(
                (1, 1, 1),
                (256, 1, 1),
                QSA_TOPK_SAMPLE_BATCH_SMEM_BYTES,
                stream,
                &mut p,
            )?;
        }
        let mut got_blks = vec![0i32; k_blk];
        d_blks.download_async(&mut got_blks, stream)?;
        stream.synchronize()?;
        let mut sorted = scores.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let kth = sorted[k_blk - 1];
        let mut seen = vec![false; n_blocks];
        for &b in &got_blks {
            if b < 0 || (b as usize) >= n_blocks || seen[b as usize] || scores[b as usize] < kth {
                return Err(format!("topk_sample_batch_250k invalid blk={b} kth={kth}"));
            }
            seen[b as usize] = true;
        }
    }

    {
        let n_q = 7usize;
        let n_blocks = 131usize;
        let start_q_pos = (n_blocks - 3) * 4;
        let mut q_idx = vec![0.0f32; n_q * 512];
        for (i, v) in q_idx.iter_mut().enumerate() {
            *v = (((i * 43 + 17) % 101) as f32 - 50.0) * 0.03;
        }
        let mut k_pool = vec![0u16; n_blocks * 128];
        for (i, v) in k_pool.iter_mut().enumerate() {
            let f = (((i * 29 + 13) % 89) as f32 - 44.0) * 0.03;
            *v = f32_to_f16(f);
        }
        let d_q = ctx.alloc_bytes(q_idx.len() * 4)?;
        let d_k = ctx.alloc_bytes(k_pool.len() * 2)?;
        let d_sc_ref = ctx.alloc_bytes(n_q * n_blocks * 4)?;
        let d_sc_tc = ctx.alloc_bytes(n_q * n_blocks * 4)?;
        d_q.upload_async(&q_idx, stream)?;
        d_k.upload_async(&k_pool, stream)?;
        {
            let mut qp = d_q.as_device_ptr();
            let mut kp = d_k.as_device_ptr();
            let mut so = d_sc_ref.as_device_ptr();
            let mut nqi = n_q as i32;
            let mut nbi = n_blocks as i32;
            let mut sqp = start_q_pos as i32;
            let mut p = [
                &mut qp as *mut u64 as *mut c_void,
                &mut kp as *mut u64 as *mut c_void,
                &mut so as *mut u64 as *mut c_void,
                &mut nqi as *mut i32 as *mut c_void,
                &mut nbi as *mut i32 as *mut c_void,
                &mut sqp as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_score_blocks_batch ABI.
            unsafe {
                k.qsa_idx_score_blocks_batch.launch(
                    (((n_blocks + 7) / 8) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut qp = d_q.as_device_ptr();
            let mut kp = d_k.as_device_ptr();
            let mut so = d_sc_tc.as_device_ptr();
            let mut nqi = n_q as i32;
            let mut nbi = n_blocks as i32;
            let mut sqp = start_q_pos as i32;
            let mut p = [
                &mut qp as *mut u64 as *mut c_void,
                &mut kp as *mut u64 as *mut c_void,
                &mut so as *mut u64 as *mut c_void,
                &mut nqi as *mut i32 as *mut c_void,
                &mut nbi as *mut i32 as *mut c_void,
                &mut sqp as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_score_blocks_tc_sm75 ABI.
            unsafe {
                k.qsa_idx_score_blocks_tc_sm75.launch(
                    (((n_blocks + 31) / 32) as u32, ((n_q + 3) / 4) as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        let mut ref_sc = vec![0.0f32; n_q * n_blocks];
        let mut tc_sc = vec![0.0f32; n_q * n_blocks];
        d_sc_ref.download_async(&mut ref_sc, stream)?;
        d_sc_tc.download_async(&mut tc_sc, stream)?;
        stream.synchronize()?;
        for i in 0..ref_sc.len() {
            if ref_sc[i] < -1e29f32 {
                if tc_sc[i] > -1e29f32 {
                    return Err(format!("qsa_idx_score_tc mask mismatch i={i} tc={}", tc_sc[i]));
                }
            } else {
                let tol = 3e-3f32 * ref_sc[i].abs().max(1.0);
                if (tc_sc[i] - ref_sc[i]).abs() > tol {
                    return Err(format!(
                        "qsa_idx_score_tc parity failed i={i} tc={} ref={}",
                        tc_sc[i], ref_sc[i]
                    ));
                }
            }
        }
    }

    {
        let d_dim = 256usize;
        let hc = 4usize;
        let hc_lr = 128usize;
        let n_rows = hc * d_dim;
        let nb = hc_lr / 32;
        let mut raw_q8 = vec![0u8; n_rows * nb * 34];
        fill_pseudo_random_bytes(0x5a5a, &mut raw_q8);
        sanitize_fp16_scales(GgmlType::Q8_0, &mut raw_q8, hc_lr);
        let n_blks = n_rows * nb;
        let mut soa_q8 = vec![0u8; raw_q8.len()];
        let (qs_all, d_all) = soa_q8.split_at_mut(n_blks * 32);
        for b in 0..n_blks {
            let src = &raw_q8[b * 34..(b + 1) * 34];
            d_all[b * 2..b * 2 + 2].copy_from_slice(&src[0..2]);
            qs_all[b * 32..(b + 1) * 32].copy_from_slice(&src[2..34]);
        }
        let mut lo_h = vec![0.0f32; hc_lr];
        for (i, v) in lo_h.iter_mut().enumerate() {
            *v = (((i * 23 + 7) % 67) as f32 - 33.0) * 0.04;
        }
        let mut lo_q_f32 = vec![0.0f32; hc_lr];
        for b in 0..nb {
            let blk = &lo_h[b * 32..(b + 1) * 32];
            let amax = blk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let d_s = amax / 127.0f32;
            let id_s = if d_s > 0.0f32 { 127.0f32 / amax } else { 0.0f32 };
            for j in 0..32 {
                let q = (blk[j] * id_s).round_ties_even().clamp(-127.0, 127.0) as i32;
                lo_q_f32[b * 32 + j] = (q as f32) * d_s;
            }
        }
        let mut xn_h = vec![0.0f32; hc * d_dim];
        for (i, v) in xn_h.iter_mut().enumerate() {
            *v = (((i * 31 + 5) % 83) as f32 - 41.0) * 0.03;
        }
        let mut ref_mix = vec![0.0f32; d_dim];
        let mut w_row = vec![0.0f32; hc_lr];
        for j in 0..d_dim {
            let mut sum = 0.0f32;
            for c in 0..hc {
                let r = c * d_dim + j;
                dequantize_row_f32_any(
                    GgmlType::Q8_0,
                    &raw_q8[r * nb * 34..(r + 1) * nb * 34],
                    &mut w_row,
                );
                let mut dot = 0.0f64;
                for kk in 0..hc_lr {
                    dot += (w_row[kk] as f64) * (lo_q_f32[kk] as f64);
                }
                let sig = 1.0f32 / (1.0f32 + (-(dot as f32)).exp());
                sum += xn_h[c * d_dim + j] * sig;
            }
            ref_mix[j] = sum / (hc as f32);
        }
        let d_w = ctx.alloc_bytes(soa_q8.len())?;
        let d_lo = ctx.alloc_bytes(lo_h.len() * 4)?;
        let d_xn = ctx.alloc_bytes(xn_h.len() * 4)?;
        let d_mf = ctx.alloc_bytes(d_dim * 4)?;
        let d_mq = ctx.alloc_bytes((d_dim / 32) * Q8_1_BLOCK_BYTES)?;
        d_w.upload_async(&soa_q8, stream)?;
        d_lo.upload_async(&lo_h, stream)?;
        d_xn.upload_async(&xn_h, stream)?;
        let mut wp = d_w.as_device_ptr();
        let mut lp = d_lo.as_device_ptr();
        let mut xnp = d_xn.as_device_ptr();
        let mut mf = d_mf.as_device_ptr();
        let mut mq = d_mq.as_device_ptr();
        let mut di_v = d_dim as i32;
        let mut hci = hc as i32;
        let mut lri = hc_lr as i32;
        let mut p = [
            &mut wp as *mut u64 as *mut c_void,
            &mut lp as *mut u64 as *mut c_void,
            &mut xnp as *mut u64 as *mut c_void,
            &mut mf as *mut u64 as *mut c_void,
            &mut mq as *mut u64 as *mut c_void,
            &mut di_v as *mut i32 as *mut c_void,
            &mut hci as *mut i32 as *mut c_void,
            &mut lri as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_hc_up_mix_q8_0_q8_1_m1 ABI.
        unsafe {
            k.hc_up_mix_q8_0_q8_1_m1.launch(
                ((d_dim / 32) as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut p,
            )?;
        }
        let mut got_mix = vec![0.0f32; d_dim];
        d_mf.download_async(&mut got_mix, stream)?;
        stream.synchronize()?;
        for j in 0..d_dim {
            if (got_mix[j] - ref_mix[j]).abs() > 1e-4 * ref_mix[j].abs().max(1.0) {
                return Err(format!(
                    "hc_up_mix_q8_0_soa parity failed j={j} got={} ref={}",
                    got_mix[j], ref_mix[j]
                ));
            }
        }

        let m_mt = 4usize;
        let mut lo_mt = vec![0.0f32; m_mt * hc_lr];
        let mut lo_mt_q = vec![0.0f32; m_mt * hc_lr];
        for tm in 0..m_mt {
            for i in 0..hc_lr {
                lo_mt[tm * hc_lr + i] = (((tm * 53 + i * 23 + 7) % 67) as f32 - 33.0) * 0.04;
            }
            for b in 0..nb {
                let blk = &lo_mt[tm * hc_lr + b * 32..tm * hc_lr + (b + 1) * 32];
                let amax = blk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                let d_s = amax / 127.0f32;
                let id_s = if d_s > 0.0f32 { 127.0f32 / amax } else { 0.0f32 };
                for j in 0..32 {
                    let q = (blk[j] * id_s).round_ties_even().clamp(-127.0, 127.0) as i32;
                    lo_mt_q[tm * hc_lr + b * 32 + j] = (q as f32) * d_s;
                }
            }
        }
        let mut xn_mt = vec![0.0f32; m_mt * hc * d_dim];
        for (i, v) in xn_mt.iter_mut().enumerate() {
            *v = (((i * 31 + 17) % 83) as f32 - 41.0) * 0.03;
        }
        let mut ref_mt = vec![0.0f32; m_mt * d_dim];
        for tm in 0..m_mt {
            for j in 0..d_dim {
                let mut sum = 0.0f32;
                for c in 0..hc {
                    let r = c * d_dim + j;
                    dequantize_row_f32_any(
                        GgmlType::Q8_0,
                        &raw_q8[r * nb * 34..(r + 1) * nb * 34],
                        &mut w_row,
                    );
                    let mut dot = 0.0f64;
                    for kk in 0..hc_lr {
                        dot += (w_row[kk] as f64) * (lo_mt_q[tm * hc_lr + kk] as f64);
                    }
                    let sig = 1.0f32 / (1.0f32 + (-(dot as f32)).exp());
                    sum += xn_mt[(tm * hc + c) * d_dim + j] * sig;
                }
                ref_mt[tm * d_dim + j] = sum / (hc as f32);
            }
        }
        let d_lo_mt = ctx.alloc_bytes(lo_mt.len() * 4)?;
        let d_xn_mt = ctx.alloc_bytes(xn_mt.len() * 4)?;
        let d_mf_mt = ctx.alloc_bytes(m_mt * d_dim * 4)?;
        let d_mq_mt = ctx.alloc_bytes(m_mt * (d_dim / 32) * Q8_1_BLOCK_BYTES)?;
        d_lo_mt.upload_async(&lo_mt, stream)?;
        d_xn_mt.upload_async(&xn_mt, stream)?;
        let mut wp2 = d_w.as_device_ptr();
        let mut lp2 = d_lo_mt.as_device_ptr();
        let mut xnp2 = d_xn_mt.as_device_ptr();
        let mut mf2 = d_mf_mt.as_device_ptr();
        let mut mq2 = d_mq_mt.as_device_ptr();
        let mut mi2 = m_mt as i32;
        let mut p2 = [
            &mut wp2 as *mut u64 as *mut c_void,
            &mut lp2 as *mut u64 as *mut c_void,
            &mut xnp2 as *mut u64 as *mut c_void,
            &mut mf2 as *mut u64 as *mut c_void,
            &mut mq2 as *mut u64 as *mut c_void,
            &mut mi2 as *mut i32 as *mut c_void,
            &mut di_v as *mut i32 as *mut c_void,
            &mut hci as *mut i32 as *mut c_void,
            &mut lri as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_hc_up_mix_q8_0_q8_1_mt ABI.
        unsafe {
            k.hc_up_mix_q8_0_q8_1_mt.launch(
                ((d_dim / 32) as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut p2,
            )?;
        }
        let mut got_mt = vec![0.0f32; m_mt * d_dim];
        d_mf_mt.download_async(&mut got_mt, stream)?;
        stream.synchronize()?;
        for idx in 0..ref_mt.len() {
            if (got_mt[idx] - ref_mt[idx]).abs() > 1e-4 * ref_mt[idx].abs().max(1.0) {
                return Err(format!(
                    "hc_up_mix_q8_0_mt(m=4) parity failed idx={idx} got={} ref={}",
                    got_mt[idx], ref_mt[idx]
                ));
            }
        }
    }

    {
        let qfn_d = 2560usize;
        let qfn_hc = 4usize;
        let qfn_lr = 320usize;
        let qfn_rows = qfn_hc * qfn_d;
        let nb = qfn_lr / 32;
        let mut raw_q8 = vec![0u8; qfn_rows * nb * 34];
        fill_pseudo_random_bytes(0x7c80, &mut raw_q8);
        sanitize_fp16_scales(GgmlType::Q8_0, &mut raw_q8, qfn_lr);
        let n_blks = qfn_rows * nb;
        let mut soa_q8 = vec![0u8; raw_q8.len()];
        let (qs_all, d_all) = soa_q8.split_at_mut(n_blks * 32);
        for b in 0..n_blks {
            let src = &raw_q8[b * 34..(b + 1) * 34];
            d_all[b * 2..b * 2 + 2].copy_from_slice(&src[0..2]);
            qs_all[b * 32..(b + 1) * 32].copy_from_slice(&src[2..34]);
        }
        let mut w_deq = vec![0.0f32; qfn_rows * qfn_lr];
        for r in 0..qfn_rows {
            dequantize_row_f32_any(
                GgmlType::Q8_0,
                &raw_q8[r * nb * 34..(r + 1) * nb * 34],
                &mut w_deq[r * qfn_lr..(r + 1) * qfn_lr],
            );
        }
        let d_w = ctx.alloc_bytes(soa_q8.len())?;
        d_w.upload_async(&soa_q8, stream)?;

        for &m_mt in &[7usize, 8usize] {
            let mut lo_mt = vec![0.0f32; m_mt * qfn_lr];
            let mut lo_mt_q = vec![0.0f32; m_mt * qfn_lr];
            for tm in 0..m_mt {
                for i in 0..qfn_lr {
                    lo_mt[tm * qfn_lr + i] =
                        (((tm * 47 + i * 29 + m_mt * 13 + 7) % 73) as f32 - 36.17) * 0.035;
                }
                let q_sim = quantize_f32_q8_1_sim(&lo_mt[tm * qfn_lr..(tm + 1) * qfn_lr]);
                lo_mt_q[tm * qfn_lr..(tm + 1) * qfn_lr].copy_from_slice(&q_sim);
            }
            let mut xn_mt = vec![0.0f32; m_mt * qfn_rows];
            for (i, v) in xn_mt.iter_mut().enumerate() {
                *v = (((i * 31 + m_mt * 17 + 5) % 83) as f32 - 41.0) * 0.03;
            }
            let mut ref_mt = vec![0.0f64; m_mt * qfn_d];
            for tm in 0..m_mt {
                let lo_row = &lo_mt_q[tm * qfn_lr..(tm + 1) * qfn_lr];
                for j in 0..qfn_d {
                    let mut sum = 0.0f64;
                    for c in 0..qfn_hc {
                        let r = c * qfn_d + j;
                        let w_row = &w_deq[r * qfn_lr..(r + 1) * qfn_lr];
                        let mut dot = 0.0f64;
                        for kk in 0..qfn_lr {
                            dot += (w_row[kk] as f64) * (lo_row[kk] as f64);
                        }
                        let sig = 1.0 / (1.0 + (-dot).exp());
                        sum += (xn_mt[(tm * qfn_hc + c) * qfn_d + j] as f64) * sig;
                    }
                    ref_mt[tm * qfn_d + j] = sum / (qfn_hc as f64);
                }
            }
            let d_lo_mt = ctx.alloc_bytes(lo_mt.len() * 4)?;
            let d_xn_mt = ctx.alloc_bytes(xn_mt.len() * 4)?;
            let d_mf_mt = ctx.alloc_bytes(m_mt * qfn_d * 4)?;
            let d_mq_mt = ctx.alloc_bytes(m_mt * (qfn_d / 32) * Q8_1_BLOCK_BYTES)?;
            d_lo_mt.upload_async(&lo_mt, stream)?;
            d_xn_mt.upload_async(&xn_mt, stream)?;
            let mut wp2 = d_w.as_device_ptr();
            let mut lp2 = d_lo_mt.as_device_ptr();
            let mut xnp2 = d_xn_mt.as_device_ptr();
            let mut mf2 = d_mf_mt.as_device_ptr();
            let mut mq2 = d_mq_mt.as_device_ptr();
            let mut mi2 = m_mt as i32;
            let mut di2 = qfn_d as i32;
            let mut hci2 = qfn_hc as i32;
            let mut lri2 = qfn_lr as i32;
            let mut p2 = [
                &mut wp2 as *mut u64 as *mut c_void,
                &mut lp2 as *mut u64 as *mut c_void,
                &mut xnp2 as *mut u64 as *mut c_void,
                &mut mf2 as *mut u64 as *mut c_void,
                &mut mq2 as *mut u64 as *mut c_void,
                &mut mi2 as *mut i32 as *mut c_void,
                &mut di2 as *mut i32 as *mut c_void,
                &mut hci2 as *mut i32 as *mut c_void,
                &mut lri2 as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_hc_up_mix_q8_0_q8_1_mt ABI at QFN shape (10240x320).
            unsafe {
                k.hc_up_mix_q8_0_q8_1_mt.launch(
                    ((qfn_d / 32) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p2,
                )?;
            }
            let mut got_mt = vec![0.0f32; m_mt * qfn_d];
            let mut got_mq_raw = vec![0u8; m_mt * (qfn_d / 32) * Q8_1_BLOCK_BYTES];
            d_mf_mt.download_async(&mut got_mt, stream)?;
            d_mq_mt.download_async(&mut got_mq_raw, stream)?;
            stream.synchronize()?;
            for idx in 0..ref_mt.len() {
                if (got_mt[idx] as f64 - ref_mt[idx]).abs() > 1e-4 * ref_mt[idx].abs().max(1.0) {
                    return Err(format!(
                        "QFN hc_up_mix_q8_0_mt(M={m_mt}, 10240x320) parity failed idx={idx} got={} ref={}",
                        got_mt[idx], ref_mt[idx]
                    ));
                }
            }
            for t in 0..m_mt {
                for b in 0..(qfn_d / 32) {
                    let off = (t * (qfn_d / 32) + b) * Q8_1_BLOCK_BYTES;
                    let dq = f32::from_le_bytes([
                        got_mq_raw[off],
                        got_mq_raw[off + 1],
                        got_mq_raw[off + 2],
                        got_mq_raw[off + 3],
                    ]);
                    let mut amax = 0.0f64;
                    for lane in 0..32 {
                        amax = amax.max(ref_mt[t * qfn_d + b * 32 + lane].abs());
                    }
                    let tol = (amax * 0.02).max(1e-3);
                    for lane in 0..32 {
                        let qv = got_mq_raw[off + 8 + lane] as i8 as f64;
                        let recon = qv * (dq as f64);
                        let exp = ref_mt[t * qfn_d + b * 32 + lane];
                        if (recon - exp).abs() > tol {
                            return Err(format!(
                                "QFN hc_up_mix_q8_0_mt Q8_1 parity failed M={m_mt} t={t} b={b} lane={lane} recon={recon} ref={exp}"
                            ));
                        }
                    }
                }
            }
        }
    }

    {
        let m_g = 4usize;
        let k_top = 4usize;
        let n_exp = 16usize;
        let topk_ids: [i32; 16] = [1, 3, 5, 7, 1, 3, 2, 9, 1, 5, 2, 11, 1, 3, 5, 1];
        let mut topk_wts = [0.0f32; 16];
        for (i, w) in topk_wts.iter_mut().enumerate() {
            *w = 0.1 + 0.05 * (i as f32);
        }
        let g_tab: Vec<u64> = (0..n_exp).map(|e| 0x10000 + (e as u64) * 0x100).collect();
        let u_tab: Vec<u64> = (0..n_exp).map(|e| 0x20000 + (e as u64) * 0x100).collect();
        let d_tab: Vec<u64> = (0..n_exp).map(|e| 0x30000 + (e as u64) * 0x100).collect();
        let d_ids = ctx.alloc_bytes(topk_ids.len() * 4)?;
        let d_wts = ctx.alloc_bytes(topk_wts.len() * 4)?;
        let d_gt = ctx.alloc_bytes(n_exp * 8)?;
        let d_ut = ctx.alloc_bytes(n_exp * 8)?;
        let d_dt = ctx.alloc_bytes(n_exp * 8)?;
        let total = m_g * k_top;
        let d_grps = ctx.alloc_bytes((total + 1) * core::mem::size_of::<MoeGroupDesc>())?;
        d_ids.upload_async(&topk_ids, stream)?;
        d_wts.upload_async(&topk_wts, stream)?;
        d_gt.upload_async(&g_tab, stream)?;
        d_ut.upload_async(&u_tab, stream)?;
        d_dt.upload_async(&d_tab, stream)?;
        let mut idp = d_ids.as_device_ptr();
        let mut wtp = d_wts.as_device_ptr();
        let mut gtp = d_gt.as_device_ptr();
        let mut utp = d_ut.as_device_ptr();
        let mut dtp = d_dt.as_device_ptr();
        let mut grp = d_grps.as_device_ptr();
        let mut mi = m_g as i32;
        let mut ki = k_top as i32;
        let mut p = [
            &mut idp as *mut u64 as *mut c_void,
            &mut wtp as *mut u64 as *mut c_void,
            &mut gtp as *mut u64 as *mut c_void,
            &mut utp as *mut u64 as *mut c_void,
            &mut dtp as *mut u64 as *mut c_void,
            &mut grp as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut ki as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_moe_build_resident_groups ABI.
        unsafe {
            k.moe_build_resident_groups
                .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
        }
        let mut got_grps = vec![MoeGroupDesc::default(); total + 1];
        let gbytes = (total + 1) * core::mem::size_of::<MoeGroupDesc>();
        // SAFETY: MoeGroupDesc is repr(C) POD matching device struct layout.
        let got_bytes = unsafe {
            core::slice::from_raw_parts_mut(got_grps.as_mut_ptr() as *mut u8, gbytes)
        };
        d_grps.download_async(got_bytes, stream)?;
        stream.synchronize()?;
        let n_g_got = got_grps[total].m_cnt;
        let mut tot_cnt = 0i32;
        let mut w_sum = 0.0f32;
        let mut active_g = 0i32;
        for g in &got_grps[..total] {
            if g.m_cnt == 0 {
                continue;
            }
            if g.m_cnt < 0 || g.m_cnt > 4 || g.mid_base != tot_cnt {
                return Err(format!("moe_build_resident_groups invalid group m_cnt={} mid_base={}", g.m_cnt, g.mid_base));
            }
            for j in 0..(g.m_cnt as usize) {
                w_sum += g.weights[j];
            }
            tot_cnt += g.m_cnt;
            active_g += 1;
        }
        let ref_wsum: f32 = topk_wts.iter().sum();
        if n_g_got != active_g || tot_cnt != total as i32 || (w_sum - ref_wsum).abs() > 1e-5 {
            return Err(format!("moe_build_resident_groups mismatch n_g={n_g_got}/{active_g} tot={tot_cnt} wsum={w_sum} ref={ref_wsum}"));
        }
    }
    verify_wave13_phase13a_kernels(ctx, k, stream)?;
    super::wave13b_14a::verify_wave13_phase13b_dflash2_gpu(ctx, k, stream)?;
    super::wave13b_14a::verify_wave13b_zero_replay_and_mt80(ctx, k, stream)?;
    super::wave13b_14a::verify_wave14a_kernels(ctx, k, stream)?;
    Ok(())
}

fn quantize_f32_q8_1_sim(src: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; src.len()];
    for b in 0..(src.len() / 32) {
        let blk = &src[b * 32..(b + 1) * 32];
        let amax = blk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let d_s = amax / 127.0f32;
        let id_s = if d_s > 0.0f32 { 127.0f32 / amax } else { 0.0f32 };
        for j in 0..32 {
            let q = (blk[j] * id_s).round_ties_even().clamp(-127.0, 127.0) as i32;
            out[b * 32 + j] = (q as f32) * d_s;
        }
    }
    out
}

fn verify_wave13_phase13a_kernels(
    ctx: &CudaContext,
    k: &Kernels,
    stream: &CudaStream,
) -> Result<(), String> {
    {
        let vocab = 248_320usize;
        let mut logits = vec![0.0f32; vocab];
        for (i, v) in logits.iter_mut().enumerate() {
            *v = (((i * 2654435761usize) >> 16) as i32 % 4001 - 2000) as f32 * 0.004;
        }
        logits[123_456] = 11.25;
        logits[200_000] = 11.25;
        logits[42_000] = 10.75;
        let (ref_tok, ref_prob) = argmax_and_top1_prob(&logits);

        let d_lg = ctx.alloc_bytes(vocab * 4)?;
        let d_pm = ctx.alloc_bytes(ARGMAX_PARTS * 4)?;
        let d_ps = ctx.alloc_bytes(ARGMAX_PARTS * 4)?;
        let d_pi = ctx.alloc_bytes(ARGMAX_PARTS * 4)?;
        let m_out = ctx.alloc_mapped_pinned_bytes(64)?;
        d_lg.upload_async(&logits, stream)?;
        {
            let mut lg = d_lg.as_device_ptr();
            let mut pm = d_pm.as_device_ptr();
            let mut ps = d_ps.as_device_ptr();
            let mut pi = d_pi.as_device_ptr();
            let mut vi = vocab as i32;
            let mut p1 = [
                &mut lg as *mut u64 as *mut c_void,
                &mut pm as *mut u64 as *mut c_void,
                &mut ps as *mut u64 as *mut c_void,
                &mut pi as *mut u64 as *mut c_void,
                &mut vi as *mut i32 as *mut c_void,
            ];
            let mut out_p = m_out.as_device_ptr();
            let mut np = ARGMAX_PARTS as i32;
            let mut p2 = [
                &mut pm as *mut u64 as *mut c_void,
                &mut ps as *mut u64 as *mut c_void,
                &mut pi as *mut u64 as *mut c_void,
                &mut out_p as *mut u64 as *mut c_void,
                &mut np as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_argmax_top1_prob_s1 and k_argmax_top1_prob_s2 ABIs.
            unsafe {
                k.argmax_top1_prob_s1.launch((ARGMAX_PARTS as u32, 1, 1), (256, 1, 1), 0, stream, &mut p1)?;
                k.argmax_top1_prob_s2.launch((1, 1, 1), (128, 1, 1), 0, stream, &mut p2)?;
            }
        }
        stream.synchronize()?;
        // SAFETY: m_out is 64-byte mapped-pinned buffer populated before stream sync.
        let (got_tok, got_prob) = unsafe {
            let p = m_out.as_ptr() as *const i32;
            (
                core::ptr::read_volatile(p),
                f32::from_bits(core::ptr::read_volatile(p.add(1)) as u32),
            )
        };
        if got_tok != ref_tok || (got_prob - ref_prob).abs() > 1e-4 {
            return Err(format!(
                "argmax_top1_prob mismatch got=({got_tok}, {got_prob}) ref=({ref_tok}, {ref_prob})"
            ));
        }
    }

    {
        let d_dim = 256usize;
        let hc = 4usize;
        let hc_dim = hc * d_dim;
        let hc_lr = 128usize;
        let mut x_h = vec![0.0f32; hc_dim];
        for (i, v) in x_h.iter_mut().enumerate() {
            *v = (((i * 29 + 11) % 97) as f32 - 48.0) * 0.03;
        }
        let mut w_fused_bf16 = vec![0u16; (hc_lr + hc) * hc_dim];
        for (i, w) in w_fused_bf16.iter_mut().enumerate() {
            let v = (((i * 19 + 5) % 89) as f32 - 44.0) * 0.02;
            *w = (v.to_bits() >> 16) as u16;
        }
        let d_x = ctx.alloc_bytes(hc_dim * 4)?;
        let d_wf = ctx.alloc_bytes(w_fused_bf16.len() * 2)?;
        let d_wd = ctx.alloc_bytes(hc_lr * hc_dim * 2)?;
        let d_wi = ctx.alloc_bytes(hc * hc_dim * 2)?;
        let d_lo = ctx.alloc_bytes(hc_lr * 4)?;
        let d_inj = ctx.alloc_bytes(hc * 4)?;
        d_x.upload_async(&x_h, stream)?;
        d_wf.upload_async(&w_fused_bf16, stream)?;
        d_wd.upload_async(&w_fused_bf16[..hc_lr * hc_dim], stream)?;
        d_wi.upload_async(&w_fused_bf16[hc_lr * hc_dim..], stream)?;
        let mut ref_lo = vec![0.0f32; hc_lr];
        let mut ref_inj = vec![0.0f32; hc];
        for r in 0..(hc_lr + hc) {
            let mut dot = 0.0f64;
            for c in 0..hc_dim {
                let wv = f32::from_bits((w_fused_bf16[r * hc_dim + c] as u32) << 16) as f64;
                dot += wv * x_h[c] as f64;
            }
            let v = (dot / hc as f64) as f32;
            if r < hc_lr {
                ref_lo[r] = v / (1.0f32 + (-v).exp());
            } else {
                ref_inj[r - hc_lr] = v;
            }
        }
        for &(is_split, has_inj) in &[(false, true), (true, true), (false, false)] {
            let mut wd = if is_split { d_wd.as_device_ptr() } else { d_wf.as_device_ptr() };
            let mut wi = if is_split { d_wi.as_device_ptr() } else { 0u64 };
            let mut xp = d_x.as_device_ptr();
            let mut lo = d_lo.as_device_ptr();
            let mut io = if has_inj { d_inj.as_device_ptr() } else { 0u64 };
            let mut lri = hc_lr as i32;
            let mut hci = hc as i32;
            let mut ki = hc_dim as i32;
            let mut p = [
                &mut wd as *mut u64 as *mut c_void,
                &mut wi as *mut u64 as *mut c_void,
                &mut xp as *mut u64 as *mut c_void,
                &mut lo as *mut u64 as *mut c_void,
                &mut io as *mut u64 as *mut c_void,
                &mut lri as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            let grid_x = if has_inj { (hc_lr + hc) as u32 } else { hc_lr as u32 };
            // SAFETY: Argument types match k_hc_down_inject_silu_bf16_m1 ABI.
            unsafe {
                k.hc_down_inject_silu_bf16_m1.launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut p)?;
            }
            let mut got_lo = vec![0.0f32; hc_lr];
            let mut got_inj = vec![0.0f32; hc];
            d_lo.download_async(&mut got_lo, stream)?;
            if has_inj {
                d_inj.download_async(&mut got_inj, stream)?;
            }
            stream.synchronize()?;
            for r in 0..hc_lr {
                if (got_lo[r] - ref_lo[r]).abs() > 2e-4 * ref_lo[r].abs().max(1.0) {
                    return Err(format!(
                        "hc_down_inject_silu_bf16 split={is_split} inj={has_inj} lo[{r}] got={} ref={}",
                        got_lo[r], ref_lo[r]
                    ));
                }
            }
            if has_inj {
                for r in 0..hc {
                    if (got_inj[r] - ref_inj[r]).abs() > 2e-4 * ref_inj[r].abs().max(1.0) {
                        return Err(format!(
                            "hc_down_inject_silu_bf16 split={is_split} inj[{r}] got={} ref={}",
                            got_inj[r], ref_inj[r]
                        ));
                    }
                }
            }
        }

        let nb = hc_dim / 32;
        let to_soa = |raw: &[u8], n_r: usize| -> Vec<u8> {
            let n_b = n_r * nb;
            let mut soa = vec![0u8; raw.len()];
            let (qs, ds) = soa.split_at_mut(n_b * 32);
            for b in 0..n_b {
                let s = &raw[b * 34..(b + 1) * 34];
                ds[b * 2..b * 2 + 2].copy_from_slice(&s[0..2]);
                qs[b * 32..(b + 1) * 32].copy_from_slice(&s[2..34]);
            }
            soa
        };
        let mut raw_q8 = vec![0u8; (hc_lr + hc) * nb * 34];
        fill_pseudo_random_bytes(0x7331, &mut raw_q8);
        sanitize_fp16_scales(GgmlType::Q8_0, &mut raw_q8, hc_dim);
        let soa_fused = to_soa(&raw_q8, hc_lr + hc);
        let soa_down = to_soa(&raw_q8[..hc_lr * nb * 34], hc_lr);
        let soa_inj = to_soa(&raw_q8[hc_lr * nb * 34..], hc);
        let x_q_sim = quantize_f32_q8_1_sim(&x_h);
        let mut w_row = vec![0.0f32; hc_dim];
        for r in 0..(hc_lr + hc) {
            dequantize_row_f32_any(GgmlType::Q8_0, &raw_q8[r * nb * 34..(r + 1) * nb * 34], &mut w_row);
            let mut dot = 0.0f64;
            for c in 0..hc_dim {
                dot += (w_row[c] as f64) * (x_q_sim[c] as f64);
            }
            let v = (dot / hc as f64) as f32;
            if r < hc_lr {
                ref_lo[r] = v / (1.0f32 + (-v).exp());
            } else {
                ref_inj[r - hc_lr] = v;
            }
        }
        let d_xq = ctx.alloc_bytes(nb * Q8_1_BLOCK_BYTES)?;
        {
            let mut xp = d_x.as_device_ptr();
            let mut qp = d_xq.as_device_ptr();
            let mut rows = 1i32;
            let mut ki = hc_dim as i32;
            let mut p0 = [
                &mut xp as *mut u64 as *mut c_void,
                &mut qp as *mut u64 as *mut c_void,
                &mut rows as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_quantize_q8_1 ABI.
            unsafe {
                k.quantize_q8_1.launch((((nb + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, stream, &mut p0)?;
            }
        }
        let d_qwf = ctx.alloc_bytes(soa_fused.len())?;
        let d_qwd = ctx.alloc_bytes(soa_down.len())?;
        let d_qwi = ctx.alloc_bytes(soa_inj.len())?;
        d_qwf.upload_async(&soa_fused, stream)?;
        d_qwd.upload_async(&soa_down, stream)?;
        d_qwi.upload_async(&soa_inj, stream)?;
        for &(is_split, has_inj) in &[(false, true), (true, true), (false, false)] {
            let mut wd = if is_split { d_qwd.as_device_ptr() } else { d_qwf.as_device_ptr() };
            let mut wi = if is_split { d_qwi.as_device_ptr() } else { 0u64 };
            let mut xq = d_xq.as_device_ptr();
            let mut lo = d_lo.as_device_ptr();
            let mut io = if has_inj { d_inj.as_device_ptr() } else { 0u64 };
            let mut nd = if is_split || !has_inj { hc_lr as i32 } else { (hc_lr + hc) as i32 };
            if !is_split && !has_inj {
                wd = d_qwd.as_device_ptr();
            }
            let mut lri = hc_lr as i32;
            let mut hci = hc as i32;
            let mut ki = hc_dim as i32;
            let mut p = [
                &mut wd as *mut u64 as *mut c_void,
                &mut wi as *mut u64 as *mut c_void,
                &mut xq as *mut u64 as *mut c_void,
                &mut lo as *mut u64 as *mut c_void,
                &mut io as *mut u64 as *mut c_void,
                &mut nd as *mut i32 as *mut c_void,
                &mut lri as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            let grid_x = if has_inj { (hc_lr + hc) as u32 } else { hc_lr as u32 };
            // SAFETY: Argument types match k_hc_down_inject_silu_q8_0_soa_m1 ABI.
            unsafe {
                k.hc_down_inject_silu_q8_0_soa_m1.launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut p)?;
            }
            let mut got_lo = vec![0.0f32; hc_lr];
            let mut got_inj = vec![0.0f32; hc];
            d_lo.download_async(&mut got_lo, stream)?;
            if has_inj {
                d_inj.download_async(&mut got_inj, stream)?;
            }
            stream.synchronize()?;
            for r in 0..hc_lr {
                if (got_lo[r] - ref_lo[r]).abs() > 2e-4 * ref_lo[r].abs().max(1.0) {
                    return Err(format!(
                        "hc_down_inject_silu_q8_0_soa split={is_split} inj={has_inj} lo[{r}] got={} ref={}",
                        got_lo[r], ref_lo[r]
                    ));
                }
            }
            if has_inj {
                for r in 0..hc {
                    if (got_inj[r] - ref_inj[r]).abs() > 2e-4 * ref_inj[r].abs().max(1.0) {
                        return Err(format!(
                            "hc_down_inject_silu_q8_0_soa split={is_split} inj[{r}] got={} ref={}",
                            got_inj[r], ref_inj[r]
                        ));
                    }
                }
            }
        }

        let m_tap = 4usize;
        let n_taps = 5usize;
        let tap_slot = 2usize;
        let mut res_hc = vec![0.0f32; m_tap * hc_dim];
        for (i, v) in res_hc.iter_mut().enumerate() {
            *v = (((i * 17 + 3) % 73) as f32 - 36.0) * 0.05;
        }
        let d_rh = ctx.alloc_bytes(res_hc.len() * 4)?;
        let d_wn = ctx.alloc_bytes(hc_dim * 4)?;
        let d_yf = ctx.alloc_bytes(hc_dim * 4)?;
        let d_taps = ctx.alloc_bytes(m_tap * n_taps * d_dim * 4)?;
        d_rh.upload_async(&res_hc, stream)?;
        d_wn.upload_async(&vec![1.0f32; hc_dim], stream)?;
        d_taps.memset_zero_async(0, m_tap * n_taps * d_dim * 4, stream)?;
        {
            let mut rh = d_rh.as_device_ptr();
            let mut wn = d_wn.as_device_ptr();
            let mut yf = d_yf.as_device_ptr();
            let mut yq = 0u64;
            let mut mi = 1i32;
            let mut di = d_dim as i32;
            let mut hci = hc as i32;
            let mut eps = 1e-6f32;
            let mut p_norm = [
                &mut rh as *mut u64 as *mut c_void,
                &mut wn as *mut u64 as *mut c_void,
                &mut yf as *mut u64 as *mut c_void,
                &mut yq as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut eps as *mut f32 as *mut c_void,
            ];
            let mut dt = d_taps.as_device_ptr();
            let mut mt = m_tap as i32;
            let mut ts = tap_slot as i32;
            let mut nt = n_taps as i32;
            let mut p_tap = [
                &mut rh as *mut u64 as *mut c_void,
                &mut dt as *mut u64 as *mut c_void,
                &mut mt as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut ts as *mut i32 as *mut c_void,
                &mut nt as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_hc_grouped_rmsnorm_q8_1(xn_q8=0) and k_hc_mean_tap_f32 ABIs.
            unsafe {
                k.hc_grouped_rmsnorm_q8_1.launch((hc as u32, 1, 1), (256, 1, 1), 0, stream, &mut p_norm)?;
                k.hc_mean_tap_f32.launch((((m_tap * d_dim + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p_tap)?;
            }
        }
        let mut got_taps = vec![0.0f32; m_tap * n_taps * d_dim];
        d_taps.download_async(&mut got_taps, stream)?;
        stream.synchronize()?;
        for t in 0..m_tap {
            for j in 0..d_dim {
                let mut s = 0.0f32;
                for c in 0..hc {
                    s += res_hc[(t * hc + c) * d_dim + j];
                }
                let exp = s / (hc as f32);
                let got = got_taps[t * n_taps * d_dim + tap_slot * d_dim + j];
                if (got - exp).abs() > 1e-5 {
                    return Err(format!("hc_mean_tap_f32 mismatch t={t} j={j} got={got} ref={exp}"));
                }
            }
        }
    }

    {
        let m_db = 4usize;
        let k_top = 4usize;
        let d_dim = 256usize;
        let n_exp = 16usize;
        let total = m_db * k_top;
        let ids_h: [i32; 16] = [1, 2, 3, 4, 1, 5, 3, 6, 1, 2, 7, 8, 1, 3, 9, 10];
        let mut wts_h = [0.0f32; 16];
        for (i, w) in wts_h.iter_mut().enumerate() {
            *w = 0.1 + 0.02 * (i as f32);
        }
        let mut x_h = vec![0.0f32; m_db * d_dim];
        let mut out_init = vec![0.0f32; m_db * d_dim];
        let mut cpu_add = vec![0.0f32; m_db * d_dim];
        for i in 0..(m_db * d_dim) {
            x_h[i] = ((i % 41) as f32 - 20.0) * 0.05;
            out_init[i] = ((i % 29) as f32 - 14.0) * 0.04;
            cpu_add[i] = ((i % 37) as f32 - 18.0) * 0.03;
        }
        let mut g_tab = vec![0u64; n_exp];
        let mut u_tab = vec![0u64; n_exp];
        let mut d_tab = vec![0u64; n_exp];
        for e in [1usize, 2, 3, 5] {
            g_tab[e] = 0x10000 + (e as u64) * 0x100;
            u_tab[e] = 0x20000 + (e as u64) * 0x100;
            d_tab[e] = 0x30000 + (e as u64) * 0x100;
        }
        let d_x = ctx.alloc_bytes(m_db * d_dim * 4)?;
        let d_ids = ctx.alloc_bytes(total * 4)?;
        let d_wts = ctx.alloc_bytes(total * 4)?;
        let d_gt = ctx.alloc_bytes(n_exp * 8)?;
        let d_ut = ctx.alloc_bytes(n_exp * 8)?;
        let d_dt = ctx.alloc_bytes(n_exp * 8)?;
        let d_grps = ctx.alloc_bytes((total + 1) * core::mem::size_of::<MoeGroupDesc>())?;
        let d_dst = ctx.alloc_bytes(m_db * d_dim * 4)?;
        let m_x = ctx.alloc_mapped_pinned_bytes(m_db * d_dim * 4)?;
        let m_ids = ctx.alloc_mapped_pinned_bytes(total * 4)?;
        let m_wts = ctx.alloc_mapped_pinned_bytes(total * 4)?;
        let mut m_out = ctx.alloc_mapped_pinned_bytes(m_db * d_dim * 4)?;
        let mut m_seq = ctx.alloc_mapped_pinned_bytes(64)?;
        d_x.upload_async(&x_h, stream)?;
        d_ids.upload_async(&ids_h, stream)?;
        d_wts.upload_async(&wts_h, stream)?;
        d_gt.upload_async(&g_tab, stream)?;
        d_ut.upload_async(&u_tab, stream)?;
        d_dt.upload_async(&d_tab, stream)?;
        d_dst.upload_async(&out_init, stream)?;
        // SAFETY: m_seq and m_out are page-aligned mapped-pinned buffers idle before launch.
        unsafe {
            core::ptr::write_volatile(m_seq.as_mut_ptr() as *mut u32, 0);
            core::ptr::copy_nonoverlapping(
                cpu_add.as_ptr(),
                m_out.as_mut_ptr() as *mut f32,
                cpu_add.len(),
            );
        }
        {
            let mut xp = d_x.as_device_ptr();
            let mut idp = d_ids.as_device_ptr();
            let mut wtp = d_wts.as_device_ptr();
            let mut gtp = d_gt.as_device_ptr();
            let mut utp = d_ut.as_device_ptr();
            let mut dtp = d_dt.as_device_ptr();
            let mut gp = d_grps.as_device_ptr();
            let mut xo = m_x.as_device_ptr();
            let mut io = m_ids.as_device_ptr();
            let mut wo = m_wts.as_device_ptr();
            let mut seq = m_seq.as_device_ptr();
            let mut mi = m_db as i32;
            let mut di = d_dim as i32;
            let mut ki = k_top as i32;
            let mut p1 = [
                &mut xp as *mut u64 as *mut c_void,
                &mut idp as *mut u64 as *mut c_void,
                &mut wtp as *mut u64 as *mut c_void,
                &mut gtp as *mut u64 as *mut c_void,
                &mut utp as *mut u64 as *mut c_void,
                &mut dtp as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut xo as *mut u64 as *mut c_void,
                &mut io as *mut u64 as *mut c_void,
                &mut wo as *mut u64 as *mut c_void,
                &mut seq as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            let mut dstp = d_dst.as_device_ptr();
            let mut srcp = m_out.as_device_ptr();
            let mut si = total as i32;
            let mut tot = (m_db * d_dim) as i32;
            let mut p2 = [
                &mut dstp as *mut u64 as *mut c_void,
                &mut srcp as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut si as *mut i32 as *mut c_void,
                &mut tot as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_doorbell_publish_res_mt and k_add_from_mapped_if_miss_mt ABIs.
            unsafe {
                k.doorbell_publish_res_mt.launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p1)?;
                k.add_from_mapped_if_miss_mt.launch(
                    ((((m_db * d_dim / 4) + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p2,
                )?;
            }
        }
        let mut got_dst = vec![0.0f32; m_db * d_dim];
        d_dst.download_async(&mut got_dst, stream)?;
        stream.synchronize()?;
        // SAFETY: m_seq and m_x are valid after stream sync.
        let seq_val = unsafe { core::ptr::read_volatile(m_seq.as_ptr() as *const u32) };
        if seq_val != 1 {
            return Err(format!("doorbell_publish_res_mt seq mismatch got={seq_val} exp=1"));
        }
        // SAFETY: m_x holds m_db * d_dim floats written by GPU before stream sync.
        let got_mx = unsafe { core::slice::from_raw_parts(m_x.as_ptr() as *const f32, m_db * d_dim) };
        for i in 0..(m_db * d_dim) {
            if (got_mx[i] - x_h[i]).abs() > 1e-6 {
                return Err(format!("doorbell_publish_res_mt x copy mismatch i={i}"));
            }
            let exp = out_init[i] + cpu_add[i];
            if (got_dst[i] - exp).abs() > 1e-5 {
                return Err(format!(
                    "add_from_mapped_if_miss_mt mismatch i={i} got={} ref={exp}",
                    got_dst[i]
                ));
            }
        }
    }

    {
        let d_iq3s = ctx.alloc_bytes(IQ3S_GRID.len() * 4)?;
        let d_iq3xxs = ctx.alloc_bytes(IQ3XXS_GRID.len() * 4)?;
        let d_iq2s = ctx.alloc_bytes(IQ2S_GRID.len() * 8)?;
        let d_iq2xs = ctx.alloc_bytes(IQ2XS_GRID.len() * 8)?;
        let d_iq2xxs = ctx.alloc_bytes(IQ2XXS_GRID.len() * 8)?;
        d_iq3s.upload_async(&IQ3S_GRID, stream)?;
        d_iq3xxs.upload_async(&IQ3XXS_GRID, stream)?;
        d_iq2s.upload_async(&IQ2S_GRID, stream)?;
        d_iq2xs.upload_async(&IQ2XS_GRID, stream)?;
        d_iq2xxs.upload_async(&IQ2XXS_GRID, stream)?;

        let n_toks = 48usize;
        let m_e = 37usize;
        let d_dim = 256usize;
        let ff_exp = 256usize;
        let mut x_all = vec![0.0f32; n_toks * d_dim];
        for (i, v) in x_all.iter_mut().enumerate() {
            *v = (((i * 37 + 13) % 101) as f32 - 50.0) * 0.025;
        }
        let mut tok_ids = Vec::with_capacity(m_e);
        let mut tok_wts = Vec::with_capacity(m_e);
        for i in 0..m_e {
            tok_ids.push(((i * 7 + 3) % n_toks) as i32);
            tok_wts.push(0.15 + 0.02 * (i % 9) as f32);
        }
        let d_x_all = ctx.alloc_bytes(x_all.len() * 4)?;
        let d_tids = ctx.alloc_bytes(m_e * 4)?;
        let d_twts = ctx.alloc_bytes(m_e * 4)?;
        let d_xq8 = ctx.alloc_bytes(m_e * (d_dim / 32) * Q8_1_BLOCK_BYTES)?;
        let d_midq8 = ctx.alloc_bytes(m_e * (ff_exp / 32) * Q8_1_BLOCK_BYTES)?;
        let d_out = ctx.alloc_bytes(n_toks * d_dim * 4)?;
        d_x_all.upload_async(&x_all, stream)?;
        d_tids.upload_async(&tok_ids, stream)?;
        d_twts.upload_async(&tok_wts, stream)?;

        let mut x_gath_q = vec![0.0f32; m_e * d_dim];
        for r in 0..m_e {
            let t = tok_ids[r] as usize;
            let q = quantize_f32_q8_1_sim(&x_all[t * d_dim..(t + 1) * d_dim]);
            x_gath_q[r * d_dim..(r + 1) * d_dim].copy_from_slice(&q);
        }
        {
            let mut src = d_x_all.as_device_ptr();
            let mut ids = d_tids.as_device_ptr();
            let mut dst = d_xq8.as_device_ptr();
            let mut mi = m_e as i32;
            let mut di = d_dim as i32;
            let mut p = [
                &mut src as *mut u64 as *mut c_void,
                &mut ids as *mut u64 as *mut c_void,
                &mut dst as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
            ];
            let gx = (((m_e * (d_dim / 32)) + 3) / 4) as u32;
            // SAFETY: Argument types match k_gather_rows_f32_to_q8_1 ABI.
            unsafe {
                k.gather_rows_f32_to_q8_1.launch((gx, 1, 1), (128, 1, 1), 0, stream, &mut p)?;
            }
        }

        let tc_tys = [
            GgmlType::IQ3_S,
            GgmlType::IQ3_XXS,
            GgmlType::IQ2_S,
            GgmlType::IQ2_XS,
            GgmlType::IQ2_XXS,
            GgmlType::IQ4_XS,
            GgmlType::IQ4_NL,
            GgmlType::Q2_0,
        ];
        for (ti, &ty) in tc_tys.iter().enumerate() {
            let rb_gu = ty.nbytes(d_dim).map_err(|e| e.to_string())?;
            let rb_dn = ty.nbytes(ff_exp).map_err(|e| e.to_string())?;
            let mut raw_g = vec![0u8; ff_exp * rb_gu];
            let mut raw_u = vec![0u8; ff_exp * rb_gu];
            let mut raw_d = vec![0u8; d_dim * rb_dn];
            fill_pseudo_random_bytes(0x3100 + ti as u64 * 3, &mut raw_g);
            fill_pseudo_random_bytes(0x3101 + ti as u64 * 3, &mut raw_u);
            fill_pseudo_random_bytes(0x3102 + ti as u64 * 3, &mut raw_d);
            sanitize_fp16_scales(ty, &mut raw_g, d_dim);
            sanitize_fp16_scales(ty, &mut raw_u, d_dim);
            sanitize_fp16_scales(ty, &mut raw_d, ff_exp);

            let mut wg_f = vec![0.0f32; ff_exp * d_dim];
            let mut wu_f = vec![0.0f32; ff_exp * d_dim];
            let mut wd_f = vec![0.0f32; d_dim * ff_exp];
            for r in 0..ff_exp {
                dequantize_row_f32_any(ty, &raw_g[r * rb_gu..(r + 1) * rb_gu], &mut wg_f[r * d_dim..(r + 1) * d_dim]);
                dequantize_row_f32_any(ty, &raw_u[r * rb_gu..(r + 1) * rb_gu], &mut wu_f[r * d_dim..(r + 1) * d_dim]);
            }
            for r in 0..d_dim {
                dequantize_row_f32_any(ty, &raw_d[r * rb_dn..(r + 1) * rb_dn], &mut wd_f[r * ff_exp..(r + 1) * ff_exp]);
            }

            let mut ref_out = vec![0.0f64; n_toks * d_dim];
            let mut mid_row = vec![0.0f32; ff_exp];
            for r in 0..m_e {
                let x_r = &x_gath_q[r * d_dim..(r + 1) * d_dim];
                for j in 0..ff_exp {
                    let mut g_acc = 0.0f64;
                    let mut u_acc = 0.0f64;
                    for c in 0..d_dim {
                        g_acc += (wg_f[j * d_dim + c] as f64) * (x_r[c] as f64);
                        u_acc += (wu_f[j * d_dim + c] as f64) * (x_r[c] as f64);
                    }
                    let gf = g_acc as f32;
                    mid_row[j] = (gf / (1.0f32 + (-gf).exp())) * (u_acc as f32);
                }
                let mid_q = quantize_f32_q8_1_sim(&mid_row);
                let tid = tok_ids[r] as usize;
                let wt = tok_wts[r] as f64;
                for n in 0..d_dim {
                    let mut d_acc = 0.0f64;
                    for c in 0..ff_exp {
                        d_acc += (wd_f[n * ff_exp + c] as f64) * (mid_q[c] as f64);
                    }
                    ref_out[tid * d_dim + n] += d_acc * wt;
                }
            }

            let d_wg = ctx.alloc_bytes(raw_g.len())?;
            let d_wu = ctx.alloc_bytes(raw_u.len())?;
            let d_wd = ctx.alloc_bytes(raw_d.len())?;
            for &is_soa16 in &[false, true] {
                d_wg.upload_async(&raw_g, stream)?;
                d_wu.upload_async(&raw_u, stream)?;
                d_wd.upload_async(&raw_d, stream)?;
                if is_soa16 {
                    Qwen4Runtime::repack_soa16_matrix(k, ty, d_wg.as_device_ptr(), ff_exp, d_dim, stream)?;
                    Qwen4Runtime::repack_soa16_matrix(k, ty, d_wu.as_device_ptr(), ff_exp, d_dim, stream)?;
                    Qwen4Runtime::repack_soa16_matrix(k, ty, d_wd.as_device_ptr(), d_dim, ff_exp, stream)?;
                }
                d_out.memset_zero_async(0, n_toks * d_dim * 4, stream)?;

                let mut wg = d_wg.as_device_ptr();
                let mut wu = d_wu.as_device_ptr();
                let mut wd = d_wd.as_device_ptr();
                let mut xq = d_xq8.as_device_ptr();
                let mut mq = d_midq8.as_device_ptr();
                let mut ids = d_tids.as_device_ptr();
                let mut wts = d_twts.as_device_ptr();
                let mut outp = d_out.as_device_ptr();
                let mut soa = if is_soa16 { 1i32 } else { 0i32 };
                let mut mi = m_e as i32;
                let mut ffi = ff_exp as i32;
                let mut di = d_dim as i32;
                let gx_gu = ((ff_exp + 31) / 32) as u32;
                let gx_dn = ((d_dim + 31) / 32) as u32;
                let gy = ((m_e + 31) / 32) as u32;

                match ty {
                    GgmlType::IQ4_XS | GgmlType::IQ4_NL | GgmlType::Q2_0 => {
                        let (f_gu, f_dn) = match ty {
                            GgmlType::IQ4_XS => (&k.moe_tc_i8_iq4_xs_gu, &k.moe_tc_i8_iq4_xs_dn),
                            GgmlType::IQ4_NL => (&k.moe_tc_i8_iq4_nl_gu, &k.moe_tc_i8_iq4_nl_dn),
                            GgmlType::Q2_0 => (&k.moe_tc_i8_q2_0_gu, &k.moe_tc_i8_q2_0_dn),
                            _ => unreachable!(),
                        };
                        let mut p_gu = [
                            &mut wg as *mut u64 as *mut c_void,
                            &mut wu as *mut u64 as *mut c_void,
                            &mut xq as *mut u64 as *mut c_void,
                            &mut mq as *mut u64 as *mut c_void,
                            &mut soa as *mut i32 as *mut c_void,
                            &mut mi as *mut i32 as *mut c_void,
                            &mut ffi as *mut i32 as *mut c_void,
                            &mut di as *mut i32 as *mut c_void,
                        ];
                        let mut p_dn = [
                            &mut wd as *mut u64 as *mut c_void,
                            &mut mq as *mut u64 as *mut c_void,
                            &mut ids as *mut u64 as *mut c_void,
                            &mut wts as *mut u64 as *mut c_void,
                            &mut outp as *mut u64 as *mut c_void,
                            &mut soa as *mut i32 as *mut c_void,
                            &mut mi as *mut i32 as *mut c_void,
                            &mut di as *mut i32 as *mut c_void,
                            &mut ffi as *mut i32 as *mut c_void,
                        ];
                        // SAFETY: Argument types match k_moe_prefill_tc_i8_*_{gu_q8,dn_scatter} ABIs.
                        unsafe {
                            f_gu.launch((gx_gu, gy, 1), (128, 1, 1), 0, stream, &mut p_gu)?;
                            f_dn.launch((gx_dn, gy, 1), (128, 1, 1), 0, stream, &mut p_dn)?;
                        }
                    }
                    _ => {
                        let (f_gu, f_dn, mut gp) = match ty {
                            GgmlType::IQ3_S => (&k.moe_tc_i8_iq3_s_gu, &k.moe_tc_i8_iq3_s_dn, d_iq3s.as_device_ptr()),
                            GgmlType::IQ3_XXS => (&k.moe_tc_i8_iq3_xxs_gu, &k.moe_tc_i8_iq3_xxs_dn, d_iq3xxs.as_device_ptr()),
                            GgmlType::IQ2_S => (&k.moe_tc_i8_iq2_s_gu, &k.moe_tc_i8_iq2_s_dn, d_iq2s.as_device_ptr()),
                            GgmlType::IQ2_XS => (&k.moe_tc_i8_iq2_xs_gu, &k.moe_tc_i8_iq2_xs_dn, d_iq2xs.as_device_ptr()),
                            GgmlType::IQ2_XXS => (&k.moe_tc_i8_iq2_xxs_gu, &k.moe_tc_i8_iq2_xxs_dn, d_iq2xxs.as_device_ptr()),
                            _ => unreachable!(),
                        };
                        let mut p_gu = [
                            &mut wg as *mut u64 as *mut c_void,
                            &mut wu as *mut u64 as *mut c_void,
                            &mut xq as *mut u64 as *mut c_void,
                            &mut mq as *mut u64 as *mut c_void,
                            &mut gp as *mut u64 as *mut c_void,
                            &mut soa as *mut i32 as *mut c_void,
                            &mut mi as *mut i32 as *mut c_void,
                            &mut ffi as *mut i32 as *mut c_void,
                            &mut di as *mut i32 as *mut c_void,
                        ];
                        let mut p_dn = [
                            &mut wd as *mut u64 as *mut c_void,
                            &mut mq as *mut u64 as *mut c_void,
                            &mut ids as *mut u64 as *mut c_void,
                            &mut wts as *mut u64 as *mut c_void,
                            &mut outp as *mut u64 as *mut c_void,
                            &mut gp as *mut u64 as *mut c_void,
                            &mut soa as *mut i32 as *mut c_void,
                            &mut mi as *mut i32 as *mut c_void,
                            &mut di as *mut i32 as *mut c_void,
                            &mut ffi as *mut i32 as *mut c_void,
                        ];
                        // SAFETY: Argument types match k_moe_prefill_tc_i8_iq*_{gu_q8,dn_scatter} ABIs.
                        unsafe {
                            f_gu.launch((gx_gu, gy, 1), (128, 1, 1), 0, stream, &mut p_gu)?;
                            f_dn.launch((gx_dn, gy, 1), (128, 1, 1), 0, stream, &mut p_dn)?;
                        }
                    }
                }
                let mut got_out = vec![0.0f32; n_toks * d_dim];
                d_out.download_async(&mut got_out, stream)?;
                stream.synchronize()?;
                let mut sum_sq_err = 0.0f64;
                let mut sum_sq_ref = 0.0f64;
                for i in 0..got_out.len() {
                    let e = got_out[i] as f64 - ref_out[i];
                    sum_sq_err += e * e;
                    sum_sq_ref += ref_out[i] * ref_out[i];
                }
                let rel_l2 = (sum_sq_err / sum_sq_ref.max(1e-12)).sqrt();
                if rel_l2 > 1e-3 {
                    return Err(format!(
                        "moe_prefill_tc_i8 {ty:?} soa16={is_soa16} parity failed rel_l2={rel_l2:.3e}"
                    ));
                }
            }
        }
    }
    Ok(())
}

