use std::ffi::c_void;

use ti_cuda::cublas::{CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_16F, CUDA_R_32F};
use ti_cuda::{CudaContext, CudaStream};
use ti_format::gguf::GgmlType;

use crate::quants::{dequantize_row_f32_any, f16_to_f32, f32_to_f16, QK8_1};
use crate::runtime::{Kernels, MoeGroupDesc, MoeTopKDesc, Qwen4Runtime, Q8_1_BLOCK_BYTES};

use super::{fill_pseudo_random_bytes, sanitize_fp16_scales};

#[allow(clippy::too_many_arguments)]
pub(super) fn verify_soa16_kernels(
    ctx: &CudaContext,
    k: &Kernels,
    stream: &CudaStream,
    g_iq3s: u64,
    g_iq3xxs: u64,
    g_iq2s: u64,
    g_iq2xs: u64,
    g_iq2xxs: u64,
    g_iq1s: u64,
) -> Result<f32, String> {
    let soa_tys = [
        GgmlType::IQ3_S,
        GgmlType::IQ4_XS,
        GgmlType::IQ4_NL,
        GgmlType::Q2_0,
        GgmlType::IQ2_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_XXS,
        GgmlType::IQ1_M,
    ];
    let mut max_rel = 0.0f32;
    for (ti, &ty) in soa_tys.iter().enumerate() {
        let d_dim = 256usize;
        let ff_dim = match ty {
            GgmlType::IQ4_NL | GgmlType::Q2_0 => 640usize,
            _ => 256usize,
        };
        let rb_gu = ty.nbytes(d_dim).map_err(|e| e.to_string())?;
        let rb_dn = ty.nbytes(ff_dim).map_err(|e| e.to_string())?;
        let mut raw_g = vec![0u8; ff_dim * rb_gu];
        let mut raw_u = vec![0u8; ff_dim * rb_gu];
        let mut raw_d = vec![0u8; d_dim * rb_dn];
        fill_pseudo_random_bytes(0x3100 + (ti as u64) * 3, &mut raw_g);
        fill_pseudo_random_bytes(0x3101 + (ti as u64) * 3, &mut raw_u);
        fill_pseudo_random_bytes(0x3102 + (ti as u64) * 3, &mut raw_d);
        sanitize_fp16_scales(ty, &mut raw_g, d_dim);
        sanitize_fp16_scales(ty, &mut raw_u, d_dim);
        sanitize_fp16_scales(ty, &mut raw_d, ff_dim);

        let d_wg = ctx.alloc_bytes(raw_g.len())?;
        let d_wu = ctx.alloc_bytes(raw_u.len())?;
        let d_wd = ctx.alloc_bytes(raw_d.len())?;
        d_wg.upload_async(&raw_g, stream)?;
        d_wu.upload_async(&raw_u, stream)?;
        d_wd.upload_async(&raw_d, stream)?;

        Qwen4Runtime::repack_soa16_matrix(k, ty, d_wg.as_device_ptr(), ff_dim, d_dim, stream)?;
        Qwen4Runtime::repack_soa16_matrix(k, ty, d_wu.as_device_ptr(), ff_dim, d_dim, stream)?;
        Qwen4Runtime::repack_soa16_matrix(k, ty, d_wd.as_device_ptr(), d_dim, ff_dim, stream)?;

        let d_dq = ctx.alloc_bytes(d_dim * ff_dim * 2)?;
        {
            let nb = match ty {
                GgmlType::IQ4_NL => ff_dim / 32,
                GgmlType::Q2_0 => ff_dim / 64,
                _ => ff_dim / 256,
            };
            let grid_x = (((d_dim / 16) * nb + 7) / 8) as u32;
            let mut wp = d_wd.as_device_ptr();
            let mut dp = d_dq.as_device_ptr();
            let mut ni = d_dim as i32;
            let mut ki = ff_dim as i32;
            match ty {
                GgmlType::IQ4_XS | GgmlType::IQ4_NL | GgmlType::Q2_0 => {
                    let func = match ty {
                        GgmlType::IQ4_XS => &k.dequant_iq4_xs_soa16_f16,
                        GgmlType::IQ4_NL => &k.dequant_iq4_nl_soa16_f16,
                        GgmlType::Q2_0 => &k.dequant_q2_0_soa16_f16,
                        _ => unreachable!(),
                    };
                    let mut p = [
                        &mut wp as *mut u64 as *mut c_void,
                        &mut dp as *mut u64 as *mut c_void,
                        &mut ni as *mut i32 as *mut c_void,
                        &mut ki as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_dequant_*_soa16_f16 ABI.
                    unsafe { func.launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut p)? };
                }
                _ => {
                    let (func, gp_val) = match ty {
                        GgmlType::IQ3_S => (&k.dequant_iq3_s_soa16_f16, g_iq3s),
                        GgmlType::IQ3_XXS => (&k.dequant_iq3_xxs_soa16_f16, g_iq3xxs),
                        GgmlType::IQ2_S => (&k.dequant_iq2_s_soa16_f16, g_iq2s),
                        GgmlType::IQ2_XS => (&k.dequant_iq2_xs_soa16_f16, g_iq2xs),
                        GgmlType::IQ2_XXS => (&k.dequant_iq2_xxs_soa16_f16, g_iq2xxs),
                        GgmlType::IQ1_M => (&k.dequant_iq1_m_soa16_f16, g_iq1s),
                        _ => unreachable!(),
                    };
                    let mut gp = gp_val;
                    let mut p = [
                        &mut wp as *mut u64 as *mut c_void,
                        &mut dp as *mut u64 as *mut c_void,
                        &mut gp as *mut u64 as *mut c_void,
                        &mut ni as *mut i32 as *mut c_void,
                        &mut ki as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_dequant_iq*_soa16_f16 ABI.
                    unsafe { func.launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut p)? };
                }
            }
        }
        let mut dq_f16 = vec![0u16; d_dim * ff_dim];
        d_dq.download_async(&mut dq_f16, stream)?;
        stream.synchronize()?;
        let mut row_tmp = vec![0.0f32; ff_dim];
        let mut max_dq_rel = 0.0f32;
        for r in 0..d_dim {
            dequantize_row_f32_any(ty, &raw_d[r * rb_dn..(r + 1) * rb_dn], &mut row_tmp);
            for c in 0..ff_dim {
                let g = f16_to_f32(dq_f16[r * ff_dim + c]);
                let ref_v = f16_to_f32(f32_to_f16(row_tmp[c]));
                let denom = ref_v.abs().max(1.0f32);
                let rel_e = (g - ref_v).abs() / denom;
                if rel_e > max_dq_rel {
                    max_dq_rel = rel_e;
                }
            }
        }
        if max_dq_rel > 5e-3 {
            return Err(format!("SoA16 dequant parity failed for {ty:?}: max_rel_err={max_dq_rel:.5}"));
        }

        let m_batch = 3usize;
        let mut x_host = vec![0.0f32; m_batch * d_dim];
        for (i, v) in x_host.iter_mut().enumerate() {
            *v = (((i * 29 + ti * 13 + 7) % 89) as f32 - 44.0) * 0.02;
        }
        let d_x = ctx.alloc_bytes(x_host.len() * 4)?;
        d_x.upload_async(&x_host, stream)?;
        let d_xq8 = ctx.alloc_bytes(m_batch * (d_dim / QK8_1) * Q8_1_BLOCK_BYTES)?;
        {
            let mut xp = d_x.as_device_ptr();
            let mut qp = d_xq8.as_device_ptr();
            let mut r = m_batch as i32;
            let mut ki = d_dim as i32;
            let mut p = [
                &mut xp as *mut u64 as *mut c_void,
                &mut qp as *mut u64 as *mut c_void,
                &mut r as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            let grid_x = ((m_batch * (d_dim / 32) + 3) / 4) as u32;
            // SAFETY: Argument types match k_quantize_q8_1 ABI.
            unsafe { k.quantize_q8_1.launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut p)? };
        }

        let wt = 0.37f32;
        let mut ref_out = vec![0.0f32; m_batch * d_dim];
        let mut row_g = vec![0.0f32; d_dim];
        let mut row_u = vec![0.0f32; d_dim];
        for t in 0..m_batch {
            let xt = &x_host[t * d_dim..(t + 1) * d_dim];
            let mut mid = vec![0.0f32; ff_dim];
            for r in 0..ff_dim {
                dequantize_row_f32_any(ty, &raw_g[r * rb_gu..(r + 1) * rb_gu], &mut row_g);
                dequantize_row_f32_any(ty, &raw_u[r * rb_gu..(r + 1) * rb_gu], &mut row_u);
                let mut g_acc = 0.0f64;
                let mut u_acc = 0.0f64;
                for c in 0..d_dim {
                    g_acc += (row_g[c] as f64) * (xt[c] as f64);
                    u_acc += (row_u[c] as f64) * (xt[c] as f64);
                }
                let gv = g_acc as f32;
                let silu = gv / (1.0f32 + (-gv).exp());
                mid[r] = silu * (u_acc as f32);
            }
            for r in 0..d_dim {
                dequantize_row_f32_any(ty, &raw_d[r * rb_dn..(r + 1) * rb_dn], &mut row_tmp);
                let mut acc = 0.0f64;
                for c in 0..ff_dim {
                    acc += (row_tmp[c] as f64) * (mid[c] as f64);
                }
                ref_out[t * d_dim + r] = (acc as f32) * wt;
            }
        }

        let mut desc = MoeTopKDesc::default();
        desc.n_hits = 1;
        desc.g_ptrs[0] = d_wg.as_device_ptr();
        desc.u_ptrs[0] = d_wu.as_device_ptr();
        desc.d_ptrs[0] = d_wd.as_device_ptr();
        desc.weights[0] = wt;
        let db = core::mem::size_of::<MoeTopKDesc>();
        let d_desc = ctx.alloc_bytes(db)?;
        // SAFETY: MoeTopKDesc is repr(C) POD matching device struct layout.
        let desc_bytes = unsafe { core::slice::from_raw_parts(&desc as *const MoeTopKDesc as *const u8, db) };
        d_desc.upload_async(desc_bytes, stream)?;
        let d_mid = ctx.alloc_bytes(4 * (ff_dim / 32) * Q8_1_BLOCK_BYTES)?;
        let d_tmp = ctx.alloc_bytes(d_dim * 4)?;
        {
            let mut dp = d_desc.as_device_ptr();
            let mut xp = d_xq8.as_device_ptr();
            let mut mp = d_mid.as_device_ptr();
            let mut tdp = d_tmp.as_device_ptr();
            let mut ffi = ff_dim as i32;
            let mut di = d_dim as i32;
            let gu_tiles = (ff_dim / 64) as u32;
            let dn_tiles = ((d_dim + 127) / 128) as u32;
            match ty {
                GgmlType::IQ4_XS | GgmlType::IQ4_NL | GgmlType::Q2_0 => {
                    let (f_gu, f_dn) = match ty {
                        GgmlType::IQ4_XS => (&k.moe_topk_iq4_xs_gu, &k.moe_topk_iq4_xs_dn),
                        GgmlType::IQ4_NL => (&k.moe_topk_iq4_nl_gu, &k.moe_topk_iq4_nl_dn),
                        GgmlType::Q2_0 => (&k.moe_topk_q2_0_gu, &k.moe_topk_q2_0_dn),
                        _ => unreachable!(),
                    };
                    let mut p1 = [
                        &mut dp as *mut u64 as *mut c_void,
                        &mut xp as *mut u64 as *mut c_void,
                        &mut mp as *mut u64 as *mut c_void,
                        &mut ffi as *mut i32 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                    ];
                    let mut p2 = [
                        &mut dp as *mut u64 as *mut c_void,
                        &mut mp as *mut u64 as *mut c_void,
                        &mut tdp as *mut u64 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                        &mut ffi as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_moe_topk_*_soa16_{gu_q8,down_p4} ABI.
                    unsafe {
                        f_gu.launch((gu_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p1)?;
                        f_dn.launch((dn_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p2)?;
                    }
                }
                _ => {
                    let (f_gu, f_dn, g_val) = match ty {
                        GgmlType::IQ3_S => (&k.moe_topk_iq3_s_gu, &k.moe_topk_iq3_s_dn, g_iq3s),
                        GgmlType::IQ3_XXS => (&k.moe_topk_iq3_xxs_gu, &k.moe_topk_iq3_xxs_dn, g_iq3xxs),
                        GgmlType::IQ2_S => (&k.moe_topk_iq2_s_gu, &k.moe_topk_iq2_s_dn, g_iq2s),
                        GgmlType::IQ2_XS => (&k.moe_topk_iq2_xs_gu, &k.moe_topk_iq2_xs_dn, g_iq2xs),
                        GgmlType::IQ2_XXS => (&k.moe_topk_iq2_xxs_gu, &k.moe_topk_iq2_xxs_dn, g_iq2xxs),
                        GgmlType::IQ1_M => (&k.moe_topk_iq1_m_gu, &k.moe_topk_iq1_m_dn, g_iq1s),
                        _ => unreachable!(),
                    };
                    let mut gp = g_val;
                    let mut p1 = [
                        &mut dp as *mut u64 as *mut c_void,
                        &mut xp as *mut u64 as *mut c_void,
                        &mut mp as *mut u64 as *mut c_void,
                        &mut gp as *mut u64 as *mut c_void,
                        &mut ffi as *mut i32 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                    ];
                    let mut p2 = [
                        &mut dp as *mut u64 as *mut c_void,
                        &mut mp as *mut u64 as *mut c_void,
                        &mut tdp as *mut u64 as *mut c_void,
                        &mut gp as *mut u64 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                        &mut ffi as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_moe_topk_iq*_soa16_{gu_q8,down_p4} ABI.
                    unsafe {
                        f_gu.launch((gu_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p1)?;
                        f_dn.launch((dn_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p2)?;
                    }
                }
            }
        }
        let mut topk_out = vec![0.0f32; d_dim];
        d_tmp.download_async(&mut topk_out, stream)?;
        stream.synchronize()?;
        let mut en = 0.0f64;
        let mut ed = 1e-6f64;
        for i in 0..d_dim {
            let diff = (topk_out[i] - ref_out[i]) as f64;
            en += diff * diff;
            ed += (ref_out[i] as f64) * (ref_out[i] as f64);
        }
        let rel_topk = (en / ed).sqrt() as f32;
        if rel_topk > max_rel {
            max_rel = rel_topk;
        }
        if rel_topk > 0.04 {
            return Err(format!("SoA16 topk MoE parity failed for {ty:?}: rel_err={rel_topk:.5}"));
        }

        let gd = MoeGroupDesc {
            gate_ptr: d_wg.as_device_ptr(),
            up_ptr: d_wu.as_device_ptr(),
            down_ptr: d_wd.as_device_ptr(),
            m_cnt: m_batch as i32,
            mid_base: 0,
            tok_ids: [0, 1, 2, 0],
            weights: [wt, wt, wt, 0.0],
        };
        let gb = core::mem::size_of::<MoeGroupDesc>();
        let d_grp = ctx.alloc_bytes(gb)?;
        // SAFETY: MoeGroupDesc is repr(C) POD matching device struct layout.
        let grp_bytes = unsafe { core::slice::from_raw_parts(&gd as *const MoeGroupDesc as *const u8, gb) };
        d_grp.upload_async(grp_bytes, stream)?;
        let d_gtmp = ctx.alloc_bytes(m_batch * d_dim * 4)?;
        let d_gout = ctx.alloc_bytes(m_batch * d_dim * 4)?;
        d_gout.memset_zero_async(0, d_gout.bytes(), stream)?;
        {
            let mut dp = d_grp.as_device_ptr();
            let mut xp = d_xq8.as_device_ptr();
            let mut mp = d_mid.as_device_ptr();
            let mut op = d_gtmp.as_device_ptr();
            let mut nd = 1i32;
            let mut ffi = ff_dim as i32;
            let mut di = d_dim as i32;
            let gu_tiles = (ff_dim / 64) as u32;
            let dn_tiles = ((d_dim + 127) / 128) as u32;
            match ty {
                GgmlType::IQ4_XS | GgmlType::IQ4_NL | GgmlType::Q2_0 => {
                    let (f_gu, f_dn) = match ty {
                        GgmlType::IQ4_XS => (&k.moe_grouped_iq4_xs_gu, &k.moe_grouped_iq4_xs_dn),
                        GgmlType::IQ4_NL => (&k.moe_grouped_iq4_nl_gu, &k.moe_grouped_iq4_nl_dn),
                        GgmlType::Q2_0 => (&k.moe_grouped_q2_0_gu, &k.moe_grouped_q2_0_dn),
                        _ => unreachable!(),
                    };
                    let mut p1 = [
                        &mut dp as *mut u64 as *mut c_void,
                        &mut xp as *mut u64 as *mut c_void,
                        &mut mp as *mut u64 as *mut c_void,
                        &mut nd as *mut i32 as *mut c_void,
                        &mut ffi as *mut i32 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                    ];
                    let mut p2 = [
                        &mut dp as *mut u64 as *mut c_void,
                        &mut mp as *mut u64 as *mut c_void,
                        &mut op as *mut u64 as *mut c_void,
                        &mut nd as *mut i32 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                        &mut ffi as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_moe_grouped_*_soa16_{gu_q8,down} ABI.
                    unsafe {
                        f_gu.launch((gu_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p1)?;
                        f_dn.launch((dn_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p2)?;
                    }
                }
                _ => {
                    let (f_gu, f_dn, g_val) = match ty {
                        GgmlType::IQ3_S => (&k.moe_grouped_iq3_s_gu, &k.moe_grouped_iq3_s_dn, g_iq3s),
                        GgmlType::IQ3_XXS => (&k.moe_grouped_iq3_xxs_gu, &k.moe_grouped_iq3_xxs_dn, g_iq3xxs),
                        GgmlType::IQ2_S => (&k.moe_grouped_iq2_s_gu, &k.moe_grouped_iq2_s_dn, g_iq2s),
                        GgmlType::IQ2_XS => (&k.moe_grouped_iq2_xs_gu, &k.moe_grouped_iq2_xs_dn, g_iq2xs),
                        GgmlType::IQ2_XXS => (&k.moe_grouped_iq2_xxs_gu, &k.moe_grouped_iq2_xxs_dn, g_iq2xxs),
                        GgmlType::IQ1_M => (&k.moe_grouped_iq1_m_gu, &k.moe_grouped_iq1_m_dn, g_iq1s),
                        _ => unreachable!(),
                    };
                    let mut gp = g_val;
                    let mut p1 = [
                        &mut dp as *mut u64 as *mut c_void,
                        &mut xp as *mut u64 as *mut c_void,
                        &mut mp as *mut u64 as *mut c_void,
                        &mut gp as *mut u64 as *mut c_void,
                        &mut nd as *mut i32 as *mut c_void,
                        &mut ffi as *mut i32 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                    ];
                    let mut p2 = [
                        &mut dp as *mut u64 as *mut c_void,
                        &mut mp as *mut u64 as *mut c_void,
                        &mut op as *mut u64 as *mut c_void,
                        &mut gp as *mut u64 as *mut c_void,
                        &mut nd as *mut i32 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                        &mut ffi as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_moe_grouped_iq*_soa16_{gu_q8,down} ABI.
                    unsafe {
                        f_gu.launch((gu_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p1)?;
                        f_dn.launch((dn_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p2)?;
                    }
                }
            }
            let mut dst = d_gout.as_device_ptr();
            let mut td = d_gtmp.as_device_ptr();
            let mut sh = 0u64;
            let mut sc = 0u64;
            let mut mi = m_batch as i32;
            let mut p3 = [
                &mut dst as *mut u64 as *mut c_void,
                &mut td as *mut u64 as *mut c_void,
                &mut sh as *mut u64 as *mut c_void,
                &mut sc as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut nd as *mut i32 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_moe_grouped_reduce_add_shexp ABI.
            unsafe {
                k.moe_grouped_reduce_add_shexp.launch(
                    (((d_dim + 255) / 256) as u32, m_batch as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p3,
                )?;
            }
        }
        let mut grp_out = vec![0.0f32; m_batch * d_dim];
        d_gout.download_async(&mut grp_out, stream)?;
        stream.synchronize()?;
        let mut gen = 0.0f64;
        let mut ged = 1e-6f64;
        for i in 0..m_batch * d_dim {
            let diff = (grp_out[i] - ref_out[i]) as f64;
            gen += diff * diff;
            ged += (ref_out[i] as f64) * (ref_out[i] as f64);
        }
        let rel_grp = (gen / ged).sqrt() as f32;
        if rel_grp > max_rel {
            max_rel = rel_grp;
        }
        if rel_grp > 0.04 {
            return Err(format!("SoA16 grouped MoE parity failed for {ty:?}: rel_err={rel_grp:.5}"));
        }

        let n_det_g = 8usize;
        let mut det_grps = Vec::with_capacity(n_det_g + 1);
        for gi in 0..n_det_g {
            let gf = gi as f32;
            det_grps.push(MoeGroupDesc {
                gate_ptr: d_wg.as_device_ptr(),
                up_ptr: d_wu.as_device_ptr(),
                down_ptr: d_wd.as_device_ptr(),
                m_cnt: m_batch as i32,
                mid_base: (gi * m_batch) as i32,
                tok_ids: [0, 1, 2, 0],
                weights: [
                    wt * (0.37 + 0.19 * gf),
                    wt * (0.29 + 0.13 * gf),
                    wt * (0.41 + 0.11 * gf),
                    0.0,
                ],
            });
        }
        det_grps.push(MoeGroupDesc {
            gate_ptr: 0,
            up_ptr: 0,
            down_ptr: 0,
            m_cnt: n_det_g as i32,
            mid_base: 0,
            tok_ids: [0; 4],
            weights: [0.0; 4],
        });
        let det_gb = det_grps.len() * gb;
        let d_det_grp = ctx.alloc_bytes(det_gb)?;
        // SAFETY: det_grps is a contiguous slice of repr(C) POD MoeGroupDesc matching device struct layout.
        let det_grp_bytes = unsafe {
            core::slice::from_raw_parts(det_grps.as_ptr() as *const u8, det_gb)
        };
        d_det_grp.upload_async(det_grp_bytes, stream)?;
        let d_det_mid = ctx.alloc_bytes(n_det_g * m_batch * (ff_dim / 32) * Q8_1_BLOCK_BYTES)?;
        let d_det_tmp = ctx.alloc_bytes(n_det_g * m_batch * d_dim * 4)?;
        let d_det_out = [
            ctx.alloc_bytes(m_batch * d_dim * 4)?,
            ctx.alloc_bytes(m_batch * d_dim * 4)?,
        ];
        let nd_modes = [n_det_g as i32, -(n_det_g as i32)];
        let gu_tiles_det = (n_det_g * (ff_dim / 64)) as u32;
        let dn_tiles_det = (n_det_g * ((d_dim + 127) / 128)) as u32;
        for run_i in 0..2 {
            d_det_out[run_i].memset_zero_async(0, d_det_out[run_i].bytes(), stream)?;
            let mut dp = d_det_grp.as_device_ptr();
            let mut xp = d_xq8.as_device_ptr();
            let mut mp = d_det_mid.as_device_ptr();
            let mut op = d_det_tmp.as_device_ptr();
            let mut nd = nd_modes[run_i];
            let mut ffi = ff_dim as i32;
            let mut di = d_dim as i32;
            match ty {
                GgmlType::IQ4_XS | GgmlType::IQ4_NL | GgmlType::Q2_0 => {
                    let (f_gu, f_dn) = match ty {
                        GgmlType::IQ4_XS => (&k.moe_grouped_iq4_xs_gu, &k.moe_grouped_iq4_xs_dn),
                        GgmlType::IQ4_NL => (&k.moe_grouped_iq4_nl_gu, &k.moe_grouped_iq4_nl_dn),
                        GgmlType::Q2_0 => (&k.moe_grouped_q2_0_gu, &k.moe_grouped_q2_0_dn),
                        _ => unreachable!(),
                    };
                    let mut p1 = [
                        &mut dp as *mut u64 as *mut c_void,
                        &mut xp as *mut u64 as *mut c_void,
                        &mut mp as *mut u64 as *mut c_void,
                        &mut nd as *mut i32 as *mut c_void,
                        &mut ffi as *mut i32 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                    ];
                    let mut p2 = [
                        &mut dp as *mut u64 as *mut c_void,
                        &mut mp as *mut u64 as *mut c_void,
                        &mut op as *mut u64 as *mut c_void,
                        &mut nd as *mut i32 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                        &mut ffi as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_moe_grouped_*_soa16_{gu_q8,down} ABI.
                    unsafe {
                        f_gu.launch((gu_tiles_det, 1, 1), (256, 1, 1), 0, stream, &mut p1)?;
                        f_dn.launch((dn_tiles_det, 1, 1), (256, 1, 1), 0, stream, &mut p2)?;
                    }
                }
                _ => {
                    let (f_gu, f_dn, g_val) = match ty {
                        GgmlType::IQ3_S => (&k.moe_grouped_iq3_s_gu, &k.moe_grouped_iq3_s_dn, g_iq3s),
                        GgmlType::IQ3_XXS => (&k.moe_grouped_iq3_xxs_gu, &k.moe_grouped_iq3_xxs_dn, g_iq3xxs),
                        GgmlType::IQ2_S => (&k.moe_grouped_iq2_s_gu, &k.moe_grouped_iq2_s_dn, g_iq2s),
                        GgmlType::IQ2_XS => (&k.moe_grouped_iq2_xs_gu, &k.moe_grouped_iq2_xs_dn, g_iq2xs),
                        GgmlType::IQ2_XXS => (&k.moe_grouped_iq2_xxs_gu, &k.moe_grouped_iq2_xxs_dn, g_iq2xxs),
                        GgmlType::IQ1_M => (&k.moe_grouped_iq1_m_gu, &k.moe_grouped_iq1_m_dn, g_iq1s),
                        _ => unreachable!(),
                    };
                    let mut gp = g_val;
                    let mut p1 = [
                        &mut dp as *mut u64 as *mut c_void,
                        &mut xp as *mut u64 as *mut c_void,
                        &mut mp as *mut u64 as *mut c_void,
                        &mut gp as *mut u64 as *mut c_void,
                        &mut nd as *mut i32 as *mut c_void,
                        &mut ffi as *mut i32 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                    ];
                    let mut p2 = [
                        &mut dp as *mut u64 as *mut c_void,
                        &mut mp as *mut u64 as *mut c_void,
                        &mut op as *mut u64 as *mut c_void,
                        &mut gp as *mut u64 as *mut c_void,
                        &mut nd as *mut i32 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                        &mut ffi as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_moe_grouped_iq*_soa16_{gu_q8,down} ABI.
                    unsafe {
                        f_gu.launch((gu_tiles_det, 1, 1), (256, 1, 1), 0, stream, &mut p1)?;
                        f_dn.launch((dn_tiles_det, 1, 1), (256, 1, 1), 0, stream, &mut p2)?;
                    }
                }
            }
            let mut dst = d_det_out[run_i].as_device_ptr();
            let mut td = d_det_tmp.as_device_ptr();
            let mut sh = 0u64;
            let mut sc = 0u64;
            let mut mi = m_batch as i32;
            let mut p3 = [
                &mut dst as *mut u64 as *mut c_void,
                &mut td as *mut u64 as *mut c_void,
                &mut sh as *mut u64 as *mut c_void,
                &mut sc as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut nd as *mut i32 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_moe_grouped_reduce_add_shexp ABI.
            unsafe {
                k.moe_grouped_reduce_add_shexp.launch(
                    (((d_dim + 255) / 256) as u32, m_batch as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p3,
                )?;
            }
        }
        let mut det0 = vec![0.0f32; m_batch * d_dim];
        let mut det1 = vec![0.0f32; m_batch * d_dim];
        d_det_out[0].download_async(&mut det0, stream)?;
        d_det_out[1].download_async(&mut det1, stream)?;
        stream.synchronize()?;
        for i in 0..m_batch * d_dim {
            if det0[i].to_bits() != det1[i].to_bits() {
                return Err(format!(
                    "SoA16 grouped MoE determinism failed for {ty:?} at idx={i}: 0x{:08x} != 0x{:08x}",
                    det0[i].to_bits(),
                    det1[i].to_bits()
                ));
            }
        }
    }
    Ok(max_rel)
}

pub(super) fn verify_gdn_wy_parity(
    ctx: &CudaContext,
    k: &Kernels,
    cublas: &ti_cuda::CublasHandle,
    stream: &CudaStream,
) -> Result<f32, String> {
    let m = 64usize;
    let h_k = 2usize;
    let h_v = 4usize;
    let conv_ch = (2 * h_k + h_v) * 128;
    let mut qkv = vec![0.0f32; m * conv_ch];
    let mut beta = vec![0.0f32; m * h_v];
    let mut g_arr = vec![0.0f32; m * h_v];
    for t in 0..m {
        for h in 0..h_k {
            let mut nq = 0.0f32;
            let mut nk = 0.0f32;
            for d in 0..128 {
                let qv = (((t * 17 + h * 31 + d * 13) % 53) as f32 - 26.0) * 0.02;
                let kv = (((t * 23 + h * 19 + d * 7) % 53) as f32 - 26.0) * 0.02;
                qkv[t * conv_ch + h * 128 + d] = qv;
                qkv[t * conv_ch + (h_k + h) * 128 + d] = kv;
                nq += qv * qv;
                nk += kv * kv;
            }
            let iq = (nq + 1e-6).sqrt().recip();
            let ik = (nk + 1e-6).sqrt().recip();
            for d in 0..128 {
                qkv[t * conv_ch + h * 128 + d] *= iq;
                qkv[t * conv_ch + (h_k + h) * 128 + d] *= ik;
            }
        }
        for hv in 0..h_v {
            for d in 0..128 {
                qkv[t * conv_ch + (2 * h_k + hv) * 128 + d] =
                    (((t * 11 + hv * 29 + d * 5) % 41) as f32 - 20.0) * 0.03;
            }
            beta[t * h_v + hv] = 0.15 + 0.05 * ((t + hv) % 5) as f32;
            g_arr[t * h_v + hv] = -0.02 - 0.01 * ((t + hv) % 4) as f32;
        }
    }

    let d_qkv = ctx.alloc_bytes(qkv.len() * 4)?;
    d_qkv.upload_async(&qkv, stream)?;
    let d_beta = ctx.alloc_bytes(beta.len() * 4)?;
    d_beta.upload_async(&beta, stream)?;
    let d_g = ctx.alloc_bytes(g_arr.len() * 4)?;
    d_g.upload_async(&g_arr, stream)?;
    let d_s_step = ctx.alloc_bytes(h_v * 16384 * 4)?;
    d_s_step.memset_zero_async(0, d_s_step.bytes(), stream)?;
    let d_o_step = ctx.alloc_bytes(m * h_v * 128 * 4)?;

    for t in 0..m {
        let mut p_qkv = d_qkv.as_device_ptr();
        let mut p_b = d_beta.as_device_ptr();
        let mut p_g = d_g.as_device_ptr();
        let mut p_s = d_s_step.as_device_ptr();
        let mut p_o = d_o_step.as_device_ptr();
        let mut ti = t as i32;
        let mut hki = h_k as i32;
        let mut hvi = h_v as i32;
        let mut cci = conv_ch as i32;
        let mut rmode = 0i32;
        let mut params = [
            &mut p_qkv as *mut u64 as *mut c_void,
            &mut p_b as *mut u64 as *mut c_void,
            &mut p_g as *mut u64 as *mut c_void,
            &mut p_s as *mut u64 as *mut c_void,
            &mut p_o as *mut u64 as *mut c_void,
            &mut ti as *mut i32 as *mut c_void,
            &mut hki as *mut i32 as *mut c_void,
            &mut hvi as *mut i32 as *mut c_void,
            &mut cci as *mut i32 as *mut c_void,
            &mut rmode as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_gdn_state_update_step ABI.
        unsafe {
            k.gdn_state_update_step.launch(
                ((h_v * 4) as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )?;
        }
    }

    let d_s_wy = ctx.alloc_bytes(h_v * 16384 * 4)?;
    d_s_wy.memset_zero_async(0, d_s_wy.bytes(), stream)?;
    let d_o_wy = ctx.alloc_bytes(m * h_v * 128 * 4)?;
    let d_g_cs = ctx.alloc_bytes(h_v * 64 * 4)?;
    let d_kb = ctx.alloc_bytes(h_v * 64 * 128 * 2)?;
    let d_k = ctx.alloc_bytes(h_v * 64 * 128 * 2)?;
    let d_q = ctx.alloc_bytes(h_v * 64 * 128 * 2)?;
    let d_vb = ctx.alloc_bytes(h_v * 64 * 128 * 2)?;
    let d_kk = ctx.alloc_bytes(h_v * 64 * 64 * 4)?;
    let d_t = ctx.alloc_bytes(h_v * 64 * 64 * 2)?;
    let d_kbe = ctx.alloc_bytes(h_v * 64 * 128 * 2)?;
    let d_kte = ctx.alloc_bytes(h_v * 64 * 128 * 2)?;
    let d_qe = ctx.alloc_bytes(h_v * 64 * 128 * 2)?;
    let d_w = ctx.alloc_bytes(h_v * 64 * 128 * 2)?;
    let d_u = ctx.alloc_bytes(h_v * 64 * 128 * 4)?;
    let d_sf16 = ctx.alloc_bytes(h_v * 128 * 128 * 2)?;
    d_sf16.memset_zero_async(0, d_sf16.bytes(), stream)?;
    let d_ws = ctx.alloc_bytes(h_v * 64 * 128 * 4)?;
    let d_vn = ctx.alloc_bytes(h_v * 64 * 128 * 2)?;
    let d_oi = ctx.alloc_bytes(h_v * 64 * 128 * 4)?;
    let d_qk = ctx.alloc_bytes(h_v * 64 * 64 * 4)?;
    let d_qkm = ctx.alloc_bytes(h_v * 64 * 64 * 2)?;
    let d_oa = ctx.alloc_bytes(h_v * 64 * 128 * 4)?;
    let d_ds = ctx.alloc_bytes(h_v * 128 * 128 * 4)?;

    {
        let mut p_qkv = d_qkv.as_device_ptr();
        let mut p_b = d_beta.as_device_ptr();
        let mut p_g = d_g.as_device_ptr();
        let mut p_gc = d_g_cs.as_device_ptr();
        let mut p_kb = d_kb.as_device_ptr();
        let mut p_k = d_k.as_device_ptr();
        let mut p_q = d_q.as_device_ptr();
        let mut p_vb = d_vb.as_device_ptr();
        let mut mi = m as i32;
        let mut cs = 0i32;
        let mut cl = 64i32;
        let mut hki = h_k as i32;
        let mut hvi = h_v as i32;
        let mut cci = conv_ch as i32;
        let mut rm = 0i32;
        let mut p = [
            &mut p_qkv as *mut u64 as *mut c_void,
            &mut p_b as *mut u64 as *mut c_void,
            &mut p_g as *mut u64 as *mut c_void,
            &mut p_gc as *mut u64 as *mut c_void,
            &mut p_kb as *mut u64 as *mut c_void,
            &mut p_k as *mut u64 as *mut c_void,
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_vb as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut cs as *mut i32 as *mut c_void,
            &mut cl as *mut i32 as *mut c_void,
            &mut hki as *mut i32 as *mut c_void,
            &mut hvi as *mut i32 as *mut c_void,
            &mut cci as *mut i32 as *mut c_void,
            &mut rm as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_gdn_wy_prep_chunk ABI.
        unsafe { k.gdn_wy_prep_chunk.launch((h_v as u32, 1, 1), (128, 1, 1), 0, stream, &mut p)? };
    }
    cublas.gemm_strided_batched_f16_in(
        CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, 128, 1.0,
        d_k.as_device_ptr(), 128, 8192,
        d_kb.as_device_ptr(), 128, 8192,
        0.0, d_kk.as_device_ptr(), CUDA_R_32F, 64, 4096, h_v, stream,
    )?;
    {
        let mut a = d_kk.as_device_ptr();
        let mut b = d_g_cs.as_device_ptr();
        let mut c = d_t.as_device_ptr();
        let mut hvi = h_v as i32;
        let mut p = [
            &mut a as *mut u64 as *mut c_void,
            &mut b as *mut u64 as *mut c_void,
            &mut c as *mut u64 as *mut c_void,
            &mut hvi as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_gdn_wy_tri_inv_64 ABI.
        unsafe { k.gdn_wy_tri_inv_64.launch((h_v as u32, 1, 1), (64, 1, 1), 0, stream, &mut p)? };
    }
    {
        let mut a = d_kb.as_device_ptr();
        let mut b = d_k.as_device_ptr();
        let mut c = d_q.as_device_ptr();
        let mut d = d_g_cs.as_device_ptr();
        let mut e = d_kbe.as_device_ptr();
        let mut f = d_kte.as_device_ptr();
        let mut g = d_qe.as_device_ptr();
        let mut hvi = h_v as i32;
        let mut p = [
            &mut a as *mut u64 as *mut c_void,
            &mut b as *mut u64 as *mut c_void,
            &mut c as *mut u64 as *mut c_void,
            &mut d as *mut u64 as *mut c_void,
            &mut e as *mut u64 as *mut c_void,
            &mut f as *mut u64 as *mut c_void,
            &mut g as *mut u64 as *mut c_void,
            &mut hvi as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_gdn_wy_scale_for_state ABI.
        unsafe { k.gdn_wy_scale_for_state.launch((h_v as u32, 1, 1), (128, 1, 1), 0, stream, &mut p)? };
    }
    cublas.gemm_strided_batched_f16_in(
        CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 64, 1.0,
        d_kbe.as_device_ptr(), 128, 8192,
        d_t.as_device_ptr(), 64, 4096,
        0.0, d_w.as_device_ptr(), CUDA_R_16F, 128, 8192, h_v, stream,
    )?;
    cublas.gemm_strided_batched_f16_in(
        CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 64, 1.0,
        d_vb.as_device_ptr(), 128, 8192,
        d_t.as_device_ptr(), 64, 4096,
        0.0, d_u.as_device_ptr(), CUDA_R_32F, 128, 8192, h_v, stream,
    )?;
    cublas.gemm_strided_batched_f16_in(
        CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 128, 1.0,
        d_sf16.as_device_ptr(), 128, 16384,
        d_w.as_device_ptr(), 128, 8192,
        0.0, d_ws.as_device_ptr(), CUDA_R_32F, 128, 8192, h_v, stream,
    )?;
    {
        let mut a = d_u.as_device_ptr();
        let mut b = d_ws.as_device_ptr();
        let mut c = d_vn.as_device_ptr();
        let mut n = (h_v * 64 * 128) as i32;
        let mut p = [
            &mut a as *mut u64 as *mut c_void,
            &mut b as *mut u64 as *mut c_void,
            &mut c as *mut u64 as *mut c_void,
            &mut n as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_gdn_wy_sub_to_f16 ABI.
        unsafe {
            k.gdn_wy_sub_to_f16.launch(
                (((h_v * 64 * 128 + 255) / 256) as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut p,
            )?;
        }
    }
    cublas.gemm_strided_batched_f16_in(
        CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 128, 1.0,
        d_sf16.as_device_ptr(), 128, 16384,
        d_qe.as_device_ptr(), 128, 8192,
        0.0, d_oi.as_device_ptr(), CUDA_R_32F, 128, 8192, h_v, stream,
    )?;
    cublas.gemm_strided_batched_f16_in(
        CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, 128, 1.0,
        d_k.as_device_ptr(), 128, 8192,
        d_q.as_device_ptr(), 128, 8192,
        0.0, d_qk.as_device_ptr(), CUDA_R_32F, 64, 4096, h_v, stream,
    )?;
    {
        let mut a = d_qk.as_device_ptr();
        let mut b = d_g_cs.as_device_ptr();
        let mut c = d_qkm.as_device_ptr();
        let mut hvi = h_v as i32;
        let mut p = [
            &mut a as *mut u64 as *mut c_void,
            &mut b as *mut u64 as *mut c_void,
            &mut c as *mut u64 as *mut c_void,
            &mut hvi as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_gdn_wy_mask_qk_decay ABI.
        unsafe { k.gdn_wy_mask_qk_decay.launch((h_v as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)? };
    }
    cublas.gemm_strided_batched_f16_in(
        CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 64, 1.0,
        d_vn.as_device_ptr(), 128, 8192,
        d_qkm.as_device_ptr(), 64, 4096,
        0.0, d_oa.as_device_ptr(), CUDA_R_32F, 128, 8192, h_v, stream,
    )?;
    cublas.gemm_strided_batched_f16_in(
        CUBLAS_OP_N, CUBLAS_OP_T, 128, 128, 64, 1.0,
        d_vn.as_device_ptr(), 128, 8192,
        d_kte.as_device_ptr(), 128, 8192,
        0.0, d_ds.as_device_ptr(), CUDA_R_32F, 128, 16384, h_v, stream,
    )?;
    {
        let mut a = d_oi.as_device_ptr();
        let mut b = d_oa.as_device_ptr();
        let mut c = d_o_wy.as_device_ptr();
        let mut d = d_ds.as_device_ptr();
        let mut e = d_g_cs.as_device_ptr();
        let mut f = d_s_wy.as_device_ptr();
        let mut mi = m as i32;
        let mut cs = 0i32;
        let mut cl = 64i32;
        let mut hvi = h_v as i32;
        let mut p = [
            &mut a as *mut u64 as *mut c_void,
            &mut b as *mut u64 as *mut c_void,
            &mut c as *mut u64 as *mut c_void,
            &mut d as *mut u64 as *mut c_void,
            &mut e as *mut u64 as *mut c_void,
            &mut f as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut cs as *mut i32 as *mut c_void,
            &mut cl as *mut i32 as *mut c_void,
            &mut hvi as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_gdn_wy_finish_chunk ABI.
        unsafe { k.gdn_wy_finish_chunk.launch((h_v as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)? };
    }

    let mut o_step = vec![0.0f32; m * h_v * 128];
    let mut o_wy = vec![0.0f32; m * h_v * 128];
    let mut s_step = vec![0.0f32; h_v * 16384];
    let mut s_wy = vec![0.0f32; h_v * 16384];
    d_o_step.download_async(&mut o_step, stream)?;
    d_o_wy.download_async(&mut o_wy, stream)?;
    d_s_step.download_async(&mut s_step, stream)?;
    d_s_wy.download_async(&mut s_wy, stream)?;
    stream.synchronize()?;

    let mut max_err = 0.0f32;
    for (&a, &b) in o_step.iter().zip(o_wy.iter()) {
        let e = (a - b).abs();
        if e > max_err {
            max_err = e;
        }
    }
    let mut max_s_err = 0.0f32;
    for (&a, &b) in s_step.iter().zip(s_wy.iter()) {
        let e = (a - b).abs();
        if e > max_s_err {
            max_s_err = e;
        }
    }
    if max_s_err > max_err {
        max_err = max_s_err;
    }
    if max_err > 5e-3 {
        return Err(format!(
            "GDN WY vs step max abs err {max_err:.6} (s_err={max_s_err:.6}) > 5e-3"
        ));
    }
    Ok(max_err)
}

