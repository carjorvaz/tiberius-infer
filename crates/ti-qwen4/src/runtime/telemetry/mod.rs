#[cfg(feature = "gpu-self-test")]
mod arch;
#[cfg(feature = "gpu-self-test")]
mod soa_gdn;
#[cfg(feature = "gpu-self-test")]
mod wave12_13a;
#[cfg(feature = "gpu-self-test")]
mod wave13b_14a;

#[cfg(feature = "gpu-self-test")]
use std::ffi::c_void;

#[cfg(feature = "gpu-self-test")]
use ti_cuda::CudaContext;
#[cfg(feature = "gpu-self-test")]
use ti_format::gguf::GgmlType;

#[cfg(feature = "gpu-self-test")]
use crate::quants::{dequantize_row_f32_any, f16_to_f32, f32_to_f16, QK8_1};
use crate::runtime::Qwen4Runtime;
#[cfg(feature = "gpu-self-test")]
use crate::runtime::{ty_to_embed_code, Kernels, Q8_1_BLOCK_BYTES};
#[cfg(feature = "gpu-self-test")]
use crate::tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID,
};

#[derive(Clone, Debug, Default)]
pub struct Qwen4Stats {
    pub decode_tokens: u64,
    pub prefill_tokens: u64,
    pub ple_us: u64,
    pub gdn_us: u64,
    pub qsa_us: u64,
    pub moe_gpu_us: u64,
    pub moe_cpu_us: u64,
    pub pcie_dma_us: u64,
    pub trunk_us: u64,
    pub mtp_us: u64,
    pub mtp_drafted: u64,
    pub graph_launches: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Qwen4PhaseTelemetry {
    pub decode_tokens: u64,
    pub prefill_tokens: u64,
    pub ple_us: u64,
    pub gdn_us: u64,
    pub qsa_us: u64,
    pub moe_gpu_us: u64,
    pub moe_cpu_us: u64,
    pub pcie_dma_us: u64,
    pub trunk_us: u64,
    pub mtp_us: u64,
    pub mtp_drafted: u64,
    pub graph_launches: u64,
    pub vcache_full_resident: bool,
    pub vcache_resident_experts: usize,
    pub vcache_total_slots: usize,
    pub vcache_hits: u64,
    pub vcache_misses: u64,
    pub vcache_swaps: u64,
    pub vram_bytes: usize,
    pub checkpoint_count: usize,
    pub checkpoint_bytes: usize,
}

impl Qwen4PhaseTelemetry {
    pub fn from_runtime(rt: &Qwen4Runtime) -> Self {
        Self {
            decode_tokens: rt.stats.decode_tokens,
            prefill_tokens: rt.stats.prefill_tokens,
            ple_us: rt.stats.ple_us,
            gdn_us: rt.stats.gdn_us,
            qsa_us: rt.stats.qsa_us,
            moe_gpu_us: rt.stats.moe_gpu_us,
            moe_cpu_us: rt.stats.moe_cpu_us,
            pcie_dma_us: rt.stats.pcie_dma_us,
            trunk_us: rt.stats.trunk_us,
            mtp_us: rt.stats.mtp_us,
            mtp_drafted: rt.stats.mtp_drafted,
            graph_launches: rt.stats.graph_launches,
            vcache_full_resident: rt.vcache.full_resident,
            vcache_resident_experts: rt.vcache.resident_experts,
            vcache_total_slots: rt.vcache.total_slots,
            vcache_hits: rt.vcache.hits,
            vcache_misses: rt.vcache.misses,
            vcache_swaps: rt.vcache.swaps,
            vram_bytes: rt.vram_bytes(),
            checkpoint_count: rt.checkpoints.len(),
            checkpoint_bytes: rt.checkpoints.total_bytes(),
        }
    }
}

#[cfg(feature = "gpu-self-test")]
#[derive(Clone, Debug, Default)]
pub struct KernelParityReport {
    pub checked_quants: usize,
    pub max_gemv_rel_err: f32,
    pub max_soa16_rel_err: f32,
    pub max_gdn_wy_err: f32,
}

#[cfg(feature = "gpu-self-test")]
pub(super) fn fill_pseudo_random_bytes(seed: u64, buf: &mut [u8]) {
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    for b in buf.iter_mut() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *b = (s & 0xff) as u8;
    }
}

#[cfg(feature = "gpu-self-test")]
pub(super) fn sanitize_fp16_scales(ty: GgmlType, raw: &mut [u8], k_cols: usize) {
    let Ok(row_bytes) = ty.nbytes(k_cols) else {
        return;
    };
    if row_bytes == 0 {
        return;
    }
    let mut seq = 1usize;
    let mut next_f16 = || -> [u8; 2] {
        let sign = if (seq & 3) == 0 { -1.0f32 } else { 1.0f32 };
        let val = sign * (0.0625f32 + 0.03125f32 * ((seq * 7) % 13) as f32);
        seq += 1;
        f32_to_f16(val).to_le_bytes()
    };
    for row in raw.chunks_exact_mut(row_bytes) {
        match ty {
            GgmlType::Q2_0 => {
                for blk in row.chunks_exact_mut(18) {
                    blk[0..2].copy_from_slice(&next_f16());
                }
            }
            GgmlType::IQ4_NL => {
                for blk in row.chunks_exact_mut(18) {
                    blk[0..2].copy_from_slice(&next_f16());
                }
            }
            GgmlType::Q8_0 => {
                for blk in row.chunks_exact_mut(34) {
                    blk[0..2].copy_from_slice(&next_f16());
                }
            }
            GgmlType::Q4_K | GgmlType::Q5_K => {
                let sz = if ty == GgmlType::Q4_K { 144 } else { 176 };
                for blk in row.chunks_exact_mut(sz) {
                    blk[0..2].copy_from_slice(&next_f16());
                    blk[2..4].copy_from_slice(&next_f16());
                }
            }
            GgmlType::Q6_K => {
                for blk in row.chunks_exact_mut(210) {
                    blk[208..210].copy_from_slice(&next_f16());
                }
            }
            GgmlType::IQ4_XS => {
                for blk in row.chunks_exact_mut(136) {
                    blk[0..2].copy_from_slice(&next_f16());
                }
            }
            GgmlType::IQ3_S => {
                for blk in row.chunks_exact_mut(110) {
                    blk[0..2].copy_from_slice(&next_f16());
                }
            }
            GgmlType::IQ3_XXS => {
                for blk in row.chunks_exact_mut(98) {
                    blk[0..2].copy_from_slice(&next_f16());
                }
            }
            GgmlType::IQ2_S => {
                for blk in row.chunks_exact_mut(82) {
                    blk[0..2].copy_from_slice(&next_f16());
                }
            }
            GgmlType::IQ2_XS => {
                for blk in row.chunks_exact_mut(74) {
                    blk[0..2].copy_from_slice(&next_f16());
                }
            }
            GgmlType::IQ2_XXS => {
                for blk in row.chunks_exact_mut(66) {
                    blk[0..2].copy_from_slice(&next_f16());
                }
            }
            GgmlType::IQ1_M => {
                for blk in row.chunks_exact_mut(56) {
                    let bits = u16::from_le_bytes(next_f16());
                    for s in 0..4 {
                        let o = 48 + s * 2;
                        let cur = u16::from_le_bytes([blk[o], blk[o + 1]]) & 0x0fff;
                        let hi = ((bits >> (s * 4)) & 0x0f) << 12;
                        blk[o..o + 2].copy_from_slice(&(cur | hi).to_le_bytes());
                    }
                }
            }
            _ => {}
        }
    }
}

#[cfg(feature = "gpu-self-test")]
pub fn verify_qwen4_sm75_kernels(device_id: i32) -> Result<KernelParityReport, String> {
    let ctx = CudaContext::new(device_id)?;
    let ptx = crate::ptx::load_or_compile_qwen4_ptx()?;
    let module = ctx.load_ptx(&ptx)?;
    let k = Kernels::load(&module)?;
    let cublas = ti_cuda::CublasHandle::new()?;
    let stream = ctx.new_stream()?;

    let d_iq3s = ctx.alloc_bytes(core::mem::size_of_val(&IQ3S_GRID))?;
    d_iq3s.upload_async(&IQ3S_GRID, &stream)?;
    let d_iq3xxs = ctx.alloc_bytes(core::mem::size_of_val(&IQ3XXS_GRID))?;
    d_iq3xxs.upload_async(&IQ3XXS_GRID, &stream)?;
    let d_iq2s = ctx.alloc_bytes(core::mem::size_of_val(&IQ2S_GRID))?;
    d_iq2s.upload_async(&IQ2S_GRID, &stream)?;
    let d_iq2xs = ctx.alloc_bytes(core::mem::size_of_val(&IQ2XS_GRID))?;
    d_iq2xs.upload_async(&IQ2XS_GRID, &stream)?;
    let d_iq2xxs = ctx.alloc_bytes(core::mem::size_of_val(&IQ2XXS_GRID))?;
    d_iq2xxs.upload_async(&IQ2XXS_GRID, &stream)?;
    let d_iq1s = ctx.alloc_bytes(core::mem::size_of_val(&IQ1S_GRID))?;
    d_iq1s.upload_async(&IQ1S_GRID, &stream)?;

    let n_rows = 32usize;
    let k_cols = 256usize;
    let mut x_host = vec![0.0f32; k_cols];
    for (i, v) in x_host.iter_mut().enumerate() {
        *v = (((i * 37 + 11) % 97) as f32 - 48.0) * 0.025;
    }
    let d_x = ctx.alloc_bytes(k_cols * 4)?;
    d_x.upload_async(&x_host, &stream)?;
    let d_xq8 = ctx.alloc_bytes((k_cols / QK8_1) * Q8_1_BLOCK_BYTES)?;
    {
        let mut xp = d_x.as_device_ptr();
        let mut qp = d_xq8.as_device_ptr();
        let mut r = 1i32;
        let mut ki = k_cols as i32;
        let mut p = [
            &mut xp as *mut u64 as *mut c_void,
            &mut qp as *mut u64 as *mut c_void,
            &mut r as *mut i32 as *mut c_void,
            &mut ki as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_quantize_q8_1 ABI.
        unsafe { k.quantize_q8_1.launch((2, 1, 1), (128, 1, 1), 0, &stream, &mut p)? };
    }
    let d_y = ctx.alloc_bytes(n_rows * 4)?;

    let mut report = KernelParityReport::default();
    let test_tys = [
        GgmlType::Q8_0,
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::IQ4_NL,
        GgmlType::Q2_0,
        GgmlType::IQ4_XS,
        GgmlType::IQ3_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ2_S,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_XXS,
        GgmlType::IQ1_M,
    ];
    for (ti, &ty) in test_tys.iter().enumerate() {
        let rb = ty.nbytes(k_cols).map_err(|e| e.to_string())?;
        let mut raw = vec![0u8; n_rows * rb];
        fill_pseudo_random_bytes(0x1000 + ti as u64, &mut raw);
        sanitize_fp16_scales(ty, &mut raw, k_cols);

        let mut ref_y = vec![0.0f32; n_rows];
        let mut row_f32 = vec![0.0f32; k_cols];
        for r in 0..n_rows {
            dequantize_row_f32_any(ty, &raw[r * rb..(r + 1) * rb], &mut row_f32);
            let mut acc = 0.0f64;
            for c in 0..k_cols {
                acc += (row_f32[c] as f64) * (x_host[c] as f64);
            }
            ref_y[r] = acc as f32;
        }

        let d_w = ctx.alloc_bytes(raw.len())?;
        d_w.upload_async(&raw, &stream)?;
        let mut wp = d_w.as_device_ptr();
        let mut xp = d_xq8.as_device_ptr();
        let mut yp = d_y.as_device_ptr();
        let mut mi = 1i32;
        let mut ni = n_rows as i32;
        let mut ki = k_cols as i32;

        match ty {
            GgmlType::Q8_0
            | GgmlType::Q4_K
            | GgmlType::Q5_K
            | GgmlType::Q6_K
            | GgmlType::IQ4_NL
            | GgmlType::Q2_0
            | GgmlType::IQ4_XS => {
                let func = match ty {
                    GgmlType::Q8_0 => &k.gemv_q8_0,
                    GgmlType::Q4_K => &k.gemv_q4_k,
                    GgmlType::Q5_K => &k.gemv_q5_k,
                    GgmlType::Q6_K => &k.gemv_q6_k,
                    GgmlType::IQ4_NL => &k.gemv_iq4_nl,
                    GgmlType::Q2_0 => &k.gemv_q2_0,
                    GgmlType::IQ4_XS => &k.gemv_iq4_xs,
                    _ => unreachable!(),
                };
                let mut p = [
                    &mut wp as *mut u64 as *mut c_void,
                    &mut xp as *mut u64 as *mut c_void,
                    &mut yp as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_gemv_*_q8_1 ABI (8 warps = 8 rows/CTA).
                unsafe {
                    func.launch(
                        (((n_rows + 7) / 8) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &stream,
                        &mut p,
                    )?;
                }
            }
            _ => {
                let (func, gp_val, bx, rpc) = match ty {
                    GgmlType::IQ3_S => (&k.gemv_iq3_s, d_iq3s.as_device_ptr(), 256u32, 8usize),
                    GgmlType::IQ3_XXS => (&k.gemv_iq3_xxs, d_iq3xxs.as_device_ptr(), 256u32, 8usize),
                    GgmlType::IQ2_S => (&k.gemv_iq2_s, d_iq2s.as_device_ptr(), 256u32, 8usize),
                    GgmlType::IQ2_XS => (&k.gemv_iq2_xs, d_iq2xs.as_device_ptr(), 256u32, 8usize),
                    GgmlType::IQ2_XXS => (&k.gemv_iq2_xxs, d_iq2xxs.as_device_ptr(), 256u32, 8usize),
                    GgmlType::IQ1_M => (&k.gemv_iq1_m, d_iq1s.as_device_ptr(), 512u32, 16usize),
                    _ => unreachable!(),
                };
                let mut gp = gp_val;
                let mut p = [
                    &mut wp as *mut u64 as *mut c_void,
                    &mut xp as *mut u64 as *mut c_void,
                    &mut yp as *mut u64 as *mut c_void,
                    &mut gp as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_gemv_iq*_q8_1(W, X, Y, grid, M, N, K) ABI.
                unsafe {
                    func.launch(
                        (((n_rows + rpc - 1) / rpc) as u32, 1, 1),
                        (bx, 1, 1),
                        0,
                        &stream,
                        &mut p,
                    )?;
                }
            }
        }

        let mut gpu_y = vec![0.0f32; n_rows];
        d_y.download_async(&mut gpu_y, &stream)?;
        stream.synchronize()?;

        let mut err_num = 0.0f64;
        let mut err_den = 1e-6f64;
        for r in 0..n_rows {
            let diff = (gpu_y[r] - ref_y[r]) as f64;
            err_num += diff * diff;
            err_den += (ref_y[r] as f64) * (ref_y[r] as f64);
        }
        let rel = (err_num / err_den).sqrt() as f32;
        if rel > report.max_gemv_rel_err {
            report.max_gemv_rel_err = rel;
        }
        if rel > 0.03 {
            return Err(format!("GEMV parity failed for {ty:?}: rel_err={rel:.5}"));
        }

        let d_dq = ctx.alloc_bytes(n_rows * k_cols * 2)?;
        let mut dqp = d_dq.as_device_ptr();
        match ty {
            GgmlType::Q8_0 | GgmlType::IQ4_NL => {
                let func = if ty == GgmlType::Q8_0 {
                    &k.dequant_q8_0_f16
                } else {
                    &k.dequant_iq4_nl_f16
                };
                let blks = n_rows * (k_cols / 32);
                let mut p = [
                    &mut wp as *mut u64 as *mut c_void,
                    &mut dqp as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_dequant_{q8_0,iq4_nl}_f16 ABI.
                unsafe {
                    func.launch((((blks + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, &stream, &mut p)?;
                }
            }
            GgmlType::Q2_0 => {
                let blks = n_rows * (k_cols / 64);
                let mut p = [
                    &mut wp as *mut u64 as *mut c_void,
                    &mut dqp as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_dequant_q2_0_f16 ABI.
                unsafe {
                    k.dequant_q2_0_f16.launch(
                        (((blks + 7) / 8) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &stream,
                        &mut p,
                    )?;
                }
            }
            GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::IQ4_XS => {
                let func = match ty {
                    GgmlType::Q4_K => &k.dequant_q4_k_f16,
                    GgmlType::Q5_K => &k.dequant_q5_k_f16,
                    GgmlType::Q6_K => &k.dequant_q6_k_f16,
                    GgmlType::IQ4_XS => &k.dequant_iq4_xs_f16,
                    _ => unreachable!(),
                };
                let blks = n_rows * (k_cols / 256);
                let mut p = [
                    &mut wp as *mut u64 as *mut c_void,
                    &mut dqp as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_dequant_*_f16 ABI.
                unsafe {
                    func.launch((((blks + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, &stream, &mut p)?;
                }
            }
            _ => {
                let (func, gp_val, bx, warps) = match ty {
                    GgmlType::IQ3_S => (&k.dequant_iq3_s_f16, d_iq3s.as_device_ptr(), 256u32, 8usize),
                    GgmlType::IQ3_XXS => (&k.dequant_iq3_xxs_f16, d_iq3xxs.as_device_ptr(), 256u32, 8usize),
                    GgmlType::IQ2_S => (&k.dequant_iq2_s_f16, d_iq2s.as_device_ptr(), 256u32, 8usize),
                    GgmlType::IQ2_XS => (&k.dequant_iq2_xs_f16, d_iq2xs.as_device_ptr(), 256u32, 8usize),
                    GgmlType::IQ2_XXS => (&k.dequant_iq2_xxs_f16, d_iq2xxs.as_device_ptr(), 256u32, 8usize),
                    GgmlType::IQ1_M => (&k.dequant_iq1_m_f16, d_iq1s.as_device_ptr(), 512u32, 16usize),
                    _ => unreachable!(),
                };
                let mut gp = gp_val;
                let blks = n_rows * (k_cols / 256);
                let mut p = [
                    &mut wp as *mut u64 as *mut c_void,
                    &mut dqp as *mut u64 as *mut c_void,
                    &mut gp as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_dequant_iq*_f16 ABI.
                unsafe {
                    func.launch(
                        (((blks + warps - 1) / warps) as u32, 1, 1),
                        (bx, 1, 1),
                        0,
                        &stream,
                        &mut p,
                    )?;
                }
            }
        }
        let mut dq_f16 = vec![0u16; n_rows * k_cols];
        d_dq.download_async(&mut dq_f16, &stream)?;
        stream.synchronize()?;
        let mut max_dq_rel = 0.0f32;
        for r in 0..n_rows {
            dequantize_row_f32_any(ty, &raw[r * rb..(r + 1) * rb], &mut row_f32);
            for c in 0..k_cols {
                let g = f16_to_f32(dq_f16[r * k_cols + c]);
                let ref_v = f16_to_f32(f32_to_f16(row_f32[c]));
                let denom = ref_v.abs().max(1.0f32);
                let rel_e = (g - ref_v).abs() / denom;
                if rel_e > max_dq_rel {
                    max_dq_rel = rel_e;
                }
            }
        }
        if max_dq_rel > 5e-3 {
            return Err(format!("dequant_f16 parity failed for {ty:?}: max_rel_err={max_dq_rel:.5}"));
        }

        if let Some(code) = ty_to_embed_code(ty) {
            let tok_ids = [0i32, 7, 19, 31];
            let d_ids = ctx.alloc_bytes(tok_ids.len() * 4)?;
            d_ids.upload_async(&tok_ids, &stream)?;
            let d_emb = ctx.alloc_bytes(tok_ids.len() * k_cols * 4)?;
            let mut ep_w = wp;
            let mut ep_i = d_ids.as_device_ptr();
            let mut ep_o = d_emb.as_device_ptr();
            let mut em = tok_ids.len() as i32;
            let mut ed = k_cols as i32;
            let mut ec = code;
            let mut p = [
                &mut ep_w as *mut u64 as *mut c_void,
                &mut ep_i as *mut u64 as *mut c_void,
                &mut ep_o as *mut u64 as *mut c_void,
                &mut em as *mut i32 as *mut c_void,
                &mut ed as *mut i32 as *mut c_void,
                &mut ec as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_embed_gather_rows_f32 ABI.
            unsafe {
                k.embed_gather_rows_f32.launch(
                    (((k_cols + 255) / 256) as u32, tok_ids.len() as u32, 1),
                    (256, 1, 1),
                    0,
                    &stream,
                    &mut p,
                )?;
            }
            let mut emb_gpu = vec![0.0f32; tok_ids.len() * k_cols];
            d_emb.download_async(&mut emb_gpu, &stream)?;
            stream.synchronize()?;
            let mut max_emb_err = 0.0f32;
            for (ti_row, &tok) in tok_ids.iter().enumerate() {
                let r = tok as usize;
                dequantize_row_f32_any(ty, &raw[r * rb..(r + 1) * rb], &mut row_f32);
                for c in 0..k_cols {
                    let diff = (emb_gpu[ti_row * k_cols + c] - row_f32[c]).abs();
                    if diff > max_emb_err {
                        max_emb_err = diff;
                    }
                }
            }
            if max_emb_err > 1e-3 {
                return Err(format!("embed_gather parity failed for {ty:?}: max_abs_err={max_emb_err:.5}"));
            }
        }
        report.checked_quants += 1;
    }

    report.max_soa16_rel_err = soa_gdn::verify_soa16_kernels(
        &ctx,
        &k,
        &stream,
        d_iq3s.as_device_ptr(),
        d_iq3xxs.as_device_ptr(),
        d_iq2s.as_device_ptr(),
        d_iq2xs.as_device_ptr(),
        d_iq2xxs.as_device_ptr(),
        d_iq1s.as_device_ptr(),
    )?;
    report.max_gdn_wy_err = soa_gdn::verify_gdn_wy_parity(&ctx, &k, &cublas, &stream)?;
    arch::verify_arch_kernels(&ctx, &k, &cublas, &stream)?;
    Ok(report)
}

