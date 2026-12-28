use std::ffi::c_void;

use ti_cuda::CudaStream;
use ti_format::gguf::GgmlType;

use crate::mtp::{MtpHeadNormDev, Qwen4MtpHeadDev};
use crate::vcache::{ExpertSlotPtrs, LayerExpertLayout};

use super::telemetry::Qwen4PhaseTelemetry;
use super::{
    hc_di_exceeds_wf16, hc_di_needs_q8, ty_uses_f32_act, BatchStepDesc, DevWeight, HcDownInjectDev,
    Kernels, LayerResDev, OutputNormDev, Qwen4Runtime, ARGMAX_PARTS, DECODE_BATCH_MAX,
    Q8_1_BLOCK_BYTES, W_F16_SCRATCH_ELEMS,
};

impl Qwen4Runtime {
    pub(crate) fn launch_fwht256(
        &self,
        buf_f32: u64,
        n_vecs: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_vecs == 0 {
            return Ok(());
        }
        let mut x = buf_f32;
        let mut nv = n_vecs as i32;
        let mut p = [
            &mut x as *mut u64 as *mut c_void,
            &mut nv as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_fwht256_inplace(float*, int) ABI.
        unsafe {
            self.k
                .fwht256_inplace
                .launch((n_vecs as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)
        }
    }

    pub fn phase_telemetry(&self) -> Qwen4PhaseTelemetry {
        Qwen4PhaseTelemetry::from_runtime(self)
    }

    pub fn dflash2_taps_dptr(&self) -> u64 {
        self.scratch.dflash2_taps.as_device_ptr()
    }

    pub fn download_dflash2_taps(&self, m: usize, dst: &mut [f32]) -> Result<(), String> {
        let need = m * self.dflash2_tap_layers.len() * self.cfg.n_embd;
        if m == 0 || m > DECODE_BATCH_MAX || dst.len() < need {
            return Err(format!(
                "download_dflash2_taps invalid m={m} dst_len={} need={need}",
                dst.len()
            ));
        }
        self.ctx.set_current()?;
        self.scratch
            .dflash2_taps
            .download_at_async(0, &mut dst[..need], &self.stream_compute)?;
        self.stream_compute.synchronize()
    }

    pub(crate) fn launch_hc_mean_tap_if_needed(
        &self,
        il: usize,
        res_hc: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if !self.capture_dflash2_taps {
            return Ok(());
        }
        let Some(tap_slot) = self.dflash2_tap_layers.iter().position(|&l| l == il) else {
            return Ok(());
        };
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let total = m * d;
        let grid_x = ((total + 255) / 256) as u32;
        let mut rh = res_hc;
        let mut dst = self.scratch.dflash2_taps.as_device_ptr();
        let mut mi = m as i32;
        let mut di = d as i32;
        let mut hci = hc as i32;
        let mut ts = tap_slot as i32;
        let mut nt = self.dflash2_tap_layers.len() as i32;
        let mut params = [
            &mut rh as *mut u64 as *mut c_void,
            &mut dst as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
            &mut hci as *mut i32 as *mut c_void,
            &mut ts as *mut i32 as *mut c_void,
            &mut nt as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_hc_mean_tap_f32 ABI.
        unsafe {
            self.k
                .hc_mean_tap_f32
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub(crate) fn launch_argmax_top1_prob_to_mapped(
        &self,
        logits: u64,
        out_mapped: u64,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let mut lg = logits;
        let mut pm = self.scratch.argmax_part_max.as_device_ptr();
        let mut ps = self.scratch.argmax_part_sum.as_device_ptr();
        let mut pi = self.scratch.argmax_part_idx.as_device_ptr();
        let mut vi = self.vocab_size as i32;
        let mut p1 = [
            &mut lg as *mut u64 as *mut c_void,
            &mut pm as *mut u64 as *mut c_void,
            &mut ps as *mut u64 as *mut c_void,
            &mut pi as *mut u64 as *mut c_void,
            &mut vi as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_argmax_top1_prob_s1 ABI.
        unsafe {
            self.k.argmax_top1_prob_s1.launch(
                (ARGMAX_PARTS as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut p1,
            )?;
        }
        let mut out_p = out_mapped;
        let mut np = ARGMAX_PARTS as i32;
        let mut p2 = [
            &mut pm as *mut u64 as *mut c_void,
            &mut ps as *mut u64 as *mut c_void,
            &mut pi as *mut u64 as *mut c_void,
            &mut out_p as *mut u64 as *mut c_void,
            &mut np as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_argmax_top1_prob_s2 ABI.
        unsafe {
            self.k
                .argmax_top1_prob_s2
                .launch((1, 1, 1), (128, 1, 1), 0, stream, &mut p2)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_launch_hc_down_silu_m1(
        &self,
        w_down_ptr: u64,
        w_down_ty: GgmlType,
        w_down_soa: bool,
        w_down_rows: usize,
        w_inj_opt: Option<(u64, GgmlType, bool)>,
        xn_f32: u64,
        xn_q8: u64,
        lo_out: u64,
        inject_out: u64,
        stream: &CudaStream,
    ) -> Result<bool, String> {
        let hc = self.cfg.hc_mult;
        let hc_lr = self.cfg.hc_low_rank;
        let hc_dim = self.cfg.hc_dim();
        let total_rows = if inject_out != 0 { hc_lr + hc } else { hc_lr };
        let (w_inj_ptr, inj_matches_bf16, inj_matches_q8) = match w_inj_opt {
            Some((p, ty, soa)) => (
                p,
                ty == GgmlType::BF16,
                ty == GgmlType::Q8_0 && soa,
            ),
            None => (0u64, true, true),
        };
        if w_down_ty == GgmlType::BF16 && inj_matches_bf16 {
            let mut wd = w_down_ptr;
            let mut wi = w_inj_ptr;
            let mut xf = xn_f32;
            let mut lo = lo_out;
            let mut io = inject_out;
            let mut lri = hc_lr as i32;
            let mut hci = hc as i32;
            let mut ki = hc_dim as i32;
            let mut p = [
                &mut wd as *mut u64 as *mut c_void,
                &mut wi as *mut u64 as *mut c_void,
                &mut xf as *mut u64 as *mut c_void,
                &mut lo as *mut u64 as *mut c_void,
                &mut io as *mut u64 as *mut c_void,
                &mut lri as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_hc_down_inject_silu_bf16_m1 ABI.
            unsafe {
                self.k.hc_down_inject_silu_bf16_m1.launch(
                    (total_rows as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
            return Ok(true);
        }
        if w_down_ty == GgmlType::Q8_0 && w_down_soa && inj_matches_q8 && (hc_dim & 31) == 0 {
            let mut wd = w_down_ptr;
            let mut wi = w_inj_ptr;
            let mut xq = xn_q8;
            let mut lo = lo_out;
            let mut io = inject_out;
            let mut nd = w_down_rows as i32;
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
            // SAFETY: Argument types match k_hc_down_inject_silu_q8_0_soa_m1 ABI.
            unsafe {
                self.k.hc_down_inject_silu_q8_0_soa_m1.launch(
                    (total_rows as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
            return Ok(true);
        }
        Ok(false)
    }

    pub(crate) fn launch_quantize_q8_1(
        &self,
        x_f32: u64,
        q8_out: u64,
        rows: usize,
        k_cols: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        assert!(k_cols % 32 == 0);
        let total_blks = rows * (k_cols / 32);
        let grid_x = ((total_blks + 3) / 4) as u32;
        let mut x = x_f32;
        let mut q = q8_out;
        let mut r = rows as i32;
        let mut k = k_cols as i32;
        let mut params = [
            &mut x as *mut u64 as *mut c_void,
            &mut q as *mut u64 as *mut c_void,
            &mut r as *mut i32 as *mut c_void,
            &mut k as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types and pointers match k_quantize_q8_1 ABI.
        unsafe {
            self.k
                .quantize_q8_1
                .launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub(crate) fn launch_f32_to_f16(
        &self,
        src_f32: u64,
        dst_f16: u64,
        n_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_elems == 0 {
            return Ok(());
        }
        let n4 = (n_elems + 3) / 4;
        let grid_x = ((n4 + 255) / 256) as u32;
        let mut s = src_f32;
        let mut d = dst_f16;
        let mut n = n_elems as i32;
        let mut params = [
            &mut s as *mut u64 as *mut c_void,
            &mut d as *mut u64 as *mut c_void,
            &mut n as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types and pointers match k_f32_to_f16 ABI.
        unsafe {
            self.k
                .f32_to_f16
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub(crate) fn launch_swiglu_interleaved_f32_to_f16(
        &self,
        gu_f32: u64,
        dst_f16: u64,
        m: usize,
        ff: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || ff == 0 {
            return Ok(());
        }
        assert!(ff % 4 == 0);
        let n4 = m * (ff / 4);
        let grid_x = ((n4 + 255) / 256) as u32;
        let mut gu = gu_f32;
        let mut d = dst_f16;
        let mut mi = m as i32;
        let mut ffi = ff as i32;
        let mut params = [
            &mut gu as *mut u64 as *mut c_void,
            &mut d as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut ffi as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_swiglu_interleaved_f32_to_f16 ABI.
        unsafe {
            self.k
                .swiglu_interleaved_f32_to_f16
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub(crate) fn launch_swiglu_f32_to_f16(
        &self,
        gate: u64,
        up: u64,
        dst_f16: u64,
        n_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_elems == 0 {
            return Ok(());
        }
        let n4 = (n_elems + 3) / 4;
        let grid_x = ((n4 + 255) / 256) as u32;
        let mut g = gate;
        let mut u = up;
        let mut d = dst_f16;
        let mut n = n_elems as i32;
        let mut params = [
            &mut g as *mut u64 as *mut c_void,
            &mut u as *mut u64 as *mut c_void,
            &mut d as *mut u64 as *mut c_void,
            &mut n as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types and pointers match k_swiglu_f32_to_f16 ABI.
        unsafe {
            self.k
                .swiglu_f32_to_f16
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub(crate) fn launch_add_inplace(
        &self,
        dst: u64,
        src: u64,
        n_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let grid_x = ((n_elems + 255) / 256) as u32;
        let mut d = dst;
        let mut s = src;
        let mut n = n_elems as i32;
        let mut params = [
            &mut d as *mut u64 as *mut c_void,
            &mut s as *mut u64 as *mut c_void,
            &mut n as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types and pointers match k_add_inplace ABI.
        unsafe {
            self.k
                .add_inplace
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub(crate) fn launch_add_inplace_from_mapped(
        &self,
        dst: u64,
        src_mapped: u64,
        n_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_elems == 0 {
            return Ok(());
        }
        let n4 = n_elems >> 2;
        let grid_x = ((n4 + 255) / 256).max(1) as u32;
        let mut d = dst;
        let mut s = src_mapped;
        let mut n = n_elems as i32;
        let mut params = [
            &mut d as *mut u64 as *mut c_void,
            &mut s as *mut u64 as *mut c_void,
            &mut n as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types and 16-byte aligned pointers match k_add_inplace_from_mapped ABI.
        unsafe {
            self.k.add_inplace_from_mapped.launch(
                (grid_x, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    pub(crate) fn launch_copy_batch_desc_to_dev(&self, stream: &CudaStream) -> Result<(), String> {
        let n_words = core::mem::size_of::<BatchStepDesc>() / 4;
        let grid_x = ((n_words + 127) / 128) as u32;
        let mut dst = self.doorbell.d_batch_desc.as_device_ptr();
        let mut src = self.doorbell.m_batch_desc.as_device_ptr();
        let mut n = n_words as i32;
        let mut params = [
            &mut dst as *mut u64 as *mut c_void,
            &mut src as *mut u64 as *mut c_void,
            &mut n as *mut i32 as *mut c_void,
        ];
        // SAFETY: d_batch_desc and m_batch_desc both hold BatchStepDesc (4-byte aligned, multiple of 4 bytes).
        unsafe {
            self.k.copy_i32_from_mapped.launch(
                (grid_x, 1, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    pub(crate) fn launch_split_rows_f32(
        &self,
        src: u64,
        dst_a: u64,
        dst_b: u64,
        m: usize,
        cols_a: usize,
        cols_b: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let total = m * (cols_a + cols_b);
        let grid_x = ((total + 255) / 256) as u32;
        let mut s = src;
        let mut da = dst_a;
        let mut db = dst_b;
        let mut mi = m as i32;
        let mut ca = cols_a as i32;
        let mut cb = cols_b as i32;
        let mut params = [
            &mut s as *mut u64 as *mut c_void,
            &mut da as *mut u64 as *mut c_void,
            &mut db as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut ca as *mut i32 as *mut c_void,
            &mut cb as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types and pointers match k_split_rows_f32 ABI.
        unsafe {
            self.k
                .split_rows_f32
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_gemv_raw(
        &self,
        w_ptr: u64,
        ty: GgmlType,
        is_q8_soa: bool,
        x_f32: u64,
        x_q8: u64,
        y_f32: u64,
        m: usize,
        n_rows: usize,
        k_cols: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        assert!(m > 0 && n_rows > 0 && k_cols > 0);
        let mut off = 0usize;
        while off < m {
            let chunk = (m - off).min(DECODE_BATCH_MAX);
            let x_cur = if ty_uses_f32_act(ty) {
                x_f32 + (off * k_cols * 4) as u64
            } else {
                x_q8 + (off * (k_cols / 32) * Q8_1_BLOCK_BYTES) as u64
            };
            let y_cur = y_f32 + (off * n_rows * 4) as u64;
            let mut w = w_ptr;
            let mut x = x_cur;
            let mut y = y_cur;
            let mut mi = chunk as i32;
            let mut ni = n_rows as i32;
            let mut ki = k_cols as i32;

            match ty {
                GgmlType::BF16 => {
                    if chunk == 1 {
                        let aligned16 = (k_cols & 7) == 0 && ((w_ptr | x_cur) & 15) == 0;
                        let mut params = [
                            &mut w as *mut u64 as *mut c_void,
                            &mut x as *mut u64 as *mut c_void,
                            &mut y as *mut u64 as *mut c_void,
                            &mut ni as *mut i32 as *mut c_void,
                            &mut ki as *mut i32 as *mut c_void,
                        ];
                        if aligned16 && n_rows <= 512 && k_cols >= 1024 {
                            // SAFETY: Argument types and 16B alignment match k_gemv_bf16_f32_m1_row1 ABI.
                            unsafe {
                                self.k.gemv_bf16_m1_row1.launch(
                                    (n_rows as u32, 1, 1),
                                    (128, 1, 1),
                                    0,
                                    stream,
                                    &mut params,
                                )?;
                            }
                        } else if aligned16 && k_cols <= 512 {
                            let grid_x = ((n_rows + 15) / 16) as u32;
                            // SAFETY: Argument types and 16B alignment match k_gemv_bf16_f32_m1_sub8 ABI.
                            unsafe {
                                self.k.gemv_bf16_m1_sub8.launch(
                                    (grid_x, 1, 1),
                                    (128, 1, 1),
                                    0,
                                    stream,
                                    &mut params,
                                )?;
                            }
                        } else {
                            let grid_x = ((n_rows + 3) / 4) as u32;
                            // SAFETY: Argument types match k_gemv_bf16_f32_m1_w4 ABI.
                            unsafe {
                                self.k.gemv_bf16_m1_w4.launch(
                                    (grid_x, 1, 1),
                                    (128, 1, 1),
                                    0,
                                    stream,
                                    &mut params,
                                )?;
                            }
                        }
                    } else {
                        let grid_x = ((n_rows + 3) / 4) as u32;
                        let mut params = [
                            &mut w as *mut u64 as *mut c_void,
                            &mut x as *mut u64 as *mut c_void,
                            &mut y as *mut u64 as *mut c_void,
                            &mut mi as *mut i32 as *mut c_void,
                            &mut ni as *mut i32 as *mut c_void,
                            &mut ki as *mut i32 as *mut c_void,
                        ];
                        // SAFETY: Argument types and grid match k_gemv_bf16_f32 ABI (4 warps = 4 rows/CTA).
                        unsafe {
                            self.k
                                .gemv_bf16
                                .launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)?;
                        }
                    }
                }
                GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::IQ4_XS
                    if chunk == 1
                        && ((ty == GgmlType::Q6_K && (w_ptr & 1) == 0)
                            || (ty != GgmlType::Q6_K && (w_ptr & 7) == 0)) =>
                {
                    let func = match ty {
                        GgmlType::Q4_K => &self.k.gemv_q4_k_m1,
                        GgmlType::Q5_K => &self.k.gemv_q5_k_m1,
                        GgmlType::Q6_K => &self.k.gemv_q6_k_m1,
                        GgmlType::IQ4_XS => &self.k.gemv_iq4_xs_m1,
                        _ => unreachable!(),
                    };
                    let grid_x = ((n_rows + 15) / 16) as u32;
                    let mut params = [
                        &mut w as *mut u64 as *mut c_void,
                        &mut x as *mut u64 as *mut c_void,
                        &mut y as *mut u64 as *mut c_void,
                        &mut ni as *mut i32 as *mut c_void,
                        &mut ki as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types and alignment match k_gemv_*_q8_1_m1 ABI (16 rows/CTA).
                    unsafe { func.launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)? };
                }
                GgmlType::Q2_0 if chunk == 1 && (w_ptr & 1) == 0 && (k_cols & 63) == 0 => {
                    let grid_x = ((n_rows + 15) / 16) as u32;
                    let mut params = [
                        &mut w as *mut u64 as *mut c_void,
                        &mut x as *mut u64 as *mut c_void,
                        &mut y as *mut u64 as *mut c_void,
                        &mut ni as *mut i32 as *mut c_void,
                        &mut ki as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_gemv_q2_0_q8_1_m1 ABI (16 rows/CTA).
                    unsafe {
                        self.k
                            .gemv_q2_0_m1
                            .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)?;
                    }
                }
                GgmlType::F32
                | GgmlType::F16
                | GgmlType::Q8_0
                | GgmlType::Q4_K
                | GgmlType::Q5_K
                | GgmlType::Q6_K
                | GgmlType::IQ4_NL
                | GgmlType::Q2_0
                | GgmlType::IQ4_XS
                | GgmlType::MXFP4
                | GgmlType::Q3_K
                | GgmlType::Q2_K => {
                    let func = match ty {
                        GgmlType::F32 => &self.k.gemv_f32,
                        GgmlType::F16 => &self.k.gemv_f16,
                        GgmlType::Q8_0 if is_q8_soa => &self.k.gemv_q8_0_soa,
                        GgmlType::Q8_0 => &self.k.gemv_q8_0,
                        GgmlType::Q4_K => &self.k.gemv_q4_k,
                        GgmlType::Q5_K => &self.k.gemv_q5_k,
                        GgmlType::Q6_K => &self.k.gemv_q6_k,
                        GgmlType::IQ4_NL => &self.k.gemv_iq4_nl,
                        GgmlType::Q2_0 => &self.k.gemv_q2_0,
                        GgmlType::IQ4_XS => &self.k.gemv_iq4_xs,
                        GgmlType::MXFP4 => &self.k.gemv_mxfp4,
                        GgmlType::Q3_K => &self.k.gemv_q3_k,
                        GgmlType::Q2_K => &self.k.gemv_q2_k,
                        _ => unreachable!(),
                    };
                    let grid_x = ((n_rows + 7) / 8) as u32;
                    let mut params = [
                        &mut w as *mut u64 as *mut c_void,
                        &mut x as *mut u64 as *mut c_void,
                        &mut y as *mut u64 as *mut c_void,
                        &mut mi as *mut i32 as *mut c_void,
                        &mut ni as *mut i32 as *mut c_void,
                        &mut ki as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types and grid match k_gemv_* ABI (8 warps = 8 rows/CTA).
                    unsafe { func.launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)? };
                }
                GgmlType::IQ3_S
                | GgmlType::IQ3_XXS
                | GgmlType::IQ2_S
                | GgmlType::IQ2_XS
                | GgmlType::IQ2_XXS
                | GgmlType::IQ1_M => {
                    let (func, grid_ptr, block_x, rows_per_cta) = match ty {
                        GgmlType::IQ3_S => {
                            (&self.k.gemv_iq3_s, self.grids.iq3s_grid.as_device_ptr(), 256u32, 8usize)
                        }
                        GgmlType::IQ3_XXS => (
                            &self.k.gemv_iq3_xxs,
                            self.grids.iq3xxs_grid.as_device_ptr(),
                            256u32,
                            8usize,
                        ),
                        GgmlType::IQ2_S => {
                            (&self.k.gemv_iq2_s, self.grids.iq2s_grid.as_device_ptr(), 256u32, 8usize)
                        }
                        GgmlType::IQ2_XS => (
                            &self.k.gemv_iq2_xs,
                            self.grids.iq2xs_grid.as_device_ptr(),
                            256u32,
                            8usize,
                        ),
                        GgmlType::IQ2_XXS => (
                            &self.k.gemv_iq2_xxs,
                            self.grids.iq2xxs_grid.as_device_ptr(),
                            256u32,
                            8usize,
                        ),
                        GgmlType::IQ1_M => (
                            &self.k.gemv_iq1_m,
                            self.grids.iq1s_grid.as_device_ptr(),
                            512u32,
                            16usize,
                        ),
                        _ => unreachable!(),
                    };
                    let mut gp = grid_ptr;
                    let grid_x = ((n_rows + rows_per_cta - 1) / rows_per_cta) as u32;
                    let mut params = [
                        &mut w as *mut u64 as *mut c_void,
                        &mut x as *mut u64 as *mut c_void,
                        &mut y as *mut u64 as *mut c_void,
                        &mut gp as *mut u64 as *mut c_void,
                        &mut mi as *mut i32 as *mut c_void,
                        &mut ni as *mut i32 as *mut c_void,
                        &mut ki as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types and grid match k_gemv_iq*_q8_1(W, X, Y, grid, M, N, K) ABI.
                    unsafe { func.launch((grid_x, 1, 1), (block_x, 1, 1), 0, stream, &mut params)? };
                }
                other => {
                    return Err(format!("unsupported GEMV weight quant {other:?}"));
                }
            }
            off += chunk;
        }
        Ok(())
    }

    pub(crate) fn launch_gemv(
        &self,
        w: &DevWeight,
        x_f32: u64,
        x_q8: u64,
        y_f32: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_gemv_raw(
            w.dptr(),
            w.ty,
            w.is_q8_soa,
            x_f32,
            x_q8,
            y_f32,
            m,
            w.n_rows,
            w.n_cols,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_dequant_f16(
        &self,
        w_ptr: u64,
        ty: GgmlType,
        is_q8_soa: bool,
        is_soa16: bool,
        dst_f16: u64,
        n_rows: usize,
        k_cols: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let mut w = w_ptr;
        let mut d = dst_f16;
        let mut ni = n_rows as i32;
        let mut ki = k_cols as i32;
        if is_soa16 {
            let nb = match ty {
                GgmlType::IQ4_NL => k_cols / 32,
                GgmlType::Q2_0 => k_cols / 64,
                _ => k_cols / 256,
            };
            let total_tile_blks = (n_rows / 16) * nb;
            let grid_x = ((total_tile_blks + 7) / 8) as u32;
            match ty {
                GgmlType::IQ4_XS | GgmlType::IQ4_NL | GgmlType::Q2_0 => {
                    let func = match ty {
                        GgmlType::IQ4_XS => &self.k.dequant_iq4_xs_soa16_f16,
                        GgmlType::IQ4_NL => &self.k.dequant_iq4_nl_soa16_f16,
                        GgmlType::Q2_0 => &self.k.dequant_q2_0_soa16_f16,
                        _ => unreachable!(),
                    };
                    let mut params = [
                        &mut w as *mut u64 as *mut c_void,
                        &mut d as *mut u64 as *mut c_void,
                        &mut ni as *mut i32 as *mut c_void,
                        &mut ki as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_dequant_*_soa16_f16(W, dst, N, K) ABI.
                    return unsafe { func.launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params) };
                }
                GgmlType::IQ3_S
                | GgmlType::IQ3_XXS
                | GgmlType::IQ2_S
                | GgmlType::IQ2_XS
                | GgmlType::IQ2_XXS
                | GgmlType::IQ1_M => {
                    let (func, grid_ptr) = match ty {
                        GgmlType::IQ3_S => (&self.k.dequant_iq3_s_soa16_f16, self.grids.iq3s_grid.as_device_ptr()),
                        GgmlType::IQ3_XXS => (&self.k.dequant_iq3_xxs_soa16_f16, self.grids.iq3xxs_grid.as_device_ptr()),
                        GgmlType::IQ2_S => (&self.k.dequant_iq2_s_soa16_f16, self.grids.iq2s_grid.as_device_ptr()),
                        GgmlType::IQ2_XS => (&self.k.dequant_iq2_xs_soa16_f16, self.grids.iq2xs_grid.as_device_ptr()),
                        GgmlType::IQ2_XXS => (&self.k.dequant_iq2_xxs_soa16_f16, self.grids.iq2xxs_grid.as_device_ptr()),
                        GgmlType::IQ1_M => (&self.k.dequant_iq1_m_soa16_f16, self.grids.iq1s_grid.as_device_ptr()),
                        _ => unreachable!(),
                    };
                    let mut gp = grid_ptr;
                    let mut params = [
                        &mut w as *mut u64 as *mut c_void,
                        &mut d as *mut u64 as *mut c_void,
                        &mut gp as *mut u64 as *mut c_void,
                        &mut ni as *mut i32 as *mut c_void,
                        &mut ki as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_dequant_iq*_soa16_f16(W, dst, grid, N, K) ABI.
                    return unsafe { func.launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params) };
                }
                _ => {}
            }
        }

        match ty {
            GgmlType::F32 => self.launch_f32_to_f16(w_ptr, dst_f16, n_rows * k_cols, stream),
            GgmlType::F16 => Ok(()),
            GgmlType::BF16 => {
                let mut total = (n_rows * k_cols) as i32;
                let grid_x = ((n_rows * k_cols + 255) / 256) as u32;
                let mut params = [
                    &mut w as *mut u64 as *mut c_void,
                    &mut d as *mut u64 as *mut c_void,
                    &mut total as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_dequant_bf16_f16 ABI.
                unsafe {
                    self.k
                        .dequant_bf16_f16
                        .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
                }
            }
            GgmlType::Q8_0 | GgmlType::IQ4_NL | GgmlType::MXFP4 => {
                let func = match ty {
                    GgmlType::Q8_0 if is_q8_soa => &self.k.dequant_q8_0_soa_f16,
                    GgmlType::Q8_0 => &self.k.dequant_q8_0_f16,
                    GgmlType::IQ4_NL => &self.k.dequant_iq4_nl_f16,
                    GgmlType::MXFP4 => &self.k.dequant_mxfp4_f16,
                    _ => unreachable!(),
                };
                let blks = n_rows * (k_cols / 32);
                let raw_gx = ((blks + 7) / 8) as u32;
                let grid_x = if ty == GgmlType::IQ4_NL {
                    raw_gx.min(272)
                } else {
                    raw_gx
                };
                let mut params = [
                    &mut w as *mut u64 as *mut c_void,
                    &mut d as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_dequant_{q8_0,iq4_nl,mxfp4}_f16 ABI.
                unsafe { func.launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params) }
            }
            GgmlType::Q2_0 => {
                let blks = n_rows * (k_cols / 64);
                let grid_x = (((blks + 7) / 8) as u32).min(272);
                let mut params = [
                    &mut w as *mut u64 as *mut c_void,
                    &mut d as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_dequant_q2_0_f16 ABI.
                unsafe {
                    self.k
                        .dequant_q2_0_f16
                        .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
                }
            }
            GgmlType::Q4_K
            | GgmlType::Q5_K
            | GgmlType::Q6_K
            | GgmlType::IQ4_XS
            | GgmlType::Q3_K
            | GgmlType::Q2_K => {
                let func = match ty {
                    GgmlType::Q4_K => &self.k.dequant_q4_k_f16,
                    GgmlType::Q5_K => &self.k.dequant_q5_k_f16,
                    GgmlType::Q6_K => &self.k.dequant_q6_k_f16,
                    GgmlType::IQ4_XS => &self.k.dequant_iq4_xs_f16,
                    GgmlType::Q3_K => &self.k.dequant_q3_k_f16,
                    GgmlType::Q2_K => &self.k.dequant_q2_k_f16,
                    _ => unreachable!(),
                };
                let blks = n_rows * (k_cols / 256);
                let raw_gx = ((blks + 7) / 8) as u32;
                let grid_x = if ty == GgmlType::IQ4_XS {
                    raw_gx.min(272)
                } else {
                    raw_gx
                };
                let mut params = [
                    &mut w as *mut u64 as *mut c_void,
                    &mut d as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_dequant_{q4_k,q5_k,q6_k,iq4_xs,q3_k,q2_k}_f16 ABI.
                unsafe { func.launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params) }
            }
            GgmlType::IQ3_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ2_S
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_XXS
            | GgmlType::IQ1_M => {
                let (func, grid_ptr, block_x, warps, max_gx) = match ty {
                    GgmlType::IQ3_S => (&self.k.dequant_iq3_s_f16, self.grids.iq3s_grid.as_device_ptr(), 256u32, 8usize, 272u32),
                    GgmlType::IQ3_XXS => (&self.k.dequant_iq3_xxs_f16, self.grids.iq3xxs_grid.as_device_ptr(), 256u32, 8usize, 272u32),
                    GgmlType::IQ2_S => (&self.k.dequant_iq2_s_f16, self.grids.iq2s_grid.as_device_ptr(), 256u32, 8usize, 272u32),
                    GgmlType::IQ2_XS => (&self.k.dequant_iq2_xs_f16, self.grids.iq2xs_grid.as_device_ptr(), 256u32, 8usize, 272u32),
                    GgmlType::IQ2_XXS => (&self.k.dequant_iq2_xxs_f16, self.grids.iq2xxs_grid.as_device_ptr(), 256u32, 8usize, 272u32),
                    GgmlType::IQ1_M => (&self.k.dequant_iq1_m_f16, self.grids.iq1s_grid.as_device_ptr(), 512u32, 16usize, 136u32),
                    _ => unreachable!(),
                };
                let mut gp = grid_ptr;
                let blks = n_rows * (k_cols / 256);
                let grid_x = (((blks + warps - 1) / warps) as u32).min(max_gx);
                let mut params = [
                    &mut w as *mut u64 as *mut c_void,
                    &mut d as *mut u64 as *mut c_void,
                    &mut gp as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_dequant_iq*_f16(W, dst, grid, N, K) ABI.
                unsafe { func.launch((grid_x, 1, 1), (block_x, 1, 1), 0, stream, &mut params) }
            }
            other => Err(format!("unsupported dequant_f16 quant {other:?}")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_dequant_r4_f16(
        &self,
        w_r4_ptr: u64,
        ty: GgmlType,
        dst_f16: u64,
        n_rows: usize,
        k_cols: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        assert!(n_rows % 4 == 0);
        let mut w = w_r4_ptr;
        let mut d = dst_f16;
        let mut ni = n_rows as i32;
        let mut ki = k_cols as i32;
        match ty {
            GgmlType::IQ4_XS | GgmlType::IQ4_NL | GgmlType::Q2_0 => {
                let (func, nb) = match ty {
                    GgmlType::IQ4_XS => (&self.k.dequant_r4_f16_iq4_xs, k_cols / 256),
                    GgmlType::IQ4_NL => (&self.k.dequant_r4_f16_iq4_nl, k_cols / 64),
                    GgmlType::Q2_0 => (&self.k.dequant_r4_f16_q2_0, k_cols / 64),
                    _ => unreachable!(),
                };
                let total_r4 = (n_rows / 4) * nb;
                let grid_x = (((total_r4 + 1) / 2) as u32).min(272);
                let mut params = [
                    &mut w as *mut u64 as *mut c_void,
                    &mut d as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_dequant_r4_f16_{iq4_xs,iq4_nl,q2_0} ABI.
                unsafe { func.launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params) }
            }
            GgmlType::IQ3_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ2_S
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_XXS
            | GgmlType::IQ1_M => {
                let (func, grid_ptr, block_x, r4_per_cta, max_gx) = match ty {
                    GgmlType::IQ3_S => (&self.k.dequant_r4_f16_iq3_s, self.grids.iq3s_grid.as_device_ptr(), 256u32, 2usize, 272u32),
                    GgmlType::IQ3_XXS => (&self.k.dequant_r4_f16_iq3_xxs, self.grids.iq3xxs_grid.as_device_ptr(), 256u32, 2usize, 272u32),
                    GgmlType::IQ2_S => (&self.k.dequant_r4_f16_iq2_s, self.grids.iq2s_grid.as_device_ptr(), 256u32, 2usize, 272u32),
                    GgmlType::IQ2_XS => (&self.k.dequant_r4_f16_iq2_xs, self.grids.iq2xs_grid.as_device_ptr(), 256u32, 2usize, 272u32),
                    GgmlType::IQ2_XXS => (&self.k.dequant_r4_f16_iq2_xxs, self.grids.iq2xxs_grid.as_device_ptr(), 256u32, 2usize, 272u32),
                    GgmlType::IQ1_M => (&self.k.dequant_r4_f16_iq1_m, self.grids.iq1s_grid.as_device_ptr(), 512u32, 4usize, 136u32),
                    _ => unreachable!(),
                };
                let mut gp = grid_ptr;
                let total_r4 = (n_rows / 4) * (k_cols / 256);
                let grid_x = (((total_r4 + r4_per_cta - 1) / r4_per_cta) as u32).min(max_gx);
                let mut params = [
                    &mut w as *mut u64 as *mut c_void,
                    &mut d as *mut u64 as *mut c_void,
                    &mut gp as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_dequant_r4_f16_iq*(W, dst, grid, N, K) ABI.
                unsafe { func.launch((grid_x, 1, 1), (block_x, 1, 1), 0, stream, &mut params) }
            }
            other => Err(format!("unsupported dequant_r4_f16 quant {other:?}")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_gemm_f16_tn_f32(
        &self,
        w_f16_ptr: u64,
        x_f16: u64,
        y_f32: u64,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if let Some(lt) = self.cublas_lt.as_ref() {
            if lt
                .gemm_f16_tn_f32(w_f16_ptr, x_f16, y_f32, m, n, k, stream)
                .is_ok()
            {
                return Ok(());
            }
        }
        self.cublas
            .gemm_f16_tn_f32(w_f16_ptr, x_f16, y_f32, m, n, k, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_linear_prefill_opt_f16(
        &self,
        w: &DevWeight,
        pre_f16: Option<u64>,
        x_f32: u64,
        x_q8: u64,
        x_f16: u64,
        y_f32: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if let Some(w_f16_ptr) = pre_f16 {
            return self.launch_gemm_f16_tn_f32(
                w_f16_ptr, x_f16, y_f32, m, w.n_rows, w.n_cols, stream,
            );
        }
        self.launch_linear_prefill(w, x_f32, x_q8, x_f16, y_f32, m, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_linear_prefill(
        &self,
        w: &DevWeight,
        x_f32: u64,
        x_q8: u64,
        x_f16: u64,
        y_f32: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m <= DECODE_BATCH_MAX || w.n_rows * w.n_cols > W_F16_SCRATCH_ELEMS {
            return self.launch_gemv(w, x_f32, x_q8, y_f32, m, stream);
        }
        let w_f16_ptr = if w.ty == GgmlType::F16 {
            w.dptr()
        } else {
            let dst = self.scratch.w_f16.as_device_ptr();
            self.launch_dequant_f16(
                w.dptr(),
                w.ty,
                w.is_q8_soa,
                false,
                dst,
                w.n_rows,
                w.n_cols,
                stream,
            )?;
            dst
        };
        self.launch_gemm_f16_tn_f32(w_f16_ptr, x_f16, y_f32, m, w.n_rows, w.n_cols, stream)
    }

    pub fn repack_soa16_matrix(
        k: &Kernels,
        ty: GgmlType,
        w_ptr: u64,
        n_rows: usize,
        k_cols: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        const REPACK_SOA16_SMEM_CAP_BYTES: usize = 17_920;
        assert!(n_rows % 16 == 0);
        let (func, tile_bytes) = match ty {
            GgmlType::IQ3_S => (&k.repack_iq3_s_soa16, 16 * (k_cols / 256) * 110),
            GgmlType::IQ4_XS => (&k.repack_iq4_xs_soa16, 8 * (k_cols / 256) * 136),
            GgmlType::IQ4_NL => (&k.repack_iq4_nl_soa16, 8 * (k_cols / 32) * 18),
            GgmlType::Q2_0 => (&k.repack_q2_0_soa16, 16 * (k_cols / 64) * 18),
            GgmlType::IQ2_S => (&k.repack_iq2_s_soa16, 16 * (k_cols / 256) * 82),
            GgmlType::IQ3_XXS => (&k.repack_iq3_xxs_soa16, 16 * (k_cols / 256) * 98),
            GgmlType::IQ2_XS => (&k.repack_iq2_xs_soa16, 16 * (k_cols / 256) * 74),
            GgmlType::IQ2_XXS => (&k.repack_iq2_xxs_soa16, 16 * (k_cols / 256) * 66),
            GgmlType::IQ1_M => (&k.repack_iq1_m_soa16, 16 * (k_cols / 256) * 56),
            _ => return Ok(()),
        };
        if tile_bytes > REPACK_SOA16_SMEM_CAP_BYTES {
            return Err(format!(
                "repack_soa16_matrix dynamic SMEM {tile_bytes} B > Turing sm_75 cap ({REPACK_SOA16_SMEM_CAP_BYTES} B) for {ty:?} K={k_cols}"
            ));
        }
        let grid_x = (n_rows / 16) as u32;
        let mut w = w_ptr;
        let mut ni = n_rows as i32;
        let mut ki = k_cols as i32;
        let mut params = [
            &mut w as *mut u64 as *mut c_void,
            &mut ni as *mut i32 as *mut c_void,
            &mut ki as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_repack_*_soa16 ABI with dynamic SMEM == tile_bytes <= 17,920 B.
        unsafe { func.launch((grid_x, 1, 1), (256, 1, 1), tile_bytes as u32, stream, &mut params) }
    }

    pub(crate) fn repack_r4_to_soa16_matrix(
        k: &Kernels,
        ty: GgmlType,
        src_r4: u64,
        dst_soa16: u64,
        n_rows: usize,
        k_cols: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        assert!(n_rows % 16 == 0);
        let func = match ty {
            GgmlType::IQ3_S => &k.repack_r4_to_soa16_iq3_s,
            GgmlType::IQ3_XXS => &k.repack_r4_to_soa16_iq3_xxs,
            GgmlType::IQ2_S => &k.repack_r4_to_soa16_iq2_s,
            GgmlType::IQ2_XS => &k.repack_r4_to_soa16_iq2_xs,
            GgmlType::IQ2_XXS => &k.repack_r4_to_soa16_iq2_xxs,
            GgmlType::IQ1_M => &k.repack_r4_to_soa16_iq1_m,
            GgmlType::IQ4_XS => &k.repack_r4_to_soa16_iq4_xs,
            GgmlType::IQ4_NL => &k.repack_r4_to_soa16_iq4_nl,
            GgmlType::Q2_0 => &k.repack_r4_to_soa16_q2_0,
            other => return Err(format!("unsupported repack_r4_to_soa16 quant {other:?}")),
        };
        let grid_x = (n_rows / 16) as u32;
        let mut s = src_r4;
        let mut d = dst_soa16;
        let mut ni = n_rows as i32;
        let mut ki = k_cols as i32;
        let mut params = [
            &mut s as *mut u64 as *mut c_void,
            &mut d as *mut u64 as *mut c_void,
            &mut ni as *mut i32 as *mut c_void,
            &mut ki as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_repack_r4_to_soa16_* ABI with 0 B SMEM.
        unsafe { func.launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params) }
    }

    pub(crate) fn repack_expert_slot_r4_to_soa16(
        k: &Kernels,
        d: usize,
        ff: usize,
        src_r4: ExpertSlotPtrs,
        dst_soa16: ExpertSlotPtrs,
        lay: &LayerExpertLayout,
        stream: &CudaStream,
    ) -> Result<(), String> {
        assert!(lay.gu_soa16 && lay.down_soa16);
        Self::repack_r4_to_soa16_matrix(
            k,
            lay.gate_ty,
            src_r4.gate_ptr,
            dst_soa16.gate_ptr,
            ff,
            d,
            stream,
        )?;
        Self::repack_r4_to_soa16_matrix(
            k,
            lay.up_ty,
            src_r4.up_ptr,
            dst_soa16.up_ptr,
            ff,
            d,
            stream,
        )?;
        Self::repack_r4_to_soa16_matrix(
            k,
            lay.down_ty,
            src_r4.down_ptr,
            dst_soa16.down_ptr,
            d,
            ff,
            stream,
        )
    }

    pub(crate) fn repack_expert_slot_soa16(
        k: &Kernels,
        d: usize,
        ff: usize,
        ptrs: ExpertSlotPtrs,
        lay: &LayerExpertLayout,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if lay.gu_soa16 {
            Self::repack_soa16_matrix(k, lay.gate_ty, ptrs.gate_ptr, ff, d, stream)?;
            Self::repack_soa16_matrix(k, lay.up_ty, ptrs.up_ptr, ff, d, stream)?;
        }
        if lay.down_soa16 {
            Self::repack_soa16_matrix(k, lay.down_ty, ptrs.down_ptr, d, ff, stream)?;
        }
        Ok(())
    }

    pub(crate) fn launch_hc_grouped_rmsnorm(
        &self,
        res_hc: u64,
        w_norm: u64,
        xn_f32: u64,
        xn_q8: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let mut r = res_hc;
        let mut w = w_norm;
        let mut yf = xn_f32;
        let mut yq = xn_q8;
        let mut mi = m as i32;
        let mut di = self.cfg.n_embd as i32;
        let mut hci = self.cfg.hc_mult as i32;
        let mut eps = self.cfg.rms_eps;
        let mut params = [
            &mut r as *mut u64 as *mut c_void,
            &mut w as *mut u64 as *mut c_void,
            &mut yf as *mut u64 as *mut c_void,
            &mut yq as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
            &mut hci as *mut i32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_hc_grouped_rmsnorm_q8_1 ABI.
        unsafe {
            self.k.hc_grouped_rmsnorm_q8_1.launch(
                ((m * self.cfg.hc_mult) as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_hc_mix_after_norm(
        &self,
        di: &HcDownInjectDev,
        up: &DevWeight,
        xn_f32: u64,
        xn_q8: u64,
        mixed_f32: u64,
        mixed_q8: u64,
        inject_out: u64,
        m: usize,
        use_prefill_tc: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_hc_mix_after_norm_predeq(
            di,
            up,
            None,
            None,
            None,
            xn_f32,
            xn_q8,
            mixed_f32,
            mixed_q8,
            inject_out,
            m,
            use_prefill_tc,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_hc_mix_after_norm_predeq(
        &self,
        di: &HcDownInjectDev,
        up: &DevWeight,
        pre_di0_f16: Option<u64>,
        pre_di1_f16: Option<u64>,
        pre_up_f16: Option<u64>,
        xn_f32: u64,
        xn_q8: u64,
        mixed_f32: u64,
        mixed_q8: u64,
        inject_out: u64,
        m: usize,
        use_prefill_tc: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let hc = self.cfg.hc_mult;
        let hc_lr = self.cfg.hc_low_rank;
        let hc_dim = self.cfg.hc_dim();
        let inv_hc = 1.0f32 / (hc as f32);

        let x_f16 = self.scratch.x_f16.as_device_ptr();
        if use_prefill_tc {
            self.launch_f32_to_f16(xn_f32, x_f16, m * hc_dim, stream)?;
        }

        let lo_f32 = self.scratch.hc_lo_f32.as_device_ptr();
        let lo_q8 = self.scratch.hc_lo_q8.as_device_ptr();
        let fused_di_done = if m == 1 && !use_prefill_tc {
            match di {
                HcDownInjectDev::Fused { down_inject } => self.try_launch_hc_down_silu_m1(
                    down_inject.dptr(),
                    down_inject.ty,
                    down_inject.is_q8_soa,
                    down_inject.n_rows,
                    None,
                    xn_f32,
                    xn_q8,
                    lo_f32,
                    inject_out,
                    stream,
                )?,
                HcDownInjectDev::Split { down, inject } => self.try_launch_hc_down_silu_m1(
                    down.dptr(),
                    down.ty,
                    down.is_q8_soa,
                    down.n_rows,
                    Some((inject.dptr(), inject.ty, inject.is_q8_soa)),
                    xn_f32,
                    xn_q8,
                    lo_f32,
                    inject_out,
                    stream,
                )?,
            }
        } else {
            false
        };
        if !fused_di_done {
            match di {
                HcDownInjectDev::Fused { down_inject } => {
                    let raw = self.scratch.hc_lo_inj.as_device_ptr();
                    if use_prefill_tc {
                        self.launch_linear_prefill_opt_f16(
                            down_inject,
                            pre_di0_f16,
                            xn_f32,
                            xn_q8,
                            x_f16,
                            raw,
                            m,
                            stream,
                        )?;
                    } else {
                        self.launch_gemv(down_inject, xn_f32, xn_q8, raw, m, stream)?;
                    }
                    let grid_x = (((hc_lr + hc) + 255) / 256) as u32;
                    let mut r_p = raw;
                    let mut l_p = lo_f32;
                    let mut i_p = inject_out;
                    let mut mi = m as i32;
                    let mut lri = hc_lr as i32;
                    let mut hci = hc as i32;
                    let mut fstride = (hc_lr + hc) as i32;
                    let mut params = [
                        &mut r_p as *mut u64 as *mut c_void,
                        &mut l_p as *mut u64 as *mut c_void,
                        &mut i_p as *mut u64 as *mut c_void,
                        &mut mi as *mut i32 as *mut c_void,
                        &mut lri as *mut i32 as *mut c_void,
                        &mut hci as *mut i32 as *mut c_void,
                        &mut fstride as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_hc_silu_scale_split ABI.
                    unsafe {
                        self.k
                            .hc_silu_scale_split
                            .launch((grid_x, m as u32, 1), (256, 1, 1), 0, stream, &mut params)?;
                    }
                }
                HcDownInjectDev::Split { down, inject } => {
                    let raw = self.scratch.hc_lo_inj.as_device_ptr();
                    if use_prefill_tc {
                        self.launch_linear_prefill_opt_f16(
                            down,
                            pre_di0_f16,
                            xn_f32,
                            xn_q8,
                            x_f16,
                            raw,
                            m,
                            stream,
                        )?;
                        self.launch_linear_prefill_opt_f16(
                            inject,
                            pre_di1_f16,
                            xn_f32,
                            xn_q8,
                            x_f16,
                            inject_out,
                            m,
                            stream,
                        )?;
                    } else {
                        self.launch_gemv(down, xn_f32, xn_q8, raw, m, stream)?;
                        self.launch_gemv(inject, xn_f32, xn_q8, inject_out, m, stream)?;
                    }
                    let grid_lo = ((hc_lr + 255) / 256) as u32;
                    let mut r_p = raw;
                    let mut l_p = lo_f32;
                    let mut zero_p = 0u64;
                    let mut mi = m as i32;
                    let mut lri = hc_lr as i32;
                    let mut hci = hc as i32;
                    let mut fstride = hc_lr as i32;
                    let mut params = [
                        &mut r_p as *mut u64 as *mut c_void,
                        &mut l_p as *mut u64 as *mut c_void,
                        &mut zero_p as *mut u64 as *mut c_void,
                        &mut mi as *mut i32 as *mut c_void,
                        &mut lri as *mut i32 as *mut c_void,
                        &mut hci as *mut i32 as *mut c_void,
                        &mut fstride as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: When inject_out==0, k_hc_silu_scale_split writes only lo_out.
                    unsafe {
                        self.k
                            .hc_silu_scale_split
                            .launch((grid_lo, m as u32, 1), (256, 1, 1), 0, stream, &mut params)?;
                    }
                    let total_inj = m * hc;
                    let grid_inj = ((total_inj + 255) / 256) as u32;
                    let mut inj_p = inject_out;
                    let mut sc = inv_hc;
                    let mut n_inj = total_inj as i32;
                    let mut p_inj = [
                        &mut inj_p as *mut u64 as *mut c_void,
                        &mut sc as *mut f32 as *mut c_void,
                        &mut n_inj as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_scale_inplace ABI.
                    unsafe {
                        self.k
                            .scale_inplace
                            .launch((grid_inj, 1, 1), (256, 1, 1), 0, stream, &mut p_inj)?;
                    }
                }
            }
        }

        if m == 1 && hc <= 4 && hc_lr <= 512 && up.ty == GgmlType::BF16 {
            let nb32 = (self.cfg.n_embd / 32) as u32;
            let mut wp = up.dptr();
            let mut lp = lo_f32;
            let mut xnp = xn_f32;
            let mut mf = mixed_f32;
            let mut mq = mixed_q8;
            let mut di_v = self.cfg.n_embd as i32;
            let mut hci = hc as i32;
            let mut lri = hc_lr as i32;
            let mut params = [
                &mut wp as *mut u64 as *mut c_void,
                &mut lp as *mut u64 as *mut c_void,
                &mut xnp as *mut u64 as *mut c_void,
                &mut mf as *mut u64 as *mut c_void,
                &mut mq as *mut u64 as *mut c_void,
                &mut di_v as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut lri as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_hc_up_mix_bf16_q8_1_m1 ABI.
            return unsafe {
                self.k
                    .hc_up_mix_bf16_q8_1_m1
                    .launch((nb32, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }

        if m == 1
            && hc <= 4
            && hc_lr <= 512
            && up.ty == GgmlType::Q8_0
            && up.is_q8_soa
            && (hc_lr & 31) == 0
        {
            let nb32 = (self.cfg.n_embd / 32) as u32;
            let mut wp = up.dptr();
            let mut lp = lo_f32;
            let mut xnp = xn_f32;
            let mut mf = mixed_f32;
            let mut mq = mixed_q8;
            let mut di_v = self.cfg.n_embd as i32;
            let mut hci = hc as i32;
            let mut lri = hc_lr as i32;
            let mut params = [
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
            return unsafe {
                self.k
                    .hc_up_mix_q8_0_q8_1_m1
                    .launch((nb32, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }

        if (2..=DECODE_BATCH_MAX).contains(&m)
            && hc <= 4
            && hc_lr <= 512
            && up.ty == GgmlType::Q8_0
            && up.is_q8_soa
            && (hc_lr & 31) == 0
        {
            let nb32 = (self.cfg.n_embd / 32) as u32;
            let mut wp = up.dptr();
            let mut lp = lo_f32;
            let mut xnp = xn_f32;
            let mut mf = mixed_f32;
            let mut mq = mixed_q8;
            let mut mi = m as i32;
            let mut di_v = self.cfg.n_embd as i32;
            let mut hci = hc as i32;
            let mut lri = hc_lr as i32;
            let mut params = [
                &mut wp as *mut u64 as *mut c_void,
                &mut lp as *mut u64 as *mut c_void,
                &mut xnp as *mut u64 as *mut c_void,
                &mut mf as *mut u64 as *mut c_void,
                &mut mq as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di_v as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut lri as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_hc_up_mix_q8_0_q8_1_mt ABI.
            return unsafe {
                self.k
                    .hc_up_mix_q8_0_q8_1_mt
                    .launch((nb32, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }

        if !ty_uses_f32_act(up.ty)
            && (!use_prefill_tc
                || m <= DECODE_BATCH_MAX
                || up.n_rows * up.n_cols > W_F16_SCRATCH_ELEMS)
        {
            self.launch_quantize_q8_1(lo_f32, lo_q8, m, hc_lr, stream)?;
        }
        let gate_p = self.scratch.hc_gate.as_device_ptr();
        if use_prefill_tc {
            self.launch_f32_to_f16(lo_f32, x_f16, m * hc_lr, stream)?;
            self.launch_linear_prefill_opt_f16(
                up,
                pre_up_f16,
                lo_f32,
                lo_q8,
                x_f16,
                gate_p,
                m,
                stream,
            )?;
        } else {
            self.launch_gemv(up, lo_f32, lo_q8, gate_p, m, stream)?;
        }

        let nb32 = self.cfg.n_embd / 32;
        let grid_mix = ((m * nb32 + 3) / 4) as u32;
        let mut xnp = xn_f32;
        let mut gp = gate_p;
        let mut mf = mixed_f32;
        let mut mq = mixed_q8;
        let mut mi = m as i32;
        let mut di_v = self.cfg.n_embd as i32;
        let mut hci = hc as i32;
        let mut params = [
            &mut xnp as *mut u64 as *mut c_void,
            &mut gp as *mut u64 as *mut c_void,
            &mut mf as *mut u64 as *mut c_void,
            &mut mq as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut di_v as *mut i32 as *mut c_void,
            &mut hci as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_hc_mix_q8_1 ABI.
        unsafe {
            self.k
                .hc_mix_q8_1
                .launch((grid_mix, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub(crate) fn launch_hc_combine_inplace(
        &self,
        res_hc: u64,
        block_out: u64,
        inject: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let grid_x = (m * self.cfg.hc_mult) as u32;
        let mut r = res_hc;
        let mut b = block_out;
        let mut inj = inject;
        let mut mi = m as i32;
        let mut di = self.cfg.n_embd as i32;
        let mut hci = self.cfg.hc_mult as i32;
        let mut params = [
            &mut r as *mut u64 as *mut c_void,
            &mut b as *mut u64 as *mut c_void,
            &mut inj as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
            &mut hci as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_hc_combine_inplace ABI.
        unsafe {
            self.k
                .hc_combine_inplace
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_hc_combine_grouped_rmsnorm(
        &self,
        res_hc: u64,
        block_out: u64,
        inject: u64,
        w_norm: u64,
        xn_f32: u64,
        xn_q8: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let mut r = res_hc;
        let mut b = block_out;
        let mut inj = inject;
        let mut wn = w_norm;
        let mut yf = xn_f32;
        let mut yq = xn_q8;
        let mut mi = m as i32;
        let mut di = self.cfg.n_embd as i32;
        let mut hci = self.cfg.hc_mult as i32;
        let mut eps = self.cfg.rms_eps;
        let mut params = [
            &mut r as *mut u64 as *mut c_void,
            &mut b as *mut u64 as *mut c_void,
            &mut inj as *mut u64 as *mut c_void,
            &mut wn as *mut u64 as *mut c_void,
            &mut yf as *mut u64 as *mut c_void,
            &mut yq as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
            &mut hci as *mut i32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_hc_combine_grouped_rmsnorm_q8_1 ABI.
        unsafe {
            self.k.hc_combine_grouped_rmsnorm_q8_1.launch(
                ((m * self.cfg.hc_mult) as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    pub(crate) fn launch_hc_head_mix(
        &self,
        res_hc: u64,
        w_norm: u64,
        down: &DevWeight,
        up: &DevWeight,
        mixed_f32: u64,
        mixed_q8: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let xn_f32 = self.scratch.xn_f32.as_device_ptr();
        let xn_q8 = self.scratch.xn_q8.as_device_ptr();
        let norm_q8 = if ty_uses_f32_act(down.ty) { 0u64 } else { xn_q8 };
        self.launch_hc_grouped_rmsnorm(res_hc, w_norm, xn_f32, norm_q8, m, stream)?;

        let hc = self.cfg.hc_mult;
        let hc_lr = self.cfg.hc_low_rank;
        let raw = self.scratch.hc_lo_inj.as_device_ptr();
        let lo_f32 = self.scratch.hc_lo_f32.as_device_ptr();
        let lo_q8 = self.scratch.hc_lo_q8.as_device_ptr();
        let fused_head_done = if m == 1 {
            self.try_launch_hc_down_silu_m1(
                down.dptr(),
                down.ty,
                down.is_q8_soa,
                down.n_rows,
                None,
                xn_f32,
                xn_q8,
                lo_f32,
                0,
                stream,
            )?
        } else {
            false
        };
        if !fused_head_done {
            self.launch_gemv(down, xn_f32, xn_q8, raw, m, stream)?;

            let grid_lo = ((hc_lr + 255) / 256) as u32;
            let mut r_p = raw;
            let mut l_p = lo_f32;
            let mut zero_p = 0u64;
            let mut mi = m as i32;
            let mut lri = hc_lr as i32;
            let mut hci = hc as i32;
            let mut fstride = hc_lr as i32;
            let mut params = [
                &mut r_p as *mut u64 as *mut c_void,
                &mut l_p as *mut u64 as *mut c_void,
                &mut zero_p as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut lri as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut fstride as *mut i32 as *mut c_void,
            ];
            // SAFETY: When inject_out==0, k_hc_silu_scale_split writes only lo_out.
            unsafe {
                self.k
                    .hc_silu_scale_split
                    .launch((grid_lo, m as u32, 1), (256, 1, 1), 0, stream, &mut params)?;
            }
        }
        if m == 1 && hc <= 4 && hc_lr <= 512 && up.ty == GgmlType::BF16 {
            let nb32 = (self.cfg.n_embd / 32) as u32;
            let mut wp = up.dptr();
            let mut lp = lo_f32;
            let mut xnp = xn_f32;
            let mut mf = mixed_f32;
            let mut mq = mixed_q8;
            let mut di_v = self.cfg.n_embd as i32;
            let mut hci = hc as i32;
            let mut lri = hc_lr as i32;
            let mut params = [
                &mut wp as *mut u64 as *mut c_void,
                &mut lp as *mut u64 as *mut c_void,
                &mut xnp as *mut u64 as *mut c_void,
                &mut mf as *mut u64 as *mut c_void,
                &mut mq as *mut u64 as *mut c_void,
                &mut di_v as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut lri as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_hc_up_mix_bf16_q8_1_m1 ABI.
            return unsafe {
                self.k
                    .hc_up_mix_bf16_q8_1_m1
                    .launch((nb32, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }

        if m == 1
            && hc <= 4
            && hc_lr <= 512
            && up.ty == GgmlType::Q8_0
            && up.is_q8_soa
            && (hc_lr & 31) == 0
        {
            let nb32 = (self.cfg.n_embd / 32) as u32;
            let mut wp = up.dptr();
            let mut lp = lo_f32;
            let mut xnp = xn_f32;
            let mut mf = mixed_f32;
            let mut mq = mixed_q8;
            let mut di_v = self.cfg.n_embd as i32;
            let mut hci = hc as i32;
            let mut lri = hc_lr as i32;
            let mut params = [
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
            return unsafe {
                self.k
                    .hc_up_mix_q8_0_q8_1_m1
                    .launch((nb32, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }

        if (2..=DECODE_BATCH_MAX).contains(&m)
            && hc <= 4
            && hc_lr <= 512
            && up.ty == GgmlType::Q8_0
            && up.is_q8_soa
            && (hc_lr & 31) == 0
        {
            let nb32 = (self.cfg.n_embd / 32) as u32;
            let mut wp = up.dptr();
            let mut lp = lo_f32;
            let mut xnp = xn_f32;
            let mut mf = mixed_f32;
            let mut mq = mixed_q8;
            let mut mi = m as i32;
            let mut di_v = self.cfg.n_embd as i32;
            let mut hci = hc as i32;
            let mut lri = hc_lr as i32;
            let mut params = [
                &mut wp as *mut u64 as *mut c_void,
                &mut lp as *mut u64 as *mut c_void,
                &mut xnp as *mut u64 as *mut c_void,
                &mut mf as *mut u64 as *mut c_void,
                &mut mq as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di_v as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut lri as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_hc_up_mix_q8_0_q8_1_mt ABI.
            return unsafe {
                self.k
                    .hc_up_mix_q8_0_q8_1_mt
                    .launch((nb32, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }

        if !ty_uses_f32_act(up.ty) {
            self.launch_quantize_q8_1(lo_f32, lo_q8, m, hc_lr, stream)?;
        }
        let gate_p = self.scratch.hc_gate.as_device_ptr();
        self.launch_gemv(up, lo_f32, lo_q8, gate_p, m, stream)?;

        let nb32 = self.cfg.n_embd / 32;
        let grid_mix = ((m * nb32 + 3) / 4) as u32;
        let mut xnp = xn_f32;
        let mut gp = gate_p;
        let mut mf = mixed_f32;
        let mut mq = mixed_q8;
        let mut mi = m as i32;
        let mut di_v = self.cfg.n_embd as i32;
        let mut hci = hc as i32;
        let mut p_mix = [
            &mut xnp as *mut u64 as *mut c_void,
            &mut gp as *mut u64 as *mut c_void,
            &mut mf as *mut u64 as *mut c_void,
            &mut mq as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut di_v as *mut i32 as *mut c_void,
            &mut hci as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_hc_mix_q8_1 ABI.
        unsafe {
            self.k
                .hc_mix_q8_1
                .launch((grid_mix, 1, 1), (128, 1, 1), 0, stream, &mut p_mix)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_layer_pre_attn(
        &self,
        res: &LayerResDev,
        res_hc: u64,
        xn_f32: u64,
        xn_q8: u64,
        mixed_f32: u64,
        mixed_q8: u64,
        hc_inj: u64,
        m: usize,
        use_prefill_tc: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        match res {
            LayerResDev::Hc {
                hc_attn_norm,
                hc_attn_di,
                hc_attn_up,
                ..
            } => {
                let need_q8 = hc_di_needs_q8(hc_attn_di)
                    && (!use_prefill_tc || m <= DECODE_BATCH_MAX || hc_di_exceeds_wf16(hc_attn_di));
                self.launch_hc_grouped_rmsnorm(
                    res_hc,
                    hc_attn_norm.as_device_ptr(),
                    xn_f32,
                    if need_q8 { xn_q8 } else { 0u64 },
                    m,
                    stream,
                )?;
                self.launch_hc_mix_after_norm(
                    hc_attn_di,
                    hc_attn_up,
                    xn_f32,
                    xn_q8,
                    mixed_f32,
                    mixed_q8,
                    hc_inj,
                    m,
                    use_prefill_tc,
                    stream,
                )
            }
            LayerResDev::Standard { attn_norm, .. } => self.launch_hc_grouped_rmsnorm(
                res_hc,
                attn_norm.as_device_ptr(),
                mixed_f32,
                mixed_q8,
                m,
                stream,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_layer_post_ffn_to_next_attn(
        &self,
        res_next: &LayerResDev,
        res_hc: u64,
        block_out: u64,
        hc_inj: u64,
        xn_f32: u64,
        xn_q8: u64,
        mixed_f32: u64,
        mixed_q8: u64,
        m: usize,
        prev_il: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        match res_next {
            LayerResDev::Hc {
                hc_attn_norm,
                hc_attn_di,
                hc_attn_up,
                ..
            } => {
                let attn_q8 = if hc_di_needs_q8(hc_attn_di) {
                    xn_q8
                } else {
                    0u64
                };
                self.launch_hc_combine_grouped_rmsnorm(
                    res_hc,
                    block_out,
                    hc_inj,
                    hc_attn_norm.as_device_ptr(),
                    xn_f32,
                    attn_q8,
                    m,
                    stream,
                )?;
                self.launch_hc_mean_tap_if_needed(prev_il, res_hc, m, stream)?;
                self.launch_hc_mix_after_norm(
                    hc_attn_di,
                    hc_attn_up,
                    xn_f32,
                    xn_q8,
                    mixed_f32,
                    mixed_q8,
                    hc_inj,
                    m,
                    false,
                    stream,
                )
            }
            LayerResDev::Standard { attn_norm, .. } => {
                self.launch_hc_combine_grouped_rmsnorm(
                    res_hc,
                    block_out,
                    0,
                    attn_norm.as_device_ptr(),
                    mixed_f32,
                    mixed_q8,
                    m,
                    stream,
                )?;
                self.launch_hc_mean_tap_if_needed(prev_il, res_hc, m, stream)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_layer_post_attn_pre_ffn(
        &self,
        res: &LayerResDev,
        res_hc: u64,
        block_out: u64,
        hc_inj: u64,
        xn_f32: u64,
        xn_q8: u64,
        mixed_f32: u64,
        mixed_q8: u64,
        m: usize,
        use_prefill_tc: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        match res {
            LayerResDev::Hc {
                hc_ffn_norm,
                hc_ffn_di,
                hc_ffn_up,
                ..
            } => {
                let need_q8 = hc_di_needs_q8(hc_ffn_di)
                    && (!use_prefill_tc || m <= DECODE_BATCH_MAX || hc_di_exceeds_wf16(hc_ffn_di));
                self.launch_hc_combine_grouped_rmsnorm(
                    res_hc,
                    block_out,
                    hc_inj,
                    hc_ffn_norm.as_device_ptr(),
                    xn_f32,
                    if need_q8 { xn_q8 } else { 0u64 },
                    m,
                    stream,
                )?;
                self.launch_hc_mix_after_norm(
                    hc_ffn_di,
                    hc_ffn_up,
                    xn_f32,
                    xn_q8,
                    mixed_f32,
                    mixed_q8,
                    hc_inj,
                    m,
                    use_prefill_tc,
                    stream,
                )
            }
            LayerResDev::Standard {
                post_attention_norm,
                ..
            } => self.launch_hc_combine_grouped_rmsnorm(
                res_hc,
                block_out,
                0,
                post_attention_norm.as_device_ptr(),
                mixed_f32,
                mixed_q8,
                m,
                stream,
            ),
        }
    }

    pub(crate) fn launch_layer_post_ffn_combine(
        &self,
        res_hc: u64,
        block_out: u64,
        hc_inj: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let inj = if self.cfg.has_hc() { hc_inj } else { 0u64 };
        self.launch_hc_combine_inplace(res_hc, block_out, inj, m, stream)
    }

    pub(crate) fn launch_output_norm(
        &self,
        res_hc: u64,
        mixed_f32: u64,
        mixed_q8: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        match &self.output_norm {
            OutputNormDev::Hc { norm, down, up } => self.launch_hc_head_mix(
                res_hc,
                norm.as_device_ptr(),
                down,
                up,
                mixed_f32,
                mixed_q8,
                m,
                stream,
            ),
            OutputNormDev::Standard { output_norm } => self.launch_hc_grouped_rmsnorm(
                res_hc,
                output_norm.as_device_ptr(),
                mixed_f32,
                mixed_q8,
                m,
                stream,
            ),
        }
    }

    pub(crate) fn launch_mtp_head_norm(
        &self,
        mh: &Qwen4MtpHeadDev,
        mtp_res_p: u64,
        mixed_f32: u64,
        mixed_q8: u64,
        stream: &CudaStream,
    ) -> Result<(), String> {
        match &mh.head_norm {
            MtpHeadNormDev::Standard { shared_head_norm } => self.launch_hc_grouped_rmsnorm(
                mtp_res_p,
                shared_head_norm.as_device_ptr(),
                mixed_f32,
                mixed_q8,
                1,
                stream,
            ),
            MtpHeadNormDev::Hc {
                hc_head_norm,
                hc_head_down_buf,
                hc_head_down_ty,
                hc_head_down_soa,
                hc_head_up_buf,
                hc_head_up_ty,
                hc_head_up_soa,
            } => {
                let d = self.cfg.n_embd;
                let hc = self.cfg.hc_mult;
                let hc_dim = self.cfg.hc_dim();
                let hc_lr = self.cfg.hc_low_rank;
                let xn_f32 = self.scratch.xn_f32.as_device_ptr();
                let xn_q8 = self.scratch.xn_q8.as_device_ptr();
                let head_norm_q8 = if ty_uses_f32_act(*hc_head_down_ty) {
                    0u64
                } else {
                    xn_q8
                };
                self.launch_hc_grouped_rmsnorm(
                    mtp_res_p,
                    hc_head_norm.as_device_ptr(),
                    xn_f32,
                    head_norm_q8,
                    1,
                    stream,
                )?;
                let raw_lo = self.scratch.hc_lo_inj.as_device_ptr();
                let lo_f32 = self.scratch.hc_lo_f32.as_device_ptr();
                let lo_q8 = self.scratch.hc_lo_q8.as_device_ptr();
                let fused_head_done = self.try_launch_hc_down_silu_m1(
                    hc_head_down_buf.as_device_ptr(),
                    *hc_head_down_ty,
                    *hc_head_down_soa,
                    hc_lr,
                    None,
                    xn_f32,
                    xn_q8,
                    lo_f32,
                    0,
                    stream,
                )?;
                if !fused_head_done {
                    self.launch_gemv_raw(
                        hc_head_down_buf.as_device_ptr(),
                        *hc_head_down_ty,
                        *hc_head_down_soa,
                        xn_f32,
                        xn_q8,
                        raw_lo,
                        1,
                        hc_lr,
                        hc_dim,
                        stream,
                    )?;
                    let mut rp = raw_lo;
                    let mut lp = lo_f32;
                    let mut zp = 0u64;
                    let mut mi = 1i32;
                    let mut lri = hc_lr as i32;
                    let mut hci = hc as i32;
                    let mut fstride = hc_lr as i32;
                    let mut p = [
                        &mut rp as *mut u64 as *mut c_void,
                        &mut lp as *mut u64 as *mut c_void,
                        &mut zp as *mut u64 as *mut c_void,
                        &mut mi as *mut i32 as *mut c_void,
                        &mut lri as *mut i32 as *mut c_void,
                        &mut hci as *mut i32 as *mut c_void,
                        &mut fstride as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_hc_silu_scale_split ABI.
                    unsafe {
                        self.k.hc_silu_scale_split.launch(
                            (((hc_lr + 255) / 256) as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut p,
                        )?;
                    }
                }
                if hc <= 4 && hc_lr <= 512 && *hc_head_up_ty == GgmlType::BF16 {
                    let nb32 = (d / 32) as u32;
                    let mut wp = hc_head_up_buf.as_device_ptr();
                    let mut lp = lo_f32;
                    let mut xnp = xn_f32;
                    let mut mf = mixed_f32;
                    let mut mq = mixed_q8;
                    let mut di = d as i32;
                    let mut hci = hc as i32;
                    let mut lri = hc_lr as i32;
                    let mut p = [
                        &mut wp as *mut u64 as *mut c_void,
                        &mut lp as *mut u64 as *mut c_void,
                        &mut xnp as *mut u64 as *mut c_void,
                        &mut mf as *mut u64 as *mut c_void,
                        &mut mq as *mut u64 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                        &mut hci as *mut i32 as *mut c_void,
                        &mut lri as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_hc_up_mix_bf16_q8_1_m1 ABI.
                    return unsafe {
                        self.k.hc_up_mix_bf16_q8_1_m1.launch(
                            (nb32, 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut p,
                        )
                    };
                }
                if hc <= 4
                    && hc_lr <= 512
                    && *hc_head_up_ty == GgmlType::Q8_0
                    && *hc_head_up_soa
                    && (hc_lr & 31) == 0
                {
                    let nb32 = (d / 32) as u32;
                    let mut wp = hc_head_up_buf.as_device_ptr();
                    let mut lp = lo_f32;
                    let mut xnp = xn_f32;
                    let mut mf = mixed_f32;
                    let mut mq = mixed_q8;
                    let mut di = d as i32;
                    let mut hci = hc as i32;
                    let mut lri = hc_lr as i32;
                    let mut p = [
                        &mut wp as *mut u64 as *mut c_void,
                        &mut lp as *mut u64 as *mut c_void,
                        &mut xnp as *mut u64 as *mut c_void,
                        &mut mf as *mut u64 as *mut c_void,
                        &mut mq as *mut u64 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                        &mut hci as *mut i32 as *mut c_void,
                        &mut lri as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_hc_up_mix_q8_0_q8_1_m1 ABI.
                    return unsafe {
                        self.k.hc_up_mix_q8_0_q8_1_m1.launch(
                            (nb32, 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut p,
                        )
                    };
                }
                if !ty_uses_f32_act(*hc_head_up_ty) {
                    self.launch_quantize_q8_1(lo_f32, lo_q8, 1, hc_lr, stream)?;
                }
                let gate_p = self.scratch.hc_gate.as_device_ptr();
                self.launch_gemv_raw(
                    hc_head_up_buf.as_device_ptr(),
                    *hc_head_up_ty,
                    *hc_head_up_soa,
                    lo_f32,
                    lo_q8,
                    gate_p,
                    1,
                    hc_dim,
                    hc_lr,
                    stream,
                )?;
                let mut xnp = xn_f32;
                let mut gp = gate_p;
                let mut mf = mixed_f32;
                let mut mq = mixed_q8;
                let mut mi = 1i32;
                let mut di = d as i32;
                let mut hci = hc as i32;
                let mut p = [
                    &mut xnp as *mut u64 as *mut c_void,
                    &mut gp as *mut u64 as *mut c_void,
                    &mut mf as *mut u64 as *mut c_void,
                    &mut mq as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                    &mut hci as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_hc_mix_q8_1 ABI.
                unsafe {
                    self.k.hc_mix_q8_1.launch(
                        (((d / 32 + 3) / 4) as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )
                }
            }
        }
    }
}
