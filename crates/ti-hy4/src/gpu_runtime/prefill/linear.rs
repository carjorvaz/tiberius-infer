use std::ffi::c_void;
use ti_cuda::{CublasHandle, CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_32F};
use ti_format::WeightFormat;
use crate::dfly2::DevTensorDesc;
use crate::weights::weight_fmt_to_sk;
use super::super::{use_4w_f32_gemv, use_4w_sk_gemv, HcTriple, Hy4GpuRuntime, PreparedLinearInput, TrunkDevTensor, HC_PRE_SPLITS, MAX_LOGIT_ROWS};

#[inline]
pub(in crate::gpu_runtime) fn is_soa8_eligible(format: WeightFormat, n: usize, k: usize) -> bool {
    matches!(
        format,
        WeightFormat::S3K
            | WeightFormat::S4K
            | WeightFormat::S5K
            | WeightFormat::S6K
            | WeightFormat::S8K
    ) && n > 0
        && k > 0
        && (n & 7) == 0
        && (k & 255) == 0
}

#[inline]
fn weight_n_chunk_row_bytes(format: WeightFormat, k: usize) -> Option<usize> {
    let sb_bytes = match format {
        WeightFormat::S3K => 102usize,
        WeightFormat::S4K => 134usize,
        WeightFormat::S5K => 166usize,
        WeightFormat::S6K => 198usize,
        WeightFormat::S8K => 262usize,
        WeightFormat::F32 => return Some(k * 4),
        _ => return None,
    };
    if (k & 255) == 0 {
        Some((k >> 8) * sb_bytes)
    } else {
        None
    }
}

impl Hy4GpuRuntime {
    #[inline]
    pub(in crate::gpu_runtime) fn mlp_g_ptr(&self) -> u64 {
        if self.d_mlp_g.bytes() <= 64 {
            self.d_qa.as_device_ptr()
        } else {
            self.d_mlp_g.as_device_ptr()
        }
    }

    #[inline]
    pub(in crate::gpu_runtime) fn mlp_g_bytes(&self) -> usize {
        if self.d_mlp_g.bytes() <= 64 {
            self.d_qa.bytes()
        } else {
            self.d_mlp_g.bytes()
        }
    }

    #[inline]
    pub(in crate::gpu_runtime) fn mlp_u_ptr(&self) -> u64 {
        if self.d_mlp_u.bytes() <= 64 {
            self.d_kv_b_f32.as_device_ptr()
        } else {
            self.d_mlp_u.as_device_ptr()
        }
    }

    #[inline]
    pub(in crate::gpu_runtime) fn mlp_u_bytes(&self) -> usize {
        if self.d_mlp_u.bytes() <= 64 {
            self.d_kv_b_f32.bytes()
        } else {
            self.d_mlp_u.bytes()
        }
    }

    #[inline]
    pub(in crate::gpu_runtime) fn mlp_h_ptr(&self) -> u64 {
        if self.d_mlp_h.bytes() <= 64 {
            self.d_ctx.as_device_ptr()
        } else {
            self.d_mlp_h.as_device_ptr()
        }
    }

    #[inline]
    pub(in crate::gpu_runtime) fn mlp_h_bytes(&self) -> usize {
        if self.d_mlp_h.bytes() <= 64 {
            self.d_ctx.bytes()
        } else {
            self.d_mlp_h.bytes()
        }
    }

    #[inline]
    pub(in crate::gpu_runtime) fn f2_ptr(&self) -> u64 {
        if self.d_f2.bytes() <= 64 {
            self.d_q_b.as_device_ptr()
        } else {
            self.d_f2.as_device_ptr()
        }
    }

    #[inline]
    pub(in crate::gpu_runtime) fn router_logits_ptr(&self) -> u64 {
        if self.d_router_logits.bytes() <= 64 {
            self.d_q_b.as_device_ptr()
        } else {
            self.d_router_logits.as_device_ptr()
        }
    }

    #[inline]
    pub(in crate::gpu_runtime) fn logits_ptr(&self) -> u64 {
        if self.d_logits.bytes() <= 64 {
            self.d_w_f16.as_device_ptr()
        } else {
            self.d_logits.as_device_ptr()
        }
    }

    #[inline]
    pub(in crate::gpu_runtime) fn idx_top_g_ptr_base(&self, zin_pool_base: u64) -> u64 {
        if self.alias_layout.idx_aliased_in_zin {
            zin_pool_base + self.alias_layout.idx_top_g.offset as u64
        } else {
            self.d_idx_top_g.as_device_ptr()
        }
    }

    #[inline]
    pub(in crate::gpu_runtime) fn idx_u_groups_ptr_base(&self, zin_pool_base: u64) -> u64 {
        if self.alias_layout.idx_aliased_in_zin {
            zin_pool_base + self.alias_layout.idx_u_groups.offset as u64
        } else {
            self.d_idx_u_groups.as_device_ptr()
        }
    }

    #[inline]
    pub(in crate::gpu_runtime) fn idx_u_masks_ptr_base(&self, zin_pool_base: u64) -> u64 {
        if self.alias_layout.idx_aliased_in_zin {
            zin_pool_base + self.alias_layout.idx_u_masks.offset as u64
        } else {
            self.d_idx_u_masks.as_device_ptr()
        }
    }

    #[inline]
    pub(in crate::gpu_runtime) fn download_logits_at_async(
        &self,
        byte_off: usize,
        dst: &mut [f32],
    ) -> Result<(), String> {
        if self.d_logits.bytes() <= 64 {
            self.d_w_f16.download_at_async(byte_off, dst, &self.stream)
        } else {
            self.d_logits.download_at_async(byte_off, dst, &self.stream)
        }
    }

    pub(in crate::gpu_runtime) fn f32_to_f16_range(
        &self,
        src_dptr: u64,
        dst_dptr: u64,
        n_elems: usize,
    ) -> Result<(), String> {
        let (mut ps, mut pd) = (src_dptr, dst_dptr);
        if (n_elems & 3) == 0 && (src_dptr & 15) == 0 && (dst_dptr & 7) == 0 {
            let n4 = n_elems >> 2;
            let mut n4_i = n4 as i32;
            let grid = (((n4 + 255) / 256) as u32).max(1);
            // SAFETY: src_dptr is 16-byte aligned, dst_dptr is 8-byte aligned, and both hold n4*4 elements.
            unsafe {
                let mut a: [*mut c_void; 3] = [
                    &mut ps as *mut _ as *mut c_void,
                    &mut pd as *mut _ as *mut c_void,
                    &mut n4_i as *mut _ as *mut c_void,
                ];
                return self.kernels.k_f32_to_f16_v4.launch(
                    (grid, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                );
            }
        }
        let mut tot_i = n_elems as i32;
        let grid = (((n_elems + 255) / 256) as u32).max(1);
        // SAFETY: src_dptr and dst_dptr hold at least n_elems elements within allocated device buffers.
        unsafe {
            let mut a: [*mut c_void; 3] = [
                &mut ps as *mut _ as *mut c_void,
                &mut pd as *mut _ as *mut c_void,
                &mut tot_i as *mut _ as *mut c_void,
            ];
            self.kernels
                .k_f32_to_f16
                .launch((grid, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)
        }
    }

    pub(in crate::gpu_runtime) fn dequant_weight_to_f16(
        &self,
        w_dptr: u64,
        format: WeightFormat,
        n: usize,
        k: usize,
    ) -> Result<(), String> {
        self.dequant_weight_to_f16_at(w_dptr, format, n, k, self.d_w_f16.as_device_ptr())
    }

    pub(in crate::gpu_runtime) fn dequant_weight_to_f16_at(
        &self,
        w_dptr: u64,
        format: WeightFormat,
        n: usize,
        k: usize,
        dst_dptr: u64,
    ) -> Result<(), String> {
        match format {
            WeightFormat::S3K
            | WeightFormat::S4K
            | WeightFormat::S5K
            | WeightFormat::S6K
            | WeightFormat::S8K => {
                if is_soa8_eligible(format, n, k) {
                    return self.dequant_weight_soa8_to_f16_at(w_dptr, format, n, k, dst_dptr);
                }
                let cid = weight_fmt_to_sk(format)? as i32;
                let (mut pw, mut po) = (w_dptr, dst_dptr);
                let (mut n_i, mut k_i, mut cid_i) = (n as i32, k as i32, cid);
                // SAFETY: w_dptr and dst_dptr hold n*k weight elements within allocated device buffers.
                unsafe {
                    let mut a: [*mut c_void; 5] = [
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut cid_i as *mut _ as *mut c_void,
                    ];
                    if (dst_dptr & 15) == 0 && (k & 255) == 0 {
                        let grid = (((n * (k >> 8) + 7) / 8) as u32).max(1);
                        self.kernels.k_dequant_sk_f16_v4.launch(
                            (grid, 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut a,
                        )?;
                    } else {
                        self.kernels.k_dequant_sk_f16.launch(
                            (n as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut a,
                        )?;
                    }
                }
            }
            WeightFormat::Q8Row => {
                let (mut pw, mut po) = (w_dptr, dst_dptr);
                let (mut n_i, mut k_i) = (n as i32, k as i32);
                let grid = (((n * k + 255) / 256) as u32).max(1);
                // SAFETY: w_dptr and dst_dptr hold n*k weight elements within allocated device buffers.
                unsafe {
                    let mut a: [*mut c_void; 4] = [
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_dequant_q8row_f16.launch(
                        (grid, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            WeightFormat::F32 => {
                self.f32_to_f16_range(w_dptr, dst_dptr, n * k)?;
            }
            other => return Err(format!("unsupported cuBLAS weight format {:?}", other)),
        }
        Ok(())
    }

    #[inline]
    pub(in crate::gpu_runtime) fn w_f16_cap_elems(&self) -> usize {
        self.max_w_f16_elems.min(self.d_w_f16.bytes() / 2)
    }

    #[inline]
    pub(in crate::gpu_runtime) fn can_f16_gemm_w(&self, format: WeightFormat, n: usize, k: usize) -> bool {
        let cap = self.w_f16_cap_elems();
        if n * k <= cap {
            return true;
        }
        (n & 7) == 0 && 8 * k <= cap && weight_n_chunk_row_bytes(format, k).is_some()
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn gemm_f16_tn_f32_slices(
        &self,
        cb: &CublasHandle,
        w_dptr: u64,
        format: WeightFormat,
        n: usize,
        k: usize,
        slices: &[(u64, u64, usize)],
    ) -> Result<(), String> {
        let cap = self.w_f16_cap_elems();
        if n * k <= cap {
            self.dequant_weight_to_f16(w_dptr, format, n, k)?;
            for &(x_f16, y_f32, m_s) in slices {
                if m_s > 0 {
                    cb.gemm_f16_tn_f32(
                        self.d_w_f16.as_device_ptr(),
                        x_f16,
                        y_f32,
                        m_s,
                        n,
                        k,
                        &self.stream,
                    )?;
                }
            }
            return Ok(());
        }
        let row_bytes = weight_n_chunk_row_bytes(format, k).ok_or_else(|| {
            format!("weight format {:?} k={k} cannot N-split for split_w_f16", format)
        })?;
        let n_chunk = ((cap / k) & !7).max(8);
        assert!(
            (n & 7) == 0 && n_chunk * k <= cap,
            "split_w_f16 N-chunk invalid: n={n} k={k} n_chunk={n_chunk} cap={cap}"
        );
        let mut n0 = 0usize;
        while n0 < n {
            let n_sub = (n - n0).min(n_chunk);
            self.dequant_weight_to_f16(
                w_dptr + (n0 * row_bytes) as u64,
                format,
                n_sub,
                k,
            )?;
            for &(x_f16, y_f32, m_s) in slices {
                if m_s > 0 {
                    cb.gemm_strided_batched_f16_in(
                        CUBLAS_OP_T,
                        CUBLAS_OP_N,
                        n_sub,
                        m_s,
                        k,
                        1.0,
                        self.d_w_f16.as_device_ptr(),
                        k,
                        0,
                        x_f16,
                        k,
                        0,
                        0.0,
                        y_f32 + (n0 * 4) as u64,
                        CUDA_R_32F,
                        n,
                        0,
                        1,
                        &self.stream,
                    )?;
                }
            }
            n0 += n_sub;
        }
        Ok(())
    }

    pub(in crate::gpu_runtime) fn quantize_q8_chunk(
        &self,
        x_dptr: u64,
        k: usize,
        mc: usize,
        hi: bool,
    ) -> Result<(), String> {
        assert!(
            mc.saturating_mul(k).saturating_mul(2) <= self.d_q12.bytes(),
            "q8 quant scratch overflow: mc={mc} k={k} cap={}",
            self.d_q12.bytes()
        );
        let (mut px, mut pq12, mut pds4) = (
            x_dptr,
            self.d_q12.as_device_ptr(),
            self.d_ds4.as_device_ptr(),
        );
        let (mut k_i, mut m_i, mut hi_arg) = (k as i32, mc as i32, if hi { 1i32 } else { 0i32 });
        let grid_x = ((((k / 64) + 3) / 4) as u32).max(1);
        // SAFETY: x_dptr, d_q12, and d_ds4 cover mc rows of k elements (k divisible by 64).
        unsafe {
            let mut qp: [*mut c_void; 6] = [
                &mut px as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut hi_arg as *mut _ as *mut c_void,
            ];
            self.kernels.k_quant.launch(
                (grid_x, mc as u32, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut qp,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_gemv_q8_prepared(
        &self,
        w_dptr: u64,
        format: WeightFormat,
        n: usize,
        k: usize,
        y_dptr: u64,
        mc: usize,
        hi: bool,
    ) -> Result<(), String> {
        self.launch_gemv_q8_prepared_at(w_dptr, format, n, k, y_dptr, mc, hi, 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_gemv_q8_prepared_at(
        &self,
        w_dptr: u64,
        format: WeightFormat,
        n: usize,
        k: usize,
        y_dptr: u64,
        mc: usize,
        hi: bool,
        row_off: usize,
    ) -> Result<(), String> {
        if is_soa8_eligible(format, n, k) && mc >= 1 && mc <= 8 {
            return self.launch_gemv_soa8_prepared_at(
                w_dptr, format, n, k, y_dptr, mc, hi, row_off,
            );
        }
        let q12_byte_off = (row_off * k * 2) as u64;
        let ds4_byte_off = (row_off * (k / 64) * 16) as u64;
        let (mut pw, mut pq12, mut pds4, mut py) = (
            w_dptr,
            self.d_q12.as_device_ptr() + q12_byte_off,
            self.d_ds4.as_device_ptr() + ds4_byte_off,
            y_dptr,
        );
        let (mut n_i, mut k_i, mut m_i, mut hi_arg) = (
            n as i32,
            k as i32,
            mc as i32,
            if hi { 1i32 } else { 0i32 },
        );
        if format == WeightFormat::Q8Row {
            // SAFETY: weight, packed Q8 scratch, and y_dptr cover mc x n output for Q8Row GEMV.
            unsafe {
                let mut gp: [*mut c_void; 8] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut pq12 as *mut _ as *mut c_void,
                    &mut pds4 as *mut _ as *mut c_void,
                    &mut py as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut hi_arg as *mut _ as *mut c_void,
                ];
                self.kernels.k_q8row.launch(
                    (((n + 3) / 4) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut gp,
                )?;
            }
        } else {
            let use_4w = use_4w_sk_gemv(n, k);
            let (func, grid_x) = if use_4w {
                if mc >= 2 && n >= 2048 && (n & 3) == 0 {
                    let f = match format {
                        WeightFormat::S3K => &self.kernels.k_s3k_4w_r4,
                        WeightFormat::S4K => &self.kernels.k_s4k_4w_r4,
                        WeightFormat::S5K => &self.kernels.k_s5k_4w_r4,
                        WeightFormat::S6K => &self.kernels.k_s6k_4w_r4,
                        WeightFormat::S8K => &self.kernels.k_s8k_4w_r4,
                        other => return Err(format!("unsupported GPU linear format {:?}", other)),
                    };
                    (f, (n / 4) as u32)
                } else if mc >= 2 && n >= 512 && (n & 1) == 0 {
                    let f = match format {
                        WeightFormat::S3K => &self.kernels.k_s3k_4w_r2,
                        WeightFormat::S4K => &self.kernels.k_s4k_4w_r2,
                        WeightFormat::S5K => &self.kernels.k_s5k_4w_r2,
                        WeightFormat::S6K => &self.kernels.k_s6k_4w_r2,
                        WeightFormat::S8K => &self.kernels.k_s8k_4w_r2,
                        other => return Err(format!("unsupported GPU linear format {:?}", other)),
                    };
                    (f, (n / 2) as u32)
                } else {
                    let f = match format {
                        WeightFormat::S3K => &self.kernels.k_s3k_4w,
                        WeightFormat::S4K => &self.kernels.k_s4k_4w,
                        WeightFormat::S5K => &self.kernels.k_s5k_4w,
                        WeightFormat::S6K => &self.kernels.k_s6k_4w,
                        WeightFormat::S8K => &self.kernels.k_s8k_4w,
                        other => return Err(format!("unsupported GPU linear format {:?}", other)),
                    };
                    (f, n as u32)
                }
            } else if mc >= 2 && n >= 8192 && (n & 15) == 0 {
                let f = match format {
                    WeightFormat::S3K => &self.kernels.k_s3k_r4,
                    WeightFormat::S4K => &self.kernels.k_s4k_r4,
                    WeightFormat::S5K => &self.kernels.k_s5k_r4,
                    WeightFormat::S6K => &self.kernels.k_s6k_r4,
                    WeightFormat::S8K => &self.kernels.k_s8k_r4,
                    other => return Err(format!("unsupported GPU linear format {:?}", other)),
                };
                (f, (n / 16) as u32)
            } else if ((mc >= 2 && n >= 1024) || n >= 65536) && (n & 7) == 0 {
                let f = match format {
                    WeightFormat::S3K => &self.kernels.k_s3k_r2,
                    WeightFormat::S4K => &self.kernels.k_s4k_r2,
                    WeightFormat::S5K => &self.kernels.k_s5k_r2,
                    WeightFormat::S6K => &self.kernels.k_s6k_r2,
                    WeightFormat::S8K => &self.kernels.k_s8k_r2,
                    other => return Err(format!("unsupported GPU linear format {:?}", other)),
                };
                (f, (n / 8) as u32)
            } else {
                let f = match format {
                    WeightFormat::S3K => &self.kernels.k_s3k,
                    WeightFormat::S4K => &self.kernels.k_s4k,
                    WeightFormat::S5K => &self.kernels.k_s5k,
                    WeightFormat::S6K => &self.kernels.k_s6k,
                    WeightFormat::S8K => &self.kernels.k_s8k,
                    other => return Err(format!("unsupported GPU linear format {:?}", other)),
                };
                (f, ((n + 3) / 4) as u32)
            };
            // SAFETY: weight, packed Q8 scratch, and y_dptr cover mc x n output for S_K GEMV.
            unsafe {
                let mut gp: [*mut c_void; 8] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut pq12 as *mut _ as *mut c_void,
                    &mut pds4 as *mut _ as *mut c_void,
                    &mut py as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut hi_arg as *mut _ as *mut c_void,
                ];
                func.launch(
                    (grid_x, 1, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut gp,
                )?;
            }
        }
        Ok(())
    }

    pub(in crate::gpu_runtime) fn prepare_linear_input(
        &self,
        x_dptr: u64,
        m: usize,
        k: usize,
        hi: bool,
    ) -> Result<PreparedLinearInput, String> {
        if m >= 16 && self.cublas.is_some() {
            self.f32_to_f16_range(x_dptr, self.d_x_f16.as_device_ptr(), m * k)?;
            return Ok(PreparedLinearInput::CublasF16);
        }
        if m <= 8 {
            self.quantize_q8_chunk(x_dptr, k, m, hi)?;
            return Ok(PreparedLinearInput::Q8G64);
        }
        Ok(PreparedLinearInput::Raw)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn linear_prepared_raw(
        &self,
        prep: PreparedLinearInput,
        w_dptr: u64,
        format: WeightFormat,
        n: usize,
        k: usize,
        x_dptr: u64,
        y_dptr: u64,
        m: usize,
        hi: bool,
    ) -> Result<(), String> {
        if prep == PreparedLinearInput::CublasF16
            && m >= 16
            && self.can_f16_gemm_w(format, n, k)
            && y_dptr != self.d_w_f16.as_device_ptr()
        {
            if let Some(ref cb) = self.cublas {
                return self.gemm_f16_tn_f32_slices(
                    cb,
                    w_dptr,
                    format,
                    n,
                    k,
                    &[(self.d_x_f16.as_device_ptr(), y_dptr, m)],
                );
            }
        }
        if prep == PreparedLinearInput::Q8G64 && m <= 8 && format != WeightFormat::F32 {
            return self.launch_gemv_q8_prepared(w_dptr, format, n, k, y_dptr, m, hi);
        }
        self.quantize_and_linear_raw(w_dptr, format, n, k, x_dptr, y_dptr, m, hi)
    }

    #[inline]
    pub(in crate::gpu_runtime) fn trunk_linear_prepared_t(
        &self,
        prep: PreparedLinearInput,
        t: &TrunkDevTensor,
        x_dptr: u64,
        y_dptr: u64,
        m: usize,
        hi: bool,
    ) -> Result<(), String> {
        self.linear_prepared_raw(prep, t.dev_ptr, t.format, t.n, t.k, x_dptr, y_dptr, m, hi)
    }

    #[inline]
    pub(in crate::gpu_runtime) fn desc_linear_prepared_t(
        &self,
        prep: PreparedLinearInput,
        t: &DevTensorDesc,
        x_dptr: u64,
        y_dptr: u64,
        m: usize,
        hi: bool,
    ) -> Result<(), String> {
        self.linear_prepared_raw(prep, t.dev_ptr, t.format, t.n, t.k, x_dptr, y_dptr, m, hi)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn quantize_and_linear_raw(
        &self,
        w_dptr: u64,
        format: WeightFormat,
        n: usize,
        k: usize,
        x_dptr: u64,
        y_dptr: u64,
        m: usize,
        hi: bool,
    ) -> Result<(), String> {
        if m >= 16 && self.can_f16_gemm_w(format, n, k) && y_dptr != self.d_w_f16.as_device_ptr() {
            if let Some(ref cb) = self.cublas {
                self.f32_to_f16_range(x_dptr, self.d_x_f16.as_device_ptr(), m * k)?;
                return self.gemm_f16_tn_f32_slices(
                    cb,
                    w_dptr,
                    format,
                    n,
                    k,
                    &[(self.d_x_f16.as_device_ptr(), y_dptr, m)],
                );
            }
        }

        if format == WeightFormat::F32 {
            let use_4w = use_4w_f32_gemv(n, k);
            let mut m0 = 0usize;
            while m0 < m {
                let mc = (m - m0).min(8);
                let (f32_fn, grid_x) = if use_4w && mc >= 2 && n >= 256 && (n & 1) == 0 {
                    (&self.kernels.k_f32_row_4w_r2, (n / 2) as u32)
                } else if use_4w {
                    (&self.kernels.k_f32_row_4w, n as u32)
                } else {
                    (&self.kernels.k_f32_row, ((n + 3) / 4) as u32)
                };
                let xp = x_dptr + (m0 * k * 4) as u64;
                let yp = y_dptr + (m0 * n * 4) as u64;
                let (mut pw, mut px, mut py) = (w_dptr, xp, yp);
                let (mut n_i, mut k_i, mut m_i) = (n as i32, k as i32, mc as i32);
                // SAFETY: w_dptr, xp, and yp cover mc rows for F32 GEMV within allocated device memory.
                unsafe {
                    let mut gp: [*mut c_void; 6] = [
                        &mut pw as *mut _ as *mut c_void,
                        &mut px as *mut _ as *mut c_void,
                        &mut py as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                    ];
                    f32_fn.launch(
                        (grid_x, 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut gp,
                    )?;
                }
                m0 += mc;
            }
            return Ok(());
        }

        let mut m0 = 0usize;
        while m0 < m {
            let mc = (m - m0).min(8);
            let xp = x_dptr + (m0 * k * 4) as u64;
            let yp = y_dptr + (m0 * n * 4) as u64;
            self.quantize_q8_chunk(xp, k, mc, hi)?;
            self.launch_gemv_q8_prepared(w_dptr, format, n, k, yp, mc, hi)?;
            m0 += mc;
        }
        Ok(())
    }

    #[inline]
    pub(in crate::gpu_runtime) fn trunk_linear_t(
        &self,
        t: &TrunkDevTensor,
        x_dptr: u64,
        y_dptr: u64,
        m: usize,
        hi: bool,
    ) -> Result<(), String> {
        self.quantize_and_linear_raw(t.dev_ptr, t.format, t.n, t.k, x_dptr, y_dptr, m, hi)
    }

    #[inline]
    pub(in crate::gpu_runtime) fn desc_linear_t(
        &self,
        t: &DevTensorDesc,
        x_dptr: u64,
        y_dptr: u64,
        m: usize,
        hi: bool,
    ) -> Result<(), String> {
        self.quantize_and_linear_raw(t.dev_ptr, t.format, t.n, t.k, x_dptr, y_dptr, m, hi)
    }

    pub(in crate::gpu_runtime) fn launch_hc_pre_t(
        &self,
        hc: &HcTriple,
        x_dptr: u64,
        nout: usize,
        m: usize,
    ) -> Result<(), String> {
        self.launch_hc_pre_slice(hc, x_dptr, nout, 0, m)
    }

    pub(in crate::gpu_runtime) fn launch_hc_pre_slice(
        &self,
        hc: &HcTriple,
        x_base_dptr: u64,
        nout: usize,
        sub0: usize,
        sub_m: usize,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let px_off = (sub0 * cfg.hc_mult * cfg.hidden * 4) as u64;
        let (mut px, mut pfn, mut psc, mut pbs, mut pnw) = (
            x_base_dptr + px_off,
            hc.fn_ptr,
            hc.scale_ptr,
            hc.base_ptr,
            hc.norm_ptr,
        );
        let (mut pcur, mut ppost) = (
            self.d_cur.as_device_ptr() + (sub0 * cfg.hidden * 4) as u64,
            self.d_post.as_device_ptr() + (sub0 * cfg.hc_mult * 4) as u64,
        );
        let (mut hid_i, mut nout_i) = (cfg.hidden as i32, nout as i32);
        let (mut re, mut he, mut hm) = (cfg.rms_eps, cfg.hc_eps, cfg.hc_mag);
        if sub_m <= MAX_LOGIT_ROWS && cfg.hidden == 3072 && (nout == 4 || nout == 8) {
            let (want_splits, cap_m) = if sub_m <= 8 {
                (24usize, 8usize)
            } else {
                (HC_PRE_SPLITS, MAX_LOGIT_ROWS)
            };
            let max_splits = self.d_hc_partials.bytes() / (cap_m * 9 * 4);
            let splits = want_splits.min(max_splits).max(1);
            let mut ppart = self.d_hc_partials.as_device_ptr();
            let mut splits_i = splits as i32;
            // SAFETY: HC weight pointers, d_hc_partials, and sub0..sub0+sub_m slices stay within allocated device buffers.
            unsafe {
                let mut a_dot: [*mut c_void; 6] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pfn as *mut _ as *mut c_void,
                    &mut ppart as *mut _ as *mut c_void,
                    &mut hid_i as *mut _ as *mut c_void,
                    &mut nout_i as *mut _ as *mut c_void,
                    &mut splits_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_hc_pre_dot_split.launch(
                    (splits as u32, sub_m as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a_dot,
                )?;
                let mut a_fin: [*mut c_void; 13] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut ppart as *mut _ as *mut c_void,
                    &mut psc as *mut _ as *mut c_void,
                    &mut pbs as *mut _ as *mut c_void,
                    &mut pnw as *mut _ as *mut c_void,
                    &mut pcur as *mut _ as *mut c_void,
                    &mut ppost as *mut _ as *mut c_void,
                    &mut hid_i as *mut _ as *mut c_void,
                    &mut nout_i as *mut _ as *mut c_void,
                    &mut splits_i as *mut _ as *mut c_void,
                    &mut re as *mut _ as *mut c_void,
                    &mut he as *mut _ as *mut c_void,
                    &mut hm as *mut _ as *mut c_void,
                ];
                self.kernels.k_hc_pre_finish.launch(
                    (sub_m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a_fin,
                )?;
            }
            return Ok(());
        }
        // SAFETY: HC weight pointers and sub0..sub0+sub_m slices stay within allocated device buffers.
        unsafe {
            let mut args: [*mut c_void; 12] = [
                &mut px as *mut _ as *mut c_void,
                &mut pfn as *mut _ as *mut c_void,
                &mut psc as *mut _ as *mut c_void,
                &mut pbs as *mut _ as *mut c_void,
                &mut pnw as *mut _ as *mut c_void,
                &mut pcur as *mut _ as *mut c_void,
                &mut ppost as *mut _ as *mut c_void,
                &mut hid_i as *mut _ as *mut c_void,
                &mut nout_i as *mut _ as *mut c_void,
                &mut re as *mut _ as *mut c_void,
                &mut he as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.kernels.k_hc_pre.launch(
                (sub_m as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut args,
            )?;
        }
        Ok(())
    }

    pub(in crate::gpu_runtime) fn launch_hc_post_slice(
        &self,
        a_dptr: u64,
        b_dptr_opt: u64,
        norm_ptr: u64,
        sub0: usize,
        sub_m: usize,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let (mut pa, mut pb, mut pnw, mut px, mut ppost) = (
            a_dptr,
            b_dptr_opt,
            norm_ptr,
            self.d_x.as_device_ptr() + (sub0 * cfg.hc_mult * cfg.hidden * 4) as u64,
            self.d_post.as_device_ptr() + (sub0 * cfg.hc_mult * 4) as u64,
        );
        let (mut hid_i, mut re) = (cfg.hidden as i32, cfg.rms_eps);
        // SAFETY: HC post-residual pointers and sub_m slices stay within allocated device buffers.
        unsafe {
            let mut args: [*mut c_void; 7] = [
                &mut pa as *mut _ as *mut c_void,
                &mut pb as *mut _ as *mut c_void,
                &mut pnw as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut ppost as *mut _ as *mut c_void,
                &mut hid_i as *mut _ as *mut c_void,
                &mut re as *mut _ as *mut c_void,
            ];
            self.kernels.k_hc_post.launch(
                (sub_m as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut args,
            )?;
        }
        Ok(())
    }

    pub(in crate::gpu_runtime) fn launch_embed(&self, m: usize) -> Result<(), String> {
        let cfg = self.cfg();
        let (mut pw, mut pid, mut px) = (
            self.head.embed_ptr,
            self.d_ids.as_device_ptr(),
            self.d_x.as_device_ptr(),
        );
        let (mut m_i, mut hid_i) = (m as i32, cfg.hidden as i32);
        // SAFETY: embed_ptr, d_ids, and d_x hold m tokens within pre-allocated buffers.
        unsafe {
            let mut args: [*mut c_void; 5] = [
                &mut pw as *mut _ as *mut c_void,
                &mut pid as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut hid_i as *mut _ as *mut c_void,
            ];
            self.kernels
                .k_embed
                .launch((m as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut args)
        }
    }

    pub(in crate::gpu_runtime) fn launch_engram_gpu(&self, il: usize, m: usize, hi: bool) -> Result<(), String> {
        self.launch_engram_gpu_slice(il, 0, m, hi)
    }

    pub(in crate::gpu_runtime) fn launch_engram_gpu_slice(
        &self,
        il: usize,
        sub0: usize,
        sub_m: usize,
        hi: bool,
    ) -> Result<(), String> {
        let eh = self.engram_handles[il]
            .as_ref()
            .ok_or_else(|| format!("missing engram handles for layer {il}"))?;
        let ec = &eh.consts;
        let cfg = self.cfg();
        let (mut pr, mut pl, mut pv, mut pe) = (
            self.d_eng_raw.as_device_ptr(),
            ec.d_lnw.as_device_ptr(),
            self.d_eng_valid.as_device_ptr(),
            self.d_eng_er.as_device_ptr(),
        );
        let mut m_i = sub_m as i32;
        // SAFETY: engram raw/valid/norm/er buffers hold at least sub_m tokens within ATTN_SUBCHUNK.
        unsafe {
            let mut a: [*mut c_void; 5] = [
                &mut pr as *mut _ as *mut c_void,
                &mut pl as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void,
                &mut pe as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_engram_rows.launch(
                (sub_m as u32, 1, 1),
                (512, 1, 1),
                0,
                &self.stream,
                &mut a,
            )?;
        }
        let prep_eng = self.prepare_linear_input(
            self.d_eng_er.as_device_ptr(),
            sub_m,
            eh.value_proj.k,
            hi,
        )?;
        for j in 0..4 {
            self.trunk_linear_prepared_t(
                prep_eng,
                &eh.key_projs[j],
                self.d_eng_er.as_device_ptr(),
                self.d_qa.as_device_ptr() + (j * sub_m * cfg.hidden * 4) as u64,
                sub_m,
                hi,
            )?;
        }
        self.trunk_linear_prepared_t(
            prep_eng,
            &eh.value_proj,
            self.d_eng_er.as_device_ptr(),
            self.d_qa.as_device_ptr() + (4 * sub_m * cfg.hidden * 4) as u64,
            sub_m,
            hi,
        )?;
        let (mut px, mut pkv, mut pkvb, mut peg, mut ppg, mut phcs) = (
            self.d_x.as_device_ptr() + (sub0 * cfg.hc_mult * cfg.hidden * 4) as u64,
            self.d_qa.as_device_ptr(),
            ec.d_kvb.as_device_ptr(),
            ec.d_egate.as_device_ptr(),
            ec.d_pre_gamma.as_device_ptr(),
            ec.d_hcs.as_device_ptr(),
        );
        let mut hid_i = cfg.hidden as i32;
        // SAFETY: d_x slice and engram KV/gate constants stay within allocated device buffers.
        unsafe {
            let mut a: [*mut c_void; 9] = [
                &mut px as *mut _ as *mut c_void,
                &mut pkv as *mut _ as *mut c_void,
                &mut pkvb as *mut _ as *mut c_void,
                &mut peg as *mut _ as *mut c_void,
                &mut ppg as *mut _ as *mut c_void,
                &mut phcs as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut hid_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_engram_apply.launch(
                (sub_m as u32, 4, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }
}
