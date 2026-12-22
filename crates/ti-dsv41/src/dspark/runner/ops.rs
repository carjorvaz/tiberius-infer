use std::ffi::c_void;
use ti_cuda::{CudaGraphExec, CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_32F};
use ti_format::gguf::GgmlType;
use crate::kv::{DSV41_HEAD_DIM, DSV41_MAX_SPEC_M};
use super::super::config::{div_ceil, DSPARK_HISTORY_RING_SLOTS, DSPARK_MAIN_HIDDEN_DIM};
use super::super::weights::DsparkDevTensor;
use super::super::q2k_kernels::BLOCK_Q8_1_BYTES;
use super::{Dspark1017Runner, DsparkGraphs};

impl Dspark1017Runner {
    pub(super) fn rms_norm(&self, x_dev: u64, w_dev: u64, y_dev: u64, rows: usize, dim: usize) -> Result<(), String> {
        let mut x = x_dev;
        let mut w = w_dev;
        let mut y = y_dev;
        let mut r_i = rows as i32;
        let mut d_i = dim as i32;
        let mut eps = self.model.cfg.rms_eps;
        let threads = if dim <= 512 { 128u32 } else { 256u32 };
        // SAFETY: device pointers and scalar arguments match k_rms_norm_f32 ABI.
        unsafe {
            self.kernels.rms_norm_f32.launch(
                (rows as u32, 1, 1),
                (threads, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut w as *mut _ as *mut c_void,
                    &mut y as *mut _ as *mut c_void,
                    &mut r_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ],
            )
        }
    }

    fn quantize_q8_1(&self, x_dev: u64, q8_dev: u64, rows: usize, k: usize) -> Result<(), String> {
        let mut x = x_dev;
        let mut q8 = q8_dev;
        let mut r_i = rows as i32;
        let mut k_i = k as i32;
        let total_blks = rows * (k >> 5);
        // SAFETY: x_dev and q8_dev cover rows * k elements and match k_quantize_q8_1 ABI.
        unsafe {
            self.kernels.quantize_q8_1.launch(
                (div_ceil(total_blks, 4), 1, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut q8 as *mut _ as *mut c_void,
                    &mut r_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_hc_pre_rms_norm_q8_1(
        &self,
        x_dev: u64,
        pre_dev: u64,
        w_dev: u64,
        y_f32_dev: u64,
        y_q8_1_dev: u64,
        nt: usize,
        dim: usize,
        take0: bool,
    ) -> Result<(), String> {
        let mut x = x_dev;
        let mut pre = pre_dev;
        let mut w = w_dev;
        let mut yf = y_f32_dev;
        let mut yq = y_q8_1_dev;
        let mut nt_i = nt as i32;
        let mut d_i = dim as i32;
        let mut eps = self.model.cfg.rms_eps;
        let mut t0 = if take0 { 1i32 } else { 0i32 };
        // SAFETY: device pointers and dimensions match k_hc_pre_rms_norm_q8_1 ABI.
        unsafe {
            self.kernels.hc_pre_rms_norm_q8_1.launch(
                (nt as u32, 1, 1),
                (512, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut pre as *mut _ as *mut c_void,
                    &mut w as *mut _ as *mut c_void,
                    &mut yf as *mut _ as *mut c_void,
                    &mut yq as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut t0 as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_rms_norm_q8_1(
        &self,
        x_dev: u64,
        w_dev: u64,
        y_f32_dev: u64,
        y_q8_1_dev: u64,
        rows: usize,
        dim: usize,
    ) -> Result<(), String> {
        let mut x = x_dev;
        let mut w = w_dev;
        let mut yf = y_f32_dev;
        let mut yq = y_q8_1_dev;
        let mut r_i = rows as i32;
        let mut d_i = dim as i32;
        let mut eps = self.model.cfg.rms_eps;
        // SAFETY: device pointers and dimensions match k_rms_norm_q8_1 ABI.
        unsafe {
            self.kernels.rms_norm_q8_1.launch(
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut w as *mut _ as *mut c_void,
                    &mut yf as *mut _ as *mut c_void,
                    &mut yq as *mut _ as *mut c_void,
                    &mut r_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ],
            )
        }
    }

    fn launch_rope_to_q8_1(
        &self,
        x_dev: u64,
        q8_out_dev: u64,
        nt: usize,
        n_heads: usize,
        sin_sign: f32,
    ) -> Result<(), String> {
        let hd = DSV41_HEAD_DIM;
        let n_rot = self.model.cfg.n_rot;
        let n_nope = hd - n_rot;
        let mut x = x_dev;
        let mut pos = self.dev_pos.as_device_ptr();
        let mut q8 = q8_out_dev;
        let mut nt_i = nt as i32;
        let mut nh_i = n_heads as i32;
        let mut hd_i = hd as i32;
        let mut nn_i = n_nope as i32;
        let mut nr_i = n_rot as i32;
        let mut fb = self.model.cfg.rope_freq_base;
        let mut fs = 1.0f32;
        let mut ef = 0.0f32;
        let mut af = 1.0f32;
        let mut co = 0i32;
        let mut bf = 0.0f32;
        let mut bs = 0.0f32;
        let mut ss = sin_sign;
        let total_blks = nt * n_heads * (hd >> 5);
        // SAFETY: device pointers and rope parameters match k_rope_dsv41_to_q8_1 ABI.
        unsafe {
            self.kernels.rope_dsv41_to_q8_1.launch(
                (div_ceil(total_blks, 4), 1, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut pos as *mut _ as *mut c_void,
                    &mut q8 as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut nn_i as *mut _ as *mut c_void,
                    &mut nr_i as *mut _ as *mut c_void,
                    &mut fb as *mut _ as *mut c_void,
                    &mut fs as *mut _ as *mut c_void,
                    &mut ef as *mut _ as *mut c_void,
                    &mut af as *mut _ as *mut c_void,
                    &mut co as *mut _ as *mut c_void,
                    &mut bf as *mut _ as *mut c_void,
                    &mut bs as *mut _ as *mut c_void,
                    &mut ss as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_hc_post_inplace_pre_rms_norm_q8_1(
        &self,
        cur_dev: u64,
        post_dev: u64,
        comb_dev: u64,
        pre_attn_dev: u64,
        norm_w_dev: u64,
        y_f32_dev: u64,
        y_q8_1_dev: u64,
        nt: usize,
        dim: usize,
    ) -> Result<(), String> {
        let mut cur = cur_dev;
        let mut res = self.inp_buf.as_device_ptr();
        let mut post = post_dev;
        let mut comb = comb_dev;
        let mut pre = pre_attn_dev;
        let mut nw = norm_w_dev;
        let mut yf = y_f32_dev;
        let mut yq = y_q8_1_dev;
        let mut nt_i = nt as i32;
        let mut d_i = dim as i32;
        let mut eps = self.model.cfg.rms_eps;
        // SAFETY: device pointers and dimensions match k_hc_post_inplace_pre_rms_norm_q8_1 ABI.
        unsafe {
            self.kernels.hc_post_inplace_pre_rms_norm_q8_1.launch(
                (nt as u32, 1, 1),
                (512, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut cur as *mut _ as *mut c_void,
                    &mut res as *mut _ as *mut c_void,
                    &mut post as *mut _ as *mut c_void,
                    &mut comb as *mut _ as *mut c_void,
                    &mut pre as *mut _ as *mut c_void,
                    &mut nw as *mut _ as *mut c_void,
                    &mut yf as *mut _ as *mut c_void,
                    &mut yq as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn matmul_dev(
        &self,
        w_ptr: u64,
        w_ty: GgmlType,
        is_q8_0_soa: bool,
        x_f32_dev: u64,
        x_q8_dev: u64,
        y_dev: u64,
        m: usize,
        n: usize,
        k: usize,
        x_q8_already_ready: bool,
    ) -> Result<(), String> {
        let mut wp = w_ptr;
        let mut yp = y_dev;
        let mut m_i = m as i32;
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        match w_ty {
            GgmlType::Q8_0 => {
                if !x_q8_already_ready {
                    self.quantize_q8_1(x_f32_dev, x_q8_dev, m, k)?;
                }
                let mut xq = x_q8_dev;
                // SAFETY: device pointers and (m, n, k) match Q8_0 GEMV kernel ABI.
                unsafe {
                    if is_q8_0_soa {
                        if m == 1 {
                            if n <= 2048 {
                                self.kernels.gemv_q8_0_soa_q8_1_m1_sk2.launch(
                                    (div_ceil(n, 2), 1, 1),
                                    (128, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut [
                                        &mut wp as *mut _ as *mut c_void,
                                        &mut xq as *mut _ as *mut c_void,
                                        &mut yp as *mut _ as *mut c_void,
                                        &mut n_i as *mut _ as *mut c_void,
                                        &mut k_i as *mut _ as *mut c_void,
                                    ],
                                )
                            } else {
                                self.kernels.gemv_q8_0_soa_q8_1_m1_2rows.launch(
                                    (div_ceil(n, 8), 1, 1),
                                    (128, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut [
                                        &mut wp as *mut _ as *mut c_void,
                                        &mut xq as *mut _ as *mut c_void,
                                        &mut yp as *mut _ as *mut c_void,
                                        &mut n_i as *mut _ as *mut c_void,
                                        &mut k_i as *mut _ as *mut c_void,
                                    ],
                                )
                            }
                        } else if (2..=5).contains(&m) && n >= 2048 {
                            self.kernels.gemv_q8_0_soa_q8_1_mt_2rows.launch(
                                (div_ceil(n, 8), 1, 1),
                                (128, 1, 1),
                                0,
                                &self.stream,
                                &mut [
                                    &mut wp as *mut _ as *mut c_void,
                                    &mut xq as *mut _ as *mut c_void,
                                    &mut yp as *mut _ as *mut c_void,
                                    &mut m_i as *mut _ as *mut c_void,
                                    &mut n_i as *mut _ as *mut c_void,
                                    &mut k_i as *mut _ as *mut c_void,
                                ],
                            )
                        } else {
                            self.kernels.gemv_q8_0_soa_q8_1_mt.launch(
                                (div_ceil(n, 4), 1, 1),
                                (128, 1, 1),
                                0,
                                &self.stream,
                                &mut [
                                    &mut wp as *mut _ as *mut c_void,
                                    &mut xq as *mut _ as *mut c_void,
                                    &mut yp as *mut _ as *mut c_void,
                                    &mut m_i as *mut _ as *mut c_void,
                                    &mut n_i as *mut _ as *mut c_void,
                                    &mut k_i as *mut _ as *mut c_void,
                                ],
                            )
                        }
                    } else if n <= 2048 {
                        self.kernels.gemv_q8_0_q8_1_splitk.launch(
                            (n as u32, 1, 1),
                            (128, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut xq as *mut _ as *mut c_void,
                                &mut yp as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )
                    } else {
                        self.kernels.gemv_q8_0_q8_1.launch(
                            (div_ceil(n, 4), 1, 1),
                            (128, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut xq as *mut _ as *mut c_void,
                                &mut yp as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )
                    }
                }
            }
            GgmlType::Q5_K => {
                if !x_q8_already_ready {
                    self.quantize_q8_1(x_f32_dev, x_q8_dev, m, k)?;
                }
                let mut xq = x_q8_dev;
                // SAFETY: device pointers and (m, n, k) match Q5_K GEMV kernel ABI.
                unsafe {
                    if (2..=5).contains(&m) && n >= 2048 {
                        self.kernels.gemv_q5_k_q8_1_mt_2rows.launch(
                            (div_ceil(n, 8), 1, 1),
                            (128, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut xq as *mut _ as *mut c_void,
                                &mut yp as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )
                    } else {
                        self.kernels.gemv_q5_k_q8_1.launch(
                            (div_ceil(n, 4), 1, 1),
                            (128, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut xq as *mut _ as *mut c_void,
                                &mut yp as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )
                    }
                }
            }
            GgmlType::Q6_K => {
                if !x_q8_already_ready {
                    self.quantize_q8_1(x_f32_dev, x_q8_dev, m, k)?;
                }
                let mut xq = x_q8_dev;
                // SAFETY: device pointers and (m, n, k) match Q6_K GEMV kernel ABI.
                unsafe {
                    if m == 1 {
                        if n <= 2048 {
                            self.kernels.gemv_q6_k_q8_1_m1_splitk.launch(
                                (n as u32, 1, 1),
                                (128, 1, 1),
                                0,
                                &self.stream,
                                &mut [
                                    &mut wp as *mut _ as *mut c_void,
                                    &mut xq as *mut _ as *mut c_void,
                                    &mut yp as *mut _ as *mut c_void,
                                    &mut n_i as *mut _ as *mut c_void,
                                    &mut k_i as *mut _ as *mut c_void,
                                ],
                            )
                        } else {
                            self.kernels.gemv_q6_k_q8_1_m1.launch(
                                (div_ceil(n, 16), 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut [
                                    &mut wp as *mut _ as *mut c_void,
                                    &mut xq as *mut _ as *mut c_void,
                                    &mut yp as *mut _ as *mut c_void,
                                    &mut n_i as *mut _ as *mut c_void,
                                    &mut k_i as *mut _ as *mut c_void,
                                ],
                            )
                        }
                    } else if (2..=8).contains(&m) && (k & 255) == 0 {
                        self.kernels.gemv_q6_k_q8_1_mt_2rows.launch(
                            (div_ceil(n, 8), 1, 1),
                            (128, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut xq as *mut _ as *mut c_void,
                                &mut yp as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )
                    } else {
                        self.kernels.gemv_q6_k_q8_1.launch(
                            (div_ceil(n, 8), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut xq as *mut _ as *mut c_void,
                                &mut yp as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )
                    }
                }
            }
            GgmlType::F32 => {
                let mut xp = x_f32_dev;
                // SAFETY: device pointers and (m, n, k) match k_gemv_f32_f32 ABI.
                unsafe {
                    self.kernels.gemv_f32_f32.launch(
                        (n as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xp as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                }
            }
            GgmlType::BF16 => {
                if m == 1 && (k & 7) == 0 {
                    self.matmul_bf16_m1_add(w_ptr, x_f32_dev, y_dev, n, k, false)
                } else {
                    let mut xp = x_f32_dev;
                    // SAFETY: device pointers and (m, n, k) match BF16 GEMV kernel ABI.
                    unsafe {
                        if m <= 8 && (k & 7) == 0 {
                            self.kernels.gemv_bf16_f32_vec.launch(
                                (div_ceil(n, 2), 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut [
                                    &mut wp as *mut _ as *mut c_void,
                                    &mut xp as *mut _ as *mut c_void,
                                    &mut yp as *mut _ as *mut c_void,
                                    &mut m_i as *mut _ as *mut c_void,
                                    &mut n_i as *mut _ as *mut c_void,
                                    &mut k_i as *mut _ as *mut c_void,
                                ],
                            )
                        } else {
                            self.kernels.gemv_bf16_f32.launch(
                                (div_ceil(n, 4), m as u32, 1),
                                (128, 1, 1),
                                0,
                                &self.stream,
                                &mut [
                                    &mut wp as *mut _ as *mut c_void,
                                    &mut xp as *mut _ as *mut c_void,
                                    &mut yp as *mut _ as *mut c_void,
                                    &mut m_i as *mut _ as *mut c_void,
                                    &mut n_i as *mut _ as *mut c_void,
                                    &mut k_i as *mut _ as *mut c_void,
                                ],
                            )
                        }
                    }
                }
            }
            GgmlType::F16 => {
                let x_elems = m.saturating_mul(k);
                let x_bytes = x_elems.saturating_mul(2);
                if x_bytes > self.grp_x_f16.bytes() {
                    return Err(format!(
                        "DSpark matmul_dev F16 input {x_bytes} B > grp_x_f16 {} B",
                        self.grp_x_f16.bytes()
                    ));
                }
                let mut src_f = x_f32_dev;
                let mut dst_h = self.grp_x_f16.as_device_ptr();
                let mut n_i = x_elems as i32;
                // SAFETY: x_f32_dev holds m * k f32s and grp_x_f16 holds >= x_bytes f16s.
                unsafe {
                    self.kernels.f32_to_f16.launch(
                        (div_ceil((x_elems + 3) / 4, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut src_f as *mut _ as *mut c_void,
                            &mut dst_h as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
                self.cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    n,
                    m,
                    k,
                    1.0,
                    wp,
                    k,
                    0,
                    self.grp_x_f16.as_device_ptr(),
                    k,
                    0,
                    0.0,
                    yp,
                    CUDA_R_32F,
                    n,
                    0,
                    1,
                    &self.stream,
                )
            }
            other => Err(format!("DSpark matmul_dev unsupported dtype {other:?}")),
        }
    }

    pub(super) fn matmul_bf16_m1_add(
        &self,
        w_ptr: u64,
        x_f32_dev: u64,
        y_dev: u64,
        n: usize,
        k: usize,
        add_to_y: bool,
    ) -> Result<(), String> {
        let mut wp = w_ptr;
        let mut xp = x_f32_dev;
        let mut yp = y_dev;
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let mut add_i = i32::from(add_to_y);
        // SAFETY: device pointers and (n, k, add_to_y) match k_gemv_bf16_f32_m1_add ABI.
        unsafe {
            self.kernels.gemv_bf16_f32_m1_add.launch(
                (div_ceil(n, 8), 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut wp as *mut _ as *mut c_void,
                    &mut xp as *mut _ as *mut c_void,
                    &mut yp as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut add_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    fn apply_rope(&self, x_dev: u64, nt: usize, n_heads: usize, sin_sign: f32) -> Result<(), String> {
        self.apply_rope_at(x_dev, self.dev_pos.as_device_ptr(), nt, n_heads, sin_sign)
    }

    pub(super) fn apply_rope_at(
        &self,
        x_dev: u64,
        pos_dev: u64,
        nt: usize,
        n_heads: usize,
        sin_sign: f32,
    ) -> Result<(), String> {
        let hd = DSV41_HEAD_DIM;
        let n_rot = self.model.cfg.n_rot;
        let n_nope = hd - n_rot;
        let mut x = x_dev;
        let mut pos = pos_dev;
        let mut nt_i = nt as i32;
        let mut nh_i = n_heads as i32;
        let mut hd_i = hd as i32;
        let mut nn_i = n_nope as i32;
        let mut nr_i = n_rot as i32;
        let mut fb = self.model.cfg.rope_freq_base;
        let mut fs = 1.0f32;
        let mut ef = 0.0f32;
        let mut af = 1.0f32;
        let mut co = 0i32;
        let mut bf = 0.0f32;
        let mut bs = 0.0f32;
        let mut ss = sin_sign;
        // SAFETY: device pointers and rope parameters match k_rope_dsv41 ABI.
        unsafe {
            self.kernels.rope_dsv41.launch(
                (n_heads as u32, nt as u32, 1),
                (32, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut pos as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut nn_i as *mut _ as *mut c_void,
                    &mut nr_i as *mut _ as *mut c_void,
                    &mut fb as *mut _ as *mut c_void,
                    &mut fs as *mut _ as *mut c_void,
                    &mut ef as *mut _ as *mut c_void,
                    &mut af as *mut _ as *mut c_void,
                    &mut co as *mut _ as *mut c_void,
                    &mut bf as *mut _ as *mut c_void,
                    &mut bs as *mut _ as *mut c_void,
                    &mut ss as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_mixes(
        &self,
        fn_t: DsparkDevTensor,
        scale_t: DsparkDevTensor,
        base_t: DsparkDevTensor,
        pre_out: u64,
        post_out: u64,
        comb_out: u64,
        nt: usize,
    ) -> Result<(), String> {
        let hc_dim = self.model.cfg.hc_mult * self.model.cfg.n_embd;
        let splits = 8usize;
        let mut wp = self.model.weight_bufs[fn_t.buf_idx].as_device_ptr();
        let mut xp = self.inp_buf.as_device_ptr();
        let mut pp = self.hc_partials.as_device_ptr();
        let mut m_i = nt as i32;
        let mut n_i = 24i32;
        let mut k_i = hc_dim as i32;
        // SAFETY: device pointers and dimensions match k_gemv_f32_f32_splitk_rmsnorm_mt ABI.
        unsafe {
            self.kernels.gemv_f32_f32_splitk_rmsnorm_mt.launch(
                (24, splits as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut wp as *mut _ as *mut c_void,
                    &mut xp as *mut _ as *mut c_void,
                    &mut pp as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                ],
            )?;
        }
        let mut scale = self.model.weight_bufs[scale_t.buf_idx].as_device_ptr();
        let mut base = self.model.weight_bufs[base_t.buf_idx].as_device_ptr();
        let mut pre = pre_out;
        let mut post = post_out;
        let mut comb = comb_out;
        let mut sp_i = splits as i32;
        let mut rms_eps = self.model.cfg.rms_eps;
        let mut iters = self.model.cfg.hc_sinkhorn_iters as i32;
        let mut hc_eps = self.model.cfg.hc_eps;
        // SAFETY: device pointers and Sinkhorn parameters match k_reduce_splitk_rmsnorm_hc_mix_mt ABI.
        unsafe {
            self.kernels.reduce_splitk_rmsnorm_hc_mix_mt.launch(
                (nt as u32, 1, 1),
                (32, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut pp as *mut _ as *mut c_void,
                    &mut scale as *mut _ as *mut c_void,
                    &mut base as *mut _ as *mut c_void,
                    &mut pre as *mut _ as *mut c_void,
                    &mut post as *mut _ as *mut c_void,
                    &mut comb as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut sp_i as *mut _ as *mut c_void,
                    &mut rms_eps as *mut _ as *mut c_void,
                    &mut iters as *mut _ as *mut c_void,
                    &mut hc_eps as *mut _ as *mut c_void,
                ],
            )
        }
    }

    fn hc_post_inplace(&self, cur_dev: u64, post_dev: u64, comb_dev: u64, nt: usize) -> Result<(), String> {
        let d = self.model.cfg.n_embd;
        let mut cur = cur_dev;
        let mut res = self.inp_buf.as_device_ptr();
        let mut post = post_dev;
        let mut comb = comb_dev;
        let mut nt_i = nt as i32;
        let mut d_i = d as i32;
        // SAFETY: device pointers and dimensions match k_hc_post_inplace ABI.
        unsafe {
            self.kernels.hc_post_inplace.launch(
                (div_ceil(nt * (d / 4), 256), 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut cur as *mut _ as *mut c_void,
                    &mut res as *mut _ as *mut c_void,
                    &mut post as *mut _ as *mut c_void,
                    &mut comb as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub(super) fn launch_pre_attn_layer(&self, il: usize, with_hc_init: bool) -> Result<(), String> {
        let b = self.model.cfg.block_size;
        let d = self.model.cfg.n_embd;
        let hc = self.model.cfg.hc_mult;
        let n_head = self.model.cfg.n_head;
        let hd = DSV41_HEAD_DIM;
        let n_lora_q = self.model.cfg.n_lora_q;
        let lyr = &self.model.layers[il];

        if with_hc_init {
            if b > 1 {
                self.cur_f32.copy_from_dev_async(
                    d * 4,
                    self.dev_mask_emb_tail.as_device_ptr(),
                    (b - 1) * d * 4,
                    &self.stream,
                )?;
            }
            let mut xp = self.cur_f32.as_device_ptr();
            let mut op = self.inp_buf.as_device_ptr();
            let mut nt_i = b as i32;
            let mut hc_i = hc as i32;
            let mut d_i = d as i32;
            // SAFETY: cur_f32 and inp_buf cover b * hc * d elements for k_hc_init ABI.
            unsafe {
                self.kernels.hc_init.launch(
                    (div_ceil(b * hc * d, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut xp as *mut _ as *mut c_void,
                        &mut op as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut hc_i as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }

        self.hc_mixes(
            lyr.hc_attn_fn,
            lyr.hc_attn_scale,
            lyr.hc_attn_base,
            self.attn_pre.as_device_ptr(),
            self.attn_post.as_device_ptr(),
            self.attn_comb.as_device_ptr(),
            b,
        )?;
        if hc == 4 && d == 5120 {
            self.launch_hc_pre_rms_norm_q8_1(
                self.inp_buf.as_device_ptr(),
                if il == 0 { 0 } else { self.pre_prev.as_device_ptr() },
                self.model.weight_bufs[lyr.attn_norm.buf_idx].as_device_ptr(),
                self.cur_f32.as_device_ptr(),
                self.x_q8_1.as_device_ptr(),
                b,
                d,
                il == 0,
            )?;
        } else {
            let mut xp = self.inp_buf.as_device_ptr();
            let mut op = self.cur_f32.as_device_ptr();
            let mut nt_i = b as i32;
            let mut hc_i = hc as i32;
            let mut d_i = d as i32;
            if il == 0 {
                // SAFETY: inp_buf and cur_f32 cover b * hc * d and b * d f32s for k_hc_take0 ABI.
                unsafe {
                    self.kernels.hc_take0.launch(
                        (div_ceil(b * d, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut xp as *mut _ as *mut c_void,
                            &mut op as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void,
                            &mut hc_i as *mut _ as *mut c_void,
                            &mut d_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            } else {
                let mut pp = self.pre_prev.as_device_ptr();
                // SAFETY: inp_buf, pre_prev, and cur_f32 cover b * hc * d and b * d f32s for k_hc_pre ABI.
                unsafe {
                    self.kernels.hc_pre.launch(
                        (div_ceil(b * d, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut xp as *mut _ as *mut c_void,
                            &mut pp as *mut _ as *mut c_void,
                            &mut op as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void,
                            &mut hc_i as *mut _ as *mut c_void,
                            &mut d_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
            self.rms_norm(
                self.cur_f32.as_device_ptr(),
                self.model.weight_bufs[lyr.attn_norm.buf_idx].as_device_ptr(),
                self.cur_f32.as_device_ptr(),
                b,
                d,
            )?;
            self.quantize_q8_1(
                self.cur_f32.as_device_ptr(),
                self.x_q8_1.as_device_ptr(),
                b,
                d,
            )?;
        }

        self.matmul_dev(
            self.model.weight_bufs[lyr.wq_a.buf_idx].as_device_ptr(),
            lyr.wq_a.ty,
            lyr.wq_a.is_q8_0_soa,
            self.cur_f32.as_device_ptr(),
            self.x_q8_1.as_device_ptr(),
            self.qr.as_device_ptr(),
            b,
            n_lora_q,
            d,
            true,
        )?;
        self.matmul_dev(
            self.model.weight_bufs[lyr.wkv.buf_idx].as_device_ptr(),
            lyr.wkv.ty,
            lyr.wkv.is_q8_0_soa,
            self.cur_f32.as_device_ptr(),
            self.x_q8_1.as_device_ptr(),
            self.kv_blk.as_device_ptr(),
            b,
            hd,
            d,
            true,
        )?;
        let wqb_ready = if n_lora_q <= 1280
            && (n_lora_q & 31) == 0
            && matches!(lyr.wq_b.ty, GgmlType::Q8_0 | GgmlType::Q5_K | GgmlType::Q6_K)
        {
            self.launch_rms_norm_q8_1(
                self.qr.as_device_ptr(),
                self.model.weight_bufs[lyr.attn_q_a_norm.buf_idx].as_device_ptr(),
                self.qr.as_device_ptr(),
                self.x_q8_1.as_device_ptr(),
                b,
                n_lora_q,
            )?;
            true
        } else {
            self.rms_norm(
                self.qr.as_device_ptr(),
                self.model.weight_bufs[lyr.attn_q_a_norm.buf_idx].as_device_ptr(),
                self.qr.as_device_ptr(),
                b,
                n_lora_q,
            )?;
            false
        };
        self.matmul_dev(
            self.model.weight_bufs[lyr.wq_b.buf_idx].as_device_ptr(),
            lyr.wq_b.ty,
            lyr.wq_b.is_q8_0_soa,
            self.qr.as_device_ptr(),
            self.x_q8_1.as_device_ptr(),
            self.q.as_device_ptr(),
            b,
            n_head * hd,
            n_lora_q,
            wqb_ready,
        )?;
        self.apply_rope(self.q.as_device_ptr(), b, n_head, 1.0)?;

        self.rms_norm(
            self.kv_blk.as_device_ptr(),
            self.model.weight_bufs[lyr.attn_kv_a_norm.buf_idx].as_device_ptr(),
            self.kv_blk.as_device_ptr(),
            b,
            hd,
        )?;
        self.apply_rope(self.kv_blk.as_device_ptr(), b, 1, 1.0)?;
        Ok(())
    }

    pub(super) fn launch_bidir_attn(&self, il: usize, anchor_pos: usize) -> Result<(), String> {
        let b = self.model.cfg.block_size;
        let n_head = self.model.cfg.n_head;
        let hd = DSV41_HEAD_DIM;
        let lyr = &self.model.layers[il];

        let mut qp = self.q.as_device_ptr();
        let mut rp = self.model.mtp_kv_rings[il].as_device_ptr();
        let mut kp = self.kv_blk.as_device_ptr();
        let mut sp = self.model.weight_bufs[lyr.attn_sinks.buf_idx].as_device_ptr();
        let mut op = self.attn_out.as_device_ptr();
        let mut nt_i = b as i32;
        let mut nh_i = n_head as i32;
        let mut hd_i = hd as i32;
        let mut swa_i = self.model.cfg.sliding_window as i32;
        let mut cl_i = anchor_pos as i32;
        let mut kqs = 1.0f32 / (hd as f32).sqrt();
        // SAFETY: device pointers and SWA dimensions match k_dspark_attn_bidir_swa ABI.
        unsafe {
            self.kernels.dspark_attn_bidir_swa.launch(
                (n_head as u32, b as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut qp as *mut _ as *mut c_void,
                    &mut rp as *mut _ as *mut c_void,
                    &mut kp as *mut _ as *mut c_void,
                    &mut sp as *mut _ as *mut c_void,
                    &mut op as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut swa_i as *mut _ as *mut c_void,
                    &mut cl_i as *mut _ as *mut c_void,
                    &mut kqs as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub(super) fn launch_post_attn_router(&self, il: usize) -> Result<(), String> {
        let b = self.model.cfg.block_size;
        let d = self.model.cfg.n_embd;
        let hc = self.model.cfg.hc_mult;
        let n_head = self.model.cfg.n_head;
        let hd = DSV41_HEAD_DIM;
        let ng = self.model.cfg.o_group_count;
        let out_g = self.model.cfg.o_lora_rank;
        let in_g = n_head * hd / ng;
        let n_exp = self.model.cfg.n_expert;
        let top_k_exp = self.model.cfg.n_expert_used;
        let lyr = &self.model.layers[il];

        let woa_ptr = self.model.weight_bufs[lyr.wo_a.buf_idx].as_device_ptr();
        if lyr.wo_a.ty == GgmlType::F16 {
            self.apply_rope(self.attn_out.as_device_ptr(), b, n_head, -1.0)?;
            let total_elems = b * ng * in_g;
            let mut src_f = self.attn_out.as_device_ptr();
            let mut dst_h = self.grp_x_f16.as_device_ptr();
            let mut n_i = total_elems as i32;
            // SAFETY: attn_out and grp_x_f16 hold total_elems f32/f16 elements for k_f32_to_f16 ABI.
            unsafe {
                self.kernels.f32_to_f16.launch(
                    (div_ceil((total_elems + 3) / 4, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut src_f as *mut _ as *mut c_void,
                        &mut dst_h as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
            self.cublas.gemm_strided_batched_f16_in(
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                out_g,
                b,
                in_g,
                1.0,
                woa_ptr,
                in_g,
                (out_g * in_g) as i64,
                self.grp_x_f16.as_device_ptr(),
                ng * in_g,
                in_g as i64,
                0.0,
                self.oa.as_device_ptr(),
                CUDA_R_32F,
                ng * out_g,
                out_g as i64,
                ng,
                &self.stream,
            )?;
        } else {
            if (hd & 31) == 0 && ((hd - self.model.cfg.n_rot) & 31) == 0 {
                self.launch_rope_to_q8_1(
                    self.attn_out.as_device_ptr(),
                    self.x_q8_1.as_device_ptr(),
                    b,
                    n_head,
                    -1.0,
                )?;
            } else {
                self.apply_rope(self.attn_out.as_device_ptr(), b, n_head, -1.0)?;
                self.quantize_q8_1(
                    self.attn_out.as_device_ptr(),
                    self.x_q8_1.as_device_ptr(),
                    b,
                    ng * in_g,
                )?;
            }

            match lyr.wo_a.ty {
                GgmlType::Q5_K => {
                    let mut wp = woa_ptr;
                    let mut xq = self.x_q8_1.as_device_ptr();
                    let mut yp = self.oa.as_device_ptr();
                    let mut m_i = b as i32;
                    let mut ng_i = ng as i32;
                    let mut og_i = out_g as i32;
                    let mut ig_i = in_g as i32;
                    if (2..=5).contains(&b) && (out_g & 1) == 0 {
                        // SAFETY: wo_a is grouped Q5_K with even out_g, x_q8_1 holds b*ng*nb32 Q8_1 blocks, and oa holds b*ng*out_g f32s.
                        unsafe {
                            self.kernels.grouped_gemv_q5_k_q8_1_mt_2rows.launch(
                                (div_ceil(ng * out_g, 8), 1, 1),
                                (128, 1, 1),
                                0,
                                &self.stream,
                                &mut [
                                    &mut wp as *mut _ as *mut c_void,
                                    &mut xq as *mut _ as *mut c_void,
                                    &mut yp as *mut _ as *mut c_void,
                                    &mut m_i as *mut _ as *mut c_void,
                                    &mut ng_i as *mut _ as *mut c_void,
                                    &mut og_i as *mut _ as *mut c_void,
                                    &mut ig_i as *mut _ as *mut c_void,
                                ],
                            )?;
                        }
                    } else {
                        // SAFETY: wo_a is grouped Q5_K, x_q8_1 holds b*ng*nb32 blocks, and oa holds b*ng*out_g f32s.
                        unsafe {
                            self.kernels.grouped_gemv_q5_k_q8_1.launch(
                                (div_ceil(ng * out_g, 4), 1, 1),
                                (128, 1, 1),
                                0,
                                &self.stream,
                                &mut [
                                    &mut wp as *mut _ as *mut c_void,
                                    &mut xq as *mut _ as *mut c_void,
                                    &mut yp as *mut _ as *mut c_void,
                                    &mut m_i as *mut _ as *mut c_void,
                                    &mut ng_i as *mut _ as *mut c_void,
                                    &mut og_i as *mut _ as *mut c_void,
                                    &mut ig_i as *mut _ as *mut c_void,
                                ],
                            )?;
                        }
                    }
                }
                GgmlType::Q6_K => {
                    let mut wp = woa_ptr;
                    let mut xq = self.x_q8_1.as_device_ptr();
                    let mut yp = self.oa.as_device_ptr();
                    let mut m_i = b as i32;
                    let mut ng_i = ng as i32;
                    let mut og_i = out_g as i32;
                    let mut ig_i = in_g as i32;
                    if (1..=8).contains(&b) && (in_g & 255) == 0 {
                        let pairs_per_group = (out_g + 1) >> 1;
                        // SAFETY: wo_a is grouped Q6_K, x_q8_1 holds b*ng*nb32 Q8_1 blocks, and oa holds b*ng*out_g f32s.
                        unsafe {
                            self.kernels.grouped_gemv_q6_k_q8_1_mt_2rows.launch(
                                (div_ceil(ng * pairs_per_group, 4), 1, 1),
                                (128, 1, 1),
                                0,
                                &self.stream,
                                &mut [
                                    &mut wp as *mut _ as *mut c_void,
                                    &mut xq as *mut _ as *mut c_void,
                                    &mut yp as *mut _ as *mut c_void,
                                    &mut m_i as *mut _ as *mut c_void,
                                    &mut ng_i as *mut _ as *mut c_void,
                                    &mut og_i as *mut _ as *mut c_void,
                                    &mut ig_i as *mut _ as *mut c_void,
                                ],
                            )?;
                        }
                    } else {
                        // SAFETY: wo_a is grouped Q6_K, x_q8_1 holds b*ng*nb32 Q8_1 blocks, and oa holds b*ng*out_g f32s.
                        unsafe {
                            self.kernels.grouped_gemv_q6_k_q8_1.launch(
                                (div_ceil(ng * out_g, 4), 1, 1),
                                (128, 1, 1),
                                0,
                                &self.stream,
                                &mut [
                                    &mut wp as *mut _ as *mut c_void,
                                    &mut xq as *mut _ as *mut c_void,
                                    &mut yp as *mut _ as *mut c_void,
                                    &mut m_i as *mut _ as *mut c_void,
                                    &mut ng_i as *mut _ as *mut c_void,
                                    &mut og_i as *mut _ as *mut c_void,
                                    &mut ig_i as *mut _ as *mut c_void,
                                ],
                            )?;
                        }
                    }
                }
                GgmlType::Q8_0 => {
                    if lyr.wo_a.is_q8_0_soa && b <= 8 {
                        let mut wp = woa_ptr;
                        let mut xq = self.x_q8_1.as_device_ptr();
                        let mut yp = self.oa.as_device_ptr();
                        let mut m_i = b as i32;
                        let mut ng_i = ng as i32;
                        let mut og_i = out_g as i32;
                        let mut ig_i = in_g as i32;
                        if (2..=5).contains(&b) && (out_g & 1) == 0 {
                            // SAFETY: wo_a is grouped Q8_0 SoA with even out_g and 16-byte-aligned group stride, x_q8_1 holds b*ng*nb Q8_1 blocks, and oa holds b*ng*out_g f32s.
                            unsafe {
                                self.kernels.grouped_gemv_q8_0_soa_q8_1_mt_2rows.launch(
                                    (div_ceil(ng * out_g, 8), 1, 1),
                                    (128, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut [
                                        &mut wp as *mut _ as *mut c_void,
                                        &mut xq as *mut _ as *mut c_void,
                                        &mut yp as *mut _ as *mut c_void,
                                        &mut m_i as *mut _ as *mut c_void,
                                        &mut ng_i as *mut _ as *mut c_void,
                                        &mut og_i as *mut _ as *mut c_void,
                                        &mut ig_i as *mut _ as *mut c_void,
                                    ],
                                )?;
                            }
                        } else {
                            // SAFETY: wo_a is grouped Q8_0 SoA with 16-byte-aligned group stride, x_q8_1 holds b*ng*nb Q8_1 blocks, and oa holds b*ng*out_g f32s.
                            unsafe {
                                self.kernels.grouped_gemv_q8_0_soa_q8_1_mt.launch(
                                    (div_ceil(ng * out_g, 4), 1, 1),
                                    (128, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut [
                                        &mut wp as *mut _ as *mut c_void,
                                        &mut xq as *mut _ as *mut c_void,
                                        &mut yp as *mut _ as *mut c_void,
                                        &mut m_i as *mut _ as *mut c_void,
                                        &mut ng_i as *mut _ as *mut c_void,
                                        &mut og_i as *mut _ as *mut c_void,
                                        &mut ig_i as *mut _ as *mut c_void,
                                    ],
                                )?;
                            }
                        }
                    } else {
                        let q8_grp_bytes = (in_g >> 5) * BLOCK_Q8_1_BYTES;
                        let q8_tok_stride = ng * q8_grp_bytes;
                        let w_grp_bytes = out_g * (in_g >> 5) * 34;
                        let oa_grp_bytes = out_g * 4;
                        let oa_tok_stride = ng * oa_grp_bytes;
                        for g in 0..ng {
                            for t in 0..b {
                                let src_dptr = self.x_q8_1.as_device_ptr()
                                    + (t * q8_tok_stride + g * q8_grp_bytes) as u64;
                                self.grp_x_q8_1.copy_from_dev_async(
                                    t * q8_grp_bytes,
                                    src_dptr,
                                    q8_grp_bytes,
                                    &self.stream,
                                )?;
                            }
                            self.matmul_dev(
                                woa_ptr + (g * w_grp_bytes) as u64,
                                GgmlType::Q8_0,
                                lyr.wo_a.is_q8_0_soa,
                                0,
                                self.grp_x_q8_1.as_device_ptr(),
                                self.grp_y.as_device_ptr(),
                                b,
                                out_g,
                                in_g,
                                true,
                            )?;
                            for t in 0..b {
                                let src_y = self.grp_y.as_device_ptr() + (t * oa_grp_bytes) as u64;
                                self.oa.copy_from_dev_async(
                                    t * oa_tok_stride + g * oa_grp_bytes,
                                    src_y,
                                    oa_grp_bytes,
                                    &self.stream,
                                )?;
                            }
                        }
                    }
                }
                other => {
                    return Err(format!("DSpark wo_a unsupported dtype {other:?}"));
                }
            }
        }

        self.matmul_dev(
            self.model.weight_bufs[lyr.wo_b.buf_idx].as_device_ptr(),
            lyr.wo_b.ty,
            lyr.wo_b.is_q8_0_soa,
            self.oa.as_device_ptr(),
            self.x_q8_1.as_device_ptr(),
            self.cur_f32.as_device_ptr(),
            b,
            d,
            ng * out_g,
            false,
        )?;

        if hc == 4 && d == 5120 {
            self.launch_hc_post_inplace_pre_rms_norm_q8_1(
                self.cur_f32.as_device_ptr(),
                self.attn_post.as_device_ptr(),
                self.attn_comb.as_device_ptr(),
                self.attn_pre.as_device_ptr(),
                self.model.weight_bufs[lyr.ffn_norm.buf_idx].as_device_ptr(),
                self.cur_f32.as_device_ptr(),
                self.x_q8_1.as_device_ptr(),
                b,
                d,
            )?;
        } else {
            self.hc_post_inplace(
                self.cur_f32.as_device_ptr(),
                self.attn_post.as_device_ptr(),
                self.attn_comb.as_device_ptr(),
                b,
            )?;
            let mut xp = self.inp_buf.as_device_ptr();
            let mut pp = self.attn_pre.as_device_ptr();
            let mut op = self.cur_f32.as_device_ptr();
            let mut nt_i = b as i32;
            let mut hc_i = hc as i32;
            let mut d_i = d as i32;
            // SAFETY: inp_buf, attn_pre, and cur_f32 match k_hc_pre ABI.
            unsafe {
                self.kernels.hc_pre.launch(
                    (div_ceil(b * d, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut xp as *mut _ as *mut c_void,
                        &mut pp as *mut _ as *mut c_void,
                        &mut op as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut hc_i as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
            self.rms_norm(
                self.cur_f32.as_device_ptr(),
                self.model.weight_bufs[lyr.ffn_norm.buf_idx].as_device_ptr(),
                self.cur_f32.as_device_ptr(),
                b,
                d,
            )?;
            self.quantize_q8_1(
                self.cur_f32.as_device_ptr(),
                self.x_q8_1.as_device_ptr(),
                b,
                d,
            )?;
        }

        self.matmul_dev(
            self.model.weight_bufs[lyr.ffn_gate_inp.buf_idx].as_device_ptr(),
            lyr.ffn_gate_inp.ty,
            lyr.ffn_gate_inp.is_q8_0_soa,
            self.cur_f32.as_device_ptr(),
            self.x_q8_1.as_device_ptr(),
            self.moe_logits.as_device_ptr(),
            b,
            n_exp,
            d,
            true,
        )?;
        let mut lgp = self.moe_logits.as_device_ptr();
        let mut bp = self.model.weight_bufs[lyr.exp_probs_b.buf_idx].as_device_ptr();
        let mut idp = self.dev_topk_ids.as_device_ptr();
        let mut wtp = self.dev_topk_weights.as_device_ptr();
        let mut nt_i = b as i32;
        let mut ne_i = n_exp as i32;
        let mut tk_i = top_k_exp as i32;
        let mut ws = self.model.cfg.expert_weights_scale;
        // SAFETY: router buffers and top-k counts match k_moe_route_warp / k_moe_route_fast ABI.
        unsafe {
            if n_exp <= 512 && top_k_exp <= 32 {
                let (gx, bx) = if b == 1 {
                    (1u32, 32u32)
                } else {
                    (((b + 3) / 4) as u32, 128u32)
                };
                self.kernels.moe_route_warp.launch(
                    (gx, 1, 1),
                    (bx, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut lgp as *mut _ as *mut c_void,
                        &mut bp as *mut _ as *mut c_void,
                        &mut idp as *mut _ as *mut c_void,
                        &mut wtp as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut ne_i as *mut _ as *mut c_void,
                        &mut tk_i as *mut _ as *mut c_void,
                        &mut ws as *mut _ as *mut c_void,
                    ],
                )
            } else {
                self.kernels.moe_route_fast.launch(
                    (b as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut lgp as *mut _ as *mut c_void,
                        &mut bp as *mut _ as *mut c_void,
                        &mut idp as *mut _ as *mut c_void,
                        &mut wtp as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut ne_i as *mut _ as *mut c_void,
                        &mut tk_i as *mut _ as *mut c_void,
                        &mut ws as *mut _ as *mut c_void,
                    ],
                )
            }
        }
    }

    pub(super) fn launch_shexp_overlap(&self, il: usize) -> Result<(), String> {
        let b = self.model.cfg.block_size;
        let d = self.model.cfg.n_embd;
        let ff = self.model.cfg.n_ff;
        let lyr = &self.model.layers[il];

        self.hc_mixes(
            lyr.hc_ffn_fn,
            lyr.hc_ffn_scale,
            lyr.hc_ffn_base,
            self.pre_prev.as_device_ptr(),
            self.ffn_post.as_device_ptr(),
            self.ffn_comb.as_device_ptr(),
            b,
        )?;
        self.matmul_dev(
            self.model.weight_bufs[lyr.ffn_gate_shexp.buf_idx].as_device_ptr(),
            lyr.ffn_gate_shexp.ty,
            lyr.ffn_gate_shexp.is_q8_0_soa,
            self.cur_f32.as_device_ptr(),
            self.x_q8_1.as_device_ptr(),
            self.shexp_gate.as_device_ptr(),
            b,
            ff,
            d,
            true,
        )?;
        self.matmul_dev(
            self.model.weight_bufs[lyr.ffn_up_shexp.buf_idx].as_device_ptr(),
            lyr.ffn_up_shexp.ty,
            lyr.ffn_up_shexp.is_q8_0_soa,
            self.cur_f32.as_device_ptr(),
            self.x_q8_1.as_device_ptr(),
            self.shexp_up.as_device_ptr(),
            b,
            ff,
            d,
            true,
        )?;
        {
            let mut gp = self.shexp_gate.as_device_ptr();
            let mut up = self.shexp_up.as_device_ptr();
            let mut op = self.shexp_gate.as_device_ptr();
            let mut n_i = (b * ff) as i32;
            let mut lim = self
                .model
                .cfg
                .swiglu_clamp_shexp
                .get(il)
                .copied()
                .unwrap_or(10.0);
            // SAFETY: shexp_gate and shexp_up hold b * ff f32s for k_swiglu_clamp ABI.
            unsafe {
                self.kernels.swiglu_clamp.launch(
                    (div_ceil(b * ff, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut gp as *mut _ as *mut c_void,
                        &mut up as *mut _ as *mut c_void,
                        &mut op as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut lim as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }
        self.matmul_dev(
            self.model.weight_bufs[lyr.ffn_down_shexp.buf_idx].as_device_ptr(),
            lyr.ffn_down_shexp.ty,
            lyr.ffn_down_shexp.is_q8_0_soa,
            self.shexp_gate.as_device_ptr(),
            self.x_q8_1.as_device_ptr(),
            self.shexp_down.as_device_ptr(),
            b,
            d,
            ff,
            false,
        )
    }

    pub(super) fn launch_post_moe(&self) -> Result<(), String> {
        let b = self.model.cfg.block_size;
        let d = self.model.cfg.n_embd;
        let mut dp = self.shexp_down.as_device_ptr();
        let mut sp = self.dev_cpu_moe_out.as_device_ptr();
        let mut n_i = (b * d) as i32;
        // SAFETY: shexp_down and dev_cpu_moe_out hold b * d f32s for k_add_inplace ABI.
        unsafe {
            self.kernels.add_inplace.launch(
                (div_ceil(b * d, 256), 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut dp as *mut _ as *mut c_void,
                    &mut sp as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                ],
            )?;
        }
        self.hc_post_inplace(
            self.shexp_down.as_device_ptr(),
            self.ffn_post.as_device_ptr(),
            self.ffn_comb.as_device_ptr(),
            b,
        )
    }

    pub(super) fn launch_final_collapse(&self) -> Result<(), String> {
        let b = self.model.cfg.block_size;
        let d = self.model.cfg.n_embd;
        let hc = self.model.cfg.hc_mult;
        self.launch_post_moe()?;
        {
            let mut xp = self.inp_buf.as_device_ptr();
            let mut pp = self.pre_prev.as_device_ptr();
            let mut op = self.h_collapsed.as_device_ptr();
            let mut nt_i = b as i32;
            let mut hc_i = hc as i32;
            let mut d_i = d as i32;
            // SAFETY: inp_buf, pre_prev, and h_collapsed match k_hc_pre ABI.
            unsafe {
                self.kernels.hc_pre.launch(
                    (div_ceil(b * d, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut xp as *mut _ as *mut c_void,
                        &mut pp as *mut _ as *mut c_void,
                        &mut op as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut hc_i as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }
        self.rms_norm(
            self.h_collapsed.as_device_ptr(),
            self.model.weight_bufs[self.model.output_norm.buf_idx].as_device_ptr(),
            self.cur_f32.as_device_ptr(),
            b,
            d,
        )?;
        if crate::ptx::Dsv41CompactShortlistPtx::shortlist_uses_q8_1(self.draft_output_weight_ty) {
            self.quantize_q8_1(
                self.cur_f32.as_device_ptr(),
                self.x_q8_1.as_device_ptr(),
                b,
                d,
            )?;
        }
        Ok(())
    }

    pub(super) fn launch_head_q5k(&self) -> Result<(), String> {
        let b = self.model.cfg.block_size;
        let d = self.model.cfg.n_embd;
        if let Some(ref d_ids) = self.d_shortlist_ids {
            let x_ptr = if crate::ptx::Dsv41CompactShortlistPtx::shortlist_uses_q8_1(
                self.draft_output_weight_ty,
            ) {
                self.x_q8_1.as_device_ptr()
            } else {
                self.cur_f32.as_device_ptr()
            };
            return self.compact_shortlist_ptx.lm_head_shortlist_dispatch(
                self.draft_output_weight_ty,
                self.draft_output_weight_is_soa,
                self.draft_output_weight_ptr,
                d_ids.as_device_ptr(),
                x_ptr,
                self.dev_base_logits.as_device_ptr(),
                b,
                self.eff_vocab_size,
                self.model.cfg.vocab_size,
                d,
                &self.stream,
            );
        }
        self.matmul_dev(
            self.draft_output_weight_ptr,
            self.draft_output_weight_ty,
            self.draft_output_weight_is_soa,
            self.cur_f32.as_device_ptr(),
            self.x_q8_1.as_device_ptr(),
            self.dev_base_logits.as_device_ptr(),
            b,
            self.eff_vocab_size,
            d,
            matches!(
                self.draft_output_weight_ty,
                GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::Q8_0
            ),
        )
    }

    pub(super) fn launch_head_q5k_row(&self, tok_idx: usize) -> Result<(), String> {
        let d = self.model.cfg.n_embd;
        let q8_row_bytes = (d >> 5) * BLOCK_Q8_1_BYTES;
        if let Some(ref d_ids) = self.d_shortlist_ids {
            let x_ptr = if crate::ptx::Dsv41CompactShortlistPtx::shortlist_uses_q8_1(
                self.draft_output_weight_ty,
            ) {
                self.x_q8_1.as_device_ptr() + (tok_idx * q8_row_bytes) as u64
            } else {
                self.cur_f32.as_device_ptr() + (tok_idx * d * 4) as u64
            };
            let yp = self.dev_base_logits.as_device_ptr()
                + (tok_idx * self.eff_vocab_size * 4) as u64;
            return self.compact_shortlist_ptx.lm_head_shortlist_dispatch(
                self.draft_output_weight_ty,
                self.draft_output_weight_is_soa,
                self.draft_output_weight_ptr,
                d_ids.as_device_ptr(),
                x_ptr,
                yp,
                1,
                self.eff_vocab_size,
                self.model.cfg.vocab_size,
                d,
                &self.stream,
            );
        }
        let mut wp = self.draft_output_weight_ptr;
        let mut xq = self.x_q8_1.as_device_ptr() + (tok_idx * q8_row_bytes) as u64;
        let mut yp = self.dev_base_logits.as_device_ptr()
            + (tok_idx * self.eff_vocab_size * 4) as u64;
        let mut n_i = self.eff_vocab_size as i32;
        let mut k_i = d as i32;
        match self.draft_output_weight_ty {
            GgmlType::Q5_K => {
                // SAFETY: output weight, x_q8_1 row, and dev_base_logits row match k_gemv_q5_k_q8_1_m1_2rows_sk4 ABI.
                unsafe {
                    self.kernels.gemv_q5_k_q8_1_m1_2rows_sk4.launch(
                        (div_ceil(self.eff_vocab_size, 2), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                }
            }
            GgmlType::Q6_K => {
                // SAFETY: output weight, x_q8_1 row, and dev_base_logits row match k_gemv_q6_k_q8_1_m1 ABI.
                unsafe {
                    self.kernels.gemv_q6_k_q8_1_m1.launch(
                        (div_ceil(self.eff_vocab_size, 16), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                }
            }
            GgmlType::Q8_0 | GgmlType::BF16 | GgmlType::F16 => {
                let x_row_f32 = self.cur_f32.as_device_ptr() + (tok_idx * d * 4) as u64;
                let is_soa = self.draft_output_weight_ty == GgmlType::Q8_0
                    && self.draft_output_weight_is_soa;
                self.matmul_dev(
                    wp,
                    self.draft_output_weight_ty,
                    is_soa,
                    x_row_f32,
                    xq,
                    yp,
                    1,
                    self.eff_vocab_size,
                    d,
                    true,
                )
            }
            other => Err(format!("DSpark launch_head_q5k_row unsupported dtype {other:?}")),
        }
    }

    fn capture_one<F: FnOnce(&Self) -> Result<(), String>>(
        &self,
        f: F,
    ) -> Result<CudaGraphExec, String> {
        self.stream.capture_graph(|_| f(self))
    }

    pub(super) fn launch_inject_kv_chunk(
        &self,
        chunk_hidden_ptr: u64,
        chunk_pos_ptr: u64,
        chunk: usize,
    ) -> Result<(), String> {
        let d = self.model.cfg.n_embd;
        let hd = DSV41_HEAD_DIM;
        let swa = self.model.cfg.sliding_window;
        let fc_ptr = self.model.weight_bufs[self.model.fc.buf_idx].as_device_ptr();

        self.matmul_dev(
            fc_ptr,
            self.model.fc.ty,
            self.model.fc.is_q8_0_soa,
            chunk_hidden_ptr,
            self.x_q8_1.as_device_ptr(),
            self.cur_f32.as_device_ptr(),
            chunk,
            d,
            DSPARK_MAIN_HIDDEN_DIM,
            false,
        )?;
        self.rms_norm(
            self.cur_f32.as_device_ptr(),
            self.model.weight_bufs[self.model.enc_output_norm.buf_idx].as_device_ptr(),
            self.cur_f32.as_device_ptr(),
            chunk,
            d,
        )?;
        self.quantize_q8_1(
            self.cur_f32.as_device_ptr(),
            self.x_q8_1.as_device_ptr(),
            chunk,
            d,
        )?;

        for il in 0..self.model.cfg.block_count {
            let lyr = &self.model.layers[il];
            let wkv_ptr = self.model.weight_bufs[lyr.wkv.buf_idx].as_device_ptr();
            self.matmul_dev(
                wkv_ptr,
                lyr.wkv.ty,
                lyr.wkv.is_q8_0_soa,
                self.cur_f32.as_device_ptr(),
                self.x_q8_1.as_device_ptr(),
                self.kv_blk.as_device_ptr(),
                chunk,
                hd,
                d,
                true,
            )?;
            self.rms_norm(
                self.kv_blk.as_device_ptr(),
                self.model.weight_bufs[lyr.attn_kv_a_norm.buf_idx].as_device_ptr(),
                self.kv_blk.as_device_ptr(),
                chunk,
                hd,
            )?;
            self.apply_rope_at(self.kv_blk.as_device_ptr(), chunk_pos_ptr, chunk, 1, 1.0)?;

            let mut kvp = self.kv_blk.as_device_ptr();
            let mut ringp = self.model.mtp_kv_rings[il].as_device_ptr();
            let mut posp = chunk_pos_ptr;
            let mut nt_i = chunk as i32;
            let mut hd_i = hd as i32;
            let mut rs_i = swa as i32;
            // SAFETY: device pointers and ring size match k_kv_write_raw_f16 ABI.
            unsafe {
                self.kernels.kv_write_raw_f16.launch(
                    (div_ceil(chunk * hd, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut kvp as *mut _ as *mut c_void,
                        &mut ringp as *mut _ as *mut c_void,
                        &mut posp as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut hd_i as *mut _ as *mut c_void,
                        &mut rs_i as *mut _ as *mut c_void,
                    ],
                )?;
            }

            let mut hringp = self.kv_history_rings[il].as_device_ptr();
            let mut hrs_i = DSPARK_HISTORY_RING_SLOTS as i32;
            // SAFETY: kv_history_rings holds DSPARK_HISTORY_RING_SLOTS rows of hd f16 elements.
            unsafe {
                self.kernels.kv_write_raw_f16.launch(
                    (div_ceil(chunk * hd, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut kvp as *mut _ as *mut c_void,
                        &mut hringp as *mut _ as *mut c_void,
                        &mut posp as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut hd_i as *mut _ as *mut c_void,
                        &mut hrs_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn capture_graphs(&self, main_hidden_ptr: Option<u64>) -> Result<DsparkGraphs, String> {
        self.stream.synchronize()?;
        let n_layers = self.model.cfg.block_count;
        let pre_attn_l0 = self.capture_one(|s| s.launch_pre_attn_layer(0, true))?;
        let mut post_attn_router = Vec::with_capacity(n_layers);
        let mut shexp_overlap = Vec::with_capacity(n_layers);
        for il in 0..n_layers {
            post_attn_router.push(self.capture_one(|s| s.launch_post_attn_router(il))?);
            shexp_overlap.push(self.capture_one(|s| s.launch_shexp_overlap(il))?);
        }
        let mut post_moe_to_next_attn = Vec::with_capacity(n_layers.saturating_sub(1));
        for il in 0..n_layers.saturating_sub(1) {
            post_moe_to_next_attn.push(self.capture_one(|s| {
                s.launch_post_moe()?;
                s.launch_pre_attn_layer(il + 1, false)
            })?);
        }
        let final_collapse = self.capture_one(|s| s.launch_final_collapse())?;
        let head_q5k = self.capture_one(|s| s.launch_head_q5k())?;
        let mut inject_kv = Vec::new();
        let inject_main_hidden_ptr = main_hidden_ptr.unwrap_or(0);
        if inject_main_hidden_ptr != 0 {
            let pos_ptr = self.dev_pos.as_device_ptr();
            inject_kv.reserve(DSV41_MAX_SPEC_M);
            for chunk in 1..=DSV41_MAX_SPEC_M {
                inject_kv.push(
                    self.capture_one(|s| {
                        s.launch_inject_kv_chunk(inject_main_hidden_ptr, pos_ptr, chunk)
                    })?,
                );
            }
        }
        self.stream.synchronize()?;
        Ok(DsparkGraphs {
            pre_attn_l0,
            post_attn_router,
            shexp_overlap,
            post_moe_to_next_attn,
            final_collapse,
            head_q5k,
            inject_main_hidden_ptr,
            inject_kv,
        })
    }
}
