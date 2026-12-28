use std::ffi::c_void;
use std::time::{Duration, Instant};

use ti_cuda::{CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_32F};
use ti_format::gguf::GgmlType;
use ti_moe::dax_throttle::{DaxCachePriorDecision, DaxStepDecision, DaxThrottleMode};
use ti_moe::thermal::OptaneThermalPoller;

use crate::config::{
    plan_dsv41_yoco_prefill, plan_short_followup_chunks, DSV41_SHORT_FOLLOWUP_MAX_M,
    DSV41_YOCO_SPLIT_LAYER,
};
use crate::dspark::DSPARK_CAPTURE_MAX_M;
use crate::engram::{
    engram_hash_histories, engram_hash_sequence, gather_engram_rows_f32_typed,
    gather_engram_rows_pread_typed,
};
use crate::kv::{DSV41_COMP_STRIDE, DSV41_HEAD_DIM, DSV41_MAX_SPEC_M};
use crate::mla_split::{dsv41_run_split_k, plan_dsv41_split_k};
use crate::ptx::{
    Dsv41ArgmaxProbWire, Dsv41CompactLogitsWire, Dsv41Hist1024Wire, DSV41_COMPACT_LOGITS_TOP_K,
};
use crate::quants::{
    bf16_to_f32, dequantize_row_q5_k, dequantize_row_q6_k, dequantize_row_q8_0, f16_to_f32,
};
use crate::vcache::{
    plan_prefill_hot_promotions, recommended_prefill_promote_budget,
    should_protect_warm_decode_from_prefill_scan, VramExpertLoc,
};

use super::cuda_graphs::{DecodeGraphTarget, GraphCaptureState};
use super::prefill::PrefillProfileState;
use super::{
    align256, div_ceil, dsv4_rope_attn_factor, pin_mut_slice, pin_slice, DevWeight, Dsv41Runtime,
    MoeGroupDesc, SlotSubRun, ATTN_SUBCHUNK, BLOCK_Q8_1_BYTES, DSV41_MAILBOX_TIMEOUT_MS,
    FP16_STAGE_BYTES, MAX_GROUPED_MOE_DESCS,
};

#[derive(Clone, Copy, Debug)]
pub enum Dsv41HeadReadout<'a> {
    Full,
    GreedyArgmax4B,
    CompactGreedy { want_prob_t1: bool },
    CompactTopK64 { inv_temps: &'a [f32] },
    CompactHist1024 {
        inv_temps: &'a [f32],
        top_ps: &'a [f32],
        top_ks: &'a [u32],
    },
}

#[derive(Clone, Debug)]
pub struct Dsv41CompactRow {
    pub pairs: Vec<(usize, f32)>,
    pub sum_exp_all: f64,
    pub entropy_nats: f32,
}

pub(super) enum Dsv41HeadOutput {
    Full(Vec<f32>),
    Compact(Vec<Dsv41CompactRow>),
}

#[inline]
fn entropy_from_top1_prob(p1: f32) -> f32 {
    if !p1.is_finite() {
        return 0.0;
    }
    let p = (p1 as f64).clamp(1e-12, 1.0);
    if p >= 1.0 - 1e-12 {
        return 0.0;
    }
    let q = 1.0 - p;
    let h_bin = -p * p.ln() - q * q.ln();
    let h_min = -p.ln();
    let h = h_bin.max(h_min);
    if h.is_finite() && h >= 0.0 {
        h as f32
    } else {
        0.0
    }
}

fn entropy_from_compact_pairs(
    pairs: &[(usize, f32)],
    sum_exp_at_inv_t: f64,
    inv_t: f32,
) -> f32 {
    if pairs.len() <= 1 {
        return 0.0;
    }
    let mut max_l = f32::NEG_INFINITY;
    for &(_, lg) in pairs {
        if lg.is_finite() && lg > max_l {
            max_l = lg;
        }
    }
    if !max_l.is_finite() {
        return 0.0;
    }
    let use_exact_z = (inv_t - 1.0).abs() <= 1e-4
        && sum_exp_at_inv_t.is_finite()
        && sum_exp_at_inv_t > 0.0;
    let mut sum_top = 0.0f64;
    for &(_, lg) in pairs {
        if lg.is_finite() {
            sum_top += ((lg - max_l) as f64).exp();
        }
    }
    if sum_top <= 0.0 {
        return 0.0;
    }
    let z = if use_exact_z && sum_exp_at_inv_t >= sum_top {
        sum_exp_at_inv_t
    } else {
        sum_top
    };
    let mut h = 0.0f64;
    let mut p_sum = 0.0f64;
    let mut p_min = 1.0f64;
    for &(_, lg) in pairs {
        if !lg.is_finite() {
            continue;
        }
        let p = ((lg - max_l) as f64).exp() / z;
        if p > 1e-12 {
            h -= p * p.ln();
            p_sum += p;
            if p < p_min {
                p_min = p;
            }
        }
    }
    if use_exact_z {
        let p_tail = (1.0 - p_sum).max(0.0);
        if p_tail > 1e-9 {
            h += p_tail * (-p_min.max(1e-12).ln());
        }
    }
    if h.is_finite() && h >= 0.0 {
        h as f32
    } else {
        0.0
    }
}

impl Dsv41Runtime {
    pub fn f32_to_f16(&self, src: u64, dst: u64, n: usize) -> Result<(), String> {
        let mut s_p = src;
        let mut d_p = dst;
        let mut n_i = n as i32;
        // SAFETY: src and dst hold >= n f32/f16 elements respectively matching k_f32_to_f16 ABI.
        unsafe {
            self.kernels.f32_to_f16.launch(
                (div_ceil(div_ceil(n, 4) as usize, 256), 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut s_p as *mut _ as *mut c_void,
                    &mut d_p as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub(super) fn dequant_weight_f16(&self, w: DevWeight, dst_f16: u64) -> Result<(), String> {
        let mut w_p = self.weight_bufs[w.buf_idx].as_device_ptr();
        let mut dst_p = dst_f16;
        let mut n_i = w.n_out as i32;
        let mut k_i = w.k_in as i32;
        match w.ty {
            GgmlType::Q5_K => unsafe {
                // SAFETY: w_p holds Q5_K weight (n_out, k_in) and dst_p holds n_out * k_in f16s.
                let nb = w.k_in >> 8;
                self.kernels.dequant_q5_k_f16.launch(
                    (div_ceil(w.n_out * nb, 8), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut w_p as *mut _ as *mut c_void,
                        &mut dst_p as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                    ],
                )
            },
            GgmlType::Q6_K => unsafe {
                // SAFETY: w_p holds Q6_K weight (n_out, k_in) and dst_p holds n_out * k_in f16s.
                let nb = w.k_in >> 8;
                self.kernels.dequant_q6_k_f16.launch(
                    (div_ceil(w.n_out * nb, 8), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut w_p as *mut _ as *mut c_void,
                        &mut dst_p as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                    ],
                )
            },
            GgmlType::Q8_0 => unsafe {
                // SAFETY: w_p holds Q8_0 (or SoA Q8_0) weight (n_out, k_in) and dst_p holds n_out * k_in f16s.
                let nb = w.k_in >> 5;
                if w.is_q8_0_soa {
                    let mut row_off_i = 0i32;
                    let mut n_sub_i = w.n_out as i32;
                    self.kernels.dequant_q8_0_soa_f16.launch(
                        (div_ceil(w.n_out * nb, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w_p as *mut _ as *mut c_void,
                            &mut dst_p as *mut _ as *mut c_void,
                            &mut row_off_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut n_sub_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                } else {
                    self.kernels.dequant_q8_0_f16.launch(
                        (div_ceil(w.n_out * nb, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w_p as *mut _ as *mut c_void,
                            &mut dst_p as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                }
            },
            GgmlType::BF16 => unsafe {
                // SAFETY: w_p holds BF16 weight (n_out, k_in) and dst_p holds n_out * k_in f16s.
                let mut elems = (w.n_out * w.k_in) as i32;
                self.kernels.dequant_bf16_f16.launch(
                    (div_ceil(div_ceil(w.n_out * w.k_in, 4) as usize, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut w_p as *mut _ as *mut c_void,
                        &mut dst_p as *mut _ as *mut c_void,
                        &mut elems as *mut _ as *mut c_void,
                    ],
                )
            },
            GgmlType::F32 => self.f32_to_f16(w_p, dst_f16, w.n_out * w.k_in),
            other => Err(format!("unsupported dequant_weight_f16 type {other:?}")),
        }
    }

    pub(super) fn dequant_wo_a_f16(&self, wo_a: DevWeight, dst_f16: u64) -> Result<(), String> {
        let ng = self.cfg.o_group_count;
        let out_g = self.cfg.o_lora_rank;
        let in_g = self.cfg.n_head * DSV41_HEAD_DIM / ng;
        if wo_a.ty == GgmlType::Q8_0 && wo_a.is_q8_0_soa {
            let nb = in_g >> 5;
            let grp_w_bytes = out_g * nb * 34;
            let grp_dst_bytes = out_g * in_g * 2;
            let w_base = self.weight_bufs[wo_a.buf_idx].as_device_ptr();
            let mut row_off_i = 0i32;
            let mut out_g_i = out_g as i32;
            let mut n_sub_i = out_g as i32;
            let mut in_g_i = in_g as i32;
            for g in 0..ng {
                let mut w_p = w_base + (g * grp_w_bytes) as u64;
                let mut dst_p = dst_f16 + (g * grp_dst_bytes) as u64;
                // SAFETY: each group slice g holds out_g * nb per-group SoA Q8_0 blocks and dst_p holds out_g * in_g f16s.
                unsafe {
                    self.kernels.dequant_q8_0_soa_f16.launch(
                        (div_ceil(out_g * nb, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w_p as *mut _ as *mut c_void,
                            &mut dst_p as *mut _ as *mut c_void,
                            &mut row_off_i as *mut _ as *mut c_void,
                            &mut out_g_i as *mut _ as *mut c_void,
                            &mut n_sub_i as *mut _ as *mut c_void,
                            &mut in_g_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
            return Ok(());
        }
        self.dequant_weight_f16(wo_a, dst_f16)
    }

    pub(super) fn dequant_token_embd_rows(
        model: &ti_format::gguf::GgufModel,
        tok_ty: GgmlType,
        d: usize,
        tokens: &[i32],
        emb_sl: &mut [f32],
    ) -> Result<(), String> {
        let tok_raw = model
            .tensor_bytes("token_embd.weight")
            .ok_or("missing token_embd.weight")?;
        let tok_rb = tok_ty.nbytes(d).map_err(|e| e.to_string())?;
        for (i, &tid) in tokens.iter().enumerate() {
            if tid < 0 {
                return Err(format!("negative token_id {tid} in token_embd lookup"));
            }
            let tid_u = tid as usize;
            let start = tid_u
                .checked_mul(tok_rb)
                .ok_or_else(|| format!("token_embd offset overflow for tid={tid}"))?;
            let end = start
                .checked_add(tok_rb)
                .ok_or_else(|| format!("token_embd end overflow for tid={tid}"))?;
            if end > tok_raw.len() {
                return Err(format!(
                    "token_id {tid} out of range for token_embd.weight (end={end} > len={})",
                    tok_raw.len()
                ));
            }
            let row = &tok_raw[start..end];
            let dst = &mut emb_sl[i * d..(i + 1) * d];
            match tok_ty {
                GgmlType::Q5_K => dequantize_row_q5_k(row, dst),
                GgmlType::Q6_K => dequantize_row_q6_k(row, dst),
                GgmlType::Q8_0 => dequantize_row_q8_0(row, dst),
                GgmlType::F16 => {
                    for j in 0..d {
                        dst[j] = f16_to_f32(u16::from_le_bytes([row[2 * j], row[2 * j + 1]]));
                    }
                }
                GgmlType::BF16 => {
                    for j in 0..d {
                        dst[j] = bf16_to_f32(u16::from_le_bytes([row[2 * j], row[2 * j + 1]]));
                    }
                }
                GgmlType::F32 => {
                    for j in 0..d {
                        dst[j] = f32::from_le_bytes([
                            row[4 * j],
                            row[4 * j + 1],
                            row[4 * j + 2],
                            row[4 * j + 3],
                        ]);
                    }
                }
                other => return Err(format!("unsupported token_embd.weight dtype {other:?}")),
            }
        }
        Ok(())
    }

    pub fn quantize_q8_1(&self, x_dev: u64, q8_1_dev: u64, rows: usize, k_in: usize) -> Result<(), String> {
        let mut x = x_dev;
        let mut out = q8_1_dev;
        let mut r_i = rows as i32;
        let mut k_i = k_in as i32;
        let nb = rows * (k_in >> 5);
        // SAFETY: x_dev holds rows * k_in f32s and q8_1_dev holds nb Q8_1 blocks.
        unsafe {
            self.kernels.quantize_q8_1.launch(
                (div_ceil(nb, 4), 1, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut out as *mut _ as *mut c_void,
                    &mut r_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub fn matmul_q8_1(
        &self,
        w: DevWeight,
        x_q8_1_dev: u64,
        x_f32_dev: u64,
        y_dev: u64,
        m: usize,
    ) -> Result<(), String> {
        debug_assert!(m <= 8);
        if !matches!(w.ty, GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::Q8_0) {
            return self.matmul(w, x_f32_dev, y_dev, m, true);
        }
        let mut w_ptr = self.weight_bufs[w.buf_idx].as_device_ptr();
        let mut xq = x_q8_1_dev;
        let mut y_ptr = y_dev;
        let mut n_i = w.n_out as i32;
        let mut k_i = w.k_in as i32;
        if m == 1 {
            let (func, grid_x, block_x) = match w.ty {
                GgmlType::Q5_K => {
                    let nb = w.k_in >> 8;
                    if self.opt_r2_q5k && w.n_out <= 8192 && nb <= 12 && (nb % 3) == 0 && nb >= 3 {
                        (&self.kernels.gemv_q5_k_q8_1_m1_2rows_sk3, div_ceil(w.n_out, 4), 192u32)
                    } else if self.opt_r2_q5k && w.n_out >= 2048 && w.n_out <= 8192 && nb >= 16 && (nb & 3) == 0 {
                        (&self.kernels.gemv_q5_k_q8_1_m1_2rows_sk4, div_ceil(w.n_out, 2), 128u32)
                    } else if w.n_out < 1024 {
                        (&self.kernels.gemv_q5_k_q8_1_m1_splitk, div_ceil(w.n_out, 2), 128u32)
                    } else if w.n_out <= 8192 && w.k_in >= 512 {
                        (&self.kernels.gemv_q5_k_q8_1_m1_2rows_halfk, div_ceil(w.n_out, 4), 128u32)
                    } else {
                        (&self.kernels.gemv_q5_k_q8_1_m1_2rows, div_ceil(w.n_out, 8), 128u32)
                    }
                }
                GgmlType::Q6_K => {
                    if w.n_out <= 2048 {
                        (&self.kernels.gemv_q6_k_q8_1_m1_splitk, w.n_out as u32, 128u32)
                    } else {
                        (&self.kernels.gemv_q6_k_q8_1_m1, div_ceil(w.n_out, 16), 256u32)
                    }
                }
                GgmlType::Q8_0 => {
                    if w.is_q8_0_soa {
                        if w.n_out <= 2048 {
                            (&self.kernels.gemv_q8_0_soa_q8_1_m1_sk2, div_ceil(w.n_out, 2), 128u32)
                        } else {
                            (&self.kernels.gemv_q8_0_soa_q8_1_m1_2rows, div_ceil(w.n_out, 8), 128u32)
                        }
                    } else if w.n_out <= 2048 {
                        (&self.kernels.gemv_q8_0_q8_1_m1_splitk, w.n_out as u32, 128u32)
                    } else if self.opt_trunk {
                        (&self.kernels.gemv_q8_0_q8_1_m1_2rows, div_ceil(w.n_out, 8), 128u32)
                    } else {
                        (&self.kernels.gemv_q8_0_q8_1_m1, div_ceil(w.n_out, 4), 128u32)
                    }
                }
                other => return Err(format!("unsupported matmul_q8_1 m=1 type {other:?}")),
            };
            // SAFETY: weight, Q8_1 activation, and f32 output device buffers satisfy m=1 Q5_K/Q6_K/Q8_0 GEMV ABI.
            return unsafe {
                func.launch(
                    (grid_x, 1, 1),
                    (block_x, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut w_ptr as *mut _ as *mut c_void,
                        &mut xq as *mut _ as *mut c_void,
                        &mut y_ptr as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                    ],
                )
            };
        }
        let mut m_i = m as i32;
        if w.ty == GgmlType::Q6_K {
            let (func, grid_x, block_x) = if (2..=5).contains(&m) {
                (&self.kernels.gemv_q6_k_q8_1_mt_2rows, div_ceil(w.n_out, 8), 128u32)
            } else {
                (&self.kernels.gemv_q6_k_q8_1, div_ceil(w.n_out, 8), 256u32)
            };
            // SAFETY: weight, Q8_1 activation, and f32 output device buffers satisfy batched Q6_K GEMV ABI.
            return unsafe {
                func.launch(
                    (grid_x, 1, 1),
                    (block_x, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut w_ptr as *mut _ as *mut c_void,
                        &mut xq as *mut _ as *mut c_void,
                        &mut y_ptr as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                    ],
                )
            };
        }
        let (func, grid_x) = match w.ty {
            GgmlType::Q5_K => {
                if w.n_out <= 2048 {
                    (&self.kernels.gemv_q5_k_q8_1_splitk, w.n_out as u32)
                } else if (2..=5).contains(&m) {
                    (&self.kernels.gemv_q5_k_q8_1_mt_2rows, div_ceil(w.n_out, 8))
                } else {
                    (&self.kernels.gemv_q5_k_q8_1, div_ceil(w.n_out, 4))
                }
            }
            GgmlType::Q8_0 => {
                if w.is_q8_0_soa {
                    if (2..=5).contains(&m) && w.n_out >= 2048 {
                        (&self.kernels.gemv_q8_0_soa_q8_1_mt_2rows, div_ceil(w.n_out, 8))
                    } else {
                        (&self.kernels.gemv_q8_0_soa_q8_1_mt, div_ceil(w.n_out, 4))
                    }
                } else if w.n_out <= 2048 {
                    (&self.kernels.gemv_q8_0_q8_1_splitk, w.n_out as u32)
                } else {
                    (&self.kernels.gemv_q8_0_q8_1, div_ceil(w.n_out, 4))
                }
            }
            other => return Err(format!("unsupported matmul_q8_1 batched type {other:?}")),
        };
        // SAFETY: weight, Q8_1 activation, and f32 output device buffers satisfy batched Q5_K/Q8_0 GEMV ABI.
        unsafe {
            func.launch(
                (grid_x, 1, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut w_ptr as *mut _ as *mut c_void,
                    &mut xq as *mut _ as *mut c_void,
                    &mut y_ptr as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub fn matmul(&self, w: DevWeight, x_dev: u64, y_dev: u64, m: usize, force_gemv: bool) -> Result<(), String> {
        let mut w_ptr = self.weight_bufs[w.buf_idx].as_device_ptr();
        let mut x_ptr = x_dev;
        let mut y_ptr = y_dev;
        let mut m_i = m as i32;
        let mut n_i = w.n_out as i32;
        let mut k_i = w.k_in as i32;

        if self.use_trunk_q8_1
            && m <= 8
            && matches!(w.ty, GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::Q8_0)
        {
            self.quantize_q8_1(x_dev, self.x_q8_1.as_device_ptr(), m, w.k_in)?;
            return self.matmul_q8_1(w, self.x_q8_1.as_device_ptr(), x_dev, y_dev, m);
        }

        if m <= 16 || force_gemv {
            if w.ty == GgmlType::F32 {
                if self.use_f32_splitk && m <= 8 && (w.k_in & 3) == 0 {
                    // SAFETY: F32 weight and I/O device buffers match k_gemv_f32_f32 ABI.
                    return unsafe {
                        self.kernels.gemv_f32_f32.launch(
                            (w.n_out as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut w_ptr as *mut _ as *mut c_void,
                                &mut x_ptr as *mut _ as *mut c_void,
                                &mut y_ptr as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )
                    };
                }
                // SAFETY: F32 weight and I/O device buffers match k_gemv_f32_f32_batched ABI.
                return unsafe {
                    self.kernels.gemv_f32_f32_batched.launch(
                        (div_ceil(w.n_out, 4), m as u32, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w_ptr as *mut _ as *mut c_void,
                            &mut x_ptr as *mut _ as *mut c_void,
                            &mut y_ptr as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                };
            }
            if w.ty == GgmlType::BF16 && self.opt_trunk && m <= 8 && (w.k_in & 7) == 0 {
                if m == 1 {
                    if w.k_in <= 512 {
                        let mut add_i = 0i32;
                        // SAFETY: BF16 weight and f32 I/O buffers match k_gemv_bf16_f32_m1_add ABI.
                        return unsafe {
                            self.kernels.gemv_bf16_f32_m1_add.launch(
                                (div_ceil(w.n_out, 8), 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut [
                                    &mut w_ptr as *mut _ as *mut c_void,
                                    &mut x_ptr as *mut _ as *mut c_void,
                                    &mut y_ptr as *mut _ as *mut c_void,
                                    &mut n_i as *mut _ as *mut c_void,
                                    &mut k_i as *mut _ as *mut c_void,
                                    &mut add_i as *mut _ as *mut c_void,
                                ],
                            )
                        };
                    }
                    let (func, gx) = if self.opt_r2_hc {
                        (&self.kernels.gemv_bf16_f32_m1_3rows, div_ceil(w.n_out, 3))
                    } else {
                        (&self.kernels.gemv_bf16_f32_m1_vec, div_ceil(w.n_out, 2))
                    };
                    // SAFETY: BF16 weight and f32 I/O buffers match m=1 BF16 GEMV ABI.
                    return unsafe {
                        func.launch(
                            (gx, 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut w_ptr as *mut _ as *mut c_void,
                                &mut x_ptr as *mut _ as *mut c_void,
                                &mut y_ptr as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )
                    };
                }
                // SAFETY: BF16 weight and f32 I/O buffers match k_gemv_bf16_f32_vec ABI.
                return unsafe {
                    self.kernels.gemv_bf16_f32_vec.launch(
                        (div_ceil(w.n_out, 2), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w_ptr as *mut _ as *mut c_void,
                            &mut x_ptr as *mut _ as *mut c_void,
                            &mut y_ptr as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                };
            }
            let func = match w.ty {
                GgmlType::Q5_K => &self.kernels.gemv_q5_k_f32,
                GgmlType::Q6_K => &self.kernels.gemv_q6_k_f32,
                GgmlType::Q8_0 => {
                    if w.is_q8_0_soa {
                        &self.kernels.gemv_q8_0_soa_f32
                    } else {
                        &self.kernels.gemv_q8_0_f32
                    }
                }
                GgmlType::BF16 => &self.kernels.gemv_bf16_f32,
                other => return Err(format!("unsupported matmul weight type {other:?}")),
            };
            // SAFETY: weight and f32 I/O device buffers satisfy selected GEMV kernel ABI.
            unsafe {
                func.launch(
                    (div_ceil(w.n_out, 4), m as u32, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut w_ptr as *mut _ as *mut c_void,
                        &mut x_ptr as *mut _ as *mut c_void,
                        &mut y_ptr as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                    ],
                )
            }
        } else {
            let x_f16_ptr = self.x_f16_stage.as_device_ptr();
            self.f32_to_f16(x_ptr, x_f16_ptr, m * w.k_in)?;

            let row_w_bytes = w.ty.nbytes(w.k_in).map_err(|e| e.to_string())?;
            let max_rows_stage = (FP16_STAGE_BYTES / (w.k_in * 2)).max(1);
            let mut row_off = 0usize;
            while row_off < w.n_out {
                let n_sub = (w.n_out - row_off).min(max_rows_stage);
                let mut w_sub = w_ptr + (row_off * row_w_bytes) as u64;
                let mut w_f16_ptr = self.w_f16_stage.as_device_ptr();
                let mut n_sub_i = n_sub as i32;
                match w.ty {
                    GgmlType::Q5_K => unsafe {
                        // SAFETY: w_sub holds n_sub Q5_K rows and w_f16_stage holds >= n_sub * k_in f16s.
                        let nb = w.k_in >> 8;
                        self.kernels.dequant_q5_k_f16.launch(
                            (div_ceil(n_sub * nb, 8), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut w_sub as *mut _ as *mut c_void,
                                &mut w_f16_ptr as *mut _ as *mut c_void,
                                &mut n_sub_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    },
                    GgmlType::Q6_K => unsafe {
                        // SAFETY: w_sub holds n_sub Q6_K rows and w_f16_stage holds >= n_sub * k_in f16s.
                        let nb = w.k_in >> 8;
                        self.kernels.dequant_q6_k_f16.launch(
                            (div_ceil(n_sub * nb, 8), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut w_sub as *mut _ as *mut c_void,
                                &mut w_f16_ptr as *mut _ as *mut c_void,
                                &mut n_sub_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    },
                    GgmlType::Q8_0 => unsafe {
                        // SAFETY: w_sub/w_ptr holds Q8_0 rows and w_f16_stage holds >= n_sub * k_in f16s.
                        let nb = w.k_in >> 5;
                        if w.is_q8_0_soa {
                            let mut w_base = w_ptr;
                            let mut ro_i = row_off as i32;
                            let mut nt_i = w.n_out as i32;
                            self.kernels.dequant_q8_0_soa_f16.launch(
                                (div_ceil(n_sub * nb, 8), 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut [
                                    &mut w_base as *mut _ as *mut c_void,
                                    &mut w_f16_ptr as *mut _ as *mut c_void,
                                    &mut ro_i as *mut _ as *mut c_void,
                                    &mut nt_i as *mut _ as *mut c_void,
                                    &mut n_sub_i as *mut _ as *mut c_void,
                                    &mut k_i as *mut _ as *mut c_void,
                                ],
                            )?;
                        } else {
                            self.kernels.dequant_q8_0_f16.launch(
                                (div_ceil(n_sub * nb, 8), 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut [
                                    &mut w_sub as *mut _ as *mut c_void,
                                    &mut w_f16_ptr as *mut _ as *mut c_void,
                                    &mut n_sub_i as *mut _ as *mut c_void,
                                    &mut k_i as *mut _ as *mut c_void,
                                ],
                            )?;
                        }
                    },
                    GgmlType::BF16 => unsafe {
                        // SAFETY: w_sub holds n_sub * k_in BF16 values and w_f16_stage holds equal f16s.
                        let mut elems = (n_sub * w.k_in) as i32;
                        self.kernels.dequant_bf16_f16.launch(
                            (div_ceil(div_ceil(n_sub * w.k_in, 4) as usize, 256), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut w_sub as *mut _ as *mut c_void,
                                &mut w_f16_ptr as *mut _ as *mut c_void,
                                &mut elems as *mut _ as *mut c_void,
                            ],
                        )?;
                    },
                    GgmlType::F32 => {
                        if m <= 32 {
                            return self.matmul(w, x_dev, y_dev, m, true);
                        }
                        self.f32_to_f16(w_sub, w_f16_ptr, n_sub * w.k_in)?;
                    }
                    other => return Err(format!("unsupported batched weight type {other:?}")),
                }

                let c_sub = y_dev + (row_off * 4) as u64;
                self._cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    n_sub,
                    m,
                    w.k_in,
                    1.0,
                    w_f16_ptr,
                    w.k_in,
                    0,
                    x_f16_ptr,
                    w.k_in,
                    0,
                    0.0,
                    c_sub,
                    CUDA_R_32F,
                    w.n_out,
                    0,
                    1,
                    &self.stream,
                )?;
                row_off += n_sub;
            }
            Ok(())
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn matmul_iq_vram(
        &self,
        ty: GgmlType,
        w_ptr: u64,
        x_q8_1_or_f32: u64,
        is_q8_1: bool,
        x_already_f16: bool,
        y_dev: u64,
        m: usize,
        n_out: usize,
        k_in: usize,
        is_soa: bool,
    ) -> Result<(), String> {
        if m <= 8 && is_q8_1 {
            let mut wp = w_ptr;
            let mut xp = x_q8_1_or_f32;
            let mut yp = y_dev;
            let mut m_i = m as i32;
            let mut n_i = n_out as i32;
            let mut k_i = k_in as i32;
            let mut ks = self.d_ksigns_iq2xs.as_device_ptr();
            if is_soa {
                if matches!(ty, GgmlType::Q3_K | GgmlType::MXFP4) {
                    let func = if ty == GgmlType::Q3_K {
                        &self.kernels.gemv_q3_k_soa16_q8_1
                    } else {
                        &self.kernels.gemv_mxfp4_soa16_q8_1
                    };
                    // SAFETY: SoA16 Q3_K/MXFP4 weight, Q8_1 input, and f32 output device buffers match gridless SoA16 GEMV ABI.
                    return unsafe {
                        func.launch(
                            (div_ceil(n_out, 128), 1, 1),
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
                    };
                }
                let (func, mut gr) = match ty {
                    GgmlType::IQ2_XXS => (&self.kernels.gemv_iq2_xxs_soa16_q8_1, self.d_iq2xxs_grid.as_device_ptr()),
                    GgmlType::IQ2_XS => (&self.kernels.gemv_iq2_xs_soa16_q8_1, self.d_iq2xs_grid.as_device_ptr()),
                    GgmlType::IQ2_S => (&self.kernels.gemv_iq2_s_soa16_q8_1, self.d_iq2s_grid.as_device_ptr()),
                    GgmlType::IQ3_XXS => (&self.kernels.gemv_iq3_xxs_soa16_q8_1, self.d_iq3xxs_grid.as_device_ptr()),
                    GgmlType::IQ3_S => (&self.kernels.gemv_iq3_s_soa16_q8_1, self.d_iq3s_grid.as_device_ptr()),
                    GgmlType::IQ1_M => (&self.kernels.gemv_iq1_m_soa16_q8_1, self.d_iq1s_grid.as_device_ptr()),
                    other => return Err(format!("unsupported SoA16 IQ type {other:?}")),
                };
                // SAFETY: SoA16 IQ weight, Q8_1 input, output, and grid device buffers match SoA16 GEMV ABI.
                return unsafe {
                    func.launch(
                        (div_ceil(n_out, 128), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xp as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut gr as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                };
            }
            match ty {
                GgmlType::IQ2_XXS => unsafe {
                    // SAFETY: IQ2_XXS weight, Q8_1 input, output, and lookup table device buffers match GEMV ABI.
                    let mut gr = self.d_iq2xxs_grid.as_device_ptr();
                    self.kernels.gemv_iq2_xxs_q8_1.launch(
                        (div_ceil(n_out, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xp as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut gr as *mut _ as *mut c_void,
                            &mut ks as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                },
                GgmlType::IQ2_XS => unsafe {
                    // SAFETY: IQ2_XS weight, Q8_1 input, output, and lookup table device buffers match GEMV ABI.
                    let mut gr = self.d_iq2xs_grid.as_device_ptr();
                    self.kernels.gemv_iq2_xs_q8_1.launch(
                        (div_ceil(n_out, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xp as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut gr as *mut _ as *mut c_void,
                            &mut ks as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                },
                GgmlType::IQ2_S => unsafe {
                    // SAFETY: IQ2_S weight, Q8_1 input, output, and lookup table device buffers match GEMV ABI.
                    let mut gr = self.d_iq2s_grid.as_device_ptr();
                    self.kernels.gemv_iq2_s_q8_1.launch(
                        (div_ceil(n_out, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xp as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut gr as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                },
                GgmlType::IQ3_XXS => unsafe {
                    // SAFETY: IQ3_XXS weight, Q8_1 input, output, and lookup table device buffers match GEMV ABI.
                    let mut gr = self.d_iq3xxs_grid.as_device_ptr();
                    self.kernels.gemv_iq3_xxs_q8_1.launch(
                        (div_ceil(n_out, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xp as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut gr as *mut _ as *mut c_void,
                            &mut ks as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                },
                GgmlType::IQ3_S => unsafe {
                    // SAFETY: IQ3_S weight, Q8_1 input, output, and lookup table device buffers match k_gemv_iq3_s_q8_1 ABI.
                    let mut gr = self.d_iq3s_grid.as_device_ptr();
                    self.kernels.gemv_iq3_s_q8_1.launch(
                        (div_ceil(n_out, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xp as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut gr as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                },
                GgmlType::Q3_K => unsafe {
                    // SAFETY: Q3_K weight, Q8_1 input, and output device buffers match k_gemv_q3_k_q8_1 ABI.
                    self.kernels.gemv_q3_k_q8_1.launch(
                        (div_ceil(n_out, 8), 1, 1),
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
                },
                GgmlType::MXFP4 => unsafe {
                    // SAFETY: MXFP4 weight, Q8_1 input, and output device buffers match k_gemv_mxfp4_q8_1 ABI.
                    self.kernels.gemv_mxfp4_q8_1.launch(
                        (div_ceil(n_out, 8), 1, 1),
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
                },
                GgmlType::IQ1_M => unsafe {
                    // SAFETY: IQ1_M weight, Q8_1 input, output, and lookup table device buffers match GEMV ABI.
                    let mut gr = self.d_iq1s_grid.as_device_ptr();
                    self.kernels.gemv_iq1_m_q8_1.launch(
                        (div_ceil(n_out, 16), 1, 1),
                        (512, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xp as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut gr as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                },
                other => Err(format!("unsupported IQ type {other:?}")),
            }
        } else {
            let mut wp = w_ptr;
            let mut wf = self.w_f16_stage.as_device_ptr();
            let mut n_i = n_out as i32;
            let mut k_i = k_in as i32;
            let mut ks = self.d_ksigns_iq2xs.as_device_ptr();
            let nb = k_in >> 8;
            if is_soa {
                let n_tile_blks = (n_out >> 4) * nb;
                if matches!(ty, GgmlType::Q3_K | GgmlType::MXFP4) {
                    let func = if ty == GgmlType::Q3_K {
                        &self.kernels.dequant_q3_k_soa16_f16
                    } else {
                        &self.kernels.dequant_mxfp4_soa16_f16
                    };
                    // SAFETY: SoA16 Q3_K/MXFP4 weight and w_f16_stage match gridless SoA16 dequant kernel ABI.
                    unsafe {
                        func.launch(
                            (div_ceil(n_tile_blks, 8), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut wf as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                } else {
                    let (func, mut gr) = match ty {
                        GgmlType::IQ2_XXS => (&self.kernels.dequant_iq2_xxs_soa16_f16, self.d_iq2xxs_grid.as_device_ptr()),
                        GgmlType::IQ2_XS => (&self.kernels.dequant_iq2_xs_soa16_f16, self.d_iq2xs_grid.as_device_ptr()),
                        GgmlType::IQ2_S => (&self.kernels.dequant_iq2_s_soa16_f16, self.d_iq2s_grid.as_device_ptr()),
                        GgmlType::IQ3_XXS => (&self.kernels.dequant_iq3_xxs_soa16_f16, self.d_iq3xxs_grid.as_device_ptr()),
                        GgmlType::IQ3_S => (&self.kernels.dequant_iq3_s_soa16_f16, self.d_iq3s_grid.as_device_ptr()),
                        GgmlType::IQ1_M => (&self.kernels.dequant_iq1_m_soa16_f16, self.d_iq1s_grid.as_device_ptr()),
                        other => return Err(format!("unsupported SoA16 IQ type {other:?}")),
                    };
                    // SAFETY: SoA16 IQ weight, w_f16_stage, and grid device buffers match SoA16 dequant kernel ABI.
                    unsafe {
                        func.launch(
                            (div_ceil(n_tile_blks, 8), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut wf as *mut _ as *mut c_void,
                                &mut gr as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                }
            } else {
                match ty {
                    GgmlType::IQ2_XXS => unsafe {
                        // SAFETY: IQ2_XXS weight, w_f16_stage, and lookup table buffers match dequant kernel ABI.
                        let mut gr = self.d_iq2xxs_grid.as_device_ptr();
                        self.kernels.dequant_iq2_xxs_f16.launch(
                            (div_ceil(n_out * nb, 8), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut wf as *mut _ as *mut c_void,
                                &mut gr as *mut _ as *mut c_void,
                                &mut ks as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    },
                    GgmlType::IQ2_XS => unsafe {
                        // SAFETY: IQ2_XS weight, w_f16_stage, and lookup table buffers match dequant kernel ABI.
                        let mut gr = self.d_iq2xs_grid.as_device_ptr();
                        self.kernels.dequant_iq2_xs_f16.launch(
                            (div_ceil(n_out * nb, 8), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut wf as *mut _ as *mut c_void,
                                &mut gr as *mut _ as *mut c_void,
                                &mut ks as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    },
                    GgmlType::IQ2_S => unsafe {
                        // SAFETY: IQ2_S weight, w_f16_stage, and lookup table buffers match dequant kernel ABI.
                        let mut gr = self.d_iq2s_grid.as_device_ptr();
                        self.kernels.dequant_iq2_s_f16.launch(
                            (div_ceil(n_out * nb, 8), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut wf as *mut _ as *mut c_void,
                                &mut gr as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    },
                    GgmlType::IQ3_XXS => unsafe {
                        // SAFETY: IQ3_XXS weight, w_f16_stage, and lookup table buffers match dequant kernel ABI.
                        let mut gr = self.d_iq3xxs_grid.as_device_ptr();
                        self.kernels.dequant_iq3_xxs_f16.launch(
                            (div_ceil(n_out * nb, 8), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut wf as *mut _ as *mut c_void,
                                &mut gr as *mut _ as *mut c_void,
                                &mut ks as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    },
                    GgmlType::IQ3_S => unsafe {
                        // SAFETY: IQ3_S weight, w_f16_stage, and lookup table buffers match k_dequant_iq3_s_f16 ABI.
                        let mut gr = self.d_iq3s_grid.as_device_ptr();
                        self.kernels.dequant_iq3_s_f16.launch(
                            (div_ceil(n_out * nb, 8), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut wf as *mut _ as *mut c_void,
                                &mut gr as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    },
                    GgmlType::Q3_K => unsafe {
                        // SAFETY: Q3_K weight and w_f16_stage match k_dequant_q3_k_f16 ABI.
                        self.kernels.dequant_q3_k_f16.launch(
                            (div_ceil(n_out * nb, 8), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut wf as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    },
                    GgmlType::MXFP4 => unsafe {
                        // SAFETY: MXFP4 weight and w_f16_stage match k_dequant_mxfp4_f16 ABI.
                        self.kernels.dequant_mxfp4_f16.launch(
                            (div_ceil(n_out * nb, 8), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut wf as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    },
                    GgmlType::IQ1_M => unsafe {
                        // SAFETY: IQ1_M weight, w_f16_stage, and lookup table buffers match dequant kernel ABI.
                        let mut gr = self.d_iq1s_grid.as_device_ptr();
                        self.kernels.dequant_iq1_m_f16.launch(
                            (div_ceil(n_out * nb, 16), 1, 1),
                            (512, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut wf as *mut _ as *mut c_void,
                                &mut gr as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    },
                    other => return Err(format!("unsupported IQ type {other:?}")),
                }
            }
            let xf = self.x_f16_stage.as_device_ptr();
            if !x_already_f16 {
                self.f32_to_f16(x_q8_1_or_f32, xf, m * k_in)?;
            }
            self._cublas.gemm_f16_tn_f32(wf, xf, y_dev, m, n_out, k_in, &self.stream)
        }
    }

    pub fn launch_moe6_gate_up_swiglu(
        &self,
        ty: GgmlType,
        g_ptrs: &[u64; 6],
        u_ptrs: &[u64; 6],
        n_hits: usize,
        ff_exp: usize,
        k_in: usize,
        clamp: f32,
    ) -> Result<(), String> {
        let (mut g0, mut g1, mut g2, mut g3, mut g4, mut g5) = (g_ptrs[0], g_ptrs[1], g_ptrs[2], g_ptrs[3], g_ptrs[4], g_ptrs[5]);
        let (mut u0, mut u1, mut u2, mut u3, mut u4, mut u5) = (u_ptrs[0], u_ptrs[1], u_ptrs[2], u_ptrs[3], u_ptrs[4], u_ptrs[5]);
        let mut xq = self.gpu_moe_q8_x.as_device_ptr();
        let mut mid = self.gpu_moe_gate.as_device_ptr();
        let mut nh_i = n_hits as i32;
        let mut ff_i = ff_exp as i32;
        let mut k_i = k_in as i32;
        let mut cl = clamp;
        if matches!(ty, GgmlType::Q3_K | GgmlType::MXFP4) {
            let func = if ty == GgmlType::Q3_K {
                &self.kernels.moe6_q3_k_gate_up_swiglu
            } else {
                &self.kernels.moe6_mxfp4_gate_up_swiglu
            };
            // SAFETY: up to 6 resident Q3_K/MXFP4 expert gate/up pointers and Q8_1/gate scratch match gridless moe6 gate_up_swiglu ABI.
            return unsafe {
                func.launch(
                    (div_ceil(ff_exp, 8), n_hits as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut g0 as *mut _ as *mut c_void, &mut g1 as *mut _ as *mut c_void, &mut g2 as *mut _ as *mut c_void,
                        &mut g3 as *mut _ as *mut c_void, &mut g4 as *mut _ as *mut c_void, &mut g5 as *mut _ as *mut c_void,
                        &mut u0 as *mut _ as *mut c_void, &mut u1 as *mut _ as *mut c_void, &mut u2 as *mut _ as *mut c_void,
                        &mut u3 as *mut _ as *mut c_void, &mut u4 as *mut _ as *mut c_void, &mut u5 as *mut _ as *mut c_void,
                        &mut xq as *mut _ as *mut c_void, &mut mid as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void, &mut ff_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void,
                    ],
                )
            };
        }
        let (func, mut gr, grid_x, block_x) = match ty {
            GgmlType::IQ2_XXS => (
                &self.kernels.moe6_iq2_xxs_gate_up_swiglu,
                self.d_iq2xxs_grid.as_device_ptr(),
                div_ceil(ff_exp, 8),
                256u32,
            ),
            GgmlType::IQ2_XS => (
                &self.kernels.moe6_iq2_xs_gate_up_swiglu,
                self.d_iq2xs_grid.as_device_ptr(),
                div_ceil(ff_exp, 8),
                256u32,
            ),
            GgmlType::IQ2_S => (
                &self.kernels.moe6_iq2_s_gate_up_swiglu,
                self.d_iq2s_grid.as_device_ptr(),
                div_ceil(ff_exp, 8),
                256u32,
            ),
            GgmlType::IQ3_XXS => (
                &self.kernels.moe6_iq3_xxs_gate_up_swiglu,
                self.d_iq3xxs_grid.as_device_ptr(),
                div_ceil(ff_exp, 8),
                256u32,
            ),
            GgmlType::IQ3_S => (
                &self.kernels.moe6_iq3_s_gate_up_swiglu,
                self.d_iq3s_grid.as_device_ptr(),
                div_ceil(ff_exp, 8),
                256u32,
            ),
            GgmlType::IQ1_M => (
                &self.kernels.moe6_iq1_m_gate_up_swiglu,
                self.d_iq1s_grid.as_device_ptr(),
                div_ceil(ff_exp, 32),
                512u32,
            ),
            other => return Err(format!("unsupported moe6 IQ type {other:?}")),
        };
        // SAFETY: up to 6 resident expert gate/up pointers and Q8_1/gate scratch match moe6 gate_up_swiglu ABI.
        unsafe {
            func.launch(
                (grid_x, n_hits as u32, 1),
                (block_x, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut g0 as *mut _ as *mut c_void, &mut g1 as *mut _ as *mut c_void, &mut g2 as *mut _ as *mut c_void,
                    &mut g3 as *mut _ as *mut c_void, &mut g4 as *mut _ as *mut c_void, &mut g5 as *mut _ as *mut c_void,
                    &mut u0 as *mut _ as *mut c_void, &mut u1 as *mut _ as *mut c_void, &mut u2 as *mut _ as *mut c_void,
                    &mut u3 as *mut _ as *mut c_void, &mut u4 as *mut _ as *mut c_void, &mut u5 as *mut _ as *mut c_void,
                    &mut xq as *mut _ as *mut c_void, &mut mid as *mut _ as *mut c_void,
                    &mut gr as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void, &mut ff_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub fn launch_moe6_down_add(
        &self,
        ty: GgmlType,
        d_ptrs: &[u64; 6],
        weights: &[f32; 6],
        n_hits: usize,
        n_out: usize,
        k_in: usize,
        dst_cur: u64,
    ) -> Result<(), String> {
        let (mut d0, mut d1, mut d2, mut d3, mut d4, mut d5) = (d_ptrs[0], d_ptrs[1], d_ptrs[2], d_ptrs[3], d_ptrs[4], d_ptrs[5]);
        let (mut w0, mut w1, mut w2, mut w3, mut w4, mut w5) = (weights[0], weights[1], weights[2], weights[3], weights[4], weights[5]);
        let mut midq = self.gpu_moe_q8_mid.as_device_ptr();
        let mut dst = dst_cur;
        let mut nh_i = n_hits as i32;
        let mut n_i = n_out as i32;
        let mut k_i = k_in as i32;
        if matches!(ty, GgmlType::Q3_K | GgmlType::MXFP4) {
            let func = if ty == GgmlType::Q3_K {
                &self.kernels.moe6_q3_k_down_add
            } else {
                &self.kernels.moe6_mxfp4_down_add
            };
            // SAFETY: up to 6 resident Q3_K/MXFP4 expert down pointers and Q8_1/output buffers match gridless moe6 down_add ABI.
            return unsafe {
                func.launch(
                    (div_ceil(n_out, 16), n_hits as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut d0 as *mut _ as *mut c_void, &mut d1 as *mut _ as *mut c_void, &mut d2 as *mut _ as *mut c_void,
                        &mut d3 as *mut _ as *mut c_void, &mut d4 as *mut _ as *mut c_void, &mut d5 as *mut _ as *mut c_void,
                        &mut w0 as *mut _ as *mut c_void, &mut w1 as *mut _ as *mut c_void, &mut w2 as *mut _ as *mut c_void,
                        &mut w3 as *mut _ as *mut c_void, &mut w4 as *mut _ as *mut c_void, &mut w5 as *mut _ as *mut c_void,
                        &mut midq as *mut _ as *mut c_void, &mut dst as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void, &mut n_i as *mut _ as *mut c_void, &mut k_i as *mut _ as *mut c_void,
                    ],
                )
            };
        }
        let (func, mut gr, grid_x, block_x) = match ty {
            GgmlType::IQ2_XXS => (
                &self.kernels.moe6_iq2_xxs_down_add,
                self.d_iq2xxs_grid.as_device_ptr(),
                div_ceil(n_out, 16),
                256u32,
            ),
            GgmlType::IQ2_XS => (
                &self.kernels.moe6_iq2_xs_down_add,
                self.d_iq2xs_grid.as_device_ptr(),
                div_ceil(n_out, 16),
                256u32,
            ),
            GgmlType::IQ2_S => (
                &self.kernels.moe6_iq2_s_down_add,
                self.d_iq2s_grid.as_device_ptr(),
                div_ceil(n_out, 16),
                256u32,
            ),
            GgmlType::IQ3_XXS => (
                &self.kernels.moe6_iq3_xxs_down_add,
                self.d_iq3xxs_grid.as_device_ptr(),
                div_ceil(n_out, 16),
                256u32,
            ),
            GgmlType::IQ3_S => (
                &self.kernels.moe6_iq3_s_down_add,
                self.d_iq3s_grid.as_device_ptr(),
                div_ceil(n_out, 16),
                256u32,
            ),
            GgmlType::IQ1_M => (
                &self.kernels.moe6_iq1_m_down_add,
                self.d_iq1s_grid.as_device_ptr(),
                div_ceil(n_out, 32),
                512u32,
            ),
            other => return Err(format!("unsupported moe6 IQ type {other:?}")),
        };
        // SAFETY: up to 6 resident expert down pointers and Q8_1/output buffers match moe6 down_add ABI.
        unsafe {
            func.launch(
                (grid_x, n_hits as u32, 1),
                (block_x, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut d0 as *mut _ as *mut c_void, &mut d1 as *mut _ as *mut c_void, &mut d2 as *mut _ as *mut c_void,
                    &mut d3 as *mut _ as *mut c_void, &mut d4 as *mut _ as *mut c_void, &mut d5 as *mut _ as *mut c_void,
                    &mut w0 as *mut _ as *mut c_void, &mut w1 as *mut _ as *mut c_void, &mut w2 as *mut _ as *mut c_void,
                    &mut w3 as *mut _ as *mut c_void, &mut w4 as *mut _ as *mut c_void, &mut w5 as *mut _ as *mut c_void,
                    &mut midq as *mut _ as *mut c_void, &mut dst as *mut _ as *mut c_void,
                    &mut gr as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void, &mut n_i as *mut _ as *mut c_void, &mut k_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe6_gate_up_swiglu_q8(
        &self,
        ty: GgmlType,
        g_ptrs: &[u64; 6],
        u_ptrs: &[u64; 6],
        n_hits: usize,
        ff_exp: usize,
        k_in: usize,
        clamp: f32,
        is_soa: bool,
    ) -> Result<(), String> {
        let (mut g0, mut g1, mut g2, mut g3, mut g4, mut g5) = (g_ptrs[0], g_ptrs[1], g_ptrs[2], g_ptrs[3], g_ptrs[4], g_ptrs[5]);
        let (mut u0, mut u1, mut u2, mut u3, mut u4, mut u5) = (u_ptrs[0], u_ptrs[1], u_ptrs[2], u_ptrs[3], u_ptrs[4], u_ptrs[5]);
        let mut xq = self.gpu_moe_q8_x.as_device_ptr();
        let mut midq = self.gpu_moe_q8_mid.as_device_ptr();
        let mut nh_i = n_hits as i32;
        let mut ff_i = ff_exp as i32;
        let mut k_i = k_in as i32;
        let mut cl = clamp;
        if is_soa {
            let grid_x = (n_hits * (ff_exp >> 6)).min(272).max(1) as u32;
            if matches!(ty, GgmlType::Q3_K | GgmlType::MXFP4) {
                let func = if ty == GgmlType::Q3_K {
                    &self.kernels.moe6_q3_k_soa16_gate_up_swiglu_q8
                } else {
                    &self.kernels.moe6_mxfp4_soa16_gate_up_swiglu_q8
                };
                // SAFETY: SoA16 resident Q3_K/MXFP4 expert gate/up pointers and Q8_1 buffers match gridless SoA16 gate_up_swiglu_q8 ABI.
                return unsafe {
                    func.launch(
                        (grid_x, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut g0 as *mut _ as *mut c_void, &mut g1 as *mut _ as *mut c_void, &mut g2 as *mut _ as *mut c_void,
                            &mut g3 as *mut _ as *mut c_void, &mut g4 as *mut _ as *mut c_void, &mut g5 as *mut _ as *mut c_void,
                            &mut u0 as *mut _ as *mut c_void, &mut u1 as *mut _ as *mut c_void, &mut u2 as *mut _ as *mut c_void,
                            &mut u3 as *mut _ as *mut c_void, &mut u4 as *mut _ as *mut c_void, &mut u5 as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void, &mut midq as *mut _ as *mut c_void,
                            &mut nh_i as *mut _ as *mut c_void, &mut ff_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void,
                        ],
                    )
                };
            }
            let (func, mut gr) = match ty {
                GgmlType::IQ1_M => (&self.kernels.moe6_iq1_m_soa16_gate_up_swiglu_q8, self.d_iq1s_grid.as_device_ptr()),
                GgmlType::IQ2_XXS => (&self.kernels.moe6_iq2_xxs_soa16_gate_up_swiglu_q8, self.d_iq2xxs_grid.as_device_ptr()),
                GgmlType::IQ2_XS => (&self.kernels.moe6_iq2_xs_soa16_gate_up_swiglu_q8, self.d_iq2xs_grid.as_device_ptr()),
                GgmlType::IQ2_S => (&self.kernels.moe6_iq2_s_soa16_gate_up_swiglu_q8, self.d_iq2s_grid.as_device_ptr()),
                GgmlType::IQ3_XXS => (&self.kernels.moe6_iq3_xxs_soa16_gate_up_swiglu_q8, self.d_iq3xxs_grid.as_device_ptr()),
                GgmlType::IQ3_S => (&self.kernels.moe6_iq3_s_soa16_gate_up_swiglu_q8, self.d_iq3s_grid.as_device_ptr()),
                other => return Err(format!("unsupported SoA16 moe6 gate IQ type {other:?}")),
            };
            // SAFETY: SoA16 resident expert gate/up pointers and Q8_1 buffers match moe6 SoA16 gate_up_swiglu ABI.
            return unsafe {
                func.launch(
                    (grid_x, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut g0 as *mut _ as *mut c_void, &mut g1 as *mut _ as *mut c_void, &mut g2 as *mut _ as *mut c_void,
                        &mut g3 as *mut _ as *mut c_void, &mut g4 as *mut _ as *mut c_void, &mut g5 as *mut _ as *mut c_void,
                        &mut u0 as *mut _ as *mut c_void, &mut u1 as *mut _ as *mut c_void, &mut u2 as *mut _ as *mut c_void,
                        &mut u3 as *mut _ as *mut c_void, &mut u4 as *mut _ as *mut c_void, &mut u5 as *mut _ as *mut c_void,
                        &mut xq as *mut _ as *mut c_void, &mut midq as *mut _ as *mut c_void,
                        &mut gr as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void, &mut ff_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void,
                    ],
                )
            };
        }
        if ty != GgmlType::IQ1_M {
            self.launch_moe6_gate_up_swiglu(ty, g_ptrs, u_ptrs, n_hits, ff_exp, k_in, clamp)?;
            return self.quantize_q8_1(self.gpu_moe_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), n_hits, ff_exp);
        }
        let mut gr = self.d_iq1s_grid.as_device_ptr();
        let total_tiles = n_hits * (ff_exp >> 5);
        let grid_x = (total_tiles.min(136)).max(1) as u32;
        let func = if self.opt_r2_moe6 {
            &self.kernels.moe6_iq1_m_gate_up_swiglu_q8_r2
        } else {
            &self.kernels.moe6_iq1_m_gate_up_swiglu_q8
        };
        // SAFETY: IQ1_M expert gate/up pointers and Q8_1 buffers match moe6_iq1_m_gate_up_swiglu_q8 ABI.
        unsafe {
            func.launch(
                (grid_x, 1, 1),
                (512, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut g0 as *mut _ as *mut c_void, &mut g1 as *mut _ as *mut c_void, &mut g2 as *mut _ as *mut c_void,
                    &mut g3 as *mut _ as *mut c_void, &mut g4 as *mut _ as *mut c_void, &mut g5 as *mut _ as *mut c_void,
                    &mut u0 as *mut _ as *mut c_void, &mut u1 as *mut _ as *mut c_void, &mut u2 as *mut _ as *mut c_void,
                    &mut u3 as *mut _ as *mut c_void, &mut u4 as *mut _ as *mut c_void, &mut u5 as *mut _ as *mut c_void,
                    &mut xq as *mut _ as *mut c_void, &mut midq as *mut _ as *mut c_void,
                    &mut gr as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void, &mut ff_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe6_down_add_opt(
        &self,
        ty: GgmlType,
        d_ptrs: &[u64; 6],
        weights: &[f32; 6],
        n_hits: usize,
        n_out: usize,
        k_in: usize,
        dst_cur: u64,
        is_soa: bool,
    ) -> Result<(), String> {
        let (mut d0, mut d1, mut d2, mut d3, mut d4, mut d5) = (d_ptrs[0], d_ptrs[1], d_ptrs[2], d_ptrs[3], d_ptrs[4], d_ptrs[5]);
        let (mut w0, mut w1, mut w2, mut w3, mut w4, mut w5) = (weights[0], weights[1], weights[2], weights[3], weights[4], weights[5]);
        let mut midq = self.gpu_moe_q8_mid.as_device_ptr();
        let mut tmp_down = self.gpu_moe_down.as_device_ptr();
        let mut dst = dst_cur;
        let mut nh_i = n_hits as i32;
        let mut n_i = n_out as i32;
        let mut k_i = k_in as i32;

        if is_soa && matches!(ty, GgmlType::Q3_K | GgmlType::MXFP4) {
            let func = if ty == GgmlType::Q3_K {
                &self.kernels.moe6_q3_k_soa16_down_p4
            } else {
                &self.kernels.moe6_mxfp4_soa16_down_p4
            };
            let grid_x = (n_hits * div_ceil(n_out, 128) as usize).min(272).max(1) as u32;
            // SAFETY: SoA16 Q3_K/MXFP4 expert down pointers, Q8_1 mid, and tmp_down/dst buffers match down_p4 + reduce_add ABIs.
            return unsafe {
                func.launch(
                    (grid_x, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut d0 as *mut _ as *mut c_void, &mut d1 as *mut _ as *mut c_void, &mut d2 as *mut _ as *mut c_void,
                        &mut d3 as *mut _ as *mut c_void, &mut d4 as *mut _ as *mut c_void, &mut d5 as *mut _ as *mut c_void,
                        &mut w0 as *mut _ as *mut c_void, &mut w1 as *mut _ as *mut c_void, &mut w2 as *mut _ as *mut c_void,
                        &mut w3 as *mut _ as *mut c_void, &mut w4 as *mut _ as *mut c_void, &mut w5 as *mut _ as *mut c_void,
                        &mut midq as *mut _ as *mut c_void, &mut tmp_down as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void, &mut n_i as *mut _ as *mut c_void, &mut k_i as *mut _ as *mut c_void,
                    ],
                )?;
                self.kernels.moe6_reduce_add.launch(
                    (div_ceil(n_out >> 2, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut dst as *mut _ as *mut c_void,
                        &mut tmp_down as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                    ],
                )
            };
        }

        if is_soa
            && matches!(
                ty,
                GgmlType::IQ1_M
                    | GgmlType::IQ2_XXS
                    | GgmlType::IQ2_XS
                    | GgmlType::IQ2_S
                    | GgmlType::IQ3_XXS
                    | GgmlType::IQ3_S
            )
        {
            let (func, mut gr) = match ty {
                GgmlType::IQ1_M => (&self.kernels.moe6_iq1_m_soa16_down_p4, self.d_iq1s_grid.as_device_ptr()),
                GgmlType::IQ2_XXS => (&self.kernels.moe6_iq2_xxs_soa16_down_p4, self.d_iq2xxs_grid.as_device_ptr()),
                GgmlType::IQ2_XS => (&self.kernels.moe6_iq2_xs_soa16_down_p4, self.d_iq2xs_grid.as_device_ptr()),
                GgmlType::IQ2_S => (&self.kernels.moe6_iq2_s_soa16_down_p4, self.d_iq2s_grid.as_device_ptr()),
                GgmlType::IQ3_XXS => (&self.kernels.moe6_iq3_xxs_soa16_down_p4, self.d_iq3xxs_grid.as_device_ptr()),
                GgmlType::IQ3_S => (&self.kernels.moe6_iq3_s_soa16_down_p4, self.d_iq3s_grid.as_device_ptr()),
                _ => unreachable!(),
            };
            let grid_x = (n_hits * div_ceil(n_out, 128) as usize).min(272).max(1) as u32;
            let block_x = 256u32;
            // SAFETY: SoA16 resident expert down pointers, Q8_1 mid, and tmp_down/dst buffers match down_p4 + reduce_add ABIs.
            return unsafe {
                func.launch(
                    (grid_x, 1, 1),
                    (block_x, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut d0 as *mut _ as *mut c_void, &mut d1 as *mut _ as *mut c_void, &mut d2 as *mut _ as *mut c_void,
                        &mut d3 as *mut _ as *mut c_void, &mut d4 as *mut _ as *mut c_void, &mut d5 as *mut _ as *mut c_void,
                        &mut w0 as *mut _ as *mut c_void, &mut w1 as *mut _ as *mut c_void, &mut w2 as *mut _ as *mut c_void,
                        &mut w3 as *mut _ as *mut c_void, &mut w4 as *mut _ as *mut c_void, &mut w5 as *mut _ as *mut c_void,
                        &mut midq as *mut _ as *mut c_void, &mut tmp_down as *mut _ as *mut c_void,
                        &mut gr as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void, &mut n_i as *mut _ as *mut c_void, &mut k_i as *mut _ as *mut c_void,
                    ],
                )?;
                self.kernels.moe6_reduce_add.launch(
                    (div_ceil(n_out >> 2, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut dst as *mut _ as *mut c_void,
                        &mut tmp_down as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                    ],
                )
            };
        }

        if self.opt_r2_moe6 && matches!(ty, GgmlType::IQ1_M | GgmlType::IQ2_XXS | GgmlType::IQ2_XS) {
            let (func, mut gr, grid_x, block_x) = match ty {
                GgmlType::IQ1_M => (
                    &self.kernels.moe6_iq1_m_down_p4_r2,
                    self.d_iq1s_grid.as_device_ptr(),
                    (n_hits * div_ceil(n_out, 64) as usize).min(136).max(1) as u32,
                    512u32,
                ),
                GgmlType::IQ2_XXS => (
                    &self.kernels.moe6_iq2_xxs_down_p4_r2,
                    self.d_iq2xxs_grid.as_device_ptr(),
                    (n_hits * div_ceil(n_out, 32) as usize).min(272).max(1) as u32,
                    256u32,
                ),
                GgmlType::IQ2_XS => (
                    &self.kernels.moe6_iq2_xs_down_p4_r2,
                    self.d_iq2xs_grid.as_device_ptr(),
                    (n_hits * div_ceil(n_out, 32) as usize).min(272).max(1) as u32,
                    256u32,
                ),
                _ => unreachable!(),
            };
            // SAFETY: resident expert down pointers, Q8_1 mid, and tmp_down/dst buffers match r2 down_p4 + reduce_add ABIs.
            return unsafe {
                func.launch(
                    (grid_x, 1, 1),
                    (block_x, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut d0 as *mut _ as *mut c_void, &mut d1 as *mut _ as *mut c_void, &mut d2 as *mut _ as *mut c_void,
                        &mut d3 as *mut _ as *mut c_void, &mut d4 as *mut _ as *mut c_void, &mut d5 as *mut _ as *mut c_void,
                        &mut w0 as *mut _ as *mut c_void, &mut w1 as *mut _ as *mut c_void, &mut w2 as *mut _ as *mut c_void,
                        &mut w3 as *mut _ as *mut c_void, &mut w4 as *mut _ as *mut c_void, &mut w5 as *mut _ as *mut c_void,
                        &mut midq as *mut _ as *mut c_void, &mut tmp_down as *mut _ as *mut c_void,
                        &mut gr as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void, &mut n_i as *mut _ as *mut c_void, &mut k_i as *mut _ as *mut c_void,
                    ],
                )?;
                self.kernels.moe6_reduce_add.launch(
                    (div_ceil(n_out >> 2, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut dst as *mut _ as *mut c_void,
                        &mut tmp_down as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                    ],
                )
            };
        }

        if ty != GgmlType::IQ1_M {
            return self.launch_moe6_down_add(ty, d_ptrs, weights, n_hits, n_out, k_in, dst_cur);
        }
        let mut gr = self.d_iq1s_grid.as_device_ptr();
        let grid_x = (n_hits * div_ceil(n_out, 64) as usize).min(136).max(1) as u32;
        // SAFETY: IQ1_M down pointers, Q8_1 mid, and tmp_down/dst buffers match down_add_p4 + reduce_add ABIs.
        unsafe {
            self.kernels.moe6_iq1_m_down_add_p4.launch(
                (grid_x, 1, 1),
                (512, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut d0 as *mut _ as *mut c_void, &mut d1 as *mut _ as *mut c_void, &mut d2 as *mut _ as *mut c_void,
                    &mut d3 as *mut _ as *mut c_void, &mut d4 as *mut _ as *mut c_void, &mut d5 as *mut _ as *mut c_void,
                    &mut w0 as *mut _ as *mut c_void, &mut w1 as *mut _ as *mut c_void, &mut w2 as *mut _ as *mut c_void,
                    &mut w3 as *mut _ as *mut c_void, &mut w4 as *mut _ as *mut c_void, &mut w5 as *mut _ as *mut c_void,
                    &mut midq as *mut _ as *mut c_void, &mut tmp_down as *mut _ as *mut c_void,
                    &mut gr as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void, &mut n_i as *mut _ as *mut c_void, &mut k_i as *mut _ as *mut c_void,
                ],
            )?;
            self.kernels.moe6_reduce_add.launch(
                (div_ceil(n_out >> 2, 256), 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut dst as *mut _ as *mut c_void,
                    &mut tmp_down as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_moe6_full(
        &self,
        gate_ty: GgmlType,
        down_ty: GgmlType,
        g_ptrs: &[u64; 6],
        u_ptrs: &[u64; 6],
        d_ptrs: &[u64; 6],
        weights: &[f32; 6],
        n_hits: usize,
        ff_exp: usize,
        d: usize,
        clamp: f32,
        dst_cur: u64,
        is_soa: bool,
    ) -> Result<(), String> {
        if is_soa || self.opt_moe6 > 0 {
            self.launch_moe6_gate_up_swiglu_q8(gate_ty, g_ptrs, u_ptrs, n_hits, ff_exp, d, clamp, is_soa)?;
            self.launch_moe6_down_add_opt(down_ty, d_ptrs, weights, n_hits, d, ff_exp, dst_cur, is_soa)
        } else {
            self.launch_moe6_gate_up_swiglu(gate_ty, g_ptrs, u_ptrs, n_hits, ff_exp, d, clamp)?;
            self.quantize_q8_1(self.gpu_moe_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), n_hits, ff_exp)?;
            self.launch_moe6_down_add(down_ty, d_ptrs, weights, n_hits, d, ff_exp, dst_cur)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_grouped_full(
        &self,
        gate_ty: GgmlType,
        down_ty: GgmlType,
        descs_dev: u64,
        n_descs: usize,
        ff_exp: usize,
        d: usize,
        clamp: f32,
        dst_cur: u64,
        is_soa: bool,
    ) -> Result<(), String> {
        if n_descs == 0 {
            return Ok(());
        }
        let mut dp = descs_dev;
        let mut xq = self.gpu_moe_q8_x.as_device_ptr();
        let mut midq = self.gpu_moe_q8_mid.as_device_ptr();
        let mut dst = dst_cur;
        let mut nd_i = n_descs as i32;
        let mut ff_i = ff_exp as i32;
        let mut d_i = d as i32;
        let mut cl = clamp;

        if matches!(gate_ty, GgmlType::Q3_K | GgmlType::MXFP4) {
            let (gu_fn, gu_grid, gu_blk) = if is_soa {
                let f = if gate_ty == GgmlType::Q3_K {
                    &self.kernels.moe_grouped_q3_k_soa16_gate_up_swiglu_q8
                } else {
                    &self.kernels.moe_grouped_mxfp4_soa16_gate_up_swiglu_q8
                };
                (f, (n_descs * (ff_exp >> 6)).min(272).max(1) as u32, 256u32)
            } else {
                let f = if gate_ty == GgmlType::Q3_K {
                    &self.kernels.moe_grouped_q3_k_gate_up_swiglu_q8
                } else {
                    &self.kernels.moe_grouped_mxfp4_gate_up_swiglu_q8
                };
                (f, (n_descs * (ff_exp >> 5)).min(68).max(1) as u32, 1024u32)
            };
            // SAFETY: descs_dev holds n_descs MoeGroupDesc entries and Q8_1 buffers match gridless grouped gate_up_swiglu ABI.
            unsafe {
                gu_fn.launch(
                    (gu_grid, 1, 1),
                    (gu_blk, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut dp as *mut _ as *mut c_void,
                        &mut xq as *mut _ as *mut c_void,
                        &mut midq as *mut _ as *mut c_void,
                        &mut nd_i as *mut _ as *mut c_void,
                        &mut ff_i as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                        &mut cl as *mut _ as *mut c_void,
                    ],
                )?;
            }
        } else {
            let (gu_fn, mut gu_gr, gu_grid, gu_blk) = if is_soa {
                let (f, g) = match gate_ty {
                    GgmlType::IQ1_M => (&self.kernels.moe_grouped_iq1_m_soa16_gate_up_swiglu_q8, self.d_iq1s_grid.as_device_ptr()),
                    GgmlType::IQ2_XXS => (&self.kernels.moe_grouped_iq2_xxs_soa16_gate_up_swiglu_q8, self.d_iq2xxs_grid.as_device_ptr()),
                    GgmlType::IQ2_XS => (&self.kernels.moe_grouped_iq2_xs_soa16_gate_up_swiglu_q8, self.d_iq2xs_grid.as_device_ptr()),
                    GgmlType::IQ2_S => (&self.kernels.moe_grouped_iq2_s_soa16_gate_up_swiglu_q8, self.d_iq2s_grid.as_device_ptr()),
                    GgmlType::IQ3_XXS => (&self.kernels.moe_grouped_iq3_xxs_soa16_gate_up_swiglu_q8, self.d_iq3xxs_grid.as_device_ptr()),
                    GgmlType::IQ3_S => (&self.kernels.moe_grouped_iq3_s_soa16_gate_up_swiglu_q8, self.d_iq3s_grid.as_device_ptr()),
                    other => return Err(format!("unsupported SoA16 grouped MoE gate IQ type {other:?}")),
                };
                (f, g, (n_descs * (ff_exp >> 6)).min(272).max(1) as u32, 256u32)
            } else {
                let (f, g) = match gate_ty {
                    GgmlType::IQ1_M => (&self.kernels.moe_grouped_iq1_m_gate_up_swiglu_q8, self.d_iq1s_grid.as_device_ptr()),
                    GgmlType::IQ2_XXS => (&self.kernels.moe_grouped_iq2_xxs_gate_up_swiglu_q8, self.d_iq2xxs_grid.as_device_ptr()),
                    GgmlType::IQ2_XS => (&self.kernels.moe_grouped_iq2_xs_gate_up_swiglu_q8, self.d_iq2xs_grid.as_device_ptr()),
                    GgmlType::IQ2_S => (&self.kernels.moe_grouped_iq2_s_gate_up_swiglu_q8, self.d_iq2s_grid.as_device_ptr()),
                    GgmlType::IQ3_XXS => (&self.kernels.moe_grouped_iq3_xxs_gate_up_swiglu_q8, self.d_iq3xxs_grid.as_device_ptr()),
                    GgmlType::IQ3_S => (&self.kernels.moe_grouped_iq3_s_gate_up_swiglu_q8, self.d_iq3s_grid.as_device_ptr()),
                    other => return Err(format!("unsupported grouped MoE gate IQ type {other:?}")),
                };
                (f, g, (n_descs * (ff_exp >> 5)).min(68).max(1) as u32, 1024u32)
            };
            // SAFETY: descs_dev holds n_descs MoeGroupDesc entries and Q8_1 buffers match grouped gate_up_swiglu ABI.
            unsafe {
                gu_fn.launch(
                    (gu_grid, 1, 1),
                    (gu_blk, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut dp as *mut _ as *mut c_void,
                        &mut xq as *mut _ as *mut c_void,
                        &mut midq as *mut _ as *mut c_void,
                        &mut gu_gr as *mut _ as *mut c_void,
                        &mut nd_i as *mut _ as *mut c_void,
                        &mut ff_i as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                        &mut cl as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }

        if matches!(down_ty, GgmlType::Q3_K | GgmlType::MXFP4) {
            let (dn_fn, dn_grid, dn_blk) = if is_soa {
                let f = if down_ty == GgmlType::Q3_K {
                    &self.kernels.moe_grouped_q3_k_soa16_down_scatter_add
                } else {
                    &self.kernels.moe_grouped_mxfp4_soa16_down_scatter_add
                };
                (f, (n_descs * div_ceil(d, 128) as usize).min(272).max(1) as u32, 256u32)
            } else {
                let f = if down_ty == GgmlType::Q3_K {
                    &self.kernels.moe_grouped_q3_k_down_scatter_add
                } else {
                    &self.kernels.moe_grouped_mxfp4_down_scatter_add
                };
                (f, (n_descs * div_ceil(d, 8) as usize).min(272).max(1) as u32, 256u32)
            };
            // SAFETY: descs_dev holds n_descs MoeGroupDesc entries and Q8_1/dst buffers match gridless grouped down_scatter_add ABI.
            return unsafe {
                dn_fn.launch(
                    (dn_grid, 1, 1),
                    (dn_blk, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut dp as *mut _ as *mut c_void,
                        &mut midq as *mut _ as *mut c_void,
                        &mut dst as *mut _ as *mut c_void,
                        &mut nd_i as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                        &mut ff_i as *mut _ as *mut c_void,
                    ],
                )
            };
        }

        let (dn_fn, mut dn_gr, dn_grid, dn_blk) = if is_soa {
            let (f, g) = match down_ty {
                GgmlType::IQ1_M => (&self.kernels.moe_grouped_iq1_m_soa16_down_scatter_add, self.d_iq1s_grid.as_device_ptr()),
                GgmlType::IQ2_XXS => (&self.kernels.moe_grouped_iq2_xxs_soa16_down_scatter_add, self.d_iq2xxs_grid.as_device_ptr()),
                GgmlType::IQ2_XS => (&self.kernels.moe_grouped_iq2_xs_soa16_down_scatter_add, self.d_iq2xs_grid.as_device_ptr()),
                GgmlType::IQ2_S => (&self.kernels.moe_grouped_iq2_s_soa16_down_scatter_add, self.d_iq2s_grid.as_device_ptr()),
                GgmlType::IQ3_XXS => (&self.kernels.moe_grouped_iq3_xxs_soa16_down_scatter_add, self.d_iq3xxs_grid.as_device_ptr()),
                GgmlType::IQ3_S => (&self.kernels.moe_grouped_iq3_s_soa16_down_scatter_add, self.d_iq3s_grid.as_device_ptr()),
                other => return Err(format!("unsupported SoA16 grouped MoE down IQ type {other:?}")),
            };
            (f, g, (n_descs * div_ceil(d, 128) as usize).min(272).max(1) as u32, 256u32)
        } else {
            match down_ty {
                GgmlType::IQ1_M => (
                    &self.kernels.moe_grouped_iq1_m_down_scatter_add,
                    self.d_iq1s_grid.as_device_ptr(),
                    (n_descs * div_ceil(d, 16) as usize).min(136).max(1) as u32,
                    512u32,
                ),
                GgmlType::IQ2_XXS => (
                    &self.kernels.moe_grouped_iq2_xxs_down_scatter_add,
                    self.d_iq2xxs_grid.as_device_ptr(),
                    (n_descs * div_ceil(d, 8) as usize).min(272).max(1) as u32,
                    256u32,
                ),
                GgmlType::IQ2_XS => (
                    &self.kernels.moe_grouped_iq2_xs_down_scatter_add,
                    self.d_iq2xs_grid.as_device_ptr(),
                    (n_descs * div_ceil(d, 8) as usize).min(272).max(1) as u32,
                    256u32,
                ),
                GgmlType::IQ2_S => (
                    &self.kernels.moe_grouped_iq2_s_down_scatter_add,
                    self.d_iq2s_grid.as_device_ptr(),
                    (n_descs * div_ceil(d, 8) as usize).min(272).max(1) as u32,
                    256u32,
                ),
                GgmlType::IQ3_XXS => (
                    &self.kernels.moe_grouped_iq3_xxs_down_scatter_add,
                    self.d_iq3xxs_grid.as_device_ptr(),
                    (n_descs * div_ceil(d, 8) as usize).min(272).max(1) as u32,
                    256u32,
                ),
                GgmlType::IQ3_S => (
                    &self.kernels.moe_grouped_iq3_s_down_scatter_add,
                    self.d_iq3s_grid.as_device_ptr(),
                    (n_descs * div_ceil(d, 8) as usize).min(272).max(1) as u32,
                    256u32,
                ),
                other => return Err(format!("unsupported grouped MoE down IQ type {other:?}")),
            }
        };
        // SAFETY: descs_dev holds n_descs MoeGroupDesc entries and Q8_1/dst buffers match grouped down_scatter_add ABI.
        unsafe {
            dn_fn.launch(
                (dn_grid, 1, 1),
                (dn_blk, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut dp as *mut _ as *mut c_void,
                    &mut midq as *mut _ as *mut c_void,
                    &mut dst as *mut _ as *mut c_void,
                    &mut dn_gr as *mut _ as *mut c_void,
                    &mut nd_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut ff_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub fn rms_norm(&self, x_dev: u64, w_dev: u64, y_dev: u64, rows: usize, dim: usize) -> Result<(), String> {
        let mut x = x_dev;
        let mut w = w_dev;
        let mut y = y_dev;
        let mut r = rows as i32;
        let mut d = dim as i32;
        let mut eps = self.cfg.rms_eps;
        let threads = if dim > 5120 { 512u32 } else if dim <= 512 { 128u32 } else { 256u32 };
        // SAFETY: x_dev, optional w_dev, and y_dev hold rows * dim f32s matching k_rms_norm_f32 ABI.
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
                    &mut r as *mut _ as *mut c_void,
                    &mut d as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub fn apply_rope(
        &self,
        x_dev: u64,
        pos_dev: u64,
        nt: usize,
        n_heads: usize,
        head_dim: usize,
        n_nope: usize,
        comp_rope: bool,
        sin_sign: f32,
    ) -> Result<(), String> {
        let freq_base = if comp_rope {
            self.cfg.compress_rope_freq_base
        } else {
            self.cfg.rope_freq_base
        };
        let freq_scale = if comp_rope {
            self.cfg.rope_freq_scale
        } else {
            1.0
        };
        let ext_factor = if comp_rope { 1.0 } else { 0.0 };
        let attn_factor = dsv4_rope_attn_factor(freq_scale, ext_factor);
        let n_ctx_orig = if comp_rope { self.cfg.rope_orig_ctx as i32 } else { 0 };
        let beta_fast = if comp_rope { self.cfg.yarn_beta_fast } else { 0.0 };
        let beta_slow = if comp_rope { self.cfg.yarn_beta_slow } else { 0.0 };

        let mut x = x_dev;
        let mut pos = pos_dev;
        let mut nt_i = nt as i32;
        let mut nh_i = n_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut nn_i = n_nope as i32;
        let mut nr_i = self.cfg.n_rot as i32;
        let mut fb = freq_base;
        let mut fs = freq_scale;
        let mut ef = ext_factor;
        let mut af = attn_factor;
        let mut co = n_ctx_orig;
        let mut bf = beta_fast;
        let mut bs = beta_slow;
        let mut ss = sin_sign;

        // SAFETY: x_dev holds nt * n_heads * head_dim f32s and pos_dev holds nt i32s matching k_rope_dsv41 ABI.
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
    pub(super) fn apply_rope_to_f16(
        &self,
        src_dev: u64,
        dst_f16_dev: u64,
        pos_dev: u64,
        nt: usize,
        n_heads: usize,
        head_dim: usize,
        n_nope: usize,
        comp_rope: bool,
        sin_sign: f32,
    ) -> Result<(), String> {
        if (head_dim & 3) != 0 || (n_nope & 3) != 0 || (self.cfg.n_rot & 3) != 0 {
            self.apply_rope(src_dev, pos_dev, nt, n_heads, head_dim, n_nope, comp_rope, sin_sign)?;
            return self.f32_to_f16(src_dev, dst_f16_dev, nt * n_heads * head_dim);
        }
        let freq_base = if comp_rope {
            self.cfg.compress_rope_freq_base
        } else {
            self.cfg.rope_freq_base
        };
        let freq_scale = if comp_rope {
            self.cfg.rope_freq_scale
        } else {
            1.0
        };
        let ext_factor = if comp_rope { 1.0 } else { 0.0 };
        let attn_factor = dsv4_rope_attn_factor(freq_scale, ext_factor);
        let n_ctx_orig = if comp_rope { self.cfg.rope_orig_ctx as i32 } else { 0 };
        let beta_fast = if comp_rope { self.cfg.yarn_beta_fast } else { 0.0 };
        let beta_slow = if comp_rope { self.cfg.yarn_beta_slow } else { 0.0 };

        let mut src = src_dev;
        let mut dst = dst_f16_dev;
        let mut pos = pos_dev;
        let mut nt_i = nt as i32;
        let mut nh_i = n_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut nn_i = n_nope as i32;
        let mut nr_i = self.cfg.n_rot as i32;
        let mut fb = freq_base;
        let mut fs = freq_scale;
        let mut ef = ext_factor;
        let mut af = attn_factor;
        let mut co = n_ctx_orig;
        let mut bf = beta_fast;
        let mut bs = beta_slow;
        let mut ss = sin_sign;

        // SAFETY: src_dev holds nt * n_heads * head_dim f32s and dst_f16_dev holds equal f16s.
        unsafe {
            self.kernels.rope_dsv41_to_f16.launch(
                (n_heads as u32, nt as u32, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut src as *mut _ as *mut c_void,
                    &mut dst as *mut _ as *mut c_void,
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

    pub fn launch_f32_gemv_splitk_rmsnorm(
        &self,
        w: DevWeight,
        x_dev: u64,
        y_dev: u64,
        partials_dev: u64,
        splits: usize,
    ) -> Result<(), String> {
        let mut wp = self.weight_bufs[w.buf_idx].as_device_ptr();
        let mut xp = x_dev;
        let mut pp = partials_dev;
        let mut yp = y_dev;
        let mut n_i = w.n_out as i32;
        let mut k_i = w.k_in as i32;
        let mut sp_i = splits as i32;
        let mut eps = self.cfg.rms_eps;
        // SAFETY: weight, input, partials, and output buffers satisfy splitk4_rmsnorm + reduce kernel ABIs.
        unsafe {
            self.kernels.gemv_f32_f32_splitk4_rmsnorm.launch(
                (w.n_out as u32, splits as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut wp as *mut _ as *mut c_void,
                    &mut xp as *mut _ as *mut c_void,
                    &mut pp as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                ],
            )?;
            self.kernels.reduce_splitk_rmsnorm_f32.launch(
                (div_ceil(w.n_out, 32), 1, 1),
                (32, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut pp as *mut _ as *mut c_void,
                    &mut yp as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut sp_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_f32_gemv_splitk_hc_mix(
        &self,
        w: DevWeight,
        inp_dev: u64,
        scale_w: DevWeight,
        base_w: DevWeight,
        pre_out: u64,
        post_out: u64,
        comb_out: u64,
        nt: usize,
        splits: usize,
    ) -> Result<(), String> {
        let mut wp = self.weight_bufs[w.buf_idx].as_device_ptr();
        let mut xp = inp_dev;
        let mut pp = self.hc_mixes.as_device_ptr();
        let mut scale = self.weight_bufs[scale_w.buf_idx].as_device_ptr();
        let mut base = self.weight_bufs[base_w.buf_idx].as_device_ptr();
        let mut pre = pre_out;
        let mut post = post_out;
        let mut comb = comb_out;
        let mut m_i = nt as i32;
        let mut n_i = w.n_out as i32;
        let mut k_i = w.k_in as i32;
        let mut sp_i = splits as i32;
        let mut rms_eps = self.cfg.rms_eps;
        let mut iters = self.cfg.hc_sinkhorn_iters as i32;
        let mut hc_eps = self.cfg.hc_eps;
        // SAFETY: weight, input, hc_mixes partials, and output buffers satisfy splitk_rmsnorm_hc_mix kernel ABIs.
        unsafe {
            if nt == 1 {
                self.kernels.gemv_f32_f32_splitk4_rmsnorm.launch(
                    (w.n_out as u32, splits as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut pp as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                    ],
                )?;
                self.kernels.reduce_splitk_rmsnorm_hc_mix_m1.launch(
                    (1, 1, 1),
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
                        &mut k_i as *mut _ as *mut c_void,
                        &mut sp_i as *mut _ as *mut c_void,
                        &mut rms_eps as *mut _ as *mut c_void,
                        &mut iters as *mut _ as *mut c_void,
                        &mut hc_eps as *mut _ as *mut c_void,
                    ],
                )
            } else {
                self.kernels.gemv_f32_f32_splitk_rmsnorm_mt.launch(
                    (w.n_out as u32, splits as u32, 1),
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
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_hc_pre_rms_norm_q8_1(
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
        let mut eps = self.cfg.rms_eps;
        let mut t0 = if take0 { 1i32 } else { 0i32 };
        // SAFETY: device pointers and shapes match k_hc_pre_rms_norm_q8_1 ABI.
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

    pub fn launch_rms_norm_q8_1(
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
        let mut eps = self.cfg.rms_eps;
        // SAFETY: device pointers and shapes match k_rms_norm_q8_1 ABI.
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

    #[allow(clippy::too_many_arguments)]
    pub fn launch_rope_to_q8_1(
        &self,
        x_dev: u64,
        pos_dev: u64,
        q8_1_out: u64,
        nt: usize,
        n_heads: usize,
        head_dim: usize,
        n_nope: usize,
        comp_rope: bool,
        sin_sign: f32,
    ) -> Result<(), String> {
        let freq_base = if comp_rope { self.cfg.compress_rope_freq_base } else { self.cfg.rope_freq_base };
        let freq_scale = if comp_rope { self.cfg.rope_freq_scale } else { 1.0 };
        let ext_factor = if comp_rope { 1.0 } else { 0.0 };
        let attn_factor = dsv4_rope_attn_factor(freq_scale, ext_factor);
        let n_ctx_orig = if comp_rope { self.cfg.rope_orig_ctx as i32 } else { 0 };
        let beta_fast = if comp_rope { self.cfg.yarn_beta_fast } else { 0.0 };
        let beta_slow = if comp_rope { self.cfg.yarn_beta_slow } else { 0.0 };

        let mut x = x_dev;
        let mut pos = pos_dev;
        let mut out = q8_1_out;
        let mut nt_i = nt as i32;
        let mut nh_i = n_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut nn_i = n_nope as i32;
        let mut nr_i = self.cfg.n_rot as i32;
        let mut fb = freq_base;
        let mut fs = freq_scale;
        let mut ef = ext_factor;
        let mut af = attn_factor;
        let mut co = n_ctx_orig;
        let mut bf = beta_fast;
        let mut bs = beta_slow;
        let mut ss = sin_sign;
        let total_blks = nt * n_heads * (head_dim >> 5);
        // SAFETY: x_dev, pos_dev, and q8_1_out satisfy k_rope_dsv41_to_q8_1 ABI.
        unsafe {
            self.kernels.rope_dsv41_to_q8_1.launch(
                (div_ceil(total_blks, 4), 1, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut pos as *mut _ as *mut c_void,
                    &mut out as *mut _ as *mut c_void,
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
    pub fn launch_rope_q_kv_write_raw_f16(
        &self,
        q_dev: u64,
        kv_dev: u64,
        ring_dev: u64,
        pos_dev: u64,
        nt: usize,
        n_heads: usize,
        head_dim: usize,
        n_nope: usize,
        comp_rope: bool,
    ) -> Result<(), String> {
        let freq_base = if comp_rope { self.cfg.compress_rope_freq_base } else { self.cfg.rope_freq_base };
        let freq_scale = if comp_rope { self.cfg.rope_freq_scale } else { 1.0 };
        let ext_factor = if comp_rope { 1.0 } else { 0.0 };
        let attn_factor = dsv4_rope_attn_factor(freq_scale, ext_factor);
        let n_ctx_orig = if comp_rope { self.cfg.rope_orig_ctx as i32 } else { 0 };
        let beta_fast = if comp_rope { self.cfg.yarn_beta_fast } else { 0.0 };
        let beta_slow = if comp_rope { self.cfg.yarn_beta_slow } else { 0.0 };

        let mut q = q_dev;
        let mut kv = kv_dev;
        let mut ring = ring_dev;
        let mut pos = pos_dev;
        let mut nt_i = nt as i32;
        let mut nh_i = n_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut nn_i = n_nope as i32;
        let mut nr_i = self.cfg.n_rot as i32;
        let mut rs_i = self.kv.raw_ring_size as i32;
        let mut fb = freq_base;
        let mut fs = freq_scale;
        let mut ef = ext_factor;
        let mut af = attn_factor;
        let mut co = n_ctx_orig;
        let mut bf = beta_fast;
        let mut bs = beta_slow;
        // SAFETY: q_dev, kv_dev, ring_dev, and pos_dev satisfy k_rope_q_kv_write_raw_f16 ABI.
        unsafe {
            self.kernels.rope_q_kv_write_raw_f16.launch(
                ((n_heads + 1) as u32, nt as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut q as *mut _ as *mut c_void,
                    &mut kv as *mut _ as *mut c_void,
                    &mut ring as *mut _ as *mut c_void,
                    &mut pos as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut nn_i as *mut _ as *mut c_void,
                    &mut nr_i as *mut _ as *mut c_void,
                    &mut rs_i as *mut _ as *mut c_void,
                    &mut fb as *mut _ as *mut c_void,
                    &mut fs as *mut _ as *mut c_void,
                    &mut ef as *mut _ as *mut c_void,
                    &mut af as *mut _ as *mut c_void,
                    &mut co as *mut _ as *mut c_void,
                    &mut bf as *mut _ as *mut c_void,
                    &mut bs as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_attn_mqa(
        &self,
        il: usize,
        kv_slot_idx: usize,
        sub0: usize,
        local_off: usize,
        sub_m: usize,
        sub_pos: usize,
        active_comp_cache: u64,
        active_topk: u64,
        active_n_vis: u64,
        k_sel_layer: usize,
        fused_rope_q8: bool,
    ) -> Result<(), String> {
        self.launch_attn_mqa_with_split(
            il,
            kv_slot_idx,
            sub0,
            local_off,
            sub_m,
            sub_pos,
            active_comp_cache,
            active_topk,
            active_n_vis,
            k_sel_layer,
            fused_rope_q8,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_attn_mqa_with_split(
        &self,
        il: usize,
        kv_slot_idx: usize,
        sub0: usize,
        local_off: usize,
        sub_m: usize,
        sub_pos: usize,
        active_comp_cache: u64,
        active_topk: u64,
        active_n_vis: u64,
        k_sel_layer: usize,
        fused_rope_q8: bool,
        split_kv_override: Option<usize>,
    ) -> Result<(), String> {
        let nh = self.cfg.n_head;
        let hd = DSV41_HEAD_DIM;
        let swa = self.cfg.sliding_window;
        let kv_ref = self.kv_slot(kv_slot_idx);
        let kq_scale = 1.0f32 / (hd as f32).sqrt();
        let max_k_est = (sub_pos + sub_m).min(swa) + k_sel_layer;
        let use_r2_attn = self.opt_r2_attn > 0 && hd == 512;
        let split_kv = match split_kv_override {
            Some(sp) => sp.max(2),
            None => {
                let q_tiles = if use_r2_attn {
                    div_ceil(nh, 16) as usize
                } else {
                    div_ceil(nh, 8) as usize
                };
                let ctx_u64 = (sub_pos + sub_m) as u64;
                let plan = plan_dsv41_split_k(
                    &[ctx_u64],
                    q_tiles,
                    use_r2_attn,
                    FP16_STAGE_BYTES,
                    nh,
                    hd,
                );
                dsv41_run_split_k(
                    plan,
                    0,
                    ctx_u64,
                    ctx_u64,
                    sub_m,
                    max_k_est,
                    q_tiles,
                    use_r2_attn,
                    FP16_STAGE_BYTES,
                    nh,
                    hd,
                )
            }
        };

        let elem_bytes = if use_r2_attn { 2 } else { 4 };
        let part_acc_bytes = align256(sub_m * nh * split_kv * hd * elem_bytes);
        let part_ml_bytes = align256(sub_m * nh * split_kv * 4);
        debug_assert!(part_acc_bytes + 2 * part_ml_bytes <= FP16_STAGE_BYTES);

        let mut part_acc = self.w_f16_stage.as_device_ptr();
        let mut part_m = part_acc + part_acc_bytes as u64;
        let mut part_l = part_m + part_ml_bytes as u64;

        let mut q_p = self.q.as_device_ptr() + (local_off * nh * hd * 4) as u64;
        let mut ring_p = kv_ref.raw_rings[il].as_device_ptr();
        let mut cc_p = active_comp_cache;
        let mut tk_p = active_topk;
        let mut nv_p = active_n_vis;
        let mut pos_p = self.dev_pos.as_device_ptr() + (sub0 * 4) as u64;
        let mut sinks_p = self.weight_bufs[self.layers[il].attn_sinks.buf_idx].as_device_ptr();
        let mut nt_i = sub_m as i32;
        let mut nh_i = nh as i32;
        let mut hd_i = hd as i32;
        let mut swa_i = swa as i32;
        let mut rrs_i = kv_ref.raw_ring_size as i32;
        let mut cs_i = DSV41_COMP_STRIDE as i32;
        let mut ks_i = k_sel_layer as i32;
        let mut kqs = kq_scale;
        let mut sp_i = split_kv as i32;
        let mut rvs_i = self.effective_raw_valid_start(il, kv_slot_idx);

        let (mqa_fn, mqa_gx) = if use_r2_attn {
            (&self.kernels.dsv41_attn_mqa_tc_f16, div_ceil(nh, 16))
        } else {
            (&self.kernels.dsv41_attn_mqa_f16, div_ceil(nh, 8))
        };

        // SAFETY: device pointers, strides, and split buffers match k_dsv41_attn_mqa* ABI.
        unsafe {
            mqa_fn.launch(
                (mqa_gx, split_kv as u32, sub_m as u32),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut q_p as *mut _ as *mut c_void,
                    &mut ring_p as *mut _ as *mut c_void,
                    &mut cc_p as *mut _ as *mut c_void,
                    &mut tk_p as *mut _ as *mut c_void,
                    &mut nv_p as *mut _ as *mut c_void,
                    &mut pos_p as *mut _ as *mut c_void,
                    &mut sinks_p as *mut _ as *mut c_void,
                    &mut part_acc as *mut _ as *mut c_void,
                    &mut part_m as *mut _ as *mut c_void,
                    &mut part_l as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut swa_i as *mut _ as *mut c_void,
                    &mut rrs_i as *mut _ as *mut c_void,
                    &mut cs_i as *mut _ as *mut c_void,
                    &mut ks_i as *mut _ as *mut c_void,
                    &mut kqs as *mut _ as *mut c_void,
                    &mut sp_i as *mut _ as *mut c_void,
                    &mut rvs_i as *mut _ as *mut c_void,
                ],
            )?;
        }

        let comp_rope = self.cfg.compress_ratios[il] != 0;
        let n_nope = hd - self.cfg.n_rot;
        let freq_base = if comp_rope { self.cfg.compress_rope_freq_base } else { self.cfg.rope_freq_base };
        let freq_scale = if comp_rope { self.cfg.rope_freq_scale } else { 1.0 };
        let ext_factor = if comp_rope { 1.0 } else { 0.0 };
        let attn_factor = dsv4_rope_attn_factor(freq_scale, ext_factor);
        let n_ctx_orig = if comp_rope { self.cfg.rope_orig_ctx as i32 } else { 0 };
        let beta_fast = if comp_rope { self.cfg.yarn_beta_fast } else { 0.0 };
        let beta_slow = if comp_rope { self.cfg.yarn_beta_slow } else { 0.0 };

        let mut out_f32 = self.attn_out.as_device_ptr() + (local_off * nh * hd * 4) as u64;
        let mut out_q8 = if fused_rope_q8 {
            self.x_q8_1.as_device_ptr() + (local_off * ((nh * hd) >> 5) * BLOCK_Q8_1_BYTES) as u64
        } else {
            0u64
        };
        let mut nn_i = n_nope as i32;
        let mut nr_i = self.cfg.n_rot as i32;
        let mut fb = freq_base;
        let mut fs = freq_scale;
        let mut ef = ext_factor;
        let mut af = attn_factor;
        let mut co = n_ctx_orig;
        let mut bf = beta_fast;
        let mut bs = beta_slow;
        let red_fn = if use_r2_attn {
            &self.kernels.dsv41_attn_split_reduce_f16
        } else {
            &self.kernels.dsv41_attn_split_reduce
        };
        // SAFETY: MQA split partials in w_f16_stage and output buffers match split-reduce kernel ABI.
        unsafe {
            red_fn.launch(
                (nh as u32, sub_m as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut part_acc as *mut _ as *mut c_void,
                    &mut part_m as *mut _ as *mut c_void,
                    &mut part_l as *mut _ as *mut c_void,
                    &mut pos_p as *mut _ as *mut c_void,
                    &mut out_f32 as *mut _ as *mut c_void,
                    &mut out_q8 as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut sp_i as *mut _ as *mut c_void,
                    &mut nn_i as *mut _ as *mut c_void,
                    &mut nr_i as *mut _ as *mut c_void,
                    &mut fb as *mut _ as *mut c_void,
                    &mut fs as *mut _ as *mut c_void,
                    &mut ef as *mut _ as *mut c_void,
                    &mut af as *mut _ as *mut c_void,
                    &mut co as *mut _ as *mut c_void,
                    &mut bf as *mut _ as *mut c_void,
                    &mut bs as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub fn hc_mixes(
        &self,
        inp_dev: u64,
        fn_w: DevWeight,
        scale_w: DevWeight,
        base_w: DevWeight,
        pre_out: u64,
        post_out: u64,
        comb_out: u64,
        nt: usize,
    ) -> Result<(), String> {
        let hc_dim = self.cfg.hc_mult * self.cfg.n_embd;
        if self.use_f32_splitk
            && fn_w.ty == GgmlType::F32
            && fn_w.n_out == 24
            && self.cfg.hc_mult == 4
            && fn_w.k_in == hc_dim
            && fn_w.k_in >= 4096
            && (fn_w.k_in & 3) == 0
        {
            if (nt == 1 && self.opt_trunk) || (nt >= 2 && nt <= 8 && self.opt_mt) {
                return self.launch_f32_gemv_splitk_hc_mix(
                    fn_w, inp_dev, scale_w, base_w, pre_out, post_out, comb_out, nt, 8,
                );
            }
            if nt == 1 {
                self.launch_f32_gemv_splitk_rmsnorm(
                    fn_w,
                    inp_dev,
                    self.hc_mixes.as_device_ptr(),
                    self.hc_mixes.as_device_ptr() + 256,
                    8,
                )?;
            } else {
                self.rms_norm(inp_dev, 0, self.hc_flat.as_device_ptr(), nt, hc_dim)?;
                self.matmul(fn_w, self.hc_flat.as_device_ptr(), self.hc_mixes.as_device_ptr(), nt, false)?;
            }
        } else {
            self.rms_norm(inp_dev, 0, self.hc_flat.as_device_ptr(), nt, hc_dim)?;
            self.matmul(fn_w, self.hc_flat.as_device_ptr(), self.hc_mixes.as_device_ptr(), nt, false)?;
        }

        let mut mixes = self.hc_mixes.as_device_ptr();
        let mut scale = self.weight_bufs[scale_w.buf_idx].as_device_ptr();
        let mut base = self.weight_bufs[base_w.buf_idx].as_device_ptr();
        let mut pre = pre_out;
        let mut post = post_out;
        let mut comb = comb_out;
        let mut nt_i = nt as i32;
        let mut iters = self.cfg.hc_sinkhorn_iters as i32;
        let mut eps = self.cfg.hc_eps;
        // SAFETY: hc_mixes, scale, base, and pre/post/comb device buffers match k_hc_mix_sinkhorn ABI.
        unsafe {
            self.kernels.hc_mix_sinkhorn.launch(
                (div_ceil(nt, 64), 1, 1),
                (64, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut mixes as *mut _ as *mut c_void,
                    &mut scale as *mut _ as *mut c_void,
                    &mut base as *mut _ as *mut c_void,
                    &mut pre as *mut _ as *mut c_void,
                    &mut post as *mut _ as *mut c_void,
                    &mut comb as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut iters as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub fn hc_pre(&self, x_dev: u64, pre_dev: u64, out_dev: u64, nt: usize) -> Result<(), String> {
        let mut x = x_dev;
        let mut pre = pre_dev;
        let mut out = out_dev;
        let mut nt_i = nt as i32;
        let mut hc_i = self.cfg.hc_mult as i32;
        let mut d_i = self.cfg.n_embd as i32;
        let total = nt * self.cfg.n_embd;
        // SAFETY: x_dev, pre_dev, and out_dev satisfy k_hc_pre ABI.
        unsafe {
            self.kernels.hc_pre.launch(
                (div_ceil(total, 256), 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut pre as *mut _ as *mut c_void,
                    &mut out as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut hc_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub(super) fn hc_take0(&self, x_dev: u64, out_dev: u64, nt: usize) -> Result<(), String> {
        let mut x = x_dev;
        let mut out = out_dev;
        let mut nt_i = nt as i32;
        let mut hc_i = self.cfg.hc_mult as i32;
        let mut d_i = self.cfg.n_embd as i32;
        let total = nt * self.cfg.n_embd;
        // SAFETY: x_dev and out_dev satisfy k_hc_take0 ABI.
        unsafe {
            self.kernels.hc_take0.launch(
                (div_ceil(total, 256), 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut out as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut hc_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub(super) fn hc_post(
        &self,
        cur_dev: u64,
        res_dev: u64,
        post_dev: u64,
        comb_dev: u64,
        out_dev: u64,
        nt: usize,
    ) -> Result<(), String> {
        let mut cur = cur_dev;
        let mut res = res_dev;
        let mut post = post_dev;
        let mut comb = comb_dev;
        let mut out = out_dev;
        let mut nt_i = nt as i32;
        let mut hc_i = self.cfg.hc_mult as i32;
        let mut d_i = self.cfg.n_embd as i32;
        let total = nt * self.cfg.hc_mult * self.cfg.n_embd;
        // SAFETY: cur_dev, res_dev, post_dev, comb_dev, and out_dev satisfy k_hc_post ABI.
        unsafe {
            self.kernels.hc_post.launch(
                (div_ceil(total, 256), 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut cur as *mut _ as *mut c_void,
                    &mut res as *mut _ as *mut c_void,
                    &mut post as *mut _ as *mut c_void,
                    &mut comb as *mut _ as *mut c_void,
                    &mut out as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut hc_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_latent_frontend(
        &self,
        qr_dev: u64,
        q_norm_w: u64,
        qr_q8_1_dev: u64,
        kv_dev: u64,
        kv_norm_w: u64,
        raw_ring_dev: u64,
        pos_dev: u64,
        rows: usize,
        q_dim: usize,
        kv_dim: usize,
        n_nope: usize,
        raw_ring_size: usize,
        comp_rope: bool,
    ) -> Result<(), String> {
        if rows == 0 {
            return Ok(());
        }
        if q_dim == 0 || q_dim > 1280 || (q_dim & 31) != 0 {
            return Err(format!(
                "launch_mla_latent_frontend invalid q_dim={q_dim} (expected 32..=1280, mult of 32)"
            ));
        }
        if kv_dim != 512 {
            return Err(format!(
                "launch_mla_latent_frontend invalid kv_dim={kv_dim} (expected 512)"
            ));
        }
        if (n_nope & 1) != 0 || n_nope.saturating_add(self.cfg.n_rot) > kv_dim {
            return Err(format!(
                "launch_mla_latent_frontend invalid n_nope={n_nope} n_rot={} kv_dim={kv_dim}",
                self.cfg.n_rot
            ));
        }
        if raw_ring_dev != 0 && raw_ring_size == 0 {
            return Err("launch_mla_latent_frontend requires raw_ring_size > 0 when raw_ring_dev != 0".to_string());
        }
        let freq_base = if comp_rope {
            self.cfg.compress_rope_freq_base
        } else {
            self.cfg.rope_freq_base
        };
        let freq_scale = if comp_rope { self.cfg.rope_freq_scale } else { 1.0 };
        let ext_factor = if comp_rope { 1.0 } else { 0.0 };
        let attn_factor = dsv4_rope_attn_factor(freq_scale, ext_factor);
        let n_ctx_orig = if comp_rope {
            self.cfg.rope_orig_ctx as i32
        } else {
            0
        };
        let beta_fast = if comp_rope { self.cfg.yarn_beta_fast } else { 0.0 };
        let beta_slow = if comp_rope { self.cfg.yarn_beta_slow } else { 0.0 };

        let mut qr = qr_dev;
        let mut qw = q_norm_w;
        let mut q8 = qr_q8_1_dev;
        let mut kv = kv_dev;
        let mut kvw = kv_norm_w;
        let mut ring = raw_ring_dev;
        let mut pos = pos_dev;
        let mut r_i = rows as i32;
        let mut qd_i = q_dim as i32;
        let mut kvd_i = kv_dim as i32;
        let mut nn_i = n_nope as i32;
        let mut nr_i = self.cfg.n_rot as i32;
        let mut rs_i = raw_ring_size as i32;
        let mut eps = self.cfg.rms_eps;
        let mut fb = freq_base;
        let mut fs = freq_scale;
        let mut ef = ext_factor;
        let mut af = attn_factor;
        let mut co = n_ctx_orig;
        let mut bf = beta_fast;
        let mut bs = beta_slow;
        // SAFETY: qr, norm weights, optional Q8_1, kv_cur, optional raw_ring, and pos satisfy k_dsv41_mla_latent_frontend ABI.
        unsafe {
            self.kernels.dsv41_mla_latent_frontend.launch(
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut qr as *mut _ as *mut c_void,
                    &mut qw as *mut _ as *mut c_void,
                    &mut q8 as *mut _ as *mut c_void,
                    &mut kv as *mut _ as *mut c_void,
                    &mut kvw as *mut _ as *mut c_void,
                    &mut ring as *mut _ as *mut c_void,
                    &mut pos as *mut _ as *mut c_void,
                    &mut r_i as *mut _ as *mut c_void,
                    &mut qd_i as *mut _ as *mut c_void,
                    &mut kvd_i as *mut _ as *mut c_void,
                    &mut nn_i as *mut _ as *mut c_void,
                    &mut nr_i as *mut _ as *mut c_void,
                    &mut rs_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut fb as *mut _ as *mut c_void,
                    &mut fs as *mut _ as *mut c_void,
                    &mut ef as *mut _ as *mut c_void,
                    &mut af as *mut _ as *mut c_void,
                    &mut co as *mut _ as *mut c_void,
                    &mut bf as *mut _ as *mut c_void,
                    &mut bs as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub fn launch_layer_pre_attn(&self, il: usize, sub0: usize, sub_m: usize, run_engram: bool) -> Result<(), String> {
        self.launch_layer_pre_attn_slot(il, 0, sub0, sub_m, run_engram)
    }

    pub(super) fn launch_layer_pre_attn_slot(
        &self,
        il: usize,
        kv_slot_idx: usize,
        sub0: usize,
        sub_m: usize,
        run_engram: bool,
    ) -> Result<(), String> {
        let kv_scattered = self.launch_layer_pre_attn_proj_inner(
            il,
            sub0,
            sub_m,
            run_engram,
            Some(kv_slot_idx),
        )?;
        if kv_scattered {
            let nh = self.cfg.n_head;
            let hd = DSV41_HEAD_DIM;
            let n_nope = hd - self.cfg.n_rot;
            let comp_rope = self.cfg.compress_ratios[il] != 0;
            let dev_pos_ptr = self.dev_pos.as_device_ptr() + (sub0 * 4) as u64;
            self.apply_rope(
                self.q.as_device_ptr(),
                dev_pos_ptr,
                sub_m,
                nh,
                hd,
                n_nope,
                comp_rope,
                1.0,
            )
        } else {
            self.launch_layer_rope_kv_write_slot(il, kv_slot_idx, sub0, 0, sub_m)
        }
    }

    pub(super) fn launch_layer_pre_attn_proj(&self, il: usize, sub0: usize, sub_m: usize, run_engram: bool) -> Result<(), String> {
        let _ = self.launch_layer_pre_attn_proj_inner(il, sub0, sub_m, run_engram, None)?;
        Ok(())
    }

    fn launch_layer_pre_attn_proj_inner(
        &self,
        il: usize,
        sub0: usize,
        sub_m: usize,
        run_engram: bool,
        fused_kv_slot: Option<usize>,
    ) -> Result<bool, String> {
        if run_engram {
            if let Some(ei) = self.cfg.engram_index(il) {
                self.launch_engram_gpu(il, ei, sub0, sub_m)?;
            }
        }
        let lyr = &self.layers[il];
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let inp_ptr = self.inp_buf.as_device_ptr() + (sub0 * hc * d * 4) as u64;
        let pre_prev_ptr = self.pre_prev.as_device_ptr() + (sub0 * hc * 4) as u64;
        let cur_ptr = self.cur_f32.as_device_ptr() + (sub0 * d * 4) as u64;

        self.hc_mixes(
            inp_ptr,
            lyr.hc_attn_fn,
            lyr.hc_attn_scale,
            lyr.hc_attn_base,
            self.attn_pre.as_device_ptr(),
            self.attn_post.as_device_ptr(),
            self.attn_comb.as_device_ptr(),
            sub_m,
        )?;

        let fused_pre_q8 = self.opt_trunk && hc == 4 && d == 5120 && sub0 == 0 && sub_m <= 8;
        if fused_pre_q8 {
            let yq = if self.use_trunk_q8_1 { self.cur_q8_1.as_device_ptr() } else { 0 };
            self.launch_hc_pre_rms_norm_q8_1(
                inp_ptr,
                if il == 0 { 0 } else { pre_prev_ptr },
                self.weight_bufs[lyr.attn_norm.buf_idx].as_device_ptr(),
                cur_ptr,
                yq,
                sub_m,
                d,
                il == 0,
            )?;
        } else {
            if il == 0 {
                self.hc_take0(inp_ptr, cur_ptr, sub_m)?;
            } else {
                self.hc_pre(inp_ptr, pre_prev_ptr, cur_ptr, sub_m)?;
            }
            self.rms_norm(
                cur_ptr,
                self.weight_bufs[lyr.attn_norm.buf_idx].as_device_ptr(),
                cur_ptr,
                sub_m,
                d,
            )?;
        }

        let can_fuse_frontend = self.opt_trunk
            && self.cfg.n_lora_q <= 1280
            && (self.cfg.n_lora_q & 31) == 0
            && DSV41_HEAD_DIM == 512;
        let mut kv_normed = false;
        let mut kv_scattered = false;

        if self.use_trunk_q8_1 && sub_m <= 8 {
            if !fused_pre_q8 {
                self.quantize_q8_1(cur_ptr, self.cur_q8_1.as_device_ptr(), sub_m, d)?;
            }
            let used_ptxgen_mla = if self.runtime_cfg.enable_ptxgen
                && lyr.wq_a.ty == GgmlType::Q8_0
                && !lyr.wq_a.is_q8_0_soa
                && lyr.wkv.ty == GgmlType::Q8_0
                && !lyr.wkv.is_q8_0_soa
                && lyr.wq_a.k_in == d
                && lyr.wkv.k_in == d
                && (d & 31) == 0
            {
                self.compact_shortlist_ptx.ptxgen_hfused_mla_q8_0(
                    &self.ctx,
                    self.runtime_cfg.enable_ptxgen,
                    self.weight_bufs[lyr.wq_a.buf_idx].as_device_ptr(),
                    self.weight_bufs[lyr.wkv.buf_idx].as_device_ptr(),
                    0,
                    0,
                    self.cur_q8_1.as_device_ptr(),
                    self.qr.as_device_ptr(),
                    self.kv_cur.as_device_ptr(),
                    0,
                    0,
                    lyr.wq_a.n_out,
                    lyr.wkv.n_out,
                    0,
                    0,
                    sub_m,
                    d,
                    &self.stream,
                )?
            } else {
                false
            };
            if used_ptxgen_mla {
            } else if sub_m == 1
                && lyr.wq_a.is_q8_0_soa
                && lyr.wkv.is_q8_0_soa
                && lyr.wq_a.k_in == lyr.wkv.k_in
            {
                let mut w1 = self.weight_bufs[lyr.wq_a.buf_idx].as_device_ptr();
                let mut w2 = self.weight_bufs[lyr.wkv.buf_idx].as_device_ptr();
                let mut xq = self.cur_q8_1.as_device_ptr();
                let mut y1 = self.qr.as_device_ptr();
                let mut y2 = self.kv_cur.as_device_ptr();
                let mut n1_i = lyr.wq_a.n_out as i32;
                let mut n2_i = lyr.wkv.n_out as i32;
                let mut k_i = lyr.wq_a.k_in as i32;
                // SAFETY: device pointers and shapes match k_gemv_q8_0_soa_pair_m1 ABI.
                unsafe {
                    self.kernels.gemv_q8_0_soa_pair_m1.launch(
                        (div_ceil(lyr.wq_a.n_out + lyr.wkv.n_out, 4), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w1 as *mut _ as *mut c_void,
                            &mut w2 as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut y1 as *mut _ as *mut c_void,
                            &mut y2 as *mut _ as *mut c_void,
                            &mut n1_i as *mut _ as *mut c_void,
                            &mut n2_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            } else {
                self.matmul_q8_1(lyr.wq_a, self.cur_q8_1.as_device_ptr(), cur_ptr, self.qr.as_device_ptr(), sub_m)?;
                self.matmul_q8_1(lyr.wkv, self.cur_q8_1.as_device_ptr(), cur_ptr, self.kv_cur.as_device_ptr(), sub_m)?;
            }
            if can_fuse_frontend {
                let (ring_ptr, ring_size) = match fused_kv_slot {
                    Some(slot_idx) => {
                        let kv_ref = self.kv_slot(slot_idx);
                        (kv_ref.raw_rings[il].as_device_ptr(), kv_ref.raw_ring_size)
                    }
                    None => (0u64, self.kv.raw_ring_size),
                };
                let comp_rope = self.cfg.compress_ratios[il] != 0;
                let n_nope = DSV41_HEAD_DIM - self.cfg.n_rot;
                let dev_pos_ptr = self.dev_pos.as_device_ptr() + (sub0 * 4) as u64;
                self.launch_mla_latent_frontend(
                    self.qr.as_device_ptr(),
                    self.weight_bufs[lyr.attn_q_a_norm.buf_idx].as_device_ptr(),
                    self.x_q8_1.as_device_ptr(),
                    self.kv_cur.as_device_ptr(),
                    self.weight_bufs[lyr.attn_kv_a_norm.buf_idx].as_device_ptr(),
                    ring_ptr,
                    dev_pos_ptr,
                    sub_m,
                    self.cfg.n_lora_q,
                    DSV41_HEAD_DIM,
                    n_nope,
                    ring_size,
                    comp_rope,
                )?;
                kv_normed = true;
                kv_scattered = ring_ptr != 0;
            } else {
                self.rms_norm(
                    self.qr.as_device_ptr(),
                    self.weight_bufs[lyr.attn_q_a_norm.buf_idx].as_device_ptr(),
                    self.qr.as_device_ptr(),
                    sub_m,
                    self.cfg.n_lora_q,
                )?;
                self.quantize_q8_1(self.qr.as_device_ptr(), self.x_q8_1.as_device_ptr(), sub_m, self.cfg.n_lora_q)?;
            }
            self.matmul_q8_1(lyr.wq_b, self.x_q8_1.as_device_ptr(), self.qr.as_device_ptr(), self.q.as_device_ptr(), sub_m)?;
        } else {
            self.matmul(lyr.wq_a, cur_ptr, self.qr.as_device_ptr(), sub_m, false)?;
            self.matmul(lyr.wkv, cur_ptr, self.kv_cur.as_device_ptr(), sub_m, false)?;
            if can_fuse_frontend {
                let (ring_ptr, ring_size) = match fused_kv_slot {
                    Some(slot_idx) => {
                        let kv_ref = self.kv_slot(slot_idx);
                        (kv_ref.raw_rings[il].as_device_ptr(), kv_ref.raw_ring_size)
                    }
                    None => (0u64, self.kv.raw_ring_size),
                };
                let comp_rope = self.cfg.compress_ratios[il] != 0;
                let n_nope = DSV41_HEAD_DIM - self.cfg.n_rot;
                let dev_pos_ptr = self.dev_pos.as_device_ptr() + (sub0 * 4) as u64;
                self.launch_mla_latent_frontend(
                    self.qr.as_device_ptr(),
                    self.weight_bufs[lyr.attn_q_a_norm.buf_idx].as_device_ptr(),
                    0u64,
                    self.kv_cur.as_device_ptr(),
                    self.weight_bufs[lyr.attn_kv_a_norm.buf_idx].as_device_ptr(),
                    ring_ptr,
                    dev_pos_ptr,
                    sub_m,
                    self.cfg.n_lora_q,
                    DSV41_HEAD_DIM,
                    n_nope,
                    ring_size,
                    comp_rope,
                )?;
                kv_normed = true;
                kv_scattered = ring_ptr != 0;
            } else {
                self.rms_norm(
                    self.qr.as_device_ptr(),
                    self.weight_bufs[lyr.attn_q_a_norm.buf_idx].as_device_ptr(),
                    self.qr.as_device_ptr(),
                    sub_m,
                    self.cfg.n_lora_q,
                )?;
            }
            self.matmul(lyr.wq_b, self.qr.as_device_ptr(), self.q.as_device_ptr(), sub_m, false)?;
        }

        if !kv_normed {
            self.rms_norm(
                self.kv_cur.as_device_ptr(),
                self.weight_bufs[lyr.attn_kv_a_norm.buf_idx].as_device_ptr(),
                self.kv_cur.as_device_ptr(),
                sub_m,
                DSV41_HEAD_DIM,
            )?;
        }
        Ok(kv_scattered)
    }

    pub(super) fn launch_layer_rope_kv_write_slot(
        &self,
        il: usize,
        kv_slot_idx: usize,
        tok_off: usize,
        local_off: usize,
        run_m: usize,
    ) -> Result<(), String> {
        let nh = self.cfg.n_head;
        let hd = DSV41_HEAD_DIM;
        let kv_ref = self.kv_slot(kv_slot_idx);
        let q_ptr = self.q.as_device_ptr() + (local_off * nh * hd * 4) as u64;
        let kv_ptr = self.kv_cur.as_device_ptr() + (local_off * hd * 4) as u64;
        let ring_ptr = kv_ref.raw_rings[il].as_device_ptr();
        let dev_pos_ptr = self.dev_pos.as_device_ptr() + (tok_off * 4) as u64;
        let comp_rope = self.cfg.compress_ratios[il] != 0;
        let n_nope = hd - self.cfg.n_rot;

        if self.opt_trunk && self.cfg.n_rot <= 64 {
            self.launch_rope_q_kv_write_raw_f16(
                q_ptr,
                kv_ptr,
                ring_ptr,
                dev_pos_ptr,
                run_m,
                nh,
                hd,
                n_nope,
                comp_rope,
            )
        } else {
            self.apply_rope(q_ptr, dev_pos_ptr, run_m, nh, hd, n_nope, comp_rope, 1.0)?;
            self.apply_rope(kv_ptr, dev_pos_ptr, run_m, 1, hd, n_nope, comp_rope, 1.0)?;

            let mut kv_p = kv_ptr;
            let mut ring_p = ring_ptr;
            let mut pos_p = dev_pos_ptr;
            let mut nt_i = run_m as i32;
            let mut hd_i = hd as i32;
            let mut rs_i = kv_ref.raw_ring_size as i32;
            // SAFETY: device pointers and ring dimensions match k_kv_write_raw_f16 ABI.
            unsafe {
                self.kernels.kv_write_raw_f16.launch(
                    (div_ceil(run_m * hd, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut kv_p as *mut _ as *mut c_void,
                        &mut ring_p as *mut _ as *mut c_void,
                        &mut pos_p as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut hd_i as *mut _ as *mut c_void,
                        &mut rs_i as *mut _ as *mut c_void,
                    ],
                )
            }
        }
    }

    pub fn launch_layer_post_attn(&self, il: usize, sub0: usize, sub_m: usize, defer_hc_ffn: bool) -> Result<(), String> {
        self.launch_layer_post_attn_ext(il, sub0, sub_m, defer_hc_ffn, false)
    }

    pub(super) fn launch_layer_post_attn_ext(
        &self,
        il: usize,
        sub0: usize,
        sub_m: usize,
        defer_hc_ffn: bool,
        write_ddio: bool,
    ) -> Result<(), String> {
        let lyr = &self.layers[il];
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let inp_ptr = self.inp_buf.as_device_ptr() + (sub0 * hc * d * 4) as u64;
        let sub_tmp = self.sub_inp_tmp.as_device_ptr();
        let cur_ptr = self.cur_f32.as_device_ptr() + (sub0 * d * 4) as u64;
        let pre_prev_ptr = self.pre_prev.as_device_ptr() + (sub0 * hc * 4) as u64;
        let ffn_post_ptr = self.ffn_post.as_device_ptr() + (sub0 * hc * 4) as u64;
        let ffn_comb_ptr = self.ffn_comb.as_device_ptr() + (sub0 * hc * hc * 4) as u64;
        let dev_pos_ptr = self.dev_pos.as_device_ptr() + (sub0 * 4) as u64;
        let comp_rope = self.cfg.compress_ratios[il] != 0;
        let n_nope = DSV41_HEAD_DIM - self.cfg.n_rot;

        let attn_fused_rope_q8 = self.opt_attn && self.use_trunk_q8_1 && sub_m <= 8;
        if !attn_fused_rope_q8 {
            if self.use_trunk_q8_1 && sub_m <= 8 && self.opt_trunk && (n_nope & 31) == 0 {
                self.launch_rope_to_q8_1(
                    self.attn_out.as_device_ptr(),
                    dev_pos_ptr,
                    self.x_q8_1.as_device_ptr(),
                    sub_m,
                    self.cfg.n_head,
                    DSV41_HEAD_DIM,
                    n_nope,
                    comp_rope,
                    -1.0,
                )?;
            } else {
                self.apply_rope(
                    self.attn_out.as_device_ptr(),
                    dev_pos_ptr,
                    sub_m,
                    self.cfg.n_head,
                    DSV41_HEAD_DIM,
                    n_nope,
                    comp_rope,
                    -1.0,
                )?;
                if self.use_trunk_q8_1 && sub_m <= 8 {
                    let ng = self.cfg.o_group_count;
                    let in_g = self.cfg.n_head * DSV41_HEAD_DIM / ng;
                    self.quantize_q8_1(self.attn_out.as_device_ptr(), self.x_q8_1.as_device_ptr(), sub_m, ng * in_g)?;
                }
            }
        }

        let mut wo_b_q8_ready = false;
        if self.use_trunk_q8_1 && sub_m <= 8 && lyr.wo_a.ty == GgmlType::Q5_K {
            let ng = self.cfg.o_group_count;
            let out_g = self.cfg.o_lora_rank;
            let in_g = self.cfg.n_head * DSV41_HEAD_DIM / ng;
            let mut w_p = self.weight_bufs[lyr.wo_a.buf_idx].as_device_ptr();
            let mut xq = self.x_q8_1.as_device_ptr();
            let mut y_p = self.oa.as_device_ptr();
            let mut m_i = sub_m as i32;
            let mut ng_i = ng as i32;
            let mut og_i = out_g as i32;
            let mut ig_i = in_g as i32;
            // SAFETY: wo_a weight and Q8_1/f32 scratch buffers satisfy grouped Q5_K GEMV kernel ABIs.
            unsafe {
                if sub_m == 1
                    && self.opt_r2_q5k
                    && (out_g & 31) == 0
                    && in_g <= 4096
                    && matches!(lyr.wo_b.ty, GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::Q8_0)
                    && (ng * (out_g >> 5)) * BLOCK_Q8_1_BYTES <= self.cur_q8_1.bytes()
                {
                    let mut yq = self.cur_q8_1.as_device_ptr();
                    self.kernels.grouped_gemv_q5_k_q8_1_m1_q8out.launch(
                        ((ng * (out_g >> 5)) as u32, 1, 1),
                        (512, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w_p as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut yq as *mut _ as *mut c_void,
                            &mut ng_i as *mut _ as *mut c_void,
                            &mut og_i as *mut _ as *mut c_void,
                            &mut ig_i as *mut _ as *mut c_void,
                        ],
                    )?;
                    wo_b_q8_ready = true;
                } else if sub_m == 1 {
                    self.kernels.grouped_gemv_q5_k_q8_1_m1.launch(
                        (div_ceil(ng * ((out_g + 1) / 2), 4), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w_p as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut y_p as *mut _ as *mut c_void,
                            &mut ng_i as *mut _ as *mut c_void,
                            &mut og_i as *mut _ as *mut c_void,
                            &mut ig_i as *mut _ as *mut c_void,
                        ],
                    )?;
                } else if (2..=5).contains(&sub_m) && (out_g & 1) == 0 {
                    self.kernels.grouped_gemv_q5_k_q8_1_mt_2rows.launch(
                        (div_ceil(ng * out_g, 8), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w_p as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut y_p as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut ng_i as *mut _ as *mut c_void,
                            &mut og_i as *mut _ as *mut c_void,
                            &mut ig_i as *mut _ as *mut c_void,
                        ],
                    )?;
                } else {
                    self.kernels.grouped_gemv_q5_k_q8_1.launch(
                        (div_ceil(ng * out_g, 4), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w_p as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut y_p as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut ng_i as *mut _ as *mut c_void,
                            &mut og_i as *mut _ as *mut c_void,
                            &mut ig_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
        } else if self.use_trunk_q8_1
            && sub_m <= 8
            && matches!(lyr.wo_a.ty, GgmlType::Q6_K | GgmlType::Q8_0)
        {
            let ng = self.cfg.o_group_count;
            let out_g = self.cfg.o_lora_rank;
            let in_g = self.cfg.n_head * DSV41_HEAD_DIM / ng;
            let mut w_p = self.weight_bufs[lyr.wo_a.buf_idx].as_device_ptr();
            let mut xq = self.x_q8_1.as_device_ptr();
            let mut y_p = self.oa.as_device_ptr();
            let mut m_i = sub_m as i32;
            let mut ng_i = ng as i32;
            let mut og_i = out_g as i32;
            let mut ig_i = in_g as i32;
            match lyr.wo_a.ty {
                GgmlType::Q6_K => {
                    // SAFETY: wo_a Q6_K weight, x_q8_1, and oa satisfy grouped Q6_K GEMV ABI.
                    unsafe {
                        if (1..=5).contains(&sub_m) {
                            let pairs_per_group = (out_g + 1) >> 1;
                            self.kernels.grouped_gemv_q6_k_q8_1_mt_2rows.launch(
                                (div_ceil(ng * pairs_per_group, 4), 1, 1),
                                (128, 1, 1),
                                0,
                                &self.stream,
                                &mut [
                                    &mut w_p as *mut _ as *mut c_void,
                                    &mut xq as *mut _ as *mut c_void,
                                    &mut y_p as *mut _ as *mut c_void,
                                    &mut m_i as *mut _ as *mut c_void,
                                    &mut ng_i as *mut _ as *mut c_void,
                                    &mut og_i as *mut _ as *mut c_void,
                                    &mut ig_i as *mut _ as *mut c_void,
                                ],
                            )?;
                        } else {
                            self.kernels.grouped_gemv_q6_k_q8_1.launch(
                                (div_ceil(ng * out_g, 4), 1, 1),
                                (128, 1, 1),
                                0,
                                &self.stream,
                                &mut [
                                    &mut w_p as *mut _ as *mut c_void,
                                    &mut xq as *mut _ as *mut c_void,
                                    &mut y_p as *mut _ as *mut c_void,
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
                    // SAFETY: wo_a Q8_0 (or per-group SoA) weight, x_q8_1, and oa satisfy grouped Q8_0 GEMV ABI.
                    unsafe {
                        if lyr.wo_a.is_q8_0_soa {
                            if (2..=5).contains(&sub_m) && (out_g & 1) == 0 {
                                self.kernels.grouped_gemv_q8_0_soa_q8_1_mt_2rows.launch(
                                    (div_ceil(ng * out_g, 8), 1, 1),
                                    (128, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut [
                                        &mut w_p as *mut _ as *mut c_void,
                                        &mut xq as *mut _ as *mut c_void,
                                        &mut y_p as *mut _ as *mut c_void,
                                        &mut m_i as *mut _ as *mut c_void,
                                        &mut ng_i as *mut _ as *mut c_void,
                                        &mut og_i as *mut _ as *mut c_void,
                                        &mut ig_i as *mut _ as *mut c_void,
                                    ],
                                )?;
                            } else {
                                self.kernels.grouped_gemv_q8_0_soa_q8_1_mt.launch(
                                    (div_ceil(ng * out_g, 4), 1, 1),
                                    (128, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut [
                                        &mut w_p as *mut _ as *mut c_void,
                                        &mut xq as *mut _ as *mut c_void,
                                        &mut y_p as *mut _ as *mut c_void,
                                        &mut m_i as *mut _ as *mut c_void,
                                        &mut ng_i as *mut _ as *mut c_void,
                                        &mut og_i as *mut _ as *mut c_void,
                                        &mut ig_i as *mut _ as *mut c_void,
                                    ],
                                )?;
                            }
                        } else {
                            self.kernels.grouped_gemv_q8_0_q8_1.launch(
                                (div_ceil(ng * out_g, 4), 1, 1),
                                (128, 1, 1),
                                0,
                                &self.stream,
                                &mut [
                                    &mut w_p as *mut _ as *mut c_void,
                                    &mut xq as *mut _ as *mut c_void,
                                    &mut y_p as *mut _ as *mut c_void,
                                    &mut m_i as *mut _ as *mut c_void,
                                    &mut ng_i as *mut _ as *mut c_void,
                                    &mut og_i as *mut _ as *mut c_void,
                                    &mut ig_i as *mut _ as *mut c_void,
                                ],
                            )?;
                        }
                    }
                }
                other => return Err(format!("unsupported wo_a q8_1 dtype {other:?}")),
            }
        } else if sub_m <= 16
            && matches!(lyr.wo_a.ty, GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::Q8_0)
        {
            let mut w_p = self.weight_bufs[lyr.wo_a.buf_idx].as_device_ptr();
            let mut x_p = self.attn_out.as_device_ptr();
            let mut y_p = self.oa.as_device_ptr();
            let mut m_i = sub_m as i32;
            let mut ng_i = self.cfg.o_group_count as i32;
            let mut og_i = self.cfg.o_lora_rank as i32;
            let mut ig_i = (self.cfg.n_head * DSV41_HEAD_DIM / self.cfg.o_group_count) as i32;
            let grp_fn = match lyr.wo_a.ty {
                GgmlType::Q5_K => &self.kernels.grouped_gemv_q5_k_f32,
                GgmlType::Q6_K => &self.kernels.grouped_gemv_q6_k_f32,
                GgmlType::Q8_0 => {
                    if lyr.wo_a.is_q8_0_soa {
                        &self.kernels.grouped_gemv_q8_0_soa_f32
                    } else {
                        &self.kernels.grouped_gemv_q8_0_f32
                    }
                }
                other => return Err(format!("unsupported wo_a f32 dtype {other:?}")),
            };
            // SAFETY: wo_a weight, attn_out, and oa satisfy selected grouped f32 GEMV kernel ABI.
            unsafe {
                grp_fn.launch(
                    (div_ceil(self.cfg.o_group_count * self.cfg.o_lora_rank, 4), sub_m as u32, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut w_p as *mut _ as *mut c_void,
                        &mut x_p as *mut _ as *mut c_void,
                        &mut y_p as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut ng_i as *mut _ as *mut c_void,
                        &mut og_i as *mut _ as *mut c_void,
                        &mut ig_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
        } else {
            let ng = self.cfg.o_group_count;
            let out_g = self.cfg.o_lora_rank;
            let in_g = self.cfg.n_head * DSV41_HEAD_DIM / ng;
            let wf_p = self.w_f16_stage.as_device_ptr();
            self.dequant_wo_a_f16(lyr.wo_a, wf_p)?;
            let xf_p = self.x_f16_stage.as_device_ptr();
            self.f32_to_f16(self.attn_out.as_device_ptr(), xf_p, sub_m * ng * in_g)?;
            self._cublas.gemm_strided_batched_f16_in(
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                out_g,
                sub_m,
                in_g,
                1.0,
                wf_p,
                in_g,
                (out_g * in_g) as i64,
                xf_p,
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
        }

        if wo_b_q8_ready {
            self.matmul_q8_1(lyr.wo_b, self.cur_q8_1.as_device_ptr(), self.oa.as_device_ptr(), cur_ptr, 1)?;
            if self.lora_active {
                if let Some(ref pair) = lyr.wo_b_lora {
                    pair.apply_q8_1(
                        &self.lora_ptx,
                        self.cur_q8_1.as_device_ptr(),
                        cur_ptr,
                        self.lora_scales_ptr(sub0),
                        1,
                        &self.stream,
                    )?;
                }
            }
        } else {
            self.matmul(lyr.wo_b, self.oa.as_device_ptr(), cur_ptr, sub_m, false)?;
            if self.lora_active {
                if let Some(ref pair) = lyr.wo_b_lora {
                    pair.apply_f32(
                        &self.lora_ptx,
                        self.oa.as_device_ptr(),
                        cur_ptr,
                        self.lora_scales_ptr(sub0),
                        sub_m,
                        &self.stream,
                    )?;
                }
            }
        }

        if defer_hc_ffn && self.opt_trunk && hc == 4 && d == 5120 && sub0 == 0 && sub_m <= 8 {
            let mut cur = cur_ptr;
            let mut res = inp_ptr;
            let mut post = self.attn_post.as_device_ptr();
            let mut comb = self.attn_comb.as_device_ptr();
            let mut pre_a = self.attn_pre.as_device_ptr();
            let mut nw = self.weight_bufs[lyr.ffn_norm.buf_idx].as_device_ptr();
            let mut yf = cur_ptr;
            let mut yq = self.gpu_moe_q8_x.as_device_ptr();
            let mut nt_i = sub_m as i32;
            let mut d_i = d as i32;
            let mut eps = self.cfg.rms_eps;
            // SAFETY: fused HC/RMSNorm/Q8_1 device buffers match k_hc_post_inplace_pre_rms_norm_q8_1 ABI.
            unsafe {
                self.kernels.hc_post_inplace_pre_rms_norm_q8_1.launch(
                    (sub_m as u32, 1, 1),
                    (512, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut cur as *mut _ as *mut c_void,
                        &mut res as *mut _ as *mut c_void,
                        &mut post as *mut _ as *mut c_void,
                        &mut comb as *mut _ as *mut c_void,
                        &mut pre_a as *mut _ as *mut c_void,
                        &mut nw as *mut _ as *mut c_void,
                        &mut yf as *mut _ as *mut c_void,
                        &mut yq as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                    ],
                )?;
            }
        } else {
            if hc == 4 && (d & 3) == 0 {
                let mut cur = cur_ptr;
                let mut res = inp_ptr;
                let mut post = self.attn_post.as_device_ptr();
                let mut comb = self.attn_comb.as_device_ptr();
                let mut nt_i = sub_m as i32;
                let mut d_i = d as i32;
                // SAFETY: cur_ptr, inp_ptr, attn_post, and attn_comb match k_hc_post_inplace ABI.
                unsafe {
                    self.kernels.hc_post_inplace.launch(
                        (div_ceil(sub_m * (d / 4), 256), 1, 1),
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
                    )?;
                }
            } else {
                self.hc_post(
                    cur_ptr,
                    inp_ptr,
                    self.attn_post.as_device_ptr(),
                    self.attn_comb.as_device_ptr(),
                    sub_tmp,
                    sub_m,
                )?;
                self.inp_buf.copy_from_dev_async(
                    sub0 * hc * d * 4,
                    sub_tmp,
                    sub_m * hc * d * 4,
                    &self.stream,
                )?;
            }

            if !defer_hc_ffn {
                self.hc_mixes(
                    inp_ptr,
                    lyr.hc_ffn_fn,
                    lyr.hc_ffn_scale,
                    lyr.hc_ffn_base,
                    pre_prev_ptr,
                    ffn_post_ptr,
                    ffn_comb_ptr,
                    sub_m,
                )?;
            }
            if self.opt_trunk && hc == 4 && d == 5120 && sub0 == 0 && sub_m <= 8 {
                self.launch_hc_pre_rms_norm_q8_1(
                    inp_ptr,
                    self.attn_pre.as_device_ptr(),
                    self.weight_bufs[lyr.ffn_norm.buf_idx].as_device_ptr(),
                    cur_ptr,
                    self.gpu_moe_q8_x.as_device_ptr(),
                    sub_m,
                    d,
                    false,
                )?;
            } else {
                self.hc_pre(inp_ptr, self.attn_pre.as_device_ptr(), cur_ptr, sub_m)?;
                self.rms_norm(
                    cur_ptr,
                    self.weight_bufs[lyr.ffn_norm.buf_idx].as_device_ptr(),
                    cur_ptr,
                    sub_m,
                    d,
                )?;
            }
        }

        self.matmul(lyr.ffn_gate_inp, cur_ptr, self.moe_logits.as_device_ptr(), sub_m, sub_m <= 32)?;
        {
            let orig_b_p = self.weight_bufs[lyr.exp_probs_b.buf_idx].as_device_ptr();
            if let Some(guarded_b_p) = self.compact_shortlist_ptx.non_bos_guarded_bias_dev(il) {
                let runs = self.compact_shortlist_ptx.non_bos_subchunk_runs(sub0, sub_m);
                let single_run = runs.len() == 1;
                for (run_off, run_len, is_non_bos) in runs {
                    let b_p = if is_non_bos { guarded_b_p } else { orig_b_p };
                    let allow_ddio = write_ddio
                        && single_run
                        && sub0 == 0
                        && run_off == 0
                        && run_len == sub_m
                        && self.can_use_ddio_post_attn(sub_m);
                    self.launch_moe_route_slice(il, cur_ptr, sub0, run_off, run_len, b_p, allow_ddio)?;
                }
            } else {
                let allow_ddio = write_ddio && sub0 == 0 && self.can_use_ddio_post_attn(sub_m);
                self.launch_moe_route_slice(il, cur_ptr, sub0, 0, sub_m, orig_b_p, allow_ddio)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_moe_route_slice(
        &self,
        il: usize,
        cur_ptr: u64,
        sub0: usize,
        run_off: usize,
        run_len: usize,
        bias_ptr: u64,
        allow_ddio: bool,
    ) -> Result<(), String> {
        let lyr = &self.layers[il];
        let d = self.cfg.n_embd;
        let mut l_p =
            self.moe_logits.as_device_ptr() + (run_off * self.cfg.n_expert * 4) as u64;
        let mut b_p = bias_ptr;
        let mut ids_p = self.dev_topk_ids.as_device_ptr()
            + ((sub0 + run_off) * self.cfg.n_expert_used * 4) as u64;
        let mut w_p = self.dev_topk_weights.as_device_ptr()
            + ((sub0 + run_off) * self.cfg.n_expert_used * 4) as u64;
        let mut nt_i = run_len as i32;
        let mut ne_i = self.cfg.n_expert as i32;
        let mut tk_i = self.cfg.n_expert_used as i32;
        let mut ws = if self.cfg.n_expert_used > 1 {
            self.cfg.expert_weights_scale
        } else {
            1.0
        };
        if self.cassette_active {
            if let Some(ref cb_buf) = lyr.cassette_bias {
                let rb_p = self.cassette_betas_ptr(sub0 + run_off);
                self.compact_shortlist_ptx.add_cassette_bias_f32(
                    l_p,
                    cb_buf.as_device_ptr(),
                    rb_p,
                    run_len,
                    self.cfg.n_expert,
                    &self.stream,
                )?;
            }
        }
        // SAFETY: moe_logits, exp_probs_b, router_steer, mailbox, and topk output buffers match moe_route kernel ABIs.
        unsafe {
            if allow_ddio {
                let mut sb_p: u64 = lyr.router_steer.as_ref().map_or(0, |b| b.as_device_ptr());
                let mut rs_p: u64 = if sb_p != 0 {
                    self.steer_scales_ptr(sub0 + run_off)
                } else {
                    0
                };
                let mut cur_dev_p = cur_ptr + (run_off * d * 4) as u64;
                let mut mb_ids_p = self.host_mailbox.dptr_topk_ids();
                let mut mb_w_p = self.host_mailbox.dptr_topk_weights();
                let mut mb_cur_p = self.host_mailbox.dptr_cur_f32();
                let mut seq_cnt_p = self.d_mailbox_seq_counter.as_device_ptr();
                let mut mb_seq_p = self.host_mailbox.dptr_seq();
                let mut cur_len_i = (run_len * d) as i32;
                let mut sl_i = i32::from(self.router_steer_space.is_logit_space());
                self.kernels.moe_route_warp_ddio.launch(
                    (1, 1, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut l_p as *mut _ as *mut c_void,
                        &mut b_p as *mut _ as *mut c_void,
                        &mut sb_p as *mut _ as *mut c_void,
                        &mut rs_p as *mut _ as *mut c_void,
                        &mut cur_dev_p as *mut _ as *mut c_void,
                        &mut ids_p as *mut _ as *mut c_void,
                        &mut w_p as *mut _ as *mut c_void,
                        &mut mb_ids_p as *mut _ as *mut c_void,
                        &mut mb_w_p as *mut _ as *mut c_void,
                        &mut mb_cur_p as *mut _ as *mut c_void,
                        &mut seq_cnt_p as *mut _ as *mut c_void,
                        &mut mb_seq_p as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut ne_i as *mut _ as *mut c_void,
                        &mut tk_i as *mut _ as *mut c_void,
                        &mut cur_len_i as *mut _ as *mut c_void,
                        &mut ws as *mut _ as *mut c_void,
                        &mut sl_i as *mut _ as *mut c_void,
                    ],
                )?;
            } else if let Some(ref sb_buf) = lyr.router_steer {
                let mut sb_p = sb_buf.as_device_ptr();
                let mut rs_p = self.steer_scales_ptr(sub0 + run_off);
                let mut sl_i = i32::from(self.router_steer_space.is_logit_space());
                if self.opt_trunk && self.cfg.n_expert <= 512 && self.cfg.n_expert_used <= 32 {
                    let (gx, bx) = if run_len == 1 {
                        (1u32, 32u32)
                    } else {
                        (div_ceil(run_len, 4), 128u32)
                    };
                    self.kernels.moe_route_warp_steer.launch(
                        (gx, 1, 1),
                        (bx, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut l_p as *mut _ as *mut c_void,
                            &mut b_p as *mut _ as *mut c_void,
                            &mut sb_p as *mut _ as *mut c_void,
                            &mut rs_p as *mut _ as *mut c_void,
                            &mut ids_p as *mut _ as *mut c_void,
                            &mut w_p as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void,
                            &mut ne_i as *mut _ as *mut c_void,
                            &mut tk_i as *mut _ as *mut c_void,
                            &mut ws as *mut _ as *mut c_void,
                            &mut sl_i as *mut _ as *mut c_void,
                        ],
                    )?;
                } else {
                    self.kernels.moe_route_steer.launch(
                        (run_len as u32, 1, 1),
                        (32, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut l_p as *mut _ as *mut c_void,
                            &mut b_p as *mut _ as *mut c_void,
                            &mut sb_p as *mut _ as *mut c_void,
                            &mut rs_p as *mut _ as *mut c_void,
                            &mut ids_p as *mut _ as *mut c_void,
                            &mut w_p as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void,
                            &mut ne_i as *mut _ as *mut c_void,
                            &mut tk_i as *mut _ as *mut c_void,
                            &mut ws as *mut _ as *mut c_void,
                            &mut sl_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            } else if self.opt_trunk && self.cfg.n_expert <= 512 && self.cfg.n_expert_used <= 32 {
                let (gx, bx) = if run_len == 1 {
                    (1u32, 32u32)
                } else {
                    (div_ceil(run_len, 4), 128u32)
                };
                self.kernels.moe_route_warp.launch(
                    (gx, 1, 1),
                    (bx, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut l_p as *mut _ as *mut c_void,
                        &mut b_p as *mut _ as *mut c_void,
                        &mut ids_p as *mut _ as *mut c_void,
                        &mut w_p as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut ne_i as *mut _ as *mut c_void,
                        &mut tk_i as *mut _ as *mut c_void,
                        &mut ws as *mut _ as *mut c_void,
                    ],
                )?;
            } else {
                self.kernels.moe_route.launch(
                    (run_len as u32, 1, 1),
                    (32, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut l_p as *mut _ as *mut c_void,
                        &mut b_p as *mut _ as *mut c_void,
                        &mut ids_p as *mut _ as *mut c_void,
                        &mut w_p as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut ne_i as *mut _ as *mut c_void,
                        &mut tk_i as *mut _ as *mut c_void,
                        &mut ws as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }
        Ok(())
    }

    fn prepare_non_bos_guard_contiguous(
        &self,
        start_pos: usize,
        nt: usize,
    ) -> Result<(bool, bool), String> {
        let active = self.compact_shortlist_ptx.ensure_non_bos_guard(
            &self.ctx,
            &self.stream,
            &self.model,
            &self.cfg,
            &self.host_exp_probs_b,
            self.runtime_cfg.non_bos_guard_policy(),
        )?;
        if !active {
            return Ok((false, false));
        }
        Ok(self
            .compact_shortlist_ptx
            .set_non_bos_batch_contiguous(start_pos, nt))
    }

    fn prepare_non_bos_guard_positions(&self, positions: &[i32]) -> Result<(bool, bool), String> {
        let active = self.compact_shortlist_ptx.ensure_non_bos_guard(
            &self.ctx,
            &self.stream,
            &self.model,
            &self.cfg,
            &self.host_exp_probs_b,
            self.runtime_cfg.non_bos_guard_policy(),
        )?;
        if !active {
            return Ok((false, false));
        }
        Ok(self
            .compact_shortlist_ptx
            .set_non_bos_batch_positions(positions))
    }

    pub(super) fn launch_layer_hc_ffn(&self, il: usize, sub0: usize, sub_m: usize) -> Result<(), String> {
        let lyr = &self.layers[il];
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let inp_ptr = self.inp_buf.as_device_ptr() + (sub0 * hc * d * 4) as u64;
        let pre_prev_ptr = self.pre_prev.as_device_ptr() + (sub0 * hc * 4) as u64;
        let ffn_post_ptr = self.ffn_post.as_device_ptr() + (sub0 * hc * 4) as u64;
        let ffn_comb_ptr = self.ffn_comb.as_device_ptr() + (sub0 * hc * hc * 4) as u64;
        self.hc_mixes(
            inp_ptr,
            lyr.hc_ffn_fn,
            lyr.hc_ffn_scale,
            lyr.hc_ffn_base,
            pre_prev_ptr,
            ffn_post_ptr,
            ffn_comb_ptr,
            sub_m,
        )
    }

    pub fn launch_layer_shexp(&self, il: usize, sub0: usize, sub_m: usize) -> Result<(), String> {
        let lyr = &self.layers[il];
        let d = self.cfg.n_embd;
        let ff_exp = self.cfg.n_ff_exp;
        let cur_ptr = self.cur_f32.as_device_ptr() + (sub0 * d * 4) as u64;
        let out_ptr = self.dev_moe_out.as_device_ptr() + (sub0 * d * 4) as u64;

        let q8_x_ready = self.opt_trunk && self.cfg.hc_mult == 4 && d == 5120 && sub0 == 0 && sub_m <= 8;
        if sub0 == 0 && sub_m <= 8 && !q8_x_ready {
            self.quantize_q8_1(cur_ptr, self.gpu_moe_q8_x.as_device_ptr(), sub_m, d)?;
        }

        if self.use_trunk_q8_1
            && sub_m == 1
            && lyr.ffn_gate_shexp.ty == GgmlType::Q5_K
            && lyr.ffn_up_shexp.ty == GgmlType::Q5_K
        {
            let mut wg = self.weight_bufs[lyr.ffn_gate_shexp.buf_idx].as_device_ptr();
            let mut wu = self.weight_bufs[lyr.ffn_up_shexp.buf_idx].as_device_ptr();
            let mut xq = self.gpu_moe_q8_x.as_device_ptr();
            let mut out_g = self.shexp_gate.as_device_ptr();
            let mut n_i = ff_exp as i32;
            let mut k_i = d as i32;
            let mut clamp = self.cfg.swiglu_clamp_shexp[il];
            // SAFETY: shared expert Q5_K weights, gpu_moe_q8_x, and shexp_gate match gate_up_swiglu_m1 ABIs.
            unsafe {
                if self.opt_r2_q5k && ((d >> 8) % 5) == 0 && (d >> 8) >= 5 {
                    self.kernels.q5_k_gate_up_swiglu_m1_sk5.launch(
                        (ff_exp as u32, 1, 1),
                        (160, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wg as *mut _ as *mut c_void,
                            &mut wu as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut out_g as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                            &mut clamp as *mut _ as *mut c_void,
                        ],
                    )?;
                } else {
                    self.kernels.q5_k_gate_up_swiglu_m1.launch(
                        (div_ceil(ff_exp, 2), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wg as *mut _ as *mut c_void,
                            &mut wu as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut out_g as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                            &mut clamp as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
            self.quantize_q8_1(self.shexp_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), 1, ff_exp)?;
            self.matmul_q8_1(lyr.ffn_down_shexp, self.gpu_moe_q8_mid.as_device_ptr(), self.shexp_gate.as_device_ptr(), out_ptr, 1)?;
            if self.lora_active {
                if let Some(ref pair) = lyr.ffn_down_shexp_lora {
                    pair.apply_f32(
                        &self.lora_ptx,
                        self.shexp_gate.as_device_ptr(),
                        out_ptr,
                        self.lora_scales_ptr(sub0),
                        1,
                        &self.stream,
                    )?;
                }
            }
            return Ok(());
        }

        if self.opt_mt
            && self.use_trunk_q8_1
            && sub0 == 0
            && sub_m >= 2
            && sub_m <= 8
            && (ff_exp & 31) == 0
            && lyr.ffn_gate_shexp.ty == GgmlType::Q5_K
            && lyr.ffn_up_shexp.ty == GgmlType::Q5_K
        {
            let mut wg = self.weight_bufs[lyr.ffn_gate_shexp.buf_idx].as_device_ptr();
            let mut wu = self.weight_bufs[lyr.ffn_up_shexp.buf_idx].as_device_ptr();
            let mut xq = self.gpu_moe_q8_x.as_device_ptr();
            let mut midq = self.gpu_moe_q8_mid.as_device_ptr();
            let mut m_i = sub_m as i32;
            let mut n_i = ff_exp as i32;
            let mut k_i = d as i32;
            let mut clamp = self.cfg.swiglu_clamp_shexp[il];
            // SAFETY: shared expert Q5_K weights and Q8_1 buffers match k_q5_k_gate_up_swiglu_q8_mt ABI.
            unsafe {
                self.kernels.q5_k_gate_up_swiglu_q8_mt.launch(
                    (div_ceil(ff_exp, 32), div_ceil(sub_m, 4), 1),
                    (512, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut wg as *mut _ as *mut c_void,
                        &mut wu as *mut _ as *mut c_void,
                        &mut xq as *mut _ as *mut c_void,
                        &mut midq as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut clamp as *mut _ as *mut c_void,
                    ],
                )?;
            }
            self.matmul_q8_1(lyr.ffn_down_shexp, self.gpu_moe_q8_mid.as_device_ptr(), self.shexp_gate.as_device_ptr(), out_ptr, sub_m)?;
            if self.lora_active {
                if let Some(ref pair) = lyr.ffn_down_shexp_lora {
                    pair.apply_q8_1(
                        &self.lora_ptx,
                        self.gpu_moe_q8_mid.as_device_ptr(),
                        out_ptr,
                        self.lora_scales_ptr(sub0),
                        sub_m,
                        &self.stream,
                    )?;
                }
            }
            return Ok(());
        }

        if self.use_trunk_q8_1
            && sub_m <= 8
            && (sub_m == 1 || self.opt_mt)
            && (ff_exp & 31) == 0
            && (d & 31) == 0
            && lyr.ffn_gate_shexp.ty == GgmlType::Q8_0
            && lyr.ffn_gate_shexp.is_q8_0_soa
            && lyr.ffn_up_shexp.ty == GgmlType::Q8_0
            && lyr.ffn_up_shexp.is_q8_0_soa
        {
            if sub0 != 0 {
                self.quantize_q8_1(cur_ptr, self.gpu_moe_q8_x.as_device_ptr(), sub_m, d)?;
            }
            let mut wg = self.weight_bufs[lyr.ffn_gate_shexp.buf_idx].as_device_ptr();
            let mut wu = self.weight_bufs[lyr.ffn_up_shexp.buf_idx].as_device_ptr();
            let mut xq = self.gpu_moe_q8_x.as_device_ptr();
            let mut midq = self.gpu_moe_q8_mid.as_device_ptr();
            let mut n_i = ff_exp as i32;
            let mut k_i = d as i32;
            let mut clamp = self.cfg.swiglu_clamp_shexp[il];
            if sub_m == 1 {
                // SAFETY: shared expert Q8_0 SoA weights and Q8_1 buffers match k_q8_0_soa_gate_up_swiglu_q8_m1 ABI.
                unsafe {
                    self.kernels.q8_0_soa_gate_up_swiglu_q8_m1.launch(
                        (div_ceil(ff_exp, 32), 1, 1),
                        (512, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wg as *mut _ as *mut c_void,
                            &mut wu as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut midq as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                            &mut clamp as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            } else {
                let mut m_i = sub_m as i32;
                // SAFETY: shared expert Q8_0 SoA weights and Q8_1 buffers match k_q8_0_soa_gate_up_swiglu_q8_mt ABI.
                unsafe {
                    self.kernels.q8_0_soa_gate_up_swiglu_q8_mt.launch(
                        (div_ceil(ff_exp, 32), div_ceil(sub_m, 4), 1),
                        (512, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wg as *mut _ as *mut c_void,
                            &mut wu as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut midq as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                            &mut clamp as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
            self.matmul_q8_1(
                lyr.ffn_down_shexp,
                self.gpu_moe_q8_mid.as_device_ptr(),
                self.shexp_gate.as_device_ptr(),
                out_ptr,
                sub_m,
            )?;
            if self.lora_active {
                if let Some(ref pair) = lyr.ffn_down_shexp_lora {
                    pair.apply_q8_1(
                        &self.lora_ptx,
                        self.gpu_moe_q8_mid.as_device_ptr(),
                        out_ptr,
                        self.lora_scales_ptr(sub0),
                        sub_m,
                        &self.stream,
                    )?;
                }
            }
            return Ok(());
        }

        if self.use_trunk_q8_1 && sub_m <= 8 {
            if sub0 != 0 {
                self.quantize_q8_1(cur_ptr, self.gpu_moe_q8_x.as_device_ptr(), sub_m, d)?;
            }
            self.matmul_q8_1(lyr.ffn_gate_shexp, self.gpu_moe_q8_x.as_device_ptr(), cur_ptr, self.shexp_gate.as_device_ptr(), sub_m)?;
            self.matmul_q8_1(lyr.ffn_up_shexp, self.gpu_moe_q8_x.as_device_ptr(), cur_ptr, self.shexp_up.as_device_ptr(), sub_m)?;
        } else {
            self.matmul(lyr.ffn_gate_shexp, cur_ptr, self.shexp_gate.as_device_ptr(), sub_m, false)?;
            self.matmul(lyr.ffn_up_shexp, cur_ptr, self.shexp_up.as_device_ptr(), sub_m, false)?;
        }

        {
            let n_swi = sub_m * ff_exp;
            let mut g_p = self.shexp_gate.as_device_ptr();
            let mut u_p = self.shexp_up.as_device_ptr();
            let mut n_i = n_swi as i32;
            let mut clamp = self.cfg.swiglu_clamp_shexp[il];
            // SAFETY: shexp_gate and shexp_up each hold >= n_swi f32 elements.
            unsafe {
                self.kernels.swiglu_clamp.launch(
                    (div_ceil(n_swi, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut g_p as *mut _ as *mut c_void,
                        &mut u_p as *mut _ as *mut c_void,
                        &mut g_p as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut clamp as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }
        if self.use_trunk_q8_1 && sub_m <= 8 {
            self.quantize_q8_1(self.shexp_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), sub_m, ff_exp)?;
            self.matmul_q8_1(lyr.ffn_down_shexp, self.gpu_moe_q8_mid.as_device_ptr(), self.shexp_gate.as_device_ptr(), out_ptr, sub_m)?;
        } else {
            self.matmul(lyr.ffn_down_shexp, self.shexp_gate.as_device_ptr(), out_ptr, sub_m, false)?;
        }
        if self.lora_active {
            if let Some(ref pair) = lyr.ffn_down_shexp_lora {
                pair.apply_f32(
                    &self.lora_ptx,
                    self.shexp_gate.as_device_ptr(),
                    out_ptr,
                    self.lora_scales_ptr(sub0),
                    sub_m,
                    &self.stream,
                )?;
            }
        }
        Ok(())
    }

    pub fn launch_layer_ffn_post(&self, il: usize, sub0: usize, sub_m: usize) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let out_ptr = self.dev_moe_out.as_device_ptr() + (sub0 * d * 4) as u64;
        let inp_ptr = self.inp_buf.as_device_ptr() + (sub0 * hc * d * 4) as u64;
        let ffn_post_ptr = self.ffn_post.as_device_ptr() + (sub0 * hc * 4) as u64;
        let ffn_comb_ptr = self.ffn_comb.as_device_ptr() + (sub0 * hc * hc * 4) as u64;
        if hc == 4 && (d & 3) == 0 {
            let mut cur = out_ptr;
            let mut res = inp_ptr;
            let mut post = ffn_post_ptr;
            let mut comb = ffn_comb_ptr;
            let mut nt_i = sub_m as i32;
            let mut d_i = d as i32;
            // SAFETY: out_ptr, inp_ptr, ffn_post_ptr, and ffn_comb_ptr match k_hc_post_inplace ABI.
            unsafe {
                self.kernels.hc_post_inplace.launch(
                    (div_ceil(sub_m * (d / 4), 256), 1, 1),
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
                )?;
            }
        } else {
            let sub_tmp = self.sub_inp_tmp.as_device_ptr();
            self.hc_post(out_ptr, inp_ptr, ffn_post_ptr, ffn_comb_ptr, sub_tmp, sub_m)?;
            self.inp_buf.copy_from_dev_async(
                sub0 * hc * d * 4,
                sub_tmp,
                sub_m * hc * d * 4,
                &self.stream,
            )?;
        }
        if let (Some(op), Some(proj)) = (
            self.ortho_proj_ptx.as_ref(),
            self.layers.get(il).and_then(|l| l.ortho_proj.as_ref()),
        ) {
            op.apply_layer_f32(
                inp_ptr,
                proj,
                self.proj_scales_ptr(sub0),
                sub_m,
                hc,
                self.ortho_proj_mode.is_half_space(),
                &self.stream,
            )?;
        }
        Ok(())
    }

    pub fn launch_head(&self, nt: usize, all_logits: bool) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let (rows, inp_ptr, pre_ptr) = if all_logits {
            (nt, self.inp_buf.as_device_ptr(), self.pre_prev.as_device_ptr())
        } else {
            (
                1usize,
                self.inp_buf.as_device_ptr() + ((nt - 1) * hc * d * 4) as u64,
                self.pre_prev.as_device_ptr() + ((nt - 1) * hc * 4) as u64,
            )
        };
        if self.opt_trunk && hc == 4 && d == 5120 && rows <= 8 {
            let yq = if self.use_trunk_q8_1 { self.cur_q8_1.as_device_ptr() } else { 0 };
            self.launch_hc_pre_rms_norm_q8_1(
                inp_ptr,
                pre_ptr,
                self.weight_bufs[self.output_norm.buf_idx].as_device_ptr(),
                self.cur_f32.as_device_ptr(),
                yq,
                rows,
                d,
                false,
            )?;
            if self.use_trunk_q8_1 {
                return self.matmul_q8_1(
                    self.output_weight,
                    self.cur_q8_1.as_device_ptr(),
                    self.cur_f32.as_device_ptr(),
                    self.dev_logits.as_device_ptr(),
                    rows,
                );
            }
            return self.matmul(
                self.output_weight,
                self.cur_f32.as_device_ptr(),
                self.dev_logits.as_device_ptr(),
                rows,
                false,
            );
        }
        self.hc_pre(inp_ptr, pre_ptr, self.cur_f32.as_device_ptr(), rows)?;
        self.rms_norm(
            self.cur_f32.as_device_ptr(),
            self.weight_bufs[self.output_norm.buf_idx].as_device_ptr(),
            self.cur_f32.as_device_ptr(),
            rows,
            d,
        )?;
        self.matmul(
            self.output_weight,
            self.cur_f32.as_device_ptr(),
            self.dev_logits.as_device_ptr(),
            rows,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn run_moe_decode_m1(
        &mut self,
        target: DecodeGraphTarget,
        il: usize,
        n_cpu: usize,
        cur_len: usize,
        defer_hc_ffn: bool,
        use_dg: bool,
        use_ddio: bool,
        do_gpu_prof: bool,
        cap: &mut GraphCaptureState,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let ff_exp = self.cfg.n_ff_exp;
        let expert_bytes = (self.moe.layers[il].gate_mat_bytes
            + self.moe.layers[il].up_mat_bytes
            + self.moe.layers[il].down_mat_bytes) as u64;
        if do_gpu_prof {
            if let Some(ref gb) = self.gpu_breakdown {
                gb.ev_layers[il][7].record(&self.stream)?;
            }
        }
        let t_gpu_hits = Instant::now();
        let n_hits = self.gpu_hits.len();
        self.phase_telemetry.vram_bytes_moved = self
            .phase_telemetry
            .vram_bytes_moved
            .saturating_add((n_hits as u64).saturating_mul(expert_bytes));
        if n_hits > 0 {
            let lr = &self.moe.layers[il];
            let same_gu = lr.gate_ty == lr.up_ty;
            if same_gu && n_hits <= 6 {
                let mut g_ptrs = [0u64; 6];
                let mut u_ptrs = [0u64; 6];
                let mut d_ptrs = [0u64; 6];
                let mut wts = [0.0f32; 6];
                for (h, &(loc, eid)) in self.gpu_hits.iter().enumerate() {
                    g_ptrs[h] = loc.gate_ptr;
                    u_ptrs[h] = loc.up_ptr;
                    d_ptrs[h] = loc.down_ptr;
                    wts[h] = self.exp_pairs[eid][0].1;
                }
                self.launch_moe6_full(
                    lr.gate_ty,
                    lr.down_ty,
                    &g_ptrs,
                    &u_ptrs,
                    &d_ptrs,
                    &wts,
                    n_hits,
                    ff_exp,
                    d,
                    self.cfg.swiglu_clamp_exp[il],
                    self.dev_moe_out.as_device_ptr(),
                    self.opt_gpu_soa,
                )?;
            } else {
                for &(loc, eid) in &self.gpu_hits {
                    let w = self.exp_pairs[eid][0].1;
                    self.matmul_iq_vram(loc.gate_ty, loc.gate_ptr, self.gpu_moe_q8_x.as_device_ptr(), true, false, self.gpu_moe_gate.as_device_ptr(), 1, ff_exp, d, self.opt_gpu_soa)?;
                    self.matmul_iq_vram(loc.up_ty, loc.up_ptr, self.gpu_moe_q8_x.as_device_ptr(), true, false, self.gpu_moe_up.as_device_ptr(), 1, ff_exp, d, self.opt_gpu_soa)?;
                    let mut gp = self.gpu_moe_gate.as_device_ptr();
                    let mut up = self.gpu_moe_up.as_device_ptr();
                    let mut ni = ff_exp as i32;
                    let mut cl = self.cfg.swiglu_clamp_exp[il];
                    // SAFETY: gpu_moe_gate and gpu_moe_up hold >= ff_exp f32 elements.
                    unsafe {
                        self.kernels.swiglu_clamp.launch((div_ceil(ff_exp, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [&mut gp as *mut _ as *mut c_void, &mut up as *mut _ as *mut c_void, &mut gp as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void])?;
                    }
                    self.quantize_q8_1(self.gpu_moe_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), 1, ff_exp)?;
                    self.matmul_iq_vram(loc.down_ty, loc.down_ptr, self.gpu_moe_q8_mid.as_device_ptr(), true, false, self.gpu_moe_down.as_device_ptr(), 1, d, ff_exp, self.opt_gpu_soa)?;
                    self.dev_row_idxs.upload_at_async(0, &[0i32], &self.stream)?;
                    self.dev_row_weights.upload_at_async(0, &[w], &self.stream)?;
                    let mut dst_p = self.dev_moe_out.as_device_ptr();
                    let mut src_p = self.gpu_moe_down.as_device_ptr();
                    let mut tp = self.dev_row_idxs.as_device_ptr();
                    let mut wp = self.dev_row_weights.as_device_ptr();
                    let mut m_i = 1i32;
                    let mut d_i = d as i32;
                    // SAFETY: dev_moe_out, gpu_moe_down, and index/weight buffers satisfy k_weighted_add_rows ABI.
                    unsafe {
                        self.kernels.weighted_add_rows.launch((div_ceil(d / 4, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [&mut dst_p as *mut _ as *mut c_void, &mut src_p as *mut _ as *mut c_void, &mut tp as *mut _ as *mut c_void, &mut wp as *mut _ as *mut c_void, &mut m_i as *mut _ as *mut c_void, &mut d_i as *mut _ as *mut c_void])?;
                    }
                }
            }
        }
        self.phase_telemetry.gpu_trunk_us = self
            .phase_telemetry
            .gpu_trunk_us
            .saturating_add(t_gpu_hits.elapsed().as_micros() as u64);
        if do_gpu_prof {
            if let Some(ref gb) = self.gpu_breakdown {
                gb.ev_layers[il][8].record(&self.stream)?;
            }
        }
        if defer_hc_ffn {
            let t_hc = Instant::now();
            self.run_or_capture_hc_ffn(target, 1, il, use_dg, cap)?;
            self.phase_telemetry.gpu_trunk_us = self
                .phase_telemetry
                .gpu_trunk_us
                .saturating_add(t_hc.elapsed().as_micros() as u64);
        }

        if n_cpu > 0 {
            let cur_sl: &[f32] = if use_ddio {
                &self.host_mailbox.host_ref().cur_f32[..cur_len]
            } else {
                // SAFETY: stream_d2h completed DMA into pin_cur and cur_len fits in allocated buffer.
                unsafe { pin_slice::<f32>(&self.pin_cur, cur_len) }
            };
            // SAFETY: pin_moe_out is disjoint from pin_cur/host_mailbox and holds >= cur_len f32 elements.
            let moe_out_sl = unsafe {
                core::slice::from_raw_parts_mut(self.pin_moe_out.as_mut_ptr() as *mut f32, cur_len)
            };
            let t_cpu = Instant::now();
            let r4_before = self.moe.r4_stats_snapshot();
            let mut n_cpu_exec = n_cpu;
            if self.vcache.enabled && n_cpu >= self.decode_pcie_min {
                let n_pcie_dec = if n_cpu >= 6 { 2 } else { 1 };
                n_cpu_exec = n_cpu - n_pcie_dec;
                let n_cpu_run = n_cpu_exec;
                // SAFETY: cur_sl, cpu_misses, and moe_out_sl remain live until wait_cpu_jobs_bg below.
                unsafe {
                    self.moe.eval_cpu_jobs_bg(il, cur_sl, 1, &self.cpu_misses[..n_cpu_run], self.cfg.swiglu_clamp_exp[il], moe_out_sl, self.pool);
                }
                let mut staged_locs: [Option<(VramExpertLoc, bool)>; 4] = [None; 4];
                let first_eid = self.cpu_misses[n_cpu_run].0;
                staged_locs[0] = Some(self.stage_pcie_expert(0, il, first_eid, self.opt_gpu_soa)?);
                for pi in 0..n_pcie_dec {
                    let buf = pi & 3;
                    let (loc, is_soa) = staged_locs[buf].ok_or("missing staged PCIe expert")?;
                    if pi + 1 < n_pcie_dec {
                        let nb = (pi + 1) & 3;
                        let neid = self.cpu_misses[n_cpu_run + pi + 1].0;
                        staged_locs[nb] = Some(self.stage_pcie_expert(nb, il, neid, self.opt_gpu_soa)?);
                    }
                    self.stream.wait_event(&self.ev_pcie_ready[buf])?;
                    let w = self.cpu_misses[n_cpu_run + pi].1[0].1;
                    if loc.gate_ty == loc.up_ty {
                        let gp = [loc.gate_ptr, 0, 0, 0, 0, 0];
                        let up = [loc.up_ptr, 0, 0, 0, 0, 0];
                        let dp = [loc.down_ptr, 0, 0, 0, 0, 0];
                        let wts = [w, 0.0, 0.0, 0.0, 0.0, 0.0];
                        self.launch_moe6_full(
                            loc.gate_ty,
                            loc.down_ty,
                            &gp,
                            &up,
                            &dp,
                            &wts,
                            1,
                            ff_exp,
                            d,
                            self.cfg.swiglu_clamp_exp[il],
                            self.dev_moe_out.as_device_ptr(),
                            is_soa,
                        )?;
                    } else {
                        self.matmul_iq_vram(loc.gate_ty, loc.gate_ptr, self.gpu_moe_q8_x.as_device_ptr(), true, false, self.gpu_moe_gate.as_device_ptr(), 1, ff_exp, d, is_soa)?;
                        self.matmul_iq_vram(loc.up_ty, loc.up_ptr, self.gpu_moe_q8_x.as_device_ptr(), true, false, self.gpu_moe_up.as_device_ptr(), 1, ff_exp, d, is_soa)?;
                        let mut gp = self.gpu_moe_gate.as_device_ptr();
                        let mut up = self.gpu_moe_up.as_device_ptr();
                        let mut ni = ff_exp as i32;
                        let mut cl = self.cfg.swiglu_clamp_exp[il];
                        // SAFETY: gpu_moe_gate and gpu_moe_up hold >= ff_exp f32 elements.
                        unsafe {
                            self.kernels.swiglu_clamp.launch((div_ceil(ff_exp, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [&mut gp as *mut _ as *mut c_void, &mut up as *mut _ as *mut c_void, &mut gp as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void])?;
                        }
                        self.quantize_q8_1(self.gpu_moe_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), 1, ff_exp)?;
                        self.matmul_iq_vram(loc.down_ty, loc.down_ptr, self.gpu_moe_q8_mid.as_device_ptr(), true, false, self.gpu_moe_down.as_device_ptr(), 1, d, ff_exp, is_soa)?;
                        self.dev_row_idxs.upload_at_async(0, &[0i32], &self.stream)?;
                        self.dev_row_weights.upload_at_async(0, &[w], &self.stream)?;
                        let mut dst_p = self.dev_moe_out.as_device_ptr();
                        let mut src_p = self.gpu_moe_down.as_device_ptr();
                        let mut tp = self.dev_row_idxs.as_device_ptr();
                        let mut wp = self.dev_row_weights.as_device_ptr();
                        let mut m_i = 1i32;
                        let mut d_i = d as i32;
                        // SAFETY: dev_moe_out, gpu_moe_down, and index/weight buffers satisfy k_weighted_add_rows ABI.
                        unsafe {
                            self.kernels.weighted_add_rows.launch((div_ceil(d / 4, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [&mut dst_p as *mut _ as *mut c_void, &mut src_p as *mut _ as *mut c_void, &mut tp as *mut _ as *mut c_void, &mut wp as *mut _ as *mut c_void, &mut m_i as *mut _ as *mut c_void, &mut d_i as *mut _ as *mut c_void])?;
                        }
                    }
                    self.ev_pcie_done[buf].record(&self.stream)?;
                }
                self.moe.wait_cpu_jobs_bg(self.pool);
            } else {
                self.moe.eval_cpu_jobs(il, cur_sl, 1, &self.cpu_misses[..n_cpu], self.cfg.swiglu_clamp_exp[il], moe_out_sl, self.pool);
            }
            let cpu_us = t_cpu.elapsed().as_micros() as u64;
            if self.profile_phases {
                self.stats.cpu_moe_us += cpu_us;
            }
            self.phase_telemetry.cpu_moe_us = self
                .phase_telemetry
                .cpu_moe_us
                .saturating_add(cpu_us);
            self.record_cpu_moe_tier_telemetry(il, n_cpu_exec, cpu_us, r4_before);
            let t_h2d = Instant::now();
            self.cur_f32.upload_at_async(0, moe_out_sl, &self.stream)?;
            self.phase_telemetry.pcie_dma_us = self
                .phase_telemetry
                .pcie_dma_us
                .saturating_add(t_h2d.elapsed().as_micros() as u64);
            self.phase_telemetry.pcie_bytes_moved = self
                .phase_telemetry
                .pcie_bytes_moved
                .saturating_add((cur_len * 4) as u64);
            let mut dst = self.dev_moe_out.as_device_ptr();
            let mut src = self.cur_f32.as_device_ptr();
            let mut n_i = cur_len as i32;
            // SAFETY: dev_moe_out and cur_f32 each hold >= cur_len f32 elements.
            unsafe {
                self.kernels.add_inplace.launch((div_ceil(cur_len, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [&mut dst as *mut _ as *mut c_void, &mut src as *mut _ as *mut c_void, &mut n_i as *mut _ as *mut c_void])?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn run_moe_decode_mt_grouped(
        &mut self,
        target: DecodeGraphTarget,
        il: usize,
        nt: usize,
        n_cpu: usize,
        cur_len: usize,
        defer_hc_ffn: bool,
        use_dg: bool,
        use_ddio: bool,
        cap: &mut GraphCaptureState,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let ff_exp = self.cfg.n_ff_exp;
        let expert_bytes = (self.moe.layers[il].gate_mat_bytes
            + self.moe.layers[il].up_mat_bytes
            + self.moe.layers[il].down_mat_bytes) as u64;
        let run_cpu_bg = n_cpu > 0 && !self.pcie_misses.is_empty();
        let r4_before = self.moe.r4_stats_snapshot();
        let t_cpu = Instant::now();
        if run_cpu_bg {
            let cur_sl: &[f32] = if use_ddio {
                &self.host_mailbox.host_ref().cur_f32[..cur_len]
            } else {
                // SAFETY: stream_d2h completed DMA into pin_cur and cur_len fits in allocated buffer.
                unsafe { pin_slice::<f32>(&self.pin_cur, cur_len) }
            };
            // SAFETY: pin_moe_out is disjoint from pin_cur/host_mailbox and holds >= cur_len f32 elements.
            let moe_out_sl = unsafe {
                core::slice::from_raw_parts_mut(self.pin_moe_out.as_mut_ptr() as *mut f32, cur_len)
            };
            // SAFETY: cur_sl, cpu_misses, and moe_out_sl remain live until wait_cpu_jobs_bg below.
            unsafe {
                self.moe.eval_cpu_jobs_bg(il, cur_sl, nt, &self.cpu_misses[..n_cpu], self.cfg.swiglu_clamp_exp[il], moe_out_sl, self.pool);
            }
        }

        let gate_ty = self.moe.layers[il].gate_ty;
        let up_ty = self.moe.layers[il].up_ty;
        debug_assert_eq!(gate_ty, up_ty);
        let down_ty = self.moe.layers[il].down_ty;
        let desc_sz = core::mem::size_of::<MoeGroupDesc>();
        let mut desc_cursor = 0usize;

        let t_gpu_grp = Instant::now();
        let pcie_us_before = self.phase_telemetry.pcie_dma_us;
        self.phase_telemetry.vram_bytes_moved = self
            .phase_telemetry
            .vram_bytes_moved
            .saturating_add((self.gpu_hits.len() as u64).saturating_mul(expert_bytes));
        if !self.gpu_hits.is_empty() {
            let mut mid_slot = 0usize;
            // SAFETY: pin_moe_descs is pinned host memory sized for MAX_GROUPED_MOE_DESCS MoeGroupDesc entries.
            let descs_sl = unsafe {
                core::slice::from_raw_parts_mut(
                    self.pin_moe_descs.as_mut_ptr() as *mut MoeGroupDesc,
                    MAX_GROUPED_MOE_DESCS,
                )
            };
            for i in 0..self.gpu_hits.len() {
                let (loc, eid) = self.gpu_hits[i];
                for chunk in self.exp_pairs[eid].chunks(4) {
                    let mut tok_ids = [0i32; 4];
                    let mut weights = [0.0f32; 4];
                    for (j, &(t, w)) in chunk.iter().enumerate() {
                        tok_ids[j] = t as i32;
                        weights[j] = w;
                    }
                    descs_sl[desc_cursor] = MoeGroupDesc {
                        gate_ptr: loc.gate_ptr,
                        up_ptr: loc.up_ptr,
                        down_ptr: loc.down_ptr,
                        m_cnt: chunk.len() as i32,
                        mid_base: mid_slot as i32,
                        tok_ids,
                        weights,
                    };
                    mid_slot += chunk.len();
                    desc_cursor += 1;
                }
            }
            if desc_cursor > 0 {
                // SAFETY: pin_moe_descs is pinned host memory valid for desc_cursor * desc_sz bytes and outlives stream execution.
                unsafe {
                    self.dev_moe_descs.upload_at_async_raw(
                        0,
                        self.pin_moe_descs.as_ptr(),
                        desc_cursor * desc_sz,
                        &self.stream,
                    )?;
                }
                self.phase_telemetry.pcie_bytes_moved = self
                    .phase_telemetry
                    .pcie_bytes_moved
                    .saturating_add((desc_cursor * desc_sz) as u64);
                self.launch_moe_grouped_full(
                    gate_ty,
                    down_ty,
                    self.dev_moe_descs.as_device_ptr(),
                    desc_cursor,
                    ff_exp,
                    d,
                    self.cfg.swiglu_clamp_exp[il],
                    self.dev_moe_out.as_device_ptr(),
                    self.opt_gpu_soa,
                )?;
            }
        }

        if !self.pcie_misses.is_empty() {
            let mut pcie_arr = [0usize; 8];
            let pcie_n = self.pcie_misses.len().min(pcie_arr.len());
            pcie_arr[..pcie_n].copy_from_slice(&self.pcie_misses[..pcie_n]);
            for batch in pcie_arr[..pcie_n].chunks(4) {
                let mut staged = [VramExpertLoc {
                    gate_ptr: 0, up_ptr: 0, down_ptr: 0,
                    gate_ty, up_ty, down_ty,
                }; 4];
                for (b, &eid) in batch.iter().enumerate() {
                    staged[b] = self.stage_pcie_expert(b, il, eid, self.opt_gpu_soa)?.0;
                }
                for b in 0..batch.len() {
                    self.stream.wait_event(&self.ev_pcie_ready[b])?;
                }
                let desc_off = desc_cursor;
                let mut mid_slot = 0usize;
                {
                    // SAFETY: pin_moe_descs is pinned host memory sized for MAX_GROUPED_MOE_DESCS entries and disjoint per slice.
                    let descs_sl = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.pin_moe_descs.as_mut_ptr() as *mut MoeGroupDesc,
                            MAX_GROUPED_MOE_DESCS,
                        )
                    };
                    for (b, &eid) in batch.iter().enumerate() {
                        let loc = staged[b];
                        for chunk in self.exp_pairs[eid].chunks(4) {
                            let mut tok_ids = [0i32; 4];
                            let mut weights = [0.0f32; 4];
                            for (j, &(t, w)) in chunk.iter().enumerate() {
                                tok_ids[j] = t as i32;
                                weights[j] = w;
                            }
                            descs_sl[desc_cursor] = MoeGroupDesc {
                                gate_ptr: loc.gate_ptr,
                                up_ptr: loc.up_ptr,
                                down_ptr: loc.down_ptr,
                                m_cnt: chunk.len() as i32,
                                mid_base: mid_slot as i32,
                                tok_ids,
                                weights,
                            };
                            mid_slot += chunk.len();
                            desc_cursor += 1;
                        }
                    }
                }
                let batch_descs = desc_cursor - desc_off;
                if batch_descs > 0 {
                    let byte_off = desc_off * desc_sz;
                    // SAFETY: pin_moe_descs is pinned host memory valid over [byte_off..byte_off + batch_descs * desc_sz] and outlives stream execution.
                    unsafe {
                        self.dev_moe_descs.upload_at_async_raw(
                            byte_off,
                            self.pin_moe_descs.as_ptr().add(byte_off),
                            batch_descs * desc_sz,
                            &self.stream,
                        )?;
                    }
                    self.phase_telemetry.pcie_bytes_moved = self
                        .phase_telemetry
                        .pcie_bytes_moved
                        .saturating_add((batch_descs * desc_sz) as u64);
                    self.launch_moe_grouped_full(
                        gate_ty,
                        down_ty,
                        self.dev_moe_descs.as_device_ptr() + byte_off as u64,
                        batch_descs,
                        ff_exp,
                        d,
                        self.cfg.swiglu_clamp_exp[il],
                        self.dev_moe_out.as_device_ptr(),
                        self.opt_gpu_soa,
                    )?;
                }
                for b in 0..batch.len() {
                    self.ev_pcie_done[b].record(&self.stream)?;
                }
            }
        }

        let pcie_delta = self.phase_telemetry.pcie_dma_us.saturating_sub(pcie_us_before);
        let gpu_us = (t_gpu_grp.elapsed().as_micros() as u64).saturating_sub(pcie_delta);
        self.phase_telemetry.gpu_trunk_us = self
            .phase_telemetry
            .gpu_trunk_us
            .saturating_add(gpu_us);
        if defer_hc_ffn {
            let t_hc = Instant::now();
            self.run_or_capture_hc_ffn(target, nt, il, use_dg, cap)?;
            self.phase_telemetry.gpu_trunk_us = self
                .phase_telemetry
                .gpu_trunk_us
                .saturating_add(t_hc.elapsed().as_micros() as u64);
        }

        if n_cpu > 0 {
            let cpu_us = if run_cpu_bg {
                self.moe.wait_cpu_jobs_bg(self.pool);
                t_cpu.elapsed().as_micros() as u64
            } else {
                let t_fg = Instant::now();
                let cur_sl: &[f32] = if use_ddio {
                    &self.host_mailbox.host_ref().cur_f32[..cur_len]
                } else {
                    // SAFETY: pin_cur and pin_moe_out hold >= cur_len f32s and are disjoint pinned host buffers.
                    unsafe { pin_slice::<f32>(&self.pin_cur, cur_len) }
                };
                // SAFETY: pin_moe_out holds >= cur_len f32s and is uniquely borrowed here.
                let moe_out_sl = unsafe {
                    core::slice::from_raw_parts_mut(
                        self.pin_moe_out.as_mut_ptr() as *mut f32,
                        cur_len,
                    )
                };
                self.moe.eval_cpu_jobs(
                    il,
                    cur_sl,
                    nt,
                    &self.cpu_misses[..n_cpu],
                    self.cfg.swiglu_clamp_exp[il],
                    moe_out_sl,
                    self.pool,
                );
                t_fg.elapsed().as_micros() as u64
            };
            if self.profile_phases {
                self.stats.cpu_moe_us += cpu_us;
            }
            self.phase_telemetry.cpu_moe_us = self
                .phase_telemetry
                .cpu_moe_us
                .saturating_add(cpu_us);
            self.record_cpu_moe_tier_telemetry(il, n_cpu, cpu_us, r4_before);
            let t_h2d = Instant::now();
            // SAFETY: CPU MoE jobs have completed and pin_moe_out holds >= cur_len f32 elements.
            let moe_out_sl = unsafe { pin_slice::<f32>(&self.pin_moe_out, cur_len) };
            self.cur_f32.upload_at_async(0, moe_out_sl, &self.stream)?;
            self.phase_telemetry.pcie_dma_us = self
                .phase_telemetry
                .pcie_dma_us
                .saturating_add(t_h2d.elapsed().as_micros() as u64);
            self.phase_telemetry.pcie_bytes_moved = self
                .phase_telemetry
                .pcie_bytes_moved
                .saturating_add((cur_len * 4) as u64);
            let mut dst = self.dev_moe_out.as_device_ptr();
            let mut src = self.cur_f32.as_device_ptr();
            let mut n_i = cur_len as i32;
            // SAFETY: dev_moe_out and cur_f32 each hold >= cur_len f32 elements.
            unsafe {
                self.kernels.add_inplace.launch((div_ceil(cur_len, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [&mut dst as *mut _ as *mut c_void, &mut src as *mut _ as *mut c_void, &mut n_i as *mut _ as *mut c_void])?;
            }
        }
        Ok(())
    }

    fn choose_prefill_pcie_take(&self, min_toks_pcie: usize) -> usize {
        let n_gpu = self.gpu_hits.len();
        let n_miss = self.pcie_misses.len();
        if n_gpu <= 512 && n_miss <= 512 {
            let mut gpu_lens = [0usize; 512];
            let mut miss_lens = [0usize; 512];
            for (i, &(_, eid)) in self.gpu_hits.iter().enumerate() {
                gpu_lens[i] = self.exp_pairs[eid].len();
            }
            for (i, &eid) in self.pcie_misses.iter().enumerate() {
                miss_lens[i] = self.exp_pairs[eid].len();
            }
            choose_prefill_pcie_take(
                self.prefill_pcie_frac,
                &gpu_lens[..n_gpu],
                &miss_lens[..n_miss],
                min_toks_pcie,
            )
        } else {
            let gpu_lens: Vec<usize> = self
                .gpu_hits
                .iter()
                .map(|&(_, eid)| self.exp_pairs[eid].len())
                .collect();
            let miss_lens: Vec<usize> = self
                .pcie_misses
                .iter()
                .map(|&eid| self.exp_pairs[eid].len())
                .collect();
            choose_prefill_pcie_take(
                self.prefill_pcie_frac,
                &gpu_lens,
                &miss_lens,
                min_toks_pcie,
            )
        }
    }

    pub fn download_last_full_logits_row(&mut self, row_idx: usize) -> Result<Vec<f32>, String> {
        if row_idx >= self.last_logits_rows {
            return Err(format!(
                "download_last_full_logits_row: row_idx {row_idx} >= last_logits_rows {}",
                self.last_logits_rows
            ));
        }
        let out_vocab = self.output_weight.n_out;
        let byte_off = row_idx * out_vocab * 4;
        {
            // SAFETY: pin_logits holds DSV41_MAX_SPEC_M * out_vocab f32 elements and row_idx < DSV41_MAX_SPEC_M.
            let log_sl = unsafe { pin_mut_slice::<f32>(&mut self.pin_logits, out_vocab) };
            self.dev_logits
                .download_at_async(byte_off, log_sl, &self.stream)?;
        }
        self.stream.synchronize()?;
        self.phase_telemetry.pcie_bytes_moved = self
            .phase_telemetry
            .pcie_bytes_moved
            .saturating_add((out_vocab * 4) as u64);
        // SAFETY: stream.synchronize() completed DMA of out_vocab f32 logits into pin_logits.
        let log_sl = unsafe { pin_slice::<f32>(&self.pin_logits, out_vocab) };
        Ok(log_sl.to_vec())
    }

    pub(super) fn finish_head_readout(
        &mut self,
        n_logit_rows: usize,
        readout: Dsv41HeadReadout<'_>,
        pending_promote: &mut Option<(usize, [usize; 48], usize)>,
        do_head_prof: bool,
    ) -> Result<(Dsv41HeadOutput, usize), String> {
        if n_logit_rows == 0 || n_logit_rows > DSV41_MAX_SPEC_M {
            return Err(format!(
                "finish_head_readout: n_logit_rows ({n_logit_rows}) out of range 1..={DSV41_MAX_SPEC_M}"
            ));
        }
        let out_vocab = self.output_weight.n_out;
        self.last_logits_rows = n_logit_rows;
        match readout {
            Dsv41HeadReadout::Full => {
                {
                    // SAFETY: pin_logits holds DSV41_MAX_SPEC_M * out_vocab f32 elements and n_logit_rows <= DSV41_MAX_SPEC_M.
                    let log_sl =
                        unsafe { pin_mut_slice::<f32>(&mut self.pin_logits, n_logit_rows * out_vocab) };
                    self.dev_logits.download_at_async(0, log_sl, &self.stream)?;
                }
                if do_head_prof {
                    if let Some(ref gb) = self.gpu_breakdown {
                        gb.ev_head_end.record(&self.stream)?;
                    }
                }
                if let Some((prev_il, eids_buf, eids_len)) = pending_promote.take() {
                    self.record_and_promote_vcache(
                        prev_il,
                        &eids_buf[..eids_len],
                        true,
                        0.999,
                        self.runtime_cfg.vcache_hysteresis,
                    )?;
                }
                self.stream.synchronize()?;
                // SAFETY: stream.synchronize() completed DMA into pin_logits.
                let log_sl =
                    unsafe { pin_slice::<f32>(&self.pin_logits, n_logit_rows * out_vocab) };
                Ok((Dsv41HeadOutput::Full(log_sl.to_vec()), n_logit_rows * out_vocab * 4))
            }
            Dsv41HeadReadout::GreedyArgmax4B => {
                self.compact_shortlist_ptx.argmax_id_4b(
                    self.dev_logits.as_device_ptr(),
                    self.dev_compact_scratch.as_device_ptr(),
                    self.compact_argmax_layout,
                    self.dev_compact_out.as_device_ptr(),
                    n_logit_rows,
                    out_vocab,
                    &self.stream,
                )?;
                {
                    // SAFETY: pin_compact_out holds >= DSV41_MAX_SPEC_M * 4 bytes for packed i32 token IDs.
                    let dst = unsafe {
                        pin_mut_slice::<i32>(&mut self.pin_compact_out, n_logit_rows)
                    };
                    self.dev_compact_out.download_at_async(0, dst, &self.stream)?;
                }
                if do_head_prof {
                    if let Some(ref gb) = self.gpu_breakdown {
                        gb.ev_head_end.record(&self.stream)?;
                    }
                }
                if let Some((prev_il, eids_buf, eids_len)) = pending_promote.take() {
                    self.record_and_promote_vcache(
                        prev_il,
                        &eids_buf[..eids_len],
                        true,
                        0.999,
                        self.runtime_cfg.vcache_hysteresis,
                    )?;
                }
                self.stream.synchronize()?;
                // SAFETY: stream.synchronize() completed DMA of packed i32 IDs into pin_compact_out.
                let ids = unsafe { pin_slice::<i32>(&self.pin_compact_out, n_logit_rows) };
                let mut rows = Vec::with_capacity(n_logit_rows);
                for &raw_id in ids {
                    let tid = if raw_id >= 0 && (raw_id as usize) < out_vocab {
                        raw_id as usize
                    } else {
                        0
                    };
                    rows.push(Dsv41CompactRow {
                        pairs: vec![(tid, 0.0)],
                        sum_exp_all: 1.0,
                        entropy_nats: 0.0,
                    });
                }
                self.greedy_argmax_4b_steps = self.greedy_argmax_4b_steps.saturating_add(1);
                Ok((Dsv41HeadOutput::Compact(rows), n_logit_rows * 4))
            }
            Dsv41HeadReadout::CompactGreedy { want_prob_t1 } => {
                let scalar_inv_t = if want_prob_t1 { 1.0f32 } else { 0.0f32 };
                self.compact_shortlist_ptx.argmax_prob(
                    self.dev_logits.as_device_ptr(),
                    0,
                    scalar_inv_t,
                    self.dev_compact_scratch.as_device_ptr(),
                    self.compact_argmax_layout,
                    self.dev_compact_out.as_device_ptr(),
                    n_logit_rows,
                    out_vocab,
                    &self.stream,
                )?;
                {
                    // SAFETY: pin_compact_out is page-aligned and holds >= DSV41_MAX_SPEC_M Dsv41ArgmaxProbWire entries.
                    let dst = unsafe {
                        pin_mut_slice::<Dsv41ArgmaxProbWire>(&mut self.pin_compact_out, n_logit_rows)
                    };
                    self.dev_compact_out.download_at_async(0, dst, &self.stream)?;
                }
                if do_head_prof {
                    if let Some(ref gb) = self.gpu_breakdown {
                        gb.ev_head_end.record(&self.stream)?;
                    }
                }
                if let Some((prev_il, eids_buf, eids_len)) = pending_promote.take() {
                    self.record_and_promote_vcache(
                        prev_il,
                        &eids_buf[..eids_len],
                        true,
                        0.999,
                        self.runtime_cfg.vcache_hysteresis,
                    )?;
                }
                self.stream.synchronize()?;
                // SAFETY: stream.synchronize() completed DMA of Dsv41ArgmaxProbWire rows into pin_compact_out.
                let wires = unsafe {
                    pin_slice::<Dsv41ArgmaxProbWire>(&self.pin_compact_out, n_logit_rows)
                };
                let mut rows = Vec::with_capacity(n_logit_rows);
                for w in wires {
                    let tid = if w.token_id >= 0 && (w.token_id as usize) < out_vocab {
                        w.token_id as usize
                    } else {
                        0
                    };
                    let entropy_nats = if want_prob_t1 {
                        entropy_from_top1_prob(w.top1_prob)
                    } else {
                        0.0
                    };
                    rows.push(Dsv41CompactRow {
                        pairs: vec![(tid, w.max_logit)],
                        sum_exp_all: w.sum_exp_all,
                        entropy_nats,
                    });
                }
                Ok((
                    Dsv41HeadOutput::Compact(rows),
                    n_logit_rows * core::mem::size_of::<Dsv41ArgmaxProbWire>(),
                ))
            }
            Dsv41HeadReadout::CompactTopK64 { inv_temps } => {
                if inv_temps.len() != n_logit_rows {
                    return Err(format!(
                        "finish_head_readout CompactTopK64: inv_temps len {} != n_logit_rows {n_logit_rows}",
                        inv_temps.len()
                    ));
                }
                let first_inv = inv_temps[0];
                let all_same = inv_temps[1..].iter().all(|&v| v.to_bits() == first_inv.to_bits());
                let (inv_ptr, scalar_inv, h2d_bytes) = if all_same {
                    (0u64, first_inv, 0usize)
                } else {
                    {
                        // SAFETY: pin_compact_inv_temps holds DSV41_MAX_SPEC_M f32 elements and n_logit_rows <= DSV41_MAX_SPEC_M.
                        let dst = unsafe {
                            pin_mut_slice::<f32>(&mut self.pin_compact_inv_temps, n_logit_rows)
                        };
                        dst.copy_from_slice(inv_temps);
                        self.dev_compact_inv_temps
                            .upload_at_async(0, dst, &self.stream)?;
                    }
                    (
                        self.dev_compact_inv_temps.as_device_ptr(),
                        0.0f32,
                        n_logit_rows * 4,
                    )
                };
                self.compact_shortlist_ptx.logits_topk64_z(
                    self.dev_logits.as_device_ptr(),
                    inv_ptr,
                    scalar_inv,
                    DSV41_COMPACT_LOGITS_TOP_K,
                    self.dev_compact_scratch.as_device_ptr(),
                    self.compact_topk_layout,
                    self.dev_compact_out.as_device_ptr(),
                    n_logit_rows,
                    out_vocab,
                    &self.stream,
                )?;
                {
                    // SAFETY: pin_compact_out is page-aligned and holds >= DSV41_MAX_SPEC_M Dsv41CompactLogitsWire entries.
                    let dst = unsafe {
                        pin_mut_slice::<Dsv41CompactLogitsWire>(&mut self.pin_compact_out, n_logit_rows)
                    };
                    self.dev_compact_out.download_at_async(0, dst, &self.stream)?;
                }
                if do_head_prof {
                    if let Some(ref gb) = self.gpu_breakdown {
                        gb.ev_head_end.record(&self.stream)?;
                    }
                }
                if let Some((prev_il, eids_buf, eids_len)) = pending_promote.take() {
                    self.record_and_promote_vcache(
                        prev_il,
                        &eids_buf[..eids_len],
                        true,
                        0.999,
                        self.runtime_cfg.vcache_hysteresis,
                    )?;
                }
                self.stream.synchronize()?;
                // SAFETY: stream.synchronize() completed DMA of Dsv41CompactLogitsWire rows into pin_compact_out.
                let wires = unsafe {
                    pin_slice::<Dsv41CompactLogitsWire>(&self.pin_compact_out, n_logit_rows)
                };
                let mut rows = Vec::with_capacity(n_logit_rows);
                for (idx, w) in wires.iter().enumerate() {
                    let pairs = w.unpack_pairs(out_vocab);
                    let entropy_nats =
                        entropy_from_compact_pairs(&pairs, w.sum_exp_all, inv_temps[idx]);
                    rows.push(Dsv41CompactRow {
                        pairs,
                        sum_exp_all: w.sum_exp_all,
                        entropy_nats,
                    });
                }
                Ok((
                    Dsv41HeadOutput::Compact(rows),
                    h2d_bytes + n_logit_rows * core::mem::size_of::<Dsv41CompactLogitsWire>(),
                ))
            }
            Dsv41HeadReadout::CompactHist1024 {
                inv_temps,
                top_ps,
                top_ks,
            } => {
                if inv_temps.len() != n_logit_rows
                    || top_ps.len() != n_logit_rows
                    || top_ks.len() != n_logit_rows
                {
                    return Err(format!(
                        "finish_head_readout CompactHist1024: slice len mismatch (inv_temps={}, top_ps={}, top_ks={}, n_logit_rows={n_logit_rows})",
                        inv_temps.len(),
                        top_ps.len(),
                        top_ks.len(),
                    ));
                }
                let first_inv = inv_temps[0];
                let first_tp = top_ps[0];
                let first_tk = top_ks[0];
                let all_same_inv = inv_temps[1..]
                    .iter()
                    .all(|&v| v.to_bits() == first_inv.to_bits());
                let all_same_tp = top_ps[1..]
                    .iter()
                    .all(|&v| v.to_bits() == first_tp.to_bits());
                let all_same_tk = top_ks[1..].iter().all(|&v| v == first_tk);
                let mut h2d_bytes = 0usize;
                let (inv_ptr, scalar_inv) = if all_same_inv {
                    (0u64, first_inv)
                } else {
                    {
                        // SAFETY: pin_compact_inv_temps holds DSV41_MAX_SPEC_M f32 elements and n_logit_rows <= DSV41_MAX_SPEC_M.
                        let dst = unsafe {
                            pin_mut_slice::<f32>(&mut self.pin_compact_inv_temps, n_logit_rows)
                        };
                        dst.copy_from_slice(inv_temps);
                        self.dev_compact_inv_temps
                            .upload_at_async(0, dst, &self.stream)?;
                    }
                    h2d_bytes += n_logit_rows * 4;
                    (self.dev_compact_inv_temps.as_device_ptr(), 0.0f32)
                };
                let (tp_ptr, scalar_tp) = if all_same_tp {
                    (0u64, first_tp)
                } else {
                    {
                        // SAFETY: pin_compact_top_ps holds DSV41_MAX_SPEC_M f32 elements and n_logit_rows <= DSV41_MAX_SPEC_M.
                        let dst = unsafe {
                            pin_mut_slice::<f32>(&mut self.pin_compact_top_ps, n_logit_rows)
                        };
                        dst.copy_from_slice(top_ps);
                        self.dev_compact_top_ps
                            .upload_at_async(0, dst, &self.stream)?;
                    }
                    h2d_bytes += n_logit_rows * 4;
                    (self.dev_compact_top_ps.as_device_ptr(), 1.0f32)
                };
                let (tk_ptr, scalar_tk) = if all_same_tk {
                    (0u64, first_tk)
                } else {
                    {
                        // SAFETY: pin_compact_top_ks holds DSV41_MAX_SPEC_M u32 elements and n_logit_rows <= DSV41_MAX_SPEC_M.
                        let dst = unsafe {
                            pin_mut_slice::<u32>(&mut self.pin_compact_top_ks, n_logit_rows)
                        };
                        dst.copy_from_slice(top_ks);
                        self.dev_compact_top_ks
                            .upload_at_async(0, dst, &self.stream)?;
                    }
                    h2d_bytes += n_logit_rows * 4;
                    (self.dev_compact_top_ks.as_device_ptr(), 0u32)
                };
                self.compact_shortlist_ptx.logits_hist1024(
                    self.dev_logits.as_device_ptr(),
                    inv_ptr,
                    tp_ptr,
                    tk_ptr,
                    scalar_inv,
                    scalar_tp,
                    scalar_tk,
                    self.dev_compact_scratch.as_device_ptr(),
                    self.compact_hist1024_layout,
                    self.dev_hist1024_out.as_device_ptr(),
                    n_logit_rows,
                    out_vocab,
                    &self.stream,
                )?;
                {
                    // SAFETY: pin_hist1024_out is page-aligned and holds >= DSV41_MAX_SPEC_M Dsv41Hist1024Wire entries.
                    let dst = unsafe {
                        pin_mut_slice::<Dsv41Hist1024Wire>(&mut self.pin_hist1024_out, n_logit_rows)
                    };
                    self.dev_hist1024_out
                        .download_at_async(0, dst, &self.stream)?;
                }
                if do_head_prof {
                    if let Some(ref gb) = self.gpu_breakdown {
                        gb.ev_head_end.record(&self.stream)?;
                    }
                }
                if let Some((prev_il, eids_buf, eids_len)) = pending_promote.take() {
                    self.record_and_promote_vcache(
                        prev_il,
                        &eids_buf[..eids_len],
                        true,
                        0.999,
                        self.runtime_cfg.vcache_hysteresis,
                    )?;
                }
                self.stream.synchronize()?;
                // SAFETY: stream.synchronize() completed DMA of Dsv41Hist1024Wire rows into pin_hist1024_out.
                let wires = unsafe {
                    pin_slice::<Dsv41Hist1024Wire>(&self.pin_hist1024_out, n_logit_rows)
                };
                let mut rows = Vec::with_capacity(n_logit_rows);
                for (idx, w) in wires.iter().enumerate() {
                    if let Some((pairs, z)) = w.to_pairs_and_z(out_vocab) {
                        let entropy_nats =
                            entropy_from_compact_pairs(&pairs, z, inv_temps[idx]);
                        rows.push(Dsv41CompactRow {
                            pairs,
                            sum_exp_all: z,
                            entropy_nats,
                        });
                    } else {
                        rows.push(Dsv41CompactRow {
                            pairs: Vec::new(),
                            sum_exp_all: 0.0,
                            entropy_nats: 0.0,
                        });
                    }
                }
                Ok((
                    Dsv41HeadOutput::Compact(rows),
                    h2d_bytes + n_logit_rows * core::mem::size_of::<Dsv41Hist1024Wire>(),
                ))
            }
        }
    }

    pub fn forward_chunk(
        &mut self,
        tokens: &[i32],
        history: &[i32],
        start_pos: usize,
        return_logits: bool,
    ) -> Result<Option<Vec<f32>>, String> {
        self.forward_chunk_impl_slot(0, tokens, history, start_pos, return_logits, false, false)
    }

    pub fn forward_chunk_for_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
        history: &[i32],
        start_pos: usize,
        return_logits: bool,
    ) -> Result<Option<Vec<f32>>, String> {
        if slot >= self.max_slots() {
            return Err(format!(
                "forward_chunk_for_slot: slot {slot} out of range 0..{}",
                self.max_slots()
            ));
        }
        self.forward_chunk_impl_slot(slot, tokens, history, start_pos, return_logits, false, false)
    }

    pub fn forward_chunk_compact_for_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
        history: &[i32],
        start_pos: usize,
        readout: Dsv41HeadReadout<'_>,
    ) -> Result<Vec<Dsv41CompactRow>, String> {
        if slot >= self.max_slots() {
            return Err(format!(
                "forward_chunk_compact_for_slot: slot {slot} out of range 0..{}",
                self.max_slots()
            ));
        }
        match self.forward_chunk_impl_slot_readout(
            slot,
            tokens,
            history,
            start_pos,
            true,
            false,
            false,
            readout,
        )? {
            Some(Dsv41HeadOutput::Compact(rows)) => Ok(rows),
            Some(Dsv41HeadOutput::Full(_)) => Err(
                "forward_chunk_compact_for_slot requires a compact Dsv41HeadReadout variant"
                    .to_string(),
            ),
            None => Err("forward_chunk_compact_for_slot returned no logits".to_string()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_chunk_impl_slot(
        &mut self,
        kv_slot_idx: usize,
        tokens: &[i32],
        history: &[i32],
        start_pos: usize,
        return_logits: bool,
        all_logits: bool,
        spec_mode: bool,
    ) -> Result<Option<Vec<f32>>, String> {
        match self.forward_chunk_impl_slot_readout(
            kv_slot_idx,
            tokens,
            history,
            start_pos,
            return_logits,
            all_logits,
            spec_mode,
            Dsv41HeadReadout::Full,
        )? {
            Some(Dsv41HeadOutput::Full(v)) => Ok(Some(v)),
            Some(Dsv41HeadOutput::Compact(_)) => Err("unexpected compact head output".to_string()),
            None => Ok(None),
        }
    }

    pub fn forward_chunk_greedy_argmax_4b_for_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
        history: &[i32],
        start_pos: usize,
    ) -> Result<i32, String> {
        let rows = self.forward_chunk_compact_for_slot(
            slot,
            tokens,
            history,
            start_pos,
            Dsv41HeadReadout::GreedyArgmax4B,
        )?;
        let first = rows
            .first()
            .and_then(|r| r.pairs.first())
            .ok_or_else(|| "forward_chunk_greedy_argmax_4b_for_slot: empty output".to_string())?;
        Ok(first.0 as i32)
    }

    fn shift_dev_rows_left_non_overlapping(
        buf: &ti_cuda::CudaBuffer,
        drop_rows: usize,
        keep_rows: usize,
        row_bytes: usize,
        stream: &ti_cuda::CudaStream,
    ) -> Result<(), String> {
        if drop_rows == 0 || keep_rows == 0 || row_bytes == 0 {
            return Ok(());
        }
        let base = buf.as_device_ptr();
        let mut done = 0usize;
        while done < keep_rows {
            let step = (keep_rows - done).min(drop_rows);
            let dst_off = done.saturating_mul(row_bytes);
            let src_ptr = base.wrapping_add((done + drop_rows).saturating_mul(row_bytes) as u64);
            buf.copy_from_dev_async(dst_off, src_ptr, step.saturating_mul(row_bytes), stream)?;
            done += step;
        }
        Ok(())
    }

    fn compact_prefill_device_rows(
        &mut self,
        drop_rows: usize,
        keep_rows: usize,
        new_start_pos: usize,
        shift_idx: bool,
    ) -> Result<(), String> {
        if drop_rows == 0 || keep_rows == 0 {
            return Ok(());
        }
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        Self::shift_dev_rows_left_non_overlapping(
            &self.inp_buf,
            drop_rows,
            keep_rows,
            hc * d * 4,
            &self.stream,
        )?;
        Self::shift_dev_rows_left_non_overlapping(
            &self.pre_prev,
            drop_rows,
            keep_rows,
            hc * 4,
            &self.stream,
        )?;
        if shift_idx {
            if self.cfg.indexer_top_k > 0 {
                Self::shift_dev_rows_left_non_overlapping(
                    &self.topk_idx,
                    drop_rows,
                    keep_rows,
                    self.cfg.indexer_top_k * 4,
                    &self.stream,
                )?;
            }
            if self.cfg.cand_topk_blocks > 0 {
                Self::shift_dev_rows_left_non_overlapping(
                    &self.cand_blocks,
                    drop_rows,
                    keep_rows,
                    self.cfg.cand_topk_blocks * 4,
                    &self.stream,
                )?;
            }
        }
        if self.lora_active {
            Self::shift_dev_rows_left_non_overlapping(
                &self.d_lora_scales,
                drop_rows,
                keep_rows,
                4,
                &self.stream,
            )?;
        }
        if self.ortho_proj_active {
            Self::shift_dev_rows_left_non_overlapping(
                &self.d_proj_scales,
                drop_rows,
                keep_rows,
                4,
                &self.stream,
            )?;
        }
        if self.router_steer_active {
            Self::shift_dev_rows_left_non_overlapping(
                &self.d_steer_scales,
                drop_rows,
                keep_rows,
                4,
                &self.stream,
            )?;
        }
        if self.cassette_active {
            if let Some(ref d_betas) = self.d_cassette_betas {
                Self::shift_dev_rows_left_non_overlapping(
                    d_betas,
                    drop_rows,
                    keep_rows,
                    4,
                    &self.stream,
                )?;
            }
        }
        self.stream.synchronize()?;
        {
            // SAFETY: stream synced before updating pin_pos/pin_n_vis_*; keep_rows <= max_chunk.
            let pos_sl = unsafe { pin_mut_slice::<i32>(&mut self.pin_pos, keep_rows) };
            // SAFETY: pin_n_vis_r2 holds max_chunk i32 elements and keep_rows <= max_chunk.
            let r2_sl = unsafe { pin_mut_slice::<i32>(&mut self.pin_n_vis_r2, keep_rows) };
            // SAFETY: pin_n_vis_r1 holds max_chunk i32 elements and keep_rows <= max_chunk.
            let r1_sl = unsafe { pin_mut_slice::<i32>(&mut self.pin_n_vis_r1, keep_rows) };
            for i in 0..keep_rows {
                let p = (new_start_pos + i) as i32;
                pos_sl[i] = p;
                r2_sl[i] = (p + 1) / 2;
                r1_sl[i] = p + 1;
            }
            self.dev_pos.upload_at_async(0, pos_sl, &self.stream)?;
            self.dev_n_vis_r2.upload_at_async(0, r2_sl, &self.stream)?;
            self.dev_n_vis_r1.upload_at_async(0, r1_sl, &self.stream)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_chunk_impl_slot_readout(
        &mut self,
        kv_slot_idx: usize,
        tokens: &[i32],
        history: &[i32],
        start_pos: usize,
        return_logits: bool,
        all_logits: bool,
        spec_mode: bool,
        readout: Dsv41HeadReadout<'_>,
    ) -> Result<Option<Dsv41HeadOutput>, String> {
        if tokens.len() > DSV41_SHORT_FOLLOWUP_MAX_M
            && self.extract_last_tok_residuals.is_none()
        {
            if let Some(chunks) = plan_short_followup_chunks(
                self.runtime_cfg.short_followup_policy(),
                start_pos,
                tokens.len(),
                self.use_cuda_graphs,
                self.opt_mt,
                all_logits,
                spec_mode,
                false,
            ) {
                let all_lora = if self.pending_row_lora_scales.len() == tokens.len() {
                    core::mem::take(&mut self.pending_row_lora_scales)
                } else {
                    Vec::new()
                };
                let all_proj = if self.pending_row_proj_scales.len() == tokens.len() {
                    core::mem::take(&mut self.pending_row_proj_scales)
                } else {
                    Vec::new()
                };
                let all_steer = if self.pending_row_steer_scales.len() == tokens.len() {
                    core::mem::take(&mut self.pending_row_steer_scales)
                } else {
                    Vec::new()
                };
                let all_cassette = if self.pending_row_cassette_betas.len() == tokens.len() {
                    core::mem::take(&mut self.pending_row_cassette_betas)
                } else {
                    Vec::new()
                };
                let mut out = None;
                for (ci, &(off, take)) in chunks.iter().enumerate() {
                    let is_last = ci + 1 == chunks.len();
                    if all_lora.len() == tokens.len() {
                        self.set_batch_lora_scales(&all_lora[off..off + take]);
                    }
                    if all_proj.len() == tokens.len() {
                        self.set_batch_proj_scales(&all_proj[off..off + take]);
                    }
                    if all_steer.len() == tokens.len() {
                        self.set_batch_steer_scales(&all_steer[off..off + take]);
                    }
                    if all_cassette.len() == tokens.len() {
                        self.set_batch_cassette_betas(&all_cassette[off..off + take]);
                    }
                    out = self.forward_chunk_impl_slot_readout(
                        kv_slot_idx,
                        &tokens[off..off + take],
                        history,
                        start_pos + off,
                        return_logits && is_last,
                        false,
                        false,
                        readout,
                    )?;
                    self.short_followup_graph_steps =
                        self.short_followup_graph_steps.saturating_add(1);
                }
                return Ok(out);
            }
        }
        if tokens.len() > self.max_chunk
            && self.runtime_cfg.layer_major_prefill
            && !all_logits
            && !spec_mode
        {
            return self.forward_span_layer_major_readout(
                kv_slot_idx,
                tokens,
                history,
                start_pos,
                return_logits,
                readout,
            );
        }
        let nt = tokens.len();
        assert!(nt > 0 && nt <= self.max_chunk);
        assert_eq!(start_pos, self.kv_slot(kv_slot_idx).seq_len);
        assert!(start_pos + nt <= self.max_ctx);
        assert!(history.len() >= start_pos + nt);
        for &tid in tokens {
            if tid < 0 || (tid as usize) >= self.vocab_size {
                return Err(format!(
                    "forward_chunk_impl: token_id {tid} out of range 0..{}",
                    self.vocab_size
                ));
            }
        }
        if all_logits {
            assert!(nt <= DSV41_MAX_SPEC_M);
        }

        self.sync_dax_thermal_before_step();
        let t_step = Instant::now();
        let prev_telem = self.phase_telemetry;

        self.poll_vcache_and_repack()?;
        if nt >= 16
            && self.runtime_cfg.vcache_r4_dma
            && self.runtime_cfg.vcache_r4_pin_mib > 0
            && self.vcache.enabled
        {
            let _ = self.vcache.try_register_r4_slabs_capped(
                &self.ctx,
                &self.moe,
                self.runtime_cfg.vcache_r4_pin_mib.saturating_mul(1024 * 1024),
            );
        }

        let _ = self.prepare_lora_scales_for_batch(nt)?;
        let _ = self.prepare_proj_scales_for_batch(nt)?;
        let _ = self.prepare_steer_scales_for_batch(nt)?;
        let _ = self.prepare_cassette_betas_for_batch(nt)?;
        let _ = self
            .compact_shortlist_ptx
            .ensure_ptxgen(&self.ctx, self.runtime_cfg.enable_ptxgen)?;
        let (guard_has_bos, guard_mixed_bos) =
            self.prepare_non_bos_guard_contiguous(start_pos, nt)?;
        let dg_target = DecodeGraphTarget::SingleSlot(kv_slot_idx);
        let use_dg = self.can_use_decode_graphs(nt)
            && self.extract_last_tok_residuals.is_none()
            && !guard_has_bos;
        let is_graph_capture = use_dg && self.get_decode_graphs(dg_target, nt).is_none();
        let do_gpu_prof = nt == 1 && !is_graph_capture && self.gpu_breakdown.is_some();
        if do_gpu_prof {
            if let Some(ref gb) = self.gpu_breakdown {
                gb.ev_start.record(&self.stream)?;
            }
        }

        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let ff_exp = self.cfg.n_ff_exp;
        let defer_hc_ffn = self.opt_r2_hc && nt <= 8 && hc == 4 && d == 5120;
        let dspark_active = kv_slot_idx == 0
            && self.dspark_main_hidden.is_some()
            && hc == 4
            && (d & 3) == 0;
        let mut cap = GraphCaptureState::new(is_graph_capture, self.cfg.block_count, defer_hc_ffn);

        {
            // SAFETY: pin_emb holds max_chunk * d f32 elements and nt <= max_chunk.
            let emb_sl = unsafe { pin_mut_slice::<f32>(&mut self.pin_emb, nt * d) };
            Self::dequant_token_embd_rows(&self.model, self.token_embd_ty, d, tokens, emb_sl)?;
            let t_emb_h2d = Instant::now();
            self.cur_f32.upload_at_async(0, emb_sl, &self.stream)?;
            self.phase_telemetry.pcie_dma_us = self
                .phase_telemetry
                .pcie_dma_us
                .saturating_add(t_emb_h2d.elapsed().as_micros() as u64);
            self.phase_telemetry.pcie_bytes_moved = self
                .phase_telemetry
                .pcie_bytes_moved
                .saturating_add((nt * d * 4) as u64);
        }

        {
            // SAFETY: pin_pos holds max_chunk i32 elements and nt <= max_chunk.
            let pos_sl = unsafe { pin_mut_slice::<i32>(&mut self.pin_pos, nt) };
            // SAFETY: pin_n_vis_r2 holds max_chunk i32 elements and nt <= max_chunk.
            let r2_sl = unsafe { pin_mut_slice::<i32>(&mut self.pin_n_vis_r2, nt) };
            // SAFETY: pin_n_vis_r1 holds max_chunk i32 elements and nt <= max_chunk.
            let r1_sl = unsafe { pin_mut_slice::<i32>(&mut self.pin_n_vis_r1, nt) };
            for i in 0..nt {
                let p = (start_pos + i) as i32;
                pos_sl[i] = p;
                r2_sl[i] = (p + 1) / 2;
                r1_sl[i] = p + 1;
            }
            self.dev_pos.upload_at_async(0, pos_sl, &self.stream)?;
            self.dev_n_vis_r2.upload_at_async(0, r2_sl, &self.stream)?;
            self.dev_n_vis_r1.upload_at_async(0, r1_sl, &self.stream)?;
        }

        {
            let mut x = self.cur_f32.as_device_ptr();
            let mut out = self.inp_buf.as_device_ptr();
            let mut nt_i = nt as i32;
            let mut hc_i = hc as i32;
            let mut d_i = d as i32;
            // SAFETY: cur_f32 and inp_buf device buffers cover nt tokens of hc * d floats.
            unsafe {
                self.kernels.hc_init.launch(
                    (div_ceil(nt * hc * d, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut x as *mut _ as *mut c_void,
                        &mut out as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut hc_i as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }

        if do_gpu_prof {
            if let Some(ref gb) = self.gpu_breakdown {
                gb.ev_init_end.record(&self.stream)?;
            }
        }

        let async_engram = self.opt_engram && nt <= ATTN_SUBCHUNK && !self.cfg.ple_layers.is_empty();
        if async_engram {
            let te = Instant::now();
            for ei in 0..self.cfg.ple_layers.len() {
                if self.cfg.ple_layers[ei] == 0 {
                    self.prefetch_engram_slot(ei, history, start_pos, nt)?;
                }
            }
            let eng_us = te.elapsed().as_micros() as u64;
            if self.profile_phases {
                self.stats.engram_us += eng_us;
            }
            self.phase_telemetry.engram_us = self.phase_telemetry.engram_us.saturating_add(eng_us);
        }

        let n_nope = DSV41_HEAD_DIM - self.cfg.n_rot;
        let kq_scale = 1.0f32 / (DSV41_HEAD_DIM as f32).sqrt();
        let debug_stats = self.debug_stats;
        let n_subchunks = (nt + ATTN_SUBCHUNK - 1) / ATTN_SUBCHUNK;
        let mut cand_sub_max = core::mem::take(&mut self.decode_scratch.cand_sub_max);
        cand_sub_max.clear();
        cand_sub_max.resize(n_subchunks, 0);
        let mut pf_prof = PrefillProfileState::new(&self.ctx, nt >= 64 && self.prefill_profile, n_subchunks)?;
        let hoist_shexp = nt > ATTN_SUBCHUNK && align256(ff_exp * d * 2) * 3 <= FP16_STAGE_BYTES;
        let can_hoist_all = !use_dg
            && !spec_mode
            && !debug_stats
            && !do_gpu_prof
            && (0..self.cfg.block_count).all(|il| self.can_hoist_prefill_layer(il, nt));
        let allow_merge_graphs =
            use_dg && self.opt_r2_hc && self.gpu_breakdown.is_none() && !pf_prof.is_enabled() && !debug_stats;

        let trunk_step_bytes = if can_hoist_all {
            let macro_passes = div_ceil(n_subchunks, 4) as u64;
            let n_layers = self.cfg.block_count as u64;
            let approx_wqb_woa = n_layers.saturating_mul(144 * 1024 * 1024);
            let hoisted_once = self.trunk_non_shexp_vram_bytes.saturating_sub(approx_wqb_woa);
            hoisted_once
                .saturating_add(approx_wqb_woa.saturating_mul(macro_passes))
                .saturating_add(self.trunk_shexp_vram_bytes)
        } else {
            self.trunk_non_shexp_vram_bytes
                .saturating_mul(n_subchunks as u64)
                .saturating_add(if hoist_shexp {
                    self.trunk_shexp_vram_bytes
                } else {
                    self.trunk_shexp_vram_bytes.saturating_mul(n_subchunks as u64)
                })
        };
        self.phase_telemetry.vram_bytes_moved = self
            .phase_telemetry
            .vram_bytes_moved
            .saturating_add(trunk_step_bytes);

        let mut pending_promote: Option<(usize, [usize; 48], usize)> = None;
        let mut skip_next_pre_attn = false;
        let do_prefill_hot_promote = nt >= 64
            && self.runtime_cfg.prefill_hot_promote
            && !self.deterministic
            && self.vcache.enabled;
        if do_prefill_hot_promote {
            self.prefill_prompt_counts.fill(0);
        }

        let yoco_known_end = self
            .active_prompt_end_pos
            .or(if return_logits { Some(start_pos + nt) } else { None });
        let yoco_plan = if can_hoist_all
            && self.extract_last_tok_residuals.is_none()
            && yoco_known_end.is_some()
            && (self.cfg.cand_src < 0 || self.cfg.cand_src as usize >= DSV41_YOCO_SPLIT_LAYER)
            && self.cfg.kv_src.get(DSV41_YOCO_SPLIT_LAYER).copied() == Some(DSV41_YOCO_SPLIT_LAYER as i32)
            && self.cfg.topk_src.get(DSV41_YOCO_SPLIT_LAYER).copied() == Some(DSV41_YOCO_SPLIT_LAYER as i32)
        {
            let prompt_end = yoco_known_end.unwrap_or(start_pos + nt);
            let prompt_len = prompt_end.saturating_sub(start_pos);
            let plan = plan_dsv41_yoco_prefill(
                start_pos,
                prompt_len,
                self.cfg.block_count,
                self.cfg.sliding_window,
                self.runtime_cfg.ced_exact_tail_shed,
                self.runtime_cfg.yoco_prefill_keep,
                all_logits,
                spec_mode,
                if dspark_active { DSPARK_CAPTURE_MAX_M } else { 0 },
            )?;
            if plan.is_active() && prompt_end >= start_pos + nt {
                Some(plan)
            } else {
                None
            }
        } else {
            None
        };

        let mut active_nt = nt;
        let mut active_start_pos = start_pos;
        let n_layers_total = self.cfg.block_count;
        self.active_prefill_raw_valid_start = 0;
        self.active_prefill_skip_l20_comp = false;

        let loop_res: Result<(), String> = (|| {
        for il in 0..n_layers_total {
            if let Some(plan) = yoco_plan {
                if il == DSV41_YOCO_SPLIT_LAYER {
                    let req_start = plan.layer_required_start(il, n_layers_total);
                    self.active_prefill_raw_valid_start = req_start;
                    if req_start > active_start_pos {
                        self.run_layer20_comp_only_chunk(
                            kv_slot_idx,
                            active_nt,
                            active_start_pos,
                            0,
                        )?;
                        match plan.layer_active_slice(il, n_layers_total, active_start_pos, active_nt) {
                            None => {
                                self.ced_yoco_skipped_layers = self
                                    .ced_yoco_skipped_layers
                                    .saturating_add((n_layers_total - il) as u64);
                                if plan.is_yoco_compact() {
                                    let kv_mut = self.kv_slot_mut(kv_slot_idx);
                                    kv_mut.consumer_raw_valid_start = kv_mut
                                        .consumer_raw_valid_start
                                        .max(active_start_pos + active_nt);
                                }
                                active_nt = 0;
                                break;
                            }
                            Some((drop_off, keep_m)) => {
                                if drop_off > 0 {
                                    let next_start = active_start_pos + drop_off;
                                    self.compact_prefill_device_rows(drop_off, keep_m, next_start, false)?;
                                    active_start_pos = next_start;
                                    active_nt = keep_m;
                                    cand_sub_max.clear();
                                    cand_sub_max.resize(active_nt.div_ceil(ATTN_SUBCHUNK), 0);
                                    self.active_prefill_skip_l20_comp = true;
                                    if plan.is_yoco_compact() {
                                        let kv_mut = self.kv_slot_mut(kv_slot_idx);
                                        kv_mut.consumer_raw_valid_start = kv_mut
                                            .consumer_raw_valid_start
                                            .max(plan.consumer_valid_start);
                                    }
                                }
                            }
                        }
                    }
                } else if il > DSV41_YOCO_SPLIT_LAYER {
                    self.active_prefill_skip_l20_comp = false;
                    let req_start = plan.layer_required_start(il, n_layers_total);
                    self.active_prefill_raw_valid_start = req_start;
                    match plan.layer_active_slice(il, n_layers_total, active_start_pos, active_nt) {
                        None => {
                            self.ced_yoco_skipped_layers = self
                                .ced_yoco_skipped_layers
                                .saturating_add((n_layers_total - il) as u64);
                            active_nt = 0;
                            break;
                        }
                        Some((drop_off, _keep_m)) => {
                            let aligned_drop = drop_off & !(ATTN_SUBCHUNK - 1);
                            if aligned_drop > 0 && aligned_drop < active_nt {
                                let keep_aligned = active_nt - aligned_drop;
                                let next_start = active_start_pos + aligned_drop;
                                self.compact_prefill_device_rows(
                                    aligned_drop,
                                    keep_aligned,
                                    next_start,
                                    true,
                                )?;
                                let drop_subs = aligned_drop / ATTN_SUBCHUNK;
                                if drop_subs < cand_sub_max.len() {
                                    cand_sub_max.copy_within(drop_subs.., 0);
                                    cand_sub_max.truncate(keep_aligned.div_ceil(ATTN_SUBCHUNK));
                                } else {
                                    cand_sub_max.clear();
                                    cand_sub_max.resize(keep_aligned.div_ceil(ATTN_SUBCHUNK), 0);
                                }
                                active_start_pos = next_start;
                                active_nt = keep_aligned;
                            }
                        }
                    }
                }
            }
            let ratio = self.cfg.compress_ratios[il] as usize;
            let cp_dec = self.cache_prior_decision_for_layer(il, active_nt);

            if !use_dg && !spec_mode && !debug_stats && !do_gpu_prof && self.can_hoist_prefill_layer(il, active_nt) {
                self.run_hoisted_prefill_layer(
                    il,
                    kv_slot_idx,
                    active_nt,
                    history,
                    active_start_pos,
                    dspark_active,
                    &mut cand_sub_max,
                    &mut pf_prof,
                )?;
            } else {
                let mut sub0 = 0usize;
                while sub0 < active_nt {
                    let sub_idx = sub0 / ATTN_SUBCHUNK;
                    let sub_m = (active_nt - sub0).min(ATTN_SUBCHUNK);
                    let sub_pos = active_start_pos + sub0;

                    if do_gpu_prof {
                        if let Some(ref gb) = self.gpu_breakdown {
                            gb.ev_layers[il][0].record(&self.stream)?;
                        }
                    }
                    if async_engram {
                        if let Some(ei) = self.cfg.engram_index(il) {
                            self.stream.wait_event(&self.ev_engram_ready[ei])?;
                        }
                    } else if let Some(ei) = self.cfg.engram_index(il) {
                        if self.layers[il].engram_kv.is_some() && self.layers[il].engram_gate.is_some() {
                            let te = Instant::now();
                            let n_cols = self.cfg.ple_n_heads;
                            let h_dim = self.cfg.ple_head_dim;
                            engram_hash_sequence(
                                &self.cfg,
                                ei,
                                &history[..sub_pos + sub_m],
                                sub_pos,
                                &mut self.host_engram_ids[..sub_m * n_cols],
                            );
                            {
                                // SAFETY: pin_engram_rows[ei] holds max_chunk * n_cols * h_dim f32 values.
                                let eng_out = unsafe {
                                    pin_mut_slice::<f32>(&mut self.pin_engram_rows[ei], sub_m * n_cols * h_dim)
                                };
                                let eng_ty = self.engram_ty.unwrap_or(GgmlType::IQ4_NL);
                                if let Some(engram_tbl) = self.model.tensor_bytes("per_layer_token_embd.weight") {
                                    gather_engram_rows_f32_typed(
                                        engram_tbl,
                                        eng_ty,
                                        h_dim,
                                        &self.host_engram_ids[..sub_m * n_cols],
                                        eng_out,
                                    )
                                    .map_err(|e| format!("engram gather failed: {e}"))?;
                                } else if let Some((file, base_off, _)) = self.model.tensor_file_loc("per_layer_token_embd.weight") {
                                    gather_engram_rows_pread_typed(
                                        file,
                                        base_off,
                                        eng_ty,
                                        h_dim,
                                        &self.host_engram_ids[..sub_m * n_cols],
                                        eng_out,
                                        if sub_m >= 64 { Some(self.pool) } else { None },
                                    )
                                    .map_err(|e| format!("engram pread failed: {e}"))?;
                                }
                                self.engram_rows_dev[ei].upload_at_async(0, eng_out, &self.stream)?;
                                self.record_engram_dax_bytes(sub_m * n_cols, h_dim);
                                self.phase_telemetry.pcie_bytes_moved = self
                                    .phase_telemetry
                                    .pcie_bytes_moved
                                    .saturating_add((sub_m * n_cols * h_dim * 4) as u64);
                            }
                            self.launch_engram_gpu(il, ei, sub0, sub_m)?;
                            let eng_us = te.elapsed().as_micros() as u64;
                            if self.profile_phases {
                                self.stats.engram_us += eng_us;
                            }
                            self.phase_telemetry.engram_us = self.phase_telemetry.engram_us.saturating_add(eng_us);
                        }
                    }

                    if do_gpu_prof {
                        if let Some(ref gb) = self.gpu_breakdown {
                            gb.ev_layers[il][1].record(&self.stream)?;
                        }
                    }
                    pf_prof.record_sub(sub_idx, 0, &self.stream)?;

                    let t_tr = Instant::now();
                    if dspark_active && sub0 == 0 && (37..=39).contains(&il) {
                        let cap_n = active_nt.min(DSPARK_CAPTURE_MAX_M);
                        let cap_off = active_nt - cap_n;
                        let main_h_ptr = self
                            .dspark_main_hidden
                            .as_ref()
                            .ok_or("dspark_main_hidden buffer missing")?
                            .as_device_ptr();
                        self.launch_pool_mhc_mean(
                            self.inp_buf.as_device_ptr() + (cap_off * hc * d * 4) as u64,
                            main_h_ptr,
                            cap_n,
                            il - 37,
                        )?;
                    }
                    if skip_next_pre_attn {
                        skip_next_pre_attn = false;
                        cap.push_skipped_pre();
                    } else {
                        self.run_or_capture_pre_attn(
                            dg_target,
                            active_nt,
                            il,
                            sub0,
                            sub_m,
                            async_engram,
                            use_dg,
                            &mut cap,
                        )?;
                    }
                    let tr_us = t_tr.elapsed().as_micros() as u64;
                    if self.profile_phases {
                        self.stats.trunk_us += tr_us;
                    }
                    self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(tr_us);
                    if do_gpu_prof {
                        if let Some(ref gb) = self.gpu_breakdown {
                            gb.ev_layers[il][2].record(&self.stream)?;
                        }
                    }
                    pf_prof.record_sub(sub_idx, 1, &self.stream)?;

                    let t_attn = Instant::now();
                    let (active_comp_cache, active_topk, active_n_vis, k_sel_layer) = self
                        .run_layer_comp_and_indexer(
                            il,
                            kv_slot_idx,
                            sub0,
                            0,
                            sub_m,
                            sub_pos,
                            sub_idx,
                            ratio,
                            n_nope,
                            spec_mode,
                            &mut cand_sub_max,
                            self.use_trunk_q8_1 && sub_m <= 8,
                        )?;

                    if do_gpu_prof {
                        if let Some(ref gb) = self.gpu_breakdown {
                            gb.ev_layers[il][3].record(&self.stream)?;
                        }
                    }
                    pf_prof.record_sub(sub_idx, 2, &self.stream)?;

                    if sub_m >= 32 {
                        self.run_layer_attn_prefill_tc(
                            il,
                            kv_slot_idx,
                            sub0,
                            0,
                            sub_m,
                            sub_pos,
                            active_comp_cache,
                            active_topk,
                            active_n_vis,
                            k_sel_layer,
                            kq_scale,
                        )?;
                    } else if self.opt_attn && sub_m <= 8 {
                        self.launch_attn_mqa(
                            il,
                            kv_slot_idx,
                            sub0,
                            0,
                            sub_m,
                            sub_pos,
                            active_comp_cache,
                            active_topk,
                            active_n_vis,
                            k_sel_layer,
                            self.use_trunk_q8_1,
                        )?;
                    } else {
                        self.run_layer_attn_f16_fallback(
                            il,
                            kv_slot_idx,
                            sub0,
                            0,
                            sub_m,
                            sub_pos,
                            active_comp_cache,
                            active_topk,
                            active_n_vis,
                            k_sel_layer,
                            kq_scale,
                        )?;
                    }
                    let raw_kv_rows = (sub_pos + sub_m).min(self.cfg.sliding_window) as u64;
                    let kv_read_bytes = raw_kv_rows
                        .saturating_mul((DSV41_HEAD_DIM * 2) as u64)
                        .saturating_add((k_sel_layer as u64).saturating_mul((DSV41_COMP_STRIDE * 2) as u64));
                    self.phase_telemetry.vram_bytes_moved = self
                        .phase_telemetry
                        .vram_bytes_moved
                        .saturating_add(kv_read_bytes);
                    let attn_us = t_attn.elapsed().as_micros() as u64;
                    if self.profile_phases {
                        self.stats.attn_us += attn_us;
                    }
                    self.phase_telemetry.kv_attn_us = self.phase_telemetry.kv_attn_us.saturating_add(attn_us);
                    if do_gpu_prof {
                        if let Some(ref gb) = self.gpu_breakdown {
                            gb.ev_layers[il][4].record(&self.stream)?;
                        }
                    }
                    pf_prof.record_sub(sub_idx, 3, &self.stream)?;

                    let t_post = Instant::now();
                    let use_ddio_sub = self.can_use_ddio_post_attn(active_nt)
                        && !guard_mixed_bos
                        && sub0 == 0
                        && sub_m == active_nt;
                    self.run_or_capture_post_attn(
                        dg_target,
                        active_nt,
                        il,
                        sub0,
                        sub_m,
                        defer_hc_ffn,
                        use_dg,
                        use_ddio_sub,
                        &mut cap,
                    )?;

                    let ids_off = sub0 * self.cfg.n_expert_used;
                    let ids_n = sub_m * self.cfg.n_expert_used;
                    let cur_off = sub0 * d;
                    let cur_n = sub_m * d;
                    let dl_logits = cp_dec.cache_prior_active && sub0 == 0 && sub_m <= 8;
                    let logits_n = if dl_logits { sub_m * self.cfg.n_expert } else { 0 };
                    if use_ddio_sub {
                        self.mailbox_seq = self.mailbox_seq.saturating_add(1);
                        if dl_logits {
                            self.ev_router_ready.record(&self.stream)?;
                            self.stream_d2h.wait_event(&self.ev_router_ready)?;
                            // SAFETY: pin_moe_logits holds 8 * n_expert f32 elements and sub_m <= 8.
                            unsafe {
                                let lg_sl = core::slice::from_raw_parts_mut(
                                    self.pin_moe_logits.as_mut_ptr() as *mut f32,
                                    logits_n,
                                );
                                self.moe_logits.download_at_async(0, lg_sl, &self.stream_d2h)?;
                            }
                        }
                    } else {
                        self.ev_router_ready.record(&self.stream)?;
                        self.stream_d2h.wait_event(&self.ev_router_ready)?;
                        // SAFETY: pinned D2H buffers are sized for max_chunk tokens (pin_moe_logits for 8 * n_expert f32) and slices are disjoint per subchunk.
                        unsafe {
                            let id_sl = core::slice::from_raw_parts_mut((self.pin_ids.as_mut_ptr() as *mut u32).add(ids_off), ids_n);
                            let w_sl = core::slice::from_raw_parts_mut((self.pin_weights.as_mut_ptr() as *mut f32).add(ids_off), ids_n);
                            let c_sl = core::slice::from_raw_parts_mut((self.pin_cur.as_mut_ptr() as *mut f32).add(cur_off), cur_n);
                            self.dev_topk_ids.download_at_async(ids_off * 4, id_sl, &self.stream_d2h)?;
                            self.dev_topk_weights.download_at_async(ids_off * 4, w_sl, &self.stream_d2h)?;
                            self.cur_f32.download_at_async(cur_off * 4, c_sl, &self.stream_d2h)?;
                            if dl_logits {
                                let lg_sl = core::slice::from_raw_parts_mut(
                                    self.pin_moe_logits.as_mut_ptr() as *mut f32,
                                    logits_n,
                                );
                                self.moe_logits.download_at_async(0, lg_sl, &self.stream_d2h)?;
                            }
                        }
                    }
                    self.phase_telemetry.pcie_bytes_moved = self
                        .phase_telemetry
                        .pcie_bytes_moved
                        .saturating_add((ids_n * 8 + cur_n * 4 + logits_n * 4) as u64);
                    if do_gpu_prof {
                        if let Some(ref gb) = self.gpu_breakdown {
                            gb.ev_layers[il][5].record(&self.stream)?;
                        }
                    }
                    pf_prof.record_sub(sub_idx, 4, &self.stream)?;

                    let hoist_shexp_layer = hoist_shexp && active_nt > ATTN_SUBCHUNK;
                    if !hoist_shexp_layer {
                        self.run_or_capture_shexp(dg_target, active_nt, il, sub0, sub_m, use_dg, &mut cap)?;
                    }
                    let post_us = t_post.elapsed().as_micros() as u64;
                    if self.profile_phases {
                        self.stats.trunk_us += post_us;
                    }
                    self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(post_us);
                    if do_gpu_prof {
                        if let Some(ref gb) = self.gpu_breakdown {
                            gb.ev_layers[il][6].record(&self.stream)?;
                        }
                    }
                    pf_prof.record_sub(sub_idx, 5, &self.stream)?;

                    sub0 += sub_m;
                }

                if hoist_shexp && active_nt > ATTN_SUBCHUNK {
                    let t_sh = Instant::now();
                    self.launch_layer_shexp_batched(il, active_nt)?;
                    let sh_us = t_sh.elapsed().as_micros() as u64;
                    if self.profile_phases {
                        self.stats.trunk_us += sh_us;
                    }
                    self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(sh_us);
                }
            }
            pf_prof.record_tail(0, &self.stream)?;

            let t_moe = Instant::now();
            let use_ddio_layer = self.can_use_ddio_post_attn(active_nt) && !guard_mixed_bos;
            let need_d2h_sync = !use_ddio_layer || cp_dec.cache_prior_active;
            if need_d2h_sync {
                self.ev_d2h_done.record(&self.stream_d2h)?;
            }
            if il == 0 && async_engram {
                let te = Instant::now();
                for ei in 0..self.cfg.ple_layers.len() {
                    if self.cfg.ple_layers[ei] > 0 {
                        self.prefetch_engram_slot(ei, history, start_pos, nt)?;
                    }
                }
                let eng_us = te.elapsed().as_micros() as u64;
                if self.profile_phases {
                    self.stats.engram_us += eng_us;
                }
                self.phase_telemetry.engram_us = self.phase_telemetry.engram_us.saturating_add(eng_us);
            }
            if let Some((prev_il, eids_buf, eids_len)) = pending_promote.take() {
                self.record_and_promote_vcache(
                    prev_il,
                    &eids_buf[..eids_len],
                    true,
                    0.999,
                    self.runtime_cfg.vcache_hysteresis,
                )?;
            }
            let t_sync = Instant::now();
            if use_ddio_layer {
                self.host_mailbox.host_ref().wait_for_seq(
                    self.mailbox_seq,
                    Duration::from_millis(DSV41_MAILBOX_TIMEOUT_MS),
                )?;
                if need_d2h_sync {
                    self.ev_d2h_done.synchronize()?;
                }
                self.phase_telemetry.ddio_mailbox_layers = self
                    .phase_telemetry
                    .ddio_mailbox_layers
                    .saturating_add(1);
                self.ddio_mailbox_layers_total = self.ddio_mailbox_layers_total.saturating_add(1);
            } else {
                self.ev_d2h_done.synchronize()?;
            }
            let sync_us = t_sync.elapsed().as_micros() as u64;
            if self.profile_phases {
                self.stats.router_sync_us += sync_us;
            }
            self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(sync_us);

            let cur_len = active_nt * d;
            self.populate_layer_routing_from_host(il, active_nt, cp_dec, use_ddio_layer)?;

            self.sync_soa_repack_on_main_stream()?;
            let mut n_cpu = 0usize;
            let mut layer_vcache_hits = 0u64;
            let mut layer_vcache_misses = 0u64;
            for eid in 0..self.cfg.n_expert {
                if self.exp_pairs[eid].is_empty() {
                    continue;
                }
                let pair_cnt = self.exp_pairs[eid].len() as u64;
                if let Some(loc) = self.vcache.lookup(il, eid, &self.moe) {
                    self.gpu_hits.push((loc, eid));
                    layer_vcache_hits = layer_vcache_hits.saturating_add(pair_cnt);
                } else {
                    self.pcie_misses.push(eid);
                    layer_vcache_misses = layer_vcache_misses.saturating_add(pair_cnt);
                }
            }
            self.phase_telemetry.vcache_hits = self.phase_telemetry.vcache_hits.saturating_add(layer_vcache_hits);
            self.phase_telemetry.vcache_misses = self.phase_telemetry.vcache_misses.saturating_add(layer_vcache_misses);

            let allow_pcie_split = ((active_nt >= 16 && self.prefill_pcie_frac > 0.0)
                || allow_decode_mt_pcie_split(
                    active_nt,
                    self.deterministic,
                    self.opt_mt,
                    self.decode_mt_pcie_frac,
                    self.pcie_misses.len(),
                ))
                && !self.pcie_misses.is_empty();
            if allow_pcie_split {
                if active_nt >= 16 && self.opt_gpu_soa && self.d_pcie_r4_stage.is_some() {
                    let exp_pairs = &self.exp_pairs;
                    let moe = &self.moe;
                    self.pcie_misses.sort_by(|&a, &b| {
                        let ha = exp_pairs[a].len() >= 4;
                        let hb = exp_pairs[b].len() >= 4;
                        let ra = moe.lookup_r4_ready(il, a).is_some();
                        let rb = moe.lookup_r4_ready(il, b).is_some();
                        hb.cmp(&ha)
                            .then_with(|| rb.cmp(&ra))
                            .then_with(|| exp_pairs[b].len().cmp(&exp_pairs[a].len()))
                    });
                } else if self.opt_gpu_soa && self.d_pcie_r4_stage.is_some() {
                    let exp_pairs = &self.exp_pairs;
                    let moe = &self.moe;
                    self.pcie_misses.sort_by(|&a, &b| {
                        let ra = moe.lookup_r4_ready(il, a).is_some();
                        let rb = moe.lookup_r4_ready(il, b).is_some();
                        rb.cmp(&ra)
                            .then_with(|| exp_pairs[b].len().cmp(&exp_pairs[a].len()))
                    });
                } else {
                    let exp_pairs = &self.exp_pairs;
                    self.pcie_misses.sort_by(|&a, &b| exp_pairs[b].len().cmp(&exp_pairs[a].len()));
                }
                let take_pcie = if active_nt >= 16 {
                    self.choose_prefill_pcie_take(4)
                } else {
                    let want_pcie =
                        (((self.pcie_misses.len() as f32) * self.decode_mt_pcie_frac).round()
                            as usize)
                            .min(8);
                    let require_r4 = self.moe.backing_is_dax()
                        && self.opt_gpu_soa
                        && self.d_pcie_r4_stage.is_some();
                    self.pcie_misses
                        .iter()
                        .take(want_pcie)
                        .take_while(|&&eid| {
                            self.exp_pairs[eid].len() >= self.decode_mt_pcie_min_mult
                                && (!require_r4 || self.moe.lookup_r4_ready(il, eid).is_some())
                        })
                        .count()
                };
                for &eid in &self.pcie_misses[take_pcie..] {
                    self.cpu_misses[n_cpu].0 = eid;
                    core::mem::swap(&mut self.cpu_misses[n_cpu].1, &mut self.exp_pairs[eid]);
                    n_cpu += 1;
                }
                self.pcie_misses.truncate(take_pcie);
            } else {
                for eid in self.pcie_misses.drain(..) {
                    self.cpu_misses[n_cpu].0 = eid;
                    core::mem::swap(&mut self.cpu_misses[n_cpu].1, &mut self.exp_pairs[eid]);
                    n_cpu += 1;
                }
            }

            if active_nt == 1 {
                self.run_moe_decode_m1(
                    dg_target,
                    il,
                    n_cpu,
                    cur_len,
                    defer_hc_ffn,
                    use_dg,
                    use_ddio_layer,
                    do_gpu_prof,
                    &mut cap,
                )?;
            } else if self.opt_mt
                && !self.deterministic
                && active_nt <= 8
                && self.moe.layers[il].gate_ty == self.moe.layers[il].up_ty
                && matches!(
                    self.moe.layers[il].gate_ty,
                    GgmlType::IQ1_M
                        | GgmlType::IQ2_XXS
                        | GgmlType::IQ2_XS
                        | GgmlType::IQ2_S
                        | GgmlType::IQ3_XXS
                        | GgmlType::IQ3_S
                        | GgmlType::Q3_K
                        | GgmlType::MXFP4
                )
                && matches!(
                    self.moe.layers[il].down_ty,
                    GgmlType::IQ1_M
                        | GgmlType::IQ2_XXS
                        | GgmlType::IQ2_XS
                        | GgmlType::IQ2_S
                        | GgmlType::IQ3_XXS
                        | GgmlType::IQ3_S
                        | GgmlType::Q3_K
                        | GgmlType::MXFP4
                )
            {
                self.run_moe_decode_mt_grouped(
                    dg_target,
                    il,
                    active_nt,
                    n_cpu,
                    cur_len,
                    defer_hc_ffn,
                    use_dg,
                    use_ddio_layer,
                    &mut cap,
                )?;
            } else {
                self.run_moe_batched_general(
                    dg_target,
                    il,
                    active_nt,
                    n_cpu,
                    cur_len,
                    defer_hc_ffn,
                    use_dg,
                    use_ddio_layer,
                    &mut cap,
                    &pf_prof,
                )?;
            }

            if do_gpu_prof {
                if let Some(ref gb) = self.gpu_breakdown {
                    gb.ev_layers[il][9].record(&self.stream)?;
                }
            }
            pf_prof.record_tail(2, &self.stream)?;
            let can_merge_next = allow_merge_graphs
                && il + 1 < self.cfg.block_count
                && self.cfg.engram_index(il + 1).is_none()
                && !(dspark_active && (37..=39).contains(&(il + 1)));
            let t_ffn = Instant::now();
            skip_next_pre_attn = self.run_or_capture_ffn_post(
                dg_target,
                active_nt,
                il,
                can_merge_next,
                async_engram,
                use_dg,
                &mut cap,
            )?;
            self.phase_telemetry.gpu_trunk_us = self
                .phase_telemetry
                .gpu_trunk_us
                .saturating_add(t_ffn.elapsed().as_micros() as u64);
            if do_gpu_prof {
                if let Some(ref gb) = self.gpu_breakdown {
                    gb.ev_layers[il][10].record(&self.stream)?;
                }
            }
            pf_prof.finish_layer(n_subchunks, hoist_shexp, &self.stream)?;

            if let Some(ref mut counts) = self.profile_counts {
                let base = il * self.cfg.n_expert;
                for &eid in &self.access_eids {
                    if eid < self.cfg.n_expert {
                        counts[base + eid] = counts[base + eid].saturating_add(1);
                    }
                }
            }
            if do_prefill_hot_promote {
                let base = il * self.cfg.n_expert;
                for &eid in &self.access_eids {
                    if eid < self.cfg.n_expert {
                        self.prefill_prompt_counts[base + eid] =
                            self.prefill_prompt_counts[base + eid].saturating_add(1);
                    }
                }
            }
            let protect_prefill = !spec_mode
                && nt > 1
                && should_protect_warm_decode_from_prefill_scan(
                    self.vcache.decode_steps(),
                    self.runtime_cfg.vcache_warmup_steps,
                );
            if !protect_prefill && nt <= 8 && self.access_eids.len() <= 48 {
                let mut ebuf = [0usize; 48];
                let elen = self.access_eids.len();
                ebuf[..elen].copy_from_slice(&self.access_eids);
                pending_promote = Some((il, ebuf, elen));
            } else {
                self.vcache.touch_scan(il, &self.access_eids);
            }
            if self.profile_phases {
                self.stats.moe_us += t_moe.elapsed().as_micros() as u64;
            }

            if self.extract_last_tok_residuals.is_some() {
                let mut last_hc = vec![0.0f32; hc * d];
                self.inp_buf.download_at_async(
                    ((nt - 1) * hc * d) * 4,
                    &mut last_hc,
                    &self.stream,
                )?;
                self.stream.synchronize()?;
                let inv_hc = 1.0f32 / (hc as f32);
                let mut mean = vec![0.0f32; d];
                for s in 0..hc {
                    let src = &last_hc[s * d..(s + 1) * d];
                    for c in 0..d {
                        mean[c] += src[c];
                    }
                }
                for v in &mut mean {
                    *v *= inv_hc;
                }
                if let Some(ref mut out_res) = self.extract_last_tok_residuals {
                    out_res.push(mean);
                }
            }

            if debug_stats && (il == 0 || il == 1 || il == 2 || il == 14 || il == 20 || il == 39) {
                self.stream.synchronize()?;
                let mut dbg = vec![0.0f32; hc * d];
                self.inp_buf.download_at_async(((nt - 1) * hc * d) * 4, &mut dbg, &self.stream)?;
                self.stream.synchronize()?;
                let l2: f64 = dbg.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
                let ids_sl: &[u32] = if use_ddio_layer {
                    &self.host_mailbox.host_ref().topk_ids[..nt * self.cfg.n_expert_used]
                } else {
                    // SAFETY: ev_d2h_done.synchronize() completed DMA into pin_ids for this layer.
                    unsafe { pin_slice::<u32>(&self.pin_ids, nt * self.cfg.n_expert_used) }
                };
                eprintln!("[debug il={il:2}] top_ids={:?} inpL_l2={l2:.4} head={:?}", &ids_sl[(nt - 1) * 6..nt * 6], &dbg[..4]);
            }
        }
        Ok(())
        })();
        self.active_prefill_raw_valid_start = 0;
        self.active_prefill_skip_l20_comp = false;
        loop_res?;
        self.dspark_captured_tokens = if dspark_active {
            active_nt.min(DSPARK_CAPTURE_MAX_M)
        } else {
            0
        };
        self.decode_scratch.cand_sub_max = cand_sub_max;

        if do_prefill_hot_promote
            && !should_protect_warm_decode_from_prefill_scan(
                self.vcache.decode_steps(),
                self.runtime_cfg.vcache_warmup_steps,
            )
        {
            self.run_prefill_hot_promote(nt)?;
        }

        pf_prof.report(nt, start_pos);

        self.kv_slot_mut(kv_slot_idx).seq_len += nt;
        self.stats.tokens += nt;
        self.stats.steps += 1;
        if self.profile_counts.is_some() && (self.stats.steps % 256 == 0) {
            let _ = self.flush_expert_profile();
        }
        self.phase_telemetry.steps = self.phase_telemetry.steps.saturating_add(1);
        if spec_mode || nt == 1 {
            self.phase_telemetry.decode_tokens = self.phase_telemetry.decode_tokens.saturating_add(nt as u64);
            self.vcache.advance_decode_step();
        } else {
            self.phase_telemetry.prefill_tokens = self.phase_telemetry.prefill_tokens.saturating_add(nt as u64);
        }

        self.commit_captured_graphs(dg_target, nt, cap);

        if !return_logits {
            self.last_logits_rows = 0;
            if let Some((prev_il, eids_buf, eids_len)) = pending_promote.take() {
                self.record_and_promote_vcache(
                    prev_il,
                    &eids_buf[..eids_len],
                    true,
                    0.999,
                    self.runtime_cfg.vcache_hysteresis,
                )?;
            }
            let t_tail = Instant::now();
            self.stream.synchronize()?;
            self.phase_telemetry.gpu_trunk_us = self
                .phase_telemetry
                .gpu_trunk_us
                .saturating_add(t_tail.elapsed().as_micros() as u64);
            if do_gpu_prof {
                if let Some(ref mut gb) = self.gpu_breakdown {
                    gb.accumulate(self.cfg.block_count, false)?;
                }
            }
            self.record_step_other_us(&prev_telem, t_step.elapsed().as_micros() as u64);
            self.pace_dax_thermal_after_step();
            return Ok(None);
        }

        let t_head = Instant::now();
        let is_head_capture = self.is_head_graph_capture(dg_target, nt, use_dg, all_logits);
        let do_head_prof = do_gpu_prof && !is_head_capture;
        if do_head_prof {
            if let Some(ref gb) = self.gpu_breakdown {
                gb.ev_head_start.record(&self.stream)?;
            }
        }
        let head_nt = if active_nt > 0 { active_nt } else { nt };
        self.run_or_capture_head(dg_target, head_nt, all_logits, use_dg)?;

        let n_logit_rows = if all_logits { nt } else { 1 };
        let (out_val, pcie_bytes) =
            self.finish_head_readout(n_logit_rows, readout, &mut pending_promote, do_head_prof)?;
        if do_head_prof {
            if let Some(ref mut gb) = self.gpu_breakdown {
                gb.accumulate(self.cfg.block_count, true)?;
            }
        }
        let head_us = t_head.elapsed().as_micros() as u64;
        if self.profile_phases {
            self.stats.trunk_us += head_us;
        }
        self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(head_us);
        self.phase_telemetry.vram_bytes_moved = self
            .phase_telemetry
            .vram_bytes_moved
            .saturating_add(self.output_head_vram_bytes);
        self.phase_telemetry.pcie_bytes_moved = self
            .phase_telemetry
            .pcie_bytes_moved
            .saturating_add(pcie_bytes as u64);
        self.record_step_other_us(&prev_telem, t_step.elapsed().as_micros() as u64);
        self.pace_dax_thermal_after_step();
        Ok(Some(out_val))
    }

    fn prefetch_engram_histories_slot(
        &mut self,
        ei: usize,
        tok_histories: &[&[i32]],
    ) -> Result<(), String> {
        let nt = tok_histories.len();
        let n_cols = self.cfg.ple_n_heads;
        let h_dim = self.cfg.ple_head_dim;
        self.ev_engram_ready[ei].synchronize()?;
        engram_hash_histories(
            &self.cfg,
            ei,
            tok_histories,
            &mut self.host_engram_ids[..nt * n_cols],
        );
        // SAFETY: pin_engram_rows[ei] holds ATTN_SUBCHUNK * n_cols * h_dim f32 values and nt <= ATTN_SUBCHUNK.
        let eng_out = unsafe { pin_mut_slice::<f32>(&mut self.pin_engram_rows[ei], nt * n_cols * h_dim) };
        let eng_ty = self.engram_ty.unwrap_or(GgmlType::IQ4_NL);
        if let Some(engram_tbl) = self.model.tensor_bytes("per_layer_token_embd.weight") {
            gather_engram_rows_f32_typed(
                engram_tbl,
                eng_ty,
                h_dim,
                &self.host_engram_ids[..nt * n_cols],
                eng_out,
            )
            .map_err(|e| format!("engram gather failed: {e}"))?;
        } else if let Some((file, base_off, _)) = self.model.tensor_file_loc("per_layer_token_embd.weight") {
            gather_engram_rows_pread_typed(
                file,
                base_off,
                eng_ty,
                h_dim,
                &self.host_engram_ids[..nt * n_cols],
                eng_out,
                if nt >= 64 { Some(self.pool) } else { None },
            )
            .map_err(|e| format!("engram pread failed: {e}"))?;
        }
        self.engram_rows_dev[ei].upload_at_async(0, eng_out, &self.stream_pcie)?;
        self.record_engram_dax_bytes(nt * n_cols, h_dim);
        self.phase_telemetry.pcie_bytes_moved = self
            .phase_telemetry
            .pcie_bytes_moved
            .saturating_add((nt * n_cols * h_dim * 4) as u64);
        self.ev_engram_ready[ei].record(&self.stream_pcie)?;
        Ok(())
    }

    pub fn forward_batch_slots(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        slot_ids: &[usize],
        tok_histories: &[&[i32]],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        match self.forward_batch_slots_readout(
            tokens,
            positions,
            slot_ids,
            tok_histories,
            logit_rows,
            Dsv41HeadReadout::Full,
        )? {
            Dsv41HeadOutput::Full(v) => Ok(v),
            Dsv41HeadOutput::Compact(_) => Err("unexpected compact head output".to_string()),
        }
    }

    pub fn forward_batch_slots_compact(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        slot_ids: &[usize],
        tok_histories: &[&[i32]],
        logit_rows: &[usize],
        readout: Dsv41HeadReadout<'_>,
    ) -> Result<Vec<Dsv41CompactRow>, String> {
        match self.forward_batch_slots_readout(
            tokens,
            positions,
            slot_ids,
            tok_histories,
            logit_rows,
            readout,
        )? {
            Dsv41HeadOutput::Compact(rows) => Ok(rows),
            Dsv41HeadOutput::Full(_) => Err(
                "forward_batch_slots_compact requires a compact Dsv41HeadReadout variant"
                    .to_string(),
            ),
        }
    }

    fn forward_batch_slots_readout(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        slot_ids: &[usize],
        tok_histories: &[&[i32]],
        logit_rows: &[usize],
        readout: Dsv41HeadReadout<'_>,
    ) -> Result<Dsv41HeadOutput, String> {
        let nt = tokens.len();
        if nt == 0 {
            return Ok(match readout {
                Dsv41HeadReadout::Full => Dsv41HeadOutput::Full(Vec::new()),
                Dsv41HeadReadout::GreedyArgmax4B
                | Dsv41HeadReadout::CompactGreedy { .. }
                | Dsv41HeadReadout::CompactTopK64 { .. }
                | Dsv41HeadReadout::CompactHist1024 { .. } => {
                    Dsv41HeadOutput::Compact(Vec::new())
                }
            });
        }
        if nt > self.max_chunk {
            return Err(format!(
                "forward_batch_slots: nt ({nt}) exceeds max_chunk ({})",
                self.max_chunk
            ));
        }
        if positions.len() != nt || slot_ids.len() != nt || tok_histories.len() != nt {
            return Err("forward_batch_slots: mismatched input slice lengths".to_string());
        }
        if logit_rows.len() > DSV41_MAX_SPEC_M {
            return Err(format!(
                "forward_batch_slots: logit_rows ({}) exceeds max ({DSV41_MAX_SPEC_M})",
                logit_rows.len()
            ));
        }
        for &r in logit_rows {
            if r >= nt {
                return Err(format!("forward_batch_slots: logit_row {r} >= nt {nt}"));
            }
        }
        for &tid in tokens {
            if tid < 0 || (tid as usize) >= self.vocab_size {
                return Err(format!(
                    "forward_batch_slots: token_id {tid} out of range 0..{}",
                    self.vocab_size
                ));
            }
        }

        let n_slots = self.max_slots();
        let mut expected_pos = [0usize; DSV41_MAX_SPEC_M];
        for s in 0..n_slots {
            expected_pos[s] = self.kv_slot(s).seq_len;
        }

        let n_subchunks = (nt + ATTN_SUBCHUNK - 1) / ATTN_SUBCHUNK;
        self.decode_scratch.slot_sub_runs.clear();
        self.decode_scratch.slot_sub_run_ranges.clear();
        let mut total_runs = 0usize;
        let mut slot_added = [0usize; DSV41_MAX_SPEC_M];
        let mut decode_tok_cnt = 0u64;
        let mut prefill_tok_cnt = 0u64;

        let mut sub0 = 0usize;
        while sub0 < nt {
            let sub_m = (nt - sub0).min(ATTN_SUBCHUNK);
            let run_start = self.decode_scratch.slot_sub_runs.len();
            let mut k = 0usize;
            while k < sub_m {
                let g0 = sub0 + k;
                let s = slot_ids[g0];
                if s >= n_slots {
                    return Err(format!("forward_batch_slots: slot {s} out of range 0..{n_slots}"));
                }
                let p0 = positions[g0];
                if p0 < 0 {
                    return Err(format!("forward_batch_slots: negative position {p0}"));
                }
                let p0u = p0 as usize;
                if p0u != expected_pos[s] {
                    return Err(format!(
                        "forward_batch_slots: slot {s} position mismatch: expected {}, got {p0u}",
                        expected_pos[s]
                    ));
                }
                let mut len = 1usize;
                while k + len < sub_m
                    && slot_ids[g0 + len] == s
                    && positions[g0 + len] == p0 + len as i32
                {
                    len += 1;
                }
                if p0u + len > self.max_ctx {
                    return Err(format!(
                        "forward_batch_slots: slot {s} ctx overflow {} + {} > {}",
                        p0u, len, self.max_ctx
                    ));
                }
                expected_pos[s] += len;
                slot_added[s] += len;
                if len == 1 {
                    decode_tok_cnt += 1;
                } else {
                    prefill_tok_cnt += len as u64;
                }
                self.decode_scratch.slot_sub_runs.push(SlotSubRun {
                    tok_off: g0,
                    local_off: k,
                    len,
                    slot: s,
                    pos0: p0u,
                });
                total_runs += 1;
                k += len;
            }
            let run_end = self.decode_scratch.slot_sub_runs.len();
            self.decode_scratch
                .slot_sub_run_ranges
                .push((run_start, run_end));
            sub0 += sub_m;
        }

        self.sync_dax_thermal_before_step();
        let t_step = Instant::now();
        let prev_telem = self.phase_telemetry;
        self.poll_vcache_and_repack()?;
        if nt >= 16
            && self.runtime_cfg.vcache_r4_dma
            && self.runtime_cfg.vcache_r4_pin_mib > 0
            && self.vcache.enabled
        {
            let _ = self.vcache.try_register_r4_slabs_capped(
                &self.ctx,
                &self.moe,
                self.runtime_cfg.vcache_r4_pin_mib.saturating_mul(1024 * 1024),
            );
        }

        let _ = self.prepare_lora_scales_for_batch(nt)?;
        let _ = self.prepare_proj_scales_for_batch(nt)?;
        let _ = self.prepare_steer_scales_for_batch(nt)?;
        let _ = self.prepare_cassette_betas_for_batch(nt)?;
        let _ = self
            .compact_shortlist_ptx
            .ensure_ptxgen(&self.ctx, self.runtime_cfg.enable_ptxgen)?;
        let (guard_has_bos, guard_mixed_bos) =
            self.prepare_non_bos_guard_positions(positions)?;
        let dg_target = DecodeGraphTarget::BatchSlots;
        let use_dg = self.can_use_decode_graphs(nt) && !guard_has_bos;
        let is_graph_capture = use_dg && self.get_decode_graphs(dg_target, nt).is_none();
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let ff_exp = self.cfg.n_ff_exp;
        let defer_hc_ffn = self.opt_r2_hc && nt <= 8 && hc == 4 && d == 5120;
        let allow_merge_graphs = use_dg && self.opt_r2_hc;
        let mut cap = GraphCaptureState::new(is_graph_capture, self.cfg.block_count, defer_hc_ffn);

        {
            // SAFETY: pin_emb holds max_chunk * d f32 elements and nt <= max_chunk.
            let emb_sl = unsafe { pin_mut_slice::<f32>(&mut self.pin_emb, nt * d) };
            Self::dequant_token_embd_rows(&self.model, self.token_embd_ty, d, tokens, emb_sl)?;
            let t_emb_h2d = Instant::now();
            self.cur_f32.upload_at_async(0, emb_sl, &self.stream)?;
            self.phase_telemetry.pcie_dma_us = self
                .phase_telemetry
                .pcie_dma_us
                .saturating_add(t_emb_h2d.elapsed().as_micros() as u64);
            self.phase_telemetry.pcie_bytes_moved = self
                .phase_telemetry
                .pcie_bytes_moved
                .saturating_add((nt * d * 4) as u64);
        }

        {
            // SAFETY: pin_pos holds max_chunk i32 elements and nt <= max_chunk.
            let pos_sl = unsafe { pin_mut_slice::<i32>(&mut self.pin_pos, nt) };
            // SAFETY: pin_n_vis_r2 holds max_chunk i32 elements and nt <= max_chunk.
            let r2_sl = unsafe { pin_mut_slice::<i32>(&mut self.pin_n_vis_r2, nt) };
            // SAFETY: pin_n_vis_r1 holds max_chunk i32 elements and nt <= max_chunk.
            let r1_sl = unsafe { pin_mut_slice::<i32>(&mut self.pin_n_vis_r1, nt) };
            for i in 0..nt {
                let p = positions[i];
                pos_sl[i] = p;
                r2_sl[i] = (p + 1) / 2;
                r1_sl[i] = p + 1;
            }
            self.dev_pos.upload_at_async(0, pos_sl, &self.stream)?;
            self.dev_n_vis_r2.upload_at_async(0, r2_sl, &self.stream)?;
            self.dev_n_vis_r1.upload_at_async(0, r1_sl, &self.stream)?;
        }

        {
            let mut x = self.cur_f32.as_device_ptr();
            let mut out = self.inp_buf.as_device_ptr();
            let mut nt_i = nt as i32;
            let mut hc_i = hc as i32;
            let mut d_i = d as i32;
            // SAFETY: cur_f32 and inp_buf device buffers cover nt tokens of hc * d floats.
            unsafe {
                self.kernels.hc_init.launch(
                    (div_ceil(nt * hc * d, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut x as *mut _ as *mut c_void,
                        &mut out as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut hc_i as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }

        let async_engram = self.opt_engram && nt <= ATTN_SUBCHUNK && !self.cfg.ple_layers.is_empty();
        if async_engram {
            let te = Instant::now();
            for ei in 0..self.cfg.ple_layers.len() {
                if self.cfg.ple_layers[ei] == 0 {
                    self.prefetch_engram_histories_slot(ei, tok_histories)?;
                }
            }
            let eng_us = te.elapsed().as_micros() as u64;
            if self.profile_phases {
                self.stats.engram_us += eng_us;
            }
            self.phase_telemetry.engram_us = self.phase_telemetry.engram_us.saturating_add(eng_us);
        }

        let n_nope = DSV41_HEAD_DIM - self.cfg.n_rot;
        let kq_scale = 1.0f32 / (DSV41_HEAD_DIM as f32).sqrt();
        let mut cand_run_max = core::mem::take(&mut self.decode_scratch.cand_run_max);
        cand_run_max.clear();
        cand_run_max.resize(total_runs, 0);
        let pf_prof = PrefillProfileState::new(&self.ctx, false, n_subchunks)?;
        let hoist_shexp = nt > ATTN_SUBCHUNK && align256(ff_exp * d * 2) * 3 <= FP16_STAGE_BYTES;

        let trunk_step_bytes = self
            .trunk_non_shexp_vram_bytes
            .saturating_mul(n_subchunks as u64)
            .saturating_add(if hoist_shexp {
                self.trunk_shexp_vram_bytes
            } else {
                self.trunk_shexp_vram_bytes.saturating_mul(n_subchunks as u64)
            });
        self.phase_telemetry.vram_bytes_moved = self
            .phase_telemetry
            .vram_bytes_moved
            .saturating_add(trunk_step_bytes);

        let mut pending_promote: Option<(usize, [usize; 48], usize)> = None;
        let mut skip_next_pre_attn = false;
        let do_prefill_hot_promote = nt >= 64
            && self.runtime_cfg.prefill_hot_promote
            && !self.deterministic
            && self.vcache.enabled;
        if do_prefill_hot_promote {
            self.prefill_prompt_counts.fill(0);
        }

        let n_sub_ranges = self.decode_scratch.slot_sub_run_ranges.len();
        for il in 0..self.cfg.block_count {
            let ratio = self.cfg.compress_ratios[il] as usize;
            let cp_dec = self.cache_prior_decision_for_layer(il, nt);
            let mut global_run_idx = 0usize;
            let mut sub0 = 0usize;
            for sub_range_idx in 0..n_sub_ranges {
                let (run_start, run_end) = self.decode_scratch.slot_sub_run_ranges[sub_range_idx];
                let sub_m = (nt - sub0).min(ATTN_SUBCHUNK);

                if async_engram {
                    if let Some(ei) = self.cfg.engram_index(il) {
                        self.stream.wait_event(&self.ev_engram_ready[ei])?;
                    }
                } else if let Some(ei) = self.cfg.engram_index(il) {
                    if self.layers[il].engram_kv.is_some() && self.layers[il].engram_gate.is_some() {
                        let te = Instant::now();
                        let n_cols = self.cfg.ple_n_heads;
                        let h_dim = self.cfg.ple_head_dim;
                        engram_hash_histories(
                            &self.cfg,
                            ei,
                            &tok_histories[sub0..sub0 + sub_m],
                            &mut self.host_engram_ids[..sub_m * n_cols],
                        );
                        {
                            // SAFETY: sub_m <= ATTN_SUBCHUNK fits in pin_engram_rows[ei].
                            let eng_out = unsafe {
                                pin_mut_slice::<f32>(&mut self.pin_engram_rows[ei], sub_m * n_cols * h_dim)
                            };
                            let eng_ty = self.engram_ty.unwrap_or(GgmlType::IQ4_NL);
                            if let Some(engram_tbl) = self.model.tensor_bytes("per_layer_token_embd.weight") {
                                gather_engram_rows_f32_typed(
                                    engram_tbl,
                                    eng_ty,
                                    h_dim,
                                    &self.host_engram_ids[..sub_m * n_cols],
                                    eng_out,
                                )
                                .map_err(|e| format!("engram gather failed: {e}"))?;
                            } else if let Some((file, base_off, _)) = self.model.tensor_file_loc("per_layer_token_embd.weight") {
                                gather_engram_rows_pread_typed(
                                    file,
                                    base_off,
                                    eng_ty,
                                    h_dim,
                                    &self.host_engram_ids[..sub_m * n_cols],
                                    eng_out,
                                    if sub_m >= 64 { Some(self.pool) } else { None },
                                )
                                .map_err(|e| format!("engram pread failed: {e}"))?;
                            }
                            self.engram_rows_dev[ei].upload_at_async(0, eng_out, &self.stream)?;
                            self.record_engram_dax_bytes(sub_m * n_cols, h_dim);
                            self.phase_telemetry.pcie_bytes_moved = self
                                .phase_telemetry
                                .pcie_bytes_moved
                                .saturating_add((sub_m * n_cols * h_dim * 4) as u64);
                        }
                        self.launch_engram_gpu(il, ei, sub0, sub_m)?;
                        let eng_us = te.elapsed().as_micros() as u64;
                        if self.profile_phases {
                            self.stats.engram_us += eng_us;
                        }
                        self.phase_telemetry.engram_us = self.phase_telemetry.engram_us.saturating_add(eng_us);
                    }
                }

                let t_tr = Instant::now();
                if skip_next_pre_attn {
                    skip_next_pre_attn = false;
                    cap.push_skipped_pre();
                } else {
                    self.run_or_capture_pre_attn(
                        dg_target,
                        nt,
                        il,
                        sub0,
                        sub_m,
                        async_engram,
                        use_dg,
                        &mut cap,
                    )?;
                }
                let tr_us = t_tr.elapsed().as_micros() as u64;
                if self.profile_phases {
                    self.stats.trunk_us += tr_us;
                }
                self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(tr_us);

                let t_attn = Instant::now();
                let cur_q8_ready = self.use_trunk_q8_1 && sub_m <= 8;
                let fused_rope_q8 = self.opt_attn && self.use_trunk_q8_1 && sub_m <= 8;
                let n_runs = run_end.saturating_sub(run_start);
                let mut stack_ctx_lens = [0u64; 8];
                let mut heap_ctx_lens = Vec::new();
                let mut batch_max_ctx = 0u64;
                let ctx_lens_slice: &[u64] = if n_runs <= stack_ctx_lens.len() {
                    for (ri, run_idx) in (run_start..run_end).enumerate() {
                        let run = self.decode_scratch.slot_sub_runs[run_idx];
                        let cl = (run.pos0 + run.len) as u64;
                        stack_ctx_lens[ri] = cl;
                        if cl > batch_max_ctx {
                            batch_max_ctx = cl;
                        }
                    }
                    &stack_ctx_lens[..n_runs]
                } else {
                    heap_ctx_lens.reserve(n_runs);
                    for run_idx in run_start..run_end {
                        let run = self.decode_scratch.slot_sub_runs[run_idx];
                        let cl = (run.pos0 + run.len) as u64;
                        heap_ctx_lens.push(cl);
                        if cl > batch_max_ctx {
                            batch_max_ctx = cl;
                        }
                    }
                    &heap_ctx_lens
                };
                let use_r2_attn = self.opt_r2_attn > 0 && DSV41_HEAD_DIM == 512;
                let q_tiles = if use_r2_attn {
                    div_ceil(self.cfg.n_head, 16) as usize
                } else {
                    div_ceil(self.cfg.n_head, 8) as usize
                };
                let split_plan = plan_dsv41_split_k(
                    ctx_lens_slice,
                    q_tiles,
                    use_r2_attn,
                    FP16_STAGE_BYTES,
                    self.cfg.n_head,
                    DSV41_HEAD_DIM,
                );
                for (local_run_i, run_idx) in (run_start..run_end).enumerate() {
                    let run = self.decode_scratch.slot_sub_runs[run_idx];
                    self.launch_layer_rope_kv_write_slot(il, run.slot, run.tok_off, run.local_off, run.len)?;
                    let (active_comp_cache, active_topk, active_n_vis, k_sel_layer) = self
                        .run_layer_comp_and_indexer(
                            il,
                            run.slot,
                            run.tok_off,
                            run.local_off,
                            run.len,
                            run.pos0,
                            global_run_idx,
                            ratio,
                            n_nope,
                            false,
                            &mut cand_run_max,
                            cur_q8_ready,
                        )?;
                    if run.len >= 32 {
                        self.run_layer_attn_prefill_tc(
                            il,
                            run.slot,
                            run.tok_off,
                            run.local_off,
                            run.len,
                            run.pos0,
                            active_comp_cache,
                            active_topk,
                            active_n_vis,
                            k_sel_layer,
                            kq_scale,
                        )?;
                    } else if self.opt_attn && run.len <= 8 {
                        let run_k_est = (run.pos0 + run.len).min(self.cfg.sliding_window) + k_sel_layer;
                        let run_split_kv = dsv41_run_split_k(
                            split_plan,
                            local_run_i,
                            (run.pos0 + run.len) as u64,
                            batch_max_ctx,
                            run.len,
                            run_k_est,
                            q_tiles,
                            use_r2_attn,
                            FP16_STAGE_BYTES,
                            self.cfg.n_head,
                            DSV41_HEAD_DIM,
                        );
                        self.launch_attn_mqa_with_split(
                            il,
                            run.slot,
                            run.tok_off,
                            run.local_off,
                            run.len,
                            run.pos0,
                            active_comp_cache,
                            active_topk,
                            active_n_vis,
                            k_sel_layer,
                            fused_rope_q8,
                            Some(run_split_kv),
                        )?;
                    } else {
                        self.run_layer_attn_f16_fallback(
                            il,
                            run.slot,
                            run.tok_off,
                            run.local_off,
                            run.len,
                            run.pos0,
                            active_comp_cache,
                            active_topk,
                            active_n_vis,
                            k_sel_layer,
                            kq_scale,
                        )?;
                    }
                    let raw_kv_rows = (run.pos0 + run.len).min(self.cfg.sliding_window) as u64;
                    let kv_read_bytes = raw_kv_rows
                        .saturating_mul((DSV41_HEAD_DIM * 2) as u64)
                        .saturating_add((k_sel_layer as u64).saturating_mul((DSV41_COMP_STRIDE * 2) as u64));
                    self.phase_telemetry.vram_bytes_moved = self
                        .phase_telemetry
                        .vram_bytes_moved
                        .saturating_add(kv_read_bytes);
                    global_run_idx += 1;
                }
                let attn_us = t_attn.elapsed().as_micros() as u64;
                if self.profile_phases {
                    self.stats.attn_us += attn_us;
                }
                self.phase_telemetry.kv_attn_us = self.phase_telemetry.kv_attn_us.saturating_add(attn_us);

                let t_post = Instant::now();
                let use_ddio_sub = self.can_use_ddio_post_attn(nt)
                    && !guard_mixed_bos
                    && sub0 == 0
                    && sub_m == nt;
                self.run_or_capture_post_attn(
                    dg_target,
                    nt,
                    il,
                    sub0,
                    sub_m,
                    defer_hc_ffn,
                    use_dg,
                    use_ddio_sub,
                    &mut cap,
                )?;
                let ids_off = sub0 * self.cfg.n_expert_used;
                let ids_n = sub_m * self.cfg.n_expert_used;
                let cur_off = sub0 * d;
                let cur_n = sub_m * d;
                let dl_logits = cp_dec.cache_prior_active && sub0 == 0 && sub_m <= 8;
                let logits_n = if dl_logits { sub_m * self.cfg.n_expert } else { 0 };
                if use_ddio_sub {
                    self.mailbox_seq = self.mailbox_seq.saturating_add(1);
                    if dl_logits {
                        self.ev_router_ready.record(&self.stream)?;
                        self.stream_d2h.wait_event(&self.ev_router_ready)?;
                        // SAFETY: pin_moe_logits holds 8 * n_expert f32 elements and sub_m <= 8.
                        unsafe {
                            let lg_sl = core::slice::from_raw_parts_mut(
                                self.pin_moe_logits.as_mut_ptr() as *mut f32,
                                logits_n,
                            );
                            self.moe_logits.download_at_async(0, lg_sl, &self.stream_d2h)?;
                        }
                    }
                } else {
                    self.ev_router_ready.record(&self.stream)?;
                    self.stream_d2h.wait_event(&self.ev_router_ready)?;
                    // SAFETY: pinned D2H buffers are sized for max_chunk tokens (pin_moe_logits for 8 * n_expert f32) and slices are disjoint per subchunk.
                    unsafe {
                        let id_sl = core::slice::from_raw_parts_mut((self.pin_ids.as_mut_ptr() as *mut u32).add(ids_off), ids_n);
                        let w_sl = core::slice::from_raw_parts_mut((self.pin_weights.as_mut_ptr() as *mut f32).add(ids_off), ids_n);
                        let c_sl = core::slice::from_raw_parts_mut((self.pin_cur.as_mut_ptr() as *mut f32).add(cur_off), cur_n);
                        self.dev_topk_ids.download_at_async(ids_off * 4, id_sl, &self.stream_d2h)?;
                        self.dev_topk_weights.download_at_async(ids_off * 4, w_sl, &self.stream_d2h)?;
                        self.cur_f32.download_at_async(cur_off * 4, c_sl, &self.stream_d2h)?;
                        if dl_logits {
                            let lg_sl = core::slice::from_raw_parts_mut(
                                self.pin_moe_logits.as_mut_ptr() as *mut f32,
                                logits_n,
                            );
                            self.moe_logits.download_at_async(0, lg_sl, &self.stream_d2h)?;
                        }
                    }
                }
                self.phase_telemetry.pcie_bytes_moved = self
                    .phase_telemetry
                    .pcie_bytes_moved
                    .saturating_add((ids_n * 8 + cur_n * 4 + logits_n * 4) as u64);

                if !hoist_shexp {
                    self.run_or_capture_shexp(dg_target, nt, il, sub0, sub_m, use_dg, &mut cap)?;
                }
                let post_us = t_post.elapsed().as_micros() as u64;
                if self.profile_phases {
                    self.stats.trunk_us += post_us;
                }
                self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(post_us);
                sub0 += sub_m;
            }

            if hoist_shexp {
                let t_sh = Instant::now();
                self.launch_layer_shexp_batched(il, nt)?;
                let sh_us = t_sh.elapsed().as_micros() as u64;
                if self.profile_phases {
                    self.stats.trunk_us += sh_us;
                }
                self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(sh_us);
            }

            let t_moe = Instant::now();
            let use_ddio_layer = self.can_use_ddio_post_attn(nt) && !guard_mixed_bos;
            let need_d2h_sync = !use_ddio_layer || cp_dec.cache_prior_active;
            if need_d2h_sync {
                self.ev_d2h_done.record(&self.stream_d2h)?;
            }
            if il == 0 && async_engram {
                let te = Instant::now();
                for ei in 0..self.cfg.ple_layers.len() {
                    if self.cfg.ple_layers[ei] > 0 {
                        self.prefetch_engram_histories_slot(ei, tok_histories)?;
                    }
                }
                let eng_us = te.elapsed().as_micros() as u64;
                if self.profile_phases {
                    self.stats.engram_us += eng_us;
                }
                self.phase_telemetry.engram_us = self.phase_telemetry.engram_us.saturating_add(eng_us);
            }
            if let Some((prev_il, eids_buf, eids_len)) = pending_promote.take() {
                self.record_and_promote_vcache(
                    prev_il,
                    &eids_buf[..eids_len],
                    true,
                    0.999,
                    self.runtime_cfg.vcache_hysteresis,
                )?;
            }
            let t_sync = Instant::now();
            if use_ddio_layer {
                self.host_mailbox.host_ref().wait_for_seq(
                    self.mailbox_seq,
                    Duration::from_millis(DSV41_MAILBOX_TIMEOUT_MS),
                )?;
                if need_d2h_sync {
                    self.ev_d2h_done.synchronize()?;
                }
                self.phase_telemetry.ddio_mailbox_layers = self
                    .phase_telemetry
                    .ddio_mailbox_layers
                    .saturating_add(1);
                self.ddio_mailbox_layers_total = self.ddio_mailbox_layers_total.saturating_add(1);
            } else {
                self.ev_d2h_done.synchronize()?;
            }
            let sync_us = t_sync.elapsed().as_micros() as u64;
            if self.profile_phases {
                self.stats.router_sync_us += sync_us;
            }
            self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(sync_us);

            let cur_len = nt * d;
            self.populate_layer_routing_from_host(il, nt, cp_dec, use_ddio_layer)?;

            self.sync_soa_repack_on_main_stream()?;
            let mut n_cpu = 0usize;
            let mut layer_vcache_hits = 0u64;
            let mut layer_vcache_misses = 0u64;
            for eid in 0..self.cfg.n_expert {
                if self.exp_pairs[eid].is_empty() {
                    continue;
                }
                let pair_cnt = self.exp_pairs[eid].len() as u64;
                if let Some(loc) = self.vcache.lookup(il, eid, &self.moe) {
                    self.gpu_hits.push((loc, eid));
                    layer_vcache_hits = layer_vcache_hits.saturating_add(pair_cnt);
                } else {
                    self.pcie_misses.push(eid);
                    layer_vcache_misses = layer_vcache_misses.saturating_add(pair_cnt);
                }
            }
            self.phase_telemetry.vcache_hits = self.phase_telemetry.vcache_hits.saturating_add(layer_vcache_hits);
            self.phase_telemetry.vcache_misses = self.phase_telemetry.vcache_misses.saturating_add(layer_vcache_misses);

            let allow_pcie_split = ((nt >= 16 && self.prefill_pcie_frac > 0.0)
                || allow_decode_mt_pcie_split(
                    nt,
                    self.deterministic,
                    self.opt_mt,
                    self.decode_mt_pcie_frac,
                    self.pcie_misses.len(),
                ))
                && !self.pcie_misses.is_empty();
            if allow_pcie_split {
                if nt >= 16 && self.opt_gpu_soa && self.d_pcie_r4_stage.is_some() {
                    let exp_pairs = &self.exp_pairs;
                    let moe = &self.moe;
                    self.pcie_misses.sort_by(|&a, &b| {
                        let ha = exp_pairs[a].len() >= 4;
                        let hb = exp_pairs[b].len() >= 4;
                        let ra = moe.lookup_r4_ready(il, a).is_some();
                        let rb = moe.lookup_r4_ready(il, b).is_some();
                        hb.cmp(&ha)
                            .then_with(|| rb.cmp(&ra))
                            .then_with(|| exp_pairs[b].len().cmp(&exp_pairs[a].len()))
                    });
                } else if self.opt_gpu_soa && self.d_pcie_r4_stage.is_some() {
                    let exp_pairs = &self.exp_pairs;
                    let moe = &self.moe;
                    self.pcie_misses.sort_by(|&a, &b| {
                        let ra = moe.lookup_r4_ready(il, a).is_some();
                        let rb = moe.lookup_r4_ready(il, b).is_some();
                        rb.cmp(&ra)
                            .then_with(|| exp_pairs[b].len().cmp(&exp_pairs[a].len()))
                    });
                } else {
                    let exp_pairs = &self.exp_pairs;
                    self.pcie_misses.sort_by(|&a, &b| exp_pairs[b].len().cmp(&exp_pairs[a].len()));
                }
                let take_pcie = if nt >= 16 {
                    self.choose_prefill_pcie_take(4)
                } else {
                    let want_pcie =
                        (((self.pcie_misses.len() as f32) * self.decode_mt_pcie_frac).round()
                            as usize)
                            .min(8);
                    let require_r4 = self.moe.backing_is_dax()
                        && self.opt_gpu_soa
                        && self.d_pcie_r4_stage.is_some();
                    self.pcie_misses
                        .iter()
                        .take(want_pcie)
                        .take_while(|&&eid| {
                            self.exp_pairs[eid].len() >= self.decode_mt_pcie_min_mult
                                && (!require_r4 || self.moe.lookup_r4_ready(il, eid).is_some())
                        })
                        .count()
                };
                for &eid in &self.pcie_misses[take_pcie..] {
                    self.cpu_misses[n_cpu].0 = eid;
                    core::mem::swap(&mut self.cpu_misses[n_cpu].1, &mut self.exp_pairs[eid]);
                    n_cpu += 1;
                }
                self.pcie_misses.truncate(take_pcie);
            } else {
                for eid in self.pcie_misses.drain(..) {
                    self.cpu_misses[n_cpu].0 = eid;
                    core::mem::swap(&mut self.cpu_misses[n_cpu].1, &mut self.exp_pairs[eid]);
                    n_cpu += 1;
                }
            }

            if nt == 1 {
                self.run_moe_decode_m1(
                    dg_target,
                    il,
                    n_cpu,
                    cur_len,
                    defer_hc_ffn,
                    use_dg,
                    use_ddio_layer,
                    false,
                    &mut cap,
                )?;
            } else if self.opt_mt
                && !self.deterministic
                && nt <= 8
                && self.moe.layers[il].gate_ty == self.moe.layers[il].up_ty
                && matches!(
                    self.moe.layers[il].gate_ty,
                    GgmlType::IQ1_M
                        | GgmlType::IQ2_XXS
                        | GgmlType::IQ2_XS
                        | GgmlType::IQ2_S
                        | GgmlType::IQ3_XXS
                        | GgmlType::IQ3_S
                        | GgmlType::Q3_K
                        | GgmlType::MXFP4
                )
                && matches!(
                    self.moe.layers[il].down_ty,
                    GgmlType::IQ1_M
                        | GgmlType::IQ2_XXS
                        | GgmlType::IQ2_XS
                        | GgmlType::IQ2_S
                        | GgmlType::IQ3_XXS
                        | GgmlType::IQ3_S
                        | GgmlType::Q3_K
                        | GgmlType::MXFP4
                )
            {
                self.run_moe_decode_mt_grouped(
                    dg_target,
                    il,
                    nt,
                    n_cpu,
                    cur_len,
                    defer_hc_ffn,
                    use_dg,
                    use_ddio_layer,
                    &mut cap,
                )?;
            } else {
                self.run_moe_batched_general(
                    dg_target,
                    il,
                    nt,
                    n_cpu,
                    cur_len,
                    defer_hc_ffn,
                    use_dg,
                    use_ddio_layer,
                    &mut cap,
                    &pf_prof,
                )?;
            }

            let can_merge_next = allow_merge_graphs
                && il + 1 < self.cfg.block_count
                && self.cfg.engram_index(il + 1).is_none();
            let t_ffn = Instant::now();
            skip_next_pre_attn = self.run_or_capture_ffn_post(
                dg_target,
                nt,
                il,
                can_merge_next,
                async_engram,
                use_dg,
                &mut cap,
            )?;
            self.phase_telemetry.gpu_trunk_us = self
                .phase_telemetry
                .gpu_trunk_us
                .saturating_add(t_ffn.elapsed().as_micros() as u64);

            if let Some(ref mut counts) = self.profile_counts {
                let base = il * self.cfg.n_expert;
                for &eid in &self.access_eids {
                    if eid < self.cfg.n_expert {
                        counts[base + eid] = counts[base + eid].saturating_add(1);
                    }
                }
            }
            if do_prefill_hot_promote {
                let base = il * self.cfg.n_expert;
                for &eid in &self.access_eids {
                    if eid < self.cfg.n_expert {
                        self.prefill_prompt_counts[base + eid] =
                            self.prefill_prompt_counts[base + eid].saturating_add(1);
                    }
                }
            }
            let protect_prefill = decode_tok_cnt == 0
                && prefill_tok_cnt > 0
                && should_protect_warm_decode_from_prefill_scan(
                    self.vcache.decode_steps(),
                    self.runtime_cfg.vcache_warmup_steps,
                );
            if !protect_prefill && nt <= 8 && self.access_eids.len() <= 48 {
                let mut ebuf = [0usize; 48];
                let elen = self.access_eids.len();
                ebuf[..elen].copy_from_slice(&self.access_eids);
                pending_promote = Some((il, ebuf, elen));
            } else {
                self.vcache.touch_scan(il, &self.access_eids);
            }
            if self.profile_phases {
                self.stats.moe_us += t_moe.elapsed().as_micros() as u64;
            }
        }
        self.decode_scratch.cand_run_max = cand_run_max;

        if do_prefill_hot_promote
            && !should_protect_warm_decode_from_prefill_scan(
                self.vcache.decode_steps(),
                self.runtime_cfg.vcache_warmup_steps,
            )
        {
            self.run_prefill_hot_promote(nt)?;
        }

        for s in 0..n_slots {
            if slot_added[s] > 0 {
                self.kv_slot_mut(s).seq_len += slot_added[s];
            }
        }
        self.stats.tokens += nt;
        self.stats.steps += 1;
        self.phase_telemetry.steps = self.phase_telemetry.steps.saturating_add(1);
        self.phase_telemetry.decode_tokens = self.phase_telemetry.decode_tokens.saturating_add(decode_tok_cnt);
        self.phase_telemetry.prefill_tokens = self.phase_telemetry.prefill_tokens.saturating_add(prefill_tok_cnt);
        if decode_tok_cnt > 0 {
            self.vcache.advance_decode_step();
        }

        self.commit_captured_graphs(dg_target, nt, cap);

        if logit_rows.is_empty() {
            self.last_logits_rows = 0;
            if let Some((prev_il, eids_buf, eids_len)) = pending_promote.take() {
                self.record_and_promote_vcache(
                    prev_il,
                    &eids_buf[..eids_len],
                    true,
                    0.999,
                    self.runtime_cfg.vcache_hysteresis,
                )?;
            }
            let t_tail = Instant::now();
            self.stream.synchronize()?;
            self.phase_telemetry.gpu_trunk_us = self
                .phase_telemetry
                .gpu_trunk_us
                .saturating_add(t_tail.elapsed().as_micros() as u64);
            self.record_step_other_us(&prev_telem, t_step.elapsed().as_micros() as u64);
            self.pace_dax_thermal_after_step();
            return Ok(match readout {
                Dsv41HeadReadout::Full => Dsv41HeadOutput::Full(Vec::new()),
                Dsv41HeadReadout::GreedyArgmax4B
                | Dsv41HeadReadout::CompactGreedy { .. }
                | Dsv41HeadReadout::CompactTopK64 { .. }
                | Dsv41HeadReadout::CompactHist1024 { .. } => {
                    Dsv41HeadOutput::Compact(Vec::new())
                }
            });
        }

        let t_head = Instant::now();
        let out_vocab = self.output_weight.n_out;
        let n_logit_rows = logit_rows.len();
        let all_contiguous = n_logit_rows == nt && logit_rows.iter().enumerate().all(|(i, &r)| r == i);
        if all_contiguous {
            self.run_or_capture_head(dg_target, nt, true, use_dg)?;
        } else if logit_rows.windows(2).all(|w| w[0] < w[1]) {
            let inp_row_bytes = hc * d * 4;
            let pre_row_bytes = hc * 4;
            let inp_base = self.inp_buf.as_device_ptr();
            let pre_base = self.pre_prev.as_device_ptr();
            for (out_i, &r) in logit_rows.iter().enumerate() {
                if r != out_i {
                    self.inp_buf.copy_from_dev_async(
                        out_i * inp_row_bytes,
                        inp_base + (r * inp_row_bytes) as u64,
                        inp_row_bytes,
                        &self.stream,
                    )?;
                    self.pre_prev.copy_from_dev_async(
                        out_i * pre_row_bytes,
                        pre_base + (r * pre_row_bytes) as u64,
                        pre_row_bytes,
                        &self.stream,
                    )?;
                }
            }
            self.launch_head(n_logit_rows, true)?;
        } else {
            for (out_i, &r) in logit_rows.iter().enumerate() {
                let inp_p = self.inp_buf.as_device_ptr() + (r * hc * d * 4) as u64;
                let pre_p = self.pre_prev.as_device_ptr() + (r * hc * 4) as u64;
                let dst_p = self.dev_logits.as_device_ptr() + (out_i * out_vocab * 4) as u64;
                self.hc_pre(inp_p, pre_p, self.cur_f32.as_device_ptr(), 1)?;
                self.rms_norm(
                    self.cur_f32.as_device_ptr(),
                    self.weight_bufs[self.output_norm.buf_idx].as_device_ptr(),
                    self.cur_f32.as_device_ptr(),
                    1,
                    d,
                )?;
                self.matmul(self.output_weight, self.cur_f32.as_device_ptr(), dst_p, 1, false)?;
            }
        }

        let (out_val, pcie_bytes) =
            self.finish_head_readout(n_logit_rows, readout, &mut pending_promote, false)?;
        let head_us = t_head.elapsed().as_micros() as u64;
        if self.profile_phases {
            self.stats.trunk_us += head_us;
        }
        self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(head_us);
        self.phase_telemetry.vram_bytes_moved = self
            .phase_telemetry
            .vram_bytes_moved
            .saturating_add(self.output_head_vram_bytes);
        self.phase_telemetry.pcie_bytes_moved = self
            .phase_telemetry
            .pcie_bytes_moved
            .saturating_add(pcie_bytes as u64);
        self.record_step_other_us(&prev_telem, t_step.elapsed().as_micros() as u64);
        self.pace_dax_thermal_after_step();
        Ok(out_val)
    }

    #[inline]
    pub fn cache_prior_decision_for_layer(&self, il: usize, nt: usize) -> DaxCachePriorDecision {
        self.dax_throttle.cache_prior_decision_for_step(
            self.deterministic,
            self.moe.backing_is_dax(),
            nt > 8,
            il,
        )
    }

    pub fn observe_dax_thermal_epoch(
        &mut self,
        optane_temp_c: i32,
        dax_bytes_read: u64,
        elapsed_ms: u32,
        media_all_ok: bool,
    ) -> DaxStepDecision {
        self.last_optane_temp_c = optane_temp_c;
        if !self.moe.backing_is_dax() {
            return self.dax_throttle.decide_now();
        }
        let dt_ms = elapsed_ms.max(1);
        let mut dec = self
            .dax_throttle
            .observe_epoch(dax_bytes_read, dt_ms, optane_temp_c, media_all_ok);
        dec.pace_delay_us = effective_dsv41_thermal_pace_us(
            dec.mode,
            optane_temp_c,
            dec.window_read_mb_per_s,
            dec.pace_delay_us,
        );
        let next_state = self.dax_throttle.state();
        let next_cp = self.dax_throttle.cache_prior_decision().cache_prior_active;
        if next_state != self.last_dax_state || next_cp != self.last_dax_cache_prior_active {
            eprintln!(
                "[ti-dsv41] dax_thermal: {:?} -> {:?} (optane={}C, media_ok={}, cache_prior={}, bw={}MB/s, pace_us={})",
                self.last_dax_state,
                next_state,
                optane_temp_c,
                media_all_ok,
                next_cp,
                dec.window_read_mb_per_s,
                dec.pace_delay_us,
            );
            self.last_dax_state = next_state;
            self.last_dax_cache_prior_active = next_cp;
        }
        dec
    }

    fn sample_poller_and_observe(&mut self, min_elapsed_ms: u64) -> Option<DaxStepDecision> {
        if self.deterministic || !self.runtime_cfg.thermal_pacing || !self.moe.backing_is_dax() {
            return None;
        }
        let snap = self.thermal_poller.as_ref()?.snapshot();
        if !snap.live_sensor {
            return None;
        }
        let elapsed_ms = self.last_dax_epoch_at.elapsed().as_millis() as u64;
        if elapsed_ms < min_elapsed_ms
            && snap.max_temp_c == self.last_optane_temp_c
            && snap.media_all_ok
        {
            return None;
        }
        let total_bytes = self.phase_telemetry.optane_dax_bytes_moved;
        let delta_bytes = if total_bytes >= self.last_dax_observed_bytes {
            total_bytes - self.last_dax_observed_bytes
        } else {
            total_bytes
        };
        self.last_dax_observed_bytes = total_bytes;
        self.last_dax_epoch_at = Instant::now();
        let dt_ms = elapsed_ms.clamp(1, u32::MAX as u64) as u32;
        Some(self.observe_dax_thermal_epoch(
            snap.max_temp_c,
            delta_bytes,
            dt_ms,
            snap.media_all_ok,
        ))
    }

    fn wait_for_thermal_halt_cooldown(&mut self) {
        if self.thermal_poller.is_none() {
            return;
        }
        for _ in 0..DSV41_MAX_THERMAL_HALT_WAIT_TICKS {
            std::thread::sleep(Duration::from_millis(DSV41_THERMAL_HALT_SLEEP_MS));
            let Some(snap) = self
                .thermal_poller
                .as_ref()
                .map(OptaneThermalPoller::snapshot)
            else {
                break;
            };
            if !snap.live_sensor {
                break;
            }
            let dec = self.observe_dax_thermal_epoch(
                snap.max_temp_c,
                0,
                DSV41_THERMAL_HALT_SLEEP_MS as u32,
                snap.media_all_ok,
            );
            self.last_dax_epoch_at = Instant::now();
            if dec.mode != DaxThrottleMode::ThermalHalt {
                break;
            }
        }
    }

    pub(super) fn sync_dax_thermal_before_step(&mut self) {
        if let Some(dec) = self.sample_poller_and_observe(DSV41_THERMAL_EPOCH_MIN_MS) {
            if dec.mode == DaxThrottleMode::ThermalHalt {
                self.wait_for_thermal_halt_cooldown();
            }
            return;
        }
        if !self.deterministic
            && self.runtime_cfg.thermal_pacing
            && self.moe.backing_is_dax()
            && self.dax_throttle.mode() == DaxThrottleMode::ThermalHalt
        {
            self.wait_for_thermal_halt_cooldown();
        }
    }

    pub(super) fn pace_dax_thermal_after_step(&mut self) {
        if let Some(dec) = self.sample_poller_and_observe(DSV41_THERMAL_EPOCH_MIN_MS) {
            if dec.mode == DaxThrottleMode::ThermalHalt {
                self.wait_for_thermal_halt_cooldown();
            } else if dec.pace_delay_us > 0 {
                std::thread::sleep(Duration::from_micros(u64::from(dec.pace_delay_us)));
            }
        }
    }

    fn populate_layer_routing_from_host(
        &mut self,
        il: usize,
        nt: usize,
        cp_dec: DaxCachePriorDecision,
        use_ddio: bool,
    ) -> Result<(), String> {
        let ids_len = nt * self.cfg.n_expert_used;
        self.access_eids.clear();
        self.gpu_hits.clear();
        self.pcie_misses.clear();
        for ep in &mut self.exp_pairs {
            ep.clear();
        }
        if cp_dec.cache_prior_active && nt <= 8 {
            let n_exp = self.cfg.n_expert;
            let top_k = self.cfg.n_expert_used;
            let w_scale = if top_k > 1 {
                self.cfg.expert_weights_scale
            } else {
                1.0
            };
            let mut resident_stack = [0u32; 16];
            let mut resident_heap = Vec::new();
            let resident_bits: &mut [u32] = if n_exp <= 512 {
                &mut resident_stack[..((n_exp + 31) >> 5)]
            } else {
                resident_heap.resize((n_exp + 31) >> 5, 0u32);
                &mut resident_heap
            };
            for e in 0..n_exp {
                if self.vcache.is_resident(il, e) || self.moe.lookup_r4_ready(il, e).is_some() {
                    resident_bits[e >> 5] |= 1u32 << (e & 31);
                }
            }
            let mut ids_buf = [0usize; 32];
            let mut wts_buf = [0.0f32; 32];
            let mut ids_heap = Vec::new();
            let mut wts_heap = Vec::new();
            let (out_ids, out_wts): (&mut [usize], &mut [f32]) = if top_k <= 32 {
                (&mut ids_buf[..top_k], &mut wts_buf[..top_k])
            } else {
                ids_heap.resize(top_k, 0usize);
                wts_heap.resize(top_k, 0.0f32);
                (&mut ids_heap, &mut wts_heap)
            };
            let orig_bias = self.host_exp_probs_b.get(il).map(Vec::as_slice);
            // SAFETY: ev_d2h_done.synchronize() completed DMA of nt * n_exp f32 logits into pin_moe_logits (capacity 8 * n_exp f32, nt <= 8).
            let logits_sl = unsafe { pin_slice::<f32>(&self.pin_moe_logits, nt * n_exp) };
            for t in 0..nt {
                let bias = self
                    .compact_shortlist_ptx
                    .non_bos_bias_host_for_row(il, t)
                    .or(orig_bias);
                rerank_dsv41_cache_prior_into(
                    &logits_sl[t * n_exp..(t + 1) * n_exp],
                    bias,
                    resident_bits,
                    top_k,
                    cp_dec.protected_top_k as usize,
                    cp_dec.cache_prior_bonus_bps,
                    w_scale,
                    out_ids,
                    out_wts,
                )?;
                for k in 0..top_k {
                    let eid = out_ids[k];
                    self.access_eids.push(eid);
                    self.exp_pairs[eid].push((t, out_wts[k]));
                }
            }
            return Ok(());
        }
        let (ids_sl, wts_sl): (&[u32], &[f32]) = if use_ddio {
            let mb = self.host_mailbox.host_ref();
            (&mb.topk_ids[..ids_len], &mb.topk_weights[..ids_len])
        } else {
            // SAFETY: ev_d2h_done.synchronize() completed DMA into pin_ids and pin_weights.
            unsafe {
                (
                    pin_slice::<u32>(&self.pin_ids, ids_len),
                    pin_slice::<f32>(&self.pin_weights, ids_len),
                )
            }
        };
        for t in 0..nt {
            for k in 0..self.cfg.n_expert_used {
                let idx = t * self.cfg.n_expert_used + k;
                let eid = ids_sl[idx] as usize;
                self.access_eids.push(eid);
                self.exp_pairs[eid].push((t, wts_sl[idx]));
            }
        }
        Ok(())
    }

    pub(super) fn run_prefill_hot_promote(&mut self, nt: usize) -> Result<(), String> {
        let (max_prom, min_hits) = recommended_prefill_promote_budget(nt);
        let cands = plan_prefill_hot_promotions(
            self.cfg.block_count,
            self.cfg.n_expert,
            &self.prefill_prompt_counts,
            |il, eid| self.vcache.is_resident(il, eid),
            max_prom,
            min_hits,
        );
        let mut per_layer_eids = core::mem::take(&mut self.decode_scratch.promote_per_layer_eids);
        if per_layer_eids.len() < self.cfg.block_count {
            per_layer_eids.resize_with(self.cfg.block_count, Vec::new);
        }
        for v in &mut per_layer_eids {
            v.clear();
        }
        for c in cands {
            per_layer_eids[c.il].push(c.eid);
            per_layer_eids[c.il].push(c.eid);
        }
        let mut res = Ok(());
        for (il, eids) in per_layer_eids.iter().enumerate() {
            if !eids.is_empty() {
                if let Err(e) = self.record_and_promote_vcache(il, eids, true, 0.999, 1.0) {
                    res = Err(e);
                    break;
                }
            }
        }
        self.decode_scratch.promote_per_layer_eids = per_layer_eids;
        res
    }
}

const DSV41_THERMAL_EPOCH_MIN_MS: u64 = 25;
const DSV41_THERMAL_HALT_SLEEP_MS: u64 = 250;
const DSV41_MAX_THERMAL_HALT_WAIT_TICKS: usize = 480;
const DSV41_MAX_THERMAL_PACE_SLEEP_US: u64 = 250_000;
pub const DSV41_THERMAL_PACE_ACTIVE_TEMP_C: i32 = 73;
pub const DSV41_THERMAL_PACE_HARD_TEMP_C: i32 = 76;
pub const DSV41_THERMAL_PACE_MIN_BW_MB_S: u32 = 300;

#[inline]
pub const fn effective_dsv41_thermal_pace_us(
    mode: DaxThrottleMode,
    optane_temp_c: i32,
    dax_bw_mb_s: u32,
    raw_pace_us: u32,
) -> u32 {
    if raw_pace_us == 0 {
        return 0;
    }
    let cap = DSV41_MAX_THERMAL_PACE_SLEEP_US as u32;
    let capped = if raw_pace_us > cap { cap } else { raw_pace_us };
    match mode {
        DaxThrottleMode::Nominal => 0,
        DaxThrottleMode::ThermalHalt => capped,
        DaxThrottleMode::BandwidthPaced => {
            if dax_bw_mb_s >= DSV41_THERMAL_PACE_MIN_BW_MB_S {
                capped
            } else {
                0
            }
        }
        DaxThrottleMode::ThermalThrottled => {
            if optane_temp_c >= DSV41_THERMAL_PACE_HARD_TEMP_C
                || (optane_temp_c >= DSV41_THERMAL_PACE_ACTIVE_TEMP_C
                    && dax_bw_mb_s >= DSV41_THERMAL_PACE_MIN_BW_MB_S)
            {
                capped
            } else {
                0
            }
        }
    }
}

#[inline]
fn dsv41_router_is_better(a_score: f32, a_id: usize, b_score: f32, b_id: usize) -> bool {
    a_score > b_score || (a_score == b_score && a_id < b_id)
}

#[allow(clippy::too_many_arguments)]
pub fn rerank_dsv41_cache_prior_into(
    logits: &[f32],
    bias: Option<&[f32]>,
    resident_bits: &[u32],
    top_k: usize,
    protected_k: usize,
    bonus_bps: u16,
    w_scale: f32,
    out_ids: &mut [usize],
    out_weights: &mut [f32],
) -> Result<(), String> {
    let n = logits.len();
    if n == 0 || top_k == 0 || top_k > n {
        return Err(format!(
            "rerank_dsv41_cache_prior invalid dims: n_expert={n} top_k={top_k}"
        ));
    }
    if out_ids.len() < top_k || out_weights.len() < top_k {
        return Err(format!(
            "rerank_dsv41_cache_prior output slice too small: ids={} weights={} top_k={top_k}",
            out_ids.len(),
            out_weights.len()
        ));
    }
    if let Some(b) = bias {
        if b.len() != n {
            return Err(format!(
                "rerank_dsv41_cache_prior bias len {} != n_expert {n}",
                b.len()
            ));
        }
    }
    if bonus_bps < 10_000 {
        return Err(format!(
            "rerank_dsv41_cache_prior bonus_bps {bonus_bps} must be >= 10000"
        ));
    }
    if !w_scale.is_finite() {
        return Err(format!(
            "rerank_dsv41_cache_prior non-finite w_scale {w_scale}"
        ));
    }

    let mut probs_stack = [0.0f32; 512];
    let mut sel_stack = [0.0f32; 512];
    let mut chosen_stack = [false; 512];
    let mut probs_heap = Vec::new();
    let mut sel_heap = Vec::new();
    let mut chosen_heap = Vec::new();
    let (probs, base_sel, chosen): (&mut [f32], &mut [f32], &mut [bool]) = if n <= 512 {
        (
            &mut probs_stack[..n],
            &mut sel_stack[..n],
            &mut chosen_stack[..n],
        )
    } else {
        probs_heap.resize(n, 0.0f32);
        sel_heap.resize(n, 0.0f32);
        chosen_heap.resize(n, false);
        (&mut probs_heap, &mut sel_heap, &mut chosen_heap)
    };

    for e in 0..n {
        let lv = logits[e];
        if !lv.is_finite() {
            return Err(format!(
                "rerank_dsv41_cache_prior non-finite logit at expert {e}"
            ));
        }
        let sp = if lv > 20.0f32 { lv } else { lv.exp().ln_1p() };
        let pr = sp.sqrt();
        let b = match bias {
            Some(bs) => {
                let bv = bs[e];
                if !bv.is_finite() {
                    return Err(format!(
                        "rerank_dsv41_cache_prior non-finite bias at expert {e}"
                    ));
                }
                bv
            }
            None => 0.0f32,
        };
        probs[e] = pr;
        base_sel[e] = pr + b;
    }

    let eff_protected = protected_k.min(top_k);
    for slot in 0..eff_protected {
        let mut best_id = usize::MAX;
        let mut best_score = f32::NEG_INFINITY;
        for e in 0..n {
            if chosen[e] {
                continue;
            }
            if best_id == usize::MAX
                || dsv41_router_is_better(base_sel[e], e, best_score, best_id)
            {
                best_id = e;
                best_score = base_sel[e];
            }
        }
        if best_id == usize::MAX {
            return Err("rerank_dsv41_cache_prior protected selection failed".to_string());
        }
        chosen[best_id] = true;
        out_ids[slot] = best_id;
    }

    let mult = (bonus_bps as f32) / 10_000.0f32;
    let apply_bonus = bonus_bps > 10_000;
    for slot in eff_protected..top_k {
        let mut best_id = usize::MAX;
        let mut best_score = f32::NEG_INFINITY;
        for e in 0..n {
            if chosen[e] {
                continue;
            }
            let word = resident_bits.get(e >> 5).copied().unwrap_or(0);
            let is_resident = (word & (1u32 << (e & 31))) != 0;
            let score = if apply_bonus && is_resident {
                let b = bias.map_or(0.0f32, |bs| bs[e]);
                mult * probs[e] + b
            } else {
                base_sel[e]
            };
            if best_id == usize::MAX || dsv41_router_is_better(score, e, best_score, best_id) {
                best_id = e;
                best_score = score;
            }
        }
        if best_id == usize::MAX {
            return Err("rerank_dsv41_cache_prior rerank selection failed".to_string());
        }
        chosen[best_id] = true;
        out_ids[slot] = best_id;
    }

    let mut w_sum = 0.0f32;
    for &eid in &out_ids[..top_k] {
        w_sum += probs[eid];
    }
    let denom = w_sum + 1e-20f32;
    for k in 0..top_k {
        out_weights[k] = (probs[out_ids[k]] / denom) * w_scale;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn rerank_dsv41_cache_prior(
    logits: &[f32],
    bias: Option<&[f32]>,
    resident_bits: &[u32],
    top_k: usize,
    protected_k: usize,
    bonus_bps: u16,
    w_scale: f32,
) -> Result<(Vec<usize>, Vec<f32>), String> {
    let mut ids = vec![0usize; top_k];
    let mut weights = vec![0.0f32; top_k];
    rerank_dsv41_cache_prior_into(
        logits,
        bias,
        resident_bits,
        top_k,
        protected_k,
        bonus_bps,
        w_scale,
        &mut ids,
        &mut weights,
    )?;
    Ok((ids, weights))
}

#[inline]
pub fn allow_decode_mt_pcie_split(
    nt: usize,
    deterministic: bool,
    opt_mt: bool,
    decode_mt_pcie_frac: f32,
    pcie_misses_len: usize,
) -> bool {
    (2..=8).contains(&nt)
        && !deterministic
        && opt_mt
        && decode_mt_pcie_frac.is_finite()
        && decode_mt_pcie_frac > 0.0
        && pcie_misses_len >= 3
}

pub fn choose_prefill_pcie_take(
    frac: f32,
    gpu_hit_lens: &[usize],
    pcie_miss_lens: &[usize],
    min_toks_pcie: usize,
) -> usize {
    const C_VRAM: f32 = 0.16;
    const C_PCIE: f32 = 0.72;
    const C_GPU_TOK: f32 = 0.0012;
    const C_CPU: f32 = 0.33;
    const C_CPU_TOK: f32 = 0.0465;

    if !frac.is_finite() || frac <= 0.0 || pcie_miss_lens.is_empty() {
        return 0;
    }
    if frac >= 0.9999 {
        return pcie_miss_lens
            .iter()
            .take_while(|&&m| m >= min_toks_pcie)
            .count();
    }
    let scale = (1.5 * frac) / (1.0 - frac);
    let mut gpu_load = 0.0f32;
    for &m in gpu_hit_lens {
        gpu_load += C_VRAM + C_GPU_TOK * (m as f32);
    }
    let mut cpu_load = 0.0f32;
    for &m in pcie_miss_lens {
        cpu_load += C_CPU + C_CPU_TOK * (m as f32);
    }
    let mut take_pcie = 0usize;
    for &m in pcie_miss_lens {
        if m < min_toks_pcie {
            break;
        }
        let mf = m as f32;
        let dg = C_PCIE + C_GPU_TOK * mf;
        let dc = C_CPU + C_CPU_TOK * mf;
        let cur_max = gpu_load.max(scale * cpu_load);
        let nxt_cpu = (cpu_load - dc).max(0.0);
        let nxt_max = (gpu_load + dg).max(scale * nxt_cpu);
        if nxt_max < cur_max {
            gpu_load += dg;
            cpu_load = nxt_cpu;
            take_pcie += 1;
        } else {
            break;
        }
    }
    take_pcie
}
