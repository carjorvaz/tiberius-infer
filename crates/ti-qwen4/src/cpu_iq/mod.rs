#[cfg(target_arch = "x86_64")]
mod avx512;
mod pool;

pub use pool::{PoolRef, Qwen4CpuPool, SpinBarrier};
#[cfg(target_os = "linux")]
pub(crate) use pool::{online_cpu_count, pin_to_core};

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use ti_format::gguf::GgmlType;

use crate::quants::{
    dot_row_q8_1_scalar, dot_row_q8_k_scalar, BlockQ8K, BlockQ8_1, QK2_0, QK4_NL, QK8_1, QK_K,
};
use crate::repack_r4::{
    matmul_iq1_m_r4_scalar, matmul_iq2_s_r4_scalar, matmul_iq2_xs_r4_scalar,
    matmul_iq2_xxs_r4_scalar, matmul_iq3_s_r4_scalar, matmul_iq3_xxs_r4_scalar,
    matmul_iq4_nl_r4_scalar, matmul_iq4_xs_r4_scalar, matmul_q2_0_r4_scalar, BlockIq1MR4,
    BlockIq2SR4, BlockIq2XsR4, BlockIq2XxsR4, BlockIq3SR4, BlockIq3XxsR4, BlockIq4NlR4,
    BlockIq4XsR4, BlockQ20R4,
};

pub const MAX_PACKED_M: usize = 8;

#[inline]
pub fn has_cascadelake_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static DETECTED: OnceLock<bool> = OnceLock::new();
        *DETECTED.get_or_init(|| {
            std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512vl")
                && std::is_x86_feature_detected!("avx512dq")
                && std::is_x86_feature_detected!("avx512vnni")
                && std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("bmi2")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("f16c")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
pub fn use_cpu_gather() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static USE_GATHER: OnceLock<bool> = OnceLock::new();
        *USE_GATHER.get_or_init(|| {
            if let Some(v) = crate::config::Qwen4RuntimeConfig::from_env_or_default().cpu_gather {
                return v;
            }
            if !has_cascadelake_vnni() {
                return false;
            }
            // SAFETY: has_cascadelake_vnni() verified AVX-512 F/BW/VL/DQ/VNNI/F16C.
            unsafe { avx512::probe_vpgather_faster() }
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
pub fn active_isa_label() -> &'static str {
    if has_cascadelake_vnni() {
        if use_cpu_gather() {
            "avx512bw+vnni+dpwssd+gather+f16c+r4 (0 VBMI)"
        } else {
            "avx512bw+vnni+dpwssd+scalar-lut+f16c+r4 (0 VBMI)"
        }
    } else {
        "scalar-portable+r4"
    }
}

#[inline]
pub fn swiglu_inplace(gate: &mut [f32], up: &[f32]) {
    debug_assert_eq!(gate.len(), up.len());
    #[cfg(target_arch = "x86_64")]
    if gate.len() >= 16 && has_cascadelake_vnni() {
        // SAFETY: AVX-512F/DQ verified by has_cascadelake_vnni() and slice lengths match.
        unsafe { avx512::swiglu_inplace_avx512(gate, up) };
        return;
    }
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let gv = *g;
        *g = (gv / (1.0f32 + (-gv).exp())) * u;
    }
}

#[inline]
pub fn scale_copy_f32(dst: &mut [f32], src: &[f32], scale: f32) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    if dst.len() >= 16 && has_cascadelake_vnni() {
        // SAFETY: AVX-512F verified by has_cascadelake_vnni() and slice lengths match.
        unsafe { avx512::scale_copy_f32_avx512(dst, src, scale) };
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = s * scale;
    }
}

#[inline]
pub fn scale_inplace_f32(dst: &mut [f32], scale: f32) {
    #[cfg(target_arch = "x86_64")]
    if dst.len() >= 16 && has_cascadelake_vnni() {
        // SAFETY: AVX-512F verified by has_cascadelake_vnni() and dst is valid for dst.len() floats.
        unsafe { avx512::scale_inplace_f32_avx512(dst, scale) };
        return;
    }
    for d in dst.iter_mut() {
        *d *= scale;
    }
}

#[allow(clippy::too_many_arguments)]
// SAFETY: rq/rs/x_q8 dimensions must cover [e0..e1) x n_tok and logits_out must be valid for n_tok * n_expert f32s.
pub unsafe fn router_q4_dot_q8_1_range(
    rq: &[u8],
    rs: &[f32],
    x_q8: &[BlockQ8_1],
    n_embd: usize,
    n_expert: usize,
    n_tok: usize,
    e0: usize,
    e1: usize,
    logits_out: *mut f32,
    stop: &AtomicBool,
) {
    if e0 >= e1 || n_tok == 0 || n_embd < 32 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if n_embd % 64 == 0 && has_cascadelake_vnni() {
        // SAFETY: has_cascadelake_vnni() verified AVX-512 F/BW/VL/DQ/VNNI/FMA and n_embd % 64 == 0.
        avx512::router_q4_dot_q8_1_range_vnni(
            rq, rs, x_q8, n_embd, n_expert, n_tok, e0, e1, logits_out, stop,
        );
        return;
    }
    let nb = n_embd / QK8_1;
    let row_bytes = n_embd / 2;
    for e in e0..e1 {
        if stop.load(Ordering::Relaxed) {
            return;
        }
        let r_q = &rq[e * row_bytes..(e + 1) * row_bytes];
        let r_s = &rs[e * nb..(e + 1) * nb];
        for t in 0..n_tok {
            let x_row = &x_q8[t * nb..(t + 1) * nb];
            let mut sum = 0.0f32;
            for b in 0..nb {
                let sw = r_s[b];
                let q16 = &r_q[b * 16..b * 16 + 16];
                let xb = &x_row[b];
                let mut isum = 0i32;
                for j in 0..16 {
                    let byte = q16[j];
                    isum += (byte & 0x0f) as i32 * xb.qs[j] as i32;
                    isum += (byte >> 4) as i32 * xb.qs[j + 16] as i32;
                }
                sum += sw * (xb.d * isum as f32 - 8.0 * xb.hx);
            }
            *logits_out.add(t * n_expert + e) = sum;
        }
    }
}

#[inline]
pub fn fmadd_scaled_f32(dst: &mut [f32], src: &[f32], scale: f32) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    if dst.len() >= 16 && has_cascadelake_vnni() {
        // SAFETY: AVX-512F verified by has_cascadelake_vnni() and slice lengths match.
        unsafe { avx512::fmadd_scaled_f32_avx512(dst, src, scale) };
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = s.mul_add(scale, *d);
    }
}

pub fn matmul_q8k_raw_m1_slice(
    ty: GgmlType,
    raw_mat: &[u8],
    k_cols: usize,
    r0: usize,
    r1: usize,
    y: &[BlockQ8K],
    out: &mut [f32],
) {
    assert_eq!(out.len(), r1 - r0);
    assert_eq!(k_cols, y.len() * QK_K);
    let row_bytes = ty.nbytes(k_cols).unwrap();
    for (i, r) in (r0..r1).enumerate() {
        let row = &raw_mat[r * row_bytes..(r + 1) * row_bytes];
        out[i] = dot_row_q8_k_scalar(ty, row, y);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_q8k_raw_packed_ptr(
    ty: GgmlType,
    raw_mat: &[u8],
    k_cols: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8K,
    m: usize,
    out: *mut f32,
    out_stride: usize,
) {
    let nb = k_cols / QK_K;
    let row_bytes = ty.nbytes(k_cols).unwrap();
    for (ri, r) in (r0..r1).enumerate() {
        let row = &raw_mat[r * row_bytes..(r + 1) * row_bytes];
        for t in 0..m {
            // SAFETY: y_packed holds m * nb contiguous BlockQ8K entries.
            let y = unsafe { core::slice::from_raw_parts(y_packed.add(t * nb), nb) };
            let v = dot_row_q8_k_scalar(ty, row, y);
            // SAFETY: out has stride >= r1 - r0 across m tokens.
            unsafe {
                *out.add(t * out_stride + ri) = v;
            }
        }
    }
}

pub fn matmul_q8_1_raw_m1_slice(
    ty: GgmlType,
    raw_mat: &[u8],
    k_cols: usize,
    r0: usize,
    r1: usize,
    y: &[BlockQ8_1],
    out: &mut [f32],
) {
    assert_eq!(out.len(), r1 - r0);
    assert_eq!(k_cols, y.len() * QK8_1);
    let row_bytes = ty.nbytes(k_cols).unwrap();
    for (i, r) in (r0..r1).enumerate() {
        let row = &raw_mat[r * row_bytes..(r + 1) * row_bytes];
        out[i] = dot_row_q8_1_scalar(ty, row, y);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_q8_1_raw_packed_ptr(
    ty: GgmlType,
    raw_mat: &[u8],
    k_cols: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8_1,
    m: usize,
    out: *mut f32,
    out_stride: usize,
) {
    let nb = k_cols / QK8_1;
    let row_bytes = ty.nbytes(k_cols).unwrap();
    for (ri, r) in (r0..r1).enumerate() {
        let row = &raw_mat[r * row_bytes..(r + 1) * row_bytes];
        for t in 0..m {
            // SAFETY: y_packed holds m * nb contiguous BlockQ8_1 entries.
            let y = unsafe { core::slice::from_raw_parts(y_packed.add(t * nb), nb) };
            let v = dot_row_q8_1_scalar(ty, row, y);
            // SAFETY: out has stride >= r1 - r0 across m tokens.
            unsafe {
                *out.add(t * out_stride + ri) = v;
            }
        }
    }
}

pub fn matmul_q8k_r4_m1_slice(
    ty: GgmlType,
    r4_ptr: *const u8,
    k_cols: usize,
    r0: usize,
    r1: usize,
    y: &[BlockQ8K],
    out: &mut [f32],
) {
    assert_eq!(out.len(), r1 - r0);
    matmul_q8k_r4_packed_ptr(
        ty,
        r4_ptr,
        k_cols,
        r0,
        r1,
        y.as_ptr(),
        1,
        out.as_mut_ptr(),
        out.len(),
    );
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_q8k_r4_packed_ptr(
    ty: GgmlType,
    r4_ptr: *const u8,
    k_cols: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8K,
    m: usize,
    out: *mut f32,
    out_stride: usize,
) {
    assert_eq!(k_cols % QK_K, 0);
    assert_eq!(r0 % 4, 0);
    assert_eq!(r1 % 4, 0);
    assert!(m >= 1 && m <= MAX_PACKED_M);
    let nb = k_cols / QK_K;

    #[cfg(target_arch = "x86_64")]
    if has_cascadelake_vnni() {
        // SAFETY: AVX-512 F/BW/VL/DQ/VNNI/F16C verified at runtime; pointers valid for r0..r1 and m*nb.
        unsafe {
            match ty {
                GgmlType::IQ3_S => {
                    avx512::dispatch_iq3_s_r4_vnni(
                        r4_ptr as *const BlockIq3SR4,
                        nb,
                        r0,
                        r1,
                        y_packed,
                        m,
                        out,
                        out_stride,
                    );
                    return;
                }
                GgmlType::IQ4_XS => {
                    avx512::dispatch_iq4_xs_r4_vnni(
                        r4_ptr as *const BlockIq4XsR4,
                        nb,
                        r0,
                        r1,
                        y_packed,
                        m,
                        out,
                        out_stride,
                    );
                    return;
                }
                GgmlType::IQ3_XXS => {
                    avx512::dispatch_iq3_xxs_r4_vnni(
                        r4_ptr as *const BlockIq3XxsR4,
                        nb,
                        r0,
                        r1,
                        y_packed,
                        m,
                        out,
                        out_stride,
                    );
                    return;
                }
                GgmlType::IQ2_S => {
                    avx512::dispatch_iq2_s_r4_vnni(
                        r4_ptr as *const BlockIq2SR4,
                        nb,
                        r0,
                        r1,
                        y_packed,
                        m,
                        out,
                        out_stride,
                    );
                    return;
                }
                GgmlType::IQ2_XS => {
                    avx512::dispatch_iq2_xs_r4_vnni(
                        r4_ptr as *const BlockIq2XsR4,
                        nb,
                        r0,
                        r1,
                        y_packed,
                        m,
                        out,
                        out_stride,
                    );
                    return;
                }
                GgmlType::IQ2_XXS => {
                    avx512::dispatch_iq2_xxs_r4_vnni(
                        r4_ptr as *const BlockIq2XxsR4,
                        nb,
                        r0,
                        r1,
                        y_packed,
                        m,
                        out,
                        out_stride,
                    );
                    return;
                }
                GgmlType::IQ1_M => {
                    avx512::dispatch_iq1_m_r4_vnni(
                        r4_ptr as *const BlockIq1MR4,
                        nb,
                        r0,
                        r1,
                        y_packed,
                        m,
                        out,
                        out_stride,
                    );
                    return;
                }
                _ => {}
            }
        }
    }

    match ty {
        GgmlType::IQ1_M => {
            matmul_iq1_m_r4_scalar(r4_ptr as *const BlockIq1MR4, nb, r0, r1, y_packed, m, out, out_stride)
        }
        GgmlType::IQ2_XXS => {
            matmul_iq2_xxs_r4_scalar(r4_ptr as *const BlockIq2XxsR4, nb, r0, r1, y_packed, m, out, out_stride)
        }
        GgmlType::IQ2_XS => {
            matmul_iq2_xs_r4_scalar(r4_ptr as *const BlockIq2XsR4, nb, r0, r1, y_packed, m, out, out_stride)
        }
        GgmlType::IQ2_S => {
            matmul_iq2_s_r4_scalar(r4_ptr as *const BlockIq2SR4, nb, r0, r1, y_packed, m, out, out_stride)
        }
        GgmlType::IQ3_XXS => {
            matmul_iq3_xxs_r4_scalar(r4_ptr as *const BlockIq3XxsR4, nb, r0, r1, y_packed, m, out, out_stride)
        }
        GgmlType::IQ3_S => {
            matmul_iq3_s_r4_scalar(r4_ptr as *const BlockIq3SR4, nb, r0, r1, y_packed, m, out, out_stride)
        }
        GgmlType::IQ4_XS => {
            matmul_iq4_xs_r4_scalar(r4_ptr as *const BlockIq4XsR4, nb, r0, r1, y_packed, m, out, out_stride)
        }
        other => panic!("matmul_q8k_r4 unsupported type {other:?}"),
    }
}

pub fn matmul_q8_1_r4_m1_slice(
    ty: GgmlType,
    r4_ptr: *const u8,
    k_cols: usize,
    r0: usize,
    r1: usize,
    y: &[BlockQ8_1],
    out: &mut [f32],
) {
    assert_eq!(out.len(), r1 - r0);
    matmul_q8_1_r4_packed_ptr(
        ty,
        r4_ptr,
        k_cols,
        r0,
        r1,
        y.as_ptr(),
        1,
        out.as_mut_ptr(),
        out.len(),
    );
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_q8_1_r4_packed_ptr(
    ty: GgmlType,
    r4_ptr: *const u8,
    k_cols: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8_1,
    m: usize,
    out: *mut f32,
    out_stride: usize,
) {
    assert_eq!(r0 % 4, 0);
    assert_eq!(r1 % 4, 0);
    assert!(m >= 1 && m <= MAX_PACKED_M);

    #[cfg(target_arch = "x86_64")]
    if has_cascadelake_vnni() {
        // SAFETY: AVX-512 F/BW/VL/DQ/VNNI/F16C verified at runtime; pointers valid for r0..r1 and m.
        unsafe {
            match ty {
                GgmlType::IQ4_NL => {
                    assert_eq!(k_cols % (QK4_NL * 2), 0);
                    let nb_pair = k_cols / (QK4_NL * 2);
                    avx512::dispatch_iq4_nl_r4_vnni(
                        r4_ptr as *const BlockIq4NlR4,
                        nb_pair,
                        r0,
                        r1,
                        y_packed,
                        m,
                        out,
                        out_stride,
                    );
                    return;
                }
                GgmlType::Q2_0 => {
                    assert_eq!(k_cols % QK2_0, 0);
                    let nb = k_cols / QK2_0;
                    avx512::dispatch_q2_0_r4_vnni(
                        r4_ptr as *const BlockQ20R4,
                        nb,
                        r0,
                        r1,
                        y_packed,
                        m,
                        out,
                        out_stride,
                    );
                    return;
                }
                _ => {}
            }
        }
    }

    match ty {
        GgmlType::IQ4_NL => {
            assert_eq!(k_cols % (QK4_NL * 2), 0);
            let nb_pair = k_cols / (QK4_NL * 2);
            matmul_iq4_nl_r4_scalar(r4_ptr as *const BlockIq4NlR4, nb_pair, r0, r1, y_packed, m, out, out_stride);
        }
        GgmlType::Q2_0 => {
            assert_eq!(k_cols % QK2_0, 0);
            let nb = k_cols / QK2_0;
            matmul_q2_0_r4_scalar(r4_ptr as *const BlockQ20R4, nb, r0, r1, y_packed, m, out, out_stride);
        }
        other => panic!("matmul_q8_1_r4 unsupported type {other:?}"),
    }
}

