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

pub use ti_moe::isa::has_cascadelake_vnni;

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
        // SAFETY: has_cascadelake_vnni() verified AVX-512 F/BW/VL/DQ/VNNI/FMA and caller guarantees slice/logits_out bounds.
        unsafe {
            avx512::router_q4_dot_q8_1_range_vnni(
                rq, rs, x_q8, n_embd, n_expert, n_tok, e0, e1, logits_out, stop,
            );
        }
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
            // SAFETY: Caller guarantees logits_out covers n_tok * n_expert entries with disjoint [e0..e1) columns.
            unsafe {
                *logits_out.add(t * n_expert + e) = sum;
            }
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

#[inline]
fn checked_row_bytes(ty: GgmlType, k_cols: usize) -> usize {
    let res = ty.nbytes(k_cols);
    assert!(
        res.is_ok(),
        "invalid row bytes for {ty:?} k_cols={k_cols}: {:?}",
        res.as_ref().err()
    );
    match res {
        Ok(v) => v,
        Err(_) => 0,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Q8kR4Type {
    Iq1M,
    Iq2Xxs,
    Iq2Xs,
    Iq2S,
    Iq3Xxs,
    Iq3S,
    Iq4Xs,
}

impl Q8kR4Type {
    #[inline]
    fn from_ggml(ty: GgmlType) -> Option<Self> {
        match ty {
            GgmlType::IQ1_M => Some(Self::Iq1M),
            GgmlType::IQ2_XXS => Some(Self::Iq2Xxs),
            GgmlType::IQ2_XS => Some(Self::Iq2Xs),
            GgmlType::IQ2_S => Some(Self::Iq2S),
            GgmlType::IQ3_XXS => Some(Self::Iq3Xxs),
            GgmlType::IQ3_S => Some(Self::Iq3S),
            GgmlType::IQ4_XS => Some(Self::Iq4Xs),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Q81R4Type {
    Iq4Nl,
    Q20,
}

impl Q81R4Type {
    #[inline]
    fn from_ggml(ty: GgmlType) -> Option<Self> {
        match ty {
            GgmlType::IQ4_NL => Some(Self::Iq4Nl),
            GgmlType::Q2_0 => Some(Self::Q20),
            _ => None,
        }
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
    let row_bytes = checked_row_bytes(ty, k_cols);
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
    let row_bytes = checked_row_bytes(ty, k_cols);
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
    let row_bytes = checked_row_bytes(ty, k_cols);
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
    let row_bytes = checked_row_bytes(ty, k_cols);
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

    let parsed = Q8kR4Type::from_ggml(ty);
    assert!(parsed.is_some(), "matmul_q8k_r4 unsupported type {ty:?}");
    let Some(q_ty) = parsed else {
        return;
    };
    match q_ty {
        Q8kR4Type::Iq1M => {
            matmul_iq1_m_r4_scalar(r4_ptr as *const BlockIq1MR4, nb, r0, r1, y_packed, m, out, out_stride)
        }
        Q8kR4Type::Iq2Xxs => {
            matmul_iq2_xxs_r4_scalar(r4_ptr as *const BlockIq2XxsR4, nb, r0, r1, y_packed, m, out, out_stride)
        }
        Q8kR4Type::Iq2Xs => {
            matmul_iq2_xs_r4_scalar(r4_ptr as *const BlockIq2XsR4, nb, r0, r1, y_packed, m, out, out_stride)
        }
        Q8kR4Type::Iq2S => {
            matmul_iq2_s_r4_scalar(r4_ptr as *const BlockIq2SR4, nb, r0, r1, y_packed, m, out, out_stride)
        }
        Q8kR4Type::Iq3Xxs => {
            matmul_iq3_xxs_r4_scalar(r4_ptr as *const BlockIq3XxsR4, nb, r0, r1, y_packed, m, out, out_stride)
        }
        Q8kR4Type::Iq3S => {
            matmul_iq3_s_r4_scalar(r4_ptr as *const BlockIq3SR4, nb, r0, r1, y_packed, m, out, out_stride)
        }
        Q8kR4Type::Iq4Xs => {
            matmul_iq4_xs_r4_scalar(r4_ptr as *const BlockIq4XsR4, nb, r0, r1, y_packed, m, out, out_stride)
        }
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

    let parsed = Q81R4Type::from_ggml(ty);
    assert!(parsed.is_some(), "matmul_q8_1_r4 unsupported type {ty:?}");
    let Some(q_ty) = parsed else {
        return;
    };
    match q_ty {
        Q81R4Type::Iq4Nl => {
            assert_eq!(k_cols % (QK4_NL * 2), 0);
            let nb_pair = k_cols / (QK4_NL * 2);
            matmul_iq4_nl_r4_scalar(r4_ptr as *const BlockIq4NlR4, nb_pair, r0, r1, y_packed, m, out, out_stride);
        }
        Q81R4Type::Q20 => {
            assert_eq!(k_cols % QK2_0, 0);
            let nb = k_cols / QK2_0;
            matmul_q2_0_r4_scalar(r4_ptr as *const BlockQ20R4, nb, r0, r1, y_packed, m, out, out_stride);
        }
    }
}

