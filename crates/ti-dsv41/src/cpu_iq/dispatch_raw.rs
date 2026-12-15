#[cfg(target_arch = "x86_64")]
use std::sync::OnceLock;
use ti_format::gguf::GgmlType;
use crate::quants::{
    dot_iq1_m_q8_k_scalar, dot_iq2_s_q8_k_scalar, dot_iq2_xs_q8_k_scalar, dot_iq2_xxs_q8_k_scalar,
    dot_iq3_s_q8_k_scalar, dot_iq3_xxs_q8_k_scalar, dot_mxfp4_q8_k_scalar, dot_q3_k_q8_k_scalar,
    BlockQ8K, QK_K,
};
#[cfg(target_arch = "x86_64")]
use super::avx512;
use super::repack_r4::{r4_supported, R4QuantType};
use super::{has_cascadelake_vnni, MAX_PACKED_M};

#[inline]
pub fn active_isa_label_for(cfg: &crate::config::Dsv41RuntimeConfig) -> &'static str {
    let r4 = cfg.cpu_r4;
    let nolut = cfg.r4_iq1m_nolut;
    if has_cascadelake_vnni() {
        #[cfg(target_arch = "x86_64")]
        if resolve_vpgather(cfg.cpu_gather) {
            return match (r4, nolut) {
                (true, true) => "avx512bw+vnni+vpgather+r4-nolut (0 VBMI)",
                (true, false) => "avx512bw+vnni+vpgather+r4 (0 VBMI)",
                (false, _) => "avx512bw+vnni+vpgather (0 VBMI)",
            };
        }
        match (r4, nolut) {
            (true, true) => "avx512bw+vnni+r4-nolut (0 VBMI)",
            (true, false) => "avx512bw+vnni+r4 (0 VBMI)",
            (false, _) => "avx512bw+vnni (0 VBMI)",
        }
    } else if r4 {
        if nolut {
            "scalar-portable+r4-nolut"
        } else {
            "scalar-portable+r4"
        }
    } else {
        "scalar-portable"
    }
}

#[inline]
pub fn active_isa_label() -> &'static str {
    active_isa_label_for(&crate::config::Dsv41RuntimeConfig::from_env_or_default())
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn hw_vpgather_faster() -> bool {
    static HW_GATHER: OnceLock<bool> = OnceLock::new();
    *HW_GATHER.get_or_init(|| {
        if !has_cascadelake_vnni() {
            return false;
        }
        // SAFETY: has_cascadelake_vnni() verified AVX-512 BW+VNNI+F16C+BMI2 support.
        unsafe { avx512::probe_vpgather_faster() }
    })
}

#[inline]
pub fn resolve_vpgather(cpu_gather: Option<bool>) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        cpu_gather.unwrap_or_else(hw_vpgather_faster)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = cpu_gather;
        false
    }
}

#[inline]
pub fn dot_row_mt(
    ty: GgmlType,
    raw_row: &[u8],
    y_rows: &[&[BlockQ8K]],
    out: &mut [f32],
) {
    debug_assert_eq!(y_rows.len(), out.len());
    let Some(r4_ty) = R4QuantType::from_ggml(ty) else {
        assert!(
            r4_supported(ty),
            "unsupported routed expert quant type {ty:?}"
        );
        return;
    };
    #[cfg(target_arch = "x86_64")]
    if has_cascadelake_vnni() {
        // SAFETY: has_cascadelake_vnni() verified AVX-512 BW+VNNI+F16C+BMI2 support for dot kernels.
        unsafe {
            match (r4_ty, y_rows.len()) {
                (R4QuantType::Iq2Xxs, 1) => {
                    out[0] = avx512::dot_iq2_xxs_m1(raw_row, y_rows[0]);
                    return;
                }
                (R4QuantType::Iq2Xxs, _) => {
                    avx512::dot_iq2_xxs_mt(raw_row, y_rows, out);
                    return;
                }
                (R4QuantType::Iq2Xs, 1) => {
                    out[0] = avx512::dot_iq2_xs_m1(raw_row, y_rows[0]);
                    return;
                }
                (R4QuantType::Iq2Xs, _) => {
                    avx512::dot_iq2_xs_mt(raw_row, y_rows, out);
                    return;
                }
                (R4QuantType::Iq2S, 1) => {
                    out[0] = avx512::dot_iq2_s_m1(raw_row, y_rows[0]);
                    return;
                }
                (R4QuantType::Iq2S, _) => {
                    avx512::dot_iq2_s_mt(raw_row, y_rows, out);
                    return;
                }
                (R4QuantType::Iq3Xxs, 1) => {
                    out[0] = avx512::dot_iq3_xxs_m1(raw_row, y_rows[0]);
                    return;
                }
                (R4QuantType::Iq3Xxs, _) => {
                    avx512::dot_iq3_xxs_mt(raw_row, y_rows, out);
                    return;
                }
                (R4QuantType::Iq1M, 1) => {
                    out[0] = avx512::dot_iq1_m_m1(raw_row, y_rows[0]);
                    return;
                }
                (R4QuantType::Iq1M, _) => {
                    avx512::dot_iq1_m_mt(raw_row, y_rows, out);
                    return;
                }
                (R4QuantType::Iq3S, 1) => {
                    out[0] = avx512::dot_iq3_s_m1(raw_row, y_rows[0]);
                    return;
                }
                (R4QuantType::Iq3S, _) => {
                    avx512::dot_iq3_s_mt(raw_row, y_rows, out);
                    return;
                }
                (R4QuantType::Q3K, 1) => {
                    out[0] = avx512::dot_q3_k_m1(raw_row, y_rows[0]);
                    return;
                }
                (R4QuantType::Q3K, _) => {
                    avx512::dot_q3_k_mt(raw_row, y_rows, out);
                    return;
                }
                (R4QuantType::Mxfp4, 1) => {
                    out[0] = avx512::dot_mxfp4_m1(raw_row, y_rows[0]);
                    return;
                }
                (R4QuantType::Mxfp4, _) => {
                    avx512::dot_mxfp4_mt(raw_row, y_rows, out);
                    return;
                }
            }
        }
    }

    for (m, &y) in y_rows.iter().enumerate() {
        out[m] = match r4_ty {
            R4QuantType::Iq2Xxs => dot_iq2_xxs_q8_k_scalar(raw_row, y),
            R4QuantType::Iq2Xs => dot_iq2_xs_q8_k_scalar(raw_row, y),
            R4QuantType::Iq2S => dot_iq2_s_q8_k_scalar(raw_row, y),
            R4QuantType::Iq3Xxs => dot_iq3_xxs_q8_k_scalar(raw_row, y),
            R4QuantType::Iq3S => dot_iq3_s_q8_k_scalar(raw_row, y),
            R4QuantType::Q3K => dot_q3_k_q8_k_scalar(raw_row, y),
            R4QuantType::Mxfp4 => dot_mxfp4_q8_k_scalar(raw_row, y),
            R4QuantType::Iq1M => dot_iq1_m_q8_k_scalar(raw_row, y),
        };
    }
}

// SAFETY: caller ensures mat_bytes covers row_end * row_bytes, y_rows matches nb, and out_ptr covers m * out_stride.
pub unsafe fn matmul_rows_mt_ptr(
    ty: GgmlType,
    mat_bytes: &[u8],
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    y_rows: &[&[BlockQ8K]],
    out_ptr: *mut f32,
    out_stride: usize,
) {
    // SAFETY: caller upholds mat_bytes, y_rows, and out_ptr bounds for matmul_rows_mt_ptr_cfg.
    unsafe {
        matmul_rows_mt_ptr_cfg(
            ty,
            mat_bytes,
            row_bytes,
            row_start,
            row_end,
            y_rows,
            out_ptr,
            out_stride,
            resolve_vpgather(None),
        );
    }
}

#[allow(clippy::too_many_arguments)]
// SAFETY: caller ensures mat_bytes covers row_end * row_bytes, y_rows matches nb, and out_ptr covers m * out_stride.
pub(crate) unsafe fn matmul_rows_mt_ptr_cfg(
    ty: GgmlType,
    mat_bytes: &[u8],
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    y_rows: &[&[BlockQ8K]],
    out_ptr: *mut f32,
    out_stride: usize,
    use_gather: bool,
) {
    let m = y_rows.len();
    assert!(m >= 1 && m <= 32);
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_gather;
    #[cfg(target_arch = "x86_64")]
    if has_cascadelake_vnni() {
        let g = use_gather;
        // SAFETY: has_cascadelake_vnni verified AVX-512 VNNI support and caller upholds mat_bytes/y_rows/out_ptr bounds.
        unsafe {
            match (ty, g) {
                (GgmlType::IQ1_M, true) if m == 1 => {
                    avx512::matmul_iq1_m_m1_2rows::<true>(mat_bytes, row_bytes, row_start, row_end, y_rows[0], out_ptr.add(row_start));
                    return;
                }
                (GgmlType::IQ1_M, false) if m == 1 => {
                    avx512::matmul_iq1_m_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, y_rows[0], out_ptr.add(row_start));
                    return;
                }
                (GgmlType::IQ1_M, _) => {
                    avx512::matmul_iq1_m_mt(mat_bytes, row_bytes, row_start, row_end, y_rows, out_ptr, out_stride);
                    return;
                }
                (GgmlType::IQ2_XXS, true) if m == 1 => {
                    avx512::matmul_iq2_xxs_m1_2rows::<true>(mat_bytes, row_bytes, row_start, row_end, y_rows[0], out_ptr.add(row_start));
                    return;
                }
                (GgmlType::IQ2_XXS, false) if m == 1 => {
                    avx512::matmul_iq2_xxs_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, y_rows[0], out_ptr.add(row_start));
                    return;
                }
                (GgmlType::IQ2_XXS, _) => {
                    avx512::matmul_iq2_xxs_mt(mat_bytes, row_bytes, row_start, row_end, y_rows, out_ptr, out_stride);
                    return;
                }
                (GgmlType::IQ2_XS, true) if m == 1 => {
                    avx512::matmul_iq2_xs_m1_2rows::<true>(mat_bytes, row_bytes, row_start, row_end, y_rows[0], out_ptr.add(row_start));
                    return;
                }
                (GgmlType::IQ2_XS, false) if m == 1 => {
                    avx512::matmul_iq2_xs_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, y_rows[0], out_ptr.add(row_start));
                    return;
                }
                (GgmlType::IQ2_XS, _) => {
                    avx512::matmul_iq2_xs_mt(mat_bytes, row_bytes, row_start, row_end, y_rows, out_ptr, out_stride);
                    return;
                }
                (GgmlType::IQ2_S, true) if m == 1 => {
                    avx512::matmul_iq2_s_m1_2rows::<true>(mat_bytes, row_bytes, row_start, row_end, y_rows[0], out_ptr.add(row_start));
                    return;
                }
                (GgmlType::IQ2_S, false) if m == 1 => {
                    avx512::matmul_iq2_s_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, y_rows[0], out_ptr.add(row_start));
                    return;
                }
                (GgmlType::IQ2_S, _) => {
                    avx512::matmul_iq2_s_mt(mat_bytes, row_bytes, row_start, row_end, y_rows, out_ptr, out_stride);
                    return;
                }
                (GgmlType::IQ3_XXS, true) if m == 1 => {
                    avx512::matmul_iq3_xxs_m1_2rows::<true>(mat_bytes, row_bytes, row_start, row_end, y_rows[0], out_ptr.add(row_start));
                    return;
                }
                (GgmlType::IQ3_XXS, false) if m == 1 => {
                    avx512::matmul_iq3_xxs_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, y_rows[0], out_ptr.add(row_start));
                    return;
                }
                (GgmlType::IQ3_XXS, _) => {
                    avx512::matmul_iq3_xxs_mt(mat_bytes, row_bytes, row_start, row_end, y_rows, out_ptr, out_stride);
                    return;
                }
                (GgmlType::IQ3_S, true) if m == 1 => {
                    avx512::matmul_iq3_s_m1_2rows::<true>(mat_bytes, row_bytes, row_start, row_end, y_rows[0], out_ptr.add(row_start));
                    return;
                }
                (GgmlType::IQ3_S, false) if m == 1 => {
                    avx512::matmul_iq3_s_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, y_rows[0], out_ptr.add(row_start));
                    return;
                }
                (GgmlType::IQ3_S, _) => {
                    avx512::matmul_iq3_s_mt(mat_bytes, row_bytes, row_start, row_end, y_rows, out_ptr, out_stride);
                    return;
                }
                (GgmlType::Q3_K, _) if m == 1 => {
                    avx512::matmul_q3_k_m1_2rows(mat_bytes, row_bytes, row_start, row_end, y_rows[0], out_ptr.add(row_start));
                    return;
                }
                (GgmlType::Q3_K, _) => {
                    avx512::matmul_q3_k_mt(mat_bytes, row_bytes, row_start, row_end, y_rows, out_ptr, out_stride);
                    return;
                }
                (GgmlType::MXFP4, _) if m == 1 => {
                    avx512::matmul_mxfp4_m1_2rows(mat_bytes, row_bytes, row_start, row_end, y_rows[0], out_ptr.add(row_start));
                    return;
                }
                (GgmlType::MXFP4, _) => {
                    avx512::matmul_mxfp4_mt(mat_bytes, row_bytes, row_start, row_end, y_rows, out_ptr, out_stride);
                    return;
                }
                _ => {}
            }
        }
    }

    let mut tmp = [0.0f32; 32];
    for r in row_start..row_end {
        let raw_row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
        dot_row_mt(ty, raw_row, y_rows, &mut tmp[..m]);
        for tok in 0..m {
            // SAFETY: caller ensures out_ptr covers m * out_stride elements with r < out_stride.
            unsafe {
                *out_ptr.add(tok * out_stride + r) = tmp[tok];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
// SAFETY: caller ensures mat_bytes, packed (nb * m), and out_ptr (m * out_stride) are valid and unaliased.
pub unsafe fn matmul_rows_packed_ptr(
    ty: GgmlType,
    mat_bytes: &[u8],
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    packed: *const BlockQ8K,
    nb: usize,
    m: usize,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    // SAFETY: caller upholds mat_bytes, packed, and out_ptr validity for matmul_rows_packed_core.
    unsafe {
        matmul_rows_packed_core(
            ty,
            mat_bytes,
            row_bytes,
            row_start,
            row_end,
            packed,
            nb,
            m,
            out_ptr,
            out_stride,
            0,
            resolve_vpgather(None),
        );
    }
}

#[allow(clippy::too_many_arguments)]
// SAFETY: caller ensures mat_bytes, packed (nb * m), and out_ptr (m * out_stride) are valid and unaliased.
pub(crate) unsafe fn matmul_rows_packed_ptr_cfg(
    ty: GgmlType,
    mat_bytes: &[u8],
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    packed: *const BlockQ8K,
    nb: usize,
    m: usize,
    out_ptr: *mut f32,
    out_stride: usize,
    use_gather: bool,
) {
    // SAFETY: caller upholds mat_bytes, packed, and out_ptr validity for matmul_rows_packed_core.
    unsafe {
        matmul_rows_packed_core(
            ty,
            mat_bytes,
            row_bytes,
            row_start,
            row_end,
            packed,
            nb,
            m,
            out_ptr,
            out_stride,
            0,
            use_gather,
        );
    }
}

#[allow(clippy::too_many_arguments)]
// SAFETY: caller ensures mat_bytes, packed (nb * m), and tiled out_ptr are valid and unaliased.
pub unsafe fn matmul_rows_packed_tile_ptr(
    ty: GgmlType,
    mat_bytes: &[u8],
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    packed: *const BlockQ8K,
    nb: usize,
    m: usize,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    // SAFETY: caller upholds mat_bytes, packed, and tiled out_ptr validity for matmul_rows_packed_core.
    unsafe {
        matmul_rows_packed_core(
            ty,
            mat_bytes,
            row_bytes,
            row_start,
            row_end,
            packed,
            nb,
            m,
            out_ptr,
            out_stride,
            row_start,
            resolve_vpgather(None),
        );
    }
}

#[allow(clippy::too_many_arguments)]
// SAFETY: caller ensures mat_bytes, packed (nb * m), and tiled out_ptr are valid and unaliased.
pub(crate) unsafe fn matmul_rows_packed_tile_ptr_cfg(
    ty: GgmlType,
    mat_bytes: &[u8],
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    packed: *const BlockQ8K,
    nb: usize,
    m: usize,
    out_ptr: *mut f32,
    out_stride: usize,
    use_gather: bool,
) {
    // SAFETY: caller upholds mat_bytes, packed, and tiled out_ptr validity for matmul_rows_packed_core.
    unsafe {
        matmul_rows_packed_core(
            ty,
            mat_bytes,
            row_bytes,
            row_start,
            row_end,
            packed,
            nb,
            m,
            out_ptr,
            out_stride,
            row_start,
            use_gather,
        );
    }
}

#[allow(clippy::too_many_arguments)]
// SAFETY: caller ensures mat_bytes, packed, and out_ptr cover the requested row_start..row_end and m tokens.
unsafe fn matmul_rows_packed_core(
    ty: GgmlType,
    mat_bytes: &[u8],
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    packed: *const BlockQ8K,
    nb: usize,
    m: usize,
    out_ptr: *mut f32,
    out_stride: usize,
    out_row_base: usize,
    use_gather: bool,
) {
    assert!(m >= 1 && m <= MAX_PACKED_M);
    if row_start >= row_end {
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_gather;
    #[cfg(target_arch = "x86_64")]
    if has_cascadelake_vnni() {
        let g = use_gather;
        // SAFETY: has_cascadelake_vnni verified AVX-512 VNNI support and caller upholds mat_bytes/packed/out_ptr bounds.
        unsafe {
            match (ty, g) {
                (GgmlType::IQ1_M, true) if m == 1 => {
                    let y0 = core::slice::from_raw_parts(packed, nb);
                    avx512::matmul_iq1_m_m1_2rows::<true>(mat_bytes, row_bytes, row_start, row_end, y0, out_ptr.add(row_start - out_row_base));
                    return;
                }
                (GgmlType::IQ1_M, false) if m == 1 => {
                    let y0 = core::slice::from_raw_parts(packed, nb);
                    avx512::matmul_iq1_m_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, y0, out_ptr.add(row_start - out_row_base));
                    return;
                }
                (GgmlType::IQ1_M, true) => {
                    match m {
                        2 => avx512::matmul_iq1_m_raw_mt::<2, true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        3 => avx512::matmul_iq1_m_raw_mt::<3, true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        4 => avx512::matmul_iq1_m_raw_mt::<4, true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        5 => avx512::matmul_iq1_m_raw_mt::<5, true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        6 => avx512::matmul_iq1_m_raw_mt::<6, true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        _ => avx512::matmul_iq1_m_packed_impl::<true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, m, out_ptr, out_stride, out_row_base),
                    }
                    return;
                }
                (GgmlType::IQ1_M, false) => {
                    match m {
                        2 => avx512::matmul_iq1_m_raw_mt::<2, false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        3 => avx512::matmul_iq1_m_raw_mt::<3, false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        4 => avx512::matmul_iq1_m_raw_mt::<4, false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        5 => avx512::matmul_iq1_m_raw_mt::<5, false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        6 => avx512::matmul_iq1_m_raw_mt::<6, false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        _ => avx512::matmul_iq1_m_packed_impl::<false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, m, out_ptr, out_stride, out_row_base),
                    }
                    return;
                }
                (GgmlType::IQ2_XXS, true) if m == 1 => {
                    let y0 = core::slice::from_raw_parts(packed, nb);
                    avx512::matmul_iq2_xxs_m1_2rows::<true>(mat_bytes, row_bytes, row_start, row_end, y0, out_ptr.add(row_start - out_row_base));
                    return;
                }
                (GgmlType::IQ2_XXS, false) if m == 1 => {
                    let y0 = core::slice::from_raw_parts(packed, nb);
                    avx512::matmul_iq2_xxs_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, y0, out_ptr.add(row_start - out_row_base));
                    return;
                }
                (GgmlType::IQ2_XXS, true) => {
                    match m {
                        2 => avx512::matmul_iq2_xxs_raw_mt::<2, true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        3 => avx512::matmul_iq2_xxs_raw_mt::<3, true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        4 => avx512::matmul_iq2_xxs_raw_mt::<4, true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        5 => avx512::matmul_iq2_xxs_raw_mt::<5, true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        6 => avx512::matmul_iq2_xxs_raw_mt::<6, true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        _ => avx512::matmul_iq2_xxs_packed_impl::<true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, m, out_ptr, out_stride, out_row_base),
                    }
                    return;
                }
                (GgmlType::IQ2_XXS, false) => {
                    match m {
                        2 => avx512::matmul_iq2_xxs_raw_mt::<2, false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        3 => avx512::matmul_iq2_xxs_raw_mt::<3, false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        4 => avx512::matmul_iq2_xxs_raw_mt::<4, false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        5 => avx512::matmul_iq2_xxs_raw_mt::<5, false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        6 => avx512::matmul_iq2_xxs_raw_mt::<6, false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        _ => avx512::matmul_iq2_xxs_packed_impl::<false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, m, out_ptr, out_stride, out_row_base),
                    }
                    return;
                }
                (GgmlType::IQ2_XS, true) if m == 1 => {
                    let y0 = core::slice::from_raw_parts(packed, nb);
                    avx512::matmul_iq2_xs_m1_2rows::<true>(mat_bytes, row_bytes, row_start, row_end, y0, out_ptr.add(row_start - out_row_base));
                    return;
                }
                (GgmlType::IQ2_XS, false) if m == 1 => {
                    let y0 = core::slice::from_raw_parts(packed, nb);
                    avx512::matmul_iq2_xs_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, y0, out_ptr.add(row_start - out_row_base));
                    return;
                }
                (GgmlType::IQ2_XS, true) => {
                    match m {
                        2 => avx512::matmul_iq2_xs_raw_mt::<2, true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        3 => avx512::matmul_iq2_xs_raw_mt::<3, true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        4 => avx512::matmul_iq2_xs_raw_mt::<4, true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        5 => avx512::matmul_iq2_xs_raw_mt::<5, true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        6 => avx512::matmul_iq2_xs_raw_mt::<6, true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        _ => avx512::matmul_iq2_xs_packed_impl::<true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, m, out_ptr, out_stride, out_row_base),
                    }
                    return;
                }
                (GgmlType::IQ2_XS, false) => {
                    match m {
                        2 => avx512::matmul_iq2_xs_raw_mt::<2, false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        3 => avx512::matmul_iq2_xs_raw_mt::<3, false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        4 => avx512::matmul_iq2_xs_raw_mt::<4, false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        5 => avx512::matmul_iq2_xs_raw_mt::<5, false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        6 => avx512::matmul_iq2_xs_raw_mt::<6, false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        _ => avx512::matmul_iq2_xs_packed_impl::<false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, m, out_ptr, out_stride, out_row_base),
                    }
                    return;
                }
                (GgmlType::IQ2_S, true) if m == 1 => {
                    let y0 = core::slice::from_raw_parts(packed, nb);
                    avx512::matmul_iq2_s_m1_2rows::<true>(mat_bytes, row_bytes, row_start, row_end, y0, out_ptr.add(row_start - out_row_base));
                    return;
                }
                (GgmlType::IQ2_S, false) if m == 1 => {
                    let y0 = core::slice::from_raw_parts(packed, nb);
                    avx512::matmul_iq2_s_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, y0, out_ptr.add(row_start - out_row_base));
                    return;
                }
                (GgmlType::IQ2_S, true) => {
                    match m {
                        2 => avx512::matmul_iq2_s_raw_mt::<2, true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        3 => avx512::matmul_iq2_s_raw_mt::<3, true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        4 => avx512::matmul_iq2_s_raw_mt::<4, true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        5 => avx512::matmul_iq2_s_raw_mt::<5, true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        6 => avx512::matmul_iq2_s_raw_mt::<6, true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        _ => avx512::matmul_iq2_s_packed_impl::<true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, m, out_ptr, out_stride, out_row_base),
                    }
                    return;
                }
                (GgmlType::IQ2_S, false) => {
                    match m {
                        2 => avx512::matmul_iq2_s_raw_mt::<2, false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        3 => avx512::matmul_iq2_s_raw_mt::<3, false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        4 => avx512::matmul_iq2_s_raw_mt::<4, false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        5 => avx512::matmul_iq2_s_raw_mt::<5, false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        6 => avx512::matmul_iq2_s_raw_mt::<6, false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        _ => avx512::matmul_iq2_s_packed_impl::<false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, m, out_ptr, out_stride, out_row_base),
                    }
                    return;
                }
                (GgmlType::IQ3_XXS, true) if m == 1 => {
                    let y0 = core::slice::from_raw_parts(packed, nb);
                    avx512::matmul_iq3_xxs_m1_2rows::<true>(mat_bytes, row_bytes, row_start, row_end, y0, out_ptr.add(row_start - out_row_base));
                    return;
                }
                (GgmlType::IQ3_XXS, false) if m == 1 => {
                    let y0 = core::slice::from_raw_parts(packed, nb);
                    avx512::matmul_iq3_xxs_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, y0, out_ptr.add(row_start - out_row_base));
                    return;
                }
                (GgmlType::IQ3_XXS, true) => {
                    match m {
                        2 => avx512::matmul_iq3_xxs_raw_mt::<2, true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        3 => avx512::matmul_iq3_xxs_raw_mt::<3, true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        4 => avx512::matmul_iq3_xxs_raw_mt::<4, true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        5 => avx512::matmul_iq3_xxs_raw_mt::<5, true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        6 => avx512::matmul_iq3_xxs_raw_mt::<6, true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        _ => avx512::matmul_iq3_xxs_packed_impl::<true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, m, out_ptr, out_stride, out_row_base),
                    }
                    return;
                }
                (GgmlType::IQ3_XXS, false) => {
                    match m {
                        2 => avx512::matmul_iq3_xxs_raw_mt::<2, false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        3 => avx512::matmul_iq3_xxs_raw_mt::<3, false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        4 => avx512::matmul_iq3_xxs_raw_mt::<4, false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        5 => avx512::matmul_iq3_xxs_raw_mt::<5, false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        6 => avx512::matmul_iq3_xxs_raw_mt::<6, false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, out_ptr, out_stride, out_row_base),
                        _ => avx512::matmul_iq3_xxs_packed_impl::<false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, m, out_ptr, out_stride, out_row_base),
                    }
                    return;
                }
                (GgmlType::IQ3_S, true) if m == 1 => {
                    let y0 = core::slice::from_raw_parts(packed, nb);
                    avx512::matmul_iq3_s_m1_2rows::<true>(mat_bytes, row_bytes, row_start, row_end, y0, out_ptr.add(row_start - out_row_base));
                    return;
                }
                (GgmlType::IQ3_S, false) if m == 1 => {
                    let y0 = core::slice::from_raw_parts(packed, nb);
                    avx512::matmul_iq3_s_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, y0, out_ptr.add(row_start - out_row_base));
                    return;
                }
                (GgmlType::IQ3_S, true) => {
                    avx512::matmul_iq3_s_packed_impl::<true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, m, out_ptr, out_stride, out_row_base);
                    return;
                }
                (GgmlType::IQ3_S, false) => {
                    avx512::matmul_iq3_s_packed_impl::<false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, m, out_ptr, out_stride, out_row_base);
                    return;
                }
                (GgmlType::Q3_K, _) if m == 1 => {
                    let y0 = core::slice::from_raw_parts(packed, nb);
                    avx512::matmul_q3_k_m1_2rows(mat_bytes, row_bytes, row_start, row_end, y0, out_ptr.add(row_start - out_row_base));
                    return;
                }
                (GgmlType::Q3_K, _) => {
                    avx512::matmul_q3_k_packed_impl(mat_bytes, row_bytes, row_start, row_end, packed, nb, m, out_ptr, out_stride, out_row_base);
                    return;
                }
                (GgmlType::MXFP4, _) if m == 1 => {
                    let y0 = core::slice::from_raw_parts(packed, nb);
                    avx512::matmul_mxfp4_m1_2rows(mat_bytes, row_bytes, row_start, row_end, y0, out_ptr.add(row_start - out_row_base));
                    return;
                }
                (GgmlType::MXFP4, _) => {
                    avx512::matmul_mxfp4_packed_impl(mat_bytes, row_bytes, row_start, row_end, packed, nb, m, out_ptr, out_stride, out_row_base);
                    return;
                }
                _ => {}
            }
        }
    }

    let mut unpacked = vec![BlockQ8K::default(); m * nb];
    for t in 0..m {
        for i in 0..nb {
            // SAFETY: caller ensures packed holds nb * m readable BlockQ8K elements.
            unpacked[t * nb + i] = unsafe { *packed.add(i * m + t) };
        }
    }
    let y_refs: Vec<&[BlockQ8K]> = (0..m).map(|t| &unpacked[t * nb..(t + 1) * nb]).collect();
    let mut tmp = [0.0f32; MAX_PACKED_M];
    for r in row_start..row_end {
        let raw_row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
        dot_row_mt(ty, raw_row, &y_refs, &mut tmp[..m]);
        let ro = r - out_row_base;
        for tok in 0..m {
            // SAFETY: caller ensures out_ptr covers m * out_stride elements with ro < out_stride.
            unsafe {
                *out_ptr.add(tok * out_stride + ro) = tmp[tok];
            }
        }
    }
}

// SAFETY: caller ensures dst and src are valid for n f32 elements and do not alias mutably.
pub unsafe fn scale_copy_f32(dst: *mut f32, src: *const f32, w: f32, n: usize) {
    #[cfg(target_arch = "x86_64")]
    if n >= 16 && has_cascadelake_vnni() {
        // SAFETY: has_cascadelake_vnni verified AVX-512F and caller ensures dst/src cover n non-aliasing f32s.
        unsafe {
            avx512::scale_copy_f32_avx512(dst, src, w, n);
        }
        return;
    }
    for i in 0..n {
        // SAFETY: caller ensures dst and src are valid for n f32 elements.
        unsafe {
            *dst.add(i) = w * *src.add(i);
        }
    }
}

// SAFETY: caller ensures dst and src are valid for n f32 elements and do not alias mutably.
pub unsafe fn fmadd_scaled_f32(dst: *mut f32, src: *const f32, w: f32, n: usize) {
    #[cfg(target_arch = "x86_64")]
    if n >= 16 && has_cascadelake_vnni() {
        // SAFETY: has_cascadelake_vnni verified AVX-512F+FMA and caller ensures dst/src cover n non-aliasing f32s.
        unsafe {
            avx512::fmadd_scaled_f32_avx512(dst, src, w, n);
        }
        return;
    }
    for i in 0..n {
        // SAFETY: caller ensures dst and src are valid for n f32 elements.
        unsafe {
            let p = dst.add(i);
            *p = w.mul_add(*src.add(i), *p);
        }
    }
}

#[inline]
pub fn swiglu_clamp_inplace(gate: &mut [f32], up: &[f32], clamp: f32) {
    debug_assert_eq!(gate.len(), up.len());
    let n = gate.len().min(up.len());
    #[cfg(target_arch = "x86_64")]
    if n >= 16 && has_cascadelake_vnni() {
        // SAFETY: has_cascadelake_vnni() verified AVX-512F and slices cover n elements.
        unsafe {
            avx512::swiglu_clamp_inplace_avx512(gate.as_mut_ptr(), up.as_ptr(), n, clamp);
        }
        return;
    }
    for i in 0..n {
        let g = gate[i];
        let silu = (g / (1.0f32 + (-g).exp())).min(clamp);
        let u = up[i].clamp(-clamp, clamp);
        gate[i] = silu * u;
    }
}

#[inline]
pub fn matmul_rows_m1_slice(
    ty: GgmlType,
    mat_bytes: &[u8],
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    y: &[BlockQ8K],
    out: &mut [f32],
) {
    matmul_rows_m1_slice_cfg(
        ty,
        mat_bytes,
        row_bytes,
        row_start,
        row_end,
        y,
        out,
        resolve_vpgather(None),
    );
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_rows_m1_slice_cfg(
    ty: GgmlType,
    mat_bytes: &[u8],
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    y: &[BlockQ8K],
    out: &mut [f32],
    use_gather: bool,
) {
    debug_assert_eq!(out.len(), row_end - row_start);
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_gather;
    #[cfg(target_arch = "x86_64")]
    if has_cascadelake_vnni() {
        let g = use_gather;
        // SAFETY: has_cascadelake_vnni() verified AVX-512 BW+VNNI and out slice spans row_end - row_start.
        unsafe {
            match (ty, g) {
                (GgmlType::IQ1_M, true) => {
                    avx512::matmul_iq1_m_m1_2rows::<true>(mat_bytes, row_bytes, row_start, row_end, y, out.as_mut_ptr());
                    return;
                }
                (GgmlType::IQ1_M, false) => {
                    avx512::matmul_iq1_m_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, y, out.as_mut_ptr());
                    return;
                }
                (GgmlType::IQ2_XXS, true) => {
                    avx512::matmul_iq2_xxs_m1_2rows::<true>(mat_bytes, row_bytes, row_start, row_end, y, out.as_mut_ptr());
                    return;
                }
                (GgmlType::IQ2_XXS, false) => {
                    avx512::matmul_iq2_xxs_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, y, out.as_mut_ptr());
                    return;
                }
                (GgmlType::IQ2_XS, true) => {
                    avx512::matmul_iq2_xs_m1_2rows::<true>(mat_bytes, row_bytes, row_start, row_end, y, out.as_mut_ptr());
                    return;
                }
                (GgmlType::IQ2_XS, false) => {
                    avx512::matmul_iq2_xs_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, y, out.as_mut_ptr());
                    return;
                }
                (GgmlType::IQ2_S, true) => {
                    avx512::matmul_iq2_s_m1_2rows::<true>(mat_bytes, row_bytes, row_start, row_end, y, out.as_mut_ptr());
                    return;
                }
                (GgmlType::IQ2_S, false) => {
                    avx512::matmul_iq2_s_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, y, out.as_mut_ptr());
                    return;
                }
                (GgmlType::IQ3_XXS, true) => {
                    avx512::matmul_iq3_xxs_m1_2rows::<true>(mat_bytes, row_bytes, row_start, row_end, y, out.as_mut_ptr());
                    return;
                }
                (GgmlType::IQ3_XXS, false) => {
                    avx512::matmul_iq3_xxs_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, y, out.as_mut_ptr());
                    return;
                }
                (GgmlType::IQ3_S, true) => {
                    avx512::matmul_iq3_s_m1_2rows::<true>(mat_bytes, row_bytes, row_start, row_end, y, out.as_mut_ptr());
                    return;
                }
                (GgmlType::IQ3_S, false) => {
                    avx512::matmul_iq3_s_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, y, out.as_mut_ptr());
                    return;
                }
                (GgmlType::Q3_K, _) => {
                    avx512::matmul_q3_k_m1_2rows(mat_bytes, row_bytes, row_start, row_end, y, out.as_mut_ptr());
                    return;
                }
                (GgmlType::MXFP4, _) => {
                    avx512::matmul_mxfp4_m1_2rows(mat_bytes, row_bytes, row_start, row_end, y, out.as_mut_ptr());
                    return;
                }
                _ => {}
            }
        }
    }
    let y_rows = [y];
    let mut tmp = [0.0f32; 1];
    for (k, r) in (row_start..row_end).enumerate() {
        let raw_row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
        dot_row_mt(ty, raw_row, &y_rows, &mut tmp);
        out[k] = tmp[0];
    }
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_rows_mt(
    ty: GgmlType,
    mat_bytes: &[u8],
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    y_rows: &[&[BlockQ8K]],
    out: &mut [f32],
    out_stride: usize,
) {
    assert!(row_start <= row_end);
    let m = y_rows.len();
    if row_start == row_end || m == 0 {
        return;
    }
    assert!(m <= 32);
    assert!(mat_bytes.len() >= row_end.checked_mul(row_bytes).expect("mat size overflow"));
    let nb = y_rows[0].len();
    assert!(row_bytes >= ty.nbytes(nb * QK_K).expect("unsupported quant type"));
    assert!(y_rows.iter().all(|y| y.len() == nb));
    assert!(out.len() >= (m - 1).checked_mul(out_stride).and_then(|v| v.checked_add(row_end)).expect("out len overflow"));
    // SAFETY: All matrix, activation, and output slice bounds are asserted above.
    unsafe {
        matmul_rows_mt_ptr(
            ty,
            mat_bytes,
            row_bytes,
            row_start,
            row_end,
            y_rows,
            out.as_mut_ptr(),
            out_stride,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_rows_packed(
    ty: GgmlType,
    mat: &[u8],
    row_bytes: usize,
    r0: usize,
    r1: usize,
    packed: &[BlockQ8K],
    nb: usize,
    m: usize,
    out: &mut [f32],
    out_stride: usize,
) {
    assert!(r0 <= r1);
    if r0 == r1 || m == 0 {
        return;
    }
    assert!(m <= MAX_PACKED_M);
    assert!(mat.len() >= r1.checked_mul(row_bytes).expect("mat size overflow"));
    assert!(row_bytes >= ty.nbytes(nb * QK_K).expect("unsupported quant type"));
    assert!(packed.len() >= nb.checked_mul(m).expect("packed len overflow"));
    assert!(out.len() >= (m - 1).checked_mul(out_stride).and_then(|v| v.checked_add(r1)).expect("out len overflow"));
    // SAFETY: All matrix, packed Q8_K, and output slice bounds are asserted above.
    unsafe {
        matmul_rows_packed_ptr(
            ty,
            mat,
            row_bytes,
            r0,
            r1,
            packed.as_ptr(),
            nb,
            m,
            out.as_mut_ptr(),
            out_stride,
        );
    }
}

pub fn avx512_parity_signs_u64(lo7: u64) -> Option<u64> {
    #[cfg(target_arch = "x86_64")]
    {
        Some(avx512::parity_signs_u64(lo7))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = lo7;
        None
    }
}

#[allow(clippy::too_many_arguments)]
pub fn avx512_raw_gather_vs_scalar(
    ty: GgmlType,
    mat: &[u8],
    row_bytes: usize,
    nrows: usize,
    y0: &[BlockQ8K],
    packed: &[BlockQ8K],
    nb: usize,
    m: usize,
) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    #[cfg(target_arch = "x86_64")]
    {
        if !has_cascadelake_vnni() {
            return None;
        }
        assert!(m >= 1 && m <= 32);
        assert!(mat.len() >= nrows.checked_mul(row_bytes).expect("mat len overflow"));
        assert!(row_bytes >= ty.nbytes(nb * QK_K).expect("unsupported quant type"));
        assert_eq!(y0.len(), nb);
        assert!(packed.len() >= nb.checked_mul(m).expect("packed len overflow"));
        let mut out_g1 = vec![0.0f32; nrows];
        let mut out_s1 = vec![0.0f32; nrows];
        let mut out_gp = vec![0.0f32; m * nrows];
        // SAFETY: Cascade Lake AVX-512 VNNI detected and all slice bounds are asserted above.
        unsafe {
            match ty {
                GgmlType::IQ2_XXS => {
                    avx512::matmul_iq2_xxs_m1_2rows::<true>(mat, row_bytes, 0, nrows, y0, out_g1.as_mut_ptr());
                    avx512::matmul_iq2_xxs_m1_2rows::<false>(mat, row_bytes, 0, nrows, y0, out_s1.as_mut_ptr());
                    avx512::matmul_iq2_xxs_packed_impl::<true>(mat, row_bytes, 0, nrows, packed.as_ptr(), nb, m, out_gp.as_mut_ptr(), nrows, 0);
                }
                GgmlType::IQ2_XS => {
                    avx512::matmul_iq2_xs_m1_2rows::<true>(mat, row_bytes, 0, nrows, y0, out_g1.as_mut_ptr());
                    avx512::matmul_iq2_xs_m1_2rows::<false>(mat, row_bytes, 0, nrows, y0, out_s1.as_mut_ptr());
                    avx512::matmul_iq2_xs_packed_impl::<true>(mat, row_bytes, 0, nrows, packed.as_ptr(), nb, m, out_gp.as_mut_ptr(), nrows, 0);
                }
                GgmlType::IQ2_S => {
                    avx512::matmul_iq2_s_m1_2rows::<true>(mat, row_bytes, 0, nrows, y0, out_g1.as_mut_ptr());
                    avx512::matmul_iq2_s_m1_2rows::<false>(mat, row_bytes, 0, nrows, y0, out_s1.as_mut_ptr());
                    avx512::matmul_iq2_s_packed_impl::<true>(mat, row_bytes, 0, nrows, packed.as_ptr(), nb, m, out_gp.as_mut_ptr(), nrows, 0);
                }
                GgmlType::IQ3_XXS => {
                    avx512::matmul_iq3_xxs_m1_2rows::<true>(mat, row_bytes, 0, nrows, y0, out_g1.as_mut_ptr());
                    avx512::matmul_iq3_xxs_m1_2rows::<false>(mat, row_bytes, 0, nrows, y0, out_s1.as_mut_ptr());
                    avx512::matmul_iq3_xxs_packed_impl::<true>(mat, row_bytes, 0, nrows, packed.as_ptr(), nb, m, out_gp.as_mut_ptr(), nrows, 0);
                }
                GgmlType::IQ1_M => {
                    avx512::matmul_iq1_m_m1_2rows::<true>(mat, row_bytes, 0, nrows, y0, out_g1.as_mut_ptr());
                    avx512::matmul_iq1_m_m1_2rows::<false>(mat, row_bytes, 0, nrows, y0, out_s1.as_mut_ptr());
                    avx512::matmul_iq1_m_packed_impl::<true>(mat, row_bytes, 0, nrows, packed.as_ptr(), nb, m, out_gp.as_mut_ptr(), nrows, 0);
                }
                GgmlType::IQ3_S => {
                    avx512::matmul_iq3_s_m1_2rows::<true>(mat, row_bytes, 0, nrows, y0, out_g1.as_mut_ptr());
                    avx512::matmul_iq3_s_m1_2rows::<false>(mat, row_bytes, 0, nrows, y0, out_s1.as_mut_ptr());
                    avx512::matmul_iq3_s_packed_impl::<true>(mat, row_bytes, 0, nrows, packed.as_ptr(), nb, m, out_gp.as_mut_ptr(), nrows, 0);
                }
                GgmlType::Q3_K => {
                    avx512::matmul_q3_k_m1_2rows(mat, row_bytes, 0, nrows, y0, out_g1.as_mut_ptr());
                    avx512::matmul_q3_k_m1_2rows(mat, row_bytes, 0, nrows, y0, out_s1.as_mut_ptr());
                    avx512::matmul_q3_k_packed_impl(mat, row_bytes, 0, nrows, packed.as_ptr(), nb, m, out_gp.as_mut_ptr(), nrows, 0);
                }
                GgmlType::MXFP4 => {
                    avx512::matmul_mxfp4_m1_2rows(mat, row_bytes, 0, nrows, y0, out_g1.as_mut_ptr());
                    avx512::matmul_mxfp4_m1_2rows(mat, row_bytes, 0, nrows, y0, out_s1.as_mut_ptr());
                    avx512::matmul_mxfp4_packed_impl(mat, row_bytes, 0, nrows, packed.as_ptr(), nb, m, out_gp.as_mut_ptr(), nrows, 0);
                }
                _ => return None,
            }
        }
        Some((out_g1, out_s1, out_gp))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (ty, mat, row_bytes, nrows, y0, packed, nb, m);
        None
    }
}
