use ti_format::gguf::GgmlType;
use crate::quants::BlockQ8K;
#[cfg(target_arch = "x86_64")]
use super::avx512;
use super::repack_r4;
use super::repack_r4::{
    r4_supported, BlockIq1MR4, BlockIq1MR4Nolut, BlockIq2SR4, BlockIq2XsR4, BlockIq2XxsR4,
    BlockIq3SR4, BlockIq3XxsR4, BlockMxfp4R4, BlockQ3KR4, R4QuantType,
};
#[cfg(target_arch = "x86_64")]
use super::{has_cascadelake_vnni, resolve_vpgather};

#[inline]
#[allow(clippy::too_many_arguments)]
// SAFETY: caller ensures r4_ptr is valid for r4_matrix_bytes_ext(ty, row_end, nb, iq1m_nolut) bytes.
pub unsafe fn matmul_r4_m1_slice_ext(
    ty: GgmlType,
    r4_ptr: *const u8,
    nb: usize,
    row_start: usize,
    row_end: usize,
    y: &[BlockQ8K],
    out: &mut [f32],
    iq1m_nolut: bool,
) {
    // SAFETY: caller ensures r4_ptr is valid for r4_matrix_bytes_ext(ty, row_end, nb, iq1m_nolut) bytes.
    unsafe {
        matmul_r4_m1_slice_ext_cfg(
            ty,
            r4_ptr,
            nb,
            row_start,
            row_end,
            y,
            out,
            iq1m_nolut,
            resolve_vpgather(None),
        );
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
// SAFETY: caller ensures r4_ptr is valid for r4_matrix_bytes_ext(ty, row_end, nb, iq1m_nolut) bytes.
pub(crate) unsafe fn matmul_r4_m1_slice_ext_cfg(
    ty: GgmlType,
    r4_ptr: *const u8,
    nb: usize,
    row_start: usize,
    row_end: usize,
    y: &[BlockQ8K],
    out: &mut [f32],
    iq1m_nolut: bool,
    use_gather: bool,
) {
    debug_assert_eq!(y.len(), nb);
    debug_assert_eq!(out.len(), row_end.saturating_sub(row_start));
    if row_start >= row_end {
        return;
    }
    let Some(r4_ty) = R4QuantType::from_ggml(ty) else {
        assert!(
            r4_supported(ty),
            "matmul_r4_m1_slice_ext: unsupported type {ty:?}"
        );
        return;
    };
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_gather;
    #[cfg(target_arch = "x86_64")]
    if has_cascadelake_vnni() {
        // SAFETY: has_cascadelake_vnni verified AVX-512 VNNI support and caller ensures r4_ptr/y/out bounds.
        unsafe {
            if r4_ty == R4QuantType::Iq1M && iq1m_nolut {
                avx512::matmul_iq1_m_r4_nolut_m1(
                    r4_ptr as *const BlockIq1MR4Nolut,
                    nb,
                    row_start,
                    row_end,
                    y.as_ptr(),
                    out.as_mut_ptr(),
                );
                return;
            }
            let g = use_gather;
            match (r4_ty, g) {
                (R4QuantType::Iq1M, true) => {
                    avx512::matmul_iq1_m_r4_m1::<true>(r4_ptr as *const BlockIq1MR4, nb, row_start, row_end, y.as_ptr(), out.as_mut_ptr());
                    return;
                }
                (R4QuantType::Iq1M, false) => {
                    avx512::matmul_iq1_m_r4_m1::<false>(r4_ptr as *const BlockIq1MR4, nb, row_start, row_end, y.as_ptr(), out.as_mut_ptr());
                    return;
                }
                (R4QuantType::Iq2Xxs, true) => {
                    avx512::matmul_iq2_xxs_r4_m1::<true>(r4_ptr as *const BlockIq2XxsR4, nb, row_start, row_end, y.as_ptr(), out.as_mut_ptr());
                    return;
                }
                (R4QuantType::Iq2Xxs, false) => {
                    avx512::matmul_iq2_xxs_r4_m1::<false>(r4_ptr as *const BlockIq2XxsR4, nb, row_start, row_end, y.as_ptr(), out.as_mut_ptr());
                    return;
                }
                (R4QuantType::Iq2Xs, true) => {
                    avx512::matmul_iq2_xs_r4_m1::<true>(r4_ptr as *const BlockIq2XsR4, nb, row_start, row_end, y.as_ptr(), out.as_mut_ptr());
                    return;
                }
                (R4QuantType::Iq2Xs, false) => {
                    avx512::matmul_iq2_xs_r4_m1::<false>(r4_ptr as *const BlockIq2XsR4, nb, row_start, row_end, y.as_ptr(), out.as_mut_ptr());
                    return;
                }
                (R4QuantType::Iq2S, true) => {
                    avx512::matmul_iq2_s_r4_m1::<true>(r4_ptr as *const BlockIq2SR4, nb, row_start, row_end, y.as_ptr(), out.as_mut_ptr());
                    return;
                }
                (R4QuantType::Iq2S, false) => {
                    avx512::matmul_iq2_s_r4_m1::<false>(r4_ptr as *const BlockIq2SR4, nb, row_start, row_end, y.as_ptr(), out.as_mut_ptr());
                    return;
                }
                (R4QuantType::Iq3Xxs, true) => {
                    avx512::matmul_iq3_xxs_r4_m1::<true>(r4_ptr as *const BlockIq3XxsR4, nb, row_start, row_end, y.as_ptr(), out.as_mut_ptr());
                    return;
                }
                (R4QuantType::Iq3Xxs, false) => {
                    avx512::matmul_iq3_xxs_r4_m1::<false>(r4_ptr as *const BlockIq3XxsR4, nb, row_start, row_end, y.as_ptr(), out.as_mut_ptr());
                    return;
                }
                (R4QuantType::Iq3S, true) => {
                    avx512::matmul_iq3_s_r4_m1::<true>(r4_ptr as *const BlockIq3SR4, nb, row_start, row_end, y.as_ptr(), out.as_mut_ptr());
                    return;
                }
                (R4QuantType::Iq3S, false) => {
                    avx512::matmul_iq3_s_r4_m1::<false>(r4_ptr as *const BlockIq3SR4, nb, row_start, row_end, y.as_ptr(), out.as_mut_ptr());
                    return;
                }
                (R4QuantType::Q3K, _) => {
                    avx512::matmul_q3_k_r4_m1(r4_ptr as *const BlockQ3KR4, nb, row_start, row_end, y.as_ptr(), out.as_mut_ptr());
                    return;
                }
                (R4QuantType::Mxfp4, _) => {
                    avx512::matmul_mxfp4_r4_m1(r4_ptr as *const BlockMxfp4R4, nb, row_start, row_end, y.as_ptr(), out.as_mut_ptr());
                    return;
                }
            }
        }
    }

    let mut tmp = vec![0.0f32; row_end];
    // SAFETY: caller ensures r4_ptr covers row_end rows and tmp has row_end writable f32s.
    unsafe {
        match r4_ty {
            R4QuantType::Iq1M if iq1m_nolut => repack_r4::matmul_iq1_m_r4_nolut_scalar(
                r4_ptr as *const BlockIq1MR4Nolut,
                nb,
                row_start,
                row_end,
                y.as_ptr(),
                1,
                tmp.as_mut_ptr(),
                row_end,
            ),
            R4QuantType::Iq1M => repack_r4::matmul_iq1_m_r4_scalar(r4_ptr as *const BlockIq1MR4, nb, row_start, row_end, y.as_ptr(), 1, tmp.as_mut_ptr(), row_end),
            R4QuantType::Iq2Xxs => repack_r4::matmul_iq2_xxs_r4_scalar(r4_ptr as *const BlockIq2XxsR4, nb, row_start, row_end, y.as_ptr(), 1, tmp.as_mut_ptr(), row_end),
            R4QuantType::Iq2Xs => repack_r4::matmul_iq2_xs_r4_scalar(r4_ptr as *const BlockIq2XsR4, nb, row_start, row_end, y.as_ptr(), 1, tmp.as_mut_ptr(), row_end),
            R4QuantType::Iq2S => repack_r4::matmul_iq2_s_r4_scalar(r4_ptr as *const BlockIq2SR4, nb, row_start, row_end, y.as_ptr(), 1, tmp.as_mut_ptr(), row_end),
            R4QuantType::Iq3Xxs => repack_r4::matmul_iq3_xxs_r4_scalar(r4_ptr as *const BlockIq3XxsR4, nb, row_start, row_end, y.as_ptr(), 1, tmp.as_mut_ptr(), row_end),
            R4QuantType::Iq3S => repack_r4::matmul_iq3_s_r4_scalar(r4_ptr as *const BlockIq3SR4, nb, row_start, row_end, y.as_ptr(), 1, tmp.as_mut_ptr(), row_end),
            R4QuantType::Q3K => repack_r4::matmul_q3_k_r4_scalar(r4_ptr as *const BlockQ3KR4, nb, row_start, row_end, y.as_ptr(), 1, tmp.as_mut_ptr(), row_end),
            R4QuantType::Mxfp4 => repack_r4::matmul_mxfp4_r4_scalar(r4_ptr as *const BlockMxfp4R4, nb, row_start, row_end, y.as_ptr(), 1, tmp.as_mut_ptr(), row_end),
        }
    }
    out.copy_from_slice(&tmp[row_start..row_end]);
}

#[inline]
// SAFETY: caller ensures r4_ptr is valid for r4_matrix_bytes(ty, row_end, nb) bytes.
pub unsafe fn matmul_r4_m1_slice(
    ty: GgmlType,
    r4_ptr: *const u8,
    nb: usize,
    row_start: usize,
    row_end: usize,
    y: &[BlockQ8K],
    out: &mut [f32],
) {
    // SAFETY: caller ensures r4_ptr is valid for r4_matrix_bytes(ty, row_end, nb) bytes.
    unsafe {
        matmul_r4_m1_slice_ext(ty, r4_ptr, nb, row_start, row_end, y, out, false);
    }
}

#[allow(clippy::too_many_arguments)]
// SAFETY: caller ensures r4_ptr, packed (nb * m), and out_ptr (m * out_stride) are valid and unaliased.
pub unsafe fn matmul_r4_packed_ptr_ext(
    ty: GgmlType,
    r4_ptr: *const u8,
    nb: usize,
    row_start: usize,
    row_end: usize,
    packed: *const BlockQ8K,
    m: usize,
    out_ptr: *mut f32,
    out_stride: usize,
    iq1m_nolut: bool,
) {
    // SAFETY: caller ensures r4_ptr, packed, and out_ptr are valid and unaliased.
    unsafe {
        matmul_r4_packed_ptr_ext_cfg(
            ty,
            r4_ptr,
            nb,
            row_start,
            row_end,
            packed,
            m,
            out_ptr,
            out_stride,
            iq1m_nolut,
            resolve_vpgather(None),
        );
    }
}

#[allow(clippy::too_many_arguments)]
// SAFETY: caller ensures r4_ptr, packed (nb * m), and out_ptr (m * out_stride) are valid and unaliased.
pub(crate) unsafe fn matmul_r4_packed_ptr_ext_cfg(
    ty: GgmlType,
    r4_ptr: *const u8,
    nb: usize,
    row_start: usize,
    row_end: usize,
    packed: *const BlockQ8K,
    m: usize,
    out_ptr: *mut f32,
    out_stride: usize,
    iq1m_nolut: bool,
    use_gather: bool,
) {
    assert!(m >= 1 && m <= 32);
    if row_start >= row_end {
        return;
    }
    let Some(r4_ty) = R4QuantType::from_ggml(ty) else {
        assert!(
            r4_supported(ty),
            "matmul_r4_packed_ptr_ext: unsupported type {ty:?}"
        );
        return;
    };
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_gather;
    #[cfg(target_arch = "x86_64")]
    if has_cascadelake_vnni() {
        // SAFETY: has_cascadelake_vnni verified AVX-512 VNNI support and caller ensures r4_ptr/packed/out_ptr bounds.
        unsafe {
            if r4_ty == R4QuantType::Iq1M && iq1m_nolut {
                avx512::dispatch_iq1_m_r4_nolut(
                    r4_ptr as *const BlockIq1MR4Nolut,
                    nb,
                    row_start,
                    row_end,
                    packed,
                    m,
                    out_ptr,
                    out_stride,
                );
                return;
            }
            let g = use_gather;
            match (r4_ty, g) {
                (R4QuantType::Iq1M, true) => {
                    avx512::dispatch_iq1_m_r4::<true>(r4_ptr as *const BlockIq1MR4, nb, row_start, row_end, packed, m, out_ptr, out_stride);
                    return;
                }
                (R4QuantType::Iq1M, false) => {
                    avx512::dispatch_iq1_m_r4::<false>(r4_ptr as *const BlockIq1MR4, nb, row_start, row_end, packed, m, out_ptr, out_stride);
                    return;
                }
                (R4QuantType::Iq2Xxs, true) => {
                    avx512::dispatch_iq2_xxs_r4::<true>(r4_ptr as *const BlockIq2XxsR4, nb, row_start, row_end, packed, m, out_ptr, out_stride);
                    return;
                }
                (R4QuantType::Iq2Xxs, false) => {
                    avx512::dispatch_iq2_xxs_r4::<false>(r4_ptr as *const BlockIq2XxsR4, nb, row_start, row_end, packed, m, out_ptr, out_stride);
                    return;
                }
                (R4QuantType::Iq2Xs, true) => {
                    avx512::dispatch_iq2_xs_r4::<true>(r4_ptr as *const BlockIq2XsR4, nb, row_start, row_end, packed, m, out_ptr, out_stride);
                    return;
                }
                (R4QuantType::Iq2Xs, false) => {
                    avx512::dispatch_iq2_xs_r4::<false>(r4_ptr as *const BlockIq2XsR4, nb, row_start, row_end, packed, m, out_ptr, out_stride);
                    return;
                }
                (R4QuantType::Iq2S, true) => {
                    avx512::dispatch_iq2_s_r4::<true>(r4_ptr as *const BlockIq2SR4, nb, row_start, row_end, packed, m, out_ptr, out_stride);
                    return;
                }
                (R4QuantType::Iq2S, false) => {
                    avx512::dispatch_iq2_s_r4::<false>(r4_ptr as *const BlockIq2SR4, nb, row_start, row_end, packed, m, out_ptr, out_stride);
                    return;
                }
                (R4QuantType::Iq3Xxs, true) => {
                    avx512::dispatch_iq3_xxs_r4::<true>(r4_ptr as *const BlockIq3XxsR4, nb, row_start, row_end, packed, m, out_ptr, out_stride);
                    return;
                }
                (R4QuantType::Iq3Xxs, false) => {
                    avx512::dispatch_iq3_xxs_r4::<false>(r4_ptr as *const BlockIq3XxsR4, nb, row_start, row_end, packed, m, out_ptr, out_stride);
                    return;
                }
                (R4QuantType::Iq3S, true) => {
                    avx512::dispatch_iq3_s_r4::<true>(r4_ptr as *const BlockIq3SR4, nb, row_start, row_end, packed, m, out_ptr, out_stride);
                    return;
                }
                (R4QuantType::Iq3S, false) => {
                    avx512::dispatch_iq3_s_r4::<false>(r4_ptr as *const BlockIq3SR4, nb, row_start, row_end, packed, m, out_ptr, out_stride);
                    return;
                }
                (R4QuantType::Q3K, _) => {
                    avx512::dispatch_q3_k_r4(r4_ptr as *const BlockQ3KR4, nb, row_start, row_end, packed, m, out_ptr, out_stride);
                    return;
                }
                (R4QuantType::Mxfp4, _) => {
                    avx512::dispatch_mxfp4_r4(r4_ptr as *const BlockMxfp4R4, nb, row_start, row_end, packed, m, out_ptr, out_stride);
                    return;
                }
            }
        }
    }

    // SAFETY: caller ensures r4_ptr, packed, and out_ptr are valid for row_start..row_end and m tokens.
    unsafe {
        match r4_ty {
            R4QuantType::Iq1M if iq1m_nolut => repack_r4::matmul_iq1_m_r4_nolut_scalar(
                r4_ptr as *const BlockIq1MR4Nolut,
                nb,
                row_start,
                row_end,
                packed,
                m,
                out_ptr,
                out_stride,
            ),
            R4QuantType::Iq1M => repack_r4::matmul_iq1_m_r4_scalar(r4_ptr as *const BlockIq1MR4, nb, row_start, row_end, packed, m, out_ptr, out_stride),
            R4QuantType::Iq2Xxs => repack_r4::matmul_iq2_xxs_r4_scalar(r4_ptr as *const BlockIq2XxsR4, nb, row_start, row_end, packed, m, out_ptr, out_stride),
            R4QuantType::Iq2Xs => repack_r4::matmul_iq2_xs_r4_scalar(r4_ptr as *const BlockIq2XsR4, nb, row_start, row_end, packed, m, out_ptr, out_stride),
            R4QuantType::Iq2S => repack_r4::matmul_iq2_s_r4_scalar(r4_ptr as *const BlockIq2SR4, nb, row_start, row_end, packed, m, out_ptr, out_stride),
            R4QuantType::Iq3Xxs => repack_r4::matmul_iq3_xxs_r4_scalar(r4_ptr as *const BlockIq3XxsR4, nb, row_start, row_end, packed, m, out_ptr, out_stride),
            R4QuantType::Iq3S => repack_r4::matmul_iq3_s_r4_scalar(r4_ptr as *const BlockIq3SR4, nb, row_start, row_end, packed, m, out_ptr, out_stride),
            R4QuantType::Q3K => repack_r4::matmul_q3_k_r4_scalar(r4_ptr as *const BlockQ3KR4, nb, row_start, row_end, packed, m, out_ptr, out_stride),
            R4QuantType::Mxfp4 => repack_r4::matmul_mxfp4_r4_scalar(r4_ptr as *const BlockMxfp4R4, nb, row_start, row_end, packed, m, out_ptr, out_stride),
        }
    }
}

#[allow(clippy::too_many_arguments)]
// SAFETY: caller ensures r4_ptr, packed (nb * m), and out_ptr (m * out_stride) are valid and unaliased.
pub unsafe fn matmul_r4_packed_ptr(
    ty: GgmlType,
    r4_ptr: *const u8,
    nb: usize,
    row_start: usize,
    row_end: usize,
    packed: *const BlockQ8K,
    m: usize,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    // SAFETY: caller ensures r4_ptr, packed, and out_ptr are valid and unaliased.
    unsafe {
        matmul_r4_packed_ptr_ext(ty, r4_ptr, nb, row_start, row_end, packed, m, out_ptr, out_stride, false);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_r4_m1_ext(
    ty: GgmlType,
    r4: &repack_r4::AlignedR4Buf,
    nb: usize,
    r0: usize,
    r1: usize,
    y: &[BlockQ8K],
    out: &mut [f32],
    iq1m_nolut: bool,
) {
    assert!(r0 <= r1);
    if r0 == r1 {
        return;
    }
    assert_eq!(y.len(), nb);
    assert_eq!(out.len(), r1 - r0);
    let need = repack_r4::r4_matrix_bytes_ext(ty, r1, nb, iq1m_nolut)
        .expect("unsupported _R4 quant type");
    assert!(r4.len() >= need, "AlignedR4Buf len {} < required {need}", r4.len());
    // SAFETY: AlignedR4Buf is 64B-aligned and verified >= required bytes; y and out lengths match.
    unsafe {
        matmul_r4_m1_slice_ext(ty, r4.as_ptr(), nb, r0, r1, y, out, iq1m_nolut);
    }
}

pub fn matmul_r4_m1(
    ty: GgmlType,
    r4: &repack_r4::AlignedR4Buf,
    nb: usize,
    r0: usize,
    r1: usize,
    y: &[BlockQ8K],
    out: &mut [f32],
) {
    matmul_r4_m1_ext(ty, r4, nb, r0, r1, y, out, false);
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_r4_packed_ext(
    ty: GgmlType,
    r4: &repack_r4::AlignedR4Buf,
    nb: usize,
    r0: usize,
    r1: usize,
    packed: &[BlockQ8K],
    m: usize,
    out: &mut [f32],
    out_stride: usize,
    iq1m_nolut: bool,
) {
    assert!(r0 <= r1);
    if r0 == r1 || m == 0 {
        return;
    }
    assert!(m <= 32);
    let need = repack_r4::r4_matrix_bytes_ext(ty, r1, nb, iq1m_nolut)
        .expect("unsupported _R4 quant type");
    assert!(r4.len() >= need, "AlignedR4Buf len {} < required {need}", r4.len());
    assert!(packed.len() >= nb.checked_mul(m).expect("packed len overflow"));
    assert!(out.len() >= (m - 1).checked_mul(out_stride).and_then(|v| v.checked_add(r1)).expect("out len overflow"));
    // SAFETY: AlignedR4Buf, packed Q8_K, and output slice bounds are asserted above.
    unsafe {
        matmul_r4_packed_ptr_ext(
            ty,
            r4.as_ptr(),
            nb,
            r0,
            r1,
            packed.as_ptr(),
            m,
            out.as_mut_ptr(),
            out_stride,
            iq1m_nolut,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_r4_packed(
    ty: GgmlType,
    r4: &repack_r4::AlignedR4Buf,
    nb: usize,
    r0: usize,
    r1: usize,
    packed: &[BlockQ8K],
    m: usize,
    out: &mut [f32],
    out_stride: usize,
) {
    matmul_r4_packed_ext(ty, r4, nb, r0, r1, packed, m, out, out_stride, false);
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_r4_scalar_ext(
    ty: GgmlType,
    r4: &repack_r4::AlignedR4Buf,
    nb: usize,
    r0: usize,
    r1: usize,
    packed: &[BlockQ8K],
    m: usize,
    out: &mut [f32],
    out_stride: usize,
    iq1m_nolut: bool,
) {
    assert!(r0 <= r1);
    if r0 == r1 || m == 0 {
        return;
    }
    assert!(m <= 32);
    let Some(r4_ty) = R4QuantType::from_ggml(ty) else {
        assert!(
            r4_supported(ty),
            "matmul_r4_scalar_ext: unsupported type {ty:?}"
        );
        return;
    };
    let need = repack_r4::r4_matrix_bytes_ext(ty, r1, nb, iq1m_nolut)
        .expect("unsupported _R4 quant type");
    assert!(r4.len() >= need, "AlignedR4Buf len {} < required {need}", r4.len());
    assert!(packed.len() >= nb.checked_mul(m).expect("packed len overflow"));
    assert!(out.len() >= (m - 1).checked_mul(out_stride).and_then(|v| v.checked_add(r1)).expect("out len overflow"));
    // SAFETY: AlignedR4Buf, packed Q8_K, and output slice bounds are asserted above.
    unsafe {
        match r4_ty {
            R4QuantType::Iq1M if iq1m_nolut => repack_r4::matmul_iq1_m_r4_nolut_scalar(
                r4.as_ptr() as *const BlockIq1MR4Nolut,
                nb,
                r0,
                r1,
                packed.as_ptr(),
                m,
                out.as_mut_ptr(),
                out_stride,
            ),
            R4QuantType::Iq1M => repack_r4::matmul_iq1_m_r4_scalar(
                r4.as_ptr() as *const BlockIq1MR4,
                nb,
                r0,
                r1,
                packed.as_ptr(),
                m,
                out.as_mut_ptr(),
                out_stride,
            ),
            R4QuantType::Iq2Xxs => repack_r4::matmul_iq2_xxs_r4_scalar(
                r4.as_ptr() as *const BlockIq2XxsR4,
                nb,
                r0,
                r1,
                packed.as_ptr(),
                m,
                out.as_mut_ptr(),
                out_stride,
            ),
            R4QuantType::Iq2Xs => repack_r4::matmul_iq2_xs_r4_scalar(
                r4.as_ptr() as *const BlockIq2XsR4,
                nb,
                r0,
                r1,
                packed.as_ptr(),
                m,
                out.as_mut_ptr(),
                out_stride,
            ),
            R4QuantType::Iq2S => repack_r4::matmul_iq2_s_r4_scalar(
                r4.as_ptr() as *const BlockIq2SR4,
                nb,
                r0,
                r1,
                packed.as_ptr(),
                m,
                out.as_mut_ptr(),
                out_stride,
            ),
            R4QuantType::Iq3Xxs => repack_r4::matmul_iq3_xxs_r4_scalar(
                r4.as_ptr() as *const BlockIq3XxsR4,
                nb,
                r0,
                r1,
                packed.as_ptr(),
                m,
                out.as_mut_ptr(),
                out_stride,
            ),
            R4QuantType::Iq3S => repack_r4::matmul_iq3_s_r4_scalar(
                r4.as_ptr() as *const BlockIq3SR4,
                nb,
                r0,
                r1,
                packed.as_ptr(),
                m,
                out.as_mut_ptr(),
                out_stride,
            ),
            R4QuantType::Q3K => repack_r4::matmul_q3_k_r4_scalar(
                r4.as_ptr() as *const BlockQ3KR4,
                nb,
                r0,
                r1,
                packed.as_ptr(),
                m,
                out.as_mut_ptr(),
                out_stride,
            ),
            R4QuantType::Mxfp4 => repack_r4::matmul_mxfp4_r4_scalar(
                r4.as_ptr() as *const BlockMxfp4R4,
                nb,
                r0,
                r1,
                packed.as_ptr(),
                m,
                out.as_mut_ptr(),
                out_stride,
            ),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_r4_scalar(
    ty: GgmlType,
    r4: &repack_r4::AlignedR4Buf,
    nb: usize,
    r0: usize,
    r1: usize,
    packed: &[BlockQ8K],
    m: usize,
    out: &mut [f32],
    out_stride: usize,
) {
    matmul_r4_scalar_ext(ty, r4, nb, r0, r1, packed, m, out, out_stride, false);
}

pub fn avx512_r4_gather_vs_scalar(
    ty: GgmlType,
    r4: &repack_r4::AlignedR4Buf,
    nb: usize,
    nrows: usize,
    packed: &[BlockQ8K],
    m: usize,
) -> Option<(Vec<f32>, Vec<f32>)> {
    #[cfg(target_arch = "x86_64")]
    {
        if !has_cascadelake_vnni() {
            return None;
        }
        assert!(m >= 1 && m <= 32);
        let need = repack_r4::r4_matrix_bytes(ty, nrows, nb)?;
        assert!(r4.len() >= need, "AlignedR4Buf len {} < required {need}", r4.len());
        assert!(packed.len() >= nb.checked_mul(m).expect("packed len overflow"));
        let mut out_g = vec![0.0f32; m * nrows];
        let mut out_s = vec![0.0f32; m * nrows];
        // SAFETY: Cascade Lake AVX-512 VNNI detected and all slice bounds are asserted above.
        unsafe {
            match ty {
                GgmlType::IQ1_M => {
                    avx512::dispatch_iq1_m_r4::<true>(r4.as_ptr() as *const BlockIq1MR4, nb, 0, nrows, packed.as_ptr(), m, out_g.as_mut_ptr(), nrows);
                    avx512::dispatch_iq1_m_r4::<false>(r4.as_ptr() as *const BlockIq1MR4, nb, 0, nrows, packed.as_ptr(), m, out_s.as_mut_ptr(), nrows);
                }
                GgmlType::IQ2_XXS => {
                    avx512::dispatch_iq2_xxs_r4::<true>(r4.as_ptr() as *const BlockIq2XxsR4, nb, 0, nrows, packed.as_ptr(), m, out_g.as_mut_ptr(), nrows);
                    avx512::dispatch_iq2_xxs_r4::<false>(r4.as_ptr() as *const BlockIq2XxsR4, nb, 0, nrows, packed.as_ptr(), m, out_s.as_mut_ptr(), nrows);
                }
                GgmlType::IQ2_XS => {
                    avx512::dispatch_iq2_xs_r4::<true>(r4.as_ptr() as *const BlockIq2XsR4, nb, 0, nrows, packed.as_ptr(), m, out_g.as_mut_ptr(), nrows);
                    avx512::dispatch_iq2_xs_r4::<false>(r4.as_ptr() as *const BlockIq2XsR4, nb, 0, nrows, packed.as_ptr(), m, out_s.as_mut_ptr(), nrows);
                }
                GgmlType::IQ2_S => {
                    avx512::dispatch_iq2_s_r4::<true>(r4.as_ptr() as *const BlockIq2SR4, nb, 0, nrows, packed.as_ptr(), m, out_g.as_mut_ptr(), nrows);
                    avx512::dispatch_iq2_s_r4::<false>(r4.as_ptr() as *const BlockIq2SR4, nb, 0, nrows, packed.as_ptr(), m, out_s.as_mut_ptr(), nrows);
                }
                GgmlType::IQ3_XXS => {
                    avx512::dispatch_iq3_xxs_r4::<true>(r4.as_ptr() as *const BlockIq3XxsR4, nb, 0, nrows, packed.as_ptr(), m, out_g.as_mut_ptr(), nrows);
                    avx512::dispatch_iq3_xxs_r4::<false>(r4.as_ptr() as *const BlockIq3XxsR4, nb, 0, nrows, packed.as_ptr(), m, out_s.as_mut_ptr(), nrows);
                }
                GgmlType::IQ3_S => {
                    avx512::dispatch_iq3_s_r4::<true>(r4.as_ptr() as *const BlockIq3SR4, nb, 0, nrows, packed.as_ptr(), m, out_g.as_mut_ptr(), nrows);
                    avx512::dispatch_iq3_s_r4::<false>(r4.as_ptr() as *const BlockIq3SR4, nb, 0, nrows, packed.as_ptr(), m, out_s.as_mut_ptr(), nrows);
                }
                GgmlType::Q3_K => {
                    avx512::dispatch_q3_k_r4(r4.as_ptr() as *const BlockQ3KR4, nb, 0, nrows, packed.as_ptr(), m, out_g.as_mut_ptr(), nrows);
                    avx512::dispatch_q3_k_r4(r4.as_ptr() as *const BlockQ3KR4, nb, 0, nrows, packed.as_ptr(), m, out_s.as_mut_ptr(), nrows);
                }
                GgmlType::MXFP4 => {
                    avx512::dispatch_mxfp4_r4(r4.as_ptr() as *const BlockMxfp4R4, nb, 0, nrows, packed.as_ptr(), m, out_g.as_mut_ptr(), nrows);
                    avx512::dispatch_mxfp4_r4(r4.as_ptr() as *const BlockMxfp4R4, nb, 0, nrows, packed.as_ptr(), m, out_s.as_mut_ptr(), nrows);
                }
                _ => return None,
            }
        }
        Some((out_g, out_s))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (ty, r4, nb, nrows, packed, m);
        None
    }
}
