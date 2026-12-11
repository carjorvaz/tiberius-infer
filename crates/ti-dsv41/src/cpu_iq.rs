#[path = "repack_r4.rs"]
pub mod repack_r4;

use std::sync::OnceLock;

pub use ti_cpu::worker_pool::WorkerPoolRef as PoolRef;
use ti_cpu::worker_pool::{IdlePollHooks, PinnedWorkerPool, WorkerPoolConfig};
use ti_format::gguf::GgmlType;

use crate::quants::{
    dot_iq1_m_q8_k_scalar, dot_iq2_s_q8_k_scalar, dot_iq2_xs_q8_k_scalar, dot_iq2_xxs_q8_k_scalar,
    dot_iq3_s_q8_k_scalar, dot_iq3_xxs_q8_k_scalar, dot_mxfp4_q8_k_scalar, BlockQ8K, QK_K,
};
#[cfg(target_arch = "x86_64")]
use crate::quants::IQ1M_DELTA;
#[cfg(target_arch = "x86_64")]
use crate::tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID,
    KVALUES_MXFP4_X2_BIASED_U8,
};
use repack_r4::{
    r4_supported, BlockIq1MR4, BlockIq1MR4Nolut, BlockIq2SR4, BlockIq2XsR4, BlockIq2XxsR4,
    BlockIq3SR4, BlockIq3XxsR4, BlockMxfp4R4, R4QuantType,
};

pub const MAX_PACKED_M: usize = 32;

#[cfg(target_arch = "x86_64")]
const IQ1S_GRID_8X8: [u64; 2048] = {
    let mut t = [0u64; 2048];
    let mut i = 0usize;
    while i < 2048 {
        let b = IQ1S_GRID[i].to_le_bytes();
        let mut out = [0u8; 8];
        let mut j = 0usize;
        while j < 8 {
            out[j] = (((b[j] as i8) + 1) as u8) * 8;
            j += 1;
        }
        t[i] = u64::from_le_bytes(out);
        i += 1;
    }
    t
};

#[cfg(target_arch = "x86_64")]
const IQ1S_GRID_4X8: [u64; 2048] = {
    let mut t = [0u64; 2048];
    let mut i = 0usize;
    while i < 2048 {
        let b = IQ1S_GRID[i].to_le_bytes();
        let mut out = [0u8; 8];
        let mut j = 0usize;
        while j < 8 {
            out[j] = (((b[j] as i8) + 1) as u8) * 4;
            j += 1;
        }
        t[i] = u64::from_le_bytes(out);
        i += 1;
    }
    t
};

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
#[repr(align(32))]
struct Align32I32x8([i32; 8]);

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
#[repr(align(32))]
struct Align32U16x16([u16; 16]);

#[cfg(target_arch = "x86_64")]
const IQ1M_SC16_U16_LUT: [Align32U16x16; 64] = {
    let mut t = [Align32U16x16([0; 16]); 64];
    let mut k = 0usize;
    while k < 64 {
        let l0 = (2 * (k & 7) + 1) as u16;
        let l1 = (2 * ((k >> 3) & 7) + 1) as u16;
        t[k] = Align32U16x16([
            l0, l0, l0, l0, l0, l0, l0, l0, l1, l1, l1, l1, l1, l1, l1, l1,
        ]);
        k += 1;
    }
    t
};

#[cfg(target_arch = "x86_64")]
const IQ1M_SC8_LUT: [Align32I32x8; 64] = {
    let mut t = [Align32I32x8([0; 8]); 64];
    let mut k = 0usize;
    while k < 64 {
        let l0 = (2 * (k & 7) + 1) as i32;
        let l1 = (2 * ((k >> 3) & 7) + 1) as i32;
        t[k] = Align32I32x8([l0, l0, l0, l0, l1, l1, l1, l1]);
        k += 1;
    }
    t
};

#[cfg(target_arch = "x86_64")]
const IQ1M_SC2_I16_LUT: [i32; 64] = {
    let mut t = [0i32; 64];
    let mut k = 0usize;
    while k < 64 {
        let l0 = (2 * (k & 7) + 1) as u32;
        let l1 = (2 * ((k >> 3) & 7) + 1) as u32;
        t[k] = (l0 | (l1 << 16)) as i32;
        k += 1;
    }
    t
};

#[cfg(target_arch = "x86_64")]
const IQ2XS_SC8_LUT: [Align32I32x8; 256] = {
    let mut t = [Align32I32x8([0; 8]); 256];
    let mut k = 0usize;
    while k < 256 {
        let l0 = (2 * (k & 15) + 1) as i32;
        let l1 = (2 * ((k >> 4) & 15) + 1) as i32;
        t[k] = Align32I32x8([l0, l0, l0, l0, l1, l1, l1, l1]);
        k += 1;
    }
    t
};

pub use ti_moe::isa::has_cascadelake_vnni;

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

#[cfg(target_arch = "x86_64")]
pub(crate) use avx512::dpbusd_epi32;

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::*;
    use core::arch::x86_64::*;

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 BW+VNNI+F16C+BMI2 features are available.
    pub unsafe fn probe_vpgather_faster() -> bool {
        // SAFETY: caller ensures Cascade Lake AVX-512 BW+VNNI+F16C+BMI2 features are available.
        unsafe {
            const PROBE_ROWS: usize = 16;
            const PROBE_NB: usize = 20;
            const PROBE_RB: usize = PROBE_NB * 56;
            const WARMUP_ITERS: usize = 16;
            const TIMED_ITERS: usize = 64;

            let mut mat = vec![0u8; PROBE_ROWS * PROBE_RB];
            for (i, b) in mat.iter_mut().enumerate() {
                *b = (i.wrapping_mul(37).wrapping_add(11)) as u8;
            }
            let mut y = [BlockQ8K::default(); PROBE_NB];
            for (bi, blk) in y.iter_mut().enumerate() {
                blk.d = 0.01 + (bi as f32) * 0.001;
                for (qi, q) in blk.qs.iter_mut().enumerate() {
                    *q = ((qi as i8).wrapping_mul(7)) >> 2;
                }
                for (si, s) in blk.bsums.iter_mut().enumerate() {
                    *s = (si as i16) * 3 - 20;
                }
            }
            let mut out_g = [0.0f32; PROBE_ROWS];
            let mut out_s = [0.0f32; PROBE_ROWS];

            for _ in 0..WARMUP_ITERS {
                matmul_iq1_m_m1_2rows::<true>(&mat, PROBE_RB, 0, PROBE_ROWS, &y, out_g.as_mut_ptr());
                matmul_iq1_m_m1_2rows::<false>(&mat, PROBE_RB, 0, PROBE_ROWS, &y, out_s.as_mut_ptr());
            }
            std::hint::black_box(&out_g);
            std::hint::black_box(&out_s);

            let t0 = std::time::Instant::now();
            for _ in 0..TIMED_ITERS {
                matmul_iq1_m_m1_2rows::<true>(&mat, PROBE_RB, 0, PROBE_ROWS, &y, out_g.as_mut_ptr());
                std::hint::black_box(out_g[0]);
            }
            let dt_gather = t0.elapsed().as_nanos();

            let t1 = std::time::Instant::now();
            for _ in 0..TIMED_ITERS {
                matmul_iq1_m_m1_2rows::<false>(&mat, PROBE_RB, 0, PROBE_ROWS, &y, out_s.as_mut_ptr());
                std::hint::black_box(out_s[0]);
            }
            let dt_scalar = t1.elapsed().as_nanos();

            dt_gather <= dt_scalar
        }
    }

    #[cfg_attr(
        all(target_feature = "avx512f", target_feature = "avx512vnni"),
        inline(always)
    )]
    #[cfg_attr(
        not(all(target_feature = "avx512f", target_feature = "avx512vnni")),
        target_feature(enable = "avx512f,avx512vnni"),
        inline
    )]
    // SAFETY: caller ensures AVX-512F and AVX-512 VNNI support on target CPU.
    pub(crate) unsafe fn dpbusd_epi32(mut acc: __m512i, a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: caller ensures AVX-512F and AVX-512 VNNI support on target CPU.
        unsafe {
            core::arch::asm!(
                "vpdpbusd {acc}, {a}, {b}",
                acc = inout(zmm_reg) acc,
                a = in(zmm_reg) a,
                b = in(zmm_reg) b,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
        acc
    }

    #[cfg_attr(
        all(target_feature = "avx512f", target_feature = "avx512vnni"),
        inline(always)
    )]
    #[cfg_attr(
        not(all(target_feature = "avx512f", target_feature = "avx512vnni")),
        target_feature(enable = "avx512f,avx512vnni"),
        inline
    )]
    // SAFETY: caller ensures AVX-512F and AVX-512 VNNI support on target CPU.
    unsafe fn dpwssd_epi32(mut acc: __m512i, p16: __m512i, sc16: __m512i) -> __m512i {
        // SAFETY: caller ensures AVX-512F and AVX-512 VNNI support on target CPU.
        unsafe {
            core::arch::asm!(
                "vpdpwssd {acc}, {a}, {b}",
                acc = inout(zmm_reg) acc,
                a = in(zmm_reg) p16,
                b = in(zmm_reg) sc16,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
        acc
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    fn hsum_ps_256(v: __m256) -> f32 {
        let s128 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s64 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
        let s32 = _mm_add_ss(s64, _mm_shuffle_ps::<1>(s64, s64));
        _mm_cvtss_f32(s32)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    fn hsum_4x_epi32_256_to_m128(
        a0: __m256i,
        a1: __m256i,
        a2: __m256i,
        a3: __m256i,
    ) -> __m128i {
        let h01 = _mm256_hadd_epi32(a0, a1);
        let h23 = _mm256_hadd_epi32(a2, a3);
        let h = _mm256_hadd_epi32(h01, h23);
        _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    fn sc4_perm_idx() -> __m512i {
        _mm512_set_epi16(
            3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0,
            0, 0, 0,
        )
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    fn pack_sc2_i16(s0: i16, s1: i16) -> __m512i {
        _mm512_mask_set1_epi16(_mm512_set1_epi16(s0), 0xffff_0000, s1)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    fn pack_sc4_i16(s0: i16, s1: i16, s2: i16, s3: i16, sc_idx: __m512i) -> __m512i {
        let packed = (s0 as u16 as u64)
            | ((s1 as u16 as u64) << 16)
            | ((s2 as u16 as u64) << 32)
            | ((s3 as u16 as u64) << 48);
        _mm512_permutexvar_epi16(sc_idx, _mm512_set1_epi64(packed as i64))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    fn f16_to_f32_hw(h: u16) -> f32 {
        let v = _mm_cvtsi32_si128(h as i32);
        let f = _mm_cvtph_ps(v);
        _mm_cvtss_f32(f)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    fn hsum_epi32(v: __m512i) -> i32 {
        let lo = _mm512_castsi512_si256(v);
        let hi = _mm512_extracti64x4_epi64(v, 1);
        let s256 = _mm256_add_epi32(lo, hi);
        let s128 = _mm_add_epi32(_mm256_castsi256_si128(s256), _mm256_extracti128_si256(s256, 1));
        let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
        let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
        _mm_cvtsi128_si32(s32)
    }

    #[inline(always)]
    pub(super) fn parity_signs_u64(lo7: u64) -> u64 {
        let mut p = lo7 ^ (lo7 >> 4);
        p ^= p >> 2;
        p ^= p >> 1;
        lo7 | ((p & 0x0101_0101_0101_0101_u64) << 7)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX-512/BMI2 support and ptr is valid for 16 readable bytes.
    unsafe fn decode_iq2_xxs_pair_raw<const GATHER: bool>(ptr: *const u8) -> (__m512i, u64, u16, u16) {
        // SAFETY: caller ensures AVX-512/BMI2 support and ptr is valid for 16 readable bytes.
        unsafe {
            let aux0_a = (ptr as *const u32).read_unaligned();
            let aux1_a = (ptr.add(4) as *const u32).read_unaligned();
            let aux0_b = (ptr.add(8) as *const u32).read_unaligned();
            let aux1_b = (ptr.add(12) as *const u32).read_unaligned();

            let g = if GATHER {
                let idx8 = _mm256_cvtepu8_epi32(_mm_set_epi32(0, 0, aux0_b as i32, aux0_a as i32));
                _mm512_i32gather_epi64::<8>(idx8, IQ2XXS_GRID.as_ptr() as *const i64)
            } else {
                let a8 = aux0_a.to_le_bytes();
                let b8 = aux0_b.to_le_bytes();
                _mm512_set_epi64(
                    *IQ2XXS_GRID.get_unchecked(b8[3] as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(b8[2] as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(b8[1] as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(b8[0] as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(a8[3] as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(a8[2] as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(a8[1] as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(a8[0] as usize) as i64,
                )
            };
            let packed56 = ((aux1_a & 0x0fff_ffff) as u64) | (((aux1_b & 0x0fff_ffff) as u64) << 28);
            let mask64 = parity_signs_u64(_pdep_u64(packed56, 0x7f7f_7f7f_7f7f_7f7f_u64));
            let ls_a = (2 * (aux1_a >> 28) + 1) as u16;
            let ls_b = (2 * (aux1_b >> 28) + 1) as u16;
            (g, mask64, ls_a, ls_b)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    fn pack_sc_iq2xxs_zmm(la0: u16, lb0: u16, la1: u16, lb1: u16) -> __m512i {
        let lo128 = _mm_set_epi64x(
            (la1 as u64).wrapping_mul(0x0001_0001_0001_0001) as i64,
            (la0 as u64).wrapping_mul(0x0001_0001_0001_0001) as i64,
        );
        let hi128 = _mm_set_epi64x(
            (lb1 as u64).wrapping_mul(0x0001_0001_0001_0001) as i64,
            (lb0 as u64).wrapping_mul(0x0001_0001_0001_0001) as i64,
        );
        _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_broadcastsi128_si256(lo128)),
            _mm256_broadcastsi128_si256(hi128),
            1,
        )
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX-512/BMI2 support and ptr is valid for 16 readable bytes.
    unsafe fn decode_iq2_xxs_pair<const GATHER: bool>(ptr: *const u8) -> (__m512i, u64, __m512i) {
        // SAFETY: caller ensures AVX-512/BMI2 support and ptr is valid for 16 readable bytes.
        unsafe {
            let (g, mask64, ls_a, ls_b) = decode_iq2_xxs_pair_raw::<GATHER>(ptr);
            let sc = _mm512_mask_set1_epi32(_mm512_set1_epi32(ls_a as i32), 0xff00, ls_b as i32);
            (g, mask64, sc)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and raw_w spans y.len() * 66 bytes.
    pub unsafe fn dot_iq2_xxs_m1(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and raw_w spans y.len() * 66 bytes.
        unsafe {
            let nb = y.len();
            debug_assert_eq!(raw_w.len(), nb * 66);
            let zero = _mm512_setzero_si512();
            let mut accumf = _mm256_setzero_ps();
            let w_ptr = raw_w.as_ptr();

            for i in 0..nb {
                let blk = w_ptr.add(i * 66);
                if i + 6 < nb {
                    _mm_prefetch(w_ptr.add((i + 6) * 66) as *const i8, _MM_HINT_T1);
                }
                let d = f16_to_f32_hw((blk as *const u16).read_unaligned()) * (y.get_unchecked(i).d * 0.125f32);
                let q8_ptr = y.get_unchecked(i).qs.as_ptr();
                let mut sumi0 = zero;
                let mut sumi1 = zero;

                macro_rules! step_p {
                    ($p:expr, $sum:ident) => {
                        let (w, s_mask, la, lb) = decode_iq2_xxs_pair_raw::<false>(blk.add(2 + $p * 16));
                        let q8 = _mm512_loadu_si512(q8_ptr.add($p * 64) as *const __m512i);
                        let p16 = _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q8, s_mask, zero, q8));
                        $sum = dpwssd_epi32($sum, p16, pack_sc2_i16(la as i16, lb as i16));
                    };
                }
                step_p!(0, sumi0);
                step_p!(1, sumi1);
                step_p!(2, sumi0);
                step_p!(3, sumi1);
                let s256 = fold512_to_256(_mm512_add_epi32(sumi0, sumi1));
                accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(s256), accumf);
            }
            hsum_ps_256(accumf)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX-512/BMI2 support and ptr is valid for 16 readable bytes.
    unsafe fn decode_iq2_xxs_pair_nosc<const GATHER: bool>(ptr: *const u8) -> (__m512i, u64, u32, u32) {
        // SAFETY: caller ensures AVX-512/BMI2 support and ptr is valid for 16 readable bytes.
        unsafe {
            let aux0_a = (ptr as *const u32).read_unaligned();
            let aux1_a = (ptr.add(4) as *const u32).read_unaligned();
            let aux0_b = (ptr.add(8) as *const u32).read_unaligned();
            let aux1_b = (ptr.add(12) as *const u32).read_unaligned();

            let g = if GATHER {
                let idx8 = _mm256_cvtepu8_epi32(_mm_set_epi32(0, 0, aux0_b as i32, aux0_a as i32));
                _mm512_i32gather_epi64::<8>(idx8, IQ2XXS_GRID.as_ptr() as *const i64)
            } else {
                let a8 = aux0_a.to_le_bytes();
                let b8 = aux0_b.to_le_bytes();
                _mm512_set_epi64(
                    *IQ2XXS_GRID.get_unchecked(b8[3] as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(b8[2] as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(b8[1] as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(b8[0] as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(a8[3] as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(a8[2] as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(a8[1] as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(a8[0] as usize) as i64,
                )
            };
            let packed56 = ((aux1_a & 0x0fff_ffff) as u64) | (((aux1_b & 0x0fff_ffff) as u64) << 28);
            let mask64 = parity_signs_u64(_pdep_u64(packed56, 0x7f7f_7f7f_7f7f_7f7f_u64));
            (g, mask64, aux1_a >> 28, aux1_b >> 28)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    fn pack_iq2xxs_4sc_zmm(
        s0: u32,
        s1: u32,
        s2: u32,
        s3: u32,
        one8: __m128i,
        shuf_s01: __m256i,
    ) -> __m512i {
        let s4 = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        let sr = _mm_cvtsi32_si128(s4 as i32);
        let sc_odd = _mm_or_si128(_mm_add_epi8(sr, sr), one8);
        _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
            _mm256_broadcastsi128_si256(sc_odd),
            shuf_s01,
        ))
    }

    macro_rules! fence_row_ptr {
        ($prev:expr, $ptr:expr) => {{
            let mut p = $ptr;
            core::arch::asm!(
                "/* {0} {1} */",
                in(ymm_reg) $prev,
                inout(reg) p,
                options(nomem, nostack, preserves_flags),
            );
            p
        }};
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX-512 VNNI/BMI2 support and blk points to a valid 66-byte IQ2_XXS block.
    unsafe fn eval_iq2_xxs_blk_m1<const GATHER: bool>(
        blk: *const u8,
        q0: __m512i,
        q1: __m512i,
        q2: __m512i,
        q3: __m512i,
        zero: __m512i,
        one8: __m128i,
        shuf_s01: __m256i,
    ) -> __m256i {
        // SAFETY: caller ensures AVX-512 VNNI/BMI2 support and blk points to a valid 66-byte IQ2_XXS block.
        unsafe {
            let (w0, m0, s0, s1) = decode_iq2_xxs_pair_nosc::<GATHER>(blk.add(2));
            let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
            let (w1, m1, s2, s3) = decode_iq2_xxs_pair_nosc::<GATHER>(blk.add(18));
            let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
            let sc01 = pack_iq2xxs_4sc_zmm(s0, s1, s2, s3, one8, shuf_s01);
            let az01 = _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc01);

            let (w2, m2, s4, s5) = decode_iq2_xxs_pair_nosc::<GATHER>(blk.add(34));
            let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
            let (w3, m3, s6, s7) = decode_iq2_xxs_pair_nosc::<GATHER>(blk.add(50));
            let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
            let sc23 = pack_iq2xxs_4sc_zmm(s4, s5, s6, s7, one8, shuf_s01);
            let az = _mm512_add_epi32(az01, _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc23));
            fold512_to_256(az)
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y/out bounds.
    pub unsafe fn matmul_iq2_xxs_m1_2rows<const GATHER: bool>(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        y: &[BlockQ8K],
        out: *mut f32,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y/out bounds.
        unsafe {
            let nb = y.len();
            let zero = _mm512_setzero_si512();
            let one8 = _mm_set1_epi8(1);
            let shuf_s01 = _mm256_setr_epi8(
                0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 2,
                1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3,
            );
            let mut r = row_start;
            while r + 3 < row_end {
                let r0 = mat_bytes.as_ptr().add(r * row_bytes);
                let r1 = mat_bytes.as_ptr().add((r + 1) * row_bytes);
                let r2 = mat_bytes.as_ptr().add((r + 2) * row_bytes);
                let r3 = mat_bytes.as_ptr().add((r + 3) * row_bytes);
                let mut sum4 = _mm_setzero_ps();
                for i in 0..nb {
                    let b0 = r0.add(i * 66);
                    let b1 = r1.add(i * 66);
                    let b2 = r2.add(i * 66);
                    let b3 = r3.add(i * 66);
                    if i + 4 < nb {
                        let off = (i + 4) * 66;
                        _mm_prefetch(r0.add(off) as *const i8, _MM_HINT_T1);
                        _mm_prefetch(r1.add(off) as *const i8, _MM_HINT_T1);
                        _mm_prefetch(r2.add(off) as *const i8, _MM_HINT_T1);
                        _mm_prefetch(r3.add(off) as *const i8, _MM_HINT_T1);
                    } else if r + 7 < row_end {
                        let ni = i + 4 - nb;
                        if ni < nb {
                            let off = ni * 66;
                            let nr0 = mat_bytes.as_ptr().add((r + 4) * row_bytes);
                            _mm_prefetch(nr0.add(off) as *const i8, _MM_HINT_T1);
                            _mm_prefetch(nr0.add(row_bytes + off) as *const i8, _MM_HINT_T1);
                            _mm_prefetch(nr0.add(2 * row_bytes + off) as *const i8, _MM_HINT_T1);
                            _mm_prefetch(nr0.add(3 * row_bytes + off) as *const i8, _MM_HINT_T1);
                        }
                    }
                    let yb = y.get_unchecked(i);
                    let q8_ptr = yb.qs.as_ptr();
                    let q0 = _mm512_loadu_si512(q8_ptr as *const __m512i);
                    let q1 = _mm512_loadu_si512(q8_ptr.add(64) as *const __m512i);
                    let q2 = _mm512_loadu_si512(q8_ptr.add(128) as *const __m512i);
                    let q3 = _mm512_loadu_si512(q8_ptr.add(192) as *const __m512i);

                    let a0 = eval_iq2_xxs_blk_m1::<GATHER>(b0, q0, q1, q2, q3, zero, one8, shuf_s01);
                    let b1f = fence_row_ptr!(a0, b1);
                    let a1 = eval_iq2_xxs_blk_m1::<GATHER>(b1f, q0, q1, q2, q3, zero, one8, shuf_s01);
                    let b2f = fence_row_ptr!(a1, b2);
                    let a2 = eval_iq2_xxs_blk_m1::<GATHER>(b2f, q0, q1, q2, q3, zero, one8, shuf_s01);
                    let b3f = fence_row_ptr!(a2, b3);
                    let a3 = eval_iq2_xxs_blk_m1::<GATHER>(b3f, q0, q1, q2, q3, zero, one8, shuf_s01);
                    let tot4 = hsum256_4x_epi32(a0, a1, a2, a3);
                    let dh = [
                        (b0 as *const u16).read_unaligned(),
                        (b1 as *const u16).read_unaligned(),
                        (b2 as *const u16).read_unaligned(),
                        (b3 as *const u16).read_unaligned(),
                    ];
                    let d4 = _mm_mul_ps(
                        _mm_cvtph_ps(_mm_loadl_epi64(dh.as_ptr() as *const __m128i)),
                        _mm_set1_ps(yb.d * 0.125f32),
                    );
                    sum4 = _mm_fmadd_ps(d4, _mm_cvtepi32_ps(tot4), sum4);
                }
                _mm_storeu_ps(out.add(r - row_start), sum4);
                r += 4;
            }
            while r < row_end {
                let row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
                *out.add(r - row_start) = dot_iq2_xxs_m1(row, y);
                r += 1;
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/packed/out_ptr bounds.
    pub unsafe fn matmul_iq2_xxs_raw_mt<const M: usize, const GATHER: bool>(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        packed: *const BlockQ8K,
        nb: usize,
        out_ptr: *mut f32,
        out_stride: usize,
        out_row_base: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/packed/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let zero256 = _mm256_setzero_si256();
            let one8 = _mm_set1_epi8(1);
            let shuf_s01 = _mm256_setr_epi8(
                0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 2,
                1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3,
            );
            let mut r = row_start;
            if M == 2 {
                while r + 1 < row_end {
                    let w0_ptr = mat_bytes.as_ptr().add(r * row_bytes);
                    let w1_ptr = mat_bytes.as_ptr().add((r + 1) * row_bytes);
                    let mut sum4 = _mm_setzero_ps();
                    for i in 0..nb {
                        let blk0 = w0_ptr.add(i * 66);
                        let blk1 = w1_ptr.add(i * 66);
                        if i + 4 < nb {
                            let off = (i + 4) * 66;
                            _mm_prefetch(w0_ptr.add(off) as *const i8, _MM_HINT_T1);
                            _mm_prefetch(w1_ptr.add(off) as *const i8, _MM_HINT_T1);
                        } else if r + 3 < row_end {
                            let ni = i + 4 - nb;
                            if ni < nb {
                                let off = ni * 66;
                                let nw0 = mat_bytes.as_ptr().add((r + 2) * row_bytes);
                                _mm_prefetch(nw0.add(off) as *const i8, _MM_HINT_T1);
                                _mm_prefetch(nw0.add(row_bytes + off) as *const i8, _MM_HINT_T1);
                            }
                        }
                        let y_blk = packed.add(i * 2);
                        let p0 = (*y_blk).qs.as_ptr();
                        let p1 = (*y_blk.add(1)).qs.as_ptr();

                        let q0_0 = _mm512_loadu_si512(p0 as *const __m512i);
                        let q1_0 = _mm512_loadu_si512(p0.add(64) as *const __m512i);
                        let q0_1 = _mm512_loadu_si512(p1 as *const __m512i);
                        let q1_1 = _mm512_loadu_si512(p1.add(64) as *const __m512i);

                        let (w0, m0, s0, s1) = decode_iq2_xxs_pair_nosc::<GATHER>(blk0.add(2));
                        let (w1, m1, s2, s3) = decode_iq2_xxs_pair_nosc::<GATHER>(blk0.add(18));
                        let sc01 = pack_iq2xxs_4sc_zmm(s0, s1, s2, s3, one8, shuf_s01);
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0_0, m0, zero, q0_0));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1_0, m1, zero, q1_0));
                        let mut a0_0 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc01));
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0_1, m0, zero, q0_1));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1_1, m1, zero, q1_1));
                        let mut a0_1 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc01));

                        let blk1_a = fence_row_ptr!(a0_1, blk1);
                        let (w0, m0, s0, s1) = decode_iq2_xxs_pair_nosc::<GATHER>(blk1_a.add(2));
                        let (w1, m1, s2, s3) = decode_iq2_xxs_pair_nosc::<GATHER>(blk1_a.add(18));
                        let sc01 = pack_iq2xxs_4sc_zmm(s0, s1, s2, s3, one8, shuf_s01);
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0_0, m0, zero, q0_0));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1_0, m1, zero, q1_0));
                        let mut a1_0 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc01));
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0_1, m0, zero, q0_1));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1_1, m1, zero, q1_1));
                        let mut a1_1 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc01));

                        let q2_0 = _mm512_loadu_si512(p0.add(128) as *const __m512i);
                        let q3_0 = _mm512_loadu_si512(p0.add(192) as *const __m512i);
                        let q2_1 = _mm512_loadu_si512(p1.add(128) as *const __m512i);
                        let q3_1 = _mm512_loadu_si512(p1.add(192) as *const __m512i);

                        let blk0_b = fence_row_ptr!(a1_1, blk0);
                        let (w2, m2, s4, s5) = decode_iq2_xxs_pair_nosc::<GATHER>(blk0_b.add(34));
                        let (w3, m3, s6, s7) = decode_iq2_xxs_pair_nosc::<GATHER>(blk0_b.add(50));
                        let sc23 = pack_iq2xxs_4sc_zmm(s4, s5, s6, s7, one8, shuf_s01);
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2_0, m2, zero, q2_0));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3_0, m3, zero, q3_0));
                        a0_0 = _mm256_add_epi32(a0_0, fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc23)));
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2_1, m2, zero, q2_1));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3_1, m3, zero, q3_1));
                        a0_1 = _mm256_add_epi32(a0_1, fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc23)));

                        let blk1_b = fence_row_ptr!(a0_1, blk1);
                        let (w2, m2, s4, s5) = decode_iq2_xxs_pair_nosc::<GATHER>(blk1_b.add(34));
                        let (w3, m3, s6, s7) = decode_iq2_xxs_pair_nosc::<GATHER>(blk1_b.add(50));
                        let sc23 = pack_iq2xxs_4sc_zmm(s4, s5, s6, s7, one8, shuf_s01);
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2_0, m2, zero, q2_0));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3_0, m3, zero, q3_0));
                        a1_0 = _mm256_add_epi32(a1_0, fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc23)));
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2_1, m2, zero, q2_1));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3_1, m3, zero, q3_1));
                        a1_1 = _mm256_add_epi32(a1_1, fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc23)));

                        let tot4 = hsum256_4x_epi32(a0_0, a0_1, a1_0, a1_1);
                        let wd0 = f16_to_f32_hw((blk0 as *const u16).read_unaligned()) * 0.125f32;
                        let wd1 = f16_to_f32_hw((blk1 as *const u16).read_unaligned()) * 0.125f32;
                        let d0 = (*y_blk).d;
                        let d1 = (*y_blk.add(1)).d;
                        let wd4 = _mm_set_ps(wd1, wd1, wd0, wd0);
                        let d4 = _mm_set_ps(d1, d0, d1, d0);
                        sum4 = _mm_fmadd_ps(_mm_mul_ps(wd4, d4), _mm_cvtepi32_ps(tot4), sum4);
                    }
                    let ro = r - out_row_base;
                    let mut s = [0.0f32; 4];
                    _mm_storeu_ps(s.as_mut_ptr(), sum4);
                    *out_ptr.add(ro) = s[0];
                    *out_ptr.add(out_stride + ro) = s[1];
                    *out_ptr.add(ro + 1) = s[2];
                    *out_ptr.add(out_stride + ro + 1) = s[3];
                    r += 2;
                }
            }
            for r in r..row_end {
                let w_ptr = mat_bytes.as_ptr().add(r * row_bytes);
                let mut sum_lo = _mm_setzero_ps();
                let mut sum_hi = _mm_setzero_ps();
                for i in 0..nb {
                    let blk = w_ptr.add(i * 66);
                    if i + 4 < nb {
                        _mm_prefetch(w_ptr.add((i + 4) * 66) as *const i8, _MM_HINT_T1);
                    } else if r + 1 < row_end {
                        let ni = i + 4 - nb;
                        if ni < nb {
                            _mm_prefetch(
                                mat_bytes.as_ptr().add((r + 1) * row_bytes + ni * 66) as *const i8,
                                _MM_HINT_T1,
                            );
                        }
                    }
                    let wd = f16_to_f32_hw((blk as *const u16).read_unaligned()) * 0.125f32;
                    let y_blk = packed.add(i * M);

                    let (w0, m0, s0, s1) = decode_iq2_xxs_pair_nosc::<GATHER>(blk.add(2));
                    let (w1, m1, s2, s3) = decode_iq2_xxs_pair_nosc::<GATHER>(blk.add(18));
                    let sc01 = pack_iq2xxs_4sc_zmm(s0, s1, s2, s3, one8, shuf_s01);
                    let mut acc = [zero256; M];
                    for t in 0..M {
                        let p0 = (*y_blk.add(t)).qs.as_ptr();
                        let q0 = _mm512_loadu_si512(p0 as *const __m512i);
                        let q1 = _mm512_loadu_si512(p0.add(64) as *const __m512i);
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                        acc[t] = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc01));
                    }

                    let (w2, m2, s4, s5) = decode_iq2_xxs_pair_nosc::<GATHER>(blk.add(34));
                    let (w3, m3, s6, s7) = decode_iq2_xxs_pair_nosc::<GATHER>(blk.add(50));
                    let sc23 = pack_iq2xxs_4sc_zmm(s4, s5, s6, s7, one8, shuf_s01);
                    for t in 0..M {
                        let p0 = (*y_blk.add(t)).qs.as_ptr();
                        let q2 = _mm512_loadu_si512(p0.add(128) as *const __m512i);
                        let q3 = _mm512_loadu_si512(p0.add(192) as *const __m512i);
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                        let a23 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc23));
                        acc[t] = _mm256_add_epi32(acc[t], a23);
                    }

                    let wd4 = _mm_set1_ps(wd);
                    let tot_lo = hsum256_4x_epi32(
                        acc[0],
                        acc[1],
                        if M > 2 { acc[2] } else { zero256 },
                        if M > 3 { acc[3] } else { zero256 },
                    );
                    let d_lo = _mm_set_ps(
                        if M > 3 { (*y_blk.add(3)).d } else { 0.0 },
                        if M > 2 { (*y_blk.add(2)).d } else { 0.0 },
                        (*y_blk.add(1)).d,
                        (*y_blk).d,
                    );
                    sum_lo = _mm_fmadd_ps(_mm_mul_ps(wd4, d_lo), _mm_cvtepi32_ps(tot_lo), sum_lo);
                    if M > 4 {
                        let tot_hi = hsum256_4x_epi32(
                            acc[4],
                            if M > 5 { acc[5] } else { zero256 },
                            if M > 6 { acc[6] } else { zero256 },
                            if M > 7 { acc[7] } else { zero256 },
                        );
                        let d_hi = _mm_set_ps(
                            if M > 7 { (*y_blk.add(7)).d } else { 0.0 },
                            if M > 6 { (*y_blk.add(6)).d } else { 0.0 },
                            if M > 5 { (*y_blk.add(5)).d } else { 0.0 },
                            (*y_blk.add(4)).d,
                        );
                        sum_hi = _mm_fmadd_ps(_mm_mul_ps(wd4, d_hi), _mm_cvtepi32_ps(tot_hi), sum_hi);
                    }
                }
                let ro = r - out_row_base;
                let mut lo = [0.0f32; 4];
                _mm_storeu_ps(lo.as_mut_ptr(), sum_lo);
                *out_ptr.add(ro) = lo[0];
                *out_ptr.add(out_stride + ro) = lo[1];
                if M > 2 {
                    *out_ptr.add(2 * out_stride + ro) = lo[2];
                }
                if M > 3 {
                    *out_ptr.add(3 * out_stride + ro) = lo[3];
                }
                if M > 4 {
                    let mut hi = [0.0f32; 4];
                    _mm_storeu_ps(hi.as_mut_ptr(), sum_hi);
                    *out_ptr.add(4 * out_stride + ro) = hi[0];
                    if M > 5 {
                        *out_ptr.add(5 * out_stride + ro) = hi[1];
                    }
                    if M > 6 {
                        *out_ptr.add(6 * out_stride + ro) = hi[2];
                    }
                    if M > 7 {
                        *out_ptr.add(7 * out_stride + ro) = hi[3];
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and matching raw_w/y_rows/out lengths.
    pub unsafe fn dot_iq2_xxs_mt(raw_w: &[u8], y_rows: &[&[BlockQ8K]], out: &mut [f32]) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and matching raw_w/y_rows/out lengths.
        unsafe {
            let m_tok = y_rows.len();
            let nb = y_rows[0].len();
            let zero = _mm512_setzero_si512();
            let w_ptr = raw_w.as_ptr();
            let mut sumf = [0.0f32; 32];

            for i in 0..nb {
                let blk = w_ptr.add(i * 66);
                let wd = f16_to_f32_hw((blk as *const u16).read_unaligned()) * 0.125f32;
                let mut w_arr = [zero; 4];
                let mut m_arr = [0u64; 4];
                let mut s_arr = [zero; 4];
                for p in 0..4 {
                    let (w, m, s) = decode_iq2_xxs_pair::<false>(blk.add(2 + p * 16));
                    w_arr[p] = w;
                    m_arr[p] = m;
                    s_arr[p] = s;
                }
                for t in 0..m_tok {
                    let yb = y_rows.get_unchecked(t).get_unchecked(i);
                    let q8_ptr = yb.qs.as_ptr();
                    let mut acc = zero;
                    for p in 0..4 {
                        let q8 = _mm512_loadu_si512(q8_ptr.add(p * 64) as *const __m512i);
                        let q8s = _mm512_mask_sub_epi8(q8, m_arr[p], zero, q8);
                        let dp = dpbusd_epi32(zero, w_arr[p], q8s);
                        acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(dp, s_arr[p]));
                    }
                    sumf[t] = (wd * yb.d).mul_add(hsum_epi32(acc) as f32, sumf[t]);
                }
            }
            for t in 0..m_tok {
                *out.get_unchecked_mut(t) = sumf[t];
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX-512/AVX2 support and q_ptr is valid for 8 readable u16 values.
    unsafe fn decode_iq2_xs_pair<const GATHER: bool>(q_ptr: *const u16, sc_pair: u16) -> (__m512i, u64, __m512i) {
        // SAFETY: caller ensures AVX-512/AVX2 support and q_ptr is valid for 8 readable u16 values.
        unsafe {
            let q128 = _mm_loadu_si128(q_ptr as *const __m128i);
            let g = if GATHER {
                let idx8 = _mm256_and_si256(_mm256_cvtepu16_epi32(q128), _mm256_set1_epi32(511));
                _mm512_i32gather_epi64::<8>(idx8, IQ2XS_GRID.as_ptr() as *const i64)
            } else {
                let mut qs = [0u16; 8];
                core::ptr::copy_nonoverlapping(q_ptr, qs.as_mut_ptr(), 8);
                _mm512_set_epi64(
                    *IQ2XS_GRID.get_unchecked((qs[7] & 511) as usize) as i64,
                    *IQ2XS_GRID.get_unchecked((qs[6] & 511) as usize) as i64,
                    *IQ2XS_GRID.get_unchecked((qs[5] & 511) as usize) as i64,
                    *IQ2XS_GRID.get_unchecked((qs[4] & 511) as usize) as i64,
                    *IQ2XS_GRID.get_unchecked((qs[3] & 511) as usize) as i64,
                    *IQ2XS_GRID.get_unchecked((qs[2] & 511) as usize) as i64,
                    *IQ2XS_GRID.get_unchecked((qs[1] & 511) as usize) as i64,
                    *IQ2XS_GRID.get_unchecked((qs[0] & 511) as usize) as i64,
                )
            };
            let s16 = _mm_srli_epi16(q128, 9);
            let lo7 = _mm_cvtsi128_si64(_mm_packus_epi16(s16, s16)) as u64;
            let mask64 = parity_signs_u64(lo7);
            let sc_lo = _mm256_load_si256(IQ2XS_SC8_LUT.get_unchecked((sc_pair & 0xff) as usize).0.as_ptr() as *const __m256i);
            let sc_hi = _mm256_load_si256(IQ2XS_SC8_LUT.get_unchecked((sc_pair >> 8) as usize).0.as_ptr() as *const __m256i);
            let sc = _mm512_inserti64x4(_mm512_castsi256_si512(sc_lo), sc_hi, 1);
            (g, mask64, sc)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and raw_w spans y.len() * 74 bytes.
    pub unsafe fn dot_iq2_xs_m1(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and raw_w spans y.len() * 74 bytes.
        unsafe {
            let nb = y.len();
            debug_assert_eq!(raw_w.len(), nb * 74);
            let zero = _mm512_setzero_si512();
            let sc_idx = sc4_perm_idx();
            let w_ptr = raw_w.as_ptr();
            let mut accumf = _mm256_setzero_ps();

            for i in 0..nb {
                let blk = w_ptr.add(i * 74);
                if i + 6 < nb {
                    _mm_prefetch(w_ptr.add((i + 6) * 74) as *const i8, _MM_HINT_T1);
                }
                let d = f16_to_f32_hw((blk as *const u16).read_unaligned()) * (y.get_unchecked(i).d * 0.125f32);
                let q8_ptr = y.get_unchecked(i).qs.as_ptr();
                let mut sumi0 = zero;
                let mut sumi1 = zero;

                macro_rules! step_p {
                    ($p:expr, $sum:ident) => {
                        let sc_pair = (blk.add(66 + $p * 2) as *const u16).read_unaligned();
                        let (w, s_mask) = decode_iq2_xs_pair_nosc::<false>(blk.add(2 + $p * 16) as *const u16);
                        let q8 = _mm512_loadu_si512(q8_ptr.add($p * 64) as *const __m512i);
                        let p16 = _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q8, s_mask, zero, q8));
                        let sc16 = pack_sc4_i16(
                            (2 * (sc_pair & 15) + 1) as i16,
                            (2 * ((sc_pair >> 4) & 15) + 1) as i16,
                            (2 * ((sc_pair >> 8) & 15) + 1) as i16,
                            (2 * ((sc_pair >> 12) & 15) + 1) as i16,
                            sc_idx,
                        );
                        $sum = dpwssd_epi32($sum, p16, sc16);
                    };
                }
                step_p!(0, sumi0);
                step_p!(1, sumi1);
                step_p!(2, sumi0);
                step_p!(3, sumi1);
                let s256 = fold512_to_256(_mm512_add_epi32(sumi0, sumi1));
                accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(s256), accumf);
            }
            hsum_ps_256(accumf)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX-512/AVX2 support and q_ptr is valid for 8 readable u16 values.
    unsafe fn decode_iq2_xs_pair_nosc<const GATHER: bool>(q_ptr: *const u16) -> (__m512i, u64) {
        // SAFETY: caller ensures AVX-512/AVX2 support and q_ptr is valid for 8 readable u16 values.
        unsafe {
            let q128 = _mm_loadu_si128(q_ptr as *const __m128i);
            let g = if GATHER {
                let idx8 = _mm256_and_si256(_mm256_cvtepu16_epi32(q128), _mm256_set1_epi32(511));
                _mm512_i32gather_epi64::<8>(idx8, IQ2XS_GRID.as_ptr() as *const i64)
            } else {
                let mut qs = [0u16; 8];
                core::ptr::copy_nonoverlapping(q_ptr, qs.as_mut_ptr(), 8);
                _mm512_set_epi64(
                    *IQ2XS_GRID.get_unchecked((qs[7] & 511) as usize) as i64,
                    *IQ2XS_GRID.get_unchecked((qs[6] & 511) as usize) as i64,
                    *IQ2XS_GRID.get_unchecked((qs[5] & 511) as usize) as i64,
                    *IQ2XS_GRID.get_unchecked((qs[4] & 511) as usize) as i64,
                    *IQ2XS_GRID.get_unchecked((qs[3] & 511) as usize) as i64,
                    *IQ2XS_GRID.get_unchecked((qs[2] & 511) as usize) as i64,
                    *IQ2XS_GRID.get_unchecked((qs[1] & 511) as usize) as i64,
                    *IQ2XS_GRID.get_unchecked((qs[0] & 511) as usize) as i64,
                )
            };
            let s16 = _mm_srli_epi16(q128, 9);
            let lo7 = _mm_cvtsi128_si64(_mm_packus_epi16(s16, s16)) as u64;
            (g, parity_signs_u64(lo7))
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX-512 VNNI support and blk points to a valid 74-byte IQ2_XS block.
    unsafe fn eval_iq2_xs_blk_m1<const GATHER: bool>(
        blk: *const u8,
        q0: __m512i,
        q1: __m512i,
        q2: __m512i,
        q3: __m512i,
        zero: __m512i,
        m_lo4: __m128i,
        one8: __m128i,
        shuf_sc: __m256i,
    ) -> __m256i {
        // SAFETY: caller ensures AVX-512 VNNI support and blk points to a valid 74-byte IQ2_XS block.
        unsafe {
            let sc_raw = _mm_loadl_epi64(blk.add(66) as *const __m128i);
            let s16 = _mm_unpacklo_epi8(
                _mm_and_si128(sc_raw, m_lo4),
                _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
            );
            let sc16_b = _mm_or_si128(_mm_add_epi8(s16, s16), one8);
            let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                _mm256_broadcastsi128_si256(sc16_b),
                shuf_sc,
            ));
            let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                shuf_sc,
            ));

            let (w0, m0) = decode_iq2_xs_pair_nosc::<GATHER>(blk.add(2) as *const u16);
            let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
            let (w1, m1) = decode_iq2_xs_pair_nosc::<GATHER>(blk.add(18) as *const u16);
            let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
            let az01 = _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01);

            let (w2, m2) = decode_iq2_xs_pair_nosc::<GATHER>(blk.add(34) as *const u16);
            let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
            let (w3, m3) = decode_iq2_xs_pair_nosc::<GATHER>(blk.add(50) as *const u16);
            let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
            let az = _mm512_add_epi32(az01, _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23));
            fold512_to_256(az)
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y/out bounds.
    pub unsafe fn matmul_iq2_xs_m1_2rows<const GATHER: bool>(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        y: &[BlockQ8K],
        out: *mut f32,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y/out bounds.
        unsafe {
            let nb = y.len();
            let zero = _mm512_setzero_si512();
            let m_lo4 = _mm_set1_epi8(0x0f);
            let one8 = _mm_set1_epi8(1);
            let shuf_sc = _mm256_setr_epi8(
                0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5,
                2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
            );
            let mut r = row_start;
            while r + 3 < row_end {
                let r0 = mat_bytes.as_ptr().add(r * row_bytes);
                let r1 = mat_bytes.as_ptr().add((r + 1) * row_bytes);
                let r2 = mat_bytes.as_ptr().add((r + 2) * row_bytes);
                let r3 = mat_bytes.as_ptr().add((r + 3) * row_bytes);
                let mut sum4 = _mm_setzero_ps();
                for i in 0..nb {
                    let b0 = r0.add(i * 74);
                    let b1 = r1.add(i * 74);
                    let b2 = r2.add(i * 74);
                    let b3 = r3.add(i * 74);
                    if i + 4 < nb {
                        let off = (i + 4) * 74;
                        _mm_prefetch(r0.add(off) as *const i8, _MM_HINT_T1);
                        _mm_prefetch(r1.add(off) as *const i8, _MM_HINT_T1);
                        _mm_prefetch(r2.add(off) as *const i8, _MM_HINT_T1);
                        _mm_prefetch(r3.add(off) as *const i8, _MM_HINT_T1);
                    } else if r + 7 < row_end {
                        let ni = i + 4 - nb;
                        if ni < nb {
                            let off = ni * 74;
                            let nr0 = mat_bytes.as_ptr().add((r + 4) * row_bytes);
                            _mm_prefetch(nr0.add(off) as *const i8, _MM_HINT_T1);
                            _mm_prefetch(nr0.add(row_bytes + off) as *const i8, _MM_HINT_T1);
                            _mm_prefetch(nr0.add(2 * row_bytes + off) as *const i8, _MM_HINT_T1);
                            _mm_prefetch(nr0.add(3 * row_bytes + off) as *const i8, _MM_HINT_T1);
                        }
                    }
                    let yb = y.get_unchecked(i);
                    let q8_ptr = yb.qs.as_ptr();
                    let q0 = _mm512_loadu_si512(q8_ptr as *const __m512i);
                    let q1 = _mm512_loadu_si512(q8_ptr.add(64) as *const __m512i);
                    let q2 = _mm512_loadu_si512(q8_ptr.add(128) as *const __m512i);
                    let q3 = _mm512_loadu_si512(q8_ptr.add(192) as *const __m512i);

                    let a0 = eval_iq2_xs_blk_m1::<GATHER>(b0, q0, q1, q2, q3, zero, m_lo4, one8, shuf_sc);
                    let b1f = fence_row_ptr!(a0, b1);
                    let a1 = eval_iq2_xs_blk_m1::<GATHER>(b1f, q0, q1, q2, q3, zero, m_lo4, one8, shuf_sc);
                    let b2f = fence_row_ptr!(a1, b2);
                    let a2 = eval_iq2_xs_blk_m1::<GATHER>(b2f, q0, q1, q2, q3, zero, m_lo4, one8, shuf_sc);
                    let b3f = fence_row_ptr!(a2, b3);
                    let a3 = eval_iq2_xs_blk_m1::<GATHER>(b3f, q0, q1, q2, q3, zero, m_lo4, one8, shuf_sc);
                    let tot4 = hsum256_4x_epi32(a0, a1, a2, a3);
                    let dh = [
                        (b0 as *const u16).read_unaligned(),
                        (b1 as *const u16).read_unaligned(),
                        (b2 as *const u16).read_unaligned(),
                        (b3 as *const u16).read_unaligned(),
                    ];
                    let d4 = _mm_mul_ps(
                        _mm_cvtph_ps(_mm_loadl_epi64(dh.as_ptr() as *const __m128i)),
                        _mm_set1_ps(yb.d * 0.125f32),
                    );
                    sum4 = _mm_fmadd_ps(d4, _mm_cvtepi32_ps(tot4), sum4);
                }
                _mm_storeu_ps(out.add(r - row_start), sum4);
                r += 4;
            }
            while r < row_end {
                let row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
                *out.add(r - row_start) = dot_iq2_xs_m1(row, y);
                r += 1;
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/packed/out_ptr bounds.
    pub unsafe fn matmul_iq2_xs_raw_mt<const M: usize, const GATHER: bool>(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        packed: *const BlockQ8K,
        nb: usize,
        out_ptr: *mut f32,
        out_stride: usize,
        out_row_base: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/packed/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let zero256 = _mm256_setzero_si256();
            let m_lo4 = _mm_set1_epi8(0x0f);
            let one8 = _mm_set1_epi8(1);
            let shuf_sc = _mm256_setr_epi8(
                0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5,
                2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
            );
            let mut r = row_start;
            if M == 2 {
                while r + 1 < row_end {
                    let w0_ptr = mat_bytes.as_ptr().add(r * row_bytes);
                    let w1_ptr = mat_bytes.as_ptr().add((r + 1) * row_bytes);
                    let mut sum4 = _mm_setzero_ps();
                    for i in 0..nb {
                        let blk0 = w0_ptr.add(i * 74);
                        let blk1 = w1_ptr.add(i * 74);
                        if i + 4 < nb {
                            let off = (i + 4) * 74;
                            _mm_prefetch(w0_ptr.add(off) as *const i8, _MM_HINT_T1);
                            _mm_prefetch(w1_ptr.add(off) as *const i8, _MM_HINT_T1);
                        } else if r + 3 < row_end {
                            let ni = i + 4 - nb;
                            if ni < nb {
                                let off = ni * 74;
                                let nw0 = mat_bytes.as_ptr().add((r + 2) * row_bytes);
                                _mm_prefetch(nw0.add(off) as *const i8, _MM_HINT_T1);
                                _mm_prefetch(nw0.add(row_bytes + off) as *const i8, _MM_HINT_T1);
                            }
                        }
                        let sc_raw0 = _mm_loadl_epi64(blk0.add(66) as *const __m128i);
                        let s16_0 = _mm_unpacklo_epi8(
                            _mm_and_si128(sc_raw0, m_lo4),
                            _mm_and_si128(_mm_srli_epi16(sc_raw0, 4), m_lo4),
                        );
                        let sc16_b0 = _mm_or_si128(_mm_add_epi8(s16_0, s16_0), one8);

                        let sc_raw1 = _mm_loadl_epi64(blk1.add(66) as *const __m128i);
                        let s16_1 = _mm_unpacklo_epi8(
                            _mm_and_si128(sc_raw1, m_lo4),
                            _mm_and_si128(_mm_srli_epi16(sc_raw1, 4), m_lo4),
                        );
                        let sc16_b1 = _mm_or_si128(_mm_add_epi8(s16_1, s16_1), one8);

                        let y_blk = packed.add(i * 2);
                        let p0 = (*y_blk).qs.as_ptr();
                        let p1 = (*y_blk.add(1)).qs.as_ptr();

                        let q0_0 = _mm512_loadu_si512(p0 as *const __m512i);
                        let q1_0 = _mm512_loadu_si512(p0.add(64) as *const __m512i);
                        let q0_1 = _mm512_loadu_si512(p1 as *const __m512i);
                        let q1_1 = _mm512_loadu_si512(p1.add(64) as *const __m512i);

                        let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(sc16_b0),
                            shuf_sc,
                        ));
                        let (w0, m0) = decode_iq2_xs_pair_nosc::<GATHER>(blk0.add(2) as *const u16);
                        let (w1, m1) = decode_iq2_xs_pair_nosc::<GATHER>(blk0.add(18) as *const u16);
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0_0, m0, zero, q0_0));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1_0, m1, zero, q1_0));
                        let mut a0_0 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01));
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0_1, m0, zero, q0_1));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1_1, m1, zero, q1_1));
                        let mut a0_1 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01));

                        let blk1_a = fence_row_ptr!(a0_1, blk1);
                        let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(sc16_b1),
                            shuf_sc,
                        ));
                        let (w0, m0) = decode_iq2_xs_pair_nosc::<GATHER>(blk1_a.add(2) as *const u16);
                        let (w1, m1) = decode_iq2_xs_pair_nosc::<GATHER>(blk1_a.add(18) as *const u16);
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0_0, m0, zero, q0_0));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1_0, m1, zero, q1_0));
                        let mut a1_0 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01));
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0_1, m0, zero, q0_1));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1_1, m1, zero, q1_1));
                        let mut a1_1 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01));

                        let q2_0 = _mm512_loadu_si512(p0.add(128) as *const __m512i);
                        let q3_0 = _mm512_loadu_si512(p0.add(192) as *const __m512i);
                        let q2_1 = _mm512_loadu_si512(p1.add(128) as *const __m512i);
                        let q3_1 = _mm512_loadu_si512(p1.add(192) as *const __m512i);

                        let blk0_b = fence_row_ptr!(a1_1, blk0);
                        let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b0, 8)),
                            shuf_sc,
                        ));
                        let (w2, m2) = decode_iq2_xs_pair_nosc::<GATHER>(blk0_b.add(34) as *const u16);
                        let (w3, m3) = decode_iq2_xs_pair_nosc::<GATHER>(blk0_b.add(50) as *const u16);
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2_0, m2, zero, q2_0));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3_0, m3, zero, q3_0));
                        a0_0 = _mm256_add_epi32(a0_0, fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23)));
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2_1, m2, zero, q2_1));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3_1, m3, zero, q3_1));
                        a0_1 = _mm256_add_epi32(a0_1, fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23)));

                        let blk1_b = fence_row_ptr!(a0_1, blk1);
                        let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b1, 8)),
                            shuf_sc,
                        ));
                        let (w2, m2) = decode_iq2_xs_pair_nosc::<GATHER>(blk1_b.add(34) as *const u16);
                        let (w3, m3) = decode_iq2_xs_pair_nosc::<GATHER>(blk1_b.add(50) as *const u16);
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2_0, m2, zero, q2_0));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3_0, m3, zero, q3_0));
                        a1_0 = _mm256_add_epi32(a1_0, fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23)));
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2_1, m2, zero, q2_1));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3_1, m3, zero, q3_1));
                        a1_1 = _mm256_add_epi32(a1_1, fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23)));

                        let tot4 = hsum256_4x_epi32(a0_0, a0_1, a1_0, a1_1);
                        let wd0 = f16_to_f32_hw((blk0 as *const u16).read_unaligned()) * 0.125f32;
                        let wd1 = f16_to_f32_hw((blk1 as *const u16).read_unaligned()) * 0.125f32;
                        let d0 = (*y_blk).d;
                        let d1 = (*y_blk.add(1)).d;
                        let wd4 = _mm_set_ps(wd1, wd1, wd0, wd0);
                        let d4 = _mm_set_ps(d1, d0, d1, d0);
                        sum4 = _mm_fmadd_ps(_mm_mul_ps(wd4, d4), _mm_cvtepi32_ps(tot4), sum4);
                    }
                    let ro = r - out_row_base;
                    let mut s = [0.0f32; 4];
                    _mm_storeu_ps(s.as_mut_ptr(), sum4);
                    *out_ptr.add(ro) = s[0];
                    *out_ptr.add(out_stride + ro) = s[1];
                    *out_ptr.add(ro + 1) = s[2];
                    *out_ptr.add(out_stride + ro + 1) = s[3];
                    r += 2;
                }
            }
            for r in r..row_end {
                let w_ptr = mat_bytes.as_ptr().add(r * row_bytes);
                let mut sum_lo = _mm_setzero_ps();
                let mut sum_hi = _mm_setzero_ps();
                for i in 0..nb {
                    let blk = w_ptr.add(i * 74);
                    if i + 4 < nb {
                        _mm_prefetch(w_ptr.add((i + 4) * 74) as *const i8, _MM_HINT_T1);
                    } else if r + 1 < row_end {
                        let ni = i + 4 - nb;
                        if ni < nb {
                            _mm_prefetch(
                                mat_bytes.as_ptr().add((r + 1) * row_bytes + ni * 74) as *const i8,
                                _MM_HINT_T1,
                            );
                        }
                    }
                    let wd = f16_to_f32_hw((blk as *const u16).read_unaligned()) * 0.125f32;
                    let sc_raw = _mm_loadl_epi64(blk.add(66) as *const __m128i);
                    let s16 = _mm_unpacklo_epi8(
                        _mm_and_si128(sc_raw, m_lo4),
                        _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                    );
                    let sc16_b = _mm_or_si128(_mm_add_epi8(s16, s16), one8);
                    let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(sc16_b),
                        shuf_sc,
                    ));
                    let y_blk = packed.add(i * M);

                    let (w0, m0) = decode_iq2_xs_pair_nosc::<GATHER>(blk.add(2) as *const u16);
                    let (w1, m1) = decode_iq2_xs_pair_nosc::<GATHER>(blk.add(18) as *const u16);
                    let mut acc = [zero256; M];
                    for t in 0..M {
                        let p0 = (*y_blk.add(t)).qs.as_ptr();
                        let q0 = _mm512_loadu_si512(p0 as *const __m512i);
                        let q1 = _mm512_loadu_si512(p0.add(64) as *const __m512i);
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                        acc[t] = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01));
                    }

                    let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                        shuf_sc,
                    ));
                    let (w2, m2) = decode_iq2_xs_pair_nosc::<GATHER>(blk.add(34) as *const u16);
                    let (w3, m3) = decode_iq2_xs_pair_nosc::<GATHER>(blk.add(50) as *const u16);
                    for t in 0..M {
                        let p0 = (*y_blk.add(t)).qs.as_ptr();
                        let q2 = _mm512_loadu_si512(p0.add(128) as *const __m512i);
                        let q3 = _mm512_loadu_si512(p0.add(192) as *const __m512i);
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                        let a23 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23));
                        acc[t] = _mm256_add_epi32(acc[t], a23);
                    }

                    let wd4 = _mm_set1_ps(wd);
                    let tot_lo = hsum256_4x_epi32(
                        acc[0],
                        acc[1],
                        if M > 2 { acc[2] } else { zero256 },
                        if M > 3 { acc[3] } else { zero256 },
                    );
                    let d_lo = _mm_set_ps(
                        if M > 3 { (*y_blk.add(3)).d } else { 0.0 },
                        if M > 2 { (*y_blk.add(2)).d } else { 0.0 },
                        (*y_blk.add(1)).d,
                        (*y_blk).d,
                    );
                    sum_lo = _mm_fmadd_ps(_mm_mul_ps(wd4, d_lo), _mm_cvtepi32_ps(tot_lo), sum_lo);
                    if M > 4 {
                        let tot_hi = hsum256_4x_epi32(
                            acc[4],
                            if M > 5 { acc[5] } else { zero256 },
                            if M > 6 { acc[6] } else { zero256 },
                            if M > 7 { acc[7] } else { zero256 },
                        );
                        let d_hi = _mm_set_ps(
                            if M > 7 { (*y_blk.add(7)).d } else { 0.0 },
                            if M > 6 { (*y_blk.add(6)).d } else { 0.0 },
                            if M > 5 { (*y_blk.add(5)).d } else { 0.0 },
                            (*y_blk.add(4)).d,
                        );
                        sum_hi = _mm_fmadd_ps(_mm_mul_ps(wd4, d_hi), _mm_cvtepi32_ps(tot_hi), sum_hi);
                    }
                }
                let ro = r - out_row_base;
                let mut lo = [0.0f32; 4];
                _mm_storeu_ps(lo.as_mut_ptr(), sum_lo);
                *out_ptr.add(ro) = lo[0];
                *out_ptr.add(out_stride + ro) = lo[1];
                if M > 2 {
                    *out_ptr.add(2 * out_stride + ro) = lo[2];
                }
                if M > 3 {
                    *out_ptr.add(3 * out_stride + ro) = lo[3];
                }
                if M > 4 {
                    let mut hi = [0.0f32; 4];
                    _mm_storeu_ps(hi.as_mut_ptr(), sum_hi);
                    *out_ptr.add(4 * out_stride + ro) = hi[0];
                    if M > 5 {
                        *out_ptr.add(5 * out_stride + ro) = hi[1];
                    }
                    if M > 6 {
                        *out_ptr.add(6 * out_stride + ro) = hi[2];
                    }
                    if M > 7 {
                        *out_ptr.add(7 * out_stride + ro) = hi[3];
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and matching raw_w/y_rows/out lengths.
    pub unsafe fn dot_iq2_xs_mt(raw_w: &[u8], y_rows: &[&[BlockQ8K]], out: &mut [f32]) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and matching raw_w/y_rows/out lengths.
        unsafe {
            let m_tok = y_rows.len();
            let nb = y_rows[0].len();
            let zero = _mm512_setzero_si512();
            let w_ptr = raw_w.as_ptr();
            let mut sumf = [0.0f32; 32];

            for i in 0..nb {
                let blk = w_ptr.add(i * 74);
                let wd = f16_to_f32_hw((blk as *const u16).read_unaligned()) * 0.125f32;
                let mut w_arr = [zero; 4];
                let mut m_arr = [0u64; 4];
                let mut s_arr = [zero; 4];
                for p in 0..4 {
                    let sc_pair = (blk.add(66 + p * 2) as *const u16).read_unaligned();
                    let (w, m, s) = decode_iq2_xs_pair::<false>(blk.add(2 + p * 16) as *const u16, sc_pair);
                    w_arr[p] = w;
                    m_arr[p] = m;
                    s_arr[p] = s;
                }
                for t in 0..m_tok {
                    let yb = y_rows.get_unchecked(t).get_unchecked(i);
                    let q8_ptr = yb.qs.as_ptr();
                    let mut acc = zero;
                    for p in 0..4 {
                        let q8 = _mm512_loadu_si512(q8_ptr.add(p * 64) as *const __m512i);
                        let q8s = _mm512_mask_sub_epi8(q8, m_arr[p], zero, q8);
                        let dp = dpbusd_epi32(zero, w_arr[p], q8s);
                        acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(dp, s_arr[p]));
                    }
                    sumf[t] = (wd * yb.d).mul_add(hsum_epi32(acc) as f32, sumf[t]);
                }
            }
            for t in 0..m_tok {
                *out.get_unchecked_mut(t) = sumf[t];
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX-512/BMI2 support and qs/qh cover quarter p of an IQ1_M block.
    unsafe fn iq1m_decode_pair<const GATHER: bool>(qs: *const u8, qh: *const u8, sc16: u16, p: usize) -> (__m512i, __m512i) {
        // SAFETY: caller ensures AVX-512/BMI2 support and qs/qh cover quarter p of an IQ1_M block.
        unsafe {
            const ADD_POS_DELTA: i64 = 0x0202_0202_0202_0202;

            let qh32 = (qh.add(p * 4) as *const u32).read_unaligned();
            let w0 = if GATHER {
                let q_lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qs.add(p * 8) as *const __m128i));
                let h_dup = _mm256_shuffle_epi8(
                    _mm256_set1_epi32(qh32 as i32),
                    _mm256_setr_epi8(
                        0, -1, -1, -1, 0, -1, -1, -1, 1, -1, -1, -1, 1, -1, -1, -1,
                        2, -1, -1, -1, 2, -1, -1, -1, 3, -1, -1, -1, 3, -1, -1, -1,
                    ),
                );
                let h_sh = _mm256_sllv_epi32(h_dup, _mm256_setr_epi32(8, 4, 8, 4, 8, 4, 8, 4));
                let idx8 = _mm256_or_si256(q_lo, _mm256_and_si256(h_sh, _mm256_set1_epi32(0x700)));
                _mm512_i32gather_epi64::<8>(idx8, IQ1S_GRID_8X8.as_ptr() as *const i64)
            } else {
                let q = (qs.add(p * 8) as *const u64).read_unaligned() as usize;
                let h0 = qh32 as usize;
                let h1 = (qh32 >> 8) as usize;
                let h2 = (qh32 >> 16) as usize;
                let h3 = (qh32 >> 24) as usize;

                let g0 = *IQ1S_GRID_8X8.get_unchecked((q & 0xff) | ((h0 << 8) & 0x700)) as i64;
                let g1 = *IQ1S_GRID_8X8.get_unchecked(((q >> 8) & 0xff) | ((h0 << 4) & 0x700)) as i64;
                let g2 = *IQ1S_GRID_8X8.get_unchecked(((q >> 16) & 0xff) | ((h1 << 8) & 0x700)) as i64;
                let g3 = *IQ1S_GRID_8X8.get_unchecked(((q >> 24) & 0xff) | ((h1 << 4) & 0x700)) as i64;
                let g4 = *IQ1S_GRID_8X8.get_unchecked(((q >> 32) & 0xff) | ((h2 << 8) & 0x700)) as i64;
                let g5 = *IQ1S_GRID_8X8.get_unchecked(((q >> 40) & 0xff) | ((h2 << 4) & 0x700)) as i64;
                let g6 = *IQ1S_GRID_8X8.get_unchecked(((q >> 48) & 0xff) | ((h3 << 8) & 0x700)) as i64;
                let g7 = *IQ1S_GRID_8X8.get_unchecked(((q >> 56) & 0xff) | ((h3 << 4) & 0x700)) as i64;

                _mm512_set_epi64(g7, g6, g5, g4, g3, g2, g1, g0)
            };
            let delta_bits = _pext_u32(qh32, 0x8888_8888) as u8;
            let w = _mm512_mask_or_epi64(w0, !delta_bits, w0, _mm512_set1_epi64(ADD_POS_DELTA));

            let sc_lo = _mm256_load_si256(IQ1M_SC8_LUT.get_unchecked((sc16 & 63) as usize).0.as_ptr() as *const __m256i);
            let sc_hi = _mm256_load_si256(IQ1M_SC8_LUT.get_unchecked(((sc16 >> 6) & 63) as usize).0.as_ptr() as *const __m256i);
            let sc = _mm512_inserti64x4(_mm512_castsi256_si512(sc_lo), sc_hi, 1);
            (w, sc)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX-512/BMI2 support and qs/qh cover quarter p of an IQ1_M block.
    unsafe fn iq1m_decode_pair_prescaled<const GATHER: bool>(qs: *const u8, qh: *const u8, sc16: u16, p: usize) -> __m512i {
        // SAFETY: caller ensures AVX-512/BMI2 support and qs/qh cover quarter p of an IQ1_M block.
        unsafe {
            const ADD_POS_DELTA_1: i64 = 0x0101_0101_0101_0101;

            let qh32 = (qh.add(p * 4) as *const u32).read_unaligned();
            let w0 = if GATHER {
                let q_lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qs.add(p * 8) as *const __m128i));
                let h_dup = _mm256_shuffle_epi8(
                    _mm256_set1_epi32(qh32 as i32),
                    _mm256_setr_epi8(
                        0, -1, -1, -1, 0, -1, -1, -1, 1, -1, -1, -1, 1, -1, -1, -1,
                        2, -1, -1, -1, 2, -1, -1, -1, 3, -1, -1, -1, 3, -1, -1, -1,
                    ),
                );
                let h_sh = _mm256_sllv_epi32(h_dup, _mm256_setr_epi32(8, 4, 8, 4, 8, 4, 8, 4));
                let idx8 = _mm256_or_si256(q_lo, _mm256_and_si256(h_sh, _mm256_set1_epi32(0x700)));
                _mm512_i32gather_epi64::<8>(idx8, IQ1S_GRID_4X8.as_ptr() as *const i64)
            } else {
                let q = (qs.add(p * 8) as *const u64).read_unaligned() as usize;
                let h0 = qh32 as usize;
                let h1 = (qh32 >> 8) as usize;
                let h2 = (qh32 >> 16) as usize;
                let h3 = (qh32 >> 24) as usize;

                let g0 = *IQ1S_GRID_4X8.get_unchecked((q & 0xff) | ((h0 << 8) & 0x700)) as i64;
                let g1 = *IQ1S_GRID_4X8.get_unchecked(((q >> 8) & 0xff) | ((h0 << 4) & 0x700)) as i64;
                let g2 = *IQ1S_GRID_4X8.get_unchecked(((q >> 16) & 0xff) | ((h1 << 8) & 0x700)) as i64;
                let g3 = *IQ1S_GRID_4X8.get_unchecked(((q >> 24) & 0xff) | ((h1 << 4) & 0x700)) as i64;
                let g4 = *IQ1S_GRID_4X8.get_unchecked(((q >> 32) & 0xff) | ((h2 << 8) & 0x700)) as i64;
                let g5 = *IQ1S_GRID_4X8.get_unchecked(((q >> 40) & 0xff) | ((h2 << 4) & 0x700)) as i64;
                let g6 = *IQ1S_GRID_4X8.get_unchecked(((q >> 48) & 0xff) | ((h3 << 8) & 0x700)) as i64;
                let g7 = *IQ1S_GRID_4X8.get_unchecked(((q >> 56) & 0xff) | ((h3 << 4) & 0x700)) as i64;

                _mm512_set_epi64(g7, g6, g5, g4, g3, g2, g1, g0)
            };
            let delta_bits = _pext_u32(qh32, 0x8888_8888) as u8;
            let u = _mm512_mask_or_epi64(w0, !delta_bits, w0, _mm512_set1_epi64(ADD_POS_DELTA_1));

            let sc_lo = _mm256_load_si256(IQ1M_SC16_U16_LUT.get_unchecked((sc16 & 63) as usize).0.as_ptr() as *const __m256i);
            let sc_hi = _mm256_load_si256(IQ1M_SC16_U16_LUT.get_unchecked(((sc16 >> 6) & 63) as usize).0.as_ptr() as *const __m256i);
            let sc16_z = _mm512_inserti64x4(_mm512_castsi256_si512(sc_lo), sc_hi, 1);

            let m_00ff = _mm512_set1_epi16(0x00ff);
            let pe = _mm512_mullo_epi16(_mm512_and_si512(u, m_00ff), sc16_z);
            let po = _mm512_mullo_epi16(_mm512_srli_epi16::<8>(u), sc16_z);
            _mm512_or_si512(pe, _mm512_slli_epi16::<8>(po))
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    // SAFETY: caller ensures AVX-512F/FMA support and gate/up are valid for n f32 elements.
    pub unsafe fn swiglu_clamp_inplace_avx512(gate: *mut f32, up: *const f32, n: usize, clamp: f32) {
        // SAFETY: caller ensures AVX-512F/FMA support and gate/up are valid for n f32 elements.
        unsafe {
            let v_clamp = _mm512_set1_ps(clamp);
            let v_neg_clamp = _mm512_set1_ps(-clamp);
            let v_one = _mm512_set1_ps(1.0f32);
            let v_zero = _mm512_setzero_ps();
            let v_lo = _mm512_set1_ps(-87.3f32);
            let v_hi = _mm512_set1_ps(88.0f32);
            let v_log2e = _mm512_set1_ps(1.4426950408889634f32);
            let v_ln2_hi = _mm512_set1_ps(0.693145751953125f32);
            let v_ln2_lo = _mm512_set1_ps(1.428606765330187e-6f32);
            let c6 = _mm512_set1_ps(0.0013888889f32);
            let c5 = _mm512_set1_ps(0.0083333333f32);
            let c4 = _mm512_set1_ps(0.041666667f32);
            let c3 = _mm512_set1_ps(0.16666667f32);
            let c2 = _mm512_set1_ps(0.5f32);
            let c127 = _mm512_set1_epi32(127);

            let mut i = 0usize;
            while i + 16 <= n {
                let g = _mm512_loadu_ps(gate.add(i));
                let u = _mm512_loadu_ps(up.add(i));
                let x = _mm512_min_ps(_mm512_max_ps(_mm512_sub_ps(v_zero, g), v_lo), v_hi);
                let n_i32 = _mm512_cvtps_epi32(_mm512_mul_ps(x, v_log2e));
                let n_f = _mm512_cvtepi32_ps(n_i32);
                let r = _mm512_fnmadd_ps(n_f, v_ln2_lo, _mm512_fnmadd_ps(n_f, v_ln2_hi, x));
                let mut p = _mm512_fmadd_ps(c6, r, c5);
                p = _mm512_fmadd_ps(p, r, c4);
                p = _mm512_fmadd_ps(p, r, c3);
                p = _mm512_fmadd_ps(p, r, c2);
                p = _mm512_fmadd_ps(p, r, v_one);
                p = _mm512_fmadd_ps(p, r, v_one);
                let pow2n = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_add_epi32(n_i32, c127)));
                let e = _mm512_mul_ps(p, pow2n);
                let silu = _mm512_min_ps(_mm512_div_ps(g, _mm512_add_ps(v_one, e)), v_clamp);
                let uc = _mm512_min_ps(_mm512_max_ps(u, v_neg_clamp), v_clamp);
                _mm512_storeu_ps(gate.add(i), _mm512_mul_ps(silu, uc));
                i += 16;
            }
            while i < n {
                let g = *gate.add(i);
                let silu = (g / (1.0f32 + (-g).exp())).min(clamp);
                let uc = (*up.add(i)).clamp(-clamp, clamp);
                *gate.add(i) = silu * uc;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    // SAFETY: caller ensures AVX-512F support and dst/src are valid for n non-aliasing f32 elements.
    pub unsafe fn scale_copy_f32_avx512(dst: *mut f32, src: *const f32, w: f32, n: usize) {
        // SAFETY: caller ensures AVX-512F support and dst/src are valid for n non-aliasing f32 elements.
        unsafe {
            let vw = _mm512_set1_ps(w);
            let mut i = 0usize;
            while i + 64 <= n {
                let v0 = _mm512_loadu_ps(src.add(i));
                let v1 = _mm512_loadu_ps(src.add(i + 16));
                let v2 = _mm512_loadu_ps(src.add(i + 32));
                let v3 = _mm512_loadu_ps(src.add(i + 48));
                _mm512_storeu_ps(dst.add(i), _mm512_mul_ps(v0, vw));
                _mm512_storeu_ps(dst.add(i + 16), _mm512_mul_ps(v1, vw));
                _mm512_storeu_ps(dst.add(i + 32), _mm512_mul_ps(v2, vw));
                _mm512_storeu_ps(dst.add(i + 48), _mm512_mul_ps(v3, vw));
                i += 64;
            }
            while i + 16 <= n {
                let v = _mm512_loadu_ps(src.add(i));
                _mm512_storeu_ps(dst.add(i), _mm512_mul_ps(v, vw));
                i += 16;
            }
            while i < n {
                *dst.add(i) = w * *src.add(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    // SAFETY: caller ensures AVX-512F/FMA support and dst/src are valid for n non-aliasing f32 elements.
    pub unsafe fn fmadd_scaled_f32_avx512(dst: *mut f32, src: *const f32, w: f32, n: usize) {
        // SAFETY: caller ensures AVX-512F/FMA support and dst/src are valid for n non-aliasing f32 elements.
        unsafe {
            let vw = _mm512_set1_ps(w);
            let mut i = 0usize;
            while i + 64 <= n {
                let s0 = _mm512_loadu_ps(src.add(i));
                let s1 = _mm512_loadu_ps(src.add(i + 16));
                let s2 = _mm512_loadu_ps(src.add(i + 32));
                let s3 = _mm512_loadu_ps(src.add(i + 48));
                let d0 = _mm512_loadu_ps(dst.add(i));
                let d1 = _mm512_loadu_ps(dst.add(i + 16));
                let d2 = _mm512_loadu_ps(dst.add(i + 32));
                let d3 = _mm512_loadu_ps(dst.add(i + 48));
                _mm512_storeu_ps(dst.add(i), _mm512_fmadd_ps(s0, vw, d0));
                _mm512_storeu_ps(dst.add(i + 16), _mm512_fmadd_ps(s1, vw, d1));
                _mm512_storeu_ps(dst.add(i + 32), _mm512_fmadd_ps(s2, vw, d2));
                _mm512_storeu_ps(dst.add(i + 48), _mm512_fmadd_ps(s3, vw, d3));
                i += 64;
            }
            while i + 16 <= n {
                let s = _mm512_loadu_ps(src.add(i));
                let d = _mm512_loadu_ps(dst.add(i));
                _mm512_storeu_ps(dst.add(i), _mm512_fmadd_ps(s, vw, d));
                i += 16;
            }
            while i < n {
                let p = dst.add(i);
                *p = w.mul_add(*src.add(i), *p);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX2 support; masked indices stay within 64-entry IQ1M_SC2_I16_LUT.
    unsafe fn iq1m_bias_sc_vec(sc0: u16, sc1: u16, sc2: u16, sc3: u16) -> __m256i {
        // SAFETY: caller ensures AVX2 support; masked indices stay within 64-entry IQ1M_SC2_I16_LUT.
        unsafe {
            _mm256_set_epi32(
                *IQ1M_SC2_I16_LUT.get_unchecked(((sc3 >> 6) & 63) as usize),
                *IQ1M_SC2_I16_LUT.get_unchecked((sc3 & 63) as usize),
                *IQ1M_SC2_I16_LUT.get_unchecked(((sc2 >> 6) & 63) as usize),
                *IQ1M_SC2_I16_LUT.get_unchecked((sc2 & 63) as usize),
                *IQ1M_SC2_I16_LUT.get_unchecked(((sc1 >> 6) & 63) as usize),
                *IQ1M_SC2_I16_LUT.get_unchecked((sc1 & 63) as usize),
                *IQ1M_SC2_I16_LUT.get_unchecked(((sc0 >> 6) & 63) as usize),
                *IQ1M_SC2_I16_LUT.get_unchecked((sc0 & 63) as usize),
            )
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX2 support; bsums is a 32-byte array.
    unsafe fn iq1m_bias_prod9_256(sc_v: __m256i, bsums: &[i16; 16]) -> __m256i {
        // SAFETY: caller ensures AVX2 support; bsums is a 32-byte array.
        unsafe {
            let bs_v = _mm256_loadu_si256(bsums.as_ptr() as *const __m256i);
            let prod = _mm256_madd_epi16(sc_v, bs_v);
            _mm256_add_epi32(prod, _mm256_slli_epi32(prod, 3))
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    fn hsum256_epi32(s256: __m256i) -> i32 {
        let s128 = _mm_add_epi32(_mm256_castsi256_si128(s256), _mm256_extracti128_si256(s256, 1));
        let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
        let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
        _mm_cvtsi128_si32(s32)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    fn hsum256_4x_epi32(a0: __m256i, a1: __m256i, a2: __m256i, a3: __m256i) -> __m128i {
        let h01 = _mm256_hadd_epi32(a0, a1);
        let h23 = _mm256_hadd_epi32(a2, a3);
        let h0123 = _mm256_hadd_epi32(h01, h23);
        _mm_add_epi32(
            _mm256_castsi256_si128(h0123),
            _mm256_extracti128_si256(h0123, 1),
        )
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    fn fold512_to_256(v: __m512i) -> __m256i {
        _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX2 support; bsums is a 32-byte array.
    unsafe fn iq1m_bias_sum(sc0: u16, sc1: u16, sc2: u16, sc3: u16, bsums: &[i16; 16]) -> i32 {
        // SAFETY: caller ensures AVX2 support; bsums is a 32-byte array.
        unsafe {
            hsum256_epi32(iq1m_bias_prod9_256(iq1m_bias_sc_vec(sc0, sc1, sc2, sc3), bsums))
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and raw_w spans y.len() * 56 bytes.
    pub unsafe fn dot_iq1_m_m1(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and raw_w spans y.len() * 56 bytes.
        unsafe {
            let nb = y.len();
            debug_assert_eq!(raw_w.len(), nb * 56);
            let zero = _mm512_setzero_si512();
            let sc_idx = sc4_perm_idx();
            let w_ptr = raw_w.as_ptr();
            let mut accumf = _mm256_setzero_ps();

            for i in 0..nb {
                let blk = w_ptr.add(i * 56);
                if i + 6 < nb {
                    _mm_prefetch(w_ptr.add((i + 6) * 56) as *const i8, _MM_HINT_T1);
                }
                let sc_ptr = blk.add(48) as *const u16;
                let sc0 = sc_ptr.read_unaligned();
                let sc1 = sc_ptr.add(1).read_unaligned();
                let sc2 = sc_ptr.add(2).read_unaligned();
                let sc3 = sc_ptr.add(3).read_unaligned();
                let scale_u16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
                let yb = y.get_unchecked(i);
                let d = f16_to_f32_hw(scale_u16) * (yb.d * IQ1M_DELTA);
                let qs = blk;
                let qh = blk.add(32);
                let q8_ptr = yb.qs.as_ptr();

                macro_rules! step_p {
                    ($sc:expr, $p:expr, $sum:ident) => {
                        let (w, _) = iq1m_decode_pair::<false>(qs, qh, $sc, $p);
                        let q8 = _mm512_loadu_si512(q8_ptr.add($p * 64) as *const __m512i);
                        let sc16 = pack_sc4_i16(
                            (2 * ($sc & 7) + 1) as i16,
                            (2 * (($sc >> 3) & 7) + 1) as i16,
                            (2 * (($sc >> 6) & 7) + 1) as i16,
                            (2 * (($sc >> 9) & 7) + 1) as i16,
                            sc_idx,
                        );
                        $sum = dpwssd_epi32($sum, _mm512_maddubs_epi16(w, q8), sc16);
                    };
                }
                let mut sumi0 = zero;
                let mut sumi1 = zero;
                step_p!(sc0, 0, sumi0);
                step_p!(sc1, 1, sumi1);
                step_p!(sc2, 2, sumi0);
                step_p!(sc3, 3, sumi1);
                let s256 = _mm256_sub_epi32(
                    fold512_to_256(_mm512_add_epi32(sumi0, sumi1)),
                    iq1m_bias_prod9_256(iq1m_bias_sc_vec(sc0, sc1, sc2, sc3), &yb.bsums),
                );
                accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(s256), accumf);
            }
            hsum_ps_256(accumf)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    fn iq1m_unpack_sc16_b(sc64: u64, m7: __m128i, one8: __m128i) -> __m128i {
        let sc_raw = _mm_cvtsi64_si128(sc64 as i64);
        let t0 = _mm_and_si128(sc_raw, m7);
        let t1 = _mm_and_si128(_mm_srli_epi16(sc_raw, 3), m7);
        let t2 = _mm_and_si128(_mm_srli_epi16(sc_raw, 6), m7);
        let t3 = _mm_and_si128(_mm_srli_epi16(sc_raw, 9), m7);
        let p01 = _mm_or_si128(t0, _mm_slli_epi16(t1, 8));
        let p23 = _mm_or_si128(t2, _mm_slli_epi16(t3, 8));
        let s16 = _mm_unpacklo_epi16(p01, p23);
        _mm_or_si128(_mm_add_epi8(s16, s16), one8)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: caller ensures AVX-512 VNNI/BMI2 support and blk points to a valid 56-byte IQ1_M block.
    unsafe fn eval_iq1_m_blk_m1<const GATHER: bool>(
        blk: *const u8,
        q0: __m512i,
        q1: __m512i,
        q2: __m512i,
        q3: __m512i,
        bs_v: __m256i,
        zero: __m512i,
        add2: __m512i,
        m7: __m128i,
        one8: __m128i,
        shuf_sc: __m256i,
        qh_shuf: __m256i,
        sh_v: __m256i,
        m700: __m256i,
    ) -> (__m256i, u16) {
        // SAFETY: caller ensures AVX-512 VNNI/BMI2 support and blk points to a valid 56-byte IQ1_M block.
        unsafe {
            let sc64 = (blk.add(48) as *const u64).read_unaligned();
            let su = _pext_u64(sc64, 0xf000_f000_f000_f000_u64) as u16;
            let sc16_b = iq1m_unpack_sc16_b(sc64, m7, one8);

            let qh = blk.add(32);
            let w0 = iq1m_r4_gather_pair::<GATHER>(blk, (qh as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
            let dp0 = dpbusd_epi32(zero, w0, q0);
            let mut blk1 = blk;
            if !GATHER {
                core::arch::asm!("/* {0} */", inout(reg) blk1, options(nomem, nostack, preserves_flags));
            }
            let w1 = iq1m_r4_gather_pair::<GATHER>(blk1.add(8), (blk1.add(36) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
            let dp1 = dpbusd_epi32(zero, w1, q1);
            let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                _mm256_broadcastsi128_si256(sc16_b),
                shuf_sc,
            ));
            let az01 = _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01);

            let mut blk2 = blk1;
            if !GATHER {
                core::arch::asm!("/* {0} */", inout(reg) blk2, options(nomem, nostack, preserves_flags));
            }
            let w2 = iq1m_r4_gather_pair::<GATHER>(blk2.add(16), (blk2.add(40) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
            let dp2 = dpbusd_epi32(zero, w2, q2);
            let mut blk3 = blk2;
            if !GATHER {
                core::arch::asm!("/* {0} */", inout(reg) blk3, options(nomem, nostack, preserves_flags));
            }
            let w3 = iq1m_r4_gather_pair::<GATHER>(blk3.add(24), (blk3.add(44) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
            let dp3 = dpbusd_epi32(zero, w3, q3);
            let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                shuf_sc,
            ));
            let az = _mm512_add_epi32(az01, _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23));
            let pr = _mm256_madd_epi16(_mm256_cvtepu8_epi16(sc16_b), bs_v);
            let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
            (_mm256_sub_epi32(fold512_to_256(az), bias), su)
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y/out bounds.
    pub unsafe fn matmul_iq1_m_m1_2rows<const GATHER: bool>(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        y: &[BlockQ8K],
        out: *mut f32,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y/out bounds.
        unsafe {
            let nb = y.len();
            let zero = _mm512_setzero_si512();
            let add2 = _mm512_set1_epi64(0x0202_0202_0202_0202_i64);
            let m7 = _mm_set1_epi16(7);
            let one8 = _mm_set1_epi8(1);
            let shuf_sc = _mm256_setr_epi8(
                0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5,
                2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
            );
            let qh_shuf = _mm256_setr_epi8(
                0, -1, -1, -1, 0, -1, -1, -1, 1, -1, -1, -1, 1, -1, -1, -1,
                2, -1, -1, -1, 2, -1, -1, -1, 3, -1, -1, -1, 3, -1, -1, -1,
            );
            let sh_v = _mm256_setr_epi32(8, 4, 8, 4, 8, 4, 8, 4);
            let m700 = _mm256_set1_epi32(0x700);
            let mut r = row_start;
            while r + 3 < row_end {
                let r0 = mat_bytes.as_ptr().add(r * row_bytes);
                let r1 = mat_bytes.as_ptr().add((r + 1) * row_bytes);
                let r2 = mat_bytes.as_ptr().add((r + 2) * row_bytes);
                let r3 = mat_bytes.as_ptr().add((r + 3) * row_bytes);
                let mut sum4 = _mm_setzero_ps();
                for i in 0..nb {
                    let b0 = r0.add(i * 56);
                    let b1 = r1.add(i * 56);
                    let b2 = r2.add(i * 56);
                    let b3 = r3.add(i * 56);
                    if i + 4 < nb {
                        let off = (i + 4) * 56;
                        _mm_prefetch(r0.add(off) as *const i8, _MM_HINT_T1);
                        _mm_prefetch(r1.add(off) as *const i8, _MM_HINT_T1);
                        _mm_prefetch(r2.add(off) as *const i8, _MM_HINT_T1);
                        _mm_prefetch(r3.add(off) as *const i8, _MM_HINT_T1);
                    } else if r + 7 < row_end {
                        let ni = i + 4 - nb;
                        if ni < nb {
                            let off = ni * 56;
                            let nr0 = mat_bytes.as_ptr().add((r + 4) * row_bytes);
                            _mm_prefetch(nr0.add(off) as *const i8, _MM_HINT_T1);
                            _mm_prefetch(nr0.add(row_bytes + off) as *const i8, _MM_HINT_T1);
                            _mm_prefetch(nr0.add(2 * row_bytes + off) as *const i8, _MM_HINT_T1);
                            _mm_prefetch(nr0.add(3 * row_bytes + off) as *const i8, _MM_HINT_T1);
                        }
                    }
                    let yb = y.get_unchecked(i);
                    let q8_ptr = yb.qs.as_ptr();
                    let q0 = _mm512_loadu_si512(q8_ptr as *const __m512i);
                    let q1 = _mm512_loadu_si512(q8_ptr.add(64) as *const __m512i);
                    let q2 = _mm512_loadu_si512(q8_ptr.add(128) as *const __m512i);
                    let q3 = _mm512_loadu_si512(q8_ptr.add(192) as *const __m512i);
                    let bs_v = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);

                    let (a0, su0) = eval_iq1_m_blk_m1::<GATHER>(b0, q0, q1, q2, q3, bs_v, zero, add2, m7, one8, shuf_sc, qh_shuf, sh_v, m700);
                    let b1f = fence_row_ptr!(a0, b1);
                    let (a1, su1) = eval_iq1_m_blk_m1::<GATHER>(b1f, q0, q1, q2, q3, bs_v, zero, add2, m7, one8, shuf_sc, qh_shuf, sh_v, m700);
                    let b2f = fence_row_ptr!(a1, b2);
                    let (a2, su2) = eval_iq1_m_blk_m1::<GATHER>(b2f, q0, q1, q2, q3, bs_v, zero, add2, m7, one8, shuf_sc, qh_shuf, sh_v, m700);
                    let b3f = fence_row_ptr!(a2, b3);
                    let (a3, su3) = eval_iq1_m_blk_m1::<GATHER>(b3f, q0, q1, q2, q3, bs_v, zero, add2, m7, one8, shuf_sc, qh_shuf, sh_v, m700);
                    let tot4 = hsum256_4x_epi32(a0, a1, a2, a3);
                    let dh = [su0, su1, su2, su3];
                    let d4 = _mm_mul_ps(
                        _mm_cvtph_ps(_mm_loadl_epi64(dh.as_ptr() as *const __m128i)),
                        _mm_set1_ps(yb.d * IQ1M_DELTA),
                    );
                    sum4 = _mm_fmadd_ps(d4, _mm_cvtepi32_ps(tot4), sum4);
                }
                _mm_storeu_ps(out.add(r - row_start), sum4);
                r += 4;
            }
            while r < row_end {
                let row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
                *out.add(r - row_start) = dot_iq1_m_m1(row, y);
                r += 1;
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/packed/out_ptr bounds.
    pub unsafe fn matmul_iq1_m_raw_mt<const M: usize, const GATHER: bool>(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        packed: *const BlockQ8K,
        nb: usize,
        out_ptr: *mut f32,
        out_stride: usize,
        out_row_base: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/packed/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let zero256 = _mm256_setzero_si256();
            let add2 = _mm512_set1_epi64(0x0202_0202_0202_0202_i64);
            let m7 = _mm_set1_epi16(7);
            let one8 = _mm_set1_epi8(1);
            let shuf_sc = _mm256_setr_epi8(
                0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5,
                2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
            );
            let qh_shuf = _mm256_setr_epi8(
                0, -1, -1, -1, 0, -1, -1, -1, 1, -1, -1, -1, 1, -1, -1, -1,
                2, -1, -1, -1, 2, -1, -1, -1, 3, -1, -1, -1, 3, -1, -1, -1,
            );
            let sh_v = _mm256_setr_epi32(8, 4, 8, 4, 8, 4, 8, 4);
            let m700 = _mm256_set1_epi32(0x700);
            let mut r = row_start;
            if M == 2 {
                while r + 1 < row_end {
                    let w0_ptr = mat_bytes.as_ptr().add(r * row_bytes);
                    let w1_ptr = mat_bytes.as_ptr().add((r + 1) * row_bytes);
                    let mut sum4 = _mm_setzero_ps();
                    for i in 0..nb {
                        let blk0 = w0_ptr.add(i * 56);
                        let blk1 = w1_ptr.add(i * 56);
                        if i + 4 < nb {
                            let off = (i + 4) * 56;
                            _mm_prefetch(w0_ptr.add(off) as *const i8, _MM_HINT_T1);
                            _mm_prefetch(w1_ptr.add(off) as *const i8, _MM_HINT_T1);
                        } else if r + 3 < row_end {
                            let ni = i + 4 - nb;
                            if ni < nb {
                                let off = ni * 56;
                                let nw0 = mat_bytes.as_ptr().add((r + 2) * row_bytes);
                                _mm_prefetch(nw0.add(off) as *const i8, _MM_HINT_T1);
                                _mm_prefetch(nw0.add(row_bytes + off) as *const i8, _MM_HINT_T1);
                            }
                        }
                        let sc64_0 = (blk0.add(48) as *const u64).read_unaligned();
                        let su0 = _pext_u64(sc64_0, 0xf000_f000_f000_f000_u64) as u16;
                        let sc16_b0 = iq1m_unpack_sc16_b(sc64_0, m7, one8);

                        let sc64_1 = (blk1.add(48) as *const u64).read_unaligned();
                        let su1 = _pext_u64(sc64_1, 0xf000_f000_f000_f000_u64) as u16;
                        let sc16_b1 = iq1m_unpack_sc16_b(sc64_1, m7, one8);

                        let y_blk = packed.add(i * 2);
                        let y0 = &*y_blk;
                        let y1 = &*y_blk.add(1);
                        let p0 = y0.qs.as_ptr();
                        let p1 = y1.qs.as_ptr();

                        let q0_0 = _mm512_loadu_si512(p0 as *const __m512i);
                        let q1_0 = _mm512_loadu_si512(p0.add(64) as *const __m512i);
                        let q0_1 = _mm512_loadu_si512(p1 as *const __m512i);
                        let q1_1 = _mm512_loadu_si512(p1.add(64) as *const __m512i);

                        let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(sc16_b0),
                            shuf_sc,
                        ));
                        let qh0 = blk0.add(32);
                        let w0 = iq1m_r4_gather_pair::<GATHER>(blk0, (qh0 as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                        let w1 = iq1m_r4_gather_pair::<GATHER>(blk0.add(8), (qh0.add(4) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                        let dp0 = dpbusd_epi32(zero, w0, q0_0);
                        let dp1 = dpbusd_epi32(zero, w1, q1_0);
                        let mut a0_0 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01));
                        let dp0 = dpbusd_epi32(zero, w0, q0_1);
                        let dp1 = dpbusd_epi32(zero, w1, q1_1);
                        let mut a0_1 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01));

                        let blk1_a = fence_row_ptr!(a0_1, blk1);
                        let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(sc16_b1),
                            shuf_sc,
                        ));
                        let qh1 = blk1_a.add(32);
                        let w0 = iq1m_r4_gather_pair::<GATHER>(blk1_a, (qh1 as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                        let w1 = iq1m_r4_gather_pair::<GATHER>(blk1_a.add(8), (qh1.add(4) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                        let dp0 = dpbusd_epi32(zero, w0, q0_0);
                        let dp1 = dpbusd_epi32(zero, w1, q1_0);
                        let mut a1_0 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01));
                        let dp0 = dpbusd_epi32(zero, w0, q0_1);
                        let dp1 = dpbusd_epi32(zero, w1, q1_1);
                        let mut a1_1 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01));

                        let q2_0 = _mm512_loadu_si512(p0.add(128) as *const __m512i);
                        let q3_0 = _mm512_loadu_si512(p0.add(192) as *const __m512i);
                        let q2_1 = _mm512_loadu_si512(p1.add(128) as *const __m512i);
                        let q3_1 = _mm512_loadu_si512(p1.add(192) as *const __m512i);

                        let blk0_b = fence_row_ptr!(a1_1, blk0);
                        let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b0, 8)),
                            shuf_sc,
                        ));
                        let sc16_w0 = _mm256_cvtepu8_epi16(sc16_b0);
                        let qh0 = blk0_b.add(32);
                        let w2 = iq1m_r4_gather_pair::<GATHER>(blk0_b.add(16), (qh0.add(8) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                        let w3 = iq1m_r4_gather_pair::<GATHER>(blk0_b.add(24), (qh0.add(12) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                        let dp2 = dpbusd_epi32(zero, w2, q2_0);
                        let dp3 = dpbusd_epi32(zero, w3, q3_0);
                        let a23 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23));
                        let bs0 = _mm256_loadu_si256(y0.bsums.as_ptr() as *const __m256i);
                        let pr = _mm256_madd_epi16(sc16_w0, bs0);
                        let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
                        a0_0 = _mm256_sub_epi32(_mm256_add_epi32(a0_0, a23), bias);
                        let dp2 = dpbusd_epi32(zero, w2, q2_1);
                        let dp3 = dpbusd_epi32(zero, w3, q3_1);
                        let a23 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23));
                        let bs1 = _mm256_loadu_si256(y1.bsums.as_ptr() as *const __m256i);
                        let pr = _mm256_madd_epi16(sc16_w0, bs1);
                        let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
                        a0_1 = _mm256_sub_epi32(_mm256_add_epi32(a0_1, a23), bias);

                        let blk1_b = fence_row_ptr!(a0_1, blk1);
                        let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b1, 8)),
                            shuf_sc,
                        ));
                        let sc16_w1 = _mm256_cvtepu8_epi16(sc16_b1);
                        let qh1 = blk1_b.add(32);
                        let w2 = iq1m_r4_gather_pair::<GATHER>(blk1_b.add(16), (qh1.add(8) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                        let w3 = iq1m_r4_gather_pair::<GATHER>(blk1_b.add(24), (qh1.add(12) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                        let dp2 = dpbusd_epi32(zero, w2, q2_0);
                        let dp3 = dpbusd_epi32(zero, w3, q3_0);
                        let a23 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23));
                        let pr = _mm256_madd_epi16(sc16_w1, bs0);
                        let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
                        a1_0 = _mm256_sub_epi32(_mm256_add_epi32(a1_0, a23), bias);
                        let dp2 = dpbusd_epi32(zero, w2, q2_1);
                        let dp3 = dpbusd_epi32(zero, w3, q3_1);
                        let a23 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23));
                        let pr = _mm256_madd_epi16(sc16_w1, bs1);
                        let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
                        a1_1 = _mm256_sub_epi32(_mm256_add_epi32(a1_1, a23), bias);

                        let tot4 = hsum256_4x_epi32(a0_0, a0_1, a1_0, a1_1);
                        let wd0 = f16_to_f32_hw(su0) * IQ1M_DELTA;
                        let wd1 = f16_to_f32_hw(su1) * IQ1M_DELTA;
                        let wd4 = _mm_set_ps(wd1, wd1, wd0, wd0);
                        let d4 = _mm_set_ps(y1.d, y0.d, y1.d, y0.d);
                        sum4 = _mm_fmadd_ps(_mm_mul_ps(wd4, d4), _mm_cvtepi32_ps(tot4), sum4);
                    }
                    let ro = r - out_row_base;
                    let mut s = [0.0f32; 4];
                    _mm_storeu_ps(s.as_mut_ptr(), sum4);
                    *out_ptr.add(ro) = s[0];
                    *out_ptr.add(out_stride + ro) = s[1];
                    *out_ptr.add(ro + 1) = s[2];
                    *out_ptr.add(out_stride + ro + 1) = s[3];
                    r += 2;
                }
            }
            for r in r..row_end {
                let w_ptr = mat_bytes.as_ptr().add(r * row_bytes);
                let mut sum_lo = _mm_setzero_ps();
                let mut sum_hi = _mm_setzero_ps();
                for i in 0..nb {
                    let blk = w_ptr.add(i * 56);
                    if i + 4 < nb {
                        _mm_prefetch(w_ptr.add((i + 4) * 56) as *const i8, _MM_HINT_T1);
                    } else if r + 1 < row_end {
                        let ni = i + 4 - nb;
                        if ni < nb {
                            _mm_prefetch(
                                mat_bytes.as_ptr().add((r + 1) * row_bytes + ni * 56) as *const i8,
                                _MM_HINT_T1,
                            );
                        }
                    }
                    let sc64 = (blk.add(48) as *const u64).read_unaligned();
                    let su = _pext_u64(sc64, 0xf000_f000_f000_f000_u64) as u16;
                    let wd = f16_to_f32_hw(su) * IQ1M_DELTA;
                    let sc16_b = iq1m_unpack_sc16_b(sc64, m7, one8);
                    let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(sc16_b),
                        shuf_sc,
                    ));
                    let qh = blk.add(32);
                    let y_blk = packed.add(i * M);

                    let w0 = iq1m_r4_gather_pair::<GATHER>(blk, (qh as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                    let w1 = iq1m_r4_gather_pair::<GATHER>(blk.add(8), (qh.add(4) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                    let mut acc = [zero256; M];
                    for t in 0..M {
                        let p0 = (*y_blk.add(t)).qs.as_ptr();
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_loadu_si512(p0 as *const __m512i));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_loadu_si512(p0.add(64) as *const __m512i));
                        acc[t] = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01));
                    }

                    let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                        shuf_sc,
                    ));
                    let sc16_w = _mm256_cvtepu8_epi16(sc16_b);
                    let w2 = iq1m_r4_gather_pair::<GATHER>(blk.add(16), (qh.add(8) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                    let w3 = iq1m_r4_gather_pair::<GATHER>(blk.add(24), (qh.add(12) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                    for t in 0..M {
                        let yt = &*y_blk.add(t);
                        let p0 = yt.qs.as_ptr();
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_loadu_si512(p0.add(128) as *const __m512i));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_loadu_si512(p0.add(192) as *const __m512i));
                        let a23 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23));
                        let pr = _mm256_madd_epi16(sc16_w, _mm256_loadu_si256(yt.bsums.as_ptr() as *const __m256i));
                        let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
                        acc[t] = _mm256_sub_epi32(_mm256_add_epi32(acc[t], a23), bias);
                    }

                    let wd4 = _mm_set1_ps(wd);
                    let tot_lo = hsum256_4x_epi32(
                        acc[0],
                        acc[1],
                        if M > 2 { acc[2] } else { zero256 },
                        if M > 3 { acc[3] } else { zero256 },
                    );
                    let d_lo = _mm_set_ps(
                        if M > 3 { (*y_blk.add(3)).d } else { 0.0 },
                        if M > 2 { (*y_blk.add(2)).d } else { 0.0 },
                        (*y_blk.add(1)).d,
                        (*y_blk).d,
                    );
                    sum_lo = _mm_fmadd_ps(_mm_mul_ps(wd4, d_lo), _mm_cvtepi32_ps(tot_lo), sum_lo);
                    if M > 4 {
                        let tot_hi = hsum256_4x_epi32(
                            acc[4],
                            if M > 5 { acc[5] } else { zero256 },
                            if M > 6 { acc[6] } else { zero256 },
                            if M > 7 { acc[7] } else { zero256 },
                        );
                        let d_hi = _mm_set_ps(
                            if M > 7 { (*y_blk.add(7)).d } else { 0.0 },
                            if M > 6 { (*y_blk.add(6)).d } else { 0.0 },
                            if M > 5 { (*y_blk.add(5)).d } else { 0.0 },
                            (*y_blk.add(4)).d,
                        );
                        sum_hi = _mm_fmadd_ps(_mm_mul_ps(wd4, d_hi), _mm_cvtepi32_ps(tot_hi), sum_hi);
                    }
                }
                let ro = r - out_row_base;
                let mut lo = [0.0f32; 4];
                _mm_storeu_ps(lo.as_mut_ptr(), sum_lo);
                *out_ptr.add(ro) = lo[0];
                *out_ptr.add(out_stride + ro) = lo[1];
                if M > 2 {
                    *out_ptr.add(2 * out_stride + ro) = lo[2];
                }
                if M > 3 {
                    *out_ptr.add(3 * out_stride + ro) = lo[3];
                }
                if M > 4 {
                    let mut hi = [0.0f32; 4];
                    _mm_storeu_ps(hi.as_mut_ptr(), sum_hi);
                    *out_ptr.add(4 * out_stride + ro) = hi[0];
                    if M > 5 {
                        *out_ptr.add(5 * out_stride + ro) = hi[1];
                    }
                    if M > 6 {
                        *out_ptr.add(6 * out_stride + ro) = hi[2];
                    }
                    if M > 7 {
                        *out_ptr.add(7 * out_stride + ro) = hi[3];
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and matching raw_w/y_rows/out lengths.
    pub unsafe fn dot_iq1_m_mt(raw_w: &[u8], y_rows: &[&[BlockQ8K]], out: &mut [f32]) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and matching raw_w/y_rows/out lengths.
        unsafe {
            let m_tok = y_rows.len();
            let nb = y_rows[0].len();
            let zero = _mm512_setzero_si512();
            let w_ptr = raw_w.as_ptr();
            let mut sumf = [0.0f32; 32];

            for i in 0..nb {
                let blk = w_ptr.add(i * 56);
                if i + 2 < nb {
                    _mm_prefetch(w_ptr.add((i + 2) * 56) as *const i8, _MM_HINT_T1);
                }
                let sc_ptr = blk.add(48) as *const u16;
                let (sc0, sc1, sc2, sc3) = (sc_ptr.read_unaligned(), sc_ptr.add(1).read_unaligned(), sc_ptr.add(2).read_unaligned(), sc_ptr.add(3).read_unaligned());
                let scale_u16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
                let wd = f16_to_f32_hw(scale_u16) * IQ1M_DELTA;
                let qs = blk;
                let qh = blk.add(32);

                let (w0, s0) = iq1m_decode_pair::<false>(qs, qh, sc0, 0);
                let (w1, s1) = iq1m_decode_pair::<false>(qs, qh, sc1, 1);
                let (w2, s2) = iq1m_decode_pair::<false>(qs, qh, sc2, 2);
                let (w3, s3) = iq1m_decode_pair::<false>(qs, qh, sc3, 3);

                for t in 0..m_tok {
                    let yb = y_rows.get_unchecked(t).get_unchecked(i);
                    let q8_ptr = yb.qs.as_ptr();
                    let dp0 = dpbusd_epi32(zero, w0, _mm512_loadu_si512(q8_ptr as *const __m512i));
                    let dp1 = dpbusd_epi32(zero, w1, _mm512_loadu_si512(q8_ptr.add(64) as *const __m512i));
                    let dp2 = dpbusd_epi32(zero, w2, _mm512_loadu_si512(q8_ptr.add(128) as *const __m512i));
                    let dp3 = dpbusd_epi32(zero, w3, _mm512_loadu_si512(q8_ptr.add(192) as *const __m512i));
                    let acc = _mm512_add_epi32(
                        _mm512_add_epi32(_mm512_mullo_epi32(dp0, s0), _mm512_mullo_epi32(dp1, s1)),
                        _mm512_add_epi32(_mm512_mullo_epi32(dp2, s2), _mm512_mullo_epi32(dp3, s3)),
                    );
                    let total = hsum_epi32(acc) - iq1m_bias_sum(sc0, sc1, sc2, sc3, &yb.bsums);
                    sumf[t] = (wd * yb.d).mul_add(total as f32, sumf[t]);
                }
            }
            for t in 0..m_tok {
                *out.get_unchecked_mut(t) = sumf[t];
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y_rows/out_ptr bounds.
    pub unsafe fn matmul_iq2_xxs_mt(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        y_rows: &[&[BlockQ8K]],
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y_rows/out_ptr bounds.
        unsafe {
            let m = y_rows.len();
            if m == 1 {
                matmul_iq2_xxs_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, *y_rows.get_unchecked(0), out_ptr.add(row_start));
                return;
            }
            let mut tmp = [0.0f32; 32];
            for r in row_start..row_end {
                let row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
                dot_iq2_xxs_mt(row, y_rows, &mut tmp[..m]);
                for t in 0..m {
                    *out_ptr.add(t * out_stride + r) = tmp[t];
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y_rows/out_ptr bounds.
    pub unsafe fn matmul_iq2_xs_mt(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        y_rows: &[&[BlockQ8K]],
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y_rows/out_ptr bounds.
        unsafe {
            let m = y_rows.len();
            if m == 1 {
                matmul_iq2_xs_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, *y_rows.get_unchecked(0), out_ptr.add(row_start));
                return;
            }
            let mut tmp = [0.0f32; 32];
            for r in row_start..row_end {
                let row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
                dot_iq2_xs_mt(row, y_rows, &mut tmp[..m]);
                for t in 0..m {
                    *out_ptr.add(t * out_stride + r) = tmp[t];
                }
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y_rows/out_ptr bounds.
    pub unsafe fn matmul_iq1_m_mt(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        y_rows: &[&[BlockQ8K]],
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y_rows/out_ptr bounds.
        unsafe {
            let m = y_rows.len();
            if m == 1 {
                matmul_iq1_m_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, *y_rows.get_unchecked(0), out_ptr.add(row_start));
                return;
            }
            let mut tmp = [0.0f32; 32];
            for r in row_start..row_end {
                let row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
                dot_iq1_m_mt(row, y_rows, &mut tmp[..m]);
                for t in 0..m {
                    *out_ptr.add(t * out_stride + r) = tmp[t];
                }
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/packed/out_ptr bounds.
    pub unsafe fn matmul_iq2_xxs_packed_impl<const GATHER: bool>(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        packed: *const BlockQ8K,
        nb: usize,
        m_tok: usize,
        out_ptr: *mut f32,
        out_stride: usize,
        out_row_base: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/packed/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let zero_ps = _mm256_setzero_ps();
            let mut sum0 = [0.0f32; MAX_PACKED_M];
            let mut sum1 = [0.0f32; MAX_PACKED_M];
            let zero_end = (m_tok + 7) & !7;
            let mut r = row_start;
            while r + 1 < row_end {
                let wa_ptr = mat_bytes.as_ptr().add(r * row_bytes);
                let wb_ptr = mat_bytes.as_ptr().add((r + 1) * row_bytes);
                let mut z = 0usize;
                while z < zero_end {
                    _mm256_storeu_ps(sum0.as_mut_ptr().add(z), zero_ps);
                    _mm256_storeu_ps(sum1.as_mut_ptr().add(z), zero_ps);
                    z += 8;
                }
                for i in 0..nb {
                    let blka = wa_ptr.add(i * 66);
                    let blkb = wb_ptr.add(i * 66);
                    if i + 4 < nb {
                        _mm_prefetch(wa_ptr.add((i + 4) * 66) as *const i8, _MM_HINT_T1);
                        _mm_prefetch(wb_ptr.add((i + 4) * 66) as *const i8, _MM_HINT_T1);
                    } else if r + 3 < row_end {
                        let ni = i + 4 - nb;
                        if ni < nb {
                            let off = ni * 66;
                            let nwa = mat_bytes.as_ptr().add((r + 2) * row_bytes);
                            _mm_prefetch(nwa.add(off) as *const i8, _MM_HINT_T1);
                            _mm_prefetch(nwa.add(row_bytes + off) as *const i8, _MM_HINT_T1);
                        }
                    }
                    let wd_a = f16_to_f32_hw((blka as *const u16).read_unaligned()) * 0.125f32;
                    let (wa0, ma0, laa0, lba0) = decode_iq2_xxs_pair_raw::<GATHER>(blka.add(2));
                    let (wa1, ma1, laa1, lba1) = decode_iq2_xxs_pair_raw::<GATHER>(blka.add(18));
                    let (wa2, ma2, laa2, lba2) = decode_iq2_xxs_pair_raw::<GATHER>(blka.add(34));
                    let (wa3, ma3, laa3, lba3) = decode_iq2_xxs_pair_raw::<GATHER>(blka.add(50));
                    let sca_z01 = pack_sc_iq2xxs_zmm(laa0, lba0, laa1, lba1);
                    let sca_z23 = pack_sc_iq2xxs_zmm(laa2, lba2, laa3, lba3);

                    let wd_b = f16_to_f32_hw((blkb as *const u16).read_unaligned()) * 0.125f32;
                    let (wb0, mb0, lab0, lbb0) = decode_iq2_xxs_pair_raw::<GATHER>(blkb.add(2));
                    let (wb1, mb1, lab1, lbb1) = decode_iq2_xxs_pair_raw::<GATHER>(blkb.add(18));
                    let (wb2, mb2, lab2, lbb2) = decode_iq2_xxs_pair_raw::<GATHER>(blkb.add(34));
                    let (wb3, mb3, lab3, lbb3) = decode_iq2_xxs_pair_raw::<GATHER>(blkb.add(50));
                    let scb_z01 = pack_sc_iq2xxs_zmm(lab0, lbb0, lab1, lbb1);
                    let scb_z23 = pack_sc_iq2xxs_zmm(lab2, lbb2, lab3, lbb3);

                    let y_blk = packed.add(i * m_tok);
                    let wda4 = _mm_set1_ps(wd_a);
                    let wdb4 = _mm_set1_ps(wd_b);
                    let eval_pair = |yb: &BlockQ8K| -> (__m256i, __m256i) {
                        let p0 = yb.qs.as_ptr();
                        let q0 = _mm512_loadu_si512(p0 as *const __m512i);
                        let q1 = _mm512_loadu_si512(p0.add(64) as *const __m512i);
                        let q2 = _mm512_loadu_si512(p0.add(128) as *const __m512i);
                        let q3 = _mm512_loadu_si512(p0.add(192) as *const __m512i);
                        let dpa0 = dpbusd_epi32(zero, wa0, _mm512_mask_sub_epi8(q0, ma0, zero, q0));
                        let dpb0 = dpbusd_epi32(zero, wb0, _mm512_mask_sub_epi8(q0, mb0, zero, q0));
                        let dpa1 = dpbusd_epi32(zero, wa1, _mm512_mask_sub_epi8(q1, ma1, zero, q1));
                        let dpb1 = dpbusd_epi32(zero, wb1, _mm512_mask_sub_epi8(q1, mb1, zero, q1));
                        let dpa2 = dpbusd_epi32(zero, wa2, _mm512_mask_sub_epi8(q2, ma2, zero, q2));
                        let dpb2 = dpbusd_epi32(zero, wb2, _mm512_mask_sub_epi8(q2, mb2, zero, q2));
                        let dpa3 = dpbusd_epi32(zero, wa3, _mm512_mask_sub_epi8(q3, ma3, zero, q3));
                        let dpb3 = dpbusd_epi32(zero, wb3, _mm512_mask_sub_epi8(q3, mb3, zero, q3));
                        let acc_a = _mm512_add_epi32(
                            _mm512_madd_epi16(_mm512_packs_epi32(dpa0, dpa1), sca_z01),
                            _mm512_madd_epi16(_mm512_packs_epi32(dpa2, dpa3), sca_z23),
                        );
                        let acc_b = _mm512_add_epi32(
                            _mm512_madd_epi16(_mm512_packs_epi32(dpb0, dpb1), scb_z01),
                            _mm512_madd_epi16(_mm512_packs_epi32(dpb2, dpb3), scb_z23),
                        );
                        (fold512_to_256(acc_a), fold512_to_256(acc_b))
                    };
                    let mut t = 0usize;
                    while t + 4 <= m_tok {
                        let y0 = &*y_blk.add(t);
                        let y1 = &*y_blk.add(t + 1);
                        let y2 = &*y_blk.add(t + 2);
                        let y3 = &*y_blk.add(t + 3);
                        let (a0, b0) = eval_pair(y0);
                        let (a1, b1) = eval_pair(y1);
                        let (a2, b2) = eval_pair(y2);
                        let (a3, b3) = eval_pair(y3);
                        let sa4 = hsum256_4x_epi32(a0, a1, a2, a3);
                        let sb4 = hsum256_4x_epi32(b0, b1, b2, b3);
                        let d4 = _mm_set_ps(y3.d, y2.d, y1.d, y0.d);
                        let cura = _mm_loadu_ps(sum0.as_ptr().add(t));
                        let curb = _mm_loadu_ps(sum1.as_ptr().add(t));
                        _mm_storeu_ps(
                            sum0.as_mut_ptr().add(t),
                            _mm_fmadd_ps(_mm_mul_ps(wda4, d4), _mm_cvtepi32_ps(sa4), cura),
                        );
                        _mm_storeu_ps(
                            sum1.as_mut_ptr().add(t),
                            _mm_fmadd_ps(_mm_mul_ps(wdb4, d4), _mm_cvtepi32_ps(sb4), curb),
                        );
                        t += 4;
                    }
                    while t + 2 <= m_tok {
                        let y0 = &*y_blk.add(t);
                        let y1 = &*y_blk.add(t + 1);
                        let (a0, b0) = eval_pair(y0);
                        let (a1, b1) = eval_pair(y1);
                        let s4 = _mm_cvtepi32_ps(hsum256_4x_epi32(a0, a1, b0, b1));
                        let mut sv = [0.0f32; 4];
                        _mm_storeu_ps(sv.as_mut_ptr(), s4);
                        *sum0.get_unchecked_mut(t) = (wd_a * y0.d).mul_add(sv[0], *sum0.get_unchecked(t));
                        *sum0.get_unchecked_mut(t + 1) = (wd_a * y1.d).mul_add(sv[1], *sum0.get_unchecked(t + 1));
                        *sum1.get_unchecked_mut(t) = (wd_b * y0.d).mul_add(sv[2], *sum1.get_unchecked(t));
                        *sum1.get_unchecked_mut(t + 1) = (wd_b * y1.d).mul_add(sv[3], *sum1.get_unchecked(t + 1));
                        t += 2;
                    }
                    while t < m_tok {
                        let y0 = &*y_blk.add(t);
                        let (a0, b0) = eval_pair(y0);
                        *sum0.get_unchecked_mut(t) = (wd_a * y0.d).mul_add(hsum256_epi32(a0) as f32, *sum0.get_unchecked(t));
                        *sum1.get_unchecked_mut(t) = (wd_b * y0.d).mul_add(hsum256_epi32(b0) as f32, *sum1.get_unchecked(t));
                        t += 1;
                    }
                }
                let ro = r - out_row_base;
                for t in 0..m_tok {
                    let dst = out_ptr.add(t * out_stride + ro);
                    *dst = *sum0.get_unchecked(t);
                    *dst.add(1) = *sum1.get_unchecked(t);
                }
                r += 2;
            }
            while r < row_end {
                let w_ptr = mat_bytes.as_ptr().add(r * row_bytes);
                let mut z = 0usize;
                while z < zero_end {
                    _mm256_storeu_ps(sum0.as_mut_ptr().add(z), zero_ps);
                    z += 8;
                }
                for i in 0..nb {
                    let blk = w_ptr.add(i * 66);
                    if i + 4 < nb {
                        _mm_prefetch(w_ptr.add((i + 4) * 66) as *const i8, _MM_HINT_T1);
                    }
                    let wd = f16_to_f32_hw((blk as *const u16).read_unaligned()) * 0.125f32;
                    let (w0, m0, s0) = decode_iq2_xxs_pair::<GATHER>(blk.add(2));
                    let (w1, m1, s1) = decode_iq2_xxs_pair::<GATHER>(blk.add(18));
                    let (w2, m2, s2) = decode_iq2_xxs_pair::<GATHER>(blk.add(34));
                    let (w3, m3, s3) = decode_iq2_xxs_pair::<GATHER>(blk.add(50));
                    let sc_z01 = _mm512_packs_epi32(s0, s1);
                    let sc_z23 = _mm512_packs_epi32(s2, s3);

                    let y_blk = packed.add(i * m_tok);
                    let wd4 = _mm_set1_ps(wd);
                    let eval1 = |yb: &BlockQ8K| -> __m256i {
                        let p0 = yb.qs.as_ptr();
                        let q0 = _mm512_loadu_si512(p0 as *const __m512i);
                        let q1 = _mm512_loadu_si512(p0.add(64) as *const __m512i);
                        let q2 = _mm512_loadu_si512(p0.add(128) as *const __m512i);
                        let q3 = _mm512_loadu_si512(p0.add(192) as *const __m512i);
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                        let acc = _mm512_add_epi32(
                            _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                            _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                        );
                        fold512_to_256(acc)
                    };
                    let mut t = 0usize;
                    while t + 4 <= m_tok {
                        let y0 = &*y_blk.add(t);
                        let y1 = &*y_blk.add(t + 1);
                        let y2 = &*y_blk.add(t + 2);
                        let y3 = &*y_blk.add(t + 3);
                        let s4 = hsum256_4x_epi32(eval1(y0), eval1(y1), eval1(y2), eval1(y3));
                        let d4 = _mm_set_ps(y3.d, y2.d, y1.d, y0.d);
                        let cur = _mm_loadu_ps(sum0.as_ptr().add(t));
                        _mm_storeu_ps(
                            sum0.as_mut_ptr().add(t),
                            _mm_fmadd_ps(_mm_mul_ps(wd4, d4), _mm_cvtepi32_ps(s4), cur),
                        );
                        t += 4;
                    }
                    while t < m_tok {
                        let y0 = &*y_blk.add(t);
                        let cur = *sum0.get_unchecked(t);
                        *sum0.get_unchecked_mut(t) = (wd * y0.d).mul_add(hsum256_epi32(eval1(y0)) as f32, cur);
                        t += 1;
                    }
                }
                let ro = r - out_row_base;
                for t in 0..m_tok {
                    *out_ptr.add(t * out_stride + ro) = *sum0.get_unchecked(t);
                }
                r += 1;
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/packed/out_ptr bounds.
    pub unsafe fn matmul_iq2_xs_packed_impl<const GATHER: bool>(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        packed: *const BlockQ8K,
        nb: usize,
        m_tok: usize,
        out_ptr: *mut f32,
        out_stride: usize,
        out_row_base: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/packed/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let zero_ps = _mm256_setzero_ps();
            let mut sum0 = [0.0f32; MAX_PACKED_M];
            let mut sum1 = [0.0f32; MAX_PACKED_M];
            let zero_end = (m_tok + 7) & !7;
            let mut r = row_start;
            while r + 1 < row_end {
                let wa_ptr = mat_bytes.as_ptr().add(r * row_bytes);
                let wb_ptr = mat_bytes.as_ptr().add((r + 1) * row_bytes);
                let mut z = 0usize;
                while z < zero_end {
                    _mm256_storeu_ps(sum0.as_mut_ptr().add(z), zero_ps);
                    _mm256_storeu_ps(sum1.as_mut_ptr().add(z), zero_ps);
                    z += 8;
                }
                for i in 0..nb {
                    let blka = wa_ptr.add(i * 74);
                    let blkb = wb_ptr.add(i * 74);
                    if i + 4 < nb {
                        _mm_prefetch(wa_ptr.add((i + 4) * 74) as *const i8, _MM_HINT_T1);
                        _mm_prefetch(wb_ptr.add((i + 4) * 74) as *const i8, _MM_HINT_T1);
                    } else if r + 3 < row_end {
                        let ni = i + 4 - nb;
                        if ni < nb {
                            let off = ni * 74;
                            let nwa = mat_bytes.as_ptr().add((r + 2) * row_bytes);
                            _mm_prefetch(nwa.add(off) as *const i8, _MM_HINT_T1);
                            _mm_prefetch(nwa.add(row_bytes + off) as *const i8, _MM_HINT_T1);
                        }
                    }
                    let wd_a = f16_to_f32_hw((blka as *const u16).read_unaligned()) * 0.125f32;
                    let (wa0, ma0, sa0) = decode_iq2_xs_pair::<GATHER>(blka.add(2) as *const u16, (blka.add(66) as *const u16).read_unaligned());
                    let (wa1, ma1, sa1) = decode_iq2_xs_pair::<GATHER>(blka.add(18) as *const u16, (blka.add(68) as *const u16).read_unaligned());
                    let (wa2, ma2, sa2) = decode_iq2_xs_pair::<GATHER>(blka.add(34) as *const u16, (blka.add(70) as *const u16).read_unaligned());
                    let (wa3, ma3, sa3) = decode_iq2_xs_pair::<GATHER>(blka.add(50) as *const u16, (blka.add(72) as *const u16).read_unaligned());
                    let sca_z01 = _mm512_packs_epi32(sa0, sa1);
                    let sca_z23 = _mm512_packs_epi32(sa2, sa3);

                    let wd_b = f16_to_f32_hw((blkb as *const u16).read_unaligned()) * 0.125f32;
                    let (wb0, mb0, sb0) = decode_iq2_xs_pair::<GATHER>(blkb.add(2) as *const u16, (blkb.add(66) as *const u16).read_unaligned());
                    let (wb1, mb1, sb1) = decode_iq2_xs_pair::<GATHER>(blkb.add(18) as *const u16, (blkb.add(68) as *const u16).read_unaligned());
                    let (wb2, mb2, sb2) = decode_iq2_xs_pair::<GATHER>(blkb.add(34) as *const u16, (blkb.add(70) as *const u16).read_unaligned());
                    let (wb3, mb3, sb3) = decode_iq2_xs_pair::<GATHER>(blkb.add(50) as *const u16, (blkb.add(72) as *const u16).read_unaligned());
                    let scb_z01 = _mm512_packs_epi32(sb0, sb1);
                    let scb_z23 = _mm512_packs_epi32(sb2, sb3);

                    let y_blk = packed.add(i * m_tok);
                    let wda4 = _mm_set1_ps(wd_a);
                    let wdb4 = _mm_set1_ps(wd_b);
                    let eval_pair = |yb: &BlockQ8K| -> (__m256i, __m256i) {
                        let p0 = yb.qs.as_ptr();
                        let q0 = _mm512_loadu_si512(p0 as *const __m512i);
                        let q1 = _mm512_loadu_si512(p0.add(64) as *const __m512i);
                        let q2 = _mm512_loadu_si512(p0.add(128) as *const __m512i);
                        let q3 = _mm512_loadu_si512(p0.add(192) as *const __m512i);
                        let dpa0 = dpbusd_epi32(zero, wa0, _mm512_mask_sub_epi8(q0, ma0, zero, q0));
                        let dpb0 = dpbusd_epi32(zero, wb0, _mm512_mask_sub_epi8(q0, mb0, zero, q0));
                        let dpa1 = dpbusd_epi32(zero, wa1, _mm512_mask_sub_epi8(q1, ma1, zero, q1));
                        let dpb1 = dpbusd_epi32(zero, wb1, _mm512_mask_sub_epi8(q1, mb1, zero, q1));
                        let dpa2 = dpbusd_epi32(zero, wa2, _mm512_mask_sub_epi8(q2, ma2, zero, q2));
                        let dpb2 = dpbusd_epi32(zero, wb2, _mm512_mask_sub_epi8(q2, mb2, zero, q2));
                        let dpa3 = dpbusd_epi32(zero, wa3, _mm512_mask_sub_epi8(q3, ma3, zero, q3));
                        let dpb3 = dpbusd_epi32(zero, wb3, _mm512_mask_sub_epi8(q3, mb3, zero, q3));
                        let acc_a = _mm512_add_epi32(
                            _mm512_madd_epi16(_mm512_packs_epi32(dpa0, dpa1), sca_z01),
                            _mm512_madd_epi16(_mm512_packs_epi32(dpa2, dpa3), sca_z23),
                        );
                        let acc_b = _mm512_add_epi32(
                            _mm512_madd_epi16(_mm512_packs_epi32(dpb0, dpb1), scb_z01),
                            _mm512_madd_epi16(_mm512_packs_epi32(dpb2, dpb3), scb_z23),
                        );
                        (fold512_to_256(acc_a), fold512_to_256(acc_b))
                    };
                    let mut t = 0usize;
                    while t + 4 <= m_tok {
                        let y0 = &*y_blk.add(t);
                        let y1 = &*y_blk.add(t + 1);
                        let y2 = &*y_blk.add(t + 2);
                        let y3 = &*y_blk.add(t + 3);
                        let (a0, b0) = eval_pair(y0);
                        let (a1, b1) = eval_pair(y1);
                        let (a2, b2) = eval_pair(y2);
                        let (a3, b3) = eval_pair(y3);
                        let sa4 = hsum256_4x_epi32(a0, a1, a2, a3);
                        let sb4 = hsum256_4x_epi32(b0, b1, b2, b3);
                        let d4 = _mm_set_ps(y3.d, y2.d, y1.d, y0.d);
                        let cura = _mm_loadu_ps(sum0.as_ptr().add(t));
                        let curb = _mm_loadu_ps(sum1.as_ptr().add(t));
                        _mm_storeu_ps(
                            sum0.as_mut_ptr().add(t),
                            _mm_fmadd_ps(_mm_mul_ps(wda4, d4), _mm_cvtepi32_ps(sa4), cura),
                        );
                        _mm_storeu_ps(
                            sum1.as_mut_ptr().add(t),
                            _mm_fmadd_ps(_mm_mul_ps(wdb4, d4), _mm_cvtepi32_ps(sb4), curb),
                        );
                        t += 4;
                    }
                    while t + 2 <= m_tok {
                        let y0 = &*y_blk.add(t);
                        let y1 = &*y_blk.add(t + 1);
                        let (a0, b0) = eval_pair(y0);
                        let (a1, b1) = eval_pair(y1);
                        let s4 = _mm_cvtepi32_ps(hsum256_4x_epi32(a0, a1, b0, b1));
                        let mut sv = [0.0f32; 4];
                        _mm_storeu_ps(sv.as_mut_ptr(), s4);
                        *sum0.get_unchecked_mut(t) = (wd_a * y0.d).mul_add(sv[0], *sum0.get_unchecked(t));
                        *sum0.get_unchecked_mut(t + 1) = (wd_a * y1.d).mul_add(sv[1], *sum0.get_unchecked(t + 1));
                        *sum1.get_unchecked_mut(t) = (wd_b * y0.d).mul_add(sv[2], *sum1.get_unchecked(t));
                        *sum1.get_unchecked_mut(t + 1) = (wd_b * y1.d).mul_add(sv[3], *sum1.get_unchecked(t + 1));
                        t += 2;
                    }
                    while t < m_tok {
                        let y0 = &*y_blk.add(t);
                        let (a0, b0) = eval_pair(y0);
                        *sum0.get_unchecked_mut(t) = (wd_a * y0.d).mul_add(hsum256_epi32(a0) as f32, *sum0.get_unchecked(t));
                        *sum1.get_unchecked_mut(t) = (wd_b * y0.d).mul_add(hsum256_epi32(b0) as f32, *sum1.get_unchecked(t));
                        t += 1;
                    }
                }
                let ro = r - out_row_base;
                for t in 0..m_tok {
                    let dst = out_ptr.add(t * out_stride + ro);
                    *dst = *sum0.get_unchecked(t);
                    *dst.add(1) = *sum1.get_unchecked(t);
                }
                r += 2;
            }
            while r < row_end {
                let w_ptr = mat_bytes.as_ptr().add(r * row_bytes);
                let mut z = 0usize;
                while z < zero_end {
                    _mm256_storeu_ps(sum0.as_mut_ptr().add(z), zero_ps);
                    z += 8;
                }
                for i in 0..nb {
                    let blk = w_ptr.add(i * 74);
                    if i + 4 < nb {
                        _mm_prefetch(w_ptr.add((i + 4) * 74) as *const i8, _MM_HINT_T1);
                    }
                    let wd = f16_to_f32_hw((blk as *const u16).read_unaligned()) * 0.125f32;
                    let (w0, m0, s0) = decode_iq2_xs_pair::<GATHER>(blk.add(2) as *const u16, (blk.add(66) as *const u16).read_unaligned());
                    let (w1, m1, s1) = decode_iq2_xs_pair::<GATHER>(blk.add(18) as *const u16, (blk.add(68) as *const u16).read_unaligned());
                    let (w2, m2, s2) = decode_iq2_xs_pair::<GATHER>(blk.add(34) as *const u16, (blk.add(70) as *const u16).read_unaligned());
                    let (w3, m3, s3) = decode_iq2_xs_pair::<GATHER>(blk.add(50) as *const u16, (blk.add(72) as *const u16).read_unaligned());
                    let sc_z01 = _mm512_packs_epi32(s0, s1);
                    let sc_z23 = _mm512_packs_epi32(s2, s3);

                    let y_blk = packed.add(i * m_tok);
                    let wd4 = _mm_set1_ps(wd);
                    let eval1 = |yb: &BlockQ8K| -> __m256i {
                        let p0 = yb.qs.as_ptr();
                        let q0 = _mm512_loadu_si512(p0 as *const __m512i);
                        let q1 = _mm512_loadu_si512(p0.add(64) as *const __m512i);
                        let q2 = _mm512_loadu_si512(p0.add(128) as *const __m512i);
                        let q3 = _mm512_loadu_si512(p0.add(192) as *const __m512i);
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                        let acc = _mm512_add_epi32(
                            _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                            _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                        );
                        fold512_to_256(acc)
                    };
                    let mut t = 0usize;
                    while t + 4 <= m_tok {
                        let y0 = &*y_blk.add(t);
                        let y1 = &*y_blk.add(t + 1);
                        let y2 = &*y_blk.add(t + 2);
                        let y3 = &*y_blk.add(t + 3);
                        let s4 = hsum256_4x_epi32(eval1(y0), eval1(y1), eval1(y2), eval1(y3));
                        let d4 = _mm_set_ps(y3.d, y2.d, y1.d, y0.d);
                        let cur = _mm_loadu_ps(sum0.as_ptr().add(t));
                        _mm_storeu_ps(
                            sum0.as_mut_ptr().add(t),
                            _mm_fmadd_ps(_mm_mul_ps(wd4, d4), _mm_cvtepi32_ps(s4), cur),
                        );
                        t += 4;
                    }
                    while t < m_tok {
                        let y0 = &*y_blk.add(t);
                        let cur = *sum0.get_unchecked(t);
                        *sum0.get_unchecked_mut(t) = (wd * y0.d).mul_add(hsum256_epi32(eval1(y0)) as f32, cur);
                        t += 1;
                    }
                }
                let ro = r - out_row_base;
                for t in 0..m_tok {
                    *out_ptr.add(t * out_stride + ro) = *sum0.get_unchecked(t);
                }
                r += 1;
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/packed/out_ptr bounds.
    pub unsafe fn matmul_iq1_m_packed_impl<const GATHER: bool>(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        packed: *const BlockQ8K,
        nb: usize,
        m_tok: usize,
        out_ptr: *mut f32,
        out_stride: usize,
        out_row_base: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/packed/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let zero_ps = _mm256_setzero_ps();
            let mut sum0 = [0.0f32; MAX_PACKED_M];
            let mut sum1 = [0.0f32; MAX_PACKED_M];
            let zero_end = (m_tok + 7) & !7;
            let mut r = row_start;
            while r + 1 < row_end {
                let wa_ptr = mat_bytes.as_ptr().add(r * row_bytes);
                let wb_ptr = mat_bytes.as_ptr().add((r + 1) * row_bytes);
                let mut z = 0usize;
                while z < zero_end {
                    _mm256_storeu_ps(sum0.as_mut_ptr().add(z), zero_ps);
                    _mm256_storeu_ps(sum1.as_mut_ptr().add(z), zero_ps);
                    z += 8;
                }
                for i in 0..nb {
                    let blka = wa_ptr.add(i * 56);
                    let blkb = wb_ptr.add(i * 56);
                    if i + 4 < nb {
                        _mm_prefetch(wa_ptr.add((i + 4) * 56) as *const i8, _MM_HINT_T1);
                        _mm_prefetch(wb_ptr.add((i + 4) * 56) as *const i8, _MM_HINT_T1);
                    } else if r + 3 < row_end {
                        let ni = i + 4 - nb;
                        if ni < nb {
                            let off = ni * 56;
                            let nwa = mat_bytes.as_ptr().add((r + 2) * row_bytes);
                            _mm_prefetch(nwa.add(off) as *const i8, _MM_HINT_T1);
                            _mm_prefetch(nwa.add(row_bytes + off) as *const i8, _MM_HINT_T1);
                        }
                    }
                    let sca_ptr = blka.add(48) as *const u16;
                    let sca0 = sca_ptr.read_unaligned();
                    let sca1 = sca_ptr.add(1).read_unaligned();
                    let sca2 = sca_ptr.add(2).read_unaligned();
                    let sca3 = sca_ptr.add(3).read_unaligned();
                    let scale_a = (sca0 >> 12) | ((sca1 >> 8) & 0x00f0) | ((sca2 >> 4) & 0x0f00) | (sca3 & 0xf000);
                    let wd_a = f16_to_f32_hw(scale_a) * IQ1M_DELTA;

                    let scb_ptr = blkb.add(48) as *const u16;
                    let scb0 = scb_ptr.read_unaligned();
                    let scb1 = scb_ptr.add(1).read_unaligned();
                    let scb2 = scb_ptr.add(2).read_unaligned();
                    let scb3 = scb_ptr.add(3).read_unaligned();
                    let scale_b = (scb0 >> 12) | ((scb1 >> 8) & 0x00f0) | ((scb2 >> 4) & 0x0f00) | (scb3 & 0xf000);
                    let wd_b = f16_to_f32_hw(scale_b) * IQ1M_DELTA;

                    let qsa = blka;
                    let qha = blka.add(32);
                    let va0 = iq1m_decode_pair_prescaled::<GATHER>(qsa, qha, sca0, 0);
                    let va1 = iq1m_decode_pair_prescaled::<GATHER>(qsa, qha, sca1, 1);
                    let va2 = iq1m_decode_pair_prescaled::<GATHER>(qsa, qha, sca2, 2);
                    let va3 = iq1m_decode_pair_prescaled::<GATHER>(qsa, qha, sca3, 3);
                    let sca_v = iq1m_bias_sc_vec(sca0, sca1, sca2, sca3);
                    let sc9_a = _mm256_add_epi16(sca_v, _mm256_slli_epi16(sca_v, 3));

                    let qsb = blkb;
                    let qhb = blkb.add(32);
                    let vb0 = iq1m_decode_pair_prescaled::<GATHER>(qsb, qhb, scb0, 0);
                    let vb1 = iq1m_decode_pair_prescaled::<GATHER>(qsb, qhb, scb1, 1);
                    let vb2 = iq1m_decode_pair_prescaled::<GATHER>(qsb, qhb, scb2, 2);
                    let vb3 = iq1m_decode_pair_prescaled::<GATHER>(qsb, qhb, scb3, 3);
                    let scb_v = iq1m_bias_sc_vec(scb0, scb1, scb2, scb3);
                    let sc9_b = _mm256_add_epi16(scb_v, _mm256_slli_epi16(scb_v, 3));

                    let y_blk = packed.add(i * m_tok);
                    let wda4 = _mm_set1_ps(wd_a);
                    let wdb4 = _mm_set1_ps(wd_b);
                    let mut t = 0usize;
                    while t + 4 <= m_tok {
                        let y0 = &*y_blk.add(t);
                        let y1 = &*y_blk.add(t + 1);
                        let y2 = &*y_blk.add(t + 2);
                        let y3 = &*y_blk.add(t + 3);
                        let p0 = y0.qs.as_ptr();
                        let p1 = y1.qs.as_ptr();
                        let p2 = y2.qs.as_ptr();
                        let p3 = y3.qs.as_ptr();

                        let q0 = _mm512_loadu_si512(p0 as *const __m512i);
                        let mut a0 = dpbusd_epi32(zero, va0, q0);
                        let mut b0 = dpbusd_epi32(zero, vb0, q0);
                        let q1 = _mm512_loadu_si512(p1 as *const __m512i);
                        let mut a1 = dpbusd_epi32(zero, va0, q1);
                        let mut b1 = dpbusd_epi32(zero, vb0, q1);
                        let q2 = _mm512_loadu_si512(p2 as *const __m512i);
                        let mut a2 = dpbusd_epi32(zero, va0, q2);
                        let mut b2 = dpbusd_epi32(zero, vb0, q2);
                        let q3 = _mm512_loadu_si512(p3 as *const __m512i);
                        let mut a3 = dpbusd_epi32(zero, va0, q3);
                        let mut b3 = dpbusd_epi32(zero, vb0, q3);

                        let q0 = _mm512_loadu_si512(p0.add(64) as *const __m512i);
                        a0 = dpbusd_epi32(a0, va1, q0);
                        b0 = dpbusd_epi32(b0, vb1, q0);
                        let q1 = _mm512_loadu_si512(p1.add(64) as *const __m512i);
                        a1 = dpbusd_epi32(a1, va1, q1);
                        b1 = dpbusd_epi32(b1, vb1, q1);
                        let q2 = _mm512_loadu_si512(p2.add(64) as *const __m512i);
                        a2 = dpbusd_epi32(a2, va1, q2);
                        b2 = dpbusd_epi32(b2, vb1, q2);
                        let q3 = _mm512_loadu_si512(p3.add(64) as *const __m512i);
                        a3 = dpbusd_epi32(a3, va1, q3);
                        b3 = dpbusd_epi32(b3, vb1, q3);

                        let q0 = _mm512_loadu_si512(p0.add(128) as *const __m512i);
                        a0 = dpbusd_epi32(a0, va2, q0);
                        b0 = dpbusd_epi32(b0, vb2, q0);
                        let q1 = _mm512_loadu_si512(p1.add(128) as *const __m512i);
                        a1 = dpbusd_epi32(a1, va2, q1);
                        b1 = dpbusd_epi32(b1, vb2, q1);
                        let q2 = _mm512_loadu_si512(p2.add(128) as *const __m512i);
                        a2 = dpbusd_epi32(a2, va2, q2);
                        b2 = dpbusd_epi32(b2, vb2, q2);
                        let q3 = _mm512_loadu_si512(p3.add(128) as *const __m512i);
                        a3 = dpbusd_epi32(a3, va2, q3);
                        b3 = dpbusd_epi32(b3, vb2, q3);

                        let q0 = _mm512_loadu_si512(p0.add(192) as *const __m512i);
                        a0 = dpbusd_epi32(a0, va3, q0);
                        b0 = dpbusd_epi32(b0, vb3, q0);
                        let q1 = _mm512_loadu_si512(p1.add(192) as *const __m512i);
                        a1 = dpbusd_epi32(a1, va3, q1);
                        b1 = dpbusd_epi32(b1, vb3, q1);
                        let q2 = _mm512_loadu_si512(p2.add(192) as *const __m512i);
                        a2 = dpbusd_epi32(a2, va3, q2);
                        b2 = dpbusd_epi32(b2, vb3, q2);
                        let q3 = _mm512_loadu_si512(p3.add(192) as *const __m512i);
                        a3 = dpbusd_epi32(a3, va3, q3);
                        b3 = dpbusd_epi32(b3, vb3, q3);

                        let bs0 = _mm256_loadu_si256(y0.bsums.as_ptr() as *const __m256i);
                        let bs1 = _mm256_loadu_si256(y1.bsums.as_ptr() as *const __m256i);
                        let bs2 = _mm256_loadu_si256(y2.bsums.as_ptr() as *const __m256i);
                        let bs3 = _mm256_loadu_si256(y3.bsums.as_ptr() as *const __m256i);

                        let fa0 = fold512_to_256(a0);
                        let fa1 = fold512_to_256(a1);
                        let fa2 = fold512_to_256(a2);
                        let fa3 = fold512_to_256(a3);
                        let ra0 = _mm256_sub_epi32(_mm256_add_epi32(fa0, fa0), _mm256_madd_epi16(sc9_a, bs0));
                        let ra1 = _mm256_sub_epi32(_mm256_add_epi32(fa1, fa1), _mm256_madd_epi16(sc9_a, bs1));
                        let ra2 = _mm256_sub_epi32(_mm256_add_epi32(fa2, fa2), _mm256_madd_epi16(sc9_a, bs2));
                        let ra3 = _mm256_sub_epi32(_mm256_add_epi32(fa3, fa3), _mm256_madd_epi16(sc9_a, bs3));
                        let sa4 = hsum256_4x_epi32(ra0, ra1, ra2, ra3);

                        let fb0 = fold512_to_256(b0);
                        let fb1 = fold512_to_256(b1);
                        let fb2 = fold512_to_256(b2);
                        let fb3 = fold512_to_256(b3);
                        let rb0 = _mm256_sub_epi32(_mm256_add_epi32(fb0, fb0), _mm256_madd_epi16(sc9_b, bs0));
                        let rb1 = _mm256_sub_epi32(_mm256_add_epi32(fb1, fb1), _mm256_madd_epi16(sc9_b, bs1));
                        let rb2 = _mm256_sub_epi32(_mm256_add_epi32(fb2, fb2), _mm256_madd_epi16(sc9_b, bs2));
                        let rb3 = _mm256_sub_epi32(_mm256_add_epi32(fb3, fb3), _mm256_madd_epi16(sc9_b, bs3));
                        let sb4 = hsum256_4x_epi32(rb0, rb1, rb2, rb3);

                        let d4 = _mm_set_ps(y3.d, y2.d, y1.d, y0.d);
                        let cura = _mm_loadu_ps(sum0.as_ptr().add(t));
                        let curb = _mm_loadu_ps(sum1.as_ptr().add(t));
                        _mm_storeu_ps(
                            sum0.as_mut_ptr().add(t),
                            _mm_fmadd_ps(_mm_mul_ps(wda4, d4), _mm_cvtepi32_ps(sa4), cura),
                        );
                        _mm_storeu_ps(
                            sum1.as_mut_ptr().add(t),
                            _mm_fmadd_ps(_mm_mul_ps(wdb4, d4), _mm_cvtepi32_ps(sb4), curb),
                        );
                        t += 4;
                    }
                    while t < m_tok {
                        let y0 = &*y_blk.add(t);
                        let p0 = y0.qs.as_ptr();
                        let q0 = _mm512_loadu_si512(p0 as *const __m512i);
                        let mut a0 = dpbusd_epi32(zero, va0, q0);
                        let mut b0 = dpbusd_epi32(zero, vb0, q0);
                        let q1 = _mm512_loadu_si512(p0.add(64) as *const __m512i);
                        a0 = dpbusd_epi32(a0, va1, q1);
                        b0 = dpbusd_epi32(b0, vb1, q1);
                        let q2 = _mm512_loadu_si512(p0.add(128) as *const __m512i);
                        a0 = dpbusd_epi32(a0, va2, q2);
                        b0 = dpbusd_epi32(b0, vb2, q2);
                        let q3 = _mm512_loadu_si512(p0.add(192) as *const __m512i);
                        a0 = dpbusd_epi32(a0, va3, q3);
                        b0 = dpbusd_epi32(b0, vb3, q3);

                        let bs0 = _mm256_loadu_si256(y0.bsums.as_ptr() as *const __m256i);
                        let fa0 = fold512_to_256(a0);
                        let fb0 = fold512_to_256(b0);
                        let tota = hsum256_epi32(_mm256_sub_epi32(_mm256_add_epi32(fa0, fa0), _mm256_madd_epi16(sc9_a, bs0)));
                        let totb = hsum256_epi32(_mm256_sub_epi32(_mm256_add_epi32(fb0, fb0), _mm256_madd_epi16(sc9_b, bs0)));
                        let cura = *sum0.get_unchecked(t);
                        let curb = *sum1.get_unchecked(t);
                        *sum0.get_unchecked_mut(t) = (wd_a * y0.d).mul_add(tota as f32, cura);
                        *sum1.get_unchecked_mut(t) = (wd_b * y0.d).mul_add(totb as f32, curb);
                        t += 1;
                    }
                }
                let ro = r - out_row_base;
                for t in 0..m_tok {
                    let dst = out_ptr.add(t * out_stride + ro);
                    *dst = *sum0.get_unchecked(t);
                    *dst.add(1) = *sum1.get_unchecked(t);
                }
                r += 2;
            }
            while r < row_end {
                let w_ptr = mat_bytes.as_ptr().add(r * row_bytes);
                let mut z = 0usize;
                while z < zero_end {
                    _mm256_storeu_ps(sum0.as_mut_ptr().add(z), zero_ps);
                    z += 8;
                }
                for i in 0..nb {
                    let blk = w_ptr.add(i * 56);
                    if i + 4 < nb {
                        _mm_prefetch(w_ptr.add((i + 4) * 56) as *const i8, _MM_HINT_T1);
                    }
                    let sc_ptr = blk.add(48) as *const u16;
                    let sc0 = sc_ptr.read_unaligned();
                    let sc1 = sc_ptr.add(1).read_unaligned();
                    let sc2 = sc_ptr.add(2).read_unaligned();
                    let sc3 = sc_ptr.add(3).read_unaligned();
                    let scale_u16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
                    let wd = f16_to_f32_hw(scale_u16) * IQ1M_DELTA;
                    let qs = blk;
                    let qh = blk.add(32);

                    let v0 = iq1m_decode_pair_prescaled::<GATHER>(qs, qh, sc0, 0);
                    let v1 = iq1m_decode_pair_prescaled::<GATHER>(qs, qh, sc1, 1);
                    let v2 = iq1m_decode_pair_prescaled::<GATHER>(qs, qh, sc2, 2);
                    let v3 = iq1m_decode_pair_prescaled::<GATHER>(qs, qh, sc3, 3);
                    let sc_v = iq1m_bias_sc_vec(sc0, sc1, sc2, sc3);
                    let sc9_v = _mm256_add_epi16(sc_v, _mm256_slli_epi16(sc_v, 3));

                    let y_blk = packed.add(i * m_tok);
                    let wd4 = _mm_set1_ps(wd);
                    let mut t = 0usize;
                    while t + 4 <= m_tok {
                        let y0 = &*y_blk.add(t);
                        let y1 = &*y_blk.add(t + 1);
                        let y2 = &*y_blk.add(t + 2);
                        let y3 = &*y_blk.add(t + 3);
                        let p0 = y0.qs.as_ptr();
                        let p1 = y1.qs.as_ptr();
                        let p2 = y2.qs.as_ptr();
                        let p3 = y3.qs.as_ptr();

                        let mut a0 = dpbusd_epi32(zero, v0, _mm512_loadu_si512(p0 as *const __m512i));
                        let mut a1 = dpbusd_epi32(zero, v0, _mm512_loadu_si512(p1 as *const __m512i));
                        let mut a2 = dpbusd_epi32(zero, v0, _mm512_loadu_si512(p2 as *const __m512i));
                        let mut a3 = dpbusd_epi32(zero, v0, _mm512_loadu_si512(p3 as *const __m512i));
                        a0 = dpbusd_epi32(a0, v1, _mm512_loadu_si512(p0.add(64) as *const __m512i));
                        a1 = dpbusd_epi32(a1, v1, _mm512_loadu_si512(p1.add(64) as *const __m512i));
                        a2 = dpbusd_epi32(a2, v1, _mm512_loadu_si512(p2.add(64) as *const __m512i));
                        a3 = dpbusd_epi32(a3, v1, _mm512_loadu_si512(p3.add(64) as *const __m512i));
                        a0 = dpbusd_epi32(a0, v2, _mm512_loadu_si512(p0.add(128) as *const __m512i));
                        a1 = dpbusd_epi32(a1, v2, _mm512_loadu_si512(p1.add(128) as *const __m512i));
                        a2 = dpbusd_epi32(a2, v2, _mm512_loadu_si512(p2.add(128) as *const __m512i));
                        a3 = dpbusd_epi32(a3, v2, _mm512_loadu_si512(p3.add(128) as *const __m512i));
                        a0 = dpbusd_epi32(a0, v3, _mm512_loadu_si512(p0.add(192) as *const __m512i));
                        a1 = dpbusd_epi32(a1, v3, _mm512_loadu_si512(p1.add(192) as *const __m512i));
                        a2 = dpbusd_epi32(a2, v3, _mm512_loadu_si512(p2.add(192) as *const __m512i));
                        a3 = dpbusd_epi32(a3, v3, _mm512_loadu_si512(p3.add(192) as *const __m512i));

                        let f0 = fold512_to_256(a0);
                        let f1 = fold512_to_256(a1);
                        let f2 = fold512_to_256(a2);
                        let f3 = fold512_to_256(a3);
                        let r0 = _mm256_sub_epi32(_mm256_add_epi32(f0, f0), _mm256_madd_epi16(sc9_v, _mm256_loadu_si256(y0.bsums.as_ptr() as *const __m256i)));
                        let r1 = _mm256_sub_epi32(_mm256_add_epi32(f1, f1), _mm256_madd_epi16(sc9_v, _mm256_loadu_si256(y1.bsums.as_ptr() as *const __m256i)));
                        let r2 = _mm256_sub_epi32(_mm256_add_epi32(f2, f2), _mm256_madd_epi16(sc9_v, _mm256_loadu_si256(y2.bsums.as_ptr() as *const __m256i)));
                        let r3 = _mm256_sub_epi32(_mm256_add_epi32(f3, f3), _mm256_madd_epi16(sc9_v, _mm256_loadu_si256(y3.bsums.as_ptr() as *const __m256i)));
                        let s4 = hsum256_4x_epi32(r0, r1, r2, r3);
                        let d4 = _mm_set_ps(y3.d, y2.d, y1.d, y0.d);
                        let cur = _mm_loadu_ps(sum0.as_ptr().add(t));
                        _mm_storeu_ps(
                            sum0.as_mut_ptr().add(t),
                            _mm_fmadd_ps(_mm_mul_ps(wd4, d4), _mm_cvtepi32_ps(s4), cur),
                        );
                        t += 4;
                    }
                    while t < m_tok {
                        let y0 = &*y_blk.add(t);
                        let p0 = y0.qs.as_ptr();
                        let mut a0 = dpbusd_epi32(zero, v0, _mm512_loadu_si512(p0 as *const __m512i));
                        a0 = dpbusd_epi32(a0, v1, _mm512_loadu_si512(p0.add(64) as *const __m512i));
                        a0 = dpbusd_epi32(a0, v2, _mm512_loadu_si512(p0.add(128) as *const __m512i));
                        a0 = dpbusd_epi32(a0, v3, _mm512_loadu_si512(p0.add(192) as *const __m512i));
                        let f0 = fold512_to_256(a0);
                        let tot = hsum256_epi32(_mm256_sub_epi32(_mm256_add_epi32(f0, f0), _mm256_madd_epi16(sc9_v, _mm256_loadu_si256(y0.bsums.as_ptr() as *const __m256i))));
                        let cur = *sum0.get_unchecked(t);
                        *sum0.get_unchecked_mut(t) = (wd * y0.d).mul_add(tot as f32, cur);
                        t += 1;
                    }
                }
                let ro = r - out_row_base;
                for t in 0..m_tok {
                    *out_ptr.add(t * out_stride + ro) = *sum0.get_unchecked(t);
                }
                r += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    fn transpose4_ps(
        r0: __m128,
        r1: __m128,
        r2: __m128,
        r3: __m128,
    ) -> (__m128, __m128, __m128, __m128) {
        let t0 = _mm_unpacklo_ps(r0, r1);
        let t1 = _mm_unpackhi_ps(r0, r1);
        let t2 = _mm_unpacklo_ps(r2, r3);
        let t3 = _mm_unpackhi_ps(r2, r3);
        (
            _mm_movelh_ps(t0, t2),
            _mm_movehl_ps(t2, t0),
            _mm_movelh_ps(t1, t3),
            _mm_movehl_ps(t3, t1),
        )
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures out covers row_end - row_start writable f32 elements.
    unsafe fn store_r4_m1_slice(
        out: *mut f32,
        r_base: usize,
        row_start: usize,
        row_end: usize,
        v: __m128,
    ) {
        // SAFETY: caller ensures out covers row_end - row_start writable f32 elements.
        unsafe {
            if r_base >= row_start && r_base + 4 <= row_end {
                _mm_storeu_ps(out.add(r_base - row_start), v);
            } else {
                if r_base >= row_start && r_base < row_end {
                    *out.add(r_base - row_start) = f32::from_bits(_mm_extract_ps::<0>(v) as u32);
                }
                if r_base + 1 >= row_start && r_base + 1 < row_end {
                    *out.add(r_base + 1 - row_start) = f32::from_bits(_mm_extract_ps::<1>(v) as u32);
                }
                if r_base + 2 >= row_start && r_base + 2 < row_end {
                    *out.add(r_base + 2 - row_start) = f32::from_bits(_mm_extract_ps::<2>(v) as u32);
                }
                if r_base + 3 >= row_start && r_base + 3 < row_end {
                    *out.add(r_base + 3 - row_start) = f32::from_bits(_mm_extract_ps::<3>(v) as u32);
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures out_ptr covers (t + 1) * out_stride and row_end <= out_stride.
    unsafe fn store_r4_row_group(
        out_ptr: *mut f32,
        out_stride: usize,
        t: usize,
        r_base: usize,
        row_start: usize,
        row_end: usize,
        v: __m128,
    ) {
        // SAFETY: caller ensures out_ptr covers (t + 1) * out_stride and row_end <= out_stride.
        unsafe {
            let base = out_ptr.add(t * out_stride);
            if r_base >= row_start && r_base + 4 <= row_end {
                _mm_storeu_ps(base.add(r_base), v);
            } else {
                if r_base >= row_start && r_base < row_end {
                    *base.add(r_base) = f32::from_bits(_mm_extract_ps::<0>(v) as u32);
                }
                if r_base + 1 >= row_start && r_base + 1 < row_end {
                    *base.add(r_base + 1) = f32::from_bits(_mm_extract_ps::<1>(v) as u32);
                }
                if r_base + 2 >= row_start && r_base + 2 < row_end {
                    *base.add(r_base + 2) = f32::from_bits(_mm_extract_ps::<2>(v) as u32);
                }
                if r_base + 3 >= row_start && r_base + 3 < row_end {
                    *base.add(r_base + 3) = f32::from_bits(_mm_extract_ps::<3>(v) as u32);
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX-512/BMI2 support and qs_p points to 8 readable bytes.
    unsafe fn iq1m_r4_gather_pair<const GATHER: bool>(
        qs_p: *const u8,
        qh32: u32,
        qh_shuf: __m256i,
        sh_v: __m256i,
        m700: __m256i,
        add2: __m512i,
    ) -> __m512i {
        // SAFETY: caller ensures AVX-512/BMI2 support and qs_p points to 8 readable bytes.
        unsafe {
            let w0 = if GATHER {
                let ql = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qs_p as *const __m128i));
                let hd = _mm256_shuffle_epi8(_mm256_set1_epi32(qh32 as i32), qh_shuf);
                let idx = _mm256_or_si256(ql, _mm256_and_si256(_mm256_sllv_epi32(hd, sh_v), m700));
                _mm512_i32gather_epi64::<8>(idx, IQ1S_GRID_8X8.as_ptr() as *const i64)
            } else {
                let q = (qs_p as *const u64).read_unaligned() as usize;
                let h0 = qh32 as usize;
                let h1 = (qh32 >> 8) as usize;
                let h2 = (qh32 >> 16) as usize;
                let h3 = (qh32 >> 24) as usize;
                _mm512_set_epi64(
                    *IQ1S_GRID_8X8.get_unchecked(((q >> 56) & 0xff) | ((h3 << 4) & 0x700)) as i64,
                    *IQ1S_GRID_8X8.get_unchecked(((q >> 48) & 0xff) | ((h3 << 8) & 0x700)) as i64,
                    *IQ1S_GRID_8X8.get_unchecked(((q >> 40) & 0xff) | ((h2 << 4) & 0x700)) as i64,
                    *IQ1S_GRID_8X8.get_unchecked(((q >> 32) & 0xff) | ((h2 << 8) & 0x700)) as i64,
                    *IQ1S_GRID_8X8.get_unchecked(((q >> 24) & 0xff) | ((h1 << 4) & 0x700)) as i64,
                    *IQ1S_GRID_8X8.get_unchecked(((q >> 16) & 0xff) | ((h1 << 8) & 0x700)) as i64,
                    *IQ1S_GRID_8X8.get_unchecked(((q >> 8) & 0xff) | ((h0 << 4) & 0x700)) as i64,
                    *IQ1S_GRID_8X8.get_unchecked((q & 0xff) | ((h0 << 8) & 0x700)) as i64,
                )
            };
            let pos_delta = (!_pext_u32(qh32, 0x8888_8888)) as u8;
            _mm512_mask_or_epi64(w0, pos_delta, w0, add2)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX-512/AVX2 support and gidx_p points to 8 readable bytes.
    unsafe fn iq2xxs_r4_gather8<const GATHER: bool>(gidx_p: *const u8) -> __m512i {
        // SAFETY: caller ensures AVX-512/AVX2 support and gidx_p points to 8 readable bytes.
        unsafe {
            if GATHER {
                let idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64(gidx_p as *const __m128i));
                _mm512_i32gather_epi64::<8>(idx, IQ2XXS_GRID.as_ptr() as *const i64)
            } else {
                let g = (gidx_p as *const [u8; 8]).read_unaligned();
                _mm512_set_epi64(
                    *IQ2XXS_GRID.get_unchecked(g[7] as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(g[6] as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(g[5] as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(g[4] as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(g[3] as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(g[2] as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(g[1] as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(g[0] as usize) as i64,
                )
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX-512/AVX2 support and idx_lo_p points to 8 readable bytes.
    unsafe fn iq2xs_r4_gather8<const GATHER: bool>(
        idx_lo_p: *const u8,
        hi_mask: u8,
        b256: __m256i,
    ) -> __m512i {
        // SAFETY: caller ensures AVX-512/AVX2 support and idx_lo_p points to 8 readable bytes.
        unsafe {
            if GATHER {
                let lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64(idx_lo_p as *const __m128i));
                let idx = _mm256_mask_or_epi32(lo, hi_mask, lo, b256);
                _mm512_i32gather_epi64::<8>(idx, IQ2XS_GRID.as_ptr() as *const i64)
            } else {
                let g = (idx_lo_p as *const [u8; 8]).read_unaligned();
                let hm = hi_mask as usize;
                _mm512_set_epi64(
                    *IQ2XS_GRID.get_unchecked((g[7] as usize) | (((hm >> 7) & 1) << 8)) as i64,
                    *IQ2XS_GRID.get_unchecked((g[6] as usize) | (((hm >> 6) & 1) << 8)) as i64,
                    *IQ2XS_GRID.get_unchecked((g[5] as usize) | (((hm >> 5) & 1) << 8)) as i64,
                    *IQ2XS_GRID.get_unchecked((g[4] as usize) | (((hm >> 4) & 1) << 8)) as i64,
                    *IQ2XS_GRID.get_unchecked((g[3] as usize) | (((hm >> 3) & 1) << 8)) as i64,
                    *IQ2XS_GRID.get_unchecked((g[2] as usize) | (((hm >> 2) & 1) << 8)) as i64,
                    *IQ2XS_GRID.get_unchecked((g[1] as usize) | (((hm >> 1) & 1) << 8)) as i64,
                    *IQ2XS_GRID.get_unchecked((g[0] as usize) | ((hm & 1) << 8)) as i64,
                )
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: caller ensures AVX-512 VNNI/BMI2 support, k < 4, and qp points to 256 readable i8 values.
    unsafe fn eval_iq1m_r4_m1_row<const GATHER: bool>(
        b: &BlockIq1MR4,
        k: usize,
        qp: *const i8,
        bs: __m256i,
        zero: __m512i,
        add2: __m512i,
        m_lo4: __m128i,
        sc_idx: __m512i,
        qh_shuf: __m256i,
        sh_v: __m256i,
        m700: __m256i,
    ) -> __m256i {
        // SAFETY: caller ensures AVX-512 VNNI/BMI2 support, k < 4, and qp points to 256 readable i8 values.
        unsafe {
            let sc_raw = _mm_loadl_epi64(b.sc4[k].as_ptr() as *const __m128i);
            let sc16_b = _mm_unpacklo_epi8(
                _mm_and_si128(sc_raw, m_lo4),
                _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
            );
            let sc_bytes = &b.sc4[k];
            let qs_p = b.qs[k].as_ptr();
            let qh_p = b.qh[k].as_ptr();

            let w0 = iq1m_r4_gather_pair::<GATHER>(qs_p, (qh_p as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
            let q0 = _mm512_loadu_si512(qp as *const __m512i);
            let sc0 = pack_sc4_i16(
                (sc_bytes[0] & 15) as i16,
                (sc_bytes[0] >> 4) as i16,
                (sc_bytes[1] & 15) as i16,
                (sc_bytes[1] >> 4) as i16,
                sc_idx,
            );
            let mut sumi0 = dpwssd_epi32(zero, _mm512_maddubs_epi16(w0, q0), sc0);

            let mut qs1 = qs_p;
            let mut qh1 = qh_p;
            let mut qp1 = qp;
            if !GATHER {
                core::arch::asm!("/* {0} {1} {2} */", inout(reg) qs1, inout(reg) qh1, inout(reg) qp1, options(nomem, nostack, preserves_flags));
            }
            let w1 = iq1m_r4_gather_pair::<GATHER>(qs1.add(8), (qh1.add(4) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
            let q1 = _mm512_loadu_si512(qp1.add(64) as *const __m512i);
            let sc1 = pack_sc4_i16(
                (sc_bytes[2] & 15) as i16,
                (sc_bytes[2] >> 4) as i16,
                (sc_bytes[3] & 15) as i16,
                (sc_bytes[3] >> 4) as i16,
                sc_idx,
            );
            let mut sumi1 = dpwssd_epi32(zero, _mm512_maddubs_epi16(w1, q1), sc1);

            let mut qs2 = qs1;
            let mut qh2 = qh1;
            let mut qp2 = qp1;
            if !GATHER {
                core::arch::asm!("/* {0} {1} {2} */", inout(reg) qs2, inout(reg) qh2, inout(reg) qp2, options(nomem, nostack, preserves_flags));
            }
            let w2 = iq1m_r4_gather_pair::<GATHER>(qs2.add(16), (qh2.add(8) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
            let q2 = _mm512_loadu_si512(qp2.add(128) as *const __m512i);
            let sc2 = pack_sc4_i16(
                (sc_bytes[4] & 15) as i16,
                (sc_bytes[4] >> 4) as i16,
                (sc_bytes[5] & 15) as i16,
                (sc_bytes[5] >> 4) as i16,
                sc_idx,
            );
            sumi0 = dpwssd_epi32(sumi0, _mm512_maddubs_epi16(w2, q2), sc2);

            let mut qs3 = qs2;
            let mut qh3 = qh2;
            let mut qp3 = qp2;
            if !GATHER {
                core::arch::asm!("/* {0} {1} {2} */", inout(reg) qs3, inout(reg) qh3, inout(reg) qp3, options(nomem, nostack, preserves_flags));
            }
            let w3 = iq1m_r4_gather_pair::<GATHER>(qs3.add(24), (qh3.add(12) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
            let q3 = _mm512_loadu_si512(qp3.add(192) as *const __m512i);
            let sc3 = pack_sc4_i16(
                (sc_bytes[6] & 15) as i16,
                (sc_bytes[6] >> 4) as i16,
                (sc_bytes[7] & 15) as i16,
                (sc_bytes[7] >> 4) as i16,
                sc_idx,
            );
            sumi1 = dpwssd_epi32(sumi1, _mm512_maddubs_epi16(w3, q3), sc3);

            let az = _mm512_add_epi32(sumi0, sumi1);
            let pr = _mm256_madd_epi16(_mm256_cvtepu8_epi16(sc16_b), bs);
            let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
            _mm256_sub_epi32(fold512_to_256(az), bias)
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/y/out_at_r0 bounds.
    pub unsafe fn matmul_iq1_m_r4_m1<const GATHER: bool>(
        mat: *const BlockIq1MR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        y: *const BlockQ8K,
        out_at_r0: *mut f32,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/y/out_at_r0 bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let add2 = _mm512_set1_epi64(0x0202_0202_0202_0202_i64);
            let m_lo4 = _mm_set1_epi8(0x0f);
            let sc_idx = sc4_perm_idx();
            let qh_shuf = _mm256_setr_epi8(
                0, -1, -1, -1, 0, -1, -1, -1, 1, -1, -1, -1, 1, -1, -1, -1,
                2, -1, -1, -1, 2, -1, -1, -1, 3, -1, -1, -1, 3, -1, -1, -1,
            );
            let sh_v = _mm256_setr_epi32(8, 4, 8, 4, 8, 4, 8, 4);
            let m700 = _mm256_set1_epi32(0x700);

            let v_delta = _mm_set1_ps(IQ1M_DELTA);
            let rg_start = row_start / 4;
            let rg_end = (row_end + 3) / 4;
            let total_blks = rg_end * nb;
            for rg in rg_start..rg_end {
                let r_base = rg * 4;
                let g = mat.add(rg * nb);
                let mut sum4 = _mm_setzero_ps();
                for i in 0..nb {
                    let b = &*g.add(i);
                    let blk_idx = rg * nb + i;
                    if blk_idx + 6 < total_blks {
                        let pf = mat.add(blk_idx + 6) as *const i8;
                        _mm_prefetch(pf, _MM_HINT_T1);
                        _mm_prefetch(pf.add(64), _MM_HINT_T1);
                        _mm_prefetch(pf.add(128), _MM_HINT_T1);
                        _mm_prefetch(pf.add(192), _MM_HINT_T1);
                    }
                    let yb = &*y.add(i);
                    let qp = yb.qs.as_ptr();
                    let bs = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);

                    let wd4 = _mm_mul_ps(
                        _mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i)),
                        v_delta,
                    );
                    let d4 = _mm_mul_ps(wd4, _mm_set1_ps(yb.d));

                    let a0 = eval_iq1m_r4_m1_row::<GATHER>(b, 0, qp, bs, zero, add2, m_lo4, sc_idx, qh_shuf, sh_v, m700);
                    let b1 = &*fence_row_ptr!(a0, b as *const BlockIq1MR4);
                    let qp1 = fence_row_ptr!(a0, qp);
                    let a1 = eval_iq1m_r4_m1_row::<GATHER>(b1, 1, qp1, bs, zero, add2, m_lo4, sc_idx, qh_shuf, sh_v, m700);
                    let b2 = &*fence_row_ptr!(a1, b as *const BlockIq1MR4);
                    let qp2 = fence_row_ptr!(a1, qp);
                    let a2 = eval_iq1m_r4_m1_row::<GATHER>(b2, 2, qp2, bs, zero, add2, m_lo4, sc_idx, qh_shuf, sh_v, m700);
                    let b3 = &*fence_row_ptr!(a2, b as *const BlockIq1MR4);
                    let qp3 = fence_row_ptr!(a2, qp);
                    let a3 = eval_iq1m_r4_m1_row::<GATHER>(b3, 3, qp3, bs, zero, add2, m_lo4, sc_idx, qh_shuf, sh_v, m700);
                    let i4 = hsum_4x_epi32_256_to_m128(a0, a1, a2, a3);
                    sum4 = _mm_fmadd_ps(d4, _mm_cvtepi32_ps(i4), sum4);
                }
                store_r4_m1_slice(out_at_r0, r_base, row_start, row_end, sum4);
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
    pub unsafe fn matmul_iq1_m_r4_mt<const M: usize, const GATHER: bool>(
        mat: *const BlockIq1MR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        yp: *const BlockQ8K,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let zero256 = _mm256_setzero_si256();
            let add2 = _mm512_set1_epi64(0x0202_0202_0202_0202_i64);
            let m_lo4 = _mm_set1_epi8(0x0f);
            let shuf_sc = _mm256_setr_epi8(
                0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5,
                2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
            );
            let qh_shuf = _mm256_setr_epi8(
                0, -1, -1, -1, 0, -1, -1, -1, 1, -1, -1, -1, 1, -1, -1, -1,
                2, -1, -1, -1, 2, -1, -1, -1, 3, -1, -1, -1, 3, -1, -1, -1,
            );
            let sh_v = _mm256_setr_epi32(8, 4, 8, 4, 8, 4, 8, 4);
            let m700 = _mm256_set1_epi32(0x700);
            let v_delta = _mm_set1_ps(IQ1M_DELTA);

            let rg_start = row_start / 4;
            let rg_end = (row_end + 3) / 4;
            let total_blks = rg_end * nb;
            for rg in rg_start..rg_end {
                let r_base = rg * 4;
                let g = mat.add(rg * nb);
                let mut sum_lo = [_mm_setzero_ps(); 4];
                let mut sum_hi = [_mm_setzero_ps(); 4];
                for i in 0..nb {
                    let b = &*g.add(i);
                    let blk_idx = rg * nb + i;
                    if blk_idx + 3 < total_blks {
                        let pf = mat.add(blk_idx + 3) as *const i8;
                        _mm_prefetch(pf, _MM_HINT_T1);
                        _mm_prefetch(pf.add(64), _MM_HINT_T1);
                        _mm_prefetch(pf.add(128), _MM_HINT_T1);
                        _mm_prefetch(pf.add(192), _MM_HINT_T1);
                    }
                    let yb = yp.add(i * M);
                    let d_lo = _mm_set_ps(
                        if M > 3 { (*yb.add(3)).d } else { 0.0 },
                        if M > 2 { (*yb.add(2)).d } else { 0.0 },
                        (*yb.add(1)).d,
                        (*yb).d,
                    );
                    let d_hi = if M > 4 {
                        _mm_set_ps(
                            if M > 7 { (*yb.add(7)).d } else { 0.0 },
                            if M > 6 { (*yb.add(6)).d } else { 0.0 },
                            if M > 5 { (*yb.add(5)).d } else { 0.0 },
                            (*yb.add(4)).d,
                        )
                    } else {
                        _mm_setzero_ps()
                    };
                    let wd4 = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i)), v_delta);
                    let wd_k_arr = [
                        _mm_shuffle_ps(wd4, wd4, 0x00),
                        _mm_shuffle_ps(wd4, wd4, 0x55),
                        _mm_shuffle_ps(wd4, wd4, 0xaa),
                        _mm_shuffle_ps(wd4, wd4, 0xff),
                    ];

                    for k in 0..4 {
                        let mut yb_k = yb;
                        if M >= 3 {
                            core::arch::asm!("/* {0} */", inout(reg) yb_k, options(nomem, nostack, preserves_flags));
                        }
                        let sc_raw = _mm_loadl_epi64(b.sc4[k].as_ptr() as *const __m128i);
                        let sc16_b = _mm_unpacklo_epi8(
                            _mm_and_si128(sc_raw, m_lo4),
                            _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                        );
                        let sc16_w = _mm256_cvtepu8_epi16(sc16_b);
                        let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(sc16_b),
                            shuf_sc,
                        ));
                        let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                            shuf_sc,
                        ));
                        let qs_p = b.qs[k].as_ptr();
                        let qh_p = b.qh[k].as_ptr();
                        let w0 = iq1m_r4_gather_pair::<GATHER>(qs_p, (qh_p as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                        let w1 = iq1m_r4_gather_pair::<GATHER>(qs_p.add(8), (qh_p.add(4) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                        let w2 = iq1m_r4_gather_pair::<GATHER>(qs_p.add(16), (qh_p.add(8) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                        let w3 = iq1m_r4_gather_pair::<GATHER>(qs_p.add(24), (qh_p.add(12) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);

                        let eval_t = |t: usize| -> __m256i {
                            let yt = &*yb_k.add(t);
                            let pr = _mm256_madd_epi16(sc16_w, _mm256_loadu_si256(yt.bsums.as_ptr() as *const __m256i));
                            let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
                            let qp = yt.qs.as_ptr();
                            let dp0 = dpbusd_epi32(zero, w0, _mm512_loadu_si512(qp as *const __m512i));
                            let dp1 = dpbusd_epi32(zero, w1, _mm512_loadu_si512(qp.add(64) as *const __m512i));
                            let dp2 = dpbusd_epi32(zero, w2, _mm512_loadu_si512(qp.add(128) as *const __m512i));
                            let dp3 = dpbusd_epi32(zero, w3, _mm512_loadu_si512(qp.add(192) as *const __m512i));
                            let az = _mm512_add_epi32(
                                _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                                _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                            );
                            _mm256_sub_epi32(fold512_to_256(az), bias)
                        };

                        let wd_k = wd_k_arr[k];
                        let t0 = eval_t(0);
                        let t1 = eval_t(1);
                        let t2 = if M > 2 { eval_t(2) } else { zero256 };
                        let t3 = if M > 3 { eval_t(3) } else { zero256 };
                        let tot_lo = hsum256_4x_epi32(t0, t1, t2, t3);
                        sum_lo[k] = _mm_fmadd_ps(_mm_mul_ps(wd_k, d_lo), _mm_cvtepi32_ps(tot_lo), sum_lo[k]);

                        if M > 4 {
                            let t4 = eval_t(4);
                            let t5 = if M > 5 { eval_t(5) } else { zero256 };
                            let t6 = if M > 6 { eval_t(6) } else { zero256 };
                            let t7 = if M > 7 { eval_t(7) } else { zero256 };
                            let tot_hi = hsum256_4x_epi32(t4, t5, t6, t7);
                            sum_hi[k] = _mm_fmadd_ps(_mm_mul_ps(wd_k, d_hi), _mm_cvtepi32_ps(tot_hi), sum_hi[k]);
                        }
                    }
                }
                let (c0, c1, c2, c3) = transpose4_ps(sum_lo[0], sum_lo[1], sum_lo[2], sum_lo[3]);
                store_r4_row_group(out_ptr, out_stride, 0, r_base, row_start, row_end, c0);
                store_r4_row_group(out_ptr, out_stride, 1, r_base, row_start, row_end, c1);
                if M > 2 {
                    store_r4_row_group(out_ptr, out_stride, 2, r_base, row_start, row_end, c2);
                }
                if M > 3 {
                    store_r4_row_group(out_ptr, out_stride, 3, r_base, row_start, row_end, c3);
                }
                if M > 4 {
                    let (c4, c5, c6, c7) = transpose4_ps(sum_hi[0], sum_hi[1], sum_hi[2], sum_hi[3]);
                    store_r4_row_group(out_ptr, out_stride, 4, r_base, row_start, row_end, c4);
                    if M > 5 {
                        store_r4_row_group(out_ptr, out_stride, 5, r_base, row_start, row_end, c5);
                    }
                    if M > 6 {
                        store_r4_row_group(out_ptr, out_stride, 6, r_base, row_start, row_end, c6);
                    }
                    if M > 7 {
                        store_r4_row_group(out_ptr, out_stride, 7, r_base, row_start, row_end, c7);
                    }
                }
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
    pub unsafe fn matmul_iq1_m_r4_general<const GATHER: bool>(
        mat: *const BlockIq1MR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        yp: *const BlockQ8K,
        m_tok: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let zero_ps = _mm256_setzero_ps();
            let add2 = _mm512_set1_epi64(0x0202_0202_0202_0202_i64);
            let m_lo4 = _mm_set1_epi8(0x0f);
            let shuf_sc = _mm256_setr_epi8(
                0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5,
                2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
            );
            let qh_shuf = _mm256_setr_epi8(
                0, -1, -1, -1, 0, -1, -1, -1, 1, -1, -1, -1, 1, -1, -1, -1,
                2, -1, -1, -1, 2, -1, -1, -1, 3, -1, -1, -1, 3, -1, -1, -1,
            );
            let sh_v = _mm256_setr_epi32(8, 4, 8, 4, 8, 4, 8, 4);
            let m700 = _mm256_set1_epi32(0x700);

            let rg_start = row_start / 4;
            let rg_end = (row_end + 3) / 4;
            let total_blks = rg_end * nb;
            let mut sum = [[0.0f32; 32]; 4];
            for rg in rg_start..rg_end {
                let r_base = rg * 4;
                let k0 = row_start.saturating_sub(r_base);
                let k1 = (row_end - r_base).min(4);
                let g = mat.add(rg * nb);
                for k in 0..4 {
                    let p = sum[k].as_mut_ptr();
                    _mm256_storeu_ps(p, zero_ps);
                    _mm256_storeu_ps(p.add(8), zero_ps);
                    _mm256_storeu_ps(p.add(16), zero_ps);
                    _mm256_storeu_ps(p.add(24), zero_ps);
                }
                for i in 0..nb {
                    let b = &*g.add(i);
                    let blk_idx = rg * nb + i;
                    if blk_idx + 3 < total_blks {
                        let pf = mat.add(blk_idx + 3) as *const i8;
                        _mm_prefetch(pf, _MM_HINT_T1);
                        _mm_prefetch(pf.add(64), _MM_HINT_T1);
                        _mm_prefetch(pf.add(128), _MM_HINT_T1);
                        _mm_prefetch(pf.add(192), _MM_HINT_T1);
                    }
                    let yb = yp.add(i * m_tok);
                    for k in k0..k1 {
                        let mut yb_k = yb;
                        core::arch::asm!("/* {0} */", inout(reg) yb_k, options(nomem, nostack, preserves_flags));
                        let wd = f16_to_f32_hw(b.d[k]) * IQ1M_DELTA;
                        let wd4 = _mm_set1_ps(wd);
                        let sc_raw = _mm_loadl_epi64(b.sc4[k].as_ptr() as *const __m128i);
                        let sc16_b = _mm_unpacklo_epi8(
                            _mm_and_si128(sc_raw, m_lo4),
                            _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                        );
                        let sc16_w = _mm256_cvtepu8_epi16(sc16_b);
                        let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(sc16_b),
                            shuf_sc,
                        ));
                        let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                            shuf_sc,
                        ));
                        let qs_p = b.qs[k].as_ptr();
                        let qh_p = b.qh[k].as_ptr();
                        let w0 = iq1m_r4_gather_pair::<GATHER>(qs_p, (qh_p as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                        let w1 = iq1m_r4_gather_pair::<GATHER>(qs_p.add(8), (qh_p.add(4) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                        let w2 = iq1m_r4_gather_pair::<GATHER>(qs_p.add(16), (qh_p.add(8) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                        let w3 = iq1m_r4_gather_pair::<GATHER>(qs_p.add(24), (qh_p.add(12) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);

                        let eval1 = |yt: &BlockQ8K| -> __m256i {
                            let pr = _mm256_madd_epi16(sc16_w, _mm256_loadu_si256(yt.bsums.as_ptr() as *const __m256i));
                            let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
                            let qp = yt.qs.as_ptr();
                            let dp0 = dpbusd_epi32(zero, w0, _mm512_loadu_si512(qp as *const __m512i));
                            let dp1 = dpbusd_epi32(zero, w1, _mm512_loadu_si512(qp.add(64) as *const __m512i));
                            let dp2 = dpbusd_epi32(zero, w2, _mm512_loadu_si512(qp.add(128) as *const __m512i));
                            let dp3 = dpbusd_epi32(zero, w3, _mm512_loadu_si512(qp.add(192) as *const __m512i));
                            let az = _mm512_add_epi32(
                                _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                                _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                            );
                            _mm256_sub_epi32(fold512_to_256(az), bias)
                        };

                        let mut t = 0usize;
                        while t + 4 <= m_tok {
                            let y0 = &*yb_k.add(t);
                            let y1 = &*yb_k.add(t + 1);
                            let y2 = &*yb_k.add(t + 2);
                            let y3 = &*yb_k.add(t + 3);
                            let tot4 = hsum256_4x_epi32(eval1(y0), eval1(y1), eval1(y2), eval1(y3));
                            let d4 = _mm_set_ps(y3.d, y2.d, y1.d, y0.d);
                            let cur = _mm_loadu_ps(sum[k].as_ptr().add(t));
                            _mm_storeu_ps(
                                sum[k].as_mut_ptr().add(t),
                                _mm_fmadd_ps(_mm_mul_ps(wd4, d4), _mm_cvtepi32_ps(tot4), cur),
                            );
                            t += 4;
                        }
                        while t < m_tok {
                            let y0 = &*yb_k.add(t);
                            let tot = hsum256_epi32(eval1(y0));
                            let cur = *sum[k].get_unchecked(t);
                            *sum[k].get_unchecked_mut(t) = (wd * y0.d).mul_add(tot as f32, cur);
                            t += 1;
                        }
                    }
                }
                for t in 0..m_tok {
                    for k in k0..k1 {
                        *out_ptr.add(t * out_stride + r_base + k) = *sum[k].get_unchecked(t);
                    }
                }
            }
        }
    }

    #[inline(always)]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/packed/out_ptr bounds.
    pub unsafe fn dispatch_iq1_m_r4<const GATHER: bool>(
        mat: *const BlockIq1MR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        packed: *const BlockQ8K,
        m: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/packed/out_ptr bounds.
        unsafe {
            match m {
                1 => matmul_iq1_m_r4_m1::<GATHER>(mat, nb, row_start, row_end, packed, out_ptr.add(row_start)),
                2 => matmul_iq1_m_r4_mt::<2, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                3 => matmul_iq1_m_r4_mt::<3, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                4 => matmul_iq1_m_r4_mt::<4, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                5 => matmul_iq1_m_r4_mt::<5, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                6 => matmul_iq1_m_r4_mt::<6, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                7 => matmul_iq1_m_r4_mt::<7, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                8 => matmul_iq1_m_r4_mt::<8, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                _ => matmul_iq1_m_r4_general::<GATHER>(mat, nb, row_start, row_end, packed, m, out_ptr, out_stride),
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/y/out_at_r0 bounds.
    pub unsafe fn matmul_iq1_m_r4_nolut_m1(
        mat: *const BlockIq1MR4Nolut,
        nb: usize,
        row_start: usize,
        row_end: usize,
        y: *const BlockQ8K,
        out_at_r0: *mut f32,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/y/out_at_r0 bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let m_18 = _mm512_set1_epi8(0x18);
            let add2 = _mm512_set1_epi64(0x0202_0202_0202_0202_i64);
            let m_lo4 = _mm_set1_epi8(0x0f);
            let shuf_sc = _mm256_setr_epi8(
                0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5,
                2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
            );

            let rg_start = row_start / 4;
            let rg_end = (row_end + 3) / 4;
            let total_blks = rg_end * nb;
            for rg in rg_start..rg_end {
                let r_base = rg * 4;
                let g = mat.add(rg * nb);
                let mut sum4 = _mm_setzero_ps();
                for i in 0..nb {
                    let b = &*g.add(i);
                    let blk_idx = rg * nb + i;
                    if blk_idx + 3 < total_blks {
                        let pf = mat.add(blk_idx + 3) as *const i8;
                        _mm_prefetch(pf, _MM_HINT_T1);
                        _mm_prefetch(pf.add(64), _MM_HINT_T1);
                        _mm_prefetch(pf.add(128), _MM_HINT_T1);
                        _mm_prefetch(pf.add(192), _MM_HINT_T1);
                        _mm_prefetch(pf.add(256), _MM_HINT_T1);
                    }
                    let yb = &*y.add(i);
                    let qp = yb.qs.as_ptr();
                    let q0 = _mm512_loadu_si512(qp as *const __m512i);
                    let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                    let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                    let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                    let bs = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);

                    let eval_k = |k: usize| -> __m256i {
                        let sc_raw = _mm_loadl_epi64(b.sc4[k].as_ptr() as *const __m128i);
                        let sc16_b = _mm_unpacklo_epi8(
                            _mm_and_si128(sc_raw, m_lo4),
                            _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                        );
                        let pr = _mm256_madd_epi16(_mm256_cvtepu8_epi16(sc16_b), bs);
                        let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
                        let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(sc16_b),
                            shuf_sc,
                        ));
                        let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                            shuf_sc,
                        ));

                        let q_all = _mm512_loadu_si512(b.q2[k].as_ptr() as *const __m512i);
                        let pd = b.pos_delta[k];

                        let w0_b = _mm512_and_si512(_mm512_slli_epi16(q_all, 3), m_18);
                        let w0 = _mm512_mask_or_epi64(w0_b, pd[0], w0_b, add2);
                        let dp0 = dpbusd_epi32(zero, w0, q0);

                        let w1_b = _mm512_and_si512(_mm512_slli_epi16(q_all, 1), m_18);
                        let w1 = _mm512_mask_or_epi64(w1_b, pd[1], w1_b, add2);
                        let dp1 = dpbusd_epi32(zero, w1, q1);

                        let w2_b = _mm512_and_si512(_mm512_srli_epi16(q_all, 1), m_18);
                        let w2 = _mm512_mask_or_epi64(w2_b, pd[2], w2_b, add2);
                        let dp2 = dpbusd_epi32(zero, w2, q2);

                        let w3_b = _mm512_and_si512(_mm512_srli_epi16(q_all, 3), m_18);
                        let w3 = _mm512_mask_or_epi64(w3_b, pd[3], w3_b, add2);
                        let dp3 = dpbusd_epi32(zero, w3, q3);

                        let az = _mm512_add_epi32(
                            _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                            _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                        );
                        _mm256_sub_epi32(fold512_to_256(az), bias)
                    };
                    let a0 = eval_k(0);
                    let a1 = eval_k(1);
                    let a2 = eval_k(2);
                    let a3 = eval_k(3);
                    let tot4 = hsum256_4x_epi32(a0, a1, a2, a3);
                    let d4 = _mm_mul_ps(
                        _mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i)),
                        _mm_set1_ps(yb.d * IQ1M_DELTA),
                    );
                    sum4 = _mm_fmadd_ps(d4, _mm_cvtepi32_ps(tot4), sum4);
                }
                store_r4_m1_slice(out_at_r0, r_base, row_start, row_end, sum4);
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
    pub unsafe fn matmul_iq1_m_r4_nolut_mt<const M: usize>(
        mat: *const BlockIq1MR4Nolut,
        nb: usize,
        row_start: usize,
        row_end: usize,
        yp: *const BlockQ8K,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let zero256 = _mm256_setzero_si256();
            let m_18 = _mm512_set1_epi8(0x18);
            let add2 = _mm512_set1_epi64(0x0202_0202_0202_0202_i64);
            let m_lo4 = _mm_set1_epi8(0x0f);
            let shuf_sc = _mm256_setr_epi8(
                0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5,
                2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
            );
            let v_delta = _mm_set1_ps(IQ1M_DELTA);

            let rg_start = row_start / 4;
            let rg_end = (row_end + 3) / 4;
            let total_blks = rg_end * nb;
            for rg in rg_start..rg_end {
                let r_base = rg * 4;
                let g = mat.add(rg * nb);
                let mut sum_lo = [_mm_setzero_ps(); 4];
                let mut sum_hi = [_mm_setzero_ps(); 4];
                for i in 0..nb {
                    let b = &*g.add(i);
                    let blk_idx = rg * nb + i;
                    if blk_idx + 3 < total_blks {
                        let pf = mat.add(blk_idx + 3) as *const i8;
                        _mm_prefetch(pf, _MM_HINT_T1);
                        _mm_prefetch(pf.add(64), _MM_HINT_T1);
                        _mm_prefetch(pf.add(128), _MM_HINT_T1);
                        _mm_prefetch(pf.add(192), _MM_HINT_T1);
                        _mm_prefetch(pf.add(256), _MM_HINT_T1);
                    }
                    let yb = yp.add(i * M);
                    let d_lo = _mm_set_ps(
                        if M > 3 { (*yb.add(3)).d } else { 0.0 },
                        if M > 2 { (*yb.add(2)).d } else { 0.0 },
                        (*yb.add(1)).d,
                        (*yb).d,
                    );
                    let d_hi = if M > 4 {
                        _mm_set_ps(
                            if M > 7 { (*yb.add(7)).d } else { 0.0 },
                            if M > 6 { (*yb.add(6)).d } else { 0.0 },
                            if M > 5 { (*yb.add(5)).d } else { 0.0 },
                            (*yb.add(4)).d,
                        )
                    } else {
                        _mm_setzero_ps()
                    };
                    let wd4 = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i)), v_delta);
                    let wd_k_arr = [
                        _mm_shuffle_ps(wd4, wd4, 0x00),
                        _mm_shuffle_ps(wd4, wd4, 0x55),
                        _mm_shuffle_ps(wd4, wd4, 0xaa),
                        _mm_shuffle_ps(wd4, wd4, 0xff),
                    ];

                    for k in 0..4 {
                        let mut yb_k = yb;
                        if M >= 3 {
                            core::arch::asm!("/* {0} */", inout(reg) yb_k, options(nomem, nostack, preserves_flags));
                        }
                        let sc_raw = _mm_loadl_epi64(b.sc4[k].as_ptr() as *const __m128i);
                        let sc16_b = _mm_unpacklo_epi8(
                            _mm_and_si128(sc_raw, m_lo4),
                            _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                        );
                        let sc16_w = _mm256_cvtepu8_epi16(sc16_b);
                        let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(sc16_b),
                            shuf_sc,
                        ));
                        let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                            shuf_sc,
                        ));

                        let q_all = _mm512_loadu_si512(b.q2[k].as_ptr() as *const __m512i);
                        let pd = b.pos_delta[k];
                        let w0_b = _mm512_and_si512(_mm512_slli_epi16(q_all, 3), m_18);
                        let w0 = _mm512_mask_or_epi64(w0_b, pd[0], w0_b, add2);
                        let w1_b = _mm512_and_si512(_mm512_slli_epi16(q_all, 1), m_18);
                        let w1 = _mm512_mask_or_epi64(w1_b, pd[1], w1_b, add2);
                        let w2_b = _mm512_and_si512(_mm512_srli_epi16(q_all, 1), m_18);
                        let w2 = _mm512_mask_or_epi64(w2_b, pd[2], w2_b, add2);
                        let w3_b = _mm512_and_si512(_mm512_srli_epi16(q_all, 3), m_18);
                        let w3 = _mm512_mask_or_epi64(w3_b, pd[3], w3_b, add2);

                        let eval_t = |t: usize| -> __m256i {
                            let yt = &*yb_k.add(t);
                            let pr = _mm256_madd_epi16(sc16_w, _mm256_loadu_si256(yt.bsums.as_ptr() as *const __m256i));
                            let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
                            let qp = yt.qs.as_ptr();
                            let dp0 = dpbusd_epi32(zero, w0, _mm512_loadu_si512(qp as *const __m512i));
                            let dp1 = dpbusd_epi32(zero, w1, _mm512_loadu_si512(qp.add(64) as *const __m512i));
                            let dp2 = dpbusd_epi32(zero, w2, _mm512_loadu_si512(qp.add(128) as *const __m512i));
                            let dp3 = dpbusd_epi32(zero, w3, _mm512_loadu_si512(qp.add(192) as *const __m512i));
                            let az = _mm512_add_epi32(
                                _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                                _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                            );
                            _mm256_sub_epi32(fold512_to_256(az), bias)
                        };

                        let wd_k = wd_k_arr[k];
                        let t0 = eval_t(0);
                        let t1 = eval_t(1);
                        let t2 = if M > 2 { eval_t(2) } else { zero256 };
                        let t3 = if M > 3 { eval_t(3) } else { zero256 };
                        let tot_lo = hsum256_4x_epi32(t0, t1, t2, t3);
                        sum_lo[k] = _mm_fmadd_ps(_mm_mul_ps(wd_k, d_lo), _mm_cvtepi32_ps(tot_lo), sum_lo[k]);

                        if M > 4 {
                            let t4 = eval_t(4);
                            let t5 = if M > 5 { eval_t(5) } else { zero256 };
                            let t6 = if M > 6 { eval_t(6) } else { zero256 };
                            let t7 = if M > 7 { eval_t(7) } else { zero256 };
                            let tot_hi = hsum256_4x_epi32(t4, t5, t6, t7);
                            sum_hi[k] = _mm_fmadd_ps(_mm_mul_ps(wd_k, d_hi), _mm_cvtepi32_ps(tot_hi), sum_hi[k]);
                        }
                    }
                }
                let (c0, c1, c2, c3) = transpose4_ps(sum_lo[0], sum_lo[1], sum_lo[2], sum_lo[3]);
                store_r4_row_group(out_ptr, out_stride, 0, r_base, row_start, row_end, c0);
                store_r4_row_group(out_ptr, out_stride, 1, r_base, row_start, row_end, c1);
                if M > 2 {
                    store_r4_row_group(out_ptr, out_stride, 2, r_base, row_start, row_end, c2);
                }
                if M > 3 {
                    store_r4_row_group(out_ptr, out_stride, 3, r_base, row_start, row_end, c3);
                }
                if M > 4 {
                    let (c4, c5, c6, c7) = transpose4_ps(sum_hi[0], sum_hi[1], sum_hi[2], sum_hi[3]);
                    store_r4_row_group(out_ptr, out_stride, 4, r_base, row_start, row_end, c4);
                    if M > 5 {
                        store_r4_row_group(out_ptr, out_stride, 5, r_base, row_start, row_end, c5);
                    }
                    if M > 6 {
                        store_r4_row_group(out_ptr, out_stride, 6, r_base, row_start, row_end, c6);
                    }
                    if M > 7 {
                        store_r4_row_group(out_ptr, out_stride, 7, r_base, row_start, row_end, c7);
                    }
                }
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
    pub unsafe fn matmul_iq1_m_r4_nolut_general(
        mat: *const BlockIq1MR4Nolut,
        nb: usize,
        row_start: usize,
        row_end: usize,
        yp: *const BlockQ8K,
        m_tok: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let zero_ps = _mm256_setzero_ps();
            let m_18 = _mm512_set1_epi8(0x18);
            let add2 = _mm512_set1_epi64(0x0202_0202_0202_0202_i64);
            let m_lo4 = _mm_set1_epi8(0x0f);
            let shuf_sc = _mm256_setr_epi8(
                0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5,
                2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
            );

            let rg_start = row_start / 4;
            let rg_end = (row_end + 3) / 4;
            let total_blks = rg_end * nb;
            let mut sum = [[0.0f32; 32]; 4];
            for rg in rg_start..rg_end {
                let r_base = rg * 4;
                let k0 = row_start.saturating_sub(r_base);
                let k1 = (row_end - r_base).min(4);
                let g = mat.add(rg * nb);
                for k in 0..4 {
                    let p = sum[k].as_mut_ptr();
                    _mm256_storeu_ps(p, zero_ps);
                    _mm256_storeu_ps(p.add(8), zero_ps);
                    _mm256_storeu_ps(p.add(16), zero_ps);
                    _mm256_storeu_ps(p.add(24), zero_ps);
                }
                for i in 0..nb {
                    let b = &*g.add(i);
                    let blk_idx = rg * nb + i;
                    if blk_idx + 3 < total_blks {
                        let pf = mat.add(blk_idx + 3) as *const i8;
                        _mm_prefetch(pf, _MM_HINT_T1);
                        _mm_prefetch(pf.add(64), _MM_HINT_T1);
                        _mm_prefetch(pf.add(128), _MM_HINT_T1);
                        _mm_prefetch(pf.add(192), _MM_HINT_T1);
                        _mm_prefetch(pf.add(256), _MM_HINT_T1);
                    }
                    let yb = yp.add(i * m_tok);
                    for k in k0..k1 {
                        let mut yb_k = yb;
                        core::arch::asm!("/* {0} */", inout(reg) yb_k, options(nomem, nostack, preserves_flags));
                        let wd = f16_to_f32_hw(b.d[k]) * IQ1M_DELTA;
                        let wd4 = _mm_set1_ps(wd);
                        let sc_raw = _mm_loadl_epi64(b.sc4[k].as_ptr() as *const __m128i);
                        let sc16_b = _mm_unpacklo_epi8(
                            _mm_and_si128(sc_raw, m_lo4),
                            _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                        );
                        let sc16_w = _mm256_cvtepu8_epi16(sc16_b);
                        let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(sc16_b),
                            shuf_sc,
                        ));
                        let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                            shuf_sc,
                        ));

                        let q_all = _mm512_loadu_si512(b.q2[k].as_ptr() as *const __m512i);
                        let pd = b.pos_delta[k];
                        let w0_b = _mm512_and_si512(_mm512_slli_epi16(q_all, 3), m_18);
                        let w0 = _mm512_mask_or_epi64(w0_b, pd[0], w0_b, add2);
                        let w1_b = _mm512_and_si512(_mm512_slli_epi16(q_all, 1), m_18);
                        let w1 = _mm512_mask_or_epi64(w1_b, pd[1], w1_b, add2);
                        let w2_b = _mm512_and_si512(_mm512_srli_epi16(q_all, 1), m_18);
                        let w2 = _mm512_mask_or_epi64(w2_b, pd[2], w2_b, add2);
                        let w3_b = _mm512_and_si512(_mm512_srli_epi16(q_all, 3), m_18);
                        let w3 = _mm512_mask_or_epi64(w3_b, pd[3], w3_b, add2);

                        let eval1 = |yt: &BlockQ8K| -> __m256i {
                            let pr = _mm256_madd_epi16(sc16_w, _mm256_loadu_si256(yt.bsums.as_ptr() as *const __m256i));
                            let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
                            let qp = yt.qs.as_ptr();
                            let dp0 = dpbusd_epi32(zero, w0, _mm512_loadu_si512(qp as *const __m512i));
                            let dp1 = dpbusd_epi32(zero, w1, _mm512_loadu_si512(qp.add(64) as *const __m512i));
                            let dp2 = dpbusd_epi32(zero, w2, _mm512_loadu_si512(qp.add(128) as *const __m512i));
                            let dp3 = dpbusd_epi32(zero, w3, _mm512_loadu_si512(qp.add(192) as *const __m512i));
                            let az = _mm512_add_epi32(
                                _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                                _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                            );
                            _mm256_sub_epi32(fold512_to_256(az), bias)
                        };

                        let mut t = 0usize;
                        while t + 4 <= m_tok {
                            let y0 = &*yb_k.add(t);
                            let y1 = &*yb_k.add(t + 1);
                            let y2 = &*yb_k.add(t + 2);
                            let y3 = &*yb_k.add(t + 3);
                            let tot4 = hsum256_4x_epi32(eval1(y0), eval1(y1), eval1(y2), eval1(y3));
                            let d4 = _mm_set_ps(y3.d, y2.d, y1.d, y0.d);
                            let cur = _mm_loadu_ps(sum[k].as_ptr().add(t));
                            _mm_storeu_ps(
                                sum[k].as_mut_ptr().add(t),
                                _mm_fmadd_ps(_mm_mul_ps(wd4, d4), _mm_cvtepi32_ps(tot4), cur),
                            );
                            t += 4;
                        }
                        while t < m_tok {
                            let y0 = &*yb_k.add(t);
                            let tot = hsum256_epi32(eval1(y0));
                            let cur = *sum[k].get_unchecked(t);
                            *sum[k].get_unchecked_mut(t) = (wd * y0.d).mul_add(tot as f32, cur);
                            t += 1;
                        }
                    }
                }
                for t in 0..m_tok {
                    for k in k0..k1 {
                        *out_ptr.add(t * out_stride + r_base + k) = *sum[k].get_unchecked(t);
                    }
                }
            }
        }
    }

    #[inline(always)]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/packed/out_ptr bounds.
    pub unsafe fn dispatch_iq1_m_r4_nolut(
        mat: *const BlockIq1MR4Nolut,
        nb: usize,
        row_start: usize,
        row_end: usize,
        packed: *const BlockQ8K,
        m: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/packed/out_ptr bounds.
        unsafe {
            match m {
                1 => matmul_iq1_m_r4_nolut_m1(mat, nb, row_start, row_end, packed, out_ptr.add(row_start)),
                2 => matmul_iq1_m_r4_nolut_mt::<2>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                3 => matmul_iq1_m_r4_nolut_mt::<3>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                4 => matmul_iq1_m_r4_nolut_mt::<4>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                5 => matmul_iq1_m_r4_nolut_mt::<5>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                6 => matmul_iq1_m_r4_nolut_mt::<6>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                7 => matmul_iq1_m_r4_nolut_mt::<7>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                8 => matmul_iq1_m_r4_nolut_mt::<8>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                _ => matmul_iq1_m_r4_nolut_general(mat, nb, row_start, row_end, packed, m, out_ptr, out_stride),
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/y/out_at_r0 bounds.
    pub unsafe fn matmul_iq2_xxs_r4_m1<const GATHER: bool>(
        mat: *const BlockIq2XxsR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        y: *const BlockQ8K,
        out_at_r0: *mut f32,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/y/out_at_r0 bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let v_eighth = _mm_set1_ps(0.125f32);
            let rg_start = row_start / 4;
            let rg_end = (row_end + 3) / 4;
            let total_blks = rg_end * nb;
            for rg in rg_start..rg_end {
                let r_base = rg * 4;
                let g = mat.add(rg * nb);
                let mut sum4 = _mm_setzero_ps();
                for i in 0..nb {
                    let b = &*g.add(i);
                    let blk_idx = rg * nb + i;
                    if blk_idx + 6 < total_blks {
                        let pf = mat.add(blk_idx + 6) as *const i8;
                        _mm_prefetch(pf, _MM_HINT_T1);
                        _mm_prefetch(pf.add(64), _MM_HINT_T1);
                        _mm_prefetch(pf.add(128), _MM_HINT_T1);
                        _mm_prefetch(pf.add(192), _MM_HINT_T1);
                        _mm_prefetch(pf.add(256), _MM_HINT_T1);
                    }
                    let yb = &*y.add(i);
                    let qp = yb.qs.as_ptr();
                    let q0 = _mm512_loadu_si512(qp as *const __m512i);
                    let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                    let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                    let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                    let wd4 = _mm_mul_ps(
                        _mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i)),
                        v_eighth,
                    );
                    let d4 = _mm_mul_ps(wd4, _mm_set1_ps(yb.d));

                    macro_rules! eval_row {
                        ($blk:expr, $k:expr) => {{
                            let sc = &$blk.sc4[$k];
                            let gp = $blk.gidx[$k].as_ptr();
                            let sp = $blk.signs[$k].as_ptr();
                            let w0 = iq2xxs_r4_gather8::<GATHER>(gp);
                            let m0 = (sp as *const u64).read_unaligned();
                            let mut sumi0 = dpwssd_epi32(
                                zero,
                                _mm512_maddubs_epi16(w0, _mm512_mask_sub_epi8(q0, m0, zero, q0)),
                                pack_sc2_i16((2 * (sc[0] & 15) + 1) as i16, (2 * (sc[0] >> 4) + 1) as i16),
                            );
                            let w1 = iq2xxs_r4_gather8::<GATHER>(gp.add(8));
                            let m1 = (sp.add(8) as *const u64).read_unaligned();
                            let mut sumi1 = dpwssd_epi32(
                                zero,
                                _mm512_maddubs_epi16(w1, _mm512_mask_sub_epi8(q1, m1, zero, q1)),
                                pack_sc2_i16((2 * (sc[1] & 15) + 1) as i16, (2 * (sc[1] >> 4) + 1) as i16),
                            );
                            let w2 = iq2xxs_r4_gather8::<GATHER>(gp.add(16));
                            let m2 = (sp.add(16) as *const u64).read_unaligned();
                            sumi0 = dpwssd_epi32(
                                sumi0,
                                _mm512_maddubs_epi16(w2, _mm512_mask_sub_epi8(q2, m2, zero, q2)),
                                pack_sc2_i16((2 * (sc[2] & 15) + 1) as i16, (2 * (sc[2] >> 4) + 1) as i16),
                            );
                            let w3 = iq2xxs_r4_gather8::<GATHER>(gp.add(24));
                            let m3 = (sp.add(24) as *const u64).read_unaligned();
                            sumi1 = dpwssd_epi32(
                                sumi1,
                                _mm512_maddubs_epi16(w3, _mm512_mask_sub_epi8(q3, m3, zero, q3)),
                                pack_sc2_i16((2 * (sc[3] & 15) + 1) as i16, (2 * (sc[3] >> 4) + 1) as i16),
                            );
                            fold512_to_256(_mm512_add_epi32(sumi0, sumi1))
                        }};
                    }
                    let a0 = eval_row!(b, 0);
                    let b1 = &*fence_row_ptr!(a0, b as *const BlockIq2XxsR4);
                    let a1 = eval_row!(b1, 1);
                    let b2 = &*fence_row_ptr!(a1, b as *const BlockIq2XxsR4);
                    let a2 = eval_row!(b2, 2);
                    let b3 = &*fence_row_ptr!(a2, b as *const BlockIq2XxsR4);
                    let a3 = eval_row!(b3, 3);
                    let i4 = hsum_4x_epi32_256_to_m128(a0, a1, a2, a3);
                    sum4 = _mm_fmadd_ps(d4, _mm_cvtepi32_ps(i4), sum4);
                }
                store_r4_m1_slice(out_at_r0, r_base, row_start, row_end, sum4);
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
    pub unsafe fn matmul_iq2_xxs_r4_mt<const M: usize, const GATHER: bool>(
        mat: *const BlockIq2XxsR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        yp: *const BlockQ8K,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let zero256 = _mm256_setzero_si256();
            let m_lo4 = _mm_set1_epi8(0x0f);
            let one8 = _mm_set1_epi8(1);
            let shuf_s01 = _mm256_setr_epi8(
                0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 2,
                1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3,
            );
            let shuf_s23 = _mm256_setr_epi8(
                4, 4, 4, 4, 6, 6, 6, 6, 4, 4, 4, 4, 6, 6, 6, 6,
                5, 5, 5, 5, 7, 7, 7, 7, 5, 5, 5, 5, 7, 7, 7, 7,
            );
            let v_eighth = _mm_set1_ps(0.125f32);

            let rg_start = row_start / 4;
            let rg_end = (row_end + 3) / 4;
            let total_blks = rg_end * nb;
            for rg in rg_start..rg_end {
                let r_base = rg * 4;
                let g = mat.add(rg * nb);
                let mut sum_lo = [_mm_setzero_ps(); 4];
                let mut sum_hi = [_mm_setzero_ps(); 4];
                for i in 0..nb {
                    let b = &*g.add(i);
                    let blk_idx = rg * nb + i;
                    if blk_idx + 3 < total_blks {
                        let pf = mat.add(blk_idx + 3) as *const i8;
                        _mm_prefetch(pf, _MM_HINT_T1);
                        _mm_prefetch(pf.add(64), _MM_HINT_T1);
                        _mm_prefetch(pf.add(128), _MM_HINT_T1);
                        _mm_prefetch(pf.add(192), _MM_HINT_T1);
                        _mm_prefetch(pf.add(256), _MM_HINT_T1);
                    }
                    let yb = yp.add(i * M);
                    let d_lo = _mm_set_ps(
                        if M > 3 { (*yb.add(3)).d } else { 0.0 },
                        if M > 2 { (*yb.add(2)).d } else { 0.0 },
                        (*yb.add(1)).d,
                        (*yb).d,
                    );
                    let d_hi = if M > 4 {
                        _mm_set_ps(
                            if M > 7 { (*yb.add(7)).d } else { 0.0 },
                            if M > 6 { (*yb.add(6)).d } else { 0.0 },
                            if M > 5 { (*yb.add(5)).d } else { 0.0 },
                            (*yb.add(4)).d,
                        )
                    } else {
                        _mm_setzero_ps()
                    };
                    let wd4 = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i)), v_eighth);
                    let wd_k_arr = [
                        _mm_shuffle_ps(wd4, wd4, 0x00),
                        _mm_shuffle_ps(wd4, wd4, 0x55),
                        _mm_shuffle_ps(wd4, wd4, 0xaa),
                        _mm_shuffle_ps(wd4, wd4, 0xff),
                    ];

                    for k in 0..4 {
                        let mut yb_k = yb;
                        if M >= 3 {
                            core::arch::asm!("/* {0} */", inout(reg) yb_k, options(nomem, nostack, preserves_flags));
                        }
                        let sc32 = (b.sc4[k].as_ptr() as *const u32).read_unaligned();
                        let sr = _mm_cvtsi32_si128(sc32 as i32);
                        let s8 = _mm_unpacklo_epi8(
                            _mm_and_si128(sr, m_lo4),
                            _mm_and_si128(_mm_srli_epi16(sr, 4), m_lo4),
                        );
                        let scb = _mm256_broadcastsi128_si256(_mm_or_si128(_mm_add_epi8(s8, s8), one8));
                        let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(scb, shuf_s01));
                        let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(scb, shuf_s23));

                        let gp = b.gidx[k].as_ptr();
                        let sp = b.signs[k].as_ptr();
                        let w0 = iq2xxs_r4_gather8::<GATHER>(gp);
                        let w1 = iq2xxs_r4_gather8::<GATHER>(gp.add(8));
                        let w2 = iq2xxs_r4_gather8::<GATHER>(gp.add(16));
                        let w3 = iq2xxs_r4_gather8::<GATHER>(gp.add(24));
                        let m0 = (sp as *const u64).read_unaligned();
                        let m1 = (sp.add(8) as *const u64).read_unaligned();
                        let m2 = (sp.add(16) as *const u64).read_unaligned();
                        let m3 = (sp.add(24) as *const u64).read_unaligned();

                        let eval_t = |t: usize| -> __m256i {
                            let qp = (*yb_k.add(t)).qs.as_ptr();
                            let q0 = _mm512_loadu_si512(qp as *const __m512i);
                            let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                            let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                            let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                            let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                            let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                            let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                            let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                            let az = _mm512_add_epi32(
                                _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                                _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                            );
                            fold512_to_256(az)
                        };

                        let wd_k = wd_k_arr[k];
                        let t0 = eval_t(0);
                        let t1 = eval_t(1);
                        let t2 = if M > 2 { eval_t(2) } else { zero256 };
                        let t3 = if M > 3 { eval_t(3) } else { zero256 };
                        let tot_lo = hsum256_4x_epi32(t0, t1, t2, t3);
                        sum_lo[k] = _mm_fmadd_ps(_mm_mul_ps(wd_k, d_lo), _mm_cvtepi32_ps(tot_lo), sum_lo[k]);

                        if M > 4 {
                            let t4 = eval_t(4);
                            let t5 = if M > 5 { eval_t(5) } else { zero256 };
                            let t6 = if M > 6 { eval_t(6) } else { zero256 };
                            let t7 = if M > 7 { eval_t(7) } else { zero256 };
                            let tot_hi = hsum256_4x_epi32(t4, t5, t6, t7);
                            sum_hi[k] = _mm_fmadd_ps(_mm_mul_ps(wd_k, d_hi), _mm_cvtepi32_ps(tot_hi), sum_hi[k]);
                        }
                    }
                }
                let (c0, c1, c2, c3) = transpose4_ps(sum_lo[0], sum_lo[1], sum_lo[2], sum_lo[3]);
                store_r4_row_group(out_ptr, out_stride, 0, r_base, row_start, row_end, c0);
                store_r4_row_group(out_ptr, out_stride, 1, r_base, row_start, row_end, c1);
                if M > 2 {
                    store_r4_row_group(out_ptr, out_stride, 2, r_base, row_start, row_end, c2);
                }
                if M > 3 {
                    store_r4_row_group(out_ptr, out_stride, 3, r_base, row_start, row_end, c3);
                }
                if M > 4 {
                    let (c4, c5, c6, c7) = transpose4_ps(sum_hi[0], sum_hi[1], sum_hi[2], sum_hi[3]);
                    store_r4_row_group(out_ptr, out_stride, 4, r_base, row_start, row_end, c4);
                    if M > 5 {
                        store_r4_row_group(out_ptr, out_stride, 5, r_base, row_start, row_end, c5);
                    }
                    if M > 6 {
                        store_r4_row_group(out_ptr, out_stride, 6, r_base, row_start, row_end, c6);
                    }
                    if M > 7 {
                        store_r4_row_group(out_ptr, out_stride, 7, r_base, row_start, row_end, c7);
                    }
                }
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
    pub unsafe fn matmul_iq2_xxs_r4_general<const GATHER: bool>(
        mat: *const BlockIq2XxsR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        yp: *const BlockQ8K,
        m_tok: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let zero_ps = _mm256_setzero_ps();
            let m_lo4 = _mm_set1_epi8(0x0f);
            let one8 = _mm_set1_epi8(1);
            let shuf_s01 = _mm256_setr_epi8(
                0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 2,
                1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3,
            );
            let shuf_s23 = _mm256_setr_epi8(
                4, 4, 4, 4, 6, 6, 6, 6, 4, 4, 4, 4, 6, 6, 6, 6,
                5, 5, 5, 5, 7, 7, 7, 7, 5, 5, 5, 5, 7, 7, 7, 7,
            );

            let rg_start = row_start / 4;
            let rg_end = (row_end + 3) / 4;
            let total_blks = rg_end * nb;
            let mut sum = [[0.0f32; 32]; 4];
            for rg in rg_start..rg_end {
                let r_base = rg * 4;
                let k0 = row_start.saturating_sub(r_base);
                let k1 = (row_end - r_base).min(4);
                let g = mat.add(rg * nb);
                for k in 0..4 {
                    let p = sum[k].as_mut_ptr();
                    _mm256_storeu_ps(p, zero_ps);
                    _mm256_storeu_ps(p.add(8), zero_ps);
                    _mm256_storeu_ps(p.add(16), zero_ps);
                    _mm256_storeu_ps(p.add(24), zero_ps);
                }
                for i in 0..nb {
                    let b = &*g.add(i);
                    let blk_idx = rg * nb + i;
                    if blk_idx + 3 < total_blks {
                        let pf = mat.add(blk_idx + 3) as *const i8;
                        _mm_prefetch(pf, _MM_HINT_T1);
                        _mm_prefetch(pf.add(64), _MM_HINT_T1);
                        _mm_prefetch(pf.add(128), _MM_HINT_T1);
                        _mm_prefetch(pf.add(192), _MM_HINT_T1);
                        _mm_prefetch(pf.add(256), _MM_HINT_T1);
                    }
                    let yb = yp.add(i * m_tok);
                    for k in k0..k1 {
                        let mut yb_k = yb;
                        core::arch::asm!("/* {0} */", inout(reg) yb_k, options(nomem, nostack, preserves_flags));
                        let wd = f16_to_f32_hw(b.d[k]) * 0.125f32;
                        let wd4 = _mm_set1_ps(wd);
                        let sc32 = (b.sc4[k].as_ptr() as *const u32).read_unaligned();
                        let sr = _mm_cvtsi32_si128(sc32 as i32);
                        let s8 = _mm_unpacklo_epi8(
                            _mm_and_si128(sr, m_lo4),
                            _mm_and_si128(_mm_srli_epi16(sr, 4), m_lo4),
                        );
                        let scb = _mm256_broadcastsi128_si256(_mm_or_si128(_mm_add_epi8(s8, s8), one8));
                        let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(scb, shuf_s01));
                        let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(scb, shuf_s23));

                        let gp = b.gidx[k].as_ptr();
                        let sp = b.signs[k].as_ptr();
                        let w0 = iq2xxs_r4_gather8::<GATHER>(gp);
                        let w1 = iq2xxs_r4_gather8::<GATHER>(gp.add(8));
                        let w2 = iq2xxs_r4_gather8::<GATHER>(gp.add(16));
                        let w3 = iq2xxs_r4_gather8::<GATHER>(gp.add(24));
                        let m0 = (sp as *const u64).read_unaligned();
                        let m1 = (sp.add(8) as *const u64).read_unaligned();
                        let m2 = (sp.add(16) as *const u64).read_unaligned();
                        let m3 = (sp.add(24) as *const u64).read_unaligned();

                        let eval1 = |yt: &BlockQ8K| -> __m256i {
                            let qp = yt.qs.as_ptr();
                            let q0 = _mm512_loadu_si512(qp as *const __m512i);
                            let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                            let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                            let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                            let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                            let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                            let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                            let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                            let az = _mm512_add_epi32(
                                _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                                _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                            );
                            fold512_to_256(az)
                        };

                        let mut t = 0usize;
                        while t + 4 <= m_tok {
                            let y0 = &*yb_k.add(t);
                            let y1 = &*yb_k.add(t + 1);
                            let y2 = &*yb_k.add(t + 2);
                            let y3 = &*yb_k.add(t + 3);
                            let tot4 = hsum256_4x_epi32(eval1(y0), eval1(y1), eval1(y2), eval1(y3));
                            let d4 = _mm_set_ps(y3.d, y2.d, y1.d, y0.d);
                            let cur = _mm_loadu_ps(sum[k].as_ptr().add(t));
                            _mm_storeu_ps(
                                sum[k].as_mut_ptr().add(t),
                                _mm_fmadd_ps(_mm_mul_ps(wd4, d4), _mm_cvtepi32_ps(tot4), cur),
                            );
                            t += 4;
                        }
                        while t < m_tok {
                            let y0 = &*yb_k.add(t);
                            let tot = hsum256_epi32(eval1(y0));
                            let cur = *sum[k].get_unchecked(t);
                            *sum[k].get_unchecked_mut(t) = (wd * y0.d).mul_add(tot as f32, cur);
                            t += 1;
                        }
                    }
                }
                for t in 0..m_tok {
                    for k in k0..k1 {
                        *out_ptr.add(t * out_stride + r_base + k) = *sum[k].get_unchecked(t);
                    }
                }
            }
        }
    }

    #[inline(always)]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/packed/out_ptr bounds.
    pub unsafe fn dispatch_iq2_xxs_r4<const GATHER: bool>(
        mat: *const BlockIq2XxsR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        packed: *const BlockQ8K,
        m: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/packed/out_ptr bounds.
        unsafe {
            match m {
                1 => matmul_iq2_xxs_r4_m1::<GATHER>(mat, nb, row_start, row_end, packed, out_ptr.add(row_start)),
                2 => matmul_iq2_xxs_r4_mt::<2, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                3 => matmul_iq2_xxs_r4_mt::<3, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                4 => matmul_iq2_xxs_r4_mt::<4, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                5 => matmul_iq2_xxs_r4_mt::<5, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                6 => matmul_iq2_xxs_r4_mt::<6, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                7 => matmul_iq2_xxs_r4_mt::<7, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                8 => matmul_iq2_xxs_r4_mt::<8, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                _ => matmul_iq2_xxs_r4_general::<GATHER>(mat, nb, row_start, row_end, packed, m, out_ptr, out_stride),
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: caller ensures AVX-512 VNNI support and k < 4 within BlockIq2XsR4.
    unsafe fn eval_iq2xs_r4_m1_row<const GATHER: bool>(
        b: &BlockIq2XsR4,
        k: usize,
        q0: __m512i,
        q1: __m512i,
        q2: __m512i,
        q3: __m512i,
        zero: __m512i,
        sc_idx: __m512i,
        b256: __m256i,
    ) -> __m256i {
        // SAFETY: caller ensures AVX-512 VNNI support and k < 4 within BlockIq2XsR4.
        unsafe {
            let sc = &b.sc[k];
            let lp = b.idx_lo[k].as_ptr();
            let hi = b.idx_hi[k];
            let sp = b.signs[k].as_ptr();

            let w0 = iq2xs_r4_gather8::<GATHER>(lp, hi as u8, b256);
            let m0 = (sp as *const u64).read_unaligned();
            let sc0 = pack_sc4_i16(
                (2 * (sc[0] & 15) + 1) as i16,
                (2 * (sc[0] >> 4) + 1) as i16,
                (2 * (sc[1] & 15) + 1) as i16,
                (2 * (sc[1] >> 4) + 1) as i16,
                sc_idx,
            );
            let mut sumi0 = dpwssd_epi32(zero, _mm512_maddubs_epi16(w0, _mm512_mask_sub_epi8(q0, m0, zero, q0)), sc0);

            let mut lp1 = lp;
            let mut sp1 = sp;
            if !GATHER {
                core::arch::asm!("/* {0} {1} */", inout(reg) lp1, inout(reg) sp1, options(nomem, nostack, preserves_flags));
            }
            let w1 = iq2xs_r4_gather8::<GATHER>(lp1.add(8), (hi >> 8) as u8, b256);
            let m1 = (sp1.add(8) as *const u64).read_unaligned();
            let sc1 = pack_sc4_i16(
                (2 * (sc[2] & 15) + 1) as i16,
                (2 * (sc[2] >> 4) + 1) as i16,
                (2 * (sc[3] & 15) + 1) as i16,
                (2 * (sc[3] >> 4) + 1) as i16,
                sc_idx,
            );
            let mut sumi1 = dpwssd_epi32(zero, _mm512_maddubs_epi16(w1, _mm512_mask_sub_epi8(q1, m1, zero, q1)), sc1);

            let mut lp2 = lp1;
            let mut sp2 = sp1;
            if !GATHER {
                core::arch::asm!("/* {0} {1} */", inout(reg) lp2, inout(reg) sp2, options(nomem, nostack, preserves_flags));
            }
            let w2 = iq2xs_r4_gather8::<GATHER>(lp2.add(16), (hi >> 16) as u8, b256);
            let m2 = (sp2.add(16) as *const u64).read_unaligned();
            let sc2 = pack_sc4_i16(
                (2 * (sc[4] & 15) + 1) as i16,
                (2 * (sc[4] >> 4) + 1) as i16,
                (2 * (sc[5] & 15) + 1) as i16,
                (2 * (sc[5] >> 4) + 1) as i16,
                sc_idx,
            );
            sumi0 = dpwssd_epi32(sumi0, _mm512_maddubs_epi16(w2, _mm512_mask_sub_epi8(q2, m2, zero, q2)), sc2);

            let mut lp3 = lp2;
            let mut sp3 = sp2;
            if !GATHER {
                core::arch::asm!("/* {0} {1} */", inout(reg) lp3, inout(reg) sp3, options(nomem, nostack, preserves_flags));
            }
            let w3 = iq2xs_r4_gather8::<GATHER>(lp3.add(24), (hi >> 24) as u8, b256);
            let m3 = (sp3.add(24) as *const u64).read_unaligned();
            let sc3 = pack_sc4_i16(
                (2 * (sc[6] & 15) + 1) as i16,
                (2 * (sc[6] >> 4) + 1) as i16,
                (2 * (sc[7] & 15) + 1) as i16,
                (2 * (sc[7] >> 4) + 1) as i16,
                sc_idx,
            );
            sumi1 = dpwssd_epi32(sumi1, _mm512_maddubs_epi16(w3, _mm512_mask_sub_epi8(q3, m3, zero, q3)), sc3);
            fold512_to_256(_mm512_add_epi32(sumi0, sumi1))
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/y/out_at_r0 bounds.
    pub unsafe fn matmul_iq2_xs_r4_m1<const GATHER: bool>(
        mat: *const BlockIq2XsR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        y: *const BlockQ8K,
        out_at_r0: *mut f32,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/y/out_at_r0 bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let sc_idx = sc4_perm_idx();
            let b256 = _mm256_set1_epi32(256);
            let v_eighth = _mm_set1_ps(0.125f32);

            let rg_start = row_start / 4;
            let rg_end = (row_end + 3) / 4;
            let total_blks = rg_end * nb;
            for rg in rg_start..rg_end {
                let r_base = rg * 4;
                let g = mat.add(rg * nb);
                let mut sum4 = _mm_setzero_ps();
                for i in 0..nb {
                    let b = &*g.add(i);
                    let blk_idx = rg * nb + i;
                    if blk_idx + 6 < total_blks {
                        let pf = mat.add(blk_idx + 6) as *const i8;
                        _mm_prefetch(pf, _MM_HINT_T1);
                        _mm_prefetch(pf.add(64), _MM_HINT_T1);
                        _mm_prefetch(pf.add(128), _MM_HINT_T1);
                        _mm_prefetch(pf.add(192), _MM_HINT_T1);
                        _mm_prefetch(pf.add(256), _MM_HINT_T1);
                    }
                    let yb = &*y.add(i);
                    let qp = yb.qs.as_ptr();
                    let q0 = _mm512_loadu_si512(qp as *const __m512i);
                    let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                    let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                    let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                    let wd4 = _mm_mul_ps(
                        _mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i)),
                        v_eighth,
                    );
                    let d4 = _mm_mul_ps(wd4, _mm_set1_ps(yb.d));

                    let a0 = eval_iq2xs_r4_m1_row::<GATHER>(b, 0, q0, q1, q2, q3, zero, sc_idx, b256);
                    let b1 = &*fence_row_ptr!(a0, b as *const BlockIq2XsR4);
                    let a1 = eval_iq2xs_r4_m1_row::<GATHER>(b1, 1, q0, q1, q2, q3, zero, sc_idx, b256);
                    let b2 = &*fence_row_ptr!(a1, b as *const BlockIq2XsR4);
                    let a2 = eval_iq2xs_r4_m1_row::<GATHER>(b2, 2, q0, q1, q2, q3, zero, sc_idx, b256);
                    let b3 = &*fence_row_ptr!(a2, b as *const BlockIq2XsR4);
                    let a3 = eval_iq2xs_r4_m1_row::<GATHER>(b3, 3, q0, q1, q2, q3, zero, sc_idx, b256);
                    let i4 = hsum_4x_epi32_256_to_m128(a0, a1, a2, a3);
                    sum4 = _mm_fmadd_ps(d4, _mm_cvtepi32_ps(i4), sum4);
                }
                store_r4_m1_slice(out_at_r0, r_base, row_start, row_end, sum4);
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
    pub unsafe fn matmul_iq2_xs_r4_mt<const M: usize, const GATHER: bool>(
        mat: *const BlockIq2XsR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        yp: *const BlockQ8K,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let zero256 = _mm256_setzero_si256();
            let m_lo4 = _mm_set1_epi8(0x0f);
            let one8 = _mm_set1_epi8(1);
            let shuf_sc = _mm256_setr_epi8(
                0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5,
                2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
            );
            let b256 = _mm256_set1_epi32(256);
            let v_eighth = _mm_set1_ps(0.125f32);

            let rg_start = row_start / 4;
            let rg_end = (row_end + 3) / 4;
            let total_blks = rg_end * nb;
            for rg in rg_start..rg_end {
                let r_base = rg * 4;
                let g = mat.add(rg * nb);
                let mut sum_lo = [_mm_setzero_ps(); 4];
                let mut sum_hi = [_mm_setzero_ps(); 4];
                for i in 0..nb {
                    let b = &*g.add(i);
                    let blk_idx = rg * nb + i;
                    if blk_idx + 3 < total_blks {
                        let pf = mat.add(blk_idx + 3) as *const i8;
                        _mm_prefetch(pf, _MM_HINT_T1);
                        _mm_prefetch(pf.add(64), _MM_HINT_T1);
                        _mm_prefetch(pf.add(128), _MM_HINT_T1);
                        _mm_prefetch(pf.add(192), _MM_HINT_T1);
                        _mm_prefetch(pf.add(256), _MM_HINT_T1);
                    }
                    let yb = yp.add(i * M);
                    let d_lo = _mm_set_ps(
                        if M > 3 { (*yb.add(3)).d } else { 0.0 },
                        if M > 2 { (*yb.add(2)).d } else { 0.0 },
                        (*yb.add(1)).d,
                        (*yb).d,
                    );
                    let d_hi = if M > 4 {
                        _mm_set_ps(
                            if M > 7 { (*yb.add(7)).d } else { 0.0 },
                            if M > 6 { (*yb.add(6)).d } else { 0.0 },
                            if M > 5 { (*yb.add(5)).d } else { 0.0 },
                            (*yb.add(4)).d,
                        )
                    } else {
                        _mm_setzero_ps()
                    };
                    let wd4 = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i)), v_eighth);
                    let wd_k_arr = [
                        _mm_shuffle_ps(wd4, wd4, 0x00),
                        _mm_shuffle_ps(wd4, wd4, 0x55),
                        _mm_shuffle_ps(wd4, wd4, 0xaa),
                        _mm_shuffle_ps(wd4, wd4, 0xff),
                    ];

                    for k in 0..4 {
                        let mut yb_k = yb;
                        if M >= 3 {
                            core::arch::asm!("/* {0} */", inout(reg) yb_k, options(nomem, nostack, preserves_flags));
                        }
                        let sc_raw = _mm_loadl_epi64(b.sc[k].as_ptr() as *const __m128i);
                        let s16 = _mm_unpacklo_epi8(
                            _mm_and_si128(sc_raw, m_lo4),
                            _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                        );
                        let sc16_b = _mm_or_si128(_mm_add_epi8(s16, s16), one8);
                        let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(sc16_b),
                            shuf_sc,
                        ));
                        let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                            shuf_sc,
                        ));

                        let lp = b.idx_lo[k].as_ptr();
                        let hi = b.idx_hi[k];
                        let sp = b.signs[k].as_ptr();
                        let w0 = iq2xs_r4_gather8::<GATHER>(lp, hi as u8, b256);
                        let w1 = iq2xs_r4_gather8::<GATHER>(lp.add(8), (hi >> 8) as u8, b256);
                        let w2 = iq2xs_r4_gather8::<GATHER>(lp.add(16), (hi >> 16) as u8, b256);
                        let w3 = iq2xs_r4_gather8::<GATHER>(lp.add(24), (hi >> 24) as u8, b256);
                        let m0 = (sp as *const u64).read_unaligned();
                        let m1 = (sp.add(8) as *const u64).read_unaligned();
                        let m2 = (sp.add(16) as *const u64).read_unaligned();
                        let m3 = (sp.add(24) as *const u64).read_unaligned();

                        let eval_t = |t: usize| -> __m256i {
                            let qp = (*yb_k.add(t)).qs.as_ptr();
                            let q0 = _mm512_loadu_si512(qp as *const __m512i);
                            let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                            let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                            let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                            let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                            let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                            let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                            let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                            let az = _mm512_add_epi32(
                                _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                                _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                            );
                            fold512_to_256(az)
                        };

                        let wd_k = wd_k_arr[k];
                        let t0 = eval_t(0);
                        let t1 = eval_t(1);
                        let t2 = if M > 2 { eval_t(2) } else { zero256 };
                        let t3 = if M > 3 { eval_t(3) } else { zero256 };
                        let tot_lo = hsum256_4x_epi32(t0, t1, t2, t3);
                        sum_lo[k] = _mm_fmadd_ps(_mm_mul_ps(wd_k, d_lo), _mm_cvtepi32_ps(tot_lo), sum_lo[k]);

                        if M > 4 {
                            let t4 = eval_t(4);
                            let t5 = if M > 5 { eval_t(5) } else { zero256 };
                            let t6 = if M > 6 { eval_t(6) } else { zero256 };
                            let t7 = if M > 7 { eval_t(7) } else { zero256 };
                            let tot_hi = hsum256_4x_epi32(t4, t5, t6, t7);
                            sum_hi[k] = _mm_fmadd_ps(_mm_mul_ps(wd_k, d_hi), _mm_cvtepi32_ps(tot_hi), sum_hi[k]);
                        }
                    }
                }
                let (c0, c1, c2, c3) = transpose4_ps(sum_lo[0], sum_lo[1], sum_lo[2], sum_lo[3]);
                store_r4_row_group(out_ptr, out_stride, 0, r_base, row_start, row_end, c0);
                store_r4_row_group(out_ptr, out_stride, 1, r_base, row_start, row_end, c1);
                if M > 2 {
                    store_r4_row_group(out_ptr, out_stride, 2, r_base, row_start, row_end, c2);
                }
                if M > 3 {
                    store_r4_row_group(out_ptr, out_stride, 3, r_base, row_start, row_end, c3);
                }
                if M > 4 {
                    let (c4, c5, c6, c7) = transpose4_ps(sum_hi[0], sum_hi[1], sum_hi[2], sum_hi[3]);
                    store_r4_row_group(out_ptr, out_stride, 4, r_base, row_start, row_end, c4);
                    if M > 5 {
                        store_r4_row_group(out_ptr, out_stride, 5, r_base, row_start, row_end, c5);
                    }
                    if M > 6 {
                        store_r4_row_group(out_ptr, out_stride, 6, r_base, row_start, row_end, c6);
                    }
                    if M > 7 {
                        store_r4_row_group(out_ptr, out_stride, 7, r_base, row_start, row_end, c7);
                    }
                }
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
    pub unsafe fn matmul_iq2_xs_r4_general<const GATHER: bool>(
        mat: *const BlockIq2XsR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        yp: *const BlockQ8K,
        m_tok: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let zero_ps = _mm256_setzero_ps();
            let m_lo4 = _mm_set1_epi8(0x0f);
            let one8 = _mm_set1_epi8(1);
            let shuf_sc = _mm256_setr_epi8(
                0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5,
                2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
            );
            let b256 = _mm256_set1_epi32(256);

            let rg_start = row_start / 4;
            let rg_end = (row_end + 3) / 4;
            let total_blks = rg_end * nb;
            let mut sum = [[0.0f32; 32]; 4];
            for rg in rg_start..rg_end {
                let r_base = rg * 4;
                let k0 = row_start.saturating_sub(r_base);
                let k1 = (row_end - r_base).min(4);
                let g = mat.add(rg * nb);
                for k in 0..4 {
                    let p = sum[k].as_mut_ptr();
                    _mm256_storeu_ps(p, zero_ps);
                    _mm256_storeu_ps(p.add(8), zero_ps);
                    _mm256_storeu_ps(p.add(16), zero_ps);
                    _mm256_storeu_ps(p.add(24), zero_ps);
                }
                for i in 0..nb {
                    let b = &*g.add(i);
                    let blk_idx = rg * nb + i;
                    if blk_idx + 3 < total_blks {
                        let pf = mat.add(blk_idx + 3) as *const i8;
                        _mm_prefetch(pf, _MM_HINT_T1);
                        _mm_prefetch(pf.add(64), _MM_HINT_T1);
                        _mm_prefetch(pf.add(128), _MM_HINT_T1);
                        _mm_prefetch(pf.add(192), _MM_HINT_T1);
                        _mm_prefetch(pf.add(256), _MM_HINT_T1);
                    }
                    let yb = yp.add(i * m_tok);
                    for k in k0..k1 {
                        let mut yb_k = yb;
                        core::arch::asm!("/* {0} */", inout(reg) yb_k, options(nomem, nostack, preserves_flags));
                        let wd = f16_to_f32_hw(b.d[k]) * 0.125f32;
                        let wd4 = _mm_set1_ps(wd);
                        let sc_raw = _mm_loadl_epi64(b.sc[k].as_ptr() as *const __m128i);
                        let s16 = _mm_unpacklo_epi8(
                            _mm_and_si128(sc_raw, m_lo4),
                            _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                        );
                        let sc16_b = _mm_or_si128(_mm_add_epi8(s16, s16), one8);
                        let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(sc16_b),
                            shuf_sc,
                        ));
                        let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                            shuf_sc,
                        ));

                        let lp = b.idx_lo[k].as_ptr();
                        let hi = b.idx_hi[k];
                        let sp = b.signs[k].as_ptr();
                        let w0 = iq2xs_r4_gather8::<GATHER>(lp, hi as u8, b256);
                        let w1 = iq2xs_r4_gather8::<GATHER>(lp.add(8), (hi >> 8) as u8, b256);
                        let w2 = iq2xs_r4_gather8::<GATHER>(lp.add(16), (hi >> 16) as u8, b256);
                        let w3 = iq2xs_r4_gather8::<GATHER>(lp.add(24), (hi >> 24) as u8, b256);
                        let m0 = (sp as *const u64).read_unaligned();
                        let m1 = (sp.add(8) as *const u64).read_unaligned();
                        let m2 = (sp.add(16) as *const u64).read_unaligned();
                        let m3 = (sp.add(24) as *const u64).read_unaligned();

                        let eval1 = |yt: &BlockQ8K| -> __m256i {
                            let qp = yt.qs.as_ptr();
                            let q0 = _mm512_loadu_si512(qp as *const __m512i);
                            let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                            let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                            let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                            let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                            let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                            let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                            let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                            let az = _mm512_add_epi32(
                                _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                                _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                            );
                            fold512_to_256(az)
                        };

                        let mut t = 0usize;
                        while t + 4 <= m_tok {
                            let y0 = &*yb_k.add(t);
                            let y1 = &*yb_k.add(t + 1);
                            let y2 = &*yb_k.add(t + 2);
                            let y3 = &*yb_k.add(t + 3);
                            let tot4 = hsum256_4x_epi32(eval1(y0), eval1(y1), eval1(y2), eval1(y3));
                            let d4 = _mm_set_ps(y3.d, y2.d, y1.d, y0.d);
                            let cur = _mm_loadu_ps(sum[k].as_ptr().add(t));
                            _mm_storeu_ps(
                                sum[k].as_mut_ptr().add(t),
                                _mm_fmadd_ps(_mm_mul_ps(wd4, d4), _mm_cvtepi32_ps(tot4), cur),
                            );
                            t += 4;
                        }
                        while t < m_tok {
                            let y0 = &*yb_k.add(t);
                            let tot = hsum256_epi32(eval1(y0));
                            let cur = *sum[k].get_unchecked(t);
                            *sum[k].get_unchecked_mut(t) = (wd * y0.d).mul_add(tot as f32, cur);
                            t += 1;
                        }
                    }
                }
                for t in 0..m_tok {
                    for k in k0..k1 {
                        *out_ptr.add(t * out_stride + r_base + k) = *sum[k].get_unchecked(t);
                    }
                }
            }
        }
    }

    #[inline(always)]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/packed/out_ptr bounds.
    pub unsafe fn dispatch_iq2_xs_r4<const GATHER: bool>(
        mat: *const BlockIq2XsR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        packed: *const BlockQ8K,
        m: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/packed/out_ptr bounds.
        unsafe {
            match m {
                1 => matmul_iq2_xs_r4_m1::<GATHER>(mat, nb, row_start, row_end, packed, out_ptr.add(row_start)),
                2 => matmul_iq2_xs_r4_mt::<2, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                3 => matmul_iq2_xs_r4_mt::<3, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                4 => matmul_iq2_xs_r4_mt::<4, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                5 => matmul_iq2_xs_r4_mt::<5, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                6 => matmul_iq2_xs_r4_mt::<6, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                7 => matmul_iq2_xs_r4_mt::<7, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                8 => matmul_iq2_xs_r4_mt::<8, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                _ => matmul_iq2_xs_r4_general::<GATHER>(mat, nb, row_start, row_end, packed, m, out_ptr, out_stride),
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX-512/BMI2 support and idx_lo_p points to 8 readable bytes.
    unsafe fn iq2s_gather8<const GATHER: bool>(idx_lo_p: *const u8, qh16: u16) -> __m512i {
        // SAFETY: caller ensures AVX-512/BMI2 support and idx_lo_p points to 8 readable bytes.
        unsafe {
            if GATHER {
                let hi8 = _pdep_u64(qh16 as u64, 0x0303_0303_0303_0303_u64);
                let idx16 = _mm_unpacklo_epi8(
                    _mm_loadl_epi64(idx_lo_p as *const __m128i),
                    _mm_cvtsi64_si128(hi8 as i64),
                );
                let idx8 = _mm256_cvtepu16_epi32(idx16);
                _mm512_i32gather_epi64::<8>(idx8, IQ2S_GRID.as_ptr() as *const i64)
            } else {
                let g = (idx_lo_p as *const [u8; 8]).read_unaligned();
                let h = qh16 as usize;
                _mm512_set_epi64(
                    *IQ2S_GRID.get_unchecked((g[7] as usize) | (((h >> 14) & 3) << 8)) as i64,
                    *IQ2S_GRID.get_unchecked((g[6] as usize) | (((h >> 12) & 3) << 8)) as i64,
                    *IQ2S_GRID.get_unchecked((g[5] as usize) | (((h >> 10) & 3) << 8)) as i64,
                    *IQ2S_GRID.get_unchecked((g[4] as usize) | (((h >> 8) & 3) << 8)) as i64,
                    *IQ2S_GRID.get_unchecked((g[3] as usize) | (((h >> 6) & 3) << 8)) as i64,
                    *IQ2S_GRID.get_unchecked((g[2] as usize) | (((h >> 4) & 3) << 8)) as i64,
                    *IQ2S_GRID.get_unchecked((g[1] as usize) | (((h >> 2) & 3) << 8)) as i64,
                    *IQ2S_GRID.get_unchecked((g[0] as usize) | ((h & 3) << 8)) as i64,
                )
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX-512/BMI2 support and blk points to a valid 82-byte IQ2_S block.
    unsafe fn decode_iq2_s_pair<const GATHER: bool>(blk: *const u8, p: usize) -> (__m512i, u64, __m512i) {
        // SAFETY: caller ensures AVX-512/BMI2 support and blk points to a valid 82-byte IQ2_S block.
        unsafe {
            let qh16 = (blk.add(66 + p * 2) as *const u16).read_unaligned();
            let g = iq2s_gather8::<GATHER>(blk.add(2 + p * 8), qh16);
            let mask64 = (blk.add(34 + p * 8) as *const u64).read_unaligned();
            let sc_pair = (blk.add(74 + p * 2) as *const u16).read_unaligned();
            let sc_lo = _mm256_load_si256(
                IQ2XS_SC8_LUT.get_unchecked((sc_pair & 0xff) as usize).0.as_ptr() as *const __m256i,
            );
            let sc_hi = _mm256_load_si256(
                IQ2XS_SC8_LUT.get_unchecked((sc_pair >> 8) as usize).0.as_ptr() as *const __m256i,
            );
            let sc = _mm512_inserti64x4(_mm512_castsi256_si512(sc_lo), sc_hi, 1);
            (g, mask64, sc)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and raw_w spans y.len() * 82 bytes.
    pub unsafe fn dot_iq2_s_m1(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and raw_w spans y.len() * 82 bytes.
        unsafe {
            let nb = y.len();
            debug_assert_eq!(raw_w.len(), nb * 82);
            let zero = _mm512_setzero_si512();
            let sc_idx = sc4_perm_idx();
            let w_ptr = raw_w.as_ptr();
            let mut accumf = _mm256_setzero_ps();

            for i in 0..nb {
                let blk = w_ptr.add(i * 82);
                if i + 6 < nb {
                    _mm_prefetch(w_ptr.add((i + 6) * 82) as *const i8, _MM_HINT_T1);
                }
                let d = f16_to_f32_hw((blk as *const u16).read_unaligned()) * (y.get_unchecked(i).d * 0.125f32);
                let q8_ptr = y.get_unchecked(i).qs.as_ptr();
                let qh_all = (blk.add(66) as *const u64).read_unaligned();
                let mut sumi0 = zero;
                let mut sumi1 = zero;

                macro_rules! step_p {
                    ($p:expr, $sum:ident) => {
                        let w = iq2s_gather8::<false>(blk.add(2 + $p * 8), (qh_all >> ($p * 16)) as u16);
                        let m = (blk.add(34 + $p * 8) as *const u64).read_unaligned();
                        let q8 = _mm512_loadu_si512(q8_ptr.add($p * 64) as *const __m512i);
                        let p16 = _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q8, m, zero, q8));
                        let s0 = *blk.add(74 + $p * 2);
                        let s1 = *blk.add(74 + $p * 2 + 1);
                        let sc16 = pack_sc4_i16(
                            (2 * (s0 & 15) + 1) as i16,
                            (2 * (s0 >> 4) + 1) as i16,
                            (2 * (s1 & 15) + 1) as i16,
                            (2 * (s1 >> 4) + 1) as i16,
                            sc_idx,
                        );
                        $sum = dpwssd_epi32($sum, p16, sc16);
                    };
                }
                step_p!(0, sumi0);
                step_p!(1, sumi1);
                step_p!(2, sumi0);
                step_p!(3, sumi1);
                let s256 = fold512_to_256(_mm512_add_epi32(sumi0, sumi1));
                accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(s256), accumf);
            }
            hsum_ps_256(accumf)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX-512 VNNI/BMI2 support and blk points to a valid 82-byte IQ2_S block.
    unsafe fn eval_iq2_s_blk_m1<const GATHER: bool>(
        blk: *const u8,
        q0: __m512i,
        q1: __m512i,
        q2: __m512i,
        q3: __m512i,
        zero: __m512i,
        m_lo4: __m128i,
        one8: __m128i,
        shuf_sc: __m256i,
    ) -> __m256i {
        // SAFETY: caller ensures AVX-512 VNNI/BMI2 support and blk points to a valid 82-byte IQ2_S block.
        unsafe {
            let sc_raw = _mm_loadl_epi64(blk.add(74) as *const __m128i);
            let s16 = _mm_unpacklo_epi8(
                _mm_and_si128(sc_raw, m_lo4),
                _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
            );
            let sc16_b = _mm_or_si128(_mm_add_epi8(s16, s16), one8);
            let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                _mm256_broadcastsi128_si256(sc16_b),
                shuf_sc,
            ));
            let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                shuf_sc,
            ));
            let qh_all = (blk.add(66) as *const u64).read_unaligned();

            let w0 = iq2s_gather8::<GATHER>(blk.add(2), qh_all as u16);
            let m0 = (blk.add(34) as *const u64).read_unaligned();
            let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
            let w1 = iq2s_gather8::<GATHER>(blk.add(10), (qh_all >> 16) as u16);
            let m1 = (blk.add(42) as *const u64).read_unaligned();
            let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
            let az01 = _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01);

            let w2 = iq2s_gather8::<GATHER>(blk.add(18), (qh_all >> 32) as u16);
            let m2 = (blk.add(50) as *const u64).read_unaligned();
            let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
            let w3 = iq2s_gather8::<GATHER>(blk.add(26), (qh_all >> 48) as u16);
            let m3 = (blk.add(58) as *const u64).read_unaligned();
            let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
            let az = _mm512_add_epi32(az01, _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23));
            fold512_to_256(az)
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y/out bounds.
    pub unsafe fn matmul_iq2_s_m1_2rows<const GATHER: bool>(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        y: &[BlockQ8K],
        out: *mut f32,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y/out bounds.
        unsafe {
            let nb = y.len();
            let zero = _mm512_setzero_si512();
            let m_lo4 = _mm_set1_epi8(0x0f);
            let one8 = _mm_set1_epi8(1);
            let shuf_sc = _mm256_setr_epi8(
                0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5,
                2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
            );
            let mut r = row_start;
            while r + 3 < row_end {
                let r0 = mat_bytes.as_ptr().add(r * row_bytes);
                let r1 = mat_bytes.as_ptr().add((r + 1) * row_bytes);
                let r2 = mat_bytes.as_ptr().add((r + 2) * row_bytes);
                let r3 = mat_bytes.as_ptr().add((r + 3) * row_bytes);
                let mut sum4 = _mm_setzero_ps();
                for i in 0..nb {
                    let b0 = r0.add(i * 82);
                    let b1 = r1.add(i * 82);
                    let b2 = r2.add(i * 82);
                    let b3 = r3.add(i * 82);
                    if i + 4 < nb {
                        let off = (i + 4) * 82;
                        _mm_prefetch(r0.add(off) as *const i8, _MM_HINT_T1);
                        _mm_prefetch(r1.add(off) as *const i8, _MM_HINT_T1);
                        _mm_prefetch(r2.add(off) as *const i8, _MM_HINT_T1);
                        _mm_prefetch(r3.add(off) as *const i8, _MM_HINT_T1);
                    } else if r + 7 < row_end {
                        let ni = i + 4 - nb;
                        if ni < nb {
                            let off = ni * 82;
                            let nr0 = mat_bytes.as_ptr().add((r + 4) * row_bytes);
                            _mm_prefetch(nr0.add(off) as *const i8, _MM_HINT_T1);
                            _mm_prefetch(nr0.add(row_bytes + off) as *const i8, _MM_HINT_T1);
                            _mm_prefetch(nr0.add(2 * row_bytes + off) as *const i8, _MM_HINT_T1);
                            _mm_prefetch(nr0.add(3 * row_bytes + off) as *const i8, _MM_HINT_T1);
                        }
                    }
                    let yb = y.get_unchecked(i);
                    let q8_ptr = yb.qs.as_ptr();
                    let q0 = _mm512_loadu_si512(q8_ptr as *const __m512i);
                    let q1 = _mm512_loadu_si512(q8_ptr.add(64) as *const __m512i);
                    let q2 = _mm512_loadu_si512(q8_ptr.add(128) as *const __m512i);
                    let q3 = _mm512_loadu_si512(q8_ptr.add(192) as *const __m512i);

                    let a0 = eval_iq2_s_blk_m1::<GATHER>(b0, q0, q1, q2, q3, zero, m_lo4, one8, shuf_sc);
                    let b1f = fence_row_ptr!(a0, b1);
                    let a1 = eval_iq2_s_blk_m1::<GATHER>(b1f, q0, q1, q2, q3, zero, m_lo4, one8, shuf_sc);
                    let b2f = fence_row_ptr!(a1, b2);
                    let a2 = eval_iq2_s_blk_m1::<GATHER>(b2f, q0, q1, q2, q3, zero, m_lo4, one8, shuf_sc);
                    let b3f = fence_row_ptr!(a2, b3);
                    let a3 = eval_iq2_s_blk_m1::<GATHER>(b3f, q0, q1, q2, q3, zero, m_lo4, one8, shuf_sc);
                    let tot4 = hsum256_4x_epi32(a0, a1, a2, a3);
                    let dh = [
                        (b0 as *const u16).read_unaligned(),
                        (b1 as *const u16).read_unaligned(),
                        (b2 as *const u16).read_unaligned(),
                        (b3 as *const u16).read_unaligned(),
                    ];
                    let d4 = _mm_mul_ps(
                        _mm_cvtph_ps(_mm_loadl_epi64(dh.as_ptr() as *const __m128i)),
                        _mm_set1_ps(yb.d * 0.125f32),
                    );
                    sum4 = _mm_fmadd_ps(d4, _mm_cvtepi32_ps(tot4), sum4);
                }
                _mm_storeu_ps(out.add(r - row_start), sum4);
                r += 4;
            }
            while r < row_end {
                let row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
                *out.add(r - row_start) = dot_iq2_s_m1(row, y);
                r += 1;
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/packed/out_ptr bounds.
    pub unsafe fn matmul_iq2_s_raw_mt<const M: usize, const GATHER: bool>(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        packed: *const BlockQ8K,
        nb: usize,
        out_ptr: *mut f32,
        out_stride: usize,
        out_row_base: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/packed/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let zero256 = _mm256_setzero_si256();
            let m_lo4 = _mm_set1_epi8(0x0f);
            let one8 = _mm_set1_epi8(1);
            let shuf_sc = _mm256_setr_epi8(
                0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5,
                2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
            );
            let mut r = row_start;
            if M == 2 {
                while r + 1 < row_end {
                    let w0_ptr = mat_bytes.as_ptr().add(r * row_bytes);
                    let w1_ptr = mat_bytes.as_ptr().add((r + 1) * row_bytes);
                    let mut sum4 = _mm_setzero_ps();
                    for i in 0..nb {
                        let blk0 = w0_ptr.add(i * 82);
                        let blk1 = w1_ptr.add(i * 82);
                        if i + 4 < nb {
                            let off = (i + 4) * 82;
                            _mm_prefetch(w0_ptr.add(off) as *const i8, _MM_HINT_T1);
                            _mm_prefetch(w1_ptr.add(off) as *const i8, _MM_HINT_T1);
                        } else if r + 3 < row_end {
                            let ni = i + 4 - nb;
                            if ni < nb {
                                let off = ni * 82;
                                let nw0 = mat_bytes.as_ptr().add((r + 2) * row_bytes);
                                _mm_prefetch(nw0.add(off) as *const i8, _MM_HINT_T1);
                                _mm_prefetch(nw0.add(row_bytes + off) as *const i8, _MM_HINT_T1);
                            }
                        }
                        let sc_raw0 = _mm_loadl_epi64(blk0.add(74) as *const __m128i);
                        let s16_0 = _mm_unpacklo_epi8(
                            _mm_and_si128(sc_raw0, m_lo4),
                            _mm_and_si128(_mm_srli_epi16(sc_raw0, 4), m_lo4),
                        );
                        let sc16_b0 = _mm_or_si128(_mm_add_epi8(s16_0, s16_0), one8);

                        let sc_raw1 = _mm_loadl_epi64(blk1.add(74) as *const __m128i);
                        let s16_1 = _mm_unpacklo_epi8(
                            _mm_and_si128(sc_raw1, m_lo4),
                            _mm_and_si128(_mm_srli_epi16(sc_raw1, 4), m_lo4),
                        );
                        let sc16_b1 = _mm_or_si128(_mm_add_epi8(s16_1, s16_1), one8);

                        let y_blk = packed.add(i * 2);
                        let p0 = (*y_blk).qs.as_ptr();
                        let p1 = (*y_blk.add(1)).qs.as_ptr();

                        let q0_0 = _mm512_loadu_si512(p0 as *const __m512i);
                        let q1_0 = _mm512_loadu_si512(p0.add(64) as *const __m512i);
                        let q0_1 = _mm512_loadu_si512(p1 as *const __m512i);
                        let q1_1 = _mm512_loadu_si512(p1.add(64) as *const __m512i);

                        let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(sc16_b0),
                            shuf_sc,
                        ));
                        let qh0_lo = (blk0.add(66) as *const u32).read_unaligned();
                        let w0 = iq2s_gather8::<GATHER>(blk0.add(2), qh0_lo as u16);
                        let m0 = (blk0.add(34) as *const u64).read_unaligned();
                        let w1 = iq2s_gather8::<GATHER>(blk0.add(10), (qh0_lo >> 16) as u16);
                        let m1 = (blk0.add(42) as *const u64).read_unaligned();
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0_0, m0, zero, q0_0));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1_0, m1, zero, q1_0));
                        let mut a0_0 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01));
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0_1, m0, zero, q0_1));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1_1, m1, zero, q1_1));
                        let mut a0_1 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01));

                        let blk1_a = fence_row_ptr!(a0_1, blk1);
                        let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(sc16_b1),
                            shuf_sc,
                        ));
                        let qh1_lo = (blk1_a.add(66) as *const u32).read_unaligned();
                        let w0 = iq2s_gather8::<GATHER>(blk1_a.add(2), qh1_lo as u16);
                        let m0 = (blk1_a.add(34) as *const u64).read_unaligned();
                        let w1 = iq2s_gather8::<GATHER>(blk1_a.add(10), (qh1_lo >> 16) as u16);
                        let m1 = (blk1_a.add(42) as *const u64).read_unaligned();
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0_0, m0, zero, q0_0));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1_0, m1, zero, q1_0));
                        let mut a1_0 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01));
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0_1, m0, zero, q0_1));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1_1, m1, zero, q1_1));
                        let mut a1_1 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01));

                        let q2_0 = _mm512_loadu_si512(p0.add(128) as *const __m512i);
                        let q3_0 = _mm512_loadu_si512(p0.add(192) as *const __m512i);
                        let q2_1 = _mm512_loadu_si512(p1.add(128) as *const __m512i);
                        let q3_1 = _mm512_loadu_si512(p1.add(192) as *const __m512i);

                        let blk0_b = fence_row_ptr!(a1_1, blk0);
                        let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b0, 8)),
                            shuf_sc,
                        ));
                        let qh0_hi = (blk0_b.add(70) as *const u32).read_unaligned();
                        let w2 = iq2s_gather8::<GATHER>(blk0_b.add(18), qh0_hi as u16);
                        let m2 = (blk0_b.add(50) as *const u64).read_unaligned();
                        let w3 = iq2s_gather8::<GATHER>(blk0_b.add(26), (qh0_hi >> 16) as u16);
                        let m3 = (blk0_b.add(58) as *const u64).read_unaligned();
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2_0, m2, zero, q2_0));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3_0, m3, zero, q3_0));
                        a0_0 = _mm256_add_epi32(a0_0, fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23)));
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2_1, m2, zero, q2_1));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3_1, m3, zero, q3_1));
                        a0_1 = _mm256_add_epi32(a0_1, fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23)));

                        let blk1_b = fence_row_ptr!(a0_1, blk1);
                        let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b1, 8)),
                            shuf_sc,
                        ));
                        let qh1_hi = (blk1_b.add(70) as *const u32).read_unaligned();
                        let w2 = iq2s_gather8::<GATHER>(blk1_b.add(18), qh1_hi as u16);
                        let m2 = (blk1_b.add(50) as *const u64).read_unaligned();
                        let w3 = iq2s_gather8::<GATHER>(blk1_b.add(26), (qh1_hi >> 16) as u16);
                        let m3 = (blk1_b.add(58) as *const u64).read_unaligned();
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2_0, m2, zero, q2_0));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3_0, m3, zero, q3_0));
                        a1_0 = _mm256_add_epi32(a1_0, fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23)));
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2_1, m2, zero, q2_1));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3_1, m3, zero, q3_1));
                        a1_1 = _mm256_add_epi32(a1_1, fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23)));

                        let tot4 = hsum256_4x_epi32(a0_0, a0_1, a1_0, a1_1);
                        let wd0 = f16_to_f32_hw((blk0 as *const u16).read_unaligned()) * 0.125f32;
                        let wd1 = f16_to_f32_hw((blk1 as *const u16).read_unaligned()) * 0.125f32;
                        let d0 = (*y_blk).d;
                        let d1 = (*y_blk.add(1)).d;
                        let wd4 = _mm_set_ps(wd1, wd1, wd0, wd0);
                        let d4 = _mm_set_ps(d1, d0, d1, d0);
                        sum4 = _mm_fmadd_ps(_mm_mul_ps(wd4, d4), _mm_cvtepi32_ps(tot4), sum4);
                    }
                    let ro = r - out_row_base;
                    let mut s = [0.0f32; 4];
                    _mm_storeu_ps(s.as_mut_ptr(), sum4);
                    *out_ptr.add(ro) = s[0];
                    *out_ptr.add(out_stride + ro) = s[1];
                    *out_ptr.add(ro + 1) = s[2];
                    *out_ptr.add(out_stride + ro + 1) = s[3];
                    r += 2;
                }
            }
            for r in r..row_end {
                let w_ptr = mat_bytes.as_ptr().add(r * row_bytes);
                let mut sum_lo = _mm_setzero_ps();
                let mut sum_hi = _mm_setzero_ps();
                for i in 0..nb {
                    let blk = w_ptr.add(i * 82);
                    if i + 4 < nb {
                        _mm_prefetch(w_ptr.add((i + 4) * 82) as *const i8, _MM_HINT_T1);
                    } else if r + 1 < row_end {
                        let ni = i + 4 - nb;
                        if ni < nb {
                            _mm_prefetch(
                                mat_bytes.as_ptr().add((r + 1) * row_bytes + ni * 82) as *const i8,
                                _MM_HINT_T1,
                            );
                        }
                    }
                    let wd = f16_to_f32_hw((blk as *const u16).read_unaligned()) * 0.125f32;
                    let sc_raw = _mm_loadl_epi64(blk.add(74) as *const __m128i);
                    let s16 = _mm_unpacklo_epi8(
                        _mm_and_si128(sc_raw, m_lo4),
                        _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                    );
                    let sc16_b = _mm_or_si128(_mm_add_epi8(s16, s16), one8);
                    let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(sc16_b),
                        shuf_sc,
                    ));
                    let qh_all = (blk.add(66) as *const u64).read_unaligned();
                    let y_blk = packed.add(i * M);

                    let w0 = iq2s_gather8::<GATHER>(blk.add(2), qh_all as u16);
                    let m0 = (blk.add(34) as *const u64).read_unaligned();
                    let w1 = iq2s_gather8::<GATHER>(blk.add(10), (qh_all >> 16) as u16);
                    let m1 = (blk.add(42) as *const u64).read_unaligned();
                    let mut acc = [zero256; M];
                    for t in 0..M {
                        let p0 = (*y_blk.add(t)).qs.as_ptr();
                        let q0 = _mm512_loadu_si512(p0 as *const __m512i);
                        let q1 = _mm512_loadu_si512(p0.add(64) as *const __m512i);
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                        acc[t] = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01));
                    }

                    let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                        shuf_sc,
                    ));
                    let w2 = iq2s_gather8::<GATHER>(blk.add(18), (qh_all >> 32) as u16);
                    let m2 = (blk.add(50) as *const u64).read_unaligned();
                    let w3 = iq2s_gather8::<GATHER>(blk.add(26), (qh_all >> 48) as u16);
                    let m3 = (blk.add(58) as *const u64).read_unaligned();
                    for t in 0..M {
                        let p0 = (*y_blk.add(t)).qs.as_ptr();
                        let q2 = _mm512_loadu_si512(p0.add(128) as *const __m512i);
                        let q3 = _mm512_loadu_si512(p0.add(192) as *const __m512i);
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                        let a23 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23));
                        acc[t] = _mm256_add_epi32(acc[t], a23);
                    }

                    let wd4 = _mm_set1_ps(wd);
                    let tot_lo = hsum256_4x_epi32(
                        acc[0],
                        acc[1],
                        if M > 2 { acc[2] } else { zero256 },
                        if M > 3 { acc[3] } else { zero256 },
                    );
                    let d_lo = _mm_set_ps(
                        if M > 3 { (*y_blk.add(3)).d } else { 0.0 },
                        if M > 2 { (*y_blk.add(2)).d } else { 0.0 },
                        (*y_blk.add(1)).d,
                        (*y_blk).d,
                    );
                    sum_lo = _mm_fmadd_ps(_mm_mul_ps(wd4, d_lo), _mm_cvtepi32_ps(tot_lo), sum_lo);
                    if M > 4 {
                        let tot_hi = hsum256_4x_epi32(
                            acc[4],
                            if M > 5 { acc[5] } else { zero256 },
                            if M > 6 { acc[6] } else { zero256 },
                            if M > 7 { acc[7] } else { zero256 },
                        );
                        let d_hi = _mm_set_ps(
                            if M > 7 { (*y_blk.add(7)).d } else { 0.0 },
                            if M > 6 { (*y_blk.add(6)).d } else { 0.0 },
                            if M > 5 { (*y_blk.add(5)).d } else { 0.0 },
                            (*y_blk.add(4)).d,
                        );
                        sum_hi = _mm_fmadd_ps(_mm_mul_ps(wd4, d_hi), _mm_cvtepi32_ps(tot_hi), sum_hi);
                    }
                }
                let ro = r - out_row_base;
                let mut lo = [0.0f32; 4];
                _mm_storeu_ps(lo.as_mut_ptr(), sum_lo);
                *out_ptr.add(ro) = lo[0];
                *out_ptr.add(out_stride + ro) = lo[1];
                if M > 2 {
                    *out_ptr.add(2 * out_stride + ro) = lo[2];
                }
                if M > 3 {
                    *out_ptr.add(3 * out_stride + ro) = lo[3];
                }
                if M > 4 {
                    let mut hi = [0.0f32; 4];
                    _mm_storeu_ps(hi.as_mut_ptr(), sum_hi);
                    *out_ptr.add(4 * out_stride + ro) = hi[0];
                    if M > 5 {
                        *out_ptr.add(5 * out_stride + ro) = hi[1];
                    }
                    if M > 6 {
                        *out_ptr.add(6 * out_stride + ro) = hi[2];
                    }
                    if M > 7 {
                        *out_ptr.add(7 * out_stride + ro) = hi[3];
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and matching raw_w/y_rows/out lengths.
    pub unsafe fn dot_iq2_s_mt(raw_w: &[u8], y_rows: &[&[BlockQ8K]], out: &mut [f32]) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and matching raw_w/y_rows/out lengths.
        unsafe {
            let m_tok = y_rows.len();
            let nb = y_rows[0].len();
            let zero = _mm512_setzero_si512();
            let w_ptr = raw_w.as_ptr();
            let mut sumf = [0.0f32; 32];

            for i in 0..nb {
                let blk = w_ptr.add(i * 82);
                let wd = f16_to_f32_hw((blk as *const u16).read_unaligned()) * 0.125f32;
                let mut w_arr = [zero; 4];
                let mut m_arr = [0u64; 4];
                let mut s_arr = [zero; 4];
                for p in 0..4 {
                    let (w, m, s) = decode_iq2_s_pair::<false>(blk, p);
                    w_arr[p] = w;
                    m_arr[p] = m;
                    s_arr[p] = s;
                }
                for t in 0..m_tok {
                    let yb = y_rows.get_unchecked(t).get_unchecked(i);
                    let q8_ptr = yb.qs.as_ptr();
                    let mut acc = zero;
                    for p in 0..4 {
                        let q8 = _mm512_loadu_si512(q8_ptr.add(p * 64) as *const __m512i);
                        let q8s = _mm512_mask_sub_epi8(q8, m_arr[p], zero, q8);
                        let dp = dpbusd_epi32(zero, w_arr[p], q8s);
                        acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(dp, s_arr[p]));
                    }
                    sumf[t] = (wd * yb.d).mul_add(hsum_epi32(acc) as f32, sumf[t]);
                }
            }
            for t in 0..m_tok {
                *out.get_unchecked_mut(t) = sumf[t];
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y_rows/out_ptr bounds.
    pub unsafe fn matmul_iq2_s_mt(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        y_rows: &[&[BlockQ8K]],
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y_rows/out_ptr bounds.
        unsafe {
            let m = y_rows.len();
            if m == 1 {
                matmul_iq2_s_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, *y_rows.get_unchecked(0), out_ptr.add(row_start));
                return;
            }
            let mut tmp = [0.0f32; 32];
            for r in row_start..row_end {
                let row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
                dot_iq2_s_mt(row, y_rows, &mut tmp[..m]);
                for t in 0..m {
                    *out_ptr.add(t * out_stride + r) = tmp[t];
                }
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/packed/out_ptr bounds.
    pub unsafe fn matmul_iq2_s_packed_impl<const GATHER: bool>(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        packed: *const BlockQ8K,
        nb: usize,
        m_tok: usize,
        out_ptr: *mut f32,
        out_stride: usize,
        out_row_base: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/packed/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let zero_ps = _mm256_setzero_ps();
            let mut sum0 = [0.0f32; MAX_PACKED_M];
            let mut sum1 = [0.0f32; MAX_PACKED_M];
            let zero_end = (m_tok + 7) & !7;
            let mut r = row_start;
            while r + 1 < row_end {
                let wa_ptr = mat_bytes.as_ptr().add(r * row_bytes);
                let wb_ptr = mat_bytes.as_ptr().add((r + 1) * row_bytes);
                let mut z = 0usize;
                while z < zero_end {
                    _mm256_storeu_ps(sum0.as_mut_ptr().add(z), zero_ps);
                    _mm256_storeu_ps(sum1.as_mut_ptr().add(z), zero_ps);
                    z += 8;
                }
                for i in 0..nb {
                    let blka = wa_ptr.add(i * 82);
                    let blkb = wb_ptr.add(i * 82);
                    if i + 4 < nb {
                        _mm_prefetch(wa_ptr.add((i + 4) * 82) as *const i8, _MM_HINT_T1);
                        _mm_prefetch(wb_ptr.add((i + 4) * 82) as *const i8, _MM_HINT_T1);
                    } else if r + 3 < row_end {
                        let ni = i + 4 - nb;
                        if ni < nb {
                            let off = ni * 82;
                            let nwa = mat_bytes.as_ptr().add((r + 2) * row_bytes);
                            _mm_prefetch(nwa.add(off) as *const i8, _MM_HINT_T1);
                            _mm_prefetch(nwa.add(row_bytes + off) as *const i8, _MM_HINT_T1);
                        }
                    }
                    let wd_a = f16_to_f32_hw((blka as *const u16).read_unaligned()) * 0.125f32;
                    let (wa0, ma0, sa0) = decode_iq2_s_pair::<GATHER>(blka, 0);
                    let (wa1, ma1, sa1) = decode_iq2_s_pair::<GATHER>(blka, 1);
                    let (wa2, ma2, sa2) = decode_iq2_s_pair::<GATHER>(blka, 2);
                    let (wa3, ma3, sa3) = decode_iq2_s_pair::<GATHER>(blka, 3);
                    let sca_z01 = _mm512_packs_epi32(sa0, sa1);
                    let sca_z23 = _mm512_packs_epi32(sa2, sa3);

                    let wd_b = f16_to_f32_hw((blkb as *const u16).read_unaligned()) * 0.125f32;
                    let (wb0, mb0, sb0) = decode_iq2_s_pair::<GATHER>(blkb, 0);
                    let (wb1, mb1, sb1) = decode_iq2_s_pair::<GATHER>(blkb, 1);
                    let (wb2, mb2, sb2) = decode_iq2_s_pair::<GATHER>(blkb, 2);
                    let (wb3, mb3, sb3) = decode_iq2_s_pair::<GATHER>(blkb, 3);
                    let scb_z01 = _mm512_packs_epi32(sb0, sb1);
                    let scb_z23 = _mm512_packs_epi32(sb2, sb3);

                    let y_blk = packed.add(i * m_tok);
                    let wda4 = _mm_set1_ps(wd_a);
                    let wdb4 = _mm_set1_ps(wd_b);
                    let eval_pair = |yb: &BlockQ8K| -> (__m256i, __m256i) {
                        let p0 = yb.qs.as_ptr();
                        let q0 = _mm512_loadu_si512(p0 as *const __m512i);
                        let q1 = _mm512_loadu_si512(p0.add(64) as *const __m512i);
                        let q2 = _mm512_loadu_si512(p0.add(128) as *const __m512i);
                        let q3 = _mm512_loadu_si512(p0.add(192) as *const __m512i);
                        let dpa0 = dpbusd_epi32(zero, wa0, _mm512_mask_sub_epi8(q0, ma0, zero, q0));
                        let dpb0 = dpbusd_epi32(zero, wb0, _mm512_mask_sub_epi8(q0, mb0, zero, q0));
                        let dpa1 = dpbusd_epi32(zero, wa1, _mm512_mask_sub_epi8(q1, ma1, zero, q1));
                        let dpb1 = dpbusd_epi32(zero, wb1, _mm512_mask_sub_epi8(q1, mb1, zero, q1));
                        let dpa2 = dpbusd_epi32(zero, wa2, _mm512_mask_sub_epi8(q2, ma2, zero, q2));
                        let dpb2 = dpbusd_epi32(zero, wb2, _mm512_mask_sub_epi8(q2, mb2, zero, q2));
                        let dpa3 = dpbusd_epi32(zero, wa3, _mm512_mask_sub_epi8(q3, ma3, zero, q3));
                        let dpb3 = dpbusd_epi32(zero, wb3, _mm512_mask_sub_epi8(q3, mb3, zero, q3));
                        let acc_a = _mm512_add_epi32(
                            _mm512_madd_epi16(_mm512_packs_epi32(dpa0, dpa1), sca_z01),
                            _mm512_madd_epi16(_mm512_packs_epi32(dpa2, dpa3), sca_z23),
                        );
                        let acc_b = _mm512_add_epi32(
                            _mm512_madd_epi16(_mm512_packs_epi32(dpb0, dpb1), scb_z01),
                            _mm512_madd_epi16(_mm512_packs_epi32(dpb2, dpb3), scb_z23),
                        );
                        (fold512_to_256(acc_a), fold512_to_256(acc_b))
                    };
                    let mut t = 0usize;
                    while t + 4 <= m_tok {
                        let y0 = &*y_blk.add(t);
                        let y1 = &*y_blk.add(t + 1);
                        let y2 = &*y_blk.add(t + 2);
                        let y3 = &*y_blk.add(t + 3);
                        let (a0, b0) = eval_pair(y0);
                        let (a1, b1) = eval_pair(y1);
                        let (a2, b2) = eval_pair(y2);
                        let (a3, b3) = eval_pair(y3);
                        let sa4 = hsum256_4x_epi32(a0, a1, a2, a3);
                        let sb4 = hsum256_4x_epi32(b0, b1, b2, b3);
                        let d4 = _mm_set_ps(y3.d, y2.d, y1.d, y0.d);
                        let cura = _mm_loadu_ps(sum0.as_ptr().add(t));
                        let curb = _mm_loadu_ps(sum1.as_ptr().add(t));
                        _mm_storeu_ps(
                            sum0.as_mut_ptr().add(t),
                            _mm_fmadd_ps(_mm_mul_ps(wda4, d4), _mm_cvtepi32_ps(sa4), cura),
                        );
                        _mm_storeu_ps(
                            sum1.as_mut_ptr().add(t),
                            _mm_fmadd_ps(_mm_mul_ps(wdb4, d4), _mm_cvtepi32_ps(sb4), curb),
                        );
                        t += 4;
                    }
                    while t + 2 <= m_tok {
                        let y0 = &*y_blk.add(t);
                        let y1 = &*y_blk.add(t + 1);
                        let (a0, b0) = eval_pair(y0);
                        let (a1, b1) = eval_pair(y1);
                        let s4 = _mm_cvtepi32_ps(hsum256_4x_epi32(a0, a1, b0, b1));
                        let mut sv = [0.0f32; 4];
                        _mm_storeu_ps(sv.as_mut_ptr(), s4);
                        *sum0.get_unchecked_mut(t) = (wd_a * y0.d).mul_add(sv[0], *sum0.get_unchecked(t));
                        *sum0.get_unchecked_mut(t + 1) = (wd_a * y1.d).mul_add(sv[1], *sum0.get_unchecked(t + 1));
                        *sum1.get_unchecked_mut(t) = (wd_b * y0.d).mul_add(sv[2], *sum1.get_unchecked(t));
                        *sum1.get_unchecked_mut(t + 1) = (wd_b * y1.d).mul_add(sv[3], *sum1.get_unchecked(t + 1));
                        t += 2;
                    }
                    while t < m_tok {
                        let y0 = &*y_blk.add(t);
                        let (a0, b0) = eval_pair(y0);
                        *sum0.get_unchecked_mut(t) = (wd_a * y0.d).mul_add(hsum256_epi32(a0) as f32, *sum0.get_unchecked(t));
                        *sum1.get_unchecked_mut(t) = (wd_b * y0.d).mul_add(hsum256_epi32(b0) as f32, *sum1.get_unchecked(t));
                        t += 1;
                    }
                }
                let ro = r - out_row_base;
                for t in 0..m_tok {
                    let dst = out_ptr.add(t * out_stride + ro);
                    *dst = *sum0.get_unchecked(t);
                    *dst.add(1) = *sum1.get_unchecked(t);
                }
                r += 2;
            }
            while r < row_end {
                let w_ptr = mat_bytes.as_ptr().add(r * row_bytes);
                let mut z = 0usize;
                while z < zero_end {
                    _mm256_storeu_ps(sum0.as_mut_ptr().add(z), zero_ps);
                    z += 8;
                }
                for i in 0..nb {
                    let blk = w_ptr.add(i * 82);
                    if i + 4 < nb {
                        _mm_prefetch(w_ptr.add((i + 4) * 82) as *const i8, _MM_HINT_T1);
                    }
                    let wd = f16_to_f32_hw((blk as *const u16).read_unaligned()) * 0.125f32;
                    let (w0, m0, s0) = decode_iq2_s_pair::<GATHER>(blk, 0);
                    let (w1, m1, s1) = decode_iq2_s_pair::<GATHER>(blk, 1);
                    let (w2, m2, s2) = decode_iq2_s_pair::<GATHER>(blk, 2);
                    let (w3, m3, s3) = decode_iq2_s_pair::<GATHER>(blk, 3);
                    let sc_z01 = _mm512_packs_epi32(s0, s1);
                    let sc_z23 = _mm512_packs_epi32(s2, s3);

                    let y_blk = packed.add(i * m_tok);
                    let wd4 = _mm_set1_ps(wd);
                    let eval1 = |yb: &BlockQ8K| -> __m256i {
                        let p0 = yb.qs.as_ptr();
                        let q0 = _mm512_loadu_si512(p0 as *const __m512i);
                        let q1 = _mm512_loadu_si512(p0.add(64) as *const __m512i);
                        let q2 = _mm512_loadu_si512(p0.add(128) as *const __m512i);
                        let q3 = _mm512_loadu_si512(p0.add(192) as *const __m512i);
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                        let acc = _mm512_add_epi32(
                            _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                            _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                        );
                        fold512_to_256(acc)
                    };
                    let mut t = 0usize;
                    while t + 4 <= m_tok {
                        let y0 = &*y_blk.add(t);
                        let y1 = &*y_blk.add(t + 1);
                        let y2 = &*y_blk.add(t + 2);
                        let y3 = &*y_blk.add(t + 3);
                        let s4 = hsum256_4x_epi32(eval1(y0), eval1(y1), eval1(y2), eval1(y3));
                        let d4 = _mm_set_ps(y3.d, y2.d, y1.d, y0.d);
                        let cur = _mm_loadu_ps(sum0.as_ptr().add(t));
                        _mm_storeu_ps(
                            sum0.as_mut_ptr().add(t),
                            _mm_fmadd_ps(_mm_mul_ps(wd4, d4), _mm_cvtepi32_ps(s4), cur),
                        );
                        t += 4;
                    }
                    while t < m_tok {
                        let y0 = &*y_blk.add(t);
                        let cur = *sum0.get_unchecked(t);
                        *sum0.get_unchecked_mut(t) = (wd * y0.d).mul_add(hsum256_epi32(eval1(y0)) as f32, cur);
                        t += 1;
                    }
                }
                let ro = r - out_row_base;
                for t in 0..m_tok {
                    *out_ptr.add(t * out_stride + ro) = *sum0.get_unchecked(t);
                }
                r += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: caller ensures AVX-512 VNNI/BMI2 support and k < 4 within BlockIq2SR4.
    unsafe fn eval_iq2s_r4_m1_row<const GATHER: bool>(
        b: &BlockIq2SR4,
        k: usize,
        q0: __m512i,
        q1: __m512i,
        q2: __m512i,
        q3: __m512i,
        zero: __m512i,
        sc_idx: __m512i,
    ) -> __m256i {
        // SAFETY: caller ensures AVX-512 VNNI/BMI2 support and k < 4 within BlockIq2SR4.
        unsafe {
            let sc = &b.sc[k];
            let lp = b.idx_lo[k].as_ptr();
            let sp = b.signs[k].as_ptr();
            let qh_all = (b.qh[k].as_ptr() as *const u64).read_unaligned();

            let w0 = iq2s_gather8::<GATHER>(lp, qh_all as u16);
            let m0 = (sp as *const u64).read_unaligned();
            let sc0 = pack_sc4_i16(
                (2 * (sc[0] & 15) + 1) as i16,
                (2 * (sc[0] >> 4) + 1) as i16,
                (2 * (sc[1] & 15) + 1) as i16,
                (2 * (sc[1] >> 4) + 1) as i16,
                sc_idx,
            );
            let mut sumi0 = dpwssd_epi32(zero, _mm512_maddubs_epi16(w0, _mm512_mask_sub_epi8(q0, m0, zero, q0)), sc0);

            let mut lp1 = lp;
            let mut sp1 = sp;
            if !GATHER {
                core::arch::asm!("/* {0} {1} */", inout(reg) lp1, inout(reg) sp1, options(nomem, nostack, preserves_flags));
            }
            let w1 = iq2s_gather8::<GATHER>(lp1.add(8), (qh_all >> 16) as u16);
            let m1 = (sp1.add(8) as *const u64).read_unaligned();
            let sc1 = pack_sc4_i16(
                (2 * (sc[2] & 15) + 1) as i16,
                (2 * (sc[2] >> 4) + 1) as i16,
                (2 * (sc[3] & 15) + 1) as i16,
                (2 * (sc[3] >> 4) + 1) as i16,
                sc_idx,
            );
            let mut sumi1 = dpwssd_epi32(zero, _mm512_maddubs_epi16(w1, _mm512_mask_sub_epi8(q1, m1, zero, q1)), sc1);

            let mut lp2 = lp1;
            let mut sp2 = sp1;
            if !GATHER {
                core::arch::asm!("/* {0} {1} */", inout(reg) lp2, inout(reg) sp2, options(nomem, nostack, preserves_flags));
            }
            let w2 = iq2s_gather8::<GATHER>(lp2.add(16), (qh_all >> 32) as u16);
            let m2 = (sp2.add(16) as *const u64).read_unaligned();
            let sc2 = pack_sc4_i16(
                (2 * (sc[4] & 15) + 1) as i16,
                (2 * (sc[4] >> 4) + 1) as i16,
                (2 * (sc[5] & 15) + 1) as i16,
                (2 * (sc[5] >> 4) + 1) as i16,
                sc_idx,
            );
            sumi0 = dpwssd_epi32(sumi0, _mm512_maddubs_epi16(w2, _mm512_mask_sub_epi8(q2, m2, zero, q2)), sc2);

            let mut lp3 = lp2;
            let mut sp3 = sp2;
            if !GATHER {
                core::arch::asm!("/* {0} {1} */", inout(reg) lp3, inout(reg) sp3, options(nomem, nostack, preserves_flags));
            }
            let w3 = iq2s_gather8::<GATHER>(lp3.add(24), (qh_all >> 48) as u16);
            let m3 = (sp3.add(24) as *const u64).read_unaligned();
            let sc3 = pack_sc4_i16(
                (2 * (sc[6] & 15) + 1) as i16,
                (2 * (sc[6] >> 4) + 1) as i16,
                (2 * (sc[7] & 15) + 1) as i16,
                (2 * (sc[7] >> 4) + 1) as i16,
                sc_idx,
            );
            sumi1 = dpwssd_epi32(sumi1, _mm512_maddubs_epi16(w3, _mm512_mask_sub_epi8(q3, m3, zero, q3)), sc3);
            fold512_to_256(_mm512_add_epi32(sumi0, sumi1))
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/y/out_at_r0 bounds.
    pub unsafe fn matmul_iq2_s_r4_m1<const GATHER: bool>(
        mat: *const BlockIq2SR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        y: *const BlockQ8K,
        out_at_r0: *mut f32,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/y/out_at_r0 bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let sc_idx = sc4_perm_idx();
            let v_eighth = _mm_set1_ps(0.125f32);

            let rg_start = row_start / 4;
            let rg_end = (row_end + 3) / 4;
            let total_blks = rg_end * nb;
            for rg in rg_start..rg_end {
                let r_base = rg * 4;
                let g = mat.add(rg * nb);
                let mut sum4 = _mm_setzero_ps();
                for i in 0..nb {
                    let b = &*g.add(i);
                    let blk_idx = rg * nb + i;
                    if blk_idx + 6 < total_blks {
                        let pf = mat.add(blk_idx + 6) as *const i8;
                        _mm_prefetch(pf, _MM_HINT_T1);
                        _mm_prefetch(pf.add(64), _MM_HINT_T1);
                        _mm_prefetch(pf.add(128), _MM_HINT_T1);
                        _mm_prefetch(pf.add(192), _MM_HINT_T1);
                        _mm_prefetch(pf.add(256), _MM_HINT_T1);
                        _mm_prefetch(pf.add(320), _MM_HINT_T1);
                    }
                    let yb = &*y.add(i);
                    let qp = yb.qs.as_ptr();
                    let q0 = _mm512_loadu_si512(qp as *const __m512i);
                    let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                    let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                    let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                    let wd4 = _mm_mul_ps(
                        _mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i)),
                        v_eighth,
                    );
                    let d4 = _mm_mul_ps(wd4, _mm_set1_ps(yb.d));

                    let a0 = eval_iq2s_r4_m1_row::<GATHER>(b, 0, q0, q1, q2, q3, zero, sc_idx);
                    let b1 = &*fence_row_ptr!(a0, b as *const BlockIq2SR4);
                    let a1 = eval_iq2s_r4_m1_row::<GATHER>(b1, 1, q0, q1, q2, q3, zero, sc_idx);
                    let b2 = &*fence_row_ptr!(a1, b as *const BlockIq2SR4);
                    let a2 = eval_iq2s_r4_m1_row::<GATHER>(b2, 2, q0, q1, q2, q3, zero, sc_idx);
                    let b3 = &*fence_row_ptr!(a2, b as *const BlockIq2SR4);
                    let a3 = eval_iq2s_r4_m1_row::<GATHER>(b3, 3, q0, q1, q2, q3, zero, sc_idx);
                    let i4 = hsum_4x_epi32_256_to_m128(a0, a1, a2, a3);
                    sum4 = _mm_fmadd_ps(d4, _mm_cvtepi32_ps(i4), sum4);
                }
                store_r4_m1_slice(out_at_r0, r_base, row_start, row_end, sum4);
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
    pub unsafe fn matmul_iq2_s_r4_mt<const M: usize, const GATHER: bool>(
        mat: *const BlockIq2SR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        yp: *const BlockQ8K,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let zero256 = _mm256_setzero_si256();
            let m_lo4 = _mm_set1_epi8(0x0f);
            let one8 = _mm_set1_epi8(1);
            let shuf_sc = _mm256_setr_epi8(
                0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5,
                2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
            );
            let v_eighth = _mm_set1_ps(0.125f32);

            let rg_start = row_start / 4;
            let rg_end = (row_end + 3) / 4;
            let total_blks = rg_end * nb;
            for rg in rg_start..rg_end {
                let r_base = rg * 4;
                let g = mat.add(rg * nb);
                let mut sum_lo = [_mm_setzero_ps(); 4];
                let mut sum_hi = [_mm_setzero_ps(); 4];
                for i in 0..nb {
                    let b = &*g.add(i);
                    let blk_idx = rg * nb + i;
                    if blk_idx + 3 < total_blks {
                        let pf = mat.add(blk_idx + 3) as *const i8;
                        _mm_prefetch(pf, _MM_HINT_T1);
                        _mm_prefetch(pf.add(64), _MM_HINT_T1);
                        _mm_prefetch(pf.add(128), _MM_HINT_T1);
                        _mm_prefetch(pf.add(192), _MM_HINT_T1);
                        _mm_prefetch(pf.add(256), _MM_HINT_T1);
                        _mm_prefetch(pf.add(320), _MM_HINT_T1);
                    }
                    let yb = yp.add(i * M);
                    let d_lo = _mm_set_ps(
                        if M > 3 { (*yb.add(3)).d } else { 0.0 },
                        if M > 2 { (*yb.add(2)).d } else { 0.0 },
                        (*yb.add(1)).d,
                        (*yb).d,
                    );
                    let d_hi = if M > 4 {
                        _mm_set_ps(
                            if M > 7 { (*yb.add(7)).d } else { 0.0 },
                            if M > 6 { (*yb.add(6)).d } else { 0.0 },
                            if M > 5 { (*yb.add(5)).d } else { 0.0 },
                            (*yb.add(4)).d,
                        )
                    } else {
                        _mm_setzero_ps()
                    };
                    let wd4 = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i)), v_eighth);
                    let wd_k_arr = [
                        _mm_shuffle_ps(wd4, wd4, 0x00),
                        _mm_shuffle_ps(wd4, wd4, 0x55),
                        _mm_shuffle_ps(wd4, wd4, 0xaa),
                        _mm_shuffle_ps(wd4, wd4, 0xff),
                    ];

                    for k in 0..4 {
                        let mut yb_k = yb;
                        if M >= 3 {
                            core::arch::asm!("/* {0} */", inout(reg) yb_k, options(nomem, nostack, preserves_flags));
                        }
                        let sc_raw = _mm_loadl_epi64(b.sc[k].as_ptr() as *const __m128i);
                        let s16 = _mm_unpacklo_epi8(
                            _mm_and_si128(sc_raw, m_lo4),
                            _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                        );
                        let sc16_b = _mm_or_si128(_mm_add_epi8(s16, s16), one8);
                        let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(sc16_b),
                            shuf_sc,
                        ));
                        let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                            shuf_sc,
                        ));

                        let lp = b.idx_lo[k].as_ptr();
                        let sp = b.signs[k].as_ptr();
                        let qh_all = (b.qh[k].as_ptr() as *const u64).read_unaligned();
                        let w0 = iq2s_gather8::<GATHER>(lp, qh_all as u16);
                        let w1 = iq2s_gather8::<GATHER>(lp.add(8), (qh_all >> 16) as u16);
                        let w2 = iq2s_gather8::<GATHER>(lp.add(16), (qh_all >> 32) as u16);
                        let w3 = iq2s_gather8::<GATHER>(lp.add(24), (qh_all >> 48) as u16);
                        let m0 = (sp as *const u64).read_unaligned();
                        let m1 = (sp.add(8) as *const u64).read_unaligned();
                        let m2 = (sp.add(16) as *const u64).read_unaligned();
                        let m3 = (sp.add(24) as *const u64).read_unaligned();

                        let eval_t = |t: usize| -> __m256i {
                            let qp = (*yb_k.add(t)).qs.as_ptr();
                            let q0 = _mm512_loadu_si512(qp as *const __m512i);
                            let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                            let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                            let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                            let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                            let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                            let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                            let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                            let az = _mm512_add_epi32(
                                _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                                _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                            );
                            fold512_to_256(az)
                        };

                        let wd_k = wd_k_arr[k];
                        let t0 = eval_t(0);
                        let t1 = eval_t(1);
                        let t2 = if M > 2 { eval_t(2) } else { zero256 };
                        let t3 = if M > 3 { eval_t(3) } else { zero256 };
                        let tot_lo = hsum256_4x_epi32(t0, t1, t2, t3);
                        sum_lo[k] = _mm_fmadd_ps(_mm_mul_ps(wd_k, d_lo), _mm_cvtepi32_ps(tot_lo), sum_lo[k]);

                        if M > 4 {
                            let t4 = eval_t(4);
                            let t5 = if M > 5 { eval_t(5) } else { zero256 };
                            let t6 = if M > 6 { eval_t(6) } else { zero256 };
                            let t7 = if M > 7 { eval_t(7) } else { zero256 };
                            let tot_hi = hsum256_4x_epi32(t4, t5, t6, t7);
                            sum_hi[k] = _mm_fmadd_ps(_mm_mul_ps(wd_k, d_hi), _mm_cvtepi32_ps(tot_hi), sum_hi[k]);
                        }
                    }
                }
                let (c0, c1, c2, c3) = transpose4_ps(sum_lo[0], sum_lo[1], sum_lo[2], sum_lo[3]);
                store_r4_row_group(out_ptr, out_stride, 0, r_base, row_start, row_end, c0);
                store_r4_row_group(out_ptr, out_stride, 1, r_base, row_start, row_end, c1);
                if M > 2 {
                    store_r4_row_group(out_ptr, out_stride, 2, r_base, row_start, row_end, c2);
                }
                if M > 3 {
                    store_r4_row_group(out_ptr, out_stride, 3, r_base, row_start, row_end, c3);
                }
                if M > 4 {
                    let (c4, c5, c6, c7) = transpose4_ps(sum_hi[0], sum_hi[1], sum_hi[2], sum_hi[3]);
                    store_r4_row_group(out_ptr, out_stride, 4, r_base, row_start, row_end, c4);
                    if M > 5 {
                        store_r4_row_group(out_ptr, out_stride, 5, r_base, row_start, row_end, c5);
                    }
                    if M > 6 {
                        store_r4_row_group(out_ptr, out_stride, 6, r_base, row_start, row_end, c6);
                    }
                    if M > 7 {
                        store_r4_row_group(out_ptr, out_stride, 7, r_base, row_start, row_end, c7);
                    }
                }
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
    pub unsafe fn matmul_iq2_s_r4_general<const GATHER: bool>(
        mat: *const BlockIq2SR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        yp: *const BlockQ8K,
        m_tok: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let zero_ps = _mm256_setzero_ps();
            let m_lo4 = _mm_set1_epi8(0x0f);
            let one8 = _mm_set1_epi8(1);
            let shuf_sc = _mm256_setr_epi8(
                0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5,
                2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
            );

            let rg_start = row_start / 4;
            let rg_end = (row_end + 3) / 4;
            let total_blks = rg_end * nb;
            let mut sum = [[0.0f32; 32]; 4];
            for rg in rg_start..rg_end {
                let r_base = rg * 4;
                let k0 = row_start.saturating_sub(r_base);
                let k1 = (row_end - r_base).min(4);
                let g = mat.add(rg * nb);
                for k in 0..4 {
                    let p = sum[k].as_mut_ptr();
                    _mm256_storeu_ps(p, zero_ps);
                    _mm256_storeu_ps(p.add(8), zero_ps);
                    _mm256_storeu_ps(p.add(16), zero_ps);
                    _mm256_storeu_ps(p.add(24), zero_ps);
                }
                for i in 0..nb {
                    let b = &*g.add(i);
                    let blk_idx = rg * nb + i;
                    if blk_idx + 3 < total_blks {
                        let pf = mat.add(blk_idx + 3) as *const i8;
                        _mm_prefetch(pf, _MM_HINT_T1);
                        _mm_prefetch(pf.add(64), _MM_HINT_T1);
                        _mm_prefetch(pf.add(128), _MM_HINT_T1);
                        _mm_prefetch(pf.add(192), _MM_HINT_T1);
                        _mm_prefetch(pf.add(256), _MM_HINT_T1);
                        _mm_prefetch(pf.add(320), _MM_HINT_T1);
                    }
                    let yb = yp.add(i * m_tok);
                    for k in k0..k1 {
                        let mut yb_k = yb;
                        core::arch::asm!("/* {0} */", inout(reg) yb_k, options(nomem, nostack, preserves_flags));
                        let wd = f16_to_f32_hw(b.d[k]) * 0.125f32;
                        let wd4 = _mm_set1_ps(wd);
                        let sc_raw = _mm_loadl_epi64(b.sc[k].as_ptr() as *const __m128i);
                        let s16 = _mm_unpacklo_epi8(
                            _mm_and_si128(sc_raw, m_lo4),
                            _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                        );
                        let sc16_b = _mm_or_si128(_mm_add_epi8(s16, s16), one8);
                        let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(sc16_b),
                            shuf_sc,
                        ));
                        let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                            shuf_sc,
                        ));

                        let lp = b.idx_lo[k].as_ptr();
                        let sp = b.signs[k].as_ptr();
                        let qh_all = (b.qh[k].as_ptr() as *const u64).read_unaligned();
                        let w0 = iq2s_gather8::<GATHER>(lp, qh_all as u16);
                        let w1 = iq2s_gather8::<GATHER>(lp.add(8), (qh_all >> 16) as u16);
                        let w2 = iq2s_gather8::<GATHER>(lp.add(16), (qh_all >> 32) as u16);
                        let w3 = iq2s_gather8::<GATHER>(lp.add(24), (qh_all >> 48) as u16);
                        let m0 = (sp as *const u64).read_unaligned();
                        let m1 = (sp.add(8) as *const u64).read_unaligned();
                        let m2 = (sp.add(16) as *const u64).read_unaligned();
                        let m3 = (sp.add(24) as *const u64).read_unaligned();

                        let eval1 = |yt: &BlockQ8K| -> __m256i {
                            let qp = yt.qs.as_ptr();
                            let q0 = _mm512_loadu_si512(qp as *const __m512i);
                            let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                            let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                            let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                            let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                            let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                            let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                            let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                            let az = _mm512_add_epi32(
                                _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                                _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                            );
                            fold512_to_256(az)
                        };

                        let mut t = 0usize;
                        while t + 4 <= m_tok {
                            let y0 = &*yb_k.add(t);
                            let y1 = &*yb_k.add(t + 1);
                            let y2 = &*yb_k.add(t + 2);
                            let y3 = &*yb_k.add(t + 3);
                            let tot4 = hsum256_4x_epi32(eval1(y0), eval1(y1), eval1(y2), eval1(y3));
                            let d4 = _mm_set_ps(y3.d, y2.d, y1.d, y0.d);
                            let cur = _mm_loadu_ps(sum[k].as_ptr().add(t));
                            _mm_storeu_ps(
                                sum[k].as_mut_ptr().add(t),
                                _mm_fmadd_ps(_mm_mul_ps(wd4, d4), _mm_cvtepi32_ps(tot4), cur),
                            );
                            t += 4;
                        }
                        while t < m_tok {
                            let y0 = &*yb_k.add(t);
                            let tot = hsum256_epi32(eval1(y0));
                            let cur = *sum[k].get_unchecked(t);
                            *sum[k].get_unchecked_mut(t) = (wd * y0.d).mul_add(tot as f32, cur);
                            t += 1;
                        }
                    }
                }
                for t in 0..m_tok {
                    for k in k0..k1 {
                        *out_ptr.add(t * out_stride + r_base + k) = *sum[k].get_unchecked(t);
                    }
                }
            }
        }
    }

    #[inline(always)]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/packed/out_ptr bounds.
    pub unsafe fn dispatch_iq2_s_r4<const GATHER: bool>(
        mat: *const BlockIq2SR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        packed: *const BlockQ8K,
        m: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/packed/out_ptr bounds.
        unsafe {
            match m {
                1 => matmul_iq2_s_r4_m1::<GATHER>(mat, nb, row_start, row_end, packed, out_ptr.add(row_start)),
                2 => matmul_iq2_s_r4_mt::<2, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                3 => matmul_iq2_s_r4_mt::<3, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                4 => matmul_iq2_s_r4_mt::<4, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                5 => matmul_iq2_s_r4_mt::<5, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                6 => matmul_iq2_s_r4_mt::<6, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                7 => matmul_iq2_s_r4_mt::<7, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                8 => matmul_iq2_s_r4_mt::<8, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                _ => matmul_iq2_s_r4_general::<GATHER>(mat, nb, row_start, row_end, packed, m, out_ptr, out_stride),
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX-512F support and gidx_p points to 16 readable bytes.
    unsafe fn iq3xxs_gather16<const GATHER: bool>(gidx_p: *const u8) -> __m512i {
        // SAFETY: caller ensures AVX-512F support and gidx_p points to 16 readable bytes.
        unsafe {
            if GATHER {
                let idx = _mm512_cvtepu8_epi32(_mm_loadu_si128(gidx_p as *const __m128i));
                _mm512_i32gather_epi32::<4>(idx, IQ3XXS_GRID.as_ptr() as *const i32)
            } else {
                let g = (gidx_p as *const [u8; 16]).read_unaligned();
                _mm512_set_epi32(
                    *IQ3XXS_GRID.get_unchecked(g[15] as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(g[14] as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(g[13] as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(g[12] as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(g[11] as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(g[10] as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(g[9] as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(g[8] as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(g[7] as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(g[6] as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(g[5] as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(g[4] as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(g[3] as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(g[2] as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(g[1] as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(g[0] as usize) as i32,
                )
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX-512/BMI2 support and blk points to a valid 98-byte IQ3_XXS block.
    unsafe fn decode_iq3_xxs_pair_nosc<const GATHER: bool>(blk: *const u8, p: usize) -> (__m512i, u64, u32, u32) {
        // SAFETY: caller ensures AVX-512/BMI2 support and blk points to a valid 98-byte IQ3_XXS block.
        unsafe {
            let g = iq3xxs_gather16::<GATHER>(blk.add(2 + p * 16));
            let aux_a = (blk.add(66 + p * 8) as *const u32).read_unaligned();
            let aux_b = (blk.add(70 + p * 8) as *const u32).read_unaligned();
            let packed56 = ((aux_a & 0x0fff_ffff) as u64) | (((aux_b & 0x0fff_ffff) as u64) << 28);
            let mask64 = parity_signs_u64(_pdep_u64(packed56, 0x7f7f_7f7f_7f7f_7f7f_u64));
            (g, mask64, aux_a >> 28, aux_b >> 28)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX-512/BMI2 support and blk points to a valid 98-byte IQ3_XXS block.
    unsafe fn decode_iq3_xxs_pair_raw<const GATHER: bool>(blk: *const u8, p: usize) -> (__m512i, u64, u16, u16) {
        // SAFETY: caller ensures AVX-512/BMI2 support and blk points to a valid 98-byte IQ3_XXS block.
        unsafe {
            let (g, mask64, s0, s1) = decode_iq3_xxs_pair_nosc::<GATHER>(blk, p);
            (g, mask64, (2 * s0 + 1) as u16, (2 * s1 + 1) as u16)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX-512/BMI2 support and blk points to a valid 98-byte IQ3_XXS block.
    unsafe fn decode_iq3_xxs_pair<const GATHER: bool>(blk: *const u8, p: usize) -> (__m512i, u64, __m512i) {
        // SAFETY: caller ensures AVX-512/BMI2 support and blk points to a valid 98-byte IQ3_XXS block.
        unsafe {
            let (g, mask64, ls_a, ls_b) = decode_iq3_xxs_pair_raw::<GATHER>(blk, p);
            let sc = _mm512_mask_set1_epi32(_mm512_set1_epi32(ls_a as i32), 0xff00, ls_b as i32);
            (g, mask64, sc)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and raw_w spans y.len() * 98 bytes.
    pub unsafe fn dot_iq3_xxs_m1(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and raw_w spans y.len() * 98 bytes.
        unsafe {
            let nb = y.len();
            debug_assert_eq!(raw_w.len(), nb * 98);
            let zero = _mm512_setzero_si512();
            let mut accumf = _mm256_setzero_ps();
            let w_ptr = raw_w.as_ptr();

            for i in 0..nb {
                let blk = w_ptr.add(i * 98);
                if i + 6 < nb {
                    _mm_prefetch(w_ptr.add((i + 6) * 98) as *const i8, _MM_HINT_T1);
                }
                let d = f16_to_f32_hw((blk as *const u16).read_unaligned()) * (y.get_unchecked(i).d * 0.25f32);
                let q8_ptr = y.get_unchecked(i).qs.as_ptr();
                let mut sumi0 = zero;
                let mut sumi1 = zero;

                macro_rules! step_p {
                    ($p:expr, $sum:ident) => {
                        let (w, s_mask, la, lb) = decode_iq3_xxs_pair_raw::<false>(blk, $p);
                        let q8 = _mm512_loadu_si512(q8_ptr.add($p * 64) as *const __m512i);
                        let p16 = _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q8, s_mask, zero, q8));
                        $sum = dpwssd_epi32($sum, p16, pack_sc2_i16(la as i16, lb as i16));
                    };
                }
                step_p!(0, sumi0);
                step_p!(1, sumi1);
                step_p!(2, sumi0);
                step_p!(3, sumi1);
                let s256 = fold512_to_256(_mm512_add_epi32(sumi0, sumi1));
                accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(s256), accumf);
            }
            hsum_ps_256(accumf)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX-512 VNNI/BMI2 support and blk points to a valid 98-byte IQ3_XXS block.
    unsafe fn eval_iq3_xxs_blk_m1<const GATHER: bool>(
        blk: *const u8,
        q0: __m512i,
        q1: __m512i,
        q2: __m512i,
        q3: __m512i,
        zero: __m512i,
        one8: __m128i,
        shuf_s01: __m256i,
    ) -> __m256i {
        // SAFETY: caller ensures AVX-512 VNNI/BMI2 support and blk points to a valid 98-byte IQ3_XXS block.
        unsafe {
            let (w0, m0, s0, s1) = decode_iq3_xxs_pair_nosc::<GATHER>(blk, 0);
            let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
            let (w1, m1, s2, s3) = decode_iq3_xxs_pair_nosc::<GATHER>(blk, 1);
            let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
            let sc01 = pack_iq2xxs_4sc_zmm(s0, s1, s2, s3, one8, shuf_s01);
            let az01 = _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc01);

            let (w2, m2, s4, s5) = decode_iq3_xxs_pair_nosc::<GATHER>(blk, 2);
            let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
            let (w3, m3, s6, s7) = decode_iq3_xxs_pair_nosc::<GATHER>(blk, 3);
            let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
            let sc23 = pack_iq2xxs_4sc_zmm(s4, s5, s6, s7, one8, shuf_s01);
            let az = _mm512_add_epi32(az01, _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc23));
            fold512_to_256(az)
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y/out bounds.
    pub unsafe fn matmul_iq3_xxs_m1_2rows<const GATHER: bool>(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        y: &[BlockQ8K],
        out: *mut f32,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y/out bounds.
        unsafe {
            let nb = y.len();
            let zero = _mm512_setzero_si512();
            let one8 = _mm_set1_epi8(1);
            let shuf_s01 = _mm256_setr_epi8(
                0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 2,
                1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3,
            );
            let mut r = row_start;
            while r + 3 < row_end {
                let r0 = mat_bytes.as_ptr().add(r * row_bytes);
                let r1 = mat_bytes.as_ptr().add((r + 1) * row_bytes);
                let r2 = mat_bytes.as_ptr().add((r + 2) * row_bytes);
                let r3 = mat_bytes.as_ptr().add((r + 3) * row_bytes);
                let mut sum4 = _mm_setzero_ps();
                for i in 0..nb {
                    let b0 = r0.add(i * 98);
                    let b1 = r1.add(i * 98);
                    let b2 = r2.add(i * 98);
                    let b3 = r3.add(i * 98);
                    if i + 4 < nb {
                        let off = (i + 4) * 98;
                        _mm_prefetch(r0.add(off) as *const i8, _MM_HINT_T1);
                        _mm_prefetch(r1.add(off) as *const i8, _MM_HINT_T1);
                        _mm_prefetch(r2.add(off) as *const i8, _MM_HINT_T1);
                        _mm_prefetch(r3.add(off) as *const i8, _MM_HINT_T1);
                    } else if r + 7 < row_end {
                        let ni = i + 4 - nb;
                        if ni < nb {
                            let off = ni * 98;
                            let nr0 = mat_bytes.as_ptr().add((r + 4) * row_bytes);
                            _mm_prefetch(nr0.add(off) as *const i8, _MM_HINT_T1);
                            _mm_prefetch(nr0.add(row_bytes + off) as *const i8, _MM_HINT_T1);
                            _mm_prefetch(nr0.add(2 * row_bytes + off) as *const i8, _MM_HINT_T1);
                            _mm_prefetch(nr0.add(3 * row_bytes + off) as *const i8, _MM_HINT_T1);
                        }
                    }
                    let yb = y.get_unchecked(i);
                    let q8_ptr = yb.qs.as_ptr();
                    let q0 = _mm512_loadu_si512(q8_ptr as *const __m512i);
                    let q1 = _mm512_loadu_si512(q8_ptr.add(64) as *const __m512i);
                    let q2 = _mm512_loadu_si512(q8_ptr.add(128) as *const __m512i);
                    let q3 = _mm512_loadu_si512(q8_ptr.add(192) as *const __m512i);

                    let a0 = eval_iq3_xxs_blk_m1::<GATHER>(b0, q0, q1, q2, q3, zero, one8, shuf_s01);
                    let b1f = fence_row_ptr!(a0, b1);
                    let a1 = eval_iq3_xxs_blk_m1::<GATHER>(b1f, q0, q1, q2, q3, zero, one8, shuf_s01);
                    let b2f = fence_row_ptr!(a1, b2);
                    let a2 = eval_iq3_xxs_blk_m1::<GATHER>(b2f, q0, q1, q2, q3, zero, one8, shuf_s01);
                    let b3f = fence_row_ptr!(a2, b3);
                    let a3 = eval_iq3_xxs_blk_m1::<GATHER>(b3f, q0, q1, q2, q3, zero, one8, shuf_s01);
                    let tot4 = hsum256_4x_epi32(a0, a1, a2, a3);
                    let dh = [
                        (b0 as *const u16).read_unaligned(),
                        (b1 as *const u16).read_unaligned(),
                        (b2 as *const u16).read_unaligned(),
                        (b3 as *const u16).read_unaligned(),
                    ];
                    let d4 = _mm_mul_ps(
                        _mm_cvtph_ps(_mm_loadl_epi64(dh.as_ptr() as *const __m128i)),
                        _mm_set1_ps(yb.d * 0.25f32),
                    );
                    sum4 = _mm_fmadd_ps(d4, _mm_cvtepi32_ps(tot4), sum4);
                }
                _mm_storeu_ps(out.add(r - row_start), sum4);
                r += 4;
            }
            while r < row_end {
                let row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
                *out.add(r - row_start) = dot_iq3_xxs_m1(row, y);
                r += 1;
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/packed/out_ptr bounds.
    pub unsafe fn matmul_iq3_xxs_raw_mt<const M: usize, const GATHER: bool>(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        packed: *const BlockQ8K,
        nb: usize,
        out_ptr: *mut f32,
        out_stride: usize,
        out_row_base: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/packed/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let zero256 = _mm256_setzero_si256();
            let one8 = _mm_set1_epi8(1);
            let shuf_s01 = _mm256_setr_epi8(
                0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 2,
                1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3,
            );
            let mut r = row_start;
            if M == 2 {
                while r + 1 < row_end {
                    let w0_ptr = mat_bytes.as_ptr().add(r * row_bytes);
                    let w1_ptr = mat_bytes.as_ptr().add((r + 1) * row_bytes);
                    let mut sum4 = _mm_setzero_ps();
                    for i in 0..nb {
                        let blk0 = w0_ptr.add(i * 98);
                        let blk1 = w1_ptr.add(i * 98);
                        if i + 4 < nb {
                            let off = (i + 4) * 98;
                            _mm_prefetch(w0_ptr.add(off) as *const i8, _MM_HINT_T1);
                            _mm_prefetch(w1_ptr.add(off) as *const i8, _MM_HINT_T1);
                        } else if r + 3 < row_end {
                            let ni = i + 4 - nb;
                            if ni < nb {
                                let off = ni * 98;
                                let nw0 = mat_bytes.as_ptr().add((r + 2) * row_bytes);
                                _mm_prefetch(nw0.add(off) as *const i8, _MM_HINT_T1);
                                _mm_prefetch(nw0.add(row_bytes + off) as *const i8, _MM_HINT_T1);
                            }
                        }
                        let y_blk = packed.add(i * 2);
                        let p0 = (*y_blk).qs.as_ptr();
                        let p1 = (*y_blk.add(1)).qs.as_ptr();

                        let q0_0 = _mm512_loadu_si512(p0 as *const __m512i);
                        let q1_0 = _mm512_loadu_si512(p0.add(64) as *const __m512i);
                        let q0_1 = _mm512_loadu_si512(p1 as *const __m512i);
                        let q1_1 = _mm512_loadu_si512(p1.add(64) as *const __m512i);

                        let (w0, m0, s0, s1) = decode_iq3_xxs_pair_nosc::<GATHER>(blk0, 0);
                        let (w1, m1, s2, s3) = decode_iq3_xxs_pair_nosc::<GATHER>(blk0, 1);
                        let sc01 = pack_iq2xxs_4sc_zmm(s0, s1, s2, s3, one8, shuf_s01);
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0_0, m0, zero, q0_0));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1_0, m1, zero, q1_0));
                        let mut a0_0 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc01));
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0_1, m0, zero, q0_1));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1_1, m1, zero, q1_1));
                        let mut a0_1 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc01));

                        let blk1_a = fence_row_ptr!(a0_1, blk1);
                        let (w0, m0, s0, s1) = decode_iq3_xxs_pair_nosc::<GATHER>(blk1_a, 0);
                        let (w1, m1, s2, s3) = decode_iq3_xxs_pair_nosc::<GATHER>(blk1_a, 1);
                        let sc01 = pack_iq2xxs_4sc_zmm(s0, s1, s2, s3, one8, shuf_s01);
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0_0, m0, zero, q0_0));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1_0, m1, zero, q1_0));
                        let mut a1_0 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc01));
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0_1, m0, zero, q0_1));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1_1, m1, zero, q1_1));
                        let mut a1_1 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc01));

                        let q2_0 = _mm512_loadu_si512(p0.add(128) as *const __m512i);
                        let q3_0 = _mm512_loadu_si512(p0.add(192) as *const __m512i);
                        let q2_1 = _mm512_loadu_si512(p1.add(128) as *const __m512i);
                        let q3_1 = _mm512_loadu_si512(p1.add(192) as *const __m512i);

                        let blk0_b = fence_row_ptr!(a1_1, blk0);
                        let (w2, m2, s4, s5) = decode_iq3_xxs_pair_nosc::<GATHER>(blk0_b, 2);
                        let (w3, m3, s6, s7) = decode_iq3_xxs_pair_nosc::<GATHER>(blk0_b, 3);
                        let sc23 = pack_iq2xxs_4sc_zmm(s4, s5, s6, s7, one8, shuf_s01);
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2_0, m2, zero, q2_0));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3_0, m3, zero, q3_0));
                        a0_0 = _mm256_add_epi32(a0_0, fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc23)));
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2_1, m2, zero, q2_1));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3_1, m3, zero, q3_1));
                        a0_1 = _mm256_add_epi32(a0_1, fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc23)));

                        let blk1_b = fence_row_ptr!(a0_1, blk1);
                        let (w2, m2, s4, s5) = decode_iq3_xxs_pair_nosc::<GATHER>(blk1_b, 2);
                        let (w3, m3, s6, s7) = decode_iq3_xxs_pair_nosc::<GATHER>(blk1_b, 3);
                        let sc23 = pack_iq2xxs_4sc_zmm(s4, s5, s6, s7, one8, shuf_s01);
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2_0, m2, zero, q2_0));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3_0, m3, zero, q3_0));
                        a1_0 = _mm256_add_epi32(a1_0, fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc23)));
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2_1, m2, zero, q2_1));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3_1, m3, zero, q3_1));
                        a1_1 = _mm256_add_epi32(a1_1, fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc23)));

                        let tot4 = hsum256_4x_epi32(a0_0, a0_1, a1_0, a1_1);
                        let wd0 = f16_to_f32_hw((blk0 as *const u16).read_unaligned()) * 0.25f32;
                        let wd1 = f16_to_f32_hw((blk1 as *const u16).read_unaligned()) * 0.25f32;
                        let d0 = (*y_blk).d;
                        let d1 = (*y_blk.add(1)).d;
                        let wd4 = _mm_set_ps(wd1, wd1, wd0, wd0);
                        let d4 = _mm_set_ps(d1, d0, d1, d0);
                        sum4 = _mm_fmadd_ps(_mm_mul_ps(wd4, d4), _mm_cvtepi32_ps(tot4), sum4);
                    }
                    let ro = r - out_row_base;
                    let mut s = [0.0f32; 4];
                    _mm_storeu_ps(s.as_mut_ptr(), sum4);
                    *out_ptr.add(ro) = s[0];
                    *out_ptr.add(out_stride + ro) = s[1];
                    *out_ptr.add(ro + 1) = s[2];
                    *out_ptr.add(out_stride + ro + 1) = s[3];
                    r += 2;
                }
            }
            for r in r..row_end {
                let w_ptr = mat_bytes.as_ptr().add(r * row_bytes);
                let mut sum_lo = _mm_setzero_ps();
                let mut sum_hi = _mm_setzero_ps();
                for i in 0..nb {
                    let blk = w_ptr.add(i * 98);
                    if i + 4 < nb {
                        _mm_prefetch(w_ptr.add((i + 4) * 98) as *const i8, _MM_HINT_T1);
                    } else if r + 1 < row_end {
                        let ni = i + 4 - nb;
                        if ni < nb {
                            _mm_prefetch(
                                mat_bytes.as_ptr().add((r + 1) * row_bytes + ni * 98) as *const i8,
                                _MM_HINT_T1,
                            );
                        }
                    }
                    let wd = f16_to_f32_hw((blk as *const u16).read_unaligned()) * 0.25f32;
                    let y_blk = packed.add(i * M);

                    let (w0, m0, s0, s1) = decode_iq3_xxs_pair_nosc::<GATHER>(blk, 0);
                    let (w1, m1, s2, s3) = decode_iq3_xxs_pair_nosc::<GATHER>(blk, 1);
                    let sc01 = pack_iq2xxs_4sc_zmm(s0, s1, s2, s3, one8, shuf_s01);
                    let mut acc = [zero256; M];
                    for t in 0..M {
                        let p0 = (*y_blk.add(t)).qs.as_ptr();
                        let q0 = _mm512_loadu_si512(p0 as *const __m512i);
                        let q1 = _mm512_loadu_si512(p0.add(64) as *const __m512i);
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                        acc[t] = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc01));
                    }

                    let (w2, m2, s4, s5) = decode_iq3_xxs_pair_nosc::<GATHER>(blk, 2);
                    let (w3, m3, s6, s7) = decode_iq3_xxs_pair_nosc::<GATHER>(blk, 3);
                    let sc23 = pack_iq2xxs_4sc_zmm(s4, s5, s6, s7, one8, shuf_s01);
                    for t in 0..M {
                        let p0 = (*y_blk.add(t)).qs.as_ptr();
                        let q2 = _mm512_loadu_si512(p0.add(128) as *const __m512i);
                        let q3 = _mm512_loadu_si512(p0.add(192) as *const __m512i);
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                        let a23 = fold512_to_256(_mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc23));
                        acc[t] = _mm256_add_epi32(acc[t], a23);
                    }

                    let wd4 = _mm_set1_ps(wd);
                    let tot_lo = hsum256_4x_epi32(
                        acc[0],
                        acc[1],
                        if M > 2 { acc[2] } else { zero256 },
                        if M > 3 { acc[3] } else { zero256 },
                    );
                    let d_lo = _mm_set_ps(
                        if M > 3 { (*y_blk.add(3)).d } else { 0.0 },
                        if M > 2 { (*y_blk.add(2)).d } else { 0.0 },
                        (*y_blk.add(1)).d,
                        (*y_blk).d,
                    );
                    sum_lo = _mm_fmadd_ps(_mm_mul_ps(wd4, d_lo), _mm_cvtepi32_ps(tot_lo), sum_lo);
                    if M > 4 {
                        let tot_hi = hsum256_4x_epi32(
                            acc[4],
                            if M > 5 { acc[5] } else { zero256 },
                            if M > 6 { acc[6] } else { zero256 },
                            if M > 7 { acc[7] } else { zero256 },
                        );
                        let d_hi = _mm_set_ps(
                            if M > 7 { (*y_blk.add(7)).d } else { 0.0 },
                            if M > 6 { (*y_blk.add(6)).d } else { 0.0 },
                            if M > 5 { (*y_blk.add(5)).d } else { 0.0 },
                            (*y_blk.add(4)).d,
                        );
                        sum_hi = _mm_fmadd_ps(_mm_mul_ps(wd4, d_hi), _mm_cvtepi32_ps(tot_hi), sum_hi);
                    }
                }
                let ro = r - out_row_base;
                let mut lo = [0.0f32; 4];
                _mm_storeu_ps(lo.as_mut_ptr(), sum_lo);
                *out_ptr.add(ro) = lo[0];
                *out_ptr.add(out_stride + ro) = lo[1];
                if M > 2 {
                    *out_ptr.add(2 * out_stride + ro) = lo[2];
                }
                if M > 3 {
                    *out_ptr.add(3 * out_stride + ro) = lo[3];
                }
                if M > 4 {
                    let mut hi = [0.0f32; 4];
                    _mm_storeu_ps(hi.as_mut_ptr(), sum_hi);
                    *out_ptr.add(4 * out_stride + ro) = hi[0];
                    if M > 5 {
                        *out_ptr.add(5 * out_stride + ro) = hi[1];
                    }
                    if M > 6 {
                        *out_ptr.add(6 * out_stride + ro) = hi[2];
                    }
                    if M > 7 {
                        *out_ptr.add(7 * out_stride + ro) = hi[3];
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and matching raw_w/y_rows/out lengths.
    pub unsafe fn dot_iq3_xxs_mt(raw_w: &[u8], y_rows: &[&[BlockQ8K]], out: &mut [f32]) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and matching raw_w/y_rows/out lengths.
        unsafe {
            let m_tok = y_rows.len();
            let nb = y_rows[0].len();
            let zero = _mm512_setzero_si512();
            let w_ptr = raw_w.as_ptr();
            let mut sumf = [0.0f32; 32];

            for i in 0..nb {
                let blk = w_ptr.add(i * 98);
                let wd = f16_to_f32_hw((blk as *const u16).read_unaligned()) * 0.25f32;
                let mut w_arr = [zero; 4];
                let mut m_arr = [0u64; 4];
                let mut s_arr = [zero; 4];
                for p in 0..4 {
                    let (w, m, s) = decode_iq3_xxs_pair::<false>(blk, p);
                    w_arr[p] = w;
                    m_arr[p] = m;
                    s_arr[p] = s;
                }
                for t in 0..m_tok {
                    let yb = y_rows.get_unchecked(t).get_unchecked(i);
                    let q8_ptr = yb.qs.as_ptr();
                    let mut acc = zero;
                    for p in 0..4 {
                        let q8 = _mm512_loadu_si512(q8_ptr.add(p * 64) as *const __m512i);
                        let q8s = _mm512_mask_sub_epi8(q8, m_arr[p], zero, q8);
                        let dp = dpbusd_epi32(zero, w_arr[p], q8s);
                        acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(dp, s_arr[p]));
                    }
                    sumf[t] = (wd * yb.d).mul_add(hsum_epi32(acc) as f32, sumf[t]);
                }
            }
            for t in 0..m_tok {
                *out.get_unchecked_mut(t) = sumf[t];
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y_rows/out_ptr bounds.
    pub unsafe fn matmul_iq3_xxs_mt(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        y_rows: &[&[BlockQ8K]],
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y_rows/out_ptr bounds.
        unsafe {
            let m = y_rows.len();
            if m == 1 {
                matmul_iq3_xxs_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, *y_rows.get_unchecked(0), out_ptr.add(row_start));
                return;
            }
            let mut tmp = [0.0f32; 32];
            for r in row_start..row_end {
                let row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
                dot_iq3_xxs_mt(row, y_rows, &mut tmp[..m]);
                for t in 0..m {
                    *out_ptr.add(t * out_stride + r) = tmp[t];
                }
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/packed/out_ptr bounds.
    pub unsafe fn matmul_iq3_xxs_packed_impl<const GATHER: bool>(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        packed: *const BlockQ8K,
        nb: usize,
        m_tok: usize,
        out_ptr: *mut f32,
        out_stride: usize,
        out_row_base: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/packed/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let zero_ps = _mm256_setzero_ps();
            let mut sum0 = [0.0f32; MAX_PACKED_M];
            let mut sum1 = [0.0f32; MAX_PACKED_M];
            let zero_end = (m_tok + 7) & !7;
            let mut r = row_start;
            while r + 1 < row_end {
                let wa_ptr = mat_bytes.as_ptr().add(r * row_bytes);
                let wb_ptr = mat_bytes.as_ptr().add((r + 1) * row_bytes);
                let mut z = 0usize;
                while z < zero_end {
                    _mm256_storeu_ps(sum0.as_mut_ptr().add(z), zero_ps);
                    _mm256_storeu_ps(sum1.as_mut_ptr().add(z), zero_ps);
                    z += 8;
                }
                for i in 0..nb {
                    let blka = wa_ptr.add(i * 98);
                    let blkb = wb_ptr.add(i * 98);
                    if i + 4 < nb {
                        _mm_prefetch(wa_ptr.add((i + 4) * 98) as *const i8, _MM_HINT_T1);
                        _mm_prefetch(wb_ptr.add((i + 4) * 98) as *const i8, _MM_HINT_T1);
                    } else if r + 3 < row_end {
                        let ni = i + 4 - nb;
                        if ni < nb {
                            let off = ni * 98;
                            let nwa = mat_bytes.as_ptr().add((r + 2) * row_bytes);
                            _mm_prefetch(nwa.add(off) as *const i8, _MM_HINT_T1);
                            _mm_prefetch(nwa.add(row_bytes + off) as *const i8, _MM_HINT_T1);
                        }
                    }
                    let wd_a = f16_to_f32_hw((blka as *const u16).read_unaligned()) * 0.25f32;
                    let (wa0, ma0, laa0, lba0) = decode_iq3_xxs_pair_raw::<GATHER>(blka, 0);
                    let (wa1, ma1, laa1, lba1) = decode_iq3_xxs_pair_raw::<GATHER>(blka, 1);
                    let (wa2, ma2, laa2, lba2) = decode_iq3_xxs_pair_raw::<GATHER>(blka, 2);
                    let (wa3, ma3, laa3, lba3) = decode_iq3_xxs_pair_raw::<GATHER>(blka, 3);
                    let sca_z01 = pack_sc_iq2xxs_zmm(laa0, lba0, laa1, lba1);
                    let sca_z23 = pack_sc_iq2xxs_zmm(laa2, lba2, laa3, lba3);

                    let wd_b = f16_to_f32_hw((blkb as *const u16).read_unaligned()) * 0.25f32;
                    let (wb0, mb0, lab0, lbb0) = decode_iq3_xxs_pair_raw::<GATHER>(blkb, 0);
                    let (wb1, mb1, lab1, lbb1) = decode_iq3_xxs_pair_raw::<GATHER>(blkb, 1);
                    let (wb2, mb2, lab2, lbb2) = decode_iq3_xxs_pair_raw::<GATHER>(blkb, 2);
                    let (wb3, mb3, lab3, lbb3) = decode_iq3_xxs_pair_raw::<GATHER>(blkb, 3);
                    let scb_z01 = pack_sc_iq2xxs_zmm(lab0, lbb0, lab1, lbb1);
                    let scb_z23 = pack_sc_iq2xxs_zmm(lab2, lbb2, lab3, lbb3);

                    let y_blk = packed.add(i * m_tok);
                    let wda4 = _mm_set1_ps(wd_a);
                    let wdb4 = _mm_set1_ps(wd_b);
                    let eval_pair = |yb: &BlockQ8K| -> (__m256i, __m256i) {
                        let p0 = yb.qs.as_ptr();
                        let q0 = _mm512_loadu_si512(p0 as *const __m512i);
                        let q1 = _mm512_loadu_si512(p0.add(64) as *const __m512i);
                        let q2 = _mm512_loadu_si512(p0.add(128) as *const __m512i);
                        let q3 = _mm512_loadu_si512(p0.add(192) as *const __m512i);
                        let dpa0 = dpbusd_epi32(zero, wa0, _mm512_mask_sub_epi8(q0, ma0, zero, q0));
                        let dpb0 = dpbusd_epi32(zero, wb0, _mm512_mask_sub_epi8(q0, mb0, zero, q0));
                        let dpa1 = dpbusd_epi32(zero, wa1, _mm512_mask_sub_epi8(q1, ma1, zero, q1));
                        let dpb1 = dpbusd_epi32(zero, wb1, _mm512_mask_sub_epi8(q1, mb1, zero, q1));
                        let dpa2 = dpbusd_epi32(zero, wa2, _mm512_mask_sub_epi8(q2, ma2, zero, q2));
                        let dpb2 = dpbusd_epi32(zero, wb2, _mm512_mask_sub_epi8(q2, mb2, zero, q2));
                        let dpa3 = dpbusd_epi32(zero, wa3, _mm512_mask_sub_epi8(q3, ma3, zero, q3));
                        let dpb3 = dpbusd_epi32(zero, wb3, _mm512_mask_sub_epi8(q3, mb3, zero, q3));
                        let acc_a = _mm512_add_epi32(
                            _mm512_madd_epi16(_mm512_packs_epi32(dpa0, dpa1), sca_z01),
                            _mm512_madd_epi16(_mm512_packs_epi32(dpa2, dpa3), sca_z23),
                        );
                        let acc_b = _mm512_add_epi32(
                            _mm512_madd_epi16(_mm512_packs_epi32(dpb0, dpb1), scb_z01),
                            _mm512_madd_epi16(_mm512_packs_epi32(dpb2, dpb3), scb_z23),
                        );
                        (fold512_to_256(acc_a), fold512_to_256(acc_b))
                    };
                    let mut t = 0usize;
                    while t + 4 <= m_tok {
                        let y0 = &*y_blk.add(t);
                        let y1 = &*y_blk.add(t + 1);
                        let y2 = &*y_blk.add(t + 2);
                        let y3 = &*y_blk.add(t + 3);
                        let (a0, b0) = eval_pair(y0);
                        let (a1, b1) = eval_pair(y1);
                        let (a2, b2) = eval_pair(y2);
                        let (a3, b3) = eval_pair(y3);
                        let sa4 = hsum256_4x_epi32(a0, a1, a2, a3);
                        let sb4 = hsum256_4x_epi32(b0, b1, b2, b3);
                        let d4 = _mm_set_ps(y3.d, y2.d, y1.d, y0.d);
                        let cura = _mm_loadu_ps(sum0.as_ptr().add(t));
                        let curb = _mm_loadu_ps(sum1.as_ptr().add(t));
                        _mm_storeu_ps(
                            sum0.as_mut_ptr().add(t),
                            _mm_fmadd_ps(_mm_mul_ps(wda4, d4), _mm_cvtepi32_ps(sa4), cura),
                        );
                        _mm_storeu_ps(
                            sum1.as_mut_ptr().add(t),
                            _mm_fmadd_ps(_mm_mul_ps(wdb4, d4), _mm_cvtepi32_ps(sb4), curb),
                        );
                        t += 4;
                    }
                    while t + 2 <= m_tok {
                        let y0 = &*y_blk.add(t);
                        let y1 = &*y_blk.add(t + 1);
                        let (a0, b0) = eval_pair(y0);
                        let (a1, b1) = eval_pair(y1);
                        let s4 = _mm_cvtepi32_ps(hsum256_4x_epi32(a0, a1, b0, b1));
                        let mut sv = [0.0f32; 4];
                        _mm_storeu_ps(sv.as_mut_ptr(), s4);
                        *sum0.get_unchecked_mut(t) = (wd_a * y0.d).mul_add(sv[0], *sum0.get_unchecked(t));
                        *sum0.get_unchecked_mut(t + 1) = (wd_a * y1.d).mul_add(sv[1], *sum0.get_unchecked(t + 1));
                        *sum1.get_unchecked_mut(t) = (wd_b * y0.d).mul_add(sv[2], *sum1.get_unchecked(t));
                        *sum1.get_unchecked_mut(t + 1) = (wd_b * y1.d).mul_add(sv[3], *sum1.get_unchecked(t + 1));
                        t += 2;
                    }
                    while t < m_tok {
                        let y0 = &*y_blk.add(t);
                        let (a0, b0) = eval_pair(y0);
                        *sum0.get_unchecked_mut(t) = (wd_a * y0.d).mul_add(hsum256_epi32(a0) as f32, *sum0.get_unchecked(t));
                        *sum1.get_unchecked_mut(t) = (wd_b * y0.d).mul_add(hsum256_epi32(b0) as f32, *sum1.get_unchecked(t));
                        t += 1;
                    }
                }
                let ro = r - out_row_base;
                for t in 0..m_tok {
                    let dst = out_ptr.add(t * out_stride + ro);
                    *dst = *sum0.get_unchecked(t);
                    *dst.add(1) = *sum1.get_unchecked(t);
                }
                r += 2;
            }
            while r < row_end {
                let w_ptr = mat_bytes.as_ptr().add(r * row_bytes);
                let mut z = 0usize;
                while z < zero_end {
                    _mm256_storeu_ps(sum0.as_mut_ptr().add(z), zero_ps);
                    z += 8;
                }
                for i in 0..nb {
                    let blk = w_ptr.add(i * 98);
                    if i + 4 < nb {
                        _mm_prefetch(w_ptr.add((i + 4) * 98) as *const i8, _MM_HINT_T1);
                    }
                    let wd = f16_to_f32_hw((blk as *const u16).read_unaligned()) * 0.25f32;
                    let (w0, m0, s0) = decode_iq3_xxs_pair::<GATHER>(blk, 0);
                    let (w1, m1, s1) = decode_iq3_xxs_pair::<GATHER>(blk, 1);
                    let (w2, m2, s2) = decode_iq3_xxs_pair::<GATHER>(blk, 2);
                    let (w3, m3, s3) = decode_iq3_xxs_pair::<GATHER>(blk, 3);
                    let sc_z01 = _mm512_packs_epi32(s0, s1);
                    let sc_z23 = _mm512_packs_epi32(s2, s3);

                    let y_blk = packed.add(i * m_tok);
                    let wd4 = _mm_set1_ps(wd);
                    let eval1 = |yb: &BlockQ8K| -> __m256i {
                        let p0 = yb.qs.as_ptr();
                        let q0 = _mm512_loadu_si512(p0 as *const __m512i);
                        let q1 = _mm512_loadu_si512(p0.add(64) as *const __m512i);
                        let q2 = _mm512_loadu_si512(p0.add(128) as *const __m512i);
                        let q3 = _mm512_loadu_si512(p0.add(192) as *const __m512i);
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                        let acc = _mm512_add_epi32(
                            _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                            _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                        );
                        fold512_to_256(acc)
                    };
                    let mut t = 0usize;
                    while t + 4 <= m_tok {
                        let y0 = &*y_blk.add(t);
                        let y1 = &*y_blk.add(t + 1);
                        let y2 = &*y_blk.add(t + 2);
                        let y3 = &*y_blk.add(t + 3);
                        let s4 = hsum256_4x_epi32(eval1(y0), eval1(y1), eval1(y2), eval1(y3));
                        let d4 = _mm_set_ps(y3.d, y2.d, y1.d, y0.d);
                        let cur = _mm_loadu_ps(sum0.as_ptr().add(t));
                        _mm_storeu_ps(
                            sum0.as_mut_ptr().add(t),
                            _mm_fmadd_ps(_mm_mul_ps(wd4, d4), _mm_cvtepi32_ps(s4), cur),
                        );
                        t += 4;
                    }
                    while t < m_tok {
                        let y0 = &*y_blk.add(t);
                        let cur = *sum0.get_unchecked(t);
                        *sum0.get_unchecked_mut(t) = (wd * y0.d).mul_add(hsum256_epi32(eval1(y0)) as f32, cur);
                        t += 1;
                    }
                }
                let ro = r - out_row_base;
                for t in 0..m_tok {
                    *out_ptr.add(t * out_stride + ro) = *sum0.get_unchecked(t);
                }
                r += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: caller ensures AVX-512 VNNI support and k < 4 within BlockIq3XxsR4.
    unsafe fn eval_iq3xxs_r4_m1_row<const GATHER: bool>(
        b: &BlockIq3XxsR4,
        k: usize,
        q0: __m512i,
        q1: __m512i,
        q2: __m512i,
        q3: __m512i,
        zero: __m512i,
    ) -> __m256i {
        // SAFETY: caller ensures AVX-512 VNNI support and k < 4 within BlockIq3XxsR4.
        unsafe {
            let sc = &b.sc4[k];
            let gp = b.gidx[k].as_ptr();
            let sp = b.signs[k].as_ptr();

            let w0 = iq3xxs_gather16::<GATHER>(gp);
            let m0 = (sp as *const u64).read_unaligned();
            let mut sumi0 = dpwssd_epi32(
                zero,
                _mm512_maddubs_epi16(w0, _mm512_mask_sub_epi8(q0, m0, zero, q0)),
                pack_sc2_i16((2 * (sc[0] & 15) + 1) as i16, (2 * (sc[0] >> 4) + 1) as i16),
            );

            let mut gp1 = gp;
            let mut sp1 = sp;
            if !GATHER {
                core::arch::asm!("/* {0} {1} */", inout(reg) gp1, inout(reg) sp1, options(nomem, nostack, preserves_flags));
            }
            let w1 = iq3xxs_gather16::<GATHER>(gp1.add(16));
            let m1 = (sp1.add(8) as *const u64).read_unaligned();
            let mut sumi1 = dpwssd_epi32(
                zero,
                _mm512_maddubs_epi16(w1, _mm512_mask_sub_epi8(q1, m1, zero, q1)),
                pack_sc2_i16((2 * (sc[1] & 15) + 1) as i16, (2 * (sc[1] >> 4) + 1) as i16),
            );

            let mut gp2 = gp1;
            let mut sp2 = sp1;
            if !GATHER {
                core::arch::asm!("/* {0} {1} */", inout(reg) gp2, inout(reg) sp2, options(nomem, nostack, preserves_flags));
            }
            let w2 = iq3xxs_gather16::<GATHER>(gp2.add(32));
            let m2 = (sp2.add(16) as *const u64).read_unaligned();
            sumi0 = dpwssd_epi32(
                sumi0,
                _mm512_maddubs_epi16(w2, _mm512_mask_sub_epi8(q2, m2, zero, q2)),
                pack_sc2_i16((2 * (sc[2] & 15) + 1) as i16, (2 * (sc[2] >> 4) + 1) as i16),
            );

            let mut gp3 = gp2;
            let mut sp3 = sp2;
            if !GATHER {
                core::arch::asm!("/* {0} {1} */", inout(reg) gp3, inout(reg) sp3, options(nomem, nostack, preserves_flags));
            }
            let w3 = iq3xxs_gather16::<GATHER>(gp3.add(48));
            let m3 = (sp3.add(24) as *const u64).read_unaligned();
            sumi1 = dpwssd_epi32(
                sumi1,
                _mm512_maddubs_epi16(w3, _mm512_mask_sub_epi8(q3, m3, zero, q3)),
                pack_sc2_i16((2 * (sc[3] & 15) + 1) as i16, (2 * (sc[3] >> 4) + 1) as i16),
            );
            fold512_to_256(_mm512_add_epi32(sumi0, sumi1))
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/y/out_at_r0 bounds.
    pub unsafe fn matmul_iq3_xxs_r4_m1<const GATHER: bool>(
        mat: *const BlockIq3XxsR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        y: *const BlockQ8K,
        out_at_r0: *mut f32,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/y/out_at_r0 bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let v_quarter = _mm_set1_ps(0.25f32);
            let rg_start = row_start / 4;
            let rg_end = (row_end + 3) / 4;
            let total_blks = rg_end * nb;
            for rg in rg_start..rg_end {
                let r_base = rg * 4;
                let g = mat.add(rg * nb);
                let mut sum4 = _mm_setzero_ps();
                for i in 0..nb {
                    let b = &*g.add(i);
                    let blk_idx = rg * nb + i;
                    if blk_idx + 5 < total_blks {
                        let pf = mat.add(blk_idx + 5) as *const i8;
                        _mm_prefetch(pf, _MM_HINT_T1);
                        _mm_prefetch(pf.add(64), _MM_HINT_T1);
                        _mm_prefetch(pf.add(128), _MM_HINT_T1);
                        _mm_prefetch(pf.add(192), _MM_HINT_T1);
                        _mm_prefetch(pf.add(256), _MM_HINT_T1);
                        _mm_prefetch(pf.add(320), _MM_HINT_T1);
                        _mm_prefetch(pf.add(384), _MM_HINT_T1);
                    }
                    let yb = &*y.add(i);
                    let qp = yb.qs.as_ptr();
                    let q0 = _mm512_loadu_si512(qp as *const __m512i);
                    let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                    let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                    let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                    let wd4 = _mm_mul_ps(
                        _mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i)),
                        v_quarter,
                    );
                    let d4 = _mm_mul_ps(wd4, _mm_set1_ps(yb.d));

                    let a0 = eval_iq3xxs_r4_m1_row::<GATHER>(b, 0, q0, q1, q2, q3, zero);
                    let b1 = &*fence_row_ptr!(a0, b as *const BlockIq3XxsR4);
                    let a1 = eval_iq3xxs_r4_m1_row::<GATHER>(b1, 1, q0, q1, q2, q3, zero);
                    let b2 = &*fence_row_ptr!(a1, b as *const BlockIq3XxsR4);
                    let a2 = eval_iq3xxs_r4_m1_row::<GATHER>(b2, 2, q0, q1, q2, q3, zero);
                    let b3 = &*fence_row_ptr!(a2, b as *const BlockIq3XxsR4);
                    let a3 = eval_iq3xxs_r4_m1_row::<GATHER>(b3, 3, q0, q1, q2, q3, zero);
                    let i4 = hsum_4x_epi32_256_to_m128(a0, a1, a2, a3);
                    sum4 = _mm_fmadd_ps(d4, _mm_cvtepi32_ps(i4), sum4);
                }
                store_r4_m1_slice(out_at_r0, r_base, row_start, row_end, sum4);
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
    pub unsafe fn matmul_iq3_xxs_r4_mt<const M: usize, const GATHER: bool>(
        mat: *const BlockIq3XxsR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        yp: *const BlockQ8K,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let zero256 = _mm256_setzero_si256();
            let m_lo4 = _mm_set1_epi8(0x0f);
            let one8 = _mm_set1_epi8(1);
            let shuf_s01 = _mm256_setr_epi8(
                0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 2,
                1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3,
            );
            let shuf_s23 = _mm256_setr_epi8(
                4, 4, 4, 4, 6, 6, 6, 6, 4, 4, 4, 4, 6, 6, 6, 6,
                5, 5, 5, 5, 7, 7, 7, 7, 5, 5, 5, 5, 7, 7, 7, 7,
            );
            let v_quarter = _mm_set1_ps(0.25f32);

            let rg_start = row_start / 4;
            let rg_end = (row_end + 3) / 4;
            let total_blks = rg_end * nb;
            for rg in rg_start..rg_end {
                let r_base = rg * 4;
                let g = mat.add(rg * nb);
                let mut sum_lo = [_mm_setzero_ps(); 4];
                let mut sum_hi = [_mm_setzero_ps(); 4];
                for i in 0..nb {
                    let b = &*g.add(i);
                    let blk_idx = rg * nb + i;
                    if blk_idx + 3 < total_blks {
                        let pf = mat.add(blk_idx + 3) as *const i8;
                        _mm_prefetch(pf, _MM_HINT_T1);
                        _mm_prefetch(pf.add(64), _MM_HINT_T1);
                        _mm_prefetch(pf.add(128), _MM_HINT_T1);
                        _mm_prefetch(pf.add(192), _MM_HINT_T1);
                        _mm_prefetch(pf.add(256), _MM_HINT_T1);
                        _mm_prefetch(pf.add(320), _MM_HINT_T1);
                        _mm_prefetch(pf.add(384), _MM_HINT_T1);
                    }
                    let yb = yp.add(i * M);
                    let d_lo = _mm_set_ps(
                        if M > 3 { (*yb.add(3)).d } else { 0.0 },
                        if M > 2 { (*yb.add(2)).d } else { 0.0 },
                        (*yb.add(1)).d,
                        (*yb).d,
                    );
                    let d_hi = if M > 4 {
                        _mm_set_ps(
                            if M > 7 { (*yb.add(7)).d } else { 0.0 },
                            if M > 6 { (*yb.add(6)).d } else { 0.0 },
                            if M > 5 { (*yb.add(5)).d } else { 0.0 },
                            (*yb.add(4)).d,
                        )
                    } else {
                        _mm_setzero_ps()
                    };
                    let wd4 = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i)), v_quarter);
                    let wd_k_arr = [
                        _mm_shuffle_ps(wd4, wd4, 0x00),
                        _mm_shuffle_ps(wd4, wd4, 0x55),
                        _mm_shuffle_ps(wd4, wd4, 0xaa),
                        _mm_shuffle_ps(wd4, wd4, 0xff),
                    ];

                    for k in 0..4 {
                        let mut yb_k = yb;
                        if M >= 3 {
                            core::arch::asm!("/* {0} */", inout(reg) yb_k, options(nomem, nostack, preserves_flags));
                        }
                        let sc32 = (b.sc4[k].as_ptr() as *const u32).read_unaligned();
                        let sr = _mm_cvtsi32_si128(sc32 as i32);
                        let s8 = _mm_unpacklo_epi8(
                            _mm_and_si128(sr, m_lo4),
                            _mm_and_si128(_mm_srli_epi16(sr, 4), m_lo4),
                        );
                        let scb = _mm256_broadcastsi128_si256(_mm_or_si128(_mm_add_epi8(s8, s8), one8));
                        let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(scb, shuf_s01));
                        let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(scb, shuf_s23));

                        let gp = b.gidx[k].as_ptr();
                        let sp = b.signs[k].as_ptr();
                        let w0 = iq3xxs_gather16::<GATHER>(gp);
                        let w1 = iq3xxs_gather16::<GATHER>(gp.add(16));
                        let w2 = iq3xxs_gather16::<GATHER>(gp.add(32));
                        let w3 = iq3xxs_gather16::<GATHER>(gp.add(48));
                        let m0 = (sp as *const u64).read_unaligned();
                        let m1 = (sp.add(8) as *const u64).read_unaligned();
                        let m2 = (sp.add(16) as *const u64).read_unaligned();
                        let m3 = (sp.add(24) as *const u64).read_unaligned();

                        let eval_t = |t: usize| -> __m256i {
                            let qp = (*yb_k.add(t)).qs.as_ptr();
                            let q0 = _mm512_loadu_si512(qp as *const __m512i);
                            let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                            let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                            let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                            let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                            let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                            let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                            let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                            let az = _mm512_add_epi32(
                                _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                                _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                            );
                            fold512_to_256(az)
                        };

                        let wd_k = wd_k_arr[k];
                        let t0 = eval_t(0);
                        let t1 = eval_t(1);
                        let t2 = if M > 2 { eval_t(2) } else { zero256 };
                        let t3 = if M > 3 { eval_t(3) } else { zero256 };
                        let tot_lo = hsum256_4x_epi32(t0, t1, t2, t3);
                        sum_lo[k] = _mm_fmadd_ps(_mm_mul_ps(wd_k, d_lo), _mm_cvtepi32_ps(tot_lo), sum_lo[k]);

                        if M > 4 {
                            let t4 = eval_t(4);
                            let t5 = if M > 5 { eval_t(5) } else { zero256 };
                            let t6 = if M > 6 { eval_t(6) } else { zero256 };
                            let t7 = if M > 7 { eval_t(7) } else { zero256 };
                            let tot_hi = hsum256_4x_epi32(t4, t5, t6, t7);
                            sum_hi[k] = _mm_fmadd_ps(_mm_mul_ps(wd_k, d_hi), _mm_cvtepi32_ps(tot_hi), sum_hi[k]);
                        }
                    }
                }
                let (c0, c1, c2, c3) = transpose4_ps(sum_lo[0], sum_lo[1], sum_lo[2], sum_lo[3]);
                store_r4_row_group(out_ptr, out_stride, 0, r_base, row_start, row_end, c0);
                store_r4_row_group(out_ptr, out_stride, 1, r_base, row_start, row_end, c1);
                if M > 2 {
                    store_r4_row_group(out_ptr, out_stride, 2, r_base, row_start, row_end, c2);
                }
                if M > 3 {
                    store_r4_row_group(out_ptr, out_stride, 3, r_base, row_start, row_end, c3);
                }
                if M > 4 {
                    let (c4, c5, c6, c7) = transpose4_ps(sum_hi[0], sum_hi[1], sum_hi[2], sum_hi[3]);
                    store_r4_row_group(out_ptr, out_stride, 4, r_base, row_start, row_end, c4);
                    if M > 5 {
                        store_r4_row_group(out_ptr, out_stride, 5, r_base, row_start, row_end, c5);
                    }
                    if M > 6 {
                        store_r4_row_group(out_ptr, out_stride, 6, r_base, row_start, row_end, c6);
                    }
                    if M > 7 {
                        store_r4_row_group(out_ptr, out_stride, 7, r_base, row_start, row_end, c7);
                    }
                }
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
    pub unsafe fn matmul_iq3_xxs_r4_general<const GATHER: bool>(
        mat: *const BlockIq3XxsR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        yp: *const BlockQ8K,
        m_tok: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let zero_ps = _mm256_setzero_ps();
            let m_lo4 = _mm_set1_epi8(0x0f);
            let one8 = _mm_set1_epi8(1);
            let shuf_s01 = _mm256_setr_epi8(
                0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 2,
                1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3,
            );
            let shuf_s23 = _mm256_setr_epi8(
                4, 4, 4, 4, 6, 6, 6, 6, 4, 4, 4, 4, 6, 6, 6, 6,
                5, 5, 5, 5, 7, 7, 7, 7, 5, 5, 5, 5, 7, 7, 7, 7,
            );

            let rg_start = row_start / 4;
            let rg_end = (row_end + 3) / 4;
            let total_blks = rg_end * nb;
            let mut sum = [[0.0f32; 32]; 4];
            for rg in rg_start..rg_end {
                let r_base = rg * 4;
                let k0 = row_start.saturating_sub(r_base);
                let k1 = (row_end - r_base).min(4);
                let g = mat.add(rg * nb);
                for k in 0..4 {
                    let p = sum[k].as_mut_ptr();
                    _mm256_storeu_ps(p, zero_ps);
                    _mm256_storeu_ps(p.add(8), zero_ps);
                    _mm256_storeu_ps(p.add(16), zero_ps);
                    _mm256_storeu_ps(p.add(24), zero_ps);
                }
                for i in 0..nb {
                    let b = &*g.add(i);
                    let blk_idx = rg * nb + i;
                    if blk_idx + 3 < total_blks {
                        let pf = mat.add(blk_idx + 3) as *const i8;
                        _mm_prefetch(pf, _MM_HINT_T1);
                        _mm_prefetch(pf.add(64), _MM_HINT_T1);
                        _mm_prefetch(pf.add(128), _MM_HINT_T1);
                        _mm_prefetch(pf.add(192), _MM_HINT_T1);
                        _mm_prefetch(pf.add(256), _MM_HINT_T1);
                        _mm_prefetch(pf.add(320), _MM_HINT_T1);
                        _mm_prefetch(pf.add(384), _MM_HINT_T1);
                    }
                    let yb = yp.add(i * m_tok);
                    for k in k0..k1 {
                        let mut yb_k = yb;
                        core::arch::asm!("/* {0} */", inout(reg) yb_k, options(nomem, nostack, preserves_flags));
                        let wd = f16_to_f32_hw(b.d[k]) * 0.25f32;
                        let wd4 = _mm_set1_ps(wd);
                        let sc32 = (b.sc4[k].as_ptr() as *const u32).read_unaligned();
                        let sr = _mm_cvtsi32_si128(sc32 as i32);
                        let s8 = _mm_unpacklo_epi8(
                            _mm_and_si128(sr, m_lo4),
                            _mm_and_si128(_mm_srli_epi16(sr, 4), m_lo4),
                        );
                        let scb = _mm256_broadcastsi128_si256(_mm_or_si128(_mm_add_epi8(s8, s8), one8));
                        let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(scb, shuf_s01));
                        let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(scb, shuf_s23));

                        let gp = b.gidx[k].as_ptr();
                        let sp = b.signs[k].as_ptr();
                        let w0 = iq3xxs_gather16::<GATHER>(gp);
                        let w1 = iq3xxs_gather16::<GATHER>(gp.add(16));
                        let w2 = iq3xxs_gather16::<GATHER>(gp.add(32));
                        let w3 = iq3xxs_gather16::<GATHER>(gp.add(48));
                        let m0 = (sp as *const u64).read_unaligned();
                        let m1 = (sp.add(8) as *const u64).read_unaligned();
                        let m2 = (sp.add(16) as *const u64).read_unaligned();
                        let m3 = (sp.add(24) as *const u64).read_unaligned();

                        let eval1 = |yt: &BlockQ8K| -> __m256i {
                            let qp = yt.qs.as_ptr();
                            let q0 = _mm512_loadu_si512(qp as *const __m512i);
                            let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                            let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                            let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                            let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                            let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                            let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                            let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                            let az = _mm512_add_epi32(
                                _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                                _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                            );
                            fold512_to_256(az)
                        };

                        let mut t = 0usize;
                        while t + 4 <= m_tok {
                            let y0 = &*yb_k.add(t);
                            let y1 = &*yb_k.add(t + 1);
                            let y2 = &*yb_k.add(t + 2);
                            let y3 = &*yb_k.add(t + 3);
                            let tot4 = hsum256_4x_epi32(eval1(y0), eval1(y1), eval1(y2), eval1(y3));
                            let d4 = _mm_set_ps(y3.d, y2.d, y1.d, y0.d);
                            let cur = _mm_loadu_ps(sum[k].as_ptr().add(t));
                            _mm_storeu_ps(
                                sum[k].as_mut_ptr().add(t),
                                _mm_fmadd_ps(_mm_mul_ps(wd4, d4), _mm_cvtepi32_ps(tot4), cur),
                            );
                            t += 4;
                        }
                        while t < m_tok {
                            let y0 = &*yb_k.add(t);
                            let tot = hsum256_epi32(eval1(y0));
                            let cur = *sum[k].get_unchecked(t);
                            *sum[k].get_unchecked_mut(t) = (wd * y0.d).mul_add(tot as f32, cur);
                            t += 1;
                        }
                    }
                }
                for t in 0..m_tok {
                    for k in k0..k1 {
                        *out_ptr.add(t * out_stride + r_base + k) = *sum[k].get_unchecked(t);
                    }
                }
            }
        }
    }

    #[inline(always)]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/packed/out_ptr bounds.
    pub unsafe fn dispatch_iq3_xxs_r4<const GATHER: bool>(
        mat: *const BlockIq3XxsR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        packed: *const BlockQ8K,
        m: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/packed/out_ptr bounds.
        unsafe {
            match m {
                1 => matmul_iq3_xxs_r4_m1::<GATHER>(mat, nb, row_start, row_end, packed, out_ptr.add(row_start)),
                2 => matmul_iq3_xxs_r4_mt::<2, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                3 => matmul_iq3_xxs_r4_mt::<3, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                4 => matmul_iq3_xxs_r4_mt::<4, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                5 => matmul_iq3_xxs_r4_mt::<5, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                6 => matmul_iq3_xxs_r4_mt::<6, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                7 => matmul_iq3_xxs_r4_mt::<7, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                8 => matmul_iq3_xxs_r4_mt::<8, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                _ => matmul_iq3_xxs_r4_general::<GATHER>(mat, nb, row_start, row_end, packed, m, out_ptr, out_stride),
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX-512F/BW/VL/DQ support and qs points to 16 readable bytes.
    unsafe fn iq3s_gather16<const GATHER: bool>(qs: *const u8, qh_u16: u16) -> __m512i {
        // SAFETY: caller ensures AVX-512F/BW/VL/DQ support and qs points to 16 readable bytes.
        unsafe {
            if GATHER {
                let i0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(qs as *const __m128i));
                let idx = _mm512_mask_add_epi32(i0, qh_u16, i0, _mm512_set1_epi32(256));
                _mm512_i32gather_epi32::<4>(idx, IQ3S_GRID.as_ptr() as *const i32)
            } else {
                let h0 = (qh_u16 & 0xff) as usize;
                let h1 = (qh_u16 >> 8) as usize;
                let lo = _mm256_setr_epi32(
                    *IQ3S_GRID.get_unchecked(*qs.add(0) as usize | ((h0 << 8) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*qs.add(1) as usize | ((h0 << 7) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*qs.add(2) as usize | ((h0 << 6) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*qs.add(3) as usize | ((h0 << 5) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*qs.add(4) as usize | ((h0 << 4) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*qs.add(5) as usize | ((h0 << 3) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*qs.add(6) as usize | ((h0 << 2) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*qs.add(7) as usize | ((h0 << 1) & 256)) as i32,
                );
                let hi = _mm256_setr_epi32(
                    *IQ3S_GRID.get_unchecked(*qs.add(8) as usize | ((h1 << 8) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*qs.add(9) as usize | ((h1 << 7) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*qs.add(10) as usize | ((h1 << 6) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*qs.add(11) as usize | ((h1 << 5) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*qs.add(12) as usize | ((h1 << 4) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*qs.add(13) as usize | ((h1 << 3) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*qs.add(14) as usize | ((h1 << 2) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*qs.add(15) as usize | ((h1 << 1) & 256)) as i32,
                );
                _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1)
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX-512 VNNI support and blk points to a valid 110-byte IQ3_S block.
    unsafe fn eval_iq3_s_blk_m1<const GATHER: bool>(
        blk: *const u8,
        q0: __m512i,
        q1: __m512i,
        q2: __m512i,
        q3: __m512i,
        zero: __m512i,
    ) -> __m256i {
        // SAFETY: caller ensures AVX-512 VNNI support and blk points to a valid 110-byte IQ3_S block.
        unsafe {
            let qs = blk.add(2);
            let qh = blk.add(66);
            let sg = blk.add(74);
            let sc = blk.add(106);

            let w0 = iq3s_gather16::<GATHER>(qs, (qh as *const u16).read_unaligned());
            let m0 = (sg as *const u64).read_unaligned();
            let sc0 = *sc;
            let mut sumi0 = dpwssd_epi32(
                zero,
                _mm512_maddubs_epi16(w0, _mm512_mask_sub_epi8(q0, m0, zero, q0)),
                pack_sc2_i16((2 * (sc0 & 15) + 1) as i16, (2 * (sc0 >> 4) + 1) as i16),
            );

            let w1 = iq3s_gather16::<GATHER>(qs.add(16), (qh.add(2) as *const u16).read_unaligned());
            let m1 = (sg.add(8) as *const u64).read_unaligned();
            let sc1 = *sc.add(1);
            let mut sumi1 = dpwssd_epi32(
                zero,
                _mm512_maddubs_epi16(w1, _mm512_mask_sub_epi8(q1, m1, zero, q1)),
                pack_sc2_i16((2 * (sc1 & 15) + 1) as i16, (2 * (sc1 >> 4) + 1) as i16),
            );

            let w2 = iq3s_gather16::<GATHER>(qs.add(32), (qh.add(4) as *const u16).read_unaligned());
            let m2 = (sg.add(16) as *const u64).read_unaligned();
            let sc2 = *sc.add(2);
            sumi0 = dpwssd_epi32(
                sumi0,
                _mm512_maddubs_epi16(w2, _mm512_mask_sub_epi8(q2, m2, zero, q2)),
                pack_sc2_i16((2 * (sc2 & 15) + 1) as i16, (2 * (sc2 >> 4) + 1) as i16),
            );

            let w3 = iq3s_gather16::<GATHER>(qs.add(48), (qh.add(6) as *const u16).read_unaligned());
            let m3 = (sg.add(24) as *const u64).read_unaligned();
            let sc3 = *sc.add(3);
            sumi1 = dpwssd_epi32(
                sumi1,
                _mm512_maddubs_epi16(w3, _mm512_mask_sub_epi8(q3, m3, zero, q3)),
                pack_sc2_i16((2 * (sc3 & 15) + 1) as i16, (2 * (sc3 >> 4) + 1) as i16),
            );
            fold512_to_256(_mm512_add_epi32(sumi0, sumi1))
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and raw_w spans y.len() * 110 bytes.
    pub unsafe fn dot_iq3_s_m1(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and raw_w spans y.len() * 110 bytes.
        unsafe {
            let nb = y.len();
            debug_assert_eq!(raw_w.len(), nb * 110);
            let zero = _mm512_setzero_si512();
            let mut accumf = _mm256_setzero_ps();
            let w_ptr = raw_w.as_ptr();
            for i in 0..nb {
                let blk = w_ptr.add(i * 110);
                if i + 4 < nb {
                    _mm_prefetch(w_ptr.add((i + 4) * 110) as *const i8, _MM_HINT_T1);
                }
                let yb = y.get_unchecked(i);
                let d = f16_to_f32_hw((blk as *const u16).read_unaligned()) * yb.d;
                let qp = yb.qs.as_ptr();
                let q0 = _mm512_loadu_si512(qp as *const __m512i);
                let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                let s256 = eval_iq3_s_blk_m1::<false>(blk, q0, q1, q2, q3, zero);
                accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(s256), accumf);
            }
            hsum_ps_256(accumf)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid raw_w/y_rows/out bounds.
    pub unsafe fn dot_iq3_s_mt(raw_w: &[u8], y_rows: &[&[BlockQ8K]], out: &mut [f32]) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid raw_w/y_rows/out bounds.
        unsafe {
            let m = y_rows.len();
            if m == 0 {
                return;
            }
            let nb = y_rows[0].len();
            debug_assert_eq!(raw_w.len(), nb * 110);
            let zero = _mm512_setzero_si512();
            let m_lo4 = _mm_set1_epi8(0x0f);
            let one8 = _mm_set1_epi8(1);
            let shuf_s01 = _mm256_setr_epi8(
                0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 2,
                1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3,
            );
            let shuf_s23 = _mm256_setr_epi8(
                4, 4, 4, 4, 6, 6, 6, 6, 4, 4, 4, 4, 6, 6, 6, 6,
                5, 5, 5, 5, 7, 7, 7, 7, 5, 5, 5, 5, 7, 7, 7, 7,
            );
            out[..m].fill(0.0);
            let w_ptr = raw_w.as_ptr();
            for i in 0..nb {
                let blk = w_ptr.add(i * 110);
                let wd = f16_to_f32_hw((blk as *const u16).read_unaligned());
                let qs = blk.add(2);
                let qh = blk.add(66);
                let sg = blk.add(74);
                let sc32 = (blk.add(106) as *const u32).read_unaligned();
                let sr = _mm_cvtsi32_si128(sc32 as i32);
                let s8 = _mm_unpacklo_epi8(
                    _mm_and_si128(sr, m_lo4),
                    _mm_and_si128(_mm_srli_epi16(sr, 4), m_lo4),
                );
                let scb = _mm256_broadcastsi128_si256(_mm_or_si128(_mm_add_epi8(s8, s8), one8));
                let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(scb, shuf_s01));
                let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(scb, shuf_s23));

                let w0 = iq3s_gather16::<false>(qs, (qh as *const u16).read_unaligned());
                let w1 = iq3s_gather16::<false>(qs.add(16), (qh.add(2) as *const u16).read_unaligned());
                let w2 = iq3s_gather16::<false>(qs.add(32), (qh.add(4) as *const u16).read_unaligned());
                let w3 = iq3s_gather16::<false>(qs.add(48), (qh.add(6) as *const u16).read_unaligned());
                let m0 = (sg as *const u64).read_unaligned();
                let m1 = (sg.add(8) as *const u64).read_unaligned();
                let m2 = (sg.add(16) as *const u64).read_unaligned();
                let m3 = (sg.add(24) as *const u64).read_unaligned();

                for t in 0..m {
                    let yb = y_rows[t].get_unchecked(i);
                    let qp = yb.qs.as_ptr();
                    let q0 = _mm512_loadu_si512(qp as *const __m512i);
                    let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                    let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                    let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                    let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                    let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                    let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                    let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                    let az = _mm512_add_epi32(
                        _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                        _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                    );
                    let s = hsum_epi32(az);
                    out[t] = (wd * yb.d).mul_add(s as f32, out[t]);
                }
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y/out bounds.
    pub unsafe fn matmul_iq3_s_m1_2rows<const GATHER: bool>(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        y: &[BlockQ8K],
        out: *mut f32,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y/out bounds.
        unsafe {
            let nb = y.len();
            let zero = _mm512_setzero_si512();
            let mut r = row_start;
            while r + 3 < row_end {
                let r0 = mat_bytes.as_ptr().add(r * row_bytes);
                let r1 = mat_bytes.as_ptr().add((r + 1) * row_bytes);
                let r2 = mat_bytes.as_ptr().add((r + 2) * row_bytes);
                let r3 = mat_bytes.as_ptr().add((r + 3) * row_bytes);
                let mut sum4 = _mm_setzero_ps();
                for i in 0..nb {
                    let b0 = r0.add(i * 110);
                    let b1 = r1.add(i * 110);
                    let b2 = r2.add(i * 110);
                    let b3 = r3.add(i * 110);
                    if i + 4 < nb {
                        let off = (i + 4) * 110;
                        _mm_prefetch(r0.add(off) as *const i8, _MM_HINT_T1);
                        _mm_prefetch(r1.add(off) as *const i8, _MM_HINT_T1);
                        _mm_prefetch(r2.add(off) as *const i8, _MM_HINT_T1);
                        _mm_prefetch(r3.add(off) as *const i8, _MM_HINT_T1);
                    }
                    let yb = y.get_unchecked(i);
                    let qp = yb.qs.as_ptr();
                    let q0 = _mm512_loadu_si512(qp as *const __m512i);
                    let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                    let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                    let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);

                    let a0 = eval_iq3_s_blk_m1::<GATHER>(b0, q0, q1, q2, q3, zero);
                    let b1f = fence_row_ptr!(a0, b1);
                    let a1 = eval_iq3_s_blk_m1::<GATHER>(b1f, q0, q1, q2, q3, zero);
                    let b2f = fence_row_ptr!(a1, b2);
                    let a2 = eval_iq3_s_blk_m1::<GATHER>(b2f, q0, q1, q2, q3, zero);
                    let b3f = fence_row_ptr!(a2, b3);
                    let a3 = eval_iq3_s_blk_m1::<GATHER>(b3f, q0, q1, q2, q3, zero);
                    let tot4 = hsum256_4x_epi32(a0, a1, a2, a3);
                    let dh = [
                        (b0 as *const u16).read_unaligned(),
                        (b1 as *const u16).read_unaligned(),
                        (b2 as *const u16).read_unaligned(),
                        (b3 as *const u16).read_unaligned(),
                    ];
                    let d4 = _mm_mul_ps(
                        _mm_cvtph_ps(_mm_loadl_epi64(dh.as_ptr() as *const __m128i)),
                        _mm_set1_ps(yb.d),
                    );
                    sum4 = _mm_fmadd_ps(d4, _mm_cvtepi32_ps(tot4), sum4);
                }
                _mm_storeu_ps(out.add(r - row_start), sum4);
                r += 4;
            }
            while r < row_end {
                let row_sl = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
                *out.add(r - row_start) = dot_iq3_s_m1(row_sl, y);
                r += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y_rows/out_ptr bounds.
    pub unsafe fn matmul_iq3_s_mt(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        y_rows: &[&[BlockQ8K]],
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y_rows/out_ptr bounds.
        unsafe {
            let m = y_rows.len();
            let mut tmp = [0.0f32; 32];
            for r in row_start..row_end {
                let row_sl = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
                dot_iq3_s_mt(row_sl, y_rows, &mut tmp[..m]);
                for t in 0..m {
                    *out_ptr.add(t * out_stride + r) = tmp[t];
                }
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/packed/out_ptr bounds.
    pub unsafe fn matmul_iq3_s_packed_impl<const GATHER: bool>(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        packed: *const BlockQ8K,
        nb: usize,
        m_tok: usize,
        out_ptr: *mut f32,
        out_stride: usize,
        out_row_base: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/packed/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let zero_ps = _mm256_setzero_ps();
            let m_lo4 = _mm_set1_epi8(0x0f);
            let one8 = _mm_set1_epi8(1);
            let shuf_s01 = _mm256_setr_epi8(
                0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 2,
                1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3,
            );
            let shuf_s23 = _mm256_setr_epi8(
                4, 4, 4, 4, 6, 6, 6, 6, 4, 4, 4, 4, 6, 6, 6, 6,
                5, 5, 5, 5, 7, 7, 7, 7, 5, 5, 5, 5, 7, 7, 7, 7,
            );
            let mut sum0 = [0.0f32; MAX_PACKED_M];
            let zero_end = (m_tok + 7) & !7;
            for r in row_start..row_end {
                let w_ptr = mat_bytes.as_ptr().add(r * row_bytes);
                let mut z = 0usize;
                while z < zero_end {
                    _mm256_storeu_ps(sum0.as_mut_ptr().add(z), zero_ps);
                    z += 8;
                }
                for i in 0..nb {
                    let blk = w_ptr.add(i * 110);
                    if i + 4 < nb {
                        _mm_prefetch(w_ptr.add((i + 4) * 110) as *const i8, _MM_HINT_T1);
                    }
                    let wd = f16_to_f32_hw((blk as *const u16).read_unaligned());
                    let wd4 = _mm_set1_ps(wd);
                    let qs = blk.add(2);
                    let qh = blk.add(66);
                    let sg = blk.add(74);
                    let sc32 = (blk.add(106) as *const u32).read_unaligned();
                    let sr = _mm_cvtsi32_si128(sc32 as i32);
                    let s8 = _mm_unpacklo_epi8(
                        _mm_and_si128(sr, m_lo4),
                        _mm_and_si128(_mm_srli_epi16(sr, 4), m_lo4),
                    );
                    let scb = _mm256_broadcastsi128_si256(_mm_or_si128(_mm_add_epi8(s8, s8), one8));
                    let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(scb, shuf_s01));
                    let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(scb, shuf_s23));

                    let w0 = iq3s_gather16::<GATHER>(qs, (qh as *const u16).read_unaligned());
                    let w1 = iq3s_gather16::<GATHER>(qs.add(16), (qh.add(2) as *const u16).read_unaligned());
                    let w2 = iq3s_gather16::<GATHER>(qs.add(32), (qh.add(4) as *const u16).read_unaligned());
                    let w3 = iq3s_gather16::<GATHER>(qs.add(48), (qh.add(6) as *const u16).read_unaligned());
                    let m0 = (sg as *const u64).read_unaligned();
                    let m1 = (sg.add(8) as *const u64).read_unaligned();
                    let m2 = (sg.add(16) as *const u64).read_unaligned();
                    let m3 = (sg.add(24) as *const u64).read_unaligned();

                    let y_blk = packed.add(i * m_tok);
                    let eval1 = |yb: &BlockQ8K| -> __m256i {
                        let qp = yb.qs.as_ptr();
                        let q0 = _mm512_loadu_si512(qp as *const __m512i);
                        let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                        let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                        let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                        let acc = _mm512_add_epi32(
                            _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                            _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                        );
                        fold512_to_256(acc)
                    };
                    let mut t = 0usize;
                    while t + 4 <= m_tok {
                        let y0 = &*y_blk.add(t);
                        let y1 = &*y_blk.add(t + 1);
                        let y2 = &*y_blk.add(t + 2);
                        let y3 = &*y_blk.add(t + 3);
                        let s4 = hsum256_4x_epi32(eval1(y0), eval1(y1), eval1(y2), eval1(y3));
                        let d4 = _mm_set_ps(y3.d, y2.d, y1.d, y0.d);
                        let cur = _mm_loadu_ps(sum0.as_ptr().add(t));
                        _mm_storeu_ps(
                            sum0.as_mut_ptr().add(t),
                            _mm_fmadd_ps(_mm_mul_ps(wd4, d4), _mm_cvtepi32_ps(s4), cur),
                        );
                        t += 4;
                    }
                    while t < m_tok {
                        let y0 = &*y_blk.add(t);
                        let cur = *sum0.get_unchecked(t);
                        *sum0.get_unchecked_mut(t) =
                            (wd * y0.d).mul_add(hsum256_epi32(eval1(y0)) as f32, cur);
                        t += 1;
                    }
                }
                let ro = r - out_row_base;
                for t in 0..m_tok {
                    *out_ptr.add(t * out_stride + ro) = *sum0.get_unchecked(t);
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: caller ensures AVX-512 VNNI support and k < 4 within BlockIq3SR4.
    unsafe fn eval_iq3s_r4_m1_row<const GATHER: bool>(
        b: &BlockIq3SR4,
        k: usize,
        q0: __m512i,
        q1: __m512i,
        q2: __m512i,
        q3: __m512i,
        zero: __m512i,
    ) -> __m256i {
        // SAFETY: caller ensures AVX-512 VNNI support and k < 4 within BlockIq3SR4.
        unsafe {
            let qs = b.qs[k].as_ptr();
            let qh = b.qh[k].as_ptr();
            let sg = b.signs[k].as_ptr();
            let sc = &b.sc[k];

            let w0 = iq3s_gather16::<GATHER>(qs, (qh as *const u16).read_unaligned());
            let m0 = (sg as *const u64).read_unaligned();
            let mut sumi0 = dpwssd_epi32(
                zero,
                _mm512_maddubs_epi16(w0, _mm512_mask_sub_epi8(q0, m0, zero, q0)),
                pack_sc2_i16((2 * (sc[0] & 15) + 1) as i16, (2 * (sc[0] >> 4) + 1) as i16),
            );

            let w1 = iq3s_gather16::<GATHER>(qs.add(16), (qh.add(2) as *const u16).read_unaligned());
            let m1 = (sg.add(8) as *const u64).read_unaligned();
            let mut sumi1 = dpwssd_epi32(
                zero,
                _mm512_maddubs_epi16(w1, _mm512_mask_sub_epi8(q1, m1, zero, q1)),
                pack_sc2_i16((2 * (sc[1] & 15) + 1) as i16, (2 * (sc[1] >> 4) + 1) as i16),
            );

            let w2 = iq3s_gather16::<GATHER>(qs.add(32), (qh.add(4) as *const u16).read_unaligned());
            let m2 = (sg.add(16) as *const u64).read_unaligned();
            sumi0 = dpwssd_epi32(
                sumi0,
                _mm512_maddubs_epi16(w2, _mm512_mask_sub_epi8(q2, m2, zero, q2)),
                pack_sc2_i16((2 * (sc[2] & 15) + 1) as i16, (2 * (sc[2] >> 4) + 1) as i16),
            );

            let w3 = iq3s_gather16::<GATHER>(qs.add(48), (qh.add(6) as *const u16).read_unaligned());
            let m3 = (sg.add(24) as *const u64).read_unaligned();
            sumi1 = dpwssd_epi32(
                sumi1,
                _mm512_maddubs_epi16(w3, _mm512_mask_sub_epi8(q3, m3, zero, q3)),
                pack_sc2_i16((2 * (sc[3] & 15) + 1) as i16, (2 * (sc[3] >> 4) + 1) as i16),
            );
            fold512_to_256(_mm512_add_epi32(sumi0, sumi1))
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/y/out_at_r0 bounds.
    pub unsafe fn matmul_iq3_s_r4_m1<const GATHER: bool>(
        mat: *const BlockIq3SR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        y: *const BlockQ8K,
        out_at_r0: *mut f32,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/y/out_at_r0 bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let rg_start = row_start / 4;
            let rg_end = (row_end + 3) / 4;
            let total_blks = rg_end * nb;
            for rg in rg_start..rg_end {
                let r_base = rg * 4;
                let g = mat.add(rg * nb);
                let mut sum4 = _mm_setzero_ps();
                for i in 0..nb {
                    let b = &*g.add(i);
                    let blk_idx = rg * nb + i;
                    if blk_idx + 4 < total_blks {
                        let pf = mat.add(blk_idx + 4) as *const i8;
                        _mm_prefetch(pf, _MM_HINT_T1);
                        _mm_prefetch(pf.add(64), _MM_HINT_T1);
                        _mm_prefetch(pf.add(128), _MM_HINT_T1);
                        _mm_prefetch(pf.add(192), _MM_HINT_T1);
                        _mm_prefetch(pf.add(256), _MM_HINT_T1);
                        _mm_prefetch(pf.add(320), _MM_HINT_T1);
                        _mm_prefetch(pf.add(384), _MM_HINT_T1);
                    }
                    let yb = &*y.add(i);
                    let qp = yb.qs.as_ptr();
                    let q0 = _mm512_loadu_si512(qp as *const __m512i);
                    let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                    let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                    let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                    let wd4 = _mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i));
                    let d4 = _mm_mul_ps(wd4, _mm_set1_ps(yb.d));

                    let a0 = eval_iq3s_r4_m1_row::<GATHER>(b, 0, q0, q1, q2, q3, zero);
                    let b1 = &*fence_row_ptr!(a0, b as *const BlockIq3SR4);
                    let a1 = eval_iq3s_r4_m1_row::<GATHER>(b1, 1, q0, q1, q2, q3, zero);
                    let b2 = &*fence_row_ptr!(a1, b as *const BlockIq3SR4);
                    let a2 = eval_iq3s_r4_m1_row::<GATHER>(b2, 2, q0, q1, q2, q3, zero);
                    let b3 = &*fence_row_ptr!(a2, b as *const BlockIq3SR4);
                    let a3 = eval_iq3s_r4_m1_row::<GATHER>(b3, 3, q0, q1, q2, q3, zero);
                    let i4 = hsum_4x_epi32_256_to_m128(a0, a1, a2, a3);
                    sum4 = _mm_fmadd_ps(d4, _mm_cvtepi32_ps(i4), sum4);
                }
                store_r4_m1_slice(out_at_r0, r_base, row_start, row_end, sum4);
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
    pub unsafe fn matmul_iq3_s_r4_mt<const M: usize, const GATHER: bool>(
        mat: *const BlockIq3SR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        yp: *const BlockQ8K,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let zero256 = _mm256_setzero_si256();
            let m_lo4 = _mm_set1_epi8(0x0f);
            let one8 = _mm_set1_epi8(1);
            let shuf_s01 = _mm256_setr_epi8(
                0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 2,
                1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3,
            );
            let shuf_s23 = _mm256_setr_epi8(
                4, 4, 4, 4, 6, 6, 6, 6, 4, 4, 4, 4, 6, 6, 6, 6,
                5, 5, 5, 5, 7, 7, 7, 7, 5, 5, 5, 5, 7, 7, 7, 7,
            );

            let rg_start = row_start / 4;
            let rg_end = (row_end + 3) / 4;
            let total_blks = rg_end * nb;
            for rg in rg_start..rg_end {
                let r_base = rg * 4;
                let g = mat.add(rg * nb);
                let mut sum_lo = [_mm_setzero_ps(); 4];
                let mut sum_hi = [_mm_setzero_ps(); 4];
                for i in 0..nb {
                    let b = &*g.add(i);
                    let blk_idx = rg * nb + i;
                    if blk_idx + 3 < total_blks {
                        let pf = mat.add(blk_idx + 3) as *const i8;
                        _mm_prefetch(pf, _MM_HINT_T1);
                        _mm_prefetch(pf.add(64), _MM_HINT_T1);
                        _mm_prefetch(pf.add(128), _MM_HINT_T1);
                        _mm_prefetch(pf.add(192), _MM_HINT_T1);
                        _mm_prefetch(pf.add(256), _MM_HINT_T1);
                        _mm_prefetch(pf.add(320), _MM_HINT_T1);
                        _mm_prefetch(pf.add(384), _MM_HINT_T1);
                    }
                    let yb = yp.add(i * M);
                    let d_lo = _mm_set_ps(
                        if M > 3 { (*yb.add(3)).d } else { 0.0 },
                        if M > 2 { (*yb.add(2)).d } else { 0.0 },
                        (*yb.add(1)).d,
                        (*yb).d,
                    );
                    let d_hi = if M > 4 {
                        _mm_set_ps(
                            if M > 7 { (*yb.add(7)).d } else { 0.0 },
                            if M > 6 { (*yb.add(6)).d } else { 0.0 },
                            if M > 5 { (*yb.add(5)).d } else { 0.0 },
                            (*yb.add(4)).d,
                        )
                    } else {
                        _mm_setzero_ps()
                    };
                    let wd4 = _mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i));
                    let wd_k_arr = [
                        _mm_shuffle_ps(wd4, wd4, 0x00),
                        _mm_shuffle_ps(wd4, wd4, 0x55),
                        _mm_shuffle_ps(wd4, wd4, 0xaa),
                        _mm_shuffle_ps(wd4, wd4, 0xff),
                    ];

                    for k in 0..4 {
                        let mut yb_k = yb;
                        if M >= 3 {
                            core::arch::asm!("/* {0} */", inout(reg) yb_k, options(nomem, nostack, preserves_flags));
                        }
                        let sc32 = (b.sc[k].as_ptr() as *const u32).read_unaligned();
                        let sr = _mm_cvtsi32_si128(sc32 as i32);
                        let s8 = _mm_unpacklo_epi8(
                            _mm_and_si128(sr, m_lo4),
                            _mm_and_si128(_mm_srli_epi16(sr, 4), m_lo4),
                        );
                        let scb = _mm256_broadcastsi128_si256(_mm_or_si128(_mm_add_epi8(s8, s8), one8));
                        let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(scb, shuf_s01));
                        let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(scb, shuf_s23));

                        let qs = b.qs[k].as_ptr();
                        let qh = b.qh[k].as_ptr();
                        let sg = b.signs[k].as_ptr();
                        let w0 = iq3s_gather16::<GATHER>(qs, (qh as *const u16).read_unaligned());
                        let w1 = iq3s_gather16::<GATHER>(qs.add(16), (qh.add(2) as *const u16).read_unaligned());
                        let w2 = iq3s_gather16::<GATHER>(qs.add(32), (qh.add(4) as *const u16).read_unaligned());
                        let w3 = iq3s_gather16::<GATHER>(qs.add(48), (qh.add(6) as *const u16).read_unaligned());
                        let m0 = (sg as *const u64).read_unaligned();
                        let m1 = (sg.add(8) as *const u64).read_unaligned();
                        let m2 = (sg.add(16) as *const u64).read_unaligned();
                        let m3 = (sg.add(24) as *const u64).read_unaligned();

                        let eval_t = |t: usize| -> __m256i {
                            let qp = (*yb_k.add(t)).qs.as_ptr();
                            let q0 = _mm512_loadu_si512(qp as *const __m512i);
                            let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                            let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                            let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                            let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                            let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                            let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                            let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                            let az = _mm512_add_epi32(
                                _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                                _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                            );
                            fold512_to_256(az)
                        };

                        let wd_k = wd_k_arr[k];
                        let t0 = eval_t(0);
                        let t1 = eval_t(1);
                        let t2 = if M > 2 { eval_t(2) } else { zero256 };
                        let t3 = if M > 3 { eval_t(3) } else { zero256 };
                        let tot_lo = hsum256_4x_epi32(t0, t1, t2, t3);
                        sum_lo[k] = _mm_fmadd_ps(_mm_mul_ps(wd_k, d_lo), _mm_cvtepi32_ps(tot_lo), sum_lo[k]);

                        if M > 4 {
                            let t4 = eval_t(4);
                            let t5 = if M > 5 { eval_t(5) } else { zero256 };
                            let t6 = if M > 6 { eval_t(6) } else { zero256 };
                            let t7 = if M > 7 { eval_t(7) } else { zero256 };
                            let tot_hi = hsum256_4x_epi32(t4, t5, t6, t7);
                            sum_hi[k] = _mm_fmadd_ps(_mm_mul_ps(wd_k, d_hi), _mm_cvtepi32_ps(tot_hi), sum_hi[k]);
                        }
                    }
                }
                let (c0, c1, c2, c3) = transpose4_ps(sum_lo[0], sum_lo[1], sum_lo[2], sum_lo[3]);
                store_r4_row_group(out_ptr, out_stride, 0, r_base, row_start, row_end, c0);
                store_r4_row_group(out_ptr, out_stride, 1, r_base, row_start, row_end, c1);
                if M > 2 {
                    store_r4_row_group(out_ptr, out_stride, 2, r_base, row_start, row_end, c2);
                }
                if M > 3 {
                    store_r4_row_group(out_ptr, out_stride, 3, r_base, row_start, row_end, c3);
                }
                if M > 4 {
                    let (c4, c5, c6, c7) = transpose4_ps(sum_hi[0], sum_hi[1], sum_hi[2], sum_hi[3]);
                    store_r4_row_group(out_ptr, out_stride, 4, r_base, row_start, row_end, c4);
                    if M > 5 {
                        store_r4_row_group(out_ptr, out_stride, 5, r_base, row_start, row_end, c5);
                    }
                    if M > 6 {
                        store_r4_row_group(out_ptr, out_stride, 6, r_base, row_start, row_end, c6);
                    }
                    if M > 7 {
                        store_r4_row_group(out_ptr, out_stride, 7, r_base, row_start, row_end, c7);
                    }
                }
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
    pub unsafe fn matmul_iq3_s_r4_general<const GATHER: bool>(
        mat: *const BlockIq3SR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        yp: *const BlockQ8K,
        m_tok: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let zero_ps = _mm256_setzero_ps();
            let m_lo4 = _mm_set1_epi8(0x0f);
            let one8 = _mm_set1_epi8(1);
            let shuf_s01 = _mm256_setr_epi8(
                0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 2,
                1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3,
            );
            let shuf_s23 = _mm256_setr_epi8(
                4, 4, 4, 4, 6, 6, 6, 6, 4, 4, 4, 4, 6, 6, 6, 6,
                5, 5, 5, 5, 7, 7, 7, 7, 5, 5, 5, 5, 7, 7, 7, 7,
            );
            let rg_start = row_start / 4;
            let rg_end = (row_end + 3) / 4;
            let mut sum = [[0.0f32; 32]; 4];
            for rg in rg_start..rg_end {
                let r_base = rg * 4;
                let k0 = row_start.saturating_sub(r_base);
                let k1 = (row_end - r_base).min(4);
                let g = mat.add(rg * nb);
                for k in 0..4 {
                    let p = sum[k].as_mut_ptr();
                    _mm256_storeu_ps(p, zero_ps);
                    _mm256_storeu_ps(p.add(8), zero_ps);
                    _mm256_storeu_ps(p.add(16), zero_ps);
                    _mm256_storeu_ps(p.add(24), zero_ps);
                }
                for i in 0..nb {
                    let b = &*g.add(i);
                    let yb = yp.add(i * m_tok);
                    for k in k0..k1 {
                        let wd = f16_to_f32_hw(b.d[k]);
                        let wd4 = _mm_set1_ps(wd);
                        let sc32 = (b.sc[k].as_ptr() as *const u32).read_unaligned();
                        let sr = _mm_cvtsi32_si128(sc32 as i32);
                        let s8 = _mm_unpacklo_epi8(
                            _mm_and_si128(sr, m_lo4),
                            _mm_and_si128(_mm_srli_epi16(sr, 4), m_lo4),
                        );
                        let scb = _mm256_broadcastsi128_si256(_mm_or_si128(_mm_add_epi8(s8, s8), one8));
                        let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(scb, shuf_s01));
                        let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(scb, shuf_s23));

                        let qs = b.qs[k].as_ptr();
                        let qh = b.qh[k].as_ptr();
                        let sg = b.signs[k].as_ptr();
                        let w0 = iq3s_gather16::<GATHER>(qs, (qh as *const u16).read_unaligned());
                        let w1 = iq3s_gather16::<GATHER>(qs.add(16), (qh.add(2) as *const u16).read_unaligned());
                        let w2 = iq3s_gather16::<GATHER>(qs.add(32), (qh.add(4) as *const u16).read_unaligned());
                        let w3 = iq3s_gather16::<GATHER>(qs.add(48), (qh.add(6) as *const u16).read_unaligned());
                        let m0 = (sg as *const u64).read_unaligned();
                        let m1 = (sg.add(8) as *const u64).read_unaligned();
                        let m2 = (sg.add(16) as *const u64).read_unaligned();
                        let m3 = (sg.add(24) as *const u64).read_unaligned();

                        let eval1 = |yt: &BlockQ8K| -> __m256i {
                            let qp = yt.qs.as_ptr();
                            let q0 = _mm512_loadu_si512(qp as *const __m512i);
                            let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                            let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                            let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                            let dp0 = dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                            let dp1 = dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                            let dp2 = dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                            let dp3 = dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                            let az = _mm512_add_epi32(
                                _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                                _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                            );
                            fold512_to_256(az)
                        };
                        let mut t = 0usize;
                        while t + 4 <= m_tok {
                            let y0 = &*yb.add(t);
                            let y1 = &*yb.add(t + 1);
                            let y2 = &*yb.add(t + 2);
                            let y3 = &*yb.add(t + 3);
                            let tot4 = hsum256_4x_epi32(eval1(y0), eval1(y1), eval1(y2), eval1(y3));
                            let d4 = _mm_set_ps(y3.d, y2.d, y1.d, y0.d);
                            let cur = _mm_loadu_ps(sum[k].as_ptr().add(t));
                            _mm_storeu_ps(
                                sum[k].as_mut_ptr().add(t),
                                _mm_fmadd_ps(_mm_mul_ps(wd4, d4), _mm_cvtepi32_ps(tot4), cur),
                            );
                            t += 4;
                        }
                        while t < m_tok {
                            let y0 = &*yb.add(t);
                            let tot = hsum256_epi32(eval1(y0));
                            let cur = *sum[k].get_unchecked(t);
                            *sum[k].get_unchecked_mut(t) = (wd * y0.d).mul_add(tot as f32, cur);
                            t += 1;
                        }
                    }
                }
                for t in 0..m_tok {
                    for k in k0..k1 {
                        *out_ptr.add(t * out_stride + r_base + k) = *sum[k].get_unchecked(t);
                    }
                }
            }
        }
    }

    #[inline(always)]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/packed/out_ptr bounds.
    pub unsafe fn dispatch_iq3_s_r4<const GATHER: bool>(
        mat: *const BlockIq3SR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        packed: *const BlockQ8K,
        m: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/packed/out_ptr bounds.
        unsafe {
            match m {
                1 => matmul_iq3_s_r4_m1::<GATHER>(mat, nb, row_start, row_end, packed, out_ptr.add(row_start)),
                2 => matmul_iq3_s_r4_mt::<2, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                3 => matmul_iq3_s_r4_mt::<3, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                4 => matmul_iq3_s_r4_mt::<4, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                5 => matmul_iq3_s_r4_mt::<5, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                6 => matmul_iq3_s_r4_mt::<6, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                7 => matmul_iq3_s_r4_mt::<7, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                8 => matmul_iq3_s_r4_mt::<8, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                _ => matmul_iq3_s_r4_general::<GATHER>(mat, nb, row_start, row_end, packed, m, out_ptr, out_stride),
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX-512F/BW/VL + AVX2 support and qa_ptr/qb_ptr each point to 16 readable bytes.
    unsafe fn unpack64_mxfp4_biased(
        qa_ptr: *const u8,
        qb_ptr: *const u8,
        m0f: __m128i,
        lut512: __m512i,
    ) -> __m512i {
        // SAFETY: caller ensures AVX-512F/BW/VL + AVX2 support and qa_ptr/qb_ptr each point to 16 readable bytes.
        unsafe {
            let qa = _mm_loadu_si128(qa_ptr as *const __m128i);
            let qb = _mm_loadu_si128(qb_ptr as *const __m128i);
            let qa_lo = _mm_and_si128(qa, m0f);
            let qa_hi = _mm_and_si128(_mm_srli_epi16(qa, 4), m0f);
            let qb_lo = _mm_and_si128(qb, m0f);
            let qb_hi = _mm_and_si128(_mm_srli_epi16(qb, 4), m0f);
            let lo256 = _mm256_set_m128i(qa_hi, qa_lo);
            let hi256 = _mm256_set_m128i(qb_hi, qb_lo);
            let nibs = _mm512_inserti64x4(_mm512_castsi256_si512(lo256), hi256, 1);
            _mm512_shuffle_epi8(lut512, nibs)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX2 support and e_ptr points to 8 readable E8M0 exponent bytes.
    unsafe fn e8m0_8_to_fp32_half_avx2(e_ptr: *const u8) -> __m256 {
        // SAFETY: caller ensures AVX2 support and e_ptr points to 8 readable E8M0 exponent bytes.
        unsafe {
            let e8 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(e_ptr as *const __m128i));
            let one32 = _mm256_set1_epi32(1);
            let two32 = _mm256_set1_epi32(2);
            let c_0020 = _mm256_set1_epi32(0x0020_0000);
            let norm = _mm256_slli_epi32(_mm256_sub_epi32(e8, one32), 23);
            let sub = _mm256_sllv_epi32(c_0020, e8);
            let lt2 = _mm256_cmpgt_epi32(two32, e8);
            _mm256_castsi256_ps(_mm256_blendv_epi8(norm, sub, lt2))
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: caller ensures AVX-512 VNNI + AVX2 support and valid w0..w3, yb, zero, c12_i16.
    unsafe fn mxfp4_dot8_i32(
        w0: __m512i,
        w1: __m512i,
        w2: __m512i,
        w3: __m512i,
        yb: &BlockQ8K,
        zero: __m512i,
        c12_i16: __m256i,
    ) -> __m256i {
        // SAFETY: caller ensures AVX-512 VNNI + AVX2 support and valid w0..w3, yb, zero, c12_i16.
        unsafe {
            let qp = yb.qs.as_ptr();
            let dp0 = dpbusd_epi32(zero, w0, _mm512_loadu_si512(qp as *const __m512i));
            let dp1 = dpbusd_epi32(zero, w1, _mm512_loadu_si512(qp.add(64) as *const __m512i));
            let dp2 = dpbusd_epi32(zero, w2, _mm512_loadu_si512(qp.add(128) as *const __m512i));
            let dp3 = dpbusd_epi32(zero, w3, _mm512_loadu_si512(qp.add(192) as *const __m512i));
            let lo0123 = hsum_4x_epi32_256_to_m128(
                _mm512_castsi512_si256(dp0),
                _mm512_extracti64x4_epi64(dp0, 1),
                _mm512_castsi512_si256(dp1),
                _mm512_extracti64x4_epi64(dp1, 1),
            );
            let hi4567 = hsum_4x_epi32_256_to_m128(
                _mm512_castsi512_si256(dp2),
                _mm512_extracti64x4_epi64(dp2, 1),
                _mm512_castsi512_si256(dp3),
                _mm512_extracti64x4_epi64(dp3, 1),
            );
            let sum8 = _mm256_set_m128i(hi4567, lo0123);
            let bs16 = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);
            let bias8 = _mm256_madd_epi16(bs16, c12_i16);
            _mm256_sub_epi32(sum8, bias8)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: caller ensures AVX-512F/BW/VL + AVX2 support and blk256 points to 136 readable bytes (8 MXFP4 blocks).
    unsafe fn decode_mxfp4_raw_256(
        blk256: *const u8,
        m0f: __m128i,
        lut512: __m512i,
    ) -> (__m512i, __m512i, __m512i, __m512i, __m256) {
        // SAFETY: caller ensures AVX-512F/BW/VL + AVX2 support and blk256 points to 136 readable bytes (8 MXFP4 blocks).
        unsafe {
            let e_arr = [
                *blk256,
                *blk256.add(17),
                *blk256.add(34),
                *blk256.add(51),
                *blk256.add(68),
                *blk256.add(85),
                *blk256.add(102),
                *blk256.add(119),
            ];
            let d8 = e8m0_8_to_fp32_half_avx2(e_arr.as_ptr());
            let w0 = unpack64_mxfp4_biased(blk256.add(1), blk256.add(18), m0f, lut512);
            let w1 = unpack64_mxfp4_biased(blk256.add(35), blk256.add(52), m0f, lut512);
            let w2 = unpack64_mxfp4_biased(blk256.add(69), blk256.add(86), m0f, lut512);
            let w3 = unpack64_mxfp4_biased(blk256.add(103), blk256.add(120), m0f, lut512);
            (w0, w1, w2, w3, d8)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and raw_w spans y.len() * 136 bytes.
    pub unsafe fn dot_mxfp4_m1(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and raw_w spans y.len() * 136 bytes.
        unsafe {
            let nb = y.len();
            debug_assert_eq!(raw_w.len(), nb * 136);
            let zero = _mm512_setzero_si512();
            let m0f = _mm_set1_epi8(0x0f);
            let c12 = _mm256_set1_epi16(12);
            let lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(
                KVALUES_MXFP4_X2_BIASED_U8.as_ptr() as *const __m128i,
            ));
            let mut accumf = 0.0f32;
            let w_ptr = raw_w.as_ptr();
            for i in 0..nb {
                let blk = w_ptr.add(i * 136);
                if i + 4 < nb {
                    _mm_prefetch(w_ptr.add((i + 4) * 136) as *const i8, _MM_HINT_T1);
                }
                let yb = y.get_unchecked(i);
                let (w0, w1, w2, w3, d8) = decode_mxfp4_raw_256(blk, m0f, lut512);
                let s8 = mxfp4_dot8_i32(w0, w1, w2, w3, yb, zero, c12);
                let bsum = hsum_ps_256(_mm256_mul_ps(d8, _mm256_cvtepi32_ps(s8)));
                accumf = yb.d.mul_add(bsum, accumf);
            }
            accumf
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid raw_w/y_rows/out bounds.
    pub unsafe fn dot_mxfp4_mt(raw_w: &[u8], y_rows: &[&[BlockQ8K]], out: &mut [f32]) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid raw_w/y_rows/out bounds.
        unsafe {
            let m = y_rows.len();
            if m == 0 {
                return;
            }
            let nb = y_rows[0].len();
            debug_assert_eq!(raw_w.len(), nb * 136);
            let zero = _mm512_setzero_si512();
            let m0f = _mm_set1_epi8(0x0f);
            let c12 = _mm256_set1_epi16(12);
            let lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(
                KVALUES_MXFP4_X2_BIASED_U8.as_ptr() as *const __m128i,
            ));
            let mut accs = [0.0f32; 32];
            let w_ptr = raw_w.as_ptr();
            for i in 0..nb {
                let blk = w_ptr.add(i * 136);
                let (w0, w1, w2, w3, d8) = decode_mxfp4_raw_256(blk, m0f, lut512);
                for t in 0..m {
                    let yb = y_rows[t].get_unchecked(i);
                    let s8 = mxfp4_dot8_i32(w0, w1, w2, w3, yb, zero, c12);
                    let bsum = hsum_ps_256(_mm256_mul_ps(d8, _mm256_cvtepi32_ps(s8)));
                    accs[t] = yb.d.mul_add(bsum, accs[t]);
                }
            }
            for t in 0..m {
                out[t] = accs[t];
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y/out bounds.
    pub unsafe fn matmul_mxfp4_m1_2rows(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        y: &[BlockQ8K],
        out: *mut f32,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y/out bounds.
        unsafe {
            let nb = y.len();
            let zero = _mm512_setzero_si512();
            let m0f = _mm_set1_epi8(0x0f);
            let c12 = _mm256_set1_epi16(12);
            let lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(
                KVALUES_MXFP4_X2_BIASED_U8.as_ptr() as *const __m128i,
            ));
            let mut r = row_start;
            while r + 3 < row_end {
                let r0 = mat_bytes.as_ptr().add(r * row_bytes);
                let r1 = mat_bytes.as_ptr().add((r + 1) * row_bytes);
                let r2 = mat_bytes.as_ptr().add((r + 2) * row_bytes);
                let r3 = mat_bytes.as_ptr().add((r + 3) * row_bytes);
                let mut acc0 = 0.0f32;
                let mut acc1 = 0.0f32;
                let mut acc2 = 0.0f32;
                let mut acc3 = 0.0f32;
                for i in 0..nb {
                    let b0 = r0.add(i * 136);
                    let b1 = r1.add(i * 136);
                    let b2 = r2.add(i * 136);
                    let b3 = r3.add(i * 136);
                    if i + 4 < nb {
                        let off = (i + 4) * 136;
                        _mm_prefetch(r0.add(off) as *const i8, _MM_HINT_T1);
                        _mm_prefetch(r1.add(off) as *const i8, _MM_HINT_T1);
                        _mm_prefetch(r2.add(off) as *const i8, _MM_HINT_T1);
                        _mm_prefetch(r3.add(off) as *const i8, _MM_HINT_T1);
                    }
                    let yb = y.get_unchecked(i);
                    let (w0, w1, w2, w3, d8) = decode_mxfp4_raw_256(b0, m0f, lut512);
                    let s0 = mxfp4_dot8_i32(w0, w1, w2, w3, yb, zero, c12);
                    acc0 = yb.d.mul_add(hsum_ps_256(_mm256_mul_ps(d8, _mm256_cvtepi32_ps(s0))), acc0);
                    let (w0, w1, w2, w3, d8) = decode_mxfp4_raw_256(b1, m0f, lut512);
                    let s1 = mxfp4_dot8_i32(w0, w1, w2, w3, yb, zero, c12);
                    acc1 = yb.d.mul_add(hsum_ps_256(_mm256_mul_ps(d8, _mm256_cvtepi32_ps(s1))), acc1);
                    let (w0, w1, w2, w3, d8) = decode_mxfp4_raw_256(b2, m0f, lut512);
                    let s2 = mxfp4_dot8_i32(w0, w1, w2, w3, yb, zero, c12);
                    acc2 = yb.d.mul_add(hsum_ps_256(_mm256_mul_ps(d8, _mm256_cvtepi32_ps(s2))), acc2);
                    let (w0, w1, w2, w3, d8) = decode_mxfp4_raw_256(b3, m0f, lut512);
                    let s3 = mxfp4_dot8_i32(w0, w1, w2, w3, yb, zero, c12);
                    acc3 = yb.d.mul_add(hsum_ps_256(_mm256_mul_ps(d8, _mm256_cvtepi32_ps(s3))), acc3);
                }
                let base = r - row_start;
                *out.add(base) = acc0;
                *out.add(base + 1) = acc1;
                *out.add(base + 2) = acc2;
                *out.add(base + 3) = acc3;
                r += 4;
            }
            while r < row_end {
                let row_sl = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
                *out.add(r - row_start) = dot_mxfp4_m1(row_sl, y);
                r += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y_rows/out_ptr bounds.
    pub unsafe fn matmul_mxfp4_mt(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        y_rows: &[&[BlockQ8K]],
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y_rows/out_ptr bounds.
        unsafe {
            let m = y_rows.len();
            let mut tmp = [0.0f32; 32];
            for r in row_start..row_end {
                let row_sl = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
                dot_mxfp4_mt(row_sl, y_rows, &mut tmp[..m]);
                for t in 0..m {
                    *out_ptr.add(t * out_stride + r) = tmp[t];
                }
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/packed/out_ptr bounds.
    pub unsafe fn matmul_mxfp4_packed_impl(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        packed: *const BlockQ8K,
        nb: usize,
        m_tok: usize,
        out_ptr: *mut f32,
        out_stride: usize,
        out_row_base: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/packed/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let m0f = _mm_set1_epi8(0x0f);
            let c12 = _mm256_set1_epi16(12);
            let lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(
                KVALUES_MXFP4_X2_BIASED_U8.as_ptr() as *const __m128i,
            ));
            for r in row_start..row_end {
                let w_ptr = mat_bytes.as_ptr().add(r * row_bytes);
                let mut accs = [0.0f32; MAX_PACKED_M];
                for i in 0..nb {
                    let blk = w_ptr.add(i * 136);
                    if i + 4 < nb {
                        _mm_prefetch(w_ptr.add((i + 4) * 136) as *const i8, _MM_HINT_T1);
                    }
                    let (w0, w1, w2, w3, d8) = decode_mxfp4_raw_256(blk, m0f, lut512);
                    let y_blk = packed.add(i * m_tok);
                    for t in 0..m_tok {
                        let yb = &*y_blk.add(t);
                        let s8 = mxfp4_dot8_i32(w0, w1, w2, w3, yb, zero, c12);
                        let bsum = hsum_ps_256(_mm256_mul_ps(d8, _mm256_cvtepi32_ps(s8)));
                        accs[t] = yb.d.mul_add(bsum, accs[t]);
                    }
                }
                let ro = r - out_row_base;
                for t in 0..m_tok {
                    *out_ptr.add(t * out_stride + ro) = accs[t];
                }
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/y/out_at_r0 bounds.
    pub unsafe fn matmul_mxfp4_r4_m1(
        mat: *const BlockMxfp4R4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        y: *const BlockQ8K,
        out_at_r0: *mut f32,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/y/out_at_r0 bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let m0f = _mm_set1_epi8(0x0f);
            let c12 = _mm256_set1_epi16(12);
            let lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(
                KVALUES_MXFP4_X2_BIASED_U8.as_ptr() as *const __m128i,
            ));
            let rg_start = row_start / 4;
            let rg_end = (row_end + 3) / 4;
            let total_blks = rg_end * nb;
            for rg in rg_start..rg_end {
                let r_base = rg * 4;
                let g = mat.add(rg * nb);
                let mut acc0 = 0.0f32;
                let mut acc1 = 0.0f32;
                let mut acc2 = 0.0f32;
                let mut acc3 = 0.0f32;
                for i in 0..nb {
                    let b = &*g.add(i);
                    let blk_idx = rg * nb + i;
                    if blk_idx + 4 < total_blks {
                        let pf = mat.add(blk_idx + 4) as *const i8;
                        _mm_prefetch(pf, _MM_HINT_T1);
                        _mm_prefetch(pf.add(64), _MM_HINT_T1);
                        _mm_prefetch(pf.add(128), _MM_HINT_T1);
                        _mm_prefetch(pf.add(192), _MM_HINT_T1);
                        _mm_prefetch(pf.add(256), _MM_HINT_T1);
                        _mm_prefetch(pf.add(320), _MM_HINT_T1);
                        _mm_prefetch(pf.add(384), _MM_HINT_T1);
                        _mm_prefetch(pf.add(448), _MM_HINT_T1);
                        _mm_prefetch(pf.add(512), _MM_HINT_T1);
                    }
                    let yb = &*y.add(i);
                    let bs16 = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);
                    let bias8 = _mm256_madd_epi16(bs16, c12);
                    let qp = yb.qs.as_ptr();
                    let q0 = _mm512_loadu_si512(qp as *const __m512i);
                    let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                    let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                    let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);

                    macro_rules! mxfp4_r4_row {
                        ($k:expr, $acc:ident) => {
                            let qsp = b.qs[$k].as_ptr();
                            let d8 = e8m0_8_to_fp32_half_avx2(b.e[$k].as_ptr());
                            let w0 = unpack64_mxfp4_biased(qsp, qsp.add(16), m0f, lut512);
                            let w1 = unpack64_mxfp4_biased(qsp.add(32), qsp.add(48), m0f, lut512);
                            let w2 = unpack64_mxfp4_biased(qsp.add(64), qsp.add(80), m0f, lut512);
                            let w3 = unpack64_mxfp4_biased(qsp.add(96), qsp.add(112), m0f, lut512);
                            let dp0 = dpbusd_epi32(zero, w0, q0);
                            let dp1 = dpbusd_epi32(zero, w1, q1);
                            let dp2 = dpbusd_epi32(zero, w2, q2);
                            let dp3 = dpbusd_epi32(zero, w3, q3);
                            let lo0123 = hsum_4x_epi32_256_to_m128(
                                _mm512_castsi512_si256(dp0),
                                _mm512_extracti64x4_epi64(dp0, 1),
                                _mm512_castsi512_si256(dp1),
                                _mm512_extracti64x4_epi64(dp1, 1),
                            );
                            let hi4567 = hsum_4x_epi32_256_to_m128(
                                _mm512_castsi512_si256(dp2),
                                _mm512_extracti64x4_epi64(dp2, 1),
                                _mm512_castsi512_si256(dp3),
                                _mm512_extracti64x4_epi64(dp3, 1),
                            );
                            let s8 = _mm256_sub_epi32(_mm256_set_m128i(hi4567, lo0123), bias8);
                            let bsum = hsum_ps_256(_mm256_mul_ps(d8, _mm256_cvtepi32_ps(s8)));
                            $acc = yb.d.mul_add(bsum, $acc);
                        };
                    }
                    mxfp4_r4_row!(0, acc0);
                    mxfp4_r4_row!(1, acc1);
                    mxfp4_r4_row!(2, acc2);
                    mxfp4_r4_row!(3, acc3);
                }
                let sum4 = _mm_set_ps(acc3, acc2, acc1, acc0);
                store_r4_m1_slice(out_at_r0, r_base, row_start, row_end, sum4);
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
    pub unsafe fn matmul_mxfp4_r4_mt<const M: usize>(
        mat: *const BlockMxfp4R4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        yp: *const BlockQ8K,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let m0f = _mm_set1_epi8(0x0f);
            let c12 = _mm256_set1_epi16(12);
            let lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(
                KVALUES_MXFP4_X2_BIASED_U8.as_ptr() as *const __m128i,
            ));
            let rg_start = row_start / 4;
            let rg_end = (row_end + 3) / 4;
            let total_blks = rg_end * nb;
            for rg in rg_start..rg_end {
                let r_base = rg * 4;
                let g = mat.add(rg * nb);
                let mut accs = [[0.0f32; M]; 4];
                for i in 0..nb {
                    let b = &*g.add(i);
                    let blk_idx = rg * nb + i;
                    if blk_idx + 3 < total_blks {
                        let pf = mat.add(blk_idx + 3) as *const i8;
                        _mm_prefetch(pf, _MM_HINT_T1);
                        _mm_prefetch(pf.add(64), _MM_HINT_T1);
                        _mm_prefetch(pf.add(128), _MM_HINT_T1);
                        _mm_prefetch(pf.add(192), _MM_HINT_T1);
                        _mm_prefetch(pf.add(256), _MM_HINT_T1);
                        _mm_prefetch(pf.add(320), _MM_HINT_T1);
                        _mm_prefetch(pf.add(384), _MM_HINT_T1);
                        _mm_prefetch(pf.add(448), _MM_HINT_T1);
                    }
                    let yb_base = yp.add(i * M);
                    for k in 0..4 {
                        let qsp = b.qs[k].as_ptr();
                        let d8 = e8m0_8_to_fp32_half_avx2(b.e[k].as_ptr());
                        let w0 = unpack64_mxfp4_biased(qsp, qsp.add(16), m0f, lut512);
                        let w1 = unpack64_mxfp4_biased(qsp.add(32), qsp.add(48), m0f, lut512);
                        let w2 = unpack64_mxfp4_biased(qsp.add(64), qsp.add(80), m0f, lut512);
                        let w3 = unpack64_mxfp4_biased(qsp.add(96), qsp.add(112), m0f, lut512);
                        for t in 0..M {
                            let yb = &*yb_base.add(t);
                            let s8 = mxfp4_dot8_i32(w0, w1, w2, w3, yb, zero, c12);
                            let bsum = hsum_ps_256(_mm256_mul_ps(d8, _mm256_cvtepi32_ps(s8)));
                            accs[k][t] = yb.d.mul_add(bsum, accs[k][t]);
                        }
                    }
                }
                for t in 0..M {
                    let v = _mm_set_ps(accs[3][t], accs[2][t], accs[1][t], accs[0][t]);
                    store_r4_row_group(out_ptr, out_stride, t, r_base, row_start, row_end, v);
                }
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
    pub unsafe fn matmul_mxfp4_r4_general(
        mat: *const BlockMxfp4R4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        yp: *const BlockQ8K,
        m_tok: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
        unsafe {
            let zero = _mm512_setzero_si512();
            let m0f = _mm_set1_epi8(0x0f);
            let c12 = _mm256_set1_epi16(12);
            let lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(
                KVALUES_MXFP4_X2_BIASED_U8.as_ptr() as *const __m128i,
            ));
            let rg_start = row_start / 4;
            let rg_end = (row_end + 3) / 4;
            for rg in rg_start..rg_end {
                let r_base = rg * 4;
                let k0 = row_start.saturating_sub(r_base);
                let k1 = (row_end - r_base).min(4);
                let g = mat.add(rg * nb);
                let mut accs = [[0.0f32; MAX_PACKED_M]; 4];
                for i in 0..nb {
                    let b = &*g.add(i);
                    let yb_base = yp.add(i * m_tok);
                    for k in k0..k1 {
                        let qsp = b.qs[k].as_ptr();
                        let d8 = e8m0_8_to_fp32_half_avx2(b.e[k].as_ptr());
                        let w0 = unpack64_mxfp4_biased(qsp, qsp.add(16), m0f, lut512);
                        let w1 = unpack64_mxfp4_biased(qsp.add(32), qsp.add(48), m0f, lut512);
                        let w2 = unpack64_mxfp4_biased(qsp.add(64), qsp.add(80), m0f, lut512);
                        let w3 = unpack64_mxfp4_biased(qsp.add(96), qsp.add(112), m0f, lut512);
                        for t in 0..m_tok {
                            let yb = &*yb_base.add(t);
                            let s8 = mxfp4_dot8_i32(w0, w1, w2, w3, yb, zero, c12);
                            let bsum = hsum_ps_256(_mm256_mul_ps(d8, _mm256_cvtepi32_ps(s8)));
                            accs[k][t] = yb.d.mul_add(bsum, accs[k][t]);
                        }
                    }
                }
                for t in 0..m_tok {
                    for k in k0..k1 {
                        *out_ptr.add(t * out_stride + r_base + k) = accs[k][t];
                    }
                }
            }
        }
    }

    #[inline(always)]
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/packed/out_ptr bounds.
    pub unsafe fn dispatch_mxfp4_r4(
        mat: *const BlockMxfp4R4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        packed: *const BlockQ8K,
        m: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/packed/out_ptr bounds.
        unsafe {
            match m {
                1 => matmul_mxfp4_r4_m1(mat, nb, row_start, row_end, packed, out_ptr.add(row_start)),
                2 => matmul_mxfp4_r4_mt::<2>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                3 => matmul_mxfp4_r4_mt::<3>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                4 => matmul_mxfp4_r4_mt::<4>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                5 => matmul_mxfp4_r4_mt::<5>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                6 => matmul_mxfp4_r4_mt::<6>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                7 => matmul_mxfp4_r4_mt::<7>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                8 => matmul_mxfp4_r4_mt::<8>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
                _ => matmul_mxfp4_r4_general(mat, nb, row_start, row_end, packed, m, out_ptr, out_stride),
            }
        }
    }
}

pub struct Dsv41CpuPool {
    inner: PinnedWorkerPool,
}

impl Dsv41CpuPool {
    pub fn global(n_threads: usize) -> &'static Self {
        static POOL: OnceLock<Dsv41CpuPool> = OnceLock::new();
        POOL.get_or_init(|| Self::new(n_threads))
    }

    pub fn new(n_threads: usize) -> Self {
        let mut cfg = WorkerPoolConfig::from_env(n_threads);
        cfg.pin_main_core0 = true;
        cfg.idle_poll = Some(IdlePollHooks {
            has_work: repack_r4::has_idle_repack_work,
            run_one: repack_r4::run_one_idle_repack_chunk,
        });
        Self {
            inner: PinnedWorkerPool::with_config(cfg),
        }
    }

    #[inline]
    pub fn parallel_for<C: Sync>(&self, items: usize, ctx: &C, func: fn(&C, usize)) {
        self.inner.parallel_for(items, ctx, func);
    }

    #[inline]
    // SAFETY: caller ensures ctx_addr remains valid and unaliased until wait_bg() returns and no bg job overlaps.
    pub unsafe fn spawn_bg(&self, func: fn(&PoolRef, usize), ctx_addr: usize) {
        // SAFETY: caller upholds ctx_addr lifetime and exclusive access until wait_bg() returns.
        unsafe {
            self.inner.spawn_bg(func, ctx_addr);
        }
    }

    #[inline]
    pub fn wait_bg(&self) {
        self.inner.wait_bg();
    }

    #[inline]
    pub fn n_threads(&self) -> usize {
        self.inner.n_threads()
    }

    #[inline]
    pub fn wake_idle_workers(&self) {
        self.inner.wake_idle_workers();
    }

    pub fn run_bg_and_fg_iota_test(&self, len: usize) -> (Vec<usize>, Vec<usize>) {
        let mut out = vec![0usize; len];
        struct BgCtx {
            ptr: usize,
            len: usize,
        }
        fn bg_driver(pr: &PoolRef, ca: usize) {
            // SAFETY: BgCtx stays alive on caller's stack until wait_bg() completes.
            let c = unsafe { &*(ca as *const BgCtx) };
            pr.parallel_for_workers(c.len, c, |ctx, i| {
                // SAFETY: Each index i in 0..ctx.len is uniquely claimed by one worker thread.
                unsafe {
                    *(ctx.ptr as *mut usize).add(i) = i * 3 + 7;
                }
            });
        }
        let ctx = BgCtx {
            ptr: out.as_mut_ptr() as usize,
            len: out.len(),
        };
        // SAFETY: ctx and out remain alive and unaliased until self.wait_bg() returns below.
        unsafe {
            self.spawn_bg(bg_driver, (&ctx as *const BgCtx) as usize);
        }
        self.wait_bg();
        let after_bg = out.clone();
        self.parallel_for(out.len(), &ctx, |c, i| {
            // SAFETY: Each index i in 0..c.len is uniquely claimed by one worker thread.
            unsafe {
                *(c.ptr as *mut usize).add(i) += 1;
            }
        });
        (after_bg, out)
    }
}

pub fn eval_routed_expert_mt(
    pool: &Dsv41CpuPool,
    n_embd: usize,
    n_ff: usize,
    gate_ty: GgmlType,
    gate_exp_bytes: &[u8],
    up_ty: GgmlType,
    up_exp_bytes: &[u8],
    down_ty: GgmlType,
    down_exp_bytes: &[u8],
    clamp_limit: f32,
    y_in: &[Vec<BlockQ8K>],
    out_down: &mut [f32],
) {
    let m = y_in.len();
    assert!(m >= 1 && m <= 8);
    assert_eq!(out_down.len(), m * n_embd);

    let nb_in = n_embd / QK_K;
    let nb_ff = n_ff / QK_K;
    let gate_rb = gate_ty.nbytes(n_embd).expect("supported routed expert quant type");
    let up_rb = up_ty.nbytes(n_embd).expect("supported routed expert quant type");
    let down_rb = down_ty.nbytes(n_ff).expect("supported routed expert quant type");
    let y_refs: Vec<&[BlockQ8K]> = y_in.iter().map(|v| v.as_slice()).collect();

    let mut hidden = vec![0.0f32; m * n_ff];
    const RB: usize = 64;
    let n_gu_chunks = (n_ff + RB - 1) / RB;

    struct GuCtx<'a> {
        n_ff: usize,
        gate_ty: GgmlType,
        gate_bytes: &'a [u8],
        gate_rb: usize,
        up_ty: GgmlType,
        up_bytes: &'a [u8],
        up_rb: usize,
        y_refs: &'a [&'a [BlockQ8K]],
        clamp: f32,
        hidden_ptr: usize,
    }
    let gu_ctx = GuCtx {
        n_ff,
        gate_ty,
        gate_bytes: gate_exp_bytes,
        gate_rb,
        up_ty,
        up_bytes: up_exp_bytes,
        up_rb,
        y_refs: &y_refs,
        clamp: clamp_limit,
        hidden_ptr: hidden.as_mut_ptr() as usize,
    };

    pool.parallel_for(n_gu_chunks, &gu_ctx, |ctx, chunk_idx| {
        let r0 = chunk_idx * RB;
        let r1 = (r0 + RB).min(ctx.n_ff);
        let m = ctx.y_refs.len();
        let mut g_buf = [0.0f32; 8 * RB];
        let mut u_buf = [0.0f32; 8 * RB];
        for (i, r) in (r0..r1).enumerate() {
            let mut g_tmp = [0.0f32; 8];
            let mut u_tmp = [0.0f32; 8];
            dot_row_mt(
                ctx.gate_ty,
                &ctx.gate_bytes[r * ctx.gate_rb..(r + 1) * ctx.gate_rb],
                ctx.y_refs,
                &mut g_tmp[..m],
            );
            dot_row_mt(
                ctx.up_ty,
                &ctx.up_bytes[r * ctx.up_rb..(r + 1) * ctx.up_rb],
                ctx.y_refs,
                &mut u_tmp[..m],
            );
            for t in 0..m {
                g_buf[t * RB + i] = g_tmp[t];
                u_buf[t * RB + i] = u_tmp[t];
            }
        }
        let hid_base = ctx.hidden_ptr as *mut f32;
        for t in 0..m {
            for (i, r) in (r0..r1).enumerate() {
                let gv = g_buf[t * RB + i];
                let uv = u_buf[t * RB + i].clamp(-ctx.clamp, ctx.clamp);
                let sig = 1.0f32 / (1.0f32 + (-gv).exp());
                let silu = (gv * sig).min(ctx.clamp);
                // SAFETY: each worker owns disjoint row chunk r0..r1 within hidden (m * n_ff).
                unsafe {
                    *hid_base.add(t * ctx.n_ff + r) = silu * uv;
                }
            }
        }
    });

    let mut q_hid = vec![vec![BlockQ8K::default(); nb_ff]; m];
    for t in 0..m {
        crate::quants::quantize_row_q8_k(&hidden[t * n_ff..(t + 1) * n_ff], &mut q_hid[t]);
    }
    let yh_refs: Vec<&[BlockQ8K]> = q_hid.iter().map(|v| v.as_slice()).collect();

    struct DownCtx<'a> {
        n_embd: usize,
        down_ty: GgmlType,
        down_bytes: &'a [u8],
        down_rb: usize,
        yh_refs: &'a [&'a [BlockQ8K]],
        out_ptr: usize,
    }
    let d_ctx = DownCtx {
        n_embd,
        down_ty,
        down_bytes: down_exp_bytes,
        down_rb,
        yh_refs: &yh_refs,
        out_ptr: out_down.as_mut_ptr() as usize,
    };
    let n_d_chunks = (n_embd + RB - 1) / RB;
    pool.parallel_for(n_d_chunks, &d_ctx, |ctx, chunk_idx| {
        let r0 = chunk_idx * RB;
        let r1 = (r0 + RB).min(ctx.n_embd);
        let m = ctx.yh_refs.len();
        let out_base = ctx.out_ptr as *mut f32;
        let mut tmp = [0.0f32; 8];
        for r in r0..r1 {
            dot_row_mt(
                ctx.down_ty,
                &ctx.down_bytes[r * ctx.down_rb..(r + 1) * ctx.down_rb],
                ctx.yh_refs,
                &mut tmp[..m],
            );
            for t in 0..m {
                // SAFETY: each worker owns disjoint row chunk r0..r1 within out_down (m * n_embd).
                unsafe {
                    *out_base.add(t * ctx.n_embd + r) = tmp[t];
                }
            }
        }
    });
    let _ = (nb_in, QK_K);
}
