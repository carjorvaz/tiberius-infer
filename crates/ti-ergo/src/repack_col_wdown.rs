use ti_format::gguf::GgmlType;

use crate::quants::{
    dequantize_row_any, dot_iq2_xs_q8_k_scalar, dot_iq2_xxs_q8_k_scalar, dot_q4_k_q8_k_scalar,
    dot_q8_0_q8_1_scalar, f16_to_f32, quantize_row_q8_0, quantize_row_q8_1, quantize_row_q8_k,
    BlockQ8K, BlockQ8_1, QK8_0, QK8_1, QK_K,
};

pub const R4_GROUP_ROWS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErgoExpertQuant {
    F32,
    F16,
    Bf16,
    Q8_0,
    Q4K,
    Iq2Xxs,
    Iq2Xs,
}

impl ErgoExpertQuant {
    pub fn from_ggml(ty: GgmlType) -> Result<Self, String> {
        match ty {
            GgmlType::F32 => Ok(Self::F32),
            GgmlType::F16 => Ok(Self::F16),
            GgmlType::BF16 => Ok(Self::Bf16),
            GgmlType::Q8_0 => Ok(Self::Q8_0),
            GgmlType::Q4_K => Ok(Self::Q4K),
            GgmlType::IQ2_XXS => Ok(Self::Iq2Xxs),
            GgmlType::IQ2_XS => Ok(Self::Iq2Xs),
            other => Err(format!("ergo unsupported expert quant {other:?}")),
        }
    }

    #[inline]
    pub const fn ggml_type(self) -> GgmlType {
        match self {
            Self::F32 => GgmlType::F32,
            Self::F16 => GgmlType::F16,
            Self::Bf16 => GgmlType::BF16,
            Self::Q8_0 => GgmlType::Q8_0,
            Self::Q4K => GgmlType::Q4_K,
            Self::Iq2Xxs => GgmlType::IQ2_XXS,
            Self::Iq2Xs => GgmlType::IQ2_XS,
        }
    }

    #[inline]
    pub const fn block_elems_and_bytes(self) -> (usize, usize) {
        self.ggml_type().block_info()
    }
}

#[derive(Clone, Debug)]
pub struct R4RowMatrix {
    pub ty: ErgoExpertQuant,
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
    pub block_bytes: usize,
    pub n_blocks_per_row: usize,
    pub data: Vec<u8>,
}

impl R4RowMatrix {
    pub fn from_row_major(
        ty: GgmlType,
        raw_row_major: &[u8],
        rows: usize,
        cols: usize,
    ) -> Result<Self, String> {
        let eq = ErgoExpertQuant::from_ggml(ty)?;
        let (blk_elems, blk_bytes) = eq.block_elems_and_bytes();
        if rows == 0 || cols == 0 || cols % blk_elems != 0 {
            return Err(format!(
                "invalid R4RowMatrix shape rows={rows} cols={cols} for {ty:?} (blk_elems={blk_elems})"
            ));
        }
        let nb = cols / blk_elems;
        let row_bytes = nb
            .checked_mul(blk_bytes)
            .ok_or_else(|| "R4RowMatrix row_bytes overflow".to_string())?;
        let total = rows
            .checked_mul(row_bytes)
            .ok_or_else(|| "R4RowMatrix total bytes overflow".to_string())?;
        if raw_row_major.len() != total {
            return Err(format!(
                "R4RowMatrix raw len {} != expected {total}",
                raw_row_major.len()
            ));
        }

        let mut data = vec![0u8; total];
        let full_groups = rows / R4_GROUP_ROWS;
        for g in 0..full_groups {
            let group_base = g * R4_GROUP_ROWS * row_bytes;
            for b in 0..nb {
                for r in 0..R4_GROUP_ROWS {
                    let src_row = g * R4_GROUP_ROWS + r;
                    let src_off = src_row * row_bytes + b * blk_bytes;
                    let dst_off = group_base + (b * R4_GROUP_ROWS + r) * blk_bytes;
                    data[dst_off..dst_off + blk_bytes]
                        .copy_from_slice(&raw_row_major[src_off..src_off + blk_bytes]);
                }
            }
        }
        let rem_start = full_groups * R4_GROUP_ROWS;
        if rem_start < rows {
            let off = rem_start * row_bytes;
            data[off..].copy_from_slice(&raw_row_major[off..]);
        }

        Ok(Self {
            ty: eq,
            rows,
            cols,
            row_bytes,
            block_bytes: blk_bytes,
            n_blocks_per_row: nb,
            data,
        })
    }

    pub fn unrepack_to_row_major(&self) -> Vec<u8> {
        let mut out = vec![0u8; self.data.len()];
        let full_groups = self.rows / R4_GROUP_ROWS;
        for g in 0..full_groups {
            let group_base = g * R4_GROUP_ROWS * self.row_bytes;
            for b in 0..self.n_blocks_per_row {
                for r in 0..R4_GROUP_ROWS {
                    let dst_row = g * R4_GROUP_ROWS + r;
                    let dst_off = dst_row * self.row_bytes + b * self.block_bytes;
                    let src_off = group_base + (b * R4_GROUP_ROWS + r) * self.block_bytes;
                    out[dst_off..dst_off + self.block_bytes]
                        .copy_from_slice(&self.data[src_off..src_off + self.block_bytes]);
                }
            }
        }
        let rem_start = full_groups * R4_GROUP_ROWS;
        if rem_start < self.rows {
            let off = rem_start * self.row_bytes;
            out[off..].copy_from_slice(&self.data[off..]);
        }
        out
    }

    pub fn extract_row_bytes(&self, row: usize, dst: &mut [u8]) {
        assert!(row < self.rows);
        assert_eq!(dst.len(), self.row_bytes);
        let full_groups = self.rows / R4_GROUP_ROWS;
        let g = row / R4_GROUP_ROWS;
        if g < full_groups {
            let r = row % R4_GROUP_ROWS;
            let group_base = g * R4_GROUP_ROWS * self.row_bytes;
            for b in 0..self.n_blocks_per_row {
                let src_off = group_base + (b * R4_GROUP_ROWS + r) * self.block_bytes;
                let dst_off = b * self.block_bytes;
                dst[dst_off..dst_off + self.block_bytes]
                    .copy_from_slice(&self.data[src_off..src_off + self.block_bytes]);
            }
        } else {
            let src_off = row * self.row_bytes;
            dst.copy_from_slice(&self.data[src_off..src_off + self.row_bytes]);
        }
    }

    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(out.len(), self.rows);

        match self.ty {
            ErgoExpertQuant::F32 => {
                let mut row_buf = vec![0u8; self.row_bytes];
                let mut w_f32 = vec![0.0f32; self.cols];
                for r in 0..self.rows {
                    self.extract_row_bytes(r, &mut row_buf);
                    for (dst, ch) in w_f32.iter_mut().zip(row_buf.chunks_exact(4)) {
                        *dst = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    }
                    out[r] = dot_f32_slice(&w_f32, x);
                }
            }
            ErgoExpertQuant::F16 | ErgoExpertQuant::Bf16 => {
                let mut row_buf = vec![0u8; self.row_bytes];
                let mut w_f32 = vec![0.0f32; self.cols];
                let gg = self.ty.ggml_type();
                for r in 0..self.rows {
                    self.extract_row_bytes(r, &mut row_buf);
                    let _ = dequantize_row_any(gg, &row_buf, &mut w_f32);
                    out[r] = dot_f32_slice(&w_f32, x);
                }
            }
            ErgoExpertQuant::Q8_0 => {
                let mut q8_1 = vec![BlockQ8_1::default(); self.cols / QK8_1];
                quantize_row_q8_1(x, &mut q8_1);
                let mut row_buf = vec![0u8; self.row_bytes];
                for r in 0..self.rows {
                    self.extract_row_bytes(r, &mut row_buf);
                    out[r] = dot_q8_0_q8_1_scalar(&row_buf, &q8_1);
                }
            }
            ErgoExpertQuant::Q4K => {
                let mut q8_k = vec![BlockQ8K::default(); self.cols / QK_K];
                quantize_row_q8_k(x, &mut q8_k);
                let mut row_buf = vec![0u8; self.row_bytes];
                for r in 0..self.rows {
                    self.extract_row_bytes(r, &mut row_buf);
                    out[r] = dot_q4_k_q8_k_scalar(&row_buf, &q8_k);
                }
            }
            ErgoExpertQuant::Iq2Xxs => {
                let mut q8_k = vec![BlockQ8K::default(); self.cols / QK_K];
                quantize_row_q8_k(x, &mut q8_k);
                let mut row_buf = vec![0u8; self.row_bytes];
                for r in 0..self.rows {
                    self.extract_row_bytes(r, &mut row_buf);
                    out[r] = dot_iq2_xxs_q8_k_scalar(&row_buf, &q8_k);
                }
            }
            ErgoExpertQuant::Iq2Xs => {
                let mut q8_k = vec![BlockQ8K::default(); self.cols / QK_K];
                quantize_row_q8_k(x, &mut q8_k);
                let mut row_buf = vec![0u8; self.row_bytes];
                for r in 0..self.rows {
                    self.extract_row_bytes(r, &mut row_buf);
                    out[r] = dot_iq2_xs_q8_k_scalar(&row_buf, &q8_k);
                }
            }
        }
    }
}

#[inline]
pub fn dot_f32_slice(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if ti_moe::isa::has_cascadelake_vnni() {
        // SAFETY: has_cascadelake_vnni verifies AVX-512F/DQ and slices have equal length.
        return unsafe { dot_f32_avx512(a, b) };
    }
    let mut sum = 0.0f64;
    for i in 0..a.len() {
        sum += (a[i] as f64) * (b[i] as f64);
    }
    sum as f32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
// SAFETY: Caller verifies AVX-512F/DQ support and a.len() == b.len().
unsafe fn dot_f32_avx512(a: &[f32], b: &[f32]) -> f32 {
    use core::arch::x86_64::*;

    let n = a.len();
    // SAFETY: Caller guarantees AVX-512F/DQ support and a.len() == b.len().
    unsafe {
        let mut acc = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            let va = _mm512_loadu_ps(a.as_ptr().add(i));
            let vb = _mm512_loadu_ps(b.as_ptr().add(i));
            acc = _mm512_fmadd_ps(va, vb, acc);
            i += 16;
        }
        let lo = _mm512_castps512_ps256(acc);
        let hi = _mm512_extractf32x8_ps(acc, 1);
        let s256 = _mm256_add_ps(lo, hi);
        let s128 = _mm_add_ps(_mm256_castps256_ps128(s256), _mm256_extractf128_ps(s256, 1));
        let s64 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
        let s32 = _mm_add_ss(s64, _mm_shuffle_ps(s64, s64, 1));
        let mut sum = _mm_cvtss_f32(s32);
        while i < n {
            sum += *a.get_unchecked(i) * *b.get_unchecked(i);
            i += 1;
        }
        sum
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColMajorStorage {
    F32,
    Q8_0,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SparseWDownStats {
    pub total_cols: usize,
    pub active_cols: usize,
    pub skipped_cols: usize,
    pub bytes_read: usize,
    pub dense_bytes: usize,
}

#[derive(Clone, Debug)]
pub enum ColMajorPayload {
    F32(Vec<f32>),
    Q8_0(Vec<u8>),
}

#[derive(Clone, Debug)]
pub struct ColMajorWDown {
    pub out_dim: usize,
    pub inter_dim: usize,
    pub col_bytes: usize,
    pub payload: ColMajorPayload,
}

impl ColMajorWDown {
    pub fn from_row_major_quant(
        ty: GgmlType,
        raw_row_major: &[u8],
        out_dim: usize,
        inter_dim: usize,
        storage: ColMajorStorage,
    ) -> Result<Self, String> {
        if out_dim == 0 || inter_dim == 0 {
            return Err(format!(
                "invalid ColMajorWDown dims out_dim={out_dim} inter_dim={inter_dim}"
            ));
        }
        if storage == ColMajorStorage::Q8_0 && out_dim % QK8_0 != 0 {
            return Err(format!(
                "ColMajorStorage::Q8_0 requires out_dim ({out_dim}) % {QK8_0} == 0"
            ));
        }
        let row_bytes = ty.nbytes(inter_dim).map_err(|e| e.to_string())?;
        let expected = out_dim
            .checked_mul(row_bytes)
            .ok_or_else(|| "ColMajorWDown input size overflow".to_string())?;
        if raw_row_major.len() != expected {
            return Err(format!(
                "ColMajorWDown raw len {} != expected {expected}",
                raw_row_major.len()
            ));
        }

        let mut col_major_f32 = vec![0.0f32; inter_dim * out_dim];
        let mut row_f32 = vec![0.0f32; inter_dim];
        for r in 0..out_dim {
            let raw_row = &raw_row_major[r * row_bytes..(r + 1) * row_bytes];
            dequantize_row_any(ty, raw_row, &mut row_f32)?;
            for c in 0..inter_dim {
                col_major_f32[c * out_dim + r] = row_f32[c];
            }
        }

        match storage {
            ColMajorStorage::F32 => Ok(Self {
                out_dim,
                inter_dim,
                col_bytes: out_dim * 4,
                payload: ColMajorPayload::F32(col_major_f32),
            }),
            ColMajorStorage::Q8_0 => {
                let col_bytes = (out_dim / QK8_0) * 34;
                let mut q_buf = vec![0u8; inter_dim * col_bytes];
                for c in 0..inter_dim {
                    let col_src = &col_major_f32[c * out_dim..(c + 1) * out_dim];
                    let col_dst = &mut q_buf[c * col_bytes..(c + 1) * col_bytes];
                    quantize_row_q8_0(col_src, col_dst);
                }
                Ok(Self {
                    out_dim,
                    inter_dim,
                    col_bytes,
                    payload: ColMajorPayload::Q8_0(q_buf),
                })
            }
        }
    }

    pub fn from_dense_col_major_f32(
        col_major_f32: Vec<f32>,
        out_dim: usize,
        inter_dim: usize,
    ) -> Result<Self, String> {
        if out_dim == 0 || inter_dim == 0 || col_major_f32.len() != out_dim * inter_dim {
            return Err(format!(
                "invalid dense col-major buffer len {} for {out_dim}x{inter_dim}",
                col_major_f32.len()
            ));
        }
        Ok(Self {
            out_dim,
            inter_dim,
            col_bytes: out_dim * 4,
            payload: ColMajorPayload::F32(col_major_f32),
        })
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.inter_dim * self.col_bytes
    }

    pub fn collect_active_columns(h: &[f32], threshold: f32, active: &mut Vec<usize>) {
        active.clear();
        for (j, &v) in h.iter().enumerate() {
            if v > threshold {
                active.push(j);
            }
        }
    }

    pub fn sparse_matvec_into(&self, h: &[f32], out: &mut [f32]) -> SparseWDownStats {
        assert_eq!(h.len(), self.inter_dim);
        assert_eq!(out.len(), self.out_dim);
        out.fill(0.0);

        let mut active_cols = 0usize;
        match &self.payload {
            ColMajorPayload::F32(cols_f32) => {
                for (j, &hj) in h.iter().enumerate() {
                    if hj <= 0.0 {
                        continue;
                    }
                    active_cols += 1;
                    let col = &cols_f32[j * self.out_dim..(j + 1) * self.out_dim];
                    axpy_f32_slice(out, col, hj);
                }
            }
            ColMajorPayload::Q8_0(cols_q8) => {
                let nb = self.out_dim / QK8_0;
                for (j, &hj) in h.iter().enumerate() {
                    if hj <= 0.0 {
                        continue;
                    }
                    active_cols += 1;
                    let col = &cols_q8[j * self.col_bytes..(j + 1) * self.col_bytes];
                    axpy_q8_0_col(out, col, nb, hj);
                }
            }
        }

        SparseWDownStats {
            total_cols: self.inter_dim,
            active_cols,
            skipped_cols: self.inter_dim - active_cols,
            bytes_read: active_cols * self.col_bytes,
            dense_bytes: self.total_bytes(),
        }
    }
}

#[inline]
pub fn axpy_f32_slice(dst: &mut [f32], src: &[f32], alpha: f32) {
    assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    if ti_moe::isa::has_cascadelake_vnni() {
        // SAFETY: has_cascadelake_vnni verifies AVX-512F and dst/src lengths are equal.
        unsafe { axpy_f32_avx512(dst, src, alpha) };
        return;
    }
    for i in 0..dst.len() {
        dst[i] += alpha * src[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
// SAFETY: Caller verifies AVX-512F support and dst.len() == src.len().
unsafe fn axpy_f32_avx512(dst: &mut [f32], src: &[f32], alpha: f32) {
    use core::arch::x86_64::*;

    let n = dst.len();
    // SAFETY: Caller guarantees AVX-512F support and dst.len() == src.len().
    unsafe {
        let va = _mm512_set1_ps(alpha);
        let mut i = 0usize;
        while i + 16 <= n {
            let vd = _mm512_loadu_ps(dst.as_ptr().add(i));
            let vs = _mm512_loadu_ps(src.as_ptr().add(i));
            let vr = _mm512_fmadd_ps(va, vs, vd);
            _mm512_storeu_ps(dst.as_mut_ptr().add(i), vr);
            i += 16;
        }
        while i < n {
            *dst.get_unchecked_mut(i) += alpha * *src.get_unchecked(i);
            i += 1;
        }
    }
}

#[inline]
fn axpy_q8_0_col(dst: &mut [f32], col_q8: &[u8], nb: usize, alpha: f32) {
    #[cfg(target_arch = "x86_64")]
    if ti_moe::isa::has_cascadelake_vnni() {
        // SAFETY: has_cascadelake_vnni verifies AVX-512F/BW/VL/DQ and dst/col_q8 bounds match nb.
        unsafe { axpy_q8_0_col_avx512(dst, col_q8, nb, alpha) };
        return;
    }
    for b in 0..nb {
        let blk = &col_q8[b * 34..(b + 1) * 34];
        let scale = alpha * f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let base = b * QK8_0;
        for j in 0..QK8_0 {
            dst[base + j] += scale * (blk[2 + j] as i8 as f32);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
// SAFETY: Caller verifies AVX-512F/BW/VL/DQ and dst.len() == nb * 32, col_q8.len() == nb * 34.
unsafe fn axpy_q8_0_col_avx512(dst: &mut [f32], col_q8: &[u8], nb: usize, alpha: f32) {
    use core::arch::x86_64::*;

    // SAFETY: Caller guarantees AVX-512F/BW/VL/DQ and dst.len() == nb * 32, col_q8.len() == nb * 34.
    unsafe {
        for b in 0..nb {
            let blk_ptr = col_q8.as_ptr().add(b * 34);
            let d_bits = u16::from_le_bytes([*blk_ptr, *blk_ptr.add(1)]);
            let scale = alpha * f16_to_f32(d_bits);
            let v_scale = _mm512_set1_ps(scale);
            let qs_ptr = blk_ptr.add(2);

            let q0_i8 = _mm_loadu_si128(qs_ptr as *const __m128i);
            let q1_i8 = _mm_loadu_si128(qs_ptr.add(16) as *const __m128i);
            let q0_f32 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0_i8));
            let q1_f32 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1_i8));

            let dst_ptr = dst.as_mut_ptr().add(b * QK8_0);
            let d0 = _mm512_loadu_ps(dst_ptr);
            let d1 = _mm512_loadu_ps(dst_ptr.add(16));
            _mm512_storeu_ps(dst_ptr, _mm512_fmadd_ps(v_scale, q0_f32, d0));
            _mm512_storeu_ps(dst_ptr.add(16), _mm512_fmadd_ps(v_scale, q1_f32, d1));
        }
    }
}
