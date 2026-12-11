use ti_cpu::worker_pool::PinnedWorkerPool;
use ti_format::gguf::GgmlType;
use ti_moe::isa::align256;

use crate::quants::{
    dequantize_row_any, dot_iq2_xs_q8_k_scalar, dot_iq2_xxs_q8_k_scalar, dot_iq3_s_q8_k_scalar,
    dot_iq4_xs_q8_k_scalar, dot_q4_k_q8_k_scalar, dot_q8_0_q8_1_scalar, quantize_row_q8_1,
    quantize_row_q8_k, BlockQ8K, BlockQ8_1, QK8_1, QK_K,
};

pub const R4_GROUP_ROWS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Glm53Quant {
    F32,
    F16,
    Bf16,
    Q8_0,
    Q4K,
    Iq2Xxs,
    Iq2Xs,
    Iq3S,
    Iq4Xs,
}

impl Glm53Quant {
    pub fn from_ggml(ty: GgmlType) -> Result<Self, String> {
        match ty {
            GgmlType::F32 => Ok(Self::F32),
            GgmlType::F16 => Ok(Self::F16),
            GgmlType::BF16 => Ok(Self::Bf16),
            GgmlType::Q8_0 => Ok(Self::Q8_0),
            GgmlType::Q4_K => Ok(Self::Q4K),
            GgmlType::IQ2_XXS => Ok(Self::Iq2Xxs),
            GgmlType::IQ2_XS => Ok(Self::Iq2Xs),
            GgmlType::IQ3_S => Ok(Self::Iq3S),
            GgmlType::IQ4_XS => Ok(Self::Iq4Xs),
            other => Err(format!("glm53 unsupported quant {other:?}")),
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
            Self::Iq3S => GgmlType::IQ3_S,
            Self::Iq4Xs => GgmlType::IQ4_XS,
        }
    }

    #[inline]
    pub const fn block_elems_and_bytes(self) -> (usize, usize) {
        self.ggml_type().block_info()
    }
}

#[derive(Clone, Debug)]
pub struct R4Matrix {
    pub ty: Glm53Quant,
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
    pub block_bytes: usize,
    pub n_blocks_per_row: usize,
    pub aligned_arena_bytes: usize,
    pub data: Vec<u8>,
}

struct SyncMutPtr<T>(*mut T);

// SAFETY: Parallel workers write strictly disjoint output rows under parallel_for.
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}

impl R4Matrix {
    pub fn from_row_major(
        ty: GgmlType,
        raw_row_major: &[u8],
        rows: usize,
        cols: usize,
    ) -> Result<Self, String> {
        let q = Glm53Quant::from_ggml(ty)?;
        let (blk_elems, blk_bytes) = q.block_elems_and_bytes();
        if rows == 0 || cols == 0 || cols % blk_elems != 0 {
            return Err(format!(
                "invalid R4Matrix shape rows={rows} cols={cols} for {ty:?} (blk_elems={blk_elems})"
            ));
        }
        let nb = cols / blk_elems;
        let row_bytes = nb
            .checked_mul(blk_bytes)
            .ok_or_else(|| "R4Matrix row_bytes overflow".to_string())?;
        let total = rows
            .checked_mul(row_bytes)
            .ok_or_else(|| "R4Matrix total bytes overflow".to_string())?;
        if raw_row_major.len() != total {
            return Err(format!(
                "R4Matrix raw len {} != expected {total}",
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
            ty: q,
            rows,
            cols,
            row_bytes,
            block_bytes: blk_bytes,
            n_blocks_per_row: nb,
            aligned_arena_bytes: align256(total),
            data,
        })
    }

    pub fn from_f32_slice(vals: &[f32], rows: usize, cols: usize) -> Result<Self, String> {
        if vals.len() != rows * cols {
            return Err(format!(
                "R4Matrix::from_f32_slice len {} != {}*{}",
                vals.len(),
                rows,
                cols
            ));
        }
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        Self::from_row_major(GgmlType::F32, &raw, rows, cols)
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

    fn eval_row(&self, row: usize, x: &[f32], q8_1: &[BlockQ8_1], q8_k: &[BlockQ8K], row_buf: &mut [u8], w_f32: &mut [f32]) -> f32 {
        self.extract_row_bytes(row, row_buf);
        match self.ty {
            Glm53Quant::F32 => {
                for (dst, ch) in w_f32.iter_mut().zip(row_buf.chunks_exact(4)) {
                    *dst = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                }
                dot_f32_slice(w_f32, x)
            }
            Glm53Quant::F16 | Glm53Quant::Bf16 => {
                let _ = dequantize_row_any(self.ty.ggml_type(), row_buf, w_f32);
                dot_f32_slice(w_f32, x)
            }
            Glm53Quant::Q8_0 => dot_q8_0_q8_1_scalar(row_buf, q8_1),
            Glm53Quant::Q4K => dot_q4_k_q8_k_scalar(row_buf, q8_k),
            Glm53Quant::Iq2Xxs => dot_iq2_xxs_q8_k_scalar(row_buf, q8_k),
            Glm53Quant::Iq2Xs => dot_iq2_xs_q8_k_scalar(row_buf, q8_k),
            Glm53Quant::Iq3S => dot_iq3_s_q8_k_scalar(row_buf, q8_k),
            Glm53Quant::Iq4Xs => dot_iq4_xs_q8_k_scalar(row_buf, q8_k),
        }
    }

    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(out.len(), self.rows);
        let q8_1 = if self.ty == Glm53Quant::Q8_0 {
            let mut buf = vec![BlockQ8_1::default(); self.cols / QK8_1];
            quantize_row_q8_1(x, &mut buf);
            buf
        } else {
            Vec::new()
        };
        let q8_k = match self.ty {
            Glm53Quant::Q4K
            | Glm53Quant::Iq2Xxs
            | Glm53Quant::Iq2Xs
            | Glm53Quant::Iq3S
            | Glm53Quant::Iq4Xs => {
                let mut buf = vec![BlockQ8K::default(); self.cols / QK_K];
                quantize_row_q8_k(x, &mut buf);
                buf
            }
            _ => Vec::new(),
        };
        let mut row_buf = vec![0u8; self.row_bytes];
        let mut w_f32 = if matches!(self.ty, Glm53Quant::F32 | Glm53Quant::F16 | Glm53Quant::Bf16) {
            vec![0.0f32; self.cols]
        } else {
            Vec::new()
        };
        for r in 0..self.rows {
            out[r] = self.eval_row(r, x, &q8_1, &q8_k, &mut row_buf, &mut w_f32);
        }
    }

    pub fn matvec_parallel(&self, x: &[f32], out: &mut [f32], pool: Option<&PinnedWorkerPool>) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(out.len(), self.rows);
        let Some(p) = pool.filter(|p| p.n_threads() > 1 && self.rows >= 16) else {
            self.matvec(x, out);
            return;
        };

        let q8_1 = if self.ty == Glm53Quant::Q8_0 {
            let mut buf = vec![BlockQ8_1::default(); self.cols / QK8_1];
            quantize_row_q8_1(x, &mut buf);
            buf
        } else {
            Vec::new()
        };
        let q8_k = match self.ty {
            Glm53Quant::Q4K
            | Glm53Quant::Iq2Xxs
            | Glm53Quant::Iq2Xs
            | Glm53Quant::Iq3S
            | Glm53Quant::Iq4Xs => {
                let mut buf = vec![BlockQ8K::default(); self.cols / QK_K];
                quantize_row_q8_k(x, &mut buf);
                buf
            }
            _ => Vec::new(),
        };

        let chunk = 4usize;
        let n_chunks = (self.rows + chunk - 1) / chunk;
        struct ParCtx<'a> {
            mat: &'a R4Matrix,
            x: &'a [f32],
            q8_1: &'a [BlockQ8_1],
            q8_k: &'a [BlockQ8K],
            out: SyncMutPtr<f32>,
            chunk: usize,
        }

        fn worker(ctx: &ParCtx<'_>, cid: usize) {
            let start = cid * ctx.chunk;
            let end = (start + ctx.chunk).min(ctx.mat.rows);
            let mut row_buf = vec![0u8; ctx.mat.row_bytes];
            let mut w_f32 = if matches!(
                ctx.mat.ty,
                Glm53Quant::F32 | Glm53Quant::F16 | Glm53Quant::Bf16
            ) {
                vec![0.0f32; ctx.mat.cols]
            } else {
                Vec::new()
            };
            for r in start..end {
                let val = ctx
                    .mat
                    .eval_row(r, ctx.x, ctx.q8_1, ctx.q8_k, &mut row_buf, &mut w_f32);
                // SAFETY: Each chunk owns disjoint row range start..end within out[..rows].
                unsafe {
                    *ctx.out.0.add(r) = val;
                }
            }
        }

        let ctx = ParCtx {
            mat: self,
            x,
            q8_1: &q8_1,
            q8_k: &q8_k,
            out: SyncMutPtr(out.as_mut_ptr()),
            chunk,
        };
        p.parallel_for(n_chunks, &ctx, worker);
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

#[inline]
pub fn axpy_f32_slice(dst: &mut [f32], src: &[f32], scale: f32) {
    assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    if ti_moe::isa::has_cascadelake_vnni() {
        // SAFETY: has_cascadelake_vnni verifies AVX-512F and dst.len() == src.len().
        unsafe { axpy_f32_avx512(dst, src, scale) };
        return;
    }
    for i in 0..dst.len() {
        dst[i] += src[i] * scale;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
// SAFETY: Caller verifies AVX-512F support and dst.len() == src.len().
unsafe fn axpy_f32_avx512(dst: &mut [f32], src: &[f32], scale: f32) {
    use core::arch::x86_64::*;

    let n = dst.len();
    // SAFETY: Caller guarantees AVX-512F support and dst.len() == src.len().
    unsafe {
        let vs = _mm512_set1_ps(scale);
        let mut i = 0usize;
        while i + 16 <= n {
            let vd = _mm512_loadu_ps(dst.as_ptr().add(i));
            let vx = _mm512_loadu_ps(src.as_ptr().add(i));
            _mm512_storeu_ps(dst.as_mut_ptr().add(i), _mm512_fmadd_ps(vx, vs, vd));
            i += 16;
        }
        while i < n {
            *dst.get_unchecked_mut(i) += *src.get_unchecked(i) * scale;
            i += 1;
        }
    }
}
