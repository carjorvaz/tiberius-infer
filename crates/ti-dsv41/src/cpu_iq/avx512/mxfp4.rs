use core::arch::x86_64::*;

use crate::cpu_iq::repack_r4::BlockMxfp4R4;
use crate::cpu_iq::MAX_PACKED_M;
use crate::quants::BlockQ8K;
use crate::tables::KVALUES_MXFP4_X2_BIASED_U8;
use super::common::{dpbusd_epi32, hsum_4x_epi32_256_to_m128, hsum_ps_256, store_r4_m1_slice, store_r4_row_group};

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
