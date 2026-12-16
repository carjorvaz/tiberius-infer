use core::arch::x86_64::*;

use crate::cpu_iq::repack_r4::BlockMxfp4R4;
use crate::cpu_iq::MAX_PACKED_M;
use crate::quants::BlockQ8K;
use crate::tables::KVALUES_MXFP4_X2_BIASED_U8;
use super::common::{dpbusd_epi32, hsum_ps_256, store_r4_m1_slice, store_r4_row_group};

#[derive(Clone, Copy)]
struct Mxfp4Consts {
    zero: __m512i,
    m0f: __m512i,
    lut512: __m512i,
    idx_pack8: __m512i,
    c12: __m256i,
    one32: __m256i,
    two32: __m256i,
    c_0020: __m256i,
}

#[derive(Clone, Copy)]
#[repr(align(64))]
struct SplitQ8K {
    q_lo0: __m512i,
    q_hi0: __m512i,
    q_lo1: __m512i,
    q_hi1: __m512i,
    bias8: __m256i,
    d: f32,
}

impl SplitQ8K {
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    fn zeroed(c: &Mxfp4Consts) -> Self {
        Self {
            q_lo0: c.zero,
            q_hi0: c.zero,
            q_lo1: c.zero,
            q_hi1: c.zero,
            bias8: _mm256_setzero_si256(),
            d: 0.0,
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
// SAFETY: caller ensures Cascade Lake AVX-512 support; KVALUES_MXFP4_X2_BIASED_U8 is 16 bytes.
unsafe fn mxfp4_consts() -> Mxfp4Consts {
    // SAFETY: KVALUES_MXFP4_X2_BIASED_U8 is a static 16-byte array valid for unaligned 128-bit load.
    unsafe {
        Mxfp4Consts {
            zero: _mm512_setzero_si512(),
            m0f: _mm512_set1_epi8(0x0f),
            lut512: _mm512_broadcast_i32x4(_mm_loadu_si128(
                KVALUES_MXFP4_X2_BIASED_U8.as_ptr() as *const __m128i,
            )),
            idx_pack8: _mm512_set_epi32(13, 9, 5, 1, 12, 8, 4, 0, 13, 9, 5, 1, 12, 8, 4, 0),
            c12: _mm256_set1_epi16(12),
            one32: _mm256_set1_epi32(1),
            two32: _mm256_set1_epi32(2),
            c_0020: _mm256_set1_epi32(0x0020_0000),
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
// SAFETY: caller ensures AVX-512F/BW/VL + AVX2 support and yb is a valid BlockQ8K.
unsafe fn split_q8k(yb: &BlockQ8K, c: &Mxfp4Consts) -> SplitQ8K {
    // SAFETY: yb.qs has 256 bytes and yb.bsums has 16 i16 values (32 bytes).
    unsafe {
        let qp = yb.qs.as_ptr();
        let y0 = _mm512_loadu_si512(qp as *const __m512i);
        let y1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
        let y2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
        let y3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
        let bs16 = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);
        SplitQ8K {
            q_lo0: _mm512_shuffle_i32x4::<0x88>(y0, y1),
            q_hi0: _mm512_shuffle_i32x4::<0xDD>(y0, y1),
            q_lo1: _mm512_shuffle_i32x4::<0x88>(y2, y3),
            q_hi1: _mm512_shuffle_i32x4::<0xDD>(y2, y3),
            bias8: _mm256_madd_epi16(bs16, c.c12),
            d: yb.d,
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
// SAFETY: caller ensures AVX2 support and e_ptr points to 8 readable E8M0 exponent bytes.
unsafe fn e8m0_8_to_fp32_half_avx2(e_ptr: *const u8, c: &Mxfp4Consts) -> __m256 {
    // SAFETY: e_ptr points to 8 readable bytes.
    unsafe {
        let e8 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(e_ptr as *const __m128i));
        let norm = _mm256_slli_epi32(_mm256_sub_epi32(e8, c.one32), 23);
        let sub = _mm256_sllv_epi32(c.c_0020, e8);
        let lt2 = _mm256_cmpgt_epi32(c.two32, e8);
        _mm256_castsi256_ps(_mm256_blendv_epi8(norm, sub, lt2))
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
// SAFETY: caller ensures AVX-512F/BW support and qsp points to 128 readable contiguous MXFP4 bytes.
unsafe fn unpack_mxfp4_r4_row(
    qsp: *const u8,
    c: &Mxfp4Consts,
) -> (__m512i, __m512i, __m512i, __m512i) {
    // SAFETY: qsp covers 128 readable bytes (two 64-byte ZMM loads).
    unsafe {
        let qraw0 = _mm512_loadu_si512(qsp as *const __m512i);
        let qraw1 = _mm512_loadu_si512(qsp.add(64) as *const __m512i);
        let w_lo0 = _mm512_shuffle_epi8(c.lut512, _mm512_and_si512(qraw0, c.m0f));
        let w_hi0 =
            _mm512_shuffle_epi8(c.lut512, _mm512_and_si512(_mm512_srli_epi16(qraw0, 4), c.m0f));
        let w_lo1 = _mm512_shuffle_epi8(c.lut512, _mm512_and_si512(qraw1, c.m0f));
        let w_hi1 =
            _mm512_shuffle_epi8(c.lut512, _mm512_and_si512(_mm512_srli_epi16(qraw1, 4), c.m0f));
        (w_lo0, w_hi0, w_lo1, w_hi1)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
// SAFETY: caller ensures AVX-512F/BW/VL + AVX2 support and blk256 points to 136 readable bytes.
unsafe fn decode_mxfp4_raw_256(
    blk256: *const u8,
    c: &Mxfp4Consts,
) -> (__m512i, __m512i, __m512i, __m512i, __m256) {
    // SAFETY: blk256 spans 8 contiguous 17-byte raw MXFP4 blocks (136 bytes total).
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
        let d8 = e8m0_8_to_fp32_half_avx2(e_arr.as_ptr(), c);
        let q0 = _mm_loadu_si128(blk256.add(1) as *const __m128i);
        let q1 = _mm_loadu_si128(blk256.add(18) as *const __m128i);
        let q2 = _mm_loadu_si128(blk256.add(35) as *const __m128i);
        let q3 = _mm_loadu_si128(blk256.add(52) as *const __m128i);
        let qraw0 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_set_m128i(q1, q0)),
            _mm256_set_m128i(q3, q2),
            1,
        );
        let q4 = _mm_loadu_si128(blk256.add(69) as *const __m128i);
        let q5 = _mm_loadu_si128(blk256.add(86) as *const __m128i);
        let q6 = _mm_loadu_si128(blk256.add(103) as *const __m128i);
        let q7 = _mm_loadu_si128(blk256.add(120) as *const __m128i);
        let qraw1 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_set_m128i(q5, q4)),
            _mm256_set_m128i(q7, q6),
            1,
        );
        let w_lo0 = _mm512_shuffle_epi8(c.lut512, _mm512_and_si512(qraw0, c.m0f));
        let w_hi0 =
            _mm512_shuffle_epi8(c.lut512, _mm512_and_si512(_mm512_srli_epi16(qraw0, 4), c.m0f));
        let w_lo1 = _mm512_shuffle_epi8(c.lut512, _mm512_and_si512(qraw1, c.m0f));
        let w_hi1 =
            _mm512_shuffle_epi8(c.lut512, _mm512_and_si512(_mm512_srli_epi16(qraw1, 4), c.m0f));
        (w_lo0, w_hi0, w_lo1, w_hi1, d8)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
#[allow(clippy::too_many_arguments)]
// SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid decoded weights and SplitQ8K.
unsafe fn mxfp4_dot8_split(
    w_lo0: __m512i,
    w_hi0: __m512i,
    w_lo1: __m512i,
    w_hi1: __m512i,
    sp: &SplitQ8K,
    c: &Mxfp4Consts,
) -> __m256i {
    // SAFETY: caller ensures AVX-512F/VNNI support.
    unsafe {
        let dp0123 = dpbusd_epi32(dpbusd_epi32(c.zero, w_lo0, sp.q_lo0), w_hi0, sp.q_hi0);
        let dp4567 = dpbusd_epi32(dpbusd_epi32(c.zero, w_lo1, sp.q_lo1), w_hi1, sp.q_hi1);
        let s = _mm512_add_epi32(
            _mm512_unpacklo_epi32(dp0123, dp4567),
            _mm512_unpackhi_epi32(dp0123, dp4567),
        );
        let s2 = _mm512_add_epi32(s, _mm512_unpackhi_epi64(s, s));
        let sum8 = _mm512_castsi512_si256(_mm512_permutexvar_epi32(c.idx_pack8, s2));
        _mm256_sub_epi32(sum8, sp.bias8)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
// SAFETY: caller ensures ptr covers a 136-byte raw MXFP4 8-block span.
unsafe fn prefetch_mxfp4_raw(ptr: *const u8) {
    // SAFETY: offsets 0, 64, 128 all lie within [0, 136).
    unsafe {
        let pf = ptr as *const i8;
        _mm_prefetch(pf, _MM_HINT_T0);
        _mm_prefetch(pf.add(64), _MM_HINT_T0);
        _mm_prefetch(pf.add(128), _MM_HINT_T0);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
// SAFETY: caller ensures ptr points to a readable 544-byte BlockMxfp4R4.
unsafe fn prefetch_mxfp4_r4(ptr: *const BlockMxfp4R4) {
    // SAFETY: offsets 0..=512 in 64B steps all lie within [0, 544).
    unsafe {
        let pf = ptr as *const i8;
        _mm_prefetch(pf, _MM_HINT_T0);
        _mm_prefetch(pf.add(64), _MM_HINT_T0);
        _mm_prefetch(pf.add(128), _MM_HINT_T0);
        _mm_prefetch(pf.add(192), _MM_HINT_T0);
        _mm_prefetch(pf.add(256), _MM_HINT_T0);
        _mm_prefetch(pf.add(320), _MM_HINT_T0);
        _mm_prefetch(pf.add(384), _MM_HINT_T0);
        _mm_prefetch(pf.add(448), _MM_HINT_T0);
        _mm_prefetch(pf.add(512), _MM_HINT_T0);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
// SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and raw_w spans y.len() * 136 bytes.
pub unsafe fn dot_mxfp4_m1(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and raw_w spans y.len() * 136 bytes.
    unsafe {
        let nb = y.len();
        debug_assert_eq!(raw_w.len(), nb * 136);
        let c = mxfp4_consts();
        let mut v_acc = _mm256_setzero_ps();
        let w_ptr = raw_w.as_ptr();
        for i in 0..nb {
            let blk = w_ptr.add(i * 136);
            if i + 6 < nb {
                prefetch_mxfp4_raw(w_ptr.add((i + 6) * 136));
            }
            let sp = split_q8k(y.get_unchecked(i), &c);
            let (w_lo0, w_hi0, w_lo1, w_hi1, d8) = decode_mxfp4_raw_256(blk, &c);
            let s8 = mxfp4_dot8_split(w_lo0, w_hi0, w_lo1, w_hi1, &sp, &c);
            let prod = _mm256_mul_ps(d8, _mm256_cvtepi32_ps(s8));
            v_acc = _mm256_fmadd_ps(_mm256_set1_ps(sp.d), prod, v_acc);
        }
        hsum_ps_256(v_acc)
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
        debug_assert!(m <= MAX_PACKED_M);
        let nb = y_rows[0].len();
        debug_assert_eq!(raw_w.len(), nb * 136);
        let c = mxfp4_consts();
        let mut v_accs = [_mm256_setzero_ps(); MAX_PACKED_M];
        let w_ptr = raw_w.as_ptr();
        for i in 0..nb {
            let blk = w_ptr.add(i * 136);
            if i + 6 < nb {
                prefetch_mxfp4_raw(w_ptr.add((i + 6) * 136));
            }
            let (w_lo0, w_hi0, w_lo1, w_hi1, d8) = decode_mxfp4_raw_256(blk, &c);
            for t in 0..m {
                let sp = split_q8k(y_rows[t].get_unchecked(i), &c);
                let s8 = mxfp4_dot8_split(w_lo0, w_hi0, w_lo1, w_hi1, &sp, &c);
                let prod = _mm256_mul_ps(d8, _mm256_cvtepi32_ps(s8));
                v_accs[t] = _mm256_fmadd_ps(_mm256_set1_ps(sp.d), prod, v_accs[t]);
            }
        }
        for t in 0..m {
            out[t] = hsum_ps_256(v_accs[t]);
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
        let c = mxfp4_consts();
        let mut r = row_start;
        while r + 3 < row_end {
            let r0 = mat_bytes.as_ptr().add(r * row_bytes);
            let r1 = mat_bytes.as_ptr().add((r + 1) * row_bytes);
            let r2 = mat_bytes.as_ptr().add((r + 2) * row_bytes);
            let r3 = mat_bytes.as_ptr().add((r + 3) * row_bytes);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            for i in 0..nb {
                let b0 = r0.add(i * 136);
                let b1 = r1.add(i * 136);
                let b2 = r2.add(i * 136);
                let b3 = r3.add(i * 136);
                if i + 6 < nb {
                    let off = (i + 6) * 136;
                    prefetch_mxfp4_raw(r0.add(off));
                    prefetch_mxfp4_raw(r1.add(off));
                    prefetch_mxfp4_raw(r2.add(off));
                    prefetch_mxfp4_raw(r3.add(off));
                } else if r + 7 < row_end {
                    let ni = i + 6 - nb;
                    if ni < nb {
                        let off = ni * 136;
                        let nr0 = mat_bytes.as_ptr().add((r + 4) * row_bytes);
                        prefetch_mxfp4_raw(nr0.add(off));
                        prefetch_mxfp4_raw(nr0.add(row_bytes + off));
                        prefetch_mxfp4_raw(nr0.add(2 * row_bytes + off));
                        prefetch_mxfp4_raw(nr0.add(3 * row_bytes + off));
                    }
                }
                let sp = split_q8k(y.get_unchecked(i), &c);
                let yd_v = _mm256_set1_ps(sp.d);

                let (w_lo0, w_hi0, w_lo1, w_hi1, d8) = decode_mxfp4_raw_256(b0, &c);
                let s0 = mxfp4_dot8_split(w_lo0, w_hi0, w_lo1, w_hi1, &sp, &c);
                acc0 = _mm256_fmadd_ps(yd_v, _mm256_mul_ps(d8, _mm256_cvtepi32_ps(s0)), acc0);

                let b1f = fence_row_ptr!(s0, b1);
                let (w_lo0, w_hi0, w_lo1, w_hi1, d8) = decode_mxfp4_raw_256(b1f, &c);
                let s1 = mxfp4_dot8_split(w_lo0, w_hi0, w_lo1, w_hi1, &sp, &c);
                acc1 = _mm256_fmadd_ps(yd_v, _mm256_mul_ps(d8, _mm256_cvtepi32_ps(s1)), acc1);

                let b2f = fence_row_ptr!(s1, b2);
                let (w_lo0, w_hi0, w_lo1, w_hi1, d8) = decode_mxfp4_raw_256(b2f, &c);
                let s2 = mxfp4_dot8_split(w_lo0, w_hi0, w_lo1, w_hi1, &sp, &c);
                acc2 = _mm256_fmadd_ps(yd_v, _mm256_mul_ps(d8, _mm256_cvtepi32_ps(s2)), acc2);

                let b3f = fence_row_ptr!(s2, b3);
                let (w_lo0, w_hi0, w_lo1, w_hi1, d8) = decode_mxfp4_raw_256(b3f, &c);
                let s3 = mxfp4_dot8_split(w_lo0, w_hi0, w_lo1, w_hi1, &sp, &c);
                acc3 = _mm256_fmadd_ps(yd_v, _mm256_mul_ps(d8, _mm256_cvtepi32_ps(s3)), acc3);
            }
            let base = r - row_start;
            *out.add(base) = hsum_ps_256(acc0);
            *out.add(base + 1) = hsum_ps_256(acc1);
            *out.add(base + 2) = hsum_ps_256(acc2);
            *out.add(base + 3) = hsum_ps_256(acc3);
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
pub unsafe fn matmul_mxfp4_raw_mt<const M: usize>(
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
        let c = mxfp4_consts();
        let mut sp = [SplitQ8K::zeroed(&c); M];
        let mut r = row_start;
        while r + 1 < row_end {
            let r0 = mat_bytes.as_ptr().add(r * row_bytes);
            let r1 = mat_bytes.as_ptr().add((r + 1) * row_bytes);
            let mut acc0 = [_mm256_setzero_ps(); M];
            let mut acc1 = [_mm256_setzero_ps(); M];
            for i in 0..nb {
                let b0 = r0.add(i * 136);
                let b1 = r1.add(i * 136);
                if i + 6 < nb {
                    let off = (i + 6) * 136;
                    prefetch_mxfp4_raw(r0.add(off));
                    prefetch_mxfp4_raw(r1.add(off));
                } else if r + 3 < row_end {
                    let ni = i + 6 - nb;
                    if ni < nb {
                        let off = ni * 136;
                        let nr0 = mat_bytes.as_ptr().add((r + 2) * row_bytes);
                        prefetch_mxfp4_raw(nr0.add(off));
                        prefetch_mxfp4_raw(nr0.add(row_bytes + off));
                    }
                }
                let y_blk = packed.add(i * M);
                for t in 0..M {
                    *sp.get_unchecked_mut(t) = split_q8k(&*y_blk.add(t), &c);
                }

                let (w_lo0, w_hi0, w_lo1, w_hi1, d8) = decode_mxfp4_raw_256(b0, &c);
                let mut sp_p0 = sp.as_ptr();
                core::arch::asm!(
                    "/* {0} */",
                    inout(reg) sp_p0,
                    options(nomem, nostack, preserves_flags)
                );
                for t in 0..M {
                    let spt = &*sp_p0.add(t);
                    let s8 = mxfp4_dot8_split(w_lo0, w_hi0, w_lo1, w_hi1, spt, &c);
                    let prod = _mm256_mul_ps(d8, _mm256_cvtepi32_ps(s8));
                    acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(spt.d), prod, acc0[t]);
                }

                let (w_lo0, w_hi0, w_lo1, w_hi1, d8) = decode_mxfp4_raw_256(b1, &c);
                let mut sp_p1 = sp.as_ptr();
                core::arch::asm!(
                    "/* {0} */",
                    inout(reg) sp_p1,
                    options(nomem, nostack, preserves_flags)
                );
                for t in 0..M {
                    let spt = &*sp_p1.add(t);
                    let s8 = mxfp4_dot8_split(w_lo0, w_hi0, w_lo1, w_hi1, spt, &c);
                    let prod = _mm256_mul_ps(d8, _mm256_cvtepi32_ps(s8));
                    acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(spt.d), prod, acc1[t]);
                }
            }
            let ro = r - out_row_base;
            for t in 0..M {
                *out_ptr.add(t * out_stride + ro) = hsum_ps_256(acc0[t]);
                *out_ptr.add(t * out_stride + ro + 1) = hsum_ps_256(acc1[t]);
            }
            r += 2;
        }
        if r < row_end {
            let w_ptr = mat_bytes.as_ptr().add(r * row_bytes);
            let mut acc = [_mm256_setzero_ps(); M];
            for i in 0..nb {
                let blk = w_ptr.add(i * 136);
                if i + 6 < nb {
                    prefetch_mxfp4_raw(w_ptr.add((i + 6) * 136));
                }
                let y_blk = packed.add(i * M);
                for t in 0..M {
                    *sp.get_unchecked_mut(t) = split_q8k(&*y_blk.add(t), &c);
                }
                let (w_lo0, w_hi0, w_lo1, w_hi1, d8) = decode_mxfp4_raw_256(blk, &c);
                let mut sp_p = sp.as_ptr();
                core::arch::asm!(
                    "/* {0} */",
                    inout(reg) sp_p,
                    options(nomem, nostack, preserves_flags)
                );
                for t in 0..M {
                    let spt = &*sp_p.add(t);
                    let s8 = mxfp4_dot8_split(w_lo0, w_hi0, w_lo1, w_hi1, spt, &c);
                    let prod = _mm256_mul_ps(d8, _mm256_cvtepi32_ps(s8));
                    acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(spt.d), prod, acc[t]);
                }
            }
            let ro = r - out_row_base;
            for t in 0..M {
                *out_ptr.add(t * out_stride + ro) = hsum_ps_256(acc[t]);
            }
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
// SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/packed/out_ptr bounds.
unsafe fn matmul_mxfp4_packed_general(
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
        let c = mxfp4_consts();
        let mut sp = [SplitQ8K::zeroed(&c); MAX_PACKED_M];
        for r in row_start..row_end {
            let w_ptr = mat_bytes.as_ptr().add(r * row_bytes);
            let mut accs = [_mm256_setzero_ps(); MAX_PACKED_M];
            for i in 0..nb {
                let blk = w_ptr.add(i * 136);
                if i + 6 < nb {
                    prefetch_mxfp4_raw(w_ptr.add((i + 6) * 136));
                } else if r + 1 < row_end {
                    let ni = i + 6 - nb;
                    if ni < nb {
                        prefetch_mxfp4_raw(mat_bytes.as_ptr().add((r + 1) * row_bytes + ni * 136));
                    }
                }
                let y_blk = packed.add(i * m_tok);
                for t in 0..m_tok {
                    *sp.get_unchecked_mut(t) = split_q8k(&*y_blk.add(t), &c);
                }
                let (w_lo0, w_hi0, w_lo1, w_hi1, d8) = decode_mxfp4_raw_256(blk, &c);
                for t in 0..m_tok {
                    let spt = sp.get_unchecked(t);
                    let s8 = mxfp4_dot8_split(w_lo0, w_hi0, w_lo1, w_hi1, spt, &c);
                    let prod = _mm256_mul_ps(d8, _mm256_cvtepi32_ps(s8));
                    accs[t] = _mm256_fmadd_ps(_mm256_set1_ps(spt.d), prod, accs[t]);
                }
            }
            let ro = r - out_row_base;
            for t in 0..m_tok {
                *out_ptr.add(t * out_stride + ro) = hsum_ps_256(accs[t]);
            }
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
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
        match m_tok {
            2 => matmul_mxfp4_raw_mt::<2>(
                mat_bytes,
                row_bytes,
                row_start,
                row_end,
                packed,
                nb,
                out_ptr,
                out_stride,
                out_row_base,
            ),
            3 => matmul_mxfp4_raw_mt::<3>(
                mat_bytes,
                row_bytes,
                row_start,
                row_end,
                packed,
                nb,
                out_ptr,
                out_stride,
                out_row_base,
            ),
            4 => matmul_mxfp4_raw_mt::<4>(
                mat_bytes,
                row_bytes,
                row_start,
                row_end,
                packed,
                nb,
                out_ptr,
                out_stride,
                out_row_base,
            ),
            5 => matmul_mxfp4_raw_mt::<5>(
                mat_bytes,
                row_bytes,
                row_start,
                row_end,
                packed,
                nb,
                out_ptr,
                out_stride,
                out_row_base,
            ),
            6 => matmul_mxfp4_raw_mt::<6>(
                mat_bytes,
                row_bytes,
                row_start,
                row_end,
                packed,
                nb,
                out_ptr,
                out_stride,
                out_row_base,
            ),
            _ => matmul_mxfp4_packed_general(
                mat_bytes,
                row_bytes,
                row_start,
                row_end,
                packed,
                nb,
                m_tok,
                out_ptr,
                out_stride,
                out_row_base,
            ),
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
        let c = mxfp4_consts();
        let rg_start = row_start / 4;
        let rg_end = (row_end + 3) / 4;
        let total_blks = rg_end * nb;
        for rg in rg_start..rg_end {
            let r_base = rg * 4;
            let g = mat.add(rg * nb);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            for i in 0..nb {
                let b = &*g.add(i);
                let blk_idx = rg * nb + i;
                if blk_idx + 4 < total_blks {
                    prefetch_mxfp4_r4(mat.add(blk_idx + 4));
                }
                let sp = split_q8k(&*y.add(i), &c);
                let yd_v = _mm256_set1_ps(sp.d);

                let d8 = e8m0_8_to_fp32_half_avx2(b.e[0].as_ptr(), &c);
                let (w_lo0, w_hi0, w_lo1, w_hi1) = unpack_mxfp4_r4_row(b.qs[0].as_ptr(), &c);
                let s0 = mxfp4_dot8_split(w_lo0, w_hi0, w_lo1, w_hi1, &sp, &c);
                acc0 = _mm256_fmadd_ps(yd_v, _mm256_mul_ps(d8, _mm256_cvtepi32_ps(s0)), acc0);

                let b1 = &*fence_row_ptr!(s0, b as *const BlockMxfp4R4);
                let d8 = e8m0_8_to_fp32_half_avx2(b1.e[1].as_ptr(), &c);
                let (w_lo0, w_hi0, w_lo1, w_hi1) = unpack_mxfp4_r4_row(b1.qs[1].as_ptr(), &c);
                let s1 = mxfp4_dot8_split(w_lo0, w_hi0, w_lo1, w_hi1, &sp, &c);
                acc1 = _mm256_fmadd_ps(yd_v, _mm256_mul_ps(d8, _mm256_cvtepi32_ps(s1)), acc1);

                let b2 = &*fence_row_ptr!(s1, b as *const BlockMxfp4R4);
                let d8 = e8m0_8_to_fp32_half_avx2(b2.e[2].as_ptr(), &c);
                let (w_lo0, w_hi0, w_lo1, w_hi1) = unpack_mxfp4_r4_row(b2.qs[2].as_ptr(), &c);
                let s2 = mxfp4_dot8_split(w_lo0, w_hi0, w_lo1, w_hi1, &sp, &c);
                acc2 = _mm256_fmadd_ps(yd_v, _mm256_mul_ps(d8, _mm256_cvtepi32_ps(s2)), acc2);

                let b3 = &*fence_row_ptr!(s2, b as *const BlockMxfp4R4);
                let d8 = e8m0_8_to_fp32_half_avx2(b3.e[3].as_ptr(), &c);
                let (w_lo0, w_hi0, w_lo1, w_hi1) = unpack_mxfp4_r4_row(b3.qs[3].as_ptr(), &c);
                let s3 = mxfp4_dot8_split(w_lo0, w_hi0, w_lo1, w_hi1, &sp, &c);
                acc3 = _mm256_fmadd_ps(yd_v, _mm256_mul_ps(d8, _mm256_cvtepi32_ps(s3)), acc3);
            }
            let sum4 = _mm_set_ps(
                hsum_ps_256(acc3),
                hsum_ps_256(acc2),
                hsum_ps_256(acc1),
                hsum_ps_256(acc0),
            );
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
        let c = mxfp4_consts();
        let mut sp = [SplitQ8K::zeroed(&c); M];
        let rg_start = row_start / 4;
        let rg_end = (row_end + 3) / 4;
        let total_blks = rg_end * nb;
        for rg in rg_start..rg_end {
            let r_base = rg * 4;
            let g = mat.add(rg * nb);
            let mut accs = [[_mm256_setzero_ps(); M]; 4];
            for i in 0..nb {
                let b = &*g.add(i);
                let blk_idx = rg * nb + i;
                if blk_idx + 4 < total_blks {
                    prefetch_mxfp4_r4(mat.add(blk_idx + 4));
                }
                let yb_base = yp.add(i * M);
                for t in 0..M {
                    *sp.get_unchecked_mut(t) = split_q8k(&*yb_base.add(t), &c);
                }
                for k in 0..4 {
                    let mut sp_p = sp.as_ptr();
                    if M >= 3 {
                        core::arch::asm!(
                            "/* {0} */",
                            inout(reg) sp_p,
                            options(nomem, nostack, preserves_flags)
                        );
                    }
                    let d8 = e8m0_8_to_fp32_half_avx2(b.e[k].as_ptr(), &c);
                    let (w_lo0, w_hi0, w_lo1, w_hi1) = unpack_mxfp4_r4_row(b.qs[k].as_ptr(), &c);
                    for t in 0..M {
                        let spt = &*sp_p.add(t);
                        let s8 = mxfp4_dot8_split(w_lo0, w_hi0, w_lo1, w_hi1, spt, &c);
                        let prod = _mm256_mul_ps(d8, _mm256_cvtepi32_ps(s8));
                        accs[k][t] = _mm256_fmadd_ps(_mm256_set1_ps(spt.d), prod, accs[k][t]);
                    }
                }
            }
            for t in 0..M {
                let v = _mm_set_ps(
                    hsum_ps_256(accs[3][t]),
                    hsum_ps_256(accs[2][t]),
                    hsum_ps_256(accs[1][t]),
                    hsum_ps_256(accs[0][t]),
                );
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
        let c = mxfp4_consts();
        let mut sp = [SplitQ8K::zeroed(&c); MAX_PACKED_M];
        let rg_start = row_start / 4;
        let rg_end = (row_end + 3) / 4;
        let total_blks = rg_end * nb;
        for rg in rg_start..rg_end {
            let r_base = rg * 4;
            let k0 = row_start.saturating_sub(r_base);
            let k1 = (row_end - r_base).min(4);
            let g = mat.add(rg * nb);
            let mut accs = [[_mm256_setzero_ps(); MAX_PACKED_M]; 4];
            for i in 0..nb {
                let b = &*g.add(i);
                let blk_idx = rg * nb + i;
                if blk_idx + 4 < total_blks {
                    prefetch_mxfp4_r4(mat.add(blk_idx + 4));
                }
                let yb_base = yp.add(i * m_tok);
                for t in 0..m_tok {
                    *sp.get_unchecked_mut(t) = split_q8k(&*yb_base.add(t), &c);
                }
                for k in k0..k1 {
                    let d8 = e8m0_8_to_fp32_half_avx2(b.e[k].as_ptr(), &c);
                    let (w_lo0, w_hi0, w_lo1, w_hi1) = unpack_mxfp4_r4_row(b.qs[k].as_ptr(), &c);
                    for t in 0..m_tok {
                        let spt = sp.get_unchecked(t);
                        let s8 = mxfp4_dot8_split(w_lo0, w_hi0, w_lo1, w_hi1, spt, &c);
                        let prod = _mm256_mul_ps(d8, _mm256_cvtepi32_ps(s8));
                        accs[k][t] = _mm256_fmadd_ps(_mm256_set1_ps(spt.d), prod, accs[k][t]);
                    }
                }
            }
            for t in 0..m_tok {
                for k in k0..k1 {
                    *out_ptr.add(t * out_stride + r_base + k) = hsum_ps_256(accs[k][t]);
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
