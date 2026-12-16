use core::arch::x86_64::*;

use crate::cpu_iq::repack_r4::BlockQ3KR4;
use crate::cpu_iq::MAX_PACKED_M;
use crate::quants::{BlockQ8K, BLOCK_Q3_K_BYTES};
use super::common::{
    dpbusd_epi32, dpwssd_epi32, f16_to_f32_hw, fold512_to_256, hsum256_4x_epi32, hsum256_epi32,
    store_r4_m1_slice, store_r4_row_group, transpose4_ps,
};

#[derive(Clone, Copy)]
struct Q3kConsts {
    zero: __m512i,
    m03_256: __m256i,
    v4_512: __m512i,
    hm_m01: __m512i,
    v32_256: __m256i,
    sc_idx01: __m512i,
    sc_idx23: __m512i,
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
fn q3k_consts() -> Q3kConsts {
    Q3kConsts {
        zero: _mm512_setzero_si512(),
        m03_256: _mm256_set1_epi8(0x03),
        v4_512: _mm512_set1_epi8(4),
        hm_m01: _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_set1_epi8(0x01)),
            _mm256_set1_epi8(0x02),
            1,
        ),
        v32_256: _mm256_set1_epi16(32),
        sc_idx01: _mm512_set_epi16(
            7, 7, 7, 7, 3, 3, 3, 3, 6, 6, 6, 6, 2, 2, 2, 2, 5, 5, 5, 5, 1, 1, 1, 1, 4, 4, 4, 4,
            0, 0, 0, 0,
        ),
        sc_idx23: _mm512_set_epi16(
            15, 15, 15, 15, 11, 11, 11, 11, 14, 14, 14, 14, 10, 10, 10, 10, 13, 13, 13, 13, 9, 9,
            9, 9, 12, 12, 12, 12, 8, 8, 8, 8,
        ),
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
// SAFETY: caller ensures AVX-512BW + AVX2 support and sc_ptr points to 12 readable scale bytes.
unsafe fn unpack_q3_k_scales_avx512(
    sc_ptr: *const u8,
    c: &Q3kConsts,
) -> (__m256i, __m512i, __m512i) {
    // SAFETY: caller ensures sc_ptr points to 12 readable bytes.
    unsafe {
        let a0 = (sc_ptr as *const u32).read_unaligned();
        let a1 = (sc_ptr.add(4) as *const u32).read_unaligned();
        let a2 = (sc_ptr.add(8) as *const u32).read_unaligned();
        const KM1: u32 = 0x0303_0303;
        const KM2: u32 = 0x0f0f_0f0f;
        let u0 = (a0 & KM2) | ((a2 & KM1) << 4);
        let u1 = (a1 & KM2) | (((a2 >> 2) & KM1) << 4);
        let u2 = ((a0 >> 4) & KM2) | (((a2 >> 4) & KM1) << 4);
        let u3 = ((a1 >> 4) & KM2) | (((a2 >> 6) & KM1) << 4);
        let lo64 = (u0 as u64) | ((u1 as u64) << 32);
        let hi64 = (u2 as u64) | ((u3 as u64) << 32);
        let sc16_u8 = _mm_set_epi64x(hi64 as i64, lo64 as i64);
        let sc16_i16 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(sc16_u8), c.v32_256);
        let sc16_z = _mm512_castsi256_si512(sc16_i16);
        let sc512_01 = _mm512_permutexvar_epi16(c.sc_idx01, sc16_z);
        let sc512_23 = _mm512_permutexvar_epi16(c.sc_idx23, sc16_z);
        (sc16_i16, sc512_01, sc512_23)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
// SAFETY: caller ensures AVX-512BW + AVX2 support and hmask_ptr (32 B) and qs_ptr (64 B) are readable.
unsafe fn decode_q3_k_u3_256(
    hmask_ptr: *const u8,
    qs_ptr: *const u8,
    c: &Q3kConsts,
) -> (__m512i, __m512i, __m512i, __m512i) {
    // SAFETY: caller ensures hmask_ptr spans 32 bytes and qs_ptr spans 64 bytes.
    unsafe {
        let hm32 = _mm256_loadu_si256(hmask_ptr as *const __m256i);
        let hm64 = _mm512_inserti64x4(_mm512_castsi256_si512(hm32), hm32, 1);

        let q_lo = _mm256_loadu_si256(qs_ptr as *const __m256i);
        let q2_0 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(q_lo, c.m03_256)),
            _mm256_and_si256(_mm256_srli_epi16(q_lo, 2), c.m03_256),
            1,
        );
        let k0 = _mm512_test_epi8_mask(hm64, c.hm_m01);
        let w0 = _mm512_mask_add_epi8(q2_0, k0, q2_0, c.v4_512);

        let q2_1 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(q_lo, 4), c.m03_256)),
            _mm256_and_si256(_mm256_srli_epi16(q_lo, 6), c.m03_256),
            1,
        );
        let k1 = _mm512_test_epi8_mask(_mm512_srli_epi16(hm64, 2), c.hm_m01);
        let w1 = _mm512_mask_add_epi8(q2_1, k1, q2_1, c.v4_512);

        let q_hi = _mm256_loadu_si256(qs_ptr.add(32) as *const __m256i);
        let q2_2 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(q_hi, c.m03_256)),
            _mm256_and_si256(_mm256_srli_epi16(q_hi, 2), c.m03_256),
            1,
        );
        let k2 = _mm512_test_epi8_mask(_mm512_srli_epi16(hm64, 4), c.hm_m01);
        let w2 = _mm512_mask_add_epi8(q2_2, k2, q2_2, c.v4_512);

        let q2_3 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(q_hi, 4), c.m03_256)),
            _mm256_and_si256(_mm256_srli_epi16(q_hi, 6), c.m03_256),
            1,
        );
        let k3 = _mm512_test_epi8_mask(_mm512_srli_epi16(hm64, 6), c.hm_m01);
        let w3 = _mm512_mask_add_epi8(q2_3, k3, q2_3, c.v4_512);

        (w0, w1, w2, w3)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
#[allow(clippy::too_many_arguments)]
// SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and hmask_ptr (32 B), qs_ptr (64 B), sc_ptr (12 B) are readable.
unsafe fn q3_k_row_dot256(
    hmask_ptr: *const u8,
    qs_ptr: *const u8,
    sc_ptr: *const u8,
    q0: __m512i,
    q1: __m512i,
    q2: __m512i,
    q3: __m512i,
    bs16: __m256i,
    c: &Q3kConsts,
) -> __m256i {
    // SAFETY: caller ensures pointers cover a valid Q3_K block's hmask/qs/scales.
    unsafe {
        let (sc16_i16, sc512_01, sc512_23) = unpack_q3_k_scales_avx512(sc_ptr, c);
        let bias256 = _mm256_slli_epi32(_mm256_madd_epi16(sc16_i16, bs16), 2);

        let hm32 = _mm256_loadu_si256(hmask_ptr as *const __m256i);
        let hm64 = _mm512_inserti64x4(_mm512_castsi256_si512(hm32), hm32, 1);

        let q_lo = _mm256_loadu_si256(qs_ptr as *const __m256i);
        let q2_0 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(q_lo, c.m03_256)),
            _mm256_and_si256(_mm256_srli_epi16(q_lo, 2), c.m03_256),
            1,
        );
        let w0 = _mm512_mask_add_epi8(q2_0, _mm512_test_epi8_mask(hm64, c.hm_m01), q2_0, c.v4_512);
        let dp0 = dpbusd_epi32(c.zero, w0, q0);

        let q2_1 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(q_lo, 4), c.m03_256)),
            _mm256_and_si256(_mm256_srli_epi16(q_lo, 6), c.m03_256),
            1,
        );
        let w1 = _mm512_mask_add_epi8(
            q2_1,
            _mm512_test_epi8_mask(_mm512_srli_epi16(hm64, 2), c.hm_m01),
            q2_1,
            c.v4_512,
        );
        let dp1 = dpbusd_epi32(c.zero, w1, q1);
        let a01 = _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc512_01);

        let q_hi = _mm256_loadu_si256(qs_ptr.add(32) as *const __m256i);
        let q2_2 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(q_hi, c.m03_256)),
            _mm256_and_si256(_mm256_srli_epi16(q_hi, 2), c.m03_256),
            1,
        );
        let w2 = _mm512_mask_add_epi8(
            q2_2,
            _mm512_test_epi8_mask(_mm512_srli_epi16(hm64, 4), c.hm_m01),
            q2_2,
            c.v4_512,
        );
        let dp2 = dpbusd_epi32(c.zero, w2, q2);

        let q2_3 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(q_hi, 4), c.m03_256)),
            _mm256_and_si256(_mm256_srli_epi16(q_hi, 6), c.m03_256),
            1,
        );
        let w3 = _mm512_mask_add_epi8(
            q2_3,
            _mm512_test_epi8_mask(_mm512_srli_epi16(hm64, 6), c.hm_m01),
            q2_3,
            c.v4_512,
        );
        let dp3 = dpbusd_epi32(c.zero, w3, q3);
        let acc = dpwssd_epi32(a01, _mm512_packs_epi32(dp2, dp3), sc512_23);

        _mm256_sub_epi32(fold512_to_256(acc), bias256)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
#[allow(clippy::too_many_arguments)]
// SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid decoded Q3_K vectors and BlockQ8K reference.
unsafe fn q3_k_eval_token256(
    w0: __m512i,
    w1: __m512i,
    w2: __m512i,
    w3: __m512i,
    sc16_i16: __m256i,
    sc512_01: __m512i,
    sc512_23: __m512i,
    yb: &BlockQ8K,
    zero: __m512i,
) -> __m256i {
    // SAFETY: yb.qs covers 256 signed bytes and yb.bsums covers 16 i16 values.
    unsafe {
        let qp = yb.qs.as_ptr();
        let dp0 = dpbusd_epi32(zero, w0, _mm512_loadu_si512(qp as *const __m512i));
        let dp1 = dpbusd_epi32(zero, w1, _mm512_loadu_si512(qp.add(64) as *const __m512i));
        let a01 = _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc512_01);
        let dp2 = dpbusd_epi32(zero, w2, _mm512_loadu_si512(qp.add(128) as *const __m512i));
        let dp3 = dpbusd_epi32(zero, w3, _mm512_loadu_si512(qp.add(192) as *const __m512i));
        let acc = dpwssd_epi32(a01, _mm512_packs_epi32(dp2, dp3), sc512_23);
        let bs16 = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);
        let bias256 = _mm256_slli_epi32(_mm256_madd_epi16(sc16_i16, bs16), 2);
        _mm256_sub_epi32(fold512_to_256(acc), bias256)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
// SAFETY: caller ensures ptr covers a 110-byte raw Q3_K block.
unsafe fn prefetch_q3_k_raw(ptr: *const u8) {
    // SAFETY: offsets 0 and 64 both lie within [0, 110).
    unsafe {
        let pf = ptr as *const i8;
        _mm_prefetch(pf, _MM_HINT_T0);
        _mm_prefetch(pf.add(64), _MM_HINT_T0);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
// SAFETY: caller ensures ptr points to a readable 440-byte BlockQ3KR4.
unsafe fn prefetch_q3_k_r4(ptr: *const BlockQ3KR4) {
    // SAFETY: offsets 0..=384 in 64B steps all lie within [0, 440).
    unsafe {
        let pf = ptr as *const i8;
        _mm_prefetch(pf, _MM_HINT_T0);
        _mm_prefetch(pf.add(64), _MM_HINT_T0);
        _mm_prefetch(pf.add(128), _MM_HINT_T0);
        _mm_prefetch(pf.add(192), _MM_HINT_T0);
        _mm_prefetch(pf.add(256), _MM_HINT_T0);
        _mm_prefetch(pf.add(320), _MM_HINT_T0);
        _mm_prefetch(pf.add(384), _MM_HINT_T0);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
// SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and raw_w spans y.len() * 110 bytes.
pub unsafe fn dot_q3_k_m1(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and raw_w spans y.len() * 110 bytes.
    unsafe {
        let nb = y.len();
        debug_assert_eq!(raw_w.len(), nb * BLOCK_Q3_K_BYTES);
        let c = q3k_consts();
        let w_ptr = raw_w.as_ptr();
        let mut accumf = 0.0f32;
        for i in 0..nb {
            let blk = w_ptr.add(i * BLOCK_Q3_K_BYTES);
            if i + 6 < nb {
                prefetch_q3_k_raw(w_ptr.add((i + 6) * BLOCK_Q3_K_BYTES));
            }
            let yb = y.get_unchecked(i);
            let qp = yb.qs.as_ptr();
            let q0 = _mm512_loadu_si512(qp as *const __m512i);
            let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
            let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
            let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
            let bs16 = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);
            let wd = f16_to_f32_hw((blk.add(108) as *const u16).read_unaligned());
            let s256 = q3_k_row_dot256(blk, blk.add(32), blk.add(96), q0, q1, q2, q3, bs16, &c);
            let sumi = hsum256_epi32(s256);
            accumf = (wd * yb.d).mul_add(sumi as f32, accumf);
        }
        accumf
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
// SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid raw_w/y_rows/out bounds.
pub unsafe fn dot_q3_k_mt(raw_w: &[u8], y_rows: &[&[BlockQ8K]], out: &mut [f32]) {
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid raw_w/y_rows/out bounds.
    unsafe {
        let m = y_rows.len();
        if m == 0 {
            return;
        }
        let nb = y_rows[0].len();
        debug_assert_eq!(raw_w.len(), nb * BLOCK_Q3_K_BYTES);
        let c = q3k_consts();
        let mut accs = [0.0f32; 32];
        let w_ptr = raw_w.as_ptr();
        for i in 0..nb {
            let blk = w_ptr.add(i * BLOCK_Q3_K_BYTES);
            if i + 6 < nb {
                prefetch_q3_k_raw(w_ptr.add((i + 6) * BLOCK_Q3_K_BYTES));
            }
            let wd = f16_to_f32_hw((blk.add(108) as *const u16).read_unaligned());
            let (sc16_i16, sc512_01, sc512_23) = unpack_q3_k_scales_avx512(blk.add(96), &c);
            let (w0, w1, w2, w3) = decode_q3_k_u3_256(blk, blk.add(32), &c);
            for t in 0..m {
                let yb = y_rows[t].get_unchecked(i);
                let s256 = q3_k_eval_token256(
                    w0, w1, w2, w3, sc16_i16, sc512_01, sc512_23, yb, c.zero,
                );
                accs[t] = (wd * yb.d).mul_add(hsum256_epi32(s256) as f32, accs[t]);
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
pub unsafe fn matmul_q3_k_m1_2rows(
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
        let c = q3k_consts();
        let mut r = row_start;
        while r + 3 < row_end {
            let r0 = mat_bytes.as_ptr().add(r * row_bytes);
            let r1 = mat_bytes.as_ptr().add((r + 1) * row_bytes);
            let r2 = mat_bytes.as_ptr().add((r + 2) * row_bytes);
            let r3 = mat_bytes.as_ptr().add((r + 3) * row_bytes);
            let mut acc4 = _mm_setzero_ps();
            for i in 0..nb {
                let b0 = r0.add(i * BLOCK_Q3_K_BYTES);
                let b1 = r1.add(i * BLOCK_Q3_K_BYTES);
                let b2 = r2.add(i * BLOCK_Q3_K_BYTES);
                let b3 = r3.add(i * BLOCK_Q3_K_BYTES);
                if i + 6 < nb {
                    let off = (i + 6) * BLOCK_Q3_K_BYTES;
                    prefetch_q3_k_raw(r0.add(off));
                    prefetch_q3_k_raw(r1.add(off));
                    prefetch_q3_k_raw(r2.add(off));
                    prefetch_q3_k_raw(r3.add(off));
                } else if r + 7 < row_end {
                    let ni = i + 6 - nb;
                    if ni < nb {
                        let off = ni * BLOCK_Q3_K_BYTES;
                        let nr0 = mat_bytes.as_ptr().add((r + 4) * row_bytes);
                        prefetch_q3_k_raw(nr0.add(off));
                        prefetch_q3_k_raw(nr0.add(row_bytes + off));
                        prefetch_q3_k_raw(nr0.add(2 * row_bytes + off));
                        prefetch_q3_k_raw(nr0.add(3 * row_bytes + off));
                    }
                }
                let yb = y.get_unchecked(i);
                let qp = yb.qs.as_ptr();
                let q0 = _mm512_loadu_si512(qp as *const __m512i);
                let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                let bs16 = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);
                let dh = [
                    (b0.add(108) as *const u16).read_unaligned(),
                    (b1.add(108) as *const u16).read_unaligned(),
                    (b2.add(108) as *const u16).read_unaligned(),
                    (b3.add(108) as *const u16).read_unaligned(),
                ];
                let wd4 = _mm_cvtph_ps(_mm_loadl_epi64(dh.as_ptr() as *const __m128i));

                let a0 = q3_k_row_dot256(b0, b0.add(32), b0.add(96), q0, q1, q2, q3, bs16, &c);
                let b1 = fence_row_ptr!(a0, b1);
                let a1 = q3_k_row_dot256(b1, b1.add(32), b1.add(96), q0, q1, q2, q3, bs16, &c);
                let b2 = fence_row_ptr!(a1, b2);
                let a2 = q3_k_row_dot256(b2, b2.add(32), b2.add(96), q0, q1, q2, q3, bs16, &c);
                let b3 = fence_row_ptr!(a2, b3);
                let a3 = q3_k_row_dot256(b3, b3.add(32), b3.add(96), q0, q1, q2, q3, bs16, &c);

                let s4 = hsum256_4x_epi32(a0, a1, a2, a3);
                acc4 = _mm_fmadd_ps(
                    _mm_mul_ps(wd4, _mm_set1_ps(yb.d)),
                    _mm_cvtepi32_ps(s4),
                    acc4,
                );
            }
            _mm_storeu_ps(out.add(r - row_start), acc4);
            r += 4;
        }
        while r < row_end {
            let row_sl = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
            *out.add(r - row_start) = dot_q3_k_m1(row_sl, y);
            r += 1;
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
// SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/y_rows/out_ptr bounds.
pub unsafe fn matmul_q3_k_mt(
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
            dot_q3_k_mt(row_sl, y_rows, &mut tmp[..m]);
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
pub unsafe fn matmul_q3_k_raw_mt<const M: usize>(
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
        let c = q3k_consts();
        let zero256 = _mm512_castsi512_si256(c.zero);
        for r in row_start..row_end {
            let w_ptr = mat_bytes.as_ptr().add(r * row_bytes);
            let mut sum_lo = _mm_setzero_ps();
            let mut sum_hi = _mm_setzero_ps();
            for i in 0..nb {
                let blk = w_ptr.add(i * BLOCK_Q3_K_BYTES);
                if i + 6 < nb {
                    prefetch_q3_k_raw(w_ptr.add((i + 6) * BLOCK_Q3_K_BYTES));
                } else if r + 1 < row_end {
                    let ni = i + 6 - nb;
                    if ni < nb {
                        prefetch_q3_k_raw(
                            mat_bytes.as_ptr().add((r + 1) * row_bytes + ni * BLOCK_Q3_K_BYTES),
                        );
                    }
                }
                let wd4 = _mm_set1_ps(f16_to_f32_hw((blk.add(108) as *const u16).read_unaligned()));
                let (sc16_i16, sc512_01, sc512_23) = unpack_q3_k_scales_avx512(blk.add(96), &c);
                let (w0, w1, w2, w3) = decode_q3_k_u3_256(blk, blk.add(32), &c);
                let yb = packed.add(i * M);

                let t0 = q3_k_eval_token256(
                    w0, w1, w2, w3, sc16_i16, sc512_01, sc512_23, &*yb, c.zero,
                );
                let t1 = q3_k_eval_token256(
                    w0, w1, w2, w3, sc16_i16, sc512_01, sc512_23, &*yb.add(1), c.zero,
                );
                let t2 = if M > 2 {
                    q3_k_eval_token256(
                        w0, w1, w2, w3, sc16_i16, sc512_01, sc512_23, &*yb.add(2), c.zero,
                    )
                } else {
                    zero256
                };
                let t3 = if M > 3 {
                    q3_k_eval_token256(
                        w0, w1, w2, w3, sc16_i16, sc512_01, sc512_23, &*yb.add(3), c.zero,
                    )
                } else {
                    zero256
                };
                let tot_lo = hsum256_4x_epi32(t0, t1, t2, t3);
                let d_lo = _mm_set_ps(
                    if M > 3 { (*yb.add(3)).d } else { 0.0 },
                    if M > 2 { (*yb.add(2)).d } else { 0.0 },
                    (*yb.add(1)).d,
                    (*yb).d,
                );
                sum_lo = _mm_fmadd_ps(_mm_mul_ps(wd4, d_lo), _mm_cvtepi32_ps(tot_lo), sum_lo);

                if M > 4 {
                    let t4 = q3_k_eval_token256(
                        w0, w1, w2, w3, sc16_i16, sc512_01, sc512_23, &*yb.add(4), c.zero,
                    );
                    let t5 = if M > 5 {
                        q3_k_eval_token256(
                            w0, w1, w2, w3, sc16_i16, sc512_01, sc512_23, &*yb.add(5), c.zero,
                        )
                    } else {
                        zero256
                    };
                    let tot_hi = hsum256_4x_epi32(t4, t5, zero256, zero256);
                    let d_hi = _mm_set_ps(
                        0.0,
                        0.0,
                        if M > 5 { (*yb.add(5)).d } else { 0.0 },
                        (*yb.add(4)).d,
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
            }
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
// SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/packed/out_ptr bounds.
unsafe fn matmul_q3_k_packed_general(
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
        let c = q3k_consts();
        for r in row_start..row_end {
            let w_ptr = mat_bytes.as_ptr().add(r * row_bytes);
            let mut accs = [0.0f32; MAX_PACKED_M];
            for i in 0..nb {
                let blk = w_ptr.add(i * BLOCK_Q3_K_BYTES);
                if i + 6 < nb {
                    prefetch_q3_k_raw(w_ptr.add((i + 6) * BLOCK_Q3_K_BYTES));
                } else if r + 1 < row_end {
                    let ni = i + 6 - nb;
                    if ni < nb {
                        prefetch_q3_k_raw(
                            mat_bytes.as_ptr().add((r + 1) * row_bytes + ni * BLOCK_Q3_K_BYTES),
                        );
                    }
                }
                let wd = f16_to_f32_hw((blk.add(108) as *const u16).read_unaligned());
                let (sc16_i16, sc512_01, sc512_23) = unpack_q3_k_scales_avx512(blk.add(96), &c);
                let (w0, w1, w2, w3) = decode_q3_k_u3_256(blk, blk.add(32), &c);
                let y_blk = packed.add(i * m_tok);
                for t in 0..m_tok {
                    let yb = &*y_blk.add(t);
                    let s256 = q3_k_eval_token256(
                        w0, w1, w2, w3, sc16_i16, sc512_01, sc512_23, yb, c.zero,
                    );
                    accs[t] = (wd * yb.d).mul_add(hsum256_epi32(s256) as f32, accs[t]);
                }
            }
            let ro = r - out_row_base;
            for t in 0..m_tok {
                *out_ptr.add(t * out_stride + ro) = accs[t];
            }
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
// SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat_bytes/packed/out_ptr bounds.
pub unsafe fn matmul_q3_k_packed_impl(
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
            2 => matmul_q3_k_raw_mt::<2>(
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
            3 => matmul_q3_k_raw_mt::<3>(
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
            4 => matmul_q3_k_raw_mt::<4>(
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
            5 => matmul_q3_k_raw_mt::<5>(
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
            6 => matmul_q3_k_raw_mt::<6>(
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
            _ => matmul_q3_k_packed_general(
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
pub unsafe fn matmul_q3_k_r4_m1(
    mat: *const BlockQ3KR4,
    nb: usize,
    row_start: usize,
    row_end: usize,
    y: *const BlockQ8K,
    out_at_r0: *mut f32,
) {
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/y/out_at_r0 bounds.
    unsafe {
        let c = q3k_consts();
        let rg_start = row_start / 4;
        let rg_end = (row_end + 3) / 4;
        let total_blks = rg_end * nb;
        for rg in rg_start..rg_end {
            let r_base = rg * 4;
            let g = mat.add(rg * nb);
            let mut acc4 = _mm_setzero_ps();
            for i in 0..nb {
                let b = &*g.add(i);
                let blk_idx = rg * nb + i;
                if blk_idx + 4 < total_blks {
                    prefetch_q3_k_r4(mat.add(blk_idx + 4));
                }
                let yb = &*y.add(i);
                let qp = yb.qs.as_ptr();
                let q0 = _mm512_loadu_si512(qp as *const __m512i);
                let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                let bs16 = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);
                let wd4 = _mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i));

                let a0 = q3_k_row_dot256(
                    b.hmask[0].as_ptr(),
                    b.qs[0].as_ptr(),
                    b.scales[0].as_ptr(),
                    q0,
                    q1,
                    q2,
                    q3,
                    bs16,
                    &c,
                );
                let b1 = &*fence_row_ptr!(a0, b as *const BlockQ3KR4);
                let a1 = q3_k_row_dot256(
                    b1.hmask[1].as_ptr(),
                    b1.qs[1].as_ptr(),
                    b1.scales[1].as_ptr(),
                    q0,
                    q1,
                    q2,
                    q3,
                    bs16,
                    &c,
                );
                let b2 = &*fence_row_ptr!(a1, b as *const BlockQ3KR4);
                let a2 = q3_k_row_dot256(
                    b2.hmask[2].as_ptr(),
                    b2.qs[2].as_ptr(),
                    b2.scales[2].as_ptr(),
                    q0,
                    q1,
                    q2,
                    q3,
                    bs16,
                    &c,
                );
                let b3 = &*fence_row_ptr!(a2, b as *const BlockQ3KR4);
                let a3 = q3_k_row_dot256(
                    b3.hmask[3].as_ptr(),
                    b3.qs[3].as_ptr(),
                    b3.scales[3].as_ptr(),
                    q0,
                    q1,
                    q2,
                    q3,
                    bs16,
                    &c,
                );

                let s4 = hsum256_4x_epi32(a0, a1, a2, a3);
                acc4 = _mm_fmadd_ps(
                    _mm_mul_ps(wd4, _mm_set1_ps(yb.d)),
                    _mm_cvtepi32_ps(s4),
                    acc4,
                );
            }
            store_r4_m1_slice(out_at_r0, r_base, row_start, row_end, acc4);
        }
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
// SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
pub unsafe fn matmul_q3_k_r4_mt<const M: usize>(
    mat: *const BlockQ3KR4,
    nb: usize,
    row_start: usize,
    row_end: usize,
    yp: *const BlockQ8K,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
    unsafe {
        let c = q3k_consts();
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
                if blk_idx + 4 < total_blks {
                    prefetch_q3_k_r4(mat.add(blk_idx + 4));
                }
                let yb = yp.add(i * M);

                for k in 0..4 {
                    let mut yb_k = yb;
                    if M >= 3 {
                        core::arch::asm!(
                            "/* {0} */",
                            inout(reg) yb_k,
                            options(nomem, nostack, preserves_flags)
                        );
                    }
                    let wd_k = _mm_set1_ps(f16_to_f32_hw(b.d[k]));
                    let (sc16_i16, sc512_01, sc512_23) =
                        unpack_q3_k_scales_avx512(b.scales[k].as_ptr(), &c);
                    let (w0, w1, w2, w3) =
                        decode_q3_k_u3_256(b.hmask[k].as_ptr(), b.qs[k].as_ptr(), &c);

                    let t0 = q3_k_eval_token256(
                        w0, w1, w2, w3, sc16_i16, sc512_01, sc512_23, &*yb_k, c.zero,
                    );
                    let t1 = q3_k_eval_token256(
                        w0, w1, w2, w3, sc16_i16, sc512_01, sc512_23, &*yb_k.add(1), c.zero,
                    );
                    let t2 = if M > 2 {
                        q3_k_eval_token256(
                            w0, w1, w2, w3, sc16_i16, sc512_01, sc512_23, &*yb_k.add(2), c.zero,
                        )
                    } else {
                        _mm512_castsi512_si256(c.zero)
                    };
                    let t3 = if M > 3 {
                        q3_k_eval_token256(
                            w0, w1, w2, w3, sc16_i16, sc512_01, sc512_23, &*yb_k.add(3), c.zero,
                        )
                    } else {
                        _mm512_castsi512_si256(c.zero)
                    };
                    let tot_lo = hsum256_4x_epi32(t0, t1, t2, t3);
                    let d_lo = _mm_set_ps(
                        if M > 3 { (*yb_k.add(3)).d } else { 0.0 },
                        if M > 2 { (*yb_k.add(2)).d } else { 0.0 },
                        (*yb_k.add(1)).d,
                        (*yb_k).d,
                    );
                    sum_lo[k] = _mm_fmadd_ps(
                        _mm_mul_ps(wd_k, d_lo),
                        _mm_cvtepi32_ps(tot_lo),
                        sum_lo[k],
                    );

                    if M > 4 {
                        let t4 = q3_k_eval_token256(
                            w0, w1, w2, w3, sc16_i16, sc512_01, sc512_23, &*yb_k.add(4), c.zero,
                        );
                        let t5 = if M > 5 {
                            q3_k_eval_token256(
                                w0, w1, w2, w3, sc16_i16, sc512_01, sc512_23, &*yb_k.add(5), c.zero,
                            )
                        } else {
                            _mm512_castsi512_si256(c.zero)
                        };
                        let t6 = if M > 6 {
                            q3_k_eval_token256(
                                w0, w1, w2, w3, sc16_i16, sc512_01, sc512_23, &*yb_k.add(6), c.zero,
                            )
                        } else {
                            _mm512_castsi512_si256(c.zero)
                        };
                        let t7 = if M > 7 {
                            q3_k_eval_token256(
                                w0, w1, w2, w3, sc16_i16, sc512_01, sc512_23, &*yb_k.add(7), c.zero,
                            )
                        } else {
                            _mm512_castsi512_si256(c.zero)
                        };
                        let tot_hi = hsum256_4x_epi32(t4, t5, t6, t7);
                        let d_hi = _mm_set_ps(
                            if M > 7 { (*yb_k.add(7)).d } else { 0.0 },
                            if M > 6 { (*yb_k.add(6)).d } else { 0.0 },
                            if M > 5 { (*yb_k.add(5)).d } else { 0.0 },
                            (*yb_k.add(4)).d,
                        );
                        sum_hi[k] = _mm_fmadd_ps(
                            _mm_mul_ps(wd_k, d_hi),
                            _mm_cvtepi32_ps(tot_hi),
                            sum_hi[k],
                        );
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
pub unsafe fn matmul_q3_k_r4_general(
    mat: *const BlockQ3KR4,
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
        let c = q3k_consts();
        let rg_start = row_start / 4;
        let rg_end = (row_end + 3) / 4;
        let total_blks = rg_end * nb;
        for rg in rg_start..rg_end {
            let r_base = rg * 4;
            let k0 = row_start.saturating_sub(r_base);
            let k1 = (row_end - r_base).min(4);
            let g = mat.add(rg * nb);
            let mut accs = [[0.0f32; MAX_PACKED_M]; 4];
            for i in 0..nb {
                let b = &*g.add(i);
                let blk_idx = rg * nb + i;
                if blk_idx + 4 < total_blks {
                    prefetch_q3_k_r4(mat.add(blk_idx + 4));
                }
                let yb_base = yp.add(i * m_tok);
                for k in k0..k1 {
                    let wd = f16_to_f32_hw(b.d[k]);
                    let (sc16_i16, sc512_01, sc512_23) =
                        unpack_q3_k_scales_avx512(b.scales[k].as_ptr(), &c);
                    let (w0, w1, w2, w3) =
                        decode_q3_k_u3_256(b.hmask[k].as_ptr(), b.qs[k].as_ptr(), &c);
                    for t in 0..m_tok {
                        let yb = &*yb_base.add(t);
                        let s256 = q3_k_eval_token256(
                            w0, w1, w2, w3, sc16_i16, sc512_01, sc512_23, yb, c.zero,
                        );
                        accs[k][t] = (wd * yb.d).mul_add(hsum256_epi32(s256) as f32, accs[k][t]);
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
pub unsafe fn dispatch_q3_k_r4(
    mat: *const BlockQ3KR4,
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
            1 => matmul_q3_k_r4_m1(mat, nb, row_start, row_end, packed, out_ptr.add(row_start)),
            2 => matmul_q3_k_r4_mt::<2>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            3 => matmul_q3_k_r4_mt::<3>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            4 => matmul_q3_k_r4_mt::<4>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            5 => matmul_q3_k_r4_mt::<5>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            6 => matmul_q3_k_r4_mt::<6>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            7 => matmul_q3_k_r4_mt::<7>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            8 => matmul_q3_k_r4_mt::<8>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            _ => matmul_q3_k_r4_general(mat, nb, row_start, row_end, packed, m, out_ptr, out_stride),
        }
    }
}
