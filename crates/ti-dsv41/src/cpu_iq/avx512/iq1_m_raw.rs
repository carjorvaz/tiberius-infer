use core::arch::x86_64::*;

use crate::cpu_iq::MAX_PACKED_M;
use crate::quants::{BlockQ8K, IQ1M_DELTA};
use super::common::{dpbusd_epi32, dpwssd_epi32, f16_to_f32_hw, fold512_to_256, hsum256_4x_epi32, hsum256_epi32, hsum_epi32, hsum_ps_256, iq1m_r4_gather_pair, pack_sc4_i16, sc4_perm_idx, IQ1M_SC16_U16_LUT, IQ1M_SC2_I16_LUT, IQ1M_SC8_LUT, IQ1S_GRID_4X8, IQ1S_GRID_8X8};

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
