use core::arch::x86_64::*;

use crate::cpu_iq::repack_r4::BlockIq3SR4;
use crate::cpu_iq::MAX_PACKED_M;
use crate::quants::BlockQ8K;
use crate::tables::IQ3S_GRID;
use super::common::{dpbusd_epi32, dpwssd_epi32, f16_to_f32_hw, fold512_to_256, hsum256_4x_epi32, hsum256_epi32, hsum_4x_epi32_256_to_m128, hsum_epi32, hsum_ps_256, pack_sc2_i16, store_r4_m1_slice, store_r4_row_group, transpose4_ps};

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
#[inline]
// SAFETY: caller ensures ptr covers a 110-byte raw IQ3_S block.
unsafe fn prefetch_iq3_s_raw(ptr: *const u8) {
    // SAFETY: offsets 0 and 64 both lie within [0, 110).
    unsafe {
        let pf = ptr as *const i8;
        _mm_prefetch(pf, _MM_HINT_T0);
        _mm_prefetch(pf.add(64), _MM_HINT_T0);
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
            if i + 6 < nb {
                prefetch_iq3_s_raw(w_ptr.add((i + 6) * 110));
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
            if i + 6 < nb {
                prefetch_iq3_s_raw(w_ptr.add((i + 6) * 110));
            }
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
                if i + 6 < nb {
                    let off = (i + 6) * 110;
                    prefetch_iq3_s_raw(r0.add(off));
                    prefetch_iq3_s_raw(r1.add(off));
                    prefetch_iq3_s_raw(r2.add(off));
                    prefetch_iq3_s_raw(r3.add(off));
                } else if r + 7 < row_end {
                    let ni = i + 6 - nb;
                    if ni < nb {
                        let off = ni * 110;
                        let nr0 = mat_bytes.as_ptr().add((r + 4) * row_bytes);
                        prefetch_iq3_s_raw(nr0.add(off));
                        prefetch_iq3_s_raw(nr0.add(row_bytes + off));
                        prefetch_iq3_s_raw(nr0.add(2 * row_bytes + off));
                        prefetch_iq3_s_raw(nr0.add(3 * row_bytes + off));
                    }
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
                if i + 6 < nb {
                    prefetch_iq3_s_raw(w_ptr.add((i + 6) * 110));
                } else if r + 1 < row_end {
                    let ni = i + 6 - nb;
                    if ni < nb {
                        prefetch_iq3_s_raw(
                            mat_bytes.as_ptr().add((r + 1) * row_bytes + ni * 110),
                        );
                    }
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
