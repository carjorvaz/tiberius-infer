use core::arch::x86_64::*;

use crate::cpu_iq::repack_r4::BlockIq3XxsR4;
use crate::cpu_iq::MAX_PACKED_M;
use crate::quants::BlockQ8K;
use crate::tables::IQ3XXS_GRID;
use super::common::{dpbusd_epi32, dpwssd_epi32, f16_to_f32_hw, fold512_to_256, hsum256_4x_epi32, hsum256_epi32, hsum_4x_epi32_256_to_m128, hsum_epi32, hsum_ps_256, pack_iq2xxs_4sc_zmm, pack_sc2_i16, pack_sc_iq2xxs_zmm, parity_signs_u64, store_r4_m1_slice, store_r4_row_group, transpose4_ps};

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
#[inline]
// SAFETY: caller ensures ptr covers a 98-byte raw IQ3_XXS block.
unsafe fn prefetch_iq3_xxs_raw(ptr: *const u8) {
    // SAFETY: offsets 0 and 64 both lie within [0, 98).
    unsafe {
        let pf = ptr as *const i8;
        _mm_prefetch(pf, _MM_HINT_T0);
        _mm_prefetch(pf.add(64), _MM_HINT_T0);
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
                prefetch_iq3_xxs_raw(w_ptr.add((i + 6) * 98));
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
                if i + 6 < nb {
                    let off = (i + 6) * 98;
                    prefetch_iq3_xxs_raw(r0.add(off));
                    prefetch_iq3_xxs_raw(r1.add(off));
                    prefetch_iq3_xxs_raw(r2.add(off));
                    prefetch_iq3_xxs_raw(r3.add(off));
                } else if r + 7 < row_end {
                    let ni = i + 6 - nb;
                    if ni < nb {
                        let off = ni * 98;
                        let nr0 = mat_bytes.as_ptr().add((r + 4) * row_bytes);
                        prefetch_iq3_xxs_raw(nr0.add(off));
                        prefetch_iq3_xxs_raw(nr0.add(row_bytes + off));
                        prefetch_iq3_xxs_raw(nr0.add(2 * row_bytes + off));
                        prefetch_iq3_xxs_raw(nr0.add(3 * row_bytes + off));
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
                    if i + 6 < nb {
                        let off = (i + 6) * 98;
                        prefetch_iq3_xxs_raw(w0_ptr.add(off));
                        prefetch_iq3_xxs_raw(w1_ptr.add(off));
                    } else if r + 3 < row_end {
                        let ni = i + 6 - nb;
                        if ni < nb {
                            let off = ni * 98;
                            let nw0 = mat_bytes.as_ptr().add((r + 2) * row_bytes);
                            prefetch_iq3_xxs_raw(nw0.add(off));
                            prefetch_iq3_xxs_raw(nw0.add(row_bytes + off));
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
                if i + 6 < nb {
                    prefetch_iq3_xxs_raw(w_ptr.add((i + 6) * 98));
                } else if r + 1 < row_end {
                    let ni = i + 6 - nb;
                    if ni < nb {
                        prefetch_iq3_xxs_raw(
                            mat_bytes.as_ptr().add((r + 1) * row_bytes + ni * 98),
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
            if i + 6 < nb {
                prefetch_iq3_xxs_raw(w_ptr.add((i + 6) * 98));
            }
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
                if i + 6 < nb {
                    let off = (i + 6) * 98;
                    prefetch_iq3_xxs_raw(wa_ptr.add(off));
                    prefetch_iq3_xxs_raw(wb_ptr.add(off));
                } else if r + 3 < row_end {
                    let ni = i + 6 - nb;
                    if ni < nb {
                        let off = ni * 98;
                        let nwa = mat_bytes.as_ptr().add((r + 2) * row_bytes);
                        prefetch_iq3_xxs_raw(nwa.add(off));
                        prefetch_iq3_xxs_raw(nwa.add(row_bytes + off));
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
                if i + 6 < nb {
                    prefetch_iq3_xxs_raw(w_ptr.add((i + 6) * 98));
                } else if r + 1 < row_end {
                    let ni = i + 6 - nb;
                    if ni < nb {
                        prefetch_iq3_xxs_raw(
                            mat_bytes.as_ptr().add((r + 1) * row_bytes + ni * 98),
                        );
                    }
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
