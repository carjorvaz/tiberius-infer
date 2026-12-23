use core::arch::x86_64::*;

use crate::cpu_iq::repack_r4::BlockIq2XxsR4;
use crate::cpu_iq::MAX_PACKED_M;
use crate::quants::BlockQ8K;
use crate::tables::IQ2XXS_GRID;
use super::common::{dpbusd_epi32, dpwssd_epi32, f16_to_f32_hw, fold512_to_256, hsum256_4x_epi32, hsum256_epi32, hsum_4x_epi32_256_to_m128, hsum_epi32, hsum_ps_256, load_sc2_perm_idx, pack_iq2xxs_4sc_zmm, pack_sc2_i16, pack_sc_iq2xxs_zmm, parity_signs_u64, store_r4_m1_slice, store_r4_row_group, transpose4_ps, unpack_4x_sc2_zmm};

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
        let m_lo4 = _mm_set1_epi8(0x0f);
        let one8 = _mm_set1_epi8(1);
        let (sc_idx0, sc_idx1, sc_idx2, sc_idx3) = load_sc2_perm_idx();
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
                        let sc32 = ($blk.sc4[$k].as_ptr() as *const u32).read_unaligned();
                        let sr = _mm_cvtsi32_si128(sc32 as i32);
                        let s8 = _mm_unpacklo_epi8(
                            _mm_and_si128(sr, m_lo4),
                            _mm_and_si128(_mm_srli_epi16(sr, 4), m_lo4),
                        );
                        let sc8_z = _mm512_castsi128_si512(_mm_cvtepu8_epi16(
                            _mm_or_si128(_mm_add_epi8(s8, s8), one8),
                        ));
                        let gp = $blk.gidx[$k].as_ptr();
                        let sp = $blk.signs[$k].as_ptr();
                        let w0 = iq2xxs_r4_gather8::<GATHER>(gp);
                        let m0 = (sp as *const u64).read_unaligned();
                        let mut sumi0 = dpwssd_epi32(
                            zero,
                            _mm512_maddubs_epi16(w0, _mm512_mask_sub_epi8(q0, m0, zero, q0)),
                            _mm512_permutexvar_epi16(sc_idx0, sc8_z),
                        );
                        let w1 = iq2xxs_r4_gather8::<GATHER>(gp.add(8));
                        let m1 = (sp.add(8) as *const u64).read_unaligned();
                        let mut sumi1 = dpwssd_epi32(
                            zero,
                            _mm512_maddubs_epi16(w1, _mm512_mask_sub_epi8(q1, m1, zero, q1)),
                            _mm512_permutexvar_epi16(sc_idx1, sc8_z),
                        );
                        let w2 = iq2xxs_r4_gather8::<GATHER>(gp.add(16));
                        let m2 = (sp.add(16) as *const u64).read_unaligned();
                        sumi0 = dpwssd_epi32(
                            sumi0,
                            _mm512_maddubs_epi16(w2, _mm512_mask_sub_epi8(q2, m2, zero, q2)),
                            _mm512_permutexvar_epi16(sc_idx2, sc8_z),
                        );
                        let w3 = iq2xxs_r4_gather8::<GATHER>(gp.add(24));
                        let m3 = (sp.add(24) as *const u64).read_unaligned();
                        sumi1 = dpwssd_epi32(
                            sumi1,
                            _mm512_maddubs_epi16(w3, _mm512_mask_sub_epi8(q3, m3, zero, q3)),
                            _mm512_permutexvar_epi16(sc_idx3, sc8_z),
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
        let zero256 = _mm512_castsi512_si256(zero);
        let m_lo4 = _mm_set1_epi8(0x0f);
        let one8 = _mm_set1_epi8(1);
        let v_eighth = _mm_set1_ps(0.125f32);

        let rg_start = row_start / 4;
        let rg_end = (row_end + 3) / 4;
        let total_blks = rg_end * nb;
        for rg in rg_start..rg_end {
            let r_base = rg * 4;
            let g = mat.add(rg * nb);
            let mut sum8 = [_mm256_setzero_ps(); 4];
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
                let d8 = if M > 4 {
                    let d_hi = _mm_set_ps(
                        if M > 7 { (*yb.add(7)).d } else { 0.0 },
                        if M > 6 { (*yb.add(6)).d } else { 0.0 },
                        if M > 5 { (*yb.add(5)).d } else { 0.0 },
                        (*yb.add(4)).d,
                    );
                    _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(d_lo), d_hi)
                } else {
                    _mm256_castps128_ps256(d_lo)
                };
                let wd4 = _mm_mul_ps(
                    _mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i)),
                    v_eighth,
                );

                for k in 0..4 {
                    let mut yb_k = yb;
                    let mut b_p = b as *const BlockIq2XxsR4;
                    if M >= 3 {
                        core::arch::asm!(
                            "/* {0} {1} */",
                            inout(reg) yb_k,
                            inout(reg) b_p,
                            options(nomem, nostack, preserves_flags)
                        );
                    }
                    let bk = &*b_p;
                    let sc32 = (bk.sc4[k].as_ptr() as *const u32).read_unaligned();
                    let sr = _mm_cvtsi32_si128(sc32 as i32);
                    let s8 = _mm_unpacklo_epi8(
                        _mm_and_si128(sr, m_lo4),
                        _mm_and_si128(_mm_srli_epi16(sr, 4), m_lo4),
                    );
                    let sc8_b = _mm_or_si128(_mm_add_epi8(s8, s8), one8);
                    let (sc0, sc1, sc2, sc3) = unpack_4x_sc2_zmm(sc8_b);

                    let gp = bk.gidx[k].as_ptr();
                    let sp = bk.signs[k].as_ptr();
                    let w0 = iq2xxs_r4_gather8::<GATHER>(gp);
                    let w1 = iq2xxs_r4_gather8::<GATHER>(gp.add(8));
                    let w2 = iq2xxs_r4_gather8::<GATHER>(gp.add(16));
                    let w3 = iq2xxs_r4_gather8::<GATHER>(gp.add(24));
                    let m0 = (sp as *const u64).read_unaligned();
                    let m1 = (sp.add(8) as *const u64).read_unaligned();
                    let m2 = (sp.add(16) as *const u64).read_unaligned();
                    let m3 = (sp.add(24) as *const u64).read_unaligned();

                    let eval_yt = |yt: &BlockQ8K| -> __m256i {
                        let qp = yt.qs.as_ptr();
                        let q0 = _mm512_loadu_si512(qp as *const __m512i);
                        let mut sumi0 = dpwssd_epi32(
                            zero,
                            _mm512_maddubs_epi16(w0, _mm512_mask_sub_epi8(q0, m0, zero, q0)),
                            sc0,
                        );
                        let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                        let mut sumi1 = dpwssd_epi32(
                            zero,
                            _mm512_maddubs_epi16(w1, _mm512_mask_sub_epi8(q1, m1, zero, q1)),
                            sc1,
                        );
                        let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                        sumi0 = dpwssd_epi32(
                            sumi0,
                            _mm512_maddubs_epi16(w2, _mm512_mask_sub_epi8(q2, m2, zero, q2)),
                            sc2,
                        );
                        let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                        sumi1 = dpwssd_epi32(
                            sumi1,
                            _mm512_maddubs_epi16(w3, _mm512_mask_sub_epi8(q3, m3, zero, q3)),
                            sc3,
                        );
                        fold512_to_256(_mm512_add_epi32(sumi0, sumi1))
                    };
                    let eval_pair_yt = |ya: &BlockQ8K, yb_t: &BlockQ8K| -> (__m256i, __m256i) {
                        let qpa = ya.qs.as_ptr();
                        let qpb = yb_t.qs.as_ptr();
                        let qa0 = _mm512_loadu_si512(qpa as *const __m512i);
                        let qb0 = _mm512_loadu_si512(qpb as *const __m512i);
                        let pa0 = _mm512_maddubs_epi16(
                            w0,
                            _mm512_mask_sub_epi8(qa0, m0, zero, qa0),
                        );
                        let pb0 = _mm512_maddubs_epi16(
                            w0,
                            _mm512_mask_sub_epi8(qb0, m0, zero, qb0),
                        );
                        let mut sa0 = dpwssd_epi32(zero, pa0, sc0);
                        let mut sb0 = dpwssd_epi32(zero, pb0, sc0);
                        let qa1 = _mm512_loadu_si512(qpa.add(64) as *const __m512i);
                        let qb1 = _mm512_loadu_si512(qpb.add(64) as *const __m512i);
                        let pa1 = _mm512_maddubs_epi16(
                            w1,
                            _mm512_mask_sub_epi8(qa1, m1, zero, qa1),
                        );
                        let pb1 = _mm512_maddubs_epi16(
                            w1,
                            _mm512_mask_sub_epi8(qb1, m1, zero, qb1),
                        );
                        let mut sa1 = dpwssd_epi32(zero, pa1, sc1);
                        let mut sb1 = dpwssd_epi32(zero, pb1, sc1);
                        let qa2 = _mm512_loadu_si512(qpa.add(128) as *const __m512i);
                        let qb2 = _mm512_loadu_si512(qpb.add(128) as *const __m512i);
                        let pa2 = _mm512_maddubs_epi16(
                            w2,
                            _mm512_mask_sub_epi8(qa2, m2, zero, qa2),
                        );
                        let pb2 = _mm512_maddubs_epi16(
                            w2,
                            _mm512_mask_sub_epi8(qb2, m2, zero, qb2),
                        );
                        sa0 = dpwssd_epi32(sa0, pa2, sc2);
                        sb0 = dpwssd_epi32(sb0, pb2, sc2);
                        let qa3 = _mm512_loadu_si512(qpa.add(192) as *const __m512i);
                        let qb3 = _mm512_loadu_si512(qpb.add(192) as *const __m512i);
                        let pa3 = _mm512_maddubs_epi16(
                            w3,
                            _mm512_mask_sub_epi8(qa3, m3, zero, qa3),
                        );
                        let pb3 = _mm512_maddubs_epi16(
                            w3,
                            _mm512_mask_sub_epi8(qb3, m3, zero, qb3),
                        );
                        sa1 = dpwssd_epi32(sa1, pa3, sc3);
                        sb1 = dpwssd_epi32(sb1, pb3, sc3);
                        (
                            fold512_to_256(_mm512_add_epi32(sa0, sa1)),
                            fold512_to_256(_mm512_add_epi32(sb0, sb1)),
                        )
                    };

                    let (t0, t1) = eval_pair_yt(&*yb_k, &*yb_k.add(1));
                    let (t2, t3) = if M >= 4 {
                        eval_pair_yt(&*yb_k.add(2), &*yb_k.add(3))
                    } else if M == 3 {
                        (eval_yt(&*yb_k.add(2)), zero256)
                    } else {
                        (zero256, zero256)
                    };
                    let tot_lo = hsum256_4x_epi32(t0, t1, t2, t3);

                    if M > 4 {
                        let yb_hi = fence_row_ptr!(_mm256_castsi128_si256(tot_lo), yb_k);
                        let (t4, t5) = if M >= 6 {
                            eval_pair_yt(&*yb_hi.add(4), &*yb_hi.add(5))
                        } else {
                            (eval_yt(&*yb_hi.add(4)), zero256)
                        };
                        let (t6, t7) = if M >= 8 {
                            eval_pair_yt(&*yb_hi.add(6), &*yb_hi.add(7))
                        } else if M == 7 {
                            (eval_yt(&*yb_hi.add(6)), zero256)
                        } else {
                            (zero256, zero256)
                        };
                        let tot_hi = hsum256_4x_epi32(t4, t5, t6, t7);
                        let tot8 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(tot_lo), tot_hi);
                        let wd_k = match k {
                            0 => _mm_shuffle_ps(wd4, wd4, 0x00),
                            1 => _mm_shuffle_ps(wd4, wd4, 0x55),
                            2 => _mm_shuffle_ps(wd4, wd4, 0xaa),
                            _ => _mm_shuffle_ps(wd4, wd4, 0xff),
                        };
                        let wd_k8 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(wd_k), wd_k);
                        sum8[k] = _mm256_fmadd_ps(
                            _mm256_mul_ps(wd_k8, d8),
                            _mm256_cvtepi32_ps(tot8),
                            sum8[k],
                        );
                    } else {
                        let wd_k = match k {
                            0 => _mm_shuffle_ps(wd4, wd4, 0x00),
                            1 => _mm_shuffle_ps(wd4, wd4, 0x55),
                            2 => _mm_shuffle_ps(wd4, wd4, 0xaa),
                            _ => _mm_shuffle_ps(wd4, wd4, 0xff),
                        };
                        let s_lo = _mm_fmadd_ps(
                            _mm_mul_ps(wd_k, _mm256_castps256_ps128(d8)),
                            _mm_cvtepi32_ps(tot_lo),
                            _mm256_castps256_ps128(sum8[k]),
                        );
                        sum8[k] = _mm256_castps128_ps256(s_lo);
                    }
                }
            }
            let (c0, c1, c2, c3) = transpose4_ps(
                _mm256_castps256_ps128(sum8[0]),
                _mm256_castps256_ps128(sum8[1]),
                _mm256_castps256_ps128(sum8[2]),
                _mm256_castps256_ps128(sum8[3]),
            );
            store_r4_row_group(out_ptr, out_stride, 0, r_base, row_start, row_end, c0);
            store_r4_row_group(out_ptr, out_stride, 1, r_base, row_start, row_end, c1);
            if M > 2 {
                store_r4_row_group(out_ptr, out_stride, 2, r_base, row_start, row_end, c2);
            }
            if M > 3 {
                store_r4_row_group(out_ptr, out_stride, 3, r_base, row_start, row_end, c3);
            }
            if M > 4 {
                let (c4, c5, c6, c7) = transpose4_ps(
                    _mm256_extractf128_ps::<1>(sum8[0]),
                    _mm256_extractf128_ps::<1>(sum8[1]),
                    _mm256_extractf128_ps::<1>(sum8[2]),
                    _mm256_extractf128_ps::<1>(sum8[3]),
                );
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
                    let mut b_p = b as *const BlockIq2XxsR4;
                    core::arch::asm!(
                        "/* {0} {1} */",
                        inout(reg) yb_k,
                        inout(reg) b_p,
                        options(nomem, nostack, preserves_flags)
                    );
                    let bk = &*b_p;
                    let wd = f16_to_f32_hw(bk.d[k]) * 0.125f32;
                    let wd4 = _mm_set1_ps(wd);
                    let sc32 = (bk.sc4[k].as_ptr() as *const u32).read_unaligned();
                    let sr = _mm_cvtsi32_si128(sc32 as i32);
                    let s8 = _mm_unpacklo_epi8(
                        _mm_and_si128(sr, m_lo4),
                        _mm_and_si128(_mm_srli_epi16(sr, 4), m_lo4),
                    );
                    let sc8_b = _mm_or_si128(_mm_add_epi8(s8, s8), one8);
                    let (sc0, sc1, sc2, sc3) = unpack_4x_sc2_zmm(sc8_b);

                    let gp = bk.gidx[k].as_ptr();
                    let sp = bk.signs[k].as_ptr();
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
                        let mut sumi0 = dpwssd_epi32(
                            zero,
                            _mm512_maddubs_epi16(w0, _mm512_mask_sub_epi8(q0, m0, zero, q0)),
                            sc0,
                        );
                        let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                        let mut sumi1 = dpwssd_epi32(
                            zero,
                            _mm512_maddubs_epi16(w1, _mm512_mask_sub_epi8(q1, m1, zero, q1)),
                            sc1,
                        );
                        let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                        sumi0 = dpwssd_epi32(
                            sumi0,
                            _mm512_maddubs_epi16(w2, _mm512_mask_sub_epi8(q2, m2, zero, q2)),
                            sc2,
                        );
                        let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                        sumi1 = dpwssd_epi32(
                            sumi1,
                            _mm512_maddubs_epi16(w3, _mm512_mask_sub_epi8(q3, m3, zero, q3)),
                            sc3,
                        );
                        fold512_to_256(_mm512_add_epi32(sumi0, sumi1))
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
