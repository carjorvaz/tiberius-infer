use super::*;

#[inline]
#[target_feature(enable = "avx512f,avx512vl")]
// SAFETY: Caller must verify AVX-512F/VL support and that y_packed[off..off+2] is readable.
unsafe fn load_q8_1_pair(y_packed: *const BlockQ8_1, off: usize) -> (__m512i, f32, f32, f32) {
    let y0 = &*y_packed.add(off);
    let y1 = &*y_packed.add(off + 1);
    let lo = _mm256_loadu_si256(y0.qs.as_ptr() as *const __m256i);
    let hi = _mm256_loadu_si256(y1.qs.as_ptr() as *const __m256i);
    let q64 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
    (q64, y0.d, y1.d, y0.hx + y1.hx)
}

#[inline]
#[target_feature(enable = "avx512f,avx512vl")]
// SAFETY: Caller must verify AVX-512F/VL support and that y_packed[off..off+2] is readable.
unsafe fn load_q8_1_pair_perm(y_packed: *const BlockQ8_1, off: usize) -> (__m512i, f32, f32) {
    let y0 = &*y_packed.add(off);
    let y1 = &*y_packed.add(off + 1);
    let p0 = y0.qs.as_ptr() as *const __m128i;
    let p1 = y1.qs.as_ptr() as *const __m128i;
    let lo = _mm256_inserti128_si256::<1>(
        _mm256_castsi128_si256(_mm_loadu_si128(p0)),
        _mm_loadu_si128(p1),
    );
    let hi = _mm256_inserti128_si256::<1>(
        _mm256_castsi128_si256(_mm_loadu_si128(p0.add(1))),
        _mm_loadu_si128(p1.add(1)),
    );
    (_mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi), y0.d, y1.d)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/F16C support and valid r4/y_packed/out bounds for M=1.
unsafe fn iq4_nl_m1(
    r4: *const BlockIq4NlR4,
    nb_pair: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8_1,
    out: *mut f32,
    _out_stride: usize,
) {
    if nb_pair == 0 {
        return;
    }
    const BLK_BYTES: usize = core::mem::size_of::<BlockIq4NlR4>();
    let zero = _mm512_setzero_si512();
    let zf = _mm256_setzero_ps();
    let mask0f = _mm256_set1_epi8(0x0f);
    let v_128 = _mm512_set1_epi8(-128i8);
    let lut_p128 = _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL_P128.as_ptr() as *const __m128i));
    let end_blk = (r1 / 4) * nb_pair;

    for rg in (r0 / 4)..(r1 / 4) {
        let mut acc0 = zf;
        let mut acc1 = zf;
        let mut acc2 = zf;
        let mut acc3 = zf;
        let rg_base = rg * nb_pair;
        for bp in 0..nb_pair {
            let idx = rg_base + bp;
            if idx + 14 < end_blk {
                prefetch_blk::<BLK_BYTES>(r4.add(idx + 14) as *const u8);
            }
            let blk = &*r4.add(idx);
            let (q64, yd0, yd1) = load_q8_1_pair_perm(y_packed, bp * 2);
            let bias_dp = dpbusd_epi32(zero, v_128, q64);
            let bias_256 = _mm256_add_epi32(
                _mm512_castsi512_si256(bias_dp),
                _mm512_extracti64x4_epi64::<1>(bias_dp),
            );
            let s0_v = _mm_mul_ps(cvt_f16x4_m128(&blk.d0), _mm_set1_ps(yd0));
            let s1_v = _mm_mul_ps(cvt_f16x4_m128(&blk.d1), _mm_set1_ps(yd1));

            macro_rules! row_step {
                ($r:expr, $shuf:expr, $acc:ident) => {
                    let q01 = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(_mm_loadu_si128(blk.qs0[$r].as_ptr() as *const __m128i)),
                        _mm_loadu_si128(blk.qs1[$r].as_ptr() as *const __m128i),
                    );
                    let lo = _mm256_and_si256(q01, mask0f);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(q01, 4), mask0f);
                    let nibs = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
                    let w_u8 = _mm512_shuffle_epi8(lut_p128, nibs);
                    let dp = dpbusd_epi32(zero, w_u8, q64);
                    let s256 = _mm256_sub_epi32(
                        _mm256_add_epi32(
                            _mm512_castsi512_si256(dp),
                            _mm512_extracti64x4_epi64::<1>(dp),
                        ),
                        bias_256,
                    );
                    let scale = _mm256_insertf128_ps::<1>(
                        _mm256_castps128_ps256(_mm_permute_ps::<$shuf>(s0_v)),
                        _mm_permute_ps::<$shuf>(s1_v),
                    );
                    $acc = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(s256), $acc);
                };
            }
            row_step!(0, 0x00, acc0);
            row_step!(1, 0x55, acc1);
            row_step!(2, 0xaa, acc2);
            row_step!(3, 0xff, acc3);
        }
        let row_base = rg * 4 - r0;
        *out.add(row_base) = hsum_ps_256(acc0);
        *out.add(row_base + 1) = hsum_ps_256(acc1);
        *out.add(row_base + 2) = hsum_ps_256(acc2);
        *out.add(row_base + 3) = hsum_ps_256(acc3);
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/F16C support and valid r4/y_packed/out bounds for M=2.
unsafe fn iq4_nl_m2(
    r4: *const BlockIq4NlR4,
    nb_pair: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8_1,
    out: *mut f32,
    out_stride: usize,
) {
    if nb_pair == 0 {
        return;
    }
    const BLK_BYTES: usize = core::mem::size_of::<BlockIq4NlR4>();
    let zero = _mm512_setzero_si512();
    let zf = _mm256_setzero_ps();
    let mask0f = _mm256_set1_epi8(0x0f);
    let v_128 = _mm512_set1_epi8(-128i8);
    let lut_p128 = _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL_P128.as_ptr() as *const __m128i));
    let nb_q8 = nb_pair * 2;
    let end_blk = (r1 / 4) * nb_pair;

    for rg in (r0 / 4)..(r1 / 4) {
        let mut a00 = zf;
        let mut a01 = zf;
        let mut a02 = zf;
        let mut a03 = zf;
        let mut a10 = zf;
        let mut a11 = zf;
        let mut a12 = zf;
        let mut a13 = zf;
        let rg_base = rg * nb_pair;
        for bp in 0..nb_pair {
            let idx = rg_base + bp;
            if idx + 14 < end_blk {
                prefetch_blk::<BLK_BYTES>(r4.add(idx + 14) as *const u8);
            }
            let blk = &*r4.add(idx);
            let (q0, y0d0, y0d1) = load_q8_1_pair_perm(y_packed, bp * 2);
            let (q1, y1d0, y1d1) = load_q8_1_pair_perm(y_packed, nb_q8 + bp * 2);
            let b0_dp = dpbusd_epi32(zero, v_128, q0);
            let b1_dp = dpbusd_epi32(zero, v_128, q1);
            let b0_256 = _mm256_add_epi32(
                _mm512_castsi512_si256(b0_dp),
                _mm512_extracti64x4_epi64::<1>(b0_dp),
            );
            let b1_256 = _mm256_add_epi32(
                _mm512_castsi512_si256(b1_dp),
                _mm512_extracti64x4_epi64::<1>(b1_dp),
            );
            let d0_v = cvt_f16x4_m128(&blk.d0);
            let d1_v = cvt_f16x4_m128(&blk.d1);
            let s00_v = _mm_mul_ps(d0_v, _mm_set1_ps(y0d0));
            let s01_v = _mm_mul_ps(d1_v, _mm_set1_ps(y0d1));
            let s10_v = _mm_mul_ps(d0_v, _mm_set1_ps(y1d0));
            let s11_v = _mm_mul_ps(d1_v, _mm_set1_ps(y1d1));

            macro_rules! row_step {
                ($r:expr, $shuf:expr, $x0:ident, $x1:ident) => {
                    let q01 = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(_mm_loadu_si128(blk.qs0[$r].as_ptr() as *const __m128i)),
                        _mm_loadu_si128(blk.qs1[$r].as_ptr() as *const __m128i),
                    );
                    let lo = _mm256_and_si256(q01, mask0f);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(q01, 4), mask0f);
                    let nibs = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
                    let w_u8 = _mm512_shuffle_epi8(lut_p128, nibs);
                    let dp0 = dpbusd_epi32(zero, w_u8, q0);
                    let dp1 = dpbusd_epi32(zero, w_u8, q1);
                    let u0 = _mm256_sub_epi32(
                        _mm256_add_epi32(
                            _mm512_castsi512_si256(dp0),
                            _mm512_extracti64x4_epi64::<1>(dp0),
                        ),
                        b0_256,
                    );
                    let u1 = _mm256_sub_epi32(
                        _mm256_add_epi32(
                            _mm512_castsi512_si256(dp1),
                            _mm512_extracti64x4_epi64::<1>(dp1),
                        ),
                        b1_256,
                    );
                    let sc0 = _mm256_insertf128_ps::<1>(
                        _mm256_castps128_ps256(_mm_permute_ps::<$shuf>(s00_v)),
                        _mm_permute_ps::<$shuf>(s01_v),
                    );
                    let sc1 = _mm256_insertf128_ps::<1>(
                        _mm256_castps128_ps256(_mm_permute_ps::<$shuf>(s10_v)),
                        _mm_permute_ps::<$shuf>(s11_v),
                    );
                    $x0 = _mm256_fmadd_ps(sc0, _mm256_cvtepi32_ps(u0), $x0);
                    $x1 = _mm256_fmadd_ps(sc1, _mm256_cvtepi32_ps(u1), $x1);
                };
            }
            row_step!(0, 0x00, a00, a10);
            row_step!(1, 0x55, a01, a11);
            row_step!(2, 0xaa, a02, a12);
            row_step!(3, 0xff, a03, a13);
        }
        let row_base = rg * 4 - r0;
        *out.add(row_base) = hsum_ps_256(a00);
        *out.add(row_base + 1) = hsum_ps_256(a01);
        *out.add(row_base + 2) = hsum_ps_256(a02);
        *out.add(row_base + 3) = hsum_ps_256(a03);
        *out.add(out_stride + row_base) = hsum_ps_256(a10);
        *out.add(out_stride + row_base + 1) = hsum_ps_256(a11);
        *out.add(out_stride + row_base + 2) = hsum_ps_256(a12);
        *out.add(out_stride + row_base + 3) = hsum_ps_256(a13);
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/F16C support and valid r4/y_packed/out bounds for M=3.
unsafe fn iq4_nl_m3(
    r4: *const BlockIq4NlR4,
    nb_pair: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8_1,
    out: *mut f32,
    out_stride: usize,
) {
    if nb_pair == 0 {
        return;
    }
    const BLK_BYTES: usize = core::mem::size_of::<BlockIq4NlR4>();
    let zero = _mm512_setzero_si512();
    let z128 = _mm_setzero_si128();
    let zf = _mm_setzero_ps();
    let mask0f = _mm256_set1_epi8(0x0f);
    let v_128 = _mm512_set1_epi8(-128i8);
    let lut_p128 =
        _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL_P128.as_ptr() as *const __m128i));
    let nb_q8 = nb_pair * 2;
    let end_blk = (r1 / 4) * nb_pair;

    for rg in (r0 / 4)..(r1 / 4) {
        let mut acc0 = zf;
        let mut acc1 = zf;
        let mut acc2 = zf;
        let mut acc3 = zf;
        let rg_base = rg * nb_pair;
        for bp in 0..nb_pair {
            let idx = rg_base + bp;
            if idx + 14 < end_blk {
                prefetch_blk::<BLK_BYTES>(r4.add(idx + 14) as *const u8);
            }
            let blk = &*r4.add(idx);
            let (q0, y0d0, y0d1) = load_q8_1_pair_perm(y_packed, bp * 2);
            let (q1, y1d0, y1d1) = load_q8_1_pair_perm(y_packed, nb_q8 + bp * 2);
            let (q2, y2d0, y2d1) = load_q8_1_pair_perm(y_packed, 2 * nb_q8 + bp * 2);
            let b0_dp = dpbusd_epi32(zero, v_128, q0);
            let b1_dp = dpbusd_epi32(zero, v_128, q1);
            let b2_dp = dpbusd_epi32(zero, v_128, q2);
            let b0 = _mm256_add_epi32(_mm512_castsi512_si256(b0_dp), _mm512_extracti64x4_epi64::<1>(b0_dp));
            let b1 = _mm256_add_epi32(_mm512_castsi512_si256(b1_dp), _mm512_extracti64x4_epi64::<1>(b1_dp));
            let b2 = _mm256_add_epi32(_mm512_castsi512_si256(b2_dp), _mm512_extracti64x4_epi64::<1>(b2_dp));
            let yd0_v = _mm_setr_ps(y0d0, y1d0, y2d0, 0.0);
            let yd1_v = _mm_setr_ps(y0d1, y1d1, y2d1, 0.0);
            let d0_arr = cvt_f16x4_f32(&blk.d0);
            let d1_arr = cvt_f16x4_f32(&blk.d1);

            macro_rules! row_step {
                ($r:expr, $acc:ident) => {
                    let q01 = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(_mm_loadu_si128(blk.qs0[$r].as_ptr() as *const __m128i)),
                        _mm_loadu_si128(blk.qs1[$r].as_ptr() as *const __m128i),
                    );
                    let lo = _mm256_and_si256(q01, mask0f);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(q01, 4), mask0f);
                    let nibs = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
                    let w_u8 = _mm512_shuffle_epi8(lut_p128, nibs);
                    let dp0 = dpbusd_epi32(zero, w_u8, q0);
                    let dp1 = dpbusd_epi32(zero, w_u8, q1);
                    let dp2 = dpbusd_epi32(zero, w_u8, q2);
                    let s0 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp0), _mm512_extracti64x4_epi64::<1>(dp0)), b0);
                    let s1 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp1), _mm512_extracti64x4_epi64::<1>(dp1)), b1);
                    let s2 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp2), _mm512_extracti64x4_epi64::<1>(dp2)), b2);
                    let sum0 = hsum_4x_epi32_128_to_m128(
                        _mm256_castsi256_si128(s0),
                        _mm256_castsi256_si128(s1),
                        _mm256_castsi256_si128(s2),
                        z128,
                    );
                    let sum1 = hsum_4x_epi32_128_to_m128(
                        _mm256_extracti128_si256::<1>(s0),
                        _mm256_extracti128_si256::<1>(s1),
                        _mm256_extracti128_si256::<1>(s2),
                        z128,
                    );
                    $acc = _mm_fmadd_ps(
                        _mm_mul_ps(_mm_set1_ps(d0_arr[$r]), yd0_v),
                        _mm_cvtepi32_ps(sum0),
                        $acc,
                    );
                    $acc = _mm_fmadd_ps(
                        _mm_mul_ps(_mm_set1_ps(d1_arr[$r]), yd1_v),
                        _mm_cvtepi32_ps(sum1),
                        $acc,
                    );
                };
            }
            row_step!(0, acc0);
            row_step!(1, acc1);
            row_step!(2, acc2);
            row_step!(3, acc3);
        }
        let row_base = rg * 4 - r0;
        let mut v0 = [0.0f32; 4];
        let mut v1 = [0.0f32; 4];
        let mut v2 = [0.0f32; 4];
        let mut v3 = [0.0f32; 4];
        _mm_storeu_ps(v0.as_mut_ptr(), acc0);
        _mm_storeu_ps(v1.as_mut_ptr(), acc1);
        _mm_storeu_ps(v2.as_mut_ptr(), acc2);
        _mm_storeu_ps(v3.as_mut_ptr(), acc3);
        for t in 0..3 {
            *out.add(t * out_stride + row_base) = v0[t];
            *out.add(t * out_stride + row_base + 1) = v1[t];
            *out.add(t * out_stride + row_base + 2) = v2[t];
            *out.add(t * out_stride + row_base + 3) = v3[t];
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/F16C support and valid r4/y_packed/out bounds for M=4.
unsafe fn iq4_nl_m4(
    r4: *const BlockIq4NlR4,
    nb_pair: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8_1,
    out: *mut f32,
    out_stride: usize,
) {
    if nb_pair == 0 {
        return;
    }
    const BLK_BYTES: usize = core::mem::size_of::<BlockIq4NlR4>();
    let zero = _mm512_setzero_si512();
    let zf = _mm_setzero_ps();
    let mask0f = _mm256_set1_epi8(0x0f);
    let v_128 = _mm512_set1_epi8(-128i8);
    let lut_p128 =
        _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL_P128.as_ptr() as *const __m128i));
    let nb_q8 = nb_pair * 2;
    let end_blk = (r1 / 4) * nb_pair;

    for rg in (r0 / 4)..(r1 / 4) {
        let mut acc0 = zf;
        let mut acc1 = zf;
        let mut acc2 = zf;
        let mut acc3 = zf;
        let rg_base = rg * nb_pair;
        for bp in 0..nb_pair {
            let idx = rg_base + bp;
            if idx + 14 < end_blk {
                prefetch_blk::<BLK_BYTES>(r4.add(idx + 14) as *const u8);
            }
            let blk = &*r4.add(idx);
            let (q0, y0d0, y0d1) = load_q8_1_pair_perm(y_packed, bp * 2);
            let (q1, y1d0, y1d1) = load_q8_1_pair_perm(y_packed, nb_q8 + bp * 2);
            let (q2, y2d0, y2d1) = load_q8_1_pair_perm(y_packed, 2 * nb_q8 + bp * 2);
            let (q3, y3d0, y3d1) = load_q8_1_pair_perm(y_packed, 3 * nb_q8 + bp * 2);
            let b0_dp = dpbusd_epi32(zero, v_128, q0);
            let b1_dp = dpbusd_epi32(zero, v_128, q1);
            let b2_dp = dpbusd_epi32(zero, v_128, q2);
            let b3_dp = dpbusd_epi32(zero, v_128, q3);
            let b0 = _mm256_add_epi32(_mm512_castsi512_si256(b0_dp), _mm512_extracti64x4_epi64::<1>(b0_dp));
            let b1 = _mm256_add_epi32(_mm512_castsi512_si256(b1_dp), _mm512_extracti64x4_epi64::<1>(b1_dp));
            let b2 = _mm256_add_epi32(_mm512_castsi512_si256(b2_dp), _mm512_extracti64x4_epi64::<1>(b2_dp));
            let b3 = _mm256_add_epi32(_mm512_castsi512_si256(b3_dp), _mm512_extracti64x4_epi64::<1>(b3_dp));
            let yd0_v = _mm_setr_ps(y0d0, y1d0, y2d0, y3d0);
            let yd1_v = _mm_setr_ps(y0d1, y1d1, y2d1, y3d1);
            let d0_arr = cvt_f16x4_f32(&blk.d0);
            let d1_arr = cvt_f16x4_f32(&blk.d1);

            macro_rules! row_step {
                ($r:expr, $acc:ident) => {
                    let q01 = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(_mm_loadu_si128(blk.qs0[$r].as_ptr() as *const __m128i)),
                        _mm_loadu_si128(blk.qs1[$r].as_ptr() as *const __m128i),
                    );
                    let lo = _mm256_and_si256(q01, mask0f);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(q01, 4), mask0f);
                    let nibs = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
                    let w_u8 = _mm512_shuffle_epi8(lut_p128, nibs);
                    let dp0 = dpbusd_epi32(zero, w_u8, q0);
                    let dp1 = dpbusd_epi32(zero, w_u8, q1);
                    let dp2 = dpbusd_epi32(zero, w_u8, q2);
                    let dp3 = dpbusd_epi32(zero, w_u8, q3);
                    let s0 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp0), _mm512_extracti64x4_epi64::<1>(dp0)), b0);
                    let s1 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp1), _mm512_extracti64x4_epi64::<1>(dp1)), b1);
                    let s2 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp2), _mm512_extracti64x4_epi64::<1>(dp2)), b2);
                    let s3 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp3), _mm512_extracti64x4_epi64::<1>(dp3)), b3);
                    let sum0 = hsum_4x_epi32_128_to_m128(
                        _mm256_castsi256_si128(s0),
                        _mm256_castsi256_si128(s1),
                        _mm256_castsi256_si128(s2),
                        _mm256_castsi256_si128(s3),
                    );
                    let sum1 = hsum_4x_epi32_128_to_m128(
                        _mm256_extracti128_si256::<1>(s0),
                        _mm256_extracti128_si256::<1>(s1),
                        _mm256_extracti128_si256::<1>(s2),
                        _mm256_extracti128_si256::<1>(s3),
                    );
                    $acc = _mm_fmadd_ps(
                        _mm_mul_ps(_mm_set1_ps(d0_arr[$r]), yd0_v),
                        _mm_cvtepi32_ps(sum0),
                        $acc,
                    );
                    $acc = _mm_fmadd_ps(
                        _mm_mul_ps(_mm_set1_ps(d1_arr[$r]), yd1_v),
                        _mm_cvtepi32_ps(sum1),
                        $acc,
                    );
                };
            }
            row_step!(0, acc0);
            row_step!(1, acc1);
            row_step!(2, acc2);
            row_step!(3, acc3);
        }
        let row_base = rg * 4 - r0;
        let mut v0 = [0.0f32; 4];
        let mut v1 = [0.0f32; 4];
        let mut v2 = [0.0f32; 4];
        let mut v3 = [0.0f32; 4];
        _mm_storeu_ps(v0.as_mut_ptr(), acc0);
        _mm_storeu_ps(v1.as_mut_ptr(), acc1);
        _mm_storeu_ps(v2.as_mut_ptr(), acc2);
        _mm_storeu_ps(v3.as_mut_ptr(), acc3);
        for t in 0..4 {
            *out.add(t * out_stride + row_base) = v0[t];
            *out.add(t * out_stride + row_base + 1) = v1[t];
            *out.add(t * out_stride + row_base + 2) = v2[t];
            *out.add(t * out_stride + row_base + 3) = v3[t];
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/F16C support and valid r4/y_packed/out bounds for M=6.
unsafe fn iq4_nl_m6(
    r4: *const BlockIq4NlR4,
    nb_pair: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8_1,
    out: *mut f32,
    out_stride: usize,
) {
    if nb_pair == 0 {
        return;
    }
    const BLK_BYTES: usize = core::mem::size_of::<BlockIq4NlR4>();
    let zero = _mm512_setzero_si512();
    let z128 = _mm_setzero_si128();
    let zf = _mm_setzero_ps();
    let mask0f = _mm256_set1_epi8(0x0f);
    let v_128 = _mm512_set1_epi8(-128i8);
    let lut_p128 =
        _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL_P128.as_ptr() as *const __m128i));
    let nb_q8 = nb_pair * 2;
    let end_blk = (r1 / 4) * nb_pair;

    for rg in (r0 / 4)..(r1 / 4) {
        let mut a00 = zf;
        let mut a01 = zf;
        let mut a02 = zf;
        let mut a03 = zf;
        let mut a10 = zf;
        let mut a11 = zf;
        let mut a12 = zf;
        let mut a13 = zf;
        let rg_base = rg * nb_pair;
        for bp in 0..nb_pair {
            let idx = rg_base + bp;
            if idx + 14 < end_blk {
                prefetch_blk::<BLK_BYTES>(r4.add(idx + 14) as *const u8);
            }
            let blk = &*r4.add(idx);
            let d0_arr = cvt_f16x4_f32(&blk.d0);
            let d1_arr = cvt_f16x4_f32(&blk.d1);

            macro_rules! unpack_w {
                ($r:expr) => {{
                    let q01 = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(_mm_loadu_si128(blk.qs0[$r].as_ptr() as *const __m128i)),
                        _mm_loadu_si128(blk.qs1[$r].as_ptr() as *const __m128i),
                    );
                    let lo = _mm256_and_si256(q01, mask0f);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(q01, 4), mask0f);
                    let nibs = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
                    _mm512_shuffle_epi8(lut_p128, nibs)
                }};
            }
            let w0 = unpack_w!(0);
            let w1 = unpack_w!(1);
            let w2 = unpack_w!(2);
            let w3 = unpack_w!(3);

            {
                let (q0, y0d0, y0d1) = load_q8_1_pair_perm(y_packed, bp * 2);
                let (q1, y1d0, y1d1) = load_q8_1_pair_perm(y_packed, nb_q8 + bp * 2);
                let (q2, y2d0, y2d1) = load_q8_1_pair_perm(y_packed, 2 * nb_q8 + bp * 2);
                let (q3, y3d0, y3d1) = load_q8_1_pair_perm(y_packed, 3 * nb_q8 + bp * 2);
                let b0_dp = dpbusd_epi32(zero, v_128, q0);
                let b1_dp = dpbusd_epi32(zero, v_128, q1);
                let b2_dp = dpbusd_epi32(zero, v_128, q2);
                let b3_dp = dpbusd_epi32(zero, v_128, q3);
                let b0 = _mm256_add_epi32(_mm512_castsi512_si256(b0_dp), _mm512_extracti64x4_epi64::<1>(b0_dp));
                let b1 = _mm256_add_epi32(_mm512_castsi512_si256(b1_dp), _mm512_extracti64x4_epi64::<1>(b1_dp));
                let b2 = _mm256_add_epi32(_mm512_castsi512_si256(b2_dp), _mm512_extracti64x4_epi64::<1>(b2_dp));
                let b3 = _mm256_add_epi32(_mm512_castsi512_si256(b3_dp), _mm512_extracti64x4_epi64::<1>(b3_dp));
                let yd0_v = _mm_setr_ps(y0d0, y1d0, y2d0, y3d0);
                let yd1_v = _mm_setr_ps(y0d1, y1d1, y2d1, y3d1);

                macro_rules! acc_row4 {
                    ($w:expr, $r:expr, $acc:ident) => {
                        let dp0 = dpbusd_epi32(zero, $w, q0);
                        let dp1 = dpbusd_epi32(zero, $w, q1);
                        let dp2 = dpbusd_epi32(zero, $w, q2);
                        let dp3 = dpbusd_epi32(zero, $w, q3);
                        let s0 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp0), _mm512_extracti64x4_epi64::<1>(dp0)), b0);
                        let s1 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp1), _mm512_extracti64x4_epi64::<1>(dp1)), b1);
                        let s2 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp2), _mm512_extracti64x4_epi64::<1>(dp2)), b2);
                        let s3 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp3), _mm512_extracti64x4_epi64::<1>(dp3)), b3);
                        let sum0 = hsum_4x_epi32_128_to_m128(
                            _mm256_castsi256_si128(s0),
                            _mm256_castsi256_si128(s1),
                            _mm256_castsi256_si128(s2),
                            _mm256_castsi256_si128(s3),
                        );
                        let sum1 = hsum_4x_epi32_128_to_m128(
                            _mm256_extracti128_si256::<1>(s0),
                            _mm256_extracti128_si256::<1>(s1),
                            _mm256_extracti128_si256::<1>(s2),
                            _mm256_extracti128_si256::<1>(s3),
                        );
                        $acc = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(d0_arr[$r]), yd0_v), _mm_cvtepi32_ps(sum0), $acc);
                        $acc = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(d1_arr[$r]), yd1_v), _mm_cvtepi32_ps(sum1), $acc);
                    };
                }
                acc_row4!(w0, 0, a00);
                acc_row4!(w1, 1, a01);
                acc_row4!(w2, 2, a02);
                acc_row4!(w3, 3, a03);
            }
            {
                let (q4, y4d0, y4d1) = load_q8_1_pair_perm(y_packed, 4 * nb_q8 + bp * 2);
                let (q5, y5d0, y5d1) = load_q8_1_pair_perm(y_packed, 5 * nb_q8 + bp * 2);
                let b4_dp = dpbusd_epi32(zero, v_128, q4);
                let b5_dp = dpbusd_epi32(zero, v_128, q5);
                let b4 = _mm256_add_epi32(_mm512_castsi512_si256(b4_dp), _mm512_extracti64x4_epi64::<1>(b4_dp));
                let b5 = _mm256_add_epi32(_mm512_castsi512_si256(b5_dp), _mm512_extracti64x4_epi64::<1>(b5_dp));
                let yd0_v = _mm_setr_ps(y4d0, y5d0, 0.0, 0.0);
                let yd1_v = _mm_setr_ps(y4d1, y5d1, 0.0, 0.0);

                macro_rules! acc_row2 {
                    ($w:expr, $r:expr, $acc:ident) => {
                        let dp4 = dpbusd_epi32(zero, $w, q4);
                        let dp5 = dpbusd_epi32(zero, $w, q5);
                        let s4 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp4), _mm512_extracti64x4_epi64::<1>(dp4)), b4);
                        let s5 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp5), _mm512_extracti64x4_epi64::<1>(dp5)), b5);
                        let sum0 = hsum_4x_epi32_128_to_m128(
                            _mm256_castsi256_si128(s4),
                            _mm256_castsi256_si128(s5),
                            z128,
                            z128,
                        );
                        let sum1 = hsum_4x_epi32_128_to_m128(
                            _mm256_extracti128_si256::<1>(s4),
                            _mm256_extracti128_si256::<1>(s5),
                            z128,
                            z128,
                        );
                        $acc = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(d0_arr[$r]), yd0_v), _mm_cvtepi32_ps(sum0), $acc);
                        $acc = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(d1_arr[$r]), yd1_v), _mm_cvtepi32_ps(sum1), $acc);
                    };
                }
                acc_row2!(w0, 0, a10);
                acc_row2!(w1, 1, a11);
                acc_row2!(w2, 2, a12);
                acc_row2!(w3, 3, a13);
            }
        }
        let row_base = rg * 4 - r0;
        let mut lo = [[0.0f32; 4]; 4];
        let mut hi = [[0.0f32; 4]; 4];
        _mm_storeu_ps(lo[0].as_mut_ptr(), a00);
        _mm_storeu_ps(lo[1].as_mut_ptr(), a01);
        _mm_storeu_ps(lo[2].as_mut_ptr(), a02);
        _mm_storeu_ps(lo[3].as_mut_ptr(), a03);
        _mm_storeu_ps(hi[0].as_mut_ptr(), a10);
        _mm_storeu_ps(hi[1].as_mut_ptr(), a11);
        _mm_storeu_ps(hi[2].as_mut_ptr(), a12);
        _mm_storeu_ps(hi[3].as_mut_ptr(), a13);
        for t in 0..4 {
            *out.add(t * out_stride + row_base) = lo[0][t];
            *out.add(t * out_stride + row_base + 1) = lo[1][t];
            *out.add(t * out_stride + row_base + 2) = lo[2][t];
            *out.add(t * out_stride + row_base + 3) = lo[3][t];
        }
        for t in 0..2 {
            *out.add((t + 4) * out_stride + row_base) = hi[0][t];
            *out.add((t + 4) * out_stride + row_base + 1) = hi[1][t];
            *out.add((t + 4) * out_stride + row_base + 2) = hi[2][t];
            *out.add((t + 4) * out_stride + row_base + 3) = hi[3][t];
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/F16C support and valid r4/y_packed/out bounds for M=8.
unsafe fn iq4_nl_m8(
    r4: *const BlockIq4NlR4,
    nb_pair: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8_1,
    out: *mut f32,
    out_stride: usize,
) {
    if nb_pair == 0 {
        return;
    }
    const BLK_BYTES: usize = core::mem::size_of::<BlockIq4NlR4>();
    let zero = _mm512_setzero_si512();
    let zf = _mm_setzero_ps();
    let mask0f = _mm256_set1_epi8(0x0f);
    let v_128 = _mm512_set1_epi8(-128i8);
    let lut_p128 =
        _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL_P128.as_ptr() as *const __m128i));
    let nb_q8 = nb_pair * 2;
    let end_blk = (r1 / 4) * nb_pair;

    for rg in (r0 / 4)..(r1 / 4) {
        let mut a00 = zf;
        let mut a01 = zf;
        let mut a02 = zf;
        let mut a03 = zf;
        let mut a10 = zf;
        let mut a11 = zf;
        let mut a12 = zf;
        let mut a13 = zf;
        let rg_base = rg * nb_pair;
        for bp in 0..nb_pair {
            let idx = rg_base + bp;
            if idx + 14 < end_blk {
                prefetch_blk::<BLK_BYTES>(r4.add(idx + 14) as *const u8);
            }
            let blk = &*r4.add(idx);
            let d0_arr = cvt_f16x4_f32(&blk.d0);
            let d1_arr = cvt_f16x4_f32(&blk.d1);

            macro_rules! unpack_w {
                ($r:expr) => {{
                    let q01 = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(_mm_loadu_si128(blk.qs0[$r].as_ptr() as *const __m128i)),
                        _mm_loadu_si128(blk.qs1[$r].as_ptr() as *const __m128i),
                    );
                    let lo = _mm256_and_si256(q01, mask0f);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(q01, 4), mask0f);
                    let nibs = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
                    _mm512_shuffle_epi8(lut_p128, nibs)
                }};
            }
            let w0 = unpack_w!(0);
            let w1 = unpack_w!(1);
            let w2 = unpack_w!(2);
            let w3 = unpack_w!(3);

            macro_rules! half_step {
                ($t_off:expr, $x0:ident, $x1:ident, $x2:ident, $x3:ident) => {
                    let (q0, y0d0, y0d1) = load_q8_1_pair_perm(y_packed, ($t_off) * nb_q8 + bp * 2);
                    let (q1, y1d0, y1d1) = load_q8_1_pair_perm(y_packed, ($t_off + 1) * nb_q8 + bp * 2);
                    let (q2, y2d0, y2d1) = load_q8_1_pair_perm(y_packed, ($t_off + 2) * nb_q8 + bp * 2);
                    let (q3, y3d0, y3d1) = load_q8_1_pair_perm(y_packed, ($t_off + 3) * nb_q8 + bp * 2);
                    let b0_dp = dpbusd_epi32(zero, v_128, q0);
                    let b1_dp = dpbusd_epi32(zero, v_128, q1);
                    let b2_dp = dpbusd_epi32(zero, v_128, q2);
                    let b3_dp = dpbusd_epi32(zero, v_128, q3);
                    let b0 = _mm256_add_epi32(_mm512_castsi512_si256(b0_dp), _mm512_extracti64x4_epi64::<1>(b0_dp));
                    let b1 = _mm256_add_epi32(_mm512_castsi512_si256(b1_dp), _mm512_extracti64x4_epi64::<1>(b1_dp));
                    let b2 = _mm256_add_epi32(_mm512_castsi512_si256(b2_dp), _mm512_extracti64x4_epi64::<1>(b2_dp));
                    let b3 = _mm256_add_epi32(_mm512_castsi512_si256(b3_dp), _mm512_extracti64x4_epi64::<1>(b3_dp));
                    let yd0_v = _mm_setr_ps(y0d0, y1d0, y2d0, y3d0);
                    let yd1_v = _mm_setr_ps(y0d1, y1d1, y2d1, y3d1);

                    macro_rules! acc_row {
                        ($w:expr, $r:expr, $acc:ident) => {
                            let dp0 = dpbusd_epi32(zero, $w, q0);
                            let dp1 = dpbusd_epi32(zero, $w, q1);
                            let dp2 = dpbusd_epi32(zero, $w, q2);
                            let dp3 = dpbusd_epi32(zero, $w, q3);
                            let s0 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp0), _mm512_extracti64x4_epi64::<1>(dp0)), b0);
                            let s1 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp1), _mm512_extracti64x4_epi64::<1>(dp1)), b1);
                            let s2 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp2), _mm512_extracti64x4_epi64::<1>(dp2)), b2);
                            let s3 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp3), _mm512_extracti64x4_epi64::<1>(dp3)), b3);
                            let sum0 = hsum_4x_epi32_128_to_m128(
                                _mm256_castsi256_si128(s0),
                                _mm256_castsi256_si128(s1),
                                _mm256_castsi256_si128(s2),
                                _mm256_castsi256_si128(s3),
                            );
                            let sum1 = hsum_4x_epi32_128_to_m128(
                                _mm256_extracti128_si256::<1>(s0),
                                _mm256_extracti128_si256::<1>(s1),
                                _mm256_extracti128_si256::<1>(s2),
                                _mm256_extracti128_si256::<1>(s3),
                            );
                            $acc = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(d0_arr[$r]), yd0_v), _mm_cvtepi32_ps(sum0), $acc);
                            $acc = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(d1_arr[$r]), yd1_v), _mm_cvtepi32_ps(sum1), $acc);
                        };
                    }
                    acc_row!(w0, 0, $x0);
                    acc_row!(w1, 1, $x1);
                    acc_row!(w2, 2, $x2);
                    acc_row!(w3, 3, $x3);
                };
            }
            half_step!(0, a00, a01, a02, a03);
            half_step!(4, a10, a11, a12, a13);
        }
        let row_base = rg * 4 - r0;
        let mut lo = [[0.0f32; 4]; 4];
        let mut hi = [[0.0f32; 4]; 4];
        _mm_storeu_ps(lo[0].as_mut_ptr(), a00);
        _mm_storeu_ps(lo[1].as_mut_ptr(), a01);
        _mm_storeu_ps(lo[2].as_mut_ptr(), a02);
        _mm_storeu_ps(lo[3].as_mut_ptr(), a03);
        _mm_storeu_ps(hi[0].as_mut_ptr(), a10);
        _mm_storeu_ps(hi[1].as_mut_ptr(), a11);
        _mm_storeu_ps(hi[2].as_mut_ptr(), a12);
        _mm_storeu_ps(hi[3].as_mut_ptr(), a13);
        for t in 0..4 {
            *out.add(t * out_stride + row_base) = lo[0][t];
            *out.add(t * out_stride + row_base + 1) = lo[1][t];
            *out.add(t * out_stride + row_base + 2) = lo[2][t];
            *out.add(t * out_stride + row_base + 3) = lo[3][t];
            *out.add((t + 4) * out_stride + row_base) = hi[0][t];
            *out.add((t + 4) * out_stride + row_base + 1) = hi[1][t];
            *out.add((t + 4) * out_stride + row_base + 2) = hi[2][t];
            *out.add((t + 4) * out_stride + row_base + 3) = hi[3][t];
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/F16C support and valid r4/y_packed/out bounds.
pub unsafe fn dispatch_iq4_nl_r4_vnni(
    r4: *const BlockIq4NlR4,
    nb_pair: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8_1,
    m: usize,
    out: *mut f32,
    out_stride: usize,
) {
    if nb_pair == 0 {
        return;
    }
    let nb_q8 = nb_pair * 2;
    match m {
        1 => iq4_nl_m1(r4, nb_pair, r0, r1, y_packed, out, out_stride),
        2 => iq4_nl_m2(r4, nb_pair, r0, r1, y_packed, out, out_stride),
        3 => iq4_nl_m3(r4, nb_pair, r0, r1, y_packed, out, out_stride),
        4 => iq4_nl_m4(r4, nb_pair, r0, r1, y_packed, out, out_stride),
        6 => iq4_nl_m6(r4, nb_pair, r0, r1, y_packed, out, out_stride),
        8 => iq4_nl_m8(r4, nb_pair, r0, r1, y_packed, out, out_stride),
        _ => {
            let mut rb = r0;
            while rb < r1 {
                let re = (rb + 64).min(r1);
                let mut to = 0usize;
                while to < m {
                    let rem = m - to;
                    let yp = y_packed.add(to * nb_q8);
                    let op = out.add(to * out_stride + (rb - r0));
                    if rem >= 8 {
                        iq4_nl_m8(r4, nb_pair, rb, re, yp, op, out_stride);
                        to += 8;
                    } else if rem == 6 {
                        iq4_nl_m6(r4, nb_pair, rb, re, yp, op, out_stride);
                        to += 6;
                    } else if rem >= 4 {
                        iq4_nl_m4(r4, nb_pair, rb, re, yp, op, out_stride);
                        to += 4;
                    } else if rem == 3 {
                        iq4_nl_m3(r4, nb_pair, rb, re, yp, op, out_stride);
                        to += 3;
                    } else if rem >= 2 {
                        iq4_nl_m2(r4, nb_pair, rb, re, yp, op, out_stride);
                        to += 2;
                    } else {
                        iq4_nl_m1(r4, nb_pair, rb, re, yp, op, out_stride);
                        to += 1;
                    }
                }
                rb = re;
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
// SAFETY: Caller must verify AVX-512F/BW support before invoking.
unsafe fn q2_0_consts() -> (__m512i, __m512i, __m512i, __m512i) {
    const IDX_LO: [u16; 32] = [
        0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4, 8, 8, 8, 8, 8, 8, 8, 8, 12, 12, 12,
        12, 12, 12, 12, 12,
    ];
    const IDX_HI: [u16; 32] = [
        16, 16, 16, 16, 16, 16, 16, 16, 20, 20, 20, 20, 20, 20, 20, 20, 24, 24, 24, 24, 24,
        24, 24, 24, 28, 28, 28, 28, 28, 28, 28, 28,
    ];
    const SH: [u16; 32] = [
        0, 2, 4, 6, 8, 10, 12, 14, 0, 2, 4, 6, 8, 10, 12, 14, 0, 2, 4, 6, 8, 10, 12, 14, 0, 2,
        4, 6, 8, 10, 12, 14,
    ];
    (
        _mm512_loadu_si512(IDX_LO.as_ptr() as *const __m512i),
        _mm512_loadu_si512(IDX_HI.as_ptr() as *const __m512i),
        _mm512_loadu_si512(SH.as_ptr() as *const __m512i),
        _mm512_set1_epi16(3),
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/F16C support and valid r4/y_packed/out bounds for M=1.
unsafe fn q2_0_m1(
    r4: *const BlockQ20R4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8_1,
    out: *mut f32,
    _out_stride: usize,
) {
    if nb == 0 {
        return;
    }
    const BLK_BYTES: usize = core::mem::size_of::<BlockQ20R4>();
    let zero = _mm512_setzero_si512();
    let zf = _mm512_setzero_ps();
    let (idx_lo, idx_hi, sh, m3) = q2_0_consts();
    let end_blk = (r1 / 4) * nb;

    for rg in (r0 / 4)..(r1 / 4) {
        let mut acc0 = zf;
        let mut acc1 = zf;
        let mut acc2 = zf;
        let mut acc3 = zf;
        let mut corr = _mm_setzero_ps();
        let rg_base = rg * nb;
        for b in 0..nb {
            let idx = rg_base + b;
            if idx + 24 < end_blk {
                prefetch_blk::<BLK_BYTES>(r4.add(idx + 24) as *const u8);
            }
            let blk = &*r4.add(idx);
            let d_v = cvt_f16x4_m128(&blk.d);
            let (q64, yd0, yd1, hx01) = load_q8_1_pair(y_packed, b * 2);
            corr = _mm_fmadd_ps(d_v, _mm_set1_ps(hx01), corr);
            let s0_v = _mm_mul_ps(d_v, _mm_set1_ps(yd0));
            let s1_v = _mm_mul_ps(d_v, _mm_set1_ps(yd1));

            macro_rules! row_step {
                ($r:expr, $shuf:expr, $acc:ident) => {
                    let w_u8 = unpack64_q2_0(blk.qs[$r].as_ptr(), idx_lo, idx_hi, sh, m3);
                    let dp = dpbusd_epi32(zero, w_u8, q64);
                    let scale = _mm512_insertf32x8::<1>(
                        _mm512_castps256_ps512(_mm256_broadcastss_ps(_mm_permute_ps::<$shuf>(s0_v))),
                        _mm256_broadcastss_ps(_mm_permute_ps::<$shuf>(s1_v)),
                    );
                    $acc = _mm512_fmadd_ps(scale, _mm512_cvtepi32_ps(dp), $acc);
                };
            }
            row_step!(0, 0x00, acc0);
            row_step!(1, 0x55, acc1);
            row_step!(2, 0xaa, acc2);
            row_step!(3, 0xff, acc3);
        }
        let row_base = rg * 4 - r0;
        let sums = _mm_setr_ps(
            hsum_ps_256(_mm256_add_ps(
                _mm512_castps512_ps256(acc0),
                _mm512_extractf32x8_ps::<1>(acc0),
            )),
            hsum_ps_256(_mm256_add_ps(
                _mm512_castps512_ps256(acc1),
                _mm512_extractf32x8_ps::<1>(acc1),
            )),
            hsum_ps_256(_mm256_add_ps(
                _mm512_castps512_ps256(acc2),
                _mm512_extractf32x8_ps::<1>(acc2),
            )),
            hsum_ps_256(_mm256_add_ps(
                _mm512_castps512_ps256(acc3),
                _mm512_extractf32x8_ps::<1>(acc3),
            )),
        );
        _mm_storeu_ps(out.add(row_base), _mm_sub_ps(sums, corr));
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/F16C support and valid r4/y_packed/out bounds for M=2.
unsafe fn q2_0_m2(
    r4: *const BlockQ20R4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8_1,
    out: *mut f32,
    out_stride: usize,
) {
    if nb == 0 {
        return;
    }
    const BLK_BYTES: usize = core::mem::size_of::<BlockQ20R4>();
    let zero = _mm512_setzero_si512();
    let zf = _mm512_setzero_ps();
    let (idx_lo, idx_hi, sh, m3) = q2_0_consts();
    let nb_q8 = nb * 2;
    let end_blk = (r1 / 4) * nb;

    for rg in (r0 / 4)..(r1 / 4) {
        let mut a00 = zf;
        let mut a01 = zf;
        let mut a02 = zf;
        let mut a03 = zf;
        let mut a10 = zf;
        let mut a11 = zf;
        let mut a12 = zf;
        let mut a13 = zf;
        let mut corr0 = _mm_setzero_ps();
        let mut corr1 = _mm_setzero_ps();
        let rg_base = rg * nb;
        for b in 0..nb {
            let idx = rg_base + b;
            if idx + 24 < end_blk {
                prefetch_blk::<BLK_BYTES>(r4.add(idx + 24) as *const u8);
            }
            let blk = &*r4.add(idx);
            let d_v = cvt_f16x4_m128(&blk.d);
            let (q0, y0d0, y0d1, hx0) = load_q8_1_pair(y_packed, b * 2);
            let (q1, y1d0, y1d1, hx1) = load_q8_1_pair(y_packed, nb_q8 + b * 2);
            corr0 = _mm_fmadd_ps(d_v, _mm_set1_ps(hx0), corr0);
            corr1 = _mm_fmadd_ps(d_v, _mm_set1_ps(hx1), corr1);
            let s00_v = _mm_mul_ps(d_v, _mm_set1_ps(y0d0));
            let s01_v = _mm_mul_ps(d_v, _mm_set1_ps(y0d1));
            let s10_v = _mm_mul_ps(d_v, _mm_set1_ps(y1d0));
            let s11_v = _mm_mul_ps(d_v, _mm_set1_ps(y1d1));

            macro_rules! row_step {
                ($r:expr, $shuf:expr, $x0:ident, $x1:ident) => {
                    let w_u8 = unpack64_q2_0(blk.qs[$r].as_ptr(), idx_lo, idx_hi, sh, m3);
                    let dp0 = dpbusd_epi32(zero, w_u8, q0);
                    let dp1 = dpbusd_epi32(zero, w_u8, q1);
                    let sc0 = _mm512_insertf32x8::<1>(
                        _mm512_castps256_ps512(_mm256_broadcastss_ps(_mm_permute_ps::<$shuf>(s00_v))),
                        _mm256_broadcastss_ps(_mm_permute_ps::<$shuf>(s01_v)),
                    );
                    let sc1 = _mm512_insertf32x8::<1>(
                        _mm512_castps256_ps512(_mm256_broadcastss_ps(_mm_permute_ps::<$shuf>(s10_v))),
                        _mm256_broadcastss_ps(_mm_permute_ps::<$shuf>(s11_v)),
                    );
                    $x0 = _mm512_fmadd_ps(sc0, _mm512_cvtepi32_ps(dp0), $x0);
                    $x1 = _mm512_fmadd_ps(sc1, _mm512_cvtepi32_ps(dp1), $x1);
                };
            }
            row_step!(0, 0x00, a00, a10);
            row_step!(1, 0x55, a01, a11);
            row_step!(2, 0xaa, a02, a12);
            row_step!(3, 0xff, a03, a13);
        }
        let row_base = rg * 4 - r0;
        let s0 = _mm_setr_ps(
            hsum_ps_256(_mm256_add_ps(
                _mm512_castps512_ps256(a00),
                _mm512_extractf32x8_ps::<1>(a00),
            )),
            hsum_ps_256(_mm256_add_ps(
                _mm512_castps512_ps256(a01),
                _mm512_extractf32x8_ps::<1>(a01),
            )),
            hsum_ps_256(_mm256_add_ps(
                _mm512_castps512_ps256(a02),
                _mm512_extractf32x8_ps::<1>(a02),
            )),
            hsum_ps_256(_mm256_add_ps(
                _mm512_castps512_ps256(a03),
                _mm512_extractf32x8_ps::<1>(a03),
            )),
        );
        let s1 = _mm_setr_ps(
            hsum_ps_256(_mm256_add_ps(
                _mm512_castps512_ps256(a10),
                _mm512_extractf32x8_ps::<1>(a10),
            )),
            hsum_ps_256(_mm256_add_ps(
                _mm512_castps512_ps256(a11),
                _mm512_extractf32x8_ps::<1>(a11),
            )),
            hsum_ps_256(_mm256_add_ps(
                _mm512_castps512_ps256(a12),
                _mm512_extractf32x8_ps::<1>(a12),
            )),
            hsum_ps_256(_mm256_add_ps(
                _mm512_castps512_ps256(a13),
                _mm512_extractf32x8_ps::<1>(a13),
            )),
        );
        _mm_storeu_ps(out.add(row_base), _mm_sub_ps(s0, corr0));
        _mm_storeu_ps(out.add(out_stride + row_base), _mm_sub_ps(s1, corr1));
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/F16C support and valid r4/y_packed/out bounds for M=3.
unsafe fn q2_0_m3(
    r4: *const BlockQ20R4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8_1,
    out: *mut f32,
    out_stride: usize,
) {
    if nb == 0 {
        return;
    }
    const BLK_BYTES: usize = core::mem::size_of::<BlockQ20R4>();
    let zero = _mm512_setzero_si512();
    let z256 = _mm256_setzero_si256();
    let zf = _mm_setzero_ps();
    let (idx_lo, idx_hi, sh, m3) = q2_0_consts();
    let nb_q8 = nb * 2;
    let end_blk = (r1 / 4) * nb;

    for rg in (r0 / 4)..(r1 / 4) {
        let mut acc0 = zf;
        let mut acc1 = zf;
        let mut acc2 = zf;
        let mut acc3 = zf;
        let rg_base = rg * nb;
        for b in 0..nb {
            let idx = rg_base + b;
            if idx + 24 < end_blk {
                prefetch_blk::<BLK_BYTES>(r4.add(idx + 24) as *const u8);
            }
            let blk = &*r4.add(idx);
            let d_arr = cvt_f16x4_f32(&blk.d);
            let (q0, y0d0, y0d1, hx0) = load_q8_1_pair(y_packed, b * 2);
            let (q1, y1d0, y1d1, hx1) = load_q8_1_pair(y_packed, nb_q8 + b * 2);
            let (q2, y2d0, y2d1, hx2) = load_q8_1_pair(y_packed, 2 * nb_q8 + b * 2);
            let yd0_v = _mm_setr_ps(y0d0, y1d0, y2d0, 0.0);
            let yd1_v = _mm_setr_ps(y0d1, y1d1, y2d1, 0.0);
            let hx_v = _mm_setr_ps(hx0, hx1, hx2, 0.0);

            macro_rules! row_step {
                ($r:expr, $acc:ident) => {
                    let w_u8 = unpack64_q2_0(blk.qs[$r].as_ptr(), idx_lo, idx_hi, sh, m3);
                    let dp0 = dpbusd_epi32(zero, w_u8, q0);
                    let dp1 = dpbusd_epi32(zero, w_u8, q1);
                    let dp2 = dpbusd_epi32(zero, w_u8, q2);
                    let sum0 = hsum_4x_epi32_256_to_m128(
                        _mm512_castsi512_si256(dp0),
                        _mm512_castsi512_si256(dp1),
                        _mm512_castsi512_si256(dp2),
                        z256,
                    );
                    let sum1 = hsum_4x_epi32_256_to_m128(
                        _mm512_extracti64x4_epi64::<1>(dp0),
                        _mm512_extracti64x4_epi64::<1>(dp1),
                        _mm512_extracti64x4_epi64::<1>(dp2),
                        z256,
                    );
                    let term = _mm_sub_ps(
                        _mm_fmadd_ps(
                            yd0_v,
                            _mm_cvtepi32_ps(sum0),
                            _mm_mul_ps(yd1_v, _mm_cvtepi32_ps(sum1)),
                        ),
                        hx_v,
                    );
                    $acc = _mm_fmadd_ps(_mm_set1_ps(d_arr[$r]), term, $acc);
                };
            }
            row_step!(0, acc0);
            row_step!(1, acc1);
            row_step!(2, acc2);
            row_step!(3, acc3);
        }
        let row_base = rg * 4 - r0;
        let mut v0 = [0.0f32; 4];
        let mut v1 = [0.0f32; 4];
        let mut v2 = [0.0f32; 4];
        let mut v3 = [0.0f32; 4];
        _mm_storeu_ps(v0.as_mut_ptr(), acc0);
        _mm_storeu_ps(v1.as_mut_ptr(), acc1);
        _mm_storeu_ps(v2.as_mut_ptr(), acc2);
        _mm_storeu_ps(v3.as_mut_ptr(), acc3);
        for t in 0..3 {
            *out.add(t * out_stride + row_base) = v0[t];
            *out.add(t * out_stride + row_base + 1) = v1[t];
            *out.add(t * out_stride + row_base + 2) = v2[t];
            *out.add(t * out_stride + row_base + 3) = v3[t];
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/F16C support and valid r4/y_packed/out bounds for M=4.
unsafe fn q2_0_m4(
    r4: *const BlockQ20R4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8_1,
    out: *mut f32,
    out_stride: usize,
) {
    if nb == 0 {
        return;
    }
    const BLK_BYTES: usize = core::mem::size_of::<BlockQ20R4>();
    let zero = _mm512_setzero_si512();
    let zf = _mm_setzero_ps();
    let (idx_lo, idx_hi, sh, m3) = q2_0_consts();
    let nb_q8 = nb * 2;
    let end_blk = (r1 / 4) * nb;

    for rg in (r0 / 4)..(r1 / 4) {
        let mut acc0 = zf;
        let mut acc1 = zf;
        let mut acc2 = zf;
        let mut acc3 = zf;
        let rg_base = rg * nb;
        for b in 0..nb {
            let idx = rg_base + b;
            if idx + 24 < end_blk {
                prefetch_blk::<BLK_BYTES>(r4.add(idx + 24) as *const u8);
            }
            let blk = &*r4.add(idx);
            let d_arr = cvt_f16x4_f32(&blk.d);
            let (q0, y0d0, y0d1, hx0) = load_q8_1_pair(y_packed, b * 2);
            let (q1, y1d0, y1d1, hx1) = load_q8_1_pair(y_packed, nb_q8 + b * 2);
            let (q2, y2d0, y2d1, hx2) = load_q8_1_pair(y_packed, 2 * nb_q8 + b * 2);
            let (q3, y3d0, y3d1, hx3) = load_q8_1_pair(y_packed, 3 * nb_q8 + b * 2);
            let yd0_v = _mm_setr_ps(y0d0, y1d0, y2d0, y3d0);
            let yd1_v = _mm_setr_ps(y0d1, y1d1, y2d1, y3d1);
            let hx_v = _mm_setr_ps(hx0, hx1, hx2, hx3);

            macro_rules! row_step {
                ($r:expr, $acc:ident) => {
                    let w_u8 = unpack64_q2_0(blk.qs[$r].as_ptr(), idx_lo, idx_hi, sh, m3);
                    let dp0 = dpbusd_epi32(zero, w_u8, q0);
                    let dp1 = dpbusd_epi32(zero, w_u8, q1);
                    let dp2 = dpbusd_epi32(zero, w_u8, q2);
                    let dp3 = dpbusd_epi32(zero, w_u8, q3);
                    let sum0 = hsum_4x_epi32_256_to_m128(
                        _mm512_castsi512_si256(dp0),
                        _mm512_castsi512_si256(dp1),
                        _mm512_castsi512_si256(dp2),
                        _mm512_castsi512_si256(dp3),
                    );
                    let sum1 = hsum_4x_epi32_256_to_m128(
                        _mm512_extracti64x4_epi64::<1>(dp0),
                        _mm512_extracti64x4_epi64::<1>(dp1),
                        _mm512_extracti64x4_epi64::<1>(dp2),
                        _mm512_extracti64x4_epi64::<1>(dp3),
                    );
                    let term = _mm_sub_ps(
                        _mm_fmadd_ps(
                            yd0_v,
                            _mm_cvtepi32_ps(sum0),
                            _mm_mul_ps(yd1_v, _mm_cvtepi32_ps(sum1)),
                        ),
                        hx_v,
                    );
                    $acc = _mm_fmadd_ps(_mm_set1_ps(d_arr[$r]), term, $acc);
                };
            }
            row_step!(0, acc0);
            row_step!(1, acc1);
            row_step!(2, acc2);
            row_step!(3, acc3);
        }
        let row_base = rg * 4 - r0;
        let mut v0 = [0.0f32; 4];
        let mut v1 = [0.0f32; 4];
        let mut v2 = [0.0f32; 4];
        let mut v3 = [0.0f32; 4];
        _mm_storeu_ps(v0.as_mut_ptr(), acc0);
        _mm_storeu_ps(v1.as_mut_ptr(), acc1);
        _mm_storeu_ps(v2.as_mut_ptr(), acc2);
        _mm_storeu_ps(v3.as_mut_ptr(), acc3);
        for t in 0..4 {
            *out.add(t * out_stride + row_base) = v0[t];
            *out.add(t * out_stride + row_base + 1) = v1[t];
            *out.add(t * out_stride + row_base + 2) = v2[t];
            *out.add(t * out_stride + row_base + 3) = v3[t];
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/F16C support and valid r4/y_packed/out bounds for M=6.
unsafe fn q2_0_m6(
    r4: *const BlockQ20R4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8_1,
    out: *mut f32,
    out_stride: usize,
) {
    if nb == 0 {
        return;
    }
    const BLK_BYTES: usize = core::mem::size_of::<BlockQ20R4>();
    let zero = _mm512_setzero_si512();
    let z256 = _mm256_setzero_si256();
    let zf = _mm_setzero_ps();
    let (idx_lo, idx_hi, sh, m3) = q2_0_consts();
    let nb_q8 = nb * 2;
    let end_blk = (r1 / 4) * nb;

    for rg in (r0 / 4)..(r1 / 4) {
        let mut a00 = zf;
        let mut a01 = zf;
        let mut a02 = zf;
        let mut a03 = zf;
        let mut a10 = zf;
        let mut a11 = zf;
        let mut a12 = zf;
        let mut a13 = zf;
        let rg_base = rg * nb;
        for b in 0..nb {
            let idx = rg_base + b;
            if idx + 24 < end_blk {
                prefetch_blk::<BLK_BYTES>(r4.add(idx + 24) as *const u8);
            }
            let blk = &*r4.add(idx);
            let d_arr = cvt_f16x4_f32(&blk.d);
            let w0 = unpack64_q2_0(blk.qs[0].as_ptr(), idx_lo, idx_hi, sh, m3);
            let w1 = unpack64_q2_0(blk.qs[1].as_ptr(), idx_lo, idx_hi, sh, m3);
            let w2 = unpack64_q2_0(blk.qs[2].as_ptr(), idx_lo, idx_hi, sh, m3);
            let w3 = unpack64_q2_0(blk.qs[3].as_ptr(), idx_lo, idx_hi, sh, m3);

            {
                let (q0, y0d0, y0d1, hx0) = load_q8_1_pair(y_packed, b * 2);
                let (q1, y1d0, y1d1, hx1) = load_q8_1_pair(y_packed, nb_q8 + b * 2);
                let (q2, y2d0, y2d1, hx2) = load_q8_1_pair(y_packed, 2 * nb_q8 + b * 2);
                let (q3, y3d0, y3d1, hx3) = load_q8_1_pair(y_packed, 3 * nb_q8 + b * 2);
                let yd0_v = _mm_setr_ps(y0d0, y1d0, y2d0, y3d0);
                let yd1_v = _mm_setr_ps(y0d1, y1d1, y2d1, y3d1);
                let hx_v = _mm_setr_ps(hx0, hx1, hx2, hx3);

                macro_rules! acc_row4 {
                    ($w:expr, $r:expr, $acc:ident) => {
                        let dp0 = dpbusd_epi32(zero, $w, q0);
                        let dp1 = dpbusd_epi32(zero, $w, q1);
                        let dp2 = dpbusd_epi32(zero, $w, q2);
                        let dp3 = dpbusd_epi32(zero, $w, q3);
                        let sum0 = hsum_4x_epi32_256_to_m128(
                            _mm512_castsi512_si256(dp0),
                            _mm512_castsi512_si256(dp1),
                            _mm512_castsi512_si256(dp2),
                            _mm512_castsi512_si256(dp3),
                        );
                        let sum1 = hsum_4x_epi32_256_to_m128(
                            _mm512_extracti64x4_epi64::<1>(dp0),
                            _mm512_extracti64x4_epi64::<1>(dp1),
                            _mm512_extracti64x4_epi64::<1>(dp2),
                            _mm512_extracti64x4_epi64::<1>(dp3),
                        );
                        let term = _mm_sub_ps(
                            _mm_fmadd_ps(
                                yd0_v,
                                _mm_cvtepi32_ps(sum0),
                                _mm_mul_ps(yd1_v, _mm_cvtepi32_ps(sum1)),
                            ),
                            hx_v,
                        );
                        $acc = _mm_fmadd_ps(_mm_set1_ps(d_arr[$r]), term, $acc);
                    };
                }
                acc_row4!(w0, 0, a00);
                acc_row4!(w1, 1, a01);
                acc_row4!(w2, 2, a02);
                acc_row4!(w3, 3, a03);
            }
            {
                let (q4, y4d0, y4d1, hx4) = load_q8_1_pair(y_packed, 4 * nb_q8 + b * 2);
                let (q5, y5d0, y5d1, hx5) = load_q8_1_pair(y_packed, 5 * nb_q8 + b * 2);
                let yd0_v = _mm_setr_ps(y4d0, y5d0, 0.0, 0.0);
                let yd1_v = _mm_setr_ps(y4d1, y5d1, 0.0, 0.0);
                let hx_v = _mm_setr_ps(hx4, hx5, 0.0, 0.0);

                macro_rules! acc_row2 {
                    ($w:expr, $r:expr, $acc:ident) => {
                        let dp4 = dpbusd_epi32(zero, $w, q4);
                        let dp5 = dpbusd_epi32(zero, $w, q5);
                        let sum0 = hsum_4x_epi32_256_to_m128(
                            _mm512_castsi512_si256(dp4),
                            _mm512_castsi512_si256(dp5),
                            z256,
                            z256,
                        );
                        let sum1 = hsum_4x_epi32_256_to_m128(
                            _mm512_extracti64x4_epi64::<1>(dp4),
                            _mm512_extracti64x4_epi64::<1>(dp5),
                            z256,
                            z256,
                        );
                        let term = _mm_sub_ps(
                            _mm_fmadd_ps(
                                yd0_v,
                                _mm_cvtepi32_ps(sum0),
                                _mm_mul_ps(yd1_v, _mm_cvtepi32_ps(sum1)),
                            ),
                            hx_v,
                        );
                        $acc = _mm_fmadd_ps(_mm_set1_ps(d_arr[$r]), term, $acc);
                    };
                }
                acc_row2!(w0, 0, a10);
                acc_row2!(w1, 1, a11);
                acc_row2!(w2, 2, a12);
                acc_row2!(w3, 3, a13);
            }
        }
        let row_base = rg * 4 - r0;
        let mut lo = [[0.0f32; 4]; 4];
        let mut hi = [[0.0f32; 4]; 4];
        _mm_storeu_ps(lo[0].as_mut_ptr(), a00);
        _mm_storeu_ps(lo[1].as_mut_ptr(), a01);
        _mm_storeu_ps(lo[2].as_mut_ptr(), a02);
        _mm_storeu_ps(lo[3].as_mut_ptr(), a03);
        _mm_storeu_ps(hi[0].as_mut_ptr(), a10);
        _mm_storeu_ps(hi[1].as_mut_ptr(), a11);
        _mm_storeu_ps(hi[2].as_mut_ptr(), a12);
        _mm_storeu_ps(hi[3].as_mut_ptr(), a13);
        for t in 0..4 {
            *out.add(t * out_stride + row_base) = lo[0][t];
            *out.add(t * out_stride + row_base + 1) = lo[1][t];
            *out.add(t * out_stride + row_base + 2) = lo[2][t];
            *out.add(t * out_stride + row_base + 3) = lo[3][t];
        }
        for t in 0..2 {
            *out.add((t + 4) * out_stride + row_base) = hi[0][t];
            *out.add((t + 4) * out_stride + row_base + 1) = hi[1][t];
            *out.add((t + 4) * out_stride + row_base + 2) = hi[2][t];
            *out.add((t + 4) * out_stride + row_base + 3) = hi[3][t];
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/F16C support and valid r4/y_packed/out bounds for M=8.
unsafe fn q2_0_m8(
    r4: *const BlockQ20R4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8_1,
    out: *mut f32,
    out_stride: usize,
) {
    if nb == 0 {
        return;
    }
    const BLK_BYTES: usize = core::mem::size_of::<BlockQ20R4>();
    let zero = _mm512_setzero_si512();
    let zf = _mm_setzero_ps();
    let (idx_lo, idx_hi, sh, m3) = q2_0_consts();
    let nb_q8 = nb * 2;
    let end_blk = (r1 / 4) * nb;

    for rg in (r0 / 4)..(r1 / 4) {
        let mut a00 = zf;
        let mut a01 = zf;
        let mut a02 = zf;
        let mut a03 = zf;
        let mut a10 = zf;
        let mut a11 = zf;
        let mut a12 = zf;
        let mut a13 = zf;
        let rg_base = rg * nb;
        for b in 0..nb {
            let idx = rg_base + b;
            if idx + 24 < end_blk {
                prefetch_blk::<BLK_BYTES>(r4.add(idx + 24) as *const u8);
            }
            let blk = &*r4.add(idx);
            let d_arr = cvt_f16x4_f32(&blk.d);
            let w0 = unpack64_q2_0(blk.qs[0].as_ptr(), idx_lo, idx_hi, sh, m3);
            let w1 = unpack64_q2_0(blk.qs[1].as_ptr(), idx_lo, idx_hi, sh, m3);
            let w2 = unpack64_q2_0(blk.qs[2].as_ptr(), idx_lo, idx_hi, sh, m3);
            let w3 = unpack64_q2_0(blk.qs[3].as_ptr(), idx_lo, idx_hi, sh, m3);

            macro_rules! half_step {
                ($t_off:expr, $x0:ident, $x1:ident, $x2:ident, $x3:ident) => {
                    let (q0, y0d0, y0d1, hx0) = load_q8_1_pair(y_packed, ($t_off) * nb_q8 + b * 2);
                    let (q1, y1d0, y1d1, hx1) = load_q8_1_pair(y_packed, ($t_off + 1) * nb_q8 + b * 2);
                    let (q2, y2d0, y2d1, hx2) = load_q8_1_pair(y_packed, ($t_off + 2) * nb_q8 + b * 2);
                    let (q3, y3d0, y3d1, hx3) = load_q8_1_pair(y_packed, ($t_off + 3) * nb_q8 + b * 2);
                    let yd0_v = _mm_setr_ps(y0d0, y1d0, y2d0, y3d0);
                    let yd1_v = _mm_setr_ps(y0d1, y1d1, y2d1, y3d1);
                    let hx_v = _mm_setr_ps(hx0, hx1, hx2, hx3);

                    macro_rules! acc_row {
                        ($w:expr, $r:expr, $acc:ident) => {
                            let dp0 = dpbusd_epi32(zero, $w, q0);
                            let dp1 = dpbusd_epi32(zero, $w, q1);
                            let dp2 = dpbusd_epi32(zero, $w, q2);
                            let dp3 = dpbusd_epi32(zero, $w, q3);
                            let sum0 = hsum_4x_epi32_256_to_m128(
                                _mm512_castsi512_si256(dp0),
                                _mm512_castsi512_si256(dp1),
                                _mm512_castsi512_si256(dp2),
                                _mm512_castsi512_si256(dp3),
                            );
                            let sum1 = hsum_4x_epi32_256_to_m128(
                                _mm512_extracti64x4_epi64::<1>(dp0),
                                _mm512_extracti64x4_epi64::<1>(dp1),
                                _mm512_extracti64x4_epi64::<1>(dp2),
                                _mm512_extracti64x4_epi64::<1>(dp3),
                            );
                            let term = _mm_sub_ps(
                                _mm_fmadd_ps(
                                    yd0_v,
                                    _mm_cvtepi32_ps(sum0),
                                    _mm_mul_ps(yd1_v, _mm_cvtepi32_ps(sum1)),
                                ),
                                hx_v,
                            );
                            $acc = _mm_fmadd_ps(_mm_set1_ps(d_arr[$r]), term, $acc);
                        };
                    }
                    acc_row!(w0, 0, $x0);
                    acc_row!(w1, 1, $x1);
                    acc_row!(w2, 2, $x2);
                    acc_row!(w3, 3, $x3);
                };
            }
            half_step!(0, a00, a01, a02, a03);
            half_step!(4, a10, a11, a12, a13);
        }
        let row_base = rg * 4 - r0;
        let mut lo = [[0.0f32; 4]; 4];
        let mut hi = [[0.0f32; 4]; 4];
        _mm_storeu_ps(lo[0].as_mut_ptr(), a00);
        _mm_storeu_ps(lo[1].as_mut_ptr(), a01);
        _mm_storeu_ps(lo[2].as_mut_ptr(), a02);
        _mm_storeu_ps(lo[3].as_mut_ptr(), a03);
        _mm_storeu_ps(hi[0].as_mut_ptr(), a10);
        _mm_storeu_ps(hi[1].as_mut_ptr(), a11);
        _mm_storeu_ps(hi[2].as_mut_ptr(), a12);
        _mm_storeu_ps(hi[3].as_mut_ptr(), a13);
        for t in 0..4 {
            *out.add(t * out_stride + row_base) = lo[0][t];
            *out.add(t * out_stride + row_base + 1) = lo[1][t];
            *out.add(t * out_stride + row_base + 2) = lo[2][t];
            *out.add(t * out_stride + row_base + 3) = lo[3][t];
            *out.add((t + 4) * out_stride + row_base) = hi[0][t];
            *out.add((t + 4) * out_stride + row_base + 1) = hi[1][t];
            *out.add((t + 4) * out_stride + row_base + 2) = hi[2][t];
            *out.add((t + 4) * out_stride + row_base + 3) = hi[3][t];
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/F16C support and valid r4/y_packed/out bounds.
pub unsafe fn dispatch_q2_0_r4_vnni(
    r4: *const BlockQ20R4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8_1,
    m: usize,
    out: *mut f32,
    out_stride: usize,
) {
    if nb == 0 {
        return;
    }
    let nb_q8 = nb * 2;
    match m {
        1 => q2_0_m1(r4, nb, r0, r1, y_packed, out, out_stride),
        2 => q2_0_m2(r4, nb, r0, r1, y_packed, out, out_stride),
        3 => q2_0_m3(r4, nb, r0, r1, y_packed, out, out_stride),
        4 => q2_0_m4(r4, nb, r0, r1, y_packed, out, out_stride),
        6 => q2_0_m6(r4, nb, r0, r1, y_packed, out, out_stride),
        8 => q2_0_m8(r4, nb, r0, r1, y_packed, out, out_stride),
        _ => {
            let mut rb = r0;
            while rb < r1 {
                let re = (rb + 64).min(r1);
                let mut to = 0usize;
                while to < m {
                    let rem = m - to;
                    let yp = y_packed.add(to * nb_q8);
                    let op = out.add(to * out_stride + (rb - r0));
                    if rem >= 8 {
                        q2_0_m8(r4, nb, rb, re, yp, op, out_stride);
                        to += 8;
                    } else if rem == 6 {
                        q2_0_m6(r4, nb, rb, re, yp, op, out_stride);
                        to += 6;
                    } else if rem >= 4 {
                        q2_0_m4(r4, nb, rb, re, yp, op, out_stride);
                        to += 4;
                    } else if rem == 3 {
                        q2_0_m3(r4, nb, rb, re, yp, op, out_stride);
                        to += 3;
                    } else if rem >= 2 {
                        q2_0_m2(r4, nb, rb, re, yp, op, out_stride);
                        to += 2;
                    } else {
                        q2_0_m1(r4, nb, rb, re, yp, op, out_stride);
                        to += 1;
                    }
                }
                rb = re;
            }
        }
    }
}
