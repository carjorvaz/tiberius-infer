use super::*;

#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/F16C support and valid r4/y_packed/out bounds for M=1.
unsafe fn iq4_xs_m1(
    r4: *const BlockIq4XsR4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8K,
    out: *mut f32,
    _out_stride: usize,
) {
    if nb == 0 {
        return;
    }
    const BLK_BYTES: usize = core::mem::size_of::<BlockIq4XsR4>();
    let zero = _mm512_setzero_si512();
    let zf = _mm_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0f);
    let v_8 = _mm512_set1_epi8(8);
    let end_blk = (r1 / 4) * nb;

    // SAFETY: Caller guarantees r4/y_packed/out bounds and AVX-512 VNNI/F16C support; KVALUES_IQ4NL_ABS is 16 bytes.
    unsafe {
    let lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL_ABS.as_ptr() as *const __m128i));
    for rg in (r0 / 4)..(r1 / 4) {
        let mut acc0 = zf;
        let mut acc1 = zf;
        let mut acc2 = zf;
        let mut acc3 = zf;
        let rg_base = rg * nb;
        for b in 0..nb {
            let idx = rg_base + b;
            if idx + 4 < end_blk {
                prefetch_blk::<BLK_BYTES>(r4.add(idx + 4) as *const u8);
            }
            let blk = &*r4.add(idx);
            let d_arr = cvt_f16x4_f32(&blk.d);
            let yb = &*y_packed.add(b);
            let dy = yb.d;
            let qp = yb.qs.as_ptr() as *const __m512i;
            let q0 = _mm512_loadu_si512(qp);
            let q1 = _mm512_loadu_si512(qp.add(1));
            let q2 = _mm512_loadu_si512(qp.add(2));
            let q3 = _mm512_loadu_si512(qp.add(3));
            macro_rules! row_step {
                ($r:expr, $acc:ident) => {
                    let qs = blk.qs[$r].as_ptr();
                    let sc = &blk.sc_i8[$r];
                    let mut sumi0 = zero;
                    let mut sumi1 = zero;
                    macro_rules! step_p {
                        ($p:expr, $qv:expr, $sum:ident) => {
                            let nibs = unpack64_iq4_nibbles(qs.add($p * 32), qs.add($p * 32 + 16), mask0f);
                            let neg_m = _mm512_testn_epi8_mask(nibs, v_8);
                            let w_u8 = _mm512_shuffle_epi8(lut512, nibs);
                            let p16 = _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8($qv, neg_m, zero, $qv));
                            let sc16 = pack_sc2_i16(sc[$p * 2] as i16, sc[$p * 2 + 1] as i16);
                            $sum = dpwssd_epi32($sum, p16, sc16);
                        };
                    }
                    step_p!(0, q0, sumi0);
                    step_p!(1, q1, sumi1);
                    step_p!(2, q2, sumi0);
                    step_p!(3, q3, sumi1);
                    let sum_i = hsum_epi32_512(_mm512_add_epi32(sumi0, sumi1));
                    $acc = _mm_fmadd_ss(
                        _mm_set_ss(d_arr[$r] * dy),
                        _mm_cvtsi32_ss(zf, sum_i),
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
        *out.add(row_base) = _mm_cvtss_f32(acc0);
        *out.add(row_base + 1) = _mm_cvtss_f32(acc1);
        *out.add(row_base + 2) = _mm_cvtss_f32(acc2);
        *out.add(row_base + 3) = _mm_cvtss_f32(acc3);
    }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/F16C support and valid r4/y_packed/out bounds for M=2.
unsafe fn iq4_xs_m2(
    r4: *const BlockIq4XsR4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8K,
    out: *mut f32,
    out_stride: usize,
) {
    if nb == 0 {
        return;
    }
    const BLK_BYTES: usize = core::mem::size_of::<BlockIq4XsR4>();
    let zero = _mm512_setzero_si512();
    let mask0f = _mm_set1_epi8(0x0f);
    let v_8 = _mm512_set1_epi8(8);
    let end_blk = (r1 / 4) * nb;

    // SAFETY: Caller guarantees r4/y_packed/out bounds and AVX-512 VNNI/F16C support; KVALUES_IQ4NL_ABS is 16 bytes.
    unsafe {
    let lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL_ABS.as_ptr() as *const __m128i));
    for rg in (r0 / 4)..(r1 / 4) {
        let mut acc0 = _mm_setzero_ps();
        let mut acc1 = _mm_setzero_ps();
        let mut acc2 = _mm_setzero_ps();
        let mut acc3 = _mm_setzero_ps();
        let rg_base = rg * nb;
        for b in 0..nb {
            let idx = rg_base + b;
            if idx + 4 < end_blk {
                prefetch_blk::<BLK_BYTES>(r4.add(idx + 4) as *const u8);
            }
            let blk = &*r4.add(idx);
            let d_arr = cvt_f16x4_f32(&blk.d);
            let y0 = &*y_packed.add(b);
            let y1 = &*y_packed.add(nb + b);
            let dy = _mm_setr_ps(y0.d, y1.d, 0.0, 0.0);
            let p0 = y0.qs.as_ptr() as *const __m512i;
            let p1 = y1.qs.as_ptr() as *const __m512i;
            macro_rules! row_step_m2 {
                ($r:expr, $acc:ident) => {
                    let qs = blk.qs[$r].as_ptr();
                    let sc = &blk.sc_i8[$r];
                    let mut s0a = zero;
                    let mut s0b = zero;
                    let mut s1a = zero;
                    let mut s1b = zero;
                    macro_rules! step_p {
                        ($p:expr, $sa:ident, $sb:ident) => {
                            let nibs = unpack64_iq4_nibbles(qs.add($p * 32), qs.add($p * 32 + 16), mask0f);
                            let neg_m = _mm512_testn_epi8_mask(nibs, v_8);
                            let w_u8 = _mm512_shuffle_epi8(lut512, nibs);
                            let sc16 = pack_sc2_i16(sc[$p * 2] as i16, sc[$p * 2 + 1] as i16);
                            let q0 = _mm512_loadu_si512(p0.add($p));
                            let q1 = _mm512_loadu_si512(p1.add($p));
                            $sa = dpwssd_epi32($sa, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q0, neg_m, zero, q0)), sc16);
                            $sb = dpwssd_epi32($sb, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q1, neg_m, zero, q1)), sc16);
                        };
                    }
                    step_p!(0, s0a, s1a);
                    step_p!(1, s0b, s1b);
                    step_p!(2, s0a, s1a);
                    step_p!(3, s0b, s1b);
                    let sum_v = hsum_2x_epi32_to_m128(
                        _mm512_add_epi32(s0a, s0b),
                        _mm512_add_epi32(s1a, s1b),
                    );
                    $acc = _mm_fmadd_ps(
                        _mm_mul_ps(_mm_set1_ps(d_arr[$r]), dy),
                        _mm_cvtepi32_ps(sum_v),
                        $acc,
                    );
                };
            }
            row_step_m2!(0, acc0);
            row_step_m2!(1, acc1);
            row_step_m2!(2, acc2);
            row_step_m2!(3, acc3);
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
        for t in 0..2 {
            *out.add(t * out_stride + row_base) = v0[t];
            *out.add(t * out_stride + row_base + 1) = v1[t];
            *out.add(t * out_stride + row_base + 2) = v2[t];
            *out.add(t * out_stride + row_base + 3) = v3[t];
        }
    }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/F16C support and valid r4/y_packed/out bounds for M=3.
unsafe fn iq4_xs_m3(
    r4: *const BlockIq4XsR4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8K,
    out: *mut f32,
    out_stride: usize,
) {
    if nb == 0 {
        return;
    }
    const BLK_BYTES: usize = core::mem::size_of::<BlockIq4XsR4>();
    let zero = _mm512_setzero_si512();
    let mask0f = _mm_set1_epi8(0x0f);
    let v_8 = _mm512_set1_epi8(8);
    let end_blk = (r1 / 4) * nb;

    // SAFETY: Caller guarantees r4/y_packed/out bounds and AVX-512 VNNI/F16C support; KVALUES_IQ4NL_ABS is 16 bytes.
    unsafe {
    let lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL_ABS.as_ptr() as *const __m128i));
    for rg in (r0 / 4)..(r1 / 4) {
        let mut acc0 = _mm_setzero_ps();
        let mut acc1 = _mm_setzero_ps();
        let mut acc2 = _mm_setzero_ps();
        let mut acc3 = _mm_setzero_ps();
        let rg_base = rg * nb;
        for b in 0..nb {
            let idx = rg_base + b;
            if idx + 4 < end_blk {
                prefetch_blk::<BLK_BYTES>(r4.add(idx + 4) as *const u8);
            }
            let blk = &*r4.add(idx);
            let d_arr = cvt_f16x4_f32(&blk.d);
            let y0 = &*y_packed.add(b);
            let y1 = &*y_packed.add(nb + b);
            let y2 = &*y_packed.add(2 * nb + b);
            let dy = _mm_setr_ps(y0.d, y1.d, y2.d, 0.0);
            let p0 = y0.qs.as_ptr() as *const __m512i;
            let p1 = y1.qs.as_ptr() as *const __m512i;
            let p2 = y2.qs.as_ptr() as *const __m512i;
            macro_rules! row_step_m3 {
                ($blk_r:expr, $r:expr, $acc:ident) => {
                    let mut qs = $blk_r.qs[$r].as_ptr();
                    let sc = &$blk_r.sc_i8[$r];
                    let mut s0 = zero;
                    let mut s1 = zero;
                    let mut s2 = zero;
                    for p in 0..4 {
                        if p > 0 {
                            core::arch::asm!("/* {0} */", inout(reg) qs, options(nomem, nostack, preserves_flags));
                        }
                        let nibs = unpack64_iq4_nibbles(qs.add(p * 32), qs.add(p * 32 + 16), mask0f);
                        let neg_m = _mm512_testn_epi8_mask(nibs, v_8);
                        let w_u8 = _mm512_shuffle_epi8(lut512, nibs);
                        let sc16 = pack_sc2_i16(sc[p * 2] as i16, sc[p * 2 + 1] as i16);
                        let q0 = _mm512_loadu_si512(p0.add(p));
                        s0 = dpwssd_epi32(s0, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q0, neg_m, zero, q0)), sc16);
                        let q1 = _mm512_loadu_si512(p1.add(p));
                        s1 = dpwssd_epi32(s1, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q1, neg_m, zero, q1)), sc16);
                        let q2 = _mm512_loadu_si512(p2.add(p));
                        s2 = dpwssd_epi32(s2, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q2, neg_m, zero, q2)), sc16);
                    }
                    let sum_v = hsum_4x_epi32_to_m128(s0, s1, s2, zero);
                    $acc = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(d_arr[$r]), dy), _mm_cvtepi32_ps(sum_v), $acc);
                };
            }
            row_step_m3!(blk, 0, acc0);
            let blk1 = &*fence_row_ptr!(@128 acc0, blk as *const BlockIq4XsR4);
            row_step_m3!(blk1, 1, acc1);
            let blk2 = &*fence_row_ptr!(@128 acc1, blk as *const BlockIq4XsR4);
            row_step_m3!(blk2, 2, acc2);
            let blk3 = &*fence_row_ptr!(@128 acc2, blk as *const BlockIq4XsR4);
            row_step_m3!(blk3, 3, acc3);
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
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/F16C support and valid r4/y_packed/out bounds for M=4.
unsafe fn iq4_xs_m4(
    r4: *const BlockIq4XsR4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8K,
    out: *mut f32,
    out_stride: usize,
) {
    if nb == 0 {
        return;
    }
    const BLK_BYTES: usize = core::mem::size_of::<BlockIq4XsR4>();
    let zero = _mm512_setzero_si512();
    let mask0f = _mm_set1_epi8(0x0f);
    let v_8 = _mm512_set1_epi8(8);
    let end_blk = (r1 / 4) * nb;

    // SAFETY: Caller guarantees r4/y_packed/out bounds and AVX-512 VNNI/F16C support; KVALUES_IQ4NL_ABS is 16 bytes.
    unsafe {
    let lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL_ABS.as_ptr() as *const __m128i));
    for rg in (r0 / 4)..(r1 / 4) {
        let mut acc0 = _mm_setzero_ps();
        let mut acc1 = _mm_setzero_ps();
        let mut acc2 = _mm_setzero_ps();
        let mut acc3 = _mm_setzero_ps();
        let rg_base = rg * nb;
        for b in 0..nb {
            let idx = rg_base + b;
            if idx + 4 < end_blk {
                prefetch_blk::<BLK_BYTES>(r4.add(idx + 4) as *const u8);
            }
            let blk = &*r4.add(idx);
            let d_arr = cvt_f16x4_f32(&blk.d);
            let y0 = &*y_packed.add(b);
            let y1 = &*y_packed.add(nb + b);
            let y2 = &*y_packed.add(2 * nb + b);
            let y3 = &*y_packed.add(3 * nb + b);
            let dy = _mm_setr_ps(y0.d, y1.d, y2.d, y3.d);
            let p0 = y0.qs.as_ptr() as *const __m512i;
            let p1 = y1.qs.as_ptr() as *const __m512i;
            let p2 = y2.qs.as_ptr() as *const __m512i;
            let p3 = y3.qs.as_ptr() as *const __m512i;
            macro_rules! row_step_m4 {
                ($blk_r:expr, $r:expr, $acc:ident) => {
                    let mut qs = $blk_r.qs[$r].as_ptr();
                    let sc = &$blk_r.sc_i8[$r];
                    let mut s0 = zero;
                    let mut s1 = zero;
                    let mut s2 = zero;
                    let mut s3 = zero;
                    for p in 0..4 {
                        if p > 0 {
                            core::arch::asm!("/* {0} */", inout(reg) qs, options(nomem, nostack, preserves_flags));
                        }
                        let nibs = unpack64_iq4_nibbles(qs.add(p * 32), qs.add(p * 32 + 16), mask0f);
                        let neg_m = _mm512_testn_epi8_mask(nibs, v_8);
                        let w_u8 = _mm512_shuffle_epi8(lut512, nibs);
                        let sc16 = pack_sc2_i16(sc[p * 2] as i16, sc[p * 2 + 1] as i16);
                        let q0 = _mm512_loadu_si512(p0.add(p));
                        s0 = dpwssd_epi32(s0, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q0, neg_m, zero, q0)), sc16);
                        let q1 = _mm512_loadu_si512(p1.add(p));
                        s1 = dpwssd_epi32(s1, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q1, neg_m, zero, q1)), sc16);
                        let q2 = _mm512_loadu_si512(p2.add(p));
                        s2 = dpwssd_epi32(s2, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q2, neg_m, zero, q2)), sc16);
                        let q3 = _mm512_loadu_si512(p3.add(p));
                        s3 = dpwssd_epi32(s3, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q3, neg_m, zero, q3)), sc16);
                    }
                    let sum_v = hsum_4x_epi32_to_m128(s0, s1, s2, s3);
                    $acc = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(d_arr[$r]), dy), _mm_cvtepi32_ps(sum_v), $acc);
                };
            }
            row_step_m4!(blk, 0, acc0);
            let blk1 = &*fence_row_ptr!(@128 acc0, blk as *const BlockIq4XsR4);
            row_step_m4!(blk1, 1, acc1);
            let blk2 = &*fence_row_ptr!(@128 acc1, blk as *const BlockIq4XsR4);
            row_step_m4!(blk2, 2, acc2);
            let blk3 = &*fence_row_ptr!(@128 acc2, blk as *const BlockIq4XsR4);
            row_step_m4!(blk3, 3, acc3);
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
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/F16C support and valid r4/y_packed/out bounds for M=6.
unsafe fn iq4_xs_m6(
    r4: *const BlockIq4XsR4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8K,
    out: *mut f32,
    out_stride: usize,
) {
    if nb == 0 {
        return;
    }
    const BLK_BYTES: usize = core::mem::size_of::<BlockIq4XsR4>();
    let zero = _mm512_setzero_si512();
    let mask0f = _mm_set1_epi8(0x0f);
    let v_8 = _mm512_set1_epi8(8);
    let end_blk = (r1 / 4) * nb;

    // SAFETY: Caller guarantees r4/y_packed/out bounds and AVX-512 VNNI/F16C support; KVALUES_IQ4NL_ABS is 16 bytes.
    unsafe {
    let lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL_ABS.as_ptr() as *const __m128i));
    for rg in (r0 / 4)..(r1 / 4) {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let rg_base = rg * nb;
        for b in 0..nb {
            let idx = rg_base + b;
            if idx + 4 < end_blk {
                prefetch_blk::<BLK_BYTES>(r4.add(idx + 4) as *const u8);
            }
            let blk = &*r4.add(idx);
            let d_arr = cvt_f16x4_f32(&blk.d);
            let dy = _mm256_setr_ps(
                (*y_packed.add(b)).d,
                (*y_packed.add(nb + b)).d,
                (*y_packed.add(2 * nb + b)).d,
                (*y_packed.add(3 * nb + b)).d,
                (*y_packed.add(4 * nb + b)).d,
                (*y_packed.add(5 * nb + b)).d,
                0.0,
                0.0,
            );
            let ps = [
                (*y_packed.add(b)).qs.as_ptr() as *const __m512i,
                (*y_packed.add(nb + b)).qs.as_ptr() as *const __m512i,
                (*y_packed.add(2 * nb + b)).qs.as_ptr() as *const __m512i,
                (*y_packed.add(3 * nb + b)).qs.as_ptr() as *const __m512i,
                (*y_packed.add(4 * nb + b)).qs.as_ptr() as *const __m512i,
                (*y_packed.add(5 * nb + b)).qs.as_ptr() as *const __m512i,
            ];
            macro_rules! row_step_m6 {
                ($blk_r:expr, $r:expr, $acc:ident) => {
                    let qs = $blk_r.qs[$r].as_ptr();
                    let sc = &$blk_r.sc_i8[$r];
                    let mut s0 = zero;
                    let mut s1 = zero;
                    let mut s2 = zero;
                    let mut s3 = zero;
                    let mut s4 = zero;
                    let mut s5 = zero;
                    for p in 0..4 {
                        let nibs = unpack64_iq4_nibbles(qs.add(p * 32), qs.add(p * 32 + 16), mask0f);
                        let neg_m = _mm512_testn_epi8_mask(nibs, v_8);
                        let w_u8 = _mm512_shuffle_epi8(lut512, nibs);
                        let sc16 = pack_sc2_i16(sc[p * 2] as i16, sc[p * 2 + 1] as i16);
                        let q0 = _mm512_loadu_si512(ps[0].add(p));
                        s0 = dpwssd_epi32(s0, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q0, neg_m, zero, q0)), sc16);
                        let q1 = _mm512_loadu_si512(ps[1].add(p));
                        s1 = dpwssd_epi32(s1, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q1, neg_m, zero, q1)), sc16);
                        let q2 = _mm512_loadu_si512(ps[2].add(p));
                        s2 = dpwssd_epi32(s2, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q2, neg_m, zero, q2)), sc16);
                        let q3 = _mm512_loadu_si512(ps[3].add(p));
                        s3 = dpwssd_epi32(s3, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q3, neg_m, zero, q3)), sc16);
                        let q4 = _mm512_loadu_si512(ps[4].add(p));
                        s4 = dpwssd_epi32(s4, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q4, neg_m, zero, q4)), sc16);
                        let q5 = _mm512_loadu_si512(ps[5].add(p));
                        s5 = dpwssd_epi32(s5, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q5, neg_m, zero, q5)), sc16);
                    }
                    let lo = hsum_4x_epi32_to_m128(s0, s1, s2, s3);
                    let hi = hsum_4x_epi32_to_m128(s4, s5, zero, zero);
                    let sum_v = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
                    $acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(d_arr[$r]), dy), _mm256_cvtepi32_ps(sum_v), $acc);
                };
            }
            row_step_m6!(blk, 0, acc0);
            let blk1 = &*fence_row_ptr!(acc0, blk as *const BlockIq4XsR4);
            row_step_m6!(blk1, 1, acc1);
            let blk2 = &*fence_row_ptr!(acc1, blk as *const BlockIq4XsR4);
            row_step_m6!(blk2, 2, acc2);
            let blk3 = &*fence_row_ptr!(acc2, blk as *const BlockIq4XsR4);
            row_step_m6!(blk3, 3, acc3);
        }
        let row_base = rg * 4 - r0;
        let mut v0 = [0.0f32; 8];
        let mut v1 = [0.0f32; 8];
        let mut v2 = [0.0f32; 8];
        let mut v3 = [0.0f32; 8];
        _mm256_storeu_ps(v0.as_mut_ptr(), acc0);
        _mm256_storeu_ps(v1.as_mut_ptr(), acc1);
        _mm256_storeu_ps(v2.as_mut_ptr(), acc2);
        _mm256_storeu_ps(v3.as_mut_ptr(), acc3);
        for t in 0..6 {
            *out.add(t * out_stride + row_base) = v0[t];
            *out.add(t * out_stride + row_base + 1) = v1[t];
            *out.add(t * out_stride + row_base + 2) = v2[t];
            *out.add(t * out_stride + row_base + 3) = v3[t];
        }
    }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/F16C support and valid r4/y_packed/out bounds for M=8.
unsafe fn iq4_xs_m8(
    r4: *const BlockIq4XsR4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8K,
    out: *mut f32,
    out_stride: usize,
) {
    if nb == 0 {
        return;
    }
    const BLK_BYTES: usize = core::mem::size_of::<BlockIq4XsR4>();
    let zero = _mm512_setzero_si512();
    let mask0f = _mm_set1_epi8(0x0f);
    let v_8 = _mm512_set1_epi8(8);
    let end_blk = (r1 / 4) * nb;

    // SAFETY: Caller guarantees r4/y_packed/out bounds and AVX-512 VNNI/F16C support; KVALUES_IQ4NL_ABS is 16 bytes.
    unsafe {
    let lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL_ABS.as_ptr() as *const __m128i));
    for rg in (r0 / 4)..(r1 / 4) {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let rg_base = rg * nb;
        for b in 0..nb {
            let idx = rg_base + b;
            if idx + 4 < end_blk {
                prefetch_blk::<BLK_BYTES>(r4.add(idx + 4) as *const u8);
            }
            let blk = &*r4.add(idx);
            let d_arr = cvt_f16x4_f32(&blk.d);
            let dy = _mm256_setr_ps(
                (*y_packed.add(b)).d,
                (*y_packed.add(nb + b)).d,
                (*y_packed.add(2 * nb + b)).d,
                (*y_packed.add(3 * nb + b)).d,
                (*y_packed.add(4 * nb + b)).d,
                (*y_packed.add(5 * nb + b)).d,
                (*y_packed.add(6 * nb + b)).d,
                (*y_packed.add(7 * nb + b)).d,
            );
            let ps = [
                (*y_packed.add(b)).qs.as_ptr() as *const __m512i,
                (*y_packed.add(nb + b)).qs.as_ptr() as *const __m512i,
                (*y_packed.add(2 * nb + b)).qs.as_ptr() as *const __m512i,
                (*y_packed.add(3 * nb + b)).qs.as_ptr() as *const __m512i,
                (*y_packed.add(4 * nb + b)).qs.as_ptr() as *const __m512i,
                (*y_packed.add(5 * nb + b)).qs.as_ptr() as *const __m512i,
                (*y_packed.add(6 * nb + b)).qs.as_ptr() as *const __m512i,
                (*y_packed.add(7 * nb + b)).qs.as_ptr() as *const __m512i,
            ];
            macro_rules! row_step_m8 {
                ($blk_r:expr, $r:expr, $acc:ident) => {
                    let qs = $blk_r.qs[$r].as_ptr();
                    let sc = &$blk_r.sc_i8[$r];
                    let mut s0 = zero;
                    let mut s1 = zero;
                    let mut s2 = zero;
                    let mut s3 = zero;
                    let mut s4 = zero;
                    let mut s5 = zero;
                    let mut s6 = zero;
                    let mut s7 = zero;
                    for p in 0..4 {
                        let nibs = unpack64_iq4_nibbles(qs.add(p * 32), qs.add(p * 32 + 16), mask0f);
                        let neg_m = _mm512_testn_epi8_mask(nibs, v_8);
                        let w_u8 = _mm512_shuffle_epi8(lut512, nibs);
                        let sc16 = pack_sc2_i16(sc[p * 2] as i16, sc[p * 2 + 1] as i16);
                        let q0 = _mm512_loadu_si512(ps[0].add(p));
                        s0 = dpwssd_epi32(s0, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q0, neg_m, zero, q0)), sc16);
                        let q1 = _mm512_loadu_si512(ps[1].add(p));
                        s1 = dpwssd_epi32(s1, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q1, neg_m, zero, q1)), sc16);
                        let q2 = _mm512_loadu_si512(ps[2].add(p));
                        s2 = dpwssd_epi32(s2, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q2, neg_m, zero, q2)), sc16);
                        let q3 = _mm512_loadu_si512(ps[3].add(p));
                        s3 = dpwssd_epi32(s3, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q3, neg_m, zero, q3)), sc16);
                        let q4 = _mm512_loadu_si512(ps[4].add(p));
                        s4 = dpwssd_epi32(s4, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q4, neg_m, zero, q4)), sc16);
                        let q5 = _mm512_loadu_si512(ps[5].add(p));
                        s5 = dpwssd_epi32(s5, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q5, neg_m, zero, q5)), sc16);
                        let q6 = _mm512_loadu_si512(ps[6].add(p));
                        s6 = dpwssd_epi32(s6, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q6, neg_m, zero, q6)), sc16);
                        let q7 = _mm512_loadu_si512(ps[7].add(p));
                        s7 = dpwssd_epi32(s7, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q7, neg_m, zero, q7)), sc16);
                    }
                    let lo = hsum_4x_epi32_to_m128(s0, s1, s2, s3);
                    let hi = hsum_4x_epi32_to_m128(s4, s5, s6, s7);
                    let sum_v = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
                    $acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(d_arr[$r]), dy), _mm256_cvtepi32_ps(sum_v), $acc);
                };
            }
            row_step_m8!(blk, 0, acc0);
            let blk1 = &*fence_row_ptr!(acc0, blk as *const BlockIq4XsR4);
            row_step_m8!(blk1, 1, acc1);
            let blk2 = &*fence_row_ptr!(acc1, blk as *const BlockIq4XsR4);
            row_step_m8!(blk2, 2, acc2);
            let blk3 = &*fence_row_ptr!(acc2, blk as *const BlockIq4XsR4);
            row_step_m8!(blk3, 3, acc3);
        }
        let row_base = rg * 4 - r0;
        let mut v0 = [0.0f32; 8];
        let mut v1 = [0.0f32; 8];
        let mut v2 = [0.0f32; 8];
        let mut v3 = [0.0f32; 8];
        _mm256_storeu_ps(v0.as_mut_ptr(), acc0);
        _mm256_storeu_ps(v1.as_mut_ptr(), acc1);
        _mm256_storeu_ps(v2.as_mut_ptr(), acc2);
        _mm256_storeu_ps(v3.as_mut_ptr(), acc3);
        for t in 0..8 {
            *out.add(t * out_stride + row_base) = v0[t];
            *out.add(t * out_stride + row_base + 1) = v1[t];
            *out.add(t * out_stride + row_base + 2) = v2[t];
            *out.add(t * out_stride + row_base + 3) = v3[t];
        }
    }
    }
}

dispatch_q8k_p2!(
    dispatch_iq4_xs_r4_vnni,
    BlockIq4XsR4,
    iq4_xs_m1,
    iq4_xs_m2,
    iq4_xs_m3,
    iq4_xs_m4,
    iq4_xs_m6,
    iq4_xs_m8
);

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,bmi2")]
// SAFETY: Caller must verify AVX-512F/BW/VL/DQ/BMI2 support, p < 4, and grid_ptr valid for 2048 i64s.
unsafe fn decode_iq1_m_part<const GATHER: bool>(
    qs: &[u8; 32],
    qh: &[u8; 16],
    sc_p: u16,
    p: usize,
    grid_ptr: *const i64,
    sc_shuf: __m512i,
) -> (__m512i, u64) {
    // SAFETY: Caller guarantees p < 4 (qs[p*8..p*8+8], qh[p*4..p*4+4]) and grid_ptr valid for 2048 i64s.
    let (g, h) = unsafe {
        let qp = qs.as_ptr().add(p * 8);
        let hp = qh.as_ptr().add(p * 4);
        let q0 = core::ptr::read_unaligned(qp as *const u32) as u64;
        let q1 = core::ptr::read_unaligned(qp.add(4) as *const u32) as u64;
        let h = core::ptr::read_unaligned(hp as *const u32);
        let i_lo = _pdep_u64(q0, 0x00ff_00ff_00ff_00ff)
            | _pdep_u64((h & 0x7777) as u64, 0x0f00_0f00_0f00_0f00);
        let i_hi = _pdep_u64(q1, 0x00ff_00ff_00ff_00ff)
            | _pdep_u64(((h >> 16) & 0x7777) as u64, 0x0f00_0f00_0f00_0f00);
        let g = if GATHER {
            let v_idx = _mm256_cvtepu16_epi32(_mm_set_epi64x(i_hi as i64, i_lo as i64));
            _mm512_i32gather_epi64::<8>(v_idx, grid_ptr)
        } else {
            let lo = _mm256_setr_epi64x(
                *grid_ptr.add((i_lo & 0x7ff) as usize),
                *grid_ptr.add(((i_lo >> 16) & 0x7ff) as usize),
                *grid_ptr.add(((i_lo >> 32) & 0x7ff) as usize),
                *grid_ptr.add(((i_lo >> 48) & 0x7ff) as usize),
            );
            let hi = _mm256_setr_epi64x(
                *grid_ptr.add((i_hi & 0x7ff) as usize),
                *grid_ptr.add(((i_hi >> 16) & 0x7ff) as usize),
                *grid_ptr.add(((i_hi >> 32) & 0x7ff) as usize),
                *grid_ptr.add(((i_hi >> 48) & 0x7ff) as usize),
            );
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
        };
        (g, h)
    };
    let ds = _pdep_u64(_pext_u32(h, 0x8888_8888) as u64, 0x0101_0101_0101_0101)
        .wrapping_mul(0xff);
    let s0 = (2 * (sc_p & 7) + 1) as u8;
    let s1 = (2 * ((sc_p >> 3) & 7) + 1) as u8;
    let s2 = (2 * ((sc_p >> 6) & 7) + 1) as u8;
    let s3 = (2 * ((sc_p >> 9) & 7) + 1) as u8;
    let ls8 = pack_sc4_u8(s0, s1, s2, s3, sc_shuf);
    let ls8x8 = _mm512_slli_epi16(ls8, 3);
    let gm = _mm512_movepi8_mask(g);
    let nz = _mm512_test_epi8_mask(g, g);
    let neg_m = gm | (!nz & ds);
    let same_m = nz & !(gm ^ ds);
    let opp_m = nz & (gm ^ ds);
    let mag_u8 = _mm512_mask_sub_epi8(
        _mm512_mask_add_epi8(ls8, same_m, ls8x8, ls8),
        opp_m,
        ls8x8,
        ls8,
    );
    (mag_u8, neg_m)
}

#[inline]
#[target_feature(enable = "avx,f16c")]
fn iq1_m_row_scale(sc: &[u16; 4]) -> f32 {
    let scale_u16 = (sc[0] >> 12)
        | ((sc[1] >> 8) & 0x00f0)
        | ((sc[2] >> 4) & 0x0f00)
        | (sc[3] & 0xf000);
    cvt_f16_scalar(scale_u16) * IQ1M_DELTA
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,bmi2,ssse3,fma,f16c")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/BMI2/F16C support and valid r4/y_packed/out bounds for M=1.
unsafe fn iq1_m_m1<const GATHER: bool>(
    r4: *const BlockIq1MR4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8K,
    out: *mut f32,
    _out_stride: usize,
) {
    if nb == 0 {
        return;
    }
    const BLK_BYTES: usize = core::mem::size_of::<BlockIq1MR4>();
    let zero = _mm512_setzero_si512();
    let zf = _mm_setzero_ps();
    let sc_shuf = sc4_u8_shuf_mask();
    let grid_ptr = IQ1S_GRID.as_ptr() as *const i64;
    let end_blk = (r1 / 4) * nb;

    // SAFETY: Caller guarantees r4/y_packed/out bounds and AVX-512 VNNI/BMI2/F16C support for M=1.
    unsafe {
    for rg in (r0 / 4)..(r1 / 4) {
        let mut acc0 = zf;
        let mut acc1 = zf;
        let mut acc2 = zf;
        let mut acc3 = zf;
        let rg_base = rg * nb;
        for b in 0..nb {
            let idx = rg_base + b;
            if idx + 8 < end_blk {
                prefetch_blk::<BLK_BYTES>(r4.add(idx + 8) as *const u8);
            }
            let blk = &*r4.add(idx);
            let yb = &*y_packed.add(b);
            let dy = yb.d;
            let qp = yb.qs.as_ptr() as *const __m512i;
            macro_rules! row_step {
                ($blk_r:expr, $qp_r:expr, $r:expr, $acc:ident) => {
                    let d_w = iq1_m_row_scale(&$blk_r.sc[$r]);
                    let mut sumi0 = zero;
                    let mut sumi1 = zero;
                    let mut bp = $blk_r as *const BlockIq1MR4;
                    let mut qq = $qp_r;
                    macro_rules! step_p {
                        ($p:expr, $sum:ident) => {
                            if $p > 0 && !GATHER {
                                core::arch::asm!("/* {0} {1} */", inout(reg) bp, inout(reg) qq, options(nomem, nostack, preserves_flags));
                            }
                            let br = &*bp;
                            let (mag_u8, neg_m) = decode_iq1_m_part::<GATHER>(
                                &br.qs[$r],
                                &br.qh[$r],
                                br.sc[$r][$p],
                                $p,
                                grid_ptr,
                                sc_shuf,
                            );
                            let qv = _mm512_loadu_si512(qq.add($p));
                            $sum = dpbusd_epi32($sum, mag_u8, _mm512_mask_sub_epi8(qv, neg_m, zero, qv));
                        };
                    }
                    step_p!(0, sumi0);
                    step_p!(1, sumi1);
                    step_p!(2, sumi0);
                    step_p!(3, sumi1);
                    let sum_i = hsum_epi32_512(_mm512_add_epi32(sumi0, sumi1));
                    $acc = _mm_fmadd_ss(
                        _mm_set_ss(d_w * dy),
                        _mm_cvtsi32_ss(zf, sum_i),
                        $acc,
                    );
                };
            }
            row_step!(blk, qp, 0, acc0);
            let (blk1, qp1) = fence_row_ptr!(@128 acc0, blk as *const BlockIq1MR4, qp);
            row_step!(&*blk1, qp1, 1, acc1);
            let (blk2, qp2) = fence_row_ptr!(@128 acc1, blk as *const BlockIq1MR4, qp);
            row_step!(&*blk2, qp2, 2, acc2);
            let (blk3, qp3) = fence_row_ptr!(@128 acc2, blk as *const BlockIq1MR4, qp);
            row_step!(&*blk3, qp3, 3, acc3);
        }
        let row_base = rg * 4 - r0;
        *out.add(row_base) = _mm_cvtss_f32(acc0);
        *out.add(row_base + 1) = _mm_cvtss_f32(acc1);
        *out.add(row_base + 2) = _mm_cvtss_f32(acc2);
        *out.add(row_base + 3) = _mm_cvtss_f32(acc3);
    }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,bmi2,ssse3,fma,f16c")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/BMI2/F16C support and valid r4/y_packed/out bounds for M=2.
unsafe fn iq1_m_m2<const GATHER: bool>(
    r4: *const BlockIq1MR4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8K,
    out: *mut f32,
    out_stride: usize,
) {
    if nb == 0 {
        return;
    }
    const BLK_BYTES: usize = core::mem::size_of::<BlockIq1MR4>();
    let zero = _mm512_setzero_si512();
    let sc_shuf = sc4_u8_shuf_mask();
    let grid_ptr = IQ1S_GRID.as_ptr() as *const i64;
    let end_blk = (r1 / 4) * nb;

    // SAFETY: Caller guarantees r4/y_packed/out bounds and AVX-512 VNNI/BMI2/F16C support for M=2.
    unsafe {
    for rg in (r0 / 4)..(r1 / 4) {
        let mut acc0 = _mm_setzero_ps();
        let mut acc1 = _mm_setzero_ps();
        let mut acc2 = _mm_setzero_ps();
        let mut acc3 = _mm_setzero_ps();
        let rg_base = rg * nb;
        for b in 0..nb {
            let idx = rg_base + b;
            if idx + 8 < end_blk {
                prefetch_blk::<BLK_BYTES>(r4.add(idx + 8) as *const u8);
            }
            let blk = &*r4.add(idx);
            let y0 = &*y_packed.add(b);
            let y1 = &*y_packed.add(nb + b);
            let dy = _mm_setr_ps(y0.d, y1.d, 0.0, 0.0);
            let p0 = y0.qs.as_ptr() as *const __m512i;
            let p1 = y1.qs.as_ptr() as *const __m512i;
            macro_rules! row_step_m2 {
                ($blk_r:expr, $r:expr, $acc:ident) => {
                    let sc = &$blk_r.sc[$r];
                    let d_w = iq1_m_row_scale(sc);
                    let mut s0 = zero;
                    let mut s1 = zero;
                    for p in 0..4 {
                        let (mag_u8, neg_m) = decode_iq1_m_part::<GATHER>(
                            &$blk_r.qs[$r],
                            &$blk_r.qh[$r],
                            sc[p],
                            p,
                            grid_ptr,
                            sc_shuf,
                        );
                        let q0 = _mm512_loadu_si512(p0.add(p));
                        s0 = dpbusd_epi32(s0, mag_u8, _mm512_mask_sub_epi8(q0, neg_m, zero, q0));
                        let q1 = _mm512_loadu_si512(p1.add(p));
                        s1 = dpbusd_epi32(s1, mag_u8, _mm512_mask_sub_epi8(q1, neg_m, zero, q1));
                    }
                    let sum_v = hsum_2x_epi32_to_m128(s0, s1);
                    $acc = _mm_fmadd_ps(
                        _mm_mul_ps(_mm_set1_ps(d_w), dy),
                        _mm_cvtepi32_ps(sum_v),
                        $acc,
                    );
                };
            }
            row_step_m2!(blk, 0, acc0);
            let blk1 = &*fence_row_ptr!(@128 acc0, blk as *const BlockIq1MR4);
            row_step_m2!(blk1, 1, acc1);
            let blk2 = &*fence_row_ptr!(@128 acc1, blk as *const BlockIq1MR4);
            row_step_m2!(blk2, 2, acc2);
            let blk3 = &*fence_row_ptr!(@128 acc2, blk as *const BlockIq1MR4);
            row_step_m2!(blk3, 3, acc3);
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
        for t in 0..2 {
            *out.add(t * out_stride + row_base) = v0[t];
            *out.add(t * out_stride + row_base + 1) = v1[t];
            *out.add(t * out_stride + row_base + 2) = v2[t];
            *out.add(t * out_stride + row_base + 3) = v3[t];
        }
    }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,bmi2,ssse3,fma,f16c")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/BMI2/F16C support and valid r4/y_packed/out bounds for M=3.
unsafe fn iq1_m_m3<const GATHER: bool>(
    r4: *const BlockIq1MR4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8K,
    out: *mut f32,
    out_stride: usize,
) {
    if nb == 0 {
        return;
    }
    const BLK_BYTES: usize = core::mem::size_of::<BlockIq1MR4>();
    let zero = _mm512_setzero_si512();
    let sc_shuf = sc4_u8_shuf_mask();
    let grid_ptr = IQ1S_GRID.as_ptr() as *const i64;
    let end_blk = (r1 / 4) * nb;

    // SAFETY: Caller guarantees r4/y_packed/out bounds and AVX-512 VNNI/BMI2/F16C support for M=3.
    unsafe {
    for rg in (r0 / 4)..(r1 / 4) {
        let mut acc0 = _mm_setzero_ps();
        let mut acc1 = _mm_setzero_ps();
        let mut acc2 = _mm_setzero_ps();
        let mut acc3 = _mm_setzero_ps();
        let rg_base = rg * nb;
        for b in 0..nb {
            let idx = rg_base + b;
            if idx + 8 < end_blk {
                prefetch_blk::<BLK_BYTES>(r4.add(idx + 8) as *const u8);
            }
            let blk = &*r4.add(idx);
            let y0 = &*y_packed.add(b);
            let y1 = &*y_packed.add(nb + b);
            let y2 = &*y_packed.add(2 * nb + b);
            let dy = _mm_setr_ps(y0.d, y1.d, y2.d, 0.0);
            let p0 = y0.qs.as_ptr() as *const __m512i;
            let p1 = y1.qs.as_ptr() as *const __m512i;
            let p2 = y2.qs.as_ptr() as *const __m512i;
            macro_rules! row_step_m3 {
                ($blk_r:expr, $r:expr, $acc:ident) => {
                    let sc = &$blk_r.sc[$r];
                    let d_w = iq1_m_row_scale(sc);
                    let mut s0 = zero;
                    let mut s1 = zero;
                    let mut s2 = zero;
                    for p in 0..4 {
                        let (mag_u8, neg_m) = decode_iq1_m_part::<GATHER>(
                            &$blk_r.qs[$r],
                            &$blk_r.qh[$r],
                            sc[p],
                            p,
                            grid_ptr,
                            sc_shuf,
                        );
                        let q0 = _mm512_loadu_si512(p0.add(p));
                        s0 = dpbusd_epi32(s0, mag_u8, _mm512_mask_sub_epi8(q0, neg_m, zero, q0));
                        let q1 = _mm512_loadu_si512(p1.add(p));
                        s1 = dpbusd_epi32(s1, mag_u8, _mm512_mask_sub_epi8(q1, neg_m, zero, q1));
                        let q2 = _mm512_loadu_si512(p2.add(p));
                        s2 = dpbusd_epi32(s2, mag_u8, _mm512_mask_sub_epi8(q2, neg_m, zero, q2));
                    }
                    let sum_v = hsum_4x_epi32_to_m128(s0, s1, s2, zero);
                    $acc = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(d_w), dy), _mm_cvtepi32_ps(sum_v), $acc);
                };
            }
            row_step_m3!(blk, 0, acc0);
            let blk1 = &*fence_row_ptr!(@128 acc0, blk as *const BlockIq1MR4);
            row_step_m3!(blk1, 1, acc1);
            let blk2 = &*fence_row_ptr!(@128 acc1, blk as *const BlockIq1MR4);
            row_step_m3!(blk2, 2, acc2);
            let blk3 = &*fence_row_ptr!(@128 acc2, blk as *const BlockIq1MR4);
            row_step_m3!(blk3, 3, acc3);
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
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,bmi2,ssse3,fma,f16c")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/BMI2/F16C support and valid r4/y_packed/out bounds for M=4.
unsafe fn iq1_m_m4<const GATHER: bool>(
    r4: *const BlockIq1MR4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8K,
    out: *mut f32,
    out_stride: usize,
) {
    if nb == 0 {
        return;
    }
    const BLK_BYTES: usize = core::mem::size_of::<BlockIq1MR4>();
    let zero = _mm512_setzero_si512();
    let sc_shuf = sc4_u8_shuf_mask();
    let grid_ptr = IQ1S_GRID.as_ptr() as *const i64;
    let end_blk = (r1 / 4) * nb;

    // SAFETY: Caller guarantees r4/y_packed/out bounds and AVX-512 VNNI/BMI2/F16C support for M=4.
    unsafe {
    for rg in (r0 / 4)..(r1 / 4) {
        let mut acc0 = _mm_setzero_ps();
        let mut acc1 = _mm_setzero_ps();
        let mut acc2 = _mm_setzero_ps();
        let mut acc3 = _mm_setzero_ps();
        let rg_base = rg * nb;
        for b in 0..nb {
            let idx = rg_base + b;
            if idx + 8 < end_blk {
                prefetch_blk::<BLK_BYTES>(r4.add(idx + 8) as *const u8);
            }
            let blk = &*r4.add(idx);
            let ys = [
                &*y_packed.add(b),
                &*y_packed.add(nb + b),
                &*y_packed.add(2 * nb + b),
                &*y_packed.add(3 * nb + b),
            ];
            let dy = _mm_setr_ps(ys[0].d, ys[1].d, ys[2].d, ys[3].d);
            let ps = [
                ys[0].qs.as_ptr() as *const __m512i,
                ys[1].qs.as_ptr() as *const __m512i,
                ys[2].qs.as_ptr() as *const __m512i,
                ys[3].qs.as_ptr() as *const __m512i,
            ];
            macro_rules! row_step_m4 {
                ($blk_r:expr, $r:expr, $acc:ident) => {
                    let sc = &$blk_r.sc[$r];
                    let d_w = iq1_m_row_scale(sc);
                    let mut s0 = zero;
                    let mut s1 = zero;
                    let mut s2 = zero;
                    let mut s3 = zero;
                    for p in 0..4 {
                        let (mag_u8, neg_m) = decode_iq1_m_part::<GATHER>(
                            &$blk_r.qs[$r],
                            &$blk_r.qh[$r],
                            sc[p],
                            p,
                            grid_ptr,
                            sc_shuf,
                        );
                        let q0 = _mm512_loadu_si512(ps[0].add(p));
                        s0 = dpbusd_epi32(s0, mag_u8, _mm512_mask_sub_epi8(q0, neg_m, zero, q0));
                        let q1 = _mm512_loadu_si512(ps[1].add(p));
                        s1 = dpbusd_epi32(s1, mag_u8, _mm512_mask_sub_epi8(q1, neg_m, zero, q1));
                        let q2 = _mm512_loadu_si512(ps[2].add(p));
                        s2 = dpbusd_epi32(s2, mag_u8, _mm512_mask_sub_epi8(q2, neg_m, zero, q2));
                        let q3 = _mm512_loadu_si512(ps[3].add(p));
                        s3 = dpbusd_epi32(s3, mag_u8, _mm512_mask_sub_epi8(q3, neg_m, zero, q3));
                    }
                    let sum_v = hsum_4x_epi32_to_m128(s0, s1, s2, s3);
                    $acc = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(d_w), dy), _mm_cvtepi32_ps(sum_v), $acc);
                };
            }
            row_step_m4!(blk, 0, acc0);
            let blk1 = &*fence_row_ptr!(@128 acc0, blk as *const BlockIq1MR4);
            row_step_m4!(blk1, 1, acc1);
            let blk2 = &*fence_row_ptr!(@128 acc1, blk as *const BlockIq1MR4);
            row_step_m4!(blk2, 2, acc2);
            let blk3 = &*fence_row_ptr!(@128 acc2, blk as *const BlockIq1MR4);
            row_step_m4!(blk3, 3, acc3);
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
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,bmi2,ssse3,fma,f16c")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/BMI2/F16C support and valid r4/y_packed/out bounds for M=6.
unsafe fn iq1_m_m6<const GATHER: bool>(
    r4: *const BlockIq1MR4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8K,
    out: *mut f32,
    out_stride: usize,
) {
    if nb == 0 {
        return;
    }
    const BLK_BYTES: usize = core::mem::size_of::<BlockIq1MR4>();
    let zero = _mm512_setzero_si512();
    let sc_shuf = sc4_u8_shuf_mask();
    let grid_ptr = IQ1S_GRID.as_ptr() as *const i64;
    let end_blk = (r1 / 4) * nb;

    // SAFETY: Caller guarantees r4/y_packed/out bounds and AVX-512 VNNI/BMI2/F16C support for M=6.
    unsafe {
    for rg in (r0 / 4)..(r1 / 4) {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let rg_base = rg * nb;
        for b in 0..nb {
            let idx = rg_base + b;
            if idx + 8 < end_blk {
                prefetch_blk::<BLK_BYTES>(r4.add(idx + 8) as *const u8);
            }
            let blk = &*r4.add(idx);
            let ys = [
                &*y_packed.add(b),
                &*y_packed.add(nb + b),
                &*y_packed.add(2 * nb + b),
                &*y_packed.add(3 * nb + b),
                &*y_packed.add(4 * nb + b),
                &*y_packed.add(5 * nb + b),
            ];
            let dy = _mm256_setr_ps(
                ys[0].d, ys[1].d, ys[2].d, ys[3].d, ys[4].d, ys[5].d, 0.0, 0.0,
            );
            let ps = [
                ys[0].qs.as_ptr() as *const __m512i,
                ys[1].qs.as_ptr() as *const __m512i,
                ys[2].qs.as_ptr() as *const __m512i,
                ys[3].qs.as_ptr() as *const __m512i,
                ys[4].qs.as_ptr() as *const __m512i,
                ys[5].qs.as_ptr() as *const __m512i,
            ];
            macro_rules! row_step_m6 {
                ($blk_r:expr, $r:expr, $acc:ident) => {
                    let sc = &$blk_r.sc[$r];
                    let d_w = iq1_m_row_scale(sc);
                    let mut s0 = zero;
                    let mut s1 = zero;
                    let mut s2 = zero;
                    let mut s3 = zero;
                    let mut s4 = zero;
                    let mut s5 = zero;
                    for p in 0..4 {
                        let (mag_u8, neg_m) = decode_iq1_m_part::<GATHER>(
                            &$blk_r.qs[$r],
                            &$blk_r.qh[$r],
                            sc[p],
                            p,
                            grid_ptr,
                            sc_shuf,
                        );
                        let q0 = _mm512_loadu_si512(ps[0].add(p));
                        s0 = dpbusd_epi32(s0, mag_u8, _mm512_mask_sub_epi8(q0, neg_m, zero, q0));
                        let q1 = _mm512_loadu_si512(ps[1].add(p));
                        s1 = dpbusd_epi32(s1, mag_u8, _mm512_mask_sub_epi8(q1, neg_m, zero, q1));
                        let q2 = _mm512_loadu_si512(ps[2].add(p));
                        s2 = dpbusd_epi32(s2, mag_u8, _mm512_mask_sub_epi8(q2, neg_m, zero, q2));
                        let q3 = _mm512_loadu_si512(ps[3].add(p));
                        s3 = dpbusd_epi32(s3, mag_u8, _mm512_mask_sub_epi8(q3, neg_m, zero, q3));
                        let q4 = _mm512_loadu_si512(ps[4].add(p));
                        s4 = dpbusd_epi32(s4, mag_u8, _mm512_mask_sub_epi8(q4, neg_m, zero, q4));
                        let q5 = _mm512_loadu_si512(ps[5].add(p));
                        s5 = dpbusd_epi32(s5, mag_u8, _mm512_mask_sub_epi8(q5, neg_m, zero, q5));
                    }
                    let lo = hsum_4x_epi32_to_m128(s0, s1, s2, s3);
                    let hi = hsum_4x_epi32_to_m128(s4, s5, zero, zero);
                    let sum_v = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
                    $acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(d_w), dy), _mm256_cvtepi32_ps(sum_v), $acc);
                };
            }
            row_step_m6!(blk, 0, acc0);
            let blk1 = &*fence_row_ptr!(acc0, blk as *const BlockIq1MR4);
            row_step_m6!(blk1, 1, acc1);
            let blk2 = &*fence_row_ptr!(acc1, blk as *const BlockIq1MR4);
            row_step_m6!(blk2, 2, acc2);
            let blk3 = &*fence_row_ptr!(acc2, blk as *const BlockIq1MR4);
            row_step_m6!(blk3, 3, acc3);
        }
        let row_base = rg * 4 - r0;
        let mut v0 = [0.0f32; 8];
        let mut v1 = [0.0f32; 8];
        let mut v2 = [0.0f32; 8];
        let mut v3 = [0.0f32; 8];
        _mm256_storeu_ps(v0.as_mut_ptr(), acc0);
        _mm256_storeu_ps(v1.as_mut_ptr(), acc1);
        _mm256_storeu_ps(v2.as_mut_ptr(), acc2);
        _mm256_storeu_ps(v3.as_mut_ptr(), acc3);
        for t in 0..6 {
            *out.add(t * out_stride + row_base) = v0[t];
            *out.add(t * out_stride + row_base + 1) = v1[t];
            *out.add(t * out_stride + row_base + 2) = v2[t];
            *out.add(t * out_stride + row_base + 3) = v3[t];
        }
    }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,bmi2,ssse3,fma,f16c")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/BMI2/F16C support and valid r4/y_packed/out bounds for M=8.
unsafe fn iq1_m_m8<const GATHER: bool>(
    r4: *const BlockIq1MR4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8K,
    out: *mut f32,
    out_stride: usize,
) {
    if nb == 0 {
        return;
    }
    const BLK_BYTES: usize = core::mem::size_of::<BlockIq1MR4>();
    let zero = _mm512_setzero_si512();
    let sc_shuf = sc4_u8_shuf_mask();
    let grid_ptr = IQ1S_GRID.as_ptr() as *const i64;
    let end_blk = (r1 / 4) * nb;

    // SAFETY: Caller guarantees r4/y_packed/out bounds and AVX-512 VNNI/BMI2/F16C support for M=8.
    unsafe {
    for rg in (r0 / 4)..(r1 / 4) {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let rg_base = rg * nb;
        for b in 0..nb {
            let idx = rg_base + b;
            if idx + 8 < end_blk {
                prefetch_blk::<BLK_BYTES>(r4.add(idx + 8) as *const u8);
            }
            let blk = &*r4.add(idx);
            let ys = [
                &*y_packed.add(b),
                &*y_packed.add(nb + b),
                &*y_packed.add(2 * nb + b),
                &*y_packed.add(3 * nb + b),
                &*y_packed.add(4 * nb + b),
                &*y_packed.add(5 * nb + b),
                &*y_packed.add(6 * nb + b),
                &*y_packed.add(7 * nb + b),
            ];
            let dy = _mm256_setr_ps(
                ys[0].d, ys[1].d, ys[2].d, ys[3].d, ys[4].d, ys[5].d, ys[6].d, ys[7].d,
            );
            let ps = [
                ys[0].qs.as_ptr() as *const __m512i,
                ys[1].qs.as_ptr() as *const __m512i,
                ys[2].qs.as_ptr() as *const __m512i,
                ys[3].qs.as_ptr() as *const __m512i,
                ys[4].qs.as_ptr() as *const __m512i,
                ys[5].qs.as_ptr() as *const __m512i,
                ys[6].qs.as_ptr() as *const __m512i,
                ys[7].qs.as_ptr() as *const __m512i,
            ];
            macro_rules! row_step_m8 {
                ($blk_r:expr, $r:expr, $acc:ident) => {
                    let sc = &$blk_r.sc[$r];
                    let d_w = iq1_m_row_scale(sc);
                    let mut s0 = zero;
                    let mut s1 = zero;
                    let mut s2 = zero;
                    let mut s3 = zero;
                    let mut s4 = zero;
                    let mut s5 = zero;
                    let mut s6 = zero;
                    let mut s7 = zero;
                    for p in 0..4 {
                        let (mag_u8, neg_m) = decode_iq1_m_part::<GATHER>(
                            &$blk_r.qs[$r],
                            &$blk_r.qh[$r],
                            sc[p],
                            p,
                            grid_ptr,
                            sc_shuf,
                        );
                        let q0 = _mm512_loadu_si512(ps[0].add(p));
                        s0 = dpbusd_epi32(s0, mag_u8, _mm512_mask_sub_epi8(q0, neg_m, zero, q0));
                        let q1 = _mm512_loadu_si512(ps[1].add(p));
                        s1 = dpbusd_epi32(s1, mag_u8, _mm512_mask_sub_epi8(q1, neg_m, zero, q1));
                        let q2 = _mm512_loadu_si512(ps[2].add(p));
                        s2 = dpbusd_epi32(s2, mag_u8, _mm512_mask_sub_epi8(q2, neg_m, zero, q2));
                        let q3 = _mm512_loadu_si512(ps[3].add(p));
                        s3 = dpbusd_epi32(s3, mag_u8, _mm512_mask_sub_epi8(q3, neg_m, zero, q3));
                        let q4 = _mm512_loadu_si512(ps[4].add(p));
                        s4 = dpbusd_epi32(s4, mag_u8, _mm512_mask_sub_epi8(q4, neg_m, zero, q4));
                        let q5 = _mm512_loadu_si512(ps[5].add(p));
                        s5 = dpbusd_epi32(s5, mag_u8, _mm512_mask_sub_epi8(q5, neg_m, zero, q5));
                        let q6 = _mm512_loadu_si512(ps[6].add(p));
                        s6 = dpbusd_epi32(s6, mag_u8, _mm512_mask_sub_epi8(q6, neg_m, zero, q6));
                        let q7 = _mm512_loadu_si512(ps[7].add(p));
                        s7 = dpbusd_epi32(s7, mag_u8, _mm512_mask_sub_epi8(q7, neg_m, zero, q7));
                    }
                    let lo = hsum_4x_epi32_to_m128(s0, s1, s2, s3);
                    let hi = hsum_4x_epi32_to_m128(s4, s5, s6, s7);
                    let sum_v = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
                    $acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(d_w), dy), _mm256_cvtepi32_ps(sum_v), $acc);
                };
            }
            row_step_m8!(blk, 0, acc0);
            let blk1 = &*fence_row_ptr!(acc0, blk as *const BlockIq1MR4);
            row_step_m8!(blk1, 1, acc1);
            let blk2 = &*fence_row_ptr!(acc1, blk as *const BlockIq1MR4);
            row_step_m8!(blk2, 2, acc2);
            let blk3 = &*fence_row_ptr!(acc2, blk as *const BlockIq1MR4);
            row_step_m8!(blk3, 3, acc3);
        }
        let row_base = rg * 4 - r0;
        let mut v0 = [0.0f32; 8];
        let mut v1 = [0.0f32; 8];
        let mut v2 = [0.0f32; 8];
        let mut v3 = [0.0f32; 8];
        _mm256_storeu_ps(v0.as_mut_ptr(), acc0);
        _mm256_storeu_ps(v1.as_mut_ptr(), acc1);
        _mm256_storeu_ps(v2.as_mut_ptr(), acc2);
        _mm256_storeu_ps(v3.as_mut_ptr(), acc3);
        for t in 0..8 {
            *out.add(t * out_stride + row_base) = v0[t];
            *out.add(t * out_stride + row_base + 1) = v1[t];
            *out.add(t * out_stride + row_base + 2) = v2[t];
            *out.add(t * out_stride + row_base + 3) = v3[t];
        }
    }
    }
}

dispatch_q8k_p2_gather!(
    dispatch_iq1_m_r4_vnni,
    BlockIq1MR4,
    iq1_m_m1,
    iq1_m_m2,
    iq1_m_m3,
    iq1_m_m4,
    iq1_m_m6,
    iq1_m_m8
);

