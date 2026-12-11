use core::arch::x86_64::*;

use crate::cpu_iq::repack_r4::{BlockIq1MR4, BlockIq1MR4Nolut};
use crate::quants::{BlockQ8K, IQ1M_DELTA};
use super::common::{dpbusd_epi32, dpwssd_epi32, f16_to_f32_hw, fold512_to_256, hsum256_4x_epi32, hsum256_epi32, hsum_4x_epi32_256_to_m128, iq1m_r4_gather_pair, pack_sc4_i16, sc4_perm_idx, store_r4_m1_slice, store_r4_row_group, transpose4_ps};

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
#[allow(clippy::too_many_arguments)]
// SAFETY: caller ensures AVX-512 VNNI/BMI2 support, k < 4, and qp points to 256 readable i8 values.
unsafe fn eval_iq1m_r4_m1_row<const GATHER: bool>(
    b: &BlockIq1MR4,
    k: usize,
    qp: *const i8,
    bs: __m256i,
    zero: __m512i,
    add2: __m512i,
    m_lo4: __m128i,
    sc_idx: __m512i,
    qh_shuf: __m256i,
    sh_v: __m256i,
    m700: __m256i,
) -> __m256i {
    // SAFETY: caller ensures AVX-512 VNNI/BMI2 support, k < 4, and qp points to 256 readable i8 values.
    unsafe {
        let sc_raw = _mm_loadl_epi64(b.sc4[k].as_ptr() as *const __m128i);
        let sc16_b = _mm_unpacklo_epi8(
            _mm_and_si128(sc_raw, m_lo4),
            _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
        );
        let sc_bytes = &b.sc4[k];
        let qs_p = b.qs[k].as_ptr();
        let qh_p = b.qh[k].as_ptr();

        let w0 = iq1m_r4_gather_pair::<GATHER>(qs_p, (qh_p as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
        let q0 = _mm512_loadu_si512(qp as *const __m512i);
        let sc0 = pack_sc4_i16(
            (sc_bytes[0] & 15) as i16,
            (sc_bytes[0] >> 4) as i16,
            (sc_bytes[1] & 15) as i16,
            (sc_bytes[1] >> 4) as i16,
            sc_idx,
        );
        let mut sumi0 = dpwssd_epi32(zero, _mm512_maddubs_epi16(w0, q0), sc0);

        let mut qs1 = qs_p;
        let mut qh1 = qh_p;
        let mut qp1 = qp;
        if !GATHER {
            core::arch::asm!("/* {0} {1} {2} */", inout(reg) qs1, inout(reg) qh1, inout(reg) qp1, options(nomem, nostack, preserves_flags));
        }
        let w1 = iq1m_r4_gather_pair::<GATHER>(qs1.add(8), (qh1.add(4) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
        let q1 = _mm512_loadu_si512(qp1.add(64) as *const __m512i);
        let sc1 = pack_sc4_i16(
            (sc_bytes[2] & 15) as i16,
            (sc_bytes[2] >> 4) as i16,
            (sc_bytes[3] & 15) as i16,
            (sc_bytes[3] >> 4) as i16,
            sc_idx,
        );
        let mut sumi1 = dpwssd_epi32(zero, _mm512_maddubs_epi16(w1, q1), sc1);

        let mut qs2 = qs1;
        let mut qh2 = qh1;
        let mut qp2 = qp1;
        if !GATHER {
            core::arch::asm!("/* {0} {1} {2} */", inout(reg) qs2, inout(reg) qh2, inout(reg) qp2, options(nomem, nostack, preserves_flags));
        }
        let w2 = iq1m_r4_gather_pair::<GATHER>(qs2.add(16), (qh2.add(8) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
        let q2 = _mm512_loadu_si512(qp2.add(128) as *const __m512i);
        let sc2 = pack_sc4_i16(
            (sc_bytes[4] & 15) as i16,
            (sc_bytes[4] >> 4) as i16,
            (sc_bytes[5] & 15) as i16,
            (sc_bytes[5] >> 4) as i16,
            sc_idx,
        );
        sumi0 = dpwssd_epi32(sumi0, _mm512_maddubs_epi16(w2, q2), sc2);

        let mut qs3 = qs2;
        let mut qh3 = qh2;
        let mut qp3 = qp2;
        if !GATHER {
            core::arch::asm!("/* {0} {1} {2} */", inout(reg) qs3, inout(reg) qh3, inout(reg) qp3, options(nomem, nostack, preserves_flags));
        }
        let w3 = iq1m_r4_gather_pair::<GATHER>(qs3.add(24), (qh3.add(12) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
        let q3 = _mm512_loadu_si512(qp3.add(192) as *const __m512i);
        let sc3 = pack_sc4_i16(
            (sc_bytes[6] & 15) as i16,
            (sc_bytes[6] >> 4) as i16,
            (sc_bytes[7] & 15) as i16,
            (sc_bytes[7] >> 4) as i16,
            sc_idx,
        );
        sumi1 = dpwssd_epi32(sumi1, _mm512_maddubs_epi16(w3, q3), sc3);

        let az = _mm512_add_epi32(sumi0, sumi1);
        let pr = _mm256_madd_epi16(_mm256_cvtepu8_epi16(sc16_b), bs);
        let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
        _mm256_sub_epi32(fold512_to_256(az), bias)
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
// SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/y/out_at_r0 bounds.
pub unsafe fn matmul_iq1_m_r4_m1<const GATHER: bool>(
    mat: *const BlockIq1MR4,
    nb: usize,
    row_start: usize,
    row_end: usize,
    y: *const BlockQ8K,
    out_at_r0: *mut f32,
) {
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/y/out_at_r0 bounds.
    unsafe {
        let zero = _mm512_setzero_si512();
        let add2 = _mm512_set1_epi64(0x0202_0202_0202_0202_i64);
        let m_lo4 = _mm_set1_epi8(0x0f);
        let sc_idx = sc4_perm_idx();
        let qh_shuf = _mm256_setr_epi8(
            0, -1, -1, -1, 0, -1, -1, -1, 1, -1, -1, -1, 1, -1, -1, -1,
            2, -1, -1, -1, 2, -1, -1, -1, 3, -1, -1, -1, 3, -1, -1, -1,
        );
        let sh_v = _mm256_setr_epi32(8, 4, 8, 4, 8, 4, 8, 4);
        let m700 = _mm256_set1_epi32(0x700);

        let v_delta = _mm_set1_ps(IQ1M_DELTA);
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
                }
                let yb = &*y.add(i);
                let qp = yb.qs.as_ptr();
                let bs = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);

                let wd4 = _mm_mul_ps(
                    _mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i)),
                    v_delta,
                );
                let d4 = _mm_mul_ps(wd4, _mm_set1_ps(yb.d));

                let a0 = eval_iq1m_r4_m1_row::<GATHER>(b, 0, qp, bs, zero, add2, m_lo4, sc_idx, qh_shuf, sh_v, m700);
                let b1 = &*fence_row_ptr!(a0, b as *const BlockIq1MR4);
                let qp1 = fence_row_ptr!(a0, qp);
                let a1 = eval_iq1m_r4_m1_row::<GATHER>(b1, 1, qp1, bs, zero, add2, m_lo4, sc_idx, qh_shuf, sh_v, m700);
                let b2 = &*fence_row_ptr!(a1, b as *const BlockIq1MR4);
                let qp2 = fence_row_ptr!(a1, qp);
                let a2 = eval_iq1m_r4_m1_row::<GATHER>(b2, 2, qp2, bs, zero, add2, m_lo4, sc_idx, qh_shuf, sh_v, m700);
                let b3 = &*fence_row_ptr!(a2, b as *const BlockIq1MR4);
                let qp3 = fence_row_ptr!(a2, qp);
                let a3 = eval_iq1m_r4_m1_row::<GATHER>(b3, 3, qp3, bs, zero, add2, m_lo4, sc_idx, qh_shuf, sh_v, m700);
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
pub unsafe fn matmul_iq1_m_r4_mt<const M: usize, const GATHER: bool>(
    mat: *const BlockIq1MR4,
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
        let add2 = _mm512_set1_epi64(0x0202_0202_0202_0202_i64);
        let m_lo4 = _mm_set1_epi8(0x0f);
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
        let v_delta = _mm_set1_ps(IQ1M_DELTA);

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
                let wd4 = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i)), v_delta);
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
                    let sc_raw = _mm_loadl_epi64(b.sc4[k].as_ptr() as *const __m128i);
                    let sc16_b = _mm_unpacklo_epi8(
                        _mm_and_si128(sc_raw, m_lo4),
                        _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                    );
                    let sc16_w = _mm256_cvtepu8_epi16(sc16_b);
                    let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(sc16_b),
                        shuf_sc,
                    ));
                    let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                        shuf_sc,
                    ));
                    let qs_p = b.qs[k].as_ptr();
                    let qh_p = b.qh[k].as_ptr();
                    let w0 = iq1m_r4_gather_pair::<GATHER>(qs_p, (qh_p as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                    let w1 = iq1m_r4_gather_pair::<GATHER>(qs_p.add(8), (qh_p.add(4) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                    let w2 = iq1m_r4_gather_pair::<GATHER>(qs_p.add(16), (qh_p.add(8) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                    let w3 = iq1m_r4_gather_pair::<GATHER>(qs_p.add(24), (qh_p.add(12) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);

                    let eval_t = |t: usize| -> __m256i {
                        let yt = &*yb_k.add(t);
                        let pr = _mm256_madd_epi16(sc16_w, _mm256_loadu_si256(yt.bsums.as_ptr() as *const __m256i));
                        let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
                        let qp = yt.qs.as_ptr();
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_loadu_si512(qp as *const __m512i));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_loadu_si512(qp.add(64) as *const __m512i));
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_loadu_si512(qp.add(128) as *const __m512i));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_loadu_si512(qp.add(192) as *const __m512i));
                        let az = _mm512_add_epi32(
                            _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                            _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                        );
                        _mm256_sub_epi32(fold512_to_256(az), bias)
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
pub unsafe fn matmul_iq1_m_r4_general<const GATHER: bool>(
    mat: *const BlockIq1MR4,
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
        let add2 = _mm512_set1_epi64(0x0202_0202_0202_0202_i64);
        let m_lo4 = _mm_set1_epi8(0x0f);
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
                }
                let yb = yp.add(i * m_tok);
                for k in k0..k1 {
                    let mut yb_k = yb;
                    core::arch::asm!("/* {0} */", inout(reg) yb_k, options(nomem, nostack, preserves_flags));
                    let wd = f16_to_f32_hw(b.d[k]) * IQ1M_DELTA;
                    let wd4 = _mm_set1_ps(wd);
                    let sc_raw = _mm_loadl_epi64(b.sc4[k].as_ptr() as *const __m128i);
                    let sc16_b = _mm_unpacklo_epi8(
                        _mm_and_si128(sc_raw, m_lo4),
                        _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                    );
                    let sc16_w = _mm256_cvtepu8_epi16(sc16_b);
                    let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(sc16_b),
                        shuf_sc,
                    ));
                    let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                        shuf_sc,
                    ));
                    let qs_p = b.qs[k].as_ptr();
                    let qh_p = b.qh[k].as_ptr();
                    let w0 = iq1m_r4_gather_pair::<GATHER>(qs_p, (qh_p as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                    let w1 = iq1m_r4_gather_pair::<GATHER>(qs_p.add(8), (qh_p.add(4) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                    let w2 = iq1m_r4_gather_pair::<GATHER>(qs_p.add(16), (qh_p.add(8) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                    let w3 = iq1m_r4_gather_pair::<GATHER>(qs_p.add(24), (qh_p.add(12) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);

                    let eval1 = |yt: &BlockQ8K| -> __m256i {
                        let pr = _mm256_madd_epi16(sc16_w, _mm256_loadu_si256(yt.bsums.as_ptr() as *const __m256i));
                        let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
                        let qp = yt.qs.as_ptr();
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_loadu_si512(qp as *const __m512i));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_loadu_si512(qp.add(64) as *const __m512i));
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_loadu_si512(qp.add(128) as *const __m512i));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_loadu_si512(qp.add(192) as *const __m512i));
                        let az = _mm512_add_epi32(
                            _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                            _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                        );
                        _mm256_sub_epi32(fold512_to_256(az), bias)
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
pub unsafe fn dispatch_iq1_m_r4<const GATHER: bool>(
    mat: *const BlockIq1MR4,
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
            1 => matmul_iq1_m_r4_m1::<GATHER>(mat, nb, row_start, row_end, packed, out_ptr.add(row_start)),
            2 => matmul_iq1_m_r4_mt::<2, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            3 => matmul_iq1_m_r4_mt::<3, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            4 => matmul_iq1_m_r4_mt::<4, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            5 => matmul_iq1_m_r4_mt::<5, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            6 => matmul_iq1_m_r4_mt::<6, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            7 => matmul_iq1_m_r4_mt::<7, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            8 => matmul_iq1_m_r4_mt::<8, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            _ => matmul_iq1_m_r4_general::<GATHER>(mat, nb, row_start, row_end, packed, m, out_ptr, out_stride),
        }
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
// SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/y/out_at_r0 bounds.
pub unsafe fn matmul_iq1_m_r4_nolut_m1(
    mat: *const BlockIq1MR4Nolut,
    nb: usize,
    row_start: usize,
    row_end: usize,
    y: *const BlockQ8K,
    out_at_r0: *mut f32,
) {
    // SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/y/out_at_r0 bounds.
    unsafe {
        let zero = _mm512_setzero_si512();
        let m_18 = _mm512_set1_epi8(0x18);
        let add2 = _mm512_set1_epi64(0x0202_0202_0202_0202_i64);
        let m_lo4 = _mm_set1_epi8(0x0f);
        let shuf_sc = _mm256_setr_epi8(
            0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5,
            2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
        );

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
                if blk_idx + 3 < total_blks {
                    let pf = mat.add(blk_idx + 3) as *const i8;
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
                let bs = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);

                let eval_k = |k: usize| -> __m256i {
                    let sc_raw = _mm_loadl_epi64(b.sc4[k].as_ptr() as *const __m128i);
                    let sc16_b = _mm_unpacklo_epi8(
                        _mm_and_si128(sc_raw, m_lo4),
                        _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                    );
                    let pr = _mm256_madd_epi16(_mm256_cvtepu8_epi16(sc16_b), bs);
                    let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
                    let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(sc16_b),
                        shuf_sc,
                    ));
                    let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                        shuf_sc,
                    ));

                    let q_all = _mm512_loadu_si512(b.q2[k].as_ptr() as *const __m512i);
                    let pd = b.pos_delta[k];

                    let w0_b = _mm512_and_si512(_mm512_slli_epi16(q_all, 3), m_18);
                    let w0 = _mm512_mask_or_epi64(w0_b, pd[0], w0_b, add2);
                    let dp0 = dpbusd_epi32(zero, w0, q0);

                    let w1_b = _mm512_and_si512(_mm512_slli_epi16(q_all, 1), m_18);
                    let w1 = _mm512_mask_or_epi64(w1_b, pd[1], w1_b, add2);
                    let dp1 = dpbusd_epi32(zero, w1, q1);

                    let w2_b = _mm512_and_si512(_mm512_srli_epi16(q_all, 1), m_18);
                    let w2 = _mm512_mask_or_epi64(w2_b, pd[2], w2_b, add2);
                    let dp2 = dpbusd_epi32(zero, w2, q2);

                    let w3_b = _mm512_and_si512(_mm512_srli_epi16(q_all, 3), m_18);
                    let w3 = _mm512_mask_or_epi64(w3_b, pd[3], w3_b, add2);
                    let dp3 = dpbusd_epi32(zero, w3, q3);

                    let az = _mm512_add_epi32(
                        _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                        _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                    );
                    _mm256_sub_epi32(fold512_to_256(az), bias)
                };
                let a0 = eval_k(0);
                let a1 = eval_k(1);
                let a2 = eval_k(2);
                let a3 = eval_k(3);
                let tot4 = hsum256_4x_epi32(a0, a1, a2, a3);
                let d4 = _mm_mul_ps(
                    _mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i)),
                    _mm_set1_ps(yb.d * IQ1M_DELTA),
                );
                sum4 = _mm_fmadd_ps(d4, _mm_cvtepi32_ps(tot4), sum4);
            }
            store_r4_m1_slice(out_at_r0, r_base, row_start, row_end, sum4);
        }
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
// SAFETY: caller ensures Cascade Lake AVX-512 VNNI support and valid mat/yp/out_ptr bounds.
pub unsafe fn matmul_iq1_m_r4_nolut_mt<const M: usize>(
    mat: *const BlockIq1MR4Nolut,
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
        let m_18 = _mm512_set1_epi8(0x18);
        let add2 = _mm512_set1_epi64(0x0202_0202_0202_0202_i64);
        let m_lo4 = _mm_set1_epi8(0x0f);
        let shuf_sc = _mm256_setr_epi8(
            0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5,
            2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
        );
        let v_delta = _mm_set1_ps(IQ1M_DELTA);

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
                let wd4 = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i)), v_delta);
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
                    let sc_raw = _mm_loadl_epi64(b.sc4[k].as_ptr() as *const __m128i);
                    let sc16_b = _mm_unpacklo_epi8(
                        _mm_and_si128(sc_raw, m_lo4),
                        _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                    );
                    let sc16_w = _mm256_cvtepu8_epi16(sc16_b);
                    let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(sc16_b),
                        shuf_sc,
                    ));
                    let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                        shuf_sc,
                    ));

                    let q_all = _mm512_loadu_si512(b.q2[k].as_ptr() as *const __m512i);
                    let pd = b.pos_delta[k];
                    let w0_b = _mm512_and_si512(_mm512_slli_epi16(q_all, 3), m_18);
                    let w0 = _mm512_mask_or_epi64(w0_b, pd[0], w0_b, add2);
                    let w1_b = _mm512_and_si512(_mm512_slli_epi16(q_all, 1), m_18);
                    let w1 = _mm512_mask_or_epi64(w1_b, pd[1], w1_b, add2);
                    let w2_b = _mm512_and_si512(_mm512_srli_epi16(q_all, 1), m_18);
                    let w2 = _mm512_mask_or_epi64(w2_b, pd[2], w2_b, add2);
                    let w3_b = _mm512_and_si512(_mm512_srli_epi16(q_all, 3), m_18);
                    let w3 = _mm512_mask_or_epi64(w3_b, pd[3], w3_b, add2);

                    let eval_t = |t: usize| -> __m256i {
                        let yt = &*yb_k.add(t);
                        let pr = _mm256_madd_epi16(sc16_w, _mm256_loadu_si256(yt.bsums.as_ptr() as *const __m256i));
                        let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
                        let qp = yt.qs.as_ptr();
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_loadu_si512(qp as *const __m512i));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_loadu_si512(qp.add(64) as *const __m512i));
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_loadu_si512(qp.add(128) as *const __m512i));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_loadu_si512(qp.add(192) as *const __m512i));
                        let az = _mm512_add_epi32(
                            _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                            _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                        );
                        _mm256_sub_epi32(fold512_to_256(az), bias)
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
pub unsafe fn matmul_iq1_m_r4_nolut_general(
    mat: *const BlockIq1MR4Nolut,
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
        let m_18 = _mm512_set1_epi8(0x18);
        let add2 = _mm512_set1_epi64(0x0202_0202_0202_0202_i64);
        let m_lo4 = _mm_set1_epi8(0x0f);
        let shuf_sc = _mm256_setr_epi8(
            0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5,
            2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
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
                }
                let yb = yp.add(i * m_tok);
                for k in k0..k1 {
                    let mut yb_k = yb;
                    core::arch::asm!("/* {0} */", inout(reg) yb_k, options(nomem, nostack, preserves_flags));
                    let wd = f16_to_f32_hw(b.d[k]) * IQ1M_DELTA;
                    let wd4 = _mm_set1_ps(wd);
                    let sc_raw = _mm_loadl_epi64(b.sc4[k].as_ptr() as *const __m128i);
                    let sc16_b = _mm_unpacklo_epi8(
                        _mm_and_si128(sc_raw, m_lo4),
                        _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                    );
                    let sc16_w = _mm256_cvtepu8_epi16(sc16_b);
                    let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(sc16_b),
                        shuf_sc,
                    ));
                    let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                        shuf_sc,
                    ));

                    let q_all = _mm512_loadu_si512(b.q2[k].as_ptr() as *const __m512i);
                    let pd = b.pos_delta[k];
                    let w0_b = _mm512_and_si512(_mm512_slli_epi16(q_all, 3), m_18);
                    let w0 = _mm512_mask_or_epi64(w0_b, pd[0], w0_b, add2);
                    let w1_b = _mm512_and_si512(_mm512_slli_epi16(q_all, 1), m_18);
                    let w1 = _mm512_mask_or_epi64(w1_b, pd[1], w1_b, add2);
                    let w2_b = _mm512_and_si512(_mm512_srli_epi16(q_all, 1), m_18);
                    let w2 = _mm512_mask_or_epi64(w2_b, pd[2], w2_b, add2);
                    let w3_b = _mm512_and_si512(_mm512_srli_epi16(q_all, 3), m_18);
                    let w3 = _mm512_mask_or_epi64(w3_b, pd[3], w3_b, add2);

                    let eval1 = |yt: &BlockQ8K| -> __m256i {
                        let pr = _mm256_madd_epi16(sc16_w, _mm256_loadu_si256(yt.bsums.as_ptr() as *const __m256i));
                        let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
                        let qp = yt.qs.as_ptr();
                        let dp0 = dpbusd_epi32(zero, w0, _mm512_loadu_si512(qp as *const __m512i));
                        let dp1 = dpbusd_epi32(zero, w1, _mm512_loadu_si512(qp.add(64) as *const __m512i));
                        let dp2 = dpbusd_epi32(zero, w2, _mm512_loadu_si512(qp.add(128) as *const __m512i));
                        let dp3 = dpbusd_epi32(zero, w3, _mm512_loadu_si512(qp.add(192) as *const __m512i));
                        let az = _mm512_add_epi32(
                            _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                            _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                        );
                        _mm256_sub_epi32(fold512_to_256(az), bias)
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
pub unsafe fn dispatch_iq1_m_r4_nolut(
    mat: *const BlockIq1MR4Nolut,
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
            1 => matmul_iq1_m_r4_nolut_m1(mat, nb, row_start, row_end, packed, out_ptr.add(row_start)),
            2 => matmul_iq1_m_r4_nolut_mt::<2>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            3 => matmul_iq1_m_r4_nolut_mt::<3>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            4 => matmul_iq1_m_r4_nolut_mt::<4>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            5 => matmul_iq1_m_r4_nolut_mt::<5>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            6 => matmul_iq1_m_r4_nolut_mt::<6>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            7 => matmul_iq1_m_r4_nolut_mt::<7>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            8 => matmul_iq1_m_r4_nolut_mt::<8>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            _ => matmul_iq1_m_r4_nolut_general(mat, nb, row_start, row_end, packed, m, out_ptr, out_stride),
        }
    }
}
