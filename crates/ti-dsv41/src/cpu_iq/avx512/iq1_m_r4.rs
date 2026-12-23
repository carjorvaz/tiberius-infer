use core::arch::x86_64::*;

use crate::cpu_iq::repack_r4::{BlockIq1MR4, BlockIq1MR4Nolut};
use crate::quants::{BlockQ8K, IQ1M_DELTA};
use super::common::{dpwssd_epi32, f16_to_f32_hw, fold512_to_256, hsum256_4x_epi32, hsum256_epi32, hsum_4x_epi32_256_to_m128, iq1m_r4_gather_pair, load_sc4_perm_idx, sc4_perm_idx_p, store_r4_m1_slice, store_r4_row_group, transpose4_ps, unpack_4x_sc4_zmm};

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

                macro_rules! eval_row {
                    ($blk:expr, $k:expr, $qp_r:expr) => {{
                        let sc_raw = _mm_loadl_epi64($blk.sc4[$k].as_ptr() as *const __m128i);
                        let sc16_b = _mm_unpacklo_epi8(
                            _mm_and_si128(sc_raw, m_lo4),
                            _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                        );
                        let sc16_w = _mm256_cvtepu8_epi16(sc16_b);
                        let sc16_z = _mm512_castsi256_si512(sc16_w);
                        let qs_p = $blk.qs[$k].as_ptr();
                        let qh_p = $blk.qh[$k].as_ptr();
                        let qp0 = $qp_r;

                        let w0 = iq1m_r4_gather_pair::<GATHER>(
                            qs_p,
                            (qh_p as *const u32).read_unaligned(),
                            qh_shuf,
                            sh_v,
                            m700,
                            add2,
                        );
                        let q0 = _mm512_loadu_si512(qp0 as *const __m512i);
                        let mut sumi0 = dpwssd_epi32(
                            zero,
                            _mm512_maddubs_epi16(w0, q0),
                            _mm512_permutexvar_epi16(sc4_perm_idx_p::<0>(), sc16_z),
                        );

                        let w1 = iq1m_r4_gather_pair::<GATHER>(
                            qs_p.add(8),
                            (qh_p.add(4) as *const u32).read_unaligned(),
                            qh_shuf,
                            sh_v,
                            m700,
                            add2,
                        );
                        let q1 = _mm512_loadu_si512(qp0.add(64) as *const __m512i);
                        let mut sumi1 = dpwssd_epi32(
                            zero,
                            _mm512_maddubs_epi16(w1, q1),
                            _mm512_permutexvar_epi16(sc4_perm_idx_p::<1>(), sc16_z),
                        );

                        let mut qs2 = qs_p;
                        let mut qh2 = qh_p;
                        let mut qp2 = qp0;
                        if !GATHER {
                            core::arch::asm!(
                                "/* {0} {1} {2} {3} {4} */",
                                in(zmm_reg) sumi0,
                                in(zmm_reg) sumi1,
                                inout(reg) qs2,
                                inout(reg) qh2,
                                inout(reg) qp2,
                                options(nomem, nostack, preserves_flags)
                            );
                        }
                        let w2 = iq1m_r4_gather_pair::<GATHER>(
                            qs2.add(16),
                            (qh2.add(8) as *const u32).read_unaligned(),
                            qh_shuf,
                            sh_v,
                            m700,
                            add2,
                        );
                        let q2 = _mm512_loadu_si512(qp2.add(128) as *const __m512i);
                        sumi0 = dpwssd_epi32(
                            sumi0,
                            _mm512_maddubs_epi16(w2, q2),
                            _mm512_permutexvar_epi16(sc4_perm_idx_p::<2>(), sc16_z),
                        );

                        let w3 = iq1m_r4_gather_pair::<GATHER>(
                            qs2.add(24),
                            (qh2.add(12) as *const u32).read_unaligned(),
                            qh_shuf,
                            sh_v,
                            m700,
                            add2,
                        );
                        let q3 = _mm512_loadu_si512(qp2.add(192) as *const __m512i);
                        sumi1 = dpwssd_epi32(
                            sumi1,
                            _mm512_maddubs_epi16(w3, q3),
                            _mm512_permutexvar_epi16(sc4_perm_idx_p::<3>(), sc16_z),
                        );

                        let az = _mm512_add_epi32(sumi0, sumi1);
                        let pr = _mm256_madd_epi16(sc16_w, bs);
                        let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
                        _mm256_sub_epi32(fold512_to_256(az), bias)
                    }};
                }

                let a0 = eval_row!(b, 0, qp);
                let b1 = &*fence_row_ptr!(a0, b as *const BlockIq1MR4);
                let qp_1 = fence_row_ptr!(a0, qp);
                let a1 = eval_row!(b1, 1, qp_1);
                let b2 = &*fence_row_ptr!(a1, b as *const BlockIq1MR4);
                let qp_2 = fence_row_ptr!(a1, qp);
                let a2 = eval_row!(b2, 2, qp_2);
                let b3 = &*fence_row_ptr!(a2, b as *const BlockIq1MR4);
                let qp_3 = fence_row_ptr!(a2, qp);
                let a3 = eval_row!(b3, 3, qp_3);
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
        let zero256 = _mm512_castsi512_si256(zero);
        let add2 = _mm512_set1_epi64(0x0202_0202_0202_0202_i64);
        let m_lo4 = _mm_set1_epi8(0x0f);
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
                    v_delta,
                );

                for k in 0..4 {
                    let mut yb_k = yb;
                    let mut b_p = b as *const BlockIq1MR4;
                    core::arch::asm!(
                        "/* {0} {1} */",
                        inout(reg) yb_k,
                        inout(reg) b_p,
                        options(nomem, nostack, preserves_flags)
                    );
                    let bk = &*b_p;
                    let sc_raw = _mm_loadl_epi64(bk.sc4[k].as_ptr() as *const __m128i);
                    let sc16_b = _mm_unpacklo_epi8(
                        _mm_and_si128(sc_raw, m_lo4),
                        _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                    );
                    let sc16_w = _mm256_cvtepu8_epi16(sc16_b);
                    let (sc0, sc1, sc2, sc3) = unpack_4x_sc4_zmm(sc16_b);
                    let qs_p = bk.qs[k].as_ptr();
                    let qh_p = bk.qh[k].as_ptr();
                    let w0 = iq1m_r4_gather_pair::<GATHER>(qs_p, (qh_p as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                    let w1 = iq1m_r4_gather_pair::<GATHER>(qs_p.add(8), (qh_p.add(4) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                    let w2 = iq1m_r4_gather_pair::<GATHER>(qs_p.add(16), (qh_p.add(8) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                    let w3 = iq1m_r4_gather_pair::<GATHER>(qs_p.add(24), (qh_p.add(12) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);

                    let eval_yt = |yt: &BlockQ8K| -> __m256i {
                        let qp = yt.qs.as_ptr();
                        let mut sumi0 = dpwssd_epi32(
                            zero,
                            _mm512_maddubs_epi16(w0, _mm512_loadu_si512(qp as *const __m512i)),
                            sc0,
                        );
                        let mut sumi1 = dpwssd_epi32(
                            zero,
                            _mm512_maddubs_epi16(w1, _mm512_loadu_si512(qp.add(64) as *const __m512i)),
                            sc1,
                        );
                        sumi0 = dpwssd_epi32(
                            sumi0,
                            _mm512_maddubs_epi16(w2, _mm512_loadu_si512(qp.add(128) as *const __m512i)),
                            sc2,
                        );
                        sumi1 = dpwssd_epi32(
                            sumi1,
                            _mm512_maddubs_epi16(w3, _mm512_loadu_si512(qp.add(192) as *const __m512i)),
                            sc3,
                        );
                        let pr = _mm256_madd_epi16(
                            sc16_w,
                            _mm256_loadu_si256(yt.bsums.as_ptr() as *const __m256i),
                        );
                        let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
                        _mm256_sub_epi32(fold512_to_256(_mm512_add_epi32(sumi0, sumi1)), bias)
                    };
                    let eval_pair_yt = |ya: &BlockQ8K, yb_t: &BlockQ8K| -> (__m256i, __m256i) {
                        let qpa = ya.qs.as_ptr();
                        let qpb = yb_t.qs.as_ptr();
                        let pa0 = _mm512_maddubs_epi16(w0, _mm512_loadu_si512(qpa as *const __m512i));
                        let pb0 = _mm512_maddubs_epi16(w0, _mm512_loadu_si512(qpb as *const __m512i));
                        let mut sa0 = dpwssd_epi32(zero, pa0, sc0);
                        let mut sb0 = dpwssd_epi32(zero, pb0, sc0);
                        let pa1 = _mm512_maddubs_epi16(
                            w1,
                            _mm512_loadu_si512(qpa.add(64) as *const __m512i),
                        );
                        let pb1 = _mm512_maddubs_epi16(
                            w1,
                            _mm512_loadu_si512(qpb.add(64) as *const __m512i),
                        );
                        let mut sa1 = dpwssd_epi32(zero, pa1, sc1);
                        let mut sb1 = dpwssd_epi32(zero, pb1, sc1);
                        let pa2 = _mm512_maddubs_epi16(
                            w2,
                            _mm512_loadu_si512(qpa.add(128) as *const __m512i),
                        );
                        let pb2 = _mm512_maddubs_epi16(
                            w2,
                            _mm512_loadu_si512(qpb.add(128) as *const __m512i),
                        );
                        sa0 = dpwssd_epi32(sa0, pa2, sc2);
                        sb0 = dpwssd_epi32(sb0, pb2, sc2);
                        let pa3 = _mm512_maddubs_epi16(
                            w3,
                            _mm512_loadu_si512(qpa.add(192) as *const __m512i),
                        );
                        let pb3 = _mm512_maddubs_epi16(
                            w3,
                            _mm512_loadu_si512(qpb.add(192) as *const __m512i),
                        );
                        sa1 = dpwssd_epi32(sa1, pa3, sc3);
                        sb1 = dpwssd_epi32(sb1, pb3, sc3);
                        let fa = fold512_to_256(_mm512_add_epi32(sa0, sa1));
                        let fb = fold512_to_256(_mm512_add_epi32(sb0, sb1));
                        let pra = _mm256_madd_epi16(
                            sc16_w,
                            _mm256_loadu_si256(ya.bsums.as_ptr() as *const __m256i),
                        );
                        let prb = _mm256_madd_epi16(
                            sc16_w,
                            _mm256_loadu_si256(yb_t.bsums.as_ptr() as *const __m256i),
                        );
                        let biasa = _mm256_add_epi32(pra, _mm256_slli_epi32(pra, 3));
                        let biasb = _mm256_add_epi32(prb, _mm256_slli_epi32(prb, 3));
                        (_mm256_sub_epi32(fa, biasa), _mm256_sub_epi32(fb, biasb))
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
                    let mut b_p = b as *const BlockIq1MR4;
                    core::arch::asm!(
                        "/* {0} {1} */",
                        inout(reg) yb_k,
                        inout(reg) b_p,
                        options(nomem, nostack, preserves_flags)
                    );
                    let bk = &*b_p;
                    let wd = f16_to_f32_hw(bk.d[k]) * IQ1M_DELTA;
                    let wd4 = _mm_set1_ps(wd);
                    let sc_raw = _mm_loadl_epi64(bk.sc4[k].as_ptr() as *const __m128i);
                    let sc16_b = _mm_unpacklo_epi8(
                        _mm_and_si128(sc_raw, m_lo4),
                        _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                    );
                    let sc16_w = _mm256_cvtepu8_epi16(sc16_b);
                    let (sc0, sc1, sc2, sc3) = unpack_4x_sc4_zmm(sc16_b);
                    let qs_p = bk.qs[k].as_ptr();
                    let qh_p = bk.qh[k].as_ptr();
                    let w0 = iq1m_r4_gather_pair::<GATHER>(qs_p, (qh_p as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                    let w1 = iq1m_r4_gather_pair::<GATHER>(qs_p.add(8), (qh_p.add(4) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                    let w2 = iq1m_r4_gather_pair::<GATHER>(qs_p.add(16), (qh_p.add(8) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                    let w3 = iq1m_r4_gather_pair::<GATHER>(qs_p.add(24), (qh_p.add(12) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);

                    let eval1 = |yt: &BlockQ8K| -> __m256i {
                        let pr = _mm256_madd_epi16(
                            sc16_w,
                            _mm256_loadu_si256(yt.bsums.as_ptr() as *const __m256i),
                        );
                        let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
                        let qp = yt.qs.as_ptr();
                        let mut sumi0 = dpwssd_epi32(
                            zero,
                            _mm512_maddubs_epi16(w0, _mm512_loadu_si512(qp as *const __m512i)),
                            sc0,
                        );
                        let mut sumi1 = dpwssd_epi32(
                            zero,
                            _mm512_maddubs_epi16(w1, _mm512_loadu_si512(qp.add(64) as *const __m512i)),
                            sc1,
                        );
                        sumi0 = dpwssd_epi32(
                            sumi0,
                            _mm512_maddubs_epi16(w2, _mm512_loadu_si512(qp.add(128) as *const __m512i)),
                            sc2,
                        );
                        sumi1 = dpwssd_epi32(
                            sumi1,
                            _mm512_maddubs_epi16(w3, _mm512_loadu_si512(qp.add(192) as *const __m512i)),
                            sc3,
                        );
                        _mm256_sub_epi32(fold512_to_256(_mm512_add_epi32(sumi0, sumi1)), bias)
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
        let (sc_idx0, sc_idx1, sc_idx2, sc_idx3) = load_sc4_perm_idx();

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

                let eval_k = |blk: &BlockIq1MR4Nolut, k: usize| -> __m256i {
                    let sc_raw = _mm_loadl_epi64(blk.sc4[k].as_ptr() as *const __m128i);
                    let sc16_b = _mm_unpacklo_epi8(
                        _mm_and_si128(sc_raw, m_lo4),
                        _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                    );
                    let sc16_w = _mm256_cvtepu8_epi16(sc16_b);
                    let sc16_z = _mm512_castsi256_si512(sc16_w);
                    let pr = _mm256_madd_epi16(sc16_w, bs);
                    let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));

                    let q_all = _mm512_loadu_si512(blk.q2[k].as_ptr() as *const __m512i);
                    let pd = blk.pos_delta[k];

                    let w0_b = _mm512_and_si512(_mm512_slli_epi16(q_all, 3), m_18);
                    let w0 = _mm512_mask_or_epi64(w0_b, pd[0], w0_b, add2);
                    let mut sumi0 = dpwssd_epi32(
                        zero,
                        _mm512_maddubs_epi16(w0, q0),
                        _mm512_permutexvar_epi16(sc_idx0, sc16_z),
                    );

                    let w1_b = _mm512_and_si512(_mm512_slli_epi16(q_all, 1), m_18);
                    let w1 = _mm512_mask_or_epi64(w1_b, pd[1], w1_b, add2);
                    let mut sumi1 = dpwssd_epi32(
                        zero,
                        _mm512_maddubs_epi16(w1, q1),
                        _mm512_permutexvar_epi16(sc_idx1, sc16_z),
                    );

                    let w2_b = _mm512_and_si512(_mm512_srli_epi16(q_all, 1), m_18);
                    let w2 = _mm512_mask_or_epi64(w2_b, pd[2], w2_b, add2);
                    sumi0 = dpwssd_epi32(
                        sumi0,
                        _mm512_maddubs_epi16(w2, q2),
                        _mm512_permutexvar_epi16(sc_idx2, sc16_z),
                    );

                    let w3_b = _mm512_and_si512(_mm512_srli_epi16(q_all, 3), m_18);
                    let w3 = _mm512_mask_or_epi64(w3_b, pd[3], w3_b, add2);
                    sumi1 = dpwssd_epi32(
                        sumi1,
                        _mm512_maddubs_epi16(w3, q3),
                        _mm512_permutexvar_epi16(sc_idx3, sc16_z),
                    );

                    _mm256_sub_epi32(fold512_to_256(_mm512_add_epi32(sumi0, sumi1)), bias)
                };
                let a0 = eval_k(b, 0);
                let b1 = &*fence_row_ptr!(a0, b as *const BlockIq1MR4Nolut);
                let a1 = eval_k(b1, 1);
                let b2 = &*fence_row_ptr!(a1, b as *const BlockIq1MR4Nolut);
                let a2 = eval_k(b2, 2);
                let b3 = &*fence_row_ptr!(a2, b as *const BlockIq1MR4Nolut);
                let a3 = eval_k(b3, 3);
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
        let zero256 = _mm512_castsi512_si256(zero);
        let m_18 = _mm512_set1_epi8(0x18);
        let add2 = _mm512_set1_epi64(0x0202_0202_0202_0202_i64);
        let m_lo4 = _mm_set1_epi8(0x0f);
        let v_delta = _mm_set1_ps(IQ1M_DELTA);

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
                    v_delta,
                );

                for k in 0..4 {
                    let mut yb_k = yb;
                    let mut b_p = b as *const BlockIq1MR4Nolut;
                    if M >= 3 {
                        core::arch::asm!(
                            "/* {0} {1} */",
                            inout(reg) yb_k,
                            inout(reg) b_p,
                            options(nomem, nostack, preserves_flags)
                        );
                    }
                    let bk = &*b_p;
                    let sc_raw = _mm_loadl_epi64(bk.sc4[k].as_ptr() as *const __m128i);
                    let sc16_b = _mm_unpacklo_epi8(
                        _mm_and_si128(sc_raw, m_lo4),
                        _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                    );
                    let sc16_w = _mm256_cvtepu8_epi16(sc16_b);
                    let (sc0, sc1, sc2, sc3) = unpack_4x_sc4_zmm(sc16_b);

                    let q_all = _mm512_loadu_si512(bk.q2[k].as_ptr() as *const __m512i);
                    let pd = bk.pos_delta[k];
                    let w0_b = _mm512_and_si512(_mm512_slli_epi16(q_all, 3), m_18);
                    let w0 = _mm512_mask_or_epi64(w0_b, pd[0], w0_b, add2);
                    let w1_b = _mm512_and_si512(_mm512_slli_epi16(q_all, 1), m_18);
                    let w1 = _mm512_mask_or_epi64(w1_b, pd[1], w1_b, add2);
                    let w2_b = _mm512_and_si512(_mm512_srli_epi16(q_all, 1), m_18);
                    let w2 = _mm512_mask_or_epi64(w2_b, pd[2], w2_b, add2);
                    let w3_b = _mm512_and_si512(_mm512_srli_epi16(q_all, 3), m_18);
                    let w3 = _mm512_mask_or_epi64(w3_b, pd[3], w3_b, add2);

                    let eval_yt = |yt: &BlockQ8K| -> __m256i {
                        let qp = yt.qs.as_ptr();
                        let mut sumi0 = dpwssd_epi32(
                            zero,
                            _mm512_maddubs_epi16(w0, _mm512_loadu_si512(qp as *const __m512i)),
                            sc0,
                        );
                        let mut sumi1 = dpwssd_epi32(
                            zero,
                            _mm512_maddubs_epi16(w1, _mm512_loadu_si512(qp.add(64) as *const __m512i)),
                            sc1,
                        );
                        sumi0 = dpwssd_epi32(
                            sumi0,
                            _mm512_maddubs_epi16(w2, _mm512_loadu_si512(qp.add(128) as *const __m512i)),
                            sc2,
                        );
                        sumi1 = dpwssd_epi32(
                            sumi1,
                            _mm512_maddubs_epi16(w3, _mm512_loadu_si512(qp.add(192) as *const __m512i)),
                            sc3,
                        );
                        let pr = _mm256_madd_epi16(
                            sc16_w,
                            _mm256_loadu_si256(yt.bsums.as_ptr() as *const __m256i),
                        );
                        let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
                        _mm256_sub_epi32(fold512_to_256(_mm512_add_epi32(sumi0, sumi1)), bias)
                    };
                    let eval_pair_yt = |ya: &BlockQ8K, yb_t: &BlockQ8K| -> (__m256i, __m256i) {
                        let qpa = ya.qs.as_ptr();
                        let qpb = yb_t.qs.as_ptr();
                        let pa0 = _mm512_maddubs_epi16(w0, _mm512_loadu_si512(qpa as *const __m512i));
                        let pb0 = _mm512_maddubs_epi16(w0, _mm512_loadu_si512(qpb as *const __m512i));
                        let mut sa0 = dpwssd_epi32(zero, pa0, sc0);
                        let mut sb0 = dpwssd_epi32(zero, pb0, sc0);
                        let pa1 = _mm512_maddubs_epi16(
                            w1,
                            _mm512_loadu_si512(qpa.add(64) as *const __m512i),
                        );
                        let pb1 = _mm512_maddubs_epi16(
                            w1,
                            _mm512_loadu_si512(qpb.add(64) as *const __m512i),
                        );
                        let mut sa1 = dpwssd_epi32(zero, pa1, sc1);
                        let mut sb1 = dpwssd_epi32(zero, pb1, sc1);
                        let pa2 = _mm512_maddubs_epi16(
                            w2,
                            _mm512_loadu_si512(qpa.add(128) as *const __m512i),
                        );
                        let pb2 = _mm512_maddubs_epi16(
                            w2,
                            _mm512_loadu_si512(qpb.add(128) as *const __m512i),
                        );
                        sa0 = dpwssd_epi32(sa0, pa2, sc2);
                        sb0 = dpwssd_epi32(sb0, pb2, sc2);
                        let pa3 = _mm512_maddubs_epi16(
                            w3,
                            _mm512_loadu_si512(qpa.add(192) as *const __m512i),
                        );
                        let pb3 = _mm512_maddubs_epi16(
                            w3,
                            _mm512_loadu_si512(qpb.add(192) as *const __m512i),
                        );
                        sa1 = dpwssd_epi32(sa1, pa3, sc3);
                        sb1 = dpwssd_epi32(sb1, pb3, sc3);
                        let fa = fold512_to_256(_mm512_add_epi32(sa0, sa1));
                        let fb = fold512_to_256(_mm512_add_epi32(sb0, sb1));
                        let pra = _mm256_madd_epi16(
                            sc16_w,
                            _mm256_loadu_si256(ya.bsums.as_ptr() as *const __m256i),
                        );
                        let prb = _mm256_madd_epi16(
                            sc16_w,
                            _mm256_loadu_si256(yb_t.bsums.as_ptr() as *const __m256i),
                        );
                        let biasa = _mm256_add_epi32(pra, _mm256_slli_epi32(pra, 3));
                        let biasb = _mm256_add_epi32(prb, _mm256_slli_epi32(prb, 3));
                        (_mm256_sub_epi32(fa, biasa), _mm256_sub_epi32(fb, biasb))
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
                    let mut b_p = b as *const BlockIq1MR4Nolut;
                    core::arch::asm!(
                        "/* {0} {1} */",
                        inout(reg) yb_k,
                        inout(reg) b_p,
                        options(nomem, nostack, preserves_flags)
                    );
                    let bk = &*b_p;
                    let wd = f16_to_f32_hw(bk.d[k]) * IQ1M_DELTA;
                    let wd4 = _mm_set1_ps(wd);
                    let sc_raw = _mm_loadl_epi64(bk.sc4[k].as_ptr() as *const __m128i);
                    let sc16_b = _mm_unpacklo_epi8(
                        _mm_and_si128(sc_raw, m_lo4),
                        _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                    );
                    let sc16_w = _mm256_cvtepu8_epi16(sc16_b);
                    let (sc0, sc1, sc2, sc3) = unpack_4x_sc4_zmm(sc16_b);

                    let q_all = _mm512_loadu_si512(bk.q2[k].as_ptr() as *const __m512i);
                    let pd = bk.pos_delta[k];
                    let w0_b = _mm512_and_si512(_mm512_slli_epi16(q_all, 3), m_18);
                    let w0 = _mm512_mask_or_epi64(w0_b, pd[0], w0_b, add2);
                    let w1_b = _mm512_and_si512(_mm512_slli_epi16(q_all, 1), m_18);
                    let w1 = _mm512_mask_or_epi64(w1_b, pd[1], w1_b, add2);
                    let w2_b = _mm512_and_si512(_mm512_srli_epi16(q_all, 1), m_18);
                    let w2 = _mm512_mask_or_epi64(w2_b, pd[2], w2_b, add2);
                    let w3_b = _mm512_and_si512(_mm512_srli_epi16(q_all, 3), m_18);
                    let w3 = _mm512_mask_or_epi64(w3_b, pd[3], w3_b, add2);

                    let eval1 = |yt: &BlockQ8K| -> __m256i {
                        let pr = _mm256_madd_epi16(
                            sc16_w,
                            _mm256_loadu_si256(yt.bsums.as_ptr() as *const __m256i),
                        );
                        let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
                        let qp = yt.qs.as_ptr();
                        let mut sumi0 = dpwssd_epi32(
                            zero,
                            _mm512_maddubs_epi16(w0, _mm512_loadu_si512(qp as *const __m512i)),
                            sc0,
                        );
                        let mut sumi1 = dpwssd_epi32(
                            zero,
                            _mm512_maddubs_epi16(w1, _mm512_loadu_si512(qp.add(64) as *const __m512i)),
                            sc1,
                        );
                        sumi0 = dpwssd_epi32(
                            sumi0,
                            _mm512_maddubs_epi16(w2, _mm512_loadu_si512(qp.add(128) as *const __m512i)),
                            sc2,
                        );
                        sumi1 = dpwssd_epi32(
                            sumi1,
                            _mm512_maddubs_epi16(w3, _mm512_loadu_si512(qp.add(192) as *const __m512i)),
                            sc3,
                        );
                        _mm256_sub_epi32(fold512_to_256(_mm512_add_epi32(sumi0, sumi1)), bias)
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
