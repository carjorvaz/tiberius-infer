use core::arch::asm;
use core::arch::x86_64::*;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::quants::{BlockQ8K, BlockQ8_1, IQ1M_DELTA, QK8_1};
use crate::repack_r4::{
    BlockIq1MR4, BlockIq2SR4, BlockIq2XsR4, BlockIq2XxsR4, BlockIq3SR4, BlockIq3XxsR4,
    BlockIq4NlR4, BlockIq4XsR4, BlockQ20R4,
};
use crate::tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KVALUES_IQ4NL_ABS,
};

const KVALUES_IQ4NL_P128: [u8; 16] = [
    1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241,
];

#[inline]
#[target_feature(enable = "bmi2")]
fn ksigns8(v: u64) -> u64 {
    let b = _pdep_u64(v, 0x7f7f_7f7f_7f7f_7f7f);
    let mut p = b ^ (b >> 4);
    p ^= p >> 2;
    p ^= p >> 1;
    b | ((p & 0x0101_0101_0101_0101) << 7)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn sc4_u8_shuf_mask() -> __m512i {
    const M: [u8; 64] = [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
        3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    ];
    // SAFETY: M is a 64-byte static array matching the 512-bit unaligned load width.
    unsafe { _mm512_loadu_si512(M.as_ptr() as *const __m512i) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn pack_sc4_u8(s0: u8, s1: u8, s2: u8, s3: u8, shuf: __m512i) -> __m512i {
    let packed =
        (s0 as u32) | ((s1 as u32) << 8) | ((s2 as u32) << 16) | ((s3 as u32) << 24);
    _mm512_shuffle_epi8(_mm512_set1_epi32(packed as i32), shuf)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI support, n_embd % 64 == 0, and valid slice/logits_out bounds.
pub unsafe fn router_q4_dot_q8_1_range_vnni(
    rq: &[u8],
    rs: &[f32],
    x_q8: &[BlockQ8_1],
    n_embd: usize,
    n_expert: usize,
    n_tok: usize,
    e0: usize,
    e1: usize,
    logits_out: *mut f32,
    stop: &AtomicBool,
) {
    let nb = n_embd / QK8_1;
    let nb_pair = nb / 2;
    let row_bytes = n_embd / 2;
    let zero = _mm512_setzero_si512();
    let mask0f = _mm_set1_epi8(0x0f);
    let rq_ptr = rq.as_ptr();
    let rs_ptr = rs.as_ptr();
    let xq_ptr = x_q8.as_ptr();
    let mut t0 = 0usize;
    // SAFETY: Caller guarantees rq/rs/x_q8/logits_out dimensions cover [e0..e1) x n_tok with n_embd % 64 == 0.
    unsafe {
        while t0 < n_tok {
            let m = (n_tok - t0).min(8);
            for e in e0..e1 {
                if stop.load(Ordering::Relaxed) {
                    return;
                }
                let r_q = rq_ptr.add(e * row_bytes);
                let r_s = rs_ptr.add(e * nb);
                let mut acc = [_mm256_setzero_ps(); 8];
                let mut corr = [0.0f32; 8];
                for bp in 0..nb_pair {
                    let w_u8 = unpack64_iq4_nibbles(r_q.add(bp * 32), r_q.add(bp * 32 + 16), mask0f);
                    let sw0 = *r_s.add(bp * 2);
                    let sw1 = *r_s.add(bp * 2 + 1);
                    for lt in 0..m {
                        let y0 = &*xq_ptr.add((t0 + lt) * nb + bp * 2);
                        let y1 = &*xq_ptr.add((t0 + lt) * nb + bp * 2 + 1);
                        let lo = _mm256_loadu_si256(y0.qs.as_ptr() as *const __m256i);
                        let hi = _mm256_loadu_si256(y1.qs.as_ptr() as *const __m256i);
                        let q64 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
                        let dp = dpbusd_epi32(zero, w_u8, q64);
                        let d_lo = _mm512_castsi512_si256(dp);
                        let d_hi = _mm512_extracti64x4_epi64::<1>(dp);
                        acc[lt] = _mm256_fmadd_ps(
                            _mm256_set1_ps(sw0 * y0.d),
                            _mm256_cvtepi32_ps(d_lo),
                            acc[lt],
                        );
                        acc[lt] = _mm256_fmadd_ps(
                            _mm256_set1_ps(sw1 * y1.d),
                            _mm256_cvtepi32_ps(d_hi),
                            acc[lt],
                        );
                        corr[lt] += sw0 * y0.hx + sw1 * y1.hx;
                    }
                }
                for lt in 0..m {
                    *logits_out.add((t0 + lt) * n_expert + e) =
                        hsum_ps_256(acc[lt]) - 8.0 * corr[lt];
                }
            }
            t0 += m;
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512vnni")]
// SAFETY: Caller must verify AVX-512F and AVX-512 VNNI support before executing vpdpbusd.
unsafe fn dpbusd_epi32(mut acc: __m512i, u8_w: __m512i, i8_x: __m512i) -> __m512i {
    // SAFETY: Caller guarantees AVX-512F and AVX-512 VNNI support for vpdpbusd.
    unsafe {
        asm!(
            "vpdpbusd {acc}, {a}, {b}",
            acc = inout(zmm_reg) acc,
            a = in(zmm_reg) u8_w,
            b = in(zmm_reg) i8_x,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
    acc
}

#[inline]
#[target_feature(enable = "avx512f,avx512vnni")]
// SAFETY: Caller must verify AVX-512F and AVX-512 VNNI support before executing vpdpwssd.
unsafe fn dpwssd_epi32(mut acc: __m512i, p16: __m512i, sc16: __m512i) -> __m512i {
    // SAFETY: Caller guarantees AVX-512F and AVX-512 VNNI support for vpdpwssd.
    unsafe {
        asm!(
            "vpdpwssd {acc}, {a}, {b}",
            acc = inout(zmm_reg) acc,
            a = in(zmm_reg) p16,
            b = in(zmm_reg) sc16,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
    acc
}

#[inline]
#[target_feature(enable = "avx,f16c")]
fn cvt_f16x4_m128(d: &[u16; 4]) -> __m128 {
    // SAFETY: d is a 4-element u16 array covering 8 readable bytes.
    let raw = unsafe { core::ptr::read_unaligned(d.as_ptr() as *const i64) };
    _mm_cvtph_ps(_mm_cvtsi64_si128(raw))
}

#[inline]
#[target_feature(enable = "avx,f16c")]
fn cvt_f16x4_f32(d: &[u16; 4]) -> [f32; 4] {
    let vf = cvt_f16x4_m128(d);
    let mut out = [0.0f32; 4];
    // SAFETY: out has 4 f32 elements covering 16 writable bytes.
    unsafe { _mm_storeu_ps(out.as_mut_ptr(), vf) };
    out
}

#[inline]
#[target_feature(enable = "avx,f16c")]
fn cvt_f16_scalar(h: u16) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)))
}

#[inline]
#[target_feature(enable = "sse")]
// SAFETY: Caller must verify SSE support and keep ptr + BYTES within an allocation.
unsafe fn prefetch_blk<const BYTES: usize>(ptr: *const u8) {
    let mut off = 0usize;
    // SAFETY: Caller guarantees ptr..ptr+BYTES lies within an allocation and SSE is enabled.
    unsafe {
        while off < BYTES {
            _mm_prefetch(ptr.add(off) as *const i8, _MM_HINT_T1);
            off += 64;
        }
    }
}

#[inline]
#[target_feature(enable = "avx")]
fn hsum_ps_256(v: __m256) -> f32 {
    let s128 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let s64 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
    let s32 = _mm_add_ss(s64, _mm_shuffle_ps::<1>(s64, s64));
    _mm_cvtss_f32(s32)
}

#[inline]
#[target_feature(enable = "sse2")]
fn hsum_epi32_128(v: __m128i) -> i32 {
    let a = _mm_add_epi32(v, _mm_shuffle_epi32::<0x4e>(v));
    let b = _mm_add_epi32(a, _mm_shuffle_epi32::<0xb1>(a));
    _mm_cvtsi128_si32(b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn hsum_epi32_256(v: __m256i) -> i32 {
    let s128 = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    hsum_epi32_128(s128)
}

#[inline]
#[target_feature(enable = "avx512f,avx2")]
fn hsum_epi32_512(v: __m512i) -> i32 {
    let s256 = _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v));
    hsum_epi32_256(s256)
}

#[inline]
#[target_feature(enable = "avx512f,avx512vl,avx2,ssse3")]
fn hsum_2x_epi32_to_m128(s0: __m512i, s1: __m512i) -> __m128i {
    let a0 = _mm256_add_epi32(_mm512_castsi512_si256(s0), _mm512_extracti64x4_epi64::<1>(s0));
    let a1 = _mm256_add_epi32(_mm512_castsi512_si256(s1), _mm512_extracti64x4_epi64::<1>(s1));
    let b0 = _mm_add_epi32(_mm256_castsi256_si128(a0), _mm256_extracti128_si256::<1>(a0));
    let b1 = _mm_add_epi32(_mm256_castsi256_si128(a1), _mm256_extracti128_si256::<1>(a1));
    let c01 = _mm_hadd_epi32(b0, b1);
    _mm_hadd_epi32(c01, _mm_setzero_si128())
}

#[inline]
#[target_feature(enable = "avx512f,avx512vl,avx2,ssse3")]
fn hsum_4x_epi32_128_to_m128(
    a0: __m128i,
    a1: __m128i,
    a2: __m128i,
    a3: __m128i,
) -> __m128i {
    let c01 = _mm_hadd_epi32(a0, a1);
    let c23 = _mm_hadd_epi32(a2, a3);
    _mm_hadd_epi32(c01, c23)
}

#[inline]
#[target_feature(enable = "avx512f,avx512vl,avx2,ssse3")]
fn hsum_4x_epi32_256_to_m128(
    v0: __m256i,
    v1: __m256i,
    v2: __m256i,
    v3: __m256i,
) -> __m128i {
    let b0 = _mm_add_epi32(_mm256_castsi256_si128(v0), _mm256_extracti128_si256::<1>(v0));
    let b1 = _mm_add_epi32(_mm256_castsi256_si128(v1), _mm256_extracti128_si256::<1>(v1));
    let b2 = _mm_add_epi32(_mm256_castsi256_si128(v2), _mm256_extracti128_si256::<1>(v2));
    let b3 = _mm_add_epi32(_mm256_castsi256_si128(v3), _mm256_extracti128_si256::<1>(v3));
    hsum_4x_epi32_128_to_m128(b0, b1, b2, b3)
}

#[inline]
#[target_feature(enable = "avx512f,avx512vl,avx2,ssse3")]
fn hsum_4x_epi32_to_m128(
    s0: __m512i,
    s1: __m512i,
    s2: __m512i,
    s3: __m512i,
) -> __m128i {
    let a0 = _mm256_add_epi32(_mm512_castsi512_si256(s0), _mm512_extracti64x4_epi64::<1>(s0));
    let a1 = _mm256_add_epi32(_mm512_castsi512_si256(s1), _mm512_extracti64x4_epi64::<1>(s1));
    let a2 = _mm256_add_epi32(_mm512_castsi512_si256(s2), _mm512_extracti64x4_epi64::<1>(s2));
    let a3 = _mm256_add_epi32(_mm512_castsi512_si256(s3), _mm512_extracti64x4_epi64::<1>(s3));
    let b0 = _mm_add_epi32(_mm256_castsi256_si128(a0), _mm256_extracti128_si256::<1>(a0));
    let b1 = _mm_add_epi32(_mm256_castsi256_si128(a1), _mm256_extracti128_si256::<1>(a1));
    let b2 = _mm_add_epi32(_mm256_castsi256_si128(a2), _mm256_extracti128_si256::<1>(a2));
    let b3 = _mm_add_epi32(_mm256_castsi256_si128(a3), _mm256_extracti128_si256::<1>(a3));
    let c01 = _mm_hadd_epi32(b0, b1);
    let c23 = _mm_hadd_epi32(b2, b3);
    _mm_hadd_epi32(c01, c23)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn sc4_perm_idx() -> __m512i {
    _mm512_set_epi16(
        3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0,
        0, 0, 0,
    )
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn pack_sc2_i16(s0: i16, s1: i16) -> __m512i {
    _mm512_mask_set1_epi16(_mm512_set1_epi16(s0), 0xffff_0000, s1)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn pack_sc4_i16(s0: i16, s1: i16, s2: i16, s3: i16, sc_idx: __m512i) -> __m512i {
    let packed = (s0 as u16 as u64)
        | ((s1 as u16 as u64) << 16)
        | ((s2 as u16 as u64) << 32)
        | ((s3 as u16 as u64) << 48);
    _mm512_permutexvar_epi16(sc_idx, _mm512_set1_epi64(packed as i64))
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
// SAFETY: Caller must verify AVX-512F/BW/VL support and that qs0 and qs1 each point to 16 readable bytes.
unsafe fn unpack64_iq4_nibbles(qs0: *const u8, qs1: *const u8, mask0f: __m128i) -> __m512i {
    // SAFETY: Caller guarantees qs0 and qs1 each point to 16 readable bytes.
    let (q0, q1) = unsafe {
        (
            _mm_loadu_si128(qs0 as *const __m128i),
            _mm_loadu_si128(qs1 as *const __m128i),
        )
    };
    let lo0 = _mm_and_si128(q0, mask0f);
    let hi0 = _mm_and_si128(_mm_srli_epi16(q0, 4), mask0f);
    let lo1 = _mm_and_si128(q1, mask0f);
    let hi1 = _mm_and_si128(_mm_srli_epi16(q1, 4), mask0f);
    let z0 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo0), hi0);
    let z1 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo1), hi1);
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(z0), z1)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
// SAFETY: Caller must verify AVX-512F/BW/VL support and that qs points to 16 readable bytes.
unsafe fn unpack64_q2_0(
    qs: *const u8,
    idx_lo: __m512i,
    idx_hi: __m512i,
    sh: __m512i,
    m3: __m512i,
) -> __m512i {
    // SAFETY: Caller guarantees qs points to 16 readable bytes.
    let packed = unsafe { _mm_loadu_si128(qs as *const __m128i) };
    let q = _mm512_cvtepu16_epi64(packed);
    let lo32 = _mm512_cvtepi16_epi8(_mm512_and_si512(
        _mm512_srlv_epi16(_mm512_permutexvar_epi16(idx_lo, q), sh),
        m3,
    ));
    let hi32 = _mm512_cvtepi16_epi8(_mm512_and_si512(
        _mm512_srlv_epi16(_mm512_permutexvar_epi16(idx_hi, q), sh),
        m3,
    ));
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo32), hi32)
}

#[target_feature(enable = "avx512f,avx512dq,fma")]
// SAFETY: Caller must verify AVX-512F/DQ/FMA support and that gate.len() == up.len().
pub unsafe fn swiglu_inplace_avx512(gate: &mut [f32], up: &[f32]) {
    let n = gate.len();
    let gp = gate.as_mut_ptr();
    let up_p = up.as_ptr();
    let zero = _mm512_setzero_ps();
    let one = _mm512_set1_ps(1.0f32);
    let neg_zero = _mm512_set1_ps(-0.0f32);
    let log2e = _mm512_set1_ps(1.4426950408889634f32);
    let ln2_hi = _mm512_set1_ps(0.693359375f32);
    let ln2_lo = _mm512_set1_ps(-2.12194440e-4f32);
    let c2 = _mm512_set1_ps(0.5f32);
    let c3 = _mm512_set1_ps(0.16666667f32);
    let c4 = _mm512_set1_ps(0.041666668f32);
    let c5 = _mm512_set1_ps(0.008333334f32);
    let c6 = _mm512_set1_ps(0.0013888889f32);
    let lo_clamp = _mm512_set1_ps(-88.0f32);
    let hi_clamp = _mm512_set1_ps(88.0f32);

    let mut i = 0usize;
    // SAFETY: Caller guarantees gate.len() == up.len() == n so all offsets < n are in bounds.
    unsafe {
        while i + 16 <= n {
            let x = _mm512_loadu_ps(gp.add(i));
            let u = _mm512_loadu_ps(up_p.add(i));
            let nx = _mm512_xor_ps(x, neg_zero);
            let z = _mm512_min_ps(_mm512_max_ps(nx, lo_clamp), hi_clamp);
            let k = _mm512_roundscale_ps::<0x08>(_mm512_mul_ps(z, log2e));
            let r = _mm512_fnmadd_ps(k, ln2_lo, _mm512_fnmadd_ps(k, ln2_hi, z));
            let mut p = _mm512_fmadd_ps(c6, r, c5);
            p = _mm512_fmadd_ps(p, r, c4);
            p = _mm512_fmadd_ps(p, r, c3);
            p = _mm512_fmadd_ps(p, r, c2);
            p = _mm512_fmadd_ps(p, r, one);
            p = _mm512_fmadd_ps(p, r, one);
            let exp_nx = _mm512_scalef_ps(p, k);
            let denom = _mm512_add_ps(one, exp_nx);
            let xu = _mm512_mul_ps(x, u);
            let mut y = _mm512_div_ps(xu, denom);
            let tiny_m = _mm512_cmp_ps_mask(x, lo_clamp, _CMP_LT_OQ);
            y = _mm512_mask_blend_ps(tiny_m, y, zero);
            let big_m = _mm512_cmp_ps_mask(x, hi_clamp, _CMP_GT_OQ);
            y = _mm512_mask_blend_ps(big_m, y, xu);
            _mm512_storeu_ps(gp.add(i), y);
            i += 16;
        }
        while i < n {
            let gv = *gp.add(i);
            *gp.add(i) = (gv / (1.0f32 + (-gv).exp())) * *up_p.add(i);
            i += 1;
        }
    }
}

#[target_feature(enable = "avx512f")]
// SAFETY: Caller must verify AVX-512F support and that dst.len() == src.len().
pub unsafe fn scale_copy_f32_avx512(dst: &mut [f32], src: &[f32], scale: f32) {
    let n = dst.len();
    let vs = _mm512_set1_ps(scale);
    let mut i = 0usize;
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    // SAFETY: Caller guarantees dst.len() == src.len() == n so all offsets < n are in bounds.
    unsafe {
        while i + 16 <= n {
            _mm512_storeu_ps(dp.add(i), _mm512_mul_ps(_mm512_loadu_ps(sp.add(i)), vs));
            i += 16;
        }
        while i < n {
            *dp.add(i) = *sp.add(i) * scale;
            i += 1;
        }
    }
}

#[target_feature(enable = "avx512f")]
// SAFETY: Caller must verify AVX-512F support before invoking.
pub unsafe fn scale_inplace_f32_avx512(dst: &mut [f32], scale: f32) {
    let n = dst.len();
    let vs = _mm512_set1_ps(scale);
    let mut i = 0usize;
    let dp = dst.as_mut_ptr();
    // SAFETY: All offsets < n = dst.len() lie inside dst.
    unsafe {
        while i + 16 <= n {
            _mm512_storeu_ps(dp.add(i), _mm512_mul_ps(_mm512_loadu_ps(dp.add(i)), vs));
            i += 16;
        }
        while i < n {
            *dp.add(i) *= scale;
            i += 1;
        }
    }
}

#[target_feature(enable = "avx512f")]
// SAFETY: Caller must verify AVX-512F support and that dst.len() == src.len().
pub unsafe fn fmadd_scaled_f32_avx512(dst: &mut [f32], src: &[f32], scale: f32) {
    let n = dst.len();
    let vs = _mm512_set1_ps(scale);
    let mut i = 0usize;
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    // SAFETY: Caller guarantees dst.len() == src.len() == n so all offsets < n are in bounds.
    unsafe {
        while i + 16 <= n {
            let vd = _mm512_loadu_ps(dp.add(i));
            let vsrc = _mm512_loadu_ps(sp.add(i));
            _mm512_storeu_ps(dp.add(i), _mm512_fmadd_ps(vsrc, vs, vd));
            i += 16;
        }
        while i < n {
            let d = dp.add(i);
            *d = (*sp.add(i)).mul_add(scale, *d);
            i += 1;
        }
    }
}

macro_rules! fence_row_ptr {
    (@128 $prev:expr, $ptr:expr) => {{
        let mut p = $ptr;
        core::arch::asm!(
            "/* {0} {1} */",
            in(zmm_reg) _mm512_castps128_ps512($prev),
            inout(reg) p,
            options(nomem, nostack, preserves_flags),
        );
        p
    }};
    (@128 $prev:expr, $ptr:expr, $qp:expr) => {{
        let mut p = $ptr;
        let mut q = $qp;
        core::arch::asm!(
            "/* {0} {1} {2} */",
            in(zmm_reg) _mm512_castps128_ps512($prev),
            inout(reg) p,
            inout(reg) q,
            options(nomem, nostack, preserves_flags),
        );
        (p, q)
    }};
    ($prev:expr, $ptr:expr) => {{
        let mut p = $ptr;
        core::arch::asm!(
            "/* {0} {1} */",
            in(zmm_reg) _mm512_castps256_ps512($prev),
            inout(reg) p,
            options(nomem, nostack, preserves_flags),
        );
        p
    }};
    ($prev:expr, $ptr:expr, $qp:expr) => {{
        let mut p = $ptr;
        let mut q = $qp;
        core::arch::asm!(
            "/* {0} {1} {2} */",
            in(zmm_reg) _mm512_castps256_ps512($prev),
            inout(reg) p,
            inout(reg) q,
            options(nomem, nostack, preserves_flags),
        );
        (p, q)
    }};
}

macro_rules! dispatch_q8k_p2_gather {
    ($fn_name:ident, $blk:ty, $m1:ident, $m2:ident, $m3:ident, $m4:ident, $m6:ident, $m8:ident) => {
        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,bmi2,ssse3,fma,f16c")]
        // SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/BMI2/F16C support and valid r4/y_packed/out pointer bounds.
        pub unsafe fn $fn_name(
            r4: *const $blk,
            nb: usize,
            r0: usize,
            r1: usize,
            y_packed: *const BlockQ8K,
            m: usize,
            out: *mut f32,
            out_stride: usize,
        ) {
            if crate::cpu_iq::use_cpu_gather() {
                dispatch_q8k_p2_gather!(@inner true, r4, nb, r0, r1, y_packed, m, out, out_stride, $m1, $m2, $m3, $m4, $m6, $m8);
            } else {
                dispatch_q8k_p2_gather!(@inner false, r4, nb, r0, r1, y_packed, m, out, out_stride, $m1, $m2, $m3, $m4, $m6, $m8);
            }
        }
    };
    (@inner $g:expr, $r4:expr, $nb:expr, $r0:expr, $r1:expr, $yp:expr, $m:expr, $out:expr, $ost:expr, $m1:ident, $m2:ident, $m3:ident, $m4:ident, $m6:ident, $m8:ident) => {
        // SAFETY: Caller verified AVX-512 VNNI/BMI2/F16C support and valid r4/y_packed/out pointer bounds.
        unsafe {
            match $m {
                1 => $m1::<$g>($r4, $nb, $r0, $r1, $yp, $out, $ost),
                2 => $m2::<$g>($r4, $nb, $r0, $r1, $yp, $out, $ost),
                3 => $m3::<$g>($r4, $nb, $r0, $r1, $yp, $out, $ost),
                4 => $m4::<$g>($r4, $nb, $r0, $r1, $yp, $out, $ost),
                6 => $m6::<$g>($r4, $nb, $r0, $r1, $yp, $out, $ost),
                8 => $m8::<$g>($r4, $nb, $r0, $r1, $yp, $out, $ost),
                _ => {
                    let mut rb = $r0;
                    while rb < $r1 {
                        let re = (rb + 64).min($r1);
                        let mut to = 0usize;
                        while to < $m {
                            let rem = $m - to;
                            let yp = $yp.add(to * $nb);
                            let op = $out.add(to * $ost + (rb - $r0));
                            if rem >= 8 {
                                $m8::<$g>($r4, $nb, rb, re, yp, op, $ost);
                                to += 8;
                            } else if rem == 6 {
                                $m6::<$g>($r4, $nb, rb, re, yp, op, $ost);
                                to += 6;
                            } else if rem >= 4 {
                                $m4::<$g>($r4, $nb, rb, re, yp, op, $ost);
                                to += 4;
                            } else if rem == 3 {
                                $m3::<$g>($r4, $nb, rb, re, yp, op, $ost);
                                to += 3;
                            } else if rem >= 2 {
                                $m2::<$g>($r4, $nb, rb, re, yp, op, $ost);
                                to += 2;
                            } else {
                                $m1::<$g>($r4, $nb, rb, re, yp, op, $ost);
                                to += 1;
                            }
                        }
                        rb = re;
                    }
                }
            }
        }
    };
}

macro_rules! dispatch_q8k_p2 {
    ($fn_name:ident, $blk:ty, $m1:ident, $m2:ident, $m3:ident, $m4:ident, $m6:ident, $m8:ident) => {
        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
        // SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/F16C support and valid r4/y_packed/out pointer bounds.
        pub unsafe fn $fn_name(
            r4: *const $blk,
            nb: usize,
            r0: usize,
            r1: usize,
            y_packed: *const BlockQ8K,
            m: usize,
            out: *mut f32,
            out_stride: usize,
        ) {
            // SAFETY: Caller verified AVX-512 VNNI/F16C support and valid r4/y_packed/out pointer bounds.
            unsafe {
                match m {
                    1 => $m1(r4, nb, r0, r1, y_packed, out, out_stride),
                    2 => $m2(r4, nb, r0, r1, y_packed, out, out_stride),
                    3 => $m3(r4, nb, r0, r1, y_packed, out, out_stride),
                    4 => $m4(r4, nb, r0, r1, y_packed, out, out_stride),
                    6 => $m6(r4, nb, r0, r1, y_packed, out, out_stride),
                    8 => $m8(r4, nb, r0, r1, y_packed, out, out_stride),
                    _ => {
                        let mut rb = r0;
                        while rb < r1 {
                            let re = (rb + 64).min(r1);
                            let mut to = 0usize;
                            while to < m {
                                let rem = m - to;
                                let yp = y_packed.add(to * nb);
                                let op = out.add(to * out_stride + (rb - r0));
                                if rem >= 8 {
                                    $m8(r4, nb, rb, re, yp, op, out_stride);
                                    to += 8;
                                } else if rem == 6 {
                                    $m6(r4, nb, rb, re, yp, op, out_stride);
                                    to += 6;
                                } else if rem >= 4 {
                                    $m4(r4, nb, rb, re, yp, op, out_stride);
                                    to += 4;
                                } else if rem == 3 {
                                    $m3(r4, nb, rb, re, yp, op, out_stride);
                                    to += 3;
                                } else if rem >= 2 {
                                    $m2(r4, nb, rb, re, yp, op, out_stride);
                                    to += 2;
                                } else {
                                    $m1(r4, nb, rb, re, yp, op, out_stride);
                                    to += 1;
                                }
                            }
                            rb = re;
                        }
                    }
                }
            }
        }
    };
}

macro_rules! impl_signed_grid_q8k {
    ($disp:ident, $blk:ty, $pf_dist:expr, $scale_mul:expr, $decode_qtr:ident, $m1:ident, $m2:ident, $m3:ident, $m4:ident, $m6:ident, $m8:ident) => {
        #[inline(never)]
        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,bmi2,ssse3,fma,f16c")]
        // SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/BMI2/F16C support and valid r4/y_packed/out bounds for M=1.
        unsafe fn $m1<const GATHER: bool>(
            r4: *const $blk,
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
            const BLK_BYTES: usize = core::mem::size_of::<$blk>();
            let zero = _mm512_setzero_si512();
            let zf = _mm_setzero_ps();
            let sc_idx = sc4_perm_idx();
            let end_blk = (r1 / 4) * nb;

            // SAFETY: Caller guarantees r4/y_packed/out pointer bounds and AVX-512 VNNI/BMI2/F16C support for M=1.
            unsafe {
            for rg in (r0 / 4)..(r1 / 4) {
                let mut acc0 = zf;
                let mut acc1 = zf;
                let mut acc2 = zf;
                let mut acc3 = zf;
                let rg_base = rg * nb;
                for b in 0..nb {
                    let idx = rg_base + b;
                    if idx + $pf_dist < end_blk {
                        prefetch_blk::<BLK_BYTES>(r4.add(idx + $pf_dist) as *const u8);
                    }
                    let blk = &*r4.add(idx);
                    let d_arr = cvt_f16x4_f32(&blk.d);
                    let yb = &*y_packed.add(b);
                    let dy = ($scale_mul) * yb.d;
                    let qp = yb.qs.as_ptr() as *const __m512i;
                    macro_rules! row_step {
                        ($blk_r:expr, $qp_r:expr, $r:expr, $acc:ident) => {
                            let (w0, m0, sc0) = $decode_qtr::<GATHER>($blk_r, $r, 0, sc_idx);
                            let q0 = _mm512_loadu_si512($qp_r);
                            let p0 = _mm512_maddubs_epi16(w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                            let mut sumi0 = dpwssd_epi32(zero, p0, sc0);

                            let mut bq1 = $blk_r as *const $blk;
                            let mut qq1 = $qp_r;
                            if !GATHER {
                                core::arch::asm!("/* {0} {1} */", inout(reg) bq1, inout(reg) qq1, options(nomem, nostack, preserves_flags));
                            }
                            let (w1, m1, sc1) = $decode_qtr::<GATHER>(&*bq1, $r, 1, sc_idx);
                            let q1 = _mm512_loadu_si512(qq1.add(1));
                            let p1 = _mm512_maddubs_epi16(w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                            let mut sumi1 = dpwssd_epi32(zero, p1, sc1);

                            let mut bq2 = bq1;
                            let mut qq2 = qq1;
                            if !GATHER {
                                core::arch::asm!("/* {0} {1} */", inout(reg) bq2, inout(reg) qq2, options(nomem, nostack, preserves_flags));
                            }
                            let (w2, m2, sc2) = $decode_qtr::<GATHER>(&*bq2, $r, 2, sc_idx);
                            let q2 = _mm512_loadu_si512(qq2.add(2));
                            let p2 = _mm512_maddubs_epi16(w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                            sumi0 = dpwssd_epi32(sumi0, p2, sc2);

                            let mut bq3 = bq2;
                            let mut qq3 = qq2;
                            if !GATHER {
                                core::arch::asm!("/* {0} {1} */", inout(reg) bq3, inout(reg) qq3, options(nomem, nostack, preserves_flags));
                            }
                            let (w3, m3, sc3) = $decode_qtr::<GATHER>(&*bq3, $r, 3, sc_idx);
                            let q3 = _mm512_loadu_si512(qq3.add(3));
                            let p3 = _mm512_maddubs_epi16(w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                            sumi1 = dpwssd_epi32(sumi1, p3, sc3);

                            let s512 = _mm512_add_epi32(sumi0, sumi1);
                            let sum_i = hsum_epi32_512(s512);
                            $acc = _mm_fmadd_ss(
                                _mm_set_ss(d_arr[$r] * dy),
                                _mm_cvtsi32_ss(zf, sum_i),
                                $acc,
                            );
                        };
                    }
                    row_step!(blk, qp, 0, acc0);
                    let (blk1, qp1) = fence_row_ptr!(@128 acc0, blk as *const $blk, qp);
                    row_step!(&*blk1, qp1, 1, acc1);
                    let (blk2, qp2) = fence_row_ptr!(@128 acc1, blk as *const $blk, qp);
                    row_step!(&*blk2, qp2, 2, acc2);
                    let (blk3, qp3) = fence_row_ptr!(@128 acc2, blk as *const $blk, qp);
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
        unsafe fn $m2<const GATHER: bool>(
            r4: *const $blk,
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
            const BLK_BYTES: usize = core::mem::size_of::<$blk>();
            let zero = _mm512_setzero_si512();
            let sc_idx = sc4_perm_idx();
            let end_blk = (r1 / 4) * nb;

            // SAFETY: Caller guarantees r4/y_packed/out pointer bounds and AVX-512 VNNI/BMI2/F16C support for M=2.
            unsafe {
            for rg in (r0 / 4)..(r1 / 4) {
                let mut acc0 = _mm_setzero_ps();
                let mut acc1 = _mm_setzero_ps();
                let mut acc2 = _mm_setzero_ps();
                let mut acc3 = _mm_setzero_ps();
                let rg_base = rg * nb;
                for b in 0..nb {
                    let idx = rg_base + b;
                    if idx + $pf_dist < end_blk {
                        prefetch_blk::<BLK_BYTES>(r4.add(idx + $pf_dist) as *const u8);
                    }
                    let blk = &*r4.add(idx);
                    let d_arr = cvt_f16x4_f32(&blk.d);
                    let y0 = &*y_packed.add(b);
                    let y1 = &*y_packed.add(nb + b);
                    let dy = _mm_mul_ps(
                        _mm_set1_ps($scale_mul),
                        _mm_setr_ps(y0.d, y1.d, 0.0, 0.0),
                    );
                    let p0 = y0.qs.as_ptr() as *const __m512i;
                    let p1 = y1.qs.as_ptr() as *const __m512i;
                    macro_rules! row_step_m2 {
                        ($blk_r:expr, $r:expr, $acc:ident) => {
                            let mut s0a = zero;
                            let mut s0b = zero;
                            let mut s1a = zero;
                            let mut s1b = zero;
                            macro_rules! step_p {
                                ($p:expr, $sa:ident, $sb:ident) => {
                                    let (w, m, sc16) = $decode_qtr::<GATHER>($blk_r, $r, $p, sc_idx);
                                    let q0 = _mm512_loadu_si512(p0.add($p));
                                    let q1 = _mm512_loadu_si512(p1.add($p));
                                    let t0 = _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q0, m, zero, q0));
                                    let t1 = _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q1, m, zero, q1));
                                    $sa = dpwssd_epi32($sa, t0, sc16);
                                    $sb = dpwssd_epi32($sb, t1, sc16);
                                };
                            }
                            step_p!(0, s0a, s1a);
                            step_p!(1, s0b, s1b);
                            step_p!(2, s0a, s1a);
                            step_p!(3, s0b, s1b);
                            let u0 = _mm512_add_epi32(s0a, s0b);
                            let u1 = _mm512_add_epi32(s1a, s1b);
                            let sum_v = hsum_2x_epi32_to_m128(u0, u1);
                            $acc = _mm_fmadd_ps(
                                _mm_mul_ps(_mm_set1_ps(d_arr[$r]), dy),
                                _mm_cvtepi32_ps(sum_v),
                                $acc,
                            );
                        };
                    }
                    row_step_m2!(blk, 0, acc0);
                    let blk1 = &*fence_row_ptr!(@128 acc0, blk as *const $blk);
                    row_step_m2!(blk1, 1, acc1);
                    let blk2 = &*fence_row_ptr!(@128 acc1, blk as *const $blk);
                    row_step_m2!(blk2, 2, acc2);
                    let blk3 = &*fence_row_ptr!(@128 acc2, blk as *const $blk);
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
        unsafe fn $m3<const GATHER: bool>(
            r4: *const $blk,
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
            const BLK_BYTES: usize = core::mem::size_of::<$blk>();
            let zero = _mm512_setzero_si512();
            let sc_idx = sc4_perm_idx();
            let end_blk = (r1 / 4) * nb;

            // SAFETY: Caller guarantees r4/y_packed/out pointer bounds and AVX-512 VNNI/BMI2/F16C support for M=3.
            unsafe {
            for rg in (r0 / 4)..(r1 / 4) {
                let mut acc0 = _mm_setzero_ps();
                let mut acc1 = _mm_setzero_ps();
                let mut acc2 = _mm_setzero_ps();
                let mut acc3 = _mm_setzero_ps();
                let rg_base = rg * nb;
                for b in 0..nb {
                    let idx = rg_base + b;
                    if idx + $pf_dist < end_blk {
                        prefetch_blk::<BLK_BYTES>(r4.add(idx + $pf_dist) as *const u8);
                    }
                    let blk = &*r4.add(idx);
                    let d_arr = cvt_f16x4_f32(&blk.d);
                    let y0 = &*y_packed.add(b);
                    let y1 = &*y_packed.add(nb + b);
                    let y2 = &*y_packed.add(2 * nb + b);
                    let dy = _mm_mul_ps(
                        _mm_set1_ps($scale_mul),
                        _mm_setr_ps(y0.d, y1.d, y2.d, 0.0),
                    );
                    let p0 = y0.qs.as_ptr() as *const __m512i;
                    let p1 = y1.qs.as_ptr() as *const __m512i;
                    let p2 = y2.qs.as_ptr() as *const __m512i;
                    macro_rules! row_step_m3 {
                        ($blk_r:expr, $r:expr, $acc:ident) => {
                            let mut s0 = zero;
                            let mut s1 = zero;
                            let mut s2 = zero;
                            for p in 0..4 {
                                let (w, m, sc16) = $decode_qtr::<GATHER>($blk_r, $r, p, sc_idx);
                                let q0 = _mm512_loadu_si512(p0.add(p));
                                s0 = dpwssd_epi32(s0, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q0, m, zero, q0)), sc16);
                                let q1 = _mm512_loadu_si512(p1.add(p));
                                s1 = dpwssd_epi32(s1, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q1, m, zero, q1)), sc16);
                                let q2 = _mm512_loadu_si512(p2.add(p));
                                s2 = dpwssd_epi32(s2, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q2, m, zero, q2)), sc16);
                            }
                            let sum_v = hsum_4x_epi32_to_m128(s0, s1, s2, zero);
                            $acc = _mm_fmadd_ps(
                                _mm_mul_ps(_mm_set1_ps(d_arr[$r]), dy),
                                _mm_cvtepi32_ps(sum_v),
                                $acc,
                            );
                        };
                    }
                    row_step_m3!(blk, 0, acc0);
                    let blk1 = &*fence_row_ptr!(@128 acc0, blk as *const $blk);
                    row_step_m3!(blk1, 1, acc1);
                    let blk2 = &*fence_row_ptr!(@128 acc1, blk as *const $blk);
                    row_step_m3!(blk2, 2, acc2);
                    let blk3 = &*fence_row_ptr!(@128 acc2, blk as *const $blk);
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
        unsafe fn $m4<const GATHER: bool>(
            r4: *const $blk,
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
            const BLK_BYTES: usize = core::mem::size_of::<$blk>();
            let zero = _mm512_setzero_si512();
            let sc_idx = sc4_perm_idx();
            let end_blk = (r1 / 4) * nb;

            // SAFETY: Caller guarantees r4/y_packed/out pointer bounds and AVX-512 VNNI/BMI2/F16C support for M=4.
            unsafe {
            for rg in (r0 / 4)..(r1 / 4) {
                let mut acc0 = _mm_setzero_ps();
                let mut acc1 = _mm_setzero_ps();
                let mut acc2 = _mm_setzero_ps();
                let mut acc3 = _mm_setzero_ps();
                let rg_base = rg * nb;
                for b in 0..nb {
                    let idx = rg_base + b;
                    if idx + $pf_dist < end_blk {
                        prefetch_blk::<BLK_BYTES>(r4.add(idx + $pf_dist) as *const u8);
                    }
                    let blk = &*r4.add(idx);
                    let d_arr = cvt_f16x4_f32(&blk.d);
                    let y0 = &*y_packed.add(b);
                    let y1 = &*y_packed.add(nb + b);
                    let y2 = &*y_packed.add(2 * nb + b);
                    let y3 = &*y_packed.add(3 * nb + b);
                    let dy = _mm_mul_ps(
                        _mm_set1_ps($scale_mul),
                        _mm_setr_ps(y0.d, y1.d, y2.d, y3.d),
                    );
                    let p0 = y0.qs.as_ptr() as *const __m512i;
                    let p1 = y1.qs.as_ptr() as *const __m512i;
                    let p2 = y2.qs.as_ptr() as *const __m512i;
                    let p3 = y3.qs.as_ptr() as *const __m512i;
                    macro_rules! row_step_m4 {
                        ($blk_r:expr, $r:expr, $acc:ident) => {
                            let mut s0 = zero;
                            let mut s1 = zero;
                            let mut s2 = zero;
                            let mut s3 = zero;
                            for p in 0..4 {
                                let (w, m, sc16) = $decode_qtr::<GATHER>($blk_r, $r, p, sc_idx);
                                let q0 = _mm512_loadu_si512(p0.add(p));
                                s0 = dpwssd_epi32(s0, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q0, m, zero, q0)), sc16);
                                let q1 = _mm512_loadu_si512(p1.add(p));
                                s1 = dpwssd_epi32(s1, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q1, m, zero, q1)), sc16);
                                let q2 = _mm512_loadu_si512(p2.add(p));
                                s2 = dpwssd_epi32(s2, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q2, m, zero, q2)), sc16);
                                let q3 = _mm512_loadu_si512(p3.add(p));
                                s3 = dpwssd_epi32(s3, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q3, m, zero, q3)), sc16);
                            }
                            let sum_v = hsum_4x_epi32_to_m128(s0, s1, s2, s3);
                            $acc = _mm_fmadd_ps(
                                _mm_mul_ps(_mm_set1_ps(d_arr[$r]), dy),
                                _mm_cvtepi32_ps(sum_v),
                                $acc,
                            );
                        };
                    }
                    row_step_m4!(blk, 0, acc0);
                    let blk1 = &*fence_row_ptr!(@128 acc0, blk as *const $blk);
                    row_step_m4!(blk1, 1, acc1);
                    let blk2 = &*fence_row_ptr!(@128 acc1, blk as *const $blk);
                    row_step_m4!(blk2, 2, acc2);
                    let blk3 = &*fence_row_ptr!(@128 acc2, blk as *const $blk);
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
        unsafe fn $m6<const GATHER: bool>(
            r4: *const $blk,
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
            const BLK_BYTES: usize = core::mem::size_of::<$blk>();
            let zero = _mm512_setzero_si512();
            let sc_idx = sc4_perm_idx();
            let end_blk = (r1 / 4) * nb;

            // SAFETY: Caller guarantees r4/y_packed/out pointer bounds and AVX-512 VNNI/BMI2/F16C support for M=6.
            unsafe {
            for rg in (r0 / 4)..(r1 / 4) {
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                let mut acc3 = _mm256_setzero_ps();
                let rg_base = rg * nb;
                for b in 0..nb {
                    let idx = rg_base + b;
                    if idx + $pf_dist < end_blk {
                        prefetch_blk::<BLK_BYTES>(r4.add(idx + $pf_dist) as *const u8);
                    }
                    let blk = &*r4.add(idx);
                    let d_arr = cvt_f16x4_f32(&blk.d);
                    let dy = _mm256_mul_ps(
                        _mm256_set1_ps($scale_mul),
                        _mm256_setr_ps(
                            (*y_packed.add(b)).d,
                            (*y_packed.add(nb + b)).d,
                            (*y_packed.add(2 * nb + b)).d,
                            (*y_packed.add(3 * nb + b)).d,
                            (*y_packed.add(4 * nb + b)).d,
                            (*y_packed.add(5 * nb + b)).d,
                            0.0,
                            0.0,
                        ),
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
                            let mut s0 = zero;
                            let mut s1 = zero;
                            let mut s2 = zero;
                            let mut s3 = zero;
                            let mut s4 = zero;
                            let mut s5 = zero;
                            for p in 0..4 {
                                let (w, m, sc16) = $decode_qtr::<GATHER>($blk_r, $r, p, sc_idx);
                                let q0 = _mm512_loadu_si512(ps[0].add(p));
                                s0 = dpwssd_epi32(s0, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q0, m, zero, q0)), sc16);
                                let q1 = _mm512_loadu_si512(ps[1].add(p));
                                s1 = dpwssd_epi32(s1, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q1, m, zero, q1)), sc16);
                                let q2 = _mm512_loadu_si512(ps[2].add(p));
                                s2 = dpwssd_epi32(s2, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q2, m, zero, q2)), sc16);
                                let q3 = _mm512_loadu_si512(ps[3].add(p));
                                s3 = dpwssd_epi32(s3, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q3, m, zero, q3)), sc16);
                                let q4 = _mm512_loadu_si512(ps[4].add(p));
                                s4 = dpwssd_epi32(s4, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q4, m, zero, q4)), sc16);
                                let q5 = _mm512_loadu_si512(ps[5].add(p));
                                s5 = dpwssd_epi32(s5, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q5, m, zero, q5)), sc16);
                            }
                            let lo = hsum_4x_epi32_to_m128(s0, s1, s2, s3);
                            let hi = hsum_2x_epi32_to_m128(s4, s5);
                            let sum_v = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
                            $acc = _mm256_fmadd_ps(
                                _mm256_mul_ps(_mm256_set1_ps(d_arr[$r]), dy),
                                _mm256_cvtepi32_ps(sum_v),
                                $acc,
                            );
                        };
                    }
                    row_step_m6!(blk, 0, acc0);
                    let blk1 = &*fence_row_ptr!(acc0, blk as *const $blk);
                    row_step_m6!(blk1, 1, acc1);
                    let blk2 = &*fence_row_ptr!(acc1, blk as *const $blk);
                    row_step_m6!(blk2, 2, acc2);
                    let blk3 = &*fence_row_ptr!(acc2, blk as *const $blk);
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
        unsafe fn $m8<const GATHER: bool>(
            r4: *const $blk,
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
            const BLK_BYTES: usize = core::mem::size_of::<$blk>();
            let zero = _mm512_setzero_si512();
            let sc_idx = sc4_perm_idx();
            let end_blk = (r1 / 4) * nb;

            // SAFETY: Caller guarantees r4/y_packed/out pointer bounds and AVX-512 VNNI/BMI2/F16C support for M=8.
            unsafe {
            for rg in (r0 / 4)..(r1 / 4) {
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                let mut acc3 = _mm256_setzero_ps();
                let rg_base = rg * nb;
                for b in 0..nb {
                    let idx = rg_base + b;
                    if idx + $pf_dist < end_blk {
                        prefetch_blk::<BLK_BYTES>(r4.add(idx + $pf_dist) as *const u8);
                    }
                    let blk = &*r4.add(idx);
                    let d_arr = cvt_f16x4_f32(&blk.d);
                    let dy = _mm256_mul_ps(
                        _mm256_set1_ps($scale_mul),
                        _mm256_setr_ps(
                            (*y_packed.add(b)).d,
                            (*y_packed.add(nb + b)).d,
                            (*y_packed.add(2 * nb + b)).d,
                            (*y_packed.add(3 * nb + b)).d,
                            (*y_packed.add(4 * nb + b)).d,
                            (*y_packed.add(5 * nb + b)).d,
                            (*y_packed.add(6 * nb + b)).d,
                            (*y_packed.add(7 * nb + b)).d,
                        ),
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
                            let mut s0 = zero;
                            let mut s1 = zero;
                            let mut s2 = zero;
                            let mut s3 = zero;
                            let mut s4 = zero;
                            let mut s5 = zero;
                            let mut s6 = zero;
                            let mut s7 = zero;
                            for p in 0..4 {
                                let (w, m, sc16) = $decode_qtr::<GATHER>($blk_r, $r, p, sc_idx);
                                let q0 = _mm512_loadu_si512(ps[0].add(p));
                                s0 = dpwssd_epi32(s0, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q0, m, zero, q0)), sc16);
                                let q1 = _mm512_loadu_si512(ps[1].add(p));
                                s1 = dpwssd_epi32(s1, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q1, m, zero, q1)), sc16);
                                let q2 = _mm512_loadu_si512(ps[2].add(p));
                                s2 = dpwssd_epi32(s2, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q2, m, zero, q2)), sc16);
                                let q3 = _mm512_loadu_si512(ps[3].add(p));
                                s3 = dpwssd_epi32(s3, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q3, m, zero, q3)), sc16);
                                let q4 = _mm512_loadu_si512(ps[4].add(p));
                                s4 = dpwssd_epi32(s4, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q4, m, zero, q4)), sc16);
                                let q5 = _mm512_loadu_si512(ps[5].add(p));
                                s5 = dpwssd_epi32(s5, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q5, m, zero, q5)), sc16);
                                let q6 = _mm512_loadu_si512(ps[6].add(p));
                                s6 = dpwssd_epi32(s6, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q6, m, zero, q6)), sc16);
                                let q7 = _mm512_loadu_si512(ps[7].add(p));
                                s7 = dpwssd_epi32(s7, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q7, m, zero, q7)), sc16);
                            }
                            let lo = hsum_4x_epi32_to_m128(s0, s1, s2, s3);
                            let hi = hsum_4x_epi32_to_m128(s4, s5, s6, s7);
                            let sum_v = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
                            $acc = _mm256_fmadd_ps(
                                _mm256_mul_ps(_mm256_set1_ps(d_arr[$r]), dy),
                                _mm256_cvtepi32_ps(sum_v),
                                $acc,
                            );
                        };
                    }
                    row_step_m8!(blk, 0, acc0);
                    let blk1 = &*fence_row_ptr!(acc0, blk as *const $blk);
                    row_step_m8!(blk1, 1, acc1);
                    let blk2 = &*fence_row_ptr!(acc1, blk as *const $blk);
                    row_step_m8!(blk2, 2, acc2);
                    let blk3 = &*fence_row_ptr!(acc2, blk as *const $blk);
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

        dispatch_q8k_p2_gather!($disp, $blk, $m1, $m2, $m3, $m4, $m6, $m8);
    };
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
// SAFETY: Caller must verify AVX-512F/BW/VL/DQ support with r < 4 and p < 4.
unsafe fn decode_iq3_s_qtr<const GATHER: bool>(
    blk: &BlockIq3SR4,
    r: usize,
    p: usize,
    _sc_idx: __m512i,
) -> (__m512i, u64, __m512i) {
    let qh = &blk.qh[r];
    let sc_b = blk.sc[r][p];
    // SAFETY: Caller guarantees r < 4 and p < 4 so qs/signs offsets lie in bounds and IQ3S_GRID has 512 entries.
    let (w, m) = unsafe {
        let qs = blk.qs[r].as_ptr().add(p * 16);
        let sg = blk.signs[r].as_ptr().add(p * 8);
        let w = if GATHER {
            let v_256 = _mm512_set1_epi32(256);
            let grid_ptr = IQ3S_GRID.as_ptr() as *const i32;
            let i0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(qs as *const __m128i));
            let h0 = u16::from_le_bytes([qh[p * 2], qh[p * 2 + 1]]);
            _mm512_i32gather_epi32::<4>(_mm512_mask_add_epi32(i0, h0, i0, v_256), grid_ptr)
        } else {
            let h0 = qh[p * 2] as usize;
            let h1 = qh[p * 2 + 1] as usize;
            let lo = _mm256_setr_epi32(
                IQ3S_GRID[*qs.add(0) as usize | ((h0 << 8) & 256)] as i32,
                IQ3S_GRID[*qs.add(1) as usize | ((h0 << 7) & 256)] as i32,
                IQ3S_GRID[*qs.add(2) as usize | ((h0 << 6) & 256)] as i32,
                IQ3S_GRID[*qs.add(3) as usize | ((h0 << 5) & 256)] as i32,
                IQ3S_GRID[*qs.add(4) as usize | ((h0 << 4) & 256)] as i32,
                IQ3S_GRID[*qs.add(5) as usize | ((h0 << 3) & 256)] as i32,
                IQ3S_GRID[*qs.add(6) as usize | ((h0 << 2) & 256)] as i32,
                IQ3S_GRID[*qs.add(7) as usize | ((h0 << 1) & 256)] as i32,
            );
            let hi = _mm256_setr_epi32(
                IQ3S_GRID[*qs.add(8) as usize | ((h1 << 8) & 256)] as i32,
                IQ3S_GRID[*qs.add(9) as usize | ((h1 << 7) & 256)] as i32,
                IQ3S_GRID[*qs.add(10) as usize | ((h1 << 6) & 256)] as i32,
                IQ3S_GRID[*qs.add(11) as usize | ((h1 << 5) & 256)] as i32,
                IQ3S_GRID[*qs.add(12) as usize | ((h1 << 4) & 256)] as i32,
                IQ3S_GRID[*qs.add(13) as usize | ((h1 << 3) & 256)] as i32,
                IQ3S_GRID[*qs.add(14) as usize | ((h1 << 2) & 256)] as i32,
                IQ3S_GRID[*qs.add(15) as usize | ((h1 << 1) & 256)] as i32,
            );
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
        };
        let m = core::ptr::read_unaligned(sg as *const u64);
        (w, m)
    };
    let sc16 = pack_sc2_i16((1 + 2 * (sc_b & 15)) as i16, (1 + 2 * (sc_b >> 4)) as i16);
    (w, m, sc16)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
// SAFETY: Caller must verify AVX-512F/BW/VL/DQ support with r < 4 and p < 4.
unsafe fn decode_iq3_xxs_qtr<const GATHER: bool>(
    blk: &BlockIq3XxsR4,
    r: usize,
    p: usize,
    _sc_idx: __m512i,
) -> (__m512i, u64, __m512i) {
    let sc_b = blk.sc[r][p];
    // SAFETY: Caller guarantees r < 4 and p < 4 so qs/signs offsets lie in bounds and IQ3XXS_GRID has 256 entries.
    let (w, m) = unsafe {
        let qs = blk.qs[r].as_ptr().add(p * 16);
        let sg = blk.signs[r].as_ptr().add(p * 8);
        let w = if GATHER {
            let grid_ptr = IQ3XXS_GRID.as_ptr() as *const i32;
            _mm512_i32gather_epi32::<4>(
                _mm512_cvtepu8_epi32(_mm_loadu_si128(qs as *const __m128i)),
                grid_ptr,
            )
        } else {
            let lo = _mm256_setr_epi32(
                IQ3XXS_GRID[*qs.add(0) as usize] as i32,
                IQ3XXS_GRID[*qs.add(1) as usize] as i32,
                IQ3XXS_GRID[*qs.add(2) as usize] as i32,
                IQ3XXS_GRID[*qs.add(3) as usize] as i32,
                IQ3XXS_GRID[*qs.add(4) as usize] as i32,
                IQ3XXS_GRID[*qs.add(5) as usize] as i32,
                IQ3XXS_GRID[*qs.add(6) as usize] as i32,
                IQ3XXS_GRID[*qs.add(7) as usize] as i32,
            );
            let hi = _mm256_setr_epi32(
                IQ3XXS_GRID[*qs.add(8) as usize] as i32,
                IQ3XXS_GRID[*qs.add(9) as usize] as i32,
                IQ3XXS_GRID[*qs.add(10) as usize] as i32,
                IQ3XXS_GRID[*qs.add(11) as usize] as i32,
                IQ3XXS_GRID[*qs.add(12) as usize] as i32,
                IQ3XXS_GRID[*qs.add(13) as usize] as i32,
                IQ3XXS_GRID[*qs.add(14) as usize] as i32,
                IQ3XXS_GRID[*qs.add(15) as usize] as i32,
            );
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
        };
        let m = core::ptr::read_unaligned(sg as *const u64);
        (w, m)
    };
    let sc16 = pack_sc2_i16((1 + 2 * (sc_b & 15)) as i16, (1 + 2 * (sc_b >> 4)) as i16);
    (w, m, sc16)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,bmi2")]
// SAFETY: Caller must verify AVX-512F/BW/VL/DQ/BMI2 support with r < 4 and p < 4.
unsafe fn decode_iq2_s_qtr<const GATHER: bool>(
    blk: &BlockIq2SR4,
    r: usize,
    p: usize,
    sc_idx: __m512i,
) -> (__m512i, u64, __m512i) {
    let qh = &blk.qh[r];
    let h0 = qh[2 * p] as u64;
    let h1 = qh[2 * p + 1] as u64;
    // SAFETY: Caller guarantees r < 4 and p < 4 so qs/signs offsets lie in bounds and IQ2S_GRID has 1024 entries.
    let (w, m) = unsafe {
        let qs = blk.qs[r].as_ptr().add(8 * p);
        let sg = blk.signs[r].as_ptr().add(8 * p);
        let q0 = core::ptr::read_unaligned(qs as *const u32) as u64;
        let q1 = core::ptr::read_unaligned(qs.add(4) as *const u32) as u64;
        let i_lo = _pdep_u64(q0, 0x00ff_00ff_00ff_00ff) | _pdep_u64(h0, 0x0300_0300_0300_0300);
        let i_hi = _pdep_u64(q1, 0x00ff_00ff_00ff_00ff) | _pdep_u64(h1, 0x0300_0300_0300_0300);
        let w = if GATHER {
            let grid_ptr = IQ2S_GRID.as_ptr() as *const i64;
            let idx = _mm256_cvtepu16_epi32(_mm_set_epi64x(i_hi as i64, i_lo as i64));
            _mm512_i32gather_epi64::<8>(idx, grid_ptr)
        } else {
            let lo = _mm256_setr_epi64x(
                IQ2S_GRID[(i_lo & 0x3ff) as usize] as i64,
                IQ2S_GRID[((i_lo >> 16) & 0x3ff) as usize] as i64,
                IQ2S_GRID[((i_lo >> 32) & 0x3ff) as usize] as i64,
                IQ2S_GRID[((i_lo >> 48) & 0x3ff) as usize] as i64,
            );
            let hi = _mm256_setr_epi64x(
                IQ2S_GRID[(i_hi & 0x3ff) as usize] as i64,
                IQ2S_GRID[((i_hi >> 16) & 0x3ff) as usize] as i64,
                IQ2S_GRID[((i_hi >> 32) & 0x3ff) as usize] as i64,
                IQ2S_GRID[((i_hi >> 48) & 0x3ff) as usize] as i64,
            );
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
        };
        let m = core::ptr::read_unaligned(sg as *const u64);
        (w, m)
    };
    let sc0 = blk.sc[r][2 * p];
    let sc1 = blk.sc[r][2 * p + 1];
    let sc16 = pack_sc4_i16(
        (2 * (sc0 & 15) + 1) as i16,
        (2 * (sc0 >> 4) + 1) as i16,
        (2 * (sc1 & 15) + 1) as i16,
        (2 * (sc1 >> 4) + 1) as i16,
        sc_idx,
    );
    (w, m, sc16)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,bmi2")]
// SAFETY: Caller must verify AVX-512F/BW/VL/DQ/BMI2 support with r < 4 and p < 4.
unsafe fn decode_iq2_xs_qtr<const GATHER: bool>(
    blk: &BlockIq2XsR4,
    r: usize,
    p: usize,
    sc_idx: __m512i,
) -> (__m512i, u64, __m512i) {
    // SAFETY: Caller guarantees r < 4 and p < 4 so qs offset covers 16 readable bytes and IQ2XS_GRID has 512 entries.
    let (w, w0, w1) = unsafe {
        let ptr = blk.qs[r].as_ptr().add(16 * p);
        let w0 = core::ptr::read_unaligned(ptr as *const u64);
        let w1 = core::ptr::read_unaligned(ptr.add(8) as *const u64);
        let w = if GATHER {
            let grid_ptr = IQ2XS_GRID.as_ptr() as *const i64;
            let m511 = _mm256_set1_epi32(511);
            let raw = _mm_loadu_si128(ptr as *const __m128i);
            let idx = _mm256_and_si256(_mm256_cvtepu16_epi32(raw), m511);
            _mm512_i32gather_epi64::<8>(idx, grid_ptr)
        } else {
            let lo = _mm256_setr_epi64x(
                IQ2XS_GRID[(w0 & 511) as usize] as i64,
                IQ2XS_GRID[((w0 >> 16) & 511) as usize] as i64,
                IQ2XS_GRID[((w0 >> 32) & 511) as usize] as i64,
                IQ2XS_GRID[((w0 >> 48) & 511) as usize] as i64,
            );
            let hi = _mm256_setr_epi64x(
                IQ2XS_GRID[(w1 & 511) as usize] as i64,
                IQ2XS_GRID[((w1 >> 16) & 511) as usize] as i64,
                IQ2XS_GRID[((w1 >> 32) & 511) as usize] as i64,
                IQ2XS_GRID[((w1 >> 48) & 511) as usize] as i64,
            );
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
        };
        (w, w0, w1)
    };
    let s_lo = _pext_u64(w0, 0xfe00_fe00_fe00_fe00);
    let s_hi = _pext_u64(w1, 0xfe00_fe00_fe00_fe00);
    let s64 = ksigns8(s_lo | (s_hi << 28));
    let sc0 = blk.sc[r][2 * p];
    let sc1 = blk.sc[r][2 * p + 1];
    let sc16 = pack_sc4_i16(
        (2 * (sc0 & 15) + 1) as i16,
        (2 * (sc0 >> 4) + 1) as i16,
        (2 * (sc1 & 15) + 1) as i16,
        (2 * (sc1 >> 4) + 1) as i16,
        sc_idx,
    );
    (w, s64, sc16)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,bmi2")]
// SAFETY: Caller must verify AVX-512F/BW/VL/DQ/BMI2 support with r < 4 and p < 4.
unsafe fn decode_iq2_xxs_qtr<const GATHER: bool>(
    blk: &BlockIq2XxsR4,
    r: usize,
    p: usize,
    _sc_idx: __m512i,
) -> (__m512i, u64, __m512i) {
    // SAFETY: Caller guarantees r < 4 and p < 4 so qs offset covers 16 readable bytes and IQ2XXS_GRID has 256 entries.
    let (w, a1, b1) = unsafe {
        let ptr = blk.qs[r].as_ptr().add(16 * p);
        let a0 = core::ptr::read_unaligned(ptr as *const u32);
        let a1 = core::ptr::read_unaligned(ptr.add(4) as *const u32);
        let b0 = core::ptr::read_unaligned(ptr.add(8) as *const u32);
        let b1 = core::ptr::read_unaligned(ptr.add(12) as *const u32);
        let w = if GATHER {
            let grid_ptr = IQ2XXS_GRID.as_ptr() as *const i64;
            let packed = (a0 as u64) | ((b0 as u64) << 32);
            let idx = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(packed as i64));
            _mm512_i32gather_epi64::<8>(idx, grid_ptr)
        } else {
            let lo = _mm256_setr_epi64x(
                IQ2XXS_GRID[(a0 & 255) as usize] as i64,
                IQ2XXS_GRID[((a0 >> 8) & 255) as usize] as i64,
                IQ2XXS_GRID[((a0 >> 16) & 255) as usize] as i64,
                IQ2XXS_GRID[(a0 >> 24) as usize] as i64,
            );
            let hi = _mm256_setr_epi64x(
                IQ2XXS_GRID[(b0 & 255) as usize] as i64,
                IQ2XXS_GRID[((b0 >> 8) & 255) as usize] as i64,
                IQ2XXS_GRID[((b0 >> 16) & 255) as usize] as i64,
                IQ2XXS_GRID[(b0 >> 24) as usize] as i64,
            );
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
        };
        (w, a1, b1)
    };
    let s64 = ksigns8(((a1 & 0x0fff_ffff) as u64) | (((b1 & 0x0fff_ffff) as u64) << 28));
    let sc16 = pack_sc2_i16((2 * (a1 >> 28) + 1) as i16, (2 * (b1 >> 28) + 1) as i16);
    (w, s64, sc16)
}

impl_signed_grid_q8k!(
    dispatch_iq3_s_r4_vnni,
    BlockIq3SR4,
    4,
    1.0f32,
    decode_iq3_s_qtr,
    iq3_s_m1,
    iq3_s_m2,
    iq3_s_m3,
    iq3_s_m4,
    iq3_s_m6,
    iq3_s_m8
);
impl_signed_grid_q8k!(
    dispatch_iq3_xxs_r4_vnni,
    BlockIq3XxsR4,
    5,
    0.25f32,
    decode_iq3_xxs_qtr,
    iq3_xxs_m1,
    iq3_xxs_m2,
    iq3_xxs_m3,
    iq3_xxs_m4,
    iq3_xxs_m6,
    iq3_xxs_m8
);
impl_signed_grid_q8k!(
    dispatch_iq2_s_r4_vnni,
    BlockIq2SR4,
    6,
    0.125f32,
    decode_iq2_s_qtr,
    iq2_s_m1,
    iq2_s_m2,
    iq2_s_m3,
    iq2_s_m4,
    iq2_s_m6,
    iq2_s_m8
);
impl_signed_grid_q8k!(
    dispatch_iq2_xs_r4_vnni,
    BlockIq2XsR4,
    7,
    0.125f32,
    decode_iq2_xs_qtr,
    iq2_xs_m1,
    iq2_xs_m2,
    iq2_xs_m3,
    iq2_xs_m4,
    iq2_xs_m6,
    iq2_xs_m8
);
impl_signed_grid_q8k!(
    dispatch_iq2_xxs_r4_vnni,
    BlockIq2XxsR4,
    7,
    0.125f32,
    decode_iq2_xxs_qtr,
    iq2_xxs_m1,
    iq2_xxs_m2,
    iq2_xxs_m3,
    iq2_xxs_m4,
    iq2_xxs_m6,
    iq2_xxs_m8
);

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,bmi2,ssse3,fma,f16c")]
// SAFETY: Caller must verify Cascade Lake AVX-512 VNNI/BMI2/F16C support before probing.
pub unsafe fn probe_vpgather_faster() -> bool {
    const NB: usize = 16;
    const RG: usize = 4;
    let mut blks = vec![
        BlockIq3SR4 {
            qs: [[0; 64]; 4],
            signs: [[0; 32]; 4],
            qh: [[0; 8]; 4],
            sc: [[0; 4]; 4],
            d: [0x3c00; 4],
        };
        RG * NB
    ];
    for (i, b) in blks.iter_mut().enumerate() {
        for r in 0..4 {
            for j in 0..64 {
                b.qs[r][j] = ((i * 13 + r * 31 + j * 7) & 0xff) as u8;
            }
            for j in 0..8 {
                b.qh[r][j] = ((i + r + j) * 53) as u8;
            }
            for j in 0..32 {
                b.signs[r][j] = ((i * 3 + r * 11 + j * 17) & 0xff) as u8;
            }
            b.sc[r] = [0x31, 0x52, 0x73, 0x94];
        }
    }
    let mut y = vec![BlockQ8K::default(); NB];
    for (i, yb) in y.iter_mut().enumerate() {
        yb.d = 0.01;
        for j in 0..256 {
            yb.qs[j] = (((i + j) % 251) as i32 - 125) as i8;
        }
    }
    let mut out = [0.0f32; RG * 4];
    // SAFETY: blks, y, and out have exact dimensions RG*NB, NB, and RG*4 for M=1 probing.
    unsafe {
        for _ in 0..4 {
            iq3_s_m1::<true>(blks.as_ptr(), NB, 0, RG * 4, y.as_ptr(), out.as_mut_ptr(), RG * 4);
            iq3_s_m1::<false>(blks.as_ptr(), NB, 0, RG * 4, y.as_ptr(), out.as_mut_ptr(), RG * 4);
        }
    }
    let iters = 24usize;
    let t0 = std::time::Instant::now();
    // SAFETY: blks, y, and out remain valid for all iters.
    unsafe {
        for _ in 0..iters {
            iq3_s_m1::<true>(
                core::hint::black_box(blks.as_ptr()),
                NB,
                0,
                RG * 4,
                core::hint::black_box(y.as_ptr()),
                out.as_mut_ptr(),
                RG * 4,
            );
        }
    }
    let dt_gather = t0.elapsed();
    let t1 = std::time::Instant::now();
    // SAFETY: blks, y, and out remain valid for all iters.
    unsafe {
        for _ in 0..iters {
            iq3_s_m1::<false>(
                core::hint::black_box(blks.as_ptr()),
                NB,
                0,
                RG * 4,
                core::hint::black_box(y.as_ptr()),
                out.as_mut_ptr(),
                RG * 4,
            );
        }
    }
    let dt_scalar = t1.elapsed();
    let _ = core::hint::black_box(out[0]);
    dt_gather < dt_scalar
}


mod iq4_nl_q2_0;
mod iq4_xs_iq1_m;

pub use iq4_nl_q2_0::{dispatch_iq4_nl_r4_vnni, dispatch_q2_0_r4_vnni};
pub use iq4_xs_iq1_m::{dispatch_iq1_m_r4_vnni, dispatch_iq4_xs_r4_vnni};
