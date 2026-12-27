use core::arch::x86_64::*;

use super::formats::{BlockQ8K, BlockQ8_0Act, KVALUES_IQ4NL_BIASED_U8, R4_GROUP};
use super::r4::{
    BLOCK_IQ4_XS_R4_BYTES, BLOCK_Q2_K_R4_BYTES, BLOCK_Q3_K_R4_BYTES, BLOCK_Q4_K_R4_BYTES,
    BLOCK_Q5_K_R4_BYTES, BLOCK_Q6_K_R4_BYTES, BLOCK_Q8_0_R4_BYTES,
};

const MT_TILE: usize = 64;

macro_rules! fence_ptr {
    ($prev:expr, $ptr:expr) => {{
        let mut p = $ptr;
        core::arch::asm!(
            "/* {0} {1} */",
            in(ymm_reg) $prev,
            inout(reg) p,
            options(nomem, nostack, preserves_flags),
        );
        p
    }};
}

#[cfg_attr(
    all(target_feature = "avx512f", target_feature = "avx512vnni"),
    inline(always)
)]
#[cfg_attr(
    not(all(target_feature = "avx512f", target_feature = "avx512vnni")),
    target_feature(enable = "avx512f,avx512vnni"),
    inline
)]
// SAFETY: Caller verified AVX-512F and AVX-512 VNNI support on target CPU.
unsafe fn dpbusd_epi32(mut acc: __m512i, a: __m512i, b: __m512i) -> __m512i {
    // SAFETY: Caller guarantees AVX-512F and AVX-512 VNNI support on target CPU.
    unsafe {
        core::arch::asm!(
            "vpdpbusd {acc}, {a}, {b}",
            acc = inout(zmm_reg) acc,
            a = in(zmm_reg) a,
            b = in(zmm_reg) b,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
    acc
}

#[cfg_attr(
    all(target_feature = "avx512f", target_feature = "avx512vnni"),
    inline(always)
)]
#[cfg_attr(
    not(all(target_feature = "avx512f", target_feature = "avx512vnni")),
    target_feature(enable = "avx512f,avx512vnni"),
    inline
)]
// SAFETY: Caller verified AVX-512F and AVX-512 VNNI support on target CPU.
unsafe fn dpwssd_epi32(mut acc: __m512i, p16: __m512i, sc16: __m512i) -> __m512i {
    // SAFETY: Caller guarantees AVX-512F and AVX-512 VNNI support on target CPU.
    unsafe {
        core::arch::asm!(
            "vpdpwssd {acc}, {a}, {b}",
            acc = inout(zmm_reg) acc,
            a = in(zmm_reg) p16,
            b = in(zmm_reg) sc16,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
    acc
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
fn fold512_to_256(v: __m512i) -> __m256i {
    _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
fn hsum256_epi32(s256: __m256i) -> i32 {
    let s128 = _mm_add_epi32(
        _mm256_castsi256_si128(s256),
        _mm256_extracti128_si256(s256, 1),
    );
    let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
    let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
    _mm_cvtsi128_si32(s32)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
fn hsum256_4x_epi32(a0: __m256i, a1: __m256i, a2: __m256i, a3: __m256i) -> __m128i {
    let h01 = _mm256_hadd_epi32(a0, a1);
    let h23 = _mm256_hadd_epi32(a2, a3);
    let h0123 = _mm256_hadd_epi32(h01, h23);
    _mm_add_epi32(
        _mm256_castsi256_si128(h0123),
        _mm256_extracti128_si256(h0123, 1),
    )
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
fn f16_to_f32_hw(h: u16) -> f32 {
    let v = _mm_cvtsi32_si128(h as i32);
    _mm_cvtss_f32(_mm_cvtph_ps(v))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
// SAFETY: Caller guarantees ptr points to at least 8 readable bytes holding 4 f16 values.
unsafe fn f16x4_to_f32(ptr: *const u8) -> __m128 {
    // SAFETY: Caller guarantees 8 readable bytes at ptr.
    unsafe { _mm_cvtph_ps(_mm_loadl_epi64(ptr as *const __m128i)) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
fn transpose4_ps(r0: __m128, r1: __m128, r2: __m128, r3: __m128) -> (__m128, __m128, __m128, __m128) {
    let t0 = _mm_unpacklo_ps(r0, r1);
    let t1 = _mm_unpackhi_ps(r0, r1);
    let t2 = _mm_unpacklo_ps(r2, r3);
    let t3 = _mm_unpackhi_ps(r2, r3);
    (
        _mm_movelh_ps(t0, t2),
        _mm_movehl_ps(t2, t0),
        _mm_movelh_ps(t1, t3),
        _mm_movehl_ps(t3, t1),
    )
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
// SAFETY: Caller guarantees ptr covers BYTES readable bytes for prefetch hints.
unsafe fn prefetch_r4_t0<const BYTES: usize>(ptr: *const u8) {
    // SAFETY: Prefetch offsets stay strictly below BYTES.
    unsafe {
        let p = ptr as *const i8;
        let mut off = 0usize;
        while off < BYTES {
            _mm_prefetch(p.add(off), _MM_HINT_T0);
            off += 64;
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
// SAFETY: Caller guarantees out_ptr covers rows writable f32 elements and r_base < rows.
unsafe fn store_r4_m1(out_ptr: *mut f32, r_base: usize, rows: usize, v: __m128) {
    // SAFETY: Caller guarantees out_ptr covers rows writable f32 elements.
    unsafe {
        if r_base + 4 <= rows {
            _mm_storeu_ps(out_ptr.add(r_base), v);
        } else {
            let valid = rows - r_base;
            if valid > 0 {
                *out_ptr.add(r_base) = f32::from_bits(_mm_extract_ps::<0>(v) as u32);
            }
            if valid > 1 {
                *out_ptr.add(r_base + 1) = f32::from_bits(_mm_extract_ps::<1>(v) as u32);
            }
            if valid > 2 {
                *out_ptr.add(r_base + 2) = f32::from_bits(_mm_extract_ps::<2>(v) as u32);
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
// SAFETY: Caller guarantees out_ptr covers (tok0 + tile_m) * out_stride and r_base + valid_r <= out_stride.
unsafe fn store_r4_mt_tile(
    out_ptr: *mut f32,
    out_stride: usize,
    tok0: usize,
    tile_m: usize,
    r_base: usize,
    valid_r: usize,
    acc: &[[f32; MT_TILE]; R4_GROUP],
) {
    // SAFETY: Caller guarantees out_ptr bounds for every token in tok0..tok0+tile_m and row in r_base..r_base+valid_r.
    unsafe {
        if valid_r == R4_GROUP {
            let mut t = 0usize;
            while t + 4 <= tile_m {
                let r0 = _mm_loadu_ps(acc[0].as_ptr().add(t));
                let r1 = _mm_loadu_ps(acc[1].as_ptr().add(t));
                let r2 = _mm_loadu_ps(acc[2].as_ptr().add(t));
                let r3 = _mm_loadu_ps(acc[3].as_ptr().add(t));
                let (c0, c1, c2, c3) = transpose4_ps(r0, r1, r2, r3);
                _mm_storeu_ps(out_ptr.add((tok0 + t) * out_stride + r_base), c0);
                _mm_storeu_ps(out_ptr.add((tok0 + t + 1) * out_stride + r_base), c1);
                _mm_storeu_ps(out_ptr.add((tok0 + t + 2) * out_stride + r_base), c2);
                _mm_storeu_ps(out_ptr.add((tok0 + t + 3) * out_stride + r_base), c3);
                t += 4;
            }
            while t < tile_m {
                let dst = out_ptr.add((tok0 + t) * out_stride + r_base);
                *dst = acc[0][t];
                *dst.add(1) = acc[1][t];
                *dst.add(2) = acc[2][t];
                *dst.add(3) = acc[3][t];
                t += 1;
            }
        } else {
            for t in 0..tile_m {
                let dst = out_ptr.add((tok0 + t) * out_stride + r_base);
                for r in 0..valid_r {
                    *dst.add(r) = acc[r][t];
                }
            }
        }
    }
}

#[inline(always)]
// SAFETY: Caller guarantees tok_indices (if Some) has valid indices < x_q8k.len() / nb, and t < m.
unsafe fn get_q8k_block<'a>(
    x_q8k: &'a [BlockQ8K],
    nb: usize,
    bi: usize,
    tok_indices: Option<&[usize]>,
    t: usize,
) -> &'a BlockQ8K {
    // SAFETY: Caller guarantees index bounds.
    unsafe {
        let tok = match tok_indices {
            Some(ti) => *ti.get_unchecked(t),
            None => t,
        };
        x_q8k.get_unchecked(tok * nb + bi)
    }
}

#[inline(always)]
// SAFETY: Caller guarantees tok_indices (if Some) has valid indices < x_q80.len() / nb, and t < m.
unsafe fn get_q80_block<'a>(
    x_q80: &'a [BlockQ8_0Act],
    nb: usize,
    bi: usize,
    tok_indices: Option<&[usize]>,
    t: usize,
) -> &'a BlockQ8_0Act {
    // SAFETY: Caller guarantees index bounds.
    unsafe {
        let tok = match tok_indices {
            Some(ti) => *ti.get_unchecked(t),
            None => t,
        };
        x_q80.get_unchecked(tok * nb + bi)
    }
}

#[repr(align(64))]
struct Align64I16x32([i16; 32]);

static Q45_SC_IDX01: Align64I16x32 = Align64I16x32([
    0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 2, 1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3,
]);

static Q45_SC_IDX23: Align64I16x32 = Align64I16x32([
    4, 4, 4, 4, 6, 6, 6, 6, 4, 4, 4, 4, 6, 6, 6, 6, 5, 5, 5, 5, 7, 7, 7, 7, 5, 5, 5, 5, 7, 7, 7, 7,
]);

static Q6K_SC_IDX01: Align64I16x32 = Align64I16x32([
    0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5, 2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
]);

static Q6K_SC_IDX23: Align64I16x32 = Align64I16x32([
    8, 8, 8, 8, 12, 12, 12, 12, 9, 9, 9, 9, 13, 13, 13, 13, 10, 10, 10, 10, 14, 14, 14, 14, 11, 11,
    11, 11, 15, 15, 15, 15,
]);

#[derive(Clone, Copy)]
struct Q45ScConsts {
    zero: __m512i,
    m0f_256: __m256i,
    sc_idx01: __m512i,
    sc_idx23: __m512i,
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
fn q45_consts() -> Q45ScConsts {
    // SAFETY: Q45_SC_IDX01 and Q45_SC_IDX23 are static 64-byte aligned 64-byte arrays.
    let (sc_idx01, sc_idx23) = unsafe {
        (
            _mm512_load_si512(Q45_SC_IDX01.0.as_ptr() as *const __m512i),
            _mm512_load_si512(Q45_SC_IDX23.0.as_ptr() as *const __m512i),
        )
    };
    Q45ScConsts {
        zero: _mm512_setzero_si512(),
        m0f_256: _mm256_set1_epi8(0x0f),
        sc_idx01,
        sc_idx23,
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
// SAFETY: Caller guarantees sc_ptr points to 12 readable Q4_K/Q5_K scale bytes.
unsafe fn unpack_q45_scales_mins(
    sc_ptr: *const u8,
    sc_idx01: __m512i,
    sc_idx23: __m512i,
) -> (__m512i, __m512i, __m256i) {
    // SAFETY: Caller guarantees 12 readable bytes at sc_ptr.
    unsafe {
        let s0 = (sc_ptr as *const u32).read_unaligned();
        let s1 = (sc_ptr.add(4) as *const u32).read_unaligned();
        let s2 = (sc_ptr.add(8) as *const u32).read_unaligned();
        const KM3F: u32 = 0x3f3f_3f3f;
        const KM0F: u32 = 0x0f0f_0f0f;
        const KM30: u32 = 0x3030_3030;
        let sc_lo = s0 & KM3F;
        let m_lo = s1 & KM3F;
        let sc_hi = (s2 & KM0F) | ((s0 >> 2) & KM30);
        let m_hi = ((s2 >> 4) & KM0F) | ((s1 >> 2) & KM30);
        let sc_u64 = (sc_lo as u64) | ((sc_hi as u64) << 32);
        let m_u64 = (m_lo as u64) | ((m_hi as u64) << 32);
        let sm16_u8 = _mm_set_epi64x(m_u64 as i64, sc_u64 as i64);
        let sm16_i16 = _mm256_cvtepu8_epi16(sm16_u8);
        let sm_z = _mm512_castsi256_si512(sm16_i16);
        let sc512_01 = _mm512_permutexvar_epi16(sc_idx01, sm_z);
        let sc512_23 = _mm512_permutexvar_epi16(sc_idx23, sm_z);
        let m8 = _mm256_extracti128_si256(sm16_i16, 1);
        let m16 = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_unpacklo_epi16(m8, m8)),
            _mm_unpackhi_epi16(m8, m8),
            1,
        );
        (sc512_01, sc512_23, m16)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller guarantees qs_ptr (128 B) and sc_ptr (12 B) are readable.
unsafe fn q4_k_row_dot256(
    sc_ptr: *const u8,
    qs_ptr: *const u8,
    q0: __m512i,
    q1: __m512i,
    q2: __m512i,
    q3: __m512i,
    bs16: __m256i,
    c: &Q45ScConsts,
) -> (__m256i, __m256i) {
    // SAFETY: Caller guarantees valid Q4_K scales (12 B) and qs (128 B).
    unsafe {
        let (sc512_01, sc512_23, m16) = unpack_q45_scales_mins(sc_ptr, c.sc_idx01, c.sc_idx23);
        let min256 = _mm256_madd_epi16(m16, bs16);

        let b0 = _mm256_loadu_si256(qs_ptr as *const __m256i);
        let w0 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(b0, c.m0f_256)),
            _mm256_and_si256(_mm256_srli_epi16(b0, 4), c.m0f_256),
            1,
        );
        let dp0 = dpbusd_epi32(c.zero, w0, q0);

        let b1 = _mm256_loadu_si256(qs_ptr.add(32) as *const __m256i);
        let w1 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(b1, c.m0f_256)),
            _mm256_and_si256(_mm256_srli_epi16(b1, 4), c.m0f_256),
            1,
        );
        let dp1 = dpbusd_epi32(c.zero, w1, q1);
        let a01 = _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc512_01);

        let b2 = _mm256_loadu_si256(qs_ptr.add(64) as *const __m256i);
        let w2 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(b2, c.m0f_256)),
            _mm256_and_si256(_mm256_srli_epi16(b2, 4), c.m0f_256),
            1,
        );
        let dp2 = dpbusd_epi32(c.zero, w2, q2);

        let b3 = _mm256_loadu_si256(qs_ptr.add(96) as *const __m256i);
        let w3 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(b3, c.m0f_256)),
            _mm256_and_si256(_mm256_srli_epi16(b3, 4), c.m0f_256),
            1,
        );
        let dp3 = dpbusd_epi32(c.zero, w3, q3);
        let acc = dpwssd_epi32(a01, _mm512_packs_epi32(dp2, dp3), sc512_23);

        (fold512_to_256(acc), min256)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
// SAFETY: Caller guarantees qs_ptr covers 128 readable Q4_K bytes.
unsafe fn decode_q4_k_u4_256(
    qs_ptr: *const u8,
    m0f_256: __m256i,
) -> (__m512i, __m512i, __m512i, __m512i) {
    // SAFETY: Caller guarantees 128 readable bytes at qs_ptr.
    unsafe {
        let b0 = _mm256_loadu_si256(qs_ptr as *const __m256i);
        let w0 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(b0, m0f_256)),
            _mm256_and_si256(_mm256_srli_epi16(b0, 4), m0f_256),
            1,
        );
        let b1 = _mm256_loadu_si256(qs_ptr.add(32) as *const __m256i);
        let w1 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(b1, m0f_256)),
            _mm256_and_si256(_mm256_srli_epi16(b1, 4), m0f_256),
            1,
        );
        let b2 = _mm256_loadu_si256(qs_ptr.add(64) as *const __m256i);
        let w2 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(b2, m0f_256)),
            _mm256_and_si256(_mm256_srli_epi16(b2, 4), m0f_256),
            1,
        );
        let b3 = _mm256_loadu_si256(qs_ptr.add(96) as *const __m256i);
        let w3 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(b3, m0f_256)),
            _mm256_and_si256(_mm256_srli_epi16(b3, 4), m0f_256),
            1,
        );
        (w0, w1, w2, w3)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller guarantees valid decoded weight/scale vectors and BlockQ8K reference.
unsafe fn q45_eval_pos256(
    w0: __m512i,
    w1: __m512i,
    w2: __m512i,
    w3: __m512i,
    sc512_01: __m512i,
    sc512_23: __m512i,
    yb: &BlockQ8K,
    zero: __m512i,
) -> __m256i {
    // SAFETY: BlockQ8K::qs has 256 signed bytes.
    unsafe {
        let qp = yb.qs.as_ptr();
        let dp0 = dpbusd_epi32(zero, w0, _mm512_loadu_si512(qp as *const __m512i));
        let dp1 = dpbusd_epi32(zero, w1, _mm512_loadu_si512(qp.add(64) as *const __m512i));
        let a01 = _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc512_01);
        let dp2 = dpbusd_epi32(zero, w2, _mm512_loadu_si512(qp.add(128) as *const __m512i));
        let dp3 = dpbusd_epi32(zero, w3, _mm512_loadu_si512(qp.add(192) as *const __m512i));
        let acc = dpwssd_epi32(a01, _mm512_packs_epi32(dp2, dp3), sc512_23);
        fold512_to_256(acc)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller verified Cascade Lake AVX-512BW+VNNI+F16C and valid slice/acc bounds.
unsafe fn q45_accum_tile_m(
    w0: __m512i,
    w1: __m512i,
    w2: __m512i,
    w3: __m512i,
    sc512_01: __m512i,
    sc512_23: __m512i,
    m16: __m256i,
    d: f32,
    dmin: f32,
    x_q8k: &[BlockQ8K],
    nb: usize,
    bi: usize,
    tok_indices: Option<&[usize]>,
    tok0: usize,
    tile_m: usize,
    acc_r: &mut [f32; MT_TILE],
) {
    // SAFETY: Caller guarantees tok0 + tile_m <= m and valid x_q8k indexing.
    unsafe {
        let zero = _mm512_setzero_si512();
        let vd4 = _mm_set1_ps(d);
        let vdmin4 = _mm_set1_ps(dmin);
        let mut t = 0usize;
        while t + 4 <= tile_m {
            let yb0 = get_q8k_block(x_q8k, nb, bi, tok_indices, tok0 + t);
            let yb1_p = get_q8k_block(x_q8k, nb, bi, tok_indices, tok0 + t + 1) as *const BlockQ8K;
            let yb2_p = get_q8k_block(x_q8k, nb, bi, tok_indices, tok0 + t + 2) as *const BlockQ8K;
            let yb3_p = get_q8k_block(x_q8k, nb, bi, tok_indices, tok0 + t + 3) as *const BlockQ8K;

            let mn0 = _mm256_madd_epi16(m16, _mm256_loadu_si256(yb0.bsums.as_ptr() as *const __m256i));
            let mn1 = _mm256_madd_epi16(
                m16,
                _mm256_loadu_si256((*yb1_p).bsums.as_ptr() as *const __m256i),
            );
            let mn2 = _mm256_madd_epi16(
                m16,
                _mm256_loadu_si256((*yb2_p).bsums.as_ptr() as *const __m256i),
            );
            let mn3 = _mm256_madd_epi16(
                m16,
                _mm256_loadu_si256((*yb3_p).bsums.as_ptr() as *const __m256i),
            );
            let min4 = hsum256_4x_epi32(mn0, mn1, mn2, mn3);

            let p0 = q45_eval_pos256(w0, w1, w2, w3, sc512_01, sc512_23, yb0, zero);
            let yb1_p = fence_ptr!(p0, yb1_p);
            let p1 = q45_eval_pos256(w0, w1, w2, w3, sc512_01, sc512_23, &*yb1_p, zero);
            let yb2_p = fence_ptr!(p1, yb2_p);
            let p2 = q45_eval_pos256(w0, w1, w2, w3, sc512_01, sc512_23, &*yb2_p, zero);
            let yb3_p = fence_ptr!(p2, yb3_p);
            let p3 = q45_eval_pos256(w0, w1, w2, w3, sc512_01, sc512_23, &*yb3_p, zero);

            let pos4 = hsum256_4x_epi32(p0, p1, p2, p3);
            let yd4 = _mm_set_ps((*yb3_p).d, (*yb2_p).d, (*yb1_p).d, yb0.d);
            let mut a4 = _mm_loadu_ps(acc_r.as_ptr().add(t));
            a4 = _mm_fmadd_ps(_mm_mul_ps(vd4, yd4), _mm_cvtepi32_ps(pos4), a4);
            a4 = _mm_fnmadd_ps(_mm_mul_ps(vdmin4, yd4), _mm_cvtepi32_ps(min4), a4);
            _mm_storeu_ps(acc_r.as_mut_ptr().add(t), a4);
            t += 4;
        }
        while t < tile_m {
            let yb = get_q8k_block(x_q8k, nb, bi, tok_indices, tok0 + t);
            let p = q45_eval_pos256(w0, w1, w2, w3, sc512_01, sc512_23, yb, zero);
            let mn = _mm256_madd_epi16(m16, _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i));
            let sp = hsum256_epi32(p) as f32;
            let sm = hsum256_epi32(mn) as f32;
            let mut a = acc_r[t];
            a = (d * yb.d).mul_add(sp, a);
            a = (-(dmin * yb.d)).mul_add(sm, a);
            acc_r[t] = a;
            t += 1;
        }
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
// SAFETY: Caller verified Cascade Lake AVX-512BW+VNNI+F16C and exact r4_bytes/x_q8k/out_ptr bounds.
pub unsafe fn matmul_q4_k_r4_rows_m1(
    r4_bytes: &[u8],
    rows: usize,
    nb: usize,
    rg_start: usize,
    rg_end: usize,
    x_q8k: &[BlockQ8K],
    out_ptr: *mut f32,
) {
    // SAFETY: Caller guarantees rg_end <= r4_n_groups(rows), r4_bytes/x_q8k/out_ptr cover all accessed indices.
    unsafe {
        let c = q45_consts();
        let base_ptr = r4_bytes.as_ptr();
        for rg in rg_start..rg_end {
            let r_base = rg * R4_GROUP;
            let mut acc4 = _mm_setzero_ps();
            for bi in 0..nb {
                let blk = base_ptr.add((rg * nb + bi) * BLOCK_Q4_K_R4_BYTES);
                if bi + 2 < nb {
                    prefetch_r4_t0::<BLOCK_Q4_K_R4_BYTES>(
                        base_ptr.add((rg * nb + bi + 2) * BLOCK_Q4_K_R4_BYTES),
                    );
                } else if rg + 1 < rg_end {
                    let ni = bi + 2 - nb;
                    if ni < nb {
                        prefetch_r4_t0::<BLOCK_Q4_K_R4_BYTES>(
                            base_ptr.add(((rg + 1) * nb + ni) * BLOCK_Q4_K_R4_BYTES),
                        );
                    }
                }
                let yb = x_q8k.get_unchecked(bi);
                let qp = yb.qs.as_ptr();
                let q0 = _mm512_loadu_si512(qp as *const __m512i);
                let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                let bs16 = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);

                let (p0, mn0) = q4_k_row_dot256(blk.add(16), blk.add(64), q0, q1, q2, q3, bs16, &c);
                let b1 = fence_ptr!(p0, blk);
                let (p1, mn1) = q4_k_row_dot256(b1.add(28), b1.add(192), q0, q1, q2, q3, bs16, &c);
                let b2 = fence_ptr!(p1, b1);
                let (p2, mn2) = q4_k_row_dot256(b2.add(40), b2.add(320), q0, q1, q2, q3, bs16, &c);
                let b3 = fence_ptr!(p2, b2);
                let (p3, mn3) = q4_k_row_dot256(b3.add(52), b3.add(448), q0, q1, q2, q3, bs16, &c);

                let pos4 = hsum256_4x_epi32(p0, p1, p2, p3);
                let min4 = hsum256_4x_epi32(mn0, mn1, mn2, mn3);
                let d4 = f16x4_to_f32(b3);
                let dmin4 = f16x4_to_f32(b3.add(8));
                let yd4 = _mm_set1_ps(yb.d);
                acc4 = _mm_fmadd_ps(_mm_mul_ps(d4, yd4), _mm_cvtepi32_ps(pos4), acc4);
                acc4 = _mm_fnmadd_ps(_mm_mul_ps(dmin4, yd4), _mm_cvtepi32_ps(min4), acc4);
            }
            store_r4_m1(out_ptr, r_base, rows, acc4);
        }
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller verified Cascade Lake AVX-512BW+VNNI+F16C and exact slice/pointer bounds.
pub unsafe fn matmul_q4_k_r4_rows_mt(
    r4_bytes: &[u8],
    rows: usize,
    nb: usize,
    rg_start: usize,
    rg_end: usize,
    x_q8k: &[BlockQ8K],
    tok_indices: Option<&[usize]>,
    m: usize,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    // SAFETY: Caller guarantees bounds for r4_bytes, x_q8k, tok_indices, and out_ptr.
    unsafe {
        let c = q45_consts();
        let base_ptr = r4_bytes.as_ptr();
        let mut tok0 = 0usize;
        while tok0 < m {
            let tile_m = (m - tok0).min(MT_TILE);
            for rg in rg_start..rg_end {
                let r_base = rg * R4_GROUP;
                let valid_r = rows.saturating_sub(r_base).min(R4_GROUP);
                let mut acc = [[0.0f32; MT_TILE]; R4_GROUP];
                for bi in 0..nb {
                    let blk = base_ptr.add((rg * nb + bi) * BLOCK_Q4_K_R4_BYTES);
                    if bi + 2 < nb {
                        prefetch_r4_t0::<BLOCK_Q4_K_R4_BYTES>(
                            base_ptr.add((rg * nb + bi + 2) * BLOCK_Q4_K_R4_BYTES),
                        );
                    } else if rg + 1 < rg_end {
                        let ni = bi + 2 - nb;
                        if ni < nb {
                            prefetch_r4_t0::<BLOCK_Q4_K_R4_BYTES>(
                                base_ptr.add(((rg + 1) * nb + ni) * BLOCK_Q4_K_R4_BYTES),
                            );
                        }
                    }
                    for r in 0..valid_r {
                        let d = f16_to_f32_hw((blk.add(r * 2) as *const u16).read_unaligned());
                        let dmin =
                            f16_to_f32_hw((blk.add(8 + r * 2) as *const u16).read_unaligned());
                        let (sc512_01, sc512_23, m16) =
                            unpack_q45_scales_mins(blk.add(16 + r * 12), c.sc_idx01, c.sc_idx23);
                        let (w0, w1, w2, w3) =
                            decode_q4_k_u4_256(blk.add(64 + r * 128), c.m0f_256);
                        q45_accum_tile_m(
                            w0,
                            w1,
                            w2,
                            w3,
                            sc512_01,
                            sc512_23,
                            m16,
                            d,
                            dmin,
                            x_q8k,
                            nb,
                            bi,
                            tok_indices,
                            tok0,
                            tile_m,
                            &mut acc[r],
                        );
                    }
                }
                store_r4_mt_tile(out_ptr, out_stride, tok0, tile_m, r_base, valid_r, &acc);
            }
            tok0 += tile_m;
        }
    }
}

#[derive(Clone, Copy)]
struct Q5kConsts {
    sc: Q45ScConsts,
    v16_512: __m512i,
    hm_m01: __m512i,
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
fn q5k_consts() -> Q5kConsts {
    Q5kConsts {
        sc: q45_consts(),
        v16_512: _mm512_set1_epi8(16),
        hm_m01: _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_set1_epi8(0x01)),
            _mm256_set1_epi8(0x02),
            1,
        ),
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller guarantees sc_ptr (12 B), qh_ptr (32 B), and qs_ptr (128 B) are readable.
unsafe fn q5_k_row_dot256(
    sc_ptr: *const u8,
    qh_ptr: *const u8,
    qs_ptr: *const u8,
    q0: __m512i,
    q1: __m512i,
    q2: __m512i,
    q3: __m512i,
    bs16: __m256i,
    c: &Q5kConsts,
) -> (__m256i, __m256i) {
    // SAFETY: Caller guarantees valid Q5_K scales (12 B), qh (32 B), and qs (128 B).
    unsafe {
        let (sc512_01, sc512_23, m16) =
            unpack_q45_scales_mins(sc_ptr, c.sc.sc_idx01, c.sc.sc_idx23);
        let min256 = _mm256_madd_epi16(m16, bs16);

        let qh32 = _mm256_loadu_si256(qh_ptr as *const __m256i);
        let qh64 = _mm512_inserti64x4(_mm512_castsi256_si512(qh32), qh32, 1);

        let b0 = _mm256_loadu_si256(qs_ptr as *const __m256i);
        let q4_0 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(b0, c.sc.m0f_256)),
            _mm256_and_si256(_mm256_srli_epi16(b0, 4), c.sc.m0f_256),
            1,
        );
        let w0 = _mm512_mask_add_epi8(
            q4_0,
            _mm512_test_epi8_mask(qh64, c.hm_m01),
            q4_0,
            c.v16_512,
        );
        let dp0 = dpbusd_epi32(c.sc.zero, w0, q0);

        let b1 = _mm256_loadu_si256(qs_ptr.add(32) as *const __m256i);
        let q4_1 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(b1, c.sc.m0f_256)),
            _mm256_and_si256(_mm256_srli_epi16(b1, 4), c.sc.m0f_256),
            1,
        );
        let w1 = _mm512_mask_add_epi8(
            q4_1,
            _mm512_test_epi8_mask(_mm512_srli_epi16(qh64, 2), c.hm_m01),
            q4_1,
            c.v16_512,
        );
        let dp1 = dpbusd_epi32(c.sc.zero, w1, q1);
        let a01 = _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc512_01);

        let b2 = _mm256_loadu_si256(qs_ptr.add(64) as *const __m256i);
        let q4_2 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(b2, c.sc.m0f_256)),
            _mm256_and_si256(_mm256_srli_epi16(b2, 4), c.sc.m0f_256),
            1,
        );
        let w2 = _mm512_mask_add_epi8(
            q4_2,
            _mm512_test_epi8_mask(_mm512_srli_epi16(qh64, 4), c.hm_m01),
            q4_2,
            c.v16_512,
        );
        let dp2 = dpbusd_epi32(c.sc.zero, w2, q2);

        let b3 = _mm256_loadu_si256(qs_ptr.add(96) as *const __m256i);
        let q4_3 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(b3, c.sc.m0f_256)),
            _mm256_and_si256(_mm256_srli_epi16(b3, 4), c.sc.m0f_256),
            1,
        );
        let w3 = _mm512_mask_add_epi8(
            q4_3,
            _mm512_test_epi8_mask(_mm512_srli_epi16(qh64, 6), c.hm_m01),
            q4_3,
            c.v16_512,
        );
        let dp3 = dpbusd_epi32(c.sc.zero, w3, q3);
        let acc = dpwssd_epi32(a01, _mm512_packs_epi32(dp2, dp3), sc512_23);

        (fold512_to_256(acc), min256)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
// SAFETY: Caller guarantees qh_ptr (32 B) and qs_ptr (128 B) are readable.
unsafe fn decode_q5_k_u5_256(
    qh_ptr: *const u8,
    qs_ptr: *const u8,
    c: &Q5kConsts,
) -> (__m512i, __m512i, __m512i, __m512i) {
    // SAFETY: Caller guarantees valid qh (32 B) and qs (128 B).
    unsafe {
        let qh32 = _mm256_loadu_si256(qh_ptr as *const __m256i);
        let qh64 = _mm512_inserti64x4(_mm512_castsi256_si512(qh32), qh32, 1);

        let b0 = _mm256_loadu_si256(qs_ptr as *const __m256i);
        let q4_0 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(b0, c.sc.m0f_256)),
            _mm256_and_si256(_mm256_srli_epi16(b0, 4), c.sc.m0f_256),
            1,
        );
        let w0 = _mm512_mask_add_epi8(
            q4_0,
            _mm512_test_epi8_mask(qh64, c.hm_m01),
            q4_0,
            c.v16_512,
        );

        let b1 = _mm256_loadu_si256(qs_ptr.add(32) as *const __m256i);
        let q4_1 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(b1, c.sc.m0f_256)),
            _mm256_and_si256(_mm256_srli_epi16(b1, 4), c.sc.m0f_256),
            1,
        );
        let w1 = _mm512_mask_add_epi8(
            q4_1,
            _mm512_test_epi8_mask(_mm512_srli_epi16(qh64, 2), c.hm_m01),
            q4_1,
            c.v16_512,
        );

        let b2 = _mm256_loadu_si256(qs_ptr.add(64) as *const __m256i);
        let q4_2 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(b2, c.sc.m0f_256)),
            _mm256_and_si256(_mm256_srli_epi16(b2, 4), c.sc.m0f_256),
            1,
        );
        let w2 = _mm512_mask_add_epi8(
            q4_2,
            _mm512_test_epi8_mask(_mm512_srli_epi16(qh64, 4), c.hm_m01),
            q4_2,
            c.v16_512,
        );

        let b3 = _mm256_loadu_si256(qs_ptr.add(96) as *const __m256i);
        let q4_3 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(b3, c.sc.m0f_256)),
            _mm256_and_si256(_mm256_srli_epi16(b3, 4), c.sc.m0f_256),
            1,
        );
        let w3 = _mm512_mask_add_epi8(
            q4_3,
            _mm512_test_epi8_mask(_mm512_srli_epi16(qh64, 6), c.hm_m01),
            q4_3,
            c.v16_512,
        );

        (w0, w1, w2, w3)
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
// SAFETY: Caller verified Cascade Lake AVX-512BW+VNNI+F16C and exact r4_bytes/x_q8k/out_ptr bounds.
pub unsafe fn matmul_q5_k_r4_rows_m1(
    r4_bytes: &[u8],
    rows: usize,
    nb: usize,
    rg_start: usize,
    rg_end: usize,
    x_q8k: &[BlockQ8K],
    out_ptr: *mut f32,
) {
    // SAFETY: Caller guarantees rg_end <= r4_n_groups(rows) and slice/pointer bounds.
    unsafe {
        let c = q5k_consts();
        let base_ptr = r4_bytes.as_ptr();
        for rg in rg_start..rg_end {
            let r_base = rg * R4_GROUP;
            let mut acc4 = _mm_setzero_ps();
            for bi in 0..nb {
                let blk = base_ptr.add((rg * nb + bi) * BLOCK_Q5_K_R4_BYTES);
                if bi + 2 < nb {
                    prefetch_r4_t0::<BLOCK_Q5_K_R4_BYTES>(
                        base_ptr.add((rg * nb + bi + 2) * BLOCK_Q5_K_R4_BYTES),
                    );
                } else if rg + 1 < rg_end {
                    let ni = bi + 2 - nb;
                    if ni < nb {
                        prefetch_r4_t0::<BLOCK_Q5_K_R4_BYTES>(
                            base_ptr.add(((rg + 1) * nb + ni) * BLOCK_Q5_K_R4_BYTES),
                        );
                    }
                }
                let yb = x_q8k.get_unchecked(bi);
                let qp = yb.qs.as_ptr();
                let q0 = _mm512_loadu_si512(qp as *const __m512i);
                let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                let bs16 = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);

                let (p0, mn0) = q5_k_row_dot256(
                    blk.add(16),
                    blk.add(64),
                    blk.add(192),
                    q0,
                    q1,
                    q2,
                    q3,
                    bs16,
                    &c,
                );
                let b1 = fence_ptr!(p0, blk);
                let (p1, mn1) = q5_k_row_dot256(
                    b1.add(28),
                    b1.add(96),
                    b1.add(320),
                    q0,
                    q1,
                    q2,
                    q3,
                    bs16,
                    &c,
                );
                let b2 = fence_ptr!(p1, b1);
                let (p2, mn2) = q5_k_row_dot256(
                    b2.add(40),
                    b2.add(128),
                    b2.add(448),
                    q0,
                    q1,
                    q2,
                    q3,
                    bs16,
                    &c,
                );
                let b3 = fence_ptr!(p2, b2);
                let (p3, mn3) = q5_k_row_dot256(
                    b3.add(52),
                    b3.add(160),
                    b3.add(576),
                    q0,
                    q1,
                    q2,
                    q3,
                    bs16,
                    &c,
                );

                let pos4 = hsum256_4x_epi32(p0, p1, p2, p3);
                let min4 = hsum256_4x_epi32(mn0, mn1, mn2, mn3);
                let d4 = f16x4_to_f32(b3);
                let dmin4 = f16x4_to_f32(b3.add(8));
                let yd4 = _mm_set1_ps(yb.d);
                acc4 = _mm_fmadd_ps(_mm_mul_ps(d4, yd4), _mm_cvtepi32_ps(pos4), acc4);
                acc4 = _mm_fnmadd_ps(_mm_mul_ps(dmin4, yd4), _mm_cvtepi32_ps(min4), acc4);
            }
            store_r4_m1(out_ptr, r_base, rows, acc4);
        }
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller verified Cascade Lake AVX-512BW+VNNI+F16C and exact slice/pointer bounds.
pub unsafe fn matmul_q5_k_r4_rows_mt(
    r4_bytes: &[u8],
    rows: usize,
    nb: usize,
    rg_start: usize,
    rg_end: usize,
    x_q8k: &[BlockQ8K],
    tok_indices: Option<&[usize]>,
    m: usize,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    // SAFETY: Caller guarantees bounds for r4_bytes, x_q8k, tok_indices, and out_ptr.
    unsafe {
        let c = q5k_consts();
        let base_ptr = r4_bytes.as_ptr();
        let mut tok0 = 0usize;
        while tok0 < m {
            let tile_m = (m - tok0).min(MT_TILE);
            for rg in rg_start..rg_end {
                let r_base = rg * R4_GROUP;
                let valid_r = rows.saturating_sub(r_base).min(R4_GROUP);
                let mut acc = [[0.0f32; MT_TILE]; R4_GROUP];
                for bi in 0..nb {
                    let blk = base_ptr.add((rg * nb + bi) * BLOCK_Q5_K_R4_BYTES);
                    if bi + 2 < nb {
                        prefetch_r4_t0::<BLOCK_Q5_K_R4_BYTES>(
                            base_ptr.add((rg * nb + bi + 2) * BLOCK_Q5_K_R4_BYTES),
                        );
                    } else if rg + 1 < rg_end {
                        let ni = bi + 2 - nb;
                        if ni < nb {
                            prefetch_r4_t0::<BLOCK_Q5_K_R4_BYTES>(
                                base_ptr.add(((rg + 1) * nb + ni) * BLOCK_Q5_K_R4_BYTES),
                            );
                        }
                    }
                    for r in 0..valid_r {
                        let d = f16_to_f32_hw((blk.add(r * 2) as *const u16).read_unaligned());
                        let dmin =
                            f16_to_f32_hw((blk.add(8 + r * 2) as *const u16).read_unaligned());
                        let (sc512_01, sc512_23, m16) = unpack_q45_scales_mins(
                            blk.add(16 + r * 12),
                            c.sc.sc_idx01,
                            c.sc.sc_idx23,
                        );
                        let (w0, w1, w2, w3) =
                            decode_q5_k_u5_256(blk.add(64 + r * 32), blk.add(192 + r * 128), &c);
                        q45_accum_tile_m(
                            w0,
                            w1,
                            w2,
                            w3,
                            sc512_01,
                            sc512_23,
                            m16,
                            d,
                            dmin,
                            x_q8k,
                            nb,
                            bi,
                            tok_indices,
                            tok0,
                            tile_m,
                            &mut acc[r],
                        );
                    }
                }
                store_r4_mt_tile(out_ptr, out_stride, tok0, tile_m, r_base, valid_r, &acc);
            }
            tok0 += tile_m;
        }
    }
}

#[derive(Clone, Copy)]
struct Q6kConsts {
    zero: __m512i,
    m0f_512: __m512i,
    m30_512: __m512i,
    sc_idx01: __m512i,
    sc_idx23: __m512i,
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
fn q6k_consts() -> Q6kConsts {
    // SAFETY: Q6K_SC_IDX01 and Q6K_SC_IDX23 are static 64-byte aligned 64-byte arrays.
    let (sc_idx01, sc_idx23) = unsafe {
        (
            _mm512_load_si512(Q6K_SC_IDX01.0.as_ptr() as *const __m512i),
            _mm512_load_si512(Q6K_SC_IDX23.0.as_ptr() as *const __m512i),
        )
    };
    Q6kConsts {
        zero: _mm512_setzero_si512(),
        m0f_512: _mm512_set1_epi8(0x0f),
        m30_512: _mm512_set1_epi8(0x30),
        sc_idx01,
        sc_idx23,
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
// SAFETY: Caller guarantees sc_ptr points to 16 readable signed i8 scale bytes.
unsafe fn unpack_q6_k_scales(sc_ptr: *const u8, c: &Q6kConsts) -> (__m256i, __m512i, __m512i) {
    // SAFETY: Caller guarantees 16 readable bytes at sc_ptr.
    unsafe {
        let sc16_i16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(sc_ptr as *const __m128i));
        let sc_z = _mm512_castsi256_si512(sc16_i16);
        let sc512_01 = _mm512_permutexvar_epi16(c.sc_idx01, sc_z);
        let sc512_23 = _mm512_permutexvar_epi16(c.sc_idx23, sc_z);
        (sc16_i16, sc512_01, sc512_23)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
// SAFETY: Caller guarantees qh_ptr (64 B) and ql_ptr (128 B) are readable.
unsafe fn decode_q6_k_u6_256(
    qh_ptr: *const u8,
    ql_ptr: *const u8,
    c: &Q6kConsts,
) -> (__m512i, __m512i, __m512i, __m512i) {
    // SAFETY: Caller guarantees valid qh (64 B) and ql (128 B).
    unsafe {
        let ql64_0 = _mm512_loadu_si512(ql_ptr as *const __m512i);
        let qh32_0 = _mm256_loadu_si256(qh_ptr as *const __m256i);
        let h_lo_0 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_slli_epi16(qh32_0, 4)),
            _mm256_slli_epi16(qh32_0, 2),
            1,
        );
        let w0 = _mm512_or_si512(
            _mm512_and_si512(ql64_0, c.m0f_512),
            _mm512_and_si512(h_lo_0, c.m30_512),
        );
        let h_hi_0 = _mm512_inserti64x4(
            _mm512_castsi256_si512(qh32_0),
            _mm256_srli_epi16(qh32_0, 2),
            1,
        );
        let w1 = _mm512_or_si512(
            _mm512_and_si512(_mm512_srli_epi16(ql64_0, 4), c.m0f_512),
            _mm512_and_si512(h_hi_0, c.m30_512),
        );

        let ql64_1 = _mm512_loadu_si512(ql_ptr.add(64) as *const __m512i);
        let qh32_1 = _mm256_loadu_si256(qh_ptr.add(32) as *const __m256i);
        let h_lo_1 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_slli_epi16(qh32_1, 4)),
            _mm256_slli_epi16(qh32_1, 2),
            1,
        );
        let w2 = _mm512_or_si512(
            _mm512_and_si512(ql64_1, c.m0f_512),
            _mm512_and_si512(h_lo_1, c.m30_512),
        );
        let h_hi_1 = _mm512_inserti64x4(
            _mm512_castsi256_si512(qh32_1),
            _mm256_srli_epi16(qh32_1, 2),
            1,
        );
        let w3 = _mm512_or_si512(
            _mm512_and_si512(_mm512_srli_epi16(ql64_1, 4), c.m0f_512),
            _mm512_and_si512(h_hi_1, c.m30_512),
        );

        (w0, w1, w2, w3)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller guarantees sc_ptr (16 B), qh_ptr (64 B), and ql_ptr (128 B) are readable.
unsafe fn q6_k_row_dot256(
    sc_ptr: *const u8,
    qh_ptr: *const u8,
    ql_ptr: *const u8,
    q0: __m512i,
    q1: __m512i,
    q2: __m512i,
    q3: __m512i,
    bs16: __m256i,
    c: &Q6kConsts,
) -> __m256i {
    // SAFETY: Caller guarantees valid Q6_K scales/qh/ql bytes.
    unsafe {
        let (sc16_i16, sc512_01, sc512_23) = unpack_q6_k_scales(sc_ptr, c);
        let bias256 = _mm256_slli_epi32(_mm256_madd_epi16(sc16_i16, bs16), 5);

        let ql64_0 = _mm512_loadu_si512(ql_ptr as *const __m512i);
        let qh32_0 = _mm256_loadu_si256(qh_ptr as *const __m256i);
        let h_lo_0 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_slli_epi16(qh32_0, 4)),
            _mm256_slli_epi16(qh32_0, 2),
            1,
        );
        let w0 = _mm512_or_si512(
            _mm512_and_si512(ql64_0, c.m0f_512),
            _mm512_and_si512(h_lo_0, c.m30_512),
        );
        let dp0 = dpbusd_epi32(c.zero, w0, q0);

        let h_hi_0 = _mm512_inserti64x4(
            _mm512_castsi256_si512(qh32_0),
            _mm256_srli_epi16(qh32_0, 2),
            1,
        );
        let w1 = _mm512_or_si512(
            _mm512_and_si512(_mm512_srli_epi16(ql64_0, 4), c.m0f_512),
            _mm512_and_si512(h_hi_0, c.m30_512),
        );
        let dp1 = dpbusd_epi32(c.zero, w1, q1);
        let a01 = _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc512_01);

        let ql64_1 = _mm512_loadu_si512(ql_ptr.add(64) as *const __m512i);
        let qh32_1 = _mm256_loadu_si256(qh_ptr.add(32) as *const __m256i);
        let h_lo_1 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_slli_epi16(qh32_1, 4)),
            _mm256_slli_epi16(qh32_1, 2),
            1,
        );
        let w2 = _mm512_or_si512(
            _mm512_and_si512(ql64_1, c.m0f_512),
            _mm512_and_si512(h_lo_1, c.m30_512),
        );
        let dp2 = dpbusd_epi32(c.zero, w2, q2);

        let h_hi_1 = _mm512_inserti64x4(
            _mm512_castsi256_si512(qh32_1),
            _mm256_srli_epi16(qh32_1, 2),
            1,
        );
        let w3 = _mm512_or_si512(
            _mm512_and_si512(_mm512_srli_epi16(ql64_1, 4), c.m0f_512),
            _mm512_and_si512(h_hi_1, c.m30_512),
        );
        let dp3 = dpbusd_epi32(c.zero, w3, q3);
        let acc = dpwssd_epi32(a01, _mm512_packs_epi32(dp2, dp3), sc512_23);

        _mm256_sub_epi32(fold512_to_256(acc), bias256)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller guarantees valid decoded Q6_K vectors and BlockQ8K reference.
unsafe fn q6_k_eval_token256(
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
    // SAFETY: BlockQ8K::qs spans 256 signed bytes and bsums spans 16 i16 values.
    unsafe {
        let qp = yb.qs.as_ptr();
        let dp0 = dpbusd_epi32(zero, w0, _mm512_loadu_si512(qp as *const __m512i));
        let dp1 = dpbusd_epi32(zero, w1, _mm512_loadu_si512(qp.add(64) as *const __m512i));
        let a01 = _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc512_01);
        let dp2 = dpbusd_epi32(zero, w2, _mm512_loadu_si512(qp.add(128) as *const __m512i));
        let dp3 = dpbusd_epi32(zero, w3, _mm512_loadu_si512(qp.add(192) as *const __m512i));
        let acc = dpwssd_epi32(a01, _mm512_packs_epi32(dp2, dp3), sc512_23);
        let bs16 = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);
        let bias256 = _mm256_slli_epi32(_mm256_madd_epi16(sc16_i16, bs16), 5);
        _mm256_sub_epi32(fold512_to_256(acc), bias256)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller verified Cascade Lake AVX-512BW+VNNI+F16C and valid slice/acc bounds.
unsafe fn q6_k_accum_tile_m(
    w0: __m512i,
    w1: __m512i,
    w2: __m512i,
    w3: __m512i,
    sc16_i16: __m256i,
    sc512_01: __m512i,
    sc512_23: __m512i,
    d: f32,
    x_q8k: &[BlockQ8K],
    nb: usize,
    bi: usize,
    tok_indices: Option<&[usize]>,
    tok0: usize,
    tile_m: usize,
    acc_r: &mut [f32; MT_TILE],
) {
    // SAFETY: Caller guarantees tok0 + tile_m <= m and valid x_q8k indexing.
    unsafe {
        let zero = _mm512_setzero_si512();
        let vd4 = _mm_set1_ps(d);
        let mut t = 0usize;
        while t + 4 <= tile_m {
            let yb0 = get_q8k_block(x_q8k, nb, bi, tok_indices, tok0 + t);
            let yb1_p = get_q8k_block(x_q8k, nb, bi, tok_indices, tok0 + t + 1) as *const BlockQ8K;
            let yb2_p = get_q8k_block(x_q8k, nb, bi, tok_indices, tok0 + t + 2) as *const BlockQ8K;
            let yb3_p = get_q8k_block(x_q8k, nb, bi, tok_indices, tok0 + t + 3) as *const BlockQ8K;

            let s0 = q6_k_eval_token256(w0, w1, w2, w3, sc16_i16, sc512_01, sc512_23, yb0, zero);
            let yb1_p = fence_ptr!(s0, yb1_p);
            let s1 =
                q6_k_eval_token256(w0, w1, w2, w3, sc16_i16, sc512_01, sc512_23, &*yb1_p, zero);
            let yb2_p = fence_ptr!(s1, yb2_p);
            let s2 =
                q6_k_eval_token256(w0, w1, w2, w3, sc16_i16, sc512_01, sc512_23, &*yb2_p, zero);
            let yb3_p = fence_ptr!(s2, yb3_p);
            let s3 =
                q6_k_eval_token256(w0, w1, w2, w3, sc16_i16, sc512_01, sc512_23, &*yb3_p, zero);

            let tot4 = hsum256_4x_epi32(s0, s1, s2, s3);
            let yd4 = _mm_set_ps((*yb3_p).d, (*yb2_p).d, (*yb1_p).d, yb0.d);
            let a4 = _mm_loadu_ps(acc_r.as_ptr().add(t));
            _mm_storeu_ps(
                acc_r.as_mut_ptr().add(t),
                _mm_fmadd_ps(_mm_mul_ps(vd4, yd4), _mm_cvtepi32_ps(tot4), a4),
            );
            t += 4;
        }
        while t < tile_m {
            let yb = get_q8k_block(x_q8k, nb, bi, tok_indices, tok0 + t);
            let s = q6_k_eval_token256(w0, w1, w2, w3, sc16_i16, sc512_01, sc512_23, yb, zero);
            acc_r[t] = (d * yb.d).mul_add(hsum256_epi32(s) as f32, acc_r[t]);
            t += 1;
        }
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
// SAFETY: Caller verified Cascade Lake AVX-512BW+VNNI+F16C and exact r4_bytes/x_q8k/out_ptr bounds.
pub unsafe fn matmul_q6_k_r4_rows_m1(
    r4_bytes: &[u8],
    rows: usize,
    nb: usize,
    rg_start: usize,
    rg_end: usize,
    x_q8k: &[BlockQ8K],
    out_ptr: *mut f32,
) {
    // SAFETY: Caller guarantees rg_end <= r4_n_groups(rows) and slice/pointer bounds.
    unsafe {
        let c = q6k_consts();
        let base_ptr = r4_bytes.as_ptr();
        for rg in rg_start..rg_end {
            let r_base = rg * R4_GROUP;
            let mut acc4 = _mm_setzero_ps();
            for bi in 0..nb {
                let blk = base_ptr.add((rg * nb + bi) * BLOCK_Q6_K_R4_BYTES);
                if bi + 2 < nb {
                    prefetch_r4_t0::<BLOCK_Q6_K_R4_BYTES>(
                        base_ptr.add((rg * nb + bi + 2) * BLOCK_Q6_K_R4_BYTES),
                    );
                } else if rg + 1 < rg_end {
                    let ni = bi + 2 - nb;
                    if ni < nb {
                        prefetch_r4_t0::<BLOCK_Q6_K_R4_BYTES>(
                            base_ptr.add(((rg + 1) * nb + ni) * BLOCK_Q6_K_R4_BYTES),
                        );
                    }
                }
                let yb = x_q8k.get_unchecked(bi);
                let qp = yb.qs.as_ptr();
                let q0 = _mm512_loadu_si512(qp as *const __m512i);
                let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                let bs16 = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);

                let a0 = q6_k_row_dot256(
                    blk.add(8),
                    blk.add(72),
                    blk.add(328),
                    q0,
                    q1,
                    q2,
                    q3,
                    bs16,
                    &c,
                );
                let b1 = fence_ptr!(a0, blk);
                let a1 = q6_k_row_dot256(
                    b1.add(24),
                    b1.add(136),
                    b1.add(456),
                    q0,
                    q1,
                    q2,
                    q3,
                    bs16,
                    &c,
                );
                let b2 = fence_ptr!(a1, b1);
                let a2 = q6_k_row_dot256(
                    b2.add(40),
                    b2.add(200),
                    b2.add(584),
                    q0,
                    q1,
                    q2,
                    q3,
                    bs16,
                    &c,
                );
                let b3 = fence_ptr!(a2, b2);
                let a3 = q6_k_row_dot256(
                    b3.add(56),
                    b3.add(264),
                    b3.add(712),
                    q0,
                    q1,
                    q2,
                    q3,
                    bs16,
                    &c,
                );

                let s4 = hsum256_4x_epi32(a0, a1, a2, a3);
                let d4 = f16x4_to_f32(b3);
                acc4 = _mm_fmadd_ps(
                    _mm_mul_ps(d4, _mm_set1_ps(yb.d)),
                    _mm_cvtepi32_ps(s4),
                    acc4,
                );
            }
            store_r4_m1(out_ptr, r_base, rows, acc4);
        }
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller verified Cascade Lake AVX-512BW+VNNI+F16C and exact slice/pointer bounds.
pub unsafe fn matmul_q6_k_r4_rows_mt(
    r4_bytes: &[u8],
    rows: usize,
    nb: usize,
    rg_start: usize,
    rg_end: usize,
    x_q8k: &[BlockQ8K],
    tok_indices: Option<&[usize]>,
    m: usize,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    // SAFETY: Caller guarantees bounds for r4_bytes, x_q8k, tok_indices, and out_ptr.
    unsafe {
        let c = q6k_consts();
        let base_ptr = r4_bytes.as_ptr();
        let mut tok0 = 0usize;
        while tok0 < m {
            let tile_m = (m - tok0).min(MT_TILE);
            for rg in rg_start..rg_end {
                let r_base = rg * R4_GROUP;
                let valid_r = rows.saturating_sub(r_base).min(R4_GROUP);
                let mut acc = [[0.0f32; MT_TILE]; R4_GROUP];
                for bi in 0..nb {
                    let blk = base_ptr.add((rg * nb + bi) * BLOCK_Q6_K_R4_BYTES);
                    if bi + 2 < nb {
                        prefetch_r4_t0::<BLOCK_Q6_K_R4_BYTES>(
                            base_ptr.add((rg * nb + bi + 2) * BLOCK_Q6_K_R4_BYTES),
                        );
                    } else if rg + 1 < rg_end {
                        let ni = bi + 2 - nb;
                        if ni < nb {
                            prefetch_r4_t0::<BLOCK_Q6_K_R4_BYTES>(
                                base_ptr.add(((rg + 1) * nb + ni) * BLOCK_Q6_K_R4_BYTES),
                            );
                        }
                    }
                    for r in 0..valid_r {
                        let d = f16_to_f32_hw((blk.add(r * 2) as *const u16).read_unaligned());
                        let (sc16_i16, sc512_01, sc512_23) =
                            unpack_q6_k_scales(blk.add(8 + r * 16), &c);
                        let (w0, w1, w2, w3) =
                            decode_q6_k_u6_256(blk.add(72 + r * 64), blk.add(328 + r * 128), &c);
                        q6_k_accum_tile_m(
                            w0,
                            w1,
                            w2,
                            w3,
                            sc16_i16,
                            sc512_01,
                            sc512_23,
                            d,
                            x_q8k,
                            nb,
                            bi,
                            tok_indices,
                            tok0,
                            tile_m,
                            &mut acc[r],
                        );
                    }
                }
                store_r4_mt_tile(out_ptr, out_stride, tok0, tile_m, r_base, valid_r, &acc);
            }
            tok0 += tile_m;
        }
    }
}

#[derive(Clone, Copy)]
struct Iq4XsConsts {
    zero: __m512i,
    m0f_256: __m256i,
    lut512: __m512i,
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
fn iq4_xs_consts() -> Iq4XsConsts {
    // SAFETY: KVALUES_IQ4NL_BIASED_U8 is a static 16-byte array.
    let lut128 = unsafe { _mm_loadu_si128(KVALUES_IQ4NL_BIASED_U8.as_ptr() as *const __m128i) };
    Iq4XsConsts {
        zero: _mm512_setzero_si512(),
        m0f_256: _mm256_set1_epi8(0x0f),
        lut512: _mm512_broadcast_i32x4(lut128),
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
// SAFETY: Caller guarantees scales_l_ptr covers 4 readable bytes.
unsafe fn unpack_iq4_xs_scales(scales_h: u16, scales_l_ptr: *const u8) -> ([i32; 8], __m256i) {
    // SAFETY: Caller guarantees 4 readable bytes at scales_l_ptr.
    unsafe {
        let sl = (scales_l_ptr as *const u32).read_unaligned();
        let mut ls_i32 = [0i32; 8];
        let mut ls_i16 = [0i16; 8];
        for p in 0..4 {
            let b = ((sl >> (p * 8)) & 0xff) as u16;
            let ib0 = p * 2;
            let ib1 = ib0 + 1;
            let v0 = (((b & 0x0f) | (((scales_h >> (2 * ib0)) & 3) << 4)) as i32) - 32;
            let v1 = (((b >> 4) | (((scales_h >> (2 * ib1)) & 3) << 4)) as i32) - 32;
            ls_i32[ib0] = v0;
            ls_i32[ib1] = v1;
            ls_i16[ib0] = v0 as i16;
            ls_i16[ib1] = v1 as i16;
        }
        let ls8 = _mm_loadu_si128(ls_i16.as_ptr() as *const __m128i);
        let ls16 = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_unpacklo_epi16(ls8, ls8)),
            _mm_unpackhi_epi16(ls8, ls8),
            1,
        );
        (ls_i32, ls16)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
// SAFETY: Caller guarantees ptr covers 32 readable IQ4_XS qs bytes.
unsafe fn decode_iq4_xs_pair64(ptr: *const u8, c: &Iq4XsConsts) -> __m512i {
    // SAFETY: Caller guarantees 32 readable bytes at ptr.
    unsafe {
        let q32 = _mm256_loadu_si256(ptr as *const __m256i);
        let lo = _mm256_and_si256(q32, c.m0f_256);
        let hi = _mm256_and_si256(_mm256_srli_epi16(q32, 4), c.m0f_256);
        let nib64 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
        let shuf = _mm512_shuffle_epi8(c.lut512, nib64);
        _mm512_shuffle_i32x4::<0xD8>(shuf, shuf)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller guarantees scales_l_ptr (4 B) and qs_ptr (128 B) are readable.
unsafe fn iq4_xs_row_dot256(
    scales_h: u16,
    scales_l_ptr: *const u8,
    qs_ptr: *const u8,
    q0: __m512i,
    q1: __m512i,
    q2: __m512i,
    q3: __m512i,
    bs16: __m256i,
    c: &Iq4XsConsts,
) -> __m256i {
    // SAFETY: Caller guarantees valid IQ4_XS scales_l (4 B) and qs (128 B).
    unsafe {
        let (ls, ls16) = unpack_iq4_xs_scales(scales_h, scales_l_ptr);
        let bias256 = _mm256_slli_epi32(_mm256_madd_epi16(ls16, bs16), 7);

        let w0 = decode_iq4_xs_pair64(qs_ptr, c);
        let dp0 = dpbusd_epi32(c.zero, w0, q0);
        let s0 = _mm512_mask_set1_epi32(_mm512_set1_epi32(ls[0]), 0xff00, ls[1]);
        let mut acc = _mm512_mullo_epi32(dp0, s0);

        let w1 = decode_iq4_xs_pair64(qs_ptr.add(32), c);
        let dp1 = dpbusd_epi32(c.zero, w1, q1);
        let s1 = _mm512_mask_set1_epi32(_mm512_set1_epi32(ls[2]), 0xff00, ls[3]);
        acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(dp1, s1));

        let w2 = decode_iq4_xs_pair64(qs_ptr.add(64), c);
        let dp2 = dpbusd_epi32(c.zero, w2, q2);
        let s2 = _mm512_mask_set1_epi32(_mm512_set1_epi32(ls[4]), 0xff00, ls[5]);
        acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(dp2, s2));

        let w3 = decode_iq4_xs_pair64(qs_ptr.add(96), c);
        let dp3 = dpbusd_epi32(c.zero, w3, q3);
        let s3 = _mm512_mask_set1_epi32(_mm512_set1_epi32(ls[6]), 0xff00, ls[7]);
        acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(dp3, s3));

        _mm256_sub_epi32(fold512_to_256(acc), bias256)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller guarantees valid decoded IQ4_XS vectors and BlockQ8K reference.
unsafe fn iq4_xs_eval_token256(
    w0: __m512i,
    w1: __m512i,
    w2: __m512i,
    w3: __m512i,
    s0: __m512i,
    s1: __m512i,
    s2: __m512i,
    s3: __m512i,
    ls16: __m256i,
    yb: &BlockQ8K,
    zero: __m512i,
) -> __m256i {
    // SAFETY: BlockQ8K::qs spans 256 signed bytes and bsums spans 16 i16 values.
    unsafe {
        let qp = yb.qs.as_ptr();
        let dp0 = dpbusd_epi32(zero, w0, _mm512_loadu_si512(qp as *const __m512i));
        let mut acc = _mm512_mullo_epi32(dp0, s0);
        let dp1 = dpbusd_epi32(zero, w1, _mm512_loadu_si512(qp.add(64) as *const __m512i));
        acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(dp1, s1));
        let dp2 = dpbusd_epi32(zero, w2, _mm512_loadu_si512(qp.add(128) as *const __m512i));
        acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(dp2, s2));
        let dp3 = dpbusd_epi32(zero, w3, _mm512_loadu_si512(qp.add(192) as *const __m512i));
        acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(dp3, s3));
        let bs16 = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);
        let bias256 = _mm256_slli_epi32(_mm256_madd_epi16(ls16, bs16), 7);
        _mm256_sub_epi32(fold512_to_256(acc), bias256)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller verified Cascade Lake AVX-512BW+VNNI+F16C and valid slice/acc bounds.
unsafe fn iq4_xs_accum_tile_m(
    w0: __m512i,
    w1: __m512i,
    w2: __m512i,
    w3: __m512i,
    ls: &[i32; 8],
    ls16: __m256i,
    d: f32,
    x_q8k: &[BlockQ8K],
    nb: usize,
    bi: usize,
    tok_indices: Option<&[usize]>,
    tok0: usize,
    tile_m: usize,
    acc_r: &mut [f32; MT_TILE],
) {
    // SAFETY: Caller guarantees tok0 + tile_m <= m and valid x_q8k indexing.
    unsafe {
        let zero = _mm512_setzero_si512();
        let s0 = _mm512_mask_set1_epi32(_mm512_set1_epi32(ls[0]), 0xff00, ls[1]);
        let s1 = _mm512_mask_set1_epi32(_mm512_set1_epi32(ls[2]), 0xff00, ls[3]);
        let s2 = _mm512_mask_set1_epi32(_mm512_set1_epi32(ls[4]), 0xff00, ls[5]);
        let s3 = _mm512_mask_set1_epi32(_mm512_set1_epi32(ls[6]), 0xff00, ls[7]);
        let vd4 = _mm_set1_ps(d);
        let mut t = 0usize;
        while t + 4 <= tile_m {
            let yb0 = get_q8k_block(x_q8k, nb, bi, tok_indices, tok0 + t);
            let yb1_p = get_q8k_block(x_q8k, nb, bi, tok_indices, tok0 + t + 1) as *const BlockQ8K;
            let yb2_p = get_q8k_block(x_q8k, nb, bi, tok_indices, tok0 + t + 2) as *const BlockQ8K;
            let yb3_p = get_q8k_block(x_q8k, nb, bi, tok_indices, tok0 + t + 3) as *const BlockQ8K;

            let r0 = iq4_xs_eval_token256(w0, w1, w2, w3, s0, s1, s2, s3, ls16, yb0, zero);
            let yb1_p = fence_ptr!(r0, yb1_p);
            let r1 = iq4_xs_eval_token256(w0, w1, w2, w3, s0, s1, s2, s3, ls16, &*yb1_p, zero);
            let yb2_p = fence_ptr!(r1, yb2_p);
            let r2 = iq4_xs_eval_token256(w0, w1, w2, w3, s0, s1, s2, s3, ls16, &*yb2_p, zero);
            let yb3_p = fence_ptr!(r2, yb3_p);
            let r3 = iq4_xs_eval_token256(w0, w1, w2, w3, s0, s1, s2, s3, ls16, &*yb3_p, zero);

            let tot4 = hsum256_4x_epi32(r0, r1, r2, r3);
            let yd4 = _mm_set_ps((*yb3_p).d, (*yb2_p).d, (*yb1_p).d, yb0.d);
            let a4 = _mm_loadu_ps(acc_r.as_ptr().add(t));
            _mm_storeu_ps(
                acc_r.as_mut_ptr().add(t),
                _mm_fmadd_ps(_mm_mul_ps(vd4, yd4), _mm_cvtepi32_ps(tot4), a4),
            );
            t += 4;
        }
        while t < tile_m {
            let yb = get_q8k_block(x_q8k, nb, bi, tok_indices, tok0 + t);
            let r = iq4_xs_eval_token256(w0, w1, w2, w3, s0, s1, s2, s3, ls16, yb, zero);
            acc_r[t] = (d * yb.d).mul_add(hsum256_epi32(r) as f32, acc_r[t]);
            t += 1;
        }
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
// SAFETY: Caller verified Cascade Lake AVX-512BW+VNNI+F16C and exact r4_bytes/x_q8k/out_ptr bounds.
pub unsafe fn matmul_iq4_xs_r4_rows_m1(
    r4_bytes: &[u8],
    rows: usize,
    nb: usize,
    rg_start: usize,
    rg_end: usize,
    x_q8k: &[BlockQ8K],
    out_ptr: *mut f32,
) {
    // SAFETY: Caller guarantees rg_end <= r4_n_groups(rows) and slice/pointer bounds.
    unsafe {
        let c = iq4_xs_consts();
        let base_ptr = r4_bytes.as_ptr();
        for rg in rg_start..rg_end {
            let r_base = rg * R4_GROUP;
            let mut acc4 = _mm_setzero_ps();
            for bi in 0..nb {
                let blk = base_ptr.add((rg * nb + bi) * BLOCK_IQ4_XS_R4_BYTES);
                if bi + 2 < nb {
                    prefetch_r4_t0::<BLOCK_IQ4_XS_R4_BYTES>(
                        base_ptr.add((rg * nb + bi + 2) * BLOCK_IQ4_XS_R4_BYTES),
                    );
                } else if rg + 1 < rg_end {
                    let ni = bi + 2 - nb;
                    if ni < nb {
                        prefetch_r4_t0::<BLOCK_IQ4_XS_R4_BYTES>(
                            base_ptr.add(((rg + 1) * nb + ni) * BLOCK_IQ4_XS_R4_BYTES),
                        );
                    }
                }
                let yb = x_q8k.get_unchecked(bi);
                let qp = yb.qs.as_ptr();
                let q0 = _mm512_loadu_si512(qp as *const __m512i);
                let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                let bs16 = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);

                let sh0 = (blk.add(8) as *const u16).read_unaligned();
                let a0 =
                    iq4_xs_row_dot256(sh0, blk.add(16), blk.add(32), q0, q1, q2, q3, bs16, &c);
                let b1 = fence_ptr!(a0, blk);
                let sh1 = (b1.add(10) as *const u16).read_unaligned();
                let a1 =
                    iq4_xs_row_dot256(sh1, b1.add(20), b1.add(160), q0, q1, q2, q3, bs16, &c);
                let b2 = fence_ptr!(a1, b1);
                let sh2 = (b2.add(12) as *const u16).read_unaligned();
                let a2 =
                    iq4_xs_row_dot256(sh2, b2.add(24), b2.add(288), q0, q1, q2, q3, bs16, &c);
                let b3 = fence_ptr!(a2, b2);
                let sh3 = (b3.add(14) as *const u16).read_unaligned();
                let a3 =
                    iq4_xs_row_dot256(sh3, b3.add(28), b3.add(416), q0, q1, q2, q3, bs16, &c);

                let s4 = hsum256_4x_epi32(a0, a1, a2, a3);
                let d4 = f16x4_to_f32(b3);
                acc4 = _mm_fmadd_ps(
                    _mm_mul_ps(d4, _mm_set1_ps(yb.d)),
                    _mm_cvtepi32_ps(s4),
                    acc4,
                );
            }
            store_r4_m1(out_ptr, r_base, rows, acc4);
        }
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller verified Cascade Lake AVX-512BW+VNNI+F16C and exact slice/pointer bounds.
pub unsafe fn matmul_iq4_xs_r4_rows_mt(
    r4_bytes: &[u8],
    rows: usize,
    nb: usize,
    rg_start: usize,
    rg_end: usize,
    x_q8k: &[BlockQ8K],
    tok_indices: Option<&[usize]>,
    m: usize,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    // SAFETY: Caller guarantees bounds for r4_bytes, x_q8k, tok_indices, and out_ptr.
    unsafe {
        let c = iq4_xs_consts();
        let base_ptr = r4_bytes.as_ptr();
        let mut tok0 = 0usize;
        while tok0 < m {
            let tile_m = (m - tok0).min(MT_TILE);
            for rg in rg_start..rg_end {
                let r_base = rg * R4_GROUP;
                let valid_r = rows.saturating_sub(r_base).min(R4_GROUP);
                let mut acc = [[0.0f32; MT_TILE]; R4_GROUP];
                for bi in 0..nb {
                    let blk = base_ptr.add((rg * nb + bi) * BLOCK_IQ4_XS_R4_BYTES);
                    if bi + 2 < nb {
                        prefetch_r4_t0::<BLOCK_IQ4_XS_R4_BYTES>(
                            base_ptr.add((rg * nb + bi + 2) * BLOCK_IQ4_XS_R4_BYTES),
                        );
                    } else if rg + 1 < rg_end {
                        let ni = bi + 2 - nb;
                        if ni < nb {
                            prefetch_r4_t0::<BLOCK_IQ4_XS_R4_BYTES>(
                                base_ptr.add(((rg + 1) * nb + ni) * BLOCK_IQ4_XS_R4_BYTES),
                            );
                        }
                    }
                    for r in 0..valid_r {
                        let d = f16_to_f32_hw((blk.add(r * 2) as *const u16).read_unaligned());
                        let sh = (blk.add(8 + r * 2) as *const u16).read_unaligned();
                        let (ls, ls16) = unpack_iq4_xs_scales(sh, blk.add(16 + r * 4));
                        let qp = blk.add(32 + r * 128);
                        let w0 = decode_iq4_xs_pair64(qp, &c);
                        let w1 = decode_iq4_xs_pair64(qp.add(32), &c);
                        let w2 = decode_iq4_xs_pair64(qp.add(64), &c);
                        let w3 = decode_iq4_xs_pair64(qp.add(96), &c);
                        iq4_xs_accum_tile_m(
                            w0,
                            w1,
                            w2,
                            w3,
                            &ls,
                            ls16,
                            d,
                            x_q8k,
                            nb,
                            bi,
                            tok_indices,
                            tok0,
                            tile_m,
                            &mut acc[r],
                        );
                    }
                }
                store_r4_mt_tile(out_ptr, out_stride, tok0, tile_m, r_base, valid_r, &acc);
            }
            tok0 += tile_m;
        }
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
// SAFETY: Caller verified Cascade Lake AVX-512BW+VNNI+F16C and exact r4_bytes/x_q80/out_ptr bounds.
pub unsafe fn matmul_q8_0_r4_rows_m1(
    r4_bytes: &[u8],
    rows: usize,
    nb: usize,
    rg_start: usize,
    rg_end: usize,
    x_q80: &[BlockQ8_0Act],
    out_ptr: *mut f32,
) {
    // SAFETY: Caller guarantees rg_end <= r4_n_groups(rows) and slice/pointer bounds.
    unsafe {
        let zero = _mm512_setzero_si512();
        let bias80 = _mm512_set1_epi8(-128i8);
        let base_ptr = r4_bytes.as_ptr();
        for rg in rg_start..rg_end {
            let r_base = rg * R4_GROUP;
            let mut acc4 = _mm_setzero_ps();
            for bi in 0..nb {
                let blk = base_ptr.add((rg * nb + bi) * BLOCK_Q8_0_R4_BYTES);
                if bi + 4 < nb {
                    prefetch_r4_t0::<BLOCK_Q8_0_R4_BYTES>(
                        base_ptr.add((rg * nb + bi + 4) * BLOCK_Q8_0_R4_BYTES),
                    );
                } else if rg + 1 < rg_end {
                    let ni = bi + 4 - nb;
                    if ni < nb {
                        prefetch_r4_t0::<BLOCK_Q8_0_R4_BYTES>(
                            base_ptr.add(((rg + 1) * nb + ni) * BLOCK_Q8_0_R4_BYTES),
                        );
                    }
                }
                let yb = x_q80.get_unchecked(bi);
                let x256 = _mm256_loadu_si256(yb.qs.as_ptr() as *const __m256i);
                let x512 = _mm512_inserti64x4(_mm512_castsi256_si512(x256), x256, 1);
                let w01 = _mm512_xor_si512(_mm512_loadu_si512(blk.add(8) as *const __m512i), bias80);
                let w23 =
                    _mm512_xor_si512(_mm512_loadu_si512(blk.add(72) as *const __m512i), bias80);
                let p01 = dpbusd_epi32(zero, w01, x512);
                let p23 = dpbusd_epi32(zero, w23, x512);
                let raw4 = hsum256_4x_epi32(
                    _mm512_castsi512_si256(p01),
                    _mm512_extracti64x4_epi64(p01, 1),
                    _mm512_castsi512_si256(p23),
                    _mm512_extracti64x4_epi64(p23, 1),
                );
                let dot4 = _mm_sub_epi32(raw4, _mm_set1_epi32(yb.sum_q << 7));
                let d4 = f16x4_to_f32(blk);
                acc4 = _mm_fmadd_ps(
                    _mm_mul_ps(d4, _mm_set1_ps(yb.d)),
                    _mm_cvtepi32_ps(dot4),
                    acc4,
                );
            }
            store_r4_m1(out_ptr, r_base, rows, acc4);
        }
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller verified Cascade Lake AVX-512BW+VNNI+F16C and exact slice/pointer bounds.
pub unsafe fn matmul_q8_0_r4_rows_mt(
    r4_bytes: &[u8],
    rows: usize,
    nb: usize,
    rg_start: usize,
    rg_end: usize,
    x_q80: &[BlockQ8_0Act],
    tok_indices: Option<&[usize]>,
    m: usize,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    // SAFETY: Caller guarantees bounds for r4_bytes, x_q80, tok_indices, and out_ptr.
    unsafe {
        let zero = _mm512_setzero_si512();
        let bias80 = _mm512_set1_epi8(-128i8);
        let base_ptr = r4_bytes.as_ptr();
        let mut tok0 = 0usize;
        while tok0 < m {
            let tile_m = (m - tok0).min(MT_TILE);
            for rg in rg_start..rg_end {
                let r_base = rg * R4_GROUP;
                let valid_r = rows.saturating_sub(r_base).min(R4_GROUP);
                let mut acc = [[0.0f32; R4_GROUP]; MT_TILE];
                for bi in 0..nb {
                    let blk = base_ptr.add((rg * nb + bi) * BLOCK_Q8_0_R4_BYTES);
                    if bi + 4 < nb {
                        prefetch_r4_t0::<BLOCK_Q8_0_R4_BYTES>(
                            base_ptr.add((rg * nb + bi + 4) * BLOCK_Q8_0_R4_BYTES),
                        );
                    } else if rg + 1 < rg_end {
                        let ni = bi + 4 - nb;
                        if ni < nb {
                            prefetch_r4_t0::<BLOCK_Q8_0_R4_BYTES>(
                                base_ptr.add(((rg + 1) * nb + ni) * BLOCK_Q8_0_R4_BYTES),
                            );
                        }
                    }
                    let d4 = f16x4_to_f32(blk);
                    let w01 =
                        _mm512_xor_si512(_mm512_loadu_si512(blk.add(8) as *const __m512i), bias80);
                    let w23 =
                        _mm512_xor_si512(_mm512_loadu_si512(blk.add(72) as *const __m512i), bias80);
                    for t in 0..tile_m {
                        let yb = get_q80_block(x_q80, nb, bi, tok_indices, tok0 + t);
                        let x256 = _mm256_loadu_si256(yb.qs.as_ptr() as *const __m256i);
                        let x512 = _mm512_inserti64x4(_mm512_castsi256_si512(x256), x256, 1);
                        let p01 = dpbusd_epi32(zero, w01, x512);
                        let p23 = dpbusd_epi32(zero, w23, x512);
                        let raw4 = hsum256_4x_epi32(
                            _mm512_castsi512_si256(p01),
                            _mm512_extracti64x4_epi64(p01, 1),
                            _mm512_castsi512_si256(p23),
                            _mm512_extracti64x4_epi64(p23, 1),
                        );
                        let dot4 = _mm_sub_epi32(raw4, _mm_set1_epi32(yb.sum_q << 7));
                        let a4 = _mm_loadu_ps(acc[t].as_ptr());
                        _mm_storeu_ps(
                            acc[t].as_mut_ptr(),
                            _mm_fmadd_ps(
                                _mm_mul_ps(d4, _mm_set1_ps(yb.d)),
                                _mm_cvtepi32_ps(dot4),
                                a4,
                            ),
                        );
                    }
                }
                if valid_r == R4_GROUP {
                    for t in 0..tile_m {
                        _mm_storeu_ps(
                            out_ptr.add((tok0 + t) * out_stride + r_base),
                            _mm_loadu_ps(acc[t].as_ptr()),
                        );
                    }
                } else {
                    for t in 0..tile_m {
                        let dst = out_ptr.add((tok0 + t) * out_stride + r_base);
                        for r in 0..valid_r {
                            *dst.add(r) = acc[t][r];
                        }
                    }
                }
            }
            tok0 += tile_m;
        }
    }
}

#[derive(Clone, Copy)]
struct Q2kConsts {
    zero: __m512i,
    m03_256: __m256i,
    m0f_128: __m128i,
    sc_idx01: __m512i,
    sc_idx23: __m512i,
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
fn q2k_consts() -> Q2kConsts {
    // SAFETY: Q6K_SC_IDX01 and Q6K_SC_IDX23 are static 64-byte aligned 64-byte arrays.
    let (sc_idx01, sc_idx23) = unsafe {
        (
            _mm512_load_si512(Q6K_SC_IDX01.0.as_ptr() as *const __m512i),
            _mm512_load_si512(Q6K_SC_IDX23.0.as_ptr() as *const __m512i),
        )
    };
    Q2kConsts {
        zero: _mm512_setzero_si512(),
        m03_256: _mm256_set1_epi8(0x03),
        m0f_128: _mm_set1_epi8(0x0f),
        sc_idx01,
        sc_idx23,
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
// SAFETY: Caller guarantees sc_ptr points to 16 readable Q2_K scale bytes.
unsafe fn unpack_q2_k_scales_mins(sc_ptr: *const u8, c: &Q2kConsts) -> (__m512i, __m512i, __m256i) {
    // SAFETY: Caller guarantees 16 readable bytes at sc_ptr.
    unsafe {
        let sc_bytes = _mm_loadu_si128(sc_ptr as *const __m128i);
        let sc_lo = _mm_and_si128(sc_bytes, c.m0f_128);
        let sc_hi = _mm_and_si128(_mm_srli_epi16(sc_bytes, 4), c.m0f_128);
        let sc16_i16 = _mm256_cvtepu8_epi16(sc_lo);
        let min16_i16 = _mm256_cvtepu8_epi16(sc_hi);
        let sc_z = _mm512_castsi256_si512(sc16_i16);
        let sc512_01 = _mm512_permutexvar_epi16(c.sc_idx01, sc_z);
        let sc512_23 = _mm512_permutexvar_epi16(c.sc_idx23, sc_z);
        (sc512_01, sc512_23, min16_i16)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
// SAFETY: Caller guarantees qs_ptr covers 64 readable Q2_K bytes.
unsafe fn decode_q2_k_u2_256(
    qs_ptr: *const u8,
    m03_256: __m256i,
) -> (__m512i, __m512i, __m512i, __m512i) {
    // SAFETY: Caller guarantees 64 readable bytes at qs_ptr.
    unsafe {
        let q_lo = _mm256_loadu_si256(qs_ptr as *const __m256i);
        let w0 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(q_lo, m03_256)),
            _mm256_and_si256(_mm256_srli_epi16(q_lo, 2), m03_256),
            1,
        );
        let w1 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(q_lo, 4), m03_256)),
            _mm256_and_si256(_mm256_srli_epi16(q_lo, 6), m03_256),
            1,
        );
        let q_hi = _mm256_loadu_si256(qs_ptr.add(32) as *const __m256i);
        let w2 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(q_hi, m03_256)),
            _mm256_and_si256(_mm256_srli_epi16(q_hi, 2), m03_256),
            1,
        );
        let w3 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(q_hi, 4), m03_256)),
            _mm256_and_si256(_mm256_srli_epi16(q_hi, 6), m03_256),
            1,
        );
        (w0, w1, w2, w3)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller guarantees sc_ptr (16 B) and qs_ptr (64 B) are readable.
unsafe fn q2_k_row_dot256(
    sc_ptr: *const u8,
    qs_ptr: *const u8,
    q0: __m512i,
    q1: __m512i,
    q2: __m512i,
    q3: __m512i,
    bs16: __m256i,
    c: &Q2kConsts,
) -> (__m256i, __m256i) {
    // SAFETY: Caller guarantees valid Q2_K scales (16 B) and qs (64 B).
    unsafe {
        let (sc512_01, sc512_23, m16) = unpack_q2_k_scales_mins(sc_ptr, c);
        let min256 = _mm256_madd_epi16(m16, bs16);

        let q_lo = _mm256_loadu_si256(qs_ptr as *const __m256i);
        let w0 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(q_lo, c.m03_256)),
            _mm256_and_si256(_mm256_srli_epi16(q_lo, 2), c.m03_256),
            1,
        );
        let dp0 = dpbusd_epi32(c.zero, w0, q0);

        let w1 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(q_lo, 4), c.m03_256)),
            _mm256_and_si256(_mm256_srli_epi16(q_lo, 6), c.m03_256),
            1,
        );
        let dp1 = dpbusd_epi32(c.zero, w1, q1);
        let a01 = _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc512_01);

        let q_hi = _mm256_loadu_si256(qs_ptr.add(32) as *const __m256i);
        let w2 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(q_hi, c.m03_256)),
            _mm256_and_si256(_mm256_srli_epi16(q_hi, 2), c.m03_256),
            1,
        );
        let dp2 = dpbusd_epi32(c.zero, w2, q2);

        let w3 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(q_hi, 4), c.m03_256)),
            _mm256_and_si256(_mm256_srli_epi16(q_hi, 6), c.m03_256),
            1,
        );
        let dp3 = dpbusd_epi32(c.zero, w3, q3);
        let acc = dpwssd_epi32(a01, _mm512_packs_epi32(dp2, dp3), sc512_23);

        (fold512_to_256(acc), min256)
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
// SAFETY: Caller verified Cascade Lake AVX-512BW+VNNI+F16C and exact r4_bytes/x_q8k/out_ptr bounds.
pub unsafe fn matmul_q2_k_r4_rows_m1(
    r4_bytes: &[u8],
    rows: usize,
    nb: usize,
    rg_start: usize,
    rg_end: usize,
    x_q8k: &[BlockQ8K],
    out_ptr: *mut f32,
) {
    // SAFETY: Caller guarantees rg_end <= r4_n_groups(rows) and slice/pointer bounds.
    unsafe {
        let c = q2k_consts();
        let base_ptr = r4_bytes.as_ptr();
        for rg in rg_start..rg_end {
            let r_base = rg * R4_GROUP;
            let mut acc4 = _mm_setzero_ps();
            for bi in 0..nb {
                let blk = base_ptr.add((rg * nb + bi) * BLOCK_Q2_K_R4_BYTES);
                if bi + 2 < nb {
                    prefetch_r4_t0::<BLOCK_Q2_K_R4_BYTES>(
                        base_ptr.add((rg * nb + bi + 2) * BLOCK_Q2_K_R4_BYTES),
                    );
                } else if rg + 1 < rg_end {
                    let ni = bi + 2 - nb;
                    if ni < nb {
                        prefetch_r4_t0::<BLOCK_Q2_K_R4_BYTES>(
                            base_ptr.add(((rg + 1) * nb + ni) * BLOCK_Q2_K_R4_BYTES),
                        );
                    }
                }
                let yb = x_q8k.get_unchecked(bi);
                let qp = yb.qs.as_ptr();
                let q0 = _mm512_loadu_si512(qp as *const __m512i);
                let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                let bs16 = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);

                let (p0, mn0) = q2_k_row_dot256(blk.add(16), blk.add(80), q0, q1, q2, q3, bs16, &c);
                let b1 = fence_ptr!(p0, blk);
                let (p1, mn1) = q2_k_row_dot256(b1.add(32), b1.add(144), q0, q1, q2, q3, bs16, &c);
                let b2 = fence_ptr!(p1, b1);
                let (p2, mn2) = q2_k_row_dot256(b2.add(48), b2.add(208), q0, q1, q2, q3, bs16, &c);
                let b3 = fence_ptr!(p2, b2);
                let (p3, mn3) = q2_k_row_dot256(b3.add(64), b3.add(272), q0, q1, q2, q3, bs16, &c);

                let pos4 = hsum256_4x_epi32(p0, p1, p2, p3);
                let min4 = hsum256_4x_epi32(mn0, mn1, mn2, mn3);
                let d4 = f16x4_to_f32(b3);
                let dmin4 = f16x4_to_f32(b3.add(8));
                let yd4 = _mm_set1_ps(yb.d);
                acc4 = _mm_fmadd_ps(_mm_mul_ps(d4, yd4), _mm_cvtepi32_ps(pos4), acc4);
                acc4 = _mm_fnmadd_ps(_mm_mul_ps(dmin4, yd4), _mm_cvtepi32_ps(min4), acc4);
            }
            store_r4_m1(out_ptr, r_base, rows, acc4);
        }
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller verified Cascade Lake AVX-512BW+VNNI+F16C and exact slice/pointer bounds.
pub unsafe fn matmul_q2_k_r4_rows_mt(
    r4_bytes: &[u8],
    rows: usize,
    nb: usize,
    rg_start: usize,
    rg_end: usize,
    x_q8k: &[BlockQ8K],
    tok_indices: Option<&[usize]>,
    m: usize,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    // SAFETY: Caller guarantees bounds for r4_bytes, x_q8k, tok_indices, and out_ptr.
    unsafe {
        let c = q2k_consts();
        let base_ptr = r4_bytes.as_ptr();
        let mut tok0 = 0usize;
        while tok0 < m {
            let tile_m = (m - tok0).min(MT_TILE);
            for rg in rg_start..rg_end {
                let r_base = rg * R4_GROUP;
                let valid_r = rows.saturating_sub(r_base).min(R4_GROUP);
                let mut acc = [[0.0f32; MT_TILE]; R4_GROUP];
                for bi in 0..nb {
                    let blk = base_ptr.add((rg * nb + bi) * BLOCK_Q2_K_R4_BYTES);
                    if bi + 2 < nb {
                        prefetch_r4_t0::<BLOCK_Q2_K_R4_BYTES>(
                            base_ptr.add((rg * nb + bi + 2) * BLOCK_Q2_K_R4_BYTES),
                        );
                    } else if rg + 1 < rg_end {
                        let ni = bi + 2 - nb;
                        if ni < nb {
                            prefetch_r4_t0::<BLOCK_Q2_K_R4_BYTES>(
                                base_ptr.add(((rg + 1) * nb + ni) * BLOCK_Q2_K_R4_BYTES),
                            );
                        }
                    }
                    for r in 0..valid_r {
                        let d = f16_to_f32_hw((blk.add(r * 2) as *const u16).read_unaligned());
                        let dmin =
                            f16_to_f32_hw((blk.add(8 + r * 2) as *const u16).read_unaligned());
                        let (sc512_01, sc512_23, m16) =
                            unpack_q2_k_scales_mins(blk.add(16 + r * 16), &c);
                        let (w0, w1, w2, w3) =
                            decode_q2_k_u2_256(blk.add(80 + r * 64), c.m03_256);
                        q45_accum_tile_m(
                            w0,
                            w1,
                            w2,
                            w3,
                            sc512_01,
                            sc512_23,
                            m16,
                            d,
                            dmin,
                            x_q8k,
                            nb,
                            bi,
                            tok_indices,
                            tok0,
                            tile_m,
                            &mut acc[r],
                        );
                    }
                }
                store_r4_mt_tile(out_ptr, out_stride, tok0, tile_m, r_base, valid_r, &acc);
            }
            tok0 += tile_m;
        }
    }
}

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
    // SAFETY: Q6K_SC_IDX01 and Q6K_SC_IDX23 are static 64-byte aligned 64-byte arrays.
    let (sc_idx01, sc_idx23) = unsafe {
        (
            _mm512_load_si512(Q6K_SC_IDX01.0.as_ptr() as *const __m512i),
            _mm512_load_si512(Q6K_SC_IDX23.0.as_ptr() as *const __m512i),
        )
    };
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
        sc_idx01,
        sc_idx23,
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
// SAFETY: Caller guarantees sc_ptr points to 12 readable Q3_K scale bytes.
unsafe fn unpack_q3_k_scales_avx512(
    sc_ptr: *const u8,
    c: &Q3kConsts,
) -> (__m256i, __m512i, __m512i) {
    // SAFETY: Caller guarantees 12 readable bytes at sc_ptr.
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
        let sc_z = _mm512_castsi256_si512(sc16_i16);
        let sc512_01 = _mm512_permutexvar_epi16(c.sc_idx01, sc_z);
        let sc512_23 = _mm512_permutexvar_epi16(c.sc_idx23, sc_z);
        (sc16_i16, sc512_01, sc512_23)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
// SAFETY: Caller guarantees hmask_ptr (32 B) and qs_ptr (64 B) are readable.
unsafe fn decode_q3_k_u3_256(
    hmask_ptr: *const u8,
    qs_ptr: *const u8,
    c: &Q3kConsts,
) -> (__m512i, __m512i, __m512i, __m512i) {
    // SAFETY: Caller guarantees valid hmask (32 B) and qs (64 B).
    unsafe {
        let hm32 = _mm256_loadu_si256(hmask_ptr as *const __m256i);
        let hm64 = _mm512_inserti64x4(_mm512_castsi256_si512(hm32), hm32, 1);

        let q_lo = _mm256_loadu_si256(qs_ptr as *const __m256i);
        let q2_0 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(q_lo, c.m03_256)),
            _mm256_and_si256(_mm256_srli_epi16(q_lo, 2), c.m03_256),
            1,
        );
        let w0 = _mm512_mask_add_epi8(
            q2_0,
            _mm512_test_epi8_mask(hm64, c.hm_m01),
            q2_0,
            c.v4_512,
        );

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

        (w0, w1, w2, w3)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller guarantees sc_ptr (12 B), hmask_ptr (32 B), and qs_ptr (64 B) are readable.
unsafe fn q3_k_row_dot256(
    sc_ptr: *const u8,
    hmask_ptr: *const u8,
    qs_ptr: *const u8,
    q0: __m512i,
    q1: __m512i,
    q2: __m512i,
    q3: __m512i,
    bs16: __m256i,
    c: &Q3kConsts,
) -> __m256i {
    // SAFETY: Caller guarantees valid Q3_K scales/hmask/qs bytes.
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
        let w0 = _mm512_mask_add_epi8(
            q2_0,
            _mm512_test_epi8_mask(hm64, c.hm_m01),
            q2_0,
            c.v4_512,
        );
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
// SAFETY: Caller guarantees valid decoded Q3_K vectors and BlockQ8K reference.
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
    // SAFETY: BlockQ8K::qs spans 256 signed bytes and bsums spans 16 i16 values.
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
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller verified Cascade Lake AVX-512BW+VNNI+F16C and valid slice/acc bounds.
unsafe fn q3_k_accum_tile_m(
    w0: __m512i,
    w1: __m512i,
    w2: __m512i,
    w3: __m512i,
    sc16_i16: __m256i,
    sc512_01: __m512i,
    sc512_23: __m512i,
    d: f32,
    x_q8k: &[BlockQ8K],
    nb: usize,
    bi: usize,
    tok_indices: Option<&[usize]>,
    tok0: usize,
    tile_m: usize,
    acc_r: &mut [f32; MT_TILE],
) {
    // SAFETY: Caller guarantees tok0 + tile_m <= m and valid x_q8k indexing.
    unsafe {
        let zero = _mm512_setzero_si512();
        let vd4 = _mm_set1_ps(d);
        let mut t = 0usize;
        while t + 4 <= tile_m {
            let yb0 = get_q8k_block(x_q8k, nb, bi, tok_indices, tok0 + t);
            let yb1_p = get_q8k_block(x_q8k, nb, bi, tok_indices, tok0 + t + 1) as *const BlockQ8K;
            let yb2_p = get_q8k_block(x_q8k, nb, bi, tok_indices, tok0 + t + 2) as *const BlockQ8K;
            let yb3_p = get_q8k_block(x_q8k, nb, bi, tok_indices, tok0 + t + 3) as *const BlockQ8K;

            let s0 = q3_k_eval_token256(w0, w1, w2, w3, sc16_i16, sc512_01, sc512_23, yb0, zero);
            let yb1_p = fence_ptr!(s0, yb1_p);
            let s1 =
                q3_k_eval_token256(w0, w1, w2, w3, sc16_i16, sc512_01, sc512_23, &*yb1_p, zero);
            let yb2_p = fence_ptr!(s1, yb2_p);
            let s2 =
                q3_k_eval_token256(w0, w1, w2, w3, sc16_i16, sc512_01, sc512_23, &*yb2_p, zero);
            let yb3_p = fence_ptr!(s2, yb3_p);
            let s3 =
                q3_k_eval_token256(w0, w1, w2, w3, sc16_i16, sc512_01, sc512_23, &*yb3_p, zero);

            let tot4 = hsum256_4x_epi32(s0, s1, s2, s3);
            let yd4 = _mm_set_ps((*yb3_p).d, (*yb2_p).d, (*yb1_p).d, yb0.d);
            let a4 = _mm_loadu_ps(acc_r.as_ptr().add(t));
            _mm_storeu_ps(
                acc_r.as_mut_ptr().add(t),
                _mm_fmadd_ps(_mm_mul_ps(vd4, yd4), _mm_cvtepi32_ps(tot4), a4),
            );
            t += 4;
        }
        while t < tile_m {
            let yb = get_q8k_block(x_q8k, nb, bi, tok_indices, tok0 + t);
            let s = q3_k_eval_token256(w0, w1, w2, w3, sc16_i16, sc512_01, sc512_23, yb, zero);
            acc_r[t] = (d * yb.d).mul_add(hsum256_epi32(s) as f32, acc_r[t]);
            t += 1;
        }
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
// SAFETY: Caller verified Cascade Lake AVX-512BW+VNNI+F16C and exact r4_bytes/x_q8k/out_ptr bounds.
pub unsafe fn matmul_q3_k_r4_rows_m1(
    r4_bytes: &[u8],
    rows: usize,
    nb: usize,
    rg_start: usize,
    rg_end: usize,
    x_q8k: &[BlockQ8K],
    out_ptr: *mut f32,
) {
    // SAFETY: Caller guarantees rg_end <= r4_n_groups(rows) and slice/pointer bounds.
    unsafe {
        let c = q3k_consts();
        let base_ptr = r4_bytes.as_ptr();
        for rg in rg_start..rg_end {
            let r_base = rg * R4_GROUP;
            let mut acc4 = _mm_setzero_ps();
            for bi in 0..nb {
                let blk = base_ptr.add((rg * nb + bi) * BLOCK_Q3_K_R4_BYTES);
                if bi + 2 < nb {
                    prefetch_r4_t0::<BLOCK_Q3_K_R4_BYTES>(
                        base_ptr.add((rg * nb + bi + 2) * BLOCK_Q3_K_R4_BYTES),
                    );
                } else if rg + 1 < rg_end {
                    let ni = bi + 2 - nb;
                    if ni < nb {
                        prefetch_r4_t0::<BLOCK_Q3_K_R4_BYTES>(
                            base_ptr.add(((rg + 1) * nb + ni) * BLOCK_Q3_K_R4_BYTES),
                        );
                    }
                }
                let yb = x_q8k.get_unchecked(bi);
                let qp = yb.qs.as_ptr();
                let q0 = _mm512_loadu_si512(qp as *const __m512i);
                let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                let bs16 = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);

                let a0 = q3_k_row_dot256(
                    blk.add(8),
                    blk.add(56),
                    blk.add(184),
                    q0,
                    q1,
                    q2,
                    q3,
                    bs16,
                    &c,
                );
                let b1 = fence_ptr!(a0, blk);
                let a1 = q3_k_row_dot256(
                    b1.add(20),
                    b1.add(88),
                    b1.add(248),
                    q0,
                    q1,
                    q2,
                    q3,
                    bs16,
                    &c,
                );
                let b2 = fence_ptr!(a1, b1);
                let a2 = q3_k_row_dot256(
                    b2.add(32),
                    b2.add(120),
                    b2.add(312),
                    q0,
                    q1,
                    q2,
                    q3,
                    bs16,
                    &c,
                );
                let b3 = fence_ptr!(a2, b2);
                let a3 = q3_k_row_dot256(
                    b3.add(44),
                    b3.add(152),
                    b3.add(376),
                    q0,
                    q1,
                    q2,
                    q3,
                    bs16,
                    &c,
                );

                let s4 = hsum256_4x_epi32(a0, a1, a2, a3);
                let d4 = f16x4_to_f32(b3);
                acc4 = _mm_fmadd_ps(
                    _mm_mul_ps(d4, _mm_set1_ps(yb.d)),
                    _mm_cvtepi32_ps(s4),
                    acc4,
                );
            }
            store_r4_m1(out_ptr, r_base, rows, acc4);
        }
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller verified Cascade Lake AVX-512BW+VNNI+F16C and exact slice/pointer bounds.
pub unsafe fn matmul_q3_k_r4_rows_mt(
    r4_bytes: &[u8],
    rows: usize,
    nb: usize,
    rg_start: usize,
    rg_end: usize,
    x_q8k: &[BlockQ8K],
    tok_indices: Option<&[usize]>,
    m: usize,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    // SAFETY: Caller guarantees bounds for r4_bytes, x_q8k, tok_indices, and out_ptr.
    unsafe {
        let c = q3k_consts();
        let base_ptr = r4_bytes.as_ptr();
        let mut tok0 = 0usize;
        while tok0 < m {
            let tile_m = (m - tok0).min(MT_TILE);
            for rg in rg_start..rg_end {
                let r_base = rg * R4_GROUP;
                let valid_r = rows.saturating_sub(r_base).min(R4_GROUP);
                let mut acc = [[0.0f32; MT_TILE]; R4_GROUP];
                for bi in 0..nb {
                    let blk = base_ptr.add((rg * nb + bi) * BLOCK_Q3_K_R4_BYTES);
                    if bi + 2 < nb {
                        prefetch_r4_t0::<BLOCK_Q3_K_R4_BYTES>(
                            base_ptr.add((rg * nb + bi + 2) * BLOCK_Q3_K_R4_BYTES),
                        );
                    } else if rg + 1 < rg_end {
                        let ni = bi + 2 - nb;
                        if ni < nb {
                            prefetch_r4_t0::<BLOCK_Q3_K_R4_BYTES>(
                                base_ptr.add(((rg + 1) * nb + ni) * BLOCK_Q3_K_R4_BYTES),
                            );
                        }
                    }
                    for r in 0..valid_r {
                        let d = f16_to_f32_hw((blk.add(r * 2) as *const u16).read_unaligned());
                        let (sc16_i16, sc512_01, sc512_23) =
                            unpack_q3_k_scales_avx512(blk.add(8 + r * 12), &c);
                        let (w0, w1, w2, w3) =
                            decode_q3_k_u3_256(blk.add(56 + r * 32), blk.add(184 + r * 64), &c);
                        q3_k_accum_tile_m(
                            w0,
                            w1,
                            w2,
                            w3,
                            sc16_i16,
                            sc512_01,
                            sc512_23,
                            d,
                            x_q8k,
                            nb,
                            bi,
                            tok_indices,
                            tok0,
                            tile_m,
                            &mut acc[r],
                        );
                    }
                }
                store_r4_mt_tile(out_ptr, out_stride, tok0, tile_m, r_base, valid_r, &acc);
            }
            tok0 += tile_m;
        }
    }
}
