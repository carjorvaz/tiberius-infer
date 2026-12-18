use core::arch::x86_64::*;

use crate::tables::IQ1S_GRID;

pub(super) const IQ1S_GRID_8X8: [u64; 2048] = {
    let mut t = [0u64; 2048];
    let mut i = 0usize;
    while i < 2048 {
        let b = IQ1S_GRID[i].to_le_bytes();
        let mut out = [0u8; 8];
        let mut j = 0usize;
        while j < 8 {
            out[j] = (((b[j] as i8) + 1) as u8) * 8;
            j += 1;
        }
        t[i] = u64::from_le_bytes(out);
        i += 1;
    }
    t
};

pub(super) const IQ1S_GRID_4X8: [u64; 2048] = {
    let mut t = [0u64; 2048];
    let mut i = 0usize;
    while i < 2048 {
        let b = IQ1S_GRID[i].to_le_bytes();
        let mut out = [0u8; 8];
        let mut j = 0usize;
        while j < 8 {
            out[j] = (((b[j] as i8) + 1) as u8) * 4;
            j += 1;
        }
        t[i] = u64::from_le_bytes(out);
        i += 1;
    }
    t
};

#[derive(Clone, Copy)]
#[repr(align(32))]
pub(super) struct Align32I32x8(pub(super) [i32; 8]);

#[derive(Clone, Copy)]
#[repr(align(32))]
pub(super) struct Align32U16x16(pub(super) [u16; 16]);

#[derive(Clone, Copy)]
#[repr(align(32))]
pub(super) struct Align32I8x32(pub(super) [i8; 32]);

#[derive(Clone, Copy)]
#[repr(align(64))]
pub(super) struct Align64I16x32(pub(super) [i16; 32]);

pub(super) static SHUF_SC4_ZMM: [Align32I8x32; 4] = [
    Align32I8x32([
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    ]),
    Align32I8x32([
        4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
        6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
    ]),
    Align32I8x32([
        8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
        10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11,
    ]),
    Align32I8x32([
        12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13,
        14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15,
    ]),
];

pub(super) static SHUF_SC2_ZMM: [Align32I8x32; 4] = [
    Align32I8x32([
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    ]),
    Align32I8x32([
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
        3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    ]),
    Align32I8x32([
        4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
        5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    ]),
    Align32I8x32([
        6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
        7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    ]),
];

pub(super) static SC4_PERM_IDX: [Align64I16x32; 4] = [
    Align64I16x32([
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    ]),
    Align64I16x32([
        4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
        6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
    ]),
    Align64I16x32([
        8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
        10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11,
    ]),
    Align64I16x32([
        12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13,
        14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15,
    ]),
];

pub(super) static SC2_PERM_IDX: [Align64I16x32; 4] = [
    Align64I16x32([
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    ]),
    Align64I16x32([
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
        3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    ]),
    Align64I16x32([
        4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
        5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    ]),
    Align64I16x32([
        6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
        7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    ]),
];

pub(super) const IQ1M_SC16_U16_LUT: [Align32U16x16; 64] = {
    let mut t = [Align32U16x16([0; 16]); 64];
    let mut k = 0usize;
    while k < 64 {
        let l0 = (2 * (k & 7) + 1) as u16;
        let l1 = (2 * ((k >> 3) & 7) + 1) as u16;
        t[k] = Align32U16x16([
            l0, l0, l0, l0, l0, l0, l0, l0, l1, l1, l1, l1, l1, l1, l1, l1,
        ]);
        k += 1;
    }
    t
};

pub(super) const IQ1M_SC8_LUT: [Align32I32x8; 64] = {
    let mut t = [Align32I32x8([0; 8]); 64];
    let mut k = 0usize;
    while k < 64 {
        let l0 = (2 * (k & 7) + 1) as i32;
        let l1 = (2 * ((k >> 3) & 7) + 1) as i32;
        t[k] = Align32I32x8([l0, l0, l0, l0, l1, l1, l1, l1]);
        k += 1;
    }
    t
};

pub(super) const IQ1M_SC2_I16_LUT: [i32; 64] = {
    let mut t = [0i32; 64];
    let mut k = 0usize;
    while k < 64 {
        let l0 = (2 * (k & 7) + 1) as u32;
        let l1 = (2 * ((k >> 3) & 7) + 1) as u32;
        t[k] = (l0 | (l1 << 16)) as i32;
        k += 1;
    }
    t
};

pub(super) const IQ2XS_SC8_LUT: [Align32I32x8; 256] = {
    let mut t = [Align32I32x8([0; 8]); 256];
    let mut k = 0usize;
    while k < 256 {
        let l0 = (2 * (k & 15) + 1) as i32;
        let l1 = (2 * ((k >> 4) & 15) + 1) as i32;
        t[k] = Align32I32x8([l0, l0, l0, l0, l1, l1, l1, l1]);
        k += 1;
    }
    t
};

#[cfg_attr(
    all(target_feature = "avx512f", target_feature = "avx512vnni"),
    inline(always)
)]
#[cfg_attr(
    not(all(target_feature = "avx512f", target_feature = "avx512vnni")),
    target_feature(enable = "avx512f,avx512vnni"),
    inline
)]
// SAFETY: caller ensures AVX-512F and AVX-512 VNNI support on target CPU.
pub(crate) unsafe fn dpbusd_epi32(mut acc: __m512i, a: __m512i, b: __m512i) -> __m512i {
    // SAFETY: caller ensures AVX-512F and AVX-512 VNNI support on target CPU.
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
// SAFETY: caller ensures AVX-512F and AVX-512 VNNI support on target CPU.
pub(super) unsafe fn dpwssd_epi32(mut acc: __m512i, p16: __m512i, sc16: __m512i) -> __m512i {
    // SAFETY: caller ensures AVX-512F and AVX-512 VNNI support on target CPU.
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
pub(super) fn hsum_ps_256(v: __m256) -> f32 {
    let s128 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let s64 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
    let s32 = _mm_add_ss(s64, _mm_shuffle_ps::<1>(s64, s64));
    _mm_cvtss_f32(s32)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
pub(super) fn hsum_4x_epi32_256_to_m128(
    a0: __m256i,
    a1: __m256i,
    a2: __m256i,
    a3: __m256i,
) -> __m128i {
    let h01 = _mm256_hadd_epi32(a0, a1);
    let h23 = _mm256_hadd_epi32(a2, a3);
    let h = _mm256_hadd_epi32(h01, h23);
    _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
pub(super) fn sc4_perm_idx() -> __m512i {
    _mm512_set_epi16(
        3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0,
        0, 0, 0,
    )
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
pub(super) fn sc4_perm_idx_p<const P: usize>() -> __m512i {
    let b = (P * 4) as i16;
    _mm512_set_epi16(
        b + 3, b + 3, b + 3, b + 3, b + 3, b + 3, b + 3, b + 3,
        b + 2, b + 2, b + 2, b + 2, b + 2, b + 2, b + 2, b + 2,
        b + 1, b + 1, b + 1, b + 1, b + 1, b + 1, b + 1, b + 1,
        b, b, b, b, b, b, b, b,
    )
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
pub(super) fn pack_sc2_i16(s0: i16, s1: i16) -> __m512i {
    _mm512_mask_set1_epi16(_mm512_set1_epi16(s0), 0xffff_0000, s1)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
pub(super) fn pack_sc4_i16(s0: i16, s1: i16, s2: i16, s3: i16, sc_idx: __m512i) -> __m512i {
    let packed = (s0 as u16 as u64)
        | ((s1 as u16 as u64) << 16)
        | ((s2 as u16 as u64) << 32)
        | ((s3 as u16 as u64) << 48);
    _mm512_permutexvar_epi16(sc_idx, _mm512_set1_epi64(packed as i64))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
pub(super) fn unpack_4x_sc4_zmm(sc16_b: __m128i) -> (__m512i, __m512i, __m512i, __m512i) {
    let scb = _mm256_broadcastsi128_si256(sc16_b);
    // SAFETY: SHUF_SC4_ZMM entries are 32-byte aligned static arrays of 32 bytes.
    unsafe {
        (
            _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                scb,
                _mm256_load_si256(SHUF_SC4_ZMM[0].0.as_ptr() as *const __m256i),
            )),
            _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                scb,
                _mm256_load_si256(SHUF_SC4_ZMM[1].0.as_ptr() as *const __m256i),
            )),
            _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                scb,
                _mm256_load_si256(SHUF_SC4_ZMM[2].0.as_ptr() as *const __m256i),
            )),
            _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                scb,
                _mm256_load_si256(SHUF_SC4_ZMM[3].0.as_ptr() as *const __m256i),
            )),
        )
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
pub(super) fn unpack_4x_sc2_zmm(sc8_b: __m128i) -> (__m512i, __m512i, __m512i, __m512i) {
    let scb = _mm256_broadcastsi128_si256(sc8_b);
    // SAFETY: SHUF_SC2_ZMM entries are 32-byte aligned static arrays of 32 bytes.
    unsafe {
        (
            _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                scb,
                _mm256_load_si256(SHUF_SC2_ZMM[0].0.as_ptr() as *const __m256i),
            )),
            _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                scb,
                _mm256_load_si256(SHUF_SC2_ZMM[1].0.as_ptr() as *const __m256i),
            )),
            _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                scb,
                _mm256_load_si256(SHUF_SC2_ZMM[2].0.as_ptr() as *const __m256i),
            )),
            _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                scb,
                _mm256_load_si256(SHUF_SC2_ZMM[3].0.as_ptr() as *const __m256i),
            )),
        )
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
pub(super) fn load_sc4_perm_idx() -> (__m512i, __m512i, __m512i, __m512i) {
    // SAFETY: SC4_PERM_IDX entries are 64-byte aligned static arrays of 32 i16 elements.
    unsafe {
        (
            _mm512_load_si512(SC4_PERM_IDX[0].0.as_ptr() as *const __m512i),
            _mm512_load_si512(SC4_PERM_IDX[1].0.as_ptr() as *const __m512i),
            _mm512_load_si512(SC4_PERM_IDX[2].0.as_ptr() as *const __m512i),
            _mm512_load_si512(SC4_PERM_IDX[3].0.as_ptr() as *const __m512i),
        )
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
pub(super) fn load_sc2_perm_idx() -> (__m512i, __m512i, __m512i, __m512i) {
    // SAFETY: SC2_PERM_IDX entries are 64-byte aligned static arrays of 32 i16 elements.
    unsafe {
        (
            _mm512_load_si512(SC2_PERM_IDX[0].0.as_ptr() as *const __m512i),
            _mm512_load_si512(SC2_PERM_IDX[1].0.as_ptr() as *const __m512i),
            _mm512_load_si512(SC2_PERM_IDX[2].0.as_ptr() as *const __m512i),
            _mm512_load_si512(SC2_PERM_IDX[3].0.as_ptr() as *const __m512i),
        )
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
pub(super) fn f16_to_f32_hw(h: u16) -> f32 {
    let v = _mm_cvtsi32_si128(h as i32);
    let f = _mm_cvtph_ps(v);
    _mm_cvtss_f32(f)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
pub(super) fn hsum_epi32(v: __m512i) -> i32 {
    let lo = _mm512_castsi512_si256(v);
    let hi = _mm512_extracti64x4_epi64(v, 1);
    let s256 = _mm256_add_epi32(lo, hi);
    let s128 = _mm_add_epi32(_mm256_castsi256_si128(s256), _mm256_extracti128_si256(s256, 1));
    let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
    let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
    _mm_cvtsi128_si32(s32)
}

#[inline(always)]
pub(in crate::cpu_iq) fn parity_signs_u64(lo7: u64) -> u64 {
    let mut p = lo7 ^ (lo7 >> 4);
    p ^= p >> 2;
    p ^= p >> 1;
    lo7 | ((p & 0x0101_0101_0101_0101_u64) << 7)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
pub(super) fn pack_sc_iq2xxs_zmm(la0: u16, lb0: u16, la1: u16, lb1: u16) -> __m512i {
    let lo128 = _mm_set_epi64x(
        (la1 as u64).wrapping_mul(0x0001_0001_0001_0001) as i64,
        (la0 as u64).wrapping_mul(0x0001_0001_0001_0001) as i64,
    );
    let hi128 = _mm_set_epi64x(
        (lb1 as u64).wrapping_mul(0x0001_0001_0001_0001) as i64,
        (lb0 as u64).wrapping_mul(0x0001_0001_0001_0001) as i64,
    );
    _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm256_broadcastsi128_si256(lo128)),
        _mm256_broadcastsi128_si256(hi128),
        1,
    )
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
pub(super) fn pack_iq2xxs_4sc_zmm(
    s0: u32,
    s1: u32,
    s2: u32,
    s3: u32,
    one8: __m128i,
    shuf_s01: __m256i,
) -> __m512i {
    let s4 = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    let sr = _mm_cvtsi32_si128(s4 as i32);
    let sc_odd = _mm_or_si128(_mm_add_epi8(sr, sr), one8);
    _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
        _mm256_broadcastsi128_si256(sc_odd),
        shuf_s01,
    ))
}

macro_rules! fence_row_ptr {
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

#[target_feature(enable = "avx512f,fma")]
// SAFETY: caller ensures AVX-512F/FMA support and gate/up are valid for n f32 elements.
pub unsafe fn swiglu_clamp_inplace_avx512(gate: *mut f32, up: *const f32, n: usize, clamp: f32) {
    // SAFETY: caller ensures AVX-512F/FMA support and gate/up are valid for n f32 elements.
    unsafe {
        let v_clamp = _mm512_set1_ps(clamp);
        let v_neg_clamp = _mm512_set1_ps(-clamp);
        let v_one = _mm512_set1_ps(1.0f32);
        let v_zero = _mm512_setzero_ps();
        let v_lo = _mm512_set1_ps(-87.3f32);
        let v_hi = _mm512_set1_ps(88.0f32);
        let v_log2e = _mm512_set1_ps(1.4426950408889634f32);
        let v_ln2_hi = _mm512_set1_ps(0.693145751953125f32);
        let v_ln2_lo = _mm512_set1_ps(1.428606765330187e-6f32);
        let c6 = _mm512_set1_ps(0.0013888889f32);
        let c5 = _mm512_set1_ps(0.0083333333f32);
        let c4 = _mm512_set1_ps(0.041666667f32);
        let c3 = _mm512_set1_ps(0.16666667f32);
        let c2 = _mm512_set1_ps(0.5f32);
        let c127 = _mm512_set1_epi32(127);

        let mut i = 0usize;
        while i + 16 <= n {
            let g = _mm512_loadu_ps(gate.add(i));
            let u = _mm512_loadu_ps(up.add(i));
            let x = _mm512_min_ps(_mm512_max_ps(_mm512_sub_ps(v_zero, g), v_lo), v_hi);
            let n_i32 = _mm512_cvtps_epi32(_mm512_mul_ps(x, v_log2e));
            let n_f = _mm512_cvtepi32_ps(n_i32);
            let r = _mm512_fnmadd_ps(n_f, v_ln2_lo, _mm512_fnmadd_ps(n_f, v_ln2_hi, x));
            let mut p = _mm512_fmadd_ps(c6, r, c5);
            p = _mm512_fmadd_ps(p, r, c4);
            p = _mm512_fmadd_ps(p, r, c3);
            p = _mm512_fmadd_ps(p, r, c2);
            p = _mm512_fmadd_ps(p, r, v_one);
            p = _mm512_fmadd_ps(p, r, v_one);
            let pow2n = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_add_epi32(n_i32, c127)));
            let e = _mm512_mul_ps(p, pow2n);
            let silu = _mm512_min_ps(_mm512_div_ps(g, _mm512_add_ps(v_one, e)), v_clamp);
            let uc = _mm512_min_ps(_mm512_max_ps(u, v_neg_clamp), v_clamp);
            _mm512_storeu_ps(gate.add(i), _mm512_mul_ps(silu, uc));
            i += 16;
        }
        while i < n {
            let g = *gate.add(i);
            let silu = (g / (1.0f32 + (-g).exp())).min(clamp);
            let uc = (*up.add(i)).clamp(-clamp, clamp);
            *gate.add(i) = silu * uc;
            i += 1;
        }
    }
}

#[target_feature(enable = "avx512f")]
// SAFETY: caller ensures AVX-512F support and dst/src are valid for n non-aliasing f32 elements.
pub unsafe fn scale_copy_f32_avx512(dst: *mut f32, src: *const f32, w: f32, n: usize) {
    // SAFETY: caller ensures AVX-512F support and dst/src are valid for n non-aliasing f32 elements.
    unsafe {
        let vw = _mm512_set1_ps(w);
        let mut i = 0usize;
        while i + 64 <= n {
            let v0 = _mm512_loadu_ps(src.add(i));
            let v1 = _mm512_loadu_ps(src.add(i + 16));
            let v2 = _mm512_loadu_ps(src.add(i + 32));
            let v3 = _mm512_loadu_ps(src.add(i + 48));
            _mm512_storeu_ps(dst.add(i), _mm512_mul_ps(v0, vw));
            _mm512_storeu_ps(dst.add(i + 16), _mm512_mul_ps(v1, vw));
            _mm512_storeu_ps(dst.add(i + 32), _mm512_mul_ps(v2, vw));
            _mm512_storeu_ps(dst.add(i + 48), _mm512_mul_ps(v3, vw));
            i += 64;
        }
        while i + 16 <= n {
            let v = _mm512_loadu_ps(src.add(i));
            _mm512_storeu_ps(dst.add(i), _mm512_mul_ps(v, vw));
            i += 16;
        }
        while i < n {
            *dst.add(i) = w * *src.add(i);
            i += 1;
        }
    }
}

#[target_feature(enable = "avx512f,fma")]
// SAFETY: caller ensures AVX-512F/FMA support and dst/src are valid for n non-aliasing f32 elements.
pub unsafe fn fmadd_scaled_f32_avx512(dst: *mut f32, src: *const f32, w: f32, n: usize) {
    // SAFETY: caller ensures AVX-512F/FMA support and dst/src are valid for n non-aliasing f32 elements.
    unsafe {
        let vw = _mm512_set1_ps(w);
        let mut i = 0usize;
        while i + 64 <= n {
            let s0 = _mm512_loadu_ps(src.add(i));
            let s1 = _mm512_loadu_ps(src.add(i + 16));
            let s2 = _mm512_loadu_ps(src.add(i + 32));
            let s3 = _mm512_loadu_ps(src.add(i + 48));
            let d0 = _mm512_loadu_ps(dst.add(i));
            let d1 = _mm512_loadu_ps(dst.add(i + 16));
            let d2 = _mm512_loadu_ps(dst.add(i + 32));
            let d3 = _mm512_loadu_ps(dst.add(i + 48));
            _mm512_storeu_ps(dst.add(i), _mm512_fmadd_ps(s0, vw, d0));
            _mm512_storeu_ps(dst.add(i + 16), _mm512_fmadd_ps(s1, vw, d1));
            _mm512_storeu_ps(dst.add(i + 32), _mm512_fmadd_ps(s2, vw, d2));
            _mm512_storeu_ps(dst.add(i + 48), _mm512_fmadd_ps(s3, vw, d3));
            i += 64;
        }
        while i + 16 <= n {
            let s = _mm512_loadu_ps(src.add(i));
            let d = _mm512_loadu_ps(dst.add(i));
            _mm512_storeu_ps(dst.add(i), _mm512_fmadd_ps(s, vw, d));
            i += 16;
        }
        while i < n {
            let p = dst.add(i);
            *p = w.mul_add(*src.add(i), *p);
            i += 1;
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
pub(super) fn hsum256_epi32(s256: __m256i) -> i32 {
    let s128 = _mm_add_epi32(_mm256_castsi256_si128(s256), _mm256_extracti128_si256(s256, 1));
    let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
    let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
    _mm_cvtsi128_si32(s32)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
pub(super) fn hsum256_4x_epi32(a0: __m256i, a1: __m256i, a2: __m256i, a3: __m256i) -> __m128i {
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
pub(super) fn fold512_to_256(v: __m512i) -> __m256i {
    _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
pub(super) fn transpose4_ps(
    r0: __m128,
    r1: __m128,
    r2: __m128,
    r3: __m128,
) -> (__m128, __m128, __m128, __m128) {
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
// SAFETY: caller ensures out covers row_end - row_start writable f32 elements.
pub(super) unsafe fn store_r4_m1_slice(
    out: *mut f32,
    r_base: usize,
    row_start: usize,
    row_end: usize,
    v: __m128,
) {
    // SAFETY: caller ensures out covers row_end - row_start writable f32 elements.
    unsafe {
        if r_base >= row_start && r_base + 4 <= row_end {
            _mm_storeu_ps(out.add(r_base - row_start), v);
        } else {
            if r_base >= row_start && r_base < row_end {
                *out.add(r_base - row_start) = f32::from_bits(_mm_extract_ps::<0>(v) as u32);
            }
            if r_base + 1 >= row_start && r_base + 1 < row_end {
                *out.add(r_base + 1 - row_start) = f32::from_bits(_mm_extract_ps::<1>(v) as u32);
            }
            if r_base + 2 >= row_start && r_base + 2 < row_end {
                *out.add(r_base + 2 - row_start) = f32::from_bits(_mm_extract_ps::<2>(v) as u32);
            }
            if r_base + 3 >= row_start && r_base + 3 < row_end {
                *out.add(r_base + 3 - row_start) = f32::from_bits(_mm_extract_ps::<3>(v) as u32);
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
#[inline]
// SAFETY: caller ensures out_ptr covers (t + 1) * out_stride and row_end <= out_stride.
pub(super) unsafe fn store_r4_row_group(
    out_ptr: *mut f32,
    out_stride: usize,
    t: usize,
    r_base: usize,
    row_start: usize,
    row_end: usize,
    v: __m128,
) {
    // SAFETY: caller ensures out_ptr covers (t + 1) * out_stride and row_end <= out_stride.
    unsafe {
        let base = out_ptr.add(t * out_stride);
        if r_base >= row_start && r_base + 4 <= row_end {
            _mm_storeu_ps(base.add(r_base), v);
        } else {
            if r_base >= row_start && r_base < row_end {
                *base.add(r_base) = f32::from_bits(_mm_extract_ps::<0>(v) as u32);
            }
            if r_base + 1 >= row_start && r_base + 1 < row_end {
                *base.add(r_base + 1) = f32::from_bits(_mm_extract_ps::<1>(v) as u32);
            }
            if r_base + 2 >= row_start && r_base + 2 < row_end {
                *base.add(r_base + 2) = f32::from_bits(_mm_extract_ps::<2>(v) as u32);
            }
            if r_base + 3 >= row_start && r_base + 3 < row_end {
                *base.add(r_base + 3) = f32::from_bits(_mm_extract_ps::<3>(v) as u32);
            }
        }
    }
}

#[cfg_attr(
    all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512dq",
        target_feature = "avx512vnni",
        target_feature = "avx2",
        target_feature = "bmi2"
    ),
    inline(always)
)]
#[cfg_attr(
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512dq",
        target_feature = "avx512vnni",
        target_feature = "avx2",
        target_feature = "bmi2"
    )),
    target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2"),
    inline
)]
// SAFETY: caller ensures AVX-512/BMI2 support and qs_p points to 8 readable bytes.
pub(super) unsafe fn iq1m_r4_gather_pair<const GATHER: bool>(
    qs_p: *const u8,
    qh32: u32,
    qh_shuf: __m256i,
    sh_v: __m256i,
    m700: __m256i,
    add2: __m512i,
) -> __m512i {
    // SAFETY: caller ensures AVX-512/BMI2 support and qs_p points to 8 readable bytes.
    unsafe {
        let w0 = if GATHER {
            let ql = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qs_p as *const __m128i));
            let hd = _mm256_shuffle_epi8(_mm256_set1_epi32(qh32 as i32), qh_shuf);
            let idx = _mm256_or_si256(ql, _mm256_and_si256(_mm256_sllv_epi32(hd, sh_v), m700));
            _mm512_i32gather_epi64::<8>(idx, IQ1S_GRID_8X8.as_ptr() as *const i64)
        } else {
            let g = (qs_p as *const [u8; 8]).read_unaligned();
            let h = qh32 as usize;
            _mm512_set_epi64(
                *IQ1S_GRID_8X8.get_unchecked((g[7] as usize) | ((h >> 20) & 0x700)) as i64,
                *IQ1S_GRID_8X8.get_unchecked((g[6] as usize) | ((h >> 16) & 0x700)) as i64,
                *IQ1S_GRID_8X8.get_unchecked((g[5] as usize) | ((h >> 12) & 0x700)) as i64,
                *IQ1S_GRID_8X8.get_unchecked((g[4] as usize) | ((h >> 8) & 0x700)) as i64,
                *IQ1S_GRID_8X8.get_unchecked((g[3] as usize) | ((h >> 4) & 0x700)) as i64,
                *IQ1S_GRID_8X8.get_unchecked((g[2] as usize) | (h & 0x700)) as i64,
                *IQ1S_GRID_8X8.get_unchecked((g[1] as usize) | ((h << 4) & 0x700)) as i64,
                *IQ1S_GRID_8X8.get_unchecked((g[0] as usize) | ((h << 8) & 0x700)) as i64,
            )
        };
        let pos_delta = (!_pext_u32(qh32, 0x8888_8888)) as u8;
        _mm512_mask_or_epi64(w0, pos_delta, w0, add2)
    }
}
