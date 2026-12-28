use ti_format::gguf::{GgmlType, F8_E4M3_LUT};

pub const QK_K: usize = 256;
pub const QK_Q8_0: usize = 32;
pub const QK_Q4_0: usize = 32;
pub const QK_IQ4_NL: usize = 32;
pub const QK_MXFP4: usize = 32;
pub const BLOCK_Q2_K_BYTES: usize = 84;
pub const BLOCK_Q3_K_BYTES: usize = 110;
pub const BLOCK_Q4_K_BYTES: usize = 144;
pub const BLOCK_Q5_K_BYTES: usize = 176;
pub const BLOCK_Q6_K_BYTES: usize = 210;
pub const BLOCK_IQ4_XS_BYTES: usize = 136;
pub const BLOCK_IQ4_NL_BYTES: usize = 18;
pub const BLOCK_Q8_0_BYTES: usize = 34;
pub const BLOCK_Q4_0_BYTES: usize = 18;
pub const BLOCK_MXFP4_BYTES: usize = 17;
pub const R4_GROUP: usize = 4;
pub const HY4_ROUTED_SWIGLU_LIMIT: f32 = 10.0;

pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

pub const KVALUES_IQ4NL_BIASED_U8: [u8; 16] = [
    1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241,
];

pub const KVALUES_MXFP4_X2: [i8; 16] = [
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
];

pub const KVALUES_MXFP4_X2_BIASED_U8: [u8; 16] = [
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
];

#[inline(always)]
pub const fn e8m0_to_fp32_half(e: u8) -> f32 {
    let bits = if e < 2 {
        0x0020_0000u32 << (e as u32)
    } else {
        ((e - 1) as u32) << 23
    };
    f32::from_bits(bits)
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; QK_K],
    pub bsums: [i16; QK_K / 16],
}

impl Default for BlockQ8K {
    fn default() -> Self {
        Self {
            d: 0.0,
            qs: [0; QK_K],
            bsums: [0; QK_K / 16],
        }
    }
}

const _: () = assert!(core::mem::size_of::<BlockQ8K>() == 292);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BlockQ8_0Act {
    pub d: f32,
    pub sum_q: i32,
    pub qs: [i8; QK_Q8_0],
}

impl Default for BlockQ8_0Act {
    fn default() -> Self {
        Self {
            d: 0.0,
            sum_q: 0,
            qs: [0; QK_Q8_0],
        }
    }
}

const _: () = assert!(core::mem::size_of::<BlockQ8_0Act>() == 40);

#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = (h >> 10) & 0x1f;
    let frac = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = -14i32;
            let mut m = frac;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | (((exp as u32) + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

#[inline(always)]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = frac | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        return sign | ((m + half) >> shift) as u16;
    }
    let rounded = frac + 0x0000_1000;
    if rounded >= 0x0080_0000 {
        let e2 = e + 1;
        if e2 >= 31 {
            sign | 0x7c00
        } else {
            sign | ((e2 as u16) << 10)
        }
    } else {
        sign | ((e as u16) << 10) | ((rounded >> 13) as u16)
    }
}

#[inline(always)]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline(always)]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
}

#[inline(always)]
pub fn unpack_q3_k_scales(scales: &[u8]) -> [i8; 16] {
    let a0 = u32::from_le_bytes([scales[0], scales[1], scales[2], scales[3]]);
    let a1 = u32::from_le_bytes([scales[4], scales[5], scales[6], scales[7]]);
    let a2 = u32::from_le_bytes([scales[8], scales[9], scales[10], scales[11]]);
    const KM1: u32 = 0x0303_0303;
    const KM2: u32 = 0x0f0f_0f0f;
    let u0 = ((a0 & KM2) | ((a2 & KM1) << 4)).to_le_bytes();
    let u1 = ((a1 & KM2) | (((a2 >> 2) & KM1) << 4)).to_le_bytes();
    let u2 = (((a0 >> 4) & KM2) | (((a2 >> 4) & KM1) << 4)).to_le_bytes();
    let u3 = (((a1 >> 4) & KM2) | (((a2 >> 6) & KM1) << 4)).to_le_bytes();
    [
        (u0[0] as i8) - 32,
        (u0[1] as i8) - 32,
        (u0[2] as i8) - 32,
        (u0[3] as i8) - 32,
        (u1[0] as i8) - 32,
        (u1[1] as i8) - 32,
        (u1[2] as i8) - 32,
        (u1[3] as i8) - 32,
        (u2[0] as i8) - 32,
        (u2[1] as i8) - 32,
        (u2[2] as i8) - 32,
        (u2[3] as i8) - 32,
        (u3[0] as i8) - 32,
        (u3[1] as i8) - 32,
        (u3[2] as i8) - 32,
        (u3[3] as i8) - 32,
    ]
}

#[inline(always)]
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
fn has_avx512_fma() -> bool {
    static DETECTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DETECTED.get_or_init(|| {
        std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("fma")
    })
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f,fma")]
// SAFETY: Caller verified AVX-512F+FMA and gate/up both span n non-aliasing f32 elements.
unsafe fn swiglu_limit_inplace_avx512(gate: *mut f32, up: *const f32, n: usize, limit: f32) {
    use core::arch::x86_64::*;

    let v_clamp = _mm512_set1_ps(limit);
    let v_neg_clamp = _mm512_set1_ps(-limit);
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

    // SAFETY: Caller guarantees gate and up span n valid f32 elements.
    unsafe {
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
            let pow2n =
                _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_add_epi32(n_i32, c127)));
            let e = _mm512_mul_ps(p, pow2n);
            let silu = _mm512_min_ps(_mm512_div_ps(g, _mm512_add_ps(v_one, e)), v_clamp);
            let uc = _mm512_min_ps(_mm512_max_ps(u, v_neg_clamp), v_clamp);
            _mm512_storeu_ps(gate.add(i), _mm512_mul_ps(silu, uc));
            i += 16;
        }
        while i < n {
            let gv = *gate.add(i);
            let si = gv / (1.0f32 + (-gv).exp());
            let g_clamped = if si > limit { limit } else { si };
            let u_clamped = (*up.add(i)).clamp(-limit, limit);
            *gate.add(i) = g_clamped * u_clamped;
            i += 1;
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f,fma")]
// SAFETY: Caller verified AVX-512F+FMA and gate/up both span n non-aliasing f32 elements.
unsafe fn swiglu_unclamped_inplace_avx512(gate: *mut f32, up: *const f32, n: usize) {
    use core::arch::x86_64::*;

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

    // SAFETY: Caller guarantees gate and up span n valid f32 elements.
    unsafe {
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
            let pow2n =
                _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_add_epi32(n_i32, c127)));
            let e = _mm512_mul_ps(p, pow2n);
            let silu = _mm512_div_ps(g, _mm512_add_ps(v_one, e));
            _mm512_storeu_ps(gate.add(i), _mm512_mul_ps(silu, u));
            i += 16;
        }
        while i < n {
            let gv = *gate.add(i);
            let si = gv / (1.0f32 + (-gv).exp());
            *gate.add(i) = si * *up.add(i);
            i += 1;
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f,fma")]
// SAFETY: Caller verified AVX-512F+FMA and dst/src both span n non-aliasing f32 elements.
unsafe fn fmadd_scaled_f32_avx512(dst: *mut f32, src: *const f32, w: f32, n: usize) {
    use core::arch::x86_64::*;

    let vw = _mm512_set1_ps(w);
    // SAFETY: Caller guarantees dst and src span n valid f32 elements.
    unsafe {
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

#[inline]
pub fn fmadd_scaled_f32_inplace(dst: &mut [f32], src: &[f32], w: f32) {
    assert_eq!(dst.len(), src.len());
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_avx512_fma() {
        // SAFETY: AVX-512F+FMA verified at runtime above and dst/src lengths are equal and non-aliasing.
        unsafe { fmadd_scaled_f32_avx512(dst.as_mut_ptr(), src.as_ptr(), w, dst.len()) };
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += w * s;
    }
}

#[inline]
pub fn swiglu_limit_inplace(gate: &mut [f32], up: &[f32], limit: f32) {
    assert_eq!(gate.len(), up.len());
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_avx512_fma() {
        // SAFETY: AVX-512F+FMA verified at runtime above and gate/up lengths are equal and non-aliasing.
        unsafe { swiglu_limit_inplace_avx512(gate.as_mut_ptr(), up.as_ptr(), gate.len(), limit) };
        return;
    }
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let gv = *g;
        let si = gv / (1.0f32 + (-gv).exp());
        let g_clamped = if si > limit { limit } else { si };
        let u_clamped = u.clamp(-limit, limit);
        *g = g_clamped * u_clamped;
    }
}

#[inline]
pub fn swiglu_unclamped_inplace(gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len());
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_avx512_fma() {
        // SAFETY: AVX-512F+FMA verified at runtime above and gate/up lengths are equal and non-aliasing.
        unsafe { swiglu_unclamped_inplace_avx512(gate.as_mut_ptr(), up.as_ptr(), gate.len()) };
        return;
    }
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let gv = *g;
        let si = gv / (1.0f32 + (-gv).exp());
        *g = si * u;
    }
}

pub fn quantize_row_q8_k_scalar(x: &[f32], out: &mut [BlockQ8K]) {
    assert_eq!(x.len() % QK_K, 0);
    let nb = x.len() / QK_K;
    assert_eq!(out.len(), nb);

    for (blk_idx, blk) in out.iter_mut().enumerate() {
        let src = &x[blk_idx * QK_K..(blk_idx + 1) * QK_K];
        let mut max_v = 0.0f32;
        let mut amax = 0.0f32;
        for &v in src {
            let av = v.abs();
            if av > amax {
                amax = av;
                max_v = v;
            }
        }
        if amax == 0.0 {
            blk.d = 0.0;
            blk.qs.fill(0);
            blk.bsums.fill(0);
            continue;
        }
        let iscale = -127.0f32 / max_v;
        for (j, &v) in src.iter().enumerate() {
            let q = (iscale * v).round_ties_even() as i32;
            blk.qs[j] = q.clamp(-127, 127) as i8;
        }
        for j in 0..(QK_K / 16) {
            let mut sum = 0i32;
            for ii in 0..16 {
                sum += blk.qs[j * 16 + ii] as i32;
            }
            blk.bsums[j] = sum as i16;
        }
        blk.d = 1.0 / iscale;
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
#[inline]
fn hmax_ps_512(v: core::arch::x86_64::__m512) -> f32 {
    use core::arch::x86_64::*;
    let lo = _mm512_castps512_ps256(v);
    let hi = _mm512_extractf32x8_ps(v, 1);
    let m256 = _mm256_max_ps(lo, hi);
    let m128 = _mm_max_ps(_mm256_castps256_ps128(m256), _mm256_extractf128_ps(m256, 1));
    let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    let m32 = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
    _mm_cvtss_f32(m32)
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
#[inline]
fn hsum_epi32_512(v: core::arch::x86_64::__m512i) -> i32 {
    use core::arch::x86_64::*;
    let lo = _mm512_castsi512_si256(v);
    let hi = _mm512_extracti64x4_epi64(v, 1);
    let s256 = _mm256_add_epi32(lo, hi);
    let s128 = _mm_add_epi32(_mm256_castsi256_si128(s256), _mm256_extracti128_si256(s256, 1));
    let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
    let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
    _mm_cvtsi128_si32(s32)
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
// SAFETY: Caller verifies AVX-512F/BW/VL/DQ and x.len() == out.len() * QK_K.
unsafe fn quantize_row_q8_k_avx512(x: &[f32], out: &mut [BlockQ8K]) {
    use core::arch::x86_64::*;

    let nb = x.len() / QK_K;
    let sign_mask = _mm512_set1_ps(-0.0f32);
    let v_neg127 = _mm512_set1_epi32(-127);
    let v_pos127 = _mm512_set1_epi32(127);

    // SAFETY: Caller guarantees x.len() == out.len() * QK_K so each block covers 256 f32s in bounds.
    unsafe {
        for blk_idx in 0..nb {
            let src_ptr = x.as_ptr().add(blk_idx * QK_K);
            let blk = out.get_unchecked_mut(blk_idx);

            let mut amax_v0 = _mm512_setzero_ps();
            let mut amax_v1 = _mm512_setzero_ps();
            let mut c = 0usize;
            while c < 16 {
                let a0 = _mm512_andnot_ps(sign_mask, _mm512_loadu_ps(src_ptr.add(c * 16)));
                let a1 = _mm512_andnot_ps(sign_mask, _mm512_loadu_ps(src_ptr.add((c + 1) * 16)));
                amax_v0 = _mm512_max_ps(amax_v0, a0);
                amax_v1 = _mm512_max_ps(amax_v1, a1);
                c += 2;
            }
            let amax = hmax_ps_512(_mm512_max_ps(amax_v0, amax_v1));
            if amax == 0.0 {
                blk.d = 0.0;
                blk.qs.fill(0);
                blk.bsums.fill(0);
                continue;
            }

            let v_amax = _mm512_set1_ps(amax);
            let mut max_val = amax;
            for c in 0..16 {
                let v = _mm512_loadu_ps(src_ptr.add(c * 16));
                let av = _mm512_andnot_ps(sign_mask, v);
                let m = _mm512_cmp_ps_mask(av, v_amax, _CMP_EQ_OQ);
                if m != 0 {
                    max_val = *src_ptr.add(c * 16 + m.trailing_zeros() as usize);
                    break;
                }
            }

            let iscale = -127.0f32 / max_val;
            let v_iscale = _mm512_set1_ps(iscale);
            let qs_ptr = blk.qs.as_mut_ptr();
            for c in 0..16 {
                let v = _mm512_loadu_ps(src_ptr.add(c * 16));
                let q_i32 = _mm512_cvtps_epi32(_mm512_mul_ps(v, v_iscale));
                let q_cl = _mm512_min_epi32(_mm512_max_epi32(q_i32, v_neg127), v_pos127);
                let q_i8 = _mm512_cvtepi32_epi8(q_cl);
                _mm_storeu_si128(qs_ptr.add(c * 16) as *mut __m128i, q_i8);
                *blk.bsums.get_unchecked_mut(c) = hsum_epi32_512(q_cl) as i16;
            }
            blk.d = 1.0 / iscale;
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
pub fn has_avx512_quant() -> bool {
    static DETECTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DETECTED.get_or_init(|| {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512dq")
    })
}

pub fn quantize_row_q8_k(x: &[f32], out: &mut [BlockQ8K]) {
    assert_eq!(x.len() % QK_K, 0);
    let nb = x.len() / QK_K;
    assert_eq!(out.len(), nb);

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_avx512_quant() {
        // SAFETY: AVX-512F/BW/VL/DQ verified at runtime above and lengths asserted.
        unsafe { quantize_row_q8_k_avx512(x, out) };
        return;
    }

    quantize_row_q8_k_scalar(x, out);
}

pub fn quantize_row_q8_0_act_scalar(x: &[f32], out: &mut [BlockQ8_0Act]) {
    assert_eq!(x.len() % QK_Q8_0, 0);
    let nb = x.len() / QK_Q8_0;
    assert_eq!(out.len(), nb);

    for (bi, blk) in out.iter_mut().enumerate() {
        let src = &x[bi * QK_Q8_0..(bi + 1) * QK_Q8_0];
        let mut amax = 0.0f32;
        for &v in src {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        if amax == 0.0 {
            blk.d = 0.0;
            blk.sum_q = 0;
            blk.qs.fill(0);
            continue;
        }
        let d = amax / 127.0f32;
        let id = 127.0f32 / amax;
        let mut sum_q = 0i32;
        for (j, &v) in src.iter().enumerate() {
            let q = (v * id).round_ties_even() as i32;
            let qc = q.clamp(-127, 127) as i8;
            blk.qs[j] = qc;
            sum_q += qc as i32;
        }
        blk.d = d;
        blk.sum_q = sum_q;
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
// SAFETY: Caller verifies AVX-512F/BW/VL/DQ and x.len() == out.len() * QK_Q8_0.
unsafe fn quantize_row_q8_0_act_avx512(x: &[f32], out: &mut [BlockQ8_0Act]) {
    use core::arch::x86_64::*;

    let nb = x.len() / QK_Q8_0;
    let sign_mask = _mm512_set1_ps(-0.0f32);
    let v_neg127 = _mm512_set1_epi32(-127);
    let v_pos127 = _mm512_set1_epi32(127);

    // SAFETY: Caller guarantees x.len() == out.len() * QK_Q8_0 so each block covers 32 f32s in bounds.
    unsafe {
        for bi in 0..nb {
            let src_ptr = x.as_ptr().add(bi * QK_Q8_0);
            let blk = out.get_unchecked_mut(bi);
            let v0 = _mm512_loadu_ps(src_ptr);
            let v1 = _mm512_loadu_ps(src_ptr.add(16));
            let amax = hmax_ps_512(_mm512_max_ps(
                _mm512_andnot_ps(sign_mask, v0),
                _mm512_andnot_ps(sign_mask, v1),
            ));
            if amax == 0.0 {
                blk.d = 0.0;
                blk.sum_q = 0;
                blk.qs.fill(0);
                continue;
            }
            let d = amax / 127.0f32;
            let v_id = _mm512_set1_ps(127.0f32 / amax);
            let q0 = _mm512_min_epi32(
                _mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v0, v_id)), v_neg127),
                v_pos127,
            );
            let q1 = _mm512_min_epi32(
                _mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v1, v_id)), v_neg127),
                v_pos127,
            );
            let qs_ptr = blk.qs.as_mut_ptr();
            _mm_storeu_si128(qs_ptr as *mut __m128i, _mm512_cvtepi32_epi8(q0));
            _mm_storeu_si128(qs_ptr.add(16) as *mut __m128i, _mm512_cvtepi32_epi8(q1));
            blk.d = d;
            blk.sum_q = hsum_epi32_512(_mm512_add_epi32(q0, q1));
        }
    }
}

pub fn quantize_row_q8_0_act(x: &[f32], out: &mut [BlockQ8_0Act]) {
    assert_eq!(x.len() % QK_Q8_0, 0);
    let nb = x.len() / QK_Q8_0;
    assert_eq!(out.len(), nb);

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_avx512_quant() {
        // SAFETY: AVX-512F/BW/VL/DQ verified at runtime above and lengths asserted.
        unsafe { quantize_row_q8_0_act_avx512(x, out) };
        return;
    }

    quantize_row_q8_0_act_scalar(x, out);
}

pub fn quantize_row_q8_0_gguf(x: &[f32], out_raw: &mut [u8]) {
    assert_eq!(x.len() % QK_Q8_0, 0);
    let nb = x.len() / QK_Q8_0;
    assert_eq!(out_raw.len(), nb * BLOCK_Q8_0_BYTES);
    for bi in 0..nb {
        let src = &x[bi * QK_Q8_0..(bi + 1) * QK_Q8_0];
        let dst = &mut out_raw[bi * BLOCK_Q8_0_BYTES..(bi + 1) * BLOCK_Q8_0_BYTES];
        let mut amax = 0.0f32;
        for &v in src {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d = amax / 127.0f32;
        let id = if d != 0.0 { 1.0f32 / d } else { 0.0f32 };
        let dh = f32_to_f16(d).to_le_bytes();
        dst[0] = dh[0];
        dst[1] = dh[1];
        for j in 0..QK_Q8_0 {
            let q = (src[j] * id).round_ties_even() as i32;
            dst[2 + j] = q.clamp(-127, 127) as i8 as u8;
        }
    }
}

pub fn quantize_row_q4_0_gguf(x: &[f32], out_raw: &mut [u8]) {
    assert_eq!(x.len() % QK_Q4_0, 0);
    let nb = x.len() / QK_Q4_0;
    assert_eq!(out_raw.len(), nb * BLOCK_Q4_0_BYTES);
    for bi in 0..nb {
        let src = &x[bi * QK_Q4_0..(bi + 1) * QK_Q4_0];
        let dst = &mut out_raw[bi * BLOCK_Q4_0_BYTES..(bi + 1) * BLOCK_Q4_0_BYTES];
        let mut amax = 0.0f32;
        let mut max_v = 0.0f32;
        for &v in src {
            let av = v.abs();
            if av > amax {
                amax = av;
                max_v = v;
            }
        }
        let d = max_v / -8.0f32;
        let id = if d != 0.0 { 1.0f32 / d } else { 0.0f32 };
        let dh = f32_to_f16(d).to_le_bytes();
        dst[0] = dh[0];
        dst[1] = dh[1];
        for j in 0..16 {
            let q0 = ((src[j] * id + 8.5f32).floor() as i32).clamp(0, 15) as u8;
            let q1 = ((src[16 + j] * id + 8.5f32).floor() as i32).clamp(0, 15) as u8;
            dst[2 + j] = q0 | (q1 << 4);
        }
    }
}

pub fn dequantize_row_f32(raw: &[u8], out: &mut [f32]) {
    assert_eq!(raw.len(), out.len() * 4);
    for (i, dst) in out.iter_mut().enumerate() {
        *dst = f32::from_le_bytes([
            raw[i * 4],
            raw[i * 4 + 1],
            raw[i * 4 + 2],
            raw[i * 4 + 3],
        ]);
    }
}

pub fn dequantize_row_f16(raw: &[u8], out: &mut [f32]) {
    assert_eq!(raw.len(), out.len() * 2);
    for (i, dst) in out.iter_mut().enumerate() {
        *dst = f16_to_f32(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]));
    }
}

pub fn dequantize_row_bf16(raw: &[u8], out: &mut [f32]) {
    assert_eq!(raw.len(), out.len() * 2);
    for (i, dst) in out.iter_mut().enumerate() {
        *dst = bf16_to_f32(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]));
    }
}

pub fn dequantize_row_f8_e4m3(raw: &[u8], out: &mut [f32]) {
    assert_eq!(raw.len(), out.len());
    for (dst, &b) in out.iter_mut().zip(raw.iter()) {
        *dst = F8_E4M3_LUT[b as usize];
    }
}

pub fn dequantize_row_q8_0(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_Q8_0, 0);
    let nb = out.len() / QK_Q8_0;
    assert_eq!(raw.len(), nb * BLOCK_Q8_0_BYTES);
    for (bi, dst) in out.chunks_exact_mut(QK_Q8_0).enumerate() {
        let blk = &raw[bi * BLOCK_Q8_0_BYTES..(bi + 1) * BLOCK_Q8_0_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for j in 0..QK_Q8_0 {
            dst[j] = d * ((blk[2 + j] as i8) as f32);
        }
    }
}

pub fn dequantize_row_q4_0(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_Q4_0, 0);
    let nb = out.len() / QK_Q4_0;
    assert_eq!(raw.len(), nb * BLOCK_Q4_0_BYTES);
    for (bi, dst) in out.chunks_exact_mut(QK_Q4_0).enumerate() {
        let blk = &raw[bi * BLOCK_Q4_0_BYTES..(bi + 1) * BLOCK_Q4_0_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        for j in 0..16 {
            dst[j] = d * (((qs[j] & 0x0f) as i32 - 8) as f32);
            dst[16 + j] = d * (((qs[j] >> 4) as i32 - 8) as f32);
        }
    }
}

pub fn dequantize_row_iq4_nl(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_IQ4_NL, 0);
    let nb = out.len() / QK_IQ4_NL;
    assert_eq!(raw.len(), nb * BLOCK_IQ4_NL_BYTES);
    for (bi, dst) in out.chunks_exact_mut(QK_IQ4_NL).enumerate() {
        let blk = &raw[bi * BLOCK_IQ4_NL_BYTES..(bi + 1) * BLOCK_IQ4_NL_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        for j in 0..16 {
            dst[j] = d * (KVALUES_IQ4NL[(qs[j] & 0x0f) as usize] as f32);
            dst[16 + j] = d * (KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32);
        }
    }
}

pub fn dequantize_row_mxfp4(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_MXFP4, 0);
    let nb = out.len() / QK_MXFP4;
    assert_eq!(raw.len(), nb * BLOCK_MXFP4_BYTES);
    for (bi, dst) in out.chunks_exact_mut(QK_MXFP4).enumerate() {
        let blk = &raw[bi * BLOCK_MXFP4_BYTES..(bi + 1) * BLOCK_MXFP4_BYTES];
        let d = e8m0_to_fp32_half(blk[0]);
        let qs = &blk[1..17];
        for j in 0..16 {
            let b = qs[j];
            dst[j] = d * (KVALUES_MXFP4_X2[(b & 0x0f) as usize] as f32);
            dst[16 + j] = d * (KVALUES_MXFP4_X2[(b >> 4) as usize] as f32);
        }
    }
}

pub fn dequantize_row_q2_k(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    let nb = out.len() / QK_K;
    assert_eq!(raw.len(), nb * BLOCK_Q2_K_BYTES);
    for (bi, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[bi * BLOCK_Q2_K_BYTES..(bi + 1) * BLOCK_Q2_K_BYTES];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
        let mut is = 0usize;
        let mut y_off = 0usize;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for shift in (0..8).step_by(2) {
                let sc0 = scales[is];
                is += 1;
                let dl0 = d * ((sc0 & 0x0f) as f32);
                let ml0 = dmin * ((sc0 >> 4) as f32);
                for l in 0..16 {
                    dst[y_off + l] = dl0 * (((q[l] >> shift) & 3) as f32) - ml0;
                }
                y_off += 16;

                let sc1 = scales[is];
                is += 1;
                let dl1 = d * ((sc1 & 0x0f) as f32);
                let ml1 = dmin * ((sc1 >> 4) as f32);
                for l in 0..16 {
                    dst[y_off + l] = dl1 * (((q[16 + l] >> shift) & 3) as f32) - ml1;
                }
                y_off += 16;
            }
        }
    }
}

pub fn dequantize_row_q3_k(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    let nb = out.len() / QK_K;
    assert_eq!(raw.len(), nb * BLOCK_Q3_K_BYTES);
    for (bi, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[bi * BLOCK_Q3_K_BYTES..(bi + 1) * BLOCK_Q3_K_BYTES];
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let sc = unpack_q3_k_scales(&blk[96..108]);
        let d_all = f16_to_f32(u16::from_le_bytes([blk[108], blk[109]]));
        let mut m = 1u8;
        let mut is = 0usize;
        let mut y = 0usize;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for shift in (0..8).step_by(2) {
                let dl0 = d_all * (sc[is] as f32);
                is += 1;
                for l in 0..16 {
                    let q2 = ((q[l] >> shift) & 3) as i32;
                    let q3 = q2 - if (hmask[l] & m) != 0 { 0 } else { 4 };
                    dst[y + l] = dl0 * (q3 as f32);
                }
                y += 16;
                let dl1 = d_all * (sc[is] as f32);
                is += 1;
                for l in 0..16 {
                    let q2 = ((q[16 + l] >> shift) & 3) as i32;
                    let q3 = q2 - if (hmask[16 + l] & m) != 0 { 0 } else { 4 };
                    dst[y + l] = dl1 * (q3 as f32);
                }
                y += 16;
                m = m.wrapping_shl(1);
            }
        }
    }
}

pub fn dequantize_row_q4_k(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    let nb = out.len() / QK_K;
    assert_eq!(raw.len(), nb * BLOCK_Q4_K_BYTES);
    for (bi, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[bi * BLOCK_Q4_K_BYTES..(bi + 1) * BLOCK_Q4_K_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let mut q = &blk[16..144];
        let mut is = 0usize;
        let mut pos = 0usize;
        for _ in 0..4 {
            let (sc0, m0) = get_scale_min_k4(is, scales);
            let d1 = d * (sc0 as f32);
            let m1 = dmin * (m0 as f32);
            let (sc1, m_1) = get_scale_min_k4(is + 1, scales);
            let d2 = d * (sc1 as f32);
            let m2 = dmin * (m_1 as f32);
            for l in 0..32 {
                dst[pos + l] = d1 * ((q[l] & 0x0f) as f32) - m1;
            }
            for l in 0..32 {
                dst[pos + 32 + l] = d2 * ((q[l] >> 4) as f32) - m2;
            }
            pos += 64;
            q = &q[32..];
            is += 2;
        }
    }
}

pub fn dequantize_row_q5_k(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    let nb = out.len() / QK_K;
    assert_eq!(raw.len(), nb * BLOCK_Q5_K_BYTES);
    for (bi, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[bi * BLOCK_Q5_K_BYTES..(bi + 1) * BLOCK_Q5_K_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let mut ql = &blk[48..176];
        let mut is = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        let mut pos = 0usize;
        for _ in 0..4 {
            let (sc0, m0) = get_scale_min_k4(is, scales);
            let d1 = d * (sc0 as f32);
            let m1 = dmin * (m0 as f32);
            let (sc1, m_1) = get_scale_min_k4(is + 1, scales);
            let d2 = d * (sc1 as f32);
            let m2 = dmin * (m_1 as f32);
            for l in 0..32 {
                let q = (ql[l] & 0x0f) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                dst[pos + l] = d1 * (q as f32) - m1;
            }
            for l in 0..32 {
                let q = (ql[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                dst[pos + 32 + l] = d2 * (q as f32) - m2;
            }
            pos += 64;
            ql = &ql[32..];
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

pub fn dequantize_row_q6_k(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    let nb = out.len() / QK_K;
    assert_eq!(raw.len(), nb * BLOCK_Q6_K_BYTES);
    for (bi, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[bi * BLOCK_Q6_K_BYTES..(bi + 1) * BLOCK_Q6_K_BYTES];
        let ql_all = &blk[0..128];
        let qh_all = &blk[128..192];
        let sc_all = &blk[192..208];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        for half in 0..2 {
            let ql = &ql_all[half * 64..];
            let qh = &qh_all[half * 32..];
            let sc = &sc_all[half * 8..];
            let yb = half * 128;
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql[l] & 0x0f) | ((qh[l] & 3) << 4)) as i32) - 32;
                let q2 = (((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i32) - 32;
                let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32) - 32;
                let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32) - 32;
                dst[yb + l] = d * ((sc[is] as i8) as f32) * (q1 as f32);
                dst[yb + l + 32] = d * ((sc[is + 2] as i8) as f32) * (q2 as f32);
                dst[yb + l + 64] = d * ((sc[is + 4] as i8) as f32) * (q3 as f32);
                dst[yb + l + 96] = d * ((sc[is + 6] as i8) as f32) * (q4 as f32);
            }
        }
    }
}

pub fn dequantize_row_iq4_xs(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    let nb = out.len() / QK_K;
    assert_eq!(raw.len(), nb * BLOCK_IQ4_XS_BYTES);
    for (bi, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[bi * BLOCK_IQ4_XS_BYTES..(bi + 1) * BLOCK_IQ4_XS_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        for ib in 0..(QK_K / 32) {
            let ls = (((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0f) as u16)
                | (((scales_h >> (2 * ib)) & 3) << 4);
            let dl = d * ((ls as i32) - 32) as f32;
            let q = &qs[ib * 16..(ib + 1) * 16];
            for j in 0..16 {
                dst[ib * 32 + j] = dl * (KVALUES_IQ4NL[(q[j] & 0x0f) as usize] as f32);
                dst[ib * 32 + 16 + j] = dl * (KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32);
            }
        }
    }
}

pub fn dequantize_row_any(ty: GgmlType, raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    let expected = ty
        .nbytes(out.len())
        .map_err(|e| format!("dequantize_row_any({ty:?}): {e}"))?;
    if raw.len() != expected {
        return Err(format!(
            "dequantize_row_any({ty:?}): raw len {} != expected {expected} for len={}",
            raw.len(),
            out.len()
        ));
    }
    match ty {
        GgmlType::F32 => dequantize_row_f32(raw, out),
        GgmlType::F16 => dequantize_row_f16(raw, out),
        GgmlType::BF16 => dequantize_row_bf16(raw, out),
        GgmlType::F8E4M3 => dequantize_row_f8_e4m3(raw, out),
        GgmlType::Q8_0 => dequantize_row_q8_0(raw, out),
        GgmlType::Q4_0 => dequantize_row_q4_0(raw, out),
        GgmlType::IQ4_NL => dequantize_row_iq4_nl(raw, out),
        GgmlType::MXFP4 => dequantize_row_mxfp4(raw, out),
        GgmlType::Q2_K => dequantize_row_q2_k(raw, out),
        GgmlType::Q3_K => dequantize_row_q3_k(raw, out),
        GgmlType::Q4_K => dequantize_row_q4_k(raw, out),
        GgmlType::Q5_K => dequantize_row_q5_k(raw, out),
        GgmlType::Q6_K => dequantize_row_q6_k(raw, out),
        GgmlType::IQ4_XS => dequantize_row_iq4_xs(raw, out),
        other => {
            return Err(format!(
                "dequantize_row_any: unsupported GgmlType {other:?}"
            ));
        }
    }
    Ok(())
}

pub fn dot_q2_k_q8_k_scalar(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
    let nb = y.len();
    assert_eq!(raw_w.len(), nb * BLOCK_Q2_K_BYTES);
    let mut sumf = 0.0f32;
    for (bi, yb) in y.iter().enumerate() {
        let blk = &raw_w[bi * BLOCK_Q2_K_BYTES..(bi + 1) * BLOCK_Q2_K_BYTES];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
        let mut sum_pos = 0i32;
        let mut sum_min = 0i32;
        let mut is = 0usize;
        let mut y_off = 0usize;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for shift in (0..8).step_by(2) {
                let sc0 = scales[is];
                let mut dot0 = 0i32;
                for l in 0..16 {
                    dot0 += (((q[l] >> shift) & 3) as i32) * (yb.qs[y_off + l] as i32);
                }
                sum_pos += ((sc0 & 0x0f) as i32) * dot0;
                sum_min += ((sc0 >> 4) as i32) * (yb.bsums[is] as i32);
                is += 1;
                y_off += 16;

                let sc1 = scales[is];
                let mut dot1 = 0i32;
                for l in 0..16 {
                    dot1 += (((q[16 + l] >> shift) & 3) as i32) * (yb.qs[y_off + l] as i32);
                }
                sum_pos += ((sc1 & 0x0f) as i32) * dot1;
                sum_min += ((sc1 >> 4) as i32) * (yb.bsums[is] as i32);
                is += 1;
                y_off += 16;
            }
        }
        sumf += d * yb.d * (sum_pos as f32) - dmin * yb.d * (sum_min as f32);
    }
    sumf
}

pub fn dot_q3_k_q8_k_scalar(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
    let nb = y.len();
    assert_eq!(raw_w.len(), nb * BLOCK_Q3_K_BYTES);
    let mut sumf = 0.0f32;
    for (bi, yb) in y.iter().enumerate() {
        let blk = &raw_w[bi * BLOCK_Q3_K_BYTES..(bi + 1) * BLOCK_Q3_K_BYTES];
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let sc = unpack_q3_k_scales(&blk[96..108]);
        let d = f16_to_f32(u16::from_le_bytes([blk[108], blk[109]]));
        let mut m = 1u8;
        let mut is = 0usize;
        let mut y_off = 0usize;
        let mut sumi = 0i32;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for shift in (0..8).step_by(2) {
                let mut dot0 = 0i32;
                for l in 0..16 {
                    let q2 = ((q[l] >> shift) & 3) as i32;
                    let q3 = q2 - if (hmask[l] & m) != 0 { 0 } else { 4 };
                    dot0 += q3 * (yb.qs[y_off + l] as i32);
                }
                sumi += (sc[is] as i32) * dot0;
                is += 1;
                y_off += 16;

                let mut dot1 = 0i32;
                for l in 0..16 {
                    let q2 = ((q[16 + l] >> shift) & 3) as i32;
                    let q3 = q2 - if (hmask[16 + l] & m) != 0 { 0 } else { 4 };
                    dot1 += q3 * (yb.qs[y_off + l] as i32);
                }
                sumi += (sc[is] as i32) * dot1;
                is += 1;
                y_off += 16;
                m = m.wrapping_shl(1);
            }
        }
        sumf += d * yb.d * (sumi as f32);
    }
    sumf
}

pub fn dot_q4_k_q8_k_scalar(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
    let nb = y.len();
    assert_eq!(raw_w.len(), nb * BLOCK_Q4_K_BYTES);
    let mut sumf = 0.0f32;
    for (bi, yb) in y.iter().enumerate() {
        let blk = &raw_w[bi * BLOCK_Q4_K_BYTES..(bi + 1) * BLOCK_Q4_K_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let mut sum_pos = 0i32;
        let mut sum_min = 0i32;
        for chunk in 0..4 {
            let (sc0, m0) = get_scale_min_k4(2 * chunk, scales);
            let (sc1, m1) = get_scale_min_k4(2 * chunk + 1, scales);
            let q = &qs[chunk * 32..(chunk + 1) * 32];
            let x0 = &yb.qs[chunk * 64..chunk * 64 + 32];
            let x1 = &yb.qs[chunk * 64 + 32..chunk * 64 + 64];
            let mut dot0 = 0i32;
            let mut dot1 = 0i32;
            for l in 0..32 {
                dot0 += ((q[l] & 0x0f) as i32) * (x0[l] as i32);
                dot1 += ((q[l] >> 4) as i32) * (x1[l] as i32);
            }
            sum_pos += (sc0 as i32) * dot0 + (sc1 as i32) * dot1;
            let bs0 = (yb.bsums[chunk * 4] as i32) + (yb.bsums[chunk * 4 + 1] as i32);
            let bs1 = (yb.bsums[chunk * 4 + 2] as i32) + (yb.bsums[chunk * 4 + 3] as i32);
            sum_min += (m0 as i32) * bs0 + (m1 as i32) * bs1;
        }
        sumf += d * yb.d * (sum_pos as f32) - dmin * yb.d * (sum_min as f32);
    }
    sumf
}

pub fn dot_q5_k_q8_k_scalar(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
    let nb = y.len();
    assert_eq!(raw_w.len(), nb * BLOCK_Q5_K_BYTES);
    let mut sumf = 0.0f32;
    for (bi, yb) in y.iter().enumerate() {
        let blk = &raw_w[bi * BLOCK_Q5_K_BYTES..(bi + 1) * BLOCK_Q5_K_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let mut sum_pos = 0i32;
        let mut sum_min = 0i32;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for chunk in 0..4 {
            let (sc0, m0) = get_scale_min_k4(2 * chunk, scales);
            let (sc1, m1) = get_scale_min_k4(2 * chunk + 1, scales);
            let q = &qs[chunk * 32..(chunk + 1) * 32];
            let x0 = &yb.qs[chunk * 64..chunk * 64 + 32];
            let x1 = &yb.qs[chunk * 64 + 32..chunk * 64 + 64];
            let mut dot0 = 0i32;
            let mut dot1 = 0i32;
            for l in 0..32 {
                let w0 = ((q[l] & 0x0f) + if (qh[l] & u1) != 0 { 16 } else { 0 }) as i32;
                let w1 = ((q[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 }) as i32;
                dot0 += w0 * (x0[l] as i32);
                dot1 += w1 * (x1[l] as i32);
            }
            sum_pos += (sc0 as i32) * dot0 + (sc1 as i32) * dot1;
            let bs0 = (yb.bsums[chunk * 4] as i32) + (yb.bsums[chunk * 4 + 1] as i32);
            let bs1 = (yb.bsums[chunk * 4 + 2] as i32) + (yb.bsums[chunk * 4 + 3] as i32);
            sum_min += (m0 as i32) * bs0 + (m1 as i32) * bs1;
            u1 <<= 2;
            u2 <<= 2;
        }
        sumf += d * yb.d * (sum_pos as f32) - dmin * yb.d * (sum_min as f32);
    }
    sumf
}

pub fn dot_q6_k_q8_k_scalar(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
    let nb = y.len();
    assert_eq!(raw_w.len(), nb * BLOCK_Q6_K_BYTES);
    let mut sumf = 0.0f32;
    for (bi, yb) in y.iter().enumerate() {
        let blk = &raw_w[bi * BLOCK_Q6_K_BYTES..(bi + 1) * BLOCK_Q6_K_BYTES];
        let ql_all = &blk[0..128];
        let qh_all = &blk[128..192];
        let sc_all = &blk[192..208];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let mut sumi = 0i32;
        for half in 0..2 {
            let ql = &ql_all[half * 64..];
            let qh = &qh_all[half * 32..];
            let sc = &sc_all[half * 8..];
            let xb = &yb.qs[half * 128..];
            let mut sums = [0i32; 8];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0x0f) | ((qh[l] & 3) << 4)) as i32;
                let q2 = ((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32;
                sums[is] += q1 * (xb[l] as i32);
                sums[is + 2] += q2 * (xb[l + 32] as i32);
                sums[is + 4] += q3 * (xb[l + 64] as i32);
                sums[is + 6] += q4 * (xb[l + 96] as i32);
            }
            for s in 0..8 {
                let centered = sums[s] - 32 * (yb.bsums[half * 8 + s] as i32);
                sumi += ((sc[s] as i8) as i32) * centered;
            }
        }
        sumf += d * yb.d * (sumi as f32);
    }
    sumf
}

pub fn dot_iq4_xs_q8_k_scalar(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
    let nb = y.len();
    assert_eq!(raw_w.len(), nb * BLOCK_IQ4_XS_BYTES);
    let mut sumf = 0.0f32;
    for (bi, yb) in y.iter().enumerate() {
        let blk = &raw_w[bi * BLOCK_IQ4_XS_BYTES..(bi + 1) * BLOCK_IQ4_XS_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        let mut sumi = 0i32;
        for ib in 0..(QK_K / 32) {
            let ls = (((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0f) as u16)
                | (((scales_h >> (2 * ib)) & 3) << 4);
            let lsi = (ls as i32) - 32;
            let q = &qs[ib * 16..(ib + 1) * 16];
            let x = &yb.qs[ib * 32..(ib + 1) * 32];
            let mut dot = 0i32;
            for j in 0..16 {
                dot += (KVALUES_IQ4NL[(q[j] & 0x0f) as usize] as i32) * (x[j] as i32);
                dot += (KVALUES_IQ4NL[(q[j] >> 4) as usize] as i32) * (x[16 + j] as i32);
            }
            sumi += lsi * dot;
        }
        sumf += d * yb.d * (sumi as f32);
    }
    sumf
}

pub fn dot_q8_0_q8_0_scalar(raw_w: &[u8], y: &[BlockQ8_0Act]) -> f32 {
    let nb = y.len();
    assert_eq!(raw_w.len(), nb * BLOCK_Q8_0_BYTES);
    let mut sumf = 0.0f32;
    for (bi, yb) in y.iter().enumerate() {
        let blk = &raw_w[bi * BLOCK_Q8_0_BYTES..(bi + 1) * BLOCK_Q8_0_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let mut sumi = 0i32;
        for j in 0..QK_Q8_0 {
            sumi += ((blk[2 + j] as i8) as i32) * (yb.qs[j] as i32);
        }
        sumf += d * yb.d * (sumi as f32);
    }
    sumf
}

pub fn dot_mxfp4_q8_0_scalar(raw_w: &[u8], y: &[BlockQ8_0Act]) -> f32 {
    let nb = y.len();
    assert_eq!(raw_w.len(), nb * BLOCK_MXFP4_BYTES);
    let mut sumf = 0.0f32;
    for (bi, yb) in y.iter().enumerate() {
        let blk = &raw_w[bi * BLOCK_MXFP4_BYTES..(bi + 1) * BLOCK_MXFP4_BYTES];
        let d = e8m0_to_fp32_half(blk[0]);
        let qs = &blk[1..17];
        let mut sumi = 0i32;
        for j in 0..16 {
            let b = qs[j];
            sumi += (KVALUES_MXFP4_X2[(b & 0x0f) as usize] as i32) * (yb.qs[j] as i32);
            sumi += (KVALUES_MXFP4_X2[(b >> 4) as usize] as i32) * (yb.qs[16 + j] as i32);
        }
        sumf += d * yb.d * (sumi as f32);
    }
    sumf
}

pub fn dot_row_any_f32(ty: GgmlType, raw: &[u8], x: &[f32]) -> Result<f32, String> {
    let n = x.len();
    let expected = ty
        .nbytes(n)
        .map_err(|e| format!("dot_row_any_f32({ty:?}): {e}"))?;
    if raw.len() != expected {
        return Err(format!(
            "dot_row_any_f32({ty:?}): raw len {} != expected {expected} for len={n}",
            raw.len()
        ));
    }
    match ty {
        GgmlType::F32 => {
            let mut acc = 0.0f64;
            for (i, &xv) in x.iter().enumerate() {
                let w = f32::from_le_bytes([
                    raw[i * 4],
                    raw[i * 4 + 1],
                    raw[i * 4 + 2],
                    raw[i * 4 + 3],
                ]);
                acc += (w as f64) * (xv as f64);
            }
            Ok(acc as f32)
        }
        GgmlType::F16 => {
            let mut acc = 0.0f64;
            for (i, &xv) in x.iter().enumerate() {
                let w = f16_to_f32(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]));
                acc += (w as f64) * (xv as f64);
            }
            Ok(acc as f32)
        }
        GgmlType::BF16 => {
            let mut acc = 0.0f64;
            for (i, &xv) in x.iter().enumerate() {
                let w = bf16_to_f32(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]));
                acc += (w as f64) * (xv as f64);
            }
            Ok(acc as f32)
        }
        GgmlType::F8E4M3 => {
            let mut acc = 0.0f64;
            for (&b, &xv) in raw.iter().zip(x.iter()) {
                acc += (F8_E4M3_LUT[b as usize] as f64) * (xv as f64);
            }
            Ok(acc as f32)
        }
        GgmlType::Q8_0 => {
            let nb = n / QK_Q8_0;
            let mut acc = 0.0f64;
            for bi in 0..nb {
                let blk = &raw[bi * BLOCK_Q8_0_BYTES..(bi + 1) * BLOCK_Q8_0_BYTES];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
                let xs = &x[bi * QK_Q8_0..(bi + 1) * QK_Q8_0];
                let mut sub = 0.0f64;
                for j in 0..QK_Q8_0 {
                    sub += ((blk[2 + j] as i8) as f64) * (xs[j] as f64);
                }
                acc += d * sub;
            }
            Ok(acc as f32)
        }
        GgmlType::Q4_0 => {
            let nb = n / QK_Q4_0;
            let mut acc = 0.0f64;
            for bi in 0..nb {
                let blk = &raw[bi * BLOCK_Q4_0_BYTES..(bi + 1) * BLOCK_Q4_0_BYTES];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
                let qs = &blk[2..18];
                let xs = &x[bi * QK_Q4_0..(bi + 1) * QK_Q4_0];
                let mut sub = 0.0f64;
                for j in 0..16 {
                    sub += (((qs[j] & 0x0f) as i32 - 8) as f64) * (xs[j] as f64);
                    sub += (((qs[j] >> 4) as i32 - 8) as f64) * (xs[16 + j] as f64);
                }
                acc += d * sub;
            }
            Ok(acc as f32)
        }
        GgmlType::IQ4_NL => {
            let nb = n / QK_IQ4_NL;
            let mut acc = 0.0f64;
            for bi in 0..nb {
                let blk = &raw[bi * BLOCK_IQ4_NL_BYTES..(bi + 1) * BLOCK_IQ4_NL_BYTES];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
                let qs = &blk[2..18];
                let xs = &x[bi * QK_IQ4_NL..(bi + 1) * QK_IQ4_NL];
                let mut sub = 0.0f64;
                for j in 0..16 {
                    sub += (KVALUES_IQ4NL[(qs[j] & 0x0f) as usize] as f64) * (xs[j] as f64);
                    sub += (KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f64) * (xs[16 + j] as f64);
                }
                acc += d * sub;
            }
            Ok(acc as f32)
        }
        GgmlType::MXFP4 => {
            let nb = n / QK_MXFP4;
            let mut acc = 0.0f64;
            for bi in 0..nb {
                let blk = &raw[bi * BLOCK_MXFP4_BYTES..(bi + 1) * BLOCK_MXFP4_BYTES];
                let d = e8m0_to_fp32_half(blk[0]) as f64;
                let qs = &blk[1..17];
                let xs = &x[bi * QK_MXFP4..(bi + 1) * QK_MXFP4];
                let mut sub = 0.0f64;
                for j in 0..16 {
                    let b = qs[j];
                    sub += (KVALUES_MXFP4_X2[(b & 0x0f) as usize] as f64) * (xs[j] as f64);
                    sub += (KVALUES_MXFP4_X2[(b >> 4) as usize] as f64) * (xs[16 + j] as f64);
                }
                acc += d * sub;
            }
            Ok(acc as f32)
        }
        GgmlType::Q2_K
        | GgmlType::Q3_K
        | GgmlType::Q4_K
        | GgmlType::Q5_K
        | GgmlType::Q6_K
        | GgmlType::IQ4_XS => {
            let nb = n / QK_K;
            let mut tmp = [0.0f32; QK_K];
            let (_, blk_bytes) = ty.block_info();
            let mut acc = 0.0f64;
            for bi in 0..nb {
                let blk = &raw[bi * blk_bytes..(bi + 1) * blk_bytes];
                dequantize_row_any(ty, blk, &mut tmp)?;
                let xs = &x[bi * QK_K..(bi + 1) * QK_K];
                for j in 0..QK_K {
                    acc += (tmp[j] as f64) * (xs[j] as f64);
                }
            }
            Ok(acc as f32)
        }
        other => Err(format!("dot_row_any_f32: unsupported GgmlType {other:?}")),
    }
}

pub fn matmul_row_major_f32(
    ty: GgmlType,
    raw: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    m: usize,
    out: &mut [f32],
) -> Result<(), String> {
    if rows == 0 || cols == 0 {
        return Err(format!(
            "matmul_row_major_f32: invalid dims rows={rows} cols={cols}"
        ));
    }
    let row_bytes = ty
        .nbytes(cols)
        .map_err(|e| format!("matmul_row_major_f32({ty:?}): {e}"))?;
    let expected_raw = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| "matmul_row_major_f32 raw size overflow".to_string())?;
    if raw.len() != expected_raw {
        return Err(format!(
            "matmul_row_major_f32({ty:?}): raw len {} != expected {expected_raw}",
            raw.len()
        ));
    }
    if x.len() != m * cols {
        return Err(format!(
            "matmul_row_major_f32: x len {} != m*cols {}",
            x.len(),
            m * cols
        ));
    }
    if out.len() != m * rows {
        return Err(format!(
            "matmul_row_major_f32: out len {} != m*rows {}",
            out.len(),
            m * rows
        ));
    }
    for tok in 0..m {
        let xt = &x[tok * cols..(tok + 1) * cols];
        let ot = &mut out[tok * rows..(tok + 1) * rows];
        for r in 0..rows {
            let row = &raw[r * row_bytes..(r + 1) * row_bytes];
            ot[r] = dot_row_any_f32(ty, row, xt)?;
        }
    }
    Ok(())
}
