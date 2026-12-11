use ti_format::gguf::GgmlType;
use ti_moe::tables::{
    IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS, KVALUES_IQ4NL,
};

pub const QK_K: usize = 256;
pub const QK8_0: usize = 32;
pub const QK8_1: usize = 32;

#[repr(C)]
#[derive(Clone, Copy)]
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
#[derive(Clone, Copy)]
pub struct BlockQ8_1 {
    pub d: f32,
    pub hx: f32,
    pub qs: [i8; QK8_1],
}

impl Default for BlockQ8_1 {
    fn default() -> Self {
        Self {
            d: 0.0,
            hx: 0.0,
            qs: [0; QK8_1],
        }
    }
}

const _: () = assert!(core::mem::size_of::<BlockQ8_1>() == 40);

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
pub fn silu_f32(x: f32) -> f32 {
    let xf = x as f64;
    (xf / (1.0f64 + (-xf).exp())) as f32
}

#[inline(always)]
pub fn sigmoid_f32(x: f32) -> f32 {
    let xf = x as f64;
    (1.0f64 / (1.0f64 + (-xf).exp())) as f32
}

#[inline(always)]
pub fn softplus_f32(x: f32) -> f32 {
    let xf = x as f64;
    if xf > 20.0 {
        xf as f32
    } else {
        (1.0f64 + xf.exp()).ln() as f32
    }
}

#[inline(always)]
pub fn swiglu_clamp_scalar_f32(gate: f32, up: f32, limit: f32) -> f32 {
    let (g, u) = if limit > 1e-6 {
        let gf = (gate as f64).min(limit as f64);
        let uf = (up as f64).clamp(-(limit as f64), limit as f64);
        (gf, uf)
    } else {
        (gate as f64, up as f64)
    };
    ((g / (1.0f64 + (-g).exp())) * u) as f32
}

pub fn swiglu_clamp_inplace_f32(gate: &mut [f32], up: &[f32], limit: f32) {
    assert_eq!(gate.len(), up.len());
    for i in 0..gate.len() {
        gate[i] = swiglu_clamp_scalar_f32(gate[i], up[i], limit);
    }
}

pub fn rmsnorm_f32(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    assert_eq!(weight.len(), n);
    assert_eq!(out.len(), n);
    if n == 0 {
        return;
    }
    let mut sum_sq = 0.0f64;
    for &v in x {
        let vf = v as f64;
        sum_sq += vf * vf;
    }
    let inv = 1.0f64 / ((sum_sq / (n as f64)) + (eps as f64)).sqrt();
    for i in 0..n {
        out[i] = ((x[i] as f64) * inv * (weight[i] as f64)) as f32;
    }
}

pub fn rmsnorm_inplace_f32(x: &mut [f32], weight: &[f32], eps: f32) {
    let n = x.len();
    assert_eq!(weight.len(), n);
    if n == 0 {
        return;
    }
    let mut sum_sq = 0.0f64;
    for &v in x.iter() {
        let vf = v as f64;
        sum_sq += vf * vf;
    }
    let inv = 1.0f64 / ((sum_sq / (n as f64)) + (eps as f64)).sqrt();
    for i in 0..n {
        x[i] = ((x[i] as f64) * inv * (weight[i] as f64)) as f32;
    }
}

pub fn rmsnorm_unweighted_f32(x: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    assert_eq!(out.len(), n);
    if n == 0 {
        return;
    }
    let mut sum_sq = 0.0f64;
    for &v in x {
        let vf = v as f64;
        sum_sq += vf * vf;
    }
    let inv = 1.0f64 / ((sum_sq / (n as f64)) + (eps as f64)).sqrt();
    for i in 0..n {
        out[i] = ((x[i] as f64) * inv) as f32;
    }
}

pub fn layernorm_f32(x: &[f32], weight: &[f32], bias: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    assert_eq!(weight.len(), n);
    assert_eq!(bias.len(), n);
    assert_eq!(out.len(), n);
    if n == 0 {
        return;
    }
    let mut mean = 0.0f64;
    for &v in x {
        mean += v as f64;
    }
    mean /= n as f64;
    let mut var = 0.0f64;
    for &v in x {
        let d = (v as f64) - mean;
        var += d * d;
    }
    var /= n as f64;
    let inv = 1.0f64 / (var + (eps as f64)).sqrt();
    for i in 0..n {
        out[i] = ((((x[i] as f64) - mean) * inv) * (weight[i] as f64) + (bias[i] as f64)) as f32;
    }
}

pub fn l2_norm_fla_inplace_f32(x: &mut [f32], eps: f32) {
    let mut sum_sq = 0.0f64;
    for &v in x.iter() {
        let vf = v as f64;
        sum_sq += vf * vf;
    }
    let inv = 1.0f64 / (sum_sq + (eps as f64)).sqrt();
    for v in x.iter_mut() {
        *v = ((*v as f64) * inv) as f32;
    }
}

pub fn apply_rope_interleaved_heads_f32(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    rope_theta: f32,
) {
    assert_eq!(x.len(), n_heads * head_dim);
    assert!(rope_dim <= head_dim && rope_dim % 2 == 0);
    if rope_dim == 0 {
        return;
    }
    let half = rope_dim / 2;
    let theta = rope_theta as f64;
    let p = pos as f64;
    for pair in 0..half {
        let freq = theta.powf(-2.0 * (pair as f64) / (rope_dim as f64));
        let (sin_a, cos_a) = (p * freq).sin_cos();
        let i0 = 2 * pair;
        let i1 = i0 + 1;
        for h in 0..n_heads {
            let base = h * head_dim;
            let x0 = x[base + i0] as f64;
            let x1 = x[base + i1] as f64;
            x[base + i0] = (x0 * cos_a - x1 * sin_a) as f32;
            x[base + i1] = (x0 * sin_a + x1 * cos_a) as f32;
        }
    }
}

pub fn quantize_row_q8_k_scalar(x: &[f32], out: &mut [BlockQ8K]) {
    assert_eq!(x.len() % QK_K, 0);
    let nb = x.len() / QK_K;
    assert_eq!(out.len(), nb);

    for (blk_idx, blk) in out.iter_mut().enumerate() {
        let src = &x[blk_idx * QK_K..(blk_idx + 1) * QK_K];
        let mut max = 0.0f32;
        let mut amax = 0.0f32;
        for &v in src {
            let av = v.abs();
            if av > amax {
                amax = av;
                max = v;
            }
        }
        if amax == 0.0 {
            blk.d = 0.0;
            blk.qs.fill(0);
            blk.bsums.fill(0);
            continue;
        }
        let iscale = -127.0f32 / max;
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
// SAFETY: Caller verifies AVX-512 F/BW/VL/DQ and x.len() == out.len() * QK_K.
unsafe fn quantize_row_q8_k_avx512(x: &[f32], out: &mut [BlockQ8K]) {
    use core::arch::x86_64::*;

    let nb = x.len() / QK_K;
    // SAFETY: Caller guarantees AVX-512 F/BW/VL/DQ and x.len() == out.len() * QK_K.
    unsafe {
        let sign_mask = _mm512_set1_ps(-0.0f32);
        let v_neg127 = _mm512_set1_epi32(-127);
        let v_pos127 = _mm512_set1_epi32(127);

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
            let vmax = _mm512_max_ps(amax_v0, amax_v1);
            let m256 =
                _mm256_max_ps(_mm512_castps512_ps256(vmax), _mm512_extractf32x8_ps(vmax, 1));
            let m128 = _mm_max_ps(_mm256_castps256_ps128(m256), _mm256_extractf128_ps(m256, 1));
            let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            let amax = _mm_cvtss_f32(_mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1)));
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
                let s256 = _mm256_add_epi32(
                    _mm512_castsi512_si256(q_cl),
                    _mm512_extracti64x4_epi64(q_cl, 1),
                );
                let s128 = _mm_add_epi32(
                    _mm256_castsi256_si128(s256),
                    _mm256_extracti128_si256(s256, 1),
                );
                let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
                let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
                *blk.bsums.get_unchecked_mut(c) = _mm_cvtsi128_si32(s32) as i16;
            }
            blk.d = 1.0 / iscale;
        }
    }
}

pub fn quantize_row_q8_k(x: &[f32], out: &mut [BlockQ8K]) {
    assert_eq!(x.len() % QK_K, 0);
    let nb = x.len() / QK_K;
    assert_eq!(out.len(), nb);

    #[cfg(target_arch = "x86_64")]
    if ti_moe::isa::has_cascadelake_vnni() {
        // SAFETY: has_cascadelake_vnni verifies AVX-512F/BW/VL/DQ and lengths are asserted above.
        unsafe { quantize_row_q8_k_avx512(x, out) };
        return;
    }

    quantize_row_q8_k_scalar(x, out);
}

pub fn quantize_row_q8_1(x: &[f32], out: &mut [BlockQ8_1]) {
    assert_eq!(x.len() % QK8_1, 0);
    let nb = x.len() / QK8_1;
    assert_eq!(out.len(), nb);

    for (blk_idx, blk) in out.iter_mut().enumerate() {
        let src = &x[blk_idx * QK8_1..(blk_idx + 1) * QK8_1];
        let mut amax = 0.0f32;
        for &v in src {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        if amax == 0.0 {
            blk.d = 0.0;
            blk.hx = 0.0;
            blk.qs.fill(0);
            continue;
        }
        let d = amax / 127.0f32;
        let id = 127.0f32 / amax;
        let mut sum_q = 0i32;
        for (j, &v) in src.iter().enumerate() {
            let qc = ((v * id).round_ties_even() as i32).clamp(-127, 127) as i8;
            blk.qs[j] = qc;
            sum_q += qc as i32;
        }
        blk.d = d;
        blk.hx = d * (sum_q as f32);
    }
}

pub fn quantize_row_q8_0(x: &[f32], out: &mut [u8]) {
    assert_eq!(x.len() % QK8_0, 0);
    let nb = x.len() / QK8_0;
    assert_eq!(out.len(), nb * 34);

    for b in 0..nb {
        let src = &x[b * QK8_0..(b + 1) * QK8_0];
        let dst = &mut out[b * 34..(b + 1) * 34];
        let mut amax = 0.0f32;
        for &v in src {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        if amax == 0.0 {
            dst.fill(0);
            continue;
        }
        let d = amax / 127.0f32;
        let d_f16 = f32_to_f16(d);
        let d_actual = f16_to_f32(d_f16);
        let inv = if d_actual != 0.0 { 1.0f32 / d_actual } else { 0.0 };
        dst[0..2].copy_from_slice(&d_f16.to_le_bytes());
        for j in 0..QK8_0 {
            let q = ((src[j] * inv).round_ties_even() as i32).clamp(-127, 127) as i8;
            dst[2 + j] = q as u8;
        }
    }
}

#[inline(always)]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

pub fn dequantize_row_q8_0(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK8_0, 0);
    let nb = out.len() / QK8_0;
    assert_eq!(raw.len(), nb * 34);
    for (i, dst) in out.chunks_exact_mut(QK8_0).enumerate() {
        let blk = &raw[i * 34..(i + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for j in 0..QK8_0 {
            dst[j] = d * (blk[2 + j] as i8 as f32);
        }
    }
}

pub fn dequantize_row_q4_k(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    let nb = out.len() / QK_K;
    assert_eq!(raw.len(), nb * 144);
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * 144..(i + 1) * 144];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        for chunk in 0..4 {
            let is = chunk * 2;
            let (sc0, m0) = get_scale_min_k4(is, scales);
            let (sc1, m1) = get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc0 as f32);
            let min1 = dmin * (m0 as f32);
            let d2 = d * (sc1 as f32);
            let min2 = dmin * (m1 as f32);
            let q = &qs[chunk * 32..chunk * 32 + 32];
            let base = chunk * 64;
            for l in 0..32 {
                dst[base + l] = d1 * ((q[l] & 0x0f) as f32) - min1;
                dst[base + 32 + l] = d2 * ((q[l] >> 4) as f32) - min2;
            }
        }
    }
}

pub fn dequantize_row_iq2_xxs(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    let nb = out.len() / QK_K;
    assert_eq!(raw.len(), nb * 66);
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * 66..(i + 1) * 66];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let mut y = 0usize;
        for ib32 in 0..8 {
            let off = 2 + ib32 * 8;
            let aux0 = u32::from_le_bytes([blk[off], blk[off + 1], blk[off + 2], blk[off + 3]]);
            let aux1 = u32::from_le_bytes([blk[off + 4], blk[off + 5], blk[off + 6], blk[off + 7]]);
            let aux8 = aux0.to_le_bytes();
            let db = d * (0.5f32 + ((aux1 >> 28) as f32)) * 0.25f32;
            for l in 0..4 {
                let grid = IQ2XXS_GRID[aux8[l] as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                for j in 0..8 {
                    let s = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                    dst[y + j] = db * (grid[j] as f32) * s;
                }
                y += 8;
            }
        }
    }
}

pub fn dequantize_row_iq2_xs(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    let nb = out.len() / QK_K;
    assert_eq!(raw.len(), nb * 74);
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * 74..(i + 1) * 74];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let scales = &blk[66..74];
        let mut y = 0usize;
        for ib32 in 0..8 {
            let db = [
                d * (0.5f32 + ((scales[ib32] & 0x0f) as f32)) * 0.25f32,
                d * (0.5f32 + ((scales[ib32] >> 4) as f32)) * 0.25f32,
            ];
            for l in 0..4 {
                let qoff = 2 + (4 * ib32 + l) * 2;
                let q = u16::from_le_bytes([blk[qoff], blk[qoff + 1]]);
                let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                for j in 0..8 {
                    let s = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                    dst[y + j] = db[l / 2] * (grid[j] as f32) * s;
                }
                y += 8;
            }
        }
    }
}

pub fn dequantize_row_iq3_s(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    let nb = out.len() / QK_K;
    assert_eq!(raw.len(), nb * 110);
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * 110..(i + 1) * 110];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..66];
        let qh = &blk[66..74];
        let signs = &blk[74..106];
        let scales = &blk[106..110];
        let mut y = 0usize;
        for ib32 in 0..8 {
            let s_nib = if (ib32 & 1) == 0 {
                scales[ib32 / 2] & 0x0f
            } else {
                scales[ib32 / 2] >> 4
            };
            let db = d * (1 + 2 * (s_nib as i32)) as f32;
            let qh_b = qh[ib32] as usize;
            for l in 0..4 {
                let idx1 = (qs[8 * ib32 + 2 * l] as usize) | ((qh_b << (8 - 2 * l)) & 256);
                let idx2 = (qs[8 * ib32 + 2 * l + 1] as usize) | ((qh_b << (7 - 2 * l)) & 256);
                let g1 = IQ3S_GRID[idx1].to_le_bytes();
                let g2 = IQ3S_GRID[idx2].to_le_bytes();
                let sbyte = signs[4 * ib32 + l];
                for j in 0..4 {
                    let s1 = if (sbyte & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                    let s2 = if (sbyte & KMASK_IQ2XS[j + 4]) != 0 { -1.0f32 } else { 1.0f32 };
                    dst[y + j] = db * (g1[j] as f32) * s1;
                    dst[y + j + 4] = db * (g2[j] as f32) * s2;
                }
                y += 8;
            }
        }
    }
}

pub fn dequantize_row_iq4_xs(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    let nb = out.len() / QK_K;
    assert_eq!(raw.len(), nb * 136);
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * 136..(i + 1) * 136];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        for ib in 0..8 {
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
    let k = out.len();
    let expected = ty.nbytes(k).map_err(|e| e.to_string())?;
    if raw.len() != expected {
        return Err(format!(
            "dequantize_row_any({ty:?}): raw len {} != expected {expected} for k={k}",
            raw.len()
        ));
    }
    match ty {
        GgmlType::F32 => {
            for (dst, ch) in out.iter_mut().zip(raw.chunks_exact(4)) {
                *dst = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            }
        }
        GgmlType::F16 => {
            for (dst, ch) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *dst = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            }
        }
        GgmlType::BF16 => {
            for (dst, ch) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *dst = bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            }
        }
        GgmlType::Q8_0 => dequantize_row_q8_0(raw, out),
        GgmlType::Q4_K => dequantize_row_q4_k(raw, out),
        GgmlType::IQ2_XXS => dequantize_row_iq2_xxs(raw, out),
        GgmlType::IQ2_XS => dequantize_row_iq2_xs(raw, out),
        GgmlType::IQ3_S => dequantize_row_iq3_s(raw, out),
        GgmlType::IQ4_XS => dequantize_row_iq4_xs(raw, out),
        other => return Err(format!("glm53 unsupported quant type {other:?}")),
    }
    Ok(())
}

pub fn dot_iq2_xxs_q8_k_scalar(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
    let nb = y.len();
    assert_eq!(raw_w.len(), nb * 66);
    let mut sumf = 0.0f32;
    for (i, yb) in y.iter().enumerate() {
        let blk = &raw_w[i * 66..(i + 1) * 66];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * yb.d * 0.25f32;
        let mut q8_off = 0usize;
        for ib32 in 0..8 {
            let off = 2 + ib32 * 8;
            let aux0 = u32::from_le_bytes([blk[off], blk[off + 1], blk[off + 2], blk[off + 3]]);
            let aux1 = u32::from_le_bytes([blk[off + 4], blk[off + 5], blk[off + 6], blk[off + 7]]);
            let aux8 = aux0.to_le_bytes();
            let ls = (2 * (aux1 >> 28) + 1) as i32;
            let mut sumi = 0i32;
            for l in 0..4 {
                let grid = IQ2XXS_GRID[aux8[l] as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                for j in 0..8 {
                    let g = grid[j] as i32;
                    let q = yb.qs[q8_off + j] as i32;
                    sumi += if (signs & KMASK_IQ2XS[j]) != 0 { -g * q } else { g * q };
                }
                q8_off += 8;
            }
            sumf += d * (sumi as f32) * (ls as f32) * 0.5f32;
        }
    }
    sumf
}

pub fn dot_iq2_xs_q8_k_scalar(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
    let nb = y.len();
    assert_eq!(raw_w.len(), nb * 74);
    let mut sumf = 0.0f32;
    for (i, yb) in y.iter().enumerate() {
        let blk = &raw_w[i * 74..(i + 1) * 74];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * yb.d * 0.25f32;
        let scales = &blk[66..74];
        let mut q8_off = 0usize;
        let mut bsum = 0i32;
        for ib32 in 0..8 {
            let ls1 = (2 * (scales[ib32] & 0x0f) + 1) as i32;
            let ls2 = (2 * (scales[ib32] >> 4) + 1) as i32;
            let mut sumi1 = 0i32;
            for l in 0..2 {
                let qoff = 2 + (4 * ib32 + l) * 2;
                let q = u16::from_le_bytes([blk[qoff], blk[qoff + 1]]);
                let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                for j in 0..8 {
                    let g = grid[j] as i32;
                    let v = yb.qs[q8_off + j] as i32;
                    sumi1 += if (signs & KMASK_IQ2XS[j]) != 0 { -g * v } else { g * v };
                }
                q8_off += 8;
            }
            let mut sumi2 = 0i32;
            for l in 2..4 {
                let qoff = 2 + (4 * ib32 + l) * 2;
                let q = u16::from_le_bytes([blk[qoff], blk[qoff + 1]]);
                let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                for j in 0..8 {
                    let g = grid[j] as i32;
                    let v = yb.qs[q8_off + j] as i32;
                    sumi2 += if (signs & KMASK_IQ2XS[j]) != 0 { -g * v } else { g * v };
                }
                q8_off += 8;
            }
            bsum += sumi1 * ls1 + sumi2 * ls2;
        }
        sumf += d * (bsum as f32) * 0.5f32;
    }
    sumf
}

pub fn dot_iq3_s_q8_k_scalar(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
    let nb = y.len();
    assert_eq!(raw_w.len(), nb * 110);
    let mut sumf = 0.0f32;
    for (i, yb) in y.iter().enumerate() {
        let blk = &raw_w[i * 110..(i + 1) * 110];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * yb.d;
        let qs = &blk[2..66];
        let qh = &blk[66..74];
        let signs = &blk[74..106];
        let scales = &blk[106..110];
        let mut q8_off = 0usize;
        let mut bsum = 0i32;
        for ib32 in 0..8 {
            let s_nib = if (ib32 & 1) == 0 {
                scales[ib32 / 2] & 0x0f
            } else {
                scales[ib32 / 2] >> 4
            };
            let ls = 1 + 2 * (s_nib as i32);
            let qh_b = qh[ib32] as usize;
            let mut sumi = 0i32;
            for l in 0..4 {
                let idx1 = (qs[8 * ib32 + 2 * l] as usize) | ((qh_b << (8 - 2 * l)) & 256);
                let idx2 = (qs[8 * ib32 + 2 * l + 1] as usize) | ((qh_b << (7 - 2 * l)) & 256);
                let g1 = IQ3S_GRID[idx1].to_le_bytes();
                let g2 = IQ3S_GRID[idx2].to_le_bytes();
                let sbyte = signs[4 * ib32 + l];
                for j in 0..4 {
                    let v1 = g1[j] as i32;
                    let q1 = yb.qs[q8_off + j] as i32;
                    sumi += if (sbyte & KMASK_IQ2XS[j]) != 0 { -v1 * q1 } else { v1 * q1 };
                    let v2 = g2[j] as i32;
                    let q2 = yb.qs[q8_off + j + 4] as i32;
                    sumi += if (sbyte & KMASK_IQ2XS[j + 4]) != 0 { -v2 * q2 } else { v2 * q2 };
                }
                q8_off += 8;
            }
            bsum += sumi * ls;
        }
        sumf += d * (bsum as f32);
    }
    sumf
}

pub fn dot_iq4_xs_q8_k_scalar(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
    let nb = y.len();
    assert_eq!(raw_w.len(), nb * 136);
    let mut sumf = 0.0f32;
    for (i, yb) in y.iter().enumerate() {
        let blk = &raw_w[i * 136..(i + 1) * 136];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * yb.d;
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        let mut bsum = 0i32;
        for ib in 0..8 {
            let ls = (((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0f) as u16)
                | (((scales_h >> (2 * ib)) & 3) << 4);
            let dl = (ls as i32) - 32;
            let q = &qs[ib * 16..(ib + 1) * 16];
            let y_base = ib * 32;
            let mut sumi = 0i32;
            for j in 0..16 {
                sumi += (KVALUES_IQ4NL[(q[j] & 0x0f) as usize] as i32) * (yb.qs[y_base + j] as i32);
                sumi += (KVALUES_IQ4NL[(q[j] >> 4) as usize] as i32) * (yb.qs[y_base + 16 + j] as i32);
            }
            bsum += sumi * dl;
        }
        sumf += d * (bsum as f32);
    }
    sumf
}

pub fn dot_q4_k_q8_k_scalar(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
    let nb = y.len();
    assert_eq!(raw_w.len(), nb * 144);
    let mut sumf = 0.0f32;
    for (i, yb) in y.iter().enumerate() {
        let blk = &raw_w[i * 144..(i + 1) * 144];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * yb.d;
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])) * yb.d;
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let mut sumi = 0i32;
        let mut min_sum = 0i32;
        for chunk in 0..4 {
            let is = chunk * 2;
            let (sc0, m0) = get_scale_min_k4(is, scales);
            let (sc1, m1) = get_scale_min_k4(is + 1, scales);
            min_sum += (m0 as i32)
                * ((yb.bsums[chunk * 4] as i32) + (yb.bsums[chunk * 4 + 1] as i32))
                + (m1 as i32)
                    * ((yb.bsums[chunk * 4 + 2] as i32) + (yb.bsums[chunk * 4 + 3] as i32));
            let q = &qs[chunk * 32..chunk * 32 + 32];
            let base = chunk * 64;
            let mut s0 = 0i32;
            let mut s1 = 0i32;
            for l in 0..32 {
                s0 += ((q[l] & 0x0f) as i32) * (yb.qs[base + l] as i32);
                s1 += ((q[l] >> 4) as i32) * (yb.qs[base + 32 + l] as i32);
            }
            sumi += (sc0 as i32) * s0 + (sc1 as i32) * s1;
        }
        sumf += d * (sumi as f32) - dmin * (min_sum as f32);
    }
    sumf
}

pub fn dot_q8_0_q8_1_scalar(raw_w: &[u8], y: &[BlockQ8_1]) -> f32 {
    let nb = y.len();
    assert_eq!(raw_w.len(), nb * 34);
    let mut sumf = 0.0f32;
    for (i, yb) in y.iter().enumerate() {
        let blk = &raw_w[i * 34..(i + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * yb.d;
        let mut acc = 0i32;
        for j in 0..QK8_0 {
            acc += (blk[2 + j] as i8 as i32) * (yb.qs[j] as i32);
        }
        sumf += d * (acc as f32);
    }
    sumf
}
