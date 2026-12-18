use ti_format::gguf::GgmlType;
use ti_moe::tables::{e8m0_to_fp32_half, KVALUES_MXFP4_X2};
#[cfg(all(target_arch = "x86_64", not(miri)))]
use ti_moe::tables::KVALUES_MXFP4_X2_BIASED_U8;

pub const QK_MXFP4: usize = 32;
pub const BLOCK_MXFP4_BYTES: usize = 17;
pub const QK8_0: usize = 32;
pub const BLOCK_Q8_0_BYTES: usize = 34;
pub const QK8_1: usize = 32;
pub const R4_GROUP_ROWS: usize = 4;
pub const MAX_PACKED_M: usize = 8;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockQ8_1 {
    pub d: f32,
    pub sum_q: i32,
    pub qs: [i8; QK8_1],
}

impl Default for BlockQ8_1 {
    fn default() -> Self {
        Self {
            d: 0.0,
            sum_q: 0,
            qs: [0; QK8_1],
        }
    }
}

impl BlockQ8_1 {
    #[inline(always)]
    pub fn s_f32(&self) -> f32 {
        self.d * (self.sum_q as f32)
    }
}

const _: () = assert!(core::mem::size_of::<BlockQ8_1>() == 40);

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockMxfp4R4 {
    pub qs: [[u8; 16]; R4_GROUP_ROWS],
    pub e: [u8; R4_GROUP_ROWS],
}

impl Default for BlockMxfp4R4 {
    fn default() -> Self {
        Self {
            qs: [[0; 16]; R4_GROUP_ROWS],
            e: [0; R4_GROUP_ROWS],
        }
    }
}

const _: () = assert!(core::mem::size_of::<BlockMxfp4R4>() == 68);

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
pub fn sigmoid_f32(x: f32) -> f32 {
    let xd = x as f64;
    (1.0f64 / (1.0f64 + (-xd).exp())) as f32
}

#[inline(always)]
pub fn silu_f32(x: f32) -> f32 {
    let xd = x as f64;
    (xd / (1.0f64 + (-xd).exp())) as f32
}

#[inline(always)]
pub fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (x as f64).exp().ln_1p() as f32
    }
}

#[inline(always)]
pub fn relu2_tanh_clamp_f32(u: f32, clamp: f32) -> f32 {
    if u > 0.0 {
        let s = clamp as f64;
        let c = s * ((u as f64) / s).tanh();
        (c * c) as f32
    } else {
        0.0
    }
}

pub fn relu2_tanh_clamp_inplace(v: &mut [f32], clamp: f32) -> usize {
    let mut active = 0usize;
    let s = clamp as f64;
    let inv_s = 1.0f64 / s;
    for x in v.iter_mut() {
        let u = *x;
        if u > 0.0 {
            let c = s * ((u as f64) * inv_s).tanh();
            *x = (c * c) as f32;
            active += 1;
        } else {
            *x = 0.0;
        }
    }
    active
}

pub fn rmsnorm_f32(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> Result<(), String> {
    let n = x.len();
    if weight.len() != n || out.len() != n {
        return Err(format!(
            "rmsnorm_f32 len mismatch: x={n} weight={} out={}",
            weight.len(),
            out.len()
        ));
    }
    if n == 0 {
        return Ok(());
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
    Ok(())
}

pub fn rmsnorm_no_weight_inplace_f32(x: &mut [f32], eps: f32) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let mut sum_sq = 0.0f64;
    for &v in x.iter() {
        let vf = v as f64;
        sum_sq += vf * vf;
    }
    let inv = 1.0f64 / ((sum_sq / (n as f64)) + (eps as f64)).sqrt();
    for v in x.iter_mut() {
        *v = ((*v as f64) * inv) as f32;
    }
}

pub fn layernorm_f32(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    eps: f32,
    out: &mut [f32],
) -> Result<(), String> {
    let n = x.len();
    if weight.len() != n || bias.len() != n || out.len() != n {
        return Err(format!(
            "layernorm_f32 len mismatch: x={n} weight={} bias={} out={}",
            weight.len(),
            bias.len(),
            out.len()
        ));
    }
    if n == 0 {
        return Ok(());
    }
    let inv_n = 1.0f64 / (n as f64);
    let mut sum = 0.0f64;
    for &v in x {
        sum += v as f64;
    }
    let mean = sum * inv_n;
    let mut var_sum = 0.0f64;
    for &v in x {
        let d = (v as f64) - mean;
        var_sum += d * d;
    }
    let inv_std = 1.0f64 / (var_sum * inv_n + (eps as f64)).sqrt();
    for i in 0..n {
        let norm = ((x[i] as f64) - mean) * inv_std;
        out[i] = (norm * (weight[i] as f64) + (bias[i] as f64)) as f32;
    }
    Ok(())
}

pub fn l2_norm_inplace_f32(x: &mut [f32], eps: f32) {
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

pub fn dequantize_row_f32(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    let expected = out
        .len()
        .checked_mul(4)
        .ok_or_else(|| "dequantize_row_f32 byte length overflow".to_string())?;
    if raw.len() != expected {
        return Err(format!(
            "dequantize_row_f32 raw len {} != expected {expected}",
            raw.len()
        ));
    }
    for (dst, ch) in out.iter_mut().zip(raw.chunks_exact(4)) {
        *dst = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
    }
    Ok(())
}

pub fn dequantize_row_bf16(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    let expected = out
        .len()
        .checked_mul(2)
        .ok_or_else(|| "dequantize_row_bf16 byte length overflow".to_string())?;
    if raw.len() != expected {
        return Err(format!(
            "dequantize_row_bf16 raw len {} != expected {expected}",
            raw.len()
        ));
    }
    for (dst, ch) in out.iter_mut().zip(raw.chunks_exact(2)) {
        *dst = bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
    }
    Ok(())
}

pub fn dequantize_row_f16(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    let expected = out
        .len()
        .checked_mul(2)
        .ok_or_else(|| "dequantize_row_f16 byte length overflow".to_string())?;
    if raw.len() != expected {
        return Err(format!(
            "dequantize_row_f16 raw len {} != expected {expected}",
            raw.len()
        ));
    }
    for (dst, ch) in out.iter_mut().zip(raw.chunks_exact(2)) {
        *dst = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
    }
    Ok(())
}

pub fn dequantize_row_q8_0(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    if out.len() % QK8_0 != 0 {
        return Err(format!(
            "dequantize_row_q8_0 out len {} not divisible by {QK8_0}",
            out.len()
        ));
    }
    let nb = out.len() / QK8_0;
    let expected = nb
        .checked_mul(BLOCK_Q8_0_BYTES)
        .ok_or_else(|| "dequantize_row_q8_0 byte length overflow".to_string())?;
    if raw.len() != expected {
        return Err(format!(
            "dequantize_row_q8_0 raw len {} != expected {expected}",
            raw.len()
        ));
    }
    for (i, dst) in out.chunks_exact_mut(QK8_0).enumerate() {
        let blk = &raw[i * BLOCK_Q8_0_BYTES..(i + 1) * BLOCK_Q8_0_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for j in 0..QK8_0 {
            dst[j] = d * (blk[2 + j] as i8 as f32);
        }
    }
    Ok(())
}

pub fn dequantize_row_mxfp4(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    if out.len() % QK_MXFP4 != 0 {
        return Err(format!(
            "dequantize_row_mxfp4 out len {} not divisible by {QK_MXFP4}",
            out.len()
        ));
    }
    let nb = out.len() / QK_MXFP4;
    let expected = nb
        .checked_mul(BLOCK_MXFP4_BYTES)
        .ok_or_else(|| "dequantize_row_mxfp4 byte length overflow".to_string())?;
    if raw.len() != expected {
        return Err(format!(
            "dequantize_row_mxfp4 raw len {} != expected {expected}",
            raw.len()
        ));
    }
    for (i, dst) in out.chunks_exact_mut(QK_MXFP4).enumerate() {
        let blk = &raw[i * BLOCK_MXFP4_BYTES..(i + 1) * BLOCK_MXFP4_BYTES];
        let d = e8m0_to_fp32_half(blk[0]);
        let qs = &blk[1..17];
        for j in 0..16 {
            let b = qs[j];
            dst[j] = d * (KVALUES_MXFP4_X2[(b & 0x0f) as usize] as f32);
            dst[16 + j] = d * (KVALUES_MXFP4_X2[(b >> 4) as usize] as f32);
        }
    }
    Ok(())
}

pub fn dequantize_row_any(ty: GgmlType, raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    match ty {
        GgmlType::F32 => dequantize_row_f32(raw, out),
        GgmlType::BF16 => dequantize_row_bf16(raw, out),
        GgmlType::F16 => dequantize_row_f16(raw, out),
        GgmlType::Q8_0 => dequantize_row_q8_0(raw, out),
        GgmlType::MXFP4 => dequantize_row_mxfp4(raw, out),
        other => Err(format!("ti-nemochonk unsupported dequant type {other:?}")),
    }
}

pub fn quantize_row_q8_0(x: &[f32], out: &mut [u8]) -> Result<(), String> {
    if x.len() % QK8_0 != 0 {
        return Err(format!(
            "quantize_row_q8_0 len {} not divisible by {QK8_0}",
            x.len()
        ));
    }
    let nb = x.len() / QK8_0;
    let expected = nb
        .checked_mul(BLOCK_Q8_0_BYTES)
        .ok_or_else(|| "quantize_row_q8_0 byte length overflow".to_string())?;
    if out.len() != expected {
        return Err(format!(
            "quantize_row_q8_0 out len {} != expected {expected}",
            out.len()
        ));
    }
    for b in 0..nb {
        let src = &x[b * QK8_0..(b + 1) * QK8_0];
        let dst = &mut out[b * BLOCK_Q8_0_BYTES..(b + 1) * BLOCK_Q8_0_BYTES];
        let mut amax = 0.0f32;
        for &v in src {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        if amax == 0.0 || !amax.is_finite() {
            dst.fill(0);
            continue;
        }
        let d = amax / 127.0f32;
        let id = 127.0f32 / amax;
        let d_bits = f32_to_f16(d);
        dst[0..2].copy_from_slice(&d_bits.to_le_bytes());
        for j in 0..QK8_0 {
            let q = ((src[j] * id).round_ties_even() as i32).clamp(-127, 127) as i8;
            dst[2 + j] = q as u8;
        }
    }
    Ok(())
}

pub fn quantize_row_q8_1_scalar(x: &[f32], out: &mut [BlockQ8_1]) -> Result<(), String> {
    if x.len() % QK8_1 != 0 {
        return Err(format!(
            "quantize_row_q8_1_scalar len {} not divisible by {QK8_1}",
            x.len()
        ));
    }
    let nb = x.len() / QK8_1;
    if out.len() != nb {
        return Err(format!(
            "quantize_row_q8_1_scalar out len {} != expected {nb}",
            out.len()
        ));
    }
    for (b, blk) in out.iter_mut().enumerate() {
        let src = &x[b * QK8_1..(b + 1) * QK8_1];
        let mut amax = 0.0f32;
        for &v in src {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        if amax == 0.0 || !amax.is_finite() {
            *blk = BlockQ8_1::default();
            continue;
        }
        let d = amax / 127.0f32;
        let id = 127.0f32 / amax;
        let mut sum_q = 0i32;
        for j in 0..QK8_1 {
            let qc = ((src[j] * id).round_ties_even() as i32).clamp(-127, 127) as i8;
            blk.qs[j] = qc;
            sum_q += qc as i32;
        }
        blk.d = d;
        blk.sum_q = sum_q;
    }
    Ok(())
}

pub fn quantize_row_q8_1(x: &[f32], out: &mut [BlockQ8_1]) -> Result<(), String> {
    if x.len() % QK8_1 != 0 {
        return Err(format!(
            "quantize_row_q8_1 len {} not divisible by {QK8_1}",
            x.len()
        ));
    }
    let nb = x.len() / QK8_1;
    if out.len() != nb {
        return Err(format!(
            "quantize_row_q8_1 out len {} != expected {nb}",
            out.len()
        ));
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if ti_moe::isa::has_cascadelake_vnni() {
        // SAFETY: has_cascadelake_vnni verifies Cascade Lake AVX-512F/BW/VL/DQ and x.len() == out.len() * 32.
        unsafe { avx512::quantize_row_q8_1_avx512(x, out) };
        return Ok(());
    }
    quantize_row_q8_1_scalar(x, out)
}

pub fn quantize_dequant_q8_1_inplace_scalar(x: &mut [f32]) -> Result<usize, String> {
    if x.len() % QK8_1 != 0 {
        return Err(format!(
            "quantize_dequant_q8_1_inplace_scalar len {} not divisible by {QK8_1}",
            x.len()
        ));
    }
    let nb = x.len() / QK8_1;
    let mut active = 0usize;
    for b in 0..nb {
        let blk = &mut x[b * QK8_1..(b + 1) * QK8_1];
        let mut amax = 0.0f32;
        for &v in blk.iter() {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        if amax == 0.0 || !amax.is_finite() {
            blk.fill(0.0);
            continue;
        }
        let d = amax / 127.0f32;
        let id = 127.0f32 / amax;
        for v in blk.iter_mut() {
            let q = ((*v * id).round_ties_even() as i32).clamp(-127, 127);
            let rq = if q != 0 { (q as f32) * d } else { 0.0 };
            *v = rq;
            if rq != 0.0 {
                active += 1;
            }
        }
    }
    Ok(active)
}

pub fn quantize_dequant_q8_1_inplace(x: &mut [f32]) -> Result<usize, String> {
    if x.len() % QK8_1 != 0 {
        return Err(format!(
            "quantize_dequant_q8_1_inplace len {} not divisible by {QK8_1}",
            x.len()
        ));
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if ti_moe::isa::has_cascadelake_vnni() {
        // SAFETY: has_cascadelake_vnni verifies Cascade Lake AVX-512F/DQ and x.len() is a multiple of 32.
        return Ok(unsafe { avx512::quantize_dequant_q8_1_inplace_avx512(x) });
    }
    quantize_dequant_q8_1_inplace_scalar(x)
}

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if ti_moe::isa::has_cascadelake_vnni() && n >= 16 {
        // SAFETY: has_cascadelake_vnni verifies AVX-512F/DQ and n <= a.len().min(b.len()).
        return unsafe { avx512::dot_f32_avx512(a.as_ptr(), b.as_ptr(), n) };
    }
    let mut sum = 0.0f64;
    for i in 0..n {
        sum += (a[i] as f64) * (b[i] as f64);
    }
    sum as f32
}

#[inline]
pub fn axpy_f32(dst: &mut [f32], src: &[f32], alpha: f32) {
    let n = dst.len().min(src.len());
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if ti_moe::isa::has_cascadelake_vnni() && n >= 16 {
        // SAFETY: has_cascadelake_vnni verifies AVX-512F and n <= dst.len().min(src.len()).
        unsafe { avx512::axpy_f32_avx512(dst.as_mut_ptr(), src.as_ptr(), n, alpha) };
        return;
    }
    for i in 0..n {
        dst[i] += alpha * src[i];
    }
}

#[inline]
pub fn dot_bf16_f32(raw_row: &[u8], x: &[f32]) -> f32 {
    let n = x.len();
    if raw_row.len() < n.saturating_mul(2) {
        return 0.0;
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if ti_moe::isa::has_cascadelake_vnni() && n >= 16 {
        // SAFETY: has_cascadelake_vnni verifies AVX-512F/BW/DQ and raw_row covers 2*n bytes.
        return unsafe { avx512::dot_bf16_f32_avx512(raw_row.as_ptr(), x.as_ptr(), n) };
    }
    let mut sum = 0.0f64;
    for i in 0..n {
        let w = bf16_to_f32(u16::from_le_bytes([raw_row[2 * i], raw_row[2 * i + 1]]));
        sum += (w as f64) * (x[i] as f64);
    }
    sum as f32
}

#[inline]
pub fn dot_f16_f32(raw_row: &[u8], x: &[f32]) -> f32 {
    let n = x.len();
    if raw_row.len() < n.saturating_mul(2) {
        return 0.0;
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if ti_moe::isa::has_cascadelake_vnni() && n >= 16 {
        // SAFETY: has_cascadelake_vnni verifies AVX-512F/F16C and raw_row covers 2*n bytes.
        return unsafe { avx512::dot_f16_f32_avx512(raw_row.as_ptr(), x.as_ptr(), n) };
    }
    let mut sum = 0.0f64;
    for i in 0..n {
        let w = f16_to_f32(u16::from_le_bytes([raw_row[2 * i], raw_row[2 * i + 1]]));
        sum += (w as f64) * (x[i] as f64);
    }
    sum as f32
}

pub fn dot_q8_0_f32(raw_row: &[u8], x: &[f32]) -> f32 {
    let nb = x.len() / QK8_0;
    if x.len() % QK8_0 != 0 || raw_row.len() < nb * BLOCK_Q8_0_BYTES {
        return 0.0;
    }
    let mut total = 0.0f64;
    for b in 0..nb {
        let blk = &raw_row[b * BLOCK_Q8_0_BYTES..(b + 1) * BLOCK_Q8_0_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        let xs = &x[b * QK8_0..(b + 1) * QK8_0];
        let mut sub = 0.0f64;
        for j in 0..QK8_0 {
            sub += (blk[2 + j] as i8 as f64) * (xs[j] as f64);
        }
        total += d * sub;
    }
    total as f32
}

pub fn dot_q8_0_q8_1_scalar(raw_row: &[u8], y: &[BlockQ8_1]) -> f32 {
    let nb = y.len();
    if raw_row.len() < nb * BLOCK_Q8_0_BYTES {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for (b, yb) in y.iter().enumerate() {
        let blk = &raw_row[b * BLOCK_Q8_0_BYTES..(b + 1) * BLOCK_Q8_0_BYTES];
        let d_w = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let mut sumi = 0i32;
        for j in 0..QK8_0 {
            sumi += (blk[2 + j] as i8 as i32) * (yb.qs[j] as i32);
        }
        sum = (d_w * yb.d).mul_add(sumi as f32, sum);
    }
    sum
}

pub fn dot_mxfp4_f32_scalar(raw_row: &[u8], x: &[f32]) -> f32 {
    let nb = x.len() / QK_MXFP4;
    if x.len() % QK_MXFP4 != 0 || raw_row.len() < nb * BLOCK_MXFP4_BYTES {
        return 0.0;
    }
    let mut total = 0.0f64;
    for b in 0..nb {
        let blk = &raw_row[b * BLOCK_MXFP4_BYTES..(b + 1) * BLOCK_MXFP4_BYTES];
        let d = e8m0_to_fp32_half(blk[0]) as f64;
        let qs = &blk[1..17];
        let xs = &x[b * QK_MXFP4..(b + 1) * QK_MXFP4];
        let mut sub = 0.0f64;
        for j in 0..16 {
            let byte = qs[j];
            let w_lo = KVALUES_MXFP4_X2[(byte & 0x0f) as usize] as f64;
            let w_hi = KVALUES_MXFP4_X2[(byte >> 4) as usize] as f64;
            sub += w_lo * (xs[j] as f64) + w_hi * (xs[16 + j] as f64);
        }
        total += d * sub;
    }
    total as f32
}

pub fn dot_mxfp4_q8_0_scalar(raw_row: &[u8], y_q8_0: &[u8]) -> f32 {
    let nb = raw_row.len() / BLOCK_MXFP4_BYTES;
    if raw_row.len() != nb * BLOCK_MXFP4_BYTES || y_q8_0.len() != nb * BLOCK_Q8_0_BYTES {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for b in 0..nb {
        let wblk = &raw_row[b * BLOCK_MXFP4_BYTES..(b + 1) * BLOCK_MXFP4_BYTES];
        let yblk = &y_q8_0[b * BLOCK_Q8_0_BYTES..(b + 1) * BLOCK_Q8_0_BYTES];
        let d_w = e8m0_to_fp32_half(wblk[0]);
        let d_y = f16_to_f32(u16::from_le_bytes([yblk[0], yblk[1]]));
        let qs = &wblk[1..17];
        let mut sumi = 0i32;
        for j in 0..16 {
            let byte = qs[j];
            let w_lo = KVALUES_MXFP4_X2[(byte & 0x0f) as usize] as i32;
            let w_hi = KVALUES_MXFP4_X2[(byte >> 4) as usize] as i32;
            sumi += w_lo * (yblk[2 + j] as i8 as i32) + w_hi * (yblk[2 + 16 + j] as i8 as i32);
        }
        sum = (d_w * d_y).mul_add(sumi as f32, sum);
    }
    sum
}

pub fn dot_mxfp4_q8_1_scalar(raw_row: &[u8], y: &[BlockQ8_1]) -> f32 {
    let nb = y.len();
    if raw_row.len() < nb * BLOCK_MXFP4_BYTES {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for (b, yb) in y.iter().enumerate() {
        let blk = &raw_row[b * BLOCK_MXFP4_BYTES..(b + 1) * BLOCK_MXFP4_BYTES];
        let d_w = e8m0_to_fp32_half(blk[0]);
        let qs = &blk[1..17];
        let mut sumi = 0i32;
        for j in 0..16 {
            let byte = qs[j];
            let w_lo = KVALUES_MXFP4_X2[(byte & 0x0f) as usize] as i32;
            let w_hi = KVALUES_MXFP4_X2[(byte >> 4) as usize] as i32;
            sumi += w_lo * (yb.qs[j] as i32) + w_hi * (yb.qs[16 + j] as i32);
        }
        sum = (d_w * yb.d).mul_add(sumi as f32, sum);
    }
    sum
}

pub fn dot_mxfp4_q8_1(raw_row: &[u8], y: &[BlockQ8_1]) -> f32 {
    let nb = y.len();
    if raw_row.len() < nb * BLOCK_MXFP4_BYTES {
        return 0.0;
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if ti_moe::isa::has_cascadelake_vnni() && nb >= 4 {
        // SAFETY: has_cascadelake_vnni verifies AVX-512BW+VNNI and raw_row spans nb * 17 bytes.
        return unsafe { avx512::dot_mxfp4_q8_1_avx512(raw_row.as_ptr(), y.as_ptr(), nb) };
    }
    dot_mxfp4_q8_1_scalar(raw_row, y)
}

pub fn matvec_row_major_any(
    ty: GgmlType,
    raw: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if x.len() != cols || out.len() != rows {
        return Err(format!(
            "matvec_row_major_any dim mismatch: x={} (exp {cols}) out={} (exp {rows})",
            x.len(),
            out.len()
        ));
    }
    let row_bytes = ty.nbytes(cols).map_err(|e| e.to_string())?;
    let expected = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| "matvec_row_major_any byte length overflow".to_string())?;
    if raw.len() != expected {
        return Err(format!(
            "matvec_row_major_any raw len {} != expected {expected}",
            raw.len()
        ));
    }
    match ty {
        GgmlType::F32 => {
            for r in 0..rows {
                let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                let mut acc = 0.0f64;
                for (c, ch) in row.chunks_exact(4).enumerate() {
                    let w = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    acc += (w as f64) * (x[c] as f64);
                }
                out[r] = acc as f32;
            }
        }
        GgmlType::BF16 => {
            for r in 0..rows {
                let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                out[r] = dot_bf16_f32(row, x);
            }
        }
        GgmlType::F16 => {
            for r in 0..rows {
                let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                out[r] = dot_f16_f32(row, x);
            }
        }
        GgmlType::Q8_0 => {
            for r in 0..rows {
                let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                out[r] = dot_q8_0_f32(row, x);
            }
        }
        GgmlType::MXFP4 => {
            for r in 0..rows {
                let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                out[r] = dot_mxfp4_f32_scalar(row, x);
            }
        }
        other => {
            return Err(format!("matvec_row_major_any unsupported type {other:?}"));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_mxfp4_r4_q8_1_scalar(
    blocks: &[BlockMxfp4R4],
    rows: usize,
    nb: usize,
    row_start: usize,
    row_end: usize,
    y_rows: &[BlockQ8_1],
    m: usize,
    out: &mut [f32],
    out_stride: usize,
) -> Result<(), String> {
    if m == 0 || row_start >= row_end {
        return Ok(());
    }
    if row_end > rows || row_end > out_stride {
        return Err(format!(
            "matmul_mxfp4_r4_q8_1_scalar row_end {row_end} exceeds rows={rows} / out_stride={out_stride}"
        ));
    }
    let n_groups = rows.div_ceil(R4_GROUP_ROWS);
    let need_blocks = n_groups
        .checked_mul(nb)
        .ok_or_else(|| "R4 block count overflow".to_string())?;
    if blocks.len() < need_blocks {
        return Err(format!(
            "R4 blocks len {} < required {need_blocks}",
            blocks.len()
        ));
    }
    let need_y = m
        .checked_mul(nb)
        .ok_or_else(|| "R4 activation count overflow".to_string())?;
    if y_rows.len() < need_y {
        return Err(format!(
            "R4 y_rows len {} < required {need_y}",
            y_rows.len()
        ));
    }
    let need_out = (m - 1)
        .checked_mul(out_stride)
        .and_then(|v| v.checked_add(row_end))
        .ok_or_else(|| "R4 output length overflow".to_string())?;
    if out.len() < need_out {
        return Err(format!("R4 out len {} < required {need_out}", out.len()));
    }

    let rg_start = row_start / R4_GROUP_ROWS;
    let rg_end = row_end.div_ceil(R4_GROUP_ROWS);
    for rg in rg_start..rg_end {
        let r_base = rg * R4_GROUP_ROWS;
        let k0 = row_start.saturating_sub(r_base);
        let k1 = (row_end - r_base).min(R4_GROUP_ROWS);
        let g = &blocks[rg * nb..(rg + 1) * nb];
        for t in 0..m {
            let yt = &y_rows[t * nb..(t + 1) * nb];
            let mut acc = [0.0f32; R4_GROUP_ROWS];
            for i in 0..nb {
                let b = &g[i];
                let yb = &yt[i];
                for k in k0..k1 {
                    let d_w = e8m0_to_fp32_half(b.e[k]);
                    let qs = &b.qs[k];
                    let mut sumi = 0i32;
                    for j in 0..16 {
                        let byte = qs[j];
                        let w_lo = KVALUES_MXFP4_X2[(byte & 0x0f) as usize] as i32;
                        let w_hi = KVALUES_MXFP4_X2[(byte >> 4) as usize] as i32;
                        sumi += w_lo * (yb.qs[j] as i32) + w_hi * (yb.qs[16 + j] as i32);
                    }
                    acc[k] = (d_w * yb.d).mul_add(sumi as f32, acc[k]);
                }
            }
            let out_base = t * out_stride + r_base;
            for k in k0..k1 {
                out[out_base + k] = acc[k];
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_mxfp4_r4_q8_1(
    blocks: &[BlockMxfp4R4],
    rows: usize,
    nb: usize,
    row_start: usize,
    row_end: usize,
    y_rows: &[BlockQ8_1],
    m: usize,
    out: &mut [f32],
    out_stride: usize,
) -> Result<(), String> {
    if m == 0 || row_start >= row_end {
        return Ok(());
    }
    if row_end > rows || row_end > out_stride {
        return Err(format!(
            "matmul_mxfp4_r4_q8_1 row_end {row_end} exceeds rows={rows} / out_stride={out_stride}"
        ));
    }
    let n_groups = rows.div_ceil(R4_GROUP_ROWS);
    let need_blocks = n_groups
        .checked_mul(nb)
        .ok_or_else(|| "R4 block count overflow".to_string())?;
    if blocks.len() < need_blocks {
        return Err(format!(
            "R4 blocks len {} < required {need_blocks}",
            blocks.len()
        ));
    }
    let need_y = m
        .checked_mul(nb)
        .ok_or_else(|| "R4 activation count overflow".to_string())?;
    if y_rows.len() < need_y {
        return Err(format!(
            "R4 y_rows len {} < required {need_y}",
            y_rows.len()
        ));
    }
    let need_out = (m - 1)
        .checked_mul(out_stride)
        .and_then(|v| v.checked_add(row_end))
        .ok_or_else(|| "R4 output length overflow".to_string())?;
    if out.len() < need_out {
        return Err(format!("R4 out len {} < required {need_out}", out.len()));
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if ti_moe::isa::has_cascadelake_vnni() {
        // SAFETY: has_cascadelake_vnni verifies Cascade Lake AVX-512BW+VNNI and all slice bounds were validated above.
        unsafe {
            avx512::dispatch_mxfp4_r4_q8_1(
                blocks.as_ptr(),
                nb,
                row_start,
                row_end,
                y_rows.as_ptr(),
                m,
                out.as_mut_ptr(),
                out_stride,
            );
        }
        return Ok(());
    }

    matmul_mxfp4_r4_q8_1_scalar(
        blocks, rows, nb, row_start, row_end, y_rows, m, out, out_stride,
    )
}

pub fn matmul_mxfp4_r4_f32_exact(
    blocks: &[BlockMxfp4R4],
    rows: usize,
    nb: usize,
    row_start: usize,
    row_end: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if row_start >= row_end {
        return Ok(());
    }
    let cols = nb
        .checked_mul(QK_MXFP4)
        .ok_or_else(|| "matmul_mxfp4_r4_f32_exact cols overflow".to_string())?;
    if x.len() != cols {
        return Err(format!(
            "matmul_mxfp4_r4_f32_exact x len {} != cols {cols}",
            x.len()
        ));
    }
    if row_end > rows || out.len() < row_end {
        return Err(format!(
            "matmul_mxfp4_r4_f32_exact row_end {row_end} exceeds rows={rows} / out={}",
            out.len()
        ));
    }
    let n_groups = rows.div_ceil(R4_GROUP_ROWS);
    if blocks.len() < n_groups * nb {
        return Err(format!(
            "matmul_mxfp4_r4_f32_exact blocks len {} < {}",
            blocks.len(),
            n_groups * nb
        ));
    }
    let rg_start = row_start / R4_GROUP_ROWS;
    let rg_end = row_end.div_ceil(R4_GROUP_ROWS);
    for rg in rg_start..rg_end {
        let r_base = rg * R4_GROUP_ROWS;
        let k0 = row_start.saturating_sub(r_base);
        let k1 = (row_end - r_base).min(R4_GROUP_ROWS);
        let g = &blocks[rg * nb..(rg + 1) * nb];
        let mut acc = [0.0f64; R4_GROUP_ROWS];
        for i in 0..nb {
            let b = &g[i];
            let xs = &x[i * QK_MXFP4..(i + 1) * QK_MXFP4];
            for k in k0..k1 {
                let d_w = e8m0_to_fp32_half(b.e[k]) as f64;
                let qs = &b.qs[k];
                let mut sub = 0.0f64;
                for j in 0..16 {
                    let byte = qs[j];
                    let w_lo = KVALUES_MXFP4_X2[(byte & 0x0f) as usize] as f64;
                    let w_hi = KVALUES_MXFP4_X2[(byte >> 4) as usize] as f64;
                    sub += w_lo * (xs[j] as f64) + w_hi * (xs[16 + j] as f64);
                }
                acc[k] += d_w * sub;
            }
        }
        for k in k0..k1 {
            out[r_base + k] = acc[k] as f32;
        }
    }
    Ok(())
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx512 {
    use core::arch::x86_64::*;

    use super::{
        bf16_to_f32, f16_to_f32, BlockMxfp4R4, BlockQ8_1, BLOCK_MXFP4_BYTES, KVALUES_MXFP4_X2,
        KVALUES_MXFP4_X2_BIASED_U8, MAX_PACKED_M, R4_GROUP_ROWS,
    };
    use ti_moe::tables::e8m0_to_fp32_half;

    #[derive(Clone, Copy)]
    struct Mxfp4AvxConsts {
        zero: __m512i,
        m0f: __m512i,
        lut512: __m512i,
        one32: __m128i,
        two32: __m128i,
        c_0020: __m128i,
    }

    #[derive(Clone, Copy)]
    #[repr(align(64))]
    struct Split4Q8_1 {
        y_lo: __m512i,
        y_hi: __m512i,
        bias4: __m128i,
        yd4: __m128,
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
    // SAFETY: Caller ensures AVX-512F and AVX-512 VNNI support on target CPU.
    unsafe fn dpbusd_epi32(mut acc: __m512i, a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: Caller ensures AVX-512F and AVX-512 VNNI support on target CPU.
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

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    fn hsum_ps_512(v: __m512) -> f32 {
        let lo = _mm512_castps512_ps256(v);
        let hi = _mm512_extractf32x8_ps(v, 1);
        let s256 = _mm256_add_ps(lo, hi);
        let s128 = _mm_add_ps(_mm256_castps256_ps128(s256), _mm256_extractf128_ps(s256, 1));
        let s64 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
        let s32 = _mm_add_ss(s64, _mm_shuffle_ps(s64, s64, 1));
        _mm_cvtss_f32(s32)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    fn hsum_ps_128(v: __m128) -> f32 {
        let s64 = _mm_add_ps(v, _mm_movehl_ps(v, v));
        let s32 = _mm_add_ss(s64, _mm_shuffle_ps(s64, s64, 1));
        _mm_cvtss_f32(s32)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    fn hmax_ps_512(v: __m512) -> f32 {
        let lo = _mm512_castps512_ps256(v);
        let hi = _mm512_extractf32x8_ps(v, 1);
        let m256 = _mm256_max_ps(lo, hi);
        let m128 = _mm_max_ps(_mm256_castps256_ps128(m256), _mm256_extractf128_ps(m256, 1));
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let m32 = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
        _mm_cvtss_f32(m32)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    fn hsum_epi32_512(v: __m512i) -> i32 {
        let lo = _mm512_castsi512_si256(v);
        let hi = _mm512_extracti64x4_epi64(v, 1);
        let s256 = _mm256_add_epi32(lo, hi);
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
    // SAFETY: Caller ensures Cascade Lake AVX-512 support; KVALUES_MXFP4_X2_BIASED_U8 is 16 bytes.
    unsafe fn mxfp4_consts() -> Mxfp4AvxConsts {
        // SAFETY: KVALUES_MXFP4_X2_BIASED_U8 is a static 16-byte array valid for 128-bit load.
        unsafe {
            Mxfp4AvxConsts {
                zero: _mm512_setzero_si512(),
                m0f: _mm512_set1_epi8(0x0f),
                lut512: _mm512_broadcast_i32x4(_mm_loadu_si128(
                    KVALUES_MXFP4_X2_BIASED_U8.as_ptr() as *const __m128i,
                )),
                one32: _mm_set1_epi32(1),
                two32: _mm_set1_epi32(2),
                c_0020: _mm_set1_epi32(0x0020_0000),
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    fn e8m0_4_to_fp32_half(e: [u8; 4], c: &Mxfp4AvxConsts) -> __m128 {
        let e4 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(u32::from_le_bytes(e) as i32));
        let norm = _mm_slli_epi32(_mm_sub_epi32(e4, c.one32), 23);
        let sub = _mm_sllv_epi32(c.c_0020, e4);
        let lt2 = _mm_cmpgt_epi32(c.two32, e4);
        _mm_castsi128_ps(_mm_blendv_epi8(norm, sub, lt2))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: Caller ensures y4 points to 4 readable BlockQ8_1 elements.
    unsafe fn load_split4_q8_1(y4: *const BlockQ8_1) -> Split4Q8_1 {
        // SAFETY: y4 covers indices 0..4.
        unsafe {
            let b0 = &*y4;
            let b1 = &*y4.add(1);
            let b2 = &*y4.add(2);
            let b3 = &*y4.add(3);
            let lo0 = _mm_loadu_si128(b0.qs.as_ptr() as *const __m128i);
            let lo1 = _mm_loadu_si128(b1.qs.as_ptr() as *const __m128i);
            let lo2 = _mm_loadu_si128(b2.qs.as_ptr() as *const __m128i);
            let lo3 = _mm_loadu_si128(b3.qs.as_ptr() as *const __m128i);
            let hi0 = _mm_loadu_si128(b0.qs.as_ptr().add(16) as *const __m128i);
            let hi1 = _mm_loadu_si128(b1.qs.as_ptr().add(16) as *const __m128i);
            let hi2 = _mm_loadu_si128(b2.qs.as_ptr().add(16) as *const __m128i);
            let hi3 = _mm_loadu_si128(b3.qs.as_ptr().add(16) as *const __m128i);
            let y_lo = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set_m128i(lo1, lo0)),
                _mm256_set_m128i(lo3, lo2),
                1,
            );
            let y_hi = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set_m128i(hi1, hi0)),
                _mm256_set_m128i(hi3, hi2),
                1,
            );
            let bias4 = _mm_set_epi32(
                b3.sum_q.wrapping_mul(12),
                b2.sum_q.wrapping_mul(12),
                b1.sum_q.wrapping_mul(12),
                b0.sum_q.wrapping_mul(12),
            );
            let yd4 = _mm_set_ps(b3.d, b2.d, b1.d, b0.d);
            Split4Q8_1 {
                y_lo,
                y_hi,
                bias4,
                yd4,
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: Caller ensures Cascade Lake AVX-512BW+VNNI support.
    unsafe fn mxfp4_dot4_zmm(
        w_lo: __m512i,
        w_hi: __m512i,
        sp: &Split4Q8_1,
        c: &Mxfp4AvxConsts,
    ) -> __m128i {
        // SAFETY: Caller ensures Cascade Lake AVX-512BW+VNNI support.
        unsafe {
            let dp = dpbusd_epi32(dpbusd_epi32(c.zero, w_lo, sp.y_lo), w_hi, sp.y_hi);
            let lo256 = _mm512_castsi512_si256(dp);
            let hi256 = _mm512_extracti64x4_epi64(dp, 1);
            let h1 = _mm256_hadd_epi32(lo256, hi256);
            let h2 = _mm256_hadd_epi32(h1, h1);
            let sum4 = _mm_unpacklo_epi32(
                _mm256_castsi256_si128(h2),
                _mm256_extracti128_si256(h2, 1),
            );
            _mm_sub_epi32(sum4, sp.bias4)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: Caller ensures b0..b3 are valid pointers to 16 readable bytes each.
    unsafe fn unpack_4x16_mxfp4(
        p0: *const u8,
        p1: *const u8,
        p2: *const u8,
        p3: *const u8,
        c: &Mxfp4AvxConsts,
    ) -> (__m512i, __m512i) {
        // SAFETY: p0..p3 each cover 16 readable bytes.
        unsafe {
            let q0 = _mm_loadu_si128(p0 as *const __m128i);
            let q1 = _mm_loadu_si128(p1 as *const __m128i);
            let q2 = _mm_loadu_si128(p2 as *const __m128i);
            let q3 = _mm_loadu_si128(p3 as *const __m128i);
            let qraw = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set_m128i(q1, q0)),
                _mm256_set_m128i(q3, q2),
                1,
            );
            let w_lo = _mm512_shuffle_epi8(c.lut512, _mm512_and_si512(qraw, c.m0f));
            let w_hi = _mm512_shuffle_epi8(
                c.lut512,
                _mm512_and_si512(_mm512_srli_epi16(qraw, 4), c.m0f),
            );
            (w_lo, w_hi)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: Caller guarantees AVX-512F/BW/VL/DQ and x.len() == out.len() * 32.
    pub unsafe fn quantize_row_q8_1_avx512(x: &[f32], out: &mut [BlockQ8_1]) {
        let nb = out.len();
        let sign_mask = _mm512_set1_ps(-0.0f32);
        let v_neg127 = _mm512_set1_epi32(-127);
        let v_pos127 = _mm512_set1_epi32(127);
        for b in 0..nb {
            // SAFETY: b < nb guarantees x covers b*32..b*32+32 and out[b] is in bounds.
            unsafe {
                let src_ptr = x.as_ptr().add(b * 32);
                let v0 = _mm512_loadu_ps(src_ptr);
                let v1 = _mm512_loadu_ps(src_ptr.add(16));
                let amax = hmax_ps_512(_mm512_max_ps(
                    _mm512_andnot_ps(sign_mask, v0),
                    _mm512_andnot_ps(sign_mask, v1),
                ));
                let blk = out.get_unchecked_mut(b);
                if amax == 0.0 || !amax.is_finite() {
                    *blk = BlockQ8_1::default();
                    continue;
                }
                let d = amax / 127.0f32;
                let id = 127.0f32 / amax;
                let v_id = _mm512_set1_ps(id);
                let q0_i32 = _mm512_min_epi32(
                    _mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v0, v_id)), v_neg127),
                    v_pos127,
                );
                let q1_i32 = _mm512_min_epi32(
                    _mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v1, v_id)), v_neg127),
                    v_pos127,
                );
                let qs_ptr = blk.qs.as_mut_ptr();
                _mm_storeu_si128(qs_ptr as *mut __m128i, _mm512_cvtepi32_epi8(q0_i32));
                _mm_storeu_si128(qs_ptr.add(16) as *mut __m128i, _mm512_cvtepi32_epi8(q1_i32));
                blk.d = d;
                blk.sum_q = hsum_epi32_512(_mm512_add_epi32(q0_i32, q1_i32));
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: Caller guarantees Cascade Lake AVX-512F/DQ and x.len() is a multiple of 32.
    pub unsafe fn quantize_dequant_q8_1_inplace_avx512(x: &mut [f32]) -> usize {
        let nb = x.len() / 32;
        let sign_mask = _mm512_set1_ps(-0.0f32);
        let v_neg127 = _mm512_set1_epi32(-127);
        let v_pos127 = _mm512_set1_epi32(127);
        let v_zero_f32 = _mm512_setzero_ps();
        let mut active = 0usize;
        for b in 0..nb {
            // SAFETY: b < nb guarantees x covers b*32..b*32+32.
            unsafe {
                let ptr = x.as_mut_ptr().add(b * 32);
                let v0 = _mm512_loadu_ps(ptr);
                let v1 = _mm512_loadu_ps(ptr.add(16));
                let amax = hmax_ps_512(_mm512_max_ps(
                    _mm512_andnot_ps(sign_mask, v0),
                    _mm512_andnot_ps(sign_mask, v1),
                ));
                if amax == 0.0 || !amax.is_finite() {
                    _mm512_storeu_ps(ptr, v_zero_f32);
                    _mm512_storeu_ps(ptr.add(16), v_zero_f32);
                    continue;
                }
                let d = amax / 127.0f32;
                let id = 127.0f32 / amax;
                let v_d = _mm512_set1_ps(d);
                let v_id = _mm512_set1_ps(id);
                let q0_i32 = _mm512_min_epi32(
                    _mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v0, v_id)), v_neg127),
                    v_pos127,
                );
                let q1_i32 = _mm512_min_epi32(
                    _mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v1, v_id)), v_neg127),
                    v_pos127,
                );
                let r0 = _mm512_mul_ps(_mm512_cvtepi32_ps(q0_i32), v_d);
                let r1 = _mm512_mul_ps(_mm512_cvtepi32_ps(q1_i32), v_d);
                _mm512_storeu_ps(ptr, r0);
                _mm512_storeu_ps(ptr.add(16), r1);
                let z0 = _mm512_cmp_ps_mask(r0, v_zero_f32, _CMP_EQ_OQ);
                let z1 = _mm512_cmp_ps_mask(r1, v_zero_f32, _CMP_EQ_OQ);
                active += (32 - z0.count_ones() - z1.count_ones()) as usize;
            }
        }
        active
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: Caller guarantees AVX-512F/DQ and a/b each cover n f32s.
    pub unsafe fn dot_f32_avx512(a: *const f32, b: *const f32, n: usize) -> f32 {
        // SAFETY: Caller guarantees a and b cover n readable f32 elements.
        unsafe {
            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 32 <= n {
                acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(i)), _mm512_loadu_ps(b.add(i)), acc0);
                acc1 = _mm512_fmadd_ps(
                    _mm512_loadu_ps(a.add(i + 16)),
                    _mm512_loadu_ps(b.add(i + 16)),
                    acc1,
                );
                i += 32;
            }
            if i + 16 <= n {
                acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(i)), _mm512_loadu_ps(b.add(i)), acc0);
                i += 16;
            }
            let mut sum = hsum_ps_512(_mm512_add_ps(acc0, acc1));
            while i < n {
                sum += *a.add(i) * *b.add(i);
                i += 1;
            }
            sum
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: Caller guarantees AVX-512F and dst/src each cover n f32s.
    pub unsafe fn axpy_f32_avx512(dst: *mut f32, src: *const f32, n: usize, alpha: f32) {
        // SAFETY: Caller guarantees dst and src cover n elements.
        unsafe {
            let va = _mm512_set1_ps(alpha);
            let mut i = 0usize;
            while i + 16 <= n {
                let vd = _mm512_loadu_ps(dst.add(i));
                let vs = _mm512_loadu_ps(src.add(i));
                _mm512_storeu_ps(dst.add(i), _mm512_fmadd_ps(va, vs, vd));
                i += 16;
            }
            while i < n {
                *dst.add(i) += alpha * *src.add(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ, raw covers 2*n bytes, x covers n f32s.
    pub unsafe fn dot_bf16_f32_avx512(raw: *const u8, x: *const f32, n: usize) -> f32 {
        // SAFETY: Caller guarantees raw covers 2*n bytes and x covers n f32s.
        unsafe {
            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 32 <= n {
                let u0 = _mm256_loadu_si256(raw.add(i * 2) as *const __m256i);
                let w0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(u0), 16));
                acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x.add(i)), acc0);
                let u1 = _mm256_loadu_si256(raw.add((i + 16) * 2) as *const __m256i);
                let w1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(u1), 16));
                acc1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x.add(i + 16)), acc1);
                i += 32;
            }
            if i + 16 <= n {
                let u0 = _mm256_loadu_si256(raw.add(i * 2) as *const __m256i);
                let w0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(u0), 16));
                acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x.add(i)), acc0);
                i += 16;
            }
            let mut sum = hsum_ps_512(_mm512_add_ps(acc0, acc1));
            while i < n {
                let h = u16::from_le_bytes([*raw.add(i * 2), *raw.add(i * 2 + 1)]);
                sum += bf16_to_f32(h) * *x.add(i);
                i += 1;
            }
            sum
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: Caller guarantees AVX-512F/F16C, raw covers 2*n bytes, x covers n f32s.
    pub unsafe fn dot_f16_f32_avx512(raw: *const u8, x: *const f32, n: usize) -> f32 {
        // SAFETY: Caller guarantees raw covers 2*n bytes and x covers n f32s.
        unsafe {
            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 32 <= n {
                let u0 = _mm256_loadu_si256(raw.add(i * 2) as *const __m256i);
                acc0 = _mm512_fmadd_ps(_mm512_cvtph_ps(u0), _mm512_loadu_ps(x.add(i)), acc0);
                let u1 = _mm256_loadu_si256(raw.add((i + 16) * 2) as *const __m256i);
                acc1 = _mm512_fmadd_ps(_mm512_cvtph_ps(u1), _mm512_loadu_ps(x.add(i + 16)), acc1);
                i += 32;
            }
            if i + 16 <= n {
                let u0 = _mm256_loadu_si256(raw.add(i * 2) as *const __m256i);
                acc0 = _mm512_fmadd_ps(_mm512_cvtph_ps(u0), _mm512_loadu_ps(x.add(i)), acc0);
                i += 16;
            }
            let mut sum = hsum_ps_512(_mm512_add_ps(acc0, acc1));
            while i < n {
                let h = u16::from_le_bytes([*raw.add(i * 2), *raw.add(i * 2 + 1)]);
                sum += f16_to_f32(h) * *x.add(i);
                i += 1;
            }
            sum
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: Caller guarantees AVX-512BW+VNNI, raw covers nb*17 bytes, y covers nb BlockQ8_1s.
    pub unsafe fn dot_mxfp4_q8_1_avx512(raw: *const u8, y: *const BlockQ8_1, nb: usize) -> f32 {
        // SAFETY: Caller guarantees raw covers nb*17 bytes and y covers nb BlockQ8_1s.
        unsafe {
            let c = mxfp4_consts();
            let mut acc = _mm_setzero_ps();
            let mut i = 0usize;
            while i + 4 <= nb {
                let p0 = raw.add(i * BLOCK_MXFP4_BYTES);
                let p1 = raw.add((i + 1) * BLOCK_MXFP4_BYTES);
                let p2 = raw.add((i + 2) * BLOCK_MXFP4_BYTES);
                let p3 = raw.add((i + 3) * BLOCK_MXFP4_BYTES);
                let d4 = e8m0_4_to_fp32_half([*p0, *p1, *p2, *p3], &c);
                let (w_lo, w_hi) = unpack_4x16_mxfp4(p0.add(1), p1.add(1), p2.add(1), p3.add(1), &c);
                let sp = load_split4_q8_1(y.add(i));
                let s4 = mxfp4_dot4_zmm(w_lo, w_hi, &sp, &c);
                acc = _mm_fmadd_ps(_mm_mul_ps(sp.yd4, d4), _mm_cvtepi32_ps(s4), acc);
                i += 4;
            }
            let mut sum = hsum_ps_128(acc);
            while i < nb {
                let p = raw.add(i * BLOCK_MXFP4_BYTES);
                let d_w = e8m0_to_fp32_half(*p);
                let yb = &*y.add(i);
                let mut sumi = 0i32;
                for j in 0..16 {
                    let byte = *p.add(1 + j);
                    let w_lo = KVALUES_MXFP4_X2[(byte & 0x0f) as usize] as i32;
                    let w_hi = KVALUES_MXFP4_X2[(byte >> 4) as usize] as i32;
                    sumi += w_lo * (yb.qs[j] as i32) + w_hi * (yb.qs[16 + j] as i32);
                }
                sum = (d_w * yb.d).mul_add(sumi as f32, sum);
                i += 1;
            }
            sum
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: Caller guarantees ptr covers 4 contiguous BlockMxfp4R4 structs (272 bytes).
    unsafe fn prefetch_r4_chunk4(ptr: *const BlockMxfp4R4) {
        // SAFETY: Prefetch hints within 272-byte span.
        unsafe {
            let p = ptr as *const i8;
            _mm_prefetch(p, _MM_HINT_T0);
            _mm_prefetch(p.add(64), _MM_HINT_T0);
            _mm_prefetch(p.add(128), _MM_HINT_T0);
            _mm_prefetch(p.add(192), _MM_HINT_T0);
            _mm_prefetch(p.add(256), _MM_HINT_T0);
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: Caller guarantees valid mat/y/out bounds and Cascade Lake AVX-512BW+VNNI support.
    unsafe fn matmul_mxfp4_r4_m1_avx512(
        mat: *const BlockMxfp4R4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        y: *const BlockQ8_1,
        out: *mut f32,
    ) {
        // SAFETY: Caller guarantees valid mat, y, and out bounds for row_start..row_end and nb.
        unsafe {
            let c = mxfp4_consts();
            let rg_start = row_start / R4_GROUP_ROWS;
            let rg_end = row_end.div_ceil(R4_GROUP_ROWS);
            let total_blks = rg_end * nb;
            for rg in rg_start..rg_end {
                let r_base = rg * R4_GROUP_ROWS;
                let k0 = row_start.saturating_sub(r_base);
                let k1 = (row_end - r_base).min(R4_GROUP_ROWS);
                let g = mat.add(rg * nb);
                let mut acc = [_mm_setzero_ps(); R4_GROUP_ROWS];
                let mut i = 0usize;
                while i + 4 <= nb {
                    let blk_idx = rg * nb + i;
                    if blk_idx + 12 <= total_blks {
                        prefetch_r4_chunk4(mat.add(blk_idx + 8));
                    }
                    let b0 = &*g.add(i);
                    let b1 = &*g.add(i + 1);
                    let b2 = &*g.add(i + 2);
                    let b3 = &*g.add(i + 3);
                    let sp = load_split4_q8_1(y.add(i));
                    for k in 0..R4_GROUP_ROWS {
                        let d4 = e8m0_4_to_fp32_half([b0.e[k], b1.e[k], b2.e[k], b3.e[k]], &c);
                        let (w_lo, w_hi) = unpack_4x16_mxfp4(
                            b0.qs[k].as_ptr(),
                            b1.qs[k].as_ptr(),
                            b2.qs[k].as_ptr(),
                            b3.qs[k].as_ptr(),
                            &c,
                        );
                        let s4 = mxfp4_dot4_zmm(w_lo, w_hi, &sp, &c);
                        acc[k] = _mm_fmadd_ps(_mm_mul_ps(sp.yd4, d4), _mm_cvtepi32_ps(s4), acc[k]);
                    }
                    i += 4;
                }
                let mut sums = [
                    hsum_ps_128(acc[0]),
                    hsum_ps_128(acc[1]),
                    hsum_ps_128(acc[2]),
                    hsum_ps_128(acc[3]),
                ];
                while i < nb {
                    let b = &*g.add(i);
                    let yb = &*y.add(i);
                    for k in k0..k1 {
                        let d_w = e8m0_to_fp32_half(b.e[k]);
                        let mut sumi = 0i32;
                        for j in 0..16 {
                            let byte = b.qs[k][j];
                            let w_lo = KVALUES_MXFP4_X2[(byte & 0x0f) as usize] as i32;
                            let w_hi = KVALUES_MXFP4_X2[(byte >> 4) as usize] as i32;
                            sumi += w_lo * (yb.qs[j] as i32) + w_hi * (yb.qs[16 + j] as i32);
                        }
                        sums[k] = (d_w * yb.d).mul_add(sumi as f32, sums[k]);
                    }
                    i += 1;
                }
                for k in k0..k1 {
                    *out.add(r_base + k) = sums[k];
                }
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: Caller guarantees valid mat/y_rows/out bounds and Cascade Lake AVX-512BW+VNNI support.
    unsafe fn matmul_mxfp4_r4_mt_avx512<const M: usize>(
        mat: *const BlockMxfp4R4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        y_rows: *const BlockQ8_1,
        out: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: Caller guarantees valid mat, y_rows, and out bounds for M tokens and row_start..row_end.
        unsafe {
            let c = mxfp4_consts();
            let rg_start = row_start / R4_GROUP_ROWS;
            let rg_end = row_end.div_ceil(R4_GROUP_ROWS);
            let total_blks = rg_end * nb;
            let zero_sp = Split4Q8_1 {
                y_lo: c.zero,
                y_hi: c.zero,
                bias4: _mm_setzero_si128(),
                yd4: _mm_setzero_ps(),
            };
            let mut sps = [zero_sp; M];
            for rg in rg_start..rg_end {
                let r_base = rg * R4_GROUP_ROWS;
                let k0 = row_start.saturating_sub(r_base);
                let k1 = (row_end - r_base).min(R4_GROUP_ROWS);
                let g = mat.add(rg * nb);
                let mut acc = [[_mm_setzero_ps(); M]; R4_GROUP_ROWS];
                let mut i = 0usize;
                while i + 4 <= nb {
                    let blk_idx = rg * nb + i;
                    if blk_idx + 12 <= total_blks {
                        prefetch_r4_chunk4(mat.add(blk_idx + 8));
                    }
                    for t in 0..M {
                        sps[t] = load_split4_q8_1(y_rows.add(t * nb + i));
                    }
                    let b0 = &*g.add(i);
                    let b1 = &*g.add(i + 1);
                    let b2 = &*g.add(i + 2);
                    let b3 = &*g.add(i + 3);
                    for k in k0..k1 {
                        let d4 = e8m0_4_to_fp32_half([b0.e[k], b1.e[k], b2.e[k], b3.e[k]], &c);
                        let (w_lo, w_hi) = unpack_4x16_mxfp4(
                            b0.qs[k].as_ptr(),
                            b1.qs[k].as_ptr(),
                            b2.qs[k].as_ptr(),
                            b3.qs[k].as_ptr(),
                            &c,
                        );
                        for t in 0..M {
                            let s4 = mxfp4_dot4_zmm(w_lo, w_hi, &sps[t], &c);
                            acc[k][t] = _mm_fmadd_ps(
                                _mm_mul_ps(sps[t].yd4, d4),
                                _mm_cvtepi32_ps(s4),
                                acc[k][t],
                            );
                        }
                    }
                    i += 4;
                }
                let mut sums = [[0.0f32; M]; R4_GROUP_ROWS];
                for k in k0..k1 {
                    for t in 0..M {
                        sums[k][t] = hsum_ps_128(acc[k][t]);
                    }
                }
                while i < nb {
                    let b = &*g.add(i);
                    for k in k0..k1 {
                        let d_w = e8m0_to_fp32_half(b.e[k]);
                        for t in 0..M {
                            let yb = &*y_rows.add(t * nb + i);
                            let mut sumi = 0i32;
                            for j in 0..16 {
                                let byte = b.qs[k][j];
                                let w_lo = KVALUES_MXFP4_X2[(byte & 0x0f) as usize] as i32;
                                let w_hi = KVALUES_MXFP4_X2[(byte >> 4) as usize] as i32;
                                sumi += w_lo * (yb.qs[j] as i32) + w_hi * (yb.qs[16 + j] as i32);
                            }
                            sums[k][t] = (d_w * yb.d).mul_add(sumi as f32, sums[k][t]);
                        }
                    }
                    i += 1;
                }
                for t in 0..M {
                    let base = out.add(t * out_stride + r_base);
                    for k in k0..k1 {
                        *base.add(k) = sums[k][t];
                    }
                }
            }
        }
    }

    #[inline(always)]
    // SAFETY: Caller guarantees Cascade Lake AVX-512BW+VNNI support, chunk in 1..=MAX_PACKED_M, and valid bounds.
    unsafe fn dispatch_mxfp4_r4_q8_1_chunk(
        mat: *const BlockMxfp4R4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        y_sub: *const BlockQ8_1,
        chunk: usize,
        out_sub: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: Caller guarantees valid bounds for chunk tokens across row_start..row_end.
        unsafe {
            match chunk {
                1 => matmul_mxfp4_r4_m1_avx512(mat, nb, row_start, row_end, y_sub, out_sub),
                2 => matmul_mxfp4_r4_mt_avx512::<2>(
                    mat, nb, row_start, row_end, y_sub, out_sub, out_stride,
                ),
                3 => matmul_mxfp4_r4_mt_avx512::<3>(
                    mat, nb, row_start, row_end, y_sub, out_sub, out_stride,
                ),
                4 => matmul_mxfp4_r4_mt_avx512::<4>(
                    mat, nb, row_start, row_end, y_sub, out_sub, out_stride,
                ),
                5 => matmul_mxfp4_r4_mt_avx512::<5>(
                    mat, nb, row_start, row_end, y_sub, out_sub, out_stride,
                ),
                6 => matmul_mxfp4_r4_mt_avx512::<6>(
                    mat, nb, row_start, row_end, y_sub, out_sub, out_stride,
                ),
                7 => matmul_mxfp4_r4_mt_avx512::<7>(
                    mat, nb, row_start, row_end, y_sub, out_sub, out_stride,
                ),
                _ => matmul_mxfp4_r4_mt_avx512::<8>(
                    mat, nb, row_start, row_end, y_sub, out_sub, out_stride,
                ),
            }
        }
    }

    #[inline(always)]
    // SAFETY: Caller guarantees Cascade Lake AVX-512BW+VNNI support and valid mat/y_rows/out bounds.
    pub unsafe fn dispatch_mxfp4_r4_q8_1(
        mat: *const BlockMxfp4R4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        y_rows: *const BlockQ8_1,
        m: usize,
        out: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: Caller guarantees valid bounds across all m tokens and row_start..row_end.
        unsafe {
            if m <= MAX_PACKED_M {
                dispatch_mxfp4_r4_q8_1_chunk(mat, nb, row_start, row_end, y_rows, m, out, out_stride);
                return;
            }
            const ROW_TILE: usize = 256;
            let mut r0 = row_start;
            while r0 < row_end {
                let rg_base = (r0 / R4_GROUP_ROWS) * R4_GROUP_ROWS;
                let r1 = rg_base.saturating_add(ROW_TILE).min(row_end);
                let mut t0 = 0usize;
                while t0 < m {
                    let chunk = (m - t0).min(MAX_PACKED_M);
                    let y_sub = y_rows.add(t0 * nb);
                    let out_sub = out.add(t0 * out_stride);
                    dispatch_mxfp4_r4_q8_1_chunk(mat, nb, r0, r1, y_sub, chunk, out_sub, out_stride);
                    t0 += chunk;
                }
                r0 = r1;
            }
        }
    }
}
