pub use ti_cpu::q8_0_r16::{
    q8_0_r16_gemm_strip, q8_0_r16_gemm_strip_scalar, BlockQ8_0R16, R16ActBlock,
};
use ti_cpu::q8_0_r16::R16_ROWS;
use ti_cpu::worker_pool::PinnedWorkerPool;
use ti_format::gguf::GgmlType;
use ti_moe::tables::{e8m0_to_fp32_half, KVALUES_MXFP4_X2};

pub const KVALUES_MXFP4_X2_BIASED_128_U8: [u8; 16] = [
    128, 129, 130, 131, 132, 134, 136, 140, 128, 127, 126, 125, 124, 122, 120, 116,
];

const _: () = {
    let mut i = 0usize;
    while i < 16 {
        assert!((KVALUES_MXFP4_X2[i] as i32 + 128) as u8 == KVALUES_MXFP4_X2_BIASED_128_U8[i]);
        i += 1;
    }
};

#[inline(always)]
pub const fn ptx_byte_perm_u32(a: u32, b: u32, sel: u32) -> u32 {
    let bytes = [
        (a & 0xff) as u8,
        ((a >> 8) & 0xff) as u8,
        ((a >> 16) & 0xff) as u8,
        ((a >> 24) & 0xff) as u8,
        (b & 0xff) as u8,
        ((b >> 8) & 0xff) as u8,
        ((b >> 16) & 0xff) as u8,
        ((b >> 24) & 0xff) as u8,
    ];
    let mut out = 0u32;
    let mut lane = 0u32;
    while lane < 4 {
        let code = (sel >> (lane * 4)) & 0x0f;
        let idx = (code & 0x07) as usize;
        let v = if (code & 0x08) != 0 {
            if (bytes[idx] & 0x80) != 0 {
                0xffu8
            } else {
                0x00u8
            }
        } else {
            bytes[idx]
        };
        out |= (v as u32) << (lane * 8);
        lane += 1;
    }
    out
}

#[inline(always)]
pub const fn mxfp4_packed4_to_i8x4_byte_perm(p4: u16) -> [i8; 4] {
    let p = p4 as u32;
    let mag = p & 0x7777u32;
    let sel = (p >> 3) & 0x1111u32;
    let pos = ptx_byte_perm_u32(0x0302_0100u32, 0x0c08_0604u32, mag);
    let neg = ptx_byte_perm_u32(0xfdfe_ff00u32, 0xf4f8_fafcu32, mag);
    let msk = ptx_byte_perm_u32(0x0000_ff00u32, 0u32, sel);
    let packed = (pos & !msk) | (neg & msk);
    [
        (packed & 0xff) as u8 as i8,
        ((packed >> 8) & 0xff) as u8 as i8,
        ((packed >> 16) & 0xff) as u8 as i8,
        ((packed >> 24) & 0xff) as u8 as i8,
    ]
}

#[inline(always)]
pub const fn mxfp4_word_to_i8x2_interleaved_byte_perm(q4: u32) -> ([i8; 4], [i8; 4]) {
    let mag = q4 & 0x7777_7777u32;
    let sel = (q4 >> 3) & 0x1111_1111u32;
    let pos0 = ptx_byte_perm_u32(0x0302_0100u32, 0x0c08_0604u32, mag & 0xffffu32);
    let neg0 = ptx_byte_perm_u32(0xfdfe_ff00u32, 0xf4f8_fafcu32, mag & 0xffffu32);
    let m0 = ptx_byte_perm_u32(0x0000_ff00u32, 0u32, sel & 0xffffu32);
    let ev0 = (pos0 & !m0) | (neg0 & m0);
    let pos1 = ptx_byte_perm_u32(0x0302_0100u32, 0x0c08_0604u32, mag >> 16);
    let neg1 = ptx_byte_perm_u32(0xfdfe_ff00u32, 0xf4f8_fafcu32, mag >> 16);
    let m1 = ptx_byte_perm_u32(0x0000_ff00u32, 0u32, sel >> 16);
    let ev1 = (pos1 & !m1) | (neg1 & m1);
    (
        [
            (ev0 & 0xff) as u8 as i8,
            ((ev0 >> 8) & 0xff) as u8 as i8,
            ((ev0 >> 16) & 0xff) as u8 as i8,
            ((ev0 >> 24) & 0xff) as u8 as i8,
        ],
        [
            (ev1 & 0xff) as u8 as i8,
            ((ev1 >> 8) & 0xff) as u8 as i8,
            ((ev1 >> 16) & 0xff) as u8 as i8,
            ((ev1 >> 24) & 0xff) as u8 as i8,
        ],
    )
}

#[inline(always)]
pub const fn mxfp4_word_to_i8x2_split_byte_perm(q4: u32) -> ([i8; 4], [i8; 4]) {
    let (e0, e1) = mxfp4_word_to_i8x2_interleaved_byte_perm(q4);
    let ev0 = (e0[0] as u8 as u32)
        | ((e0[1] as u8 as u32) << 8)
        | ((e0[2] as u8 as u32) << 16)
        | ((e0[3] as u8 as u32) << 24);
    let ev1 = (e1[0] as u8 as u32)
        | ((e1[1] as u8 as u32) << 8)
        | ((e1[2] as u8 as u32) << 16)
        | ((e1[3] as u8 as u32) << 24);
    let w_lo = ptx_byte_perm_u32(ev0, ev1, 0x6420u32);
    let w_hi = ptx_byte_perm_u32(ev0, ev1, 0x7531u32);
    (
        [
            (w_lo & 0xff) as u8 as i8,
            ((w_lo >> 8) & 0xff) as u8 as i8,
            ((w_lo >> 16) & 0xff) as u8 as i8,
            ((w_lo >> 24) & 0xff) as u8 as i8,
        ],
        [
            (w_hi & 0xff) as u8 as i8,
            ((w_hi >> 8) & 0xff) as u8 as i8,
            ((w_hi >> 16) & 0xff) as u8 as i8,
            ((w_hi >> 24) & 0xff) as u8 as i8,
        ],
    )
}

#[inline(always)]
pub const fn mxfp4_word_dp4a_paired_ref(q4: u32, q8_lo: [i8; 4], q8_hi: [i8; 4]) -> i32 {
    let (ev0, ev1) = mxfp4_word_to_i8x2_interleaved_byte_perm(q4);
    let lo_u = (q8_lo[0] as u8 as u32)
        | ((q8_lo[1] as u8 as u32) << 8)
        | ((q8_lo[2] as u8 as u32) << 16)
        | ((q8_lo[3] as u8 as u32) << 24);
    let hi_u = (q8_hi[0] as u8 as u32)
        | ((q8_hi[1] as u8 as u32) << 8)
        | ((q8_hi[2] as u8 as u32) << 16)
        | ((q8_hi[3] as u8 as u32) << 24);
    let p0 = ptx_byte_perm_u32(lo_u, hi_u, 0x5140u32);
    let p1 = ptx_byte_perm_u32(lo_u, hi_u, 0x7362u32);
    let x0 = [
        (p0 & 0xff) as u8 as i8,
        ((p0 >> 8) & 0xff) as u8 as i8,
        ((p0 >> 16) & 0xff) as u8 as i8,
        ((p0 >> 24) & 0xff) as u8 as i8,
    ];
    let x1 = [
        (p1 & 0xff) as u8 as i8,
        ((p1 >> 8) & 0xff) as u8 as i8,
        ((p1 >> 16) & 0xff) as u8 as i8,
        ((p1 >> 24) & 0xff) as u8 as i8,
    ];
    (ev0[0] as i32) * (x0[0] as i32)
        + (ev0[1] as i32) * (x0[1] as i32)
        + (ev0[2] as i32) * (x0[2] as i32)
        + (ev0[3] as i32) * (x0[3] as i32)
        + (ev1[0] as i32) * (x1[0] as i32)
        + (ev1[1] as i32) * (x1[1] as i32)
        + (ev1[2] as i32) * (x1[2] as i32)
        + (ev1[3] as i32) * (x1[3] as i32)
}

pub const QK_MXFP4: usize = 32;
pub const BLOCK_MXFP4_BYTES: usize = 17;
pub const QK8_0: usize = 32;
pub const BLOCK_Q8_0_BYTES: usize = 34;
pub const QK8_1: usize = 32;
pub const QK_K: usize = 256;
pub const BLOCK_Q4_K_BYTES: usize = 144;
pub const R4_GROUP_ROWS: usize = 4;
pub const R16_GROUP_ROWS: usize = R16_ROWS;
pub const R16_DISPATCH_MIN_M: usize = 4;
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
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if ti_moe::isa::has_cascadelake_vnni() && v.len() >= 16 && clamp > 0.0 && clamp.is_finite() {
        // SAFETY: has_cascadelake_vnni verifies Cascade Lake AVX-512F/DQ support.
        return unsafe { avx512::relu2_tanh_clamp_inplace_avx512(v, clamp) };
    }
    let mut active = 0usize;
    let s = clamp as f64;
    let inv_s = 1.0f64 / s;
    let sat_thresh = s * 10.0f64;
    let sat_val = (s * s) as f32;
    for x in v.iter_mut() {
        let u = *x;
        if u > 0.0 {
            let uf = u as f64;
            *x = if uf >= sat_thresh {
                sat_val
            } else {
                let c = s * (uf * inv_s).tanh();
                (c * c) as f32
            };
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

pub fn dequantize_row_q4_k(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    if out.len() % QK_K != 0 {
        return Err(format!(
            "dequantize_row_q4_k out len {} not divisible by {QK_K}",
            out.len()
        ));
    }
    let nb = out.len() / QK_K;
    let expected = nb
        .checked_mul(BLOCK_Q4_K_BYTES)
        .ok_or_else(|| "dequantize_row_q4_k byte length overflow".to_string())?;
    if raw.len() != expected {
        return Err(format!(
            "dequantize_row_q4_k raw len {} != expected {expected}",
            raw.len()
        ));
    }
    for (bi, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[bi * BLOCK_Q4_K_BYTES..(bi + 1) * BLOCK_Q4_K_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        for pair in 0..4 {
            let is = pair * 2;
            let (sc0, m0) = get_scale_min_k4(is, scales);
            let (sc1, m1) = get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc0 as f32);
            let min1 = dmin * (m0 as f32);
            let d2 = d * (sc1 as f32);
            let min2 = dmin * (m1 as f32);
            let q = &qs[pair * 32..(pair + 1) * 32];
            let base = pair * 64;
            for l in 0..32 {
                dst[base + l] = d1 * ((q[l] & 0x0f) as f32) - min1;
                dst[base + 32 + l] = d2 * ((q[l] >> 4) as f32) - min2;
            }
        }
    }
    Ok(())
}

pub fn dot_q4_k_f32(raw: &[u8], x: &[f32]) -> Result<f32, String> {
    if x.len() % QK_K != 0 {
        return Err(format!(
            "dot_q4_k_f32 len {} not divisible by {QK_K}",
            x.len()
        ));
    }
    let nb = x.len() / QK_K;
    let expected = nb
        .checked_mul(BLOCK_Q4_K_BYTES)
        .ok_or_else(|| "dot_q4_k_f32 byte length overflow".to_string())?;
    if raw.len() != expected {
        return Err(format!(
            "dot_q4_k_f32 raw len {} != expected {expected}",
            raw.len()
        ));
    }
    let mut acc = 0.0f64;
    for (bi, xb) in x.chunks_exact(QK_K).enumerate() {
        let blk = &raw[bi * BLOCK_Q4_K_BYTES..(bi + 1) * BLOCK_Q4_K_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])) as f64;
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        for pair in 0..4 {
            let is = pair * 2;
            let (sc0, m0) = get_scale_min_k4(is, scales);
            let (sc1, m1) = get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc0 as f64);
            let min1 = dmin * (m0 as f64);
            let d2 = d * (sc1 as f64);
            let min2 = dmin * (m1 as f64);
            let q = &qs[pair * 32..(pair + 1) * 32];
            let base = pair * 64;
            for l in 0..32 {
                let w0 = d1 * ((q[l] & 0x0f) as f64) - min1;
                let w1 = d2 * ((q[l] >> 4) as f64) - min2;
                acc += w0 * (xb[base + l] as f64) + w1 * (xb[base + 32 + l] as f64);
            }
        }
    }
    Ok(acc as f32)
}

pub fn dequantize_row_any(ty: GgmlType, raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    match ty {
        GgmlType::F32 => dequantize_row_f32(raw, out),
        GgmlType::BF16 => dequantize_row_bf16(raw, out),
        GgmlType::F16 => dequantize_row_f16(raw, out),
        GgmlType::Q8_0 => dequantize_row_q8_0(raw, out),
        GgmlType::Q4_K => dequantize_row_q4_k(raw, out),
        GgmlType::MXFP4 => dequantize_row_mxfp4(raw, out),
        other => Err(format!("ti-nemochonk unsupported dequant type {other:?}")),
    }
}

pub fn quantize_row_q4_k(x: &[f32], out_raw: &mut [u8]) -> Result<(), String> {
    if x.len() % QK_K != 0 {
        return Err(format!(
            "quantize_row_q4_k len {} not divisible by {QK_K}",
            x.len()
        ));
    }
    let nb = x.len() / QK_K;
    let expected = nb
        .checked_mul(BLOCK_Q4_K_BYTES)
        .ok_or_else(|| "quantize_row_q4_k byte length overflow".to_string())?;
    if out_raw.len() != expected {
        return Err(format!(
            "quantize_row_q4_k out_raw len {} != expected {expected}",
            out_raw.len()
        ));
    }
    for (i, block) in x.chunks_exact(QK_K).enumerate() {
        let mut sc_f = [0.0f32; 8];
        let mut mn_f = [0.0f32; 8];
        let mut max_sc = 0.0f32;
        let mut max_mn = 0.0f32;
        let mut all_finite = true;
        for g in 0..8 {
            let sub = &block[g * 32..(g + 1) * 32];
            let mut vmin = 0.0f32;
            let mut vmax = f32::NEG_INFINITY;
            for &v in sub {
                if !v.is_finite() {
                    all_finite = false;
                    break;
                }
                if v < vmin {
                    vmin = v;
                }
                if v > vmax {
                    vmax = v;
                }
            }
            if !all_finite {
                break;
            }
            let sc = (vmax - vmin).max(0.0) / 15.0;
            let mn = -vmin;
            sc_f[g] = sc;
            mn_f[g] = mn;
            if sc > max_sc {
                max_sc = sc;
            }
            if mn > max_mn {
                max_mn = mn;
            }
        }
        let dst = &mut out_raw[i * BLOCK_Q4_K_BYTES..(i + 1) * BLOCK_Q4_K_BYTES];
        if !all_finite || (max_sc == 0.0 && max_mn == 0.0) {
            dst.fill(0);
            continue;
        }
        let d_h = f32_to_f16(max_sc / 63.0);
        let dmin_h = f32_to_f16(max_mn / 63.0);
        let d_eff = f16_to_f32(d_h);
        let dmin_eff = f16_to_f32(dmin_h);
        let mut sc_q = [0u8; 8];
        let mut mn_q = [0u8; 8];
        for g in 0..8 {
            sc_q[g] = if d_eff > 0.0 {
                (sc_f[g] / d_eff).round().clamp(0.0, 63.0) as u8
            } else {
                0
            };
            mn_q[g] = if dmin_eff > 0.0 {
                (mn_f[g] / dmin_eff).round().clamp(0.0, 63.0) as u8
            } else {
                0
            };
        }
        let db = d_h.to_le_bytes();
        let dmb = dmin_h.to_le_bytes();
        dst[0] = db[0];
        dst[1] = db[1];
        dst[2] = dmb[0];
        dst[3] = dmb[1];
        let scales = &mut dst[4..16];
        for j in 0..4 {
            scales[j] = (sc_q[j] & 63) | ((sc_q[j + 4] >> 4) << 6);
            scales[j + 4] = (mn_q[j] & 63) | ((mn_q[j + 4] >> 4) << 6);
            scales[j + 8] = (sc_q[j + 4] & 0x0f) | ((mn_q[j + 4] & 0x0f) << 4);
        }
        let qs = &mut dst[16..144];
        for pair in 0..4 {
            let d1 = d_eff * (sc_q[pair * 2] as f32);
            let m1 = dmin_eff * (mn_q[pair * 2] as f32);
            let d2 = d_eff * (sc_q[pair * 2 + 1] as f32);
            let m2 = dmin_eff * (mn_q[pair * 2 + 1] as f32);
            let inv1 = if d1 > 0.0 { 1.0 / d1 } else { 0.0 };
            let inv2 = if d2 > 0.0 { 1.0 / d2 } else { 0.0 };
            let base_x = pair * 64;
            let base_q = pair * 32;
            for l in 0..32 {
                let q0 = ((block[base_x + l] + m1) * inv1)
                    .round()
                    .clamp(0.0, 15.0) as u8;
                let q1 = ((block[base_x + 32 + l] + m2) * inv2)
                    .round()
                    .clamp(0.0, 15.0) as u8;
                qs[base_q + l] = q0 | (q1 << 4);
            }
        }
    }
    Ok(())
}

pub fn quantize_bf16_to_q4_k_row(raw_bf16: &[u8], out_q4_k: &mut [u8]) -> Result<(), String> {
    let blk_bf16_bytes = QK_K * 2;
    if raw_bf16.len() % blk_bf16_bytes != 0 {
        return Err(format!(
            "quantize_bf16_to_q4_k_row raw_bf16 len {} not divisible by {blk_bf16_bytes}",
            raw_bf16.len()
        ));
    }
    let cols = raw_bf16.len() / 2;
    quantize_src_row_to_q4_k(GgmlType::BF16, raw_bf16, cols, out_q4_k)
}

pub fn quantize_src_row_to_q4_k(
    src_ty: GgmlType,
    raw_row: &[u8],
    cols: usize,
    out_q4_k: &mut [u8],
) -> Result<(), String> {
    if cols % QK_K != 0 {
        return Err(format!(
            "quantize_src_row_to_q4_k cols {cols} not divisible by {QK_K}"
        ));
    }
    let nb = cols / QK_K;
    let exp_in = src_ty.nbytes(cols).map_err(|e| e.to_string())?;
    let exp_out = nb
        .checked_mul(BLOCK_Q4_K_BYTES)
        .ok_or_else(|| "quantize_src_row_to_q4_k output len overflow".to_string())?;
    if raw_row.len() != exp_in {
        return Err(format!(
            "quantize_src_row_to_q4_k raw len {} != expected {exp_in} for {src_ty:?}",
            raw_row.len()
        ));
    }
    if out_q4_k.len() != exp_out {
        return Err(format!(
            "quantize_src_row_to_q4_k out len {} != expected {exp_out}",
            out_q4_k.len()
        ));
    }
    if src_ty == GgmlType::Q4_K {
        out_q4_k.copy_from_slice(raw_row);
        return Ok(());
    }
    let blk_in_bytes = match src_ty {
        GgmlType::BF16 | GgmlType::F16 => QK_K * 2,
        GgmlType::F32 => QK_K * 4,
        GgmlType::Q8_0 => (QK_K / QK8_0) * BLOCK_Q8_0_BYTES,
        other => {
            return Err(format!(
                "quantize_src_row_to_q4_k unsupported source dtype {other:?}"
            ));
        }
    };
    let mut blk_f32 = [0.0f32; QK_K];
    for bi in 0..nb {
        let src_blk = &raw_row[bi * blk_in_bytes..(bi + 1) * blk_in_bytes];
        match src_ty {
            GgmlType::BF16 => dequantize_row_bf16(src_blk, &mut blk_f32)?,
            GgmlType::F16 => dequantize_row_f16(src_blk, &mut blk_f32)?,
            GgmlType::F32 => dequantize_row_f32(src_blk, &mut blk_f32)?,
            GgmlType::Q8_0 => dequantize_row_q8_0(src_blk, &mut blk_f32)?,
            other => {
                return Err(format!(
                    "quantize_src_row_to_q4_k unsupported source dtype {other:?}"
                ));
            }
        }
        quantize_row_q4_k(
            &blk_f32,
            &mut out_q4_k[bi * BLOCK_Q4_K_BYTES..(bi + 1) * BLOCK_Q4_K_BYTES],
        )?;
    }
    Ok(())
}

pub fn quantize_matrix_to_q4_k_into_parallel(
    src_ty: GgmlType,
    raw: &[u8],
    rows: usize,
    cols: usize,
    out_q4_k: &mut [u8],
    pool: Option<&PinnedWorkerPool>,
) -> Result<(), String> {
    if cols % QK_K != 0 {
        return Err(format!(
            "quantize_matrix_to_q4_k_into_parallel cols {cols} not divisible by {QK_K}"
        ));
    }
    if !matches!(
        src_ty,
        GgmlType::BF16 | GgmlType::Q8_0 | GgmlType::F16 | GgmlType::F32 | GgmlType::Q4_K
    ) {
        return Err(format!(
            "quantize_matrix_to_q4_k_into_parallel unsupported source dtype {src_ty:?}"
        ));
    }
    let src_row_bytes = src_ty.nbytes(cols).map_err(|e| e.to_string())?;
    let dst_row_bytes = (cols / QK_K)
        .checked_mul(BLOCK_Q4_K_BYTES)
        .ok_or_else(|| "quantize_matrix_to_q4_k_into_parallel dst_row_bytes overflow".to_string())?;
    let expected_src = rows
        .checked_mul(src_row_bytes)
        .ok_or_else(|| "quantize_matrix_to_q4_k_into_parallel src len overflow".to_string())?;
    let expected_dst = rows
        .checked_mul(dst_row_bytes)
        .ok_or_else(|| "quantize_matrix_to_q4_k_into_parallel dst len overflow".to_string())?;
    if raw.len() != expected_src {
        return Err(format!(
            "quantize_matrix_to_q4_k_into_parallel raw len {} != expected {expected_src}",
            raw.len()
        ));
    }
    if out_q4_k.len() != expected_dst {
        return Err(format!(
            "quantize_matrix_to_q4_k_into_parallel out len {} != expected {expected_dst}",
            out_q4_k.len()
        ));
    }
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    if src_ty == GgmlType::Q4_K {
        out_q4_k.copy_from_slice(raw);
        return Ok(());
    }
    if let Some(p) = pool.filter(|p| p.n_threads() > 1 && rows >= 16) {
        let chunk_rows = (rows / (p.n_threads() * 4)).clamp(8, 128);
        let n_chunks = rows.div_ceil(chunk_rows);

        struct ParQ4kCtx<'a> {
            src_ty: GgmlType,
            raw: &'a [u8],
            rows: usize,
            cols: usize,
            chunk_rows: usize,
            src_row_bytes: usize,
            dst_row_bytes: usize,
            out_ptr: QuantsSyncMutPtr<u8>,
        }

        fn worker_q4k(ctx: &ParQ4kCtx<'_>, c_idx: usize) {
            let r0 = c_idx * ctx.chunk_rows;
            let r1 = (r0 + ctx.chunk_rows).min(ctx.rows);
            for r in r0..r1 {
                let src_row = &ctx.raw[r * ctx.src_row_bytes..(r + 1) * ctx.src_row_bytes];
                let dst_off = r * ctx.dst_row_bytes;
                // SAFETY: Unique c_idx partitions 0..rows into strictly disjoint row slices of out_q4_k.
                let dst_row = unsafe {
                    core::slice::from_raw_parts_mut(ctx.out_ptr.0.add(dst_off), ctx.dst_row_bytes)
                };
                let _ = quantize_src_row_to_q4_k(ctx.src_ty, src_row, ctx.cols, dst_row);
            }
        }

        let ctx = ParQ4kCtx {
            src_ty,
            raw,
            rows,
            cols,
            chunk_rows,
            src_row_bytes,
            dst_row_bytes,
            out_ptr: QuantsSyncMutPtr(out_q4_k.as_mut_ptr()),
        };
        p.parallel_for(n_chunks, &ctx, worker_q4k);
        return Ok(());
    }
    for r in 0..rows {
        let src_row = &raw[r * src_row_bytes..(r + 1) * src_row_bytes];
        let dst_row = &mut out_q4_k[r * dst_row_bytes..(r + 1) * dst_row_bytes];
        quantize_src_row_to_q4_k(src_ty, src_row, cols, dst_row)?;
    }
    Ok(())
}

pub fn quantize_matrix_to_q4_k_parallel(
    src_ty: GgmlType,
    raw: &[u8],
    rows: usize,
    cols: usize,
    pool: Option<&PinnedWorkerPool>,
) -> Result<Vec<u8>, String> {
    if cols % QK_K != 0 {
        return Err(format!(
            "quantize_matrix_to_q4_k_parallel cols {cols} not divisible by {QK_K}"
        ));
    }
    let out_bytes = rows
        .checked_mul(cols / QK_K)
        .and_then(|v| v.checked_mul(BLOCK_Q4_K_BYTES))
        .ok_or_else(|| "quantize_matrix_to_q4_k_parallel output size overflow".to_string())?;
    let mut out = vec![0u8; out_bytes];
    quantize_matrix_to_q4_k_into_parallel(src_ty, raw, rows, cols, &mut out, pool)?;
    Ok(out)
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

pub fn quantize_bf16_to_q8_0_row_scalar(raw_bf16: &[u8], out_q8_0: &mut [u8]) -> Result<(), String> {
    let blk_bf16_bytes = QK8_0 * 2;
    if raw_bf16.len() % blk_bf16_bytes != 0 {
        return Err(format!(
            "quantize_bf16_to_q8_0_row_scalar raw_bf16 len {} not divisible by {blk_bf16_bytes}",
            raw_bf16.len()
        ));
    }
    let nb = raw_bf16.len() / blk_bf16_bytes;
    let expected = nb
        .checked_mul(BLOCK_Q8_0_BYTES)
        .ok_or_else(|| "quantize_bf16_to_q8_0_row_scalar byte length overflow".to_string())?;
    if out_q8_0.len() != expected {
        return Err(format!(
            "quantize_bf16_to_q8_0_row_scalar out len {} != expected {expected}",
            out_q8_0.len()
        ));
    }
    let mut vals = [0.0f32; QK8_0];
    for b in 0..nb {
        let src = &raw_bf16[b * blk_bf16_bytes..(b + 1) * blk_bf16_bytes];
        let dst = &mut out_q8_0[b * BLOCK_Q8_0_BYTES..(b + 1) * BLOCK_Q8_0_BYTES];
        let mut amax = 0.0f32;
        for j in 0..QK8_0 {
            let v = bf16_to_f32(u16::from_le_bytes([src[2 * j], src[2 * j + 1]]));
            vals[j] = v;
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
            let q = ((vals[j] * id).round_ties_even() as i32).clamp(-127, 127) as i8;
            dst[2 + j] = q as u8;
        }
    }
    Ok(())
}

pub fn quantize_bf16_to_q8_0_row(raw_bf16: &[u8], out_q8_0: &mut [u8]) -> Result<(), String> {
    let blk_bf16_bytes = QK8_0 * 2;
    if raw_bf16.len() % blk_bf16_bytes != 0 {
        return Err(format!(
            "quantize_bf16_to_q8_0_row raw_bf16 len {} not divisible by {blk_bf16_bytes}",
            raw_bf16.len()
        ));
    }
    let nb = raw_bf16.len() / blk_bf16_bytes;
    let expected = nb
        .checked_mul(BLOCK_Q8_0_BYTES)
        .ok_or_else(|| "quantize_bf16_to_q8_0_row byte length overflow".to_string())?;
    if out_q8_0.len() != expected {
        return Err(format!(
            "quantize_bf16_to_q8_0_row out len {} != expected {expected}",
            out_q8_0.len()
        ));
    }
    if nb == 0 {
        return Ok(());
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if ti_moe::isa::has_cascadelake_vnni() {
        // SAFETY: has_cascadelake_vnni verifies Cascade Lake AVX-512F/BW/DQ and slice lengths match nb blocks.
        unsafe { avx512::quantize_bf16_row_to_q8_0_avx512(raw_bf16.as_ptr(), out_q8_0.as_mut_ptr(), nb) };
        return Ok(());
    }
    quantize_bf16_to_q8_0_row_scalar(raw_bf16, out_q8_0)
}

struct QuantsSyncMutPtr<T>(*mut T);

// SAFETY: Parallel quantization workers access strictly disjoint row slices indexed by unique chunk IDs.
unsafe impl<T: Send> Sync for QuantsSyncMutPtr<T> {}

pub fn quantize_bf16_to_q8_0_parallel(
    raw_bf16: &[u8],
    rows: usize,
    cols: usize,
    out_q8_0: &mut [u8],
    pool: Option<&PinnedWorkerPool>,
) -> Result<(), String> {
    if cols % QK8_0 != 0 {
        return Err(format!(
            "quantize_bf16_to_q8_0_parallel cols {cols} not divisible by {QK8_0}"
        ));
    }
    let nb_row = cols / QK8_0;
    let src_row_bytes = cols
        .checked_mul(2)
        .ok_or_else(|| "quantize_bf16_to_q8_0_parallel src_row_bytes overflow".to_string())?;
    let dst_row_bytes = nb_row
        .checked_mul(BLOCK_Q8_0_BYTES)
        .ok_or_else(|| "quantize_bf16_to_q8_0_parallel dst_row_bytes overflow".to_string())?;
    let expected_src = rows
        .checked_mul(src_row_bytes)
        .ok_or_else(|| "quantize_bf16_to_q8_0_parallel src len overflow".to_string())?;
    let expected_dst = rows
        .checked_mul(dst_row_bytes)
        .ok_or_else(|| "quantize_bf16_to_q8_0_parallel dst len overflow".to_string())?;
    if raw_bf16.len() != expected_src {
        return Err(format!(
            "quantize_bf16_to_q8_0_parallel raw_bf16 len {} != expected {expected_src}",
            raw_bf16.len()
        ));
    }
    if out_q8_0.len() != expected_dst {
        return Err(format!(
            "quantize_bf16_to_q8_0_parallel out_q8_0 len {} != expected {expected_dst}",
            out_q8_0.len()
        ));
    }
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    if let Some(p) = pool.filter(|p| p.n_threads() > 1 && rows >= 32) {
        let chunk_rows = (rows / (p.n_threads() * 4)).clamp(16, 256);
        let n_chunks = rows.div_ceil(chunk_rows);

        struct ParBf16Q8Ctx<'a> {
            raw_bf16: &'a [u8],
            rows: usize,
            chunk_rows: usize,
            src_row_bytes: usize,
            dst_row_bytes: usize,
            out_ptr: QuantsSyncMutPtr<u8>,
        }

        fn worker_bf16_q8(ctx: &ParBf16Q8Ctx<'_>, c_idx: usize) {
            let r0 = c_idx * ctx.chunk_rows;
            let r1 = (r0 + ctx.chunk_rows).min(ctx.rows);
            if r0 >= r1 {
                return;
            }
            let src = &ctx.raw_bf16[r0 * ctx.src_row_bytes..r1 * ctx.src_row_bytes];
            let dst_off = r0 * ctx.dst_row_bytes;
            let dst_len = (r1 - r0) * ctx.dst_row_bytes;
            // SAFETY: Unique c_idx partitions 0..rows into strictly disjoint [r0..r1] byte ranges of out_q8_0.
            let dst = unsafe { core::slice::from_raw_parts_mut(ctx.out_ptr.0.add(dst_off), dst_len) };
            let _ = quantize_bf16_to_q8_0_row(src, dst);
        }

        let ctx = ParBf16Q8Ctx {
            raw_bf16,
            rows,
            chunk_rows,
            src_row_bytes,
            dst_row_bytes,
            out_ptr: QuantsSyncMutPtr(out_q8_0.as_mut_ptr()),
        };
        p.parallel_for(n_chunks, &ctx, worker_bf16_q8);
        return Ok(());
    }
    quantize_bf16_to_q8_0_row(raw_bf16, out_q8_0)
}

pub fn quantize_bf16_matrix_to_q8_0_parallel(
    raw_bf16: &[u8],
    rows: usize,
    cols: usize,
    pool: Option<&PinnedWorkerPool>,
) -> Result<Vec<u8>, String> {
    if cols % QK8_0 != 0 {
        return Err(format!(
            "quantize_bf16_matrix_to_q8_0_parallel cols {cols} not divisible by {QK8_0}"
        ));
    }
    let out_bytes = rows
        .checked_mul(cols / QK8_0)
        .and_then(|v| v.checked_mul(BLOCK_Q8_0_BYTES))
        .ok_or_else(|| "quantize_bf16_matrix_to_q8_0_parallel output size overflow".to_string())?;
    let mut out = vec![0u8; out_bytes];
    quantize_bf16_to_q8_0_parallel(raw_bf16, rows, cols, &mut out, pool)?;
    Ok(out)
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
        GgmlType::Q4_K => {
            for r in 0..rows {
                let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                out[r] = dot_q4_k_f32(row, x)?;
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

pub fn convert_mxfp4_r4_to_q8_0_r16_strip_scalar(
    blocks: &[BlockMxfp4R4],
    nb: usize,
    rg_start: usize,
    strip_out: &mut [BlockQ8_0R16],
) -> Result<(), String> {
    if strip_out.len() < nb {
        return Err(format!(
            "R16 strip_out len {} < nb {nb}",
            strip_out.len()
        ));
    }
    let need_blocks = rg_start
        .checked_add(4)
        .and_then(|v| v.checked_mul(nb))
        .ok_or_else(|| "R16 strip block count overflow".to_string())?;
    if blocks.len() < need_blocks {
        return Err(format!(
            "R16 blocks len {} < required {need_blocks}",
            blocks.len()
        ));
    }
    let lut = &KVALUES_MXFP4_X2_BIASED_128_U8;
    for ib in 0..nb {
        let dst = &mut strip_out[ib];
        for g in 0..4 {
            let b = &blocks[(rg_start + g) * nb + ib];
            for k in 0..R4_GROUP_ROWS {
                let r = g * R4_GROUP_ROWS + k;
                dst.d[r] = e8m0_to_fp32_half(b.e[k]);
                let qs = &b.qs[k];
                for j in 0..4 {
                    let b0 = qs[j * 4];
                    let b1 = qs[j * 4 + 1];
                    let b2 = qs[j * 4 + 2];
                    let b3 = qs[j * 4 + 3];
                    dst.qs[j][r] = u32::from_le_bytes([
                        lut[(b0 & 0x0f) as usize],
                        lut[(b1 & 0x0f) as usize],
                        lut[(b2 & 0x0f) as usize],
                        lut[(b3 & 0x0f) as usize],
                    ]);
                    dst.qs[4 + j][r] = u32::from_le_bytes([
                        lut[(b0 >> 4) as usize],
                        lut[(b1 >> 4) as usize],
                        lut[(b2 >> 4) as usize],
                        lut[(b3 >> 4) as usize],
                    ]);
                }
            }
        }
    }
    Ok(())
}

pub fn convert_mxfp4_r4_to_q8_0_r16_strip(
    blocks: &[BlockMxfp4R4],
    nb: usize,
    rg_start: usize,
    strip_out: &mut [BlockQ8_0R16],
) -> Result<(), String> {
    if strip_out.len() < nb {
        return Err(format!(
            "R16 strip_out len {} < nb {nb}",
            strip_out.len()
        ));
    }
    let need_blocks = rg_start
        .checked_add(4)
        .and_then(|v| v.checked_mul(nb))
        .ok_or_else(|| "R16 strip block count overflow".to_string())?;
    if blocks.len() < need_blocks {
        return Err(format!(
            "R16 blocks len {} < required {need_blocks}",
            blocks.len()
        ));
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if ti_moe::isa::has_cascadelake_vnni() {
        // SAFETY: has_cascadelake_vnni verifies Cascade Lake AVX-512BW+F and strip/block bounds were validated above.
        unsafe {
            avx512::convert_mxfp4_r4_to_q8_0_r16_strip_avx512(
                blocks.as_ptr().add(rg_start * nb),
                nb,
                strip_out.as_mut_ptr(),
            );
        }
        return Ok(());
    }
    convert_mxfp4_r4_to_q8_0_r16_strip_scalar(blocks, nb, rg_start, strip_out)
}

#[inline]
fn to_r16_act_blocks(y_rows: &[BlockQ8_1], n: usize) -> Vec<R16ActBlock> {
    let mut out = Vec::with_capacity(n);
    for yb in &y_rows[..n] {
        out.push(R16ActBlock {
            d: yb.d,
            sum_q: yb.sum_q,
            qs: yb.qs,
        });
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn matmul_mxfp4_r4_q8_1_r4_only(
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
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if ti_moe::isa::has_cascadelake_vnni() {
        // SAFETY: has_cascadelake_vnni verifies Cascade Lake AVX-512BW+VNNI and caller validated all bounds.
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

#[allow(clippy::too_many_arguments)]
pub fn matmul_mxfp4_r4_q8_1_r16_scalar(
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
            "matmul_mxfp4_r4_q8_1_r16_scalar row_end {row_end} exceeds rows={rows} / out_stride={out_stride}"
        ));
    }
    let n_groups = rows.div_ceil(R4_GROUP_ROWS);
    let need_blocks = n_groups
        .checked_mul(nb)
        .ok_or_else(|| "R16 block count overflow".to_string())?;
    if blocks.len() < need_blocks {
        return Err(format!(
            "R16 blocks len {} < required {need_blocks}",
            blocks.len()
        ));
    }
    let need_y = m
        .checked_mul(nb)
        .ok_or_else(|| "R16 activation count overflow".to_string())?;
    if y_rows.len() < need_y {
        return Err(format!(
            "R16 y_rows len {} < required {need_y}",
            y_rows.len()
        ));
    }
    let need_out = (m - 1)
        .checked_mul(out_stride)
        .and_then(|v| v.checked_add(row_end))
        .ok_or_else(|| "R16 output length overflow".to_string())?;
    if out.len() < need_out {
        return Err(format!("R16 out len {} < required {need_out}", out.len()));
    }

    let aligned_start = row_start.div_ceil(R16_GROUP_ROWS) * R16_GROUP_ROWS;
    let max_full_r16_rows = (n_groups / 4) * R16_GROUP_ROWS;
    let aligned_end = ((row_end / R16_GROUP_ROWS) * R16_GROUP_ROWS).min(max_full_r16_rows);
    if aligned_start >= aligned_end {
        return matmul_mxfp4_r4_q8_1_scalar(
            blocks, rows, nb, row_start, row_end, y_rows, m, out, out_stride,
        );
    }
    if row_start < aligned_start {
        matmul_mxfp4_r4_q8_1_scalar(
            blocks,
            rows,
            nb,
            row_start,
            aligned_start,
            y_rows,
            m,
            out,
            out_stride,
        )?;
    }

    let y_act = to_r16_act_blocks(y_rows, need_y);
    let mut strip = vec![BlockQ8_0R16::default(); nb];
    let mut r = aligned_start;
    while r < aligned_end {
        let rg = r / R4_GROUP_ROWS;
        convert_mxfp4_r4_to_q8_0_r16_strip_scalar(blocks, nb, rg, &mut strip)?;
        q8_0_r16_gemm_strip_scalar(
            &strip,
            nb,
            &y_act,
            m,
            out,
            out_stride,
            r,
            R16_GROUP_ROWS,
        )?;
        r += R16_GROUP_ROWS;
    }

    if aligned_end < row_end {
        matmul_mxfp4_r4_q8_1_scalar(
            blocks,
            rows,
            nb,
            aligned_end,
            row_end,
            y_rows,
            m,
            out,
            out_stride,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_mxfp4_r4_q8_1_r16(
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
            "matmul_mxfp4_r4_q8_1_r16 row_end {row_end} exceeds rows={rows} / out_stride={out_stride}"
        ));
    }
    let n_groups = rows.div_ceil(R4_GROUP_ROWS);
    let need_blocks = n_groups
        .checked_mul(nb)
        .ok_or_else(|| "R16 block count overflow".to_string())?;
    if blocks.len() < need_blocks {
        return Err(format!(
            "R16 blocks len {} < required {need_blocks}",
            blocks.len()
        ));
    }
    let need_y = m
        .checked_mul(nb)
        .ok_or_else(|| "R16 activation count overflow".to_string())?;
    if y_rows.len() < need_y {
        return Err(format!(
            "R16 y_rows len {} < required {need_y}",
            y_rows.len()
        ));
    }
    let need_out = (m - 1)
        .checked_mul(out_stride)
        .and_then(|v| v.checked_add(row_end))
        .ok_or_else(|| "R16 output length overflow".to_string())?;
    if out.len() < need_out {
        return Err(format!("R16 out len {} < required {need_out}", out.len()));
    }

    let aligned_start = row_start.div_ceil(R16_GROUP_ROWS) * R16_GROUP_ROWS;
    let max_full_r16_rows = (n_groups / 4) * R16_GROUP_ROWS;
    let aligned_end = ((row_end / R16_GROUP_ROWS) * R16_GROUP_ROWS).min(max_full_r16_rows);
    if aligned_start >= aligned_end {
        return matmul_mxfp4_r4_q8_1_r4_only(
            blocks, rows, nb, row_start, row_end, y_rows, m, out, out_stride,
        );
    }
    if row_start < aligned_start {
        matmul_mxfp4_r4_q8_1_r4_only(
            blocks,
            rows,
            nb,
            row_start,
            aligned_start,
            y_rows,
            m,
            out,
            out_stride,
        )?;
    }

    const R16_STACK_NB: usize = 64;
    const R16_STACK_Y: usize = R16_STACK_NB * 8;
    let mut stack_strip = [BlockQ8_0R16::default(); R16_STACK_NB];
    let mut heap_strip: Vec<BlockQ8_0R16> = if nb > R16_STACK_NB {
        vec![BlockQ8_0R16::default(); nb]
    } else {
        Vec::new()
    };
    let strip: &mut [BlockQ8_0R16] = if nb <= R16_STACK_NB {
        &mut stack_strip[..nb]
    } else {
        &mut heap_strip[..nb]
    };

    let mut stack_y = [R16ActBlock::default(); R16_STACK_Y];
    let heap_y: Vec<R16ActBlock> = if need_y > R16_STACK_Y {
        to_r16_act_blocks(y_rows, need_y)
    } else {
        for (dst, src) in stack_y[..need_y].iter_mut().zip(y_rows[..need_y].iter()) {
            *dst = R16ActBlock {
                d: src.d,
                sum_q: src.sum_q,
                qs: src.qs,
            };
        }
        Vec::new()
    };
    let y_act: &[R16ActBlock] = if need_y <= R16_STACK_Y {
        &stack_y[..need_y]
    } else {
        &heap_y[..need_y]
    };

    let mut r = aligned_start;
    while r < aligned_end {
        let rg = r / R4_GROUP_ROWS;
        convert_mxfp4_r4_to_q8_0_r16_strip(blocks, nb, rg, strip)?;
        q8_0_r16_gemm_strip(strip, nb, y_act, m, out, out_stride, r, R16_GROUP_ROWS)?;
        r += R16_GROUP_ROWS;
    }

    if aligned_end < row_end {
        matmul_mxfp4_r4_q8_1_r4_only(
            blocks,
            rows,
            nb,
            aligned_end,
            row_end,
            y_rows,
            m,
            out,
            out_stride,
        )?;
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

    if m >= R16_DISPATCH_MIN_M && row_end - row_start >= R16_GROUP_ROWS {
        return matmul_mxfp4_r4_q8_1_r16(
            blocks, rows, nb, row_start, row_end, y_rows, m, out, out_stride,
        );
    }

    matmul_mxfp4_r4_q8_1_r4_only(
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

#[allow(clippy::too_many_arguments)]
pub fn matmul_mxfp4_raw_q8_1_scalar(
    raw: &[u8],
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
            "matmul_mxfp4_raw_q8_1_scalar row_end {row_end} exceeds rows={rows} / out_stride={out_stride}"
        ));
    }
    let row_bytes = nb
        .checked_mul(BLOCK_MXFP4_BYTES)
        .ok_or_else(|| "raw MXFP4 row_bytes overflow".to_string())?;
    let need_raw = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| "raw MXFP4 total bytes overflow".to_string())?;
    if raw.len() < need_raw {
        return Err(format!(
            "raw MXFP4 len {} < required {need_raw}",
            raw.len()
        ));
    }
    let need_y = m
        .checked_mul(nb)
        .ok_or_else(|| "raw MXFP4 activation count overflow".to_string())?;
    if y_rows.len() < need_y {
        return Err(format!(
            "raw MXFP4 y_rows len {} < required {need_y}",
            y_rows.len()
        ));
    }
    let need_out = (m - 1)
        .checked_mul(out_stride)
        .and_then(|v| v.checked_add(row_end))
        .ok_or_else(|| "raw MXFP4 output length overflow".to_string())?;
    if out.len() < need_out {
        return Err(format!("raw MXFP4 out len {} < required {need_out}", out.len()));
    }

    for r in row_start..row_end {
        let r_slice = &raw[r * row_bytes..(r + 1) * row_bytes];
        for t in 0..m {
            let yt = &y_rows[t * nb..(t + 1) * nb];
            let mut acc = 0.0f32;
            for i in 0..nb {
                let yb = &yt[i];
                if yb.d == 0.0 {
                    continue;
                }
                let blk = &r_slice[i * BLOCK_MXFP4_BYTES..(i + 1) * BLOCK_MXFP4_BYTES];
                let d_w = e8m0_to_fp32_half(blk[0]);
                let qs = &blk[1..17];
                let mut sumi = 0i32;
                for j in 0..16 {
                    let byte = qs[j];
                    let w_lo = KVALUES_MXFP4_X2[(byte & 0x0f) as usize] as i32;
                    let w_hi = KVALUES_MXFP4_X2[(byte >> 4) as usize] as i32;
                    sumi += w_lo * (yb.qs[j] as i32) + w_hi * (yb.qs[16 + j] as i32);
                }
                acc = (d_w * yb.d).mul_add(sumi as f32, acc);
            }
            out[t * out_stride + r] = acc;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_mxfp4_raw_q8_1(
    raw: &[u8],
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
            "matmul_mxfp4_raw_q8_1 row_end {row_end} exceeds rows={rows} / out_stride={out_stride}"
        ));
    }
    let row_bytes = nb
        .checked_mul(BLOCK_MXFP4_BYTES)
        .ok_or_else(|| "raw MXFP4 row_bytes overflow".to_string())?;
    let need_raw = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| "raw MXFP4 total bytes overflow".to_string())?;
    if raw.len() < need_raw {
        return Err(format!(
            "raw MXFP4 len {} < required {need_raw}",
            raw.len()
        ));
    }
    let need_y = m
        .checked_mul(nb)
        .ok_or_else(|| "raw MXFP4 activation count overflow".to_string())?;
    if y_rows.len() < need_y {
        return Err(format!(
            "raw MXFP4 y_rows len {} < required {need_y}",
            y_rows.len()
        ));
    }
    let need_out = (m - 1)
        .checked_mul(out_stride)
        .and_then(|v| v.checked_add(row_end))
        .ok_or_else(|| "raw MXFP4 output length overflow".to_string())?;
    if out.len() < need_out {
        return Err(format!("raw MXFP4 out len {} < required {need_out}", out.len()));
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if ti_moe::isa::has_cascadelake_vnni() {
        // SAFETY: has_cascadelake_vnni verifies Cascade Lake AVX-512BW+VNNI and all slice bounds were validated above.
        unsafe {
            avx512::dispatch_mxfp4_raw_q8_1(
                raw.as_ptr(),
                rows,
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

    matmul_mxfp4_raw_q8_1_scalar(raw, rows, nb, row_start, row_end, y_rows, m, out, out_stride)
}

pub fn matmul_mxfp4_raw_f32_exact(
    raw: &[u8],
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
        .ok_or_else(|| "matmul_mxfp4_raw_f32_exact cols overflow".to_string())?;
    if x.len() != cols {
        return Err(format!(
            "matmul_mxfp4_raw_f32_exact x len {} != cols {cols}",
            x.len()
        ));
    }
    if row_end > rows || out.len() < row_end {
        return Err(format!(
            "matmul_mxfp4_raw_f32_exact row_end {row_end} exceeds rows={rows} / out={}",
            out.len()
        ));
    }
    let row_bytes = nb
        .checked_mul(BLOCK_MXFP4_BYTES)
        .ok_or_else(|| "matmul_mxfp4_raw_f32_exact row_bytes overflow".to_string())?;
    let need_raw = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| "matmul_mxfp4_raw_f32_exact total bytes overflow".to_string())?;
    if raw.len() < need_raw {
        return Err(format!(
            "matmul_mxfp4_raw_f32_exact raw len {} < {need_raw}",
            raw.len()
        ));
    }
    for r in row_start..row_end {
        let r_slice = &raw[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0.0f64;
        for i in 0..nb {
            let blk = &r_slice[i * BLOCK_MXFP4_BYTES..(i + 1) * BLOCK_MXFP4_BYTES];
            let d_w = e8m0_to_fp32_half(blk[0]) as f64;
            let qs = &blk[1..17];
            let xs = &x[i * QK_MXFP4..(i + 1) * QK_MXFP4];
            let mut sub = 0.0f64;
            for j in 0..16 {
                let byte = qs[j];
                let w_lo = KVALUES_MXFP4_X2[(byte & 0x0f) as usize] as f64;
                let w_hi = KVALUES_MXFP4_X2[(byte >> 4) as usize] as f64;
                sub += w_lo * (xs[j] as f64) + w_hi * (xs[16 + j] as f64);
            }
            acc += d_w * sub;
        }
        out[r] = acc as f32;
    }
    Ok(())
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx512 {
    use core::arch::x86_64::*;

    use super::{
        bf16_to_f32, f16_to_f32, f32_to_f16, BlockMxfp4R4, BlockQ8_1, BLOCK_MXFP4_BYTES,
        BLOCK_Q8_0_BYTES, KVALUES_MXFP4_X2, MAX_PACKED_M, R4_GROUP_ROWS,
    };
    use ti_moe::tables::{e8m0_to_fp32_half, KVALUES_MXFP4_X2_BIASED_U8};

    const MAX_STACK_NB: usize = 48;
    const RAW_XPLINE_PREFETCH_BYTES: usize = 256;
    const RAW_WIDE_ROW_BYTES: usize = 512;
    const E_TR4X4: [u8; 16] = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];

    #[derive(Clone, Copy)]
    struct Mxfp4AvxConsts {
        zero: __m512i,
        m0f: __m512i,
        lut512: __m512i,
        one32: __m128i,
        two32: __m128i,
        c_0020: __m128i,
        one512: __m512i,
        c_0020_512: __m512i,
        d_bcast4_idx: __m512i,
        tr4x4_idx: __m512i,
        e_tr4x4: __m128i,
    }

    #[derive(Clone, Copy)]
    #[repr(align(64))]
    struct Split4Q8_1 {
        y_lo: __m512i,
        y_hi: __m512i,
        bias4: __m128i,
        yd4: __m128,
    }

    #[derive(Clone, Copy)]
    #[repr(align(64))]
    struct BcastQ8_1 {
        y_lo: __m512i,
        y_hi: __m512i,
        bias16: __m512i,
        yd16: __m512,
    }

    #[derive(Clone, Copy)]
    #[repr(align(64))]
    struct Pack4Q8_1 {
        y_lo: [__m512i; 4],
        y_hi: [__m512i; 4],
        bias16: __m512i,
        yd16: __m512,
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
    // SAFETY: Caller ensures Cascade Lake AVX-512 support; KVALUES_MXFP4_X2_BIASED_U8 and E_TR4X4 are 16 bytes.
    unsafe fn mxfp4_consts() -> Mxfp4AvxConsts {
        // SAFETY: Static 16-byte tables are valid for unaligned 128-bit loads.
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
                one512: _mm512_set1_epi32(1),
                c_0020_512: _mm512_set1_epi32(0x0020_0000),
                d_bcast4_idx: _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0),
                tr4x4_idx: _mm512_set_epi32(15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0),
                e_tr4x4: _mm_loadu_si128(E_TR4X4.as_ptr() as *const __m128i),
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
    fn e8m0_16_to_fp32_half_zmm(e_bytes: __m128i, c: &Mxfp4AvxConsts) -> __m512 {
        let e16 = _mm512_cvtepu8_epi32(e_bytes);
        let norm = _mm512_slli_epi32(_mm512_sub_epi32(e16, c.one512), 23);
        let sub = _mm512_sllv_epi32(c.c_0020_512, e16);
        let lt2 = _mm512_cmple_epu32_mask(e16, c.one512);
        _mm512_castsi512_ps(_mm512_mask_blend_epi32(lt2, norm, sub))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    fn transpose_reduce4_zmm(
        dp0: __m512i,
        dp1: __m512i,
        dp2: __m512i,
        dp3: __m512i,
    ) -> __m512i {
        let s01 = _mm512_add_epi32(
            _mm512_unpacklo_epi32(dp0, dp1),
            _mm512_unpackhi_epi32(dp0, dp1),
        );
        let s23 = _mm512_add_epi32(
            _mm512_unpacklo_epi32(dp2, dp3),
            _mm512_unpackhi_epi32(dp2, dp3),
        );
        _mm512_add_epi32(
            _mm512_unpacklo_epi64(s01, s23),
            _mm512_unpackhi_epi64(s01, s23),
        )
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: Caller guarantees Cascade Lake AVX-512BW support and b.qs spans 64 readable bytes.
    unsafe fn unpack_r4_block_zmm(b: &BlockMxfp4R4, c: &Mxfp4AvxConsts) -> (__m512i, __m512i) {
        // SAFETY: BlockMxfp4R4::qs is [[u8; 16]; 4] = 64 contiguous bytes valid for unaligned ZMM load.
        unsafe {
            let qraw = _mm512_loadu_si512(b.qs.as_ptr() as *const __m512i);
            let w_lo = _mm512_shuffle_epi8(c.lut512, _mm512_and_si512(qraw, c.m0f));
            let w_hi = _mm512_shuffle_epi8(
                c.lut512,
                _mm512_and_si512(_mm512_srli_epi16(qraw, 4), c.m0f),
            );
            (w_lo, w_hi)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: Caller guarantees Cascade Lake AVX-512BW support and b.qs spans 64 readable bytes.
    unsafe fn unpack_r4_block_lut_zmm(
        b: &BlockMxfp4R4,
        lut512: __m512i,
        m0f: __m512i,
    ) -> (__m512i, __m512i) {
        // SAFETY: BlockMxfp4R4::qs is [[u8; 16]; 4] = 64 contiguous bytes valid for unaligned ZMM load.
        unsafe {
            let qraw = _mm512_loadu_si512(b.qs.as_ptr() as *const __m512i);
            let w_lo = _mm512_shuffle_epi8(lut512, _mm512_and_si512(qraw, m0f));
            let w_hi = _mm512_shuffle_epi8(
                lut512,
                _mm512_and_si512(_mm512_srli_epi16(qraw, 4), m0f),
            );
            (w_lo, w_hi)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline(never)]
    // SAFETY: Caller guarantees Cascade Lake AVX-512BW+F, src covers 4*nb BlockMxfp4R4, and dst covers nb aligned BlockQ8_0R16.
    pub unsafe fn convert_mxfp4_r4_to_q8_0_r16_strip_avx512(
        src: *const BlockMxfp4R4,
        nb: usize,
        dst: *mut super::BlockQ8_0R16,
    ) {
        // SAFETY: Caller validated src[0..4*nb] and dst[0..nb] (64-byte aligned).
        unsafe {
            let c = mxfp4_consts();
            let lut128 = _mm512_broadcast_i32x4(_mm_loadu_si128(
                super::KVALUES_MXFP4_X2_BIASED_128_U8.as_ptr() as *const __m128i,
            ));
            let g0 = src;
            let g1 = src.add(nb);
            let g2 = src.add(2 * nb);
            let g3 = src.add(3 * nb);
            for ib in 0..nb {
                if ib + 4 < nb {
                    _mm_prefetch(g0.add(ib + 4) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(g1.add(ib + 4) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(g2.add(ib + 4) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(g3.add(ib + 4) as *const i8, _MM_HINT_T0);
                }
                let b0 = &*g0.add(ib);
                let b1 = &*g1.add(ib);
                let b2 = &*g2.add(ib);
                let b3 = &*g3.add(ib);

                let (w0_lo, w0_hi) = unpack_r4_block_lut_zmm(b0, lut128, c.m0f);
                let (w1_lo, w1_hi) = unpack_r4_block_lut_zmm(b1, lut128, c.m0f);
                let (w2_lo, w2_hi) = unpack_r4_block_lut_zmm(b2, lut128, c.m0f);
                let (w3_lo, w3_hi) = unpack_r4_block_lut_zmm(b3, lut128, c.m0f);

                let t0_lo = _mm512_permutexvar_epi32(c.tr4x4_idx, w0_lo);
                let t1_lo = _mm512_permutexvar_epi32(c.tr4x4_idx, w1_lo);
                let t2_lo = _mm512_permutexvar_epi32(c.tr4x4_idx, w2_lo);
                let t3_lo = _mm512_permutexvar_epi32(c.tr4x4_idx, w3_lo);

                let u01_a = _mm512_shuffle_i32x4::<0x44>(t0_lo, t1_lo);
                let u01_b = _mm512_shuffle_i32x4::<0xEE>(t0_lo, t1_lo);
                let u23_a = _mm512_shuffle_i32x4::<0x44>(t2_lo, t3_lo);
                let u23_b = _mm512_shuffle_i32x4::<0xEE>(t2_lo, t3_lo);

                let out_blk = &mut *dst.add(ib);
                _mm512_store_si512(
                    out_blk.qs[0].as_mut_ptr() as *mut __m512i,
                    _mm512_shuffle_i32x4::<0x88>(u01_a, u23_a),
                );
                _mm512_store_si512(
                    out_blk.qs[1].as_mut_ptr() as *mut __m512i,
                    _mm512_shuffle_i32x4::<0xDD>(u01_a, u23_a),
                );
                _mm512_store_si512(
                    out_blk.qs[2].as_mut_ptr() as *mut __m512i,
                    _mm512_shuffle_i32x4::<0x88>(u01_b, u23_b),
                );
                _mm512_store_si512(
                    out_blk.qs[3].as_mut_ptr() as *mut __m512i,
                    _mm512_shuffle_i32x4::<0xDD>(u01_b, u23_b),
                );

                let t0_hi = _mm512_permutexvar_epi32(c.tr4x4_idx, w0_hi);
                let t1_hi = _mm512_permutexvar_epi32(c.tr4x4_idx, w1_hi);
                let t2_hi = _mm512_permutexvar_epi32(c.tr4x4_idx, w2_hi);
                let t3_hi = _mm512_permutexvar_epi32(c.tr4x4_idx, w3_hi);

                let v01_a = _mm512_shuffle_i32x4::<0x44>(t0_hi, t1_hi);
                let v01_b = _mm512_shuffle_i32x4::<0xEE>(t0_hi, t1_hi);
                let v23_a = _mm512_shuffle_i32x4::<0x44>(t2_hi, t3_hi);
                let v23_b = _mm512_shuffle_i32x4::<0xEE>(t2_hi, t3_hi);

                _mm512_store_si512(
                    out_blk.qs[4].as_mut_ptr() as *mut __m512i,
                    _mm512_shuffle_i32x4::<0x88>(v01_a, v23_a),
                );
                _mm512_store_si512(
                    out_blk.qs[5].as_mut_ptr() as *mut __m512i,
                    _mm512_shuffle_i32x4::<0xDD>(v01_a, v23_a),
                );
                _mm512_store_si512(
                    out_blk.qs[6].as_mut_ptr() as *mut __m512i,
                    _mm512_shuffle_i32x4::<0x88>(v01_b, v23_b),
                );
                _mm512_store_si512(
                    out_blk.qs[7].as_mut_ptr() as *mut __m512i,
                    _mm512_shuffle_i32x4::<0xDD>(v01_b, v23_b),
                );

                let e16 = _mm_set_epi32(
                    u32::from_le_bytes(b3.e) as i32,
                    u32::from_le_bytes(b2.e) as i32,
                    u32::from_le_bytes(b1.e) as i32,
                    u32::from_le_bytes(b0.e) as i32,
                );
                let d16 = e8m0_16_to_fp32_half_zmm(e16, &c);
                _mm512_store_ps(out_blk.d.as_mut_ptr(), d16);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: Caller guarantees yb points to a readable BlockQ8_1.
    unsafe fn load_bcast_q8_1(yb: *const BlockQ8_1) -> BcastQ8_1 {
        // SAFETY: yb.qs spans 32 readable bytes.
        unsafe {
            let b = &*yb;
            let lo = _mm_loadu_si128(b.qs.as_ptr() as *const __m128i);
            let hi = _mm_loadu_si128(b.qs.as_ptr().add(16) as *const __m128i);
            BcastQ8_1 {
                y_lo: _mm512_broadcast_i32x4(lo),
                y_hi: _mm512_broadcast_i32x4(hi),
                bias16: _mm512_set1_epi32(b.sum_q.wrapping_mul(12)),
                yd16: _mm512_set1_ps(b.d),
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: Caller guarantees y_rows covers (t_base + valid_t) * nb readable BlockQ8_1s and i < nb.
    unsafe fn load_pack4_q8_1(
        y_rows: *const BlockQ8_1,
        nb: usize,
        t_base: usize,
        valid_t: usize,
        i: usize,
        c: &Mxfp4AvxConsts,
    ) -> Pack4Q8_1 {
        // SAFETY: All accessed indices (t_base + lt) * nb + i lie within valid y_rows bounds.
        unsafe {
            let mut y_lo = [c.zero; 4];
            let mut y_hi = [c.zero; 4];
            let mut b_arr = [0i32; 4];
            let mut d_arr = [0.0f32; 4];
            for lt in 0..valid_t {
                let b = &*y_rows.add((t_base + lt) * nb + i);
                y_lo[lt] = _mm512_broadcast_i32x4(_mm_loadu_si128(b.qs.as_ptr() as *const __m128i));
                y_hi[lt] = _mm512_broadcast_i32x4(
                    _mm_loadu_si128(b.qs.as_ptr().add(16) as *const __m128i),
                );
                b_arr[lt] = b.sum_q.wrapping_mul(12);
                d_arr[lt] = b.d;
            }
            Pack4Q8_1 {
                y_lo,
                y_hi,
                bias16: _mm512_broadcast_i32x4(_mm_set_epi32(
                    b_arr[3], b_arr[2], b_arr[1], b_arr[0],
                )),
                yd16: _mm512_broadcast_f32x4(_mm_set_ps(d_arr[3], d_arr[2], d_arr[1], d_arr[0])),
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: Caller guarantees Cascade Lake AVX-512F/DQ support and clamp > 0 finite.
    pub unsafe fn relu2_tanh_clamp_inplace_avx512(v: &mut [f32], clamp: f32) -> usize {
        let n = v.len();
        let zero = _mm512_setzero_ps();
        let s = clamp as f64;
        let inv_s = 1.0f64 / s;
        let sat_thresh = s * 10.0f64;
        let sat_val = (s * s) as f32;
        let mut active = 0usize;
        let mut i = 0usize;
        // SAFETY: All pointer offsets lie within 0..n.
        unsafe {
            let ptr = v.as_mut_ptr();
            let mut lane_buf = [0.0f32; 16];
            while i + 16 <= n {
                let x = _mm512_loadu_ps(ptr.add(i));
                let pos_mask = _mm512_cmp_ps_mask(x, zero, _CMP_GT_OQ);
                if pos_mask == 0 {
                    _mm512_storeu_ps(ptr.add(i), zero);
                } else {
                    _mm512_storeu_ps(lane_buf.as_mut_ptr(), x);
                    _mm512_storeu_ps(ptr.add(i), zero);
                    let mut m = pos_mask;
                    while m != 0 {
                        let bit = m.trailing_zeros() as usize;
                        let uf = lane_buf[bit] as f64;
                        *ptr.add(i + bit) = if uf >= sat_thresh {
                            sat_val
                        } else {
                            let c = s * (uf * inv_s).tanh();
                            (c * c) as f32
                        };
                        active += 1;
                        m &= m - 1;
                    }
                }
                i += 16;
            }
        }
        while i < n {
            let u = v[i];
            if u > 0.0 {
                let uf = u as f64;
                v[i] = if uf >= sat_thresh {
                    sat_val
                } else {
                    let c = s * (uf * inv_s).tanh();
                    (c * c) as f32
                };
                active += 1;
            } else {
                v[i] = 0.0;
            }
            i += 1;
        }
        active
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
    // SAFETY: Caller guarantees AVX-512F/BW/DQ, raw_bf16 covers nb*64 bytes, and out_q8_0 covers nb*34 bytes.
    pub unsafe fn quantize_bf16_row_to_q8_0_avx512(
        raw_bf16: *const u8,
        out_q8_0: *mut u8,
        nb: usize,
    ) {
        let sign_mask = _mm512_set1_ps(-0.0f32);
        let v_neg127 = _mm512_set1_epi32(-127);
        let v_pos127 = _mm512_set1_epi32(127);
        let z128 = _mm_setzero_si128();
        for b in 0..nb {
            // SAFETY: b < nb guarantees raw_bf16 covers b*64..b*64+64 and out_q8_0 covers b*34..b*34+34.
            unsafe {
                let src_ptr = raw_bf16.add(b * 64);
                let dst_ptr = out_q8_0.add(b * BLOCK_Q8_0_BYTES);
                let u0 = _mm256_loadu_si256(src_ptr as *const __m256i);
                let u1 = _mm256_loadu_si256(src_ptr.add(32) as *const __m256i);
                let v0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(u0), 16));
                let v1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(u1), 16));
                let amax = hmax_ps_512(_mm512_max_ps(
                    _mm512_andnot_ps(sign_mask, v0),
                    _mm512_andnot_ps(sign_mask, v1),
                ));
                if amax == 0.0 || !amax.is_finite() {
                    *dst_ptr = 0;
                    *dst_ptr.add(1) = 0;
                    _mm_storeu_si128(dst_ptr.add(2) as *mut __m128i, z128);
                    _mm_storeu_si128(dst_ptr.add(18) as *mut __m128i, z128);
                    continue;
                }
                let d = amax / 127.0f32;
                let id = 127.0f32 / amax;
                let v_id = _mm512_set1_ps(id);
                let d_le = f32_to_f16(d).to_le_bytes();
                *dst_ptr = d_le[0];
                *dst_ptr.add(1) = d_le[1];
                let q0_i32 = _mm512_min_epi32(
                    _mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v0, v_id)), v_neg127),
                    v_pos127,
                );
                let q1_i32 = _mm512_min_epi32(
                    _mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v1, v_id)), v_neg127),
                    v_pos127,
                );
                _mm_storeu_si128(dst_ptr.add(2) as *mut __m128i, _mm512_cvtepi32_epi8(q0_i32));
                _mm_storeu_si128(dst_ptr.add(18) as *mut __m128i, _mm512_cvtepi32_epi8(q1_i32));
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
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees out covers valid_t rows with stride out_stride and r_base + k1 <= out_stride.
    unsafe fn store_4tok_rg(
        acc: __m512,
        valid_t: usize,
        k0: usize,
        k1: usize,
        out: *mut f32,
        out_stride: usize,
        r_base: usize,
        c: &Mxfp4AvxConsts,
    ) {
        // SAFETY: out bounds verified by caller; tr4x4_idx maps [k*4 + t] -> [t*4 + k].
        unsafe {
            let res = _mm512_permutexvar_ps(c.tr4x4_idx, acc);
            if k0 == 0 && k1 == R4_GROUP_ROWS {
                let lo256 = _mm512_castps512_ps256(res);
                if valid_t >= 1 {
                    _mm_storeu_ps(out.add(r_base), _mm256_castps256_ps128(lo256));
                }
                if valid_t >= 2 {
                    _mm_storeu_ps(out.add(out_stride + r_base), _mm256_extractf128_ps(lo256, 1));
                }
                if valid_t >= 3 {
                    let hi256 = _mm512_extractf32x8_ps(res, 1);
                    _mm_storeu_ps(
                        out.add(2 * out_stride + r_base),
                        _mm256_castps256_ps128(hi256),
                    );
                    if valid_t >= 4 {
                        _mm_storeu_ps(
                            out.add(3 * out_stride + r_base),
                            _mm256_extractf128_ps(hi256, 1),
                        );
                    }
                }
            } else {
                let mut tmp = [0.0f32; 16];
                _mm512_storeu_ps(tmp.as_mut_ptr(), res);
                for t in 0..valid_t {
                    let dst = out.add(t * out_stride + r_base);
                    for k in k0..k1 {
                        *dst.add(k) = tmp[t * 4 + k];
                    }
                }
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: Caller guarantees valid mat/y_rows/out bounds, M in 1..=3, and Cascade Lake AVX-512BW+VNNI.
    unsafe fn matmul_mxfp4_r4_m1_3_avx512<const M: usize>(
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
            let zero_bc = BcastQ8_1 {
                y_lo: c.zero,
                y_hi: c.zero,
                bias16: c.zero,
                yd16: _mm512_setzero_ps(),
            };
            let n_pack = nb.min(MAX_STACK_NB);
            let mut packed = [[zero_bc; M]; MAX_STACK_NB];
            for i in 0..n_pack {
                for t in 0..M {
                    packed[i][t] = load_bcast_q8_1(y_rows.add(t * nb + i));
                }
            }

            let rg_start = row_start / R4_GROUP_ROWS;
            let rg_end = row_end.div_ceil(R4_GROUP_ROWS);
            let mut rg = rg_start;
            while rg < rg_end {
                let r_base = rg * R4_GROUP_ROWS;
                if rg + 4 <= rg_end && r_base >= row_start && r_base + 16 <= row_end {
                    let g0 = mat.add(rg * nb);
                    let g1 = g0.add(nb);
                    let g2 = g1.add(nb);
                    let g3 = g2.add(nb);
                    let mut acc = [_mm512_setzero_ps(); M];
                    for i in 0..nb {
                        if i + 4 < nb {
                            _mm_prefetch(g0.add(i + 4) as *const i8, _MM_HINT_T0);
                            _mm_prefetch(g1.add(i + 4) as *const i8, _MM_HINT_T0);
                            _mm_prefetch(g2.add(i + 4) as *const i8, _MM_HINT_T0);
                            _mm_prefetch(g3.add(i + 4) as *const i8, _MM_HINT_T0);
                        }
                        let b0 = &*g0.add(i);
                        let b1 = &*g1.add(i);
                        let b2 = &*g2.add(i);
                        let b3 = &*g3.add(i);
                        let (w0_lo, w0_hi) = unpack_r4_block_zmm(b0, &c);
                        let (w1_lo, w1_hi) = unpack_r4_block_zmm(b1, &c);
                        let (w2_lo, w2_hi) = unpack_r4_block_zmm(b2, &c);
                        let (w3_lo, w3_hi) = unpack_r4_block_zmm(b3, &c);
                        let e_raw = _mm_set_epi32(
                            u32::from_le_bytes(b3.e) as i32,
                            u32::from_le_bytes(b2.e) as i32,
                            u32::from_le_bytes(b1.e) as i32,
                            u32::from_le_bytes(b0.e) as i32,
                        );
                        let d16 = e8m0_16_to_fp32_half_zmm(_mm_shuffle_epi8(e_raw, c.e_tr4x4), &c);
                        for t in 0..M {
                            let py = if i < MAX_STACK_NB {
                                packed[i][t]
                            } else {
                                load_bcast_q8_1(y_rows.add(t * nb + i))
                            };
                            let dp0 =
                                dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, py.y_lo), w0_hi, py.y_hi);
                            let dp1 =
                                dpbusd_epi32(dpbusd_epi32(c.zero, w1_lo, py.y_lo), w1_hi, py.y_hi);
                            let dp2 =
                                dpbusd_epi32(dpbusd_epi32(c.zero, w2_lo, py.y_lo), w2_hi, py.y_hi);
                            let dp3 =
                                dpbusd_epi32(dpbusd_epi32(c.zero, w3_lo, py.y_lo), w3_hi, py.y_hi);
                            let sum16 = _mm512_sub_epi32(
                                transpose_reduce4_zmm(dp0, dp1, dp2, dp3),
                                py.bias16,
                            );
                            acc[t] = _mm512_fmadd_ps(
                                _mm512_mul_ps(py.yd16, d16),
                                _mm512_cvtepi32_ps(sum16),
                                acc[t],
                            );
                        }
                    }
                    for t in 0..M {
                        let res = _mm512_permutexvar_ps(c.tr4x4_idx, acc[t]);
                        _mm512_storeu_ps(out.add(t * out_stride + r_base), res);
                    }
                    rg += 4;
                } else {
                    let k0 = row_start.saturating_sub(r_base);
                    let k1 = (row_end - r_base).min(R4_GROUP_ROWS);
                    let g = mat.add(rg * nb);
                    let mut acc = [_mm_setzero_ps(); M];
                    for i in 0..nb {
                        let b = &*g.add(i);
                        let (w_lo, w_hi) = unpack_r4_block_zmm(b, &c);
                        let d4 = e8m0_4_to_fp32_half(b.e, &c);
                        for t in 0..M {
                            let py = if i < MAX_STACK_NB {
                                packed[i][t]
                            } else {
                                load_bcast_q8_1(y_rows.add(t * nb + i))
                            };
                            let dp =
                                dpbusd_epi32(dpbusd_epi32(c.zero, w_lo, py.y_lo), w_hi, py.y_hi);
                            let red = transpose_reduce4_zmm(dp, c.zero, c.zero, c.zero);
                            let sum4 = _mm_sub_epi32(
                                _mm512_castsi512_si128(_mm512_permutexvar_epi32(c.tr4x4_idx, red)),
                                _mm512_castsi512_si128(py.bias16),
                            );
                            acc[t] = _mm_fmadd_ps(
                                _mm_mul_ps(_mm512_castps512_ps128(py.yd16), d4),
                                _mm_cvtepi32_ps(sum4),
                                acc[t],
                            );
                        }
                    }
                    let mut tmp = [0.0f32; 4];
                    for t in 0..M {
                        _mm_storeu_ps(tmp.as_mut_ptr(), acc[t]);
                        let dst = out.add(t * out_stride + r_base);
                        for k in k0..k1 {
                            *dst.add(k) = tmp[k];
                        }
                    }
                    rg += 1;
                }
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: Caller guarantees valid mat/y_rows/out bounds for 4 tokens and Cascade Lake AVX-512BW+VNNI.
    unsafe fn matmul_mxfp4_r4_m4_avx512(
        mat: *const BlockMxfp4R4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        y_rows: *const BlockQ8_1,
        out: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: Caller guarantees valid mat, y_rows, and out bounds for 4 tokens and row_start..row_end.
        unsafe {
            let c = mxfp4_consts();
            let zero_p4 = Pack4Q8_1 {
                y_lo: [c.zero; 4],
                y_hi: [c.zero; 4],
                bias16: c.zero,
                yd16: _mm512_setzero_ps(),
            };
            let n_pack = nb.min(MAX_STACK_NB);
            let mut packed = [zero_p4; MAX_STACK_NB];
            for i in 0..n_pack {
                packed[i] = load_pack4_q8_1(y_rows, nb, 0, 4, i, &c);
            }

            let rg_start = row_start / R4_GROUP_ROWS;
            let rg_end = row_end.div_ceil(R4_GROUP_ROWS);
            let mut rg = rg_start;
            while rg + 2 <= rg_end {
                let g0 = mat.add(rg * nb);
                let g1 = g0.add(nb);
                let mut acc0 = _mm512_setzero_ps();
                let mut acc1 = _mm512_setzero_ps();
                for i in 0..nb {
                    if i + 4 < nb {
                        _mm_prefetch(g0.add(i + 4) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(g1.add(i + 4) as *const i8, _MM_HINT_T0);
                    }
                    let py = if i < MAX_STACK_NB {
                        packed[i]
                    } else {
                        load_pack4_q8_1(y_rows, nb, 0, 4, i, &c)
                    };
                    let b0 = &*g0.add(i);
                    let (w0_lo, w0_hi) = unpack_r4_block_zmm(b0, &c);
                    let d0 = _mm512_permutexvar_ps(
                        c.d_bcast4_idx,
                        _mm512_castps128_ps512(e8m0_4_to_fp32_half(b0.e, &c)),
                    );
                    let dp00 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, py.y_lo[0]), w0_hi, py.y_hi[0]);
                    let dp01 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, py.y_lo[1]), w0_hi, py.y_hi[1]);
                    let dp02 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, py.y_lo[2]), w0_hi, py.y_hi[2]);
                    let dp03 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, py.y_lo[3]), w0_hi, py.y_hi[3]);
                    let sum0 = _mm512_sub_epi32(
                        transpose_reduce4_zmm(dp00, dp01, dp02, dp03),
                        py.bias16,
                    );
                    acc0 = _mm512_fmadd_ps(
                        _mm512_mul_ps(py.yd16, d0),
                        _mm512_cvtepi32_ps(sum0),
                        acc0,
                    );

                    let b1 = &*g1.add(i);
                    let (w1_lo, w1_hi) = unpack_r4_block_zmm(b1, &c);
                    let d1 = _mm512_permutexvar_ps(
                        c.d_bcast4_idx,
                        _mm512_castps128_ps512(e8m0_4_to_fp32_half(b1.e, &c)),
                    );
                    let dp10 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w1_lo, py.y_lo[0]), w1_hi, py.y_hi[0]);
                    let dp11 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w1_lo, py.y_lo[1]), w1_hi, py.y_hi[1]);
                    let dp12 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w1_lo, py.y_lo[2]), w1_hi, py.y_hi[2]);
                    let dp13 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w1_lo, py.y_lo[3]), w1_hi, py.y_hi[3]);
                    let sum1 = _mm512_sub_epi32(
                        transpose_reduce4_zmm(dp10, dp11, dp12, dp13),
                        py.bias16,
                    );
                    acc1 = _mm512_fmadd_ps(
                        _mm512_mul_ps(py.yd16, d1),
                        _mm512_cvtepi32_ps(sum1),
                        acc1,
                    );
                }
                let r0 = rg * R4_GROUP_ROWS;
                let r1 = (rg + 1) * R4_GROUP_ROWS;
                store_4tok_rg(
                    acc0,
                    4,
                    row_start.saturating_sub(r0),
                    (row_end - r0).min(R4_GROUP_ROWS),
                    out,
                    out_stride,
                    r0,
                    &c,
                );
                store_4tok_rg(
                    acc1,
                    4,
                    row_start.saturating_sub(r1),
                    (row_end - r1).min(R4_GROUP_ROWS),
                    out,
                    out_stride,
                    r1,
                    &c,
                );
                rg += 2;
            }
            if rg < rg_end {
                let g0 = mat.add(rg * nb);
                let mut acc0 = _mm512_setzero_ps();
                for i in 0..nb {
                    let py = if i < MAX_STACK_NB {
                        packed[i]
                    } else {
                        load_pack4_q8_1(y_rows, nb, 0, 4, i, &c)
                    };
                    let b0 = &*g0.add(i);
                    let (w0_lo, w0_hi) = unpack_r4_block_zmm(b0, &c);
                    let d0 = _mm512_permutexvar_ps(
                        c.d_bcast4_idx,
                        _mm512_castps128_ps512(e8m0_4_to_fp32_half(b0.e, &c)),
                    );
                    let dp00 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, py.y_lo[0]), w0_hi, py.y_hi[0]);
                    let dp01 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, py.y_lo[1]), w0_hi, py.y_hi[1]);
                    let dp02 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, py.y_lo[2]), w0_hi, py.y_hi[2]);
                    let dp03 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, py.y_lo[3]), w0_hi, py.y_hi[3]);
                    let sum0 = _mm512_sub_epi32(
                        transpose_reduce4_zmm(dp00, dp01, dp02, dp03),
                        py.bias16,
                    );
                    acc0 = _mm512_fmadd_ps(
                        _mm512_mul_ps(py.yd16, d0),
                        _mm512_cvtepi32_ps(sum0),
                        acc0,
                    );
                }
                let r0 = rg * R4_GROUP_ROWS;
                store_4tok_rg(
                    acc0,
                    4,
                    row_start.saturating_sub(r0),
                    (row_end - r0).min(R4_GROUP_ROWS),
                    out,
                    out_stride,
                    r0,
                    &c,
                );
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: Caller guarantees valid mat/y_rows/out bounds, M in 5..=8, and Cascade Lake AVX-512BW+VNNI.
    unsafe fn matmul_mxfp4_r4_m5_8_avx512<const M: usize>(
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
            let zero_p4 = Pack4Q8_1 {
                y_lo: [c.zero; 4],
                y_hi: [c.zero; 4],
                bias16: c.zero,
                yd16: _mm512_setzero_ps(),
            };
            let hi_t = M - 4;
            let n_pack = nb.min(MAX_STACK_NB);
            let mut packed_a = [zero_p4; MAX_STACK_NB];
            let mut packed_b = [zero_p4; MAX_STACK_NB];
            for i in 0..n_pack {
                packed_a[i] = load_pack4_q8_1(y_rows, nb, 0, 4, i, &c);
                packed_b[i] = load_pack4_q8_1(y_rows, nb, 4, hi_t, i, &c);
            }

            let out_hi = out.add(4 * out_stride);
            let rg_start = row_start / R4_GROUP_ROWS;
            let rg_end = row_end.div_ceil(R4_GROUP_ROWS);
            let mut rg = rg_start;
            while rg + 2 <= rg_end {
                let g0 = mat.add(rg * nb);
                let g1 = g0.add(nb);
                let mut acc0_a = _mm512_setzero_ps();
                let mut acc0_b = _mm512_setzero_ps();
                let mut acc1_a = _mm512_setzero_ps();
                let mut acc1_b = _mm512_setzero_ps();
                for i in 0..nb {
                    if i + 4 < nb {
                        _mm_prefetch(g0.add(i + 4) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(g1.add(i + 4) as *const i8, _MM_HINT_T0);
                    }
                    let (pa, pb) = if i < MAX_STACK_NB {
                        (packed_a[i], packed_b[i])
                    } else {
                        (
                            load_pack4_q8_1(y_rows, nb, 0, 4, i, &c),
                            load_pack4_q8_1(y_rows, nb, 4, hi_t, i, &c),
                        )
                    };

                    let b0 = &*g0.add(i);
                    let (w0_lo, w0_hi) = unpack_r4_block_zmm(b0, &c);
                    let d0 = _mm512_permutexvar_ps(
                        c.d_bcast4_idx,
                        _mm512_castps128_ps512(e8m0_4_to_fp32_half(b0.e, &c)),
                    );
                    let d0a0 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, pa.y_lo[0]), w0_hi, pa.y_hi[0]);
                    let d0a1 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, pa.y_lo[1]), w0_hi, pa.y_hi[1]);
                    let d0a2 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, pa.y_lo[2]), w0_hi, pa.y_hi[2]);
                    let d0a3 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, pa.y_lo[3]), w0_hi, pa.y_hi[3]);
                    let s0a = _mm512_sub_epi32(
                        transpose_reduce4_zmm(d0a0, d0a1, d0a2, d0a3),
                        pa.bias16,
                    );
                    acc0_a = _mm512_fmadd_ps(
                        _mm512_mul_ps(pa.yd16, d0),
                        _mm512_cvtepi32_ps(s0a),
                        acc0_a,
                    );

                    let d0b0 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, pb.y_lo[0]), w0_hi, pb.y_hi[0]);
                    let d0b1 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, pb.y_lo[1]), w0_hi, pb.y_hi[1]);
                    let d0b2 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, pb.y_lo[2]), w0_hi, pb.y_hi[2]);
                    let d0b3 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, pb.y_lo[3]), w0_hi, pb.y_hi[3]);
                    let s0b = _mm512_sub_epi32(
                        transpose_reduce4_zmm(d0b0, d0b1, d0b2, d0b3),
                        pb.bias16,
                    );
                    acc0_b = _mm512_fmadd_ps(
                        _mm512_mul_ps(pb.yd16, d0),
                        _mm512_cvtepi32_ps(s0b),
                        acc0_b,
                    );

                    let b1 = &*g1.add(i);
                    let (w1_lo, w1_hi) = unpack_r4_block_zmm(b1, &c);
                    let d1 = _mm512_permutexvar_ps(
                        c.d_bcast4_idx,
                        _mm512_castps128_ps512(e8m0_4_to_fp32_half(b1.e, &c)),
                    );
                    let d1a0 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w1_lo, pa.y_lo[0]), w1_hi, pa.y_hi[0]);
                    let d1a1 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w1_lo, pa.y_lo[1]), w1_hi, pa.y_hi[1]);
                    let d1a2 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w1_lo, pa.y_lo[2]), w1_hi, pa.y_hi[2]);
                    let d1a3 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w1_lo, pa.y_lo[3]), w1_hi, pa.y_hi[3]);
                    let s1a = _mm512_sub_epi32(
                        transpose_reduce4_zmm(d1a0, d1a1, d1a2, d1a3),
                        pa.bias16,
                    );
                    acc1_a = _mm512_fmadd_ps(
                        _mm512_mul_ps(pa.yd16, d1),
                        _mm512_cvtepi32_ps(s1a),
                        acc1_a,
                    );

                    let d1b0 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w1_lo, pb.y_lo[0]), w1_hi, pb.y_hi[0]);
                    let d1b1 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w1_lo, pb.y_lo[1]), w1_hi, pb.y_hi[1]);
                    let d1b2 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w1_lo, pb.y_lo[2]), w1_hi, pb.y_hi[2]);
                    let d1b3 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w1_lo, pb.y_lo[3]), w1_hi, pb.y_hi[3]);
                    let s1b = _mm512_sub_epi32(
                        transpose_reduce4_zmm(d1b0, d1b1, d1b2, d1b3),
                        pb.bias16,
                    );
                    acc1_b = _mm512_fmadd_ps(
                        _mm512_mul_ps(pb.yd16, d1),
                        _mm512_cvtepi32_ps(s1b),
                        acc1_b,
                    );
                }
                let r0 = rg * R4_GROUP_ROWS;
                let r1 = (rg + 1) * R4_GROUP_ROWS;
                let k0_0 = row_start.saturating_sub(r0);
                let k1_0 = (row_end - r0).min(R4_GROUP_ROWS);
                let k0_1 = row_start.saturating_sub(r1);
                let k1_1 = (row_end - r1).min(R4_GROUP_ROWS);
                store_4tok_rg(acc0_a, 4, k0_0, k1_0, out, out_stride, r0, &c);
                store_4tok_rg(acc0_b, hi_t, k0_0, k1_0, out_hi, out_stride, r0, &c);
                store_4tok_rg(acc1_a, 4, k0_1, k1_1, out, out_stride, r1, &c);
                store_4tok_rg(acc1_b, hi_t, k0_1, k1_1, out_hi, out_stride, r1, &c);
                rg += 2;
            }
            if rg < rg_end {
                let g0 = mat.add(rg * nb);
                let mut acc0_a = _mm512_setzero_ps();
                let mut acc0_b = _mm512_setzero_ps();
                for i in 0..nb {
                    let (pa, pb) = if i < MAX_STACK_NB {
                        (packed_a[i], packed_b[i])
                    } else {
                        (
                            load_pack4_q8_1(y_rows, nb, 0, 4, i, &c),
                            load_pack4_q8_1(y_rows, nb, 4, hi_t, i, &c),
                        )
                    };
                    let b0 = &*g0.add(i);
                    let (w0_lo, w0_hi) = unpack_r4_block_zmm(b0, &c);
                    let d0 = _mm512_permutexvar_ps(
                        c.d_bcast4_idx,
                        _mm512_castps128_ps512(e8m0_4_to_fp32_half(b0.e, &c)),
                    );
                    let d0a0 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, pa.y_lo[0]), w0_hi, pa.y_hi[0]);
                    let d0a1 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, pa.y_lo[1]), w0_hi, pa.y_hi[1]);
                    let d0a2 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, pa.y_lo[2]), w0_hi, pa.y_hi[2]);
                    let d0a3 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, pa.y_lo[3]), w0_hi, pa.y_hi[3]);
                    let s0a = _mm512_sub_epi32(
                        transpose_reduce4_zmm(d0a0, d0a1, d0a2, d0a3),
                        pa.bias16,
                    );
                    acc0_a = _mm512_fmadd_ps(
                        _mm512_mul_ps(pa.yd16, d0),
                        _mm512_cvtepi32_ps(s0a),
                        acc0_a,
                    );

                    let d0b0 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, pb.y_lo[0]), w0_hi, pb.y_hi[0]);
                    let d0b1 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, pb.y_lo[1]), w0_hi, pb.y_hi[1]);
                    let d0b2 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, pb.y_lo[2]), w0_hi, pb.y_hi[2]);
                    let d0b3 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, pb.y_lo[3]), w0_hi, pb.y_hi[3]);
                    let s0b = _mm512_sub_epi32(
                        transpose_reduce4_zmm(d0b0, d0b1, d0b2, d0b3),
                        pb.bias16,
                    );
                    acc0_b = _mm512_fmadd_ps(
                        _mm512_mul_ps(pb.yd16, d0),
                        _mm512_cvtepi32_ps(s0b),
                        acc0_b,
                    );
                }
                let r0 = rg * R4_GROUP_ROWS;
                let k0_0 = row_start.saturating_sub(r0);
                let k1_0 = (row_end - r0).min(R4_GROUP_ROWS);
                store_4tok_rg(acc0_a, 4, k0_0, k1_0, out, out_stride, r0, &c);
                store_4tok_rg(acc0_b, hi_t, k0_0, k1_0, out_hi, out_stride, r0, &c);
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
                1 => matmul_mxfp4_r4_m1_3_avx512::<1>(
                    mat, nb, row_start, row_end, y_sub, out_sub, out_stride,
                ),
                2 => matmul_mxfp4_r4_m1_3_avx512::<2>(
                    mat, nb, row_start, row_end, y_sub, out_sub, out_stride,
                ),
                3 => matmul_mxfp4_r4_m1_3_avx512::<3>(
                    mat, nb, row_start, row_end, y_sub, out_sub, out_stride,
                ),
                4 => matmul_mxfp4_r4_m4_avx512(
                    mat, nb, row_start, row_end, y_sub, out_sub, out_stride,
                ),
                5 => matmul_mxfp4_r4_m5_8_avx512::<5>(
                    mat, nb, row_start, row_end, y_sub, out_sub, out_stride,
                ),
                6 => matmul_mxfp4_r4_m5_8_avx512::<6>(
                    mat, nb, row_start, row_end, y_sub, out_sub, out_stride,
                ),
                7 => matmul_mxfp4_r4_m5_8_avx512::<7>(
                    mat, nb, row_start, row_end, y_sub, out_sub, out_stride,
                ),
                _ => matmul_mxfp4_r4_m5_8_avx512::<8>(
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

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: Caller ensures p0..p3 each point to 17 readable bytes of a raw MXFP4 block.
    unsafe fn unpack_raw4_block_zmm(
        p0: *const u8,
        p1: *const u8,
        p2: *const u8,
        p3: *const u8,
        c: &Mxfp4AvxConsts,
    ) -> (__m512i, __m512i, [u8; 4]) {
        // SAFETY: p0..p3 each span 17 readable bytes (1 scale + 16 packed nibble bytes).
        unsafe {
            let (w_lo, w_hi) = unpack_4x16_mxfp4(p0.add(1), p1.add(1), p2.add(1), p3.add(1), c);
            (w_lo, w_hi, [*p0, *p1, *p2, *p3])
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees valid raw/y_rows/out bounds, M in 1..=3, and Cascade Lake AVX-512BW+VNNI.
    unsafe fn matmul_mxfp4_raw_m1_3_avx512<const M: usize>(
        raw: *const u8,
        rows: usize,
        nb: usize,
        row_start: usize,
        row_end: usize,
        y_rows: *const BlockQ8_1,
        out: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: Caller guarantees raw covers rows*nb*17 bytes and y_rows/out cover M tokens over row_start..row_end.
        unsafe {
            let c = mxfp4_consts();
            let row_bytes = nb * BLOCK_MXFP4_BYTES;
            let last_row = rows - 1;
            let zero_bc = BcastQ8_1 {
                y_lo: c.zero,
                y_hi: c.zero,
                bias16: c.zero,
                yd16: _mm512_setzero_ps(),
            };
            let n_pack = nb.min(MAX_STACK_NB);
            let mut packed = [[zero_bc; M]; MAX_STACK_NB];
            let mut nz = [0u8; MAX_STACK_NB];
            for i in 0..n_pack {
                let mut any = false;
                for t in 0..M {
                    let yb = y_rows.add(t * nb + i);
                    if (*yb).d != 0.0 {
                        any = true;
                    }
                    packed[i][t] = load_bcast_q8_1(yb);
                }
                nz[i] = u8::from(any);
            }

            let prefer_4row = row_bytes >= RAW_WIDE_ROW_BYTES;
            let rg_start = row_start / R4_GROUP_ROWS;
            let rg_end = row_end.div_ceil(R4_GROUP_ROWS);
            let mut rg = rg_start;
            while rg < rg_end {
                let r_base = rg * R4_GROUP_ROWS;
                if !prefer_4row && rg + 4 <= rg_end && r_base >= row_start && r_base + 16 <= row_end
                {
                    let mut acc = [_mm512_setzero_ps(); M];
                    let g0 = raw.add(r_base * row_bytes);
                    let g1 = raw.add((r_base + 4) * row_bytes);
                    let g2 = raw.add((r_base + 8) * row_bytes);
                    let g3 = raw.add((r_base + 12) * row_bytes);
                    for i in 0..nb {
                        let boff = i * BLOCK_MXFP4_BYTES;
                        if (i & 3) == 0 && boff + RAW_XPLINE_PREFETCH_BYTES < row_bytes {
                            let poff = boff + RAW_XPLINE_PREFETCH_BYTES;
                            _mm_prefetch(g0.add(poff) as *const i8, _MM_HINT_T0);
                            _mm_prefetch(g1.add(poff) as *const i8, _MM_HINT_T0);
                            _mm_prefetch(g2.add(poff) as *const i8, _MM_HINT_T0);
                            _mm_prefetch(g3.add(poff) as *const i8, _MM_HINT_T0);
                        }
                        if i < MAX_STACK_NB {
                            if nz[i] == 0 {
                                continue;
                            }
                        } else {
                            let mut any = false;
                            for t in 0..M {
                                if (*y_rows.add(t * nb + i)).d != 0.0 {
                                    any = true;
                                    break;
                                }
                            }
                            if !any {
                                continue;
                            }
                        }
                        let (w0_lo, w0_hi, e0) = unpack_raw4_block_zmm(
                            g0.add(boff),
                            g0.add(row_bytes + boff),
                            g0.add(2 * row_bytes + boff),
                            g0.add(3 * row_bytes + boff),
                            &c,
                        );
                        let (w1_lo, w1_hi, e1) = unpack_raw4_block_zmm(
                            g1.add(boff),
                            g1.add(row_bytes + boff),
                            g1.add(2 * row_bytes + boff),
                            g1.add(3 * row_bytes + boff),
                            &c,
                        );
                        let (w2_lo, w2_hi, e2) = unpack_raw4_block_zmm(
                            g2.add(boff),
                            g2.add(row_bytes + boff),
                            g2.add(2 * row_bytes + boff),
                            g2.add(3 * row_bytes + boff),
                            &c,
                        );
                        let (w3_lo, w3_hi, e3) = unpack_raw4_block_zmm(
                            g3.add(boff),
                            g3.add(row_bytes + boff),
                            g3.add(2 * row_bytes + boff),
                            g3.add(3 * row_bytes + boff),
                            &c,
                        );
                        let e_raw = _mm_set_epi32(
                            u32::from_le_bytes(e3) as i32,
                            u32::from_le_bytes(e2) as i32,
                            u32::from_le_bytes(e1) as i32,
                            u32::from_le_bytes(e0) as i32,
                        );
                        let d16 = e8m0_16_to_fp32_half_zmm(_mm_shuffle_epi8(e_raw, c.e_tr4x4), &c);
                        for t in 0..M {
                            let py = if i < MAX_STACK_NB {
                                packed[i][t]
                            } else {
                                load_bcast_q8_1(y_rows.add(t * nb + i))
                            };
                            let dp0 =
                                dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, py.y_lo), w0_hi, py.y_hi);
                            let dp1 =
                                dpbusd_epi32(dpbusd_epi32(c.zero, w1_lo, py.y_lo), w1_hi, py.y_hi);
                            let dp2 =
                                dpbusd_epi32(dpbusd_epi32(c.zero, w2_lo, py.y_lo), w2_hi, py.y_hi);
                            let dp3 =
                                dpbusd_epi32(dpbusd_epi32(c.zero, w3_lo, py.y_lo), w3_hi, py.y_hi);
                            let sum16 = _mm512_sub_epi32(
                                transpose_reduce4_zmm(dp0, dp1, dp2, dp3),
                                py.bias16,
                            );
                            acc[t] = _mm512_fmadd_ps(
                                _mm512_mul_ps(py.yd16, d16),
                                _mm512_cvtepi32_ps(sum16),
                                acc[t],
                            );
                        }
                    }
                    for t in 0..M {
                        let res = _mm512_permutexvar_ps(c.tr4x4_idx, acc[t]);
                        _mm512_storeu_ps(out.add(t * out_stride + r_base), res);
                    }
                    rg += 4;
                } else {
                    let k0 = row_start.saturating_sub(r_base);
                    let k1 = (row_end - r_base).min(R4_GROUP_ROWS);
                    let rp0 = raw.add(r_base.min(last_row) * row_bytes);
                    let rp1 = raw.add((r_base + 1).min(last_row) * row_bytes);
                    let rp2 = raw.add((r_base + 2).min(last_row) * row_bytes);
                    let rp3 = raw.add((r_base + 3).min(last_row) * row_bytes);
                    let mut acc = [_mm_setzero_ps(); M];
                    for i in 0..nb {
                        let boff = i * BLOCK_MXFP4_BYTES;
                        if (i & 3) == 0 && boff + RAW_XPLINE_PREFETCH_BYTES < row_bytes {
                            let poff = boff + RAW_XPLINE_PREFETCH_BYTES;
                            _mm_prefetch(rp0.add(poff) as *const i8, _MM_HINT_T0);
                            _mm_prefetch(rp1.add(poff) as *const i8, _MM_HINT_T0);
                            _mm_prefetch(rp2.add(poff) as *const i8, _MM_HINT_T0);
                            _mm_prefetch(rp3.add(poff) as *const i8, _MM_HINT_T0);
                        }
                        if i < MAX_STACK_NB {
                            if nz[i] == 0 {
                                continue;
                            }
                        } else {
                            let mut any = false;
                            for t in 0..M {
                                if (*y_rows.add(t * nb + i)).d != 0.0 {
                                    any = true;
                                    break;
                                }
                            }
                            if !any {
                                continue;
                            }
                        }
                        let (w_lo, w_hi, e4) = unpack_raw4_block_zmm(
                            rp0.add(boff),
                            rp1.add(boff),
                            rp2.add(boff),
                            rp3.add(boff),
                            &c,
                        );
                        let d4 = e8m0_4_to_fp32_half(e4, &c);
                        for t in 0..M {
                            let py = if i < MAX_STACK_NB {
                                packed[i][t]
                            } else {
                                load_bcast_q8_1(y_rows.add(t * nb + i))
                            };
                            let dp =
                                dpbusd_epi32(dpbusd_epi32(c.zero, w_lo, py.y_lo), w_hi, py.y_hi);
                            let red = transpose_reduce4_zmm(dp, c.zero, c.zero, c.zero);
                            let sum4 = _mm_sub_epi32(
                                _mm512_castsi512_si128(_mm512_permutexvar_epi32(c.tr4x4_idx, red)),
                                _mm512_castsi512_si128(py.bias16),
                            );
                            acc[t] = _mm_fmadd_ps(
                                _mm_mul_ps(_mm512_castps512_ps128(py.yd16), d4),
                                _mm_cvtepi32_ps(sum4),
                                acc[t],
                            );
                        }
                    }
                    if k0 == 0 && k1 == R4_GROUP_ROWS {
                        for t in 0..M {
                            _mm_storeu_ps(out.add(t * out_stride + r_base), acc[t]);
                        }
                    } else {
                        let mut tmp = [0.0f32; 4];
                        for t in 0..M {
                            _mm_storeu_ps(tmp.as_mut_ptr(), acc[t]);
                            let dst = out.add(t * out_stride + r_base);
                            for k in k0..k1 {
                                *dst.add(k) = tmp[k];
                            }
                        }
                    }
                    rg += 1;
                }
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees valid raw/y_rows/out bounds for 4 tokens and Cascade Lake AVX-512BW+VNNI.
    unsafe fn matmul_mxfp4_raw_m4_avx512(
        raw: *const u8,
        rows: usize,
        nb: usize,
        row_start: usize,
        row_end: usize,
        y_rows: *const BlockQ8_1,
        out: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: Caller guarantees valid raw, y_rows, and out bounds for 4 tokens and row_start..row_end.
        unsafe {
            let c = mxfp4_consts();
            let row_bytes = nb * BLOCK_MXFP4_BYTES;
            let last_row = rows - 1;
            let zero_p4 = Pack4Q8_1 {
                y_lo: [c.zero; 4],
                y_hi: [c.zero; 4],
                bias16: c.zero,
                yd16: _mm512_setzero_ps(),
            };
            let n_pack = nb.min(MAX_STACK_NB);
            let mut packed = [zero_p4; MAX_STACK_NB];
            let mut nz = [0u8; MAX_STACK_NB];
            for i in 0..n_pack {
                let mut any = false;
                for t in 0..4 {
                    if (*y_rows.add(t * nb + i)).d != 0.0 {
                        any = true;
                        break;
                    }
                }
                nz[i] = u8::from(any);
                packed[i] = load_pack4_q8_1(y_rows, nb, 0, 4, i, &c);
            }

            let rg_start = row_start / R4_GROUP_ROWS;
            let rg_end = row_end.div_ceil(R4_GROUP_ROWS);
            for rg in rg_start..rg_end {
                let r0 = rg * R4_GROUP_ROWS;
                let rp0 = raw.add(r0.min(last_row) * row_bytes);
                let rp1 = raw.add((r0 + 1).min(last_row) * row_bytes);
                let rp2 = raw.add((r0 + 2).min(last_row) * row_bytes);
                let rp3 = raw.add((r0 + 3).min(last_row) * row_bytes);
                let mut acc0 = _mm512_setzero_ps();
                for i in 0..nb {
                    let boff = i * BLOCK_MXFP4_BYTES;
                    if (i & 3) == 0 && boff + RAW_XPLINE_PREFETCH_BYTES < row_bytes {
                        let poff = boff + RAW_XPLINE_PREFETCH_BYTES;
                        _mm_prefetch(rp0.add(poff) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(rp1.add(poff) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(rp2.add(poff) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(rp3.add(poff) as *const i8, _MM_HINT_T0);
                    }
                    if i < MAX_STACK_NB {
                        if nz[i] == 0 {
                            continue;
                        }
                    } else {
                        let mut any = false;
                        for t in 0..4 {
                            if (*y_rows.add(t * nb + i)).d != 0.0 {
                                any = true;
                                break;
                            }
                        }
                        if !any {
                            continue;
                        }
                    }
                    let py = if i < MAX_STACK_NB {
                        packed[i]
                    } else {
                        load_pack4_q8_1(y_rows, nb, 0, 4, i, &c)
                    };
                    let (w0_lo, w0_hi, e0) = unpack_raw4_block_zmm(
                        rp0.add(boff),
                        rp1.add(boff),
                        rp2.add(boff),
                        rp3.add(boff),
                        &c,
                    );
                    let d0 = _mm512_permutexvar_ps(
                        c.d_bcast4_idx,
                        _mm512_castps128_ps512(e8m0_4_to_fp32_half(e0, &c)),
                    );
                    let dp00 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, py.y_lo[0]), w0_hi, py.y_hi[0]);
                    let dp01 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, py.y_lo[1]), w0_hi, py.y_hi[1]);
                    let dp02 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, py.y_lo[2]), w0_hi, py.y_hi[2]);
                    let dp03 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, py.y_lo[3]), w0_hi, py.y_hi[3]);
                    let sum0 = _mm512_sub_epi32(
                        transpose_reduce4_zmm(dp00, dp01, dp02, dp03),
                        py.bias16,
                    );
                    acc0 = _mm512_fmadd_ps(
                        _mm512_mul_ps(py.yd16, d0),
                        _mm512_cvtepi32_ps(sum0),
                        acc0,
                    );
                }
                store_4tok_rg(
                    acc0,
                    4,
                    row_start.saturating_sub(r0),
                    (row_end - r0).min(R4_GROUP_ROWS),
                    out,
                    out_stride,
                    r0,
                    &c,
                );
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees valid raw/y_rows/out bounds, M in 5..=8, and Cascade Lake AVX-512BW+VNNI.
    unsafe fn matmul_mxfp4_raw_m5_8_avx512<const M: usize>(
        raw: *const u8,
        rows: usize,
        nb: usize,
        row_start: usize,
        row_end: usize,
        y_rows: *const BlockQ8_1,
        out: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: Caller guarantees valid raw, y_rows, and out bounds for M tokens and row_start..row_end.
        unsafe {
            let c = mxfp4_consts();
            let row_bytes = nb * BLOCK_MXFP4_BYTES;
            let last_row = rows - 1;
            let zero_p4 = Pack4Q8_1 {
                y_lo: [c.zero; 4],
                y_hi: [c.zero; 4],
                bias16: c.zero,
                yd16: _mm512_setzero_ps(),
            };
            let hi_t = M - 4;
            let n_pack = nb.min(MAX_STACK_NB);
            let mut packed_a = [zero_p4; MAX_STACK_NB];
            let mut packed_b = [zero_p4; MAX_STACK_NB];
            let mut nz = [0u8; MAX_STACK_NB];
            for i in 0..n_pack {
                let mut any = false;
                for t in 0..M {
                    if (*y_rows.add(t * nb + i)).d != 0.0 {
                        any = true;
                        break;
                    }
                }
                nz[i] = u8::from(any);
                packed_a[i] = load_pack4_q8_1(y_rows, nb, 0, 4, i, &c);
                packed_b[i] = load_pack4_q8_1(y_rows, nb, 4, hi_t, i, &c);
            }

            let out_hi = out.add(4 * out_stride);
            let rg_start = row_start / R4_GROUP_ROWS;
            let rg_end = row_end.div_ceil(R4_GROUP_ROWS);
            for rg in rg_start..rg_end {
                let r0 = rg * R4_GROUP_ROWS;
                let rp0 = raw.add(r0.min(last_row) * row_bytes);
                let rp1 = raw.add((r0 + 1).min(last_row) * row_bytes);
                let rp2 = raw.add((r0 + 2).min(last_row) * row_bytes);
                let rp3 = raw.add((r0 + 3).min(last_row) * row_bytes);
                let mut acc0_a = _mm512_setzero_ps();
                let mut acc0_b = _mm512_setzero_ps();
                for i in 0..nb {
                    let boff = i * BLOCK_MXFP4_BYTES;
                    if (i & 3) == 0 && boff + RAW_XPLINE_PREFETCH_BYTES < row_bytes {
                        let poff = boff + RAW_XPLINE_PREFETCH_BYTES;
                        _mm_prefetch(rp0.add(poff) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(rp1.add(poff) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(rp2.add(poff) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(rp3.add(poff) as *const i8, _MM_HINT_T0);
                    }
                    if i < MAX_STACK_NB {
                        if nz[i] == 0 {
                            continue;
                        }
                    } else {
                        let mut any = false;
                        for t in 0..M {
                            if (*y_rows.add(t * nb + i)).d != 0.0 {
                                any = true;
                                break;
                            }
                        }
                        if !any {
                            continue;
                        }
                    }
                    let (pa, pb) = if i < MAX_STACK_NB {
                        (packed_a[i], packed_b[i])
                    } else {
                        (
                            load_pack4_q8_1(y_rows, nb, 0, 4, i, &c),
                            load_pack4_q8_1(y_rows, nb, 4, hi_t, i, &c),
                        )
                    };
                    let (w0_lo, w0_hi, e0) = unpack_raw4_block_zmm(
                        rp0.add(boff),
                        rp1.add(boff),
                        rp2.add(boff),
                        rp3.add(boff),
                        &c,
                    );
                    let d0 = _mm512_permutexvar_ps(
                        c.d_bcast4_idx,
                        _mm512_castps128_ps512(e8m0_4_to_fp32_half(e0, &c)),
                    );
                    let d0a0 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, pa.y_lo[0]), w0_hi, pa.y_hi[0]);
                    let d0a1 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, pa.y_lo[1]), w0_hi, pa.y_hi[1]);
                    let d0a2 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, pa.y_lo[2]), w0_hi, pa.y_hi[2]);
                    let d0a3 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, pa.y_lo[3]), w0_hi, pa.y_hi[3]);
                    let s0a = _mm512_sub_epi32(
                        transpose_reduce4_zmm(d0a0, d0a1, d0a2, d0a3),
                        pa.bias16,
                    );
                    acc0_a = _mm512_fmadd_ps(
                        _mm512_mul_ps(pa.yd16, d0),
                        _mm512_cvtepi32_ps(s0a),
                        acc0_a,
                    );

                    let d0b0 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, pb.y_lo[0]), w0_hi, pb.y_hi[0]);
                    let d0b1 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, pb.y_lo[1]), w0_hi, pb.y_hi[1]);
                    let d0b2 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, pb.y_lo[2]), w0_hi, pb.y_hi[2]);
                    let d0b3 =
                        dpbusd_epi32(dpbusd_epi32(c.zero, w0_lo, pb.y_lo[3]), w0_hi, pb.y_hi[3]);
                    let s0b = _mm512_sub_epi32(
                        transpose_reduce4_zmm(d0b0, d0b1, d0b2, d0b3),
                        pb.bias16,
                    );
                    acc0_b = _mm512_fmadd_ps(
                        _mm512_mul_ps(pb.yd16, d0),
                        _mm512_cvtepi32_ps(s0b),
                        acc0_b,
                    );
                }
                let k0_0 = row_start.saturating_sub(r0);
                let k1_0 = (row_end - r0).min(R4_GROUP_ROWS);
                store_4tok_rg(acc0_a, 4, k0_0, k1_0, out, out_stride, r0, &c);
                store_4tok_rg(acc0_b, hi_t, k0_0, k1_0, out_hi, out_stride, r0, &c);
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees Cascade Lake AVX-512BW+VNNI support, chunk in 1..=MAX_PACKED_M, and valid bounds.
    unsafe fn dispatch_mxfp4_raw_q8_1_chunk(
        raw: *const u8,
        rows: usize,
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
                1 => matmul_mxfp4_raw_m1_3_avx512::<1>(
                    raw, rows, nb, row_start, row_end, y_sub, out_sub, out_stride,
                ),
                2 => matmul_mxfp4_raw_m1_3_avx512::<2>(
                    raw, rows, nb, row_start, row_end, y_sub, out_sub, out_stride,
                ),
                3 => matmul_mxfp4_raw_m1_3_avx512::<3>(
                    raw, rows, nb, row_start, row_end, y_sub, out_sub, out_stride,
                ),
                4 => matmul_mxfp4_raw_m4_avx512(
                    raw, rows, nb, row_start, row_end, y_sub, out_sub, out_stride,
                ),
                5 => matmul_mxfp4_raw_m5_8_avx512::<5>(
                    raw, rows, nb, row_start, row_end, y_sub, out_sub, out_stride,
                ),
                6 => matmul_mxfp4_raw_m5_8_avx512::<6>(
                    raw, rows, nb, row_start, row_end, y_sub, out_sub, out_stride,
                ),
                7 => matmul_mxfp4_raw_m5_8_avx512::<7>(
                    raw, rows, nb, row_start, row_end, y_sub, out_sub, out_stride,
                ),
                _ => matmul_mxfp4_raw_m5_8_avx512::<8>(
                    raw, rows, nb, row_start, row_end, y_sub, out_sub, out_stride,
                ),
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees Cascade Lake AVX-512BW+VNNI support and valid raw/y_rows/out bounds.
    pub unsafe fn dispatch_mxfp4_raw_q8_1(
        raw: *const u8,
        rows: usize,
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
                dispatch_mxfp4_raw_q8_1_chunk(
                    raw, rows, nb, row_start, row_end, y_rows, m, out, out_stride,
                );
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
                    dispatch_mxfp4_raw_q8_1_chunk(
                        raw, rows, nb, r0, r1, y_sub, chunk, out_sub, out_stride,
                    );
                    t0 += chunk;
                }
                r0 = r1;
            }
        }
    }
}
