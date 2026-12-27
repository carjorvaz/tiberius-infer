use std::path::Path;

#[cfg(all(target_arch = "x86_64", not(miri)))]
use ti_format::gguf::F8_E4M3_BF16_LUT;
use ti_format::gguf::{GgmlType, GgufMemoryModel, F8_E4M3_LUT};
#[cfg(not(miri))]
use ti_format::gguf::path_is_fsdax;
#[cfg(not(miri))]
use ti_format::MmapFile;

use crate::graft::{f16_to_f32, parse_standalone_gguf_header_file};

pub const GGUF_ENGRAM_TENSOR_NAME: &str = "per_layer_token_embd.weight";
pub const GGUF_ENGRAM_PREFETCH_DIST: usize = 8;

pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

pub const KVALUES_IQ4NL_F32: [f32; 16] = [
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0,
    89.0, 113.0,
];

#[inline]
pub const fn is_supported_gguf_engram_dtype(dtype: GgmlType) -> bool {
    matches!(
        dtype,
        GgmlType::IQ4_NL
            | GgmlType::F8E4M3
            | GgmlType::Q8_0
            | GgmlType::BF16
            | GgmlType::F16
            | GgmlType::F32
    )
}

#[inline]
fn prefetch_row_bytes(ptr: *const u8, row_bytes: usize) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    // SAFETY: x86 _mm_prefetch is a non-faulting hint; caller bounds-checks row_id < n_rows.
    unsafe {
        use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        let mut off = 0usize;
        while off < row_bytes {
            _mm_prefetch(ptr.add(off) as *const i8, _MM_HINT_T0);
            off += 64;
        }
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        let _ = (ptr, row_bytes);
    }
}

#[inline]
pub fn dequant_f8_e4m3_row_scalar(raw: &[u8], out: &mut [f32]) {
    assert_eq!(raw.len(), out.len());
    for (dst, &b) in out.iter_mut().zip(raw.iter()) {
        *dst = F8_E4M3_LUT[b as usize];
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
// SAFETY: Caller guarantees AVX-512F/BW/VL support and raw.len() == out.len().
unsafe fn dequant_f8_e4m3_row_avx512_vpermt2w(raw: &[u8], out: &mut [f32]) {
    use core::arch::x86_64::*;

    let n = out.len();
    let src = raw.as_ptr();
    let dst = out.as_mut_ptr();
    let lut_ptr = F8_E4M3_BF16_LUT.as_ptr();
    let v_mag_mask = _mm512_set1_epi16(0x007f);
    let v_hi_bit = _mm512_set1_epi16(0x0040);
    let v_sign_in = _mm512_set1_epi16(0x0080);
    let v_sign_out = _mm512_set1_epi16(-32768i16);
    let v_all_ones = _mm512_set1_epi16(-1i16);

    // SAFETY: F8_E4M3_BF16_LUT has 256 u16 entries (first 128 span 4 x 32 u16 loads); raw/out bounds checked by loop.
    unsafe {
        let t0 = _mm512_loadu_si512(lut_ptr as *const __m512i);
        let t1 = _mm512_loadu_si512(lut_ptr.add(32) as *const __m512i);
        let t2 = _mm512_loadu_si512(lut_ptr.add(64) as *const __m512i);
        let t3 = _mm512_loadu_si512(lut_ptr.add(96) as *const __m512i);

        let mut i = 0usize;
        while i + 32 <= n {
            let b32 = _mm256_loadu_si256(src.add(i) as *const __m256i);
            let b16 = _mm512_cvtepu8_epi16(b32);
            let mag = _mm512_and_si512(b16, v_mag_mask);
            let lo64 = _mm512_permutex2var_epi16(t0, mag, t1);
            let hi64 = _mm512_permutex2var_epi16(t2, mag, t3);
            let is_hi = _mm512_test_epi16_mask(mag, v_hi_bit);
            let bf16_abs = _mm512_mask_mov_epi16(lo64, is_hi, hi64);
            let sign_m = _mm512_test_epi16_mask(b16, v_sign_in);
            let nz_m = _mm512_test_epi16_mask(bf16_abs, v_all_ones);
            let bf16_neg = _mm512_or_si512(bf16_abs, v_sign_out);
            let bf16 = _mm512_mask_mov_epi16(bf16_abs, sign_m & nz_m, bf16_neg);

            let lo16 = _mm512_castsi512_si256(bf16);
            let hi16 = _mm512_extracti64x4_epi64(bf16, 1);
            let f_lo = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(lo16), 16));
            let f_hi = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(hi16), 16));
            _mm512_storeu_ps(dst.add(i), f_lo);
            _mm512_storeu_ps(dst.add(i + 16), f_hi);
            i += 32;
        }
        while i < n {
            *dst.add(i) = F8_E4M3_LUT[*src.add(i) as usize];
            i += 1;
        }
    }
}

#[inline]
pub fn dequant_f8_e4m3_row(raw: &[u8], out: &mut [f32]) {
    assert_eq!(raw.len(), out.len());
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if out.len() >= 32
        && std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vl")
    {
        // SAFETY: AVX-512F/BW/VL verified above and raw.len() == out.len().
        unsafe { dequant_f8_e4m3_row_avx512_vpermt2w(raw, out) };
        return;
    }
    dequant_f8_e4m3_row_scalar(raw, out);
}

#[inline]
pub fn dequant_iq4_nl_row_scalar(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % 32, 0);
    let nb = out.len() / 32;
    assert_eq!(raw.len(), nb * 18);
    for (bi, dst) in out.chunks_exact_mut(32).enumerate() {
        let blk = &raw[bi * 18..(bi + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        for j in 0..16 {
            dst[j] = d * (KVALUES_IQ4NL[(qs[j] & 0x0f) as usize] as f32);
            dst[j + 16] = d * (KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32);
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
// SAFETY: Caller guarantees AVX-512F/BW/VL support, out.len() % 32 == 0, and raw.len() == (out.len() / 32) * 18.
unsafe fn dequant_iq4_nl_row_avx512_vpermps(raw: &[u8], out: &mut [f32]) {
    use core::arch::x86_64::*;

    let nb = out.len() / 32;
    let src = raw.as_ptr();
    let dst = out.as_mut_ptr();
    let mask_0f = _mm512_set1_epi32(0x0f);

    // SAFETY: KVALUES_IQ4NL_F32 has 16 f32s; raw covers nb * 18 bytes and dst covers nb * 32 f32s.
    unsafe {
        let lut_f32 = _mm512_loadu_ps(KVALUES_IQ4NL_F32.as_ptr());
        for bi in 0..nb {
            let blk = src.add(bi * 18);
            let d = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
            let vd = _mm512_set1_ps(d);
            let q16 = _mm_loadu_si128(blk.add(2) as *const __m128i);
            let q32 = _mm512_cvtepu8_epi32(q16);
            let lo_idx = _mm512_and_si512(q32, mask_0f);
            let hi_idx = _mm512_srli_epi32(q32, 4);
            let lo_f = _mm512_mul_ps(vd, _mm512_permutexvar_ps(lo_idx, lut_f32));
            let hi_f = _mm512_mul_ps(vd, _mm512_permutexvar_ps(hi_idx, lut_f32));
            _mm512_storeu_ps(dst.add(bi * 32), lo_f);
            _mm512_storeu_ps(dst.add(bi * 32 + 16), hi_f);
        }
    }
}

#[inline]
pub fn dequant_iq4_nl_row(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % 32, 0);
    let nb = out.len() / 32;
    assert_eq!(raw.len(), nb * 18);
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if nb > 0
        && std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vl")
    {
        // SAFETY: AVX-512F/BW/VL verified above and slice lengths asserted against 18B/32-elem blocks.
        unsafe { dequant_iq4_nl_row_avx512_vpermps(raw, out) };
        return;
    }
    dequant_iq4_nl_row_scalar(raw, out);
}

#[inline]
pub fn dequant_q8_0_row_scalar(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % 32, 0);
    let nb = out.len() / 32;
    assert_eq!(raw.len(), nb * 34);
    for (bi, dst) in out.chunks_exact_mut(32).enumerate() {
        let blk = &raw[bi * 34..(bi + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for j in 0..32 {
            dst[j] = d * ((blk[2 + j] as i8) as f32);
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f,avx512bw")]
// SAFETY: Caller guarantees AVX-512F/BW support, out.len() % 32 == 0, and raw.len() == (out.len() / 32) * 34.
unsafe fn dequant_q8_0_row_avx512(raw: &[u8], out: &mut [f32]) {
    use core::arch::x86_64::*;

    let nb = out.len() / 32;
    let src = raw.as_ptr();
    let dst = out.as_mut_ptr();
    // SAFETY: Caller guarantees raw covers nb * 34 bytes and dst covers nb * 32 f32s.
    unsafe {
        for bi in 0..nb {
            let blk = src.add(bi * 34);
            let d = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
            let vd = _mm512_set1_ps(d);
            let q0 = _mm_loadu_si128(blk.add(2) as *const __m128i);
            let q1 = _mm_loadu_si128(blk.add(18) as *const __m128i);
            let f0 = _mm512_mul_ps(vd, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)));
            let f1 = _mm512_mul_ps(vd, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)));
            _mm512_storeu_ps(dst.add(bi * 32), f0);
            _mm512_storeu_ps(dst.add(bi * 32 + 16), f1);
        }
    }
}

#[inline]
pub fn dequant_q8_0_row(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % 32, 0);
    let nb = out.len() / 32;
    assert_eq!(raw.len(), nb * 34);
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if nb > 0
        && std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
    {
        // SAFETY: AVX-512F/BW verified above and slice lengths asserted against 34B/32-elem blocks.
        unsafe { dequant_q8_0_row_avx512(raw, out) };
        return;
    }
    dequant_q8_0_row_scalar(raw, out);
}

#[inline]
pub fn dequant_bf16_row_scalar(raw: &[u8], out: &mut [f32]) {
    assert_eq!(raw.len(), out.len() * 2);
    for (i, dst) in out.iter_mut().enumerate() {
        let bits = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]) as u32;
        *dst = f32::from_bits(bits << 16);
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
// SAFETY: Caller guarantees AVX-512F/BW/VL support and raw.len() == out.len() * 2.
unsafe fn dequant_bf16_row_avx512(raw: &[u8], out: &mut [f32]) {
    use core::arch::x86_64::*;

    let n = out.len();
    let src = raw.as_ptr();
    let dst = out.as_mut_ptr();
    // SAFETY: Caller guarantees raw covers n * 2 bytes and dst covers n f32s.
    unsafe {
        let mut i = 0usize;
        while i + 16 <= n {
            let v16 = _mm256_loadu_si256(src.add(i * 2) as *const __m256i);
            let v32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(v16), 16);
            _mm512_storeu_ps(dst.add(i), _mm512_castsi512_ps(v32));
            i += 16;
        }
        while i < n {
            let bits = u16::from_le_bytes([*src.add(i * 2), *src.add(i * 2 + 1)]) as u32;
            *dst.add(i) = f32::from_bits(bits << 16);
            i += 1;
        }
    }
}

#[inline]
pub fn dequant_bf16_row(raw: &[u8], out: &mut [f32]) {
    assert_eq!(raw.len(), out.len() * 2);
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if out.len() >= 16
        && std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vl")
    {
        // SAFETY: AVX-512F/BW/VL verified above and raw.len() == out.len() * 2.
        unsafe { dequant_bf16_row_avx512(raw, out) };
        return;
    }
    dequant_bf16_row_scalar(raw, out);
}

#[inline]
pub fn dequant_f16_row(raw: &[u8], out: &mut [f32]) {
    assert_eq!(raw.len(), out.len() * 2);
    for (i, dst) in out.iter_mut().enumerate() {
        *dst = f16_to_f32(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]));
    }
}

#[inline]
pub fn dequant_f32_row(raw: &[u8], out: &mut [f32]) {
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

pub fn dequant_gguf_engram_row(dtype: GgmlType, raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    let expected = dtype
        .nbytes(out.len())
        .map_err(|e| format!("dequant_gguf_engram_row: {e}"))?;
    if raw.len() != expected {
        return Err(format!(
            "dequant_gguf_engram_row({dtype:?}): raw len {} != expected {expected} for dim={}",
            raw.len(),
            out.len()
        ));
    }
    match dtype {
        GgmlType::IQ4_NL => dequant_iq4_nl_row(raw, out),
        GgmlType::F8E4M3 => dequant_f8_e4m3_row(raw, out),
        GgmlType::Q8_0 => dequant_q8_0_row(raw, out),
        GgmlType::BF16 => dequant_bf16_row(raw, out),
        GgmlType::F16 => dequant_f16_row(raw, out),
        GgmlType::F32 => dequant_f32_row(raw, out),
        other => {
            return Err(format!(
                "dequant_gguf_engram_row: unsupported dtype {other:?}"
            ));
        }
    }
    Ok(())
}

enum GgufEngramBacking {
    #[cfg(not(miri))]
    Mmap { mmap: MmapFile, is_dax: bool },
    Owned(Vec<u8>),
}

impl GgufEngramBacking {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            #[cfg(not(miri))]
            Self::Mmap { mmap, .. } => mmap.as_bytes(),
            Self::Owned(buf) => buf.as_slice(),
        }
    }

    #[inline]
    fn is_dax(&self) -> bool {
        match self {
            #[cfg(not(miri))]
            Self::Mmap { is_dax, .. } => *is_dax,
            Self::Owned(_) => false,
        }
    }
}

pub struct GgufEngramReader {
    backing: GgufEngramBacking,
    data_offset: usize,
    dim: usize,
    n_rows: u64,
    dtype: GgmlType,
    row_bytes: usize,
}

impl GgufEngramReader {
    fn validate_layout(
        buf_len: usize,
        data_offset: usize,
        dim: usize,
        n_rows: u64,
        dtype: GgmlType,
    ) -> Result<usize, String> {
        if !is_supported_gguf_engram_dtype(dtype) {
            return Err(format!(
                "GgufEngramReader: unsupported engram table dtype {dtype:?}"
            ));
        }
        if dim == 0 || n_rows == 0 {
            return Err(format!(
                "GgufEngramReader: invalid table shape dim={dim} n_rows={n_rows}"
            ));
        }
        let row_bytes = dtype
            .nbytes(dim)
            .map_err(|e| format!("GgufEngramReader: invalid dim={dim} for {dtype:?}: {e}"))?;
        let n_rows_usize = usize::try_from(n_rows)
            .map_err(|_| format!("GgufEngramReader: n_rows {n_rows} overflows usize"))?;
        let table_bytes = n_rows_usize
            .checked_mul(row_bytes)
            .ok_or_else(|| "GgufEngramReader: table byte size overflow".to_string())?;
        let end = data_offset
            .checked_add(table_bytes)
            .ok_or_else(|| "GgufEngramReader: table end offset overflow".to_string())?;
        if end > buf_len {
            return Err(format!(
                "GgufEngramReader: table [{data_offset}..{end}] exceeds buffer len {buf_len}"
            ));
        }
        Ok(row_bytes)
    }

    fn parse_engram_dims(dims: &[u64], ctx: &str) -> Result<(usize, u64), String> {
        if dims.len() < 2 || dims[2..].iter().any(|&d| d != 1) {
            return Err(format!(
                "{ctx}: tensor '{GGUF_ENGRAM_TENSOR_NAME}' expected [dim, n_rows] (optional trailing 1s), got {dims:?}"
            ));
        }
        let dim = usize::try_from(dims[0])
            .map_err(|_| format!("{ctx}: engram dim {} overflows usize", dims[0]))?;
        Ok((dim, dims[1]))
    }

    pub fn open(path: &Path) -> Result<Self, String> {
        let hdr = parse_standalone_gguf_header_file(path)?;
        let t = hdr.tensors.get(GGUF_ENGRAM_TENSOR_NAME).ok_or_else(|| {
            format!(
                "{}: missing tensor '{}'",
                path.display(),
                GGUF_ENGRAM_TENSOR_NAME
            )
        })?;
        let path_str = path.display().to_string();
        let (dim, n_rows) = Self::parse_engram_dims(&t.dims, &path_str)?;
        let data_offset = t.file_offset;
        let dtype = t.ggml_type;

        #[cfg(not(miri))]
        let backing = {
            let is_dax = path_is_fsdax(path);
            let mmap = MmapFile::open(path)
                .map_err(|e| format!("failed mmaping engram GGUF {}: {e}", path.display()))?;
            GgufEngramBacking::Mmap { mmap, is_dax }
        };
        #[cfg(miri)]
        let backing = {
            let bytes = std::fs::read(path)
                .map_err(|e| format!("failed reading engram GGUF {}: {e}", path.display()))?;
            GgufEngramBacking::Owned(bytes)
        };

        let row_bytes = Self::validate_layout(
            backing.as_bytes().len(),
            data_offset,
            dim,
            n_rows,
            dtype,
        )?;
        Ok(Self {
            backing,
            data_offset,
            dim,
            n_rows,
            dtype,
            row_bytes,
        })
    }

    pub fn from_gguf_bytes(bytes: Vec<u8>) -> Result<Self, String> {
        let mem = GgufMemoryModel::from_bytes(bytes)
            .map_err(|e| format!("GgufEngramReader::from_gguf_bytes: {e}"))?;
        let t = mem
            .tensor_info(GGUF_ENGRAM_TENSOR_NAME)
            .ok_or_else(|| format!("memory engram GGUF missing tensor '{GGUF_ENGRAM_TENSOR_NAME}'"))?
            .clone();
        let (dim, n_rows) = Self::parse_engram_dims(&t.dims, "memory engram GGUF")?;
        let data_offset = t.file_offset;
        let dtype = t.ggml_type;
        let raw_vec = mem.into_bytes();
        Self::from_raw_bytes(raw_vec, data_offset, dim, n_rows, dtype)
    }

    pub fn from_raw_bytes(
        bytes: Vec<u8>,
        data_offset: usize,
        dim: usize,
        n_rows: u64,
        dtype: GgmlType,
    ) -> Result<Self, String> {
        let row_bytes = Self::validate_layout(bytes.len(), data_offset, dim, n_rows, dtype)?;
        Ok(Self {
            backing: GgufEngramBacking::Owned(bytes),
            data_offset,
            dim,
            n_rows,
            dtype,
            row_bytes,
        })
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn n_rows(&self) -> u64 {
        self.n_rows
    }

    #[inline]
    pub fn dtype(&self) -> GgmlType {
        self.dtype
    }

    #[inline]
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    #[inline]
    pub fn data_offset(&self) -> usize {
        self.data_offset
    }

    #[inline]
    pub fn is_dax_backed(&self) -> bool {
        self.backing.is_dax()
    }

    #[inline]
    fn row_slice(&self, id: u64) -> Result<&[u8], String> {
        if id >= self.n_rows {
            return Err(format!(
                "GgufEngramReader: row id {id} >= n_rows {}",
                self.n_rows
            ));
        }
        let off = self.data_offset + (id as usize) * self.row_bytes;
        Ok(&self.backing.as_bytes()[off..off + self.row_bytes])
    }

    #[inline]
    fn row_ptr_unchecked(&self, id: u64) -> *const u8 {
        debug_assert!(id < self.n_rows);
        let off = self.data_offset + (id as usize) * self.row_bytes;
        // SAFETY: validate_layout guarantees data_offset + n_rows * row_bytes <= backing.len().
        unsafe { self.backing.as_bytes().as_ptr().add(off) }
    }

    pub fn fetch_raw(&self, row_ids: &[u64], out: &mut [u8]) -> Result<(), String> {
        let expected = row_ids
            .len()
            .checked_mul(self.row_bytes)
            .ok_or_else(|| "GgufEngramReader::fetch_raw byte len overflow".to_string())?;
        if out.len() != expected {
            return Err(format!(
                "GgufEngramReader::fetch_raw out len {} != expected {expected}",
                out.len()
            ));
        }
        let n = row_ids.len();
        let cold = GGUF_ENGRAM_PREFETCH_DIST.min(n);
        for &pf_id in &row_ids[..cold] {
            if pf_id < self.n_rows {
                prefetch_row_bytes(self.row_ptr_unchecked(pf_id), self.row_bytes);
            }
        }
        for i in 0..n {
            if i + GGUF_ENGRAM_PREFETCH_DIST < n {
                let pf_id = row_ids[i + GGUF_ENGRAM_PREFETCH_DIST];
                if pf_id < self.n_rows {
                    prefetch_row_bytes(self.row_ptr_unchecked(pf_id), self.row_bytes);
                }
            }
            let src = self.row_slice(row_ids[i])?;
            let dst = &mut out[i * self.row_bytes..(i + 1) * self.row_bytes];
            dst.copy_from_slice(src);
        }
        Ok(())
    }

    pub fn fetch_dequant_f32(
        &self,
        row_ids: &[u64],
        valid: &[u8],
        out_f32: &mut [f32],
    ) -> Result<(), String> {
        if row_ids.len() != valid.len() {
            return Err(format!(
                "GgufEngramReader::fetch_dequant_f32: row_ids len {} != valid len {}",
                row_ids.len(),
                valid.len()
            ));
        }
        let expected = row_ids
            .len()
            .checked_mul(self.dim)
            .ok_or_else(|| "GgufEngramReader::fetch_dequant_f32 len overflow".to_string())?;
        if out_f32.len() != expected {
            return Err(format!(
                "GgufEngramReader::fetch_dequant_f32: out_f32 len {} != expected {expected}",
                out_f32.len()
            ));
        }
        let n = row_ids.len();
        let cold = GGUF_ENGRAM_PREFETCH_DIST.min(n);
        for k in 0..cold {
            if valid[k] != 0 {
                let pf_id = row_ids[k];
                if pf_id < self.n_rows {
                    prefetch_row_bytes(self.row_ptr_unchecked(pf_id), self.row_bytes);
                }
            }
        }
        for i in 0..n {
            if i + GGUF_ENGRAM_PREFETCH_DIST < n && valid[i + GGUF_ENGRAM_PREFETCH_DIST] != 0 {
                let pf_id = row_ids[i + GGUF_ENGRAM_PREFETCH_DIST];
                if pf_id < self.n_rows {
                    prefetch_row_bytes(self.row_ptr_unchecked(pf_id), self.row_bytes);
                }
            }
            let dst = &mut out_f32[i * self.dim..(i + 1) * self.dim];
            if valid[i] == 0 {
                dst.fill(0.0);
                continue;
            }
            let raw = self.row_slice(row_ids[i])?;
            dequant_gguf_engram_row(self.dtype, raw, dst)?;
        }
        Ok(())
    }

    pub fn fetch_dequant_rows_f32(
        &self,
        row_ids: &[u64],
        out_f32: &mut [f32],
    ) -> Result<(), String> {
        let expected = row_ids
            .len()
            .checked_mul(self.dim)
            .ok_or_else(|| "GgufEngramReader::fetch_dequant_rows_f32 len overflow".to_string())?;
        if out_f32.len() != expected {
            return Err(format!(
                "GgufEngramReader::fetch_dequant_rows_f32: out_f32 len {} != expected {expected}",
                out_f32.len()
            ));
        }
        let n = row_ids.len();
        let cold = GGUF_ENGRAM_PREFETCH_DIST.min(n);
        for &pf_id in &row_ids[..cold] {
            if pf_id < self.n_rows {
                prefetch_row_bytes(self.row_ptr_unchecked(pf_id), self.row_bytes);
            }
        }
        for i in 0..n {
            if i + GGUF_ENGRAM_PREFETCH_DIST < n {
                let pf_id = row_ids[i + GGUF_ENGRAM_PREFETCH_DIST];
                if pf_id < self.n_rows {
                    prefetch_row_bytes(self.row_ptr_unchecked(pf_id), self.row_bytes);
                }
            }
            let raw = self.row_slice(row_ids[i])?;
            let dst = &mut out_f32[i * self.dim..(i + 1) * self.dim];
            dequant_gguf_engram_row(self.dtype, raw, dst)?;
        }
        Ok(())
    }
}
