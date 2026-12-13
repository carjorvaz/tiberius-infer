use ti_format::safetensors::SafetensorsDtype;

use crate::exl3_loader::{Glm53MatrixView, TrellisCodebook};
use crate::exl3_math::{
    apply_fwht128_svh_scalar, apply_lowrank_residual_bf16_scalar, apply_suh_fwht128_scalar,
    decode_codebook_f32, decode_pair_codebook_f32, decode_safetensors_vec_f32, f16_bits_to_f32,
    fwht128_inplace_scalar, read_trellis_pair_state_u20_unchecked_len,
    read_trellis_state_u16_unchecked_len, swizzle_band_count, swizzled_band_slice,
    validate_trellis_matrix_shape, E4M3_TO_F32, E8M0_TO_F32, EXL3_HADAMARD_DIM,
    EXL3_SWIZZLE_TILES_PER_BAND, EXL3_TILE_DIM, FP8_BLOCK128_DIM, INT8_G64_GROUP,
    MXFP8_GROUP_SIZE, TENSOR_CORE_PERM,
};
use crate::quants::silu_f32;

pub const EXL3_CPU_MAX_BATCH: usize = 4;

#[inline]
pub fn has_exl3_avx512() -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        ti_moe::isa::has_cascadelake_vnni()
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        false
    }
}

#[inline]
pub fn exl3_cpu_isa_label() -> &'static str {
    if has_exl3_avx512() {
        "avx512f+bw+dq+vl+vnni+f16c (0 VBMI)"
    } else {
        "scalar-portable"
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx512 {
    use core::arch::x86_64::*;

    use ti_cpu::avx512_sk::dpbusd_epi32;

    use crate::exl3_loader::TrellisCodebook;
    use crate::exl3_math::{
        f16_bits_to_e4m3_rne_sat, f16_bits_to_f32, read_trellis_pair_state_u20_unchecked_len,
        read_trellis_state_u16_unchecked_len, E4M3_TO_F32, E8M0_TO_F32, EXL3_FWHT128_INV_SQRT,
        EXL3_HADAMARD_DIM, EXL3_MCG_MASK, EXL3_MCG_MULT, EXL3_MCG_XOR, EXL3_MUL1_MULT,
        EXL3_PMCGX_MULT2, EXL3_PMUL1X_MULT1, EXL3_PMUL1X_MULT2, EXL3_THREE_INST_ADD,
        EXL3_THREE_INST_MULT, FP8_BLOCK128_DIM, INT8_G64_GROUP, MUL1_E4M3_F32, MUL1_F16_EXACT_F32,
        MUL1_F32, MXFP8_GROUP_SIZE,
    };

    use super::EXL3_CPU_MAX_BATCH;

    #[inline(always)]
    fn extract_col_pair_states(tile_bytes: &[u8], bits: u8, g: usize) -> ([i32; 16], [i32; 16]) {
        let mut q0 = [0i32; 16];
        let mut q1 = [0i32; 16];
        let base = g * 32;
        let mut u = 0usize;
        while u < 4 {
            let b = base + u * 8;
            let dst = u * 4;
            q0[dst] = read_trellis_state_u16_unchecked_len(tile_bytes, bits, b) as i32;
            q0[dst + 1] = read_trellis_state_u16_unchecked_len(tile_bytes, bits, b + 1) as i32;
            q0[dst + 2] = read_trellis_state_u16_unchecked_len(tile_bytes, bits, b + 2) as i32;
            q0[dst + 3] = read_trellis_state_u16_unchecked_len(tile_bytes, bits, b + 3) as i32;
            q1[dst] = read_trellis_state_u16_unchecked_len(tile_bytes, bits, b + 4) as i32;
            q1[dst + 1] = read_trellis_state_u16_unchecked_len(tile_bytes, bits, b + 5) as i32;
            q1[dst + 2] = read_trellis_state_u16_unchecked_len(tile_bytes, bits, b + 6) as i32;
            q1[dst + 3] = read_trellis_state_u16_unchecked_len(tile_bytes, bits, b + 7) as i32;
            u += 1;
        }
        (q0, q1)
    }

    #[inline(always)]
    fn extract_col_pair_u20_states(tile_bytes: &[u8], bits: u8, g: usize) -> [i32; 16] {
        let half_bits = bits * 2;
        let mut w = [0i32; 16];
        let p_base = g * 16;
        let mut u = 0usize;
        while u < 4 {
            let pb = p_base + u * 4;
            let d0 = u * 2;
            let d1 = 8 + d0;
            w[d0] = read_trellis_pair_state_u20_unchecked_len(tile_bytes, half_bits, pb) as i32;
            w[d0 + 1] =
                read_trellis_pair_state_u20_unchecked_len(tile_bytes, half_bits, pb + 1) as i32;
            w[d1] =
                read_trellis_pair_state_u20_unchecked_len(tile_bytes, half_bits, pb + 2) as i32;
            w[d1 + 1] =
                read_trellis_pair_state_u20_unchecked_len(tile_bytes, half_bits, pb + 3) as i32;
            u += 1;
        }
        w
    }

    const X_PERM_IDX: [i32; 16] = [0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15];
    const PAIR_INTERLEAVE_LO: [i32; 16] =
        [0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23];
    const PAIR_INTERLEAVE_HI: [i32; 16] =
        [8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31];
    const FWHT_PERM_1: [i32; 16] = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14];
    const FWHT_PERM_2: [i32; 16] = [2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13];
    const FWHT_PERM_4: [i32; 16] = [4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11];
    const FWHT_PERM_8: [i32; 16] = [8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7];

    const FWHT_SIGN_1: [u32; 16] = [
        0, 0x8000_0000, 0, 0x8000_0000, 0, 0x8000_0000, 0, 0x8000_0000, 0, 0x8000_0000, 0,
        0x8000_0000, 0, 0x8000_0000, 0, 0x8000_0000,
    ];
    const FWHT_SIGN_2: [u32; 16] = [
        0, 0, 0x8000_0000, 0x8000_0000, 0, 0, 0x8000_0000, 0x8000_0000, 0, 0, 0x8000_0000,
        0x8000_0000, 0, 0, 0x8000_0000, 0x8000_0000,
    ];
    const FWHT_SIGN_4: [u32; 16] = [
        0, 0, 0, 0, 0x8000_0000, 0x8000_0000, 0x8000_0000, 0x8000_0000, 0, 0, 0, 0, 0x8000_0000,
        0x8000_0000, 0x8000_0000, 0x8000_0000,
    ];
    const FWHT_SIGN_8: [u32; 16] = [
        0, 0, 0, 0, 0, 0, 0, 0, 0x8000_0000, 0x8000_0000, 0x8000_0000, 0x8000_0000, 0x8000_0000,
        0x8000_0000, 0x8000_0000, 0x8000_0000,
    ];

    struct CodebookConsts {
        v_zero: __m512i,
        v_ones: __m512i,
        v_lo16: __m512i,
        v_hi16: __m512i,
        v_mul1_mult: __m512i,
        v_pmul1x_m1: __m512i,
        v_pmul1x_m2: __m512i,
        v_mcg_mult: __m512i,
        v_pmcgx_m2: __m512i,
        v_3inst_mult: __m512i,
        v_3inst_add: __m512i,
        v_mcg_mask: __m512i,
        v_mcg_xor: __m512i,
        v_pair_lo: __m512i,
        v_pair_hi: __m512i,
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    // SAFETY: Caller must guarantee Cascade Lake AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support.
    unsafe fn load_codebook_consts() -> CodebookConsts {
        // SAFETY: Static 16-element index arrays cover 64 bytes each.
        let (v_pair_lo, v_pair_hi) = unsafe {
            (
                _mm512_loadu_si512(PAIR_INTERLEAVE_LO.as_ptr() as *const __m512i),
                _mm512_loadu_si512(PAIR_INTERLEAVE_HI.as_ptr() as *const __m512i),
            )
        };
        CodebookConsts {
            v_zero: _mm512_setzero_si512(),
            v_ones: _mm512_set1_epi32(0x0101_0101),
            v_lo16: _mm512_set1_epi32(0x0000_ffff),
            v_hi16: _mm512_set1_epi32(0xffff_0000u32 as i32),
            v_mul1_mult: _mm512_set1_epi32(EXL3_MUL1_MULT as i32),
            v_pmul1x_m1: _mm512_set1_epi32(EXL3_PMUL1X_MULT1 as i32),
            v_pmul1x_m2: _mm512_set1_epi32(EXL3_PMUL1X_MULT2 as i32),
            v_mcg_mult: _mm512_set1_epi32(EXL3_MCG_MULT as i32),
            v_pmcgx_m2: _mm512_set1_epi32(EXL3_PMCGX_MULT2 as i32),
            v_3inst_mult: _mm512_set1_epi32(EXL3_THREE_INST_MULT as i32),
            v_3inst_add: _mm512_set1_epi32(EXL3_THREE_INST_ADD as i32),
            v_mcg_mask: _mm512_set1_epi32(EXL3_MCG_MASK as i32),
            v_mcg_xor: _mm512_set1_epi32(EXL3_MCG_XOR as i32),
            v_pair_lo,
            v_pair_hi,
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F/F16C support.
    unsafe fn round_f16_vec_to_e4m3_f32(vh: __m256i) -> __m512 {
        let mut h_arr = [0u16; 16];
        let mut f_arr = [0.0f32; 16];
        // SAFETY: h_arr is 32 bytes (16 u16) and f_arr is 64 bytes (16 f32).
        unsafe {
            _mm256_storeu_si256(h_arr.as_mut_ptr() as *mut __m256i, vh);
            for i in 0..16 {
                f_arr[i] = E4M3_TO_F32[f16_bits_to_e4m3_rne_sat(h_arr[i]) as usize];
            }
            _mm512_loadu_ps(f_arr.as_ptr())
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support and all lanes of vq are in 0..=65535.
    unsafe fn decode_16_weights(
        codebook: TrellisCodebook,
        vq: __m512i,
        c: &CodebookConsts,
    ) -> __m512 {
        match codebook {
            TrellisCodebook::Mul1E4m3 => {
                let vh = _mm512_mullo_epi32(vq, c.v_mul1_mult);
                // SAFETY: Caller guarantees avx512f+avx512vnni support; vt lanes are byte sums in 0..=1020 < 1024.
                unsafe {
                    let vt = dpbusd_epi32(c.v_zero, vh, c.v_ones);
                    let gathered =
                        _mm512_i32gather_epi32::<4>(vt, MUL1_E4M3_F32.as_ptr() as *const i32);
                    _mm512_castsi512_ps(gathered)
                }
            }
            TrellisCodebook::Mul1F16 => {
                let vh = _mm512_mullo_epi32(vq, c.v_mul1_mult);
                // SAFETY: Caller guarantees avx512f+avx512vnni support; vt lanes are byte sums in 0..=1020 < 1024.
                unsafe {
                    let vt = dpbusd_epi32(c.v_zero, vh, c.v_ones);
                    let gathered =
                        _mm512_i32gather_epi32::<4>(vt, MUL1_F32.as_ptr() as *const i32);
                    _mm512_castsi512_ps(gathered)
                }
            }
            TrellisCodebook::Mul1F16Exact => {
                let vh = _mm512_mullo_epi32(vq, c.v_mul1_mult);
                // SAFETY: Caller guarantees avx512f+avx512vnni support; vt lanes are byte sums in 0..=1020 < 1024.
                unsafe {
                    let vt = dpbusd_epi32(c.v_zero, vh, c.v_ones);
                    let gathered = _mm512_i32gather_epi32::<4>(
                        vt,
                        MUL1_F16_EXACT_F32.as_ptr() as *const i32,
                    );
                    _mm512_castsi512_ps(gathered)
                }
            }
            TrellisCodebook::Mcg => {
                let vx = _mm512_mullo_epi32(vq, c.v_mcg_mult);
                let vb = _mm512_xor_si512(_mm512_and_si512(vx, c.v_mcg_mask), c.v_mcg_xor);
                let lo_f = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(vb));
                let hi_f = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(vb)));
                let sum = _mm512_add_ps(lo_f, hi_f);
                _mm512_cvtph_ps(_mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(sum))
            }
            TrellisCodebook::McgE4m3 => {
                let vx = _mm512_mullo_epi32(vq, c.v_mcg_mult);
                let vb = _mm512_xor_si512(_mm512_and_si512(vx, c.v_mcg_mask), c.v_mcg_xor);
                let lo_f = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(vb));
                let hi_f = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(vb)));
                let sum = _mm512_add_ps(lo_f, hi_f);
                let vh = _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(sum);
                // SAFETY: Caller guarantees AVX-512F+F16C support.
                unsafe { round_f16_vec_to_e4m3_f32(vh) }
            }
            TrellisCodebook::ThreeInst => {
                let vx =
                    _mm512_add_epi32(_mm512_mullo_epi32(vq, c.v_3inst_mult), c.v_3inst_add);
                let vb = _mm512_xor_si512(_mm512_and_si512(vx, c.v_mcg_mask), c.v_mcg_xor);
                let lo_f = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(vb));
                let hi_f = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(vb)));
                let sum = _mm512_add_ps(lo_f, hi_f);
                _mm512_cvtph_ps(_mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(sum))
            }
            TrellisCodebook::Pmul1x
            | TrellisCodebook::Pmul1xF16
            | TrellisCodebook::PmcgX
            | TrellisCodebook::PmcgXF16 => _mm512_setzero_ps(),
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support and valid tile len for bits.
    unsafe fn decode_col_pair_weights(
        tile: &[u8],
        bits: u8,
        codebook: TrellisCodebook,
        g: usize,
        c: &CodebookConsts,
    ) -> (__m512, __m512) {
        if !codebook.is_pair() {
            let (q0, q1) = extract_col_pair_states(tile, bits, g);
            // SAFETY: q0/q1 are 16-element arrays of u16 values zero-extended to i32.
            return unsafe {
                let vq0 = _mm512_loadu_si512(q0.as_ptr() as *const __m512i);
                let vq1 = _mm512_loadu_si512(q1.as_ptr() as *const __m512i);
                (
                    decode_16_weights(codebook, vq0, c),
                    decode_16_weights(codebook, vq1, c),
                )
            };
        }
        let ws = extract_col_pair_u20_states(tile, bits, g);
        // SAFETY: ws is a 16-element array of 20-bit pair states in i32 lanes.
        let vw = unsafe { _mm512_loadu_si512(ws.as_ptr() as *const __m512i) };
        match codebook {
            TrellisCodebook::Pmul1x | TrellisCodebook::Pmul1xF16 => {
                let vx1 = _mm512_mullo_epi32(vw, c.v_pmul1x_m1);
                let vx2 = _mm512_mullo_epi32(vw, c.v_pmul1x_m2);
                let mix0 =
                    _mm512_or_si512(_mm512_and_si512(vx1, c.v_lo16), _mm512_and_si512(vx2, c.v_hi16));
                let mix1 =
                    _mm512_or_si512(_mm512_and_si512(vx2, c.v_lo16), _mm512_and_si512(vx1, c.v_hi16));
                let lut_ptr = if codebook == TrellisCodebook::Pmul1x {
                    MUL1_E4M3_F32.as_ptr() as *const i32
                } else {
                    MUL1_F16_EXACT_F32.as_ptr() as *const i32
                };
                // SAFETY: Caller guarantees avx512f+avx512vnni support; s0/s1 byte sums are in 0..=1020 < 1024.
                let (v0, v1) = unsafe {
                    let s0 = dpbusd_epi32(c.v_zero, mix0, c.v_ones);
                    let s1 = dpbusd_epi32(c.v_zero, mix1, c.v_ones);
                    (
                        _mm512_castsi512_ps(_mm512_i32gather_epi32::<4>(s0, lut_ptr)),
                        _mm512_castsi512_ps(_mm512_i32gather_epi32::<4>(s1, lut_ptr)),
                    )
                };
                (
                    _mm512_permutex2var_ps(v0, c.v_pair_lo, v1),
                    _mm512_permutex2var_ps(v0, c.v_pair_hi, v1),
                )
            }
            TrellisCodebook::PmcgX | TrellisCodebook::PmcgXF16 => {
                let x1 = _mm512_xor_si512(
                    _mm512_and_si512(_mm512_mullo_epi32(vw, c.v_mcg_mult), c.v_mcg_mask),
                    c.v_mcg_xor,
                );
                let x2 = _mm512_xor_si512(
                    _mm512_and_si512(_mm512_mullo_epi32(vw, c.v_pmcgx_m2), c.v_mcg_mask),
                    c.v_mcg_xor,
                );
                let x1_lo = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(x1));
                let x1_hi = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(x1)));
                let x2_lo = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(x2));
                let x2_hi = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(x2)));
                let h0 = _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm512_add_ps(x1_lo, x2_hi));
                let h1 = _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm512_add_ps(x1_hi, x2_lo));
                let (v0, v1) = if codebook == TrellisCodebook::PmcgX {
                    // SAFETY: Caller guarantees AVX-512F+F16C support.
                    unsafe { (round_f16_vec_to_e4m3_f32(h0), round_f16_vec_to_e4m3_f32(h1)) }
                } else {
                    (_mm512_cvtph_ps(h0), _mm512_cvtph_ps(h1))
                };
                (
                    _mm512_permutex2var_ps(v0, c.v_pair_lo, v1),
                    _mm512_permutex2var_ps(v0, c.v_pair_hi, v1),
                )
            }
            _ => (_mm512_setzero_ps(), _mm512_setzero_ps()),
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    // SAFETY: Caller guarantees Cascade Lake AVX-512 support and x.len() is a positive multiple of 128.
    pub unsafe fn fwht128_inplace_avx512(x: &mut [f32]) {
        // SAFETY: Static 16-element index/sign arrays cover 64 bytes each.
        let (p1, p2, p4, p8, s1, s2, s4, s8) = unsafe {
            (
                _mm512_loadu_si512(FWHT_PERM_1.as_ptr() as *const __m512i),
                _mm512_loadu_si512(FWHT_PERM_2.as_ptr() as *const __m512i),
                _mm512_loadu_si512(FWHT_PERM_4.as_ptr() as *const __m512i),
                _mm512_loadu_si512(FWHT_PERM_8.as_ptr() as *const __m512i),
                _mm512_castsi512_ps(_mm512_loadu_si512(FWHT_SIGN_1.as_ptr() as *const __m512i)),
                _mm512_castsi512_ps(_mm512_loadu_si512(FWHT_SIGN_2.as_ptr() as *const __m512i)),
                _mm512_castsi512_ps(_mm512_loadu_si512(FWHT_SIGN_4.as_ptr() as *const __m512i)),
                _mm512_castsi512_ps(_mm512_loadu_si512(FWHT_SIGN_8.as_ptr() as *const __m512i)),
            )
        };
        let v_inv = _mm512_set1_ps(EXL3_FWHT128_INV_SQRT);
        let n_blocks = x.len() / EXL3_HADAMARD_DIM;
        let base_ptr = x.as_mut_ptr();
        for blk in 0..n_blocks {
            // SAFETY: blk < x.len() / 128 guarantees all 8 * 16 = 128 floats are in bounds.
            unsafe {
                let ptr = base_ptr.add(blk * EXL3_HADAMARD_DIM);
                let mut regs = [
                    _mm512_loadu_ps(ptr),
                    _mm512_loadu_ps(ptr.add(16)),
                    _mm512_loadu_ps(ptr.add(32)),
                    _mm512_loadu_ps(ptr.add(48)),
                    _mm512_loadu_ps(ptr.add(64)),
                    _mm512_loadu_ps(ptr.add(80)),
                    _mm512_loadu_ps(ptr.add(96)),
                    _mm512_loadu_ps(ptr.add(112)),
                ];
                for v in regs.iter_mut() {
                    let t1 = _mm512_permutexvar_ps(p1, *v);
                    *v = _mm512_add_ps(t1, _mm512_xor_ps(*v, s1));
                    let t2 = _mm512_permutexvar_ps(p2, *v);
                    *v = _mm512_add_ps(t2, _mm512_xor_ps(*v, s2));
                    let t4 = _mm512_permutexvar_ps(p4, *v);
                    *v = _mm512_add_ps(t4, _mm512_xor_ps(*v, s4));
                    let t8 = _mm512_permutexvar_ps(p8, *v);
                    *v = _mm512_add_ps(t8, _mm512_xor_ps(*v, s8));
                }
                for pair in [0usize, 2, 4, 6] {
                    let a = regs[pair];
                    let b = regs[pair + 1];
                    regs[pair] = _mm512_add_ps(a, b);
                    regs[pair + 1] = _mm512_sub_ps(a, b);
                }
                for pair in [0usize, 1, 4, 5] {
                    let a = regs[pair];
                    let b = regs[pair + 2];
                    regs[pair] = _mm512_add_ps(a, b);
                    regs[pair + 2] = _mm512_sub_ps(a, b);
                }
                for pair in [0usize, 1, 2, 3] {
                    let a = regs[pair];
                    let b = regs[pair + 4];
                    regs[pair] = _mm512_mul_ps(_mm512_add_ps(a, b), v_inv);
                    regs[pair + 4] = _mm512_mul_ps(_mm512_sub_ps(a, b), v_inv);
                }
                _mm512_storeu_ps(ptr, regs[0]);
                _mm512_storeu_ps(ptr.add(16), regs[1]);
                _mm512_storeu_ps(ptr.add(32), regs[2]);
                _mm512_storeu_ps(ptr.add(48), regs[3]);
                _mm512_storeu_ps(ptr.add(64), regs[4]);
                _mm512_storeu_ps(ptr.add(80), regs[5]);
                _mm512_storeu_ps(ptr.add(96), regs[6]);
                _mm512_storeu_ps(ptr.add(112), regs[7]);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    // SAFETY: Caller guarantees AVX-512 support, validated trellis/x/out shapes, and 1 <= x_batch.len() <= EXL3_CPU_MAX_BATCH.
    pub unsafe fn trellis_matmul_raw_avx512(
        trellis: &[u8],
        k_tiles: usize,
        n_tiles: usize,
        tile_bytes: usize,
        bits: u8,
        codebook: TrellisCodebook,
        x_batch: &[&[f32]],
        out_batch: &mut [&mut [f32]],
    ) {
        let m_batch = x_batch.len();
        // SAFETY: Caller guarantees Cascade Lake AVX-512 support and X_PERM_IDX has 16 i32 lanes.
        let (c, v_xperm) = unsafe {
            (
                load_codebook_consts(),
                _mm512_loadu_si512(X_PERM_IDX.as_ptr() as *const __m512i),
            )
        };
        for out in out_batch.iter_mut() {
            out.fill(0.0);
        }
        let mut vx = [_mm512_setzero_ps(); EXL3_CPU_MAX_BATCH];
        for kt in 0..k_tiles {
            let k_off = kt * 16;
            for m in 0..m_batch {
                // SAFETY: Caller validated x_batch[m].len() == k_tiles * 16 so k_off..k_off+16 is in bounds.
                let raw_x = unsafe { _mm512_loadu_ps(x_batch[m].as_ptr().add(k_off)) };
                vx[m] = _mm512_permutexvar_ps(v_xperm, raw_x);
            }
            for nt in 0..n_tiles {
                let tile_off = (kt * n_tiles + nt) * tile_bytes;
                let tile = &trellis[tile_off..tile_off + tile_bytes];
                let n_off = nt * 16;
                for g in 0..8 {
                    // SAFETY: Caller validated AVX-512 support and tile len for bits.
                    let (w0, w1) = unsafe { decode_col_pair_weights(tile, bits, codebook, g, &c) };
                    for m in 0..m_batch {
                        out_batch[m][n_off + g] += _mm512_reduce_add_ps(_mm512_mul_ps(w0, vx[m]));
                        out_batch[m][n_off + g + 8] +=
                            _mm512_reduce_add_ps(_mm512_mul_ps(w1, vx[m]));
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    // SAFETY: Caller guarantees AVX-512 support, validated band_bytes shape (k_tiles * band_nt * tile_bytes), and 1 <= x_batch.len() <= EXL3_CPU_MAX_BATCH.
    pub unsafe fn trellis_band_matmul_swizzled_avx512(
        band_bytes: &[u8],
        k_tiles: usize,
        band_nt: usize,
        tile_bytes: usize,
        bits: u8,
        codebook: TrellisCodebook,
        x_batch: &[&[f32]],
        out_band_batch: &mut [&mut [f32]],
    ) {
        let m_batch = x_batch.len();
        // SAFETY: Caller guarantees Cascade Lake AVX-512 support and X_PERM_IDX has 16 i32 lanes.
        let (c, v_xperm) = unsafe {
            (
                load_codebook_consts(),
                _mm512_loadu_si512(X_PERM_IDX.as_ptr() as *const __m512i),
            )
        };
        let mut acc = [[_mm512_setzero_ps(); 64]; EXL3_CPU_MAX_BATCH];
        let mut vx = [_mm512_setzero_ps(); EXL3_CPU_MAX_BATCH];
        for kt in 0..k_tiles {
            let k_off = kt * 16;
            for m in 0..m_batch {
                // SAFETY: Caller validated x_batch[m].len() == k_tiles * 16 so k_off..k_off+16 is in bounds.
                let raw_x = unsafe { _mm512_loadu_ps(x_batch[m].as_ptr().add(k_off)) };
                vx[m] = _mm512_permutexvar_ps(v_xperm, raw_x);
            }
            for sub in 0..band_nt {
                let tile_off = (kt * band_nt + sub) * tile_bytes;
                let tile = &band_bytes[tile_off..tile_off + tile_bytes];
                let col_base = sub * 16;
                for g in 0..8 {
                    // SAFETY: Caller validated AVX-512 support and tile len for bits.
                    let (w0, w1) = unsafe { decode_col_pair_weights(tile, bits, codebook, g, &c) };
                    for m in 0..m_batch {
                        acc[m][col_base + g] = _mm512_fmadd_ps(w0, vx[m], acc[m][col_base + g]);
                        acc[m][col_base + g + 8] =
                            _mm512_fmadd_ps(w1, vx[m], acc[m][col_base + g + 8]);
                    }
                }
            }
        }
        let n_cols = band_nt * 16;
        for m in 0..m_batch {
            for col in 0..n_cols {
                out_band_batch[m][col] = _mm512_reduce_add_ps(acc[m][col]);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    // SAFETY: Caller guarantees AVX-512 support and validated Int8G64 matrix dimensions.
    pub unsafe fn int8_g64_matvec_avx512(
        qweight: &[i8],
        scales_f16: &[u16],
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) {
        let groups = cols / INT8_G64_GROUP;
        let x_ptr = x.as_ptr();
        for r in 0..rows {
            let row_q = qweight.as_ptr();
            let row_q_off = r * cols;
            let scale_off = r * groups;
            let mut row_acc = 0.0f32;
            for g in 0..groups {
                let s = f16_bits_to_f32(scales_f16[scale_off + g]);
                let c_off = g * INT8_G64_GROUP;
                // SAFETY: r < rows and g < cols / 64 guarantee all 64 i8 weights and 64 f32 inputs are in bounds.
                let group_sum = unsafe {
                    let qp = row_q.add(row_q_off + c_off);
                    let xp = x_ptr.add(c_off);
                    let w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                        qp as *const __m128i,
                    )));
                    let w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                        qp.add(16) as *const __m128i,
                    )));
                    let w2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                        qp.add(32) as *const __m128i,
                    )));
                    let w3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                        qp.add(48) as *const __m128i,
                    )));
                    let p0 = _mm512_mul_ps(w0, _mm512_loadu_ps(xp));
                    let p1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp.add(16)), p0);
                    let p2 = _mm512_fmadd_ps(w2, _mm512_loadu_ps(xp.add(32)), p1);
                    let p3 = _mm512_fmadd_ps(w3, _mm512_loadu_ps(xp.add(48)), p2);
                    _mm512_reduce_add_ps(p3)
                };
                row_acc += group_sum * s;
            }
            out[r] = row_acc;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    // SAFETY: Caller guarantees AVX-512 support and validated Fp8E4m3Block128 dimensions.
    pub unsafe fn fp8_e4m3_block128_matvec_avx512(
        qweight: &[u8],
        scale_inv: &[f32],
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) {
        let scale_cols = cols.div_ceil(FP8_BLOCK128_DIM);
        let lut_ptr = E4M3_TO_F32.as_ptr() as *const i32;
        let q_base = qweight.as_ptr();
        let x_ptr = x.as_ptr();
        for r in 0..rows {
            let br = r / FP8_BLOCK128_DIM;
            let s_row = br * scale_cols;
            let row_off = r * cols;
            let mut row_acc = 0.0f32;
            for bc in 0..scale_cols {
                let s = scale_inv[s_row + bc];
                let c0 = bc * FP8_BLOCK128_DIM;
                let c1 = (c0 + FP8_BLOCK128_DIM).min(cols);
                let mut c = c0;
                let mut v_acc = _mm512_setzero_ps();
                while c + 16 <= c1 {
                    // SAFETY: c + 16 <= cols guarantees 16 u8 weights and 16 f32 inputs are in bounds; u8 idx < 256.
                    unsafe {
                        let idx = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                            q_base.add(row_off + c) as *const __m128i,
                        ));
                        let w = _mm512_castsi512_ps(_mm512_i32gather_epi32::<4>(idx, lut_ptr));
                        let xv = _mm512_loadu_ps(x_ptr.add(c));
                        v_acc = _mm512_fmadd_ps(w, xv, v_acc);
                    }
                    c += 16;
                }
                let mut blk_sum = _mm512_reduce_add_ps(v_acc);
                while c < c1 {
                    blk_sum += E4M3_TO_F32[qweight[row_off + c] as usize] * x[c];
                    c += 1;
                }
                row_acc += blk_sum * s;
            }
            out[r] = row_acc;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    // SAFETY: Caller guarantees AVX-512 support and validated MxFp8 dimensions (cols % 32 == 0).
    pub unsafe fn mxfp8_matvec_avx512(
        qweight: &[u8],
        e8m0: &[u8],
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) {
        let groups = cols / MXFP8_GROUP_SIZE;
        let lut_ptr = E4M3_TO_F32.as_ptr() as *const i32;
        let q_base = qweight.as_ptr();
        let x_ptr = x.as_ptr();
        for r in 0..rows {
            let row_off = r * cols;
            let s_row = r * groups;
            let mut row_acc = 0.0f32;
            for g in 0..groups {
                let s = E8M0_TO_F32[e8m0[s_row + g] as usize];
                let c_off = g * MXFP8_GROUP_SIZE;
                // SAFETY: r < rows and g < cols / 32 guarantee 32 u8 weights and 32 f32 inputs are in bounds.
                let grp_sum = unsafe {
                    let qp = q_base.add(row_off + c_off);
                    let xp = x_ptr.add(c_off);
                    let i0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(qp as *const __m128i));
                    let i1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(qp.add(16) as *const __m128i));
                    let w0 = _mm512_castsi512_ps(_mm512_i32gather_epi32::<4>(i0, lut_ptr));
                    let w1 = _mm512_castsi512_ps(_mm512_i32gather_epi32::<4>(i1, lut_ptr));
                    let p0 = _mm512_mul_ps(w0, _mm512_loadu_ps(xp));
                    let p1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp.add(16)), p0);
                    _mm512_reduce_add_ps(p1)
                };
                row_acc += grp_sum * s;
            }
            out[r] = row_acc;
        }
    }
}

pub fn fwht128_inplace(x: &mut [f32]) -> Result<(), String> {
    if x.is_empty() || x.len() % EXL3_HADAMARD_DIM != 0 {
        return Err(format!(
            "fwht128_inplace len {} must be positive multiple of {EXL3_HADAMARD_DIM}",
            x.len()
        ));
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_exl3_avx512() {
        // SAFETY: has_exl3_avx512 verified Cascade Lake AVX-512 support and x.len() % 128 == 0 above.
        unsafe { avx512::fwht128_inplace_avx512(x) };
        return Ok(());
    }
    fwht128_inplace_scalar(x)
}

pub fn apply_suh_fwht128(x: &[f32], suh: &[f32], out: &mut [f32]) -> Result<(), String> {
    if x.len() != suh.len() || x.len() != out.len() {
        return Err(format!(
            "apply_suh_fwht128 len mismatch x={} suh={} out={}",
            x.len(),
            suh.len(),
            out.len()
        ));
    }
    for i in 0..x.len() {
        out[i] = x[i] * suh[i];
    }
    fwht128_inplace(out)
}

pub fn apply_fwht128_svh(z: &[f32], svh: &[f32], out: &mut [f32]) -> Result<(), String> {
    if z.len() != svh.len() || z.len() != out.len() {
        return Err(format!(
            "apply_fwht128_svh len mismatch z={} svh={} out={}",
            z.len(),
            svh.len(),
            out.len()
        ));
    }
    out.copy_from_slice(z);
    fwht128_inplace(out)?;
    for i in 0..out.len() {
        out[i] *= svh[i];
    }
    Ok(())
}

fn validate_batch_io(
    k: usize,
    n: usize,
    x_batch: &[&[f32]],
    out_batch: &[&mut [f32]],
) -> Result<(), String> {
    if x_batch.is_empty() {
        return Err("EXL3 matmul batch must be non-empty".to_string());
    }
    if x_batch.len() != out_batch.len() {
        return Err(format!(
            "EXL3 matmul batch len mismatch x={} out={}",
            x_batch.len(),
            out_batch.len()
        ));
    }
    for (i, (&x, out)) in x_batch.iter().zip(out_batch.iter()).enumerate() {
        if x.len() != k || out.len() != n {
            return Err(format!(
                "EXL3 matmul batch[{i}] shape mismatch x={} (exp {k}) out={} (exp {n})",
                x.len(),
                out.len()
            ));
        }
    }
    Ok(())
}

pub fn exl3_trellis_matmul_raw_scalar(
    trellis: &[u8],
    k: usize,
    n: usize,
    bits: u8,
    codebook: TrellisCodebook,
    x_batch: &[&[f32]],
    out_batch: &mut [&mut [f32]],
) -> Result<(), String> {
    let (k_tiles, n_tiles, tile_bytes) = validate_trellis_matrix_shape(trellis.len(), k, n, bits)?;
    validate_batch_io(k, n, x_batch, out_batch)?;
    for out in out_batch.iter_mut() {
        out.fill(0.0);
    }
    let m_batch = x_batch.len();
    for kt in 0..k_tiles {
        let k_off = kt * EXL3_TILE_DIM;
        for nt in 0..n_tiles {
            let n_off = nt * EXL3_TILE_DIM;
            let tile_off = (kt * n_tiles + nt) * tile_bytes;
            let tile = &trellis[tile_off..tile_off + tile_bytes];
            if codebook.is_pair() {
                let half_bits = bits * 2;
                for p in 0..128 {
                    let w_state = read_trellis_pair_state_u20_unchecked_len(tile, half_bits, p);
                    let [w0, w1] = decode_pair_codebook_f32(codebook, w_state);
                    let pos0 = TENSOR_CORE_PERM[2 * p] as usize;
                    let pos1 = TENSOR_CORE_PERM[2 * p + 1] as usize;
                    let r0 = pos0 >> 4;
                    let c0 = pos0 & 15;
                    let r1 = pos1 >> 4;
                    let c1 = pos1 & 15;
                    for m in 0..m_batch {
                        out_batch[m][n_off + c0] += w0 * x_batch[m][k_off + r0];
                        out_batch[m][n_off + c1] += w1 * x_batch[m][k_off + r1];
                    }
                }
            } else {
                for idx in 0..256 {
                    let q = read_trellis_state_u16_unchecked_len(tile, bits, idx);
                    let w = decode_codebook_f32(codebook, q);
                    let pos = TENSOR_CORE_PERM[idx] as usize;
                    let r = pos >> 4;
                    let c = pos & 15;
                    for m in 0..m_batch {
                        out_batch[m][n_off + c] += w * x_batch[m][k_off + r];
                    }
                }
            }
        }
    }
    Ok(())
}

pub fn exl3_trellis_matvec_raw_scalar(
    trellis: &[u8],
    k: usize,
    n: usize,
    bits: u8,
    codebook: TrellisCodebook,
    x_rot: &[f32],
    out_z: &mut [f32],
) -> Result<(), String> {
    let xs = [x_rot];
    let mut outs = [out_z];
    exl3_trellis_matmul_raw_scalar(trellis, k, n, bits, codebook, &xs, &mut outs)
}

pub fn exl3_trellis_matmul_raw(
    trellis: &[u8],
    k: usize,
    n: usize,
    bits: u8,
    codebook: TrellisCodebook,
    x_batch: &[&[f32]],
    out_batch: &mut [&mut [f32]],
) -> Result<(), String> {
    let (k_tiles, n_tiles, tile_bytes) = validate_trellis_matrix_shape(trellis.len(), k, n, bits)?;
    validate_batch_io(k, n, x_batch, out_batch)?;
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_exl3_avx512() {
        let mut start = 0usize;
        while start < x_batch.len() {
            let end = (start + EXL3_CPU_MAX_BATCH).min(x_batch.len());
            // SAFETY: has_exl3_avx512 verified AVX-512 support; shapes and batch <= 4 validated above.
            unsafe {
                avx512::trellis_matmul_raw_avx512(
                    trellis,
                    k_tiles,
                    n_tiles,
                    tile_bytes,
                    bits,
                    codebook,
                    &x_batch[start..end],
                    &mut out_batch[start..end],
                );
            }
            start = end;
        }
        return Ok(());
    }
    let _ = (k_tiles, n_tiles, tile_bytes);
    exl3_trellis_matmul_raw_scalar(trellis, k, n, bits, codebook, x_batch, out_batch)
}

pub fn exl3_trellis_matvec_raw(
    trellis: &[u8],
    k: usize,
    n: usize,
    bits: u8,
    codebook: TrellisCodebook,
    x_rot: &[f32],
    out_z: &mut [f32],
) -> Result<(), String> {
    let xs = [x_rot];
    let mut outs = [out_z];
    exl3_trellis_matmul_raw(trellis, k, n, bits, codebook, &xs, &mut outs)
}

fn eval_swizzled_band_scalar(
    band_bytes: &[u8],
    k_tiles: usize,
    band_nt: usize,
    tile_bytes: usize,
    bits: u8,
    codebook: TrellisCodebook,
    x_batch: &[&[f32]],
    out_band_batch: &mut [&mut [f32]],
) {
    let m_batch = x_batch.len();
    for out in out_band_batch.iter_mut() {
        out.fill(0.0);
    }
    for kt in 0..k_tiles {
        let k_off = kt * EXL3_TILE_DIM;
        for sub in 0..band_nt {
            let n_off = sub * EXL3_TILE_DIM;
            let tile_off = (kt * band_nt + sub) * tile_bytes;
            let tile = &band_bytes[tile_off..tile_off + tile_bytes];
            if codebook.is_pair() {
                let half_bits = bits * 2;
                for p in 0..128 {
                    let w_state = read_trellis_pair_state_u20_unchecked_len(tile, half_bits, p);
                    let [w0, w1] = decode_pair_codebook_f32(codebook, w_state);
                    let pos0 = TENSOR_CORE_PERM[2 * p] as usize;
                    let pos1 = TENSOR_CORE_PERM[2 * p + 1] as usize;
                    let r0 = pos0 >> 4;
                    let c0 = pos0 & 15;
                    let r1 = pos1 >> 4;
                    let c1 = pos1 & 15;
                    for m in 0..m_batch {
                        out_band_batch[m][n_off + c0] += w0 * x_batch[m][k_off + r0];
                        out_band_batch[m][n_off + c1] += w1 * x_batch[m][k_off + r1];
                    }
                }
            } else {
                for idx in 0..256 {
                    let q = read_trellis_state_u16_unchecked_len(tile, bits, idx);
                    let w = decode_codebook_f32(codebook, q);
                    let pos = TENSOR_CORE_PERM[idx] as usize;
                    let r = pos >> 4;
                    let c = pos & 15;
                    for m in 0..m_batch {
                        out_band_batch[m][n_off + c] += w * x_batch[m][k_off + r];
                    }
                }
            }
        }
    }
}

pub fn exl3_trellis_matmul_swizzled_scalar(
    swizzled: &[u8],
    k: usize,
    n: usize,
    bits: u8,
    codebook: TrellisCodebook,
    x_batch: &[&[f32]],
    out_batch: &mut [&mut [f32]],
) -> Result<(), String> {
    let (k_tiles, n_tiles, tile_bytes) =
        validate_trellis_matrix_shape(swizzled.len(), k, n, bits)?;
    validate_batch_io(k, n, x_batch, out_batch)?;
    let n_bands = swizzle_band_count(n_tiles);
    let m_batch = x_batch.len();
    let mut band_bufs = vec![vec![0.0f32; EXL3_SWIZZLE_TILES_PER_BAND * EXL3_TILE_DIM]; m_batch];
    for band in 0..n_bands {
        let (band_bytes, band_nt) =
            swizzled_band_slice(swizzled, k_tiles, n_tiles, tile_bytes, band)?;
        let out_start = band * EXL3_SWIZZLE_TILES_PER_BAND * EXL3_TILE_DIM;
        let out_len = band_nt * EXL3_TILE_DIM;
        {
            let mut slice_refs: Vec<&mut [f32]> = band_bufs
                .iter_mut()
                .map(|b| &mut b[..out_len])
                .collect();
            eval_swizzled_band_scalar(
                band_bytes,
                k_tiles,
                band_nt,
                tile_bytes,
                bits,
                codebook,
                x_batch,
                &mut slice_refs,
            );
        }
        for m in 0..m_batch {
            out_batch[m][out_start..out_start + out_len]
                .copy_from_slice(&band_bufs[m][..out_len]);
        }
    }
    Ok(())
}

pub fn exl3_trellis_matvec_swizzled_scalar(
    swizzled: &[u8],
    k: usize,
    n: usize,
    bits: u8,
    codebook: TrellisCodebook,
    x_rot: &[f32],
    out_z: &mut [f32],
) -> Result<(), String> {
    let xs = [x_rot];
    let mut outs = [out_z];
    exl3_trellis_matmul_swizzled_scalar(swizzled, k, n, bits, codebook, &xs, &mut outs)
}

pub fn exl3_trellis_matmul_swizzled(
    swizzled: &[u8],
    k: usize,
    n: usize,
    bits: u8,
    codebook: TrellisCodebook,
    x_batch: &[&[f32]],
    out_batch: &mut [&mut [f32]],
) -> Result<(), String> {
    let (k_tiles, n_tiles, tile_bytes) =
        validate_trellis_matrix_shape(swizzled.len(), k, n, bits)?;
    validate_batch_io(k, n, x_batch, out_batch)?;
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_exl3_avx512() {
        let n_bands = swizzle_band_count(n_tiles);
        let mut band_bufs = [[0.0f32; 64]; EXL3_CPU_MAX_BATCH];
        let mut start = 0usize;
        while start < x_batch.len() {
            let end = (start + EXL3_CPU_MAX_BATCH).min(x_batch.len());
            let chunk_m = end - start;
            for band in 0..n_bands {
                let (band_bytes, band_nt) =
                    swizzled_band_slice(swizzled, k_tiles, n_tiles, tile_bytes, band)?;
                let out_start = band * EXL3_SWIZZLE_TILES_PER_BAND * EXL3_TILE_DIM;
                let out_len = band_nt * EXL3_TILE_DIM;
                let mut refs: Vec<&mut [f32]> = band_bufs[..chunk_m]
                    .iter_mut()
                    .map(|b| &mut b[..out_len])
                    .collect();
                // SAFETY: has_exl3_avx512 verified AVX-512 support; band_bytes and chunk_m <= 4 validated above.
                unsafe {
                    avx512::trellis_band_matmul_swizzled_avx512(
                        band_bytes,
                        k_tiles,
                        band_nt,
                        tile_bytes,
                        bits,
                        codebook,
                        &x_batch[start..end],
                        &mut refs,
                    );
                }
                for m in 0..chunk_m {
                    out_batch[start + m][out_start..out_start + out_len]
                        .copy_from_slice(&band_bufs[m][..out_len]);
                }
            }
            start = end;
        }
        return Ok(());
    }
    let _ = (k_tiles, n_tiles, tile_bytes);
    exl3_trellis_matmul_swizzled_scalar(swizzled, k, n, bits, codebook, x_batch, out_batch)
}

pub fn exl3_trellis_matvec_swizzled(
    swizzled: &[u8],
    k: usize,
    n: usize,
    bits: u8,
    codebook: TrellisCodebook,
    x_rot: &[f32],
    out_z: &mut [f32],
) -> Result<(), String> {
    let xs = [x_rot];
    let mut outs = [out_z];
    exl3_trellis_matmul_swizzled(swizzled, k, n, bits, codebook, &xs, &mut outs)
}

pub fn exl3_linear_forward_raw(
    trellis: &[u8],
    suh: &[f32],
    svh: &[f32],
    k: usize,
    n: usize,
    bits: u8,
    codebook: TrellisCodebook,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if k % EXL3_HADAMARD_DIM != 0 || n % EXL3_HADAMARD_DIM != 0 {
        return Err(format!(
            "exl3_linear_forward_raw requires k={k} and n={n} divisible by {EXL3_HADAMARD_DIM}"
        ));
    }
    let mut x_rot = vec![0.0f32; k];
    let mut z = vec![0.0f32; n];
    apply_suh_fwht128(x, suh, &mut x_rot)?;
    exl3_trellis_matvec_raw(trellis, k, n, bits, codebook, &x_rot, &mut z)?;
    apply_fwht128_svh(&z, svh, out)
}

pub fn exl3_linear_forward_swizzled(
    swizzled: &[u8],
    suh: &[f32],
    svh: &[f32],
    k: usize,
    n: usize,
    bits: u8,
    codebook: TrellisCodebook,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if k % EXL3_HADAMARD_DIM != 0 || n % EXL3_HADAMARD_DIM != 0 {
        return Err(format!(
            "exl3_linear_forward_swizzled requires k={k} and n={n} divisible by {EXL3_HADAMARD_DIM}"
        ));
    }
    let mut x_rot = vec![0.0f32; k];
    let mut z = vec![0.0f32; n];
    apply_suh_fwht128(x, suh, &mut x_rot)?;
    exl3_trellis_matvec_swizzled(swizzled, k, n, bits, codebook, &x_rot, &mut z)?;
    apply_fwht128_svh(&z, svh, out)
}

pub fn exl3_fused_gate_up_silu_from_xrot_swizzled(
    gate_swizzled: &[u8],
    up_swizzled: &[u8],
    svh_gate: &[f32],
    svh_up: &[f32],
    k: usize,
    n: usize,
    gate_bits: u8,
    up_bits: u8,
    codebook: TrellisCodebook,
    x_rot: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if k % EXL3_HADAMARD_DIM != 0 || n % EXL3_HADAMARD_DIM != 0 {
        return Err(format!(
            "fused gate+up requires k={k} and n={n} divisible by {EXL3_HADAMARD_DIM}"
        ));
    }
    let (k_tiles, n_tiles, gate_tb) =
        validate_trellis_matrix_shape(gate_swizzled.len(), k, n, gate_bits)?;
    let (_, _, up_tb) = validate_trellis_matrix_shape(up_swizzled.len(), k, n, up_bits)?;
    if x_rot.len() != k || svh_gate.len() != n || svh_up.len() != n || out.len() != n {
        return Err(format!(
            "fused gate+up slice mismatch x_rot={} svh_g={} svh_u={} out={} (k={k}, n={n})",
            x_rot.len(),
            svh_gate.len(),
            svh_up.len(),
            out.len()
        ));
    }
    let n_had_blocks = n / EXL3_HADAMARD_DIM;
    let xs = [x_rot];
    let mut g_blk = [0.0f32; EXL3_HADAMARD_DIM];
    let mut u_blk = [0.0f32; EXL3_HADAMARD_DIM];
    for hblk in 0..n_had_blocks {
        for half in 0..2 {
            let band = hblk * 2 + half;
            let dst_off = half * 64;
            let (g_bytes, g_nt) =
                swizzled_band_slice(gate_swizzled, k_tiles, n_tiles, gate_tb, band)?;
            let (u_bytes, u_nt) =
                swizzled_band_slice(up_swizzled, k_tiles, n_tiles, up_tb, band)?;
            if g_nt != EXL3_SWIZZLE_TILES_PER_BAND || u_nt != EXL3_SWIZZLE_TILES_PER_BAND {
                return Err(format!(
                    "fused gate+up band {band} partial tiles g_nt={g_nt} u_nt={u_nt}"
                ));
            }
            let g_slice = &mut g_blk[dst_off..dst_off + g_nt * 16];
            let u_slice = &mut u_blk[dst_off..dst_off + u_nt * 16];
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            if has_exl3_avx512() {
                let mut g_refs = [g_slice];
                let mut u_refs = [u_slice];
                // SAFETY: has_exl3_avx512 verified AVX-512 support; band slices and x_rot validated above.
                unsafe {
                    avx512::trellis_band_matmul_swizzled_avx512(
                        g_bytes,
                        k_tiles,
                        g_nt,
                        gate_tb,
                        gate_bits,
                        codebook,
                        &xs,
                        &mut g_refs,
                    );
                    avx512::trellis_band_matmul_swizzled_avx512(
                        u_bytes,
                        k_tiles,
                        u_nt,
                        up_tb,
                        up_bits,
                        codebook,
                        &xs,
                        &mut u_refs,
                    );
                }
                continue;
            }
            let mut g_refs = [g_slice];
            let mut u_refs = [u_slice];
            eval_swizzled_band_scalar(
                g_bytes,
                k_tiles,
                g_nt,
                gate_tb,
                gate_bits,
                codebook,
                &xs,
                &mut g_refs,
            );
            eval_swizzled_band_scalar(
                u_bytes,
                k_tiles,
                u_nt,
                up_tb,
                up_bits,
                codebook,
                &xs,
                &mut u_refs,
            );
        }
        fwht128_inplace(&mut g_blk)?;
        fwht128_inplace(&mut u_blk)?;
        let out_off = hblk * EXL3_HADAMARD_DIM;
        for i in 0..EXL3_HADAMARD_DIM {
            let g = g_blk[i] * svh_gate[out_off + i];
            let u = u_blk[i] * svh_up[out_off + i];
            out[out_off + i] = silu_f32(g) * u;
        }
    }
    Ok(())
}

pub fn exl3_fused_gate_up_silu_swizzled(
    gate_swizzled: &[u8],
    up_swizzled: &[u8],
    suh: &[f32],
    svh_gate: &[f32],
    svh_up: &[f32],
    k: usize,
    n: usize,
    gate_bits: u8,
    up_bits: u8,
    codebook: TrellisCodebook,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if x.len() != k || suh.len() != k {
        return Err(format!(
            "exl3_fused_gate_up_silu_swizzled x={} suh={} != k={k}",
            x.len(),
            suh.len()
        ));
    }
    let mut x_rot = vec![0.0f32; k];
    apply_suh_fwht128(x, suh, &mut x_rot)?;
    exl3_fused_gate_up_silu_from_xrot_swizzled(
        gate_swizzled,
        up_swizzled,
        svh_gate,
        svh_up,
        k,
        n,
        gate_bits,
        up_bits,
        codebook,
        &x_rot,
        out,
    )
}

pub fn int8_g64_matvec_scalar(
    qweight: &[i8],
    scales_f16: &[u16],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if rows == 0 || cols == 0 || cols % INT8_G64_GROUP != 0 {
        return Err(format!(
            "int8_g64_matvec invalid shape rows={rows} cols={cols} (group={INT8_G64_GROUP})"
        ));
    }
    let groups = cols / INT8_G64_GROUP;
    let w_expected = rows
        .checked_mul(cols)
        .ok_or_else(|| "int8_g64 weight size overflow".to_string())?;
    let s_expected = rows
        .checked_mul(groups)
        .ok_or_else(|| "int8_g64 scales size overflow".to_string())?;
    if qweight.len() != w_expected
        || scales_f16.len() != s_expected
        || x.len() != cols
        || out.len() != rows
    {
        return Err(format!(
            "int8_g64_matvec len mismatch qweight={} scales={} x={} out={} (rows={rows}, cols={cols})",
            qweight.len(),
            scales_f16.len(),
            x.len(),
            out.len()
        ));
    }
    for r in 0..rows {
        let mut row_acc = 0.0f32;
        let row_base = r * cols;
        let s_base = r * groups;
        for g in 0..groups {
            let s = f16_bits_to_f32(scales_f16[s_base + g]);
            let c_base = g * INT8_G64_GROUP;
            let mut g_acc = 0.0f32;
            for i in 0..INT8_G64_GROUP {
                g_acc += (qweight[row_base + c_base + i] as f32) * x[c_base + i];
            }
            row_acc += g_acc * s;
        }
        out[r] = row_acc;
    }
    Ok(())
}

pub fn int8_g64_matvec(
    qweight: &[i8],
    scales_f16: &[u16],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if rows == 0 || cols == 0 || cols % INT8_G64_GROUP != 0 {
        return Err(format!(
            "int8_g64_matvec invalid shape rows={rows} cols={cols} (group={INT8_G64_GROUP})"
        ));
    }
    let groups = cols / INT8_G64_GROUP;
    let w_expected = rows
        .checked_mul(cols)
        .ok_or_else(|| "int8_g64 weight size overflow".to_string())?;
    let s_expected = rows
        .checked_mul(groups)
        .ok_or_else(|| "int8_g64 scales size overflow".to_string())?;
    if qweight.len() != w_expected
        || scales_f16.len() != s_expected
        || x.len() != cols
        || out.len() != rows
    {
        return Err(format!(
            "int8_g64_matvec len mismatch qweight={} scales={} x={} out={} (rows={rows}, cols={cols})",
            qweight.len(),
            scales_f16.len(),
            x.len(),
            out.len()
        ));
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_exl3_avx512() {
        // SAFETY: has_exl3_avx512 verified AVX-512 support and all slice lengths were validated above.
        unsafe { avx512::int8_g64_matvec_avx512(qweight, scales_f16, rows, cols, x, out) };
        return Ok(());
    }
    int8_g64_matvec_scalar(qweight, scales_f16, rows, cols, x, out)
}

pub fn fp8_e4m3_block128_matvec_scalar(
    qweight: &[u8],
    scale_inv: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if rows == 0 || cols == 0 {
        return Err(format!(
            "fp8_e4m3_block128_matvec invalid shape rows={rows} cols={cols}"
        ));
    }
    let scale_rows = rows.div_ceil(FP8_BLOCK128_DIM);
    let scale_cols = cols.div_ceil(FP8_BLOCK128_DIM);
    let w_expected = rows
        .checked_mul(cols)
        .ok_or_else(|| "fp8_e4m3 weight size overflow".to_string())?;
    let s_expected = scale_rows
        .checked_mul(scale_cols)
        .ok_or_else(|| "fp8_e4m3 scale_inv size overflow".to_string())?;
    if qweight.len() != w_expected
        || scale_inv.len() != s_expected
        || x.len() != cols
        || out.len() != rows
    {
        return Err(format!(
            "fp8_e4m3_block128_matvec len mismatch qweight={} scale_inv={} x={} out={} (rows={rows}, cols={cols})",
            qweight.len(),
            scale_inv.len(),
            x.len(),
            out.len()
        ));
    }
    for r in 0..rows {
        let br = r / FP8_BLOCK128_DIM;
        let s_row = br * scale_cols;
        let row_off = r * cols;
        let mut row_acc = 0.0f32;
        for bc in 0..scale_cols {
            let s = scale_inv[s_row + bc];
            let c0 = bc * FP8_BLOCK128_DIM;
            let c1 = (c0 + FP8_BLOCK128_DIM).min(cols);
            let mut blk_acc = 0.0f32;
            for c in c0..c1 {
                blk_acc += E4M3_TO_F32[qweight[row_off + c] as usize] * x[c];
            }
            row_acc += blk_acc * s;
        }
        out[r] = row_acc;
    }
    Ok(())
}

pub fn fp8_e4m3_block128_matvec(
    qweight: &[u8],
    scale_inv: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if rows == 0 || cols == 0 {
        return Err(format!(
            "fp8_e4m3_block128_matvec invalid shape rows={rows} cols={cols}"
        ));
    }
    let scale_rows = rows.div_ceil(FP8_BLOCK128_DIM);
    let scale_cols = cols.div_ceil(FP8_BLOCK128_DIM);
    let w_expected = rows
        .checked_mul(cols)
        .ok_or_else(|| "fp8_e4m3 weight size overflow".to_string())?;
    let s_expected = scale_rows
        .checked_mul(scale_cols)
        .ok_or_else(|| "fp8_e4m3 scale_inv size overflow".to_string())?;
    if qweight.len() != w_expected
        || scale_inv.len() != s_expected
        || x.len() != cols
        || out.len() != rows
    {
        return Err(format!(
            "fp8_e4m3_block128_matvec len mismatch qweight={} scale_inv={} x={} out={} (rows={rows}, cols={cols})",
            qweight.len(),
            scale_inv.len(),
            x.len(),
            out.len()
        ));
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_exl3_avx512() {
        // SAFETY: has_exl3_avx512 verified AVX-512 support and all slice lengths were validated above.
        unsafe { avx512::fp8_e4m3_block128_matvec_avx512(qweight, scale_inv, rows, cols, x, out) };
        return Ok(());
    }
    fp8_e4m3_block128_matvec_scalar(qweight, scale_inv, rows, cols, x, out)
}

pub fn mxfp8_matvec_scalar(
    qweight: &[u8],
    e8m0: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if rows == 0 || cols == 0 || cols % MXFP8_GROUP_SIZE != 0 {
        return Err(format!(
            "mxfp8_matvec invalid shape rows={rows} cols={cols} (group={MXFP8_GROUP_SIZE})"
        ));
    }
    let groups = cols / MXFP8_GROUP_SIZE;
    let w_expected = rows
        .checked_mul(cols)
        .ok_or_else(|| "mxfp8 weight size overflow".to_string())?;
    let s_expected = rows
        .checked_mul(groups)
        .ok_or_else(|| "mxfp8 e8m0 size overflow".to_string())?;
    if qweight.len() != w_expected
        || e8m0.len() != s_expected
        || x.len() != cols
        || out.len() != rows
    {
        return Err(format!(
            "mxfp8_matvec len mismatch qweight={} e8m0={} x={} out={} (rows={rows}, cols={cols})",
            qweight.len(),
            e8m0.len(),
            x.len(),
            out.len()
        ));
    }
    for r in 0..rows {
        let row_off = r * cols;
        let s_row = r * groups;
        let mut row_acc = 0.0f32;
        for g in 0..groups {
            let s = E8M0_TO_F32[e8m0[s_row + g] as usize];
            let c_base = g * MXFP8_GROUP_SIZE;
            let mut g_acc = 0.0f32;
            for i in 0..MXFP8_GROUP_SIZE {
                g_acc += E4M3_TO_F32[qweight[row_off + c_base + i] as usize] * x[c_base + i];
            }
            row_acc += g_acc * s;
        }
        out[r] = row_acc;
    }
    Ok(())
}

pub fn mxfp8_matvec(
    qweight: &[u8],
    e8m0: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if rows == 0 || cols == 0 || cols % MXFP8_GROUP_SIZE != 0 {
        return Err(format!(
            "mxfp8_matvec invalid shape rows={rows} cols={cols} (group={MXFP8_GROUP_SIZE})"
        ));
    }
    let groups = cols / MXFP8_GROUP_SIZE;
    let w_expected = rows
        .checked_mul(cols)
        .ok_or_else(|| "mxfp8 weight size overflow".to_string())?;
    let s_expected = rows
        .checked_mul(groups)
        .ok_or_else(|| "mxfp8 e8m0 size overflow".to_string())?;
    if qweight.len() != w_expected
        || e8m0.len() != s_expected
        || x.len() != cols
        || out.len() != rows
    {
        return Err(format!(
            "mxfp8_matvec len mismatch qweight={} e8m0={} x={} out={} (rows={rows}, cols={cols})",
            qweight.len(),
            e8m0.len(),
            x.len(),
            out.len()
        ));
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_exl3_avx512() {
        // SAFETY: has_exl3_avx512 verified AVX-512 support and all slice lengths were validated above.
        unsafe { avx512::mxfp8_matvec_avx512(qweight, e8m0, rows, cols, x, out) };
        return Ok(());
    }
    mxfp8_matvec_scalar(qweight, e8m0, rows, cols, x, out)
}

pub fn apply_lowrank_residual_bf16(
    x: &[f32],
    lowrank_a_bf16: &[u8],
    lowrank_b_bf16: &[u8],
    dim: usize,
    rank: usize,
    out_inout: &mut [f32],
) -> Result<(), String> {
    apply_lowrank_residual_bf16_scalar(x, lowrank_a_bf16, lowrank_b_bf16, dim, rank, out_inout)
}

pub fn eval_matrix_view_cpu(
    view: &Glm53MatrixView<'_>,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    match *view {
        Glm53MatrixView::Trellis16x16 {
            trellis,
            suh,
            suh_dtype,
            svh,
            svh_dtype,
            codebook,
            bits,
            in_features,
            out_features,
            had_k,
            had_n,
            ..
        } => {
            if had_k != EXL3_HADAMARD_DIM || had_n != EXL3_HADAMARD_DIM {
                return Err(format!(
                    "unsupported EXL3 Hadamard dims had_k={had_k} had_n={had_n} (expected {EXL3_HADAMARD_DIM})"
                ));
            }
            let mut suh_f32 = vec![0.0f32; in_features];
            let mut svh_f32 = vec![0.0f32; out_features];
            decode_safetensors_vec_f32(suh, suh_dtype, &mut suh_f32)?;
            decode_safetensors_vec_f32(svh, svh_dtype, &mut svh_f32)?;
            exl3_linear_forward_raw(
                trellis,
                &suh_f32,
                &svh_f32,
                in_features,
                out_features,
                bits,
                codebook,
                x,
                out,
            )
        }
        Glm53MatrixView::Int8G64 {
            weights,
            scales,
            scale_dtype,
            in_features,
            out_features,
            group_size,
            ..
        } => {
            if group_size != INT8_G64_GROUP {
                return Err(format!(
                    "unsupported Int8G64 group_size={group_size} (expected {INT8_G64_GROUP})"
                ));
            }
            if out_features == 0 || in_features == 0 || in_features % INT8_G64_GROUP != 0 {
                return Err(format!(
                    "invalid Int8G64 view dims in={in_features} out={out_features}"
                ));
            }
            let groups = in_features / INT8_G64_GROUP;
            let n_scales = out_features
                .checked_mul(groups)
                .ok_or_else(|| "Int8G64 scales count overflow".to_string())?;
            let q_i8: Vec<i8> = weights.iter().map(|&b| b as i8).collect();
            if scale_dtype == SafetensorsDtype::F16 {
                if scales.len() != n_scales * 2 {
                    return Err(format!(
                        "Int8G64 f16 scale bytes {} != {}",
                        scales.len(),
                        n_scales * 2
                    ));
                }
                let scales_u16: Vec<u16> = scales
                    .chunks_exact(2)
                    .map(|ch| u16::from_le_bytes([ch[0], ch[1]]))
                    .collect();
                int8_g64_matvec(&q_i8, &scales_u16, out_features, in_features, x, out)
            } else {
                let mut scales_f32 = vec![0.0f32; n_scales];
                decode_safetensors_vec_f32(scales, scale_dtype, &mut scales_f32)?;
                if x.len() != in_features || out.len() != out_features {
                    return Err("Int8G64 eval_matrix_view_cpu len mismatch".to_string());
                }
                for r in 0..out_features {
                    let mut acc = 0.0f32;
                    for g in 0..groups {
                        let s = scales_f32[r * groups + g];
                        let base = g * INT8_G64_GROUP;
                        let mut g_acc = 0.0f32;
                        for i in 0..INT8_G64_GROUP {
                            g_acc += (q_i8[r * in_features + base + i] as f32) * x[base + i];
                        }
                        acc += g_acc * s;
                    }
                    out[r] = acc;
                }
                Ok(())
            }
        }
        Glm53MatrixView::Fp8E4m3Block128 {
            weights,
            scale_inv,
            scale_dtype,
            in_features,
            out_features,
            block_n,
            block_k,
            ..
        } => {
            if block_n != FP8_BLOCK128_DIM || block_k != FP8_BLOCK128_DIM {
                return Err(format!(
                    "unsupported Fp8 block dims ({block_n}, {block_k}) (expected {FP8_BLOCK128_DIM})"
                ));
            }
            let scale_rows = out_features.div_ceil(FP8_BLOCK128_DIM);
            let scale_cols = in_features.div_ceil(FP8_BLOCK128_DIM);
            let mut s_f32 = vec![0.0f32; scale_rows * scale_cols];
            decode_safetensors_vec_f32(scale_inv, scale_dtype, &mut s_f32)?;
            fp8_e4m3_block128_matvec(weights, &s_f32, out_features, in_features, x, out)
        }
        Glm53MatrixView::MxFp8 {
            weights,
            e8m0,
            in_features,
            out_features,
            group_size,
            ..
        } => {
            if group_size != MXFP8_GROUP_SIZE {
                return Err(format!(
                    "unsupported MxFp8 group_size={group_size} (expected {MXFP8_GROUP_SIZE})"
                ));
            }
            mxfp8_matvec(weights, e8m0, out_features, in_features, x, out)
        }
        Glm53MatrixView::Dense {
            data,
            dtype,
            in_features,
            out_features,
            ..
        } => {
            if x.len() != in_features || out.len() != out_features {
                return Err(format!(
                    "Dense view shape mismatch x={} out={} (in={in_features}, out={out_features})",
                    x.len(),
                    out.len()
                ));
            }
            let row_bytes = in_features
                .checked_mul(dtype.elem_bytes())
                .ok_or_else(|| "Dense view row_bytes overflow".to_string())?;
            let total_bytes = out_features
                .checked_mul(row_bytes)
                .ok_or_else(|| "Dense view total_bytes overflow".to_string())?;
            if data.len() != total_bytes {
                return Err(format!(
                    "Dense view byte len {} != expected {total_bytes}",
                    data.len()
                ));
            }
            let mut row_f32 = vec![0.0f32; in_features];
            for r in 0..out_features {
                let row_slice = &data[r * row_bytes..(r + 1) * row_bytes];
                decode_safetensors_vec_f32(row_slice, dtype, &mut row_f32)?;
                let mut acc = 0.0f32;
                for c in 0..in_features {
                    acc += row_f32[c] * x[c];
                }
                out[r] = acc;
            }
            Ok(())
        }
    }
}

pub fn exl3_linear_forward_raw_scalar_reference(
    trellis: &[u8],
    suh: &[f32],
    svh: &[f32],
    k: usize,
    n: usize,
    bits: u8,
    codebook: TrellisCodebook,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    let mut x_rot = vec![0.0f32; k];
    let mut z = vec![0.0f32; n];
    apply_suh_fwht128_scalar(x, suh, &mut x_rot)?;
    exl3_trellis_matvec_raw_scalar(trellis, k, n, bits, codebook, &x_rot, &mut z)?;
    apply_fwht128_svh_scalar(&z, svh, out)
}
