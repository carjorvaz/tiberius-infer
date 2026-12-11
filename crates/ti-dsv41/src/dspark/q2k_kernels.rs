#[cfg(target_arch = "x86_64")]
use std::sync::OnceLock;
use crate::cpu_iq::repack_r4::r4_n_groups;
use crate::quants::{BlockQ8K, QK_K};
use super::weights::f16_to_f32;
#[cfg(target_arch = "x86_64")]
use super::scheduler::has_avx2_cached;

pub const BLOCK_Q2_K_BYTES: usize = 84;

pub(super) const BLOCK_Q8_1_BYTES: usize = 40;

pub fn dequantize_row_q2_k(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    let nb = out.len() / QK_K;
    assert_eq!(raw.len(), nb * BLOCK_Q2_K_BYTES);
    for b in 0..nb {
        let blk = &raw[b * BLOCK_Q2_K_BYTES..(b + 1) * BLOCK_Q2_K_BYTES];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
        let dst = &mut out[b * QK_K..(b + 1) * QK_K];

        let mut is = 0usize;
        let mut y_off = 0usize;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for shift in (0..8).step_by(2) {
                let sc0 = scales[is];
                is += 1;
                let dl0 = d * ((sc0 & 0x0F) as f32);
                let ml0 = dmin * ((sc0 >> 4) as f32);
                for l in 0..16 {
                    dst[y_off + l] = dl0 * (((q[l] >> shift) & 3) as f32) - ml0;
                }
                y_off += 16;

                let sc1 = scales[is];
                is += 1;
                let dl1 = d * ((sc1 & 0x0F) as f32);
                let ml1 = dmin * ((sc1 >> 4) as f32);
                for l in 0..16 {
                    dst[y_off + l] = dl1 * (((q[16 + l] >> shift) & 3) as f32) - ml1;
                }
                y_off += 16;
            }
        }
    }
}

pub fn dot_q2_k_q8_k_mt_scalar(raw_w: &[u8], ys: &[&[BlockQ8K]], out: &mut [f32]) {
    let m = ys.len();
    debug_assert!(m >= 1 && m <= 8 && out.len() >= m);
    let nb = ys[0].len();
    debug_assert_eq!(raw_w.len(), nb * BLOCK_Q2_K_BYTES);

    let mut acc = [0.0f32; 8];
    for b in 0..nb {
        let blk = &raw_w[b * BLOCK_Q2_K_BYTES..(b + 1) * BLOCK_Q2_K_BYTES];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));

        let mut sc = [0i32; 16];
        let mut mins = [0i32; 16];
        for is in 0..16 {
            sc[is] = (scales[is] & 0x0F) as i32;
            mins[is] = (scales[is] >> 4) as i32;
        }

        let mut q_unpacked = [0u8; QK_K];
        let mut y_off = 0usize;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for shift in (0..8).step_by(2) {
                for l in 0..16 {
                    q_unpacked[y_off + l] = (q[l] >> shift) & 3;
                }
                y_off += 16;
                for l in 0..16 {
                    q_unpacked[y_off + l] = (q[16 + l] >> shift) & 3;
                }
                y_off += 16;
            }
        }

        for t in 0..m {
            let yb = &ys[t][b];
            let mut summs = 0i32;
            let mut isum = 0i32;
            for is in 0..16 {
                summs += mins[is] * (yb.bsums[is] as i32);
                let base = is * 16;
                let mut sub = 0i32;
                for l in 0..16 {
                    sub += (q_unpacked[base + l] as i32) * (yb.qs[base + l] as i32);
                }
                isum += sc[is] * sub;
            }
            acc[t] += yb.d * (d * (isum as f32) - dmin * (summs as f32));
        }
    }
    for t in 0..m {
        out[t] = acc[t];
    }
}

#[cfg(target_arch = "x86_64")]
const Q2K_SHUF_SC01: [u8; 64] = [
    0, 0x80, 0, 0x80, 0, 0x80, 0, 0x80, 4, 0x80, 4, 0x80, 4, 0x80, 4, 0x80,
    1, 0x80, 1, 0x80, 1, 0x80, 1, 0x80, 5, 0x80, 5, 0x80, 5, 0x80, 5, 0x80,
    2, 0x80, 2, 0x80, 2, 0x80, 2, 0x80, 6, 0x80, 6, 0x80, 6, 0x80, 6, 0x80,
    3, 0x80, 3, 0x80, 3, 0x80, 3, 0x80, 7, 0x80, 7, 0x80, 7, 0x80, 7, 0x80,
];

#[cfg(target_arch = "x86_64")]
const Q2K_SHUF_SC23: [u8; 64] = [
    8, 0x80, 8, 0x80, 8, 0x80, 8, 0x80, 12, 0x80, 12, 0x80, 12, 0x80, 12, 0x80,
    9, 0x80, 9, 0x80, 9, 0x80, 9, 0x80, 13, 0x80, 13, 0x80, 13, 0x80, 13, 0x80,
    10, 0x80, 10, 0x80, 10, 0x80, 10, 0x80, 14, 0x80, 14, 0x80, 14, 0x80, 14, 0x80,
    11, 0x80, 11, 0x80, 11, 0x80, 11, 0x80, 15, 0x80, 15, 0x80, 15, 0x80, 15, 0x80,
];

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
// SAFETY: caller ensures AVX-512 VNNI/F16C/FMA support and slice dimensions match ys[0].len() blocks.
pub(super) unsafe fn dot_q2_k_q8_k_mt_avx512vnni(raw_w: &[u8], ys: &[&[BlockQ8K]], out: &mut [f32]) {
    use core::arch::x86_64::*;
    let m = ys.len();
    let nb = ys[0].len();
    let mask3_256 = _mm256_set1_epi8(3);
    let mask_lo4 = _mm_set1_epi8(0x0F);
    let zero = _mm512_setzero_si512();
    let mut acc = [0.0f32; 8];
    let base_ptr = raw_w.as_ptr();
    // SAFETY: caller guarantees AVX-512 VNNI/F16C/FMA support and raw_w/ys cover nb blocks.
    unsafe {
        let shuf_sc01 = _mm512_loadu_si512(Q2K_SHUF_SC01.as_ptr() as *const _);
        let shuf_sc23 = _mm512_loadu_si512(Q2K_SHUF_SC23.as_ptr() as *const _);
        for b in 0..nb {
            let blk = base_ptr.add(b * BLOCK_Q2_K_BYTES);
            if b + 2 < nb {
                _mm_prefetch(base_ptr.add((b + 2) * BLOCK_Q2_K_BYTES) as *const i8, _MM_HINT_T0);
            }
            let sc_bytes = _mm_loadu_si128(blk as *const __m128i);
            let dm_raw = (blk.add(80) as *const u32).read_unaligned();
            let dm_f32 = _mm_cvtph_ps(_mm_cvtsi32_si128(dm_raw as i32));
            let dm_neg = _mm_mul_ps(dm_f32, _mm_setr_ps(1.0, -1.0, 0.0, 0.0));

            let sc_lo = _mm_and_si128(sc_bytes, mask_lo4);
            let sc_hi = _mm_and_si128(_mm_srli_epi16(sc_bytes, 4), mask_lo4);
            let mins_i16 = _mm256_cvtepu8_epi16(sc_hi);
            let sc_bcast = _mm512_broadcast_i32x4(sc_lo);
            let sc01 = _mm512_shuffle_epi8(sc_bcast, shuf_sc01);
            let sc23 = _mm512_shuffle_epi8(sc_bcast, shuf_sc23);

            let q0 = _mm256_loadu_si256(blk.add(16) as *const __m256i);
            let q1 = _mm256_loadu_si256(blk.add(48) as *const __m256i);

            let u01 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_and_si256(q0, mask3_256)),
                _mm256_and_si256(_mm256_srli_epi16(q0, 2), mask3_256),
                1,
            );
            let u23 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(q0, 4), mask3_256)),
                _mm256_and_si256(_mm256_srli_epi16(q0, 6), mask3_256),
                1,
            );
            let u45 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_and_si256(q1, mask3_256)),
                _mm256_and_si256(_mm256_srli_epi16(q1, 2), mask3_256),
                1,
            );
            let u67 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(q1, 4), mask3_256)),
                _mm256_and_si256(_mm256_srli_epi16(q1, 6), mask3_256),
                1,
            );

            for t in 0..m {
                let yb = ys[t].get_unchecked(b);
                let yptr = yb.qs.as_ptr();
                let dp0 = crate::cpu_iq::dpbusd_epi32(zero, u01, _mm512_loadu_si512(yptr as *const _));
                let dp1 = crate::cpu_iq::dpbusd_epi32(zero, u23, _mm512_loadu_si512(yptr.add(64) as *const _));
                let dp2 = crate::cpu_iq::dpbusd_epi32(zero, u45, _mm512_loadu_si512(yptr.add(128) as *const _));
                let dp3 = crate::cpu_iq::dpbusd_epi32(zero, u67, _mm512_loadu_si512(yptr.add(192) as *const _));

                let p01 = _mm512_packs_epi32(dp0, dp1);
                let p23 = _mm512_packs_epi32(dp2, dp3);
                let sv = _mm512_add_epi32(_mm512_madd_epi16(p01, sc01), _mm512_madd_epi16(p23, sc23));
                let sv_y = _mm256_add_epi32(_mm512_castsi512_si256(sv), _mm512_extracti64x4_epi64(sv, 1));
                let sv_x = _mm_add_epi32(_mm256_castsi256_si128(sv_y), _mm256_extracti128_si256(sv_y, 1));

                let bs = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);
                let mv_y = _mm256_madd_epi16(mins_i16, bs);
                let mv_x = _mm_add_epi32(_mm256_castsi256_si128(mv_y), _mm256_extracti128_si256(mv_y, 1));

                let h = _mm_hadd_epi32(sv_x, mv_x);
                let h2 = _mm_hadd_epi32(h, h);
                let prod = _mm_mul_ps(_mm_cvtepi32_ps(h2), dm_neg);
                let term = _mm_cvtss_f32(_mm_add_ss(prod, _mm_movehdup_ps(prod)));
                acc[t] += yb.d * term;
            }
        }
    }
    for t in 0..m {
        out[t] = acc[t];
    }
}

#[inline]
pub(super) fn has_avx512_vnni_cached() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static FLAG: OnceLock<bool> = OnceLock::new();
        *FLAG.get_or_init(|| {
            std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx512vnni")
                && std::arch::is_x86_feature_detected!("f16c")
                && std::arch::is_x86_feature_detected!("fma")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
pub fn dot_q2_k_q8_k_mt(raw_w: &[u8], ys: &[&[BlockQ8K]], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni_cached() {
            // SAFETY: has_avx512_vnni_cached() verified CPU feature support for dot_q2_k_q8_k_mt_avx512vnni.
            unsafe {
                dot_q2_k_q8_k_mt_avx512vnni(raw_w, ys, out);
            }
            return;
        }
    }
    dot_q2_k_q8_k_mt_scalar(raw_w, ys, out);
}

#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct BlockQ2KR4 {
    pub q2: [[u8; 64]; 4],
    pub scales: [[u8; 16]; 4],
    pub d: [u16; 4],
    pub dmin: [u16; 4],
}

impl Default for BlockQ2KR4 {
    #[inline]
    fn default() -> Self {
        Self {
            q2: [[0u8; 64]; 4],
            scales: [[0u8; 16]; 4],
            d: [0u16; 4],
            dmin: [0u16; 4],
        }
    }
}

const _: () = assert!(core::mem::size_of::<BlockQ2KR4>() == 336);

#[inline]
pub const fn q2_k_r4_matrix_bytes(nrows: usize, nb: usize) -> usize {
    r4_n_groups(nrows) * nb * core::mem::size_of::<BlockQ2KR4>()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
// SAFETY: caller ensures AVX2 support and valid raw_ptr/dst spans covering [rg_start..rg_end) * nb blocks.
unsafe fn repack_q2_k_r4_range_avx2(
    raw_ptr: *const u8,
    nrows: usize,
    nb: usize,
    dst: *mut BlockQ2KR4,
    rg_start: usize,
    rg_end: usize,
) {
    use core::arch::x86_64::*;
    let row_bytes = nb * BLOCK_Q2_K_BYTES;
    let m03 = _mm256_set1_epi8(0x03u8 as i8);
    let m0c = _mm256_set1_epi8(0x0Cu8 as i8);
    let m30 = _mm256_set1_epi8(0x30u8 as i8);
    let mc0 = _mm256_set1_epi8(0xC0u8 as i8);
    let zero256 = _mm256_setzero_si256();
    let zero128 = _mm_setzero_si128();

    for rg in rg_start..rg_end {
        let r_base = rg * 4;
        let valid_k = nrows.saturating_sub(r_base).min(4);
        // SAFETY: caller guarantees AVX2 support and valid raw_ptr/dst spans for [rg_start..rg_end) * nb blocks.
        unsafe {
            let group_dst = dst.add(rg * nb);
            for i in 0..nb {
                let blk = group_dst.add(i);
                let q2_ptr = core::ptr::addr_of_mut!((*blk).q2) as *mut [u8; 64];
                let sc_ptr = core::ptr::addr_of_mut!((*blk).scales) as *mut [u8; 16];
                let d_ptr = core::ptr::addr_of_mut!((*blk).d) as *mut u16;
                let dm_ptr = core::ptr::addr_of_mut!((*blk).dmin) as *mut u16;
                for k in 0..valid_k {
                    let p = raw_ptr.add((r_base + k) * row_bytes + i * BLOCK_Q2_K_BYTES);
                    if i + 4 < nb {
                        _mm_prefetch(p.add(4 * BLOCK_Q2_K_BYTES) as *const i8, _MM_HINT_T0);
                    }
                    let sc = _mm_loadu_si128(p as *const __m128i);
                    _mm_storeu_si128(sc_ptr.add(k) as *mut __m128i, sc);
                    let qs = p.add(16);
                    let va = _mm256_loadu_si256(qs as *const __m256i);
                    let vc = _mm256_loadu_si256(qs.add(32) as *const __m256i);
                    let va_s2 = _mm256_srli_epi16(va, 2);
                    let va_s4 = _mm256_srli_epi16(va, 4);
                    let vc_l2 = _mm256_slli_epi16(vc, 2);
                    let vc_l4 = _mm256_slli_epi16(vc, 4);
                    let lo = _mm256_or_si256(
                        _mm256_or_si256(_mm256_and_si256(va, m03), _mm256_and_si256(va_s2, m0c)),
                        _mm256_or_si256(_mm256_and_si256(vc_l4, m30), _mm256_and_si256(vc_l2, mc0)),
                    );
                    let hi = _mm256_or_si256(
                        _mm256_or_si256(_mm256_and_si256(va_s2, m03), _mm256_and_si256(va_s4, m0c)),
                        _mm256_or_si256(_mm256_and_si256(vc_l2, m30), _mm256_and_si256(vc, mc0)),
                    );
                    let qdst = q2_ptr.add(k) as *mut u8;
                    _mm256_storeu_si256(qdst as *mut __m256i, lo);
                    _mm256_storeu_si256(qdst.add(32) as *mut __m256i, hi);
                    *d_ptr.add(k) = (p.add(80) as *const u16).read_unaligned();
                    *dm_ptr.add(k) = (p.add(82) as *const u16).read_unaligned();
                }
                for k in valid_k..4 {
                    let qdst = q2_ptr.add(k) as *mut u8;
                    _mm256_storeu_si256(qdst as *mut __m256i, zero256);
                    _mm256_storeu_si256(qdst.add(32) as *mut __m256i, zero256);
                    _mm_storeu_si128(sc_ptr.add(k) as *mut __m128i, zero128);
                    *d_ptr.add(k) = 0;
                    *dm_ptr.add(k) = 0;
                }
            }
        }
    }
}

// SAFETY: caller ensures raw holds nrows * nb Q2_K blocks and dst has writable capacity for [rg_start..rg_end) * nb BlockQ2KR4.
pub unsafe fn repack_q2_k_r4_range(
    raw: &[u8],
    nrows: usize,
    nb: usize,
    dst: *mut BlockQ2KR4,
    rg_start: usize,
    rg_end: usize,
) {
    let row_bytes = nb * BLOCK_Q2_K_BYTES;
    debug_assert!(raw.len() >= nrows * row_bytes);
    let raw_ptr = raw.as_ptr();

    #[cfg(target_arch = "x86_64")]
    if has_avx2_cached() {
        // SAFETY: has_avx2_cached() verified AVX2 support and caller guarantees valid raw/dst spans.
        unsafe {
            repack_q2_k_r4_range_avx2(raw_ptr, nrows, nb, dst, rg_start, rg_end);
        }
        return;
    }

    for rg in rg_start..rg_end {
        let r_base = rg * 4;
        let valid_k = nrows.saturating_sub(r_base).min(4);
        // SAFETY: caller guarantees raw holds nrows * nb Q2_K blocks and dst covers [rg_start..rg_end) * nb BlockQ2KR4.
        unsafe {
            let group_dst = dst.add(rg * nb);
            for i in 0..nb {
                let mut b = BlockQ2KR4::default();
                for k in 0..valid_k {
                    let p = raw_ptr.add((r_base + k) * row_bytes + i * BLOCK_Q2_K_BYTES);
                    core::ptr::copy_nonoverlapping(p, b.scales[k].as_mut_ptr(), 16);
                    let qs = p.add(16);
                    for l in 0..32 {
                        let a = *qs.add(l);
                        let c = *qs.add(32 + l);
                        b.q2[k][l] =
                            (a & 0x03) | ((a & 0x30) >> 2) | ((c & 0x03) << 4) | ((c & 0x30) << 2);
                        b.q2[k][32 + l] =
                            ((a & 0x0C) >> 2) | ((a & 0xC0) >> 4) | ((c & 0x0C) << 2) | (c & 0xC0);
                    }
                    b.d[k] = (p.add(80) as *const u16).read_unaligned();
                    b.dmin[k] = (p.add(82) as *const u16).read_unaligned();
                }
                group_dst.add(i).write(b);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
// SAFETY: caller ensures r4_ptr, y_packed, and out_local cover rows [r0..r1), nb blocks, and m tokens with out_stride.
pub unsafe fn matmul_q2_k_r4_scalar(
    r4_ptr: *const BlockQ2KR4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8K,
    m: usize,
    out_local: *mut f32,
    out_stride: usize,
) {
    if r0 >= r1 || m == 0 {
        return;
    }
    let rg_start = r0 >> 2;
    let rg_end = (r1 + 3) >> 2;
    for rg in rg_start..rg_end {
        let r_base = rg << 2;
        // SAFETY: caller guarantees r4_ptr, y_packed, and out_local cover rows [r0..r1), nb blocks, and m tokens.
        unsafe {
            let grp = r4_ptr.add(rg * nb);
            for k in 0..4 {
                let r = r_base + k;
                if r < r0 || r >= r1 {
                    continue;
                }
                let mut acc = [0.0f32; 8];
                let mut acc_dyn = if m > 8 { vec![0.0f32; m] } else { Vec::new() };
                let acc_sl: &mut [f32] = if m <= 8 { &mut acc[..m] } else { &mut acc_dyn[..m] };
                for i in 0..nb {
                    let blk = &*grp.add(i);
                    let d = f16_to_f32(blk.d[k]);
                    let dmin = f16_to_f32(blk.dmin[k]);
                    let scales = &blk.scales[k];
                    let q2 = &blk.q2[k];

                    let mut w_unpacked = [0u8; QK_K];
                    for q in 0..4 {
                        let sh = q * 2;
                        let base = q * 64;
                        for j in 0..64 {
                            w_unpacked[base + j] = (q2[j] >> sh) & 3;
                        }
                    }
                    for t in 0..m {
                        let yb = &*y_packed.add(i * m + t);
                        let mut isum = 0i32;
                        let mut summs = 0i32;
                        for is in 0..16 {
                            let sc = (scales[is] & 0x0F) as i32;
                            let mn = (scales[is] >> 4) as i32;
                            summs += mn * (yb.bsums[is] as i32);
                            let base = is * 16;
                            let mut sub = 0i32;
                            for l in 0..16 {
                                sub += (w_unpacked[base + l] as i32) * (yb.qs[base + l] as i32);
                            }
                            isum += sc * sub;
                        }
                        acc_sl[t] += yb.d * (d * (isum as f32) - dmin * (summs as f32));
                    }
                }
                let local_r = r - r0;
                for t in 0..m {
                    *out_local.add(t * out_stride + local_r) = acc_sl[t];
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod q2k_r4_avx512 {
    use super::{BlockQ2KR4, Q2K_SHUF_SC01, Q2K_SHUF_SC23};
    use crate::quants::BlockQ8K;
    use core::arch::x86_64::*;

    #[repr(align(64))]
    struct Align64([u8; 64]);

    static LANE_OFF_LUT4: Align64 = Align64([
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
        8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
        12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
    ]);

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
    #[inline]
    fn hsum1_ymm_i32(v: __m256i) -> i32 {
        let x = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        let x = _mm_add_epi32(x, _mm_shuffle_epi32(x, 0x4E));
        let x = _mm_add_epi32(x, _mm_shuffle_epi32(x, 0xB1));
        _mm_cvtsi128_si32(x)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
    #[inline]
    fn hsum4_ymm_i32(v0: __m256i, v1: __m256i, v2: __m256i, v3: __m256i) -> __m128i {
        let t0 = _mm256_unpacklo_epi32(v0, v1);
        let t1 = _mm256_unpackhi_epi32(v0, v1);
        let t2 = _mm256_unpacklo_epi32(v2, v3);
        let t3 = _mm256_unpackhi_epi32(v2, v3);
        let s01 = _mm256_add_epi32(t0, t1);
        let s23 = _mm256_add_epi32(t2, t3);
        let lo = _mm256_unpacklo_epi64(s01, s23);
        let hi = _mm256_unpackhi_epi64(s01, s23);
        let y = _mm256_add_epi32(lo, hi);
        _mm_add_epi32(_mm256_castsi256_si128(y), _mm256_extracti128_si256(y, 1))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
    #[inline]
    fn fold512_to_256(v: __m512i) -> __m256i {
        _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
    #[inline]
    fn hsum4_zmm_i32(v0: __m512i, v1: __m512i, v2: __m512i, v3: __m512i) -> __m128i {
        hsum4_ymm_i32(
            fold512_to_256(v0),
            fold512_to_256(v1),
            fold512_to_256(v2),
            fold512_to_256(v3),
        )
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
    #[inline]
    fn transpose4_ps(r0: __m128, r1: __m128, r2: __m128, r3: __m128) -> (__m128, __m128, __m128, __m128) {
        let t0 = _mm_unpacklo_ps(r0, r1);
        let t1 = _mm_unpacklo_ps(r2, r3);
        let t2 = _mm_unpackhi_ps(r0, r1);
        let t3 = _mm_unpackhi_ps(r2, r3);
        (
            _mm_movelh_ps(t0, t1),
            _mm_movehl_ps(t1, t0),
            _mm_movelh_ps(t2, t3),
            _mm_movehl_ps(t3, t2),
        )
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
    #[inline]
    // SAFETY: caller ensures dst_tok has writable space for [0..r1 - r0) f32 outputs.
    unsafe fn store_group4(
        vals: __m128,
        r_base: usize,
        r0: usize,
        r1: usize,
        dst_tok: *mut f32,
    ) {
        // SAFETY: caller guarantees dst_tok covers [0..r1 - r0) and r_base..r_base + 4 stays in bounds when guarded.
        unsafe {
            if r_base >= r0 && r_base + 4 <= r1 {
                _mm_storeu_ps(dst_tok.add(r_base - r0), vals);
            } else {
                let mut tmp = [0.0f32; 4];
                _mm_storeu_ps(tmp.as_mut_ptr(), vals);
                for k in 0..4 {
                    let r = r_base + k;
                    if r >= r0 && r < r1 {
                        *dst_tok.add(r - r0) = tmp[k];
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
    #[inline]
    // SAFETY: caller ensures grp and end_ptr bound a valid BlockQ2KR4 allocation.
    unsafe fn prefetch_q2k_r4_next_dist<const DIST: usize>(
        grp: *const BlockQ2KR4,
        end_ptr: *const BlockQ2KR4,
        i: usize,
    ) {
        // SAFETY: caller guarantees grp..end_ptr is a valid BlockQ2KR4 allocation so prefetch addresses are bounded.
        unsafe {
            let pf = grp.add(i + DIST);
            if pf < end_ptr {
                let p = pf as *const i8;
                _mm_prefetch(p, _MM_HINT_T0);
                _mm_prefetch(p.add(64), _MM_HINT_T0);
                _mm_prefetch(p.add(128), _MM_HINT_T0);
                _mm_prefetch(p.add(192), _MM_HINT_T0);
                _mm_prefetch(p.add(256), _MM_HINT_T0);
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
    // SAFETY: caller ensures AVX-512 VNNI/F16C/FMA support and valid r4_ptr/y/out_local ranges for [r0..r1).
    pub unsafe fn matmul_q2_k_r4_m1(
        r4_ptr: *const BlockQ2KR4,
        nb: usize,
        r0: usize,
        r1: usize,
        y: *const BlockQ8K,
        out_local: *mut f32,
    ) {
        let mask3 = _mm512_set1_epi8(3);
        let mask_lo4 = _mm_set1_epi8(0x0F);
        let zero = _mm512_setzero_si512();
        let rg_start = r0 >> 2;
        let rg_end = (r1 + 3) >> 2;
        // SAFETY: caller guarantees AVX-512 VNNI/F16C/FMA support and valid r4_ptr/y/out_local spans for [r0..r1).
        unsafe {
            let shuf_sc01 = _mm512_loadu_si512(Q2K_SHUF_SC01.as_ptr() as *const _);
            let shuf_sc23 = _mm512_loadu_si512(Q2K_SHUF_SC23.as_ptr() as *const _);
            let end_ptr = r4_ptr.add(rg_end * nb);
            for rg in rg_start..rg_end {
                let grp = r4_ptr.add(rg * nb);
                let mut acc = _mm_setzero_ps();
                for i in 0..nb {
                    let blk = &*grp.add(i);
                    prefetch_q2k_r4_next_dist::<4>(grp, end_ptr, i);
                    let yb = &*y.add(i);
                    let yptr = yb.qs.as_ptr();
                    let y0 = _mm512_loadu_si512(yptr as *const _);
                    let y1 = _mm512_loadu_si512(yptr.add(64) as *const _);
                    let y2 = _mm512_loadu_si512(yptr.add(128) as *const _);
                    let y3 = _mm512_loadu_si512(yptr.add(192) as *const _);
                    let bs = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);

                    let mut sv = [zero; 4];
                    let mut mv = [_mm256_setzero_si256(); 4];
                    for k in 0..4 {
                        let q_all = _mm512_loadu_si512(blk.q2[k].as_ptr() as *const _);
                        let sc_raw = _mm_loadu_si128(blk.scales[k].as_ptr() as *const __m128i);
                        let sc_lo = _mm_and_si128(sc_raw, mask_lo4);
                        let sc_hi = _mm_and_si128(_mm_srli_epi16(sc_raw, 4), mask_lo4);
                        let sc_bcast = _mm512_broadcast_i32x4(sc_lo);
                        let sc01 = _mm512_shuffle_epi8(sc_bcast, shuf_sc01);
                        let sc23 = _mm512_shuffle_epi8(sc_bcast, shuf_sc23);

                        let u0 = _mm512_and_si512(q_all, mask3);
                        let u1 = _mm512_and_si512(_mm512_srli_epi16(q_all, 2), mask3);
                        let u2 = _mm512_and_si512(_mm512_srli_epi16(q_all, 4), mask3);
                        let u3 = _mm512_and_si512(_mm512_srli_epi16(q_all, 6), mask3);

                        let dp0 = crate::cpu_iq::dpbusd_epi32(zero, u0, y0);
                        let dp1 = crate::cpu_iq::dpbusd_epi32(zero, u1, y1);
                        let dp2 = crate::cpu_iq::dpbusd_epi32(zero, u2, y2);
                        let dp3 = crate::cpu_iq::dpbusd_epi32(zero, u3, y3);

                        let p01 = _mm512_packs_epi32(dp0, dp1);
                        let p23 = _mm512_packs_epi32(dp2, dp3);
                        sv[k] = _mm512_add_epi32(
                            _mm512_madd_epi16(p01, sc01),
                            _mm512_madd_epi16(p23, sc23),
                        );
                        mv[k] = _mm256_madd_epi16(_mm256_cvtepu8_epi16(sc_hi), bs);
                    }

                    let isum4 = hsum4_zmm_i32(sv[0], sv[1], sv[2], sv[3]);
                    let summs4 = hsum4_ymm_i32(mv[0], mv[1], mv[2], mv[3]);
                    let vd = _mm_cvtph_ps(_mm_loadl_epi64(blk.d.as_ptr() as *const __m128i));
                    let vdmin = _mm_cvtph_ps(_mm_loadl_epi64(blk.dmin.as_ptr() as *const __m128i));
                    let term = _mm_fnmadd_ps(
                        vdmin,
                        _mm_cvtepi32_ps(summs4),
                        _mm_mul_ps(vd, _mm_cvtepi32_ps(isum4)),
                    );
                    acc = _mm_fmadd_ps(_mm_set1_ps(yb.d), term, acc);
                }
                store_group4(acc, rg << 2, r0, r1, out_local);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: caller ensures AVX-512 VNNI/F16C/FMA target features and valid 2-token y_blk pointer.
    unsafe fn eval_q2k_r4_row_mt_m2<const K: usize>(
        blk: &BlockQ2KR4,
        y_blk: *const BlockQ8K,
        vd4: __m128,
        vdmin4: __m128,
        d_lo: __m128,
        mask3: __m512i,
        shuf_sc01: __m512i,
        shuf_sc23: __m512i,
        mask_lo4: __m128i,
        sum_lo: &mut __m128,
    ) {
        let zero = _mm512_setzero_si512();
        let zero256 = _mm256_setzero_si256();
        // SAFETY: caller guarantees AVX-512 VNNI support and y_blk covers 2 valid BlockQ8K entries.
        unsafe {
            let q_all = _mm512_loadu_si512(blk.q2[K].as_ptr() as *const _);
            let sc_raw = _mm_loadu_si128(blk.scales[K].as_ptr() as *const __m128i);
            let sc_lo = _mm_and_si128(sc_raw, mask_lo4);
            let sc_hi = _mm_and_si128(_mm_srli_epi16(sc_raw, 4), mask_lo4);
            let sc_bcast = _mm512_broadcast_i32x4(sc_lo);
            let sc01 = _mm512_shuffle_epi8(sc_bcast, shuf_sc01);
            let sc23 = _mm512_shuffle_epi8(sc_bcast, shuf_sc23);

            let u0 = _mm512_and_si512(q_all, mask3);
            let u1 = _mm512_and_si512(_mm512_srli_epi16(q_all, 2), mask3);
            let u2 = _mm512_and_si512(_mm512_srli_epi16(q_all, 4), mask3);
            let u3 = _mm512_and_si512(_mm512_srli_epi16(q_all, 6), mask3);

            let yp0 = (*y_blk).qs.as_ptr();
            let dp00 = crate::cpu_iq::dpbusd_epi32(zero, u0, _mm512_loadu_si512(yp0 as *const _));
            let dp01 = crate::cpu_iq::dpbusd_epi32(zero, u1, _mm512_loadu_si512(yp0.add(64) as *const _));
            let dp02 = crate::cpu_iq::dpbusd_epi32(zero, u2, _mm512_loadu_si512(yp0.add(128) as *const _));
            let dp03 = crate::cpu_iq::dpbusd_epi32(zero, u3, _mm512_loadu_si512(yp0.add(192) as *const _));
            let acc0 = _mm512_add_epi32(
                _mm512_madd_epi16(_mm512_packs_epi32(dp00, dp01), sc01),
                _mm512_madd_epi16(_mm512_packs_epi32(dp02, dp03), sc23),
            );

            let yp1 = (*y_blk.add(1)).qs.as_ptr();
            let dp10 = crate::cpu_iq::dpbusd_epi32(zero, u0, _mm512_loadu_si512(yp1 as *const _));
            let dp11 = crate::cpu_iq::dpbusd_epi32(zero, u1, _mm512_loadu_si512(yp1.add(64) as *const _));
            let dp12 = crate::cpu_iq::dpbusd_epi32(zero, u2, _mm512_loadu_si512(yp1.add(128) as *const _));
            let dp13 = crate::cpu_iq::dpbusd_epi32(zero, u3, _mm512_loadu_si512(yp1.add(192) as *const _));
            let acc1 = _mm512_add_epi32(
                _mm512_madd_epi16(_mm512_packs_epi32(dp10, dp11), sc01),
                _mm512_madd_epi16(_mm512_packs_epi32(dp12, dp13), sc23),
            );

            let tot_sv_lo = hsum4_zmm_i32(acc0, acc1, zero, zero);
            let mins_i16 = _mm256_cvtepu8_epi16(sc_hi);
            let mv0 = _mm256_madd_epi16(mins_i16, _mm256_loadu_si256((*y_blk).bsums.as_ptr() as *const __m256i));
            let mv1 = _mm256_madd_epi16(mins_i16, _mm256_loadu_si256((*y_blk.add(1)).bsums.as_ptr() as *const __m256i));
            let tot_mv_lo = hsum4_ymm_i32(mv0, mv1, zero256, zero256);

            let vd_k = match K {
                0 => _mm_shuffle_ps(vd4, vd4, 0x00),
                1 => _mm_shuffle_ps(vd4, vd4, 0x55),
                2 => _mm_shuffle_ps(vd4, vd4, 0xAA),
                _ => _mm_shuffle_ps(vd4, vd4, 0xFF),
            };
            let vdmin_k = match K {
                0 => _mm_shuffle_ps(vdmin4, vdmin4, 0x00),
                1 => _mm_shuffle_ps(vdmin4, vdmin4, 0x55),
                2 => _mm_shuffle_ps(vdmin4, vdmin4, 0xAA),
                _ => _mm_shuffle_ps(vdmin4, vdmin4, 0xFF),
            };
            let term_lo = _mm_fnmadd_ps(
                vdmin_k,
                _mm_cvtepi32_ps(tot_mv_lo),
                _mm_mul_ps(vd_k, _mm_cvtepi32_ps(tot_sv_lo)),
            );
            *sum_lo = _mm_fmadd_ps(d_lo, term_lo, *sum_lo);
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: caller ensures AVX-512 VNNI/F16C/FMA target features and valid M-token y_blk pointer.
    unsafe fn eval_q2k_r4_row_mt_lut4<const M: usize, const K: usize>(
        blk: &BlockQ2KR4,
        y_blk: *const BlockQ8K,
        vd4: __m128,
        vdmin4: __m128,
        d_lo: __m128,
        d_hi: __m128,
        mask3: __m512i,
        lane_off: __m512i,
        mult_lut4: __m512i,
        mask_lo4: __m128i,
        sum_lo: &mut __m128,
        sum_hi: &mut __m128,
    ) {
        let zero = _mm512_setzero_si512();
        let zero256 = _mm256_setzero_si256();
        // SAFETY: caller guarantees AVX-512 VNNI support and y_blk covers M valid BlockQ8K entries.
        unsafe {
            let q_all = _mm512_loadu_si512(blk.q2[K].as_ptr() as *const _);
            let sc_raw = _mm_loadu_si128(blk.scales[K].as_ptr() as *const __m128i);
            let sc_lo = _mm_and_si128(sc_raw, mask_lo4);
            let sc_hi = _mm_and_si128(_mm_srli_epi16(sc_raw, 4), mask_lo4);
            let lut_all = _mm512_mullo_epi32(_mm512_cvtepu8_epi32(sc_lo), mult_lut4);

            let mut acc = [zero; 8];
            let lut0 = _mm512_shuffle_i32x4::<0x00>(lut_all, lut_all);
            let ws0 = _mm512_shuffle_epi8(
                lut0,
                _mm512_ternarylogic_epi32::<0xEA>(q_all, mask3, lane_off),
            );
            for t in 0..M {
                let yp = (*y_blk.add(t)).qs.as_ptr();
                acc[t] = crate::cpu_iq::dpbusd_epi32(zero, ws0, _mm512_loadu_si512(yp as *const _));
            }
            let lut1 = _mm512_shuffle_i32x4::<0x55>(lut_all, lut_all);
            let ws1 = _mm512_shuffle_epi8(
                lut1,
                _mm512_ternarylogic_epi32::<0xEA>(_mm512_srli_epi16(q_all, 2), mask3, lane_off),
            );
            for t in 0..M {
                let yp = (*y_blk.add(t)).qs.as_ptr().add(64);
                acc[t] = crate::cpu_iq::dpbusd_epi32(acc[t], ws1, _mm512_loadu_si512(yp as *const _));
            }
            let lut2 = _mm512_shuffle_i32x4::<0xAA>(lut_all, lut_all);
            let ws2 = _mm512_shuffle_epi8(
                lut2,
                _mm512_ternarylogic_epi32::<0xEA>(_mm512_srli_epi16(q_all, 4), mask3, lane_off),
            );
            for t in 0..M {
                let yp = (*y_blk.add(t)).qs.as_ptr().add(128);
                acc[t] = crate::cpu_iq::dpbusd_epi32(acc[t], ws2, _mm512_loadu_si512(yp as *const _));
            }
            let lut3 = _mm512_shuffle_i32x4::<0xFF>(lut_all, lut_all);
            let ws3 = _mm512_shuffle_epi8(
                lut3,
                _mm512_ternarylogic_epi32::<0xEA>(_mm512_srli_epi16(q_all, 6), mask3, lane_off),
            );
            for t in 0..M {
                let yp = (*y_blk.add(t)).qs.as_ptr().add(192);
                acc[t] = crate::cpu_iq::dpbusd_epi32(acc[t], ws3, _mm512_loadu_si512(yp as *const _));
            }

            let tot_sv_lo = hsum4_zmm_i32(
                acc[0],
                acc[1],
                acc[2],
                if M > 3 { acc[3] } else { zero },
            );
            let mins_i16 = _mm256_cvtepu8_epi16(sc_hi);
            let mv0 = _mm256_madd_epi16(mins_i16, _mm256_loadu_si256((*y_blk).bsums.as_ptr() as *const __m256i));
            let mv1 = _mm256_madd_epi16(mins_i16, _mm256_loadu_si256((*y_blk.add(1)).bsums.as_ptr() as *const __m256i));
            let mv2 = _mm256_madd_epi16(mins_i16, _mm256_loadu_si256((*y_blk.add(2)).bsums.as_ptr() as *const __m256i));
            let mv3 = if M > 3 {
                _mm256_madd_epi16(mins_i16, _mm256_loadu_si256((*y_blk.add(3)).bsums.as_ptr() as *const __m256i))
            } else {
                zero256
            };
            let tot_mv_lo = hsum4_ymm_i32(mv0, mv1, mv2, mv3);

            let vd_k = match K {
                0 => _mm_shuffle_ps(vd4, vd4, 0x00),
                1 => _mm_shuffle_ps(vd4, vd4, 0x55),
                2 => _mm_shuffle_ps(vd4, vd4, 0xAA),
                _ => _mm_shuffle_ps(vd4, vd4, 0xFF),
            };
            let vdmin_k = match K {
                0 => _mm_shuffle_ps(vdmin4, vdmin4, 0x00),
                1 => _mm_shuffle_ps(vdmin4, vdmin4, 0x55),
                2 => _mm_shuffle_ps(vdmin4, vdmin4, 0xAA),
                _ => _mm_shuffle_ps(vdmin4, vdmin4, 0xFF),
            };
            let term_lo = _mm_fnmadd_ps(
                vdmin_k,
                _mm_cvtepi32_ps(tot_mv_lo),
                _mm_mul_ps(vd_k, _mm_cvtepi32_ps(tot_sv_lo)),
            );
            *sum_lo = _mm_fmadd_ps(d_lo, term_lo, *sum_lo);

            if M == 5 {
                let sv4 = hsum1_ymm_i32(fold512_to_256(acc[4]));
                let mv4_v = _mm256_madd_epi16(
                    mins_i16,
                    _mm256_loadu_si256((*y_blk.add(4)).bsums.as_ptr() as *const __m256i),
                );
                let mv4 = hsum1_ymm_i32(mv4_v);
                let z_ps = _mm_setzero_ps();
                let term4 = _mm_fnmadd_ss(
                    vdmin_k,
                    _mm_cvtsi32_ss(z_ps, mv4),
                    _mm_mul_ss(vd_k, _mm_cvtsi32_ss(z_ps, sv4)),
                );
                *sum_hi = _mm_fmadd_ss(d_hi, term4, *sum_hi);
            } else if M > 5 {
                let tot_sv_hi = hsum4_zmm_i32(
                    acc[4],
                    acc[5],
                    if M > 6 { acc[6] } else { zero },
                    if M > 7 { acc[7] } else { zero },
                );
                let mv4 = _mm256_madd_epi16(mins_i16, _mm256_loadu_si256((*y_blk.add(4)).bsums.as_ptr() as *const __m256i));
                let mv5 = _mm256_madd_epi16(mins_i16, _mm256_loadu_si256((*y_blk.add(5)).bsums.as_ptr() as *const __m256i));
                let mv6 = if M > 6 {
                    _mm256_madd_epi16(mins_i16, _mm256_loadu_si256((*y_blk.add(6)).bsums.as_ptr() as *const __m256i))
                } else {
                    zero256
                };
                let mv7 = if M > 7 {
                    _mm256_madd_epi16(mins_i16, _mm256_loadu_si256((*y_blk.add(7)).bsums.as_ptr() as *const __m256i))
                } else {
                    zero256
                };
                let tot_mv_hi = hsum4_ymm_i32(mv4, mv5, mv6, mv7);
                let term_hi = _mm_fnmadd_ps(
                    vdmin_k,
                    _mm_cvtepi32_ps(tot_mv_hi),
                    _mm_mul_ps(vd_k, _mm_cvtepi32_ps(tot_sv_hi)),
                );
                *sum_hi = _mm_fmadd_ps(d_hi, term_hi, *sum_hi);
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
    // SAFETY: caller ensures AVX-512 VNNI/F16C/FMA support and valid r4_ptr/y_packed/out_local ranges for [r0..r1) and M tokens.
    pub unsafe fn matmul_q2_k_r4_mt<const M: usize>(
        r4_ptr: *const BlockQ2KR4,
        nb: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8K,
        out_local: *mut f32,
        out_stride: usize,
    ) {
        let mask3 = _mm512_set1_epi8(3);
        let mask_lo4 = _mm_set1_epi8(0x0F);

        let rg_start = r0 >> 2;
        let rg_end = (r1 + 3) >> 2;
        // SAFETY: caller guarantees AVX-512 VNNI/F16C/FMA support and valid r4_ptr/y_packed/out_local spans for M tokens.
        unsafe {
            let end_ptr = r4_ptr.add(rg_end * nb);
            if M == 2 {
                let shuf_sc01 = _mm512_loadu_si512(Q2K_SHUF_SC01.as_ptr() as *const _);
                let shuf_sc23 = _mm512_loadu_si512(Q2K_SHUF_SC23.as_ptr() as *const _);
                for rg in rg_start..rg_end {
                    let grp = r4_ptr.add(rg * nb);
                    let mut sum_lo = [_mm_setzero_ps(); 4];
                    for i in 0..nb {
                        let blk = &*grp.add(i);
                        prefetch_q2k_r4_next_dist::<2>(grp, end_ptr, i);
                        let y_blk = y_packed.add(i * 2);
                        let vd4 = _mm_cvtph_ps(_mm_loadl_epi64(blk.d.as_ptr() as *const __m128i));
                        let vdmin4 = _mm_cvtph_ps(_mm_loadl_epi64(blk.dmin.as_ptr() as *const __m128i));
                        let d_lo = _mm_set_ps(0.0, 0.0, (*y_blk.add(1)).d, (*y_blk).d);
                        eval_q2k_r4_row_mt_m2::<0>(
                            blk, y_blk, vd4, vdmin4, d_lo, mask3, shuf_sc01, shuf_sc23, mask_lo4, &mut sum_lo[0],
                        );
                        eval_q2k_r4_row_mt_m2::<1>(
                            blk, y_blk, vd4, vdmin4, d_lo, mask3, shuf_sc01, shuf_sc23, mask_lo4, &mut sum_lo[1],
                        );
                        eval_q2k_r4_row_mt_m2::<2>(
                            blk, y_blk, vd4, vdmin4, d_lo, mask3, shuf_sc01, shuf_sc23, mask_lo4, &mut sum_lo[2],
                        );
                        eval_q2k_r4_row_mt_m2::<3>(
                            blk, y_blk, vd4, vdmin4, d_lo, mask3, shuf_sc01, shuf_sc23, mask_lo4, &mut sum_lo[3],
                        );
                    }
                    let r_base = rg << 2;
                    let (c0, c1, _, _) = transpose4_ps(sum_lo[0], sum_lo[1], sum_lo[2], sum_lo[3]);
                    store_group4(c0, r_base, r0, r1, out_local);
                    store_group4(c1, r_base, r0, r1, out_local.add(out_stride));
                }
                return;
            }

            let lane_off = _mm512_load_si512(LANE_OFF_LUT4.0.as_ptr() as *const __m512i);
            let mult_lut4 = _mm512_set1_epi32(0x0302_0100u32 as i32);
            for rg in rg_start..rg_end {
                let grp = r4_ptr.add(rg * nb);
                let mut sum_lo = [_mm_setzero_ps(); 4];
                let mut sum_hi = [_mm_setzero_ps(); 4];
                for i in 0..nb {
                    let blk = &*grp.add(i);
                    prefetch_q2k_r4_next_dist::<2>(grp, end_ptr, i);
                    let y_blk = y_packed.add(i * M);
                    let vd4 = _mm_cvtph_ps(_mm_loadl_epi64(blk.d.as_ptr() as *const __m128i));
                    let vdmin4 = _mm_cvtph_ps(_mm_loadl_epi64(blk.dmin.as_ptr() as *const __m128i));
                    let d_lo = _mm_set_ps(
                        if M > 3 { (*y_blk.add(3)).d } else { 0.0 },
                        (*y_blk.add(2)).d,
                        (*y_blk.add(1)).d,
                        (*y_blk).d,
                    );
                    let d_hi = if M > 4 {
                        _mm_set_ps(
                            if M > 7 { (*y_blk.add(7)).d } else { 0.0 },
                            if M > 6 { (*y_blk.add(6)).d } else { 0.0 },
                            if M > 5 { (*y_blk.add(5)).d } else { 0.0 },
                            (*y_blk.add(4)).d,
                        )
                    } else {
                        _mm_setzero_ps()
                    };

                    eval_q2k_r4_row_mt_lut4::<M, 0>(
                        blk, y_blk, vd4, vdmin4, d_lo, d_hi, mask3, lane_off, mult_lut4, mask_lo4, &mut sum_lo[0], &mut sum_hi[0],
                    );
                    eval_q2k_r4_row_mt_lut4::<M, 1>(
                        blk, y_blk, vd4, vdmin4, d_lo, d_hi, mask3, lane_off, mult_lut4, mask_lo4, &mut sum_lo[1], &mut sum_hi[1],
                    );
                    eval_q2k_r4_row_mt_lut4::<M, 2>(
                        blk, y_blk, vd4, vdmin4, d_lo, d_hi, mask3, lane_off, mult_lut4, mask_lo4, &mut sum_lo[2], &mut sum_hi[2],
                    );
                    eval_q2k_r4_row_mt_lut4::<M, 3>(
                        blk, y_blk, vd4, vdmin4, d_lo, d_hi, mask3, lane_off, mult_lut4, mask_lo4, &mut sum_lo[3], &mut sum_hi[3],
                    );
                }
                let r_base = rg << 2;
                let (c0, c1, c2, c3) = transpose4_ps(sum_lo[0], sum_lo[1], sum_lo[2], sum_lo[3]);
                store_group4(c0, r_base, r0, r1, out_local);
                store_group4(c1, r_base, r0, r1, out_local.add(out_stride));
                store_group4(c2, r_base, r0, r1, out_local.add(2 * out_stride));
                if M > 3 {
                    store_group4(c3, r_base, r0, r1, out_local.add(3 * out_stride));
                }
                if M > 4 {
                    let (c4, c5, c6, c7) = transpose4_ps(sum_hi[0], sum_hi[1], sum_hi[2], sum_hi[3]);
                    store_group4(c4, r_base, r0, r1, out_local.add(4 * out_stride));
                    if M > 5 {
                        store_group4(c5, r_base, r0, r1, out_local.add(5 * out_stride));
                    }
                    if M > 6 {
                        store_group4(c6, r_base, r0, r1, out_local.add(6 * out_stride));
                    }
                    if M > 7 {
                        store_group4(c7, r_base, r0, r1, out_local.add(7 * out_stride));
                    }
                }
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
// SAFETY: caller ensures r4_ptr, y_packed, and out_local are valid for rows [r0..r1), nb blocks, and m tokens with out_stride.
pub unsafe fn matmul_q2_k_r4_packed_slice(
    r4_ptr: *const BlockQ2KR4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8K,
    m: usize,
    out_local: *mut f32,
    out_stride: usize,
) {
    if r0 >= r1 || m == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni_cached() {
        // SAFETY: has_avx512_vnni_cached() verified AVX-512 VNNI support and caller guarantees valid buffer spans.
        unsafe {
            match m {
                1 => q2k_r4_avx512::matmul_q2_k_r4_m1(r4_ptr, nb, r0, r1, y_packed, out_local),
                2 => q2k_r4_avx512::matmul_q2_k_r4_mt::<2>(r4_ptr, nb, r0, r1, y_packed, out_local, out_stride),
                3 => q2k_r4_avx512::matmul_q2_k_r4_mt::<3>(r4_ptr, nb, r0, r1, y_packed, out_local, out_stride),
                4 => q2k_r4_avx512::matmul_q2_k_r4_mt::<4>(r4_ptr, nb, r0, r1, y_packed, out_local, out_stride),
                5 => q2k_r4_avx512::matmul_q2_k_r4_mt::<5>(r4_ptr, nb, r0, r1, y_packed, out_local, out_stride),
                6 => q2k_r4_avx512::matmul_q2_k_r4_mt::<6>(r4_ptr, nb, r0, r1, y_packed, out_local, out_stride),
                7 => q2k_r4_avx512::matmul_q2_k_r4_mt::<7>(r4_ptr, nb, r0, r1, y_packed, out_local, out_stride),
                8 => q2k_r4_avx512::matmul_q2_k_r4_mt::<8>(r4_ptr, nb, r0, r1, y_packed, out_local, out_stride),
                _ => matmul_q2_k_r4_scalar(r4_ptr, nb, r0, r1, y_packed, m, out_local, out_stride),
            }
        }
        return;
    }
    // SAFETY: caller guarantees valid r4_ptr, y_packed, and out_local spans for [r0..r1) and m tokens.
    unsafe {
        matmul_q2_k_r4_scalar(r4_ptr, nb, r0, r1, y_packed, m, out_local, out_stride);
    }
}

pub fn repack_q2_k_r4_safe(raw: &[u8], nrows: usize, nb: usize) -> Vec<BlockQ2KR4> {
    let need = nrows
        .checked_mul(nb)
        .and_then(|v| v.checked_mul(BLOCK_Q2_K_BYTES))
        .expect("repack_q2_k_r4_safe size overflow");
    assert!(
        raw.len() >= need,
        "repack_q2_k_r4_safe raw len {} < {need}",
        raw.len()
    );
    let ng = r4_n_groups(nrows);
    let mut r4 = vec![BlockQ2KR4::default(); ng * nb];
    // SAFETY: raw length verified >= nrows * nb * BLOCK_Q2_K_BYTES and r4 has ng * nb writable slots.
    unsafe {
        repack_q2_k_r4_range(raw, nrows, nb, r4.as_mut_ptr(), 0, ng);
    }
    r4
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_q2_k_r4_packed_safe(
    r4: &[BlockQ2KR4],
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: &[BlockQ8K],
    m: usize,
    out: &mut [f32],
    out_stride: usize,
) {
    assert!(r0 <= r1);
    if r0 == r1 || m == 0 {
        return;
    }
    let need_r4 = r4_n_groups(r1).checked_mul(nb).expect("r4 len overflow");
    assert!(r4.len() >= need_r4, "r4 len {} < {need_r4}", r4.len());
    let need_y = nb.checked_mul(m).expect("y_packed len overflow");
    assert!(
        y_packed.len() >= need_y,
        "y_packed len {} < {need_y}",
        y_packed.len()
    );
    let local_rows = r1 - r0;
    let need_out = (m - 1)
        .checked_mul(out_stride)
        .and_then(|v| v.checked_add(local_rows))
        .expect("out len overflow");
    assert!(out.len() >= need_out, "out len {} < {need_out}", out.len());
    // SAFETY: All r4, y_packed, and output slice bounds are asserted above.
    unsafe {
        matmul_q2_k_r4_packed_slice(
            r4.as_ptr(),
            nb,
            r0,
            r1,
            y_packed.as_ptr(),
            m,
            out.as_mut_ptr(),
            out_stride,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_q2_k_r4_scalar_safe(
    r4: &[BlockQ2KR4],
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: &[BlockQ8K],
    m: usize,
    out: &mut [f32],
    out_stride: usize,
) {
    assert!(r0 <= r1);
    if r0 == r1 || m == 0 {
        return;
    }
    let need_r4 = r4_n_groups(r1).checked_mul(nb).expect("r4 len overflow");
    assert!(r4.len() >= need_r4, "r4 len {} < {need_r4}", r4.len());
    let need_y = nb.checked_mul(m).expect("y_packed len overflow");
    assert!(
        y_packed.len() >= need_y,
        "y_packed len {} < {need_y}",
        y_packed.len()
    );
    let local_rows = r1 - r0;
    let need_out = (m - 1)
        .checked_mul(out_stride)
        .and_then(|v| v.checked_add(local_rows))
        .expect("out len overflow");
    assert!(out.len() >= need_out, "out len {} < {need_out}", out.len());
    // SAFETY: All r4, y_packed, and output slice bounds are asserted above.
    unsafe {
        matmul_q2_k_r4_scalar(
            r4.as_ptr(),
            nb,
            r0,
            r1,
            y_packed.as_ptr(),
            m,
            out.as_mut_ptr(),
            out_stride,
        );
    }
}
