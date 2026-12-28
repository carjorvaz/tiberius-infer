pub const R16_ROWS: usize = 16;
pub const R16_QK: usize = 32;
pub const R16_QUADS: usize = 8;
pub const R16_MAX_Y_BATCH: usize = 8;

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockQ8_0R16 {
    pub qs: [[u32; R16_ROWS]; R16_QUADS],
    pub d: [f32; R16_ROWS],
}

impl Default for BlockQ8_0R16 {
    fn default() -> Self {
        Self {
            qs: [[0u32; R16_ROWS]; R16_QUADS],
            d: [0.0f32; R16_ROWS],
        }
    }
}

const _: () = assert!(core::mem::size_of::<BlockQ8_0R16>() == 576);
const _: () = assert!(core::mem::align_of::<BlockQ8_0R16>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct R16ActBlock {
    pub d: f32,
    pub sum_q: i32,
    pub qs: [i8; R16_QK],
}

impl Default for R16ActBlock {
    fn default() -> Self {
        Self {
            d: 0.0,
            sum_q: 0,
            qs: [0; R16_QK],
        }
    }
}

const _: () = assert!(core::mem::size_of::<R16ActBlock>() == 40);

#[allow(clippy::too_many_arguments)]
fn validate_strip_args(
    strip: &[BlockQ8_0R16],
    nb: usize,
    y_rows: &[R16ActBlock],
    m: usize,
    out: &[f32],
    out_stride: usize,
    row_off: usize,
    row_count: usize,
) -> Result<(), String> {
    if row_count > R16_ROWS {
        return Err(format!("R16 row_count={row_count} > {R16_ROWS}"));
    }
    if row_off
        .checked_add(row_count)
        .map_or(true, |end| end > out_stride)
    {
        return Err(format!(
            "R16 row_off={row_off} + row_count={row_count} exceeds out_stride={out_stride}"
        ));
    }
    if strip.len() < nb {
        return Err(format!("R16 strip len {} < nb {nb}", strip.len()));
    }
    let need_y = m
        .checked_mul(nb)
        .ok_or_else(|| "R16 y_rows len overflow".to_string())?;
    if y_rows.len() < need_y {
        return Err(format!("R16 y_rows len {} < required {need_y}", y_rows.len()));
    }
    if m > 0 {
        let need_out = (m - 1)
            .checked_mul(out_stride)
            .and_then(|v| v.checked_add(row_off + row_count))
            .ok_or_else(|| "R16 out len overflow".to_string())?;
        if out.len() < need_out {
            return Err(format!("R16 out len {} < required {need_out}", out.len()));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn q8_0_r16_gemm_strip_scalar(
    strip: &[BlockQ8_0R16],
    nb: usize,
    y_rows: &[R16ActBlock],
    m: usize,
    out: &mut [f32],
    out_stride: usize,
    row_off: usize,
    row_count: usize,
) -> Result<(), String> {
    if m == 0 || row_count == 0 {
        return Ok(());
    }
    validate_strip_args(strip, nb, y_rows, m, out, out_stride, row_off, row_count)?;
    for t in 0..m {
        let yt = &y_rows[t * nb..(t + 1) * nb];
        let mut acc = [0.0f32; R16_ROWS];
        for ib in 0..nb {
            let blk = &strip[ib];
            let yb = &yt[ib];
            let bias = -128i32.wrapping_mul(yb.sum_q);
            let mut sumi = [bias; R16_ROWS];
            for j in 0..R16_QUADS {
                let y0 = yb.qs[j * 4] as i32;
                let y1 = yb.qs[j * 4 + 1] as i32;
                let y2 = yb.qs[j * 4 + 2] as i32;
                let y3 = yb.qs[j * 4 + 3] as i32;
                let qrow = &blk.qs[j];
                for r in 0..row_count {
                    let w = qrow[r];
                    let w0 = (w & 0xff) as i32;
                    let w1 = ((w >> 8) & 0xff) as i32;
                    let w2 = ((w >> 16) & 0xff) as i32;
                    let w3 = ((w >> 24) & 0xff) as i32;
                    sumi[r] = sumi[r].wrapping_add(w0 * y0 + w1 * y1 + w2 * y2 + w3 * y3);
                }
            }
            for r in 0..row_count {
                acc[r] = (blk.d[r] * yb.d).mul_add(sumi[r] as f32, acc[r]);
            }
        }
        let dst = &mut out[t * out_stride + row_off..t * out_stride + row_off + row_count];
        dst.copy_from_slice(&acc[..row_count]);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn q8_0_r16_gemm_strip(
    strip: &[BlockQ8_0R16],
    nb: usize,
    y_rows: &[R16ActBlock],
    m: usize,
    out: &mut [f32],
    out_stride: usize,
    row_off: usize,
    row_count: usize,
) -> Result<(), String> {
    if m == 0 || row_count == 0 {
        return Ok(());
    }
    validate_strip_args(strip, nb, y_rows, m, out, out_stride, row_off, row_count)?;

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if crate::moe_pool::has_cascadelake_vnni() {
        // SAFETY: has_cascadelake_vnni verifies Cascade Lake AVX-512BW+VNNI and all slice bounds were validated above.
        unsafe {
            avx512::dispatch_r16_strip(
                strip.as_ptr(),
                nb,
                y_rows.as_ptr(),
                m,
                out.as_mut_ptr(),
                out_stride,
                row_off,
                row_count,
            );
        }
        return Ok(());
    }

    q8_0_r16_gemm_strip_scalar(
        strip, nb, y_rows, m, out, out_stride, row_off, row_count,
    )
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx512 {
    use core::arch::x86_64::*;

    use super::{BlockQ8_0R16, R16ActBlock, R16_MAX_Y_BATCH, R16_QUADS, R16_ROWS};

    #[cfg_attr(
        all(target_feature = "avx512f", target_feature = "avx512vnni"),
        inline(always)
    )]
    #[cfg_attr(
        not(all(target_feature = "avx512f", target_feature = "avx512vnni")),
        target_feature(enable = "avx512f,avx512vnni"),
        inline
    )]
    // SAFETY: Caller ensures Cascade Lake AVX-512F and AVX-512 VNNI support.
    unsafe fn dpbusd_epi32(mut acc: __m512i, a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: AVX-512F + AVX-512 VNNI verified by caller.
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

    #[inline(always)]
    fn read_y_quad_i32(yb: &R16ActBlock, j: usize) -> i32 {
        let base = j * 4;
        i32::from_le_bytes([
            yb.qs[base] as u8,
            yb.qs[base + 1] as u8,
            yb.qs[base + 2] as u8,
            yb.qs[base + 3] as u8,
        ])
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees Cascade Lake AVX-512BW+VNNI, NRC_Y in 1..=8, and valid strip/y/out bounds.
    unsafe fn q8_0_r16_gemm_chunk_avx512<const NRC_Y: usize>(
        strip: *const BlockQ8_0R16,
        nb: usize,
        y_sub: *const R16ActBlock,
        out_sub: *mut f32,
        out_stride: usize,
        row_off: usize,
        row_count: usize,
    ) {
        // SAFETY: Caller validated strip[0..nb], y_sub[0..NRC_Y*nb], and out_sub[0..NRC_Y*out_stride].
        unsafe {
            let pf_mode = crate::prefetch::active_cpu_prefetch_mode().resolve_for_m(NRC_Y);
            let mut acc = [_mm512_setzero_ps(); NRC_Y];
            for ib in 0..nb {
                let blk = &*strip.add(ib);
                if ib + 2 < nb {
                    match pf_mode {
                        crate::prefetch::CpuPrefetchMode::T0 => {
                            _mm_prefetch(strip.add(ib + 2) as *const i8, _MM_HINT_T0);
                        }
                        crate::prefetch::CpuPrefetchMode::Nta => {
                            _mm_prefetch(strip.add(ib + 2) as *const i8, _MM_HINT_NTA);
                        }
                        crate::prefetch::CpuPrefetchMode::Auto
                        | crate::prefetch::CpuPrefetchMode::None => {}
                    }
                }
                let mut y_ptrs = [y_sub; NRC_Y];
                let mut sumi = [_mm512_setzero_si512(); NRC_Y];
                for iy in 0..NRC_Y {
                    let yp = y_sub.add(iy * nb + ib);
                    y_ptrs[iy] = yp;
                    sumi[iy] = _mm512_set1_epi32(-128i32.wrapping_mul((*yp).sum_q));
                }
                for j in 0..R16_QUADS {
                    let qx = _mm512_load_si512(blk.qs[j].as_ptr() as *const __m512i);
                    for iy in 0..NRC_Y {
                        let yv = _mm512_set1_epi32(read_y_quad_i32(&*y_ptrs[iy], j));
                        sumi[iy] = dpbusd_epi32(sumi[iy], qx, yv);
                    }
                }
                let wd = _mm512_load_ps(blk.d.as_ptr());
                for iy in 0..NRC_Y {
                    let yd = _mm512_set1_ps((*y_ptrs[iy]).d);
                    let sc = _mm512_mul_ps(wd, yd);
                    acc[iy] = _mm512_fmadd_ps(sc, _mm512_cvtepi32_ps(sumi[iy]), acc[iy]);
                }
            }
            if row_count == R16_ROWS {
                for iy in 0..NRC_Y {
                    _mm512_storeu_ps(out_sub.add(iy * out_stride + row_off), acc[iy]);
                }
            } else {
                let mut tmp = [0.0f32; R16_ROWS];
                for iy in 0..NRC_Y {
                    _mm512_storeu_ps(tmp.as_mut_ptr(), acc[iy]);
                    let dst = out_sub.add(iy * out_stride + row_off);
                    core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, row_count);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees Cascade Lake AVX-512BW+VNNI and validated bounds for m tokens and nb blocks.
    pub unsafe fn dispatch_r16_strip(
        strip: *const BlockQ8_0R16,
        nb: usize,
        y_rows: *const R16ActBlock,
        m: usize,
        out: *mut f32,
        out_stride: usize,
        row_off: usize,
        row_count: usize,
    ) {
        // SAFETY: All pointer offsets stay within validated m*nb and m*out_stride bounds.
        unsafe {
            let mut t0 = 0usize;
            while t0 < m {
                let chunk = (m - t0).min(R16_MAX_Y_BATCH);
                let y_sub = y_rows.add(t0 * nb);
                let out_sub = out.add(t0 * out_stride);
                match chunk {
                    1 => q8_0_r16_gemm_chunk_avx512::<1>(
                        strip, nb, y_sub, out_sub, out_stride, row_off, row_count,
                    ),
                    2 => q8_0_r16_gemm_chunk_avx512::<2>(
                        strip, nb, y_sub, out_sub, out_stride, row_off, row_count,
                    ),
                    3 => q8_0_r16_gemm_chunk_avx512::<3>(
                        strip, nb, y_sub, out_sub, out_stride, row_off, row_count,
                    ),
                    4 => q8_0_r16_gemm_chunk_avx512::<4>(
                        strip, nb, y_sub, out_sub, out_stride, row_off, row_count,
                    ),
                    5 => q8_0_r16_gemm_chunk_avx512::<5>(
                        strip, nb, y_sub, out_sub, out_stride, row_off, row_count,
                    ),
                    6 => q8_0_r16_gemm_chunk_avx512::<6>(
                        strip, nb, y_sub, out_sub, out_stride, row_off, row_count,
                    ),
                    7 => q8_0_r16_gemm_chunk_avx512::<7>(
                        strip, nb, y_sub, out_sub, out_stride, row_off, row_count,
                    ),
                    _ => q8_0_r16_gemm_chunk_avx512::<8>(
                        strip, nb, y_sub, out_sub, out_stride, row_off, row_count,
                    ),
                }
                t0 += chunk;
            }
        }
    }
}
