#[macro_use]
mod common;
mod iq1_m_r4;
mod iq1_m_raw;
mod iq2_s;
mod iq2_xs;
mod iq2_xxs;
mod iq3_s;
mod iq3_xxs;
mod mxfp4;
mod q3_k;

use crate::quants::BlockQ8K;

pub(crate) use common::dpbusd_epi32;
pub(super) use common::{
    fmadd_scaled_f32_avx512, parity_signs_u64, scale_copy_f32_avx512, swiglu_clamp_inplace_avx512,
};
pub(super) use iq1_m_r4::{
    dispatch_iq1_m_r4, dispatch_iq1_m_r4_nolut, matmul_iq1_m_r4_m1, matmul_iq1_m_r4_nolut_m1,
};
pub(super) use iq1_m_raw::{
    dot_iq1_m_m1, dot_iq1_m_mt, matmul_iq1_m_m1_2rows, matmul_iq1_m_mt, matmul_iq1_m_packed_impl,
    matmul_iq1_m_raw_mt,
};
pub(super) use iq2_s::{
    dispatch_iq2_s_r4, dot_iq2_s_m1, dot_iq2_s_mt, matmul_iq2_s_m1_2rows, matmul_iq2_s_mt,
    matmul_iq2_s_packed_impl, matmul_iq2_s_r4_m1, matmul_iq2_s_raw_mt,
};
pub(super) use iq2_xs::{
    dispatch_iq2_xs_r4, dot_iq2_xs_m1, dot_iq2_xs_mt, matmul_iq2_xs_m1_2rows, matmul_iq2_xs_mt,
    matmul_iq2_xs_packed_impl, matmul_iq2_xs_r4_m1, matmul_iq2_xs_raw_mt,
};
pub(super) use iq2_xxs::{
    dispatch_iq2_xxs_r4, dot_iq2_xxs_m1, dot_iq2_xxs_mt, matmul_iq2_xxs_m1_2rows,
    matmul_iq2_xxs_mt, matmul_iq2_xxs_packed_impl, matmul_iq2_xxs_r4_m1, matmul_iq2_xxs_raw_mt,
};
pub(super) use iq3_s::{
    dispatch_iq3_s_r4, dot_iq3_s_m1, dot_iq3_s_mt, matmul_iq3_s_m1_2rows, matmul_iq3_s_mt,
    matmul_iq3_s_packed_impl, matmul_iq3_s_r4_m1,
};
pub(super) use iq3_xxs::{
    dispatch_iq3_xxs_r4, dot_iq3_xxs_m1, dot_iq3_xxs_mt, matmul_iq3_xxs_m1_2rows,
    matmul_iq3_xxs_mt, matmul_iq3_xxs_packed_impl, matmul_iq3_xxs_r4_m1, matmul_iq3_xxs_raw_mt,
};
pub(super) use mxfp4::{
    dispatch_mxfp4_r4, dot_mxfp4_m1, dot_mxfp4_mt, matmul_mxfp4_m1_2rows, matmul_mxfp4_mt,
    matmul_mxfp4_packed_impl, matmul_mxfp4_r4_m1,
};
pub(super) use q3_k::{
    dispatch_q3_k_r4, dot_q3_k_m1, dot_q3_k_mt, matmul_q3_k_m1_2rows, matmul_q3_k_mt,
    matmul_q3_k_packed_impl, matmul_q3_k_r4_m1,
};

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
// SAFETY: caller ensures Cascade Lake AVX-512 BW+VNNI+F16C+BMI2 features are available.
pub unsafe fn probe_vpgather_faster() -> bool {
    // SAFETY: caller ensures Cascade Lake AVX-512 BW+VNNI+F16C+BMI2 features are available.
    unsafe {
        const PROBE_ROWS: usize = 16;
        const PROBE_NB: usize = 20;
        const PROBE_RB: usize = PROBE_NB * 56;
        const WARMUP_ITERS: usize = 16;
        const TIMED_ITERS: usize = 64;

        let mut mat = vec![0u8; PROBE_ROWS * PROBE_RB];
        for (i, b) in mat.iter_mut().enumerate() {
            *b = (i.wrapping_mul(37).wrapping_add(11)) as u8;
        }
        let mut y = [BlockQ8K::default(); PROBE_NB];
        for (bi, blk) in y.iter_mut().enumerate() {
            blk.d = 0.01 + (bi as f32) * 0.001;
            for (qi, q) in blk.qs.iter_mut().enumerate() {
                *q = ((qi as i8).wrapping_mul(7)) >> 2;
            }
            for (si, s) in blk.bsums.iter_mut().enumerate() {
                *s = (si as i16) * 3 - 20;
            }
        }
        let mut out_g = [0.0f32; PROBE_ROWS];
        let mut out_s = [0.0f32; PROBE_ROWS];

        for _ in 0..WARMUP_ITERS {
            matmul_iq1_m_m1_2rows::<true>(&mat, PROBE_RB, 0, PROBE_ROWS, &y, out_g.as_mut_ptr());
            matmul_iq1_m_m1_2rows::<false>(&mat, PROBE_RB, 0, PROBE_ROWS, &y, out_s.as_mut_ptr());
        }
        std::hint::black_box(&out_g);
        std::hint::black_box(&out_s);

        let t0 = std::time::Instant::now();
        for _ in 0..TIMED_ITERS {
            matmul_iq1_m_m1_2rows::<true>(&mat, PROBE_RB, 0, PROBE_ROWS, &y, out_g.as_mut_ptr());
            std::hint::black_box(out_g[0]);
        }
        let dt_gather = t0.elapsed().as_nanos();

        let t1 = std::time::Instant::now();
        for _ in 0..TIMED_ITERS {
            matmul_iq1_m_m1_2rows::<false>(&mat, PROBE_RB, 0, PROBE_ROWS, &y, out_s.as_mut_ptr());
            std::hint::black_box(out_s[0]);
        }
        let dt_scalar = t1.elapsed().as_nanos();

        dt_gather <= dt_scalar
    }
}
