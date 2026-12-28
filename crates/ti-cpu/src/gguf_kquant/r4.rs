use std::sync::atomic::{AtomicUsize, Ordering};

use ti_format::gguf::GgmlType;

use crate::worker_pool::{PinnedWorkerPool, SpinBarrier, WorkerPoolRef};

use super::arena::{ZoneAKQuantArena, ZoneASlot};
#[cfg(all(target_arch = "x86_64", not(miri)))]
use super::avx512_r4;
use super::formats::{
    e8m0_to_fp32_half, f16_to_f32, fmadd_scaled_f32_inplace, get_scale_min_k4,
    quantize_row_q8_0_act, quantize_row_q8_k, swiglu_limit_inplace, swiglu_unclamped_inplace,
    unpack_q3_k_scales, BlockQ8K, BlockQ8_0Act, BLOCK_IQ4_XS_BYTES, BLOCK_MXFP4_BYTES,
    BLOCK_Q2_K_BYTES, BLOCK_Q3_K_BYTES, BLOCK_Q4_K_BYTES, BLOCK_Q5_K_BYTES, BLOCK_Q6_K_BYTES,
    BLOCK_Q8_0_BYTES, KVALUES_IQ4NL, KVALUES_MXFP4_X2, QK_K, QK_MXFP4, QK_Q8_0, R4_GROUP,
};

pub const R4_REGISTER_M_TILE: usize = 4;
pub const BLOCK_Q2_K_R4_BYTES: usize = BLOCK_Q2_K_BYTES * R4_GROUP;
pub const BLOCK_Q3_K_R4_BYTES: usize = BLOCK_Q3_K_BYTES * R4_GROUP;
pub const BLOCK_Q4_K_R4_BYTES: usize = BLOCK_Q4_K_BYTES * R4_GROUP;
pub const BLOCK_Q5_K_R4_BYTES: usize = BLOCK_Q5_K_BYTES * R4_GROUP;
pub const BLOCK_Q6_K_R4_BYTES: usize = BLOCK_Q6_K_BYTES * R4_GROUP;
pub const BLOCK_IQ4_XS_R4_BYTES: usize = BLOCK_IQ4_XS_BYTES * R4_GROUP;
pub const BLOCK_Q8_0_R4_BYTES: usize = BLOCK_Q8_0_BYTES * R4_GROUP;
pub const BLOCK_MXFP4_R4_BYTES: usize = BLOCK_MXFP4_BYTES * R4_GROUP;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ2KR4 {
    pub d: [u16; R4_GROUP],
    pub dmin: [u16; R4_GROUP],
    pub scales: [[u8; 16]; R4_GROUP],
    pub qs: [[u8; 64]; R4_GROUP],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ3KR4 {
    pub d: [u16; R4_GROUP],
    pub scales: [[u8; 12]; R4_GROUP],
    pub hmask: [[u8; 32]; R4_GROUP],
    pub qs: [[u8; 64]; R4_GROUP],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ4KR4 {
    pub d: [u16; R4_GROUP],
    pub dmin: [u16; R4_GROUP],
    pub scales: [[u8; 12]; R4_GROUP],
    pub qs: [[u8; 128]; R4_GROUP],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ5KR4 {
    pub d: [u16; R4_GROUP],
    pub dmin: [u16; R4_GROUP],
    pub scales: [[u8; 12]; R4_GROUP],
    pub qh: [[u8; 32]; R4_GROUP],
    pub qs: [[u8; 128]; R4_GROUP],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ6KR4 {
    pub d: [u16; R4_GROUP],
    pub scales: [[i8; 16]; R4_GROUP],
    pub qh: [[u8; 64]; R4_GROUP],
    pub ql: [[u8; 128]; R4_GROUP],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockIq4XsR4 {
    pub d: [u16; R4_GROUP],
    pub scales_h: [u16; R4_GROUP],
    pub scales_l: [[u8; 4]; R4_GROUP],
    pub qs: [[u8; 128]; R4_GROUP],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ8_0R4 {
    pub d: [u16; R4_GROUP],
    pub qs: [[i8; QK_Q8_0]; R4_GROUP],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockMxfp4R4 {
    pub e: [u8; R4_GROUP],
    pub qs: [[u8; 16]; R4_GROUP],
}

const _: () = {
    assert!(core::mem::size_of::<BlockQ2KR4>() == BLOCK_Q2_K_R4_BYTES);
    assert!(core::mem::size_of::<BlockQ3KR4>() == BLOCK_Q3_K_R4_BYTES);
    assert!(core::mem::size_of::<BlockQ4KR4>() == BLOCK_Q4_K_R4_BYTES);
    assert!(core::mem::size_of::<BlockQ5KR4>() == BLOCK_Q5_K_R4_BYTES);
    assert!(core::mem::size_of::<BlockQ6KR4>() == BLOCK_Q6_K_R4_BYTES);
    assert!(core::mem::size_of::<BlockIq4XsR4>() == BLOCK_IQ4_XS_R4_BYTES);
    assert!(core::mem::size_of::<BlockQ8_0R4>() == BLOCK_Q8_0_R4_BYTES);
    assert!(core::mem::size_of::<BlockMxfp4R4>() == BLOCK_MXFP4_R4_BYTES);
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KQuantR4Type {
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Iq4Xs,
    Q8_0,
    Mxfp4,
}

impl KQuantR4Type {
    #[inline]
    pub const fn from_ggml(ty: GgmlType) -> Option<Self> {
        match ty {
            GgmlType::Q2_K => Some(Self::Q2K),
            GgmlType::Q3_K => Some(Self::Q3K),
            GgmlType::Q4_K => Some(Self::Q4K),
            GgmlType::Q5_K => Some(Self::Q5K),
            GgmlType::Q6_K => Some(Self::Q6K),
            GgmlType::IQ4_XS => Some(Self::Iq4Xs),
            GgmlType::Q8_0 => Some(Self::Q8_0),
            GgmlType::MXFP4 => Some(Self::Mxfp4),
            _ => None,
        }
    }

    #[inline]
    pub const fn to_ggml(self) -> GgmlType {
        match self {
            Self::Q2K => GgmlType::Q2_K,
            Self::Q3K => GgmlType::Q3_K,
            Self::Q4K => GgmlType::Q4_K,
            Self::Q5K => GgmlType::Q5_K,
            Self::Q6K => GgmlType::Q6_K,
            Self::Iq4Xs => GgmlType::IQ4_XS,
            Self::Q8_0 => GgmlType::Q8_0,
            Self::Mxfp4 => GgmlType::MXFP4,
        }
    }

    #[inline]
    pub const fn uses_q8_0_act(self) -> bool {
        matches!(self, Self::Q8_0 | Self::Mxfp4)
    }

    #[inline]
    pub const fn block_elems(self) -> usize {
        match self {
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K | Self::Iq4Xs => QK_K,
            Self::Q8_0 => QK_Q8_0,
            Self::Mxfp4 => QK_MXFP4,
        }
    }

    #[inline]
    pub const fn raw_block_bytes(self) -> usize {
        match self {
            Self::Q2K => BLOCK_Q2_K_BYTES,
            Self::Q3K => BLOCK_Q3_K_BYTES,
            Self::Q4K => BLOCK_Q4_K_BYTES,
            Self::Q5K => BLOCK_Q5_K_BYTES,
            Self::Q6K => BLOCK_Q6_K_BYTES,
            Self::Iq4Xs => BLOCK_IQ4_XS_BYTES,
            Self::Q8_0 => BLOCK_Q8_0_BYTES,
            Self::Mxfp4 => BLOCK_MXFP4_BYTES,
        }
    }

    #[inline]
    pub const fn r4_block_bytes(self) -> usize {
        match self {
            Self::Q2K => BLOCK_Q2_K_R4_BYTES,
            Self::Q3K => BLOCK_Q3_K_R4_BYTES,
            Self::Q4K => BLOCK_Q4_K_R4_BYTES,
            Self::Q5K => BLOCK_Q5_K_R4_BYTES,
            Self::Q6K => BLOCK_Q6_K_R4_BYTES,
            Self::Iq4Xs => BLOCK_IQ4_XS_R4_BYTES,
            Self::Q8_0 => BLOCK_Q8_0_R4_BYTES,
            Self::Mxfp4 => BLOCK_MXFP4_R4_BYTES,
        }
    }
}

#[inline]
pub const fn r4_n_groups(rows: usize) -> usize {
    rows.div_ceil(R4_GROUP)
}

pub fn r4_matrix_bytes(ty: GgmlType, rows: usize, cols: usize) -> Result<usize, String> {
    let kt = KQuantR4Type::from_ggml(ty)
        .ok_or_else(|| format!("r4_matrix_bytes: unsupported R4 type {ty:?}"))?;
    let blk_elems = kt.block_elems();
    if rows == 0 || cols == 0 || cols % blk_elems != 0 {
        return Err(format!(
            "r4_matrix_bytes({ty:?}): invalid dims rows={rows} cols={cols} (block_elems={blk_elems})"
        ));
    }
    let nb = cols / blk_elems;
    r4_n_groups(rows)
        .checked_mul(nb)
        .and_then(|n| n.checked_mul(kt.r4_block_bytes()))
        .ok_or_else(|| format!("r4_matrix_bytes({ty:?}) overflow"))
}

fn repack_kquant_to_r4_range(
    kt: KQuantR4Type,
    raw: &[u8],
    rows: usize,
    nb: usize,
    rg_start: usize,
    rg_end: usize,
    dst_slice: &mut [u8],
) {
    let raw_blk = kt.raw_block_bytes();
    let r4_blk = kt.r4_block_bytes();
    let row_bytes = nb * raw_blk;

    for rg in rg_start..rg_end {
        let local_rg = rg - rg_start;
        let r_base = rg * R4_GROUP;
        let valid_r = rows.saturating_sub(r_base).min(R4_GROUP);
        for bi in 0..nb {
            let dst_off = (local_rg * nb + bi) * r4_blk;
            let out = &mut dst_slice[dst_off..dst_off + r4_blk];
            if valid_r < R4_GROUP {
                out.fill(0);
            }
            for r in 0..valid_r {
                let src_off = (r_base + r) * row_bytes + bi * raw_blk;
                let sb = &raw[src_off..src_off + raw_blk];
                match kt {
                    KQuantR4Type::Q2K => {
                        out[r * 2..r * 2 + 2].copy_from_slice(&sb[80..82]);
                        out[8 + r * 2..8 + r * 2 + 2].copy_from_slice(&sb[82..84]);
                        out[16 + r * 16..16 + (r + 1) * 16].copy_from_slice(&sb[0..16]);
                        out[80 + r * 64..80 + (r + 1) * 64].copy_from_slice(&sb[16..80]);
                    }
                    KQuantR4Type::Q3K => {
                        out[r * 2..r * 2 + 2].copy_from_slice(&sb[108..110]);
                        out[8 + r * 12..8 + (r + 1) * 12].copy_from_slice(&sb[96..108]);
                        out[56 + r * 32..56 + (r + 1) * 32].copy_from_slice(&sb[0..32]);
                        out[184 + r * 64..184 + (r + 1) * 64].copy_from_slice(&sb[32..96]);
                    }
                    KQuantR4Type::Q4K => {
                        out[r * 2..r * 2 + 2].copy_from_slice(&sb[0..2]);
                        out[8 + r * 2..8 + r * 2 + 2].copy_from_slice(&sb[2..4]);
                        out[16 + r * 12..16 + (r + 1) * 12].copy_from_slice(&sb[4..16]);
                        out[64 + r * 128..64 + (r + 1) * 128].copy_from_slice(&sb[16..144]);
                    }
                    KQuantR4Type::Q5K => {
                        out[r * 2..r * 2 + 2].copy_from_slice(&sb[0..2]);
                        out[8 + r * 2..8 + r * 2 + 2].copy_from_slice(&sb[2..4]);
                        out[16 + r * 12..16 + (r + 1) * 12].copy_from_slice(&sb[4..16]);
                        out[64 + r * 32..64 + (r + 1) * 32].copy_from_slice(&sb[16..48]);
                        out[192 + r * 128..192 + (r + 1) * 128].copy_from_slice(&sb[48..176]);
                    }
                    KQuantR4Type::Q6K => {
                        out[r * 2..r * 2 + 2].copy_from_slice(&sb[208..210]);
                        out[8 + r * 16..8 + (r + 1) * 16].copy_from_slice(&sb[192..208]);
                        out[72 + r * 64..72 + (r + 1) * 64].copy_from_slice(&sb[128..192]);
                        out[328 + r * 128..328 + (r + 1) * 128].copy_from_slice(&sb[0..128]);
                    }
                    KQuantR4Type::Iq4Xs => {
                        out[r * 2..r * 2 + 2].copy_from_slice(&sb[0..2]);
                        out[8 + r * 2..8 + r * 2 + 2].copy_from_slice(&sb[2..4]);
                        out[16 + r * 4..16 + (r + 1) * 4].copy_from_slice(&sb[4..8]);
                        out[32 + r * 128..32 + (r + 1) * 128].copy_from_slice(&sb[8..136]);
                    }
                    KQuantR4Type::Q8_0 => {
                        out[r * 2..r * 2 + 2].copy_from_slice(&sb[0..2]);
                        out[8 + r * 32..8 + (r + 1) * 32].copy_from_slice(&sb[2..34]);
                    }
                    KQuantR4Type::Mxfp4 => {
                        out[r] = sb[0];
                        out[4 + r * 16..4 + (r + 1) * 16].copy_from_slice(&sb[1..17]);
                    }
                }
            }
        }
    }
}

fn validate_repack_args(
    ty: GgmlType,
    raw: &[u8],
    rows: usize,
    cols: usize,
    dst: &[u8],
) -> Result<(KQuantR4Type, usize), String> {
    let kt = KQuantR4Type::from_ggml(ty)
        .ok_or_else(|| format!("repack_kquant_to_r4_bytes: unsupported R4 type {ty:?}"))?;
    let total_dst = r4_matrix_bytes(ty, rows, cols)?;
    let nb = cols / kt.block_elems();
    let row_bytes = nb
        .checked_mul(kt.raw_block_bytes())
        .ok_or_else(|| "repack_kquant_to_r4_bytes row_bytes overflow".to_string())?;
    let expected_raw = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| "repack_kquant_to_r4_bytes raw size overflow".to_string())?;
    if raw.len() != expected_raw {
        return Err(format!(
            "repack_kquant_to_r4_bytes({ty:?}): raw len {} != expected {expected_raw}",
            raw.len()
        ));
    }
    if dst.len() != total_dst {
        return Err(format!(
            "repack_kquant_to_r4_bytes({ty:?}): dst len {} != expected {total_dst}",
            dst.len()
        ));
    }
    Ok((kt, nb))
}

pub fn repack_kquant_to_r4_bytes(
    ty: GgmlType,
    raw: &[u8],
    rows: usize,
    cols: usize,
    dst: &mut [u8],
) -> Result<(), String> {
    let (kt, nb) = validate_repack_args(ty, raw, rows, cols, dst)?;
    repack_kquant_to_r4_range(kt, raw, rows, nb, 0, r4_n_groups(rows), dst);
    Ok(())
}

pub fn repack_kquant_to_r4_bytes_parallel(
    pool: Option<&PinnedWorkerPool>,
    ty: GgmlType,
    raw: &[u8],
    rows: usize,
    cols: usize,
    dst: &mut [u8],
) -> Result<(), String> {
    let (kt, nb) = validate_repack_args(ty, raw, rows, cols, dst)?;
    let n_groups = r4_n_groups(rows);
    if let Some(wp) = pool.filter(|p| p.n_threads() > 1 && n_groups >= 16) {
        let chunk_rgs = n_groups.div_ceil(wp.n_threads() * 4).clamp(4, 64);
        let n_chunks = n_groups.div_ceil(chunk_rgs);
        let rg_stride = nb * kt.r4_block_bytes();

        struct SyncMutPtr(*mut u8);
        // SAFETY: Each chunk writes a strictly disjoint byte range inside dst.
        unsafe impl Send for SyncMutPtr {}
        // SAFETY: Disjoint per-chunk writes never alias across threads.
        unsafe impl Sync for SyncMutPtr {}

        struct Ctx<'a> {
            kt: KQuantR4Type,
            raw: &'a [u8],
            rows: usize,
            nb: usize,
            n_groups: usize,
            chunk_rgs: usize,
            rg_stride: usize,
            dst_ptr: SyncMutPtr,
        }

        fn worker(ctx: &Ctx<'_>, ci: usize) {
            let rg_start = ci * ctx.chunk_rgs;
            let rg_end = (rg_start + ctx.chunk_rgs).min(ctx.n_groups);
            if rg_start >= rg_end {
                return;
            }
            let byte_off = rg_start * ctx.rg_stride;
            let byte_len = (rg_end - rg_start) * ctx.rg_stride;
            // SAFETY: Chunk ranges partition 0..n_groups disjointly and fit inside validated dst.
            let dst_slice = unsafe {
                core::slice::from_raw_parts_mut(ctx.dst_ptr.0.add(byte_off), byte_len)
            };
            repack_kquant_to_r4_range(ctx.kt, ctx.raw, ctx.rows, ctx.nb, rg_start, rg_end, dst_slice);
        }

        let ctx = Ctx {
            kt,
            raw,
            rows,
            nb,
            n_groups,
            chunk_rgs,
            rg_stride,
            dst_ptr: SyncMutPtr(dst.as_mut_ptr()),
        };
        wp.parallel_for(n_chunks, &ctx, worker);
        return Ok(());
    }

    repack_kquant_to_r4_range(kt, raw, rows, nb, 0, n_groups, dst);
    Ok(())
}

pub fn repack_kquant_to_r4_vec(
    ty: GgmlType,
    raw: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<u8>, String> {
    let bytes = r4_matrix_bytes(ty, rows, cols)?;
    let mut out = vec![0u8; bytes];
    repack_kquant_to_r4_bytes(ty, raw, rows, cols, &mut out)?;
    Ok(out)
}

#[derive(Clone, Copy)]
pub struct KQuantRepackJob<'a> {
    pub ty: GgmlType,
    pub raw: &'a [u8],
    pub rows: usize,
    pub cols: usize,
    pub slot: ZoneASlot,
}

pub fn repack_kquant_batch_into_arena(
    pool: Option<&PinnedWorkerPool>,
    arena: &mut ZoneAKQuantArena,
    jobs: &[KQuantRepackJob<'_>],
) -> Result<(), String> {
    if jobs.is_empty() {
        return Ok(());
    }
    if jobs.len() == 1 {
        let j = jobs[0];
        let end = j
            .slot
            .offset
            .checked_add(j.slot.len)
            .ok_or_else(|| "repack_kquant_batch_into_arena: slot overflow".to_string())?;
        if end > arena.capacity_bytes() {
            return Err(format!(
                "repack_kquant_batch_into_arena: slot end {end} > cap {}",
                arena.capacity_bytes()
            ));
        }
        return repack_kquant_to_r4_bytes_parallel(
            pool,
            j.ty,
            j.raw,
            j.rows,
            j.cols,
            arena.slot_bytes_mut(j.slot),
        );
    }
    let slots: Vec<ZoneASlot> = jobs.iter().map(|j| j.slot).collect();
    arena.fill_disjoint_slots_parallel(pool, &slots, |idx, dst| {
        let j = jobs[idx];
        repack_kquant_to_r4_bytes(j.ty, j.raw, j.rows, j.cols, dst)
    })
}

#[inline(always)]
fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
pub fn has_cascadelake_kquant_vnni() -> bool {
    static DETECTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DETECTED.get_or_init(|| {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512vnni")
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
            && std::is_x86_feature_detected!("bmi2")
    })
}

#[allow(clippy::too_many_arguments)]
// SAFETY: Caller verified bounds for r4_bytes, x_q8k, tok_indices, and disjoint writable out_ptr range.
unsafe fn matmul_kquant_r4_rows_scalar(
    kt: KQuantR4Type,
    r4_bytes: &[u8],
    rows: usize,
    nb: usize,
    rg_start: usize,
    rg_end: usize,
    x_q8k: &[BlockQ8K],
    tok_indices: Option<&[usize]>,
    m: usize,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    let r4_blk = kt.r4_block_bytes();
    for t in 0..m {
        let tok = match tok_indices {
            Some(ti) => ti[t],
            None => t,
        };
        let xt = &x_q8k[tok * nb..(tok + 1) * nb];
        for rg in rg_start..rg_end {
            let r_base = rg * R4_GROUP;
            let valid_r = rows.saturating_sub(r_base).min(R4_GROUP);
            let mut acc = [0.0f32; R4_GROUP];

            for bi in 0..nb {
                let yb = &xt[bi];
                let off = (rg * nb + bi) * r4_blk;
                let blk = &r4_bytes[off..off + r4_blk];
                for r in 0..valid_r {
                    match kt {
                        KQuantR4Type::Q2K => {
                            let d = f16_to_f32(read_u16_le(blk, r * 2));
                            let dmin = f16_to_f32(read_u16_le(blk, 8 + r * 2));
                            let scales = &blk[16 + r * 16..16 + (r + 1) * 16];
                            let qs = &blk[80 + r * 64..80 + (r + 1) * 64];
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
                                        dot0 += (((q[l] >> shift) & 3) as i32)
                                            * (yb.qs[y_off + l] as i32);
                                    }
                                    sum_pos += ((sc0 & 0x0f) as i32) * dot0;
                                    sum_min += ((sc0 >> 4) as i32) * (yb.bsums[is] as i32);
                                    is += 1;
                                    y_off += 16;

                                    let sc1 = scales[is];
                                    let mut dot1 = 0i32;
                                    for l in 0..16 {
                                        dot1 += (((q[16 + l] >> shift) & 3) as i32)
                                            * (yb.qs[y_off + l] as i32);
                                    }
                                    sum_pos += ((sc1 & 0x0f) as i32) * dot1;
                                    sum_min += ((sc1 >> 4) as i32) * (yb.bsums[is] as i32);
                                    is += 1;
                                    y_off += 16;
                                }
                            }
                            acc[r] += d * yb.d * (sum_pos as f32) - dmin * yb.d * (sum_min as f32);
                        }
                        KQuantR4Type::Q3K => {
                            let d = f16_to_f32(read_u16_le(blk, r * 2));
                            let sc = unpack_q3_k_scales(&blk[8 + r * 12..8 + (r + 1) * 12]);
                            let hmask = &blk[56 + r * 32..56 + (r + 1) * 32];
                            let qs = &blk[184 + r * 64..184 + (r + 1) * 64];
                            let mut m_bit = 1u8;
                            let mut is = 0usize;
                            let mut y_off = 0usize;
                            let mut sumi = 0i32;
                            for half in 0..2 {
                                let q = &qs[half * 32..(half + 1) * 32];
                                for shift in (0..8).step_by(2) {
                                    let mut dot0 = 0i32;
                                    for l in 0..16 {
                                        let q2 = ((q[l] >> shift) & 3) as i32;
                                        let q3 = q2 - if (hmask[l] & m_bit) != 0 { 0 } else { 4 };
                                        dot0 += q3 * (yb.qs[y_off + l] as i32);
                                    }
                                    sumi += (sc[is] as i32) * dot0;
                                    is += 1;
                                    y_off += 16;

                                    let mut dot1 = 0i32;
                                    for l in 0..16 {
                                        let q2 = ((q[16 + l] >> shift) & 3) as i32;
                                        let q3 =
                                            q2 - if (hmask[16 + l] & m_bit) != 0 { 0 } else { 4 };
                                        dot1 += q3 * (yb.qs[y_off + l] as i32);
                                    }
                                    sumi += (sc[is] as i32) * dot1;
                                    is += 1;
                                    y_off += 16;
                                    m_bit = m_bit.wrapping_shl(1);
                                }
                            }
                            acc[r] += d * yb.d * (sumi as f32);
                        }
                        KQuantR4Type::Q4K => {
                            let d = f16_to_f32(read_u16_le(blk, r * 2));
                            let dmin = f16_to_f32(read_u16_le(blk, 8 + r * 2));
                            let scales = &blk[16 + r * 12..16 + (r + 1) * 12];
                            let qs = &blk[64 + r * 128..64 + (r + 1) * 128];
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
                                let bs0 =
                                    (yb.bsums[chunk * 4] as i32) + (yb.bsums[chunk * 4 + 1] as i32);
                                let bs1 = (yb.bsums[chunk * 4 + 2] as i32)
                                    + (yb.bsums[chunk * 4 + 3] as i32);
                                sum_min += (m0 as i32) * bs0 + (m1 as i32) * bs1;
                            }
                            acc[r] += d * yb.d * (sum_pos as f32) - dmin * yb.d * (sum_min as f32);
                        }
                        KQuantR4Type::Q5K => {
                            let d = f16_to_f32(read_u16_le(blk, r * 2));
                            let dmin = f16_to_f32(read_u16_le(blk, 8 + r * 2));
                            let scales = &blk[16 + r * 12..16 + (r + 1) * 12];
                            let qh = &blk[64 + r * 32..64 + (r + 1) * 32];
                            let qs = &blk[192 + r * 128..192 + (r + 1) * 128];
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
                                    let w0 =
                                        ((q[l] & 0x0f) + if (qh[l] & u1) != 0 { 16 } else { 0 })
                                            as i32;
                                    let w1 = ((q[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 })
                                        as i32;
                                    dot0 += w0 * (x0[l] as i32);
                                    dot1 += w1 * (x1[l] as i32);
                                }
                                sum_pos += (sc0 as i32) * dot0 + (sc1 as i32) * dot1;
                                let bs0 =
                                    (yb.bsums[chunk * 4] as i32) + (yb.bsums[chunk * 4 + 1] as i32);
                                let bs1 = (yb.bsums[chunk * 4 + 2] as i32)
                                    + (yb.bsums[chunk * 4 + 3] as i32);
                                sum_min += (m0 as i32) * bs0 + (m1 as i32) * bs1;
                                u1 <<= 2;
                                u2 <<= 2;
                            }
                            acc[r] += d * yb.d * (sum_pos as f32) - dmin * yb.d * (sum_min as f32);
                        }
                        KQuantR4Type::Q6K => {
                            let d = f16_to_f32(read_u16_le(blk, r * 2));
                            let sc_all = &blk[8 + r * 16..8 + (r + 1) * 16];
                            let qh_all = &blk[72 + r * 64..72 + (r + 1) * 64];
                            let ql_all = &blk[328 + r * 128..328 + (r + 1) * 128];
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
                                    let q2 =
                                        ((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i32;
                                    let q3 =
                                        ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32;
                                    let q4 =
                                        ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32;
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
                            acc[r] += d * yb.d * (sumi as f32);
                        }
                        KQuantR4Type::Iq4Xs => {
                            let d = f16_to_f32(read_u16_le(blk, r * 2));
                            let scales_h = read_u16_le(blk, 8 + r * 2);
                            let scales_l = &blk[16 + r * 4..16 + (r + 1) * 4];
                            let qs = &blk[32 + r * 128..32 + (r + 1) * 128];
                            let mut sumi = 0i32;
                            for ib in 0..8 {
                                let ls = (((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0f) as u16)
                                    | (((scales_h >> (2 * ib)) & 3) << 4);
                                let lsi = (ls as i32) - 32;
                                let q = &qs[ib * 16..(ib + 1) * 16];
                                let x = &yb.qs[ib * 32..(ib + 1) * 32];
                                let mut dot = 0i32;
                                for j in 0..16 {
                                    dot += (KVALUES_IQ4NL[(q[j] & 0x0f) as usize] as i32)
                                        * (x[j] as i32);
                                    dot += (KVALUES_IQ4NL[(q[j] >> 4) as usize] as i32)
                                        * (x[16 + j] as i32);
                                }
                                sumi += lsi * dot;
                            }
                            acc[r] += d * yb.d * (sumi as f32);
                        }
                        KQuantR4Type::Q8_0 | KQuantR4Type::Mxfp4 => {}
                    }
                }
            }
            for r in 0..valid_r {
                // SAFETY: Caller guarantees t * out_stride + r_base + r lies in disjoint writable out_ptr slice.
                unsafe {
                    *out_ptr.add(t * out_stride + r_base + r) = acc[r];
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
// SAFETY: Caller verified bounds for r4_bytes, x_q80, tok_indices, and disjoint writable out_ptr range.
unsafe fn matmul_q8_0_r4_rows_scalar(
    r4_bytes: &[u8],
    rows: usize,
    nb: usize,
    rg_start: usize,
    rg_end: usize,
    x_q80: &[BlockQ8_0Act],
    tok_indices: Option<&[usize]>,
    m: usize,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    for t in 0..m {
        let tok = match tok_indices {
            Some(ti) => ti[t],
            None => t,
        };
        let xt = &x_q80[tok * nb..(tok + 1) * nb];
        for rg in rg_start..rg_end {
            let r_base = rg * R4_GROUP;
            let valid_r = rows.saturating_sub(r_base).min(R4_GROUP);
            let mut acc = [0.0f32; R4_GROUP];
            for bi in 0..nb {
                let yb = &xt[bi];
                let off = (rg * nb + bi) * BLOCK_Q8_0_R4_BYTES;
                let blk = &r4_bytes[off..off + BLOCK_Q8_0_R4_BYTES];
                for r in 0..valid_r {
                    let d = f16_to_f32(read_u16_le(blk, r * 2));
                    let qs = &blk[8 + r * 32..8 + (r + 1) * 32];
                    let mut dot = 0i32;
                    for j in 0..QK_Q8_0 {
                        dot += ((qs[j] as i8) as i32) * (yb.qs[j] as i32);
                    }
                    acc[r] += d * yb.d * (dot as f32);
                }
            }
            for r in 0..valid_r {
                // SAFETY: Caller guarantees t * out_stride + r_base + r lies in disjoint writable out_ptr slice.
                unsafe {
                    *out_ptr.add(t * out_stride + r_base + r) = acc[r];
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
// SAFETY: Caller verified bounds for r4_bytes, x_q80, tok_indices, and disjoint writable out_ptr range.
unsafe fn matmul_mxfp4_r4_rows_scalar(
    r4_bytes: &[u8],
    rows: usize,
    nb: usize,
    rg_start: usize,
    rg_end: usize,
    x_q80: &[BlockQ8_0Act],
    tok_indices: Option<&[usize]>,
    m: usize,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    for t in 0..m {
        let tok = match tok_indices {
            Some(ti) => ti[t],
            None => t,
        };
        let xt = &x_q80[tok * nb..(tok + 1) * nb];
        for rg in rg_start..rg_end {
            let r_base = rg * R4_GROUP;
            let valid_r = rows.saturating_sub(r_base).min(R4_GROUP);
            let mut acc = [0.0f32; R4_GROUP];
            for bi in 0..nb {
                let yb = &xt[bi];
                let off = (rg * nb + bi) * BLOCK_MXFP4_R4_BYTES;
                let blk = &r4_bytes[off..off + BLOCK_MXFP4_R4_BYTES];
                for r in 0..valid_r {
                    let d = e8m0_to_fp32_half(blk[r]);
                    let qs = &blk[4 + r * 16..4 + (r + 1) * 16];
                    let mut dot = 0i32;
                    for j in 0..16 {
                        let b = qs[j];
                        dot += (KVALUES_MXFP4_X2[(b & 0x0f) as usize] as i32) * (yb.qs[j] as i32);
                        dot +=
                            (KVALUES_MXFP4_X2[(b >> 4) as usize] as i32) * (yb.qs[16 + j] as i32);
                    }
                    acc[r] += d * yb.d * (dot as f32);
                }
            }
            for r in 0..valid_r {
                // SAFETY: Caller guarantees t * out_stride + r_base + r lies in disjoint writable out_ptr slice.
                unsafe {
                    *out_ptr.add(t * out_stride + r_base + r) = acc[r];
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
// SAFETY: Caller validated all slice/pointer bounds for kt, r4_bytes, x_q8k, tok_indices, and out_ptr.
unsafe fn matmul_kquant_r4_rows_dispatch(
    kt: KQuantR4Type,
    r4_bytes: &[u8],
    rows: usize,
    nb: usize,
    rg_start: usize,
    rg_end: usize,
    x_q8k: &[BlockQ8K],
    tok_indices: Option<&[usize]>,
    m: usize,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    if m == 0 || rg_start >= rg_end {
        return;
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_cascadelake_kquant_vnni() {
        if m == 1 {
            let tok0 = match tok_indices {
                Some(ti) => ti[0],
                None => 0,
            };
            let xt = &x_q8k[tok0 * nb..(tok0 + 1) * nb];
            // SAFETY: AVX-512BW+VNNI+F16C verified above and all caller bounds validated.
            unsafe {
                match kt {
                    KQuantR4Type::Q2K => {
                        avx512_r4::matmul_q2_k_r4_rows_m1(
                            r4_bytes, rows, nb, rg_start, rg_end, xt, out_ptr,
                        );
                    }
                    KQuantR4Type::Q3K => {
                        avx512_r4::matmul_q3_k_r4_rows_m1(
                            r4_bytes, rows, nb, rg_start, rg_end, xt, out_ptr,
                        );
                    }
                    KQuantR4Type::Q4K => {
                        avx512_r4::matmul_q4_k_r4_rows_m1(
                            r4_bytes, rows, nb, rg_start, rg_end, xt, out_ptr,
                        );
                    }
                    KQuantR4Type::Q5K => {
                        avx512_r4::matmul_q5_k_r4_rows_m1(
                            r4_bytes, rows, nb, rg_start, rg_end, xt, out_ptr,
                        );
                    }
                    KQuantR4Type::Q6K => {
                        avx512_r4::matmul_q6_k_r4_rows_m1(
                            r4_bytes, rows, nb, rg_start, rg_end, xt, out_ptr,
                        );
                    }
                    KQuantR4Type::Iq4Xs => {
                        avx512_r4::matmul_iq4_xs_r4_rows_m1(
                            r4_bytes, rows, nb, rg_start, rg_end, xt, out_ptr,
                        );
                    }
                    KQuantR4Type::Q8_0 | KQuantR4Type::Mxfp4 => {}
                }
            }
            return;
        }
        // SAFETY: AVX-512BW+VNNI+F16C verified above and all caller bounds validated.
        unsafe {
            match kt {
                KQuantR4Type::Q2K => {
                    avx512_r4::matmul_q2_k_r4_rows_m4(
                        r4_bytes,
                        rows,
                        nb,
                        rg_start,
                        rg_end,
                        x_q8k,
                        tok_indices,
                        m,
                        out_ptr,
                        out_stride,
                    );
                }
                KQuantR4Type::Q3K => {
                    avx512_r4::matmul_q3_k_r4_rows_m4(
                        r4_bytes,
                        rows,
                        nb,
                        rg_start,
                        rg_end,
                        x_q8k,
                        tok_indices,
                        m,
                        out_ptr,
                        out_stride,
                    );
                }
                KQuantR4Type::Q4K => {
                    avx512_r4::matmul_q4_k_r4_rows_m4(
                        r4_bytes,
                        rows,
                        nb,
                        rg_start,
                        rg_end,
                        x_q8k,
                        tok_indices,
                        m,
                        out_ptr,
                        out_stride,
                    );
                }
                KQuantR4Type::Q5K => {
                    avx512_r4::matmul_q5_k_r4_rows_mt(
                        r4_bytes,
                        rows,
                        nb,
                        rg_start,
                        rg_end,
                        x_q8k,
                        tok_indices,
                        m,
                        out_ptr,
                        out_stride,
                    );
                }
                KQuantR4Type::Q6K => {
                    avx512_r4::matmul_q6_k_r4_rows_mt(
                        r4_bytes,
                        rows,
                        nb,
                        rg_start,
                        rg_end,
                        x_q8k,
                        tok_indices,
                        m,
                        out_ptr,
                        out_stride,
                    );
                }
                KQuantR4Type::Iq4Xs => {
                    avx512_r4::matmul_iq4_xs_r4_rows_mt(
                        r4_bytes,
                        rows,
                        nb,
                        rg_start,
                        rg_end,
                        x_q8k,
                        tok_indices,
                        m,
                        out_ptr,
                        out_stride,
                    );
                }
                KQuantR4Type::Q8_0 | KQuantR4Type::Mxfp4 => {}
            }
        }
        return;
    }

    // SAFETY: Caller validated all bounds.
    unsafe {
        matmul_kquant_r4_rows_scalar(
            kt,
            r4_bytes,
            rows,
            nb,
            rg_start,
            rg_end,
            x_q8k,
            tok_indices,
            m,
            out_ptr,
            out_stride,
        );
    }
}

#[allow(clippy::too_many_arguments)]
// SAFETY: Caller validated all slice/pointer bounds for r4_bytes, x_q80, tok_indices, and out_ptr.
unsafe fn matmul_q8_0_r4_rows_dispatch(
    r4_bytes: &[u8],
    rows: usize,
    nb: usize,
    rg_start: usize,
    rg_end: usize,
    x_q80: &[BlockQ8_0Act],
    tok_indices: Option<&[usize]>,
    m: usize,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    if m == 0 || rg_start >= rg_end {
        return;
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_cascadelake_kquant_vnni() {
        if m == 1 {
            let tok0 = match tok_indices {
                Some(ti) => ti[0],
                None => 0,
            };
            let xt = &x_q80[tok0 * nb..(tok0 + 1) * nb];
            // SAFETY: AVX-512BW+VNNI+F16C verified above and all caller bounds validated.
            unsafe {
                avx512_r4::matmul_q8_0_r4_rows_m1(
                    r4_bytes, rows, nb, rg_start, rg_end, xt, out_ptr,
                );
            }
            return;
        }
        // SAFETY: AVX-512BW+VNNI+F16C verified above and all caller bounds validated.
        unsafe {
            avx512_r4::matmul_q8_0_r4_rows_mt(
                r4_bytes,
                rows,
                nb,
                rg_start,
                rg_end,
                x_q80,
                tok_indices,
                m,
                out_ptr,
                out_stride,
            );
        }
        return;
    }

    // SAFETY: Caller validated all bounds.
    unsafe {
        matmul_q8_0_r4_rows_scalar(
            r4_bytes,
            rows,
            nb,
            rg_start,
            rg_end,
            x_q80,
            tok_indices,
            m,
            out_ptr,
            out_stride,
        );
    }
}

#[allow(clippy::too_many_arguments)]
// SAFETY: Caller validated all slice/pointer bounds for r4_bytes, x_q80, tok_indices, and out_ptr.
unsafe fn matmul_mxfp4_r4_rows_dispatch(
    r4_bytes: &[u8],
    rows: usize,
    nb: usize,
    rg_start: usize,
    rg_end: usize,
    x_q80: &[BlockQ8_0Act],
    tok_indices: Option<&[usize]>,
    m: usize,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    if m == 0 || rg_start >= rg_end {
        return;
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_cascadelake_kquant_vnni() {
        if m == 1 {
            let tok0 = match tok_indices {
                Some(ti) => ti[0],
                None => 0,
            };
            let xt = &x_q80[tok0 * nb..(tok0 + 1) * nb];
            // SAFETY: AVX-512BW+VNNI+F16C verified above and all caller bounds validated.
            unsafe {
                avx512_r4::matmul_mxfp4_r4_rows_m1(
                    r4_bytes, rows, nb, rg_start, rg_end, xt, out_ptr,
                );
            }
            return;
        }
        // SAFETY: AVX-512BW+VNNI+F16C verified above and all caller bounds validated.
        unsafe {
            avx512_r4::matmul_mxfp4_r4_rows_m4(
                r4_bytes,
                rows,
                nb,
                rg_start,
                rg_end,
                x_q80,
                tok_indices,
                m,
                out_ptr,
                out_stride,
            );
        }
        return;
    }

    // SAFETY: Caller validated all bounds.
    unsafe {
        matmul_mxfp4_r4_rows_scalar(
            r4_bytes,
            rows,
            nb,
            rg_start,
            rg_end,
            x_q80,
            tok_indices,
            m,
            out_ptr,
            out_stride,
        );
    }
}

pub fn matmul_kquant_r4_q8_k_scalar(
    ty: GgmlType,
    r4_bytes: &[u8],
    rows: usize,
    cols: usize,
    x_q8k: &[BlockQ8K],
    m: usize,
    out: &mut [f32],
) -> Result<(), String> {
    let kt = KQuantR4Type::from_ggml(ty)
        .ok_or_else(|| format!("matmul_kquant_r4_q8_k_scalar: unsupported type {ty:?}"))?;
    if kt.uses_q8_0_act() {
        return Err(format!(
            "matmul_kquant_r4_q8_k_scalar: use matmul_q8_0_r4_act/matmul_mxfp4_r4_act for {ty:?}"
        ));
    }
    let expected_r4 = r4_matrix_bytes(ty, rows, cols)?;
    if r4_bytes.len() != expected_r4 {
        return Err(format!(
            "matmul_kquant_r4_q8_k_scalar({ty:?}): r4 len {} != expected {expected_r4}",
            r4_bytes.len()
        ));
    }
    let nb = cols / QK_K;
    if x_q8k.len() != m * nb {
        return Err(format!(
            "matmul_kquant_r4_q8_k_scalar: x_q8k len {} != m*nb {}",
            x_q8k.len(),
            m * nb
        ));
    }
    if out.len() != m * rows {
        return Err(format!(
            "matmul_kquant_r4_q8_k_scalar: out len {} != m*rows {}",
            out.len(),
            m * rows
        ));
    }
    if m == 0 {
        return Ok(());
    }
    // SAFETY: All slice lengths validated above for full 0..r4_n_groups(rows) range.
    unsafe {
        matmul_kquant_r4_rows_scalar(
            kt,
            r4_bytes,
            rows,
            nb,
            0,
            r4_n_groups(rows),
            x_q8k,
            None,
            m,
            out.as_mut_ptr(),
            rows,
        );
    }
    Ok(())
}

pub fn matmul_kquant_r4_q8_k(
    ty: GgmlType,
    r4_bytes: &[u8],
    rows: usize,
    cols: usize,
    x_q8k: &[BlockQ8K],
    m: usize,
    out: &mut [f32],
) -> Result<(), String> {
    let kt = KQuantR4Type::from_ggml(ty)
        .ok_or_else(|| format!("matmul_kquant_r4_q8_k: unsupported type {ty:?}"))?;
    if kt.uses_q8_0_act() {
        return Err(format!(
            "matmul_kquant_r4_q8_k: use matmul_q8_0_r4_act/matmul_mxfp4_r4_act for {ty:?}"
        ));
    }
    let expected_r4 = r4_matrix_bytes(ty, rows, cols)?;
    if r4_bytes.len() != expected_r4 {
        return Err(format!(
            "matmul_kquant_r4_q8_k({ty:?}): r4 len {} != expected {expected_r4}",
            r4_bytes.len()
        ));
    }
    let nb = cols / QK_K;
    if x_q8k.len() != m * nb {
        return Err(format!(
            "matmul_kquant_r4_q8_k: x_q8k len {} != m*nb {}",
            x_q8k.len(),
            m * nb
        ));
    }
    if out.len() != m * rows {
        return Err(format!(
            "matmul_kquant_r4_q8_k: out len {} != m*rows {}",
            out.len(),
            m * rows
        ));
    }
    if m == 0 {
        return Ok(());
    }
    // SAFETY: All slice lengths validated above for full 0..r4_n_groups(rows) range.
    unsafe {
        matmul_kquant_r4_rows_dispatch(
            kt,
            r4_bytes,
            rows,
            nb,
            0,
            r4_n_groups(rows),
            x_q8k,
            None,
            m,
            out.as_mut_ptr(),
            rows,
        );
    }
    Ok(())
}

pub fn matmul_kquant_r4_q8_k_m4(
    ty: GgmlType,
    r4_bytes: &[u8],
    rows: usize,
    cols: usize,
    x_q8k: &[BlockQ8K],
    m: usize,
    out: &mut [f32],
) -> Result<(), String> {
    let kt = KQuantR4Type::from_ggml(ty)
        .ok_or_else(|| format!("matmul_kquant_r4_q8_k_m4: unsupported type {ty:?}"))?;
    if !matches!(kt, KQuantR4Type::Q2K | KQuantR4Type::Q3K | KQuantR4Type::Q4K) {
        return Err(format!(
            "matmul_kquant_r4_q8_k_m4: expected Q2_K/Q3_K/Q4_K, got {ty:?}"
        ));
    }
    let expected_r4 = r4_matrix_bytes(ty, rows, cols)?;
    if r4_bytes.len() != expected_r4 {
        return Err(format!(
            "matmul_kquant_r4_q8_k_m4({ty:?}): r4 len {} != expected {expected_r4}",
            r4_bytes.len()
        ));
    }
    let nb = cols / QK_K;
    if x_q8k.len() != m * nb {
        return Err(format!(
            "matmul_kquant_r4_q8_k_m4: x_q8k len {} != m*nb {}",
            x_q8k.len(),
            m * nb
        ));
    }
    if out.len() != m * rows {
        return Err(format!(
            "matmul_kquant_r4_q8_k_m4: out len {} != m*rows {}",
            out.len(),
            m * rows
        ));
    }
    if m == 0 {
        return Ok(());
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_cascadelake_kquant_vnni() {
        let n_groups = r4_n_groups(rows);
        // SAFETY: AVX-512BW+VNNI+F16C verified above and all slice bounds validated.
        unsafe {
            match kt {
                KQuantR4Type::Q2K => avx512_r4::matmul_q2_k_r4_rows_m4(
                    r4_bytes,
                    rows,
                    nb,
                    0,
                    n_groups,
                    x_q8k,
                    None,
                    m,
                    out.as_mut_ptr(),
                    rows,
                ),
                KQuantR4Type::Q3K => avx512_r4::matmul_q3_k_r4_rows_m4(
                    r4_bytes,
                    rows,
                    nb,
                    0,
                    n_groups,
                    x_q8k,
                    None,
                    m,
                    out.as_mut_ptr(),
                    rows,
                ),
                KQuantR4Type::Q4K => avx512_r4::matmul_q4_k_r4_rows_m4(
                    r4_bytes,
                    rows,
                    nb,
                    0,
                    n_groups,
                    x_q8k,
                    None,
                    m,
                    out.as_mut_ptr(),
                    rows,
                ),
                _ => {}
            }
        }
        return Ok(());
    }
    // SAFETY: All slice lengths validated above for full 0..r4_n_groups(rows) range.
    unsafe {
        matmul_kquant_r4_rows_scalar(
            kt,
            r4_bytes,
            rows,
            nb,
            0,
            r4_n_groups(rows),
            x_q8k,
            None,
            m,
            out.as_mut_ptr(),
            rows,
        );
    }
    Ok(())
}

pub fn matmul_q8_0_r4_act_scalar(
    r4_bytes: &[u8],
    rows: usize,
    cols: usize,
    x_q80: &[BlockQ8_0Act],
    m: usize,
    out: &mut [f32],
) -> Result<(), String> {
    let expected_r4 = r4_matrix_bytes(GgmlType::Q8_0, rows, cols)?;
    if r4_bytes.len() != expected_r4 {
        return Err(format!(
            "matmul_q8_0_r4_act_scalar: r4 len {} != expected {expected_r4}",
            r4_bytes.len()
        ));
    }
    let nb = cols / QK_Q8_0;
    if x_q80.len() != m * nb {
        return Err(format!(
            "matmul_q8_0_r4_act_scalar: x_q80 len {} != m*nb {}",
            x_q80.len(),
            m * nb
        ));
    }
    if out.len() != m * rows {
        return Err(format!(
            "matmul_q8_0_r4_act_scalar: out len {} != m*rows {}",
            out.len(),
            m * rows
        ));
    }
    if m == 0 {
        return Ok(());
    }
    // SAFETY: All slice lengths validated above for full 0..r4_n_groups(rows) range.
    unsafe {
        matmul_q8_0_r4_rows_scalar(
            r4_bytes,
            rows,
            nb,
            0,
            r4_n_groups(rows),
            x_q80,
            None,
            m,
            out.as_mut_ptr(),
            rows,
        );
    }
    Ok(())
}

pub fn matmul_q8_0_r4_act(
    r4_bytes: &[u8],
    rows: usize,
    cols: usize,
    x_q80: &[BlockQ8_0Act],
    m: usize,
    out: &mut [f32],
) -> Result<(), String> {
    let expected_r4 = r4_matrix_bytes(GgmlType::Q8_0, rows, cols)?;
    if r4_bytes.len() != expected_r4 {
        return Err(format!(
            "matmul_q8_0_r4_act: r4 len {} != expected {expected_r4}",
            r4_bytes.len()
        ));
    }
    let nb = cols / QK_Q8_0;
    if x_q80.len() != m * nb {
        return Err(format!(
            "matmul_q8_0_r4_act: x_q80 len {} != m*nb {}",
            x_q80.len(),
            m * nb
        ));
    }
    if out.len() != m * rows {
        return Err(format!(
            "matmul_q8_0_r4_act: out len {} != m*rows {}",
            out.len(),
            m * rows
        ));
    }
    if m == 0 {
        return Ok(());
    }
    // SAFETY: All slice lengths validated above for full 0..r4_n_groups(rows) range.
    unsafe {
        matmul_q8_0_r4_rows_dispatch(
            r4_bytes,
            rows,
            nb,
            0,
            r4_n_groups(rows),
            x_q80,
            None,
            m,
            out.as_mut_ptr(),
            rows,
        );
    }
    Ok(())
}

pub fn matmul_mxfp4_r4_act_scalar(
    r4_bytes: &[u8],
    rows: usize,
    cols: usize,
    x_q80: &[BlockQ8_0Act],
    m: usize,
    out: &mut [f32],
) -> Result<(), String> {
    let expected_r4 = r4_matrix_bytes(GgmlType::MXFP4, rows, cols)?;
    if r4_bytes.len() != expected_r4 {
        return Err(format!(
            "matmul_mxfp4_r4_act_scalar: r4 len {} != expected {expected_r4}",
            r4_bytes.len()
        ));
    }
    let nb = cols / QK_MXFP4;
    if x_q80.len() != m * nb {
        return Err(format!(
            "matmul_mxfp4_r4_act_scalar: x_q80 len {} != m*nb {}",
            x_q80.len(),
            m * nb
        ));
    }
    if out.len() != m * rows {
        return Err(format!(
            "matmul_mxfp4_r4_act_scalar: out len {} != m*rows {}",
            out.len(),
            m * rows
        ));
    }
    if m == 0 {
        return Ok(());
    }
    // SAFETY: All slice lengths validated above for full 0..r4_n_groups(rows) range.
    unsafe {
        matmul_mxfp4_r4_rows_scalar(
            r4_bytes,
            rows,
            nb,
            0,
            r4_n_groups(rows),
            x_q80,
            None,
            m,
            out.as_mut_ptr(),
            rows,
        );
    }
    Ok(())
}

pub fn matmul_mxfp4_r4_act(
    r4_bytes: &[u8],
    rows: usize,
    cols: usize,
    x_q80: &[BlockQ8_0Act],
    m: usize,
    out: &mut [f32],
) -> Result<(), String> {
    let expected_r4 = r4_matrix_bytes(GgmlType::MXFP4, rows, cols)?;
    if r4_bytes.len() != expected_r4 {
        return Err(format!(
            "matmul_mxfp4_r4_act: r4 len {} != expected {expected_r4}",
            r4_bytes.len()
        ));
    }
    let nb = cols / QK_MXFP4;
    if x_q80.len() != m * nb {
        return Err(format!(
            "matmul_mxfp4_r4_act: x_q80 len {} != m*nb {}",
            x_q80.len(),
            m * nb
        ));
    }
    if out.len() != m * rows {
        return Err(format!(
            "matmul_mxfp4_r4_act: out len {} != m*rows {}",
            out.len(),
            m * rows
        ));
    }
    if m == 0 {
        return Ok(());
    }
    // SAFETY: All slice lengths validated above for full 0..r4_n_groups(rows) range.
    unsafe {
        matmul_mxfp4_r4_rows_dispatch(
            r4_bytes,
            rows,
            nb,
            0,
            r4_n_groups(rows),
            x_q80,
            None,
            m,
            out.as_mut_ptr(),
            rows,
        );
    }
    Ok(())
}

pub fn matmul_kquant_r4_f32(
    ty: GgmlType,
    r4_bytes: &[u8],
    rows: usize,
    cols: usize,
    x_f32: &[f32],
    m: usize,
    out: &mut [f32],
) -> Result<(), String> {
    if x_f32.len() != m * cols {
        return Err(format!(
            "matmul_kquant_r4_f32: x len {} != m*cols {}",
            x_f32.len(),
            m * cols
        ));
    }
    if m == 0 {
        if !out.is_empty() {
            return Err("matmul_kquant_r4_f32: non-empty out for m=0".to_string());
        }
        return Ok(());
    }
    if ty == GgmlType::Q8_0 || ty == GgmlType::MXFP4 {
        let nb = cols / QK_Q8_0;
        let mut qx = vec![BlockQ8_0Act::default(); m * nb];
        for tok in 0..m {
            quantize_row_q8_0_act(
                &x_f32[tok * cols..(tok + 1) * cols],
                &mut qx[tok * nb..(tok + 1) * nb],
            );
        }
        if ty == GgmlType::MXFP4 {
            matmul_mxfp4_r4_act(r4_bytes, rows, cols, &qx, m, out)
        } else {
            matmul_q8_0_r4_act(r4_bytes, rows, cols, &qx, m, out)
        }
    } else {
        let nb = cols / QK_K;
        let mut qx = vec![BlockQ8K::default(); m * nb];
        for tok in 0..m {
            quantize_row_q8_k(
                &x_f32[tok * cols..(tok + 1) * cols],
                &mut qx[tok * nb..(tok + 1) * nb],
            );
        }
        matmul_kquant_r4_q8_k(ty, r4_bytes, rows, cols, &qx, m, out)
    }
}

#[derive(Clone, Copy)]
pub struct KQuantExpertR4View<'a> {
    pub gate_ty: GgmlType,
    pub gate_r4: &'a [u8],
    pub up_ty: GgmlType,
    pub up_r4: &'a [u8],
    pub down_ty: GgmlType,
    pub down_r4: &'a [u8],
}

#[derive(Default)]
pub struct KQuantMoeScratch {
    exp_counts: Vec<usize>,
    exp_cursor: Vec<usize>,
    active_eids: Vec<usize>,
    dn_order: Vec<usize>,
    reduce_order: Vec<usize>,
    active_offsets: Vec<usize>,
    tok_indices: Vec<usize>,
    tok_weights: Vec<f32>,
    pair_down_is_q80: Vec<u8>,
    z_in_q8k: Vec<BlockQ8K>,
    z_in_q80: Vec<BlockQ8_0Act>,
    gate_buf: Vec<f32>,
    up_buf: Vec<f32>,
    down_q8k: Vec<BlockQ8K>,
    down_q80: Vec<BlockQ8_0Act>,
    task_outs: Vec<f32>,
    tok_pair_offsets: Vec<usize>,
    tok_pair_cursor: Vec<usize>,
    tok_pair_out_offs: Vec<usize>,
    tok_pair_weights: Vec<f32>,
}

impl KQuantMoeScratch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reserve(
        &mut self,
        max_experts: usize,
        max_m: usize,
        max_top_k: usize,
        latent: usize,
        ff_exp: usize,
    ) {
        let max_pairs = max_m.saturating_mul(max_top_k);
        if self.exp_counts.capacity() < max_experts {
            self.exp_counts
                .reserve(max_experts - self.exp_counts.len());
        }
        if self.exp_cursor.capacity() < max_experts {
            self.exp_cursor
                .reserve(max_experts - self.exp_cursor.len());
        }
        if self.active_eids.capacity() < max_experts {
            self.active_eids
                .reserve(max_experts - self.active_eids.len());
        }
        if self.dn_order.capacity() < max_experts {
            self.dn_order.reserve(max_experts - self.dn_order.len());
        }
        if self.reduce_order.capacity() < max_experts {
            self.reduce_order
                .reserve(max_experts - self.reduce_order.len());
        }
        if self.active_offsets.capacity() < max_experts + 1 {
            self.active_offsets
                .reserve(max_experts + 1 - self.active_offsets.len());
        }
        if self.tok_indices.capacity() < max_pairs {
            self.tok_indices.reserve(max_pairs - self.tok_indices.len());
        }
        if self.tok_weights.capacity() < max_pairs {
            self.tok_weights.reserve(max_pairs - self.tok_weights.len());
        }
        if self.pair_down_is_q80.capacity() < max_pairs {
            self.pair_down_is_q80
                .reserve(max_pairs - self.pair_down_is_q80.len());
        }
        let nb_lat_k = latent / QK_K;
        if nb_lat_k > 0 {
            let need = max_m.saturating_mul(nb_lat_k);
            if self.z_in_q8k.capacity() < need {
                self.z_in_q8k.reserve(need - self.z_in_q8k.len());
            }
        }
        let need_gu = max_pairs.saturating_mul(ff_exp);
        if self.gate_buf.capacity() < need_gu {
            self.gate_buf.reserve(need_gu - self.gate_buf.len());
        }
        if self.up_buf.capacity() < need_gu {
            self.up_buf.reserve(need_gu - self.up_buf.len());
        }
        let nb_ff_k = ff_exp / QK_K;
        if nb_ff_k > 0 {
            let need = max_pairs.saturating_mul(nb_ff_k);
            if self.down_q8k.capacity() < need {
                self.down_q8k.reserve(need - self.down_q8k.len());
            }
        }
        let need_out = max_pairs.saturating_mul(latent);
        if self.task_outs.capacity() < need_out {
            self.task_outs.reserve(need_out - self.task_outs.len());
        }
        if self.tok_pair_offsets.capacity() < max_m + 1 {
            self.tok_pair_offsets
                .reserve(max_m + 1 - self.tok_pair_offsets.len());
        }
        if self.tok_pair_cursor.capacity() < max_m {
            self.tok_pair_cursor
                .reserve(max_m - self.tok_pair_cursor.len());
        }
        if self.tok_pair_out_offs.capacity() < max_pairs {
            self.tok_pair_out_offs
                .reserve(max_pairs - self.tok_pair_out_offs.len());
        }
        if self.tok_pair_weights.capacity() < max_pairs {
            self.tok_pair_weights
                .reserve(max_pairs - self.tok_pair_weights.len());
        }
    }
}

#[derive(Clone, Copy)]
enum PoolDispatch<'a> {
    Seq,
    Main(&'a PinnedWorkerPool),
    Workers(&'a WorkerPoolRef),
}

impl PoolDispatch<'_> {
    #[inline]
    fn team_hint(self) -> usize {
        match self {
            Self::Seq => 1,
            Self::Main(p) => p.n_threads().max(1),
            Self::Workers(w) => w.n_threads().saturating_sub(1).max(1),
        }
    }

    fn run_team<C: Sync>(self, ctx: &C, func: fn(&C, usize, usize, &SpinBarrier)) {
        match self {
            Self::Seq => {
                let b = SpinBarrier::new(1);
                func(ctx, 0, 1, &b);
            }
            Self::Main(p) => p.run_team(ctx, func),
            Self::Workers(w) => w.run_team_workers(ctx, func),
        }
    }
}

#[inline]
fn choose_chunk_rgs(total_rgs: usize, n_active: usize, team_hint: usize) -> usize {
    if team_hint <= 1 || total_rgs <= 4 {
        return total_rgs.max(1);
    }
    let target_chunks = (team_hint * 24).max(1);
    let chunks_per_exp = target_chunks.div_ceil(n_active.max(1)).clamp(1, total_rgs);
    let raw = total_rgs.div_ceil(chunks_per_exp);
    if raw > 4 {
        ((raw + 3) & !3).min(total_rgs)
    } else {
        raw.max(1)
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_kquant_moe_batch_r4_impl(
    dispatch: PoolDispatch<'_>,
    experts: &[Option<KQuantExpertR4View<'_>>],
    latent: usize,
    ff_exp: usize,
    top_k: usize,
    m: usize,
    z_in: &[f32],
    expert_ids: &[i32],
    expert_weights: &[f32],
    swiglu_limit: Option<f32>,
    z_out: &mut [f32],
    scratch: &mut KQuantMoeScratch,
) -> Result<(), String> {
    if z_in.len() != m * latent {
        return Err(format!(
            "eval_kquant_moe_batch_r4: z_in len {} != m*latent {}",
            z_in.len(),
            m * latent
        ));
    }
    if z_out.len() != m * latent {
        return Err(format!(
            "eval_kquant_moe_batch_r4: z_out len {} != m*latent {}",
            z_out.len(),
            m * latent
        ));
    }
    if expert_ids.len() != m * top_k || expert_weights.len() != m * top_k {
        return Err(format!(
            "eval_kquant_moe_batch_r4: routing slice len mismatch (m={m} top_k={top_k})"
        ));
    }
    if m == 0 || top_k == 0 {
        return Ok(());
    }

    let n_exp = experts.len();
    if scratch.exp_counts.len() < n_exp {
        scratch.exp_counts.resize(n_exp, 0);
    }
    scratch.exp_counts[..n_exp].fill(0);
    scratch.active_eids.clear();

    let mut any_k_in = false;
    let mut any_8_in = false;
    let mut any_k_down = false;
    let mut any_8_down = false;

    for tok in 0..m {
        for slot in 0..top_k {
            let idx = tok * top_k + slot;
            let raw_eid = expert_ids[idx];
            if raw_eid < 0 {
                continue;
            }
            let eid = raw_eid as usize;
            if eid >= n_exp {
                return Err(format!(
                    "eval_kquant_moe_batch_r4: expert_id {eid} >= n_experts {n_exp}"
                ));
            }
            let Some(view) = experts[eid] else {
                continue;
            };
            if scratch.exp_counts[eid] == 0 {
                let g_exp = r4_matrix_bytes(view.gate_ty, ff_exp, latent)?;
                if view.gate_r4.len() != g_exp {
                    return Err(format!(
                        "eval_kquant_moe_batch_r4: expert {eid} gate_r4 len {} != expected {g_exp}",
                        view.gate_r4.len()
                    ));
                }
                let u_exp = r4_matrix_bytes(view.up_ty, ff_exp, latent)?;
                if view.up_r4.len() != u_exp {
                    return Err(format!(
                        "eval_kquant_moe_batch_r4: expert {eid} up_r4 len {} != expected {u_exp}",
                        view.up_r4.len()
                    ));
                }
                let d_exp = r4_matrix_bytes(view.down_ty, latent, ff_exp)?;
                if view.down_r4.len() != d_exp {
                    return Err(format!(
                        "eval_kquant_moe_batch_r4: expert {eid} down_r4 len {} != expected {d_exp}",
                        view.down_r4.len()
                    ));
                }
                let gate_is_8 = matches!(view.gate_ty, GgmlType::Q8_0 | GgmlType::MXFP4);
                let up_is_8 = matches!(view.up_ty, GgmlType::Q8_0 | GgmlType::MXFP4);
                let down_is_8 = matches!(view.down_ty, GgmlType::Q8_0 | GgmlType::MXFP4);
                if !gate_is_8 || !up_is_8 {
                    any_k_in = true;
                }
                if gate_is_8 || up_is_8 {
                    any_8_in = true;
                }
                if !down_is_8 {
                    any_k_down = true;
                } else {
                    any_8_down = true;
                }
                scratch.active_eids.push(eid);
            }
            scratch.exp_counts[eid] += 1;
        }
    }

    let n_active = scratch.active_eids.len();
    if n_active == 0 {
        return Ok(());
    }
    scratch.active_eids.sort_unstable_by_key(|&eid| {
        if let Some(v) = experts[eid] {
            (
                v.gate_r4.as_ptr() as usize,
                v.up_r4.as_ptr() as usize,
                v.down_r4.as_ptr() as usize,
                eid,
            )
        } else {
            (usize::MAX, usize::MAX, usize::MAX, eid)
        }
    });

    scratch.dn_order.clear();
    scratch.dn_order.extend(0..n_active);
    scratch.dn_order.sort_unstable_by_key(|&ai| {
        let eid = scratch.active_eids[ai];
        if let Some(v) = experts[eid] {
            (v.down_r4.as_ptr() as usize, eid)
        } else {
            (usize::MAX, eid)
        }
    });

    scratch.reduce_order.clear();
    scratch.reduce_order.extend(0..n_active);
    scratch
        .reduce_order
        .sort_unstable_by_key(|&ai| scratch.active_eids[ai]);

    if scratch.exp_cursor.len() < n_exp {
        scratch.exp_cursor.resize(n_exp, 0);
    }
    scratch.active_offsets.clear();
    scratch.active_offsets.reserve(n_active + 1);
    let mut total_pairs = 0usize;
    for &eid in &scratch.active_eids {
        scratch.active_offsets.push(total_pairs);
        scratch.exp_cursor[eid] = total_pairs;
        total_pairs += scratch.exp_counts[eid];
    }
    scratch.active_offsets.push(total_pairs);

    if scratch.tok_indices.len() < total_pairs {
        scratch.tok_indices.resize(total_pairs, 0);
    }
    if scratch.tok_weights.len() < total_pairs {
        scratch.tok_weights.resize(total_pairs, 0.0);
    }

    for tok in 0..m {
        for slot in 0..top_k {
            let idx = tok * top_k + slot;
            let raw_eid = expert_ids[idx];
            if raw_eid < 0 {
                continue;
            }
            let eid = raw_eid as usize;
            if experts[eid].is_none() {
                continue;
            }
            let pos = scratch.exp_cursor[eid];
            scratch.exp_cursor[eid] = pos + 1;
            scratch.tok_indices[pos] = tok;
            scratch.tok_weights[pos] = expert_weights[idx];
        }
    }

    if scratch.pair_down_is_q80.len() < total_pairs {
        scratch.pair_down_is_q80.resize(total_pairs, 0);
    }
    for (ai, &eid) in scratch.active_eids.iter().enumerate() {
        let off = scratch.active_offsets[ai];
        let end = scratch.active_offsets[ai + 1];
        let is_q80 = match experts[eid] {
            Some(v) if matches!(v.down_ty, GgmlType::Q8_0 | GgmlType::MXFP4) => 1u8,
            _ => 0u8,
        };
        scratch.pair_down_is_q80[off..end].fill(is_q80);
    }

    if scratch.tok_pair_offsets.len() < m + 1 {
        scratch.tok_pair_offsets.resize(m + 1, 0);
    }
    scratch.tok_pair_offsets[..m + 1].fill(0);
    for pos in 0..total_pairs {
        scratch.tok_pair_offsets[scratch.tok_indices[pos] + 1] += 1;
    }
    for tok in 0..m {
        scratch.tok_pair_offsets[tok + 1] += scratch.tok_pair_offsets[tok];
    }
    if scratch.tok_pair_cursor.len() < m {
        scratch.tok_pair_cursor.resize(m, 0);
    }
    scratch.tok_pair_cursor[..m].copy_from_slice(&scratch.tok_pair_offsets[..m]);
    if scratch.tok_pair_out_offs.len() < total_pairs {
        scratch.tok_pair_out_offs.resize(total_pairs, 0);
    }
    if scratch.tok_pair_weights.len() < total_pairs {
        scratch.tok_pair_weights.resize(total_pairs, 0.0);
    }
    for &ai in &scratch.reduce_order {
        let start = scratch.active_offsets[ai];
        let end = scratch.active_offsets[ai + 1];
        for pos in start..end {
            let tok = scratch.tok_indices[pos];
            let c = scratch.tok_pair_cursor[tok];
            scratch.tok_pair_cursor[tok] = c + 1;
            scratch.tok_pair_out_offs[c] = pos * latent;
            scratch.tok_pair_weights[c] = scratch.tok_weights[pos];
        }
    }

    let nb_lat_k = if any_k_in { latent / QK_K } else { 0 };
    let nb_lat_8 = if any_8_in { latent / QK_Q8_0 } else { 0 };
    let nb_ff_k = if any_k_down { ff_exp / QK_K } else { 0 };
    let nb_ff_8 = if any_8_down { ff_exp / QK_Q8_0 } else { 0 };

    if any_k_in {
        let need = m * nb_lat_k;
        if scratch.z_in_q8k.len() < need {
            scratch.z_in_q8k.resize(need, BlockQ8K::default());
        }
    }
    if any_8_in {
        let need = m * nb_lat_8;
        if scratch.z_in_q80.len() < need {
            scratch.z_in_q80.resize(need, BlockQ8_0Act::default());
        }
    }
    let need_gu = total_pairs * ff_exp;
    if scratch.gate_buf.len() < need_gu {
        scratch.gate_buf.resize(need_gu, 0.0);
    }
    if scratch.up_buf.len() < need_gu {
        scratch.up_buf.resize(need_gu, 0.0);
    }
    if any_k_down {
        let need = total_pairs * nb_ff_k;
        if scratch.down_q8k.len() < need {
            scratch.down_q8k.resize(need, BlockQ8K::default());
        }
    }
    if any_8_down {
        let need = total_pairs * nb_ff_8;
        if scratch.down_q80.len() < need {
            scratch.down_q80.resize(need, BlockQ8_0Act::default());
        }
    }
    let need_out = total_pairs * latent;
    if scratch.task_outs.len() < need_out {
        scratch.task_outs.resize(need_out, 0.0);
    }

    let gu_rgs = r4_n_groups(ff_exp);
    let dn_rgs = r4_n_groups(latent);
    let team_hint = dispatch.team_hint();
    let gu_chunk_rgs = choose_chunk_rgs(gu_rgs, n_active, team_hint);
    let dn_chunk_rgs = choose_chunk_rgs(dn_rgs, n_active, team_hint);
    let gu_chunks_per_exp = gu_rgs.div_ceil(gu_chunk_rgs);
    let dn_chunks_per_exp = dn_rgs.div_ceil(dn_chunk_rgs);
    let total_gu_chunks = n_active * gu_chunks_per_exp;
    let total_dn_chunks = n_active * dn_chunks_per_exp;

    struct SyncMutPtr<T>(*mut T);
    // SAFETY: Team phases enforce strictly disjoint per-task writable slices separated by Acquire-Release SpinBarriers.
    unsafe impl<T> Send for SyncMutPtr<T> {}
    // SAFETY: Disjoint per-task ranges never alias across threads within any phase.
    unsafe impl<T> Sync for SyncMutPtr<T> {}

    struct TeamCtx<'a> {
        experts: &'a [Option<KQuantExpertR4View<'a>>],
        active_eids: &'a [usize],
        dn_order: &'a [usize],
        active_offsets: &'a [usize],
        tok_indices: &'a [usize],
        pair_down_is_q80: &'a [u8],
        tok_pair_offsets: &'a [usize],
        tok_pair_out_offs: &'a [usize],
        tok_pair_weights: &'a [f32],
        z_in: &'a [f32],
        latent: usize,
        ff_exp: usize,
        m: usize,
        total_pairs: usize,
        any_k_in: bool,
        any_8_in: bool,
        any_k_down: bool,
        any_8_down: bool,
        nb_lat_k: usize,
        nb_lat_8: usize,
        nb_ff_k: usize,
        nb_ff_8: usize,
        gu_rgs: usize,
        dn_rgs: usize,
        gu_chunk_rgs: usize,
        dn_chunk_rgs: usize,
        gu_chunks_per_exp: usize,
        dn_chunks_per_exp: usize,
        total_gu_chunks: usize,
        total_dn_chunks: usize,
        swiglu_limit: Option<f32>,
        z_in_q8k_ptr: SyncMutPtr<BlockQ8K>,
        z_in_q80_ptr: SyncMutPtr<BlockQ8_0Act>,
        gate_ptr: SyncMutPtr<f32>,
        up_ptr: SyncMutPtr<f32>,
        down_q8k_ptr: SyncMutPtr<BlockQ8K>,
        down_q80_ptr: SyncMutPtr<BlockQ8_0Act>,
        task_outs_ptr: SyncMutPtr<f32>,
        z_out_ptr: SyncMutPtr<f32>,
        gu_next: AtomicUsize,
        dn_next: AtomicUsize,
    }

    fn team_worker(ctx: &TeamCtx<'_>, tid: usize, team: usize, bar: &SpinBarrier) {
        let mut sense = 0usize;

        let mut tok = tid;
        while tok < ctx.m {
            let row = &ctx.z_in[tok * ctx.latent..(tok + 1) * ctx.latent];
            if ctx.any_k_in {
                // SAFETY: Each tok owns disjoint z_in_q8k[tok*nb_lat_k .. (tok+1)*nb_lat_k] before barrier 1.
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(
                        ctx.z_in_q8k_ptr.0.add(tok * ctx.nb_lat_k),
                        ctx.nb_lat_k,
                    )
                };
                quantize_row_q8_k(row, dst);
            }
            if ctx.any_8_in {
                // SAFETY: Each tok owns disjoint z_in_q80[tok*nb_lat_8 .. (tok+1)*nb_lat_8] before barrier 1.
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(
                        ctx.z_in_q80_ptr.0.add(tok * ctx.nb_lat_8),
                        ctx.nb_lat_8,
                    )
                };
                quantize_row_q8_0_act(row, dst);
            }
            tok += team;
        }
        bar.wait(&mut sense);

        // SAFETY: Barrier 1 completed all Phase-0 writes; z_in_q8k and z_in_q80 are read-only in Phase 1.
        let z_in_q8k = unsafe {
            core::slice::from_raw_parts(ctx.z_in_q8k_ptr.0 as *const BlockQ8K, ctx.m * ctx.nb_lat_k)
        };
        // SAFETY: Barrier 1 completed all Phase-0 writes; z_in_q80 is read-only in Phase 1.
        let z_in_q80 = unsafe {
            core::slice::from_raw_parts(
                ctx.z_in_q80_ptr.0 as *const BlockQ8_0Act,
                ctx.m * ctx.nb_lat_8,
            )
        };

        loop {
            let idx = ctx.gu_next.fetch_add(1, Ordering::Relaxed);
            if idx >= ctx.total_gu_chunks {
                break;
            }
            let ai = idx / ctx.gu_chunks_per_exp;
            let ci = idx % ctx.gu_chunks_per_exp;
            let rg0 = ci * ctx.gu_chunk_rgs;
            let rg1 = (rg0 + ctx.gu_chunk_rgs).min(ctx.gu_rgs);
            if rg0 >= rg1 {
                continue;
            }
            let eid = ctx.active_eids[ai];
            let Some(view) = ctx.experts[eid] else {
                continue;
            };
            let off = ctx.active_offsets[ai];
            let tm = ctx.active_offsets[ai + 1] - off;
            let tids = &ctx.tok_indices[off..off + tm];
            // SAFETY: off * ff_exp + tm * ff_exp <= total_pairs * ff_exp; chunk (ai, ci) owns disjoint rows r0..r1.
            let g_base = unsafe { ctx.gate_ptr.0.add(off * ctx.ff_exp) };
            // SAFETY: off * ff_exp + tm * ff_exp <= total_pairs * ff_exp; chunk (ai, ci) owns disjoint rows r0..r1.
            let u_base = unsafe { ctx.up_ptr.0.add(off * ctx.ff_exp) };

            if view.gate_ty == GgmlType::Q8_0 {
                // SAFETY: Validated expert buffer lengths and disjoint per-chunk row range rg0..rg1.
                unsafe {
                    matmul_q8_0_r4_rows_dispatch(
                        view.gate_r4,
                        ctx.ff_exp,
                        ctx.nb_lat_8,
                        rg0,
                        rg1,
                        z_in_q80,
                        Some(tids),
                        tm,
                        g_base,
                        ctx.ff_exp,
                    );
                }
            } else if view.gate_ty == GgmlType::MXFP4 {
                // SAFETY: Validated expert buffer lengths and disjoint per-chunk row range rg0..rg1.
                unsafe {
                    matmul_mxfp4_r4_rows_dispatch(
                        view.gate_r4,
                        ctx.ff_exp,
                        ctx.nb_lat_8,
                        rg0,
                        rg1,
                        z_in_q80,
                        Some(tids),
                        tm,
                        g_base,
                        ctx.ff_exp,
                    );
                }
            } else if let Some(kt) = KQuantR4Type::from_ggml(view.gate_ty) {
                // SAFETY: Validated expert buffer lengths and disjoint per-chunk row range rg0..rg1.
                unsafe {
                    matmul_kquant_r4_rows_dispatch(
                        kt,
                        view.gate_r4,
                        ctx.ff_exp,
                        ctx.nb_lat_k,
                        rg0,
                        rg1,
                        z_in_q8k,
                        Some(tids),
                        tm,
                        g_base,
                        ctx.ff_exp,
                    );
                }
            }

            if view.up_ty == GgmlType::Q8_0 {
                // SAFETY: Validated expert buffer lengths and disjoint per-chunk row range rg0..rg1.
                unsafe {
                    matmul_q8_0_r4_rows_dispatch(
                        view.up_r4,
                        ctx.ff_exp,
                        ctx.nb_lat_8,
                        rg0,
                        rg1,
                        z_in_q80,
                        Some(tids),
                        tm,
                        u_base,
                        ctx.ff_exp,
                    );
                }
            } else if view.up_ty == GgmlType::MXFP4 {
                // SAFETY: Validated expert buffer lengths and disjoint per-chunk row range rg0..rg1.
                unsafe {
                    matmul_mxfp4_r4_rows_dispatch(
                        view.up_r4,
                        ctx.ff_exp,
                        ctx.nb_lat_8,
                        rg0,
                        rg1,
                        z_in_q80,
                        Some(tids),
                        tm,
                        u_base,
                        ctx.ff_exp,
                    );
                }
            } else if let Some(kt) = KQuantR4Type::from_ggml(view.up_ty) {
                // SAFETY: Validated expert buffer lengths and disjoint per-chunk row range rg0..rg1.
                unsafe {
                    matmul_kquant_r4_rows_dispatch(
                        kt,
                        view.up_r4,
                        ctx.ff_exp,
                        ctx.nb_lat_k,
                        rg0,
                        rg1,
                        z_in_q8k,
                        Some(tids),
                        tm,
                        u_base,
                        ctx.ff_exp,
                    );
                }
            }

            let r0 = rg0 * R4_GROUP;
            let r1 = (rg1 * R4_GROUP).min(ctx.ff_exp);
            let r_len = r1 - r0;
            for t in 0..tm {
                // SAFETY: Disjoint column slice [r0..r1) for local token t owned exclusively by chunk (ai, ci).
                let g_sl = unsafe {
                    core::slice::from_raw_parts_mut(g_base.add(t * ctx.ff_exp + r0), r_len)
                };
                // SAFETY: Disjoint column slice [r0..r1) for local token t owned exclusively by chunk (ai, ci).
                let u_sl =
                    unsafe { core::slice::from_raw_parts(u_base.add(t * ctx.ff_exp + r0), r_len) };
                if let Some(lim) = ctx.swiglu_limit {
                    swiglu_limit_inplace(g_sl, u_sl, lim);
                } else {
                    swiglu_unclamped_inplace(g_sl, u_sl);
                }
            }
        }
        bar.wait(&mut sense);

        let mut pos = tid;
        while pos < ctx.total_pairs {
            // SAFETY: Barrier 2 completed all Phase-1 gate_buf writes; gate_buf is read-only in Phase 2.
            let g_row = unsafe {
                core::slice::from_raw_parts(ctx.gate_ptr.0.add(pos * ctx.ff_exp), ctx.ff_exp)
            };
            if ctx.pair_down_is_q80[pos] != 0 {
                if ctx.any_8_down {
                    // SAFETY: Each pos owns disjoint down_q80[pos*nb_ff_8 .. (pos+1)*nb_ff_8].
                    let dst = unsafe {
                        core::slice::from_raw_parts_mut(
                            ctx.down_q80_ptr.0.add(pos * ctx.nb_ff_8),
                            ctx.nb_ff_8,
                        )
                    };
                    quantize_row_q8_0_act(g_row, dst);
                }
            } else if ctx.any_k_down {
                // SAFETY: Each pos owns disjoint down_q8k[pos*nb_ff_k .. (pos+1)*nb_ff_k].
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(
                        ctx.down_q8k_ptr.0.add(pos * ctx.nb_ff_k),
                        ctx.nb_ff_k,
                    )
                };
                quantize_row_q8_k(g_row, dst);
            }
            pos += team;
        }
        bar.wait(&mut sense);

        // SAFETY: Barrier 3 completed all Phase-2 writes; down_q8k is read-only in Phase 3.
        let down_q8k = unsafe {
            core::slice::from_raw_parts(
                ctx.down_q8k_ptr.0 as *const BlockQ8K,
                ctx.total_pairs * ctx.nb_ff_k,
            )
        };
        // SAFETY: Barrier 3 completed all Phase-2 writes; down_q80 is read-only in Phase 3.
        let down_q80 = unsafe {
            core::slice::from_raw_parts(
                ctx.down_q80_ptr.0 as *const BlockQ8_0Act,
                ctx.total_pairs * ctx.nb_ff_8,
            )
        };

        loop {
            let idx = ctx.dn_next.fetch_add(1, Ordering::Relaxed);
            if idx >= ctx.total_dn_chunks {
                break;
            }
            let ai = ctx.dn_order[idx / ctx.dn_chunks_per_exp];
            let ci = idx % ctx.dn_chunks_per_exp;
            let rg0 = ci * ctx.dn_chunk_rgs;
            let rg1 = (rg0 + ctx.dn_chunk_rgs).min(ctx.dn_rgs);
            if rg0 >= rg1 {
                continue;
            }
            let eid = ctx.active_eids[ai];
            let Some(view) = ctx.experts[eid] else {
                continue;
            };
            let off = ctx.active_offsets[ai];
            let tm = ctx.active_offsets[ai + 1] - off;
            // SAFETY: off * latent + tm * latent <= total_pairs * latent; chunk (ai, ci) writes disjoint rows rg0..rg1.
            let out_base = unsafe { ctx.task_outs_ptr.0.add(off * ctx.latent) };

            if view.down_ty == GgmlType::Q8_0 {
                let x_sub = &down_q80[off * ctx.nb_ff_8..(off + tm) * ctx.nb_ff_8];
                // SAFETY: Validated expert down_r4 length and disjoint per-chunk row range rg0..rg1.
                unsafe {
                    matmul_q8_0_r4_rows_dispatch(
                        view.down_r4,
                        ctx.latent,
                        ctx.nb_ff_8,
                        rg0,
                        rg1,
                        x_sub,
                        None,
                        tm,
                        out_base,
                        ctx.latent,
                    );
                }
            } else if view.down_ty == GgmlType::MXFP4 {
                let x_sub = &down_q80[off * ctx.nb_ff_8..(off + tm) * ctx.nb_ff_8];
                // SAFETY: Validated expert down_r4 length and disjoint per-chunk row range rg0..rg1.
                unsafe {
                    matmul_mxfp4_r4_rows_dispatch(
                        view.down_r4,
                        ctx.latent,
                        ctx.nb_ff_8,
                        rg0,
                        rg1,
                        x_sub,
                        None,
                        tm,
                        out_base,
                        ctx.latent,
                    );
                }
            } else if let Some(kt) = KQuantR4Type::from_ggml(view.down_ty) {
                let x_sub = &down_q8k[off * ctx.nb_ff_k..(off + tm) * ctx.nb_ff_k];
                // SAFETY: Validated expert down_r4 length and disjoint per-chunk row range rg0..rg1.
                unsafe {
                    matmul_kquant_r4_rows_dispatch(
                        kt,
                        view.down_r4,
                        ctx.latent,
                        ctx.nb_ff_k,
                        rg0,
                        rg1,
                        x_sub,
                        None,
                        tm,
                        out_base,
                        ctx.latent,
                    );
                }
            }
        }
        bar.wait(&mut sense);

        // SAFETY: Barrier 4 completed all Phase-3 task_outs writes; task_outs is read-only in Phase 4.
        let task_outs = unsafe {
            core::slice::from_raw_parts(
                ctx.task_outs_ptr.0 as *const f32,
                ctx.total_pairs * ctx.latent,
            )
        };
        let mut rtok = tid;
        while rtok < ctx.m {
            let start = ctx.tok_pair_offsets[rtok];
            let end = ctx.tok_pair_offsets[rtok + 1];
            if start < end {
                // SAFETY: Each rtok owns disjoint z_out[rtok*latent .. (rtok+1)*latent].
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(
                        ctx.z_out_ptr.0.add(rtok * ctx.latent),
                        ctx.latent,
                    )
                };
                for c in start..end {
                    let src_off = ctx.tok_pair_out_offs[c];
                    let src = &task_outs[src_off..src_off + ctx.latent];
                    fmadd_scaled_f32_inplace(dst, src, ctx.tok_pair_weights[c]);
                }
            }
            rtok += team;
        }
    }

    let ctx = TeamCtx {
        experts,
        active_eids: &scratch.active_eids,
        dn_order: &scratch.dn_order,
        active_offsets: &scratch.active_offsets,
        tok_indices: &scratch.tok_indices[..total_pairs],
        pair_down_is_q80: &scratch.pair_down_is_q80[..total_pairs],
        tok_pair_offsets: &scratch.tok_pair_offsets[..m + 1],
        tok_pair_out_offs: &scratch.tok_pair_out_offs[..total_pairs],
        tok_pair_weights: &scratch.tok_pair_weights[..total_pairs],
        z_in,
        latent,
        ff_exp,
        m,
        total_pairs,
        any_k_in,
        any_8_in,
        any_k_down,
        any_8_down,
        nb_lat_k,
        nb_lat_8,
        nb_ff_k,
        nb_ff_8,
        gu_rgs,
        dn_rgs,
        gu_chunk_rgs,
        dn_chunk_rgs,
        gu_chunks_per_exp,
        dn_chunks_per_exp,
        total_gu_chunks,
        total_dn_chunks,
        swiglu_limit,
        z_in_q8k_ptr: SyncMutPtr(scratch.z_in_q8k.as_mut_ptr()),
        z_in_q80_ptr: SyncMutPtr(scratch.z_in_q80.as_mut_ptr()),
        gate_ptr: SyncMutPtr(scratch.gate_buf.as_mut_ptr()),
        up_ptr: SyncMutPtr(scratch.up_buf.as_mut_ptr()),
        down_q8k_ptr: SyncMutPtr(scratch.down_q8k.as_mut_ptr()),
        down_q80_ptr: SyncMutPtr(scratch.down_q80.as_mut_ptr()),
        task_outs_ptr: SyncMutPtr(scratch.task_outs.as_mut_ptr()),
        z_out_ptr: SyncMutPtr(z_out.as_mut_ptr()),
        gu_next: AtomicUsize::new(0),
        dn_next: AtomicUsize::new(0),
    };

    dispatch.run_team(&ctx, team_worker);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn eval_kquant_moe_batch_r4_with_scratch(
    pool: Option<&PinnedWorkerPool>,
    experts: &[Option<KQuantExpertR4View<'_>>],
    latent: usize,
    ff_exp: usize,
    top_k: usize,
    m: usize,
    z_in: &[f32],
    expert_ids: &[i32],
    expert_weights: &[f32],
    swiglu_limit: Option<f32>,
    z_out: &mut [f32],
    scratch: &mut KQuantMoeScratch,
) -> Result<(), String> {
    let dispatch = match pool {
        Some(p) if p.n_threads() > 1 => PoolDispatch::Main(p),
        _ => PoolDispatch::Seq,
    };
    eval_kquant_moe_batch_r4_impl(
        dispatch,
        experts,
        latent,
        ff_exp,
        top_k,
        m,
        z_in,
        expert_ids,
        expert_weights,
        swiglu_limit,
        z_out,
        scratch,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn eval_kquant_moe_batch_r4_workers(
    pool: &WorkerPoolRef,
    experts: &[Option<KQuantExpertR4View<'_>>],
    latent: usize,
    ff_exp: usize,
    top_k: usize,
    m: usize,
    z_in: &[f32],
    expert_ids: &[i32],
    expert_weights: &[f32],
    swiglu_limit: Option<f32>,
    z_out: &mut [f32],
    scratch: &mut KQuantMoeScratch,
) -> Result<(), String> {
    eval_kquant_moe_batch_r4_impl(
        PoolDispatch::Workers(pool),
        experts,
        latent,
        ff_exp,
        top_k,
        m,
        z_in,
        expert_ids,
        expert_weights,
        swiglu_limit,
        z_out,
        scratch,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn eval_kquant_moe_batch_r4(
    pool: Option<&PinnedWorkerPool>,
    experts: &[Option<KQuantExpertR4View<'_>>],
    latent: usize,
    ff_exp: usize,
    top_k: usize,
    m: usize,
    z_in: &[f32],
    expert_ids: &[i32],
    expert_weights: &[f32],
    swiglu_limit: Option<f32>,
    z_out: &mut [f32],
) -> Result<(), String> {
    let mut scratch = KQuantMoeScratch::new();
    eval_kquant_moe_batch_r4_with_scratch(
        pool,
        experts,
        latent,
        ff_exp,
        top_k,
        m,
        z_in,
        expert_ids,
        expert_weights,
        swiglu_limit,
        z_out,
        &mut scratch,
    )
}
