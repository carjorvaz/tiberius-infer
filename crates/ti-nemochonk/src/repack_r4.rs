use std::collections::BTreeMap;
use std::fs::File;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use ti_cpu::worker_pool::{PinnedWorkerPool, SpinBarrier};
#[cfg(not(miri))]
use ti_format::MmapFile;
use ti_format::gguf::{GgmlType, GgufModel};
use ti_moe::dax_throttle::{
    DaxStepDecision, DaxThermalThrottle, DaxThrottleConfig, DaxThrottleMode,
};
use ti_moe::tables::{e8m0_to_fp32_half, KVALUES_MXFP4_X2};

use crate::config::{
    NemoChonkConfig, NemoChonkFfnTensors, NemoChonkTensorMap, NemoChonkTensorSpec,
    NEMOCHONK_ZONE_A_CAP_MIB,
};
use crate::quants::{
    bf16_to_f32, f16_to_f32, matmul_mxfp4_r4_f32_exact, matmul_mxfp4_r4_q8_1,
    matmul_mxfp4_r4_q8_1_scalar, quantize_row_q8_1, BlockMxfp4R4, BlockQ8_1, BLOCK_MXFP4_BYTES,
    BLOCK_Q4_K_BYTES, BLOCK_Q8_0_BYTES, QK8_0, QK_K, QK_MXFP4, R4_GROUP_ROWS,
};

pub const NEMOCHONK_ZONE_A_MAX_BYTES: usize = NEMOCHONK_ZONE_A_CAP_MIB * 1024 * 1024;
pub const HUGE_PAGE_1GIB: usize = 1024 * 1024 * 1024;
pub const HUGETLB_1G_MAX_WASTE_BYTES: usize = 256 * 1024 * 1024;
const ARENA_SLOT_ALIGN: usize = 64;

#[inline]
pub const fn plan_nemochonk_hugetlb_1g_bytes(
    capacity: usize,
    max_zone_a_bytes: usize,
    enabled: bool,
) -> Option<usize> {
    if !enabled || capacity < HUGE_PAGE_1GIB || capacity > max_zone_a_bytes {
        return None;
    }
    let rem = capacity % HUGE_PAGE_1GIB;
    if rem == 0 {
        return Some(capacity);
    }
    let waste = HUGE_PAGE_1GIB - rem;
    if waste > HUGETLB_1G_MAX_WASTE_BYTES {
        return None;
    }
    let Some(rounded) = capacity.checked_add(waste) else {
        return None;
    };
    if rounded <= max_zone_a_bytes {
        Some(rounded)
    } else {
        None
    }
}

#[inline(always)]
pub const fn r4_n_groups(rows: usize) -> usize {
    rows.div_ceil(R4_GROUP_ROWS)
}

#[inline]
pub fn r4_block_count(rows: usize, cols: usize) -> Result<usize, String> {
    if rows == 0 || cols == 0 || cols % QK_MXFP4 != 0 {
        return Err(format!(
            "invalid MXFP4 R4 dims rows={rows} cols={cols} (cols must be non-zero multiple of {QK_MXFP4})"
        ));
    }
    let nb = cols / QK_MXFP4;
    r4_n_groups(rows)
        .checked_mul(nb)
        .ok_or_else(|| "MXFP4 R4 block count overflow".to_string())
}

#[inline]
pub fn r4_matrix_bytes(rows: usize, cols: usize) -> Result<usize, String> {
    r4_block_count(rows, cols)?
        .checked_mul(core::mem::size_of::<BlockMxfp4R4>())
        .ok_or_else(|| "MXFP4 R4 byte size overflow".to_string())
}

pub fn repack_mxfp4_to_r4_into(
    raw_row_major: &[u8],
    rows: usize,
    cols: usize,
    dst: &mut [BlockMxfp4R4],
) -> Result<(), String> {
    let total_blocks = r4_block_count(rows, cols)?;
    let nb = cols / QK_MXFP4;
    let row_bytes = nb
        .checked_mul(BLOCK_MXFP4_BYTES)
        .ok_or_else(|| "MXFP4 row_bytes overflow".to_string())?;
    let expected_raw = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| "MXFP4 raw byte size overflow".to_string())?;
    if raw_row_major.len() != expected_raw {
        return Err(format!(
            "repack_mxfp4_to_r4_into raw len {} != expected {expected_raw}",
            raw_row_major.len()
        ));
    }
    if dst.len() != total_blocks {
        return Err(format!(
            "repack_mxfp4_to_r4_into dst len {} != expected {total_blocks}",
            dst.len()
        ));
    }
    let n_groups = r4_n_groups(rows);
    for rg in 0..n_groups {
        let r_base = rg * R4_GROUP_ROWS;
        let valid_k = rows.saturating_sub(r_base).min(R4_GROUP_ROWS);
        let group_dst = &mut dst[rg * nb..(rg + 1) * nb];
        for b in 0..nb {
            let mut blk = BlockMxfp4R4::default();
            for k in 0..valid_k {
                let src_off = (r_base + k) * row_bytes + b * BLOCK_MXFP4_BYTES;
                blk.e[k] = raw_row_major[src_off];
                blk.qs[k].copy_from_slice(&raw_row_major[src_off + 1..src_off + 17]);
            }
            group_dst[b] = blk;
        }
    }
    Ok(())
}

pub fn repack_mxfp4_to_r4_bytes(
    raw_row_major: &[u8],
    rows: usize,
    cols: usize,
    dst_bytes: &mut [u8],
) -> Result<(), String> {
    let total_bytes = r4_matrix_bytes(rows, cols)?;
    let nb = cols / QK_MXFP4;
    let row_bytes = nb
        .checked_mul(BLOCK_MXFP4_BYTES)
        .ok_or_else(|| "MXFP4 row_bytes overflow".to_string())?;
    let expected_raw = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| "MXFP4 raw byte size overflow".to_string())?;
    if raw_row_major.len() != expected_raw {
        return Err(format!(
            "repack_mxfp4_to_r4_bytes raw len {} != expected {expected_raw}",
            raw_row_major.len()
        ));
    }
    if dst_bytes.len() != total_bytes {
        return Err(format!(
            "repack_mxfp4_to_r4_bytes dst len {} != expected {total_bytes}",
            dst_bytes.len()
        ));
    }
    let blk_size = core::mem::size_of::<BlockMxfp4R4>();
    let n_groups = r4_n_groups(rows);
    for rg in 0..n_groups {
        let r_base = rg * R4_GROUP_ROWS;
        let valid_k = rows.saturating_sub(r_base).min(R4_GROUP_ROWS);
        if valid_k == R4_GROUP_ROWS {
            let r0 = r_base * row_bytes;
            let r1 = (r_base + 1) * row_bytes;
            let r2 = (r_base + 2) * row_bytes;
            let r3 = (r_base + 3) * row_bytes;
            for b in 0..nb {
                let b_off = b * BLOCK_MXFP4_BYTES;
                let dst_off = (rg * nb + b) * blk_size;
                let dst_blk = &mut dst_bytes[dst_off..dst_off + blk_size];
                let s0 = r0 + b_off;
                let s1 = r1 + b_off;
                let s2 = r2 + b_off;
                let s3 = r3 + b_off;
                dst_blk[0..16].copy_from_slice(&raw_row_major[s0 + 1..s0 + 17]);
                dst_blk[16..32].copy_from_slice(&raw_row_major[s1 + 1..s1 + 17]);
                dst_blk[32..48].copy_from_slice(&raw_row_major[s2 + 1..s2 + 17]);
                dst_blk[48..64].copy_from_slice(&raw_row_major[s3 + 1..s3 + 17]);
                dst_blk[64] = raw_row_major[s0];
                dst_blk[65] = raw_row_major[s1];
                dst_blk[66] = raw_row_major[s2];
                dst_blk[67] = raw_row_major[s3];
            }
        } else {
            for b in 0..nb {
                let dst_off = (rg * nb + b) * blk_size;
                let dst_blk = &mut dst_bytes[dst_off..dst_off + blk_size];
                dst_blk.fill(0);
                for k in 0..valid_k {
                    let src_off = (r_base + k) * row_bytes + b * BLOCK_MXFP4_BYTES;
                    dst_blk[k * 16..(k + 1) * 16]
                        .copy_from_slice(&raw_row_major[src_off + 1..src_off + 17]);
                    dst_blk[64 + k] = raw_row_major[src_off];
                }
            }
        }
    }
    Ok(())
}

fn unrepack_r4_group_range(
    blocks: &[BlockMxfp4R4],
    rows: usize,
    nb: usize,
    row_bytes: usize,
    rg_start: usize,
    rg_end: usize,
    dst_slice: &mut [u8],
) {
    let r_origin = rg_start * R4_GROUP_ROWS;
    for rg in rg_start..rg_end {
        let r_base = rg * R4_GROUP_ROWS;
        let valid_k = rows.saturating_sub(r_base).min(R4_GROUP_ROWS);
        let group_src = &blocks[rg * nb..(rg + 1) * nb];
        for k in 0..valid_k {
            let local_r = (r_base + k) - r_origin;
            let row_dst = &mut dst_slice[local_r * row_bytes..(local_r + 1) * row_bytes];
            for b in 0..nb {
                let blk = &group_src[b];
                let dst_off = b * BLOCK_MXFP4_BYTES;
                row_dst[dst_off] = blk.e[k];
                row_dst[dst_off + 1..dst_off + 17].copy_from_slice(&blk.qs[k]);
            }
        }
    }
}

pub fn unrepack_mxfp4_from_r4_into(
    blocks: &[BlockMxfp4R4],
    rows: usize,
    cols: usize,
    dst_row_major: &mut [u8],
) -> Result<(), String> {
    let total_blocks = r4_block_count(rows, cols)?;
    let nb = cols / QK_MXFP4;
    let row_bytes = nb
        .checked_mul(BLOCK_MXFP4_BYTES)
        .ok_or_else(|| "MXFP4 row_bytes overflow".to_string())?;
    let expected_raw = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| "MXFP4 raw byte size overflow".to_string())?;
    if blocks.len() != total_blocks {
        return Err(format!(
            "unrepack_mxfp4_from_r4_into blocks len {} != expected {total_blocks}",
            blocks.len()
        ));
    }
    if dst_row_major.len() != expected_raw {
        return Err(format!(
            "unrepack_mxfp4_from_r4_into dst len {} != expected {expected_raw}",
            dst_row_major.len()
        ));
    }
    let n_groups = r4_n_groups(rows);
    unrepack_r4_group_range(blocks, rows, nb, row_bytes, 0, n_groups, dst_row_major);
    Ok(())
}

pub fn unrepack_mxfp4_from_r4_parallel(
    blocks: &[BlockMxfp4R4],
    rows: usize,
    cols: usize,
    dst_row_major: &mut [u8],
    pool: Option<&PinnedWorkerPool>,
) -> Result<(), String> {
    let total_blocks = r4_block_count(rows, cols)?;
    let nb = cols / QK_MXFP4;
    let row_bytes = nb
        .checked_mul(BLOCK_MXFP4_BYTES)
        .ok_or_else(|| "MXFP4 row_bytes overflow".to_string())?;
    let expected_raw = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| "MXFP4 raw byte size overflow".to_string())?;
    if blocks.len() != total_blocks {
        return Err(format!(
            "unrepack_mxfp4_from_r4_parallel blocks len {} != expected {total_blocks}",
            blocks.len()
        ));
    }
    if dst_row_major.len() != expected_raw {
        return Err(format!(
            "unrepack_mxfp4_from_r4_parallel dst len {} != expected {expected_raw}",
            dst_row_major.len()
        ));
    }
    let n_groups = r4_n_groups(rows);
    if let Some(p) = pool.filter(|p| p.n_threads() > 1 && n_groups >= 16) {
        const RG_CHUNK: usize = 16;
        let n_chunks = n_groups.div_ceil(RG_CHUNK);

        struct ParUnrepackR4Ctx<'a> {
            blocks: &'a [BlockMxfp4R4],
            rows: usize,
            nb: usize,
            row_bytes: usize,
            n_groups: usize,
            dst_ptr: ArenaSyncMutPtr<u8>,
        }

        fn worker_unrepack_r4(ctx: &ParUnrepackR4Ctx<'_>, c_idx: usize) {
            let rg0 = c_idx * RG_CHUNK;
            let rg1 = (rg0 + RG_CHUNK).min(ctx.n_groups);
            if rg0 >= rg1 {
                return;
            }
            let r0 = rg0 * R4_GROUP_ROWS;
            let r1 = (rg1 * R4_GROUP_ROWS).min(ctx.rows);
            let dst_off = r0 * ctx.row_bytes;
            let dst_len = (r1 - r0) * ctx.row_bytes;
            // SAFETY: Unique c_idx partitions 0..rows into strictly disjoint [r0..r1] row byte ranges.
            let dst_slice =
                unsafe { core::slice::from_raw_parts_mut(ctx.dst_ptr.0.add(dst_off), dst_len) };
            unrepack_r4_group_range(
                ctx.blocks,
                ctx.rows,
                ctx.nb,
                ctx.row_bytes,
                rg0,
                rg1,
                dst_slice,
            );
        }

        let ctx = ParUnrepackR4Ctx {
            blocks,
            rows,
            nb,
            row_bytes,
            n_groups,
            dst_ptr: ArenaSyncMutPtr(dst_row_major.as_mut_ptr()),
        };
        p.parallel_for(n_chunks, &ctx, worker_unrepack_r4);
        return Ok(());
    }
    unrepack_r4_group_range(blocks, rows, nb, row_bytes, 0, n_groups, dst_row_major);
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mxfp4R4Matrix {
    pub rows: usize,
    pub cols: usize,
    pub nb: usize,
    pub blocks: Vec<BlockMxfp4R4>,
}

impl Mxfp4R4Matrix {
    pub fn from_row_major(raw: &[u8], rows: usize, cols: usize) -> Result<Self, String> {
        let total_blocks = r4_block_count(rows, cols)?;
        let nb = cols / QK_MXFP4;
        let mut blocks = vec![BlockMxfp4R4::default(); total_blocks];
        repack_mxfp4_to_r4_into(raw, rows, cols, &mut blocks)?;
        Ok(Self {
            rows,
            cols,
            nb,
            blocks,
        })
    }

    pub fn unrepack_to_row_major(&self) -> Result<Vec<u8>, String> {
        let total = self
            .rows
            .checked_mul(self.nb)
            .and_then(|v| v.checked_mul(BLOCK_MXFP4_BYTES))
            .ok_or_else(|| "Mxfp4R4Matrix unrepack size overflow".to_string())?;
        let mut out = vec![0u8; total];
        unrepack_mxfp4_from_r4_into(&self.blocks, self.rows, self.cols, &mut out)?;
        Ok(out)
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.blocks.len() * core::mem::size_of::<BlockMxfp4R4>()
    }

    pub fn matvec_q8_1(&self, y: &[BlockQ8_1], out: &mut [f32]) -> Result<(), String> {
        matmul_mxfp4_r4_q8_1(&self.blocks, self.rows, self.nb, 0, self.rows, y, 1, out, self.rows)
    }

    pub fn matvec_q8_1_scalar(&self, y: &[BlockQ8_1], out: &mut [f32]) -> Result<(), String> {
        matmul_mxfp4_r4_q8_1_scalar(
            &self.blocks,
            self.rows,
            self.nb,
            0,
            self.rows,
            y,
            1,
            out,
            self.rows,
        )
    }

    pub fn matmul_q8_1(
        &self,
        y_rows: &[BlockQ8_1],
        m: usize,
        out: &mut [f32],
        out_stride: usize,
    ) -> Result<(), String> {
        matmul_mxfp4_r4_q8_1(
            &self.blocks,
            self.rows,
            self.nb,
            0,
            self.rows,
            y_rows,
            m,
            out,
            out_stride,
        )
    }

    pub fn matvec_f32_q8_1(
        &self,
        x: &[f32],
        q8_buf: &mut [BlockQ8_1],
        out: &mut [f32],
    ) -> Result<(), String> {
        quantize_row_q8_1(x, q8_buf)?;
        self.matvec_q8_1(q8_buf, out)
    }

    pub fn matvec_f32_exact(&self, x: &[f32], out: &mut [f32]) -> Result<(), String> {
        matmul_mxfp4_r4_f32_exact(&self.blocks, self.rows, self.nb, 0, self.rows, x, out)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SparseWDownStats {
    pub total_cols: usize,
    pub active_cols: usize,
    pub skipped_cols: usize,
    pub bytes_read: usize,
    pub dense_bytes: usize,
}

#[inline(always)]
pub const fn col_major_mxfp4_col_nibble_bytes(out_dim: usize) -> usize {
    (out_dim / QK_MXFP4) * 16 + (out_dim % QK_MXFP4).div_ceil(2)
}

#[inline]
pub fn col_major_mxfp4_group_bytes(out_dim: usize) -> Result<usize, String> {
    if out_dim == 0 {
        return Err("col_major_mxfp4 out_dim must be > 0".to_string());
    }
    let col_nb = col_major_mxfp4_col_nibble_bytes(out_dim);
    let cols_bytes = col_nb
        .checked_mul(QK_MXFP4)
        .ok_or_else(|| "col_major_mxfp4 group byte overflow".to_string())?;
    out_dim
        .checked_add(cols_bytes)
        .ok_or_else(|| "col_major_mxfp4 group total overflow".to_string())
}

#[inline]
pub fn col_major_mxfp4_bytes(out_dim: usize, inter_dim: usize) -> Result<usize, String> {
    if out_dim == 0 || inter_dim == 0 || inter_dim % QK_MXFP4 != 0 {
        return Err(format!(
            "invalid col_major_mxfp4 dims out_dim={out_dim} inter_dim={inter_dim} (inter_dim must be non-zero multiple of {QK_MXFP4})"
        ));
    }
    let nb_cols = inter_dim / QK_MXFP4;
    let group_bytes = col_major_mxfp4_group_bytes(out_dim)?;
    nb_cols
        .checked_mul(group_bytes)
        .ok_or_else(|| "col_major_mxfp4 total byte overflow".to_string())
}

pub fn repack_mxfp4_wdown_to_col_major_into(
    raw_row_major: &[u8],
    out_dim: usize,
    inter_dim: usize,
    dst: &mut [u8],
) -> Result<(), String> {
    let expected_dst = col_major_mxfp4_bytes(out_dim, inter_dim)?;
    let nb_cols = inter_dim / QK_MXFP4;
    let row_bytes = nb_cols
        .checked_mul(BLOCK_MXFP4_BYTES)
        .ok_or_else(|| "col_major_mxfp4 row_bytes overflow".to_string())?;
    let expected_raw = out_dim
        .checked_mul(row_bytes)
        .ok_or_else(|| "col_major_mxfp4 raw len overflow".to_string())?;
    if raw_row_major.len() != expected_raw {
        return Err(format!(
            "repack_mxfp4_wdown_to_col_major_into raw len {} != expected {expected_raw}",
            raw_row_major.len()
        ));
    }
    if dst.len() != expected_dst {
        return Err(format!(
            "repack_mxfp4_wdown_to_col_major_into dst len {} != expected {expected_dst}",
            dst.len()
        ));
    }

    let col_nb = col_major_mxfp4_col_nibble_bytes(out_dim);
    let group_bytes = out_dim + QK_MXFP4 * col_nb;
    let n_full_r32 = out_dim / QK_MXFP4;
    let rem_r = out_dim % QK_MXFP4;
    let full_rows = n_full_r32 * QK_MXFP4;

    const BG_TILE: usize = 8;
    let mut bg0 = 0usize;
    while bg0 < nb_cols {
        let bg_end = (bg0 + BG_TILE).min(nb_cols);
        for r_blk in 0..n_full_r32 {
            let r_base = r_blk * QK_MXFP4;
            let chunk_off = r_blk * 16;
            for bg in bg0..bg_end {
                let g = &mut dst[bg * group_bytes..(bg + 1) * group_bytes];
                let (scales, cols_data) = g.split_at_mut(out_dim);
                let bg_off = bg * BLOCK_MXFP4_BYTES;
                let mut tile = [[0u8; 16]; QK_MXFP4];
                for i in 0..16 {
                    let off0 = (r_base + i) * row_bytes + bg_off;
                    let off1 = (r_base + 16 + i) * row_bytes + bg_off;
                    scales[r_base + i] = raw_row_major[off0];
                    scales[r_base + 16 + i] = raw_row_major[off1];
                    let s0 = &raw_row_major[off0 + 1..off0 + 17];
                    let s1 = &raw_row_major[off1 + 1..off1 + 17];
                    for c2 in 0..16 {
                        let b0 = s0[c2];
                        let b1 = s1[c2];
                        tile[c2][i] = (b0 & 0x0f) | ((b1 & 0x0f) << 4);
                        tile[c2 + 16][i] = (b0 >> 4) | (b1 & 0xf0);
                    }
                }
                for c in 0..QK_MXFP4 {
                    let dst_off = c * col_nb + chunk_off;
                    cols_data[dst_off..dst_off + 16].copy_from_slice(&tile[c]);
                }
            }
        }
        if rem_r > 0 {
            let n_pairs = rem_r.div_ceil(2);
            let tail_off = n_full_r32 * 16;
            for bg in bg0..bg_end {
                let g = &mut dst[bg * group_bytes..(bg + 1) * group_bytes];
                let (scales, cols_data) = g.split_at_mut(out_dim);
                let bg_off = bg * BLOCK_MXFP4_BYTES;
                for r in full_rows..out_dim {
                    scales[r] = raw_row_major[r * row_bytes + bg_off];
                }
                let mut tail_tile = [[0u8; 16]; QK_MXFP4];
                for pair in 0..n_pairs {
                    let r0 = full_rows + pair * 2;
                    let off0 = r0 * row_bytes + bg_off;
                    let s0 = &raw_row_major[off0 + 1..off0 + 17];
                    if r0 + 1 < out_dim {
                        let off1 = (r0 + 1) * row_bytes + bg_off;
                        let s1 = &raw_row_major[off1 + 1..off1 + 17];
                        for c2 in 0..16 {
                            let b0 = s0[c2];
                            let b1 = s1[c2];
                            tail_tile[c2][pair] = (b0 & 0x0f) | ((b1 & 0x0f) << 4);
                            tail_tile[c2 + 16][pair] = (b0 >> 4) | (b1 & 0xf0);
                        }
                    } else {
                        for c2 in 0..16 {
                            let b0 = s0[c2];
                            tail_tile[c2][pair] = b0 & 0x0f;
                            tail_tile[c2 + 16][pair] = b0 >> 4;
                        }
                    }
                }
                for c in 0..QK_MXFP4 {
                    let dst_off = c * col_nb + tail_off;
                    cols_data[dst_off..dst_off + n_pairs]
                        .copy_from_slice(&tail_tile[c][..n_pairs]);
                }
            }
        }
        bg0 = bg_end;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn unrepack_col_major_rblk32(
    col_data: &[u8],
    out_dim: usize,
    nb_cols: usize,
    col_nb: usize,
    group_bytes: usize,
    row_bytes: usize,
    r_blk: usize,
    dst_rows32: &mut [u8],
) {
    let r_base = r_blk * QK_MXFP4;
    let chunk_off = r_blk * 16;
    let mut qs = [[0u8; 16]; QK_MXFP4];
    for bg in 0..nb_cols {
        let g = &col_data[bg * group_bytes..(bg + 1) * group_bytes];
        let (scales, cols_data) = g.split_at(out_dim);
        for c2 in 0..16 {
            let col_lo = &cols_data[c2 * col_nb + chunk_off..c2 * col_nb + chunk_off + 16];
            let col_hi =
                &cols_data[(c2 + 16) * col_nb + chunk_off..(c2 + 16) * col_nb + chunk_off + 16];
            for i in 0..16 {
                let lp = col_lo[i];
                let hp = col_hi[i];
                qs[i][c2] = (lp & 0x0f) | ((hp & 0x0f) << 4);
                qs[16 + i][c2] = (lp >> 4) | (hp & 0xf0);
            }
        }
        let bg_off = bg * BLOCK_MXFP4_BYTES;
        for r in 0..QK_MXFP4 {
            let dst_off = r * row_bytes + bg_off;
            dst_rows32[dst_off] = scales[r_base + r];
            dst_rows32[dst_off + 1..dst_off + 17].copy_from_slice(&qs[r]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn unrepack_col_major_tail(
    col_data: &[u8],
    out_dim: usize,
    nb_cols: usize,
    col_nb: usize,
    group_bytes: usize,
    row_bytes: usize,
    n_full_r32: usize,
    dst_tail: &mut [u8],
) {
    let full_rows = n_full_r32 * QK_MXFP4;
    let rem_r = out_dim - full_rows;
    let n_pairs = rem_r.div_ceil(2);
    let tail_off = n_full_r32 * 16;
    let mut qs = [[0u8; 16]; QK_MXFP4];
    for bg in 0..nb_cols {
        let g = &col_data[bg * group_bytes..(bg + 1) * group_bytes];
        let (scales, cols_data) = g.split_at(out_dim);
        for c2 in 0..16 {
            let col_lo = &cols_data[c2 * col_nb + tail_off..c2 * col_nb + tail_off + n_pairs];
            let col_hi =
                &cols_data[(c2 + 16) * col_nb + tail_off..(c2 + 16) * col_nb + tail_off + n_pairs];
            for pair in 0..n_pairs {
                let lp = col_lo[pair];
                let hp = col_hi[pair];
                let r0 = pair * 2;
                qs[r0][c2] = (lp & 0x0f) | ((hp & 0x0f) << 4);
                if r0 + 1 < rem_r {
                    qs[r0 + 1][c2] = (lp >> 4) | (hp & 0xf0);
                }
            }
        }
        let bg_off = bg * BLOCK_MXFP4_BYTES;
        for r in 0..rem_r {
            let dst_off = r * row_bytes + bg_off;
            dst_tail[dst_off] = scales[full_rows + r];
            dst_tail[dst_off + 1..dst_off + 17].copy_from_slice(&qs[r]);
        }
    }
}

pub fn unrepack_col_major_mxfp4_wdown_into(
    col_data: &[u8],
    out_dim: usize,
    inter_dim: usize,
    dst_row_major: &mut [u8],
) -> Result<(), String> {
    unrepack_col_major_mxfp4_wdown_parallel(col_data, out_dim, inter_dim, dst_row_major, None)
}

pub fn unrepack_col_major_mxfp4_wdown_parallel(
    col_data: &[u8],
    out_dim: usize,
    inter_dim: usize,
    dst_row_major: &mut [u8],
    pool: Option<&PinnedWorkerPool>,
) -> Result<(), String> {
    let expected_src = col_major_mxfp4_bytes(out_dim, inter_dim)?;
    let nb_cols = inter_dim / QK_MXFP4;
    let row_bytes = nb_cols
        .checked_mul(BLOCK_MXFP4_BYTES)
        .ok_or_else(|| "unrepack col_major_mxfp4 row_bytes overflow".to_string())?;
    let expected_dst = out_dim
        .checked_mul(row_bytes)
        .ok_or_else(|| "unrepack col_major_mxfp4 dst len overflow".to_string())?;
    if col_data.len() != expected_src {
        return Err(format!(
            "unrepack_col_major_mxfp4_wdown src len {} != expected {expected_src}",
            col_data.len()
        ));
    }
    if dst_row_major.len() != expected_dst {
        return Err(format!(
            "unrepack_col_major_mxfp4_wdown dst len {} != expected {expected_dst}",
            dst_row_major.len()
        ));
    }
    let col_nb = col_major_mxfp4_col_nibble_bytes(out_dim);
    let group_bytes = out_dim + QK_MXFP4 * col_nb;
    let n_full_r32 = out_dim / QK_MXFP4;
    let rem_r = out_dim % QK_MXFP4;
    let full_rows = n_full_r32 * QK_MXFP4;
    let n_tasks = n_full_r32 + usize::from(rem_r > 0);

    if let Some(p) = pool.filter(|p| p.n_threads() > 1 && n_tasks > 1) {
        struct ParUnrepackWdownCtx<'a> {
            col_data: &'a [u8],
            out_dim: usize,
            nb_cols: usize,
            col_nb: usize,
            group_bytes: usize,
            row_bytes: usize,
            n_full_r32: usize,
            rem_r: usize,
            full_rows: usize,
            dst_ptr: ArenaSyncMutPtr<u8>,
        }

        fn worker_unrepack_wdown(ctx: &ParUnrepackWdownCtx<'_>, task_idx: usize) {
            if task_idx < ctx.n_full_r32 {
                let dst_off = task_idx * QK_MXFP4 * ctx.row_bytes;
                let dst_len = QK_MXFP4 * ctx.row_bytes;
                // SAFETY: Unique task_idx in 0..n_full_r32 owns strictly disjoint 32-row byte slice.
                let dst_slice = unsafe {
                    core::slice::from_raw_parts_mut(ctx.dst_ptr.0.add(dst_off), dst_len)
                };
                unrepack_col_major_rblk32(
                    ctx.col_data,
                    ctx.out_dim,
                    ctx.nb_cols,
                    ctx.col_nb,
                    ctx.group_bytes,
                    ctx.row_bytes,
                    task_idx,
                    dst_slice,
                );
            } else {
                let dst_off = ctx.full_rows * ctx.row_bytes;
                let dst_len = ctx.rem_r * ctx.row_bytes;
                // SAFETY: Unique tail task_idx == n_full_r32 owns strictly disjoint tail rows byte slice.
                let dst_slice = unsafe {
                    core::slice::from_raw_parts_mut(ctx.dst_ptr.0.add(dst_off), dst_len)
                };
                unrepack_col_major_tail(
                    ctx.col_data,
                    ctx.out_dim,
                    ctx.nb_cols,
                    ctx.col_nb,
                    ctx.group_bytes,
                    ctx.row_bytes,
                    ctx.n_full_r32,
                    dst_slice,
                );
            }
        }

        let ctx = ParUnrepackWdownCtx {
            col_data,
            out_dim,
            nb_cols,
            col_nb,
            group_bytes,
            row_bytes,
            n_full_r32,
            rem_r,
            full_rows,
            dst_ptr: ArenaSyncMutPtr(dst_row_major.as_mut_ptr()),
        };
        p.parallel_for(n_tasks, &ctx, worker_unrepack_wdown);
        return Ok(());
    }

    for r_blk in 0..n_full_r32 {
        let dst_off = r_blk * QK_MXFP4 * row_bytes;
        let dst_slice = &mut dst_row_major[dst_off..dst_off + QK_MXFP4 * row_bytes];
        unrepack_col_major_rblk32(
            col_data,
            out_dim,
            nb_cols,
            col_nb,
            group_bytes,
            row_bytes,
            r_blk,
            dst_slice,
        );
    }
    if rem_r > 0 {
        let dst_slice = &mut dst_row_major[full_rows * row_bytes..];
        unrepack_col_major_tail(
            col_data,
            out_dim,
            nb_cols,
            col_nb,
            group_bytes,
            row_bytes,
            n_full_r32,
            dst_slice,
        );
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub struct ColMajorMxfp4View<'a> {
    pub out_dim: usize,
    pub inter_dim: usize,
    pub col_nibble_bytes: usize,
    pub group_bytes: usize,
    pub data: &'a [u8],
}

impl<'a> ColMajorMxfp4View<'a> {
    pub fn from_bytes(data: &'a [u8], out_dim: usize, inter_dim: usize) -> Result<Self, String> {
        let expected = col_major_mxfp4_bytes(out_dim, inter_dim)?;
        if data.len() != expected {
            return Err(format!(
                "ColMajorMxfp4View len {} != expected {expected}",
                data.len()
            ));
        }
        let col_nibble_bytes = col_major_mxfp4_col_nibble_bytes(out_dim);
        let group_bytes = out_dim + QK_MXFP4 * col_nibble_bytes;
        Ok(Self {
            out_dim,
            inter_dim,
            col_nibble_bytes,
            group_bytes,
            data,
        })
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.data.len()
    }

    pub fn dequantize_to_f32(&self, dst_row_major: &mut [f32]) -> Result<(), String> {
        dequantize_col_major_mxfp4_to_f32(self.data, self.out_dim, self.inter_dim, dst_row_major)
    }

    pub fn sparse_matvec_into(&self, h: &[f32], out: &mut [f32]) -> Result<SparseWDownStats, String> {
        self.sparse_matvec_rows_into(h, 0, self.out_dim, out)
    }

    pub fn sparse_matvec_rows_into(
        &self,
        h: &[f32],
        row_start: usize,
        row_end: usize,
        out_slice: &mut [f32],
    ) -> Result<SparseWDownStats, String> {
        let slice_rows = validate_wdown_row_slice(self.out_dim, row_start, row_end)?;
        if out_slice.len() != slice_rows {
            return Err(format!(
                "ColMajorMxfp4View out_slice len {} != row slice len {slice_rows}",
                out_slice.len()
            ));
        }
        out_slice.fill(0.0);
        self.sparse_matvec_rows_accumulate(h, 1.0, row_start, row_end, out_slice)
    }

    pub fn sparse_matvec_accumulate(
        &self,
        h: &[f32],
        weight: f32,
        out: &mut [f32],
    ) -> Result<SparseWDownStats, String> {
        self.sparse_matvec_rows_accumulate(h, weight, 0, self.out_dim, out)
    }

    pub fn sparse_matvec_rows_accumulate(
        &self,
        h: &[f32],
        weight: f32,
        row_start: usize,
        row_end: usize,
        out_slice: &mut [f32],
    ) -> Result<SparseWDownStats, String> {
        let slice_rows = validate_wdown_row_slice(self.out_dim, row_start, row_end)?;
        if h.len() != self.inter_dim || out_slice.len() != slice_rows {
            return Err(format!(
                "ColMajorMxfp4View dim mismatch: h={} (exp {}) out={} (exp {slice_rows})",
                h.len(),
                self.inter_dim,
                out_slice.len()
            ));
        }
        if slice_rows == 0 {
            return Ok(SparseWDownStats {
                total_cols: self.inter_dim,
                active_cols: 0,
                skipped_cols: self.inter_dim,
                bytes_read: 0,
                dense_bytes: self.data.len(),
            });
        }
        let nb_cols = self.inter_dim / QK_MXFP4;
        let slice_col_nb =
            slice_col_nibble_bytes(self.col_nibble_bytes, self.out_dim, row_start, row_end);
        let mut active_cols = 0usize;
        let mut bytes_read = 0usize;

        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if ti_moe::isa::has_cascadelake_vnni() && slice_rows >= QK_MXFP4 {
            // SAFETY: has_cascadelake_vnni verifies AVX-512F/BW/DQ/VL; data, h, and out_slice bounds were validated above.
            let (act, read) = unsafe {
                avx512_col::accum_col_groups_prefetch_avx512(
                    self.data,
                    self.group_bytes,
                    self.col_nibble_bytes,
                    self.out_dim,
                    nb_cols,
                    row_start,
                    row_end,
                    slice_col_nb,
                    h,
                    weight,
                    out_slice,
                )
            };
            return Ok(SparseWDownStats {
                total_cols: self.inter_dim,
                active_cols: act,
                skipped_cols: self.inter_dim - act,
                bytes_read: read,
                dense_bytes: self.data.len(),
            });
        }

        let mut act_c = [0u8; QK_MXFP4];
        let mut act_h = [0.0f32; QK_MXFP4];

        for bg in 0..nb_cols {
            let h_base = bg * QK_MXFP4;
            let mut n_act = 0usize;
            for c in 0..QK_MXFP4 {
                let v = h[h_base + c];
                if v != 0.0 {
                    act_c[n_act] = c as u8;
                    act_h[n_act] = v * weight;
                    n_act += 1;
                }
            }
            if n_act == 0 {
                continue;
            }
            active_cols += n_act;
            bytes_read += slice_rows + n_act * slice_col_nb;

            let g = &self.data[bg * self.group_bytes..(bg + 1) * self.group_bytes];
            let (scales, cols_data) = g.split_at(self.out_dim);
            accum_col_group_rows_scalar(
                scales,
                cols_data,
                self.col_nibble_bytes,
                self.out_dim,
                row_start,
                row_end,
                &act_c[..n_act],
                &act_h[..n_act],
                out_slice,
            );
        }

        Ok(SparseWDownStats {
            total_cols: self.inter_dim,
            active_cols,
            skipped_cols: self.inter_dim - active_cols,
            bytes_read,
            dense_bytes: self.data.len(),
        })
    }

    pub fn sparse_matmul_into_batch(
        &self,
        h_rows: &[f32],
        m: usize,
        out_rows: &mut [f32],
        out_stride: usize,
    ) -> Result<SparseWDownStats, String> {
        self.sparse_matmul_rows_into_batch(h_rows, m, 0, self.out_dim, out_rows, out_stride)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sparse_matmul_rows_into_batch(
        &self,
        h_rows: &[f32],
        m: usize,
        row_start: usize,
        row_end: usize,
        out_rows: &mut [f32],
        out_stride: usize,
    ) -> Result<SparseWDownStats, String> {
        let slice_rows = validate_wdown_row_slice(self.out_dim, row_start, row_end)?;
        if m == 0 || slice_rows == 0 {
            return Ok(SparseWDownStats::default());
        }
        if h_rows.len() < m * self.inter_dim
            || out_stride < slice_rows
            || out_rows.len() < (m - 1) * out_stride + slice_rows
        {
            return Err("ColMajorMxfp4View batch dim mismatch".to_string());
        }
        for t in 0..m {
            out_rows[t * out_stride..t * out_stride + slice_rows].fill(0.0);
        }
        self.sparse_matmul_rows_accumulate_batch_opt(
            h_rows, None, m, row_start, row_end, out_rows, out_stride,
        )
    }

    pub fn sparse_matmul_accumulate_batch(
        &self,
        h_rows: &[f32],
        weights: &[f32],
        m: usize,
        out_rows: &mut [f32],
        out_stride: usize,
    ) -> Result<SparseWDownStats, String> {
        self.sparse_matmul_rows_accumulate_batch_opt(
            h_rows,
            Some(weights),
            m,
            0,
            self.out_dim,
            out_rows,
            out_stride,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn sparse_matmul_rows_accumulate_batch_opt(
        &self,
        h_rows: &[f32],
        weights: Option<&[f32]>,
        m: usize,
        row_start: usize,
        row_end: usize,
        out_rows: &mut [f32],
        out_stride: usize,
    ) -> Result<SparseWDownStats, String> {
        let slice_rows = validate_wdown_row_slice(self.out_dim, row_start, row_end)?;
        if m == 0 || slice_rows == 0 {
            return Ok(SparseWDownStats::default());
        }
        if weights.is_some_and(|w| w.len() < m)
            || h_rows.len() < m * self.inter_dim
            || out_stride < slice_rows
            || out_rows.len() < (m - 1) * out_stride + slice_rows
        {
            return Err("ColMajorMxfp4View batch dim mismatch".to_string());
        }
        if m == 1 {
            let wt = weights.map_or(1.0, |w| w[0]);
            return self.sparse_matvec_rows_accumulate(
                &h_rows[..self.inter_dim],
                wt,
                row_start,
                row_end,
                &mut out_rows[..slice_rows],
            );
        }
        let nb_cols = self.inter_dim / QK_MXFP4;
        let slice_col_nb =
            slice_col_nibble_bytes(self.col_nibble_bytes, self.out_dim, row_start, row_end);
        let mut agg = SparseWDownStats {
            total_cols: m * self.inter_dim,
            dense_bytes: m * self.data.len(),
            ..SparseWDownStats::default()
        };

        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if ti_moe::isa::has_cascadelake_vnni() && slice_rows >= QK_MXFP4 {
            const WDOWN_T_TILE: usize = 32;
            let mut ucols = [0u8; QK_MXFP4];
            let mut col_to_u = [u8::MAX; QK_MXFP4];
            let mut tok_u_idx = [[0u8; QK_MXFP4]; WDOWN_T_TILE];
            let mut tok_h = [[0.0f32; QK_MXFP4]; WDOWN_T_TILE];
            let mut tok_n_act = [0u8; WDOWN_T_TILE];

            for bg in 0..nb_cols {
                let h_base = bg * QK_MXFP4;
                let g = &self.data[bg * self.group_bytes..(bg + 1) * self.group_bytes];
                let (scales, cols_data) = g.split_at(self.out_dim);
                let mut bg_union_mask = 0u32;

                let mut t0 = 0usize;
                while t0 < m {
                    let tc = (m - t0).min(WDOWN_T_TILE);
                    col_to_u.fill(u8::MAX);
                    let mut n_ucols = 0usize;
                    for ti in 0..tc {
                        let t = t0 + ti;
                        let ht = &h_rows
                            [t * self.inter_dim + h_base..t * self.inter_dim + h_base + QK_MXFP4];
                        let wt = weights.map_or(1.0, |w| w[t]);
                        let mut n_act = 0usize;
                        for c in 0..QK_MXFP4 {
                            let v = ht[c];
                            if v != 0.0 {
                                let mut u = col_to_u[c];
                                if u == u8::MAX {
                                    u = n_ucols as u8;
                                    col_to_u[c] = u;
                                    ucols[n_ucols] = c as u8;
                                    n_ucols += 1;
                                    bg_union_mask |= 1u32 << c;
                                }
                                tok_u_idx[ti][n_act] = u;
                                tok_h[ti][n_act] = v * wt;
                                n_act += 1;
                            }
                        }
                        tok_n_act[ti] = n_act as u8;
                        agg.active_cols += n_act;
                    }
                    if n_ucols > 0 {
                        // SAFETY: has_cascadelake_vnni verifies AVX-512F/BW/DQ/VL and all slices cover tc rows & row_start..row_end.
                        unsafe {
                            avx512_col::accum_col_group_rows_batch_avx512(
                                scales,
                                cols_data,
                                self.col_nibble_bytes,
                                self.out_dim,
                                row_start,
                                row_end,
                                &ucols[..n_ucols],
                                &tok_u_idx[..tc],
                                &tok_h[..tc],
                                &tok_n_act[..tc],
                                &mut out_rows[t0 * out_stride..],
                                out_stride,
                            );
                        }
                    }
                    t0 += tc;
                }
                if bg_union_mask != 0 {
                    agg.bytes_read +=
                        slice_rows + (bg_union_mask.count_ones() as usize) * slice_col_nb;
                }
            }
            agg.skipped_cols = agg.total_cols.saturating_sub(agg.active_cols);
            return Ok(agg);
        }

        let mut act_c = [0u8; QK_MXFP4];
        let mut act_h = [0.0f32; QK_MXFP4];
        for bg in 0..nb_cols {
            let h_base = bg * QK_MXFP4;
            let g = &self.data[bg * self.group_bytes..(bg + 1) * self.group_bytes];
            let (scales, cols_data) = g.split_at(self.out_dim);
            let mut bg_union_mask = 0u32;
            for t in 0..m {
                let ht = &h_rows[t * self.inter_dim + h_base..t * self.inter_dim + h_base + QK_MXFP4];
                let wt = weights.map_or(1.0, |w| w[t]);
                let mut n_act = 0usize;
                for c in 0..QK_MXFP4 {
                    let v = ht[c];
                    if v != 0.0 {
                        bg_union_mask |= 1u32 << c;
                        act_c[n_act] = c as u8;
                        act_h[n_act] = v * wt;
                        n_act += 1;
                    }
                }
                if n_act == 0 {
                    continue;
                }
                agg.active_cols += n_act;
                let out_t = &mut out_rows[t * out_stride..t * out_stride + slice_rows];
                accum_col_group_rows_scalar(
                    scales,
                    cols_data,
                    self.col_nibble_bytes,
                    self.out_dim,
                    row_start,
                    row_end,
                    &act_c[..n_act],
                    &act_h[..n_act],
                    out_t,
                );
            }
            if bg_union_mask != 0 {
                agg.bytes_read +=
                    slice_rows + (bg_union_mask.count_ones() as usize) * slice_col_nb;
            }
        }
        agg.skipped_cols = agg.total_cols.saturating_sub(agg.active_cols);
        Ok(agg)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColMajorMxfp4WDown {
    pub out_dim: usize,
    pub inter_dim: usize,
    pub col_nibble_bytes: usize,
    pub group_bytes: usize,
    pub data: Vec<u8>,
}

impl ColMajorMxfp4WDown {
    pub fn from_row_major(
        raw_row_major: &[u8],
        out_dim: usize,
        inter_dim: usize,
    ) -> Result<Self, String> {
        let total = col_major_mxfp4_bytes(out_dim, inter_dim)?;
        let mut data = vec![0u8; total];
        repack_mxfp4_wdown_to_col_major_into(raw_row_major, out_dim, inter_dim, &mut data)?;
        let col_nibble_bytes = col_major_mxfp4_col_nibble_bytes(out_dim);
        let group_bytes = out_dim + QK_MXFP4 * col_nibble_bytes;
        Ok(Self {
            out_dim,
            inter_dim,
            col_nibble_bytes,
            group_bytes,
            data,
        })
    }

    pub fn unrepack_to_row_major(&self) -> Result<Vec<u8>, String> {
        let total = self
            .out_dim
            .checked_mul(self.inter_dim / QK_MXFP4)
            .and_then(|v| v.checked_mul(BLOCK_MXFP4_BYTES))
            .ok_or_else(|| "ColMajorMxfp4WDown unrepack overflow".to_string())?;
        let mut out = vec![0u8; total];
        unrepack_col_major_mxfp4_wdown_into(&self.data, self.out_dim, self.inter_dim, &mut out)?;
        Ok(out)
    }

    #[inline]
    pub fn as_view(&self) -> ColMajorMxfp4View<'_> {
        ColMajorMxfp4View {
            out_dim: self.out_dim,
            inter_dim: self.inter_dim,
            col_nibble_bytes: self.col_nibble_bytes,
            group_bytes: self.group_bytes,
            data: &self.data,
        }
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.data.len()
    }

    pub fn dequantize_to_f32(&self, dst_row_major: &mut [f32]) -> Result<(), String> {
        self.as_view().dequantize_to_f32(dst_row_major)
    }

    pub fn sparse_matvec_into(&self, h: &[f32], out: &mut [f32]) -> Result<SparseWDownStats, String> {
        self.as_view().sparse_matvec_into(h, out)
    }

    pub fn sparse_matvec_rows_into(
        &self,
        h: &[f32],
        row_start: usize,
        row_end: usize,
        out_slice: &mut [f32],
    ) -> Result<SparseWDownStats, String> {
        self.as_view()
            .sparse_matvec_rows_into(h, row_start, row_end, out_slice)
    }

    pub fn sparse_matvec_accumulate(
        &self,
        h: &[f32],
        weight: f32,
        out: &mut [f32],
    ) -> Result<SparseWDownStats, String> {
        self.as_view().sparse_matvec_accumulate(h, weight, out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sparse_matmul_rows_into_batch(
        &self,
        h_rows: &[f32],
        m: usize,
        row_start: usize,
        row_end: usize,
        out_rows: &mut [f32],
        out_stride: usize,
    ) -> Result<SparseWDownStats, String> {
        self.as_view().sparse_matmul_rows_into_batch(
            h_rows, m, row_start, row_end, out_rows, out_stride,
        )
    }
}

#[inline]
fn validate_wdown_row_slice(
    out_dim: usize,
    row_start: usize,
    row_end: usize,
) -> Result<usize, String> {
    if row_start > row_end || row_end > out_dim {
        return Err(format!(
            "W_down row slice [{row_start}..{row_end}] out of bounds for out_dim={out_dim}"
        ));
    }
    if row_start % QK_MXFP4 != 0 {
        return Err(format!(
            "W_down row_start {row_start} must be aligned to {QK_MXFP4}"
        ));
    }
    if row_end != out_dim && row_end % QK_MXFP4 != 0 {
        return Err(format!(
            "W_down row_end {row_end} must equal out_dim {out_dim} or be aligned to {QK_MXFP4}"
        ));
    }
    Ok(row_end - row_start)
}

#[inline]
fn slice_col_nibble_bytes(
    col_nibble_bytes: usize,
    out_dim: usize,
    row_start: usize,
    row_end: usize,
) -> usize {
    if row_start >= row_end {
        0
    } else if row_end == out_dim {
        col_nibble_bytes.saturating_sub(row_start / 2)
    } else {
        (row_end - row_start) / 2
    }
}

#[allow(clippy::too_many_arguments)]
fn accum_col_group_rows_scalar(
    scales: &[u8],
    cols_data: &[u8],
    col_nb: usize,
    out_dim: usize,
    row_start: usize,
    row_end: usize,
    act_c: &[u8],
    act_h: &[f32],
    out_slice: &mut [f32],
) {
    let r_blk_start = row_start / QK_MXFP4;
    let r_blk_end = row_end / QK_MXFP4;
    let full_rows = r_blk_end * QK_MXFP4;
    let rem_r = if row_end == out_dim {
        out_dim.saturating_sub(full_rows)
    } else {
        0
    };

    for r_blk in r_blk_start..r_blk_end {
        let r_base = r_blk * QK_MXFP4;
        let out_off = r_base - row_start;
        let mut acc = [0.0f64; QK_MXFP4];
        for (&c, &hv) in act_c.iter().zip(act_h.iter()) {
            let hf = hv as f64;
            let col = &cols_data[(c as usize) * col_nb + r_blk * 16
                ..(c as usize) * col_nb + (r_blk + 1) * 16];
            for i in 0..16 {
                let byte = col[i];
                let w_lo = KVALUES_MXFP4_X2[(byte & 0x0f) as usize] as f64;
                let w_hi = KVALUES_MXFP4_X2[(byte >> 4) as usize] as f64;
                acc[i] += hf * w_lo;
                acc[16 + i] += hf * w_hi;
            }
        }
        for i in 0..QK_MXFP4 {
            let d = e8m0_to_fp32_half(scales[r_base + i]) as f64;
            out_slice[out_off + i] = ((out_slice[out_off + i] as f64) + d * acc[i]) as f32;
        }
    }

    if rem_r > 0 {
        let out_tail = full_rows - row_start;
        let mut acc = [0.0f64; QK_MXFP4];
        for (&c, &hv) in act_c.iter().zip(act_h.iter()) {
            let hf = hv as f64;
            let tail = &cols_data[(c as usize) * col_nb + r_blk_end * 16
                ..(c as usize) * col_nb + col_nb];
            for pair in 0..rem_r.div_ceil(2) {
                let byte = tail[pair];
                let r0 = pair * 2;
                acc[r0] += hf * (KVALUES_MXFP4_X2[(byte & 0x0f) as usize] as f64);
                if r0 + 1 < rem_r {
                    acc[r0 + 1] += hf * (KVALUES_MXFP4_X2[(byte >> 4) as usize] as f64);
                }
            }
        }
        for i in 0..rem_r {
            let d = e8m0_to_fp32_half(scales[full_rows + i]) as f64;
            out_slice[out_tail + i] = ((out_slice[out_tail + i] as f64) + d * acc[i]) as f32;
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx512_col {
    use core::arch::x86_64::*;

    use ti_moe::tables::{e8m0_to_fp32_half, KVALUES_MXFP4_X2};

    use super::{BLOCK_MXFP4_BYTES, QK_MXFP4};

    const RAW_WDOWN_BG_TILE: usize = 32;
    const RAW_WDOWN_TILE_STRIDE: usize = 576;
    const RAW_WDOWN_MAX_STACK_BG: usize = 256;
    const RAW_WDOWN_REG_M_CAP: usize = 8;

    #[repr(align(64))]
    struct AlignedRawTile([u8; 16 * RAW_WDOWN_TILE_STRIDE]);

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: Caller guarantees src covers len readable bytes, dst is 64B-aligned with len writable bytes, and ranges do not overlap.
    unsafe fn copy_optane_row_slice_avx512(src: *const u8, dst: *mut u8, len: usize) {
        // SAFETY: Bounds, alignment, and non-overlap guaranteed by caller.
        unsafe {
            let mut off = 0usize;
            while off + 64 <= len {
                let v = _mm512_loadu_si512(src.add(off) as *const __m512i);
                _mm512_store_si512(dst.add(off) as *mut __m512i, v);
                off += 64;
            }
            if off + 32 <= len {
                let v = _mm256_loadu_si256(src.add(off) as *const __m256i);
                _mm256_store_si256(dst.add(off) as *mut __m256i, v);
                off += 32;
            }
            if off < len {
                core::ptr::copy_nonoverlapping(src.add(off), dst.add(off), len - off);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    // SAFETY: Caller ensures AVX-512F/BW/DQ and e_ptr covers 16 readable bytes.
    unsafe fn e8m0_16_to_fp32_half(e_ptr: *const u8) -> __m512 {
        // SAFETY: e_ptr covers 16 readable bytes.
        unsafe {
            let e16 = _mm512_cvtepu8_epi32(_mm_loadu_si128(e_ptr as *const __m128i));
            let one = _mm512_set1_epi32(1);
            let c0020 = _mm512_set1_epi32(0x0020_0000);
            let norm = _mm512_slli_epi32(_mm512_sub_epi32(e16, one), 23);
            let sub = _mm512_sllv_epi32(c0020, e16);
            let lt2 = _mm512_cmple_epu32_mask(e16, one);
            _mm512_castsi512_ps(_mm512_mask_blend_epi32(lt2, norm, sub))
        }
    }

    const COL_PF_CHUNK_GROUPS: usize = 256;
    const COL_PF_LOOKAHEAD: usize = 2;

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller ensures g_ptr covers group_bytes readable bytes, row_start < row_end <= out_dim, col_byte_start <= col_byte_end <= col_nb, and act_c_ptr[k_start..k_end] are initialized indices < QK_MXFP4.
    unsafe fn prefetch_col_group(
        g_ptr: *const u8,
        out_dim: usize,
        col_nb: usize,
        row_start: usize,
        row_end: usize,
        col_byte_start: usize,
        col_byte_end: usize,
        act_c_ptr: *const u8,
        k_start: usize,
        k_end: usize,
    ) {
        // SAFETY: All offsets stay strictly within [row_start..row_end) and [col_byte_start..col_byte_end) of g_ptr; _mm_prefetch is a non-faulting hint.
        unsafe {
            let mut off = row_start;
            while off < row_end {
                _mm_prefetch::<_MM_HINT_T0>(g_ptr.add(off) as *const i8);
                off += 64;
            }
            let pcols = g_ptr.add(out_dim);
            for k in k_start..k_end {
                let c = *act_c_ptr.add(k) as usize;
                let cp = pcols.add(c * col_nb);
                let mut coff = col_byte_start;
                while coff < col_byte_end {
                    _mm_prefetch::<_MM_HINT_T0>(cp.add(coff) as *const i8);
                    coff += 64;
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller ensures Cascade Lake AVX-512 support and data/h/out_slice lengths match nb_cols/group_bytes/out_dim/col_nb/row_start..row_end bounds.
    pub unsafe fn accum_col_groups_prefetch_avx512(
        data: &[u8],
        group_bytes: usize,
        col_nb: usize,
        out_dim: usize,
        nb_cols: usize,
        row_start: usize,
        row_end: usize,
        slice_col_nb: usize,
        h: &[f32],
        weight: f32,
        out_slice: &mut [f32],
    ) -> (usize, usize) {
        let slice_rows = row_end - row_start;
        let r_blk_start = row_start / QK_MXFP4;
        let r_blk_end = row_end / QK_MXFP4;
        let full_rows = r_blk_end * QK_MXFP4;
        let rem_r = if row_end == out_dim {
            out_dim.saturating_sub(full_rows)
        } else {
            0
        };
        let col_byte_start = r_blk_start * 16;
        let col_byte_end = if row_end == out_dim {
            col_nb
        } else {
            r_blk_end * 16
        };

        let mut grp_bg = [const { core::mem::MaybeUninit::<usize>::uninit() }; COL_PF_CHUNK_GROUPS];
        let mut grp_off =
            [const { core::mem::MaybeUninit::<u16>::uninit() }; COL_PF_CHUNK_GROUPS + 1];
        let mut act_c =
            [const { core::mem::MaybeUninit::<u8>::uninit() }; COL_PF_CHUNK_GROUPS * QK_MXFP4];
        let mut act_h =
            [const { core::mem::MaybeUninit::<f32>::uninit() }; COL_PF_CHUNK_GROUPS * QK_MXFP4];

        let mut active_cols = 0usize;
        let mut bytes_read = 0usize;

        // SAFETY: All pointers stay strictly within validated data, h, out_slice, and initialized prefix of stack worklist buffers.
        unsafe {
            let lut128 = _mm_loadu_si128(KVALUES_MXFP4_X2.as_ptr() as *const __m128i);
            let lut512 = _mm512_broadcast_i32x4(lut128);
            let m0f512 = _mm512_set1_epi8(0x0f);
            let m0f128 = _mm_set1_epi8(0x0f);
            let data_ptr = data.as_ptr();
            let h_ptr = h.as_ptr();
            let out_ptr = out_slice.as_mut_ptr();
            let act_c_base = act_c.as_mut_ptr() as *mut u8;
            let act_h_base = act_h.as_mut_ptr() as *mut f32;

            let mut chunk_start = 0usize;
            while chunk_start < nb_cols {
                let chunk_end = (chunk_start + COL_PF_CHUNK_GROUPS).min(nb_cols);
                let mut n_grp = 0usize;
                let mut act_cursor = 0usize;
                grp_off.get_unchecked_mut(0).write(0u16);

                for bg in chunk_start..chunk_end {
                    let h_base = bg * QK_MXFP4;
                    let k0 = act_cursor;
                    for c in 0..QK_MXFP4 {
                        let v = *h_ptr.add(h_base + c);
                        if v != 0.0 {
                            *act_c_base.add(act_cursor) = c as u8;
                            *act_h_base.add(act_cursor) = v * weight;
                            act_cursor += 1;
                        }
                    }
                    let n_act = act_cursor - k0;
                    if n_act > 0 {
                        grp_bg.get_unchecked_mut(n_grp).write(bg);
                        n_grp += 1;
                        grp_off.get_unchecked_mut(n_grp).write(act_cursor as u16);
                        active_cols += n_act;
                        bytes_read += slice_rows + n_act * slice_col_nb;
                    }
                }

                if n_grp == 0 {
                    chunk_start = chunk_end;
                    continue;
                }

                let pf_init = n_grp.min(COL_PF_LOOKAHEAD);
                for pi in 0..pf_init {
                    let pbg = grp_bg.get_unchecked(pi).assume_init();
                    let pk0 = grp_off.get_unchecked(pi).assume_init() as usize;
                    let pk1 = grp_off.get_unchecked(pi + 1).assume_init() as usize;
                    prefetch_col_group(
                        data_ptr.add(pbg * group_bytes),
                        out_dim,
                        col_nb,
                        row_start,
                        row_end,
                        col_byte_start,
                        col_byte_end,
                        act_c_base,
                        pk0,
                        pk1,
                    );
                }

                for wi in 0..n_grp {
                    let pf_idx = wi + COL_PF_LOOKAHEAD;
                    if pf_idx < n_grp {
                        let pbg = grp_bg.get_unchecked(pf_idx).assume_init();
                        let pk0 = grp_off.get_unchecked(pf_idx).assume_init() as usize;
                        let pk1 = grp_off.get_unchecked(pf_idx + 1).assume_init() as usize;
                        prefetch_col_group(
                            data_ptr.add(pbg * group_bytes),
                            out_dim,
                            col_nb,
                            row_start,
                            row_end,
                            col_byte_start,
                            col_byte_end,
                            act_c_base,
                            pk0,
                            pk1,
                        );
                    }

                    let bg = grp_bg.get_unchecked(wi).assume_init();
                    let k_start = grp_off.get_unchecked(wi).assume_init() as usize;
                    let k_end = grp_off.get_unchecked(wi + 1).assume_init() as usize;
                    let g_ptr = data_ptr.add(bg * group_bytes);
                    let scales_ptr = g_ptr;
                    let cols_ptr = g_ptr.add(out_dim);

                    let mut r_blk = r_blk_start;
                    while r_blk + 4 <= r_blk_end {
                        let r_base = r_blk * QK_MXFP4;
                        let out_off = r_base - row_start;
                        let byte_off = r_blk * 16;
                        let mut a0 = _mm512_setzero_ps();
                        let mut a1 = _mm512_setzero_ps();
                        let mut a2 = _mm512_setzero_ps();
                        let mut a3 = _mm512_setzero_ps();
                        let mut a4 = _mm512_setzero_ps();
                        let mut a5 = _mm512_setzero_ps();
                        let mut a6 = _mm512_setzero_ps();
                        let mut a7 = _mm512_setzero_ps();
                        for k in k_start..k_end {
                            let c = *act_c_base.add(k) as usize;
                            let hv = _mm512_set1_ps(*act_h_base.add(k));
                            let q = _mm512_loadu_si512(
                                cols_ptr.add(c * col_nb + byte_off) as *const __m512i,
                            );
                            let w_lo = _mm512_shuffle_epi8(lut512, _mm512_and_si512(q, m0f512));
                            let w_hi = _mm512_shuffle_epi8(
                                lut512,
                                _mm512_and_si512(_mm512_srli_epi16(q, 4), m0f512),
                            );
                            let lo_01 = _mm512_castsi512_si256(w_lo);
                            let lo_23 = _mm512_extracti64x4_epi64(w_lo, 1);
                            let hi_01 = _mm512_castsi512_si256(w_hi);
                            let hi_23 = _mm512_extracti64x4_epi64(w_hi, 1);
                            a0 = _mm512_fmadd_ps(
                                hv,
                                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(
                                    lo_01,
                                ))),
                                a0,
                            );
                            a1 = _mm512_fmadd_ps(
                                hv,
                                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(
                                    hi_01,
                                ))),
                                a1,
                            );
                            a2 = _mm512_fmadd_ps(
                                hv,
                                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                                    _mm256_extracti128_si256(lo_01, 1),
                                )),
                                a2,
                            );
                            a3 = _mm512_fmadd_ps(
                                hv,
                                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                                    _mm256_extracti128_si256(hi_01, 1),
                                )),
                                a3,
                            );
                            a4 = _mm512_fmadd_ps(
                                hv,
                                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(
                                    lo_23,
                                ))),
                                a4,
                            );
                            a5 = _mm512_fmadd_ps(
                                hv,
                                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(
                                    hi_23,
                                ))),
                                a5,
                            );
                            a6 = _mm512_fmadd_ps(
                                hv,
                                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                                    _mm256_extracti128_si256(lo_23, 1),
                                )),
                                a6,
                            );
                            a7 = _mm512_fmadd_ps(
                                hv,
                                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                                    _mm256_extracti128_si256(hi_23, 1),
                                )),
                                a7,
                            );
                        }
                        let dst = out_ptr.add(out_off);
                        _mm512_storeu_ps(
                            dst,
                            _mm512_fmadd_ps(
                                e8m0_16_to_fp32_half(scales_ptr.add(r_base)),
                                a0,
                                _mm512_loadu_ps(dst),
                            ),
                        );
                        _mm512_storeu_ps(
                            dst.add(16),
                            _mm512_fmadd_ps(
                                e8m0_16_to_fp32_half(scales_ptr.add(r_base + 16)),
                                a1,
                                _mm512_loadu_ps(dst.add(16)),
                            ),
                        );
                        _mm512_storeu_ps(
                            dst.add(32),
                            _mm512_fmadd_ps(
                                e8m0_16_to_fp32_half(scales_ptr.add(r_base + 32)),
                                a2,
                                _mm512_loadu_ps(dst.add(32)),
                            ),
                        );
                        _mm512_storeu_ps(
                            dst.add(48),
                            _mm512_fmadd_ps(
                                e8m0_16_to_fp32_half(scales_ptr.add(r_base + 48)),
                                a3,
                                _mm512_loadu_ps(dst.add(48)),
                            ),
                        );
                        _mm512_storeu_ps(
                            dst.add(64),
                            _mm512_fmadd_ps(
                                e8m0_16_to_fp32_half(scales_ptr.add(r_base + 64)),
                                a4,
                                _mm512_loadu_ps(dst.add(64)),
                            ),
                        );
                        _mm512_storeu_ps(
                            dst.add(80),
                            _mm512_fmadd_ps(
                                e8m0_16_to_fp32_half(scales_ptr.add(r_base + 80)),
                                a5,
                                _mm512_loadu_ps(dst.add(80)),
                            ),
                        );
                        _mm512_storeu_ps(
                            dst.add(96),
                            _mm512_fmadd_ps(
                                e8m0_16_to_fp32_half(scales_ptr.add(r_base + 96)),
                                a6,
                                _mm512_loadu_ps(dst.add(96)),
                            ),
                        );
                        _mm512_storeu_ps(
                            dst.add(112),
                            _mm512_fmadd_ps(
                                e8m0_16_to_fp32_half(scales_ptr.add(r_base + 112)),
                                a7,
                                _mm512_loadu_ps(dst.add(112)),
                            ),
                        );
                        r_blk += 4;
                    }

                    while r_blk < r_blk_end {
                        let r_base = r_blk * QK_MXFP4;
                        let out_off = r_base - row_start;
                        let mut acc_lo = _mm512_setzero_ps();
                        let mut acc_hi = _mm512_setzero_ps();
                        for k in k_start..k_end {
                            let c = *act_c_base.add(k) as usize;
                            let hv = _mm512_set1_ps(*act_h_base.add(k));
                            let q = _mm_loadu_si128(
                                cols_ptr.add(c * col_nb + r_blk * 16) as *const __m128i,
                            );
                            let w_lo_i8 = _mm_shuffle_epi8(lut128, _mm_and_si128(q, m0f128));
                            let w_hi_i8 = _mm_shuffle_epi8(
                                lut128,
                                _mm_and_si128(_mm_srli_epi16(q, 4), m0f128),
                            );
                            let w_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w_lo_i8));
                            let w_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w_hi_i8));
                            acc_lo = _mm512_fmadd_ps(hv, w_lo, acc_lo);
                            acc_hi = _mm512_fmadd_ps(hv, w_hi, acc_hi);
                        }
                        let d_lo = e8m0_16_to_fp32_half(scales_ptr.add(r_base));
                        let d_hi = e8m0_16_to_fp32_half(scales_ptr.add(r_base + 16));
                        let cur_lo = _mm512_loadu_ps(out_ptr.add(out_off));
                        let cur_hi = _mm512_loadu_ps(out_ptr.add(out_off + 16));
                        _mm512_storeu_ps(
                            out_ptr.add(out_off),
                            _mm512_fmadd_ps(d_lo, acc_lo, cur_lo),
                        );
                        _mm512_storeu_ps(
                            out_ptr.add(out_off + 16),
                            _mm512_fmadd_ps(d_hi, acc_hi, cur_hi),
                        );
                        r_blk += 1;
                    }

                    if rem_r > 0 {
                        let out_tail = full_rows - row_start;
                        let mut acc = [0.0f64; QK_MXFP4];
                        for k in k_start..k_end {
                            let c = *act_c_base.add(k) as usize;
                            let hf = *act_h_base.add(k) as f64;
                            let tail_ptr = cols_ptr.add(c * col_nb + r_blk_end * 16);
                            for pair in 0..rem_r.div_ceil(2) {
                                let byte = *tail_ptr.add(pair);
                                let r0 = pair * 2;
                                acc[r0] += hf * (KVALUES_MXFP4_X2[(byte & 0x0f) as usize] as f64);
                                if r0 + 1 < rem_r {
                                    acc[r0 + 1] +=
                                        hf * (KVALUES_MXFP4_X2[(byte >> 4) as usize] as f64);
                                }
                            }
                        }
                        for i in 0..rem_r {
                            let d = e8m0_to_fp32_half(*scales_ptr.add(full_rows + i)) as f64;
                            let dst = out_ptr.add(out_tail + i);
                            *dst = ((*dst as f64) + d * acc[i]) as f32;
                        }
                    }
                }

                chunk_start = chunk_end;
            }
        }

        (active_cols, bytes_read)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller ensures Cascade Lake AVX-512 support and all slices cover tc rows, ucols, and row_start..row_end.
    pub unsafe fn accum_col_group_rows_batch_avx512(
        scales: &[u8],
        cols_data: &[u8],
        col_nb: usize,
        out_dim: usize,
        row_start: usize,
        row_end: usize,
        ucols: &[u8],
        tok_u_idx: &[[u8; QK_MXFP4]],
        tok_h: &[[f32; QK_MXFP4]],
        tok_n_act: &[u8],
        out_rows: &mut [f32],
        out_stride: usize,
    ) {
        let r_blk_start = row_start / QK_MXFP4;
        let r_blk_end = row_end / QK_MXFP4;
        let full_rows = r_blk_end * QK_MXFP4;
        let rem_r = if row_end == out_dim {
            out_dim.saturating_sub(full_rows)
        } else {
            0
        };
        let slice_rows = row_end - row_start;
        let n_ucols = ucols.len();
        let tc = tok_n_act.len();
        // SAFETY: All pointers are bounded by scales (out_dim), cols_data (32*col_nb), ucols (<=32), and out_rows.
        unsafe {
            let lut128 = _mm_loadu_si128(KVALUES_MXFP4_X2.as_ptr() as *const __m128i);
            let m0f = _mm_set1_epi8(0x0f);
            let scales_ptr = scales.as_ptr();
            let cols_ptr = cols_data.as_ptr();
            let out_base = out_rows.as_mut_ptr();
            let mut w_tile_lo = [_mm512_setzero_ps(); QK_MXFP4];
            let mut w_tile_hi = [_mm512_setzero_ps(); QK_MXFP4];

            for r_blk in r_blk_start..r_blk_end {
                let r_base = r_blk * QK_MXFP4;
                let out_off = r_base - row_start;
                for u in 0..n_ucols {
                    let c = *ucols.get_unchecked(u) as usize;
                    let q = _mm_loadu_si128(cols_ptr.add(c * col_nb + r_blk * 16) as *const __m128i);
                    let w_lo_i8 = _mm_shuffle_epi8(lut128, _mm_and_si128(q, m0f));
                    let w_hi_i8 =
                        _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q, 4), m0f));
                    *w_tile_lo.get_unchecked_mut(u) =
                        _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w_lo_i8));
                    *w_tile_hi.get_unchecked_mut(u) =
                        _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w_hi_i8));
                }
                let d_lo = e8m0_16_to_fp32_half(scales_ptr.add(r_base));
                let d_hi = e8m0_16_to_fp32_half(scales_ptr.add(r_base + 16));
                for ti in 0..tc {
                    let n_act = *tok_n_act.get_unchecked(ti) as usize;
                    if n_act == 0 {
                        continue;
                    }
                    let u_row = tok_u_idx.get_unchecked(ti);
                    let h_row = tok_h.get_unchecked(ti);
                    let mut acc_lo = _mm512_setzero_ps();
                    let mut acc_hi = _mm512_setzero_ps();
                    for k in 0..n_act {
                        let u = *u_row.get_unchecked(k) as usize;
                        let hv = _mm512_set1_ps(*h_row.get_unchecked(k));
                        acc_lo = _mm512_fmadd_ps(hv, *w_tile_lo.get_unchecked(u), acc_lo);
                        acc_hi = _mm512_fmadd_ps(hv, *w_tile_hi.get_unchecked(u), acc_hi);
                    }
                    let out_t = out_base.add(ti * out_stride + out_off);
                    let cur_lo = _mm512_loadu_ps(out_t);
                    let cur_hi = _mm512_loadu_ps(out_t.add(16));
                    _mm512_storeu_ps(out_t, _mm512_fmadd_ps(d_lo, acc_lo, cur_lo));
                    _mm512_storeu_ps(out_t.add(16), _mm512_fmadd_ps(d_hi, acc_hi, cur_hi));
                }
            }
        }

        if rem_r > 0 {
            let out_tail = full_rows - row_start;
            for ti in 0..tc {
                let n_act = tok_n_act[ti] as usize;
                if n_act == 0 {
                    continue;
                }
                let mut acc = [0.0f64; QK_MXFP4];
                for k in 0..n_act {
                    let c = ucols[tok_u_idx[ti][k] as usize] as usize;
                    let hf = tok_h[ti][k] as f64;
                    let tail = &cols_data[c * col_nb + r_blk_end * 16..c * col_nb + col_nb];
                    for pair in 0..rem_r.div_ceil(2) {
                        let byte = tail[pair];
                        let r0 = pair * 2;
                        acc[r0] += hf * (KVALUES_MXFP4_X2[(byte & 0x0f) as usize] as f64);
                        if r0 + 1 < rem_r {
                            acc[r0 + 1] += hf * (KVALUES_MXFP4_X2[(byte >> 4) as usize] as f64);
                        }
                    }
                }
                let out_t = &mut out_rows[ti * out_stride..ti * out_stride + slice_rows];
                for i in 0..rem_r {
                    let d = e8m0_to_fp32_half(scales[full_rows + i]) as f64;
                    out_t[out_tail + i] = ((out_t[out_tail + i] as f64) + d * acc[i]) as f32;
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller ensures Cascade Lake AVX-512 support and valid raw_w_down/h/out_slice bounds for row_start..row_end.
    pub unsafe fn accum_raw_wdown_rows_m1_avx512(
        raw_w_down: &[u8],
        out_dim: usize,
        inter_dim: usize,
        h: &[f32],
        row_start: usize,
        row_end: usize,
        out_slice: &mut [f32],
    ) {
        let nb_cols = inter_dim / QK_MXFP4;
        let row_bytes = nb_cols * BLOCK_MXFP4_BYTES;
        let full_32_end = (row_end / QK_MXFP4) * QK_MXFP4;
        let rem_r = if row_end == out_dim {
            out_dim.saturating_sub(full_32_end)
        } else {
            0
        };
        let n_mask_cached = nb_cols.min(RAW_WDOWN_MAX_STACK_BG);
        let mut bg_masks = [0u32; RAW_WDOWN_MAX_STACK_BG];
        for bg in 0..n_mask_cached {
            let h_base = bg * QK_MXFP4;
            let mut m = 0u32;
            for c in 0..QK_MXFP4 {
                if h[h_base + c] != 0.0 {
                    m |= 1u32 << c;
                }
            }
            bg_masks[bg] = m;
        }

        // SAFETY: All pointer offsets lie within raw_w_down (out_dim*row_bytes), h (inter_dim), tile (16*576), and out_slice.
        unsafe {
            let lut128 = _mm_loadu_si128(KVALUES_MXFP4_X2.as_ptr() as *const __m128i);
            let m0f = _mm_set1_epi8(0x0f);
            let raw_ptr = raw_w_down.as_ptr();
            let h_ptr = h.as_ptr();
            let out_ptr = out_slice.as_mut_ptr();
            let mut tile = AlignedRawTile([0u8; 16 * RAW_WDOWN_TILE_STRIDE]);
            let tile_ptr = tile.0.as_mut_ptr();
            let mut saved_q = [_mm_setzero_si128(); 16];

            let mut r_base = row_start;
            while r_base < full_32_end {
                let mut out_v = _mm512_setzero_ps();
                let mut bg0 = 0usize;
                while bg0 < nb_cols {
                    let bg_cnt = (nb_cols - bg0).min(RAW_WDOWN_BG_TILE);
                    let mut tile_masks = [0u32; RAW_WDOWN_BG_TILE];
                    let mut any_tile = false;
                    for db in 0..bg_cnt {
                        let bg = bg0 + db;
                        let mask = if bg < RAW_WDOWN_MAX_STACK_BG {
                            bg_masks[bg]
                        } else {
                            let h_base = bg * QK_MXFP4;
                            let mut m = 0u32;
                            for c in 0..QK_MXFP4 {
                                if *h_ptr.add(h_base + c) != 0.0 {
                                    m |= 1u32 << c;
                                }
                            }
                            m
                        };
                        tile_masks[db] = mask;
                        if mask != 0 {
                            any_tile = true;
                        }
                    }
                    if !any_tile {
                        bg0 += bg_cnt;
                        continue;
                    }
                    let byte_start = bg0 * BLOCK_MXFP4_BYTES;
                    let copy_bytes = bg_cnt * BLOCK_MXFP4_BYTES;
                    for ri in 0..16 {
                        let src = raw_ptr.add((r_base + ri) * row_bytes + byte_start);
                        if ri + 2 < 16 {
                            let pf = raw_ptr.add((r_base + ri + 2) * row_bytes + byte_start);
                            _mm_prefetch(pf as *const i8, _MM_HINT_T0);
                            if copy_bytes > 256 {
                                _mm_prefetch(pf.add(256) as *const i8, _MM_HINT_T0);
                            }
                        }
                        copy_optane_row_slice_avx512(
                            src,
                            tile_ptr.add(ri * RAW_WDOWN_TILE_STRIDE),
                            copy_bytes,
                        );
                    }
                    for db in 0..bg_cnt {
                        let mask = tile_masks[db];
                        if mask == 0 {
                            continue;
                        }
                        let bg = bg0 + db;
                        let h_base = bg * QK_MXFP4;
                        let blk_off = db * BLOCK_MXFP4_BYTES;
                        let lo_mask = mask & 0xFFFF;
                        let hi_mask = mask >> 16;
                        let both_mask = lo_mask & hi_mask;
                        let mut acc = _mm512_setzero_ps();
                        let mut ml = lo_mask;
                        while ml != 0 {
                            let c = ml.trailing_zeros() as usize;
                            ml &= ml - 1;
                            let hv = _mm512_set1_ps(*h_ptr.add(h_base + c));
                            let byte_off = blk_off + 1 + c;
                            let mut b = [0u8; 16];
                            for ri in 0..16 {
                                b[ri] = *tile_ptr.add(ri * RAW_WDOWN_TILE_STRIDE + byte_off);
                            }
                            let q = _mm_loadu_si128(b.as_ptr() as *const __m128i);
                            if (both_mask & (1u32 << c)) != 0 {
                                *saved_q.get_unchecked_mut(c) = q;
                            }
                            let n = _mm_and_si128(q, m0f);
                            let w = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(
                                lut128, n,
                            )));
                            acc = _mm512_fmadd_ps(hv, w, acc);
                        }
                        let mut mh = hi_mask;
                        while mh != 0 {
                            let j = mh.trailing_zeros() as usize;
                            mh &= mh - 1;
                            let hv = _mm512_set1_ps(*h_ptr.add(h_base + 16 + j));
                            let q = if (both_mask & (1u32 << j)) != 0 {
                                *saved_q.get_unchecked(j)
                            } else {
                                let byte_off = blk_off + 1 + j;
                                let mut b = [0u8; 16];
                                for ri in 0..16 {
                                    b[ri] = *tile_ptr.add(ri * RAW_WDOWN_TILE_STRIDE + byte_off);
                                }
                                _mm_loadu_si128(b.as_ptr() as *const __m128i)
                            };
                            let n = _mm_and_si128(_mm_srli_epi16(q, 4), m0f);
                            let w = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(
                                lut128, n,
                            )));
                            acc = _mm512_fmadd_ps(hv, w, acc);
                        }
                        let mut e = [0u8; 16];
                        for ri in 0..16 {
                            e[ri] = *tile_ptr.add(ri * RAW_WDOWN_TILE_STRIDE + blk_off);
                        }
                        let d_v = e8m0_16_to_fp32_half(e.as_ptr());
                        out_v = _mm512_fmadd_ps(d_v, acc, out_v);
                    }
                    bg0 += bg_cnt;
                }
                _mm512_storeu_ps(out_ptr.add(r_base - row_start), out_v);
                r_base += 16;
            }
        }

        if rem_r > 0 {
            let out_tail = full_32_end - row_start;
            for r in full_32_end..row_end {
                let r_slice = &raw_w_down[r * row_bytes..(r + 1) * row_bytes];
                let mut out_val = 0.0f32;
                for bg in 0..nb_cols {
                    let h_base = bg * QK_MXFP4;
                    let mask = if bg < RAW_WDOWN_MAX_STACK_BG {
                        bg_masks[bg]
                    } else {
                        let mut m = 0u32;
                        for c in 0..QK_MXFP4 {
                            if h[h_base + c] != 0.0 {
                                m |= 1u32 << c;
                            }
                        }
                        m
                    };
                    if mask == 0 {
                        continue;
                    }
                    let blk = &r_slice[bg * BLOCK_MXFP4_BYTES..(bg + 1) * BLOCK_MXFP4_BYTES];
                    let mut acc = 0.0f64;
                    let mut m_iter = mask;
                    while m_iter != 0 {
                        let c = m_iter.trailing_zeros() as usize;
                        m_iter &= m_iter - 1;
                        let byte = blk[1 + (c & 15)];
                        let nib = if c < 16 { byte & 0x0f } else { byte >> 4 };
                        acc += (h[h_base + c] as f64) * (KVALUES_MXFP4_X2[nib as usize] as f64);
                    }
                    let d = e8m0_to_fp32_half(blk[0]) as f64;
                    out_val = ((out_val as f64) + d * acc) as f32;
                }
                out_slice[out_tail + (r - full_32_end)] = out_val;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller ensures Cascade Lake AVX-512 support and all slices cover m rows & row_start..row_end.
    pub unsafe fn accum_raw_wdown_rows_batch_avx512(
        raw_w_down: &[u8],
        out_dim: usize,
        inter_dim: usize,
        h_rows: &[f32],
        m: usize,
        row_start: usize,
        row_end: usize,
        out_rows: &mut [f32],
        out_stride: usize,
    ) {
        let nb_cols = inter_dim / QK_MXFP4;
        let row_bytes = nb_cols * BLOCK_MXFP4_BYTES;
        let full_32_end = (row_end / QK_MXFP4) * QK_MXFP4;
        let rem_r = if row_end == out_dim {
            out_dim.saturating_sub(full_32_end)
        } else {
            0
        };
        let n_mask_cached = nb_cols.min(RAW_WDOWN_MAX_STACK_BG);
        let mut bg_union = [0u32; RAW_WDOWN_MAX_STACK_BG];
        for bg in 0..n_mask_cached {
            let h_base = bg * QK_MXFP4;
            let mut u = 0u32;
            for t in 0..m {
                let ht = &h_rows[t * inter_dim + h_base..t * inter_dim + h_base + QK_MXFP4];
                for c in 0..QK_MXFP4 {
                    if ht[c] != 0.0 {
                        u |= 1u32 << c;
                    }
                }
            }
            bg_union[bg] = u;
        }

        // SAFETY: All pointer offsets lie within raw_w_down (out_dim*row_bytes), h_rows (m*inter_dim), tile, and out_rows.
        unsafe {
            let lut128 = _mm_loadu_si128(KVALUES_MXFP4_X2.as_ptr() as *const __m128i);
            let m0f = _mm_set1_epi8(0x0f);
            let raw_ptr = raw_w_down.as_ptr();
            let h_ptr = h_rows.as_ptr();
            let out_base = out_rows.as_mut_ptr();
            let mut tile = AlignedRawTile([0u8; 16 * RAW_WDOWN_TILE_STRIDE]);
            let tile_ptr = tile.0.as_mut_ptr();
            let mut w_tile = [_mm512_setzero_ps(); QK_MXFP4];

            let mut r_base = row_start;
            while r_base < full_32_end {
                let r_out_off = r_base - row_start;
                let use_reg_acc = m <= RAW_WDOWN_REG_M_CAP;
                let mut out_reg = [_mm512_setzero_ps(); RAW_WDOWN_REG_M_CAP];
                let mut bg0 = 0usize;
                while bg0 < nb_cols {
                    let bg_cnt = (nb_cols - bg0).min(RAW_WDOWN_BG_TILE);
                    let mut tile_u = [0u32; RAW_WDOWN_BG_TILE];
                    let mut any_tile = false;
                    for db in 0..bg_cnt {
                        let bg = bg0 + db;
                        let u = if bg < RAW_WDOWN_MAX_STACK_BG {
                            bg_union[bg]
                        } else {
                            let h_base = bg * QK_MXFP4;
                            let mut mask = 0u32;
                            for t in 0..m {
                                let ht_p = h_ptr.add(t * inter_dim + h_base);
                                for c in 0..QK_MXFP4 {
                                    if *ht_p.add(c) != 0.0 {
                                        mask |= 1u32 << c;
                                    }
                                }
                            }
                            mask
                        };
                        tile_u[db] = u;
                        if u != 0 {
                            any_tile = true;
                        }
                    }
                    if !any_tile {
                        bg0 += bg_cnt;
                        continue;
                    }
                    let byte_start = bg0 * BLOCK_MXFP4_BYTES;
                    let copy_bytes = bg_cnt * BLOCK_MXFP4_BYTES;
                    for ri in 0..16 {
                        let src = raw_ptr.add((r_base + ri) * row_bytes + byte_start);
                        if ri + 2 < 16 {
                            let pf = raw_ptr.add((r_base + ri + 2) * row_bytes + byte_start);
                            _mm_prefetch(pf as *const i8, _MM_HINT_T0);
                            if copy_bytes > 256 {
                                _mm_prefetch(pf.add(256) as *const i8, _MM_HINT_T0);
                            }
                        }
                        copy_optane_row_slice_avx512(
                            src,
                            tile_ptr.add(ri * RAW_WDOWN_TILE_STRIDE),
                            copy_bytes,
                        );
                    }
                    for db in 0..bg_cnt {
                        let u_mask = tile_u[db];
                        if u_mask == 0 {
                            continue;
                        }
                        let bg = bg0 + db;
                        let h_base = bg * QK_MXFP4;
                        let blk_off = db * BLOCK_MXFP4_BYTES;
                        let lo_u = u_mask & 0xFFFF;
                        let hi_u = u_mask >> 16;
                        let mut active_j = lo_u | hi_u;
                        while active_j != 0 {
                            let j = active_j.trailing_zeros() as usize;
                            active_j &= active_j - 1;
                            let byte_off = blk_off + 1 + j;
                            let mut b = [0u8; 16];
                            for ri in 0..16 {
                                b[ri] = *tile_ptr.add(ri * RAW_WDOWN_TILE_STRIDE + byte_off);
                            }
                            let q = _mm_loadu_si128(b.as_ptr() as *const __m128i);
                            if (lo_u & (1u32 << j)) != 0 {
                                let n_lo = _mm_and_si128(q, m0f);
                                *w_tile.get_unchecked_mut(j) = _mm512_cvtepi32_ps(
                                    _mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut128, n_lo)),
                                );
                            }
                            if (hi_u & (1u32 << j)) != 0 {
                                let n_hi = _mm_and_si128(_mm_srli_epi16(q, 4), m0f);
                                *w_tile.get_unchecked_mut(16 + j) = _mm512_cvtepi32_ps(
                                    _mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut128, n_hi)),
                                );
                            }
                        }
                        let mut e = [0u8; 16];
                        for ri in 0..16 {
                            e[ri] = *tile_ptr.add(ri * RAW_WDOWN_TILE_STRIDE + blk_off);
                        }
                        let d_v = e8m0_16_to_fp32_half(e.as_ptr());
                        for t in 0..m {
                            let ht_p = h_ptr.add(t * inter_dim + h_base);
                            let mut acc = _mm512_setzero_ps();
                            let mut any_t = false;
                            let mut um = u_mask;
                            while um != 0 {
                                let c = um.trailing_zeros() as usize;
                                um &= um - 1;
                                let v = *ht_p.add(c);
                                if v != 0.0 {
                                    acc = _mm512_fmadd_ps(
                                        _mm512_set1_ps(v),
                                        *w_tile.get_unchecked(c),
                                        acc,
                                    );
                                    any_t = true;
                                }
                            }
                            if any_t {
                                if use_reg_acc {
                                    *out_reg.get_unchecked_mut(t) = _mm512_fmadd_ps(
                                        d_v,
                                        acc,
                                        *out_reg.get_unchecked(t),
                                    );
                                } else {
                                    let out_t = out_base.add(t * out_stride + r_out_off);
                                    let cur = _mm512_loadu_ps(out_t);
                                    _mm512_storeu_ps(out_t, _mm512_fmadd_ps(d_v, acc, cur));
                                }
                            }
                        }
                    }
                    bg0 += bg_cnt;
                }
                if use_reg_acc {
                    for t in 0..m {
                        _mm512_storeu_ps(
                            out_base.add(t * out_stride + r_out_off),
                            *out_reg.get_unchecked(t),
                        );
                    }
                }
                r_base += 16;
            }
        }

        if rem_r > 0 {
            let out_tail = full_32_end - row_start;
            for r in full_32_end..row_end {
                let r_slice = &raw_w_down[r * row_bytes..(r + 1) * row_bytes];
                let r_off = out_tail + (r - full_32_end);
                for bg in 0..nb_cols {
                    let h_base = bg * QK_MXFP4;
                    let u_mask = if bg < RAW_WDOWN_MAX_STACK_BG {
                        bg_union[bg]
                    } else {
                        let mut u = 0u32;
                        for t in 0..m {
                            let ht = &h_rows[t * inter_dim + h_base..t * inter_dim + h_base + QK_MXFP4];
                            for c in 0..QK_MXFP4 {
                                if ht[c] != 0.0 {
                                    u |= 1u32 << c;
                                }
                            }
                        }
                        u
                    };
                    if u_mask == 0 {
                        continue;
                    }
                    let blk = &r_slice[bg * BLOCK_MXFP4_BYTES..(bg + 1) * BLOCK_MXFP4_BYTES];
                    let d = e8m0_to_fp32_half(blk[0]) as f64;
                    for t in 0..m {
                        let ht = &h_rows[t * inter_dim + h_base..t * inter_dim + h_base + QK_MXFP4];
                        let mut acc = 0.0f64;
                        let mut any_t = false;
                        let mut um = u_mask;
                        while um != 0 {
                            let c = um.trailing_zeros() as usize;
                            um &= um - 1;
                            let v = ht[c];
                            if v != 0.0 {
                                any_t = true;
                                let byte = blk[1 + (c & 15)];
                                let nib = if c < 16 { byte & 0x0f } else { byte >> 4 };
                                acc += (v as f64) * (KVALUES_MXFP4_X2[nib as usize] as f64);
                            }
                        }
                        if any_t {
                            let dst = &mut out_rows[t * out_stride + r_off];
                            *dst = ((*dst as f64) + d * acc) as f32;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(all(target_os = "linux", not(miri), target_arch = "x86_64"))]
mod numa_buf {
    use std::ffi::{c_int, c_void};

    const HUGE_PAGE_2MIB: usize = 2 * 1024 * 1024;

    const PROT_READ_WRITE: c_int = 0x3;
    const MAP_PRIVATE_ANON: c_int = 0x22;
    const MAP_HUGETLB: c_int = 0x40000;
    const MAP_HUGE_1GB: c_int = 30 << 26;
    const MAP_FAILED: *mut c_void = !0usize as *mut c_void;
    const MADV_RANDOM: c_int = 1;
    const MADV_HUGEPAGE: c_int = 14;
    const SYS_MBIND: isize = 237;
    const MPOL_BIND: usize = 2;
    const MPOL_MF_STRICT_MOVE: usize = 3;

    extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
        fn syscall(num: isize, ...) -> isize;
    }

    fn node0_has_free_hugetlb_1g_pages(needed_pages: usize) -> bool {
        if !std::path::Path::new("/sys/devices/system/node/node1").exists() {
            return true;
        }
        std::fs::read_to_string(
            "/sys/devices/system/node/node0/hugepages/hugepages-1048576kB/free_hugepages",
        )
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .is_some_and(|n| n >= needed_pages)
    }

    // SAFETY: Caller guarantees ptr..ptr+len is a valid live mmap region.
    pub unsafe fn advise_random(ptr: *const u8, len: usize) -> bool {
        if ptr.is_null() || len == 0 {
            return false;
        }
        // SAFETY: Caller guarantees ptr..ptr+len is a valid live mmap region.
        unsafe { madvise(ptr as *mut c_void, len, MADV_RANDOM) == 0 }
    }

    pub struct ZoneABuffer {
        raw_ptr: *mut u8,
        raw_len: usize,
        aligned_ptr: *mut u8,
        usable_len: usize,
        node0_bound: bool,
        hugepages_advised: bool,
        is_hugetlb_1g: bool,
    }

    // SAFETY: ZoneABuffer uniquely owns its anonymous mmap region and never aliases it.
    unsafe impl Send for ZoneABuffer {}
    // SAFETY: Shared references to ZoneABuffer expose immutable byte slices only.
    unsafe impl Sync for ZoneABuffer {}

    impl ZoneABuffer {
        pub fn alloc_with_hugetlb(
            capacity: usize,
            strict_node0: bool,
            hugetlb_1g: bool,
        ) -> Result<Self, String> {
            if let Some(raw_len_1g) = super::plan_nemochonk_hugetlb_1g_bytes(
                capacity,
                super::NEMOCHONK_ZONE_A_MAX_BYTES,
                hugetlb_1g,
            ) {
                let needed_pages = raw_len_1g / super::HUGE_PAGE_1GIB;
                if node0_has_free_hugetlb_1g_pages(needed_pages) {
                    // SAFETY: Anonymous private 1GiB HugeTLB mmap with exact 1GiB-multiple length.
                    let raw = unsafe {
                        mmap(
                            core::ptr::null_mut(),
                            raw_len_1g,
                            PROT_READ_WRITE,
                            MAP_PRIVATE_ANON | MAP_HUGETLB | MAP_HUGE_1GB,
                            -1,
                            0,
                        )
                    };
                    if raw != MAP_FAILED && !raw.is_null() {
                        let nodemask: u64 = 1u64;
                        // SAFETY: SYS_mbind(237) binds 1GiB HugeTLB range to NUMA node 0 before first touch.
                        let bind_rc = unsafe {
                            syscall(
                                SYS_MBIND,
                                raw,
                                raw_len_1g,
                                MPOL_BIND,
                                &nodemask as *const u64,
                                64usize,
                                MPOL_MF_STRICT_MOVE,
                            )
                        };
                        let node0_bound = bind_rc == 0;
                        if !strict_node0 || node0_bound {
                            return Ok(Self {
                                raw_ptr: raw as *mut u8,
                                raw_len: raw_len_1g,
                                aligned_ptr: raw as *mut u8,
                                usable_len: raw_len_1g,
                                node0_bound,
                                hugepages_advised: false,
                                is_hugetlb_1g: true,
                            });
                        }
                        // SAFETY: raw was returned by mmap with exact 1GiB-multiple raw_len_1g and is unmapped before 2MiB THP fallback.
                        unsafe {
                            let _ = munmap(raw, raw_len_1g);
                        }
                    }
                }
            }

            let align_2m = capacity >= HUGE_PAGE_2MIB;
            let usable_len = if align_2m {
                capacity
                    .checked_add(HUGE_PAGE_2MIB - 1)
                    .map(|v| v & !(HUGE_PAGE_2MIB - 1))
                    .ok_or_else(|| "ZoneABuffer 2MiB alignment overflow".to_string())?
            } else {
                capacity.max(4096)
            };
            let raw_len = if align_2m {
                usable_len
                    .checked_add(HUGE_PAGE_2MIB)
                    .ok_or_else(|| "ZoneABuffer mmap length overflow".to_string())?
            } else {
                usable_len
            };

            // SAFETY: Anonymous private mmap with null hint and fd=-1 is valid on Linux.
            let raw = unsafe {
                mmap(
                    core::ptr::null_mut(),
                    raw_len,
                    PROT_READ_WRITE,
                    MAP_PRIVATE_ANON,
                    -1,
                    0,
                )
            };
            if raw == MAP_FAILED || raw.is_null() {
                return Err(format!("ZoneABuffer mmap({raw_len}) failed"));
            }

            let raw_addr = raw as usize;
            let aligned_addr = if align_2m {
                (raw_addr + (HUGE_PAGE_2MIB - 1)) & !(HUGE_PAGE_2MIB - 1)
            } else {
                raw_addr
            };
            let aligned_ptr = aligned_addr as *mut u8;

            // SAFETY: aligned_ptr..aligned_ptr+usable_len lies within raw..raw+raw_len.
            let madv_rc = unsafe { madvise(aligned_ptr as *mut c_void, usable_len, MADV_HUGEPAGE) };
            let nodemask: u64 = 1u64;
            // SAFETY: SYS_mbind(237) binds aligned_ptr..aligned_ptr+usable_len to NUMA node 0 via valid nodemask.
            let bind_rc = unsafe {
                syscall(
                    SYS_MBIND,
                    aligned_ptr as *mut c_void,
                    usable_len,
                    MPOL_BIND,
                    &nodemask as *const u64,
                    64usize,
                    MPOL_MF_STRICT_MOVE,
                )
            };
            let node0_bound = bind_rc == 0;
            if strict_node0 && !node0_bound {
                // SAFETY: raw was returned by mmap with raw_len and is unmapped on error before returning.
                unsafe {
                    let _ = munmap(raw, raw_len);
                }
                return Err(format!(
                    "ZoneABuffer strict NUMA Node-0 MPOL_BIND failed (rc={bind_rc})"
                ));
            }
            Ok(Self {
                raw_ptr: raw as *mut u8,
                raw_len,
                aligned_ptr,
                usable_len,
                node0_bound,
                hugepages_advised: madv_rc == 0,
                is_hugetlb_1g: false,
            })
        }

        #[inline]
        pub fn as_slice(&self) -> &[u8] {
            // SAFETY: aligned_ptr..aligned_ptr+usable_len is exclusively owned readable memory.
            unsafe { core::slice::from_raw_parts(self.aligned_ptr, self.usable_len) }
        }

        #[inline]
        pub fn as_mut_slice(&mut self) -> &mut [u8] {
            // SAFETY: aligned_ptr..aligned_ptr+usable_len is exclusively owned writable memory.
            unsafe { core::slice::from_raw_parts_mut(self.aligned_ptr, self.usable_len) }
        }

        #[inline]
        pub fn len(&self) -> usize {
            self.usable_len
        }

        #[inline]
        pub fn node0_bound(&self) -> bool {
            self.node0_bound
        }

        #[inline]
        pub fn hugepages_advised(&self) -> bool {
            self.hugepages_advised
        }

        #[inline]
        pub fn is_hugetlb_1g(&self) -> bool {
            self.is_hugetlb_1g
        }
    }

    impl Drop for ZoneABuffer {
        fn drop(&mut self) {
            if !self.raw_ptr.is_null() && self.raw_len > 0 {
                // SAFETY: raw_ptr was returned by mmap with raw_len and is unmapped once on drop.
                unsafe {
                    let _ = munmap(self.raw_ptr as *mut c_void, self.raw_len);
                }
            }
        }
    }
}

#[cfg(not(all(target_os = "linux", not(miri), target_arch = "x86_64")))]
mod numa_buf {
    pub struct ZoneABuffer {
        buf: Vec<u8>,
    }

    impl ZoneABuffer {
        pub fn alloc_with_hugetlb(
            capacity: usize,
            strict_node0: bool,
            _hugetlb_1g: bool,
        ) -> Result<Self, String> {
            if strict_node0 {
                return Err("strict NUMA Node-0 MPOL_BIND requires native Linux x86_64".to_string());
            }
            let len = capacity.max(64);
            Ok(Self { buf: vec![0u8; len] })
        }

        #[inline]
        pub fn as_slice(&self) -> &[u8] {
            &self.buf
        }

        #[inline]
        pub fn as_mut_slice(&mut self) -> &mut [u8] {
            &mut self.buf
        }

        #[inline]
        pub fn len(&self) -> usize {
            self.buf.len()
        }

        #[inline]
        pub fn node0_bound(&self) -> bool {
            false
        }

        #[inline]
        pub fn hugepages_advised(&self) -> bool {
            false
        }

        #[inline]
        pub fn is_hugetlb_1g(&self) -> bool {
            false
        }
    }

    #[cfg(not(miri))]
    // SAFETY: No-op stub on non-Linux/non-x86_64 targets.
    pub unsafe fn advise_random(_ptr: *const u8, _len: usize) -> bool {
        false
    }
}

struct ArenaSyncMutPtr<T>(*mut T);

// SAFETY: Parallel repack workers access strictly disjoint pre-reserved byte ranges indexed by unique item IDs.
unsafe impl<T: Send> Sync for ArenaSyncMutPtr<T> {}

enum RawExpertSource<'a> {
    Slice(&'a [u8]),
    File {
        file: &'a File,
        base_off: u64,
        total_len: usize,
    },
}

impl<'a> RawExpertSource<'a> {
    fn from_gguf(m: &'a GgufModel, spec: &NemoChonkTensorSpec) -> Result<Self, String> {
        if let Some(bytes) = m.tensor_bytes(&spec.name) {
            if bytes.len() != spec.nbytes {
                return Err(format!(
                    "tensor {} mmap len {} != spec.nbytes {}",
                    spec.name,
                    bytes.len(),
                    spec.nbytes
                ));
            }
            return Ok(Self::Slice(bytes));
        }
        if let Some((file, base_off, total_len)) = m.tensor_file_loc(&spec.name) {
            if total_len != spec.nbytes {
                return Err(format!(
                    "tensor {} file len {total_len} != spec.nbytes {}",
                    spec.name, spec.nbytes
                ));
            }
            return Ok(Self::File {
                file,
                base_off,
                total_len,
            });
        }
        Err(format!("missing tensor data for {}", spec.name))
    }

    #[inline]
    fn total_len(&self) -> usize {
        match self {
            Self::Slice(s) => s.len(),
            Self::File { total_len, .. } => *total_len,
        }
    }

    #[inline]
    fn is_file(&self) -> bool {
        matches!(self, Self::File { .. })
    }

    fn read_slice<'b>(
        &self,
        off: usize,
        len: usize,
        scratch: &'b mut Vec<u8>,
    ) -> Result<&'b [u8], String>
    where
        'a: 'b,
    {
        match self {
            Self::Slice(s) => {
                let end = off
                    .checked_add(len)
                    .ok_or_else(|| "RawExpertSource slice end overflow".to_string())?;
                if end > s.len() {
                    return Err(format!(
                        "RawExpertSource range {off}..{end} exceeds slice len {}",
                        s.len()
                    ));
                }
                Ok(&s[off..end])
            }
            Self::File {
                file,
                base_off,
                total_len,
            } => {
                let end = off
                    .checked_add(len)
                    .ok_or_else(|| "RawExpertSource file end overflow".to_string())?;
                if end > *total_len {
                    return Err(format!(
                        "RawExpertSource range {off}..{end} exceeds file tensor len {total_len}"
                    ));
                }
                #[cfg(unix)]
                {
                    let abs_off = base_off
                        .checked_add(off as u64)
                        .ok_or_else(|| "RawExpertSource abs offset overflow".to_string())?;
                    if scratch.len() != len {
                        scratch.resize(len, 0);
                    }
                    file.read_exact_at(scratch, abs_off).map_err(|e| {
                        format!("read_exact_at(off={abs_off}, len={len}) failed: {e}")
                    })?;
                    Ok(&scratch[..len])
                }
                #[cfg(not(unix))]
                {
                    let _ = (file, base_off, scratch);
                    Err("FileOnly parallel GGUF repack requires unix FileExt::read_exact_at".to_string())
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NemochonkArenaExpertMeta {
    pub layer: usize,
    pub expert_id: usize,
    pub latent_dim: usize,
    pub inter_dim: usize,
    pub w_up_off: usize,
    pub w_up_blocks: usize,
    pub w_down_off: usize,
    pub w_down_bytes: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct NemochonkArenaExpertView<'a> {
    pub latent_dim: usize,
    pub inter_dim: usize,
    pub w_up_r4: &'a [BlockMxfp4R4],
    pub w_down_col: ColMajorMxfp4View<'a>,
}

pub struct NemochonkCpuArena {
    storage: numa_buf::ZoneABuffer,
    used_bytes: usize,
    entries: Vec<NemochonkArenaExpertMeta>,
    by_key: BTreeMap<(usize, usize), usize>,
    dense_grid: Option<(usize, usize, Vec<u32>)>,
}

impl NemochonkCpuArena {
    pub fn new(capacity_bytes: usize) -> Result<Self, String> {
        Self::with_policy(capacity_bytes, false, false, None)
    }

    pub fn new_indexed(
        capacity_bytes: usize,
        n_layers: usize,
        n_experts: usize,
        strict_node0: bool,
    ) -> Result<Self, String> {
        Self::new_indexed_with_hugetlb(capacity_bytes, n_layers, n_experts, strict_node0, false)
    }

    pub fn new_indexed_with_hugetlb(
        capacity_bytes: usize,
        n_layers: usize,
        n_experts: usize,
        strict_node0: bool,
        hugetlb_1g: bool,
    ) -> Result<Self, String> {
        let total = n_layers
            .checked_mul(n_experts)
            .ok_or_else(|| "NemochonkCpuArena grid size overflow".to_string())?;
        Self::with_policy(
            capacity_bytes,
            strict_node0,
            hugetlb_1g,
            Some((n_layers, n_experts, total)),
        )
    }

    pub fn with_strict_node0(capacity_bytes: usize, strict_node0: bool) -> Result<Self, String> {
        Self::with_policy(capacity_bytes, strict_node0, false, None)
    }

    pub fn with_strict_node0_and_hugetlb(
        capacity_bytes: usize,
        strict_node0: bool,
        hugetlb_1g: bool,
    ) -> Result<Self, String> {
        Self::with_policy(capacity_bytes, strict_node0, hugetlb_1g, None)
    }

    fn with_policy(
        capacity_bytes: usize,
        strict_node0: bool,
        hugetlb_1g: bool,
        grid: Option<(usize, usize, usize)>,
    ) -> Result<Self, String> {
        if capacity_bytes == 0 || capacity_bytes > NEMOCHONK_ZONE_A_MAX_BYTES {
            return Err(format!(
                "NemochonkCpuArena capacity {} MiB outside Zone-A bounds 1..={NEMOCHONK_ZONE_A_CAP_MIB} MiB",
                capacity_bytes >> 20
            ));
        }
        let storage = numa_buf::ZoneABuffer::alloc_with_hugetlb(capacity_bytes, strict_node0, hugetlb_1g)?;
        let dense_grid = grid.map(|(nl, ne, tot)| (nl, ne, vec![u32::MAX; tot]));
        Ok(Self {
            storage,
            used_bytes: 0,
            entries: Vec::new(),
            by_key: BTreeMap::new(),
            dense_grid,
        })
    }

    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.storage.len()
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    #[inline]
    pub fn remaining_bytes(&self) -> usize {
        self.storage.len().saturating_sub(self.used_bytes)
    }

    #[inline]
    pub fn numa_node0_bound(&self) -> bool {
        self.storage.node0_bound()
    }

    #[inline]
    pub fn hugepages_advised(&self) -> bool {
        self.storage.hugepages_advised()
    }

    #[inline]
    pub fn is_hugetlb_1g(&self) -> bool {
        self.storage.is_hugetlb_1g()
    }

    #[inline]
    pub fn zone_b_spill_bytes(&self) -> usize {
        0
    }

    #[inline]
    pub fn expert_count(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    fn lookup_index(&self, layer: usize, expert_id: usize) -> Option<usize> {
        if let Some((nl, ne, ref grid)) = self.dense_grid {
            if layer < nl && expert_id < ne {
                let idx = grid[layer * ne + expert_id];
                return if idx == u32::MAX {
                    None
                } else {
                    Some(idx as usize)
                };
            }
        }
        self.by_key.get(&(layer, expert_id)).copied()
    }

    #[inline]
    pub fn contains_expert(&self, layer: usize, expert_id: usize) -> bool {
        self.lookup_index(layer, expert_id).is_some()
    }

    #[inline]
    pub fn layer_dims(&self, layer: usize) -> Option<(usize, usize)> {
        self.entries
            .iter()
            .find(|e| e.layer == layer)
            .map(|e| (e.latent_dim, e.inter_dim))
    }

    fn alloc_aligned(&mut self, bytes: usize) -> Result<usize, String> {
        let off = (self.used_bytes + (ARENA_SLOT_ALIGN - 1)) & !(ARENA_SLOT_ALIGN - 1);
        let end = off
            .checked_add(bytes)
            .ok_or_else(|| "NemochonkCpuArena offset overflow".to_string())?;
        if end > self.storage.len() {
            return Err(format!(
                "NemochonkCpuArena out of Zone-A capacity (need {end} B > {} B, 0 Zone-B spill)",
                self.storage.len()
            ));
        }
        self.used_bytes = end;
        Ok(off)
    }

    pub fn insert_expert_mxfp4(
        &mut self,
        layer: usize,
        expert_id: usize,
        latent_dim: usize,
        inter_dim: usize,
        raw_w_up: &[u8],
        raw_w_down: &[u8],
    ) -> Result<(), String> {
        let w_up_blocks = r4_block_count(inter_dim, latent_dim)?;
        let w_up_bytes = r4_matrix_bytes(inter_dim, latent_dim)?;
        let w_down_bytes = col_major_mxfp4_bytes(latent_dim, inter_dim)?;

        let saved_used = self.used_bytes;
        let w_up_off = self.alloc_aligned(w_up_bytes)?;
        let w_down_off = match self.alloc_aligned(w_down_bytes) {
            Ok(v) => v,
            Err(e) => {
                self.used_bytes = saved_used;
                return Err(e);
            }
        };

        let buf = self.storage.as_mut_slice();
        if let Err(e) = repack_mxfp4_to_r4_bytes(
            raw_w_up,
            inter_dim,
            latent_dim,
            &mut buf[w_up_off..w_up_off + w_up_bytes],
        ) {
            self.used_bytes = saved_used;
            return Err(e);
        }
        if let Err(e) = repack_mxfp4_wdown_to_col_major_into(
            raw_w_down,
            latent_dim,
            inter_dim,
            &mut buf[w_down_off..w_down_off + w_down_bytes],
        ) {
            self.used_bytes = saved_used;
            return Err(e);
        }

        let entry_idx = self.entries.len();
        self.entries.push(NemochonkArenaExpertMeta {
            layer,
            expert_id,
            latent_dim,
            inter_dim,
            w_up_off,
            w_up_blocks,
            w_down_off,
            w_down_bytes,
        });
        self.by_key.insert((layer, expert_id), entry_idx);
        if let Some((nl, ne, ref mut grid)) = self.dense_grid {
            if layer < nl && expert_id < ne {
                grid[layer * ne + expert_id] = entry_idx as u32;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn insert_layer_mxfp4_from_slices_parallel(
        &mut self,
        layer: usize,
        latent_dim: usize,
        inter_dim: usize,
        expert_ids: &[usize],
        all_up_raw: &[u8],
        all_down_raw: &[u8],
        pool: Option<&PinnedWorkerPool>,
    ) -> Result<(), String> {
        self.insert_layer_mxfp4_from_sources_parallel(
            layer,
            latent_dim,
            inter_dim,
            expert_ids,
            RawExpertSource::Slice(all_up_raw),
            RawExpertSource::Slice(all_down_raw),
            pool,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn insert_layer_mxfp4_from_gguf_parallel(
        &mut self,
        m: &GgufModel,
        layer: usize,
        up_spec: &NemoChonkTensorSpec,
        down_spec: &NemoChonkTensorSpec,
        latent_dim: usize,
        inter_dim: usize,
        expert_ids: &[usize],
        pool: Option<&PinnedWorkerPool>,
    ) -> Result<(), String> {
        if up_spec.ty != GgmlType::MXFP4 || down_spec.ty != GgmlType::MXFP4 {
            return Err(format!(
                "insert_layer_mxfp4_from_gguf_parallel requires MXFP4 tensors, got up={:?} down={:?}",
                up_spec.ty, down_spec.ty
            ));
        }
        let up_src = RawExpertSource::from_gguf(m, up_spec)?;
        let down_src = RawExpertSource::from_gguf(m, down_spec)?;
        self.insert_layer_mxfp4_from_sources_parallel(
            layer,
            latent_dim,
            inter_dim,
            expert_ids,
            up_src,
            down_src,
            pool,
        )
    }

    pub fn insert_experts_mxfp4_parallel(
        &mut self,
        layer: usize,
        latent_dim: usize,
        inter_dim: usize,
        experts: &[(usize, &[u8], &[u8])],
        pool: Option<&PinnedWorkerPool>,
    ) -> Result<(), String> {
        if experts.is_empty() {
            return Ok(());
        }
        let w_up_blocks = r4_block_count(inter_dim, latent_dim)?;
        let w_up_bytes = r4_matrix_bytes(inter_dim, latent_dim)?;
        let w_down_bytes = col_major_mxfp4_bytes(latent_dim, inter_dim)?;
        let raw_up_bytes = inter_dim
            .checked_mul(latent_dim / QK_MXFP4)
            .and_then(|v| v.checked_mul(BLOCK_MXFP4_BYTES))
            .ok_or_else(|| "insert_experts_mxfp4_parallel raw_up_bytes overflow".to_string())?;
        let raw_down_bytes = latent_dim
            .checked_mul(inter_dim / QK_MXFP4)
            .and_then(|v| v.checked_mul(BLOCK_MXFP4_BYTES))
            .ok_or_else(|| "insert_experts_mxfp4_parallel raw_down_bytes overflow".to_string())?;

        for &(eid, raw_up, raw_dn) in experts {
            if raw_up.len() != raw_up_bytes || raw_dn.len() != raw_down_bytes {
                return Err(format!(
                    "insert_experts_mxfp4_parallel layer={layer} eid={eid} raw lens ({}, {}) != expected ({raw_up_bytes}, {raw_down_bytes})",
                    raw_up.len(),
                    raw_dn.len()
                ));
            }
        }

        let saved_used = self.used_bytes;
        let mut slots: Vec<(usize, usize)> = Vec::with_capacity(experts.len());
        for _ in 0..experts.len() {
            let w_up_off = match self.alloc_aligned(w_up_bytes) {
                Ok(v) => v,
                Err(e) => {
                    self.used_bytes = saved_used;
                    return Err(e);
                }
            };
            let w_down_off = match self.alloc_aligned(w_down_bytes) {
                Ok(v) => v,
                Err(e) => {
                    self.used_bytes = saved_used;
                    return Err(e);
                }
            };
            slots.push((w_up_off, w_down_off));
        }

        if let Some(p) = pool.filter(|p| p.n_threads() > 1 && experts.len() > 1) {
            let mut errs: Vec<Option<String>> = vec![None; experts.len()];
            let base_ptr = self.storage.as_mut_slice().as_mut_ptr();

            struct ParSlicesCtx<'a> {
                experts: &'a [(usize, &'a [u8], &'a [u8])],
                slots: &'a [(usize, usize)],
                latent_dim: usize,
                inter_dim: usize,
                w_up_bytes: usize,
                w_down_bytes: usize,
                base_ptr: ArenaSyncMutPtr<u8>,
                errs_ptr: ArenaSyncMutPtr<Option<String>>,
            }

            fn worker_slices(ctx: &ParSlicesCtx<'_>, idx: usize) {
                let (_, raw_up, raw_dn) = ctx.experts[idx];
                let (w_up_off, w_down_off) = ctx.slots[idx];
                // SAFETY: Unique idx in 0..experts.len() references strictly disjoint pre-reserved arena slices.
                let (dst_up, dst_dn) = unsafe {
                    (
                        core::slice::from_raw_parts_mut(
                            ctx.base_ptr.0.add(w_up_off),
                            ctx.w_up_bytes,
                        ),
                        core::slice::from_raw_parts_mut(
                            ctx.base_ptr.0.add(w_down_off),
                            ctx.w_down_bytes,
                        ),
                    )
                };
                let res = repack_mxfp4_to_r4_bytes(raw_up, ctx.inter_dim, ctx.latent_dim, dst_up)
                    .and_then(|()| {
                        repack_mxfp4_wdown_to_col_major_into(
                            raw_dn,
                            ctx.latent_dim,
                            ctx.inter_dim,
                            dst_dn,
                        )
                    });
                if let Err(e) = res {
                    // SAFETY: Unique idx in 0..experts.len() owns errs_ptr[idx] exclusively.
                    unsafe {
                        *ctx.errs_ptr.0.add(idx) = Some(e);
                    }
                }
            }

            let ctx = ParSlicesCtx {
                experts,
                slots: &slots,
                latent_dim,
                inter_dim,
                w_up_bytes,
                w_down_bytes,
                base_ptr: ArenaSyncMutPtr(base_ptr),
                errs_ptr: ArenaSyncMutPtr(errs.as_mut_ptr()),
            };
            p.parallel_for(experts.len(), &ctx, worker_slices);
            for err in errs.into_iter().flatten() {
                self.used_bytes = saved_used;
                return Err(err);
            }
        } else {
            let buf = self.storage.as_mut_slice();
            for (idx, &(_, raw_up, raw_dn)) in experts.iter().enumerate() {
                let (w_up_off, w_down_off) = slots[idx];
                if let Err(e) = repack_mxfp4_to_r4_bytes(
                    raw_up,
                    inter_dim,
                    latent_dim,
                    &mut buf[w_up_off..w_up_off + w_up_bytes],
                ) {
                    self.used_bytes = saved_used;
                    return Err(e);
                }
                if let Err(e) = repack_mxfp4_wdown_to_col_major_into(
                    raw_dn,
                    latent_dim,
                    inter_dim,
                    &mut buf[w_down_off..w_down_off + w_down_bytes],
                ) {
                    self.used_bytes = saved_used;
                    return Err(e);
                }
            }
        }

        for (idx, &(expert_id, _, _)) in experts.iter().enumerate() {
            let (w_up_off, w_down_off) = slots[idx];
            let entry_idx = self.entries.len();
            self.entries.push(NemochonkArenaExpertMeta {
                layer,
                expert_id,
                latent_dim,
                inter_dim,
                w_up_off,
                w_up_blocks,
                w_down_off,
                w_down_bytes,
            });
            self.by_key.insert((layer, expert_id), entry_idx);
            if let Some((nl, ne, ref mut grid)) = self.dense_grid {
                if layer < nl && expert_id < ne {
                    grid[layer * ne + expert_id] = entry_idx as u32;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_layer_mxfp4_from_sources_parallel(
        &mut self,
        layer: usize,
        latent_dim: usize,
        inter_dim: usize,
        expert_ids: &[usize],
        up_src: RawExpertSource<'_>,
        down_src: RawExpertSource<'_>,
        pool: Option<&PinnedWorkerPool>,
    ) -> Result<(), String> {
        if expert_ids.is_empty() {
            return Ok(());
        }
        let w_up_blocks = r4_block_count(inter_dim, latent_dim)?;
        let w_up_bytes = r4_matrix_bytes(inter_dim, latent_dim)?;
        let w_down_bytes = col_major_mxfp4_bytes(latent_dim, inter_dim)?;
        let raw_up_bytes = inter_dim
            .checked_mul(latent_dim / QK_MXFP4)
            .and_then(|v| v.checked_mul(BLOCK_MXFP4_BYTES))
            .ok_or_else(|| "insert_layer_mxfp4 raw_up_bytes overflow".to_string())?;
        let raw_down_bytes = latent_dim
            .checked_mul(inter_dim / QK_MXFP4)
            .and_then(|v| v.checked_mul(BLOCK_MXFP4_BYTES))
            .ok_or_else(|| "insert_layer_mxfp4 raw_down_bytes overflow".to_string())?;

        for &eid in expert_ids {
            let up_end = eid
                .checked_mul(raw_up_bytes)
                .and_then(|v| v.checked_add(raw_up_bytes))
                .ok_or_else(|| format!("layer {layer} eid {eid} up offset overflow"))?;
            if up_end > up_src.total_len() {
                return Err(format!(
                    "layer {layer} eid {eid} up end {up_end} exceeds source len {}",
                    up_src.total_len()
                ));
            }
            let dn_end = eid
                .checked_mul(raw_down_bytes)
                .and_then(|v| v.checked_add(raw_down_bytes))
                .ok_or_else(|| format!("layer {layer} eid {eid} down offset overflow"))?;
            if dn_end > down_src.total_len() {
                return Err(format!(
                    "layer {layer} eid {eid} down end {dn_end} exceeds source len {}",
                    down_src.total_len()
                ));
            }
        }

        let saved_used = self.used_bytes;
        let mut slots: Vec<(usize, usize)> = Vec::with_capacity(expert_ids.len());
        for _ in 0..expert_ids.len() {
            let w_up_off = match self.alloc_aligned(w_up_bytes) {
                Ok(v) => v,
                Err(e) => {
                    self.used_bytes = saved_used;
                    return Err(e);
                }
            };
            let w_down_off = match self.alloc_aligned(w_down_bytes) {
                Ok(v) => v,
                Err(e) => {
                    self.used_bytes = saved_used;
                    return Err(e);
                }
            };
            slots.push((w_up_off, w_down_off));
        }

        if let Some(p) = pool.filter(|p| p.n_threads() > 1 && expert_ids.len() > 1) {
            let mut errs: Vec<Option<String>> = vec![None; expert_ids.len()];
            let base_ptr = self.storage.as_mut_slice().as_mut_ptr();

            struct ParLayerCtx<'a> {
                next_idx: AtomicUsize,
                expert_ids: &'a [usize],
                slots: &'a [(usize, usize)],
                up_src: RawExpertSource<'a>,
                down_src: RawExpertSource<'a>,
                latent_dim: usize,
                inter_dim: usize,
                raw_up_bytes: usize,
                raw_down_bytes: usize,
                w_up_bytes: usize,
                w_down_bytes: usize,
                base_ptr: ArenaSyncMutPtr<u8>,
                errs_ptr: ArenaSyncMutPtr<Option<String>>,
            }

            fn worker_layer_team(
                ctx: &ParLayerCtx<'_>,
                _tid: usize,
                _team: usize,
                _bar: &SpinBarrier,
            ) {
                let mut up_buf = if ctx.up_src.is_file() {
                    vec![0u8; ctx.raw_up_bytes]
                } else {
                    Vec::new()
                };
                let mut dn_buf = if ctx.down_src.is_file() {
                    vec![0u8; ctx.raw_down_bytes]
                } else {
                    Vec::new()
                };
                loop {
                    let idx = ctx.next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= ctx.expert_ids.len() {
                        break;
                    }
                    let eid = ctx.expert_ids[idx];
                    let (w_up_off, w_down_off) = ctx.slots[idx];
                    let res = (|| -> Result<(), String> {
                        let raw_up = ctx.up_src.read_slice(
                            eid * ctx.raw_up_bytes,
                            ctx.raw_up_bytes,
                            &mut up_buf,
                        )?;
                        let raw_dn = ctx.down_src.read_slice(
                            eid * ctx.raw_down_bytes,
                            ctx.raw_down_bytes,
                            &mut dn_buf,
                        )?;
                        // SAFETY: Unique idx from AtomicUsize::fetch_add(1) owns strictly disjoint pre-reserved arena slices.
                        let (dst_up, dst_dn) = unsafe {
                            (
                                core::slice::from_raw_parts_mut(
                                    ctx.base_ptr.0.add(w_up_off),
                                    ctx.w_up_bytes,
                                ),
                                core::slice::from_raw_parts_mut(
                                    ctx.base_ptr.0.add(w_down_off),
                                    ctx.w_down_bytes,
                                ),
                            )
                        };
                        repack_mxfp4_to_r4_bytes(raw_up, ctx.inter_dim, ctx.latent_dim, dst_up)?;
                        repack_mxfp4_wdown_to_col_major_into(
                            raw_dn,
                            ctx.latent_dim,
                            ctx.inter_dim,
                            dst_dn,
                        )
                    })();
                    if let Err(e) = res {
                        // SAFETY: Unique idx from AtomicUsize::fetch_add(1) owns errs_ptr[idx] exclusively.
                        unsafe {
                            *ctx.errs_ptr.0.add(idx) = Some(e);
                        }
                    }
                }
            }

            let ctx = ParLayerCtx {
                next_idx: AtomicUsize::new(0),
                expert_ids,
                slots: &slots,
                up_src,
                down_src,
                latent_dim,
                inter_dim,
                raw_up_bytes,
                raw_down_bytes,
                w_up_bytes,
                w_down_bytes,
                base_ptr: ArenaSyncMutPtr(base_ptr),
                errs_ptr: ArenaSyncMutPtr(errs.as_mut_ptr()),
            };
            p.run_team(&ctx, worker_layer_team);
            for err in errs.into_iter().flatten() {
                self.used_bytes = saved_used;
                return Err(err);
            }
        } else {
            let mut up_buf = if up_src.is_file() {
                vec![0u8; raw_up_bytes]
            } else {
                Vec::new()
            };
            let mut dn_buf = if down_src.is_file() {
                vec![0u8; raw_down_bytes]
            } else {
                Vec::new()
            };
            let buf = self.storage.as_mut_slice();
            for (idx, &eid) in expert_ids.iter().enumerate() {
                let (w_up_off, w_down_off) = slots[idx];
                let raw_up = match up_src.read_slice(eid * raw_up_bytes, raw_up_bytes, &mut up_buf)
                {
                    Ok(s) => s,
                    Err(e) => {
                        self.used_bytes = saved_used;
                        return Err(e);
                    }
                };
                let raw_dn =
                    match down_src.read_slice(eid * raw_down_bytes, raw_down_bytes, &mut dn_buf) {
                        Ok(s) => s,
                        Err(e) => {
                            self.used_bytes = saved_used;
                            return Err(e);
                        }
                    };
                if let Err(e) = repack_mxfp4_to_r4_bytes(
                    raw_up,
                    inter_dim,
                    latent_dim,
                    &mut buf[w_up_off..w_up_off + w_up_bytes],
                ) {
                    self.used_bytes = saved_used;
                    return Err(e);
                }
                if let Err(e) = repack_mxfp4_wdown_to_col_major_into(
                    raw_dn,
                    latent_dim,
                    inter_dim,
                    &mut buf[w_down_off..w_down_off + w_down_bytes],
                ) {
                    self.used_bytes = saved_used;
                    return Err(e);
                }
            }
        }

        for (idx, &expert_id) in expert_ids.iter().enumerate() {
            let (w_up_off, w_down_off) = slots[idx];
            let entry_idx = self.entries.len();
            self.entries.push(NemochonkArenaExpertMeta {
                layer,
                expert_id,
                latent_dim,
                inter_dim,
                w_up_off,
                w_up_blocks,
                w_down_off,
                w_down_bytes,
            });
            self.by_key.insert((layer, expert_id), entry_idx);
            if let Some((nl, ne, ref mut grid)) = self.dense_grid {
                if layer < nl && expert_id < ne {
                    grid[layer * ne + expert_id] = entry_idx as u32;
                }
            }
        }
        Ok(())
    }

    pub fn get_expert(&self, layer: usize, expert_id: usize) -> Option<NemochonkArenaExpertView<'_>> {
        let idx = self.lookup_index(layer, expert_id)?;
        let meta = self.entries.get(idx)?;
        let buf = self.storage.as_slice();
        let w_up_bytes = meta.w_up_blocks * core::mem::size_of::<BlockMxfp4R4>();
        let w_up_raw = &buf[meta.w_up_off..meta.w_up_off + w_up_bytes];
        // SAFETY: BlockMxfp4R4 is repr(C) with align 1, size 68, all u8 fields, and w_up_raw len == w_up_blocks * 68.
        let w_up_r4 = unsafe {
            core::slice::from_raw_parts(w_up_raw.as_ptr() as *const BlockMxfp4R4, meta.w_up_blocks)
        };
        let col_nb = col_major_mxfp4_col_nibble_bytes(meta.latent_dim);
        let group_bytes = meta.latent_dim + QK_MXFP4 * col_nb;
        let w_down_col = ColMajorMxfp4View {
            out_dim: meta.latent_dim,
            inter_dim: meta.inter_dim,
            col_nibble_bytes: col_nb,
            group_bytes,
            data: &buf[meta.w_down_off..meta.w_down_off + meta.w_down_bytes],
        };
        Some(NemochonkArenaExpertView {
            latent_dim: meta.latent_dim,
            inter_dim: meta.inter_dim,
            w_up_r4,
            w_down_col,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn replace_expert_slot_from_raw(
        &mut self,
        old_il: usize,
        old_eid: usize,
        new_il: usize,
        new_eid: usize,
        raw_w_up: &[u8],
        raw_w_down: &[u8],
        latent_dim: usize,
        inter_dim: usize,
        _pool: Option<&PinnedWorkerPool>,
    ) -> Result<bool, String> {
        let w_up_blocks = r4_block_count(inter_dim, latent_dim)?;
        let w_up_bytes = r4_matrix_bytes(inter_dim, latent_dim)?;
        let w_down_bytes = col_major_mxfp4_bytes(latent_dim, inter_dim)?;
        let exp_raw_up = inter_dim
            .checked_mul(latent_dim / QK_MXFP4)
            .and_then(|v| v.checked_mul(BLOCK_MXFP4_BYTES))
            .ok_or_else(|| "replace_expert_slot_from_raw raw_up overflow".to_string())?;
        let exp_raw_dn = latent_dim
            .checked_mul(inter_dim / QK_MXFP4)
            .and_then(|v| v.checked_mul(BLOCK_MXFP4_BYTES))
            .ok_or_else(|| "replace_expert_slot_from_raw raw_down overflow".to_string())?;
        if raw_w_up.len() != exp_raw_up || raw_w_down.len() != exp_raw_dn {
            return Err(format!(
                "replace_expert_slot_from_raw raw lens ({}, {}) != expected ({exp_raw_up}, {exp_raw_dn})",
                raw_w_up.len(),
                raw_w_down.len()
            ));
        }

        if old_il == new_il && old_eid == new_eid {
            return Ok(self.lookup_index(old_il, old_eid).is_some());
        }
        if self.lookup_index(new_il, new_eid).is_some() {
            return Ok(false);
        }
        let Some(entry_idx) = self.lookup_index(old_il, old_eid) else {
            return Ok(false);
        };
        let meta = match self.entries.get(entry_idx).copied() {
            Some(m) => m,
            None => return Ok(false),
        };
        let slot_up_bytes = meta.w_up_blocks * core::mem::size_of::<BlockMxfp4R4>();
        if slot_up_bytes != w_up_bytes || meta.w_down_bytes != w_down_bytes {
            return Err(format!(
                "replace_expert_slot_from_raw slot capacity mismatch: slot=({slot_up_bytes}, {}) vs new=({w_up_bytes}, {w_down_bytes})",
                meta.w_down_bytes
            ));
        }
        let up_end = meta
            .w_up_off
            .checked_add(w_up_bytes)
            .ok_or_else(|| "replace_expert_slot_from_raw up_end overflow".to_string())?;
        let dn_end = meta
            .w_down_off
            .checked_add(w_down_bytes)
            .ok_or_else(|| "replace_expert_slot_from_raw dn_end overflow".to_string())?;
        if up_end > self.storage.len() || dn_end > self.storage.len() {
            return Err("replace_expert_slot_from_raw slot offsets out of arena bounds".to_string());
        }

        let buf = self.storage.as_mut_slice();
        repack_mxfp4_to_r4_bytes(
            raw_w_up,
            inter_dim,
            latent_dim,
            &mut buf[meta.w_up_off..up_end],
        )?;
        repack_mxfp4_wdown_to_col_major_into(
            raw_w_down,
            latent_dim,
            inter_dim,
            &mut buf[meta.w_down_off..dn_end],
        )?;

        self.by_key.remove(&(old_il, old_eid));
        if let Some((nl, ne, ref mut grid)) = self.dense_grid {
            if old_il < nl && old_eid < ne {
                grid[old_il * ne + old_eid] = u32::MAX;
            }
            if new_il < nl && new_eid < ne {
                grid[new_il * ne + new_eid] = entry_idx as u32;
            }
        }
        if let Some(slot_meta) = self.entries.get_mut(entry_idx) {
            slot_meta.layer = new_il;
            slot_meta.expert_id = new_eid;
            slot_meta.latent_dim = latent_dim;
            slot_meta.inter_dim = inter_dim;
            slot_meta.w_up_blocks = w_up_blocks;
            slot_meta.w_down_bytes = w_down_bytes;
        }
        self.by_key.insert((new_il, new_eid), entry_idx);
        Ok(true)
    }

    pub fn replace_expert_slot_from_dax(
        &mut self,
        old_il: usize,
        old_eid: usize,
        new_il: usize,
        new_eid: usize,
        dax: &OptaneDaxDirectStore,
        pool: Option<&PinnedWorkerPool>,
    ) -> Result<bool, String> {
        let Some(view) = dax.get_expert_checked(new_il, new_eid)? else {
            return Ok(false);
        };
        let replaced = self.replace_expert_slot_from_raw(
            old_il,
            old_eid,
            new_il,
            new_eid,
            view.raw_w_up,
            view.raw_w_down,
            view.latent_dim,
            view.inter_dim,
            pool,
        )?;
        if replaced {
            dax.record_cold_read(
                1,
                view.raw_w_up.len().saturating_add(view.raw_w_down.len()),
            );
        }
        Ok(replaced)
    }
}

pub const OPTANE_DAX_MAX_READ_MB_PER_S: u32 = 11_000;

#[inline]
pub fn default_dax_throttle_config() -> DaxThrottleConfig {
    DaxThrottleConfig {
        max_read_mb_per_s: OPTANE_DAX_MAX_READ_MB_PER_S,
        ..DaxThrottleConfig::default()
    }
}

pub fn sparse_matmul_mxfp4_raw_wdown_into(
    raw_w_down: &[u8],
    out_dim: usize,
    inter_dim: usize,
    h: &[f32],
    out: &mut [f32],
) -> Result<(SparseWDownStats, usize), String> {
    sparse_matmul_mxfp4_raw_wdown_rows_into(raw_w_down, out_dim, inter_dim, h, 0, out_dim, out)
}

#[allow(clippy::too_many_arguments)]
pub fn sparse_matmul_mxfp4_raw_wdown_rows_into(
    raw_w_down: &[u8],
    out_dim: usize,
    inter_dim: usize,
    h: &[f32],
    row_start: usize,
    row_end: usize,
    out_slice: &mut [f32],
) -> Result<(SparseWDownStats, usize), String> {
    if out_dim == 0 || inter_dim == 0 || inter_dim % QK_MXFP4 != 0 {
        return Err(format!(
            "sparse_matmul_mxfp4_raw_wdown_rows_into invalid dims out_dim={out_dim} inter_dim={inter_dim}"
        ));
    }
    let slice_rows = validate_wdown_row_slice(out_dim, row_start, row_end)?;
    let nb_cols = inter_dim / QK_MXFP4;
    let row_bytes = nb_cols
        .checked_mul(BLOCK_MXFP4_BYTES)
        .ok_or_else(|| "sparse_matmul_mxfp4_raw_wdown_rows_into row_bytes overflow".to_string())?;
    let expected_raw = out_dim
        .checked_mul(row_bytes)
        .ok_or_else(|| "sparse_matmul_mxfp4_raw_wdown_rows_into raw len overflow".to_string())?;
    if raw_w_down.len() != expected_raw || h.len() != inter_dim || out_slice.len() != slice_rows {
        return Err(format!(
            "sparse_matmul_mxfp4_raw_wdown_rows_into dim mismatch: raw={} (exp {expected_raw}) h={} out={} (exp {slice_rows})",
            raw_w_down.len(),
            h.len(),
            out_slice.len()
        ));
    }
    let dense_col_bytes = col_major_mxfp4_bytes(out_dim, inter_dim)?;
    if slice_rows == 0 {
        return Ok((
            SparseWDownStats {
                total_cols: inter_dim,
                active_cols: 0,
                skipped_cols: inter_dim,
                bytes_read: 0,
                dense_bytes: dense_col_bytes,
            },
            0,
        ));
    }
    out_slice.fill(0.0);

    let col_nb = col_major_mxfp4_col_nibble_bytes(out_dim);
    let slice_col_nb = slice_col_nibble_bytes(col_nb, out_dim, row_start, row_end);
    let mut active_cols = 0usize;
    let mut active_bgs = 0usize;
    let mut bytes_read = 0usize;
    for bg in 0..nb_cols {
        let h_base = bg * QK_MXFP4;
        let mut n_act = 0usize;
        for c in 0..QK_MXFP4 {
            if h[h_base + c] != 0.0 {
                n_act += 1;
            }
        }
        if n_act > 0 {
            active_cols += n_act;
            active_bgs += 1;
            bytes_read += slice_rows + n_act * slice_col_nb;
        }
    }
    let raw_bytes_read = active_bgs * slice_rows * BLOCK_MXFP4_BYTES;
    if active_bgs == 0 {
        return Ok((
            SparseWDownStats {
                total_cols: inter_dim,
                active_cols: 0,
                skipped_cols: inter_dim,
                bytes_read: 0,
                dense_bytes: dense_col_bytes,
            },
            0,
        ));
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if ti_moe::isa::has_cascadelake_vnni() && slice_rows >= QK_MXFP4 {
        // SAFETY: has_cascadelake_vnni verifies AVX-512F/BW/DQ/VL and slice lengths were validated above.
        unsafe {
            avx512_col::accum_raw_wdown_rows_m1_avx512(
                raw_w_down, out_dim, inter_dim, h, row_start, row_end, out_slice,
            );
        }
        return Ok((
            SparseWDownStats {
                total_cols: inter_dim,
                active_cols,
                skipped_cols: inter_dim - active_cols,
                bytes_read,
                dense_bytes: dense_col_bytes,
            },
            raw_bytes_read,
        ));
    }

    for r in row_start..row_end {
        let r_slice = &raw_w_down[r * row_bytes..(r + 1) * row_bytes];
        let mut out_val = 0.0f32;
        for bg in 0..nb_cols {
            let h_base = bg * QK_MXFP4;
            let mut acc = 0.0f64;
            let mut any = false;
            let blk = &r_slice[bg * BLOCK_MXFP4_BYTES..(bg + 1) * BLOCK_MXFP4_BYTES];
            for c in 0..QK_MXFP4 {
                let v = h[h_base + c];
                if v != 0.0 {
                    any = true;
                    let byte = blk[1 + (c & 15)];
                    let nib = if c < 16 { byte & 0x0f } else { byte >> 4 };
                    acc += (v as f64) * (KVALUES_MXFP4_X2[nib as usize] as f64);
                }
            }
            if any {
                let d = e8m0_to_fp32_half(blk[0]) as f64;
                out_val = ((out_val as f64) + d * acc) as f32;
            }
        }
        out_slice[r - row_start] = out_val;
    }
    Ok((
        SparseWDownStats {
            total_cols: inter_dim,
            active_cols,
            skipped_cols: inter_dim - active_cols,
            bytes_read,
            dense_bytes: dense_col_bytes,
        },
        raw_bytes_read,
    ))
}

#[allow(clippy::too_many_arguments)]
pub fn sparse_matmul_mxfp4_raw_wdown_batch(
    raw_w_down: &[u8],
    out_dim: usize,
    inter_dim: usize,
    h_rows: &[f32],
    m: usize,
    out_rows: &mut [f32],
    out_stride: usize,
) -> Result<(SparseWDownStats, usize), String> {
    sparse_matmul_mxfp4_raw_wdown_rows_batch(
        raw_w_down, out_dim, inter_dim, h_rows, m, 0, out_dim, out_rows, out_stride,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn sparse_matmul_mxfp4_raw_wdown_rows_batch(
    raw_w_down: &[u8],
    out_dim: usize,
    inter_dim: usize,
    h_rows: &[f32],
    m: usize,
    row_start: usize,
    row_end: usize,
    out_rows: &mut [f32],
    out_stride: usize,
) -> Result<(SparseWDownStats, usize), String> {
    if m == 0 {
        return Ok((SparseWDownStats::default(), 0));
    }
    if out_dim == 0 || inter_dim == 0 || inter_dim % QK_MXFP4 != 0 {
        return Err(format!(
            "sparse_matmul_mxfp4_raw_wdown_rows_batch invalid dims out_dim={out_dim} inter_dim={inter_dim}"
        ));
    }
    let slice_rows = validate_wdown_row_slice(out_dim, row_start, row_end)?;
    let nb_cols = inter_dim / QK_MXFP4;
    let row_bytes = nb_cols
        .checked_mul(BLOCK_MXFP4_BYTES)
        .ok_or_else(|| "sparse_matmul_mxfp4_raw_wdown_rows_batch row_bytes overflow".to_string())?;
    let expected_raw = out_dim
        .checked_mul(row_bytes)
        .ok_or_else(|| "sparse_matmul_mxfp4_raw_wdown_rows_batch raw len overflow".to_string())?;
    if raw_w_down.len() != expected_raw
        || h_rows.len() < m * inter_dim
        || out_stride < slice_rows
        || (slice_rows > 0 && out_rows.len() < (m - 1) * out_stride + slice_rows)
    {
        return Err("sparse_matmul_mxfp4_raw_wdown_rows_batch dim mismatch".to_string());
    }
    if slice_rows == 0 {
        return Ok((SparseWDownStats::default(), 0));
    }
    if m == 1 {
        return sparse_matmul_mxfp4_raw_wdown_rows_into(
            raw_w_down,
            out_dim,
            inter_dim,
            &h_rows[..inter_dim],
            row_start,
            row_end,
            &mut out_rows[..slice_rows],
        );
    }
    for t in 0..m {
        out_rows[t * out_stride..t * out_stride + slice_rows].fill(0.0);
    }

    let col_nb = col_major_mxfp4_col_nibble_bytes(out_dim);
    let slice_col_nb = slice_col_nibble_bytes(col_nb, out_dim, row_start, row_end);
    let dense_col_bytes = col_major_mxfp4_bytes(out_dim, inter_dim)?;
    let mut agg = SparseWDownStats {
        total_cols: m * inter_dim,
        dense_bytes: m * dense_col_bytes,
        ..SparseWDownStats::default()
    };
    let mut active_bgs = 0usize;
    for bg in 0..nb_cols {
        let h_base = bg * QK_MXFP4;
        let mut bg_union_mask = 0u32;
        for t in 0..m {
            let ht = &h_rows[t * inter_dim + h_base..t * inter_dim + h_base + QK_MXFP4];
            for c in 0..QK_MXFP4 {
                if ht[c] != 0.0 {
                    bg_union_mask |= 1u32 << c;
                    agg.active_cols += 1;
                }
            }
        }
        if bg_union_mask != 0 {
            active_bgs += 1;
            agg.bytes_read +=
                slice_rows + (bg_union_mask.count_ones() as usize) * slice_col_nb;
        }
    }
    agg.skipped_cols = agg.total_cols.saturating_sub(agg.active_cols);
    let raw_bytes_read = active_bgs * slice_rows * BLOCK_MXFP4_BYTES;
    if active_bgs == 0 {
        return Ok((agg, 0));
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if ti_moe::isa::has_cascadelake_vnni() && slice_rows >= QK_MXFP4 {
        // SAFETY: has_cascadelake_vnni verifies AVX-512F/BW/DQ/VL and all slice lengths were validated above.
        unsafe {
            avx512_col::accum_raw_wdown_rows_batch_avx512(
                raw_w_down,
                out_dim,
                inter_dim,
                h_rows,
                m,
                row_start,
                row_end,
                out_rows,
                out_stride,
            );
        }
        return Ok((agg, raw_bytes_read));
    }

    for r in row_start..row_end {
        let r_slice = &raw_w_down[r * row_bytes..(r + 1) * row_bytes];
        let r_off = r - row_start;
        for bg in 0..nb_cols {
            let h_base = bg * QK_MXFP4;
            let blk = &r_slice[bg * BLOCK_MXFP4_BYTES..(bg + 1) * BLOCK_MXFP4_BYTES];
            let d = e8m0_to_fp32_half(blk[0]) as f64;
            for t in 0..m {
                let ht = &h_rows[t * inter_dim + h_base..t * inter_dim + h_base + QK_MXFP4];
                let mut acc = 0.0f64;
                let mut any = false;
                for c in 0..QK_MXFP4 {
                    let v = ht[c];
                    if v != 0.0 {
                        any = true;
                        let byte = blk[1 + (c & 15)];
                        let nib = if c < 16 { byte & 0x0f } else { byte >> 4 };
                        acc += (v as f64) * (KVALUES_MXFP4_X2[nib as usize] as f64);
                    }
                }
                if any {
                    let dst = &mut out_rows[t * out_stride + r_off];
                    *dst = ((*dst as f64) + d * acc) as f32;
                }
            }
        }
    }
    Ok((agg, raw_bytes_read))
}

#[derive(Clone, Copy, Debug)]
pub struct ColdDaxExpertView<'a> {
    pub latent_dim: usize,
    pub inter_dim: usize,
    pub raw_w_up: &'a [u8],
    pub raw_w_down: &'a [u8],
}

impl<'a> ColdDaxExpertView<'a> {
    #[inline]
    pub fn total_raw_bytes(&self) -> usize {
        self.raw_w_up.len().saturating_add(self.raw_w_down.len())
    }

    pub fn sparse_wdown_matvec_into(
        &self,
        h: &[f32],
        out: &mut [f32],
    ) -> Result<(SparseWDownStats, usize), String> {
        sparse_matmul_mxfp4_raw_wdown_into(self.raw_w_down, self.latent_dim, self.inter_dim, h, out)
    }

    pub fn sparse_wdown_matvec_rows_into(
        &self,
        h: &[f32],
        row_start: usize,
        row_end: usize,
        out_slice: &mut [f32],
    ) -> Result<(SparseWDownStats, usize), String> {
        sparse_matmul_mxfp4_raw_wdown_rows_into(
            self.raw_w_down,
            self.latent_dim,
            self.inter_dim,
            h,
            row_start,
            row_end,
            out_slice,
        )
    }

    pub fn sparse_wdown_matmul_into_batch(
        &self,
        h_rows: &[f32],
        m: usize,
        out_rows: &mut [f32],
        out_stride: usize,
    ) -> Result<(SparseWDownStats, usize), String> {
        sparse_matmul_mxfp4_raw_wdown_batch(
            self.raw_w_down,
            self.latent_dim,
            self.inter_dim,
            h_rows,
            m,
            out_rows,
            out_stride,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sparse_wdown_matmul_rows_into_batch(
        &self,
        h_rows: &[f32],
        m: usize,
        row_start: usize,
        row_end: usize,
        out_rows: &mut [f32],
        out_stride: usize,
    ) -> Result<(SparseWDownStats, usize), String> {
        sparse_matmul_mxfp4_raw_wdown_rows_batch(
            self.raw_w_down,
            self.latent_dim,
            self.inter_dim,
            h_rows,
            m,
            row_start,
            row_end,
            out_rows,
            out_stride,
        )
    }
}

#[derive(Clone, Debug)]
pub struct ColdDaxLayerInit {
    pub layer_idx: usize,
    pub n_expert: usize,
    pub latent_dim: usize,
    pub inter_dim: usize,
    pub all_up_raw: Vec<u8>,
    pub all_down_raw: Vec<u8>,
}

enum DaxBackingShard {
    #[cfg(not(miri))]
    Mmap(MmapFile),
    Owned(Vec<u8>),
}

impl DaxBackingShard {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            #[cfg(not(miri))]
            Self::Mmap(m) => m.as_bytes(),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ColdDaxLayerEntry {
    n_expert: usize,
    latent_dim: usize,
    inter_dim: usize,
    up_shard: usize,
    up_base_off: usize,
    up_expert_bytes: usize,
    dn_shard: usize,
    dn_base_off: usize,
    dn_expert_bytes: usize,
}

pub struct OptaneDaxDirectStore {
    shards: Vec<DaxBackingShard>,
    layers: Vec<Option<ColdDaxLayerEntry>>,
    mapped_bytes: usize,
    total_experts: usize,
    all_fsdax: bool,
    madv_random_advised: bool,
    throttle: DaxThermalThrottle,
    halted: AtomicBool,
    optane_hits_total: AtomicU64,
    optane_bytes_total: AtomicU64,
}

impl OptaneDaxDirectStore {
    fn validate_dax_cfg(dax_cfg: DaxThrottleConfig) -> Result<DaxThermalThrottle, String> {
        if dax_cfg.max_read_mb_per_s > OPTANE_DAX_MAX_READ_MB_PER_S {
            return Err(format!(
                "OptaneDaxDirectStore max_read_mb_per_s {} exceeds cap {OPTANE_DAX_MAX_READ_MB_PER_S} MB/s",
                dax_cfg.max_read_mb_per_s
            ));
        }
        DaxThermalThrottle::new(dax_cfg)
    }

    pub fn from_gguf(
        m: &GgufModel,
        cfg: &NemoChonkConfig,
        map: &NemoChonkTensorMap,
        dax_cfg: DaxThrottleConfig,
    ) -> Result<Self, String> {
        let throttle = Self::validate_dax_cfg(dax_cfg)?;
        let dl = cfg.moe_latent_size;
        if dl == 0 || dl % QK_MXFP4 != 0 || cfg.n_expert == 0 {
            return Err(format!(
                "OptaneDaxDirectStore invalid config moe_latent_size={dl} n_expert={}",
                cfg.n_expert
            ));
        }
        let n_blocks = cfg.block_count();
        let mut layers: Vec<Option<ColdDaxLayerEntry>> = vec![None; n_blocks];
        let mut shard_map: BTreeMap<usize, usize> = BTreeMap::new();
        let mut shards: Vec<DaxBackingShard> = Vec::new();
        let mut mapped_bytes = 0usize;
        let mut all_fsdax = true;
        let mut madv_random_advised = true;
        let mut total_experts = 0usize;

        let mut ensure_shard = |gguf_shard_idx: usize| -> Result<(usize, usize), String> {
            if let Some(&local_idx) = shard_map.get(&gguf_shard_idx) {
                return Ok((local_idx, shards[local_idx].as_bytes().len()));
            }
            let shard = m.shards.get(gguf_shard_idx).ok_or_else(|| {
                format!("OptaneDaxDirectStore invalid GGUF shard_idx {gguf_shard_idx}")
            })?;
            all_fsdax &= m.shard_is_dax(gguf_shard_idx);
            #[cfg(not(miri))]
            let backing = {
                let mmap = MmapFile::open(&shard.path).map_err(|e| {
                    format!(
                        "OptaneDaxDirectStore mmap {} failed: {e}",
                        shard.path.display()
                    )
                })?;
                // SAFETY: mmap.as_ptr()..+mmap.len() is a live read-only mapping owned by MmapFile.
                let advised = unsafe { numa_buf::advise_random(mmap.as_ptr(), mmap.len()) };
                madv_random_advised &= advised;
                mapped_bytes = mapped_bytes.saturating_add(mmap.len());
                DaxBackingShard::Mmap(mmap)
            };
            #[cfg(miri)]
            let backing = {
                let bytes = std::fs::read(&shard.path).map_err(|e| {
                    format!(
                        "OptaneDaxDirectStore read {} failed: {e}",
                        shard.path.display()
                    )
                })?;
                madv_random_advised = false;
                mapped_bytes = mapped_bytes.saturating_add(bytes.len());
                DaxBackingShard::Owned(bytes)
            };
            let shard_len = backing.as_bytes().len();
            let local_idx = shards.len();
            shards.push(backing);
            shard_map.insert(gguf_shard_idx, local_idx);
            Ok((local_idx, shard_len))
        };

        for layer_t in &map.layers {
            let NemoChonkFfnTensors::LatentMoE {
                ffn_up_exps,
                ffn_down_exps,
                ..
            } = &layer_t.ffn
            else {
                continue;
            };
            if ffn_up_exps.ty != GgmlType::MXFP4 || ffn_down_exps.ty != GgmlType::MXFP4 {
                return Err(format!(
                    "OptaneDaxDirectStore blk.{} requires MXFP4 routed experts, got up={:?} down={:?}",
                    layer_t.layer, ffn_up_exps.ty, ffn_down_exps.ty
                ));
            }
            if layer_t.layer >= n_blocks {
                return Err(format!(
                    "OptaneDaxDirectStore layer {} >= block_count {n_blocks}",
                    layer_t.layer
                ));
            }
            let fe = cfg
                .expert_feed_forward_length
                .get(layer_t.layer)
                .copied()
                .unwrap_or(0);
            if fe == 0 || fe % QK_MXFP4 != 0 {
                return Err(format!(
                    "OptaneDaxDirectStore blk.{} invalid expert_ff {fe}",
                    layer_t.layer
                ));
            }
            let up_expert_bytes = fe
                .checked_mul(dl / QK_MXFP4)
                .and_then(|v| v.checked_mul(BLOCK_MXFP4_BYTES))
                .ok_or_else(|| "OptaneDaxDirectStore up_expert_bytes overflow".to_string())?;
            let dn_expert_bytes = dl
                .checked_mul(fe / QK_MXFP4)
                .and_then(|v| v.checked_mul(BLOCK_MXFP4_BYTES))
                .ok_or_else(|| "OptaneDaxDirectStore dn_expert_bytes overflow".to_string())?;
            let need_up = cfg
                .n_expert
                .checked_mul(up_expert_bytes)
                .ok_or_else(|| "OptaneDaxDirectStore need_up overflow".to_string())?;
            let need_dn = cfg
                .n_expert
                .checked_mul(dn_expert_bytes)
                .ok_or_else(|| "OptaneDaxDirectStore need_dn overflow".to_string())?;

            let up_info = m.tensor_info(&ffn_up_exps.name).ok_or_else(|| {
                format!("OptaneDaxDirectStore missing GGUF tensor {}", ffn_up_exps.name)
            })?;
            let dn_info = m.tensor_info(&ffn_down_exps.name).ok_or_else(|| {
                format!(
                    "OptaneDaxDirectStore missing GGUF tensor {}",
                    ffn_down_exps.name
                )
            })?;
            if up_info.nbytes != need_up || dn_info.nbytes != need_dn {
                return Err(format!(
                    "OptaneDaxDirectStore blk.{} tensor bytes ({}, {}) != expected ({need_up}, {need_dn})",
                    layer_t.layer, up_info.nbytes, dn_info.nbytes
                ));
            }

            let (up_shard, up_shard_len) = ensure_shard(up_info.shard_idx)?;
            let (dn_shard, dn_shard_len) = ensure_shard(dn_info.shard_idx)?;
            let up_end = up_info
                .file_offset
                .checked_add(need_up)
                .ok_or_else(|| "OptaneDaxDirectStore up_end overflow".to_string())?;
            let dn_end = dn_info
                .file_offset
                .checked_add(need_dn)
                .ok_or_else(|| "OptaneDaxDirectStore dn_end overflow".to_string())?;
            if up_end > up_shard_len || dn_end > dn_shard_len {
                return Err(format!(
                    "OptaneDaxDirectStore blk.{} tensor slice exceeds mapped shard bounds",
                    layer_t.layer
                ));
            }
            layers[layer_t.layer] = Some(ColdDaxLayerEntry {
                n_expert: cfg.n_expert,
                latent_dim: dl,
                inter_dim: fe,
                up_shard,
                up_base_off: up_info.file_offset,
                up_expert_bytes,
                dn_shard,
                dn_base_off: dn_info.file_offset,
                dn_expert_bytes,
            });
            total_experts = total_experts.saturating_add(cfg.n_expert);
        }

        if shards.is_empty() {
            all_fsdax = false;
            madv_random_advised = false;
        }
        Ok(Self {
            shards,
            layers,
            mapped_bytes,
            total_experts,
            all_fsdax,
            madv_random_advised,
            throttle,
            halted: AtomicBool::new(false),
            optane_hits_total: AtomicU64::new(0),
            optane_bytes_total: AtomicU64::new(0),
        })
    }

    pub fn from_raw_layers(
        n_layers: usize,
        layer_inits: Vec<ColdDaxLayerInit>,
        dax_cfg: DaxThrottleConfig,
    ) -> Result<Self, String> {
        let throttle = Self::validate_dax_cfg(dax_cfg)?;
        let mut layers: Vec<Option<ColdDaxLayerEntry>> = vec![None; n_layers];
        let mut shards: Vec<DaxBackingShard> = Vec::with_capacity(layer_inits.len() * 2);
        let mut mapped_bytes = 0usize;
        let mut total_experts = 0usize;

        for init in layer_inits {
            if init.layer_idx >= n_layers {
                return Err(format!(
                    "OptaneDaxDirectStore layer_idx {} >= n_layers {n_layers}",
                    init.layer_idx
                ));
            }
            if init.n_expert == 0
                || init.latent_dim == 0
                || init.latent_dim % QK_MXFP4 != 0
                || init.inter_dim == 0
                || init.inter_dim % QK_MXFP4 != 0
            {
                return Err(format!(
                    "OptaneDaxDirectStore invalid dims layer={} ne={} dl={} fe={}",
                    init.layer_idx, init.n_expert, init.latent_dim, init.inter_dim
                ));
            }
            let up_expert_bytes = init
                .inter_dim
                .checked_mul(init.latent_dim / QK_MXFP4)
                .and_then(|v| v.checked_mul(BLOCK_MXFP4_BYTES))
                .ok_or_else(|| "OptaneDaxDirectStore up_expert_bytes overflow".to_string())?;
            let dn_expert_bytes = init
                .latent_dim
                .checked_mul(init.inter_dim / QK_MXFP4)
                .and_then(|v| v.checked_mul(BLOCK_MXFP4_BYTES))
                .ok_or_else(|| "OptaneDaxDirectStore dn_expert_bytes overflow".to_string())?;
            let need_up = init
                .n_expert
                .checked_mul(up_expert_bytes)
                .ok_or_else(|| "OptaneDaxDirectStore need_up overflow".to_string())?;
            let need_dn = init
                .n_expert
                .checked_mul(dn_expert_bytes)
                .ok_or_else(|| "OptaneDaxDirectStore need_dn overflow".to_string())?;
            if init.all_up_raw.len() != need_up || init.all_down_raw.len() != need_dn {
                return Err(format!(
                    "OptaneDaxDirectStore layer {} raw lens ({}, {}) != expected ({need_up}, {need_dn})",
                    init.layer_idx,
                    init.all_up_raw.len(),
                    init.all_down_raw.len()
                ));
            }
            let up_shard = shards.len();
            mapped_bytes = mapped_bytes.saturating_add(init.all_up_raw.len());
            shards.push(DaxBackingShard::Owned(init.all_up_raw));
            let dn_shard = shards.len();
            mapped_bytes = mapped_bytes.saturating_add(init.all_down_raw.len());
            shards.push(DaxBackingShard::Owned(init.all_down_raw));
            layers[init.layer_idx] = Some(ColdDaxLayerEntry {
                n_expert: init.n_expert,
                latent_dim: init.latent_dim,
                inter_dim: init.inter_dim,
                up_shard,
                up_base_off: 0,
                up_expert_bytes,
                dn_shard,
                dn_base_off: 0,
                dn_expert_bytes,
            });
            total_experts = total_experts.saturating_add(init.n_expert);
        }

        Ok(Self {
            shards,
            layers,
            mapped_bytes,
            total_experts,
            all_fsdax: false,
            madv_random_advised: false,
            throttle,
            halted: AtomicBool::new(false),
            optane_hits_total: AtomicU64::new(0),
            optane_bytes_total: AtomicU64::new(0),
        })
    }

    #[inline]
    pub fn is_fsdax(&self) -> bool {
        self.all_fsdax
    }

    #[inline]
    pub fn madv_random_advised(&self) -> bool {
        self.madv_random_advised
    }

    #[inline]
    pub fn mapped_bytes(&self) -> usize {
        self.mapped_bytes
    }

    #[inline]
    pub fn expert_count(&self) -> usize {
        self.total_experts
    }

    #[inline]
    pub fn zone_b_spill_bytes(&self) -> usize {
        0
    }

    #[inline]
    pub fn layer_dims(&self, layer: usize) -> Option<(usize, usize)> {
        self.layers
            .get(layer)
            .and_then(|o| o.as_ref())
            .map(|e| (e.latent_dim, e.inter_dim))
    }

    #[inline]
    pub fn dax_throttle(&self) -> &DaxThermalThrottle {
        &self.throttle
    }

    #[inline]
    pub fn is_thermal_halted(&self) -> bool {
        self.halted.load(Ordering::Acquire)
    }

    #[inline]
    pub fn decide_now(&self) -> DaxStepDecision {
        self.throttle.decide_now()
    }

    pub fn observe_epoch(
        &mut self,
        bytes_read: u64,
        elapsed_ms: u32,
        temp_c: i32,
        media_all_ok: bool,
    ) -> DaxStepDecision {
        let dec = self
            .throttle
            .observe_epoch(bytes_read, elapsed_ms, temp_c, media_all_ok);
        self.halted
            .store(dec.mode == DaxThrottleMode::ThermalHalt, Ordering::Release);
        dec
    }

    #[inline]
    pub fn record_cold_read(&self, hits: usize, bytes: usize) {
        if hits > 0 {
            self.optane_hits_total
                .fetch_add(hits as u64, Ordering::Relaxed);
        }
        if bytes > 0 {
            self.optane_bytes_total
                .fetch_add(bytes as u64, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn total_optane_hits(&self) -> u64 {
        self.optane_hits_total.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn total_optane_bytes_read(&self) -> u64 {
        self.optane_bytes_total.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn contains_expert(&self, layer: usize, expert_id: usize) -> bool {
        self.layers
            .get(layer)
            .and_then(|o| *o)
            .is_some_and(|e| expert_id < e.n_expert)
    }

    pub fn get_expert(&self, layer: usize, expert_id: usize) -> Option<ColdDaxExpertView<'_>> {
        let entry = self.layers.get(layer).and_then(|o| *o)?;
        if expert_id >= entry.n_expert {
            return None;
        }
        let up_off = entry.up_base_off + expert_id * entry.up_expert_bytes;
        let dn_off = entry.dn_base_off + expert_id * entry.dn_expert_bytes;
        let up_bytes = self.shards.get(entry.up_shard)?.as_bytes();
        let dn_bytes = self.shards.get(entry.dn_shard)?.as_bytes();
        Some(ColdDaxExpertView {
            latent_dim: entry.latent_dim,
            inter_dim: entry.inter_dim,
            raw_w_up: up_bytes.get(up_off..up_off + entry.up_expert_bytes)?,
            raw_w_down: dn_bytes.get(dn_off..dn_off + entry.dn_expert_bytes)?,
        })
    }

    pub fn get_expert_checked(
        &self,
        layer: usize,
        expert_id: usize,
    ) -> Result<Option<ColdDaxExpertView<'_>>, String> {
        if self.is_thermal_halted() {
            return Err(format!(
                "OptaneDaxDirectStore ThermalHalt active (temp={}C, media_ok={}): cold expert read refused for (layer={layer}, eid={expert_id})",
                self.throttle.last_temp_c(),
                self.throttle.media_all_ok()
            ));
        }
        Ok(self.get_expert(layer, expert_id))
    }

    #[inline]
    pub fn read_expert_raw_slices(&self, layer: usize, expert_id: usize) -> Option<(&[u8], &[u8])> {
        let view = self.get_expert(layer, expert_id)?;
        Some((view.raw_w_up, view.raw_w_down))
    }
}

pub const MOE_MID_SPARSE_MASK_ALIGN_BYTES: usize = 256;

#[inline]
pub fn moe_mid_sparse_alias_layout(
    n_slots: usize,
    fe: usize,
    buf_bytes: usize,
) -> Option<(usize, usize)> {
    if n_slots == 0 || fe == 0 || fe % QK_MXFP4 != 0 {
        return None;
    }
    let nb_cols = fe / QK_MXFP4;
    let f32_bytes = n_slots.checked_mul(fe)?.checked_mul(4)?;
    let mask_off = f32_bytes
        .checked_add(MOE_MID_SPARSE_MASK_ALIGN_BYTES - 1)?
        & !(MOE_MID_SPARSE_MASK_ALIGN_BYTES - 1);
    let mask_bytes = n_slots.checked_mul(nb_cols)?.checked_mul(4)?;
    let total = mask_off.checked_add(mask_bytes)?;
    if total <= buf_bytes {
        Some((mask_off, total))
    } else {
        None
    }
}

pub fn build_relu2_sparse_masks_f32(
    x_rows: &[f32],
    m: usize,
    k: usize,
    masks_out: &mut [u32],
    union_mask_out: &mut [u32],
    mut sum_sub_out: Option<&mut [f32]>,
) -> Result<(), String> {
    if k == 0 || k % QK8_0 != 0 {
        return Err(format!(
            "build_relu2_sparse_masks_f32 requires k > 0 and k % {QK8_0} == 0, got k={k}"
        ));
    }
    let nb = k / QK8_0;
    let need_x = m
        .checked_mul(k)
        .ok_or_else(|| "build_relu2_sparse_masks_f32 x overflow".to_string())?;
    let need_m = m
        .checked_mul(nb)
        .ok_or_else(|| "build_relu2_sparse_masks_f32 mask overflow".to_string())?;
    if x_rows.len() < need_x || masks_out.len() < need_m || union_mask_out.len() < nb {
        return Err(format!(
            "build_relu2_sparse_masks_f32 buffer too small: x={} (need {need_x}), masks={} (need {need_m}), union={} (need {nb})",
            x_rows.len(),
            masks_out.len(),
            union_mask_out.len()
        ));
    }
    if let Some(ref s) = sum_sub_out {
        if s.len() < need_m {
            return Err(format!(
                "build_relu2_sparse_masks_f32 sum_sub len {} < need {need_m}",
                s.len()
            ));
        }
    }
    for bg in 0..nb {
        let mut um = 0u32;
        for t in 0..m {
            let row = &x_rows[t * k + bg * QK8_0..t * k + (bg + 1) * QK8_0];
            let mut mask = 0u32;
            let mut sum = 0.0f32;
            for (c, &v) in row.iter().enumerate() {
                if v != 0.0 {
                    mask |= 1u32 << c;
                }
                sum += v;
            }
            masks_out[t * nb + bg] = mask;
            um |= mask;
            if let Some(ref mut s) = sum_sub_out {
                s[t * nb + bg] = sum;
            }
        }
        union_mask_out[bg] = um;
    }
    Ok(())
}

pub fn dequantize_col_major_mxfp4_to_f32(
    col_data: &[u8],
    out_dim: usize,
    inter_dim: usize,
    dst_row_major_f32: &mut [f32],
) -> Result<(), String> {
    let expected = col_major_mxfp4_bytes(out_dim, inter_dim)?;
    if col_data.len() != expected {
        return Err(format!(
            "dequantize_col_major_mxfp4_to_f32 col_data len {} != expected {expected}",
            col_data.len()
        ));
    }
    let expected_out = out_dim
        .checked_mul(inter_dim)
        .ok_or_else(|| "dequantize_col_major_mxfp4_to_f32 out len overflow".to_string())?;
    if dst_row_major_f32.len() != expected_out {
        return Err(format!(
            "dequantize_col_major_mxfp4_to_f32 dst len {} != expected {expected_out}",
            dst_row_major_f32.len()
        ));
    }
    let nb_cols = inter_dim / QK_MXFP4;
    let col_nb = col_major_mxfp4_col_nibble_bytes(out_dim);
    let group_bytes = out_dim + QK_MXFP4 * col_nb;
    let n_full_r32 = out_dim / QK_MXFP4;
    let rem_r = out_dim % QK_MXFP4;
    let full_rows = n_full_r32 * QK_MXFP4;

    for bg in 0..nb_cols {
        let g = &col_data[bg * group_bytes..(bg + 1) * group_bytes];
        let (scales, cols_data) = g.split_at(out_dim);
        let k_base = bg * QK_MXFP4;
        for c in 0..QK_MXFP4 {
            let col = &cols_data[c * col_nb..(c + 1) * col_nb];
            for r_blk in 0..n_full_r32 {
                let r_base = r_blk * QK_MXFP4;
                let off = r_blk * 16;
                for i in 0..16 {
                    let p = col[off + i];
                    let r0 = r_base + i;
                    let r1 = r_base + 16 + i;
                    let d0 = e8m0_to_fp32_half(scales[r0]);
                    let d1 = e8m0_to_fp32_half(scales[r1]);
                    dst_row_major_f32[r0 * inter_dim + k_base + c] =
                        d0 * (KVALUES_MXFP4_X2[(p & 0x0f) as usize] as f32);
                    dst_row_major_f32[r1 * inter_dim + k_base + c] =
                        d1 * (KVALUES_MXFP4_X2[(p >> 4) as usize] as f32);
                }
            }
            if rem_r > 0 {
                let n_pairs = rem_r.div_ceil(2);
                let tail_off = n_full_r32 * 16;
                for pair in 0..n_pairs {
                    let p = col[tail_off + pair];
                    let r0 = full_rows + pair * 2;
                    let d0 = e8m0_to_fp32_half(scales[r0]);
                    dst_row_major_f32[r0 * inter_dim + k_base + c] =
                        d0 * (KVALUES_MXFP4_X2[(p & 0x0f) as usize] as f32);
                    if r0 + 1 < out_dim {
                        let r1 = r0 + 1;
                        let d1 = e8m0_to_fp32_half(scales[r1]);
                        dst_row_major_f32[r1 * inter_dim + k_base + c] =
                            d1 * (KVALUES_MXFP4_X2[(p >> 4) as usize] as f32);
                    }
                }
            }
        }
    }
    Ok(())
}

#[inline]
pub fn col_major_q8_0_group_bytes(out_dim: usize) -> Result<usize, String> {
    if out_dim == 0 {
        return Err("col_major_q8_0 out_dim must be > 0".to_string());
    }
    out_dim
        .checked_mul(BLOCK_Q8_0_BYTES)
        .ok_or_else(|| "col_major_q8_0 group bytes overflow".to_string())
}

#[inline]
pub fn col_major_q8_0_bytes(out_dim: usize, in_dim: usize) -> Result<usize, String> {
    if out_dim == 0 || in_dim == 0 || in_dim % QK8_0 != 0 {
        return Err(format!(
            "invalid col_major_q8_0 dims out_dim={out_dim} in_dim={in_dim} (in_dim must be non-zero multiple of {QK8_0})"
        ));
    }
    let nb_cols = in_dim / QK8_0;
    let group_bytes = col_major_q8_0_group_bytes(out_dim)?;
    nb_cols
        .checked_mul(group_bytes)
        .ok_or_else(|| "col_major_q8_0 total byte overflow".to_string())
}

fn repack_q8_0_group_range(
    raw_row_major: &[u8],
    out_dim: usize,
    row_bytes: usize,
    group_bytes: usize,
    bg_start: usize,
    bg_end: usize,
    dst_slice: &mut [u8],
) {
    let scale_bytes = out_dim * 2;
    for bg in bg_start..bg_end {
        let loc_bg = bg - bg_start;
        let g = &mut dst_slice[loc_bg * group_bytes..(loc_bg + 1) * group_bytes];
        let (scales, cols_data) = g.split_at_mut(scale_bytes);
        let bg_off = bg * BLOCK_Q8_0_BYTES;
        for r in 0..out_dim {
            let src_off = r * row_bytes + bg_off;
            scales[r * 2] = raw_row_major[src_off];
            scales[r * 2 + 1] = raw_row_major[src_off + 1];
            let qs = &raw_row_major[src_off + 2..src_off + BLOCK_Q8_0_BYTES];
            for c in 0..QK8_0 {
                cols_data[c * out_dim + r] = qs[c];
            }
        }
    }
}

pub fn repack_q8_0_to_col_major_into(
    raw_row_major: &[u8],
    out_dim: usize,
    in_dim: usize,
    dst: &mut [u8],
) -> Result<(), String> {
    let expected = col_major_q8_0_bytes(out_dim, in_dim)?;
    if raw_row_major.len() != expected {
        return Err(format!(
            "repack_q8_0_to_col_major_into raw len {} != expected {expected}",
            raw_row_major.len()
        ));
    }
    if dst.len() != expected {
        return Err(format!(
            "repack_q8_0_to_col_major_into dst len {} != expected {expected}",
            dst.len()
        ));
    }
    let nb_cols = in_dim / QK8_0;
    let row_bytes = nb_cols * BLOCK_Q8_0_BYTES;
    let group_bytes = out_dim * BLOCK_Q8_0_BYTES;
    repack_q8_0_group_range(raw_row_major, out_dim, row_bytes, group_bytes, 0, nb_cols, dst);
    Ok(())
}

pub fn repack_q8_0_to_col_major_parallel(
    raw_row_major: &[u8],
    out_dim: usize,
    in_dim: usize,
    pool: Option<&PinnedWorkerPool>,
) -> Result<Vec<u8>, String> {
    let expected = col_major_q8_0_bytes(out_dim, in_dim)?;
    if raw_row_major.len() != expected {
        return Err(format!(
            "repack_q8_0_to_col_major_parallel raw len {} != expected {expected}",
            raw_row_major.len()
        ));
    }
    let mut dst = vec![0u8; expected];
    let nb_cols = in_dim / QK8_0;
    let row_bytes = nb_cols * BLOCK_Q8_0_BYTES;
    let group_bytes = out_dim * BLOCK_Q8_0_BYTES;
    if let Some(p) = pool.filter(|p| p.n_threads() > 1 && nb_cols >= 8) {
        let chunk_bg = (nb_cols / (p.n_threads() * 4)).clamp(1, 32);
        let n_tasks = nb_cols.div_ceil(chunk_bg);

        struct ParRepackQ8Ctx<'a> {
            raw: &'a [u8],
            out_dim: usize,
            nb_cols: usize,
            row_bytes: usize,
            group_bytes: usize,
            chunk_bg: usize,
            dst_ptr: ArenaSyncMutPtr<u8>,
        }

        fn worker(ctx: &ParRepackQ8Ctx<'_>, task_idx: usize) {
            let bg0 = task_idx * ctx.chunk_bg;
            let bg1 = (bg0 + ctx.chunk_bg).min(ctx.nb_cols);
            if bg0 >= bg1 {
                return;
            }
            let off = bg0 * ctx.group_bytes;
            let len = (bg1 - bg0) * ctx.group_bytes;
            // SAFETY: Unique task_idx partitions 0..nb_cols into strictly disjoint group byte ranges in dst.
            let slice = unsafe { core::slice::from_raw_parts_mut(ctx.dst_ptr.0.add(off), len) };
            repack_q8_0_group_range(
                ctx.raw,
                ctx.out_dim,
                ctx.row_bytes,
                ctx.group_bytes,
                bg0,
                bg1,
                slice,
            );
        }

        let ctx = ParRepackQ8Ctx {
            raw: raw_row_major,
            out_dim,
            nb_cols,
            row_bytes,
            group_bytes,
            chunk_bg,
            dst_ptr: ArenaSyncMutPtr(dst.as_mut_ptr()),
        };
        p.parallel_for(n_tasks, &ctx, worker);
        return Ok(dst);
    }
    repack_q8_0_to_col_major_into(raw_row_major, out_dim, in_dim, &mut dst)?;
    Ok(dst)
}

pub fn unrepack_col_major_q8_0_into(
    col_data: &[u8],
    out_dim: usize,
    in_dim: usize,
    dst_row_major: &mut [u8],
) -> Result<(), String> {
    let expected = col_major_q8_0_bytes(out_dim, in_dim)?;
    if col_data.len() != expected {
        return Err(format!(
            "unrepack_col_major_q8_0_into src len {} != expected {expected}",
            col_data.len()
        ));
    }
    if dst_row_major.len() != expected {
        return Err(format!(
            "unrepack_col_major_q8_0_into dst len {} != expected {expected}",
            dst_row_major.len()
        ));
    }
    let nb_cols = in_dim / QK8_0;
    let row_bytes = nb_cols * BLOCK_Q8_0_BYTES;
    let group_bytes = out_dim * BLOCK_Q8_0_BYTES;
    let scale_bytes = out_dim * 2;
    for bg in 0..nb_cols {
        let g = &col_data[bg * group_bytes..(bg + 1) * group_bytes];
        let (scales, cols_data) = g.split_at(scale_bytes);
        let bg_off = bg * BLOCK_Q8_0_BYTES;
        for r in 0..out_dim {
            let dst_off = r * row_bytes + bg_off;
            dst_row_major[dst_off] = scales[r * 2];
            dst_row_major[dst_off + 1] = scales[r * 2 + 1];
            for c in 0..QK8_0 {
                dst_row_major[dst_off + 2 + c] = cols_data[c * out_dim + r];
            }
        }
    }
    Ok(())
}

pub fn dequantize_col_major_q8_0_to_f32(
    col_data: &[u8],
    out_dim: usize,
    in_dim: usize,
    dst_row_major_f32: &mut [f32],
) -> Result<(), String> {
    let expected = col_major_q8_0_bytes(out_dim, in_dim)?;
    if col_data.len() != expected {
        return Err(format!(
            "dequantize_col_major_q8_0_to_f32 src len {} != expected {expected}",
            col_data.len()
        ));
    }
    let expected_out = out_dim
        .checked_mul(in_dim)
        .ok_or_else(|| "dequantize_col_major_q8_0_to_f32 out len overflow".to_string())?;
    if dst_row_major_f32.len() != expected_out {
        return Err(format!(
            "dequantize_col_major_q8_0_to_f32 dst len {} != expected {expected_out}",
            dst_row_major_f32.len()
        ));
    }
    let nb_cols = in_dim / QK8_0;
    let group_bytes = out_dim * BLOCK_Q8_0_BYTES;
    let scale_bytes = out_dim * 2;
    for bg in 0..nb_cols {
        let g = &col_data[bg * group_bytes..(bg + 1) * group_bytes];
        let (scales, cols_data) = g.split_at(scale_bytes);
        let k_base = bg * QK8_0;
        for r in 0..out_dim {
            let d = f16_to_f32(u16::from_le_bytes([scales[r * 2], scales[r * 2 + 1]]));
            let row_off = r * in_dim + k_base;
            for c in 0..QK8_0 {
                dst_row_major_f32[row_off + c] = d * (cols_data[c * out_dim + r] as i8 as f32);
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub struct ColMajorQ8_0View<'a> {
    pub out_dim: usize,
    pub in_dim: usize,
    pub group_bytes: usize,
    pub data: &'a [u8],
}

impl<'a> ColMajorQ8_0View<'a> {
    pub fn from_bytes(data: &'a [u8], out_dim: usize, in_dim: usize) -> Result<Self, String> {
        let expected = col_major_q8_0_bytes(out_dim, in_dim)?;
        if data.len() != expected {
            return Err(format!(
                "ColMajorQ8_0View len {} != expected {expected}",
                data.len()
            ));
        }
        let group_bytes = col_major_q8_0_group_bytes(out_dim)?;
        Ok(Self {
            out_dim,
            in_dim,
            group_bytes,
            data,
        })
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.data.len()
    }

    pub fn dequantize_to_f32(&self, dst_row_major: &mut [f32]) -> Result<(), String> {
        dequantize_col_major_q8_0_to_f32(self.data, self.out_dim, self.in_dim, dst_row_major)
    }

    pub fn sparse_matvec_into(&self, x: &[f32], out: &mut [f32]) -> Result<SparseWDownStats, String> {
        if x.len() != self.in_dim || out.len() != self.out_dim {
            return Err(format!(
                "ColMajorQ8_0View dim mismatch: x={} (exp {}) out={} (exp {})",
                x.len(),
                self.in_dim,
                out.len(),
                self.out_dim
            ));
        }
        out.fill(0.0);
        self.sparse_matmul_into_batch(x, 1, out)
    }

    pub fn sparse_matmul_into_batch(
        &self,
        x_rows: &[f32],
        m: usize,
        out_rows: &mut [f32],
    ) -> Result<SparseWDownStats, String> {
        if m == 0 {
            return Ok(SparseWDownStats::default());
        }
        let need_x = m
            .checked_mul(self.in_dim)
            .ok_or_else(|| "ColMajorQ8_0View x batch overflow".to_string())?;
        let need_y = m
            .checked_mul(self.out_dim)
            .ok_or_else(|| "ColMajorQ8_0View y batch overflow".to_string())?;
        if x_rows.len() < need_x || out_rows.len() < need_y {
            return Err("ColMajorQ8_0View batch buffer too small".to_string());
        }
        out_rows[..need_y].fill(0.0);
        let nb_cols = self.in_dim / QK8_0;
        let scale_bytes = self.out_dim * 2;
        let mut stats = SparseWDownStats {
            total_cols: m.saturating_mul(self.in_dim),
            dense_bytes: m.saturating_mul(self.data.len()),
            ..SparseWDownStats::default()
        };
        let mut grp_acc = vec![0.0f32; self.out_dim];
        for bg in 0..nb_cols {
            let g = &self.data[bg * self.group_bytes..(bg + 1) * self.group_bytes];
            let (scales, cols_data) = g.split_at(scale_bytes);
            let mut union_mask = 0u32;
            for t in 0..m {
                let xt = &x_rows[t * self.in_dim + bg * QK8_0..t * self.in_dim + (bg + 1) * QK8_0];
                let mut mask = 0u32;
                for (c, &v) in xt.iter().enumerate() {
                    if v != 0.0 {
                        mask |= 1u32 << c;
                    }
                }
                if mask == 0 {
                    continue;
                }
                union_mask |= mask;
                stats.active_cols += mask.count_ones() as usize;
                grp_acc.fill(0.0);
                let mut rem = mask;
                while rem != 0 {
                    let c = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    let xv = xt[c];
                    let col = &cols_data[c * self.out_dim..(c + 1) * self.out_dim];
                    for r in 0..self.out_dim {
                        grp_acc[r] = (col[r] as i8 as f32).mul_add(xv, grp_acc[r]);
                    }
                }
                let out_t = &mut out_rows[t * self.out_dim..(t + 1) * self.out_dim];
                for r in 0..self.out_dim {
                    let dw = f16_to_f32(u16::from_le_bytes([scales[r * 2], scales[r * 2 + 1]]));
                    out_t[r] = dw.mul_add(grp_acc[r], out_t[r]);
                }
            }
            if union_mask != 0 {
                stats.bytes_read +=
                    scale_bytes + (union_mask.count_ones() as usize) * self.out_dim;
            }
        }
        stats.skipped_cols = stats.total_cols.saturating_sub(stats.active_cols);
        Ok(stats)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColMajorQ8_0 {
    pub out_dim: usize,
    pub in_dim: usize,
    pub group_bytes: usize,
    pub data: Vec<u8>,
}

impl ColMajorQ8_0 {
    pub fn from_row_major(
        raw_row_major: &[u8],
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self, String> {
        let total = col_major_q8_0_bytes(out_dim, in_dim)?;
        let mut data = vec![0u8; total];
        repack_q8_0_to_col_major_into(raw_row_major, out_dim, in_dim, &mut data)?;
        let group_bytes = col_major_q8_0_group_bytes(out_dim)?;
        Ok(Self {
            out_dim,
            in_dim,
            group_bytes,
            data,
        })
    }

    pub fn from_bytes(data: Vec<u8>, out_dim: usize, in_dim: usize) -> Result<Self, String> {
        let expected = col_major_q8_0_bytes(out_dim, in_dim)?;
        if data.len() != expected {
            return Err(format!(
                "ColMajorQ8_0 len {} != expected {expected}",
                data.len()
            ));
        }
        let group_bytes = col_major_q8_0_group_bytes(out_dim)?;
        Ok(Self {
            out_dim,
            in_dim,
            group_bytes,
            data,
        })
    }

    pub fn unrepack_to_row_major(&self) -> Result<Vec<u8>, String> {
        let mut out = vec![0u8; self.data.len()];
        unrepack_col_major_q8_0_into(&self.data, self.out_dim, self.in_dim, &mut out)?;
        Ok(out)
    }

    #[inline]
    pub fn as_view(&self) -> ColMajorQ8_0View<'_> {
        ColMajorQ8_0View {
            out_dim: self.out_dim,
            in_dim: self.in_dim,
            group_bytes: self.group_bytes,
            data: &self.data,
        }
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.data.len()
    }

    pub fn dequantize_to_f32(&self, dst_row_major: &mut [f32]) -> Result<(), String> {
        self.as_view().dequantize_to_f32(dst_row_major)
    }

    pub fn sparse_matvec_into(&self, x: &[f32], out: &mut [f32]) -> Result<SparseWDownStats, String> {
        self.as_view().sparse_matvec_into(x, out)
    }

    pub fn sparse_matmul_into_batch(
        &self,
        x_rows: &[f32],
        m: usize,
        out_rows: &mut [f32],
    ) -> Result<SparseWDownStats, String> {
        self.as_view().sparse_matmul_into_batch(x_rows, m, out_rows)
    }
}

#[inline(always)]
fn q4_k_scale_min_from_u32(j: usize, sc0: u32, sc1: u32, sc2: u32) -> (u8, u8) {
    if j < 4 {
        let sh = j * 8;
        (((sc0 >> sh) & 63) as u8, ((sc1 >> sh) & 63) as u8)
    } else {
        let k = j - 4;
        let sh = k * 8;
        let b_lo = ((sc2 >> sh) & 0xff) as u8;
        let b_hi_d = ((sc0 >> sh) & 0xff) as u8;
        let b_hi_m = ((sc1 >> sh) & 0xff) as u8;
        (
            (b_lo & 0x0f) | ((b_hi_d >> 6) << 4),
            (b_lo >> 4) | ((b_hi_m >> 6) << 4),
        )
    }
}

#[inline(always)]
pub const fn col_major_q4_k_col_nibble_bytes(out_dim: usize) -> usize {
    col_major_mxfp4_col_nibble_bytes(out_dim)
}

#[inline]
pub fn col_major_q4_k_sb_bytes(out_dim: usize) -> Result<usize, String> {
    if out_dim == 0 {
        return Err("col_major_q4_k out_dim must be > 0".to_string());
    }
    let header = out_dim
        .checked_mul(16)
        .ok_or_else(|| "col_major_q4_k header overflow".to_string())?;
    let cols = QK_K
        .checked_mul(col_major_q4_k_col_nibble_bytes(out_dim))
        .ok_or_else(|| "col_major_q4_k cols overflow".to_string())?;
    header
        .checked_add(cols)
        .ok_or_else(|| "col_major_q4_k sb_bytes overflow".to_string())
}

#[inline]
pub fn col_major_q4_k_bytes(out_dim: usize, in_dim: usize) -> Result<usize, String> {
    if out_dim == 0 || in_dim == 0 || in_dim % QK_K != 0 {
        return Err(format!(
            "invalid col_major_q4_k dims out_dim={out_dim} in_dim={in_dim} (in_dim must be non-zero multiple of {QK_K})"
        ));
    }
    let nsb = in_dim / QK_K;
    let sb_bytes = col_major_q4_k_sb_bytes(out_dim)?;
    nsb.checked_mul(sb_bytes)
        .ok_or_else(|| "col_major_q4_k total byte overflow".to_string())
}

fn repack_q4_k_sb_range(
    raw_row_major: &[u8],
    out_dim: usize,
    row_bytes: usize,
    col_nb: usize,
    sb_bytes: usize,
    sb_start: usize,
    sb_end: usize,
    dst_slice: &mut [u8],
) {
    let hdr_bytes = out_dim * 16;
    let sc0_off = out_dim * 4;
    let sc1_off = out_dim * 8;
    let sc2_off = out_dim * 12;
    let n_full_r32 = out_dim / 32;
    let rem_r = out_dim % 32;
    let full_rows = n_full_r32 * 32;

    for sb in sb_start..sb_end {
        let loc_sb = sb - sb_start;
        let g = &mut dst_slice[loc_sb * sb_bytes..(loc_sb + 1) * sb_bytes];
        let (hdr, cols_data) = g.split_at_mut(hdr_bytes);
        let sb_off = sb * BLOCK_Q4_K_BYTES;

        for r in 0..out_dim {
            let src_off = r * row_bytes + sb_off;
            hdr[r * 4..r * 4 + 4].copy_from_slice(&raw_row_major[src_off..src_off + 4]);
            hdr[sc0_off + r * 4..sc0_off + r * 4 + 4]
                .copy_from_slice(&raw_row_major[src_off + 4..src_off + 8]);
            hdr[sc1_off + r * 4..sc1_off + r * 4 + 4]
                .copy_from_slice(&raw_row_major[src_off + 8..src_off + 12]);
            hdr[sc2_off + r * 4..sc2_off + r * 4 + 4]
                .copy_from_slice(&raw_row_major[src_off + 12..src_off + 16]);
        }

        for r_blk in 0..n_full_r32 {
            let r_base = r_blk * 32;
            let chunk_off = r_blk * 16;
            for i in 0..16 {
                let q0 = &raw_row_major
                    [(r_base + i) * row_bytes + sb_off + 16..(r_base + i) * row_bytes + sb_off + 144];
                let q1 = &raw_row_major[(r_base + 16 + i) * row_bytes + sb_off + 16
                    ..(r_base + 16 + i) * row_bytes + sb_off + 144];
                for pair in 0..4 {
                    let q_base = pair * 32;
                    let c_lo_base = pair * 64;
                    let c_hi_base = c_lo_base + 32;
                    for l in 0..32 {
                        let b0 = q0[q_base + l];
                        let b1 = q1[q_base + l];
                        cols_data[(c_lo_base + l) * col_nb + chunk_off + i] =
                            (b0 & 0x0f) | ((b1 & 0x0f) << 4);
                        cols_data[(c_hi_base + l) * col_nb + chunk_off + i] =
                            (b0 >> 4) | (b1 & 0xf0);
                    }
                }
            }
        }
        if rem_r > 0 {
            let n_pairs = rem_r.div_ceil(2);
            let tail_off = n_full_r32 * 16;
            for pair_r in 0..n_pairs {
                let r0 = full_rows + pair_r * 2;
                let q0 = &raw_row_major[r0 * row_bytes + sb_off + 16..r0 * row_bytes + sb_off + 144];
                if r0 + 1 < out_dim {
                    let q1 = &raw_row_major
                        [(r0 + 1) * row_bytes + sb_off + 16..(r0 + 1) * row_bytes + sb_off + 144];
                    for pair in 0..4 {
                        let q_base = pair * 32;
                        let c_lo_base = pair * 64;
                        let c_hi_base = c_lo_base + 32;
                        for l in 0..32 {
                            let b0 = q0[q_base + l];
                            let b1 = q1[q_base + l];
                            cols_data[(c_lo_base + l) * col_nb + tail_off + pair_r] =
                                (b0 & 0x0f) | ((b1 & 0x0f) << 4);
                            cols_data[(c_hi_base + l) * col_nb + tail_off + pair_r] =
                                (b0 >> 4) | (b1 & 0xf0);
                        }
                    }
                } else {
                    for pair in 0..4 {
                        let q_base = pair * 32;
                        let c_lo_base = pair * 64;
                        let c_hi_base = c_lo_base + 32;
                        for l in 0..32 {
                            let b0 = q0[q_base + l];
                            cols_data[(c_lo_base + l) * col_nb + tail_off + pair_r] = b0 & 0x0f;
                            cols_data[(c_hi_base + l) * col_nb + tail_off + pair_r] = b0 >> 4;
                        }
                    }
                }
            }
        }
    }
}

pub fn repack_q4_k_to_col_major_into(
    raw_row_major: &[u8],
    out_dim: usize,
    in_dim: usize,
    dst: &mut [u8],
) -> Result<(), String> {
    let expected_dst = col_major_q4_k_bytes(out_dim, in_dim)?;
    let nsb = in_dim / QK_K;
    let row_bytes = nsb
        .checked_mul(BLOCK_Q4_K_BYTES)
        .ok_or_else(|| "repack_q4_k_to_col_major_into row_bytes overflow".to_string())?;
    let expected_raw = out_dim
        .checked_mul(row_bytes)
        .ok_or_else(|| "repack_q4_k_to_col_major_into raw len overflow".to_string())?;
    if raw_row_major.len() != expected_raw {
        return Err(format!(
            "repack_q4_k_to_col_major_into raw len {} != expected {expected_raw}",
            raw_row_major.len()
        ));
    }
    if dst.len() != expected_dst {
        return Err(format!(
            "repack_q4_k_to_col_major_into dst len {} != expected {expected_dst}",
            dst.len()
        ));
    }
    let col_nb = col_major_q4_k_col_nibble_bytes(out_dim);
    let sb_bytes = col_major_q4_k_sb_bytes(out_dim)?;
    repack_q4_k_sb_range(
        raw_row_major,
        out_dim,
        row_bytes,
        col_nb,
        sb_bytes,
        0,
        nsb,
        dst,
    );
    Ok(())
}

pub fn repack_q4_k_to_col_major_parallel(
    raw_row_major: &[u8],
    out_dim: usize,
    in_dim: usize,
    pool: Option<&PinnedWorkerPool>,
) -> Result<Vec<u8>, String> {
    let expected_dst = col_major_q4_k_bytes(out_dim, in_dim)?;
    let nsb = in_dim / QK_K;
    let row_bytes = nsb
        .checked_mul(BLOCK_Q4_K_BYTES)
        .ok_or_else(|| "repack_q4_k_to_col_major_parallel row_bytes overflow".to_string())?;
    let expected_raw = out_dim
        .checked_mul(row_bytes)
        .ok_or_else(|| "repack_q4_k_to_col_major_parallel raw len overflow".to_string())?;
    if raw_row_major.len() != expected_raw {
        return Err(format!(
            "repack_q4_k_to_col_major_parallel raw len {} != expected {expected_raw}",
            raw_row_major.len()
        ));
    }
    let mut dst = vec![0u8; expected_dst];
    let col_nb = col_major_q4_k_col_nibble_bytes(out_dim);
    let sb_bytes = col_major_q4_k_sb_bytes(out_dim)?;
    if let Some(p) = pool.filter(|p| p.n_threads() > 1 && nsb >= 4) {
        let chunk_sb = (nsb / (p.n_threads() * 2)).clamp(1, 8);
        let n_tasks = nsb.div_ceil(chunk_sb);

        struct ParRepackQ4kCtx<'a> {
            raw: &'a [u8],
            out_dim: usize,
            nsb: usize,
            row_bytes: usize,
            col_nb: usize,
            sb_bytes: usize,
            chunk_sb: usize,
            dst_ptr: ArenaSyncMutPtr<u8>,
        }

        fn worker(ctx: &ParRepackQ4kCtx<'_>, task_idx: usize) {
            let sb0 = task_idx * ctx.chunk_sb;
            let sb1 = (sb0 + ctx.chunk_sb).min(ctx.nsb);
            if sb0 >= sb1 {
                return;
            }
            let off = sb0 * ctx.sb_bytes;
            let len = (sb1 - sb0) * ctx.sb_bytes;
            // SAFETY: Unique task_idx partitions 0..nsb into strictly disjoint super-block byte ranges in dst.
            let slice = unsafe { core::slice::from_raw_parts_mut(ctx.dst_ptr.0.add(off), len) };
            repack_q4_k_sb_range(
                ctx.raw,
                ctx.out_dim,
                ctx.row_bytes,
                ctx.col_nb,
                ctx.sb_bytes,
                sb0,
                sb1,
                slice,
            );
        }

        let ctx = ParRepackQ4kCtx {
            raw: raw_row_major,
            out_dim,
            nsb,
            row_bytes,
            col_nb,
            sb_bytes,
            chunk_sb,
            dst_ptr: ArenaSyncMutPtr(dst.as_mut_ptr()),
        };
        p.parallel_for(n_tasks, &ctx, worker);
        return Ok(dst);
    }
    repack_q4_k_to_col_major_into(raw_row_major, out_dim, in_dim, &mut dst)?;
    Ok(dst)
}

pub fn unrepack_col_major_q4_k_into(
    col_data: &[u8],
    out_dim: usize,
    in_dim: usize,
    dst_row_major: &mut [u8],
) -> Result<(), String> {
    let expected_src = col_major_q4_k_bytes(out_dim, in_dim)?;
    let nsb = in_dim / QK_K;
    let row_bytes = nsb
        .checked_mul(BLOCK_Q4_K_BYTES)
        .ok_or_else(|| "unrepack_col_major_q4_k_into row_bytes overflow".to_string())?;
    let expected_dst = out_dim
        .checked_mul(row_bytes)
        .ok_or_else(|| "unrepack_col_major_q4_k_into dst len overflow".to_string())?;
    if col_data.len() != expected_src {
        return Err(format!(
            "unrepack_col_major_q4_k_into src len {} != expected {expected_src}",
            col_data.len()
        ));
    }
    if dst_row_major.len() != expected_dst {
        return Err(format!(
            "unrepack_col_major_q4_k_into dst len {} != expected {expected_dst}",
            dst_row_major.len()
        ));
    }
    let col_nb = col_major_q4_k_col_nibble_bytes(out_dim);
    let sb_bytes = col_major_q4_k_sb_bytes(out_dim)?;
    let hdr_bytes = out_dim * 16;
    let sc0_off = out_dim * 4;
    let sc1_off = out_dim * 8;
    let sc2_off = out_dim * 12;
    let n_full_r32 = out_dim / 32;
    let rem_r = out_dim % 32;
    let full_rows = n_full_r32 * 32;

    for sb in 0..nsb {
        let g = &col_data[sb * sb_bytes..(sb + 1) * sb_bytes];
        let (hdr, cols_data) = g.split_at(hdr_bytes);
        let sb_off = sb * BLOCK_Q4_K_BYTES;

        for r in 0..out_dim {
            let dst_off = r * row_bytes + sb_off;
            dst_row_major[dst_off..dst_off + 4].copy_from_slice(&hdr[r * 4..r * 4 + 4]);
            dst_row_major[dst_off + 4..dst_off + 8]
                .copy_from_slice(&hdr[sc0_off + r * 4..sc0_off + r * 4 + 4]);
            dst_row_major[dst_off + 8..dst_off + 12]
                .copy_from_slice(&hdr[sc1_off + r * 4..sc1_off + r * 4 + 4]);
            dst_row_major[dst_off + 12..dst_off + 16]
                .copy_from_slice(&hdr[sc2_off + r * 4..sc2_off + r * 4 + 4]);
        }

        for r_blk in 0..n_full_r32 {
            let r_base = r_blk * 32;
            let chunk_off = r_blk * 16;
            for i in 0..16 {
                let dst0 = (r_base + i) * row_bytes + sb_off + 16;
                let dst1 = (r_base + 16 + i) * row_bytes + sb_off + 16;
                for pair in 0..4 {
                    let q_base = pair * 32;
                    let c_lo_base = pair * 64;
                    let c_hi_base = c_lo_base + 32;
                    for l in 0..32 {
                        let lp = cols_data[(c_lo_base + l) * col_nb + chunk_off + i];
                        let hp = cols_data[(c_hi_base + l) * col_nb + chunk_off + i];
                        dst_row_major[dst0 + q_base + l] = (lp & 0x0f) | ((hp & 0x0f) << 4);
                        dst_row_major[dst1 + q_base + l] = (lp >> 4) | (hp & 0xf0);
                    }
                }
            }
        }
        if rem_r > 0 {
            let n_pairs = rem_r.div_ceil(2);
            let tail_off = n_full_r32 * 16;
            for pair_r in 0..n_pairs {
                let r0 = full_rows + pair_r * 2;
                let dst0 = r0 * row_bytes + sb_off + 16;
                let has1 = r0 + 1 < out_dim;
                let dst1 = if has1 {
                    (r0 + 1) * row_bytes + sb_off + 16
                } else {
                    0
                };
                for pair in 0..4 {
                    let q_base = pair * 32;
                    let c_lo_base = pair * 64;
                    let c_hi_base = c_lo_base + 32;
                    for l in 0..32 {
                        let lp = cols_data[(c_lo_base + l) * col_nb + tail_off + pair_r];
                        let hp = cols_data[(c_hi_base + l) * col_nb + tail_off + pair_r];
                        dst_row_major[dst0 + q_base + l] = (lp & 0x0f) | ((hp & 0x0f) << 4);
                        if has1 {
                            dst_row_major[dst1 + q_base + l] = (lp >> 4) | (hp & 0xf0);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

pub fn dequantize_col_major_q4_k_to_f32(
    col_data: &[u8],
    out_dim: usize,
    in_dim: usize,
    dst_row_major_f32: &mut [f32],
) -> Result<(), String> {
    let expected_src = col_major_q4_k_bytes(out_dim, in_dim)?;
    if col_data.len() != expected_src {
        return Err(format!(
            "dequantize_col_major_q4_k_to_f32 src len {} != expected {expected_src}",
            col_data.len()
        ));
    }
    let expected_out = out_dim
        .checked_mul(in_dim)
        .ok_or_else(|| "dequantize_col_major_q4_k_to_f32 out len overflow".to_string())?;
    if dst_row_major_f32.len() != expected_out {
        return Err(format!(
            "dequantize_col_major_q4_k_to_f32 dst len {} != expected {expected_out}",
            dst_row_major_f32.len()
        ));
    }
    let nsb = in_dim / QK_K;
    let col_nb = col_major_q4_k_col_nibble_bytes(out_dim);
    let sb_bytes = col_major_q4_k_sb_bytes(out_dim)?;
    let hdr_bytes = out_dim * 16;
    let sc0_off = out_dim * 4;
    let sc1_off = out_dim * 8;
    let sc2_off = out_dim * 12;
    let n_full_r32 = out_dim / 32;
    let full_rows = n_full_r32 * 32;

    for sb in 0..nsb {
        let g = &col_data[sb * sb_bytes..(sb + 1) * sb_bytes];
        let (hdr, cols_data) = g.split_at(hdr_bytes);
        let k_base = sb * QK_K;
        for r in 0..out_dim {
            let d = f16_to_f32(u16::from_le_bytes([hdr[r * 4], hdr[r * 4 + 1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([hdr[r * 4 + 2], hdr[r * 4 + 3]]));
            let sc0 = u32::from_le_bytes([
                hdr[sc0_off + r * 4],
                hdr[sc0_off + r * 4 + 1],
                hdr[sc0_off + r * 4 + 2],
                hdr[sc0_off + r * 4 + 3],
            ]);
            let sc1 = u32::from_le_bytes([
                hdr[sc1_off + r * 4],
                hdr[sc1_off + r * 4 + 1],
                hdr[sc1_off + r * 4 + 2],
                hdr[sc1_off + r * 4 + 3],
            ]);
            let sc2 = u32::from_le_bytes([
                hdr[sc2_off + r * 4],
                hdr[sc2_off + r * 4 + 1],
                hdr[sc2_off + r * 4 + 2],
                hdr[sc2_off + r * 4 + 3],
            ]);
            let (byte_off, is_hi) = if r < full_rows {
                let r_blk = r / 32;
                let r_in = r % 32;
                (r_blk * 16 + (r_in & 15), r_in >= 16)
            } else {
                let rem_i = r - full_rows;
                (n_full_r32 * 16 + (rem_i / 2), (rem_i & 1) != 0)
            };
            let row_off = r * in_dim + k_base;
            for j in 0..8 {
                let (sc_j, mn_j) = q4_k_scale_min_from_u32(j, sc0, sc1, sc2);
                let dl = d * (sc_j as f32);
                let ml = dmin * (mn_j as f32);
                for l in 0..32 {
                    let c = j * 32 + l;
                    let p = cols_data[c * col_nb + byte_off];
                    let q = if is_hi { p >> 4 } else { p & 0x0f };
                    dst_row_major_f32[row_off + c] = dl.mul_add(q as f32, -ml);
                }
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
#[allow(non_camel_case_types)]
pub struct ColMajorQ4_KView<'a> {
    pub out_dim: usize,
    pub in_dim: usize,
    pub col_nibble_bytes: usize,
    pub sb_bytes: usize,
    pub data: &'a [u8],
}

impl<'a> ColMajorQ4_KView<'a> {
    pub fn from_bytes(data: &'a [u8], out_dim: usize, in_dim: usize) -> Result<Self, String> {
        let expected = col_major_q4_k_bytes(out_dim, in_dim)?;
        if data.len() != expected {
            return Err(format!(
                "ColMajorQ4_KView len {} != expected {expected}",
                data.len()
            ));
        }
        let col_nibble_bytes = col_major_q4_k_col_nibble_bytes(out_dim);
        let sb_bytes = col_major_q4_k_sb_bytes(out_dim)?;
        Ok(Self {
            out_dim,
            in_dim,
            col_nibble_bytes,
            sb_bytes,
            data,
        })
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.data.len()
    }

    pub fn dequantize_to_f32(&self, dst_row_major: &mut [f32]) -> Result<(), String> {
        dequantize_col_major_q4_k_to_f32(self.data, self.out_dim, self.in_dim, dst_row_major)
    }

    pub fn sparse_matvec_into(&self, x: &[f32], out: &mut [f32]) -> Result<SparseWDownStats, String> {
        if x.len() != self.in_dim || out.len() != self.out_dim {
            return Err(format!(
                "ColMajorQ4_KView dim mismatch: x={} (exp {}) out={} (exp {})",
                x.len(),
                self.in_dim,
                out.len(),
                self.out_dim
            ));
        }
        out.fill(0.0);
        self.sparse_matmul_into_batch(x, 1, out)
    }

    pub fn sparse_matmul_into_batch(
        &self,
        x_rows: &[f32],
        m: usize,
        out_rows: &mut [f32],
    ) -> Result<SparseWDownStats, String> {
        if m == 0 {
            return Ok(SparseWDownStats::default());
        }
        let need_x = m
            .checked_mul(self.in_dim)
            .ok_or_else(|| "ColMajorQ4_KView x batch overflow".to_string())?;
        let need_y = m
            .checked_mul(self.out_dim)
            .ok_or_else(|| "ColMajorQ4_KView y batch overflow".to_string())?;
        if x_rows.len() < need_x || out_rows.len() < need_y {
            return Err("ColMajorQ4_KView batch buffer too small".to_string());
        }
        out_rows[..need_y].fill(0.0);
        let nsb = self.in_dim / QK_K;
        let hdr_bytes = self.out_dim * 16;
        let sc0_off = self.out_dim * 4;
        let sc1_off = self.out_dim * 8;
        let sc2_off = self.out_dim * 12;
        let n_full_r32 = self.out_dim / 32;
        let rem_r = self.out_dim % 32;
        let full_rows = n_full_r32 * 32;
        let mut stats = SparseWDownStats {
            total_cols: m.saturating_mul(self.in_dim),
            dense_bytes: m.saturating_mul(self.data.len()),
            ..SparseWDownStats::default()
        };
        let mut grp_q = vec![0.0f32; self.out_dim];

        for sb in 0..nsb {
            let g = &self.data[sb * self.sb_bytes..(sb + 1) * self.sb_bytes];
            let (hdr, cols_data) = g.split_at(hdr_bytes);
            let mut sb_union_cols = 0usize;
            for j in 0..8 {
                let c_base = j * 32;
                let k_sub = sb * QK_K + c_base;
                let mut sub_union_mask = 0u32;
                for t in 0..m {
                    let xt = &x_rows[t * self.in_dim + k_sub..t * self.in_dim + k_sub + 32];
                    let mut mask = 0u32;
                    let mut sum_y = 0.0f32;
                    for (l, &v) in xt.iter().enumerate() {
                        if v != 0.0 {
                            mask |= 1u32 << l;
                        }
                        sum_y += v;
                    }
                    if mask == 0 {
                        continue;
                    }
                    sub_union_mask |= mask;
                    stats.active_cols += mask.count_ones() as usize;
                    grp_q.fill(0.0);
                    let mut rem = mask;
                    while rem != 0 {
                        let l = rem.trailing_zeros() as usize;
                        rem &= rem - 1;
                        let xv = xt[l];
                        let col = &cols_data
                            [(c_base + l) * self.col_nibble_bytes..(c_base + l + 1) * self.col_nibble_bytes];
                        for r_blk in 0..n_full_r32 {
                            let r_base = r_blk * 32;
                            let off = r_blk * 16;
                            for i in 0..16 {
                                let p = col[off + i];
                                grp_q[r_base + i] = ((p & 0x0f) as f32).mul_add(xv, grp_q[r_base + i]);
                                grp_q[r_base + 16 + i] =
                                    ((p >> 4) as f32).mul_add(xv, grp_q[r_base + 16 + i]);
                            }
                        }
                        if rem_r > 0 {
                            let n_pairs = rem_r.div_ceil(2);
                            let tail_off = n_full_r32 * 16;
                            for pair_r in 0..n_pairs {
                                let p = col[tail_off + pair_r];
                                let r0 = full_rows + pair_r * 2;
                                grp_q[r0] = ((p & 0x0f) as f32).mul_add(xv, grp_q[r0]);
                                if r0 + 1 < self.out_dim {
                                    grp_q[r0 + 1] = ((p >> 4) as f32).mul_add(xv, grp_q[r0 + 1]);
                                }
                            }
                        }
                    }
                    let out_t = &mut out_rows[t * self.out_dim..(t + 1) * self.out_dim];
                    for r in 0..self.out_dim {
                        let d = f16_to_f32(u16::from_le_bytes([hdr[r * 4], hdr[r * 4 + 1]]));
                        let dmin =
                            f16_to_f32(u16::from_le_bytes([hdr[r * 4 + 2], hdr[r * 4 + 3]]));
                        let sc0 = u32::from_le_bytes([
                            hdr[sc0_off + r * 4],
                            hdr[sc0_off + r * 4 + 1],
                            hdr[sc0_off + r * 4 + 2],
                            hdr[sc0_off + r * 4 + 3],
                        ]);
                        let sc1 = u32::from_le_bytes([
                            hdr[sc1_off + r * 4],
                            hdr[sc1_off + r * 4 + 1],
                            hdr[sc1_off + r * 4 + 2],
                            hdr[sc1_off + r * 4 + 3],
                        ]);
                        let sc2 = u32::from_le_bytes([
                            hdr[sc2_off + r * 4],
                            hdr[sc2_off + r * 4 + 1],
                            hdr[sc2_off + r * 4 + 2],
                            hdr[sc2_off + r * 4 + 3],
                        ]);
                        let (sc_j, mn_j) = q4_k_scale_min_from_u32(j, sc0, sc1, sc2);
                        let dl = d * (sc_j as f32);
                        let ml = dmin * (mn_j as f32);
                        let cur = (-ml).mul_add(sum_y, out_t[r]);
                        out_t[r] = dl.mul_add(grp_q[r], cur);
                    }
                }
                sb_union_cols += sub_union_mask.count_ones() as usize;
            }
            if sb_union_cols > 0 {
                stats.bytes_read += hdr_bytes + sb_union_cols * self.col_nibble_bytes;
            }
        }
        stats.skipped_cols = stats.total_cols.saturating_sub(stats.active_cols);
        Ok(stats)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub struct ColMajorQ4_K {
    pub out_dim: usize,
    pub in_dim: usize,
    pub col_nibble_bytes: usize,
    pub sb_bytes: usize,
    pub data: Vec<u8>,
}

impl ColMajorQ4_K {
    pub fn from_row_major(
        raw_row_major: &[u8],
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self, String> {
        let total = col_major_q4_k_bytes(out_dim, in_dim)?;
        let mut data = vec![0u8; total];
        repack_q4_k_to_col_major_into(raw_row_major, out_dim, in_dim, &mut data)?;
        let col_nibble_bytes = col_major_q4_k_col_nibble_bytes(out_dim);
        let sb_bytes = col_major_q4_k_sb_bytes(out_dim)?;
        Ok(Self {
            out_dim,
            in_dim,
            col_nibble_bytes,
            sb_bytes,
            data,
        })
    }

    pub fn from_bytes(data: Vec<u8>, out_dim: usize, in_dim: usize) -> Result<Self, String> {
        let expected = col_major_q4_k_bytes(out_dim, in_dim)?;
        if data.len() != expected {
            return Err(format!(
                "ColMajorQ4_K len {} != expected {expected}",
                data.len()
            ));
        }
        let col_nibble_bytes = col_major_q4_k_col_nibble_bytes(out_dim);
        let sb_bytes = col_major_q4_k_sb_bytes(out_dim)?;
        Ok(Self {
            out_dim,
            in_dim,
            col_nibble_bytes,
            sb_bytes,
            data,
        })
    }

    pub fn unrepack_to_row_major(&self) -> Result<Vec<u8>, String> {
        let total = self
            .out_dim
            .checked_mul(self.in_dim / QK_K)
            .and_then(|v| v.checked_mul(BLOCK_Q4_K_BYTES))
            .ok_or_else(|| "ColMajorQ4_K unrepack overflow".to_string())?;
        let mut out = vec![0u8; total];
        unrepack_col_major_q4_k_into(&self.data, self.out_dim, self.in_dim, &mut out)?;
        Ok(out)
    }

    #[inline]
    pub fn as_view(&self) -> ColMajorQ4_KView<'_> {
        ColMajorQ4_KView {
            out_dim: self.out_dim,
            in_dim: self.in_dim,
            col_nibble_bytes: self.col_nibble_bytes,
            sb_bytes: self.sb_bytes,
            data: &self.data,
        }
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.data.len()
    }

    pub fn dequantize_to_f32(&self, dst_row_major: &mut [f32]) -> Result<(), String> {
        self.as_view().dequantize_to_f32(dst_row_major)
    }

    pub fn sparse_matvec_into(&self, x: &[f32], out: &mut [f32]) -> Result<SparseWDownStats, String> {
        self.as_view().sparse_matvec_into(x, out)
    }

    pub fn sparse_matmul_into_batch(
        &self,
        x_rows: &[f32],
        m: usize,
        out_rows: &mut [f32],
    ) -> Result<SparseWDownStats, String> {
        self.as_view().sparse_matmul_into_batch(x_rows, m, out_rows)
    }
}

#[inline]
pub fn col_major_bf16_bytes(out_dim: usize, in_dim: usize) -> Result<usize, String> {
    if out_dim == 0 || in_dim == 0 {
        return Err(format!(
            "invalid col_major_bf16 dims out_dim={out_dim} in_dim={in_dim}"
        ));
    }
    out_dim
        .checked_mul(in_dim)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| "col_major_bf16 total byte overflow".to_string())
}

fn repack_bf16_col_range(
    raw_row_major: &[u8],
    out_dim: usize,
    in_dim: usize,
    k_start: usize,
    k_end: usize,
    dst_slice: &mut [u8],
) {
    let row_bytes = in_dim * 2;
    let col_bytes = out_dim * 2;
    for k in k_start..k_end {
        let dst_col = &mut dst_slice[(k - k_start) * col_bytes..(k - k_start + 1) * col_bytes];
        let k_off = k * 2;
        for r in 0..out_dim {
            let src_off = r * row_bytes + k_off;
            dst_col[r * 2] = raw_row_major[src_off];
            dst_col[r * 2 + 1] = raw_row_major[src_off + 1];
        }
    }
}

pub fn repack_bf16_to_col_major_into(
    raw_row_major: &[u8],
    out_dim: usize,
    in_dim: usize,
    dst: &mut [u8],
) -> Result<(), String> {
    let expected = col_major_bf16_bytes(out_dim, in_dim)?;
    if raw_row_major.len() != expected {
        return Err(format!(
            "repack_bf16_to_col_major_into raw len {} != expected {expected}",
            raw_row_major.len()
        ));
    }
    if dst.len() != expected {
        return Err(format!(
            "repack_bf16_to_col_major_into dst len {} != expected {expected}",
            dst.len()
        ));
    }
    repack_bf16_col_range(raw_row_major, out_dim, in_dim, 0, in_dim, dst);
    Ok(())
}

pub fn repack_bf16_to_col_major_parallel(
    raw_row_major: &[u8],
    out_dim: usize,
    in_dim: usize,
    pool: Option<&PinnedWorkerPool>,
) -> Result<Vec<u8>, String> {
    let expected = col_major_bf16_bytes(out_dim, in_dim)?;
    if raw_row_major.len() != expected {
        return Err(format!(
            "repack_bf16_to_col_major_parallel raw len {} != expected {expected}",
            raw_row_major.len()
        ));
    }
    let mut dst = vec![0u8; expected];
    let col_bytes = out_dim * 2;
    if let Some(p) = pool.filter(|p| p.n_threads() > 1 && in_dim >= 64) {
        let chunk_k = (in_dim / (p.n_threads() * 4)).clamp(16, 256);
        let n_tasks = in_dim.div_ceil(chunk_k);

        struct ParRepackBf16Ctx<'a> {
            raw: &'a [u8],
            out_dim: usize,
            in_dim: usize,
            col_bytes: usize,
            chunk_k: usize,
            dst_ptr: ArenaSyncMutPtr<u8>,
        }

        fn worker(ctx: &ParRepackBf16Ctx<'_>, task_idx: usize) {
            let k0 = task_idx * ctx.chunk_k;
            let k1 = (k0 + ctx.chunk_k).min(ctx.in_dim);
            if k0 >= k1 {
                return;
            }
            let off = k0 * ctx.col_bytes;
            let len = (k1 - k0) * ctx.col_bytes;
            // SAFETY: Unique task_idx partitions 0..in_dim into strictly disjoint column byte ranges in dst.
            let slice = unsafe { core::slice::from_raw_parts_mut(ctx.dst_ptr.0.add(off), len) };
            repack_bf16_col_range(ctx.raw, ctx.out_dim, ctx.in_dim, k0, k1, slice);
        }

        let ctx = ParRepackBf16Ctx {
            raw: raw_row_major,
            out_dim,
            in_dim,
            col_bytes,
            chunk_k,
            dst_ptr: ArenaSyncMutPtr(dst.as_mut_ptr()),
        };
        p.parallel_for(n_tasks, &ctx, worker);
        return Ok(dst);
    }
    repack_bf16_to_col_major_into(raw_row_major, out_dim, in_dim, &mut dst)?;
    Ok(dst)
}

pub fn unrepack_col_major_bf16_into(
    col_data: &[u8],
    out_dim: usize,
    in_dim: usize,
    dst_row_major: &mut [u8],
) -> Result<(), String> {
    let expected = col_major_bf16_bytes(out_dim, in_dim)?;
    if col_data.len() != expected {
        return Err(format!(
            "unrepack_col_major_bf16_into src len {} != expected {expected}",
            col_data.len()
        ));
    }
    if dst_row_major.len() != expected {
        return Err(format!(
            "unrepack_col_major_bf16_into dst len {} != expected {expected}",
            dst_row_major.len()
        ));
    }
    let row_bytes = in_dim * 2;
    let col_bytes = out_dim * 2;
    for k in 0..in_dim {
        let src_col = &col_data[k * col_bytes..(k + 1) * col_bytes];
        let k_off = k * 2;
        for r in 0..out_dim {
            let dst_off = r * row_bytes + k_off;
            dst_row_major[dst_off] = src_col[r * 2];
            dst_row_major[dst_off + 1] = src_col[r * 2 + 1];
        }
    }
    Ok(())
}

pub fn dequantize_col_major_bf16_to_f32(
    col_data: &[u8],
    out_dim: usize,
    in_dim: usize,
    dst_row_major_f32: &mut [f32],
) -> Result<(), String> {
    let expected = col_major_bf16_bytes(out_dim, in_dim)?;
    if col_data.len() != expected {
        return Err(format!(
            "dequantize_col_major_bf16_to_f32 src len {} != expected {expected}",
            col_data.len()
        ));
    }
    let expected_out = out_dim
        .checked_mul(in_dim)
        .ok_or_else(|| "dequantize_col_major_bf16_to_f32 out len overflow".to_string())?;
    if dst_row_major_f32.len() != expected_out {
        return Err(format!(
            "dequantize_col_major_bf16_to_f32 dst len {} != expected {expected_out}",
            dst_row_major_f32.len()
        ));
    }
    let col_bytes = out_dim * 2;
    for k in 0..in_dim {
        let src_col = &col_data[k * col_bytes..(k + 1) * col_bytes];
        for r in 0..out_dim {
            let h = u16::from_le_bytes([src_col[r * 2], src_col[r * 2 + 1]]);
            dst_row_major_f32[r * in_dim + k] = bf16_to_f32(h);
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub struct ColMajorBF16View<'a> {
    pub out_dim: usize,
    pub in_dim: usize,
    pub data: &'a [u8],
}

impl<'a> ColMajorBF16View<'a> {
    pub fn from_bytes(data: &'a [u8], out_dim: usize, in_dim: usize) -> Result<Self, String> {
        let expected = col_major_bf16_bytes(out_dim, in_dim)?;
        if data.len() != expected {
            return Err(format!(
                "ColMajorBF16View len {} != expected {expected}",
                data.len()
            ));
        }
        Ok(Self {
            out_dim,
            in_dim,
            data,
        })
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.data.len()
    }

    pub fn dequantize_to_f32(&self, dst_row_major: &mut [f32]) -> Result<(), String> {
        dequantize_col_major_bf16_to_f32(self.data, self.out_dim, self.in_dim, dst_row_major)
    }

    pub fn sparse_matvec_into(&self, x: &[f32], out: &mut [f32]) -> Result<SparseWDownStats, String> {
        if x.len() != self.in_dim || out.len() != self.out_dim {
            return Err(format!(
                "ColMajorBF16View dim mismatch: x={} (exp {}) out={} (exp {})",
                x.len(),
                self.in_dim,
                out.len(),
                self.out_dim
            ));
        }
        out.fill(0.0);
        self.sparse_matmul_into_batch(x, 1, out)
    }

    pub fn sparse_matmul_into_batch(
        &self,
        x_rows: &[f32],
        m: usize,
        out_rows: &mut [f32],
    ) -> Result<SparseWDownStats, String> {
        if m == 0 {
            return Ok(SparseWDownStats::default());
        }
        let need_x = m
            .checked_mul(self.in_dim)
            .ok_or_else(|| "ColMajorBF16View x batch overflow".to_string())?;
        let need_y = m
            .checked_mul(self.out_dim)
            .ok_or_else(|| "ColMajorBF16View y batch overflow".to_string())?;
        if x_rows.len() < need_x || out_rows.len() < need_y {
            return Err("ColMajorBF16View batch buffer too small".to_string());
        }
        out_rows[..need_y].fill(0.0);
        let col_bytes = self.out_dim * 2;
        let mut stats = SparseWDownStats {
            total_cols: m.saturating_mul(self.in_dim),
            dense_bytes: m.saturating_mul(self.data.len()),
            ..SparseWDownStats::default()
        };
        for k in 0..self.in_dim {
            let mut any_active = false;
            for t in 0..m {
                if x_rows[t * self.in_dim + k] != 0.0 {
                    any_active = true;
                    break;
                }
            }
            if !any_active {
                continue;
            }
            stats.bytes_read += col_bytes;
            let src_col = &self.data[k * col_bytes..(k + 1) * col_bytes];
            for t in 0..m {
                let xv = x_rows[t * self.in_dim + k];
                if xv == 0.0 {
                    continue;
                }
                stats.active_cols += 1;
                let out_t = &mut out_rows[t * self.out_dim..(t + 1) * self.out_dim];
                for r in 0..self.out_dim {
                    let w = bf16_to_f32(u16::from_le_bytes([src_col[r * 2], src_col[r * 2 + 1]]));
                    out_t[r] = w.mul_add(xv, out_t[r]);
                }
            }
        }
        stats.skipped_cols = stats.total_cols.saturating_sub(stats.active_cols);
        Ok(stats)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColMajorBF16 {
    pub out_dim: usize,
    pub in_dim: usize,
    pub data: Vec<u8>,
}

impl ColMajorBF16 {
    pub fn from_row_major(
        raw_row_major: &[u8],
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self, String> {
        let total = col_major_bf16_bytes(out_dim, in_dim)?;
        let mut data = vec![0u8; total];
        repack_bf16_to_col_major_into(raw_row_major, out_dim, in_dim, &mut data)?;
        Ok(Self {
            out_dim,
            in_dim,
            data,
        })
    }

    pub fn from_bytes(data: Vec<u8>, out_dim: usize, in_dim: usize) -> Result<Self, String> {
        let expected = col_major_bf16_bytes(out_dim, in_dim)?;
        if data.len() != expected {
            return Err(format!(
                "ColMajorBF16 len {} != expected {expected}",
                data.len()
            ));
        }
        Ok(Self {
            out_dim,
            in_dim,
            data,
        })
    }

    pub fn unrepack_to_row_major(&self) -> Result<Vec<u8>, String> {
        let mut out = vec![0u8; self.data.len()];
        unrepack_col_major_bf16_into(&self.data, self.out_dim, self.in_dim, &mut out)?;
        Ok(out)
    }

    #[inline]
    pub fn as_view(&self) -> ColMajorBF16View<'_> {
        ColMajorBF16View {
            out_dim: self.out_dim,
            in_dim: self.in_dim,
            data: &self.data,
        }
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.data.len()
    }

    pub fn dequantize_to_f32(&self, dst_row_major: &mut [f32]) -> Result<(), String> {
        self.as_view().dequantize_to_f32(dst_row_major)
    }

    pub fn sparse_matvec_into(&self, x: &[f32], out: &mut [f32]) -> Result<SparseWDownStats, String> {
        self.as_view().sparse_matvec_into(x, out)
    }

    pub fn sparse_matmul_into_batch(
        &self,
        x_rows: &[f32],
        m: usize,
        out_rows: &mut [f32],
    ) -> Result<SparseWDownStats, String> {
        self.as_view().sparse_matmul_into_batch(x_rows, m, out_rows)
    }
}
