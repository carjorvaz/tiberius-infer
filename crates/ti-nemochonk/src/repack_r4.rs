use std::collections::BTreeMap;
use std::fs::File;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicUsize, Ordering};

use ti_cpu::worker_pool::{PinnedWorkerPool, SpinBarrier};
use ti_format::gguf::{GgmlType, GgufModel};
use ti_moe::tables::{e8m0_to_fp32_half, KVALUES_MXFP4_X2};

use crate::config::{NemoChonkTensorSpec, NEMOCHONK_ZONE_A_CAP_MIB};
use crate::quants::{
    matmul_mxfp4_r4_f32_exact, matmul_mxfp4_r4_q8_1, matmul_mxfp4_r4_q8_1_scalar,
    quantize_row_q8_1, BlockMxfp4R4, BlockQ8_1, BLOCK_MXFP4_BYTES, QK_MXFP4, R4_GROUP_ROWS,
};

pub const NEMOCHONK_ZONE_A_MAX_BYTES: usize = NEMOCHONK_ZONE_A_CAP_MIB * 1024 * 1024;
const ARENA_SLOT_ALIGN: usize = 64;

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
    for rg in 0..n_groups {
        let r_base = rg * R4_GROUP_ROWS;
        let valid_k = rows.saturating_sub(r_base).min(R4_GROUP_ROWS);
        let group_src = &blocks[rg * nb..(rg + 1) * nb];
        for b in 0..nb {
            let blk = &group_src[b];
            for k in 0..valid_k {
                let dst_off = (r_base + k) * row_bytes + b * BLOCK_MXFP4_BYTES;
                dst_row_major[dst_off] = blk.e[k];
                dst_row_major[dst_off + 1..dst_off + 17].copy_from_slice(&blk.qs[k]);
            }
        }
    }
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

#[inline(always)]
fn col_nibble_at(col: &[u8], r: usize, n_full_r32: usize) -> u8 {
    let full_rows = n_full_r32 * QK_MXFP4;
    if r < full_rows {
        let r_blk = r / QK_MXFP4;
        let rem = r % QK_MXFP4;
        let b = col[r_blk * 16 + (rem & 15)];
        if rem < 16 { b & 0x0f } else { b >> 4 }
    } else {
        let tr = r - full_rows;
        let b = col[n_full_r32 * 16 + (tr / 2)];
        if (tr & 1) == 0 { b & 0x0f } else { b >> 4 }
    }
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

pub fn unrepack_col_major_mxfp4_wdown_into(
    col_data: &[u8],
    out_dim: usize,
    inter_dim: usize,
    dst_row_major: &mut [u8],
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
            "unrepack_col_major_mxfp4_wdown_into src len {} != expected {expected_src}",
            col_data.len()
        ));
    }
    if dst_row_major.len() != expected_dst {
        return Err(format!(
            "unrepack_col_major_mxfp4_wdown_into dst len {} != expected {expected_dst}",
            dst_row_major.len()
        ));
    }
    let col_nb = col_major_mxfp4_col_nibble_bytes(out_dim);
    let group_bytes = out_dim + QK_MXFP4 * col_nb;
    let n_full_r32 = out_dim / QK_MXFP4;

    for bg in 0..nb_cols {
        let g = &col_data[bg * group_bytes..(bg + 1) * group_bytes];
        let (scales, cols_data) = g.split_at(out_dim);
        for r in 0..out_dim {
            let dst_off = r * row_bytes + bg * BLOCK_MXFP4_BYTES;
            dst_row_major[dst_off] = scales[r];
            for c in 0..16 {
                let col_lo = &cols_data[c * col_nb..(c + 1) * col_nb];
                let col_hi = &cols_data[(c + 16) * col_nb..(c + 17) * col_nb];
                let lo = col_nibble_at(col_lo, r, n_full_r32);
                let hi = col_nibble_at(col_hi, r, n_full_r32);
                dst_row_major[dst_off + 1 + c] = (lo & 0x0f) | ((hi & 0x0f) << 4);
            }
        }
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

    pub fn sparse_matvec_into(&self, h: &[f32], out: &mut [f32]) -> Result<SparseWDownStats, String> {
        if out.len() != self.out_dim {
            return Err(format!(
                "ColMajorMxfp4View out len {} != out_dim {}",
                out.len(),
                self.out_dim
            ));
        }
        out.fill(0.0);
        self.sparse_matvec_accumulate(h, 1.0, out)
    }

    pub fn sparse_matvec_accumulate(
        &self,
        h: &[f32],
        weight: f32,
        out: &mut [f32],
    ) -> Result<SparseWDownStats, String> {
        if h.len() != self.inter_dim || out.len() != self.out_dim {
            return Err(format!(
                "ColMajorMxfp4View dim mismatch: h={} (exp {}) out={} (exp {})",
                h.len(),
                self.inter_dim,
                out.len(),
                self.out_dim
            ));
        }
        let nb_cols = self.inter_dim / QK_MXFP4;
        let mut active_cols = 0usize;
        let mut bytes_read = 0usize;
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
            bytes_read += self.out_dim + n_act * self.col_nibble_bytes;

            let g = &self.data[bg * self.group_bytes..(bg + 1) * self.group_bytes];
            let (scales, cols_data) = g.split_at(self.out_dim);
            accum_col_group(
                scales,
                cols_data,
                self.col_nibble_bytes,
                self.out_dim,
                &act_c[..n_act],
                &act_h[..n_act],
                out,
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
        if m == 0 {
            return Ok(SparseWDownStats::default());
        }
        if h_rows.len() < m * self.inter_dim
            || out_stride < self.out_dim
            || out_rows.len() < (m - 1) * out_stride + self.out_dim
        {
            return Err("ColMajorMxfp4View batch dim mismatch".to_string());
        }
        for t in 0..m {
            out_rows[t * out_stride..t * out_stride + self.out_dim].fill(0.0);
        }
        self.sparse_matmul_accumulate_batch_opt(h_rows, None, m, out_rows, out_stride)
    }

    pub fn sparse_matmul_accumulate_batch(
        &self,
        h_rows: &[f32],
        weights: &[f32],
        m: usize,
        out_rows: &mut [f32],
        out_stride: usize,
    ) -> Result<SparseWDownStats, String> {
        self.sparse_matmul_accumulate_batch_opt(h_rows, Some(weights), m, out_rows, out_stride)
    }

    fn sparse_matmul_accumulate_batch_opt(
        &self,
        h_rows: &[f32],
        weights: Option<&[f32]>,
        m: usize,
        out_rows: &mut [f32],
        out_stride: usize,
    ) -> Result<SparseWDownStats, String> {
        if m == 0 {
            return Ok(SparseWDownStats::default());
        }
        if weights.is_some_and(|w| w.len() < m)
            || h_rows.len() < m * self.inter_dim
            || out_stride < self.out_dim
            || out_rows.len() < (m - 1) * out_stride + self.out_dim
        {
            return Err("ColMajorMxfp4View batch dim mismatch".to_string());
        }
        if m == 1 {
            let wt = weights.map_or(1.0, |w| w[0]);
            return self.sparse_matvec_accumulate(
                &h_rows[..self.inter_dim],
                wt,
                &mut out_rows[..self.out_dim],
            );
        }
        let nb_cols = self.inter_dim / QK_MXFP4;
        let mut agg = SparseWDownStats {
            total_cols: m * self.inter_dim,
            dense_bytes: m * self.data.len(),
            ..SparseWDownStats::default()
        };

        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if ti_moe::isa::has_cascadelake_vnni() && self.out_dim >= QK_MXFP4 {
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
                        // SAFETY: has_cascadelake_vnni verifies AVX-512F/BW/DQ/VL and all slices cover tc rows & out_dim.
                        unsafe {
                            avx512_col::accum_col_group_batch_avx512(
                                scales,
                                cols_data,
                                self.col_nibble_bytes,
                                self.out_dim,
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
                        self.out_dim + (bg_union_mask.count_ones() as usize) * self.col_nibble_bytes;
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
                let out_t = &mut out_rows[t * out_stride..t * out_stride + self.out_dim];
                accum_col_group(
                    scales,
                    cols_data,
                    self.col_nibble_bytes,
                    self.out_dim,
                    &act_c[..n_act],
                    &act_h[..n_act],
                    out_t,
                );
            }
            if bg_union_mask != 0 {
                agg.bytes_read +=
                    self.out_dim + (bg_union_mask.count_ones() as usize) * self.col_nibble_bytes;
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

    pub fn sparse_matvec_into(&self, h: &[f32], out: &mut [f32]) -> Result<SparseWDownStats, String> {
        self.as_view().sparse_matvec_into(h, out)
    }

    pub fn sparse_matvec_accumulate(
        &self,
        h: &[f32],
        weight: f32,
        out: &mut [f32],
    ) -> Result<SparseWDownStats, String> {
        self.as_view().sparse_matvec_accumulate(h, weight, out)
    }
}

#[inline]
fn accum_col_group(
    scales: &[u8],
    cols_data: &[u8],
    col_nb: usize,
    out_dim: usize,
    act_c: &[u8],
    act_h: &[f32],
    out: &mut [f32],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if ti_moe::isa::has_cascadelake_vnni() && out_dim >= QK_MXFP4 {
        // SAFETY: has_cascadelake_vnni verifies AVX-512F/BW/DQ/VL and all slice lengths match out_dim/col_nb.
        unsafe {
            avx512_col::accum_col_group_avx512(
                scales, cols_data, col_nb, out_dim, act_c, act_h, out,
            );
        }
        return;
    }
    accum_col_group_scalar(scales, cols_data, col_nb, out_dim, act_c, act_h, out);
}

fn accum_col_group_scalar(
    scales: &[u8],
    cols_data: &[u8],
    col_nb: usize,
    out_dim: usize,
    act_c: &[u8],
    act_h: &[f32],
    out: &mut [f32],
) {
    let n_full_r32 = out_dim / QK_MXFP4;
    let rem_r = out_dim % QK_MXFP4;
    let full_rows = n_full_r32 * QK_MXFP4;

    for r_blk in 0..n_full_r32 {
        let r_base = r_blk * QK_MXFP4;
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
            out[r_base + i] = ((out[r_base + i] as f64) + d * acc[i]) as f32;
        }
    }

    if rem_r > 0 {
        let mut acc = [0.0f64; QK_MXFP4];
        for (&c, &hv) in act_c.iter().zip(act_h.iter()) {
            let hf = hv as f64;
            let tail = &cols_data[(c as usize) * col_nb + n_full_r32 * 16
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
            out[full_rows + i] = ((out[full_rows + i] as f64) + d * acc[i]) as f32;
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx512_col {
    use core::arch::x86_64::*;

    use ti_moe::tables::{e8m0_to_fp32_half, KVALUES_MXFP4_X2};

    use super::QK_MXFP4;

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

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    // SAFETY: Caller ensures Cascade Lake AVX-512 support and all slices match out_dim/col_nb bounds.
    pub unsafe fn accum_col_group_avx512(
        scales: &[u8],
        cols_data: &[u8],
        col_nb: usize,
        out_dim: usize,
        act_c: &[u8],
        act_h: &[f32],
        out: &mut [f32],
    ) {
        let n_full_r32 = out_dim / QK_MXFP4;
        let rem_r = out_dim % QK_MXFP4;
        let full_rows = n_full_r32 * QK_MXFP4;
        // SAFETY: All pointers are bounded by scales (out_dim), cols_data (32*col_nb), and out (out_dim).
        unsafe {
            let lut128 = _mm_loadu_si128(KVALUES_MXFP4_X2.as_ptr() as *const __m128i);
            let m0f = _mm_set1_epi8(0x0f);
            let scales_ptr = scales.as_ptr();
            let cols_ptr = cols_data.as_ptr();
            let out_ptr = out.as_mut_ptr();

            for r_blk in 0..n_full_r32 {
                let r_base = r_blk * QK_MXFP4;
                let mut acc_lo = _mm512_setzero_ps();
                let mut acc_hi = _mm512_setzero_ps();
                for k in 0..act_c.len() {
                    let c = *act_c.get_unchecked(k) as usize;
                    let hv = _mm512_set1_ps(*act_h.get_unchecked(k));
                    let q = _mm_loadu_si128(cols_ptr.add(c * col_nb + r_blk * 16) as *const __m128i);
                    let w_lo_i8 = _mm_shuffle_epi8(lut128, _mm_and_si128(q, m0f));
                    let w_hi_i8 =
                        _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q, 4), m0f));
                    let w_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w_lo_i8));
                    let w_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w_hi_i8));
                    acc_lo = _mm512_fmadd_ps(hv, w_lo, acc_lo);
                    acc_hi = _mm512_fmadd_ps(hv, w_hi, acc_hi);
                }
                let d_lo = e8m0_16_to_fp32_half(scales_ptr.add(r_base));
                let d_hi = e8m0_16_to_fp32_half(scales_ptr.add(r_base + 16));
                let cur_lo = _mm512_loadu_ps(out_ptr.add(r_base));
                let cur_hi = _mm512_loadu_ps(out_ptr.add(r_base + 16));
                _mm512_storeu_ps(out_ptr.add(r_base), _mm512_fmadd_ps(d_lo, acc_lo, cur_lo));
                _mm512_storeu_ps(
                    out_ptr.add(r_base + 16),
                    _mm512_fmadd_ps(d_hi, acc_hi, cur_hi),
                );
            }
        }

        if rem_r > 0 {
            let mut acc = [0.0f64; QK_MXFP4];
            for (&c, &hv) in act_c.iter().zip(act_h.iter()) {
                let hf = hv as f64;
                let tail = &cols_data[(c as usize) * col_nb + n_full_r32 * 16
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
                out[full_rows + i] = ((out[full_rows + i] as f64) + d * acc[i]) as f32;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller ensures Cascade Lake AVX-512 support and all slices cover tc rows, ucols, and out_dim.
    pub unsafe fn accum_col_group_batch_avx512(
        scales: &[u8],
        cols_data: &[u8],
        col_nb: usize,
        out_dim: usize,
        ucols: &[u8],
        tok_u_idx: &[[u8; QK_MXFP4]],
        tok_h: &[[f32; QK_MXFP4]],
        tok_n_act: &[u8],
        out_rows: &mut [f32],
        out_stride: usize,
    ) {
        let n_full_r32 = out_dim / QK_MXFP4;
        let rem_r = out_dim % QK_MXFP4;
        let full_rows = n_full_r32 * QK_MXFP4;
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

            for r_blk in 0..n_full_r32 {
                let r_base = r_blk * QK_MXFP4;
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
                    let out_t = out_base.add(ti * out_stride + r_base);
                    let cur_lo = _mm512_loadu_ps(out_t);
                    let cur_hi = _mm512_loadu_ps(out_t.add(16));
                    _mm512_storeu_ps(out_t, _mm512_fmadd_ps(d_lo, acc_lo, cur_lo));
                    _mm512_storeu_ps(out_t.add(16), _mm512_fmadd_ps(d_hi, acc_hi, cur_hi));
                }
            }
        }

        if rem_r > 0 {
            for ti in 0..tc {
                let n_act = tok_n_act[ti] as usize;
                if n_act == 0 {
                    continue;
                }
                let mut acc = [0.0f64; QK_MXFP4];
                for k in 0..n_act {
                    let c = ucols[tok_u_idx[ti][k] as usize] as usize;
                    let hf = tok_h[ti][k] as f64;
                    let tail = &cols_data[c * col_nb + n_full_r32 * 16..c * col_nb + col_nb];
                    for pair in 0..rem_r.div_ceil(2) {
                        let byte = tail[pair];
                        let r0 = pair * 2;
                        acc[r0] += hf * (KVALUES_MXFP4_X2[(byte & 0x0f) as usize] as f64);
                        if r0 + 1 < rem_r {
                            acc[r0 + 1] += hf * (KVALUES_MXFP4_X2[(byte >> 4) as usize] as f64);
                        }
                    }
                }
                let out_t = &mut out_rows[ti * out_stride..ti * out_stride + out_dim];
                for i in 0..rem_r {
                    let d = e8m0_to_fp32_half(scales[full_rows + i]) as f64;
                    out_t[full_rows + i] = ((out_t[full_rows + i] as f64) + d * acc[i]) as f32;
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
    const MAP_FAILED: *mut c_void = !0usize as *mut c_void;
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

    pub struct ZoneABuffer {
        raw_ptr: *mut u8,
        raw_len: usize,
        aligned_ptr: *mut u8,
        usable_len: usize,
        node0_bound: bool,
        hugepages_advised: bool,
    }

    // SAFETY: ZoneABuffer uniquely owns its anonymous mmap region and never aliases it.
    unsafe impl Send for ZoneABuffer {}
    // SAFETY: Shared references to ZoneABuffer expose immutable byte slices only.
    unsafe impl Sync for ZoneABuffer {}

    impl ZoneABuffer {
        pub fn alloc(capacity: usize, strict_node0: bool) -> Result<Self, String> {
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
        pub fn alloc(capacity: usize, strict_node0: bool) -> Result<Self, String> {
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
        Self::with_policy(capacity_bytes, false, None)
    }

    pub fn new_indexed(
        capacity_bytes: usize,
        n_layers: usize,
        n_experts: usize,
        strict_node0: bool,
    ) -> Result<Self, String> {
        let total = n_layers
            .checked_mul(n_experts)
            .ok_or_else(|| "NemochonkCpuArena grid size overflow".to_string())?;
        Self::with_policy(capacity_bytes, strict_node0, Some((n_layers, n_experts, total)))
    }

    pub fn with_strict_node0(capacity_bytes: usize, strict_node0: bool) -> Result<Self, String> {
        Self::with_policy(capacity_bytes, strict_node0, None)
    }

    fn with_policy(
        capacity_bytes: usize,
        strict_node0: bool,
        grid: Option<(usize, usize, usize)>,
    ) -> Result<Self, String> {
        if capacity_bytes == 0 || capacity_bytes > NEMOCHONK_ZONE_A_MAX_BYTES {
            return Err(format!(
                "NemochonkCpuArena capacity {} MiB outside Zone-A bounds 1..={NEMOCHONK_ZONE_A_CAP_MIB} MiB",
                capacity_bytes >> 20
            ));
        }
        let storage = numa_buf::ZoneABuffer::alloc(capacity_bytes, strict_node0)?;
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
}
