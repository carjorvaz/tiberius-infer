use ti_format::gguf::GgmlType;

use crate::quants::dequantize_row_f32_any;

pub const DRAFT_HEAD_1BIT_BLOCK_ROWS: usize = 128;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DraftHead1BitScreenStats {
    pub total_rows: usize,
    pub total_blocks: usize,
    pub blocks_survived: usize,
    pub rows_survived: usize,
}

#[derive(Clone, Debug)]
pub struct DraftHead1BitMeta {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub words_per_row: usize,
    pub block_rows: usize,
    pub n_blocks: usize,
    pub sign_bits: Vec<u32>,
    pub row_mu: Vec<f32>,
    pub row_scale: Vec<f32>,
    pub row_err_w: Vec<f32>,
    pub block_max_err: Vec<f32>,
}

fn pack_row_1bit(
    row: &[f32],
    words_per_row: usize,
    sign_dst: &mut [u32],
) -> (f32, f32, f32) {
    let d = row.len();
    let inv_d = 1.0f64 / (d as f64);
    let mut sum_w = 0.0f64;
    for &v in row {
        sum_w += v as f64;
    }
    let mu_f32 = (sum_w * inv_d) as f32;
    let mu_f64 = mu_f32 as f64;

    let mut abs_sum = 0.0f64;
    for w in sign_dst.iter_mut().take(words_per_row) {
        *w = 0;
    }
    for (j, &v) in row.iter().enumerate() {
        let c = (v as f64) - mu_f64;
        abs_sum += c.abs();
        if c >= 0.0 {
            sign_dst[j >> 5] |= 1u32 << (j & 31);
        }
    }
    let scale_f32 = (abs_sum * inv_d) as f32;
    let scale_f64 = scale_f32 as f64;

    let mut err_sq = 0.0f64;
    for (j, &v) in row.iter().enumerate() {
        let bit = (sign_dst[j >> 5] >> (j & 31)) & 1u32;
        let sgn = if bit != 0 { 1.0f64 } else { -1.0f64 };
        let approx = mu_f64 + scale_f64 * sgn;
        let diff = (v as f64) - approx;
        err_sq += diff * diff;
    }
    let err_w = (err_sq.sqrt() * (1.0f64 + 1e-4f64) + 1e-6f64) as f32;
    (mu_f32, scale_f32, err_w)
}

#[inline]
fn dot_1bit_row_f64(sign_words: &[u32], x: &[f32]) -> f64 {
    let d = x.len();
    let full_words = d >> 5;
    let mut acc = 0.0f64;
    for w_idx in 0..full_words {
        let mut bits = sign_words[w_idx];
        let base = w_idx << 5;
        for b in 0..32 {
            let v = x[base + b] as f64;
            if (bits & 1u32) != 0 {
                acc += v;
            } else {
                acc -= v;
            }
            bits >>= 1;
        }
    }
    let rem_start = full_words << 5;
    if rem_start < d {
        let mut bits = sign_words[full_words];
        for j in rem_start..d {
            let v = x[j] as f64;
            if (bits & 1u32) != 0 {
                acc += v;
            } else {
                acc -= v;
            }
            bits >>= 1;
        }
    }
    acc
}

fn insert_top_k_f64(buf: &mut Vec<f64>, k: usize, val: f64) {
    if buf.len() < k {
        let pos = buf.partition_point(|&v| v > val);
        buf.insert(pos, val);
    } else if k > 0 && val > buf[k - 1] {
        let pos = buf.partition_point(|&v| v > val);
        buf.pop();
        buf.insert(pos, val);
    }
}

fn insert_top_k_scored(buf: &mut Vec<(usize, f32)>, k: usize, idx: usize, val: f32) {
    let better = |a: (usize, f32), b: (usize, f32)| -> bool {
        match a.1.total_cmp(&b.1) {
            core::cmp::Ordering::Greater => true,
            core::cmp::Ordering::Less => false,
            core::cmp::Ordering::Equal => a.0 < b.0,
        }
    };
    if buf.len() < k {
        let pos = buf.partition_point(|&cur| better(cur, (idx, val)));
        buf.insert(pos, (idx, val));
    } else if k > 0 && better((idx, val), buf[k - 1]) {
        let pos = buf.partition_point(|&cur| better(cur, (idx, val)));
        buf.pop();
        buf.insert(pos, (idx, val));
    }
}

impl DraftHead1BitMeta {
    pub fn from_f32_rows(
        w_rows: &[f32],
        vocab_size: usize,
        hidden_dim: usize,
    ) -> Result<Self, String> {
        if vocab_size == 0 || hidden_dim == 0 {
            return Err(format!(
                "DraftHead1BitMeta invalid dims vocab={vocab_size} hidden={hidden_dim}"
            ));
        }
        let expected = vocab_size
            .checked_mul(hidden_dim)
            .ok_or_else(|| "DraftHead1BitMeta element count overflow".to_string())?;
        if w_rows.len() != expected {
            return Err(format!(
                "DraftHead1BitMeta w_rows len {} != expected {expected}",
                w_rows.len()
            ));
        }
        let words_per_row = hidden_dim.div_ceil(32);
        let block_rows = DRAFT_HEAD_1BIT_BLOCK_ROWS;
        let n_blocks = vocab_size.div_ceil(block_rows);
        let mut sign_bits = vec![0u32; vocab_size * words_per_row];
        let mut row_mu = vec![0.0f32; vocab_size];
        let mut row_scale = vec![0.0f32; vocab_size];
        let mut row_err_w = vec![0.0f32; vocab_size];
        let mut block_max_err = vec![0.0f32; n_blocks];

        for i in 0..vocab_size {
            let row = &w_rows[i * hidden_dim..(i + 1) * hidden_dim];
            let s_dst = &mut sign_bits[i * words_per_row..(i + 1) * words_per_row];
            let (mu, sc, err) = pack_row_1bit(row, words_per_row, s_dst);
            row_mu[i] = mu;
            row_scale[i] = sc;
            row_err_w[i] = err;
            let b = i / block_rows;
            if err > block_max_err[b] {
                block_max_err[b] = err;
            }
        }
        Ok(Self {
            vocab_size,
            hidden_dim,
            words_per_row,
            block_rows,
            n_blocks,
            sign_bits,
            row_mu,
            row_scale,
            row_err_w,
            block_max_err,
        })
    }

    pub fn from_gguf_weight(
        ty: GgmlType,
        raw: &[u8],
        vocab_size: usize,
        hidden_dim: usize,
    ) -> Result<Self, String> {
        if vocab_size == 0 || hidden_dim == 0 {
            return Err(format!(
                "DraftHead1BitMeta invalid dims vocab={vocab_size} hidden={hidden_dim}"
            ));
        }
        let row_bytes = ty
            .nbytes(hidden_dim)
            .map_err(|e| format!("DraftHead1BitMeta invalid quant {ty:?} d={hidden_dim}: {e}"))?;
        let expected = row_bytes
            .checked_mul(vocab_size)
            .ok_or_else(|| "DraftHead1BitMeta byte length overflow".to_string())?;
        if raw.len() != expected {
            return Err(format!(
                "DraftHead1BitMeta raw len {} != expected {expected}",
                raw.len()
            ));
        }
        let words_per_row = hidden_dim.div_ceil(32);
        let block_rows = DRAFT_HEAD_1BIT_BLOCK_ROWS;
        let n_blocks = vocab_size.div_ceil(block_rows);
        let mut sign_bits = vec![0u32; vocab_size * words_per_row];
        let mut row_mu = vec![0.0f32; vocab_size];
        let mut row_scale = vec![0.0f32; vocab_size];
        let mut row_err_w = vec![0.0f32; vocab_size];
        let mut block_max_err = vec![0.0f32; n_blocks];
        let mut row_f32 = vec![0.0f32; hidden_dim];

        for i in 0..vocab_size {
            let off = i * row_bytes;
            dequantize_row_f32_any(ty, &raw[off..off + row_bytes], &mut row_f32);
            let s_dst = &mut sign_bits[i * words_per_row..(i + 1) * words_per_row];
            let (mu, sc, err) = pack_row_1bit(&row_f32, words_per_row, s_dst);
            row_mu[i] = mu;
            row_scale[i] = sc;
            row_err_w[i] = err;
            let b = i / block_rows;
            if err > block_max_err[b] {
                block_max_err[b] = err;
            }
        }
        Ok(Self {
            vocab_size,
            hidden_dim,
            words_per_row,
            block_rows,
            n_blocks,
            sign_bits,
            row_mu,
            row_scale,
            row_err_w,
            block_max_err,
        })
    }

    pub fn metadata_bytes(&self) -> usize {
        self.sign_bits.len() * 4
            + self.row_mu.len() * 4
            + self.row_scale.len() * 4
            + self.row_err_w.len() * 4
            + self.block_max_err.len() * 4
    }

    pub fn bits_per_weight(&self) -> f64 {
        let total_weights = (self.vocab_size as f64) * (self.hidden_dim as f64);
        if total_weights <= 0.0 {
            0.0
        } else {
            (self.metadata_bytes() as f64) * 8.0 / total_weights
        }
    }

    pub fn screen_exact_topk<F>(
        &self,
        x: &[f32],
        k: usize,
        mut exact_dot: F,
    ) -> Result<(Vec<(usize, f32)>, DraftHead1BitScreenStats), String>
    where
        F: FnMut(usize) -> f32,
    {
        if x.len() != self.hidden_dim {
            return Err(format!(
                "DraftHead1BitMeta::screen_exact_topk x len {} != hidden_dim {}",
                x.len(),
                self.hidden_dim
            ));
        }
        if k == 0 || k > self.vocab_size {
            return Err(format!(
                "DraftHead1BitMeta::screen_exact_topk k={k} outside 1..={}",
                self.vocab_size
            ));
        }

        let mut all_finite = true;
        let mut sum_x = 0.0f64;
        let mut norm_sq = 0.0f64;
        for &v in x {
            if !v.is_finite() {
                all_finite = false;
                break;
            }
            let vf = v as f64;
            sum_x += vf;
            norm_sq += vf * vf;
        }
        if !all_finite {
            let mut top = Vec::with_capacity(k);
            for i in 0..self.vocab_size {
                insert_top_k_scored(&mut top, k, i, exact_dot(i));
            }
            return Ok((
                top,
                DraftHead1BitScreenStats {
                    total_rows: self.vocab_size,
                    total_blocks: self.n_blocks,
                    blocks_survived: self.n_blocks,
                    rows_survived: self.vocab_size,
                },
            ));
        }

        let norm_x = norm_sq.sqrt() * (1.0f64 + 1e-5f64);
        let eps_slack = 1e-4f64 * (norm_x + 1.0f64) + 1e-5f64;

        let mut blk_max_ub = vec![f64::NEG_INFINITY; self.n_blocks];
        let mut row_ub = vec![0.0f64; self.vocab_size];
        let mut top_lb = Vec::with_capacity(k);

        for b in 0..self.n_blocks {
            let r0 = b * self.block_rows;
            let r1 = (r0 + self.block_rows).min(self.vocab_size);
            let mut b_max = f64::NEG_INFINITY;
            for i in r0..r1 {
                let s_words = &self.sign_bits[i * self.words_per_row..(i + 1) * self.words_per_row];
                let d_sgn = dot_1bit_row_f64(s_words, x);
                let hat = (self.row_mu[i] as f64) * sum_x + (self.row_scale[i] as f64) * d_sgn;
                let rad = (self.row_err_w[i] as f64) * norm_x + eps_slack;
                let lb = hat - rad;
                let ub = hat + rad;
                row_ub[i] = ub;
                if ub > b_max {
                    b_max = ub;
                }
                insert_top_k_f64(&mut top_lb, k, lb);
            }
            blk_max_ub[b] = b_max;
        }

        let thresh = top_lb[k - 1];
        let mut top_exact = Vec::with_capacity(k);
        let mut blocks_survived = 0usize;
        let mut rows_survived = 0usize;

        for b in 0..self.n_blocks {
            if blk_max_ub[b] < thresh {
                continue;
            }
            blocks_survived += 1;
            let r0 = b * self.block_rows;
            let r1 = (r0 + self.block_rows).min(self.vocab_size);
            for i in r0..r1 {
                if row_ub[i] >= thresh {
                    rows_survived += 1;
                    insert_top_k_scored(&mut top_exact, k, i, exact_dot(i));
                }
            }
        }

        Ok((
            top_exact,
            DraftHead1BitScreenStats {
                total_rows: self.vocab_size,
                total_blocks: self.n_blocks,
                blocks_survived,
                rows_survived,
            },
        ))
    }

    pub fn screen_exact_argmax<F>(
        &self,
        x: &[f32],
        exact_dot: F,
    ) -> Result<((usize, f32), DraftHead1BitScreenStats), String>
    where
        F: FnMut(usize) -> f32,
    {
        let (top, stats) = self.screen_exact_topk(x, 1, exact_dot)?;
        let best = top
            .first()
            .copied()
            .ok_or_else(|| "DraftHead1BitMeta::screen_exact_argmax produced empty result".to_string())?;
        Ok((best, stats))
    }

    pub fn screen_exact_topk_f32(
        &self,
        x: &[f32],
        w_rows: &[f32],
        k: usize,
    ) -> Result<(Vec<(usize, f32)>, DraftHead1BitScreenStats), String> {
        let expected = self.vocab_size.saturating_mul(self.hidden_dim);
        if w_rows.len() != expected {
            return Err(format!(
                "DraftHead1BitMeta::screen_exact_topk_f32 w_rows len {} != expected {expected}",
                w_rows.len()
            ));
        }
        let d = self.hidden_dim;
        self.screen_exact_topk(x, k, |row_idx| {
            let row = &w_rows[row_idx * d..(row_idx + 1) * d];
            let mut acc = 0.0f64;
            for j in 0..d {
                acc += (row[j] as f64) * (x[j] as f64);
            }
            acc as f32
        })
    }
}
