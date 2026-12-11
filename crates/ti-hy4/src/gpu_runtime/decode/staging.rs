use ti_engram::{engram_hash, engram_hash_batch, ENGRAM_COLS, ENGRAM_ROW_BYTES};
use crate::dfly2::DFLY_NUM_LAYERS;
use crate::fast_moe::fetch_engram_raw_parallel;
use super::super::{BatchTokenStep, Hy4GpuRuntime, MAX_LOGIT_ROWS};

impl Hy4GpuRuntime {
    #[inline]
    pub(super) fn has_engram_layer(&self, l_idx: usize) -> bool {
        self.engram.is_some()
            && self
                .engram_layer_map
                .get(l_idx)
                .is_some_and(Option::is_some)
    }

    pub(super) fn upload_block_tables_dirty(
        &mut self,
        rows: &[&[u32]],
        max_blocks: usize,
    ) -> Result<usize, String> {
        let bt_rows = rows.len();
        assert!(
            bt_rows <= self.bt_cap_rows,
            "bt_rows {bt_rows} exceeds bt_cap_rows {}",
            self.bt_cap_rows
        );
        let mut uploaded_bytes = 0usize;
        // SAFETY: pinned staging buffer h_block_tables holds bt_cap_rows * max_blocks i32 elements.
        let bt_s = unsafe {
            core::slice::from_raw_parts_mut(
                self.h_block_tables.as_mut_ptr() as *mut i32,
                bt_rows * max_blocks,
            )
        };
        for (i, row) in rows.iter().enumerate() {
            let bt_len = row.len().min(max_blocks);
            let cur = &row[..bt_len];
            let shadow = &mut self.bt_shadow[i];
            if shadow.as_slice() == cur {
                continue;
            }
            let old_len = shadow.len();
            if old_len > bt_len && shadow[..bt_len] == *cur {
                shadow.truncate(bt_len);
                continue;
            }
            let row_base = i * max_blocks;
            if old_len < bt_len && shadow.as_slice() == &cur[..old_len] {
                for bi in old_len..bt_len {
                    bt_s[row_base + bi] = cur[bi] as i32;
                }
                self.d_block_tables.upload_at_async(
                    (row_base + old_len) * 4,
                    &bt_s[row_base + old_len..row_base + bt_len],
                    &self.stream,
                )?;
                shadow.extend_from_slice(&cur[old_len..]);
                uploaded_bytes += (bt_len - old_len) * 4;
            } else {
                if bt_len > 0 {
                    for (bi, &bid) in cur.iter().enumerate() {
                        bt_s[row_base + bi] = bid as i32;
                    }
                    self.d_block_tables.upload_at_async(
                        row_base * 4,
                        &bt_s[row_base..row_base + bt_len],
                        &self.stream,
                    )?;
                    uploaded_bytes += bt_len * 4;
                }
                shadow.clear();
                shadow.extend_from_slice(cur);
            }
        }
        Ok(uploaded_bytes)
    }

    pub(super) fn sync_dfly_top_g_accepted(
        &mut self,
        ring: usize,
        accepted_row: usize,
        new_len: usize,
    ) -> Result<(), String> {
        if !self.gpu_indexer_enabled || self.dfly.is_none() || ring >= self.dfly_top_g_pos.len() {
            return Ok(());
        }
        let idx_topk = self.cfg().index_topk as i32;
        let pos_i = new_len as i32 - 1;
        if !self.last_step_had_dfly_top_g || accepted_row >= MAX_LOGIT_ROWS || pos_i < idx_topk {
            if pos_i < idx_topk || self.dfly_top_g_pos[ring] >= new_len as i32 {
                self.dfly_top_g_pos[ring] = -1;
            }
            return Ok(());
        }
        let copy_bytes = self.dfly_top_g_stride * 4;
        for d in 0..DFLY_NUM_LAYERS {
            let src_ptr = self.d_dfly_top_g_step.as_device_ptr()
                + ((d * MAX_LOGIT_ROWS + accepted_row) * copy_bytes) as u64;
            let dst_off = (ring * DFLY_NUM_LAYERS + d) * copy_bytes;
            self.d_dfly_top_g
                .copy_from_dev_async(dst_off, src_ptr, copy_bytes, &self.stream)?;
        }
        self.dfly_top_g_pos[ring] = pos_i;
        Ok(())
    }

    pub(super) fn stage_dfly_active_top_g(&mut self, rings: &[usize]) -> Result<bool, String> {
        if !self.gpu_indexer_enabled || rings.is_empty() {
            return Ok(false);
        }
        let n = rings.len().min(4);
        let idx_topk = self.cfg().index_topk as i32;
        let mut any_sparse = false;
        let mut cur_pos = [-1i32; 4];
        for (ri, &ring) in rings[..n].iter().enumerate() {
            let p = self.dfly_top_g_pos.get(ring).copied().unwrap_or(-1);
            if p >= idx_topk {
                cur_pos[ri] = p;
                any_sparse = true;
            }
        }
        if !any_sparse {
            return Ok(false);
        }
        // SAFETY: pinned staging buffer h_dfly_active_top_g_pos holds 64 bytes (16 i32s: 0..4 active, 4..8 GPU shadow).
        let buf = unsafe {
            core::slice::from_raw_parts_mut(self.h_dfly_active_top_g_pos.as_mut_ptr() as *mut i32, 8)
        };
        let mut pos_dirty = false;
        for ri in 0..n {
            if buf[4 + ri] != cur_pos[ri] {
                buf[ri] = cur_pos[ri];
                buf[4 + ri] = cur_pos[ri];
                pos_dirty = true;
            }
        }
        if pos_dirty {
            self.d_dfly_active_top_g_pos
                .upload_async(&buf[..n], &self.stream)?;
        }
        let copy_bytes = self.dfly_top_g_stride * 4;
        for (ri, &ring) in rings[..n].iter().enumerate() {
            if cur_pos[ri] >= idx_topk && ring < self.dfly_top_g_pos.len() {
                for d in 0..DFLY_NUM_LAYERS {
                    let src_ptr = self.d_dfly_top_g.as_device_ptr()
                        + ((ring * DFLY_NUM_LAYERS + d) * copy_bytes) as u64;
                    let dst_off = (d * 4 + ri) * copy_bytes;
                    self.d_dfly_active_top_g.copy_from_dev_async(
                        dst_off,
                        src_ptr,
                        copy_bytes,
                        &self.stream,
                    )?;
                }
            }
        }
        Ok(true)
    }

    pub(super) fn stage_embed_tokens(
        &mut self,
        tokens: &[i32],
        host_slot_base: usize,
    ) -> Result<usize, String> {
        let m = tokens.len();
        if m == 0 {
            return Ok(0);
        }
        if let (Some(ref table), Some(ref mut stage)) =
            (&self.embed_host_table, &mut self.h_embed_stage)
        {
            let row_b = self.embed_row_bytes;
            let vocab = self.weights.manifest.config.vocab;
            let byte_off = host_slot_base
                .checked_mul(row_b)
                .ok_or_else(|| "embed stage offset overflow".to_string())?;
            let byte_len = m
                .checked_mul(row_b)
                .ok_or_else(|| "embed stage len overflow".to_string())?;
            if byte_off + byte_len > stage.as_slice().len() || byte_len > self.d_z_cpu.bytes() {
                return Err(format!(
                    "embed stage overflow slot_base={host_slot_base} m={m} row_b={row_b}"
                ));
            }
            {
                let dst = &mut stage.as_mut_slice()[byte_off..byte_off + byte_len];
                for (i, &tok) in tokens.iter().enumerate() {
                    if tok < 0 || (tok as usize) >= vocab {
                        return Err(format!("token id {tok} out of vocab range 0..{vocab}"));
                    }
                    let src_off = (tok as usize) * row_b;
                    dst[i * row_b..(i + 1) * row_b]
                        .copy_from_slice(&table[src_off..src_off + row_b]);
                }
            }
            self.d_z_cpu.upload_async(
                &stage.as_slice()[byte_off..byte_off + byte_len],
                &self.stream,
            )?;
            Ok(byte_len)
        } else {
            // SAFETY: h_ids holds at least max_chunk >= m i32 elements.
            let ids_s = unsafe {
                core::slice::from_raw_parts_mut(self.h_ids.as_mut_ptr() as *mut i32, m)
            };
            ids_s.copy_from_slice(tokens);
            self.d_ids.upload_async(ids_s, &self.stream)?;
            Ok(m * 4)
        }
    }

    pub(super) fn prefetch_engram_host(
        &mut self,
        step: &BatchTokenStep<'_>,
        il: usize,
    ) -> Result<bool, String> {
        let (Some(ref eng), Some(mo)) = (&self.engram, self.engram_layer_map[il]) else {
            return Ok(false);
        };
        let ecfg = &self.weights.manifest.engram;
        let m = step.tokens.len();
        let raw_dst = &mut self.h_eng_raw.as_mut_slice()[..m * ENGRAM_COLS * ENGRAM_ROW_BYTES];
        let val_dst = &mut self.h_eng_valid.as_mut_slice()[..m * ENGRAM_COLS];
        if m == 1 {
            let pos = step.positions[0] as usize;
            engram_hash(
                ecfg,
                mo,
                step.tok_histories[0],
                pos,
                pos + 1,
                &mut self.scratch_row_ids,
                val_dst,
            );
            eng.reader.fetch_raw(&self.scratch_row_ids, raw_dst)?;
        } else {
            self.scratch_eng_pos_u32.clear();
            self.scratch_eng_pos_u32.reserve(m);
            for &p in step.positions {
                self.scratch_eng_pos_u32.push(p as u32);
            }
            self.scratch_eng_row_ids.resize(m * ENGRAM_COLS, 0);
            engram_hash_batch(
                ecfg,
                mo,
                step.tok_histories,
                &self.scratch_eng_pos_u32,
                &mut self.scratch_eng_row_ids,
                val_dst,
            );
            fetch_engram_raw_parallel(&eng.reader, &self.scratch_eng_row_ids, raw_dst, 8)?;
        }
        Ok(true)
    }
}
