use std::ffi::c_void;
use std::time::Instant;

use ti_cuda::ffi::CUdeviceptr;
use ti_kv::SeqKvState;
use ti_sched::{LogitRow, SamplingParams};

use crate::gguf::config::{
    hy4g_decode_graph_eligible, hy4g_decode_graph_key, hy4g_greedy_argmax_batch_eligible,
};
use crate::gguf::ptx::{
    Hy4gCompactLogitsScratchLayout, Hy4gCompactTopK64Wire, Hy4gHist1024ScratchLayout,
    Hy4gHist1024Wire,
};
use crate::gpu_runtime::{BatchTokenStep, MAX_LOGIT_ROWS};

use super::init::align_up;
use super::ops::needs_q8_1_linear;
use super::{
    Hy4GgufDecodeGraphSet, Hy4GgufRuntime, HY4G_CUBLAS_MIN_M, HY4G_MAX_BATCH, HY4G_SPLIT_KV_MAX,
};

impl Hy4GgufRuntime {
    fn upload_block_tables_dirty(
        &mut self,
        rows: &[&[u32]],
        max_blocks: usize,
    ) -> Result<(), String> {
        let bt_rows = rows.len();
        if bt_rows > self.bt_cap_rows {
            return Err(format!(
                "bt_rows {bt_rows} exceeds bt_cap_rows {}",
                self.bt_cap_rows
            ));
        }
        // SAFETY: h_block_tables holds bt_cap_rows * max_blocks i32 elements.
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
            let row_base = i * max_blocks;
            for (bi, &bid) in cur.iter().enumerate() {
                bt_s[row_base + bi] = bid as i32;
            }
            if bt_len > 0 {
                self.d_block_tables.upload_at_async(
                    row_base * 4,
                    &bt_s[row_base..row_base + bt_len],
                    &self.stream,
                )?;
            }
            shadow.clear();
            shadow.extend_from_slice(cur);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_layer_attn_gpu(
        &self,
        il: usize,
        x_sub: CUdeviceptr,
        pos_sub: CUdeviceptr,
        phys_dsa_sub: CUdeviceptr,
        phys_swa_sub: CUdeviceptr,
        rings_sub: CUdeviceptr,
        sl_sub: CUdeviceptr,
        m: usize,
        sub_max_pos: i32,
        sub_max_seq_len: usize,
        max_g_override: Option<usize>,
    ) -> Result<bool, String> {
        let layer = self.layers[il];
        self.launch_hc_pre(
            &layer.attn_hc,
            x_sub,
            2 * self.cfg.hc_mult,
            self.d_cur.as_device_ptr(),
            self.d_post.as_device_ptr(),
            m,
        )?;
        let need_cur_q8 = (m < HY4G_CUBLAS_MIN_M || self.cublas.is_none())
            && (needs_q8_1_linear(layer.q_a.ty)
                || needs_q8_1_linear(layer.kv_a.ty)
                || needs_q8_1_linear(layer.linear_gate.ty)
                || layer.idx.is_some_and(|ix| {
                    needs_q8_1_linear(ix.attn_k.ty) || needs_q8_1_linear(ix.proj.ty)
                }));
        let cur_q8_opt = if need_cur_q8 {
            self.kernels.gguf.quantize_q8_1(
                self.d_cur.as_device_ptr(),
                self.d_q8_act.as_device_ptr(),
                m,
                self.cfg.hidden,
                &self.stream,
            )?;
            Some(self.d_q8_act.as_device_ptr())
        } else {
            None
        };

        self.launch_linear_f32(
            &layer.q_a,
            self.d_cur.as_device_ptr(),
            cur_q8_opt,
            false,
            self.d_q_a.as_device_ptr(),
            m,
            &self.stream,
        )?;
        let cur_f16_ready = m >= HY4G_CUBLAS_MIN_M
            && self.cublas.is_some()
            && layer.q_a.rows.saturating_mul(layer.q_a.cols) <= self.max_w_f16_elems;
        self.launch_linear_f32(
            &layer.kv_a,
            self.d_cur.as_device_ptr(),
            cur_q8_opt,
            cur_f16_ready,
            self.d_kv_a.as_device_ptr(),
            m,
            &self.stream,
        )?;
        self.launch_linear_f32(
            &layer.linear_gate,
            self.d_cur.as_device_ptr(),
            cur_q8_opt,
            cur_f16_ready,
            self.d_gate.as_device_ptr(),
            m,
            &self.stream,
        )?;

        self.launch_rmsnorm(
            self.d_q_a.as_device_ptr(),
            layer.q_a_norm_ptr,
            self.d_qr.as_device_ptr(),
            self.cfg.q_lora,
            m,
            self.cfg.rms_eps,
            &self.stream,
        )?;

        let use_sparse = if let Some(ref idx_dev) = layer.idx {
            self.launch_indexer_and_select(
                idx_dev,
                self.d_cur.as_device_ptr(),
                cur_q8_opt,
                self.d_qr.as_device_ptr(),
                pos_sub,
                phys_dsa_sub,
                rings_sub,
                self.d_block_tables.as_device_ptr(),
                m,
                sub_max_pos,
                layer.theta,
                max_g_override,
            )?
        } else {
            false
        };

        self.launch_linear_f32(
            &layer.q_b,
            self.d_qr.as_device_ptr(),
            None,
            false,
            self.d_q_b.as_device_ptr(),
            m,
            &self.stream,
        )?;
        self.kernels.gguf.mla_prep_q(
            layer.k_b.ty,
            self.d_q_b.as_device_ptr(),
            layer.k_b.ptr,
            pos_sub,
            self.d_qa.as_device_ptr(),
            m,
            layer.nh,
            self.cfg.qk_nope,
            self.cfg.kv_lora,
            layer.theta,
            &self.stream,
        )?;

        let phys_dev = if layer.is_swa {
            phys_swa_sub
        } else {
            phys_dsa_sub
        };
        let bt_or_rings = if layer.is_swa {
            rings_sub
        } else {
            self.d_block_tables.as_device_ptr()
        };
        self.launch_kv_write(
            &layer,
            self.d_kv_a.as_device_ptr(),
            phys_dev,
            pos_sub,
            m,
        )?;
        self.launch_mla_paged_attn_at(
            &layer,
            self.d_qa.as_device_ptr(),
            self.d_ctx.as_device_ptr(),
            bt_or_rings,
            sl_sub,
            m,
            sub_max_seq_len,
            use_sparse,
        )?;
        self.kernels.gguf.mla_vup_gate(
            layer.v_b.ty,
            self.d_ctx.as_device_ptr(),
            layer.v_b.ptr,
            self.d_gate.as_device_ptr(),
            self.d_q_b.as_device_ptr(),
            m,
            layer.nh,
            self.cfg.v_head,
            self.cfg.kv_lora,
            &self.stream,
        )?;
        self.launch_linear_f32(
            &layer.o_proj,
            self.d_q_b.as_device_ptr(),
            None,
            false,
            self.d_o_proj.as_device_ptr(),
            m,
            &self.stream,
        )?;
        self.launch_hc_post(
            self.d_o_proj.as_device_ptr(),
            0,
            layer.post_attn_norm_ptr,
            x_sub,
            self.d_post.as_device_ptr(),
            m,
        )?;
        Ok(use_sparse)
    }

    fn copy_dfly_top_g_for_sub(
        &mut self,
        dfly_slot: usize,
        logit_rows: &[usize],
        sub0: usize,
        sub1: usize,
    ) -> Result<(), String> {
        let copy_bytes = self.dfly_top_g_stride * 4;
        for (emit_i, &lr) in logit_rows.iter().enumerate() {
            if lr >= sub0 && lr < sub1 {
                let local_r = lr - sub0;
                let src_ptr = self.d_idx_top_g.as_device_ptr() + (local_r * copy_bytes) as u64;
                let dst_off = (dfly_slot * MAX_LOGIT_ROWS + emit_i) * copy_bytes;
                self.d_dfly_top_g_step.copy_from_dev_async(
                    dst_off,
                    src_ptr,
                    copy_bytes,
                    &self.stream,
                )?;
                self.last_step_had_dfly_top_g = true;
            }
        }
        Ok(())
    }

    fn run_batch_trunk_and_head(&mut self, batch: &BatchTokenStep<'_>) -> Result<usize, String> {
        let total_m = batch.tokens.len();
        if total_m == 0 {
            return Ok(0);
        }
        if total_m > self.max_chunk {
            return Err(format!(
                "Hy4GgufRuntime::step_batch m={total_m} > max_chunk={}",
                self.max_chunk
            ));
        }
        if batch.positions.len() != total_m
            || batch.tok_histories.len() != total_m
            || batch.seq_states.len() != total_m
            || batch.phys_slots.len() != total_m
        {
            return Err("Hy4GgufRuntime::step_batch input slice length mismatch".to_string());
        }
        let n_emit = batch.logit_rows.len();
        if n_emit > MAX_LOGIT_ROWS {
            return Err(format!(
                "Hy4GgufRuntime::step_batch n_emit={n_emit} > MAX_LOGIT_ROWS={MAX_LOGIT_ROWS}"
            ));
        }
        for &lr in batch.logit_rows {
            if lr >= total_m {
                return Err(format!("logit_row {lr} >= total_m {total_m}"));
            }
        }

        let t_step = Instant::now();
        self.vcache.advance_step();
        self.last_step_had_dfly_top_g = false;

        if self.batch_proj_scales.is_empty() && self.default_proj_scale != 0.0 {
            let scales = vec![self.default_proj_scale; total_m];
            self.set_batch_proj_scales(&scales)?;
        }
        if self.batch_steer_strengths.is_empty() && self.default_steer_strength != 0.0 {
            let strengths = vec![self.default_steer_strength; total_m];
            self.set_batch_steer_strengths(&strengths)?;
        }

        let hc_d = self.cfg.hc_mult * self.cfg.hidden;
        let max_blocks = self.kv_pool.max_dsa_blocks;
        let sub_cap = HY4G_MAX_BATCH.min(self.max_chunk);
        let x_dev = self.d_x.as_device_ptr();

        {
            // SAFETY: pinned staging buffers hold >= max_chunk i32s >= total_m and are disjoint allocations.
            let (pos_s, phys_dsa_s, phys_swa_s, rings_s, sl_s) = unsafe {
                (
                    core::slice::from_raw_parts_mut(self.h_pos.as_mut_ptr() as *mut i32, total_m),
                    core::slice::from_raw_parts_mut(
                        self.h_phys_dsa.as_mut_ptr() as *mut i32,
                        total_m,
                    ),
                    core::slice::from_raw_parts_mut(
                        self.h_phys_swa.as_mut_ptr() as *mut i32,
                        total_m,
                    ),
                    core::slice::from_raw_parts_mut(
                        self.h_swa_rings.as_mut_ptr() as *mut i32,
                        total_m,
                    ),
                    core::slice::from_raw_parts_mut(
                        self.h_seq_lens.as_mut_ptr() as *mut i32,
                        total_m,
                    ),
                )
            };
            for i in 0..total_m {
                let p = batch.positions[i];
                let sl = (p + 1).max(1) as usize;
                pos_s[i] = p;
                phys_dsa_s[i] = batch.phys_slots[i].0 as i32;
                phys_swa_s[i] = batch.phys_slots[i].1 as i32;
                rings_s[i] = batch.seq_states[i].swa_ring_id as i32;
                sl_s[i] = sl as i32;
            }
            self.d_pos.upload_at_async(0, pos_s, &self.stream)?;
            self.d_phys_dsa
                .upload_at_async(0, phys_dsa_s, &self.stream)?;
            self.d_phys_swa
                .upload_at_async(0, phys_swa_s, &self.stream)?;
            self.d_swa_rings
                .upload_at_async(0, rings_s, &self.stream)?;
            self.d_seq_lens.upload_at_async(0, sl_s, &self.stream)?;
        }

        self.stage_and_embed_hc(batch.tokens, x_dev)?;

        let mut dfly_kv_layers = [usize::MAX; 5];
        let mut n_dfly_kv = 0usize;
        if let Some(ref d) = self.dfly {
            for (slot, &tl) in d.cfg.target_kv_layers.iter().take(5).enumerate() {
                dfly_kv_layers[slot] = tl;
                n_dfly_kv = slot + 1;
            }
        }

        let mut bt_rows: Vec<&[u32]> = Vec::with_capacity(sub_cap);
        let mut step_min_pos = i32::MAX;
        let mut step_max_pos = 0i32;
        let mut step_max_seq_len = 1usize;
        let mut step_has_same_ring_dup = false;
        let mut step_seen_rings_mask = 0u64;
        for i in 0..total_m {
            let p = batch.positions[i];
            if p < step_min_pos {
                step_min_pos = p;
            }
            if p > step_max_pos {
                step_max_pos = p;
            }
            let sl = (p + 1).max(1) as usize;
            if sl > step_max_seq_len {
                step_max_seq_len = sl;
            }
            let rid = batch.seq_states[i].swa_ring_id;
            if rid < 64 {
                let bit = 1u64 << rid;
                if (step_seen_rings_mask & bit) != 0 {
                    step_has_same_ring_dup = true;
                }
                step_seen_rings_mask |= bit;
            } else if total_m > 1 {
                step_has_same_ring_dup = true;
            }
        }
        let step_swa_headroom = self.swa_ring_cap.saturating_sub(self.cfg.sliding_window);
        let step_pos_span = if step_max_pos >= step_min_pos {
            (step_max_pos - step_min_pos) as usize
        } else {
            0
        };
        let step_swa_wrap_conflict = self.kv_pool.n_swa_layers > 0
            && step_has_same_ring_dup
            && step_max_pos >= self.swa_ring_cap as i32
            && step_pos_span >= step_swa_headroom;

        let use_decode_graph = hy4g_decode_graph_eligible(
            self.use_cuda_graphs,
            total_m,
            total_m,
            sub_cap,
            step_swa_wrap_conflict,
            self.batch_has_nonzero_proj_scale,
            self.batch_has_nonzero_steer,
        );

        if use_decode_graph {
            let graph_key = hy4g_decode_graph_key(
                total_m,
                step_max_pos,
                step_max_seq_len,
                self.cfg.sliding_window,
                self.gpu_indexer_enabled,
                self.cfg.idx_topk,
                self.cfg.idx_kpool,
                self.idx_max_g,
                HY4G_SPLIT_KV_MAX,
            );
            let max_g_override = if graph_key.use_sparse && graph_key.idx_max_g_bucket > 0 {
                Some(graph_key.idx_max_g_bucket)
            } else {
                None
            };
            let has_graph_ready = self.decode_graphs.get(&graph_key).is_some();
            let n_layers = self.cfg.n_layers;
            let mut capture_set = if has_graph_ready {
                None
            } else {
                Some(Hy4GgufDecodeGraphSet {
                    attn_or_dense: Vec::with_capacity(n_layers),
                    moe_part_a: Vec::with_capacity(n_layers),
                    moe_part_b: Vec::with_capacity(n_layers),
                    moe_part_c: Vec::with_capacity(n_layers),
                })
            };

            bt_rows.clear();
            for s in batch.seq_states {
                bt_rows.push(s.block_table.as_slice());
            }
            self.upload_block_tables_dirty(&bt_rows, max_blocks)?;

            let pos_dev = self.d_pos.as_device_ptr();
            let phys_dsa_dev = self.d_phys_dsa.as_device_ptr();
            let phys_swa_dev = self.d_phys_swa.as_device_ptr();
            let rings_dev = self.d_swa_rings.as_device_ptr();
            let sl_dev = self.d_seq_lens.as_device_ptr();

            for il in 0..n_layers {
                let layer = self.layers[il];
                let dfly_slot = dfly_kv_layers[..n_dfly_kv].iter().position(|&tl| tl == il);
                self.launch_engram_layer(il, x_dev, batch.positions, batch.tok_histories)?;
                let layer_use_sparse = layer.idx.is_some() && graph_key.use_sparse;

                let t_attn = Instant::now();
                if let Some(ml) = layer.moe_layer_idx {
                    if has_graph_ready {
                        self.decode_graphs
                            .peek(&graph_key)
                            .and_then(|gs| gs.moe_part_a[il].as_ref())
                            .ok_or_else(|| format!("missing hy4g moe_part_a graph layer={il}"))?
                            .launch(&self.stream)?;
                    } else if let Some(ref mut cs) = capture_set {
                        let g = self.stream.capture_graph(|_| {
                            let _ = self.launch_layer_attn_gpu(
                                il,
                                x_dev,
                                pos_dev,
                                phys_dsa_dev,
                                phys_swa_dev,
                                rings_dev,
                                sl_dev,
                                total_m,
                                step_max_pos,
                                step_max_seq_len,
                                max_g_override,
                            )?;
                            self.launch_layer_moe_part_a_gpu(il, x_dev, total_m, 0u64, 0.0f32)
                        })?;
                        g.launch(&self.stream)?;
                        cs.attn_or_dense.push(None);
                        cs.moe_part_a.push(Some(g));
                    }
                    if layer_use_sparse {
                        if let Some(d_slot) = dfly_slot {
                            self.copy_dfly_top_g_for_sub(d_slot, batch.logit_rows, 0, total_m)?;
                        }
                    }
                    let attn_us = t_attn.elapsed().as_micros() as u64;
                    self.last_profile.attn_router_us =
                        self.last_profile.attn_router_us.saturating_add(attn_us);
                    self.telemetry.kv_attn_us = self.telemetry.kv_attn_us.saturating_add(attn_us);

                    self.launch_layer_moe_d2h_async(total_m)?;
                    if has_graph_ready {
                        self.decode_graphs
                            .peek(&graph_key)
                            .and_then(|gs| gs.moe_part_b[il].as_ref())
                            .ok_or_else(|| format!("missing hy4g moe_part_b graph layer={il}"))?
                            .launch(&self.stream)?;
                    } else if let Some(ref mut cs) = capture_set {
                        let g = self
                            .stream
                            .capture_graph(|_| self.launch_layer_moe_part_b_shared_gpu(il, total_m))?;
                        g.launch(&self.stream)?;
                        cs.moe_part_b.push(Some(g));
                    }

                    self.finish_layer_moe_routed_host(il, ml, total_m)?;

                    if has_graph_ready {
                        self.decode_graphs
                            .peek(&graph_key)
                            .and_then(|gs| gs.moe_part_c[il].as_ref())
                            .ok_or_else(|| format!("missing hy4g moe_part_c graph layer={il}"))?
                            .launch(&self.stream)?;
                    } else if let Some(ref mut cs) = capture_set {
                        let g = self.stream.capture_graph(|_| {
                            self.launch_layer_moe_part_c_gpu(il, x_dev, total_m)
                        })?;
                        g.launch(&self.stream)?;
                        cs.moe_part_c.push(Some(g));
                    }
                    self.promote_missed_experts_if_enabled(il, ml)?;
                } else {
                    if has_graph_ready {
                        self.decode_graphs
                            .peek(&graph_key)
                            .and_then(|gs| gs.attn_or_dense[il].as_ref())
                            .ok_or_else(|| format!("missing hy4g attn_or_dense graph layer={il}"))?
                            .launch(&self.stream)?;
                    } else if let Some(ref mut cs) = capture_set {
                        let g = self.stream.capture_graph(|_| {
                            let _ = self.launch_layer_attn_gpu(
                                il,
                                x_dev,
                                pos_dev,
                                phys_dsa_dev,
                                phys_swa_dev,
                                rings_dev,
                                sl_dev,
                                total_m,
                                step_max_pos,
                                step_max_seq_len,
                                max_g_override,
                            )?;
                            self.launch_layer_dense_ffn(il, x_dev, total_m)
                        })?;
                        g.launch(&self.stream)?;
                        cs.attn_or_dense.push(Some(g));
                        cs.moe_part_a.push(None);
                        cs.moe_part_b.push(None);
                        cs.moe_part_c.push(None);
                    }
                    if layer_use_sparse {
                        if let Some(d_slot) = dfly_slot {
                            self.copy_dfly_top_g_for_sub(d_slot, batch.logit_rows, 0, total_m)?;
                        }
                    }
                    let attn_us = t_attn.elapsed().as_micros() as u64;
                    self.last_profile.attn_router_us =
                        self.last_profile.attn_router_us.saturating_add(attn_us);
                    self.telemetry.kv_attn_us = self.telemetry.kv_attn_us.saturating_add(attn_us);
                }
            }

            if let Some(cs) = capture_set {
                self.decode_graphs
                    .insert_synced(graph_key, cs, &self.stream)?;
                self.decode_graph_captures = self.decode_graph_captures.saturating_add(1);
            } else {
                self.decode_graph_hits = self.decode_graph_hits.saturating_add(1);
            }
        } else {
            for il in 0..self.cfg.n_layers {
                let layer = self.layers[il];
                let dfly_slot = dfly_kv_layers[..n_dfly_kv].iter().position(|&tl| tl == il);

                let mut sub0 = 0usize;
                while sub0 < total_m {
                    let sub1 = (sub0 + sub_cap).min(total_m);
                    let m = sub1 - sub0;
                    let sub_pos = &batch.positions[sub0..sub1];
                    let sub_hist = &batch.tok_histories[sub0..sub1];
                    let sub_seqs = &batch.seq_states[sub0..sub1];

                    let x_sub = x_dev + (sub0 * hc_d * 4) as u64;
                    let pos_sub = self.d_pos.as_device_ptr() + (sub0 * 4) as u64;
                    let phys_dsa_sub = self.d_phys_dsa.as_device_ptr() + (sub0 * 4) as u64;
                    let phys_swa_sub = self.d_phys_swa.as_device_ptr() + (sub0 * 4) as u64;
                    let rings_sub = self.d_swa_rings.as_device_ptr() + (sub0 * 4) as u64;
                    let sl_sub = self.d_seq_lens.as_device_ptr() + (sub0 * 4) as u64;

                    let mut sub_min_pos = i32::MAX;
                    let mut sub_max_pos = 0i32;
                    let mut sub_max_seq_len = 1usize;
                    let mut sub_has_same_ring_dup = false;
                    let mut seen_rings_mask = 0u64;
                    for i in 0..m {
                        let p = sub_pos[i];
                        if p < sub_min_pos {
                            sub_min_pos = p;
                        }
                        if p > sub_max_pos {
                            sub_max_pos = p;
                        }
                        let sl = (p + 1).max(1) as usize;
                        if sl > sub_max_seq_len {
                            sub_max_seq_len = sl;
                        }
                        let rid = sub_seqs[i].swa_ring_id;
                        if rid < 64 {
                            let bit = 1u64 << rid;
                            if (seen_rings_mask & bit) != 0 {
                                sub_has_same_ring_dup = true;
                            }
                            seen_rings_mask |= bit;
                        } else if m > 1 {
                            sub_has_same_ring_dup = true;
                        }
                    }

                    if !layer.is_swa {
                        bt_rows.clear();
                        for s in sub_seqs {
                            bt_rows.push(s.block_table.as_slice());
                        }
                        self.upload_block_tables_dirty(&bt_rows, max_blocks)?;
                    }

                    self.launch_engram_layer(il, x_sub, sub_pos, sub_hist)?;

                    let t_attn = Instant::now();
                    let swa_headroom = self.swa_ring_cap.saturating_sub(self.cfg.sliding_window);
                    let pos_span = if sub_max_pos >= sub_min_pos {
                        (sub_max_pos - sub_min_pos) as usize
                    } else {
                        0
                    };
                    let swa_wrap_conflict = layer.is_swa
                        && sub_has_same_ring_dup
                        && sub_max_pos >= self.swa_ring_cap as i32
                        && pos_span >= swa_headroom;
                    let use_sparse = if swa_wrap_conflict {
                        self.launch_hc_pre(
                            &layer.attn_hc,
                            x_sub,
                            2 * self.cfg.hc_mult,
                            self.d_cur.as_device_ptr(),
                            self.d_post.as_device_ptr(),
                            m,
                        )?;
                        let need_cur_q8 = (m < HY4G_CUBLAS_MIN_M || self.cublas.is_none())
                            && (needs_q8_1_linear(layer.q_a.ty)
                                || needs_q8_1_linear(layer.kv_a.ty)
                                || needs_q8_1_linear(layer.linear_gate.ty));
                        let cur_q8_opt = if need_cur_q8 {
                            self.kernels.gguf.quantize_q8_1(
                                self.d_cur.as_device_ptr(),
                                self.d_q8_act.as_device_ptr(),
                                m,
                                self.cfg.hidden,
                                &self.stream,
                            )?;
                            Some(self.d_q8_act.as_device_ptr())
                        } else {
                            None
                        };
                        self.launch_linear_f32(
                            &layer.q_a,
                            self.d_cur.as_device_ptr(),
                            cur_q8_opt,
                            false,
                            self.d_q_a.as_device_ptr(),
                            m,
                            &self.stream,
                        )?;
                        let cur_f16_ready = m >= HY4G_CUBLAS_MIN_M
                            && self.cublas.is_some()
                            && layer.q_a.rows.saturating_mul(layer.q_a.cols)
                                <= self.max_w_f16_elems;
                        self.launch_linear_f32(
                            &layer.kv_a,
                            self.d_cur.as_device_ptr(),
                            cur_q8_opt,
                            cur_f16_ready,
                            self.d_kv_a.as_device_ptr(),
                            m,
                            &self.stream,
                        )?;
                        self.launch_linear_f32(
                            &layer.linear_gate,
                            self.d_cur.as_device_ptr(),
                            cur_q8_opt,
                            cur_f16_ready,
                            self.d_gate.as_device_ptr(),
                            m,
                            &self.stream,
                        )?;
                        self.launch_rmsnorm(
                            self.d_q_a.as_device_ptr(),
                            layer.q_a_norm_ptr,
                            self.d_qr.as_device_ptr(),
                            self.cfg.q_lora,
                            m,
                            self.cfg.rms_eps,
                            &self.stream,
                        )?;
                        self.launch_linear_f32(
                            &layer.q_b,
                            self.d_qr.as_device_ptr(),
                            None,
                            false,
                            self.d_q_b.as_device_ptr(),
                            m,
                            &self.stream,
                        )?;
                        self.kernels.gguf.mla_prep_q(
                            layer.k_b.ty,
                            self.d_q_b.as_device_ptr(),
                            layer.k_b.ptr,
                            pos_sub,
                            self.d_qa.as_device_ptr(),
                            m,
                            layer.nh,
                            self.cfg.qk_nope,
                            self.cfg.kv_lora,
                            layer.theta,
                            &self.stream,
                        )?;
                        let kv_row_bytes = (self.cfg.kv_lora + self.cfg.qk_rope) * 4;
                        let qa_tok_bytes = layer.nh * kv_row_bytes;
                        let ctx_tok_bytes = layer.nh * self.cfg.kv_lora * 4;
                        for ti in 0..m {
                            let sl_ti = (sub_pos[ti] + 1).max(1) as usize;
                            self.launch_kv_write(
                                &layer,
                                self.d_kv_a.as_device_ptr() + (ti * kv_row_bytes) as u64,
                                phys_swa_sub + (ti * 4) as u64,
                                pos_sub + (ti * 4) as u64,
                                1,
                            )?;
                            self.launch_mla_paged_attn_at(
                                &layer,
                                self.d_qa.as_device_ptr() + (ti * qa_tok_bytes) as u64,
                                self.d_ctx.as_device_ptr() + (ti * ctx_tok_bytes) as u64,
                                rings_sub + (ti * 4) as u64,
                                sl_sub + (ti * 4) as u64,
                                1,
                                sl_ti,
                                false,
                            )?;
                        }
                        self.kernels.gguf.mla_vup_gate(
                            layer.v_b.ty,
                            self.d_ctx.as_device_ptr(),
                            layer.v_b.ptr,
                            self.d_gate.as_device_ptr(),
                            self.d_q_b.as_device_ptr(),
                            m,
                            layer.nh,
                            self.cfg.v_head,
                            self.cfg.kv_lora,
                            &self.stream,
                        )?;
                        self.launch_linear_f32(
                            &layer.o_proj,
                            self.d_q_b.as_device_ptr(),
                            None,
                            false,
                            self.d_o_proj.as_device_ptr(),
                            m,
                            &self.stream,
                        )?;
                        self.launch_hc_post(
                            self.d_o_proj.as_device_ptr(),
                            0,
                            layer.post_attn_norm_ptr,
                            x_sub,
                            self.d_post.as_device_ptr(),
                            m,
                        )?;
                        false
                    } else {
                        self.launch_layer_attn_gpu(
                            il,
                            x_sub,
                            pos_sub,
                            phys_dsa_sub,
                            phys_swa_sub,
                            rings_sub,
                            sl_sub,
                            m,
                            sub_max_pos,
                            sub_max_seq_len,
                            None,
                        )?
                    };
                    if use_sparse {
                        if let Some(d_slot) = dfly_slot {
                            self.copy_dfly_top_g_for_sub(d_slot, batch.logit_rows, sub0, sub1)?;
                        }
                    }
                    let attn_us = t_attn.elapsed().as_micros() as u64;
                    self.last_profile.attn_router_us =
                        self.last_profile.attn_router_us.saturating_add(attn_us);
                    self.telemetry.kv_attn_us = self.telemetry.kv_attn_us.saturating_add(attn_us);

                    sub0 = sub1;
                }

                if layer.moe_layer_idx.is_some() {
                    self.launch_layer_moe_ffn(il, x_dev, total_m)?;
                } else {
                    let mut f_sub0 = 0usize;
                    while f_sub0 < total_m {
                        let f_sub1 = (f_sub0 + sub_cap).min(total_m);
                        let fm = f_sub1 - f_sub0;
                        let x_sub = x_dev + (f_sub0 * hc_d * 4) as u64;
                        self.launch_layer_dense_ffn(il, x_sub, fm)?;
                        f_sub0 = f_sub1;
                    }
                }

                self.launch_ortho_proj_layer(il, x_dev, total_m)?;
            }
        }

        let row_bytes = hc_d * 4;
        let emit_written = batch.logit_rows.len();
        for (emit_i, &lr) in batch.logit_rows.iter().enumerate() {
            let src_ptr = x_dev + (lr * row_bytes) as u64;
            let dst_off = emit_i * row_bytes;
            self.d_x_logits
                .copy_from_dev_async(dst_off, src_ptr, row_bytes, &self.stream)?;
        }

        if emit_written > 0 {
            let t_head = Instant::now();
            self.launch_hc_pre(
                &self.head.hc_head,
                self.d_x_logits.as_device_ptr(),
                self.cfg.hc_mult,
                self.d_cur.as_device_ptr(),
                self.d_post.as_device_ptr(),
                emit_written,
            )?;

            if let Some(ref mut dfly) = self.dfly {
                let d_bytes = self.cfg.hidden * 4;
                dfly.d_target_h_step.copy_from_dev_async(
                    0,
                    self.d_cur.as_device_ptr(),
                    emit_written * d_bytes,
                    &self.stream,
                )?;
                for (ei, &lr) in batch.logit_rows.iter().enumerate() {
                    let ring = batch.seq_states[lr].swa_ring_id;
                    if ring < dfly.has_hidden.len() {
                        let src_ptr = self.d_cur.as_device_ptr() + (ei * d_bytes) as u64;
                        dfly.d_target_h.copy_from_dev_async(
                            ring * d_bytes,
                            src_ptr,
                            d_bytes,
                            &self.stream,
                        )?;
                        dfly.has_hidden[ring] = true;
                    }
                }
            }

            self.launch_linear_f32(
                &self.head.lm_head,
                self.d_cur.as_device_ptr(),
                None,
                false,
                self.d_logits.as_device_ptr(),
                emit_written,
                &self.stream,
            )?;
            let head_us = t_head.elapsed().as_micros() as u64;
            self.last_profile.head_us = self.last_profile.head_us.saturating_add(head_us);
            self.telemetry.gpu_trunk_us = self.telemetry.gpu_trunk_us.saturating_add(head_us);
        }

        self.last_profile.vcache_slots = self.vcache.total_slot_count() as u64;
        self.last_profile.vcache_promotes_total = self.vcache.promotes;
        self.total_profile.add_assign(&self.last_profile);
        self.last_step_m = total_m;
        self.last_step_ms = t_step.elapsed().as_secs_f32() * 1000.0;
        Ok(emit_written)
    }

    pub fn step_batch(&mut self, batch: &BatchTokenStep<'_>) -> Result<Vec<f32>, String> {
        let n_emit = self.run_batch_trunk_and_head(batch)?;
        if n_emit == 0 {
            return Ok(Vec::new());
        }
        let total = n_emit * self.cfg.vocab;
        let mut out = vec![0.0f32; total];
        self.d_logits
            .download_at_async(0, &mut out, &self.stream)?;
        self.stream.synchronize()?;
        Ok(out)
    }

    pub fn download_last_full_logits_row(&self, row: usize) -> Result<Vec<f32>, String> {
        if row >= MAX_LOGIT_ROWS {
            return Err(format!(
                "download_last_full_logits_row row={row} >= MAX_LOGIT_ROWS={MAX_LOGIT_ROWS}"
            ));
        }
        let v = self.cfg.vocab;
        let mut out = vec![0.0f32; v];
        self.d_logits
            .download_at_async(row * v * 4, &mut out, &self.stream)?;
        self.stream.synchronize()?;
        Ok(out)
    }

    pub fn argmax_gpu(&mut self, m: usize) -> Result<Vec<i32>, String> {
        if m == 0 || m > MAX_LOGIT_ROWS {
            return Err(format!("argmax_gpu m={m} out of 1..={MAX_LOGIT_ROWS}"));
        }
        self.kernels.gguf.argmax_f32(
            self.d_logits.as_device_ptr(),
            self.d_argmax.as_device_ptr(),
            0,
            self.cfg.vocab,
            m,
            &self.stream,
        )?;
        // SAFETY: h_argmax holds at least MAX_LOGIT_ROWS i32 elements >= m.
        let h_ids = unsafe {
            core::slice::from_raw_parts_mut(self.h_argmax.as_mut_ptr() as *mut i32, m)
        };
        self.d_argmax.download_at_async(0, h_ids, &self.stream)?;
        self.stream.synchronize()?;
        Ok(h_ids.to_vec())
    }

    pub fn step_batch_compact(
        &mut self,
        batch: &BatchTokenStep<'_>,
        row_margins: &[f32],
        row_min_counts: &[usize],
    ) -> Result<Vec<LogitRow>, String> {
        let def_s = SamplingParams::default();
        let refs: Vec<&SamplingParams> = vec![&def_s; batch.logit_rows.len()];
        self.step_batch_compact_with_z(batch, row_margins, row_min_counts, &refs)
    }

    pub fn step_batch_compact_with_z(
        &mut self,
        batch: &BatchTokenStep<'_>,
        row_margins: &[f32],
        row_min_counts: &[usize],
        row_sampling: &[&SamplingParams],
    ) -> Result<Vec<LogitRow>, String> {
        let n_emit = self.run_batch_trunk_and_head(batch)?;
        if n_emit == 0 {
            return Ok(Vec::new());
        }
        let v = self.cfg.vocab;
        if hy4g_greedy_argmax_batch_eligible(
            self.gpu_greedy_argmax,
            n_emit,
            row_sampling,
            row_min_counts,
        ) {
            let ids = self.argmax_gpu(n_emit)?;
            let mut out = Vec::with_capacity(n_emit);
            for &id in &ids {
                if id < 0 || (id as usize) >= v {
                    return Err(format!(
                        "Hy4GgufRuntime greedy argmax id {id} out of vocab range 0..{v}"
                    ));
                }
                out.push(LogitRow::Compact(vec![(id as usize, 0.0f32)]));
            }
            return Ok(out);
        }
        let mut inv_temps = vec![1.0f32; n_emit];
        let mut top_ps = vec![1.0f32; n_emit];
        let mut top_ks = vec![0u32; n_emit];
        for i in 0..n_emit {
            let sp = row_sampling.get(i).copied();
            if let Some(p) = sp {
                inv_temps[i] = if p.temperature > 1e-6 {
                    1.0 / p.temperature
                } else {
                    1.0
                };
                top_ps[i] = p.top_p.clamp(0.0, 1.0);
                top_ks[i] = p.top_k as u32;
            }
        }

        let base = self.d_compact_scratch.as_device_ptr();
        let scratch_sz = align_up(
            Hy4gCompactLogitsScratchLayout::for_max_rows(MAX_LOGIT_ROWS)
                .total_bytes
                .max(Hy4gHist1024ScratchLayout::for_max_rows(MAX_LOGIT_ROWS).total_bytes),
            256,
        );
        let wire_row_bytes = core::mem::size_of::<Hy4gCompactTopK64Wire>()
            .max(core::mem::size_of::<Hy4gHist1024Wire>());
        let wires_off = scratch_sz;
        let params_off = wires_off + align_up(MAX_LOGIT_ROWS * wire_row_bytes, 256);
        let inv_off = params_off;
        let tp_off = params_off + 256;
        let tk_off = params_off + 512;

        self.d_compact_scratch
            .upload_at_async(inv_off, &inv_temps, &self.stream)?;

        if self.hist1024_sampling {
            self.d_compact_scratch
                .upload_at_async(tp_off, &top_ps, &self.stream)?;
            self.d_compact_scratch
                .upload_at_async(tk_off, &top_ks, &self.stream)?;
            let layout = Hy4gHist1024ScratchLayout::for_max_rows(MAX_LOGIT_ROWS);
            self.kernels.gguf.logits_hist1024(
                self.d_logits.as_device_ptr(),
                base + inv_off as u64,
                base + tp_off as u64,
                base + tk_off as u64,
                inv_temps[0],
                top_ps[0],
                top_ks[0],
                base,
                layout,
                base + wires_off as u64,
                n_emit,
                v,
                &self.stream,
            )?;
            let wire_sz = core::mem::size_of::<Hy4gHist1024Wire>();
            let byte_len = n_emit * wire_sz;
            self.d_compact_scratch.download_at_async(
                wires_off,
                &mut self.h_compact_wire.as_mut_slice()[..byte_len],
                &self.stream,
            )?;
            self.stream.synchronize()?;

            let mut out = Vec::with_capacity(n_emit);
            for row in 0..n_emit {
                let mut wire = Hy4gHist1024Wire::default();
                let src = &self.h_compact_wire.as_slice()[row * wire_sz..(row + 1) * wire_sz];
                // SAFETY: Hy4gHist1024Wire is #[repr(C)] POD with fixed-width fields.
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(
                        &mut wire as *mut Hy4gHist1024Wire as *mut u8,
                        wire_sz,
                    )
                };
                dst.copy_from_slice(src);
                let min_c = row_min_counts.get(row).copied().unwrap_or(1);
                if let Some((pairs, sum_exp_all)) = wire.to_pairs_and_z(v) {
                    if pairs.len() >= min_c && sum_exp_all.is_finite() && sum_exp_all > 0.0 {
                        out.push(LogitRow::CompactWithZ { pairs, sum_exp_all });
                        continue;
                    }
                }
                out.push(LogitRow::Full(self.download_last_full_logits_row(row)?));
            }
            return Ok(out);
        }

        let layout = Hy4gCompactLogitsScratchLayout::for_max_rows(MAX_LOGIT_ROWS);
        self.kernels.gguf.logits_topk64_z(
            self.d_logits.as_device_ptr(),
            base + inv_off as u64,
            inv_temps[0],
            base,
            layout,
            base + wires_off as u64,
            n_emit,
            v,
            &self.stream,
        )?;
        let wire_sz = core::mem::size_of::<Hy4gCompactTopK64Wire>();
        let byte_len = n_emit * wire_sz;
        self.d_compact_scratch.download_at_async(
            wires_off,
            &mut self.h_compact_wire.as_mut_slice()[..byte_len],
            &self.stream,
        )?;
        self.stream.synchronize()?;

        let mut out = Vec::with_capacity(n_emit);
        for row in 0..n_emit {
            let mut wire = Hy4gCompactTopK64Wire::default();
            let src = &self.h_compact_wire.as_slice()[row * wire_sz..(row + 1) * wire_sz];
            // SAFETY: Hy4gCompactTopK64Wire is #[repr(C)] POD with fixed-width fields.
            let dst = unsafe {
                core::slice::from_raw_parts_mut(
                    &mut wire as *mut Hy4gCompactTopK64Wire as *mut u8,
                    wire_sz,
                )
            };
            dst.copy_from_slice(src);
            let (pairs, sum_exp_all) = wire.to_pairs_and_z(v);
            let min_c = row_min_counts.get(row).copied().unwrap_or(1);
            let margin = row_margins.get(row).copied().unwrap_or(0.0);
            let top_p = top_ps[row];
            let top_k = top_ks[row] as usize;
            let greedy_or_topk_ok = (top_k > 0 && top_k <= pairs.len())
                || (row_sampling
                    .get(row)
                    .is_some_and(|s| s.temperature <= 1e-6));
            let mass_covered = if !pairs.is_empty() && sum_exp_all.is_finite() && sum_exp_all > 0.0
            {
                let max_l = pairs[0].1;
                let inv_t = inv_temps[row] as f64;
                let mut sum_k = 0.0f64;
                for &(_, lv) in &pairs {
                    sum_k += (((lv - max_l) as f64) * inv_t).exp();
                }
                let margin_ok = margin <= 0.0
                    || pairs.last().is_some_and(|&(_, last_l)| max_l - last_l >= margin);
                (sum_k / sum_exp_all) >= (top_p as f64) || margin_ok
            } else {
                false
            };
            if pairs.len() >= min_c
                && sum_exp_all.is_finite()
                && sum_exp_all > 0.0
                && (greedy_or_topk_ok || mass_covered)
            {
                out.push(LogitRow::CompactWithZ { pairs, sum_exp_all });
            } else {
                out.push(LogitRow::Full(self.download_last_full_logits_row(row)?));
            }
        }
        Ok(out)
    }

    pub fn snapshot_swa_for_spec(&mut self, swa_slots: &[usize]) -> Result<(), String> {
        let n_slots = swa_slots.len();
        if n_slots == 0 || self.kv_pool.n_swa_layers == 0 {
            self.swa_snap_active = false;
            self.swa_snap_n_slots = 0;
            return Ok(());
        }
        if n_slots * 4 > self.d_swa_backup_slots.bytes() {
            return Err(format!("snapshot_swa_for_spec n_slots={n_slots} > capacity"));
        }
        let slots_i32: Vec<i32> = swa_slots.iter().map(|&s| s as i32).collect();
        self.d_swa_backup_slots
            .upload_at_async(0, &slots_i32, &self.stream)?;
        let (mut pswa, mut pbak, mut pslots) = (
            self.d_swa_kv.as_device_ptr(),
            self.d_swa_backup.as_device_ptr(),
            self.d_swa_backup_slots.as_device_ptr(),
        );
        let (mut nl_i, mut ns_i, mut ls_u, mut sb_i) = (
            self.kv_pool.n_swa_layers as i32,
            n_slots as i32,
            self.swa_layer_stride,
            self.swa_slot_bytes as i32,
        );
        // SAFETY: d_swa_kv, d_swa_backup, and d_swa_backup_slots hold n_swa_layers x n_slots entries.
        unsafe {
            self.kernels.k_swa_snapshot.launch(
                (self.kv_pool.n_swa_layers as u32, n_slots as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut pswa as *mut _ as *mut c_void,
                    &mut pbak as *mut _ as *mut c_void,
                    &mut pslots as *mut _ as *mut c_void,
                    &mut nl_i as *mut _ as *mut c_void,
                    &mut ns_i as *mut _ as *mut c_void,
                    &mut ls_u as *mut _ as *mut c_void,
                    &mut sb_i as *mut _ as *mut c_void,
                ],
            )?;
        }
        self.swa_snap_active = true;
        self.swa_snap_n_slots = n_slots;
        Ok(())
    }

    pub fn finish_spec_verify(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        accepted_row: usize,
        all_swa_slots: &[usize],
        rollback_from: usize,
    ) -> Result<(), String> {
        let ring = seq.swa_ring_id;
        if let Some(ref mut dfly) = self.dfly {
            if ring < dfly.has_hidden.len() && accepted_row < MAX_LOGIT_ROWS {
                let d_bytes = self.cfg.hidden * 4;
                let src_ptr =
                    dfly.d_target_h_step.as_device_ptr() + (accepted_row * d_bytes) as u64;
                dfly.d_target_h.copy_from_dev_async(
                    ring * d_bytes,
                    src_ptr,
                    d_bytes,
                    &self.stream,
                )?;
                dfly.has_hidden[ring] = true;
            }
        }
        if self.gpu_indexer_enabled && self.dfly.is_some() && ring < self.dfly_top_g_pos.len() {
            let pos_i = new_len as i32 - 1;
            if self.last_step_had_dfly_top_g
                && accepted_row < MAX_LOGIT_ROWS
                && pos_i >= self.cfg.idx_topk as i32
            {
                let copy_bytes = self.dfly_top_g_stride * 4;
                for d in 0..5 {
                    let src_ptr = self.d_dfly_top_g_step.as_device_ptr()
                        + ((d * MAX_LOGIT_ROWS + accepted_row) * copy_bytes) as u64;
                    let dst_off = (ring * 5 + d) * copy_bytes;
                    self.d_dfly_top_g.copy_from_dev_async(
                        dst_off,
                        src_ptr,
                        copy_bytes,
                        &self.stream,
                    )?;
                }
                self.dfly_top_g_pos[ring] = pos_i;
            } else if pos_i < self.cfg.idx_topk as i32 || self.dfly_top_g_pos[ring] >= new_len as i32
            {
                self.dfly_top_g_pos[ring] = -1;
            }
        }

        if self.swa_snap_active
            && rollback_from < all_swa_slots.len()
            && rollback_from < self.swa_snap_n_slots
            && self.kv_pool.n_swa_layers > 0
        {
            let n_restore = self.swa_snap_n_slots - rollback_from;
            let (mut pswa, mut pbak, mut pslots) = (
                self.d_swa_kv.as_device_ptr(),
                self.d_swa_backup.as_device_ptr(),
                self.d_swa_backup_slots.as_device_ptr(),
            );
            let (mut nl_i, mut start_i, mut ns_i, mut ls_u, mut sb_i) = (
                self.kv_pool.n_swa_layers as i32,
                rollback_from as i32,
                self.swa_snap_n_slots as i32,
                self.swa_layer_stride,
                self.swa_slot_bytes as i32,
            );
            // SAFETY: d_swa_backup holds n_swa_layers x swa_snap_n_slots backed-up entries.
            unsafe {
                self.kernels.k_swa_restore.launch(
                    (self.kv_pool.n_swa_layers as u32, n_restore as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut pswa as *mut _ as *mut c_void,
                        &mut pbak as *mut _ as *mut c_void,
                        &mut pslots as *mut _ as *mut c_void,
                        &mut nl_i as *mut _ as *mut c_void,
                        &mut start_i as *mut _ as *mut c_void,
                        &mut ns_i as *mut _ as *mut c_void,
                        &mut ls_u as *mut _ as *mut c_void,
                        &mut sb_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }
        self.swa_snap_active = false;
        self.swa_snap_n_slots = 0;
        self.kv_pool.rollback_seq(seq, new_len);
        Ok(())
    }
}
