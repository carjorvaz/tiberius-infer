use std::cell::Cell;
use std::ffi::c_void;
use std::time::Instant;
use ti_cpu::{HY4_D, HY4_E, HY4_TOPK};
use ti_engram::{ENGRAM_COLS, ENGRAM_ROW_BYTES};
use ti_sched::{compact_row_covers_top_p, LogitRow, SamplingParams, COMPACT_LOGITS_DEFAULT_CAP, VERIFY_COST_MAX_M};
use crate::dfly2::DFLY_HIDDEN;
use crate::mla_split::{
    hy4_layer_context_lengths, plan_hy4_mla_split_k, DecodeGraphKey, MlaSplitPlan, MlaSplitProfile,
};
use crate::profile::StepProfile;
use super::super::telemetry::{classify_step_tokens, Hy4PhaseTelemetry};
use super::super::{choose_hy4_prefill_pcie_take, BatchTokenStep, DecodeGraphSet, Hy4GpuRuntime, ATTN_SUBCHUNK, MAX_GPU_MOE_TASKS, MAX_LOGIT_ROWS, PREFILL_D2D_MAX_SWAPS_PER_LAYER, PREFILL_PCIE_MIN_CNT, SPARSE_PREFILL_MIN_POS};

thread_local! {
    static HY4_SCHED_CORE_PINNED: Cell<bool> = Cell::new(false);
}

enum StepBatchOut {
    Full(Vec<f32>),
    Compact(Vec<LogitRow>),
}

impl Hy4GpuRuntime {
    pub fn step_batch(&mut self, step: &BatchTokenStep<'_>) -> Result<Vec<f32>, String> {
        match self.step_batch_inner(step, None)? {
            StepBatchOut::Full(v) => Ok(v),
            StepBatchOut::Compact(_) => Err("unexpected compact logits in step_batch".to_string()),
        }
    }

    pub fn step_batch_compact(
        &mut self,
        step: &BatchTokenStep<'_>,
        row_margins: &[f32],
        row_min_counts: &[usize],
    ) -> Result<Vec<LogitRow>, String> {
        match self.step_batch_inner(step, Some((row_margins, row_min_counts, None)))? {
            StepBatchOut::Compact(v) => Ok(v),
            StepBatchOut::Full(_) => {
                Err("unexpected full logits in step_batch_compact".to_string())
            }
        }
    }

    pub fn step_batch_compact_with_z(
        &mut self,
        step: &BatchTokenStep<'_>,
        row_margins: &[f32],
        row_min_counts: &[usize],
        row_sampling: &[&SamplingParams],
    ) -> Result<Vec<LogitRow>, String> {
        match self.step_batch_inner(step, Some((row_margins, row_min_counts, Some(row_sampling))))? {
            StepBatchOut::Compact(v) => Ok(v),
            StepBatchOut::Full(_) => {
                Err("unexpected full logits in step_batch_compact_with_z".to_string())
            }
        }
    }

    fn step_batch_inner(
        &mut self,
        step: &BatchTokenStep<'_>,
        compact_req: Option<(&[f32], &[usize], Option<&[&SamplingParams]>)>,
    ) -> Result<StepBatchOut, String> {
        let m = step.tokens.len();
        if m == 0 {
            return Ok(if compact_req.is_some() {
                StepBatchOut::Compact(Vec::new())
            } else {
                StepBatchOut::Full(Vec::new())
            });
        }
        assert!(
            m <= self.max_chunk,
            "batch size {m} > max_chunk ({})",
            self.max_chunk
        );
        assert_eq!(
            step.positions.len(),
            m,
            "positions len {} != m ({m})",
            step.positions.len()
        );
        assert_eq!(
            step.tok_histories.len(),
            m,
            "tok_histories len {} != m ({m})",
            step.tok_histories.len()
        );
        assert_eq!(
            step.seq_states.len(),
            m,
            "seq_states len {} != m ({m})",
            step.seq_states.len()
        );
        assert_eq!(
            step.phys_slots.len(),
            m,
            "phys_slots len {} != m ({m})",
            step.phys_slots.len()
        );
        assert!(
            step.positions.iter().all(|&p| p >= 0),
            "negative token position in step_batch"
        );
        assert!(
            step.logit_rows.iter().all(|&r| r < m),
            "logit_rows index >= m ({m})"
        );
        assert!(
            step.logit_rows.len() <= MAX_LOGIT_ROWS,
            "logit_rows len {} > MAX_LOGIT_ROWS ({MAX_LOGIT_ROWS})",
            step.logit_rows.len()
        );

        let t_step = Instant::now();
        HY4_SCHED_CORE_PINNED.with(|done| {
            if !done.get() {
                let _ =
                    ti_cpu::pin_current_thread_to_free_physical_core(self.moe_pool.pinned_cpus());
                done.set(true);
            }
        });
        let mut step_telem = Hy4PhaseTelemetry::default();
        if self.vcache.n_slots > 0 {
            self.poll_vcache_completions()?;
            if self.vcache.in_spec_verify() {
                self.vcache.abort_spec_verify();
            }
        }
        let cfg = self.cfg().clone();
        let hi = true;
        let fp16_i = if self.prec.fp16_act { 1i32 } else { 0i32 };
        let kv_q8_i = if self.prec.kv_q8 || self.kv_pool.dtype.is_q8() {
            1i32
        } else {
            0i32
        };
        let mut prof = StepProfile::default();

        let contig_same_seq = if m >= 2 {
            let is_contig_pos = step.positions.windows(2).all(|w| w[1] == w[0] + 1);
            let is_same_seq = step.seq_states.windows(2).all(|w| {
                core::ptr::eq(w[0], w[1])
                    || (w[0].swa_ring_id == w[1].swa_ring_id
                        && w[0].block_table == w[1].block_table)
            });
            if is_contig_pos && is_same_seq {
                Some((step.positions[0], step.seq_states[0].swa_ring_id as i32))
            } else {
                None
            }
        } else {
            None
        };
        let distinct_seqs = if contig_same_seq.is_some() || m <= 1 {
            1usize
        } else {
            let mut seen_rings = [usize::MAX; 16];
            let mut n_dist = 0usize;
            for ss in step.seq_states {
                let r = ss.swa_ring_id;
                if !seen_rings[..n_dist].contains(&r) {
                    if n_dist < seen_rings.len() {
                        seen_rings[n_dist] = r;
                    }
                    n_dist += 1;
                }
            }
            n_dist.max(1)
        };
        if self.vcache.n_slots > 0 {
            self.vcache.set_step_regime(distinct_seqs, m > 8);
            self.vcache.reset_step_swap_budget();
        }
        let contig_prefill = if m >= 16 && self.cublas.is_some() {
            contig_same_seq
        } else {
            None
        };
        if contig_prefill.is_none() && m > self.bt_cap_rows {
            let vocab = self.weights.manifest.config.vocab;
            let n_emit = step.logit_rows.len();
            let mut full_out = if compact_req.is_none() {
                vec![0.0f32; n_emit * vocab]
            } else {
                Vec::new()
            };
            let mut compact_out: Vec<Option<LogitRow>> = if compact_req.is_some() {
                (0..n_emit).map(|_| None).collect()
            } else {
                Vec::new()
            };
            let mut sub_logit_rows = core::mem::take(&mut self.scratch_sub_logit_rows);
            let mut sub_emit_idx = core::mem::take(&mut self.scratch_sub_emit_idx);
            let mut split_err: Option<String> = None;
            let mut cursor = 0usize;
            while cursor < m {
                let mut sub_end = cursor;
                while sub_end < m {
                    let mut r_end = sub_end + 1;
                    while r_end < m
                        && step.positions[r_end] == step.positions[r_end - 1] + 1
                        && (core::ptr::eq(step.seq_states[r_end], step.seq_states[sub_end])
                            || (step.seq_states[r_end].swa_ring_id
                                == step.seq_states[sub_end].swa_ring_id
                                && step.seq_states[r_end].block_table
                                    == step.seq_states[sub_end].block_table))
                    {
                        r_end += 1;
                    }
                    let r_len = r_end - sub_end;
                    if r_len >= 16 && self.cublas.is_some() {
                        if sub_end == cursor {
                            sub_end = r_end;
                        }
                        break;
                    }
                    if sub_end + r_len - cursor > self.bt_cap_rows {
                        if sub_end == cursor {
                            sub_end = (cursor + self.bt_cap_rows).min(r_end);
                        }
                        break;
                    }
                    sub_end = r_end;
                }
                sub_logit_rows.clear();
                sub_emit_idx.clear();
                for (ei, &r) in step.logit_rows.iter().enumerate() {
                    if r >= cursor && r < sub_end {
                        sub_logit_rows.push(r - cursor);
                        sub_emit_idx.push(ei);
                    }
                }
                let sub_step = BatchTokenStep {
                    tokens: &step.tokens[cursor..sub_end],
                    positions: &step.positions[cursor..sub_end],
                    tok_histories: &step.tok_histories[cursor..sub_end],
                    seq_states: &step.seq_states[cursor..sub_end],
                    phys_slots: &step.phys_slots[cursor..sub_end],
                    logit_rows: &sub_logit_rows,
                };
                let sub_res = if let Some((rm, rmc, rs_opt)) = compact_req {
                    let sub_rm: Vec<f32> = sub_emit_idx.iter().map(|&ei| rm[ei]).collect();
                    let sub_rmc: Vec<usize> = sub_emit_idx.iter().map(|&ei| rmc[ei]).collect();
                    let sub_rs: Vec<&SamplingParams> = rs_opt
                        .map(|rs| sub_emit_idx.iter().map(|&ei| rs[ei]).collect())
                        .unwrap_or_default();
                    let sub_req = Some((
                        sub_rm.as_slice(),
                        sub_rmc.as_slice(),
                        rs_opt.map(|_| sub_rs.as_slice()),
                    ));
                    self.step_batch_inner(&sub_step, sub_req)
                } else {
                    self.step_batch_inner(&sub_step, None)
                };
                let sub_out = match sub_res {
                    Ok(v) => v,
                    Err(e) => {
                        split_err = Some(e);
                        break;
                    }
                };
                match sub_out {
                    StepBatchOut::Full(v) => {
                        for (si, &ei) in sub_emit_idx.iter().enumerate() {
                            full_out[ei * vocab..(ei + 1) * vocab]
                                .copy_from_slice(&v[si * vocab..(si + 1) * vocab]);
                        }
                    }
                    StepBatchOut::Compact(rows) => {
                        for (si, row) in rows.into_iter().enumerate() {
                            compact_out[sub_emit_idx[si]] = Some(row);
                        }
                    }
                }
                cursor = sub_end;
            }
            self.scratch_sub_logit_rows = sub_logit_rows;
            self.scratch_sub_emit_idx = sub_emit_idx;
            if let Some(e) = split_err {
                return Err(e);
            }
            return Ok(if compact_req.is_some() {
                StepBatchOut::Compact(
                    compact_out
                        .into_iter()
                        .map(|o| o.expect("missing split compact logit row"))
                        .collect(),
                )
            } else {
                StepBatchOut::Full(full_out)
            });
        }
        let has_swa_wrap_conflict = m > 1
            && self.cublas.is_some()
            && contig_same_seq.is_some_and(|(p0, _)| p0 + m as i32 > cfg.window as i32);
        let swa_stage_contig = if has_swa_wrap_conflict {
            contig_same_seq
        } else {
            contig_prefill
        };
        if contig_prefill.is_none() {
            assert!(
                m <= ATTN_SUBCHUNK,
                "non-contiguous batch size {m} > ATTN_SUBCHUNK ({ATTN_SUBCHUNK})"
            );
        }

        let is_single_spec = self.swa_snap_active
            && contig_same_seq.is_some()
            && step.logit_rows.len() == m
            && (2..16).contains(&m);
        let is_batched_spec = self.swa_snap_active
            && contig_same_seq.is_none()
            && step.logit_rows.len() == m
            && (3..16).contains(&m);
        let mut spec_row_is_anchor = [true; MAX_LOGIT_ROWS];
        if is_single_spec {
            for r in 1..m.min(MAX_LOGIT_ROWS) {
                spec_row_is_anchor[r] = false;
            }
        } else if is_batched_spec {
            for r in 1..m.min(MAX_LOGIT_ROWS) {
                if step.seq_states[r].swa_ring_id == step.seq_states[r - 1].swa_ring_id
                    && step.positions[r] == step.positions[r - 1] + 1
                {
                    spec_row_is_anchor[r] = false;
                }
            }
        }
        let spec_vcache_active = (is_single_spec || is_batched_spec) && self.vcache.n_slots > 0;
        if spec_vcache_active {
            self.vcache.begin_spec_verify();
        }

        let (pf_toks, dec_toks) =
            classify_step_tokens(m, contig_prefill.is_some(), step.logit_rows.len());
        step_telem.prefill_tokens = pf_toks;
        step_telem.decode_tokens = dec_toks;
        step_telem.steps = 1;

        let sb = self.swa_slot_bytes as u64;
        let win_u64 = cfg.window as u64;
        let mut dsa_kv_read_bytes = 0u64;
        let mut swa_kv_read_bytes = 0u64;
        for &p in step.positions {
            let sl = (p as u64).saturating_add(1);
            dsa_kv_read_bytes = dsa_kv_read_bytes.saturating_add(sl.saturating_mul(sb));
            swa_kv_read_bytes = swa_kv_read_bytes.saturating_add(sl.min(win_u64).saturating_mul(sb));
        }
        let kv_write_bytes = (m as u64).saturating_mul(sb);

        let max_blocks = self.kv_pool.max_dsa_blocks.max(1);
        let bt_rows = if contig_prefill.is_some() { 1 } else { m };
        {
            let t_h2d_in = Instant::now();
            let embed_bytes = self.stage_embed_tokens(step.tokens, 0)?;
            // SAFETY: pinned staging buffer h_pos holds at least m i32 elements.
            let pos_s = unsafe {
                core::slice::from_raw_parts_mut(self.h_pos.as_mut_ptr() as *mut i32, m)
            };
            // SAFETY: pinned staging buffer h_phys_dsa holds at least m i32 elements.
            let pd_s = unsafe {
                core::slice::from_raw_parts_mut(self.h_phys_dsa.as_mut_ptr() as *mut i32, m)
            };
            // SAFETY: pinned staging buffer h_phys_swa holds at least m i32 elements.
            let ps_s = unsafe {
                core::slice::from_raw_parts_mut(self.h_phys_swa.as_mut_ptr() as *mut i32, m)
            };
            // SAFETY: pinned staging buffer h_swa_rings holds at least m i32 elements.
            let sr_s = unsafe {
                core::slice::from_raw_parts_mut(self.h_swa_rings.as_mut_ptr() as *mut i32, m)
            };
            // SAFETY: pinned staging buffer h_seq_lens holds at least m i32 elements.
            let sl_s = unsafe {
                core::slice::from_raw_parts_mut(self.h_seq_lens.as_mut_ptr() as *mut i32, m)
            };
            for i in 0..m {
                pos_s[i] = step.positions[i];
                pd_s[i] = step.phys_slots[i].0 as i32;
                ps_s[i] = step.phys_slots[i].1 as i32;
                sr_s[i] = step.seq_states[i].swa_ring_id as i32;
                sl_s[i] = step.positions[i] + 1;
            }
            self.d_pos.upload_async(pos_s, &self.stream)?;
            self.d_phys_dsa.upload_async(pd_s, &self.stream)?;
            self.d_phys_swa.upload_async(ps_s, &self.stream)?;
            self.d_swa_rings.upload_async(sr_s, &self.stream)?;
            self.d_seq_lens.upload_async(sl_s, &self.stream)?;
            let mut bt_ptrs: [&[u32]; MAX_LOGIT_ROWS] = [&[]; MAX_LOGIT_ROWS];
            let bt_pcie_bytes = if bt_rows <= MAX_LOGIT_ROWS {
                for i in 0..bt_rows {
                    bt_ptrs[i] = step.seq_states[i].block_table.as_slice();
                }
                self.upload_block_tables_dirty(&bt_ptrs[..bt_rows], max_blocks)?
            } else {
                let bt_vec: Vec<&[u32]> = (0..bt_rows)
                    .map(|i| step.seq_states[i].block_table.as_slice())
                    .collect();
                self.upload_block_tables_dirty(&bt_vec, max_blocks)?
            };
            step_telem.pcie_dma_us = step_telem
                .pcie_dma_us
                .saturating_add(t_h2d_in.elapsed().as_micros() as u64);
            step_telem.pcie_bytes_moved = step_telem
                .pcie_bytes_moved
                .saturating_add((m * 5 * 4 + bt_pcie_bytes + embed_bytes) as u64);
        }

        let t_emb = Instant::now();
        let any_sparse_decode = self.gpu_indexer_enabled
            && contig_prefill.is_none()
            && step.positions.iter().any(|&p| p >= cfg.index_topk as i32);
        let (dsa_split_plan, swa_split_plan) = if m <= 8 && contig_prefill.is_none() {
            let mut dsa_lens = [0usize; 8];
            let mut swa_lens = [0usize; 8];
            let n_dsa = hy4_layer_context_lengths(
                step.positions,
                false,
                cfg.window,
                any_sparse_decode,
                cfg.index_topk,
                &mut dsa_lens,
            );
            let n_swa = hy4_layer_context_lengths(
                step.positions,
                true,
                cfg.window,
                false,
                cfg.index_topk,
                &mut swa_lens,
            );
            (
                Some(plan_hy4_mla_split_k(
                    &dsa_lens[..n_dsa],
                    cfg.heads_sparse,
                    false,
                    self.d_kv_b_f32.bytes(),
                )),
                Some(plan_hy4_mla_split_k(
                    &swa_lens[..n_swa],
                    cfg.heads_swa,
                    true,
                    self.d_kv_b_f32.bytes(),
                )),
            )
        } else {
            (None, None)
        };
        let default_plan = MlaSplitPlan {
            profile: MlaSplitProfile::Uniform,
            prefix_rows: m,
            prefix_splits: 1,
            suffix_splits: 1,
        };
        let graph_key = DecodeGraphKey::from_plans(
            m,
            any_sparse_decode,
            dsa_split_plan.unwrap_or(default_plan),
            swa_split_plan.unwrap_or(default_plan),
        );
        let is_graph_size =
            self.use_cuda_graphs && (1..=8).contains(&m) && !has_swa_wrap_conflict;
        let embed_chains_l0 = !self.has_engram_layer(0);
        let embed_chains_l1 = embed_chains_l0 && cfg.n_layers > 1 && !self.has_engram_layer(1);
        let mut capture_set: Option<DecodeGraphSet> =
            if is_graph_size && !self.decode_graphs.contains_key(&graph_key) {
                let p0 = if self.layers[0].is_swa {
                    swa_split_plan
                } else {
                    dsa_split_plan
                };
                let p1 = if cfg.n_layers > 1 && self.layers[1].is_swa {
                    swa_split_plan
                } else {
                    dsa_split_plan
                };
                Some(DecodeGraphSet {
                    embed: {
                        let g = self.stream.capture_graph(|_| {
                            self.launch_embed(m)?;
                            if embed_chains_l0 {
                                self.launch_layer_part_a(
                                    0,
                                    m,
                                    max_blocks,
                                    hi,
                                    fp16_i,
                                    kv_q8_i,
                                    None,
                                    any_sparse_decode,
                                    p0,
                                )?;
                            }
                            if embed_chains_l1 {
                                self.launch_layer_part_a(
                                    1,
                                    m,
                                    max_blocks,
                                    hi,
                                    fp16_i,
                                    kv_q8_i,
                                    None,
                                    any_sparse_decode,
                                    p1,
                                )?;
                            }
                            Ok(())
                        })?;
                        g.launch(&self.stream)?;
                        g
                    },
                    engram: Vec::with_capacity(cfg.n_layers),
                    part_a: Vec::with_capacity(cfg.n_layers),
                    part_b: Vec::with_capacity(cfg.n_layers),
                    part_c: Vec::with_capacity(cfg.n_layers),
                    head: None,
                })
            } else {
                None
            };

        if is_graph_size && capture_set.is_none() {
            if let Some(gs) = self.decode_graphs.get(&graph_key) {
                gs.embed.launch(&self.stream)?;
            } else {
                self.launch_embed(m)?;
            }
        } else if capture_set.is_none() {
            self.launch_embed(m)?;
        }
        step_telem.gpu_trunk_us = step_telem
            .gpu_trunk_us
            .saturating_add(t_emb.elapsed().as_micros() as u64);
        step_telem.vram_bytes_moved = step_telem
            .vram_bytes_moved
            .saturating_add((m * cfg.hidden) as u64);

        let has_graph_ready = is_graph_size && self.decode_graphs.contains_key(&graph_key);
        let use_part_c_graph = has_graph_ready || capture_set.is_some();
        let mut part_a_merged_until = if !use_part_c_graph {
            0usize
        } else if embed_chains_l1 {
            2usize
        } else if embed_chains_l0 {
            1usize
        } else {
            0usize
        };
        let mut unmerged_a_idx = 0usize;
        let allow_expert_fp16 = !self.moe_hi || m > ATTN_SUBCHUNK;
        let mut step_d2d_swaps = 0usize;
        let mut prefetched_engram_layer: Option<usize> = None;
        let mut engram_upload_pending_sync = false;

        for il in 0..cfg.n_layers {
            if self.engram.is_some() && self.engram_layer_map[il].is_some() {
                let t_eng = Instant::now();
                if prefetched_engram_layer == Some(il) {
                    prefetched_engram_layer = None;
                } else {
                    self.prefetch_engram_host(step, il)?;
                }
                let mut sub0 = 0usize;
                while sub0 < m {
                    let sub_m = (m - sub0).min(ATTN_SUBCHUNK);
                    {
                        let r_base = sub0 * ENGRAM_COLS * ENGRAM_ROW_BYTES;
                        let r_end = (sub0 + sub_m) * ENGRAM_COLS * ENGRAM_ROW_BYTES;
                        let v_base = sub0 * ENGRAM_COLS;
                        let v_end = (sub0 + sub_m) * ENGRAM_COLS;
                        let raw_dst = &self.h_eng_raw.as_slice()[r_base..r_end];
                        let val_dst = &self.h_eng_valid.as_slice()[v_base..v_end];
                        self.d_eng_raw.upload_async(raw_dst, &self.stream)?;
                        self.d_eng_valid.upload_async(val_dst, &self.stream)?;
                        engram_upload_pending_sync = true;
                    }

                    if has_graph_ready {
                        let g = self
                            .decode_graphs
                            .peek(&graph_key)
                            .and_then(|gs| gs.engram[il].as_ref())
                            .ok_or_else(|| format!("missing engram graph m={m} layer={il}"))?;
                        g.launch(&self.stream)?;
                    } else if let Some(ref mut cs) = capture_set {
                        let g = self
                            .stream
                            .capture_graph(|_| self.launch_engram_gpu(il, m, hi))?;
                        g.launch(&self.stream)?;
                        cs.engram.push(Some(g));
                    } else {
                        self.launch_engram_gpu_slice(il, sub0, sub_m, hi)?;
                    }
                    sub0 += sub_m;
                }
                let eng_us = t_eng.elapsed().as_micros() as u64;
                prof.engram_us += eng_us;
                step_telem.engram_us = step_telem.engram_us.saturating_add(eng_us);
                step_telem.pcie_bytes_moved = step_telem
                    .pcie_bytes_moved
                    .saturating_add((m * ENGRAM_COLS * (ENGRAM_ROW_BYTES + 1)) as u64);
                step_telem.vram_bytes_moved = step_telem
                    .vram_bytes_moved
                    .saturating_add(self.engram_layer_bytes[il]);
            } else if let Some(ref mut cs) = capture_set {
                cs.engram.push(None);
            }

            let use_hoisted_prefill = !has_graph_ready
                && capture_set.is_none()
                && contig_prefill.is_some()
                && self.can_hoist_prefill_layer(il, m);

            let t_ar = Instant::now();
            let layer_split_plan = if self.layers[il].is_swa {
                swa_split_plan
            } else {
                dsa_split_plan
            };
            if has_graph_ready {
                if il >= part_a_merged_until {
                    self.decode_graphs
                        .peek(&graph_key)
                        .and_then(|gs| gs.part_a.get(unmerged_a_idx))
                        .ok_or_else(|| format!("missing part_a graph m={m} layer={il}"))?
                        .launch(&self.stream)?;
                    unmerged_a_idx += 1;
                }
            } else if let Some(ref mut cs) = capture_set {
                if il >= part_a_merged_until {
                    let g = self.stream.capture_graph(|_| {
                        self.launch_layer_part_a(
                            il,
                            m,
                            max_blocks,
                            hi,
                            fp16_i,
                            kv_q8_i,
                            None,
                            any_sparse_decode,
                            layer_split_plan,
                        )
                    })?;
                    g.launch(&self.stream)?;
                    cs.part_a.push(g);
                }
            } else if let Some((p0_all, swa_ring)) =
                contig_prefill.filter(|_| use_hoisted_prefill)
            {
                self.launch_layer_part_a_hoisted(
                    il,
                    m,
                    max_blocks,
                    hi,
                    fp16_i,
                    kv_q8_i,
                    p0_all,
                    swa_ring,
                )?;
            } else {
                let mut sub0 = 0usize;
                while sub0 < m {
                    let sub_m = (m - sub0).min(ATTN_SUBCHUNK);
                    let sub_cp = swa_stage_contig.map(|(p0, ring)| (p0 + sub0 as i32, ring));
                    let sub_plan = if sub0 == 0 && sub_m == m {
                        layer_split_plan
                    } else {
                        None
                    };
                    self.launch_layer_part_a_slice(
                        il,
                        sub0,
                        sub_m,
                        m,
                        max_blocks,
                        hi,
                        fp16_i,
                        kv_q8_i,
                        sub_cp,
                        any_sparse_decode,
                        sub_plan,
                    )?;
                    sub0 += sub_m;
                }
            }

            let layer_kv_bytes = if self.layers[il].is_swa {
                swa_kv_read_bytes.saturating_add(kv_write_bytes)
            } else {
                dsa_kv_read_bytes.saturating_add(kv_write_bytes)
            };
            step_telem.vram_bytes_moved = step_telem
                .vram_bytes_moved
                .saturating_add(self.trunk_layer_bytes[il])
                .saturating_add(layer_kv_bytes);

            if il == 0 {
                if let Some(ref mut cs) = capture_set {
                    cs.part_b.push(None);
                    cs.part_c.push(None);
                }
                let ar_us = t_ar.elapsed().as_micros() as u64;
                prof.attn_router_us += ar_us;
                step_telem.kv_attn_us = step_telem.kv_attn_us.saturating_add(ar_us);
                if !engram_upload_pending_sync
                    && cfg.n_layers > 1
                    && self.engram.is_some()
                    && self.engram_layer_map[1].is_some()
                {
                    let t_pf = Instant::now();
                    if self.prefetch_engram_host(step, 1)? {
                        prefetched_engram_layer = Some(1);
                    }
                    let pf_us = t_pf.elapsed().as_micros() as u64;
                    prof.engram_us += pf_us;
                    step_telem.engram_us = step_telem.engram_us.saturating_add(pf_us);
                }
                continue;
            }

            let use_f16_zin_d2h = m > ATTN_SUBCHUNK && m * HY4_D * 2 <= self.d_q_b.bytes();
            if use_f16_zin_d2h {
                self.f32_to_f16_range(
                    self.d_z_in.as_device_ptr(),
                    self.d_q_b.as_device_ptr(),
                    m * HY4_D,
                )?;
            }
            self.ev_router_ready.record(&self.stream)?;
            self.stream_d2h.wait_event(&self.ev_router_ready)?;
            let n_pairs = m * HY4_TOPK;
            // SAFETY: pinned h_eids, h_ew, and h_z_in buffers are sized for max_chunk * HY4_TOPK and max_chunk * HY4_D f32s.
            unsafe {
                let eids_host =
                    core::slice::from_raw_parts_mut(self.h_eids.as_mut_ptr() as *mut i32, n_pairs);
                let ew_host =
                    core::slice::from_raw_parts_mut(self.h_ew.as_mut_ptr() as *mut f32, n_pairs);
                self.d_eids.download_async(eids_host, &self.stream_d2h)?;
                self.d_ew.download_async(ew_host, &self.stream_d2h)?;
                if use_f16_zin_d2h {
                    let zin_f16_host = core::slice::from_raw_parts_mut(
                        self.h_z_in.as_mut_ptr() as *mut u16,
                        m * HY4_D,
                    );
                    self.d_q_b.download_async(zin_f16_host, &self.stream_d2h)?;
                } else {
                    let zin_host = core::slice::from_raw_parts_mut(
                        self.h_z_in.as_mut_ptr() as *mut f32,
                        m * HY4_D,
                    );
                    self.d_z_in.download_async(zin_host, &self.stream_d2h)?;
                }
            }
            self.ev_d2h_done.record(&self.stream_d2h)?;
            let zin_d2h_bytes = if use_f16_zin_d2h {
                m * HY4_D * 2
            } else {
                m * HY4_D * 4
            };
            step_telem.pcie_bytes_moved = step_telem
                .pcie_bytes_moved
                .saturating_add((n_pairs * 8 + zin_d2h_bytes) as u64);

            if has_graph_ready {
                self.decode_graphs
                    .peek(&graph_key)
                    .and_then(|gs| gs.part_b[il].as_ref())
                    .ok_or_else(|| format!("missing part_b graph m={m} layer={il}"))?
                    .launch(&self.stream)?;
            } else if let Some(ref mut cs) = capture_set {
                let g = self
                    .stream
                    .capture_graph(|_| self.launch_layer_part_b_shared(il, m, hi))?;
                g.launch(&self.stream)?;
                cs.part_b.push(Some(g));
            } else if use_hoisted_prefill {
                self.launch_layer_part_b_shared_hoisted(il, m)?;
            } else {
                let mut sub0 = 0usize;
                while sub0 < m {
                    let sub_m = (m - sub0).min(ATTN_SUBCHUNK);
                    self.launch_layer_part_b_shared_slice(il, sub0, sub_m, hi)?;
                    sub0 += sub_m;
                }
            }

            if !engram_upload_pending_sync
                && il + 1 < cfg.n_layers
                && self.engram.is_some()
                && self.engram_layer_map[il + 1].is_some()
            {
                let t_pf = Instant::now();
                if self.prefetch_engram_host(step, il + 1)? {
                    prefetched_engram_layer = Some(il + 1);
                }
                let pf_us = t_pf.elapsed().as_micros() as u64;
                prof.engram_us += pf_us;
                step_telem.engram_us = step_telem.engram_us.saturating_add(pf_us);
            }

            self.ev_d2h_done.synchronize()?;
            engram_upload_pending_sync = false;
            let ar_us = t_ar.elapsed().as_micros() as u64;
            prof.attn_router_us += ar_us;
            step_telem.kv_attn_us = step_telem.kv_attn_us.saturating_add(ar_us);
            let t_gpu_moe = Instant::now();

            let is_prefill = m >= 16;
            let ml = il - 1;
            let base_ml = ml * HY4_E;
            let mut has_cpu = false;
            let mut total_gpu_pairs = 0usize;
            let mut active_mask = [0u64; 8];
            let mut pf_vcache_cnt = [0u16; HY4_E];
            {
                // SAFETY: ev_d2h_done synchronized; h_eids holds n_pairs valid i32s.
                let eids_host = unsafe {
                    core::slice::from_raw_parts(self.h_eids.as_ptr() as *const i32, n_pairs)
                };
                // SAFETY: ev_d2h_done synchronized; h_ew holds n_pairs valid f32s.
                let ew_host = unsafe {
                    core::slice::from_raw_parts(self.h_ew.as_ptr() as *const f32, n_pairs)
                };
                self.scratch_cpu_eids[..n_pairs].copy_from_slice(eids_host);
                self.scratch_gpu_eids.clear();
                self.scratch_pcie_eids.clear();
                self.scratch_layer_misses.clear();

                let use_pcie_decode = !is_prefill && self.pcie_miss_frac > 0.0;
                let use_pcie_prefill = m >= ATTN_SUBCHUNK && self.prefill_cpu_frac < 1.0;
                let record_prof = self.record_profile_path.is_some();
                for q in 0..n_pairs {
                    let e = eids_host[q] as usize;
                    let ew = ew_host[q];
                    if e < HY4_E {
                        active_mask[e >> 6] |= 1u64 << (e & 63);
                    }
                    if record_prof && e < HY4_E {
                        self.expert_counts[base_ml + e] += 1;
                    }
                    let tok_row = q / HY4_TOPK;
                    let row_is_anchor = !spec_vcache_active
                        || (tok_row < MAX_LOGIT_ROWS && spec_row_is_anchor[tok_row]);
                    if self.vcache.n_slots > 0 && e < HY4_E {
                        if is_prefill {
                            pf_vcache_cnt[e] = pf_vcache_cnt[e].saturating_add(1);
                        } else {
                            let res_slot = self.vram_experts[base_ml + e]
                                .and_then(|ge| ge.slot_index());
                            if spec_vcache_active && !row_is_anchor {
                                self.vcache.record_spec_row_access(tok_row, ml, e, ew, res_slot);
                            } else {
                                self.vcache.touch_decode_hit(ml, e, ew, res_slot);
                            }
                        }
                    }
                    if self.vram_experts_loaded > 0
                        && e < HY4_E
                        && self.vram_experts[base_ml + e].is_some()
                    {
                        self.scratch_cpu_eids[q] = -1;
                        prof.vram_hits += 1;
                        step_telem.vcache_hits = step_telem.vcache_hits.saturating_add(1);
                        if self.scratch_gpu_counts[e] == 0 {
                            self.scratch_gpu_eids.push(e);
                        }
                        self.scratch_gpu_counts[e] += 1;
                        total_gpu_pairs += 1;
                    } else {
                        has_cpu = true;
                        prof.cpu_misses += 1;
                        step_telem.vcache_misses = step_telem.vcache_misses.saturating_add(1);
                        if !is_prefill && self.vcache.n_slots > 0 && e < HY4_E && row_is_anchor {
                            self.scratch_layer_misses.push((e, ew));
                        }
                        if (use_pcie_decode || use_pcie_prefill)
                            && e < HY4_E
                            && self.weights.arena.expert(ml, e).is_some()
                        {
                            if self.scratch_miss_counts[e] == 0 {
                                self.scratch_pcie_eids.push(e);
                            }
                            self.scratch_miss_counts[e] += 1;
                        }
                    }
                }
                if !self.scratch_pcie_eids.is_empty() {
                    self.scratch_pcie_scores.clear();
                    if is_prefill {
                        let mut total_miss_bytes = 0usize;
                        let mut total_miss_pairs = 0usize;
                        let min_pcie_cnt = PREFILL_PCIE_MIN_CNT;
                        for &e in &self.scratch_pcie_eids {
                            let body_bytes = self
                                .weights
                                .arena
                                .expert(ml, e)
                                .map_or(0, |(mt, _)| mt.body_bytes);
                            let cnt = self.scratch_miss_counts[e];
                            total_miss_bytes = total_miss_bytes.saturating_add(body_bytes);
                            total_miss_pairs = total_miss_pairs.saturating_add(cnt);
                            if cnt >= min_pcie_cnt && body_bytes > 0 {
                                self.scratch_pcie_scores
                                    .push((e, (cnt as f32) / (body_bytes as f32)));
                            } else {
                                self.scratch_miss_counts[e] = 0;
                            }
                        }
                        self.scratch_pcie_scores
                            .sort_by(|a, b| b.1.total_cmp(&a.1));
                        self.scratch_pcie_eids.clear();
                        if m >= ATTN_SUBCHUNK {
                            self.scratch_pcie_cands.clear();
                            for &(e, _) in &self.scratch_pcie_scores {
                                let body_bytes = self
                                    .weights
                                    .arena
                                    .expert(ml, e)
                                    .map_or(0, |(mt, _)| mt.body_bytes);
                                self.scratch_pcie_cands
                                    .push((body_bytes, self.scratch_miss_counts[e]));
                            }
                            let n_take = choose_hy4_prefill_pcie_take(
                                self.prefill_cpu_frac,
                                self.scratch_gpu_eids.len(),
                                total_gpu_pairs,
                                total_miss_bytes,
                                total_miss_pairs,
                                &self.scratch_pcie_cands,
                            );
                            for &(e, _) in self.scratch_pcie_scores.iter().take(n_take) {
                                self.scratch_pcie_eids.push(e);
                            }
                            for &(e, _) in self.scratch_pcie_scores.iter().skip(n_take) {
                                self.scratch_miss_counts[e] = 0;
                            }
                        } else {
                            let pcie_byte_budget = ((total_miss_bytes as f64)
                                * (1.0 - self.prefill_cpu_frac as f64))
                                .round() as usize;
                            let mut pcie_bytes = 0usize;
                            for &(e, _) in &self.scratch_pcie_scores {
                                let body_bytes = self
                                    .weights
                                    .arena
                                    .expert(ml, e)
                                    .map_or(0, |(mt, _)| mt.body_bytes);
                                if body_bytes > 0
                                    && (pcie_bytes + body_bytes <= pcie_byte_budget
                                        || (pcie_bytes == 0 && pcie_byte_budget > 0))
                                {
                                    self.scratch_pcie_eids.push(e);
                                    pcie_bytes = pcie_bytes.saturating_add(body_bytes);
                                } else {
                                    self.scratch_miss_counts[e] = 0;
                                }
                            }
                        }
                    } else {
                        for &e in &self.scratch_pcie_eids {
                            let body_bytes = self
                                .weights
                                .arena
                                .expert(ml, e)
                                .map_or(0, |(mt, _)| mt.body_bytes);
                            if body_bytes > 0 {
                                let s = ((self.scratch_miss_counts[e] as f32) * 100.0
                                    + self.vcache.score(ml, e))
                                    / (body_bytes as f32);
                                self.scratch_pcie_scores.push((e, s));
                            } else {
                                self.scratch_miss_counts[e] = 0;
                            }
                        }
                        let n_cand = self.scratch_pcie_scores.len();
                        let raw = ((self.scratch_pcie_eids.len() as f32) * self.pcie_miss_frac)
                            .round() as usize;
                        let n_pcie = if n_cand == 0 {
                            0
                        } else {
                            let min_take = if self.pcie_miss_frac >= 0.12 { 1 } else { 0 };
                            raw.clamp(min_take, n_cand)
                        };
                        self.scratch_pcie_scores
                            .sort_by(|a, b| b.1.total_cmp(&a.1));
                        self.scratch_pcie_eids.clear();
                        for &(e, _) in self.scratch_pcie_scores.iter().take(n_pcie) {
                            self.scratch_pcie_eids.push(e);
                        }
                        for &(e, _) in self.scratch_pcie_scores.iter().skip(n_pcie) {
                            self.scratch_miss_counts[e] = 0;
                        }
                    }
                    if !self.scratch_pcie_eids.is_empty() {
                        has_cpu = false;
                        for q in 0..n_pairs {
                            let e_i = self.scratch_cpu_eids[q];
                            if e_i >= 0 {
                                let eu = e_i as usize;
                                if eu < HY4_E && self.scratch_miss_counts[eu] > 0 {
                                    self.scratch_cpu_eids[q] = -1;
                                    total_gpu_pairs += 1;
                                } else {
                                    has_cpu = true;
                                }
                            }
                        }
                    }
                }
            }

            let t_cpu_start = Instant::now();
            let cpu_hi = !allow_expert_fp16;
            let use_f16_zcpu_h2d = m > ATTN_SUBCHUNK;
            let cpu_gen = if has_cpu {
                // SAFETY: ev_d2h_done synchronized; h_ew holds n_pairs valid f32s.
                let ew_host = unsafe {
                    core::slice::from_raw_parts(self.h_ew.as_ptr() as *const f32, n_pairs)
                };
                if use_f16_zcpu_h2d {
                    // SAFETY: h_z_cpu is exclusively owned by CPU MoE pool until wait_layer completes and holds m * HY4_D f32s >= m * HY4_D u16s.
                    let zcpu_f16_host = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.h_z_cpu.as_mut_ptr() as *mut u16,
                            m * HY4_D,
                        )
                    };
                    if use_f16_zin_d2h {
                        // SAFETY: ev_d2h_done synchronized; h_z_in holds m * HY4_D valid u16 fp16 values.
                        let zin_f16_host = unsafe {
                            core::slice::from_raw_parts(
                                self.h_z_in.as_ptr() as *const u16,
                                m * HY4_D,
                            )
                        };
                        Some(self.moe_pool.submit_layer_f16_out_f16_async(
                            &self.weights.arena,
                            ml,
                            m,
                            zin_f16_host,
                            &self.scratch_cpu_eids[..n_pairs],
                            ew_host,
                            zcpu_f16_host,
                            cpu_hi,
                            2,
                        ))
                    } else {
                        // SAFETY: ev_d2h_done synchronized; h_z_in holds m * HY4_D valid f32s.
                        let zin_host = unsafe {
                            core::slice::from_raw_parts(
                                self.h_z_in.as_ptr() as *const f32,
                                m * HY4_D,
                            )
                        };
                        Some(self.moe_pool.submit_layer_f32_out_f16_async(
                            &self.weights.arena,
                            ml,
                            m,
                            zin_host,
                            &self.scratch_cpu_eids[..n_pairs],
                            ew_host,
                            zcpu_f16_host,
                            cpu_hi,
                            2,
                        ))
                    }
                } else {
                    // SAFETY: h_z_cpu is exclusively owned by CPU MoE pool until wait_layer completes.
                    let zcpu_host = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.h_z_cpu.as_mut_ptr() as *mut f32,
                            m * HY4_D,
                        )
                    };
                    if use_f16_zin_d2h {
                        // SAFETY: ev_d2h_done synchronized; h_z_in holds m * HY4_D valid u16 fp16 values.
                        let zin_f16_host = unsafe {
                            core::slice::from_raw_parts(
                                self.h_z_in.as_ptr() as *const u16,
                                m * HY4_D,
                            )
                        };
                        Some(self.moe_pool.submit_layer_f16_async(
                            &self.weights.arena,
                            ml,
                            m,
                            zin_f16_host,
                            &self.scratch_cpu_eids[..n_pairs],
                            ew_host,
                            zcpu_host,
                            cpu_hi,
                            2,
                        ))
                    } else {
                        // SAFETY: ev_d2h_done synchronized; h_z_in holds m * HY4_D valid f32s.
                        let zin_host = unsafe {
                            core::slice::from_raw_parts(
                                self.h_z_in.as_ptr() as *const f32,
                                m * HY4_D,
                            )
                        };
                        Some(self.moe_pool.submit_layer_f32_async(
                            &self.weights.arena,
                            ml,
                            m,
                            zin_host,
                            &self.scratch_cpu_eids[..n_pairs],
                            ew_host,
                            zcpu_host,
                            cpu_hi,
                            2,
                        ))
                    }
                }
            } else {
                None
            };

            let pcie_prequeued = if is_prefill && !self.scratch_pcie_eids.is_empty() {
                let t_pcie_pre = Instant::now();
                let first_eid = self.scratch_pcie_eids[0];
                let skip0 =
                    self.can_skip_pcie_repack(self.scratch_miss_counts[first_eid], allow_expert_fp16);
                let b0 = self.enqueue_pcie_upload(0, ml, first_eid, skip0)?;
                step_telem.pcie_bytes_moved = step_telem.pcie_bytes_moved.saturating_add(b0);
                if self.scratch_pcie_eids.len() > 1 {
                    let second_eid = self.scratch_pcie_eids[1];
                    let skip1 = self.can_skip_pcie_repack(
                        self.scratch_miss_counts[second_eid],
                        allow_expert_fp16,
                    );
                    let b1 = self.enqueue_pcie_upload(1, ml, second_eid, skip1)?;
                    step_telem.pcie_bytes_moved = step_telem.pcie_bytes_moved.saturating_add(b1);
                }
                step_telem.pcie_dma_us = step_telem
                    .pcie_dma_us
                    .saturating_add(t_pcie_pre.elapsed().as_micros() as u64);
                true
            } else {
                false
            };

            if is_prefill && self.vcache.n_slots > 0 {
                let large_prefill = m >= ATTN_SUBCHUNK;
                for (e, &cnt) in pf_vcache_cnt.iter().enumerate() {
                    if cnt > 0 {
                        let res_slot = self.vram_experts[base_ml + e]
                            .and_then(|ge| ge.slot_index());
                        if large_prefill {
                            self.vcache.record_prefill_chunk_access(ml, e, cnt, res_slot);
                        } else {
                            let reps = if cnt >= 64 {
                                4usize
                            } else if cnt >= 16 {
                                3usize
                            } else if cnt >= 4 {
                                2usize
                            } else {
                                1usize
                            };
                            self.vcache.touch_decode_hit(ml, e, 0.0625, res_slot);
                            for _ in 1..reps {
                                self.vcache.record_access(ml, e, 0.0625);
                            }
                        }
                    }
                }
            }

            {
                // SAFETY: ev_d2h_done synchronized; h_eids holds n_pairs valid i32s.
                let eids_host = unsafe {
                    core::slice::from_raw_parts(self.h_eids.as_ptr() as *const i32, n_pairs)
                };
                // SAFETY: ev_d2h_done synchronized; h_ew holds n_pairs valid f32s.
                let ew_host = unsafe {
                    core::slice::from_raw_parts(self.h_ew.as_ptr() as *const f32, n_pairs)
                };
                if !is_prefill {
                    self.scratch_pos_of[..n_pairs].fill(-1);
                }
                self.scratch_gpu_q_flat.clear();
                self.scratch_gpu_tok_idx.clear();
                self.scratch_gpu_tok_w.clear();
                self.scratch_m1_eids.clear();
                self.scratch_m2_eids.clear();
                if total_gpu_pairs > 0 {
                    self.scratch_gpu_eids.sort_unstable();
                    let mut off = 0usize;
                    if !is_prefill {
                        for &e in &self.scratch_gpu_eids {
                            if self.scratch_gpu_counts[e] == 1 {
                                self.scratch_gpu_offsets[e] = off;
                                self.scratch_gpu_cursors[e] = off;
                                off += 1;
                            }
                        }
                        for &e in &self.scratch_gpu_eids {
                            let cnt = self.scratch_gpu_counts[e];
                            if cnt > 1 {
                                self.scratch_gpu_offsets[e] = off;
                                self.scratch_gpu_cursors[e] = off;
                                off += cnt;
                            }
                        }
                    } else {
                        for &e in &self.scratch_gpu_eids {
                            self.scratch_gpu_offsets[e] = off;
                            self.scratch_gpu_cursors[e] = off;
                            off += self.scratch_gpu_counts[e];
                        }
                    }
                    for &e in &self.scratch_pcie_eids {
                        self.scratch_gpu_offsets[e] = off;
                        self.scratch_gpu_cursors[e] = off;
                        off += self.scratch_miss_counts[e];
                    }
                    if is_prefill {
                        self.scratch_gpu_tok_idx.resize(total_gpu_pairs, 0);
                        self.scratch_gpu_tok_w.resize(total_gpu_pairs, 0.0);
                        for q in 0..n_pairs {
                            if self.scratch_cpu_eids[q] < 0 {
                                let e = eids_host[q] as usize;
                                let dst = self.scratch_gpu_cursors[e];
                                self.scratch_gpu_tok_idx[dst] = (q / HY4_TOPK) as i32;
                                self.scratch_gpu_tok_w[dst] = ew_host[q];
                                self.scratch_gpu_cursors[e] = dst + 1;
                            }
                        }
                    } else {
                        self.scratch_gpu_q_flat.resize(total_gpu_pairs, 0);
                        for q in 0..n_pairs {
                            if self.scratch_cpu_eids[q] < 0 {
                                let e = eids_host[q] as usize;
                                let dst = self.scratch_gpu_cursors[e];
                                self.scratch_gpu_q_flat[dst] = q;
                                self.scratch_gpu_cursors[e] = dst + 1;
                            }
                        }
                        self.scratch_gpu_tok_idx.resize(total_gpu_pairs, 0);
                        for (p_cur, &q) in self.scratch_gpu_q_flat.iter().enumerate() {
                            self.scratch_pos_of[q] = p_cur as i32;
                            self.scratch_gpu_tok_idx[p_cur] = (q / HY4_TOPK) as i32;
                        }
                        for &eid in &self.scratch_gpu_eids {
                            let mg = self.scratch_gpu_counts[eid];
                            let p_off = self.scratch_gpu_offsets[eid];
                            if mg == 1 {
                                let tok = self.scratch_gpu_tok_idx[p_off] as usize;
                                self.scratch_m1_eids.push((eid, tok, p_off));
                            } else {
                                self.scratch_m2_eids.push((eid, mg, p_off));
                            }
                        }
                    }
                }
            }

            if has_cpu {
                self.scratch_cpu_unique_eids.clear();
                for &e_i in &self.scratch_cpu_eids[..n_pairs] {
                    if e_i >= 0 {
                        let eu = e_i as usize;
                        if eu < HY4_E && self.scratch_cpu_seen[eu] == 0 {
                            self.scratch_cpu_seen[eu] = 1;
                            self.scratch_cpu_unique_eids.push(eu);
                        }
                    }
                }
                for &eu in &self.scratch_cpu_unique_eids {
                    self.scratch_cpu_seen[eu] = 0;
                    if let Some((meta, _)) = self.weights.arena.expert(ml, eu) {
                        step_telem.ddr4_bytes_moved = step_telem
                            .ddr4_bytes_moved
                            .saturating_add(meta.body_bytes as u64);
                    }
                }
            }

            let n_gp = self.scratch_gpu_eids.len();
            let n_pcie = self.scratch_pcie_eids.len();
            let mut pos_of_on_d2h = false;
            let mut tasks_waited = false;
            if total_gpu_pairs > 0 {
                let use_fused_decode_gpu = !is_prefill
                    && m <= 8
                    && n_pcie == 0
                    && self.scratch_m1_eids.len() + self.scratch_m2_eids.len()
                        <= MAX_GPU_MOE_TASKS
                    && self.scratch_m2_eids.iter().all(|&(_, mg, _)| mg <= 8)
                    && 8 + total_gpu_pairs <= ATTN_SUBCHUNK
                    && (8 + total_gpu_pairs) * HY4_D * 2 <= self.d_q12.bytes();
                let need_tok_idx_h2d = is_prefill
                    || (!use_fused_decode_gpu && !self.scratch_m2_eids.is_empty())
                    || self
                        .scratch_pcie_eids
                        .iter()
                        .any(|&e| self.scratch_miss_counts[e] > 1);
                if need_tok_idx_h2d {
                    // SAFETY: h_gpu_tok_idx holds at least max_chunk * HY4_TOPK i32 elements.
                    let idx_host = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.h_gpu_tok_idx.as_mut_ptr() as *mut i32,
                            self.scratch_gpu_tok_idx.len(),
                        )
                    };
                    idx_host.copy_from_slice(&self.scratch_gpu_tok_idx);
                    self.d_gpu_tok_idx.upload_async(idx_host, &self.stream)?;
                    step_telem.pcie_bytes_moved = step_telem
                        .pcie_bytes_moved
                        .saturating_add((self.scratch_gpu_tok_idx.len() * 4) as u64);
                }
                if is_prefill {
                    // SAFETY: h_gpu_tok_w holds at least max_chunk * HY4_TOPK f32 elements.
                    let w_host = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.h_gpu_tok_w.as_mut_ptr() as *mut f32,
                            self.scratch_gpu_tok_w.len(),
                        )
                    };
                    w_host.copy_from_slice(&self.scratch_gpu_tok_w);
                    self.d_gpu_tok_w.upload_async(w_host, &self.stream)?;
                    step_telem.pcie_bytes_moved = step_telem
                        .pcie_bytes_moved
                        .saturating_add((self.scratch_gpu_tok_w.len() * 4) as u64);
                    let mut n_z = (m * HY4_D) as i32;
                    let mut pzo = self.d_z_out.as_device_ptr();
                    // SAFETY: d_z_out holds m * HY4_D f32 elements within allocated device buffer.
                    unsafe {
                        let mut a: [*mut c_void; 2] = [
                            &mut pzo as *mut _ as *mut c_void,
                            &mut n_z as *mut _ as *mut c_void,
                        ];
                        self.kernels.k_zero_f32.launch(
                            (((m * HY4_D + 255) / 256) as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut a,
                        )?;
                    }
                } else {
                    // SAFETY: h_pos_of holds at least ATTN_SUBCHUNK * HY4_TOPK i32 elements.
                    let pos_of_s = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.h_pos_of.as_mut_ptr() as *mut i32,
                            n_pairs,
                        )
                    };
                    pos_of_s.copy_from_slice(&self.scratch_pos_of[..n_pairs]);
                    self.d_pos_of.upload_async(pos_of_s, &self.stream_d2h)?;
                    pos_of_on_d2h = true;
                    step_telem.pcie_bytes_moved = step_telem
                        .pcie_bytes_moved
                        .saturating_add((n_pairs * 4) as u64);
                }
            }

            let mut d2d_swaps = 0usize;
            if is_prefill {
                let vram_base_opt = self.d_vram_experts.as_ref().map(|b| b.as_device_ptr());
                let y_base = self.d_y_pairs.as_device_ptr();
                if n_pcie > 0 {
                    let t_pcie_loop = Instant::now();
                    if !pcie_prequeued {
                        let first_eid = self.scratch_pcie_eids[0];
                        let skip0 = self.can_skip_pcie_repack(
                            self.scratch_miss_counts[first_eid],
                            allow_expert_fp16,
                        );
                        let b0 = self.enqueue_pcie_upload(0, ml, first_eid, skip0)?;
                        step_telem.pcie_bytes_moved =
                            step_telem.pcie_bytes_moved.saturating_add(b0);
                        if n_pcie > 1 {
                            let second_eid = self.scratch_pcie_eids[1];
                            let skip1 = self.can_skip_pcie_repack(
                                self.scratch_miss_counts[second_eid],
                                allow_expert_fp16,
                            );
                            let b1 = self.enqueue_pcie_upload(1, ml, second_eid, skip1)?;
                            step_telem.pcie_bytes_moved =
                                step_telem.pcie_bytes_moved.saturating_add(b1);
                        }
                    }
                    let mut gi = 0usize;
                    if vram_base_opt.is_none() {
                        for &eid in &self.scratch_gpu_eids {
                            self.scratch_gpu_counts[eid] = 0;
                        }
                        gi = n_gp;
                    } else if n_gp > 0 {
                        let base = vram_base_opt.unwrap_or(0);
                        let target0 = (n_gp / (n_pcie + 1)).max(1).min(n_gp);
                        while gi < target0 {
                            let eid = self.scratch_gpu_eids[gi];
                            let mg = self.scratch_gpu_counts[eid];
                            let p_off = self.scratch_gpu_offsets[eid];
                            self.scratch_gpu_counts[eid] = 0;
                            let ge = self.vram_experts[base_ml + eid].ok_or_else(|| {
                                format!("missing vram expert entry ml={ml} eid={eid}")
                            })?;
                            if let Some((meta, _)) = self.weights.arena.expert(ml, eid) {
                                step_telem.vram_bytes_moved = step_telem
                                    .vram_bytes_moved
                                    .saturating_add(meta.body_bytes as u64);
                            }
                            self.launch_one_gpu_expert(
                                base,
                                ge.dev_offset,
                                ge.dn_off,
                                ge.gu_code,
                                ge.dn_code,
                                mg,
                                p_off,
                                y_base,
                                cfg.swiglu_limit,
                                allow_expert_fp16,
                            )?;
                            self.scatter_add_gpu_expert(mg, p_off)?;
                            gi += 1;
                        }
                    }

                    for pi in 0..n_pcie {
                        let buf = pi & 1;
                        let eid = self.scratch_pcie_eids[pi];
                        let mg = self.scratch_miss_counts[eid];
                        let p_off = self.scratch_gpu_offsets[eid];
                        self.scratch_miss_counts[eid] = 0;
                        self.stream.wait_event(&self.ev_pcie_ready[buf])?;
                        if let Some((body_bytes, dn_off, gu_code, dn_code)) = self
                            .weights
                            .arena
                            .expert(ml, eid)
                            .map(|(mt, _)| (mt.body_bytes, mt.dn_off, mt.gu_code, mt.dn_code))
                        {
                            let scratch_ptr = self.pcie_scratch_ptr(buf);
                            let is_r4 = self.can_skip_pcie_repack(mg, allow_expert_fp16);
                            step_telem.vram_bytes_moved = step_telem
                                .vram_bytes_moved
                                .saturating_add(body_bytes as u64);
                            self.launch_one_gpu_expert_with_layout(
                                scratch_ptr,
                                0,
                                dn_off,
                                gu_code,
                                dn_code,
                                mg,
                                p_off,
                                y_base,
                                cfg.swiglu_limit,
                                allow_expert_fp16,
                                is_r4,
                            )?;
                            self.scatter_add_gpu_expert(mg, p_off)?;
                            if m >= ATTN_SUBCHUNK
                                && self.vcache.n_slots > 0
                                && d2d_swaps < PREFILL_D2D_MAX_SWAPS_PER_LAYER
                            {
                                if let Some(ref vram_buf) = self.d_vram_experts {
                                    if let Some(cmd) =
                                        self.vcache.try_promote_prefill_eid_with_active(
                                            ml,
                                            eid,
                                            &mut self.vram_experts,
                                            body_bytes,
                                            dn_off,
                                            gu_code,
                                            dn_code,
                                            Some(&active_mask),
                                        )
                                    {
                                        if is_r4 {
                                            self.promote_r4_expert_to_vram_soa8(
                                                vram_buf,
                                                cmd.dev_offset,
                                                scratch_ptr,
                                                dn_off,
                                                gu_code,
                                                dn_code,
                                            )?;
                                        } else {
                                            vram_buf.copy_from_dev_async(
                                                cmd.dev_offset,
                                                scratch_ptr,
                                                body_bytes,
                                                &self.stream,
                                            )?;
                                        }
                                        step_telem.vram_bytes_moved = step_telem
                                            .vram_bytes_moved
                                            .saturating_add(body_bytes as u64);
                                        self.pending_d2d_promotes.push(cmd);
                                        d2d_swaps += 1;
                                    }
                                }
                            }
                        }
                        self.ev_pcie_done[buf].record(&self.stream)?;
                        if pi + 2 < n_pcie {
                            let next_eid = self.scratch_pcie_eids[pi + 2];
                            let skip_next = self.can_skip_pcie_repack(
                                self.scratch_miss_counts[next_eid],
                                allow_expert_fp16,
                            );
                            let next_bytes =
                                self.enqueue_pcie_upload(buf, ml, next_eid, skip_next)?;
                            step_telem.pcie_bytes_moved =
                                step_telem.pcie_bytes_moved.saturating_add(next_bytes);
                        }
                        if let Some(base) = vram_base_opt {
                            let target_gi = (((pi + 2) * n_gp) / (n_pcie + 1)).min(n_gp);
                            while gi < target_gi {
                                let geid = self.scratch_gpu_eids[gi];
                                let gmg = self.scratch_gpu_counts[geid];
                                let gp_off = self.scratch_gpu_offsets[geid];
                                self.scratch_gpu_counts[geid] = 0;
                                let ge = self.vram_experts[base_ml + geid].ok_or_else(|| {
                                    format!("missing vram expert entry ml={ml} eid={geid}")
                                })?;
                                if let Some((meta, _)) = self.weights.arena.expert(ml, geid) {
                                    step_telem.vram_bytes_moved = step_telem
                                        .vram_bytes_moved
                                        .saturating_add(meta.body_bytes as u64);
                                }
                                self.launch_one_gpu_expert(
                                    base,
                                    ge.dev_offset,
                                    ge.dn_off,
                                    ge.gu_code,
                                    ge.dn_code,
                                    gmg,
                                    gp_off,
                                    y_base,
                                    cfg.swiglu_limit,
                                    allow_expert_fp16,
                                )?;
                                self.scatter_add_gpu_expert(gmg, gp_off)?;
                                gi += 1;
                            }
                        }
                    }

                    if let Some(base) = vram_base_opt {
                        while gi < n_gp {
                            let geid = self.scratch_gpu_eids[gi];
                            let gmg = self.scratch_gpu_counts[geid];
                            let gp_off = self.scratch_gpu_offsets[geid];
                            self.scratch_gpu_counts[geid] = 0;
                            let ge = self.vram_experts[base_ml + geid].ok_or_else(|| {
                                format!("missing vram expert entry ml={ml} eid={geid}")
                            })?;
                            if let Some((meta, _)) = self.weights.arena.expert(ml, geid) {
                                step_telem.vram_bytes_moved = step_telem
                                    .vram_bytes_moved
                                    .saturating_add(meta.body_bytes as u64);
                            }
                            self.launch_one_gpu_expert(
                                base,
                                ge.dev_offset,
                                ge.dn_off,
                                ge.gu_code,
                                ge.dn_code,
                                gmg,
                                gp_off,
                                y_base,
                                cfg.swiglu_limit,
                                allow_expert_fp16,
                            )?;
                            self.scatter_add_gpu_expert(gmg, gp_off)?;
                            gi += 1;
                        }
                    }
                    step_telem.pcie_dma_us = step_telem
                        .pcie_dma_us
                        .saturating_add(t_pcie_loop.elapsed().as_micros() as u64);
                } else if n_gp > 0 {
                    let t_vram_exp = Instant::now();
                    if let Some(base) = vram_base_opt {
                        for gi in 0..n_gp {
                            let eid = self.scratch_gpu_eids[gi];
                            let mg = self.scratch_gpu_counts[eid];
                            let p_off = self.scratch_gpu_offsets[eid];
                            self.scratch_gpu_counts[eid] = 0;
                            let ge = self.vram_experts[base_ml + eid].ok_or_else(|| {
                                format!("missing vram expert entry ml={ml} eid={eid}")
                            })?;
                            if let Some((meta, _)) = self.weights.arena.expert(ml, eid) {
                                step_telem.vram_bytes_moved = step_telem
                                    .vram_bytes_moved
                                    .saturating_add(meta.body_bytes as u64);
                            }
                            self.launch_one_gpu_expert(
                                base,
                                ge.dev_offset,
                                ge.dn_off,
                                ge.gu_code,
                                ge.dn_code,
                                mg,
                                p_off,
                                y_base,
                                cfg.swiglu_limit,
                                allow_expert_fp16,
                            )?;
                            self.scatter_add_gpu_expert(mg, p_off)?;
                        }
                    } else {
                        for &eid in &self.scratch_gpu_eids {
                            self.scratch_gpu_counts[eid] = 0;
                        }
                    }
                    step_telem.gpu_trunk_us = step_telem
                        .gpu_trunk_us
                        .saturating_add(t_vram_exp.elapsed().as_micros() as u64);
                }
            } else {
                if n_pcie > 0 {
                    let t_pcie_first = Instant::now();
                    let first_eid = self.scratch_pcie_eids[0];
                    let first_bytes = self.enqueue_pcie_upload(0, ml, first_eid, false)?;
                    step_telem.pcie_bytes_moved =
                        step_telem.pcie_bytes_moved.saturating_add(first_bytes);
                    if n_pcie > 1 {
                        let second_eid = self.scratch_pcie_eids[1];
                        let second_bytes = self.enqueue_pcie_upload(1, ml, second_eid, false)?;
                        step_telem.pcie_bytes_moved =
                            step_telem.pcie_bytes_moved.saturating_add(second_bytes);
                    }
                    step_telem.pcie_dma_us = step_telem
                        .pcie_dma_us
                        .saturating_add(t_pcie_first.elapsed().as_micros() as u64);
                }
                if n_gp > 0 {
                    let t_vram_exp = Instant::now();
                    if let Some(base) = self.d_vram_experts.as_ref().map(|b| b.as_device_ptr()) {
                        let mut total_res_pairs = self.scratch_m1_eids.len();
                        let mut all_m2_le8 = true;
                        for &(eid, _, _) in &self.scratch_m1_eids {
                            self.scratch_gpu_counts[eid] = 0;
                            if let Some((meta, _)) = self.weights.arena.expert(ml, eid) {
                                step_telem.vram_bytes_moved = step_telem
                                    .vram_bytes_moved
                                    .saturating_add(meta.body_bytes as u64);
                            }
                        }
                        for &(eid, mg, _) in &self.scratch_m2_eids {
                            self.scratch_gpu_counts[eid] = 0;
                            total_res_pairs += mg;
                            if mg > 8 {
                                all_m2_le8 = false;
                            }
                            if let Some((meta, _)) = self.weights.arena.expert(ml, eid) {
                                step_telem.vram_bytes_moved = step_telem
                                    .vram_bytes_moved
                                    .saturating_add(meta.body_bytes as u64);
                            }
                        }
                        if m <= 8
                            && all_m2_le8
                            && 8 + total_res_pairs <= ATTN_SUBCHUNK
                            && (8 + total_res_pairs) * HY4_D * 2 <= self.d_q12.bytes()
                            && self.scratch_m1_eids.len() + self.scratch_m2_eids.len()
                                <= MAX_GPU_MOE_TASKS
                        {
                            self.launch_decode_gpu_experts_batched_soa8(
                                base,
                                ml,
                                m,
                                cfg.swiglu_limit,
                                true,
                            )?;
                            tasks_waited = true;
                        } else {
                            if !self.scratch_m1_eids.is_empty() {
                                self.launch_m1_gpu_experts_batched(
                                    base,
                                    ml,
                                    m,
                                    cfg.swiglu_limit,
                                )?;
                            }
                            let y_base = self.d_y_pairs.as_device_ptr();
                            for gi in 0..self.scratch_m2_eids.len() {
                                let (eid, mg, p_off) = self.scratch_m2_eids[gi];
                                let ge = self.vram_experts[base_ml + eid].ok_or_else(|| {
                                    format!("missing vram expert entry ml={ml} eid={eid}")
                                })?;
                                let y_out = y_base + (p_off * HY4_D * 4) as u64;
                                self.launch_one_gpu_expert(
                                    base,
                                    ge.dev_offset,
                                    ge.dn_off,
                                    ge.gu_code,
                                    ge.dn_code,
                                    mg,
                                    p_off,
                                    y_out,
                                    cfg.swiglu_limit,
                                    allow_expert_fp16,
                                )?;
                            }
                        }
                    } else {
                        for &eid in &self.scratch_gpu_eids {
                            self.scratch_gpu_counts[eid] = 0;
                        }
                    }
                    step_telem.gpu_trunk_us = step_telem
                        .gpu_trunk_us
                        .saturating_add(t_vram_exp.elapsed().as_micros() as u64);
                }
                if n_pcie > 0 {
                    let t_pcie_loop = Instant::now();
                    let y_base = self.d_y_pairs.as_device_ptr();
                    let mut zin_q8_valid = true;
                    for pi in 0..n_pcie {
                        let buf = pi & 1;
                        let eid = self.scratch_pcie_eids[pi];
                        let mg = self.scratch_miss_counts[eid];
                        let p_off = self.scratch_gpu_offsets[eid];
                        self.scratch_miss_counts[eid] = 0;
                        self.stream.wait_event(&self.ev_pcie_ready[buf])?;
                        if let Some((body_bytes, dn_off, gu_code, dn_code)) = self
                            .weights
                            .arena
                            .expert(ml, eid)
                            .map(|(mt, _)| (mt.body_bytes, mt.dn_off, mt.gu_code, mt.dn_code))
                        {
                            let scratch_ptr = self.pcie_scratch_ptr(buf);
                            let y_out = y_base + (p_off * HY4_D * 4) as u64;
                            step_telem.vram_bytes_moved = step_telem
                                .vram_bytes_moved
                                .saturating_add(body_bytes as u64);
                            if mg == 1 {
                                if !zin_q8_valid {
                                    self.quantize_q8_chunk(
                                        self.d_z_in.as_device_ptr(),
                                        HY4_D,
                                        m,
                                        self.moe_hi,
                                    )?;
                                    zin_q8_valid = true;
                                }
                                let tok = self.scratch_gpu_tok_idx[p_off] as usize;
                                self.launch_one_gpu_expert_m1_direct(
                                    scratch_ptr,
                                    0,
                                    dn_off,
                                    gu_code,
                                    dn_code,
                                    tok,
                                    y_out,
                                    cfg.swiglu_limit,
                                )?;
                            } else {
                                self.launch_one_gpu_expert(
                                    scratch_ptr,
                                    0,
                                    dn_off,
                                    gu_code,
                                    dn_code,
                                    mg,
                                    p_off,
                                    y_out,
                                    cfg.swiglu_limit,
                                    allow_expert_fp16,
                                )?;
                                zin_q8_valid = false;
                            }
                            if self.vcache.n_slots > 0
                                && d2d_swaps < self.vcache_max_swaps
                                && self.vcache.remaining_step_swap_budget() > 0
                            {
                                if let Some(ref vram_buf) = self.d_vram_experts {
                                    if let Some(cmd) = self.vcache.try_promote_eid_with_active(
                                        ml,
                                        eid,
                                        &mut self.vram_experts,
                                        body_bytes,
                                        dn_off,
                                        gu_code,
                                        dn_code,
                                        Some(&active_mask),
                                    ) {
                                        vram_buf.copy_from_dev_async(
                                            cmd.dev_offset,
                                            scratch_ptr,
                                            body_bytes,
                                            &self.stream,
                                        )?;
                                        step_telem.vram_bytes_moved = step_telem
                                            .vram_bytes_moved
                                            .saturating_add(body_bytes as u64);
                                        self.pending_d2d_promotes.push(cmd);
                                        d2d_swaps += 1;
                                    }
                                }
                            }
                        }
                        self.ev_pcie_done[buf].record(&self.stream)?;
                        if pi + 2 < n_pcie {
                            let next_eid = self.scratch_pcie_eids[pi + 2];
                            let next_bytes = self.enqueue_pcie_upload(buf, ml, next_eid, false)?;
                            step_telem.pcie_bytes_moved =
                                step_telem.pcie_bytes_moved.saturating_add(next_bytes);
                        }
                    }
                    step_telem.pcie_dma_us = step_telem
                        .pcie_dma_us
                        .saturating_add(t_pcie_loop.elapsed().as_micros() as u64);
                }
            }
            prof.gpu_moe_us += t_gpu_moe.elapsed().as_micros() as u64;

            step_d2d_swaps = step_d2d_swaps.saturating_add(d2d_swaps);
            let rem_swaps = self
                .vcache_max_swaps
                .saturating_sub(d2d_swaps)
                .min(self.vcache.remaining_step_swap_budget());
            if self.vcache.n_slots > 0
                && !is_prefill
                && rem_swaps > 0
                && !self.scratch_layer_misses.is_empty()
            {
                let t_vprom = Instant::now();
                let prom_bytes = self.schedule_vcache_decode_promotes_with_active(
                    ml,
                    rem_swaps,
                    &active_mask,
                )?;
                step_telem.pcie_bytes_moved =
                    step_telem.pcie_bytes_moved.saturating_add(prom_bytes);
                step_telem.pcie_dma_us = step_telem
                    .pcie_dma_us
                    .saturating_add(t_vprom.elapsed().as_micros() as u64);
            }

            if let Some(g) = cpu_gen {
                self.moe_pool.wait_layer(g);
                self.weights
                    .arena
                    .release_layer_mmap_pages(ml, &self.scratch_cpu_eids[..n_pairs]);
                let cpu_us = t_cpu_start.elapsed().as_micros() as u64;
                prof.cpu_moe_us += cpu_us;
                step_telem.cpu_moe_us = step_telem.cpu_moe_us.saturating_add(cpu_us);
            }

            let t_up = Instant::now();
            if use_part_c_graph {
                if total_gpu_pairs == 0 {
                    // SAFETY: h_pos_of holds at least ATTN_SUBCHUNK * HY4_TOPK i32 elements.
                    let pos_of_s = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.h_pos_of.as_mut_ptr() as *mut i32,
                            n_pairs,
                        )
                    };
                    pos_of_s.fill(-1);
                    self.d_pos_of.upload_async(pos_of_s, &self.stream_d2h)?;
                    step_telem.pcie_bytes_moved = step_telem
                        .pcie_bytes_moved
                        .saturating_add((n_pairs * 4) as u64);
                }
                // SAFETY: h_moe_pair_task holds at least 1 i32 exclusively for has_cpu_flag upload.
                let flag_s = unsafe {
                    core::slice::from_raw_parts_mut(
                        self.h_moe_pair_task.as_mut_ptr() as *mut i32,
                        1,
                    )
                };
                flag_s[0] = if has_cpu { 1 } else { 0 };
                self.d_moe_pair_task.upload_async(flag_s, &self.stream_d2h)?;
                if has_cpu {
                    // SAFETY: wait_layer finished writing h_z_cpu with m * HY4_D f32s.
                    let zcpu_host = unsafe {
                        core::slice::from_raw_parts(self.h_z_cpu.as_ptr() as *const f32, m * HY4_D)
                    };
                    self.d_z_cpu.upload_async(zcpu_host, &self.stream_d2h)?;
                    step_telem.pcie_bytes_moved = step_telem
                        .pcie_bytes_moved
                        .saturating_add((m * HY4_D * 4) as u64);
                }
                self.ev_zcpu_ready.record(&self.stream_d2h)?;
                self.stream.wait_event(&self.ev_zcpu_ready)?;

                let chain_next_a = il + 1 < cfg.n_layers && !self.has_engram_layer(il + 1);
                if has_graph_ready {
                    self.decode_graphs
                        .peek(&graph_key)
                        .and_then(|gs| gs.part_c[il].as_ref())
                        .ok_or_else(|| format!("missing part_c graph m={m} layer={il}"))?
                        .launch(&self.stream)?;
                } else if let Some(ref mut cs) = capture_set {
                    let next_plan = if chain_next_a {
                        if self.layers[il + 1].is_swa {
                            swa_split_plan
                        } else {
                            dsa_split_plan
                        }
                    } else {
                        None
                    };
                    let g = self.stream.capture_graph(|_| {
                        self.launch_layer_part_c_decode_graph(il, m, hi)?;
                        if chain_next_a {
                            self.launch_layer_part_a(
                                il + 1,
                                m,
                                max_blocks,
                                hi,
                                fp16_i,
                                kv_q8_i,
                                None,
                                any_sparse_decode,
                                next_plan,
                            )?;
                        }
                        Ok(())
                    })?;
                    g.launch(&self.stream)?;
                    cs.part_c.push(Some(g));
                }
                if chain_next_a {
                    part_a_merged_until = il + 2;
                }
            } else {
                if has_cpu {
                    if use_f16_zcpu_h2d {
                        // SAFETY: wait_layer finished writing h_z_cpu with m * HY4_D u16 fp16 values.
                        let zcpu_f16_host = unsafe {
                            core::slice::from_raw_parts(
                                self.h_z_cpu.as_ptr() as *const u16,
                                m * HY4_D,
                            )
                        };
                        self.d_z_cpu.upload_async(zcpu_f16_host, &self.stream_d2h)?;
                        self.ev_zcpu_ready.record(&self.stream_d2h)?;
                        self.stream.wait_event(&self.ev_zcpu_ready)?;
                        step_telem.pcie_bytes_moved = step_telem
                            .pcie_bytes_moved
                            .saturating_add((m * HY4_D * 2) as u64);
                    } else {
                        // SAFETY: wait_layer finished writing h_z_cpu with m * HY4_D f32s.
                        let zcpu_host = unsafe {
                            core::slice::from_raw_parts(
                                self.h_z_cpu.as_ptr() as *const f32,
                                m * HY4_D,
                            )
                        };
                        self.d_z_cpu.upload_async(zcpu_host, &self.stream_d2h)?;
                        self.ev_zcpu_ready.record(&self.stream_d2h)?;
                        self.stream.wait_event(&self.ev_zcpu_ready)?;
                        step_telem.pcie_bytes_moved = step_telem
                            .pcie_bytes_moved
                            .saturating_add((m * HY4_D * 4) as u64);
                    }
                }
                if total_gpu_pairs == 0 {
                    if has_cpu && !use_f16_zcpu_h2d {
                        self.d_z_out.copy_from_dev_async(
                            0,
                            self.d_z_cpu.as_device_ptr(),
                            m * HY4_D * 4,
                            &self.stream,
                        )?;
                    } else {
                        let mut n_z = (m * HY4_D) as i32;
                        let mut pzo = self.d_z_out.as_device_ptr();
                        // SAFETY: d_z_out holds m * HY4_D f32 elements within allocated device buffer.
                        unsafe {
                            let mut a: [*mut c_void; 2] = [
                                &mut pzo as *mut _ as *mut c_void,
                                &mut n_z as *mut _ as *mut c_void,
                            ];
                            self.kernels.k_zero_f32.launch(
                                (((m * HY4_D + 255) / 256) as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut a,
                            )?;
                        }
                        if has_cpu && use_f16_zcpu_h2d {
                            self.launch_add_vec_f16_to_f32(
                                self.d_z_out.as_device_ptr(),
                                self.d_z_cpu.as_device_ptr(),
                                m * HY4_D,
                            )?;
                        }
                    }
                } else if is_prefill {
                    if has_cpu {
                        if use_f16_zcpu_h2d {
                            self.launch_add_vec_f16_to_f32(
                                self.d_z_out.as_device_ptr(),
                                self.d_z_cpu.as_device_ptr(),
                                m * HY4_D,
                            )?;
                        } else {
                            let mut n_add = (m * HY4_D) as i32;
                            let (mut pd, mut ps) = (
                                self.d_z_out.as_device_ptr(),
                                self.d_z_cpu.as_device_ptr(),
                            );
                            // SAFETY: d_z_out and d_z_cpu hold m * HY4_D f32s.
                            unsafe {
                                let mut a: [*mut c_void; 3] = [
                                    &mut pd as *mut _ as *mut c_void,
                                    &mut ps as *mut _ as *mut c_void,
                                    &mut n_add as *mut _ as *mut c_void,
                                ];
                                self.kernels.k_add_vec.launch(
                                    (((m * HY4_D + 255) / 256) as u32, 1, 1),
                                    (256, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut a,
                                )?;
                            }
                        }
                    }
                } else {
                    if pos_of_on_d2h && !tasks_waited && !has_cpu {
                        self.ev_tasks_ready.record(&self.stream_d2h)?;
                        self.stream.wait_event(&self.ev_tasks_ready)?;
                    }
                    let (mut pyp, mut ppo, mut pew, mut pcpu, mut pzout) = (
                        self.d_y_pairs.as_device_ptr(),
                        self.d_pos_of.as_device_ptr(),
                        self.d_ew.as_device_ptr(),
                        if has_cpu {
                            self.d_z_cpu.as_device_ptr()
                        } else {
                            0u64
                        },
                        self.d_z_out.as_device_ptr(),
                    );
                    let (mut m_i, mut tk_i, mut d_i) = (m as i32, HY4_TOPK as i32, HY4_D as i32);
                    // SAFETY: expert accumulation pointers cover m x HY4_TOPK x HY4_D within allocated buffers.
                    unsafe {
                        let mut a: [*mut c_void; 8] = [
                            &mut pyp as *mut _ as *mut c_void,
                            &mut ppo as *mut _ as *mut c_void,
                            &mut pew as *mut _ as *mut c_void,
                            &mut pcpu as *mut _ as *mut c_void,
                            &mut pzout as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut tk_i as *mut _ as *mut c_void,
                            &mut d_i as *mut _ as *mut c_void,
                        ];
                        self.kernels.k_expert_accum.launch(
                            (m as u32, ((HY4_D + 255) / 256) as u32, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut a,
                        )?;
                    }
                }

                if use_hoisted_prefill {
                    self.launch_layer_part_c_hoisted(il, m)?;
                } else {
                    let l_routed_up = self.layers[il]
                        .routed_up
                        .ok_or_else(|| format!("missing routed_up on layer {il}"))?;
                    let l_comb_norm = self.layers[il].combine_norm_ptr;
                    let mut sub0 = 0usize;
                    while sub0 < m {
                        let sub_m = (m - sub0).min(ATTN_SUBCHUNK);
                        self.trunk_linear_t(
                            &l_routed_up,
                            self.d_z_out.as_device_ptr() + (sub0 * HY4_D * 4) as u64,
                            self.f2_ptr(),
                            sub_m,
                            hi,
                        )?;
                        self.launch_hc_post_slice(
                            self.f2_ptr(),
                            self.d_f3m.as_device_ptr() + (sub0 * cfg.hidden * 4) as u64,
                            l_comb_norm,
                            sub0,
                            sub_m,
                        )?;
                        sub0 += sub_m;
                    }
                }
            }
            let up_us = t_up.elapsed().as_micros() as u64;
            prof.up_post_us += up_us;
            step_telem.gpu_trunk_us = step_telem.gpu_trunk_us.saturating_add(up_us);
        }

        if let Some(cs) = capture_set {
            self.decode_graphs.insert_synced(graph_key, cs, &self.stream)?;
        }

        if self.vcache.n_slots > 0 {
            self.poll_vcache_completions()?;
            if !self.vcache.in_spec_verify() {
                if m >= 16 {
                    self.vcache.advance_step_prefill();
                } else {
                    self.vcache.advance_step_batch(m, distinct_seqs);
                    if m > 8 {
                        self.vcache.set_step_regime(distinct_seqs, true);
                    }
                }
            }
            if m >= 16 && step_d2d_swaps < 64 {
                let t_reb = Instant::now();
                let reb_bytes = self.rebalance_vcache_prefill(m >= ATTN_SUBCHUNK)?;
                step_telem.pcie_bytes_moved =
                    step_telem.pcie_bytes_moved.saturating_add(reb_bytes);
                step_telem.pcie_dma_us = step_telem
                    .pcie_dma_us
                    .saturating_add(t_reb.elapsed().as_micros() as u64);
            }
        }
        prof.vcache_slots = self.vcache.n_slots as u64;
        prof.vcache_promotes_total = self.vcache.promotes_total;

        self.recorded_steps += 1;
        if self.record_profile_path.is_some() && (self.recorded_steps % 200 == 0) {
            let _ = self.flush_expert_profile();
        }
        self.last_step_had_dfly_top_g = any_sparse_decode
            && m <= MAX_LOGIT_ROWS
            && self.gpu_indexer_enabled
            && self.dfly.is_some();
        if let Some((p0, swa_ring)) = contig_prefill {
            if self.dfly.is_some()
                && self.gpu_indexer_enabled
                && p0 + m as i32 > SPARSE_PREFILL_MIN_POS
                && swa_ring >= 0
                && (swa_ring as usize) < self.dfly_top_g_pos.len()
            {
                self.dfly_top_g_pos[swa_ring as usize] = p0 + m as i32 - 1;
            }
        }

        if step.logit_rows.is_empty() {
            let t_sync = Instant::now();
            self.stream.synchronize()?;
            step_telem.gpu_trunk_us = step_telem
                .gpu_trunk_us
                .saturating_add(t_sync.elapsed().as_micros() as u64);
            let step_total_us = t_step.elapsed().as_micros() as u64;
            let accounted_us = step_telem
                .engram_us
                .saturating_add(step_telem.kv_attn_us)
                .saturating_add(step_telem.gpu_trunk_us)
                .saturating_add(step_telem.cpu_moe_us)
                .saturating_add(step_telem.pcie_dma_us);
            step_telem.other_us = step_total_us.saturating_sub(accounted_us);
            self.telemetry.add_assign(&step_telem);
            self.last_profile = prof;
            self.total_profile.add_assign(&prof);
            return Ok(if compact_req.is_some() {
                StepBatchOut::Compact(Vec::new())
            } else {
                StepBatchOut::Full(Vec::new())
            });
        }

        let t_head = Instant::now();
        let n_emit = step.logit_rows.len();
        let full_seq_rows =
            n_emit == m && step.logit_rows.iter().enumerate().all(|(i, &r)| i == r);

        if full_seq_rows && m <= MAX_LOGIT_ROWS {
            if is_graph_size {
                let need_cap = self
                    .decode_graphs
                    .peek(&graph_key)
                    .map(|g| g.head.is_none())
                    .unwrap_or(false);
                if need_cap {
                    let hg = self
                        .stream
                        .capture_graph(|_| self.launch_head_full(self.d_x.as_device_ptr(), m, hi))?;
                    hg.launch(&self.stream)?;
                    if let Some(gs) = self.decode_graphs.get_mut(&graph_key) {
                        gs.head = Some(hg);
                    }
                } else if let Some(hg) = self
                    .decode_graphs
                    .peek(&graph_key)
                    .and_then(|gs| gs.head.as_ref())
                {
                    hg.launch(&self.stream)?;
                } else {
                    self.launch_head_full(self.d_x.as_device_ptr(), m, hi)?;
                }
            } else {
                self.launch_head_full(self.d_x.as_device_ptr(), m, hi)?;
            }
        } else {
            let row_bytes = cfg.hc_mult * cfg.hidden * 4;
            for (out_i, &r) in step.logit_rows.iter().enumerate() {
                self.d_x_logits.copy_from_dev_async(
                    out_i * row_bytes,
                    self.d_x.as_device_ptr() + (r * row_bytes) as u64,
                    row_bytes,
                    &self.stream,
                )?;
            }
            self.launch_head_full(self.d_x_logits.as_device_ptr(), n_emit, hi)?;
        }

        if let Some(ref mut dfly) = self.dfly {
            for (out_i, &r) in step.logit_rows.iter().enumerate() {
                let ring = step.seq_states[r].swa_ring_id;
                if ring < dfly.has_hidden.len() {
                    dfly.d_h_slots.copy_from_dev_async(
                        ring * DFLY_HIDDEN * 4,
                        self.d_cur.as_device_ptr() + (out_i * DFLY_HIDDEN * 4) as u64,
                        DFLY_HIDDEN * 4,
                        &self.stream,
                    )?;
                    dfly.has_hidden[ring] = true;
                }
            }
        }
        if self.last_step_had_dfly_top_g {
            for &r in step.logit_rows {
                self.sync_dfly_top_g_accepted(
                    step.seq_states[r].swa_ring_id,
                    r,
                    (step.positions[r] + 1) as usize,
                )?;
            }
        }

        let (step_out, logit_pcie_bytes) =
            if let Some((row_margins, row_min_counts, row_sampling_opt)) = compact_req
            {
                let max_margin = row_margins.iter().copied().fold(0.0f32, f32::max);
                let cap = if max_margin <= 0.0 {
                    32usize
                } else {
                    COMPACT_LOGITS_DEFAULT_CAP
                };
                if let Some(row_sampling) = row_sampling_opt {
                    let mut inv_temps = [0.0f32; MAX_LOGIT_ROWS];
                    let mut eff_margins = [0.0f32; MAX_LOGIT_ROWS];
                    for row in 0..n_emit {
                        eff_margins[row] = row_margins.get(row).copied().unwrap_or(max_margin);
                        if let Some(sp) = row_sampling.get(row) {
                            if sp.temperature > 0.0 && sp.top_k != 1 {
                                inv_temps[row] = 1.0 / sp.temperature.max(1e-5);
                            }
                        }
                    }
                    let (compact_rows, mut pcie_bytes) = self.download_logits_compact_with_z_pinned(
                        n_emit,
                        &eff_margins[..n_emit],
                        &inv_temps[..n_emit],
                        cap,
                    )?;
                    let mut need_fallback = [false; MAX_LOGIT_ROWS];
                    let mut any_fallback = false;
                    for row in 0..n_emit {
                        let min_cnt = row_min_counts.get(row).copied().unwrap_or(1);
                        let ok = compact_rows[row].as_ref().is_some_and(|(pairs, z)| {
                            if pairs.len() < min_cnt {
                                return false;
                            }
                            if inv_temps[row] <= 0.0 {
                                return true;
                            }
                            row_sampling
                                .get(row)
                                .is_some_and(|sp| compact_row_covers_top_p(pairs, sp, *z))
                        });
                        if !ok {
                            need_fallback[row] = true;
                            any_fallback = true;
                        }
                    }
                    if any_fallback {
                        let h_base = self.h_logits.as_mut_ptr() as *mut f32;
                        for row in 0..n_emit {
                            if need_fallback[row] {
                                // SAFETY: h_logits holds MAX_LOGIT_ROWS * cfg.vocab f32 elements and row < n_emit <= MAX_LOGIT_ROWS.
                                let row_s = unsafe {
                                    core::slice::from_raw_parts_mut(
                                        h_base.add(row * cfg.vocab),
                                        cfg.vocab,
                                    )
                                };
                                self.download_logits_at_async(row * cfg.vocab * 4, row_s)?;
                                pcie_bytes = pcie_bytes.saturating_add((cfg.vocab * 4) as u64);
                            }
                        }
                        self.stream.synchronize()?;
                    }
                    let mut rows_out = Vec::with_capacity(n_emit);
                    for (row, opt_entry) in compact_rows.into_iter().enumerate() {
                        if !need_fallback[row] {
                            if let Some((pairs, sum_exp_all)) = opt_entry {
                                if inv_temps[row] <= 0.0 {
                                    rows_out.push(LogitRow::Compact(pairs));
                                } else {
                                    rows_out.push(LogitRow::CompactWithZ { pairs, sum_exp_all });
                                }
                                continue;
                            }
                        }
                        // SAFETY: stream synchronized; h_logits holds fallback row at row * cfg.vocab.
                        let row_s = unsafe {
                            core::slice::from_raw_parts(
                                (self.h_logits.as_ptr() as *const f32).add(row * cfg.vocab),
                                cfg.vocab,
                            )
                        };
                        rows_out.push(LogitRow::Full(row_s.to_vec()));
                    }
                    (StepBatchOut::Compact(rows_out), pcie_bytes)
                } else {
                    let (compact_rows, mut pcie_bytes) =
                        self.download_logits_compact_pinned(n_emit, max_margin, cap)?;
                    let mut need_fallback = [false; MAX_LOGIT_ROWS];
                    let mut any_fallback = false;
                    for row in 0..n_emit {
                        let min_cnt = row_min_counts.get(row).copied().unwrap_or(1);
                        let ok = compact_rows[row]
                            .as_ref()
                            .is_some_and(|pairs| pairs.len() >= min_cnt);
                        if !ok {
                            need_fallback[row] = true;
                            any_fallback = true;
                        }
                    }
                    if any_fallback {
                        let h_base = self.h_logits.as_mut_ptr() as *mut f32;
                        for row in 0..n_emit {
                            if need_fallback[row] {
                                // SAFETY: h_logits holds MAX_LOGIT_ROWS * cfg.vocab f32 elements and row < n_emit <= MAX_LOGIT_ROWS.
                                let row_s = unsafe {
                                    core::slice::from_raw_parts_mut(
                                        h_base.add(row * cfg.vocab),
                                        cfg.vocab,
                                    )
                                };
                                self.download_logits_at_async(row * cfg.vocab * 4, row_s)?;
                                pcie_bytes = pcie_bytes.saturating_add((cfg.vocab * 4) as u64);
                            }
                        }
                        self.stream.synchronize()?;
                    }
                    let mut rows_out = Vec::with_capacity(n_emit);
                    for (row, opt_pairs) in compact_rows.into_iter().enumerate() {
                        if !need_fallback[row] {
                            if let Some(pairs) = opt_pairs {
                                rows_out.push(LogitRow::Compact(pairs));
                                continue;
                            }
                        }
                        // SAFETY: stream synchronized; h_logits holds fallback row at row * cfg.vocab.
                        let row_s = unsafe {
                            core::slice::from_raw_parts(
                                (self.h_logits.as_ptr() as *const f32).add(row * cfg.vocab),
                                cfg.vocab,
                            )
                        };
                        rows_out.push(LogitRow::Full(row_s.to_vec()));
                    }
                    (StepBatchOut::Compact(rows_out), pcie_bytes)
                }
            } else {
            // SAFETY: h_logits holds MAX_LOGIT_ROWS * cfg.vocab f32 elements and n_emit <= MAX_LOGIT_ROWS.
            let logits_s = unsafe {
                core::slice::from_raw_parts_mut(
                    self.h_logits.as_mut_ptr() as *mut f32,
                    n_emit * cfg.vocab,
                )
            };
            self.download_logits_at_async(0, logits_s)?;
            self.stream.synchronize()?;
            (
                StepBatchOut::Full(logits_s.to_vec()),
                (n_emit * cfg.vocab * 4) as u64,
            )
        };
        let head_us = t_head.elapsed().as_micros() as u64;
        prof.head_us += head_us;
        step_telem.gpu_trunk_us = step_telem.gpu_trunk_us.saturating_add(head_us);
        step_telem.vram_bytes_moved = step_telem
            .vram_bytes_moved
            .saturating_add(self.head.lm_head.bytes as u64);
        step_telem.pcie_bytes_moved = step_telem
            .pcie_bytes_moved
            .saturating_add(logit_pcie_bytes);

        let step_total_us = t_step.elapsed().as_micros() as u64;
        let accounted_us = step_telem
            .engram_us
            .saturating_add(step_telem.kv_attn_us)
            .saturating_add(step_telem.gpu_trunk_us)
            .saturating_add(step_telem.cpu_moe_us)
            .saturating_add(step_telem.pcie_dma_us);
        step_telem.other_us = step_total_us.saturating_sub(accounted_us);
        self.telemetry.add_assign(&step_telem);

        self.last_step_m = m;
        self.last_step_ms = (step_total_us as f32) * 1e-3;
        if !(is_single_spec || is_batched_spec)
            && (1..=VERIFY_COST_MAX_M).contains(&m)
            && step.logit_rows.len() == m
        {
            if let Some(ref mut ctrl) = self.dfly_ctrl {
                if distinct_seqs == 1 {
                    ctrl.observe_single_verify_ms(m, self.last_step_ms);
                } else {
                    ctrl.observe_batched_verify_ms(m, self.last_step_ms);
                }
            }
        }

        self.last_profile = prof;
        self.total_profile.add_assign(&prof);
        Ok(step_out)
    }
}
