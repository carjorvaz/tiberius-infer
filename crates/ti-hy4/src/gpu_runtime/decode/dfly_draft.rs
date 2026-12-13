use std::time::Instant;
use ti_format::WeightFormat;
use ti_kv::SeqKvState;
use ti_sched::{compute_target_probs, BatchedSpecDraftReq, DraftCandidate, SamplingParams};
use crate::dfly2::{dfly_should_accept_conf, DflyLoopCtrl, DflyLoopOut, DflyPreDraftAction, DFLY_BMAX, DFLY_HIDDEN, DFLY_KMAX, DFLY_LOOP_OUT_GREEDY_BYTES, DFLY_MASK_ID, DFLY_NH, DFLY_NUM_LAYERS, DFLY_SUFFIX_MIN_MATCH_LEN, DFLY_TARGET_KV_LAYERS, DFLY_TOPN_CANDS, DFLY_WAVE10_CONT_CONF_SCALE};
use crate::weights::weight_fmt_to_sk;
use super::super::prefill::is_soa8_eligible;
use super::super::{DflyGraphSet, Hy4GpuRuntime};

impl Hy4GpuRuntime {
    #[allow(clippy::too_many_arguments)]
    fn run_dfly_phase1_j1(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        seq: &SeqKvState,
        k_req: usize,
        hi: bool,
        fp16_i: i32,
        kv_q8_i: i32,
        sb: usize,
        theta_sparse: f32,
    ) -> Result<(f32, usize), String> {
        let b = k_req + 1;
        let max_blocks = self.kv_pool.max_dsa_blocks.max(1);
        let use_sparse = {
            let mut body_toks = [DFLY_MASK_ID; DFLY_BMAX];
            body_toks[0] = anchor_tok;
            let _ = self.stage_embed_tokens(&body_toks[..b], 0)?;
            // SAFETY: h_pos holds at least b <= DFLY_BMAX i32 elements.
            let pos_s = unsafe {
                core::slice::from_raw_parts_mut(self.h_pos.as_mut_ptr() as *mut i32, b)
            };
            pos_s[0] = anchor_pos as i32;
            for j in 1..b {
                pos_s[j] = (anchor_pos + j) as i32;
            }
            self.d_pos.upload_async(pos_s, &self.stream)?;
            // SAFETY: h_swa_rings holds at least max_chunk >= 1 i32 element.
            let sr_s = unsafe {
                core::slice::from_raw_parts_mut(self.h_swa_rings.as_mut_ptr() as *mut i32, 1)
            };
            sr_s[0] = seq.swa_ring_id as i32;
            self.d_swa_rings.upload_async(sr_s, &self.stream)?;
            let _ = self.upload_block_tables_dirty(&[seq.block_table.as_slice()], max_blocks)?;
            self.stage_dfly_active_top_g(&[seq.swa_ring_id])?
        };

        let graph_key = if use_sparse { 1000usize + k_req } else { k_req };
        let mut cap_graph_set: Option<DflyGraphSet> = None;
        {
            if self.use_cuda_graphs {
                if let Some(gs) = self.dfly_graphs.get(&graph_key) {
                    gs.body_j1.launch(&self.stream)?;
                } else {
                    let body_j1 = self.stream.capture_graph(|_| {
                        self.launch_dfly_body_j1(
                            b,
                            sb,
                            hi,
                            fp16_i,
                            kv_q8_i,
                            theta_sparse,
                            use_sparse,
                        )
                    })?;
                    body_j1.launch(&self.stream)?;
                    let mut hc_steps = Vec::with_capacity(k_req);
                    for _ in 0..k_req {
                        hc_steps.push(None);
                    }
                    cap_graph_set = Some(DflyGraphSet { body_j1, hc_steps });
                }
            } else {
                self.launch_dfly_body_j1(b, sb, hi, fp16_i, kv_q8_i, theta_sparse, use_sparse)?;
            }
        }
        if let Some(gs) = cap_graph_set {
            self.dfly_graphs.insert_synced(graph_key, gs, &self.stream)?;
        }

        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        // SAFETY: dfly.h_conf holds 1 f32 in pinned host memory exclusively used by this D2H copy.
        let conf_s =
            unsafe { core::slice::from_raw_parts_mut(dfly.h_conf.as_ptr() as *mut f32, 1) };
        dfly.d_conf.download_at_async(0, conf_s, &self.stream)?;
        self.stream.synchronize()?;
        Ok((conf_s[0], graph_key))
    }

    #[allow(clippy::too_many_arguments)]
    fn dfly_draft_tokens_inner(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        seq: &SeqKvState,
        k_req: usize,
        min_conf_j1: f32,
        sampling: &SamplingParams,
        rng_state: &mut u64,
        apply_post_k: bool,
    ) -> Result<Vec<DraftCandidate>, String> {
        let k_req = k_req.min(self.dfly_max_k).min(DFLY_KMAX);
        if self.dfly.is_none()
            || k_req == 0
            || self.layers.len() <= DFLY_TARGET_KV_LAYERS[DFLY_NUM_LAYERS - 1]
        {
            return Ok(Vec::new());
        }
        {
            let Some(ref dfly) = self.dfly else {
                return Ok(Vec::new());
            };
            if seq.swa_ring_id >= dfly.has_hidden.len() || !dfly.has_hidden[seq.swa_ring_id] {
                return Ok(Vec::new());
            }
        }

        let t_dfly = Instant::now();
        let cfg = self.cfg().clone();
        let hi = false;
        let fp16_i = if self.prec.fp16_act { 1i32 } else { 0i32 };
        let kv_q8_i = if self.prec.kv_q8 || self.kv_pool.dtype.is_q8() {
            1i32
        } else {
            0i32
        };
        let sb = self.kv_pool.dtype.slot_bytes();
        let theta_sparse = cfg.theta_sparse as f32;

        let (conf_1, body_graph_key) = self.run_dfly_phase1_j1(
            anchor_tok,
            anchor_pos,
            seq,
            k_req,
            hi,
            fp16_i,
            kv_q8_i,
            sb,
            theta_sparse,
        )?;

        let (abort_all, eff_k) = if let Some(ref mut ctrl) = self.dfly_ctrl {
            let dec = ctrl.decide_after_j1(conf_1, k_req);
            (dec.abort_all, dec.lm_head_rows.clamp(1, k_req))
        } else {
            let ab = !dfly_should_accept_conf(conf_1, min_conf_j1);
            (ab, k_req)
        };
        if abort_all {
            let elapsed_us = t_dfly.elapsed().as_micros() as u64;
            self.dfly_last_n_confs = 0;
            self.dfly_last_draft_ms = (elapsed_us as f32) * 1e-3;
            self.telemetry.dfly2_us = self.telemetry.dfly2_us.saturating_add(elapsed_us);
            self.telemetry.vram_bytes_moved = self
                .telemetry
                .vram_bytes_moved
                .saturating_add(self.dfly_weight_bytes);
            return Ok(Vec::new());
        }

        let lm_code_opt = if self.head.lm_head.format == WeightFormat::F32 {
            Some(0i32)
        } else {
            weight_fmt_to_sk(self.head.lm_head.format)
                .ok()
                .map(|c| c as i32)
        };
        let cand_n = DFLY_TOPN_CANDS.min(cfg.vocab);
        let greedy = sampling.temperature <= 0.0 || sampling.top_k == 1;
        let mut lm_head_reads = 0u64;
        let mut drafted = Vec::with_capacity(eff_k);
        let mut confs = [0.0f32; DFLY_KMAX];
        confs[0] = conf_1;
        let mut n_confs = 1usize;

        if eff_k == 1 || lm_code_opt.is_none() || cand_n == 0 {
            let (cand1, r1) = self.sample_dfly_from_hcorr(sampling, rng_state, hi)?;
            lm_head_reads = lm_head_reads.saturating_add(r1);
            let mut prev_tok = cand1.token_id;
            drafted.push(cand1);
            for j in 2..=eff_k {
                let _ = self.stage_embed_tokens(&[prev_tok], DFLY_BMAX + j - 1)?;
                self.launch_dfly_hc_conf_only(j, hi, fp16_i)?;
                let conf_val = {
                    let dfly = self
                        .dfly
                        .as_ref()
                        .ok_or_else(|| "missing dfly state".to_string())?;
                    // SAFETY: dfly.h_conf holds 1 f32 in pinned host memory.
                    let conf_s = unsafe {
                        core::slice::from_raw_parts_mut(dfly.h_conf.as_ptr() as *mut f32, 1)
                    };
                    dfly.d_conf.download_at_async(0, conf_s, &self.stream)?;
                    self.stream.synchronize()?;
                    conf_s[0]
                };
                if !dfly_should_accept_conf(conf_val, self.dfly_conf_threshold) {
                    break;
                }
                let (cand_j, rj) = self.sample_dfly_from_hcorr(sampling, rng_state, hi)?;
                lm_head_reads = lm_head_reads.saturating_add(rj);
                prev_tok = cand_j.token_id;
                confs[n_confs] = conf_val;
                n_confs += 1;
                drafted.push(cand_j);
            }
        } else {
            let lm_code_i = lm_code_opt.unwrap_or(0);
            let uva_embed_ptr = if self.embed_host_uva_ptr != 0 {
                self.embed_host_uva_ptr
            } else if self.embed_host_table.is_none() {
                self.head.embed_ptr
            } else {
                0u64
            };
            let can_gpu_loop = uva_embed_ptr != 0
                && cand_n <= DFLY_TOPN_CANDS
                && (DFLY_HIDDEN & 255) == 0
                && self.dfly.as_ref().is_some_and(|d| {
                    d.hc_gate.k == 2 * DFLY_HIDDEN
                        && (d.hc_gate.n & 63) == 0
                        && (d.hc_down.n & 15) == 0
                        && is_soa8_eligible(d.hc_gate.format, d.hc_gate.n, d.hc_gate.k)
                        && is_soa8_eligible(d.hc_up.format, d.hc_up.n, d.hc_up.k)
                        && is_soa8_eligible(d.hc_down.format, d.hc_down.n, d.hc_down.k)
                });
            if can_gpu_loop {
                let cont_thr = if apply_post_k && !self.vcache.deterministic {
                    (self.dfly_conf_threshold * DFLY_WAVE10_CONT_CONF_SCALE).min(0.20)
                } else {
                    self.dfly_conf_threshold
                };
                let mut u_draws = [-1.0f32; 8];
                if !greedy {
                    for slot in u_draws.iter_mut().take(eff_k) {
                        *slot = next_rng_u01_f32(rng_state);
                    }
                }
                let ctrl = DflyLoopCtrl {
                    u_draws,
                    inv_temp: if greedy {
                        0.0
                    } else {
                        1.0 / sampling.temperature.max(1e-5)
                    },
                    top_p: sampling.top_p,
                    top_k: sampling.top_k as i32,
                    cont_thr,
                };
                {
                    let dfly = self
                        .dfly
                        .as_ref()
                        .ok_or_else(|| "missing dfly state".to_string())?;
                    // SAFETY: h_loop_ctrl holds >= size_of::<DflyLoopCtrl>() pinned bytes.
                    let ctrl_bytes = unsafe {
                        core::slice::from_raw_parts(
                            &ctrl as *const DflyLoopCtrl as *const u8,
                            core::mem::size_of::<DflyLoopCtrl>(),
                        )
                    };
                    // SAFETY: h_loop_ctrl is exclusively accessed on this host thread before async H2D.
                    let dst_ctrl = unsafe {
                        core::slice::from_raw_parts_mut(
                            dfly.h_loop_ctrl.as_ptr() as *mut u8,
                            ctrl_bytes.len(),
                        )
                    };
                    dst_ctrl.copy_from_slice(ctrl_bytes);
                    dfly.d_loop_ctrl.upload_at_async(0, dst_ctrl, &self.stream)?;
                }
                let loop_key = 200usize + eff_k;
                if self.use_cuda_graphs {
                    if let Some(g) = self.dfly_topn_graphs.get(&loop_key) {
                        g.launch(&self.stream)?;
                    } else {
                        let g = self.stream.capture_graph(|_| {
                            self.launch_dfly_full_loop_graph(
                                uva_embed_ptr,
                                eff_k,
                                cand_n,
                                lm_code_i,
                                hi,
                                fp16_i,
                            )
                        })?;
                        g.launch(&self.stream)?;
                        self.dfly_topn_graphs
                            .insert_synced(loop_key, g, &self.stream)?;
                    }
                } else {
                    self.launch_dfly_full_loop_graph(
                        uva_embed_ptr,
                        eff_k,
                        cand_n,
                        lm_code_i,
                        hi,
                        fp16_i,
                    )?;
                }
                lm_head_reads = lm_head_reads.saturating_add(self.head.lm_head.bytes as u64);

                let dfly = self
                    .dfly
                    .as_ref()
                    .ok_or_else(|| "missing dfly state".to_string())?;
                let d2h_bytes = if greedy {
                    DFLY_LOOP_OUT_GREEDY_BYTES
                } else {
                    core::mem::size_of::<DflyLoopOut>()
                };
                // SAFETY: h_loop_out holds >= size_of::<DflyLoopOut>() pinned bytes.
                let out_dst = unsafe {
                    core::slice::from_raw_parts_mut(dfly.h_loop_out.as_ptr() as *mut u8, d2h_bytes)
                };
                dfly.d_loop_out.download_at_async(0, out_dst, &self.stream)?;
                self.stream.synchronize()?;
                // SAFETY: stream synchronized; h_loop_out is aligned and populated up to d2h_bytes.
                let loop_out = unsafe { &*(dfly.h_loop_out.as_ptr() as *const DflyLoopOut) };
                let draft_n = (loop_out.draft_n as usize).clamp(1, eff_k);
                for s in 0..draft_n {
                    if s > 0 {
                        confs[s] = loop_out.confs[s];
                    }
                    if greedy {
                        drafted.push(DraftCandidate {
                            token_id: loop_out.toks[s],
                            q_dist: Vec::new(),
                        });
                    } else {
                        let qc = (loop_out.q_counts[s] as usize).min(DFLY_TOPN_CANDS);
                        let mut q_dist = Vec::with_capacity(qc.max(1));
                        for i in 0..qc {
                            q_dist.push((loop_out.q_ids[s][i], loop_out.q_probs[s][i]));
                        }
                        if q_dist.is_empty() {
                            q_dist.push((loop_out.toks[s], 1.0));
                        }
                        drafted.push(DraftCandidate {
                            token_id: loop_out.toks[s],
                            q_dist,
                        });
                    }
                }
                n_confs = draft_n;
            } else {
                if self.use_cuda_graphs {
                    if let Some(tg) = self.dfly_topn_graphs.get(&eff_k) {
                        tg.launch(&self.stream)?;
                    } else {
                        let tg = self.stream.capture_graph(|_| {
                            self.launch_dfly_topn_only(eff_k, cand_n, hi)?;
                            self.launch_dfly_cand_score_only(1, cand_n, lm_code_i, hi)
                        })?;
                        tg.launch(&self.stream)?;
                        self.dfly_topn_graphs
                            .insert_synced(eff_k, tg, &self.stream)?;
                    }
                } else {
                    self.launch_dfly_topn_only(eff_k, cand_n, hi)?;
                    self.launch_dfly_cand_score_only(1, cand_n, lm_code_i, hi)?;
                }
                lm_head_reads = lm_head_reads.saturating_add(self.head.lm_head.bytes as u64);

                {
                    let dfly = self
                        .dfly
                        .as_ref()
                        .ok_or_else(|| "missing dfly state".to_string())?;
                    // SAFETY: dfly.h_cand holds DFLY_KMAX * DFLY_TOPN_CANDS >= eff_k * cand_n i32 elements.
                    let c_ids_all = unsafe {
                        core::slice::from_raw_parts_mut(
                            dfly.h_cand.as_ptr() as *mut i32,
                            eff_k * cand_n,
                        )
                    };
                    dfly.d_cand.download_at_async(0, c_ids_all, &self.stream)?;
                    // SAFETY: dfly.h_cscore holds DFLY_TOPN_CANDS >= cand_n f32 elements.
                    let c_sc = unsafe {
                        core::slice::from_raw_parts_mut(dfly.h_cscore.as_ptr() as *mut f32, cand_n)
                    };
                    dfly.d_cscore.download_at_async(0, c_sc, &self.stream)?;
                    self.stream.synchronize()?;
                    // SAFETY: stream synchronized; dfly.h_cand holds eff_k * cand_n valid i32s.
                    let c_ids = unsafe {
                        core::slice::from_raw_parts(dfly.h_cand.as_ptr() as *const i32, cand_n)
                    };
                    self.dfly_cand_ids[..cand_n].copy_from_slice(c_ids);
                    self.dfly_cand_scores[..cand_n].copy_from_slice(c_sc);
                }
                let cand1 = self.sample_dfly_cands(cand_n, greedy, sampling, rng_state);
                let mut prev_tok = cand1.token_id;
                drafted.push(cand1);

                for j in 2..=eff_k {
                    let _ = self.stage_embed_tokens(&[prev_tok], DFLY_BMAX + j - 1)?;
                    let hc_graph_ready = self.use_cuda_graphs
                        && self
                            .dfly_graphs
                            .peek(&body_graph_key)
                            .is_some_and(|gs| {
                                j - 1 < gs.hc_steps.len() && gs.hc_steps[j - 1].is_some()
                            });
                    if hc_graph_ready {
                        self.dfly_graphs
                            .get(&body_graph_key)
                            .and_then(|gs| gs.hc_steps[j - 1].as_ref())
                            .ok_or_else(|| format!("missing dfly hc graph k={k_req} j={j}"))?
                            .launch(&self.stream)?;
                    } else if self.use_cuda_graphs
                        && self
                            .dfly_graphs
                            .peek(&body_graph_key)
                            .is_some_and(|gs| j - 1 < gs.hc_steps.len())
                    {
                        let g = self.stream.capture_graph(|_| {
                            self.launch_dfly_hc_step(j, true, cand_n, lm_code_opt, hi, fp16_i)
                        })?;
                        g.launch(&self.stream)?;
                        if let Some(gs) = self.dfly_graphs.get_mut(&body_graph_key) {
                            gs.hc_steps[j - 1] = Some(g);
                        }
                    } else {
                        self.launch_dfly_hc_step(j, true, cand_n, lm_code_opt, hi, fp16_i)?;
                    }

                    let (stop_low_conf, conf_val) = {
                        let dfly = self
                            .dfly
                            .as_ref()
                            .ok_or_else(|| "missing dfly state".to_string())?;
                        // SAFETY: dfly.h_conf holds 1 f32 in pinned host memory.
                        let conf_s = unsafe {
                            core::slice::from_raw_parts_mut(dfly.h_conf.as_ptr() as *mut f32, 1)
                        };
                        dfly.d_conf.download_at_async(0, conf_s, &self.stream)?;
                        // SAFETY: dfly.h_cscore holds DFLY_TOPN_CANDS >= cand_n f32 elements.
                        let c_sc = unsafe {
                            core::slice::from_raw_parts_mut(
                                dfly.h_cscore.as_ptr() as *mut f32,
                                cand_n,
                            )
                        };
                        dfly.d_cscore.download_at_async(0, c_sc, &self.stream)?;
                        self.stream.synchronize()?;
                        let cv = conf_s[0];
                        let cont_thr = if apply_post_k && !self.vcache.deterministic {
                            (self.dfly_conf_threshold * DFLY_WAVE10_CONT_CONF_SCALE).min(0.20)
                        } else {
                            self.dfly_conf_threshold
                        };
                        let stop = !dfly_should_accept_conf(cv, cont_thr);
                        if !stop {
                            // SAFETY: stream synchronized; dfly.h_cand holds eff_k * cand_n valid i32s.
                            let c_ids = unsafe {
                                core::slice::from_raw_parts(
                                    (dfly.h_cand.as_ptr() as *const i32).add((j - 1) * cand_n),
                                    cand_n,
                                )
                            };
                            self.dfly_cand_ids[..cand_n].copy_from_slice(c_ids);
                            self.dfly_cand_scores[..cand_n].copy_from_slice(c_sc);
                        }
                        (stop, cv)
                    };
                    if stop_low_conf {
                        break;
                    }
                    let cand_j = self.sample_dfly_cands(cand_n, greedy, sampling, rng_state);
                    prev_tok = cand_j.token_id;
                    confs[n_confs] = conf_val;
                    n_confs += 1;
                    drafted.push(cand_j);
                }
            }
        }

        if apply_post_k {
            if let Some(ref ctrl) = self.dfly_ctrl {
                let best_k = ctrl.select_post_draft_k(&confs[..drafted.len()]);
                drafted.truncate(best_k);
                n_confs = best_k;
            }
        }

        self.dfly_last_confs[..n_confs].copy_from_slice(&confs[..n_confs]);
        self.dfly_last_n_confs = n_confs;
        let elapsed_us = t_dfly.elapsed().as_micros() as u64;
        self.dfly_last_draft_ms = (elapsed_us as f32) * 1e-3;
        self.telemetry.dfly2_us = self.telemetry.dfly2_us.saturating_add(elapsed_us);
        self.telemetry.vram_bytes_moved = self
            .telemetry
            .vram_bytes_moved
            .saturating_add(self.dfly_weight_bytes)
            .saturating_add(lm_head_reads);
        Ok(drafted)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dfly_full_loop_graph(
        &self,
        uva_embed_ptr: u64,
        eff_k: usize,
        cand_n: usize,
        lm_code_i: i32,
        hi: bool,
        fp16_i: i32,
    ) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        let cfg = self.cfg();
        let lm_is_soa8 = is_soa8_eligible(
            self.head.lm_head.format,
            self.head.lm_head.n,
            self.head.lm_head.k,
        );
        let ctrl_ptr = dfly.d_loop_ctrl.as_device_ptr();
        let out_ptr = dfly.d_loop_out.as_device_ptr();
        let hc_out_off = if dfly.hc_gate.n > 0 {
            (dfly.hc_gate.k + dfly.hc_gate.n - 1) / dfly.hc_gate.n
        } else {
            0
        };
        self.launch_dfly_topn_only(eff_k, cand_n, hi)?;
        self.launch_dfly_cand_score_only(1, cand_n, lm_code_i, hi)?;
        self.launch_dfly_pick_cand_step(
            dfly.d_cand.as_device_ptr(),
            dfly.d_cscore.as_device_ptr(),
            ctrl_ptr,
            out_ptr,
            cand_n,
            0,
        )?;
        for j in 2..=eff_k {
            let step_idx = j - 1;
            let prev_tok_ptr = out_ptr + (8 + (step_idx - 1) * 4) as u64;
            let cand_ptr = dfly.d_cand.as_device_ptr() + ((j - 1) * cand_n * 4) as u64;
            self.launch_dfly_hc_prep_q8_guarded(
                uva_embed_ptr,
                prev_tok_ptr,
                dfly.d_hf.as_device_ptr(),
                1,
                j,
                dfly.hc_hidden_norm_ptr,
                dfly.hc_embed_norm_ptr,
                0u64,
                out_ptr,
                DFLY_HIDDEN,
                1,
                cfg.rms_eps,
                fp16_i,
                hi,
            )?;
            self.launch_dfly_hc_mlp_m1_guarded(
                dfly.hc_gate.dev_ptr,
                dfly.hc_up.dev_ptr,
                dfly.hc_down.dev_ptr,
                dfly.hc_gate.format,
                dfly.hc_up.format,
                dfly.hc_down.format,
                dfly.hc_gate.n,
                dfly.hc_gate.k,
                dfly.hc_down.n,
                dfly.hc_down.k,
                hc_out_off,
                self.d_o_proj.as_device_ptr(),
                out_ptr,
                hi,
            )?;
            self.launch_dfly_hcorr_conf_guarded(
                dfly.d_hf.as_device_ptr(),
                j,
                self.d_o_proj.as_device_ptr(),
                dfly.conf_w_ptr,
                dfly.conf_b_ptr,
                dfly.d_hcorr.as_device_ptr(),
                ctrl_ptr,
                out_ptr,
                DFLY_HIDDEN,
                step_idx,
                true,
            )?;
            self.launch_dfly_cand_score_dp4a_guarded(
                self.head.lm_head.dev_ptr,
                cand_ptr,
                dfly.d_hcorr.as_device_ptr(),
                dfly.d_cscore.as_device_ptr(),
                out_ptr,
                cand_n,
                DFLY_HIDDEN,
                lm_code_i,
                lm_is_soa8,
                hi,
            )?;
            self.launch_dfly_pick_cand_step(
                cand_ptr,
                dfly.d_cscore.as_device_ptr(),
                ctrl_ptr,
                out_ptr,
                cand_n,
                step_idx,
            )?;
        }
        Ok(())
    }

    fn launch_dfly_batch_k1_post_greedy(&self, n_pass: usize, hi: bool) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        self.launch_dfly_compact_hcorr_rows(
            dfly.d_hcorr.as_device_ptr(),
            self.d_cur.as_device_ptr(),
            self.d_phys_dsa.as_device_ptr(),
            n_pass,
            DFLY_HIDDEN,
        )?;
        self.trunk_linear_t(
            &self.head.lm_head,
            self.d_cur.as_device_ptr(),
            self.logits_ptr(),
            n_pass,
            hi,
        )?;
        self.launch_argmax_gpu_only(n_pass)
    }

    fn launch_dfly_batch_k1_post_topn(
        &self,
        n_pass: usize,
        cand_n: usize,
        hi: bool,
    ) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        let vocab = self.weights.manifest.config.vocab;
        self.launch_dfly_compact_hcorr_rows(
            dfly.d_hcorr.as_device_ptr(),
            self.d_cur.as_device_ptr(),
            self.d_phys_dsa.as_device_ptr(),
            n_pass,
            DFLY_HIDDEN,
        )?;
        self.trunk_linear_t(
            &self.head.lm_head,
            self.d_cur.as_device_ptr(),
            self.logits_ptr(),
            n_pass,
            hi,
        )?;
        self.launch_dfly_topn_from_logits(n_pass, cand_n)?;
        self.launch_dfly_gather_topn_scores(
            self.logits_ptr(),
            dfly.d_cand.as_device_ptr(),
            dfly.d_cscore.as_device_ptr(),
            vocab,
            n_pass,
            cand_n,
        )
    }

    pub(super) fn sample_dfly_cands(
        &self,
        cand_n: usize,
        greedy: bool,
        sampling: &SamplingParams,
        rng_state: &mut u64,
    ) -> DraftCandidate {
        if greedy {
            let mut best_i = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            for ci in 0..cand_n {
                if self.dfly_cand_scores[ci] > best_s {
                    best_s = self.dfly_cand_scores[ci];
                    best_i = ci;
                }
            }
            DraftCandidate {
                token_id: self.dfly_cand_ids[best_i],
                q_dist: Vec::new(),
            }
        } else {
            let probs = compute_target_probs(&self.dfly_cand_scores[..cand_n], sampling);
            let q_dist: Vec<(i32, f32)> = probs
                .iter()
                .map(|&(ci, p)| (self.dfly_cand_ids[ci], p as f32))
                .collect();
            let tok = sample_q_dist(&q_dist, rng_state);
            DraftCandidate {
                token_id: tok,
                q_dist,
            }
        }
    }

    fn dfly_draft_one_k1(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        seq: &SeqKvState,
        min_conf: f32,
        sampling: &SamplingParams,
        rng_state: &mut u64,
    ) -> Result<Option<(DraftCandidate, f32)>, String> {
        if self.dfly.is_none()
            || self.layers.len() <= DFLY_TARGET_KV_LAYERS[DFLY_NUM_LAYERS - 1]
        {
            return Ok(None);
        }
        {
            let Some(ref dfly) = self.dfly else {
                return Ok(None);
            };
            if seq.swa_ring_id >= dfly.has_hidden.len() || !dfly.has_hidden[seq.swa_ring_id] {
                return Ok(None);
            }
        }
        let t_dfly = Instant::now();
        let hi = false;
        let fp16_i = if self.prec.fp16_act { 1i32 } else { 0i32 };
        let kv_q8_i = if self.prec.kv_q8 || self.kv_pool.dtype.is_q8() {
            1i32
        } else {
            0i32
        };
        let sb = self.kv_pool.dtype.slot_bytes();
        let theta_sparse = self.cfg().theta_sparse as f32;
        let (conf_1, _) = self.run_dfly_phase1_j1(
            anchor_tok,
            anchor_pos,
            seq,
            1,
            hi,
            fp16_i,
            kv_q8_i,
            sb,
            theta_sparse,
        )?;
        if !dfly_should_accept_conf(conf_1, min_conf) {
            self.telemetry.dfly2_us = self
                .telemetry
                .dfly2_us
                .saturating_add(t_dfly.elapsed().as_micros() as u64);
            self.telemetry.vram_bytes_moved = self
                .telemetry
                .vram_bytes_moved
                .saturating_add(self.dfly_weight_bytes);
            return Ok(None);
        }
        let (cand, lm_reads) = self.sample_dfly_from_hcorr(sampling, rng_state, hi)?;
        self.telemetry.dfly2_us = self
            .telemetry
            .dfly2_us
            .saturating_add(t_dfly.elapsed().as_micros() as u64);
        self.telemetry.vram_bytes_moved = self
            .telemetry
            .vram_bytes_moved
            .saturating_add(self.dfly_weight_bytes)
            .saturating_add(lm_reads);
        Ok(Some((cand, conf_1)))
    }

    pub fn dfly_draft_tokens(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        seq: &SeqKvState,
        max_draft: usize,
        sampling: &SamplingParams,
        rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        self.last_spec_was_batched = false;
        self.dfly_last_used_suffix = false;
        let k_req = max_draft.min(self.dfly_max_k).min(DFLY_KMAX);
        self.dfly_draft_tokens_inner(
            anchor_tok,
            anchor_pos,
            seq,
            k_req,
            self.dfly_conf_threshold,
            sampling,
            rng_state,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dfly_draft_tokens_with_history(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        seq: &SeqKvState,
        history: &[i32],
        max_draft: usize,
        sampling: &SamplingParams,
        rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        self.last_spec_was_batched = false;
        if self.dfly.is_none() || max_draft == 0 {
            return Ok(Vec::new());
        }
        let action = if let Some(ref mut ctrl) = self.dfly_ctrl {
            ctrl.plan_pre_draft(seq.swa_ring_id, history, anchor_tok, max_draft)
        } else {
            DflyPreDraftAction::RunDfly {
                k_req: max_draft.min(self.dfly_max_k).min(DFLY_KMAX),
                min_conf_j1: self.dfly_conf_threshold,
            }
        };
        match action {
            DflyPreDraftAction::Skip => {
                self.dfly_last_used_suffix = false;
                self.dfly_last_n_confs = 0;
                self.dfly_last_draft_ms = 0.0;
                Ok(Vec::new())
            }
            DflyPreDraftAction::SuffixDraft(sm) => {
                self.dfly_last_used_suffix = true;
                self.dfly_last_n_confs = 0;
                self.dfly_last_draft_ms = 0.0;
                Ok(sm.to_draft_candidates())
            }
            DflyPreDraftAction::RunDfly { k_req, min_conf_j1 } => {
                self.dfly_last_used_suffix = false;
                self.dfly_draft_tokens_inner(
                    anchor_tok,
                    anchor_pos,
                    seq,
                    k_req,
                    min_conf_j1,
                    sampling,
                    rng_state,
                    true,
                )
            }
        }
    }

    pub fn dfly_draft_batch_k1(
        &mut self,
        reqs: &[BatchedSpecDraftReq<'_>],
        max_drafted_slots: usize,
    ) -> Result<Vec<(Option<DraftCandidate>, u64)>, String> {
        let multi = self.dfly_draft_batch_multi_k(reqs, max_drafted_slots)?;
        Ok(multi
            .into_iter()
            .map(|(mut v, rng)| (if v.is_empty() { None } else { Some(v.remove(0)) }, rng))
            .collect())
    }

    pub fn dfly_draft_batch_multi_k(
        &mut self,
        reqs: &[BatchedSpecDraftReq<'_>],
        max_drafted_slots: usize,
    ) -> Result<Vec<(Vec<DraftCandidate>, u64)>, String> {
        let mut out: Vec<(Vec<DraftCandidate>, u64)> =
            reqs.iter().map(|r| (Vec::new(), r.rng_state)).collect();
        let c = reqs.len();
        if self.dfly.is_none()
            || self.vcache.deterministic
            || max_drafted_slots == 0
            || !(2..=4).contains(&c)
        {
            return Ok(out);
        }
        if self
            .dfly_ctrl
            .as_ref()
            .is_some_and(|ctrl| ctrl.needs_batched_baseline_probe(c))
        {
            self.last_spec_was_batched = false;
            return Ok(out);
        }
        let cap_slots = max_drafted_slots.min(self.batched_slot_meta.len());
        self.last_spec_was_batched = true;
        self.batched_spec_base_c = c;
        self.batched_spec_acc_mask = 0;
        self.batched_slot_meta = [(false, 0, 0.0); 4];
        self.batched_dfly_drafted_count = 0;
        self.batched_dfly_accepted_count = 0;
        self.dfly_last_draft_ms = 0.0;

        let (p_min_suf, min_conf_dfly, allow_roi_dfly) =
            if let Some(ref mut ctrl) = self.dfly_ctrl {
                let per_req_d = (ctrl.batched_cost_tracker().draft_ms_ema / (c as f32))
                    .clamp(0.25, 1.5);
                let p_suf = ctrl.batched_suffix_min_accept(c);
                let c_dfly = ctrl.min_batched_k1_conf(c, per_req_d);
                let allow = ctrl.allow_batched_dfly(c);
                (p_suf, c_dfly, allow)
            } else {
                (0.65, 0.78, true)
            };

        let mut slot_used_suf = [false; 4];
        let mut slot_conf = [0.0f32; 4];
        let mut drafted_slots = 0usize;

        for (i, r) in reqs.iter().enumerate() {
            let ring = r.seq.swa_ring_id;
            if let Some(suf) = self.batched_suffix.get_mut(ring) {
                suf.sync_with_anchor(r.history, r.anchor_tok);
                let rem = cap_slots.saturating_sub(drafted_slots);
                let want_k = r.max_k.min(2).min(rem);
                if r.eligible && want_k > 0 {
                    if let Some(sm) = suf.draft(want_k, DFLY_SUFFIX_MIN_MATCH_LEN) {
                        let p_est = suf.estimated_accept_prob(sm.match_len);
                        let take_k = if sm.len >= 2 && want_k >= 2 && p_est >= p_min_suf.max(0.72) {
                            2
                        } else if sm.len >= 1 && p_est >= p_min_suf {
                            1
                        } else {
                            0
                        };
                        if take_k > 0 {
                            for j in 0..take_k {
                                let tok = sm.tokens[j];
                                out[i].0.push(DraftCandidate {
                                    token_id: tok,
                                    q_dist: vec![(tok, 1.0)],
                                });
                            }
                            slot_used_suf[i] = true;
                            slot_conf[i] = 1.0;
                            drafted_slots += take_k;
                        }
                    }
                }
            }
        }

        let mut n_dfly_drafted = 0usize;
        if !allow_roi_dfly {
            self.dfly_last_draft_ms = 0.0;
        } else if self.batched_dfly_cooldown > 0 {
            self.batched_dfly_cooldown -= 1;
        } else {
            let rem_cap = cap_slots.saturating_sub(drafted_slots).min(4);
            let mut probe_idx = [0usize; 4];
            let mut n_req = 0usize;
            if rem_cap > 0
                && self.layers.len() > DFLY_TARGET_KV_LAYERS[DFLY_NUM_LAYERS - 1]
            {
                if let Some(ref dfly) = self.dfly {
                    for (i, r) in reqs.iter().enumerate() {
                        if n_req >= rem_cap {
                            break;
                        }
                        if !r.eligible || !out[i].0.is_empty() {
                            continue;
                        }
                        let ring = r.seq.swa_ring_id;
                        if ring < dfly.has_hidden.len() && dfly.has_hidden[ring] {
                            probe_idx[n_req] = i;
                            n_req += 1;
                        }
                    }
                }
            }
            let n_dfly_probed = n_req;
            let fp16_i = if self.prec.fp16_act { 1i32 } else { 0i32 };
            let kv_q8_i = if self.prec.kv_q8 || self.kv_pool.dtype.is_q8() {
                1i32
            } else {
                0i32
            };
            let can_batched_gpu = n_req > 0
                && DFLY_NH >= 16
                && (DFLY_NH & 15) == 0
                && (kv_q8_i != 0 || fp16_i != 0)
                && (DFLY_HIDDEN & 255) == 0
                && self
                    .dfly
                    .as_ref()
                    .is_some_and(|d| d.hc_gate.k == 2 * DFLY_HIDDEN && d.mtp_eh_proj.k == 2 * DFLY_HIDDEN);

            if can_batched_gpu {
                let t_dfly = Instant::now();
                let hi = false;
                let sb = self.kv_pool.dtype.slot_bytes();
                let theta_sparse = self.cfg().theta_sparse as f32;
                let max_blocks = self.kv_pool.max_dsa_blocks.max(1);
                let b = n_req * 2;
                let vocab = self.weights.manifest.config.vocab;
                let host_staged = self.embed_host_table.is_some();

                let use_sparse_batch = {
                    let mut body_toks = [DFLY_MASK_ID; DFLY_BMAX];
                    for ri in 0..n_req {
                        body_toks[2 * ri] = reqs[probe_idx[ri]].anchor_tok;
                        body_toks[2 * ri + 1] = DFLY_MASK_ID;
                    }
                    let _ = self.stage_embed_tokens(&body_toks[..b], 0)?;
                    // SAFETY: h_pos holds at least b <= DFLY_BMAX i32 elements.
                    let pos_s = unsafe {
                        core::slice::from_raw_parts_mut(self.h_pos.as_mut_ptr() as *mut i32, b)
                    };
                    // SAFETY: h_swa_rings holds at least n_req <= 4 i32 elements.
                    let sr_s = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.h_swa_rings.as_mut_ptr() as *mut i32,
                            n_req,
                        )
                    };
                    // SAFETY: h_seq_lens holds at least n_req <= 4 i32 elements.
                    let sl_s = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.h_seq_lens.as_mut_ptr() as *mut i32,
                            n_req,
                        )
                    };
                    // SAFETY: h_phys_dsa holds at least n_req <= 4 i32 elements.
                    let pd_s = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.h_phys_dsa.as_mut_ptr() as *mut i32,
                            n_req,
                        )
                    };
                    let mut bt_rows: [&[u32]; 4] = [&[]; 4];
                    let mut ring_arr = [0usize; 4];
                    for ri in 0..n_req {
                        let r = &reqs[probe_idx[ri]];
                        let ap = r.anchor_pos as i32;
                        pos_s[2 * ri] = ap;
                        pos_s[2 * ri + 1] = ap + 1;
                        sr_s[ri] = r.seq.swa_ring_id as i32;
                        sl_s[ri] = ap;
                        pd_s[ri] = if host_staged {
                            (2 * ri) as i32
                        } else {
                            r.anchor_tok
                        };
                        bt_rows[ri] = r.seq.block_table.as_slice();
                        ring_arr[ri] = r.seq.swa_ring_id;
                    }
                    self.d_pos.upload_async(pos_s, &self.stream)?;
                    self.d_swa_rings.upload_async(sr_s, &self.stream)?;
                    self.d_seq_lens.upload_async(sl_s, &self.stream)?;
                    self.d_phys_dsa.upload_async(pd_s, &self.stream)?;
                    let _ = self.upload_block_tables_dirty(&bt_rows[..n_req], max_blocks)?;
                    self.stage_dfly_active_top_g(&ring_arr[..n_req])?
                };

                let graph_key = if use_sparse_batch {
                    1100usize + n_req
                } else {
                    100usize + n_req
                };
                let mut cap_batch_graph: Option<DflyGraphSet> = None;
                if self.use_cuda_graphs {
                    if let Some(gs) = self.dfly_graphs.get(&graph_key) {
                        gs.body_j1.launch(&self.stream)?;
                    } else {
                        let body_j1 = self.stream.capture_graph(|_| {
                            self.launch_dfly_batch_k1_body(
                                n_req,
                                max_blocks,
                                sb,
                                hi,
                                fp16_i,
                                kv_q8_i,
                                theta_sparse,
                                use_sparse_batch,
                            )
                        })?;
                        body_j1.launch(&self.stream)?;
                        cap_batch_graph = Some(DflyGraphSet {
                            body_j1,
                            hc_steps: Vec::new(),
                        });
                    }
                } else {
                    self.launch_dfly_batch_k1_body(
                        n_req,
                        max_blocks,
                        sb,
                        hi,
                        fp16_i,
                        kv_q8_i,
                        theta_sparse,
                        use_sparse_batch,
                    )?;
                }
                if let Some(gs) = cap_batch_graph {
                    self.dfly_graphs.insert_synced(graph_key, gs, &self.stream)?;
                }

                let mut conf_arr = [0.0f32; 4];
                {
                    let dfly = self
                        .dfly
                        .as_ref()
                        .ok_or_else(|| "missing dfly state".to_string())?;
                    // SAFETY: dfly.h_conf holds max_batch_reqs >= n_req f32s in pinned host memory.
                    let conf_s = unsafe {
                        core::slice::from_raw_parts_mut(dfly.h_conf.as_ptr() as *mut f32, n_req)
                    };
                    dfly.d_conf.download_at_async(0, conf_s, &self.stream)?;
                    self.stream.synchronize()?;
                    conf_arr[..n_req].copy_from_slice(conf_s);
                }

                let mut order: [usize; 4] = [0, 1, 2, 3];
                order[..n_req].sort_by(|&a, &b| {
                    conf_arr[b]
                        .total_cmp(&conf_arr[a])
                        .then_with(|| a.cmp(&b))
                });
                let mut pass_list: [(usize, usize, f32); 4] = [(0, 0, 0.0); 4];
                let mut n_pass = 0usize;
                for &ri in &order[..n_req] {
                    if drafted_slots + n_pass >= cap_slots {
                        break;
                    }
                    let cur_m = c + drafted_slots + n_pass;
                    let thr = if let Some(ref ctrl) = self.dfly_ctrl {
                        ctrl.min_batched_k1_marginal_conf(c, cur_m)
                    } else {
                        min_conf_dfly
                    };
                    if dfly_should_accept_conf(conf_arr[ri], thr) {
                        pass_list[n_pass] = (ri, probe_idx[ri], conf_arr[ri]);
                        n_pass += 1;
                    }
                }
                pass_list[..n_pass].sort_by_key(|&(ri, _, _)| ri);

                let mut lm_reads = 0u64;
                if n_pass > 0 {
                    {
                        // SAFETY: h_phys_dsa holds max_chunk >= n_pass i32 elements.
                        let pr_s = unsafe {
                            core::slice::from_raw_parts_mut(
                                self.h_phys_dsa.as_mut_ptr() as *mut i32,
                                n_pass,
                            )
                        };
                        for (p, &(ri, _, _)) in pass_list[..n_pass].iter().enumerate() {
                            pr_s[p] = ri as i32;
                        }
                        self.d_phys_dsa.upload_async(pr_s, &self.stream)?;
                    }
                    let all_greedy = pass_list[..n_pass].iter().all(|&(_, req_i, _)| {
                        let s = reqs[req_i].sampling;
                        s.temperature <= 0.0 || s.top_k == 1
                    });
                    lm_reads = self.head.lm_head.bytes as u64;
                    if all_greedy {
                        let post_key = 300usize + n_pass;
                        if self.use_cuda_graphs {
                            if let Some(g) = self.dfly_topn_graphs.get(&post_key) {
                                g.launch(&self.stream)?;
                            } else {
                                let g = self.stream.capture_graph(|_| {
                                    self.launch_dfly_batch_k1_post_greedy(n_pass, hi)
                                })?;
                                g.launch(&self.stream)?;
                                self.dfly_topn_graphs
                                    .insert_synced(post_key, g, &self.stream)?;
                            }
                        } else {
                            self.launch_dfly_batch_k1_post_greedy(n_pass, hi)?;
                        }
                        let mut toks = [0i32; 4];
                        self.d_argmax
                            .download_at_async(0, &mut toks[..n_pass], &self.stream)?;
                        self.stream.synchronize()?;
                        for (p, &(_, req_i, conf_1)) in pass_list[..n_pass].iter().enumerate() {
                            out[req_i].0.push(DraftCandidate {
                                token_id: toks[p],
                                q_dist: Vec::new(),
                            });
                            slot_used_suf[req_i] = false;
                            slot_conf[req_i] = conf_1;
                            n_dfly_drafted += 1;
                        }
                    } else {
                        let cand_n = DFLY_TOPN_CANDS.min(vocab);
                        let post_key = 400usize + n_pass;
                        if self.use_cuda_graphs {
                            if let Some(g) = self.dfly_topn_graphs.get(&post_key) {
                                g.launch(&self.stream)?;
                            } else {
                                let g = self.stream.capture_graph(|_| {
                                    self.launch_dfly_batch_k1_post_topn(n_pass, cand_n, hi)
                                })?;
                                g.launch(&self.stream)?;
                                self.dfly_topn_graphs
                                    .insert_synced(post_key, g, &self.stream)?;
                            }
                        } else {
                            self.launch_dfly_batch_k1_post_topn(n_pass, cand_n, hi)?;
                        }
                        {
                            let dfly = self
                                .dfly
                                .as_ref()
                                .ok_or_else(|| "missing dfly state".to_string())?;
                            // SAFETY: dfly.h_cand holds DFLY_KMAX * DFLY_TOPN_CANDS >= n_pass * cand_n i32s.
                            let c_ids_all = unsafe {
                                core::slice::from_raw_parts_mut(
                                    dfly.h_cand.as_ptr() as *mut i32,
                                    n_pass * cand_n,
                                )
                            };
                            dfly.d_cand.download_at_async(0, c_ids_all, &self.stream)?;
                            // SAFETY: dfly.h_cscore holds max_batch_reqs * DFLY_TOPN_CANDS >= n_pass * cand_n f32s.
                            let c_sc_all = unsafe {
                                core::slice::from_raw_parts_mut(
                                    dfly.h_cscore.as_ptr() as *mut f32,
                                    n_pass * cand_n,
                                )
                            };
                            dfly.d_cscore.download_at_async(0, c_sc_all, &self.stream)?;
                            self.stream.synchronize()?;
                        }
                        for (p, &(_, req_i, conf_1)) in pass_list[..n_pass].iter().enumerate() {
                            {
                                let dfly = self
                                    .dfly
                                    .as_ref()
                                    .ok_or_else(|| "missing dfly state".to_string())?;
                                // SAFETY: stream synchronized; dfly.h_cand and h_cscore hold n_pass * cand_n elements.
                                let c_ids = unsafe {
                                    core::slice::from_raw_parts(
                                        (dfly.h_cand.as_ptr() as *const i32).add(p * cand_n),
                                        cand_n,
                                    )
                                };
                                // SAFETY: stream synchronized; dfly.h_cscore holds n_pass * cand_n elements.
                                let c_sc = unsafe {
                                    core::slice::from_raw_parts(
                                        (dfly.h_cscore.as_ptr() as *const f32).add(p * cand_n),
                                        cand_n,
                                    )
                                };
                                self.dfly_cand_ids[..cand_n].copy_from_slice(c_ids);
                                self.dfly_cand_scores[..cand_n].copy_from_slice(c_sc);
                            }
                            let sampling = reqs[req_i].sampling;
                            let greedy = sampling.temperature <= 0.0 || sampling.top_k == 1;
                            let cand =
                                self.sample_dfly_cands(cand_n, greedy, sampling, &mut out[req_i].1);
                            out[req_i].0.push(cand);
                            slot_used_suf[req_i] = false;
                            slot_conf[req_i] = conf_1;
                            n_dfly_drafted += 1;
                        }
                    }
                }

                let elapsed_us = t_dfly.elapsed().as_micros() as u64;
                self.dfly_last_draft_ms = (elapsed_us as f32) * 1e-3;
                self.telemetry.dfly2_us = self.telemetry.dfly2_us.saturating_add(elapsed_us);
                self.telemetry.vram_bytes_moved = self
                    .telemetry
                    .vram_bytes_moved
                    .saturating_add(self.dfly_weight_bytes)
                    .saturating_add(lm_reads);
            } else if n_req > 0 {
                let t_dfly = Instant::now();
                for &i in &probe_idx[..n_req] {
                    let r = &reqs[i];
                    if drafted_slots >= cap_slots {
                        break;
                    }
                    if let Some((cand, conf_1)) = self.dfly_draft_one_k1(
                        r.anchor_tok,
                        r.anchor_pos,
                        r.seq,
                        min_conf_dfly,
                        r.sampling,
                        &mut out[i].1,
                    )? {
                        out[i].0.push(cand);
                        slot_used_suf[i] = false;
                        slot_conf[i] = conf_1;
                        drafted_slots += 1;
                        n_dfly_drafted += 1;
                    }
                }
                self.dfly_last_draft_ms = (t_dfly.elapsed().as_micros() as f32) * 1e-3;
            }
            if n_dfly_probed >= 2 && n_dfly_drafted == 0 {
                self.batched_dfly_zero_streak = self.batched_dfly_zero_streak.saturating_add(1);
                if self.batched_dfly_zero_streak >= 2 {
                    let sh = self.batched_dfly_zero_streak.saturating_sub(2).min(2);
                    self.batched_dfly_cooldown = (4u32 << sh).min(12);
                }
            }
        }
        self.batched_dfly_drafted_count = n_dfly_drafted;

        let mut row_cursor = 0usize;
        let mut b_idx = 0usize;
        for i in 0..c {
            if row_cursor < 32 {
                self.batched_spec_acc_mask |= 1u32 << (row_cursor as u32);
            }
            let k_i = out[i].0.len();
            for _ in 0..k_i {
                if b_idx < self.batched_slot_meta.len() {
                    self.batched_slot_meta[b_idx] =
                        (slot_used_suf[i], reqs[i].seq.swa_ring_id, slot_conf[i]);
                    b_idx += 1;
                }
            }
            row_cursor += 1 + k_i;
        }
        Ok(out)
    }
}

fn next_rng_u01_f32(rng_state: &mut u64) -> f32 {
    let mut x = *rng_state;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng_state = x;
    let u = ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) / ((1u64 << 53) as f64);
    (u as f32).clamp(0.0, 0.999_999_94)
}

fn sample_q_dist(q_dist: &[(i32, f32)], rng_state: &mut u64) -> i32 {
    if q_dist.is_empty() {
        return 0;
    }
    let mut x = *rng_state;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng_state = x;
    let u = ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) / ((1u64 << 53) as f64);
    let mut acc = 0.0f64;
    for &(tok, p) in q_dist {
        acc += p as f64;
        if acc >= u {
            return tok;
        }
    }
    q_dist[q_dist.len() - 1].0
}
