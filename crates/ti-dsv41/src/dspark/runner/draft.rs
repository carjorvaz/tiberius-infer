use std::ffi::c_void;
use std::time::Instant;
use ti_cuda::{CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_32F};
use ti_format::gguf::GgmlType;
use crate::cpu_iq::repack_r4::R4IdlePauseGuard;
use crate::cpu_iq::{fmadd_scaled_f32, Dsv41CpuPool};
use crate::kv::{DSV41_HEAD_DIM, DSV41_MAX_SPEC_M};
use crate::quants::{quantize_row_q8_k, BlockQ8K, QK_K};
use crate::runtime::Dsv41Runtime;
use super::super::config::{div_ceil, DSPARK_CAPTURE_MAX_M, DSPARK_HISTORY_RING_SLOTS, DSPARK_LOGIT_COMPACT_CAP, DSPARK_LOGIT_REDUCE_BLOCKS, DSPARK_MAIN_HIDDEN_DIM};
use super::super::weights::{build_dspark_block_inputs, eval_confidence_head, f32_to_f16};
use super::super::scheduler::{DsparkConfidenceScheduler, LiveVerifyCostTracker};
use super::super::cpu_moe::{eval_dspark_layer_q2_k_moe, eval_dspark_layer_q2_k_r4_moe, eval_routed_expert_dspark_mt};
use super::super::r4_cache::{
    eval_dspark_iq2_xxs_kernel_variants, eval_dspark_iq2_xxs_layer_raw_and_r4,
    eval_dspark_mxfp4_layer_raw_and_r4,
};
use super::{dequant_token_row, next_rng_u01, pin_mut_slice, pin_slice, sample_compact_draft_candidates, sample_draft_logits_slice, Dspark1017Runner, DsparkBlockOutput, DsparkDraftToken};

impl Dspark1017Runner {
    pub fn inject_committed_kv(
        &mut self,
        rt: &Dsv41Runtime,
        start_pos: usize,
        n_committed: usize,
    ) -> Result<(), String> {
        self.inject_committed_kv_async(rt, start_pos, n_committed)?;
        if self.inject_pending {
            self.stream.synchronize()?;
            self.inject_pending = false;
        }
        Ok(())
    }

    pub fn inject_committed_kv_async(
        &mut self,
        rt: &Dsv41Runtime,
        start_pos: usize,
        n_committed: usize,
    ) -> Result<(), String> {
        if n_committed == 0 {
            return Ok(());
        }
        let main_hidden_ptr = rt
            .dspark_main_hidden_device_ptr()
            .ok_or("rt.dspark_main_hidden capture is not enabled")?;
        let t0 = Instant::now();
        if self.inject_pending {
            self.ev_inject_done.synchronize()?;
            self.inject_pending = false;
        }
        let d = self.model.cfg.n_embd;
        let hd = DSV41_HEAD_DIM;
        let swa = self.model.cfg.sliding_window;
        let rt_cap = rt.dspark_captured_tokens();
        let cap_n = if rt_cap > 0 {
            n_committed.min(DSPARK_CAPTURE_MAX_M).min(rt_cap)
        } else {
            n_committed.min(DSPARK_CAPTURE_MAX_M)
        };
        let cap_start_pos = start_pos + (n_committed - cap_n);
        let end_pos = start_pos + n_committed;

        // SAFETY: pin_inject_pos and dev_pos hold DSPARK_CAPTURE_MAX_M i32 elements and cap_n <= DSPARK_CAPTURE_MAX_M.
        unsafe {
            let pos_sl = pin_mut_slice::<i32>(&mut self.pin_inject_pos, cap_n);
            for j in 0..cap_n {
                pos_sl[j] = (cap_start_pos + j) as i32;
            }
            self.dev_pos
                .upload_at_async(0, pin_slice::<i32>(&self.pin_inject_pos, cap_n), &self.stream)?;
        }

        let fc_ptr = self.model.weight_bufs[self.model.fc.buf_idx].as_device_ptr();
        let (wf_ptr, wf_bytes, xf_ptr, xf_bytes, cur_all_ptr, cur_all_bytes, kv_all_ptr, kv_all_bytes) =
            rt.dspark_inject_scratch();
        let fc_ok = (self.model.fc.ty == GgmlType::Q8_0 && self.model.fc.is_q8_0_soa)
            || (self.model.fc.ty == GgmlType::Q6_K && (DSPARK_MAIN_HIDDEN_DIM & 255) == 0)
            || matches!(self.model.fc.ty, GgmlType::BF16 | GgmlType::F16);
        let wkv_ok = self.model.layers.iter().all(|l| {
            (l.wkv.ty == GgmlType::Q8_0 && l.wkv.is_q8_0_soa)
                || (l.wkv.ty == GgmlType::Q6_K && (d & 255) == 0)
                || matches!(l.wkv.ty, GgmlType::BF16 | GgmlType::F16)
        });
        let can_gemm_batch = cap_n > DSV41_MAX_SPEC_M
            && fc_ok
            && wkv_ok
            && wf_bytes >= 64 * DSPARK_MAIN_HIDDEN_DIM * 2
            && wf_bytes >= hd * d * 2
            && xf_bytes >= cap_n * DSPARK_MAIN_HIDDEN_DIM * 2
            && cur_all_bytes >= cap_n * d * 4
            && kv_all_bytes >= cap_n * hd * 4;

        if can_gemm_batch {
            {
                let n_elems = cap_n * DSPARK_MAIN_HIDDEN_DIM;
                let mut src_p = main_hidden_ptr;
                let mut dst_p = xf_ptr;
                let mut n_i = n_elems as i32;
                // SAFETY: main_hidden_ptr holds cap_n * DSPARK_MAIN_HIDDEN_DIM f32s and xf_ptr holds equal f16s.
                unsafe {
                    self.kernels.f32_to_f16.launch(
                        (div_ceil((n_elems + 3) / 4, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut src_p as *mut _ as *mut c_void,
                            &mut dst_p as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
            let tile_n = ((wf_bytes / (DSPARK_MAIN_HIDDEN_DIM * 2)) & !63)
                .max(64)
                .min(d);
            let mut row_off = 0usize;
            while row_off < d {
                let n_sub = (d - row_off).min(tile_n);
                let mut dst_wf = wf_ptr;
                let mut nsub_i = n_sub as i32;
                let mut k_i = DSPARK_MAIN_HIDDEN_DIM as i32;
                let fc_f16_ptr = if self.model.fc.ty == GgmlType::F16 {
                    fc_ptr + (row_off * DSPARK_MAIN_HIDDEN_DIM * 2) as u64
                } else if self.model.fc.ty == GgmlType::BF16 {
                    let total_elems = n_sub * DSPARK_MAIN_HIDDEN_DIM;
                    let mut wp = fc_ptr + (row_off * DSPARK_MAIN_HIDDEN_DIM * 2) as u64;
                    let mut tot_i = total_elems as i32;
                    // SAFETY: fc_ptr is BF16 (d x DSPARK_MAIN_HIDDEN_DIM) and wf_ptr holds n_sub * K f16s.
                    unsafe {
                        self.kernels.dequant_bf16_f16.launch(
                            (div_ceil((total_elems + 3) / 4, 256), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut dst_wf as *mut _ as *mut c_void,
                                &mut tot_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                    wf_ptr
                } else if self.model.fc.ty == GgmlType::Q6_K {
                    let nb_fc = DSPARK_MAIN_HIDDEN_DIM >> 8;
                    let mut wp = fc_ptr + (row_off * nb_fc * 210) as u64;
                    // SAFETY: fc_ptr is Q6_K (d x DSPARK_MAIN_HIDDEN_DIM) and wf_ptr holds n_sub * K f16s.
                    unsafe {
                        self.kernels.dequant_q6_k_f16.launch(
                            (div_ceil(n_sub * nb_fc, 8), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut dst_wf as *mut _ as *mut c_void,
                                &mut nsub_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                    wf_ptr
                } else {
                    let mut wp = fc_ptr;
                    let mut ro_i = row_off as i32;
                    let mut ntot_i = d as i32;
                    // SAFETY: fc_ptr is Q8_0 SoA (d x DSPARK_MAIN_HIDDEN_DIM) and wf_ptr holds n_sub * K f16s.
                    unsafe {
                        self.kernels.dequant_q8_0_soa_f16.launch(
                            (div_ceil(n_sub * (DSPARK_MAIN_HIDDEN_DIM >> 5), 8), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut dst_wf as *mut _ as *mut c_void,
                                &mut ro_i as *mut _ as *mut c_void,
                                &mut ntot_i as *mut _ as *mut c_void,
                                &mut nsub_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                    wf_ptr
                };
                self.cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    n_sub,
                    cap_n,
                    DSPARK_MAIN_HIDDEN_DIM,
                    1.0,
                    fc_f16_ptr,
                    DSPARK_MAIN_HIDDEN_DIM,
                    0,
                    xf_ptr,
                    DSPARK_MAIN_HIDDEN_DIM,
                    0,
                    0.0,
                    cur_all_ptr + (row_off * 4) as u64,
                    CUDA_R_32F,
                    d,
                    0,
                    1,
                    &self.stream,
                )?;
                row_off += n_sub;
            }

            self.rms_norm(
                cur_all_ptr,
                self.model.weight_bufs[self.model.enc_output_norm.buf_idx].as_device_ptr(),
                cur_all_ptr,
                cap_n,
                d,
            )?;
            {
                let n_elems = cap_n * d;
                let mut src_p = cur_all_ptr;
                let mut dst_p = xf_ptr;
                let mut n_i = n_elems as i32;
                // SAFETY: cur_all_ptr holds cap_n * d f32s and xf_ptr holds >= cap_n * d f16s.
                unsafe {
                    self.kernels.f32_to_f16.launch(
                        (div_ceil((n_elems + 3) / 4, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut src_p as *mut _ as *mut c_void,
                            &mut dst_p as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }

            let pos_all_ptr = self.dev_pos.as_device_ptr();
            for il in 0..self.model.cfg.block_count {
                let lyr = &self.model.layers[il];
                let mut wkv_p = self.model.weight_bufs[lyr.wkv.buf_idx].as_device_ptr();
                let mut dst_wf = wf_ptr;
                let mut nsub_i = hd as i32;
                let mut k_i = d as i32;
                let wkv_f16_ptr = if lyr.wkv.ty == GgmlType::F16 {
                    wkv_p
                } else if lyr.wkv.ty == GgmlType::BF16 {
                    let total_elems = hd * d;
                    let mut tot_i = total_elems as i32;
                    // SAFETY: wkv is BF16 (hd x d) and wf_ptr holds >= hd * d f16s.
                    unsafe {
                        self.kernels.dequant_bf16_f16.launch(
                            (div_ceil((total_elems + 3) / 4, 256), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wkv_p as *mut _ as *mut c_void,
                                &mut dst_wf as *mut _ as *mut c_void,
                                &mut tot_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                    wf_ptr
                } else if lyr.wkv.ty == GgmlType::Q6_K {
                    // SAFETY: wkv is Q6_K (hd x d) and wf_ptr holds >= hd * d f16s.
                    unsafe {
                        self.kernels.dequant_q6_k_f16.launch(
                            (div_ceil(hd * (d >> 8), 8), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wkv_p as *mut _ as *mut c_void,
                                &mut dst_wf as *mut _ as *mut c_void,
                                &mut nsub_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                    wf_ptr
                } else {
                    let mut ro_i = 0i32;
                    let mut ntot_i = hd as i32;
                    // SAFETY: wkv is Q8_0 SoA (hd x d) and wf_ptr holds >= hd * d f16s.
                    unsafe {
                        self.kernels.dequant_q8_0_soa_f16.launch(
                            (div_ceil(hd * (d >> 5), 8), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wkv_p as *mut _ as *mut c_void,
                                &mut dst_wf as *mut _ as *mut c_void,
                                &mut ro_i as *mut _ as *mut c_void,
                                &mut ntot_i as *mut _ as *mut c_void,
                                &mut nsub_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                    wf_ptr
                };
                self.cublas
                    .gemm_f16_tn_f32(wkv_f16_ptr, xf_ptr, kv_all_ptr, cap_n, hd, d, &self.stream)?;
                self.rms_norm(
                    kv_all_ptr,
                    self.model.weight_bufs[lyr.attn_kv_a_norm.buf_idx].as_device_ptr(),
                    kv_all_ptr,
                    cap_n,
                    hd,
                )?;
                self.apply_rope_at(kv_all_ptr, pos_all_ptr, cap_n, 1, 1.0)?;

                let mut kvp = kv_all_ptr;
                let mut ringp = self.model.mtp_kv_rings[il].as_device_ptr();
                let mut posp = pos_all_ptr;
                let mut nt_i = cap_n as i32;
                let mut hd_i = hd as i32;
                let mut rs_i = swa as i32;
                // SAFETY: kv_all_ptr holds cap_n * hd f32s and mtp_kv_rings holds swa * hd f16s.
                unsafe {
                    self.kernels.kv_write_raw_f16.launch(
                        (div_ceil(cap_n * hd, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut kvp as *mut _ as *mut c_void,
                            &mut ringp as *mut _ as *mut c_void,
                            &mut posp as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void,
                            &mut hd_i as *mut _ as *mut c_void,
                            &mut rs_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }

                let mut hringp = self.kv_history_rings[il].as_device_ptr();
                let mut hrs_i = DSPARK_HISTORY_RING_SLOTS as i32;
                // SAFETY: kv_history_rings holds DSPARK_HISTORY_RING_SLOTS * hd f16s.
                unsafe {
                    self.kernels.kv_write_raw_f16.launch(
                        (div_ceil(cap_n * hd, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut kvp as *mut _ as *mut c_void,
                            &mut hringp as *mut _ as *mut c_void,
                            &mut posp as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void,
                            &mut hd_i as *mut _ as *mut c_void,
                            &mut hrs_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
            self.ev_inject_done.record(&self.stream)?;
            self.inject_pending = true;
        } else if cap_n <= DSV41_MAX_SPEC_M
            && self
                .graphs
                .as_ref()
                .is_some_and(|g| g.inject_main_hidden_ptr == main_hidden_ptr && cap_n <= g.inject_kv.len())
        {
            if let Some(ref g) = self.graphs {
                g.inject_kv[cap_n - 1].launch(&self.stream)?;
            }
            self.ev_inject_done.record(&self.stream)?;
            self.inject_pending = true;
        } else {
            let mut off = 0usize;
            while off < cap_n {
                let chunk = (cap_n - off).min(DSV41_MAX_SPEC_M);
                let chunk_hidden_ptr =
                    main_hidden_ptr + (off * DSPARK_MAIN_HIDDEN_DIM * 4) as u64;
                let chunk_pos_ptr = self.dev_pos.as_device_ptr() + (off * 4) as u64;
                self.launch_inject_kv_chunk(chunk_hidden_ptr, chunk_pos_ptr, chunk)?;
                off += chunk;
            }
            self.ev_inject_done.record(&self.stream)?;
            self.inject_pending = true;
        }
        if cap_start_pos != self.model.committed_seq_len
            || self.kv_history_valid_from > cap_start_pos
        {
            self.kv_history_valid_from = cap_start_pos;
        }
        self.kv_history_valid_from = self
            .kv_history_valid_from
            .max(end_pos.saturating_sub(DSPARK_HISTORY_RING_SLOTS));
        self.model.committed_seq_len = end_pos;
        self.stats.inject_calls += 1;
        self.stats.inject_tokens += cap_n as u64;
        self.stats.inject_us += t0.elapsed().as_micros() as u64;
        Ok(())
    }

    pub fn shortlist_vocab_size(&self) -> Option<usize> {
        self.pruned_vocab.as_ref().map(|pv| pv.shortlist_ids().len())
    }

    pub fn is_shortlist_active(&self) -> bool {
        self.d_shortlist_ids.is_some() && self.pruned_vocab.is_some()
    }

    pub fn prefill_with_capture(
        &mut self,
        rt: &mut Dsv41Runtime,
        prompt: &[i32],
    ) -> Result<Vec<f32>, String> {
        if prompt.is_empty() {
            return Err("prefill_with_capture: empty prompt".to_string());
        }
        rt.reset()?;
        self.reset()?;
        if rt.layer_major_prefill_enabled() && prompt.len() > rt.max_chunk {
            let mut last_logits = Vec::new();
            let span_cap = rt.effective_layer_major_span_tokens();
            let mut off = 0usize;
            while off < prompt.len() {
                let take = (prompt.len() - off).min(span_cap);
                let is_last = off + take == prompt.len();
                let lg = rt.forward_span_layer_major(
                    &prompt[off..off + take],
                    &prompt[..off + take],
                    off,
                    is_last,
                )?;
                self.inject_committed_kv(rt, off, take)?;
                if is_last {
                    last_logits = lg.unwrap_or_default();
                }
                off += take;
            }
            return Ok(last_logits);
        }
        let mut last_logits = Vec::new();
        let mut off = 0usize;
        while off < prompt.len() {
            let take = (prompt.len() - off).min(rt.max_chunk);
            let is_last = off + take == prompt.len();
            let lg = rt.forward_chunk(&prompt[off..off + take], &prompt[..off + take], off, is_last)?;
            self.inject_committed_kv(rt, off, take)?;
            if is_last {
                last_logits = lg.unwrap_or_default();
            }
            off += take;
        }
        Ok(last_logits)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_5(
        &mut self,
        rt: &Dsv41Runtime,
        anchor_tok: i32,
        anchor_pos: usize,
        temperature: f32,
        top_k: usize,
        rng_state: &mut u64,
        scheduler: &DsparkConfidenceScheduler,
    ) -> Result<DsparkBlockOutput, String> {
        self.draft_block_5_with_live_costs(
            rt,
            anchor_tok,
            anchor_pos,
            temperature,
            top_k,
            rng_state,
            scheduler,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_5_with_live_costs(
        &mut self,
        rt: &Dsv41Runtime,
        anchor_tok: i32,
        anchor_pos: usize,
        temperature: f32,
        top_k: usize,
        rng_state: &mut u64,
        scheduler: &DsparkConfidenceScheduler,
        live_costs: Option<&LiveVerifyCostTracker>,
    ) -> Result<DsparkBlockOutput, String> {
        if self.model.committed_seq_len != anchor_pos {
            return Err(format!(
                "DSpark KV ring out of sync: committed_seq_len={} != anchor_pos={anchor_pos}",
                self.model.committed_seq_len
            ));
        }
        if self.pending_r4_preload.is_some() {
            self.wait_r4_ready();
        }
        let _pause_r4 = R4IdlePauseGuard::new();
        let t_all = Instant::now();
        let prof = self.flags.profile;
        let b = self.model.cfg.block_size;
        let d = self.model.cfg.n_embd;
        let ff = self.model.cfg.n_ff;
        let top_k_exp = self.model.cfg.n_expert_used;
        let n_sel = b * top_k_exp;
        let n_layers = self.model.cfg.block_count;

        let (_draft_ids, draft_pos) =
            build_dspark_block_inputs(anchor_tok, anchor_pos, self.model.cfg.mask_token_id);

        let t_stage = Instant::now();
        // SAFETY: pin_emb holds b * d f32s, pin_pos holds DSPARK_CAPTURE_MAX_M i32s, and uploads complete before next host reuse.
        unsafe {
            let emb0 = pin_mut_slice::<f32>(&mut self.pin_emb, d);
            dequant_token_row(&rt.model, anchor_tok, d, emb0)?;
            let pos_sl = pin_mut_slice::<i32>(&mut self.pin_pos, b);
            pos_sl.copy_from_slice(&draft_pos[..b]);
            self.cur_f32
                .upload_at_async(0, pin_slice::<f32>(&self.pin_emb, d), &self.stream)?;
            self.dev_pos
                .upload_at_async(0, pin_slice::<i32>(&self.pin_pos, b), &self.stream)?;
        }
        if prof {
            self.profile.emb_us += t_stage.elapsed().as_micros() as u64;
        }

        for il in 0..n_layers {
            if il == 0 {
                let ts = Instant::now();
                if let Some(ref g) = self.graphs {
                    g.pre_attn_l0.launch(&self.stream)?;
                } else {
                    self.launch_pre_attn_layer(0, true)?;
                }
                if prof {
                    self.stream.synchronize()?;
                    self.profile.pre_attn_us += ts.elapsed().as_micros() as u64;
                }
            }

            let ts_attn = Instant::now();
            self.launch_bidir_attn(il, anchor_pos)?;
            if prof {
                self.stream.synchronize()?;
                self.profile.attn_us += ts_attn.elapsed().as_micros() as u64;
            }

            let ts_post = Instant::now();
            if let Some(ref g) = self.graphs {
                g.post_attn_router[il].launch(&self.stream)?;
            } else {
                self.launch_post_attn_router(il)?;
            }
            self.ev_router_ready.record(&self.stream)?;
            self.stream_d2h.wait_event(&self.ev_router_ready)?;
            // SAFETY: pinned download buffers hold b * d f32s and n_sel u32/f32 entries; ev_d2h_done.synchronize follows before host reads.
            unsafe {
                self.cur_f32.download_at_async(
                    0,
                    pin_mut_slice::<f32>(&mut self.pin_cur, b * d),
                    &self.stream_d2h,
                )?;
                self.dev_topk_ids.download_at_async(
                    0,
                    pin_mut_slice::<u32>(&mut self.pin_topk_ids, n_sel),
                    &self.stream_d2h,
                )?;
                self.dev_topk_weights.download_at_async(
                    0,
                    pin_mut_slice::<f32>(&mut self.pin_topk_wts, n_sel),
                    &self.stream_d2h,
                )?;
            }
            self.ev_d2h_done.record(&self.stream_d2h)?;

            let ts_sh = Instant::now();
            if let Some(ref g) = self.graphs {
                g.shexp_overlap[il].launch(&self.stream)?;
            } else {
                self.launch_shexp_overlap(il)?;
            }
            if il + 1 == n_layers {
                let rank = self.model.cfg.markov_rank;
                let mw2_t = self.model.markov_w2;
                let mw2_ptr = self.model.weight_bufs[mw2_t.buf_idx].as_device_ptr();
                self.model
                    .lookup_markov_embed_f32(anchor_tok, &mut self.markov_e_f32)?;
                match mw2_t.ty {
                    GgmlType::F16 => {
                        // SAFETY: pin_markov_e holds rank f32s (>= rank u16s) and remains pinned during async upload.
                        unsafe {
                            let e16 = pin_mut_slice::<u16>(&mut self.pin_markov_e, rank);
                            for r in 0..rank {
                                e16[r] = f32_to_f16(self.markov_e_f32[r]);
                            }
                            self.dev_markov_e.upload_at_async(
                                0,
                                pin_slice::<u16>(&self.pin_markov_e, rank),
                                &self.stream,
                            )?;
                        }
                        self.cublas.gemm_strided_batched_f16_in(
                            CUBLAS_OP_T,
                            CUBLAS_OP_N,
                            self.eff_vocab_size,
                            1,
                            rank,
                            1.0,
                            mw2_ptr,
                            rank,
                            0,
                            self.dev_markov_e.as_device_ptr(),
                            rank,
                            0,
                            0.0,
                            self.dev_markov_delta.as_device_ptr(),
                            CUDA_R_32F,
                            self.eff_vocab_size,
                            0,
                            1,
                            &self.stream,
                        )?;
                    }
                    other => {
                        // SAFETY: pin_markov_e holds rank f32s and remains pinned during async upload.
                        unsafe {
                            let ef = pin_mut_slice::<f32>(&mut self.pin_markov_e, rank);
                            ef.copy_from_slice(&self.markov_e_f32);
                            self.dev_markov_e.upload_at_async(
                                0,
                                pin_slice::<f32>(&self.pin_markov_e, rank),
                                &self.stream,
                            )?;
                        }
                        self.matmul_dev(
                            mw2_ptr,
                            other,
                            mw2_t.is_q8_0_soa,
                            self.dev_markov_e.as_device_ptr(),
                            self.dev_markov_e_q8_1.as_device_ptr(),
                            self.dev_markov_delta.as_device_ptr(),
                            1,
                            self.eff_vocab_size,
                            rank,
                            false,
                        )?;
                    }
                }
            }
            if prof {
                self.profile.shexp_launch_us += ts_sh.elapsed().as_micros() as u64;
            }
            self.ev_d2h_done.synchronize()?;
            self.inject_pending = false;
            if prof {
                self.profile.post_attn_router_us += ts_post.elapsed().as_micros() as u64;
            }

            let t_cpu = Instant::now();
            let clamp_exp = self
                .model
                .cfg
                .swiglu_clamp_exp
                .get(il)
                .copied()
                .unwrap_or(10.0);
            if let Some(ref mut r4_cache) = self.q2k_r4_cache {
                // SAFETY: stream was synchronized above so pinned host buffers are quiescent and hold b*d / n_sel elements.
                let (host_cur, host_ids, host_wts, out_acc) = unsafe {
                    (
                        pin_slice::<f32>(&self.pin_cur, b * d),
                        pin_slice::<u32>(&self.pin_topk_ids, n_sel),
                        pin_slice::<f32>(&self.pin_topk_wts, n_sel),
                        pin_mut_slice::<f32>(&mut self.pin_cpu_moe_out, b * d),
                    )
                };
                let uniq = if r4_cache.uses_generic_r4() {
                    r4_cache.eval_generic_r4_layer(
                        self.pool,
                        il,
                        b,
                        d,
                        ff,
                        top_k_exp,
                        clamp_exp,
                        host_cur,
                        host_ids,
                        host_wts,
                        out_acc,
                    )
                } else {
                    eval_dspark_layer_q2_k_r4_moe(
                        self.pool,
                        il,
                        b,
                        d,
                        ff,
                        top_k_exp,
                        clamp_exp,
                        host_cur,
                        host_ids,
                        host_wts,
                        r4_cache,
                        &mut self.moe_scratch,
                        out_acc,
                    )
                };
                self.stats.draft_unique_experts += uniq as u64;
            } else {
                // SAFETY: stream was synchronized above so pinned host buffers are quiescent and hold b*d / n_sel elements.
                let (host_cur, host_ids, host_wts, out_acc) = unsafe {
                    (
                        pin_slice::<f32>(&self.pin_cur, b * d),
                        pin_slice::<u32>(&self.pin_topk_ids, n_sel),
                        pin_slice::<f32>(&self.pin_topk_wts, n_sel),
                        pin_mut_slice::<f32>(&mut self.pin_cpu_moe_out, b * d),
                    )
                };
                let nb_in = d / QK_K;
                let mut q8_toks = vec![vec![BlockQ8K::default(); nb_in]; b];
                for t in 0..b {
                    quantize_row_q8_k(&host_cur[t * d..(t + 1) * d], &mut q8_toks[t]);
                }
                let mut groups: Vec<(usize, Vec<(usize, f32)>)> = Vec::with_capacity(n_sel);
                for t in 0..b {
                    for k in 0..top_k_exp {
                        let e = host_ids[t * top_k_exp + k] as usize;
                        let w = host_wts[t * top_k_exp + k];
                        if let Some((_, list)) = groups.iter_mut().find(|(id, _)| *id == e) {
                            list.push((t, w));
                        } else {
                            groups.push((e, vec![(t, w)]));
                        }
                    }
                }
                out_acc.fill(0.0);
                let routed = &self.model.layers[il].routed_cpu;
                self.stats.draft_unique_experts += groups.len() as u64;
                if routed.gate_ty == GgmlType::Q2_K
                    && routed.up_ty == GgmlType::Q2_K
                    && routed.down_ty == GgmlType::Q2_K
                {
                    eval_dspark_layer_q2_k_moe(
                        self.pool,
                        d,
                        ff,
                        routed,
                        clamp_exp,
                        &q8_toks,
                        &groups,
                        out_acc,
                    )?;
                } else {
                    groups.sort_unstable_by(|a, b| {
                        b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0))
                    });
                    for (eid, pairs) in groups {
                        let m_e = pairs.len();
                        let mut y_sub = Vec::with_capacity(m_e);
                        for &(t, _) in &pairs {
                            y_sub.push(q8_toks[t].clone());
                        }
                        let mut exp_out = vec![0.0f32; m_e * d];
                        // SAFETY: eid < n_expert and routed pointers reference live GGUF mmap slices of mat_bytes each.
                        let (gate_b, up_b, down_b) = unsafe {
                            (
                                core::slice::from_raw_parts(
                                    routed.gate_ptr.add(eid * routed.gate_mat_bytes),
                                    routed.gate_mat_bytes,
                                ),
                                core::slice::from_raw_parts(
                                    routed.up_ptr.add(eid * routed.up_mat_bytes),
                                    routed.up_mat_bytes,
                                ),
                                core::slice::from_raw_parts(
                                    routed.down_ptr.add(eid * routed.down_mat_bytes),
                                    routed.down_mat_bytes,
                                ),
                            )
                        };
                        eval_routed_expert_dspark_mt(
                            self.pool,
                            d,
                            ff,
                            routed.gate_ty,
                            gate_b,
                            routed.up_ty,
                            up_b,
                            routed.down_ty,
                            down_b,
                            clamp_exp,
                            &y_sub,
                            &mut exp_out,
                        )?;
                        for (mi, &(t, w)) in pairs.iter().enumerate() {
                            let dst = &mut out_acc[t * d..(t + 1) * d];
                            let src = &exp_out[mi * d..(mi + 1) * d];
                            // SAFETY: dst and src are disjoint d-element f32 slices.
                            unsafe {
                                fmadd_scaled_f32(dst.as_mut_ptr(), src.as_ptr(), w, d);
                            }
                        }
                    }
                }
            }
            let cpu_dt = t_cpu.elapsed().as_micros() as u64;
            self.stats.draft_cpu_moe_us += cpu_dt;
            if prof {
                self.profile.cpu_moe_us += cpu_dt;
            }

            let ts_h2d = Instant::now();
            // SAFETY: pin_cpu_moe_out holds b * d f32s and remains pinned until stream consumes the upload.
            unsafe {
                self.dev_cpu_moe_out.upload_at_async(
                    0,
                    pin_slice::<f32>(&self.pin_cpu_moe_out, b * d),
                    &self.stream,
                )?;
            }
            if il + 1 < n_layers {
                if let Some(ref g) = self.graphs {
                    g.post_moe_to_next_attn[il].launch(&self.stream)?;
                } else {
                    self.launch_post_moe()?;
                    self.launch_pre_attn_layer(il + 1, false)?;
                }
                if prof {
                    self.stream.synchronize()?;
                    self.profile.moe_h2d_post_us += ts_h2d.elapsed().as_micros() as u64;
                }
            }
        }

        let ts_col = Instant::now();
        if let Some(ref g) = self.graphs {
            g.final_collapse.launch(&self.stream)?;
        } else {
            self.launch_final_collapse()?;
        }
        // SAFETY: pin_h_collapsed holds b * d f32s and stream.synchronize follows immediately.
        unsafe {
            self.h_collapsed.download_at_async(
                0,
                pin_mut_slice::<f32>(&mut self.pin_h_collapsed, b * d),
                &self.stream,
            )?;
        }
        self.stream.synchronize()?;
        if prof {
            self.profile.collapse_us += ts_col.elapsed().as_micros() as u64;
        }

        let rank = self.model.cfg.markov_rank;
        let mw2_t = self.model.markov_w2;
        let mw2_ptr = self.model.weight_bufs[mw2_t.buf_idx].as_device_ptr();
        let can_lazy_head = self.d_shortlist_ids.is_some()
            || (self.draft_output_weight_ty == GgmlType::Q5_K && (d % 1024) == 0)
            || (self.draft_output_weight_ty == GgmlType::Q6_K && (d % 256) == 0)
            || (self.draft_output_weight_ty == GgmlType::Q8_0
                && self.draft_output_weight_is_soa
                && (d % 32) == 0);
        let lazy_thresh = self.flags.lazy_head_thresh;
        let mut raw_confs = Vec::with_capacity(b);
        let mut tokens = Vec::with_capacity(b);
        let mut prev = anchor_tok;
        let mut surv = 1.0f32;
        let mut expected_so_far = 1.0f32;
        let mut head_launched = false;
        let mut use_lazy_head = false;

        for i in 0..b {
            let ts_mk = Instant::now();
            if i > 0 {
                self.model
                    .lookup_markov_embed_f32(prev, &mut self.markov_e_f32)?;
            }
            let conf_i = {
                // SAFETY: stream.synchronize completed h_collapsed download into pin_h_collapsed of length b * d.
                let h_all = unsafe { pin_slice::<f32>(&self.pin_h_collapsed, b * d) };
                eval_confidence_head(
                    &self.model.conf_proj_host,
                    &h_all[i * d..(i + 1) * d],
                    &self.markov_e_f32,
                )
            };
            raw_confs.push(conf_i);
            if !scheduler.should_continue_markov_step(i, conf_i, surv) {
                self.stats.draft_early_stops += 1;
                if prof && i == 0 {
                    self.profile.k0_pmin += 1;
                }
                break;
            }
            let cal_i = (conf_i * scheduler.conf_calib).clamp(0.0, 1.0);
            let next_surv = surv * cal_i;
            if let Some(lc) = live_costs {
                let can_reach = if i == 0 {
                    scheduler.can_reach_live_roi_from_step0(conf_i, b, lc)
                } else {
                    Self::can_reach_live_roi_from_step(expected_so_far, next_surv, i, b, lc)
                };
                if !can_reach {
                    self.stats.draft_early_stops += 1;
                    if prof && i == 0 {
                        self.profile.k0_step0_roi += 1;
                    }
                    break;
                }
            }
            surv = next_surv;
            expected_so_far += surv;
            self.stats.draft_markov_steps += 1;

            if !head_launched {
                if can_lazy_head && conf_i < lazy_thresh {
                    use_lazy_head = true;
                } else if let Some(ref g) = self.graphs {
                    g.head_q5k.launch(&self.stream)?;
                } else {
                    self.launch_head_q5k()?;
                }
                head_launched = true;
            } else if use_lazy_head {
                if let Some(ref g) = self.graphs {
                    g.head_q5k.launch(&self.stream)?;
                } else {
                    self.launch_head_q5k()?;
                }
                use_lazy_head = false;
            }
            if use_lazy_head {
                self.launch_head_q5k_row(i)?;
            }

            let row_byte_off = i * self.eff_vocab_size * 4;
            let row_ptr = self.dev_base_logits.as_device_ptr() + row_byte_off as u64;
            let delta_ptr: u64 = if i == 0 {
                self.dev_markov_delta.as_device_ptr()
            } else {
                match mw2_t.ty {
                    GgmlType::F16 => {
                        // SAFETY: pin_markov_e holds rank f32s (>= rank u16s) and remains pinned during async upload.
                        unsafe {
                            let e16 = pin_mut_slice::<u16>(&mut self.pin_markov_e, rank);
                            for r in 0..rank {
                                e16[r] = f32_to_f16(self.markov_e_f32[r]);
                            }
                            self.dev_markov_e.upload_at_async(
                                0,
                                pin_slice::<u16>(&self.pin_markov_e, rank),
                                &self.stream,
                            )?;
                        }
                        self.cublas.gemm_strided_batched_f16_in(
                            CUBLAS_OP_T,
                            CUBLAS_OP_N,
                            self.eff_vocab_size,
                            1,
                            rank,
                            1.0,
                            mw2_ptr,
                            rank,
                            0,
                            self.dev_markov_e.as_device_ptr(),
                            rank,
                            0,
                            1.0,
                            row_ptr,
                            CUDA_R_32F,
                            self.eff_vocab_size,
                            0,
                            1,
                            &self.stream,
                        )?;
                        0u64
                    }
                    GgmlType::BF16 if (rank & 7) == 0 => {
                        // SAFETY: pin_markov_e holds rank f32s and remains pinned during async upload.
                        unsafe {
                            let ef = pin_mut_slice::<f32>(&mut self.pin_markov_e, rank);
                            ef.copy_from_slice(&self.markov_e_f32);
                            self.dev_markov_e.upload_at_async(
                                0,
                                pin_slice::<f32>(&self.pin_markov_e, rank),
                                &self.stream,
                            )?;
                        }
                        self.matmul_bf16_m1_add(
                            mw2_ptr,
                            self.dev_markov_e.as_device_ptr(),
                            row_ptr,
                            self.eff_vocab_size,
                            rank,
                            true,
                        )?;
                        0u64
                    }
                    other => {
                        // SAFETY: pin_markov_e holds rank f32s and remains pinned during async upload.
                        unsafe {
                            let ef = pin_mut_slice::<f32>(&mut self.pin_markov_e, rank);
                            ef.copy_from_slice(&self.markov_e_f32);
                            self.dev_markov_e.upload_at_async(
                                0,
                                pin_slice::<f32>(&self.pin_markov_e, rank),
                                &self.stream,
                            )?;
                        }
                        self.matmul_dev(
                            mw2_ptr,
                            other,
                            mw2_t.is_q8_0_soa,
                            self.dev_markov_e.as_device_ptr(),
                            self.dev_markov_e_q8_1.as_device_ptr(),
                            self.dev_markov_delta.as_device_ptr(),
                            1,
                            self.eff_vocab_size,
                            rank,
                            false,
                        )?;
                        self.dev_markov_delta.as_device_ptr()
                    }
                }
            };

            let u01 = next_rng_u01(rng_state);
            let is_greedy = temperature <= 0.0 || top_k == 1;
            let compact_base = self.dev_logit_compact.as_device_ptr();
            let mut lp = row_ptr;
            let mut dp = delta_ptr;
            let mut bmax_p = self.dev_logit_block_max.as_device_ptr();
            let mut bidx_p = self.dev_logit_block_idx.as_device_ptr();
            let mut cnt_p = compact_base + 8;
            let mut n_i = self.eff_vocab_size as i32;
            // SAFETY: device pointers and counts match k_dspark_logits_max_f32 ABI.
            unsafe {
                self.kernels.dspark_logits_max_f32.launch(
                    (DSPARK_LOGIT_REDUCE_BLOCKS as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut lp as *mut _ as *mut c_void,
                        &mut dp as *mut _ as *mut c_void,
                        &mut bmax_p as *mut _ as *mut c_void,
                        &mut bidx_p as *mut _ as *mut c_void,
                        &mut cnt_p as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
            let mut out_max_p = compact_base;
            let mut out_argmax_p = compact_base + 4;
            let mut nb_i = DSPARK_LOGIT_REDUCE_BLOCKS as i32;
            // SAFETY: device pointers match k_dspark_logits_argmax_finalize ABI.
            unsafe {
                self.kernels.dspark_logits_argmax_finalize.launch(
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut bmax_p as *mut _ as *mut c_void,
                        &mut bidx_p as *mut _ as *mut c_void,
                        &mut out_max_p as *mut _ as *mut c_void,
                        &mut out_argmax_p as *mut _ as *mut c_void,
                        &mut nb_i as *mut _ as *mut c_void,
                    ],
                )?;
            }

            let (tok_i, q_dist) = if is_greedy {
                // SAFETY: pin_logit_compact holds at least 4 u32 header words.
                unsafe {
                    self.dev_logit_compact.download_at_async(
                        0,
                        pin_mut_slice::<u32>(&mut self.pin_logit_compact, 4),
                        &self.stream,
                    )?;
                }
                self.stream.synchronize()?;
                // SAFETY: stream.synchronize completed download of the 4 u32 header words.
                let hdr = unsafe { pin_slice::<u32>(&self.pin_logit_compact, 4) };
                let aidx = (hdr[1] as usize).min(self.eff_vocab_size.saturating_sub(1));
                let full_id = match self.pruned_vocab {
                    Some(ref pv) => pv.to_full_id(aidx),
                    None => aidx as i32,
                };
                (full_id, Vec::new())
            } else {
                let inv_t = 1.0f32 / temperature.max(1e-5);
                let mut margin = 20.0f32 / inv_t;
                let mut ids_p = compact_base + 16;
                let mut vals_p = compact_base + 16 + (DSPARK_LOGIT_COMPACT_CAP * 4) as u64;
                let mut max_out_i = DSPARK_LOGIT_COMPACT_CAP as i32;
                // SAFETY: device pointers and capacities match k_dspark_logits_filter_cutoff ABI.
                unsafe {
                    self.kernels.dspark_logits_filter_cutoff.launch(
                        (DSPARK_LOGIT_REDUCE_BLOCKS as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut lp as *mut _ as *mut c_void,
                            &mut out_max_p as *mut _ as *mut c_void,
                            &mut ids_p as *mut _ as *mut c_void,
                            &mut vals_p as *mut _ as *mut c_void,
                            &mut cnt_p as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut margin as *mut _ as *mut c_void,
                            &mut max_out_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
                let total_words = 4 + 2 * DSPARK_LOGIT_COMPACT_CAP;
                // SAFETY: pin_logit_compact holds 16 + DSPARK_LOGIT_COMPACT_CAP * 8 bytes.
                unsafe {
                    self.dev_logit_compact.download_at_async(
                        0,
                        pin_mut_slice::<u32>(&mut self.pin_logit_compact, total_words),
                        &self.stream,
                    )?;
                }
                self.stream.synchronize()?;
                let compact_res = {
                    // SAFETY: stream.synchronize completed download of total_words into pin_logit_compact.
                    let words = unsafe { pin_slice::<u32>(&self.pin_logit_compact, total_words) };
                    let max_l = f32::from_bits(words[0]);
                    let cnt = words[2] as usize;
                    if max_l.is_finite() && cnt > 0 && cnt <= DSPARK_LOGIT_COMPACT_CAP {
                        let ids_sl = &words[4..4 + cnt];
                        // SAFETY: pin_logit_compact is 4-byte aligned and holds total_words initialized values.
                        let f32_all =
                            unsafe { pin_slice::<f32>(&self.pin_logit_compact, total_words) };
                        let vals_sl = &f32_all[4 + DSPARK_LOGIT_COMPACT_CAP..4 + DSPARK_LOGIT_COMPACT_CAP + cnt];
                        sample_compact_draft_candidates(
                            ids_sl,
                            vals_sl,
                            self.eff_vocab_size,
                            self.pruned_vocab.as_ref(),
                            temperature,
                            top_k,
                            64,
                            u01,
                        )
                    } else {
                        None
                    }
                };
                if let Some(res) = compact_res {
                    res
                } else {
                    // SAFETY: pin_logits_row holds eff_vocab_size f32s and stream.synchronize follows immediately.
                    unsafe {
                        self.dev_base_logits.download_at_async(
                            row_byte_off,
                            pin_mut_slice::<f32>(&mut self.pin_logits_row, self.eff_vocab_size),
                            &self.stream,
                        )?;
                    }
                    self.stream.synchronize()?;
                    // SAFETY: stream.synchronize completed download of eff_vocab_size f32s into pin_logits_row.
                    let logits_row =
                        unsafe { pin_slice::<f32>(&self.pin_logits_row, self.eff_vocab_size) };
                    sample_draft_logits_slice(
                        logits_row,
                        self.pruned_vocab.as_ref(),
                        temperature,
                        top_k,
                        64,
                        u01,
                    )
                }
            };
            tokens.push(DsparkDraftToken {
                token_id: tok_i,
                raw_conf: conf_i,
                q_dist,
            });
            prev = tok_i;
            if prof {
                let d_us = ts_mk.elapsed().as_micros() as u64;
                if i == 0 {
                    self.profile.head_markov0_us += d_us;
                } else {
                    self.profile.markov_rest_us += d_us;
                }
            }
        }

        let used_confs = &raw_confs[..tokens.len()];
        let (k_post, _) = if let Some(lc) = live_costs {
            scheduler.select_live_post_draft_k(used_confs, lc)
        } else {
            scheduler.select_post_draft_k(used_confs)
        };
        if prof {
            if k_post == 0 && !tokens.is_empty() {
                self.profile.k0_post_k += 1;
            }
            self.profile.k_hist[k_post.min(5)] += 1;
        }
        tokens.truncate(k_post);

        let dt_us = t_all.elapsed().as_micros() as u64;
        self.stats.draft_calls += 1;
        self.stats.draft_us += dt_us;
        Ok(DsparkBlockOutput {
            tokens,
            raw_confs,
            low_roi_step: k_post == 0,
            draft_elapsed_ms: (dt_us as f32) / 1000.0,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eval_mxfp4_layer_raw_and_r4(
        d: usize,
        ff: usize,
        n_exp: usize,
        b: usize,
        top_k: usize,
        clamp: f32,
        gate_all: &[u8],
        up_all: &[u8],
        down_all: &[u8],
        host_cur: &[f32],
        host_ids: &[u32],
        host_wts: &[f32],
        pool: &Dsv41CpuPool,
    ) -> Result<(usize, Vec<f32>, Vec<f32>), String> {
        eval_dspark_mxfp4_layer_raw_and_r4(
            d, ff, n_exp, b, top_k, clamp, gate_all, up_all, down_all, host_cur, host_ids,
            host_wts, pool,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eval_iq2_xxs_layer_raw_and_r4(
        d: usize,
        ff: usize,
        n_exp: usize,
        b: usize,
        top_k: usize,
        clamp: f32,
        gate_all: &[u8],
        up_all: &[u8],
        down_all: &[u8],
        host_cur: &[f32],
        host_ids: &[u32],
        host_wts: &[f32],
        pool: &Dsv41CpuPool,
    ) -> Result<(usize, Vec<f32>, Vec<f32>), String> {
        eval_dspark_iq2_xxs_layer_raw_and_r4(
            d, ff, n_exp, b, top_k, clamp, gate_all, up_all, down_all, host_cur, host_ids,
            host_wts, pool,
        )
    }

    pub fn can_reach_live_roi_from_step(
        expected_so_far: f32,
        next_surv: f32,
        step_idx: usize,
        max_k: usize,
        live_costs: &LiveVerifyCostTracker,
    ) -> bool {
        let lim = max_k.min(super::super::config::DSPARK_BLOCK_SIZE);
        if step_idx >= lim {
            return false;
        }
        let t1 = live_costs.cost_ms(1);
        for k in (step_idx + 1)..=lim {
            let opt_expected = expected_so_far + next_surv * ((k - step_idx) as f32);
            let v_ms = live_costs.cost_ms(k + 1);
            if (opt_expected / v_ms) * t1 >= 1.019 {
                return true;
            }
        }
        false
    }

    pub fn eval_iq2_xxs_dspark_r4_kernel_variants(
        raw: &[u8],
        nrows: usize,
        nb: usize,
        y_packed: &[BlockQ8K],
        m: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
        eval_dspark_iq2_xxs_kernel_variants(raw, nrows, nb, y_packed, m)
    }
}
