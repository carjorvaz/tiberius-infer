mod graphs;
mod layers;
mod moe;

use std::ffi::c_void;
use std::sync::atomic::{fence, Ordering};
use std::time::Instant;

use ti_format::gguf::GgmlType;

use crate::mtp::{argmax_and_top1_prob, MtpDraftResult};
use crate::runtime::async_step::{PureVramAsyncPipeline, PureVramAsyncState};
use crate::runtime::cuda_graphs::{
    DecodeGraphKey, PHASE_FLAG_DFLASH2_TAPS, PHASE_FULL_RESIDENT_CONTINUE_R0,
    PHASE_FULL_RESIDENT_CONTINUE_R1, PHASE_FULL_RESIDENT_SEED_ARGMAX_R0, PHASE_FULL_RESIDENT_STEP,
    PHASE_GDN_AND_ROUTE, PHASE_MTP_DRAFT, PHASE_OUTPUT_HEAD, PHASE_QSA_POST, PHASE_QSA_PRE,
    PHASE_WHOLE_TOKEN_DOORBELL,
};
use crate::runtime::plan::{assign_qsa_row_splits, qsa_effective_cells};
use crate::runtime::{
    hc_di_needs_q8, ty_to_embed_code, ty_uses_f32_act, BatchSegDesc, BatchStepDesc,
    CompactLogitsRow, MixerLayerDev, Qwen4Runtime, COMPACT_LOGITS_TOP_K, DECODE_BATCH_MAX,
    QSA_DECODE_MAX_SPLITS,
};
use crate::state::SPEC_SHADOW_MAX_M;

pub(super) enum LogitsOutput {
    Full(Vec<f32>),
    Compact(Vec<CompactLogitsRow>),
}

impl Qwen4Runtime {
    pub(crate) fn compute_final_logits(
        &mut self,
        res_hc: u64,
        m: usize,
    ) -> Result<Vec<f32>, String> {
        let vocab = self.vocab_size;
        let mf = self.scratch.mixed_f32.as_device_ptr();
        let mq = self.scratch.mixed_q8.as_device_ptr();
        let lp = self.scratch.logits.as_device_ptr();
        let can_graph = self.rt_cfg.use_cuda_graphs
            && m == 1
            && res_hc == self.scratch.res_hc.as_device_ptr();
        if can_graph {
            let key = DecodeGraphKey {
                slot_id: 0,
                layer: 0,
                phase: PHASE_OUTPUT_HEAD,
                batch_m: 1,
            };
            if let Some(exec) = self.graphs.get(&key) {
                exec.launch(&self.stream_compute)?;
                self.stats.graph_launches += 1;
            } else {
                self.stream_compute.begin_capture()?;
                let cap_res = (|| -> Result<(), String> {
                    self.launch_hc_head_mix(
                        res_hc,
                        self.output_hc_norm.as_device_ptr(),
                        &self.output_hc_down,
                        &self.output_hc_up,
                        mf,
                        mq,
                        1,
                        &self.stream_compute,
                    )?;
                    self.launch_gemv(&self.output_weight, mf, mq, lp, 1, &self.stream_compute)
                })();
                if let Err(e) = cap_res {
                    let _ = self.stream_compute.end_capture_instantiate();
                    return Err(e);
                }
                let exec = self.stream_compute.end_capture_instantiate()?;
                self.graphs
                    .insert_synced_and_launch(key, exec, &self.stream_compute)?;
                self.stats.graph_launches += 1;
            }
        } else {
            self.launch_hc_head_mix(
                res_hc,
                self.output_hc_norm.as_device_ptr(),
                &self.output_hc_down,
                &self.output_hc_up,
                mf,
                mq,
                m,
                &self.stream_compute,
            )?;
            self.launch_gemv(&self.output_weight, mf, mq, lp, m, &self.stream_compute)?;
        }

        self.last_logits_m = m;
        let n = m * vocab;
        {
            let h_sl = self.scratch.h_logits.as_mut_slice();
            // SAFETY: h_logits is page-aligned pinned memory holding >= DECODE_BATCH_MAX * vocab f32 elements.
            let dst = unsafe { core::slice::from_raw_parts_mut(h_sl.as_mut_ptr() as *mut f32, n) };
            self.scratch
                .logits
                .download_at_async(0, dst, &self.stream_compute)?;
        }
        self.stream_compute.synchronize()?;
        let h_sl = self.scratch.h_logits.as_slice();
        // SAFETY: h_logits holds n valid f32 logits after stream_compute synchronization.
        let src = unsafe { core::slice::from_raw_parts(h_sl.as_ptr() as *const f32, n) };
        Ok(src.to_vec())
    }

    pub(crate) fn compute_final_logits_compact(
        &mut self,
        res_hc: u64,
        m: usize,
        inv_temps: &[f32],
    ) -> Result<Vec<CompactLogitsRow>, String> {
        let mf = self.scratch.mixed_f32.as_device_ptr();
        let mq = self.scratch.mixed_q8.as_device_ptr();
        let lp = self.scratch.logits.as_device_ptr();
        self.launch_hc_head_mix(
            res_hc,
            self.output_hc_norm.as_device_ptr(),
            &self.output_hc_down,
            &self.output_hc_up,
            mf,
            mq,
            m,
            &self.stream_compute,
        )?;
        self.launch_gemv(&self.output_weight, mf, mq, lp, m, &self.stream_compute)?;
        let mut desc = BatchStepDesc::default();
        desc.n_rows = m as i32;
        let mut need_k = 1i32;
        for (i, &it) in inv_temps.iter().take(m).enumerate() {
            desc.inv_temps[i] = it;
            if it > 0.0 {
                need_k = COMPACT_LOGITS_TOP_K as i32;
            }
        }
        desc.top_k_req = need_k;
        // SAFETY: m_batch_desc is page-aligned mapped-pinned memory sized for BatchStepDesc.
        unsafe {
            core::ptr::write_volatile(
                self.doorbell.m_batch_desc.as_mut_ptr() as *mut BatchStepDesc,
                desc,
            );
        }
        fence(Ordering::SeqCst);
        self.launch_compact_logits_topk64_z(m, &self.stream_compute)?;
        self.stream_compute.synchronize()?;
        self.last_logits_m = m;
        Ok(self.read_compact_logits_wire(m))
    }

    fn run_trunk_layers_decode(
        &mut self,
        slot_ids: &[usize],
        positions: &[usize],
        same_slot_seq: bool,
        m: usize,
        use_layer_graphs: bool,
    ) -> Result<(), String> {
        let n_layer = self.layers.len();
        let res_hc = self.scratch.res_hc.as_device_ptr();
        let xn_f32 = self.scratch.xn_f32.as_device_ptr();
        let xn_q8 = self.scratch.xn_q8.as_device_ptr();
        let mixed_f32 = self.scratch.mixed_f32.as_device_ptr();
        let mixed_q8 = self.scratch.mixed_q8.as_device_ptr();
        let hc_inj = self.scratch.hc_inj.as_device_ptr();
        let block_out = self.scratch.block_out.as_device_ptr();
        let sid0 = slot_ids[0];

        for il in 0..n_layer {
            if let Some(ple) = &self.layers[il].ple {
                self.run_ple_layer(
                    ple,
                    slot_ids,
                    same_slot_seq,
                    res_hc,
                    m,
                    false,
                    &self.stream_compute,
                )?;
            }

            let attn_q8 = if hc_di_needs_q8(&self.layers[il].hc_attn_di) {
                xn_q8
            } else {
                0u64
            };
            let ffn_q8 = if hc_di_needs_q8(&self.layers[il].hc_ffn_di) {
                xn_q8
            } else {
                0u64
            };
            if use_layer_graphs && m == 1 && same_slot_seq {
                let is_gdn = matches!(&self.layers[il].mixer, MixerLayerDev::Gdn(_));
                let fuse_prev_combine = il > 0 && self.layers[il].ple.is_none();
                let tap_flag = if self.capture_dflash2_taps {
                    PHASE_FLAG_DFLASH2_TAPS
                } else {
                    0
                };
                if is_gdn {
                    let key = DecodeGraphKey {
                        slot_id: sid0,
                        layer: il,
                        phase: PHASE_GDN_AND_ROUTE | tap_flag,
                        batch_m: 1,
                    };
                    if let Some(exec) = self.graphs.get(&key) {
                        exec.launch(&self.stream_compute)?;
                        self.stats.graph_launches += 1;
                    } else {
                        self.stream_compute.begin_capture()?;
                        let cap_res = (|| -> Result<(), String> {
                            if fuse_prev_combine {
                                self.launch_hc_combine_grouped_rmsnorm(
                                    res_hc,
                                    block_out,
                                    hc_inj,
                                    self.layers[il].hc_attn_norm.as_device_ptr(),
                                    xn_f32,
                                    attn_q8,
                                    1,
                                    &self.stream_compute,
                                )?;
                                self.launch_hc_mean_tap_if_needed(
                                    il - 1,
                                    res_hc,
                                    1,
                                    &self.stream_compute,
                                )?;
                            } else {
                                self.launch_hc_grouped_rmsnorm(
                                    res_hc,
                                    self.layers[il].hc_attn_norm.as_device_ptr(),
                                    xn_f32,
                                    attn_q8,
                                    1,
                                    &self.stream_compute,
                                )?;
                            }
                            self.launch_hc_mix_after_norm(
                                &self.layers[il].hc_attn_di,
                                &self.layers[il].hc_attn_up,
                                xn_f32,
                                xn_q8,
                                mixed_f32,
                                mixed_q8,
                                hc_inj,
                                1,
                                false,
                                &self.stream_compute,
                            )?;
                            if let MixerLayerDev::Gdn(gdn) = &self.layers[il].mixer {
                                self.run_gdn_decode(
                                    gdn,
                                    &[sid0],
                                    true,
                                    mixed_f32,
                                    mixed_q8,
                                    block_out,
                                    1,
                                    &self.stream_compute,
                                )?;
                            }
                            self.launch_hc_combine_grouped_rmsnorm(
                                res_hc,
                                block_out,
                                hc_inj,
                                self.layers[il].hc_ffn_norm.as_device_ptr(),
                                xn_f32,
                                ffn_q8,
                                1,
                                &self.stream_compute,
                            )?;
                            self.launch_hc_mix_after_norm(
                                &self.layers[il].hc_ffn_di,
                                &self.layers[il].hc_ffn_up,
                                xn_f32,
                                xn_q8,
                                mixed_f32,
                                mixed_q8,
                                hc_inj,
                                1,
                                false,
                                &self.stream_compute,
                            )?;
                            self.launch_moe_route(
                                &self.layers[il],
                                mixed_f32,
                                mixed_q8,
                                1,
                                &self.stream_compute,
                            )
                        })();
                        if let Err(e) = cap_res {
                            let _ = self.stream_compute.end_capture_instantiate();
                            return Err(e);
                        }
                        let exec = self.stream_compute.end_capture_instantiate()?;
                        self.graphs
                            .insert_synced_and_launch(key, exec, &self.stream_compute)?;
                        self.stats.graph_launches += 1;
                    }
                } else {
                    let key_pre = DecodeGraphKey {
                        slot_id: sid0,
                        layer: il,
                        phase: PHASE_QSA_PRE | tap_flag,
                        batch_m: 1,
                    };
                    if let Some(exec) = self.graphs.get(&key_pre) {
                        exec.launch(&self.stream_compute)?;
                        self.stats.graph_launches += 1;
                    } else {
                        self.stream_compute.begin_capture()?;
                        let cap_res = (|| -> Result<(), String> {
                            if fuse_prev_combine {
                                self.launch_hc_combine_grouped_rmsnorm(
                                    res_hc,
                                    block_out,
                                    hc_inj,
                                    self.layers[il].hc_attn_norm.as_device_ptr(),
                                    xn_f32,
                                    attn_q8,
                                    1,
                                    &self.stream_compute,
                                )?;
                                self.launch_hc_mean_tap_if_needed(
                                    il - 1,
                                    res_hc,
                                    1,
                                    &self.stream_compute,
                                )?;
                            } else {
                                self.launch_hc_grouped_rmsnorm(
                                    res_hc,
                                    self.layers[il].hc_attn_norm.as_device_ptr(),
                                    xn_f32,
                                    attn_q8,
                                    1,
                                    &self.stream_compute,
                                )?;
                            }
                            self.launch_hc_mix_after_norm(
                                &self.layers[il].hc_attn_di,
                                &self.layers[il].hc_attn_up,
                                xn_f32,
                                xn_q8,
                                mixed_f32,
                                mixed_q8,
                                hc_inj,
                                1,
                                false,
                                &self.stream_compute,
                            )?;
                            if let MixerLayerDev::Qsa(qsa) = &self.layers[il].mixer {
                                self.launch_qsa_qkv_proj(
                                    qsa,
                                    mixed_f32,
                                    mixed_q8,
                                    1,
                                    &self.stream_compute,
                                )?;
                            }
                            Ok(())
                        })();
                        if let Err(e) = cap_res {
                            let _ = self.stream_compute.end_capture_instantiate();
                            return Err(e);
                        }
                        let exec = self.stream_compute.end_capture_instantiate()?;
                        self.graphs
                            .insert_synced_and_launch(key_pre, exec, &self.stream_compute)?;
                        self.stats.graph_launches += 1;
                    }

                    if let MixerLayerDev::Qsa(qsa) = &self.layers[il].mixer {
                        self.run_qsa_pos_attn(
                            qsa,
                            slot_ids,
                            positions,
                            true,
                            1,
                            &self.stream_compute,
                        )?;
                    }

                    let key_post = DecodeGraphKey {
                        slot_id: sid0,
                        layer: il,
                        phase: PHASE_QSA_POST,
                        batch_m: 1,
                    };
                    if let Some(exec) = self.graphs.get(&key_post) {
                        exec.launch(&self.stream_compute)?;
                        self.stats.graph_launches += 1;
                    } else {
                        self.stream_compute.begin_capture()?;
                        let cap_res = (|| -> Result<(), String> {
                            if let MixerLayerDev::Qsa(qsa) = &self.layers[il].mixer {
                                let attn_o = self.scratch.gdn_o.as_device_ptr();
                                let attn_o_q8 = self.scratch.gdn_o_q8.as_device_ptr();
                                self.launch_gemv(
                                    &qsa.attn_output,
                                    attn_o,
                                    attn_o_q8,
                                    block_out,
                                    1,
                                    &self.stream_compute,
                                )?;
                            }
                            self.launch_hc_combine_grouped_rmsnorm(
                                res_hc,
                                block_out,
                                hc_inj,
                                self.layers[il].hc_ffn_norm.as_device_ptr(),
                                xn_f32,
                                ffn_q8,
                                1,
                                &self.stream_compute,
                            )?;
                            self.launch_hc_mix_after_norm(
                                &self.layers[il].hc_ffn_di,
                                &self.layers[il].hc_ffn_up,
                                xn_f32,
                                xn_q8,
                                mixed_f32,
                                mixed_q8,
                                hc_inj,
                                1,
                                false,
                                &self.stream_compute,
                            )?;
                            self.launch_moe_route(
                                &self.layers[il],
                                mixed_f32,
                                mixed_q8,
                                1,
                                &self.stream_compute,
                            )
                        })();
                        if let Err(e) = cap_res {
                            let _ = self.stream_compute.end_capture_instantiate();
                            return Err(e);
                        }
                        let exec = self.stream_compute.end_capture_instantiate()?;
                        self.graphs
                            .insert_synced_and_launch(key_post, exec, &self.stream_compute)?;
                        self.stats.graph_launches += 1;
                    }
                }

                self.run_moe_hybrid_decode(
                    il,
                    mixed_f32,
                    mixed_q8,
                    block_out,
                    1,
                    false,
                    true,
                    true,
                    sid0,
                )?;

                if il + 1 == n_layer || self.layers[il + 1].ple.is_some() {
                    self.launch_hc_combine_inplace(
                        res_hc,
                        block_out,
                        hc_inj,
                        1,
                        &self.stream_compute,
                    )?;
                    self.launch_hc_mean_tap_if_needed(il, res_hc, 1, &self.stream_compute)?;
                }
                continue;
            }

            if il == 0 || self.layers[il].ple.is_some() {
                self.launch_hc_grouped_rmsnorm(
                    res_hc,
                    self.layers[il].hc_attn_norm.as_device_ptr(),
                    xn_f32,
                    attn_q8,
                    m,
                    &self.stream_compute,
                )?;
            }
            self.launch_hc_mix_after_norm(
                &self.layers[il].hc_attn_di,
                &self.layers[il].hc_attn_up,
                xn_f32,
                xn_q8,
                mixed_f32,
                mixed_q8,
                hc_inj,
                m,
                false,
                &self.stream_compute,
            )?;

            match &self.layers[il].mixer {
                MixerLayerDev::Gdn(gdn) => {
                    self.run_gdn_decode(
                        gdn,
                        slot_ids,
                        same_slot_seq,
                        mixed_f32,
                        mixed_q8,
                        block_out,
                        m,
                        &self.stream_compute,
                    )?;
                }
                MixerLayerDev::Qsa(qsa) => {
                    self.run_qsa_decode(
                        qsa,
                        slot_ids,
                        positions,
                        same_slot_seq,
                        mixed_f32,
                        mixed_q8,
                        block_out,
                        m,
                        &self.stream_compute,
                    )?;
                }
            }

            self.launch_hc_combine_grouped_rmsnorm(
                res_hc,
                block_out,
                hc_inj,
                self.layers[il].hc_ffn_norm.as_device_ptr(),
                xn_f32,
                ffn_q8,
                m,
                &self.stream_compute,
            )?;
            self.launch_hc_mix_after_norm(
                &self.layers[il].hc_ffn_di,
                &self.layers[il].hc_ffn_up,
                xn_f32,
                xn_q8,
                mixed_f32,
                mixed_q8,
                hc_inj,
                m,
                false,
                &self.stream_compute,
            )?;

            self.run_moe_hybrid_decode(
                il,
                mixed_f32,
                mixed_q8,
                block_out,
                m,
                false,
                false,
                false,
                sid0,
            )?;

            if il + 1 < n_layer && self.layers[il + 1].ple.is_none() {
                let next_attn_q8 = if hc_di_needs_q8(&self.layers[il + 1].hc_attn_di) {
                    xn_q8
                } else {
                    0u64
                };
                self.launch_hc_combine_grouped_rmsnorm(
                    res_hc,
                    block_out,
                    hc_inj,
                    self.layers[il + 1].hc_attn_norm.as_device_ptr(),
                    xn_f32,
                    next_attn_q8,
                    m,
                    &self.stream_compute,
                )?;
                self.launch_hc_mean_tap_if_needed(il, res_hc, m, &self.stream_compute)?;
            } else {
                self.launch_hc_combine_inplace(
                    res_hc,
                    block_out,
                    hc_inj,
                    m,
                    &self.stream_compute,
                )?;
                self.launch_hc_mean_tap_if_needed(il, res_hc, m, &self.stream_compute)?;
            }
        }

        if same_slot_seq && m > 1 && m <= SPEC_SHADOW_MAX_M {
            if let Some(sh) = self.spec_shadow_ref(sid0) {
                sh.res_hc_after.copy_from_dev_async(
                    0,
                    res_hc,
                    m * self.cfg.hc_dim() * 4,
                    &self.stream_compute,
                )?;
            }
        }
        if let Some(mtp_head) = &self.mtp_head {
            let last_off = ((m - 1) * self.cfg.hc_dim() * 4) as u64;
            mtp_head.h_flat_buf.copy_from_dev_async(
                0,
                res_hc + last_off,
                self.cfg.hc_dim() * 4,
                &self.stream_compute,
            )?;
        }
        Ok(())
    }


    fn forward_token_slot_inner(
        &mut self,
        slot_id: usize,
        tok: i32,
        compact_inv_temp: Option<f32>,
    ) -> Result<LogitsOutput, String> {
        self.ctx.set_current()?;
        self.flush_pure_vram_async_if_needed()?;
        self.release_held_prefill_macro_vmm()?;
        if let Some(df) = self.dflash2.as_ref() {
            if df.is_tap_inflight() {
                self.stream_compute.wait_event(&df.ev_tap_done)?;
            }
        }
        if slot_id >= self.slots.len() {
            return Err(format!(
                "forward_token_slot invalid slot {slot_id} >= {}",
                self.slots.len()
            ));
        }
        self.ensure_spec_committed(slot_id)?;
        if self.slots[slot_id].seq_len >= self.max_ctx {
            return Err(format!(
                "slot {slot_id} reached max_ctx {}",
                self.max_ctx
            ));
        }
        let pos = self.slots[slot_id].seq_len;
        let t0 = Instant::now();
        self.ensure_kv_mapped(slot_id, pos + 1)?;
        self.maybe_launch_deferred_prefill_promote()?;
        let published = self.vcache.begin_token()?;
        if published > 0 {
            self.cpu_moe
                .sync_warm_residency(|il, eid| self.vcache.peek(il, eid).is_some());
        }
        self.has_pending_promote = self.vcache.has_pending_promotes();
        let has_ple_prefetched = self.launch_ple_prefetch_seq(slot_id, &[tok])?;
        let res_hc = self.scratch.res_hc.as_device_ptr();

        let all_soa16 = self.vcache.layouts[..self.layers.len()]
            .iter()
            .all(|l| l.gu_soa16 && l.down_soa16);
        let gqa_ok = self.cfg.n_head / self.cfg.n_head_kv <= 16;

        let can_full_graph =
            self.rt_cfg.use_cuda_graphs && self.vcache.full_resident && all_soa16 && gqa_ok;
        let can_doorbell_graph = self.rt_cfg.doorbell_graph
            && self.rt_cfg.use_cuda_graphs
            && !self.vcache.full_resident
            && all_soa16
            && gqa_ok;

        let out = if can_full_graph || can_doorbell_graph {
            self.vcache.sync_device_tables(&self.stream_compute)?;
            if has_ple_prefetched {
                self.stream_compute.wait_event(&self.ev_engram_done)?;
            }
            {
                let step_ptr = self.doorbell.m_step.as_mut_ptr() as *mut i32;
                // SAFETY: m_step is 64-byte mapped-pinned host buffer aligned to page boundary.
                unsafe {
                    core::ptr::write_volatile(step_ptr, tok);
                    core::ptr::write_volatile(step_ptr.add(1), pos as i32);
                }
                fence(Ordering::SeqCst);
            }
            if let Some(inv_t) = compact_inv_temp {
                let mut desc = BatchStepDesc::default();
                desc.n_rows = 1;
                desc.inv_temps[0] = inv_t;
                desc.top_k_req = if inv_t <= 0.0 {
                    1
                } else {
                    COMPACT_LOGITS_TOP_K as i32
                };
                self.write_batch_step_desc(desc);
            }
            if can_doorbell_graph {
                self.reset_doorbell_flags();
            }

            let base_phase = if can_doorbell_graph {
                PHASE_WHOLE_TOKEN_DOORBELL
            } else {
                PHASE_FULL_RESIDENT_STEP
            };
            let phase = base_phase
                | if self.capture_dflash2_taps {
                    PHASE_FLAG_DFLASH2_TAPS
                } else {
                    0
                };
            let key = DecodeGraphKey {
                slot_id,
                layer: 0,
                phase,
                batch_m: 1,
            };
            if let Some(exec) = self.graphs.get(&key) {
                exec.launch(&self.stream_compute)?;
                self.stats.graph_launches += 1;
            } else {
                self.stream_compute.begin_capture()?;
                let cap_res = self.launch_whole_token_graph_body(
                    slot_id,
                    can_doorbell_graph,
                    &self.stream_compute,
                );
                if let Err(e) = cap_res {
                    let _ = self.stream_compute.end_capture_instantiate();
                    return Err(e);
                }
                let exec = self.stream_compute.end_capture_instantiate()?;
                self.graphs
                    .insert_synced_and_launch(key, exec, &self.stream_compute)?;
                self.stats.graph_launches += 1;
            }

            self.ev_compute_done.record(&self.stream_compute)?;
            if compact_inv_temp.is_some() {
                self.launch_compact_logits_topk64_z(1, &self.stream_compute)?;
            } else {
                let h_sl = self.scratch.h_logits.as_mut_slice();
                // SAFETY: h_logits is page-aligned pinned memory holding >= vocab_size f32 elements.
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(h_sl.as_mut_ptr() as *mut f32, self.vocab_size)
                };
                self.scratch
                    .logits
                    .download_at_async(0, dst, &self.stream_compute)?;
            }

            if can_doorbell_graph {
                self.run_doorbell_host_loop(1)?;
            }

            self.stream_compute.synchronize()?;
            self.last_logits_m = 1;
            if compact_inv_temp.is_some() {
                LogitsOutput::Compact(self.read_compact_logits_wire(1))
            } else {
                let h_sl = self.scratch.h_logits.as_slice();
                // SAFETY: h_logits holds vocab_size valid f32 logits after stream_compute synchronization.
                let src = unsafe {
                    core::slice::from_raw_parts(h_sl.as_ptr() as *const f32, self.vocab_size)
                };
                LogitsOutput::Full(src.to_vec())
            }
        } else {
            self.embed_tokens_to_hc4(&[tok], res_hc, &self.stream_compute)?;
            self.run_trunk_layers_decode(
                &[slot_id],
                &[pos],
                true,
                1,
                self.rt_cfg.use_cuda_graphs,
            )?;
            if let Some(inv_t) = compact_inv_temp {
                LogitsOutput::Compact(self.compute_final_logits_compact(res_hc, 1, &[inv_t])?)
            } else {
                LogitsOutput::Full(self.compute_final_logits(res_hc, 1)?)
            }
        };

        self.slots[slot_id].seq_len += 1;
        self.slots[slot_id].token_history.push(tok);
        if self.dflash2.is_some() {
            self.dflash2_ingest_taps_small(slot_id, pos, &[tok])?;
        }
        self.stats.decode_tokens += 1;
        self.stats.trunk_us += t0.elapsed().as_micros() as u64;
        Ok(out)
    }

    pub fn forward_token_slot(&mut self, slot_id: usize, tok: i32) -> Result<Vec<f32>, String> {
        match self.forward_token_slot_inner(slot_id, tok, None)? {
            LogitsOutput::Full(v) => Ok(v),
            LogitsOutput::Compact(_) => unreachable!(),
        }
    }

    pub fn forward_token_slot_compact(
        &mut self,
        slot_id: usize,
        tok: i32,
        inv_temp: f32,
    ) -> Result<CompactLogitsRow, String> {
        match self.forward_token_slot_inner(slot_id, tok, Some(inv_temp))? {
            LogitsOutput::Compact(mut v) => Ok(v.remove(0)),
            LogitsOutput::Full(_) => unreachable!(),
        }
    }

    fn forward_batch_slots_inner(
        &mut self,
        slot_ids: &[usize],
        tokens: &[i32],
        compact_inv_temps: Option<&[f32]>,
    ) -> Result<LogitsOutput, String> {
        self.ctx.set_current()?;
        self.flush_pure_vram_async_if_needed()?;
        self.release_held_prefill_macro_vmm()?;
        if let Some(df) = self.dflash2.as_ref() {
            if df.is_tap_inflight() {
                self.stream_compute.wait_event(&df.ev_tap_done)?;
            }
        }
        let m = tokens.len();
        if m == 0 || m != slot_ids.len() {
            return Err("forward_batch_slots requires non-empty equal slot_ids/tokens".to_string());
        }
        if let Some(its) = compact_inv_temps {
            if its.len() != m {
                return Err(format!(
                    "forward_batch_slots_compact inv_temps len {} != {m}",
                    its.len()
                ));
            }
        }
        if m == 1 {
            return self.forward_token_slot_inner(
                slot_ids[0],
                tokens[0],
                compact_inv_temps.map(|its| its[0]),
            );
        }
        if m > DECODE_BATCH_MAX {
            return Err(format!("forward_batch_slots m={m} > {DECODE_BATCH_MAX}"));
        }

        let mut seen_commit = [0usize; DECODE_BATCH_MAX];
        let mut seen_commit_len = 0usize;
        for &sid in slot_ids {
            if sid >= self.slots.len() {
                return Err(format!(
                    "forward_batch_slots invalid slot {sid} >= {}",
                    self.slots.len()
                ));
            }
            if !seen_commit[..seen_commit_len].contains(&sid) {
                seen_commit[seen_commit_len] = sid;
                seen_commit_len += 1;
                self.ensure_spec_committed(sid)?;
            }
        }

        let mut per_slot_cnt = [(0usize, 0usize); DECODE_BATCH_MAX];
        let mut n_unique_slots = 0usize;
        let mut positions = [0usize; DECODE_BATCH_MAX];
        for (t, &sid) in slot_ids.iter().enumerate() {
            let slot_idx = if let Some(pos) = per_slot_cnt[..n_unique_slots]
                .iter()
                .position(|&(s, _)| s == sid)
            {
                pos
            } else {
                let pos = n_unique_slots;
                per_slot_cnt[pos] = (sid, 0);
                n_unique_slots += 1;
                pos
            };
            let cnt = per_slot_cnt[slot_idx].1;
            let p = self.slots[sid].seq_len + cnt;
            if p >= self.max_ctx {
                return Err(format!("slot {sid} reached max_ctx {}", self.max_ctx));
            }
            positions[t] = p;
            per_slot_cnt[slot_idx].1 = cnt + 1;
        }
        per_slot_cnt[..n_unique_slots].sort_unstable_by_key(|&(sid, _)| sid);
        for &(sid, cnt) in &per_slot_cnt[..n_unique_slots] {
            let needed = self.slots[sid].seq_len + cnt;
            self.ensure_kv_mapped(sid, needed)?;
        }

        let mut desc = BatchStepDesc::default();
        desc.n_rows = m as i32;
        let mut contiguous_segs = true;
        let mut closed_slots = [0usize; DECODE_BATCH_MAX];
        let mut closed_slots_len = 0usize;
        let mut cur_seg: Option<usize> = None;
        let mut n_segs = 0usize;
        let mut need_k = 1i32;

        for t in 0..m {
            let sid = slot_ids[t];
            desc.tok_ids[t] = tokens[t];
            desc.row_pos[t] = positions[t] as i32;
            desc.row_slot[t] = sid as i32;
            if let Some(its) = compact_inv_temps {
                desc.inv_temps[t] = its[t];
                if its[t] > 0.0 {
                    need_k = COMPACT_LOGITS_TOP_K as i32;
                }
            }
            if let Some(si) = cur_seg.filter(|&si| desc.segs[si].slot_id as usize == sid) {
                desc.segs[si].row_len += 1;
                desc.row_seg[t] = si as i32;
            } else {
                if let Some(prev_si) = cur_seg {
                    closed_slots[closed_slots_len] = desc.segs[prev_si].slot_id as usize;
                    closed_slots_len += 1;
                }
                if closed_slots[..closed_slots_len].contains(&sid) {
                    contiguous_segs = false;
                }
                let si = n_segs;
                let seg_shadowed = self.spec_shadow_ref(sid).is_some_and(|sh| sh.valid);
                desc.segs[si] = BatchSegDesc {
                    slot_id: sid as i32,
                    row_off: t as i32,
                    row_len: 1,
                    start_pos: positions[t] as i32,
                    write_back: if seg_shadowed { 0 } else { 1 },
                    pad0: 0,
                    pad1: 0,
                    pad2: 0,
                };
                desc.row_seg[t] = si as i32;
                cur_seg = Some(si);
                n_segs += 1;
            }
        }
        desc.n_segs = n_segs as i32;
        desc.top_k_req = need_k;
        let mut eff_cells = [0usize; DECODE_BATCH_MAX];
        for t in 0..m {
            eff_cells[t] = qsa_effective_cells(positions[t]);
        }
        let (_, row_splits, row_offs, _) =
            assign_qsa_row_splits(&eff_cells[..m], QSA_DECODE_MAX_SPLITS);
        for t in 0..m {
            desc.row_qsa_splits[t] = row_splits[t] as i32;
            desc.row_qsa_split_off[t] = row_offs[t] as i32;
        }

        let t0 = Instant::now();
        self.maybe_launch_deferred_prefill_promote()?;
        let published = self.vcache.begin_token()?;
        if published > 0 {
            self.cpu_moe
                .sync_warm_residency(|il, eid| self.vcache.peek(il, eid).is_some());
        }
        self.has_pending_promote = self.vcache.has_pending_promotes();
        let has_ple_prefetched = self.launch_ple_prefetch_batch(slot_ids, tokens)?;
        let res_hc = self.scratch.res_hc.as_device_ptr();

        let all_soa16 = self.vcache.layouts[..self.layers.len()]
            .iter()
            .all(|l| l.gu_soa16 && l.down_soa16);
        let gqa_ok = self.cfg.n_head / self.cfg.n_head_kv <= 16;
        let mt_ok = m * self.cfg.n_expert_used <= 128;
        let can_batch_segs = contiguous_segs
            && !self.rt_cfg.qsa_kv_host
            && all_soa16
            && gqa_ok
            && mt_ok
            && (self.vcache.full_resident || self.rt_cfg.doorbell_graph);

        let out = if can_batch_segs {
            self.run_batch_segs_forward(
                desc,
                m,
                has_ple_prefetched,
                compact_inv_temps.is_some(),
            )?
        } else {
            self.embed_tokens_to_hc4(tokens, res_hc, &self.stream_compute)?;
            self.run_trunk_layers_decode(slot_ids, &positions[..m], false, m, false)?;
            if let Some(its) = compact_inv_temps {
                LogitsOutput::Compact(self.compute_final_logits_compact(res_hc, m, its)?)
            } else {
                LogitsOutput::Full(self.compute_final_logits(res_hc, m)?)
            }
        };

        for (&sid, &tok) in slot_ids.iter().zip(tokens.iter()) {
            self.slots[sid].seq_len += 1;
            self.slots[sid].token_history.push(tok);
        }
        let mut any_shadowed = false;
        for si in 0..n_segs {
            let seg = desc.segs[si];
            if seg.write_back == 0 {
                any_shadowed = true;
                let sid = seg.slot_id as usize;
                let cnt = seg.row_len as usize;
                if let Some(sh) = self.spec_shadow_mut(sid) {
                    if sh.valid {
                        sh.verified_m = cnt;
                        sh.recorded_replay = cnt <= SPEC_SHADOW_MAX_M;
                        sh.needs_commit = can_batch_segs;
                    }
                }
            }
        }
        if self.dflash2.is_some() {
            if !any_shadowed {
                self.dflash2_ingest_taps_batch(slot_ids, &positions[..m], tokens)?;
            } else {
                for si in 0..n_segs {
                    let seg = desc.segs[si];
                    let sid = seg.slot_id as usize;
                    let off = seg.row_off as usize;
                    let len = seg.row_len as usize;
                    let sp = seg.start_pos as usize;
                    if seg.write_back == 0 {
                        self.dflash2_record_pending_spec_at(
                            sid,
                            sp,
                            &tokens[off..off + len],
                            off,
                        );
                    } else {
                        self.dflash2_ingest_taps_small_at(
                            sid,
                            sp,
                            &tokens[off..off + len],
                            off,
                        )?;
                    }
                }
            }
        }
        self.stats.decode_tokens += m as u64;
        self.stats.trunk_us += t0.elapsed().as_micros() as u64;
        Ok(out)
    }

    pub fn forward_batch_slots(
        &mut self,
        slot_ids: &[usize],
        tokens: &[i32],
    ) -> Result<Vec<f32>, String> {
        match self.forward_batch_slots_inner(slot_ids, tokens, None)? {
            LogitsOutput::Full(v) => Ok(v),
            LogitsOutput::Compact(_) => unreachable!(),
        }
    }

    pub fn forward_batch_slots_compact(
        &mut self,
        slot_ids: &[usize],
        tokens: &[i32],
        inv_temps: &[f32],
    ) -> Result<Vec<CompactLogitsRow>, String> {
        match self.forward_batch_slots_inner(slot_ids, tokens, Some(inv_temps))? {
            LogitsOutput::Compact(v) => Ok(v),
            LogitsOutput::Full(_) => unreachable!(),
        }
    }

    fn forward_chunk_spec_for_slot_inner(
        &mut self,
        slot_id: usize,
        tokens: &[i32],
        compact_inv_temp: Option<f32>,
    ) -> Result<LogitsOutput, String> {
        self.ctx.set_current()?;
        self.flush_pure_vram_async_if_needed()?;
        self.release_held_prefill_macro_vmm()?;
        if let Some(df) = self.dflash2.as_ref() {
            if df.is_tap_inflight() {
                self.stream_compute.wait_event(&df.ev_tap_done)?;
            }
        }
        if slot_id >= self.slots.len() {
            return Err(format!(
                "forward_chunk_spec_for_slot invalid slot {slot_id} >= {}",
                self.slots.len()
            ));
        }
        let m = tokens.len();
        if m == 0 {
            return Ok(if compact_inv_temp.is_some() {
                LogitsOutput::Compact(Vec::new())
            } else {
                LogitsOutput::Full(Vec::new())
            });
        }
        self.ensure_spec_committed(slot_id)?;
        let has_active_shadow = self.spec_shadow_ref(slot_id).is_some_and(|sh| sh.valid);
        if m == 1 && !has_active_shadow {
            return self.forward_token_slot_inner(slot_id, tokens[0], compact_inv_temp);
        }
        if m > DECODE_BATCH_MAX {
            return Err(format!(
                "forward_chunk_spec_for_slot m={m} exceeds max spec {DECODE_BATCH_MAX}"
            ));
        }
        let start_pos = self.slots[slot_id].seq_len;
        if start_pos + m > self.max_ctx {
            return Err(format!(
                "slot {slot_id} spec chunk {start_pos}+{m} > max_ctx {}",
                self.max_ctx
            ));
        }
        self.ensure_kv_mapped(slot_id, start_pos + m)?;
        let t0 = Instant::now();
        self.maybe_launch_deferred_prefill_promote()?;
        let published = self.vcache.begin_token()?;
        if published > 0 {
            self.cpu_moe
                .sync_warm_residency(|il, eid| self.vcache.peek(il, eid).is_some());
        }
        self.has_pending_promote = self.vcache.has_pending_promotes();
        let has_ple_prefetched = self.launch_ple_prefetch_seq(slot_id, tokens)?;
        let res_hc = self.scratch.res_hc.as_device_ptr();

        let all_soa16 = self.vcache.layouts[..self.layers.len()]
            .iter()
            .all(|l| l.gu_soa16 && l.down_soa16);
        let gqa_ok = self.cfg.n_head / self.cfg.n_head_kv <= 16;
        let mt_ok = m * self.cfg.n_expert_used <= 128;
        let can_batch_segs = !self.rt_cfg.qsa_kv_host
            && all_soa16
            && gqa_ok
            && mt_ok
            && (self.vcache.full_resident || self.rt_cfg.doorbell_graph);

        let inv_t = compact_inv_temp.unwrap_or(0.0);
        let mut desc = BatchStepDesc::default();
        desc.n_rows = m as i32;
        desc.n_segs = 1;
        desc.top_k_req = if compact_inv_temp.is_some() && inv_t > 0.0 {
            COMPACT_LOGITS_TOP_K as i32
        } else {
            1
        };
        desc.segs[0] = BatchSegDesc {
            slot_id: slot_id as i32,
            row_off: 0,
            row_len: m as i32,
            start_pos: start_pos as i32,
            write_back: if has_active_shadow { 0 } else { 1 },
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        let mut eff_cells = [0usize; DECODE_BATCH_MAX];
        for i in 0..m {
            desc.tok_ids[i] = tokens[i];
            desc.row_pos[i] = (start_pos + i) as i32;
            desc.row_slot[i] = slot_id as i32;
            desc.row_seg[i] = 0;
            desc.inv_temps[i] = inv_t;
            eff_cells[i] = qsa_effective_cells(start_pos + i);
        }
        let (_, row_splits, row_offs, _) =
            assign_qsa_row_splits(&eff_cells[..m], QSA_DECODE_MAX_SPLITS);
        for i in 0..m {
            desc.row_qsa_splits[i] = row_splits[i] as i32;
            desc.row_qsa_split_off[i] = row_offs[i] as i32;
        }

        let used_non_mutating = can_batch_segs && has_active_shadow;
        let out = if can_batch_segs {
            self.run_batch_segs_forward(
                desc,
                m,
                has_ple_prefetched,
                compact_inv_temp.is_some(),
            )?
        } else {
            let mut positions = [0usize; DECODE_BATCH_MAX];
            for i in 0..m {
                positions[i] = start_pos + i;
            }
            self.embed_tokens_to_hc4(tokens, res_hc, &self.stream_compute)?;
            self.run_trunk_layers_decode(&[slot_id], &positions[..m], true, m, false)?;
            if let Some(it) = compact_inv_temp {
                let its = [it; DECODE_BATCH_MAX];
                LogitsOutput::Compact(self.compute_final_logits_compact(res_hc, m, &its[..m])?)
            } else {
                LogitsOutput::Full(self.compute_final_logits(res_hc, m)?)
            }
        };

        self.slots[slot_id].seq_len += m;
        self.slots[slot_id].token_history.extend_from_slice(tokens);
        if let Some(sh) = self.spec_shadow_mut(slot_id) {
            if sh.valid {
                sh.verified_m = m;
                sh.recorded_replay = m <= SPEC_SHADOW_MAX_M;
                sh.needs_commit = used_non_mutating;
            }
        }
        if self.dflash2.is_some() {
            self.dflash2_record_pending_spec(slot_id, start_pos, tokens);
        }
        self.stats.decode_tokens += m as u64;
        self.stats.trunk_us += t0.elapsed().as_micros() as u64;
        Ok(out)
    }

    pub fn forward_chunk_spec_for_slot(
        &mut self,
        slot_id: usize,
        tokens: &[i32],
    ) -> Result<Vec<f32>, String> {
        match self.forward_chunk_spec_for_slot_inner(slot_id, tokens, None)? {
            LogitsOutput::Full(v) => Ok(v),
            LogitsOutput::Compact(_) => unreachable!(),
        }
    }

    pub fn forward_chunk_spec_for_slot_compact(
        &mut self,
        slot_id: usize,
        tokens: &[i32],
        inv_temp: f32,
    ) -> Result<Vec<CompactLogitsRow>, String> {
        match self.forward_chunk_spec_for_slot_inner(slot_id, tokens, Some(inv_temp))? {
            LogitsOutput::Compact(v) => Ok(v),
            LogitsOutput::Full(_) => unreachable!(),
        }
    }

    pub fn mtp_draft_k(
        &mut self,
        slot_id: usize,
        seed_token: i32,
        k_steps: usize,
    ) -> Result<MtpDraftResult, String> {
        self.ctx.set_current()?;
        self.flush_pure_vram_async_if_needed()?;
        if !self.cfg.has_mtp() || self.mtp_head.is_none() || self.mtp_block.is_none() || k_steps == 0 {
            return Ok(MtpDraftResult::default());
        }
        self.ensure_spec_committed(slot_id)?;
        self.ensure_kv_mapped(slot_id, self.slots[slot_id].seq_len + k_steps)?;
        let t0 = Instant::now();
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let hc_dim = self.cfg.hc_dim();
        let Some(mtp_h) = self.mtp_head.as_ref() else {
            return Ok(MtpDraftResult::default());
        };
        let mtp_layer_idx = mtp_h.layer;
        let h_flat_dptr = mtp_h.h_flat_buf.as_device_ptr();
        let ty_code = ty_to_embed_code(self.token_embd.ty)
            .ok_or_else(|| format!("unsupported token_embd quant {:?}", self.token_embd.ty))?;

        let mut draft_tokens = Vec::with_capacity(k_steps);
        let mut draft_probs = Vec::with_capacity(k_steps);
        let mut cur_tok = seed_token;
        let mut mtp_pos = self.slots[slot_id].seq_len.saturating_sub(1);

        let h_cur_ptr = self.scratch.res_hc.as_device_ptr();
        self.scratch.res_hc.copy_from_dev_async(
            0,
            h_flat_dptr,
            hc_dim * 4,
            &self.stream_compute,
        )?;

        let mtp_lay = self.vcache.layouts[mtp_layer_idx];
        let gqa_ok = self.cfg.n_head / self.cfg.n_head_kv <= 16;
        let can_mtp_graph = self.rt_cfg.use_cuda_graphs
            && self.vcache.full_resident
            && mtp_lay.gu_soa16
            && mtp_lay.down_soa16
            && gqa_ok;

        if can_mtp_graph {
            self.vcache.sync_device_tables(&self.stream_compute)?;
            let key = DecodeGraphKey {
                slot_id,
                layer: 0,
                phase: PHASE_MTP_DRAFT,
                batch_m: 1,
            };
            for _ in 0..k_steps {
                if mtp_pos >= self.max_ctx {
                    break;
                }
                {
                    let step_ptr = self.doorbell.m_step.as_mut_ptr() as *mut i32;
                    // SAFETY: m_step is 64-byte mapped-pinned host buffer aligned to page boundary.
                    unsafe {
                        core::ptr::write_volatile(step_ptr, cur_tok);
                        core::ptr::write_volatile(step_ptr.add(1), mtp_pos as i32);
                    }
                    fence(Ordering::SeqCst);
                }
                if let Some(exec) = self.graphs.get(&key) {
                    exec.launch(&self.stream_compute)?;
                    self.stats.graph_launches += 1;
                } else {
                    self.stream_compute.begin_capture()?;
                    let cap_res = self.launch_mtp_draft_graph_body(slot_id, &self.stream_compute);
                    if let Err(e) = cap_res {
                        let _ = self.stream_compute.end_capture_instantiate();
                        return Err(e);
                    }
                    let exec = self.stream_compute.end_capture_instantiate()?;
                    self.graphs
                        .insert_synced_and_launch(key, exec, &self.stream_compute)?;
                    self.stats.graph_launches += 1;
                }
                self.stream_compute.synchronize()?;
                let (next_tok, prob) = {
                    let step_ptr = self.doorbell.m_step.as_ptr() as *const i32;
                    // SAFETY: GPU k_argmax_top1_prob_s2 wrote m_step[14..16] before stream sync.
                    unsafe {
                        let tok = core::ptr::read_volatile(step_ptr.add(14));
                        let p_bits = core::ptr::read_volatile(step_ptr.add(15)) as u32;
                        (tok, f32::from_bits(p_bits))
                    }
                };
                draft_tokens.push(next_tok);
                draft_probs.push(prob);
                cur_tok = next_tok;
                mtp_pos += 1;
            }
            let elapsed_us = t0.elapsed().as_micros() as u64;
            self.stats.mtp_us += elapsed_us;
            self.stats.mtp_drafted += draft_tokens.len() as u64;
            return Ok(MtpDraftResult {
                draft_tokens,
                draft_probs,
                elapsed_us,
            });
        }

        for _ in 0..k_steps {
            if mtp_pos >= self.max_ctx {
                break;
            }
            let (enorm_p, hnorm_p, eh_p, eh_q8_p, eh_w_p, eh_w_ty, eh_w_soa, mtp_res_p, mtp_emb_p, head_norm_p, head_dn_p, head_dn_ty, head_dn_soa, head_up_p, head_up_ty, head_up_soa) = {
                let mh = self
                    .mtp_head
                    .as_ref()
                    .ok_or_else(|| "mtp_draft_k missing mtp_head".to_string())?;
                (
                    mh.enorm.as_device_ptr(),
                    mh.hnorm.as_device_ptr(),
                    mh.eh_buf.as_device_ptr(),
                    mh.eh_q8_buf.as_device_ptr(),
                    mh.eh_proj_buf.as_device_ptr(),
                    mh.eh_proj_ty,
                    mh.eh_proj_soa,
                    mh.mtp_res_hc.as_device_ptr(),
                    mh.mtp_tok_emb.as_device_ptr(),
                    mh.hc_head_norm.as_device_ptr(),
                    mh.hc_head_down_buf.as_device_ptr(),
                    mh.hc_head_down_ty,
                    mh.hc_head_down_soa,
                    mh.hc_head_up_buf.as_device_ptr(),
                    mh.hc_head_up_ty,
                    mh.hc_head_up_soa,
                )
            };

            self.scratch
                .tok_ids
                .upload_async(&[cur_tok], &self.stream_compute)?;
            {
                let mut tbl = self.token_embd.dptr();
                let mut ids = self.scratch.tok_ids.as_device_ptr();
                let mut out = mtp_emb_p;
                let mut mi = 1i32;
                let mut di = d as i32;
                let mut tc = ty_code;
                let mut p = [
                    &mut tbl as *mut u64 as *mut c_void,
                    &mut ids as *mut u64 as *mut c_void,
                    &mut out as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                    &mut tc as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_embed_gather_rows_f32(W, tok_ids, out, M, D, ggml_ty) ABI.
                unsafe {
                    self.k.embed_gather_rows_f32.launch(
                        (((d + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream_compute,
                        &mut p,
                    )?;
                }
            }
            {
                let mut hf = h_cur_ptr;
                let mut te = mtp_emb_p;
                let mut wh = hnorm_p;
                let mut we = enorm_p;
                let mut eo = eh_p;
                let mut di = d as i32;
                let mut hci = hc as i32;
                let mut eps = self.cfg.rms_eps;
                let mut p = [
                    &mut hf as *mut u64 as *mut c_void,
                    &mut te as *mut u64 as *mut c_void,
                    &mut wh as *mut u64 as *mut c_void,
                    &mut we as *mut u64 as *mut c_void,
                    &mut eo as *mut u64 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                    &mut hci as *mut i32 as *mut c_void,
                    &mut eps as *mut f32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_mtp_prep_eh ABI.
                unsafe {
                    self.k.mtp_prep_eh.launch(
                        (2, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream_compute,
                        &mut p,
                    )?;
                }
            }
            if !ty_uses_f32_act(eh_w_ty) {
                self.launch_quantize_q8_1(eh_p, eh_q8_p, hc, 2 * d, &self.stream_compute)?;
            }
            self.launch_gemv_raw(
                eh_w_p,
                eh_w_ty,
                eh_w_soa,
                eh_p,
                eh_q8_p,
                mtp_res_p,
                hc,
                d,
                2 * d,
                &self.stream_compute,
            )?;

            let xn_f32 = self.scratch.xn_f32.as_device_ptr();
            let xn_q8 = self.scratch.xn_q8.as_device_ptr();
            let mixed_f32 = self.scratch.mixed_f32.as_device_ptr();
            let mixed_q8 = self.scratch.mixed_q8.as_device_ptr();
            let hc_inj = self.scratch.hc_inj.as_device_ptr();
            let block_out = self.scratch.block_out.as_device_ptr();

            {
                let blk = self
                    .mtp_block
                    .as_ref()
                    .ok_or_else(|| "mtp_draft_k missing mtp_block".to_string())?;
                self.launch_hc_grouped_rmsnorm(
                    mtp_res_p,
                    blk.hc_attn_norm.as_device_ptr(),
                    xn_f32,
                    xn_q8,
                    1,
                    &self.stream_compute,
                )?;
                self.launch_hc_mix_after_norm(
                    &blk.hc_attn_di,
                    &blk.hc_attn_up,
                    xn_f32,
                    xn_q8,
                    mixed_f32,
                    mixed_q8,
                    hc_inj,
                    1,
                    false,
                    &self.stream_compute,
                )?;
                match &blk.mixer {
                    MixerLayerDev::Qsa(qsa) => {
                        self.run_qsa_decode(
                            qsa,
                            &[slot_id],
                            &[mtp_pos],
                            true,
                            mixed_f32,
                            mixed_q8,
                            block_out,
                            1,
                            &self.stream_compute,
                        )?;
                    }
                    MixerLayerDev::Gdn(gdn) => {
                        self.run_gdn_decode(
                            gdn,
                            &[slot_id],
                            true,
                            mixed_f32,
                            mixed_q8,
                            block_out,
                            1,
                            &self.stream_compute,
                        )?;
                    }
                }
                self.launch_hc_combine_grouped_rmsnorm(
                    mtp_res_p,
                    block_out,
                    hc_inj,
                    blk.hc_ffn_norm.as_device_ptr(),
                    xn_f32,
                    xn_q8,
                    1,
                    &self.stream_compute,
                )?;
                self.launch_hc_mix_after_norm(
                    &blk.hc_ffn_di,
                    &blk.hc_ffn_up,
                    xn_f32,
                    xn_q8,
                    mixed_f32,
                    mixed_q8,
                    hc_inj,
                    1,
                    false,
                    &self.stream_compute,
                )?;
            }

            let _ = self.vcache.begin_token()?;
            self.has_pending_promote = self.vcache.has_pending_promotes();
            self.run_moe_hybrid_decode(
                mtp_layer_idx,
                mixed_f32,
                mixed_q8,
                block_out,
                1,
                true,
                false,
                false,
                slot_id,
            )?;
            self.launch_hc_combine_inplace(mtp_res_p, block_out, hc_inj, 1, &self.stream_compute)?;

            self.scratch.res_hc.copy_from_dev_async(
                0,
                mtp_res_p,
                hc_dim * 4,
                &self.stream_compute,
            )?;

            self.launch_hc_grouped_rmsnorm(
                mtp_res_p,
                head_norm_p,
                xn_f32,
                xn_q8,
                1,
                &self.stream_compute,
            )?;
            let raw_lo = self.scratch.hc_lo_inj.as_device_ptr();
            let lo_f32 = self.scratch.hc_lo_f32.as_device_ptr();
            let lo_q8 = self.scratch.hc_lo_q8.as_device_ptr();
            let hc_lr = self.cfg.hc_low_rank;
            self.launch_gemv_raw(
                head_dn_p,
                head_dn_ty,
                head_dn_soa,
                xn_f32,
                xn_q8,
                raw_lo,
                1,
                hc_lr,
                hc_dim,
                &self.stream_compute,
            )?;
            {
                let mut rp = raw_lo;
                let mut lp = lo_f32;
                let mut zp = 0u64;
                let mut mi = 1i32;
                let mut lri = hc_lr as i32;
                let mut hci = hc as i32;
                let mut fstride = hc_lr as i32;
                let mut p = [
                    &mut rp as *mut u64 as *mut c_void,
                    &mut lp as *mut u64 as *mut c_void,
                    &mut zp as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut lri as *mut i32 as *mut c_void,
                    &mut hci as *mut i32 as *mut c_void,
                    &mut fstride as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_hc_silu_scale_split ABI.
                unsafe {
                    self.k.hc_silu_scale_split.launch(
                        (((hc_lr + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream_compute,
                        &mut p,
                    )?;
                }
            }
            if hc_lr <= 512
                && head_up_ty == GgmlType::Q8_0
                && head_up_soa
                && (hc_lr & 31) == 0
            {
                let nb32 = (d / 32) as u32;
                let mut wp = head_up_p;
                let mut lp = lo_f32;
                let mut xnp = xn_f32;
                let mut mf = mixed_f32;
                let mut mq = mixed_q8;
                let mut di = d as i32;
                let mut hci = hc as i32;
                let mut lri = hc_lr as i32;
                let mut p = [
                    &mut wp as *mut u64 as *mut c_void,
                    &mut lp as *mut u64 as *mut c_void,
                    &mut xnp as *mut u64 as *mut c_void,
                    &mut mf as *mut u64 as *mut c_void,
                    &mut mq as *mut u64 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                    &mut hci as *mut i32 as *mut c_void,
                    &mut lri as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_hc_up_mix_q8_0_q8_1_m1 ABI.
                unsafe {
                    self.k.hc_up_mix_q8_0_q8_1_m1.launch(
                        (nb32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream_compute,
                        &mut p,
                    )?;
                }
            } else {
                if !ty_uses_f32_act(head_up_ty) {
                    self.launch_quantize_q8_1(lo_f32, lo_q8, 1, hc_lr, &self.stream_compute)?;
                }
                let gate_p = self.scratch.hc_gate.as_device_ptr();
                self.launch_gemv_raw(
                    head_up_p,
                    head_up_ty,
                    head_up_soa,
                    lo_f32,
                    lo_q8,
                    gate_p,
                    1,
                    hc_dim,
                    hc_lr,
                    &self.stream_compute,
                )?;
                let mut xnp = xn_f32;
                let mut gp = gate_p;
                let mut mf = mixed_f32;
                let mut mq = mixed_q8;
                let mut mi = 1i32;
                let mut di = d as i32;
                let mut hci = hc as i32;
                let mut p = [
                    &mut xnp as *mut u64 as *mut c_void,
                    &mut gp as *mut u64 as *mut c_void,
                    &mut mf as *mut u64 as *mut c_void,
                    &mut mq as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                    &mut hci as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_hc_mix_q8_1 ABI.
                unsafe {
                    self.k.hc_mix_q8_1.launch(
                        (((d / 32 + 3) / 4) as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream_compute,
                        &mut p,
                    )?;
                }
            }
            let lp = self.scratch.logits.as_device_ptr();
            self.launch_gemv(
                &self.output_weight,
                mixed_f32,
                mixed_q8,
                lp,
                1,
                &self.stream_compute,
            )?;
            {
                let h_sl = self.scratch.h_logits.as_mut_slice();
                // SAFETY: h_logits is page-aligned pinned memory holding >= vocab_size f32 elements.
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(h_sl.as_mut_ptr() as *mut f32, self.vocab_size)
                };
                self.scratch
                    .logits
                    .download_at_async(0, dst, &self.stream_compute)?;
            }
            self.stream_compute.synchronize()?;
            let h_sl = self.scratch.h_logits.as_slice();
            // SAFETY: h_logits holds vocab_size valid f32 logits after stream_compute synchronization.
            let logits = unsafe {
                core::slice::from_raw_parts(h_sl.as_ptr() as *const f32, self.vocab_size)
            };
            let (next_tok, prob) = argmax_and_top1_prob(logits);
            draft_tokens.push(next_tok);
            draft_probs.push(prob);
            cur_tok = next_tok;
            mtp_pos += 1;
        }

        let elapsed_us = t0.elapsed().as_micros() as u64;
        self.stats.mtp_us += elapsed_us;
        self.stats.mtp_drafted += draft_tokens.len() as u64;
        Ok(MtpDraftResult {
            draft_tokens,
            draft_probs,
            elapsed_us,
        })
    }

    pub fn can_pure_vram_async_chain(&self, slot_id: usize) -> bool {
        if slot_id >= self.slots.len() {
            return false;
        }
        let all_soa16 = self.vcache.layouts[..self.layers.len()]
            .iter()
            .all(|l| l.gu_soa16 && l.down_soa16);
        let gqa_ok = self.cfg.n_head / self.cfg.n_head_kv <= 16;
        self.rt_cfg.use_cuda_graphs
            && self.vcache.full_resident
            && all_soa16
            && gqa_ok
            && self.ple_table.is_none()
            && !self.layers.iter().any(|l| l.ple.is_some())
            && self.dflash2.is_none()
            && !self.capture_dflash2_taps
    }

    #[inline]
    pub fn pure_vram_async_state(&self) -> PureVramAsyncState {
        self.async_step.state()
    }

    fn read_async_argmax_ring(&self, ring_slot: usize) -> (i32, f32) {
        let byte_off = PureVramAsyncPipeline::output_offset_bytes(ring_slot) as usize;
        // SAFETY: m_step is 256-byte page-aligned mapped-pinned memory and byte_off + 8 <= 256; caller synchronized ev_async_done[ring_slot].
        unsafe {
            let p = self.doorbell.m_step.as_ptr().add(byte_off) as *const i32;
            let tok = core::ptr::read_volatile(p);
            let prob_bits = core::ptr::read_volatile(p.add(1)) as u32;
            (tok, f32::from_bits(prob_bits))
        }
    }

    fn abort_pure_vram_async_on_err(&mut self) {
        let _ = self.stream_compute.synchronize();
        let _ = self.doorbell.seed_copy_slot.wait_copy_done();
        self.async_step.abort_to_idle();
    }

    pub fn flush_pure_vram_async_if_needed(&mut self) -> Result<(), String> {
        if self.async_step.is_in_flight() {
            let _ = self.pure_vram_async_finish()?;
        }
        Ok(())
    }

    pub fn pure_vram_async_begin(&mut self, slot_id: usize, tok: i32) -> Result<(), String> {
        self.ctx.set_current()?;
        if !self.can_pure_vram_async_chain(slot_id) {
            return Err(format!(
                "pure_vram_async_begin unsupported for slot {slot_id} (requires full-resident CUDA graphs without PLE/DFlash2)"
            ));
        }
        self.release_held_prefill_macro_vmm()?;
        self.ensure_spec_committed(slot_id)?;
        let pos = self.slots[slot_id].seq_len;
        let step = self
            .async_step
            .plan_begin_seed(slot_id, tok, pos, self.max_ctx)?;
        self.ensure_kv_mapped(slot_id, pos + 1)?;
        self.maybe_launch_deferred_prefill_promote()?;
        let published = self.vcache.begin_token()?;
        if published > 0 {
            self.cpu_moe
                .sync_warm_residency(|il, eid| self.vcache.peek(il, eid).is_some());
        }
        self.has_pending_promote = self.vcache.has_pending_promotes();
        self.vcache.sync_device_tables(&self.stream_compute)?;

        let seed_ptr = {
            let buf = self.doorbell.seed_copy_slot.wait_and_buffer_mut()?;
            // SAFETY: seed_copy_slot is 64-byte mapped-pinned memory synchronized via wait_copy_done.
            unsafe {
                let ptr = buf.as_mut_ptr() as *mut i32;
                core::ptr::write_volatile(ptr, tok);
                core::ptr::write_volatile(ptr.add(1), pos as i32);
            }
            fence(Ordering::SeqCst);
            buf.as_device_ptr()
        };

        let out_off = PureVramAsyncPipeline::output_offset_bytes(step.ring_slot);
        let key = DecodeGraphKey {
            slot_id,
            layer: 0,
            phase: PHASE_FULL_RESIDENT_SEED_ARGMAX_R0,
            batch_m: 1,
        };
        let launch_res = (|| -> Result<(), String> {
            self.launch_seed_copy_to_step(seed_ptr, &self.stream_compute)?;
            self.doorbell
                .seed_copy_slot
                .mark_copy_done(&self.stream_compute)?;
            if let Some(exec) = self.graphs.get(&key) {
                exec.launch(&self.stream_compute)?;
                self.stats.graph_launches += 1;
            } else {
                self.stream_compute.begin_capture()?;
                let cap_res = self.launch_pure_vram_seed_argmax_graph_body(
                    slot_id,
                    out_off,
                    &self.stream_compute,
                );
                if let Err(e) = cap_res {
                    let _ = self.stream_compute.end_capture_instantiate();
                    return Err(e);
                }
                let exec = self.stream_compute.end_capture_instantiate()?;
                self.graphs
                    .insert_synced_and_launch(key, exec, &self.stream_compute)?;
                self.stats.graph_launches += 1;
            }
            self.ev_async_done[step.ring_slot].record(&self.stream_compute)
        })();
        if let Err(e) = launch_res {
            self.abort_pure_vram_async_on_err();
            return Err(e);
        }
        self.async_step.commit_begin_seed(step)?;
        self.last_logits_m = 1;
        Ok(())
    }

    pub fn pure_vram_async_continue(&mut self, slot_id: usize) -> Result<(i32, f32), String> {
        self.ctx.set_current()?;
        if !self.can_pure_vram_async_chain(slot_id) {
            self.abort_pure_vram_async_on_err();
            return Err(format!(
                "pure_vram_async_continue unsupported for slot {slot_id}"
            ));
        }
        let (prev, next) = self.async_step.plan_continue(slot_id, self.max_ctx)?;
        self.ensure_kv_mapped(slot_id, next.pos + 1)?;
        let prev_off = PureVramAsyncPipeline::output_offset_bytes(prev.ring_slot);
        let next_off = PureVramAsyncPipeline::output_offset_bytes(next.ring_slot);
        let phase = if next.ring_slot == 0 {
            PHASE_FULL_RESIDENT_CONTINUE_R0
        } else {
            PHASE_FULL_RESIDENT_CONTINUE_R1
        };
        let key = DecodeGraphKey {
            slot_id,
            layer: 0,
            phase,
            batch_m: 1,
        };
        let launch_res = (|| -> Result<(), String> {
            if let Some(exec) = self.graphs.get(&key) {
                exec.launch(&self.stream_compute)?;
                self.stats.graph_launches += 1;
            } else {
                self.stream_compute.begin_capture()?;
                let cap_res = self.launch_pure_vram_continue_argmax_graph_body(
                    slot_id,
                    prev_off,
                    next_off,
                    &self.stream_compute,
                );
                if let Err(e) = cap_res {
                    let _ = self.stream_compute.end_capture_instantiate();
                    return Err(e);
                }
                let exec = self.stream_compute.end_capture_instantiate()?;
                self.graphs
                    .insert_synced_and_launch(key, exec, &self.stream_compute)?;
                self.stats.graph_launches += 1;
            }
            self.ev_async_done[next.ring_slot].record(&self.stream_compute)?;
            self.ev_async_done[prev.ring_slot].synchronize()
        })();
        if let Err(e) = launch_res {
            self.abort_pure_vram_async_on_err();
            return Err(e);
        }
        let (prev_out_tok, prev_out_prob) = self.read_async_argmax_ring(prev.ring_slot);
        let committed_prev = self.async_step.commit_continue(next, prev_out_tok)?;
        if let Some(in_tok) = committed_prev.input_tok {
            self.slots[slot_id].seq_len += 1;
            self.slots[slot_id].token_history.push(in_tok);
        }
        self.stats.decode_tokens += 1;
        self.last_logits_m = 1;
        Ok((prev_out_tok, prev_out_prob))
    }

    pub fn pure_vram_async_finish(&mut self) -> Result<Option<(usize, i32, f32)>, String> {
        self.ctx.set_current()?;
        let Some(prev) = self.async_step.in_flight() else {
            return Ok(None);
        };
        if let Err(e) = self.ev_async_done[prev.ring_slot].synchronize() {
            self.abort_pure_vram_async_on_err();
            return Err(e);
        }
        let (out_tok, out_prob) = self.read_async_argmax_ring(prev.ring_slot);
        let committed = self.async_step.complete_finish()?;
        if let Some(in_tok) = committed.input_tok {
            self.slots[committed.slot_id].seq_len += 1;
            self.slots[committed.slot_id].token_history.push(in_tok);
        }
        self.stats.decode_tokens += 1;
        self.last_logits_m = 1;
        Ok(Some((committed.slot_id, out_tok, out_prob)))
    }

    pub fn decode_greedy_pure_vram_chained(
        &mut self,
        slot_id: usize,
        first_tok: i32,
        n_steps: usize,
    ) -> Result<Vec<(i32, f32)>, String> {
        if n_steps == 0 {
            return Ok(Vec::new());
        }
        self.flush_pure_vram_async_if_needed()?;
        if n_steps == 1 || !self.can_pure_vram_async_chain(slot_id) {
            let mut out = Vec::with_capacity(n_steps);
            let mut cur = first_tok;
            for _ in 0..n_steps {
                let logits = self.forward_token_slot(slot_id, cur)?;
                let (next_tok, prob) = argmax_and_top1_prob(&logits);
                out.push((next_tok, prob));
                cur = next_tok;
            }
            return Ok(out);
        }
        let t0 = Instant::now();
        let mut out = Vec::with_capacity(n_steps);
        self.pure_vram_async_begin(slot_id, first_tok)?;
        for _ in 1..n_steps {
            let step_res = self.pure_vram_async_continue(slot_id)?;
            out.push(step_res);
        }
        if let Some((_, last_tok, last_prob)) = self.pure_vram_async_finish()? {
            out.push((last_tok, last_prob));
        }
        self.stats.trunk_us += t0.elapsed().as_micros() as u64;
        Ok(out)
    }
}
