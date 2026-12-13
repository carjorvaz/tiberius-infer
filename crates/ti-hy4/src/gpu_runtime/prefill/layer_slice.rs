use std::ffi::c_void;
use ti_cpu::{HY4_D, HY4_E, HY4_TOPK};
use ti_cuda::{CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_32F};
use ti_format::WeightFormat;
use ti_kv::KV_BLOCK_SIZE;
use crate::dfly2::{DFLY_NUM_LAYERS, DFLY_TARGET_KV_LAYERS};
use crate::mla_split::MlaSplitPlan;
use crate::weights::weight_fmt_to_sk;
use super::super::{Hy4GpuRuntime, PreparedLinearInput, ATTN_SUBCHUNK, MAX_LOGIT_ROWS, PREFILL_K_BLK, SPARSE_PREFILL_MIN_POS};
use super::linear::is_soa8_eligible;

impl Hy4GpuRuntime {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_layer_part_a(
        &self,
        il: usize,
        m: usize,
        max_blocks: usize,
        hi: bool,
        fp16_i: i32,
        kv_q8_i: i32,
        contig_prefill: Option<(i32, i32)>,
        sparse_decode: bool,
        mla_split_plan: Option<MlaSplitPlan>,
    ) -> Result<(), String> {
        self.launch_layer_part_a_slice(
            il,
            0,
            m,
            m,
            max_blocks,
            hi,
            fp16_i,
            kv_q8_i,
            contig_prefill,
            sparse_decode,
            mla_split_plan,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_layer_part_a_slice(
        &self,
        il: usize,
        sub0: usize,
        sub_m: usize,
        total_m: usize,
        max_blocks: usize,
        hi: bool,
        fp16_i: i32,
        kv_q8_i: i32,
        sub_contig_prefill: Option<(i32, i32)>,
        sparse_decode: bool,
        mla_split_plan: Option<MlaSplitPlan>,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let l = &self.layers[il];
        let idx_pool_base = if total_m > ATTN_SUBCHUNK {
            self.d_z_out.as_device_ptr()
        } else {
            self.d_z_in.as_device_ptr()
        };
        let x_cur = self.d_cur.as_device_ptr() + (sub0 * cfg.hidden * 4) as u64;
        let pos_ptr = self.d_pos.as_device_ptr() + (sub0 * 4) as u64;
        let phys_dsa_ptr = self.d_phys_dsa.as_device_ptr() + (sub0 * 4) as u64;
        let phys_swa_ptr = self.d_phys_swa.as_device_ptr() + (sub0 * 4) as u64;
        let swa_rings_ptr = self.d_swa_rings.as_device_ptr() + (sub0 * 4) as u64;
        let seq_lens_ptr = self.d_seq_lens.as_device_ptr() + (sub0 * 4) as u64;

        let need_sparse_idx = !l.is_swa
            && l.idx.is_some()
            && match sub_contig_prefill {
                Some((p0, _)) => p0 + sub_m as i32 > SPARSE_PREFILL_MIN_POS,
                None => sparse_decode,
            };
        let fused_attn_hc = sub_m <= 8
            && cfg.hidden == 3072
            && l.q_a.k == 3072
            && sub_m * 3072 * 2 <= self.d_q12.bytes();
        let prep_cur = if fused_attn_hc {
            let need_cur = l.q_a.format == WeightFormat::F32
                || l.linear_gate.format == WeightFormat::F32
                || l.kv_a.format == WeightFormat::F32
                || l.idx.is_some_and(|idx| {
                    idx.tk_proj.format == WeightFormat::F32
                        || (need_sparse_idx && idx.hw_proj.format == WeightFormat::F32)
                });
            self.launch_hc_pre_q8_slice(
                &l.attn_hc,
                self.d_x.as_device_ptr(),
                8,
                sub0,
                sub_m,
                if need_cur { x_cur } else { 0u64 },
                hi,
            )?;
            PreparedLinearInput::Q8G64
        } else {
            self.launch_hc_pre_slice(&l.attn_hc, self.d_x.as_device_ptr(), 8, sub0, sub_m)?;
            self.prepare_linear_input(x_cur, sub_m, l.q_a.k, hi)?
        };
        let use_fused_qkvg = prep_cur == PreparedLinearInput::Q8G64
            && sub_m >= 1
            && sub_m <= 8
            && l.q_a.k == l.kv_a.k
            && l.q_a.k == l.linear_gate.k
            && ((l.q_a.k >> 8) & 3) == 0
            && l.q_a.n <= 3072
            && l.kv_a.n <= 3072
            && (l.linear_gate.n & 15) == 0
            && is_soa8_eligible(l.q_a.format, l.q_a.n, l.q_a.k)
            && is_soa8_eligible(l.kv_a.format, l.kv_a.n, l.kv_a.k)
            && is_soa8_eligible(l.linear_gate.format, l.linear_gate.n, l.linear_gate.k);
        if use_fused_qkvg {
            self.launch_attn_qkvg_soa8(
                l.q_a.dev_ptr,
                self.d_q_a.as_device_ptr(),
                l.q_a.n,
                l.q_a.format,
                l.kv_a.dev_ptr,
                self.d_kv_a.as_device_ptr(),
                l.kv_a.n,
                l.kv_a.format,
                l.linear_gate.dev_ptr,
                self.d_gate.as_device_ptr(),
                l.linear_gate.n,
                l.linear_gate.format,
                l.q_a.k,
                sub_m,
                hi,
            )?;
        } else {
            self.trunk_linear_prepared_t(
                prep_cur,
                &l.q_a,
                x_cur,
                self.d_q_a.as_device_ptr(),
                sub_m,
                hi,
            )?;
            self.trunk_linear_prepared_t(
                prep_cur,
                &l.linear_gate,
                x_cur,
                self.d_gate.as_device_ptr(),
                sub_m,
                false,
            )?;
            self.trunk_linear_prepared_t(
                prep_cur,
                &l.kv_a,
                x_cur,
                self.d_kv_a.as_device_ptr(),
                sub_m,
                hi,
            )?;
        }
        if let Some(idx) = l.idx.filter(|_| !l.is_swa) {
            let ik_f_ptr = self.d_qa.as_device_ptr();
            self.trunk_linear_prepared_t(prep_cur, &idx.tk_proj, x_cur, ik_f_ptr, sub_m, hi)?;
            if let Some((p0, _)) = sub_contig_prefill.filter(|_| sub_m >= 4) {
                self.write_idx_kpool_contig(
                    &idx,
                    ik_f_ptr,
                    sub0,
                    sub_m,
                    p0,
                    l.theta,
                    cfg.rms_eps,
                )?;
            } else {
                self.launch_idx_ivg_write(
                    &idx,
                    ik_f_ptr,
                    pos_ptr,
                    swa_rings_ptr,
                    sub_m,
                    cfg.rms_eps,
                )?;
                self.launch_idx_pool_from_tail(
                    &idx,
                    pos_ptr,
                    swa_rings_ptr,
                    phys_dsa_ptr,
                    sub_m,
                    l.theta,
                    cfg.rms_eps,
                )?;
            }
            if need_sparse_idx {
                self.trunk_linear_prepared_t(
                    prep_cur,
                    &idx.hw_proj,
                    x_cur,
                    self.d_o_proj.as_device_ptr(),
                    sub_m,
                    hi,
                )?;
            }
        }
        let swa_wrap_conflict = l.is_swa
            && sub_m > 1
            && sub_contig_prefill.is_some_and(|(p0, _)| p0 + sub_m as i32 > cfg.window as i32);
        let use_fused_sk = total_m <= 8 && !swa_wrap_conflict;
        let stage_swa = l.is_swa
            && sub_contig_prefill.is_some_and(|(p0, _)| p0 + sub_m as i32 > cfg.window as i32)
            && !use_fused_sk
            && self.cublas.is_some();
        let kvb_repacked = l.kv_b_code != 0
            && self.cublas.is_some()
            && l.kv_b.k == 512
            && (l.kv_b.n % 448) == 0
            && is_soa8_eligible(l.kv_b.format, l.kv_b.n, l.kv_b.k);
        let kv_cache_dst = if stage_swa {
            self.d_swa_stage.as_device_ptr()
        } else {
            l.kv_cache_ptr
        };
        let kv_slots_ptr = if stage_swa {
            self.d_swa_stage_slots.as_device_ptr()
        } else if l.is_swa {
            phys_swa_ptr
        } else {
            phys_dsa_ptr
        };

        let q8_qb_fast = sub_m <= 8
            && l.q_b.format != WeightFormat::F32
            && (cfg.q_lora & 63) == 0
            && l.q_b.k == cfg.q_lora
            && sub_m * cfg.q_lora * 2 <= self.d_q12.bytes();
        if q8_qb_fast {
            let need_qr = need_sparse_idx
                && l.idx
                    .is_some_and(|idx| idx.q_proj.format == WeightFormat::F32 || idx.q_proj.k != cfg.q_lora);
            self.launch_mla_latent_frontend(
                self.d_q_a.as_device_ptr(),
                l.q_a_norm_ptr,
                if need_qr {
                    self.d_qr.as_device_ptr()
                } else {
                    0u64
                },
                true,
                self.d_kv_a.as_device_ptr(),
                l.kv_a_norm_ptr,
                kv_cache_dst,
                kv_slots_ptr,
                pos_ptr,
                cfg.q_lora,
                sub_m,
                l.theta,
                cfg.rms_eps,
                fp16_i,
                hi,
                kv_q8_i,
            )?;
            self.launch_gemv_q8_prepared(
                l.q_b.dev_ptr,
                l.q_b.format,
                l.q_b.n,
                l.q_b.k,
                self.d_q_b.as_device_ptr(),
                sub_m,
                hi,
            )?;
        } else {
            self.launch_mla_latent_frontend(
                self.d_q_a.as_device_ptr(),
                l.q_a_norm_ptr,
                self.d_qr.as_device_ptr(),
                false,
                self.d_kv_a.as_device_ptr(),
                l.kv_a_norm_ptr,
                kv_cache_dst,
                kv_slots_ptr,
                pos_ptr,
                cfg.q_lora,
                sub_m,
                l.theta,
                cfg.rms_eps,
                fp16_i,
                hi,
                kv_q8_i,
            )?;
            self.trunk_linear_t(
                &l.q_b,
                self.d_qr.as_device_ptr(),
                self.d_q_b.as_device_ptr(),
                sub_m,
                hi,
            )?;
        }
        if let Some(idx) = l.idx.filter(|_| !l.is_swa && need_sparse_idx) {
            if q8_qb_fast && idx.q_proj.format != WeightFormat::F32 && idx.q_proj.k == cfg.q_lora {
                self.launch_gemv_q8_prepared(
                    idx.q_proj.dev_ptr,
                    idx.q_proj.format,
                    idx.q_proj.n,
                    idx.q_proj.k,
                    self.d_ctx.as_device_ptr(),
                    sub_m,
                    hi,
                )?;
            } else {
                self.trunk_linear_t(
                    &idx.q_proj,
                    self.d_qr.as_device_ptr(),
                    self.d_ctx.as_device_ptr(),
                    sub_m,
                    hi,
                )?;
            }
            self.launch_idx_q_rope_f16(
                self.d_ctx.as_device_ptr(),
                self.d_x_f16.as_device_ptr(),
                pos_ptr,
                cfg.n_idx_head,
                sub_m,
                l.theta,
            )?;
            let bt_ptr = if sub_contig_prefill.is_some() {
                self.d_block_tables.as_device_ptr()
            } else {
                self.d_block_tables.as_device_ptr() + (sub0 * max_blocks * 4) as u64
            };
            let bt_stride = if sub_contig_prefill.is_some() {
                0usize
            } else {
                max_blocks
            };
            let n_top = cfg.index_topk / cfg.kpool - 1;
            let scores_max_g = match sub_contig_prefill {
                Some((p0, _)) => (((p0 + sub_m as i32 - 1).max(0) as usize) / cfg.kpool + 1)
                    .min(self.idx_max_g)
                    .max(1),
                None => self.idx_max_g.max(1),
            };
            let max_s_m = (self.d_qa.bytes() / (scores_max_g * 4))
                .min(sub_m)
                .max(1);
            let grid_y = if sub_m <= 16 {
                ((scores_max_g + 31) / 32).min(136).max(1)
            } else {
                ((scores_max_g + 31) / 32).min(16).max(1)
            };
            let mut s0 = 0usize;
            while s0 < sub_m {
                let sm = (sub_m - s0).min(max_s_m);
                self.launch_idx_score_and_topk(
                    &idx,
                    self.d_x_f16.as_device_ptr() + (s0 * cfg.n_idx_head * cfg.idx_dim * 2) as u64,
                    self.d_o_proj.as_device_ptr() + (s0 * cfg.n_idx_head * 4) as u64,
                    bt_ptr + (s0 * bt_stride * 4) as u64,
                    pos_ptr + (s0 * 4) as u64,
                    self.d_qa.as_device_ptr(),
                    self.idx_top_g_ptr_base(idx_pool_base) + (s0 * n_top * 4) as u64,
                    max_blocks,
                    bt_stride,
                    scores_max_g,
                    sm,
                    grid_y,
                )?;
                s0 += sm;
            }
            if self.dfly.is_some() {
                if let Some(dfly_d) = DFLY_TARGET_KV_LAYERS.iter().position(|&x| x == il) {
                    let top_g_base = self.idx_top_g_ptr_base(idx_pool_base);
                    if sub_contig_prefill.is_none() && total_m <= MAX_LOGIT_ROWS {
                        let dst_off = (dfly_d * MAX_LOGIT_ROWS * self.dfly_top_g_stride
                            + sub0 * self.dfly_top_g_stride)
                            * 4;
                        self.d_dfly_top_g_step.copy_from_dev_async(
                            dst_off,
                            top_g_base,
                            sub_m * n_top * 4,
                            &self.stream,
                        )?;
                    } else if let Some((_, swa_ring)) = sub_contig_prefill {
                        let ring = swa_ring as usize;
                        if sub0 + sub_m == total_m
                            && swa_ring >= 0
                            && ring < self.dfly_top_g_pos.len()
                        {
                            let dst_off =
                                (ring * DFLY_NUM_LAYERS + dfly_d) * self.dfly_top_g_stride * 4;
                            let src_ptr = top_g_base + ((sub_m - 1) * n_top * 4) as u64;
                            self.d_dfly_top_g.copy_from_dev_async(
                                dst_off,
                                src_ptr,
                                n_top * 4,
                                &self.stream,
                            )?;
                        }
                    }
                }
            }
        }

        let mut o_proj_q8_ready = false;
        if use_fused_sk {
            if kvb_repacked {
                self.launch_mla_prep_q_sk_v2(
                    self.d_q_b.as_device_ptr(),
                    l.kv_b.dev_ptr,
                    pos_ptr,
                    self.d_qa.as_device_ptr(),
                    sub_m,
                    l.nh,
                    l.theta,
                    fp16_i,
                    l.kv_b_code,
                )?;
            } else {
                let (mut pqb, mut pkvb, mut ppos, mut pqa) = (
                    self.d_q_b.as_device_ptr(),
                    l.kv_b.dev_ptr,
                    pos_ptr,
                    self.d_qa.as_device_ptr(),
                );
                let (mut m_i, mut nh_i, mut th, mut fr, mut cid) =
                    (sub_m as i32, l.nh as i32, l.theta, fp16_i, l.kv_b_code);
                // SAFETY: d_q_b, kv_b, pos_ptr, and d_qa hold sub_m x l.nh MLA query buffers.
                unsafe {
                    let mut a: [*mut c_void; 9] = [
                        &mut pqb as *mut _ as *mut c_void,
                        &mut pkvb as *mut _ as *mut c_void,
                        &mut ppos as *mut _ as *mut c_void,
                        &mut pqa as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut th as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                        &mut cid as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_mla_prep_q_sk.launch(
                        (l.nh as u32, 8, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }

            if l.nh >= 16 && (l.nh & 15) == 0 && (kv_q8_i != 0 || fp16_i != 0) {
                let bt_ptr = if l.is_swa {
                    swa_rings_ptr
                } else {
                    self.d_block_tables.as_device_ptr() + (sub0 * max_blocks * 4) as u64
                };
                let bt_row_stride = if l.is_swa { 1usize } else { max_blocks };
                let qa_base = self.d_qa.as_device_ptr();
                let ctx_base = self.d_ctx.as_device_ptr();
                let top_g_base = self.idx_top_g_ptr_base(idx_pool_base);
                let use_sparse = !l.is_swa && need_sparse_idx && l.idx.is_some();
                let n_top = if use_sparse {
                    cfg.index_topk / cfg.kpool - 1
                } else {
                    0usize
                };

                let launch_attn_range = |r0: usize, r_m: usize, splits: usize| -> Result<(), String> {
                    let qa_p = qa_base + (r0 * l.nh * 576 * 4) as u64;
                    let ctx_p = ctx_base + (r0 * l.nh * 512 * 4) as u64;
                    let bt_p = bt_ptr + (r0 * bt_row_stride * 4) as u64;
                    let sl_p = seq_lens_ptr + (r0 * 4) as u64;
                    if use_sparse {
                        let tg_p = top_g_base + (r0 * n_top * 4) as u64;
                        self.launch_mla_paged_attn_sparse_tc(
                            qa_p,
                            l.kv_cache_ptr,
                            l.sinks_ptr,
                            ctx_p,
                            bt_p,
                            sl_p,
                            tg_p,
                            max_blocks,
                            kv_q8_i,
                            fp16_i,
                            l.nh,
                            r_m,
                            splits,
                        )
                    } else {
                        self.launch_mla_paged_attn_tc(
                            qa_p,
                            l.kv_cache_ptr,
                            l.sinks_ptr,
                            ctx_p,
                            bt_p,
                            sl_p,
                            bt_row_stride,
                            l.is_swa,
                            cfg.window,
                            kv_q8_i,
                            fp16_i,
                            l.nh,
                            r_m,
                            splits,
                        )
                    }
                };

                if let Some(plan) = mla_split_plan {
                    if plan.should_split_prefix_suffix(sub_m) {
                        let k = plan.prefix_rows;
                        launch_attn_range(0, k, plan.prefix_splits)?;
                        launch_attn_range(k, sub_m - k, plan.suffix_splits)?;
                    } else {
                        launch_attn_range(0, sub_m, plan.suffix_splits)?;
                    }
                } else {
                    let want_splits = if !l.is_swa { 8usize } else { 4usize };
                    launch_attn_range(0, sub_m, want_splits)?;
                }
            } else {
                let (mut pqa, mut pc, mut ps, mut pctx, mut pbt, mut psl) = (
                    self.d_qa.as_device_ptr(),
                    l.kv_cache_ptr,
                    l.sinks_ptr,
                    self.d_ctx.as_device_ptr(),
                    if l.is_swa {
                        swa_rings_ptr
                    } else {
                        self.d_block_tables.as_device_ptr()
                    },
                    seq_lens_ptr,
                );
                let (mut mb_i, mut bs_i, mut swa_i, mut win_i, mut kq8_i, mut fr, mut nh_i, mut m_i) = (
                    if l.is_swa { 1i32 } else { max_blocks as i32 },
                    KV_BLOCK_SIZE as i32,
                    if l.is_swa { 1i32 } else { 0i32 },
                    cfg.window as i32,
                    kv_q8_i,
                    fp16_i,
                    l.nh as i32,
                    sub_m as i32,
                );
                // SAFETY: paged attention pointers and block tables match allocated KV cache and sub_m heads.
                unsafe {
                    let mut a: [*mut c_void; 14] = [
                        &mut pqa as *mut _ as *mut c_void,
                        &mut pc as *mut _ as *mut c_void,
                        &mut ps as *mut _ as *mut c_void,
                        &mut pctx as *mut _ as *mut c_void,
                        &mut pbt as *mut _ as *mut c_void,
                        &mut psl as *mut _ as *mut c_void,
                        &mut mb_i as *mut _ as *mut c_void,
                        &mut bs_i as *mut _ as *mut c_void,
                        &mut swa_i as *mut _ as *mut c_void,
                        &mut win_i as *mut _ as *mut c_void,
                        &mut kq8_i as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_mla_paged_attn.launch(
                        (l.nh as u32, sub_m as u32, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }

            if l.o_proj.format != WeightFormat::F32
                && l.o_proj.k == l.nh * 256
                && sub_m * l.o_proj.k * 2 <= self.d_q12.bytes()
            {
                self.launch_mla_vup_gate_sk_dp4a(
                    self.d_ctx.as_device_ptr(),
                    l.kv_b.dev_ptr,
                    self.d_gate.as_device_ptr(),
                    0u64,
                    self.d_q12.as_device_ptr(),
                    self.d_ds4.as_device_ptr(),
                    l.nh,
                    sub_m,
                    fp16_i,
                    l.kv_b_code,
                    kvb_repacked,
                    hi,
                    false,
                )?;
                o_proj_q8_ready = true;
            } else if kvb_repacked {
                self.launch_mla_vup_gate_sk_dp4a(
                    self.d_ctx.as_device_ptr(),
                    l.kv_b.dev_ptr,
                    self.d_gate.as_device_ptr(),
                    self.d_q_b.as_device_ptr(),
                    0u64,
                    0u64,
                    l.nh,
                    sub_m,
                    fp16_i,
                    l.kv_b_code,
                    true,
                    hi,
                    false,
                )?;
            } else {
                let (mut pctx, mut pkvb, mut pgate, mut po) = (
                    self.d_ctx.as_device_ptr(),
                    l.kv_b.dev_ptr,
                    self.d_gate.as_device_ptr(),
                    self.d_q_b.as_device_ptr(),
                );
                let (mut nh_i, mut m_i, mut fr, mut cid) =
                    (l.nh as i32, sub_m as i32, fp16_i, l.kv_b_code);
                // SAFETY: d_ctx, kv_b, d_gate, and d_q_b cover sub_m x l.nh outputs.
                unsafe {
                    let mut a: [*mut c_void; 8] = [
                        &mut pctx as *mut _ as *mut c_void,
                        &mut pkvb as *mut _ as *mut c_void,
                        &mut pgate as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                        &mut cid as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_mla_vup_gate_sk.launch(
                        (16, l.nh as u32, 1),
                        (128, 1, 1),
                        (sub_m * 512 * 4) as u32,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
        } else if let Some(ref cb) = self.cublas {
            let pl = self.prefill_layout;
            let ws = self.d_kv_b_f32.as_device_ptr();
            let q_f16_ptr = ws + pl.q_f16_off as u64;
            let qb_f16_ptr = self.d_ctx.as_device_ptr();
            let kv_b_f16_ptr = self.d_w_f16.as_device_ptr();

            if l.kv_b_code == 0 {
                self.f32_to_f16_range(l.kv_b.dev_ptr, kv_b_f16_ptr, l.kv_b.n * l.kv_b.k)?;
            } else if kvb_repacked {
                self.dequant_kvb_repacked_to_f16(
                    l.kv_b.dev_ptr,
                    kv_b_f16_ptr,
                    l.nh,
                    l.kv_b_code,
                )?;
            } else {
                let (mut pw, mut po) = (l.kv_b.dev_ptr, kv_b_f16_ptr);
                let (mut n_i, mut k_i, mut cid) =
                    (l.kv_b.n as i32, l.kv_b.k as i32, l.kv_b_code);
                let grid = (((l.kv_b.n * (l.kv_b.k >> 8) + 7) / 8) as u32).max(1);
                // SAFETY: kv_b and d_w_f16 hold l.kv_b.n * l.kv_b.k elements.
                unsafe {
                    let mut a: [*mut c_void; 5] = [
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut cid as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_dequant_sk_f16_v4.launch(
                        (grid, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }

            self.f32_to_f16_range(self.d_q_b.as_device_ptr(), qb_f16_ptr, sub_m * l.nh * 256)?;

            cb.gemm_strided_batched_f16_in(
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                512,
                sub_m,
                192,
                1.0,
                kv_b_f16_ptr,
                512,
                (448 * 512) as i64,
                qb_f16_ptr,
                l.nh * 256,
                256,
                0.0,
                self.d_qa.as_device_ptr(),
                CUDA_R_32F,
                l.nh * 576,
                576,
                l.nh,
                &self.stream,
            )?;

            {
                let (mut pqa, mut pqb, mut ppos, mut pqhm) = (
                    self.d_qa.as_device_ptr(),
                    self.d_q_b.as_device_ptr(),
                    pos_ptr,
                    if sub_contig_prefill.is_some() {
                        q_f16_ptr
                    } else {
                        0u64
                    },
                );
                let (mut m_i, mut nh_i, mut th, mut fr) =
                    (sub_m as i32, l.nh as i32, l.theta, fp16_i);
                // SAFETY: d_qa, d_q_b, pos_ptr, and optional q_f16_ptr cover sub_m x l.nh queries.
                unsafe {
                    let mut a: [*mut c_void; 8] = [
                        &mut pqa as *mut _ as *mut c_void,
                        &mut pqb as *mut _ as *mut c_void,
                        &mut ppos as *mut _ as *mut c_void,
                        &mut pqhm as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut th as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_mla_pack_q_rope_f16.launch(
                        (l.nh as u32, sub_m as u32, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }

            let mut ctx_f16_ptr = q_f16_ptr;
            if let Some((p0, swa_ring)) = sub_contig_prefill {
                let use_dsa_sparse =
                    !l.is_swa && l.idx.is_some() && p0 + sub_m as i32 > SPARSE_PREFILL_MIN_POS;
                let use_fa2_q16 = !use_dsa_sparse
                    && sub_m >= 8
                    && (l.is_swa || p0 + sub_m as i32 <= 1024)
                    && (kv_q8_i != 0 || fp16_i != 0);
                let use_fa2_tc = !use_dsa_sparse
                    && !use_fa2_q16
                    && (l.is_swa || p0 + sub_m as i32 <= 512)
                    && l.nh >= 16
                    && (l.nh & 15) == 0
                    && (kv_q8_i != 0 || fp16_i != 0);
                if use_dsa_sparse {
                    let qa_ws = self.d_qa.as_device_ptr();
                    self.launch_dsa_sparse_prefill_subchunk(
                        cb,
                        l,
                        q_f16_ptr,
                        ws + pl.k_tile_off as u64,
                        qa_ws + pl.s_tile_off as u64,
                        qa_ws + pl.p_tile_off as u64,
                        qa_ws + pl.ctx_tile_off as u64,
                        qa_ws + pl.m_state_off as u64,
                        qa_ws + pl.l_state_off as u64,
                        qa_ws + pl.tile_corr_off as u64,
                        self.d_ctx.as_device_ptr(),
                        ctx_f16_ptr,
                        self.idx_top_g_ptr_base(idx_pool_base),
                        idx_pool_base,
                        p0,
                        sub_m,
                        kv_q8_i,
                        fp16_i,
                    )?;
                } else if use_fa2_q16 || use_fa2_tc {
                    ctx_f16_ptr = self.d_ctx.as_device_ptr();
                    let stage_opt_ptr = if stage_swa {
                        self.d_swa_stage.as_device_ptr()
                    } else {
                        0u64
                    };
                    let stage_p0_i = if stage_swa { p0 } else { i32::MAX };
                    if use_fa2_q16 {
                        self.launch_mla_prefill_fa2_tc_q16(
                            q_f16_ptr,
                            l.kv_cache_ptr,
                            stage_opt_ptr,
                            l.sinks_ptr,
                            ctx_f16_ptr,
                            self.d_block_tables.as_device_ptr(),
                            p0,
                            stage_p0_i,
                            swa_ring,
                            l.is_swa,
                            cfg.window,
                            kv_q8_i,
                            fp16_i,
                            l.nh,
                            sub_m,
                        )?;
                    } else {
                        self.launch_mla_prefill_fa2_tc(
                            q_f16_ptr,
                            l.kv_cache_ptr,
                            stage_opt_ptr,
                            l.sinks_ptr,
                            ctx_f16_ptr,
                            self.d_block_tables.as_device_ptr(),
                            p0,
                            stage_p0_i,
                            swa_ring,
                            l.is_swa,
                            cfg.window,
                            kv_q8_i,
                            fp16_i,
                            l.nh,
                            sub_m,
                        )?;
                    }
                    if stage_swa {
                        let (mut pstg, mut pcache, mut pswa) = (
                            self.d_swa_stage.as_device_ptr(),
                            l.kv_cache_ptr,
                            phys_swa_ptr,
                        );
                        let (mut sm_i, mut sb_i) = (sub_m as i32, self.swa_slot_bytes as i32);
                        // SAFETY: d_swa_stage and target SWA KV slots cover sub_m * swa_slot_bytes.
                        unsafe {
                            let mut a: [*mut c_void; 5] = [
                                &mut pstg as *mut _ as *mut c_void,
                                &mut pcache as *mut _ as *mut c_void,
                                &mut pswa as *mut _ as *mut c_void,
                                &mut sm_i as *mut _ as *mut c_void,
                                &mut sb_i as *mut _ as *mut c_void,
                            ];
                            self.kernels.k_swa_commit_stage.launch(
                                (sub_m as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut a,
                            )?;
                        }
                    }
                } else {
                    let k_tile_ptr = ws + pl.k_tile_off as u64;
                    let qa_ws = self.d_qa.as_device_ptr();
                    let s_tile_ptr = qa_ws + pl.s_tile_off as u64;
                    let p_tile_ptr = qa_ws + pl.p_tile_off as u64;
                    let ctx_tile_ptr = qa_ws + pl.ctx_tile_off as u64;
                    let m_state_ptr = qa_ws + pl.m_state_off as u64;
                    let l_state_ptr = qa_ws + pl.l_state_off as u64;
                    let tile_corr_ptr = qa_ws + pl.tile_corr_off as u64;

                    {
                        let (mut ps, mut pm, mut plst, mut pctx) = (
                            l.sinks_ptr,
                            m_state_ptr,
                            l_state_ptr,
                            self.d_ctx.as_device_ptr(),
                        );
                        let (mut nh_i, mut m_i) = (l.nh as i32, sub_m as i32);
                        // SAFETY: sinks, workspace m/l states, and d_ctx cover l.nh x sub_m elements.
                        unsafe {
                            let mut a: [*mut c_void; 6] = [
                                &mut ps as *mut _ as *mut c_void,
                                &mut pm as *mut _ as *mut c_void,
                                &mut plst as *mut _ as *mut c_void,
                                &mut pctx as *mut _ as *mut c_void,
                                &mut nh_i as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                            ];
                            self.kernels.k_mla_init_state.launch(
                                (l.nh as u32, sub_m as u32, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut a,
                            )?;
                        }
                    }

                    let pos_max = p0 + sub_m as i32 - 1;
                    let lo_min = if l.is_swa {
                        (p0 + 1 - cfg.window as i32).max(0)
                    } else {
                        0
                    };
                    let is_swa_i = if l.is_swa { 1i32 } else { 0i32 };
                    let stage_opt_ptr = if stage_swa {
                        self.d_swa_stage.as_device_ptr()
                    } else {
                        0u64
                    };
                    let stage_p0_i = if stage_swa { p0 } else { i32::MAX };
                    let mut tile_start = lo_min;
                    while tile_start <= pos_max {
                        let k_len = ((pos_max - tile_start + 1) as usize).min(PREFILL_K_BLK);
                        {
                            let (mut pc, mut pkt, mut pbt, mut pstg) = (
                                l.kv_cache_ptr,
                                k_tile_ptr,
                                self.d_block_tables.as_device_ptr(),
                                stage_opt_ptr,
                            );
                            let (
                                mut stg_p0,
                                mut sr_i,
                                mut mb_i,
                                mut bs_i,
                                mut swa_i,
                                mut win_i,
                                mut kq8_i,
                                mut ts_i,
                                mut kl_i,
                            ) = (
                                stage_p0_i,
                                swa_ring,
                                max_blocks as i32,
                                KV_BLOCK_SIZE as i32,
                                is_swa_i,
                                cfg.window as i32,
                                kv_q8_i,
                                tile_start,
                                k_len as i32,
                            );
                            // SAFETY: k_len <= PREFILL_K_BLK stays within k_tile_ptr and reserved KV slots.
                            unsafe {
                                let mut a: [*mut c_void; 13] = [
                                    &mut pc as *mut _ as *mut c_void,
                                    &mut pkt as *mut _ as *mut c_void,
                                    &mut pbt as *mut _ as *mut c_void,
                                    &mut pstg as *mut _ as *mut c_void,
                                    &mut stg_p0 as *mut _ as *mut c_void,
                                    &mut sr_i as *mut _ as *mut c_void,
                                    &mut mb_i as *mut _ as *mut c_void,
                                    &mut bs_i as *mut _ as *mut c_void,
                                    &mut swa_i as *mut _ as *mut c_void,
                                    &mut win_i as *mut _ as *mut c_void,
                                    &mut kq8_i as *mut _ as *mut c_void,
                                    &mut ts_i as *mut _ as *mut c_void,
                                    &mut kl_i as *mut _ as *mut c_void,
                                ];
                                self.kernels.k_kv_gather_f16.launch(
                                    (k_len as u32, 1, 1),
                                    (256, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut a,
                                )?;
                            }
                        }

                        let max_hc_tile = (pl.s_tile_cap_elems / (sub_m * k_len).max(1))
                            .min(pl.hc)
                            .max(1);
                        let mut h0 = 0usize;
                        while h0 < l.nh {
                            let hc = max_hc_tile.min(l.nh - h0);
                            cb.gemm_strided_batched_f16_in(
                                CUBLAS_OP_T,
                                CUBLAS_OP_N,
                                k_len,
                                hc * sub_m,
                                576,
                                0.0625,
                                k_tile_ptr,
                                576,
                                0,
                                q_f16_ptr + (h0 * sub_m * 576 * 2) as u64,
                                576,
                                0,
                                0.0,
                                s_tile_ptr,
                                CUDA_R_32F,
                                k_len,
                                0,
                                1,
                                &self.stream,
                            )?;

                            {
                                let (mut pst, mut ppt, mut pm, mut plst, mut ptc) = (
                                    s_tile_ptr,
                                    p_tile_ptr,
                                    m_state_ptr,
                                    l_state_ptr,
                                    tile_corr_ptr,
                                );
                                let (
                                    mut h0_i,
                                    mut hc_i,
                                    mut m_i,
                                    mut kl_i,
                                    mut ts_i,
                                    mut p0_i,
                                    mut swa_i,
                                    mut win_i,
                                ) = (
                                    h0 as i32,
                                    hc as i32,
                                    sub_m as i32,
                                    k_len as i32,
                                    tile_start,
                                    p0,
                                    is_swa_i,
                                    cfg.window as i32,
                                );
                                // SAFETY: tile softmax pointers cover hc x sub_m x k_len within PrefillAttnLayout.
                                unsafe {
                                    let mut a: [*mut c_void; 13] = [
                                        &mut pst as *mut _ as *mut c_void,
                                        &mut ppt as *mut _ as *mut c_void,
                                        &mut pm as *mut _ as *mut c_void,
                                        &mut plst as *mut _ as *mut c_void,
                                        &mut ptc as *mut _ as *mut c_void,
                                        &mut h0_i as *mut _ as *mut c_void,
                                        &mut hc_i as *mut _ as *mut c_void,
                                        &mut m_i as *mut _ as *mut c_void,
                                        &mut kl_i as *mut _ as *mut c_void,
                                        &mut ts_i as *mut _ as *mut c_void,
                                        &mut p0_i as *mut _ as *mut c_void,
                                        &mut swa_i as *mut _ as *mut c_void,
                                        &mut win_i as *mut _ as *mut c_void,
                                    ];
                                    self.kernels.k_mla_tile_softmax.launch(
                                        (hc as u32, sub_m as u32, 1),
                                        (256, 1, 1),
                                        0,
                                        &self.stream,
                                        &mut a,
                                    )?;
                                }
                            }

                            cb.gemm_strided_batched_f16_in(
                                CUBLAS_OP_N,
                                CUBLAS_OP_N,
                                512,
                                hc * sub_m,
                                k_len,
                                1.0,
                                k_tile_ptr,
                                576,
                                0,
                                p_tile_ptr,
                                k_len,
                                0,
                                0.0,
                                ctx_tile_ptr,
                                CUDA_R_32F,
                                512,
                                0,
                                1,
                                &self.stream,
                            )?;

                            {
                                let (mut pctx, mut pct, mut ptc) =
                                    (self.d_ctx.as_device_ptr(), ctx_tile_ptr, tile_corr_ptr);
                                let (mut h0_i, mut hc_i, mut nh_i, mut m_i) =
                                    (h0 as i32, hc as i32, l.nh as i32, sub_m as i32);
                                // SAFETY: d_ctx, ctx_tile_ptr, and tile_corr_ptr cover hc x sub_m x 512 elements.
                                unsafe {
                                    let mut a: [*mut c_void; 7] = [
                                        &mut pctx as *mut _ as *mut c_void,
                                        &mut pct as *mut _ as *mut c_void,
                                        &mut ptc as *mut _ as *mut c_void,
                                        &mut h0_i as *mut _ as *mut c_void,
                                        &mut hc_i as *mut _ as *mut c_void,
                                        &mut nh_i as *mut _ as *mut c_void,
                                        &mut m_i as *mut _ as *mut c_void,
                                    ];
                                    self.kernels.k_mla_accum_ctx_tile.launch(
                                        (hc as u32, sub_m as u32, 1),
                                        (256, 1, 1),
                                        0,
                                        &self.stream,
                                        &mut a,
                                    )?;
                                }
                            }

                            h0 += hc;
                        }
                        tile_start += PREFILL_K_BLK as i32;
                    }

                    if stage_swa {
                        let (mut pstg, mut pcache, mut pswa) = (
                            self.d_swa_stage.as_device_ptr(),
                            l.kv_cache_ptr,
                            phys_swa_ptr,
                        );
                        let (mut sm_i, mut sb_i) = (sub_m as i32, self.swa_slot_bytes as i32);
                        // SAFETY: d_swa_stage and target SWA KV slots cover sub_m * swa_slot_bytes.
                        unsafe {
                            let mut a: [*mut c_void; 5] = [
                                &mut pstg as *mut _ as *mut c_void,
                                &mut pcache as *mut _ as *mut c_void,
                                &mut pswa as *mut _ as *mut c_void,
                                &mut sm_i as *mut _ as *mut c_void,
                                &mut sb_i as *mut _ as *mut c_void,
                            ];
                            self.kernels.k_swa_commit_stage.launch(
                                (sub_m as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut a,
                            )?;
                        }
                    }

                    {
                        let (mut pctx, mut plst, mut pcf) =
                            (self.d_ctx.as_device_ptr(), l_state_ptr, ctx_f16_ptr);
                        let (mut nh_i, mut m_i, mut fr) = (l.nh as i32, sub_m as i32, fp16_i);
                        // SAFETY: d_ctx, l_state_ptr, and ctx_f16_ptr cover l.nh x sub_m x 512 elements.
                        unsafe {
                            let mut a: [*mut c_void; 6] = [
                                &mut pctx as *mut _ as *mut c_void,
                                &mut plst as *mut _ as *mut c_void,
                                &mut pcf as *mut _ as *mut c_void,
                                &mut nh_i as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                                &mut fr as *mut _ as *mut c_void,
                            ];
                            self.kernels.k_mla_finalize_ctx_f16.launch(
                                (l.nh as u32, sub_m as u32, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut a,
                            )?;
                        }
                    }
                }
            } else {
                if !l.is_swa
                    && need_sparse_idx
                    && l.idx.is_some()
                    && l.nh >= 16
                    && (l.nh & 15) == 0
                    && (kv_q8_i != 0 || fp16_i != 0)
                {
                    self.launch_mla_paged_attn_sparse_tc(
                        self.d_qa.as_device_ptr(),
                        l.kv_cache_ptr,
                        l.sinks_ptr,
                        self.d_ctx.as_device_ptr(),
                        self.d_block_tables.as_device_ptr() + (sub0 * max_blocks * 4) as u64,
                        seq_lens_ptr,
                        self.idx_top_g_ptr_base(idx_pool_base),
                        max_blocks,
                        kv_q8_i,
                        fp16_i,
                        l.nh,
                        sub_m,
                        1,
                    )?;
                } else {
                    let (mut pqa, mut pc, mut ps, mut pctx, mut pbt, mut psl) = (
                        self.d_qa.as_device_ptr(),
                        l.kv_cache_ptr,
                        l.sinks_ptr,
                        self.d_ctx.as_device_ptr(),
                        if l.is_swa {
                            swa_rings_ptr
                        } else {
                            self.d_block_tables.as_device_ptr() + (sub0 * max_blocks * 4) as u64
                        },
                        seq_lens_ptr,
                    );
                    let (
                        mut mb_i,
                        mut bs_i,
                        mut swa_i,
                        mut win_i,
                        mut kq8_i,
                        mut fr,
                        mut nh_i,
                        mut m_i,
                    ) = (
                        if l.is_swa { 1i32 } else { max_blocks as i32 },
                        KV_BLOCK_SIZE as i32,
                        if l.is_swa { 1i32 } else { 0i32 },
                        cfg.window as i32,
                        kv_q8_i,
                        fp16_i,
                        l.nh as i32,
                        sub_m as i32,
                    );
                    // SAFETY: paged attention pointers and block tables match allocated KV cache and sub_m heads.
                    unsafe {
                        let mut a: [*mut c_void; 14] = [
                            &mut pqa as *mut _ as *mut c_void,
                            &mut pc as *mut _ as *mut c_void,
                            &mut ps as *mut _ as *mut c_void,
                            &mut pctx as *mut _ as *mut c_void,
                            &mut pbt as *mut _ as *mut c_void,
                            &mut psl as *mut _ as *mut c_void,
                            &mut mb_i as *mut _ as *mut c_void,
                            &mut bs_i as *mut _ as *mut c_void,
                            &mut swa_i as *mut _ as *mut c_void,
                            &mut win_i as *mut _ as *mut c_void,
                            &mut kq8_i as *mut _ as *mut c_void,
                            &mut fr as *mut _ as *mut c_void,
                            &mut nh_i as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                        ];
                        self.kernels.k_mla_paged_attn.launch(
                            (l.nh as u32, sub_m as u32, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut a,
                        )?;
                    }
                }
                self.f32_to_f16_range(self.d_ctx.as_device_ptr(), ctx_f16_ptr, sub_m * l.nh * 512)?;
            }

            let wv_ptr = kv_b_f16_ptr + (192 * 512 * 2) as u64;
            cb.gemm_strided_batched_f16_in(
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                256,
                sub_m,
                512,
                1.0,
                wv_ptr,
                512,
                (448 * 512) as i64,
                ctx_f16_ptr,
                l.nh * 512,
                512,
                0.0,
                self.d_q_b.as_device_ptr(),
                CUDA_R_32F,
                l.nh * 256,
                256,
                l.nh,
                &self.stream,
            )?;

            {
                let (mut po, mut pg) = (self.d_q_b.as_device_ptr(), self.d_gate.as_device_ptr());
                let (mut n_el, mut fr) = ((sub_m * l.nh * 256) as i32, fp16_i);
                // SAFETY: d_q_b and d_gate hold sub_m * l.nh * 256 elements within allocated buffers.
                unsafe {
                    let mut a: [*mut c_void; 4] = [
                        &mut po as *mut _ as *mut c_void,
                        &mut pg as *mut _ as *mut c_void,
                        &mut n_el as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_mul_sigmoid_gate.launch(
                        (((n_el as usize + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
        } else {
            if l.kv_b_code == 0 {
                self.d_kv_b_f32
                    .copy_from_dev_async(0, l.kv_b.dev_ptr, l.kv_b.bytes, &self.stream)?;
            } else {
                let (mut pw, mut po) = (l.kv_b.dev_ptr, self.d_kv_b_f32.as_device_ptr());
                let (mut n_i, mut k_i, mut cid) =
                    (l.kv_b.n as i32, l.kv_b.k as i32, l.kv_b_code);
                // SAFETY: kv_b and d_kv_b_f32 hold l.kv_b.n * l.kv_b.k elements.
                unsafe {
                    let mut a: [*mut c_void; 5] = [
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut cid as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_dequant_sk.launch(
                        (l.kv_b.n as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            let (mut pqb, mut pkvb, mut ppos, mut pqa) = (
                self.d_q_b.as_device_ptr(),
                self.d_kv_b_f32.as_device_ptr(),
                pos_ptr,
                self.d_qa.as_device_ptr(),
            );
            let (mut m_i, mut nh_i, mut th, mut fr) = (sub_m as i32, l.nh as i32, l.theta, fp16_i);
            // SAFETY: d_q_b, d_kv_b_f32, pos_ptr, and d_qa hold sub_m x l.nh MLA query elements.
            unsafe {
                let mut a: [*mut c_void; 8] = [
                    &mut pqb as *mut _ as *mut c_void,
                    &mut pkvb as *mut _ as *mut c_void,
                    &mut ppos as *mut _ as *mut c_void,
                    &mut pqa as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut th as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels.k_mla_prep_q.launch(
                    (l.nh as u32, sub_m as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
            {
                let (mut pqa, mut pc, mut ps, mut pctx, mut pbt, mut psl) = (
                    self.d_qa.as_device_ptr(),
                    l.kv_cache_ptr,
                    l.sinks_ptr,
                    self.d_ctx.as_device_ptr(),
                    if l.is_swa {
                        swa_rings_ptr
                    } else {
                        self.d_block_tables.as_device_ptr()
                    },
                    seq_lens_ptr,
                );
                let (mut mb_i, mut bs_i, mut swa_i, mut win_i, mut kq8_i, mut fr, mut nh_i, mut m_i) = (
                    if l.is_swa { 1i32 } else { max_blocks as i32 },
                    KV_BLOCK_SIZE as i32,
                    if l.is_swa { 1i32 } else { 0i32 },
                    cfg.window as i32,
                    kv_q8_i,
                    fp16_i,
                    l.nh as i32,
                    sub_m as i32,
                );
                // SAFETY: paged attention pointers and block tables match allocated KV cache and sub_m heads.
                unsafe {
                    let mut a: [*mut c_void; 14] = [
                        &mut pqa as *mut _ as *mut c_void,
                        &mut pc as *mut _ as *mut c_void,
                        &mut ps as *mut _ as *mut c_void,
                        &mut pctx as *mut _ as *mut c_void,
                        &mut pbt as *mut _ as *mut c_void,
                        &mut psl as *mut _ as *mut c_void,
                        &mut mb_i as *mut _ as *mut c_void,
                        &mut bs_i as *mut _ as *mut c_void,
                        &mut swa_i as *mut _ as *mut c_void,
                        &mut win_i as *mut _ as *mut c_void,
                        &mut kq8_i as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_mla_paged_attn.launch(
                        (l.nh as u32, sub_m as u32, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            let (mut pctx, mut pkvb, mut pgate, mut po) = (
                self.d_ctx.as_device_ptr(),
                self.d_kv_b_f32.as_device_ptr(),
                self.d_gate.as_device_ptr(),
                self.d_q_b.as_device_ptr(),
            );
            let (mut nh_i, mut m_i, mut fr) = (l.nh as i32, sub_m as i32, fp16_i);
            // SAFETY: d_ctx, d_kv_b_f32, d_gate, and d_q_b cover sub_m x l.nh outputs.
            unsafe {
                let mut a: [*mut c_void; 7] = [
                    &mut pctx as *mut _ as *mut c_void,
                    &mut pkvb as *mut _ as *mut c_void,
                    &mut pgate as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels.k_mla_vup_gate.launch(
                    (l.nh as u32, sub_m as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }

        if o_proj_q8_ready {
            self.launch_gemv_q8_prepared(
                l.o_proj.dev_ptr,
                l.o_proj.format,
                l.o_proj.n,
                l.o_proj.k,
                self.d_o_proj.as_device_ptr(),
                sub_m,
                false,
            )?;
        } else {
            self.trunk_linear_t(
                &l.o_proj,
                self.d_q_b.as_device_ptr(),
                self.d_o_proj.as_device_ptr(),
                sub_m,
                false,
            )?;
        }
        self.launch_hc_post_slice(
            self.d_o_proj.as_device_ptr(),
            0,
            l.post_proj_norm_ptr,
            sub0,
            sub_m,
        )?;
        let fused_mlp_hc =
            sub_m <= 8 && cfg.hidden == 3072 && sub_m * 3072 * 2 <= self.d_q12.bytes();
        let mlp_need_cur = if il == 0 {
            l.dense_gate.is_some_and(|t| t.format == WeightFormat::F32)
                || l.dense_up.is_some_and(|t| t.format == WeightFormat::F32)
        } else {
            l.router_gate.is_some_and(|t| t.format == WeightFormat::F32)
                || l.routed_down.is_some_and(|t| t.format == WeightFormat::F32)
                || l.sh_gate.is_some_and(|t| t.format == WeightFormat::F32)
                || l.sh_up.is_some_and(|t| t.format == WeightFormat::F32)
        };
        let prep_mlp_fused = if fused_mlp_hc {
            self.launch_hc_pre_q8_slice(
                &l.mlp_hc,
                self.d_x.as_device_ptr(),
                8,
                sub0,
                sub_m,
                if mlp_need_cur { x_cur } else { 0u64 },
                hi,
            )?;
            Some(PreparedLinearInput::Q8G64)
        } else {
            self.launch_hc_pre_slice(&l.mlp_hc, self.d_x.as_device_ptr(), 8, sub0, sub_m)?;
            None
        };

        if il == 0 {
            let g_t = l
                .dense_gate
                .as_ref()
                .ok_or_else(|| "missing layer 0 dense_gate".to_string())?;
            let u_t = l
                .dense_up
                .as_ref()
                .ok_or_else(|| "missing layer 0 dense_up".to_string())?;
            let d_t = l
                .dense_down
                .as_ref()
                .ok_or_else(|| "missing layer 0 dense_down".to_string())?;
            let inter0 = g_t.n;
            let prep_mlp = match prep_mlp_fused {
                Some(p) if g_t.k == 3072 => p,
                _ => self.prepare_linear_input(x_cur, sub_m, g_t.k, hi)?,
            };
            let out_row_off = if inter0 > 0 {
                (sub_m * g_t.k + inter0 - 1) / inter0
            } else {
                0
            };
            let use_fused_dense_soa8 = sub_m <= 8
                && prep_mlp == PreparedLinearInput::Q8G64
                && (inter0 & 63) == 0
                && is_soa8_eligible(g_t.format, g_t.n, g_t.k)
                && is_soa8_eligible(u_t.format, u_t.n, u_t.k)
                && is_soa8_eligible(d_t.format, d_t.n, d_t.k)
                && out_row_off * inter0 >= sub_m * g_t.k
                && (out_row_off + sub_m) * inter0 * 2 <= self.d_q12.bytes()
                && (out_row_off + sub_m) * (inter0 / 64) * 16 <= self.d_ds4.bytes();
            if use_fused_dense_soa8 {
                self.launch_sh_gate_up_swiglu_q8_soa8_mode(
                    g_t.dev_ptr,
                    u_t.dev_ptr,
                    g_t.format,
                    u_t.format,
                    g_t.n,
                    g_t.k,
                    sub_m,
                    out_row_off,
                    hi,
                    false,
                )?;
                self.launch_gemv_soa8_prepared_at(
                    d_t.dev_ptr,
                    d_t.format,
                    d_t.n,
                    d_t.k,
                    self.f2_ptr(),
                    sub_m,
                    hi,
                    out_row_off,
                )?;
            } else {
                self.trunk_linear_prepared_t(
                    prep_mlp,
                    g_t,
                    x_cur,
                    self.mlp_g_ptr(),
                    sub_m,
                    hi,
                )?;
                self.trunk_linear_prepared_t(
                    prep_mlp,
                    u_t,
                    x_cur,
                    self.mlp_u_ptr(),
                    sub_m,
                    hi,
                )?;
                let mut n_sw = (sub_m * inter0) as i32;
                let (mut pg, mut pu, mut ph) =
                    (self.mlp_g_ptr(), self.mlp_u_ptr(), self.mlp_h_ptr());
                // SAFETY: aliased mlp_{g,u,h} buffers hold at least sub_m * inter0 elements.
                unsafe {
                    let mut a: [*mut c_void; 4] = [
                        &mut pg as *mut _ as *mut c_void,
                        &mut pu as *mut _ as *mut c_void,
                        &mut ph as *mut _ as *mut c_void,
                        &mut n_sw as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_swiglu_unclamped.launch(
                        (((sub_m * inter0 + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
                self.trunk_linear_t(d_t, self.mlp_h_ptr(), self.f2_ptr(), sub_m, hi)?;
            }
            self.launch_hc_post_slice(
                self.f2_ptr(),
                0,
                l.dense_post_norm_ptr,
                sub0,
                sub_m,
            )?;
        } else {
            let rg_t = l
                .router_gate
                .as_ref()
                .ok_or_else(|| format!("missing router_gate on layer {il}"))?;
            let rd_t = l
                .routed_down
                .as_ref()
                .ok_or_else(|| format!("missing routed_down on layer {il}"))?;
            let prep_mlp = match prep_mlp_fused {
                Some(p) if rg_t.k == 3072 => p,
                _ => self.prepare_linear_input(x_cur, sub_m, rg_t.k, hi)?,
            };
            let z_in_dst = self.d_z_in.as_device_ptr() + (sub0 * HY4_D * 4) as u64;
            let use_fused_rgrd = prep_mlp == PreparedLinearInput::Q8G64
                && sub_m >= 1
                && sub_m <= 8
                && rg_t.k == rd_t.k
                && ((rg_t.k >> 8) & 3) == 0
                && rg_t.n <= 3072
                && rd_t.n <= 3072
                && is_soa8_eligible(rg_t.format, rg_t.n, rg_t.k)
                && is_soa8_eligible(rd_t.format, rd_t.n, rd_t.k);
            if use_fused_rgrd {
                let (mut w_rg, mut y_rg, mut n_rg, mut c_rg) = (
                    rg_t.dev_ptr,
                    self.router_logits_ptr(),
                    rg_t.n as i32,
                    weight_fmt_to_sk(rg_t.format)? as i32,
                );
                let (mut w_rd, mut y_rd, mut n_rd, mut c_rd) = (
                    rd_t.dev_ptr,
                    z_in_dst,
                    rd_t.n as i32,
                    weight_fmt_to_sk(rd_t.format)? as i32,
                );
                let (mut pq12, mut pds4, mut k_i, mut m_i, mut hi_i) = (
                    self.d_q12.as_device_ptr(),
                    self.d_ds4.as_device_ptr(),
                    rg_t.k as i32,
                    sub_m as i32,
                    if hi { 1i32 } else { 0i32 },
                );
                let (func, grid_x) = if sub_m <= 4 {
                    (
                        &self.kernels.k_mlp_rg_rd_soa8_m4,
                        (rg_t.n / 4 + rd_t.n / 4) as u32,
                    )
                } else {
                    (
                        &self.kernels.k_mlp_rg_rd_soa8_r4_m8,
                        (rg_t.n / 4 + rd_t.n / 4) as u32,
                    )
                };
                // SAFETY: SoA8 router_gate/routed_down weights, Q8 scratch, and output slices cover sub_m rows.
                unsafe {
                    let mut gp: [*mut c_void; 13] = [
                        &mut w_rg as *mut _ as *mut c_void,
                        &mut y_rg as *mut _ as *mut c_void,
                        &mut n_rg as *mut _ as *mut c_void,
                        &mut c_rg as *mut _ as *mut c_void,
                        &mut w_rd as *mut _ as *mut c_void,
                        &mut y_rd as *mut _ as *mut c_void,
                        &mut n_rd as *mut _ as *mut c_void,
                        &mut c_rd as *mut _ as *mut c_void,
                        &mut pq12 as *mut _ as *mut c_void,
                        &mut pds4 as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut hi_i as *mut _ as *mut c_void,
                    ];
                    func.launch((grid_x, 1, 1), (128, 1, 1), 0, &self.stream, &mut gp)?;
                }
            } else {
                self.trunk_linear_prepared_t(
                    prep_mlp,
                    rg_t,
                    x_cur,
                    self.router_logits_ptr(),
                    sub_m,
                    hi,
                )?;
                self.trunk_linear_prepared_t(
                    prep_mlp,
                    rd_t,
                    x_cur,
                    z_in_dst,
                    sub_m,
                    hi,
                )?;
            }
            {
                let (mut plg, mut pb, mut pidx, mut pw) = (
                    self.router_logits_ptr(),
                    l.router_bias_ptr,
                    self.d_eids.as_device_ptr() + (sub0 * HY4_TOPK * 4) as u64,
                    self.d_ew.as_device_ptr() + (sub0 * HY4_TOPK * 4) as u64,
                );
                let (mut e_i, mut k_i, mut sc, mut m_i) =
                    (HY4_E as i32, HY4_TOPK as i32, cfg.routed_scale, sub_m as i32);
                // SAFETY: router logits, bias, d_eids, and d_ew cover sub_m tokens within allocated buffers.
                unsafe {
                    let mut a: [*mut c_void; 8] = [
                        &mut plg as *mut _ as *mut c_void,
                        &mut pb as *mut _ as *mut c_void,
                        &mut pidx as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut e_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut sc as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                    ];
                    if HY4_E <= 512 && HY4_TOPK <= 32 {
                        let (grid_x, block_x) = if sub_m == 1 {
                            (1u32, 32u32)
                        } else {
                            (sub_m.div_ceil(4) as u32, 128u32)
                        };
                        self.kernels.k_router_topk_warp.launch(
                            (grid_x, 1, 1),
                            (block_x, 1, 1),
                            0,
                            &self.stream,
                            &mut a,
                        )?;
                    } else {
                        self.kernels.k_router_topk.launch(
                            (sub_m as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut a,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    pub(in crate::gpu_runtime) fn launch_layer_part_b_shared(
        &self,
        il: usize,
        m: usize,
        hi: bool,
    ) -> Result<(), String> {
        self.launch_layer_part_b_shared_slice(il, 0, m, hi)
    }

    pub(in crate::gpu_runtime) fn launch_layer_part_b_shared_slice(
        &self,
        il: usize,
        sub0: usize,
        sub_m: usize,
        hi: bool,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let l = &self.layers[il];
        let sg = l
            .sh_gate
            .as_ref()
            .ok_or_else(|| format!("missing sh_gate on layer {il}"))?;
        let su = l
            .sh_up
            .as_ref()
            .ok_or_else(|| format!("missing sh_up on layer {il}"))?;
        let sd = l
            .sh_down
            .as_ref()
            .ok_or_else(|| format!("missing sh_down on layer {il}"))?;
        let x_cur = self.d_cur.as_device_ptr() + (sub0 * cfg.hidden * 4) as u64;
        let prep_sh = if sub0 == 0
            && sub_m <= 8
            && l.router_gate.is_some_and(|rg| rg.k == sg.k)
        {
            PreparedLinearInput::Q8G64
        } else {
            self.prepare_linear_input(x_cur, sub_m, sg.k, hi)?
        };
        let out_row_off = if sg.n > 0 {
            (sub_m * sg.k + sg.n - 1) / sg.n
        } else {
            0
        };
        let use_fused_sh_soa8 = sub_m <= 8
            && prep_sh == PreparedLinearInput::Q8G64
            && (sg.n & 63) == 0
            && is_soa8_eligible(sg.format, sg.n, sg.k)
            && is_soa8_eligible(su.format, su.n, su.k)
            && is_soa8_eligible(sd.format, sd.n, sd.k)
            && out_row_off * sg.n >= sub_m * sg.k
            && (out_row_off + sub_m) * sg.n * 2 <= self.d_q12.bytes()
            && (out_row_off + sub_m) * (sg.n / 64) * 16 <= self.d_ds4.bytes();
        if use_fused_sh_soa8 {
            self.launch_sh_gate_up_swiglu_q8_soa8(
                sg.dev_ptr,
                su.dev_ptr,
                sg.format,
                su.format,
                sg.n,
                sg.k,
                sub_m,
                out_row_off,
                hi,
            )?;
            self.launch_gemv_soa8_prepared_at(
                sd.dev_ptr,
                sd.format,
                sd.n,
                sd.k,
                self.d_f3m.as_device_ptr() + (sub0 * cfg.hidden * 4) as u64,
                sub_m,
                hi,
                out_row_off,
            )?;
        } else {
            self.trunk_linear_prepared_t(prep_sh, sg, x_cur, self.mlp_g_ptr(), sub_m, hi)?;
            self.trunk_linear_prepared_t(prep_sh, su, x_cur, self.mlp_u_ptr(), sub_m, hi)?;
            {
                let mut n_sw = (sub_m * HY4_D) as i32;
                let (mut pg, mut pu, mut ph) =
                    (self.mlp_g_ptr(), self.mlp_u_ptr(), self.mlp_h_ptr());
                // SAFETY: aliased mlp_{g,u,h} buffers hold at least sub_m * HY4_D elements.
                unsafe {
                    let mut a: [*mut c_void; 4] = [
                        &mut pg as *mut _ as *mut c_void,
                        &mut pu as *mut _ as *mut c_void,
                        &mut ph as *mut _ as *mut c_void,
                        &mut n_sw as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_swiglu_unclamped.launch(
                        (((sub_m * HY4_D + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            self.trunk_linear_t(
                sd,
                self.mlp_h_ptr(),
                self.d_f3m.as_device_ptr() + (sub0 * cfg.hidden * 4) as u64,
                sub_m,
                hi,
            )?;
        }
        if sub0 == 0 && sub_m <= 8 {
            self.quantize_q8_chunk(self.d_z_in.as_device_ptr(), HY4_D, sub_m, self.moe_hi)?;
        }
        Ok(())
    }

    pub(in crate::gpu_runtime) fn launch_layer_part_c_decode_graph(
        &self,
        il: usize,
        m: usize,
        hi: bool,
    ) -> Result<(), String> {
        let l_routed_up = self.layers[il]
            .routed_up
            .ok_or_else(|| format!("missing routed_up on layer {il}"))?;
        let l_comb_norm = self.layers[il].combine_norm_ptr;
        let use_q8 = m <= 8
            && l_routed_up.format != WeightFormat::F32
            && l_routed_up.k == HY4_D
            && m * HY4_D * 2 <= self.d_q12.bytes();
        self.launch_expert_accum_q8(
            self.d_z_cpu.as_device_ptr(),
            self.d_moe_pair_task.as_device_ptr(),
            if use_q8 {
                0u64
            } else {
                self.d_z_out.as_device_ptr()
            },
            m,
            HY4_TOPK,
            hi,
        )?;
        if use_q8 {
            self.launch_gemv_q8_prepared(
                l_routed_up.dev_ptr,
                l_routed_up.format,
                l_routed_up.n,
                l_routed_up.k,
                self.f2_ptr(),
                m,
                hi,
            )?;
        } else {
            self.trunk_linear_t(
                &l_routed_up,
                self.d_z_out.as_device_ptr(),
                self.f2_ptr(),
                m,
                hi,
            )?;
        }
        self.launch_hc_post_slice(
            self.f2_ptr(),
            self.d_f3m.as_device_ptr(),
            l_comb_norm,
            0,
            m,
        )
    }
}
