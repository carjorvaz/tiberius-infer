use std::ffi::c_void;
use std::sync::atomic::{fence, Ordering};
use std::time::Instant;

use ti_cuda::CudaStream;
use ti_format::gguf::GgmlType;

use crate::moe::DoorbellLayerSlot;
use crate::runtime::cuda_graphs::{
    DecodeGraphKey, PHASE_BATCH_SEGS_DOORBELL, PHASE_BATCH_SEGS_FULL_RES, PHASE_FLAG_DFLASH2_TAPS,
};
use crate::runtime::plan::{moe_grouped_chunk_grid_bound, MOE_GROUPED_TILE_M};
use crate::runtime::{
    hc_di_needs_q8, ty_to_embed_code, ty_uses_f32_act, BatchStepDesc, GdnBetaAlphaDev,
    GdnLayerDev, GdnQkvGateDev, MixerLayerDev, PleLayerDev, QsaLayerDev, Qwen4Runtime,
    Q8_1_BLOCK_BYTES, QSA_DECODE_MAX_SPLITS, QSA_TOPK_SAMPLE_STEP_SMEM_BYTES,
};
use crate::vcache::PcieAutoTracker;

use super::LogitsOutput;

impl Qwen4Runtime {
    pub(super) fn launch_seed_copy_to_step(&self, src_mapped_ptr: u64, stream: &CudaStream) -> Result<(), String> {
        {
            let mut dst = self.scratch.tok_ids.as_device_ptr();
            let mut src = src_mapped_ptr;
            let mut n = 1i32;
            let mut p = [
                &mut dst as *mut u64 as *mut c_void,
                &mut src as *mut u64 as *mut c_void,
                &mut n as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_copy_i32_from_mapped ABI.
            unsafe {
                self.k
                    .copy_i32_from_mapped
                    .launch((1, 1, 1), (32, 1, 1), 0, stream, &mut p)?;
            }
        }
        {
            let mut dst = self.doorbell.d_step.as_device_ptr();
            let mut src = src_mapped_ptr + 4;
            let mut n = 1i32;
            let mut p = [
                &mut dst as *mut u64 as *mut c_void,
                &mut src as *mut u64 as *mut c_void,
                &mut n as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_copy_i32_from_mapped ABI.
            unsafe {
                self.k
                    .copy_i32_from_mapped
                    .launch((1, 1, 1), (32, 1, 1), 0, stream, &mut p)
            }
        }
    }

    pub(super) fn launch_chain_continue_step(
        &self,
        prev_tok_prob_ptr: u64,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let mut prev = prev_tok_prob_ptr;
        let mut tids = self.scratch.tok_ids.as_device_ptr();
        let mut step = self.doorbell.d_step.as_device_ptr();
        let mut p = [
            &mut prev as *mut u64 as *mut c_void,
            &mut tids as *mut u64 as *mut c_void,
            &mut step as *mut u64 as *mut c_void,
        ];
        // SAFETY: Argument types match k_chain_continue_step ABI (0 B SMEM, 1 thread).
        unsafe {
            self.k
                .chain_continue_step
                .launch((1, 1, 1), (1, 1, 1), 0, stream, &mut p)
        }
    }

    pub(super) fn launch_pure_vram_seed_argmax_graph_body(
        &self,
        slot_id: usize,
        out_offset_bytes: u64,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_whole_token_graph_body_after_step(slot_id, false, stream)?;
        self.launch_argmax_top1_prob_to_mapped(
            self.scratch.logits.as_device_ptr(),
            self.doorbell.m_step.as_device_ptr() + out_offset_bytes,
            stream,
        )
    }

    pub(super) fn launch_pure_vram_continue_argmax_graph_body(
        &self,
        slot_id: usize,
        prev_out_offset_bytes: u64,
        next_out_offset_bytes: u64,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let m_step = self.doorbell.m_step.as_device_ptr();
        self.launch_chain_continue_step(m_step + prev_out_offset_bytes, stream)?;
        self.launch_whole_token_graph_body_after_step(slot_id, false, stream)?;
        self.launch_argmax_top1_prob_to_mapped(
            self.scratch.logits.as_device_ptr(),
            m_step + next_out_offset_bytes,
            stream,
        )
    }

    pub(super) fn launch_whole_token_graph_body(
        &self,
        slot_id: usize,
        doorbell_mode: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_seed_copy_to_step(self.doorbell.m_step.as_device_ptr(), stream)?;
        self.launch_whole_token_graph_body_after_step(slot_id, doorbell_mode, stream)
    }

    fn launch_whole_token_graph_body_after_step(
        &self,
        slot_id: usize,
        doorbell_mode: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let n_layer = self.layers.len();
        let d = self.cfg.n_embd;
        let hc_dim = self.cfg.hc_dim();
        let k_top = self.cfg.n_expert_used;
        let res_hc = self.scratch.res_hc.as_device_ptr();
        let xn_f32 = self.scratch.xn_f32.as_device_ptr();
        let xn_q8 = self.scratch.xn_q8.as_device_ptr();
        let mixed_f32 = self.scratch.mixed_f32.as_device_ptr();
        let mixed_q8 = self.scratch.mixed_q8.as_device_ptr();
        let hc_inj = self.scratch.hc_inj.as_device_ptr();
        let block_out = self.scratch.block_out.as_device_ptr();
        let d_step = self.doorbell.d_step.as_device_ptr();

        self.embed_tok_ids_dev_to_hc4(1, res_hc, stream)?;

        for il in 0..n_layer {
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
            if let Some(ple) = &self.layers[il].ple {
                if il > 0 {
                    self.launch_hc_combine_inplace(res_hc, block_out, hc_inj, 1, stream)?;
                    self.launch_hc_mean_tap_if_needed(il - 1, res_hc, 1, stream)?;
                }
                self.run_ple_layer_inner(ple, &[slot_id], true, res_hc, 1, false, false, stream)?;
                self.launch_hc_grouped_rmsnorm(
                    res_hc,
                    self.layers[il].hc_attn_norm.as_device_ptr(),
                    xn_f32,
                    attn_q8,
                    1,
                    stream,
                )?;
            } else if il == 0 {
                self.launch_hc_grouped_rmsnorm(
                    res_hc,
                    self.layers[il].hc_attn_norm.as_device_ptr(),
                    xn_f32,
                    attn_q8,
                    1,
                    stream,
                )?;
            } else {
                self.launch_hc_combine_grouped_rmsnorm(
                    res_hc,
                    block_out,
                    hc_inj,
                    self.layers[il].hc_attn_norm.as_device_ptr(),
                    xn_f32,
                    attn_q8,
                    1,
                    stream,
                )?;
                self.launch_hc_mean_tap_if_needed(il - 1, res_hc, 1, stream)?;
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
                stream,
            )?;

            match &self.layers[il].mixer {
                MixerLayerDev::Gdn(gdn) => {
                    self.run_gdn_decode(
                        gdn,
                        &[slot_id],
                        true,
                        mixed_f32,
                        mixed_q8,
                        block_out,
                        1,
                        stream,
                    )?;
                }
                MixerLayerDev::Qsa(qsa) => {
                    self.launch_qsa_qkv_proj(qsa, mixed_f32, mixed_q8, 1, stream)?;
                    self.run_qsa_pos_attn_step(qsa, slot_id, d_step, stream)?;
                    let attn_o = self.scratch.gdn_o.as_device_ptr();
                    let attn_o_q8 = self.scratch.gdn_o_q8.as_device_ptr();
                    self.launch_gemv(&qsa.attn_output, attn_o, attn_o_q8, block_out, 1, stream)?;
                }
            }

            self.launch_hc_combine_grouped_rmsnorm(
                res_hc,
                block_out,
                hc_inj,
                self.layers[il].hc_ffn_norm.as_device_ptr(),
                xn_f32,
                ffn_q8,
                1,
                stream,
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
                stream,
            )?;

            if !doorbell_mode {
                self.run_moe_full_resident_m1_gpu(
                    il,
                    &self.layers[il],
                    mixed_f32,
                    mixed_q8,
                    block_out,
                    false,
                    stream,
                )?;
                continue;
            }

            self.launch_moe_route(&self.layers[il], mixed_f32, mixed_q8, 1, stream)?;

            let desc_p = self.scratch.moe_desc.as_device_ptr();
            {
                let mut xp = mixed_f32;
                let mut ids = self.scratch.topk_ids.as_device_ptr();
                let mut wts = self.scratch.topk_wts.as_device_ptr();
                let mut gt = self.vcache.d_g_tables[il].as_device_ptr();
                let mut ut = self.vcache.d_u_tables[il].as_device_ptr();
                let mut dt = self.vcache.d_d_tables[il].as_device_ptr();
                let mut dp = desc_p;
                let mut xo = self.doorbell.m_x.as_device_ptr();
                let mut io = self.doorbell.m_ids.as_device_ptr();
                let mut wo = self.doorbell.m_wts.as_device_ptr();
                let mut seq = self.doorbell.m_seq.as_device_ptr();
                let mut di = d as i32;
                let mut ki = k_top as i32;
                let mut p = [
                    &mut xp as *mut u64 as *mut c_void,
                    &mut ids as *mut u64 as *mut c_void,
                    &mut wts as *mut u64 as *mut c_void,
                    &mut gt as *mut u64 as *mut c_void,
                    &mut ut as *mut u64 as *mut c_void,
                    &mut dt as *mut u64 as *mut c_void,
                    &mut dp as *mut u64 as *mut c_void,
                    &mut xo as *mut u64 as *mut c_void,
                    &mut io as *mut u64 as *mut c_void,
                    &mut wo as *mut u64 as *mut c_void,
                    &mut seq as *mut u64 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_doorbell_publish_res ABI.
                unsafe {
                    self.k
                        .doorbell_publish_res
                        .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }

            self.launch_shexp(&self.layers[il], mixed_f32, mixed_q8, 1, false, stream)?;
            self.scratch.block_out.memset_zero_async(0, d * 4, stream)?;

            let lay = self.vcache.layouts[il];
            self.launch_moe_topk_soa16(
                &lay,
                desc_p,
                mixed_q8,
                self.scratch.moe_mid_q8.as_device_ptr(),
                self.scratch.moe_tmp_down.as_device_ptr(),
                k_top,
                stream,
            )?;

            {
                let mut dst = block_out;
                let mut td = self.scratch.moe_tmp_down.as_device_ptr();
                let mut sh = self.scratch.shexp_out.as_device_ptr();
                let mut sc = self.scratch.shexp_gate_sc.as_device_ptr();
                let mut dp = desc_p;
                let mut n = d as i32;
                let mut p = [
                    &mut dst as *mut u64 as *mut c_void,
                    &mut td as *mut u64 as *mut c_void,
                    &mut sh as *mut u64 as *mut c_void,
                    &mut sc as *mut u64 as *mut c_void,
                    &mut dp as *mut u64 as *mut c_void,
                    &mut n as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_reduce_add_shexp_desc ABI.
                unsafe {
                    self.k.moe_reduce_add_shexp_desc.launch(
                        (((d + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            }

            {
                let mut flg = self.doorbell.m_flag.as_device_ptr();
                let mut seq = self.doorbell.m_seq.as_device_ptr();
                let mut p = [
                    &mut flg as *mut u64 as *mut c_void,
                    &mut seq as *mut u64 as *mut c_void,
                ];
                // SAFETY: Argument types match k_doorbell_wait ABI.
                unsafe {
                    self.k
                        .doorbell_wait
                        .launch((1, 1, 1), (1, 1, 1), 0, stream, &mut p)?;
                }
            }
            {
                let mut dst = block_out;
                let mut src_cpu = self.doorbell.m_out.as_device_ptr();
                let mut src_fetch = self.scratch.fetch_moe_out.as_device_ptr();
                let mut flg = self.doorbell.m_flag.as_device_ptr();
                let mut dp = desc_p;
                let mut di = d as i32;
                let mut ki = k_top as i32;
                let mut p = [
                    &mut dst as *mut u64 as *mut c_void,
                    &mut src_cpu as *mut u64 as *mut c_void,
                    &mut src_fetch as *mut u64 as *mut c_void,
                    &mut flg as *mut u64 as *mut c_void,
                    &mut dp as *mut u64 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_add_from_mapped_and_fetch_m1 ABI.
                unsafe {
                    self.k.add_from_mapped_and_fetch_m1.launch(
                        ((((d / 4) + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            }
        }

        self.launch_hc_combine_inplace(res_hc, block_out, hc_inj, 1, stream)?;
        if n_layer > 0 {
            self.launch_hc_mean_tap_if_needed(n_layer - 1, res_hc, 1, stream)?;
        }

        if let Some(mtp_head) = &self.mtp_head {
            mtp_head
                .h_flat_buf
                .copy_from_dev_async(0, res_hc, hc_dim * 4, stream)?;
        }

        self.launch_hc_head_mix(
            res_hc,
            self.output_hc_norm.as_device_ptr(),
            &self.output_hc_down,
            &self.output_hc_up,
            mixed_f32,
            mixed_q8,
            1,
            stream,
        )?;
        self.launch_gemv(
            &self.output_weight,
            mixed_f32,
            mixed_q8,
            self.scratch.logits.as_device_ptr(),
            1,
            stream,
        )
    }

    fn run_ple_layer_segs(
        &self,
        ple: &PleLayerDev,
        res_hc: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let hc_dim = self.cfg.hc_dim();
        let emb_f32 = self.scratch.ple_emb.as_device_ptr();
        let emb_q8 = self.scratch.ple_emb_q8.as_device_ptr();
        if !ty_uses_f32_act(ple.ple_key.ty) || !ty_uses_f32_act(ple.ple_value.ty) {
            self.launch_quantize_q8_1(emb_f32, emb_q8, m, d, stream)?;
        }
        self.launch_gemv(
            &ple.ple_key,
            emb_f32,
            emb_q8,
            self.scratch.qkv_buf.as_device_ptr(),
            m,
            stream,
        )?;
        self.launch_gemv(
            &ple.ple_value,
            emb_f32,
            emb_q8,
            self.scratch.ple_val.as_device_ptr(),
            m,
            stream,
        )?;
        let gated = self.scratch.xn_f32.as_device_ptr();
        let normed = self.scratch.hc_gate.as_device_ptr();
        {
            let mut kr = self.scratch.qkv_buf.as_device_ptr();
            let mut rh = res_hc;
            let mut pv = self.scratch.ple_val.as_device_ptr();
            let mut wk = ple.ple_norm_key.as_device_ptr();
            let mut wq = ple.ple_norm_query.as_device_ptr();
            let mut wc = ple.ple_norm_conv.as_device_ptr();
            let mut go = gated;
            let mut no = normed;
            let mut mi = m as i32;
            let mut di = d as i32;
            let mut hci = hc as i32;
            let mut eps = self.cfg.rms_eps;
            let mut params = [
                &mut kr as *mut u64 as *mut c_void,
                &mut rh as *mut u64 as *mut c_void,
                &mut pv as *mut u64 as *mut c_void,
                &mut wk as *mut u64 as *mut c_void,
                &mut wq as *mut u64 as *mut c_void,
                &mut wc as *mut u64 as *mut c_void,
                &mut go as *mut u64 as *mut c_void,
                &mut no as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut eps as *mut f32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_ple_norm_dot_gate ABI.
            unsafe {
                self.k.ple_norm_dot_gate.launch(
                    ((m * hc) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )?;
            }
        }
        let ps = ple.ple_slot;
        let grid_c = ((hc_dim + 255) / 256) as u32;
        let mut no = normed;
        let mut go = gated;
        let mut cw = ple.ple_conv1d.as_device_ptr();
        let mut sh = self.slot_ptrs.ple_conv[ps].as_device_ptr();
        let mut sr = self.slot_ptrs.ple_replay_normed[ps].as_device_ptr();
        let mut rh = res_hc;
        let mut desc = self.doorbell.d_batch_desc.as_device_ptr();
        let mut ch = hc_dim as i32;
        let mut params = [
            &mut no as *mut u64 as *mut c_void,
            &mut go as *mut u64 as *mut c_void,
            &mut cw as *mut u64 as *mut c_void,
            &mut sh as *mut u64 as *mut c_void,
            &mut sr as *mut u64 as *mut c_void,
            &mut rh as *mut u64 as *mut c_void,
            &mut desc as *mut u64 as *mut c_void,
            &mut ch as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_ple_dilated_conv_add_segs ABI.
        unsafe {
            self.k.ple_dilated_conv_add_segs.launch(
                (grid_c, m as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_gdn_segs(
        &self,
        gdn: &GdnLayerDev,
        x_f32: u64,
        x_q8: u64,
        out_f32: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let conv_ch = self.cfg.gdn_conv_ch();
        let val_dim = self.cfg.gdn_val_dim();
        let h_k = self.cfg.ssm_group_count;
        let h_v = self.cfg.ssm_time_step_rank;
        let gs = gdn.gdn_slot;
        let desc_p = self.doorbell.d_batch_desc.as_device_ptr();

        let (qkv_in_ptr, z_ptr) = match &gdn.qkv_gate {
            GdnQkvGateDev::Split { qkv, gate } => {
                let qp = self.scratch.qkv_buf.as_device_ptr();
                let zp = self.scratch.z_buf.as_device_ptr();
                self.launch_gemv(qkv, x_f32, x_q8, qp, m, stream)?;
                self.launch_gemv(gate, x_f32, x_q8, zp, m, stream)?;
                (qp, zp)
            }
            GdnQkvGateDev::Fused { qkv_gate } => {
                let raw = self.scratch.qkv_buf.as_device_ptr();
                self.launch_gemv(qkv_gate, x_f32, x_q8, raw, m, stream)?;
                if m == 1 {
                    (raw, raw + (conv_ch * 4) as u64)
                } else {
                    let q_dst = self.scratch.hc_gate.as_device_ptr();
                    let z_dst = self.scratch.z_buf.as_device_ptr();
                    self.launch_split_rows_f32(raw, q_dst, z_dst, m, conv_ch, val_dim, stream)?;
                    (q_dst, z_dst)
                }
            }
        };

        let (beta_raw_ptr, alpha_raw_ptr) = match &gdn.beta_alpha {
            GdnBetaAlphaDev::Split { beta, alpha } => {
                let bp = self.scratch.beta_raw.as_device_ptr();
                let ap = self.scratch.alpha_raw.as_device_ptr();
                self.launch_gemv(beta, x_f32, x_q8, bp, m, stream)?;
                self.launch_gemv(alpha, x_f32, x_q8, ap, m, stream)?;
                (bp, ap)
            }
            GdnBetaAlphaDev::Fused { beta_alpha } => {
                let raw = self.scratch.beta_alpha_raw.as_device_ptr();
                self.launch_gemv(beta_alpha, x_f32, x_q8, raw, m, stream)?;
                if m == 1 {
                    (raw, raw + (h_v * 4) as u64)
                } else {
                    let bp = self.scratch.beta_raw.as_device_ptr();
                    let ap = self.scratch.alpha_raw.as_device_ptr();
                    self.launch_split_rows_f32(raw, bp, ap, m, h_v, h_v, stream)?;
                    (bp, ap)
                }
            }
        };

        let qkv_silu = self.scratch.qkv_silu.as_device_ptr();
        let beta_p = self.scratch.beta.as_device_ptr();
        let g_p = self.scratch.g_decay.as_device_ptr();
        let gdn_o = self.scratch.gdn_o.as_device_ptr();
        let gdn_o_q8 = self.scratch.gdn_o_q8.as_device_ptr();

        {
            let grid_conv = ((conv_ch + 255) / 256) as u32;
            let mut qi = qkv_in_ptr;
            let mut cw = gdn.ssm_conv1d.as_device_ptr();
            let mut sc = self.slot_ptrs.gdn_conv[gs].as_device_ptr();
            let mut sr = self.slot_ptrs.gdn_replay_qkv[gs].as_device_ptr();
            let mut qo = qkv_silu;
            let mut dp = desc_p;
            let mut cc = conv_ch as i32;
            let mut p = [
                &mut qi as *mut u64 as *mut c_void,
                &mut cw as *mut u64 as *mut c_void,
                &mut sc as *mut u64 as *mut c_void,
                &mut sr as *mut u64 as *mut c_void,
                &mut qo as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_conv1d_silu_segs ABI.
            unsafe {
                self.k.gdn_conv1d_silu_segs.launch(
                    (grid_conv, m as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut br = beta_raw_ptr;
            let mut ar = alpha_raw_ptr;
            let mut sb = self.slot_ptrs.gdn_replay_beta[gs].as_device_ptr();
            let mut sa = self.slot_ptrs.gdn_replay_alpha[gs].as_device_ptr();
            let mut dp = desc_p;
            let mut hvi = h_v as i32;
            let mut p = [
                &mut br as *mut u64 as *mut c_void,
                &mut ar as *mut u64 as *mut c_void,
                &mut sb as *mut u64 as *mut c_void,
                &mut sa as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_save_gates_segs ABI.
            unsafe {
                self.k.gdn_save_gates_segs.launch(
                    (m as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut qs = qkv_silu;
            let mut br = beta_raw_ptr;
            let mut ar = alpha_raw_ptr;
            let mut db = gdn.ssm_dt_bias.as_device_ptr();
            let mut sa = gdn.ssm_a.as_device_ptr();
            let mut bo = beta_p;
            let mut go = g_p;
            let mut mi = m as i32;
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut cc = conv_ch as i32;
            let mut eps = self.cfg.rms_eps;
            let mut p = [
                &mut qs as *mut u64 as *mut c_void,
                &mut br as *mut u64 as *mut c_void,
                &mut ar as *mut u64 as *mut c_void,
                &mut db as *mut u64 as *mut c_void,
                &mut sa as *mut u64 as *mut c_void,
                &mut bo as *mut u64 as *mut c_void,
                &mut go as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hki as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
                &mut eps as *mut f32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_l2norm_qk_and_gates ABI.
            unsafe {
                self.k.gdn_l2norm_qk_and_gates.launch(
                    ((2 * h_k + 1) as u32, m as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut qs = qkv_silu;
            let mut bo = beta_p;
            let mut go = g_p;
            let mut ss = self.slot_ptrs.gdn_s[gs].as_device_ptr();
            let mut oo = gdn_o;
            let mut dp = desc_p;
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut cc = conv_ch as i32;
            let mut rm = 0i32;
            let mut p = [
                &mut qs as *mut u64 as *mut c_void,
                &mut bo as *mut u64 as *mut c_void,
                &mut go as *mut u64 as *mut c_void,
                &mut ss as *mut u64 as *mut c_void,
                &mut oo as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut hki as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
                &mut rm as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_window_verify_segs ABI.
            unsafe {
                self.k.gdn_window_verify_segs.launch(
                    ((h_v * 4) as u32, m as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut oi = gdn_o;
            let mut zi = z_ptr;
            let mut sn = gdn.ssm_norm.as_device_ptr();
            let mut yf = gdn_o;
            let mut yq = gdn_o_q8;
            let mut mi = m as i32;
            let mut hvi = h_v as i32;
            let mut eps = self.cfg.rms_eps;
            let mut p = [
                &mut oi as *mut u64 as *mut c_void,
                &mut zi as *mut u64 as *mut c_void,
                &mut sn as *mut u64 as *mut c_void,
                &mut yf as *mut u64 as *mut c_void,
                &mut yq as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut eps as *mut f32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_gated_rmsnorm_q8_1 ABI.
            unsafe {
                self.k.gdn_gated_rmsnorm_q8_1.launch(
                    ((m * h_v) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        self.launch_gemv(&gdn.ssm_out, gdn_o, gdn_o_q8, out_f32, m, stream)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_qsa_topk_part_segs(
        &self,
        scores_ptr: u64,
        out_cells_ptr: u64,
        desc_ptr: u64,
        m: usize,
        score_stride: usize,
        k_blk: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let max_blocks = ((self.max_ctx + 3) / 4).max(1024);
        let n_parts = ((max_blocks + 4095) / 4096).max(1);
        let half_wf16 = self.scratch.w_f16.bytes() / 2;
        let need_a = m * n_parts * k_blk * 8;
        if n_parts > 64 || need_a > half_wf16 {
            let mut sc = scores_ptr;
            let mut oc = out_cells_ptr;
            let mut dp = desc_ptr;
            let mut mi = m as i32;
            let mut ss = score_stride as i32;
            let mut kb = k_blk as i32;
            let mut p = [
                &mut sc as *mut u64 as *mut c_void,
                &mut oc as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ss as *mut i32 as *mut c_void,
                &mut kb as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_topk_sample_segs ABI.
            return unsafe {
                self.k.qsa_idx_topk_sample_segs.launch(
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    QSA_TOPK_SAMPLE_STEP_SMEM_BYTES,
                    stream,
                    &mut p,
                )
            };
        }
        let keys_a = self.scratch.w_f16.as_device_ptr();
        let keys_b = keys_a + half_wf16 as u64;
        {
            let mut sc = scores_ptr;
            let mut ck = keys_a;
            let mut dp = desc_ptr;
            let mut nq = m as i32;
            let mut nbf = 0i32;
            let mut ss = score_stride as i32;
            let mut np = n_parts as i32;
            let mut kb = k_blk as i32;
            let mut p = [
                &mut sc as *mut u64 as *mut c_void,
                &mut ck as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut nq as *mut i32 as *mut c_void,
                &mut nbf as *mut i32 as *mut c_void,
                &mut ss as *mut i32 as *mut c_void,
                &mut np as *mut i32 as *mut c_void,
                &mut kb as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_topk_part_s1 ABI.
            unsafe {
                self.k.qsa_idx_topk_part_s1.launch(
                    (n_parts as u32, m as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        if n_parts <= 8 {
            let mut ik = keys_a;
            let mut ok = 0u64;
            let mut ob = 0u64;
            let mut oc = out_cells_ptr;
            let mut dp = desc_ptr;
            let mut nq = m as i32;
            let mut nin = n_parts as i32;
            let mut nout = 1i32;
            let mut kb = k_blk as i32;
            let mut qfb = 4096i32;
            let mut p = [
                &mut ik as *mut u64 as *mut c_void,
                &mut ok as *mut u64 as *mut c_void,
                &mut ob as *mut u64 as *mut c_void,
                &mut oc as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut nq as *mut i32 as *mut c_void,
                &mut nin as *mut i32 as *mut c_void,
                &mut nout as *mut i32 as *mut c_void,
                &mut kb as *mut i32 as *mut c_void,
                &mut qfb as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_topk_part_merge ABI.
            unsafe {
                self.k.qsa_idx_topk_part_merge.launch(
                    (1, m as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )
            }
        } else {
            let n_g1 = (n_parts + 7) / 8;
            {
                let mut ik = keys_a;
                let mut ok = keys_b;
                let mut ob = 0u64;
                let mut oc = 0u64;
                let mut dp = desc_ptr;
                let mut nq = m as i32;
                let mut nin = n_parts as i32;
                let mut nout = n_g1 as i32;
                let mut kb = k_blk as i32;
                let mut qfb = 4096i32;
                let mut p = [
                    &mut ik as *mut u64 as *mut c_void,
                    &mut ok as *mut u64 as *mut c_void,
                    &mut ob as *mut u64 as *mut c_void,
                    &mut oc as *mut u64 as *mut c_void,
                    &mut dp as *mut u64 as *mut c_void,
                    &mut nq as *mut i32 as *mut c_void,
                    &mut nin as *mut i32 as *mut c_void,
                    &mut nout as *mut i32 as *mut c_void,
                    &mut kb as *mut i32 as *mut c_void,
                    &mut qfb as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_idx_topk_part_merge ABI.
                unsafe {
                    self.k.qsa_idx_topk_part_merge.launch(
                        (n_g1 as u32, m as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            }
            let mut ik = keys_b;
            let mut ok = 0u64;
            let mut ob = 0u64;
            let mut oc = out_cells_ptr;
            let mut dp = desc_ptr;
            let mut nq = m as i32;
            let mut nin = n_g1 as i32;
            let mut nout = 1i32;
            let mut kb = k_blk as i32;
            let mut qfb = 32_768i32;
            let mut p = [
                &mut ik as *mut u64 as *mut c_void,
                &mut ok as *mut u64 as *mut c_void,
                &mut ob as *mut u64 as *mut c_void,
                &mut oc as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut nq as *mut i32 as *mut c_void,
                &mut nin as *mut i32 as *mut c_void,
                &mut nout as *mut i32 as *mut c_void,
                &mut kb as *mut i32 as *mut c_void,
                &mut qfb as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_topk_part_merge ABI.
            unsafe {
                self.k.qsa_idx_topk_part_merge.launch(
                    (1, m as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_qsa_segs(
        &self,
        qsa: &QsaLayerDev,
        x_f32: u64,
        x_q8: u64,
        out_f32: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let h_q = self.cfg.n_head;
        let h_kv = self.cfg.n_head_kv;
        let head_d = self.cfg.n_embd_head_k;
        let qs = qsa.qsa_slot;
        let desc_p = self.doorbell.d_batch_desc.as_device_ptr();

        self.launch_qsa_qkv_proj(qsa, x_f32, x_q8, m, stream)?;

        let q_full = self.scratch.qkv_buf.as_device_ptr();
        let k_in = self.scratch.qsa_k.as_device_ptr();
        let v_in = self.scratch.qsa_v.as_device_ptr();
        let q_rot = self.scratch.qsa_q_rot.as_device_ptr();
        let gate = self.scratch.qsa_gate.as_device_ptr();
        let q_idx_raw = self.scratch.qsa_q_idx_raw.as_device_ptr();
        let k_idx_raw = self.scratch.qsa_k_idx_raw.as_device_ptr();
        let q_idx = self.scratch.qsa_q_idx.as_device_ptr();
        let kv_rot_i = if self.rt_cfg.kv_rot { 1i32 } else { 0i32 };

        {
            let mut qf = q_full;
            let mut ki = k_in;
            let mut vi = v_in;
            let mut qnw = qsa.attn_q_norm.as_device_ptr();
            let mut knw = qsa.attn_k_norm.as_device_ptr();
            let mut qo = q_rot;
            let mut go = gate;
            let mut sv = self.slot_ptrs.qsa_vram_kv[qs].as_device_ptr();
            let mut sh = self.slot_ptrs.qsa_host_kv[qs].as_device_ptr();
            let mut sp = self.slot_ptrs.qsa_page_table[qs].as_device_ptr();
            let mut dp = desc_p;
            let mut mi = m as i32;
            let mut hqi = h_q as i32;
            let mut hkvi = h_kv as i32;
            let mut hdi = head_d as i32;
            let mut nrot = self.cfg.n_rot as i32;
            let mut theta = self.cfg.rope_freq_base;
            let mut eps = self.cfg.rms_eps;
            let mut neox = 1i32;
            let mut kvr = kv_rot_i;
            let mut p = [
                &mut qf as *mut u64 as *mut c_void,
                &mut ki as *mut u64 as *mut c_void,
                &mut vi as *mut u64 as *mut c_void,
                &mut qnw as *mut u64 as *mut c_void,
                &mut knw as *mut u64 as *mut c_void,
                &mut qo as *mut u64 as *mut c_void,
                &mut go as *mut u64 as *mut c_void,
                &mut sv as *mut u64 as *mut c_void,
                &mut sh as *mut u64 as *mut c_void,
                &mut sp as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hqi as *mut i32 as *mut c_void,
                &mut hkvi as *mut i32 as *mut c_void,
                &mut hdi as *mut i32 as *mut c_void,
                &mut nrot as *mut i32 as *mut c_void,
                &mut theta as *mut f32 as *mut c_void,
                &mut eps as *mut f32 as *mut c_void,
                &mut neox as *mut i32 as *mut c_void,
                &mut kvr as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_prep_qkv_write_q8_segs ABI.
            unsafe {
                self.k.qsa_prep_qkv_write_q8_segs.launch(
                    ((h_q + h_kv) as u32, m as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut qir = q_idx_raw;
            let mut kir = k_idx_raw;
            let mut iqn = qsa.idx_q_norm.as_device_ptr();
            let mut ikn = qsa.idx_k_norm.as_device_ptr();
            let mut sring = self.slot_ptrs.qsa_idx_raw[qs].as_device_ptr();
            let mut spool = self.slot_ptrs.qsa_idx_pool[qs].as_device_ptr();
            let mut srep = self.slot_ptrs.qsa_replay_k_idx[qs].as_device_ptr();
            let mut qio = q_idx;
            let mut dp = desc_p;
            let mut mi = m as i32;
            let mut nrot = self.cfg.n_rot as i32;
            let mut theta = self.cfg.rope_freq_base;
            let mut eps = self.cfg.rms_eps;
            let mut neox = 1i32;
            let mut p = [
                &mut qir as *mut u64 as *mut c_void,
                &mut kir as *mut u64 as *mut c_void,
                &mut iqn as *mut u64 as *mut c_void,
                &mut ikn as *mut u64 as *mut c_void,
                &mut sring as *mut u64 as *mut c_void,
                &mut spool as *mut u64 as *mut c_void,
                &mut srep as *mut u64 as *mut c_void,
                &mut qio as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut nrot as *mut i32 as *mut c_void,
                &mut theta as *mut f32 as *mut c_void,
                &mut eps as *mut f32 as *mut c_void,
                &mut neox as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_prep_q_and_pool_k_segs ABI.
            unsafe {
                self.k.qsa_idx_prep_q_and_pool_k_segs.launch(
                    (5, m as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }

        let k_blk = (self.cfg.indexer_top_k / 4).min(512);
        let max_cells = k_blk * 4 + 3;
        let score_stride = ((self.max_ctx + 3) / 4).max(1024);
        let sc_a = self.scratch.qsa_idx_scores_a.as_device_ptr();
        let cells_p = self.scratch.qsa_cell_ids.as_device_ptr();
        {
            let mut qp = q_idx;
            let mut spool = self.slot_ptrs.qsa_idx_pool[qs].as_device_ptr();
            let mut so = sc_a;
            let mut dp = desc_p;
            let mut mi = m as i32;
            let mut ss = score_stride as i32;
            let mut p = [
                &mut qp as *mut u64 as *mut c_void,
                &mut spool as *mut u64 as *mut c_void,
                &mut so as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ss as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_score_blocks_segs ABI.
            unsafe {
                self.k.qsa_idx_score_blocks_segs.launch(
                    (128, m as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }

        self.launch_qsa_topk_part_segs(sc_a, cells_p, desc_p, m, score_stride, k_blk, stream)?;

        let split_cap = QSA_DECODE_MAX_SPLITS;
        let part_o = self.scratch.qsa_part_o.as_device_ptr();
        let part_ml = self.scratch.qsa_part_ml.as_device_ptr();
        {
            let mut qp = q_rot;
            let mut sv = self.slot_ptrs.qsa_vram_kv[qs].as_device_ptr();
            let mut sh = self.slot_ptrs.qsa_host_kv[qs].as_device_ptr();
            let mut sp = self.slot_ptrs.qsa_page_table[qs].as_device_ptr();
            let mut cp = cells_p;
            let mut dp = desc_p;
            let mut po = part_o;
            let mut pml = part_ml;
            let mut mi = m as i32;
            let mut hqi = h_q as i32;
            let mut hkvi = h_kv as i32;
            let mut nc = max_cells as i32;
            let mut sc = split_cap as i32;
            let mut p = [
                &mut qp as *mut u64 as *mut c_void,
                &mut sv as *mut u64 as *mut c_void,
                &mut sh as *mut u64 as *mut c_void,
                &mut sp as *mut u64 as *mut c_void,
                &mut cp as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut po as *mut u64 as *mut c_void,
                &mut pml as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hqi as *mut i32 as *mut c_void,
                &mut hkvi as *mut i32 as *mut c_void,
                &mut nc as *mut i32 as *mut c_void,
                &mut sc as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_decode_q8_gqa_splitk_profile ABI.
            unsafe {
                self.k.qsa_decode_q8_gqa_splitk_profile.launch(
                    (h_kv as u32, split_cap as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        let attn_o = self.scratch.gdn_o.as_device_ptr();
        let attn_o_q8 = if ty_uses_f32_act(qsa.attn_output.ty) {
            0u64
        } else {
            self.scratch.gdn_o_q8.as_device_ptr()
        };
        {
            let mut po = part_o;
            let mut pml = part_ml;
            let mut gp = gate;
            let mut dp = desc_p;
            let mut of = attn_o;
            let mut oq = attn_o_q8;
            let mut mi = m as i32;
            let mut hqi = h_q as i32;
            let mut sc = split_cap as i32;
            let mut kvr = kv_rot_i;
            let mut p = [
                &mut po as *mut u64 as *mut c_void,
                &mut pml as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut of as *mut u64 as *mut c_void,
                &mut oq as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hqi as *mut i32 as *mut c_void,
                &mut sc as *mut i32 as *mut c_void,
                &mut kvr as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_split_reduce_gate_q8_profile ABI.
            unsafe {
                self.k.qsa_split_reduce_gate_q8_profile.launch(
                    (h_q as u32, m as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        self.launch_gemv(&qsa.attn_output, attn_o, attn_o_q8, out_f32, m, stream)
    }

    fn launch_batch_segs_graph_body(
        &self,
        m: usize,
        doorbell_mode: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let n_layer = self.layers.len();
        let d = self.cfg.n_embd;
        let hc_dim = self.cfg.hc_dim();
        let k_top = self.cfg.n_expert_used;
        let res_hc = self.scratch.res_hc.as_device_ptr();
        let xn_f32 = self.scratch.xn_f32.as_device_ptr();
        let xn_q8 = self.scratch.xn_q8.as_device_ptr();
        let mixed_f32 = self.scratch.mixed_f32.as_device_ptr();
        let mixed_q8 = self.scratch.mixed_q8.as_device_ptr();
        let hc_inj = self.scratch.hc_inj.as_device_ptr();
        let block_out = self.scratch.block_out.as_device_ptr();
        self.launch_copy_batch_desc_to_dev(stream)?;
        let desc_p = self.doorbell.d_batch_desc.as_device_ptr();

        {
            let mut dst = self.scratch.tok_ids.as_device_ptr();
            let mut src = self.doorbell.m_batch_desc.as_device_ptr();
            let mut n = m as i32;
            let mut p = [
                &mut dst as *mut u64 as *mut c_void,
                &mut src as *mut u64 as *mut c_void,
                &mut n as *mut i32 as *mut c_void,
            ];
            // SAFETY: BatchStepDesc begins with tok_ids: [i32; 8]; matches k_copy_i32_from_mapped ABI.
            unsafe {
                self.k
                    .copy_i32_from_mapped
                    .launch((1, 1, 1), (32, 1, 1), 0, stream, &mut p)?;
            }
        }

        self.embed_tok_ids_dev_to_hc4(m, res_hc, stream)?;

        for il in 0..n_layer {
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
            if let Some(ple) = &self.layers[il].ple {
                if il > 0 {
                    self.launch_hc_combine_inplace(res_hc, block_out, hc_inj, m, stream)?;
                    self.launch_hc_mean_tap_if_needed(il - 1, res_hc, m, stream)?;
                }
                self.run_ple_layer_segs(ple, res_hc, m, stream)?;
                self.launch_hc_grouped_rmsnorm(
                    res_hc,
                    self.layers[il].hc_attn_norm.as_device_ptr(),
                    xn_f32,
                    attn_q8,
                    m,
                    stream,
                )?;
            } else if il == 0 {
                self.launch_hc_grouped_rmsnorm(
                    res_hc,
                    self.layers[il].hc_attn_norm.as_device_ptr(),
                    xn_f32,
                    attn_q8,
                    m,
                    stream,
                )?;
            } else {
                self.launch_hc_combine_grouped_rmsnorm(
                    res_hc,
                    block_out,
                    hc_inj,
                    self.layers[il].hc_attn_norm.as_device_ptr(),
                    xn_f32,
                    attn_q8,
                    m,
                    stream,
                )?;
                self.launch_hc_mean_tap_if_needed(il - 1, res_hc, m, stream)?;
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
                stream,
            )?;

            match &self.layers[il].mixer {
                MixerLayerDev::Gdn(gdn) => {
                    self.run_gdn_segs(gdn, mixed_f32, mixed_q8, block_out, m, stream)?;
                }
                MixerLayerDev::Qsa(qsa) => {
                    self.run_qsa_segs(qsa, mixed_f32, mixed_q8, block_out, m, stream)?;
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
                stream,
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
                stream,
            )?;

            if !doorbell_mode {
                self.run_moe_full_resident_mt_gpu(
                    il,
                    &self.layers[il],
                    mixed_f32,
                    mixed_q8,
                    block_out,
                    m,
                    false,
                    stream,
                )?;
                continue;
            }

            self.launch_moe_route(&self.layers[il], mixed_f32, mixed_q8, m, stream)?;
            let groups_p = self.scratch.moe_groups.as_device_ptr();
            {
                let mut xp = mixed_f32;
                let mut ids = self.scratch.topk_ids.as_device_ptr();
                let mut wts = self.scratch.topk_wts.as_device_ptr();
                let mut gt = self.vcache.d_g_tables[il].as_device_ptr();
                let mut ut = self.vcache.d_u_tables[il].as_device_ptr();
                let mut dt = self.vcache.d_d_tables[il].as_device_ptr();
                let mut gp = groups_p;
                let mut xo = self.doorbell.m_x.as_device_ptr();
                let mut io = self.doorbell.m_ids.as_device_ptr();
                let mut wo = self.doorbell.m_wts.as_device_ptr();
                let mut seq = self.doorbell.m_seq.as_device_ptr();
                let mut mi = m as i32;
                let mut di = d as i32;
                let mut ki = k_top as i32;
                let mut p = [
                    &mut xp as *mut u64 as *mut c_void,
                    &mut ids as *mut u64 as *mut c_void,
                    &mut wts as *mut u64 as *mut c_void,
                    &mut gt as *mut u64 as *mut c_void,
                    &mut ut as *mut u64 as *mut c_void,
                    &mut dt as *mut u64 as *mut c_void,
                    &mut gp as *mut u64 as *mut c_void,
                    &mut xo as *mut u64 as *mut c_void,
                    &mut io as *mut u64 as *mut c_void,
                    &mut wo as *mut u64 as *mut c_void,
                    &mut seq as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_doorbell_publish_res_mt ABI.
                unsafe {
                    self.k
                        .doorbell_publish_res_mt
                        .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }

            self.launch_shexp(&self.layers[il], mixed_f32, mixed_q8, m, false, stream)?;
            self.scratch
                .block_out
                .memset_zero_async(0, m * d * 4, stream)?;

            let lay = self.vcache.layouts[il];
            let tmp_dn = self.scratch.prefill_exp_dn.as_device_ptr();
            let grid_groups =
                moe_grouped_chunk_grid_bound(m * k_top, self.cfg.n_expert, MOE_GROUPED_TILE_M);
            self.launch_moe_grouped_soa16_raw(
                &lay,
                groups_p,
                mixed_q8,
                self.scratch.moe_mid_q8.as_device_ptr(),
                tmp_dn,
                grid_groups,
                -((m * k_top) as i32),
                stream,
            )?;
            self.launch_moe_grouped_reduce_add_shexp(
                block_out,
                tmp_dn,
                self.scratch.shexp_out.as_device_ptr(),
                self.scratch.shexp_gate_sc.as_device_ptr(),
                groups_p,
                -((m * k_top) as i32),
                m,
                stream,
            )?;

            {
                let mut flg = self.doorbell.m_flag.as_device_ptr();
                let mut seq = self.doorbell.m_seq.as_device_ptr();
                let mut p = [
                    &mut flg as *mut u64 as *mut c_void,
                    &mut seq as *mut u64 as *mut c_void,
                ];
                // SAFETY: Argument types match k_doorbell_wait ABI.
                unsafe {
                    self.k
                        .doorbell_wait
                        .launch((1, 1, 1), (1, 1, 1), 0, stream, &mut p)?;
                }
            }
            {
                let mut dst = block_out;
                let mut src_cpu = self.doorbell.m_out.as_device_ptr();
                let mut src_fetch = self.scratch.fetch_moe_out.as_device_ptr();
                let mut flg = self.doorbell.m_flag.as_device_ptr();
                let mut gp = groups_p;
                let mut si = (m * k_top) as i32;
                let mut tot = (m * d) as i32;
                let mut p = [
                    &mut dst as *mut u64 as *mut c_void,
                    &mut src_cpu as *mut u64 as *mut c_void,
                    &mut src_fetch as *mut u64 as *mut c_void,
                    &mut flg as *mut u64 as *mut c_void,
                    &mut gp as *mut u64 as *mut c_void,
                    &mut si as *mut i32 as *mut c_void,
                    &mut tot as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_add_from_mapped_and_fetch_mt ABI.
                unsafe {
                    self.k.add_from_mapped_and_fetch_mt.launch(
                        ((((m * d / 4) + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            }
        }

        self.launch_hc_combine_inplace(res_hc, block_out, hc_inj, m, stream)?;
        if n_layer > 0 {
            self.launch_hc_mean_tap_if_needed(n_layer - 1, res_hc, m, stream)?;
        }

        {
            let mut rh = res_hc;
            let mut sr = self.slot_ptrs.res_hc_after.as_device_ptr();
            let mut dp = desc_p;
            let mut hd = hc_dim as i32;
            let mut p = [
                &mut rh as *mut u64 as *mut c_void,
                &mut sr as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut hd as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_save_res_hc_segs ABI.
            unsafe {
                self.k.save_res_hc_segs.launch(
                    (((hc_dim + 255) / 256) as u32, m as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }

        if let Some(mtp_head) = &self.mtp_head {
            let last_off = ((m - 1) * hc_dim * 4) as u64;
            mtp_head
                .h_flat_buf
                .copy_from_dev_async(0, res_hc + last_off, hc_dim * 4, stream)?;
        }

        self.launch_hc_head_mix(
            res_hc,
            self.output_hc_norm.as_device_ptr(),
            &self.output_hc_down,
            &self.output_hc_up,
            mixed_f32,
            mixed_q8,
            m,
            stream,
        )?;
        self.launch_gemv(
            &self.output_weight,
            mixed_f32,
            mixed_q8,
            self.scratch.logits.as_device_ptr(),
            m,
            stream,
        )
    }

    pub(super) fn reset_doorbell_flags(&mut self) {
        let h_seq = self.doorbell.m_seq.as_mut_ptr() as *mut u32;
        let h_flag = self.doorbell.m_flag.as_mut_ptr() as *mut u32;
        // SAFETY: m_seq and m_flag are 64-byte mapped-pinned buffers idle before graph launch.
        unsafe {
            core::ptr::write_volatile(h_seq, 0);
            core::ptr::write_volatile(h_flag, 0);
            core::ptr::write_volatile(h_flag.add(1), 0);
            core::ptr::write_volatile(h_flag.add(2), 0);
            core::ptr::write_volatile(h_flag.add(3), 0);
        }
        fence(Ordering::SeqCst);
    }

    pub(super) fn run_doorbell_host_loop(&mut self, m: usize) -> Result<(), String> {
        let n_layer = self.layers.len();
        let d = self.cfg.n_embd;
        let k_top = self.cfg.n_expert_used;
        let k_len = m * k_top;
        let x_len = m * d;
        let x_q8_stride = (d / 32) * Q8_1_BLOCK_BYTES;
        let h_seq = self.doorbell.m_seq.as_ptr() as *const u32;
        let h_flag = self.doorbell.m_flag.as_mut_ptr() as *mut u32;
        let h_x = self.doorbell.m_x.as_ptr() as *const f32;
        let h_ids = self.doorbell.m_ids.as_ptr() as *const i32;
        let h_wts = self.doorbell.m_wts.as_ptr() as *const f32;
        let h_out = self.doorbell.m_out.as_mut_ptr() as *mut f32;

        let r4_active = self.cpu_moe.r4_store().is_some();
        let regime = PcieAutoTracker::regime_for_m(m);
        let allow_pcie_fetch = crate::config::doorbell_allow_pcie_fetch(
            self.rt_cfg.decode_pcie_auto,
            self.deterministic,
            m,
            r4_active,
            self.rt_cfg.doorbell_no_pcie_on_r4,
            self.vcache.pcie_auto.bus_share[regime],
        );

        self.dec_host_scratch.missed_by_layer.clear();
        let mut any_fetch = false;

        let loop_res: Result<(), String> = if !allow_pcie_fetch {
            let slot = DoorbellLayerSlot {
                h_seq,
                h_flag,
                h_x,
                h_ids,
                h_weights: h_wts,
                h_out,
                k_top,
                m_tokens: m,
            };
            let vcache = &mut self.vcache;
            let missed = &mut self.dec_host_scratch.missed_by_layer;
            let db_jobs = &mut self.dec_cpu_jobs;
            // SAFETY: Doorbell mapped-pinned buffers stay live until graph completes.
            let db_res = unsafe {
                self.cpu_moe.run_doorbell_token_loop_with_scratch(
                    self.cpu_pool,
                    n_layer,
                    &slot,
                    50_000,
                    db_jobs,
                    |il, ids, wts, jobs| {
                        for t in 0..m {
                            for k in 0..k_top {
                                let idx = t * k_top + k;
                                let eid_i32 = ids[idx];
                                if eid_i32 < 0 {
                                    continue;
                                }
                                let eid = eid_i32 as usize;
                                if vcache.lookup(il, eid).is_none() {
                                    let w = if idx < wts.len() { wts[idx] } else { 1.0 };
                                    jobs.push((t, eid, w));
                                    if !missed
                                        .iter()
                                        .rev()
                                        .take(k_len)
                                        .any(|&(l, e)| l == il && e == eid)
                                    {
                                        missed.push((il, eid));
                                    }
                                }
                            }
                        }
                        Ok(false)
                    },
                    |il| {
                        // SAFETY: h_flag[2] is set by GPU k_doorbell_wait on 30s timeout.
                        if core::ptr::read_volatile(h_flag.add(2)) != 0 {
                            return Err(format!("doorbell GPU watchdog timeout at layer {il}"));
                        }
                        Ok(())
                    },
                )
            };
            match db_res {
                Ok(db_stats) => {
                    self.stats.moe_cpu_us += db_stats.cpu_moe_us;
                    Ok(())
                }
                Err(e) => Err(e),
            }
        } else {
            let mixed_f32 = self.scratch.mixed_f32.as_device_ptr();
            let mixed_q8 = self.scratch.mixed_q8.as_device_ptr();
            let fetch_out = self.scratch.fetch_moe_out.as_device_ptr();

            (|| -> Result<(), String> {
                for il in 0..n_layer {
                    let want = (il as u32).wrapping_add(1);
                    loop {
                        // SAFETY: h_seq and h_flag are live mapped-pinned doorbell buffers.
                        let cur = unsafe { core::ptr::read_volatile(h_seq) };
                        if cur >= want {
                            break;
                        }
                        // SAFETY: h_flag[2] is set by GPU k_doorbell_wait on 30s timeout.
                        if unsafe { core::ptr::read_volatile(h_flag.add(2)) } != 0 {
                            return Err(format!("doorbell GPU watchdog timeout at layer {il}"));
                        }
                        core::hint::spin_loop();
                    }
                    fence(Ordering::Acquire);

                    // SAFETY: GPU published k_len entries before incrementing m_seq >= want.
                    let ids = unsafe { core::slice::from_raw_parts(h_ids, k_len) };
                    // SAFETY: GPU published k_len entries before incrementing m_seq >= want.
                    let wts = unsafe { core::slice::from_raw_parts(h_wts, k_len) };

                    self.dec_host_scratch.miss_sorted.clear();
                    self.dec_host_scratch.miss_spans.clear();
                    for t in 0..m {
                        for k in 0..k_top {
                            let idx = t * k_top + k;
                            let eid_i32 = ids[idx];
                            if eid_i32 < 0 {
                                continue;
                            }
                            let eid = eid_i32 as usize;
                            if self.vcache.lookup(il, eid).is_none() {
                                self.dec_host_scratch.miss_sorted.push((eid, t, wts[idx]));
                                if !self
                                    .dec_host_scratch
                                    .missed_by_layer
                                    .iter()
                                    .rev()
                                    .take(k_len)
                                    .any(|&(l, e)| l == il && e == eid)
                                {
                                    self.dec_host_scratch.missed_by_layer.push((il, eid));
                                }
                            }
                        }
                    }

                    let mut fetch_used = false;
                    if !self.dec_host_scratch.miss_sorted.is_empty() {
                        self.dec_host_scratch
                            .miss_sorted
                            .sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                        let n_sorted = self.dec_host_scratch.miss_sorted.len();
                        let mut run_start = 0usize;
                        while run_start < n_sorted {
                            let eid = self.dec_host_scratch.miss_sorted[run_start].0;
                            let mut run_end = run_start + 1;
                            while run_end < n_sorted
                                && self.dec_host_scratch.miss_sorted[run_end].0 == eid
                            {
                                run_end += 1;
                            }
                            self.dec_host_scratch.miss_spans.push((
                                eid,
                                run_start,
                                run_end - run_start,
                            ));
                            run_start = run_end;
                        }
                        self.dec_host_scratch
                            .miss_spans
                            .sort_unstable_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
                        let shared_cnt = self
                            .dec_host_scratch
                            .miss_spans
                            .iter()
                            .take_while(|s| s.2 >= 2)
                            .count();
                        let n_pcie = self.vcache.pcie_auto.pcie_miss_count_for_m(
                            m,
                            shared_cnt,
                            true,
                        );
                        let take_pcie =
                            if n_pcie > 0 && n_pcie < self.dec_host_scratch.miss_spans.len() {
                                n_pcie.min(shared_cnt)
                            } else {
                                0
                            };

                        self.dec_cpu_jobs.clear();
                        for &(_, start, len) in &self.dec_host_scratch.miss_spans[take_pcie..] {
                            for &(eid, t, w) in
                                &self.dec_host_scratch.miss_sorted[start..start + len]
                            {
                                self.dec_cpu_jobs.push((t, eid, w));
                            }
                        }

                        // SAFETY: h_out is exclusively owned by host until m_flag[0] = want.
                        let out = unsafe { core::slice::from_raw_parts_mut(h_out, x_len) };
                        // SAFETY: GPU wrote h_x before publishing m_seq >= want.
                        let x = unsafe { core::slice::from_raw_parts(h_x, x_len) };

                        if take_pcie > 0 && !self.dec_cpu_jobs.is_empty() {
                            fetch_used = true;
                            any_fetch = true;
                            let lay = self.vcache.layouts[il];
                            let lyr = self.cpu_moe.layers[il];
                            let r4_store = self.cpu_moe.r4_store();
                            let t_cpu = Instant::now();
                            // SAFETY: x, dec_cpu_jobs, and out remain live until finish_bg below.
                            unsafe {
                                self.cpu_moe.launch_layer_batch_bg(
                                    self.cpu_pool,
                                    il,
                                    x,
                                    m,
                                    &self.dec_cpu_jobs,
                                    out,
                                );
                            }
                            let stage_res: Result<(), String> = (|| {
                                let dax_ok = self.rt_cfg.dax_dma
                                    && r4_store.is_none()
                                    && self.dax_window.ensure_layer_pinned(
                                        &self.ctx,
                                        &lyr,
                                        self.cfg.n_expert,
                                    );
                                self.scratch.fetch_moe_out.memset_zero_async(
                                    0,
                                    m * d * 4,
                                    &self.stream_fetch,
                                )?;
                                let mut idx = 0usize;
                                while idx < take_pcie {
                                    if dax_ok {
                                        let (eid, span_start, span_len) =
                                            self.dec_host_scratch.miss_spans[idx];
                                        let (si, ring_ptrs) =
                                            self.vcache.dma_ring.stage_expert_direct_dax(
                                                &lyr,
                                                &lay,
                                                eid,
                                                &self.stream_dma,
                                            )?;
                                        self.stream_fetch.wait_event(
                                            &self.vcache.dma_ring.dma_done_events[si],
                                        )?;
                                        for s_idx in span_start..span_start + span_len {
                                            let (_, t, w) =
                                                self.dec_host_scratch.miss_sorted[s_idx];
                                            self.launch_moe_raw_fetch_single_add(
                                                &lay,
                                                ring_ptrs,
                                                w,
                                                mixed_f32 + (t * d * 4) as u64,
                                                mixed_q8 + (t * x_q8_stride) as u64,
                                                fetch_out + (t * d * 4) as u64,
                                                &self.stream_fetch,
                                            )?;
                                        }
                                        self.vcache
                                            .dma_ring
                                            .mark_ring_slot_done(si, &self.stream_fetch)?;
                                        idx += 1;
                                    } else {
                                        let take = (take_pcie - idx).min(3);
                                        let mut eids = [0usize; 3];
                                        for j in 0..take {
                                            eids[j] = self.dec_host_scratch.miss_spans[idx + j].0;
                                        }
                                        self.dec_host_scratch.dma_batch_buf.clear();
                                        self.vcache.dma_ring.stage_experts_batch_r4(
                                            il,
                                            &lyr,
                                            &lay,
                                            &eids[..take],
                                            &self.stream_dma,
                                            r4_store.as_ref(),
                                            None,
                                            &mut self.dec_host_scratch.dma_batch_buf,
                                        )?;
                                        for j in 0..take {
                                            let (si, ring_ptrs) =
                                                self.dec_host_scratch.dma_batch_buf[j];
                                            let (_, span_start, span_len) =
                                                self.dec_host_scratch.miss_spans[idx + j];
                                            self.stream_fetch.wait_event(
                                                &self.vcache.dma_ring.dma_done_events[si],
                                            )?;
                                            for s_idx in span_start..span_start + span_len {
                                                let (_, t, w) =
                                                    self.dec_host_scratch.miss_sorted[s_idx];
                                                self.launch_moe_raw_fetch_single_add(
                                                    &lay,
                                                    ring_ptrs,
                                                    w,
                                                    mixed_f32 + (t * d * 4) as u64,
                                                    mixed_q8 + (t * x_q8_stride) as u64,
                                                    fetch_out + (t * d * 4) as u64,
                                                    &self.stream_fetch,
                                                )?;
                                            }
                                            self.vcache
                                                .dma_ring
                                                .mark_ring_slot_done(si, &self.stream_fetch)?;
                                        }
                                        idx += take;
                                    }
                                }
                                self.ev_fetch_done.record(&self.stream_fetch)
                            })();
                            self.cpu_moe.finish_bg(self.cpu_pool);
                            self.stats.moe_cpu_us += t_cpu.elapsed().as_micros() as u64;
                            stage_res?;

                            let fetch_first = self.ev_fetch_done.query()?;
                            self.vcache.pcie_auto.observe_fetch_race(m, fetch_first);
                            if !fetch_first {
                                self.ev_fetch_done.synchronize()?;
                            }
                        } else if !self.dec_cpu_jobs.is_empty() {
                            let t_cpu = Instant::now();
                            self.cpu_moe.eval_layer_batch(
                                self.cpu_pool,
                                il,
                                x,
                                m,
                                &self.dec_cpu_jobs,
                                out,
                            );
                            self.stats.moe_cpu_us += t_cpu.elapsed().as_micros() as u64;
                        }
                    }

                    // SAFETY: h_flag[3] signals fetch_moe_out participation before releasing h_flag[0].
                    unsafe {
                        core::ptr::write_volatile(
                            h_flag.add(3),
                            if fetch_used { 1u32 } else { 0u32 },
                        );
                    }
                    fence(Ordering::Release);
                    // SAFETY: h_flag[0] wakes GPU k_doorbell_wait for layer il.
                    unsafe {
                        core::ptr::write_volatile(h_flag, want);
                    }
                }
                Ok(())
            })()
        };

        if let Err(e) = loop_res {
            // SAFETY: h_flag[1] = 1 aborts GPU k_doorbell_wait cleanly on host error.
            unsafe {
                core::ptr::write_volatile(h_flag.add(1), 1u32);
            }
            fence(Ordering::Release);
            let _ = self.stream_compute.synchronize();
            return Err(e);
        }

        if self.vcache.can_h2d_promote_this_token()
            && !self.dec_host_scratch.missed_by_layer.is_empty()
        {
            let r4_store = self.cpu_moe.r4_store();
            let r4_pinned = r4_store
                .as_deref()
                .is_some_and(crate::repack_r4::R4ExpertStore::is_cuda_host_registered);
            let overlap_r4 = self.rt_cfg.vcache_unblock_layers && !any_fetch && r4_pinned;
            if !overlap_r4 {
                self.stream_dma.wait_event(&self.ev_compute_done)?;
            }
            if any_fetch {
                self.stream_dma.wait_event(&self.ev_fetch_done)?;
            }
            let k_ref = &self.k;
            let d_dim = self.cfg.n_embd;
            let ff_dim = self.cfg.n_ff_exp;
            let n_miss = self.dec_host_scratch.missed_by_layer.len();
            let start_idx = if self.rt_cfg.vcache_unblock_layers {
                let cursor = self.vcache.promote_layer_cursor();
                self.dec_host_scratch
                    .missed_by_layer
                    .iter()
                    .position(|&(il, _)| il >= cursor)
                    .unwrap_or(0)
            } else {
                0
            };
            for off in 0..n_miss {
                if !self.vcache.can_h2d_promote_this_token() {
                    break;
                }
                let (il, eid) = self.dec_host_scratch.missed_by_layer[(start_idx + off) % n_miss];
                let lyr = self.cpu_moe.layers[il];
                let _ = self.vcache.maybe_promote_r4(
                    il,
                    eid,
                    &lyr,
                    r4_store.as_deref(),
                    &self.stream_dma,
                    |_il, ptrs, l, st| {
                        Self::repack_expert_slot_soa16(k_ref, d_dim, ff_dim, ptrs, l, st)
                    },
                    |_il, src_r4, dst_soa, l, st| {
                        Self::repack_expert_slot_r4_to_soa16(
                            k_ref, d_dim, ff_dim, src_r4, dst_soa, l, st,
                        )
                    },
                )?;
            }
            self.has_pending_promote = self.vcache.has_pending_promotes();
        }
        Ok(())
    }

    pub(super) fn launch_mtp_draft_graph_body(
        &self,
        slot_id: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let mh = self
            .mtp_head
            .as_ref()
            .ok_or_else(|| "launch_mtp_draft_graph_body requires mtp_head".to_string())?;
        let blk = self
            .mtp_block
            .as_ref()
            .ok_or_else(|| "launch_mtp_draft_graph_body requires mtp_block".to_string())?;
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let hc_dim = self.cfg.hc_dim();
        let hc_lr = self.cfg.hc_low_rank;
        let ty_code = ty_to_embed_code(self.token_embd.ty)
            .ok_or_else(|| format!("unsupported token_embd quant {:?}", self.token_embd.ty))?;

        let m_step = self.doorbell.m_step.as_device_ptr();
        let d_step = self.doorbell.d_step.as_device_ptr();
        {
            let mut dst = self.scratch.tok_ids.as_device_ptr();
            let mut src = m_step;
            let mut n = 1i32;
            let mut p = [
                &mut dst as *mut u64 as *mut c_void,
                &mut src as *mut u64 as *mut c_void,
                &mut n as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_copy_i32_from_mapped ABI.
            unsafe {
                self.k
                    .copy_i32_from_mapped
                    .launch((1, 1, 1), (32, 1, 1), 0, stream, &mut p)?;
            }
        }
        {
            let mut dst = d_step;
            let mut src = m_step + 4;
            let mut n = 1i32;
            let mut p = [
                &mut dst as *mut u64 as *mut c_void,
                &mut src as *mut u64 as *mut c_void,
                &mut n as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_copy_i32_from_mapped ABI.
            unsafe {
                self.k
                    .copy_i32_from_mapped
                    .launch((1, 1, 1), (32, 1, 1), 0, stream, &mut p)?;
            }
        }

        let h_cur_ptr = self.scratch.res_hc.as_device_ptr();
        let mtp_res_p = mh.mtp_res_hc.as_device_ptr();
        let mtp_emb_p = mh.mtp_tok_emb.as_device_ptr();
        let eh_p = mh.eh_buf.as_device_ptr();
        let eh_q8_p = mh.eh_q8_buf.as_device_ptr();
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
            // SAFETY: Argument types match k_embed_gather_rows_f32 ABI.
            unsafe {
                self.k.embed_gather_rows_f32.launch(
                    (((d + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut hf = h_cur_ptr;
            let mut te = mtp_emb_p;
            let mut wh = mh.hnorm.as_device_ptr();
            let mut we = mh.enorm.as_device_ptr();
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
                self.k
                    .mtp_prep_eh
                    .launch((2, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }
        if !ty_uses_f32_act(mh.eh_proj_ty) {
            self.launch_quantize_q8_1(eh_p, eh_q8_p, hc, 2 * d, stream)?;
        }
        self.launch_gemv_raw(
            mh.eh_proj_buf.as_device_ptr(),
            mh.eh_proj_ty,
            mh.eh_proj_soa,
            eh_p,
            eh_q8_p,
            mtp_res_p,
            hc,
            d,
            2 * d,
            stream,
        )?;

        let xn_f32 = self.scratch.xn_f32.as_device_ptr();
        let xn_q8 = self.scratch.xn_q8.as_device_ptr();
        let mixed_f32 = self.scratch.mixed_f32.as_device_ptr();
        let mixed_q8 = self.scratch.mixed_q8.as_device_ptr();
        let hc_inj = self.scratch.hc_inj.as_device_ptr();
        let block_out = self.scratch.block_out.as_device_ptr();
        let attn_q8 = if hc_di_needs_q8(&blk.hc_attn_di) {
            xn_q8
        } else {
            0u64
        };
        let ffn_q8 = if hc_di_needs_q8(&blk.hc_ffn_di) {
            xn_q8
        } else {
            0u64
        };

        self.launch_hc_grouped_rmsnorm(
            mtp_res_p,
            blk.hc_attn_norm.as_device_ptr(),
            xn_f32,
            attn_q8,
            1,
            stream,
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
            stream,
        )?;
        match &blk.mixer {
            MixerLayerDev::Qsa(qsa) => {
                self.launch_qsa_qkv_proj(qsa, mixed_f32, mixed_q8, 1, stream)?;
                self.run_qsa_pos_attn_step(qsa, slot_id, d_step, stream)?;
                let attn_o = self.scratch.gdn_o.as_device_ptr();
                let attn_o_q8 = self.scratch.gdn_o_q8.as_device_ptr();
                self.launch_gemv(&qsa.attn_output, attn_o, attn_o_q8, block_out, 1, stream)?;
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
                    stream,
                )?;
            }
        }
        self.launch_hc_combine_grouped_rmsnorm(
            mtp_res_p,
            block_out,
            hc_inj,
            blk.hc_ffn_norm.as_device_ptr(),
            xn_f32,
            ffn_q8,
            1,
            stream,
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
            stream,
        )?;
        self.run_moe_full_resident_m1_gpu(
            mh.layer,
            blk,
            mixed_f32,
            mixed_q8,
            block_out,
            false,
            stream,
        )?;
        self.launch_hc_combine_inplace(mtp_res_p, block_out, hc_inj, 1, stream)?;
        self.scratch
            .res_hc
            .copy_from_dev_async(0, mtp_res_p, hc_dim * 4, stream)?;

        let head_norm_q8 = if ty_uses_f32_act(mh.hc_head_down_ty) {
            0u64
        } else {
            xn_q8
        };
        self.launch_hc_grouped_rmsnorm(
            mtp_res_p,
            mh.hc_head_norm.as_device_ptr(),
            xn_f32,
            head_norm_q8,
            1,
            stream,
        )?;
        let raw_lo = self.scratch.hc_lo_inj.as_device_ptr();
        let lo_f32 = self.scratch.hc_lo_f32.as_device_ptr();
        let lo_q8 = self.scratch.hc_lo_q8.as_device_ptr();
        let fused_head_done = self.try_launch_hc_down_silu_m1(
            mh.hc_head_down_buf.as_device_ptr(),
            mh.hc_head_down_ty,
            mh.hc_head_down_soa,
            hc_lr,
            None,
            xn_f32,
            xn_q8,
            lo_f32,
            0,
            stream,
        )?;
        if !fused_head_done {
            self.launch_gemv_raw(
                mh.hc_head_down_buf.as_device_ptr(),
                mh.hc_head_down_ty,
                mh.hc_head_down_soa,
                xn_f32,
                xn_q8,
                raw_lo,
                1,
                hc_lr,
                hc_dim,
                stream,
            )?;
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
                    stream,
                    &mut p,
                )?;
            }
        }
        if hc <= 4 && hc_lr <= 512 && mh.hc_head_up_ty == GgmlType::BF16 {
            let nb32 = (d / 32) as u32;
            let mut wp = mh.hc_head_up_buf.as_device_ptr();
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
            // SAFETY: Argument types match k_hc_up_mix_bf16_q8_1_m1 ABI.
            unsafe {
                self.k
                    .hc_up_mix_bf16_q8_1_m1
                    .launch((nb32, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        } else if hc <= 4
            && hc_lr <= 512
            && mh.hc_head_up_ty == GgmlType::Q8_0
            && mh.hc_head_up_soa
            && (hc_lr & 31) == 0
        {
            let nb32 = (d / 32) as u32;
            let mut wp = mh.hc_head_up_buf.as_device_ptr();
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
                self.k
                    .hc_up_mix_q8_0_q8_1_m1
                    .launch((nb32, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        } else {
            if !ty_uses_f32_act(mh.hc_head_up_ty) {
                self.launch_quantize_q8_1(lo_f32, lo_q8, 1, hc_lr, stream)?;
            }
            let gate_p = self.scratch.hc_gate.as_device_ptr();
            self.launch_gemv_raw(
                mh.hc_head_up_buf.as_device_ptr(),
                mh.hc_head_up_ty,
                mh.hc_head_up_soa,
                lo_f32,
                lo_q8,
                gate_p,
                1,
                hc_dim,
                hc_lr,
                stream,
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
                    stream,
                    &mut p,
                )?;
            }
        }
        let lp = self.scratch.logits.as_device_ptr();
        self.launch_gemv(&self.output_weight, mixed_f32, mixed_q8, lp, 1, stream)?;
        self.launch_argmax_top1_prob_to_mapped(lp, m_step + 56, stream)
    }

    pub(super) fn write_batch_step_desc(&mut self, desc: BatchStepDesc) {
        // SAFETY: m_batch_desc is page-aligned mapped-pinned memory sized for BatchStepDesc.
        unsafe {
            core::ptr::write_volatile(
                self.doorbell.m_batch_desc.as_mut_ptr() as *mut BatchStepDesc,
                desc,
            );
        }
        fence(Ordering::SeqCst);
    }

    pub(super) fn run_batch_segs_forward(
        &mut self,
        desc: BatchStepDesc,
        m: usize,
        has_ple_prefetched: bool,
        compact: bool,
    ) -> Result<LogitsOutput, String> {
        let doorbell_mode = !self.vcache.full_resident;
        self.vcache.sync_device_tables(&self.stream_compute)?;
        if has_ple_prefetched {
            self.stream_compute.wait_event(&self.ev_engram_done)?;
        }
        self.write_batch_step_desc(desc);
        if doorbell_mode {
            self.reset_doorbell_flags();
        }

        if self.rt_cfg.use_cuda_graphs {
            let base_phase = if doorbell_mode {
                PHASE_BATCH_SEGS_DOORBELL
            } else {
                PHASE_BATCH_SEGS_FULL_RES
            };
            let phase = base_phase
                | if self.capture_dflash2_taps {
                    PHASE_FLAG_DFLASH2_TAPS
                } else {
                    0
                };
            let key = DecodeGraphKey {
                slot_id: 0,
                layer: 0,
                phase,
                batch_m: m,
            };
            if let Some(exec) = self.graphs.get(&key) {
                exec.launch(&self.stream_compute)?;
                self.stats.graph_launches += 1;
            } else {
                self.stream_compute.begin_capture()?;
                let cap_res =
                    self.launch_batch_segs_graph_body(m, doorbell_mode, &self.stream_compute);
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
            self.launch_batch_segs_graph_body(m, doorbell_mode, &self.stream_compute)?;
        }

        self.ev_compute_done.record(&self.stream_compute)?;
        let n_logits = m * self.vocab_size;
        if compact {
            self.launch_compact_logits_topk64_z(m, &self.stream_compute)?;
        } else {
            let h_sl = self.scratch.h_logits.as_mut_slice();
            // SAFETY: h_logits is page-aligned pinned memory holding >= DECODE_BATCH_MAX * vocab_size f32 elements.
            let dst = unsafe {
                core::slice::from_raw_parts_mut(h_sl.as_mut_ptr() as *mut f32, n_logits)
            };
            self.scratch
                .logits
                .download_at_async(0, dst, &self.stream_compute)?;
        }

        if doorbell_mode {
            self.run_doorbell_host_loop(m)?;
        }

        self.stream_compute.synchronize()?;
        self.last_logits_m = m;
        if compact {
            Ok(LogitsOutput::Compact(self.read_compact_logits_wire(m)))
        } else {
            let h_sl = self.scratch.h_logits.as_slice();
            // SAFETY: h_logits holds n_logits valid f32 logits after stream_compute synchronization.
            let src = unsafe { core::slice::from_raw_parts(h_sl.as_ptr() as *const f32, n_logits) };
            Ok(LogitsOutput::Full(src.to_vec()))
        }
    }

}
