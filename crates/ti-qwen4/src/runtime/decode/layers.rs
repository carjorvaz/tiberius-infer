use std::ffi::c_void;
use std::time::Instant;

use ti_cuda::CudaStream;

use crate::ple::{ple_hash_histories, ple_hash_sequence};
use crate::runtime::{
    ty_to_embed_code, ty_uses_f32_act, GdnBetaAlphaDev, GdnLayerDev, GdnQkvGateDev, PleLayerDev,
    QsaLayerDev, Qwen4Runtime, DECODE_BATCH_MAX, Q8_1_BLOCK_BYTES, QSA_DECODE_MAX_SPLITS,
    QSA_TOPK_MAX_CELLS, QSA_TOPK_SAMPLE_STEP_SMEM_BYTES,
};
use crate::state::SPEC_SHADOW_MAX_M;

impl Qwen4Runtime {
    pub(crate) fn embed_tok_ids_dev_to_hc4(
        &self,
        m: usize,
        dst_res_hc: u64,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let ty_code = ty_to_embed_code(self.token_embd.ty)
            .ok_or_else(|| format!("unsupported token_embd quant {:?}", self.token_embd.ty))?;

        let out_ptr = if hc == 1 {
            dst_res_hc
        } else {
            self.scratch.tok_emb.as_device_ptr()
        };
        {
            let mut tbl = self.token_embd.dptr();
            let mut ids = self.scratch.tok_ids.as_device_ptr();
            let mut out = out_ptr;
            let mut mi = m as i32;
            let mut di = d as i32;
            let mut tc = ty_code;
            let mut params = [
                &mut tbl as *mut u64 as *mut c_void,
                &mut ids as *mut u64 as *mut c_void,
                &mut out as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
                &mut tc as *mut i32 as *mut c_void,
            ];
            let grid_x = ((d + 255) / 256) as u32;
            // SAFETY: Argument types match k_embed_gather_rows_f32(W, tok_ids, out, M, D, ggml_ty) ABI.
            unsafe {
                self.k.embed_gather_rows_f32.launch(
                    (grid_x, m as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )?;
            }
        }
        if hc == 1 {
            return Ok(());
        }
        let total = m * hc * d;
        let grid_x = ((total + 255) / 256) as u32;
        let mut src = out_ptr;
        let mut dst = dst_res_hc;
        let mut mi = m as i32;
        let mut di = d as i32;
        let mut hci = hc as i32;
        let mut params = [
            &mut src as *mut u64 as *mut c_void,
            &mut dst as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
            &mut hci as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_embed_repeat_hc4_f32 ABI.
        unsafe {
            self.k
                .embed_repeat_hc4_f32
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub(crate) fn embed_tokens_to_hc4(
        &self,
        tokens: &[i32],
        dst_res_hc: u64,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.scratch.tok_ids.upload_async(tokens, stream)?;
        self.embed_tok_ids_dev_to_hc4(tokens.len(), dst_res_hc, stream)
    }

    pub(crate) fn launch_ple_prefetch_seq(
        &mut self,
        slot_id: usize,
        new_tokens: &[i32],
    ) -> Result<bool, String> {
        let (Some(pcfg), Some(ptbl)) = (self.ple_cfg.as_ref(), self.ple_table.as_ref()) else {
            return Ok(false);
        };
        let t0 = Instant::now();
        let m = new_tokens.len();
        let d = self.cfg.n_embd;
        let hist = &self.slots[slot_id].token_history;
        let keep = pcfg.ngram_size.saturating_sub(1).min(hist.len());
        self.ple_window_buf.clear();
        self.ple_window_buf
            .extend_from_slice(&hist[hist.len() - keep..]);
        self.ple_window_buf.extend_from_slice(new_tokens);
        self.ple_row_ids_buf.resize(m * pcfg.n_heads, 0);
        ple_hash_sequence(pcfg, &self.ple_window_buf, keep, &mut self.ple_row_ids_buf);

        let host_bytes = self.scratch.h_ple_emb.as_mut_slice();
        // SAFETY: h_ple_emb is pinned host memory aligned to page boundary with len >= m * d * 4.
        let host_f32 = unsafe {
            core::slice::from_raw_parts_mut(host_bytes.as_mut_ptr() as *mut f32, m * d)
        };
        ptbl.gather_f32(&self.ple_row_ids_buf, host_f32, Some(self.cpu_pool))
            .map_err(|e| e.to_string())?;
        // SAFETY: h_ple_emb is pinned host memory of size >= m * d * 4, kept live until ev_engram_done.
        unsafe {
            self.scratch.ple_emb.upload_at_async_raw(
                0,
                self.scratch.h_ple_emb.as_ptr(),
                m * d * 4,
                &self.stream_engram,
            )?;
        }
        self.ev_engram_done.record(&self.stream_engram)?;
        self.stats.ple_us += t0.elapsed().as_micros() as u64;
        Ok(true)
    }

    pub(crate) fn prepare_ple_macro_host(
        &mut self,
        slot_id: usize,
        chunk: &[i32],
    ) -> Result<bool, String> {
        let (Some(pcfg), Some(ptbl)) = (self.ple_cfg.as_ref(), self.ple_table.as_ref()) else {
            return Ok(false);
        };
        let t0 = Instant::now();
        let m = chunk.len();
        let d = self.cfg.n_embd;
        let hist = &self.slots[slot_id].token_history;
        let keep = pcfg.ngram_size.saturating_sub(1).min(hist.len());
        self.ple_window_buf.clear();
        self.ple_window_buf
            .extend_from_slice(&hist[hist.len() - keep..]);
        self.ple_window_buf.extend_from_slice(chunk);
        self.ple_row_ids_buf.resize(m * pcfg.n_heads, 0);
        ple_hash_sequence(pcfg, &self.ple_window_buf, keep, &mut self.ple_row_ids_buf);

        let host_bytes = self.scratch.h_ple_emb.as_mut_slice();
        // SAFETY: h_ple_emb is pinned host memory aligned to page boundary with len >= m * d * 4.
        let host_f32 = unsafe {
            core::slice::from_raw_parts_mut(host_bytes.as_mut_ptr() as *mut f32, m * d)
        };
        ptbl.gather_f32(&self.ple_row_ids_buf, host_f32, Some(self.cpu_pool))
            .map_err(|e| e.to_string())?;
        self.stats.ple_us += t0.elapsed().as_micros() as u64;
        Ok(true)
    }

    pub(crate) fn upload_ple_subchunk(
        &self,
        sub0: usize,
        sub_m: usize,
        wait_compute: bool,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        if wait_compute {
            self.stream_engram.wait_event(&self.ev_compute_done)?;
        }
        // SAFETY: sub0 + sub_m <= PREFILL_CHUNK_MAX and h_ple_emb holds PREFILL_CHUNK_MAX * d * 4 bytes.
        let src_ptr = unsafe { self.scratch.h_ple_emb.as_ptr().add(sub0 * d * 4) };
        // SAFETY: src_ptr..src_ptr+sub_m*d*4 lies inside pinned h_ple_emb and stays live until ev_engram_done.
        unsafe {
            self.scratch.ple_emb.upload_at_async_raw(
                0,
                src_ptr,
                sub_m * d * 4,
                &self.stream_engram,
            )?;
        }
        self.ev_engram_done.record(&self.stream_engram)
    }

    pub(crate) fn launch_ple_prefetch_batch(
        &mut self,
        slot_ids: &[usize],
        tokens: &[i32],
    ) -> Result<bool, String> {
        let (Some(pcfg), Some(ptbl)) = (self.ple_cfg.as_ref(), self.ple_table.as_ref()) else {
            return Ok(false);
        };
        let t0 = Instant::now();
        let m = tokens.len();
        if m > DECODE_BATCH_MAX {
            return Err(format!(
                "launch_ple_prefetch_batch m={m} > {DECODE_BATCH_MAX}"
            ));
        }
        let d = self.cfg.n_embd;
        let keep = pcfg.ngram_size.saturating_sub(1);
        let mut win_buf = [[0i32; 8]; DECODE_BATCH_MAX];
        let mut win_len = [0usize; DECODE_BATCH_MAX];
        for i in 0..m {
            let sid = slot_ids[i];
            let tok = tokens[i];
            let hist = &self.slots[sid].token_history;
            let mut extra = [0i32; DECODE_BATCH_MAX];
            let mut extra_len = 0usize;
            for j in 0..i {
                if slot_ids[j] == sid {
                    extra[extra_len] = tokens[j];
                    extra_len += 1;
                }
            }
            let total_prev = hist.len() + extra_len;
            let take_prev = keep.min(total_prev);
            let take_from_extra = take_prev.min(extra_len);
            let take_from_hist = take_prev - take_from_extra;
            let mut out_len = 0usize;
            if take_from_hist > 0 {
                let src = &hist[hist.len() - take_from_hist..];
                win_buf[i][out_len..out_len + take_from_hist].copy_from_slice(src);
                out_len += take_from_hist;
            }
            if take_from_extra > 0 {
                let src = &extra[extra_len - take_from_extra..extra_len];
                win_buf[i][out_len..out_len + take_from_extra].copy_from_slice(src);
                out_len += take_from_extra;
            }
            win_buf[i][out_len] = tok;
            out_len += 1;
            win_len[i] = out_len;
        }
        let mut refs: [&[i32]; DECODE_BATCH_MAX] = [&[]; DECODE_BATCH_MAX];
        for i in 0..m {
            refs[i] = &win_buf[i][..win_len[i]];
        }
        self.ple_row_ids_buf.resize(m * pcfg.n_heads, 0);
        ple_hash_histories(pcfg, &refs[..m], &mut self.ple_row_ids_buf);

        let host_bytes = self.scratch.h_ple_emb.as_mut_slice();
        // SAFETY: h_ple_emb is page-aligned pinned host memory with len >= m * d * 4.
        let host_f32 = unsafe {
            core::slice::from_raw_parts_mut(host_bytes.as_mut_ptr() as *mut f32, m * d)
        };
        ptbl.gather_f32(&self.ple_row_ids_buf, host_f32, Some(self.cpu_pool))
            .map_err(|e| e.to_string())?;
        // SAFETY: h_ple_emb is pinned host memory of size >= m * d * 4, kept live until ev_engram_done.
        unsafe {
            self.scratch.ple_emb.upload_at_async_raw(
                0,
                self.scratch.h_ple_emb.as_ptr(),
                m * d * 4,
                &self.stream_engram,
            )?;
        }
        self.ev_engram_done.record(&self.stream_engram)?;
        self.stats.ple_us += t0.elapsed().as_micros() as u64;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_ple_layer_inner(
        &self,
        ple: &PleLayerDev,
        slot_ids: &[usize],
        same_slot_seq: bool,
        res_hc: u64,
        m: usize,
        use_prefill_tc: bool,
        wait_engram: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let hc_dim = self.cfg.hc_dim();

        if wait_engram {
            stream.wait_event(&self.ev_engram_done)?;
        }
        let emb_f32 = self.scratch.ple_emb.as_device_ptr();
        let emb_q8 = self.scratch.ple_emb_q8.as_device_ptr();
        let x_f16 = self.scratch.x_f16.as_device_ptr();
        if !ty_uses_f32_act(ple.ple_key.ty) || !ty_uses_f32_act(ple.ple_value.ty) {
            self.launch_quantize_q8_1(emb_f32, emb_q8, m, d, stream)?;
        }
        if use_prefill_tc {
            self.launch_f32_to_f16(emb_f32, x_f16, m * d, stream)?;
            self.launch_linear_prefill(
                &ple.ple_key,
                emb_f32,
                emb_q8,
                x_f16,
                self.scratch.qkv_buf.as_device_ptr(),
                m,
                stream,
            )?;
            self.launch_linear_prefill(
                &ple.ple_value,
                emb_f32,
                emb_q8,
                x_f16,
                self.scratch.ple_val.as_device_ptr(),
                m,
                stream,
            )?;
        } else {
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
        }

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

        let grid_c = ((hc_dim + 255) / 256) as u32;
        if same_slot_seq {
            let sid = slot_ids[0];
            if m > 1 && m <= SPEC_SHADOW_MAX_M && !use_prefill_tc {
                if let Some(sh) = self.spec_shadow_ref(sid) {
                    if let Some(buf) = sh.ple_replay_normed.get(ple.ple_slot) {
                        buf.copy_from_dev_async(0, normed, m * hc_dim * 4, stream)?;
                    }
                }
            }
            let mut no = normed;
            let mut go = gated;
            let mut cw = ple.ple_conv1d.as_device_ptr();
            let mut hs = self.slots[sid].ple_conv_dptr(ple.ple_slot);
            let mut rh = res_hc;
            let mut mi = m as i32;
            let mut ch = hc_dim as i32;
            let mut params = [
                &mut no as *mut u64 as *mut c_void,
                &mut go as *mut u64 as *mut c_void,
                &mut cw as *mut u64 as *mut c_void,
                &mut hs as *mut u64 as *mut c_void,
                &mut rh as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ch as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_ple_dilated_conv_add ABI.
            unsafe {
                self.k
                    .ple_dilated_conv_add
                    .launch((grid_c, 1, 1), (256, 1, 1), 0, stream, &mut params)?;
            }
        } else {
            for (t, &sid) in slot_ids.iter().enumerate() {
                let off = (t * hc_dim * 4) as u64;
                let mut no = normed + off;
                let mut go = gated + off;
                let mut cw = ple.ple_conv1d.as_device_ptr();
                let mut hs = self.slots[sid].ple_conv_dptr(ple.ple_slot);
                let mut rh = res_hc + off;
                let mut mi = 1i32;
                let mut ch = hc_dim as i32;
                let mut params = [
                    &mut no as *mut u64 as *mut c_void,
                    &mut go as *mut u64 as *mut c_void,
                    &mut cw as *mut u64 as *mut c_void,
                    &mut hs as *mut u64 as *mut c_void,
                    &mut rh as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut ch as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_ple_dilated_conv_add ABI.
                unsafe {
                    self.k
                        .ple_dilated_conv_add
                        .launch((grid_c, 1, 1), (256, 1, 1), 0, stream, &mut params)?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn run_ple_layer(
        &self,
        ple: &PleLayerDev,
        slot_ids: &[usize],
        same_slot_seq: bool,
        res_hc: u64,
        m: usize,
        use_prefill_tc: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.run_ple_layer_inner(
            ple,
            slot_ids,
            same_slot_seq,
            res_hc,
            m,
            use_prefill_tc,
            true,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_gdn_decode(
        &self,
        gdn: &GdnLayerDev,
        slot_ids: &[usize],
        same_slot_seq: bool,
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

        if m == 1 && same_slot_seq {
            let sid = slot_ids[0];
            {
                let mut qi = qkv_in_ptr;
                let mut cw = gdn.ssm_conv1d.as_device_ptr();
                let mut cs = self.slots[sid].gdn_conv_dptr(gdn.gdn_slot);
                let mut qo = qkv_silu;
                let mut br = beta_raw_ptr;
                let mut ar = alpha_raw_ptr;
                let mut db = gdn.ssm_dt_bias.as_device_ptr();
                let mut sa = gdn.ssm_a.as_device_ptr();
                let mut bo = beta_p;
                let mut go = g_p;
                let mut hki = h_k as i32;
                let mut hvi = h_v as i32;
                let mut cc = conv_ch as i32;
                let mut eps = self.cfg.rms_eps;
                let mut p = [
                    &mut qi as *mut u64 as *mut c_void,
                    &mut cw as *mut u64 as *mut c_void,
                    &mut cs as *mut u64 as *mut c_void,
                    &mut qo as *mut u64 as *mut c_void,
                    &mut br as *mut u64 as *mut c_void,
                    &mut ar as *mut u64 as *mut c_void,
                    &mut db as *mut u64 as *mut c_void,
                    &mut sa as *mut u64 as *mut c_void,
                    &mut bo as *mut u64 as *mut c_void,
                    &mut go as *mut u64 as *mut c_void,
                    &mut hki as *mut i32 as *mut c_void,
                    &mut hvi as *mut i32 as *mut c_void,
                    &mut cc as *mut i32 as *mut c_void,
                    &mut eps as *mut f32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_gdn_conv1d_silu_l2_gates_m1 ABI.
                unsafe {
                    self.k.gdn_conv1d_silu_l2_gates_m1.launch(
                        ((2 * h_k + h_v + 1) as u32, 1, 1),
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
                let mut zi = z_ptr;
                let mut sn = gdn.ssm_norm.as_device_ptr();
                let mut sp = self.slots[sid].gdn_s_dptr(gdn.gdn_slot);
                let mut yf = gdn_o;
                let mut yq = gdn_o_q8;
                let mut hki = h_k as i32;
                let mut hvi = h_v as i32;
                let mut cc = conv_ch as i32;
                let mut eps = self.cfg.rms_eps;
                let mut gsilu = i32::from(self.cfg.gdn_gate_silu());
                let mut p = [
                    &mut qs as *mut u64 as *mut c_void,
                    &mut bo as *mut u64 as *mut c_void,
                    &mut go as *mut u64 as *mut c_void,
                    &mut zi as *mut u64 as *mut c_void,
                    &mut sn as *mut u64 as *mut c_void,
                    &mut sp as *mut u64 as *mut c_void,
                    &mut yf as *mut u64 as *mut c_void,
                    &mut yq as *mut u64 as *mut c_void,
                    &mut hki as *mut i32 as *mut c_void,
                    &mut hvi as *mut i32 as *mut c_void,
                    &mut cc as *mut i32 as *mut c_void,
                    &mut eps as *mut f32 as *mut c_void,
                    &mut gsilu as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_gdn_step_norm_gate_q8_m1 ABI.
                unsafe {
                    self.k.gdn_step_norm_gate_q8_m1.launch(
                        (h_v as u32, 1, 1),
                        (512, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            }
            return self.launch_gemv(&gdn.ssm_out, gdn_o, gdn_o_q8, out_f32, 1, stream);
        }

        let grid_conv = ((conv_ch + 255) / 256) as u32;
        if same_slot_seq {
            let sid = slot_ids[0];
            if m > 1 && m <= SPEC_SHADOW_MAX_M {
                if let Some(sh) = self.spec_shadow_ref(sid) {
                    sh.gdn_replay_qkv_in[gdn.gdn_slot].copy_from_dev_async(
                        0,
                        qkv_in_ptr,
                        m * conv_ch * 4,
                        stream,
                    )?;
                    sh.gdn_replay_beta_raw[gdn.gdn_slot].copy_from_dev_async(
                        0,
                        beta_raw_ptr,
                        m * h_v * 4,
                        stream,
                    )?;
                    sh.gdn_replay_alpha_raw[gdn.gdn_slot].copy_from_dev_async(
                        0,
                        alpha_raw_ptr,
                        m * h_v * 4,
                        stream,
                    )?;
                }
            }
            let mut qi = qkv_in_ptr;
            let mut cw = gdn.ssm_conv1d.as_device_ptr();
            let mut cs = self.slots[sid].gdn_conv_dptr(gdn.gdn_slot);
            let mut qo = qkv_silu;
            let mut mi = m as i32;
            let mut cc = conv_ch as i32;
            let mut params = [
                &mut qi as *mut u64 as *mut c_void,
                &mut cw as *mut u64 as *mut c_void,
                &mut cs as *mut u64 as *mut c_void,
                &mut qo as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_conv1d_silu ABI.
            unsafe {
                self.k
                    .gdn_conv1d_silu
                    .launch((grid_conv, 1, 1), (256, 1, 1), 0, stream, &mut params)?;
            }
        } else {
            for (t, &sid) in slot_ids.iter().enumerate() {
                let off = (t * conv_ch * 4) as u64;
                let mut qi = qkv_in_ptr + off;
                let mut cw = gdn.ssm_conv1d.as_device_ptr();
                let mut cs = self.slots[sid].gdn_conv_dptr(gdn.gdn_slot);
                let mut qo = qkv_silu + off;
                let mut mi = 1i32;
                let mut cc = conv_ch as i32;
                let mut params = [
                    &mut qi as *mut u64 as *mut c_void,
                    &mut cw as *mut u64 as *mut c_void,
                    &mut cs as *mut u64 as *mut c_void,
                    &mut qo as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut cc as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_gdn_conv1d_silu ABI.
                unsafe {
                    self.k
                        .gdn_conv1d_silu
                        .launch((grid_conv, 1, 1), (256, 1, 1), 0, stream, &mut params)?;
                }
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
            let mut params = [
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
                    &mut params,
                )?;
            }
        }

        for t in 0..m {
            let sid = if same_slot_seq { slot_ids[0] } else { slot_ids[t] };
            let mut qs = qkv_silu;
            let mut bo = beta_p;
            let mut go = g_p;
            let mut sp = self.slots[sid].gdn_s_dptr(gdn.gdn_slot);
            let mut oo = gdn_o;
            let mut ti = t as i32;
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut cc = conv_ch as i32;
            let mut rm = 0i32;
            let mut params = [
                &mut qs as *mut u64 as *mut c_void,
                &mut bo as *mut u64 as *mut c_void,
                &mut go as *mut u64 as *mut c_void,
                &mut sp as *mut u64 as *mut c_void,
                &mut oo as *mut u64 as *mut c_void,
                &mut ti as *mut i32 as *mut c_void,
                &mut hki as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
                &mut rm as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_state_update_step ABI.
            unsafe {
                self.k.gdn_state_update_step.launch(
                    ((h_v * 4) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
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
            let mut gsilu = i32::from(self.cfg.gdn_gate_silu());
            let mut params = [
                &mut oi as *mut u64 as *mut c_void,
                &mut zi as *mut u64 as *mut c_void,
                &mut sn as *mut u64 as *mut c_void,
                &mut yf as *mut u64 as *mut c_void,
                &mut yq as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut eps as *mut f32 as *mut c_void,
                &mut gsilu as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_gated_rmsnorm_q8_1 ABI.
            unsafe {
                self.k.gdn_gated_rmsnorm_q8_1.launch(
                    ((m * h_v) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut params,
                )?;
            }
        }

        self.launch_gemv(&gdn.ssm_out, gdn_o, gdn_o_q8, out_f32, m, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_qsa_prep_step(
        &self,
        qsa: &QsaLayerDev,
        slot_id: usize,
        d_step_ptr: u64,
        start_pos_fb: usize,
        q_full: u64,
        k_in: u64,
        v_in: u64,
        q_rot: u64,
        gate: u64,
        q_idx_raw: u64,
        k_idx_raw: u64,
        q_idx: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let h_q = self.cfg.n_head;
        let h_kv = self.cfg.n_head_kv;
        let head_d = self.cfg.n_embd_head_k;
        let kv_st = &self.slots[slot_id].qsa_kv;
        let mut qf = q_full;
        let mut ki = k_in;
        let mut vi = v_in;
        let mut qnw = qsa.attn_q_norm.as_device_ptr();
        let mut knw = qsa.attn_k_norm.as_device_ptr();
        let mut qo = q_rot;
        let mut go = gate;
        let mut vkv = kv_st.vram_ptr(qsa.qsa_slot);
        let mut hkv = kv_st.host_ptr(qsa.qsa_slot);
        let mut ptbl = kv_st
            .clock_layer(qsa.qsa_slot)
            .map_or(0u64, |c| c.page_table.as_device_ptr());
        let mut dsp = d_step_ptr;
        let mut mi = m as i32;
        let mut sp = start_pos_fb as i32;
        let mut hqi = h_q as i32;
        let mut hkvi = h_kv as i32;
        let mut hdi = head_d as i32;
        let mut nrot = self.cfg.n_rot as i32;
        let mut theta = self.cfg.rope_freq_base;
        let mut eps = self.cfg.rms_eps;
        let mut neox = 1i32;
        let mut kv_rot_i = if self.rt_cfg.kv_rot { 1i32 } else { 0i32 };
        let mut p1 = [
            &mut qf as *mut u64 as *mut c_void,
            &mut ki as *mut u64 as *mut c_void,
            &mut vi as *mut u64 as *mut c_void,
            &mut qnw as *mut u64 as *mut c_void,
            &mut knw as *mut u64 as *mut c_void,
            &mut qo as *mut u64 as *mut c_void,
            &mut go as *mut u64 as *mut c_void,
            &mut vkv as *mut u64 as *mut c_void,
            &mut hkv as *mut u64 as *mut c_void,
            &mut ptbl as *mut u64 as *mut c_void,
            &mut dsp as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut sp as *mut i32 as *mut c_void,
            &mut hqi as *mut i32 as *mut c_void,
            &mut hkvi as *mut i32 as *mut c_void,
            &mut hdi as *mut i32 as *mut c_void,
            &mut nrot as *mut i32 as *mut c_void,
            &mut theta as *mut f32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
            &mut neox as *mut i32 as *mut c_void,
            &mut kv_rot_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_qsa_prep_qkv_write_q8_step ABI.
        unsafe {
            self.k.qsa_prep_qkv_write_q8_step.launch(
                ((h_q + h_kv) as u32, m as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut p1,
            )?;
        }

        if let Some(idx) = &qsa.indexer {
            let mut qir = q_idx_raw;
            let mut kir = k_idx_raw;
            let mut iqn = idx.idx_q_norm.as_device_ptr();
            let mut ikn = idx.idx_k_norm.as_device_ptr();
            let mut ring = self.slots[slot_id].qsa_idx_raw_dptr(qsa.qsa_slot);
            let mut pool = self.slots[slot_id].qsa_idx_pool.as_device_ptr(qsa.qsa_slot);
            let mut qio = q_idx;
            let mut p2 = [
                &mut qir as *mut u64 as *mut c_void,
                &mut kir as *mut u64 as *mut c_void,
                &mut iqn as *mut u64 as *mut c_void,
                &mut ikn as *mut u64 as *mut c_void,
                &mut ring as *mut u64 as *mut c_void,
                &mut pool as *mut u64 as *mut c_void,
                &mut qio as *mut u64 as *mut c_void,
                &mut dsp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut sp as *mut i32 as *mut c_void,
                &mut nrot as *mut i32 as *mut c_void,
                &mut theta as *mut f32 as *mut c_void,
                &mut eps as *mut f32 as *mut c_void,
                &mut neox as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_prep_q_and_pool_k_step ABI.
            unsafe {
                self.k.qsa_idx_prep_q_and_pool_k_step.launch(
                    (5, m as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p2,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_qsa_clock_resolve_and_copy(
        &self,
        qsa_slot: usize,
        slot_id: usize,
        cell_ids_ptr: u64,
        d_step_ptr: u64,
        n_cells_in: usize,
        start_pos_fb: usize,
        n_q: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let Some(clk) = self.slots[slot_id].qsa_kv.clock_layer(qsa_slot) else {
            return Ok(());
        };
        {
            let mut pt = clk.page_table.as_device_ptr();
            let mut sb = clk.slot_block.as_device_ptr();
            let mut ss = clk.slot_stamp.as_device_ptr();
            let mut sr = clk.slot_ref.as_device_ptr();
            let mut mb = clk.miss_block.as_device_ptr();
            let mut ms = clk.miss_slot.as_device_ptr();
            let mut ctl = clk.ctl.as_device_ptr();
            let mut cid = cell_ids_ptr;
            let mut dsp = d_step_ptr;
            let mut ns = clk.n_slots as i32;
            let mut nci = n_cells_in as i32;
            let mut sp = start_pos_fb as i32;
            let mut nqi = n_q as i32;
            let mut p = [
                &mut pt as *mut u64 as *mut c_void,
                &mut sb as *mut u64 as *mut c_void,
                &mut ss as *mut u64 as *mut c_void,
                &mut sr as *mut u64 as *mut c_void,
                &mut mb as *mut u64 as *mut c_void,
                &mut ms as *mut u64 as *mut c_void,
                &mut ctl as *mut u64 as *mut c_void,
                &mut cid as *mut u64 as *mut c_void,
                &mut dsp as *mut u64 as *mut c_void,
                &mut ns as *mut i32 as *mut c_void,
                &mut nci as *mut i32 as *mut c_void,
                &mut sp as *mut i32 as *mut c_void,
                &mut nqi as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_kv_clock_resolve ABI.
            unsafe {
                self.k
                    .kv_clock_resolve
                    .launch((1, 1, 1), (1024, 1, 1), 0, stream, &mut p)?;
            }
        }
        {
            let mut hkv = clk.host_kv.as_device_ptr();
            let mut vkv = clk.vram_kv.as_device_ptr();
            let mut mb = clk.miss_block.as_device_ptr();
            let mut ms = clk.miss_slot.as_device_ptr();
            let mut ctl = clk.ctl.as_device_ptr();
            let mut pb = clk.page_bytes as i32;
            let mut p = [
                &mut hkv as *mut u64 as *mut c_void,
                &mut vkv as *mut u64 as *mut c_void,
                &mut mb as *mut u64 as *mut c_void,
                &mut ms as *mut u64 as *mut c_void,
                &mut ctl as *mut u64 as *mut c_void,
                &mut pb as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_kv_clock_copy ABI.
            unsafe {
                self.k
                    .kv_clock_copy
                    .launch((68, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_qsa_decode_reduce(
        &self,
        part_o: u64,
        part_ml: u64,
        gate_ptr: u64,
        out_f32_ptr: u64,
        out_q8_ptr: u64,
        n_splits: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let h_q = self.cfg.n_head;
        let q_rot_dim = h_q * self.cfg.n_embd_head_k;
        if !self.rt_cfg.kv_rot {
            let mut po = part_o;
            let mut pml = part_ml;
            let mut gp = gate_ptr;
            let mut of = out_f32_ptr;
            let mut oq = out_q8_ptr;
            let mut hqi = h_q as i32;
            let mut ns = n_splits as i32;
            let mut params = [
                &mut po as *mut u64 as *mut c_void,
                &mut pml as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut of as *mut u64 as *mut c_void,
                &mut oq as *mut u64 as *mut c_void,
                &mut hqi as *mut i32 as *mut c_void,
                &mut ns as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_split_reduce_gate_q8 ABI.
            return unsafe {
                self.k.qsa_split_reduce_gate_q8.launch(
                    (h_q as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )
            };
        }
        {
            let mut po = part_o;
            let mut pml = part_ml;
            let mut gp = 0u64;
            let mut of = out_f32_ptr;
            let mut oq = 0u64;
            let mut hqi = h_q as i32;
            let mut ns = n_splits as i32;
            let mut params = [
                &mut po as *mut u64 as *mut c_void,
                &mut pml as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut of as *mut u64 as *mut c_void,
                &mut oq as *mut u64 as *mut c_void,
                &mut hqi as *mut i32 as *mut c_void,
                &mut ns as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_split_reduce_gate_q8(gate=0, out_q8=0) ABI.
            unsafe {
                self.k.qsa_split_reduce_gate_q8.launch(
                    (h_q as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )?;
            }
        }
        self.launch_fwht256(out_f32_ptr, h_q, stream)?;
        {
            let mut of = out_f32_ptr;
            let mut gp = gate_ptr;
            let mut n = q_rot_dim as i32;
            let mut params = [
                &mut of as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut n as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_apply_gate_f32 ABI.
            unsafe {
                self.k.qsa_apply_gate_f32.launch(
                    (((q_rot_dim + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )?;
            }
        }
        if out_q8_ptr != 0 {
            self.launch_quantize_q8_1(out_f32_ptr, out_q8_ptr, 1, q_rot_dim, stream)?;
        }
        Ok(())
    }

    pub(crate) fn run_qsa_pos_attn_step_one(
        &self,
        qsa: &QsaLayerDev,
        slot_id: usize,
        d_step_ptr: u64,
        tok_idx: usize,
        record_spec: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let h_q = self.cfg.n_head;
        let h_kv = self.cfg.n_head_kv;
        let head_d = self.cfg.n_embd_head_k;
        let q_rot_dim = h_q * head_d;
        let q_full = self.scratch.qkv_buf.as_device_ptr() + (tok_idx * h_q * 2 * head_d * 4) as u64;
        let k_in = self.scratch.qsa_k.as_device_ptr() + (tok_idx * h_kv * head_d * 4) as u64;
        let v_in = self.scratch.qsa_v.as_device_ptr() + (tok_idx * h_kv * head_d * 4) as u64;
        let q_rot = self.scratch.qsa_q_rot.as_device_ptr();
        let gate = self.scratch.qsa_gate.as_device_ptr();
        let q_idx_raw = self.scratch.qsa_q_idx_raw.as_device_ptr() + (tok_idx * 512 * 4) as u64;
        let k_idx_raw = self.scratch.qsa_k_idx_raw.as_device_ptr() + (tok_idx * 128 * 4) as u64;
        let q_idx = self.scratch.qsa_q_idx.as_device_ptr();

        self.launch_qsa_prep_step(
            qsa,
            slot_id,
            d_step_ptr,
            0,
            q_full,
            k_in,
            v_in,
            q_rot,
            gate,
            q_idx_raw,
            k_idx_raw,
            q_idx,
            1,
            stream,
        )?;
        if qsa.indexer.is_some() && record_spec && tok_idx < SPEC_SHADOW_MAX_M {
            if let Some(sh) = self.spec_shadow_ref(slot_id) {
                let k_bytes = self.cfg.indexer_key_length * 4;
                sh.qsa_replay_k_idx_raw[qsa.qsa_slot].copy_from_dev_async(
                    tok_idx * k_bytes,
                    k_idx_raw,
                    k_bytes,
                    stream,
                )?;
            }
        }

        let (cells_p, max_cells) = if qsa.indexer.is_some() {
            let k_blk = (self.cfg.indexer_top_k / 4).min(512);
            let max_c = k_blk * 4 + 3;
            let sc_a = self.scratch.qsa_idx_scores_a.as_device_ptr();
            let cp = self.scratch.qsa_cell_ids.as_device_ptr();
            let k_pool = self.slots[slot_id].qsa_idx_pool.as_device_ptr(qsa.qsa_slot);
            {
                let mut qp = q_idx;
                let mut kp = k_pool;
                let mut so = sc_a;
                let mut dsp = d_step_ptr;
                let mut p = [
                    &mut qp as *mut u64 as *mut c_void,
                    &mut kp as *mut u64 as *mut c_void,
                    &mut so as *mut u64 as *mut c_void,
                    &mut dsp as *mut u64 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_idx_score_blocks_step ABI.
                unsafe {
                    self.k
                        .qsa_idx_score_blocks_step
                        .launch((128, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }
            {
                let mut sc = sc_a;
                let mut oc = cp;
                let mut dsp = d_step_ptr;
                let mut kb = k_blk as i32;
                let mut qfb = 0i32;
                let mut p = [
                    &mut sc as *mut u64 as *mut c_void,
                    &mut oc as *mut u64 as *mut c_void,
                    &mut dsp as *mut u64 as *mut c_void,
                    &mut kb as *mut i32 as *mut c_void,
                    &mut qfb as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_idx_topk_sample_step ABI.
                unsafe {
                    self.k.qsa_idx_topk_sample_step.launch(
                        (1, 1, 1),
                        (256, 1, 1),
                        QSA_TOPK_SAMPLE_STEP_SMEM_BYTES,
                        stream,
                        &mut p,
                    )?;
                }
            }
            (cp, max_c)
        } else {
            (0u64, 0usize)
        };

        self.launch_qsa_clock_resolve_and_copy(
            qsa.qsa_slot,
            slot_id,
            cells_p,
            d_step_ptr,
            max_cells,
            0,
            1,
            stream,
        )?;

        let n_splits = QSA_DECODE_MAX_SPLITS;
        let part_o = self.scratch.qsa_part_o.as_device_ptr();
        let part_ml = self.scratch.qsa_part_ml.as_device_ptr();
        let kv_base = self.slots[slot_id].qsa_kv.as_device_ptr(qsa.qsa_slot);
        let host_kv = self.slots[slot_id].qsa_kv.host_ptr(qsa.qsa_slot);
        let ptbl = self.slots[slot_id]
            .qsa_kv
            .clock_layer(qsa.qsa_slot)
            .map_or(0u64, |c| c.page_table.as_device_ptr());
        {
            let mut qp = q_rot;
            let mut kvp = kv_base;
            let mut hkvp = host_kv;
            let mut ptp = ptbl;
            let mut cp = cells_p;
            let mut dsp = d_step_ptr;
            let mut po = part_o;
            let mut pml = part_ml;
            let mut hqi = h_q as i32;
            let mut hkvi = h_kv as i32;
            let mut nc = max_cells as i32;
            let mut ns = n_splits as i32;
            let mut p = [
                &mut qp as *mut u64 as *mut c_void,
                &mut kvp as *mut u64 as *mut c_void,
                &mut hkvp as *mut u64 as *mut c_void,
                &mut ptp as *mut u64 as *mut c_void,
                &mut cp as *mut u64 as *mut c_void,
                &mut dsp as *mut u64 as *mut c_void,
                &mut po as *mut u64 as *mut c_void,
                &mut pml as *mut u64 as *mut c_void,
                &mut hqi as *mut i32 as *mut c_void,
                &mut hkvi as *mut i32 as *mut c_void,
                &mut nc as *mut i32 as *mut c_void,
                &mut ns as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_decode_q8_gqa_splitk ABI.
            unsafe {
                self.k.qsa_decode_q8_gqa_splitk.launch(
                    (h_kv as u32, n_splits as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        let attn_o = self.scratch.gdn_o.as_device_ptr() + (tok_idx * q_rot_dim * 4) as u64;
        let attn_o_q8 = if ty_uses_f32_act(qsa.attn_output.ty) {
            0u64
        } else {
            self.scratch.gdn_o_q8.as_device_ptr()
                + (tok_idx * (q_rot_dim / 32) * Q8_1_BLOCK_BYTES) as u64
        };
        self.finish_qsa_decode_reduce(part_o, part_ml, gate, attn_o, attn_o_q8, n_splits, stream)
    }

    pub(crate) fn run_qsa_pos_attn_step(
        &self,
        qsa: &QsaLayerDev,
        slot_id: usize,
        d_step_ptr: u64,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.run_qsa_pos_attn_step_one(qsa, slot_id, d_step_ptr, 0, false, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_qsa_sparse_decode_one(
        &self,
        qsa: &QsaLayerDev,
        slot_id: usize,
        q_rot_ptr: u64,
        gate_ptr: u64,
        q_idx_ptr: u64,
        out_f32_ptr: u64,
        out_q8_ptr: u64,
        q_pos: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let h_q = self.cfg.n_head;
        let h_kv = self.cfg.n_head_kv;
        let kv_base = self.slots[slot_id].qsa_kv.as_device_ptr(qsa.qsa_slot);
        let host_kv = self.slots[slot_id].qsa_kv.host_ptr(qsa.qsa_slot);
        let ptbl = self.slots[slot_id]
            .qsa_kv
            .clock_layer(qsa.qsa_slot)
            .map_or(0u64, |c| c.page_table.as_device_ptr());
        let k_pool = self.slots[slot_id].qsa_idx_pool.as_device_ptr(qsa.qsa_slot);
        let n_kv = q_pos + 1;

        let (cell_ids_ptr, n_cells) = if qsa.indexer.is_none() || n_kv <= QSA_TOPK_MAX_CELLS {
            self.launch_qsa_clock_resolve_and_copy(
                qsa.qsa_slot,
                slot_id,
                0,
                0,
                0,
                q_pos,
                1,
                stream,
            )?;
            (0u64, n_kv)
        } else {
            let n_blocks = n_kv / 4;
            let k_blk = (self.cfg.indexer_top_k / 4).min(512);
            let sc_a = self.scratch.qsa_idx_scores_a.as_device_ptr();
            let cells_p = self.scratch.qsa_cell_ids.as_device_ptr();
            {
                let mut qp = q_idx_ptr;
                let mut kp = k_pool;
                let mut so = sc_a;
                let mut nb = n_blocks as i32;
                let mut qp_i = q_pos as i32;
                let mut params = [
                    &mut qp as *mut u64 as *mut c_void,
                    &mut kp as *mut u64 as *mut c_void,
                    &mut so as *mut u64 as *mut c_void,
                    &mut nb as *mut i32 as *mut c_void,
                    &mut qp_i as *mut i32 as *mut c_void,
                ];
                let grid_x = ((n_blocks + 7) / 8) as u32;
                // SAFETY: Argument types match k_qsa_idx_score_blocks ABI.
                unsafe {
                    self.k.qsa_idx_score_blocks.launch(
                        (grid_x, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut params,
                    )?;
                }
            }
            {
                let mut sc = sc_a;
                let mut oc = cells_p;
                let mut dsp = 0u64;
                let mut kb = k_blk as i32;
                let mut qfb = q_pos as i32;
                let mut p = [
                    &mut sc as *mut u64 as *mut c_void,
                    &mut oc as *mut u64 as *mut c_void,
                    &mut dsp as *mut u64 as *mut c_void,
                    &mut kb as *mut i32 as *mut c_void,
                    &mut qfb as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_idx_topk_sample_step ABI.
                unsafe {
                    self.k.qsa_idx_topk_sample_step.launch(
                        (1, 1, 1),
                        (256, 1, 1),
                        QSA_TOPK_SAMPLE_STEP_SMEM_BYTES,
                        stream,
                        &mut p,
                    )?;
                }
            }
            let max_c = k_blk * 4 + 3;
            self.launch_qsa_clock_resolve_and_copy(
                qsa.qsa_slot,
                slot_id,
                cells_p,
                0,
                max_c,
                q_pos,
                1,
                stream,
            )?;
            (cells_p, max_c)
        };

        let n_splits = crate::runtime::plan::qsa_single_row_splits(n_cells, QSA_DECODE_MAX_SPLITS);
        let part_o = self.scratch.qsa_part_o.as_device_ptr();
        let part_ml = self.scratch.qsa_part_ml.as_device_ptr();
        if h_q / h_kv <= 16 {
            let mut qp = q_rot_ptr;
            let mut kvp = kv_base;
            let mut hkvp = host_kv;
            let mut ptp = ptbl;
            let mut cp = cell_ids_ptr;
            let mut dsp = 0u64;
            let mut po = part_o;
            let mut pml = part_ml;
            let mut hqi = h_q as i32;
            let mut hkvi = h_kv as i32;
            let mut nc = n_cells as i32;
            let mut ns = n_splits as i32;
            let mut params = [
                &mut qp as *mut u64 as *mut c_void,
                &mut kvp as *mut u64 as *mut c_void,
                &mut hkvp as *mut u64 as *mut c_void,
                &mut ptp as *mut u64 as *mut c_void,
                &mut cp as *mut u64 as *mut c_void,
                &mut dsp as *mut u64 as *mut c_void,
                &mut po as *mut u64 as *mut c_void,
                &mut pml as *mut u64 as *mut c_void,
                &mut hqi as *mut i32 as *mut c_void,
                &mut hkvi as *mut i32 as *mut c_void,
                &mut nc as *mut i32 as *mut c_void,
                &mut ns as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_decode_q8_gqa_splitk ABI.
            unsafe {
                self.k.qsa_decode_q8_gqa_splitk.launch(
                    (h_kv as u32, n_splits as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )?;
            }
        } else {
            let mut qp = q_rot_ptr;
            let mut kvp = kv_base;
            let mut cp = cell_ids_ptr;
            let mut po = part_o;
            let mut pml = part_ml;
            let mut hqi = h_q as i32;
            let mut hkvi = h_kv as i32;
            let mut nc = n_cells as i32;
            let mut ns = n_splits as i32;
            let mut params = [
                &mut qp as *mut u64 as *mut c_void,
                &mut kvp as *mut u64 as *mut c_void,
                &mut cp as *mut u64 as *mut c_void,
                &mut po as *mut u64 as *mut c_void,
                &mut pml as *mut u64 as *mut c_void,
                &mut hqi as *mut i32 as *mut c_void,
                &mut hkvi as *mut i32 as *mut c_void,
                &mut nc as *mut i32 as *mut c_void,
                &mut ns as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_decode_q8_splitk ABI.
            unsafe {
                self.k.qsa_decode_q8_splitk.launch(
                    (h_q as u32, n_splits as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )?;
            }
        }
        self.finish_qsa_decode_reduce(
            part_o,
            part_ml,
            gate_ptr,
            out_f32_ptr,
            out_q8_ptr,
            n_splits,
            stream,
        )
    }

    pub(crate) fn launch_qsa_qkv_proj(
        &self,
        qsa: &QsaLayerDev,
        x_f32: u64,
        x_q8: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let q_full = self.scratch.qkv_buf.as_device_ptr();
        let k_in = self.scratch.qsa_k.as_device_ptr();
        let v_in = self.scratch.qsa_v.as_device_ptr();
        let q_idx_raw = self.scratch.qsa_q_idx_raw.as_device_ptr();
        let k_idx_raw = self.scratch.qsa_k_idx_raw.as_device_ptr();
        self.launch_gemv(&qsa.attn_q, x_f32, x_q8, q_full, m, stream)?;
        self.launch_gemv(&qsa.attn_k, x_f32, x_q8, k_in, m, stream)?;
        self.launch_gemv(&qsa.attn_v, x_f32, x_q8, v_in, m, stream)?;
        if let Some(idx) = &qsa.indexer {
            self.launch_gemv(&idx.idx_q_proj, x_f32, x_q8, q_idx_raw, m, stream)?;
            self.launch_gemv(&idx.idx_k_proj, x_f32, x_q8, k_idx_raw, m, stream)?;
        }
        Ok(())
    }

    pub(crate) fn run_qsa_pos_attn(
        &self,
        qsa: &QsaLayerDev,
        slot_ids: &[usize],
        positions: &[usize],
        same_slot_seq: bool,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let h_q = self.cfg.n_head;
        let h_kv = self.cfg.n_head_kv;
        let head_d = self.cfg.n_embd_head_k;
        let q_rot_dim = h_q * head_d;
        let q_full = self.scratch.qkv_buf.as_device_ptr();
        let k_in = self.scratch.qsa_k.as_device_ptr();
        let v_in = self.scratch.qsa_v.as_device_ptr();
        let q_rot = self.scratch.qsa_q_rot.as_device_ptr();
        let gate = self.scratch.qsa_gate.as_device_ptr();
        let q_idx_raw = self.scratch.qsa_q_idx_raw.as_device_ptr();
        let k_idx_raw = self.scratch.qsa_k_idx_raw.as_device_ptr();
        let q_idx = self.scratch.qsa_q_idx.as_device_ptr();

        let launch_prep_for = |t0: usize, cnt: usize, sid: usize, start_pos: usize| -> Result<(), String> {
            self.launch_qsa_prep_step(
                qsa,
                sid,
                0,
                start_pos,
                q_full + (t0 * h_q * 2 * head_d * 4) as u64,
                k_in + (t0 * h_kv * head_d * 4) as u64,
                v_in + (t0 * h_kv * head_d * 4) as u64,
                q_rot + (t0 * q_rot_dim * 4) as u64,
                gate + (t0 * q_rot_dim * 4) as u64,
                q_idx_raw + (t0 * 512 * 4) as u64,
                k_idx_raw + (t0 * 128 * 4) as u64,
                q_idx + (t0 * 512 * 4) as u64,
                cnt,
                stream,
            )
        };

        if same_slot_seq && m > 1 && m <= SPEC_SHADOW_MAX_M {
            let sid = slot_ids[0];
            if qsa.indexer.is_some() {
                if let Some(sh) = self.spec_shadow_ref(sid) {
                    let k_bytes = self.cfg.indexer_key_length * 4;
                    sh.qsa_replay_k_idx_raw[qsa.qsa_slot].copy_from_dev_async(
                        0,
                        k_idx_raw,
                        m * k_bytes,
                        stream,
                    )?;
                }
            }
            launch_prep_for(0, m, sid, positions[0])?;
        } else if same_slot_seq {
            launch_prep_for(0, m, slot_ids[0], positions[0])?;
        } else {
            for t in 0..m {
                launch_prep_for(t, 1, slot_ids[t], positions[t])?;
            }
        }

        let attn_o = self.scratch.gdn_o.as_device_ptr();
        let attn_o_q8 = self.scratch.gdn_o_q8.as_device_ptr();
        let o_q8_row_bytes = (q_rot_dim / 32) * Q8_1_BLOCK_BYTES;
        for t in 0..m {
            let sid = if same_slot_seq { slot_ids[0] } else { slot_ids[t] };
            let q_pos = positions[t];
            self.launch_qsa_sparse_decode_one(
                qsa,
                sid,
                q_rot + (t * q_rot_dim * 4) as u64,
                gate + (t * q_rot_dim * 4) as u64,
                q_idx + (t * 512 * 4) as u64,
                attn_o + (t * q_rot_dim * 4) as u64,
                attn_o_q8 + (t * o_q8_row_bytes) as u64,
                q_pos,
                stream,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_qsa_decode(
        &self,
        qsa: &QsaLayerDev,
        slot_ids: &[usize],
        positions: &[usize],
        same_slot_seq: bool,
        x_f32: u64,
        x_q8: u64,
        out_f32: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_qsa_qkv_proj(qsa, x_f32, x_q8, m, stream)?;
        self.run_qsa_pos_attn(qsa, slot_ids, positions, same_slot_seq, m, stream)?;
        let attn_o = self.scratch.gdn_o.as_device_ptr();
        let attn_o_q8 = self.scratch.gdn_o_q8.as_device_ptr();
        self.launch_gemv(&qsa.attn_output, attn_o, attn_o_q8, out_f32, m, stream)
    }

}
