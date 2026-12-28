use std::ffi::c_void;

use ti_cuda::{CudaBuffer, CudaEvent, CudaStream};

use crate::mtp::Qwen4MtpHeadDev;
use crate::state::{
    GdnCheckpointPool, GdnCommitLayerDesc, MtpSpecShadow, PleCommitLayerDesc, QsaCommitLayerDesc,
    Qwen4SlotState, QSA_VMM_INIT_TOKENS, SPEC_SHADOW_MAX_M,
};

use super::dflash2_gpu::Dflash2GpuState;
use super::{
    CompactLogitsRow, CompactLogitsWire, DraftHead1BitDev, MixerLayerDev, Qwen4LayerDev,
    Qwen4Runtime, COMPACT_LOGITS_PARTS, COMPACT_LOGITS_TOP_K,
};

impl Qwen4Runtime {
    pub fn slot(&self, slot_id: usize) -> &Qwen4SlotState {
        &self.slots[slot_id]
    }

    pub fn slot_mut(&mut self, slot_id: usize) -> &mut Qwen4SlotState {
        &mut self.slots[slot_id]
    }

    pub fn num_slots(&self) -> usize {
        self.slots.len()
    }

    pub fn spec_shadow_ref(&self, slot_id: usize) -> Option<&MtpSpecShadow> {
        if slot_id == 0 {
            self.spec_shadow.as_ref()
        } else {
            self.spec_shadows_extra
                .get(slot_id - 1)
                .and_then(|o| o.as_ref())
        }
    }

    pub fn spec_shadow_mut(&mut self, slot_id: usize) -> Option<&mut MtpSpecShadow> {
        if slot_id == 0 {
            self.spec_shadow.as_mut()
        } else {
            self.spec_shadows_extra
                .get_mut(slot_id - 1)
                .and_then(|o| o.as_mut())
        }
    }

    pub(crate) fn ensure_spec_shadow_for_slot(&mut self, slot_id: usize) -> Result<(), String> {
        if slot_id >= self.slots.len() {
            return Err(format!(
                "ensure_spec_shadow_for_slot invalid slot {slot_id} >= {}",
                self.slots.len()
            ));
        }
        if self.spec_shadow_ref(slot_id).is_some() {
            return Ok(());
        }
        let sh = MtpSpecShadow::alloc(&self.ctx, &self.cfg)?;
        if slot_id == 0 {
            self.spec_shadow = Some(sh);
        } else {
            if self.spec_shadows_extra.len() < slot_id {
                self.spec_shadows_extra.resize_with(slot_id, || None);
            }
            self.spec_shadows_extra[slot_id - 1] = Some(sh);
        }
        self.sync_slot_ptr_tables(&self.stream_compute)
    }

    pub(crate) fn sync_slot_ptr_tables(&self, stream: &CudaStream) -> Result<(), String> {
        let n_slots = self.slots.len();
        let n_gdn = self.cfg.n_gdn_trunk();
        let n_ple = self.cfg.ple_layers.len();
        let n_qsa = self.cfg.n_qsa_total();
        let mut ptrs = vec![0u64; n_slots];

        for gs in 0..n_gdn {
            for (s, slot) in self.slots.iter().enumerate() {
                ptrs[s] = slot.gdn_s_dptr(gs);
            }
            self.slot_ptrs.gdn_s[gs].upload_async(&ptrs, stream)?;
            for (s, slot) in self.slots.iter().enumerate() {
                ptrs[s] = slot.gdn_conv_dptr(gs);
            }
            self.slot_ptrs.gdn_conv[gs].upload_async(&ptrs, stream)?;
            for s in 0..n_slots {
                ptrs[s] = self
                    .spec_shadow_ref(s)
                    .map_or(0, |sh| sh.gdn_replay_qkv_in[gs].as_device_ptr());
            }
            self.slot_ptrs.gdn_replay_qkv[gs].upload_async(&ptrs, stream)?;
            for s in 0..n_slots {
                ptrs[s] = self
                    .spec_shadow_ref(s)
                    .map_or(0, |sh| sh.gdn_replay_beta_raw[gs].as_device_ptr());
            }
            self.slot_ptrs.gdn_replay_beta[gs].upload_async(&ptrs, stream)?;
            for s in 0..n_slots {
                ptrs[s] = self
                    .spec_shadow_ref(s)
                    .map_or(0, |sh| sh.gdn_replay_alpha_raw[gs].as_device_ptr());
            }
            self.slot_ptrs.gdn_replay_alpha[gs].upload_async(&ptrs, stream)?;
        }

        for ps in 0..n_ple {
            for (s, slot) in self.slots.iter().enumerate() {
                ptrs[s] = if slot.ple_conv_bytes > 0 {
                    slot.ple_conv_dptr(ps)
                } else {
                    0
                };
            }
            self.slot_ptrs.ple_conv[ps].upload_async(&ptrs, stream)?;
            for s in 0..n_slots {
                ptrs[s] = self.spec_shadow_ref(s).map_or(0, |sh| {
                    sh.ple_replay_normed
                        .get(ps)
                        .map_or(0, CudaBuffer::as_device_ptr)
                });
            }
            self.slot_ptrs.ple_replay_normed[ps].upload_async(&ptrs, stream)?;
        }

        for qs in 0..n_qsa {
            for (s, slot) in self.slots.iter().enumerate() {
                ptrs[s] = if slot.qsa_kv.clock_layer(qs).is_some() {
                    slot.qsa_kv.vram_ptr(qs)
                } else {
                    slot.qsa_kv.as_device_ptr(qs)
                };
            }
            self.slot_ptrs.qsa_vram_kv[qs].upload_async(&ptrs, stream)?;
            for (s, slot) in self.slots.iter().enumerate() {
                ptrs[s] = if slot.qsa_kv.clock_layer(qs).is_some() {
                    slot.qsa_kv.host_ptr(qs)
                } else {
                    0
                };
            }
            self.slot_ptrs.qsa_host_kv[qs].upload_async(&ptrs, stream)?;
            for (s, slot) in self.slots.iter().enumerate() {
                ptrs[s] = slot
                    .qsa_kv
                    .clock_layer(qs)
                    .map_or(0, |c| c.page_table.as_device_ptr());
            }
            self.slot_ptrs.qsa_page_table[qs].upload_async(&ptrs, stream)?;
            if self.cfg.has_indexer() {
                for (s, slot) in self.slots.iter().enumerate() {
                    ptrs[s] = slot.qsa_idx_raw_dptr(qs);
                }
                self.slot_ptrs.qsa_idx_raw[qs].upload_async(&ptrs, stream)?;
                for (s, slot) in self.slots.iter().enumerate() {
                    ptrs[s] = slot.qsa_idx_pool.as_device_ptr(qs);
                }
                self.slot_ptrs.qsa_idx_pool[qs].upload_async(&ptrs, stream)?;
                for s in 0..n_slots {
                    ptrs[s] = self.spec_shadow_ref(s).map_or(0, |sh| {
                        sh.qsa_replay_k_idx_raw
                            .get(qs)
                            .map_or(0, CudaBuffer::as_device_ptr)
                    });
                }
                self.slot_ptrs.qsa_replay_k_idx[qs].upload_async(&ptrs, stream)?;
            }
        }

        for s in 0..n_slots {
            ptrs[s] = self
                .spec_shadow_ref(s)
                .map_or(0, |sh| sh.res_hc_after.as_device_ptr());
        }
        self.slot_ptrs.res_hc_after.upload_async(&ptrs, stream)
    }

    pub fn reset_slot(&mut self, slot_id: usize) -> Result<(), String> {
        self.ctx.set_current()?;
        self.flush_pure_vram_async_if_needed()?;
        self.release_held_prefill_macro_vmm()?;
        self.scratch.prefill_hist_tokens = 0;
        if slot_id >= self.slots.len() {
            return Err(format!(
                "reset_slot invalid slot {slot_id} >= {}",
                self.slots.len()
            ));
        }
        if let Some(sh) = self.spec_shadow_mut(slot_id) {
            sh.verified_m = 0;
            sh.recorded_replay = false;
            sh.needs_commit = false;
            sh.valid = false;
        }
        self.slots[slot_id].reset(&self.stream_compute)?;
        if let Some(df) = self.dflash2.as_mut() {
            df.reset_slot(slot_id);
            df.release_slot_ring(slot_id, &self.stream_compute);
        }
        self.stream_compute.synchronize()?;
        let keep_toks = if slot_id == 0 {
            QSA_VMM_INIT_TOKENS.min(self.max_ctx)
        } else {
            0
        };
        let chunks = self.slots[slot_id].shrink_vmm_to(keep_toks, slot_id > 0)?;
        if !chunks.is_empty() {
            let regained = self.vcache.regrow_from_kv(chunks, &self.stream_compute)?;
            if regained > 0 {
                self.cpu_moe
                    .sync_warm_residency(|il, eid| self.vcache.peek(il, eid).is_some());
            }
            self.stream_compute.synchronize()?;
        }
        Ok(())
    }

    pub fn trim_slot_kv(&mut self, slot_id: usize, keep_tokens: usize) -> Result<usize, String> {
        self.ctx.set_current()?;
        self.flush_pure_vram_async_if_needed()?;
        self.release_held_prefill_macro_vmm()?;
        if keep_tokens == 0 {
            self.scratch.prefill_hist_tokens = 0;
        }
        if slot_id >= self.slots.len() {
            return Err(format!(
                "trim_slot_kv invalid slot {slot_id} >= {}",
                self.slots.len()
            ));
        }
        if keep_tokens == 0 {
            if let Some(sh) = self.spec_shadow_mut(slot_id) {
                sh.verified_m = 0;
                sh.recorded_replay = false;
                sh.needs_commit = false;
                sh.valid = false;
            }
        } else {
            self.ensure_spec_committed(slot_id)?;
        }
        self.stream_compute.synchronize()?;
        if keep_tokens == 0 {
            self.slots[slot_id].reset(&self.stream_compute)?;
            if let Some(df) = self.dflash2.as_mut() {
                df.reset_slot(slot_id);
                df.release_slot_ring(slot_id, &self.stream_compute);
            }
            self.stream_compute.synchronize()?;
        } else if keep_tokens < self.slots[slot_id].seq_len {
            let slot = &mut self.slots[slot_id];
            slot.seq_len = keep_tokens;
            slot.mtp_seq_len = slot.mtp_seq_len.min(keep_tokens);
            slot.token_history.truncate(keep_tokens);
            if let Some(df) = self.dflash2.as_mut() {
                df.on_spec_rollback(slot_id, keep_tokens);
            }
        }
        let unmap_fixed = keep_tokens == 0 && slot_id > 0;
        let chunks = self.slots[slot_id].shrink_vmm_to(keep_tokens, unmap_fixed)?;
        let reclaimed_bytes: usize = chunks.iter().map(|c| c.bytes()).sum();
        if !chunks.is_empty() {
            let regained = self.vcache.regrow_from_kv(chunks, &self.stream_compute)?;
            if regained > 0 {
                self.cpu_moe
                    .sync_warm_residency(|il, eid| self.vcache.peek(il, eid).is_some());
            }
            self.stream_compute.synchronize()?;
        }
        Ok(reclaimed_bytes)
    }

    pub fn has_prefix_checkpoint(&self, tokens: &[i32]) -> bool {
        self.checkpoints.has_checkpoint(tokens)
    }

    pub fn copy_prefix_d2d(
        &mut self,
        src_slot: usize,
        dst_slot: usize,
        cp_len: usize,
    ) -> Result<(), String> {
        self.ctx.set_current()?;
        self.flush_pure_vram_async_if_needed()?;
        self.release_held_prefill_macro_vmm()?;
        if src_slot >= self.slots.len() || dst_slot >= self.slots.len() || src_slot == dst_slot {
            return Err(format!(
                "copy_prefix_d2d invalid slots src={src_slot} dst={dst_slot} max={}",
                self.slots.len()
            ));
        }
        self.ensure_spec_committed(src_slot)?;
        self.ensure_spec_committed(dst_slot)?;
        if cp_len == 0 {
            return self.reset_slot(dst_slot);
        }
        let src_seq = self.slots[src_slot].seq_len;
        if cp_len > src_seq || cp_len > self.slots[dst_slot].max_ctx {
            return Err(format!(
                "copy_prefix_d2d invalid cp_len={cp_len} src_seq={src_seq} dst_max={}",
                self.slots[dst_slot].max_ctx
            ));
        }
        let prefix_tokens = self.slots[src_slot]
            .token_history
            .get(..cp_len)
            .ok_or_else(|| {
                format!(
                    "copy_prefix_d2d token_history len {} < cp_len {cp_len}",
                    self.slots[src_slot].token_history.len()
                )
            })?
            .to_vec();

        if let Some(sh) = self.spec_shadow_mut(dst_slot) {
            sh.verified_m = 0;
            sh.recorded_replay = false;
            sh.needs_commit = false;
            sh.valid = false;
        }
        self.ensure_kv_mapped(dst_slot, cp_len)?;

        if cp_len == src_seq {
            let n_gdn = self.slots[src_slot].n_gdn;
            let n_ple = self.slots[src_slot].n_ple;
            let n_qsa = self.slots[src_slot].n_qsa;
            let gdn_s_bytes = self.slots[src_slot].gdn_s_bytes;
            let gdn_conv_bytes = self.slots[src_slot].gdn_conv_bytes;
            let ple_conv_bytes = self.slots[src_slot].ple_conv_bytes;
            let qsa_idx_raw_bytes = self.slots[src_slot].qsa_idx_raw_bytes;
            for gs in 0..n_gdn {
                // SAFETY: Both slots are mapped and sized identically for GDN state.
                unsafe {
                    self.stream_compute.copy_dtod_raw_async(
                        self.slots[dst_slot].gdn_s_dptr(gs),
                        self.slots[src_slot].gdn_s_dptr(gs),
                        gdn_s_bytes,
                    )?;
                    self.stream_compute.copy_dtod_raw_async(
                        self.slots[dst_slot].gdn_conv_dptr(gs),
                        self.slots[src_slot].gdn_conv_dptr(gs),
                        gdn_conv_bytes,
                    )?;
                }
            }
            if ple_conv_bytes > 0 {
                for ps in 0..n_ple {
                    // SAFETY: Both slots are mapped and sized identically for PLE conv state.
                    unsafe {
                        self.stream_compute.copy_dtod_raw_async(
                            self.slots[dst_slot].ple_conv_dptr(ps),
                            self.slots[src_slot].ple_conv_dptr(ps),
                            ple_conv_bytes,
                        )?;
                    }
                }
            }
            if qsa_idx_raw_bytes > 0 {
                for qs in 0..n_qsa {
                    // SAFETY: Both slots are mapped and sized identically for QSA idx ring.
                    unsafe {
                        self.stream_compute.copy_dtod_raw_async(
                            self.slots[dst_slot].qsa_idx_raw_dptr(qs),
                            self.slots[src_slot].qsa_idx_raw_dptr(qs),
                            qsa_idx_raw_bytes,
                        )?;
                    }
                }
            }
        } else {
            let ok = self.checkpoints.restore_to_slot(
                &mut self.slots[dst_slot],
                &prefix_tokens,
                &self.stream_compute,
            )?;
            if !ok {
                return Err(format!(
                    "copy_prefix_d2d cp_len={cp_len} < src_seq={src_seq} requires cached prefix checkpoint"
                ));
            }
        }

        let n_qsa = self.slots[src_slot].n_qsa;
        let kv_bytes = cp_len * self.slots[src_slot].kv_row_bytes;
        let pool_bytes = (cp_len / 4) * self.slots[src_slot].idx_block_bytes;
        for qs in 0..n_qsa {
            if let Some(dst_clk) = self.slots[dst_slot].qsa_kv.clock_layer(qs) {
                dst_clk.reset(&self.stream_compute)?;
                let src_p = if let Some(src_clk) = self.slots[src_slot].qsa_kv.clock_layer(qs) {
                    src_clk.host_kv.as_device_ptr()
                } else {
                    self.slots[src_slot].qsa_kv.as_device_ptr(qs)
                };
                // SAFETY: Both host/device KV buffers are mapped for >= kv_bytes.
                unsafe {
                    self.stream_compute.copy_dtod_raw_async(
                        dst_clk.host_kv.as_device_ptr(),
                        src_p,
                        kv_bytes,
                    )?;
                }
            } else {
                let src_p = if let Some(src_clk) = self.slots[src_slot].qsa_kv.clock_layer(qs) {
                    src_clk.host_kv.as_device_ptr()
                } else {
                    self.slots[src_slot].qsa_kv.as_device_ptr(qs)
                };
                let dst_p = self.slots[dst_slot].qsa_kv.as_device_ptr(qs);
                // SAFETY: Both QSA KV buffers are mapped for >= kv_bytes.
                unsafe {
                    self.stream_compute
                        .copy_dtod_raw_async(dst_p, src_p, kv_bytes)?;
                }
            }
            if pool_bytes > 0 {
                // SAFETY: Both QSA idx pool buffers are mapped for >= pool_bytes.
                unsafe {
                    self.stream_compute.copy_dtod_raw_async(
                        self.slots[dst_slot].qsa_idx_pool.as_device_ptr(qs),
                        self.slots[src_slot].qsa_idx_pool.as_device_ptr(qs),
                        pool_bytes,
                    )?;
                }
            }
        }

        self.slots[dst_slot].seq_len = cp_len;
        self.slots[dst_slot].mtp_seq_len = cp_len;
        self.slots[dst_slot].token_history = prefix_tokens;
        self.dflash2_clone_slot_prefix_d2d(src_slot, dst_slot, cp_len)?;
        self.stream_compute.synchronize()
    }

    pub fn snapshot_prefix_checkpoint(&mut self, slot_id: usize) -> Result<u64, String> {
        self.ctx.set_current()?;
        self.flush_pure_vram_async_if_needed()?;
        self.release_held_prefill_macro_vmm()?;
        self.ensure_spec_committed(slot_id)?;
        let hash = self.checkpoints.snapshot_from_slot_staged(
            &self.slots[slot_id],
            Some(&self.scratch.w_f16),
            &self.stream_compute,
        )?;
        if let Some(df) = self.dflash2.as_mut() {
            df.snapshot_checkpoint(slot_id, hash);
        }
        Ok(hash)
    }

    pub fn restore_prefix_checkpoint(
        &mut self,
        slot_id: usize,
        tokens: &[i32],
    ) -> Result<bool, String> {
        self.ctx.set_current()?;
        self.flush_pure_vram_async_if_needed()?;
        self.release_held_prefill_macro_vmm()?;
        if !self.checkpoints.has_checkpoint(tokens) {
            return Ok(false);
        }
        if let Some(sh) = self.spec_shadow_mut(slot_id) {
            sh.verified_m = 0;
            sh.recorded_replay = false;
            sh.needs_commit = false;
            sh.valid = false;
        }
        self.ensure_kv_mapped(slot_id, tokens.len().max(1))?;
        let ok = self
            .checkpoints
            .restore_to_slot(&mut self.slots[slot_id], tokens, &self.stream_compute)?;
        if ok {
            let hash = GdnCheckpointPool::hash_tokens(tokens);
            if let Some(df) = self.dflash2.as_mut() {
                df.restore_checkpoint(slot_id, hash, tokens)?;
            }
        }
        Ok(ok)
    }

    pub fn snapshot_spec_shadow(&mut self, slot_id: usize) -> Result<(), String> {
        self.ctx.set_current()?;
        self.flush_pure_vram_async_if_needed()?;
        self.release_held_prefill_macro_vmm()?;
        self.ensure_spec_committed(slot_id)?;
        self.ensure_spec_shadow_for_slot(slot_id)?;
        let saved_seq = self.slots[slot_id].seq_len;
        let saved_mtp = self.slots[slot_id].mtp_seq_len;
        let saved_tok = self.slots[slot_id].token_history.len();
        let mtp_src = self
            .mtp_head
            .as_ref()
            .map(|mh| (mh.h_flat_buf.as_device_ptr(), mh.h_flat_buf.bytes()));
        {
            let sh = self
                .spec_shadow_mut(slot_id)
                .ok_or_else(|| "snapshot_spec_shadow missing shadow".to_string())?;
            sh.saved_seq_len = saved_seq;
            sh.saved_mtp_seq_len = saved_mtp;
            sh.saved_tok_len = saved_tok;
            sh.verified_m = 0;
            sh.recorded_replay = false;
            sh.needs_commit = false;
            sh.valid = true;
        }
        if let Some((src_ptr, bytes)) = mtp_src {
            if let Some(dst) = self
                .spec_shadow_ref(slot_id)
                .and_then(|sh| sh.saved_mtp_h_flat.as_ref())
            {
                dst.copy_from_dev_async(0, src_ptr, bytes, &self.stream_compute)?;
            }
        }
        Ok(())
    }

    pub fn rollback_spec_shadow(&mut self, slot_id: usize) -> Result<(), String> {
        self.ctx.set_current()?;
        self.flush_pure_vram_async_if_needed()?;
        let (saved_seq, saved_mtp, saved_tok, mtp_copy) = {
            let sh = self
                .spec_shadow_mut(slot_id)
                .ok_or_else(|| "no active MtpSpecShadow".to_string())?;
            if !sh.valid {
                return Err("MtpSpecShadow::restore called without active snapshot".to_string());
            }
            let mtp_copy = sh
                .saved_mtp_h_flat
                .as_ref()
                .map(|b| (b.as_device_ptr(), b.bytes()));
            let out = (sh.saved_seq_len, sh.saved_mtp_seq_len, sh.saved_tok_len, mtp_copy);
            sh.verified_m = 0;
            sh.recorded_replay = false;
            sh.needs_commit = false;
            sh.valid = false;
            out
        };
        let slot = &mut self.slots[slot_id];
        slot.seq_len = saved_seq;
        slot.mtp_seq_len = saved_mtp;
        slot.token_history.truncate(saved_tok);
        if let (Some((src_ptr, bytes)), Some(mh)) = (mtp_copy, &self.mtp_head) {
            mh.h_flat_buf
                .copy_from_dev_async(0, src_ptr, bytes, &self.stream_compute)?;
        }
        if let Some(df) = self.dflash2.as_mut() {
            df.on_spec_rollback(slot_id, saved_seq);
        }
        self.stream_compute.synchronize()
    }

    fn ensure_commit_descs_uploaded(&mut self, slot_id: usize) -> Result<(), String> {
        let already = self
            .spec_shadow_ref(slot_id)
            .and_then(|sh| sh.commit_descs_slot_id)
            == Some(slot_id);
        if already {
            return Ok(());
        }
        let n_gdn = self.cfg.n_gdn_trunk();
        let n_ple = if self.cfg.ple_conv_history_len() > 0 {
            self.cfg.ple_layers.len()
        } else {
            0
        };
        let n_qsa = if self.cfg.has_indexer() {
            self.cfg.n_qsa_trunk()
        } else {
            0
        };
        let mut gdn_descs = vec![GdnCommitLayerDesc::default(); n_gdn.max(1)];
        let mut ple_descs = vec![PleCommitLayerDesc::default(); n_ple.max(1)];
        let mut qsa_descs = vec![QsaCommitLayerDesc::default(); n_qsa.max(1)];

        {
            let sh = self
                .spec_shadow_ref(slot_id)
                .ok_or_else(|| "ensure_commit_descs_uploaded missing shadow".to_string())?;
            let slot = &self.slots[slot_id];
            for layer in &self.layers {
                if let Some(ple) = &layer.ple {
                    if n_ple > 0 {
                        let ps = ple.ple_slot;
                        ple_descs[ps] = PleCommitLayerDesc {
                            normed_ptr: sh.ple_replay_normed[ps].as_device_ptr(),
                            hist_state_ptr: slot.ple_conv_dptr(ps),
                        };
                    }
                }
                match &layer.mixer {
                    MixerLayerDev::Gdn(gdn) => {
                        let gs = gdn.gdn_slot;
                        gdn_descs[gs] = GdnCommitLayerDesc {
                            qkv_in_ptr: sh.gdn_replay_qkv_in[gs].as_device_ptr(),
                            conv_w_ptr: gdn.ssm_conv1d.as_device_ptr(),
                            conv_state_ptr: slot.gdn_conv_dptr(gs),
                            beta_raw_ptr: sh.gdn_replay_beta_raw[gs].as_device_ptr(),
                            alpha_raw_ptr: sh.gdn_replay_alpha_raw[gs].as_device_ptr(),
                            dt_bias_ptr: gdn.ssm_dt_bias.as_device_ptr(),
                            ssm_a_ptr: gdn.ssm_a.as_device_ptr(),
                            s_state_ptr: slot.gdn_s_dptr(gs),
                        };
                    }
                    MixerLayerDev::Qsa(qsa) => {
                        if n_qsa > 0 {
                            let qs = qsa.qsa_slot;
                            qsa_descs[qs] = QsaCommitLayerDesc {
                                k_idx_raw_ptr: sh.qsa_replay_k_idx_raw[qs].as_device_ptr(),
                                k_raw_ring_ptr: slot.qsa_idx_raw_dptr(qs),
                            };
                        }
                    }
                }
            }
            for (gs, gd) in gdn_descs.iter().take(n_gdn).enumerate() {
                if gd.qkv_in_ptr == 0 || gd.conv_state_ptr == 0 || gd.s_state_ptr == 0 {
                    return Err(format!(
                        "ensure_commit_descs_uploaded null gdn desc slot={slot_id} gs={gs}"
                    ));
                }
            }
            for (ps, pd) in ple_descs.iter().take(n_ple).enumerate() {
                if pd.normed_ptr == 0 || pd.hist_state_ptr == 0 {
                    return Err(format!(
                        "ensure_commit_descs_uploaded null ple desc slot={slot_id} ps={ps}"
                    ));
                }
            }
            for (qs, qd) in qsa_descs.iter().take(n_qsa).enumerate() {
                if qd.k_idx_raw_ptr == 0 || qd.k_raw_ring_ptr == 0 {
                    return Err(format!(
                        "ensure_commit_descs_uploaded null qsa desc slot={slot_id} qs={qs}"
                    ));
                }
            }
            if n_gdn > 0 {
                sh.gdn_commit_descs
                    .upload_async(&gdn_descs[..n_gdn], &self.stream_compute)?;
            }
            if n_ple > 0 {
                sh.ple_commit_descs
                    .upload_async(&ple_descs[..n_ple], &self.stream_compute)?;
            }
            if n_qsa > 0 {
                sh.qsa_commit_descs
                    .upload_async(&qsa_descs[..n_qsa], &self.stream_compute)?;
            }
        }
        if let Some(sh) = self.spec_shadow_mut(slot_id) {
            sh.commit_descs_slot_id = Some(slot_id);
        }
        Ok(())
    }

    pub(crate) fn ensure_spec_committed(&mut self, slot_id: usize) -> Result<(), String> {
        let pending = self.spec_shadow_ref(slot_id).and_then(|sh| {
            if sh.valid && sh.needs_commit && sh.verified_m > 0 {
                Some(sh.verified_m)
            } else {
                None
            }
        });
        if let Some(m) = pending {
            self.commit_spec_verify_keep(slot_id, m)?;
        }
        Ok(())
    }

    pub fn commit_spec_verify_keep(
        &mut self,
        slot_id: usize,
        n_keep: usize,
    ) -> Result<(), String> {
        self.ctx.set_current()?;
        self.flush_pure_vram_async_if_needed()?;
        if slot_id >= self.slots.len() {
            return Err(format!(
                "commit_spec_verify_keep invalid slot {slot_id} >= {}",
                self.slots.len()
            ));
        }
        let (saved_seq, saved_mtp_seq, saved_tok, verified_m, recorded_replay, needs_commit) = {
            let sh = self.spec_shadow_ref(slot_id).ok_or_else(|| {
                "commit_spec_verify_keep called without active MtpSpecShadow".to_string()
            })?;
            if !sh.valid {
                return Err("commit_spec_verify_keep called without active snapshot".to_string());
            }
            (
                sh.saved_seq_len,
                sh.saved_mtp_seq_len,
                sh.saved_tok_len,
                sh.verified_m,
                sh.recorded_replay,
                sh.needs_commit,
            )
        };

        if n_keep == 0 {
            return self.rollback_spec_shadow(slot_id);
        }
        if !needs_commit && verified_m > 0 && n_keep == verified_m {
            if let Some(sh) = self.spec_shadow_mut(slot_id) {
                sh.verified_m = 0;
                sh.recorded_replay = false;
                sh.needs_commit = false;
                sh.valid = false;
            }
            return Ok(());
        }
        if !recorded_replay || n_keep > verified_m || n_keep > SPEC_SHADOW_MAX_M {
            return Err(format!(
                "commit_spec_verify_keep invalid state: n_keep={n_keep} verified_m={verified_m} recorded={recorded_replay}"
            ));
        }

        self.ensure_commit_descs_uploaded(slot_id)?;

        let n_gdn = self.cfg.n_gdn_trunk();
        let n_ple = if self.cfg.ple_conv_history_len() > 0 {
            self.cfg.ple_layers.len()
        } else {
            0
        };
        let n_qsa = if self.cfg.has_indexer() {
            self.cfg.n_qsa_trunk()
        } else {
            0
        };
        let hc_dim = self.cfg.hc_dim();
        let conv_ch = self.cfg.gdn_conv_ch();
        let h_k = self.cfg.ssm_group_count;
        let h_v = self.cfg.ssm_time_step_rank;
        let sh = self
            .spec_shadow_ref(slot_id)
            .ok_or_else(|| "commit_spec_verify_keep missing shadow".to_string())?;

        if n_gdn > 0 {
            let mut ld = sh.gdn_commit_descs.as_device_ptr();
            let mut ba = sh.commit_beta_all.as_device_ptr();
            let mut ga = sh.commit_g_all.as_device_ptr();
            let mut dnk = 0u64;
            let mut nk = n_keep as i32;
            let mut ng = n_gdn as i32;
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut cc = conv_ch as i32;
            let mut eps = self.cfg.rms_eps;
            let mut p1 = [
                &mut ld as *mut u64 as *mut c_void,
                &mut ba as *mut u64 as *mut c_void,
                &mut ga as *mut u64 as *mut c_void,
                &mut dnk as *mut u64 as *mut c_void,
                &mut nk as *mut i32 as *mut c_void,
                &mut ng as *mut i32 as *mut c_void,
                &mut hki as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
                &mut eps as *mut f32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_commit_conv_l2_layers ABI.
            unsafe {
                self.k.gdn_commit_conv_l2_layers.launch(
                    ((2 * h_k + h_v + 1) as u32, n_gdn as u32, 1),
                    (128, 1, 1),
                    0,
                    &self.stream_compute,
                    &mut p1,
                )?;
            }

            let mut rm = 0i32;
            let mut p2 = [
                &mut ld as *mut u64 as *mut c_void,
                &mut ba as *mut u64 as *mut c_void,
                &mut ga as *mut u64 as *mut c_void,
                &mut dnk as *mut u64 as *mut c_void,
                &mut nk as *mut i32 as *mut c_void,
                &mut ng as *mut i32 as *mut c_void,
                &mut hki as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
                &mut rm as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_commit_state_layers ABI.
            unsafe {
                self.k.gdn_commit_state_layers.launch(
                    ((h_v * 4) as u32, n_gdn as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream_compute,
                    &mut p2,
                )?;
            }
        }

        if n_ple + n_qsa > 0 {
            let mut pd = sh.ple_commit_descs.as_device_ptr();
            let mut qd = sh.qsa_commit_descs.as_device_ptr();
            let mut dnk = 0u64;
            let mut nk = n_keep as i32;
            let mut sp = saved_seq as i32;
            let mut np = n_ple as i32;
            let mut nq = n_qsa as i32;
            let mut ch = hc_dim as i32;
            let mut p3 = [
                &mut pd as *mut u64 as *mut c_void,
                &mut qd as *mut u64 as *mut c_void,
                &mut dnk as *mut u64 as *mut c_void,
                &mut nk as *mut i32 as *mut c_void,
                &mut sp as *mut i32 as *mut c_void,
                &mut np as *mut i32 as *mut c_void,
                &mut nq as *mut i32 as *mut c_void,
                &mut ch as *mut i32 as *mut c_void,
            ];
            let grid_x = if n_ple > 0 {
                ((hc_dim + 255) / 256) as u32
            } else {
                1u32
            };
            // SAFETY: Argument types match k_spec_commit_ple_qsa_layers ABI.
            unsafe {
                self.k.spec_commit_ple_qsa_layers.launch(
                    (grid_x, (n_ple + n_qsa) as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream_compute,
                    &mut p3,
                )?;
            }
        }

        if let Some(mh) = &self.mtp_head {
            let hc_bytes = hc_dim * 4;
            let src_ptr = sh.res_hc_after.as_device_ptr() + ((n_keep - 1) * hc_bytes) as u64;
            mh.h_flat_buf
                .copy_from_dev_async(0, src_ptr, hc_bytes, &self.stream_compute)?;
        }

        let slot = &mut self.slots[slot_id];
        slot.seq_len = saved_seq + n_keep;
        slot.mtp_seq_len = saved_mtp_seq;
        slot.token_history.truncate(saved_tok + n_keep);
        if let Some(sh) = self.spec_shadow_mut(slot_id) {
            sh.verified_m = 0;
            sh.recorded_replay = false;
            sh.needs_commit = false;
            sh.valid = false;
        }
        Ok(())
    }

    pub fn download_last_full_logits(&self, row: usize) -> Result<Vec<f32>, String> {
        if row >= self.last_logits_m {
            return Err(format!(
                "download_last_full_logits invalid row {row} >= last_logits_m {}",
                self.last_logits_m
            ));
        }
        self.ctx.set_current()?;
        let mut out = vec![0.0f32; self.vocab_size];
        let byte_off = row * self.vocab_size * 4;
        self.scratch
            .logits
            .download_at_async(byte_off, &mut out, &self.stream_compute)?;
        self.stream_compute.synchronize()?;
        Ok(out)
    }

    pub(crate) fn launch_compact_logits_topk64_z(
        &self,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_copy_batch_desc_to_dev(stream)?;
        let mut lg = self.scratch.logits.as_device_ptr();
        let mut desc_p = self.doorbell.d_batch_desc.as_device_ptr();
        let mut pm = self.scratch.compact_part_max.as_device_ptr();
        let mut ps = self.scratch.compact_part_sum.as_device_ptr();
        let mut pi = self.scratch.compact_part_ids.as_device_ptr();
        let mut pv = self.scratch.compact_part_vals.as_device_ptr();
        let mut mi = m as i32;
        let mut vi = self.vocab_size as i32;
        let mut p1 = [
            &mut lg as *mut u64 as *mut c_void,
            &mut desc_p as *mut u64 as *mut c_void,
            &mut pm as *mut u64 as *mut c_void,
            &mut ps as *mut u64 as *mut c_void,
            &mut pi as *mut u64 as *mut c_void,
            &mut pv as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut vi as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_logits_topk64_z_s1 ABI.
        unsafe {
            self.k.logits_topk64_z_s1.launch(
                (COMPACT_LOGITS_PARTS as u32, m as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut p1,
            )?;
        }
        let mut out_p = self.doorbell.m_compact_logits.as_device_ptr();
        let mut np = COMPACT_LOGITS_PARTS as i32;
        let mut p2 = [
            &mut pm as *mut u64 as *mut c_void,
            &mut ps as *mut u64 as *mut c_void,
            &mut pi as *mut u64 as *mut c_void,
            &mut pv as *mut u64 as *mut c_void,
            &mut desc_p as *mut u64 as *mut c_void,
            &mut out_p as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut np as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_logits_topk64_z_s2 ABI.
        unsafe {
            self.k
                .logits_topk64_z_s2
                .launch((m as u32, 1, 1), (256, 1, 1), 0, stream, &mut p2)
        }
    }

    pub(crate) fn read_compact_logits_wire(&self, m: usize) -> Vec<CompactLogitsRow> {
        let mut out = Vec::with_capacity(m);
        let base = self.doorbell.m_compact_logits.as_ptr() as *const CompactLogitsWire;
        for row in 0..m {
            // SAFETY: stream_compute has synchronized after k_logits_topk64_z_s2 wrote m rows.
            let w = unsafe { core::ptr::read_volatile(base.add(row)) };
            let cnt = (w.count.max(0) as usize).min(COMPACT_LOGITS_TOP_K);
            let mut pairs = Vec::with_capacity(cnt);
            for k in 0..cnt {
                let id = w.ids[k];
                if id >= 0 && (id as usize) < self.vocab_size {
                    pairs.push((id as usize, w.vals[k]));
                }
            }
            out.push(CompactLogitsRow {
                max_logit: w.max_logit,
                sum_exp_all: w.sum_exp_all,
                pairs,
            });
        }
        out
    }

    pub fn wait_external_event(&self, ev: &CudaEvent) -> Result<(), String> {
        self.stream_compute.wait_event(ev)
    }

    pub fn flush_expert_profile(&self) -> Result<(), String> {
        let target = crate::vcache::ExpertProfileTarget::from_config(
            self.expert_profile_path.clone(),
            self.expert_profile_ro,
        );
        let _ = self.vcache.flush_profile_target(&target)?;
        Ok(())
    }

    pub fn vram_bytes(&self) -> usize {
        let dense: usize = self.grids.bytes()
            + self.token_embd.bytes()
            + self.output_norm.bytes()
            + self.output_weight.bytes()
            + self
                .draft_head_1bit
                .as_ref()
                .map_or(0, DraftHead1BitDev::vram_bytes)
            + self.layers.iter().map(Qwen4LayerDev::bytes).sum::<usize>()
            + self.mtp_head.as_ref().map_or(0, Qwen4MtpHeadDev::vram_bytes)
            + self.mtp_block.as_ref().map_or(0, Qwen4LayerDev::bytes);
        let slots: usize = self.slots.iter().map(Qwen4SlotState::vram_bytes).sum();
        let shadow = self.spec_shadow.as_ref().map_or(0, MtpSpecShadow::vram_bytes)
            + self
                .spec_shadows_extra
                .iter()
                .filter_map(|o| o.as_ref())
                .map(MtpSpecShadow::vram_bytes)
                .sum::<usize>();
        let dflash2 = self.dflash2.as_ref().map_or(0, Dflash2GpuState::vram_bytes);
        dense
            + slots
            + shadow
            + dflash2
            + self.slot_ptrs.vram_bytes()
            + self.scratch.vram_bytes()
            + self.doorbell.vram_bytes()
            + self.l2pf.vram_bytes()
            + self.vcache.vram_bytes()
    }

    pub fn slot_needs_vmm_grow(&self, slot_id: usize, needed_tokens: usize) -> bool {
        if slot_id >= self.slots.len() {
            return true;
        }
        let need_fixed = self.slots[slot_id].needed_fixed_vmm_chunks();
        let need_kv = self.slots[slot_id].qsa_kv.needed_vmm_chunks(needed_tokens);
        let need_idx = self.slots[slot_id]
            .qsa_idx_pool
            .needed_vmm_chunks(needed_tokens);
        need_fixed + need_kv + need_idx > 0
    }

    pub fn enter_step_deterministic(&mut self) -> Result<(bool, bool), String> {
        self.flush_pure_vram_async_if_needed()?;
        let prev = (self.deterministic, self.vcache.deterministic);
        let pending_dma = self.has_pending_promote || self.vcache.has_pending_promotes();
        if pending_dma || self.scratch.pending_prefill_promote_tokens > 0 {
            self.scratch.pending_prefill_promote_tokens = 0;
            if pending_dma {
                self.ctx.set_current()?;
                self.vcache.flush_pending_promotes()?;
                self.vcache.sync_device_tables(&self.stream_compute)?;
                self.has_pending_promote = false;
                self.cpu_moe
                    .sync_warm_residency(|il, eid| self.vcache.peek(il, eid).is_some());
            }
        }
        self.deterministic = true;
        self.vcache.deterministic = true;
        Ok(prev)
    }

    pub fn restore_step_deterministic(&mut self, prev: (bool, bool)) {
        self.deterministic = prev.0;
        self.vcache.deterministic = prev.1;
    }

    pub(crate) fn ensure_kv_mapped(
        &mut self,
        slot_id: usize,
        needed_tokens: usize,
    ) -> Result<(), String> {
        let need_fixed = self.slots[slot_id].needed_fixed_vmm_chunks();
        let need_kv = self.slots[slot_id].qsa_kv.needed_vmm_chunks(needed_tokens);
        let need_idx = self.slots[slot_id]
            .qsa_idx_pool
            .needed_vmm_chunks(needed_tokens);
        let need_chunks = need_fixed + need_kv + need_idx;
        if need_chunks == 0 {
            return Ok(());
        }
        let mut donors = self.vcache.shrink_for_kv(need_chunks, &self.stream_compute)?;
        if need_fixed > 0 {
            let _ = self.slots[slot_id].ensure_fixed_mapped(
                &self.ctx,
                &mut donors,
                &self.stream_compute,
            )?;
        }
        if need_kv > 0 {
            let _ = self.slots[slot_id]
                .qsa_kv
                .grow_vmm_to(&self.ctx, needed_tokens, &mut donors)?;
        }
        if need_idx > 0 {
            let _ = self.slots[slot_id].qsa_idx_pool.grow_vmm_to(
                &self.ctx,
                needed_tokens,
                &mut donors,
            )?;
        }
        if !donors.is_empty() {
            let _ = self.vcache.regrow_from_kv(donors, &self.stream_compute)?;
        }
        self.cpu_moe
            .sync_warm_residency(|il, eid| self.vcache.peek(il, eid).is_some());
        Ok(())
    }

}
