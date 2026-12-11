use std::ffi::c_void;
use std::time::Instant;
use ti_kv::SeqKvState;
use crate::dfly2::{DFLY_HIDDEN, DFLY_KMAX};
use super::super::{Hy4GpuRuntime, MAX_LOGIT_ROWS};

impl Hy4GpuRuntime {
    pub(super) fn launch_argmax_gpu_only(&self, m: usize) -> Result<(), String> {
        let v = self.weights.manifest.config.vocab as i32;
        let (mut pl, mut po, mut v_i, mut m_i) = (
            self.logits_ptr(),
            self.d_argmax.as_device_ptr(),
            v,
            m as i32,
        );
        // SAFETY: aliased logits buffer holds m * v f32s and d_argmax holds m i32s for m <= MAX_LOGIT_ROWS.
        unsafe {
            let mut a: [*mut c_void; 4] = [
                &mut pl as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
            ];
            self.kernels
                .k_argmax
                .launch((m as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)
        }
    }

    pub fn argmax_gpu(&self, m: usize) -> Result<Vec<i32>, String> {
        if m == 0 || m > MAX_LOGIT_ROWS {
            return Err(format!("argmax_gpu m={m} out of 1..={MAX_LOGIT_ROWS}"));
        }
        self.launch_argmax_gpu_only(m)?;
        let mut out = vec![0i32; m];
        self.d_argmax.download_at_async(0, &mut out, &self.stream)?;
        self.stream.synchronize()?;
        Ok(out)
    }

    pub(in crate::gpu_runtime) fn download_logits_compact_with_z_pinned(
        &mut self,
        n_emit: usize,
        row_margins: &[f32],
        row_inv_temps: &[f32],
        cap: usize,
    ) -> Result<(Vec<Option<(Vec<(usize, f32)>, f64)>>, u64), String> {
        if n_emit == 0 || n_emit > MAX_LOGIT_ROWS || cap == 0 {
            return Ok((vec![None; n_emit], 0));
        }
        assert!(
            row_margins.len() >= n_emit && row_inv_temps.len() >= n_emit,
            "compact_with_z row_margins/row_inv_temps shorter than n_emit={n_emit}"
        );
        let v = self.weights.manifest.config.vocab;
        let n_parts = 32usize;
        let align256 = |n: usize| (n + 255) & !255;
        let pm_bytes = align256(n_emit * n_parts * 4);
        let om_bytes = align256(n_emit * 4);
        let cnt_bytes = align256(n_emit * 4);
        let rm_bytes = align256(n_emit * 4);
        let rit_bytes = align256(n_emit * 4);
        let ids_bytes = align256(n_emit * cap * 4);
        let vals_bytes = align256(n_emit * cap * 4);
        let total_need = pm_bytes + om_bytes + cnt_bytes + rm_bytes + rit_bytes + ids_bytes + vals_bytes;
        if total_need > self.d_kv_b_f32.bytes() {
            return Ok((vec![None; n_emit], 0));
        }
        let base = self.d_kv_b_f32.as_device_ptr();
        let pm_off = 0usize;
        let om_off = pm_bytes;
        let cnt_off = om_off + om_bytes;
        let rm_off = cnt_off + cnt_bytes;
        let rit_off = rm_off + rm_bytes;
        let ids_off = rit_off + rit_bytes;
        let vals_off = ids_off + ids_bytes;

        {
            // SAFETY: h_gpu_tok_w holds at least max_chunk * HY4_TOPK >= 2 * MAX_LOGIT_ROWS f32 elements.
            let stage = unsafe {
                core::slice::from_raw_parts_mut(
                    self.h_gpu_tok_w.as_mut_ptr() as *mut f32,
                    2 * n_emit,
                )
            };
            stage[..n_emit].copy_from_slice(&row_margins[..n_emit]);
            stage[n_emit..2 * n_emit].copy_from_slice(&row_inv_temps[..n_emit]);
            self.d_kv_b_f32
                .upload_at_async(rm_off, &stage[..n_emit], &self.stream)?;
            self.d_kv_b_f32
                .upload_at_async(rit_off, &stage[n_emit..2 * n_emit], &self.stream)?;
        }

        self.launch_hy4_logits_compact_v2(
            self.logits_ptr(),
            base + pm_off as u64,
            base + om_off as u64,
            base + ids_off as u64,
            base + vals_off as u64,
            base + cnt_off as u64,
            self.d_logits_sum_exp.as_device_ptr(),
            base + rm_off as u64,
            base + rit_off as u64,
            v,
            n_emit,
            row_margins[0],
            row_inv_temps[0],
            cap,
            n_parts,
        )?;
        let pcie_bytes = ((2 * n_emit + 2 * n_emit * cap) * 4) as u64;
        let se_bytes = align256(n_emit * 4);
        let host_need = cnt_bytes + se_bytes + ids_bytes + vals_bytes;
        if host_need <= self.h_logits.bytes() {
            let h_ptr = self.h_logits.as_mut_ptr();
            // SAFETY: h_logits holds >= host_need bytes and the 256B-aligned slices are disjoint.
            let (counts_s, se_s, ids_s, vals_s) = unsafe {
                let c = core::slice::from_raw_parts_mut(h_ptr as *mut u32, n_emit);
                let s = core::slice::from_raw_parts_mut(h_ptr.add(cnt_bytes) as *mut f32, n_emit);
                let i = core::slice::from_raw_parts_mut(
                    h_ptr.add(cnt_bytes + se_bytes) as *mut i32,
                    n_emit * cap,
                );
                let f = core::slice::from_raw_parts_mut(
                    h_ptr.add(cnt_bytes + se_bytes + ids_bytes) as *mut f32,
                    n_emit * cap,
                );
                (c, s, i, f)
            };
            self.d_kv_b_f32
                .download_at_async(cnt_off, counts_s, &self.stream)?;
            self.d_logits_sum_exp
                .download_at_async(0, se_s, &self.stream)?;
            self.d_kv_b_f32
                .download_at_async(ids_off, ids_s, &self.stream)?;
            self.d_kv_b_f32
                .download_at_async(vals_off, vals_s, &self.stream)?;
            self.stream.synchronize()?;
            let mut out = Vec::with_capacity(n_emit);
            for row in 0..n_emit {
                let cnt = counts_s[row] as usize;
                let z = se_s[row] as f64;
                if cnt == 0 || cnt > cap || !z.is_finite() {
                    out.push(None);
                } else {
                    let mut pairs = Vec::with_capacity(cnt);
                    let base_i = row * cap;
                    let mut valid = true;
                    for j in 0..cnt {
                        let id = ids_s[base_i + j];
                        if id < 0 || (id as usize) >= v {
                            valid = false;
                            break;
                        }
                        pairs.push((id as usize, vals_s[base_i + j]));
                    }
                    if valid {
                        out.push(Some((pairs, z)));
                    } else {
                        out.push(None);
                    }
                }
            }
            return Ok((out, pcie_bytes));
        }
        let mut counts = vec![0u32; n_emit];
        let mut sum_exps = vec![0.0f32; n_emit];
        let mut ids = vec![0i32; n_emit * cap];
        let mut vals = vec![0.0f32; n_emit * cap];
        self.d_kv_b_f32
            .download_at_async(cnt_off, &mut counts, &self.stream)?;
        self.d_logits_sum_exp
            .download_at_async(0, &mut sum_exps, &self.stream)?;
        self.d_kv_b_f32
            .download_at_async(ids_off, &mut ids, &self.stream)?;
        self.d_kv_b_f32
            .download_at_async(vals_off, &mut vals, &self.stream)?;
        self.stream.synchronize()?;
        let mut out = Vec::with_capacity(n_emit);
        for row in 0..n_emit {
            let cnt = counts[row] as usize;
            let z = sum_exps[row] as f64;
            if cnt == 0 || cnt > cap || !z.is_finite() {
                out.push(None);
            } else {
                let mut pairs = Vec::with_capacity(cnt);
                let base_i = row * cap;
                let mut valid = true;
                for j in 0..cnt {
                    let id = ids[base_i + j];
                    if id < 0 || (id as usize) >= v {
                        valid = false;
                        break;
                    }
                    pairs.push((id as usize, vals[base_i + j]));
                }
                if valid {
                    out.push(Some((pairs, z)));
                } else {
                    out.push(None);
                }
            }
        }
        Ok((out, pcie_bytes))
    }

    pub(in crate::gpu_runtime) fn download_logits_compact_pinned(
        &mut self,
        n_emit: usize,
        margin: f32,
        cap: usize,
    ) -> Result<(Vec<Option<Vec<(usize, f32)>>>, u64), String> {
        if n_emit == 0 || n_emit > MAX_LOGIT_ROWS || cap == 0 {
            return Ok((vec![None; n_emit], 0));
        }
        let v = self.weights.manifest.config.vocab;
        let n_parts = 32usize;
        let align256 = |n: usize| (n + 255) & !255;
        let pm_bytes = align256(n_emit * n_parts * 4);
        let om_bytes = align256(n_emit * 4);
        let cnt_bytes = align256(n_emit * 4);
        let ids_bytes = align256(n_emit * cap * 4);
        let vals_bytes = align256(n_emit * cap * 4);
        let total_need = pm_bytes + om_bytes + cnt_bytes + ids_bytes + vals_bytes;
        if total_need > self.d_kv_b_f32.bytes() {
            return Ok((vec![None; n_emit], 0));
        }
        let base = self.d_kv_b_f32.as_device_ptr();
        let pm_off = 0usize;
        let om_off = pm_bytes;
        let cnt_off = om_off + om_bytes;
        let ids_off = cnt_off + cnt_bytes;
        let vals_off = ids_off + ids_bytes;
        self.launch_hy4_logits_compact(
            self.logits_ptr(),
            base + pm_off as u64,
            base + om_off as u64,
            base + ids_off as u64,
            base + vals_off as u64,
            base + cnt_off as u64,
            v,
            n_emit,
            margin,
            cap,
            n_parts,
        )?;
        let pcie_bytes = ((n_emit + 2 * n_emit * cap) * 4) as u64;
        let host_need = cnt_bytes + ids_bytes + vals_bytes;
        if host_need <= self.h_logits.bytes() {
            let h_ptr = self.h_logits.as_mut_ptr();
            // SAFETY: h_logits holds >= host_need bytes and the 256B-aligned slices are disjoint.
            let (counts_s, ids_s, vals_s) = unsafe {
                let c = core::slice::from_raw_parts_mut(h_ptr as *mut u32, n_emit);
                let i = core::slice::from_raw_parts_mut(h_ptr.add(cnt_bytes) as *mut i32, n_emit * cap);
                let f = core::slice::from_raw_parts_mut(
                    h_ptr.add(cnt_bytes + ids_bytes) as *mut f32,
                    n_emit * cap,
                );
                (c, i, f)
            };
            self.d_kv_b_f32
                .download_at_async(cnt_off, counts_s, &self.stream)?;
            self.d_kv_b_f32
                .download_at_async(ids_off, ids_s, &self.stream)?;
            self.d_kv_b_f32
                .download_at_async(vals_off, vals_s, &self.stream)?;
            self.stream.synchronize()?;
            let mut out = Vec::with_capacity(n_emit);
            for row in 0..n_emit {
                let cnt = counts_s[row] as usize;
                if cnt == 0 || cnt > cap {
                    out.push(None);
                } else {
                    let mut pairs = Vec::with_capacity(cnt);
                    let base_i = row * cap;
                    let mut valid = true;
                    for j in 0..cnt {
                        let id = ids_s[base_i + j];
                        if id < 0 || (id as usize) >= v {
                            valid = false;
                            break;
                        }
                        pairs.push((id as usize, vals_s[base_i + j]));
                    }
                    if valid {
                        out.push(Some(pairs));
                    } else {
                        out.push(None);
                    }
                }
            }
            return Ok((out, pcie_bytes));
        }
        let mut counts = vec![0u32; n_emit];
        let mut ids = vec![0i32; n_emit * cap];
        let mut vals = vec![0.0f32; n_emit * cap];
        self.d_kv_b_f32
            .download_at_async(cnt_off, &mut counts, &self.stream)?;
        self.d_kv_b_f32
            .download_at_async(ids_off, &mut ids, &self.stream)?;
        self.d_kv_b_f32
            .download_at_async(vals_off, &mut vals, &self.stream)?;
        self.stream.synchronize()?;
        let mut out = Vec::with_capacity(n_emit);
        for row in 0..n_emit {
            let cnt = counts[row] as usize;
            if cnt == 0 || cnt > cap {
                out.push(None);
            } else {
                let mut pairs = Vec::with_capacity(cnt);
                let base_i = row * cap;
                let mut valid = true;
                for j in 0..cnt {
                    let id = ids[base_i + j];
                    if id < 0 || (id as usize) >= v {
                        valid = false;
                        break;
                    }
                    pairs.push((id as usize, vals[base_i + j]));
                }
                if valid {
                    out.push(Some(pairs));
                } else {
                    out.push(None);
                }
            }
        }
        Ok((out, pcie_bytes))
    }

    pub fn snapshot_swa_for_spec(&mut self, swa_slots: &[usize]) -> Result<(), String> {
        self.swa_snap_active = false;
        self.swa_snap_n_slots = 0;
        let Some(ref dfly) = self.dfly else {
            return Ok(());
        };
        let n_swa = self.kv_pool.n_swa_layers;
        let n_slots = swa_slots.len().min(DFLY_KMAX);
        if n_slots == 0 {
            return Ok(());
        }
        if n_swa == 0 {
            self.swa_snap_active = true;
            self.swa_snap_n_slots = n_slots;
            return Ok(());
        }
        let t_dfly = Instant::now();
        let slot_bytes = self.kv_pool.dtype.slot_bytes() as i32;
        {
            // SAFETY: h_pos holds at least n_slots <= DFLY_KMAX i32 elements.
            let h_s = unsafe {
                core::slice::from_raw_parts_mut(self.h_pos.as_mut_ptr() as *mut i32, n_slots)
            };
            for (i, &s) in swa_slots[..n_slots].iter().enumerate() {
                h_s[i] = s as i32;
            }
            dfly.d_swa_snap_slots.upload_async(h_s, &self.stream)?;
        }
        let (mut pswa, mut pbak, mut psl) = (
            self.d_swa_kv.as_device_ptr(),
            dfly.d_swa_backup.as_device_ptr(),
            dfly.d_swa_snap_slots.as_device_ptr(),
        );
        let (mut nl_i, mut ns_i, mut lstr, mut sb_i) = (
            n_swa as i32,
            n_slots as i32,
            self.swa_layer_stride,
            slot_bytes,
        );
        // SAFETY: d_swa_kv and d_swa_backup hold n_swa layers x n_slots <= DFLY_KMAX slots.
        unsafe {
            let mut a: [*mut c_void; 7] = [
                &mut pswa as *mut _ as *mut c_void,
                &mut pbak as *mut _ as *mut c_void,
                &mut psl as *mut _ as *mut c_void,
                &mut nl_i as *mut _ as *mut c_void,
                &mut ns_i as *mut _ as *mut c_void,
                &mut lstr as *mut _ as *mut c_void,
                &mut sb_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_swa_snapshot.launch(
                (n_swa as u32, n_slots as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )?;
        }
        self.swa_snap_active = true;
        self.swa_snap_n_slots = n_slots;
        self.telemetry.dfly2_us = self
            .telemetry
            .dfly2_us
            .saturating_add(t_dfly.elapsed().as_micros() as u64);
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
        let t_dfly = Instant::now();
        let has_dfly = self.dfly.is_some();
        if let Some(ref mut dfly) = self.dfly {
            let ring = seq.swa_ring_id;
            if ring < dfly.has_hidden.len() {
                dfly.d_h_slots.copy_from_dev_async(
                    ring * DFLY_HIDDEN * 4,
                    self.d_cur.as_device_ptr() + (accepted_row * DFLY_HIDDEN * 4) as u64,
                    DFLY_HIDDEN * 4,
                    &self.stream,
                )?;
                dfly.has_hidden[ring] = true;
            }
            let n_swa = self.kv_pool.n_swa_layers;
            let n_slots = all_swa_slots.len().min(DFLY_KMAX);
            if n_swa > 0 && rollback_from < n_slots {
                let slot_bytes = self.kv_pool.dtype.slot_bytes() as i32;
                let (mut pswa, mut pbak, mut psl) = (
                    self.d_swa_kv.as_device_ptr(),
                    dfly.d_swa_backup.as_device_ptr(),
                    dfly.d_swa_snap_slots.as_device_ptr(),
                );
                let (mut nl_i, mut st_i, mut ns_i, mut lstr, mut sb_i) = (
                    n_swa as i32,
                    rollback_from as i32,
                    n_slots as i32,
                    self.swa_layer_stride,
                    slot_bytes,
                );
                // SAFETY: d_swa_kv and d_swa_backup hold n_swa layers x n_slots <= DFLY_KMAX slots.
                unsafe {
                    let mut a: [*mut c_void; 8] = [
                        &mut pswa as *mut _ as *mut c_void,
                        &mut pbak as *mut _ as *mut c_void,
                        &mut psl as *mut _ as *mut c_void,
                        &mut nl_i as *mut _ as *mut c_void,
                        &mut st_i as *mut _ as *mut c_void,
                        &mut ns_i as *mut _ as *mut c_void,
                        &mut lstr as *mut _ as *mut c_void,
                        &mut sb_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_swa_restore.launch(
                        (n_swa as u32, (n_slots - rollback_from) as u32, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
        }
        self.sync_dfly_top_g_accepted(seq.swa_ring_id, accepted_row, new_len)?;
        self.kv_pool.rollback_seq(seq, new_len);
        if self.vcache.in_spec_verify() {
            self.vcache.commit_spec_verify(accepted_row);
        }
        self.swa_snap_active = false;
        self.swa_snap_n_slots = 0;
        if has_dfly {
            self.telemetry.dfly2_us = self
                .telemetry
                .dfly2_us
                .saturating_add(t_dfly.elapsed().as_micros() as u64);
        }
        Ok(())
    }

    pub fn finish_batched_spec_slot(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        accepted_row: usize,
        _swa_slot: usize,
        backup_idx: usize,
        rejected: bool,
    ) -> Result<(), String> {
        let t_dfly = Instant::now();
        let has_dfly = self.dfly.is_some();
        if let Some(ref mut dfly) = self.dfly {
            let ring = seq.swa_ring_id;
            if ring < dfly.has_hidden.len() {
                dfly.d_h_slots.copy_from_dev_async(
                    ring * DFLY_HIDDEN * 4,
                    self.d_cur.as_device_ptr() + (accepted_row * DFLY_HIDDEN * 4) as u64,
                    DFLY_HIDDEN * 4,
                    &self.stream,
                )?;
                dfly.has_hidden[ring] = true;
            }
            let n_swa = self.kv_pool.n_swa_layers;
            let n_slots = self.swa_snap_n_slots.min(DFLY_KMAX);
            if rejected && n_swa > 0 && backup_idx < n_slots {
                let slot_bytes = self.kv_pool.dtype.slot_bytes() as i32;
                let (mut pswa, mut pbak, mut psl) = (
                    self.d_swa_kv.as_device_ptr(),
                    dfly.d_swa_backup.as_device_ptr(),
                    dfly.d_swa_snap_slots.as_device_ptr(),
                );
                let (mut nl_i, mut st_i, mut ns_i, mut lstr, mut sb_i) = (
                    n_swa as i32,
                    backup_idx as i32,
                    n_slots as i32,
                    self.swa_layer_stride,
                    slot_bytes,
                );
                // SAFETY: d_swa_kv and d_swa_backup hold n_swa layers x n_slots <= DFLY_KMAX slots.
                unsafe {
                    let mut a: [*mut c_void; 8] = [
                        &mut pswa as *mut _ as *mut c_void,
                        &mut pbak as *mut _ as *mut c_void,
                        &mut psl as *mut _ as *mut c_void,
                        &mut nl_i as *mut _ as *mut c_void,
                        &mut st_i as *mut _ as *mut c_void,
                        &mut ns_i as *mut _ as *mut c_void,
                        &mut lstr as *mut _ as *mut c_void,
                        &mut sb_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_swa_restore.launch(
                        (n_swa as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
        }
        self.sync_dfly_top_g_accepted(seq.swa_ring_id, accepted_row, new_len)?;
        self.kv_pool.rollback_seq(seq, new_len);
        if !rejected && accepted_row < 32 {
            self.batched_spec_acc_mask |= 1u32 << (accepted_row as u32);
        }
        if backup_idx < self.batched_slot_meta.len() {
            let (used_suf, ring, conf_1) = self.batched_slot_meta[backup_idx];
            if used_suf {
                if let Some(suf) = self.batched_suffix.get_mut(ring) {
                    suf.observe(1, if rejected { 0 } else { 1 });
                }
            } else {
                if !rejected {
                    self.batched_dfly_accepted_count =
                        self.batched_dfly_accepted_count.saturating_add(1);
                }
                if let Some(ref mut ctrl) = self.dfly_ctrl {
                    ctrl.observe_batched_conf(conf_1, !rejected);
                }
            }
        }
        if has_dfly {
            self.telemetry.dfly2_us = self
                .telemetry
                .dfly2_us
                .saturating_add(t_dfly.elapsed().as_micros() as u64);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn finish_batched_spec_slot_multi(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        accepted_row: usize,
        _swa_slots: &[usize],
        backup_start: usize,
        accepted_k: usize,
        drafted_k: usize,
    ) -> Result<(), String> {
        if drafted_k == 0 {
            return Ok(());
        }
        let t_dfly = Instant::now();
        let has_dfly = self.dfly.is_some();
        if let Some(ref mut dfly) = self.dfly {
            let ring = seq.swa_ring_id;
            if ring < dfly.has_hidden.len() {
                dfly.d_h_slots.copy_from_dev_async(
                    ring * DFLY_HIDDEN * 4,
                    self.d_cur.as_device_ptr() + (accepted_row * DFLY_HIDDEN * 4) as u64,
                    DFLY_HIDDEN * 4,
                    &self.stream,
                )?;
                dfly.has_hidden[ring] = true;
            }
            let n_swa = self.kv_pool.n_swa_layers;
            let n_slots = self.swa_snap_n_slots.min(DFLY_KMAX);
            let rej_start = backup_start.saturating_add(accepted_k);
            let rej_end = backup_start.saturating_add(drafted_k).min(n_slots);
            if n_swa > 0 && rej_start < rej_end {
                let slot_bytes = self.kv_pool.dtype.slot_bytes() as i32;
                let (mut pswa, mut pbak, mut psl) = (
                    self.d_swa_kv.as_device_ptr(),
                    dfly.d_swa_backup.as_device_ptr(),
                    dfly.d_swa_snap_slots.as_device_ptr(),
                );
                let (mut nl_i, mut st_i, mut ns_i, mut lstr, mut sb_i) = (
                    n_swa as i32,
                    rej_start as i32,
                    n_slots as i32,
                    self.swa_layer_stride,
                    slot_bytes,
                );
                // SAFETY: d_swa_kv and d_swa_backup hold n_swa layers x n_slots <= DFLY_KMAX slots.
                unsafe {
                    let mut a: [*mut c_void; 8] = [
                        &mut pswa as *mut _ as *mut c_void,
                        &mut pbak as *mut _ as *mut c_void,
                        &mut psl as *mut _ as *mut c_void,
                        &mut nl_i as *mut _ as *mut c_void,
                        &mut st_i as *mut _ as *mut c_void,
                        &mut ns_i as *mut _ as *mut c_void,
                        &mut lstr as *mut _ as *mut c_void,
                        &mut sb_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_swa_restore.launch(
                        (n_swa as u32, (rej_end - rej_start) as u32, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
        }
        self.sync_dfly_top_g_accepted(seq.swa_ring_id, accepted_row, new_len)?;
        self.kv_pool.rollback_seq(seq, new_len);
        if accepted_k > 0 {
            let first_acc_row = accepted_row.saturating_add(1).saturating_sub(accepted_k);
            for r in first_acc_row..=accepted_row {
                if r < 32 {
                    self.batched_spec_acc_mask |= 1u32 << (r as u32);
                }
            }
        }
        if backup_start < self.batched_slot_meta.len() {
            let (used_suf, ring, conf_1) = self.batched_slot_meta[backup_start];
            if used_suf {
                if let Some(suf) = self.batched_suffix.get_mut(ring) {
                    suf.observe(drafted_k, accepted_k);
                }
            } else {
                self.batched_dfly_accepted_count =
                    self.batched_dfly_accepted_count.saturating_add(accepted_k);
                if let Some(ref mut ctrl) = self.dfly_ctrl {
                    ctrl.observe_batched_conf(conf_1, accepted_k >= 1);
                }
            }
        }
        if has_dfly {
            self.telemetry.dfly2_us = self
                .telemetry
                .dfly2_us
                .saturating_add(t_dfly.elapsed().as_micros() as u64);
        }
        Ok(())
    }

    pub(in crate::gpu_runtime) fn on_spec_outcome(&mut self, drafted: usize, accepted: usize, entropy_nats: f32) {
        if self.last_spec_was_batched {
            if self.vcache.in_spec_verify() {
                self.vcache.commit_spec_rows_mask_batch(
                    self.batched_spec_acc_mask,
                    self.batched_spec_base_c.saturating_add(accepted),
                    self.batched_spec_base_c.max(1),
                );
            }
            self.swa_snap_active = false;
            self.swa_snap_n_slots = 0;
            if let Some(ref mut ctrl) = self.dfly_ctrl {
                ctrl.observe_batched_spec_outcome(
                    self.batched_spec_base_c,
                    self.last_step_m,
                    self.last_step_ms,
                    self.dfly_last_draft_ms,
                    self.batched_dfly_drafted_count,
                    accepted,
                );
            }
            if self.batched_dfly_drafted_count > 0 {
                if self.batched_dfly_accepted_count == 0 {
                    self.batched_dfly_zero_streak =
                        self.batched_dfly_zero_streak.saturating_add(1);
                    if self.batched_dfly_zero_streak >= 2 {
                        let sh = self.batched_dfly_zero_streak.saturating_sub(2).min(2);
                        self.batched_dfly_cooldown = (4u32 << sh).min(12);
                    }
                } else {
                    self.batched_dfly_zero_streak = 0;
                    self.batched_dfly_cooldown = 0;
                }
            }
        } else if let Some(ref mut ctrl) = self.dfly_ctrl {
            let n_c = self.dfly_last_n_confs.min(DFLY_KMAX);
            ctrl.observe_step(
                drafted,
                accepted,
                &self.dfly_last_confs[..n_c],
                self.last_step_m,
                self.last_step_ms,
                self.dfly_last_draft_ms,
                entropy_nats,
                self.dfly_last_used_suffix,
            );
        }
    }

    pub(in crate::gpu_runtime) fn on_decode_entropy(&mut self, batch_m: usize, entropy_nats: f32) {
        if batch_m == 1 && entropy_nats >= 0.0 {
            if let Some(ref mut ctrl) = self.dfly_ctrl {
                ctrl.entropy_gate.observe_entropy(entropy_nats);
            }
        }
    }
}
