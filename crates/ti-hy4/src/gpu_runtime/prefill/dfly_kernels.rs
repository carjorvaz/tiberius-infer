use std::ffi::c_void;
use ti_format::WeightFormat;
use ti_kv::KV_BLOCK_SIZE;
use crate::weights::weight_fmt_to_sk;
use super::super::Hy4GpuRuntime;

impl Hy4GpuRuntime {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_dfly_batch_k1_paged_attn_tc(
        &self,
        qa_dptr: u64,
        target_cache_dptr: u64,
        draft_cache_dptr: u64,
        sinks_dptr: u64,
        ctx_dptr: u64,
        block_tables_dptr: u64,
        max_blocks: usize,
        anchor_pos_arr_dptr: u64,
        kv_q8_i: i32,
        fp16_i: i32,
        nh: usize,
        b: usize,
        want_splits: usize,
    ) -> Result<(), String> {
        let align256 = |n: usize| (n + 255) & !255;
        let mut split_kv = want_splits.clamp(1, 32);
        let mut part_acc_ptr = 0u64;
        let mut part_m_ptr = 0u64;
        let mut part_l_ptr = 0u64;
        if split_kv > 1 {
            let cap_slots = 8usize.max(b) * nh * split_kv;
            let cap_need = align256(cap_slots * 512 * 4) + 2 * align256(cap_slots * 4);
            let slots = b * nh * split_kv;
            let acc_bytes = align256(slots * 512 * 4);
            let ml_bytes = align256(slots * 4);
            if cap_need <= self.d_kv_b_f32.bytes() {
                let base = self.d_kv_b_f32.as_device_ptr();
                part_acc_ptr = base;
                part_m_ptr = base + acc_bytes as u64;
                part_l_ptr = part_m_ptr + ml_bytes as u64;
            } else {
                split_kv = 1;
            }
        }
        let (mut pqa, mut ptc, mut pdc, mut ps, mut pctx) = (
            qa_dptr,
            target_cache_dptr,
            draft_cache_dptr,
            sinks_dptr,
            ctx_dptr,
        );
        let (mut pacc, mut pm, mut pl, mut pbt, mut panc) = (
            part_acc_ptr,
            part_m_ptr,
            part_l_ptr,
            block_tables_dptr,
            anchor_pos_arr_dptr,
        );
        let (mut mb_i, mut bs_i, mut kq8_i, mut fr, mut nh_i, mut b_i, mut skv_i) = (
            max_blocks as i32,
            KV_BLOCK_SIZE as i32,
            kv_q8_i,
            fp16_i,
            nh as i32,
            b as i32,
            split_kv as i32,
        );
        // SAFETY: batched dfly2 K=1 paged attention buffers and split-KV partials stay within allocated device memory.
        unsafe {
            let mut a: [*mut c_void; 17] = [
                &mut pqa as *mut _ as *mut c_void,
                &mut ptc as *mut _ as *mut c_void,
                &mut pdc as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut pctx as *mut _ as *mut c_void,
                &mut pacc as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut pl as *mut _ as *mut c_void,
                &mut pbt as *mut _ as *mut c_void,
                &mut mb_i as *mut _ as *mut c_void,
                &mut bs_i as *mut _ as *mut c_void,
                &mut panc as *mut _ as *mut c_void,
                &mut kq8_i as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void,
                &mut b_i as *mut _ as *mut c_void,
                &mut skv_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_batch_k1_attn_tc_split.launch(
                (((nh + 15) / 16) as u32, split_kv as u32, b as u32),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )?;
            if split_kv > 1 {
                let mut ar: [*mut c_void; 8] = [
                    &mut pacc as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pl as *mut _ as *mut c_void,
                    &mut pctx as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut skv_i as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels.k_mla_paged_attn_tc_reduce.launch(
                    (nh as u32, b as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut ar,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_dfly_batch_k1_paged_attn_sparse_tc(
        &self,
        qa_dptr: u64,
        target_cache_dptr: u64,
        draft_cache_dptr: u64,
        sinks_dptr: u64,
        ctx_dptr: u64,
        block_tables_dptr: u64,
        top_g_dptr: u64,
        top_g_pos_arr_dptr: u64,
        max_blocks: usize,
        anchor_pos_arr_dptr: u64,
        kv_q8_i: i32,
        fp16_i: i32,
        nh: usize,
        b: usize,
        want_splits: usize,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let n_top = cfg.index_topk / cfg.kpool - 1;
        let align256 = |n: usize| (n + 255) & !255;
        let mut split_kv = want_splits.clamp(1, 32);
        let mut part_acc_ptr = 0u64;
        let mut part_m_ptr = 0u64;
        let mut part_l_ptr = 0u64;
        if split_kv > 1 {
            let cap_slots = 8usize.max(b) * nh * split_kv;
            let cap_need = align256(cap_slots * 512 * 4) + 2 * align256(cap_slots * 4);
            let slots = b * nh * split_kv;
            let acc_bytes = align256(slots * 512 * 4);
            let ml_bytes = align256(slots * 4);
            if cap_need <= self.d_kv_b_f32.bytes() {
                let base = self.d_kv_b_f32.as_device_ptr();
                part_acc_ptr = base;
                part_m_ptr = base + acc_bytes as u64;
                part_l_ptr = part_m_ptr + ml_bytes as u64;
            } else {
                split_kv = 1;
            }
        }
        let (mut pqa, mut ptc, mut pdc, mut ps, mut pctx) = (
            qa_dptr,
            target_cache_dptr,
            draft_cache_dptr,
            sinks_dptr,
            ctx_dptr,
        );
        let (mut pacc, mut pm, mut pl, mut pbt, mut ptg, mut ptgp, mut panc) = (
            part_acc_ptr,
            part_m_ptr,
            part_l_ptr,
            block_tables_dptr,
            top_g_dptr,
            top_g_pos_arr_dptr,
            anchor_pos_arr_dptr,
        );
        let (
            mut mb_i,
            mut bs_i,
            mut nt_i,
            mut itk_i,
            mut kp_i,
            mut kq8_i,
            mut fr,
            mut nh_i,
            mut b_i,
            mut skv_i,
        ) = (
            max_blocks as i32,
            KV_BLOCK_SIZE as i32,
            n_top as i32,
            cfg.index_topk as i32,
            cfg.kpool as i32,
            kv_q8_i,
            fp16_i,
            nh as i32,
            b as i32,
            split_kv as i32,
        );
        // SAFETY: batched sparse dfly2 paged attention buffers, top_g, and split-KV partials stay within device memory.
        unsafe {
            let mut a: [*mut c_void; 22] = [
                &mut pqa as *mut _ as *mut c_void,
                &mut ptc as *mut _ as *mut c_void,
                &mut pdc as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut pctx as *mut _ as *mut c_void,
                &mut pacc as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut pl as *mut _ as *mut c_void,
                &mut pbt as *mut _ as *mut c_void,
                &mut ptg as *mut _ as *mut c_void,
                &mut ptgp as *mut _ as *mut c_void,
                &mut mb_i as *mut _ as *mut c_void,
                &mut bs_i as *mut _ as *mut c_void,
                &mut panc as *mut _ as *mut c_void,
                &mut nt_i as *mut _ as *mut c_void,
                &mut itk_i as *mut _ as *mut c_void,
                &mut kp_i as *mut _ as *mut c_void,
                &mut kq8_i as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void,
                &mut b_i as *mut _ as *mut c_void,
                &mut skv_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_batch_k1_attn_sparse_tc_split.launch(
                (((nh + 15) / 16) as u32, split_kv as u32, b as u32),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )?;
            if split_kv > 1 {
                let mut ar: [*mut c_void; 8] = [
                    &mut pacc as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pl as *mut _ as *mut c_void,
                    &mut pctx as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut skv_i as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels.k_mla_paged_attn_tc_reduce.launch(
                    (nh as u32, b as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut ar,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_dfly_mtp_prep_q8_batched(
        &self,
        d_h_dptr: u64,
        h_slots_dptr: u64,
        ring_ids_dptr: u64,
        mtp_enorm_dptr: u64,
        mtp_hnorm_dptr: u64,
        hcin_opt_dptr: u64,
        d: usize,
        h_row_stride: usize,
        n_req: usize,
        eps: f32,
        fp16_i: i32,
        hi: bool,
    ) -> Result<(), String> {
        let (mut ph, mut psl, mut pring, mut pen, mut phn, mut phcin, mut pq12, mut pds4) = (
            d_h_dptr,
            h_slots_dptr,
            ring_ids_dptr,
            mtp_enorm_dptr,
            mtp_hnorm_dptr,
            hcin_opt_dptr,
            self.d_q12.as_device_ptr(),
            self.d_ds4.as_device_ptr(),
        );
        let (mut d_i, mut st_i, mut nr_i, mut eps_f, mut fr, mut hi_i) = (
            d as i32,
            h_row_stride as i32,
            n_req as i32,
            eps,
            fp16_i,
            if hi { 1i32 } else { 0i32 },
        );
        // SAFETY: batched dfly2 MTP prep inputs and Q8 scratch cover n_req x (2*d) elements.
        unsafe {
            let mut a: [*mut c_void; 14] = [
                &mut ph as *mut _ as *mut c_void,
                &mut psl as *mut _ as *mut c_void,
                &mut pring as *mut _ as *mut c_void,
                &mut pen as *mut _ as *mut c_void,
                &mut phn as *mut _ as *mut c_void,
                &mut phcin as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut st_i as *mut _ as *mut c_void,
                &mut nr_i as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_mtp_prep_q8_batched.launch(
                (n_req as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_dfly_mtp_add_batched(
        &self,
        d_h_dptr: u64,
        gate_dptr: u64,
        delta_dptr: u64,
        d: usize,
        h_row_stride: usize,
        n_req: usize,
    ) -> Result<(), String> {
        let (mut ph, mut pg, mut pdel) = (d_h_dptr, gate_dptr, delta_dptr);
        let (mut d_i, mut st_i, mut nr_i) = (d as i32, h_row_stride as i32, n_req as i32);
        // SAFETY: d_h, gate, and delta cover n_req strided rows of d elements.
        unsafe {
            let mut a: [*mut c_void; 6] = [
                &mut ph as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut pdel as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut st_i as *mut _ as *mut c_void,
                &mut nr_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_mtp_add_batched.launch(
                (((d + 255) / 256) as u32, n_req as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_dfly_hc_prep_q8(
        &self,
        embed_w_s8k_dptr: u64,
        ids_dptr: u64,
        hf_base_dptr: u64,
        hf_row_stride: usize,
        hf_row_off: usize,
        hc_hidden_norm_dptr: u64,
        hc_embed_norm_dptr: u64,
        hcin_opt_dptr: u64,
        d: usize,
        m: usize,
        eps: f32,
        fp16_i: i32,
        hi: bool,
    ) -> Result<(), String> {
        let (mut pew, mut pids, mut phf, mut phn, mut pen, mut phcin, mut pq12, mut pds4) = (
            embed_w_s8k_dptr,
            ids_dptr,
            hf_base_dptr,
            hc_hidden_norm_dptr,
            hc_embed_norm_dptr,
            hcin_opt_dptr,
            self.d_q12.as_device_ptr(),
            self.d_ds4.as_device_ptr(),
        );
        let (mut st_i, mut off_i, mut d_i, mut m_i, mut eps_f, mut fr, mut hi_i) = (
            hf_row_stride as i32,
            hf_row_off as i32,
            d as i32,
            m as i32,
            eps,
            fp16_i,
            if hi { 1i32 } else { 0i32 },
        );
        // SAFETY: embed_w_s8k, ids, hf_base, norm weights, and Q8 scratch cover m x (2*d) elements.
        unsafe {
            let mut a: [*mut c_void; 15] = [
                &mut pew as *mut _ as *mut c_void,
                &mut pids as *mut _ as *mut c_void,
                &mut phf as *mut _ as *mut c_void,
                &mut st_i as *mut _ as *mut c_void,
                &mut off_i as *mut _ as *mut c_void,
                &mut phn as *mut _ as *mut c_void,
                &mut pen as *mut _ as *mut c_void,
                &mut phcin as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_hc_prep_q8.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_dfly_hcorr_conf(
        &self,
        hf_base_dptr: u64,
        hf_row_stride: usize,
        hf_row_off: usize,
        delta_dptr: u64,
        conf_w_dptr: u64,
        conf_b_dptr: u64,
        hcorr_out_dptr: u64,
        conf_out_dptr: u64,
        d: usize,
        m: usize,
        compute_conf: bool,
    ) -> Result<(), String> {
        let (mut phf, mut pdel, mut pcw, mut pcb, mut phc, mut pco) = (
            hf_base_dptr,
            delta_dptr,
            conf_w_dptr,
            conf_b_dptr,
            hcorr_out_dptr,
            conf_out_dptr,
        );
        let (mut st_i, mut off_i, mut d_i, mut m_i, mut cc_i) = (
            hf_row_stride as i32,
            hf_row_off as i32,
            d as i32,
            m as i32,
            if compute_conf { 1i32 } else { 0i32 },
        );
        // SAFETY: hf_base, delta, conf weights, hcorr_out, and conf_out cover m rows within allocated device memory.
        unsafe {
            let mut a: [*mut c_void; 11] = [
                &mut phf as *mut _ as *mut c_void,
                &mut st_i as *mut _ as *mut c_void,
                &mut off_i as *mut _ as *mut c_void,
                &mut pdel as *mut _ as *mut c_void,
                &mut pcw as *mut _ as *mut c_void,
                &mut pcb as *mut _ as *mut c_void,
                &mut phc as *mut _ as *mut c_void,
                &mut pco as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut cc_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_hcorr_conf.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_dfly_topn_v2(
        &self,
        logits_dptr: u64,
        out_ids_dptr: u64,
        g_hist_zeroed_dptr: u64,
        g_meta_dptr: u64,
        eq_ords_dptr: u64,
        eq_ids_dptr: u64,
        v: usize,
        k: usize,
        n: usize,
        eq_cap: usize,
        n_parts: usize,
    ) -> Result<(), String> {
        let parts = n_parts.clamp(1, 64);
        let (mut plg, mut pgh, mut pgm, mut pout, mut peo, mut pei) = (
            logits_dptr,
            g_hist_zeroed_dptr,
            g_meta_dptr,
            out_ids_dptr,
            eq_ords_dptr,
            eq_ids_dptr,
        );
        let (mut v_i, mut k_i, mut n_i, mut np_i, mut cap_i) = (
            v as i32,
            k as i32,
            n as i32,
            parts as i32,
            eq_cap as i32,
        );
        // SAFETY: logits, pre-zeroed g_hist, g_meta, eq scratch, and out_ids cover K rows of V logits.
        unsafe {
            let mut ah: [*mut c_void; 5] = [
                &mut plg as *mut _ as *mut c_void,
                &mut pgh as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_topn_v2_hist.launch(
                (parts as u32, k as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut ah,
            )?;
            let mut ap: [*mut c_void; 5] = [
                &mut pgh as *mut _ as *mut c_void,
                &mut pgm as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_topn_v2_prefix.launch(
                (k as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut ap,
            )?;
            let mut ag: [*mut c_void; 10] = [
                &mut plg as *mut _ as *mut c_void,
                &mut pgm as *mut _ as *mut c_void,
                &mut pout as *mut _ as *mut c_void,
                &mut peo as *mut _ as *mut c_void,
                &mut pei as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
                &mut cap_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_topn_v2_gather.launch(
                (parts as u32, k as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut ag,
            )?;
            let mut af: [*mut c_void; 9] = [
                &mut plg as *mut _ as *mut c_void,
                &mut pgm as *mut _ as *mut c_void,
                &mut pout as *mut _ as *mut c_void,
                &mut peo as *mut _ as *mut c_void,
                &mut pei as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut cap_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_topn_v2_finish.launch(
                (k as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut af,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_dfly_cand_score_dp4a(
        &self,
        w_dptr: u64,
        cand_ids_dptr: u64,
        x_dptr: u64,
        out_scores_dptr: u64,
        n: usize,
        hid: usize,
        code_id: i32,
        is_soa8: bool,
        hi: bool,
    ) -> Result<(), String> {
        assert!(hid <= 3072 && (hid & 255) == 0);
        let (mut pw, mut pc, mut px, mut po) = (w_dptr, cand_ids_dptr, x_dptr, out_scores_dptr);
        let (mut n_i, mut hid_i, mut cid_i, mut soa_i, mut hi_i) = (
            n as i32,
            hid as i32,
            code_id,
            if is_soa8 { 1i32 } else { 0i32 },
            if hi { 1i32 } else { 0i32 },
        );
        // SAFETY: lm_head, cand_ids, x, and out_scores cover N candidate rows of hid elements.
        unsafe {
            let mut a: [*mut c_void; 9] = [
                &mut pw as *mut _ as *mut c_void,
                &mut pc as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut hid_i as *mut _ as *mut c_void,
                &mut cid_i as *mut _ as *mut c_void,
                &mut soa_i as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_cand_score_dp4a.launch(
                (((n + 1) / 2) as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_hy4_logits_compact(
        &self,
        logits_dptr: u64,
        part_max_dptr: u64,
        out_max_dptr: u64,
        out_ids_dptr: u64,
        out_vals_dptr: u64,
        out_counts_dptr: u64,
        v: usize,
        m: usize,
        margin: f32,
        cap: usize,
        n_parts: usize,
    ) -> Result<(), String> {
        let parts = n_parts.clamp(1, 64);
        let (mut plg, mut ppm, mut pom, mut pids, mut pvals, mut pcnt) = (
            logits_dptr,
            part_max_dptr,
            out_max_dptr,
            out_ids_dptr,
            out_vals_dptr,
            out_counts_dptr,
        );
        let (mut v_i, mut m_i, mut mg_f, mut cap_i, mut np_i) =
            (v as i32, m as i32, margin, cap as i32, parts as i32);
        // SAFETY: logits, partial max scratch, and compact output buffers cover M rows within allocated device memory.
        unsafe {
            let mut am: [*mut c_void; 5] = [
                &mut plg as *mut _ as *mut c_void,
                &mut ppm as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_hy4_logits_max_part.launch(
                (parts as u32, m as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut am,
            )?;
            let mut af: [*mut c_void; 5] = [
                &mut ppm as *mut _ as *mut c_void,
                &mut pom as *mut _ as *mut c_void,
                &mut pcnt as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_hy4_logits_max_finish.launch(
                (m as u32, 1, 1),
                (32, 1, 1),
                0,
                &self.stream,
                &mut af,
            )?;
            let mut ac: [*mut c_void; 10] = [
                &mut plg as *mut _ as *mut c_void,
                &mut pom as *mut _ as *mut c_void,
                &mut pids as *mut _ as *mut c_void,
                &mut pvals as *mut _ as *mut c_void,
                &mut pcnt as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut mg_f as *mut _ as *mut c_void,
                &mut cap_i as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_hy4_logits_compact_filter.launch(
                (parts as u32, m as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut ac,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_hy4_logits_compact_v2(
        &self,
        logits_dptr: u64,
        part_max_dptr: u64,
        out_max_dptr: u64,
        out_ids_dptr: u64,
        out_vals_dptr: u64,
        out_counts_dptr: u64,
        out_sum_exp_dptr: u64,
        row_margins_opt_dptr: u64,
        row_inv_temps_opt_dptr: u64,
        v: usize,
        m: usize,
        margin: f32,
        inv_temp: f32,
        cap: usize,
        n_parts: usize,
    ) -> Result<(), String> {
        let parts = n_parts.clamp(1, 64);
        let (mut plg, mut ppm, mut pom, mut pids, mut pvals, mut pcnt, mut pse, mut prm, mut prit) = (
            logits_dptr,
            part_max_dptr,
            out_max_dptr,
            out_ids_dptr,
            out_vals_dptr,
            out_counts_dptr,
            out_sum_exp_dptr,
            row_margins_opt_dptr,
            row_inv_temps_opt_dptr,
        );
        let (mut v_i, mut m_i, mut mg_f, mut it_f, mut cap_i, mut np_i) = (
            v as i32,
            m as i32,
            margin,
            inv_temp,
            cap as i32,
            parts as i32,
        );
        // SAFETY: logits, partial max scratch, sum_exp, and compact output buffers cover M rows.
        unsafe {
            let mut am: [*mut c_void; 5] = [
                &mut plg as *mut _ as *mut c_void,
                &mut ppm as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_hy4_logits_max_part.launch(
                (parts as u32, m as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut am,
            )?;
            let mut af: [*mut c_void; 6] = [
                &mut ppm as *mut _ as *mut c_void,
                &mut pom as *mut _ as *mut c_void,
                &mut pcnt as *mut _ as *mut c_void,
                &mut pse as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_hy4_logits_max_finish_v2.launch(
                (m as u32, 1, 1),
                (32, 1, 1),
                0,
                &self.stream,
                &mut af,
            )?;
            let mut ac: [*mut c_void; 14] = [
                &mut plg as *mut _ as *mut c_void,
                &mut pom as *mut _ as *mut c_void,
                &mut pids as *mut _ as *mut c_void,
                &mut pvals as *mut _ as *mut c_void,
                &mut pcnt as *mut _ as *mut c_void,
                &mut pse as *mut _ as *mut c_void,
                &mut prm as *mut _ as *mut c_void,
                &mut prit as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut mg_f as *mut _ as *mut c_void,
                &mut it_f as *mut _ as *mut c_void,
                &mut cap_i as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_hy4_logits_compact_filter_v2.launch(
                (parts as u32, m as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut ac,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_dfly_rms_resid_norm_q8(
        &self,
        x_dptr: u64,
        o_dptr: u64,
        post_proj_norm_dptr: u64,
        post_attn_norm_dptr: u64,
        out_f32_opt_dptr: u64,
        d: usize,
        m: usize,
        eps: f32,
        fp16_i: i32,
        hi: bool,
    ) -> Result<(), String> {
        let (mut px, mut po, mut pwp, mut pwa, mut py, mut pq12, mut pds4) = (
            x_dptr,
            o_dptr,
            post_proj_norm_dptr,
            post_attn_norm_dptr,
            out_f32_opt_dptr,
            self.d_q12.as_device_ptr(),
            self.d_ds4.as_device_ptr(),
        );
        let (mut d_i, mut m_i, mut eps_f, mut fr, mut hi_i) = (
            d as i32,
            m as i32,
            eps,
            fp16_i,
            if hi { 1i32 } else { 0i32 },
        );
        // SAFETY: x, o, norm weights, optional f32 output, and Q8 scratch cover m rows of d elements.
        unsafe {
            let mut a: [*mut c_void; 12] = [
                &mut px as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut pwp as *mut _ as *mut c_void,
                &mut pwa as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_rms_resid_norm_q8.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_dfly_add_norm_q8(
        &self,
        x_dptr: u64,
        add_dptr: u64,
        norm_w_opt_dptr: u64,
        out_f32_opt_dptr: u64,
        d: usize,
        m: usize,
        eps: f32,
        fp16_i: i32,
        hi: bool,
    ) -> Result<(), String> {
        let (mut px, mut padd, mut pnw, mut py, mut pq12, mut pds4) = (
            x_dptr,
            add_dptr,
            norm_w_opt_dptr,
            out_f32_opt_dptr,
            self.d_q12.as_device_ptr(),
            self.d_ds4.as_device_ptr(),
        );
        let (mut d_i, mut m_i, mut eps_f, mut fr, mut hi_i) = (
            d as i32,
            m as i32,
            eps,
            fp16_i,
            if hi { 1i32 } else { 0i32 },
        );
        // SAFETY: x, add, norm weight, optional f32 output, and Q8 scratch cover m rows of d elements.
        unsafe {
            let mut a: [*mut c_void; 11] = [
                &mut px as *mut _ as *mut c_void,
                &mut padd as *mut _ as *mut c_void,
                &mut pnw as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_add_norm_q8.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_dfly_add_final_norm(
        &self,
        x_dptr: u64,
        add_dptr: u64,
        norm_w_opt_dptr: u64,
        out_f32_dptr: u64,
        d: usize,
        m: usize,
        eps: f32,
        fp16_i: i32,
    ) -> Result<(), String> {
        let (mut px, mut padd, mut pnw, mut py) =
            (x_dptr, add_dptr, norm_w_opt_dptr, out_f32_dptr);
        let (mut d_i, mut m_i, mut eps_f, mut fr) = (d as i32, m as i32, eps, fp16_i);
        // SAFETY: x, add, norm weight, and out_f32 cover m rows of d elements.
        unsafe {
            let mut a: [*mut c_void; 8] = [
                &mut px as *mut _ as *mut c_void,
                &mut padd as *mut _ as *mut c_void,
                &mut pnw as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_add_final_norm.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_dfly_hc_prep_q8_guarded(
        &self,
        embed_w_s8k_dptr: u64,
        ids_dptr: u64,
        hf_base_dptr: u64,
        hf_row_stride: usize,
        hf_row_off: usize,
        hc_hidden_norm_dptr: u64,
        hc_embed_norm_dptr: u64,
        hcin_opt_dptr: u64,
        stop_flag_opt_dptr: u64,
        d: usize,
        m: usize,
        eps: f32,
        fp16_i: i32,
        hi: bool,
    ) -> Result<(), String> {
        let (
            mut pew,
            mut pids,
            mut phf,
            mut phn,
            mut pen,
            mut phcin,
            mut pq12,
            mut pds4,
            mut pstop,
        ) = (
            embed_w_s8k_dptr,
            ids_dptr,
            hf_base_dptr,
            hc_hidden_norm_dptr,
            hc_embed_norm_dptr,
            hcin_opt_dptr,
            self.d_q12.as_device_ptr(),
            self.d_ds4.as_device_ptr(),
            stop_flag_opt_dptr,
        );
        let (mut st_i, mut off_i, mut d_i, mut m_i, mut eps_f, mut fr, mut hi_i) = (
            hf_row_stride as i32,
            hf_row_off as i32,
            d as i32,
            m as i32,
            eps,
            fp16_i,
            if hi { 1i32 } else { 0i32 },
        );
        // SAFETY: embed_w_s8k (device or UVA mapped), ids, hf_base, norms, stop_flag, and Q8 scratch are valid.
        unsafe {
            let mut a: [*mut c_void; 16] = [
                &mut pew as *mut _ as *mut c_void,
                &mut pids as *mut _ as *mut c_void,
                &mut phf as *mut _ as *mut c_void,
                &mut st_i as *mut _ as *mut c_void,
                &mut off_i as *mut _ as *mut c_void,
                &mut phn as *mut _ as *mut c_void,
                &mut pen as *mut _ as *mut c_void,
                &mut phcin as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut pstop as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_hc_prep_q8_guarded.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_dfly_hc_mlp_m1_guarded(
        &self,
        wg_dptr: u64,
        wu_dptr: u64,
        wd_dptr: u64,
        g_format: WeightFormat,
        u_format: WeightFormat,
        d_format: WeightFormat,
        n: usize,
        k: usize,
        dn_n: usize,
        dn_k: usize,
        out_row_off: usize,
        y_dptr: u64,
        stop_flag_opt_dptr: u64,
        hi: bool,
    ) -> Result<(), String> {
        assert!((n & 63) == 0 && (k & 255) == 0 && (dn_n & 15) == 0 && (dn_k & 255) == 0);
        let q12_out_off = (out_row_off * n * 2) as u64;
        let ds4_out_off = (out_row_off * (n / 64) * 16) as u64;
        assert!(
            q12_out_off as usize >= k * 2 && (q12_out_off as usize) + n * 2 <= self.d_q12.bytes(),
            "guarded hc_mlp Q8 output aliases input or overflows d_q12"
        );
        let (mut pwg, mut pwu, mut pq_in, mut pd_in, mut pq_out, mut pd_out, mut pstop) = (
            wg_dptr,
            wu_dptr,
            self.d_q12.as_device_ptr(),
            self.d_ds4.as_device_ptr(),
            self.d_q12.as_device_ptr() + q12_out_off,
            self.d_ds4.as_device_ptr() + ds4_out_off,
            stop_flag_opt_dptr,
        );
        let (mut n_i, mut k_i, mut m_i, mut gc, mut uc, mut hi_i) = (
            n as i32,
            k as i32,
            1i32,
            weight_fmt_to_sk(g_format)? as i32,
            weight_fmt_to_sk(u_format)? as i32,
            if hi { 1i32 } else { 0i32 },
        );
        let part_cap_need = 2 * 4 * 8 * n * 4;
        if ((k >> 8) & 3) == 0 && n <= 9216 && part_cap_need <= self.d_kv_b_f32.bytes() {
            let mut ppart = self.d_kv_b_f32.as_device_ptr();
            // SAFETY: SoA8 hc_gate/up weights, Q8 scratch, stop_flag, and split-K4 partials stay within device buffers.
            unsafe {
                let mut ap: [*mut c_void; 12] = [
                    &mut pwg as *mut _ as *mut c_void,
                    &mut pwu as *mut _ as *mut c_void,
                    &mut pq_in as *mut _ as *mut c_void,
                    &mut pd_in as *mut _ as *mut c_void,
                    &mut ppart as *mut _ as *mut c_void,
                    &mut pstop as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut gc as *mut _ as *mut c_void,
                    &mut uc as *mut _ as *mut c_void,
                    &mut hi_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_sh_gate_up_sk4_part_soa8_guarded.launch(
                    ((n / 64) as u32, 4, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut ap,
                )?;
                let mut af: [*mut c_void; 7] = [
                    &mut ppart as *mut _ as *mut c_void,
                    &mut pq_out as *mut _ as *mut c_void,
                    &mut pd_out as *mut _ as *mut c_void,
                    &mut pstop as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut hi_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_sh_gate_up_sk4_finish_q8_guarded.launch(
                    ((n / 64) as u32, 1, 1),
                    (32, 1, 1),
                    0,
                    &self.stream,
                    &mut af,
                )?;
            }
        } else {
            // SAFETY: SoA8 hc_gate/up weights, Q8 input/output slices, and stop_flag stay within device buffers.
            unsafe {
                let mut a: [*mut c_void; 13] = [
                    &mut pwg as *mut _ as *mut c_void,
                    &mut pwu as *mut _ as *mut c_void,
                    &mut pq_in as *mut _ as *mut c_void,
                    &mut pd_in as *mut _ as *mut c_void,
                    &mut pq_out as *mut _ as *mut c_void,
                    &mut pd_out as *mut _ as *mut c_void,
                    &mut pstop as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut gc as *mut _ as *mut c_void,
                    &mut uc as *mut _ as *mut c_void,
                    &mut hi_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_sh_gate_up_swiglu_q8_soa8_guarded.launch(
                    ((n / 64) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }

        let (mut pwd, mut py, mut dn_n_i, mut dn_k_i, mut dc) = (
            wd_dptr,
            y_dptr,
            dn_n as i32,
            dn_k as i32,
            weight_fmt_to_sk(d_format)? as i32,
        );
        let use_sk4 = ((dn_k >> 8) & 3) == 0 && dn_n <= 3072;
        let (func, grid_x) = if use_sk4 {
            (&self.kernels.k_gemv_soa8_m1_sk4_guarded, (dn_n / 4) as u32)
        } else {
            (&self.kernels.k_gemv_soa8_m1_r4_guarded, (dn_n / 16) as u32)
        };
        // SAFETY: SoA8 hc_down weight, packed Q8 slice, output y_dptr, and stop_flag stay within device buffers.
        unsafe {
            let mut ad: [*mut c_void; 9] = [
                &mut pwd as *mut _ as *mut c_void,
                &mut pq_out as *mut _ as *mut c_void,
                &mut pd_out as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut pstop as *mut _ as *mut c_void,
                &mut dn_n_i as *mut _ as *mut c_void,
                &mut dn_k_i as *mut _ as *mut c_void,
                &mut dc as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            func.launch((grid_x, 1, 1), (128, 1, 1), 0, &self.stream, &mut ad)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_dfly_hcorr_conf_guarded(
        &self,
        hf_base_dptr: u64,
        hf_row_off: usize,
        delta_dptr: u64,
        conf_w_dptr: u64,
        conf_b_dptr: u64,
        hcorr_out_dptr: u64,
        ctrl_dptr: u64,
        loop_out_dptr: u64,
        d: usize,
        step_idx: usize,
        check_conf: bool,
    ) -> Result<(), String> {
        let (mut phf, mut pdel, mut pcw, mut pcb, mut phc, mut pctrl, mut plout) = (
            hf_base_dptr,
            delta_dptr,
            conf_w_dptr,
            conf_b_dptr,
            hcorr_out_dptr,
            ctrl_dptr,
            loop_out_dptr,
        );
        let (mut off_i, mut d_i, mut s_i, mut cc_i) = (
            hf_row_off as i32,
            d as i32,
            step_idx as i32,
            if check_conf { 1i32 } else { 0i32 },
        );
        // SAFETY: hf_base, delta, conf weights, hcorr_out, DflyLoopCtrl, and DflyLoopOut are valid device buffers.
        unsafe {
            let mut a: [*mut c_void; 11] = [
                &mut phf as *mut _ as *mut c_void,
                &mut off_i as *mut _ as *mut c_void,
                &mut pdel as *mut _ as *mut c_void,
                &mut pcw as *mut _ as *mut c_void,
                &mut pcb as *mut _ as *mut c_void,
                &mut phc as *mut _ as *mut c_void,
                &mut pctrl as *mut _ as *mut c_void,
                &mut plout as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut s_i as *mut _ as *mut c_void,
                &mut cc_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_hcorr_conf_guarded.launch(
                (1, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_dfly_cand_score_dp4a_guarded(
        &self,
        w_dptr: u64,
        cand_ids_dptr: u64,
        x_dptr: u64,
        out_scores_dptr: u64,
        stop_flag_opt_dptr: u64,
        n: usize,
        hid: usize,
        code_id: i32,
        is_soa8: bool,
        hi: bool,
    ) -> Result<(), String> {
        assert!(hid <= 3072 && (hid & 255) == 0);
        let (mut pw, mut pc, mut px, mut po, mut pstop) = (
            w_dptr,
            cand_ids_dptr,
            x_dptr,
            out_scores_dptr,
            stop_flag_opt_dptr,
        );
        let (mut n_i, mut hid_i, mut cid_i, mut soa_i, mut hi_i) = (
            n as i32,
            hid as i32,
            code_id,
            if is_soa8 { 1i32 } else { 0i32 },
            if hi { 1i32 } else { 0i32 },
        );
        // SAFETY: lm_head, cand_ids, x, out_scores, and stop_flag cover N candidate rows of hid elements.
        unsafe {
            let mut a: [*mut c_void; 10] = [
                &mut pw as *mut _ as *mut c_void,
                &mut pc as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut pstop as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut hid_i as *mut _ as *mut c_void,
                &mut cid_i as *mut _ as *mut c_void,
                &mut soa_i as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_cand_score_dp4a_guarded.launch(
                (((n + 1) / 2) as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    pub(in crate::gpu_runtime) fn launch_dfly_pick_cand_step(
        &self,
        cand_ids_dptr: u64,
        cand_scores_dptr: u64,
        ctrl_dptr: u64,
        loop_out_dptr: u64,
        n: usize,
        step_idx: usize,
    ) -> Result<(), String> {
        let (mut pc, mut ps, mut pctrl, mut plout) =
            (cand_ids_dptr, cand_scores_dptr, ctrl_dptr, loop_out_dptr);
        let (mut n_i, mut s_i) = (n as i32, step_idx as i32);
        // SAFETY: cand_ids, cand_scores, DflyLoopCtrl, and DflyLoopOut hold n <= 64 candidates.
        unsafe {
            let mut a: [*mut c_void; 6] = [
                &mut pc as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut pctrl as *mut _ as *mut c_void,
                &mut plout as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut s_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_pick_cand_step.launch(
                (1, 1, 1),
                (64, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    pub(in crate::gpu_runtime) fn launch_dfly_compact_hcorr_rows(
        &self,
        src_dptr: u64,
        dst_dptr: u64,
        src_rows_dptr: u64,
        n_pass: usize,
        d: usize,
    ) -> Result<(), String> {
        let (mut ps, mut pd, mut pr) = (src_dptr, dst_dptr, src_rows_dptr);
        let (mut np_i, mut d_i) = (n_pass as i32, d as i32);
        // SAFETY: src, dst, and src_rows cover n_pass rows of d elements.
        unsafe {
            let mut a: [*mut c_void; 5] = [
                &mut ps as *mut _ as *mut c_void,
                &mut pd as *mut _ as *mut c_void,
                &mut pr as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_compact_hcorr_rows.launch(
                (n_pass as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    pub(in crate::gpu_runtime) fn launch_dfly_gather_topn_scores(
        &self,
        logits_dptr: u64,
        cand_ids_dptr: u64,
        out_scores_dptr: u64,
        v: usize,
        k: usize,
        n: usize,
    ) -> Result<(), String> {
        let (mut pl, mut pc, mut po) = (logits_dptr, cand_ids_dptr, out_scores_dptr);
        let (mut v_i, mut k_i, mut n_i) = (v as i32, k as i32, n as i32);
        // SAFETY: logits, cand_ids, and out_scores cover k rows of n candidate ids in 0..v.
        unsafe {
            let mut a: [*mut c_void; 6] = [
                &mut pl as *mut _ as *mut c_void,
                &mut pc as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_gather_topn_scores.launch(
                (k as u32, 1, 1),
                (64, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }
}
