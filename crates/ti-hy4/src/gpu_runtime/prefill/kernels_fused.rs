use std::ffi::c_void;
use ti_format::WeightFormat;
use ti_kv::KV_BLOCK_SIZE;
use crate::weights::weight_fmt_to_sk;
use super::super::{HcTriple, Hy4GpuRuntime, HC_PRE_SPLITS, MAX_LOGIT_ROWS};

impl Hy4GpuRuntime {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_hc_pre_q8_slice(
        &self,
        hc: &HcTriple,
        x_base_dptr: u64,
        nout: usize,
        sub0: usize,
        sub_m: usize,
        cur_out_opt: u64,
        hi: bool,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        assert!(
            sub_m <= MAX_LOGIT_ROWS
                && cfg.hidden == 3072
                && (nout == 4 || nout == 8)
                && sub_m * cfg.hidden * 2 <= self.d_q12.bytes(),
            "hc_pre_q8 bounds exceeded sub_m={sub_m} hid={} nout={nout}",
            cfg.hidden
        );
        let (want_splits, cap_m) = if sub_m <= 8 {
            (24usize, 8usize)
        } else {
            (HC_PRE_SPLITS, MAX_LOGIT_ROWS)
        };
        let max_splits = self.d_hc_partials.bytes() / (cap_m * 9 * 4);
        let splits = want_splits.min(max_splits).max(1);
        let px_off = (sub0 * cfg.hc_mult * cfg.hidden * 4) as u64;
        let (mut px, mut pfn, mut psc, mut pbs, mut pnw) = (
            x_base_dptr + px_off,
            hc.fn_ptr,
            hc.scale_ptr,
            hc.base_ptr,
            hc.norm_ptr,
        );
        let (mut ppart, mut pcur_opt, mut ppost, mut pq12, mut pds4) = (
            self.d_hc_partials.as_device_ptr(),
            cur_out_opt,
            self.d_post.as_device_ptr() + (sub0 * cfg.hc_mult * 4) as u64,
            self.d_q12.as_device_ptr(),
            self.d_ds4.as_device_ptr(),
        );
        let (mut hid_i, mut nout_i, mut splits_i) = (cfg.hidden as i32, nout as i32, splits as i32);
        let (mut re, mut he, mut hm) = (cfg.rms_eps, cfg.hc_eps, cfg.hc_mag);
        let mut hi_i = if hi { 1i32 } else { 0i32 };
        // SAFETY: HC weight pointers, d_hc_partials, d_q12, d_ds4, and sub0..sub0+sub_m slices stay within allocated device buffers.
        unsafe {
            let mut a_dot: [*mut c_void; 6] = [
                &mut px as *mut _ as *mut c_void,
                &mut pfn as *mut _ as *mut c_void,
                &mut ppart as *mut _ as *mut c_void,
                &mut hid_i as *mut _ as *mut c_void,
                &mut nout_i as *mut _ as *mut c_void,
                &mut splits_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_hc_pre_dot_split.launch(
                (splits as u32, sub_m as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a_dot,
            )?;
            let mut a_fin: [*mut c_void; 16] = [
                &mut px as *mut _ as *mut c_void,
                &mut ppart as *mut _ as *mut c_void,
                &mut psc as *mut _ as *mut c_void,
                &mut pbs as *mut _ as *mut c_void,
                &mut pnw as *mut _ as *mut c_void,
                &mut pcur_opt as *mut _ as *mut c_void,
                &mut ppost as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut hid_i as *mut _ as *mut c_void,
                &mut nout_i as *mut _ as *mut c_void,
                &mut splits_i as *mut _ as *mut c_void,
                &mut re as *mut _ as *mut c_void,
                &mut he as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_hc_pre_finish_q8.launch(
                (sub_m as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a_fin,
            )
        }
    }

    pub(in crate::gpu_runtime) fn launch_hc_pre_f16(
        &self,
        hc: &HcTriple,
        x_base_dptr: u64,
        nout: usize,
        cur_f16_dptr: u64,
        m: usize,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let (mut px, mut pfn, mut psc, mut pbs, mut pnw) = (
            x_base_dptr,
            hc.fn_ptr,
            hc.scale_ptr,
            hc.base_ptr,
            hc.norm_ptr,
        );
        let (mut pcur, mut ppost) = (cur_f16_dptr, self.d_post.as_device_ptr());
        let (mut hid_i, mut nout_i) = (cfg.hidden as i32, nout as i32);
        let (mut re, mut he, mut hm) = (cfg.rms_eps, cfg.hc_eps, cfg.hc_mag);
        // SAFETY: HC weight pointers, cur_f16_dptr, and d_post cover m tokens within allocated device buffers.
        unsafe {
            let mut a: [*mut c_void; 12] = [
                &mut px as *mut _ as *mut c_void,
                &mut pfn as *mut _ as *mut c_void,
                &mut psc as *mut _ as *mut c_void,
                &mut pbs as *mut _ as *mut c_void,
                &mut pnw as *mut _ as *mut c_void,
                &mut pcur as *mut _ as *mut c_void,
                &mut ppost as *mut _ as *mut c_void,
                &mut hid_i as *mut _ as *mut c_void,
                &mut nout_i as *mut _ as *mut c_void,
                &mut re as *mut _ as *mut c_void,
                &mut he as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.kernels.k_hc_pre_f16.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_rmsnorm_q8(
        &self,
        x_dptr: u64,
        w_opt: u64,
        out_f32_opt: u64,
        d: usize,
        m: usize,
        eps: f32,
        fp16_i: i32,
        hi: bool,
    ) -> Result<(), String> {
        let (mut px, mut pw, mut pout, mut pq12, mut pds4) = (
            x_dptr,
            w_opt,
            out_f32_opt,
            self.d_q12.as_device_ptr(),
            self.d_ds4.as_device_ptr(),
        );
        let (mut d_i, mut m_i, mut eps_v, mut fr, mut hi_i) = (
            d as i32,
            m as i32,
            eps,
            fp16_i,
            if hi { 1i32 } else { 0i32 },
        );
        // SAFETY: x_dptr, optional w/out, and packed Q8 scratch cover m rows of d elements (d divisible by 64).
        unsafe {
            let mut a: [*mut c_void; 10] = [
                &mut px as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut pout as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut eps_v as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_rmsnorm_q8.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_mla_latent_frontend(
        &self,
        q_a_dptr: u64,
        q_a_norm_w: u64,
        out_qr_f32_opt: u64,
        write_q8: bool,
        kv_a_dptr: u64,
        kv_a_norm_w: u64,
        kv_cache_dptr: u64,
        phys_slots_dptr: u64,
        pos_dptr: u64,
        q_dim: usize,
        m: usize,
        theta: f32,
        eps: f32,
        fp16_i: i32,
        hi: bool,
        kv_q8_i: i32,
    ) -> Result<(), String> {
        let (mut pq_a, mut pq_w, mut pq_out, mut pq12, mut pds4) = (
            q_a_dptr,
            q_a_norm_w,
            out_qr_f32_opt,
            if write_q8 {
                self.d_q12.as_device_ptr()
            } else {
                0u64
            },
            if write_q8 {
                self.d_ds4.as_device_ptr()
            } else {
                0u64
            },
        );
        let (mut pkv_a, mut pkv_w, mut pkv_c, mut psl, mut ppos) = (
            kv_a_dptr,
            kv_a_norm_w,
            kv_cache_dptr,
            phys_slots_dptr,
            pos_dptr,
        );
        let (mut qd_i, mut m_i, mut th, mut eps_v, mut fr, mut hi_i, mut kq8_i) = (
            q_dim as i32,
            m as i32,
            theta,
            eps,
            fp16_i,
            if hi { 1i32 } else { 0i32 },
            kv_q8_i,
        );
        // SAFETY: q_a, kv_a, norm weights, optional Q8/QR scratch, and paged KV cache slots cover m rows within allocated device memory.
        unsafe {
            let mut a: [*mut c_void; 17] = [
                &mut pq_a as *mut _ as *mut c_void,
                &mut pq_w as *mut _ as *mut c_void,
                &mut pq_out as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut pkv_a as *mut _ as *mut c_void,
                &mut pkv_w as *mut _ as *mut c_void,
                &mut pkv_c as *mut _ as *mut c_void,
                &mut psl as *mut _ as *mut c_void,
                &mut ppos as *mut _ as *mut c_void,
                &mut qd_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut th as *mut _ as *mut c_void,
                &mut eps_v as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
                &mut kq8_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_mla_latent_frontend.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_mla_paged_attn_tc(
        &self,
        qa_dptr: u64,
        cache_dptr: u64,
        sinks_dptr: u64,
        ctx_dptr: u64,
        bt_dptr: u64,
        seq_lens_dptr: u64,
        max_blocks: usize,
        is_swa: bool,
        window: usize,
        kv_q8_i: i32,
        fp16_i: i32,
        nh: usize,
        m: usize,
        want_splits: usize,
    ) -> Result<(), String> {
        let align256 = |n: usize| (n + 255) & !255;
        let mut split_kv = want_splits.clamp(1, 32);
        let mut part_acc_ptr = 0u64;
        let mut part_m_ptr = 0u64;
        let mut part_l_ptr = 0u64;
        if split_kv > 1 {
            let cap_slots = m * nh * split_kv;
            let cap_need = align256(cap_slots * 512 * 4) + 2 * align256(cap_slots * 4);
            let slots = m * nh * split_kv;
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
        let (mut pqa, mut pc, mut ps, mut pctx) = (qa_dptr, cache_dptr, sinks_dptr, ctx_dptr);
        let (mut pacc, mut pm, mut pl) = (part_acc_ptr, part_m_ptr, part_l_ptr);
        let (mut pbt, mut psl) = (bt_dptr, seq_lens_dptr);
        let (
            mut mb_i,
            mut bs_i,
            mut swa_i,
            mut win_i,
            mut kq8_i,
            mut fr,
            mut nh_i,
            mut m_i,
            mut skv_i,
        ) = (
            max_blocks as i32,
            KV_BLOCK_SIZE as i32,
            if is_swa { 1i32 } else { 0i32 },
            window as i32,
            kv_q8_i,
            fp16_i,
            nh as i32,
            m as i32,
            split_kv as i32,
        );
        // SAFETY: paged attention inputs, outputs, and optional split-KV partial buffers stay within allocated device memory.
        unsafe {
            let mut a: [*mut c_void; 18] = [
                &mut pqa as *mut _ as *mut c_void,
                &mut pc as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut pctx as *mut _ as *mut c_void,
                &mut pacc as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut pl as *mut _ as *mut c_void,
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
                &mut skv_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_mla_paged_attn_tc_split.launch(
                (((nh + 15) / 16) as u32, split_kv as u32, m as u32),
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
                    &mut m_i as *mut _ as *mut c_void,
                    &mut skv_i as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels.k_mla_paged_attn_tc_reduce.launch(
                    (nh as u32, m as u32, 1),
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
    pub(in crate::gpu_runtime) fn launch_mla_vup_gate_sk_dp4a(
        &self,
        ctx_dptr: u64,
        kv_b_dptr: u64,
        gate_dptr: u64,
        o_out_opt: u64,
        q12_out_opt: u64,
        ds4_out_opt: u64,
        nh: usize,
        m: usize,
        fp16_i: i32,
        code_id: i32,
        is_soa8: bool,
        hi_in: bool,
        hi_out: bool,
    ) -> Result<(), String> {
        let (mut pctx, mut pkvb, mut pgate, mut pout, mut pq12, mut pds4) = (
            ctx_dptr,
            kv_b_dptr,
            gate_dptr,
            o_out_opt,
            q12_out_opt,
            ds4_out_opt,
        );
        let (mut nh_i, mut m_i, mut fr, mut cid, mut soa_i, mut hi_in_i, mut hi_out_i) = (
            nh as i32,
            m as i32,
            fp16_i,
            code_id,
            if is_soa8 { 1i32 } else { 0i32 },
            if hi_in { 1i32 } else { 0i32 },
            if hi_out { 1i32 } else { 0i32 },
        );
        // SAFETY: ctx, kv_b, gate, and optional o_out / Q8 outputs stay within allocated device buffers for m <= 8.
        unsafe {
            let mut a: [*mut c_void; 13] = [
                &mut pctx as *mut _ as *mut c_void,
                &mut pkvb as *mut _ as *mut c_void,
                &mut pgate as *mut _ as *mut c_void,
                &mut pout as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut cid as *mut _ as *mut c_void,
                &mut soa_i as *mut _ as *mut c_void,
                &mut hi_in_i as *mut _ as *mut c_void,
                &mut hi_out_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_mla_vup_gate_sk_dp4a.launch(
                (4, nh as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    pub(in crate::gpu_runtime) fn dequant_weight_soa8_to_f16_at(
        &self,
        w_dptr: u64,
        format: WeightFormat,
        n: usize,
        k: usize,
        dst_dptr: u64,
    ) -> Result<(), String> {
        assert!((n & 7) == 0 && (k & 255) == 0);
        let cid = weight_fmt_to_sk(format)? as i32;
        let (mut pw, mut po) = (w_dptr, dst_dptr);
        let (mut n_i, mut k_i, mut cid_i) = (n as i32, k as i32, cid);
        let grid = (((n >> 3) * (k >> 8)) as u32).max(1);
        // SAFETY: w_dptr (SoA8) and dst_dptr (FP16) hold N x K weight elements.
        unsafe {
            let mut a: [*mut c_void; 5] = [
                &mut pw as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut cid_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dequant_sk_soa8_f16.launch(
                (grid, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    pub(in crate::gpu_runtime) fn dequant_weight_r4_to_f16_at(
        &self,
        w_dptr: u64,
        format: WeightFormat,
        n: usize,
        k: usize,
        dst_dptr: u64,
    ) -> Result<(), String> {
        assert!((n & 7) == 0 && (k & 255) == 0);
        let cid = weight_fmt_to_sk(format)? as i32;
        let (mut pw, mut po) = (w_dptr, dst_dptr);
        let (mut n_i, mut k_i, mut cid_i) = (n as i32, k as i32, cid);
        let grid = (((n >> 3) * (k >> 8)) as u32).max(1);
        // SAFETY: w_dptr (S_K_R4) and dst_dptr (FP16) hold N x K weight elements.
        unsafe {
            let mut a: [*mut c_void; 5] = [
                &mut pw as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut cid_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dequant_sk_r4_f16.launch(
                (grid, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_attn_qkvg_soa8(
        &self,
        w_qa_dptr: u64,
        y_qa_dptr: u64,
        n_qa: usize,
        qa_fmt: WeightFormat,
        w_kva_dptr: u64,
        y_kva_dptr: u64,
        n_kva: usize,
        kva_fmt: WeightFormat,
        w_g_dptr: u64,
        y_g_dptr: u64,
        n_g: usize,
        g_fmt: WeightFormat,
        k: usize,
        m: usize,
        hi: bool,
    ) -> Result<(), String> {
        let (mut w_qa, mut y_qa, mut n_qa_i, mut c_qa) = (
            w_qa_dptr,
            y_qa_dptr,
            n_qa as i32,
            weight_fmt_to_sk(qa_fmt)? as i32,
        );
        let (mut w_kva, mut y_kva, mut n_kva_i, mut c_kva) = (
            w_kva_dptr,
            y_kva_dptr,
            n_kva as i32,
            weight_fmt_to_sk(kva_fmt)? as i32,
        );
        let (mut w_g, mut y_g, mut n_g_i, mut c_g) = (
            w_g_dptr,
            y_g_dptr,
            n_g as i32,
            weight_fmt_to_sk(g_fmt)? as i32,
        );
        let (mut pq12, mut pds4, mut k_i, mut m_i, mut hi_i) = (
            self.d_q12.as_device_ptr(),
            self.d_ds4.as_device_ptr(),
            k as i32,
            m as i32,
            if hi { 1i32 } else { 0i32 },
        );
        let grid_x = (n_qa / 4 + n_kva / 4 + n_g / 16) as u32;
        let func = if m <= 4 {
            &self.kernels.k_attn_qkvg_soa8_m4
        } else {
            &self.kernels.k_attn_qkvg_soa8_r4_m8
        };
        // SAFETY: SoA8 q_a/kv_a/linear_gate weights, Q8 scratch, and output buffers cover m rows.
        unsafe {
            let mut gp: [*mut c_void; 17] = [
                &mut w_qa as *mut _ as *mut c_void,
                &mut y_qa as *mut _ as *mut c_void,
                &mut n_qa_i as *mut _ as *mut c_void,
                &mut c_qa as *mut _ as *mut c_void,
                &mut w_kva as *mut _ as *mut c_void,
                &mut y_kva as *mut _ as *mut c_void,
                &mut n_kva_i as *mut _ as *mut c_void,
                &mut c_kva as *mut _ as *mut c_void,
                &mut w_g as *mut _ as *mut c_void,
                &mut y_g as *mut _ as *mut c_void,
                &mut n_g_i as *mut _ as *mut c_void,
                &mut c_g as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            func.launch((grid_x, 1, 1), (128, 1, 1), 0, &self.stream, &mut gp)
        }
    }

    pub(in crate::gpu_runtime) fn dequant_kvb_repacked_to_f16(
        &self,
        kv_b_repacked_dptr: u64,
        dst_f16_dptr: u64,
        nh: usize,
        code_id: i32,
    ) -> Result<(), String> {
        let (mut pw, mut po) = (kv_b_repacked_dptr, dst_f16_dptr);
        let (mut nh_i, mut cid_i) = (nh as i32, code_id);
        // SAFETY: kv_b_repacked_dptr and dst_f16_dptr hold NH x 448 x 512 elements.
        unsafe {
            let mut a: [*mut c_void; 4] = [
                &mut pw as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void,
                &mut cid_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dequant_kvb_repacked_f16.launch(
                (nh as u32, 88, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_gemv_soa8_prepared_at(
        &self,
        w_dptr: u64,
        format: WeightFormat,
        n: usize,
        k: usize,
        y_dptr: u64,
        mc: usize,
        hi: bool,
        row_off: usize,
    ) -> Result<(), String> {
        assert!((n & 7) == 0 && (k & 255) == 0 && mc >= 1 && mc <= 8);
        let (mut pw, mut n_i, mut k_i, mut hi_arg) = (
            w_dptr,
            n as i32,
            k as i32,
            if hi { 1i32 } else { 0i32 },
        );
        let q12_byte_off = (row_off * k * 2) as u64;
        let ds4_byte_off = (row_off * (k / 64) * 16) as u64;
        let (mut pq12, mut pds4, mut py, mut m_i) = (
            self.d_q12.as_device_ptr() + q12_byte_off,
            self.d_ds4.as_device_ptr() + ds4_byte_off,
            y_dptr,
            mc as i32,
        );
        let n_sb = k >> 8;
        let (func, grid_x) = if (n_sb & 3) == 0 && n <= 3072 {
            if mc <= 4 {
                let f = match format {
                    WeightFormat::S3K => &self.kernels.k_s3k_soa8_sk4,
                    WeightFormat::S4K => &self.kernels.k_s4k_soa8_sk4,
                    WeightFormat::S5K => &self.kernels.k_s5k_soa8_sk4,
                    WeightFormat::S6K => &self.kernels.k_s6k_soa8_sk4,
                    WeightFormat::S8K => &self.kernels.k_s8k_soa8_sk4,
                    other => return Err(format!("unsupported SoA8 format {:?}", other)),
                };
                (f, (n / 4) as u32)
            } else {
                let f = match format {
                    WeightFormat::S3K => &self.kernels.k_s3k_soa8_sk4_m8,
                    WeightFormat::S4K => &self.kernels.k_s4k_soa8_sk4_m8,
                    WeightFormat::S5K => &self.kernels.k_s5k_soa8_sk4_m8,
                    WeightFormat::S6K => &self.kernels.k_s6k_soa8_sk4_m8,
                    WeightFormat::S8K => &self.kernels.k_s8k_soa8_sk4_m8,
                    other => return Err(format!("unsupported SoA8 format {:?}", other)),
                };
                (f, (n / 4) as u32)
            }
        } else if (n & 15) == 0 {
            if mc <= 4 {
                let f = match format {
                    WeightFormat::S3K => &self.kernels.k_s3k_soa8_r4,
                    WeightFormat::S4K => &self.kernels.k_s4k_soa8_r4,
                    WeightFormat::S5K => &self.kernels.k_s5k_soa8_r4,
                    WeightFormat::S6K => &self.kernels.k_s6k_soa8_r4,
                    WeightFormat::S8K => &self.kernels.k_s8k_soa8_r4,
                    other => return Err(format!("unsupported SoA8 format {:?}", other)),
                };
                (f, (n / 16) as u32)
            } else {
                let f = match format {
                    WeightFormat::S3K => &self.kernels.k_s3k_soa8_r4_m8,
                    WeightFormat::S4K => &self.kernels.k_s4k_soa8_r4_m8,
                    WeightFormat::S5K => &self.kernels.k_s5k_soa8_r4_m8,
                    WeightFormat::S6K => &self.kernels.k_s6k_soa8_r4_m8,
                    WeightFormat::S8K => &self.kernels.k_s8k_soa8_r4_m8,
                    other => return Err(format!("unsupported SoA8 format {:?}", other)),
                };
                (f, (n / 16) as u32)
            }
        } else {
            let f = match format {
                WeightFormat::S3K => &self.kernels.k_s3k_soa8_r2,
                WeightFormat::S4K => &self.kernels.k_s4k_soa8_r2,
                WeightFormat::S5K => &self.kernels.k_s5k_soa8_r2,
                WeightFormat::S6K => &self.kernels.k_s6k_soa8_r2,
                WeightFormat::S8K => &self.kernels.k_s8k_soa8_r2,
                other => return Err(format!("unsupported SoA8 format {:?}", other)),
            };
            (f, (n / 8) as u32)
        };
        // SAFETY: SoA8 weight, Q8 scratch, and y_dptr cover mc x N output for S_K SoA8 GEMV.
        unsafe {
            let mut gp: [*mut c_void; 8] = [
                &mut pw as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut hi_arg as *mut _ as *mut c_void,
            ];
            func.launch((grid_x, 1, 1), (128, 1, 1), 0, &self.stream, &mut gp)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_sh_gate_up_swiglu_q8_soa8(
        &self,
        wg_dptr: u64,
        wu_dptr: u64,
        g_format: WeightFormat,
        u_format: WeightFormat,
        n: usize,
        k: usize,
        m: usize,
        out_row_off: usize,
        hi: bool,
    ) -> Result<(), String> {
        self.launch_sh_gate_up_swiglu_q8_soa8_mode(
            wg_dptr,
            wu_dptr,
            g_format,
            u_format,
            n,
            k,
            m,
            out_row_off,
            hi,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_sh_gate_up_swiglu_q8_soa8_mode(
        &self,
        wg_dptr: u64,
        wu_dptr: u64,
        g_format: WeightFormat,
        u_format: WeightFormat,
        n: usize,
        k: usize,
        m: usize,
        out_row_off: usize,
        hi: bool,
        allow_large_sk4: bool,
    ) -> Result<(), String> {
        assert!((n & 63) == 0 && (k & 255) == 0 && m >= 1 && m <= 8);
        let q12_out_off = (out_row_off * n * 2) as u64;
        let ds4_out_off = (out_row_off * (n / 64) * 16) as u64;
        assert!(
            q12_out_off as usize >= m * k * 2
                && (q12_out_off as usize) + m * n * 2 <= self.d_q12.bytes(),
            "sh_gate_up_swiglu_q8_soa8 Q8 output aliases input or overflows d_q12"
        );
        let (mut pwg, mut pwu, mut pq_in, mut pd_in, mut pq_out, mut pd_out) = (
            wg_dptr,
            wu_dptr,
            self.d_q12.as_device_ptr(),
            self.d_ds4.as_device_ptr(),
            self.d_q12.as_device_ptr() + q12_out_off,
            self.d_ds4.as_device_ptr() + ds4_out_off,
        );
        let (mut n_i, mut k_i, mut m_i, mut gc, mut uc, mut hi_i) = (
            n as i32,
            k as i32,
            m as i32,
            weight_fmt_to_sk(g_format)? as i32,
            weight_fmt_to_sk(u_format)? as i32,
            if hi { 1i32 } else { 0i32 },
        );
        let max_sk4_n = if allow_large_sk4 { 9216usize } else { 2048usize };
        let part_cap_need = 2 * 4 * 8usize.max(m) * n * 4;
        if ((k >> 8) & 3) == 0 && n <= max_sk4_n && part_cap_need <= self.d_kv_b_f32.bytes() {
            let mut ppart = self.d_kv_b_f32.as_device_ptr();
            // SAFETY: SoA8 shared MLP weights, Q8 input/output slices, and split-K4 partial scratch stay within allocated device buffers.
            unsafe {
                let mut ap: [*mut c_void; 11] = [
                    &mut pwg as *mut _ as *mut c_void,
                    &mut pwu as *mut _ as *mut c_void,
                    &mut pq_in as *mut _ as *mut c_void,
                    &mut pd_in as *mut _ as *mut c_void,
                    &mut ppart as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut gc as *mut _ as *mut c_void,
                    &mut uc as *mut _ as *mut c_void,
                    &mut hi_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_sh_gate_up_sk4_part_soa8.launch(
                    ((n / 64) as u32, 4, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut ap,
                )?;
                let mut af: [*mut c_void; 6] = [
                    &mut ppart as *mut _ as *mut c_void,
                    &mut pq_out as *mut _ as *mut c_void,
                    &mut pd_out as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut hi_i as *mut _ as *mut c_void,
                ];
                return self.kernels.k_sh_gate_up_sk4_finish_q8.launch(
                    ((n / 64) as u32, m as u32, 1),
                    (32, 1, 1),
                    0,
                    &self.stream,
                    &mut af,
                );
            }
        }
        // SAFETY: SoA8 shared MLP weights and disjoint Q8 input/output slices stay within allocated device buffers.
        unsafe {
            let mut a: [*mut c_void; 12] = [
                &mut pwg as *mut _ as *mut c_void,
                &mut pwu as *mut _ as *mut c_void,
                &mut pq_in as *mut _ as *mut c_void,
                &mut pd_in as *mut _ as *mut c_void,
                &mut pq_out as *mut _ as *mut c_void,
                &mut pd_out as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut gc as *mut _ as *mut c_void,
                &mut uc as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_sh_gate_up_swiglu_q8_soa8.launch(
                ((n / 64) as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_mla_prep_q_sk_v2(
        &self,
        q_b_dptr: u64,
        kv_b_repacked_dptr: u64,
        pos_dptr: u64,
        qa_dptr: u64,
        m: usize,
        nh: usize,
        theta: f32,
        fp16_i: i32,
        code_id: i32,
    ) -> Result<(), String> {
        let (mut pqb, mut pkvb, mut ppos, mut pqa) =
            (q_b_dptr, kv_b_repacked_dptr, pos_dptr, qa_dptr);
        let (mut m_i, mut nh_i, mut th, mut fr, mut cid) =
            (m as i32, nh as i32, theta, fp16_i, code_id);
        // SAFETY: q_b, repacked kv_b, pos, and qa cover m x nh MLA query heads.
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
            self.kernels.k_mla_prep_q_sk_v2.launch(
                (nh as u32, 8, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_dfly_paged_attn_tc(
        &self,
        qa_dptr: u64,
        target_cache_dptr: u64,
        draft_cache_dptr: u64,
        sinks_dptr: u64,
        ctx_dptr: u64,
        block_table_dptr: u64,
        anchor_pos_dptr: u64,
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
            block_table_dptr,
            anchor_pos_dptr,
        );
        let (mut bs_i, mut kq8_i, mut fr, mut nh_i, mut b_i, mut skv_i) = (
            KV_BLOCK_SIZE as i32,
            kv_q8_i,
            fp16_i,
            nh as i32,
            b as i32,
            split_kv as i32,
        );
        // SAFETY: dfly2 paged attention buffers and optional split-KV partials stay within allocated device memory.
        unsafe {
            let mut a: [*mut c_void; 16] = [
                &mut pqa as *mut _ as *mut c_void,
                &mut ptc as *mut _ as *mut c_void,
                &mut pdc as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut pctx as *mut _ as *mut c_void,
                &mut pacc as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut pl as *mut _ as *mut c_void,
                &mut pbt as *mut _ as *mut c_void,
                &mut bs_i as *mut _ as *mut c_void,
                &mut panc as *mut _ as *mut c_void,
                &mut kq8_i as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void,
                &mut b_i as *mut _ as *mut c_void,
                &mut skv_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_paged_attn_tc_split.launch(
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
    pub(in crate::gpu_runtime) fn launch_dfly_paged_attn_sparse_tc(
        &self,
        qa_dptr: u64,
        target_cache_dptr: u64,
        draft_cache_dptr: u64,
        sinks_dptr: u64,
        ctx_dptr: u64,
        block_table_dptr: u64,
        top_g_dptr: u64,
        top_g_pos_dptr: u64,
        anchor_pos_dptr: u64,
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
            block_table_dptr,
            top_g_dptr,
            top_g_pos_dptr,
            anchor_pos_dptr,
        );
        let (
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
        // SAFETY: sparse dfly2 paged attention buffers, top_g, and split-KV partials stay within allocated device memory.
        unsafe {
            let mut a: [*mut c_void; 21] = [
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
            self.kernels.k_dfly_paged_attn_sparse_tc_split.launch(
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
    pub(in crate::gpu_runtime) fn launch_mla_prefill_fa2_tc(
        &self,
        q_f16_hm_dptr: u64,
        cache_dptr: u64,
        stage_opt_dptr: u64,
        sinks_dptr: u64,
        ctx_f16_out_dptr: u64,
        block_table_dptr: u64,
        p0: i32,
        stage_p0: i32,
        swa_ring: i32,
        is_swa: bool,
        window: usize,
        kv_q8_i: i32,
        fp16_i: i32,
        nh: usize,
        m: usize,
    ) -> Result<(), String> {
        let (mut pq, mut pc, mut pstg, mut ps, mut pout, mut pbt) = (
            q_f16_hm_dptr,
            cache_dptr,
            stage_opt_dptr,
            sinks_dptr,
            ctx_f16_out_dptr,
            block_table_dptr,
        );
        let (
            mut p0_i,
            mut sp0_i,
            mut sr_i,
            mut bs_i,
            mut swa_i,
            mut win_i,
            mut kq8_i,
            mut fr,
            mut nh_i,
            mut m_i,
        ) = (
            p0,
            stage_p0,
            swa_ring,
            KV_BLOCK_SIZE as i32,
            if is_swa { 1i32 } else { 0i32 },
            window as i32,
            kv_q8_i,
            fp16_i,
            nh as i32,
            m as i32,
        );
        // SAFETY: FlashAttn-2 prefill Q/KV/stage/out pointers cover m x nh heads within allocated device buffers.
        unsafe {
            let mut a: [*mut c_void; 16] = [
                &mut pq as *mut _ as *mut c_void,
                &mut pc as *mut _ as *mut c_void,
                &mut pstg as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut pout as *mut _ as *mut c_void,
                &mut pbt as *mut _ as *mut c_void,
                &mut p0_i as *mut _ as *mut c_void,
                &mut sp0_i as *mut _ as *mut c_void,
                &mut sr_i as *mut _ as *mut c_void,
                &mut bs_i as *mut _ as *mut c_void,
                &mut swa_i as *mut _ as *mut c_void,
                &mut win_i as *mut _ as *mut c_void,
                &mut kq8_i as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_mla_prefill_fa2_tc.launch(
                (((nh + 15) / 16) as u32, m as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_mla_prefill_fa2_tc_q16(
        &self,
        q_f16_hm_dptr: u64,
        cache_dptr: u64,
        stage_opt_dptr: u64,
        sinks_dptr: u64,
        ctx_f16_out_dptr: u64,
        block_table_dptr: u64,
        p0: i32,
        stage_p0: i32,
        swa_ring: i32,
        is_swa: bool,
        window: usize,
        kv_q8_i: i32,
        fp16_i: i32,
        nh: usize,
        m: usize,
    ) -> Result<(), String> {
        let (mut pq, mut pc, mut pstg, mut ps, mut pout, mut pbt) = (
            q_f16_hm_dptr,
            cache_dptr,
            stage_opt_dptr,
            sinks_dptr,
            ctx_f16_out_dptr,
            block_table_dptr,
        );
        let (
            mut p0_i,
            mut sp0_i,
            mut sr_i,
            mut bs_i,
            mut swa_i,
            mut win_i,
            mut kq8_i,
            mut fr,
            mut nh_i,
            mut m_i,
        ) = (
            p0,
            stage_p0,
            swa_ring,
            KV_BLOCK_SIZE as i32,
            if is_swa { 1i32 } else { 0i32 },
            window as i32,
            kv_q8_i,
            fp16_i,
            nh as i32,
            m as i32,
        );
        // SAFETY: FlashAttn-2 Q16 prefill Q/KV/stage/out pointers cover m x nh heads within allocated device buffers.
        unsafe {
            let mut a: [*mut c_void; 16] = [
                &mut pq as *mut _ as *mut c_void,
                &mut pc as *mut _ as *mut c_void,
                &mut pstg as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut pout as *mut _ as *mut c_void,
                &mut pbt as *mut _ as *mut c_void,
                &mut p0_i as *mut _ as *mut c_void,
                &mut sp0_i as *mut _ as *mut c_void,
                &mut sr_i as *mut _ as *mut c_void,
                &mut bs_i as *mut _ as *mut c_void,
                &mut swa_i as *mut _ as *mut c_void,
                &mut win_i as *mut _ as *mut c_void,
                &mut kq8_i as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_mla_prefill_fa2_tc_q16.launch(
                (nh as u32, ((m + 15) / 16) as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    pub(in crate::gpu_runtime) fn launch_add_vec_f16_to_f32(
        &self,
        dst_dptr: u64,
        src_f16_dptr: u64,
        n: usize,
    ) -> Result<(), String> {
        let (mut pd, mut ps, mut n_i) = (dst_dptr, src_f16_dptr, n as i32);
        // SAFETY: dst_dptr (f32) and src_f16_dptr (f16) cover n elements within allocated device buffers.
        unsafe {
            let mut a: [*mut c_void; 3] = [
                &mut pd as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_add_vec_f16_to_f32.launch(
                ((((n + 255) / 256) as u32).max(1), 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }
}
