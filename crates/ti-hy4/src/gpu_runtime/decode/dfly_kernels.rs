use std::ffi::c_void;
use ti_format::WeightFormat;
use ti_kv::KV_BLOCK_SIZE;
use ti_sched::{DraftCandidate, SamplingParams};
use crate::dfly2::{DFLY_BMAX, DFLY_HIDDEN, DFLY_MLP_INTER, DFLY_NH, DFLY_NUM_LAYERS, DFLY_Q_LORA, DFLY_TARGET_KV_LAYERS, DFLY_TOPN_CANDS};
use super::super::prefill::is_soa8_eligible;
use super::super::{Hy4GpuRuntime, PreparedLinearInput};

impl Hy4GpuRuntime {
    #[allow(clippy::too_many_arguments)]
    fn launch_dfly_layer_pre_attn(
        &self,
        d: usize,
        b: usize,
        sb: usize,
        hi: bool,
        fp16_i: i32,
        kv_q8_i: i32,
        theta_sparse: f32,
        pre_q8_ready: bool,
    ) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        let cfg = self.cfg();
        let dl = &dfly.layers[d];
        let draft_kv_ptr = dfly.d_draft_kv.as_device_ptr() + (d * DFLY_BMAX * sb) as u64;

        let prep_attn = if pre_q8_ready {
            PreparedLinearInput::Q8G64
        } else if b <= 8
            && (DFLY_HIDDEN & 63) == 0
            && dl.q_a.k == DFLY_HIDDEN
            && b * DFLY_HIDDEN * 2 <= self.d_q12.bytes()
        {
            let need_cur = dl.q_a.format == WeightFormat::F32
                || dl.linear_gate.format == WeightFormat::F32
                || dl.kv_a.format == WeightFormat::F32;
            self.launch_rmsnorm_q8(
                dfly.d_h.as_device_ptr(),
                dl.input_norm_ptr,
                if need_cur {
                    self.d_cur.as_device_ptr()
                } else {
                    0u64
                },
                DFLY_HIDDEN,
                b,
                cfg.rms_eps,
                fp16_i,
                hi,
            )?;
            PreparedLinearInput::Q8G64
        } else {
            let (mut px, mut pw, mut po) = (
                dfly.d_h.as_device_ptr(),
                dl.input_norm_ptr,
                self.d_cur.as_device_ptr(),
            );
            let (mut d_i, mut m_i, mut eps, mut fr) =
                (DFLY_HIDDEN as i32, b as i32, cfg.rms_eps, fp16_i);
            // SAFETY: dfly.d_h, input_norm_ptr, and d_cur hold b rows of DFLY_HIDDEN.
            unsafe {
                let mut a: [*mut c_void; 7] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels.k_rmsnorm.launch(
                    (b as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
            self.prepare_linear_input(self.d_cur.as_device_ptr(), b, dl.q_a.k, hi)?
        };
        let use_fused_qkvg = prep_attn == PreparedLinearInput::Q8G64
            && b >= 1
            && b <= 8
            && dl.q_a.k == dl.kv_a.k
            && dl.q_a.k == dl.linear_gate.k
            && ((dl.q_a.k >> 8) & 3) == 0
            && dl.q_a.n <= 3072
            && dl.kv_a.n <= 3072
            && (dl.linear_gate.n & 15) == 0
            && is_soa8_eligible(dl.q_a.format, dl.q_a.n, dl.q_a.k)
            && is_soa8_eligible(dl.kv_a.format, dl.kv_a.n, dl.kv_a.k)
            && is_soa8_eligible(dl.linear_gate.format, dl.linear_gate.n, dl.linear_gate.k);
        if use_fused_qkvg {
            self.launch_attn_qkvg_soa8(
                dl.q_a.dev_ptr,
                self.d_q_a.as_device_ptr(),
                dl.q_a.n,
                dl.q_a.format,
                dl.kv_a.dev_ptr,
                self.d_kv_a.as_device_ptr(),
                dl.kv_a.n,
                dl.kv_a.format,
                dl.linear_gate.dev_ptr,
                self.d_gate.as_device_ptr(),
                dl.linear_gate.n,
                dl.linear_gate.format,
                dl.q_a.k,
                b,
                hi,
            )?;
        } else {
            self.desc_linear_prepared_t(
                prep_attn,
                &dl.q_a,
                self.d_cur.as_device_ptr(),
                self.d_q_a.as_device_ptr(),
                b,
                hi,
            )?;
            self.desc_linear_prepared_t(
                prep_attn,
                &dl.linear_gate,
                self.d_cur.as_device_ptr(),
                self.d_gate.as_device_ptr(),
                b,
                hi,
            )?;
            self.desc_linear_prepared_t(
                prep_attn,
                &dl.kv_a,
                self.d_cur.as_device_ptr(),
                self.d_kv_a.as_device_ptr(),
                b,
                hi,
            )?;
        }
        if b <= 8
            && dl.q_b.format != WeightFormat::F32
            && (DFLY_Q_LORA & 63) == 0
            && dl.q_b.k == DFLY_Q_LORA
            && b * DFLY_Q_LORA * 2 <= self.d_q12.bytes()
        {
            self.launch_rmsnorm_q8(
                self.d_q_a.as_device_ptr(),
                dl.q_a_norm_ptr,
                0u64,
                DFLY_Q_LORA,
                b,
                cfg.rms_eps,
                fp16_i,
                hi,
            )?;
            self.launch_gemv_q8_prepared(
                dl.q_b.dev_ptr,
                dl.q_b.format,
                dl.q_b.n,
                dl.q_b.k,
                self.d_q_b.as_device_ptr(),
                b,
                hi,
            )?;
        } else {
            {
                let (mut px, mut pw, mut po) = (
                    self.d_q_a.as_device_ptr(),
                    dl.q_a_norm_ptr,
                    self.d_qr.as_device_ptr(),
                );
                let (mut d_i, mut m_i, mut eps, mut fr) =
                    (DFLY_Q_LORA as i32, b as i32, cfg.rms_eps, fp16_i);
                // SAFETY: d_q_a, q_a_norm_ptr, and d_qr hold b rows of DFLY_Q_LORA.
                unsafe {
                    let mut a: [*mut c_void; 7] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_rmsnorm.launch(
                        (b as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            self.desc_linear_t(
                &dl.q_b,
                self.d_qr.as_device_ptr(),
                self.d_q_b.as_device_ptr(),
                b,
                hi,
            )?;
        }

        {
            let (mut pkva, mut pnw, mut pc, mut psl, mut ppos) = (
                self.d_kv_a.as_device_ptr(),
                dl.kv_a_norm_ptr,
                draft_kv_ptr,
                dfly.d_draft_slots.as_device_ptr(),
                self.d_pos.as_device_ptr(),
            );
            let (mut m_i, mut th, mut eps) = (b as i32, theta_sparse, cfg.rms_eps);
            // SAFETY: draft_kv_ptr and d_draft_slots cover b <= DFLY_BMAX draft KV slots.
            unsafe {
                let mut a: [*mut c_void; 8] = [
                    &mut pkva as *mut _ as *mut c_void,
                    &mut pnw as *mut _ as *mut c_void,
                    &mut pc as *mut _ as *mut c_void,
                    &mut psl as *mut _ as *mut c_void,
                    &mut ppos as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut th as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                let f = if kv_q8_i != 0 {
                    &self.kernels.k_kv_write_q8
                } else {
                    &self.kernels.k_kv_write_f16
                };
                f.launch((b as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)?;
            }
        }

        let dl_kvb_repacked = dl.kv_b_code != 0
            && dl.kv_b.k == 512
            && (dl.kv_b.n % 448) == 0
            && is_soa8_eligible(dl.kv_b.format, dl.kv_b.n, dl.kv_b.k);
        if dl_kvb_repacked {
            self.launch_mla_prep_q_sk_v2(
                self.d_q_b.as_device_ptr(),
                dl.kv_b.dev_ptr,
                self.d_pos.as_device_ptr(),
                self.d_qa.as_device_ptr(),
                b,
                DFLY_NH,
                theta_sparse,
                fp16_i,
                dl.kv_b_code,
            )?;
        } else {
            let (mut pqb, mut pkvb, mut ppos, mut pqa) = (
                self.d_q_b.as_device_ptr(),
                dl.kv_b.dev_ptr,
                self.d_pos.as_device_ptr(),
                self.d_qa.as_device_ptr(),
            );
            let (mut m_i, mut nh_i, mut th, mut fr, mut cid) =
                (b as i32, DFLY_NH as i32, theta_sparse, fp16_i, dl.kv_b_code);
            // SAFETY: d_q_b, dl.kv_b, d_pos, and d_qa cover b x DFLY_NH MLA queries.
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
                    (DFLY_NH as u32, 8, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }
        Ok(())
    }

    fn launch_dfly_layer_post_attn(
        &self,
        d: usize,
        b: usize,
        hi: bool,
        fp16_i: i32,
    ) -> Result<bool, String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        let cfg = self.cfg();
        let dl = &dfly.layers[d];
        let dl_kvb_repacked = dl.kv_b_code != 0
            && dl.kv_b.k == 512
            && (dl.kv_b.n % 448) == 0
            && is_soa8_eligible(dl.kv_b.format, dl.kv_b.n, dl.kv_b.k);

        if b <= 8
            && dl.o_proj.format != WeightFormat::F32
            && dl.o_proj.k == DFLY_NH * 256
            && b * dl.o_proj.k * 2 <= self.d_q12.bytes()
        {
            self.launch_mla_vup_gate_sk_dp4a(
                self.d_ctx.as_device_ptr(),
                dl.kv_b.dev_ptr,
                self.d_gate.as_device_ptr(),
                0u64,
                self.d_q12.as_device_ptr(),
                self.d_ds4.as_device_ptr(),
                DFLY_NH,
                b,
                fp16_i,
                dl.kv_b_code,
                dl_kvb_repacked,
                hi,
                hi,
            )?;
            self.launch_gemv_q8_prepared(
                dl.o_proj.dev_ptr,
                dl.o_proj.format,
                dl.o_proj.n,
                dl.o_proj.k,
                self.d_o_proj.as_device_ptr(),
                b,
                hi,
            )?;
        } else if dl_kvb_repacked {
            self.launch_mla_vup_gate_sk_dp4a(
                self.d_ctx.as_device_ptr(),
                dl.kv_b.dev_ptr,
                self.d_gate.as_device_ptr(),
                self.d_q_b.as_device_ptr(),
                0u64,
                0u64,
                DFLY_NH,
                b,
                fp16_i,
                dl.kv_b_code,
                true,
                hi,
                hi,
            )?;
            self.desc_linear_t(
                &dl.o_proj,
                self.d_q_b.as_device_ptr(),
                self.d_o_proj.as_device_ptr(),
                b,
                hi,
            )?;
        } else {
            let (mut pctx, mut pkvb, mut pgate, mut po) = (
                self.d_ctx.as_device_ptr(),
                dl.kv_b.dev_ptr,
                self.d_gate.as_device_ptr(),
                self.d_q_b.as_device_ptr(),
            );
            let (mut nh_i, mut m_i, mut fr, mut cid) =
                (DFLY_NH as i32, b as i32, fp16_i, dl.kv_b_code);
            // SAFETY: d_ctx, dl.kv_b, d_gate, and d_q_b cover b x DFLY_NH outputs.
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
                    (16, DFLY_NH as u32, 1),
                    (128, 1, 1),
                    (b * 512 * 4) as u32,
                    &self.stream,
                    &mut a,
                )?;
            }
            self.desc_linear_t(
                &dl.o_proj,
                self.d_q_b.as_device_ptr(),
                self.d_o_proj.as_device_ptr(),
                b,
                hi,
            )?;
        }

        let prep_mlp = if b <= 8
            && (DFLY_HIDDEN & 63) == 0
            && dl.mlp_gate.k == DFLY_HIDDEN
            && b * DFLY_HIDDEN * 2 <= self.d_q12.bytes()
        {
            let need_cur =
                dl.mlp_gate.format == WeightFormat::F32 || dl.mlp_up.format == WeightFormat::F32;
            self.launch_dfly_rms_resid_norm_q8(
                dfly.d_h.as_device_ptr(),
                self.d_o_proj.as_device_ptr(),
                dl.post_proj_norm_ptr,
                dl.post_attn_norm_ptr,
                if need_cur {
                    self.d_cur.as_device_ptr()
                } else {
                    0u64
                },
                DFLY_HIDDEN,
                b,
                cfg.rms_eps,
                fp16_i,
                hi,
            )?;
            PreparedLinearInput::Q8G64
        } else {
            {
                let (mut px, mut po, mut pnw) = (
                    dfly.d_h.as_device_ptr(),
                    self.d_o_proj.as_device_ptr(),
                    dl.post_proj_norm_ptr,
                );
                let (mut d_i, mut m_i, mut eps, mut fr) =
                    (DFLY_HIDDEN as i32, b as i32, cfg.rms_eps, fp16_i);
                // SAFETY: dfly.d_h, d_o_proj, and post_proj_norm_ptr cover b rows of DFLY_HIDDEN.
                unsafe {
                    let mut a: [*mut c_void; 7] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut pnw as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_dfly_rms_resid.launch(
                        (b as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            let (mut px, mut pw, mut po) = (
                dfly.d_h.as_device_ptr(),
                dl.post_attn_norm_ptr,
                self.d_cur.as_device_ptr(),
            );
            let (mut d_i, mut m_i, mut eps, mut fr) =
                (DFLY_HIDDEN as i32, b as i32, cfg.rms_eps, fp16_i);
            // SAFETY: dfly.d_h, post_attn_norm_ptr, and d_cur hold b rows of DFLY_HIDDEN.
            unsafe {
                let mut a: [*mut c_void; 7] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels.k_rmsnorm.launch(
                    (b as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
            self.prepare_linear_input(self.d_cur.as_device_ptr(), b, dl.mlp_gate.k, hi)?
        };
        let out_row_off = if dl.mlp_gate.n > 0 {
            (b * dl.mlp_gate.k + dl.mlp_gate.n - 1) / dl.mlp_gate.n
        } else {
            0
        };
        let use_fused_dfly_mlp = b <= 8
            && prep_mlp == PreparedLinearInput::Q8G64
            && (dl.mlp_gate.n & 63) == 0
            && is_soa8_eligible(dl.mlp_gate.format, dl.mlp_gate.n, dl.mlp_gate.k)
            && is_soa8_eligible(dl.mlp_up.format, dl.mlp_up.n, dl.mlp_up.k)
            && is_soa8_eligible(dl.mlp_down.format, dl.mlp_down.n, dl.mlp_down.k)
            && out_row_off * dl.mlp_gate.n >= b * dl.mlp_gate.k
            && (out_row_off + b) * dl.mlp_gate.n * 2 <= self.d_q12.bytes()
            && (out_row_off + b) * (dl.mlp_gate.n / 64) * 16 <= self.d_ds4.bytes();
        if use_fused_dfly_mlp {
            self.launch_sh_gate_up_swiglu_q8_soa8_mode(
                dl.mlp_gate.dev_ptr,
                dl.mlp_up.dev_ptr,
                dl.mlp_gate.format,
                dl.mlp_up.format,
                dl.mlp_gate.n,
                dl.mlp_gate.k,
                b,
                out_row_off,
                hi,
                true,
            )?;
            self.launch_gemv_soa8_prepared_at(
                dl.mlp_down.dev_ptr,
                dl.mlp_down.format,
                dl.mlp_down.n,
                dl.mlp_down.k,
                self.d_o_proj.as_device_ptr(),
                b,
                hi,
                out_row_off,
            )?;
        } else {
            self.desc_linear_prepared_t(
                prep_mlp,
                &dl.mlp_gate,
                self.d_cur.as_device_ptr(),
                self.mlp_g_ptr(),
                b,
                hi,
            )?;
            self.desc_linear_prepared_t(
                prep_mlp,
                &dl.mlp_up,
                self.d_cur.as_device_ptr(),
                self.mlp_u_ptr(),
                b,
                hi,
            )?;
            {
                let mut n_sw = (b * DFLY_MLP_INTER) as i32;
                let (mut pg, mut pu, mut ph) =
                    (self.mlp_g_ptr(), self.mlp_u_ptr(), self.mlp_h_ptr());
                // SAFETY: aliased mlp_{g,u,h} buffers hold at least b * DFLY_MLP_INTER elements.
                unsafe {
                    let mut a: [*mut c_void; 4] = [
                        &mut pg as *mut _ as *mut c_void,
                        &mut pu as *mut _ as *mut c_void,
                        &mut ph as *mut _ as *mut c_void,
                        &mut n_sw as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_swiglu_unclamped.launch(
                        (((b * DFLY_MLP_INTER + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            self.desc_linear_t(
                &dl.mlp_down,
                self.mlp_h_ptr(),
                self.d_o_proj.as_device_ptr(),
                b,
                hi,
            )?;
        }
        if d + 1 < DFLY_NUM_LAYERS {
            let dl_next = &dfly.layers[d + 1];
            if b <= 8
                && (DFLY_HIDDEN & 63) == 0
                && dl_next.q_a.k == DFLY_HIDDEN
                && b * DFLY_HIDDEN * 2 <= self.d_q12.bytes()
            {
                let next_need_cur = dl_next.q_a.format == WeightFormat::F32
                    || dl_next.linear_gate.format == WeightFormat::F32
                    || dl_next.kv_a.format == WeightFormat::F32;
                self.launch_dfly_add_norm_q8(
                    dfly.d_h.as_device_ptr(),
                    self.d_o_proj.as_device_ptr(),
                    dl_next.input_norm_ptr,
                    if next_need_cur {
                        self.d_cur.as_device_ptr()
                    } else {
                        0u64
                    },
                    DFLY_HIDDEN,
                    b,
                    cfg.rms_eps,
                    fp16_i,
                    hi,
                )?;
                return Ok(true);
            }
            let mut n_add = (b * DFLY_HIDDEN) as i32;
            let (mut pd, mut ps) = (dfly.d_h.as_device_ptr(), self.d_o_proj.as_device_ptr());
            // SAFETY: dfly.d_h and d_o_proj hold b * DFLY_HIDDEN f32 elements.
            unsafe {
                let mut a: [*mut c_void; 3] = [
                    &mut pd as *mut _ as *mut c_void,
                    &mut ps as *mut _ as *mut c_void,
                    &mut n_add as *mut _ as *mut c_void,
                ];
                self.kernels.k_add_vec.launch(
                    (((b * DFLY_HIDDEN + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
            return Ok(false);
        }
        self.launch_dfly_add_final_norm(
            dfly.d_h.as_device_ptr(),
            self.d_o_proj.as_device_ptr(),
            dfly.final_norm_ptr,
            dfly.d_hf.as_device_ptr(),
            DFLY_HIDDEN,
            b,
            cfg.rms_eps,
            fp16_i,
        )?;
        Ok(false)
    }

    pub(super) fn launch_dfly_topn_from_logits(&self, k_req: usize, cand_n: usize) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        let cfg = self.cfg();
        if k_req == 0 || cand_n == 0 {
            return Ok(());
        }
        let align256 = |n: usize| (n + 255) & !255;
        let eq_cap = 4096usize;
        let hist_bytes = align256(k_req * 2048 * 4);
        let meta_bytes = align256(k_req * 4 * 4);
        let eq_bytes = align256(k_req * eq_cap * 4);
        if hist_bytes + meta_bytes + 2 * eq_bytes <= self.d_kv_b_f32.bytes() {
            let base = self.d_kv_b_f32.as_device_ptr();
            let g_hist = base;
            let g_meta = base + hist_bytes as u64;
            let eq_ords = g_meta + meta_bytes as u64;
            let eq_ids = eq_ords + eq_bytes as u64;
            let mut p_zero = g_hist;
            let mut n_zero = (k_req * 2048) as i32;
            // SAFETY: g_hist inside d_kv_b_f32 holds k_req * 2048 32-bit histogram bins.
            unsafe {
                let mut az: [*mut c_void; 2] = [
                    &mut p_zero as *mut _ as *mut c_void,
                    &mut n_zero as *mut _ as *mut c_void,
                ];
                self.kernels.k_zero_f32.launch(
                    (((k_req * 2048 + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut az,
                )?;
            }
            self.launch_dfly_topn_v2(
                self.logits_ptr(),
                dfly.d_cand.as_device_ptr(),
                g_hist,
                g_meta,
                eq_ords,
                eq_ids,
                cfg.vocab,
                k_req,
                cand_n,
                eq_cap,
                32,
            )?;
        } else {
            let (mut plog, mut pcand) = (self.logits_ptr(), dfly.d_cand.as_device_ptr());
            let (mut v_i, mut k_i, mut n_i) = (cfg.vocab as i32, k_req as i32, cand_n as i32);
            // SAFETY: aliased logits holds k_req * vocab f32s and dfly.d_cand holds k_req * cand_n i32s.
            unsafe {
                let mut a: [*mut c_void; 5] = [
                    &mut plog as *mut _ as *mut c_void,
                    &mut pcand as *mut _ as *mut c_void,
                    &mut v_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_dfly_topn.launch(
                    (k_req as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn launch_dfly_topn_only(&self, k_req: usize, cand_n: usize, hi: bool) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        if k_req == 0 || cand_n == 0 {
            return Ok(());
        }
        let hf_draft_ptr = dfly.d_hf.as_device_ptr() + (DFLY_HIDDEN * 4) as u64;
        self.trunk_linear_t(
            &self.head.lm_head,
            hf_draft_ptr,
            self.logits_ptr(),
            k_req,
            hi,
        )?;
        self.launch_dfly_topn_from_logits(k_req, cand_n)
    }

    fn launch_dfly_mtp_fuse(&self, b: usize, hi: bool, fp16_i: i32) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        let cfg = self.cfg();
        {
            let (mut pw, mut pids, mut pout) = (
                self.head.embed_ptr,
                self.d_ids.as_device_ptr(),
                dfly.d_h.as_device_ptr(),
            );
            let (mut m_i, mut hid_i) = (b as i32, DFLY_HIDDEN as i32);
            // SAFETY: embed_ptr, d_ids, and dfly.d_h hold b <= DFLY_BMAX rows of DFLY_HIDDEN.
            unsafe {
                let mut a: [*mut c_void; 5] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut pids as *mut _ as *mut c_void,
                    &mut pout as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut hid_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_embed_s8k.launch(
                    (b as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }
        let need_mtp_hcin = dfly.mtp_eh_proj.format == WeightFormat::F32;
        self.launch_dfly_mtp_prep_q8_batched(
            dfly.d_h.as_device_ptr(),
            dfly.d_h_slots.as_device_ptr(),
            self.d_swa_rings.as_device_ptr(),
            dfly.mtp_enorm_ptr,
            dfly.mtp_hnorm_ptr,
            if need_mtp_hcin {
                dfly.d_hcin.as_device_ptr()
            } else {
                0u64
            },
            DFLY_HIDDEN,
            b,
            1,
            cfg.rms_eps,
            fp16_i,
            hi,
        )?;
        self.desc_linear_prepared_t(
            if need_mtp_hcin {
                PreparedLinearInput::Raw
            } else {
                PreparedLinearInput::Q8G64
            },
            &dfly.mtp_eh_proj,
            dfly.d_hcin.as_device_ptr(),
            self.d_cur.as_device_ptr(),
            1,
            hi,
        )?;
        self.launch_dfly_mtp_add_batched(
            dfly.d_h.as_device_ptr(),
            dfly.mtp_gate_ptr,
            self.d_cur.as_device_ptr(),
            DFLY_HIDDEN,
            b,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dfly_hc_mlp_rows(
        &self,
        prep_hc: PreparedLinearInput,
        n_rows: usize,
        hi: bool,
    ) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        let hc_out_off = if dfly.hc_gate.n > 0 {
            (n_rows * dfly.hc_gate.k + dfly.hc_gate.n - 1) / dfly.hc_gate.n
        } else {
            0
        };
        let use_fused_hc_mlp = n_rows <= 8
            && prep_hc == PreparedLinearInput::Q8G64
            && (dfly.hc_gate.n & 63) == 0
            && is_soa8_eligible(dfly.hc_gate.format, dfly.hc_gate.n, dfly.hc_gate.k)
            && is_soa8_eligible(dfly.hc_up.format, dfly.hc_up.n, dfly.hc_up.k)
            && is_soa8_eligible(dfly.hc_down.format, dfly.hc_down.n, dfly.hc_down.k)
            && hc_out_off * dfly.hc_gate.n >= n_rows * dfly.hc_gate.k
            && (hc_out_off + n_rows) * dfly.hc_gate.n * 2 <= self.d_q12.bytes()
            && (hc_out_off + n_rows) * (dfly.hc_gate.n / 64) * 16 <= self.d_ds4.bytes();
        if use_fused_hc_mlp {
            self.launch_sh_gate_up_swiglu_q8_soa8(
                dfly.hc_gate.dev_ptr,
                dfly.hc_up.dev_ptr,
                dfly.hc_gate.format,
                dfly.hc_up.format,
                dfly.hc_gate.n,
                dfly.hc_gate.k,
                n_rows,
                hc_out_off,
                hi,
            )?;
            self.launch_gemv_soa8_prepared_at(
                dfly.hc_down.dev_ptr,
                dfly.hc_down.format,
                dfly.hc_down.n,
                dfly.hc_down.k,
                self.d_o_proj.as_device_ptr(),
                n_rows,
                hi,
                hc_out_off,
            )?;
        } else {
            self.desc_linear_prepared_t(
                prep_hc,
                &dfly.hc_gate,
                dfly.d_hcin.as_device_ptr(),
                self.mlp_g_ptr(),
                n_rows,
                hi,
            )?;
            self.desc_linear_prepared_t(
                prep_hc,
                &dfly.hc_up,
                dfly.d_hcin.as_device_ptr(),
                self.mlp_u_ptr(),
                n_rows,
                hi,
            )?;
            {
                let mut n_sw = (n_rows * DFLY_HIDDEN) as i32;
                let (mut pg, mut pu, mut ph) =
                    (self.mlp_g_ptr(), self.mlp_u_ptr(), self.mlp_h_ptr());
                // SAFETY: aliased mlp_{g,u,h} buffers hold at least n_rows * DFLY_HIDDEN elements.
                unsafe {
                    let mut a: [*mut c_void; 4] = [
                        &mut pg as *mut _ as *mut c_void,
                        &mut pu as *mut _ as *mut c_void,
                        &mut ph as *mut _ as *mut c_void,
                        &mut n_sw as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_swiglu_unclamped.launch(
                        (((n_rows * DFLY_HIDDEN + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            self.desc_linear_t(
                &dfly.hc_down,
                self.mlp_h_ptr(),
                self.d_o_proj.as_device_ptr(),
                n_rows,
                hi,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_dfly_hc_step(
        &self,
        j: usize,
        check_conf: bool,
        cand_n: usize,
        lm_code_opt: Option<i32>,
        hi: bool,
        fp16_i: i32,
    ) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        let cfg = self.cfg();
        let use_fused_hc = (DFLY_HIDDEN & 255) == 0
            && dfly.hc_gate.k == 2 * DFLY_HIDDEN
            && 2 * DFLY_HIDDEN * 2 <= self.d_q12.bytes();
        if use_fused_hc {
            let need_hcin =
                dfly.hc_gate.format == WeightFormat::F32 || dfly.hc_up.format == WeightFormat::F32;
            self.launch_dfly_hc_prep_q8(
                self.head.embed_ptr,
                self.d_ids.as_device_ptr(),
                dfly.d_hf.as_device_ptr(),
                1,
                j,
                dfly.hc_hidden_norm_ptr,
                dfly.hc_embed_norm_ptr,
                if need_hcin {
                    dfly.d_hcin.as_device_ptr()
                } else {
                    0u64
                },
                DFLY_HIDDEN,
                1,
                cfg.rms_eps,
                fp16_i,
                hi,
            )?;
            let prep_hc = if need_hcin {
                PreparedLinearInput::Raw
            } else {
                PreparedLinearInput::Q8G64
            };
            self.launch_dfly_hc_mlp_rows(prep_hc, 1, hi)?;
            self.launch_dfly_hcorr_conf(
                dfly.d_hf.as_device_ptr(),
                1,
                j,
                self.d_o_proj.as_device_ptr(),
                dfly.conf_w_ptr,
                dfly.conf_b_ptr,
                dfly.d_hcorr.as_device_ptr(),
                dfly.d_conf.as_device_ptr(),
                DFLY_HIDDEN,
                1,
                check_conf,
            )?;
        } else {
            {
                let (mut pw, mut pids, mut pout) = (
                    self.head.embed_ptr,
                    self.d_ids.as_device_ptr(),
                    dfly.d_ec.as_device_ptr(),
                );
                let (mut m_i, mut hid_i) = (1i32, DFLY_HIDDEN as i32);
                // SAFETY: embed_ptr, d_ids, and dfly.d_ec hold 1 row of DFLY_HIDDEN.
                unsafe {
                    let mut a: [*mut c_void; 5] = [
                        &mut pw as *mut _ as *mut c_void,
                        &mut pids as *mut _ as *mut c_void,
                        &mut pout as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut hid_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_embed_s8k.launch(
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            let hfj_ptr = dfly.d_hf.as_device_ptr() + (j * DFLY_HIDDEN * 4) as u64;
            {
                let (mut px, mut pw, mut po) =
                    (hfj_ptr, dfly.hc_hidden_norm_ptr, dfly.d_hcin.as_device_ptr());
                let (mut d_i, mut m_i, mut eps, mut fr) =
                    (DFLY_HIDDEN as i32, 1i32, cfg.rms_eps, fp16_i);
                // SAFETY: hfj_ptr, hc_hidden_norm_ptr, and first half of d_hcin hold DFLY_HIDDEN elements.
                unsafe {
                    let mut a: [*mut c_void; 7] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                    ];
                    self.kernels
                        .k_rmsnorm
                        .launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)?;
                }
                let (mut pe, mut pew, mut po2) = (
                    dfly.d_ec.as_device_ptr(),
                    dfly.hc_embed_norm_ptr,
                    dfly.d_hcin.as_device_ptr() + (DFLY_HIDDEN * 4) as u64,
                );
                // SAFETY: dfly.d_ec, hc_embed_norm_ptr, and second half of d_hcin hold DFLY_HIDDEN elements.
                unsafe {
                    let mut a: [*mut c_void; 7] = [
                        &mut pe as *mut _ as *mut c_void,
                        &mut pew as *mut _ as *mut c_void,
                        &mut po2 as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                    ];
                    self.kernels
                        .k_rmsnorm
                        .launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)?;
                }
            }
            let prep_hc =
                self.prepare_linear_input(dfly.d_hcin.as_device_ptr(), 1, dfly.hc_gate.k, hi)?;
            self.launch_dfly_hc_mlp_rows(prep_hc, 1, hi)?;
            dfly.d_hcorr
                .copy_from_dev_async(0, hfj_ptr, DFLY_HIDDEN * 4, &self.stream)?;
            {
                let mut n_add = DFLY_HIDDEN as i32;
                let (mut pd, mut ps) = (dfly.d_hcorr.as_device_ptr(), self.d_o_proj.as_device_ptr());
                // SAFETY: dfly.d_hcorr and d_o_proj hold DFLY_HIDDEN f32 elements.
                unsafe {
                    let mut a: [*mut c_void; 3] = [
                        &mut pd as *mut _ as *mut c_void,
                        &mut ps as *mut _ as *mut c_void,
                        &mut n_add as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_add_vec.launch(
                        (((DFLY_HIDDEN + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            if check_conf {
                let (mut phc, mut pw, mut pb, mut po) = (
                    dfly.d_hcorr.as_device_ptr(),
                    dfly.conf_w_ptr,
                    dfly.conf_b_ptr,
                    dfly.d_conf.as_device_ptr(),
                );
                let mut d_i = DFLY_HIDDEN as i32;
                // SAFETY: dfly.d_hcorr, conf_w/b, and dfly.d_conf are valid device allocations.
                unsafe {
                    let mut a: [*mut c_void; 5] = [
                        &mut phc as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut pb as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_dfly_conf_score.launch(
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
        }
        if let Some(lm_code_i) = lm_code_opt.filter(|_| cand_n > 0) {
            self.launch_dfly_cand_score_only(j, cand_n, lm_code_i, hi)?;
        }
        Ok(())
    }

    pub(super) fn launch_dfly_cand_score_only(
        &self,
        j: usize,
        cand_n: usize,
        lm_code_i: i32,
        hi: bool,
    ) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        let cand_off = (j - 1) * cand_n * 4;
        let lm_is_soa8 = is_soa8_eligible(
            self.head.lm_head.format,
            self.head.lm_head.n,
            self.head.lm_head.k,
        );
        if lm_code_i != 0 {
            self.launch_dfly_cand_score_dp4a(
                self.head.lm_head.dev_ptr,
                dfly.d_cand.as_device_ptr() + cand_off as u64,
                dfly.d_hcorr.as_device_ptr(),
                dfly.d_cscore.as_device_ptr(),
                cand_n,
                DFLY_HIDDEN,
                lm_code_i,
                lm_is_soa8,
                hi,
            )
        } else {
            let (mut pw, mut pcand, mut px, mut pout) = (
                self.head.lm_head.dev_ptr,
                dfly.d_cand.as_device_ptr() + cand_off as u64,
                dfly.d_hcorr.as_device_ptr(),
                dfly.d_cscore.as_device_ptr(),
            );
            let (mut n_i, mut hid_i, mut cid_i) = (cand_n as i32, DFLY_HIDDEN as i32, lm_code_i);
            // SAFETY: F32 lm_head, dfly.d_cand slice, dfly.d_hcorr, and dfly.d_cscore hold cand_n candidates.
            unsafe {
                let mut a: [*mut c_void; 7] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut pcand as *mut _ as *mut c_void,
                    &mut px as *mut _ as *mut c_void,
                    &mut pout as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut hid_i as *mut _ as *mut c_void,
                    &mut cid_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_dfly_cand_score.launch(
                    (((cand_n + 7) / 8) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )
            }
        }
    }

    pub(in crate::gpu_runtime) fn launch_dfly_hc_conf_only(
        &self,
        j: usize,
        hi: bool,
        fp16_i: i32,
    ) -> Result<(), String> {
        self.launch_dfly_hc_step(j, true, 0, None, hi, fp16_i)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_dfly_body_j1(
        &self,
        b: usize,
        sb: usize,
        hi: bool,
        fp16_i: i32,
        kv_q8_i: i32,
        theta_sparse: f32,
        use_sparse: bool,
    ) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        self.launch_dfly_mtp_fuse(b, hi, fp16_i)?;
        let mut pre_q8_ready = false;
        for d in 0..DFLY_NUM_LAYERS {
            let dl = &dfly.layers[d];
            let target_kv_ptr = self.layers[DFLY_TARGET_KV_LAYERS[d]].kv_cache_ptr;
            let draft_kv_ptr = dfly.d_draft_kv.as_device_ptr() + (d * DFLY_BMAX * sb) as u64;
            self.launch_dfly_layer_pre_attn(
                d,
                b,
                sb,
                hi,
                fp16_i,
                kv_q8_i,
                theta_sparse,
                pre_q8_ready,
            )?;
            if DFLY_NH >= 16 && (DFLY_NH & 15) == 0 && (kv_q8_i != 0 || fp16_i != 0) {
                let want_splits = 8usize;
                if use_sparse && self.gpu_indexer_enabled {
                    let top_g_ptr = self.d_dfly_active_top_g.as_device_ptr()
                        + (d * 4 * self.dfly_top_g_stride * 4) as u64;
                    self.launch_dfly_paged_attn_sparse_tc(
                        self.d_qa.as_device_ptr(),
                        target_kv_ptr,
                        draft_kv_ptr,
                        dl.sinks_ptr,
                        self.d_ctx.as_device_ptr(),
                        self.d_block_tables.as_device_ptr(),
                        top_g_ptr,
                        self.d_dfly_active_top_g_pos.as_device_ptr(),
                        self.d_pos.as_device_ptr(),
                        kv_q8_i,
                        fp16_i,
                        DFLY_NH,
                        b,
                        want_splits,
                    )?;
                } else {
                    self.launch_dfly_paged_attn_tc(
                        self.d_qa.as_device_ptr(),
                        target_kv_ptr,
                        draft_kv_ptr,
                        dl.sinks_ptr,
                        self.d_ctx.as_device_ptr(),
                        self.d_block_tables.as_device_ptr(),
                        self.d_pos.as_device_ptr(),
                        kv_q8_i,
                        fp16_i,
                        DFLY_NH,
                        b,
                        want_splits,
                    )?;
                }
            } else {
                let (mut pqa, mut ptc, mut pdc, mut ps, mut pctx, mut pbt, mut ppos) = (
                    self.d_qa.as_device_ptr(),
                    target_kv_ptr,
                    draft_kv_ptr,
                    dl.sinks_ptr,
                    self.d_ctx.as_device_ptr(),
                    self.d_block_tables.as_device_ptr(),
                    self.d_pos.as_device_ptr(),
                );
                let (mut bs_i, mut kq8_i, mut fr, mut nh_i, mut b_i) = (
                    KV_BLOCK_SIZE as i32,
                    kv_q8_i,
                    fp16_i,
                    DFLY_NH as i32,
                    b as i32,
                );
                // SAFETY: target_kv_ptr, draft_kv_ptr, block table, d_pos, and d_ctx match reserved KV and b x DFLY_NH.
                unsafe {
                    let mut a: [*mut c_void; 12] = [
                        &mut pqa as *mut _ as *mut c_void,
                        &mut ptc as *mut _ as *mut c_void,
                        &mut pdc as *mut _ as *mut c_void,
                        &mut ps as *mut _ as *mut c_void,
                        &mut pctx as *mut _ as *mut c_void,
                        &mut pbt as *mut _ as *mut c_void,
                        &mut bs_i as *mut _ as *mut c_void,
                        &mut ppos as *mut _ as *mut c_void,
                        &mut kq8_i as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut b_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_dfly_paged_attn.launch(
                        (DFLY_NH as u32, b as u32, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            pre_q8_ready = self.launch_dfly_layer_post_attn(d, b, hi, fp16_i)?;
        }
        self.launch_dfly_hc_conf_only(1, hi, fp16_i)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_dfly_batch_k1_body(
        &self,
        n_req: usize,
        max_blocks: usize,
        sb: usize,
        hi: bool,
        fp16_i: i32,
        kv_q8_i: i32,
        theta_sparse: f32,
        use_sparse: bool,
    ) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        let cfg = self.cfg();
        let b = n_req * 2;
        {
            let (mut pw, mut pids, mut pout) = (
                self.head.embed_ptr,
                self.d_ids.as_device_ptr(),
                dfly.d_h.as_device_ptr(),
            );
            let (mut m_i, mut hid_i) = (b as i32, DFLY_HIDDEN as i32);
            // SAFETY: embed_ptr, d_ids, and dfly.d_h hold b <= DFLY_BMAX rows of DFLY_HIDDEN.
            unsafe {
                let mut a: [*mut c_void; 5] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut pids as *mut _ as *mut c_void,
                    &mut pout as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut hid_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_embed_s8k.launch(
                    (b as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }
        let need_mtp_hcin = dfly.mtp_eh_proj.format == WeightFormat::F32;
        self.launch_dfly_mtp_prep_q8_batched(
            dfly.d_h.as_device_ptr(),
            dfly.d_h_slots.as_device_ptr(),
            self.d_swa_rings.as_device_ptr(),
            dfly.mtp_enorm_ptr,
            dfly.mtp_hnorm_ptr,
            if need_mtp_hcin {
                dfly.d_hcin.as_device_ptr()
            } else {
                0u64
            },
            DFLY_HIDDEN,
            2,
            n_req,
            cfg.rms_eps,
            fp16_i,
            hi,
        )?;
        self.desc_linear_prepared_t(
            if need_mtp_hcin {
                PreparedLinearInput::Raw
            } else {
                PreparedLinearInput::Q8G64
            },
            &dfly.mtp_eh_proj,
            dfly.d_hcin.as_device_ptr(),
            self.d_cur.as_device_ptr(),
            n_req,
            hi,
        )?;
        self.launch_dfly_mtp_add_batched(
            dfly.d_h.as_device_ptr(),
            dfly.mtp_gate_ptr,
            self.d_cur.as_device_ptr(),
            DFLY_HIDDEN,
            2,
            n_req,
        )?;
        let want_splits = if b >= 6 { 4usize } else { 8usize };
        let mut pre_q8_ready = false;
        for d in 0..DFLY_NUM_LAYERS {
            let dl = &dfly.layers[d];
            let target_kv_ptr = self.layers[DFLY_TARGET_KV_LAYERS[d]].kv_cache_ptr;
            let draft_kv_ptr = dfly.d_draft_kv.as_device_ptr() + (d * DFLY_BMAX * sb) as u64;
            self.launch_dfly_layer_pre_attn(
                d,
                b,
                sb,
                hi,
                fp16_i,
                kv_q8_i,
                theta_sparse,
                pre_q8_ready,
            )?;
            if use_sparse && self.gpu_indexer_enabled {
                let top_g_ptr = self.d_dfly_active_top_g.as_device_ptr()
                    + (d * 4 * self.dfly_top_g_stride * 4) as u64;
                self.launch_dfly_batch_k1_paged_attn_sparse_tc(
                    self.d_qa.as_device_ptr(),
                    target_kv_ptr,
                    draft_kv_ptr,
                    dl.sinks_ptr,
                    self.d_ctx.as_device_ptr(),
                    self.d_block_tables.as_device_ptr(),
                    top_g_ptr,
                    self.d_dfly_active_top_g_pos.as_device_ptr(),
                    max_blocks,
                    self.d_seq_lens.as_device_ptr(),
                    kv_q8_i,
                    fp16_i,
                    DFLY_NH,
                    b,
                    want_splits,
                )?;
            } else {
                self.launch_dfly_batch_k1_paged_attn_tc(
                    self.d_qa.as_device_ptr(),
                    target_kv_ptr,
                    draft_kv_ptr,
                    dl.sinks_ptr,
                    self.d_ctx.as_device_ptr(),
                    self.d_block_tables.as_device_ptr(),
                    max_blocks,
                    self.d_seq_lens.as_device_ptr(),
                    kv_q8_i,
                    fp16_i,
                    DFLY_NH,
                    b,
                    want_splits,
                )?;
            }
            pre_q8_ready = self.launch_dfly_layer_post_attn(d, b, hi, fp16_i)?;
        }
        let need_hc_hcin =
            dfly.hc_gate.format == WeightFormat::F32 || dfly.hc_up.format == WeightFormat::F32;
        self.launch_dfly_hc_prep_q8(
            self.head.embed_ptr,
            self.d_phys_dsa.as_device_ptr(),
            dfly.d_hf.as_device_ptr(),
            2,
            1,
            dfly.hc_hidden_norm_ptr,
            dfly.hc_embed_norm_ptr,
            if need_hc_hcin {
                dfly.d_hcin.as_device_ptr()
            } else {
                0u64
            },
            DFLY_HIDDEN,
            n_req,
            cfg.rms_eps,
            fp16_i,
            hi,
        )?;
        self.launch_dfly_hc_mlp_rows(
            if need_hc_hcin {
                PreparedLinearInput::Raw
            } else {
                PreparedLinearInput::Q8G64
            },
            n_req,
            hi,
        )?;
        self.launch_dfly_hcorr_conf(
            dfly.d_hf.as_device_ptr(),
            2,
            1,
            self.d_o_proj.as_device_ptr(),
            dfly.conf_w_ptr,
            dfly.conf_b_ptr,
            dfly.d_hcorr.as_device_ptr(),
            dfly.d_conf.as_device_ptr(),
            DFLY_HIDDEN,
            n_req,
            true,
        )
    }

    fn launch_dfly_hcorr_post_greedy(&self, hi: bool) -> Result<(), String> {
        let hcorr_ptr = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?
            .d_hcorr
            .as_device_ptr();
        self.trunk_linear_t(&self.head.lm_head, hcorr_ptr, self.logits_ptr(), 1, hi)?;
        self.launch_argmax_gpu_only(1)
    }

    fn launch_dfly_hcorr_post_topn(&self, cand_n: usize, hi: bool) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        let vocab = self.weights.manifest.config.vocab;
        self.trunk_linear_t(
            &self.head.lm_head,
            dfly.d_hcorr.as_device_ptr(),
            self.logits_ptr(),
            1,
            hi,
        )?;
        self.launch_dfly_topn_from_logits(1, cand_n)?;
        self.launch_dfly_gather_topn_scores(
            self.logits_ptr(),
            dfly.d_cand.as_device_ptr(),
            dfly.d_cscore.as_device_ptr(),
            vocab,
            1,
            cand_n,
        )
    }

    pub(super) fn sample_dfly_from_hcorr(
        &mut self,
        sampling: &SamplingParams,
        rng_state: &mut u64,
        hi: bool,
    ) -> Result<(DraftCandidate, u64), String> {
        let vocab = self.weights.manifest.config.vocab;
        let lm_reads = self.head.lm_head.bytes as u64;
        let greedy = sampling.temperature <= 0.0 || sampling.top_k == 1;
        let cand = if greedy {
            let key = 151usize;
            if self.use_cuda_graphs {
                if let Some(g) = self.dfly_topn_graphs.get(&key) {
                    g.launch(&self.stream)?;
                } else {
                    let g = self
                        .stream
                        .capture_graph(|_| self.launch_dfly_hcorr_post_greedy(hi))?;
                    g.launch(&self.stream)?;
                    self.dfly_topn_graphs.insert_synced(key, g, &self.stream)?;
                }
            } else {
                self.launch_dfly_hcorr_post_greedy(hi)?;
            }
            let mut tok = [0i32; 1];
            self.d_argmax.download_at_async(0, &mut tok, &self.stream)?;
            self.stream.synchronize()?;
            DraftCandidate {
                token_id: tok[0],
                q_dist: Vec::new(),
            }
        } else {
            let cand_n = DFLY_TOPN_CANDS.min(vocab);
            let key = 150usize;
            if self.use_cuda_graphs {
                if let Some(g) = self.dfly_topn_graphs.get(&key) {
                    g.launch(&self.stream)?;
                } else {
                    let g = self
                        .stream
                        .capture_graph(|_| self.launch_dfly_hcorr_post_topn(cand_n, hi))?;
                    g.launch(&self.stream)?;
                    self.dfly_topn_graphs.insert_synced(key, g, &self.stream)?;
                }
            } else {
                self.launch_dfly_hcorr_post_topn(cand_n, hi)?;
            }
            {
                let dfly = self
                    .dfly
                    .as_ref()
                    .ok_or_else(|| "missing dfly state".to_string())?;
                // SAFETY: dfly.h_cand holds DFLY_KMAX * DFLY_TOPN_CANDS >= cand_n i32s.
                let c_ids = unsafe {
                    core::slice::from_raw_parts_mut(dfly.h_cand.as_ptr() as *mut i32, cand_n)
                };
                dfly.d_cand.download_at_async(0, c_ids, &self.stream)?;
                // SAFETY: dfly.h_cscore holds max_batch_reqs * DFLY_TOPN_CANDS >= cand_n f32s.
                let c_sc = unsafe {
                    core::slice::from_raw_parts_mut(dfly.h_cscore.as_ptr() as *mut f32, cand_n)
                };
                dfly.d_cscore.download_at_async(0, c_sc, &self.stream)?;
                self.stream.synchronize()?;
                self.dfly_cand_ids[..cand_n].copy_from_slice(c_ids);
                self.dfly_cand_scores[..cand_n].copy_from_slice(c_sc);
            }
            self.sample_dfly_cands(cand_n, false, sampling, rng_state)
        };
        Ok((cand, lm_reads))
    }
}
