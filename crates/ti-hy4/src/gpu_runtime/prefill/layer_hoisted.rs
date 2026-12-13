use std::ffi::c_void;
use ti_cpu::{HY4_D, HY4_E, HY4_TOPK};
use ti_cuda::{CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_16F, CUDA_R_32F};
use ti_format::WeightFormat;
use ti_kv::{SeqKvState, KV_BLOCK_SIZE};
use super::super::{BatchTokenStep, Hy4GpuRuntime, ATTN_SUBCHUNK, PREFILL_K_BLK, SPARSE_PREFILL_MIN_POS};
use super::linear::is_soa8_eligible;

impl Hy4GpuRuntime {
    pub(in crate::gpu_runtime) fn can_hoist_prefill_layer(&self, il: usize, m: usize) -> bool {
        if m <= ATTN_SUBCHUNK || self.cublas.is_none() {
            return false;
        }
        let f16_ok = |f: WeightFormat| {
            matches!(
                f,
                WeightFormat::S3K
                    | WeightFormat::S4K
                    | WeightFormat::S5K
                    | WeightFormat::S6K
                    | WeightFormat::S8K
                    | WeightFormat::Q8Row
                    | WeightFormat::F32
            )
        };
        let cfg = self.cfg();
        let l = &self.layers[il];
        let kv_b_bytes = (l.kv_b.n * l.kv_b.k * 2 + 255) & !255;
        let q_b_bytes = (l.q_b.n * l.q_b.k * 2 + 255) & !255;
        let basic = m * cfg.hidden * 2 <= self.d_z_cpu.bytes()
            && m * cfg.q_lora * 2 <= self.d_x_f16.bytes()
            && m * HY4_D * 2 <= self.d_x_f16.bytes()
            && m * cfg.q_lora * 4 <= self.mlp_g_bytes()
            && m * cfg.q_lora * 4 <= self.mlp_u_bytes()
            && m * 576 * 4 <= self.d_kv_a.bytes()
            && m * HY4_E * 4 <= self.mlp_g_bytes()
            && m * HY4_D * 4 <= self.d_z_in.bytes()
            && m * HY4_D * 4 <= self.mlp_g_bytes()
            && m * HY4_D * 4 <= self.mlp_u_bytes()
            && m * HY4_D * 4 <= self.mlp_h_bytes()
            && m * cfg.hidden * 4 <= self.d_f3m.bytes()
            && m * cfg.hidden * 4 <= self.d_cur.bytes()
            && f16_ok(l.q_a.format)
            && f16_ok(l.q_b.format)
            && f16_ok(l.kv_a.format)
            && f16_ok(l.linear_gate.format)
            && f16_ok(l.o_proj.format)
            && self.can_f16_gemm_w(l.q_a.format, l.q_a.n, l.q_a.k)
            && self.can_f16_gemm_w(l.kv_a.format, l.kv_a.n, l.kv_a.k)
            && self.can_f16_gemm_w(l.linear_gate.format, l.linear_gate.n, l.linear_gate.k)
            && self.can_f16_gemm_w(l.o_proj.format, l.o_proj.n, l.o_proj.k)
            && kv_b_bytes + q_b_bytes <= self.d_w_f16.bytes()
            && l.idx.map_or(true, |idx| {
                f16_ok(idx.q_proj.format)
                    && f16_ok(idx.tk_proj.format)
                    && f16_ok(idx.hw_proj.format)
                    && self.can_f16_gemm_w(idx.q_proj.format, idx.q_proj.n, idx.q_proj.k)
                    && self.can_f16_gemm_w(idx.tk_proj.format, idx.tk_proj.n, idx.tk_proj.k)
                    && self.can_f16_gemm_w(idx.hw_proj.format, idx.hw_proj.n, idx.hw_proj.k)
                    && m * cfg.idx_dim * 4 <= self.d_qa.bytes()
                    && self.idx_max_g * 4 <= self.d_qa.bytes()
                    && ((m + 31) / 32) <= 64
                    && m * cfg.n_idx_head * 4 <= self.d_cur.bytes()
                    && ATTN_SUBCHUNK * cfg.n_idx_head * cfg.idx_dim * 4 <= self.d_ctx.bytes()
                    && ATTN_SUBCHUNK * cfg.n_idx_head * cfg.idx_dim * 2 <= self.d_q_b.bytes()
            });
        if !basic {
            return false;
        }
        if il >= 1 {
            let moe_ok = l
                .router_gate
                .is_some_and(|t| f16_ok(t.format) && self.can_f16_gemm_w(t.format, t.n, t.k))
                && l.routed_down
                    .is_some_and(|t| f16_ok(t.format) && self.can_f16_gemm_w(t.format, t.n, t.k))
                && l.sh_gate
                    .is_some_and(|t| f16_ok(t.format) && self.can_f16_gemm_w(t.format, t.n, t.k))
                && l.sh_up
                    .is_some_and(|t| f16_ok(t.format) && self.can_f16_gemm_w(t.format, t.n, t.k))
                && l.sh_down
                    .is_some_and(|t| f16_ok(t.format) && self.can_f16_gemm_w(t.format, t.n, t.k))
                && l.routed_up
                    .is_some_and(|t| f16_ok(t.format) && self.can_f16_gemm_w(t.format, t.n, t.k));
            if !moe_ok {
                return false;
            }
        }
        let sub_f32 = ATTN_SUBCHUNK * l.nh * 256 * 4;
        let sub_f16 = ATTN_SUBCHUNK * l.nh * 256 * 2;
        let dsa8_ok = 2 * sub_f32 <= self.d_gate.bytes()
            && 3 * sub_f32 <= self.d_f3m.bytes()
            && 2 * sub_f32 <= self.d_y_pairs.bytes()
            && sub_f32 <= self.d_z_out.bytes()
            && 6 * sub_f16 <= self.d_cur.bytes()
            && 2 * sub_f16 <= self.d_gate.bytes();
        let swa4_ok = sub_f32 <= self.d_gate.bytes()
            && sub_f32 <= self.d_f3m.bytes()
            && sub_f32 <= self.d_y_pairs.bytes()
            && sub_f32 <= self.d_cur.bytes()
            && 2 * sub_f16 <= self.d_gate.bytes()
            && 2 * sub_f16 <= self.d_y_pairs.bytes();
        dsa8_ok || swa4_ok
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_runtime) fn launch_layer_part_a_hoisted(
        &mut self,
        il: usize,
        m: usize,
        max_blocks: usize,
        hi: bool,
        fp16_i: i32,
        kv_q8_i: i32,
        p0_all: i32,
        swa_ring: i32,
    ) -> Result<(), String> {
        if self.cublas.is_none() {
            return Err("cublas required for hoisted prefill".to_string());
        }
        let cfg = self.cfg().clone();
        let l = self.layers[il];

        let cur_f16_ptr = self.d_z_cpu.as_device_ptr();
        if (cfg.hidden & 3) == 0 {
            self.launch_hc_pre_f16(&l.attn_hc, self.d_x.as_device_ptr(), 8, cur_f16_ptr, m)?;
        } else {
            self.launch_hc_pre_slice(&l.attn_hc, self.d_x.as_device_ptr(), 8, 0, m)?;
            self.f32_to_f16_range(self.d_cur.as_device_ptr(), cur_f16_ptr, m * cfg.hidden)?;
        }

        self.dequant_weight_to_f16(l.q_a.dev_ptr, l.q_a.format, l.q_a.n, l.q_a.k)?;
        if let Some(ref cb) = self.cublas {
            cb.gemm_f16_tn_f32(
                self.d_w_f16.as_device_ptr(),
                cur_f16_ptr,
                self.mlp_g_ptr(),
                m,
                l.q_a.n,
                l.q_a.k,
                &self.stream,
            )?;
        }
        let qr_f16_ptr = self.d_x_f16.as_device_ptr();
        if (cfg.q_lora & 3) == 0 {
            let (mut px, mut pw, mut py) = (self.mlp_g_ptr(), l.q_a_norm_ptr, qr_f16_ptr);
            let (mut d_i, mut m_i, mut eps, mut fr) =
                (cfg.q_lora as i32, m as i32, cfg.rms_eps, fp16_i);
            // SAFETY: aliased mlp_g, q_a_norm_ptr, and qr_f16_ptr hold m rows of q_lora elements.
            unsafe {
                let mut a: [*mut c_void; 7] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut py as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels.k_rmsnorm_f16.launch(
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        } else {
            let (mut px, mut pw, mut py) = (self.mlp_g_ptr(), l.q_a_norm_ptr, self.mlp_u_ptr());
            let (mut d_i, mut m_i, mut eps, mut fr) =
                (cfg.q_lora as i32, m as i32, cfg.rms_eps, fp16_i);
            // SAFETY: aliased mlp_g, q_a_norm_ptr, and mlp_u hold m rows of q_lora elements.
            unsafe {
                let mut a: [*mut c_void; 7] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut py as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels.k_rmsnorm.launch(
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
            self.f32_to_f16_range(self.mlp_u_ptr(), qr_f16_ptr, m * cfg.q_lora)?;
        }

        self.dequant_weight_to_f16(l.kv_a.dev_ptr, l.kv_a.format, l.kv_a.n, l.kv_a.k)?;
        if let Some(ref cb) = self.cublas {
            cb.gemm_f16_tn_f32(
                self.d_w_f16.as_device_ptr(),
                cur_f16_ptr,
                self.d_kv_a.as_device_ptr(),
                m,
                l.kv_a.n,
                l.kv_a.k,
                &self.stream,
            )?;
        }
        let hoisted_sparse_ready = if !l.is_swa && l.idx.is_some() {
            self.launch_dsa_indexer_hoisted_prefill(
                il,
                cur_f16_ptr,
                qr_f16_ptr,
                m,
                max_blocks,
                p0_all,
                swa_ring,
            )?
        } else {
            false
        };
        let cb = self
            .cublas
            .as_ref()
            .ok_or_else(|| "cublas required for hoisted prefill".to_string())?;
        let mut hoisted_u_counts = [0i32; 64];
        let mut hoisted_u_counts_synced = false;

        let sub_f32 = ATTN_SUBCHUNK * l.nh * 256 * 4;
        let sub_f16 = ATTN_SUBCHUNK * l.nh * 256 * 2;
        let use_dsa8 = 2 * sub_f32 <= self.d_gate.bytes()
            && 3 * sub_f32 <= self.d_f3m.bytes()
            && 2 * sub_f32 <= self.d_y_pairs.bytes()
            && sub_f32 <= self.d_z_out.bytes()
            && 6 * sub_f16 <= self.d_cur.bytes()
            && 2 * sub_f16 <= self.d_gate.bytes();
        let super_subs = if use_dsa8 { 8usize } else { 4usize };
        let super_m = super_subs * ATTN_SUBCHUNK;

        let gate_ptrs: [u64; 8] = if use_dsa8 {
            [
                self.d_gate.as_device_ptr(),
                self.d_gate.as_device_ptr() + sub_f32 as u64,
                self.d_f3m.as_device_ptr(),
                self.d_f3m.as_device_ptr() + sub_f32 as u64,
                self.d_f3m.as_device_ptr() + (2 * sub_f32) as u64,
                self.d_y_pairs.as_device_ptr(),
                self.d_y_pairs.as_device_ptr() + sub_f32 as u64,
                self.d_z_out.as_device_ptr(),
            ]
        } else {
            [
                self.d_gate.as_device_ptr(),
                self.d_f3m.as_device_ptr(),
                self.d_y_pairs.as_device_ptr(),
                self.d_cur.as_device_ptr(),
                0,
                0,
                0,
                0,
            ]
        };
        let o_f16_ptrs: [u64; 8] = if use_dsa8 {
            [
                self.d_cur.as_device_ptr(),
                self.d_cur.as_device_ptr() + sub_f16 as u64,
                self.d_cur.as_device_ptr() + (2 * sub_f16) as u64,
                self.d_cur.as_device_ptr() + (3 * sub_f16) as u64,
                self.d_cur.as_device_ptr() + (4 * sub_f16) as u64,
                self.d_cur.as_device_ptr() + (5 * sub_f16) as u64,
                self.d_gate.as_device_ptr(),
                self.d_gate.as_device_ptr() + sub_f16 as u64,
            ]
        } else {
            [
                self.d_gate.as_device_ptr(),
                self.d_gate.as_device_ptr() + sub_f16 as u64,
                self.d_y_pairs.as_device_ptr(),
                self.d_y_pairs.as_device_ptr() + sub_f16 as u64,
                0,
                0,
                0,
                0,
            ]
        };

        let kv_b_f16_ptr = self.d_w_f16.as_device_ptr();
        let kv_b_f16_bytes = (l.kv_b.n * l.kv_b.k * 2 + 255) & !255;
        let q_b_f16_ptr = kv_b_f16_ptr + kv_b_f16_bytes as u64;
        let pl = self.prefill_layout;
        let ws = self.d_kv_b_f32.as_device_ptr();
        let qa_ws = self.d_qa.as_device_ptr();
        let q_f16_ptr = ws + pl.q_f16_off as u64;
        let qb_f16_ptr = self.d_ctx.as_device_ptr();
        let k_tile_ptr = ws + pl.k_tile_off as u64;
        let s_tile_ptr = qa_ws + pl.s_tile_off as u64;
        let p_tile_ptr = qa_ws + pl.p_tile_off as u64;
        let ctx_tile_ptr = qa_ws + pl.ctx_tile_off as u64;
        let m_state_ptr = qa_ws + pl.m_state_off as u64;
        let l_state_ptr = qa_ws + pl.l_state_off as u64;
        let tile_corr_ptr = qa_ws + pl.tile_corr_off as u64;
        let ctx_f16_ptr = q_f16_ptr;
        let wv_ptr = kv_b_f16_ptr + (192 * 512 * 2) as u64;
        let is_swa_i = if l.is_swa { 1i32 } else { 0i32 };

        let mut g0 = 0usize;
        while g0 < m {
            let gm = (m - g0).min(super_m);
            let n_subs = (gm + ATTN_SUBCHUNK - 1) / ATTN_SUBCHUNK;

            let mut gate_slices = [(0u64, 0u64, 0usize); 4];
            let mut n_gate_slices = 0usize;
            if use_dsa8 {
                let m_g0 = gm.min(2 * ATTN_SUBCHUNK);
                gate_slices[n_gate_slices] = (
                    cur_f16_ptr + (g0 * cfg.hidden * 2) as u64,
                    self.d_gate.as_device_ptr(),
                    m_g0,
                );
                n_gate_slices += 1;
                let m_g1 = gm.saturating_sub(2 * ATTN_SUBCHUNK).min(3 * ATTN_SUBCHUNK);
                if m_g1 > 0 {
                    gate_slices[n_gate_slices] = (
                        cur_f16_ptr + ((g0 + 2 * ATTN_SUBCHUNK) * cfg.hidden * 2) as u64,
                        self.d_f3m.as_device_ptr(),
                        m_g1,
                    );
                    n_gate_slices += 1;
                }
                let m_g2 = gm.saturating_sub(5 * ATTN_SUBCHUNK).min(2 * ATTN_SUBCHUNK);
                if m_g2 > 0 {
                    gate_slices[n_gate_slices] = (
                        cur_f16_ptr + ((g0 + 5 * ATTN_SUBCHUNK) * cfg.hidden * 2) as u64,
                        self.d_y_pairs.as_device_ptr(),
                        m_g2,
                    );
                    n_gate_slices += 1;
                }
                let m_g3 = gm.saturating_sub(7 * ATTN_SUBCHUNK);
                if m_g3 > 0 {
                    gate_slices[n_gate_slices] = (
                        cur_f16_ptr + ((g0 + 7 * ATTN_SUBCHUNK) * cfg.hidden * 2) as u64,
                        self.d_z_out.as_device_ptr(),
                        m_g3,
                    );
                    n_gate_slices += 1;
                }
            } else {
                for s in 0..n_subs {
                    let sub0 = g0 + s * ATTN_SUBCHUNK;
                    let sub_m = (g0 + gm - sub0).min(ATTN_SUBCHUNK);
                    gate_slices[n_gate_slices] = (
                        cur_f16_ptr + (sub0 * cfg.hidden * 2) as u64,
                        gate_ptrs[s],
                        sub_m,
                    );
                    n_gate_slices += 1;
                }
            }
            self.gemm_f16_tn_f32_slices(
                cb,
                l.linear_gate.dev_ptr,
                l.linear_gate.format,
                l.linear_gate.n,
                l.linear_gate.k,
                &gate_slices[..n_gate_slices],
            )?;

            let kvb_repacked = l.kv_b_code != 0
                && l.kv_b.k == 512
                && (l.kv_b.n % 448) == 0
                && is_soa8_eligible(l.kv_b.format, l.kv_b.n, l.kv_b.k);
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
                // SAFETY: kv_b and kv_b_f16_ptr hold l.kv_b.n * l.kv_b.k elements within d_w_f16.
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
            self.dequant_weight_to_f16_at(
                l.q_b.dev_ptr,
                l.q_b.format,
                l.q_b.n,
                l.q_b.k,
                q_b_f16_ptr,
            )?;

            if hoisted_sparse_ready && !hoisted_u_counts_synced {
                let n_blks_all = (m + 31) / 32;
                self.ev_d2h_done.synchronize()?;
                // SAFETY: ev_d2h_done synchronized; h_idx_u_counts holds n_blks_all valid i32s.
                let u_src = unsafe {
                    core::slice::from_raw_parts(
                        self.h_idx_u_counts.as_ptr() as *const i32,
                        n_blks_all,
                    )
                };
                hoisted_u_counts[..n_blks_all].copy_from_slice(u_src);
                hoisted_u_counts_synced = true;
            }

            let q_sub_bytes = (ATTN_SUBCHUNK * l.nh * 576 * 2 + 255) & !255;
            let ctx_sub_bytes = (ATTN_SUBCHUNK * l.nh * 512 * 4 + 255) & !255;
            let ml_sub_bytes = (l.nh * ATTN_SUBCHUNK * 4 + 255) & !255;
            let ml_gap = pl
                .l_state_off
                .saturating_sub(pl.m_state_off)
                .min(pl.tile_corr_off.saturating_sub(pl.l_state_off));
            let can_pair_dsa_cap = use_dsa8
                && !l.is_swa
                && 2 * q_sub_bytes <= pl.k_tile_off.saturating_sub(pl.q_f16_off)
                && 2 * ctx_sub_bytes <= self.d_ctx.bytes()
                && 2 * ml_sub_bytes <= ml_gap;

            let mut s = 0usize;
            while s < n_subs {
                let sub0 = g0 + s * ATTN_SUBCHUNK;
                let sub_m = (g0 + gm - sub0).min(ATTN_SUBCHUNK);
                let p0 = p0_all + sub0 as i32;
                let use_dsa_sparse =
                    hoisted_sparse_ready && p0 + sub_m as i32 > SPARSE_PREFILL_MIN_POS;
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

                let pair_dsa = if can_pair_dsa_cap
                    && s + 1 < n_subs
                    && !use_dsa_sparse
                    && !use_fa2_q16
                    && !use_fa2_tc
                {
                    let sub0_1 = g0 + (s + 1) * ATTN_SUBCHUNK;
                    let sub_m_1 = (g0 + gm - sub0_1).min(ATTN_SUBCHUNK);
                    let p0_1 = p0_all + sub0_1 as i32;
                    let sparse_1 =
                        hoisted_sparse_ready && p0_1 + sub_m_1 as i32 > SPARSE_PREFILL_MIN_POS;
                    let q16_1 = sub_m_1 >= 8
                        && p0_1 + sub_m_1 as i32 <= 1024
                        && (kv_q8_i != 0 || fp16_i != 0);
                    let tc_1 = !q16_1
                        && p0_1 + sub_m_1 as i32 <= 512
                        && l.nh >= 16
                        && (l.nh & 15) == 0
                        && (kv_q8_i != 0 || fp16_i != 0);
                    !sparse_1 && !q16_1 && !tc_1
                } else {
                    false
                };

                if pair_dsa {
                    let sub0_1 = g0 + (s + 1) * ATTN_SUBCHUNK;
                    let sub_m_1 = (g0 + gm - sub0_1).min(ATTN_SUBCHUNK);
                    let p0_1 = p0_all + sub0_1 as i32;
                    let pair_meta: [(usize, usize, i32, u64, u64, u64, u64); 2] = [
                        (
                            sub0,
                            sub_m,
                            p0,
                            q_f16_ptr,
                            m_state_ptr,
                            l_state_ptr,
                            self.d_ctx.as_device_ptr(),
                        ),
                        (
                            sub0_1,
                            sub_m_1,
                            p0_1,
                            q_f16_ptr + q_sub_bytes as u64,
                            m_state_ptr + ml_sub_bytes as u64,
                            l_state_ptr + ml_sub_bytes as u64,
                            self.d_ctx.as_device_ptr() + ctx_sub_bytes as u64,
                        ),
                    ];
                    for &(psub0, psub_m, _pp0, pq_out, _, _, _) in &pair_meta {
                        let pos_ptr = self.d_pos.as_device_ptr() + (psub0 * 4) as u64;
                        let phys_dsa_ptr = self.d_phys_dsa.as_device_ptr() + (psub0 * 4) as u64;
                        cb.gemm_strided_batched_f16_in(
                            CUBLAS_OP_T,
                            CUBLAS_OP_N,
                            l.q_b.n,
                            psub_m,
                            l.q_b.k,
                            1.0,
                            q_b_f16_ptr,
                            l.q_b.k,
                            0,
                            qr_f16_ptr + (psub0 * cfg.q_lora * 2) as u64,
                            l.q_b.k,
                            0,
                            0.0,
                            qb_f16_ptr,
                            CUDA_R_16F,
                            l.q_b.n,
                            0,
                            1,
                            &self.stream,
                        )?;
                        {
                            let (mut pkva, mut pnw, mut pc, mut psl, mut ppos) = (
                                self.d_kv_a.as_device_ptr() + (psub0 * 576 * 4) as u64,
                                l.kv_a_norm_ptr,
                                l.kv_cache_ptr,
                                phys_dsa_ptr,
                                pos_ptr,
                            );
                            let (mut m_i, mut th, mut eps) = (psub_m as i32, l.theta, cfg.rms_eps);
                            // SAFETY: kv_a slice and DSA KV cache slots stay within pre-allocated buffers.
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
                                f.launch(
                                    (psub_m as u32, 1, 1),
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
                            psub_m,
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
                            let (mut pqa, mut pqb, mut ppos, mut pqhm) =
                                (self.d_qa.as_device_ptr(), qb_f16_ptr, pos_ptr, pq_out);
                            let (mut m_i, mut nh_i, mut th, mut fr) =
                                (psub_m as i32, l.nh as i32, l.theta, fp16_i);
                            // SAFETY: d_qa, qb_f16_ptr, pos_ptr, and disjoint pq_out cover psub_m x l.nh queries.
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
                                self.kernels.k_mla_pack_q_rope_from_f16.launch(
                                    (l.nh as u32, psub_m as u32, 1),
                                    (256, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut a,
                                )?;
                            }
                        }
                    }

                    for &(_, psub_m, _, _, pm_s, pl_s, pctx_s) in &pair_meta {
                        let (mut ps, mut pm, mut plst, mut pctx) =
                            (l.sinks_ptr, pm_s, pl_s, pctx_s);
                        let (mut nh_i, mut m_i) = (l.nh as i32, psub_m as i32);
                        // SAFETY: sinks and disjoint m/l/ctx halves cover l.nh x psub_m elements.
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
                                (l.nh as u32, psub_m as u32, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut a,
                            )?;
                        }
                    }

                    let pos_max_1 = p0_1 + sub_m_1 as i32 - 1;
                    let mut tile_start = 0i32;
                    while tile_start <= pos_max_1 {
                        let k_len = ((pos_max_1 - tile_start + 1) as usize).min(PREFILL_K_BLK);
                        {
                            let (mut pc, mut pkt, mut pbt, mut pstg) = (
                                l.kv_cache_ptr,
                                k_tile_ptr,
                                self.d_block_tables.as_device_ptr(),
                                0u64,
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
                                i32::MAX,
                                swa_ring,
                                max_blocks as i32,
                                KV_BLOCK_SIZE as i32,
                                0i32,
                                cfg.window as i32,
                                kv_q8_i,
                                tile_start,
                                k_len as i32,
                            );
                            // SAFETY: k_len <= PREFILL_K_BLK stays within k_tile_ptr and reserved DSA KV slots.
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

                        for &(_, psub_m, pp0, pq_s, pm_s, pl_s, pctx_s) in &pair_meta {
                            let p_pos_max = pp0 + psub_m as i32 - 1;
                            if tile_start > p_pos_max {
                                continue;
                            }
                            let k_len_s = ((p_pos_max - tile_start + 1) as usize).min(k_len);
                            let max_hc_tile = (pl.s_tile_cap_elems / (psub_m * k_len_s).max(1))
                                .min(pl.hc)
                                .max(1);
                            let mut h0 = 0usize;
                            while h0 < l.nh {
                                let hc = max_hc_tile.min(l.nh - h0);
                                cb.gemm_strided_batched_f16_in(
                                    CUBLAS_OP_T,
                                    CUBLAS_OP_N,
                                    k_len_s,
                                    hc * psub_m,
                                    576,
                                    0.0625,
                                    k_tile_ptr,
                                    576,
                                    0,
                                    pq_s + (h0 * psub_m * 576 * 2) as u64,
                                    576,
                                    0,
                                    0.0,
                                    s_tile_ptr,
                                    CUDA_R_32F,
                                    k_len_s,
                                    0,
                                    1,
                                    &self.stream,
                                )?;
                                {
                                    let (mut pst, mut ppt, mut pm, mut plst, mut ptc) = (
                                        s_tile_ptr,
                                        p_tile_ptr,
                                        pm_s,
                                        pl_s,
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
                                        psub_m as i32,
                                        k_len_s as i32,
                                        tile_start,
                                        pp0,
                                        0i32,
                                        cfg.window as i32,
                                    );
                                    // SAFETY: tile softmax pointers cover hc x psub_m x k_len_s within PrefillAttnLayout.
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
                                            (hc as u32, psub_m as u32, 1),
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
                                    hc * psub_m,
                                    k_len_s,
                                    1.0,
                                    k_tile_ptr,
                                    576,
                                    0,
                                    p_tile_ptr,
                                    k_len_s,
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
                                        (pctx_s, ctx_tile_ptr, tile_corr_ptr);
                                    let (mut h0_i, mut hc_i, mut nh_i, mut m_i) =
                                        (h0 as i32, hc as i32, l.nh as i32, psub_m as i32);
                                    // SAFETY: disjoint pctx_s, ctx_tile_ptr, and tile_corr_ptr cover hc x psub_m x 512 elements.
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
                                            (hc as u32, psub_m as u32, 1),
                                            (256, 1, 1),
                                            0,
                                            &self.stream,
                                            &mut a,
                                        )?;
                                    }
                                }
                                h0 += hc;
                            }
                        }
                        tile_start += PREFILL_K_BLK as i32;
                    }

                    for (k_idx, &(_, psub_m, _, pq_s, _, pl_s, pctx_s)) in
                        pair_meta.iter().enumerate()
                    {
                        {
                            let (mut pctx, mut plst, mut pcf) = (pctx_s, pl_s, pq_s);
                            let (mut nh_i, mut m_i, mut fr) = (l.nh as i32, psub_m as i32, fp16_i);
                            // SAFETY: disjoint pctx_s, pl_s, and pq_s cover l.nh x psub_m x 512 elements.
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
                                    (l.nh as u32, psub_m as u32, 1),
                                    (256, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut a,
                                )?;
                            }
                        }
                        cb.gemm_strided_batched_f16_in(
                            CUBLAS_OP_T,
                            CUBLAS_OP_N,
                            256,
                            psub_m,
                            512,
                            1.0,
                            wv_ptr,
                            512,
                            (448 * 512) as i64,
                            pq_s,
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
                        let s_cur = s + k_idx;
                        let (mut po, mut pg, mut pd) = (
                            self.d_q_b.as_device_ptr(),
                            gate_ptrs[s_cur],
                            o_f16_ptrs[s_cur],
                        );
                        let n4 = (psub_m * l.nh * 256) >> 2;
                        let (mut n4_i, mut fr) = (n4 as i32, fp16_i);
                        // SAFETY: d_q_b, gate_ptrs[s_cur], and disjoint o_f16_ptrs[s_cur] hold psub_m * l.nh * 256 elements.
                        unsafe {
                            let mut a: [*mut c_void; 5] = [
                                &mut po as *mut _ as *mut c_void,
                                &mut pg as *mut _ as *mut c_void,
                                &mut pd as *mut _ as *mut c_void,
                                &mut n4_i as *mut _ as *mut c_void,
                                &mut fr as *mut _ as *mut c_void,
                            ];
                            self.kernels.k_mul_sigmoid_gate_f16.launch(
                                (((n4 + 255) / 256) as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut a,
                            )?;
                        }
                    }
                    s += 2;
                    continue;
                }

                let pos_ptr = self.d_pos.as_device_ptr() + (sub0 * 4) as u64;
                let phys_dsa_ptr = self.d_phys_dsa.as_device_ptr() + (sub0 * 4) as u64;
                let phys_swa_ptr = self.d_phys_swa.as_device_ptr() + (sub0 * 4) as u64;
                let stage_swa = l.is_swa && (p0 + sub_m as i32 > cfg.window as i32);

                cb.gemm_strided_batched_f16_in(
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    l.q_b.n,
                    sub_m,
                    l.q_b.k,
                    1.0,
                    q_b_f16_ptr,
                    l.q_b.k,
                    0,
                    qr_f16_ptr + (sub0 * cfg.q_lora * 2) as u64,
                    l.q_b.k,
                    0,
                    0.0,
                    qb_f16_ptr,
                    CUDA_R_16F,
                    l.q_b.n,
                    0,
                    1,
                    &self.stream,
                )?;

                {
                    let (mut pkva, mut pnw, mut pc, mut psl, mut ppos) = (
                        self.d_kv_a.as_device_ptr() + (sub0 * 576 * 4) as u64,
                        l.kv_a_norm_ptr,
                        if stage_swa {
                            self.d_swa_stage.as_device_ptr()
                        } else {
                            l.kv_cache_ptr
                        },
                        if stage_swa {
                            self.d_swa_stage_slots.as_device_ptr()
                        } else if l.is_swa {
                            phys_swa_ptr
                        } else {
                            phys_dsa_ptr
                        },
                        pos_ptr,
                    );
                    let (mut m_i, mut th, mut eps) = (sub_m as i32, l.theta, cfg.rms_eps);
                    // SAFETY: kv_a slice and KV cache/stage slots stay within pre-allocated buffers.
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
                        f.launch((sub_m as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)?;
                    }
                }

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
                        qb_f16_ptr,
                        pos_ptr,
                        q_f16_ptr,
                    );
                    let (mut m_i, mut nh_i, mut th, mut fr) =
                        (sub_m as i32, l.nh as i32, l.theta, fp16_i);
                    // SAFETY: d_qa, qb_f16_ptr, pos_ptr, and q_f16_ptr cover sub_m x l.nh queries.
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
                        self.kernels.k_mla_pack_q_rope_from_f16.launch(
                            (l.nh as u32, sub_m as u32, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut a,
                        )?;
                    }
                }

                let sub_ctx_f16_ptr = if use_fa2_q16 || use_fa2_tc {
                    self.d_ctx.as_device_ptr()
                } else {
                    ctx_f16_ptr
                };
                let stage_opt_ptr = if stage_swa {
                    self.d_swa_stage.as_device_ptr()
                } else {
                    0u64
                };
                let stage_p0_i = if stage_swa { p0 } else { i32::MAX };
                if use_dsa_sparse {
                    let b0 = sub0 / 32;
                    let n_blks = (sub_m + 31) / 32;
                    self.launch_dsa_sparse_prefill_blocks(
                        cb,
                        &l,
                        q_f16_ptr,
                        k_tile_ptr,
                        s_tile_ptr,
                        p_tile_ptr,
                        ctx_tile_ptr,
                        m_state_ptr,
                        l_state_ptr,
                        tile_corr_ptr,
                        self.d_ctx.as_device_ptr(),
                        ctx_f16_ptr,
                        self.d_z_in.as_device_ptr(),
                        b0,
                        &hoisted_u_counts[b0..b0 + n_blks],
                        p0,
                        sub_m,
                        kv_q8_i,
                        fp16_i,
                    )?;
                } else if use_fa2_q16 || use_fa2_tc {
                    if use_fa2_q16 {
                        self.launch_mla_prefill_fa2_tc_q16(
                            q_f16_ptr,
                            l.kv_cache_ptr,
                            stage_opt_ptr,
                            l.sinks_ptr,
                            sub_ctx_f16_ptr,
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
                            sub_ctx_f16_ptr,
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
                    sub_ctx_f16_ptr,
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

                if use_dsa8 || (s & 1) == 1 {
                    let (mut po, mut pg, mut pd) =
                        (self.d_q_b.as_device_ptr(), gate_ptrs[s], o_f16_ptrs[s]);
                    let n4 = (sub_m * l.nh * 256) >> 2;
                    let (mut n4_i, mut fr) = (n4 as i32, fp16_i);
                    // SAFETY: d_q_b, gate_ptrs[s], and disjoint o_f16_ptrs[s] hold sub_m * l.nh * 256 elements.
                    unsafe {
                        let mut a: [*mut c_void; 5] = [
                            &mut po as *mut _ as *mut c_void,
                            &mut pg as *mut _ as *mut c_void,
                            &mut pd as *mut _ as *mut c_void,
                            &mut n4_i as *mut _ as *mut c_void,
                            &mut fr as *mut _ as *mut c_void,
                        ];
                        self.kernels.k_mul_sigmoid_gate_f16.launch(
                            (((n4 + 255) / 256) as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut a,
                        )?;
                    }
                } else {
                    {
                        let (mut po, mut pg) = (self.d_q_b.as_device_ptr(), gate_ptrs[s]);
                        let (mut n_el, mut fr) = ((sub_m * l.nh * 256) as i32, fp16_i);
                        // SAFETY: d_q_b and gate_ptrs[s] hold sub_m * l.nh * 256 elements within allocated buffers.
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
                    self.f32_to_f16_range(
                        self.d_q_b.as_device_ptr(),
                        o_f16_ptrs[s],
                        sub_m * l.nh * 256,
                    )?;
                }
                s += 1;
            }

            let mut o_slices = [(0u64, 0u64, 0usize); 2];
            let mut n_o_slices = 0usize;
            if use_dsa8 {
                let m_o0 = gm.min(6 * ATTN_SUBCHUNK);
                o_slices[n_o_slices] = (
                    self.d_cur.as_device_ptr(),
                    self.d_f3m.as_device_ptr(),
                    m_o0,
                );
                n_o_slices += 1;
                let m_o1 = gm.saturating_sub(6 * ATTN_SUBCHUNK);
                if m_o1 > 0 {
                    o_slices[n_o_slices] = (
                        self.d_gate.as_device_ptr(),
                        self.d_f3m.as_device_ptr()
                            + (6 * ATTN_SUBCHUNK * cfg.hidden * 4) as u64,
                        m_o1,
                    );
                    n_o_slices += 1;
                }
            } else {
                let m01 = gm.min(2 * ATTN_SUBCHUNK);
                o_slices[n_o_slices] = (
                    self.d_gate.as_device_ptr(),
                    self.d_f3m.as_device_ptr(),
                    m01,
                );
                n_o_slices += 1;
                let m23 = gm.saturating_sub(2 * ATTN_SUBCHUNK);
                if m23 > 0 {
                    o_slices[n_o_slices] = (
                        self.d_y_pairs.as_device_ptr(),
                        self.d_f3m.as_device_ptr()
                            + (2 * ATTN_SUBCHUNK * cfg.hidden * 4) as u64,
                        m23,
                    );
                    n_o_slices += 1;
                }
            }
            self.gemm_f16_tn_f32_slices(
                cb,
                l.o_proj.dev_ptr,
                l.o_proj.format,
                l.o_proj.n,
                l.o_proj.k,
                &o_slices[..n_o_slices],
            )?;
            self.launch_hc_post_slice(
                self.d_f3m.as_device_ptr(),
                0,
                l.post_proj_norm_ptr,
                g0,
                gm,
            )?;

            g0 += gm;
        }

        if il == 0 {
            self.launch_hc_pre_slice(&l.mlp_hc, self.d_x.as_device_ptr(), 8, 0, m)?;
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
            let mut sub0 = 0usize;
            while sub0 < m {
                let sub_m = (m - sub0).min(ATTN_SUBCHUNK);
                let x_cur = self.d_cur.as_device_ptr() + (sub0 * cfg.hidden * 4) as u64;
                let prep_mlp = self.prepare_linear_input(x_cur, sub_m, g_t.k, hi)?;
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
                self.launch_hc_post_slice(
                    self.f2_ptr(),
                    0,
                    l.dense_post_norm_ptr,
                    sub0,
                    sub_m,
                )?;
                sub0 += sub_m;
            }
        } else {
            if (cfg.hidden & 3) == 0 {
                self.launch_hc_pre_f16(&l.mlp_hc, self.d_x.as_device_ptr(), 8, cur_f16_ptr, m)?;
            } else {
                self.launch_hc_pre_slice(&l.mlp_hc, self.d_x.as_device_ptr(), 8, 0, m)?;
                self.f32_to_f16_range(self.d_cur.as_device_ptr(), cur_f16_ptr, m * cfg.hidden)?;
            }
            let rg_t = l
                .router_gate
                .as_ref()
                .ok_or_else(|| format!("missing router_gate on layer {il}"))?;
            let rd_t = l
                .routed_down
                .as_ref()
                .ok_or_else(|| format!("missing routed_down on layer {il}"))?;
            self.dequant_weight_to_f16(rg_t.dev_ptr, rg_t.format, rg_t.n, rg_t.k)?;
            cb.gemm_f16_tn_f32(
                self.d_w_f16.as_device_ptr(),
                cur_f16_ptr,
                self.mlp_g_ptr(),
                m,
                rg_t.n,
                rg_t.k,
                &self.stream,
            )?;
            self.dequant_weight_to_f16(rd_t.dev_ptr, rd_t.format, rd_t.n, rd_t.k)?;
            cb.gemm_f16_tn_f32(
                self.d_w_f16.as_device_ptr(),
                cur_f16_ptr,
                self.d_z_in.as_device_ptr(),
                m,
                rd_t.n,
                rd_t.k,
                &self.stream,
            )?;
            {
                let (mut plg, mut pb, mut pidx, mut pw) = (
                    self.mlp_g_ptr(),
                    l.router_bias_ptr,
                    self.d_eids.as_device_ptr(),
                    self.d_ew.as_device_ptr(),
                );
                let (mut e_i, mut k_i, mut sc, mut m_i) =
                    (HY4_E as i32, HY4_TOPK as i32, cfg.routed_scale, m as i32);
                // SAFETY: d_mlp_g, router_bias, d_eids, and d_ew cover m tokens within allocated buffers.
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
                        let (grid_x, block_x) = if m == 1 {
                            (1u32, 32u32)
                        } else {
                            (m.div_ceil(4) as u32, 128u32)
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
                            (m as u32, 1, 1),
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

    pub(in crate::gpu_runtime) fn launch_layer_part_b_shared_hoisted(
        &self,
        il: usize,
        m: usize,
    ) -> Result<(), String> {
        let cb = self
            .cublas
            .as_ref()
            .ok_or_else(|| "cublas required for hoisted shared MLP".to_string())?;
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
        let cur_f16_ptr = self.d_z_cpu.as_device_ptr();
        self.dequant_weight_to_f16(sg.dev_ptr, sg.format, sg.n, sg.k)?;
        cb.gemm_f16_tn_f32(
            self.d_w_f16.as_device_ptr(),
            cur_f16_ptr,
            self.mlp_g_ptr(),
            m,
            sg.n,
            sg.k,
            &self.stream,
        )?;
        self.dequant_weight_to_f16(su.dev_ptr, su.format, su.n, su.k)?;
        cb.gemm_f16_tn_f32(
            self.d_w_f16.as_device_ptr(),
            cur_f16_ptr,
            self.mlp_u_ptr(),
            m,
            su.n,
            su.k,
            &self.stream,
        )?;
        {
            let n4 = (m * HY4_D) >> 2;
            let mut n4_i = n4 as i32;
            let (mut pg, mut pu, mut ph) =
                (self.mlp_g_ptr(), self.mlp_u_ptr(), self.d_x_f16.as_device_ptr());
            // SAFETY: d_mlp_g, d_mlp_u, and d_x_f16 hold at least m * HY4_D elements.
            unsafe {
                let mut a: [*mut c_void; 4] = [
                    &mut pg as *mut _ as *mut c_void,
                    &mut pu as *mut _ as *mut c_void,
                    &mut ph as *mut _ as *mut c_void,
                    &mut n4_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_swiglu_unclamped_f16.launch(
                    (((n4 + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }
        self.dequant_weight_to_f16(sd.dev_ptr, sd.format, sd.n, sd.k)?;
        cb.gemm_f16_tn_f32(
            self.d_w_f16.as_device_ptr(),
            self.d_x_f16.as_device_ptr(),
            self.d_f3m.as_device_ptr(),
            m,
            sd.n,
            sd.k,
            &self.stream,
        )
    }

    pub(in crate::gpu_runtime) fn launch_layer_part_c_hoisted(
        &self,
        il: usize,
        m: usize,
    ) -> Result<(), String> {
        let cb = self
            .cublas
            .as_ref()
            .ok_or_else(|| "cublas required for hoisted routed_up".to_string())?;
        let l_routed_up = self.layers[il]
            .routed_up
            .ok_or_else(|| format!("missing routed_up on layer {il}"))?;
        let l_comb_norm = self.layers[il].combine_norm_ptr;
        self.f32_to_f16_range(
            self.d_z_out.as_device_ptr(),
            self.d_x_f16.as_device_ptr(),
            m * HY4_D,
        )?;
        self.dequant_weight_to_f16(
            l_routed_up.dev_ptr,
            l_routed_up.format,
            l_routed_up.n,
            l_routed_up.k,
        )?;
        cb.gemm_f16_tn_f32(
            self.d_w_f16.as_device_ptr(),
            self.d_x_f16.as_device_ptr(),
            self.d_cur.as_device_ptr(),
            m,
            l_routed_up.n,
            l_routed_up.k,
            &self.stream,
        )?;
        self.launch_hc_post_slice(
            self.d_cur.as_device_ptr(),
            self.d_f3m.as_device_ptr(),
            l_comb_norm,
            0,
            m,
        )
    }

    pub(in crate::gpu_runtime) fn launch_head_full(
        &self,
        x_dptr: u64,
        n_rows: usize,
        hi: bool,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        if n_rows <= 8
            && cfg.hidden == 3072
            && self.head.lm_head.format != WeightFormat::F32
            && self.head.lm_head.k == 3072
            && n_rows * 3072 * 2 <= self.d_q12.bytes()
        {
            let cur_out_opt = if self.dfly.is_some() {
                self.d_cur.as_device_ptr()
            } else {
                0u64
            };
            self.launch_hc_pre_q8_slice(
                &self.head.hc_head,
                x_dptr,
                4,
                0,
                n_rows,
                cur_out_opt,
                hi,
            )?;
            return self.launch_gemv_q8_prepared(
                self.head.lm_head.dev_ptr,
                self.head.lm_head.format,
                self.head.lm_head.n,
                self.head.lm_head.k,
                self.logits_ptr(),
                n_rows,
                hi,
            );
        }
        self.launch_hc_pre_t(&self.head.hc_head, x_dptr, 4, n_rows)?;
        self.trunk_linear_t(
            &self.head.lm_head,
            self.d_cur.as_device_ptr(),
            self.logits_ptr(),
            n_rows,
            hi,
        )
    }

    pub fn forward_sequence_parity(
        &mut self,
        tokens: &[i32],
        seq_state: &mut SeqKvState,
        tok_history: &mut Vec<i32>,
    ) -> Result<Vec<f32>, String> {
        let mut last_logits = Vec::new();
        let mut off = 0usize;
        while off < tokens.len() {
            let p0 = tok_history.len();
            let chunk = (tokens.len() - off).min(self.prefill_chunk).max(1);
            let tok_slice = &tokens[off..off + chunk];
            let slots = self.kv_pool.reserve_positions(seq_state, chunk)?;
            let mut positions = Vec::with_capacity(chunk);
            let mut histories_owned = Vec::with_capacity(chunk);
            for i in 0..chunk {
                tok_history.push(tok_slice[i]);
                positions.push((p0 + i) as i32);
                histories_owned.push(tok_history.clone());
            }
            let hist_refs: Vec<&[i32]> = histories_owned.iter().map(|v| v.as_slice()).collect();
            let seq_refs = vec![&*seq_state; chunk];
            let emit_last = [chunk - 1];
            let logit_rows: &[usize] = if off + chunk == tokens.len() {
                &emit_last
            } else {
                &[]
            };
            let step = BatchTokenStep {
                tokens: tok_slice,
                positions: &positions,
                tok_histories: &hist_refs,
                seq_states: &seq_refs,
                phys_slots: &slots,
                logit_rows,
            };
            last_logits = self.step_batch(&step)?;
            off += chunk;
        }
        Ok(last_logits)
    }
}
