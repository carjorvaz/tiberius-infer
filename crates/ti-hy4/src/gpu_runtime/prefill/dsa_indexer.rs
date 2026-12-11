use std::ffi::c_void;
use ti_cuda::{CublasHandle, CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_32F};
use ti_kv::KV_BLOCK_SIZE;
use crate::dfly2::{DFLY_NUM_LAYERS, DFLY_TARGET_KV_LAYERS};
use super::super::{Hy4GpuRuntime, IdxLayerHandles, LayerDevHandles, ATTN_SUBCHUNK, PREFILL_K_BLK, SPARSE_PREFILL_MIN_POS};

impl Hy4GpuRuntime {
    #[allow(clippy::too_many_arguments)]
    fn launch_idx_kvg_pool_write(
        &self,
        idx: &IdxLayerHandles,
        ik_f_dptr: u64,
        phys_dsa_dptr: u64,
        g_tok0: usize,
        n_grp: usize,
        p0: i32,
        theta: f32,
        eps: f32,
    ) -> Result<(), String> {
        let (mut pik, mut ptknw, mut pkv, mut pkg, mut pape, mut pknw, mut pphys, mut pkpool) = (
            ik_f_dptr,
            idx.tknw_ptr,
            idx.kv_proj_ptr,
            idx.kg_proj_ptr,
            idx.ape_ptr,
            idx.knw_ptr,
            phys_dsa_dptr,
            idx.kpool_ptr,
        );
        let (mut gt0_i, mut ngrp_i, mut p0_i, mut th_f, mut eps_f) =
            (g_tok0 as i32, n_grp as i32, p0, theta, eps);
        // SAFETY: indexer token keys, Q8_ROW weights, phys_dsa, and paged kpool cover n_grp aligned groups.
        unsafe {
            let mut a: [*mut c_void; 13] = [
                &mut pik as *mut _ as *mut c_void,
                &mut ptknw as *mut _ as *mut c_void,
                &mut pkv as *mut _ as *mut c_void,
                &mut pkg as *mut _ as *mut c_void,
                &mut pape as *mut _ as *mut c_void,
                &mut pknw as *mut _ as *mut c_void,
                &mut pphys as *mut _ as *mut c_void,
                &mut pkpool as *mut _ as *mut c_void,
                &mut gt0_i as *mut _ as *mut c_void,
                &mut ngrp_i as *mut _ as *mut c_void,
                &mut p0_i as *mut _ as *mut c_void,
                &mut th_f as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
            ];
            let k = if self.idx_kpool_q8 {
                &self.kernels.k_idx_kvg_pool_write_q8
            } else {
                &self.kernels.k_idx_kvg_pool_write
            };
            k.launch(
                (n_grp as u32, 1, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_idx_ivg_write(
        &self,
        idx: &IdxLayerHandles,
        ik_f_dptr: u64,
        pos_dptr: u64,
        swa_rings_dptr: u64,
        m: usize,
        eps: f32,
    ) -> Result<(), String> {
        let (mut pik, mut ptknw, mut pkv, mut pkg, mut ppos, mut pring, mut ptail) = (
            ik_f_dptr,
            idx.tknw_ptr,
            idx.kv_proj_ptr,
            idx.kg_proj_ptr,
            pos_dptr,
            swa_rings_dptr,
            idx.ivg_tail_ptr,
        );
        let (mut m_i, mut eps_f) = (m as i32, eps);
        // SAFETY: indexer token keys, Q8_ROW weights, positions, rings, and 16-slot ivg_tail stay within device buffers.
        unsafe {
            let mut a: [*mut c_void; 9] = [
                &mut pik as *mut _ as *mut c_void,
                &mut ptknw as *mut _ as *mut c_void,
                &mut pkv as *mut _ as *mut c_void,
                &mut pkg as *mut _ as *mut c_void,
                &mut ppos as *mut _ as *mut c_void,
                &mut pring as *mut _ as *mut c_void,
                &mut ptail as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
            ];
            self.kernels.k_idx_ivg_write.launch(
                (m as u32, 1, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_idx_pool_from_tail(
        &self,
        idx: &IdxLayerHandles,
        pos_dptr: u64,
        swa_rings_dptr: u64,
        phys_dsa_dptr: u64,
        m: usize,
        theta: f32,
        eps: f32,
    ) -> Result<(), String> {
        let (mut ptail, mut pape, mut pknw, mut ppos, mut pring, mut pphys, mut pkpool) = (
            idx.ivg_tail_ptr,
            idx.ape_ptr,
            idx.knw_ptr,
            pos_dptr,
            swa_rings_dptr,
            phys_dsa_dptr,
            idx.kpool_ptr,
        );
        let (mut m_i, mut th_f, mut eps_f) = (m as i32, theta, eps);
        // SAFETY: 16-slot ivg_tail, ape, key_norm, positions, rings, phys_dsa, and paged kpool stay within allocated memory.
        unsafe {
            let mut a: [*mut c_void; 10] = [
                &mut ptail as *mut _ as *mut c_void,
                &mut pape as *mut _ as *mut c_void,
                &mut pknw as *mut _ as *mut c_void,
                &mut ppos as *mut _ as *mut c_void,
                &mut pring as *mut _ as *mut c_void,
                &mut pphys as *mut _ as *mut c_void,
                &mut pkpool as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut th_f as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
            ];
            let k = if self.idx_kpool_q8 {
                &self.kernels.k_idx_pool_from_tail_q8
            } else {
                &self.kernels.k_idx_pool_from_tail
            };
            k.launch(
                (m as u32, 1, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_idx_kpool_contig(
        &self,
        idx: &IdxLayerHandles,
        ik_f_dptr: u64,
        sub0: usize,
        m: usize,
        p0: i32,
        theta: f32,
        eps: f32,
    ) -> Result<(), String> {
        let pos_base = self.d_pos.as_device_ptr() + (sub0 * 4) as u64;
        let ring_base = self.d_swa_rings.as_device_ptr() + (sub0 * 4) as u64;
        let phys_base = self.d_phys_dsa.as_device_ptr() + (sub0 * 4) as u64;
        let prefix_n = if (p0 & 3) == 0 {
            0usize
        } else {
            ((4 - (p0 & 3)) as usize).min(m)
        };
        if prefix_n > 0 {
            self.launch_idx_ivg_write(idx, ik_f_dptr, pos_base, ring_base, prefix_n, eps)?;
            self.launch_idx_pool_from_tail(
                idx,
                pos_base,
                ring_base,
                phys_base,
                prefix_n,
                theta,
                eps,
            )?;
        }
        let rem = m - prefix_n;
        let n_grp = rem / 4;
        if n_grp > 0 {
            self.launch_idx_kvg_pool_write(
                idx,
                ik_f_dptr,
                phys_base,
                prefix_n,
                n_grp,
                p0,
                theta,
                eps,
            )?;
        }
        let suf_n = rem & 3;
        if suf_n > 0 {
            let suf_off = prefix_n + n_grp * 4;
            self.launch_idx_ivg_write(
                idx,
                ik_f_dptr + (suf_off * 128 * 4) as u64,
                pos_base + (suf_off * 4) as u64,
                ring_base + (suf_off * 4) as u64,
                suf_n,
                eps,
            )?;
        }
        Ok(())
    }

    pub(super) fn launch_idx_q_rope_f16(
        &self,
        iq_f32_dptr: u64,
        iq_f16_dptr: u64,
        pos_dptr: u64,
        n_ih: usize,
        m: usize,
        theta: f32,
    ) -> Result<(), String> {
        let (mut pq32, mut pq16, mut ppos) = (iq_f32_dptr, iq_f16_dptr, pos_dptr);
        let (mut nih_i, mut m_i, mut th_f) = (n_ih as i32, m as i32, theta);
        // SAFETY: iq_f32, iq_f16, and pos_arr cover m x n_ih x 128 indexer queries.
        unsafe {
            let mut a: [*mut c_void; 6] = [
                &mut pq32 as *mut _ as *mut c_void,
                &mut pq16 as *mut _ as *mut c_void,
                &mut ppos as *mut _ as *mut c_void,
                &mut nih_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut th_f as *mut _ as *mut c_void,
            ];
            self.kernels.k_idx_q_rope_f16.launch(
                (n_ih as u32, m as u32, 1),
                (64, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_idx_score_and_topk(
        &self,
        idx: &IdxLayerHandles,
        iq_f16_dptr: u64,
        hw_f32_dptr: u64,
        bt_dptr: u64,
        pos_dptr: u64,
        scores_dptr: u64,
        top_g_dptr: u64,
        max_blocks: usize,
        bt_stride: usize,
        scores_max_g: usize,
        m: usize,
        grid_y: usize,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let n_top = cfg.index_topk / cfg.kpool - 1;
        let (mut piq, mut phw, mut pkpool, mut pbt, mut ppos, mut psc, mut ptop) = (
            iq_f16_dptr,
            hw_f32_dptr,
            idx.kpool_ptr,
            bt_dptr,
            pos_dptr,
            scores_dptr,
            top_g_dptr,
        );
        let (
            mut mb_i,
            mut bts_i,
            mut bs_i,
            mut mg_i,
            mut itk_i,
            mut kp_i,
            mut m_i,
            mut ntop_i,
        ) = (
            max_blocks as i32,
            bt_stride as i32,
            KV_BLOCK_SIZE as i32,
            scores_max_g as i32,
            cfg.index_topk as i32,
            cfg.kpool as i32,
            m as i32,
            n_top as i32,
        );
        // SAFETY: indexer query/head-weight/kpool/block-table/scores/top_g buffers cover m queries and scores_max_g groups.
        unsafe {
            let mut a_sc: [*mut c_void; 13] = [
                &mut piq as *mut _ as *mut c_void,
                &mut phw as *mut _ as *mut c_void,
                &mut pkpool as *mut _ as *mut c_void,
                &mut pbt as *mut _ as *mut c_void,
                &mut ppos as *mut _ as *mut c_void,
                &mut psc as *mut _ as *mut c_void,
                &mut mb_i as *mut _ as *mut c_void,
                &mut bts_i as *mut _ as *mut c_void,
                &mut bs_i as *mut _ as *mut c_void,
                &mut mg_i as *mut _ as *mut c_void,
                &mut itk_i as *mut _ as *mut c_void,
                &mut kp_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
            ];
            let q_tile = if bt_stride == 0 && m >= 8 {
                if self.idx_kpool_q8 { 16usize } else { 8usize }
            } else {
                1usize
            };
            let grid_x = (m + q_tile - 1) / q_tile;
            let score_k = if self.idx_kpool_q8 {
                &self.kernels.k_idx_score_tc_q8
            } else {
                &self.kernels.k_idx_score_tc
            };
            score_k.launch(
                (grid_x as u32, grid_y as u32, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut a_sc,
            )?;
            let max_parts_cap = if m > 0 && n_top > 0 {
                (self.d_idx_topk_part_scores.bytes() / (m * n_top * 4))
                    .min(self.d_idx_topk_part_idx.bytes() / (m * n_top * 4))
                    .min(32)
            } else {
                0
            };
            let n_parts = if scores_max_g > 16_384 && max_parts_cap >= 2 {
                ((scores_max_g + 2047) / 2048)
                    .clamp(2, 32)
                    .min(max_parts_cap)
            } else {
                1usize
            };
            if n_parts >= 2 {
                let (mut pps, mut ppi) = (
                    self.d_idx_topk_part_scores.as_device_ptr(),
                    self.d_idx_topk_part_idx.as_device_ptr(),
                );
                let mut np_i = n_parts as i32;
                let mut a_p: [*mut c_void; 10] = [
                    &mut psc as *mut _ as *mut c_void,
                    &mut ppos as *mut _ as *mut c_void,
                    &mut pps as *mut _ as *mut c_void,
                    &mut ppi as *mut _ as *mut c_void,
                    &mut mg_i as *mut _ as *mut c_void,
                    &mut ntop_i as *mut _ as *mut c_void,
                    &mut itk_i as *mut _ as *mut c_void,
                    &mut kp_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut np_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_idx_topk511_part.launch(
                    (n_parts as u32, m as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a_p,
                )?;
                let mut a_m: [*mut c_void; 9] = [
                    &mut pps as *mut _ as *mut c_void,
                    &mut ppi as *mut _ as *mut c_void,
                    &mut ppos as *mut _ as *mut c_void,
                    &mut ptop as *mut _ as *mut c_void,
                    &mut ntop_i as *mut _ as *mut c_void,
                    &mut itk_i as *mut _ as *mut c_void,
                    &mut kp_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut np_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_idx_topk511_merge.launch(
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a_m,
                )
            } else {
                let mut a_tk: [*mut c_void; 8] = [
                    &mut psc as *mut _ as *mut c_void,
                    &mut ppos as *mut _ as *mut c_void,
                    &mut ptop as *mut _ as *mut c_void,
                    &mut mg_i as *mut _ as *mut c_void,
                    &mut ntop_i as *mut _ as *mut c_void,
                    &mut itk_i as *mut _ as *mut c_void,
                    &mut kp_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_idx_topk511.launch(
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a_tk,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_dsa_indexer_hoisted_prefill(
        &mut self,
        il: usize,
        cur_f16_ptr: u64,
        qr_f16_ptr: u64,
        m: usize,
        max_blocks: usize,
        p0_all: i32,
        swa_ring: i32,
    ) -> Result<bool, String> {
        let cfg = self.cfg().clone();
        let l = self.layers[il];
        let Some(idx) = l.idx else {
            return Ok(false);
        };
        let ik_f_ptr = self.d_qa.as_device_ptr();
        self.dequant_weight_to_f16(
            idx.tk_proj.dev_ptr,
            idx.tk_proj.format,
            idx.tk_proj.n,
            idx.tk_proj.k,
        )?;
        if let Some(ref cb) = self.cublas {
            cb.gemm_f16_tn_f32(
                self.d_w_f16.as_device_ptr(),
                cur_f16_ptr,
                ik_f_ptr,
                m,
                idx.tk_proj.n,
                idx.tk_proj.k,
                &self.stream,
            )?;
        }
        self.write_idx_kpool_contig(&idx, ik_f_ptr, 0, m, p0_all, l.theta, cfg.rms_eps)?;

        if p0_all + m as i32 <= SPARSE_PREFILL_MIN_POS {
            return Ok(false);
        }
        let hw_f32_ptr = self.d_cur.as_device_ptr();
        self.dequant_weight_to_f16(
            idx.hw_proj.dev_ptr,
            idx.hw_proj.format,
            idx.hw_proj.n,
            idx.hw_proj.k,
        )?;
        if let Some(ref cb) = self.cublas {
            cb.gemm_f16_tn_f32(
                self.d_w_f16.as_device_ptr(),
                cur_f16_ptr,
                hw_f32_ptr,
                m,
                idx.hw_proj.n,
                idx.hw_proj.k,
                &self.stream,
            )?;
        }

        self.dequant_weight_to_f16(
            idx.q_proj.dev_ptr,
            idx.q_proj.format,
            idx.q_proj.n,
            idx.q_proj.k,
        )?;
        let n_top = cfg.index_topk / cfg.kpool - 1;
        let cur_max_g = (((p0_all + m as i32 - 1).max(0) as usize) / cfg.kpool + 1)
            .min(self.idx_max_g)
            .max(1);
        let max_s_m = (self.d_qa.bytes() / (cur_max_g * 4))
            .min(ATTN_SUBCHUNK)
            .max(1);
        let iq_f32_ptr = self.d_ctx.as_device_ptr();
        let iq_f16_ptr = self.d_q_b.as_device_ptr();
        let mut s0 = 0usize;
        while s0 < m {
            let sm = (m - s0).min(max_s_m);
            if p0_all + (s0 + sm) as i32 > cfg.index_topk as i32 {
                if let Some(ref cb) = self.cublas {
                    cb.gemm_f16_tn_f32(
                        self.d_w_f16.as_device_ptr(),
                        qr_f16_ptr + (s0 * cfg.q_lora * 2) as u64,
                        iq_f32_ptr,
                        sm,
                        idx.q_proj.n,
                        idx.q_proj.k,
                        &self.stream,
                    )?;
                }
                self.launch_idx_q_rope_f16(
                    iq_f32_ptr,
                    iq_f16_ptr,
                    self.d_pos.as_device_ptr() + (s0 * 4) as u64,
                    cfg.n_idx_head,
                    sm,
                    l.theta,
                )?;
                let max_grp =
                    (((p0_all + (s0 + sm) as i32 - 1).max(0) as usize) / cfg.kpool).max(1);
                let grid_y = ((max_grp + 31) / 32).min(16).max(1);
                self.launch_idx_score_and_topk(
                    &idx,
                    iq_f16_ptr,
                    hw_f32_ptr + (s0 * cfg.n_idx_head * 4) as u64,
                    self.d_block_tables.as_device_ptr(),
                    self.d_pos.as_device_ptr() + (s0 * 4) as u64,
                    self.d_qa.as_device_ptr(),
                    self.idx_top_g_ptr_base(self.d_z_in.as_device_ptr()) + (s0 * n_top * 4) as u64,
                    max_blocks,
                    0,
                    cur_max_g,
                    sm,
                    grid_y,
                )?;
            }
            s0 += sm;
        }
        if self.dfly.is_some() && p0_all + m as i32 > cfg.index_topk as i32 && swa_ring >= 0 {
            let ring = swa_ring as usize;
            if ring < self.dfly_top_g_pos.len() {
                if let Some(dfly_d) = DFLY_TARGET_KV_LAYERS.iter().position(|&x| x == il) {
                    let dst_off =
                        (ring * DFLY_NUM_LAYERS + dfly_d) * self.dfly_top_g_stride * 4;
                    let src_ptr = self.idx_top_g_ptr_base(self.d_z_in.as_device_ptr())
                        + ((m - 1) * n_top * 4) as u64;
                    self.d_dfly_top_g.copy_from_dev_async(
                        dst_off,
                        src_ptr,
                        n_top * 4,
                        &self.stream,
                    )?;
                    if dfly_d + 1 == DFLY_NUM_LAYERS {
                        self.dfly_top_g_pos[ring] = p0_all + m as i32 - 1;
                    }
                }
            }
        }

        let n_blks_all = (m + 31) / 32;
        assert!(
            n_blks_all <= 64 && cur_max_g * 4 <= self.d_qa.bytes(),
            "hoisted sparse union workspace exceeds d_qa"
        );
        let blks_per_pass = (self.d_qa.bytes() / (cur_max_g * 4)).clamp(1, 64);
        {
            let idx_pool_base = self.d_z_in.as_device_ptr();
            let (mut ptg, mut pws, mut pug, mut pum, mut puc) = (
                self.idx_top_g_ptr_base(idx_pool_base),
                self.d_qa.as_device_ptr(),
                self.idx_u_groups_ptr_base(idx_pool_base),
                self.idx_u_masks_ptr_base(idx_pool_base),
                self.d_idx_u_counts.as_device_ptr(),
            );
            let (mut p0_i, mut m_i, mut mg_i, mut us_i, mut nt_i, mut kp_i) = (
                p0_all,
                m as i32,
                cur_max_g as i32,
                self.idx_u_stride as i32,
                n_top as i32,
                cfg.kpool as i32,
            );
            let mut blk_off = 0usize;
            while blk_off < n_blks_all {
                let nb_pass = (n_blks_all - blk_off).min(blks_per_pass);
                let (mut bo_i, mut nbp_i) = (blk_off as i32, nb_pass as i32);
                // SAFETY: top_g, d_qa g_bits scratch, and capped union buffers cover nb_pass x cur_max_g and idx_u_stride.
                unsafe {
                    let mut a: [*mut c_void; 13] = [
                        &mut ptg as *mut _ as *mut c_void,
                        &mut pws as *mut _ as *mut c_void,
                        &mut pug as *mut _ as *mut c_void,
                        &mut pum as *mut _ as *mut c_void,
                        &mut puc as *mut _ as *mut c_void,
                        &mut p0_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut mg_i as *mut _ as *mut c_void,
                        &mut us_i as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut kp_i as *mut _ as *mut c_void,
                        &mut bo_i as *mut _ as *mut c_void,
                        &mut nbp_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_idx_build_union_mask_v2.launch(
                        (nb_pass as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
                blk_off += nb_pass;
            }
        }
        self.ev_router_ready.record(&self.stream)?;
        self.stream_d2h.wait_event(&self.ev_router_ready)?;
        // SAFETY: h_idx_u_counts holds at least n_blks_all pinned i32 elements.
        let u_dst = unsafe {
            core::slice::from_raw_parts_mut(
                self.h_idx_u_counts.as_mut_ptr() as *mut i32,
                n_blks_all,
            )
        };
        self.d_idx_u_counts
            .download_async(u_dst, &self.stream_d2h)?;
        self.ev_d2h_done.record(&self.stream_d2h)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_dsa_sparse_prefill_subchunk(
        &self,
        cb: &CublasHandle,
        l: &LayerDevHandles,
        q_f16_ptr: u64,
        k_tile_ptr: u64,
        s_tile_ptr: u64,
        p_tile_ptr: u64,
        ctx_tile_ptr: u64,
        m_state_ptr: u64,
        l_state_ptr: u64,
        tile_corr_ptr: u64,
        ctx_ptr: u64,
        ctx_f16_ptr: u64,
        top_g_ptr: u64,
        idx_pool_base: u64,
        p0: i32,
        sub_m: usize,
        kv_q8_i: i32,
        fp16_i: i32,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let pl = self.prefill_layout;
        let n_top = cfg.index_topk / cfg.kpool - 1;
        let n_blks = (sub_m + 31) / 32;
        let cur_max_g = (((p0 + sub_m as i32 - 1).max(0) as usize) / cfg.kpool + 1)
            .min(self.idx_max_g)
            .max(1);
        let ws_bytes = pl.p_tile_off - pl.s_tile_off;
        assert!(
            n_blks <= 8 && cur_max_g * 4 <= ws_bytes,
            "sparse union workspace exceeds s_tile scratch"
        );
        let blks_per_pass = (ws_bytes / (cur_max_g * 4)).clamp(1, n_blks);
        {
            let (mut ptg, mut pws, mut pug, mut pum, mut puc) = (
                top_g_ptr,
                s_tile_ptr,
                self.idx_u_groups_ptr_base(idx_pool_base),
                self.idx_u_masks_ptr_base(idx_pool_base),
                self.d_idx_u_counts.as_device_ptr(),
            );
            let (mut p0_i, mut sm_i, mut mg_i, mut us_i, mut nt_i, mut kp_i) = (
                p0,
                sub_m as i32,
                cur_max_g as i32,
                self.idx_u_stride as i32,
                n_top as i32,
                cfg.kpool as i32,
            );
            let mut blk_off = 0usize;
            while blk_off < n_blks {
                let nb_pass = (n_blks - blk_off).min(blks_per_pass);
                let (mut bo_i, mut nbp_i) = (blk_off as i32, nb_pass as i32);
                // SAFETY: top_g, s_tile g_bits scratch, and capped union buffers cover nb_pass x cur_max_g and idx_u_stride.
                unsafe {
                    let mut a: [*mut c_void; 13] = [
                        &mut ptg as *mut _ as *mut c_void,
                        &mut pws as *mut _ as *mut c_void,
                        &mut pug as *mut _ as *mut c_void,
                        &mut pum as *mut _ as *mut c_void,
                        &mut puc as *mut _ as *mut c_void,
                        &mut p0_i as *mut _ as *mut c_void,
                        &mut sm_i as *mut _ as *mut c_void,
                        &mut mg_i as *mut _ as *mut c_void,
                        &mut us_i as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut kp_i as *mut _ as *mut c_void,
                        &mut bo_i as *mut _ as *mut c_void,
                        &mut nbp_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_idx_build_union_mask_v2.launch(
                        (nb_pass as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
                blk_off += nb_pass;
            }
        }
        let mut u_counts = [0i32; 8];
        self.d_idx_u_counts
            .download_async(&mut u_counts[..n_blks], &self.stream)?;
        self.stream.synchronize()?;
        self.launch_dsa_sparse_prefill_blocks(
            cb,
            l,
            q_f16_ptr,
            k_tile_ptr,
            s_tile_ptr,
            p_tile_ptr,
            ctx_tile_ptr,
            m_state_ptr,
            l_state_ptr,
            tile_corr_ptr,
            ctx_ptr,
            ctx_f16_ptr,
            idx_pool_base,
            0,
            &u_counts[..n_blks],
            p0,
            sub_m,
            kv_q8_i,
            fp16_i,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_dsa_sparse_prefill_blocks(
        &self,
        cb: &CublasHandle,
        l: &LayerDevHandles,
        q_f16_ptr: u64,
        k_tile_ptr: u64,
        s_tile_ptr: u64,
        p_tile_ptr: u64,
        ctx_tile_ptr: u64,
        m_state_ptr: u64,
        l_state_ptr: u64,
        tile_corr_ptr: u64,
        ctx_ptr: u64,
        ctx_f16_ptr: u64,
        idx_pool_base: u64,
        b_base: usize,
        u_counts: &[i32],
        p0: i32,
        sub_m: usize,
        kv_q8_i: i32,
        fp16_i: i32,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let pl = self.prefill_layout;
        {
            let (mut ps, mut pm, mut plst, mut pctx) =
                (l.sinks_ptr, m_state_ptr, l_state_ptr, ctx_ptr);
            let (mut nh_i, mut m_i) = (l.nh as i32, sub_m as i32);
            // SAFETY: sinks, m/l states, and ctx_ptr cover l.nh x sub_m elements.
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

        let max_u_tile = (PREFILL_K_BLK / cfg.kpool).max(1);
        for (b_loc, &cnt) in u_counts.iter().enumerate() {
            let n_u = cnt.max(0) as usize;
            let q0 = b_loc * 32;
            let bq = (sub_m - q0).min(32);
            if n_u == 0 || bq == 0 {
                continue;
            }
            let b = b_base + b_loc;
            let p0_blk = p0 + q0 as i32;
            let pos_max_blk = p0_blk + bq as i32 - 1;
            let ug_b =
                self.idx_u_groups_ptr_base(idx_pool_base) + (b * self.idx_u_stride * 4) as u64;
            let um_b =
                self.idx_u_masks_ptr_base(idx_pool_base) + (b * self.idx_u_stride * 4) as u64;
            let ctx_blk = ctx_ptr + (q0 * l.nh * 512 * 4) as u64;

            let mut u0 = 0usize;
            while u0 < n_u {
                let n_u_tile = (n_u - u0).min(max_u_tile);
                let k_len = n_u_tile * cfg.kpool;
                {
                    let (mut pc, mut pkt, mut pbt, mut pug) = (
                        l.kv_cache_ptr,
                        k_tile_ptr,
                        self.d_block_tables.as_device_ptr(),
                        ug_b,
                    );
                    let (mut bs_i, mut kq8_i, mut kp_i, mut u0_i, mut nut_i, mut pmx_i) = (
                        KV_BLOCK_SIZE as i32,
                        kv_q8_i,
                        cfg.kpool as i32,
                        u0 as i32,
                        n_u_tile as i32,
                        pos_max_blk,
                    );
                    // SAFETY: k_len <= PREFILL_K_BLK stays within k_tile_ptr and reserved DSA KV slots.
                    unsafe {
                        let mut a: [*mut c_void; 10] = [
                            &mut pc as *mut _ as *mut c_void,
                            &mut pkt as *mut _ as *mut c_void,
                            &mut pbt as *mut _ as *mut c_void,
                            &mut pug as *mut _ as *mut c_void,
                            &mut bs_i as *mut _ as *mut c_void,
                            &mut kq8_i as *mut _ as *mut c_void,
                            &mut kp_i as *mut _ as *mut c_void,
                            &mut u0_i as *mut _ as *mut c_void,
                            &mut nut_i as *mut _ as *mut c_void,
                            &mut pmx_i as *mut _ as *mut c_void,
                        ];
                        self.kernels.k_kv_gather_sparse_f16.launch(
                            (k_len as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut a,
                        )?;
                    }
                }

                let max_hc_s = pl.s_tile_cap_elems / (bq * k_len).max(1);
                let max_hc_ctx = (pl.hc * ATTN_SUBCHUNK) / bq.max(1);
                let max_hc = max_hc_s.min(max_hc_ctx).max(1);
                let mut h0 = 0usize;
                while h0 < l.nh {
                    let hc = max_hc.min(l.nh - h0);
                    cb.gemm_strided_batched_f16_in(
                        CUBLAS_OP_T,
                        CUBLAS_OP_N,
                        k_len,
                        bq,
                        576,
                        0.0625,
                        k_tile_ptr,
                        576,
                        0,
                        q_f16_ptr + ((h0 * sub_m + q0) * 576 * 2) as u64,
                        576,
                        (sub_m * 576) as i64,
                        0.0,
                        s_tile_ptr,
                        CUDA_R_32F,
                        k_len,
                        (bq * k_len) as i64,
                        hc,
                        &self.stream,
                    )?;

                    {
                        let (mut pst, mut ppt, mut pm, mut plst, mut ptc, mut pug, mut pum) = (
                            s_tile_ptr,
                            p_tile_ptr,
                            m_state_ptr,
                            l_state_ptr,
                            tile_corr_ptr,
                            ug_b,
                            um_b,
                        );
                        let (
                            mut h0_i,
                            mut hc_i,
                            mut q0_i,
                            mut bq_i,
                            mut ms_i,
                            mut kl_i,
                            mut u0_i,
                            mut p0b_i,
                            mut kp_i,
                        ) = (
                            h0 as i32,
                            hc as i32,
                            q0 as i32,
                            bq as i32,
                            sub_m as i32,
                            k_len as i32,
                            u0 as i32,
                            p0_blk,
                            cfg.kpool as i32,
                        );
                        // SAFETY: sparse tile softmax pointers cover hc x bq x k_len within PrefillAttnLayout.
                        unsafe {
                            let mut a: [*mut c_void; 16] = [
                                &mut pst as *mut _ as *mut c_void,
                                &mut ppt as *mut _ as *mut c_void,
                                &mut pm as *mut _ as *mut c_void,
                                &mut plst as *mut _ as *mut c_void,
                                &mut ptc as *mut _ as *mut c_void,
                                &mut pug as *mut _ as *mut c_void,
                                &mut pum as *mut _ as *mut c_void,
                                &mut h0_i as *mut _ as *mut c_void,
                                &mut hc_i as *mut _ as *mut c_void,
                                &mut q0_i as *mut _ as *mut c_void,
                                &mut bq_i as *mut _ as *mut c_void,
                                &mut ms_i as *mut _ as *mut c_void,
                                &mut kl_i as *mut _ as *mut c_void,
                                &mut u0_i as *mut _ as *mut c_void,
                                &mut p0b_i as *mut _ as *mut c_void,
                                &mut kp_i as *mut _ as *mut c_void,
                            ];
                            self.kernels.k_mla_tile_softmax_sparse_f32_f16.launch(
                                (hc as u32, bq as u32, 1),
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
                        hc * bq,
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
                        let (mut pctx, mut pct, mut ptc) = (ctx_blk, ctx_tile_ptr, tile_corr_ptr);
                        let (mut h0_i, mut hc_i, mut nh_i, mut m_i) =
                            (h0 as i32, hc as i32, l.nh as i32, bq as i32);
                        // SAFETY: ctx_blk, ctx_tile_ptr, and tile_corr_ptr cover hc x bq x 512 elements.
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
                                (hc as u32, bq as u32, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut a,
                            )?;
                        }
                    }
                    h0 += hc;
                }
                u0 += n_u_tile;
            }
        }

        {
            let (mut pctx, mut plst, mut pcf) = (ctx_ptr, l_state_ptr, ctx_f16_ptr);
            let (mut nh_i, mut m_i, mut fr) = (l.nh as i32, sub_m as i32, fp16_i);
            // SAFETY: ctx_ptr, l_state_ptr, and ctx_f16_ptr cover l.nh x sub_m x 512 elements.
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
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_mla_paged_attn_sparse_tc(
        &self,
        qa_dptr: u64,
        cache_dptr: u64,
        sinks_dptr: u64,
        ctx_dptr: u64,
        bt_dptr: u64,
        seq_lens_dptr: u64,
        top_g_dptr: u64,
        max_blocks: usize,
        kv_q8_i: i32,
        fp16_i: i32,
        nh: usize,
        m: usize,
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
            let cap_slots = 8usize.max(m) * nh * split_kv;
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
        let (mut pbt, mut psl, mut ptg) = (bt_dptr, seq_lens_dptr, top_g_dptr);
        let (
            mut mb_i,
            mut bs_i,
            mut nt_i,
            mut itk_i,
            mut kp_i,
            mut kq8_i,
            mut fr,
            mut nh_i,
            mut m_i,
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
            m as i32,
            split_kv as i32,
        );
        // SAFETY: sparse paged attention inputs, top_g, outputs, and split-KV partial scratch stay within device buffers.
        unsafe {
            let mut a: [*mut c_void; 20] = [
                &mut pqa as *mut _ as *mut c_void,
                &mut pc as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut pctx as *mut _ as *mut c_void,
                &mut pacc as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut pl as *mut _ as *mut c_void,
                &mut pbt as *mut _ as *mut c_void,
                &mut psl as *mut _ as *mut c_void,
                &mut ptg as *mut _ as *mut c_void,
                &mut mb_i as *mut _ as *mut c_void,
                &mut bs_i as *mut _ as *mut c_void,
                &mut nt_i as *mut _ as *mut c_void,
                &mut itk_i as *mut _ as *mut c_void,
                &mut kp_i as *mut _ as *mut c_void,
                &mut kq8_i as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut skv_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_mla_paged_attn_sparse_tc_split.launch(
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
}
