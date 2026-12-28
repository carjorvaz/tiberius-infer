use std::ffi::c_void;
use std::time::Instant;

use ti_cpu::gguf_kquant::{
    eval_kquant_moe_batch_r4_with_scratch, eval_kquant_moe_batch_r4_workers, matmul_row_major_f32,
    swiglu_limit_inplace, KQuantExpertR4View, KQuantMoeScratch, ZoneAKQuantArena,
};
use ti_cpu::{PinnedWorkerPool, WorkerPoolRef};
use ti_cuda::ffi::CUdeviceptr;
use ti_cuda::{CublasHandle, CudaBuffer, CudaEvent, CudaPinnedBuffer, CudaStream};
use ti_engram::engram_hash;
use ti_format::gguf::GgmlType;
use ti_kv::{KvDtype, KV_BLOCK_SIZE};

use crate::gguf::config::{hy4g_group_cpu_moe_pairs, Hy4GgufFfnTensors};
use crate::gguf::ptx::{Hy4gMoeFmt, Hy4gMoeGroupDesc};

use super::init::{align_up, read_gguf_slice_at};
use super::shared_ptx::SharedHy4Kernels;
use super::{
    GgufDevTensor, HcTripleDev, Hy4GgufRuntime, IdxLayerDev, LayerDevHandles, ZoneAExpertLoc,
    HY4G_CUBLAS_MIN_M, HY4G_MAX_BATCH, HY4G_MAX_MOE_GROUPS, HY4G_SPLIT_KV_MAX,
};

#[inline]
fn div_ceil_u32(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

#[inline]
fn is_quant_ggml(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q8_0
            | GgmlType::Q2_K
            | GgmlType::Q3_K
            | GgmlType::Q4_K
            | GgmlType::Q5_K
            | GgmlType::Q6_K
            | GgmlType::Q4_0
            | GgmlType::IQ4_XS
    )
}

#[inline]
pub(super) fn needs_q8_1_linear(ty: GgmlType) -> bool {
    is_quant_ggml(ty) && ty != GgmlType::Q8_0
}

impl Hy4GgufRuntime {
    #[inline]
    pub(super) fn fp16_round_flag(&self) -> i32 {
        i32::from(self.prec.fp16_act)
    }

    pub(super) fn copy_embed_rows_to_host_stage(&mut self, tokens: &[i32]) -> Result<usize, String> {
        let m = tokens.len();
        if m == 0 {
            return Ok(0);
        }
        let rb = self.embed_row_bytes;
        let vocab = self.cfg.vocab;
        let total = m
            .checked_mul(rb)
            .ok_or_else(|| "embed staging byte overflow".to_string())?;
        if total > self.h_embed_stage.bytes() || total > self.d_embed_stage.bytes() {
            return Err(format!(
                "embed staging overflow: total={total} > cap={}",
                self.h_embed_stage.bytes()
            ));
        }
        let dst = &mut self.h_embed_stage.as_mut_slice()[..total];
        if let Some(ref owned) = self.embed_host_owned {
            for (i, &tok) in tokens.iter().enumerate() {
                if tok < 0 || (tok as usize) >= vocab {
                    return Err(format!("token id {tok} out of vocab range 0..{vocab}"));
                }
                let src_off = (tok as usize) * rb;
                dst[i * rb..(i + 1) * rb].copy_from_slice(&owned[src_off..src_off + rb]);
            }
        } else if let Some(src_all) = self.gguf.tensor_bytes(&self.tensors.token_embd.name) {
            for (i, &tok) in tokens.iter().enumerate() {
                if tok < 0 || (tok as usize) >= vocab {
                    return Err(format!("token id {tok} out of vocab range 0..{vocab}"));
                }
                let src_off = (tok as usize) * rb;
                dst[i * rb..(i + 1) * rb].copy_from_slice(&src_all[src_off..src_off + rb]);
            }
        } else {
            return Err("token_embd.weight unavailable on host".to_string());
        }
        Ok(total)
    }

    pub(super) fn stage_and_embed_hc(
        &mut self,
        tokens: &[i32],
        x_dev: CUdeviceptr,
    ) -> Result<(), String> {
        let m = tokens.len();
        if m == 0 {
            return Ok(());
        }
        let total = self.copy_embed_rows_to_host_stage(tokens)?;
        self.d_embed_stage
            .upload_at_async(0, &self.h_embed_stage.as_slice()[..total], &self.stream)?;
        {
            // SAFETY: h_ids holds max_chunk i32s >= m.
            let ids_s =
                unsafe { core::slice::from_raw_parts_mut(self.h_ids.as_mut_ptr() as *mut i32, m) };
            for (i, slot) in ids_s.iter_mut().enumerate() {
                *slot = i as i32;
            }
            self.d_ids.upload_at_async(0, ids_s, &self.stream)?;
        }
        self.kernels.gguf.embed_lookup(
            self.embed_ty,
            self.d_embed_stage.as_device_ptr(),
            self.d_ids.as_device_ptr(),
            x_dev,
            m,
            self.cfg.hidden,
            self.cfg.hc_mult,
            &self.stream,
        )
    }

    pub(super) fn stage_and_embed_rows_to(
        &mut self,
        tokens: &[i32],
        out_f32_dev: CUdeviceptr,
    ) -> Result<(), String> {
        let m = tokens.len();
        if m == 0 {
            return Ok(());
        }
        let total = self.copy_embed_rows_to_host_stage(tokens)?;
        self.d_embed_stage
            .upload_at_async(0, &self.h_embed_stage.as_slice()[..total], &self.stream)?;
        {
            // SAFETY: h_ids holds max_chunk i32s >= m.
            let ids_s =
                unsafe { core::slice::from_raw_parts_mut(self.h_ids.as_mut_ptr() as *mut i32, m) };
            for (i, slot) in ids_s.iter_mut().enumerate() {
                *slot = i as i32;
            }
            self.d_ids.upload_at_async(0, ids_s, &self.stream)?;
        }
        self.kernels.gguf.embed_lookup(
            self.embed_ty,
            self.d_embed_stage.as_device_ptr(),
            self.d_ids.as_device_ptr(),
            out_f32_dev,
            m,
            self.cfg.hidden,
            1,
            &self.stream,
        )
    }

    pub(super) fn launch_f32_to_f16(
        &self,
        src: CUdeviceptr,
        dst: CUdeviceptr,
        nelems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if nelems == 0 {
            return Ok(());
        }
        let (mut ps, mut pd) = (src, dst);
        if (nelems & 3) == 0 && (src & 15) == 0 && (dst & 7) == 0 {
            let mut n4 = (nelems >> 2) as i32;
            // SAFETY: src and dst are aligned and sized for nelems elements.
            unsafe {
                self.kernels.k_f32_to_f16_v4.launch(
                    (div_ceil_u32(nelems >> 2, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [
                        &mut ps as *mut _ as *mut c_void,
                        &mut pd as *mut _ as *mut c_void,
                        &mut n4 as *mut _ as *mut c_void,
                    ],
                )
            }
        } else {
            let mut n_i = nelems as i32;
            // SAFETY: src and dst cover nelems elements.
            unsafe {
                self.kernels.k_f32_to_f16.launch(
                    (div_ceil_u32(nelems, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [
                        &mut ps as *mut _ as *mut c_void,
                        &mut pd as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                    ],
                )
            }
        }
    }

    pub(super) fn launch_zero_f32(
        &self,
        dst: CUdeviceptr,
        nelems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if nelems == 0 {
            return Ok(());
        }
        let mut pd = dst;
        let mut n_i = nelems as i32;
        // SAFETY: dst covers nelems f32 elements.
        unsafe {
            self.kernels.k_zero_f32.launch(
                (div_ceil_u32(nelems, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut pd as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub(super) fn launch_add_vec_f32(
        &self,
        dst: CUdeviceptr,
        src: CUdeviceptr,
        nelems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if nelems == 0 {
            return Ok(());
        }
        let (mut pd, mut ps, mut n_i) = (dst, src, nelems as i32);
        // SAFETY: dst and src cover nelems f32 elements.
        unsafe {
            self.kernels.k_add_vec.launch(
                (div_ceil_u32(nelems, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut pd as *mut _ as *mut c_void,
                    &mut ps as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub(super) fn launch_rmsnorm(
        &self,
        x_dev: CUdeviceptr,
        w_dev: CUdeviceptr,
        out_dev: CUdeviceptr,
        d: usize,
        m: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        let (mut px, mut pw, mut po) = (x_dev, w_dev, out_dev);
        let (mut d_i, mut m_i, mut eps_f, mut fr) = (d as i32, m as i32, eps, self.fp16_round_flag());
        // SAFETY: x_dev and out_dev cover m * d f32s; w_dev is 0 or d f32s.
        unsafe {
            self.kernels.k_rmsnorm.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut eps_f as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub(super) fn launch_hc_pre(
        &self,
        hc: &HcTripleDev,
        x_dev: CUdeviceptr,
        nout: usize,
        cur_dev: CUdeviceptr,
        post_dev: CUdeviceptr,
        m: usize,
    ) -> Result<(), String> {
        let (mut px, mut pfn, mut psc, mut pbs, mut pnw, mut pcur, mut ppost) = (
            x_dev,
            hc.fn_ptr,
            hc.scale_ptr,
            hc.base_ptr,
            hc.norm_ptr,
            cur_dev,
            post_dev,
        );
        let (mut hid_i, mut nout_i, mut re, mut he, mut hm) = (
            self.cfg.hidden as i32,
            nout as i32,
            self.cfg.rms_eps,
            self.cfg.hc_eps,
            self.cfg.hc_mag,
        );
        // SAFETY: HC buffers cover m tokens of 4*hidden f32s and valid F32 HC weights.
        unsafe {
            self.kernels.k_hc_pre.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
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
                ],
            )
        }
    }

    pub(super) fn launch_hc_post(
        &self,
        a_dev: CUdeviceptr,
        b_opt: CUdeviceptr,
        norm_w_dev: CUdeviceptr,
        x_dev: CUdeviceptr,
        post_dev: CUdeviceptr,
        m: usize,
    ) -> Result<(), String> {
        let (mut pa, mut pb, mut pnw, mut px, mut ppost) =
            (a_dev, b_opt, norm_w_dev, x_dev, post_dev);
        let (mut hid_i, mut re) = (self.cfg.hidden as i32, self.cfg.rms_eps);
        // SAFETY: a_dev, optional b_opt, norm_w, x_dev, and post_dev cover m tokens.
        unsafe {
            self.kernels.k_hc_post.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut pa as *mut _ as *mut c_void,
                    &mut pb as *mut _ as *mut c_void,
                    &mut pnw as *mut _ as *mut c_void,
                    &mut px as *mut _ as *mut c_void,
                    &mut ppost as *mut _ as *mut c_void,
                    &mut hid_i as *mut _ as *mut c_void,
                    &mut re as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_linear_f32(
        &self,
        w: &GgufDevTensor,
        x_f32: CUdeviceptr,
        x_q8_opt: Option<CUdeviceptr>,
        x_f16_ready: bool,
        y_f32: CUdeviceptr,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        let w_elems = w.rows.saturating_mul(w.cols);
        if m >= HY4G_CUBLAS_MIN_M && w_elems <= self.max_w_f16_elems {
            if let Some(ref cublas) = self.cublas {
                let w_f16_ptr = if w.ty == GgmlType::F16 {
                    w.ptr
                } else {
                    self.kernels.gguf.dequant_to_f16(
                        w.ty,
                        w.is_q8_soa,
                        w.ptr,
                        self.d_w_f16.as_device_ptr(),
                        w.rows,
                        w.cols,
                        stream,
                    )?;
                    self.d_w_f16.as_device_ptr()
                };
                if !x_f16_ready {
                    self.launch_f32_to_f16(x_f32, self.d_x_f16.as_device_ptr(), m * w.cols, stream)?;
                }
                return cublas.gemm_f16_tn_f32(
                    w_f16_ptr,
                    self.d_x_f16.as_device_ptr(),
                    y_f32,
                    m,
                    w.rows,
                    w.cols,
                    stream,
                );
            }
        }
        if w.ty == GgmlType::Q8_0 {
            return self.kernels.gguf.gemv_q8_0_f32(
                w.is_q8_soa,
                w.ptr,
                x_f32,
                y_f32,
                m,
                w.rows,
                w.cols,
                stream,
            );
        }
        if is_quant_ggml(w.ty) {
            let x_q8 = if let Some(ptr) = x_q8_opt {
                ptr
            } else {
                self.kernels.gguf.quantize_q8_1(
                    x_f32,
                    self.d_q8_act.as_device_ptr(),
                    m,
                    w.cols,
                    stream,
                )?;
                self.d_q8_act.as_device_ptr()
            };
            self.kernels.gguf.gemv_quant_q8_1(
                w.ty,
                w.is_q8_soa,
                w.ptr,
                x_q8,
                y_f32,
                m,
                w.rows,
                w.cols,
                stream,
            )
        } else {
            self.kernels
                .gguf
                .gemv_float_f32(w.ty, w.ptr, x_f32, y_f32, m, w.rows, w.cols, stream)
        }
    }

    pub(super) fn launch_kv_write(
        &self,
        layer: &LayerDevHandles,
        kv_a_dev: CUdeviceptr,
        phys_dev: CUdeviceptr,
        pos_dev: CUdeviceptr,
        m: usize,
    ) -> Result<(), String> {
        let (mut pkv, mut pnw, mut pcache, mut pphys, mut ppos) = (
            kv_a_dev,
            layer.kv_a_norm_ptr,
            layer.kv_cache_ptr,
            phys_dev,
            pos_dev,
        );
        let (mut m_i, mut th, mut eps) = (m as i32, layer.theta, self.cfg.rms_eps);
        let k_fn = match self.kv_pool.dtype {
            KvDtype::Q8 => &self.kernels.k_kv_write_q8,
            KvDtype::Fp16 => &self.kernels.k_kv_write_f16,
        };
        // SAFETY: kv_a, norm_w, paged cache, phys_slots, and pos_arr are sized for m tokens.
        unsafe {
            k_fn.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut pkv as *mut _ as *mut c_void,
                    &mut pnw as *mut _ as *mut c_void,
                    &mut pcache as *mut _ as *mut c_void,
                    &mut pphys as *mut _ as *mut c_void,
                    &mut ppos as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut th as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_indexer_and_select(
        &self,
        idx: &IdxLayerDev,
        cur_dev: CUdeviceptr,
        cur_q8_opt: Option<CUdeviceptr>,
        qr_dev: CUdeviceptr,
        pos_dev: CUdeviceptr,
        phys_dsa_dev: CUdeviceptr,
        swa_rings_dev: CUdeviceptr,
        bt_dev: CUdeviceptr,
        m: usize,
        max_pos: i32,
        theta: f32,
        max_g_override: Option<usize>,
    ) -> Result<bool, String> {
        let max_blocks = self.kv_pool.max_dsa_blocks;
        self.launch_linear_f32(
            &idx.attn_k,
            cur_dev,
            cur_q8_opt,
            false,
            self.d_idx_ik.as_device_ptr(),
            m,
            &self.stream,
        )?;
        let idx_dim_bytes = self.cfg.idx_dim * 4;
        let pool_k = if self.idx_kpool_q8 {
            &self.kernels.k_idx_pool_from_tail_q8
        } else {
            &self.kernels.k_idx_pool_from_tail
        };
        let mut off = 0usize;
        while off < m {
            let cm = (m - off).min(12);
            let ik_off = self.d_idx_ik.as_device_ptr() + (off * idx_dim_bytes) as u64;
            let pos_off = pos_dev + (off * 4) as u64;
            let ring_off = swa_rings_dev + (off * 4) as u64;
            let phys_off = phys_dsa_dev + (off * 4) as u64;
            self.kernels.gguf.idx_ivg_write_f32(
                ik_off,
                idx.k_norm_ptr,
                idx.comp_value_f32_ptr,
                idx.comp_gate_f32_ptr,
                pos_off,
                ring_off,
                idx.ivg_tail_ptr,
                cm,
                self.cfg.rms_eps,
                &self.stream,
            )?;
            let (mut ptail, mut pape, mut pknw, mut ppos, mut prings, mut pphys, mut pkpool) = (
                idx.ivg_tail_ptr,
                idx.comp_ape_f32_ptr,
                idx.comp_norm_f32_ptr,
                pos_off,
                ring_off,
                phys_off,
                idx.kpool_ptr,
            );
            let (mut cm_i, mut th_f, mut eps_f) = (cm as i32, theta, self.cfg.rms_eps);
            // SAFETY: ivg_tail (16-slot ring), ape, knw, pos, rings, phys_dsa, and kpool cover cm <= 12 tokens (<= 3 pending + 12 <= 16).
            unsafe {
                pool_k.launch(
                    (cm as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut ptail as *mut _ as *mut c_void,
                        &mut pape as *mut _ as *mut c_void,
                        &mut pknw as *mut _ as *mut c_void,
                        &mut ppos as *mut _ as *mut c_void,
                        &mut prings as *mut _ as *mut c_void,
                        &mut pphys as *mut _ as *mut c_void,
                        &mut pkpool as *mut _ as *mut c_void,
                        &mut cm_i as *mut _ as *mut c_void,
                        &mut th_f as *mut _ as *mut c_void,
                        &mut eps_f as *mut _ as *mut c_void,
                    ],
                )?;
            }
            off += cm;
        }
        let mut pkpool = idx.kpool_ptr;

        if max_pos < self.cfg.idx_topk as i32 {
            return Ok(false);
        }

        self.launch_linear_f32(
            &idx.proj,
            cur_dev,
            cur_q8_opt,
            false,
            self.d_idx_hw.as_device_ptr(),
            m,
            &self.stream,
        )?;
        self.launch_linear_f32(
            &idx.attn_q_b,
            qr_dev,
            None,
            false,
            self.d_idx_iq.as_device_ptr(),
            m,
            &self.stream,
        )?;

        let (mut piq32, mut piq16, mut ppos2) = (
            self.d_idx_iq.as_device_ptr(),
            self.d_idx_iq_f16.as_device_ptr(),
            pos_dev,
        );
        let (mut nih_i, mut m_i2, mut th_f2) = (self.cfg.idx_heads as i32, m as i32, theta);
        // SAFETY: iq_f32, iq_f16, and pos_dev cover m x idx_heads x 128 elements.
        unsafe {
            self.kernels.k_idx_q_rope_f16.launch(
                (self.cfg.idx_heads as u32, m as u32, 1),
                (64, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut piq32 as *mut _ as *mut c_void,
                    &mut piq16 as *mut _ as *mut c_void,
                    &mut ppos2 as *mut _ as *mut c_void,
                    &mut nih_i as *mut _ as *mut c_void,
                    &mut m_i2 as *mut _ as *mut c_void,
                    &mut th_f2 as *mut _ as *mut c_void,
                ],
            )?;
        }

        let max_g_active = match max_g_override {
            Some(mg) => mg.min(self.idx_max_g).max(1),
            None => ((max_pos as usize) + 1)
                .div_ceil(self.cfg.idx_kpool)
                .min(self.idx_max_g)
                .max(1),
        };
        let n_top = (self.cfg.idx_topk / self.cfg.idx_kpool)
            .saturating_sub(1)
            .max(1);
        let (mut phw, mut pbt, mut psc, mut ptop) = (
            self.d_idx_hw.as_device_ptr(),
            bt_dev,
            self.d_idx_scores.as_device_ptr(),
            self.d_idx_top_g.as_device_ptr(),
        );
        let (mut mb_i, mut bts_i, mut bs_i, mut mg_i, mut itk_i, mut kp_i, mut ntop_i) = (
            max_blocks as i32,
            max_blocks as i32,
            KV_BLOCK_SIZE as i32,
            max_g_active as i32,
            self.cfg.idx_topk as i32,
            self.cfg.idx_kpool as i32,
            n_top as i32,
        );
        let grid_y = div_ceil_u32(max_g_active, 32);
        let score_k = if self.idx_kpool_q8 {
            &self.kernels.k_idx_score_tc_q8
        } else {
            &self.kernels.k_idx_score_tc
        };
        // SAFETY: indexer query/head-weight/kpool/block-table/scores/top_g buffers cover m queries and max_g_active groups.
        unsafe {
            score_k.launch(
                (m as u32, grid_y, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut piq16 as *mut _ as *mut c_void,
                    &mut phw as *mut _ as *mut c_void,
                    &mut pkpool as *mut _ as *mut c_void,
                    &mut pbt as *mut _ as *mut c_void,
                    &mut ppos2 as *mut _ as *mut c_void,
                    &mut psc as *mut _ as *mut c_void,
                    &mut mb_i as *mut _ as *mut c_void,
                    &mut bts_i as *mut _ as *mut c_void,
                    &mut bs_i as *mut _ as *mut c_void,
                    &mut mg_i as *mut _ as *mut c_void,
                    &mut itk_i as *mut _ as *mut c_void,
                    &mut kp_i as *mut _ as *mut c_void,
                    &mut m_i2 as *mut _ as *mut c_void,
                ],
            )?;
            self.kernels.k_idx_topk511.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut psc as *mut _ as *mut c_void,
                    &mut ppos2 as *mut _ as *mut c_void,
                    &mut ptop as *mut _ as *mut c_void,
                    &mut mg_i as *mut _ as *mut c_void,
                    &mut ntop_i as *mut _ as *mut c_void,
                    &mut itk_i as *mut _ as *mut c_void,
                    &mut kp_i as *mut _ as *mut c_void,
                    &mut m_i2 as *mut _ as *mut c_void,
                ],
            )?;
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_mla_paged_attn_at(
        &self,
        layer: &LayerDevHandles,
        qa_dev: CUdeviceptr,
        ctx_dev: CUdeviceptr,
        bt_or_rings_dev: CUdeviceptr,
        seq_lens_dev: CUdeviceptr,
        m: usize,
        max_seq_len: usize,
        use_sparse: bool,
    ) -> Result<(), String> {
        let kv_q8 = i32::from(matches!(self.kv_pool.dtype, KvDtype::Q8));
        let fp16_r = self.fp16_round_flag();
        let split_kv = if use_sparse {
            (self.cfg.idx_topk / 256).clamp(1, HY4G_SPLIT_KV_MAX)
        } else if layer.is_swa {
            (max_seq_len.min(self.cfg.sliding_window) / 256).clamp(1, 4)
        } else {
            (max_seq_len / 512).clamp(1, HY4G_SPLIT_KV_MAX)
        };
        let (mut pqa, mut pcache, mut psinks, mut pctx, mut pacc, mut pm, mut pl, mut pbt, mut psl) = (
            qa_dev,
            layer.kv_cache_ptr,
            layer.sinks_ptr,
            ctx_dev,
            self.d_attn_part_acc.as_device_ptr(),
            self.d_attn_part_m.as_device_ptr(),
            self.d_attn_part_l.as_device_ptr(),
            bt_or_rings_dev,
            seq_lens_dev,
        );
        let (mut mb_i, mut bs_i, mut kvq8_i, mut fpr_i, mut nh_i, mut m_i, mut skv_i) = (
            if layer.is_swa {
                1i32
            } else {
                self.kv_pool.max_dsa_blocks as i32
            },
            KV_BLOCK_SIZE as i32,
            kv_q8,
            fp16_r,
            layer.nh as i32,
            m as i32,
            split_kv as i32,
        );
        let grid_h = div_ceil_u32(layer.nh, 16);
        if use_sparse {
            let n_top = (self.cfg.idx_topk / self.cfg.idx_kpool)
                .saturating_sub(1)
                .max(1);
            let (mut ptop, mut ntop_i, mut itk_i, mut kp_i) = (
                self.d_idx_top_g.as_device_ptr(),
                n_top as i32,
                self.cfg.idx_topk as i32,
                self.cfg.idx_kpool as i32,
            );
            // SAFETY: qa, cache, sinks, ctx, partial accumulators, block_tables, seq_lens, and top_g cover m tokens.
            unsafe {
                self.kernels.k_mla_paged_attn_sparse_tc_split.launch(
                    (grid_h, split_kv as u32, m as u32),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut pqa as *mut _ as *mut c_void,
                        &mut pcache as *mut _ as *mut c_void,
                        &mut psinks as *mut _ as *mut c_void,
                        &mut pctx as *mut _ as *mut c_void,
                        &mut pacc as *mut _ as *mut c_void,
                        &mut pm as *mut _ as *mut c_void,
                        &mut pl as *mut _ as *mut c_void,
                        &mut pbt as *mut _ as *mut c_void,
                        &mut psl as *mut _ as *mut c_void,
                        &mut ptop as *mut _ as *mut c_void,
                        &mut mb_i as *mut _ as *mut c_void,
                        &mut bs_i as *mut _ as *mut c_void,
                        &mut ntop_i as *mut _ as *mut c_void,
                        &mut itk_i as *mut _ as *mut c_void,
                        &mut kp_i as *mut _ as *mut c_void,
                        &mut kvq8_i as *mut _ as *mut c_void,
                        &mut fpr_i as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut skv_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
        } else if layer.is_swa {
            self.kernels.gguf.mla_swa_attn_tc_split(
                qa_dev,
                layer.kv_cache_ptr,
                layer.sinks_ptr,
                ctx_dev,
                self.d_attn_part_acc.as_device_ptr(),
                self.d_attn_part_m.as_device_ptr(),
                self.d_attn_part_l.as_device_ptr(),
                bt_or_rings_dev,
                seq_lens_dev,
                self.cfg.sliding_window,
                self.swa_ring_cap,
                matches!(self.kv_pool.dtype, KvDtype::Q8),
                self.prec.fp16_act,
                layer.nh,
                m,
                split_kv,
                &self.stream,
            )?;
        } else {
            let (mut swa_i, mut win_i) = (0i32, self.cfg.sliding_window as i32);
            // SAFETY: qa, cache, sinks, ctx, partial accumulators, block_tables, and seq_lens cover m tokens.
            unsafe {
                self.kernels.k_mla_paged_attn_tc_split.launch(
                    (grid_h, split_kv as u32, m as u32),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut pqa as *mut _ as *mut c_void,
                        &mut pcache as *mut _ as *mut c_void,
                        &mut psinks as *mut _ as *mut c_void,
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
                        &mut kvq8_i as *mut _ as *mut c_void,
                        &mut fpr_i as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut skv_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }
        if split_kv > 1 {
            // SAFETY: partial buffers hold split_kv partitions for m x nh heads.
            unsafe {
                self.kernels.k_mla_paged_attn_tc_reduce.launch(
                    (layer.nh as u32, m as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut pacc as *mut _ as *mut c_void,
                        &mut pm as *mut _ as *mut c_void,
                        &mut pl as *mut _ as *mut c_void,
                        &mut pctx as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut skv_i as *mut _ as *mut c_void,
                        &mut fpr_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn launch_engram_layer(
        &mut self,
        il: usize,
        x_dev: CUdeviceptr,
        positions: &[i32],
        tok_histories: &[&[i32]],
    ) -> Result<(), String> {
        let Some(eng_dev) = self.layers[il].engram else {
            return Ok(());
        };
        let (Some(ref reader), Some(ref ecfg)) = (&self.engram, &self.cfg.engram) else {
            return Ok(());
        };
        let t0 = Instant::now();
        let m = positions.len();
        let n_cols = ecfg.n_cols;
        let ple_dim = self.cfg.ple_dim;
        let ple_w = n_cols * ple_dim;
        let need_cols = m * n_cols;

        self.scratch_eng_row_ids.resize(need_cols, 0u64);
        self.scratch_eng_valid_u8.resize(need_cols, 0u8);
        for (ti, (&pos, &hist)) in positions.iter().zip(tok_histories.iter()).enumerate() {
            let p = pos.max(0) as usize;
            let row_slice = &mut self.scratch_eng_row_ids[ti * n_cols..(ti + 1) * n_cols];
            let val_slice = &mut self.scratch_eng_valid_u8[ti * n_cols..(ti + 1) * n_cols];
            engram_hash(ecfg, eng_dev.mod_idx, hist, p, p + 1, row_slice, val_slice);
        }

        {
            // SAFETY: h_eng_raw holds sub * ple_w f32s and h_eng_valid holds >= sub * n_cols u8 bytes in disjoint pinned buffers.
            let (raw_f32, valid_u8) = unsafe {
                (
                    core::slice::from_raw_parts_mut(
                        self.h_eng_raw.as_mut_ptr() as *mut f32,
                        m * ple_w,
                    ),
                    core::slice::from_raw_parts_mut(self.h_eng_valid.as_mut_ptr(), need_cols),
                )
            };
            if let Some(ref mut cache) = self.engram_cache {
                cache.fetch_dequant_f32(
                    reader,
                    &self.scratch_eng_row_ids[..need_cols],
                    &self.scratch_eng_valid_u8[..need_cols],
                    raw_f32,
                )?;
            } else {
                reader.fetch_dequant_f32(
                    &self.scratch_eng_row_ids[..need_cols],
                    &self.scratch_eng_valid_u8[..need_cols],
                    raw_f32,
                )?;
            }
            valid_u8.copy_from_slice(&self.scratch_eng_valid_u8[..need_cols]);
            self.d_eng_raw.upload_at_async(0, raw_f32, &self.stream)?;
            self.d_eng_valid
                .upload_at_async(0, valid_u8, &self.stream)?;
        }

        self.kernels.gguf.engram_rows(
            self.d_eng_raw.as_device_ptr(),
            eng_dev.lookup_norm_ptr,
            self.d_eng_valid.as_device_ptr(),
            self.d_eng_er.as_device_ptr(),
            m,
            n_cols,
            ple_dim,
            &self.stream,
        )?;
        self.launch_linear_f32(
            &eng_dev.kv,
            self.d_eng_er.as_device_ptr(),
            None,
            false,
            self.d_eng_kv.as_device_ptr(),
            m,
            &self.stream,
        )?;
        self.kernels.gguf.engram_apply(
            x_dev,
            self.d_eng_kv.as_device_ptr(),
            eng_dev.kv_b_ptr,
            eng_dev.gate_ptr,
            eng_dev.pre_gamma_ptr,
            eng_dev.hc_scale_ptr,
            self.d_eng_valid.as_device_ptr(),
            m,
            self.cfg.hidden,
            n_cols,
            &self.stream,
        )?;
        let us = t0.elapsed().as_micros() as u64;
        self.last_profile.engram_us = self.last_profile.engram_us.saturating_add(us);
        self.telemetry.engram_us = self.telemetry.engram_us.saturating_add(us);
        Ok(())
    }

    pub(super) fn launch_ortho_proj_layer(
        &self,
        il: usize,
        x_dev: CUdeviceptr,
        m: usize,
    ) -> Result<(), String> {
        if !self.batch_has_nonzero_proj_scale {
            return Ok(());
        }
        let Some(ref layer_proj) = self.ortho_layers[il] else {
            return Ok(());
        };
        self.kernels.ortho.apply_layer_f32(
            x_dev,
            layer_proj,
            self.d_proj_scales.as_device_ptr(),
            m,
            self.cfg.hc_mult,
            self.ortho_half_space,
            &self.stream,
        )
    }

    pub(super) fn launch_layer_dense_ffn(
        &self,
        il: usize,
        x_dev: CUdeviceptr,
        m: usize,
    ) -> Result<(), String> {
        let layer = self.layers[il];
        let (Some(dg), Some(du), Some(dd)) = (layer.dense_gate, layer.dense_up, layer.dense_down)
        else {
            return Err(format!("missing dense FFN handles at layer {il}"));
        };
        self.launch_hc_pre(
            &layer.mlp_hc,
            x_dev,
            2 * self.cfg.hc_mult,
            self.d_cur.as_device_ptr(),
            self.d_post.as_device_ptr(),
            m,
        )?;
        let cur_q8_opt = if (m < HY4G_CUBLAS_MIN_M || self.cublas.is_none())
            && (needs_q8_1_linear(dg.ty) || needs_q8_1_linear(du.ty))
        {
            self.kernels.gguf.quantize_q8_1(
                self.d_cur.as_device_ptr(),
                self.d_q8_act.as_device_ptr(),
                m,
                self.cfg.hidden,
                &self.stream,
            )?;
            Some(self.d_q8_act.as_device_ptr())
        } else {
            None
        };
        self.launch_linear_f32(
            &dg,
            self.d_cur.as_device_ptr(),
            cur_q8_opt,
            false,
            self.d_mlp_g.as_device_ptr(),
            m,
            &self.stream,
        )?;
        let cur_f16_ready = m >= HY4G_CUBLAS_MIN_M
            && self.cublas.is_some()
            && dg.rows.saturating_mul(dg.cols) <= self.max_w_f16_elems;
        self.launch_linear_f32(
            &du,
            self.d_cur.as_device_ptr(),
            cur_q8_opt,
            cur_f16_ready,
            self.d_mlp_u.as_device_ptr(),
            m,
            &self.stream,
        )?;
        self.kernels.gguf.swiglu_unclamped(
            self.d_mlp_g.as_device_ptr(),
            self.d_mlp_u.as_device_ptr(),
            self.d_mlp_g.as_device_ptr(),
            m * self.cfg.ff_dense,
            &self.stream,
        )?;
        self.launch_linear_f32(
            &dd,
            self.d_mlp_g.as_device_ptr(),
            None,
            false,
            self.d_mlp_h.as_device_ptr(),
            m,
            &self.stream,
        )?;
        self.launch_hc_post(
            self.d_mlp_h.as_device_ptr(),
            0,
            layer.post_ffw_norm_ptr,
            x_dev,
            self.d_post.as_device_ptr(),
            m,
        )
    }

    pub(super) fn launch_layer_moe_part_a_gpu(
        &self,
        il: usize,
        x_dev: CUdeviceptr,
        m: usize,
        steer_bias_ptr: CUdeviceptr,
        steer_strength: f32,
    ) -> Result<(), String> {
        let layer = self.layers[il];
        let (Some(rg), Some(rd), Some(sg), Some(su)) = (
            layer.router_gate,
            layer.routed_down,
            layer.sh_gate,
            layer.sh_up,
        ) else {
            return Err(format!("missing LatentMoE Part-A handles at layer {il}"));
        };
        let top_k = self.cfg.top_k;
        let ne = self.cfg.n_experts;
        self.launch_hc_pre(
            &layer.mlp_hc,
            x_dev,
            2 * self.cfg.hc_mult,
            self.d_cur.as_device_ptr(),
            self.d_post.as_device_ptr(),
            m,
        )?;
        let cur_q8_opt = if (m < HY4G_CUBLAS_MIN_M || self.cublas.is_none())
            && (needs_q8_1_linear(rg.ty)
                || needs_q8_1_linear(rd.ty)
                || needs_q8_1_linear(sg.ty)
                || needs_q8_1_linear(su.ty))
        {
            self.kernels.gguf.quantize_q8_1(
                self.d_cur.as_device_ptr(),
                self.d_q8_act.as_device_ptr(),
                m,
                self.cfg.hidden,
                &self.stream,
            )?;
            Some(self.d_q8_act.as_device_ptr())
        } else {
            None
        };
        self.launch_linear_f32(
            &rg,
            self.d_cur.as_device_ptr(),
            cur_q8_opt,
            false,
            self.d_router_logits.as_device_ptr(),
            m,
            &self.stream,
        )?;
        let cur_f16_ready = m >= HY4G_CUBLAS_MIN_M
            && self.cublas.is_some()
            && rg.rows.saturating_mul(rg.cols) <= self.max_w_f16_elems;
        self.kernels.gguf.router_topk_warp(
            self.d_router_logits.as_device_ptr(),
            layer.router_bias_ptr,
            steer_bias_ptr,
            steer_strength,
            self.d_eids.as_device_ptr(),
            self.d_ew.as_device_ptr(),
            ne,
            top_k,
            self.cfg.routed_scale,
            m,
            &self.stream,
        )?;
        self.launch_linear_f32(
            &rd,
            self.d_cur.as_device_ptr(),
            cur_q8_opt,
            cur_f16_ready,
            self.d_z_in.as_device_ptr(),
            m,
            &self.stream,
        )
    }

    pub(super) fn launch_layer_moe_d2h_async(&mut self, m: usize) -> Result<(), String> {
        let n_pairs = m * self.cfg.top_k;
        let lat = self.cfg.latent_dim;
        self.ev_router_ready.record(&self.stream)?;
        self.stream_d2h.wait_event(&self.ev_router_ready)?;
        // SAFETY: disjoint pinned staging buffers hold >= max_chunk * top_k and max_chunk * latent_dim elements.
        let (eids_h, ew_h, zin_h) = unsafe {
            (
                core::slice::from_raw_parts_mut(
                    self.h_eids.as_mut_ptr() as *mut i32,
                    n_pairs,
                ),
                core::slice::from_raw_parts_mut(self.h_ew.as_mut_ptr() as *mut f32, n_pairs),
                core::slice::from_raw_parts_mut(
                    self.h_z_in.as_mut_ptr() as *mut f32,
                    m * lat,
                ),
            )
        };
        self.d_eids
            .download_at_async(0, eids_h, &self.stream_d2h)?;
        self.d_ew.download_at_async(0, ew_h, &self.stream_d2h)?;
        self.d_z_in
            .download_at_async(0, zin_h, &self.stream_d2h)?;
        self.ev_d2h_done.record(&self.stream_d2h)
    }

    pub(super) fn launch_layer_moe_part_b_shared_gpu(
        &self,
        il: usize,
        m: usize,
    ) -> Result<(), String> {
        let layer = self.layers[il];
        let (Some(rg), Some(rd), Some(sg), Some(su), Some(sd)) = (
            layer.router_gate,
            layer.routed_down,
            layer.sh_gate,
            layer.sh_up,
            layer.sh_down,
        ) else {
            return Err(format!("missing LatentMoE Part-B handles at layer {il}"));
        };
        let lat = self.cfg.latent_dim;
        let cur_q8_opt = if (m < HY4G_CUBLAS_MIN_M || self.cublas.is_none())
            && (needs_q8_1_linear(rg.ty)
                || needs_q8_1_linear(rd.ty)
                || needs_q8_1_linear(sg.ty)
                || needs_q8_1_linear(su.ty))
        {
            Some(self.d_q8_act.as_device_ptr())
        } else {
            None
        };
        let cur_f16_ready = m >= HY4G_CUBLAS_MIN_M
            && self.cublas.is_some()
            && rg.rows.saturating_mul(rg.cols) <= self.max_w_f16_elems;
        self.launch_linear_f32(
            &sg,
            self.d_cur.as_device_ptr(),
            cur_q8_opt,
            cur_f16_ready,
            self.d_mlp_g.as_device_ptr(),
            m,
            &self.stream,
        )?;
        self.launch_linear_f32(
            &su,
            self.d_cur.as_device_ptr(),
            cur_q8_opt,
            cur_f16_ready,
            self.d_mlp_u.as_device_ptr(),
            m,
            &self.stream,
        )?;
        self.kernels.gguf.swiglu_unclamped(
            self.d_mlp_g.as_device_ptr(),
            self.d_mlp_u.as_device_ptr(),
            self.d_mlp_g.as_device_ptr(),
            m * lat,
            &self.stream,
        )?;
        self.launch_linear_f32(
            &sd,
            self.d_mlp_g.as_device_ptr(),
            None,
            false,
            self.d_mlp_h.as_device_ptr(),
            m,
            &self.stream,
        )
    }

    pub(super) fn launch_layer_moe_part_c_gpu(
        &self,
        il: usize,
        x_dev: CUdeviceptr,
        m: usize,
    ) -> Result<(), String> {
        let layer = self.layers[il];
        let Some(ru) = layer.routed_up else {
            return Err(format!("missing LatentMoE Part-C routed_up at layer {il}"));
        };
        self.launch_linear_f32(
            &ru,
            self.d_z_out.as_device_ptr(),
            None,
            false,
            self.d_cur.as_device_ptr(),
            m,
            &self.stream,
        )?;
        self.launch_hc_post(
            self.d_cur.as_device_ptr(),
            self.d_mlp_h.as_device_ptr(),
            layer.post_ffw_norm_ptr,
            x_dev,
            self.d_post.as_device_ptr(),
            m,
        )
    }

    pub(super) fn finish_layer_moe_routed_host(
        &mut self,
        il: usize,
        ml: usize,
        m: usize,
    ) -> Result<(), String> {
        let top_k = self.cfg.top_k;
        let lat = self.cfg.latent_dim;
        let ffe = self.cfg.ff_exp;
        let ne = self.cfg.n_experts;
        let n_pairs = m * top_k;

        self.ev_d2h_done.synchronize()?;

        let use_tc_moe = m >= HY4G_CUBLAS_MIN_M
            && self.cublas.is_some()
            && (lat & 3) == 0
            && ffe.saturating_mul(lat) <= self.max_w_f16_elems;

        self.scratch_gpu_counts[..ne].fill(0);
        self.scratch_miss_counts[..ne].fill(0);
        self.scratch_pcie_mask[..ne].fill(0);
        self.scratch_gpu_eids.clear();
        self.scratch_miss_eids.clear();
        self.scratch_miss_ranked.clear();
        self.scratch_pcie_eids.clear();
        self.scratch_pcie_offsets.clear();
        self.scratch_pcie_counts.clear();
        self.scratch_cpu_eids[..n_pairs].fill(-1i32);
        self.scratch_cpu_ew[..n_pairs].fill(0.0f32);

        let mut gpu_hit_count = 0usize;
        let mut cpu_miss_count = 0usize;
        {
            // SAFETY: ev_d2h_done synchronized; h_eids and h_ew cover n_pairs elements.
            let (eids_h, ew_h) = unsafe {
                (
                    core::slice::from_raw_parts(self.h_eids.as_ptr() as *const i32, n_pairs),
                    core::slice::from_raw_parts(self.h_ew.as_ptr() as *const f32, n_pairs),
                )
            };
            for p in 0..n_pairs {
                let eid_i = eids_h[p];
                if eid_i < 0 || (eid_i as usize) >= ne {
                    continue;
                }
                let eid = eid_i as usize;
                let cnt_idx = ml * ne + eid;
                self.expert_counts[cnt_idx] = self.expert_counts[cnt_idx].saturating_add(1);
                if self.vcache.get(ml, eid).is_some() {
                    self.vcache.record_access(ml, eid, true);
                    gpu_hit_count += 1;
                    self.scratch_gpu_counts[eid] += 1;
                } else {
                    self.vcache.record_access(ml, eid, false);
                    cpu_miss_count += 1;
                    self.scratch_cpu_eids[p] = eid_i;
                    self.scratch_cpu_ew[p] = ew_h[p];
                    if self.scratch_miss_counts[eid] == 0 {
                        self.scratch_miss_eids.push(eid);
                    }
                    self.scratch_miss_counts[eid] += 1;
                }
            }
        }

        self.last_profile.vram_hits = self
            .last_profile
            .vram_hits
            .saturating_add(gpu_hit_count as u64);
        self.last_profile.cpu_misses = self
            .last_profile
            .cpu_misses
            .saturating_add(cpu_miss_count as u64);
        self.telemetry.vcache_hits = self
            .telemetry
            .vcache_hits
            .saturating_add(gpu_hit_count as u64);
        self.telemetry.vcache_misses = self
            .telemetry
            .vcache_misses
            .saturating_add(cpu_miss_count as u64);

        let mut total_vram_pairs = 0usize;
        for eid in 0..ne {
            let cnt = self.scratch_gpu_counts[eid];
            if cnt > 0 {
                self.scratch_gpu_eids.push(eid);
                self.scratch_gpu_offsets[eid] = total_vram_pairs;
                self.scratch_gpu_cursor[eid] = total_vram_pairs;
                total_vram_pairs += cnt;
            }
        }

        let can_pcie_stream = use_tc_moe
            && m >= 64
            && self.zone_a_arena.is_some()
            && self.d_pcie_stage[0].is_some()
            && self.d_pcie_stage[1].is_some()
            && self.h_pcie_stage[0].is_some()
            && self.h_pcie_stage[1].is_some();

        let mut total_pcie_pairs = 0usize;
        if can_pcie_stream && cpu_miss_count > 0 {
            let mut zone_a_miss_pairs = 0usize;
            for &eid in &self.scratch_miss_eids {
                if self.zone_a_experts[ml * ne + eid].is_some() {
                    let c = self.scratch_miss_counts[eid];
                    zone_a_miss_pairs += c;
                    if c >= 16 {
                        self.scratch_miss_ranked.push((c, eid));
                    }
                }
            }
            self.scratch_miss_ranked
                .sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let target_pcie_pairs = (zone_a_miss_pairs * 42) / 100;
            let max_pcie_exps = (self.scratch_miss_eids.len() / 2).max(1);
            let mut cursor_off = total_vram_pairs;
            for &(cnt, eid) in &self.scratch_miss_ranked {
                if self.scratch_pcie_eids.len() >= max_pcie_exps
                    || total_pcie_pairs >= target_pcie_pairs
                {
                    break;
                }
                self.scratch_pcie_mask[eid] = 1;
                self.scratch_pcie_eids.push(eid);
                self.scratch_pcie_offsets.push(cursor_off);
                self.scratch_pcie_counts.push(cnt);
                self.scratch_gpu_cursor[eid] = cursor_off;
                cursor_off += cnt;
                total_pcie_pairs += cnt;
            }
        }

        let total_gpu_all_pairs = total_vram_pairs + total_pcie_pairs;
        if total_gpu_all_pairs > 0 {
            // SAFETY: ev_d2h_done synchronized; h_eids and h_ew cover n_pairs elements.
            let (eids_h, ew_h) = unsafe {
                (
                    core::slice::from_raw_parts(self.h_eids.as_ptr() as *const i32, n_pairs),
                    core::slice::from_raw_parts(self.h_ew.as_ptr() as *const f32, n_pairs),
                )
            };
            for tok in 0..m {
                for slot in 0..top_k {
                    let p = tok * top_k + slot;
                    let eid_i = eids_h[p];
                    if eid_i < 0 || (eid_i as usize) >= ne {
                        continue;
                    }
                    let eid = eid_i as usize;
                    if self.scratch_gpu_counts[eid] > 0 {
                        let dst_i = self.scratch_gpu_cursor[eid];
                        self.scratch_gpu_cursor[eid] = dst_i + 1;
                        self.scratch_gpu_tok_idx[dst_i] = tok as i32;
                        self.scratch_gpu_tok_w[dst_i] = ew_h[p];
                        self.scratch_gpu_pair_idx[dst_i] = p;
                    } else if self.scratch_pcie_mask[eid] != 0 {
                        let dst_i = self.scratch_gpu_cursor[eid];
                        self.scratch_gpu_cursor[eid] = dst_i + 1;
                        self.scratch_gpu_tok_idx[dst_i] = tok as i32;
                        self.scratch_gpu_tok_w[dst_i] = ew_h[p];
                        self.scratch_cpu_eids[p] = -1i32;
                        self.scratch_cpu_ew[p] = 0.0f32;
                    }
                }
            }
        }

        let rem_cpu_miss_count = cpu_miss_count.saturating_sub(total_pcie_pairs);
        let t_gpu_moe = Instant::now();
        self.launch_zero_f32(self.d_z_out.as_device_ptr(), m * lat, &self.stream)?;

        if use_tc_moe {
            if total_gpu_all_pairs > 0 {
                // SAFETY: disjoint pinned buffers h_gpu_tok_idx and h_gpu_tok_w hold >= max_chunk * top_k elements.
                let (idx_h, w_h) = unsafe {
                    (
                        core::slice::from_raw_parts_mut(
                            self.h_gpu_tok_idx.as_mut_ptr() as *mut i32,
                            total_gpu_all_pairs,
                        ),
                        core::slice::from_raw_parts_mut(
                            self.h_gpu_tok_w.as_mut_ptr() as *mut f32,
                            total_gpu_all_pairs,
                        ),
                    )
                };
                idx_h.copy_from_slice(&self.scratch_gpu_tok_idx[..total_gpu_all_pairs]);
                w_h.copy_from_slice(&self.scratch_gpu_tok_w[..total_gpu_all_pairs]);
                self.d_gpu_tok_idx
                    .upload_at_async(0, idx_h, &self.stream)?;
                self.d_gpu_tok_w.upload_at_async(0, w_h, &self.stream)?;
            }

            let n_pcie = self.scratch_pcie_eids.len();
            if n_pcie > 0 {
                let cpu_us = self.exec_tc_pcie_and_cpu_overlap(il, ml, m, rem_cpu_miss_count)?;
                let gpu_us = t_gpu_moe.elapsed().as_micros() as u64;
                self.last_profile.cpu_moe_us = self.last_profile.cpu_moe_us.saturating_add(cpu_us);
                self.last_profile.gpu_moe_us = self.last_profile.gpu_moe_us.saturating_add(gpu_us);
                self.telemetry.cpu_moe_us = self.telemetry.cpu_moe_us.saturating_add(cpu_us);
                self.telemetry.gpu_trunk_us = self.telemetry.gpu_trunk_us.saturating_add(gpu_us);
            } else {
                let n_vram = self.scratch_gpu_eids.len();
                for gi in 0..n_vram {
                    let eid = self.scratch_gpu_eids[gi];
                    let Some(loc) = self.vcache.get(ml, eid) else {
                        continue;
                    };
                    let mg = self.scratch_gpu_counts[eid];
                    let p_off = self.scratch_gpu_offsets[eid];
                    self.launch_moe_expert_tc(
                        loc.gate_ptr,
                        loc.gate_dt,
                        loc.up_ptr,
                        loc.up_dt,
                        loc.down_ptr,
                        loc.down_dt,
                        loc.is_soa16,
                        false,
                        mg,
                        p_off,
                    )?;
                }
                let t_cpu_moe = Instant::now();
                if rem_cpu_miss_count > 0 {
                    self.eval_cpu_moe_misses(il, ml, m)?;
                    self.upload_and_add_z_cpu(m)?;
                }
                let cpu_us = t_cpu_moe.elapsed().as_micros() as u64;
                let gpu_us = t_gpu_moe.elapsed().as_micros() as u64;
                self.last_profile.cpu_moe_us = self.last_profile.cpu_moe_us.saturating_add(cpu_us);
                self.last_profile.gpu_moe_us = self.last_profile.gpu_moe_us.saturating_add(gpu_us);
                self.telemetry.cpu_moe_us = self.telemetry.cpu_moe_us.saturating_add(cpu_us);
                self.telemetry.gpu_trunk_us = self.telemetry.gpu_trunk_us.saturating_add(gpu_us);
            }
        } else {
            if total_vram_pairs > 0 {
                self.launch_grouped_vram_moe(ml, m)?;
            }
            let t_cpu_moe = Instant::now();
            if rem_cpu_miss_count > 0 {
                self.eval_cpu_moe_misses(il, ml, m)?;
                self.upload_and_add_z_cpu(m)?;
            }
            let cpu_us = t_cpu_moe.elapsed().as_micros() as u64;
            let gpu_us = t_gpu_moe.elapsed().as_micros() as u64;
            self.last_profile.cpu_moe_us = self.last_profile.cpu_moe_us.saturating_add(cpu_us);
            self.last_profile.gpu_moe_us = self.last_profile.gpu_moe_us.saturating_add(gpu_us);
            self.telemetry.cpu_moe_us = self.telemetry.cpu_moe_us.saturating_add(cpu_us);
            self.telemetry.gpu_trunk_us = self.telemetry.gpu_trunk_us.saturating_add(gpu_us);
        }
        Ok(())
    }

    pub(super) fn promote_missed_experts_if_enabled(
        &mut self,
        il: usize,
        ml: usize,
    ) -> Result<(), String> {
        if !self.deterministic
            && self.vcache.dynamic_count > 0
            && !self.scratch_miss_eids.is_empty()
        {
            let eids = self.scratch_miss_eids.clone();
            self.try_promote_missed_experts(il, ml, &eids)?;
        }
        Ok(())
    }

    pub(super) fn launch_layer_moe_ffn(
        &mut self,
        il: usize,
        x_dev: CUdeviceptr,
        m: usize,
    ) -> Result<(), String> {
        let layer = self.layers[il];
        let (Some(ml), Some(rg), Some(rd), Some(ru), Some(sg), Some(su), Some(sd)) = (
            layer.moe_layer_idx,
            layer.router_gate,
            layer.routed_down,
            layer.routed_up,
            layer.sh_gate,
            layer.sh_up,
            layer.sh_down,
        ) else {
            return Err(format!("missing LatentMoE handles at layer {il}"));
        };

        let hc_d = self.cfg.hc_mult * self.cfg.hidden;
        let sub_cap = HY4G_MAX_BATCH.min(self.max_chunk);
        let top_k = self.cfg.top_k;
        let lat = self.cfg.latent_dim;
        let ne = self.cfg.n_experts;

        let (steer_bias_ptr, steer_strength) = if self.batch_has_nonzero_steer {
            if let Some(ref sb) = self.d_steer_bias {
                let off = (ml * ne * 4) as u64;
                let s = self
                    .batch_steer_strengths
                    .first()
                    .copied()
                    .unwrap_or(self.default_steer_strength);
                (sb.as_device_ptr() + off, s)
            } else {
                (0u64, 0.0f32)
            }
        } else {
            (0u64, 0.0f32)
        };

        let shared_done_pre = m <= sub_cap;
        if shared_done_pre {
            self.launch_layer_moe_part_a_gpu(il, x_dev, m, steer_bias_ptr, steer_strength)?;
            self.launch_layer_moe_d2h_async(m)?;
            self.launch_layer_moe_part_b_shared_gpu(il, m)?;
        } else {
            let mut sub0 = 0usize;
            while sub0 < m {
                let sub1 = (sub0 + sub_cap).min(m);
                let sm = sub1 - sub0;
                let x_sub = x_dev + (sub0 * hc_d * 4) as u64;
                self.launch_hc_pre(
                    &layer.mlp_hc,
                    x_sub,
                    2 * self.cfg.hc_mult,
                    self.d_cur.as_device_ptr(),
                    self.d_post.as_device_ptr(),
                    sm,
                )?;
                let cur_q8_opt = if (sm < HY4G_CUBLAS_MIN_M || self.cublas.is_none())
                    && (needs_q8_1_linear(rg.ty) || needs_q8_1_linear(rd.ty))
                {
                    self.kernels.gguf.quantize_q8_1(
                        self.d_cur.as_device_ptr(),
                        self.d_q8_act.as_device_ptr(),
                        sm,
                        self.cfg.hidden,
                        &self.stream,
                    )?;
                    Some(self.d_q8_act.as_device_ptr())
                } else {
                    None
                };
                self.launch_linear_f32(
                    &rg,
                    self.d_cur.as_device_ptr(),
                    cur_q8_opt,
                    false,
                    self.d_router_logits.as_device_ptr(),
                    sm,
                    &self.stream,
                )?;
                let cur_f16_ready = sm >= HY4G_CUBLAS_MIN_M
                    && self.cublas.is_some()
                    && rg.rows.saturating_mul(rg.cols) <= self.max_w_f16_elems;
                let eids_byte_off = sub0 * top_k * 4;
                let zin_byte_off = sub0 * lat * 4;
                self.kernels.gguf.router_topk_warp(
                    self.d_router_logits.as_device_ptr(),
                    layer.router_bias_ptr,
                    steer_bias_ptr,
                    steer_strength,
                    self.d_eids.as_device_ptr() + eids_byte_off as u64,
                    self.d_ew.as_device_ptr() + eids_byte_off as u64,
                    ne,
                    top_k,
                    self.cfg.routed_scale,
                    sm,
                    &self.stream,
                )?;
                self.launch_linear_f32(
                    &rd,
                    self.d_cur.as_device_ptr(),
                    cur_q8_opt,
                    cur_f16_ready,
                    self.d_z_in.as_device_ptr() + zin_byte_off as u64,
                    sm,
                    &self.stream,
                )?;
                self.ev_router_ready.record(&self.stream)?;
                self.stream_d2h.wait_event(&self.ev_router_ready)?;
                {
                    // SAFETY: disjoint pinned slices for sub0..sub1 stay within max_chunk allocations.
                    let (eids_h, ew_h, zin_h) = unsafe {
                        (
                            core::slice::from_raw_parts_mut(
                                (self.h_eids.as_mut_ptr() as *mut i32).add(sub0 * top_k),
                                sm * top_k,
                            ),
                            core::slice::from_raw_parts_mut(
                                (self.h_ew.as_mut_ptr() as *mut f32).add(sub0 * top_k),
                                sm * top_k,
                            ),
                            core::slice::from_raw_parts_mut(
                                (self.h_z_in.as_mut_ptr() as *mut f32).add(sub0 * lat),
                                sm * lat,
                            ),
                        )
                    };
                    self.d_eids
                        .download_at_async(eids_byte_off, eids_h, &self.stream_d2h)?;
                    self.d_ew
                        .download_at_async(eids_byte_off, ew_h, &self.stream_d2h)?;
                    self.d_z_in
                        .download_at_async(zin_byte_off, zin_h, &self.stream_d2h)?;
                }
                sub0 = sub1;
            }
            self.ev_d2h_done.record(&self.stream_d2h)?;
        }

        self.finish_layer_moe_routed_host(il, ml, m)?;

        if shared_done_pre {
            self.launch_layer_moe_part_c_gpu(il, x_dev, m)?;
        } else {
            let mut sub0 = 0usize;
            while sub0 < m {
                let sub1 = (sub0 + sub_cap).min(m);
                let sm = sub1 - sub0;
                let x_sub = x_dev + (sub0 * hc_d * 4) as u64;
                self.launch_hc_pre(
                    &layer.mlp_hc,
                    x_sub,
                    2 * self.cfg.hc_mult,
                    self.d_cur.as_device_ptr(),
                    self.d_post.as_device_ptr(),
                    sm,
                )?;
                let cur_q8_opt = if (sm < HY4G_CUBLAS_MIN_M || self.cublas.is_none())
                    && (needs_q8_1_linear(sg.ty) || needs_q8_1_linear(su.ty))
                {
                    self.kernels.gguf.quantize_q8_1(
                        self.d_cur.as_device_ptr(),
                        self.d_q8_act.as_device_ptr(),
                        sm,
                        self.cfg.hidden,
                        &self.stream,
                    )?;
                    Some(self.d_q8_act.as_device_ptr())
                } else {
                    None
                };
                self.launch_linear_f32(
                    &sg,
                    self.d_cur.as_device_ptr(),
                    cur_q8_opt,
                    false,
                    self.d_mlp_g.as_device_ptr(),
                    sm,
                    &self.stream,
                )?;
                let cur_f16_ready = sm >= HY4G_CUBLAS_MIN_M
                    && self.cublas.is_some()
                    && sg.rows.saturating_mul(sg.cols) <= self.max_w_f16_elems;
                self.launch_linear_f32(
                    &su,
                    self.d_cur.as_device_ptr(),
                    cur_q8_opt,
                    cur_f16_ready,
                    self.d_mlp_u.as_device_ptr(),
                    sm,
                    &self.stream,
                )?;
                self.kernels.gguf.swiglu_unclamped(
                    self.d_mlp_g.as_device_ptr(),
                    self.d_mlp_u.as_device_ptr(),
                    self.d_mlp_g.as_device_ptr(),
                    sm * lat,
                    &self.stream,
                )?;
                self.launch_linear_f32(
                    &sd,
                    self.d_mlp_g.as_device_ptr(),
                    None,
                    false,
                    self.d_mlp_h.as_device_ptr(),
                    sm,
                    &self.stream,
                )?;
                self.launch_linear_f32(
                    &ru,
                    self.d_z_out.as_device_ptr() + (sub0 * lat * 4) as u64,
                    None,
                    false,
                    self.d_cur.as_device_ptr(),
                    sm,
                    &self.stream,
                )?;
                self.launch_hc_post(
                    self.d_cur.as_device_ptr(),
                    self.d_mlp_h.as_device_ptr(),
                    layer.post_ffw_norm_ptr,
                    x_sub,
                    self.d_post.as_device_ptr(),
                    sm,
                )?;
                sub0 = sub1;
            }
        }

        self.promote_missed_experts_if_enabled(il, ml)
    }

    fn upload_and_add_z_cpu(&self, m: usize) -> Result<(), String> {
        let nelems = m * self.cfg.latent_dim;
        {
            // SAFETY: h_z_cpu covers max_chunk * latent_dim >= nelems f32s.
            let zcpu_ro = unsafe {
                core::slice::from_raw_parts(self.h_z_cpu.as_ptr() as *const f32, nelems)
            };
            self.d_z_cpu
                .upload_at_async(0, zcpu_ro, &self.stream_d2h)?;
        }
        self.ev_zcpu_ready.record(&self.stream_d2h)?;
        self.stream.wait_event(&self.ev_zcpu_ready)?;
        self.launch_add_vec_f32(
            self.d_z_out.as_device_ptr(),
            self.d_z_cpu.as_device_ptr(),
            nelems,
            &self.stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_moe_expert_tc(
        &self,
        gate_ptr: CUdeviceptr,
        gate_dt: GgmlType,
        up_ptr: CUdeviceptr,
        up_dt: GgmlType,
        down_ptr: CUdeviceptr,
        down_dt: GgmlType,
        is_soa16: bool,
        is_r4: bool,
        mg: usize,
        p_off: usize,
    ) -> Result<(), String> {
        let Some(ref cublas) = self.cublas else {
            return Err("launch_moe_expert_tc requires cuBLAS".to_string());
        };
        launch_moe_expert_tc_raw(
            &self.kernels,
            cublas,
            &self.stream,
            self.d_z_in.as_device_ptr(),
            self.d_gpu_tok_idx.as_device_ptr() + (p_off * 4) as u64,
            self.d_gpu_tok_w.as_device_ptr() + (p_off * 4) as u64,
            self.d_x_f16.as_device_ptr(),
            self.d_w_f16.as_device_ptr(),
            self.d_mlp_g.as_device_ptr(),
            self.d_mlp_u.as_device_ptr(),
            self.d_y_pairs.as_device_ptr(),
            self.d_z_out.as_device_ptr(),
            gate_ptr,
            gate_dt,
            up_ptr,
            up_dt,
            down_ptr,
            down_dt,
            is_soa16,
            is_r4,
            mg,
            self.cfg.latent_dim,
            self.cfg.ff_exp,
        )
    }

    fn launch_grouped_vram_moe(&mut self, ml: usize, m: usize) -> Result<(), String> {
        let top_k = self.cfg.top_k;
        let lat = self.cfg.latent_dim;
        let ffe = self.cfg.ff_exp;
        let n_pairs = m * top_k;
        let n_vram = self.scratch_gpu_eids.len();

        let mut t0 = 0usize;
        while t0 < m {
            let t1 = (t0 + 16).min(m);
            let mc = t1 - t0;
            let p_base = t0 * top_k;
            let p_end = t1 * top_k;
            let mc_pairs = mc * top_k;

            self.scratch_gpu_descs.clear();
            let mut total_gpu_pairs = 0usize;
            {
                // SAFETY: h_pos_of covers >= sub * top_k >= mc_pairs i32s.
                let pos_of_h = unsafe {
                    core::slice::from_raw_parts_mut(
                        self.h_pos_of.as_mut_ptr() as *mut i32,
                        mc_pairs,
                    )
                };
                pos_of_h.fill(-1i32);

                for gi in 0..n_vram {
                    let eid = self.scratch_gpu_eids[gi];
                    let Some(loc) = self.vcache.get(ml, eid) else {
                        continue;
                    };
                    let g_fmt = Hy4gMoeFmt::from_ggml(loc.gate_dt, loc.is_soa16)?;
                    let u_fmt = Hy4gMoeFmt::from_ggml(loc.up_dt, loc.is_soa16)?;
                    let dn_fmt = Hy4gMoeFmt::from_ggml(loc.down_dt, loc.is_soa16)?;
                    let off0 = self.scratch_gpu_offsets[eid];
                    let cnt = self.scratch_gpu_counts[eid];

                    let mut tok_ids = [0i32; 8];
                    let mut weights = [0.0f32; 8];
                    let mut ci = 0usize;
                    let mut mid_base = total_gpu_pairs;
                    for k in off0..off0 + cnt {
                        let p = self.scratch_gpu_pair_idx[k];
                        if p < p_base || p >= p_end {
                            continue;
                        }
                        tok_ids[ci] = self.scratch_gpu_tok_idx[k] - t0 as i32;
                        weights[ci] = self.scratch_gpu_tok_w[k];
                        pos_of_h[p - p_base] = (mid_base + ci) as i32;
                        ci += 1;
                        if ci == 8 {
                            if self.scratch_gpu_descs.len() >= HY4G_MAX_MOE_GROUPS {
                                return Err("Hy4gMoeGroupDesc capacity exceeded".to_string());
                            }
                            self.scratch_gpu_descs.push((
                                g_fmt,
                                u_fmt,
                                dn_fmt,
                                Hy4gMoeGroupDesc {
                                    gate_ptr: loc.gate_ptr,
                                    up_ptr: loc.up_ptr,
                                    down_ptr: loc.down_ptr,
                                    m_cnt: 8,
                                    mid_base: mid_base as i32,
                                    tok_ids,
                                    weights,
                                },
                            ));
                            total_gpu_pairs += 8;
                            mid_base = total_gpu_pairs;
                            tok_ids = [0i32; 8];
                            weights = [0.0f32; 8];
                            ci = 0;
                        }
                    }
                    if ci > 0 {
                        if self.scratch_gpu_descs.len() >= HY4G_MAX_MOE_GROUPS {
                            return Err("Hy4gMoeGroupDesc capacity exceeded".to_string());
                        }
                        self.scratch_gpu_descs.push((
                            g_fmt,
                            u_fmt,
                            dn_fmt,
                            Hy4gMoeGroupDesc {
                                gate_ptr: loc.gate_ptr,
                                up_ptr: loc.up_ptr,
                                down_ptr: loc.down_ptr,
                                m_cnt: ci as i32,
                                mid_base: mid_base as i32,
                                tok_ids,
                                weights,
                            },
                        ));
                        total_gpu_pairs += ci;
                    }
                }
            }

            if total_gpu_pairs > 0 {
                let z_in_off = self.d_z_in.as_device_ptr() + (t0 * lat * 4) as u64;
                let z_out_off = self.d_z_out.as_device_ptr() + (t0 * lat * 4) as u64;
                let ew_off = self.d_ew.as_device_ptr() + (p_base * 4) as u64;
                let need_q8_in = self
                    .scratch_gpu_descs
                    .iter()
                    .any(|(gf, uf, _, _)| gf.needs_q8_1() || uf.needs_q8_1());
                if need_q8_in {
                    self.kernels.gguf.quantize_q8_1(
                        z_in_off,
                        self.d_q8_act.as_device_ptr(),
                        mc,
                        lat,
                        &self.stream,
                    )?;
                }
                self.scratch_gpu_descs
                    .sort_by_key(|(gf, uf, dn, _)| (*gf as u8, *uf as u8, *dn as u8));
                let n_desc = self.scratch_gpu_descs.len();
                {
                    // SAFETY: h_moe_descs holds HY4G_MAX_MOE_GROUPS descriptors >= n_desc.
                    let dst = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.h_moe_descs.as_mut_ptr() as *mut Hy4gMoeGroupDesc,
                            n_desc,
                        )
                    };
                    for (i, (_, _, _, d)) in self.scratch_gpu_descs.iter().enumerate() {
                        dst[i] = *d;
                    }
                    self.d_moe_descs.upload_at_async(0, dst, &self.stream)?;
                }
                let desc_sz = core::mem::size_of::<Hy4gMoeGroupDesc>();
                let mut idx0 = 0usize;
                while idx0 < n_desc {
                    let g_fmt = self.scratch_gpu_descs[idx0].0;
                    let u_fmt = self.scratch_gpu_descs[idx0].1;
                    let mut idx1 = idx0 + 1;
                    while idx1 < n_desc
                        && self.scratch_gpu_descs[idx1].0 == g_fmt
                        && self.scratch_gpu_descs[idx1].1 == u_fmt
                    {
                        idx1 += 1;
                    }
                    self.kernels.gguf.moe_grouped_gu_swiglu10(
                        self.d_moe_descs.as_device_ptr() + (idx0 * desc_sz) as u64,
                        self.d_q8_act.as_device_ptr(),
                        z_in_off,
                        self.d_mlp_g.as_device_ptr(),
                        idx1 - idx0,
                        ffe,
                        lat,
                        g_fmt,
                        u_fmt,
                        &self.stream,
                    )?;
                    idx0 = idx1;
                }

                let need_q8_mid = self
                    .scratch_gpu_descs
                    .iter()
                    .any(|(_, _, dn, _)| dn.needs_q8_1());
                if need_q8_mid {
                    self.kernels.gguf.quantize_q8_1(
                        self.d_mlp_g.as_device_ptr(),
                        self.d_q8_act.as_device_ptr(),
                        total_gpu_pairs,
                        ffe,
                        &self.stream,
                    )?;
                }

                let mut d_idx0 = 0usize;
                while d_idx0 < n_desc {
                    let dn_fmt = self.scratch_gpu_descs[d_idx0].2;
                    let mut d_idx1 = d_idx0 + 1;
                    while d_idx1 < n_desc && self.scratch_gpu_descs[d_idx1].2 == dn_fmt {
                        d_idx1 += 1;
                    }
                    self.kernels.gguf.moe_grouped_down_pairs(
                        self.d_moe_descs.as_device_ptr() + (d_idx0 * desc_sz) as u64,
                        self.d_q8_act.as_device_ptr(),
                        self.d_mlp_g.as_device_ptr(),
                        self.d_y_pairs.as_device_ptr(),
                        d_idx1 - d_idx0,
                        lat,
                        ffe,
                        dn_fmt,
                        &self.stream,
                    )?;
                    d_idx0 = d_idx1;
                }
                {
                    // SAFETY: h_pos_of covers >= mc_pairs i32s.
                    let pos_of_ro = unsafe {
                        core::slice::from_raw_parts(
                            self.h_pos_of.as_ptr() as *const i32,
                            mc_pairs,
                        )
                    };
                    self.d_pos_of.upload_at_async(0, pos_of_ro, &self.stream)?;
                }
                self.kernels.gguf.moe_reduce_pairs(
                    self.d_y_pairs.as_device_ptr(),
                    self.d_pos_of.as_device_ptr(),
                    ew_off,
                    z_out_off,
                    mc,
                    top_k,
                    lat,
                    &self.stream,
                )?;
            }

            let _ = n_pairs;
            t0 = t1;
        }
        Ok(())
    }

    fn exec_tc_pcie_and_cpu_overlap(
        &mut self,
        il: usize,
        ml: usize,
        m: usize,
        rem_cpu_miss_count: usize,
    ) -> Result<u64, String> {
        let lat = self.cfg.latent_dim;
        let ffe = self.cfg.ff_exp;
        let ne = self.cfg.n_experts;
        let top_k = self.cfg.top_k;
        let n_pairs = m * top_k;
        let swiglu_lim = self.cfg.swiglu_limit;

        let Some(ref arena) = self.zone_a_arena else {
            return Err("exec_tc_pcie_and_cpu_overlap requires zone_a_arena".to_string());
        };
        let Some(ref cublas) = self.cublas else {
            return Err("exec_tc_pcie_and_cpu_overlap requires cuBLAS".to_string());
        };

        let mut r4_views: Vec<Option<KQuantExpertR4View<'_>>> = Vec::with_capacity(ne);
        let mut has_r4_cpu = false;
        let mut non_r4_pairs: Vec<(usize, usize, f32)> = Vec::new();
        if rem_cpu_miss_count > 0 {
            for eid in 0..ne {
                let idx = ml * ne + eid;
                if let Some(loc) = self.zone_a_experts[idx] {
                    r4_views.push(Some(KQuantExpertR4View {
                        gate_ty: loc.gate_ty,
                        gate_r4: arena.slot_bytes(loc.gate_slot),
                        up_ty: loc.up_ty,
                        up_r4: arena.slot_bytes(loc.up_slot),
                        down_ty: loc.down_ty,
                        down_r4: arena.slot_bytes(loc.down_slot),
                    }));
                } else {
                    r4_views.push(None);
                }
            }
            for tok in 0..m {
                for slot in 0..top_k {
                    let p = tok * top_k + slot;
                    let eid_i = self.scratch_cpu_eids[p];
                    if eid_i < 0 {
                        continue;
                    }
                    let eid = eid_i as usize;
                    if r4_views[eid].is_some() {
                        has_r4_cpu = true;
                    } else {
                        non_r4_pairs.push((tok, eid, self.scratch_cpu_ew[p]));
                        self.scratch_cpu_eids[p] = -1;
                    }
                }
            }
        }

        let t_cpu_start = Instant::now();
        let mut bg_err: Option<String> = None;
        let mut bg_ctx = CpuBgMoeCtx {
            experts_ptr: r4_views.as_ptr() as *const Option<KQuantExpertR4View<'static>>,
            experts_len: r4_views.len(),
            latent: lat,
            ff_exp: ffe,
            top_k,
            m,
            z_in_ptr: self.h_z_in.as_ptr() as *const f32,
            z_in_len: m * lat,
            eids_ptr: self.scratch_cpu_eids.as_ptr(),
            eids_len: n_pairs,
            ew_ptr: self.scratch_cpu_ew.as_ptr(),
            ew_len: n_pairs,
            swiglu_limit: Some(swiglu_lim),
            z_out_ptr: self.h_z_cpu.as_mut_ptr() as *mut f32,
            z_out_len: m * lat,
            scratch_ptr: &mut self.cpu_moe_scratch as *mut KQuantMoeScratch,
            err_ptr: &mut bg_err as *mut Option<String>,
        };

        let gpu_res: Result<(), String> = {
            let _bg_guard = if has_r4_cpu {
                // SAFETY: bg_ctx, r4_views, zone_a_arena, h_z_in, h_z_cpu, scratch_cpu_*, cpu_moe_scratch, and bg_err outlive BgJoinGuard::drop(wait_bg) with disjoint access.
                unsafe {
                    self.pool.spawn_bg(
                        bg_cpu_moe_trampoline,
                        (&mut bg_ctx as *mut CpuBgMoeCtx) as usize,
                    );
                }
                Some(BgJoinGuard(&self.pool))
            } else {
                None
            };

            let d_pcie_0 = self.d_pcie_stage[0]
                .as_ref()
                .ok_or_else(|| "missing d_pcie_stage[0]".to_string())?;
            let d_pcie_1 = self.d_pcie_stage[1]
                .as_ref()
                .ok_or_else(|| "missing d_pcie_stage[1]".to_string())?;
            let [ref mut h_opt_0, ref mut h_opt_1] = self.h_pcie_stage;
            let h_pcie_0 = h_opt_0
                .as_mut()
                .ok_or_else(|| "missing h_pcie_stage[0]".to_string())?;
            let h_pcie_1 = h_opt_1
                .as_mut()
                .ok_or_else(|| "missing h_pcie_stage[1]".to_string())?;

            let n_pcie = self.scratch_pcie_eids.len();
            let n_vram = self.scratch_gpu_eids.len();
            let mut pcie_meta = [(0usize, 0usize, 0usize, GgmlType::Q5_K, GgmlType::Q5_K, GgmlType::Q6_K); 2];

            let enqueue_buf = |buf: usize,
                                   eid: usize,
                                   h0: &mut CudaPinnedBuffer,
                                   h1: &mut CudaPinnedBuffer,
                                   in_use: &mut [bool; 2],
                                   pcie_bytes: &mut u64|
             -> Result<(usize, usize, usize, GgmlType, GgmlType, GgmlType), String> {
                let h_buf = if buf == 0 { h0 } else { h1 };
                let d_buf = if buf == 0 { d_pcie_0 } else { d_pcie_1 };
                enqueue_pcie_r4_expert_raw(
                    arena,
                    &self.zone_a_experts,
                    ml,
                    ne,
                    eid,
                    h_buf,
                    d_buf,
                    &self.stream_vprom,
                    &self.ev_pcie_ready[buf],
                    &self.ev_pcie_done[buf],
                    &mut in_use[buf],
                    pcie_bytes,
                )
            };

            let mut pcie_bytes_moved = 0u64;
            pcie_meta[0] = enqueue_buf(
                0,
                self.scratch_pcie_eids[0],
                h_pcie_0,
                h_pcie_1,
                &mut self.pcie_buf_in_use,
                &mut pcie_bytes_moved,
            )?;
            if n_pcie > 1 {
                pcie_meta[1] = enqueue_buf(
                    1,
                    self.scratch_pcie_eids[1],
                    h_pcie_0,
                    h_pcie_1,
                    &mut self.pcie_buf_in_use,
                    &mut pcie_bytes_moved,
                )?;
            }

            let z_in_ptr = self.d_z_in.as_device_ptr();
            let idx_base = self.d_gpu_tok_idx.as_device_ptr();
            let w_base = self.d_gpu_tok_w.as_device_ptr();
            let x_f16_ptr = self.d_x_f16.as_device_ptr();
            let w_f16_ptr = self.d_w_f16.as_device_ptr();
            let mlp_g_ptr = self.d_mlp_g.as_device_ptr();
            let mlp_u_ptr = self.d_mlp_u.as_device_ptr();
            let y_pairs_ptr = self.d_y_pairs.as_device_ptr();
            let z_out_ptr = self.d_z_out.as_device_ptr();

            let mut gi = 0usize;
            let target0 = if n_vram > 0 {
                (n_vram / (n_pcie + 1)).max(1).min(n_vram)
            } else {
                0
            };
            while gi < target0 {
                let eid = self.scratch_gpu_eids[gi];
                if let Some(loc) = self.vcache.get(ml, eid) {
                    let mg = self.scratch_gpu_counts[eid];
                    let p_off = self.scratch_gpu_offsets[eid];
                    launch_moe_expert_tc_raw(
                        &self.kernels,
                        cublas,
                        &self.stream,
                        z_in_ptr,
                        idx_base + (p_off * 4) as u64,
                        w_base + (p_off * 4) as u64,
                        x_f16_ptr,
                        w_f16_ptr,
                        mlp_g_ptr,
                        mlp_u_ptr,
                        y_pairs_ptr,
                        z_out_ptr,
                        loc.gate_ptr,
                        loc.gate_dt,
                        loc.up_ptr,
                        loc.up_dt,
                        loc.down_ptr,
                        loc.down_dt,
                        loc.is_soa16,
                        false,
                        mg,
                        lat,
                        ffe,
                    )?;
                }
                gi += 1;
            }

            for pi in 0..n_pcie {
                let buf = pi & 1;
                let (g_off, u_off, d_off, g_dt, u_dt, d_dt) = pcie_meta[buf];
                let d_base = if buf == 0 {
                    d_pcie_0.as_device_ptr()
                } else {
                    d_pcie_1.as_device_ptr()
                };
                let mg = self.scratch_pcie_counts[pi];
                let p_off = self.scratch_pcie_offsets[pi];
                self.stream.wait_event(&self.ev_pcie_ready[buf])?;
                launch_moe_expert_tc_raw(
                    &self.kernels,
                    cublas,
                    &self.stream,
                    z_in_ptr,
                    idx_base + (p_off * 4) as u64,
                    w_base + (p_off * 4) as u64,
                    x_f16_ptr,
                    w_f16_ptr,
                    mlp_g_ptr,
                    mlp_u_ptr,
                    y_pairs_ptr,
                    z_out_ptr,
                    d_base + g_off as u64,
                    g_dt,
                    d_base + u_off as u64,
                    u_dt,
                    d_base + d_off as u64,
                    d_dt,
                    false,
                    true,
                    mg,
                    lat,
                    ffe,
                )?;
                self.ev_pcie_done[buf].record(&self.stream)?;
                self.pcie_buf_in_use[buf] = true;

                if pi + 2 < n_pcie {
                    pcie_meta[buf] = enqueue_buf(
                        buf,
                        self.scratch_pcie_eids[pi + 2],
                        h_pcie_0,
                        h_pcie_1,
                        &mut self.pcie_buf_in_use,
                        &mut pcie_bytes_moved,
                    )?;
                }

                let target_gi = (((pi + 2) * n_vram) / (n_pcie + 1)).min(n_vram);
                while gi < target_gi {
                    let geid = self.scratch_gpu_eids[gi];
                    if let Some(loc) = self.vcache.get(ml, geid) {
                        let gmg = self.scratch_gpu_counts[geid];
                        let gp_off = self.scratch_gpu_offsets[geid];
                        launch_moe_expert_tc_raw(
                            &self.kernels,
                            cublas,
                            &self.stream,
                            z_in_ptr,
                            idx_base + (gp_off * 4) as u64,
                            w_base + (gp_off * 4) as u64,
                            x_f16_ptr,
                            w_f16_ptr,
                            mlp_g_ptr,
                            mlp_u_ptr,
                            y_pairs_ptr,
                            z_out_ptr,
                            loc.gate_ptr,
                            loc.gate_dt,
                            loc.up_ptr,
                            loc.up_dt,
                            loc.down_ptr,
                            loc.down_dt,
                            loc.is_soa16,
                            false,
                            gmg,
                            lat,
                            ffe,
                        )?;
                    }
                    gi += 1;
                }
            }

            while gi < n_vram {
                let geid = self.scratch_gpu_eids[gi];
                if let Some(loc) = self.vcache.get(ml, geid) {
                    let gmg = self.scratch_gpu_counts[geid];
                    let gp_off = self.scratch_gpu_offsets[geid];
                    launch_moe_expert_tc_raw(
                        &self.kernels,
                        cublas,
                        &self.stream,
                        z_in_ptr,
                        idx_base + (gp_off * 4) as u64,
                        w_base + (gp_off * 4) as u64,
                        x_f16_ptr,
                        w_f16_ptr,
                        mlp_g_ptr,
                        mlp_u_ptr,
                        y_pairs_ptr,
                        z_out_ptr,
                        loc.gate_ptr,
                        loc.gate_dt,
                        loc.up_ptr,
                        loc.up_dt,
                        loc.down_ptr,
                        loc.down_dt,
                        loc.is_soa16,
                        false,
                        gmg,
                        lat,
                        ffe,
                    )?;
                }
                gi += 1;
            }
            self.telemetry.pcie_bytes_moved = self
                .telemetry
                .pcie_bytes_moved
                .saturating_add(pcie_bytes_moved);
            Ok(())
        };

        gpu_res?;
        if let Some(err) = bg_err {
            return Err(err);
        }

        if !non_r4_pairs.is_empty() {
            // SAFETY: background CPU job has completed; h_z_in and h_z_cpu are disjoint pinned buffers covering m * lat f32s.
            let (z_in, z_out) = unsafe {
                (
                    core::slice::from_raw_parts(self.h_z_in.as_ptr() as *const f32, m * lat),
                    core::slice::from_raw_parts_mut(
                        self.h_z_cpu.as_mut_ptr() as *mut f32,
                        m * lat,
                    ),
                )
            };
            if !has_r4_cpu {
                z_out.fill(0.0);
            }
            self.eval_cpu_moe_raw_pairs(il, ml, z_in, &non_r4_pairs, z_out)?;
        }

        if has_r4_cpu || !non_r4_pairs.is_empty() {
            self.upload_and_add_z_cpu(m)?;
        }
        Ok(t_cpu_start.elapsed().as_micros() as u64)
    }

    fn eval_cpu_moe_misses(&mut self, il: usize, ml: usize, m: usize) -> Result<(), String> {
        let lat = self.cfg.latent_dim;
        let ffe = self.cfg.ff_exp;
        let ne = self.cfg.n_experts;
        let top_k = self.cfg.top_k;
        let n_pairs = m * top_k;

        // SAFETY: h_z_in and h_z_cpu hold >= m * lat f32s and are distinct pinned buffers.
        let (z_in, z_out) = unsafe {
            (
                core::slice::from_raw_parts(self.h_z_in.as_ptr() as *const f32, m * lat),
                core::slice::from_raw_parts_mut(self.h_z_cpu.as_mut_ptr() as *mut f32, m * lat),
            )
        };
        z_out.fill(0.0);

        if let Some(ref arena) = self.zone_a_arena {
            let mut r4_views: Vec<Option<KQuantExpertR4View<'_>>> = Vec::with_capacity(ne);
            let mut has_r4_miss = false;
            let mut non_r4_pairs: Vec<(usize, usize, f32)> = Vec::new();
            for eid in 0..ne {
                let idx = ml * ne + eid;
                if let Some(loc) = self.zone_a_experts[idx] {
                    r4_views.push(Some(KQuantExpertR4View {
                        gate_ty: loc.gate_ty,
                        gate_r4: arena.slot_bytes(loc.gate_slot),
                        up_ty: loc.up_ty,
                        up_r4: arena.slot_bytes(loc.up_slot),
                        down_ty: loc.down_ty,
                        down_r4: arena.slot_bytes(loc.down_slot),
                    }));
                } else {
                    r4_views.push(None);
                }
            }
            for tok in 0..m {
                for slot in 0..top_k {
                    let p = tok * top_k + slot;
                    let eid_i = self.scratch_cpu_eids[p];
                    if eid_i < 0 {
                        continue;
                    }
                    let eid = eid_i as usize;
                    if r4_views[eid].is_some() {
                        has_r4_miss = true;
                    } else {
                        non_r4_pairs.push((tok, eid, self.scratch_cpu_ew[p]));
                        self.scratch_cpu_eids[p] = -1;
                    }
                }
            }
            if has_r4_miss {
                eval_kquant_moe_batch_r4_with_scratch(
                    Some(&self.pool),
                    &r4_views,
                    lat,
                    ffe,
                    top_k,
                    m,
                    z_in,
                    &self.scratch_cpu_eids[..n_pairs],
                    &self.scratch_cpu_ew[..n_pairs],
                    Some(self.cfg.swiglu_limit),
                    z_out,
                    &mut self.cpu_moe_scratch,
                )?;
            }
            if !non_r4_pairs.is_empty() {
                self.eval_cpu_moe_raw_pairs(il, ml, z_in, &non_r4_pairs, z_out)?;
            }
            return Ok(());
        }

        let mut pairs = Vec::new();
        for tok in 0..m {
            for slot in 0..top_k {
                let p = tok * top_k + slot;
                let eid_i = self.scratch_cpu_eids[p];
                if eid_i >= 0 {
                    pairs.push((tok, eid_i as usize, self.scratch_cpu_ew[p]));
                }
            }
        }
        self.eval_cpu_moe_raw_pairs(il, ml, z_in, &pairs, z_out)
    }

    fn eval_cpu_moe_raw_pairs(
        &self,
        il: usize,
        ml: usize,
        z_in: &[f32],
        pairs: &[(usize, usize, f32)],
        z_out: &mut [f32],
    ) -> Result<(), String> {
        let lat = self.cfg.latent_dim;
        let ffe = self.cfg.ff_exp;
        let ne = self.cfg.n_experts;
        let Hy4GgufFfnTensors::LatentMoe {
            exps_gate,
            exps_up,
            exps_down,
            ..
        } = &self.tensors.layers[il].ffn
        else {
            return Err(format!("expected LatentMoe at layer {il}"));
        };
        let grouped = hy4g_group_cpu_moe_pairs(pairs);
        const ME_TILE: usize = 4;
        let mut x_chunk = vec![0.0f32; ME_TILE * lat];
        let mut g_buf = vec![0.0f32; ME_TILE * ffe];
        let mut u_buf = vec![0.0f32; ME_TILE * ffe];
        let mut y_buf = vec![0.0f32; ME_TILE * lat];
        let mut raw_g = Vec::new();
        let mut raw_u = Vec::new();
        let mut raw_d = Vec::new();
        let mut g0 = 0usize;
        while g0 < grouped.len() {
            let eid = grouped[g0].1;
            let mut g1 = g0 + 1;
            while g1 < grouped.len() && grouped[g1].1 == eid {
                g1 += 1;
            }
            let Some(eref) = self.raw_experts[ml * ne + eid] else {
                return Err(format!("missing raw expert (ml={ml}, eid={eid})"));
            };
            raw_g.resize(eref.gate_len, 0u8);
            raw_u.resize(eref.up_len, 0u8);
            raw_d.resize(eref.down_len, 0u8);
            read_gguf_slice_at(&self.gguf, &exps_gate.name, eref.gate_off, eref.gate_len, &mut raw_g)?;
            read_gguf_slice_at(&self.gguf, &exps_up.name, eref.up_off, eref.up_len, &mut raw_u)?;
            read_gguf_slice_at(&self.gguf, &exps_down.name, eref.down_off, eref.down_len, &mut raw_d)?;

            let mut c0 = g0;
            while c0 < g1 {
                let c1 = (c0 + ME_TILE).min(g1);
                let cm = c1 - c0;
                for i in 0..cm {
                    let tok = grouped[c0 + i].0;
                    x_chunk[i * lat..(i + 1) * lat]
                        .copy_from_slice(&z_in[tok * lat..(tok + 1) * lat]);
                }
                let x_sl = &x_chunk[..cm * lat];
                let g_sl = &mut g_buf[..cm * ffe];
                let u_sl = &mut u_buf[..cm * ffe];
                let y_sl = &mut y_buf[..cm * lat];
                matmul_row_major_f32(eref.gate_ty, &raw_g, ffe, lat, x_sl, cm, g_sl)?;
                matmul_row_major_f32(eref.up_ty, &raw_u, ffe, lat, x_sl, cm, u_sl)?;
                swiglu_limit_inplace(g_sl, u_sl, self.cfg.swiglu_limit);
                matmul_row_major_f32(eref.down_ty, &raw_d, lat, ffe, g_sl, cm, y_sl)?;
                for i in 0..cm {
                    let (tok, _, w) = grouped[c0 + i];
                    let dst = &mut z_out[tok * lat..(tok + 1) * lat];
                    let src = &y_sl[i * lat..(i + 1) * lat];
                    for d in 0..lat {
                        dst[d] += w * src[d];
                    }
                }
                c0 = c1;
            }
            g0 = g1;
        }
        Ok(())
    }

    fn try_promote_missed_experts(
        &mut self,
        il: usize,
        ml: usize,
        eids: &[usize],
    ) -> Result<(), String> {
        let (Some(ref d_exp_buf), Some(ref d_stage), Some(ref mut h_stage)) = (
            &self.d_vram_experts,
            &self.d_vprom_stage,
            &mut self.h_vprom_stage,
        ) else {
            return Ok(());
        };
        let Hy4GgufFfnTensors::LatentMoe {
            exps_gate,
            exps_up,
            exps_down,
            ..
        } = &self.tensors.layers[il].ffn
        else {
            return Ok(());
        };
        let mut swaps = 0usize;
        for &eid in eids {
            let idx = ml * self.cfg.n_experts + eid;
            let Some(eref) = self.raw_experts[idx] else {
                continue;
            };
            let Some(plan) = self.vcache.plan_promote(
                ml,
                eid,
                eref.gate_len,
                eref.up_len,
                eref.down_len,
                swaps,
            ) else {
                continue;
            };
            self.stream.synchronize()?;
            let all_soa = Hy4gMoeFmt::supports_soa16(eref.gate_ty)
                && Hy4gMoeFmt::supports_soa16(eref.up_ty)
                && Hy4gMoeFmt::supports_soa16(eref.down_ty)
                && self.cfg.ff_exp % 256 == 0
                && self.cfg.latent_dim % 256 == 0;
            let mut upload_one = |name: &str,
                                  rel_off: usize,
                                  len: usize,
                                  ty: GgmlType,
                                  rows: usize,
                                  cols: usize,
                                  dst_off: usize|
             -> Result<(), String> {
                read_gguf_slice_at(
                    &self.gguf,
                    name,
                    rel_off,
                    len,
                    &mut h_stage.as_mut_slice()[..len],
                )?;
                if all_soa {
                    d_stage.upload_at_async(0, &h_stage.as_slice()[..len], &self.stream_vprom)?;
                    self.kernels.gguf.repack_soa16(
                        ty,
                        d_stage.as_device_ptr(),
                        d_exp_buf.as_device_ptr() + dst_off as u64,
                        rows,
                        cols,
                        &self.stream_vprom,
                    )?;
                } else {
                    d_exp_buf.upload_at_async(
                        dst_off,
                        &h_stage.as_slice()[..len],
                        &self.stream_vprom,
                    )?;
                }
                self.stream_vprom.synchronize()
            };
            upload_one(
                &exps_gate.name,
                eref.gate_off,
                eref.gate_len,
                eref.gate_ty,
                self.cfg.ff_exp,
                self.cfg.latent_dim,
                plan.gate_off,
            )?;
            upload_one(
                &exps_up.name,
                eref.up_off,
                eref.up_len,
                eref.up_ty,
                self.cfg.ff_exp,
                self.cfg.latent_dim,
                plan.up_off,
            )?;
            upload_one(
                &exps_down.name,
                eref.down_off,
                eref.down_len,
                eref.down_ty,
                self.cfg.latent_dim,
                self.cfg.ff_exp,
                plan.down_off,
            )?;
            self.vcache
                .commit_promote(plan, eref.gate_ty, eref.up_ty, eref.down_ty, all_soa);
            swaps += 1;
        }
        Ok(())
    }
}

struct BgJoinGuard<'a>(&'a PinnedWorkerPool);

impl Drop for BgJoinGuard<'_> {
    fn drop(&mut self) {
        self.0.wait_bg();
    }
}

struct CpuBgMoeCtx {
    experts_ptr: *const Option<KQuantExpertR4View<'static>>,
    experts_len: usize,
    latent: usize,
    ff_exp: usize,
    top_k: usize,
    m: usize,
    z_in_ptr: *const f32,
    z_in_len: usize,
    eids_ptr: *const i32,
    eids_len: usize,
    ew_ptr: *const f32,
    ew_len: usize,
    swiglu_limit: Option<f32>,
    z_out_ptr: *mut f32,
    z_out_len: usize,
    scratch_ptr: *mut KQuantMoeScratch,
    err_ptr: *mut Option<String>,
}

fn bg_cpu_moe_trampoline(wref: &WorkerPoolRef, ctx_addr: usize) {
    // SAFETY: ctx_addr points to a live CpuBgMoeCtx whose backing buffers remain valid and exclusively leased until BgJoinGuard::drop calls wait_bg().
    let ctx = unsafe { &*(ctx_addr as *const CpuBgMoeCtx) };
    // SAFETY: experts_ptr, z_in_ptr, eids_ptr, ew_ptr, z_out_ptr, scratch_ptr, and err_ptr are disjoint valid buffers for the lifetime of this bg job.
    let (experts, z_in, eids, ew, z_out, scratch, err_slot) = unsafe {
        (
            core::slice::from_raw_parts(ctx.experts_ptr, ctx.experts_len),
            core::slice::from_raw_parts(ctx.z_in_ptr, ctx.z_in_len),
            core::slice::from_raw_parts(ctx.eids_ptr, ctx.eids_len),
            core::slice::from_raw_parts(ctx.ew_ptr, ctx.ew_len),
            core::slice::from_raw_parts_mut(ctx.z_out_ptr, ctx.z_out_len),
            &mut *ctx.scratch_ptr,
            &mut *ctx.err_ptr,
        )
    };
    z_out.fill(0.0);
    if let Err(e) = eval_kquant_moe_batch_r4_workers(
        wref,
        experts,
        ctx.latent,
        ctx.ff_exp,
        ctx.top_k,
        ctx.m,
        z_in,
        eids,
        ew,
        ctx.swiglu_limit,
        z_out,
        scratch,
    ) {
        *err_slot = Some(e);
    }
}

#[allow(clippy::too_many_arguments)]
fn enqueue_pcie_r4_expert_raw(
    arena: &ZoneAKQuantArena,
    zone_a_experts: &[Option<ZoneAExpertLoc>],
    ml: usize,
    ne: usize,
    eid: usize,
    h_buf: &mut CudaPinnedBuffer,
    d_buf: &CudaBuffer,
    stream_vprom: &CudaStream,
    ev_ready: &CudaEvent,
    ev_done: &CudaEvent,
    buf_in_use: &mut bool,
    pcie_bytes_moved: &mut u64,
) -> Result<(usize, usize, usize, GgmlType, GgmlType, GgmlType), String> {
    if *buf_in_use {
        ev_done.synchronize()?;
        *buf_in_use = false;
    }
    let loc = zone_a_experts[ml * ne + eid]
        .ok_or_else(|| format!("missing Zone-A R4 expert ml={ml} eid={eid}"))?;
    let g_src = arena.slot_bytes(loc.gate_slot);
    let u_src = arena.slot_bytes(loc.up_slot);
    let d_src = arena.slot_bytes(loc.down_slot);
    let g_off = 0usize;
    let u_off = align_up(g_src.len(), 256);
    let d_off = u_off + align_up(u_src.len(), 256);
    let total = d_off + d_src.len();
    if total > h_buf.bytes() || total > d_buf.bytes() {
        return Err(format!(
            "PCIe R4 staging overflow total={total} > h={} d={}",
            h_buf.bytes(),
            d_buf.bytes()
        ));
    }
    let h_mut = h_buf.as_mut_slice();
    h_mut[g_off..g_off + g_src.len()].copy_from_slice(g_src);
    h_mut[u_off..u_off + u_src.len()].copy_from_slice(u_src);
    h_mut[d_off..d_off + d_src.len()].copy_from_slice(d_src);
    d_buf.upload_at_async(0, &h_buf.as_slice()[..total], stream_vprom)?;
    ev_ready.record(stream_vprom)?;
    *pcie_bytes_moved = pcie_bytes_moved.saturating_add(total as u64);
    Ok((g_off, u_off, d_off, loc.gate_ty, loc.up_ty, loc.down_ty))
}

#[allow(clippy::too_many_arguments)]
fn launch_moe_expert_tc_raw(
    kernels: &SharedHy4Kernels,
    cublas: &CublasHandle,
    stream: &CudaStream,
    d_z_in: CUdeviceptr,
    tok_idx_ptr: CUdeviceptr,
    tok_w_ptr: CUdeviceptr,
    d_x_f16: CUdeviceptr,
    d_w_f16: CUdeviceptr,
    d_mlp_g: CUdeviceptr,
    d_mlp_u: CUdeviceptr,
    d_y_pairs: CUdeviceptr,
    d_z_out: CUdeviceptr,
    gate_ptr: CUdeviceptr,
    gate_dt: GgmlType,
    up_ptr: CUdeviceptr,
    up_dt: GgmlType,
    down_ptr: CUdeviceptr,
    down_dt: GgmlType,
    is_soa16: bool,
    is_r4: bool,
    mg: usize,
    lat: usize,
    ffe: usize,
) -> Result<(), String> {
    if mg == 0 {
        return Ok(());
    }
    {
        let (mut psrc, mut pidx, mut pdst) = (d_z_in, tok_idx_ptr, d_x_f16);
        let (mut mg_i, mut d_i) = (mg as i32, lat as i32);
        let total4 = mg * (lat >> 2);
        // SAFETY: d_z_in, tok_idx_ptr, and d_x_f16 hold mg rows of lat elements with lat % 4 == 0.
        unsafe {
            kernels.k_gather_rows_f16.launch(
                (div_ceil_u32(total4, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut psrc as *mut _ as *mut c_void,
                    &mut pidx as *mut _ as *mut c_void,
                    &mut pdst as *mut _ as *mut c_void,
                    &mut mg_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ],
            )?;
        }
    }

    let wg_f16 = if is_r4 {
        kernels
            .gguf
            .dequant_r4_to_f16(gate_dt, gate_ptr, d_w_f16, ffe, lat, stream)?;
        d_w_f16
    } else if gate_dt == GgmlType::F16 {
        gate_ptr
    } else {
        kernels
            .gguf
            .dequant_to_f16(gate_dt, is_soa16, gate_ptr, d_w_f16, ffe, lat, stream)?;
        d_w_f16
    };
    cublas.gemm_f16_tn_f32(wg_f16, d_x_f16, d_mlp_g, mg, ffe, lat, stream)?;

    let wu_f16 = if is_r4 {
        kernels
            .gguf
            .dequant_r4_to_f16(up_dt, up_ptr, d_w_f16, ffe, lat, stream)?;
        d_w_f16
    } else if up_dt == GgmlType::F16 {
        up_ptr
    } else {
        kernels
            .gguf
            .dequant_to_f16(up_dt, is_soa16, up_ptr, d_w_f16, ffe, lat, stream)?;
        d_w_f16
    };
    cublas.gemm_f16_tn_f32(wu_f16, d_x_f16, d_mlp_u, mg, ffe, lat, stream)?;

    kernels
        .gguf
        .swiglu_clamp10(d_mlp_g, d_mlp_u, d_mlp_g, mg * ffe, stream)?;

    {
        let nelems = mg * ffe;
        let (mut ps, mut pd) = (d_mlp_g, d_x_f16);
        if (nelems & 3) == 0 && (d_mlp_g & 15) == 0 && (d_x_f16 & 7) == 0 {
            let mut n4 = (nelems >> 2) as i32;
            // SAFETY: d_mlp_g and d_x_f16 are aligned and sized for mg * ffe elements.
            unsafe {
                kernels.k_f32_to_f16_v4.launch(
                    (div_ceil_u32(nelems >> 2, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [
                        &mut ps as *mut _ as *mut c_void,
                        &mut pd as *mut _ as *mut c_void,
                        &mut n4 as *mut _ as *mut c_void,
                    ],
                )?;
            }
        } else {
            let mut n_i = nelems as i32;
            // SAFETY: d_mlp_g and d_x_f16 cover mg * ffe elements.
            unsafe {
                kernels.k_f32_to_f16.launch(
                    (div_ceil_u32(nelems, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [
                        &mut ps as *mut _ as *mut c_void,
                        &mut pd as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }
    }

    let wd_f16 = if is_r4 {
        kernels
            .gguf
            .dequant_r4_to_f16(down_dt, down_ptr, d_w_f16, lat, ffe, stream)?;
        d_w_f16
    } else if down_dt == GgmlType::F16 {
        down_ptr
    } else {
        kernels
            .gguf
            .dequant_to_f16(down_dt, is_soa16, down_ptr, d_w_f16, lat, ffe, stream)?;
        d_w_f16
    };
    cublas.gemm_f16_tn_f32(wd_f16, d_x_f16, d_y_pairs, mg, lat, ffe, stream)?;

    {
        let (mut py, mut pidx, mut pw, mut pz) = (d_y_pairs, tok_idx_ptr, tok_w_ptr, d_z_out);
        let (mut mg_i, mut d_i) = (mg as i32, lat as i32);
        // SAFETY: d_y_pairs, tok_idx_ptr, tok_w_ptr, and d_z_out hold mg distinct token rows of lat f32s.
        unsafe {
            kernels.k_expert_scatter_add.launch(
                (mg as u32, div_ceil_u32(lat, 256), 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut py as *mut _ as *mut c_void,
                    &mut pidx as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut pz as *mut _ as *mut c_void,
                    &mut mg_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ],
            )
        }
    }
}
