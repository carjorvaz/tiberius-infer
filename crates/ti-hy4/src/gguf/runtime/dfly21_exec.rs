use std::ffi::c_void;
use std::time::Instant;

use ti_cuda::ffi::CUdeviceptr;
use ti_cuda::{CudaContext, CudaStream, LruGraphCache};
use ti_format::gguf::GgmlType;
use ti_kv::{KvDtype, SeqKvState, KV_BLOCK_SIZE};
use ti_sched::{DraftCandidate, SamplingParams};

use crate::dfly2::{dfly_should_accept_conf, DflyPreDraftAction, DFLY_KMAX};
use crate::gguf::config::Hy4GgufConfig;
use crate::gguf::dfly21::{DFly21HeadMatrices, DFly21Matrix, DFly21Weights};
use crate::gpu_runtime::MAX_LOGIT_ROWS;

use super::init::align_up;
use super::{
    Dfly21DevState, Dfly21LayerDev, GgufDevTensor, Hy4GgufRuntime, LayerDevHandles,
    HY4G_SPLIT_KV_MAX,
};

#[inline]
fn div_ceil_u32(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

struct DflyPacker {
    offset: usize,
    blobs: Vec<(usize, Vec<u8>)>,
}

impl DflyPacker {
    fn new() -> Self {
        Self {
            offset: 0,
            blobs: Vec::with_capacity(128),
        }
    }

    fn alloc_f32(&mut self, data: &[f32]) -> usize {
        let off = align_up(self.offset, 256);
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.offset = off + bytes.len();
        self.blobs.push((off, bytes));
        off
    }

    fn alloc_mat(&mut self, m: &DFly21Matrix) -> usize {
        let off = align_up(self.offset, 256);
        self.offset = off + m.data.len();
        self.blobs.push((off, m.data.clone()));
        off
    }

    fn alloc_heads(&mut self, h: &DFly21HeadMatrices) -> usize {
        let off = align_up(self.offset, 256);
        self.offset = off + h.data.len();
        self.blobs.push((off, h.data.clone()));
        off
    }
}

impl Dfly21DevState {
    pub(super) fn upload(
        ctx: &CudaContext,
        stream: &CudaStream,
        w: &DFly21Weights,
        max_swa_slots: usize,
        target_layers: &[LayerDevHandles],
        target_cfg: &Hy4GgufConfig,
    ) -> Result<Self, String> {
        let cfg = w.cfg.clone();
        if cfg.hidden != target_cfg.hidden || cfg.vocab != target_cfg.vocab {
            return Err(format!(
                "DFly2.1 dims (d={}, v={}) != target (d={}, v={})",
                cfg.hidden, cfg.vocab, target_cfg.hidden, target_cfg.vocab
            ));
        }
        if cfg.target_kv_layers.len() != cfg.n_layers {
            return Err(format!(
                "DFly2.1 target_kv_layers len {} != n_layers {}",
                cfg.target_kv_layers.len(),
                cfg.n_layers
            ));
        }
        for &tl in &cfg.target_kv_layers {
            if tl >= target_layers.len() || target_layers[tl].is_swa {
                return Err(format!(
                    "DFly2.1 target_kv_layer {tl} out of bounds or SWA"
                ));
            }
        }

        let mut p = DflyPacker::new();
        let mtp_eh_off = p.alloc_mat(&w.mtp_eh_proj);
        let mtp_enorm_off = p.alloc_f32(&w.mtp_enorm);
        let mtp_hnorm_off = p.alloc_f32(&w.mtp_hnorm);
        let mtp_gate_off = p.alloc_f32(&w.mtp_gate);
        let mtp_gate1_off = p.alloc_f32(&w.mtp_gate1);
        let mtp_gate2_off = p.alloc_f32(&w.mtp_gate2);
        let final_norm_off = p.alloc_f32(&w.final_norm);
        let lc_embed_norm_off = p.alloc_f32(&w.lc_embed_norm);
        let lc_hidden_norm_off = p.alloc_f32(&w.lc_hidden_norm);
        let lc_gate_off = p.alloc_mat(&w.lc_gate);
        let lc_up_off = p.alloc_mat(&w.lc_up);
        let lc_down_off = p.alloc_mat(&w.lc_down);
        let lc_out_off = p.alloc_mat(&w.lc_out);
        let conf_proj_w_off = p.alloc_f32(&w.conf_proj_w);

        let mut layer_offs = Vec::with_capacity(w.layers.len());
        for dl in &w.layers {
            layer_offs.push((
                p.alloc_f32(&dl.input_norm),
                p.alloc_f32(&dl.post_attn_norm),
                p.alloc_f32(&dl.post_proj_norm),
                p.alloc_mat(&dl.q_a),
                p.alloc_f32(&dl.q_a_norm),
                p.alloc_mat(&dl.q_b),
                p.alloc_mat(&dl.kv_a),
                p.alloc_f32(&dl.kv_a_norm),
                p.alloc_heads(&dl.k_b),
                p.alloc_heads(&dl.v_b),
                p.alloc_mat(&dl.linear_gate),
                p.alloc_f32(&dl.sinks),
                p.alloc_mat(&dl.o_proj),
                p.alloc_mat(&dl.mlp_gate),
                p.alloc_mat(&dl.mlp_up),
                p.alloc_mat(&dl.mlp_down),
            ));
        }

        let d_weights = ctx.alloc_bytes(p.offset.max(64))?;
        for (off, bytes) in &p.blobs {
            d_weights.upload_at_async(*off, bytes, stream)?;
        }
        stream.synchronize()?;

        let base = d_weights.as_device_ptr();
        let mk_mat = |off: usize, m: &DFly21Matrix| GgufDevTensor {
            ptr: base + off as u64,
            ty: m.ty,
            rows: m.rows,
            cols: m.cols,
            is_q8_soa: false,
        };

        let mut layers = Vec::with_capacity(w.layers.len());
        for (di, (dl, lo)) in w.layers.iter().zip(layer_offs.iter()).enumerate() {
            let tl = cfg.target_kv_layers[di];
            layers.push(Dfly21LayerDev {
                input_norm_ptr: base + lo.0 as u64,
                post_attn_norm_ptr: base + lo.1 as u64,
                post_proj_norm_ptr: base + lo.2 as u64,
                q_a: mk_mat(lo.3, &dl.q_a),
                q_a_norm_ptr: base + lo.4 as u64,
                q_b: mk_mat(lo.5, &dl.q_b),
                kv_a: mk_mat(lo.6, &dl.kv_a),
                kv_a_norm_ptr: base + lo.7 as u64,
                k_b: GgufDevTensor {
                    ptr: base + lo.8 as u64,
                    ty: dl.k_b.ty,
                    rows: dl.k_b.n_heads * dl.k_b.rows_per_head,
                    cols: dl.k_b.cols,
                    is_q8_soa: false,
                },
                v_b: GgufDevTensor {
                    ptr: base + lo.9 as u64,
                    ty: dl.v_b.ty,
                    rows: dl.v_b.n_heads * dl.v_b.rows_per_head,
                    cols: dl.v_b.cols,
                    is_q8_soa: false,
                },
                linear_gate: mk_mat(lo.10, &dl.linear_gate),
                sinks_ptr: base + lo.11 as u64,
                o_proj: mk_mat(lo.12, &dl.o_proj),
                mlp_gate: mk_mat(lo.13, &dl.mlp_gate),
                mlp_up: mk_mat(lo.14, &dl.mlp_up),
                mlp_down: mk_mat(lo.15, &dl.mlp_down),
                target_kv_ptr: target_layers[tl].kv_cache_ptr,
            });
        }

        let b = cfg.block_size.max(8);
        let d = cfg.hidden;
        let nh = cfg.n_heads;
        let kv_row = cfg.kv_lora + cfg.qk_rope;
        let max_k = cfg.max_draft_k().max(1);
        let max_q8_k = (2 * d)
            .max(cfg.ff_inter)
            .max(nh * cfg.v_head)
            .max(cfg.lc_inter);

        let d_h = ctx.alloc_bytes(b * d * 4)?;
        let d_cur = ctx.alloc_bytes(b * d * 4)?;
        let d_q8_act = ctx.alloc_bytes(b * (max_q8_k / 32) * 40)?;
        let d_q_a = ctx.alloc_bytes(b * cfg.q_lora * 4)?;
        let d_qr = ctx.alloc_bytes(b * cfg.q_lora * 4)?;
        let d_q_b = ctx.alloc_bytes(b * nh * cfg.qk_head.max(cfg.v_head) * 4)?;
        let d_kv_a = ctx.alloc_bytes(b * kv_row * 4)?;
        let d_draft_kv = ctx.alloc_bytes(b * 1152)?;
        let d_qa = ctx.alloc_bytes(b * nh * kv_row * 4)?;
        let d_ctx = ctx.alloc_bytes(b * nh * cfg.kv_lora * 4)?;
        let d_gate = ctx.alloc_bytes(b * nh * cfg.v_head * 4)?;
        let d_o_out = ctx.alloc_bytes(b * d * 4)?;
        let d_mlp_g = ctx.alloc_bytes(b * cfg.ff_inter * 4)?;
        let d_mlp_u = ctx.alloc_bytes(b * cfg.ff_inter * 4)?;
        let d_h_final = ctx.alloc_bytes(b * d * 4)?;
        let d_target_h = ctx.alloc_bytes(max_swa_slots.max(1) * d * 4)?;
        let d_target_h_step = ctx.alloc_bytes(MAX_LOGIT_ROWS * d * 4)?;
        let d_base_logits = ctx.alloc_bytes(max_k * cfg.vocab * 4)?;
        let d_lc_cat = ctx.alloc_bytes(2 * d * 4)?;
        let d_lc_g = ctx.alloc_bytes(cfg.lc_inter.max(32) * 4)?;
        let d_lc_u = ctx.alloc_bytes(cfg.lc_inter.max(32) * 4)?;
        let d_lc_low = ctx.alloc_bytes(cfg.lc_rank.max(32) * 4)?;
        let d_lc_conf = ctx.alloc_bytes(64)?;
        let d_draft_argmax = ctx.alloc_bytes(64)?;
        let d_anchor_pos = ctx.alloc_bytes(64)?;
        let d_draft_pos = ctx.alloc_bytes(b * 4)?;
        let d_draft_phys = ctx.alloc_bytes(b * 4)?;
        let phys_seq: Vec<i32> = (0..b as i32).collect();
        d_draft_phys.upload_at_async(0, &phys_seq, stream)?;
        stream.synchronize()?;

        let d_part_acc = ctx.alloc_bytes(b * nh * HY4G_SPLIT_KV_MAX * cfg.kv_lora * 4)?;
        let d_part_m = ctx.alloc_bytes(b * nh * HY4G_SPLIT_KV_MAX * 4)?;
        let d_part_l = ctx.alloc_bytes(b * nh * HY4G_SPLIT_KV_MAX * 4)?;
        let h_conf_id = ctx.alloc_pinned_bytes(64)?;

        let weight_bytes = d_weights.bytes();
        Ok(Self {
            cfg,
            _d_weights: d_weights,
            weight_bytes,
            mtp_eh_proj: mk_mat(mtp_eh_off, &w.mtp_eh_proj),
            mtp_enorm_ptr: base + mtp_enorm_off as u64,
            mtp_hnorm_ptr: base + mtp_hnorm_off as u64,
            mtp_gate_ptr: base + mtp_gate_off as u64,
            mtp_gate1_ptr: base + mtp_gate1_off as u64,
            mtp_gate2_ptr: base + mtp_gate2_off as u64,
            layers,
            final_norm_ptr: base + final_norm_off as u64,
            lc_embed_norm_ptr: base + lc_embed_norm_off as u64,
            lc_hidden_norm_ptr: base + lc_hidden_norm_off as u64,
            lc_gate: mk_mat(lc_gate_off, &w.lc_gate),
            lc_up: mk_mat(lc_up_off, &w.lc_up),
            lc_down: mk_mat(lc_down_off, &w.lc_down),
            lc_out: mk_mat(lc_out_off, &w.lc_out),
            lc_slot_scale_host: w.lc_slot_scale.clone(),
            conf_proj_w_ptr: base + conf_proj_w_off as u64,
            conf_proj_b: w.conf_proj_b,
            d_h,
            d_cur,
            d_q8_act,
            d_q_a,
            d_qr,
            d_q_b,
            d_kv_a,
            d_draft_kv,
            d_qa,
            d_ctx,
            d_gate,
            d_o_out,
            d_mlp_g,
            d_mlp_u,
            d_h_final,
            d_target_h,
            d_target_h_step,
            d_base_logits,
            d_lc_cat,
            d_lc_g,
            d_lc_u,
            d_lc_low,
            d_lc_conf,
            d_draft_argmax,
            d_anchor_pos,
            d_draft_pos,
            d_draft_phys,
            d_part_acc,
            d_part_m,
            d_part_l,
            h_conf_id,
            has_hidden: vec![false; max_swa_slots.max(1)],
            body_graphs: LruGraphCache::new(8),
        })
    }

    pub(super) fn vram_bytes(&self) -> usize {
        self.weight_bytes
            + self.d_h.bytes()
            + self.d_cur.bytes()
            + self.d_q8_act.bytes()
            + self.d_q_a.bytes()
            + self.d_qr.bytes()
            + self.d_q_b.bytes()
            + self.d_kv_a.bytes()
            + self.d_draft_kv.bytes()
            + self.d_qa.bytes()
            + self.d_ctx.bytes()
            + self.d_gate.bytes()
            + self.d_o_out.bytes()
            + self.d_mlp_g.bytes()
            + self.d_mlp_u.bytes()
            + self.d_h_final.bytes()
            + self.d_target_h.bytes()
            + self.d_target_h_step.bytes()
            + self.d_base_logits.bytes()
            + self.d_lc_cat.bytes()
            + self.d_lc_g.bytes()
            + self.d_lc_u.bytes()
            + self.d_lc_low.bytes()
            + self.d_lc_conf.bytes()
            + self.d_draft_argmax.bytes()
            + self.d_anchor_pos.bytes()
            + self.d_draft_pos.bytes()
            + self.d_draft_phys.bytes()
            + self.d_part_acc.bytes()
            + self.d_part_m.bytes()
            + self.d_part_l.bytes()
    }
}

impl Hy4GgufRuntime {
    fn launch_dfly21_linear(
        &self,
        w: &GgufDevTensor,
        x_f32: CUdeviceptr,
        x_q8: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        quantize_x: bool,
    ) -> Result<(), String> {
        let is_quant = matches!(
            w.ty,
            GgmlType::Q8_0
                | GgmlType::Q2_K
                | GgmlType::Q3_K
                | GgmlType::Q4_K
                | GgmlType::Q5_K
                | GgmlType::Q6_K
                | GgmlType::Q4_0
                | GgmlType::IQ4_XS
        );
        if is_quant {
            if quantize_x {
                self.kernels
                    .gguf
                    .quantize_q8_1(x_f32, x_q8, m, w.cols, &self.stream)?;
            }
            self.kernels
                .gguf
                .gemv_quant_q8_1(w.ty, false, w.ptr, x_q8, y_f32, m, w.rows, w.cols, &self.stream)
        } else {
            self.kernels
                .gguf
                .gemv_float_f32(w.ty, w.ptr, x_f32, y_f32, m, w.rows, w.cols, &self.stream)
        }
    }

    fn launch_dfly21_rms_resid(
        &self,
        x_dev: CUdeviceptr,
        o_dev: CUdeviceptr,
        norm_w: CUdeviceptr,
        d: usize,
        b: usize,
        eps: f32,
    ) -> Result<(), String> {
        let (mut px, mut po, mut pnw) = (x_dev, o_dev, norm_w);
        let (mut d_i, mut m_i, mut eps_f, mut fr) =
            (d as i32, b as i32, eps, self.fp16_round_flag());
        // SAFETY: x_dev, o_dev cover b * d f32s and norm_w covers d f32s.
        unsafe {
            self.kernels.k_dfly_rms_resid.launch(
                (b as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut px as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut pnw as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut eps_f as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dfly21_body_layers(
        &self,
        dfly: &Dfly21DevState,
        b: usize,
        ring: usize,
        split_kv: usize,
        use_sparse: bool,
    ) -> Result<(), String> {
        let cfg = &dfly.cfg;
        let d = cfg.hidden;
        let nh = cfg.n_heads;
        let kv_q8 = i32::from(matches!(self.kv_pool.dtype, KvDtype::Q8));
        let fp16_r = self.fp16_round_flag();
        let grid_h = div_ceil_u32(nh, 16);
        let n_top = (cfg.target_index_topk / self.cfg.idx_kpool)
            .saturating_sub(1)
            .max(1);

        for (di, dl) in dfly.layers.iter().enumerate() {
            self.launch_rmsnorm(
                dfly.d_h.as_device_ptr(),
                dl.input_norm_ptr,
                dfly.d_cur.as_device_ptr(),
                d,
                b,
                cfg.rms_eps,
                &self.stream,
            )?;
            self.kernels.gguf.quantize_q8_1(
                dfly.d_cur.as_device_ptr(),
                dfly.d_q8_act.as_device_ptr(),
                b,
                d,
                &self.stream,
            )?;
            self.launch_dfly21_linear(
                &dl.q_a,
                dfly.d_cur.as_device_ptr(),
                dfly.d_q8_act.as_device_ptr(),
                dfly.d_q_a.as_device_ptr(),
                b,
                false,
            )?;
            self.launch_dfly21_linear(
                &dl.kv_a,
                dfly.d_cur.as_device_ptr(),
                dfly.d_q8_act.as_device_ptr(),
                dfly.d_kv_a.as_device_ptr(),
                b,
                false,
            )?;
            self.launch_dfly21_linear(
                &dl.linear_gate,
                dfly.d_cur.as_device_ptr(),
                dfly.d_q8_act.as_device_ptr(),
                dfly.d_gate.as_device_ptr(),
                b,
                false,
            )?;
            self.launch_rmsnorm(
                dfly.d_q_a.as_device_ptr(),
                dl.q_a_norm_ptr,
                dfly.d_qr.as_device_ptr(),
                cfg.q_lora,
                b,
                cfg.rms_eps,
                &self.stream,
            )?;
            self.launch_dfly21_linear(
                &dl.q_b,
                dfly.d_qr.as_device_ptr(),
                dfly.d_q8_act.as_device_ptr(),
                dfly.d_q_b.as_device_ptr(),
                b,
                true,
            )?;

            let (mut pkv, mut pnw, mut pdraft, mut pphys, mut ppos) = (
                dfly.d_kv_a.as_device_ptr(),
                dl.kv_a_norm_ptr,
                dfly.d_draft_kv.as_device_ptr(),
                dfly.d_draft_phys.as_device_ptr(),
                dfly.d_draft_pos.as_device_ptr(),
            );
            let (mut b_i, mut th_f, mut eps_f) = (b as i32, cfg.rope_theta as f32, cfg.rms_eps);
            let kv_k = match self.kv_pool.dtype {
                KvDtype::Q8 => &self.kernels.k_kv_write_q8,
                KvDtype::Fp16 => &self.kernels.k_kv_write_f16,
            };
            // SAFETY: draft kv_a, norm_w, draft_kv, draft_phys, and draft_pos cover b tokens.
            unsafe {
                kv_k.launch(
                    (b as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut pkv as *mut _ as *mut c_void,
                        &mut pnw as *mut _ as *mut c_void,
                        &mut pdraft as *mut _ as *mut c_void,
                        &mut pphys as *mut _ as *mut c_void,
                        &mut ppos as *mut _ as *mut c_void,
                        &mut b_i as *mut _ as *mut c_void,
                        &mut th_f as *mut _ as *mut c_void,
                        &mut eps_f as *mut _ as *mut c_void,
                    ],
                )?;
            }

            self.kernels.gguf.mla_prep_q(
                dl.k_b.ty,
                dfly.d_q_b.as_device_ptr(),
                dl.k_b.ptr,
                dfly.d_draft_pos.as_device_ptr(),
                dfly.d_qa.as_device_ptr(),
                b,
                nh,
                cfg.qk_nope,
                cfg.kv_lora,
                cfg.rope_theta as f32,
                &self.stream,
            )?;

            let (mut pqa, mut ptgt, mut psinks, mut pctx, mut pacc, mut pm, mut pl, mut pbt, mut pap) = (
                dfly.d_qa.as_device_ptr(),
                dl.target_kv_ptr,
                dl.sinks_ptr,
                dfly.d_ctx.as_device_ptr(),
                dfly.d_part_acc.as_device_ptr(),
                dfly.d_part_m.as_device_ptr(),
                dfly.d_part_l.as_device_ptr(),
                self.d_block_tables.as_device_ptr(),
                dfly.d_anchor_pos.as_device_ptr(),
            );
            let (mut bs_i, mut kvq8_i, mut fpr_i, mut nh_i, mut skv_i) = (
                KV_BLOCK_SIZE as i32,
                kv_q8,
                fp16_r,
                nh as i32,
                split_kv as i32,
            );
            if use_sparse && di < 5 {
                let top_g_off = (ring * 5 + di) * self.dfly_top_g_stride * 4;
                let (mut ptop, mut ptpos, mut ntop_i, mut itk_i, mut kp_i) = (
                    self.d_dfly_top_g.as_device_ptr() + top_g_off as u64,
                    self.d_dfly_top_g_pos.as_device_ptr(),
                    n_top as i32,
                    cfg.target_index_topk as i32,
                    self.cfg.idx_kpool as i32,
                );
                // SAFETY: dfly sparse paged attention pointers cover b draft queries and cached target sparse keys.
                unsafe {
                    self.kernels.k_dfly_paged_attn_sparse_tc_split.launch(
                        (grid_h, split_kv as u32, b as u32),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut pqa as *mut _ as *mut c_void,
                            &mut ptgt as *mut _ as *mut c_void,
                            &mut pdraft as *mut _ as *mut c_void,
                            &mut psinks as *mut _ as *mut c_void,
                            &mut pctx as *mut _ as *mut c_void,
                            &mut pacc as *mut _ as *mut c_void,
                            &mut pm as *mut _ as *mut c_void,
                            &mut pl as *mut _ as *mut c_void,
                            &mut pbt as *mut _ as *mut c_void,
                            &mut ptop as *mut _ as *mut c_void,
                            &mut ptpos as *mut _ as *mut c_void,
                            &mut bs_i as *mut _ as *mut c_void,
                            &mut pap as *mut _ as *mut c_void,
                            &mut ntop_i as *mut _ as *mut c_void,
                            &mut itk_i as *mut _ as *mut c_void,
                            &mut kp_i as *mut _ as *mut c_void,
                            &mut kvq8_i as *mut _ as *mut c_void,
                            &mut fpr_i as *mut _ as *mut c_void,
                            &mut nh_i as *mut _ as *mut c_void,
                            &mut b_i as *mut _ as *mut c_void,
                            &mut skv_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            } else {
                // SAFETY: dfly paged attention pointers cover b draft queries and target/draft KV caches.
                unsafe {
                    self.kernels.k_dfly_paged_attn_tc_split.launch(
                        (grid_h, split_kv as u32, b as u32),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut pqa as *mut _ as *mut c_void,
                            &mut ptgt as *mut _ as *mut c_void,
                            &mut pdraft as *mut _ as *mut c_void,
                            &mut psinks as *mut _ as *mut c_void,
                            &mut pctx as *mut _ as *mut c_void,
                            &mut pacc as *mut _ as *mut c_void,
                            &mut pm as *mut _ as *mut c_void,
                            &mut pl as *mut _ as *mut c_void,
                            &mut pbt as *mut _ as *mut c_void,
                            &mut bs_i as *mut _ as *mut c_void,
                            &mut pap as *mut _ as *mut c_void,
                            &mut kvq8_i as *mut _ as *mut c_void,
                            &mut fpr_i as *mut _ as *mut c_void,
                            &mut nh_i as *mut _ as *mut c_void,
                            &mut b_i as *mut _ as *mut c_void,
                            &mut skv_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
            if split_kv > 1 {
                // SAFETY: partial buffers hold split_kv partitions for b x nh heads.
                unsafe {
                    self.kernels.k_mla_paged_attn_tc_reduce.launch(
                        (nh as u32, b as u32, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut pacc as *mut _ as *mut c_void,
                            &mut pm as *mut _ as *mut c_void,
                            &mut pl as *mut _ as *mut c_void,
                            &mut pctx as *mut _ as *mut c_void,
                            &mut nh_i as *mut _ as *mut c_void,
                            &mut b_i as *mut _ as *mut c_void,
                            &mut skv_i as *mut _ as *mut c_void,
                            &mut fpr_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }

            self.kernels.gguf.mla_vup_gate(
                dl.v_b.ty,
                dfly.d_ctx.as_device_ptr(),
                dl.v_b.ptr,
                dfly.d_gate.as_device_ptr(),
                dfly.d_q_b.as_device_ptr(),
                b,
                nh,
                cfg.v_head,
                cfg.kv_lora,
                &self.stream,
            )?;
            self.launch_dfly21_linear(
                &dl.o_proj,
                dfly.d_q_b.as_device_ptr(),
                dfly.d_q8_act.as_device_ptr(),
                dfly.d_o_out.as_device_ptr(),
                b,
                true,
            )?;
            self.launch_dfly21_rms_resid(
                dfly.d_h.as_device_ptr(),
                dfly.d_o_out.as_device_ptr(),
                dl.post_proj_norm_ptr,
                d,
                b,
                cfg.rms_eps,
            )?;

            self.launch_rmsnorm(
                dfly.d_h.as_device_ptr(),
                dl.post_attn_norm_ptr,
                dfly.d_cur.as_device_ptr(),
                d,
                b,
                cfg.rms_eps,
                &self.stream,
            )?;
            self.kernels.gguf.quantize_q8_1(
                dfly.d_cur.as_device_ptr(),
                dfly.d_q8_act.as_device_ptr(),
                b,
                d,
                &self.stream,
            )?;
            self.launch_dfly21_linear(
                &dl.mlp_gate,
                dfly.d_cur.as_device_ptr(),
                dfly.d_q8_act.as_device_ptr(),
                dfly.d_mlp_g.as_device_ptr(),
                b,
                false,
            )?;
            self.launch_dfly21_linear(
                &dl.mlp_up,
                dfly.d_cur.as_device_ptr(),
                dfly.d_q8_act.as_device_ptr(),
                dfly.d_mlp_u.as_device_ptr(),
                b,
                false,
            )?;
            self.kernels.gguf.swiglu_unclamped(
                dfly.d_mlp_g.as_device_ptr(),
                dfly.d_mlp_u.as_device_ptr(),
                dfly.d_mlp_g.as_device_ptr(),
                b * cfg.ff_inter,
                &self.stream,
            )?;
            self.launch_dfly21_linear(
                &dl.mlp_down,
                dfly.d_mlp_g.as_device_ptr(),
                dfly.d_q8_act.as_device_ptr(),
                dfly.d_o_out.as_device_ptr(),
                b,
                true,
            )?;
            self.launch_add_vec_f32(
                dfly.d_h.as_device_ptr(),
                dfly.d_o_out.as_device_ptr(),
                b * d,
                &self.stream,
            )?;
        }

        self.launch_rmsnorm(
            dfly.d_h.as_device_ptr(),
            dfly.final_norm_ptr,
            dfly.d_h_final.as_device_ptr(),
            d,
            b,
            cfg.rms_eps,
            &self.stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_tokens_with_history(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        seq: &SeqKvState,
        history: &[i32],
        max_draft: usize,
        _sampling: &SamplingParams,
        _rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        let ring = seq.swa_ring_id;
        let has_ready = self
            .dfly
            .as_ref()
            .is_some_and(|d| ring < d.has_hidden.len() && d.has_hidden[ring]);
        if !has_ready || max_draft == 0 {
            return Ok(Vec::new());
        }

        let t0 = Instant::now();
        let mut k_req = max_draft.min(self.dfly_max_k);
        let mut min_conf = self.dfly_conf_threshold;
        if let Some(ref mut ctrl) = self.dfly_ctrl {
            match ctrl.plan_pre_draft(ring, history, anchor_tok, max_draft) {
                DflyPreDraftAction::Skip => {
                    self.dfly_last_n_confs = 0;
                    self.dfly_last_used_suffix = false;
                    self.dfly_last_draft_ms = 0.0;
                    return Ok(Vec::new());
                }
                DflyPreDraftAction::SuffixDraft(sm) => {
                    self.dfly_last_n_confs = 0;
                    self.dfly_last_used_suffix = true;
                    self.dfly_last_draft_ms = 0.0;
                    let mut out = Vec::with_capacity(sm.len);
                    for j in 0..sm.len {
                        out.push(DraftCandidate {
                            token_id: sm.tokens[j],
                            q_dist: Vec::new(),
                        });
                    }
                    return Ok(out);
                }
                DflyPreDraftAction::RunDfly {
                    k_req: kr,
                    min_conf_j1,
                } => {
                    k_req = kr;
                    min_conf = min_conf_j1;
                }
            }
        }

        let (dfly_max_k_cfg, slot_off, block_size, mask_tok, rms_eps, fuse012, enable_lc, lc_rank, lc_inter, conf_with_lc, conf_b, target_idx_topk) = {
            let Some(ref dfly) = self.dfly else {
                return Ok(Vec::new());
            };
            (
                dfly.cfg.max_draft_k(),
                dfly.cfg.slot_offset(),
                dfly.cfg.block_size,
                dfly.cfg.mask_token_id,
                dfly.cfg.rms_eps,
                dfly.cfg.fuse012,
                dfly.cfg.enable_logit_correction,
                dfly.cfg.lc_rank,
                dfly.cfg.lc_inter,
                dfly.cfg.confidence_head_with_lc,
                dfly.conf_proj_b,
                dfly.cfg.target_index_topk,
            )
        };
        let k_eff = k_req.min(dfly_max_k_cfg).min(DFLY_KMAX);
        if k_eff == 0 {
            return Ok(Vec::new());
        }
        let b = (slot_off + k_eff).min(block_size).max(1);
        let d = self.cfg.hidden;

        let mut init_toks = vec![mask_tok; b];
        init_toks[0] = anchor_tok;
        let d_h_ptr = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?
            .d_h
            .as_device_ptr();
        self.stage_and_embed_rows_to(&init_toks, d_h_ptr)?;

        let bt_row = seq.block_table.as_slice();
        let max_blocks = self.kv_pool.max_dsa_blocks;
        if !bt_row.is_empty() {
            let bt_len = bt_row.len().min(max_blocks);
            let bt_i32: Vec<i32> = bt_row[..bt_len].iter().map(|&x| x as i32).collect();
            self.d_block_tables
                .upload_at_async(0, &bt_i32, &self.stream)?;
            self.bt_shadow[0].clear();
            self.bt_shadow[0].extend_from_slice(&bt_row[..bt_len]);
        }

        let draft_pos: Vec<i32> = (0..b).map(|j| (anchor_pos + j) as i32).collect();
        let anchor_arr = [anchor_pos as i32];
        let use_sparse = self.gpu_indexer_enabled
            && ring < self.dfly_top_g_pos.len()
            && self.dfly_top_g_pos[ring] >= target_idx_topk as i32
            && (anchor_pos as i32) >= target_idx_topk as i32;
        if use_sparse {
            let tp_arr = [self.dfly_top_g_pos[ring]];
            self.d_dfly_top_g_pos
                .upload_at_async(0, &tp_arr, &self.stream)?;
        }

        let dfly_ref = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        dfly_ref
            .d_anchor_pos
            .upload_at_async(0, &anchor_arr, &self.stream)?;
        dfly_ref
            .d_draft_pos
            .upload_at_async(0, &draft_pos, &self.stream)?;

        let target_h_ptr = dfly_ref.d_target_h.as_device_ptr() + (ring * d * 4) as u64;
        self.kernels.gguf.dfly21_fuse012_prep_q8(
            dfly_ref.d_h.as_device_ptr(),
            target_h_ptr,
            dfly_ref.mtp_enorm_ptr,
            dfly_ref.mtp_hnorm_ptr,
            dfly_ref.d_lc_cat.as_device_ptr(),
            dfly_ref.d_q8_act.as_device_ptr(),
            d,
            rms_eps,
            &self.stream,
        )?;
        self.launch_dfly21_linear(
            &dfly_ref.mtp_eh_proj,
            dfly_ref.d_lc_cat.as_device_ptr(),
            dfly_ref.d_q8_act.as_device_ptr(),
            dfly_ref.d_o_out.as_device_ptr(),
            1,
            false,
        )?;
        let (g1, g2) = if fuse012 {
            (dfly_ref.mtp_gate1_ptr, dfly_ref.mtp_gate2_ptr)
        } else {
            (0u64, 0u64)
        };
        self.kernels.gguf.dfly21_fuse012_add(
            dfly_ref.d_h.as_device_ptr(),
            dfly_ref.d_o_out.as_device_ptr(),
            dfly_ref.mtp_gate_ptr,
            g1,
            g2,
            b,
            d,
            &self.stream,
        )?;

        let split_kv = if use_sparse {
            (target_idx_topk / 256).clamp(1, HY4G_SPLIT_KV_MAX)
        } else {
            (anchor_pos / 512).clamp(1, HY4G_SPLIT_KV_MAX)
        };
        let graph_key = (b << 8) | (split_kv << 4) | (ring & 15);
        if self.use_cuda_graphs && !use_sparse {
            let need_capture = self
                .dfly
                .as_ref()
                .is_some_and(|df| !df.body_graphs.contains_key(&graph_key));
            if need_capture {
                self.stream.begin_capture()?;
                let cap_res = {
                    let df = self
                        .dfly
                        .as_ref()
                        .ok_or_else(|| "missing dfly state".to_string())?;
                    self.launch_dfly21_body_layers(df, b, ring, split_kv, false)
                };
                match cap_res {
                    Ok(()) => {
                        let exec = self.stream.end_capture_instantiate()?;
                        if let Some(ref mut df) = self.dfly {
                            df.body_graphs.insert_synced(graph_key, exec, &self.stream)?;
                        }
                    }
                    Err(e) => {
                        let _ = self.stream.end_capture_instantiate();
                        return Err(e);
                    }
                }
            }
            if let Some(ref mut df) = self.dfly {
                if let Some(exec) = df.body_graphs.get(&graph_key) {
                    exec.launch(&self.stream)?;
                }
            }
        } else {
            let df = self
                .dfly
                .as_ref()
                .ok_or_else(|| "missing dfly state".to_string())?;
            self.launch_dfly21_body_layers(df, b, ring, split_kv, use_sparse)?;
        }

        let (h_final_base, base_logits_ptr, slot_scales_host) = {
            let df = self
                .dfly
                .as_ref()
                .ok_or_else(|| "missing dfly state".to_string())?;
            (
                df.d_h_final.as_device_ptr(),
                df.d_base_logits.as_device_ptr(),
                df.lc_slot_scale_host.clone(),
            )
        };
        let slot0_h_ptr = h_final_base + (slot_off * d * 4) as u64;
        self.launch_linear_f32(
            &self.head.lm_head,
            slot0_h_ptr,
            None,
            false,
            base_logits_ptr,
            k_eff,
            &self.stream,
        )?;

        let mut out = Vec::with_capacity(k_eff);
        self.dfly_last_n_confs = 0;
        self.dfly_last_used_suffix = false;
        let mut prev_tok = anchor_tok;
        let vocab = self.cfg.vocab;

        for s in 0..k_eff {
            let hs_ptr = h_final_base + ((slot_off + s) * d * 4) as u64;
            let row_logits_ptr = base_logits_ptr + (s * vocab * 4) as u64;
            if enable_lc {
                let d_cur_ptr = self
                    .dfly
                    .as_ref()
                    .ok_or_else(|| "missing dfly state".to_string())?
                    .d_cur
                    .as_device_ptr();
                self.stage_and_embed_rows_to(&[prev_tok], d_cur_ptr)?;
                let df = self
                    .dfly
                    .as_ref()
                    .ok_or_else(|| "missing dfly state".to_string())?;
                self.kernels.gguf.dfly21_lc_cat_rmsnorm_q8(
                    hs_ptr,
                    d_cur_ptr,
                    df.lc_hidden_norm_ptr,
                    df.lc_embed_norm_ptr,
                    df.d_lc_cat.as_device_ptr(),
                    df.d_q8_act.as_device_ptr(),
                    d,
                    rms_eps,
                    &self.stream,
                )?;
                self.launch_dfly21_linear(
                    &df.lc_gate,
                    df.d_lc_cat.as_device_ptr(),
                    df.d_q8_act.as_device_ptr(),
                    df.d_lc_g.as_device_ptr(),
                    1,
                    false,
                )?;
                self.launch_dfly21_linear(
                    &df.lc_up,
                    df.d_lc_cat.as_device_ptr(),
                    df.d_q8_act.as_device_ptr(),
                    df.d_lc_u.as_device_ptr(),
                    1,
                    false,
                )?;
                self.kernels.gguf.swiglu_unclamped(
                    df.d_lc_g.as_device_ptr(),
                    df.d_lc_u.as_device_ptr(),
                    df.d_lc_g.as_device_ptr(),
                    lc_inter,
                    &self.stream,
                )?;
                self.launch_dfly21_linear(
                    &df.lc_down,
                    df.d_lc_g.as_device_ptr(),
                    df.d_q8_act.as_device_ptr(),
                    df.d_lc_low.as_device_ptr(),
                    1,
                    true,
                )?;
                self.kernels.gguf.dfly21_lc_scale_q8(
                    df.d_lc_low.as_device_ptr(),
                    df.d_q8_act.as_device_ptr(),
                    slot_scales_host[s],
                    lc_rank,
                    &self.stream,
                )?;
                let lc_in_ptr = if df.lc_out.ty == GgmlType::Q8_0 {
                    df.d_q8_act.as_device_ptr()
                } else {
                    df.d_lc_low.as_device_ptr()
                };
                self.kernels.gguf.dfly21_add_out_proj(
                    df.lc_out.ty,
                    row_logits_ptr,
                    df.lc_out.ptr,
                    lc_in_ptr,
                    row_logits_ptr,
                    vocab,
                    lc_rank,
                    &self.stream,
                )?;
            }

            let (conf_rank, lc_low_ptr, conf_w_ptr, conf_out_ptr, argmax_ptr) = {
                let df = self
                    .dfly
                    .as_ref()
                    .ok_or_else(|| "missing dfly state".to_string())?;
                (
                    if conf_with_lc && enable_lc { lc_rank } else { 0 },
                    df.d_lc_low.as_device_ptr(),
                    df.conf_proj_w_ptr,
                    df.d_lc_conf.as_device_ptr(),
                    df.d_draft_argmax.as_device_ptr(),
                )
            };
            self.kernels.gguf.dfly21_conf_lc(
                hs_ptr,
                lc_low_ptr,
                conf_w_ptr,
                conf_b,
                conf_out_ptr,
                d,
                conf_rank,
                &self.stream,
            )?;
            self.kernels
                .gguf
                .argmax_f32(row_logits_ptr, argmax_ptr, 0, vocab, 1, &self.stream)?;

            let (tok_id, conf) = {
                let df = self
                    .dfly
                    .as_mut()
                    .ok_or_else(|| "missing dfly state".to_string())?;
                // SAFETY: h_conf_id is 64-byte pinned buffer holding i32 at 0 and f32 at +4.
                let (id_s, conf_s) = unsafe {
                    let base_h = df.h_conf_id.as_mut_ptr();
                    (
                        core::slice::from_raw_parts_mut(base_h as *mut i32, 1),
                        core::slice::from_raw_parts_mut(base_h.add(4) as *mut f32, 1),
                    )
                };
                df.d_draft_argmax
                    .download_at_async(0, id_s, &self.stream)?;
                df.d_lc_conf.download_at_async(0, conf_s, &self.stream)?;
                self.stream.synchronize()?;
                (id_s[0], conf_s[0])
            };

            if s < DFLY_KMAX {
                self.dfly_last_confs[s] = conf;
                self.dfly_last_n_confs = s + 1;
            }
            if !dfly_should_accept_conf(conf, min_conf) {
                break;
            }
            prev_tok = tok_id;
            out.push(DraftCandidate {
                token_id: tok_id,
                q_dist: Vec::new(),
            });
        }

        let dt_ms = t0.elapsed().as_secs_f32() * 1000.0;
        self.dfly_last_draft_ms = dt_ms;
        self.telemetry.dfly2_us = self
            .telemetry
            .dfly2_us
            .saturating_add((dt_ms * 1000.0) as u64);
        Ok(out)
    }
}
