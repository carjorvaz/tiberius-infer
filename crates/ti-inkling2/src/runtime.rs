use std::ffi::c_void;
use std::path::Path;
use std::time::Instant;

use ti_cpu::worker_pool::PinnedWorkerPool;
use ti_cuda::{validate_sm75_static_smem, CudaContext};
use ti_format::gguf::GgufModel;
use ti_kv::{KvDtype, PagedKvPool, SeqKvState, KV_BLOCK_SIZE};

use crate::attention::{
    apply_final_logit_softcap_inplace_f32, apply_sigmoid_gate_inplace_f32,
    compute_rel_bias_table_f32, gqa_rel_zero_sink_step_f32, l2_clip_heads_f32, log_pos_scale_f32,
    v_rmsnorm_no_gamma_heads_f32,
};
use crate::attn_res::{
    apply_attn_res_block_boundary, attn_res_mix_f32, rmsnorm_no_gamma_f32, rmsnorm_weighted_f32,
};
use crate::config::{
    Inkling2Config, Inkling2KvQuant, Inkling2RuntimeConfig, Inkling2TensorMap,
    INKLING2_DEFAULT_EXPERT_NORM_EPS, INKLING2_LOOP_CTRL_COUNT, INKLING2_SYS_RAM_HARD_CAP_MIB,
};
use crate::dspark::{rnn_markov_step_f32, Inkling2DsparkCpuModel, Inkling2DsparkKvCache};
use crate::loop_state::{
    apply_loop_control_f32, normalize_loop_inputs_f32, Inkling2LoopState, LoopControllerWeights,
    LoopStage, SpecCheckpointPhase, LOOP_CTRL_FFN, LOOP_CTRL_Q,
};
use crate::moe::{
    dequantize_row_any, dot_f32_slice, route_sigmoid_bias_inkling2, situ_activation_f32,
    Inkling2ExpertBank,
};
use crate::ptx::{load_or_compile_inkling2_ptx, INKLING2_MAX_CTA_SMEM_BYTES};
use crate::sconv::{SConvLayerBankSnapshot, SConvSlotState};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Inkling2StepTelemetry {
    pub visits_executed: usize,
    pub cross_pass_controls: usize,
    pub sconv_ops: usize,
    pub routed_expert_evals: usize,
    pub swa_visits: usize,
    pub global_visits: usize,
}

#[derive(Clone, Debug)]
pub struct Inkling2CpuLayer {
    pub phys_layer: usize,
    pub is_swa: bool,
    pub attn_norm: Option<Vec<f32>>,
    pub attn_q_inp_norm: Option<Vec<f32>>,
    pub attn_k_inp_norm: Option<Vec<f32>>,
    pub attn_v_inp_norm: Option<Vec<f32>>,
    pub attn_res_query: Option<Vec<f32>>,
    pub attn_q: Vec<f32>,
    pub attn_k: Vec<f32>,
    pub attn_v: Vec<f32>,
    pub attn_output: Vec<f32>,
    pub attn_gate: Vec<f32>,
    pub attn_q_clip: Vec<f32>,
    pub attn_sink_proj: Vec<f32>,
    pub attn_rel: Vec<f32>,
    pub attn_rel_bias: Vec<f32>,
    pub attn_rel_clip: Vec<f32>,
    pub attn_k_conv: Vec<f32>,
    pub attn_v_conv: Vec<f32>,
    pub attn_k_conv_proj: Option<Vec<f32>>,
    pub attn_v_conv_proj: Option<Vec<f32>>,
    pub attn_post_conv: Vec<f32>,
    pub ffn_res_query: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub ffn_gate_inp: Vec<f32>,
    pub exp_probs_b: Option<Vec<f32>>,
    pub experts: Inkling2ExpertBank,
    pub ffn_post_conv: Vec<f32>,
    pub loop_ctrl: Option<LoopControllerWeights>,
}

#[derive(Clone, Debug)]
pub struct Inkling2CpuModel {
    pub cfg: Inkling2Config,
    pub token_embd: Vec<f32>,
    pub token_embd_norm: Vec<f32>,
    pub output_norm: Vec<f32>,
    pub output_res_query: Vec<f32>,
    pub output: Vec<f32>,
    pub layers: Vec<Inkling2CpuLayer>,
}

fn load_tensor_f32(m: &GgufModel, name: &str, expected_elems: usize) -> Result<Vec<f32>, String> {
    let info = m
        .tensor_info(name)
        .ok_or_else(|| format!("missing GGUF tensor {name}"))?;
    let raw = m
        .tensor_bytes(name)
        .ok_or_else(|| format!("GGUF tensor {name} is not mmap-backed"))?;
    let nelems = info.nelems().ok_or("tensor nelems overflow")? as usize;
    if nelems != expected_elems {
        return Err(format!(
            "tensor {name} nelems={nelems} != expected {expected_elems}"
        ));
    }
    let inner = *info.dims.first().unwrap_or(&1) as usize;
    let rows = nelems / inner;
    let row_bytes = info.ggml_type.nbytes(inner).map_err(|e| e.to_string())?;
    let mut out = vec![0.0f32; nelems];
    for r in 0..rows {
        dequantize_row_any(
            info.ggml_type,
            &raw[r * row_bytes..(r + 1) * row_bytes],
            &mut out[r * inner..(r + 1) * inner],
        )?;
    }
    Ok(out)
}

#[derive(Clone, Copy)]
struct SyncMutF32Ptr(*mut f32);

// SAFETY: Callers guarantee every parallel_for task writes strictly disjoint output row slices.
unsafe impl Sync for SyncMutF32Ptr {}

fn matvec_f32_pool(
    w: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    pool: Option<&PinnedWorkerPool>,
) {
    assert_eq!(w.len(), rows * cols);
    assert_eq!(x.len(), cols);
    assert_eq!(out.len(), rows);
    if rows == 0 {
        return;
    }
    if let Some(p) = pool.filter(|p| p.n_threads() > 1 && rows >= 64) {
        const CHUNK: usize = 16;
        let n_tasks = rows.div_ceil(CHUNK);
        struct ParMatvecCtx<'a> {
            w: &'a [f32],
            x: &'a [f32],
            rows: usize,
            cols: usize,
            out_ptr: SyncMutF32Ptr,
        }
        fn worker(ctx: &ParMatvecCtx<'_>, task_idx: usize) {
            let r0 = task_idx * CHUNK;
            let r1 = (r0 + CHUNK).min(ctx.rows);
            for r in r0..r1 {
                let row = &ctx.w[r * ctx.cols..(r + 1) * ctx.cols];
                let v = dot_f32_slice(row, ctx.x).unwrap_or(0.0);
                // SAFETY: Each task_idx owns strictly disjoint out[r0..r1] within caller's out slice.
                unsafe {
                    *ctx.out_ptr.0.add(r) = v;
                }
            }
        }
        let ctx = ParMatvecCtx {
            w,
            x,
            rows,
            cols,
            out_ptr: SyncMutF32Ptr(out.as_mut_ptr()),
        };
        p.parallel_for(n_tasks, &ctx, worker);
        return;
    }
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        out[r] = dot_f32_slice(row, x).unwrap_or(0.0);
    }
}

fn matvec_f32(w: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    matvec_f32_pool(w, rows, cols, x, out, None);
}

impl Inkling2CpuModel {
    pub fn from_gguf(m: &GgufModel) -> Result<Self, String> {
        let cfg = Inkling2Config::from_gguf(m).map_err(|e| e.to_string())?;
        let tmap = Inkling2TensorMap::from_gguf(m, &cfg).map_err(|e| e.to_string())?;

        let h = cfg.n_embd;
        let vp = cfg.vocab_size_padded;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let rd = cfg.rel_dim();
        let kc = cfg.sconv_kernel_size;
        let rank = cfg.loop_cfg.gate_rank;

        let token_embd = load_tensor_f32(m, &tmap.token_embd.name, vp * h)?;
        let token_embd_norm = load_tensor_f32(m, &tmap.token_embd_norm.name, h)?;
        let output_norm = load_tensor_f32(m, &tmap.output_norm.name, h)?;
        let output_res_query = load_tensor_f32(m, &tmap.output_res_query.name, h)?;
        let output = load_tensor_f32(m, &tmap.output.name, vp * h)?;

        let mut layers = Vec::with_capacity(cfg.n_layer_phys);
        for lt in &tmap.layers {
            let il = lt.phys_layer;
            let is_swa = lt.is_swa;
            let extent = cfg.rel_extent_for_layer(il);

            let attn_norm = match &lt.attn_norm {
                Some(s) => Some(load_tensor_f32(m, &s.name, h)?),
                None => None,
            };
            let attn_q_inp_norm = match &lt.attn_q_inp_norm {
                Some(s) => Some(load_tensor_f32(m, &s.name, h)?),
                None => None,
            };
            let attn_k_inp_norm = match &lt.attn_k_inp_norm {
                Some(s) => Some(load_tensor_f32(m, &s.name, h)?),
                None => None,
            };
            let attn_v_inp_norm = match &lt.attn_v_inp_norm {
                Some(s) => Some(load_tensor_f32(m, &s.name, h)?),
                None => None,
            };
            let attn_res_query = match &lt.attn_res_query {
                Some(s) => Some(load_tensor_f32(m, &s.name, (if is_swa { 1 } else { 3 }) * h)?),
                None => None,
            };

            let attn_q = load_tensor_f32(m, &lt.attn_q.name, qd * h)?;
            let attn_k = load_tensor_f32(m, &lt.attn_k.name, kvd * h)?;
            let attn_v = load_tensor_f32(m, &lt.attn_v.name, kvd * h)?;
            let attn_output = load_tensor_f32(m, &lt.attn_output.name, h * qd)?;
            let attn_gate = load_tensor_f32(m, &lt.attn_gate.name, qd * h)?;
            let attn_q_clip = load_tensor_f32(m, &lt.attn_q_clip.name, qd)?;
            let attn_sink_proj = load_tensor_f32(m, &lt.attn_sink_proj.name, cfg.n_head * h)?;
            let attn_rel = load_tensor_f32(m, &lt.attn_rel.name, rd * h)?;
            let attn_rel_bias = load_tensor_f32(m, &lt.attn_rel_bias.name, extent * cfg.d_rel)?;
            let attn_rel_clip = load_tensor_f32(m, &lt.attn_rel_clip.name, rd)?;
            let attn_k_conv = load_tensor_f32(m, &lt.attn_k_conv.name, kvd * kc)?;
            let attn_v_conv = load_tensor_f32(m, &lt.attn_v_conv.name, kvd * kc)?;
            let attn_k_conv_proj = match &lt.attn_k_conv_proj {
                Some(s) => Some(load_tensor_f32(m, &s.name, (cfg.n_head_kv * kc) * h)?),
                None => None,
            };
            let attn_v_conv_proj = match &lt.attn_v_conv_proj {
                Some(s) => Some(load_tensor_f32(m, &s.name, (cfg.n_head_kv * kc) * h)?),
                None => None,
            };
            let attn_post_conv = load_tensor_f32(m, &lt.attn_post_conv.name, h * kc)?;
            let ffn_res_query = load_tensor_f32(m, &lt.ffn_res_query.name, h)?;
            let ffn_norm = load_tensor_f32(m, &lt.ffn_norm.name, h)?;
            let ffn_gate_inp = load_tensor_f32(m, &lt.ffn_gate_inp.name, cfg.n_expert * h)?;
            let exp_probs_b = match &lt.exp_probs_b {
                Some(s) => Some(load_tensor_f32(m, &s.name, cfg.n_expert)?),
                None => None,
            };

            let gu_bytes = m
                .tensor_bytes(&lt.ffn_gate_up_exps.name)
                .ok_or("ffn_gate_up_exps not mmap-backed")?
                .to_vec();
            let dn_bytes = m
                .tensor_bytes(&lt.ffn_down_exps.name)
                .ok_or("ffn_down_exps not mmap-backed")?
                .to_vec();
            let experts = Inkling2ExpertBank::from_raw(
                lt.ffn_gate_up_exps.ggml_type,
                gu_bytes,
                lt.ffn_down_exps.ggml_type,
                dn_bytes,
                cfg.n_expert,
                h,
                cfg.n_ff_exp,
            )?;

            let ffn_post_conv = load_tensor_f32(m, &lt.ffn_post_conv.name, h * kc)?;

            let loop_ctrl = match &lt.loop_ctrl {
                Some(lct) => {
                    let msg_query =
                        load_tensor_f32(m, &lct.msg_query.name, INKLING2_LOOP_CTRL_COUNT * h)?;
                    let ctrl_down = [
                        load_tensor_f32(m, &lct.ctrl_down[0].name, rank * 2 * h)?,
                        load_tensor_f32(m, &lct.ctrl_down[1].name, rank * 2 * h)?,
                        load_tensor_f32(m, &lct.ctrl_down[2].name, rank * 2 * h)?,
                        load_tensor_f32(m, &lct.ctrl_down[3].name, rank * 2 * h)?,
                    ];
                    let ctrl_gain = [
                        load_tensor_f32(m, &lct.ctrl_gain[0].name, h * rank)?,
                        load_tensor_f32(m, &lct.ctrl_gain[1].name, h * rank)?,
                        load_tensor_f32(m, &lct.ctrl_gain[2].name, h * rank)?,
                        load_tensor_f32(m, &lct.ctrl_gain[3].name, h * rank)?,
                    ];
                    let ctrl_forget = [
                        load_tensor_f32(m, &lct.ctrl_forget[0].name, h * rank)?,
                        load_tensor_f32(m, &lct.ctrl_forget[1].name, h * rank)?,
                        load_tensor_f32(m, &lct.ctrl_forget[2].name, h * rank)?,
                        load_tensor_f32(m, &lct.ctrl_forget[3].name, h * rank)?,
                    ];
                    Some(LoopControllerWeights {
                        msg_query,
                        ctrl_down,
                        ctrl_gain,
                        ctrl_forget,
                        n_embd: h,
                        gate_rank: rank,
                    })
                }
                None => None,
            };

            layers.push(Inkling2CpuLayer {
                phys_layer: il,
                is_swa,
                attn_norm,
                attn_q_inp_norm,
                attn_k_inp_norm,
                attn_v_inp_norm,
                attn_res_query,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                attn_gate,
                attn_q_clip,
                attn_sink_proj,
                attn_rel,
                attn_rel_bias,
                attn_rel_clip,
                attn_k_conv,
                attn_v_conv,
                attn_k_conv_proj,
                attn_v_conv_proj,
                attn_post_conv,
                ffn_res_query,
                ffn_norm,
                ffn_gate_inp,
                exp_probs_b,
                experts,
                ffn_post_conv,
                loop_ctrl,
            });
        }

        Ok(Self {
            cfg,
            token_embd,
            token_embd_norm,
            output_norm,
            output_res_query,
            output,
            layers,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer(
        &self,
        cache_slot: usize,
        phys_layer: usize,
        cur: &[f32],
        blocks: &mut Vec<Vec<f32>>,
        messages: Option<&[Vec<f32>]>,
        loop_ctrl: Option<&LoopControllerWeights>,
        pos: usize,
        tau: f32,
        state: &mut Inkling2LoopState,
        pool: Option<&PinnedWorkerPool>,
        tel: &mut Inkling2StepTelemetry,
    ) -> Result<Vec<f32>, String> {
        let layer = &self.layers[phys_layer];
        let h = self.cfg.n_embd;
        let qd = self.cfg.q_dim();
        let kvd = self.cfg.kv_dim();
        let rd = self.cfg.rel_dim();
        let nh = self.cfg.n_head;
        let nkv = self.cfg.n_head_kv;
        let hd = self.cfg.head_dim;
        let kc = self.cfg.sconv_kernel_size;
        let eps = self.cfg.rms_eps;
        let extent = self.cfg.rel_extent_for_layer(phys_layer);

        let inp_sa = cur;
        let mut inputs = [cur.to_vec(), cur.to_vec(), cur.to_vec()];
        if let Some(ref rq) = layer.attn_res_query {
            let nq = if layer.is_swa { 1 } else { 3 };
            let mixed = attn_res_mix_f32(blocks, cur, rq, nq, eps);
            if layer.is_swa {
                inputs[0].copy_from_slice(&mixed[0]);
                inputs[1].copy_from_slice(&mixed[0]);
                inputs[2].copy_from_slice(&mixed[0]);
            } else {
                inputs[0].copy_from_slice(&mixed[0]);
                inputs[1].copy_from_slice(&mixed[1]);
                inputs[2].copy_from_slice(&mixed[2]);
            }
        }

        if let (Some(msgs), Some(lc)) = (messages, loop_ctrl) {
            let mut ctrl_out = vec![0.0f32; h];
            for j in 0..3 {
                let c_idx = LOOP_CTRL_Q + j;
                apply_loop_control_f32(
                    &inputs[j],
                    &msgs[c_idx],
                    &lc.ctrl_down[c_idx],
                    &lc.ctrl_gain[c_idx],
                    &lc.ctrl_forget[c_idx],
                    h,
                    lc.gate_rank,
                    eps,
                    &mut ctrl_out,
                );
                inputs[j].copy_from_slice(&ctrl_out);
                tel.cross_pass_controls += 1;
            }
        }

        normalize_loop_inputs_f32(
            &mut inputs,
            layer.is_swa,
            messages.is_some(),
            layer.attn_norm.as_deref(),
            layer.attn_q_inp_norm.as_deref(),
            layer.attn_k_inp_norm.as_deref(),
            layer.attn_v_inp_norm.as_deref(),
            eps,
        );

        let mut q_cur = vec![0.0f32; qd];
        let mut k_raw = vec![0.0f32; kvd];
        let mut v_raw = vec![0.0f32; kvd];
        let mut r_cur = vec![0.0f32; rd];
        matvec_f32_pool(&layer.attn_q, qd, h, &inputs[0], &mut q_cur, pool);
        matvec_f32_pool(&layer.attn_k, kvd, h, &inputs[1], &mut k_raw, pool);
        matvec_f32_pool(&layer.attn_v, kvd, h, &inputs[2], &mut v_raw, pool);
        matvec_f32_pool(&layer.attn_rel, rd, h, &inputs[0], &mut r_cur, pool);

        let k_dyn = if let Some(ref kp) = layer.attn_k_conv_proj {
            let mut d = vec![0.0f32; nkv * kc];
            matvec_f32(kp, nkv * kc, h, &inputs[1], &mut d);
            Some(d)
        } else {
            None
        };
        let v_dyn = if let Some(ref vp) = layer.attn_v_conv_proj {
            let mut d = vec![0.0f32; nkv * kc];
            matvec_f32(vp, nkv * kc, h, &inputs[2], &mut d);
            Some(d)
        } else {
            None
        };

        let mut k_cur = vec![0.0f32; kvd];
        let mut v_cur = vec![0.0f32; kvd];
        state.sconv.slot_mut(cache_slot).step_channel_slice(
            0,
            &k_raw,
            &layer.attn_k_conv,
            k_dyn.as_deref().map(|d| (d, nkv)),
            &mut k_cur,
        )?;
        state.sconv.slot_mut(cache_slot).step_channel_slice(
            kvd,
            &v_raw,
            &layer.attn_v_conv,
            v_dyn.as_deref().map(|d| (d, nkv)),
            &mut v_cur,
        )?;
        tel.sconv_ops += 2;

        l2_clip_heads_f32(&mut q_cur, Some(&layer.attn_q_clip), nh, hd, self.cfg.qk_clip);
        l2_clip_heads_f32(&mut k_cur, None, nkv, hd, self.cfg.qk_clip);
        v_rmsnorm_no_gamma_heads_f32(&mut v_cur, nkv, hd, eps);
        l2_clip_heads_f32(
            &mut r_cur,
            Some(&layer.attn_rel_clip),
            nh,
            self.cfg.d_rel,
            self.cfg.rel_clip,
        );

        if !layer.is_swa {
            let t64 = tau as f64;
            for v in &mut q_cur {
                *v = ((*v as f64) * t64) as f32;
            }
            for v in &mut r_cur {
                *v = ((*v as f64) * t64) as f32;
            }
        }

        let mut sinks = vec![0.0f32; nh];
        matvec_f32(&layer.attn_sink_proj, nh, h, &inputs[0], &mut sinks);
        let bias_table =
            compute_rel_bias_table_f32(&r_cur, &layer.attn_rel_bias, &sinks, nh, self.cfg.d_rel, extent);

        state.kv_slots[cache_slot].write(pos, &k_cur, &v_cur)?;
        let mut attn_v = vec![0.0f32; qd];
        gqa_rel_zero_sink_step_f32(
            &q_cur,
            &state.kv_slots[cache_slot],
            &bias_table,
            nh,
            nkv,
            hd,
            pos,
            extent,
            &mut attn_v,
        );

        let mut gate_logits = vec![0.0f32; qd];
        matvec_f32_pool(&layer.attn_gate, qd, h, &inputs[0], &mut gate_logits, pool);
        apply_sigmoid_gate_inplace_f32(&mut attn_v, &gate_logits);

        let mut wo_out = vec![0.0f32; h];
        matvec_f32_pool(&layer.attn_output, h, qd, &attn_v, &mut wo_out, pool);
        let mut attn_out = vec![0.0f32; h];
        state.sconv.slot_mut(cache_slot).step_channel_slice(
            2 * kvd,
            &wo_out,
            &layer.attn_post_conv,
            None,
            &mut attn_out,
        )?;
        tel.sconv_ops += 1;

        let ffn_inp = apply_attn_res_block_boundary(
            phys_layer,
            self.cfg.attn_res_block_size,
            inp_sa,
            &attn_out,
            blocks,
        );

        let Some(mut ffn_cur) =
            attn_res_mix_f32(blocks, &ffn_inp, &layer.ffn_res_query, 1, eps).pop()
        else {
            return Err("attn_res_mix_f32 returned empty ffn output".to_string());
        };
        if let (Some(msgs), Some(lc)) = (messages, loop_ctrl) {
            let mut ctrl_out = vec![0.0f32; h];
            apply_loop_control_f32(
                &ffn_cur,
                &msgs[LOOP_CTRL_FFN],
                &lc.ctrl_down[LOOP_CTRL_FFN],
                &lc.ctrl_gain[LOOP_CTRL_FFN],
                &lc.ctrl_forget[LOOP_CTRL_FFN],
                h,
                lc.gate_rank,
                eps,
                &mut ctrl_out,
            );
            ffn_cur = ctrl_out;
            tel.cross_pass_controls += 1;
        }

        let mut ffn_normed = vec![0.0f32; h];
        rmsnorm_weighted_f32(&ffn_cur, &layer.ffn_norm, eps, &mut ffn_normed);

        let mut router_logits = vec![0.0f32; self.cfg.n_expert];
        matvec_f32(&layer.ffn_gate_inp, self.cfg.n_expert, h, &ffn_normed, &mut router_logits);
        let selected = route_sigmoid_bias_inkling2(
            &router_logits,
            layer.exp_probs_b.as_deref(),
            self.cfg.n_expert_used,
            self.cfg.route_scale,
            INKLING2_DEFAULT_EXPERT_NORM_EPS,
        )?;
        tel.routed_expert_evals += selected.len();

        let mut moe_raw = vec![0.0f32; h];
        layer.experts.eval_routed_moe(
            &selected,
            &ffn_normed,
            self.cfg.situ_beta,
            self.cfg.situ_linear_beta,
            pool,
            &mut moe_raw,
        )?;

        let mut ffn_out = vec![0.0f32; h];
        state.sconv.slot_mut(cache_slot).step_channel_slice(
            2 * kvd + h,
            &moe_raw,
            &layer.ffn_post_conv,
            None,
            &mut ffn_out,
        )?;
        tel.sconv_ops += 1;

        let mut l_out = vec![0.0f32; h];
        for i in 0..h {
            l_out[i] = ((ffn_inp[i] as f64) + (ffn_out[i] as f64)) as f32;
        }

        tel.visits_executed += 1;
        if layer.is_swa {
            tel.swa_visits += 1;
        } else {
            tel.global_visits += 1;
        }
        Ok(l_out)
    }

    pub fn forward_token(
        &self,
        token_id: usize,
        pos: usize,
        state: &mut Inkling2LoopState,
        pool: Option<&PinnedWorkerPool>,
    ) -> Result<(Vec<f32>, Inkling2StepTelemetry, Vec<Vec<f32>>), String> {
        let h = self.cfg.n_embd;
        if token_id >= self.cfg.vocab_size_padded {
            return Err(format!(
                "token_id {token_id} >= vocab_size_padded {}",
                self.cfg.vocab_size_padded
            ));
        }

        let mut cur = vec![0.0f32; h];
        rmsnorm_weighted_f32(
            &self.token_embd[token_id * h..(token_id + 1) * h],
            &self.token_embd_norm,
            self.cfg.rms_eps,
            &mut cur,
        );
        let tau = log_pos_scale_f32(pos, self.cfg.log_scale_floor, self.cfg.log_scale_alpha);

        let mut blocks: Vec<Vec<f32>> = Vec::new();
        let mut prelude_cur: Option<Vec<f32>> = None;
        let mut prelude_blocks: Vec<Vec<f32>> = Vec::new();
        let mut bank: Vec<Vec<f32>> = Vec::new();
        let mut bank_out: Vec<f32> = Vec::new();

        let n_logical = self.cfg.n_logical_layers();
        let mut visit_taps = Vec::with_capacity(n_logical + 1);
        let mut tel = Inkling2StepTelemetry::default();
        let visits = state.schedule.visits.clone();

        for v in visits {
            if matches!(v.stage, LoopStage::Core { pass: 0 })
                && v.phys_layer == self.cfg.loop_cfg.core_start
            {
                prelude_cur = Some(cur.clone());
                prelude_blocks = blocks.clone();
            }
            if v.is_pass_reset {
                let skip = prelude_blocks.len() + 1;
                bank = if blocks.len() > skip {
                    blocks[skip..].to_vec()
                } else {
                    Vec::new()
                };
                bank_out = cur.clone();
                cur = prelude_cur
                    .as_ref()
                    .ok_or("missing prelude state at pass reset")?
                    .clone();
                blocks = prelude_blocks.clone();
            }

            visit_taps.push(cur.clone());

            if v.has_cross_pass_msg {
                let lc = self.layers[v.phys_layer]
                    .loop_ctrl
                    .as_ref()
                    .ok_or("missing loop_ctrl on core layer")?;
                let msgs = attn_res_mix_f32(
                    &bank,
                    &bank_out,
                    &lc.msg_query,
                    INKLING2_LOOP_CTRL_COUNT,
                    self.cfg.rms_eps,
                );
                cur = self.run_layer(
                    v.cache_slot,
                    v.phys_layer,
                    &cur,
                    &mut blocks,
                    Some(&msgs),
                    Some(lc),
                    pos,
                    tau,
                    state,
                    pool,
                    &mut tel,
                )?;
            } else {
                cur = self.run_layer(
                    v.cache_slot,
                    v.phys_layer,
                    &cur,
                    &mut blocks,
                    None,
                    None,
                    pos,
                    tau,
                    state,
                    pool,
                    &mut tel,
                )?;
            }
        }

        let Some(mixed_out) = attn_res_mix_f32(
            &blocks,
            &cur,
            &self.output_res_query,
            1,
            self.cfg.rms_eps,
        )
        .pop() else {
            return Err("attn_res_mix_f32 returned empty final output".to_string());
        };
        let mut final_norm = vec![0.0f32; h];
        rmsnorm_weighted_f32(&mixed_out, &self.output_norm, self.cfg.rms_eps, &mut final_norm);
        visit_taps.push(final_norm.clone());

        let vu = self.cfg.vocab_size_unpadded;
        let mut logits = vec![0.0f32; vu];
        matvec_f32_pool(&self.output[..vu * h], vu, h, &final_norm, &mut logits, pool);
        apply_final_logit_softcap_inplace_f32(&mut logits, self.cfg.final_logit_softcapping);

        state.record_step_committed(pos)?;
        Ok((logits, tel, visit_taps))
    }
}

const MAX_PREFIX_ENTRIES: usize = 8;
const MAX_PREFIX_CACHE_BYTES: usize = 512 * 1024 * 1024;

#[derive(Clone, Debug, Default)]
pub struct Inkling2Telemetry {
    pub gpu_active: bool,
    pub startup_ms: u64,
    pub active_weight_bytes: usize,
    pub vram_used_bytes: usize,
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub steps_total: u64,
    pub cpu_moe_us: u64,
    pub attn_us: u64,
    pub head_us: u64,
    pub dspark_draft_us: u64,
    pub dspark_rounds: u64,
    pub dspark_drafted: u64,
    pub dspark_accepted: u64,
    pub routed_expert_evals: u64,
    pub sconv_ops: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Inkling2StepTimingDelta {
    pub attn_us: u64,
    pub cpu_moe_us: u64,
    pub head_us: u64,
    pub routed_expert_evals: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Inkling2DraftToken {
    pub token_id: i32,
    pub prob: f32,
}

struct Inkling2PrefixEntry {
    adapter_key: u64,
    tokens: Vec<i32>,
    sconv: SConvLayerBankSnapshot,
    slot_k: Vec<Vec<f32>>,
    slot_v: Vec<Vec<f32>>,
    dspark_kv: Option<Inkling2DsparkKvCache>,
    last_f_rnn: Option<Vec<f32>>,
    byte_size: usize,
    last_used_tick: u64,
}

fn top1_softmax_prob(logits: &[f32], best_idx: usize) -> f32 {
    if logits.is_empty() || best_idx >= logits.len() {
        return 1.0;
    }
    let mut max_l = f64::NEG_INFINITY;
    for &v in logits {
        let vf = v as f64;
        if vf > max_l {
            max_l = vf;
        }
    }
    if !max_l.is_finite() {
        return 1.0;
    }
    let mut sum_e = 0.0f64;
    for &v in logits {
        sum_e += ((v as f64) - max_l).exp();
    }
    if sum_e <= 0.0 || !sum_e.is_finite() {
        return 1.0;
    }
    let p = (((logits[best_idx] as f64) - max_l).exp() / sum_e).clamp(0.0, 1.0);
    p as f32
}

pub struct Inkling2Runtime {
    model: Inkling2CpuModel,
    dspark: Option<Inkling2DsparkCpuModel>,
    rt_cfg: Inkling2RuntimeConfig,
    effective_max_context: usize,
    kv_budget_blocks: usize,
    pool: PinnedWorkerPool,
    kv_pool: PagedKvPool,
    loop_states: Vec<Inkling2LoopState>,
    dspark_kvs: Vec<Option<Inkling2DsparkKvCache>>,
    slot_last_f_rnn: Vec<Option<Vec<f32>>>,
    slot_tokens: Vec<Vec<i32>>,
    slot_adapter_keys: Vec<u64>,
    prefix_cache: Vec<Inkling2PrefixEntry>,
    prefix_cache_bytes: usize,
    prefix_tick: u64,
    pending_verify_slot: Option<usize>,
    pending_verify_positions: Vec<usize>,
    pending_verify_sconv: Vec<SConvLayerBankSnapshot>,
    pending_verify_taps: Vec<Vec<Vec<f32>>>,
    telemetry: Inkling2Telemetry,
    pending_timing: Inkling2StepTimingDelta,
}

impl Inkling2Runtime {
    pub fn open(
        gguf_path: &Path,
        dspark_path: Option<&Path>,
        rt_cfg: Inkling2RuntimeConfig,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let gguf = GgufModel::open(gguf_path)
            .map_err(|e| format!("open Inkling2 GGUF {}: {e}", gguf_path.display()))?;
        let cfg = Inkling2Config::from_gguf(&gguf).map_err(|e| e.to_string())?;
        let tmap = Inkling2TensorMap::from_gguf(&gguf, &cfg).map_err(|e| e.to_string())?;
        let active_weight_bytes = tmap.total_model_bytes();
        let model = Inkling2CpuModel::from_gguf(&gguf)?;

        let eff_ds_path = dspark_path.or(rt_cfg.dspark_path.as_deref());
        let dspark = if rt_cfg.dspark_enabled {
            if let Some(dp) = eff_ds_path {
                let ds_gguf = GgufModel::open(dp)
                    .map_err(|e| format!("open Inkling2 DSpark GGUF {}: {e}", dp.display()))?;
                Some(Inkling2DsparkCpuModel::from_gguf(
                    &ds_gguf,
                    model.cfg.n_logical_layers(),
                    model.token_embd.clone(),
                    model.output.clone(),
                )?)
            } else {
                None
            }
        } else {
            None
        };

        let mut rt = Self::from_models(model, dspark, rt_cfg)?;
        rt.telemetry.active_weight_bytes = active_weight_bytes;
        rt.telemetry.startup_ms = t0.elapsed().as_millis() as u64;
        Ok(rt)
    }

    pub fn open_cpu_fallback(
        gguf_path: &Path,
        dspark_path: Option<&Path>,
        rt_cfg: Inkling2RuntimeConfig,
    ) -> Result<Self, String> {
        Self::open(gguf_path, dspark_path, rt_cfg)
    }

    pub fn from_models(
        model: Inkling2CpuModel,
        dspark: Option<Inkling2DsparkCpuModel>,
        rt_cfg: Inkling2RuntimeConfig,
    ) -> Result<Self, String> {
        model.cfg.validate()?;
        if rt_cfg.max_slots == 0 || rt_cfg.max_context == 0 || rt_cfg.n_threads == 0 {
            return Err(format!(
                "invalid Inkling2RuntimeConfig: max_slots={} max_context={} n_threads={}",
                rt_cfg.max_slots, rt_cfg.max_context, rt_cfg.n_threads
            ));
        }
        if let Some(ref ds) = dspark {
            ds.cfg.validate(model.cfg.n_logical_layers())?;
        }
        let effective_max_context = rt_cfg.max_context.min(model.cfg.context_length).max(1);
        let n_slots = rt_cfg.max_slots;
        let per_slot_kv_bytes = model
            .cfg
            .n_logical_layers()
            .checked_mul(effective_max_context)
            .and_then(|v| v.checked_mul(model.cfg.kv_dim()))
            .and_then(|v| v.checked_mul(8))
            .ok_or_else(|| "Inkling2 CPU KV byte estimate overflow".to_string())?;
        let total_kv_bytes = per_slot_kv_bytes
            .checked_mul(n_slots)
            .ok_or_else(|| "Inkling2 total CPU KV byte estimate overflow".to_string())?;
        let ram_cap = INKLING2_SYS_RAM_HARD_CAP_MIB * 1024 * 1024;
        if total_kv_bytes > ram_cap {
            return Err(format!(
                "Inkling2 CPU KV allocation {} MiB exceeds SysRAM hard cap {} MiB (reduce --max-context or --max-slots)",
                total_kv_bytes >> 20,
                INKLING2_SYS_RAM_HARD_CAP_MIB
            ));
        }

        let kv_budget_blocks = n_slots
            .checked_mul(effective_max_context.div_ceil(KV_BLOCK_SIZE))
            .ok_or_else(|| "Inkling2 KV block budget overflow".to_string())?
            .max(1);
        let kv_dtype = match rt_cfg.kv_quant {
            Inkling2KvQuant::Fp16 => KvDtype::Fp16,
            Inkling2KvQuant::Q8_0 => KvDtype::Q8,
        };
        let kv_pool = PagedKvPool::new(
            model.cfg.is_swa.clone(),
            effective_max_context,
            kv_dtype,
            kv_budget_blocks,
            n_slots,
        );

        let mut loop_states = Vec::with_capacity(n_slots);
        let mut dspark_kvs = Vec::with_capacity(n_slots);
        for _ in 0..n_slots {
            loop_states.push(Inkling2LoopState::new(&model.cfg, effective_max_context)?);
            dspark_kvs.push(dspark.as_ref().map(|ds| Inkling2DsparkKvCache::new(&ds.cfg)));
        }

        let active_weight_bytes = (model.token_embd.len() + model.output.len()) * 4
            + model
                .layers
                .iter()
                .map(|l| l.experts.gate_up_raw.len() + l.experts.down_raw.len())
                .sum::<usize>();
        let pool = PinnedWorkerPool::new(rt_cfg.n_threads.max(1));

        Ok(Self {
            model,
            dspark,
            rt_cfg,
            effective_max_context,
            kv_budget_blocks,
            pool,
            kv_pool,
            loop_states,
            dspark_kvs,
            slot_last_f_rnn: vec![None; n_slots],
            slot_tokens: vec![Vec::new(); n_slots],
            slot_adapter_keys: vec![0u64; n_slots],
            prefix_cache: Vec::new(),
            prefix_cache_bytes: 0,
            prefix_tick: 0,
            pending_verify_slot: None,
            pending_verify_positions: Vec::new(),
            pending_verify_sconv: Vec::new(),
            pending_verify_taps: Vec::new(),
            telemetry: Inkling2Telemetry {
                gpu_active: false,
                active_weight_bytes,
                ..Inkling2Telemetry::default()
            },
            pending_timing: Inkling2StepTimingDelta::default(),
        })
    }

    #[inline]
    pub fn config(&self) -> &Inkling2Config {
        &self.model.cfg
    }

    #[inline]
    pub fn runtime_config(&self) -> &Inkling2RuntimeConfig {
        &self.rt_cfg
    }

    #[inline]
    pub fn telemetry(&self) -> &Inkling2Telemetry {
        &self.telemetry
    }

    #[inline]
    pub fn has_dspark(&self) -> bool {
        self.dspark.is_some()
    }

    #[inline]
    pub fn max_dspark_draft(&self) -> usize {
        self.dspark
            .as_ref()
            .map(|ds| ds.cfg.max_draft_tokens())
            .unwrap_or(0)
    }

    #[inline]
    pub fn is_gpu_active(&self) -> bool {
        self.telemetry.gpu_active
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.model.cfg.vocab_size_unpadded
    }

    #[inline]
    pub fn max_context(&self) -> usize {
        self.effective_max_context
    }

    #[inline]
    pub fn kv_window(&self) -> usize {
        self.effective_max_context
    }

    #[inline]
    pub fn kv_budget_blocks(&self) -> usize {
        self.kv_budget_blocks
    }

    #[inline]
    pub fn vram_used_bytes(&self) -> usize {
        self.telemetry.vram_used_bytes
    }

    #[inline]
    pub fn set_cuda_ctx_current(&self) -> Result<(), String> {
        Ok(())
    }

    #[inline]
    pub fn take_step_timing_delta(&mut self) -> Inkling2StepTimingDelta {
        core::mem::take(&mut self.pending_timing)
    }

    fn reset_slot_state(&mut self, slot: usize) {
        if slot < self.loop_states.len() {
            self.loop_states[slot].reset();
            if let Some(ref mut dk) = self.dspark_kvs[slot] {
                dk.reset();
            }
            self.slot_last_f_rnn[slot] = None;
            self.slot_tokens[slot].clear();
        }
        if self.pending_verify_slot == Some(slot) {
            self.pending_verify_slot = None;
            self.pending_verify_positions.clear();
            self.pending_verify_sconv.clear();
            self.pending_verify_taps.clear();
        }
    }

    pub fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        self.allocate_seq_with_adapter(prompt_tokens, 0)
    }

    pub fn allocate_seq_with_adapter(
        &mut self,
        prompt_tokens: &[i32],
        adapter_key: u64,
    ) -> Result<SeqKvState, String> {
        let (mut seq, _swa) = self.kv_pool.allocate_seq_for_adapter(&[], adapter_key)?;
        let sl = seq.swa_ring_id;
        self.reset_slot_state(sl);
        self.slot_adapter_keys[sl] = adapter_key;

        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        for (i, entry) in self.prefix_cache.iter().enumerate() {
            let plen = entry.tokens.len();
            if entry.adapter_key == adapter_key
                && plen > best_len
                && plen < prompt_tokens.len()
                && prompt_tokens[..plen] == entry.tokens[..]
            {
                best_idx = Some(i);
                best_len = plen;
            }
        }

        if let Some(idx) = best_idx {
            self.prefix_tick = self.prefix_tick.saturating_add(1);
            let tick = self.prefix_tick;
            if let Err(e) = self.kv_pool.reserve_positions(&mut seq, best_len) {
                self.kv_pool.free_seq(seq);
                return Err(e);
            }
            let entry = &mut self.prefix_cache[idx];
            entry.last_used_tick = tick;
            let st = &mut self.loop_states[sl];
            for (dst_slot, (sk, sv)) in st
                .kv_slots
                .iter_mut()
                .zip(entry.slot_k.iter().zip(entry.slot_v.iter()))
            {
                dst_slot.k[..sk.len()].copy_from_slice(sk);
                dst_slot.v[..sv.len()].copy_from_slice(sv);
                dst_slot.len = best_len;
            }
            if let Err(e) = st.sconv.restore(&entry.sconv) {
                self.kv_pool.free_seq(seq);
                return Err(e);
            }
            st.seq_len = best_len;
            self.dspark_kvs[sl] = entry.dspark_kv.clone();
            self.slot_last_f_rnn[sl] = entry.last_f_rnn.clone();
            self.slot_tokens[sl] = entry.tokens.clone();
            seq.cached_tokens = best_len;
        }
        Ok(seq)
    }

    pub fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        self.kv_pool.reserve_positions(seq, add_tokens)
    }

    pub fn rollback_reserved_positions(&mut self, seq: &mut SeqKvState, orig_len: usize) {
        self.kv_pool.rollback_seq(seq, orig_len);
        let sl = seq.swa_ring_id;
        if sl < self.loop_states.len() {
            if self.loop_states[sl].phase != SpecCheckpointPhase::Idle {
                let _ = self.loop_states[sl].rollback_speculate();
            } else {
                for kv in &mut self.loop_states[sl].kv_slots {
                    kv.truncate(orig_len);
                }
                self.loop_states[sl].seq_len = orig_len.min(self.loop_states[sl].seq_len);
            }
            if let Some(ref mut dk) = self.dspark_kvs[sl] {
                dk.rollback(orig_len);
            }
            self.slot_tokens[sl].truncate(orig_len);
            if self.pending_verify_slot == Some(sl) {
                self.pending_verify_slot = None;
                self.pending_verify_positions.clear();
                self.pending_verify_sconv.clear();
                self.pending_verify_taps.clear();
            }
        }
    }

    pub fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        let sl = seq.swa_ring_id;
        if sl >= self.loop_states.len() {
            return;
        }
        let st = &self.loop_states[sl];
        if st.phase != SpecCheckpointPhase::Idle || st.seq_len == 0 {
            return;
        }
        let plen = st.seq_len.min(full_tokens.len());
        if plen < KV_BLOCK_SIZE {
            return;
        }
        let adapter_key = self.slot_adapter_keys[sl];
        let kv_dim = self.model.cfg.kv_dim();
        let kv_elems_per_slot = plen.saturating_mul(kv_dim);
        let byte_size = st
            .kv_slots
            .len()
            .saturating_mul(kv_elems_per_slot)
            .saturating_mul(8);
        if byte_size == 0 || byte_size > MAX_PREFIX_CACHE_BYTES / 2 {
            return;
        }
        let tok_slice = &full_tokens[..plen];
        if self
            .prefix_cache
            .iter()
            .any(|e| e.adapter_key == adapter_key && e.tokens.as_slice() == tok_slice)
        {
            return;
        }
        let mut slot_k = Vec::with_capacity(st.kv_slots.len());
        let mut slot_v = Vec::with_capacity(st.kv_slots.len());
        for kv in &st.kv_slots {
            if kv.len < plen {
                return;
            }
            slot_k.push(kv.k[..kv_elems_per_slot].to_vec());
            slot_v.push(kv.v[..kv_elems_per_slot].to_vec());
        }
        self.prefix_tick = self.prefix_tick.saturating_add(1);
        let entry = Inkling2PrefixEntry {
            adapter_key,
            tokens: tok_slice.to_vec(),
            sconv: st.sconv.snapshot(),
            slot_k,
            slot_v,
            dspark_kv: self.dspark_kvs[sl].clone(),
            last_f_rnn: self.slot_last_f_rnn[sl].clone(),
            byte_size,
            last_used_tick: self.prefix_tick,
        };
        while !self.prefix_cache.is_empty()
            && (self.prefix_cache.len() >= MAX_PREFIX_ENTRIES
                || self.prefix_cache_bytes.saturating_add(entry.byte_size) > MAX_PREFIX_CACHE_BYTES)
        {
            if let Some((lru_idx, _)) = self
                .prefix_cache
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used_tick)
            {
                let removed = self.prefix_cache.remove(lru_idx);
                self.prefix_cache_bytes =
                    self.prefix_cache_bytes.saturating_sub(removed.byte_size);
            } else {
                break;
            }
        }
        self.prefix_cache_bytes = self.prefix_cache_bytes.saturating_add(entry.byte_size);
        self.prefix_cache.push(entry);
    }

    pub fn free_seq(&mut self, seq: SeqKvState) {
        let sl = seq.swa_ring_id;
        self.reset_slot_state(sl);
        if sl < self.slot_adapter_keys.len() {
            self.slot_adapter_keys[sl] = 0;
        }
        self.kv_pool.free_seq(seq);
    }

    pub fn step_batch(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        seq_states: &[&SeqKvState],
        _phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        let n = tokens.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if n != positions.len() || n != seq_states.len() {
            return Err("Inkling2Runtime::step_batch slice length mismatch".to_string());
        }
        for &lr in logit_rows {
            if lr >= n {
                return Err(format!(
                    "Inkling2Runtime::step_batch logit_row {lr} >= batch_len {n}"
                ));
            }
        }
        let first_slot = seq_states[0].swa_ring_id;
        let all_same_slot = seq_states.iter().all(|s| s.swa_ring_id == first_slot);
        let is_spec_verify = all_same_slot && logit_rows.len() > 1 && n <= 16;

        if is_spec_verify {
            if first_slot >= self.loop_states.len() {
                return Err(format!("invalid Inkling2 slot {first_slot}"));
            }
            if self.loop_states[first_slot].phase == SpecCheckpointPhase::Idle {
                self.loop_states[first_slot].begin_speculate(n)?;
            }
            self.pending_verify_slot = Some(first_slot);
            self.pending_verify_positions.clear();
            self.pending_verify_sconv.clear();
            self.pending_verify_taps.clear();
        }

        let t0 = Instant::now();
        let vocab = self.vocab_size();
        let mut row_logits: Vec<Option<Vec<f32>>> = vec![None; n];
        let mut step_routed_evals = 0u64;
        let mut step_sconv_ops = 0u64;

        for idx in 0..n {
            let sl = seq_states[idx].swa_ring_id;
            if sl >= self.loop_states.len() {
                return Err(format!("invalid Inkling2 slot {sl}"));
            }
            let tok = usize::try_from(tokens[idx])
                .map_err(|_| format!("negative token id {}", tokens[idx]))?;
            let pos = usize::try_from(positions[idx])
                .map_err(|_| format!("negative position {}", positions[idx]))?;
            let (logits, tel, visit_taps) =
                self.model
                    .forward_token(tok, pos, &mut self.loop_states[sl], Some(&self.pool))?;
            step_routed_evals = step_routed_evals.saturating_add(tel.routed_expert_evals as u64);
            step_sconv_ops = step_sconv_ops.saturating_add(tel.sconv_ops as u64);

            if is_spec_verify {
                self.pending_verify_positions.push(pos);
                self.pending_verify_sconv
                    .push(self.loop_states[sl].sconv.snapshot());
                if let Some(ref ds) = self.dspark {
                    let mut taps = Vec::with_capacity(ds.cfg.target_layer_ids.len());
                    for &tid in &ds.cfg.target_layer_ids {
                        let tap = visit_taps
                            .get(tid)
                            .ok_or_else(|| format!("missing DSpark tap {tid}"))?;
                        taps.push(tap.clone());
                    }
                    self.pending_verify_taps.push(taps);
                }
            } else if let Some(ref ds) = self.dspark {
                if let Some(ref mut dk) = self.dspark_kvs[sl] {
                    let mut tap_refs: Vec<&[f32]> =
                        Vec::with_capacity(ds.cfg.target_layer_ids.len());
                    for &tid in &ds.cfg.target_layer_ids {
                        let tap = visit_taps
                            .get(tid)
                            .ok_or_else(|| format!("missing DSpark tap {tid}"))?;
                        tap_refs.push(tap.as_slice());
                    }
                    let f_rnn = ds.inject_context(dk, pos, &tap_refs)?;
                    self.slot_last_f_rnn[sl] = Some(f_rnn);
                }
            }

            self.slot_tokens[sl].push(tokens[idx]);
            if logit_rows.contains(&idx) {
                row_logits[idx] = Some(logits);
            }
        }

        let elapsed_us = t0.elapsed().as_micros() as u64;
        self.telemetry.steps_total = self.telemetry.steps_total.saturating_add(1);
        self.telemetry.cpu_moe_us = self.telemetry.cpu_moe_us.saturating_add(elapsed_us);
        self.telemetry.routed_expert_evals = self
            .telemetry
            .routed_expert_evals
            .saturating_add(step_routed_evals);
        self.telemetry.sconv_ops = self.telemetry.sconv_ops.saturating_add(step_sconv_ops);
        if n == 1 || is_spec_verify {
            self.telemetry.decode_tokens =
                self.telemetry.decode_tokens.saturating_add(n as u64);
        } else {
            self.telemetry.prefill_tokens =
                self.telemetry.prefill_tokens.saturating_add(n as u64);
        }
        self.pending_timing = Inkling2StepTimingDelta {
            attn_us: 0,
            cpu_moe_us: elapsed_us,
            head_us: 0,
            routed_expert_evals: step_routed_evals,
        };

        let mut flat = Vec::with_capacity(logit_rows.len().saturating_mul(vocab));
        for &lr in logit_rows {
            let row = row_logits[lr]
                .as_ref()
                .ok_or_else(|| format!("missing logit row {lr} in Inkling2 step_batch"))?;
            flat.extend_from_slice(row);
        }
        Ok(flat)
    }

    pub fn draft_tokens_greedy(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        seq: &SeqKvState,
        max_draft: usize,
    ) -> Result<Vec<Inkling2DraftToken>, String> {
        let Some(ref ds) = self.dspark else {
            return Ok(Vec::new());
        };
        if max_draft == 0 || anchor_pos + 1 >= self.effective_max_context {
            return Ok(Vec::new());
        }
        let sl = seq.swa_ring_id;
        if sl >= self.loop_states.len() {
            return Err(format!("invalid Inkling2 slot {sl}"));
        }
        let Some(ref dk) = self.dspark_kvs[sl] else {
            return Ok(Vec::new());
        };
        let Some(ref f_rnn) = self.slot_last_f_rnn[sl] else {
            return Ok(Vec::new());
        };
        let anchor_u = usize::try_from(anchor_tok)
            .map_err(|_| format!("negative anchor_tok {anchor_tok}"))?;
        let avail = self.effective_max_context.saturating_sub(anchor_pos + 1);
        let n_draft = max_draft.min(ds.cfg.max_draft_tokens()).min(avail);
        if n_draft == 0 {
            return Ok(Vec::new());
        }
        let t0 = Instant::now();
        let (toks, logits_list) =
            ds.draft_block_greedy(dk, anchor_u, anchor_pos, f_rnn, n_draft + 1)?;
        let elapsed_us = t0.elapsed().as_micros() as u64;
        self.telemetry.dspark_draft_us = self.telemetry.dspark_draft_us.saturating_add(elapsed_us);
        self.telemetry.dspark_rounds = self.telemetry.dspark_rounds.saturating_add(1);

        let mut out = Vec::with_capacity(toks.len());
        for (tok, logits) in toks.into_iter().zip(logits_list.into_iter()) {
            let prob = top1_softmax_prob(&logits, tok);
            out.push(Inkling2DraftToken {
                token_id: tok as i32,
                prob,
            });
        }
        Ok(out)
    }

    pub fn finish_spec_verify(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        accepted_row: usize,
        _rollback_from: usize,
    ) -> Result<(), String> {
        let sl = seq.swa_ring_id;
        if sl >= self.loop_states.len() {
            return Err(format!("invalid Inkling2 slot {sl}"));
        }
        self.kv_pool.rollback_seq(seq, new_len);
        if self.pending_verify_slot == Some(sl) {
            let sconv_snap = self.pending_verify_sconv.get(accepted_row).cloned();
            let saved_len = match self.loop_states[sl].phase {
                SpecCheckpointPhase::Speculating { saved_seq_len, .. } => Some(saved_seq_len),
                SpecCheckpointPhase::Idle => None,
            };
            if let Some(base_len) = saved_len {
                let accepted_steps = new_len.saturating_sub(base_len);
                let _ = self.loop_states[sl]
                    .commit_speculate(accepted_steps, sconv_snap.as_ref())?;
            } else {
                if let Some(ref snap) = sconv_snap {
                    self.loop_states[sl].sconv.restore(snap)?;
                }
                for kv in &mut self.loop_states[sl].kv_slots {
                    kv.truncate(new_len);
                }
                self.loop_states[sl].seq_len = new_len;
            }
            if let Some(ref ds) = self.dspark {
                if let Some(ref mut dk) = self.dspark_kvs[sl] {
                    let take = (accepted_row + 1)
                        .min(self.pending_verify_taps.len())
                        .min(self.pending_verify_positions.len());
                    for i in 0..take {
                        let tap_refs: Vec<&[f32]> = self.pending_verify_taps[i]
                            .iter()
                            .map(Vec::as_slice)
                            .collect();
                        let f_rnn = ds.inject_context(dk, self.pending_verify_positions[i], &tap_refs)?;
                        self.slot_last_f_rnn[sl] = Some(f_rnn);
                    }
                }
            }
            self.pending_verify_slot = None;
            self.pending_verify_positions.clear();
            self.pending_verify_sconv.clear();
            self.pending_verify_taps.clear();
        } else {
            for kv in &mut self.loop_states[sl].kv_slots {
                kv.truncate(new_len);
            }
            self.loop_states[sl].seq_len = new_len.min(self.loop_states[sl].seq_len);
            if let Some(ref mut dk) = self.dspark_kvs[sl] {
                dk.rollback(new_len);
            }
        }
        self.slot_tokens[sl].truncate(new_len);
        Ok(())
    }

    pub fn notify_spec_outcome(&mut self, drafted: usize, accepted: usize) {
        self.telemetry.dspark_drafted = self
            .telemetry
            .dspark_drafted
            .saturating_add(drafted as u64);
        self.telemetry.dspark_accepted = self
            .telemetry
            .dspark_accepted
            .saturating_add(accepted as u64);
    }
}

#[derive(Clone, Debug)]
pub struct Inkling2KernelSelfTestReport {
    pub device_name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub rmsnorm_rel_l2: f64,
    pub l2_clip_rel_l2: f64,
    pub sconv4_rel_l2: f64,
    pub situ_rel_l2: f64,
    pub det_gemv_rel_l2: f64,
    pub det_gemv_m1_m4_bit_exact: bool,
    pub markov_rel_l2: f64,
}

fn rel_l2_f32(got: &[f32], expected: &[f32]) -> f64 {
    let mut diff = 0.0f64;
    let mut norm = 0.0f64;
    for (&g, &e) in got.iter().zip(expected.iter()) {
        let d = (g as f64) - (e as f64);
        diff += d * d;
        norm += (e as f64) * (e as f64);
    }
    (diff / (norm + 1e-12)).sqrt()
}

pub fn verify_inkling2_sm75_kernels(device_id: i32) -> Result<Inkling2KernelSelfTestReport, String> {
    validate_sm75_static_smem(INKLING2_MAX_CTA_SMEM_BYTES)?;
    let ctx = CudaContext::new(device_id)?;
    let info = ctx.device_info(device_id)?;
    let ptx = load_or_compile_inkling2_ptx()?;
    let module = ctx.load_ptx(&ptx)?;
    let stream = ctx.new_stream()?;

    let n = 256usize;
    let x_host: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.17).sin() * 2.1).collect();
    let mut rms_ref = vec![0.0f32; n];
    rmsnorm_no_gamma_f32(&x_host, 1e-6, &mut rms_ref);

    let d_x = ctx.alloc_bytes(n * 4)?;
    let d_out = ctx.alloc_bytes(n * 4)?;
    d_x.upload_async(&x_host, &stream)?;
    let f_rms = module.function("k_inkling2_rmsnorm_f32")?;
    let mut p_x = d_x.as_device_ptr();
    let mut p_null: u64 = 0;
    let mut p_out = d_out.as_device_ptr();
    let mut n_i32 = n as i32;
    let mut eps_f32 = 1e-6f32;
    let mut params_rms: [*mut c_void; 5] = [
        &mut p_x as *mut _ as *mut c_void,
        &mut p_null as *mut _ as *mut c_void,
        &mut p_out as *mut _ as *mut c_void,
        &mut n_i32 as *mut _ as *mut c_void,
        &mut eps_f32 as *mut _ as *mut c_void,
    ];
    // SAFETY: Kernel ABI matches k_inkling2_rmsnorm_f32 and buffers remain live until stream sync.
    unsafe {
        f_rms.launch((1, 1, 1), (256, 1, 1), 0, &stream, &mut params_rms)?;
    }
    let mut rms_gpu = vec![0.0f32; n];
    d_out.download_async(&mut rms_gpu, &stream)?;
    stream.synchronize()?;
    let rmsnorm_rel_l2 = rel_l2_f32(&rms_gpu, &rms_ref);

    let n_heads = 4usize;
    let head_dim = 64usize;
    let mut clip_ref = x_host.clone();
    let sc_host: Vec<f32> = (0..n).map(|i| 0.8 + 0.4 * ((i as f32) * 0.11).cos()).collect();
    l2_clip_heads_f32(&mut clip_ref, Some(&sc_host), n_heads, head_dim, 4.0);
    let d_clip = ctx.alloc_bytes(n * 4)?;
    let d_sc = ctx.alloc_bytes(n * 4)?;
    d_clip.upload_async(&x_host, &stream)?;
    d_sc.upload_async(&sc_host, &stream)?;
    let f_clip = module.function("k_inkling2_l2_clip_f32")?;
    let mut p_clip = d_clip.as_device_ptr();
    let mut p_sc = d_sc.as_device_ptr();
    let mut nh_i32 = n_heads as i32;
    let mut hd_i32 = head_dim as i32;
    let mut thr_f32 = 4.0f32;
    let mut params_clip: [*mut c_void; 5] = [
        &mut p_clip as *mut _ as *mut c_void,
        &mut p_sc as *mut _ as *mut c_void,
        &mut nh_i32 as *mut _ as *mut c_void,
        &mut hd_i32 as *mut _ as *mut c_void,
        &mut thr_f32 as *mut _ as *mut c_void,
    ];
    // SAFETY: Kernel ABI matches k_inkling2_l2_clip_f32 and buffers remain live until stream sync.
    unsafe {
        f_clip.launch((n_heads as u32, 1, 1), (64, 1, 1), 0, &stream, &mut params_clip)?;
    }
    let mut clip_gpu = vec![0.0f32; n];
    d_clip.download_async(&mut clip_gpu, &stream)?;
    stream.synchronize()?;
    let l2_clip_rel_l2 = rel_l2_f32(&clip_gpu, &clip_ref);

    let n_ch = 64usize;
    let sc_heads = 4usize;
    let cur_c: Vec<f32> = (0..n_ch).map(|i| ((i as f32) * 0.19).sin()).collect();
    let sw_c: Vec<f32> = (0..n_ch * 4).map(|i| ((i as f32) * 0.07).cos() * 0.4).collect();
    let dt_c: Vec<f32> = (0..sc_heads * 4).map(|i| ((i as f32) * 0.23).sin() * 0.3).collect();
    let mut sc_state = SConvSlotState::new(4, n_ch)?;
    let mut sc_ref = vec![0.0f32; n_ch];
    sc_state.step_channel_slice(0, &cur_c, &sw_c, Some((&dt_c, sc_heads)), &mut sc_ref)?;

    let d_ccur = ctx.alloc_bytes(n_ch * 4)?;
    let d_chist = ctx.alloc_bytes(n_ch * 3 * 4)?;
    let d_csw = ctx.alloc_bytes(sw_c.len() * 4)?;
    let d_cdt = ctx.alloc_bytes(dt_c.len() * 4)?;
    let d_cout = ctx.alloc_bytes(n_ch * 4)?;
    let zero_hist = vec![0.0f32; n_ch * 3];
    d_ccur.upload_async(&cur_c, &stream)?;
    d_chist.upload_async(&zero_hist, &stream)?;
    d_csw.upload_async(&sw_c, &stream)?;
    d_cdt.upload_async(&dt_c, &stream)?;
    let f_sconv = module.function("k_inkling2_sconv4_f32")?;
    let mut p_ccur = d_ccur.as_device_ptr();
    let mut p_chist = d_chist.as_device_ptr();
    let mut p_csw = d_csw.as_device_ptr();
    let mut p_cdt = d_cdt.as_device_ptr();
    let mut p_cout = d_cout.as_device_ptr();
    let mut nch_i32 = n_ch as i32;
    let mut sch_i32 = sc_heads as i32;
    let mut has_dyn = 1i32;
    let mut params_sc: [*mut c_void; 8] = [
        &mut p_ccur as *mut _ as *mut c_void,
        &mut p_chist as *mut _ as *mut c_void,
        &mut p_csw as *mut _ as *mut c_void,
        &mut p_cdt as *mut _ as *mut c_void,
        &mut p_cout as *mut _ as *mut c_void,
        &mut nch_i32 as *mut _ as *mut c_void,
        &mut sch_i32 as *mut _ as *mut c_void,
        &mut has_dyn as *mut _ as *mut c_void,
    ];
    // SAFETY: Kernel ABI matches k_inkling2_sconv4_f32 and buffers remain live until stream sync.
    unsafe {
        f_sconv.launch((1, 1, 1), (64, 1, 1), 0, &stream, &mut params_sc)?;
    }
    let mut sc_gpu = vec![0.0f32; n_ch];
    d_cout.download_async(&mut sc_gpu, &stream)?;
    stream.synchronize()?;
    let sconv4_rel_l2 = rel_l2_f32(&sc_gpu, &sc_ref);

    let g_in: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.21).sin() * 3.0).collect();
    let u_in: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).cos() * 12.0).collect();
    let situ_ref: Vec<f32> = g_in
        .iter()
        .zip(u_in.iter())
        .map(|(&g, &u)| situ_activation_f32(g, u, 4.0, 25.0))
        .collect();
    let d_g = ctx.alloc_bytes(n * 4)?;
    let d_u = ctx.alloc_bytes(n * 4)?;
    let d_so = ctx.alloc_bytes(n * 4)?;
    d_g.upload_async(&g_in, &stream)?;
    d_u.upload_async(&u_in, &stream)?;
    let f_situ = module.function("k_inkling2_situ_f32")?;
    let mut p_g = d_g.as_device_ptr();
    let mut p_u = d_u.as_device_ptr();
    let mut p_so = d_so.as_device_ptr();
    let mut beta_f32 = 4.0f32;
    let mut lbeta_f32 = 25.0f32;
    let mut params_situ: [*mut c_void; 6] = [
        &mut p_g as *mut _ as *mut c_void,
        &mut p_u as *mut _ as *mut c_void,
        &mut p_so as *mut _ as *mut c_void,
        &mut n_i32 as *mut _ as *mut c_void,
        &mut beta_f32 as *mut _ as *mut c_void,
        &mut lbeta_f32 as *mut _ as *mut c_void,
    ];
    // SAFETY: Kernel ABI matches k_inkling2_situ_f32 and buffers remain live until stream sync.
    unsafe {
        f_situ.launch((1, 1, 1), (256, 1, 1), 0, &stream, &mut params_situ)?;
    }
    let mut situ_gpu = vec![0.0f32; n];
    d_so.download_async(&mut situ_gpu, &stream)?;
    stream.synchronize()?;
    let situ_rel_l2 = rel_l2_f32(&situ_gpu, &situ_ref);

    let gm_n = 32usize;
    let gm_k = 1152usize;
    let w_mat: Vec<f32> = (0..gm_n * gm_k).map(|i| ((i as f32) * 0.013).sin() * 0.25).collect();
    let x_m4: Vec<f32> = (0..4 * gm_k).map(|i| ((i as f32) * 0.029).cos() * 0.7).collect();
    let mut gemv_ref = vec![0.0f32; gm_n];
    matvec_f32(&w_mat, gm_n, gm_k, &x_m4[..gm_k], &mut gemv_ref);

    let d_gw = ctx.alloc_bytes(w_mat.len() * 4)?;
    let d_gx = ctx.alloc_bytes(x_m4.len() * 4)?;
    let d_go1 = ctx.alloc_bytes(gm_n * 4)?;
    let d_go4 = ctx.alloc_bytes(4 * gm_n * 4)?;
    d_gw.upload_async(&w_mat, &stream)?;
    d_gx.upload_async(&x_m4, &stream)?;
    let f_gemv = module.function("k_inkling2_gemv_det_kt576_f32")?;
    let mut p_gw = d_gw.as_device_ptr();
    let mut p_gx = d_gx.as_device_ptr();
    let mut p_go1 = d_go1.as_device_ptr();
    let mut p_go4 = d_go4.as_device_ptr();
    let mut m1_i32 = 1i32;
    let mut m4_i32 = 4i32;
    let mut gn_i32 = gm_n as i32;
    let mut gk_i32 = gm_k as i32;
    let mut params_g1: [*mut c_void; 6] = [
        &mut p_gw as *mut _ as *mut c_void,
        &mut p_gx as *mut _ as *mut c_void,
        &mut p_go1 as *mut _ as *mut c_void,
        &mut m1_i32 as *mut _ as *mut c_void,
        &mut gn_i32 as *mut _ as *mut c_void,
        &mut gk_i32 as *mut _ as *mut c_void,
    ];
    let mut params_g4: [*mut c_void; 6] = [
        &mut p_gw as *mut _ as *mut c_void,
        &mut p_gx as *mut _ as *mut c_void,
        &mut p_go4 as *mut _ as *mut c_void,
        &mut m4_i32 as *mut _ as *mut c_void,
        &mut gn_i32 as *mut _ as *mut c_void,
        &mut gk_i32 as *mut _ as *mut c_void,
    ];
    // SAFETY: Kernel ABI matches k_inkling2_gemv_det_kt576_f32 and buffers remain live until stream sync.
    unsafe {
        f_gemv.launch((gm_n as u32, 1, 1), (128, 1, 1), 0, &stream, &mut params_g1)?;
        f_gemv.launch((gm_n as u32, 1, 1), (128, 1, 1), 0, &stream, &mut params_g4)?;
    }
    let mut gpu_m1 = vec![0.0f32; gm_n];
    let mut gpu_m4 = vec![0.0f32; 4 * gm_n];
    d_go1.download_async(&mut gpu_m1, &stream)?;
    d_go4.download_async(&mut gpu_m4, &stream)?;
    stream.synchronize()?;
    let det_gemv_rel_l2 = rel_l2_f32(&gpu_m1, &gemv_ref);
    let det_gemv_m1_m4_bit_exact = (0..gm_n).all(|i| gpu_m1[i].to_bits() == gpu_m4[i].to_bits());

    let rank = 16usize;
    let vocab = 64usize;
    let mut st_ref = vec![0.0f32; rank];
    let w1_p: Vec<f32> = (0..rank).map(|i| ((i as f32) * 0.11).sin() * 0.4).collect();
    let hid_p: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.09).cos() * 0.4).collect();
    let fr_p: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.15).sin() * 0.4).collect();
    let nj = 2 * rank + 64;
    let jw: Vec<f32> = (0..3 * rank * nj).map(|i| ((i as f32) * 0.03).sin() * 0.15).collect();
    let jb: Vec<f32> = (0..3 * rank).map(|i| ((i as f32) * 0.05).cos() * 0.1).collect();
    let mut mk_ref = vec![0.0f32; rank];
    rnn_markov_step_f32(&mut st_ref, &w1_p, &hid_p, &fr_p, &jw, &jb, &mut mk_ref);

    let base_l: Vec<f32> = (0..vocab).map(|i| ((i as f32) * 0.17).cos() * 2.0).collect();
    let w2_m: Vec<f32> = (0..vocab * rank).map(|i| ((i as f32) * 0.07).sin() * 0.2).collect();
    let w2_b: Vec<f32> = (0..vocab).map(|i| ((i as f32) * 0.04).cos() * 0.1).collect();
    let mut mk_logits_ref = vec![0.0f32; vocab];
    matvec_f32(&w2_m, vocab, rank, &mk_ref, &mut mk_logits_ref);
    for v in 0..vocab {
        mk_logits_ref[v] += base_l[v] + w2_b[v];
    }
    apply_final_logit_softcap_inplace_f32(&mut mk_logits_ref, 30.0);

    let d_bl = ctx.alloc_bytes(vocab * 4)?;
    let d_mk = ctx.alloc_bytes(rank * 4)?;
    let d_w2 = ctx.alloc_bytes(w2_m.len() * 4)?;
    let d_w2b = ctx.alloc_bytes(vocab * 4)?;
    let d_mo = ctx.alloc_bytes(vocab * 4)?;
    d_bl.upload_async(&base_l, &stream)?;
    d_mk.upload_async(&mk_ref, &stream)?;
    d_w2.upload_async(&w2_m, &stream)?;
    d_w2b.upload_async(&w2_b, &stream)?;
    let f_mk = module.function("k_inkling2_dspark_markov_logits_f32")?;
    let mut p_bl = d_bl.as_device_ptr();
    let mut p_mk = d_mk.as_device_ptr();
    let mut p_w2 = d_w2.as_device_ptr();
    let mut p_w2b = d_w2b.as_device_ptr();
    let mut p_mo = d_mo.as_device_ptr();
    let mut v_i32 = vocab as i32;
    let mut r_i32 = rank as i32;
    let mut cap_f32 = 30.0f32;
    let mut params_mk: [*mut c_void; 8] = [
        &mut p_bl as *mut _ as *mut c_void,
        &mut p_mk as *mut _ as *mut c_void,
        &mut p_w2 as *mut _ as *mut c_void,
        &mut p_w2b as *mut _ as *mut c_void,
        &mut p_mo as *mut _ as *mut c_void,
        &mut v_i32 as *mut _ as *mut c_void,
        &mut r_i32 as *mut _ as *mut c_void,
        &mut cap_f32 as *mut _ as *mut c_void,
    ];
    // SAFETY: Kernel ABI matches k_inkling2_dspark_markov_logits_f32 and buffers remain live until stream sync.
    unsafe {
        f_mk.launch((1, 1, 1), (64, 1, 1), 0, &stream, &mut params_mk)?;
    }
    let mut mk_gpu = vec![0.0f32; vocab];
    d_mo.download_async(&mut mk_gpu, &stream)?;
    stream.synchronize()?;
    let markov_rel_l2 = rel_l2_f32(&mk_gpu, &mk_logits_ref);

    if !det_gemv_m1_m4_bit_exact {
        return Err("k_inkling2_gemv_det_kt576_f32 failed M=1 vs M=4 bit-exact parity".to_string());
    }
    for (label, err) in [
        ("rmsnorm", rmsnorm_rel_l2),
        ("l2_clip", l2_clip_rel_l2),
        ("sconv4", sconv4_rel_l2),
        ("situ", situ_rel_l2),
        ("det_gemv", det_gemv_rel_l2),
        ("markov_logits", markov_rel_l2),
    ] {
        if !err.is_finite() || err > 1e-4 {
            return Err(format!(
                "inkling2 sm_75 kernel self-test {label} rel_l2={err:.3e} > 1e-4"
            ));
        }
    }

    Ok(Inkling2KernelSelfTestReport {
        device_name: info.name,
        cc_major: info.cc_major,
        cc_minor: info.cc_minor,
        rmsnorm_rel_l2,
        l2_clip_rel_l2,
        sconv4_rel_l2,
        situ_rel_l2,
        det_gemv_rel_l2,
        det_gemv_m1_m4_bit_exact,
        markov_rel_l2,
    })
}
