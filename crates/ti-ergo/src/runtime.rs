use std::ffi::c_void;

use ti_cpu::worker_pool::PinnedWorkerPool;
use ti_cuda::{validate_sm75_static_smem, CudaContext};
use ti_format::gguf::GgufModel;

use crate::config::{
    ErgoConfig, ErgoLayerMlpTensors, ErgoTensorMap, ErgoTensorSpec,
};
use crate::dspark::MarkovConfidenceHead;
use crate::moe::{
    eval_non_gated_relu2_expert, ErgoExpertWeights, ErgoMoeLayer, ErgoMoeStats, ErgoSharedExpert,
    ExpertTier,
};
use crate::ptx::{load_or_compile_ergo_ptx, ERGO_MAX_CTA_SMEM_BYTES};
use crate::quants::{
    apply_rope_heads_f32, dequantize_row_any, gated_residual_update_f32, qk_norm_heads_f32,
    rmsnorm_f32, rmsnorm_inplace_f32,
};
use crate::repack_col_wdown::{ColMajorStorage, ColMajorWDown, R4RowMatrix};

#[derive(Clone, Debug)]
pub struct ErgoCpuKvLayer {
    pub is_swa: bool,
    pub window: usize,
    pub kv_dim: usize,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

impl ErgoCpuKvLayer {
    fn new(is_swa: bool, window: usize, max_ctx: usize, kv_dim: usize) -> Self {
        let cap = if is_swa { window } else { max_ctx };
        Self {
            is_swa,
            window,
            kv_dim,
            k: vec![0.0f32; cap * kv_dim],
            v: vec![0.0f32; cap * kv_dim],
        }
    }

    #[inline]
    fn slot_for(&self, pos: usize) -> usize {
        if self.is_swa {
            pos % self.window
        } else {
            pos
        }
    }

    fn write(&mut self, pos: usize, k_vec: &[f32], v_vec: &[f32]) {
        let s = self.slot_for(pos);
        let off = s * self.kv_dim;
        self.k[off..off + self.kv_dim].copy_from_slice(k_vec);
        self.v[off..off + self.kv_dim].copy_from_slice(v_vec);
    }

    #[inline]
    fn k_at(&self, pos: usize) -> &[f32] {
        let off = self.slot_for(pos) * self.kv_dim;
        &self.k[off..off + self.kv_dim]
    }

    #[inline]
    fn v_at(&self, pos: usize) -> &[f32] {
        let off = self.slot_for(pos) * self.kv_dim;
        &self.v[off..off + self.kv_dim]
    }
}

#[derive(Clone, Debug)]
pub struct ErgoCpuKvCache {
    pub layers: Vec<ErgoCpuKvLayer>,
    pub max_ctx: usize,
    pub seq_len: usize,
}

impl ErgoCpuKvCache {
    pub fn new(cfg: &ErgoConfig, max_ctx: usize) -> Self {
        let kv_dim = cfg.kv_dim();
        let layers = (0..cfg.n_layer)
            .map(|il| ErgoCpuKvLayer::new(cfg.is_swa_layer(il), cfg.sliding_window, max_ctx, kv_dim))
            .collect();
        Self {
            layers,
            max_ctx,
            seq_len: 0,
        }
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
        for l in &mut self.layers {
            l.k.fill(0.0);
            l.v.fill(0.0);
        }
    }

    pub fn rollback(&mut self, new_seq_len: usize) {
        if new_seq_len < self.seq_len {
            self.seq_len = new_seq_len;
        }
    }
}

#[derive(Clone, Debug)]
pub enum ErgoCpuMlp {
    Dense {
        w_up: R4RowMatrix,
        w_down: ColMajorWDown,
        inter_dim: usize,
    },
    SparseMoE(ErgoMoeLayer),
}

#[derive(Clone, Debug)]
pub struct ErgoCpuLayer {
    pub attn_norm: Vec<f32>,
    pub attn_post_norm: Vec<f32>,
    pub attn_res_gate: Vec<f32>,
    pub attn_q: R4RowMatrix,
    pub attn_k: R4RowMatrix,
    pub attn_v: R4RowMatrix,
    pub attn_output: R4RowMatrix,
    pub attn_q_norm: Vec<f32>,
    pub attn_k_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub ffn_post_norm: Vec<f32>,
    pub ffn_res_gate: Vec<f32>,
    pub mlp: ErgoCpuMlp,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ErgoStepTelemetry {
    pub moe: ErgoMoeStats,
    pub dense_wdown_total_cols: usize,
    pub dense_wdown_active_cols: usize,
}

#[derive(Clone, Debug)]
pub struct ErgoCpuModel {
    pub cfg: ErgoConfig,
    pub tensor_map: ErgoTensorMap,
    pub token_embd: Vec<f32>,
    pub output_norm: Vec<f32>,
    pub output: R4RowMatrix,
    pub layers: Vec<ErgoCpuLayer>,
}

fn load_tensor_bytes<'a>(m: &'a GgufModel, spec: &ErgoTensorSpec) -> Result<&'a [u8], String> {
    m.tensor_bytes(&spec.name)
        .ok_or_else(|| format!("tensor {} is not memory-mapped", spec.name))
}

fn load_f32_vec(m: &GgufModel, spec: &ErgoTensorSpec, expected_len: usize) -> Result<Vec<f32>, String> {
    let raw = load_tensor_bytes(m, spec)?;
    let mut out = vec![0.0f32; expected_len];
    dequantize_row_any(spec.ty, raw, &mut out)?;
    Ok(out)
}

fn load_r4_matrix(
    m: &GgufModel,
    spec: &ErgoTensorSpec,
    rows: usize,
    cols: usize,
) -> Result<R4RowMatrix, String> {
    let raw = load_tensor_bytes(m, spec)?;
    R4RowMatrix::from_row_major(spec.ty, raw, rows, cols)
}

fn load_col_wdown(
    m: &GgufModel,
    spec: &ErgoTensorSpec,
    out_dim: usize,
    inter_dim: usize,
    storage: ColMajorStorage,
) -> Result<ColMajorWDown, String> {
    let raw = load_tensor_bytes(m, spec)?;
    ColMajorWDown::from_row_major_quant(spec.ty, raw, out_dim, inter_dim, storage)
}

impl ErgoCpuModel {
    pub fn from_gguf(m: &GgufModel, col_storage: ColMajorStorage) -> Result<Self, String> {
        let cfg = ErgoConfig::from_gguf(m).map_err(|e| e.to_string())?;
        let tensor_map = ErgoTensorMap::from_gguf(m, &cfg).map_err(|e| e.to_string())?;

        let emb_raw = load_tensor_bytes(m, &tensor_map.token_embd)?;
        let emb_row_bytes = tensor_map
            .token_embd
            .ty
            .nbytes(cfg.n_embd)
            .map_err(|e| e.to_string())?;
        if emb_raw.len() != cfg.vocab_size * emb_row_bytes {
            return Err(format!(
                "token_embd len {} != vocab {} * row_bytes {emb_row_bytes}",
                emb_raw.len(),
                cfg.vocab_size
            ));
        }
        let mut token_embd = vec![0.0f32; cfg.vocab_size * cfg.n_embd];
        for v in 0..cfg.vocab_size {
            dequantize_row_any(
                tensor_map.token_embd.ty,
                &emb_raw[v * emb_row_bytes..(v + 1) * emb_row_bytes],
                &mut token_embd[v * cfg.n_embd..(v + 1) * cfg.n_embd],
            )?;
        }

        let output_norm = load_f32_vec(m, &tensor_map.output_norm, cfg.n_embd)?;
        let output = load_r4_matrix(m, &tensor_map.output, cfg.vocab_size, cfg.n_embd)?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for lt in &tensor_map.layers {
            let attn_norm = load_f32_vec(m, &lt.attn_norm, cfg.n_embd)?;
            let attn_post_norm = load_f32_vec(m, &lt.attn_post_norm, cfg.n_embd)?;
            let attn_res_gate = load_f32_vec(m, &lt.attn_res_gate, cfg.n_embd)?;
            let attn_q = load_r4_matrix(m, &lt.attn_q, cfg.q_dim(), cfg.n_embd)?;
            let attn_k = load_r4_matrix(m, &lt.attn_k, cfg.kv_dim(), cfg.n_embd)?;
            let attn_v = load_r4_matrix(m, &lt.attn_v, cfg.kv_dim(), cfg.n_embd)?;
            let attn_output = load_r4_matrix(m, &lt.attn_output, cfg.n_embd, cfg.q_dim())?;
            let attn_q_norm = load_f32_vec(m, &lt.attn_q_norm, cfg.head_dim)?;
            let attn_k_norm = load_f32_vec(m, &lt.attn_k_norm, cfg.head_dim)?;
            let ffn_norm = load_f32_vec(m, &lt.ffn_norm, cfg.n_embd)?;
            let ffn_post_norm = load_f32_vec(m, &lt.ffn_post_norm, cfg.n_embd)?;
            let ffn_res_gate = load_f32_vec(m, &lt.ffn_res_gate, cfg.n_embd)?;

            let mlp = match &lt.mlp {
                ErgoLayerMlpTensors::Dense { ffn_up, ffn_down } => {
                    let w_up = load_r4_matrix(
                        m,
                        ffn_up,
                        cfg.first_dense_intermediate_size,
                        cfg.n_embd,
                    )?;
                    let w_down = load_col_wdown(
                        m,
                        ffn_down,
                        cfg.n_embd,
                        cfg.first_dense_intermediate_size,
                        col_storage,
                    )?;
                    ErgoCpuMlp::Dense {
                        w_up,
                        w_down,
                        inter_dim: cfg.first_dense_intermediate_size,
                    }
                }
                ErgoLayerMlpTensors::SparseMoE {
                    ffn_gate_inp,
                    ffn_gate_bias,
                    ffn_up_exps,
                    ffn_down_exps,
                    ffn_exp_post_norm,
                    ffn_up_shexp,
                    ffn_down_shexp,
                    ffn_shexp_post_norm,
                } => {
                    let router_weight = load_r4_matrix(m, ffn_gate_inp, cfg.n_expert, cfg.n_embd)?;
                    let router_bias = match ffn_gate_bias {
                        Some(spec) => Some(load_f32_vec(m, spec, cfg.n_expert)?),
                        None => None,
                    };

                    let up_all = load_tensor_bytes(m, ffn_up_exps)?;
                    let down_all = load_tensor_bytes(m, ffn_down_exps)?;
                    let up_exp_bytes = cfg.n_ff_exp
                        * ffn_up_exps.ty.nbytes(cfg.n_embd).map_err(|e| e.to_string())?;
                    let down_exp_bytes = cfg.n_embd
                        * ffn_down_exps
                            .ty
                            .nbytes(cfg.n_ff_exp)
                            .map_err(|e| e.to_string())?;
                    if up_all.len() != cfg.n_expert * up_exp_bytes {
                        return Err(format!(
                            "ffn_up_exps len {} != {} * {}",
                            up_all.len(),
                            cfg.n_expert,
                            up_exp_bytes
                        ));
                    }
                    if down_all.len() != cfg.n_expert * down_exp_bytes {
                        return Err(format!(
                            "ffn_down_exps len {} != {} * {}",
                            down_all.len(),
                            cfg.n_expert,
                            down_exp_bytes
                        ));
                    }

                    let exp_norms_all = match ffn_exp_post_norm {
                        Some(spec) => {
                            let nelems: usize = spec.dims.iter().map(|&d| d as usize).product();
                            Some(load_f32_vec(m, spec, nelems)?)
                        }
                        None => None,
                    };

                    let mut experts = Vec::with_capacity(cfg.n_expert);
                    for e in 0..cfg.n_expert {
                        let w_up = R4RowMatrix::from_row_major(
                            ffn_up_exps.ty,
                            &up_all[e * up_exp_bytes..(e + 1) * up_exp_bytes],
                            cfg.n_ff_exp,
                            cfg.n_embd,
                        )?;
                        let w_down = ColMajorWDown::from_row_major_quant(
                            ffn_down_exps.ty,
                            &down_all[e * down_exp_bytes..(e + 1) * down_exp_bytes],
                            cfg.n_embd,
                            cfg.n_ff_exp,
                            col_storage,
                        )?;
                        let post_norm = exp_norms_all.as_ref().map(|all| {
                            if all.len() == cfg.n_expert * cfg.n_embd {
                                all[e * cfg.n_embd..(e + 1) * cfg.n_embd].to_vec()
                            } else {
                                all[..cfg.n_embd].to_vec()
                            }
                        });
                        let tier = if e % 3 == 0 {
                            ExpertTier::Vram
                        } else if e % 3 == 1 {
                            ExpertTier::ZoneAR4
                        } else {
                            ExpertTier::OptaneDax
                        };
                        experts.push(ErgoExpertWeights {
                            w_up,
                            w_down,
                            post_norm,
                            tier,
                        });
                    }

                    let sh_up = load_r4_matrix(m, ffn_up_shexp, cfg.n_ff_shexp, cfg.n_embd)?;
                    let sh_down = load_col_wdown(
                        m,
                        ffn_down_shexp,
                        cfg.n_embd,
                        cfg.n_ff_shexp,
                        col_storage,
                    )?;
                    let sh_norm = match ffn_shexp_post_norm {
                        Some(spec) => Some(load_f32_vec(m, spec, cfg.n_embd)?),
                        None => None,
                    };

                    ErgoCpuMlp::SparseMoE(ErgoMoeLayer {
                        router_weight,
                        router_bias,
                        experts,
                        shared: ErgoSharedExpert {
                            w_up: sh_up,
                            w_down: sh_down,
                            post_norm: sh_norm,
                        },
                        n_embd: cfg.n_embd,
                        n_ff_exp: cfg.n_ff_exp,
                        n_ff_shexp: cfg.n_ff_shexp,
                        top_k: cfg.n_expert_used,
                        norm_topk_prob: cfg.norm_topk_prob,
                        routed_scaling_factor: cfg.routed_scaling_factor,
                        rms_eps: cfg.rms_eps,
                    })
                }
            };

            layers.push(ErgoCpuLayer {
                attn_norm,
                attn_post_norm,
                attn_res_gate,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                attn_q_norm,
                attn_k_norm,
                ffn_norm,
                ffn_post_norm,
                ffn_res_gate,
                mlp,
            });
        }

        Ok(Self {
            cfg,
            tensor_map,
            token_embd,
            output_norm,
            output,
            layers,
        })
    }

    pub fn forward_token(
        &self,
        token_id: usize,
        pos: usize,
        kv: &mut ErgoCpuKvCache,
        pool: Option<&PinnedWorkerPool>,
    ) -> Result<(Vec<f32>, ErgoStepTelemetry), String> {
        if token_id >= self.cfg.vocab_size {
            return Err(format!(
                "token_id {token_id} >= vocab_size {}",
                self.cfg.vocab_size
            ));
        }
        if pos >= kv.max_ctx {
            return Err(format!("pos {pos} >= kv.max_ctx {}", kv.max_ctx));
        }

        let d = self.cfg.n_embd;
        let q_dim = self.cfg.q_dim();
        let kv_dim = self.cfg.kv_dim();
        let n_head = self.cfg.n_head;
        let n_head_kv = self.cfg.n_head_kv;
        let head_dim = self.cfg.head_dim;
        let g = n_head / n_head_kv;
        let attn_scale = 1.0f64 / (head_dim as f64).sqrt();

        let mut h = self.token_embd[token_id * d..(token_id + 1) * d].to_vec();
        let mut x_norm = vec![0.0f32; d];
        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut attn_ctx = vec![0.0f32; q_dim];
        let mut attn_out = vec![0.0f32; d];
        let mut ffn_out = vec![0.0f32; d];
        let mut telemetry = ErgoStepTelemetry::default();

        for (il, layer) in self.layers.iter().enumerate() {
            rmsnorm_f32(&h, &layer.attn_norm, self.cfg.rms_eps, &mut x_norm);
            layer.attn_q.matvec(&x_norm, &mut q);
            layer.attn_k.matvec(&x_norm, &mut k);
            layer.attn_v.matvec(&x_norm, &mut v);

            qk_norm_heads_f32(&mut q, &layer.attn_q_norm, n_head, head_dim, self.cfg.rms_eps);
            qk_norm_heads_f32(&mut k, &layer.attn_k_norm, n_head_kv, head_dim, self.cfg.rms_eps);

            let is_swa = self.cfg.is_swa_layer(il);
            if is_swa {
                apply_rope_heads_f32(&mut q, n_head, head_dim, pos, self.cfg.rope_freq_base);
                apply_rope_heads_f32(&mut k, n_head_kv, head_dim, pos, self.cfg.rope_freq_base);
            }

            let kv_layer = &mut kv.layers[il];
            kv_layer.write(pos, &k, &v);

            let start_t = if is_swa {
                pos.saturating_sub(self.cfg.sliding_window - 1)
            } else {
                0
            };
            let span = pos - start_t + 1;
            let mut scores = vec![0.0f64; span];

            for qh in 0..n_head {
                let kvh = qh / g;
                let q_sl = &q[qh * head_dim..(qh + 1) * head_dim];
                let mut max_s = f64::NEG_INFINITY;
                for (si, t) in (start_t..=pos).enumerate() {
                    let k_sl = &kv_layer.k_at(t)[kvh * head_dim..(kvh + 1) * head_dim];
                    let mut dot = 0.0f64;
                    for j in 0..head_dim {
                        dot += (q_sl[j] as f64) * (k_sl[j] as f64);
                    }
                    let sc = dot * attn_scale;
                    scores[si] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut denom = 0.0f64;
                for sc in &mut scores {
                    *sc = (*sc - max_s).exp();
                    denom += *sc;
                }
                let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                let out_sl = &mut attn_ctx[qh * head_dim..(qh + 1) * head_dim];
                let mut acc = vec![0.0f64; head_dim];
                for (si, t) in (start_t..=pos).enumerate() {
                    let w = scores[si] * inv;
                    let v_sl = &kv_layer.v_at(t)[kvh * head_dim..(kvh + 1) * head_dim];
                    for j in 0..head_dim {
                        acc[j] += w * (v_sl[j] as f64);
                    }
                }
                for j in 0..head_dim {
                    out_sl[j] = acc[j] as f32;
                }
            }

            layer.attn_output.matvec(&attn_ctx, &mut attn_out);
            rmsnorm_inplace_f32(&mut attn_out, &layer.attn_post_norm, self.cfg.rms_eps);
            gated_residual_update_f32(&mut h, &attn_out, &layer.attn_res_gate);

            rmsnorm_f32(&h, &layer.ffn_norm, self.cfg.rms_eps, &mut x_norm);
            match &layer.mlp {
                ErgoCpuMlp::Dense {
                    w_up,
                    w_down,
                    inter_dim,
                } => {
                    let mut inter = vec![0.0f32; *inter_dim];
                    let st = eval_non_gated_relu2_expert(
                        w_up,
                        w_down,
                        None,
                        self.cfg.rms_eps,
                        &x_norm,
                        &mut inter,
                        &mut ffn_out,
                    );
                    telemetry.dense_wdown_total_cols += st.total_cols;
                    telemetry.dense_wdown_active_cols += st.active_cols;
                }
                ErgoCpuMlp::SparseMoE(moe) => {
                    let st = moe.forward_token(&x_norm, &mut ffn_out, pool)?;
                    telemetry.moe.routed_evals += st.routed_evals;
                    telemetry.moe.vram_hits += st.vram_hits;
                    telemetry.moe.zone_a_hits += st.zone_a_hits;
                    telemetry.moe.optane_hits += st.optane_hits;
                    telemetry.moe.total_wdown_cols += st.total_wdown_cols;
                    telemetry.moe.active_wdown_cols += st.active_wdown_cols;
                    telemetry.moe.optane_bytes_read += st.optane_bytes_read;
                }
            }
            rmsnorm_inplace_f32(&mut ffn_out, &layer.ffn_post_norm, self.cfg.rms_eps);
            gated_residual_update_f32(&mut h, &ffn_out, &layer.ffn_res_gate);
        }

        rmsnorm_f32(&h, &self.output_norm, self.cfg.rms_eps, &mut x_norm);
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        self.output.matvec(&x_norm, &mut logits);
        kv.seq_len = pos + 1;
        Ok((logits, telemetry))
    }
}

#[derive(Clone, Debug)]
pub struct ErgoKernelSelfTestReport {
    pub device_name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub rmsnorm_rel_l2: f64,
    pub gated_res_rel_l2: f64,
    pub sparse_wdown_rel_l2: f64,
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

pub fn verify_ergo_sm75_kernels(device_id: i32) -> Result<ErgoKernelSelfTestReport, String> {
    validate_sm75_static_smem(ERGO_MAX_CTA_SMEM_BYTES)?;
    let ctx = CudaContext::new(device_id)?;
    let info = ctx.device_info(device_id)?;
    let ptx = load_or_compile_ergo_ptx()?;
    let module = ctx.load_ptx(&ptx)?;
    let stream = ctx.new_stream()?;

    let n = 256usize;
    let x_host: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin() * 1.7).collect();
    let w_host: Vec<f32> = (0..n).map(|i| 0.75 + 0.25 * ((i as f32) * 0.07).cos()).collect();
    let mut rms_ref = vec![0.0f32; n];
    rmsnorm_f32(&x_host, &w_host, 1e-12, &mut rms_ref);

    let d_x = ctx.alloc_bytes(n * 4)?;
    let d_w = ctx.alloc_bytes(n * 4)?;
    let d_out = ctx.alloc_bytes(n * 4)?;
    d_x.upload_async(&x_host, &stream)?;
    d_w.upload_async(&w_host, &stream)?;

    let f_rms = module.function("k_ergo_rmsnorm_f32")?;
    let mut p_x = d_x.as_device_ptr();
    let mut p_w = d_w.as_device_ptr();
    let mut p_out = d_out.as_device_ptr();
    let mut n_i32 = n as i32;
    let mut eps_f32 = 1e-12f32;
    let mut params_rms: [*mut c_void; 5] = [
        &mut p_x as *mut _ as *mut c_void,
        &mut p_w as *mut _ as *mut c_void,
        &mut p_out as *mut _ as *mut c_void,
        &mut n_i32 as *mut _ as *mut c_void,
        &mut eps_f32 as *mut _ as *mut c_void,
    ];
    // SAFETY: Kernel ABI matches k_ergo_rmsnorm_f32 and all device buffers remain live until sync.
    unsafe {
        f_rms.launch((1, 1, 1), (256, 1, 1), 0, &stream, &mut params_rms)?;
    }
    let mut rms_gpu = vec![0.0f32; n];
    d_out.download_async(&mut rms_gpu, &stream)?;
    stream.synchronize()?;
    let rmsnorm_rel_l2 = rel_l2_f32(&rms_gpu, &rms_ref);

    let mut h_ref = x_host.clone();
    let gate_s: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.09).cos() * 1.2).collect();
    gated_residual_update_f32(&mut h_ref, &rms_ref, &gate_s);
    let d_h = ctx.alloc_bytes(n * 4)?;
    let d_s = ctx.alloc_bytes(n * 4)?;
    d_h.upload_async(&x_host, &stream)?;
    d_s.upload_async(&gate_s, &stream)?;
    let f_gate = module.function("k_ergo_gated_residual_f32")?;
    let mut p_h = d_h.as_device_ptr();
    let mut p_s = d_s.as_device_ptr();
    let mut params_gate: [*mut c_void; 4] = [
        &mut p_h as *mut _ as *mut c_void,
        &mut p_out as *mut _ as *mut c_void,
        &mut p_s as *mut _ as *mut c_void,
        &mut n_i32 as *mut _ as *mut c_void,
    ];
    // SAFETY: Kernel ABI matches k_ergo_gated_residual_f32 and device buffers stay live until sync.
    unsafe {
        f_gate.launch((1, 1, 1), (256, 1, 1), 0, &stream, &mut params_gate)?;
    }
    let mut h_gpu = vec![0.0f32; n];
    d_h.download_async(&mut h_gpu, &stream)?;
    stream.synchronize()?;
    let gated_res_rel_l2 = rel_l2_f32(&h_gpu, &h_ref);

    let out_dim = 64usize;
    let inter_dim = 64usize;
    let col_w: Vec<f32> = (0..inter_dim * out_dim)
        .map(|i| ((i as f32) * 0.031).sin() * 0.5)
        .collect();
    let h_act: Vec<f32> = (0..inter_dim)
        .map(|j| if j % 8 == 0 { 0.5 + (j as f32) * 0.05 } else { 0.0 })
        .collect();
    let active_idx: Vec<i32> = h_act
        .iter()
        .enumerate()
        .filter_map(|(j, &v)| if v > 0.0 { Some(j as i32) } else { None })
        .collect();
    let cm = ColMajorWDown::from_dense_col_major_f32(col_w.clone(), out_dim, inter_dim)?;
    let mut wdown_ref = vec![0.0f32; out_dim];
    let _ = cm.sparse_matvec_into(&h_act, &mut wdown_ref);

    let d_wcol = ctx.alloc_bytes(col_w.len() * 4)?;
    let d_hact = ctx.alloc_bytes(h_act.len() * 4)?;
    let d_aidx = ctx.alloc_bytes(active_idx.len() * 4)?;
    let d_wout = ctx.alloc_bytes(out_dim * 4)?;
    d_wcol.upload_async(&col_w, &stream)?;
    d_hact.upload_async(&h_act, &stream)?;
    d_aidx.upload_async(&active_idx, &stream)?;

    let f_wdown = module.function("k_ergo_col_wdown_sparse_f32")?;
    let mut p_wcol = d_wcol.as_device_ptr();
    let mut p_hact = d_hact.as_device_ptr();
    let mut p_aidx = d_aidx.as_device_ptr();
    let mut n_act_i32 = active_idx.len() as i32;
    let mut p_wout = d_wout.as_device_ptr();
    let mut od_i32 = out_dim as i32;
    let mut params_wd: [*mut c_void; 6] = [
        &mut p_wcol as *mut _ as *mut c_void,
        &mut p_hact as *mut _ as *mut c_void,
        &mut p_aidx as *mut _ as *mut c_void,
        &mut n_act_i32 as *mut _ as *mut c_void,
        &mut p_wout as *mut _ as *mut c_void,
        &mut od_i32 as *mut _ as *mut c_void,
    ];
    // SAFETY: Kernel ABI matches k_ergo_col_wdown_sparse_f32 and buffers stay live until sync.
    unsafe {
        f_wdown.launch((1, 1, 1), (64, 1, 1), 0, &stream, &mut params_wd)?;
    }
    let mut wdown_gpu = vec![0.0f32; out_dim];
    d_wout.download_async(&mut wdown_gpu, &stream)?;
    stream.synchronize()?;
    let sparse_wdown_rel_l2 = rel_l2_f32(&wdown_gpu, &wdown_ref);

    let vocab = 64usize;
    let rank = 16usize;
    let base_l: Vec<f32> = (0..vocab).map(|i| ((i as f32) * 0.17).cos()).collect();
    let w1: Vec<f32> = (0..vocab * rank).map(|i| ((i as f32) * 0.05).sin() * 0.2).collect();
    let w2: Vec<f32> = (0..vocab * rank).map(|i| ((i as f32) * 0.07).cos() * 0.2).collect();
    let head = MarkovConfidenceHead::new(vocab, rank, 1.0, w1.clone(), w2.clone())?;
    let mut markov_ref = vec![0.0f32; vocab];
    let _ = head.apply_markov_bias(3, &base_l, &mut markov_ref)?;

    let d_bl = ctx.alloc_bytes(vocab * 4)?;
    let d_w1r = ctx.alloc_bytes(rank * 4)?;
    let d_w2 = ctx.alloc_bytes(vocab * rank * 4)?;
    let d_mo = ctx.alloc_bytes(vocab * 4)?;
    d_bl.upload_async(&base_l, &stream)?;
    d_w1r.upload_async(&w1[3 * rank..4 * rank], &stream)?;
    d_w2.upload_async(&w2, &stream)?;
    let f_mk = module.function("k_ergo_markov_bias_f32")?;
    let mut p_bl = d_bl.as_device_ptr();
    let mut p_w1r = d_w1r.as_device_ptr();
    let mut p_w2 = d_w2.as_device_ptr();
    let mut p_mo = d_mo.as_device_ptr();
    let mut v_i32 = vocab as i32;
    let mut r_i32 = rank as i32;
    let mut alpha_f32 = 1.0f32;
    let mut params_mk: [*mut c_void; 7] = [
        &mut p_bl as *mut _ as *mut c_void,
        &mut p_w1r as *mut _ as *mut c_void,
        &mut p_w2 as *mut _ as *mut c_void,
        &mut p_mo as *mut _ as *mut c_void,
        &mut v_i32 as *mut _ as *mut c_void,
        &mut r_i32 as *mut _ as *mut c_void,
        &mut alpha_f32 as *mut _ as *mut c_void,
    ];
    // SAFETY: Kernel ABI matches k_ergo_markov_bias_f32 and buffers remain live until sync.
    unsafe {
        f_mk.launch((1, 1, 1), (64, 1, 1), 0, &stream, &mut params_mk)?;
    }
    let mut markov_gpu = vec![0.0f32; vocab];
    d_mo.download_async(&mut markov_gpu, &stream)?;
    stream.synchronize()?;
    let markov_rel_l2 = rel_l2_f32(&markov_gpu, &markov_ref);

    for (label, err) in [
        ("rmsnorm", rmsnorm_rel_l2),
        ("gated_residual", gated_res_rel_l2),
        ("sparse_wdown", sparse_wdown_rel_l2),
        ("markov_bias", markov_rel_l2),
    ] {
        if !err.is_finite() || err > 1e-4 {
            return Err(format!(
                "ergo sm_75 kernel self-test {label} rel_l2={err:.3e} > 1e-4"
            ));
        }
    }

    Ok(ErgoKernelSelfTestReport {
        device_name: info.name,
        cc_major: info.cc_major,
        cc_minor: info.cc_minor,
        rmsnorm_rel_l2,
        gated_res_rel_l2,
        sparse_wdown_rel_l2,
        markov_rel_l2,
    })
}
