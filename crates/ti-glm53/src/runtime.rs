use std::ffi::c_void;

use ti_cpu::worker_pool::PinnedWorkerPool;
use ti_cuda::{validate_sm75_static_smem, CudaContext};
use ti_format::gguf::GgufModel;

use crate::config::{
    Glm53Arch, Glm53Config, Glm53LayerAttnTensors, Glm53LayerMlpTensors, Glm53LayerTensors,
    Glm53TensorMap, Glm53TensorSpec,
};
use crate::kda::{kda_step_layer, KdaLayerWeights, KdaModelSnapshot, KdaModelState};
use crate::mhc::{
    mhc_collapse_mean, mhc_init_streams, mhc_post, mhc_pre, mhc_sinkhorn, MhcLayerWeights,
    MhcSublayerWeights, MHC_MIX_DIM, MHC_MULT,
};
use crate::mla_dsa::{
    dsa_mla_step_layer, DsaMlaLayerWeights, DsaMlaStepParams, FullIndexerCache, IndexerHandoff,
    IndexerWeights, KpoolIndexerCache, LayerIndexerCache, MlaLatentKvCache,
};
use crate::moe::{
    eval_swiglu_expert, ExpertTier, Glm53ExpertWeights, Glm53MoeLayer, Glm53MoeStats,
    Glm53SharedExpert,
};
use crate::mtp::{eval_mtp_eh_proj, Glm53MtpWeights};
use crate::ptx::{load_or_compile_glm53_ptx, GLM53_MAX_CTA_SMEM_BYTES};
use crate::quants::{
    apply_rope_interleaved_heads_f32, dequantize_row_any, layernorm_f32, rmsnorm_f32,
    swiglu_clamp_inplace_f32,
};
use crate::repack_r4::R4Matrix;

#[derive(Clone, Debug)]
pub enum Glm53CpuLayerAttn {
    Kda(KdaLayerWeights),
    DsaMla(DsaMlaLayerWeights),
}

#[derive(Clone, Debug)]
pub enum Glm53CpuMlp {
    Dense {
        w_gate: R4Matrix,
        w_up: R4Matrix,
        w_down: R4Matrix,
        inter_dim: usize,
        swiglu_limit: f32,
    },
    SparseMoE(Glm53MoeLayer),
}

#[derive(Clone, Debug)]
pub struct Glm53CpuLayer {
    pub layer_idx: usize,
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub mhc: Option<MhcLayerWeights>,
    pub attn: Glm53CpuLayerAttn,
    pub mlp: Glm53CpuMlp,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Glm53StepTelemetry {
    pub moe: Glm53MoeStats,
    pub kda_layers_run: usize,
    pub dsa_layers_run: usize,
    pub total_selected_kv: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Glm53CpuStateSnapshot {
    pub seq_len: usize,
    pub mtp_seq_len: usize,
    pub kda: Option<KdaModelSnapshot>,
}

#[derive(Clone, Debug)]
pub struct Glm53CpuState {
    pub kda: Option<KdaModelState>,
    pub kda_layer_slot: Vec<Option<usize>>,
    pub mla_kv: Vec<Option<MlaLatentKvCache>>,
    pub idx_cache: Vec<LayerIndexerCache>,
    pub handoff: IndexerHandoff,
    pub mtp_kv: Option<MlaLatentKvCache>,
    pub mtp_idx: LayerIndexerCache,
    pub seq_len: usize,
    pub mtp_seq_len: usize,
}

impl Glm53CpuState {
    pub fn new(cfg: &Glm53Config) -> Result<Self, String> {
        cfg.validate()?;
        let n_kda = cfg.n_kda_layers();
        let kda = if n_kda > 0 {
            Some(KdaModelState::new(
                n_kda,
                cfg.n_head,
                cfg.kda_head_dim,
                cfg.ssm_conv_kernel,
            )?)
        } else {
            None
        };

        let mut kda_layer_slot = vec![None; cfg.n_layer];
        let mut mla_kv = Vec::with_capacity(cfg.n_layer);
        let mut idx_cache = Vec::with_capacity(cfg.n_layer);
        let mut next_kda = 0usize;

        for il in 0..cfg.n_layer {
            if cfg.is_kda(il) {
                kda_layer_slot[il] = Some(next_kda);
                next_kda += 1;
                mla_kv.push(None);
                idx_cache.push(LayerIndexerCache::None);
            } else {
                mla_kv.push(Some(MlaLatentKvCache::new(
                    cfg.kv_lora_rank,
                    cfg.qk_rope_head_dim,
                )));
                let ic = match cfg.arch {
                    Glm53Arch::Glm5Next => LayerIndexerCache::Kpool(KpoolIndexerCache::new(
                        cfg.indexer_head_dim,
                        cfg.indexer_kpool,
                    )?),
                    Glm53Arch::GlmDsa => {
                        if cfg.is_indexer_full(il) {
                            LayerIndexerCache::Full(FullIndexerCache::new(cfg.indexer_head_dim)?)
                        } else {
                            LayerIndexerCache::None
                        }
                    }
                };
                idx_cache.push(ic);
            }
        }

        let (mtp_kv, mtp_idx) = if cfg.has_mtp() {
            let kv = Some(MlaLatentKvCache::new(
                cfg.kv_lora_rank,
                cfg.qk_rope_head_dim,
            ));
            let ic = if cfg.arch == Glm53Arch::Glm5Next {
                LayerIndexerCache::Kpool(KpoolIndexerCache::new(
                    cfg.indexer_head_dim,
                    cfg.indexer_kpool,
                )?)
            } else {
                LayerIndexerCache::None
            };
            (kv, ic)
        } else {
            (None, LayerIndexerCache::None)
        };

        Ok(Self {
            kda,
            kda_layer_slot,
            mla_kv,
            idx_cache,
            handoff: IndexerHandoff::new(),
            mtp_kv,
            mtp_idx,
            seq_len: 0,
            mtp_seq_len: 0,
        })
    }

    pub fn reset(&mut self) {
        if let Some(k) = &mut self.kda {
            k.reset();
        }
        for kv in self.mla_kv.iter_mut().flatten() {
            kv.reset();
        }
        for ic in &mut self.idx_cache {
            ic.reset();
        }
        self.handoff.reset();
        if let Some(kv) = &mut self.mtp_kv {
            kv.reset();
        }
        self.mtp_idx.reset();
        self.seq_len = 0;
        self.mtp_seq_len = 0;
    }

    pub fn snapshot(&self) -> Glm53CpuStateSnapshot {
        Glm53CpuStateSnapshot {
            seq_len: self.seq_len,
            mtp_seq_len: self.mtp_seq_len,
            kda: self.kda.as_ref().map(KdaModelState::snapshot),
        }
    }

    pub fn rollback(&mut self, snap: &Glm53CpuStateSnapshot) -> Result<(), String> {
        if let (Some(k), Some(ks)) = (&mut self.kda, &snap.kda) {
            k.restore(ks)?;
        }
        for kv in self.mla_kv.iter_mut().flatten() {
            kv.rollback(snap.seq_len);
        }
        for ic in &mut self.idx_cache {
            ic.rollback(snap.seq_len);
        }
        self.handoff.reset();
        if let Some(kv) = &mut self.mtp_kv {
            kv.rollback(snap.mtp_seq_len);
        }
        self.mtp_idx.rollback(snap.mtp_seq_len);
        self.seq_len = snap.seq_len;
        self.mtp_seq_len = snap.mtp_seq_len;
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct Glm53CpuModel {
    pub cfg: Glm53Config,
    pub tensor_map: Glm53TensorMap,
    pub token_embd: Vec<f32>,
    pub output_norm: Vec<f32>,
    pub output: R4Matrix,
    pub layers: Vec<Glm53CpuLayer>,
    pub mtp: Option<Glm53MtpWeights>,
}

fn load_tensor_bytes<'a>(m: &'a GgufModel, spec: &Glm53TensorSpec) -> Result<&'a [u8], String> {
    m.tensor_bytes(&spec.name)
        .ok_or_else(|| format!("tensor {} is not memory-mapped", spec.name))
}

fn load_f32_vec(
    m: &GgufModel,
    spec: &Glm53TensorSpec,
    expected_len: usize,
) -> Result<Vec<f32>, String> {
    let raw = load_tensor_bytes(m, spec)?;
    let mut out = vec![0.0f32; expected_len];
    dequantize_row_any(spec.ty, raw, &mut out)?;
    Ok(out)
}

fn load_f32_array<const N: usize>(m: &GgufModel, spec: &Glm53TensorSpec) -> Result<[f32; N], String> {
    let v = load_f32_vec(m, spec, N)?;
    let mut arr = [0.0f32; N];
    arr.copy_from_slice(&v);
    Ok(arr)
}

fn load_r4_matrix(
    m: &GgufModel,
    spec: &Glm53TensorSpec,
    rows: usize,
    cols: usize,
) -> Result<R4Matrix, String> {
    let raw = load_tensor_bytes(m, spec)?;
    R4Matrix::from_row_major(spec.ty, raw, rows, cols)
}

fn load_r4_3d_slices(
    m: &GgufModel,
    spec: &Glm53TensorSpec,
    count: usize,
    rows: usize,
    cols: usize,
) -> Result<Vec<R4Matrix>, String> {
    let raw = load_tensor_bytes(m, spec)?;
    let row_bytes = spec.ty.nbytes(cols).map_err(|e| e.to_string())?;
    let slice_bytes = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| format!("3D tensor {} slice_bytes overflow", spec.name))?;
    let expected = count
        .checked_mul(slice_bytes)
        .ok_or_else(|| format!("3D tensor {} total overflow", spec.name))?;
    if raw.len() != expected {
        return Err(format!(
            "3D tensor {} raw len {} != expected {expected} ({count}x{rows}x{cols})",
            spec.name,
            raw.len()
        ));
    }
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        let sl = &raw[idx * slice_bytes..(idx + 1) * slice_bytes];
        out.push(R4Matrix::from_row_major(spec.ty, sl, rows, cols)?);
    }
    Ok(out)
}

fn load_embedding_table(
    m: &GgufModel,
    spec: &Glm53TensorSpec,
    vocab_size: usize,
    n_embd: usize,
) -> Result<Vec<f32>, String> {
    let raw = load_tensor_bytes(m, spec)?;
    let row_bytes = spec.ty.nbytes(n_embd).map_err(|e| e.to_string())?;
    if raw.len() != vocab_size * row_bytes {
        return Err(format!(
            "{} len {} != vocab {} * row_bytes {row_bytes}",
            spec.name,
            raw.len(),
            vocab_size
        ));
    }
    let mut out = vec![0.0f32; vocab_size * n_embd];
    for v in 0..vocab_size {
        dequantize_row_any(
            spec.ty,
            &raw[v * row_bytes..(v + 1) * row_bytes],
            &mut out[v * n_embd..(v + 1) * n_embd],
        )?;
    }
    Ok(out)
}

fn load_dsa_mla_weights(
    m: &GgufModel,
    cfg: &Glm53Config,
    attn: &Glm53LayerAttnTensors,
) -> Result<DsaMlaLayerWeights, String> {
    let Glm53LayerAttnTensors::DsaMla {
        attn_q_a,
        attn_q_a_norm,
        attn_q_b,
        attn_kv_a_mqa,
        attn_kv_a_norm,
        attn_k_b,
        attn_v_b,
        attn_output,
        indexer,
    } = attn
    else {
        return Err("expected DsaMla attention tensors".to_string());
    };

    let wq_a = load_r4_matrix(m, attn_q_a, cfg.q_lora_rank, cfg.n_embd)?;
    let q_a_norm = load_f32_vec(m, attn_q_a_norm, cfg.q_lora_rank)?;
    let wq_b = load_r4_matrix(m, attn_q_b, cfg.n_head * cfg.qk_head_dim(), cfg.q_lora_rank)?;
    let wkv_a_mqa = load_r4_matrix(m, attn_kv_a_mqa, cfg.kv_cache_head_dim(), cfg.n_embd)?;
    let kv_a_norm = load_f32_vec(m, attn_kv_a_norm, cfg.kv_lora_rank)?;
    let wk_b = load_r4_3d_slices(m, attn_k_b, cfg.n_head, cfg.kv_lora_rank, cfg.qk_nope_head_dim)?;
    let wv_b = load_r4_3d_slices(m, attn_v_b, cfg.n_head, cfg.v_head_dim, cfg.kv_lora_rank)?;
    let wo = load_r4_matrix(m, attn_output, cfg.n_embd, cfg.n_head * cfg.v_head_dim)?;

    let loaded_idx = match indexer {
        Some(ix) => {
            let k_norm_weight = load_f32_vec(m, &ix.k_norm_weight, cfg.indexer_head_dim)?;
            let k_norm_bias = load_f32_vec(m, &ix.k_norm_bias, cfg.indexer_head_dim)?;
            let proj = load_r4_matrix(m, &ix.proj, cfg.indexer_n_head, cfg.n_embd)?;
            let attn_k = load_r4_matrix(m, &ix.attn_k, cfg.indexer_head_dim, cfg.n_embd)?;
            let attn_q_b = load_r4_matrix(
                m,
                &ix.attn_q_b,
                cfg.indexer_n_head * cfg.indexer_head_dim,
                cfg.q_lora_rank,
            )?;
            let kpool_gate = match &ix.kpool_gate {
                Some(g) => Some(load_r4_matrix(m, g, cfg.indexer_head_dim, cfg.n_embd)?),
                None => None,
            };
            let kpool_ape = match &ix.kpool_ape {
                Some(a) => Some(load_f32_vec(m, a, cfg.indexer_kpool * cfg.indexer_head_dim)?),
                None => None,
            };
            Some(IndexerWeights {
                k_norm_weight,
                k_norm_bias,
                proj,
                attn_k,
                attn_q_b,
                kpool_gate,
                kpool_ape,
            })
        }
        None => None,
    };

    Ok(DsaMlaLayerWeights {
        n_embd: cfg.n_embd,
        n_head: cfg.n_head,
        q_lora_rank: cfg.q_lora_rank,
        kv_lora_rank: cfg.kv_lora_rank,
        qk_nope_head_dim: cfg.qk_nope_head_dim,
        qk_rope_head_dim: cfg.qk_rope_head_dim,
        v_head_dim: cfg.v_head_dim,
        wq_a,
        q_a_norm,
        wq_b,
        wkv_a_mqa,
        kv_a_norm,
        wk_b,
        wv_b,
        wo,
        indexer: loaded_idx,
    })
}

fn load_moe_layer(
    m: &GgufModel,
    cfg: &Glm53Config,
    il: usize,
    mlp: &Glm53LayerMlpTensors,
) -> Result<Glm53MoeLayer, String> {
    let Glm53LayerMlpTensors::SparseMoE {
        ffn_gate_inp,
        ffn_exp_probs_b,
        ffn_gate_exps,
        ffn_up_exps,
        ffn_down_exps,
        ffn_gate_shexp,
        ffn_up_shexp,
        ffn_down_shexp,
    } = mlp
    else {
        return Err(format!("expected SparseMoE tensors at layer {il}"));
    };

    let router = load_r4_matrix(m, ffn_gate_inp, cfg.n_expert, cfg.n_embd)?;
    let exp_probs_bias = match ffn_exp_probs_b {
        Some(spec) => Some(load_f32_vec(m, spec, cfg.n_expert)?),
        None => None,
    };

    let gates = load_r4_3d_slices(m, ffn_gate_exps, cfg.n_expert, cfg.n_ff_exp, cfg.n_embd)?;
    let ups = load_r4_3d_slices(m, ffn_up_exps, cfg.n_expert, cfg.n_ff_exp, cfg.n_embd)?;
    let downs = load_r4_3d_slices(m, ffn_down_exps, cfg.n_expert, cfg.n_embd, cfg.n_ff_exp)?;

    let mut experts = Vec::with_capacity(cfg.n_expert);
    for (eid, ((w_gate, w_up), w_down)) in gates
        .into_iter()
        .zip(ups.into_iter())
        .zip(downs.into_iter())
        .enumerate()
    {
        let tier = if eid < cfg.n_expert_used {
            ExpertTier::Vram
        } else {
            ExpertTier::ZoneAR4
        };
        experts.push(Glm53ExpertWeights {
            w_gate,
            w_up,
            w_down,
            tier,
        });
    }

    let shared_inter = cfg.n_ff_exp * cfg.n_expert_shared;
    let shared = Glm53SharedExpert {
        w_gate: load_r4_matrix(m, ffn_gate_shexp, shared_inter, cfg.n_embd)?,
        w_up: load_r4_matrix(m, ffn_up_shexp, shared_inter, cfg.n_embd)?,
        w_down: load_r4_matrix(m, ffn_down_shexp, cfg.n_embd, shared_inter)?,
    };

    Ok(Glm53MoeLayer {
        n_embd: cfg.n_embd,
        n_ff_exp: cfg.n_ff_exp,
        n_expert: cfg.n_expert,
        n_expert_used: cfg.n_expert_used,
        routed_scaling_factor: cfg.routed_scaling_factor,
        norm_topk_prob: cfg.norm_topk_prob,
        swiglu_clamp_exp: cfg.swiglu_clamp_exp_at(il),
        swiglu_clamp_shexp: cfg.swiglu_clamp_shexp_at(il),
        router,
        exp_probs_bias,
        experts,
        shared,
    })
}

fn load_trunk_layer(
    m: &GgufModel,
    cfg: &Glm53Config,
    lt: &Glm53LayerTensors,
) -> Result<Glm53CpuLayer, String> {
    let attn_norm = load_f32_vec(m, &lt.attn_norm, cfg.n_embd)?;
    let ffn_norm = load_f32_vec(m, &lt.ffn_norm, cfg.n_embd)?;

    let mhc = match &lt.mhc {
        Some(mt) => {
            let hc_dim = MHC_MULT * cfg.n_embd;
            Some(MhcLayerWeights {
                attn: MhcSublayerWeights {
                    hc_fn: load_r4_matrix(m, &mt.hc_attn_fn, MHC_MIX_DIM, hc_dim)?,
                    hc_base: load_f32_array::<MHC_MIX_DIM>(m, &mt.hc_attn_base)?,
                    hc_scale: load_f32_array::<3>(m, &mt.hc_attn_scale)?,
                },
                ffn: MhcSublayerWeights {
                    hc_fn: load_r4_matrix(m, &mt.hc_ffn_fn, MHC_MIX_DIM, hc_dim)?,
                    hc_base: load_f32_array::<MHC_MIX_DIM>(m, &mt.hc_ffn_base)?,
                    hc_scale: load_f32_array::<3>(m, &mt.hc_ffn_scale)?,
                },
            })
        }
        None => None,
    };

    let attn = match &lt.attn {
        Glm53LayerAttnTensors::Kda {
            attn_q,
            attn_k,
            attn_v,
            attn_output,
            ssm_conv1d_q,
            ssm_conv1d_k,
            ssm_conv1d_v,
            ssm_f_a,
            ssm_f_b,
            ssm_beta,
            ssm_a,
            ssm_dt_bias,
            ssm_g_a,
            ssm_g_b,
            ssm_norm,
        } => {
            let d_inner = cfg.kda_inner_dim();
            let s = cfg.kda_head_dim;
            Glm53CpuLayerAttn::Kda(KdaLayerWeights {
                n_embd: cfg.n_embd,
                n_heads: cfg.n_head,
                head_dim: s,
                d_conv: cfg.ssm_conv_kernel,
                w_q: load_r4_matrix(m, attn_q, d_inner, cfg.n_embd)?,
                w_k: load_r4_matrix(m, attn_k, d_inner, cfg.n_embd)?,
                w_v: load_r4_matrix(m, attn_v, d_inner, cfg.n_embd)?,
                w_o: load_r4_matrix(m, attn_output, cfg.n_embd, d_inner)?,
                conv_q: load_f32_vec(m, ssm_conv1d_q, d_inner * cfg.ssm_conv_kernel)?,
                conv_k: load_f32_vec(m, ssm_conv1d_k, d_inner * cfg.ssm_conv_kernel)?,
                conv_v: load_f32_vec(m, ssm_conv1d_v, d_inner * cfg.ssm_conv_kernel)?,
                w_f_a: load_r4_matrix(m, ssm_f_a, s, cfg.n_embd)?,
                w_f_b: load_r4_matrix(m, ssm_f_b, d_inner, s)?,
                dt_bias: load_f32_vec(m, ssm_dt_bias, d_inner)?,
                ssm_a: load_f32_vec(m, ssm_a, cfg.n_head)?,
                w_beta: load_r4_matrix(m, ssm_beta, cfg.n_head, cfg.n_embd)?,
                w_g_a: load_r4_matrix(m, ssm_g_a, s, cfg.n_embd)?,
                w_g_b: load_r4_matrix(m, ssm_g_b, d_inner, s)?,
                o_norm: load_f32_vec(m, ssm_norm, s)?,
            })
        }
        Glm53LayerAttnTensors::DsaMla { .. } => {
            Glm53CpuLayerAttn::DsaMla(load_dsa_mla_weights(m, cfg, &lt.attn)?)
        }
    };

    let mlp = match &lt.mlp {
        Glm53LayerMlpTensors::Dense {
            ffn_gate,
            ffn_up,
            ffn_down,
        } => Glm53CpuMlp::Dense {
            w_gate: load_r4_matrix(m, ffn_gate, cfg.dense_intermediate_size, cfg.n_embd)?,
            w_up: load_r4_matrix(m, ffn_up, cfg.dense_intermediate_size, cfg.n_embd)?,
            w_down: load_r4_matrix(m, ffn_down, cfg.n_embd, cfg.dense_intermediate_size)?,
            inter_dim: cfg.dense_intermediate_size,
            swiglu_limit: cfg.swiglu_clamp_dense_at(lt.layer),
        },
        Glm53LayerMlpTensors::SparseMoE { .. } => {
            Glm53CpuMlp::SparseMoE(load_moe_layer(m, cfg, lt.layer, &lt.mlp)?)
        }
    };

    Ok(Glm53CpuLayer {
        layer_idx: lt.layer,
        attn_norm,
        ffn_norm,
        mhc,
        attn,
        mlp,
    })
}

impl Glm53CpuModel {
    pub fn from_gguf(m: &GgufModel) -> Result<Self, String> {
        let cfg = Glm53Config::from_gguf(m).map_err(|e| e.to_string())?;
        let tensor_map = Glm53TensorMap::from_gguf(m, &cfg).map_err(|e| e.to_string())?;

        let token_embd = load_embedding_table(m, &tensor_map.token_embd, cfg.vocab_size, cfg.n_embd)?;
        let output_norm = load_f32_vec(m, &tensor_map.output_norm, cfg.n_embd)?;
        let output = load_r4_matrix(m, &tensor_map.output, cfg.vocab_size, cfg.n_embd)?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for lt in &tensor_map.layers {
            layers.push(load_trunk_layer(m, &cfg, lt)?);
        }

        let mtp = match &tensor_map.mtp {
            Some(mt) => {
                let eh_proj = load_r4_matrix(m, &mt.eh_proj, cfg.n_embd, 2 * cfg.n_embd)?;
                let enorm = load_f32_vec(m, &mt.enorm, cfg.n_embd)?;
                let hnorm = load_f32_vec(m, &mt.hnorm, cfg.n_embd)?;
                let embed_tokens = match &mt.embed_tokens {
                    Some(spec) => Some(load_embedding_table(m, spec, cfg.vocab_size, cfg.n_embd)?),
                    None => None,
                };
                let shared_head_norm = match &mt.shared_head_norm {
                    Some(spec) => Some(load_f32_vec(m, spec, cfg.n_embd)?),
                    None => None,
                };
                let shared_head_head = match &mt.shared_head_head {
                    Some(spec) => Some(load_r4_matrix(m, spec, cfg.vocab_size, cfg.n_embd)?),
                    None => None,
                };
                let attn_norm = load_f32_vec(m, &mt.layer.attn_norm, cfg.n_embd)?;
                let ffn_norm = load_f32_vec(m, &mt.layer.ffn_norm, cfg.n_embd)?;
                let attn = load_dsa_mla_weights(m, &cfg, &mt.layer.attn)?;
                let moe = load_moe_layer(m, &cfg, mt.block_id, &mt.layer.mlp)?;
                Some(Glm53MtpWeights {
                    block_id: mt.block_id,
                    eh_proj,
                    enorm,
                    hnorm,
                    embed_tokens,
                    shared_head_norm,
                    shared_head_head,
                    attn_norm,
                    ffn_norm,
                    attn,
                    moe,
                })
            }
            None => None,
        };

        Ok(Self {
            cfg,
            tensor_map,
            token_embd,
            output_norm,
            output,
            layers,
            mtp,
        })
    }

    pub fn forward_token(
        &self,
        token_id: usize,
        pos: usize,
        state: &mut Glm53CpuState,
        pool: Option<&PinnedWorkerPool>,
    ) -> Result<(Vec<f32>, Vec<f32>, Glm53StepTelemetry), String> {
        if token_id >= self.cfg.vocab_size {
            return Err(format!(
                "token_id {token_id} out of range (vocab={})",
                self.cfg.vocab_size
            ));
        }
        if pos != state.seq_len {
            return Err(format!(
                "GLM-5.3 sequential decode expects pos={} == state.seq_len={}",
                pos, state.seq_len
            ));
        }

        let n = self.cfg.n_embd;
        let emb = &self.token_embd[token_id * n..(token_id + 1) * n];
        let mut telemetry = Glm53StepTelemetry::default();
        let mut x_norm = vec![0.0f32; n];
        let mut attn_out = vec![0.0f32; n];
        let mut ffn_out = vec![0.0f32; n];

        state.handoff.reset();

        let h_final = if self.cfg.has_mhc() {
            let mut streams = mhc_init_streams(emb);
            let mut next_streams = vec![0.0f32; streams.len()];

            for (il, layer) in self.layers.iter().enumerate() {
                let mhc = layer
                    .mhc
                    .as_ref()
                    .ok_or_else(|| format!("missing mHC weights on layer {il}"))?;

                let pre_attn = mhc_pre(
                    &streams,
                    &mhc.attn,
                    n,
                    self.cfg.rms_eps,
                    self.cfg.hc_sinkhorn_iters,
                    self.cfg.hc_eps,
                )?;
                rmsnorm_f32(&pre_attn.mixed, &layer.attn_norm, self.cfg.rms_eps, &mut x_norm);
                self.eval_layer_attn(il, layer, pos, &x_norm, state, &mut attn_out, &mut telemetry)?;
                mhc_post(&attn_out, &streams, &pre_attn, n, &mut next_streams)?;
                streams.copy_from_slice(&next_streams);

                let pre_ffn = mhc_pre(
                    &streams,
                    &mhc.ffn,
                    n,
                    self.cfg.rms_eps,
                    self.cfg.hc_sinkhorn_iters,
                    self.cfg.hc_eps,
                )?;
                rmsnorm_f32(&pre_ffn.mixed, &layer.ffn_norm, self.cfg.rms_eps, &mut x_norm);
                self.eval_layer_mlp(layer, &x_norm, pool, &mut ffn_out, &mut telemetry)?;
                mhc_post(&ffn_out, &streams, &pre_ffn, n, &mut next_streams)?;
                streams.copy_from_slice(&next_streams);
            }

            let mut collapsed = vec![0.0f32; n];
            mhc_collapse_mean(&streams, n, &mut collapsed)?;
            collapsed
        } else {
            let mut h = emb.to_vec();
            for (il, layer) in self.layers.iter().enumerate() {
                rmsnorm_f32(&h, &layer.attn_norm, self.cfg.rms_eps, &mut x_norm);
                self.eval_layer_attn(il, layer, pos, &x_norm, state, &mut attn_out, &mut telemetry)?;
                for j in 0..n {
                    h[j] += attn_out[j];
                }

                rmsnorm_f32(&h, &layer.ffn_norm, self.cfg.rms_eps, &mut x_norm);
                self.eval_layer_mlp(layer, &x_norm, pool, &mut ffn_out, &mut telemetry)?;
                for j in 0..n {
                    h[j] += ffn_out[j];
                }
            }
            h
        };

        let mut h_normed = vec![0.0f32; n];
        rmsnorm_f32(&h_final, &self.output_norm, self.cfg.rms_eps, &mut h_normed);
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        self.output.matvec(&h_normed, &mut logits);
        state.seq_len += 1;
        Ok((logits, h_normed, telemetry))
    }

    pub fn forward_mtp_token(
        &self,
        token_id: usize,
        h_prev: &[f32],
        pos: usize,
        state: &mut Glm53CpuState,
        pool: Option<&PinnedWorkerPool>,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let mtp = self
            .mtp
            .as_ref()
            .ok_or_else(|| "model does not contain MTP weights".to_string())?;
        if token_id >= self.cfg.vocab_size {
            return Err(format!(
                "MTP token_id {token_id} out of range (vocab={})",
                self.cfg.vocab_size
            ));
        }
        if pos != state.mtp_seq_len {
            return Err(format!(
                "MTP expects pos={} == state.mtp_seq_len={}",
                pos, state.mtp_seq_len
            ));
        }

        let n = self.cfg.n_embd;
        let emb_table = mtp.embed_tokens.as_deref().unwrap_or(&self.token_embd);
        let tok_embd = &emb_table[token_id * n..(token_id + 1) * n];

        let mut h = vec![0.0f32; n];
        eval_mtp_eh_proj(
            tok_embd,
            h_prev,
            &mtp.enorm,
            &mtp.hnorm,
            &mtp.eh_proj,
            self.cfg.rms_eps,
            &mut h,
        )?;

        let mut x_norm = vec![0.0f32; n];
        let mut attn_out = vec![0.0f32; n];
        rmsnorm_f32(&h, &mtp.attn_norm, self.cfg.rms_eps, &mut x_norm);
        let kv = state
            .mtp_kv
            .as_mut()
            .ok_or_else(|| "state missing mtp_kv".to_string())?;
        let mut mtp_handoff = IndexerHandoff::new();
        let params = DsaMlaStepParams {
            arch: self.cfg.arch,
            layer_idx: mtp.block_id,
            pos,
            rms_eps: self.cfg.rms_eps,
            ln_eps: self.cfg.ln_eps,
            rope_theta: self.cfg.rope_freq_base,
            indexer_n_head: self.cfg.indexer_n_head,
            indexer_head_dim: self.cfg.indexer_head_dim,
            indexer_top_k: self.cfg.indexer_top_k,
            indexer_kpool_select_tail: self.cfg.indexer_kpool_select_tail,
            is_mtp: true,
        };
        let _ = dsa_mla_step_layer(
            &mtp.attn,
            kv,
            &mut state.mtp_idx,
            &mut mtp_handoff,
            &x_norm,
            params,
            &mut attn_out,
        )?;
        for j in 0..n {
            h[j] += attn_out[j];
        }

        let mut ffn_out = vec![0.0f32; n];
        rmsnorm_f32(&h, &mtp.ffn_norm, self.cfg.rms_eps, &mut x_norm);
        let _ = mtp.moe.forward_token(&x_norm, &mut ffn_out, pool)?;
        for j in 0..n {
            h[j] += ffn_out[j];
        }

        let head_norm = mtp.shared_head_norm.as_deref().unwrap_or(&self.output_norm);
        let mut h_normed = vec![0.0f32; n];
        rmsnorm_f32(&h, head_norm, self.cfg.rms_eps, &mut h_normed);
        let head_proj = mtp.shared_head_head.as_ref().unwrap_or(&self.output);
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        head_proj.matvec(&h_normed, &mut logits);
        state.mtp_seq_len += 1;
        Ok((logits, h_normed))
    }

    fn eval_layer_attn(
        &self,
        il: usize,
        layer: &Glm53CpuLayer,
        pos: usize,
        x_norm: &[f32],
        state: &mut Glm53CpuState,
        attn_out: &mut [f32],
        telemetry: &mut Glm53StepTelemetry,
    ) -> Result<(), String> {
        match &layer.attn {
            Glm53CpuLayerAttn::Kda(kw) => {
                let slot = state.kda_layer_slot[il]
                    .ok_or_else(|| format!("missing KDA state slot at layer {il}"))?;
                let kda_state = state
                    .kda
                    .as_mut()
                    .ok_or_else(|| "missing KdaModelState".to_string())?;
                kda_step_layer(
                    kw,
                    &mut kda_state.layers[slot],
                    x_norm,
                    self.cfg.rms_eps,
                    self.cfg.kda_gate_lower_bound,
                    attn_out,
                )?;
                telemetry.kda_layers_run += 1;
            }
            Glm53CpuLayerAttn::DsaMla(dw) => {
                let kv = state.mla_kv[il]
                    .as_mut()
                    .ok_or_else(|| format!("missing MLA KV cache at layer {il}"))?;
                let params = DsaMlaStepParams {
                    arch: self.cfg.arch,
                    layer_idx: il,
                    pos,
                    rms_eps: self.cfg.rms_eps,
                    ln_eps: self.cfg.ln_eps,
                    rope_theta: self.cfg.rope_freq_base,
                    indexer_n_head: self.cfg.indexer_n_head,
                    indexer_head_dim: self.cfg.indexer_head_dim,
                    indexer_top_k: self.cfg.indexer_top_k,
                    indexer_kpool_select_tail: self.cfg.indexer_kpool_select_tail,
                    is_mtp: false,
                };
                let n_sel = dsa_mla_step_layer(
                    dw,
                    kv,
                    &mut state.idx_cache[il],
                    &mut state.handoff,
                    x_norm,
                    params,
                    attn_out,
                )?;
                telemetry.dsa_layers_run += 1;
                telemetry.total_selected_kv += n_sel;
            }
        }
        Ok(())
    }

    fn eval_layer_mlp(
        &self,
        layer: &Glm53CpuLayer,
        x_norm: &[f32],
        pool: Option<&PinnedWorkerPool>,
        ffn_out: &mut [f32],
        telemetry: &mut Glm53StepTelemetry,
    ) -> Result<(), String> {
        match &layer.mlp {
            Glm53CpuMlp::Dense {
                w_gate,
                w_up,
                w_down,
                inter_dim,
                swiglu_limit,
            } => {
                let mut g = vec![0.0f32; *inter_dim];
                let mut u = vec![0.0f32; *inter_dim];
                eval_swiglu_expert(w_gate, w_up, w_down, *swiglu_limit, x_norm, &mut g, &mut u, ffn_out);
            }
            Glm53CpuMlp::SparseMoE(moe) => {
                let st = moe.forward_token(x_norm, ffn_out, pool)?;
                telemetry.moe.routed_evals += st.routed_evals;
                telemetry.moe.vram_hits += st.vram_hits;
                telemetry.moe.zone_a_hits += st.zone_a_hits;
                telemetry.moe.optane_hits += st.optane_hits;
                telemetry.moe.optane_bytes_read += st.optane_bytes_read;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct Glm53KernelSelfTestReport {
    pub device_name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub rmsnorm_rel_l2: f64,
    pub layernorm_rel_l2: f64,
    pub swiglu_clamp_rel_l2: f64,
    pub mhc_sinkhorn_rel_l2: f64,
    pub kpool_compress_rel_l2: f64,
    pub indexer_score_rel_l2: f64,
    pub rope_interleaved_rel_l2: f64,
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

pub fn verify_glm53_sm75_kernels(device_id: i32) -> Result<Glm53KernelSelfTestReport, String> {
    validate_sm75_static_smem(GLM53_MAX_CTA_SMEM_BYTES)?;
    let ctx = CudaContext::new(device_id)?;
    let info = ctx.device_info(device_id)?;
    let ptx = load_or_compile_glm53_ptx()?;
    let module = ctx.load_ptx(&ptx)?;
    let stream = ctx.new_stream()?;

    let n = 256usize;
    let x_host: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin() * 1.7).collect();
    let w_host: Vec<f32> = (0..n).map(|i| 0.75 + 0.25 * ((i as f32) * 0.07).cos()).collect();
    let b_host: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.11).cos() * 0.2).collect();

    let mut rms_ref = vec![0.0f32; n];
    rmsnorm_f32(&x_host, &w_host, 1e-5, &mut rms_ref);
    let d_x = ctx.alloc_bytes(n * 4)?;
    let d_w = ctx.alloc_bytes(n * 4)?;
    let d_b = ctx.alloc_bytes(n * 4)?;
    let d_out = ctx.alloc_bytes(n * 4)?;
    d_x.upload_async(&x_host, &stream)?;
    d_w.upload_async(&w_host, &stream)?;
    d_b.upload_async(&b_host, &stream)?;

    let f_rms = module.function("k_glm53_rmsnorm_f32")?;
    let mut p_x = d_x.as_device_ptr();
    let mut p_w = d_w.as_device_ptr();
    let mut p_b = d_b.as_device_ptr();
    let mut p_out = d_out.as_device_ptr();
    let mut n_i32 = n as i32;
    let mut rms_eps = 1e-5f32;
    let mut params_rms: [*mut c_void; 5] = [
        &mut p_x as *mut _ as *mut c_void,
        &mut p_w as *mut _ as *mut c_void,
        &mut p_out as *mut _ as *mut c_void,
        &mut n_i32 as *mut _ as *mut c_void,
        &mut rms_eps as *mut _ as *mut c_void,
    ];
    // SAFETY: Kernel ABI matches k_glm53_rmsnorm_f32 and buffers stay live until sync.
    unsafe {
        f_rms.launch((1, 1, 1), (256, 1, 1), 0, &stream, &mut params_rms)?;
    }
    let mut rms_gpu = vec![0.0f32; n];
    d_out.download_async(&mut rms_gpu, &stream)?;
    stream.synchronize()?;
    let rmsnorm_rel_l2 = rel_l2_f32(&rms_gpu, &rms_ref);

    let mut ln_ref = vec![0.0f32; n];
    layernorm_f32(&x_host, &w_host, &b_host, 1e-6, &mut ln_ref);
    let f_ln = module.function("k_glm53_layernorm_f32")?;
    let mut ln_eps = 1e-6f32;
    let mut params_ln: [*mut c_void; 6] = [
        &mut p_x as *mut _ as *mut c_void,
        &mut p_w as *mut _ as *mut c_void,
        &mut p_b as *mut _ as *mut c_void,
        &mut p_out as *mut _ as *mut c_void,
        &mut n_i32 as *mut _ as *mut c_void,
        &mut ln_eps as *mut _ as *mut c_void,
    ];
    // SAFETY: Kernel ABI matches k_glm53_layernorm_f32 and buffers stay live until sync.
    unsafe {
        f_ln.launch((1, 1, 1), (256, 1, 1), 0, &stream, &mut params_ln)?;
    }
    let mut ln_gpu = vec![0.0f32; n];
    d_out.download_async(&mut ln_gpu, &stream)?;
    stream.synchronize()?;
    let layernorm_rel_l2 = rel_l2_f32(&ln_gpu, &ln_ref);

    let gate_h: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.21).sin() * 15.0).collect();
    let up_h: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.17).cos() * 14.0).collect();
    let mut sw_ref = gate_h.clone();
    swiglu_clamp_inplace_f32(&mut sw_ref, &up_h, 10.0);
    d_x.upload_async(&gate_h, &stream)?;
    d_w.upload_async(&up_h, &stream)?;
    let f_sw = module.function("k_glm53_swiglu_clamp_f32")?;
    let mut limit_f32 = 10.0f32;
    let mut params_sw: [*mut c_void; 5] = [
        &mut p_x as *mut _ as *mut c_void,
        &mut p_w as *mut _ as *mut c_void,
        &mut p_out as *mut _ as *mut c_void,
        &mut n_i32 as *mut _ as *mut c_void,
        &mut limit_f32 as *mut _ as *mut c_void,
    ];
    // SAFETY: Kernel ABI matches k_glm53_swiglu_clamp_f32 and buffers stay live until sync.
    unsafe {
        f_sw.launch((1, 1, 1), (256, 1, 1), 0, &stream, &mut params_sw)?;
    }
    let mut sw_gpu = vec![0.0f32; n];
    d_out.download_async(&mut sw_gpu, &stream)?;
    stream.synchronize()?;
    let swiglu_clamp_rel_l2 = rel_l2_f32(&sw_gpu, &sw_ref);

    let mut mhc_logits = [0.0f32; 16];
    for (i, v) in mhc_logits.iter_mut().enumerate() {
        *v = ((i as f32) * 0.43 - 1.5).sin() * 1.4;
    }
    let comb_ref_mat = mhc_sinkhorn(&mhc_logits, 20, 1e-6);
    let mut comb_ref = [0.0f32; 16];
    for s in 0..4 {
        for d in 0..4 {
            comb_ref[s * 4 + d] = comb_ref_mat[s][d];
        }
    }
    let d_ml = ctx.alloc_bytes(16 * 4)?;
    let d_mc = ctx.alloc_bytes(16 * 4)?;
    d_ml.upload_async(&mhc_logits, &stream)?;
    let f_mhc = module.function("k_glm53_mhc_sinkhorn_f32")?;
    let mut p_ml = d_ml.as_device_ptr();
    let mut p_mc = d_mc.as_device_ptr();
    let mut iters_i32 = 20i32;
    let mut hc_eps = 1e-6f32;
    let mut params_mhc: [*mut c_void; 4] = [
        &mut p_ml as *mut _ as *mut c_void,
        &mut p_mc as *mut _ as *mut c_void,
        &mut iters_i32 as *mut _ as *mut c_void,
        &mut hc_eps as *mut _ as *mut c_void,
    ];
    // SAFETY: Kernel ABI matches k_glm53_mhc_sinkhorn_f32 and buffers stay live until sync.
    unsafe {
        f_mhc.launch((1, 1, 1), (32, 1, 1), 0, &stream, &mut params_mhc)?;
    }
    let mut comb_gpu = [0.0f32; 16];
    d_mc.download_async(&mut comb_gpu, &stream)?;
    stream.synchronize()?;
    let mhc_sinkhorn_rel_l2 = rel_l2_f32(&comb_gpu, &comb_ref);

    let kpool = 4usize;
    let hd = 32usize;
    let n_pools = 2usize;
    let keys_h: Vec<f32> = (0..n_pools * kpool * hd)
        .map(|i| ((i as f32) * 0.09).sin())
        .collect();
    let gates_h: Vec<f32> = (0..n_pools * kpool * hd)
        .map(|i| ((i as f32) * 0.07).cos() * 0.5)
        .collect();
    let ape_h: Vec<f32> = (0..kpool * hd).map(|i| ((i as f32) * 0.11).sin() * 0.3).collect();
    let mut kc = KpoolIndexerCache::new(hd, kpool)?;
    for t in 0..(n_pools * kpool) {
        kc.push_token(&keys_h[t * hd..(t + 1) * hd], &gates_h[t * hd..(t + 1) * hd], &ape_h)?;
    }
    let d_kk = ctx.alloc_bytes(keys_h.len() * 4)?;
    let d_kg = ctx.alloc_bytes(gates_h.len() * 4)?;
    let d_ka = ctx.alloc_bytes(ape_h.len() * 4)?;
    let d_kp = ctx.alloc_bytes(n_pools * hd * 4)?;
    d_kk.upload_async(&keys_h, &stream)?;
    d_kg.upload_async(&gates_h, &stream)?;
    d_ka.upload_async(&ape_h, &stream)?;
    let f_kp = module.function("k_glm53_kpool_compress_f32")?;
    let mut p_kk = d_kk.as_device_ptr();
    let mut p_kg = d_kg.as_device_ptr();
    let mut p_ka = d_ka.as_device_ptr();
    let mut p_kp = d_kp.as_device_ptr();
    let mut np_i32 = n_pools as i32;
    let mut kp_i32 = kpool as i32;
    let mut hd_i32 = hd as i32;
    let mut params_kp: [*mut c_void; 7] = [
        &mut p_kk as *mut _ as *mut c_void,
        &mut p_kg as *mut _ as *mut c_void,
        &mut p_ka as *mut _ as *mut c_void,
        &mut p_kp as *mut _ as *mut c_void,
        &mut np_i32 as *mut _ as *mut c_void,
        &mut kp_i32 as *mut _ as *mut c_void,
        &mut hd_i32 as *mut _ as *mut c_void,
    ];
    // SAFETY: Kernel ABI matches k_glm53_kpool_compress_f32 and buffers stay live until sync.
    unsafe {
        f_kp.launch((n_pools as u32, 1, 1), (hd as u32, 1, 1), 0, &stream, &mut params_kp)?;
    }
    let mut kp_gpu = vec![0.0f32; n_pools * hd];
    d_kp.download_async(&mut kp_gpu, &stream)?;
    stream.synchronize()?;
    let kpool_compress_rel_l2 = rel_l2_f32(&kp_gpu, &kc.pooled_k);

    let idx_heads = 8usize;
    let q_idx: Vec<f32> = (0..idx_heads * hd).map(|i| ((i as f32) * 0.19).cos()).collect();
    let wp_idx: Vec<f32> = (0..idx_heads).map(|i| 0.4 + 0.1 * (i as f32)).collect();
    let scale = 1.0f64 / ((idx_heads * hd) as f64).sqrt();
    let mut sc_ref = vec![0.0f32; n_pools];
    for p in 0..n_pools {
        let mut s = 0.0f64;
        for h in 0..idx_heads {
            let mut dot = 0.0f64;
            for d in 0..hd {
                dot += (q_idx[h * hd + d] as f64) * (kc.pooled_k[p * hd + d] as f64);
            }
            if dot > 0.0 {
                s += dot * (wp_idx[h] as f64) * scale;
            }
        }
        sc_ref[p] = s as f32;
    }
    let d_qi = ctx.alloc_bytes(q_idx.len() * 4)?;
    let d_wpi = ctx.alloc_bytes(wp_idx.len() * 4)?;
    let d_sc = ctx.alloc_bytes(n_pools * 4)?;
    d_qi.upload_async(&q_idx, &stream)?;
    d_wpi.upload_async(&wp_idx, &stream)?;
    let f_sc = module.function("k_glm53_indexer_score_f32")?;
    let mut p_qi = d_qi.as_device_ptr();
    let mut p_wpi = d_wpi.as_device_ptr();
    let mut p_sc = d_sc.as_device_ptr();
    let mut nh_i32 = idx_heads as i32;
    let mut params_sc: [*mut c_void; 7] = [
        &mut p_qi as *mut _ as *mut c_void,
        &mut p_kp as *mut _ as *mut c_void,
        &mut p_wpi as *mut _ as *mut c_void,
        &mut p_sc as *mut _ as *mut c_void,
        &mut np_i32 as *mut _ as *mut c_void,
        &mut nh_i32 as *mut _ as *mut c_void,
        &mut hd_i32 as *mut _ as *mut c_void,
    ];
    // SAFETY: Kernel ABI matches k_glm53_indexer_score_f32 and buffers stay live until sync.
    unsafe {
        f_sc.launch((n_pools as u32, 1, 1), (32, 1, 1), 0, &stream, &mut params_sc)?;
    }
    let mut sc_gpu = vec![0.0f32; n_pools];
    d_sc.download_async(&mut sc_gpu, &stream)?;
    stream.synchronize()?;
    let indexer_score_rel_l2 = rel_l2_f32(&sc_gpu, &sc_ref);

    let r_heads = 4usize;
    let r_hdim = 64usize;
    let r_dim = 32usize;
    let mut rope_ref: Vec<f32> = (0..r_heads * r_hdim).map(|i| ((i as f32) * 0.05).sin()).collect();
    let rope_in = rope_ref.clone();
    apply_rope_interleaved_heads_f32(&mut rope_ref, r_heads, r_hdim, r_dim, 17, 8_000_000.0);
    let d_rp = ctx.alloc_bytes(rope_in.len() * 4)?;
    d_rp.upload_async(&rope_in, &stream)?;
    let f_rp = module.function("k_glm53_mla_rope_interleaved_f32")?;
    let mut p_rp = d_rp.as_device_ptr();
    let mut rh_i32 = r_heads as i32;
    let mut rhd_i32 = r_hdim as i32;
    let mut rd_i32 = r_dim as i32;
    let mut pos_i32 = 17i32;
    let mut theta_f32 = 8_000_000.0f32;
    let mut params_rp: [*mut c_void; 6] = [
        &mut p_rp as *mut _ as *mut c_void,
        &mut rh_i32 as *mut _ as *mut c_void,
        &mut rhd_i32 as *mut _ as *mut c_void,
        &mut rd_i32 as *mut _ as *mut c_void,
        &mut pos_i32 as *mut _ as *mut c_void,
        &mut theta_f32 as *mut _ as *mut c_void,
    ];
    // SAFETY: Kernel ABI matches k_glm53_mla_rope_interleaved_f32 and buffers stay live until sync.
    unsafe {
        f_rp.launch(
            (r_heads as u32, 1, 1),
            ((r_dim / 2) as u32, 1, 1),
            0,
            &stream,
            &mut params_rp,
        )?;
    }
    let mut rope_gpu = vec![0.0f32; rope_in.len()];
    d_rp.download_async(&mut rope_gpu, &stream)?;
    stream.synchronize()?;
    let rope_interleaved_rel_l2 = rel_l2_f32(&rope_gpu, &rope_ref);

    for (label, err) in [
        ("rmsnorm", rmsnorm_rel_l2),
        ("layernorm", layernorm_rel_l2),
        ("swiglu_clamp", swiglu_clamp_rel_l2),
        ("mhc_sinkhorn", mhc_sinkhorn_rel_l2),
        ("kpool_compress", kpool_compress_rel_l2),
        ("indexer_score", indexer_score_rel_l2),
        ("rope_interleaved", rope_interleaved_rel_l2),
    ] {
        if !err.is_finite() || err > 1e-4 {
            return Err(format!(
                "glm53 sm_75 kernel self-test {label} rel_l2={err:.3e} > 1e-4"
            ));
        }
    }

    Ok(Glm53KernelSelfTestReport {
        device_name: info.name,
        cc_major: info.cc_major,
        cc_minor: info.cc_minor,
        rmsnorm_rel_l2,
        layernorm_rel_l2,
        swiglu_clamp_rel_l2,
        mhc_sinkhorn_rel_l2,
        kpool_compress_rel_l2,
        indexer_score_rel_l2,
        rope_interleaved_rel_l2,
    })
}
