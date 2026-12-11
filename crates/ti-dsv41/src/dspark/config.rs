use std::io;
use std::path::Path;
use ti_format::gguf::{GgmlType, GgufArray, GgufModel, GgufValue};
use crate::config::Dsv41RuntimeConfig;
use crate::kv::DSV41_HEAD_DIM;

pub const DSPARK_NUM_LAYERS: usize = 3;

pub const DSPARK_BLOCK_SIZE: usize = 5;

pub const DSPARK_TARGET_LAYERS: [usize; DSPARK_NUM_LAYERS] = [37, 38, 39];

pub const DSPARK_NOISE_TOKEN_ID: i32 = 128_799;

pub const DSPARK_SLIDING_WINDOW: usize = 128;

pub const DSPARK_MARKOV_RANK: usize = 256;

pub const DSPARK_HIDDEN: usize = 5120;

pub const DSPARK_MAIN_HIDDEN_DIM: usize = DSPARK_NUM_LAYERS * DSPARK_HIDDEN;

pub const DSPARK_CONF_PROJ_DIM: usize = DSPARK_HIDDEN + DSPARK_MARKOV_RANK;

pub const DSPARK_VOCAB_SIZE: usize = 129_280;

pub const DSPARK_PRUNED_VOCAB_SIZE: usize = 32_768;

pub const DSPARK_CAPTURE_MAX_M: usize = 256;

pub const DSPARK_HISTORY_RING_SLOTS: usize = 512;

pub const DSPARK_LOGIT_COMPACT_CAP: usize = 1024;

pub const DSPARK_HYBRID_TARGET_R4_MAX_MIB: usize = 8_192;

pub(super) const DSPARK_LOGIT_REDUCE_BLOCKS: usize = 256;

pub const DSPARK_KV_RING_BYTES: usize =
    DSPARK_NUM_LAYERS * DSPARK_SLIDING_WINDOW * DSV41_HEAD_DIM * 2;

#[derive(Clone, Debug)]
pub struct Dspark1017Config {
    pub block_count: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub n_embd_head_k: usize,
    pub n_embd_head_v: usize,
    pub n_rot: usize,
    pub rope_freq_base: f32,
    pub rms_eps: f32,
    pub n_lora_q: usize,
    pub o_group_count: usize,
    pub o_lora_rank: usize,
    pub sliding_window: usize,
    pub compress_ratios: Vec<u32>,

    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_expert_shared: usize,
    pub n_ff_exp: usize,
    pub expert_gating_func: u32,
    pub expert_weights_scale: f32,
    pub expert_weights_norm: bool,
    pub swiglu_clamp_exp: Vec<f32>,
    pub swiglu_clamp_shexp: Vec<f32>,

    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub hc_single_pass: bool,

    pub block_size: usize,
    pub target_layers: Vec<usize>,
    pub sample_from_anchor: bool,
    pub has_confidence_head: bool,
    pub mask_token_id: i32,
    pub markov_rank: usize,
    pub vocab_size: usize,
}

impl Dspark1017Config {
    pub fn official_1017() -> Self {
        Self {
            block_count: DSPARK_NUM_LAYERS,
            n_embd: DSPARK_HIDDEN,
            n_ff: 2304,
            n_head: 64,
            n_head_kv: 1,
            n_embd_head_k: DSV41_HEAD_DIM,
            n_embd_head_v: DSV41_HEAD_DIM,
            n_rot: 64,
            rope_freq_base: 10_000.0,
            rms_eps: 1e-20,
            n_lora_q: 1280,
            o_group_count: 8,
            o_lora_rank: 1024,
            sliding_window: DSPARK_SLIDING_WINDOW,
            compress_ratios: vec![0, 0, 0],

            n_expert: 128,
            n_expert_used: 3,
            n_expert_shared: 1,
            n_ff_exp: 2304,
            expert_gating_func: 4,
            expert_weights_scale: 1.5,
            expert_weights_norm: true,
            swiglu_clamp_exp: vec![10.0, 10.0, 10.0],
            swiglu_clamp_shexp: vec![10.0, 10.0, 10.0],

            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            hc_eps: 1e-6,
            hc_single_pass: true,

            block_size: DSPARK_BLOCK_SIZE,
            target_layers: DSPARK_TARGET_LAYERS.to_vec(),
            sample_from_anchor: true,
            has_confidence_head: true,
            mask_token_id: DSPARK_NOISE_TOKEN_ID,
            markov_rank: DSPARK_MARKOV_RANK,
            vocab_size: DSPARK_VOCAB_SIZE,
        }
    }

    pub fn from_gguf(m: &GgufModel) -> io::Result<Self> {
        let arch = m
            .meta("general.architecture")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "missing general.architecture")
            })?;
        let prefix = match arch {
            "dflash" => "dflash",
            "dspark" => "dspark",
            "deepseek41_mtp" => "deepseek41_mtp",
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("expected dflash/dspark GGUF architecture, got {other}"),
                ));
            }
        };

        let def = Self::official_1017();
        let u = |k: &str, fallback: usize| -> usize {
            m.meta(&format!("{prefix}.{k}"))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(fallback)
        };
        let f = |k: &str, fallback: f32| -> f32 {
            m.meta(&format!("{prefix}.{k}"))
                .and_then(|v| v.as_f32())
                .unwrap_or(fallback)
        };
        let b = |k: &str, fallback: bool| -> bool {
            m.meta(&format!("{prefix}.{k}"))
                .and_then(|v| v.as_bool())
                .unwrap_or(fallback)
        };
        let u32_arr = |k: &str, fallback: Vec<u32>| -> Vec<u32> {
            match m.meta(&format!("{prefix}.{k}")) {
                Some(GgufValue::Array(GgufArray::U32(a))) => a.clone(),
                Some(GgufValue::Array(GgufArray::I32(a))) => {
                    a.iter().map(|&x| x as u32).collect()
                }
                Some(GgufValue::Array(GgufArray::U64(a))) => {
                    a.iter().map(|&x| x as u32).collect()
                }
                _ => fallback,
            }
        };
        let f32_arr = |k: &str, fallback: Vec<f32>| -> Vec<f32> {
            m.meta(&format!("{prefix}.{k}"))
                .and_then(|v| v.as_f32_slice())
                .map(|s| s.to_vec())
                .unwrap_or(fallback)
        };

        let block_count = u("block_count", def.block_count);
        if block_count != DSPARK_NUM_LAYERS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported DSpark block_count={block_count} (expected {DSPARK_NUM_LAYERS})"),
            ));
        }

        let target_layers: Vec<usize> = u32_arr(
            "target_layers",
            def.target_layers.iter().map(|&x| x as u32).collect(),
        )
        .into_iter()
        .map(|x| x as usize)
        .collect();
        if target_layers.len() != block_count {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "DSpark target_layers len {} != block_count {block_count}",
                    target_layers.len()
                ),
            ));
        }

        let mask_token_id = m
            .meta("tokenizer.ggml.mask_token_id")
            .and_then(|v| v.as_i32())
            .unwrap_or(def.mask_token_id);

        let (markov_rank, vocab_size) = if let Some(mw1) = m
            .tensor_info("markov_w1.weight")
            .or_else(|| m.tensor_info("mtp.2.markov_head.embed.weight"))
        {
            if mw1.dims.len() >= 2 {
                (mw1.dims[0] as usize, mw1.dims[1] as usize)
            } else {
                (def.markov_rank, def.vocab_size)
            }
        } else {
            (def.markov_rank, def.vocab_size)
        };

        Ok(Self {
            block_count,
            n_embd: u("embedding_length", def.n_embd),
            n_ff: u("feed_forward_length", def.n_ff),
            n_head: u("attention.head_count", def.n_head),
            n_head_kv: u("attention.head_count_kv", def.n_head_kv),
            n_embd_head_k: u("attention.key_length", def.n_embd_head_k),
            n_embd_head_v: u("attention.value_length", def.n_embd_head_v),
            n_rot: u("rope.dimension_count", def.n_rot),
            rope_freq_base: f("rope.freq_base", def.rope_freq_base),
            rms_eps: f("attention.layer_norm_rms_epsilon", def.rms_eps),
            n_lora_q: u("attention.q_lora_rank", def.n_lora_q),
            o_group_count: u("attention.output_group_count", def.o_group_count),
            o_lora_rank: u("attention.output_lora_rank", def.o_lora_rank),
            sliding_window: u("attention.sliding_window", def.sliding_window),
            compress_ratios: u32_arr("attention.compress_ratios", def.compress_ratios),

            n_expert: u("expert_count", def.n_expert),
            n_expert_used: u("expert_used_count", def.n_expert_used),
            n_expert_shared: u("expert_shared_count", def.n_expert_shared),
            n_ff_exp: u("expert_feed_forward_length", def.n_ff_exp),
            expert_gating_func: u("expert_gating_func", def.expert_gating_func as usize) as u32,
            expert_weights_scale: f("expert_weights_scale", def.expert_weights_scale),
            expert_weights_norm: b("expert_weights_norm", def.expert_weights_norm),
            swiglu_clamp_exp: f32_arr("swiglu_clamp_exp", def.swiglu_clamp_exp),
            swiglu_clamp_shexp: f32_arr("swiglu_clamp_shexp", def.swiglu_clamp_shexp),

            hc_mult: u("hyper_connection.count", def.hc_mult),
            hc_sinkhorn_iters: u("hyper_connection.sinkhorn_iterations", def.hc_sinkhorn_iters),
            hc_eps: f("hyper_connection.epsilon", def.hc_eps),
            hc_single_pass: b("hyper_connection.single_pass", def.hc_single_pass),

            block_size: u("block_size", def.block_size),
            target_layers,
            sample_from_anchor: b("sample_from_anchor", def.sample_from_anchor),
            has_confidence_head: b("has_confidence_head", def.has_confidence_head),
            mask_token_id,
            markov_rank,
            vocab_size,
        })
    }

    #[inline]
    pub fn total_routed_experts(&self) -> usize {
        self.block_count * self.n_expert
    }
}

#[derive(Clone, Debug)]
pub struct DsparkTensorSpec {
    pub name: String,
    pub ggml_type: GgmlType,
    pub nbytes: usize,
    pub dims: Vec<u64>,
}

#[derive(Clone, Debug)]
pub struct DsparkGgufManifest {
    pub fc: DsparkTensorSpec,
    pub enc_output_norm: DsparkTensorSpec,
    pub output_norm: DsparkTensorSpec,
    pub markov_w1: DsparkTensorSpec,
    pub markov_w2: DsparkTensorSpec,
    pub conf_proj: DsparkTensorSpec,
    pub layers: Vec<DsparkLayerTensorManifest>,
    pub vram_dense_bytes: usize,
    pub ram_routed_bytes: usize,
    pub ram_markov_embed_bytes: usize,
    pub routed_quant_type: GgmlType,
}

#[derive(Clone, Debug)]
pub struct DsparkLayerTensorManifest {
    pub attn_norm: DsparkTensorSpec,
    pub attn_sinks: DsparkTensorSpec,
    pub wq_a: DsparkTensorSpec,
    pub attn_q_a_norm: DsparkTensorSpec,
    pub wq_b: DsparkTensorSpec,
    pub wkv: DsparkTensorSpec,
    pub attn_kv_a_norm: DsparkTensorSpec,
    pub wo_a: DsparkTensorSpec,
    pub wo_b: DsparkTensorSpec,
    pub hc_attn_fn: DsparkTensorSpec,
    pub hc_attn_base: DsparkTensorSpec,
    pub hc_attn_scale: DsparkTensorSpec,
    pub hc_ffn_fn: DsparkTensorSpec,
    pub hc_ffn_base: DsparkTensorSpec,
    pub hc_ffn_scale: DsparkTensorSpec,
    pub ffn_norm: DsparkTensorSpec,
    pub ffn_gate_inp: DsparkTensorSpec,
    pub exp_probs_b: DsparkTensorSpec,
    pub ffn_gate_shexp: DsparkTensorSpec,
    pub ffn_up_shexp: DsparkTensorSpec,
    pub ffn_down_shexp: DsparkTensorSpec,
    pub ffn_gate_exps: DsparkTensorSpec,
    pub ffn_up_exps: DsparkTensorSpec,
    pub ffn_down_exps: DsparkTensorSpec,
}

fn resolve_tensor_spec(m: &GgufModel, candidates: &[String]) -> io::Result<DsparkTensorSpec> {
    for c in candidates {
        if let Some(info) = m.tensor_info(c) {
            return Ok(DsparkTensorSpec {
                name: info.name.clone(),
                ggml_type: info.ggml_type,
                nbytes: info.nbytes,
                dims: info.dims.clone(),
            });
        }
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!("missing DSpark-1017 tensor (tried {candidates:?})"),
    ))
}

fn require_f32(spec: &DsparkTensorSpec) -> io::Result<()> {
    if spec.ggml_type != GgmlType::F32 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "DSpark tensor '{}' MUST stay F32 for acceptance parity, got {:?}",
                spec.name, spec.ggml_type
            ),
        ));
    }
    Ok(())
}

fn require_markov_precision(spec: &DsparkTensorSpec) -> io::Result<()> {
    match spec.ggml_type {
        GgmlType::F16 | GgmlType::BF16 | GgmlType::F32 | GgmlType::Q8_0 => Ok(()),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "DSpark Markov tensor '{}' MUST stay F16/BF16/F32/Q8_0 (never K-quantized!), got {other:?}",
                spec.name
            ),
        )),
    }
}

impl DsparkGgufManifest {
    pub fn from_gguf(m: &GgufModel, cfg: &Dspark1017Config) -> io::Result<Self> {
        let fc = resolve_tensor_spec(
            m,
            &["fc.weight".into(), "mtp.0.main_proj.weight".into()],
        )?;
        let enc_output_norm = resolve_tensor_spec(
            m,
            &[
                "enc.output_norm.weight".into(),
                "mtp.0.main_norm.weight".into(),
            ],
        )?;
        let output_norm = resolve_tensor_spec(
            m,
            &["output_norm.weight".into(), "mtp.2.norm.weight".into()],
        )?;
        let markov_w1 = resolve_tensor_spec(
            m,
            &[
                "markov_w1.weight".into(),
                "mtp.2.markov_head.embed.weight".into(),
            ],
        )?;
        let markov_w2 = resolve_tensor_spec(
            m,
            &[
                "markov_w2.weight".into(),
                "mtp.2.markov_head.head.weight".into(),
            ],
        )?;
        let conf_proj = resolve_tensor_spec(
            m,
            &[
                "conf_proj.weight".into(),
                "mtp.2.confidence_head.proj.weight".into(),
            ],
        )?;

        require_f32(&enc_output_norm)?;
        require_f32(&output_norm)?;
        require_f32(&conf_proj)?;
        require_markov_precision(&markov_w1)?;
        require_markov_precision(&markov_w2)?;

        let mut vram_dense_bytes =
            fc.nbytes + enc_output_norm.nbytes + output_norm.nbytes + markov_w2.nbytes + conf_proj.nbytes;
        let ram_markov_embed_bytes = markov_w1.nbytes;
        let mut ram_routed_bytes = 0usize;
        let mut routed_quant_type = GgmlType::IQ2_XXS;

        let mut layers = Vec::with_capacity(cfg.block_count);
        for il in 0..cfg.block_count {
            let lspec = |suffix: &str| -> io::Result<DsparkTensorSpec> {
                resolve_tensor_spec(
                    m,
                    &[format!("blk.{il}.{suffix}"), format!("mtp.{il}.{suffix}")],
                )
            };
            let attn_norm = lspec("attn_norm.weight")?;
            let attn_sinks = lspec("attn_sinks.weight")?;
            let wq_a = lspec("attn_q_a.weight")?;
            let attn_q_a_norm = lspec("attn_q_a_norm.weight")?;
            let wq_b = lspec("attn_q_b.weight")?;
            let wkv = lspec("attn_kv.weight")?;
            let attn_kv_a_norm = lspec("attn_kv_a_norm.weight")?;
            let wo_a = lspec("attn_output_a.weight")?;
            let wo_b = lspec("attn_output_b.weight")?;
            let hc_attn_fn = lspec("hc_attn_fn.weight")?;
            let hc_attn_base = lspec("hc_attn_base.weight")?;
            let hc_attn_scale = lspec("hc_attn_scale.weight")?;
            let hc_ffn_fn = lspec("hc_ffn_fn.weight")?;
            let hc_ffn_base = lspec("hc_ffn_base.weight")?;
            let hc_ffn_scale = lspec("hc_ffn_scale.weight")?;
            let ffn_norm = lspec("ffn_norm.weight")?;
            let ffn_gate_inp = lspec("ffn_gate_inp.weight")?;
            let exp_probs_b = lspec("exp_probs_b.bias")?;
            let ffn_gate_shexp = lspec("ffn_gate_shexp.weight")?;
            let ffn_up_shexp = lspec("ffn_up_shexp.weight")?;
            let ffn_down_shexp = lspec("ffn_down_shexp.weight")?;
            let ffn_gate_exps = lspec("ffn_gate_exps.weight")?;
            let ffn_up_exps = lspec("ffn_up_exps.weight")?;
            let ffn_down_exps = lspec("ffn_down_exps.weight")?;

            for s in [
                &attn_norm,
                &attn_sinks,
                &attn_q_a_norm,
                &attn_kv_a_norm,
                &hc_attn_fn,
                &hc_attn_base,
                &hc_attn_scale,
                &hc_ffn_fn,
                &hc_ffn_base,
                &hc_ffn_scale,
                &ffn_norm,
                &exp_probs_b,
            ] {
                require_f32(s)?;
            }

            if il == 0 {
                routed_quant_type = ffn_gate_exps.ggml_type;
            }
            ram_routed_bytes += ffn_gate_exps.nbytes + ffn_up_exps.nbytes + ffn_down_exps.nbytes;
            vram_dense_bytes += attn_norm.nbytes
                + attn_sinks.nbytes
                + wq_a.nbytes
                + attn_q_a_norm.nbytes
                + wq_b.nbytes
                + wkv.nbytes
                + attn_kv_a_norm.nbytes
                + wo_a.nbytes
                + wo_b.nbytes
                + hc_attn_fn.nbytes
                + hc_attn_base.nbytes
                + hc_attn_scale.nbytes
                + hc_ffn_fn.nbytes
                + hc_ffn_base.nbytes
                + hc_ffn_scale.nbytes
                + ffn_norm.nbytes
                + ffn_gate_inp.nbytes
                + exp_probs_b.nbytes
                + ffn_gate_shexp.nbytes
                + ffn_up_shexp.nbytes
                + ffn_down_shexp.nbytes;

            layers.push(DsparkLayerTensorManifest {
                attn_norm,
                attn_sinks,
                wq_a,
                attn_q_a_norm,
                wq_b,
                wkv,
                attn_kv_a_norm,
                wo_a,
                wo_b,
                hc_attn_fn,
                hc_attn_base,
                hc_attn_scale,
                hc_ffn_fn,
                hc_ffn_base,
                hc_ffn_scale,
                ffn_norm,
                ffn_gate_inp,
                exp_probs_b,
                ffn_gate_shexp,
                ffn_up_shexp,
                ffn_down_shexp,
                ffn_gate_exps,
                ffn_up_exps,
                ffn_down_exps,
            });
        }

        Ok(Self {
            fc,
            enc_output_norm,
            output_norm,
            markov_w1,
            markov_w2,
            conf_proj,
            layers,
            vram_dense_bytes,
            ram_routed_bytes,
            ram_markov_embed_bytes,
            routed_quant_type,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DsparkRuntimeFlags {
    pub use_q2_k_r4: bool,
    pub use_q8_0_soa: bool,
    pub use_graphs: bool,
    pub profile: bool,
    pub prefault_mmap: bool,
    pub use_woa_f16: bool,
    pub lazy_head_thresh: f32,
    pub cpu_threads: usize,
}

impl DsparkRuntimeFlags {
    #[inline]
    pub fn from_runtime_config(cfg: &Dsv41RuntimeConfig) -> Self {
        Self {
            use_q2_k_r4: cfg.dspark_q2k_r4,
            use_q8_0_soa: cfg.dspark_q8_soa,
            use_graphs: cfg.dspark_graphs,
            profile: cfg.dspark_profile,
            prefault_mmap: cfg.dspark_prefault,
            use_woa_f16: cfg.dspark_woa_f16,
            lazy_head_thresh: cfg.dspark_lazy_head_thresh,
            cpu_threads: cfg.dspark_cpu_threads,
        }
    }

    #[inline]
    pub fn from_env_or_default() -> Self {
        Self::from_runtime_config(&Dsv41RuntimeConfig::from_env_or_default())
    }
}

pub fn dspark_profile_enabled() -> bool {
    Dsv41RuntimeConfig::from_env_or_default().dspark_profile
}

#[inline]
pub(super) fn div_ceil(a: usize, b: usize) -> u32 {
    ((a + b - 1) / b) as u32
}

pub fn dspark_prune_vocab_from_env() -> usize {
    Dsv41RuntimeConfig::from_env_or_default().dspark_prune_vocab
}

pub fn estimate_dspark_vram_reserve_mib(gguf_path: &Path, prune_vocab: usize) -> io::Result<usize> {
    estimate_dspark_vram_reserve_mib_with_flags(
        gguf_path,
        prune_vocab,
        Dsv41RuntimeConfig::from_env_or_default().dspark_woa_f16,
    )
}

pub fn estimate_dspark_vram_reserve_mib_with_flags(
    gguf_path: &Path,
    prune_vocab: usize,
    use_woa_f16: bool,
) -> io::Result<usize> {
    let gguf = GgufModel::open(gguf_path)?;
    let cfg = Dspark1017Config::from_gguf(&gguf)?;
    let manifest = DsparkGgufManifest::from_gguf(&gguf, &cfg)?;

    let is_pruned = prune_vocab > 0 && prune_vocab < cfg.vocab_size;
    let eff_vocab = if is_pruned { prune_vocab } else { cfg.vocab_size };
    let mw2_row_b = manifest.markov_w2.ggml_type.nbytes(cfg.markov_rank)?;
    let mw2_eff_bytes = eff_vocab * mw2_row_b;
    let out_row_b = GgmlType::Q5_K.nbytes(cfg.n_embd)?;
    let out_eff_bytes = if is_pruned { eff_vocab * out_row_b } else { 0 };

    let dense_without_mw2 = manifest
        .vram_dense_bytes
        .saturating_sub(manifest.markov_w2.nbytes);
    let woa_f16_extra = if use_woa_f16 {
        manifest
            .layers
            .iter()
            .filter(|l| l.wo_a.ggml_type == GgmlType::Q8_0)
            .map(|l| (l.wo_a.nbytes / 34) * 30)
            .sum()
    } else {
        0
    };
    let total_bytes = dense_without_mw2
        + woa_f16_extra
        + mw2_eff_bytes
        + out_eff_bytes
        + DSPARK_KV_RING_BYTES
        + DSPARK_CAPTURE_MAX_M * DSPARK_MAIN_HIDDEN_DIM * 4
        + DSPARK_HISTORY_RING_SLOTS * DSPARK_NUM_LAYERS * DSV41_HEAD_DIM * 2
        + 16 * 1024 * 1024
        + 64 * 1024 * 1024;
    Ok((total_bytes + (1024 * 1024 - 1)) / (1024 * 1024))
}

pub fn dspark_vram_reserve_bytes_from_env() -> usize {
    let cfg = Dsv41RuntimeConfig::from_env_or_default();
    let Some(path) = cfg.dspark_gguf.as_deref() else {
        return 0;
    };
    match estimate_dspark_vram_reserve_mib_with_flags(
        path,
        cfg.dspark_prune_vocab,
        cfg.dspark_woa_f16,
    ) {
        Ok(mib) => mib * 1024 * 1024,
        Err(_) => 800 * 1024 * 1024,
    }
}

pub fn plan_dspark_prefill_chunks(
    prompt_len: usize,
    swa_window: usize,
    max_capture_m: usize,
) -> (usize, Vec<(usize, usize)>) {
    if prompt_len == 0 {
        return (0, Vec::new());
    }
    let m_cap = max_capture_m.max(1);
    let tail_len = prompt_len.min(swa_window);
    let bulk_len = prompt_len - tail_len;
    let mut chunks = Vec::new();
    let mut pos = bulk_len;
    while pos < prompt_len {
        let take = (prompt_len - pos).min(m_cap);
        chunks.push((pos, pos + take));
        pos += take;
    }
    (bulk_len, chunks)
}
