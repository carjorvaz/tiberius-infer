use std::collections::BTreeMap;
#[cfg(unix)]
use std::os::unix::fs::FileExt;

use ti_format::gguf::{
    GgmlType, GgufArray, GgufMemoryModel, GgufModel, GgufTensorInfo, GgufValue,
};
use ti_format::EngramCfg;
use ti_moe::gguf_config::{
    opt_bool_any, opt_f32_any, opt_usize_any, req_usize_any, val_bool_vec, val_u32_vec,
    val_u64_vec, GgufMetaSource, GgufMetaVal,
};
use ti_sched::SamplingParams;

pub const HY4_GGUF_ARCH: &str = "hy_v4_flash";
pub const HY4_GGUF_ROUTER_NORM_EPS: f32 = 6.103_515_625e-5;
pub const HY4_GGUF_SWIGLU_LIMIT: f32 = 10.0;
pub const HY4_GGUF_ENGRAM_EPS: f32 = 1.192_092_9e-7;
pub const HY4_GGUF_VRAM_CAP_MIB: usize = 21_504;
pub const HY4_GGUF_DEFAULT_VRAM_TARGET_MIB: usize = 21_150;
pub const HY4_GGUF_ZONE_A_CAP_MIB: usize = 124_928;
pub const HY4_GGUF_MIN_HOT_EXPERTS_PER_LAYER_FOR_DRAFTER: usize = 8;
pub const HY4_GGUF_MAX_ENGRAM_NODE1_CACHE_MB: usize = 28_672;
pub const HY4G_DECODE_GRAPH_CACHE_CAP: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DFly21QuantMode {
    #[default]
    Auto,
    Q8_0,
    Q4_0,
    Native,
}

impl DFly21QuantMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Ok(Self::Auto),
            "q8_0" | "q8" => Ok(Self::Q8_0),
            "q4_0" | "q4" => Ok(Self::Q4_0),
            "native" | "f32" => Ok(Self::Native),
            other => Err(format!(
                "invalid --dfly21-quant '{other}' (expected auto|q8_0|q4_0|native)"
            )),
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::Native => "native",
        }
    }
}

pub trait Hy4GgufSource {
    fn gguf_meta(&self, key: &str) -> Option<&GgufValue>;
    fn gguf_tensor_info(&self, name: &str) -> Option<&GgufTensorInfo>;
    fn gguf_tensor_bytes(&self, name: &str) -> Option<&[u8]>;
    fn gguf_read_tensor_owned(&self, name: &str) -> Result<Vec<u8>, String>;
}

impl Hy4GgufSource for GgufModel {
    #[inline]
    fn gguf_meta(&self, key: &str) -> Option<&GgufValue> {
        self.meta(key)
    }

    #[inline]
    fn gguf_tensor_info(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensor_info(name)
    }

    #[inline]
    fn gguf_tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        self.tensor_bytes(name)
    }

    fn gguf_read_tensor_owned(&self, name: &str) -> Result<Vec<u8>, String> {
        if let Some(sl) = self.tensor_bytes(name) {
            return Ok(sl.to_vec());
        }
        let (file, offset, nbytes) = self
            .tensor_file_loc(name)
            .ok_or_else(|| format!("missing GGUF tensor '{name}'"))?;
        let mut buf = vec![0u8; nbytes];
        #[cfg(unix)]
        {
            file.read_exact_at(&mut buf, offset)
                .map_err(|e| format!("read_exact_at failed for tensor '{name}': {e}"))?;
        }
        #[cfg(not(unix))]
        {
            let _ = (file, offset);
            return Err(format!(
                "non-mmap GGUF tensor read unsupported on non-unix for '{name}'"
            ));
        }
        Ok(buf)
    }
}

impl Hy4GgufSource for GgufMemoryModel {
    #[inline]
    fn gguf_meta(&self, key: &str) -> Option<&GgufValue> {
        self.meta(key)
    }

    #[inline]
    fn gguf_tensor_info(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensor_info(name)
    }

    #[inline]
    fn gguf_tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        self.tensor_bytes(name)
    }

    fn gguf_read_tensor_owned(&self, name: &str) -> Result<Vec<u8>, String> {
        self.tensor_bytes(name)
            .map(|s| s.to_vec())
            .ok_or_else(|| format!("missing memory GGUF tensor '{name}'"))
    }
}

pub struct GgufMetaAdapter<'a, S: Hy4GgufSource + ?Sized>(pub &'a S);

impl<S: Hy4GgufSource + ?Sized> GgufMetaSource for GgufMetaAdapter<'_, S> {
    fn meta_val<'a>(&'a self, key: &str) -> Option<GgufMetaVal<'a>> {
        let v = self.0.gguf_meta(key)?;
        Some(match v {
            GgufValue::Bool(b) => GgufMetaVal::Bool(*b),
            GgufValue::U8(x) => GgufMetaVal::U8(*x),
            GgufValue::I8(x) => GgufMetaVal::I8(*x),
            GgufValue::U16(x) => GgufMetaVal::U16(*x),
            GgufValue::I16(x) => GgufMetaVal::I16(*x),
            GgufValue::U32(x) => GgufMetaVal::U32(*x),
            GgufValue::I32(x) => GgufMetaVal::I32(*x),
            GgufValue::U64(x) => GgufMetaVal::U64(*x),
            GgufValue::I64(x) => GgufMetaVal::I64(*x),
            GgufValue::F32(x) => GgufMetaVal::F32(*x),
            GgufValue::F64(x) => GgufMetaVal::F64(*x),
            GgufValue::String(s) => GgufMetaVal::Str(s.as_str()),
            GgufValue::Array(arr) => match arr {
                GgufArray::Bool(a) => GgufMetaVal::BoolArray(a.as_slice()),
                GgufArray::U8(a) => GgufMetaVal::U8Array(a.as_slice()),
                GgufArray::U32(a) => GgufMetaVal::U32Array(a.as_slice()),
                GgufArray::I32(a) => GgufMetaVal::I32Array(a.as_slice()),
                GgufArray::U64(a) => GgufMetaVal::U64Array(a.as_slice()),
                GgufArray::I64(a) => GgufMetaVal::I64Array(a.as_slice()),
                GgufArray::F32(a) => GgufMetaVal::F32Array(a.as_slice()),
                GgufArray::F64(a) => GgufMetaVal::F64Array(a.as_slice()),
                GgufArray::String(a) => GgufMetaVal::StrArray(a.as_slice()),
                _ => GgufMetaVal::Other,
            },
        })
    }
}

fn gguf_value_to_i32_vec(v: &GgufValue) -> Option<Vec<i32>> {
    match v {
        GgufValue::I32(x) => Some(vec![*x]),
        GgufValue::U32(x) => i32::try_from(*x).ok().map(|v| vec![v]),
        GgufValue::Array(GgufArray::I32(a)) => Some(a.clone()),
        GgufValue::Array(GgufArray::U32(a)) => a
            .iter()
            .map(|&x| i32::try_from(x).ok())
            .collect::<Option<Vec<i32>>>(),
        GgufValue::Array(GgufArray::I64(a)) => a
            .iter()
            .map(|&x| i32::try_from(x).ok())
            .collect::<Option<Vec<i32>>>(),
        GgufValue::Array(GgufArray::U64(a)) => a
            .iter()
            .map(|&x| i32::try_from(x).ok())
            .collect::<Option<Vec<i32>>>(),
        _ => None,
    }
}

fn gguf_value_to_i64_vec(v: &GgufValue) -> Option<Vec<i64>> {
    match v {
        GgufValue::I64(x) => Some(vec![*x]),
        GgufValue::U64(x) => i64::try_from(*x).ok().map(|v| vec![v]),
        GgufValue::Array(GgufArray::I64(a)) => Some(a.clone()),
        GgufValue::Array(GgufArray::U64(a)) => a
            .iter()
            .map(|&x| i64::try_from(x).ok())
            .collect::<Option<Vec<i64>>>(),
        GgufValue::Array(GgufArray::I32(a)) => Some(a.iter().map(|&x| x as i64).collect()),
        GgufValue::Array(GgufArray::U32(a)) => Some(a.iter().map(|&x| x as i64).collect()),
        _ => None,
    }
}

fn first_positive_f32(v: &GgufValue) -> Option<f32> {
    match v {
        GgufValue::F32(x) if x.is_finite() && *x > 0.0 => Some(*x),
        GgufValue::F64(x) if x.is_finite() && *x > 0.0 => Some(*x as f32),
        GgufValue::Array(GgufArray::F32(a)) => a.iter().copied().find(|&x| x.is_finite() && x > 0.0),
        GgufValue::Array(GgufArray::F64(a)) => a
            .iter()
            .copied()
            .find(|&x| x.is_finite() && x > 0.0)
            .map(|x| x as f32),
        _ => None,
    }
}

fn first_positive_usize(v: &GgufValue) -> Option<usize> {
    match v {
        GgufValue::Array(GgufArray::U32(a)) => {
            a.iter().copied().find(|&x| x > 0).map(|x| x as usize)
        }
        GgufValue::Array(GgufArray::I32(a)) => {
            a.iter().copied().find(|&x| x > 0).map(|x| x as usize)
        }
        GgufValue::Array(GgufArray::U64(a)) => a
            .iter()
            .copied()
            .find(|&x| x > 0)
            .and_then(|x| usize::try_from(x).ok()),
        other => other
            .as_u64()
            .filter(|&x| x > 0)
            .and_then(|x| usize::try_from(x).ok()),
    }
}

#[derive(Clone, Debug)]
pub struct Hy4GgufConfig {
    pub arch: String,
    pub block_count_raw: usize,
    pub nextn_predict_layers: usize,
    pub n_layers: usize,
    pub leading_dense_block_count: usize,
    pub hidden: usize,
    pub ff_dense: usize,
    pub vocab: usize,
    pub rms_eps: f32,
    pub hc_mult: usize,
    pub hc_eps: f32,
    pub hc_mag: f32,
    pub q_lora: usize,
    pub kv_lora: usize,
    pub qk_head: usize,
    pub qk_rope: usize,
    pub qk_nope: usize,
    pub v_head: usize,
    pub attn_scale: f32,
    pub heads_per_layer: Vec<usize>,
    pub head_count_kv: usize,
    pub is_swa: Vec<bool>,
    pub is_indexer: Vec<bool>,
    pub sliding_window: usize,
    pub theta_sparse: f64,
    pub theta_swa: f64,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_topk: usize,
    pub idx_kpool: usize,
    pub idx_kpool_select_tail: bool,
    pub n_experts: usize,
    pub top_k: usize,
    pub ff_exp: usize,
    pub latent_dim: usize,
    pub n_shared_experts: usize,
    pub routed_scale: f32,
    pub router_norm: bool,
    pub router_gating_func: u32,
    pub swiglu_limit: f32,
    pub ple_dim: usize,
    pub engram: Option<EngramCfg>,
    pub bos: i32,
    pub eos: i32,
}

impl Hy4GgufConfig {
    pub fn from_gguf(model: &GgufModel) -> Result<Self, String> {
        Self::from_source(model)
    }

    pub fn from_source<S: Hy4GgufSource + ?Sized>(src: &S) -> Result<Self, String> {
        let meta = GgufMetaAdapter(src);
        let arch = src
            .gguf_meta("general.architecture")
            .and_then(GgufValue::as_str)
            .ok_or_else(|| "missing GGUF KV general.architecture".to_string())?
            .to_string();
        if arch != HY4_GGUF_ARCH && arch != "hy_v4" {
            return Err(format!(
                "Hy4GgufConfig: unexpected general.architecture '{arch}' (expected '{HY4_GGUF_ARCH}')"
            ));
        }

        let k = |suffix: &str| -> String { format!("{arch}.{suffix}") };
        let k_can = |suffix: &str| -> String { format!("{HY4_GGUF_ARCH}.{suffix}") };

        let block_count_raw = req_usize_any(
            &meta,
            &[&k("block_count"), &k_can("block_count")],
        )
        .map_err(|e| e.to_string())?;
        let nextn_predict_layers = opt_usize_any(
            &meta,
            &[&k("nextn_predict_layers"), &k_can("nextn_predict_layers")],
            0,
        );
        if nextn_predict_layers >= block_count_raw {
            return Err(format!(
                "Hy4GgufConfig: nextn_predict_layers ({nextn_predict_layers}) >= block_count ({block_count_raw})"
            ));
        }
        let n_layers = block_count_raw - nextn_predict_layers;
        let leading_dense_block_count = opt_usize_any(
            &meta,
            &[
                &k("leading_dense_block_count"),
                &k_can("leading_dense_block_count"),
            ],
            1,
        );
        let hidden = req_usize_any(
            &meta,
            &[&k("embedding_length"), &k_can("embedding_length")],
        )
        .map_err(|e| e.to_string())?;
        let ff_dense = src
            .gguf_meta(&k("feed_forward_length"))
            .or_else(|| src.gguf_meta(&k_can("feed_forward_length")))
            .and_then(first_positive_usize)
            .ok_or_else(|| "missing GGUF KV feed_forward_length".to_string())?;

        let vocab = opt_usize_any(&meta, &[&k("vocab_size"), &k_can("vocab_size")], 0);
        let vocab = if vocab > 0 {
            vocab
        } else if let Some(toks) = src
            .gguf_meta("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_str_slice)
        {
            toks.len()
        } else if let Some(emb) = src.gguf_tensor_info("token_embd.weight") {
            if emb.dims.len() >= 2 {
                usize::try_from(emb.dims[1])
                    .map_err(|_| "token_embd vocab dim overflows usize".to_string())?
            } else {
                return Err("cannot infer vocab_size from token_embd.weight".to_string());
            }
        } else {
            return Err("missing GGUF KV vocab_size / tokenizer.ggml.tokens".to_string());
        };

        let rms_eps = opt_f32_any(
            &meta,
            &[
                &k("attention.layer_norm_rms_epsilon"),
                &k_can("attention.layer_norm_rms_epsilon"),
            ],
            1e-5,
        );
        let hc_mult = opt_usize_any(
            &meta,
            &[
                &k("hyper_connection.count"),
                &k_can("hyper_connection.count"),
            ],
            4,
        );
        let hc_eps = opt_f32_any(
            &meta,
            &[
                &k("hyper_connection.epsilon"),
                &k_can("hyper_connection.epsilon"),
            ],
            1e-6,
        );
        let hc_mag = opt_f32_any(
            &meta,
            &[
                &k("hyper_connection.magnitude"),
                &k_can("hyper_connection.magnitude"),
            ],
            2.0,
        );

        let q_lora = req_usize_any(
            &meta,
            &[
                &k("attention.q_lora_rank"),
                &k_can("attention.q_lora_rank"),
            ],
        )
        .map_err(|e| e.to_string())?;
        let kv_lora = req_usize_any(
            &meta,
            &[
                &k("attention.kv_lora_rank"),
                &k_can("attention.kv_lora_rank"),
            ],
        )
        .map_err(|e| e.to_string())?;
        let qk_rope = opt_usize_any(
            &meta,
            &[&k("rope.dimension_count"), &k_can("rope.dimension_count")],
            64,
        );
        let qk_head = req_usize_any(
            &meta,
            &[
                &k("attention.key_length_mla"),
                &k_can("attention.key_length_mla"),
            ],
        )
        .map_err(|e| e.to_string())?;
        if qk_head <= qk_rope {
            return Err(format!(
                "Hy4GgufConfig: attention.key_length_mla ({qk_head}) <= rope.dimension_count ({qk_rope})"
            ));
        }
        let qk_nope = qk_head - qk_rope;
        let v_head = req_usize_any(
            &meta,
            &[
                &k("attention.value_length_mla"),
                &k_can("attention.value_length_mla"),
            ],
        )
        .map_err(|e| e.to_string())?;
        let attn_scale = 1.0f32 / (qk_head as f32).sqrt();

        let head_count_kv = opt_usize_any(
            &meta,
            &[
                &k("attention.head_count_kv"),
                &k_can("attention.head_count_kv"),
            ],
            1,
        );

        let hc_raw = meta
            .meta_val(&k("attention.head_count"))
            .or_else(|| meta.meta_val(&k_can("attention.head_count")))
            .and_then(val_u32_vec)
            .ok_or_else(|| "missing GGUF KV attention.head_count".to_string())?;
        let heads_per_layer: Vec<usize> = if hc_raw.len() == 1 {
            vec![hc_raw[0] as usize; n_layers]
        } else if hc_raw.len() >= n_layers {
            hc_raw[..n_layers].iter().map(|&h| h as usize).collect()
        } else {
            return Err(format!(
                "attention.head_count len {} < n_layers {n_layers}",
                hc_raw.len()
            ));
        };

        let is_swa: Vec<bool> = if let Some(v) = meta
            .meta_val(&k("attention.sliding_window_pattern"))
            .or_else(|| meta.meta_val(&k_can("attention.sliding_window_pattern")))
            .and_then(val_bool_vec)
        {
            if v.len() == 1 {
                vec![v[0]; n_layers]
            } else if v.len() >= n_layers {
                v[..n_layers].to_vec()
            } else {
                return Err(format!(
                    "attention.sliding_window_pattern len {} < n_layers {n_layers}",
                    v.len()
                ));
            }
        } else {
            vec![false; n_layers]
        };

        let is_indexer: Vec<bool> = if let Some(v) = meta
            .meta_val(&k("attention.indexer.types"))
            .or_else(|| meta.meta_val(&k_can("attention.indexer.types")))
            .and_then(val_bool_vec)
        {
            if v.len() == 1 {
                vec![v[0]; n_layers]
            } else if v.len() >= n_layers {
                v[..n_layers].to_vec()
            } else {
                return Err(format!(
                    "attention.indexer.types len {} < n_layers {n_layers}",
                    v.len()
                ));
            }
        } else {
            is_swa.iter().map(|&s| !s).collect()
        };

        let sliding_window = opt_usize_any(
            &meta,
            &[
                &k("attention.sliding_window"),
                &k_can("attention.sliding_window"),
            ],
            512,
        );
        let theta_sparse = opt_f32_any(
            &meta,
            &[&k("rope.freq_base"), &k_can("rope.freq_base")],
            10_000_000.0,
        ) as f64;
        let theta_swa = opt_f32_any(
            &meta,
            &[&k("rope.freq_base_swa"), &k_can("rope.freq_base_swa")],
            10_000.0,
        ) as f64;

        let idx_heads = opt_usize_any(
            &meta,
            &[
                &k("attention.indexer.head_count"),
                &k_can("attention.indexer.head_count"),
            ],
            16,
        );
        let idx_dim = opt_usize_any(
            &meta,
            &[
                &k("attention.indexer.key_length"),
                &k_can("attention.indexer.key_length"),
            ],
            128,
        );
        let idx_topk = opt_usize_any(
            &meta,
            &[
                &k("attention.indexer.top_k"),
                &k_can("attention.indexer.top_k"),
            ],
            2048,
        );
        let idx_kpool = opt_usize_any(
            &meta,
            &[
                &k("attention.indexer.kpool"),
                &k_can("attention.indexer.kpool"),
            ],
            4,
        );
        let idx_kpool_select_tail = opt_bool_any(
            &meta,
            &[
                &k("attention.indexer.kpool_select_tail"),
                &k_can("attention.indexer.kpool_select_tail"),
            ],
            true,
        );

        let n_experts = opt_usize_any(
            &meta,
            &[&k("expert_count"), &k_can("expert_count")],
            0,
        );
        let top_k = opt_usize_any(
            &meta,
            &[&k("expert_used_count"), &k_can("expert_used_count")],
            0,
        );
        let ff_exp = src
            .gguf_meta(&k("expert_feed_forward_length"))
            .or_else(|| src.gguf_meta(&k_can("expert_feed_forward_length")))
            .and_then(first_positive_usize)
            .unwrap_or(0);
        let latent_dim = opt_usize_any(
            &meta,
            &[&k("expert_latent_length"), &k_can("expert_latent_length")],
            ff_exp,
        );
        let n_shared_experts = opt_usize_any(
            &meta,
            &[&k("expert_shared_count"), &k_can("expert_shared_count")],
            1,
        );
        let routed_scale = opt_f32_any(
            &meta,
            &[&k("expert_weights_scale"), &k_can("expert_weights_scale")],
            3.998,
        );
        let router_norm = opt_bool_any(
            &meta,
            &[&k("expert_weights_norm"), &k_can("expert_weights_norm")],
            true,
        );
        let router_gating_func = opt_usize_any(
            &meta,
            &[&k("expert_gating_func"), &k_can("expert_gating_func")],
            2,
        ) as u32;
        let swiglu_limit = src
            .gguf_meta(&k("swiglu_clamp_exp"))
            .or_else(|| src.gguf_meta(&k_can("swiglu_clamp_exp")))
            .and_then(first_positive_f32)
            .unwrap_or(HY4_GGUF_SWIGLU_LIMIT);

        let ple_dim = opt_usize_any(
            &meta,
            &[
                &k("embedding_length_per_layer_input"),
                &k_can("embedding_length_per_layer_input"),
            ],
            0,
        );

        let engram = Self::parse_engram_cfg(src, &meta, &arch)?;

        let bos = src
            .gguf_meta("tokenizer.ggml.bos_token_id")
            .and_then(GgufValue::as_i32)
            .unwrap_or(120_000);
        let eos = src
            .gguf_meta("tokenizer.ggml.eos_token_id")
            .and_then(GgufValue::as_i32)
            .unwrap_or(120_025);

        let cfg = Self {
            arch,
            block_count_raw,
            nextn_predict_layers,
            n_layers,
            leading_dense_block_count,
            hidden,
            ff_dense,
            vocab,
            rms_eps,
            hc_mult,
            hc_eps,
            hc_mag,
            q_lora,
            kv_lora,
            qk_head,
            qk_rope,
            qk_nope,
            v_head,
            attn_scale,
            heads_per_layer,
            head_count_kv,
            is_swa,
            is_indexer,
            sliding_window,
            theta_sparse,
            theta_swa,
            idx_heads,
            idx_dim,
            idx_topk,
            idx_kpool,
            idx_kpool_select_tail,
            n_experts,
            top_k,
            ff_exp,
            latent_dim,
            n_shared_experts,
            routed_scale,
            router_norm,
            router_gating_func,
            swiglu_limit,
            ple_dim,
            engram,
            bos,
            eos,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn parse_engram_cfg<S: Hy4GgufSource + ?Sized>(
        src: &S,
        meta: &GgufMetaAdapter<'_, S>,
        arch: &str,
    ) -> Result<Option<EngramCfg>, String> {
        let k = |suffix: &str| -> String { format!("{arch}.{suffix}") };
        let k_can = |suffix: &str| -> String { format!("{HY4_GGUF_ARCH}.{suffix}") };

        let layers_val = src
            .gguf_meta(&k("ple.layers"))
            .or_else(|| src.gguf_meta(&k_can("ple.layers")));
        let Some(lv) = layers_val else {
            return Ok(None);
        };
        let layers = gguf_value_to_i32_vec(lv)
            .ok_or_else(|| "bad GGUF KV ple.layers array".to_string())?;
        if layers.is_empty() {
            return Ok(None);
        }
        let n_mod = layers.len();
        let n_gram = opt_usize_any(
            meta,
            &[&k("ple.ngram_size"), &k_can("ple.ngram_size")],
            3,
        );
        let n_head = opt_usize_any(
            meta,
            &[&k("ple.heads_per_ngram"), &k_can("ple.heads_per_ngram")],
            8,
        );
        let n_cols = n_gram.saturating_sub(1).saturating_mul(n_head);
        if n_cols == 0 || n_gram < 2 {
            return Err(format!(
                "invalid Engram ple.ngram_size={n_gram} ple.heads_per_ngram={n_head}"
            ));
        }

        let mult = meta
            .meta_val(&k("ple.layer_multipliers"))
            .or_else(|| meta.meta_val(&k_can("ple.layer_multipliers")))
            .and_then(val_u64_vec)
            .ok_or_else(|| "missing GGUF KV ple.layer_multipliers".to_string())?;
        let primes = meta
            .meta_val(&k("ple.head_vocab_sizes"))
            .or_else(|| meta.meta_val(&k_can("ple.head_vocab_sizes")))
            .and_then(val_u64_vec)
            .ok_or_else(|| "missing GGUF KV ple.head_vocab_sizes".to_string())?;
        let offs = src
            .gguf_meta(&k("ple.head_offsets"))
            .or_else(|| src.gguf_meta(&k_can("ple.head_offsets")))
            .and_then(gguf_value_to_i64_vec)
            .ok_or_else(|| "missing GGUF KV ple.head_offsets".to_string())?;
        let pad_id = opt_usize_any(
            meta,
            &[&k("engram.pad_token_id"), &k_can("engram.pad_token_id")],
            0,
        ) as i64;
        let token_map = src
            .gguf_meta(&k("engram.token_map"))
            .or_else(|| src.gguf_meta(&k_can("engram.token_map")))
            .and_then(gguf_value_to_i32_vec)
            .ok_or_else(|| "missing GGUF KV engram.token_map".to_string())?;
        if pad_id < 0 || (pad_id as usize) >= token_map.len() {
            return Err(format!(
                "engram.pad_token_id {pad_id} out of range (token_map len {})",
                token_map.len()
            ));
        }
        if mult.len() < n_mod * n_gram {
            return Err(format!(
                "ple.layer_multipliers len {} < n_mod*n_gram {}",
                mult.len(),
                n_mod * n_gram
            ));
        }
        if primes.len() < n_mod * n_cols || offs.len() < n_mod * n_cols {
            return Err(format!(
                "ple.head_{{vocab_sizes,offsets}} len ({},{}) < n_mod*n_cols {}",
                primes.len(),
                offs.len(),
                n_mod * n_cols
            ));
        }
        let pad_cid = token_map[pad_id as usize];
        let mut max_end = 0i64;
        for c in 0..(n_mod * n_cols) {
            if primes[c] == 0 {
                return Err(format!("ple.head_vocab_sizes[{c}] == 0"));
            }
            if offs[c] < 0 {
                return Err(format!("ple.head_offsets[{c}] < 0"));
            }
            let end = offs[c]
                .checked_add(primes[c] as i64)
                .ok_or_else(|| "ple bucket range overflow".to_string())?;
            if end > max_end {
                max_end = end;
            }
        }
        Ok(Some(EngramCfg {
            n_mod,
            n_cols,
            n_head,
            n_gram,
            pad_id,
            pad_cid,
            token_map,
            layers,
            mult,
            primes,
            offs,
            total_rows: Some(max_end),
            total_pages: None,
            module_row_counts: Vec::new(),
        }))
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.n_layers == 0 || self.hidden == 0 || self.vocab == 0 {
            return Err(format!(
                "Hy4GgufConfig: invalid core dims n_layers={} hidden={} vocab={}",
                self.n_layers, self.hidden, self.vocab
            ));
        }
        if self.hc_mult == 0 || self.hc_mult > 8 {
            return Err(format!("Hy4GgufConfig: invalid hc_mult {}", self.hc_mult));
        }
        if self.q_lora == 0 || self.kv_lora == 0 || self.qk_nope == 0 || self.qk_rope == 0 || self.v_head == 0 {
            return Err("Hy4GgufConfig: MLA dims must all be > 0".to_string());
        }
        if self.qk_rope % 2 != 0 {
            return Err(format!("Hy4GgufConfig: qk_rope {} must be even", self.qk_rope));
        }
        if self.heads_per_layer.len() != self.n_layers
            || self.is_swa.len() != self.n_layers
            || self.is_indexer.len() != self.n_layers
        {
            return Err("Hy4GgufConfig: per-layer vector len mismatch".to_string());
        }
        for il in 0..self.n_layers {
            if self.heads_per_layer[il] == 0 {
                return Err(format!("Hy4GgufConfig: layer {il} head_count == 0"));
            }
            if self.is_swa[il] && self.is_indexer[il] {
                return Err(format!(
                    "Hy4GgufConfig: layer {il} cannot be both SWA and Compressed Indexer"
                ));
            }
            if self.is_indexer[il] {
                if self.idx_heads == 0 || self.idx_dim <= self.qk_rope || self.idx_kpool < 2 {
                    return Err(format!(
                        "Hy4GgufConfig: invalid indexer dims heads={} dim={} kpool={} qk_rope={}",
                        self.idx_heads, self.idx_dim, self.idx_kpool, self.qk_rope
                    ));
                }
                if self.idx_topk == 0 || self.idx_topk % self.idx_kpool != 0 {
                    return Err(format!(
                        "Hy4GgufConfig: idx_topk {} must be non-zero multiple of kpool {}",
                        self.idx_topk, self.idx_kpool
                    ));
                }
            }
        }
        if self.n_moe_layers() > 0 {
            if self.n_experts == 0 || self.top_k == 0 || self.top_k > self.n_experts {
                return Err(format!(
                    "Hy4GgufConfig: invalid MoE counts n_experts={} top_k={}",
                    self.n_experts, self.top_k
                ));
            }
            if self.ff_exp == 0 || self.latent_dim == 0 {
                return Err(format!(
                    "Hy4GgufConfig: invalid MoE dims ff_exp={} latent_dim={}",
                    self.ff_exp, self.latent_dim
                ));
            }
        }
        if let Some(ref e) = self.engram {
            if self.ple_dim == 0 {
                return Err("Hy4GgufConfig: engram present but ple_dim == 0".to_string());
            }
            for &l in &e.layers {
                if l < 0 || (l as usize) >= self.n_layers {
                    return Err(format!(
                        "Hy4GgufConfig: engram layer {l} out of range 0..{}",
                        self.n_layers
                    ));
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub fn heads_at(&self, il: usize) -> usize {
        self.heads_per_layer[il]
    }

    #[inline]
    pub fn rope_theta_at(&self, il: usize) -> f64 {
        if self.is_swa[il] {
            self.theta_swa
        } else {
            self.theta_sparse
        }
    }

    #[inline]
    pub fn is_moe_layer(&self, il: usize) -> bool {
        il >= self.leading_dense_block_count && self.n_experts > 0
    }

    #[inline]
    pub fn n_moe_layers(&self) -> usize {
        self.n_layers.saturating_sub(self.leading_dense_block_count)
    }

    #[inline]
    pub fn engram_module_for_layer(&self, il: usize) -> Option<usize> {
        let e = self.engram.as_ref()?;
        e.layers.iter().position(|&l| l == il as i32)
    }
}

#[derive(Clone, Debug)]
pub struct Hy4GgufTensorSpec {
    pub name: String,
    pub ggml_type: GgmlType,
    pub dims: Vec<u64>,
    pub nbytes: usize,
}

#[derive(Clone, Debug)]
pub struct Hy4GgufIndexerTensors {
    pub attn_k: Hy4GgufTensorSpec,
    pub k_norm: Hy4GgufTensorSpec,
    pub comp_value: Hy4GgufTensorSpec,
    pub comp_gate: Hy4GgufTensorSpec,
    pub comp_ape: Hy4GgufTensorSpec,
    pub comp_norm: Hy4GgufTensorSpec,
    pub attn_q_b: Hy4GgufTensorSpec,
    pub proj: Hy4GgufTensorSpec,
}

#[derive(Clone, Debug)]
pub struct Hy4GgufEngramTensors {
    pub kv: Hy4GgufTensorSpec,
    pub kv_b: Hy4GgufTensorSpec,
    pub gate: Hy4GgufTensorSpec,
    pub lookup_norm: Hy4GgufTensorSpec,
    pub hc_scale: Hy4GgufTensorSpec,
    pub pre_gamma: Hy4GgufTensorSpec,
}

#[derive(Clone, Debug)]
pub enum Hy4GgufFfnTensors {
    Dense {
        gate: Hy4GgufTensorSpec,
        up: Hy4GgufTensorSpec,
        down: Hy4GgufTensorSpec,
    },
    LatentMoe {
        gate_inp: Hy4GgufTensorSpec,
        exp_probs_b: Hy4GgufTensorSpec,
        routed_down: Hy4GgufTensorSpec,
        routed_up: Hy4GgufTensorSpec,
        shexp_gate: Hy4GgufTensorSpec,
        shexp_up: Hy4GgufTensorSpec,
        shexp_down: Hy4GgufTensorSpec,
        exps_gate: Hy4GgufTensorSpec,
        exps_up: Hy4GgufTensorSpec,
        exps_down: Hy4GgufTensorSpec,
    },
}

#[derive(Clone, Debug)]
pub struct Hy4GgufLayerTensors {
    pub layer_idx: usize,
    pub hc_attn_fn: Hy4GgufTensorSpec,
    pub hc_attn_base: Hy4GgufTensorSpec,
    pub hc_attn_scale: Hy4GgufTensorSpec,
    pub hc_ffn_fn: Hy4GgufTensorSpec,
    pub hc_ffn_base: Hy4GgufTensorSpec,
    pub hc_ffn_scale: Hy4GgufTensorSpec,
    pub attn_norm: Hy4GgufTensorSpec,
    pub attn_q_a: Hy4GgufTensorSpec,
    pub attn_q_a_norm: Hy4GgufTensorSpec,
    pub attn_q_b: Hy4GgufTensorSpec,
    pub attn_kv_a_mqa: Hy4GgufTensorSpec,
    pub attn_kv_a_norm: Hy4GgufTensorSpec,
    pub attn_k_b: Hy4GgufTensorSpec,
    pub attn_v_b: Hy4GgufTensorSpec,
    pub attn_gate: Hy4GgufTensorSpec,
    pub attn_sinks: Hy4GgufTensorSpec,
    pub attn_output: Hy4GgufTensorSpec,
    pub post_attention_norm: Hy4GgufTensorSpec,
    pub ffn_norm: Hy4GgufTensorSpec,
    pub post_ffw_norm: Hy4GgufTensorSpec,
    pub indexer: Option<Hy4GgufIndexerTensors>,
    pub engram: Option<Hy4GgufEngramTensors>,
    pub ffn: Hy4GgufFfnTensors,
}

#[derive(Clone, Debug)]
pub struct Hy4GgufTensorMap {
    pub token_embd: Hy4GgufTensorSpec,
    pub output: Hy4GgufTensorSpec,
    pub output_norm: Hy4GgufTensorSpec,
    pub output_hc_fn: Hy4GgufTensorSpec,
    pub output_hc_base: Hy4GgufTensorSpec,
    pub output_hc_scale: Hy4GgufTensorSpec,
    pub layers: Vec<Hy4GgufLayerTensors>,
}

fn dims_match_ignore_trailing_ones(actual: &[u64], expected: &[usize]) -> bool {
    if actual.len() < expected.len() {
        return false;
    }
    for (i, &e) in expected.iter().enumerate() {
        if actual[i] != e as u64 {
            return false;
        }
    }
    actual[expected.len()..].iter().all(|&d| d == 1)
}

fn is_allowed_dense_weight_dtype(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q8_0
            | GgmlType::BF16
            | GgmlType::F16
            | GgmlType::F32
            | GgmlType::Q6_K
            | GgmlType::Q5_K
            | GgmlType::Q4_K
            | GgmlType::Q3_K
            | GgmlType::Q2_K
            | GgmlType::IQ4_XS
    )
}

fn is_allowed_norm_dtype(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
}

fn is_allowed_expert_dtype(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q2_K
            | GgmlType::Q3_K
            | GgmlType::Q4_K
            | GgmlType::Q5_K
            | GgmlType::Q6_K
            | GgmlType::IQ4_XS
            | GgmlType::Q8_0
            | GgmlType::BF16
            | GgmlType::F16
            | GgmlType::F32
    )
}

fn req_tensor_any<S: Hy4GgufSource + ?Sized>(
    src: &S,
    candidates: &[String],
    expected_dims: &[usize],
    dtype_ok: fn(GgmlType) -> bool,
) -> Result<Hy4GgufTensorSpec, String> {
    for name in candidates {
        if let Some(info) = src.gguf_tensor_info(name) {
            if !dims_match_ignore_trailing_ones(&info.dims, expected_dims) {
                return Err(format!(
                    "GGUF tensor '{name}' dims {:?} != expected {expected_dims:?}",
                    info.dims
                ));
            }
            if !dtype_ok(info.ggml_type) {
                return Err(format!(
                    "GGUF tensor '{name}' has unsupported dtype {:?}",
                    info.ggml_type
                ));
            }
            return Ok(Hy4GgufTensorSpec {
                name: info.name.clone(),
                ggml_type: info.ggml_type,
                dims: info.dims.clone(),
                nbytes: info.nbytes,
            });
        }
    }
    Err(format!(
        "missing required Hy4 GGUF tensor (tried {candidates:?})"
    ))
}

impl Hy4GgufTensorMap {
    pub fn from_gguf(model: &GgufModel, cfg: &Hy4GgufConfig) -> Result<Self, String> {
        Self::from_source(model, cfg)
    }

    pub fn from_source<S: Hy4GgufSource + ?Sized>(
        src: &S,
        cfg: &Hy4GgufConfig,
    ) -> Result<Self, String> {
        let d = cfg.hidden;
        let hc = cfg.hc_mult;
        let hc_d = hc * d;

        let token_embd = req_tensor_any(
            src,
            &["token_embd.weight".to_string()],
            &[d, cfg.vocab],
            is_allowed_dense_weight_dtype,
        )?;
        let output = req_tensor_any(
            src,
            &["output.weight".to_string()],
            &[d, cfg.vocab],
            is_allowed_dense_weight_dtype,
        )?;
        let output_norm = req_tensor_any(
            src,
            &["output_norm.weight".to_string()],
            &[d],
            is_allowed_norm_dtype,
        )?;
        let output_hc_fn = req_tensor_any(
            src,
            &["output_hc_fn.weight".to_string()],
            &[hc_d, hc],
            is_allowed_norm_dtype,
        )?;
        let output_hc_base = req_tensor_any(
            src,
            &["output_hc_base.weight".to_string()],
            &[hc],
            is_allowed_norm_dtype,
        )?;
        let output_hc_scale = req_tensor_any(
            src,
            &["output_hc_scale.weight".to_string()],
            &[1],
            is_allowed_norm_dtype,
        )?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for il in 0..cfg.n_layers {
            let nh = cfg.heads_at(il);
            let p = format!("blk.{il}");

            let hc_attn_fn = req_tensor_any(
                src,
                &[format!("{p}.hc_attn_fn.weight")],
                &[hc_d, 2 * hc],
                is_allowed_norm_dtype,
            )?;
            let hc_attn_base = req_tensor_any(
                src,
                &[format!("{p}.hc_attn_base.weight")],
                &[2 * hc],
                is_allowed_norm_dtype,
            )?;
            let hc_attn_scale = req_tensor_any(
                src,
                &[format!("{p}.hc_attn_scale.weight")],
                &[2],
                is_allowed_norm_dtype,
            )?;
            let hc_ffn_fn = req_tensor_any(
                src,
                &[format!("{p}.hc_ffn_fn.weight")],
                &[hc_d, 2 * hc],
                is_allowed_norm_dtype,
            )?;
            let hc_ffn_base = req_tensor_any(
                src,
                &[format!("{p}.hc_ffn_base.weight")],
                &[2 * hc],
                is_allowed_norm_dtype,
            )?;
            let hc_ffn_scale = req_tensor_any(
                src,
                &[format!("{p}.hc_ffn_scale.weight")],
                &[2],
                is_allowed_norm_dtype,
            )?;

            let attn_norm = req_tensor_any(
                src,
                &[format!("{p}.attn_norm.weight")],
                &[d],
                is_allowed_norm_dtype,
            )?;
            let attn_q_a = req_tensor_any(
                src,
                &[format!("{p}.attn_q_a.weight")],
                &[d, cfg.q_lora],
                is_allowed_dense_weight_dtype,
            )?;
            let attn_q_a_norm = req_tensor_any(
                src,
                &[format!("{p}.attn_q_a_norm.weight")],
                &[cfg.q_lora],
                is_allowed_norm_dtype,
            )?;
            let attn_q_b = req_tensor_any(
                src,
                &[format!("{p}.attn_q_b.weight")],
                &[cfg.q_lora, nh * cfg.qk_head],
                is_allowed_dense_weight_dtype,
            )?;
            let attn_kv_a_mqa = req_tensor_any(
                src,
                &[format!("{p}.attn_kv_a_mqa.weight")],
                &[d, cfg.kv_lora + cfg.qk_rope],
                is_allowed_dense_weight_dtype,
            )?;
            let attn_kv_a_norm = req_tensor_any(
                src,
                &[format!("{p}.attn_kv_a_norm.weight")],
                &[cfg.kv_lora],
                is_allowed_norm_dtype,
            )?;
            let attn_k_b = req_tensor_any(
                src,
                &[format!("{p}.attn_k_b.weight")],
                &[cfg.qk_nope, cfg.kv_lora, nh],
                is_allowed_dense_weight_dtype,
            )?;
            let attn_v_b = req_tensor_any(
                src,
                &[format!("{p}.attn_v_b.weight")],
                &[cfg.kv_lora, cfg.v_head, nh],
                is_allowed_dense_weight_dtype,
            )?;
            let attn_gate = req_tensor_any(
                src,
                &[format!("{p}.attn_gate.weight")],
                &[d, nh * cfg.v_head],
                is_allowed_dense_weight_dtype,
            )?;
            let attn_sinks = req_tensor_any(
                src,
                &[
                    format!("{p}.attn_sinks.weight"),
                    format!("{p}.attn_sinks"),
                ],
                &[nh],
                is_allowed_norm_dtype,
            )?;
            let attn_output = req_tensor_any(
                src,
                &[format!("{p}.attn_output.weight")],
                &[nh * cfg.v_head, d],
                is_allowed_dense_weight_dtype,
            )?;
            let post_attention_norm = req_tensor_any(
                src,
                &[format!("{p}.post_attention_norm.weight")],
                &[d],
                is_allowed_norm_dtype,
            )?;
            let ffn_norm = req_tensor_any(
                src,
                &[format!("{p}.ffn_norm.weight")],
                &[d],
                is_allowed_norm_dtype,
            )?;
            let post_ffw_norm = req_tensor_any(
                src,
                &[format!("{p}.post_ffw_norm.weight")],
                &[d],
                is_allowed_norm_dtype,
            )?;

            let indexer = if cfg.is_indexer[il] {
                Some(Hy4GgufIndexerTensors {
                    attn_k: req_tensor_any(
                        src,
                        &[format!("{p}.indexer.attn_k.weight")],
                        &[d, cfg.idx_dim],
                        is_allowed_dense_weight_dtype,
                    )?,
                    k_norm: req_tensor_any(
                        src,
                        &[format!("{p}.indexer.k_norm.weight")],
                        &[cfg.idx_dim],
                        is_allowed_norm_dtype,
                    )?,
                    comp_value: req_tensor_any(
                        src,
                        &[format!("{p}.indexer_compressor_value.weight")],
                        &[cfg.idx_dim, cfg.idx_dim],
                        is_allowed_dense_weight_dtype,
                    )?,
                    comp_gate: req_tensor_any(
                        src,
                        &[format!("{p}.indexer_compressor_gate.weight")],
                        &[cfg.idx_dim, cfg.idx_dim],
                        is_allowed_dense_weight_dtype,
                    )?,
                    comp_ape: req_tensor_any(
                        src,
                        &[
                            format!("{p}.indexer_compressor_ape.weight"),
                            format!("{p}.indexer_compressor_ape"),
                        ],
                        &[cfg.idx_dim, cfg.idx_kpool],
                        is_allowed_norm_dtype,
                    )?,
                    comp_norm: req_tensor_any(
                        src,
                        &[format!("{p}.indexer_compressor_norm.weight")],
                        &[cfg.idx_dim],
                        is_allowed_norm_dtype,
                    )?,
                    attn_q_b: req_tensor_any(
                        src,
                        &[format!("{p}.indexer.attn_q_b.weight")],
                        &[cfg.q_lora, cfg.idx_heads * cfg.idx_dim],
                        is_allowed_dense_weight_dtype,
                    )?,
                    proj: req_tensor_any(
                        src,
                        &[format!("{p}.indexer.proj.weight")],
                        &[d, cfg.idx_heads],
                        is_allowed_dense_weight_dtype,
                    )?,
                })
            } else {
                None
            };

            let engram = if cfg.engram_module_for_layer(il).is_some() {
                let n_cols = cfg.engram.as_ref().map_or(0, |e| e.n_cols);
                let ple_w = n_cols * cfg.ple_dim;
                Some(Hy4GgufEngramTensors {
                    kv: req_tensor_any(
                        src,
                        &[format!("{p}.engram_kv.weight")],
                        &[ple_w, d * (hc + 1)],
                        is_allowed_dense_weight_dtype,
                    )?,
                    kv_b: req_tensor_any(
                        src,
                        &[format!("{p}.engram_kv_b.weight")],
                        &[d, hc + 1],
                        is_allowed_norm_dtype,
                    )?,
                    gate: req_tensor_any(
                        src,
                        &[format!("{p}.engram_gate.weight")],
                        &[d, hc],
                        is_allowed_norm_dtype,
                    )?,
                    lookup_norm: req_tensor_any(
                        src,
                        &[format!("{p}.engram_lookup_norm.weight")],
                        &[cfg.ple_dim, n_cols],
                        is_allowed_norm_dtype,
                    )?,
                    hc_scale: req_tensor_any(
                        src,
                        &[format!("{p}.engram_hc_scale.weight")],
                        &[d, hc],
                        is_allowed_norm_dtype,
                    )?,
                    pre_gamma: req_tensor_any(
                        src,
                        &[format!("{p}.engram_pre_gamma.weight")],
                        &[d],
                        is_allowed_norm_dtype,
                    )?,
                })
            } else {
                None
            };

            let ffn = if cfg.is_moe_layer(il) {
                let lat = cfg.latent_dim;
                let ff_e = cfg.ff_exp;
                let ne = cfg.n_experts;
                Hy4GgufFfnTensors::LatentMoe {
                    gate_inp: req_tensor_any(
                        src,
                        &[format!("{p}.ffn_gate_inp.weight")],
                        &[d, ne],
                        is_allowed_dense_weight_dtype,
                    )?,
                    exp_probs_b: req_tensor_any(
                        src,
                        &[
                            format!("{p}.exp_probs_b.bias"),
                            format!("{p}.ffn_exp_probs_b.bias"),
                        ],
                        &[ne],
                        is_allowed_norm_dtype,
                    )?,
                    routed_down: req_tensor_any(
                        src,
                        &[format!("{p}.ffn_routed_down.weight")],
                        &[d, lat],
                        is_allowed_dense_weight_dtype,
                    )?,
                    routed_up: req_tensor_any(
                        src,
                        &[format!("{p}.ffn_routed_up.weight")],
                        &[lat, d],
                        is_allowed_dense_weight_dtype,
                    )?,
                    shexp_gate: req_tensor_any(
                        src,
                        &[format!("{p}.ffn_gate_shexp.weight")],
                        &[d, lat],
                        is_allowed_dense_weight_dtype,
                    )?,
                    shexp_up: req_tensor_any(
                        src,
                        &[format!("{p}.ffn_up_shexp.weight")],
                        &[d, lat],
                        is_allowed_dense_weight_dtype,
                    )?,
                    shexp_down: req_tensor_any(
                        src,
                        &[format!("{p}.ffn_down_shexp.weight")],
                        &[lat, d],
                        is_allowed_dense_weight_dtype,
                    )?,
                    exps_gate: req_tensor_any(
                        src,
                        &[format!("{p}.ffn_gate_exps.weight")],
                        &[lat, ff_e, ne],
                        is_allowed_expert_dtype,
                    )?,
                    exps_up: req_tensor_any(
                        src,
                        &[format!("{p}.ffn_up_exps.weight")],
                        &[lat, ff_e, ne],
                        is_allowed_expert_dtype,
                    )?,
                    exps_down: req_tensor_any(
                        src,
                        &[format!("{p}.ffn_down_exps.weight")],
                        &[ff_e, lat, ne],
                        is_allowed_expert_dtype,
                    )?,
                }
            } else {
                Hy4GgufFfnTensors::Dense {
                    gate: req_tensor_any(
                        src,
                        &[format!("{p}.ffn_gate.weight")],
                        &[d, cfg.ff_dense],
                        is_allowed_dense_weight_dtype,
                    )?,
                    up: req_tensor_any(
                        src,
                        &[format!("{p}.ffn_up.weight")],
                        &[d, cfg.ff_dense],
                        is_allowed_dense_weight_dtype,
                    )?,
                    down: req_tensor_any(
                        src,
                        &[format!("{p}.ffn_down.weight")],
                        &[cfg.ff_dense, d],
                        is_allowed_dense_weight_dtype,
                    )?,
                }
            };

            layers.push(Hy4GgufLayerTensors {
                layer_idx: il,
                hc_attn_fn,
                hc_attn_base,
                hc_attn_scale,
                hc_ffn_fn,
                hc_ffn_base,
                hc_ffn_scale,
                attn_norm,
                attn_q_a,
                attn_q_a_norm,
                attn_q_b,
                attn_kv_a_mqa,
                attn_kv_a_norm,
                attn_k_b,
                attn_v_b,
                attn_gate,
                attn_sinks,
                attn_output,
                post_attention_norm,
                ffn_norm,
                post_ffw_norm,
                indexer,
                engram,
                ffn,
            });
        }

        Ok(Self {
            token_embd,
            output,
            output_norm,
            output_hc_fn,
            output_hc_base,
            output_hc_scale,
            layers,
        })
    }

    pub fn expert_dtype_histogram(&self) -> BTreeMap<String, usize> {
        let mut counts = BTreeMap::new();
        for l in &self.layers {
            if let Hy4GgufFfnTensors::LatentMoe {
                exps_gate,
                exps_up,
                exps_down,
                ..
            } = &l.ffn
            {
                for spec in [exps_gate, exps_up, exps_down] {
                    *counts.entry(format!("{:?}", spec.ggml_type)).or_insert(0) += 1;
                }
            }
        }
        counts
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hy4GgufRuntimeConfig {
    pub vram_cap_mib: usize,
    pub zone_a_cap_mib: usize,
    pub threads: usize,
    pub hugetlb_1g: bool,
    pub hist1024_sampling: bool,
    pub compact_logits_with_z: bool,
    pub dfly21_quant: DFly21QuantMode,
    pub deterministic: bool,
    pub strict_node0: bool,
    pub min_hot_experts_per_layer_for_drafter: usize,
    pub engram_node1_cache_mb: usize,
    pub gpu_greedy_argmax: bool,
}

impl Default for Hy4GgufRuntimeConfig {
    fn default() -> Self {
        Self {
            vram_cap_mib: HY4_GGUF_DEFAULT_VRAM_TARGET_MIB,
            zone_a_cap_mib: HY4_GGUF_ZONE_A_CAP_MIB,
            threads: 12,
            hugetlb_1g: false,
            hist1024_sampling: false,
            compact_logits_with_z: true,
            dfly21_quant: DFly21QuantMode::Auto,
            deterministic: false,
            strict_node0: true,
            min_hot_experts_per_layer_for_drafter: HY4_GGUF_MIN_HOT_EXPERTS_PER_LAYER_FOR_DRAFTER,
            engram_node1_cache_mb: 0,
            gpu_greedy_argmax: true,
        }
    }
}

fn parse_env_bool(key: &str, v: &str) -> Result<bool, String> {
    match v.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        other => Err(format!("invalid boolean {key}='{other}'")),
    }
}

fn parse_env_usize(key: &str, v: &str) -> Result<usize, String> {
    v.trim()
        .parse::<usize>()
        .map_err(|_| format!("invalid integer {key}='{v}'"))
}

impl Hy4GgufRuntimeConfig {
    pub fn from_env() -> Result<Self, String> {
        Self::parse_from(|k| std::env::var(k).ok())
    }

    pub fn parse_from<F>(mut get: F) -> Result<Self, String>
    where
        F: FnMut(&str) -> Option<String>,
    {
        let mut cfg = Self::default();
        if let Some(v) = get("TI_HY4_VRAM_CAP_MIB").filter(|s| !s.trim().is_empty()) {
            cfg.vram_cap_mib = parse_env_usize("TI_HY4_VRAM_CAP_MIB", &v)?;
        }
        if let Some(v) = get("TI_HY4_ZONE_A_CAP_MIB").filter(|s| !s.trim().is_empty()) {
            cfg.zone_a_cap_mib = parse_env_usize("TI_HY4_ZONE_A_CAP_MIB", &v)?;
        }
        if let Some(v) = get("TI_HY4_THREADS").filter(|s| !s.trim().is_empty()) {
            cfg.threads = parse_env_usize("TI_HY4_THREADS", &v)?;
        }
        if let Some(v) = get("TI_HUGETLB_1G").filter(|s| !s.trim().is_empty()) {
            cfg.hugetlb_1g = parse_env_bool("TI_HUGETLB_1G", &v)?;
        }
        if let Some(v) = get("TI_HY4_HIST1024").filter(|s| !s.trim().is_empty()) {
            cfg.hist1024_sampling = parse_env_bool("TI_HY4_HIST1024", &v)?;
        }
        if let Some(v) = get("TI_HY4_COMPACT_Z").filter(|s| !s.trim().is_empty()) {
            cfg.compact_logits_with_z = parse_env_bool("TI_HY4_COMPACT_Z", &v)?;
        }
        if let Some(v) = get("TI_HY4_DFLY21_QUANT").filter(|s| !s.trim().is_empty()) {
            cfg.dfly21_quant = DFly21QuantMode::parse(&v)?;
        }
        if let Some(v) = get("TI_HY4_DETERMINISTIC").filter(|s| !s.trim().is_empty()) {
            cfg.deterministic = parse_env_bool("TI_HY4_DETERMINISTIC", &v)?;
        }
        if let Some(v) = get("TI_HY4_STRICT_NODE0").filter(|s| !s.trim().is_empty()) {
            cfg.strict_node0 = parse_env_bool("TI_HY4_STRICT_NODE0", &v)?;
        }
        if let Some(v) = get("TI_HY4_ENGRAM_NODE1_CACHE_MB").filter(|s| !s.trim().is_empty()) {
            cfg.engram_node1_cache_mb = parse_env_usize("TI_HY4_ENGRAM_NODE1_CACHE_MB", &v)?;
        }
        if let Some(v) = get("TI_HY4_GPU_GREEDY_ARGMAX").filter(|s| !s.trim().is_empty()) {
            cfg.gpu_greedy_argmax = parse_env_bool("TI_HY4_GPU_GREEDY_ARGMAX", &v)?;
        }
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.vram_cap_mib == 0 || self.vram_cap_mib > HY4_GGUF_VRAM_CAP_MIB {
            return Err(format!(
                "Hy4GgufRuntimeConfig: vram_cap_mib {} must be in 1..={}",
                self.vram_cap_mib, HY4_GGUF_VRAM_CAP_MIB
            ));
        }
        if self.zone_a_cap_mib == 0 || self.zone_a_cap_mib > 130_714 {
            return Err(format!(
                "Hy4GgufRuntimeConfig: zone_a_cap_mib {} out of Zone-A bounds",
                self.zone_a_cap_mib
            ));
        }
        if self.threads == 0 || self.threads > 128 {
            return Err(format!(
                "Hy4GgufRuntimeConfig: threads {} must be in 1..=128",
                self.threads
            ));
        }
        if self.engram_node1_cache_mb > HY4_GGUF_MAX_ENGRAM_NODE1_CACHE_MB {
            return Err(format!(
                "Hy4GgufRuntimeConfig: engram_node1_cache_mb {} exceeds Zone-B cap {HY4_GGUF_MAX_ENGRAM_NODE1_CACHE_MB}",
                self.engram_node1_cache_mb
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn drafter_fits(&self, hot_experts_per_layer: &[usize]) -> bool {
        if hot_experts_per_layer.is_empty() {
            return true;
        }
        hot_experts_per_layer
            .iter()
            .all(|&h| h >= self.min_hot_experts_per_layer_for_drafter)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Hy4GgufDecodeGraphKey {
    pub m: usize,
    pub use_sparse: bool,
    pub swa_split_kv: usize,
    pub dsa_split_kv: usize,
    pub idx_max_g_bucket: usize,
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub const fn hy4g_decode_graph_eligible(
    use_cuda_graphs: bool,
    m: usize,
    total_m: usize,
    max_batch: usize,
    swa_wrap_conflict: bool,
    has_nonzero_proj_scale: bool,
    has_nonzero_steer: bool,
) -> bool {
    use_cuda_graphs
        && m > 0
        && m == total_m
        && m <= max_batch
        && !swa_wrap_conflict
        && !has_nonzero_proj_scale
        && !has_nonzero_steer
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn hy4g_decode_graph_key(
    m: usize,
    max_pos: i32,
    max_seq_len: usize,
    sliding_window: usize,
    has_indexer: bool,
    idx_topk: usize,
    idx_kpool: usize,
    idx_max_g: usize,
    split_kv_max: usize,
) -> Hy4GgufDecodeGraphKey {
    let use_sparse = has_indexer && max_pos >= idx_topk as i32;
    let swa_split_kv = (max_seq_len.min(sliding_window) / 256).clamp(1, 4);
    let dsa_split_kv = if use_sparse {
        (idx_topk / 256).clamp(1, split_kv_max.max(1))
    } else {
        (max_seq_len / 512).clamp(1, split_kv_max.max(1))
    };
    let idx_max_g_bucket = if use_sparse && idx_kpool > 0 && idx_max_g > 0 {
        let active_g = ((max_pos.max(0) as usize) + 1)
            .div_ceil(idx_kpool)
            .min(idx_max_g)
            .max(1);
        active_g.next_power_of_two().min(idx_max_g).max(1)
    } else {
        0
    };
    Hy4GgufDecodeGraphKey {
        m,
        use_sparse,
        swa_split_kv,
        dsa_split_kv,
        idx_max_g_bucket,
    }
}

#[inline]
pub fn hy4g_greedy_argmax_row_eligible(gpu_greedy_argmax: bool, params: &SamplingParams) -> bool {
    gpu_greedy_argmax
        && (params.temperature <= 0.0 || params.top_k == 1)
        && !params.has_penalties()
        && !params.has_contrastive_beta()
}

#[inline]
pub fn hy4g_greedy_argmax_batch_eligible(
    gpu_greedy_argmax: bool,
    n_emit: usize,
    row_sampling: &[&SamplingParams],
    row_min_counts: &[usize],
) -> bool {
    if !gpu_greedy_argmax || n_emit == 0 || row_sampling.len() < n_emit {
        return false;
    }
    for i in 0..n_emit {
        let min_c = row_min_counts.get(i).copied().unwrap_or(1);
        if min_c > 1 || !hy4g_greedy_argmax_row_eligible(gpu_greedy_argmax, row_sampling[i]) {
            return false;
        }
    }
    true
}

pub fn hy4g_group_cpu_moe_pairs(pairs: &[(usize, usize, f32)]) -> Vec<(usize, usize, f32)> {
    let mut grouped = pairs.to_vec();
    grouped.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    grouped
}
