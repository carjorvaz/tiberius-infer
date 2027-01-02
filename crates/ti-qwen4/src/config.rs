use std::io;
use std::path::PathBuf;

use ti_format::gguf::{GgmlType, GgufArray, GgufModel, GgufValue};

pub const CUDA_SLAB_BYTES: usize = 2 * 1024 * 1024;
pub const VRAM_HARD_CAP_MIB: usize = 21_432;
pub const DEFAULT_CUDA_CONTEXT_OVERHEAD_MIB: usize = 1024;
pub const DEFAULT_VCACHE_MAX_SWAPS: usize = 24;
pub const DEFAULT_DFLASH2_MAX_K: usize = 7;
pub const MAX_DFLASH2_K: usize = 7;
pub const DEFAULT_DFLASH2_HEADROOM_MIB: usize = 288;
pub const MIN_DFLASH2_HEADROOM_MIB: usize = 64;
pub const MAX_DFLASH2_HEADROOM_MIB: usize = 512;
pub const DEFAULT_DFLASH2_FC_CAP: usize = 4096;
pub const MIN_DFLASH2_FC_CAP: usize = 2048;
pub const MAX_DFLASH2_FC_CAP: usize = 4096;
pub const ZONE_A_HARD_CAP_MIB: usize = 145 * 1024;
pub const DEFAULT_R4_MAX_MIB: usize = 56 * 1024;
pub const DEFAULT_R4_ZONE_A_RESERVE_MIB: usize = 16 * 1024;
pub const DEFAULT_PLE_EOS_TOKEN_ID: u32 = 248_044;
pub const DEFAULT_PLE_IMAGE_TOKEN_ID: u32 = 248_056;
pub const DEFAULT_PLE_MULTIPLIERS: [u64; 3] = [
    23_703_573_157_769,
    20_109_073_645_365,
    8_052_911_324_071,
];

#[inline]
pub const fn align_up(v: usize, align: usize) -> usize {
    if align <= 1 {
        return v;
    }
    let rem = v % align;
    if rem == 0 {
        v
    } else {
        v.saturating_add(align - rem)
    }
}

#[inline]
pub const fn align_2mib(v: usize) -> usize {
    align_up(v, CUDA_SLAB_BYTES)
}

#[inline]
pub const fn clamp_dflash2_headroom_mib(mib: usize) -> usize {
    if mib < MIN_DFLASH2_HEADROOM_MIB {
        MIN_DFLASH2_HEADROOM_MIB
    } else if mib > MAX_DFLASH2_HEADROOM_MIB {
        MAX_DFLASH2_HEADROOM_MIB
    } else {
        mib
    }
}

#[inline]
pub const fn dflash2_graph_headroom_bytes(has_dflash2: bool, headroom_mib: usize) -> usize {
    if has_dflash2 {
        clamp_dflash2_headroom_mib(headroom_mib) * 1024 * 1024
    } else {
        0
    }
}

#[inline]
pub const fn should_alloc_draft_head_1bit(draft_head_1bit: bool, has_dflash2: bool) -> bool {
    draft_head_1bit && has_dflash2
}

#[inline]
pub fn doorbell_allow_pcie_fetch(
    decode_pcie_auto: bool,
    deterministic: bool,
    m: usize,
    r4_active: bool,
    no_pcie_on_r4: bool,
    bus_share: f32,
) -> bool {
    decode_pcie_auto
        && !deterministic
        && m >= 2
        && !(r4_active && (no_pcie_on_r4 || m == 1))
        && bus_share >= 0.05
}

#[inline]
pub fn is_greedy_sampling_params(temperature: f32, top_k: usize) -> bool {
    temperature <= 0.0 || top_k == 1
}

#[inline]
pub fn use_static_draft_policy_for_step(use_static_policy: bool, is_greedy: bool) -> bool {
    use_static_policy || is_greedy
}

#[inline]
pub fn allow_suffix_synergy_for_step(
    use_static_policy: bool,
    is_greedy: bool,
    fixed_alpha: f64,
) -> bool {
    !use_static_policy && !is_greedy && fixed_alpha.is_finite() && fixed_alpha > 0.0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdleSlotRank {
    pub reuse: usize,
    pub needs_restore: bool,
    pub needs_vmm_grow: bool,
    pub is_empty: bool,
    pub lru_tick: u64,
}

#[inline]
pub const fn idle_slot_is_better(cand: IdleSlotRank, best: IdleSlotRank) -> bool {
    if cand.reuse != best.reuse {
        cand.reuse > best.reuse
    } else if cand.reuse > 0 && cand.needs_restore != best.needs_restore {
        !cand.needs_restore
    } else if cand.reuse == 0 && cand.needs_vmm_grow != best.needs_vmm_grow {
        !cand.needs_vmm_grow
    } else if cand.is_empty != best.is_empty {
        cand.is_empty
    } else {
        cand.lru_tick < best.lru_tick
    }
}

#[inline]
pub const fn copy_dst_slot_is_better(
    cand_needs_vmm_grow: bool,
    cand_empty: bool,
    cand_lru: u64,
    best_needs_vmm_grow: bool,
    best_empty: bool,
    best_lru: u64,
) -> bool {
    if cand_needs_vmm_grow != best_needs_vmm_grow {
        !cand_needs_vmm_grow
    } else if cand_empty != best_empty {
        cand_empty
    } else {
        cand_lru < best_lru
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4Variant {
    QfnSplit,
    Qwen4Fused,
    Qwen35Moe,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4Config {
    pub n_layer_all: usize,
    pub nextn_predict_layers: usize,
    pub n_layer: usize,
    pub n_embd: usize,
    pub vocab_size: usize,
    pub context_length: usize,
    pub rms_eps: f32,
    pub full_attention_interval: usize,
    pub is_recr: Vec<bool>,

    pub hc_mult: usize,
    pub hc_low_rank: usize,

    pub ssm_state_size: usize,
    pub ssm_group_count: usize,
    pub ssm_time_step_rank: usize,
    pub ssm_inner_size: usize,
    pub ssm_conv_kernel: usize,

    pub n_head: usize,
    pub n_head_kv: usize,
    pub n_embd_head_k: usize,
    pub n_embd_head_v: usize,
    pub indexer_head_count: usize,
    pub indexer_key_length: usize,
    pub indexer_top_k: usize,
    pub compress_ratios: Vec<u32>,
    pub n_rot: usize,
    pub rope_sections: [u32; 4],
    pub rope_freq_base: f32,

    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,

    pub ple_layers: Vec<usize>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_n_heads: usize,
    pub ple_head_dim: usize,
    pub ple_conv_kernel: usize,
    pub ple_eos_token_id: u32,
    pub ple_image_token_id: u32,
    pub ple_layer_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u32>,
    pub ple_head_vocab_sizes: Vec<u32>,

    pub tokenizer_pre: String,
}

fn req<'a>(m: &'a GgufModel, k: &str) -> io::Result<&'a GgufValue> {
    m.meta(k).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, format!("missing GGUF KV {k}"))
    })
}

fn req_usize(m: &GgufModel, k: &str) -> io::Result<usize> {
    req(m, k)?
        .as_u64()
        .map(|v| v as usize)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("bad int KV {k}")))
}

fn opt_usize(m: &GgufModel, k: &str, default: usize) -> usize {
    m.meta(k).and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(default)
}

fn req_f32(m: &GgufModel, k: &str) -> io::Result<f32> {
    req(m, k)?
        .as_f32()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("bad f32 KV {k}")))
}

fn val_u32_vec(v: &GgufValue) -> Option<Vec<u32>> {
    match v {
        GgufValue::Array(GgufArray::U32(a)) => Some(a.clone()),
        GgufValue::Array(GgufArray::I32(a)) => Some(a.iter().map(|&x| x as u32).collect()),
        GgufValue::Array(GgufArray::U64(a)) => Some(a.iter().map(|&x| x as u32).collect()),
        GgufValue::Array(GgufArray::I64(a)) => Some(a.iter().map(|&x| x as u32).collect()),
        GgufValue::U32(x) => Some(vec![*x]),
        GgufValue::I32(x) => Some(vec![*x as u32]),
        GgufValue::U64(x) => Some(vec![*x as u32]),
        _ => None,
    }
}

fn val_u64_vec(v: &GgufValue) -> Option<Vec<u64>> {
    match v {
        GgufValue::Array(GgufArray::U64(a)) => Some(a.clone()),
        GgufValue::Array(GgufArray::I64(a)) => Some(a.iter().map(|&x| x as u64).collect()),
        GgufValue::Array(GgufArray::U32(a)) => Some(a.iter().map(|&x| x as u64).collect()),
        GgufValue::Array(GgufArray::I32(a)) => Some(a.iter().map(|&x| x as u64).collect()),
        _ => None,
    }
}

fn val_bool_vec(v: &GgufValue) -> Option<Vec<bool>> {
    match v {
        GgufValue::Array(GgufArray::Bool(a)) => Some(a.clone()),
        GgufValue::Array(GgufArray::U8(a)) => Some(a.iter().map(|&x| x != 0).collect()),
        GgufValue::Array(GgufArray::U32(a)) => Some(a.iter().map(|&x| x != 0).collect()),
        GgufValue::Array(GgufArray::I32(a)) => Some(a.iter().map(|&x| x != 0).collect()),
        _ => None,
    }
}

fn read_first_usize(m: &GgufModel, k: &str) -> io::Result<usize> {
    let v = req(m, k)?;
    if let Some(x) = v.as_u64() {
        return Ok(x as usize);
    }
    if let Some(arr) = val_u32_vec(v) {
        if let Some(&first) = arr.first() {
            return Ok(first as usize);
        }
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        format!("bad int-or-array KV {k}"),
    ))
}

impl Qwen4Config {
    pub fn from_gguf(m: &GgufModel) -> io::Result<Self> {
        let arch = req(m, "general.architecture")?
            .as_str()
            .unwrap_or_default();
        if arch != "qwen4exp" && arch != "qwen35moe" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("expected general.architecture=qwen4exp or qwen35moe, got {arch}"),
            ));
        }
        let pfx = arch;
        let is_q35 = arch == "qwen35moe";

        let n_layer_all = req_usize(m, &format!("{pfx}.block_count"))?;
        let nextn_predict_layers = opt_usize(m, &format!("{pfx}.nextn_predict_layers"), 0);
        if n_layer_all == 0 || nextn_predict_layers >= n_layer_all {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid block_count={n_layer_all} nextn={nextn_predict_layers}"),
            ));
        }
        let n_layer = n_layer_all - nextn_predict_layers;
        let n_embd = req_usize(m, &format!("{pfx}.embedding_length"))?;
        let context_length = req_usize(m, &format!("{pfx}.context_length"))?;
        let rms_eps = req_f32(m, &format!("{pfx}.attention.layer_norm_rms_epsilon"))?;

        let vocab_size = if let Some(info) = m.tensor_info("token_embd.weight") {
            if info.dims.len() >= 2 {
                info.dims[1] as usize
            } else {
                0
            }
        } else {
            m.meta("tokenizer.ggml.tokens")
                .and_then(|v| v.as_str_slice())
                .map(|s| s.len())
                .unwrap_or(0)
        };
        if vocab_size == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "could not determine vocab_size from token_embd.weight or tokenizer.ggml.tokens",
            ));
        }

        let full_attention_interval = opt_usize(m, &format!("{pfx}.full_attention_interval"), 4);
        if full_attention_interval == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{pfx}.full_attention_interval must be > 0"),
            ));
        }

        let is_recr = if let Some(v) = m
            .meta(&format!("{pfx}.attention.recurrent_layers"))
            .and_then(val_bool_vec)
        {
            if v.len() < n_layer_all {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("recurrent_layers len {} < n_layer_all {n_layer_all}", v.len()),
                ));
            }
            v[..n_layer_all].to_vec()
        } else {
            (0..n_layer_all)
                .map(|il| il < n_layer && ((il + 1) % full_attention_interval != 0))
                .collect()
        };

        let (hc_mult, hc_low_rank) = if is_q35 {
            (1usize, 0usize)
        } else {
            let mult = req_usize(m, &format!("{pfx}.hyper_connection.count"))?;
            let lr = req_usize(m, &format!("{pfx}.hyper_connection.low_rank"))?;
            if mult <= 1 || lr == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid hc_mult={mult} hc_low_rank={lr}"),
                ));
            }
            (mult, lr)
        };

        let ssm_state_size = req_usize(m, &format!("{pfx}.ssm.state_size"))?;
        let ssm_group_count = req_usize(m, &format!("{pfx}.ssm.group_count"))?;
        let ssm_time_step_rank = req_usize(m, &format!("{pfx}.ssm.time_step_rank"))?;
        let ssm_inner_size = req_usize(m, &format!("{pfx}.ssm.inner_size"))?;
        let ssm_conv_kernel = req_usize(m, &format!("{pfx}.ssm.conv_kernel"))?;
        if ssm_state_size == 0
            || ssm_group_count == 0
            || ssm_time_step_rank == 0
            || ssm_inner_size == 0
            || ssm_conv_kernel == 0
            || ssm_time_step_rank % ssm_group_count != 0
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "invalid ssm params: state={ssm_state_size} group={ssm_group_count} dt={ssm_time_step_rank} inner={ssm_inner_size} conv={ssm_conv_kernel}"
                ),
            ));
        }

        let n_head = req_usize(m, &format!("{pfx}.attention.head_count"))?;
        let n_head_kv = req_usize(m, &format!("{pfx}.attention.head_count_kv"))?;
        let n_embd_head_k = req_usize(m, &format!("{pfx}.attention.key_length"))?;
        let n_embd_head_v = opt_usize(m, &format!("{pfx}.attention.value_length"), n_embd_head_k);
        if n_head == 0 || n_head_kv == 0 || n_head % n_head_kv != 0 || n_embd_head_k != n_embd_head_v {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "invalid QSA heads: n_head={n_head} n_head_kv={n_head_kv} dk={n_embd_head_k} dv={n_embd_head_v}"
                ),
            ));
        }

        let (indexer_head_count, indexer_key_length, indexer_top_k, compress_ratios) = if is_q35 {
            (0usize, 0usize, 0usize, vec![0u32; n_layer_all])
        } else {
            let ihc = req_usize(m, &format!("{pfx}.attention.indexer.head_count"))?;
            let ikl = req_usize(m, &format!("{pfx}.attention.indexer.key_length"))?;
            let itk = req_usize(m, &format!("{pfx}.attention.indexer.top_k"))?;
            if ihc == 0 || ikl == 0 || itk == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "indexer head_count/key_length/top_k must be > 0",
                ));
            }
            let cr = if let Some(v) = m
                .meta(&format!("{pfx}.attention.compress_ratios"))
                .and_then(val_u32_vec)
            {
                if v.len() == 1 {
                    is_recr.iter().map(|&r| if r { 0 } else { v[0] }).collect()
                } else if v.len() >= n_layer_all {
                    v[..n_layer_all].to_vec()
                } else {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("compress_ratios len {} < n_layer_all {n_layer_all}", v.len()),
                    ));
                }
            } else {
                is_recr.iter().map(|&r| if r { 0 } else { 4 }).collect()
            };
            (ihc, ikl, itk, cr)
        };

        let n_rot = req_usize(m, &format!("{pfx}.rope.dimension_count"))?;
        let rope_freq_base = req_f32(m, &format!("{pfx}.rope.freq_base"))?;
        let mut rope_sections = [11u32, 11, 10, 0];
        if let Some(secs) = m
            .meta(&format!("{pfx}.rope.dimension_sections"))
            .and_then(val_u32_vec)
        {
            if secs.len() >= 4 {
                rope_sections = [secs[0], secs[1], secs[2], secs[3]];
            } else if secs.len() == 3 {
                rope_sections = [secs[0], secs[1], secs[2], 0];
            }
        }

        let n_expert = req_usize(m, &format!("{pfx}.expert_count"))?;
        let n_expert_used = req_usize(m, &format!("{pfx}.expert_used_count"))?;
        let n_ff_exp = read_first_usize(m, &format!("{pfx}.expert_feed_forward_length"))?;
        let n_ff_shexp = opt_usize(
            m,
            &format!("{pfx}.expert_shared_feed_forward_length"),
            n_ff_exp,
        );
        if n_embd == 0
            || n_expert == 0
            || n_expert_used == 0
            || n_expert_used > n_expert
            || n_ff_exp == 0
            || n_ff_shexp == 0
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "invalid MoE dims: n_embd={n_embd} n_expert={n_expert} used={n_expert_used} ff={n_ff_exp} shexp={n_ff_shexp}"
                ),
            ));
        }

        let ple_layers: Vec<usize> = if is_q35 {
            Vec::new()
        } else {
            m.meta(&format!("{pfx}.ple.layers"))
                .and_then(val_u32_vec)
                .unwrap_or_default()
                .into_iter()
                .map(|x| x as usize)
                .collect()
        };

        let (
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_n_heads,
            ple_head_dim,
            ple_conv_kernel,
            ple_eos_token_id,
            ple_image_token_id,
            ple_layer_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
        ) = if !ple_layers.is_empty() {
            for &il in &ple_layers {
                if il >= n_layer_all || !is_recr[il] {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("PLE layer {il} must be a valid recurrent GDN layer"),
                    ));
                }
            }
            let ng = req_usize(m, &format!("{pfx}.ple.ngram_size"))?;
            let hpn = req_usize(m, &format!("{pfx}.ple.heads_per_ngram"))?;
            let ck = req_usize(m, &format!("{pfx}.ple.conv_kernel"))?;
            let hdim = req_usize(m, &format!("{pfx}.embedding_length_per_layer_input"))?;
            let eos = req_usize(m, &format!("{pfx}.ple.eos_token_id"))? as u32;
            let img = opt_usize(m, &format!("{pfx}.ple.image_token_id"), eos as usize) as u32;
            if ng < 2 || hpn == 0 || ck == 0 || hdim == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid PLE params: ngram={ng} hpn={hpn} ck={ck} hdim={hdim}"),
                ));
            }
            let nh = (ng - 1) * hpn;
            let mults = req(m, &format!("{pfx}.ple.layer_multipliers"))
                .and_then(|v| {
                    val_u64_vec(v).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "bad ple.layer_multipliers")
                    })
                })?;
            let offs = req(m, &format!("{pfx}.ple.head_offsets")).and_then(|v| {
                val_u32_vec(v)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "bad ple.head_offsets"))
            })?;
            let vocs = req(m, &format!("{pfx}.ple.head_vocab_sizes")).and_then(|v| {
                val_u32_vec(v).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "bad ple.head_vocab_sizes")
                })
            })?;
            if mults.len() < ng || offs.len() < nh || vocs.len() < nh {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "PLE metadata lengths too small: mults={} offs={} vocs={} expected ng={ng} nh={nh}",
                        mults.len(),
                        offs.len(),
                        vocs.len()
                    ),
                ));
            }
            (
                ng,
                hpn,
                nh,
                hdim,
                ck,
                eos,
                img,
                mults[..ng].to_vec(),
                offs[..nh].to_vec(),
                vocs[..nh].to_vec(),
            )
        } else {
            (
                0,
                0,
                0,
                0,
                0,
                DEFAULT_PLE_EOS_TOKEN_ID,
                DEFAULT_PLE_IMAGE_TOKEN_ID,
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        };

        let tokenizer_pre = m
            .meta("tokenizer.ggml.pre")
            .and_then(|v| v.as_str())
            .unwrap_or("qwen35")
            .to_string();

        Ok(Self {
            n_layer_all,
            nextn_predict_layers,
            n_layer,
            n_embd,
            vocab_size,
            context_length,
            rms_eps,
            full_attention_interval,
            is_recr,
            hc_mult,
            hc_low_rank,
            ssm_state_size,
            ssm_group_count,
            ssm_time_step_rank,
            ssm_inner_size,
            ssm_conv_kernel,
            n_head,
            n_head_kv,
            n_embd_head_k,
            n_embd_head_v,
            indexer_head_count,
            indexer_key_length,
            indexer_top_k,
            compress_ratios,
            n_rot,
            rope_sections,
            rope_freq_base,
            n_expert,
            n_expert_used,
            n_ff_exp,
            n_ff_shexp,
            ple_layers,
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_n_heads,
            ple_head_dim,
            ple_conv_kernel,
            ple_eos_token_id,
            ple_image_token_id,
            ple_layer_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
            tokenizer_pre,
        })
    }

    #[inline]
    pub fn is_qwen35moe(&self) -> bool {
        self.hc_mult == 1 && self.hc_low_rank == 0
    }

    #[inline]
    pub fn has_hc(&self) -> bool {
        self.hc_mult > 1
    }

    #[inline]
    pub fn has_indexer(&self) -> bool {
        self.indexer_head_count > 0 && self.indexer_key_length > 0 && self.indexer_top_k > 0
    }

    #[inline]
    pub fn gdn_gate_silu(&self) -> bool {
        self.is_qwen35moe()
    }

    #[inline]
    pub fn arch_name(&self) -> &'static str {
        if self.is_qwen35moe() {
            "qwen35moe"
        } else {
            "qwen4exp"
        }
    }

    #[inline]
    pub fn hc_dim(&self) -> usize {
        self.hc_mult * self.n_embd
    }

    #[inline]
    pub fn gdn_key_dim(&self) -> usize {
        self.ssm_state_size * self.ssm_group_count
    }

    #[inline]
    pub fn gdn_val_dim(&self) -> usize {
        self.ssm_state_size * self.ssm_time_step_rank
    }

    #[inline]
    pub fn gdn_conv_ch(&self) -> usize {
        2 * self.gdn_key_dim() + self.gdn_val_dim()
    }

    #[inline]
    pub fn is_qsa(&self, layer: usize) -> bool {
        layer < self.n_layer_all && !self.is_recr[layer]
    }

    #[inline]
    pub fn is_gdn(&self, layer: usize) -> bool {
        layer < self.n_layer_all && self.is_recr[layer]
    }

    #[inline]
    pub fn is_ple(&self, layer: usize) -> bool {
        self.ple_layers.contains(&layer)
    }

    #[inline]
    pub fn has_mtp(&self) -> bool {
        self.nextn_predict_layers > 0
    }

    #[inline]
    pub fn mtp_layer(&self) -> Option<usize> {
        if self.nextn_predict_layers > 0 {
            Some(self.n_layer)
        } else {
            None
        }
    }

    #[inline]
    pub fn n_gdn_trunk(&self) -> usize {
        self.is_recr[..self.n_layer].iter().filter(|&&r| r).count()
    }

    #[inline]
    pub fn n_qsa_trunk(&self) -> usize {
        self.is_recr[..self.n_layer].iter().filter(|&&r| !r).count()
    }

    #[inline]
    pub fn n_qsa_total(&self) -> usize {
        self.is_recr.iter().filter(|&&r| !r).count()
    }

    #[inline]
    pub fn qsa_slot_index(&self, layer: usize) -> Option<usize> {
        if !self.is_qsa(layer) {
            return None;
        }
        Some(self.is_recr[..layer].iter().filter(|&&r| !r).count())
    }

    #[inline]
    pub fn gdn_slot_index(&self, layer: usize) -> Option<usize> {
        if !self.is_gdn(layer) {
            return None;
        }
        Some(self.is_recr[..layer].iter().filter(|&&r| r).count())
    }

    #[inline]
    pub fn ple_conv_history_len(&self) -> usize {
        if self.ple_conv_kernel > 1 && self.ple_ngram_size > 0 {
            (self.ple_conv_kernel - 1) * self.ple_ngram_size
        } else {
            0
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4TensorSpec {
    pub name: String,
    pub ty: GgmlType,
    pub nbytes: usize,
    pub dims: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HcDownInjectLayout {
    Split {
        down: Qwen4TensorSpec,
        inject: Qwen4TensorSpec,
    },
    Fused {
        down_inject: Qwen4TensorSpec,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GdnQkvGateLayout {
    Split {
        qkv: Qwen4TensorSpec,
        gate: Qwen4TensorSpec,
    },
    Fused {
        qkv_gate: Qwen4TensorSpec,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GdnBetaAlphaLayout {
    Split {
        beta: Qwen4TensorSpec,
        alpha: Qwen4TensorSpec,
    },
    Fused {
        beta_alpha: Qwen4TensorSpec,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4GdnLayerTensors {
    pub qkv_gate: GdnQkvGateLayout,
    pub beta_alpha: GdnBetaAlphaLayout,
    pub ssm_conv1d: Qwen4TensorSpec,
    pub ssm_dt_bias: Qwen4TensorSpec,
    pub ssm_a: Qwen4TensorSpec,
    pub ssm_norm: Qwen4TensorSpec,
    pub ssm_out: Qwen4TensorSpec,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4QsaIndexerTensors {
    pub idx_q_proj: Qwen4TensorSpec,
    pub idx_k_proj: Qwen4TensorSpec,
    pub idx_q_norm: Qwen4TensorSpec,
    pub idx_k_norm: Qwen4TensorSpec,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4QsaLayerTensors {
    pub attn_q: Qwen4TensorSpec,
    pub attn_k: Qwen4TensorSpec,
    pub attn_v: Qwen4TensorSpec,
    pub attn_output: Qwen4TensorSpec,
    pub attn_q_norm: Qwen4TensorSpec,
    pub attn_k_norm: Qwen4TensorSpec,
    pub indexer: Option<Qwen4QsaIndexerTensors>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Qwen4MixerTensors {
    Gdn(Qwen4GdnLayerTensors),
    Qsa(Qwen4QsaLayerTensors),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4PleLayerTensors {
    pub ple_key: Qwen4TensorSpec,
    pub ple_value: Qwen4TensorSpec,
    pub ple_norm_key: Qwen4TensorSpec,
    pub ple_norm_query: Qwen4TensorSpec,
    pub ple_norm_conv: Qwen4TensorSpec,
    pub ple_conv1d: Qwen4TensorSpec,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayerResTensors {
    Hc {
        hc_attn_norm: Qwen4TensorSpec,
        hc_attn_down_inject: HcDownInjectLayout,
        hc_attn_up: Qwen4TensorSpec,
        hc_ffn_norm: Qwen4TensorSpec,
        hc_ffn_down_inject: HcDownInjectLayout,
        hc_ffn_up: Qwen4TensorSpec,
    },
    Standard {
        attn_norm: Qwen4TensorSpec,
        post_attention_norm: Qwen4TensorSpec,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4LayerTensors {
    pub layer: usize,
    pub res: LayerResTensors,
    pub mixer: Qwen4MixerTensors,
    pub ple: Option<Qwen4PleLayerTensors>,
    pub ffn_gate_inp: Qwen4TensorSpec,
    pub ffn_gate_exps: Qwen4TensorSpec,
    pub ffn_up_exps: Qwen4TensorSpec,
    pub ffn_down_exps: Qwen4TensorSpec,
    pub same_gu: bool,
    pub ffn_gate_inp_shexp: Qwen4TensorSpec,
    pub ffn_gate_shexp: Qwen4TensorSpec,
    pub ffn_up_shexp: Qwen4TensorSpec,
    pub ffn_down_shexp: Qwen4TensorSpec,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MtpHeadNormTensors {
    Hc {
        hc_head_norm: Qwen4TensorSpec,
        hc_head_down: Qwen4TensorSpec,
        hc_head_up: Qwen4TensorSpec,
    },
    Standard {
        shared_head_norm: Qwen4TensorSpec,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4MtpTensors {
    pub layer: usize,
    pub enorm: Qwen4TensorSpec,
    pub hnorm: Qwen4TensorSpec,
    pub eh_proj: Qwen4TensorSpec,
    pub head_norm: MtpHeadNormTensors,
    pub block: Qwen4LayerTensors,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OutputNormTensors {
    Hc {
        output_hc_norm: Qwen4TensorSpec,
        output_hc_down: Qwen4TensorSpec,
        output_hc_up: Qwen4TensorSpec,
    },
    Standard {
        output_norm: Qwen4TensorSpec,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4TensorMap {
    pub variant: Qwen4Variant,
    pub hc_fused: bool,
    pub gdn_qkv_gate_fused: bool,
    pub gdn_beta_alpha_fused: bool,
    pub token_embd: Qwen4TensorSpec,
    pub output_norm: OutputNormTensors,
    pub output: Qwen4TensorSpec,
    pub ple_table: Option<Qwen4TensorSpec>,
    pub layers: Vec<Qwen4LayerTensors>,
    pub mtp: Option<Qwen4MtpTensors>,
    pub total_dense_bytes: usize,
    pub total_routed_bytes: usize,
    pub ple_table_bytes: usize,
}

fn spec_req(m: &GgufModel, name: &str) -> io::Result<Qwen4TensorSpec> {
    let info = m.tensor_info(name).ok_or_else(|| {
        io::Error::new(io::ErrorKind::NotFound, format!("missing GGUF tensor {name}"))
    })?;
    Ok(Qwen4TensorSpec {
        name: name.to_string(),
        ty: info.ggml_type,
        nbytes: info.nbytes,
        dims: info.dims.clone(),
    })
}

fn spec_opt(m: &GgufModel, name: &str) -> Option<Qwen4TensorSpec> {
    let info = m.tensor_info(name)?;
    Some(Qwen4TensorSpec {
        name: name.to_string(),
        ty: info.ggml_type,
        nbytes: info.nbytes,
        dims: info.dims.clone(),
    })
}

fn spec_req_any(m: &GgufModel, primary: &str, fallback: &str) -> io::Result<Qwen4TensorSpec> {
    if let Some(spec) = spec_opt(m, primary) {
        return Ok(spec);
    }
    spec_req(m, fallback)
}

fn load_hc_down_inject(m: &GgufModel, il: usize, kind: &str) -> io::Result<(HcDownInjectLayout, bool)> {
    let fused_name = format!("blk.{il}.hc_{kind}_down_inject.weight");
    if let Some(fused) = spec_opt(m, &fused_name) {
        return Ok((HcDownInjectLayout::Fused { down_inject: fused }, true));
    }
    let down = spec_req(m, &format!("blk.{il}.hc_{kind}_down.weight"))?;
    let inject = spec_req(m, &format!("blk.{il}.hc_{kind}_inject.weight"))?;
    Ok((HcDownInjectLayout::Split { down, inject }, false))
}

fn load_layer_tensors(
    m: &GgufModel,
    cfg: &Qwen4Config,
    il: usize,
    any_hc_fused: &mut bool,
    any_qkv_fused: &mut bool,
    any_ba_fused: &mut bool,
) -> io::Result<Qwen4LayerTensors> {
    let res = if cfg.has_hc() {
        let hc_attn_norm = spec_req(m, &format!("blk.{il}.hc_attn_norm.weight"))?;
        let (hc_attn_down_inject, f1) = load_hc_down_inject(m, il, "attn")?;
        let hc_attn_up = spec_req(m, &format!("blk.{il}.hc_attn_up.weight"))?;
        let hc_ffn_norm = spec_req(m, &format!("blk.{il}.hc_ffn_norm.weight"))?;
        let (hc_ffn_down_inject, f2) = load_hc_down_inject(m, il, "ffn")?;
        let hc_ffn_up = spec_req(m, &format!("blk.{il}.hc_ffn_up.weight"))?;
        *any_hc_fused |= f1 || f2;
        LayerResTensors::Hc {
            hc_attn_norm,
            hc_attn_down_inject,
            hc_attn_up,
            hc_ffn_norm,
            hc_ffn_down_inject,
            hc_ffn_up,
        }
    } else {
        let attn_norm = spec_req(m, &format!("blk.{il}.attn_norm.weight"))?;
        let post_attention_norm = spec_req(m, &format!("blk.{il}.post_attention_norm.weight"))?;
        LayerResTensors::Standard {
            attn_norm,
            post_attention_norm,
        }
    };

    let mixer = if cfg.is_gdn(il) {
        let qkv_gate = if let Some(fused) = spec_opt(m, &format!("blk.{il}.attn_qkv_gate.weight")) {
            *any_qkv_fused = true;
            GdnQkvGateLayout::Fused { qkv_gate: fused }
        } else {
            GdnQkvGateLayout::Split {
                qkv: spec_req(m, &format!("blk.{il}.attn_qkv.weight"))?,
                gate: spec_req(m, &format!("blk.{il}.attn_gate.weight"))?,
            }
        };
        let beta_alpha = if let Some(fused) = spec_opt(m, &format!("blk.{il}.ssm_beta_alpha.weight")) {
            *any_ba_fused = true;
            GdnBetaAlphaLayout::Fused { beta_alpha: fused }
        } else {
            GdnBetaAlphaLayout::Split {
                beta: spec_req(m, &format!("blk.{il}.ssm_beta.weight"))?,
                alpha: spec_req(m, &format!("blk.{il}.ssm_alpha.weight"))?,
            }
        };
        Qwen4MixerTensors::Gdn(Qwen4GdnLayerTensors {
            qkv_gate,
            beta_alpha,
            ssm_conv1d: spec_req(m, &format!("blk.{il}.ssm_conv1d.weight"))?,
            ssm_dt_bias: spec_req(m, &format!("blk.{il}.ssm_dt.bias"))?,
            ssm_a: spec_req(m, &format!("blk.{il}.ssm_a"))?,
            ssm_norm: spec_req(m, &format!("blk.{il}.ssm_norm.weight"))?,
            ssm_out: spec_req(m, &format!("blk.{il}.ssm_out.weight"))?,
        })
    } else {
        let indexer = if cfg.has_indexer() {
            Some(Qwen4QsaIndexerTensors {
                idx_q_proj: spec_req(m, &format!("blk.{il}.indexer.q_proj.weight"))?,
                idx_k_proj: spec_req(m, &format!("blk.{il}.indexer.k_proj.weight"))?,
                idx_q_norm: spec_req(m, &format!("blk.{il}.indexer.q_norm.weight"))?,
                idx_k_norm: spec_req(m, &format!("blk.{il}.indexer.k_norm.weight"))?,
            })
        } else {
            None
        };
        Qwen4MixerTensors::Qsa(Qwen4QsaLayerTensors {
            attn_q: spec_req(m, &format!("blk.{il}.attn_q.weight"))?,
            attn_k: spec_req(m, &format!("blk.{il}.attn_k.weight"))?,
            attn_v: spec_req(m, &format!("blk.{il}.attn_v.weight"))?,
            attn_output: spec_req(m, &format!("blk.{il}.attn_output.weight"))?,
            attn_q_norm: spec_req(m, &format!("blk.{il}.attn_q_norm.weight"))?,
            attn_k_norm: spec_req(m, &format!("blk.{il}.attn_k_norm.weight"))?,
            indexer,
        })
    };

    let ple = if cfg.is_ple(il) {
        Some(Qwen4PleLayerTensors {
            ple_key: spec_req(m, &format!("blk.{il}.ple_key.weight"))?,
            ple_value: spec_req(m, &format!("blk.{il}.ple_value.weight"))?,
            ple_norm_key: spec_req(m, &format!("blk.{il}.ple_norm_key.weight"))?,
            ple_norm_query: spec_req(m, &format!("blk.{il}.ple_norm_query.weight"))?,
            ple_norm_conv: spec_req(m, &format!("blk.{il}.ple_norm_conv.weight"))?,
            ple_conv1d: spec_req(m, &format!("blk.{il}.ple_conv1d.weight"))?,
        })
    } else {
        None
    };

    let ffn_gate_inp = spec_req(m, &format!("blk.{il}.ffn_gate_inp.weight"))?;
    let ffn_gate_exps = spec_req(m, &format!("blk.{il}.ffn_gate_exps.weight"))?;
    let ffn_up_exps = spec_req(m, &format!("blk.{il}.ffn_up_exps.weight"))?;
    let ffn_down_exps = spec_req(m, &format!("blk.{il}.ffn_down_exps.weight"))?;
    let same_gu = ffn_gate_exps.ty == ffn_up_exps.ty;

    let ffn_gate_inp_shexp = spec_req(m, &format!("blk.{il}.ffn_gate_inp_shexp.weight"))?;
    let d_u64 = cfg.n_embd as u64;
    let shexp_shape_ok = (ffn_gate_inp_shexp.dims.len() == 1 && ffn_gate_inp_shexp.dims[0] == d_u64)
        || (ffn_gate_inp_shexp.dims.len() == 2
            && ffn_gate_inp_shexp.dims[0] == d_u64
            && ffn_gate_inp_shexp.dims[1] == 1);
    if !shexp_shape_ok {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "bad {} dims {:?}, expected [{d_u64}] or [{d_u64}, 1]",
                ffn_gate_inp_shexp.name, ffn_gate_inp_shexp.dims
            ),
        ));
    }
    let ffn_gate_shexp = spec_req(m, &format!("blk.{il}.ffn_gate_shexp.weight"))?;
    let ffn_up_shexp = spec_req(m, &format!("blk.{il}.ffn_up_shexp.weight"))?;
    let ffn_down_shexp = spec_req(m, &format!("blk.{il}.ffn_down_shexp.weight"))?;

    Ok(Qwen4LayerTensors {
        layer: il,
        res,
        mixer,
        ple,
        ffn_gate_inp,
        ffn_gate_exps,
        ffn_up_exps,
        ffn_down_exps,
        same_gu,
        ffn_gate_inp_shexp,
        ffn_gate_shexp,
        ffn_up_shexp,
        ffn_down_shexp,
    })
}

fn hc_bytes(h: &HcDownInjectLayout) -> usize {
    match h {
        HcDownInjectLayout::Split { down, inject } => down.nbytes + inject.nbytes,
        HcDownInjectLayout::Fused { down_inject } => down_inject.nbytes,
    }
}

fn layer_dense_and_routed_bytes(l: &Qwen4LayerTensors) -> (usize, usize) {
    let mut dense = match &l.res {
        LayerResTensors::Hc {
            hc_attn_norm,
            hc_attn_down_inject,
            hc_attn_up,
            hc_ffn_norm,
            hc_ffn_down_inject,
            hc_ffn_up,
        } => {
            hc_attn_norm.nbytes
                + hc_bytes(hc_attn_down_inject)
                + hc_attn_up.nbytes
                + hc_ffn_norm.nbytes
                + hc_bytes(hc_ffn_down_inject)
                + hc_ffn_up.nbytes
        }
        LayerResTensors::Standard {
            attn_norm,
            post_attention_norm,
        } => attn_norm.nbytes + post_attention_norm.nbytes,
    } + l.ffn_gate_inp.nbytes
        + l.ffn_gate_inp_shexp.nbytes
        + l.ffn_gate_shexp.nbytes
        + l.ffn_up_shexp.nbytes
        + l.ffn_down_shexp.nbytes;
    dense += match &l.mixer {
        Qwen4MixerTensors::Gdn(g) => {
            let qg = match &g.qkv_gate {
                GdnQkvGateLayout::Split { qkv, gate } => qkv.nbytes + gate.nbytes,
                GdnQkvGateLayout::Fused { qkv_gate } => qkv_gate.nbytes,
            };
            let ba = match &g.beta_alpha {
                GdnBetaAlphaLayout::Split { beta, alpha } => beta.nbytes + alpha.nbytes,
                GdnBetaAlphaLayout::Fused { beta_alpha } => beta_alpha.nbytes,
            };
            qg + ba
                + g.ssm_conv1d.nbytes
                + g.ssm_dt_bias.nbytes
                + g.ssm_a.nbytes
                + g.ssm_norm.nbytes
                + g.ssm_out.nbytes
        }
        Qwen4MixerTensors::Qsa(q) => {
            let idx_b = q.indexer.as_ref().map_or(0, |idx| {
                idx.idx_q_proj.nbytes
                    + idx.idx_k_proj.nbytes
                    + idx.idx_q_norm.nbytes
                    + idx.idx_k_norm.nbytes
            });
            q.attn_q.nbytes
                + q.attn_k.nbytes
                + q.attn_v.nbytes
                + q.attn_output.nbytes
                + q.attn_q_norm.nbytes
                + q.attn_k_norm.nbytes
                + idx_b
        }
    };
    if let Some(p) = &l.ple {
        dense += p.ple_key.nbytes
            + p.ple_value.nbytes
            + p.ple_norm_key.nbytes
            + p.ple_norm_query.nbytes
            + p.ple_norm_conv.nbytes
            + p.ple_conv1d.nbytes;
    }
    let routed = l.ffn_gate_exps.nbytes + l.ffn_up_exps.nbytes + l.ffn_down_exps.nbytes;
    (dense, routed)
}

impl Qwen4TensorMap {
    pub fn from_gguf(m: &GgufModel, cfg: &Qwen4Config) -> io::Result<Self> {
        let token_embd = spec_req(m, "token_embd.weight")?;
        let (output_norm, output_norm_bytes) = if cfg.has_hc() {
            let output_hc_norm = spec_req(m, "output_hc_norm.weight")?;
            let output_hc_down = spec_req(m, "output_hc_down.weight")?;
            let output_hc_up = spec_req(m, "output_hc_up.weight")?;
            let bytes = output_hc_norm.nbytes + output_hc_down.nbytes + output_hc_up.nbytes;
            (
                OutputNormTensors::Hc {
                    output_hc_norm,
                    output_hc_down,
                    output_hc_up,
                },
                bytes,
            )
        } else {
            let norm = spec_req(m, "output_norm.weight")?;
            let bytes = norm.nbytes;
            (OutputNormTensors::Standard { output_norm: norm }, bytes)
        };
        let output = spec_opt(m, "output.weight").unwrap_or_else(|| token_embd.clone());
        let ple_table = if !cfg.ple_layers.is_empty() {
            Some(spec_req(m, "per_layer_token_embd.weight")?)
        } else {
            None
        };

        let mut hc_fused = false;
        let mut gdn_qkv_gate_fused = false;
        let mut gdn_beta_alpha_fused = false;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        let mut total_dense_bytes = token_embd.nbytes
            + output_norm_bytes
            + if output.name != token_embd.name {
                output.nbytes
            } else {
                0
            };
        let mut total_routed_bytes = 0usize;

        for il in 0..cfg.n_layer {
            let l = load_layer_tensors(
                m,
                cfg,
                il,
                &mut hc_fused,
                &mut gdn_qkv_gate_fused,
                &mut gdn_beta_alpha_fused,
            )?;
            let (d_b, r_b) = layer_dense_and_routed_bytes(&l);
            total_dense_bytes += d_b;
            total_routed_bytes += r_b;
            layers.push(l);
        }

        let mtp = if let Some(mtp_il) = cfg.mtp_layer() {
            let enorm = spec_req_any(m, &format!("blk.{mtp_il}.nextn.enorm.weight"), "nextn.enorm.weight")?;
            let hnorm = spec_req_any(m, &format!("blk.{mtp_il}.nextn.hnorm.weight"), "nextn.hnorm.weight")?;
            let eh_proj = spec_req_any(m, &format!("blk.{mtp_il}.nextn.eh_proj.weight"), "nextn.eh_proj.weight")?;
            let (head_norm, head_norm_bytes) = if cfg.has_hc() {
                let hc_head_norm = spec_req_any(
                    m,
                    &format!("blk.{mtp_il}.nextn.hc_head_norm.weight"),
                    "nextn.hc_head_norm.weight",
                )?;
                let hc_head_down = spec_req_any(
                    m,
                    &format!("blk.{mtp_il}.nextn.hc_head_down.weight"),
                    "nextn.hc_head_down.weight",
                )?;
                let hc_head_up = spec_req_any(
                    m,
                    &format!("blk.{mtp_il}.nextn.hc_head_up.weight"),
                    "nextn.hc_head_up.weight",
                )?;
                let b = hc_head_norm.nbytes + hc_head_down.nbytes + hc_head_up.nbytes;
                (
                    MtpHeadNormTensors::Hc {
                        hc_head_norm,
                        hc_head_down,
                        hc_head_up,
                    },
                    b,
                )
            } else {
                let shared_head_norm = spec_opt(m, &format!("blk.{mtp_il}.nextn.shared_head_norm.weight"))
                    .or_else(|| spec_opt(m, "nextn.shared_head_norm.weight"))
                    .map(Ok)
                    .unwrap_or_else(|| spec_req(m, "output_norm.weight"))?;
                let b = shared_head_norm.nbytes;
                (MtpHeadNormTensors::Standard { shared_head_norm }, b)
            };
            let block = load_layer_tensors(
                m,
                cfg,
                mtp_il,
                &mut hc_fused,
                &mut gdn_qkv_gate_fused,
                &mut gdn_beta_alpha_fused,
            )?;
            let (d_b, r_b) = layer_dense_and_routed_bytes(&block);
            total_dense_bytes += enorm.nbytes + hnorm.nbytes + eh_proj.nbytes + head_norm_bytes + d_b;
            total_routed_bytes += r_b;
            Some(Qwen4MtpTensors {
                layer: mtp_il,
                enorm,
                hnorm,
                eh_proj,
                head_norm,
                block,
            })
        } else {
            None
        };

        let ple_table_bytes = ple_table.as_ref().map(|t| t.nbytes).unwrap_or(0);
        let variant = if cfg.is_qwen35moe() {
            Qwen4Variant::Qwen35Moe
        } else if hc_fused || gdn_qkv_gate_fused || gdn_beta_alpha_fused || mtp.is_some() {
            Qwen4Variant::Qwen4Fused
        } else {
            Qwen4Variant::QfnSplit
        };

        Ok(Self {
            variant,
            hc_fused,
            gdn_qkv_gate_fused,
            gdn_beta_alpha_fused,
            token_embd,
            output_norm,
            output,
            ple_table,
            layers,
            mtp,
            total_dense_bytes,
            total_routed_bytes,
            ple_table_bytes,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumaNode0Policy {
    Off,
    Preferred,
    Bind,
}

impl NumaNode0Policy {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "false" | "off" => Some(Self::Off),
            "preferred" | "prefer" => Some(Self::Preferred),
            "1" | "true" | "on" | "bind" => Some(Self::Bind),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Preferred => "preferred",
            Self::Bind => "bind",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackingStoragePolicy {
    Auto,
    Dax,
    PageCache,
}

impl BackingStoragePolicy {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "dax" | "fsdax" | "optane" => Some(Self::Dax),
            "page_cache" | "pagecache" | "zfs" | "data" => Some(Self::PageCache),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Dax => "dax",
            Self::PageCache => "page_cache",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4KvQuant {
    Int8,
    Q8_0,
    F16,
}

impl Qwen4KvQuant {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "int8" | "q8" => Some(Self::Int8),
            "q8_0" => Some(Self::Q8_0),
            "f16" | "fp16" => Some(Self::F16),
            _ => None,
        }
    }

    #[inline]
    pub const fn bytes_per_kv_elem(self, head_dim: usize) -> usize {
        match self {
            Self::Int8 => head_dim + 4,
            Self::Q8_0 => (head_dim / 32) * 34,
            Self::F16 => head_dim * 2,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4RuntimeConfig {
    pub deterministic: bool,
    pub cpu_threads: usize,
    pub vram_cap_mib: usize,
    pub zone_a_cap_mib: usize,
    pub vram_cache_mib: Option<usize>,
    pub vcache_max_swaps: usize,
    pub max_context: Option<usize>,
    pub max_slots: usize,
    pub kv_quant: Qwen4KvQuant,
    pub kv_rot: bool,
    pub kv_grow: bool,
    pub qsa_kv_host: bool,
    pub hc_q8: bool,
    pub decode_pcie_auto: bool,
    pub doorbell_no_pcie_on_r4: bool,
    pub vcache_unblock_layers: bool,
    pub dax_dma: bool,
    pub doorbell_graph: bool,
    pub mtp_draft_len: usize,
    pub dflash2_path: Option<PathBuf>,
    pub dflash2_max_k: usize,
    pub dflash2_headroom_mib: usize,
    pub dflash2_fc_cap: usize,
    pub dflash2_async_ingest: bool,
    pub dflash2_batch_ingest: bool,
    pub draft_head_1bit: bool,
    pub use_cuda_graphs: bool,
    pub opt_gpu_soa: bool,
    pub cpu_r4: bool,
    pub r4_eager: bool,
    pub r4_max_mib: usize,
    pub r4_zone_a_reserve_mib: usize,
    pub cpu_gather: Option<bool>,
    pub prefill_pcie_frac: f32,
    pub prefill_sparse_cpu: Option<bool>,
    pub prefill_async_promote: bool,
    pub ple_pin_zone_a: bool,
    pub numa_node0: NumaNode0Policy,
    pub backing_storage: BackingStoragePolicy,
    pub expert_profile_path: Option<PathBuf>,
    pub expert_profile_ro: bool,
    pub profile_phases: bool,
}

pub const DEFAULT_HC_Q8: bool = true;

impl Default for Qwen4RuntimeConfig {
    fn default() -> Self {
        Self {
            deterministic: false,
            cpu_threads: 12,
            vram_cap_mib: VRAM_HARD_CAP_MIB,
            zone_a_cap_mib: ZONE_A_HARD_CAP_MIB,
            vram_cache_mib: None,
            vcache_max_swaps: DEFAULT_VCACHE_MAX_SWAPS,
            max_context: None,
            max_slots: 1,
            kv_quant: Qwen4KvQuant::Q8_0,
            kv_rot: false,
            kv_grow: true,
            qsa_kv_host: false,
            hc_q8: DEFAULT_HC_Q8,
            decode_pcie_auto: true,
            doorbell_no_pcie_on_r4: false,
            vcache_unblock_layers: false,
            dax_dma: false,
            doorbell_graph: true,
            mtp_draft_len: 3,
            dflash2_path: None,
            dflash2_max_k: DEFAULT_DFLASH2_MAX_K,
            dflash2_headroom_mib: DEFAULT_DFLASH2_HEADROOM_MIB,
            dflash2_fc_cap: DEFAULT_DFLASH2_FC_CAP,
            dflash2_async_ingest: false,
            dflash2_batch_ingest: false,
            draft_head_1bit: false,
            use_cuda_graphs: true,
            opt_gpu_soa: true,
            cpu_r4: true,
            r4_eager: true,
            r4_max_mib: DEFAULT_R4_MAX_MIB,
            r4_zone_a_reserve_mib: DEFAULT_R4_ZONE_A_RESERVE_MIB,
            cpu_gather: None,
            prefill_pcie_frac: 0.75,
            prefill_sparse_cpu: None,
            prefill_async_promote: false,
            ple_pin_zone_a: false,
            numa_node0: NumaNode0Policy::Bind,
            backing_storage: BackingStoragePolicy::Auto,
            expert_profile_path: None,
            expert_profile_ro: false,
            profile_phases: false,
        }
    }
}

fn parse_env_bool(name: &str, raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Ok(true),
        "0" | "false" | "off" | "no" => Ok(false),
        other => Err(format!("invalid boolean for {name}: {other:?}")),
    }
}

fn parse_env_usize(name: &str, raw: &str) -> Result<usize, String> {
    raw.trim()
        .parse::<usize>()
        .map_err(|e| format!("invalid usize for {name}: {raw:?} ({e})"))
}

fn parse_env_f32(name: &str, raw: &str) -> Result<f32, String> {
    let v = raw
        .trim()
        .parse::<f32>()
        .map_err(|e| format!("invalid f32 for {name}: {raw:?} ({e})"))?;
    if !v.is_finite() {
        return Err(format!("non-finite f32 for {name}: {raw:?}"));
    }
    Ok(v)
}

impl Qwen4RuntimeConfig {
    pub fn from_env() -> Result<Self, String> {
        Self::parse_from(|k| std::env::var(k).ok())
    }

    pub fn from_env_or_default() -> Self {
        Self::from_env().unwrap_or_default()
    }

    pub fn parse_from<F>(mut get: F) -> Result<Self, String>
    where
        F: FnMut(&str) -> Option<String>,
    {
        let mut get_ne = |k: &str| -> Option<String> {
            get(k).and_then(|v| {
                let t = v.trim();
                if t.is_empty() {
                    None
                } else {
                    Some(t.to_string())
                }
            })
        };

        let mut cfg = Self::default();
        if let Some(v) = get_ne("TI_QWEN4_DETERMINISTIC") {
            cfg.deterministic = parse_env_bool("TI_QWEN4_DETERMINISTIC", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_THREADS") {
            cfg.cpu_threads = parse_env_usize("TI_QWEN4_THREADS", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_VRAM_CAP_MIB") {
            cfg.vram_cap_mib = parse_env_usize("TI_QWEN4_VRAM_CAP_MIB", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_ZONE_A_CAP_MIB") {
            cfg.zone_a_cap_mib = parse_env_usize("TI_QWEN4_ZONE_A_CAP_MIB", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_VCACHE_MIB") {
            cfg.vram_cache_mib = Some(parse_env_usize("TI_QWEN4_VCACHE_MIB", &v)?);
        }
        if let Some(v) = get_ne("TI_QWEN4_VCACHE_MAX_SWAPS") {
            cfg.vcache_max_swaps = parse_env_usize("TI_QWEN4_VCACHE_MAX_SWAPS", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_MAX_CONTEXT") {
            cfg.max_context = Some(parse_env_usize("TI_QWEN4_MAX_CONTEXT", &v)?);
        }
        if let Some(v) = get_ne("TI_QWEN4_MAX_SLOTS") {
            cfg.max_slots = parse_env_usize("TI_QWEN4_MAX_SLOTS", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_KV_QUANT") {
            cfg.kv_quant = Qwen4KvQuant::parse(&v)
                .ok_or_else(|| format!("invalid TI_QWEN4_KV_QUANT: {v:?}"))?;
        }
        if let Some(v) = get_ne("TI_QWEN4_KV_ROT") {
            cfg.kv_rot = parse_env_bool("TI_QWEN4_KV_ROT", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_KV_GROW") {
            cfg.kv_grow = parse_env_bool("TI_QWEN4_KV_GROW", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_QSA_KV_HOST") {
            cfg.qsa_kv_host = parse_env_bool("TI_QWEN4_QSA_KV_HOST", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_HC_Q8") {
            cfg.hc_q8 = parse_env_bool("TI_QWEN4_HC_Q8", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_DECODE_PCIE_AUTO") {
            cfg.decode_pcie_auto = parse_env_bool("TI_QWEN4_DECODE_PCIE_AUTO", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_DOORBELL_NO_PCIE_ON_R4") {
            cfg.doorbell_no_pcie_on_r4 = parse_env_bool("TI_QWEN4_DOORBELL_NO_PCIE_ON_R4", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_VCACHE_UNBLOCK_LAYERS") {
            cfg.vcache_unblock_layers = parse_env_bool("TI_QWEN4_VCACHE_UNBLOCK_LAYERS", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_DAX_DMA") {
            cfg.dax_dma = parse_env_bool("TI_QWEN4_DAX_DMA", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_DOORBELL_GRAPH") {
            cfg.doorbell_graph = parse_env_bool("TI_QWEN4_DOORBELL_GRAPH", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_MTP_DRAFT_LEN") {
            cfg.mtp_draft_len = parse_env_usize("TI_QWEN4_MTP_DRAFT_LEN", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_DFLASH2_PATH") {
            cfg.dflash2_path = Some(PathBuf::from(v));
        }
        if let Some(v) = get_ne("TI_QWEN4_DFLASH2_MAX_K") {
            cfg.dflash2_max_k = parse_env_usize("TI_QWEN4_DFLASH2_MAX_K", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_DFLASH2_HEADROOM_MIB") {
            cfg.dflash2_headroom_mib =
                clamp_dflash2_headroom_mib(parse_env_usize("TI_QWEN4_DFLASH2_HEADROOM_MIB", &v)?);
        }
        if let Some(v) = get_ne("TI_QWEN4_DFLASH2_FC_CAP") {
            cfg.dflash2_fc_cap = parse_env_usize("TI_QWEN4_DFLASH2_FC_CAP", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_DFLASH2_ASYNC_INGEST") {
            cfg.dflash2_async_ingest = parse_env_bool("TI_QWEN4_DFLASH2_ASYNC_INGEST", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_DFLASH2_BATCH_INGEST") {
            cfg.dflash2_batch_ingest = parse_env_bool("TI_QWEN4_DFLASH2_BATCH_INGEST", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_DRAFT_HEAD_1BIT") {
            cfg.draft_head_1bit = parse_env_bool("TI_QWEN4_DRAFT_HEAD_1BIT", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_CUDA_GRAPHS") {
            cfg.use_cuda_graphs = parse_env_bool("TI_QWEN4_CUDA_GRAPHS", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_OPT_GPU_SOA") {
            cfg.opt_gpu_soa = parse_env_bool("TI_QWEN4_OPT_GPU_SOA", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_CPU_R4") {
            cfg.cpu_r4 = parse_env_bool("TI_QWEN4_CPU_R4", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_R4_EAGER") {
            cfg.r4_eager = parse_env_bool("TI_QWEN4_R4_EAGER", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_R4_MAX_MIB") {
            cfg.r4_max_mib = parse_env_usize("TI_QWEN4_R4_MAX_MIB", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_R4_ZONE_A_RESERVE_MIB") {
            cfg.r4_zone_a_reserve_mib = parse_env_usize("TI_QWEN4_R4_ZONE_A_RESERVE_MIB", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_CPU_GATHER") {
            cfg.cpu_gather = Some(parse_env_bool("TI_QWEN4_CPU_GATHER", &v)?);
        }
        if let Some(v) = get_ne("TI_QWEN4_PREFILL_PCIE_FRAC") {
            cfg.prefill_pcie_frac = parse_env_f32("TI_QWEN4_PREFILL_PCIE_FRAC", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_PREFILL_SPARSE_CPU") {
            cfg.prefill_sparse_cpu = Some(parse_env_bool("TI_QWEN4_PREFILL_SPARSE_CPU", &v)?);
        }
        if let Some(v) = get_ne("TI_QWEN4_PREFILL_ASYNC_PROMOTE") {
            cfg.prefill_async_promote = parse_env_bool("TI_QWEN4_PREFILL_ASYNC_PROMOTE", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_PLE_PIN_ZONE_A") {
            cfg.ple_pin_zone_a = parse_env_bool("TI_QWEN4_PLE_PIN_ZONE_A", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_NUMA_NODE0") {
            cfg.numa_node0 = NumaNode0Policy::parse(&v)
                .ok_or_else(|| format!("invalid TI_QWEN4_NUMA_NODE0: {v:?}"))?;
        }
        if let Some(v) = get_ne("TI_QWEN4_BACKING_STORAGE") {
            cfg.backing_storage = BackingStoragePolicy::parse(&v)
                .ok_or_else(|| format!("invalid TI_QWEN4_BACKING_STORAGE: {v:?}"))?;
        }
        if let Some(v) = get_ne("TI_QWEN4_EXPERT_PROFILE") {
            cfg.expert_profile_path = Some(PathBuf::from(v));
        }
        if let Some(v) = get_ne("TI_QWEN4_EXPERT_PROFILE_RO") {
            cfg.expert_profile_ro = parse_env_bool("TI_QWEN4_EXPERT_PROFILE_RO", &v)?;
        }
        if let Some(v) = get_ne("TI_QWEN4_PROFILE") {
            cfg.profile_phases = parse_env_bool("TI_QWEN4_PROFILE", &v)?;
        }
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.cpu_threads == 0 || self.cpu_threads > 64 {
            return Err(format!("TI_QWEN4_THREADS ({}) must be in 1..=64", self.cpu_threads));
        }
        if self.vram_cap_mib == 0 || self.vram_cap_mib > VRAM_HARD_CAP_MIB {
            return Err(format!(
                "TI_QWEN4_VRAM_CAP_MIB ({}) must be in 1..={VRAM_HARD_CAP_MIB}",
                self.vram_cap_mib
            ));
        }
        if self.zone_a_cap_mib == 0 || self.zone_a_cap_mib > ZONE_A_HARD_CAP_MIB {
            return Err(format!(
                "TI_QWEN4_ZONE_A_CAP_MIB ({}) must be in 1..={ZONE_A_HARD_CAP_MIB}",
                self.zone_a_cap_mib
            ));
        }
        if self.vcache_max_swaps > 512 {
            return Err(format!(
                "TI_QWEN4_VCACHE_MAX_SWAPS ({}) must be in 0..=512",
                self.vcache_max_swaps
            ));
        }
        if self.dflash2_max_k > MAX_DFLASH2_K {
            return Err(format!(
                "TI_QWEN4_DFLASH2_MAX_K ({}) must be in 0..={MAX_DFLASH2_K}",
                self.dflash2_max_k
            ));
        }
        if self.dflash2_headroom_mib < MIN_DFLASH2_HEADROOM_MIB
            || self.dflash2_headroom_mib > MAX_DFLASH2_HEADROOM_MIB
        {
            return Err(format!(
                "TI_QWEN4_DFLASH2_HEADROOM_MIB ({}) must be in {MIN_DFLASH2_HEADROOM_MIB}..={MAX_DFLASH2_HEADROOM_MIB}",
                self.dflash2_headroom_mib
            ));
        }
        if self.dflash2_fc_cap != MIN_DFLASH2_FC_CAP && self.dflash2_fc_cap != MAX_DFLASH2_FC_CAP {
            return Err(format!(
                "TI_QWEN4_DFLASH2_FC_CAP ({}) must be {MIN_DFLASH2_FC_CAP} or {MAX_DFLASH2_FC_CAP}",
                self.dflash2_fc_cap
            ));
        }
        if self.max_slots == 0 || self.max_slots > 64 {
            return Err(format!("TI_QWEN4_MAX_SLOTS ({}) must be in 1..=64", self.max_slots));
        }
        if !self.prefill_pcie_frac.is_finite() || !(0.0..=1.0).contains(&self.prefill_pcie_frac) {
            return Err(format!(
                "TI_QWEN4_PREFILL_PCIE_FRAC ({}) must be in 0.0..=1.0",
                self.prefill_pcie_frac
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4BudgetInput {
    pub dense_vram_bytes: usize,
    pub total_routed_bytes: usize,
    pub mean_expert_bytes: usize,
    pub total_r4_bytes: usize,
    pub ple_table_bytes: usize,
    pub max_context: usize,
    pub max_slots: usize,
    pub kv_quant: Qwen4KvQuant,
    pub qsa_kv_host: bool,
    pub ple_pin_zone_a: bool,
    pub vram_cap_bytes: usize,
    pub zone_a_cap_bytes: usize,
    pub vcache_override_bytes: Option<usize>,
    pub scratch_vram_bytes: usize,
    pub cuda_context_overhead_bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4VramPlan {
    pub dense_vram_bytes: usize,
    pub gdn_state_vram_bytes: usize,
    pub ple_conv_state_vram_bytes: usize,
    pub kv_vram_bytes: usize,
    pub kv_host_uva_bytes: usize,
    pub scratch_vram_bytes: usize,
    pub cuda_overhead_bytes: usize,
    pub full_resident_moe: bool,
    pub vcache_vram_bytes: usize,
    pub vcache_slots: usize,
    pub total_vram_bytes: usize,
    pub vram_cap_bytes: usize,
    pub r4_zone_a_bytes: usize,
    pub ple_zone_a_bytes: usize,
    pub total_zone_a_bytes: usize,
    pub zone_a_cap_bytes: usize,
    pub qsa_kv_host: bool,
}

pub fn plan_qwen4_vram_budget(
    cfg: &Qwen4Config,
    inp: &Qwen4BudgetInput,
) -> Result<Qwen4VramPlan, String> {
    if inp.max_context == 0 || inp.max_slots == 0 {
        return Err("max_context and max_slots must be > 0".to_string());
    }
    let hard_vram_cap = VRAM_HARD_CAP_MIB * 1024 * 1024;
    let hard_zone_a_cap = ZONE_A_HARD_CAP_MIB * 1024 * 1024;
    let vram_cap_bytes = inp.vram_cap_bytes.min(hard_vram_cap);
    let zone_a_cap_bytes = inp.zone_a_cap_bytes.min(hard_zone_a_cap);

    let gdn_s_per_layer = cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size * 4;
    let gdn_conv_per_layer = cfg.ssm_conv_kernel.saturating_sub(1) * cfg.gdn_conv_ch() * 4;
    let gdn_state_vram_bytes = align_2mib(
        cfg.n_gdn_trunk()
            .saturating_mul(inp.max_slots)
            .saturating_mul(gdn_s_per_layer + gdn_conv_per_layer),
    );

    let ple_conv_state_vram_bytes = if !cfg.ple_layers.is_empty() {
        align_2mib(
            cfg.ple_layers
                .len()
                .saturating_mul(inp.max_slots)
                .saturating_mul(cfg.ple_conv_history_len())
                .saturating_mul(cfg.hc_dim())
                .saturating_mul(4),
        )
    } else {
        0
    };

    let n_qsa = cfg.n_qsa_total();
    let kv_per_tok_layer = 2
        * cfg.n_head_kv
        * inp.kv_quant.bytes_per_kv_elem(cfg.n_embd_head_k);
    let (idx_raw_bytes, idx_pooled_bytes) = if cfg.has_indexer() {
        let idx_ratio = cfg
            .compress_ratios
            .iter()
            .copied()
            .find(|&r| r > 0)
            .unwrap_or(4) as usize;
        let idx_blocks = (inp.max_context + idx_ratio - 1) / idx_ratio;
        (
            4 * cfg.indexer_key_length * 4,
            idx_blocks * cfg.indexer_key_length * 2,
        )
    } else {
        (0, 0)
    };
    let qsa_total_bytes = align_2mib(
        n_qsa
            .saturating_mul(inp.max_slots)
            .saturating_mul(inp.max_context.saturating_mul(kv_per_tok_layer) + idx_raw_bytes + idx_pooled_bytes),
    );

    let (kv_vram_bytes, kv_host_uva_bytes) = if inp.qsa_kv_host {
        (0usize, qsa_total_bytes)
    } else {
        (qsa_total_bytes, 0usize)
    };

    let dense_vram_bytes = align_2mib(inp.dense_vram_bytes);
    let scratch_vram_bytes = align_2mib(inp.scratch_vram_bytes);
    let cuda_overhead_bytes = align_2mib(inp.cuda_context_overhead_bytes);

    let fixed_vram = dense_vram_bytes
        .saturating_add(gdn_state_vram_bytes)
        .saturating_add(ple_conv_state_vram_bytes)
        .saturating_add(kv_vram_bytes)
        .saturating_add(scratch_vram_bytes)
        .saturating_add(cuda_overhead_bytes);

    if fixed_vram > vram_cap_bytes {
        return Err(format!(
            "qwen4 fixed VRAM {} MiB exceeds cap {} MiB (dense={} gdn={} ple_conv={} kv={} scratch={} ctx={})",
            fixed_vram >> 20,
            vram_cap_bytes >> 20,
            dense_vram_bytes >> 20,
            gdn_state_vram_bytes >> 20,
            ple_conv_state_vram_bytes >> 20,
            kv_vram_bytes >> 20,
            scratch_vram_bytes >> 20,
            cuda_overhead_bytes >> 20,
        ));
    }

    let avail_vram = vram_cap_bytes - fixed_vram;
    let routed_aligned = align_2mib(inp.total_routed_bytes);
    let (full_resident_moe, vcache_vram_bytes, vcache_slots) =
        if inp.vcache_override_bytes.is_none() && routed_aligned > 0 && routed_aligned <= avail_vram {
            (true, routed_aligned, cfg.n_layer_all * cfg.n_expert)
        } else {
            let target = match inp.vcache_override_bytes {
                Some(req_b) => align_2mib(req_b).min(avail_vram),
                None => (avail_vram / CUDA_SLAB_BYTES) * CUDA_SLAB_BYTES,
            };
            let slots = if inp.mean_expert_bytes > 0 {
                target / inp.mean_expert_bytes
            } else {
                0
            };
            (false, target, slots)
        };

    let total_vram_bytes = fixed_vram.saturating_add(vcache_vram_bytes);
    if total_vram_bytes > vram_cap_bytes {
        return Err(format!(
            "qwen4 total VRAM {} MiB exceeds hard cap {} MiB",
            total_vram_bytes >> 20,
            vram_cap_bytes >> 20
        ));
    }

    let ple_zone_a_bytes = if inp.ple_pin_zone_a {
        align_2mib(inp.ple_table_bytes)
    } else {
        0
    };
    let r4_zone_a_bytes = if full_resident_moe {
        0
    } else {
        align_2mib(inp.total_r4_bytes)
    };
    let total_zone_a_bytes = r4_zone_a_bytes.saturating_add(ple_zone_a_bytes);
    if total_zone_a_bytes > zone_a_cap_bytes {
        return Err(format!(
            "qwen4 Zone-A DDR4 {} MiB exceeds hard cap {} MiB (r4={} MiB ple={} MiB)",
            total_zone_a_bytes >> 20,
            zone_a_cap_bytes >> 20,
            r4_zone_a_bytes >> 20,
            ple_zone_a_bytes >> 20,
        ));
    }

    Ok(Qwen4VramPlan {
        dense_vram_bytes,
        gdn_state_vram_bytes,
        ple_conv_state_vram_bytes,
        kv_vram_bytes,
        kv_host_uva_bytes,
        scratch_vram_bytes,
        cuda_overhead_bytes,
        full_resident_moe,
        vcache_vram_bytes,
        vcache_slots,
        total_vram_bytes,
        vram_cap_bytes,
        r4_zone_a_bytes,
        ple_zone_a_bytes,
        total_zone_a_bytes,
        zone_a_cap_bytes,
        qsa_kv_host: inp.qsa_kv_host,
    })
}
