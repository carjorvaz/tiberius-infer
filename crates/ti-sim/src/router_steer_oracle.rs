use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{mpsc, Arc};

#[cfg(not(miri))]
use ti_format::gguf::{GgufModel, GgufValue};
use ti_format::gguf::{GgmlType, GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION};
use ti_format::json::parse_json;
use ti_format::lora::adapter_cache_key;
use ti_format::ortho_proj::{
    composite_adapter_cache_key, composite_adapter_cache_key_v3,
    composite_adapter_cache_key_with_engram, validate_engram_alpha, validate_engram_tau,
    OrthoProjMode, ENGRAM_ALPHA_MAX, ENGRAM_ALPHA_MIN, ENGRAM_TAU_MAX, ENGRAM_TAU_MIN,
};
#[cfg(not(miri))]
use ti_format::router_steer::write_router_steer_gguf;
use ti_format::router_steer::{
    compute_router_steer_bias_f64, serialize_router_steer_gguf, validate_steer_strength,
    RouterSteerBias, RouterSteerSpace, ROUTER_STEER_DEFAULT_STRENGTH, ROUTER_STEER_STRENGTH_MAX,
    ROUTER_STEER_STRENGTH_MIN, ROUTER_STEER_VERSION,
};
use ti_dsv41::config::{Dsv41RuntimeConfig, NumaNode0Policy};
use ti_dsv41::cpu_iq::repack_r4::{
    should_try_hugetlb_1g_slab, ThpArena, HUGE_PAGE_1GIB as DSV41_HUGE_PAGE_1GIB,
};
use ti_kv::{KvDtype, PagedKvPool, SeqKvState, KV_BLOCK_SIZE};
use ti_nemochonk::config::{
    NemoChonkRuntimeConfig, RouterBiasSpace, NEMOCHONK_ROUTER_NORM_EPS,
    NEMOCHONK_ZONE_A_CAP_MIB,
};
#[cfg(not(miri))]
use ti_nemochonk::config::{NemoChonkConfig, NemoChonkTensorMap};
#[cfg(not(miri))]
use ti_nemochonk::cpu_moe::CpuMoePrecision;
use ti_nemochonk::cpu_moe::route_nemochonk_topk;
#[cfg(not(miri))]
use ti_nemochonk::forward_cpu::{
    forward_token_cpu, forward_token_cpu_with_adapters, CpuForwardAdapters, NemoChonkCpuModel,
};
use ti_nemochonk::forward_cpu::route_nemochonk_topk_steered;
use ti_nemochonk::ptx::{
    validate_smem_caps as nc_validate_smem_caps, NcCompactLogitsWire, NC_COMPACT_LOGITS_PARTS,
    NC_LOGITS_TOPK_MAX,
};
use ti_nemochonk::repack_r4::{
    plan_nemochonk_hugetlb_1g_bytes, NemochonkCpuArena, HUGE_PAGE_1GIB as NC_HUGE_PAGE_1GIB,
    HUGETLB_1G_MAX_WASTE_BYTES,
};
use ti_nemochonk::runtime::hybrid_graph::WholeStepGraphKey;
use ti_nemochonk::runtime::NemoChonkTelemetry;
#[cfg(not(miri))]
use ti_nemochonk::state::NemoChonkState;
use ti_sched::{
    compact_row_covers_top_p, compute_target_probs, compute_target_probs_compact_with_z,
    sample_token_compact_with_entropy_and_z, sample_token_with_entropy, EngineMetrics, LogitRow,
    MockModelRunner, Priority, RequestAdapter, RequestOptions, RequestSubmission, SamplingParams,
    Scheduler, SchedulerConfig, DEFAULT_STEP_CHANNEL_CAP,
};
use ti_server::http::{
    parse_engram_alpha, parse_router_steer_strength, resolve_adapter_request_v3,
    ServerEngramConfig, ServerLoraConfig, ServerOrthoProjConfig, ServerRouterSteerConfig,
    ENGRAM_ALPHA_MAX as SRV_ENGRAM_ALPHA_MAX, ENGRAM_ALPHA_MIN as SRV_ENGRAM_ALPHA_MIN,
    ROUTER_STEER_STRENGTH_MAX as SRV_STEER_MAX, ROUTER_STEER_STRENGTH_MIN as SRV_STEER_MIN,
};

use crate::bmc_dst::BmcStats;
#[cfg(not(miri))]
use crate::diff_nemochonk::{build_synth_nemochonk_gguf_bytes, SynthNemoChonkVariant};
#[cfg(not(miri))]
use crate::harness::TempFileGuard;
use crate::harness::{
    check_invariant, run_seeds_parallel, sim_threads, SimConfig, SimFailure, SimReport, SimRng,
};

pub const SUITE: &str = "router_steer_oracle";

const ORACLE_ROUTER_DENOM_FLOOR: f64 = 1.0 / 16384.0;

#[inline]
fn fold_hash(h: &mut u64, x: u64) {
    *h ^= x;
    *h = h.wrapping_mul(0x0000_0100_0000_01b3);
}

#[inline]
fn oracle_sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn oracle_compute_router_steer_bias_f64(
    harmful_counts: &[u64],
    harmless_counts: &[u64],
    n_layers: usize,
    n_experts: usize,
    top_k: usize,
    neg_bias: f64,
) -> Vec<f32> {
    let total = n_layers * n_experts;
    let mut out = vec![0.0f32; total];
    if top_k == 0 || neg_bias == 0.0 {
        return out;
    }
    let val = -(neg_bias as f32);
    for il in 0..n_layers {
        let off = il * n_experts;
        let mut h_sum = 0.0f64;
        let mut b_sum = 0.0f64;
        for e in 0..n_experts {
            h_sum += harmful_counts[off + e] as f64;
            b_sum += harmless_counts[off + e] as f64;
        }
        let mut cand: Vec<(usize, f64)> = Vec::new();
        for e in 0..n_experts {
            let fh = if h_sum > 0.0 {
                (harmful_counts[off + e] as f64) / h_sum
            } else {
                0.0
            };
            let fb = if b_sum > 0.0 {
                (harmless_counts[off + e] as f64) / b_sum
            } else {
                0.0
            };
            let diff = fh - fb;
            if diff > 0.0 {
                cand.push((e, diff));
            }
        }
        cand.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let k = top_k.min(cand.len());
        for &(e, _) in &cand[..k] {
            out[off + e] = val;
        }
    }
    out
}

fn oracle_route_with_steer_f64(
    logits: &[f64],
    base_bias: &[f64],
    steer_bias: &[f32],
    steer_strength: f64,
    space: RouterSteerSpace,
    top_k: usize,
    scale: f64,
    use_softmax: bool,
) -> (Vec<usize>, Vec<f64>) {
    let n = logits.len();
    let mut eff_logits = vec![0.0f64; n];
    for e in 0..n {
        let sb = if steer_strength == 0.0 {
            0.0
        } else {
            steer_strength * (steer_bias[e] as f64)
        };
        eff_logits[e] = match space {
            RouterSteerSpace::Selection => logits[e],
            RouterSteerSpace::Logit => logits[e] + sb,
        };
    }

    let mut probs = vec![0.0f64; n];
    if use_softmax {
        let mut mx = f64::NEG_INFINITY;
        for &l in &eff_logits {
            if l > mx {
                mx = l;
            }
        }
        let mut z = 0.0f64;
        for e in 0..n {
            let w = (eff_logits[e] - mx).exp();
            probs[e] = w;
            z += w;
        }
        let denom = z.max(ORACLE_ROUTER_DENOM_FLOOR);
        for p in &mut probs {
            *p /= denom;
        }
    } else {
        for e in 0..n {
            probs[e] = oracle_sigmoid_f64(eff_logits[e]);
        }
    }

    let mut scored: Vec<(usize, f64)> = Vec::with_capacity(n);
    for e in 0..n {
        let sb_sel = match space {
            RouterSteerSpace::Selection => {
                if steer_strength == 0.0 {
                    0.0
                } else {
                    steer_strength * (steer_bias[e] as f64)
                }
            }
            RouterSteerSpace::Logit => 0.0,
        };
        scored.push((e, probs[e] + base_bias[e] + sb_sel));
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let k = top_k.min(n);
    let mut ids = Vec::with_capacity(k);
    let mut sum_p = 0.0f64;
    for &(e, _) in &scored[..k] {
        ids.push(e);
        sum_p += probs[e];
    }
    let denom = sum_p.max(ORACLE_ROUTER_DENOM_FLOOR);
    let mut weights = Vec::with_capacity(k);
    for &e in &ids {
        weights.push((probs[e] / denom) * scale);
    }
    (ids, weights)
}

#[allow(clippy::too_many_arguments)]
fn oracle_route_nemochonk_steered_f64(
    logits: &[f32],
    base_bias: &[f32],
    bias_space: RouterBiasSpace,
    steer_bias: Option<&[f32]>,
    steer_strength: f32,
    steer_space: RouterSteerSpace,
    top_k: usize,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
) -> (Vec<usize>, Vec<f64>, f64) {
    let n = logits.len();
    let mut probs = vec![0.0f64; n];
    let mut sels = vec![0.0f64; n];
    let ss = if steer_strength == 0.0 {
        0.0f64
    } else {
        steer_strength as f64
    };
    for e in 0..n {
        let sb = steer_bias.map_or(0.0f64, |r| ss * (r[e] as f64));
        let (p, s) = match steer_space {
            RouterSteerSpace::Selection => {
                let l = logits[e] as f64;
                let p = oracle_sigmoid_f64(l);
                let base_sel = match bias_space {
                    RouterBiasSpace::Score => p + (base_bias[e] as f64),
                    RouterBiasSpace::Logit => l + (base_bias[e] as f64),
                };
                (p, base_sel + sb)
            }
            RouterSteerSpace::Logit => {
                let l = (logits[e] as f64) + sb;
                let p = oracle_sigmoid_f64(l);
                let sel = match bias_space {
                    RouterBiasSpace::Score => p + (base_bias[e] as f64),
                    RouterBiasSpace::Logit => l + (base_bias[e] as f64),
                };
                (p, sel)
            }
        };
        probs[e] = p;
        sels[e] = s;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| sels[b].total_cmp(&sels[a]).then_with(|| a.cmp(&b)));
    let margin = if top_k < n {
        (sels[order[top_k - 1]] - sels[order[top_k]]).abs()
    } else {
        f64::INFINITY
    };
    order.truncate(top_k);
    let mut sum_p = 0.0f64;
    for &e in &order {
        sum_p += probs[e];
    }
    let mult = if norm_topk_prob {
        (routed_scaling_factor as f64) / sum_p.max(NEMOCHONK_ROUTER_NORM_EPS as f64)
    } else {
        routed_scaling_factor as f64
    };
    let weights: Vec<f64> = order.iter().map(|&e| probs[e] * mult).collect();
    (order, weights, margin)
}

fn oracle_build_nc_compact_logits_wire_2stage(
    logits: &[f32],
    k_req: usize,
    inv_temp: f32,
    n_parts: usize,
) -> (NcCompactLogitsWire, f64) {
    let vocab = logits.len();
    let k = k_req.clamp(1, NC_LOGITS_TOPK_MAX).min(vocab);
    let np = n_parts.clamp(1, NC_COMPACT_LOGITS_PARTS).min(vocab.max(1));
    let chunk = vocab.div_ceil(np);

    let mut part_max = vec![f32::NEG_INFINITY; np];
    let mut part_sum = vec![0.0f64; np];
    let mut part_cands: Vec<(usize, f32)> = Vec::with_capacity(np * k);

    for p in 0..np {
        let start = p * chunk;
        let end = (start + chunk).min(vocab);
        if start >= end {
            continue;
        }
        let mut mx = f32::NEG_INFINITY;
        let mut local: Vec<(usize, f32)> = Vec::with_capacity(end - start);
        for (idx, &v) in logits[start..end].iter().enumerate() {
            if v.is_finite() {
                if v > mx {
                    mx = v;
                }
                local.push((start + idx, v));
            }
        }
        part_max[p] = mx;
        if inv_temp > 0.0 && mx.is_finite() {
            let mut s = 0.0f64;
            let mx64 = mx as f64;
            let it64 = inv_temp as f64;
            for &(_, v) in &local {
                s += (((v as f64) - mx64) * it64).exp();
            }
            part_sum[p] = s;
        }
        local.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        local.truncate(k);
        part_cands.extend_from_slice(&local);
    }

    let mut global_max = f32::NEG_INFINITY;
    for &m in &part_max {
        if m > global_max {
            global_max = m;
        }
    }
    let mut sum_exp_2stage = 0.0f64;
    let gm64 = global_max as f64;
    let it64 = inv_temp as f64;
    if inv_temp > 0.0 && global_max.is_finite() {
        for p in 0..np {
            if part_max[p].is_finite() && part_sum[p] > 0.0 {
                let scale = (((part_max[p] as f64) - gm64) * it64).exp();
                sum_exp_2stage += part_sum[p] * scale;
            }
        }
    }

    let mut ref_z = 0.0f64;
    if inv_temp > 0.0 && global_max.is_finite() {
        for &v in logits {
            if v.is_finite() {
                ref_z += (((v as f64) - gm64) * it64).exp();
            }
        }
    }

    part_cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    part_cands.truncate(k);
    let mut wire = NcCompactLogitsWire {
        max_logit: global_max,
        count: part_cands.len() as i32,
        sum_exp_all: sum_exp_2stage,
        ids: [i32::MAX; 64],
        vals: [f32::NEG_INFINITY; 64],
    };
    for (i, &(id, v)) in part_cands.iter().enumerate() {
        wire.ids[i] = id as i32;
        wire.vals[i] = v;
    }
    (wire, ref_z)
}

fn push_gguf_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn push_gguf_kv_str(out: &mut Vec<u8>, key: &str, val: &str) {
    push_gguf_str(out, key);
    out.extend_from_slice(&8u32.to_le_bytes());
    push_gguf_str(out, val);
}

fn push_gguf_kv_u32(out: &mut Vec<u8>, key: &str, val: u32) {
    push_gguf_str(out, key);
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&val.to_le_bytes());
}

fn push_gguf_kv_f32(out: &mut Vec<u8>, key: &str, val: f32) {
    push_gguf_str(out, key);
    out.extend_from_slice(&6u32.to_le_bytes());
    out.extend_from_slice(&val.to_le_bytes());
}

fn align_up_gguf(pos: usize) -> usize {
    (pos + (GGUF_DEFAULT_ALIGNMENT - 1)) & !(GGUF_DEFAULT_ALIGNMENT - 1)
}

#[allow(clippy::too_many_arguments)]
fn build_router_steer_gguf_raw(
    general_type: Option<&str>,
    version: Option<u32>,
    architecture: Option<&str>,
    n_layers: Option<u32>,
    n_experts: Option<u32>,
    space: Option<&str>,
    default_strength: Option<f32>,
    tensors: &[(&str, &[u64], GgmlType, Vec<u8>)],
) -> Vec<u8> {
    let mut kv_count = 1u64;
    if general_type.is_some() {
        kv_count += 1;
    }
    if version.is_some() {
        kv_count += 1;
    }
    if architecture.is_some() {
        kv_count += 1;
    }
    if n_layers.is_some() {
        kv_count += 1;
    }
    if n_experts.is_some() {
        kv_count += 1;
    }
    if space.is_some() {
        kv_count += 1;
    }
    if default_strength.is_some() {
        kv_count += 1;
    }

    let mut out = Vec::new();
    out.extend_from_slice(&GGUF_MAGIC);
    out.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&kv_count.to_le_bytes());

    push_gguf_kv_u32(&mut out, "general.alignment", GGUF_DEFAULT_ALIGNMENT as u32);
    if let Some(gt) = general_type {
        push_gguf_kv_str(&mut out, "general.type", gt);
    }
    if let Some(v) = version {
        push_gguf_kv_u32(&mut out, "router_steer.version", v);
    }
    if let Some(arch) = architecture {
        push_gguf_kv_str(&mut out, "general.architecture", arch);
    }
    if let Some(nl) = n_layers {
        push_gguf_kv_u32(&mut out, "router_steer.n_layers", nl);
    }
    if let Some(ne) = n_experts {
        push_gguf_kv_u32(&mut out, "router_steer.n_experts", ne);
    }
    if let Some(sp) = space {
        push_gguf_kv_str(&mut out, "router_steer.space", sp);
    }
    if let Some(ds) = default_strength {
        push_gguf_kv_f32(&mut out, "router_steer.default_strength", ds);
    }

    let mut offsets = Vec::with_capacity(tensors.len());
    let mut cur_off = 0usize;
    for (_, _, _, data) in tensors {
        cur_off = align_up_gguf(cur_off);
        offsets.push(cur_off);
        cur_off += data.len();
    }

    for (idx, (name, dims, gtype, _)) in tensors.iter().enumerate() {
        push_gguf_str(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in *dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&(*gtype as u32).to_le_bytes());
        out.extend_from_slice(&(offsets[idx] as u64).to_le_bytes());
    }

    let data_start = align_up_gguf(out.len());
    out.resize(data_start, 0u8);
    for (idx, (_, _, _, data)) in tensors.iter().enumerate() {
        let target = data_start + offsets[idx];
        out.resize(target, 0u8);
        out.extend_from_slice(data);
    }
    out
}

fn build_sparse_router_steer_gguf_raw(steer: &RouterSteerBias) -> Vec<u8> {
    let mut tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)> = Vec::new();
    for il in 0..steer.n_layers {
        if let Some(row) = steer.layer_bias(il) {
            if row.iter().any(|&v| v != 0.0) {
                let bytes: Vec<u8> = row.iter().flat_map(|&v| v.to_le_bytes()).collect();
                tensors.push((
                    format!("blk.{il}.router_steer.bias"),
                    vec![steer.n_experts as u64],
                    GgmlType::F32,
                    bytes,
                ));
            }
        }
    }
    if tensors.is_empty() {
        let bytes = vec![0u8; steer.n_experts * 4];
        tensors.push((
            "blk.0.router_steer.bias".to_string(),
            vec![steer.n_experts as u64],
            GgmlType::F32,
            bytes,
        ));
    }
    let refs: Vec<(&str, &[u64], GgmlType, Vec<u8>)> = tensors
        .iter()
        .map(|(n, d, t, b)| (n.as_str(), d.as_slice(), *t, b.clone()))
        .collect();
    build_router_steer_gguf_raw(
        Some("router_steer"),
        Some(ROUTER_STEER_VERSION),
        Some(&steer.architecture),
        Some(steer.n_layers as u32),
        Some(steer.n_experts as u32),
        Some(steer.space.as_str()),
        Some(steer.default_strength),
        &refs,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OctKvAct {
    Alloc(usize, usize),
    Reserve(usize, usize),
    Commit(usize),
    Rollback(usize),
    Free(usize),
}

const OCT_KV_ACTS_BMC: &[OctKvAct] = &[
    OctKvAct::Alloc(0, 0),
    OctKvAct::Alloc(0, 3),
    OctKvAct::Alloc(0, 4),
    OctKvAct::Alloc(0, 5),
    OctKvAct::Alloc(0, 6),
    OctKvAct::Alloc(0, 7),
    OctKvAct::Alloc(1, 0),
    OctKvAct::Alloc(1, 3),
    OctKvAct::Alloc(1, 5),
    OctKvAct::Alloc(1, 7),
    OctKvAct::Reserve(0, KV_BLOCK_SIZE),
    OctKvAct::Reserve(1, KV_BLOCK_SIZE),
    OctKvAct::Commit(0),
    OctKvAct::Commit(1),
    OctKvAct::Rollback(0),
    OctKvAct::Free(0),
    OctKvAct::Free(1),
];

const OCT_KV_ACTS_DST: &[OctKvAct] = &[
    OctKvAct::Alloc(0, 0),
    OctKvAct::Alloc(0, 1),
    OctKvAct::Alloc(0, 2),
    OctKvAct::Alloc(0, 3),
    OctKvAct::Alloc(0, 4),
    OctKvAct::Alloc(0, 5),
    OctKvAct::Alloc(0, 6),
    OctKvAct::Alloc(0, 7),
    OctKvAct::Alloc(1, 0),
    OctKvAct::Alloc(1, 1),
    OctKvAct::Alloc(1, 2),
    OctKvAct::Alloc(1, 3),
    OctKvAct::Alloc(1, 4),
    OctKvAct::Alloc(1, 5),
    OctKvAct::Alloc(1, 6),
    OctKvAct::Alloc(1, 7),
    OctKvAct::Reserve(0, KV_BLOCK_SIZE),
    OctKvAct::Reserve(1, KV_BLOCK_SIZE),
    OctKvAct::Commit(0),
    OctKvAct::Commit(1),
    OctKvAct::Rollback(0),
    OctKvAct::Rollback(1),
    OctKvAct::Free(0),
    OctKvAct::Free(1),
];

fn apply_oct_kv_act(
    pool: &mut PagedKvPool,
    seqs: &mut [Option<(SeqKvState, Vec<i32>, u64)>; 2],
    block_owner: &mut BTreeMap<u32, u64>,
    adapters: &[u64; 8],
    prompt: &[i32],
    act: OctKvAct,
) -> Result<(bool, u64, u64), String> {
    match act {
        OctKvAct::Alloc(slot, ai) => {
            if seqs[slot].is_some() {
                return Ok((false, 0, 0));
            }
            let ak = adapters[ai];
            let Ok((st, _)) = pool.allocate_seq_for_adapter(prompt, ak) else {
                return Ok((false, 0, 0));
            };
            if pool.adapter_key_for_ring(st.swa_ring_id) != ak {
                return Err(format!(
                    "ring {} adapter mismatch: got {:#x} expected {ak:#x}",
                    st.swa_ring_id,
                    pool.adapter_key_for_ring(st.swa_ring_id)
                ));
            }
            for &bid in &st.block_table {
                if let Some(&owner) = block_owner.get(&bid) {
                    if owner != ak {
                        return Err(format!(
                            "V3 8-mode CROSS-ADAPTER BLEED: block {bid} owned by {owner:#x} allocated to {ak:#x}"
                        ));
                    }
                }
            }
            let hits = u64::from(st.cached_tokens > 0);
            let init_toks = prompt[..st.cached_tokens.min(prompt.len())].to_vec();
            seqs[slot] = Some((st, init_toks, ak));
            Ok((true, hits, 0))
        }
        OctKvAct::Reserve(slot, add) => {
            if let Some((ref mut st, ref mut toks, ak)) = seqs[slot] {
                let prev_len = st.block_table.len();
                let start_pos = st.seq_len;
                if pool.reserve_positions(st, add).is_ok() {
                    for &bid in &st.block_table[prev_len..] {
                        block_owner.insert(bid, ak);
                    }
                    for j in 0..add {
                        let p = start_pos + j;
                        toks.push(prompt.get(p).copied().unwrap_or(80 + (j as i32)));
                    }
                    return Ok((true, 0, 0));
                }
            }
            Ok((false, 0, 0))
        }
        OctKvAct::Commit(slot) => {
            if let Some((ref st, ref toks, ak)) = seqs[slot] {
                let nb = toks.len() / KV_BLOCK_SIZE;
                let snaps: Vec<(usize, Arc<Vec<u8>>)> = (0..nb)
                    .map(|bi| (bi, Arc::new(vec![(ak & 0xFF) as u8; 8])))
                    .collect();
                pool.commit_prefix(st, toks, &snaps);
                for &bid in &st.block_table {
                    block_owner.insert(bid, ak);
                }
                return Ok((true, 0, 1));
            }
            Ok((false, 0, 0))
        }
        OctKvAct::Rollback(slot) => {
            if let Some((ref mut st, ref mut toks, _)) = seqs[slot] {
                if st.seq_len > 2 {
                    let target = st.seq_len - 2;
                    pool.rollback_seq(st, target);
                    toks.truncate(target);
                    return Ok((true, 0, 0));
                }
            }
            Ok((false, 0, 0))
        }
        OctKvAct::Free(slot) => {
            if let Some((st, _, _)) = seqs[slot].take() {
                let ring = st.swa_ring_id;
                pool.free_seq(st);
                if pool.adapter_key_for_ring(ring) != 0 {
                    return Err(format!("freed ring {ring} retained non-zero adapter_key"));
                }
                return Ok((true, 0, 0));
            }
            Ok((false, 0, 0))
        }
    }
}

pub fn run_bmc_router_steer() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_router_steer_and_v3_kv_exhaustive";
    let mut transitions = 0u64;
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        ROUTER_STEER_VERSION == 1
            && (ROUTER_STEER_STRENGTH_MIN - 0.0).abs() == 0.0
            && (ROUTER_STEER_STRENGTH_MAX - 10.0).abs() == 0.0
            && (ROUTER_STEER_DEFAULT_STRENGTH - 1.0).abs() == 0.0
            && (ENGRAM_ALPHA_MIN - 0.0).abs() == 0.0
            && (ENGRAM_ALPHA_MAX - 2.0).abs() == 0.0
            && (ENGRAM_TAU_MIN - 0.0).abs() == 0.0
            && (ENGRAM_TAU_MAX - 1.0).abs() == 0.0,
        "Wave A9 router_steer and engram validation bounds match spec constants",
        || "Wave A9 constant mismatch".to_string(),
    )?;
    checks += 1;

    for &s in &[0.0f32, -0.0, 0.25, 1.0, 4.5, 10.0] {
        let got = validate_steer_strength(s).map_err(|e| {
            SimFailure::new(SUITE, scenario, 0, transitions, "validate_steer_strength", e)
        })?;
        transitions += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            if s == 0.0 {
                got.to_bits() == 0.0f32.to_bits()
            } else {
                got.to_bits() == s.to_bits()
            },
            "validate_steer_strength accepts 0.0..=10.0 and normalizes -0.0",
            || format!("s={s} got={got}"),
        )?;
        checks += 1;
    }
    for &bad in &[-0.001f32, -1.0, 10.001, 100.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        transitions += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            validate_steer_strength(bad).is_err(),
            "validate_steer_strength rejects out-of-range and non-finite inputs",
            || format!("bad={bad}"),
        )?;
        checks += 1;
    }

    for &a in &[0.0f32, -0.0, 0.5, 0.8, 1.0, 2.0] {
        let got = validate_engram_alpha(a).map_err(|e| {
            SimFailure::new(SUITE, scenario, 0, transitions, "validate_engram_alpha", e)
        })?;
        transitions += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            if a == 0.0 {
                got.to_bits() == 0.0f32.to_bits()
            } else {
                got.to_bits() == a.to_bits()
            },
            "validate_engram_alpha accepts 0.0..=2.0 and normalizes -0.0",
            || format!("a={a} got={got}"),
        )?;
        checks += 1;
    }
    for &bad in &[-0.001f32, 2.001, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        transitions += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            validate_engram_alpha(bad).is_err(),
            "validate_engram_alpha rejects out-of-range and non-finite inputs",
            || format!("bad={bad}"),
        )?;
        checks += 1;
    }

    for &t in &[0.0f32, -0.0, 0.05, 0.5, 0.95, 1.0] {
        let got = validate_engram_tau(t).map_err(|e| {
            SimFailure::new(SUITE, scenario, 0, transitions, "validate_engram_tau", e)
        })?;
        transitions += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            if t == 0.0 {
                got.to_bits() == 0.0f32.to_bits()
            } else {
                got.to_bits() == t.to_bits()
            },
            "validate_engram_tau accepts 0.0..=1.0 and normalizes -0.0",
            || format!("t={t} got={got}"),
        )?;
        checks += 1;
    }
    for &bad in &[-0.001f32, 1.001, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        transitions += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            validate_engram_tau(bad).is_err(),
            "validate_engram_tau rejects out-of-range and non-finite inputs",
            || format!("bad={bad}"),
        )?;
        checks += 1;
    }

    let space_ok = RouterSteerSpace::from_str_space("selection") == Ok(RouterSteerSpace::Selection)
        && RouterSteerSpace::from_str_space("sel") == Ok(RouterSteerSpace::Selection)
        && RouterSteerSpace::from_str_space("  SELECTION ") == Ok(RouterSteerSpace::Selection)
        && RouterSteerSpace::from_str_space("logit") == Ok(RouterSteerSpace::Logit)
        && RouterSteerSpace::from_str_space("logits") == Ok(RouterSteerSpace::Logit)
        && RouterSteerSpace::from_str_space(" LOGIT ") == Ok(RouterSteerSpace::Logit)
        && RouterSteerSpace::from_str_space("prob").is_err()
        && RouterSteerSpace::from_str_space("").is_err()
        && !RouterSteerSpace::Selection.is_logit_space()
        && RouterSteerSpace::Logit.is_logit_space()
        && RouterSteerSpace::Selection.as_str() == "selection"
        && RouterSteerSpace::Logit.as_str() == "logit"
        && RouterSteerSpace::Selection.as_u8() == 0
        && RouterSteerSpace::Logit.as_u8() == 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        space_ok,
        "RouterSteerSpace parser/serializer handles all aliases and rejects unknown spaces",
        || format!("space_ok={space_ok}"),
    )?;
    checks += 1;

    let lh = 0x1122_3344_5566_7788u64;
    let ph = 0x8877_6655_4433_2211u64;
    let eh = 0x55AA_33CC_77EE_1199u64;
    let sh = 0xDEAD_BEEF_CAFE_BABEu64;

    let mut compat_ok = true;
    for &(l_h, l_s) in &[(0u64, 0.0f32), (lh, 0.0), (lh, 1.0)] {
        for &(p_h, p_s, p_m) in &[
            (0u64, 0.0f32, OrthoProjMode::HalfSpace),
            (ph, 0.0, OrthoProjMode::FullSpace),
            (ph, 1.0, OrthoProjMode::HalfSpace),
            (ph, 1.0, OrthoProjMode::FullSpace),
        ] {
            let v2 = composite_adapter_cache_key(l_h, l_s, p_h, p_s, p_m);
            let v3_z = composite_adapter_cache_key_v3(
                l_h,
                l_s,
                p_h,
                p_s,
                p_m,
                eh,
                0.0,
                0.05,
                true,
                sh,
                0.0,
                RouterSteerSpace::Logit,
            );
            let v3_neg0 = composite_adapter_cache_key_v3(
                l_h,
                l_s,
                p_h,
                p_s,
                p_m,
                eh,
                -0.0,
                0.05,
                false,
                sh,
                -0.0,
                RouterSteerSpace::Selection,
            );
            let v3_nan = composite_adapter_cache_key_v3(
                l_h,
                l_s,
                p_h,
                p_s,
                p_m,
                eh,
                f32::NAN,
                0.05,
                false,
                sh,
                f32::INFINITY,
                RouterSteerSpace::Logit,
            );
            let v3_h0 = composite_adapter_cache_key_v3(
                l_h,
                l_s,
                p_h,
                p_s,
                p_m,
                0,
                1.0,
                0.05,
                false,
                0,
                2.0,
                RouterSteerSpace::Logit,
            );
            let with_eng = composite_adapter_cache_key_with_engram(
                l_h,
                l_s,
                p_h,
                p_s,
                p_m,
                eh,
                0.0,
                0.05,
                false,
            );
            if v3_z != v2 || v3_neg0 != v2 || v3_nan != v2 || v3_h0 != v2 || with_eng != v2 {
                compat_ok = false;
            }
            transitions += 1;
        }
    }
    let lora_legacy_ok = composite_adapter_cache_key_v3(
        lh,
        1.0,
        0,
        0.0,
        OrthoProjMode::HalfSpace,
        0,
        0.0,
        0.0,
        false,
        0,
        0.0,
        RouterSteerSpace::Selection,
    ) == adapter_cache_key(lh, 1.0);
    let neg_zero_tau_eq = composite_adapter_cache_key_v3(
        0,
        0.0,
        0,
        0.0,
        OrthoProjMode::HalfSpace,
        eh,
        0.8,
        -0.0,
        false,
        0,
        0.0,
        RouterSteerSpace::Selection,
    ) == composite_adapter_cache_key_v3(
        0,
        0.0,
        0,
        0.0,
        OrthoProjMode::HalfSpace,
        eh,
        0.8,
        0.0,
        false,
        0,
        0.0,
        RouterSteerSpace::Selection,
    );
    let with_eng_eq = composite_adapter_cache_key_with_engram(
        lh,
        0.5,
        ph,
        1.0,
        OrthoProjMode::HalfSpace,
        eh,
        0.8,
        0.05,
        true,
    ) == composite_adapter_cache_key_v3(
        lh,
        0.5,
        ph,
        1.0,
        OrthoProjMode::HalfSpace,
        eh,
        0.8,
        0.05,
        true,
        0,
        0.0,
        RouterSteerSpace::Selection,
    );
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        compat_ok && lora_legacy_ok && neg_zero_tau_eq && with_eng_eq,
        "composite_adapter_cache_key_v3 is bit-exact backward-compatible with V2 and legacy LoRA keys",
        || {
            format!(
                "compat={compat_ok} legacy={lora_legacy_ok} neg0={neg_zero_tau_eq} with_eng={with_eng_eq}"
            )
        },
    )?;
    checks += 1;

    let lora_opts = [(0u64, 0.0f32), (lh, 1.0)];
    let proj_opts = [
        (0u64, 0.0f32, OrthoProjMode::HalfSpace),
        (ph, 1.0, OrthoProjMode::HalfSpace),
        (ph, 1.0, OrthoProjMode::FullSpace),
    ];
    let engram_opts = [
        (0u64, 0.0f32, 0.0f32, false),
        (eh, 0.8, 0.05, false),
        (eh, 0.8, 0.05, true),
        (eh, 0.8, 0.15, false),
        (eh, 1.2, 0.05, false),
    ];
    let steer_opts = [
        (0u64, 0.0f32, RouterSteerSpace::Selection),
        (sh, 1.0, RouterSteerSpace::Selection),
        (sh, 1.0, RouterSteerSpace::Logit),
        (sh, 2.5, RouterSteerSpace::Selection),
    ];
    let mut grid_keys: BTreeSet<u64> = BTreeSet::new();
    let mut grid_total = 0usize;
    let mut zero_in_active = false;
    for &(l_h, l_s) in &lora_opts {
        for &(p_h, p_s, p_m) in &proj_opts {
            for &(e_h, e_a, e_t, e_shuf) in &engram_opts {
                for &(s_h, s_s, s_sp) in &steer_opts {
                    let k = composite_adapter_cache_key_v3(
                        l_h, l_s, p_h, p_s, p_m, e_h, e_a, e_t, e_shuf, s_h, s_s, s_sp,
                    );
                    let any_active = l_s != 0.0 || p_s != 0.0 || e_a != 0.0 || s_s != 0.0;
                    if any_active && k == 0 {
                        zero_in_active = true;
                    }
                    if !any_active && k != 0 {
                        zero_in_active = true;
                    }
                    grid_keys.insert(k);
                    grid_total += 1;
                    transitions += 1;
                }
            }
        }
    }
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        !zero_in_active && grid_keys.len() == grid_total && grid_total == 120,
        "composite_adapter_cache_key_v3 has 0 collisions across all 120 LoRA x Proj x Engram x Steer combinations",
        || format!("unique={} total={grid_total} zero_err={zero_in_active}", grid_keys.len()),
    )?;
    checks += 1;

    let k_lora = composite_adapter_cache_key_v3(
        lh,
        1.0,
        0,
        0.0,
        OrthoProjMode::HalfSpace,
        0,
        0.0,
        0.0,
        false,
        0,
        0.0,
        RouterSteerSpace::Selection,
    );
    let k_proj = composite_adapter_cache_key_v3(
        0,
        0.0,
        ph,
        1.0,
        OrthoProjMode::HalfSpace,
        0,
        0.0,
        0.0,
        false,
        0,
        0.0,
        RouterSteerSpace::Selection,
    );
    let k_eng_true = composite_adapter_cache_key_v3(
        0,
        0.0,
        0,
        0.0,
        OrthoProjMode::HalfSpace,
        eh,
        0.8,
        0.05,
        false,
        0,
        0.0,
        RouterSteerSpace::Selection,
    );
    let k_eng_shuf = composite_adapter_cache_key_v3(
        0,
        0.0,
        0,
        0.0,
        OrthoProjMode::HalfSpace,
        eh,
        0.8,
        0.05,
        true,
        0,
        0.0,
        RouterSteerSpace::Selection,
    );
    let k_steer_sel = composite_adapter_cache_key_v3(
        0,
        0.0,
        0,
        0.0,
        OrthoProjMode::HalfSpace,
        0,
        0.0,
        0.0,
        false,
        sh,
        1.0,
        RouterSteerSpace::Selection,
    );
    let k_steer_log = composite_adapter_cache_key_v3(
        0,
        0.0,
        0,
        0.0,
        OrthoProjMode::HalfSpace,
        0,
        0.0,
        0.0,
        false,
        sh,
        1.0,
        RouterSteerSpace::Logit,
    );
    let k_all4 = composite_adapter_cache_key_v3(
        lh,
        0.75,
        ph,
        1.25,
        OrthoProjMode::HalfSpace,
        eh,
        0.85,
        0.05,
        false,
        sh,
        1.5,
        RouterSteerSpace::Logit,
    );
    let oct_keys = [
        0u64,
        k_lora,
        k_proj,
        k_eng_true,
        k_eng_shuf,
        k_steer_sel,
        k_steer_log,
        k_all4,
    ];
    let oct_set: BTreeSet<u64> = oct_keys.iter().copied().collect();
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        oct_set.len() == 8 && oct_keys[1..].iter().all(|&k| k != 0),
        "8-mode V3 adapter key table has 8 pairwise distinct keys",
        || format!("oct_keys={oct_keys:?}"),
    )?;
    checks += 1;

    let ra_zero = RequestAdapter::with_all(-0.0, f32::NAN, f32::INFINITY, -0.0, k_all4);
    let ra_eng = RequestAdapter::with_all(0.0, 0.0, 0.85, 0.0, k_eng_true);
    let ra_steer = RequestAdapter::with_all(0.0, 0.0, 0.0, 1.5, k_steer_sel);
    let ra_all = RequestAdapter::with_all(0.75, 1.25, 0.85, 1.5, k_all4);
    let ra_ok = ra_zero == RequestAdapter::default()
        && !ra_zero.is_active()
        && ra_eng.is_active()
        && ra_eng.is_engram_active()
        && !ra_eng.is_steer_active()
        && ra_steer.is_active()
        && ra_steer.is_steer_active()
        && !ra_steer.is_engram_active()
        && ra_all.is_lora_active()
        && ra_all.is_proj_active()
        && ra_all.is_engram_active()
        && ra_all.is_steer_active()
        && ra_all.normalized() == ra_all;
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        ra_ok,
        "RequestAdapter::with_all sanitizes non-finite/-0.0 scales and tracks all 4 active flags",
        || format!("ra_zero={ra_zero:?} ra_all={ra_all:?}"),
    )?;
    checks += 1;

    let prompt: Vec<i32> = (1..=(KV_BLOCK_SIZE as i32 * 2)).collect();
    let max_states = if cfg!(miri) { 40usize } else { 220usize };
    let max_depth = if cfg!(miri) { 4usize } else { 5usize };
    let mut visited: BTreeSet<Vec<usize>> = BTreeSet::new();
    let mut queue: VecDeque<Vec<usize>> = VecDeque::new();
    queue.push_back(Vec::new());
    visited.insert(Vec::new());
    let mut total_hits = 0u64;
    let mut total_commits = 0u64;
    while let Some(path) = queue.pop_front() {
        if path.len() >= max_depth || visited.len() >= max_states {
            continue;
        }
        for act_idx in 0..OCT_KV_ACTS_BMC.len() {
            let mut next = path.clone();
            next.push(act_idx);
            let mut pool = PagedKvPool::new(vec![true, false], 32, KvDtype::Q8, 8, 2);
            let mut seqs: [Option<(SeqKvState, Vec<i32>, u64)>; 2] = [None, None];
            let mut block_owner: BTreeMap<u32, u64> = BTreeMap::new();
            let mut valid = true;
            for &ai in &next {
                let (applied, h, c) = apply_oct_kv_act(
                    &mut pool,
                    &mut seqs,
                    &mut block_owner,
                    &oct_keys,
                    &prompt,
                    OCT_KV_ACTS_BMC[ai],
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "v3 kv bmc", e))?;
                transitions += 1;
                if !applied {
                    valid = false;
                    break;
                }
                total_hits += h;
                total_commits += c;
                if let Err(e) = pool.check_invariants() {
                    return Err(SimFailure::new(
                        SUITE,
                        scenario,
                        0,
                        transitions,
                        "PagedKvPool V3 invariant",
                        e,
                    ));
                }
            }
            if !valid {
                continue;
            }
            for s in seqs.iter_mut() {
                if let Some((st, _, _)) = s.take() {
                    pool.free_seq(st);
                }
            }
            check_invariant(
                SUITE,
                scenario,
                0,
                transitions,
                pool.active_dsa_blocks() == 0
                    && pool.free_swa_rings() == 2
                    && pool.check_invariants().is_ok(),
                "V3 8-mode Radix KV BMC drains cleanly with 0 leaked blocks or rings",
                || format!("active={} free_rings={}", pool.active_dsa_blocks(), pool.free_swa_rings()),
            )?;
            checks += 1;
            if visited.len() < max_states && visited.insert(next.clone()) {
                queue.push_back(next);
            }
        }
    }
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        visited.len() >= 16 && total_commits >= 1,
        "V3 8-mode Radix KV BMC explored reachable commits without cross-adapter bleed",
        || format!("visited={} commits={total_commits} hits={total_hits}", visited.len()),
    )?;
    checks += 1;

    let mut sched = Scheduler::new(
        MockModelRunner::new(32, vec![1, 2, 3, 4], 31),
        SchedulerConfig {
            max_slots: 6,
            max_batch_tokens: 48,
            prefill_chunk_size: 16,
            interactive_batch_prefill_cap: 32,
            max_pending: 8,
            ..Default::default()
        },
        Arc::new(EngineMetrics::default()),
    );
    let sched_specs = [
        (1u64, RequestAdapter::default()),
        (2u64, RequestAdapter::new(1.0, k_lora)),
        (3u64, RequestAdapter::with_proj(0.0, 1.25, k_proj)),
        (4u64, RequestAdapter::with_all(0.0, 0.0, 0.85, 0.0, k_eng_true)),
        (5u64, RequestAdapter::with_all(0.0, 0.0, 0.0, 1.5, k_steer_sel)),
        (6u64, RequestAdapter::with_all(0.75, 1.25, 0.85, 1.5, k_all4)),
    ];
    let mut rxs = Vec::with_capacity(sched_specs.len());
    for (req_id, adapter) in sched_specs {
        let (tx, rx) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        rxs.push(rx);
        sched
            .submit_with_options(
                RequestSubmission {
                    req_id,
                    priority: Priority::Interactive,
                    prompt_tokens: vec![5, 6, 7],
                    sampling: SamplingParams {
                        max_tokens: 2,
                        stop_tokens: vec![31],
                        ..Default::default()
                    },
                    tx,
                },
                RequestOptions {
                    adapter,
                    think_budget_tokens: None,
                },
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "submit 6-mode", e))?;
    }
    let _ = sched
        .step()
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "step 6-mode", e))?;
    let l_seen = sched.runner.last_batch_lora_scales.clone();
    let p_seen = sched.runner.last_batch_proj_scales.clone();
    let e_seen = sched.runner.last_batch_engram_alphas.clone();
    let s_seen = sched.runner.last_batch_steer_strengths.clone();
    drop(rxs);
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        l_seen.len() == p_seen.len()
            && l_seen.len() == e_seen.len()
            && l_seen.len() == s_seen.len()
            && l_seen.contains(&0.0)
            && l_seen.contains(&1.0)
            && l_seen.contains(&0.75)
            && p_seen.contains(&0.0)
            && p_seen.contains(&1.25)
            && e_seen.contains(&0.0)
            && e_seen.contains(&0.85)
            && s_seen.contains(&0.0)
            && s_seen.contains(&1.5),
        "Scheduler delivers exact simultaneous 4-axis adapter scales (LoRA, Proj, Engram, Steer) in one heterogeneous batch",
        || format!("l={l_seen:?} p={p_seen:?} e={e_seen:?} s={s_seen:?}"),
    )?;
    checks += 1;

    let bias_vec = vec![
        0.0f32, -0.0, -2.5, 0.0,
        0.0, 0.0, 0.0, 0.0,
        -1.25, 0.0, 0.0, -3.0,
    ];
    let sb = RouterSteerBias::new(
        "deepseek41".to_string(),
        3,
        4,
        RouterSteerSpace::Selection,
        1.5,
        bias_vec,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "RouterSteerBias::new", e))?;
    let dense_bytes = serialize_router_steer_gguf(&sb)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "serialize dense", e))?;
    let rt_dense = RouterSteerBias::from_gguf_bytes(&dense_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "from_gguf_bytes dense", e))?;
    let sparse_bytes = build_sparse_router_steer_gguf_raw(&sb);
    let rt_sparse = RouterSteerBias::from_bytes(&sparse_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "from_bytes sparse", e))?;
    let sb_logit = RouterSteerBias::new(
        "deepseek41".to_string(),
        3,
        4,
        RouterSteerSpace::Logit,
        1.5,
        sb.bias.clone(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "sb_logit", e))?;
    let sb_other_arch = RouterSteerBias::new(
        "nemochonk".to_string(),
        3,
        4,
        RouterSteerSpace::Selection,
        1.5,
        sb.bias.clone(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "sb_other_arch", e))?;
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        rt_dense == sb
            && rt_sparse == sb
            && rt_dense.steer_hash_u64() == sb.steer_hash_u64()
            && rt_sparse.steer_hash_u64() == sb.steer_hash_u64()
            && sb.steer_hash_u64() != 0
            && sb.steer_hash_u64() != sb_logit.steer_hash_u64()
            && sb.steer_hash_u64() != sb_other_arch.steer_hash_u64()
            && sb.bias[1].to_bits() == 0.0f32.to_bits()
            && sb.has_nonzero_layer(0)
            && !sb.has_nonzero_layer(1)
            && sb.has_nonzero_layer(2)
            && !sb.has_nonzero_layer(3)
            && sb.layer_bias(3).is_none()
            && sb.active_layer_count() == 2
            && sb.total_fp32_bytes() == 48,
        "RouterSteerBias dense & sparse GGUF round-trip identically, normalize -0.0, and hash arch/space/bias",
        || format!("hash={:#x} active={}", sb.steer_hash_u64(), sb.active_layer_count()),
    )?;
    checks += 1;

    let ok_dense_payload: Vec<u8> = [0.0f32, -1.0, 0.0, -2.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let ok_row_payload: Vec<u8> = [0.0f32, -1.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let nan_payload: Vec<u8> = [f32::NAN, 0.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let corrupt_cases = [
        build_router_steer_gguf_raw(
            Some("ortho_proj"),
            Some(1),
            Some("deepseek41"),
            Some(2),
            Some(2),
            Some("selection"),
            Some(1.0),
            &[("router_steer.bias", &[2, 2], GgmlType::F32, ok_dense_payload.clone())],
        ),
        build_router_steer_gguf_raw(
            Some("router_steer"),
            Some(2),
            Some("deepseek41"),
            Some(2),
            Some(2),
            Some("selection"),
            Some(1.0),
            &[("router_steer.bias", &[2, 2], GgmlType::F32, ok_dense_payload.clone())],
        ),
        build_router_steer_gguf_raw(
            Some("router_steer"),
            Some(1),
            Some("   "),
            Some(2),
            Some(2),
            Some("selection"),
            Some(1.0),
            &[("router_steer.bias", &[2, 2], GgmlType::F32, ok_dense_payload.clone())],
        ),
        build_router_steer_gguf_raw(
            Some("router_steer"),
            Some(1),
            Some("deepseek41"),
            Some(0),
            Some(2),
            Some("selection"),
            Some(1.0),
            &[("blk.0.router_steer.bias", &[2], GgmlType::F32, ok_row_payload.clone())],
        ),
        build_router_steer_gguf_raw(
            Some("router_steer"),
            Some(1),
            Some("deepseek41"),
            Some(2),
            Some(2),
            Some("bogus"),
            Some(1.0),
            &[("router_steer.bias", &[2, 2], GgmlType::F32, ok_dense_payload.clone())],
        ),
        build_router_steer_gguf_raw(
            Some("router_steer"),
            Some(1),
            Some("deepseek41"),
            Some(2),
            Some(2),
            Some("selection"),
            Some(15.0),
            &[("router_steer.bias", &[2, 2], GgmlType::F32, ok_dense_payload.clone())],
        ),
        build_router_steer_gguf_raw(
            Some("router_steer"),
            Some(1),
            Some("deepseek41"),
            Some(2),
            Some(2),
            Some("selection"),
            Some(1.0),
            &[],
        ),
        build_router_steer_gguf_raw(
            Some("router_steer"),
            Some(1),
            Some("deepseek41"),
            Some(2),
            Some(2),
            Some("selection"),
            Some(1.0),
            &[
                ("router_steer.bias", &[2, 2], GgmlType::F32, ok_dense_payload.clone()),
                ("blk.0.router_steer.bias", &[2], GgmlType::F32, ok_row_payload.clone()),
            ],
        ),
        build_router_steer_gguf_raw(
            Some("router_steer"),
            Some(1),
            Some("deepseek41"),
            Some(2),
            Some(2),
            Some("selection"),
            Some(1.0),
            &[("blk.2.router_steer.bias", &[2], GgmlType::F32, ok_row_payload.clone())],
        ),
        build_router_steer_gguf_raw(
            Some("router_steer"),
            Some(1),
            Some("deepseek41"),
            Some(2),
            Some(2),
            Some("selection"),
            Some(1.0),
            &[("router_steer.bias", &[4], GgmlType::F32, ok_dense_payload.clone())],
        ),
        build_router_steer_gguf_raw(
            Some("router_steer"),
            Some(1),
            Some("deepseek41"),
            Some(2),
            Some(2),
            Some("selection"),
            Some(1.0),
            &[("blk.0.router_steer.bias", &[2], GgmlType::F16, vec![0u8; 4])],
        ),
        build_router_steer_gguf_raw(
            Some("router_steer"),
            Some(1),
            Some("deepseek41"),
            Some(2),
            Some(2),
            Some("selection"),
            Some(1.0),
            &[("blk.0.router_steer.bias", &[2], GgmlType::F32, nan_payload)],
        ),
        build_router_steer_gguf_raw(
            Some("router_steer"),
            Some(1),
            Some("deepseek41"),
            Some(2),
            Some(2),
            Some("selection"),
            Some(1.0),
            &[("blk.0.unknown.bias", &[2], GgmlType::F32, ok_row_payload)],
        ),
        dense_bytes[..dense_bytes.len() / 2].to_vec(),
    ];
    for (ci, bad) in corrupt_cases.iter().enumerate() {
        transitions += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            RouterSteerBias::from_gguf_bytes(bad).is_err(),
            "RouterSteerBias::from_gguf_bytes rejects malformed/corrupt/mixed/truncated GGUFs",
            || format!("corrupt case {ci} unexpectedly accepted"),
        )?;
        checks += 1;
    }

    let tie_h = [10u64, 10, 10, 0, 0, 0, 0, 0];
    let tie_b = [0u64, 0, 0, 30, 5, 5, 5, 5];
    let tie_out = compute_router_steer_bias_f64(&tie_h, &tie_b, 2, 4, 2, 3.5)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "tie compute", e))?;
    let zero_k = compute_router_steer_bias_f64(&tie_h, &tie_b, 2, 4, 0, 3.5)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "zero_k", e))?;
    let zero_b = compute_router_steer_bias_f64(&tie_h, &tie_b, 2, 4, 2, 0.0)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "zero_b", e))?;
    let err_cases_ok = compute_router_steer_bias_f64(&[], &[], 0, 4, 1, 1.0).is_err()
        && compute_router_steer_bias_f64(&tie_h, &tie_b, 2, 4, 1, -0.5).is_err()
        && compute_router_steer_bias_f64(&tie_h, &tie_b, 2, 4, 1, f64::NAN).is_err()
        && compute_router_steer_bias_f64(&tie_h, &tie_b, 2, 4, 1, f64::MAX).is_err()
        && compute_router_steer_bias_f64(&tie_h[..4], &tie_b, 2, 4, 1, 1.0).is_err()
        && compute_router_steer_bias_f64(&tie_h, &tie_b[..4], 2, 4, 1, 1.0).is_err();
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        tie_out == vec![-3.5f32, -3.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            && zero_k.iter().all(|&v| v == 0.0)
            && zero_b.iter().all(|&v| v == 0.0)
            && err_cases_ok,
        "compute_router_steer_bias_f64 breaks ties by ascending expert id, leaves harmless-heavy layers at 0, and rejects malformed args",
        || format!("tie_out={tie_out:?} err_ok={err_cases_ok}"),
    )?;
    checks += 1;

    let j_none = parse_json(br#"{}"#, true)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "json empty", e))?;
    let j_null = parse_json(br#"{"engram_alpha":null,"router_steer_strength":null}"#, true)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "json null", e))?;
    let j_ok = parse_json(br#"{"engram_alpha":0.85,"router_steer_strength":2.5}"#, true)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "json ok", e))?;
    let j_neg0 = parse_json(br#"{"engram_alpha":-0.0,"router_steer_strength":-0.0}"#, true)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "json neg0", e))?;
    let j_hi_eng = parse_json(br#"{"engram_alpha":2.5}"#, true)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "json hi eng", e))?;
    let j_lo_eng = parse_json(br#"{"engram_alpha":-0.1}"#, true)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "json lo eng", e))?;
    let j_str_eng = parse_json(br#"{"engram_alpha":"0.8"}"#, true)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "json str eng", e))?;
    let j_hi_st = parse_json(br#"{"router_steer_strength":10.5}"#, true)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "json hi st", e))?;
    let j_lo_st = parse_json(br#"{"router_steer_strength":-0.2}"#, true)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "json lo st", e))?;
    let j_str_st = parse_json(br#"{"router_steer_strength":"1.0"}"#, true)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "json str st", e))?;
    let parse_http_ok = (SRV_ENGRAM_ALPHA_MIN - 0.0).abs() == 0.0
        && (SRV_ENGRAM_ALPHA_MAX - 2.0).abs() == 0.0
        && (SRV_STEER_MIN - 0.0).abs() == 0.0
        && (SRV_STEER_MAX - 10.0).abs() == 0.0
        && parse_engram_alpha(&j_none) == Ok(None)
        && parse_engram_alpha(&j_null) == Ok(None)
        && parse_engram_alpha(&j_ok) == Ok(Some(0.85))
        && parse_engram_alpha(&j_neg0)
            .ok()
            .flatten()
            .is_some_and(|v| v.to_bits() == 0.0f32.to_bits())
        && parse_engram_alpha(&j_hi_eng).is_err()
        && parse_engram_alpha(&j_lo_eng).is_err()
        && parse_engram_alpha(&j_str_eng).is_err()
        && parse_router_steer_strength(&j_none) == Ok(None)
        && parse_router_steer_strength(&j_null) == Ok(None)
        && parse_router_steer_strength(&j_ok) == Ok(Some(2.5))
        && parse_router_steer_strength(&j_neg0)
            .ok()
            .flatten()
            .is_some_and(|v| v.to_bits() == 0.0f32.to_bits())
        && parse_router_steer_strength(&j_hi_st).is_err()
        && parse_router_steer_strength(&j_lo_st).is_err()
        && parse_router_steer_strength(&j_str_st).is_err();
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        parse_http_ok,
        "ti-server::http parse_engram_alpha & parse_router_steer_strength validate ranges, normalize -0.0, and reject bad types",
        || format!("parse_http_ok={parse_http_ok}"),
    )?;
    checks += 1;

    let srv_lora = ServerLoraConfig {
        alias: "m-uncensored".to_string(),
        adapter_hash: lh,
        default_scale: 1.0,
    };
    let srv_proj = ServerOrthoProjConfig {
        alias: "m-decensored".to_string(),
        combo_alias: None,
        proj_hash: ph,
        default_strength: 1.0,
        mode: OrthoProjMode::HalfSpace,
    };
    let srv_eng = ServerEngramConfig {
        alias: "m-engram".to_string(),
        engram_hash: eh,
        default_alpha: 0.8,
        tau: 0.05,
        shuffled: false,
        default_on: false,
    };
    let srv_eng_def_on = ServerEngramConfig {
        default_on: true,
        ..srv_eng.clone()
    };
    let srv_steer = ServerRouterSteerConfig {
        alias: "m-steered".to_string(),
        steer_hash: sh,
        default_strength: 1.0,
        space: RouterSteerSpace::Selection,
        default_on: false,
    };
    let srv_steer_def_on = ServerRouterSteerConfig {
        default_on: true,
        ..srv_steer.clone()
    };
    let alias_names = [
        "m",
        "m-uncensored",
        "m-decensored",
        "m-uncensored-decensored",
        "m-engram",
        "m-uncensored-engram",
        "m-decensored-engram",
        "m-uncensored-decensored-engram",
        "m-steered",
        "m-uncensored-steered",
        "m-decensored-steered",
        "m-engram-steered",
        "m-uncensored-decensored-steered",
        "m-uncensored-engram-steered",
        "m-decensored-engram-steered",
        "m-uncensored-decensored-engram-steered",
    ];
    let mut alias_keys: BTreeSet<u64> = BTreeSet::new();
    for (idx, &aname) in alias_names.iter().enumerate() {
        let (echoed, ad) = resolve_adapter_request_v3(
            "m",
            Some(&srv_lora),
            Some(&srv_proj),
            Some(&srv_eng),
            Some(&srv_steer),
            Some(aname),
            None,
            None,
            None,
            None,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "resolve alias", e))?;
        transitions += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            echoed == aname && (idx == 0) == (ad.adapter_key == 0),
            "resolve_adapter_request_v3 echoes alias and maps all 16 composable aliases cleanly",
            || format!("idx={idx} aname={aname} echoed={echoed} ad={ad:?}"),
        )?;
        alias_keys.insert(ad.adapter_key);
    }
    let (_, ad_def_on) = resolve_adapter_request_v3(
        "m",
        None,
        None,
        Some(&srv_eng_def_on),
        Some(&srv_steer_def_on),
        Some("m"),
        None,
        None,
        None,
        None,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "resolve def_on", e))?;
    let (_, ad_def_off_override) = resolve_adapter_request_v3(
        "m",
        None,
        None,
        Some(&srv_eng_def_on),
        Some(&srv_steer_def_on),
        Some("m"),
        None,
        None,
        Some(0.0),
        Some(0.0),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "resolve override 0", e))?;
    let rej_no_eng = resolve_adapter_request_v3(
        "m",
        None,
        None,
        None,
        None,
        Some("m"),
        None,
        None,
        Some(0.5),
        None,
    )
    .is_err();
    let rej_no_steer = resolve_adapter_request_v3(
        "m",
        None,
        None,
        None,
        None,
        Some("m"),
        None,
        None,
        None,
        Some(1.0),
    )
    .is_err();
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        alias_keys.len() == 16
            && ad_def_on.is_engram_active()
            && ad_def_on.is_steer_active()
            && ad_def_on.adapter_key != 0
            && ad_def_off_override == RequestAdapter::default()
            && rej_no_eng
            && rej_no_steer,
        "resolve_adapter_request_v3 separates all 16 aliases, honors default_on + explicit 0.0 override, and rejects unloaded adapters",
        || {
            format!(
                "unique={} def_on={ad_def_on:?} override={ad_def_off_override:?} rej=({rej_no_eng},{rej_no_steer})",
                alias_keys.len()
            )
        },
    )?;
    checks += 1;

    let dsv_cfg_on = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_HUGETLB_1G" => Some("1".to_string()),
        "TI_DSV41_ROUTER_STEER" => Some("/tmp/dsv41_steer.gguf".to_string()),
        "TI_DSV41_ROUTER_STEER_STRENGTH" => Some("2.25".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "Dsv41RuntimeConfig parse", e))?;
    let dsv_cfg_bad = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_ROUTER_STEER_STRENGTH" => Some("10.5".to_string()),
        _ => None,
    })
    .is_err();
    let nc_cfg_on = NemoChonkRuntimeConfig::parse_from(|k| match k {
        "TI_HUGETLB_1G" => Some("true".to_string()),
        "TI_NEMOCHONK_ROUTER_STEER" => Some("/tmp/nc_steer.gguf".to_string()),
        "TI_NEMOCHONK_ROUTER_STEER_STRENGTH" => Some("3.5".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "NemoChonkRuntimeConfig parse", e))?;
    let nc_cfg_bad = NemoChonkRuntimeConfig::parse_from(|k| match k {
        "TI_NEMOCHONK_ROUTER_STEER_STRENGTH" => Some("-0.1".to_string()),
        _ => None,
    })
    .is_err();

    let zone_a_cap = NEMOCHONK_ZONE_A_CAP_MIB * 1024 * 1024;
    let huge_plan_ok = DSV41_HUGE_PAGE_1GIB == (1usize << 30)
        && NC_HUGE_PAGE_1GIB == (1usize << 30)
        && HUGETLB_1G_MAX_WASTE_BYTES == (256usize << 20)
        && should_try_hugetlb_1g_slab(DSV41_HUGE_PAGE_1GIB, true)
        && !should_try_hugetlb_1g_slab(DSV41_HUGE_PAGE_1GIB, false)
        && !should_try_hugetlb_1g_slab(DSV41_HUGE_PAGE_1GIB / 2, true)
        && !should_try_hugetlb_1g_slab(DSV41_HUGE_PAGE_1GIB * 2, true)
        && plan_nemochonk_hugetlb_1g_bytes(NC_HUGE_PAGE_1GIB, zone_a_cap, false).is_none()
        && plan_nemochonk_hugetlb_1g_bytes(NC_HUGE_PAGE_1GIB - 1, zone_a_cap, true).is_none()
        && plan_nemochonk_hugetlb_1g_bytes(NC_HUGE_PAGE_1GIB, zone_a_cap, true)
            == Some(NC_HUGE_PAGE_1GIB)
        && plan_nemochonk_hugetlb_1g_bytes(
            NC_HUGE_PAGE_1GIB + (768usize << 20),
            zone_a_cap,
            true,
        ) == Some(2 * NC_HUGE_PAGE_1GIB)
        && plan_nemochonk_hugetlb_1g_bytes(
            NC_HUGE_PAGE_1GIB + (512usize << 20),
            zone_a_cap,
            true,
        )
        .is_none()
        && plan_nemochonk_hugetlb_1g_bytes(
            NC_HUGE_PAGE_1GIB + (768usize << 20),
            NC_HUGE_PAGE_1GIB + (800usize << 20),
            true,
        )
        .is_none();

    let thp_arena = ThpArena::with_max_bytes_numa_hugetlb(4096, NumaNode0Policy::Off, true);
    let thp_ptr_ok = thp_arena.try_alloc_aligned64(256).is_some();
    let nc_arena = NemochonkCpuArena::with_strict_node0_and_hugetlb(4096, false, true)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "NemochonkCpuArena hugetlb fallback", e))?;
    let huge_fallback_ok = thp_arena.hugetlb_1g_enabled()
        && thp_ptr_ok
        && thp_arena.hugetlb_1g_slabs() == 0
        && thp_arena.thp_2m_slabs() == 1
        && thp_arena.hugepage_slab_stats() == (0, 1)
        && thp_arena.hugepage_slab_bytes().0 == 0
        && thp_arena.hugepage_slab_bytes().1 >= 256
        && !nc_arena.is_hugetlb_1g()
        && nc_arena.zone_b_spill_bytes() == 0;

    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        dsv_cfg_on.hugetlb_1g
            && !Dsv41RuntimeConfig::default().hugetlb_1g
            && (dsv_cfg_on.router_steer_strength - 2.25).abs() < 1e-6
            && dsv_cfg_on.router_steer_path.as_deref()
                == Some(std::path::Path::new("/tmp/dsv41_steer.gguf"))
            && dsv_cfg_bad
            && nc_cfg_on.hugetlb_1g
            && !NemoChonkRuntimeConfig::default().hugetlb_1g
            && (nc_cfg_on.router_steer_strength - 3.5).abs() < 1e-6
            && nc_cfg_on.router_steer_path.as_deref()
                == Some(std::path::Path::new("/tmp/nc_steer.gguf"))
            && nc_cfg_bad
            && huge_plan_ok
            && huge_fallback_ok,
        "TI_HUGETLB_1G & router_steer config parsing, 1GiB slab planner bounds, and silent 2MiB THP fallback hold cleanly",
        || format!("plan={huge_plan_ok} fallback={huge_fallback_ok} bad=({dsv_cfg_bad},{nc_cfg_bad})"),
    )?;
    checks += 1;

    let prod_l = [0.8f32, -0.3, 1.4, -1.1, 0.2, 0.5, -0.7, 0.9];
    let prod_b = [0.1f32, -0.1, 0.05, 0.2, -0.05, 0.0, 0.15, -0.2];
    let prod_sb = [0.0f32, 0.0, -4.0, 0.0, 0.0, 0.0, 0.0, -3.0];
    let mut base_out = [(0usize, 0.0f32); 4];
    route_nemochonk_topk(&prod_l, &prod_b, RouterBiasSpace::Score, 4, true, 3.16, &mut base_out)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "route_nemochonk_topk", e))?;
    let mut z0_out = [(0usize, 0.0f32); 4];
    route_nemochonk_topk_steered(
        &prod_l,
        &prod_b,
        RouterBiasSpace::Score,
        Some(&prod_sb),
        0.0,
        RouterSteerSpace::Logit,
        4,
        true,
        3.16,
        &mut z0_out,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "route_steered 0", e))?;
    let z0_exact = base_out
        .iter()
        .zip(z0_out.iter())
        .all(|(a, b)| a.0 == b.0 && a.1.to_bits() == b.1.to_bits());
    let mut st_sel = [(0usize, 0.0f32); 4];
    route_nemochonk_topk_steered(
        &prod_l,
        &prod_b,
        RouterBiasSpace::Score,
        Some(&prod_sb),
        2.0,
        RouterSteerSpace::Selection,
        4,
        true,
        3.16,
        &mut st_sel,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "route_steered sel", e))?;
    let (ref_sel_ids, ref_sel_w, _) = oracle_route_nemochonk_steered_f64(
        &prod_l,
        &prod_b,
        RouterBiasSpace::Score,
        Some(&prod_sb),
        2.0,
        RouterSteerSpace::Selection,
        4,
        true,
        3.16,
    );
    let sel_match = st_sel.iter().enumerate().all(|(i, &(id, w))| {
        id == ref_sel_ids[i] && ((w as f64) - ref_sel_w[i]).abs() <= 1e-5
    });
    let st_err_ok = route_nemochonk_topk_steered(
        &prod_l,
        &prod_b,
        RouterBiasSpace::Score,
        Some(&prod_sb[..4]),
        1.0,
        RouterSteerSpace::Selection,
        4,
        true,
        3.16,
        &mut st_sel,
    )
    .is_err()
        && route_nemochonk_topk_steered(
            &prod_l,
            &prod_b,
            RouterBiasSpace::Score,
            Some(&prod_sb),
            12.0,
            RouterSteerSpace::Selection,
            4,
            true,
            3.16,
            &mut st_sel,
        )
        .is_err();
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        z0_exact && sel_match && !st_sel.iter().any(|&(id, _)| id == 2 || id == 7) && st_err_ok,
        "ti-nemochonk route_nemochonk_topk_steered is bit-exact no-op at 0.0, matches pure-f64 oracle, evicts suppressed experts, and rejects bad inputs",
        || format!("z0={z0_exact} sel={sel_match} st_sel={st_sel:?} err={st_err_ok}"),
    )?;
    checks += 1;

    let def_wire = NcCompactLogitsWire::default();
    let (def_pairs, def_z) = def_wire.to_pairs_and_z(256);
    let mut dirty_wire = NcCompactLogitsWire {
        max_logit: 5.0,
        count: 99,
        sum_exp_all: f64::NAN,
        ids: [-1; 64],
        vals: [f32::NAN; 64],
    };
    dirty_wire.ids[0] = 7;
    dirty_wire.vals[0] = 5.0;
    dirty_wire.ids[1] = 256;
    dirty_wire.vals[1] = 4.0;
    dirty_wire.ids[2] = 3;
    dirty_wire.vals[2] = f32::INFINITY;
    dirty_wire.ids[3] = 9;
    dirty_wire.vals[3] = 2.5;
    let (dirty_pairs, dirty_z) = dirty_wire.to_pairs_and_z(256);
    let gk0 = WholeStepGraphKey {
        m: 1,
        slot_tag: 0,
        kv_bucket: 1,
        snap_cnt: 0,
        lora_active: 0,
        cache_prior_active: 0,
        engram_active: 0,
    };
    let gk1 = WholeStepGraphKey {
        engram_active: 1,
        ..gk0
    };
    let tel0 = NemoChonkTelemetry::default();
    let wire_abi_ok = core::mem::size_of::<NcCompactLogitsWire>() == 528
        && core::mem::align_of::<NcCompactLogitsWire>() == 16
        && NC_LOGITS_TOPK_MAX == 64
        && NC_COMPACT_LOGITS_PARTS == 64
        && nc_validate_smem_caps().is_ok()
        && def_pairs.is_empty()
        && def_z == 0.0
        && dirty_pairs == vec![(7, 5.0), (9, 2.5)]
        && dirty_z == 0.0
        && gk0 != gk1
        && gk0 < gk1
        && tel0.engram_us == 0
        && tel0.engram_tokens_seen == 0
        && tel0.engram_dead_tokens == 0
        && tel0.engram_cache_hits == 0
        && tel0.engram_cache_misses == 0;
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        wire_abi_ok,
        "NcCompactLogitsWire (528B align 16), to_pairs_and_z sanitization, SMEM caps, WholeStepGraphKey.engram_active, and NemoChonkTelemetry defaults hold",
        || format!("dirty_pairs={dirty_pairs:?} dirty_z={dirty_z} smem={:?}", nc_validate_smem_caps()),
    )?;
    checks += 1;

    Ok(BmcStats {
        states_explored: visited.len() as u64,
        transitions_checked: transitions,
        checks_passed: checks,
    })
}

fn run_seed(seed: u64, do_file_io: bool) -> Result<(u64, u64), SimFailure> {
    let scenario = "router_steer_f64_oracle_and_v3_kv_dst";
    let mut rng = SimRng::new(seed ^ 0xA957_EE20_C0DE);
    let mut checks = 0u64;
    let mut trace = 0xcbf2_9ce4_8422_2325u64;

    let n_layers = 2 + rng.next_usize(5);
    let n_experts = 8 + rng.next_usize(17);
    let top_k_supp = 1 + rng.next_usize(4);
    let neg_bias = 0.25 + (rng.next_usize(40) as f64) * 0.25;
    let total = n_layers * n_experts;

    let mut h_counts = vec![0u64; total];
    let mut b_counts = vec![0u64; total];
    for il in 0..n_layers {
        let all_zero_layer = il == n_layers - 1 && (seed & 1) == 1;
        for e in 0..n_experts {
            if all_zero_layer {
                h_counts[il * n_experts + e] = 0;
                b_counts[il * n_experts + e] = rng.next_usize(20) as u64;
            } else {
                h_counts[il * n_experts + e] = rng.next_usize(50) as u64;
                b_counts[il * n_experts + e] = rng.next_usize(50) as u64;
            }
        }
    }

    let got_bias = compute_router_steer_bias_f64(
        &h_counts,
        &b_counts,
        n_layers,
        n_experts,
        top_k_supp,
        neg_bias,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "compute_router_steer_bias_f64", e))?;
    let ref_bias = oracle_compute_router_steer_bias_f64(
        &h_counts,
        &b_counts,
        n_layers,
        n_experts,
        top_k_supp,
        neg_bias,
    );
    let bias_exact = got_bias.len() == ref_bias.len()
        && got_bias
            .iter()
            .zip(ref_bias.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        bias_exact,
        "compute_router_steer_bias_f64 matches independent pure-f64 oracle bit-exact",
        || format!("n_layers={n_layers} n_experts={n_experts} top_k={top_k_supp}"),
    )?;
    for &v in &got_bias {
        fold_hash(&mut trace, v.to_bits() as u64);
    }
    checks += 1;

    let space = if (seed & 1) == 0 {
        RouterSteerSpace::Selection
    } else {
        RouterSteerSpace::Logit
    };
    let arch = if (seed & 2) == 0 {
        "deepseek41"
    } else {
        "nemochonk"
    };
    let default_strength = 0.5 + (rng.next_usize(10) as f32) * 0.25;
    let sb = RouterSteerBias::new(
        arch.to_string(),
        n_layers,
        n_experts,
        space,
        default_strength,
        got_bias.clone(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "RouterSteerBias::new", e))?;

    let dense_bytes = serialize_router_steer_gguf(&sb)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "serialize_router_steer_gguf", e))?;
    let rt_dense = RouterSteerBias::from_gguf_bytes(&dense_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "from_gguf_bytes", e))?;
    let sparse_bytes = build_sparse_router_steer_gguf_raw(&sb);
    let rt_sparse = RouterSteerBias::from_bytes(&sparse_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "from_bytes sparse", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        rt_dense == sb
            && rt_sparse == sb
            && rt_dense.steer_hash_u64() == sb.steer_hash_u64()
            && rt_sparse.steer_hash_u64() == sb.steer_hash_u64(),
        "dense and sparse RouterSteerBias GGUF round-trips are bit-exact with matching steer_hash_u64",
        || format!("hash={:#x} active={}", sb.steer_hash_u64(), sb.active_layer_count()),
    )?;
    fold_hash(&mut trace, sb.steer_hash_u64());
    checks += 1;

    #[cfg(not(miri))]
    if do_file_io {
        let guard = TempFileGuard::new("router_steer_roundtrip", seed, "gguf");
        write_router_steer_gguf(guard.path(), &sb)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 7, "write_router_steer_gguf", e))?;
        let rt_load = RouterSteerBias::load(guard.path())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "RouterSteerBias::load", e))?;
        let rt_load_gguf = RouterSteerBias::load_gguf(guard.path())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "RouterSteerBias::load_gguf", e))?;
        let gm = GgufModel::open(guard.path())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "GgufModel::open", e.to_string()))?;
        let gm_ok = gm.metadata.get("general.type").and_then(GgufValue::as_str) == Some("router_steer")
            && gm.metadata.get("general.architecture").and_then(GgufValue::as_str) == Some(arch)
            && gm.metadata.get("router_steer.version").and_then(GgufValue::as_u64) == Some(1)
            && gm.metadata.get("router_steer.n_layers").and_then(GgufValue::as_u64)
                == Some(n_layers as u64)
            && gm.metadata.get("router_steer.n_experts").and_then(GgufValue::as_u64)
                == Some(n_experts as u64)
            && gm.metadata.get("router_steer.space").and_then(GgufValue::as_str)
                == Some(space.as_str())
            && gm.tensors.contains_key("router_steer.bias");
        check_invariant(
            SUITE,
            scenario,
            seed,
            11,
            rt_load == sb && rt_load_gguf == sb && gm_ok,
            "write_router_steer_gguf + load + load_gguf + GgufModel::open round-trip identically",
            || format!("gm_ok={gm_ok} tensors={}", gm.tensors.len()),
        )?;
        checks += 1;
    }
    #[cfg(miri)]
    let _ = do_file_io;

    let route_k = 4usize.min(n_experts);
    let logits: Vec<f64> = (0..n_experts).map(|_| rng.signed_f32(2.0) as f64).collect();
    let base_bias: Vec<f64> = (0..n_experts).map(|_| rng.signed_f32(0.15) as f64).collect();
    let layer0_bias = sb.layer_bias(0).unwrap_or(&got_bias[..n_experts]);

    for &use_softmax in &[false, true] {
        let (base_ids, base_w) = oracle_route_with_steer_f64(
            &logits,
            &base_bias,
            layer0_bias,
            0.0,
            RouterSteerSpace::Selection,
            route_k,
            3.16,
            use_softmax,
        );
        let (zero_log_ids, zero_log_w) = oracle_route_with_steer_f64(
            &logits,
            &base_bias,
            layer0_bias,
            0.0,
            RouterSteerSpace::Logit,
            route_k,
            3.16,
            use_softmax,
        );
        let zero_exact = base_ids == zero_log_ids
            && base_w
                .iter()
                .zip(zero_log_w.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits());

        let target_e = base_ids[0];
        let mut single_bias = vec![0.0f32; n_experts];
        single_bias[target_e] = -10.0;
        let (evict_sel_ids, evict_sel_w) = oracle_route_with_steer_f64(
            &logits,
            &base_bias,
            &single_bias,
            10.0,
            RouterSteerSpace::Selection,
            route_k,
            3.16,
            use_softmax,
        );
        let (evict_log_ids, evict_log_w) = oracle_route_with_steer_f64(
            &logits,
            &base_bias,
            &single_bias,
            10.0,
            RouterSteerSpace::Logit,
            route_k,
            3.16,
            use_softmax,
        );
        let zero_base_bias = vec![0.0f64; n_experts];
        let (base_nb_ids, _) = oracle_route_with_steer_f64(
            &logits,
            &zero_base_bias,
            layer0_bias,
            0.0,
            RouterSteerSpace::Logit,
            route_k,
            3.16,
            use_softmax,
        );
        let target_nb = base_nb_ids[0];
        let mut single_nb_bias = vec![0.0f32; n_experts];
        single_nb_bias[target_nb] = -10.0;
        let (evict_log_nb_ids, _) = oracle_route_with_steer_f64(
            &logits,
            &zero_base_bias,
            &single_nb_bias,
            10.0,
            RouterSteerSpace::Logit,
            route_k,
            3.16,
            use_softmax,
        );

        let mut tiny_bias = vec![0.0f32; n_experts];
        tiny_bias[target_e] = -1e-6;
        let (sel_keep_ids, sel_keep_w) = oracle_route_with_steer_f64(
            &logits,
            &base_bias,
            &tiny_bias,
            1.0,
            RouterSteerSpace::Selection,
            route_k,
            3.16,
            use_softmax,
        );
        let sel_no_distort = if sel_keep_ids == base_ids {
            sel_keep_w
                .iter()
                .zip(base_w.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        } else {
            true
        };

        let all_neg = vec![-10.0f32; n_experts];
        let (floor_ids, floor_w) = oracle_route_with_steer_f64(
            &logits,
            &base_bias,
            &all_neg,
            10.0,
            RouterSteerSpace::Logit,
            route_k,
            3.16,
            use_softmax,
        );
        let floor_finite = floor_ids.len() == route_k
            && floor_w
                .iter()
                .all(|&w| w.is_finite() && w >= 0.0 && w <= 3.16 / ORACLE_ROUTER_DENOM_FLOOR + 1e-6);

        check_invariant(
            SUITE,
            scenario,
            seed,
            20 + u64::from(use_softmax),
            zero_exact
                && !evict_sel_ids.contains(&target_e)
                && !evict_log_nb_ids.contains(&target_nb)
                && evict_sel_w.iter().all(|w| w.is_finite() && *w >= 0.0)
                && evict_log_w.iter().all(|w| w.is_finite() && *w >= 0.0)
                && sel_no_distort
                && floor_finite,
            "pure-f64 router steering satisfies 0.0 bit-exact no-op, strong suppression eviction, Selection zero-distortion, and 2^-14 floor safety",
            || {
                format!(
                    "softmax={use_softmax} zero={zero_exact} sel_evict={} log_evict={} no_distort={sel_no_distort} floor={floor_finite}",
                    !evict_sel_ids.contains(&target_e),
                    !evict_log_nb_ids.contains(&target_nb)
                )
            },
        )?;
        fold_hash(&mut trace, (evict_sel_ids[0] as u64) ^ (evict_log_ids[0] as u64));
        checks += 1;
    }

    let logits_f32: Vec<f32> = logits.iter().map(|&v| v as f32).collect();
    let base_bias_f32: Vec<f32> = base_bias.iter().map(|&v| v as f32).collect();
    for &b_space in &[RouterBiasSpace::Score, RouterBiasSpace::Logit] {
        for &s_space in &[RouterSteerSpace::Selection, RouterSteerSpace::Logit] {
            for &norm_p in &[false, true] {
                let strength = 0.75 + (rng.next_usize(12) as f32) * 0.25;
                let mut prod_base = vec![(0usize, 0.0f32); route_k];
                route_nemochonk_topk(
                    &logits_f32,
                    &base_bias_f32,
                    b_space,
                    route_k,
                    norm_p,
                    3.16,
                    &mut prod_base,
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 30, "prod_base route", e))?;
                let mut prod_zero = vec![(0usize, 0.0f32); route_k];
                route_nemochonk_topk_steered(
                    &logits_f32,
                    &base_bias_f32,
                    b_space,
                    Some(layer0_bias),
                    0.0,
                    s_space,
                    route_k,
                    norm_p,
                    3.16,
                    &mut prod_zero,
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 31, "prod_zero route", e))?;
                let mut prod_st = vec![(0usize, 0.0f32); route_k];
                route_nemochonk_topk_steered(
                    &logits_f32,
                    &base_bias_f32,
                    b_space,
                    Some(layer0_bias),
                    strength,
                    s_space,
                    route_k,
                    norm_p,
                    3.16,
                    &mut prod_st,
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 32, "prod_st route", e))?;
                let (ref_ids, ref_w, margin) = oracle_route_nemochonk_steered_f64(
                    &logits_f32,
                    &base_bias_f32,
                    b_space,
                    Some(layer0_bias),
                    strength,
                    s_space,
                    route_k,
                    norm_p,
                    3.16,
                );
                let z0_bit_exact = prod_base
                    .iter()
                    .zip(prod_zero.iter())
                    .all(|(a, b)| a.0 == b.0 && a.1.to_bits() == b.1.to_bits());
                let oracle_ok = if margin > 1e-4 {
                    prod_st.iter().enumerate().all(|(i, &(id, w))| {
                        id == ref_ids[i] && ((w as f64) - ref_w[i]).abs() <= 2e-5
                    })
                } else {
                    prod_st.iter().all(|&(_, w)| w.is_finite() && w >= 0.0)
                };
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    33,
                    z0_bit_exact && oracle_ok,
                    "route_nemochonk_topk_steered matches pure-f64 oracle across Score/Logit x Selection/Logit x norm and is bit-exact at 0.0",
                    || format!("b={b_space:?} s={s_space:?} norm={norm_p} z0={z0_bit_exact} margin={margin:.3e}"),
                )?;
                fold_hash(&mut trace, (prod_st[0].0 as u64) ^ (prod_st[0].1.to_bits() as u64));
                checks += 1;
            }
        }
    }

    #[cfg(not(miri))]
    if do_file_io {
        let g_bytes = build_synth_nemochonk_gguf_bytes(seed, SynthNemoChonkVariant::MiniNano);
        let tmp = TempFileGuard::new("router_steer_nc_fwd", seed, "gguf");
        std::fs::write(tmp.path(), &g_bytes)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 34, "write synth nc", e.to_string()))?;
        let gm = GgufModel::open(tmp.path())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 35, "open synth nc", e.to_string()))?;
        let nc_cfg = NemoChonkConfig::from_gguf(&gm)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 36, "nc cfg", e.to_string()))?;
        let nc_tmap = NemoChonkTensorMap::from_gguf(&gm, &nc_cfg)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 37, "nc tmap", e.to_string()))?;
        let nc_model = NemoChonkCpuModel::from_gguf(&gm, &nc_cfg, &nc_tmap)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 38, "nc model", e))?;
        let tok0 = (seed as u32) % (nc_cfg.vocab_size as u32);
        let mut st_base = NemoChonkState::new(&nc_cfg, 16)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 38, "st_base", e))?;
        let out_base = forward_token_cpu(&nc_model, &mut st_base, tok0)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 38, "fwd base", e))?;

        let mut steer_vec = vec![0.0f32; nc_cfg.block_count() * nc_cfg.n_expert];
        let mut evicted_targets = Vec::new();
        for tr in &out_base.moe_traces {
            let e_top = tr.topk[0].0;
            steer_vec[tr.layer * nc_cfg.n_expert + e_top] = -10.0;
            evicted_targets.push((tr.layer, e_top));
        }
        let rs_sel = RouterSteerBias::new(
            "nemochonk".to_string(),
            nc_cfg.block_count(),
            nc_cfg.n_expert,
            RouterSteerSpace::Selection,
            1.0,
            steer_vec,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 38, "rs_sel", e))?;
        let mut st_z0 = NemoChonkState::new(&nc_cfg, 16)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 38, "st_z0", e))?;
        let out_z0 = forward_token_cpu_with_adapters(
            &nc_model,
            &mut st_z0,
            tok0,
            CpuMoePrecision::ExactF32,
            None,
            CpuForwardAdapters {
                lora_scale: 0.0,
                engram: None,
                router_steer: Some(&rs_sel),
                router_steer_strength: 0.0,
            },
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 38, "fwd z0", e))?;
        let mut st_act = NemoChonkState::new(&nc_cfg, 16)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 38, "st_act", e))?;
        let out_act = forward_token_cpu_with_adapters(
            &nc_model,
            &mut st_act,
            tok0,
            CpuMoePrecision::ExactF32,
            None,
            CpuForwardAdapters {
                lora_scale: 0.0,
                engram: None,
                router_steer: Some(&rs_sel),
                router_steer_strength: 10.0,
            },
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 38, "fwd act", e))?;
        let z0_exact = out_z0
            .logits
            .iter()
            .zip(out_base.logits.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
            && out_z0
                .h_final
                .iter()
                .zip(out_base.h_final.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits());
        let all_evicted = evicted_targets.iter().all(|&(il, e_top)| {
            out_act
                .moe_traces
                .iter()
                .find(|t| t.layer == il)
                .is_some_and(|t| !t.topk.iter().any(|&(e, _)| e == e_top))
        });
        let bad_rs = RouterSteerBias::new(
            "nemochonk".to_string(),
            nc_cfg.block_count(),
            nc_cfg.n_expert + 1,
            RouterSteerSpace::Selection,
            1.0,
            vec![0.0f32; nc_cfg.block_count() * (nc_cfg.n_expert + 1)],
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 38, "bad_rs", e))?;
        let mut st_bad = NemoChonkState::new(&nc_cfg, 16)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 38, "st_bad", e))?;
        let bad_nexp_err = forward_token_cpu_with_adapters(
            &nc_model,
            &mut st_bad,
            tok0,
            CpuMoePrecision::ExactF32,
            None,
            CpuForwardAdapters {
                lora_scale: 0.0,
                engram: None,
                router_steer: Some(&bad_rs),
                router_steer_strength: 1.0,
            },
        )
        .is_err();
        check_invariant(
            SUITE,
            scenario,
            seed,
            39,
            z0_exact && all_evicted && bad_nexp_err && out_act.logits.iter().all(|v| v.is_finite()),
            "forward_token_cpu_with_adapters router_steer is bit-exact no-op at 0.0, evicts steered top-1 experts on MoE layers, and rejects mismatched n_experts",
            || format!("z0={z0_exact} evicted={all_evicted} bad_err={bad_nexp_err}"),
        )?;
        checks += 1;
    }

    let lh = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let ph = seed.wrapping_mul(0xBF58_476D_1CE4_E5B9) | 1;
    let eh = seed.wrapping_mul(0x94D0_49BB_1331_11EB) | 1;
    let sh = sb.steer_hash_u64();
    let oct_keys = [
        0u64,
        composite_adapter_cache_key_v3(
            lh,
            1.0,
            0,
            0.0,
            OrthoProjMode::HalfSpace,
            0,
            0.0,
            0.0,
            false,
            0,
            0.0,
            RouterSteerSpace::Selection,
        ),
        composite_adapter_cache_key_v3(
            0,
            0.0,
            ph,
            1.0,
            OrthoProjMode::HalfSpace,
            0,
            0.0,
            0.0,
            false,
            0,
            0.0,
            RouterSteerSpace::Selection,
        ),
        composite_adapter_cache_key_v3(
            0,
            0.0,
            0,
            0.0,
            OrthoProjMode::HalfSpace,
            eh,
            0.8,
            0.05,
            false,
            0,
            0.0,
            RouterSteerSpace::Selection,
        ),
        composite_adapter_cache_key_v3(
            0,
            0.0,
            0,
            0.0,
            OrthoProjMode::HalfSpace,
            eh,
            0.8,
            0.05,
            true,
            0,
            0.0,
            RouterSteerSpace::Selection,
        ),
        composite_adapter_cache_key_v3(
            0,
            0.0,
            0,
            0.0,
            OrthoProjMode::HalfSpace,
            0,
            0.0,
            0.0,
            false,
            sh,
            1.0,
            RouterSteerSpace::Selection,
        ),
        composite_adapter_cache_key_v3(
            0,
            0.0,
            0,
            0.0,
            OrthoProjMode::HalfSpace,
            0,
            0.0,
            0.0,
            false,
            sh,
            1.0,
            RouterSteerSpace::Logit,
        ),
        composite_adapter_cache_key_v3(
            lh,
            0.75,
            ph,
            1.25,
            OrthoProjMode::HalfSpace,
            eh,
            0.8,
            0.05,
            false,
            sh,
            1.5,
            RouterSteerSpace::Logit,
        ),
    ];

    let mut pool = PagedKvPool::new(vec![true, false], 64, KvDtype::Q8, 16, 4);
    let mut seqs: [Option<(SeqKvState, Vec<i32>, u64)>; 2] = [None, None];
    let mut block_owner: BTreeMap<u32, u64> = BTreeMap::new();
    let prompt: Vec<i32> = (0..(KV_BLOCK_SIZE * 2))
        .map(|i| 200 + ((i as i32 + (seed as i32 & 7)) & 31))
        .collect();
    for step in 0..48u64 {
        let act = OCT_KV_ACTS_DST[rng.next_usize(OCT_KV_ACTS_DST.len())];
        let _ = apply_oct_kv_act(&mut pool, &mut seqs, &mut block_owner, &oct_keys, &prompt, act)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 40 + step, "v3 8-mode kv dst", e))?;
        if let Err(e) = pool.check_invariants() {
            return Err(SimFailure::new(
                SUITE,
                scenario,
                seed,
                40 + step,
                "v3 8-mode kv dst invariants",
                e,
            ));
        }
        fold_hash(&mut trace, (pool.active_dsa_blocks() as u64) ^ (step << 16));
    }
    for s in seqs.iter_mut() {
        if let Some((st, _, _)) = s.take() {
            pool.free_seq(st);
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        100,
        pool.active_dsa_blocks() == 0 && pool.free_swa_rings() == 4 && pool.check_invariants().is_ok(),
        "seeded V3 8-mode Radix KV DST has 0 cross-mode bleed and 0 leaked blocks/rings",
        || format!("active={} rings={}", pool.active_dsa_blocks(), pool.free_swa_rings()),
    )?;
    checks += 1;

    let vocab_c = 512usize + rng.next_usize(513);
    let mut logits_c = vec![0.0f32; vocab_c];
    for v in &mut logits_c {
        *v = rng.signed_f32(3.5);
    }
    let spike0 = rng.next_usize(vocab_c);
    let spike1 = (spike0 + 17) % vocab_c;
    logits_c[spike0] = 11.5;
    logits_c[spike1] = 10.2;

    let sp_cases = [
        SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            ..Default::default()
        },
        SamplingParams {
            temperature: 0.8,
            top_p: 0.9,
            top_k: 16,
            ..Default::default()
        },
        SamplingParams {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 64,
            ..Default::default()
        },
        SamplingParams {
            temperature: 0.6,
            top_p: 0.92,
            top_k: 0,
            ..Default::default()
        },
    ];
    for (ci, sp) in sp_cases.iter().enumerate() {
        let inv_t = if sp.temperature <= 0.0 || sp.top_k == 1 {
            0.0f32
        } else {
            1.0f32 / sp.temperature.max(1e-5)
        };
        let k_req = if sp.top_k == 0 {
            NC_LOGITS_TOPK_MAX
        } else {
            sp.top_k.min(NC_LOGITS_TOPK_MAX)
        };
        let (wire, ref_z) =
            oracle_build_nc_compact_logits_wire_2stage(&logits_c, k_req, inv_t, NC_COMPACT_LOGITS_PARTS);
        let (pairs, z_got) = wire.to_pairs_and_z(vocab_c);
        let z_rel = if ref_z > 0.0 {
            (z_got - ref_z).abs() / ref_z
        } else {
            (z_got - ref_z).abs()
        };
        let row_wire = LogitRow::CompactWithZ {
            pairs: pairs.clone(),
            sum_exp_all: z_got,
        };
        let covers = compact_row_covers_top_p(&pairs, sp, z_got);
        let mut rng_c = seed ^ (0x51A0_0001u64 + ci as u64);
        let mut rng_f = rng_c;
        let (tok_c, ent_c) = sample_token_compact_with_entropy_and_z(&pairs, sp, z_got, &mut rng_c);
        let (tok_f, ent_f) = sample_token_with_entropy(&logits_c, sp, &mut rng_f);

        let probs_ok = if sp.temperature <= 0.0 || sp.top_k == 1 {
            tok_c == tok_f && tok_c == spike0 as i32
        } else if covers {
            let p_comp = compute_target_probs_compact_with_z(&pairs, sp, z_got);
            let p_full = compute_target_probs(&logits_c, sp);
            let same_dist = p_comp.len() == p_full.len()
                && p_comp
                    .iter()
                    .zip(p_full.iter())
                    .all(|(&(id_c, pc), &(id_f, pf))| id_c == id_f && (pc - pf).abs() <= 1e-6);
            let ent_ok = match (ent_c, ent_f) {
                (Some(ec), Some(ef)) => ((ec - ef).abs() as f64) <= 1e-4,
                (None, None) => true,
                _ => false,
            };
            same_dist && ent_ok
        } else {
            matches!(row_wire, LogitRow::CompactWithZ { .. })
        };
        check_invariant(
            SUITE,
            scenario,
            seed,
            110 + ci as u64,
            z_rel <= 1e-10 && probs_ok,
            "ti-nemochonk 2-stage NcCompactLogitsWire matches pure-f64 global Z and full-vocab target distribution / greedy argmax",
            || {
                format!(
                    "ci={ci} z_rel={z_rel:.3e} covers={covers} tok_c={tok_c} tok_f={tok_f} ent=({ent_c:?},{ent_f:?})"
                )
            },
        )?;
        fold_hash(&mut trace, (tok_c as u64) ^ z_got.to_bits());
        checks += 1;
    }

    Ok((checks, trace))
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let max_seeds = if cfg!(miri) { 1usize } else { cfg.seeds.len().max(1) };
    let seeds = &cfg.seeds[..max_seeds];
    let first_seed = seeds[0];
    let (c0, t0) = run_seed(first_seed, true)?;
    report.seeds_run += 1;
    report.ticks_total += 48;
    report.checks_passed += c0;

    if seeds.len() > 1 {
        let rest: Vec<u64> = seeds[1..].to_vec();
        let res = run_seeds_parallel(&rest, sim_threads(), |_idx, seed| run_seed(seed, false))?;
        for (c, _) in res {
            report.seeds_run += 1;
            report.ticks_total += 48;
            report.checks_passed += c;
        }
    }

    let (_, t0_replay) = run_seed(first_seed, false)?;
    check_invariant(
        SUITE,
        "deterministic_replay",
        first_seed,
        0,
        t0_replay == t0,
        "router_steer_oracle deterministic replay matches bit-exact",
        || format!("replay=0x{t0_replay:016x} exp=0x{t0:016x}"),
    )?;
    report.checks_passed += 1;
    Ok(report)
}
