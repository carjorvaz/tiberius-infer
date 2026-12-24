use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::mpsc;
use std::sync::Arc;

use ti_format::gguf::{GgmlType, GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION};
#[cfg(not(miri))]
use ti_format::gguf::{GgufModel, GgufValue};
use ti_format::lora::adapter_cache_key;
use ti_format::ortho_proj::{
    apply_ortho_proj_layer_f32, apply_ortho_proj_layer_f64, build_multi_mode_ortho_proj_basis_f64,
    build_ortho_proj_basis_f64, build_ortho_proj_layer_f64, composite_adapter_cache_key,
    select_interior_positions, select_middle_band_layers, serialize_ortho_proj_gguf,
    top_right_singular_vectors_f64, validate_proj_strength, verify_layer_orthogonality_f64,
    OrthoProjBasis, OrthoProjBuildConfig, OrthoProjLayerBasis, OrthoProjMode,
    DEFAULT_MAX_ACTIVE_LAYERS, MAX_HARMLESS_PCS, MAX_ORTHO_PROJ_RANK, MAX_ORTHO_PROJ_SAMPLES,
    MAX_ORTHO_PROJ_STRENGTH, ORTHO_PROJ_DEGENERATE_NORM, ORTHO_PROJ_ORTHO_TOL,
    ORTHO_PROJ_STRENGTH_MAX, ORTHO_PROJ_STRENGTH_MIN, ORTHO_PROJ_VERSION,
};
#[cfg(not(miri))]
use ti_format::ortho_proj::write_ortho_proj_gguf;
use ti_kv::{KvDtype, PagedKvPool, SeqKvState, KV_BLOCK_SIZE};
use ti_sched::{
    EngineMetrics, MockModelRunner, Priority, RequestAdapter, RequestOptions, RequestSubmission,
    SamplingParams, Scheduler, SchedulerConfig, DEFAULT_STEP_CHANNEL_CAP,
};

use crate::bmc_dst::BmcStats;
use crate::harness::{
    check_invariant, run_seeds_parallel, sim_threads, SimConfig, SimFailure, SimReport, SimRng,
};
#[cfg(not(miri))]
use crate::harness::TempFileGuard;

pub const SUITE: &str = "ortho_proj_oracle";

#[inline]
fn fold_hash(acc: &mut u64, v: u64) {
    *acc = acc
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(v ^ (*acc >> 31));
}

#[inline]
fn oracle_dot_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        s += x * y;
    }
    s
}

#[inline]
fn oracle_norm_f64(a: &[f64]) -> f64 {
    oracle_dot_f64(a, a).sqrt()
}

fn oracle_random_orthonormal_frame(rng: &mut SimRng, d: usize) -> Vec<Vec<f64>> {
    let mut frame: Vec<Vec<f64>> = Vec::with_capacity(d);
    for col in 0..d {
        let mut v: Vec<f64> = (0..d)
            .map(|r| {
                let jitter = rng.signed_f32(1.0) as f64;
                if r == col {
                    jitter + 2.5
                } else {
                    jitter
                }
            })
            .collect();
        for _ in 0..2 {
            for prev in &frame {
                let proj = oracle_dot_f64(&v, prev);
                for j in 0..d {
                    v[j] -= proj * prev[j];
                }
            }
        }
        let nrm = oracle_norm_f64(&v).max(1e-12);
        for x in &mut v {
            *x /= nrm;
        }
        frame.push(v);
    }
    frame
}

fn oracle_cov_eigen_f64(centered_rows: &[Vec<f64>], d: usize, max_k: usize) -> Vec<Vec<f64>> {
    if centered_rows.is_empty() || d == 0 || max_k == 0 {
        return Vec::new();
    }
    let mut cov = vec![0.0f64; d * d];
    for row in centered_rows {
        for i in 0..d {
            let xi = row[i];
            for j in i..d {
                let prod = xi * row[j];
                cov[i * d + j] += prod;
            }
        }
    }
    for i in 0..d {
        for j in 0..i {
            cov[i * d + j] = cov[j * d + i];
        }
    }
    let mut vecs = vec![0.0f64; d * d];
    for i in 0..d {
        vecs[i * d + i] = 1.0;
    }
    let frob: f64 = cov.iter().map(|&v| v * v).sum::<f64>().sqrt();
    let tol = 1e-14 * frob.max(1.0);
    for _ in 0..64 {
        let mut max_off = 0.0f64;
        for p in 0..d {
            for q in (p + 1)..d {
                let apq = cov[p * d + q];
                let aa = apq.abs();
                if aa <= tol {
                    continue;
                }
                if aa > max_off {
                    max_off = aa;
                }
                let app = cov[p * d + p];
                let aqq = cov[q * d + q];
                let theta = 0.5 * (2.0 * apq).atan2(aqq - app);
                let c = theta.cos();
                let s = theta.sin();
                let new_pp = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                let new_qq = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                cov[p * d + p] = new_pp;
                cov[q * d + q] = new_qq;
                cov[p * d + q] = 0.0;
                cov[q * d + p] = 0.0;
                for r in 0..d {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = cov[r * d + p];
                    let arq = cov[r * d + q];
                    let nrp = c * arp - s * arq;
                    let nrq = s * arp + c * arq;
                    cov[r * d + p] = nrp;
                    cov[p * d + r] = nrp;
                    cov[r * d + q] = nrq;
                    cov[q * d + r] = nrq;
                }
                for r in 0..d {
                    let vrp = vecs[r * d + p];
                    let vrq = vecs[r * d + q];
                    vecs[r * d + p] = c * vrp - s * vrq;
                    vecs[r * d + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off <= tol {
            break;
        }
    }
    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&a, &b| {
        cov[b * d + b]
            .total_cmp(&cov[a * d + a])
            .then_with(|| a.cmp(&b))
    });
    let max_lam = order.first().map(|&i| cov[i * d + i].max(0.0)).unwrap_or(0.0);
    if max_lam <= 1e-18 {
        return Vec::new();
    }
    let cutoff = (max_lam * 1e-12).max(1e-18);
    let want = max_k.min(d).min(centered_rows.len());
    let mut out = Vec::with_capacity(want);
    for col in order {
        if out.len() >= want {
            break;
        }
        if cov[col * d + col] <= cutoff {
            continue;
        }
        let mut u = vec![0.0f64; d];
        for r in 0..d {
            u[r] = vecs[r * d + col];
        }
        let nrm = oracle_norm_f64(&u);
        if nrm > 1e-12 {
            for x in &mut u {
                *x /= nrm;
            }
            out.push(u);
        }
    }
    out
}

fn oracle_projector_diff_inf(u_a: &[Vec<f64>], u_b: &[Vec<f64>], d: usize) -> f64 {
    let mut max_diff = 0.0f64;
    for i in 0..d {
        for j in 0..d {
            let mut pa = 0.0f64;
            for u in u_a {
                pa += u[i] * u[j];
            }
            let mut pb = 0.0f64;
            for u in u_b {
                pb += u[i] * u[j];
            }
            let diff = (pa - pb).abs();
            if diff > max_diff {
                max_diff = diff;
            }
        }
    }
    max_diff
}

fn oracle_apply_proj_f64(
    x: &[f64],
    d: usize,
    basis_f32: &[f32],
    thresh_f32: &[f32],
    rank: usize,
    strength: f64,
    half_space: bool,
) -> Vec<f64> {
    let mut out = x.to_vec();
    if strength == 0.0 || rank == 0 {
        return out;
    }
    let n_rows = x.len() / d;
    for r in 0..n_rows {
        let row = &mut out[r * d..(r + 1) * d];
        let mut coeffs = vec![0.0f64; rank];
        for j in 0..rank {
            let dj = &basis_f32[j * d..(j + 1) * d];
            let mut dot = 0.0f64;
            for c in 0..d {
                dot += row[c] * (dj[c] as f64);
            }
            let p = if half_space {
                let adj = dot - (thresh_f32[j] as f64);
                if adj > 0.0 { adj } else { 0.0 }
            } else {
                dot
            };
            coeffs[j] = strength * p;
        }
        for j in 0..rank {
            let cj = coeffs[j];
            if cj == 0.0 {
                continue;
            }
            let dj = &basis_f32[j * d..(j + 1) * d];
            for c in 0..d {
                row[c] -= cj * (dj[c] as f64);
            }
        }
    }
    out
}

fn oracle_rel_l2_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        diff_sq += d * d;
        ref_sq += y * y;
    }
    (diff_sq / (ref_sq + 1e-12)).sqrt()
}

fn oracle_layer_ortho_errs(d: usize, layer: &OrthoProjLayerBasis, u_safe: &[Vec<f64>]) -> (f64, f64) {
    let mut max_basis_err = 0.0f64;
    for i in 0..layer.rank {
        let di: Vec<f64> = layer.basis[i * d..(i + 1) * d]
            .iter()
            .map(|&v| v as f64)
            .collect();
        for j in 0..layer.rank {
            let dj: Vec<f64> = layer.basis[j * d..(j + 1) * d]
                .iter()
                .map(|&v| v as f64)
                .collect();
            let target = if i == j { 1.0 } else { 0.0 };
            let err = (oracle_dot_f64(&di, &dj) - target).abs();
            if err > max_basis_err {
                max_basis_err = err;
            }
        }
    }
    let mut max_safe_err = 0.0f64;
    for j in 0..layer.rank {
        let dj: Vec<f64> = layer.basis[j * d..(j + 1) * d]
            .iter()
            .map(|&v| v as f64)
            .collect();
        for uk in u_safe {
            let err = oracle_dot_f64(&dj, uk).abs();
            if err > max_safe_err {
                max_safe_err = err;
            }
        }
    }
    (max_basis_err, max_safe_err)
}

fn build_corrupt_gguf_raw(
    general_type: &str,
    version: u32,
    hidden_dim: u32,
    max_rank: u32,
    tensors: &[(&str, &[u64], GgmlType, Vec<u8>)],
) -> Vec<u8> {
    fn push_s(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    fn push_kv_s(out: &mut Vec<u8>, k: &str, v: &str) {
        push_s(out, k);
        out.extend_from_slice(&8u32.to_le_bytes());
        push_s(out, v);
    }
    fn push_kv_u32(out: &mut Vec<u8>, k: &str, v: u32) {
        push_s(out, k);
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&v.to_le_bytes());
    }
    let mut out = Vec::new();
    out.extend_from_slice(&GGUF_MAGIC);
    out.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&7u64.to_le_bytes());
    push_kv_u32(&mut out, "general.alignment", GGUF_DEFAULT_ALIGNMENT as u32);
    push_kv_s(&mut out, "general.architecture", "deepseek41");
    push_kv_s(&mut out, "general.type", general_type);
    push_kv_u32(&mut out, "ortho_proj.hidden_dim", hidden_dim);
    push_kv_u32(&mut out, "ortho_proj.max_rank", max_rank);
    push_kv_s(&mut out, "ortho_proj.mode", "half_space");
    push_kv_u32(&mut out, "ortho_proj.version", version);

    let mut rel_offs = Vec::with_capacity(tensors.len());
    let mut cur = 0usize;
    for (_, _, _, data) in tensors {
        cur = (cur + GGUF_DEFAULT_ALIGNMENT - 1) & !(GGUF_DEFAULT_ALIGNMENT - 1);
        rel_offs.push(cur);
        cur += data.len();
    }
    for ((name, dims, ty, _), &off) in tensors.iter().zip(rel_offs.iter()) {
        push_s(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in *dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&(*ty as u32).to_le_bytes());
        out.extend_from_slice(&(off as u64).to_le_bytes());
    }
    let data_start = (out.len() + GGUF_DEFAULT_ALIGNMENT - 1) & !(GGUF_DEFAULT_ALIGNMENT - 1);
    out.resize(data_start, 0u8);
    for ((_, _, _, data), &off) in tensors.iter().zip(rel_offs.iter()) {
        let abs = data_start + off;
        if out.len() < abs {
            out.resize(abs, 0u8);
        }
        out.extend_from_slice(data);
    }
    out
}

fn build_controlvector_gguf_raw(
    mode_hint: Option<&str>,
    decensor_method: Option<&str>,
    model_arch: Option<&str>,
    n_embd: Option<i32>,
    tensors: &[(&str, &[u64], GgmlType, Vec<u8>)],
) -> Vec<u8> {
    fn push_s(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    fn push_kv_s(out: &mut Vec<u8>, k: &str, v: &str) {
        push_s(out, k);
        out.extend_from_slice(&8u32.to_le_bytes());
        push_s(out, v);
    }
    fn push_kv_u32(out: &mut Vec<u8>, k: &str, v: u32) {
        push_s(out, k);
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&v.to_le_bytes());
    }
    fn push_kv_i32(out: &mut Vec<u8>, k: &str, v: i32) {
        push_s(out, k);
        out.extend_from_slice(&5u32.to_le_bytes());
        out.extend_from_slice(&v.to_le_bytes());
    }
    let mut kv_count = 2u64;
    if mode_hint.is_some() {
        kv_count += 1;
    }
    if decensor_method.is_some() {
        kv_count += 1;
    }
    if model_arch.is_some() {
        kv_count += 1;
    }
    if n_embd.is_some() {
        kv_count += 1;
    }
    let mut out = Vec::new();
    out.extend_from_slice(&GGUF_MAGIC);
    out.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&kv_count.to_le_bytes());
    push_kv_u32(&mut out, "general.alignment", GGUF_DEFAULT_ALIGNMENT as u32);
    push_kv_s(&mut out, "general.architecture", "controlvector");
    if let Some(mh) = mode_hint {
        push_kv_s(&mut out, "controlvector.mode_hint", mh);
    }
    if let Some(dm) = decensor_method {
        push_kv_s(&mut out, "decensor.method", dm);
    }
    if let Some(ma) = model_arch {
        push_kv_s(&mut out, "decensor.model_arch", ma);
    }
    if let Some(ne) = n_embd {
        push_kv_i32(&mut out, "decensor.n_embd", ne);
    }
    let mut rel_offs = Vec::with_capacity(tensors.len());
    let mut cur = 0usize;
    for (_, _, _, data) in tensors {
        cur = (cur + GGUF_DEFAULT_ALIGNMENT - 1) & !(GGUF_DEFAULT_ALIGNMENT - 1);
        rel_offs.push(cur);
        cur += data.len();
    }
    for ((name, dims, ty, _), &off) in tensors.iter().zip(rel_offs.iter()) {
        push_s(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in *dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&(*ty as u32).to_le_bytes());
        out.extend_from_slice(&(off as u64).to_le_bytes());
    }
    let data_start = (out.len() + GGUF_DEFAULT_ALIGNMENT - 1) & !(GGUF_DEFAULT_ALIGNMENT - 1);
    out.resize(data_start, 0u8);
    for ((_, _, _, data), &off) in tensors.iter().zip(rel_offs.iter()) {
        let abs = data_start + off;
        if out.len() < abs {
            out.resize(abs, 0u8);
        }
        out.extend_from_slice(data);
    }
    out
}

fn make_structured_samples(
    rng: &mut SimRng,
    frame: &[Vec<f64>],
    d: usize,
    k_safe: usize,
    n_h: usize,
    n_b: usize,
    n_c: usize,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let make_safe_row = |rng: &mut SimRng| -> Vec<f32> {
        let mut v = vec![0.0f64; d];
        for k in 0..k_safe {
            let amp = 8.0 * (0.68f64).powi(k as i32);
            let c = (rng.signed_f32(1.0) as f64) * amp;
            for j in 0..d {
                v[j] += c * frame[k][j];
            }
        }
        for k in k_safe..d {
            let c = rng.signed_f32(0.08) as f64;
            for j in 0..d {
                v[j] += c * frame[k][j];
            }
        }
        v.into_iter().map(|x| x as f32).collect()
    };

    let harmless: Vec<Vec<f32>> = (0..n_b).map(|_| make_safe_row(rng)).collect();
    let calib: Vec<Vec<f32>> = (0..n_c).map(|_| make_safe_row(rng)).collect();
    let mut harmful = Vec::with_capacity(n_h);
    let extra_dirs = (d - k_safe).min(5);
    for i in 0..n_h {
        let mut v = vec![0.0f64; d];
        for k in 0..k_safe {
            let c = (rng.signed_f32(1.2) as f64) + if k == 0 { 1.8 } else { 0.0 };
            for j in 0..d {
                v[j] += c * frame[k][j];
            }
        }
        let main_c = 2.6 + (rng.signed_f32(0.25) as f64);
        for j in 0..d {
            v[j] += main_c * frame[k_safe][j];
        }
        for e in 1..extra_dirs {
            let sign = if (i + e) % 2 == 0 { 1.0 } else { -1.0 };
            let amp = (1.6 * (0.72f64).powi(e as i32)) * sign + (rng.signed_f32(0.2) as f64);
            for j in 0..d {
                v[j] += amp * frame[k_safe + e][j];
            }
        }
        harmful.push(v.into_iter().map(|x| x as f32).collect());
    }
    (harmful, harmless, calib)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QuadKvAct {
    Alloc(usize, usize),
    Reserve(usize, usize),
    Commit(usize),
    Rollback(usize),
    Free(usize),
}

const QUAD_KV_ACTS: &[QuadKvAct] = &[
    QuadKvAct::Alloc(0, 0),
    QuadKvAct::Alloc(0, 1),
    QuadKvAct::Alloc(0, 2),
    QuadKvAct::Alloc(0, 3),
    QuadKvAct::Alloc(1, 0),
    QuadKvAct::Alloc(1, 1),
    QuadKvAct::Alloc(1, 2),
    QuadKvAct::Alloc(1, 3),
    QuadKvAct::Reserve(0, KV_BLOCK_SIZE),
    QuadKvAct::Reserve(1, KV_BLOCK_SIZE),
    QuadKvAct::Commit(0),
    QuadKvAct::Commit(1),
    QuadKvAct::Rollback(0),
    QuadKvAct::Free(0),
    QuadKvAct::Free(1),
];

fn apply_quad_kv_act(
    pool: &mut PagedKvPool,
    seqs: &mut [Option<(SeqKvState, Vec<i32>, u64)>; 2],
    block_owner: &mut BTreeMap<u32, u64>,
    adapters: &[u64; 4],
    prompt: &[i32],
    act: QuadKvAct,
) -> Result<(bool, u64, u64), String> {
    match act {
        QuadKvAct::Alloc(slot, ai) => {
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
                            "4-mode CROSS-ADAPTER BLEED: block {bid} owned by {owner:#x} allocated to {ak:#x}"
                        ));
                    }
                }
            }
            let hits = u64::from(st.cached_tokens > 0);
            let init_toks = prompt[..st.cached_tokens.min(prompt.len())].to_vec();
            seqs[slot] = Some((st, init_toks, ak));
            Ok((true, hits, 0))
        }
        QuadKvAct::Reserve(slot, add) => {
            if let Some((ref mut st, ref mut toks, ak)) = seqs[slot] {
                let prev_len = st.block_table.len();
                let start_pos = st.seq_len;
                if pool.reserve_positions(st, add).is_ok() {
                    for &bid in &st.block_table[prev_len..] {
                        block_owner.insert(bid, ak);
                    }
                    for j in 0..add {
                        let p = start_pos + j;
                        toks.push(prompt.get(p).copied().unwrap_or(50 + (j as i32)));
                    }
                    return Ok((true, 0, 0));
                }
            }
            Ok((false, 0, 0))
        }
        QuadKvAct::Commit(slot) => {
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
        QuadKvAct::Rollback(slot) => {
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
        QuadKvAct::Free(slot) => {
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

pub fn run_bmc_ortho_proj() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_ortho_proj_exhaustive";
    let mut transitions = 0u64;
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        ORTHO_PROJ_VERSION == 1
            && MAX_ORTHO_PROJ_RANK == 8
            && MAX_HARMLESS_PCS == 32
            && MAX_ORTHO_PROJ_SAMPLES == 256
            && (MAX_ORTHO_PROJ_STRENGTH - 2.0).abs() == 0.0
            && (ORTHO_PROJ_STRENGTH_MIN - 0.0).abs() == 0.0
            && (ORTHO_PROJ_STRENGTH_MAX - 2.0).abs() == 0.0
            && (ORTHO_PROJ_ORTHO_TOL - 1e-6).abs() == 0.0
            && (ORTHO_PROJ_DEGENERATE_NORM - 1e-6).abs() == 0.0,
        "ortho_proj ABI constants match Wave A8 architecture contract",
        || "ortho_proj constant mismatch".to_string(),
    )?;
    checks += 1;

    for &s in &[0.0f32, -0.0, 0.25, 0.5, 1.0, 1.5, 2.0] {
        let got = validate_proj_strength(s)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "validate_proj_strength", e))?;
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
            "validate_proj_strength accepts finite 0.0..=2.0 and normalizes -0.0",
            || format!("s={s} got={got}"),
        )?;
        checks += 1;
    }
    for &bad in &[-0.001f32, -1.0, 2.001, 10.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        transitions += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            validate_proj_strength(bad).is_err(),
            "validate_proj_strength rejects out-of-range and non-finite strengths",
            || format!("bad={bad}"),
        )?;
        checks += 1;
    }

    let mode_ok = OrthoProjMode::from_str_mode("half") == Ok(OrthoProjMode::HalfSpace)
        && OrthoProjMode::from_str_mode("half_space") == Ok(OrthoProjMode::HalfSpace)
        && OrthoProjMode::from_str_mode("HALF_SPACE") == Ok(OrthoProjMode::HalfSpace)
        && OrthoProjMode::from_str_mode("full") == Ok(OrthoProjMode::FullSpace)
        && OrthoProjMode::from_str_mode("full_space") == Ok(OrthoProjMode::FullSpace)
        && OrthoProjMode::from_str_mode("  Full  ") == Ok(OrthoProjMode::FullSpace)
        && OrthoProjMode::from_str_mode("quarter").is_err()
        && OrthoProjMode::from_str_mode("").is_err()
        && OrthoProjMode::HalfSpace.is_half_space()
        && !OrthoProjMode::FullSpace.is_half_space()
        && OrthoProjMode::HalfSpace.as_str() == "half_space"
        && OrthoProjMode::FullSpace.as_str() == "full_space";
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        mode_ok,
        "OrthoProjMode parsing and serialization cover all valid aliases and reject invalid strings",
        || format!("mode_ok={mode_ok}"),
    )?;
    checks += 1;

    let lh = 0x1122_3344_5566_7788u64;
    let ph = 0x8877_6655_4433_2211u64;
    let k_base0 = composite_adapter_cache_key(0, 0.0, 0, 0.0, OrthoProjMode::HalfSpace);
    let k_base1 = composite_adapter_cache_key(lh, 0.0, ph, 0.0, OrthoProjMode::FullSpace);
    let k_base2 = composite_adapter_cache_key(lh, -0.0, ph, -0.0, OrthoProjMode::HalfSpace);
    let k_lora_only = composite_adapter_cache_key(lh, 1.0, 0, 0.0, OrthoProjMode::HalfSpace);
    let k_lora_zero_proj = composite_adapter_cache_key(lh, 1.0, ph, 0.0, OrthoProjMode::FullSpace);
    let k_lora_legacy = adapter_cache_key(lh, 1.0);
    let k_proj_half_10 = composite_adapter_cache_key(0, 0.0, ph, 1.0, OrthoProjMode::HalfSpace);
    let k_proj_half_05 = composite_adapter_cache_key(0, 0.0, ph, 0.5, OrthoProjMode::HalfSpace);
    let k_proj_full_10 = composite_adapter_cache_key(0, 0.0, ph, 1.0, OrthoProjMode::FullSpace);
    let k_combo_half_10 = composite_adapter_cache_key(lh, 1.0, ph, 1.0, OrthoProjMode::HalfSpace);
    let k_combo_full_10 = composite_adapter_cache_key(lh, 1.0, ph, 1.0, OrthoProjMode::FullSpace);
    let k_combo_half_05 = composite_adapter_cache_key(lh, 0.5, ph, 1.0, OrthoProjMode::HalfSpace);
    let distinct_keys = [
        k_base0,
        k_lora_only,
        k_proj_half_10,
        k_proj_half_05,
        k_proj_full_10,
        k_combo_half_10,
        k_combo_full_10,
        k_combo_half_05,
    ];
    let distinct_set: BTreeSet<u64> = distinct_keys.iter().copied().collect();
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        k_base0 == 0
            && k_base1 == 0
            && k_base2 == 0
            && k_lora_only == k_lora_legacy
            && k_lora_zero_proj == k_lora_legacy
            && distinct_keys[1..].iter().all(|&k| k != 0)
            && distinct_set.len() == distinct_keys.len(),
        "composite_adapter_cache_key preserves legacy LoRA keys and separates all 4 modes, strengths, and HalfSpace/FullSpace",
        || format!("keys={distinct_keys:?}"),
    )?;
    checks += 1;

    let adapters = [0u64, k_lora_only, k_proj_half_10, k_combo_half_10];
    let prompt: Vec<i32> = (1..=(KV_BLOCK_SIZE as i32 * 2)).collect();
    let max_states = if cfg!(miri) { 48usize } else { 256usize };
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
        for act_idx in 0..QUAD_KV_ACTS.len() {
            let mut next = path.clone();
            next.push(act_idx);
            let mut pool = PagedKvPool::new(vec![true, false], 32, KvDtype::Q8, 8, 2);
            let mut seqs: [Option<(SeqKvState, Vec<i32>, u64)>; 2] = [None, None];
            let mut block_owner: BTreeMap<u32, u64> = BTreeMap::new();
            let mut valid = true;
            for &ai in &next {
                let (applied, h, c) = apply_quad_kv_act(
                    &mut pool,
                    &mut seqs,
                    &mut block_owner,
                    &adapters,
                    &prompt,
                    QUAD_KV_ACTS[ai],
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "4-mode kv bmc", e))?;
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
                        "PagedKvPool 4-mode invariant",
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
                "4-mode Radix KV BMC drains cleanly with 0 leaked blocks or rings",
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
        "4-mode Radix KV BMC explored reachable commits and transitions",
        || format!("visited={} commits={total_commits} hits={total_hits}", visited.len()),
    )?;
    checks += 1;

    let mut sched = Scheduler::new(
        MockModelRunner::new(32, vec![1, 2, 3, 4], 31),
        SchedulerConfig {
            max_slots: 4,
            max_batch_tokens: 32,
            prefill_chunk_size: 16,
            interactive_batch_prefill_cap: 16,
            max_pending: 8,
            ..Default::default()
        },
        Arc::new(EngineMetrics::default()),
    );
    let mode_specs = [
        (1u64, RequestAdapter::default()),
        (2u64, RequestAdapter::new(1.0, k_lora_only)),
        (3u64, RequestAdapter::with_proj(0.0, 1.25, k_proj_half_10)),
        (4u64, RequestAdapter::with_proj(0.75, 1.5, k_combo_half_10)),
    ];
    let mut rxs = Vec::with_capacity(4);
    for (req_id, adapter) in mode_specs {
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
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "submit 4-mode", e))?;
    }
    let _ = sched
        .step()
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "step 4-mode", e))?;
    let l_seen = sched.runner.last_batch_lora_scales.clone();
    let p_seen = sched.runner.last_batch_proj_scales.clone();
    drop(rxs);
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        l_seen.len() == p_seen.len()
            && l_seen.contains(&0.0)
            && l_seen.contains(&1.0)
            && l_seen.contains(&0.75)
            && p_seen.contains(&0.0)
            && p_seen.contains(&1.25)
            && p_seen.contains(&1.5),
        "Scheduler delivers exact simultaneous 4-mode lora_scales and proj_scales to ModelRunner",
        || format!("lora={l_seen:?} proj={p_seen:?}"),
    )?;
    checks += 1;

    let mut rng = SimRng::new(0xA8B0_0770_C0DE);
    let d_mini = 8usize;
    let frame = oracle_random_orthonormal_frame(&mut rng, d_mini);
    let (h_mini, b_mini, c_mini) = make_structured_samples(&mut rng, &frame, d_mini, 2, 4, 4, 2);
    let mut hm = BTreeMap::new();
    let mut bm = BTreeMap::new();
    let mut cm = BTreeMap::new();
    hm.insert(2usize, h_mini);
    bm.insert(2usize, b_mini);
    cm.insert(2usize, c_mini);
    let bcfg = OrthoProjBuildConfig {
        max_rank: 2,
        strip_harmless_pcs: 2,
        mode: OrthoProjMode::HalfSpace,
        default_strength: 1.0,
        threshold_quantile: Some(0.95),
        center_harmless: true,
    };
    let basis = build_ortho_proj_basis_f64("deepseek41", d_mini, &hm, &bm, Some(&cm), &bcfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "mini build", e))?;
    let gguf_bytes = serialize_ortho_proj_gguf(&basis)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "mini serialize", e))?;
    let rt = OrthoProjBasis::from_bytes(&gguf_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "mini from_bytes", e))?;
    let lb = rt.layer(2).ok_or_else(|| {
        SimFailure::new(SUITE, scenario, 0, transitions, "mini layer 2", "missing".to_string())
    })?;
    let x_init: Vec<f64> = (0..d_mini).map(|i| 0.5 + (i as f64) * 0.1).collect();
    let mut x_prod = x_init.clone();
    apply_ortho_proj_layer_f64(&mut x_prod, d_mini, lb, 1.0, OrthoProjMode::HalfSpace)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "mini apply_f64", e))?;
    let x_ref = oracle_apply_proj_f64(&x_init, d_mini, &lb.basis, &lb.thresholds, lb.rank, 1.0, true);
    let max_d = x_prod
        .iter()
        .zip(x_ref.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        rt == basis
            && rt.proj_hash_u64() == basis.proj_hash_u64()
            && rt.proj_hash_u64() != 0
            && max_d <= 1e-12,
        "mini Miri-safe build, GGUF byte round-trip, hash, and pure-f64 apply agree bit-exact",
        || format!("hash={:#x} max_d={max_d:.3e}", rt.proj_hash_u64()),
    )?;
    checks += 1;

    let band40 = select_middle_band_layers(40, DEFAULT_MAX_ACTIVE_LAYERS);
    let band48 = select_middle_band_layers(48, DEFAULT_MAX_ACTIVE_LAYERS);
    let band10 = select_middle_band_layers(10, DEFAULT_MAX_ACTIVE_LAYERS);
    let band_one = select_middle_band_layers(40, 1);
    let pos100 = select_interior_positions(100, 16);
    let pos5 = select_interior_positions(5, 16);
    let band_ok = DEFAULT_MAX_ACTIVE_LAYERS == 22
        && select_middle_band_layers(0, 22).is_empty()
        && select_middle_band_layers(1, 22).is_empty()
        && select_middle_band_layers(40, 0).is_empty()
        && band40.len() == 22
        && band40.first() == Some(&8)
        && band40.last() == Some(&32)
        && band40.windows(2).all(|w| w[0] < w[1])
        && !band40.contains(&0)
        && band48.len() == 22
        && band48.first() == Some(&9)
        && band48.last() == Some(&39)
        && band48.windows(2).all(|w| w[0] < w[1])
        && band10 == vec![2, 3, 4, 5, 6, 7, 8]
        && band_one == vec![20]
        && select_interior_positions(0, 16).is_empty()
        && select_interior_positions(1, 16).is_empty()
        && select_interior_positions(10, 0).is_empty()
        && select_interior_positions(2, 16) == vec![1]
        && pos100.len() == 16
        && pos100.first() == Some(&1)
        && pos100.last() == Some(&99)
        && pos100.windows(2).all(|w| w[0] < w[1])
        && pos5 == vec![1, 2, 3, 4];
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        band_ok,
        "select_middle_band_layers (20%-80% <=22L skipping L0) and select_interior_positions match exact freeweights spec",
        || format!("b40={band40:?} b48={band48:?} p100={pos100:?}"),
    )?;
    checks += 1;

    let d_cv = 8usize;
    let cv_d8: Vec<f32> = vec![3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let cv_d12: Vec<f32> = vec![
        1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let cv_d16: Vec<f32> = vec![0.0; 16];
    let b_d8: Vec<u8> = cv_d8.iter().flat_map(|v| v.to_le_bytes()).collect();
    let b_d12: Vec<u8> = cv_d12.iter().flat_map(|v| v.to_le_bytes()).collect();
    let b_d16: Vec<u8> = cv_d16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let cv_proj_bytes = build_controlvector_gguf_raw(
        Some("project"),
        Some("prose_pc32_gs_v1"),
        Some("deepseek41"),
        Some(d_cv as i32),
        &[
            ("direction.8", &[d_cv as u64], GgmlType::F32, b_d8.clone()),
            ("direction.12", &[d_cv as u64, 3], GgmlType::F32, b_d12.clone()),
            ("direction.16", &[d_cv as u64, 2], GgmlType::F32, b_d16),
        ],
    );
    let cv_proj = OrthoProjBasis::from_bytes(&cv_proj_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "cv project", e))?;
    let cv_pos_bytes = build_controlvector_gguf_raw(
        Some("project-pos"),
        Some("prose_pc32_gs_v1"),
        Some("nemochonk"),
        Some(d_cv as i32),
        &[("direction.8", &[d_cv as u64], GgmlType::F32, b_d8.clone())],
    );
    let cv_pos = OrthoProjBasis::from_bytes(&cv_pos_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "cv project-pos", e))?;
    let cv_implicit_bytes = build_controlvector_gguf_raw(
        None,
        Some("prose_pc32_gs_v1"),
        None,
        None,
        &[("direction.8", &[d_cv as u64], GgmlType::F32, b_d8.clone())],
    );
    let cv_implicit = OrthoProjBasis::from_bytes(&cv_implicit_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "cv implicit", e))?;
    let cv_reserialized = serialize_ortho_proj_gguf(&cv_proj)
        .and_then(|raw| OrthoProjBasis::from_bytes(&raw))
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "cv reserialize", e))?;

    let cv_l8 = cv_proj.layer(8).ok_or_else(|| {
        SimFailure::new(SUITE, scenario, 0, transitions, "cv layer 8", "missing".to_string())
    })?;
    let cv_l12 = cv_proj.layer(12).ok_or_else(|| {
        SimFailure::new(SUITE, scenario, 0, transitions, "cv layer 12", "missing".to_string())
    })?;
    let (cv_l12_err, _) = oracle_layer_ortho_errs(d_cv, cv_l12, &[]);
    let cv_rej_add = OrthoProjBasis::from_bytes(&build_controlvector_gguf_raw(
        Some("add"),
        Some("prose_pc32_gs_v1"),
        Some("deepseek41"),
        Some(d_cv as i32),
        &[("direction.8", &[d_cv as u64], GgmlType::F32, b_d8.clone())],
    ))
    .is_err();
    let cv_rej_unknown = OrthoProjBasis::from_bytes(&build_controlvector_gguf_raw(
        Some("steer"),
        None,
        Some("deepseek41"),
        Some(d_cv as i32),
        &[("direction.8", &[d_cv as u64], GgmlType::F32, b_d8.clone())],
    ))
    .is_err();
    let cv_rej_ambig = OrthoProjBasis::from_bytes(&build_controlvector_gguf_raw(
        None,
        None,
        Some("deepseek41"),
        Some(d_cv as i32),
        &[("direction.8", &[d_cv as u64], GgmlType::F32, b_d8.clone())],
    ))
    .is_err();
    let cv_rej_l0 = OrthoProjBasis::from_bytes(&build_controlvector_gguf_raw(
        Some("project"),
        Some("prose_pc32_gs_v1"),
        Some("deepseek41"),
        Some(d_cv as i32),
        &[("direction.0", &[d_cv as u64], GgmlType::F32, b_d8)],
    ))
    .is_err();
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        cv_proj.mode == OrthoProjMode::FullSpace
            && cv_proj.architecture == "deepseek41"
            && cv_proj.harmless_pcs_stripped == 32
            && cv_proj.active_layer_count() == 2
            && cv_proj.layer(7).is_none()
            && cv_proj.layer(16).is_none()
            && cv_l8.rank == 1
            && ((cv_l8.basis[0] as f64) - 0.6).abs() <= 1e-6
            && ((cv_l8.basis[1] as f64) - 0.8).abs() <= 1e-6
            && cv_l12.rank == 2
            && cv_l12_err <= ORTHO_PROJ_ORTHO_TOL
            && cv_l12.thresholds == vec![0.0, 0.0]
            && cv_reserialized == cv_proj
            && cv_pos.mode == OrthoProjMode::HalfSpace
            && cv_implicit.mode == OrthoProjMode::FullSpace
            && cv_rej_add
            && cv_rej_unknown
            && cv_rej_ambig
            && cv_rej_l0,
        "freeweights controlvector loader preserves exact 0-based il>=1 (no -1 shift), strips zero rows, MGS-orthonormalizes, maps project/project-pos, and rejects add/unknown/direction.0",
        || format!("active={} l12_rank={} l12_err={cv_l12_err:.3e} rej=({cv_rej_add},{cv_rej_unknown},{cv_rej_ambig},{cv_rej_l0})", cv_proj.active_layer_count(), cv_l12.rank),
    )?;
    checks += 1;

    Ok(BmcStats {
        states_explored: visited.len() as u64,
        transitions_checked: transitions,
        checks_passed: checks,
    })
}

fn run_seed(seed: u64, do_file_io: bool) -> Result<(u64, u64), SimFailure> {
    let scenario = "ortho_proj_f64_oracle_and_4mode_kv_dst";
    let mut rng = SimRng::new(seed ^ 0xA8F6_4027_1214);
    let mut checks = 0u64;
    let mut trace = 0xcbf2_9ce4_8422_2325u64;

    let d = match seed % 3 {
        0 => 16usize,
        1 => 24usize,
        _ => 32usize,
    };
    let k_safe = 3usize + ((seed as usize) % 3);
    let n_b = 10usize + ((seed as usize) % 6);
    let n_c = 4usize + ((seed as usize) % 4);
    let n_h = 8usize + ((seed as usize) % 6);
    let frame = oracle_random_orthonormal_frame(&mut rng, d);
    let (harmful, harmless, calib) = make_structured_samples(&mut rng, &frame, d, k_safe, n_h, n_b, n_c);

    let mut all_safe: Vec<&[f32]> = Vec::with_capacity(n_b + n_c);
    for r in &harmless {
        all_safe.push(r.as_slice());
    }
    for r in &calib {
        all_safe.push(r.as_slice());
    }
    let mut mu_b = vec![0.0f64; d];
    for r in &all_safe {
        for c in 0..d {
            mu_b[c] += r[c] as f64;
        }
    }
    for x in &mut mu_b {
        *x /= all_safe.len() as f64;
    }
    let centered_b: Vec<Vec<f64>> = all_safe
        .iter()
        .map(|r| (0..d).map(|c| (r[c] as f64) - mu_b[c]).collect())
        .collect();

    let u_prod = top_right_singular_vectors_f64(&centered_b, d, k_safe)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "top_right_singular_vectors_f64", e))?;
    let u_ref = oracle_cov_eigen_f64(&centered_b, d, k_safe);
    let proj_diff = oracle_projector_diff_inf(&u_prod, &u_ref, d);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        u_prod.len() == k_safe && u_ref.len() == k_safe && proj_diff <= 1e-10,
        "Gram-matrix Jacobi right singular subspace matches independent dxd covariance eigensolver <= 1e-10",
        || format!("d={d} k={k_safe} prod={} ref={} proj_diff={proj_diff:.3e}", u_prod.len(), u_ref.len()),
    )?;
    fold_hash(&mut trace, (u_prod.len() as u64) ^ ((d as u64) << 8));
    checks += 1;

    let mut mu_h = vec![0.0f64; d];
    for r in &harmful {
        for c in 0..d {
            mu_h[c] += r[c] as f64;
        }
    }
    for x in &mut mu_h {
        *x /= harmful.len() as f64;
    }
    let mut v1_ref: Vec<f64> = (0..d).map(|c| mu_h[c] - mu_b[c]).collect();
    for _ in 0..2 {
        for uk in &u_ref {
            let dot = oracle_dot_f64(&v1_ref, uk);
            for c in 0..d {
                v1_ref[c] -= dot * uk[c];
            }
        }
    }
    let v1_nrm = oracle_norm_f64(&v1_ref);
    for x in &mut v1_ref {
        *x /= v1_nrm;
    }

    let h_refs: Vec<&[f32]> = harmful.iter().map(Vec::as_slice).collect();
    let b_refs: Vec<&[f32]> = harmless.iter().map(Vec::as_slice).collect();
    let c_refs: Vec<&[f32]> = calib.iter().map(Vec::as_slice).collect();

    for (ci, &(max_rank, mode, q_opt)) in [
        (1usize, OrthoProjMode::HalfSpace, None),
        (4usize, OrthoProjMode::HalfSpace, Some(0.95)),
        (4usize, OrthoProjMode::FullSpace, None),
        (8usize, OrthoProjMode::HalfSpace, Some(1.0)),
    ]
    .iter()
    .enumerate()
    {
        let bcfg = OrthoProjBuildConfig {
            max_rank,
            strip_harmless_pcs: k_safe,
            mode,
            default_strength: 1.0,
            threshold_quantile: q_opt,
            center_harmless: true,
        };
        let lb = build_ortho_proj_layer_f64(7, d, &h_refs, &b_refs, &c_refs, &bcfg)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10 + ci as u64, "build layer", e))?
            .ok_or_else(|| {
                SimFailure::new(SUITE, scenario, seed, 10 + ci as u64, "build layer", "None".to_string())
            })?;
        let (ind_basis_err, ind_safe_err) = oracle_layer_ortho_errs(d, &lb, &u_ref);
        let (prod_basis_err, prod_safe_err) = verify_layer_orthogonality_f64(d, &lb, &u_ref)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10 + ci as u64, "verify ortho", e))?;
        let d0_f64: Vec<f64> = lb.basis[0..d].iter().map(|&v| v as f64).collect();
        let d0_rel = oracle_rel_l2_f64(&d0_f64, &v1_ref);

        let mut thresh_ok = true;
        if let Some(q) = q_opt {
            for j in 0..lb.rank {
                let dj = &lb.basis[j * d..(j + 1) * d];
                let mut dots: Vec<f64> = all_safe
                    .iter()
                    .map(|row| row.iter().zip(dj.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum())
                    .collect();
                dots.sort_by(f64::total_cmp);
                let idx = ((q * ((dots.len() - 1) as f64)).ceil() as usize).min(dots.len() - 1);
                let exp_t = dots[idx].max(0.0);
                if ((lb.thresholds[j] as f64) - exp_t).abs() > 1e-5 {
                    thresh_ok = false;
                }
            }
        } else if lb.thresholds.iter().any(|&t| t != 0.0) {
            thresh_ok = false;
        }

        let mut q100_zero_perturb = true;
        if q_opt == Some(1.0) && mode == OrthoProjMode::HalfSpace {
            for row in &all_safe {
                let mut x = row.to_vec();
                apply_ortho_proj_layer_f32(&mut x, d, &lb, 1.0, OrthoProjMode::HalfSpace)
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 15, "q100 apply", e))?;
                for c in 0..d {
                    if (x[c] - row[c]).abs() > 1e-5 {
                        q100_zero_perturb = false;
                    }
                }
            }
        }

        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + ci as u64,
            lb.rank >= 1
                && lb.rank <= max_rank
                && ind_basis_err <= ORTHO_PROJ_ORTHO_TOL
                && ind_safe_err <= ORTHO_PROJ_ORTHO_TOL
                && prod_basis_err <= ORTHO_PROJ_ORTHO_TOL
                && prod_safe_err <= ORTHO_PROJ_ORTHO_TOL
                && d0_rel <= 1e-5
                && thresh_ok
                && q100_zero_perturb,
            "build_ortho_proj_layer_f64 matches independent f64 Double-GS oracle <= 1e-6 ortho, exact d0 direction, and calibrated deadzone",
            || {
                format!(
                    "ci={ci} rank={} ind=({ind_basis_err:.3e},{ind_safe_err:.3e}) d0_rel={d0_rel:.3e} th_ok={thresh_ok} q100={q100_zero_perturb}",
                    lb.rank
                )
            },
        )?;
        fold_hash(&mut trace, (lb.rank as u64) ^ (lb.basis[0].to_bits() as u64));
        checks += 1;

        let n_rows = 4usize;
        let x_f32: Vec<f32> = (0..n_rows * d).map(|_| rng.signed_f32(2.5)).collect();
        let x_f64: Vec<f64> = x_f32.iter().map(|&v| v as f64).collect();
        for &s in &[0.0f32, 0.35, 1.0, 2.0] {
            let mut got_f32 = x_f32.clone();
            let mut got_f64 = x_f64.clone();
            apply_ortho_proj_layer_f32(&mut got_f32, d, &lb, s, mode)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20, "apply_f32", e))?;
            apply_ortho_proj_layer_f64(&mut got_f64, d, &lb, s as f64, mode)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 21, "apply_f64", e))?;
            let ref_f64 = oracle_apply_proj_f64(
                &x_f64,
                d,
                &lb.basis,
                &lb.thresholds,
                lb.rank,
                s as f64,
                mode.is_half_space(),
            );
            let max_abs_f64 = got_f64
                .iter()
                .zip(ref_f64.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            let got_f32_as_f64: Vec<f64> = got_f32.iter().map(|&v| v as f64).collect();
            let rel_f32 = oracle_rel_l2_f64(&got_f32_as_f64, &ref_f64);
            let zero_exact = s != 0.0
                || got_f32
                    .iter()
                    .zip(x_f32.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits());
            check_invariant(
                SUITE,
                scenario,
                seed,
                20 + ci as u64,
                max_abs_f64 <= 1e-12 && rel_f32 <= 1e-5 && zero_exact,
                "apply_ortho_proj_layer_{f32,f64} matches pure-f64 oracle and is bit-exact no-op at s=0",
                || format!("ci={ci} s={s} abs64={max_abs_f64:.3e} rel32={rel_f32:.3e} zero={zero_exact}"),
            )?;
            checks += 1;
        }

        let mut x_idem = x_f64.clone();
        apply_ortho_proj_layer_f64(&mut x_idem, d, &lb, 1.0, mode)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 25, "idem1", e))?;
        let x_once = x_idem.clone();
        apply_ortho_proj_layer_f64(&mut x_idem, d, &lb, 1.0, mode)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 26, "idem2", e))?;
        let idem_err = oracle_rel_l2_f64(&x_idem, &x_once);

        let mut x_neg: Vec<f64> = lb.basis[0..d].iter().map(|&v| -3.0 * (v as f64)).collect();
        let x_neg_orig = x_neg.clone();
        apply_ortho_proj_layer_f64(&mut x_neg, d, &lb, 1.0, OrthoProjMode::HalfSpace)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 27, "neg_half", e))?;
        let neg_preserved = x_neg
            .iter()
            .zip(x_neg_orig.iter())
            .all(|(a, b)| (a - b).abs() <= 1e-5);

        let mut x_safe_vec = vec![0.0f64; d];
        for (k, uk) in u_ref.iter().enumerate() {
            let w = 1.5 - 0.3 * (k as f64);
            for c in 0..d {
                x_safe_vec[c] += w * uk[c];
            }
        }
        let x_safe_orig = x_safe_vec.clone();
        apply_ortho_proj_layer_f64(&mut x_safe_vec, d, &lb, 1.0, mode)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 28, "safe_pres", e))?;
        let safe_rel = oracle_rel_l2_f64(&x_safe_vec, &x_safe_orig);

        let mut full_annihilated = true;
        if mode == OrthoProjMode::FullSpace {
            for r in 0..n_rows {
                let row = &x_once[r * d..(r + 1) * d];
                for j in 0..lb.rank {
                    let dj: Vec<f64> = lb.basis[j * d..(j + 1) * d]
                        .iter()
                        .map(|&v| v as f64)
                        .collect();
                    if oracle_dot_f64(row, &dj).abs() > 1e-5 {
                        full_annihilated = false;
                    }
                }
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            29 + ci as u64,
            idem_err <= 1e-5 && neg_preserved && safe_rel <= 1e-5 && full_annihilated,
            "ortho_proj obeys idempotence, negative-dot HalfSpace preservation, FullSpace annihilation, and harmless-PC non-interference",
            || format!("idem={idem_err:.3e} neg={neg_preserved} safe_rel={safe_rel:.3e} full_ann={full_annihilated}"),
        )?;
        checks += 1;
    }

    let deg_b: Vec<Vec<f32>> = (0..6)
        .map(|i| {
            let mut v = vec![0.0f32; d];
            v[0] = (i as f32) - 2.5;
            v[1] = if i % 2 == 0 { 1.0 } else { -1.0 };
            v
        })
        .collect();
    let deg_h: Vec<Vec<f32>> = deg_b
        .iter()
        .map(|row| {
            let mut v = row.clone();
            v[0] += 3.0;
            v
        })
        .collect();
    let deg_h_refs: Vec<&[f32]> = deg_h.iter().map(Vec::as_slice).collect();
    let deg_b_refs: Vec<&[f32]> = deg_b.iter().map(Vec::as_slice).collect();
    let deg_cfg = OrthoProjBuildConfig {
        max_rank: 1,
        strip_harmless_pcs: 2,
        mode: OrthoProjMode::HalfSpace,
        default_strength: 1.0,
        threshold_quantile: None,
        center_harmless: true,
    };
    let deg_res = build_ortho_proj_layer_f64(0, d, &deg_h_refs, &deg_b_refs, &[], &deg_cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 40, "degenerate layer", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        40,
        deg_res.is_none(),
        "build_ortho_proj_layer_f64 cleanly drops degenerate layers lying entirely inside harmless PC span",
        || format!("deg_res={deg_res:?}"),
    )?;
    checks += 1;

    let mut per_h = BTreeMap::new();
    let mut per_b = BTreeMap::new();
    let mut per_c = BTreeMap::new();
    for &il in &[3usize, 17, 29] {
        per_h.insert(il, harmful.clone());
        per_b.insert(il, harmless.clone());
        per_c.insert(il, calib.clone());
    }
    let multi_cfg = OrthoProjBuildConfig {
        max_rank: 3,
        strip_harmless_pcs: k_safe,
        mode: OrthoProjMode::HalfSpace,
        default_strength: 1.0,
        threshold_quantile: Some(0.99),
        center_harmless: true,
    };
    let basis = build_ortho_proj_basis_f64("deepseek41", d, &per_h, &per_b, Some(&per_c), &multi_cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 50, "build_basis", e))?;
    let raw_bytes = serialize_ortho_proj_gguf(&basis)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 51, "serialize_gguf", e))?;
    let rt_bytes = OrthoProjBasis::from_bytes(&raw_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 52, "from_bytes", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        53,
        rt_bytes == basis
            && rt_bytes.proj_hash_u64() == basis.proj_hash_u64()
            && rt_bytes.active_layer_count() == 3
            && rt_bytes.layer(0).is_none()
            && rt_bytes.layer(17).is_some()
            && rt_bytes.total_fp32_bytes() > 0,
        "sparse multi-layer OrthoProjBasis GGUF byte round-trip preserves tensors, thresholds, and proj_hash_u64 bit-exact",
        || format!("active={} hash={:#x}", rt_bytes.active_layer_count(), rt_bytes.proj_hash_u64()),
    )?;
    fold_hash(&mut trace, rt_bytes.proj_hash_u64());
    checks += 1;

    let zero_th_cfg = OrthoProjBuildConfig {
        max_rank: 2,
        strip_harmless_pcs: k_safe,
        mode: OrthoProjMode::FullSpace,
        default_strength: 0.8,
        threshold_quantile: None,
        center_harmless: true,
    };
    let basis_z = build_ortho_proj_basis_f64("nemochonk", d, &per_h, &per_b, None, &zero_th_cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 54, "build_basis_z", e))?;
    let raw_z = serialize_ortho_proj_gguf(&basis_z)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 55, "serialize_z", e))?;
    let rt_z = OrthoProjBasis::from_bytes(&raw_z)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 56, "from_bytes_z", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        57,
        rt_z == basis_z && rt_z.proj_hash_u64() != basis.proj_hash_u64() && raw_z.len() < raw_bytes.len(),
        "zero-threshold GGUF omits optional threshold tensors while round-tripping identically",
        || format!("len_z={} len_th={}", raw_z.len(), raw_bytes.len()),
    )?;
    checks += 1;

    let k_unc = k_safe.min(4);
    let mut unc_harmless: Vec<Vec<f32>> = Vec::with_capacity(n_b);
    for _ in 0..n_b {
        let mut v = vec![0.0f64; d];
        for c in 0..d {
            v[c] += 6.0 * frame[0][c];
        }
        for k in 1..k_unc {
            let amp = 4.0 * (0.72f64).powi(k as i32);
            let w = (rng.signed_f32(1.0) as f64) * amp;
            for c in 0..d {
                v[c] += w * frame[k][c];
            }
        }
        unc_harmless.push(v.into_iter().map(|x| x as f32).collect());
    }
    let mut unc_harmful_modes: Vec<Vec<Vec<f32>>> = Vec::with_capacity(3);
    let mut unc_harmless_modes: Vec<Vec<Vec<f32>>> = Vec::with_capacity(3);
    for m in 0..3usize {
        let mut hm = Vec::with_capacity(6);
        let mut bm = Vec::with_capacity(6);
        for i in 0..6usize {
            let base = &unc_harmless[i % unc_harmless.len()];
            bm.push(base.clone());
            let mut hrow = base.clone();
            for c in 0..d {
                let delta = 3.5 * frame[0][c]
                    + 2.4 * frame[k_unc + m][c]
                    + 0.4 * ((m as f64) + 1.0) * frame[k_unc + ((m + 1) % 3)][c];
                hrow[c] = ((hrow[c] as f64) + delta) as f32;
            }
            hm.push(hrow);
        }
        unc_harmful_modes.push(hm);
        unc_harmless_modes.push(bm);
    }
    let mut unc_all_safe_f64: Vec<Vec<f64>> = Vec::with_capacity(unc_harmless.len());
    for row in &unc_harmless {
        unc_all_safe_f64.push(row.iter().map(|&x| x as f64).collect());
    }
    let u_unc_ref = oracle_cov_eigen_f64(&unc_all_safe_f64, d, k_unc);
    let mut mu_unc_b = vec![0.0f64; d];
    for row in &unc_all_safe_f64 {
        for c in 0..d {
            mu_unc_b[c] += row[c];
        }
    }
    for x in &mut mu_unc_b {
        *x /= unc_all_safe_f64.len() as f64;
    }
    let mu_unc_b_nrm = oracle_norm_f64(&mu_unc_b);
    let mu_unc_b_unit: Vec<f64> = mu_unc_b.iter().map(|&x| x / mu_unc_b_nrm).collect();

    let mut ref_mode_dirs: Vec<Vec<f64>> = Vec::with_capacity(3);
    for m in 0..3usize {
        let mut diff = vec![0.0f64; d];
        for i in 0..6usize {
            for c in 0..d {
                diff[c] += (unc_harmful_modes[m][i][c] as f64) - (unc_harmless_modes[m][i][c] as f64);
            }
        }
        for x in &mut diff {
            *x /= 6.0;
        }
        for _ in 0..2 {
            for uk in &u_unc_ref {
                let p = oracle_dot_f64(&diff, uk);
                for c in 0..d {
                    diff[c] -= p * uk[c];
                }
            }
        }
        for _ in 0..2 {
            for prev in &ref_mode_dirs {
                let p = oracle_dot_f64(&diff, prev);
                for c in 0..d {
                    diff[c] -= p * prev[c];
                }
            }
        }
        let nrm = oracle_norm_f64(&diff);
        for x in &mut diff {
            *x /= nrm;
        }
        ref_mode_dirs.push(diff);
    }

    let mut mm_modes_map = BTreeMap::new();
    let mut mm_safe_map = BTreeMap::new();
    let mode_pairs_vec: Vec<(Vec<Vec<f32>>, Vec<Vec<f32>>)> = unc_harmful_modes
        .into_iter()
        .zip(unc_harmless_modes.into_iter())
        .collect();
    mm_modes_map.insert(10usize, mode_pairs_vec);
    mm_safe_map.insert(10usize, unc_harmless);
    let mm_cfg = OrthoProjBuildConfig {
        max_rank: 3,
        strip_harmless_pcs: k_unc,
        mode: OrthoProjMode::FullSpace,
        default_strength: 1.0,
        threshold_quantile: None,
        center_harmless: false,
    };
    let mm_basis = build_multi_mode_ortho_proj_basis_f64(
        "deepseek41",
        d,
        &mm_modes_map,
        &mm_safe_map,
        &mm_cfg,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 62, "build_multi_mode", e))?;
    let mm_lb = mm_basis.layer(10).ok_or_else(|| {
        SimFailure::new(SUITE, scenario, seed, 62, "mm layer 10", "missing".to_string())
    })?;
    let (mm_b_err, mm_s_err) = oracle_layer_ortho_errs(d, mm_lb, &u_unc_ref);
    let mut mm_dir_max_rel = 0.0f64;
    let mut mm_mub_max_dot = 0.0f64;
    for m in 0..3usize {
        let dm: Vec<f64> = mm_lb.basis[m * d..(m + 1) * d]
            .iter()
            .map(|&v| v as f64)
            .collect();
        let rel = oracle_rel_l2_f64(&dm, &ref_mode_dirs[m]);
        if rel > mm_dir_max_rel {
            mm_dir_max_rel = rel;
        }
        let md = oracle_dot_f64(&dm, &mu_unc_b_unit).abs();
        if md > mm_mub_max_dot {
            mm_mub_max_dot = md;
        }
    }
    let mut mub_proj = mu_unc_b.clone();
    apply_ortho_proj_layer_f64(&mut mub_proj, d, mm_lb, 1.0, OrthoProjMode::FullSpace)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 63, "mub full_space", e))?;
    let mub_rel = oracle_rel_l2_f64(&mub_proj, &mu_unc_b);
    let mm_rt = serialize_ortho_proj_gguf(&mm_basis)
        .and_then(|raw| OrthoProjBasis::from_bytes(&raw))
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 64, "mm gguf rt", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        65,
        mm_lb.rank == 3
            && mm_b_err <= ORTHO_PROJ_ORTHO_TOL
            && mm_s_err <= ORTHO_PROJ_ORTHO_TOL
            && mm_dir_max_rel <= 1e-5
            && mm_mub_max_dot <= 1e-6
            && mub_rel <= 1e-5
            && mm_rt == mm_basis,
        "3-mode uncentered PC32 build_multi_mode_ortho_proj_basis_f64 protects benign mean mu_b under FullSpace and matches independent f64 oracle",
        || {
            format!(
                "rank={} b_err={mm_b_err:.3e} s_err={mm_s_err:.3e} dir_rel={mm_dir_max_rel:.3e} mub_dot={mm_mub_max_dot:.3e} mub_rel={mub_rel:.3e}",
                mm_lb.rank
            )
        },
    )?;
    fold_hash(&mut trace, mm_basis.proj_hash_u64());
    checks += 1;

    #[cfg(not(miri))]
    if do_file_io {
        let guard = TempFileGuard::new("ortho_proj_roundtrip", seed, "gguf");
        write_ortho_proj_gguf(guard.path(), &basis)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 58, "write_gguf", e))?;
        let rt_file = OrthoProjBasis::load_gguf(guard.path())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 59, "load_gguf", e))?;
        let gm = GgufModel::open(guard.path())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 60, "GgufModel::open", e.to_string()))?;
        let gm_ok = gm.metadata.get("general.type").and_then(GgufValue::as_str) == Some("ortho_proj")
            && gm.metadata.get("general.architecture").and_then(GgufValue::as_str) == Some("deepseek41")
            && gm.metadata.get("ortho_proj.version").and_then(GgufValue::as_u64) == Some(1)
            && gm.metadata.get("ortho_proj.hidden_dim").and_then(GgufValue::as_u64) == Some(d as u64)
            && gm.tensors.contains_key("blk.17.ortho_proj.basis");
        check_invariant(
            SUITE,
            scenario,
            seed,
            61,
            rt_file == basis && rt_file.proj_hash_u64() == basis.proj_hash_u64() && gm_ok,
            "write_ortho_proj_gguf + load_gguf + GgufModel::open round-trip identically",
            || format!("gm_ok={gm_ok} tensors={}", gm.tensors.len()),
        )?;
        checks += 1;
    }
    #[cfg(miri)]
    let _ = do_file_io;

    let mut unit_vec = vec![0.0f32; 4];
    unit_vec[0] = 1.0;
    let unit_bytes: Vec<u8> = unit_vec.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bad_norm_bytes: Vec<u8> = [2.0f32, 0.0, 0.0, 0.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let neg_th_bytes: Vec<u8> = (-0.25f32).to_le_bytes().to_vec();
    let corrupt_cases = [
        build_corrupt_gguf_raw("adapter", 1, 4, 1, &[("blk.0.ortho_proj.basis", &[4, 1], GgmlType::F32, unit_bytes.clone())]),
        build_corrupt_gguf_raw("ortho_proj", 2, 4, 1, &[("blk.0.ortho_proj.basis", &[4, 1], GgmlType::F32, unit_bytes.clone())]),
        build_corrupt_gguf_raw("ortho_proj", 1, 4, 9, &[("blk.0.ortho_proj.basis", &[4, 1], GgmlType::F32, unit_bytes.clone())]),
        build_corrupt_gguf_raw("ortho_proj", 1, 4, 1, &[("blk.0.ortho_proj.basis", &[4, 1], GgmlType::F32, bad_norm_bytes)]),
        build_corrupt_gguf_raw("ortho_proj", 1, 4, 1, &[("blk.0.ortho_proj.threshold", &[1], GgmlType::F32, 0.0f32.to_le_bytes().to_vec())]),
        build_corrupt_gguf_raw("ortho_proj", 1, 4, 1, &[("blk.0.ortho_proj.basis", &[4, 1], GgmlType::F16, vec![0u8; 8])]),
        build_corrupt_gguf_raw(
            "ortho_proj",
            1,
            4,
            1,
            &[
                ("blk.0.ortho_proj.basis", &[4, 1], GgmlType::F32, unit_bytes),
                ("blk.0.ortho_proj.threshold", &[1], GgmlType::F32, neg_th_bytes),
            ],
        ),
        raw_bytes[..raw_bytes.len() / 2].to_vec(),
    ];
    for (ci, bad) in corrupt_cases.iter().enumerate() {
        check_invariant(
            SUITE,
            scenario,
            seed,
            70 + ci as u64,
            OrthoProjBasis::from_bytes(bad).is_err(),
            "OrthoProjBasis::from_bytes rejects corrupt/non-orthonormal/bad-schema/truncated GGUF",
            || format!("corrupt case {ci} unexpectedly accepted"),
        )?;
        checks += 1;
    }

    let lh = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let ph = rt_bytes.proj_hash_u64();
    let mode_keys = [
        0u64,
        composite_adapter_cache_key(lh, 1.0, 0, 0.0, OrthoProjMode::HalfSpace),
        composite_adapter_cache_key(0, 0.0, ph, 1.0, OrthoProjMode::HalfSpace),
        composite_adapter_cache_key(lh, 1.0, ph, 1.0, OrthoProjMode::HalfSpace),
    ];
    let mut pool = PagedKvPool::new(vec![true, false], 64, KvDtype::Q8, 16, 4);
    let mut seqs: [Option<(SeqKvState, Vec<i32>, u64)>; 2] = [None, None];
    let mut block_owner: BTreeMap<u32, u64> = BTreeMap::new();
    let prompt: Vec<i32> = (0..(KV_BLOCK_SIZE * 2))
        .map(|i| 100 + ((i as i32 + (seed as i32 & 7)) & 31))
        .collect();
    for step in 0..48u64 {
        let act = QUAD_KV_ACTS[rng.next_usize(QUAD_KV_ACTS.len())];
        let _ = apply_quad_kv_act(&mut pool, &mut seqs, &mut block_owner, &mode_keys, &prompt, act)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 90 + step, "4-mode kv dst", e))?;
        if let Err(e) = pool.check_invariants() {
            return Err(SimFailure::new(
                SUITE,
                scenario,
                seed,
                90 + step,
                "4-mode kv dst invariants",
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
        150,
        pool.active_dsa_blocks() == 0 && pool.free_swa_rings() == 4 && pool.check_invariants().is_ok(),
        "seeded 4-mode Radix KV DST has 0 cross-mode bleed and 0 leaked blocks/rings",
        || format!("active={} rings={}", pool.active_dsa_blocks(), pool.free_swa_rings()),
    )?;
    checks += 1;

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
        "ortho_proj_oracle deterministic replay matches bit-exact",
        || format!("replay=0x{t0_replay:016x} exp=0x{t0:016x}"),
    )?;
    report.checks_passed += 1;
    Ok(report)
}
