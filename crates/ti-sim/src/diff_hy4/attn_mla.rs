use std::collections::{BTreeMap, BTreeSet};
use ti_cpu::{SkCode, HY4_E};
use ti_engram::{engram_hash, ENGRAM_COLS, ENGRAM_ROWS_PER_PAGE, ENGRAM_ROW_BYTES, ENGRAM_ROW_DIM};
use ti_format::sha256::sha256;
use ti_format::{StrataProfile, STRATA_MAGIC, STRATA_NUM_SECTIONS, STRATA_PAGE_SIZE};
use ti_hy4::attn::{attention_layer, AttnPrecision, LayerAttnCache};
use ti_hy4::engram_layer::{apply_engram_layer, EngramRuntime};
use ti_hy4::gpu_runtime::{compute_hy4_runtime_reserve_bytes, plan_hy4_vram_budget, Hy4ScratchAliasLayout, Hy4ScratchPoolId, Hy4VramBudgetInput, MAX_PREFILL_CHUNK, VRAM_SAFE_PEAK_TARGET_BYTES, VRAM_WATCHDOG_CAP_BYTES};
use ti_hy4::vcache::align4k;
use ti_hy4::Hy4Weights;
use crate::harness::{check_invariant, SimFailure, SimRng, TempFileGuard};
use super::{rel_l2_f32, SUITE};

fn encode_zstd_raw_frame(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 32);
    out.extend_from_slice(&[0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x50]);
    if payload.is_empty() {
        out.extend_from_slice(&[0x01, 0x00, 0x00]);
        return out;
    }
    const MAX_RAW_BLK: usize = 128 * 1024;
    let mut pos = 0usize;
    while pos < payload.len() {
        let end = (pos + MAX_RAW_BLK).min(payload.len());
        let len = end - pos;
        let is_last = end == payload.len();
        let hdr = ((len as u32) << 3) | (if is_last { 1u32 } else { 0u32 });
        out.push((hdr & 0xFF) as u8);
        out.push(((hdr >> 8) & 0xFF) as u8);
        out.push(((hdr >> 16) & 0xFF) as u8);
        out.extend_from_slice(&payload[pos..end]);
        pos = end;
    }
    out
}

fn oracle_rmsnorm_f64(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let n = x.len();
    let ss: f64 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0 / (ss / (n as f64) + eps).sqrt();
    (0..n).map(|i| x[i] * inv * w[i]).collect()
}

fn oracle_rope64_f64(v: &mut [f64], pos: usize, theta: f64) {
    assert_eq!(v.len(), 64);
    for i in 0..32 {
        let freq = 1.0 / theta.powf((2 * i) as f64 / 64.0);
        let ang = (pos as f64) * freq;
        let sn = ang.sin();
        let cs = ang.cos();
        let x0 = v[2 * i];
        let x1 = v[2 * i + 1];
        v[2 * i] = x0 * cs - x1 * sn;
        v[2 * i + 1] = x0 * sn + x1 * cs;
    }
}

fn oracle_matvec_f64(w: &[f32], n: usize, k: usize, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; n];
    for r in 0..n {
        let mut s = 0.0f64;
        for c in 0..k {
            s += (w[r * k + c] as f64) * x[c];
        }
        out[r] = s;
    }
    out
}

struct OracleAttnState {
    kcache: Vec<[f64; 576]>,
    ivg: Vec<Vec<f64>>,
    pooled: Vec<Vec<f64>>,
}

#[allow(clippy::too_many_arguments)]
fn oracle_hy4_attention_layer_f64(
    tensors: &BTreeMap<String, Vec<f32>>,
    state: &mut OracleAttnState,
    il: usize,
    is_swa: bool,
    window: usize,
    nh: usize,
    hid: usize,
    q_lora: usize,
    kpool: usize,
    index_topk: usize,
    n_idx_head: usize,
    idx_dim: usize,
    p0: usize,
    t: usize,
    x: &mut [f64],
) {
    let nhc = 4usize;
    let rms_eps = 1e-5f64;
    let hc_eps = 1e-6f64;
    let hc_mag = 2.0f64;
    let theta = if is_swa { 1e4f64 } else { 1e7f64 };
    let l_p = format!("model.layers.{il}");
    let pa = format!("{l_p}.self_attn");

    let hfn = &tensors[&format!("{l_p}.hc_attn_layer.hc_pre.hc_fn")];
    let hsc = &tensors[&format!("{l_p}.hc_attn_layer.hc_pre.hc_scale")];
    let hbs = &tensors[&format!("{l_p}.hc_attn_layer.hc_pre.hc_base")];
    let in_ln: Vec<f64> = tensors[&format!("{l_p}.input_layernorm.weight")]
        .iter()
        .map(|&v| v as f64)
        .collect();

    let mut cur = vec![vec![0.0f64; hid]; t];
    let mut post = vec![[0.0f64; 4]; t];
    let k_hc = nhc * hid;
    for tok in 0..t {
        let xt = &x[tok * k_hc..(tok + 1) * k_hc];
        let ss: f64 = xt.iter().map(|&v| v * v).sum();
        let inv = 1.0 / (ss / (k_hc as f64) + rms_eps).sqrt();
        let mut pre = [0.0f64; 4];
        for h in 0..4 {
            let d1: f64 = (0..k_hc).map(|i| xt[i] * (hfn[h * k_hc + i] as f64)).sum();
            pre[h] = 1.0 / (1.0 + (-(d1 * inv * (hsc[0] as f64) + hbs[h] as f64)).exp()) + hc_eps;
            let d2: f64 = (0..k_hc)
                .map(|i| xt[i] * (hfn[(4 + h) * k_hc + i] as f64))
                .sum();
            post[tok][h] = hc_mag
                / (1.0 + (-(d2 * inv * (hsc[1] as f64) + hbs[4 + h] as f64)).exp())
                + hc_eps;
        }
        let mut mixed = vec![0.0f64; hid];
        for d in 0..hid {
            mixed[d] = (0..4).map(|h| pre[h] * xt[h * hid + d]).sum();
        }
        cur[tok] = oracle_rmsnorm_f64(&mixed, &in_ln, rms_eps);
    }

    let w_qa = &tensors[&format!("{pa}.q_a_proj.weight")];
    let qa_ln: Vec<f64> = tensors[&format!("{pa}.q_a_layernorm.weight")]
        .iter()
        .map(|&v| v as f64)
        .collect();
    let w_qb = &tensors[&format!("{pa}.q_b_proj.weight")];
    let w_gate = &tensors[&format!("{pa}.linear_gate.weight")];
    let w_kva = &tensors[&format!("{pa}.kv_a_proj_with_mqa.weight")];
    let kva_ln: Vec<f64> = tensors[&format!("{pa}.kv_a_layernorm.weight")]
        .iter()
        .map(|&v| v as f64)
        .collect();
    let w_kvb = &tensors[&format!("{pa}.kv_b_proj.weight")];
    let sinks = &tensors[&format!("{pa}.learnable_sink_param")];
    let w_o = &tensors[&format!("{pa}.o_proj.weight")];
    let post_ln: Vec<f64> = tensors[&format!("{pa}.post_proj_norm.weight")]
        .iter()
        .map(|&v| v as f64)
        .collect();

    let mut qr = Vec::with_capacity(t);
    let mut qa = Vec::with_capacity(t);
    let mut gate = Vec::with_capacity(t);
    for tok in 0..t {
        let pos = p0 + tok;
        let q_a = oracle_matvec_f64(w_qa, q_lora, hid, &cur[tok]);
        let qr_t = oracle_rmsnorm_f64(&q_a, &qa_ln, rms_eps);
        let q_b = oracle_matvec_f64(w_qb, nh * 256, q_lora, &qr_t);
        let gate_t = oracle_matvec_f64(w_gate, nh * 256, hid, &cur[tok]);
        let kv_a = oracle_matvec_f64(w_kva, 576, hid, &cur[tok]);
        let kv_norm = oracle_rmsnorm_f64(&kv_a[..512], &kva_ln, rms_eps);
        let mut k_pe = [0.0f64; 64];
        k_pe.copy_from_slice(&kv_a[512..576]);
        oracle_rope64_f64(&mut k_pe, pos, theta);
        let mut row576 = [0.0f64; 576];
        row576[..512].copy_from_slice(&kv_norm);
        row576[512..576].copy_from_slice(&k_pe);
        if state.kcache.len() <= pos {
            state.kcache.resize(pos + 1, [0.0f64; 576]);
        }
        state.kcache[pos] = row576;

        let mut qa_tok = vec![[0.0f64; 576]; nh];
        for h in 0..nh {
            let qb_h = &q_b[h * 256..(h + 1) * 256];
            let wk_base = h * 448 * 512;
            for k in 0..512 {
                let mut acc = 0.0f64;
                for i in 0..192 {
                    acc += qb_h[i] * (w_kvb[wk_base + i * 512 + k] as f64);
                }
                qa_tok[h][k] = acc;
            }
            let mut qpe = [0.0f64; 64];
            qpe.copy_from_slice(&qb_h[192..256]);
            oracle_rope64_f64(&mut qpe, pos, theta);
            qa_tok[h][512..576].copy_from_slice(&qpe);
        }
        qr.push(qr_t);
        qa.push(qa_tok);
        gate.push(gate_t);
    }

    let mut sparse_keys: Option<Vec<Vec<usize>>> = None;
    if !is_swa {
        let p_idx = format!("{pa}.compressed_indexer");
        let w_tk = &tensors[&format!("{p_idx}.token_key_projection.weight")];
        let tk_nw: Vec<f64> = tensors[&format!("{p_idx}.token_key_norm.weight")]
            .iter()
            .map(|&v| v as f64)
            .collect();
        let w_kv = &tensors[&format!("{p_idx}.key_value_projection.weight")];
        let w_kg = &tensors[&format!("{p_idx}.key_gate_projection.weight")];
        let ape = &tensors[&format!("{p_idx}.intra_group_ape")];
        let knw: Vec<f64> = tensors[&format!("{p_idx}.key_norm.weight")]
            .iter()
            .map(|&v| v as f64)
            .collect();
        for tok in 0..t {
            let pos = p0 + tok;
            let ik_f = oracle_matvec_f64(w_tk, idx_dim, hid, &cur[tok]);
            let ik_h = oracle_rmsnorm_f64(&ik_f, &tk_nw, rms_eps);
            let iv_f = oracle_matvec_f64(w_kv, idx_dim, idx_dim, &ik_h);
            let ig_f = oracle_matvec_f64(w_kg, idx_dim, idx_dim, &ik_h);
            let mut ivg_row = vec![0.0f64; 2 * idx_dim];
            ivg_row[..idx_dim].copy_from_slice(&iv_f);
            ivg_row[idx_dim..].copy_from_slice(&ig_f);
            if state.ivg.len() <= pos {
                state.ivg.resize(pos + 1, vec![0.0f64; 2 * idx_dim]);
            }
            state.ivg[pos] = ivg_row;
        }
        let g_lo = p0 / kpool;
        let n_grp_total = (p0 + t) / kpool;
        if state.pooled.len() < n_grp_total {
            state.pooled.resize(n_grp_total, vec![0.0f64; idx_dim]);
        }
        for g in g_lo..n_grp_total {
            let mut acc = vec![0.0f64; idx_dim];
            for d in 0..idx_dim {
                let mut l = [0.0f64; 4];
                let mut mx = f64::NEG_INFINITY;
                for j in 0..4 {
                    let v = state.ivg[4 * g + j][idx_dim + d] + (ape[j * idx_dim + d] as f64);
                    l[j] = v;
                    if v > mx {
                        mx = v;
                    }
                }
                let mut s = 0.0f64;
                for lv in &mut l {
                    *lv = (*lv - mx).exp();
                    s += *lv;
                }
                let mut wv = 0.0f64;
                for j in 0..4 {
                    wv += (l[j] / s) * state.ivg[4 * g + j][d];
                }
                acc[d] = wv;
            }
            let mut normed = oracle_rmsnorm_f64(&acc, &knw, rms_eps);
            oracle_rope64_f64(&mut normed[64..128], 4 * g, theta);
            state.pooled[g] = normed;
        }

        if p0 + t > index_topk {
            let w_iq = &tensors[&format!("{p_idx}.query_projection.weight")];
            let w_hw = &tensors[&format!("{p_idx}.head_weight_projection.weight")];
            let hscale = 1.0 / ((idx_dim * n_idx_head) as f64).sqrt();
            let n_top = index_topk / kpool - 1;
            let mut per_tok = Vec::with_capacity(t);
            for tok in 0..t {
                let pos = p0 + tok;
                let grp = pos / kpool;
                let mut iq = oracle_matvec_f64(w_iq, n_idx_head * idx_dim, q_lora, &qr[tok]);
                let hw = oracle_matvec_f64(w_hw, n_idx_head, hid, &cur[tok]);
                for h in 0..n_idx_head {
                    oracle_rope64_f64(&mut iq[h * idx_dim + 64..h * idx_dim + 128], pos, theta);
                }
                if grp <= n_top {
                    per_tok.push((0..=pos).collect());
                } else {
                    let mut scored: Vec<(f64, usize)> = (0..grp)
                        .map(|g| {
                            let pk = &state.pooled[g];
                            let mut res = 0.0f64;
                            for h in 0..n_idx_head {
                                let qh = &iq[h * idx_dim..(h + 1) * idx_dim];
                                let dsum: f64 = (0..idx_dim).map(|d| qh[d] * pk[d]).sum();
                                res += dsum.max(0.0) * hw[h] * hscale;
                            }
                            (res, g)
                        })
                        .collect();
                    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    let mut kl = Vec::new();
                    for &(_, g) in scored.iter().take(n_top) {
                        for j in 0..kpool {
                            kl.push(g * kpool + j);
                        }
                    }
                    for p_own in (grp * kpool)..=pos {
                        kl.push(p_own);
                    }
                    per_tok.push(kl);
                }
            }
            sparse_keys = Some(per_tok);
        }
    }

    for tok in 0..t {
        let pos = p0 + tok;
        let keys: Vec<usize> = if let Some(ref sk) = sparse_keys {
            sk[tok].clone()
        } else if is_swa {
            ((pos + 1).saturating_sub(window)..=pos).collect()
        } else {
            (0..=pos).collect()
        };
        let mut o_buf = vec![0.0f64; nh * 256];
        for h in 0..nh {
            let qa_h = &qa[tok][h];
            let mut max_s = sinks[h] as f64;
            let mut logits = Vec::with_capacity(keys.len());
            for &kp in &keys {
                let kr = &state.kcache[kp];
                let d: f64 = (0..576).map(|i| qa_h[i] * kr[i]).sum();
                let s = d * 0.0625;
                if s > max_s {
                    max_s = s;
                }
                logits.push((kp, s));
            }
            let mut l_sum = (sinks[h] as f64 - max_s).exp();
            let mut ctx = [0.0f64; 512];
            for &(kp, s) in &logits {
                let w_exp = (s - max_s).exp();
                l_sum += w_exp;
                let vr = &state.kcache[kp];
                for d in 0..512 {
                    ctx[d] += w_exp * vr[d];
                }
            }
            for v in &mut ctx {
                *v /= l_sum;
            }
            let wv_base = (h * 448 + 192) * 512;
            for j in 0..256 {
                let mut acc = 0.0f64;
                for d in 0..512 {
                    acc += (w_kvb[wv_base + j * 512 + d] as f64) * ctx[d];
                }
                let sig = 1.0 / (1.0 + (-gate[tok][h * 256 + j]).exp());
                o_buf[h * 256 + j] = acc * sig;
            }
        }
        let o_proj = oracle_matvec_f64(w_o, hid, nh * 256, &o_buf);
        let o_norm = oracle_rmsnorm_f64(&o_proj, &post_ln, rms_eps);
        for h in 0..nhc {
            for d in 0..hid {
                x[(tok * nhc + h) * hid + d] += o_norm[d] * post[tok][h];
            }
        }
    }
}

pub(super) fn run_hy4_attn_and_engram_layer_f64_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "hy4_attn_swa_dsa_and_engram_layer_f64_oracle";
    let mut rng = SimRng::new(seed ^ 0x4748_A77E);
    let mut checks = 0u64;

    const HID: usize = 256;
    const Q_LORA: usize = 256;
    const NH: usize = 2;
    const WINDOW: usize = 4;
    const KPOOL: usize = 4;
    const INDEX_TOPK: usize = 8;
    const N_IDX_HEAD: usize = 2;
    const IDX_DIM: usize = 128;
    const NHC: usize = 4;

    let mut tensors: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut s1_bytes: Vec<u8> = Vec::new();
    let mut manifest_entries: Vec<String> = Vec::new();
    let mut add_tensor = |name: String, shape: &[usize], vals: Vec<f32>| {
        let off = s1_bytes.len();
        let nbytes = vals.len() * 4;
        for &v in &vals {
            s1_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let shape_s = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<String>>()
            .join(",");
        manifest_entries.push(format!(
            "{{\"name\":\"{name}\",\"format\":\"F32\",\"shape\":[{shape_s}],\"offset\":{off},\"bytes\":{nbytes}}}"
        ));
        tensors.insert(name, vals);
    };

    let rand_vec = |n: usize, scale: f32, r: &mut SimRng| -> Vec<f32> {
        (0..n).map(|_| r.signed_f32(scale)).collect()
    };
    let pos_vec = |n: usize, lo: f32, span: f32, r: &mut SimRng| -> Vec<f32> {
        (0..n).map(|_| lo + r.next_f32() * span).collect()
    };

    for il in 0..2usize {
        let l_p = format!("model.layers.{il}");
        let pa = format!("{l_p}.self_attn");
        add_tensor(format!("{l_p}.hc_attn_layer.hc_pre.hc_fn"), &[8, NHC * HID], rand_vec(8 * NHC * HID, 0.12, &mut rng));
        add_tensor(format!("{l_p}.hc_attn_layer.hc_pre.hc_scale"), &[2], pos_vec(2, 0.4, 0.8, &mut rng));
        add_tensor(format!("{l_p}.hc_attn_layer.hc_pre.hc_base"), &[8], rand_vec(8, 0.3, &mut rng));
        add_tensor(format!("{l_p}.input_layernorm.weight"), &[HID], pos_vec(HID, 0.6, 0.8, &mut rng));
        add_tensor(format!("{pa}.q_a_proj.weight"), &[Q_LORA, HID], rand_vec(Q_LORA * HID, 0.12, &mut rng));
        add_tensor(format!("{pa}.q_a_layernorm.weight"), &[Q_LORA], pos_vec(Q_LORA, 0.6, 0.8, &mut rng));
        add_tensor(format!("{pa}.q_b_proj.weight"), &[NH * 256, Q_LORA], rand_vec(NH * 256 * Q_LORA, 0.10, &mut rng));
        add_tensor(format!("{pa}.linear_gate.weight"), &[NH * 256, HID], rand_vec(NH * 256 * HID, 0.10, &mut rng));
        add_tensor(format!("{pa}.kv_a_proj_with_mqa.weight"), &[576, HID], rand_vec(576 * HID, 0.10, &mut rng));
        add_tensor(format!("{pa}.kv_a_layernorm.weight"), &[512], pos_vec(512, 0.6, 0.8, &mut rng));
        add_tensor(format!("{pa}.kv_b_proj.weight"), &[NH * 448, 512], rand_vec(NH * 448 * 512, 0.08, &mut rng));
        add_tensor(format!("{pa}.learnable_sink_param"), &[NH], rand_vec(NH, 0.5, &mut rng));
        add_tensor(format!("{pa}.o_proj.weight"), &[HID, NH * 256], rand_vec(HID * NH * 256, 0.08, &mut rng));
        add_tensor(format!("{pa}.post_proj_norm.weight"), &[HID], pos_vec(HID, 0.6, 0.8, &mut rng));

        if il == 1 {
            let p_idx = format!("{pa}.compressed_indexer");
            add_tensor(format!("{p_idx}.token_key_projection.weight"), &[IDX_DIM, HID], rand_vec(IDX_DIM * HID, 0.15, &mut rng));
            add_tensor(format!("{p_idx}.token_key_norm.weight"), &[IDX_DIM], pos_vec(IDX_DIM, 0.6, 0.8, &mut rng));
            add_tensor(format!("{p_idx}.key_value_projection.weight"), &[IDX_DIM, IDX_DIM], rand_vec(IDX_DIM * IDX_DIM, 0.15, &mut rng));
            add_tensor(format!("{p_idx}.key_gate_projection.weight"), &[IDX_DIM, IDX_DIM], rand_vec(IDX_DIM * IDX_DIM, 0.15, &mut rng));
            add_tensor(format!("{p_idx}.intra_group_ape"), &[4 * IDX_DIM], rand_vec(4 * IDX_DIM, 0.4, &mut rng));
            add_tensor(format!("{p_idx}.key_norm.weight"), &[IDX_DIM], pos_vec(IDX_DIM, 0.6, 0.8, &mut rng));
            add_tensor(format!("{p_idx}.query_projection.weight"), &[N_IDX_HEAD * IDX_DIM, Q_LORA], rand_vec(N_IDX_HEAD * IDX_DIM * Q_LORA, 0.15, &mut rng));
            add_tensor(format!("{p_idx}.head_weight_projection.weight"), &[N_IDX_HEAD, HID], rand_vec(N_IDX_HEAD * HID, 0.2, &mut rng));

            let pe = format!("{l_p}.engram_layer");
            let er_dim = ENGRAM_COLS * ENGRAM_ROW_DIM;
            for c in 0..ENGRAM_COLS {
                add_tensor(format!("{pe}.lookup_per_head_norms.{c}.weight"), &[ENGRAM_ROW_DIM], pos_vec(ENGRAM_ROW_DIM, 0.6, 0.8, &mut rng));
            }
            for j in 0..NHC {
                add_tensor(format!("{pe}.key_projs.{j}.weight"), &[HID, er_dim], rand_vec(HID * er_dim, 0.08, &mut rng));
                add_tensor(format!("{pe}.key_projs.{j}.bias"), &[HID], rand_vec(HID, 0.2, &mut rng));
                add_tensor(format!("{pe}.norm_key.{j}.weight"), &[HID], pos_vec(HID, 0.5, 0.9, &mut rng));
                add_tensor(format!("{pe}.norm_query.{j}.weight"), &[HID], pos_vec(HID, 0.5, 0.9, &mut rng));
                add_tensor(format!("{pe}.unified_per_hc_scales.{j}"), &[HID], rand_vec(HID, 0.3, &mut rng));
            }
            add_tensor(format!("{pe}.value_proj.weight"), &[HID, er_dim], rand_vec(HID * er_dim, 0.08, &mut rng));
            add_tensor(format!("{pe}.value_proj.bias"), &[HID], rand_vec(HID, 0.2, &mut rng));
            add_tensor(format!("{pe}.unified_pre_gamma"), &[HID], pos_vec(HID, 0.5, 0.8, &mut rng));
        }
    }

    let n_eng_pages = 2u64;
    let n_eng_rows = n_eng_pages * ENGRAM_ROWS_PER_PAGE;
    let mut shard = vec![0u8; (1 + n_eng_pages as usize) * STRATA_PAGE_SIZE];
    shard[0..8].copy_from_slice(&STRATA_MAGIC);
    shard[8..12].copy_from_slice(&1u32.to_le_bytes());
    shard[12..14].copy_from_slice(&(StrataProfile::EngramShard as u16).to_le_bytes());
    shard[14..16].copy_from_slice(&(STRATA_NUM_SECTIONS as u16).to_le_bytes());
    let mut eng_scales = vec![0.0f32; n_eng_rows as usize];
    let mut eng_qs = vec![[0i8; ENGRAM_ROW_DIM]; n_eng_rows as usize];
    for r in 0..n_eng_rows as usize {
        let page = r / (ENGRAM_ROWS_PER_PAGE as usize);
        let in_p = r % (ENGRAM_ROWS_PER_PAGE as usize);
        let off = STRATA_PAGE_SIZE + page * STRATA_PAGE_SIZE + in_p * ENGRAM_ROW_BYTES;
        let sc = 0.04f32 + rng.next_f32() * 0.6;
        eng_scales[r] = sc;
        shard[off..off + 4].copy_from_slice(&sc.to_le_bytes());
        for k in 0..ENGRAM_ROW_DIM {
            let q = rng.range_i32(-120, 120) as i8;
            eng_qs[r][k] = q;
            shard[off + 4 + k] = q as u8;
        }
    }
    let shard_sha = sha256(&shard[STRATA_PAGE_SIZE..]);
    let s4_hdr = 0x10 + 4 * 64;
    shard[s4_hdr..s4_hdr + 8].copy_from_slice(&(STRATA_PAGE_SIZE as u64).to_le_bytes());
    shard[s4_hdr + 8..s4_hdr + 16].copy_from_slice(&(n_eng_pages * STRATA_PAGE_SIZE as u64).to_le_bytes());
    shard[s4_hdr + 16..s4_hdr + 48].copy_from_slice(&shard_sha);

    let primes = [7u64; ENGRAM_COLS];
    let offs: [i64; ENGRAM_COLS] = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60];
    let token_map: [i32; 8] = [10, 11, 12, 13, 14, 15, -1, 17];
    let mult: [u64; 3] = [3, 5, 7];
    let manifest_json = format!(
        concat!(
            "{{\"config\":{{\"text_config\":{{",
            "\"num_hidden_layers\":2,\"hidden_size\":256,\"hc_mult\":4,\"vocab_size\":64,",
            "\"rms_norm_eps\":1e-5,\"hc_eps\":1e-6,\"hc_magnitude\":2.0,",
            "\"q_lora_rank\":256,\"kv_lora_rank\":512,\"qk_nope_head_dim\":192,\"qk_rope_head_dim\":64,",
            "\"qk_head_dim\":256,\"v_head_dim\":256,\"sliding_window\":4,",
            "\"compressed_indexer_compress_ratio\":4,\"index_topk\":8,",
            "\"compressed_indexer_num_attention_heads\":2,\"compressed_indexer_head_dim\":128,",
            "\"swiglu_limit\":10.0,\"routed_scaling_factor\":3.998,\"n_routed_experts\":512,",
            "\"num_experts_per_tok\":16,\"num_attention_heads\":2,\"swa_num_attention_heads\":2,",
            "\"bos_token_id\":1,\"eos_token_id\":2,",
            "\"rope_parameters\":{{\"deepseek_sparse_attention\":{{\"rope_theta\":10000000.0}},\"sliding_attention\":{{\"rope_theta\":10000.0}}}},",
            "\"layer_types\":[\"sliding_attention\",\"deepseek_sparse_attention\"]",
            "}}}},",
            "\"engram_meta\":{{",
            "\"ple_layers\":[1],\"ple_ngram_size\":3,\"ple_heads_per_ngram\":8,\"engram_pad_id\":1,",
            "\"engram_token_map\":[10,11,12,13,14,15,-1,17],\"ple_layer_multipliers\":[3,5,7],",
            "\"ple_head_vocab_sizes\":[7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7],",
            "\"ple_head_offsets\":[0,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60]",
            "}},",
            "\"trunk_tensors\":[{}]",
            "}}"
        ),
        manifest_entries.join(",")
    );
    let s0_zstd = encode_zstd_raw_frame(manifest_json.as_bytes());
    let s0_off = STRATA_PAGE_SIZE;
    let s1_off = align4k(s0_off + s0_zstd.len());
    let s2_off = align4k(s1_off + s1_bytes.len());
    let s3_off = s2_off + STRATA_PAGE_SIZE;
    let s3_len = HY4_E * 32;
    let total_len = align4k(s3_off + s3_len);

    let mut strata = vec![0u8; total_len];
    strata[0..8].copy_from_slice(&STRATA_MAGIC);
    strata[8..12].copy_from_slice(&1u32.to_le_bytes());
    strata[12..14].copy_from_slice(&(StrataProfile::Tiered as u16).to_le_bytes());
    strata[14..16].copy_from_slice(&(STRATA_NUM_SECTIONS as u16).to_le_bytes());
    strata[0x190..0x1B0].copy_from_slice(&shard_sha);

    let write_sec = |buf: &mut [u8], idx: usize, off: usize, len: usize| {
        let h = 0x10 + idx * 64;
        buf[h..h + 8].copy_from_slice(&(off as u64).to_le_bytes());
        buf[h + 8..h + 16].copy_from_slice(&(len as u64).to_le_bytes());
    };
    write_sec(&mut strata, 0, s0_off, s0_zstd.len());
    write_sec(&mut strata, 1, s1_off, s1_bytes.len());
    write_sec(&mut strata, 2, s2_off, STRATA_PAGE_SIZE);
    write_sec(&mut strata, 3, s3_off, s3_len);

    strata[s0_off..s0_off + s0_zstd.len()].copy_from_slice(&s0_zstd);
    strata[s1_off..s1_off + s1_bytes.len()].copy_from_slice(&s1_bytes);

    let seeded_row = 3u64;
    let s2 = &mut strata[s2_off..s2_off + STRATA_PAGE_SIZE];
    s2[0..4].copy_from_slice(b"ENGR");
    s2[4..8].copy_from_slice(&8u32.to_le_bytes());
    s2[8..12].copy_from_slice(&1u32.to_le_bytes());
    s2[12..16].copy_from_slice(&(ENGRAM_ROW_BYTES as u32).to_le_bytes());
    s2[16..48].copy_from_slice(&shard_sha);
    s2[64..72].copy_from_slice(&seeded_row.to_le_bytes());
    s2[72..76].copy_from_slice(&0u32.to_le_bytes());
    let seed_off = STRATA_PAGE_SIZE + (seeded_row as usize) * ENGRAM_ROW_BYTES;
    s2[128..128 + ENGRAM_ROW_BYTES].copy_from_slice(&shard[seed_off..seed_off + ENGRAM_ROW_BYTES]);

    for eid in 0..HY4_E {
        let p = s3_off + eid * 32;
        strata[p..p + 2].copy_from_slice(&(eid as u16).to_le_bytes());
        strata[p + 2] = SkCode::S4K as u8;
        strata[p + 3] = SkCode::S4K as u8;
    }

    let strata_guard = TempFileGuard::new("hy4_synth_trunk", seed, "strata");
    let shard_guard = TempFileGuard::new("hy4_synth_engram", seed, "strata");
    std::fs::write(strata_guard.path(), &strata).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "write synth strata", e.to_string())
    })?;
    std::fs::write(shard_guard.path(), &shard).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "write synth engram shard", e.to_string())
    })?;

    let weights = Hy4Weights::open(strata_guard.path(), true, Some(0), 2).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 1, "Hy4Weights::open", e)
    })?;
    let eng_rt = EngramRuntime::open(shard_guard.path(), &weights.sf).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 2, "EngramRuntime::open", e)
    })?;

    {
        let t_total = 6usize;
        let x_init: Vec<f32> = rand_vec(t_total * NHC * HID, 0.8, &mut rng);
        let mut x_got = x_init.clone();
        let mut x_q8 = x_init.clone();
        let mut x_ref: Vec<f64> = x_init.iter().map(|&v| v as f64).collect();
        let mut cache_f32 = LayerAttnCache::new(true, WINDOW);
        let mut cache_q8 = LayerAttnCache::new(true, WINDOW);
        let mut o_state = OracleAttnState {
            kcache: Vec::new(),
            ivg: Vec::new(),
            pooled: Vec::new(),
        };
        let s4 = 4 * NHC * HID;
        let s5 = 5 * NHC * HID;
        attention_layer(&weights, &mut cache_f32, 0, 0, 4, &mut x_got[..s4], AttnPrecision::default())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "SWA prefill", e))?;
        attention_layer(&weights, &mut cache_f32, 0, 4, 1, &mut x_got[s4..s5], AttnPrecision::default())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "SWA wrap decode 4", e))?;
        attention_layer(&weights, &mut cache_f32, 0, 5, 1, &mut x_got[s5..], AttnPrecision::default())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "SWA wrap decode 5", e))?;

        let prec_q8 = AttnPrecision { kv_q8: true, fp16_act: true };
        attention_layer(&weights, &mut cache_q8, 0, 0, 4, &mut x_q8[..s4], prec_q8)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "SWA q8 prefill", e))?;
        attention_layer(&weights, &mut cache_q8, 0, 4, 1, &mut x_q8[s4..s5], prec_q8)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "SWA q8 wrap decode 4", e))?;
        attention_layer(&weights, &mut cache_q8, 0, 5, 1, &mut x_q8[s5..], prec_q8)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "SWA q8 wrap decode 5", e))?;

        oracle_hy4_attention_layer_f64(
            &tensors, &mut o_state, 0, true, WINDOW, NH, HID, Q_LORA, KPOOL, INDEX_TOPK, N_IDX_HEAD, IDX_DIM, 0, 4, &mut x_ref[..s4],
        );
        oracle_hy4_attention_layer_f64(
            &tensors, &mut o_state, 0, true, WINDOW, NH, HID, Q_LORA, KPOOL, INDEX_TOPK, N_IDX_HEAD, IDX_DIM, 4, 1, &mut x_ref[s4..s5],
        );
        oracle_hy4_attention_layer_f64(
            &tensors, &mut o_state, 0, true, WINDOW, NH, HID, Q_LORA, KPOOL, INDEX_TOPK, N_IDX_HEAD, IDX_DIM, 5, 1, &mut x_ref[s5..],
        );
        let x_ref_f32: Vec<f32> = x_ref.iter().map(|&v| v as f32).collect();
        let err_swa = rel_l2_f32(&x_got, &x_ref_f32);
        let err_swa_q8 = rel_l2_f32(&x_q8, &x_ref_f32);
        check_invariant(
            SUITE,
            scenario,
            seed,
            7,
            x_got.iter().all(|v| v.is_finite())
                && x_q8.iter().all(|v| v.is_finite())
                && err_swa < 1e-4
                && err_swa_q8 < 5e-2,
            "Hy4 SWA attention_layer (prefill + single-token ring wrap, FP32 & KvQ8/FP16) matches pure-f64 oracle",
            || format!("err_swa={err_swa:.3e} err_swa_q8={err_swa_q8:.3e}"),
        )?;
        checks += 2;

        let mut x_mt = x_init.clone();
        let mut x_mt_q8 = x_init.clone();
        let mut cache_mt = LayerAttnCache::new(true, WINDOW);
        let mut cache_mt_q8 = LayerAttnCache::new(true, WINDOW);
        attention_layer(&weights, &mut cache_mt, 0, 0, 4, &mut x_mt[..s4], AttnPrecision::default())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "SWA mt prefill", e))?;
        attention_layer(&weights, &mut cache_mt, 0, 4, 2, &mut x_mt[s4..], AttnPrecision::default())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "SWA mt ring wrap p0=4 t=2", e))?;
        attention_layer(&weights, &mut cache_mt_q8, 0, 0, 4, &mut x_mt_q8[..s4], prec_q8)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "SWA mt q8 prefill", e))?;
        attention_layer(&weights, &mut cache_mt_q8, 0, 4, 2, &mut x_mt_q8[s4..], prec_q8)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "SWA mt q8 ring wrap p0=4 t=2", e))?;
        let err_mt = rel_l2_f32(&x_mt, &x_ref_f32);
        let err_mt_vs_1t = rel_l2_f32(&x_mt, &x_got);
        let err_mt_q8 = rel_l2_f32(&x_mt_q8, &x_ref_f32);
        check_invariant(
            SUITE,
            scenario,
            seed,
            8,
            x_mt.iter().all(|v| v.is_finite())
                && x_mt_q8.iter().all(|v| v.is_finite())
                && err_mt < 1e-4
                && err_mt_vs_1t < 1e-5
                && err_mt_q8 < 5e-2,
            "Hy4 SWA multi-token ring wrap (p0=4, t=2, window=4, FP32 & KvQ8/FP16) matches pure-f64 oracle",
            || format!("err_mt={err_mt:.3e} err_mt_vs_1t={err_mt_vs_1t:.3e} err_mt_q8={err_mt_q8:.3e}"),
        )?;
        checks += 3;

        let t_over = 8usize;
        let x_over_init: Vec<f32> = rand_vec(t_over * NHC * HID, 0.8, &mut rng);
        let mut x_over = x_over_init.clone();
        let mut x_over_q8 = x_over_init.clone();
        let mut x_over_ref: Vec<f64> = x_over_init.iter().map(|&v| v as f64).collect();
        let mut cache_over = LayerAttnCache::new(true, WINDOW);
        let mut cache_over_q8 = LayerAttnCache::new(true, WINDOW);
        let mut o_over = OracleAttnState {
            kcache: Vec::new(),
            ivg: Vec::new(),
            pooled: Vec::new(),
        };
        let s6 = 6 * NHC * HID;
        attention_layer(&weights, &mut cache_over, 0, 0, 6, &mut x_over[..s6], AttnPrecision::default())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "SWA t>window p0=0 t=6", e))?;
        attention_layer(&weights, &mut cache_over, 0, 6, 2, &mut x_over[s6..], AttnPrecision::default())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "SWA t>window followup p0=6 t=2", e))?;
        attention_layer(&weights, &mut cache_over_q8, 0, 0, 6, &mut x_over_q8[..s6], prec_q8)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "SWA q8 t>window p0=0 t=6", e))?;
        attention_layer(&weights, &mut cache_over_q8, 0, 6, 2, &mut x_over_q8[s6..], prec_q8)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "SWA q8 t>window followup p0=6 t=2", e))?;
        oracle_hy4_attention_layer_f64(
            &tensors, &mut o_over, 0, true, WINDOW, NH, HID, Q_LORA, KPOOL, INDEX_TOPK, N_IDX_HEAD, IDX_DIM, 0, 6, &mut x_over_ref[..s6],
        );
        oracle_hy4_attention_layer_f64(
            &tensors, &mut o_over, 0, true, WINDOW, NH, HID, Q_LORA, KPOOL, INDEX_TOPK, N_IDX_HEAD, IDX_DIM, 6, 2, &mut x_over_ref[s6..],
        );
        let x_over_ref_f32: Vec<f32> = x_over_ref.iter().map(|&v| v as f32).collect();
        let err_over = rel_l2_f32(&x_over, &x_over_ref_f32);
        let err_over_q8 = rel_l2_f32(&x_over_q8, &x_over_ref_f32);
        check_invariant(
            SUITE,
            scenario,
            seed,
            9,
            x_over.iter().all(|v| v.is_finite())
                && x_over_q8.iter().all(|v| v.is_finite())
                && err_over < 1e-4
                && err_over_q8 < 5e-2,
            "Hy4 SWA t>window single-call prefill (p0=0, t=6 > window=4) + multi-token wrap (p0=6, t=2) matches pure-f64 oracle",
            || format!("err_over={err_over:.3e} err_over_q8={err_over_q8:.3e}"),
        )?;
        checks += 2;
    }

    {
        let t_total = 12usize;
        let x_init: Vec<f32> = rand_vec(t_total * NHC * HID, 0.8, &mut rng);
        let mut x_got = x_init.clone();
        let mut x_q8 = x_init.clone();
        let mut x_ref: Vec<f64> = x_init.iter().map(|&v| v as f64).collect();
        let mut cache_dsa = LayerAttnCache::new(false, WINDOW);
        let mut cache_dsa_q8 = LayerAttnCache::new(false, WINDOW);
        let mut o_state = OracleAttnState {
            kcache: Vec::new(),
            ivg: Vec::new(),
            pooled: Vec::new(),
        };
        let s10 = 10 * NHC * HID;
        attention_layer(&weights, &mut cache_dsa, 1, 0, 10, &mut x_got[..s10], AttnPrecision::default())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "DSA prefill > index_topk", e))?;
        attention_layer(&weights, &mut cache_dsa, 1, 10, 2, &mut x_got[s10..], AttnPrecision::default())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 11, "DSA decode > index_topk", e))?;

        let prec_q8 = AttnPrecision { kv_q8: true, fp16_act: true };
        attention_layer(&weights, &mut cache_dsa_q8, 1, 0, 10, &mut x_q8[..s10], prec_q8)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12, "DSA q8 prefill", e))?;
        attention_layer(&weights, &mut cache_dsa_q8, 1, 10, 2, &mut x_q8[s10..], prec_q8)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 13, "DSA q8 decode", e))?;

        oracle_hy4_attention_layer_f64(
            &tensors, &mut o_state, 1, false, WINDOW, NH, HID, Q_LORA, KPOOL, INDEX_TOPK, N_IDX_HEAD, IDX_DIM, 0, 10, &mut x_ref[..s10],
        );
        oracle_hy4_attention_layer_f64(
            &tensors, &mut o_state, 1, false, WINDOW, NH, HID, Q_LORA, KPOOL, INDEX_TOPK, N_IDX_HEAD, IDX_DIM, 10, 2, &mut x_ref[s10..],
        );
        let x_ref_f32: Vec<f32> = x_ref.iter().map(|&v| v as f32).collect();
        let err_dsa = rel_l2_f32(&x_got, &x_ref_f32);
        let err_dsa_q8 = rel_l2_f32(&x_q8, &x_ref_f32);
        check_invariant(
            SUITE,
            scenario,
            seed,
            14,
            x_got.iter().all(|v| v.is_finite())
                && x_q8.iter().all(|v| v.is_finite())
                && cache_dsa.pooled.len() >= 3 * IDX_DIM
                && err_dsa < 2e-4
                && err_dsa_q8 < 5e-2,
            "Hy4 DSA sparse attention_layer (kpool=4 + index_topk=8 indexer + FP32 & KvQ8/FP16) matches pure-f64 oracle",
            || {
                format!(
                    "err_dsa={err_dsa:.3e} err_dsa_q8={err_dsa_q8:.3e} pooled_len={}",
                    cache_dsa.pooled.len()
                )
            },
        )?;
        checks += 2;
    }

    {
        let toks = [0i32, 2, 3, 5, 6];
        let p0 = 2usize;
        let t = 3usize;
        let mut rids = vec![0u64; t * ENGRAM_COLS];
        let mut valid = vec![0u8; t * ENGRAM_COLS];
        engram_hash(&weights.manifest.engram, 0, &toks, p0, p0 + t, &mut rids, &mut valid);
        let mut raw_probe = vec![0u8; t * ENGRAM_COLS * ENGRAM_ROW_BYTES];
        let probe_stats = eng_rt.reader.fetch_raw(&rids, &mut raw_probe).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 19, "EngramReader::fetch_raw probe", e)
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            19,
            eng_rt.reader.seed_rows() == 1
                && probe_stats.seed_hits >= 1
                && probe_stats.fsdax_misses >= 1,
            "EngramRuntime exercises both Section-2 seed hit and FSDAX miss paths",
            || {
                format!(
                    "seed_rows={} hits={} misses={}",
                    eng_rt.reader.seed_rows(),
                    probe_stats.seed_hits,
                    probe_stats.fsdax_misses
                )
            },
        )?;

        let x_init: Vec<f32> = rand_vec(t * NHC * HID, 0.8, &mut rng);
        let mut x_got = x_init.clone();
        apply_engram_layer(&weights, &eng_rt, 0, 1, &toks, p0, t, &mut x_got)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20, "apply_engram_layer", e))?;

        let inv_tok_off = 2 * NHC * HID;
        check_invariant(
            SUITE,
            scenario,
            seed,
            21,
            x_got[inv_tok_off..]
                .iter()
                .zip(&x_init[inv_tok_off..])
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "apply_engram_layer leaves unmapped invalid token row bit-identically untouched",
            || "invalid engram token modified output".to_string(),
        )?;

        let pe = "model.layers.1.engram_layer";
        let er_dim = ENGRAM_COLS * ENGRAM_ROW_DIM;
        let eps = 1.1920929e-7f64;
        let mut x_ref: Vec<f64> = x_init.iter().map(|&v| v as f64).collect();
        let w_val = &tensors[&format!("{pe}.value_proj.weight")];
        let b_val = &tensors[&format!("{pe}.value_proj.bias")];
        let pre_gamma = &tensors[&format!("{pe}.unified_pre_gamma")];
        for tok in 0..2usize {
            let pos = p0 + tok;
            let u0 = token_map[toks[pos] as usize] as u64;
            let u1 = token_map[toks[pos - 1] as usize] as u64;
            let u2 = token_map[toks[pos - 2] as usize] as u64;
            let h1 = u0.wrapping_mul(mult[0]) ^ u1.wrapping_mul(mult[1]);
            let h2 = h1 ^ u2.wrapping_mul(mult[2]);
            let mut er = vec![0.0f64; er_dim];
            for c in 0..ENGRAM_COLS {
                let h = if c < 8 { h1 } else { h2 };
                let rid = ((h % primes[c]) + (offs[c] as u64)) as usize;
                let sc = eng_scales[rid] as f64;
                let raw96: Vec<f64> = eng_qs[rid].iter().map(|&q| (q as f64) * sc).collect();
                let nw: Vec<f64> = tensors[&format!("{pe}.lookup_per_head_norms.{c}.weight")]
                    .iter()
                    .map(|&v| v as f64)
                    .collect();
                let normed = oracle_rmsnorm_f64(&raw96, &nw, eps);
                er[c * ENGRAM_ROW_DIM..(c + 1) * ENGRAM_ROW_DIM].copy_from_slice(&normed);
            }
            let val_raw = oracle_matvec_f64(w_val, HID, er_dim, &er);
            let vv: Vec<f64> = (0..HID).map(|d| val_raw[d] + b_val[d] as f64).collect();
            let sv: f64 = vv.iter().map(|&v| v * v).sum();
            let vi = 1.0 / (sv / (HID as f64) + eps).sqrt();
            for j in 0..NHC {
                let w_k = &tensors[&format!("{pe}.key_projs.{j}.weight")];
                let b_k = &tensors[&format!("{pe}.key_projs.{j}.bias")];
                let nk = &tensors[&format!("{pe}.norm_key.{j}.weight")];
                let nq = &tensors[&format!("{pe}.norm_query.{j}.weight")];
                let hc = &tensors[&format!("{pe}.unified_per_hc_scales.{j}")];
                let k_raw = oracle_matvec_f64(w_k, HID, er_dim, &er);
                let kk: Vec<f64> = (0..HID).map(|d| k_raw[d] + b_k[d] as f64).collect();
                let xs = &mut x_ref[(tok * NHC + j) * HID..(tok * NHC + j + 1) * HID];
                let sx: f64 = xs.iter().map(|&v| v * v).sum();
                let sk: f64 = kk.iter().map(|&v| v * v).sum();
                let xi = 1.0 / (sx / (HID as f64) + eps).sqrt();
                let ki = 1.0 / (sk / (HID as f64) + eps).sqrt();
                let mut dot = 0.0f64;
                for d in 0..HID {
                    dot += (xs[d] * xi) * (kk[d] * ki) * ((nk[d] * nq[d]) as f64);
                }
                dot /= (HID as f64).sqrt();
                let mag = dot.abs().max(1e-6).sqrt();
                let gate = 1.0 / (1.0 + (-(if dot < 0.0 { -mag } else { mag })).exp());
                for d in 0..HID {
                    xs[d] += (vv[d] * vi * (pre_gamma[d] as f64)) * (gate + hc[d] as f64);
                }
            }
        }
        let x_ref_f32: Vec<f32> = x_ref.iter().map(|&v| v as f32).collect();
        let err_eng = rel_l2_f32(&x_got, &x_ref_f32);
        check_invariant(
            SUITE,
            scenario,
            seed,
            22,
            x_got.iter().all(|v| v.is_finite()) && err_eng < 1e-4,
            "Hy4 apply_engram_layer (seed hit + FSDAX miss + 4-stream HC gating) matches pure-f64 oracle",
            || format!("err_eng={err_eng:.3e}"),
        )?;
        checks += 3;
    }

    Ok(checks)
}

fn f32_order_key(x: f32) -> u32 {
    let bits = x.to_bits();
    if (bits >> 31) != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

fn oracle_radix22_topk_groups(scores: &[f32], n_top: usize) -> Vec<usize> {
    let n = scores.len();
    if n_top == 0 || n == 0 {
        return Vec::new();
    }
    if n <= n_top {
        return (0..n).collect();
    }
    let keys: Vec<u32> = scores.iter().map(|&s| f32_order_key(s)).collect();
    let mut hist0 = [0usize; 2048];
    for &k in &keys {
        hist0[(k >> 21) as usize] += 1;
    }
    let mut rem = n_top;
    let mut top11 = 0u32;
    for b in (0..2048usize).rev() {
        let c = hist0[b];
        if c >= rem {
            top11 = b as u32;
            break;
        }
        rem -= c;
    }
    let mut hist1 = [0usize; 2048];
    for &k in &keys {
        if (k >> 21) == top11 {
            hist1[((k >> 10) & 0x7FF) as usize] += 1;
        }
    }
    let mut mid11 = 0u32;
    for b in (0..2048usize).rev() {
        let c = hist1[b];
        if c >= rem {
            mid11 = b as u32;
            break;
        }
        rem -= c;
    }
    let pivot22 = (top11 << 11) | mid11;
    let mut selected = Vec::with_capacity(n_top);
    let mut eq_bucket: Vec<(u32, usize)> = Vec::new();
    for (g, &k) in keys.iter().enumerate() {
        let hi22 = k >> 10;
        if hi22 > pivot22 {
            selected.push(g);
        } else if hi22 == pivot22 {
            eq_bucket.push((k, g));
        }
    }
    eq_bucket.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let need = n_top.saturating_sub(selected.len());
    for &(_, g) in eq_bucket.iter().take(need) {
        selected.push(g);
    }
    selected.sort_unstable();
    selected
}

fn oracle_pool_group_f64(
    ivg_rows: &[&[f64]],
    ape: &[f64],
    knw: &[f64],
    g: usize,
    idx_dim: usize,
    rms_eps: f64,
    theta: f64,
) -> Vec<f64> {
    assert_eq!(ivg_rows.len(), 4);
    let mut acc = vec![0.0f64; idx_dim];
    for d in 0..idx_dim {
        let mut l = [0.0f64; 4];
        let mut mx = f64::NEG_INFINITY;
        for j in 0..4 {
            let v = ivg_rows[j][idx_dim + d] + ape[j * idx_dim + d];
            l[j] = v;
            if v > mx {
                mx = v;
            }
        }
        let mut s = 0.0f64;
        for j in 0..4 {
            l[j] = (l[j] - mx).exp();
            s += l[j];
        }
        let mut wv = 0.0f64;
        for j in 0..4 {
            wv += (l[j] / s) * ivg_rows[j][d];
        }
        acc[d] = wv;
    }
    let mut normed = oracle_rmsnorm_f64(&acc, knw, rms_eps);
    if idx_dim >= 128 {
        oracle_rope64_f64(&mut normed[64..128], 4 * g, theta);
    }
    normed
}

pub(super) fn run_hy4_w9_dsa_indexer_oracle_dst(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "hy4_w9_dsa_indexer_oracle_dst";
    let mut rng = SimRng::new(seed ^ 0x5739_3141_4453_4131);
    let mut checks = 0u64;
    let mut trace_hash = 0xcbf2_9ce4_8422_2325u64;
    let fold_u64 = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };

    let special_vals: [f32; 14] = [
        -1.0e6,
        -2.5,
        -1.0,
        -1.0e-38,
        -0.0,
        0.0,
        1.0e-38,
        0.25,
        1.0,
        1.0 + f32::EPSILON,
        1.0 + 2.0 * f32::EPSILON,
        2.5,
        1.0e3,
        1.0e6,
    ];
    let mut order_bijection_ok = true;
    for i in 0..special_vals.len() {
        for j in 0..special_vals.len() {
            let a = special_vals[i];
            let b = special_vals[j];
            if a.total_cmp(&b) != f32_order_key(a).cmp(&f32_order_key(b)) {
                order_bijection_ok = false;
            }
        }
    }
    let mut adv_scores = vec![0.0f32; 96];
    let tie_val = (rng.next_f64() * 2.0 - 1.0) as f32;
    for (g, s) in adv_scores.iter_mut().enumerate() {
        *s = match g % 7 {
            0 => tie_val,
            1 => f32::from_bits(tie_val.to_bits().wrapping_add((g & 3) as u32)),
            2 => -0.0,
            3 => 0.0,
            _ => (rng.next_f64() * 4.0 - 2.0) as f32,
        };
    }
    let n_top_adv = 17usize;
    let mut ref_scored: Vec<(f32, usize)> = adv_scores
        .iter()
        .enumerate()
        .map(|(g, &s)| (s, g))
        .collect();
    ref_scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut ref_top: Vec<usize> = ref_scored.iter().take(n_top_adv).map(|&(_, g)| g).collect();
    ref_top.sort_unstable();
    let radix_top = oracle_radix22_topk_groups(&adv_scores, n_top_adv);
    for &g in &radix_top {
        fold_u64(&mut trace_hash, g as u64);
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        order_bijection_ok && radix_top == ref_top,
        "2-pass 11-bit IEEE-754 radix select matches attn.rs total_cmp + ascending group tie-break across +/-0, ULP neighbors, and boundary ties",
        || format!("bij={order_bijection_ok} radix={radix_top:?} ref={ref_top:?}"),
    )?;
    checks += 1;

    let cases: [(usize, usize, usize, usize, usize); 2] = [
        (4, 8, 4, 3, 16),
        (4, 24, 80 + ((seed as usize) % 4) * 4, 4, 16),
    ];
    let d_k = 16usize;
    let d_v = 12usize;
    let attn_scale = 1.0 / (d_k as f64).sqrt();
    for (ci, &(kpool, index_topk, p0, tile_u, _)) in cases.iter().enumerate() {
        let bq = 32usize;
        let max_pos = p0 + bq - 1;
        let total_kv = max_pos + 1;
        let max_grp = max_pos / kpool;
        let n_top = index_topk / kpool - 1;
        let sink = -0.35 + 0.2 * (ci as f64) + 0.05 * rng.next_f64();

        let mut kv_k = vec![vec![0.0f64; d_k]; total_kv];
        let mut kv_v = vec![vec![0.0f64; d_v]; total_kv];
        for kp in 0..total_kv {
            for d in 0..d_k {
                kv_k[kp][d] = (rng.next_f64() - 0.5) * 0.8;
            }
            for d in 0..d_v {
                kv_v[kp][d] = (rng.next_f64() - 0.5) * 1.2;
            }
        }
        let mut q_vecs = vec![vec![0.0f64; d_k]; bq];
        for q in 0..bq {
            for d in 0..d_k {
                q_vecs[q][d] = (rng.next_f64() - 0.5) * 0.8;
            }
        }
        let needle_grp = if max_grp > 2 { 1usize } else { 0usize };
        let decoy_grp = if max_grp > 3 { 2usize } else { 0usize };
        for d in 0..d_k {
            kv_k[needle_grp * kpool][d] = 2.5;
            kv_k[decoy_grp * kpool][d] = 2.5;
        }
        for d in 0..d_v {
            kv_v[needle_grp * kpool][d] = 9.0;
            kv_v[decoy_grp * kpool][d] = -9.0;
        }
        for d in 0..d_k {
            q_vecs[bq - 1][d] = 1.5;
        }

        let mut per_q_ref_keys: Vec<Vec<usize>> = Vec::with_capacity(bq);
        let mut per_q_selected_grps: Vec<Vec<usize>> = Vec::with_capacity(bq);
        let mut g_bits = vec![0u32; max_grp + 1];
        for q in 0..bq {
            let pos = p0 + q;
            let grp = pos / kpool;
            if grp <= n_top {
                per_q_ref_keys.push((0..=pos).collect());
                let grps: Vec<usize> = (0..=grp).collect();
                for &g in &grps {
                    g_bits[g] |= 1u32 << q;
                }
                per_q_selected_grps.push(grps);
            } else {
                let mut scores = vec![0.0f32; grp];
                let tie_s = 0.75f32;
                for g in 0..grp {
                    scores[g] = if g == needle_grp {
                        4.0
                    } else if g == decoy_grp {
                        -4.0
                    } else if g % 5 == 0 {
                        tie_s
                    } else {
                        (rng.next_f64() * 2.0 - 1.0) as f32
                    };
                }
                let mut scored: Vec<(f32, usize)> =
                    scores.iter().enumerate().map(|(g, &s)| (s, g)).collect();
                scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let mut kl = Vec::with_capacity(index_topk);
                let mut grps = oracle_radix22_topk_groups(&scores, n_top);
                let mut ref_grps: Vec<usize> =
                    scored.iter().take(n_top).map(|&(_, g)| g).collect();
                ref_grps.sort_unstable();
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    10 + (ci as u64) * 40 + q as u64,
                    grps == ref_grps,
                    "per-query radix top-k matches attn.rs sort_by in 32-query block",
                    || format!("ci={ci} q={q} grps={grps:?} ref={ref_grps:?}"),
                )?;
                checks += 1;
                for &(_, g) in scored.iter().take(n_top) {
                    for j in 0..kpool {
                        kl.push(g * kpool + j);
                    }
                }
                for p_own in (grp * kpool)..=pos {
                    kl.push(p_own);
                }
                grps.push(grp);
                grps.sort_unstable();
                grps.dedup();
                for &g in &grps {
                    g_bits[g] |= 1u32 << q;
                }
                per_q_ref_keys.push(kl);
                per_q_selected_grps.push(grps);
            }
        }

        let mut union_u: Vec<usize> = Vec::new();
        let mut u_masks: Vec<u32> = Vec::new();
        for (g, &mask) in g_bits.iter().enumerate() {
            if mask != 0 {
                union_u.push(g);
                u_masks.push(mask);
            }
        }
        let u_strict_asc = union_u.windows(2).all(|w| w[0] < w[1]);
        fold_u64(&mut trace_hash, union_u.len() as u64);

        let eval_tiled_union = |masks: &[u32]| -> (Vec<Vec<f64>>, Vec<BTreeSet<usize>>) {
            let mut out = vec![vec![0.0f64; d_v]; bq];
            let mut active_sets = vec![BTreeSet::new(); bq];
            for q in 0..bq {
                let pos = p0 + q;
                let mut m_run = sink;
                let mut l_run = 1.0f64;
                let mut acc = vec![0.0f64; d_v];
                let mut u0 = 0usize;
                while u0 < union_u.len() {
                    let u1 = (u0 + tile_u).min(union_u.len());
                    let mut tile_scores = Vec::with_capacity((u1 - u0) * kpool);
                    let mut tile_kps = Vec::with_capacity((u1 - u0) * kpool);
                    let mut tile_max = f64::NEG_INFINITY;
                    for u in u0..u1 {
                        let g = union_u[u];
                        let q_active = ((masks[u] >> q) & 1) != 0;
                        for j in 0..kpool {
                            let kp = g * kpool + j;
                            let sc = if q_active && kp <= pos {
                                active_sets[q].insert(kp);
                                let mut dot = 0.0f64;
                                for d in 0..d_k {
                                    dot += q_vecs[q][d] * kv_k[kp][d];
                                }
                                dot * attn_scale
                            } else {
                                f64::NEG_INFINITY
                            };
                            if sc > tile_max {
                                tile_max = sc;
                            }
                            tile_scores.push(sc);
                            tile_kps.push(kp);
                        }
                    }
                    let m_new = m_run.max(tile_max);
                    let alpha = (m_run - m_new).exp();
                    l_run *= alpha;
                    for v in &mut acc {
                        *v *= alpha;
                    }
                    for (&sc, &kp) in tile_scores.iter().zip(tile_kps.iter()) {
                        if sc.is_finite() {
                            let p = (sc - m_new).exp();
                            l_run += p;
                            for d in 0..d_v {
                                acc[d] += p * kv_v[kp][d];
                            }
                        }
                    }
                    m_run = m_new;
                    u0 = u1;
                }
                for d in 0..d_v {
                    out[q][d] = acc[d] / l_run;
                }
            }
            (out, active_sets)
        };

        let (union_out, union_sets) = eval_tiled_union(&u_masks);
        let mut max_abs_err = 0.0f64;
        let mut exact_sets_ok = true;
        for q in 0..bq {
            let ref_set: BTreeSet<usize> = per_q_ref_keys[q].iter().copied().collect();
            if ref_set != union_sets[q] {
                exact_sets_ok = false;
            }
            let mut max_s = sink;
            let mut logits = Vec::with_capacity(per_q_ref_keys[q].len());
            for &kp in &per_q_ref_keys[q] {
                let mut dot = 0.0f64;
                for d in 0..d_k {
                    dot += q_vecs[q][d] * kv_k[kp][d];
                }
                let s = dot * attn_scale;
                if s > max_s {
                    max_s = s;
                }
                logits.push((kp, s));
            }
            let mut denom = (sink - max_s).exp();
            let mut ref_acc = vec![0.0f64; d_v];
            for &(kp, s) in &logits {
                let p = (s - max_s).exp();
                denom += p;
                for d in 0..d_v {
                    ref_acc[d] += p * kv_v[kp][d];
                }
            }
            for d in 0..d_v {
                let r_val = ref_acc[d] / denom;
                let err = (union_out[q][d] - r_val).abs();
                if err > max_abs_err {
                    max_abs_err = err;
                }
            }
        }
        let mut neg_path_detected = true;
        if let Some(u_decoy) = union_u.iter().position(|&g| g == decoy_grp) {
            if ((u_masks[u_decoy] >> (bq - 1)) & 1) == 0 {
                let mut bad_masks = u_masks.clone();
                bad_masks[u_decoy] |= 1u32 << (bq - 1);
                let (bad_out, _) = eval_tiled_union(&bad_masks);
                let bad_diff = (0..d_v)
                    .map(|d| (bad_out[bq - 1][d] - union_out[bq - 1][d]).abs())
                    .fold(0.0f64, f64::max);
                neg_path_detected = bad_diff > 1e-2;
            }
        } else if let Some(u_needle) = union_u.iter().position(|&g| g == needle_grp) {
            let mut bad_masks = u_masks.clone();
            bad_masks[u_needle] &= !(1u32 << (bq - 1));
            let (bad_out, _) = eval_tiled_union(&bad_masks);
            let bad_diff = (0..d_v)
                .map(|d| (bad_out[bq - 1][d] - union_out[bq - 1][d]).abs())
                .fold(0.0f64, f64::max);
            neg_path_detected = bad_diff > 1e-2;
        }
        let needle_recalled = per_q_selected_grps[bq - 1].contains(&needle_grp);
        check_invariant(
            SUITE,
            scenario,
            seed,
            100 + ci as u64,
            u_strict_asc && exact_sets_ok && max_abs_err < 1e-12 && needle_recalled && neg_path_detected,
            "32-query block-union + u_masks tiled sparse FA2 is algebraically equivalent to attn.rs:226-374 with 100% needle recall",
            || {
                format!(
                    "ci={ci} asc={u_strict_asc} sets={exact_sets_ok} err={max_abs_err:.3e} needle={needle_recalled} neg={neg_path_detected}"
                )
            },
        )?;
        checks += 1;
    }

    let want_splits = 8usize;
    let split_grps: Vec<usize> = (0..11usize).map(|i| i * 3 + 1).collect();
    let own_grp = 40usize;
    let split_pos = own_grp * 4 + ((seed as usize) & 3);
    let mut split_kps: Vec<usize> = Vec::new();
    for &g in &split_grps {
        for j in 0..4 {
            split_kps.push(g * 4 + j);
        }
    }
    for kp in (own_grp * 4)..=split_pos {
        split_kps.push(kp);
    }
    let sk_max_kp = split_pos + 1;
    let mut sk_k = vec![vec![0.0f64; d_k]; sk_max_kp];
    let mut sk_v = vec![vec![0.0f64; d_v]; sk_max_kp];
    for kp in 0..sk_max_kp {
        for d in 0..d_k {
            sk_k[kp][d] = (rng.next_f64() - 0.5) * 0.9;
        }
        for d in 0..d_v {
            sk_v[kp][d] = (rng.next_f64() - 0.5) * 1.1;
        }
    }
    let sk_q: Vec<f64> = (0..d_k).map(|_| (rng.next_f64() - 0.5) * 0.9).collect();
    let sk_sink = -0.25f64;
    let run_fixed_splits = |kps: &[usize]| -> Vec<f64> {
        let mut part_m = vec![f64::NEG_INFINITY; want_splits];
        let mut part_l = vec![0.0f64; want_splits];
        let mut part_acc = vec![vec![0.0f64; d_v]; want_splits];
        let n_k = kps.len();
        for sp in 0..want_splits {
            let lo = (sp * n_k) / want_splits;
            let hi = ((sp + 1) * n_k) / want_splits;
            if lo >= hi {
                continue;
            }
            let mut ms = f64::NEG_INFINITY;
            let mut scs = Vec::with_capacity(hi - lo);
            for &kp in &kps[lo..hi] {
                let mut dot = 0.0f64;
                for d in 0..d_k {
                    dot += sk_q[d] * sk_k[kp][d];
                }
                let s = dot * attn_scale;
                if s > ms {
                    ms = s;
                }
                scs.push((kp, s));
            }
            let mut ls = 0.0f64;
            let mut acc = vec![0.0f64; d_v];
            for &(kp, s) in &scs {
                let p = (s - ms).exp();
                ls += p;
                for d in 0..d_v {
                    acc[d] += p * sk_v[kp][d];
                }
            }
            part_m[sp] = ms;
            part_l[sp] = ls;
            part_acc[sp] = acc;
        }
        let mut m_all = sk_sink;
        for &ms in &part_m {
            if ms > m_all {
                m_all = ms;
            }
        }
        let mut l_all = (sk_sink - m_all).exp();
        let mut out = vec![0.0f64; d_v];
        for sp in 0..want_splits {
            if part_l[sp] > 0.0 {
                let w = (part_m[sp] - m_all).exp();
                l_all += part_l[sp] * w;
                for d in 0..d_v {
                    out[d] += part_acc[sp][d] * w;
                }
            }
        }
        for d in 0..d_v {
            out[d] /= l_all;
        }
        out
    };
    let sp_out_a = run_fixed_splits(&split_kps);
    let sp_out_b = run_fixed_splits(&split_kps);
    let mut sp_ref_m = sk_sink;
    let mut sp_logits = Vec::with_capacity(split_kps.len());
    for &kp in &split_kps {
        let mut dot = 0.0f64;
        for d in 0..d_k {
            dot += sk_q[d] * sk_k[kp][d];
        }
        let s = dot * attn_scale;
        if s > sp_ref_m {
            sp_ref_m = s;
        }
        sp_logits.push((kp, s));
    }
    let mut sp_ref_l = (sk_sink - sp_ref_m).exp();
    let mut sp_ref = vec![0.0f64; d_v];
    for &(kp, s) in &sp_logits {
        let p = (s - sp_ref_m).exp();
        sp_ref_l += p;
        for d in 0..d_v {
            sp_ref[d] += p * sk_v[kp][d];
        }
    }
    for v in &mut sp_ref {
        *v /= sp_ref_l;
    }
    let sp_err = (0..d_v)
        .map(|d| (sp_out_a[d] - sp_ref[d]).abs())
        .fold(0.0f64, f64::max);
    let sp_bit_eq = sp_out_a
        .iter()
        .zip(sp_out_b.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits());
    check_invariant(
        SUITE,
        scenario,
        seed,
        120,
        sp_err < 1e-12 && sp_bit_eq && sp_out_a.iter().all(|v| v.is_finite()),
        "fixed want_splits=8 sparse split-K merge matches single-pass pure-f64 oracle and is bit-exact deterministic",
        || format!("err={sp_err:.3e} bit_eq={sp_bit_eq}"),
    )?;
    checks += 1;

    let q8_n = 128usize;
    let q8_k = 128usize;
    let q8_bytes = q8_n * 4 + q8_n * q8_k;
    let mut q8_scales = vec![0.0f32; q8_n];
    let mut q8_qs = vec![0i8; q8_n * q8_k];
    for r in 0..q8_n {
        q8_scales[r] = ((rng.next_f64() * 0.04) + 0.002) as f32;
        for c in 0..q8_k {
            q8_qs[r * q8_k + c] = ((rng.next_u64() % 255) as i32 - 127) as i8;
        }
    }
    let mut q8_raw = Vec::with_capacity(q8_bytes);
    for &sc in &q8_scales {
        q8_raw.extend_from_slice(&sc.to_le_bytes());
    }
    for &q in &q8_qs {
        q8_raw.push(q as u8);
    }
    let x_q8: Vec<f64> = (0..q8_k).map(|_| (rng.next_f64() - 0.5) * 1.5).collect();
    let mut q8_max_err = 0.0f64;
    for r in 0..q8_n {
        let sc = f32::from_le_bytes(q8_raw[r * 4..(r + 1) * 4].try_into().unwrap()) as f64;
        let row_off = q8_n * 4 + r * q8_k;
        let mut dot_raw = 0.0f64;
        let mut dot_ref = 0.0f64;
        for c in 0..q8_k {
            let qi = (q8_raw[row_off + c] as i8) as f64;
            dot_raw += qi * x_q8[c];
            dot_ref += (q8_scales[r] as f64) * (q8_qs[r * q8_k + c] as f64) * x_q8[c];
        }
        let err = (dot_raw * sc - dot_ref).abs();
        if err > q8_max_err {
            q8_max_err = err;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        125,
        q8_raw.len() == 16_896 && q8_max_err < 1e-12,
        "Q8_ROW [scales: N*f32][qs: N*K*i8] 16,896-byte layout matches pure-f64 dequantized matvec",
        || format!("len={} err={q8_max_err:.3e}", q8_raw.len()),
    )?;
    checks += 1;

    let idx_dim = 128usize;
    let rms_eps = 1.0e-5f64;
    let theta = 1.0e6f64;
    let ape: Vec<f64> = (0..4 * idx_dim)
        .map(|_| (rng.next_f64() - 0.5) * 0.4)
        .collect();
    let knw: Vec<f64> = (0..idx_dim)
        .map(|_| 0.8 + rng.next_f64() * 0.4)
        .collect();
    let n_phys_blocks = 64usize;
    let mut free_blocks: Vec<usize> = (0..n_phys_blocks).collect();
    for i in (1..n_phys_blocks).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        free_blocks.swap(i, j);
    }
    let mut phys_kpool = vec![vec![0.0f64; idx_dim]; n_phys_blocks * 4];
    let mut ref_counts = vec![0usize; n_phys_blocks];

    struct PagedIdxSeq {
        block_table: Vec<usize>,
        len: usize,
        ivg_tail: [[f64; 256]; 4],
        oracle_ivg: Vec<Vec<f64>>,
    }

    let make_ivg_row = |rng: &mut SimRng| -> Vec<f64> {
        (0..2 * idx_dim)
            .map(|_| (rng.next_f64() - 0.5) * 1.5)
            .collect()
    };

    let alloc_block = |free: &mut Vec<usize>, rcs: &mut [usize]| -> usize {
        let b = free.pop().expect("physical KV block available");
        rcs[b] = 1;
        b
    };

    let append_token = |seq: &mut PagedIdxSeq,
                        row: Vec<f64>,
                        free: &mut Vec<usize>,
                        rcs: &mut [usize],
                        kpool_mem: &mut [Vec<f64>]| {
        let pos = seq.len;
        let blk_idx = pos >> 4;
        if blk_idx >= seq.block_table.len() {
            let pb = alloc_block(free, rcs);
            seq.block_table.push(pb);
        } else if rcs[seq.block_table[blk_idx]] > 1 {
            let old_pb = seq.block_table[blk_idx];
            let new_pb = alloc_block(free, rcs);
            for sg in 0..4 {
                let copied = kpool_mem[old_pb * 4 + sg].clone();
                kpool_mem[new_pb * 4 + sg] = copied;
            }
            rcs[old_pb] -= 1;
            seq.block_table[blk_idx] = new_pb;
        }
        let slot = pos & 3;
        seq.ivg_tail[slot].copy_from_slice(&row);
        seq.oracle_ivg.push(row);
        seq.len += 1;
        if (seq.len & 3) == 0 {
            let g = (seq.len >> 2) - 1;
            let phys_grp = (seq.block_table[g >> 2] << 2) + (g & 3);
            let rows_ref: [&[f64]; 4] = [
                &seq.ivg_tail[0],
                &seq.ivg_tail[1],
                &seq.ivg_tail[2],
                &seq.ivg_tail[3],
            ];
            kpool_mem[phys_grp] =
                oracle_pool_group_f64(&rows_ref, &ape, &knw, g, idx_dim, rms_eps, theta);
        }
    };

    let mut seq0 = PagedIdxSeq {
        block_table: Vec::new(),
        len: 0,
        ivg_tail: [[0.0f64; 256]; 4],
        oracle_ivg: Vec::new(),
    };
    let prefill_len = 23 + ((seed as usize) % 13);
    for _ in 0..prefill_len {
        let row = make_ivg_row(&mut rng);
        append_token(&mut seq0, row, &mut free_blocks, &mut ref_counts, &mut phys_kpool);
    }

    let fork_seq = |src: &PagedIdxSeq,
                    prefix_len: usize,
                    free: &mut Vec<usize>,
                    rcs: &mut [usize],
                    kpool_mem: &mut [Vec<f64>]|
     -> PagedIdxSeq {
        let n_full_blocks = prefix_len >> 4;
        let rem = prefix_len & 15;
        let mut bt = Vec::with_capacity(n_full_blocks + usize::from(rem > 0));
        for bi in 0..n_full_blocks {
            let pb = src.block_table[bi];
            rcs[pb] += 1;
            bt.push(pb);
        }
        if rem > 0 {
            let old_pb = src.block_table[n_full_blocks];
            let new_pb = alloc_block(free, rcs);
            let full_grps_in_blk = rem >> 2;
            for sg in 0..full_grps_in_blk {
                let copied = kpool_mem[old_pb * 4 + sg].clone();
                kpool_mem[new_pb * 4 + sg] = copied;
            }
            bt.push(new_pb);
        }
        let mut tail = [[0.0f64; 256]; 4];
        let base_tail = prefix_len & !3;
        for j in 0..(prefix_len & 3) {
            tail[j].copy_from_slice(&src.oracle_ivg[base_tail + j]);
        }
        PagedIdxSeq {
            block_table: bt,
            len: prefix_len,
            ivg_tail: tail,
            oracle_ivg: src.oracle_ivg[..prefix_len].to_vec(),
        }
    };

    let mut seq1 = fork_seq(&seq0, 16, &mut free_blocks, &mut ref_counts, &mut phys_kpool);
    let mut seq2 = fork_seq(&seq0, 19, &mut free_blocks, &mut ref_counts, &mut phys_kpool);

    for _ in 0..17 {
        let r0 = make_ivg_row(&mut rng);
        let r1 = make_ivg_row(&mut rng);
        let r2 = make_ivg_row(&mut rng);
        append_token(&mut seq0, r0, &mut free_blocks, &mut ref_counts, &mut phys_kpool);
        append_token(&mut seq1, r1, &mut free_blocks, &mut ref_counts, &mut phys_kpool);
        append_token(&mut seq2, r2, &mut free_blocks, &mut ref_counts, &mut phys_kpool);
    }

    for round in 0..12usize {
        let k_draft = 1 + ((rng.next_u64() as usize) % 5);
        let accepted = (rng.next_u64() as usize) % (k_draft + 1);
        let saved_len = seq2.len;
        let saved_tail = seq2.ivg_tail;
        let saved_oracle_len = seq2.oracle_ivg.len();
        let saved_n_blocks = seq2.block_table.len();
        let mut draft_rows = Vec::with_capacity(k_draft);
        for _ in 0..k_draft {
            let r = make_ivg_row(&mut rng);
            draft_rows.push(r.clone());
            append_token(&mut seq2, r, &mut free_blocks, &mut ref_counts, &mut phys_kpool);
        }
        let committed_len = saved_len + accepted;
        let keep_blocks = (committed_len + 15) >> 4;
        while seq2.block_table.len() > keep_blocks.max(saved_n_blocks) {
            if let Some(pb) = seq2.block_table.pop() {
                ref_counts[pb] -= 1;
                if ref_counts[pb] == 0 {
                    free_blocks.push(pb);
                }
            }
        }
        seq2.len = committed_len;
        seq2.oracle_ivg.truncate(saved_oracle_len + accepted);
        let commit_tail_base = committed_len & !3;
        if commit_tail_base == (saved_len & !3) {
            seq2.ivg_tail = saved_tail;
            for p in saved_len..committed_len {
                seq2.ivg_tail[p & 3].copy_from_slice(&draft_rows[p - saved_len]);
            }
        } else {
            for p in commit_tail_base..committed_len {
                seq2.ivg_tail[p & 3].copy_from_slice(&seq2.oracle_ivg[p]);
            }
        }
        let bonus_row = make_ivg_row(&mut rng);
        append_token(
            &mut seq2,
            bonus_row,
            &mut free_blocks,
            &mut ref_counts,
            &mut phys_kpool,
        );
        fold_u64(&mut trace_hash, ((round as u64) << 16) | (seq2.len as u64));
    }

    let verify_seq = |seq: &PagedIdxSeq, kpool_mem: &[Vec<f64>]| -> (bool, bool) {
        let n_grps = seq.len >> 2;
        let mut pooled_ok = true;
        for g in 0..n_grps {
            let phys_grp = (seq.block_table[g >> 2] << 2) + (g & 3);
            let rows_ref: [&[f64]; 4] = [
                &seq.oracle_ivg[4 * g],
                &seq.oracle_ivg[4 * g + 1],
                &seq.oracle_ivg[4 * g + 2],
                &seq.oracle_ivg[4 * g + 3],
            ];
            let exp = oracle_pool_group_f64(&rows_ref, &ape, &knw, g, idx_dim, rms_eps, theta);
            let got = &kpool_mem[phys_grp];
            if got.len() != exp.len()
                || got
                    .iter()
                    .zip(exp.iter())
                    .any(|(a, b)| a.to_bits() != b.to_bits())
            {
                pooled_ok = false;
                break;
            }
        }
        let mut tail_ok = true;
        let base_t = seq.len & !3;
        for j in 0..(seq.len & 3) {
            if seq.ivg_tail[j]
                .iter()
                .zip(seq.oracle_ivg[base_t + j].iter())
                .any(|(a, b)| a.to_bits() != b.to_bits())
            {
                tail_ok = false;
                break;
            }
        }
        (pooled_ok, tail_ok)
    };

    let (p0_ok, t0_ok) = verify_seq(&seq0, &phys_kpool);
    let (p1_ok, t1_ok) = verify_seq(&seq1, &phys_kpool);
    let (p2_ok, t2_ok) = verify_seq(&seq2, &phys_kpool);
    let shared_blk0_ok = seq0.block_table[0] == seq1.block_table[0]
        && seq0.block_table[0] == seq2.block_table[0]
        && ref_counts[seq0.block_table[0]] == 3;
    let diverged_blk1_ok = seq0.block_table[1] != seq1.block_table[1]
        && seq0.block_table[1] != seq2.block_table[1]
        && seq1.block_table[1] != seq2.block_table[1];
    fold_u64(
        &mut trace_hash,
        phys_kpool[seq2.block_table[0] << 2][0].to_bits(),
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        140,
        p0_ok && t0_ok && p1_ok && t1_ok && p2_ok && t2_ok && shared_blk0_ok && diverged_blk1_ok,
        "KV_BLOCK_SIZE=16 -> 4 groups/block phys_grp mapping, radix prefix sharing (aligned & unaligned), and pos&3 d_idx_ivg_tail speculative rollback match unpaged oracle bit-exactly",
        || {
            format!(
                "s0=({p0_ok},{t0_ok}) s1=({p1_ok},{t1_ok}) s2=({p2_ok},{t2_ok}) shared={shared_blk0_ok} div={diverged_blk1_ok}"
            )
        },
    )?;
    checks += 1;

    Ok((checks, trace_hash))
}

pub(super) fn run_hy4_w11_long_ctx_vram_alias_and_rope_f64_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "hy4_w11_long_ctx_vram_alias_and_rope_f64";
    let mut rng = SimRng::new(seed ^ 0x5711_C0DE);
    let mut checks = 0u64;

    const MIB: usize = 1024 * 1024;
    const GIB: usize = 1024 * MIB;
    const IDX_KPOOL_Q8_ROW_BYTES: usize = 136;
    const MLA_ROW_Q8_BYTES: usize = 656;

    let base_layout = Hy4ScratchAliasLayout::new(
        MAX_PREFILL_CHUNK,
        3072,
        64,
        9216,
        131_072,
        28_311_552,
        6_070_272,
        true,
    );
    for (step_i, &(max_kv_toks, idx_max_g)) in [
        (262_144usize, 65_536usize),
        (524_288usize, 131_072usize),
        (1_048_576usize, 262_144usize),
    ]
    .iter()
    .enumerate()
    {
        let lay = base_layout.with_indexer_scratch(MAX_PREFILL_CHUNK, 512, idx_max_g);
        let packed_end = lay.idx_u_masks.offset + lay.idx_u_masks.bytes;
        check_invariant(
            SUITE,
            scenario,
            seed,
            step_i as u64,
            lay.idx_u_stride == 16_384
                && lay.idx_aliased_in_zin
                && lay.idx_top_g.pool == Hy4ScratchPoolId::ZIn
                && lay.idx_u_groups.pool == Hy4ScratchPoolId::ZIn
                && lay.idx_u_masks.pool == Hy4ScratchPoolId::ZIn
                && lay.aliased_total_bytes == base_layout.aliased_total_bytes
                && packed_end <= lay.z_in_bytes
                && lay.verify_disjoint_lifetimes().is_ok(),
            "Hy4ScratchAliasLayout::with_indexer_scratch caps u_stride<=16384 with 0 B dedicated VRAM and disjoint lifetimes at 256K/512K/1M",
            || {
                format!(
                    "ctx={max_kv_toks} g={idx_max_g} stride={} aliased={} end={packed_end}/{} vr={:?}",
                    lay.idx_u_stride,
                    lay.idx_aliased_in_zin,
                    lay.z_in_bytes,
                    lay.verify_disjoint_lifetimes()
                )
            },
        )?;
        checks += 1;
    }

    let swa_kv_4slots = 30usize * 4 * 512 * MLA_ROW_Q8_BYTES;
    for (m_i, &(trunk_mib, arena_bytes)) in [
        (6_267usize, 77usize * GIB + 256 * MIB),
        (7_002usize, 98usize * GIB + 512 * MIB),
    ]
    .iter()
    .enumerate()
    {
        let mut prev_vram_exp = usize::MAX;
        for (c_i, &(max_kv_toks, min_reclaim_mib)) in [
            (262_144usize, 1_900usize),
            (524_288usize, 3_800usize),
            (1_048_576usize, 7_700usize),
        ]
        .iter()
        .enumerate()
        {
            let dsa_kv_q8 = 12usize * max_kv_toks * MLA_ROW_Q8_BYTES;
            let kpool_q8 = 12usize * (max_kv_toks / 4) * IDX_KPOOL_Q8_ROW_BYTES;
            let res_vram = compute_hy4_runtime_reserve_bytes(true, arena_bytes);
            let res_host = compute_hy4_runtime_reserve_bytes(true, arena_bytes + dsa_kv_q8);
            let plan_vram = plan_hy4_vram_budget(&Hy4VramBudgetInput {
                trunk_bytes: trunk_mib * MIB,
                dsa_kv_bytes: dsa_kv_q8 + kpool_q8,
                swa_kv_bytes: swa_kv_4slots,
                scratch_bytes: 302 * MIB,
                dfly_bytes: 423 * MIB,
                pcie_scratch_bytes: 12 * MIB,
                cuda_runtime_reserve_bytes: res_vram,
                requested_experts_mib: 16_000,
                peak_cap_bytes: VRAM_WATCHDOG_CAP_BYTES,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10 + (m_i * 4 + c_i) as u64, "plan_vram", e))?;
            let plan_host = plan_hy4_vram_budget(&Hy4VramBudgetInput {
                trunk_bytes: trunk_mib * MIB,
                dsa_kv_bytes: kpool_q8,
                swa_kv_bytes: swa_kv_4slots,
                scratch_bytes: 302 * MIB,
                dfly_bytes: 423 * MIB,
                pcie_scratch_bytes: 12 * MIB,
                cuda_runtime_reserve_bytes: res_host,
                requested_experts_mib: 16_000,
                peak_cap_bytes: VRAM_WATCHDOG_CAP_BYTES,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20 + (m_i * 4 + c_i) as u64, "plan_host", e))?;
            let reclaimed = plan_host
                .expert_budget_bytes
                .saturating_sub(plan_vram.expert_budget_bytes);
            check_invariant(
                SUITE,
                scenario,
                seed,
                10 + (m_i * 4 + c_i) as u64,
                plan_vram.projected_peak_bytes <= VRAM_SAFE_PEAK_TARGET_BYTES
                    && plan_host.projected_peak_bytes <= VRAM_SAFE_PEAK_TARGET_BYTES
                    && plan_vram.watchdog_headroom_bytes >= 72 * MIB
                    && plan_host.watchdog_headroom_bytes >= 72 * MIB
                    && plan_vram.expert_budget_bytes < prev_vram_exp
                    && res_host >= res_vram
                    && reclaimed >= min_reclaim_mib * MIB,
                "plan_hy4_vram_budget stays <=21,432 MiB at 256K/512K/1M and dsa_kv_host reclaims full DSA KV VRAM for vcache experts",
                || {
                    format!(
                        "m={m_i} ctx={max_kv_toks} vram_exp={}MiB host_exp={}MiB reclaimed={}MiB min={min_reclaim_mib}MiB",
                        plan_vram.expert_budget_bytes / MIB,
                        plan_host.expert_budget_bytes / MIB,
                        reclaimed / MIB
                    )
                },
            )?;
            prev_vram_exp = plan_vram.expert_budget_bytes;
            checks += 1;
        }
    }

    const TWO_PI: f64 = std::f64::consts::TAU;
    const INV_TWO_PI: f64 = 1.0 / TWO_PI;
    let rand_pos = 262_144usize + rng.next_usize(1_048_576 - 262_144);
    let positions = [262_144usize, 524_288, 1_048_576, 10_485_760, rand_pos];
    let mut max_w11_err = 0.0f64;
    let mut max_legacy_f32_1m_err = 0.0f64;
    let mut max_legacy_f32_sfu_1m_err = 0.0f64;
    for &theta in &[10_000.0f64, 10_000_000.0f64] {
        for &pos in &positions {
            for pair in 0..32usize {
                let exp = -(2.0 * (pair as f64)) / 64.0;
                let freq_d = theta.powf(exp);
                let ang_d = (pos as f64) * freq_d;
                let ref_s = ang_d.sin();
                let ref_c = ang_d.cos();
                let ang_red = ang_d - TWO_PI * (ang_d * INV_TWO_PI).round();
                let ang_red_f32 = ang_red as f32;
                let w11_s = ang_red_f32.sin() as f64;
                let w11_c = ang_red_f32.cos() as f64;
                let err = (w11_s - ref_s).abs().max((w11_c - ref_c).abs());
                if err > max_w11_err {
                    max_w11_err = err;
                }
                if pos == 1_048_576 {
                    let leg_ang = (pos as f32) * (freq_d as f32);
                    let leg_e = ((leg_ang.sin() as f64) - ref_s)
                        .abs()
                        .max(((leg_ang.cos() as f64) - ref_c).abs());
                    if leg_e > max_legacy_f32_1m_err {
                        max_legacy_f32_1m_err = leg_e;
                    }
                    let sfu_red =
                        leg_ang - (TWO_PI as f32) * (leg_ang * (INV_TWO_PI as f32)).round();
                    let sfu_e = ((sfu_red.sin() as f64) - ref_s)
                        .abs()
                        .max(((sfu_red.cos() as f64) - ref_c).abs());
                    if sfu_e > max_legacy_f32_sfu_1m_err {
                        max_legacy_f32_sfu_1m_err = sfu_e;
                    }
                }
            }
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        30,
        max_w11_err < 1e-6
            && max_legacy_f32_1m_err > 5e-3
            && max_legacy_f32_sfu_1m_err > 0.02,
        "Wave-11 FP64 RoPE 2*pi range reduction holds <1e-6 accuracy across 256K..10M while legacy f32 & f32-SFU drift severely at 1M",
        || {
            format!(
                "max_w11_err={max_w11_err:.3e} legacy_f32_1m={max_legacy_f32_1m_err:.3e} legacy_sfu_1m={max_legacy_f32_sfu_1m_err:.3e}"
            )
        },
    )?;
    checks += 1;

    Ok(checks)
}
