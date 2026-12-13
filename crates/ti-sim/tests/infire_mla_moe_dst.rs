#![forbid(unsafe_code)]

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::rc::Rc;

use ti_cuda::LruCacheCore;
use ti_dsv41::mla_split as dsv41_split;
use ti_hy4::mla_split as hy4_split;
use ti_hy4::moe_layer::route_topk as hy4_route_topk_prod;
use ti_sim::harness::{SimConfig, SimRng};

#[inline]
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half = 1u32 << (shift - 1);
        let shifted = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let round = if rem > half || (rem == half && (shifted & 1) != 0) {
            1u32
        } else {
            0u32
        };
        return sign | ((shifted + round) as u16);
    }
    let rem = mant & 0x1FFF;
    let shifted = mant >> 13;
    let round = if rem > 0x1000 || (rem == 0x1000 && (shifted & 1) != 0) {
        1u32
    } else {
        0u32
    };
    let mut e = new_exp as u32;
    let mut m = shifted + round;
    if m == 0x0400 {
        m = 0;
        e += 1;
        if e >= 31 {
            return sign | 0x7C00;
        }
    }
    sign | ((e as u16) << 10) | (m as u16)
}

#[inline]
fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127i32 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        let f = sign | ((e as u32) << 23) | ((m & 0x03FF) << 13);
        return f32::from_bits(f);
    }
    if exp == 31 {
        let f = sign | 0x7F80_0000 | (mant << 13);
        return f32::from_bits(f);
    }
    let f = sign | ((exp + 112) << 23) | (mant << 13);
    f32::from_bits(f)
}

#[inline]
fn round_f16_f32(v: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(v))
}

#[inline]
fn rel_l2_f64(cand: &[f32], reference: &[f64]) -> f64 {
    assert_eq!(cand.len(), reference.len());
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&a, &b) in cand.iter().zip(reference.iter()) {
        let d = (a as f64) - b;
        diff_sq += d * d;
        ref_sq += b * b;
    }
    (diff_sq / ref_sq.max(1e-30)).sqrt()
}

fn dsv41_softplus_sqrt_f32(x: f32) -> f32 {
    let s = if x > 20.0 {
        x
    } else if x < -20.0 {
        0.0
    } else {
        x.exp().ln_1p()
    };
    if s > 0.0 { s.sqrt() } else { 0.0 }
}

fn sim_dsv41_warp_route_row(
    logits: &[f32],
    bias: &[f32],
    top_k: usize,
    scale: f32,
) -> (Vec<i32>, Vec<f32>) {
    let n_exp = logits.len();
    let epl = if n_exp <= 384 { 12usize } else { 16usize };
    let mut lp = vec![vec![0.0f32; epl]; 32];
    let mut ls = vec![vec![-3.0e38f32; epl]; 32];

    for lane in 0..32 {
        for r in 0..epl {
            let e = r * 32 + lane;
            if e < n_exp {
                let p = dsv41_softplus_sqrt_f32(logits[e]);
                lp[lane][r] = p;
                ls[lane][r] = p + bias[e];
            }
        }
    }

    let mut out_ids = vec![0i32; top_k];
    let mut out_p = vec![0.0f32; top_k];
    let mut w_sum = 0.0f32;

    for k in 0..top_k {
        let mut bv = [0.0f32; 32];
        let mut bi = [0i32; 32];
        let mut bp = [0.0f32; 32];
        for lane in 0..32 {
            let mut cur_v = ls[lane][0];
            let mut cur_i = lane as i32;
            let mut cur_p = lp[lane][0];
            for r in 1..epl {
                let cand = (r * 32 + lane) as i32;
                if ls[lane][r] > cur_v {
                    cur_v = ls[lane][r];
                    cur_i = cand;
                    cur_p = lp[lane][r];
                }
            }
            bv[lane] = cur_v;
            bi[lane] = cur_i;
            bp[lane] = cur_p;
        }
        let mut off = 16usize;
        while off > 0 {
            for lane in 0..off {
                let ov = bv[lane + off];
                let oi = bi[lane + off];
                let op = bp[lane + off];
                if ov > bv[lane] || (ov == bv[lane] && oi < bi[lane]) {
                    bv[lane] = ov;
                    bi[lane] = oi;
                    bp[lane] = op;
                }
            }
            off >>= 1;
        }
        let mut win_i = bi[0];
        let mut win_p = bp[0];
        if (win_i as usize) >= n_exp {
            win_i = 0;
            win_p = 0.0;
        }
        let owner = (win_i as usize) & 31;
        let slot = (win_i as usize) >> 5;
        if slot < epl {
            ls[owner][slot] = -3.0e38f32;
        }
        w_sum += win_p;
        out_ids[k] = win_i;
        out_p[k] = win_p;
    }

    let inv = scale / (w_sum + 1e-20f32);
    let out_w = out_p.into_iter().map(|p| p * inv).collect();
    (out_ids, out_w)
}

fn oracle_f64_dsv41_route_row(
    logits: &[f32],
    bias: &[f32],
    top_k: usize,
    scale: f32,
) -> (Vec<i32>, Vec<f64>) {
    let n_exp = logits.len();
    let mut scored: Vec<(f64, usize, f64)> = Vec::with_capacity(n_exp);
    for e in 0..n_exp {
        let x = logits[e] as f64;
        let s = if x > 20.0 {
            x
        } else if x < -20.0 {
            0.0
        } else {
            x.exp().ln_1p()
        };
        let p = if s > 0.0 { s.sqrt() } else { 0.0 };
        let rank = p + (bias[e] as f64);
        scored.push((rank, e, p));
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut ids = Vec::with_capacity(top_k);
    let mut ps = Vec::with_capacity(top_k);
    let mut sum = 0.0f64;
    for &(_, idx, p) in scored.iter().take(top_k) {
        ids.push(idx as i32);
        ps.push(p);
        sum += p;
    }
    let inv = (scale as f64) / (sum + 1e-20f64);
    let ws = ps.into_iter().map(|p| p * inv).collect();
    (ids, ws)
}

fn sim_hy4_warp_route_row(
    logits: &[f32],
    bias: &[f32],
    top_k: usize,
    scale: f32,
) -> (Vec<i32>, Vec<f32>) {
    let n_exp = logits.len();
    let epl = if n_exp <= 256 { 8usize } else { 16usize };
    let mut lp = vec![vec![0.0f32; epl]; 32];
    let mut ls = vec![vec![-3.0e38f32; epl]; 32];

    for lane in 0..32 {
        for r in 0..epl {
            let e = r * 32 + lane;
            if e < n_exp {
                let p = 1.0f32 / (1.0f32 + (-logits[e]).exp());
                lp[lane][r] = p;
                ls[lane][r] = p + bias[e];
            }
        }
    }
    let p0_fallback = lp[0][0];

    let mut out_ids = vec![0i32; top_k];
    let mut out_p = vec![0.0f32; top_k];
    let mut sum = 0.0f32;

    for k in 0..top_k {
        let mut bv = [0.0f32; 32];
        let mut bi = [0i32; 32];
        let mut bp = [0.0f32; 32];
        for lane in 0..32 {
            let mut cur_v = ls[lane][0];
            let mut cur_i = lane as i32;
            let mut cur_p = lp[lane][0];
            for r in 1..epl {
                let cand = (r * 32 + lane) as i32;
                if ls[lane][r] > cur_v {
                    cur_v = ls[lane][r];
                    cur_i = cand;
                    cur_p = lp[lane][r];
                }
            }
            bv[lane] = cur_v;
            bi[lane] = cur_i;
            bp[lane] = cur_p;
        }
        let mut off = 16usize;
        while off > 0 {
            for lane in 0..off {
                let ov = bv[lane + off];
                let oi = bi[lane + off];
                let op = bp[lane + off];
                if ov > bv[lane] || (ov == bv[lane] && oi < bi[lane]) {
                    bv[lane] = ov;
                    bi[lane] = oi;
                    bp[lane] = op;
                }
            }
            off >>= 1;
        }
        let mut win_i = bi[0];
        let mut win_p = bp[0];
        if (win_i as usize) >= n_exp {
            win_i = 0;
            win_p = p0_fallback;
        }
        let owner = (win_i as usize) & 31;
        let slot = (win_i as usize) >> 5;
        if slot < epl {
            ls[owner][slot] = -3.0e38f32;
        }
        sum += win_p;
        out_ids[k] = win_i;
        out_p[k] = win_p;
    }

    let inv = scale / (sum + 1e-20f32);
    let out_w = out_p.into_iter().map(|p| p * inv).collect();
    (out_ids, out_w)
}

fn oracle_f64_hy4_route_row(
    logits: &[f32],
    bias: &[f32],
    top_k: usize,
    scale: f32,
) -> (Vec<i32>, Vec<f64>) {
    let n_exp = logits.len();
    let mut scored: Vec<(f64, usize, f64)> = Vec::with_capacity(n_exp);
    for e in 0..n_exp {
        let p = 1.0f64 / (1.0f64 + (-(logits[e] as f64)).exp());
        let rank = p + (bias[e] as f64);
        scored.push((rank, e, p));
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut ids = Vec::with_capacity(top_k);
    let mut ps = Vec::with_capacity(top_k);
    let mut sum = 0.0f64;
    for &(_, idx, p) in scored.iter().take(top_k) {
        ids.push(idx as i32);
        ps.push(p);
        sum += p;
    }
    let inv = (scale as f64) / (sum + 1e-20f64);
    let ws = ps.into_iter().map(|p| p * inv).collect();
    (ids, ws)
}

fn oracle_f64_rmsnorm(x: &[f32], w: &[f32], eps: f64) -> Vec<f64> {
    let d = x.len();
    let mut ss = 0.0f64;
    for &v in x {
        let vf = v as f64;
        ss += vf * vf;
    }
    let inv = 1.0f64 / (ss / (d as f64) + eps).sqrt();
    x.iter()
        .zip(w.iter())
        .map(|(&v, &wi)| (v as f64) * inv * (wi as f64))
        .collect()
}

fn rope_sincos_f64(pos: i32, pair_idx: usize, theta: f64) -> (f64, f64) {
    let freq = (-((2 * pair_idx) as f64 / 64.0f64) * theta.ln()).exp();
    let ang_raw = (pos as f64) * freq;
    let k = (ang_raw * 0.159154943091895335768883763372514362f64).round_ties_even();
    let ang = k.mul_add(-6.283185307179586231995926937088370323f64, ang_raw);
    ang.sin_cos()
}

fn sim_hy4_fused_mla_frontend_row(
    q_a: &[f32],
    q_w: &[f32],
    kv_a: &[f32],
    kv_w: &[f32],
    pos: i32,
    theta: f32,
    eps: f32,
    fp16_round: bool,
    hi: bool,
    kv_q8: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let q_dim = q_a.len();
    let mut q_ss = 0.0f32;
    for &v in q_a {
        q_ss += v * v;
    }
    let q_inv = 1.0f32 / (q_ss / (q_dim as f32) + eps).sqrt();
    let mut qr = vec![0.0f32; q_dim];
    for i in 0..q_dim {
        let mut v = q_a[i] * q_inv * q_w[i];
        if fp16_round {
            v = round_f16_f32(v);
        }
        qr[i] = v;
    }

    let mut qr_dequant = vec![0.0f32; q_dim];
    for blk in 0..(q_dim / 64) {
        let sl = &qr[blk * 64..(blk + 1) * 64];
        let amax = sl.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let d = amax / 127.0f32;
        let inv = if d > 0.0 { 1.0f32 / d } else { 0.0f32 };
        let mut q1 = [0i8; 64];
        let mut r = [0.0f32; 64];
        let mut rmax = 0.0f32;
        for i in 0..64 {
            let qi = (sl[i] * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
            q1[i] = qi;
            let ri = sl[i] - d * (qi as f32);
            r[i] = ri;
            rmax = rmax.max(ri.abs());
        }
        let dr = if hi { rmax / 127.0f32 } else { 0.0f32 };
        let invr = if hi && dr > 0.0 { 1.0f32 / dr } else { 0.0f32 };
        for i in 0..64 {
            let rq = if hi {
                (r[i] * invr).round_ties_even().clamp(-127.0, 127.0) as i8
            } else {
                0i8
            };
            qr_dequant[blk * 64 + i] = d * (q1[i] as f32) + dr * (rq as f32);
        }
    }

    let mut kv_ss = 0.0f32;
    for &v in &kv_a[..512] {
        kv_ss += v * v;
    }
    let kv_inv = 1.0f32 / (kv_ss / 512.0f32 + eps).sqrt();
    let mut kv_c_norm = vec![0.0f32; 512];
    for i in 0..512 {
        kv_c_norm[i] = kv_a[i] * kv_inv * kv_w[i];
    }

    let mut kv_c_out = vec![0.0f32; 512];
    if kv_q8 {
        for g in 0..8 {
            let sl = &kv_c_norm[g * 64..(g + 1) * 64];
            let amax = sl.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let sc = if amax > 1e-12f32 { amax / 127.0f32 } else { 1.0f32 };
            let inv_sc = if amax > 1e-12f32 { 127.0f32 / amax } else { 0.0f32 };
            let sc_h = round_f16_f32(sc);
            for i in 0..64 {
                let qi = (sl[i] * inv_sc).round_ties_even().clamp(-127.0, 127.0) as i8;
                kv_c_out[g * 64 + i] = (qi as f32) * sc_h;
            }
        }
    } else {
        for i in 0..512 {
            kv_c_out[i] = round_f16_f32(kv_c_norm[i]);
        }
    }

    let mut k_pe_out = vec![0.0f32; 64];
    for p in 0..32 {
        let (sn_d, cs_d) = rope_sincos_f64(pos, p, theta as f64);
        let sn = sn_d as f32;
        let cs = cs_d as f32;
        let k0 = kv_a[512 + 2 * p];
        let k1 = kv_a[512 + 2 * p + 1];
        k_pe_out[2 * p] = round_f16_f32(k0 * cs - k1 * sn);
        k_pe_out[2 * p + 1] = round_f16_f32(k0 * sn + k1 * cs);
    }

    (qr, qr_dequant, kv_c_out, k_pe_out)
}

fn sim_dsv41_fused_mla_frontend_row(
    qr_in: &[f32],
    qr_w: &[f32],
    kv_in: &[f32],
    kv_w: &[f32],
    pos: i32,
    theta: f32,
    eps: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let q_dim = qr_in.len();
    let mut q_ss = 0.0f32;
    for &v in qr_in {
        q_ss += v * v;
    }
    let q_inv = 1.0f32 / (q_ss / (q_dim as f32) + eps).sqrt();
    let mut qr_out = vec![0.0f32; q_dim];
    for i in 0..q_dim {
        qr_out[i] = qr_in[i] * q_inv * qr_w[i];
    }

    let mut qr_q8_deq = vec![0.0f32; q_dim];
    for blk in 0..(q_dim / 32) {
        let sl = &qr_out[blk * 32..(blk + 1) * 32];
        let amax = sl.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let d = amax / 127.0f32;
        let inv = if d > 0.0 { 1.0f32 / d } else { 0.0f32 };
        let mut qsum = 0i32;
        let d_h = round_f16_f32(d);
        for i in 0..32 {
            let qi = (sl[i] * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
            qsum += qi as i32;
            qr_q8_deq[blk * 32 + i] = (qi as f32) * d_h;
        }
        let s_expected = d * (qsum as f32);
        let s_h = round_f16_f32(s_expected);
        assert!((s_h - s_expected).abs() <= 1e-2 * s_expected.abs().max(1.0));
    }

    let kv_dim = kv_in.len();
    let mut kv_ss = 0.0f32;
    for &v in kv_in {
        kv_ss += v * v;
    }
    let kv_inv = 1.0f32 / (kv_ss / (kv_dim as f32) + eps).sqrt();
    let mut kv_out = vec![0.0f32; kv_dim];
    for i in 0..kv_dim {
        kv_out[i] = kv_in[i] * kv_inv * kv_w[i];
    }
    let n_nope = kv_dim - 64;
    for p in 0..32 {
        let theta_scale = (-((2 * p) as f64 / 64.0f64) * (theta as f64).ln()).exp();
        let ang_raw = (pos as f64) * theta_scale;
        let k = (ang_raw * 0.159154943091895335768883763372514362f64).round_ties_even();
        let ang_red = k.mul_add(-6.283185307179586231995926937088370323f64, ang_raw) as f32;
        let (sn, cs) = ang_red.sin_cos();
        let x0 = kv_out[n_nope + 2 * p];
        let x1 = kv_out[n_nope + 2 * p + 1];
        kv_out[n_nope + 2 * p] = x0 * cs - x1 * sn;
        kv_out[n_nope + 2 * p + 1] = x0 * sn + x1 * cs;
    }
    let ring_f16: Vec<f32> = kv_out.iter().map(|&v| round_f16_f32(v)).collect();
    (qr_out, qr_q8_deq, kv_out, ring_f16)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CacheEvent {
    Sync,
    Drop(u64),
    OpEnd,
}

struct TrackedGraph {
    id: u64,
    log: Rc<RefCell<Vec<CacheEvent>>>,
}

impl Drop for TrackedGraph {
    fn drop(&mut self) {
        self.log.borrow_mut().push(CacheEvent::Drop(self.id));
    }
}

fn verify_sync_before_every_drop(log: &[CacheEvent], context: &str) {
    let mut synced_in_op = false;
    for &ev in log {
        match ev {
            CacheEvent::Sync => {
                synced_in_op = true;
            }
            CacheEvent::Drop(id) => {
                assert!(
                    synced_in_op,
                    "{context}: graph id={id} dropped without preceding stream synchronize in operation! log={log:?}"
                );
            }
            CacheEvent::OpEnd => {
                synced_in_op = false;
            }
        }
    }
}

fn assert_all_split_invariants_for_batch(
    lens_u64: &[u64],
    lens_usize: &[usize],
    scratch_bytes: usize,
) {
    let p_dsv = dsv41_split::classify_mla_split_profile(lens_u64);
    let p_hy4 = hy4_split::classify_mla_split_profile(lens_usize);
    assert_eq!(
        format!("{p_dsv:?}"),
        format!("{p_hy4:?}"),
        "profile classification diverged for lens={lens_usize:?}"
    );

    let n = lens_usize.len();
    if n == 0 {
        assert_eq!(p_hy4, hy4_split::MlaSplitProfile::Uniform);
    } else if n == 1 {
        assert_eq!(p_hy4, hy4_split::MlaSplitProfile::SingleRow);
    } else if let hy4_split::MlaSplitProfile::DominantPrefix(k_u8) = p_hy4 {
        let k = k_u8 as usize;
        assert!(n >= 4, "DominantPrefix requires n >= 4, got n={n}");
        assert!((1..=hy4_split::MLA_DOMINANT_ROWS_CAP).contains(&k));
        assert!(k < n, "DominantPrefix k={k} must be < n={n}");
        let blocks: Vec<usize> = lens_usize
            .iter()
            .map(|&t| hy4_split::mla_context_blocks(t))
            .collect();
        for w in blocks.windows(2) {
            assert!(
                w[0] >= w[1],
                "DominantPrefix requires descending blocks: {blocks:?}"
            );
        }
        let max_b = blocks[0];
        for &b in &blocks[..k] {
            assert!(b.saturating_mul(2) > max_b);
        }
        assert!(blocks[k].saturating_mul(2) <= max_b);
    }

    for &is_swa in &[false, true] {
        for &nh in &[16usize, 64] {
            let plan = hy4_split::plan_hy4_mla_split_k(lens_usize, nh, is_swa, scratch_bytes);
            assert_eq!(plan.profile, p_hy4);
            assert!(plan.prefix_splits >= 1 && plan.prefix_splits <= hy4_split::HY4_MAX_SPLIT_KV);
            assert!(plan.suffix_splits >= 1 && plan.suffix_splits <= hy4_split::HY4_MAX_SPLIT_KV);
            let buckets = if is_swa {
                hy4_split::HY4_SWA_SPLIT_BUCKETS
            } else {
                hy4_split::HY4_DSA_SPLIT_BUCKETS
            };
            assert!(buckets.contains(&plan.prefix_splits));
            assert!(buckets.contains(&plan.suffix_splits));
            if plan.should_split_prefix_suffix(n) {
                let k = plan.prefix_rows;
                let suf = n - k;
                let max_p = hy4_split::hy4_scratch_max_splits(k, nh, scratch_bytes);
                let max_s = hy4_split::hy4_scratch_max_splits(suf, nh, scratch_bytes);
                assert!(plan.prefix_splits <= max_p);
                assert!(plan.suffix_splits <= max_s);
            }
        }
    }

    for &use_r2_tc in &[false, true] {
        let plan = dsv41_split::plan_dsv41_split_k(lens_u64, 4, use_r2_tc, scratch_bytes, 64, 512);
        assert_eq!(plan.profile, p_dsv);
        assert!(plan.prefix_splits >= 1 && plan.prefix_splits <= dsv41_split::DSV41_MAX_SPLIT_KV);
        assert!(plan.suffix_splits >= 1 && plan.suffix_splits <= dsv41_split::DSV41_MAX_SPLIT_KV);
        if n > 0 {
            let max_ctx = lens_u64.iter().copied().max().unwrap_or(1);
            let run_k_est = (lens_u64[0] as usize).min(2048).max(1);
            let sp0 = dsv41_split::dsv41_run_split_k(
                plan,
                0,
                lens_u64[0],
                max_ctx,
                1,
                run_k_est,
                4,
                use_r2_tc,
                scratch_bytes,
                64,
                512,
            );
            let hw = dsv41_split::dsv41_stage_max_splits(1, 64, 512, use_r2_tc, scratch_bytes);
            assert!(sp0 >= 1 && sp0 <= hw);
        }
    }
}

fn run_bmc_mla_split_profile() {
    let block_grid: &[usize] = &[1, 2, 4, 8, 32, 128, 512];
    let scratch_caps: &[usize] = &[0, 64, 4096, 1 << 20, 22_282_240, usize::MAX];

    for &cap in scratch_caps {
        assert_all_split_invariants_for_batch(&[], &[], cap);
        for &b0 in block_grid {
            let t0 = b0 * 32;
            assert_all_split_invariants_for_batch(&[t0 as u64], &[t0], cap);
        }
    }

    for &b0 in &[1usize, 4, 16, 128] {
        for &b1 in &[1usize, 4, 16, 128] {
            for &b2 in &[1usize, 4, 16, 128] {
                for &b3 in &[1usize, 4, 16, 128] {
                    let u = [b0 * 32, b1 * 32, b2 * 32, b3 * 32];
                    let u64s = [u[0] as u64, u[1] as u64, u[2] as u64, u[3] as u64];
                    assert_all_split_invariants_for_batch(&u64s, &u, 22_282_240);
                    let unsorted = u.windows(2).any(|w| w[0] < w[1]);
                    if unsorted {
                        assert!(
                            !matches!(
                                hy4_split::classify_mla_split_profile(&u),
                                hy4_split::MlaSplitProfile::DominantPrefix(_)
                            ),
                            "unsorted batch {u:?} must never classify as DominantPrefix"
                        );
                    }
                }
            }
        }
    }

    let hy4_scratch = 22_282_240usize;
    for n in 4..=8usize {
        for k in 1..=hy4_split::MLA_DOMINANT_ROWS_CAP.min(n - 1) {
            let mut lens = vec![256usize; n];
            for slot in lens.iter_mut().take(k) {
                *slot = 16_384;
            }
            let plan = hy4_split::plan_hy4_mla_split_k(&lens, 64, false, hy4_scratch);
            assert_eq!(plan.profile, hy4_split::MlaSplitProfile::DominantPrefix(k as u8));
            assert_eq!(plan.prefix_rows, k);
            let head_tiles = 64 / 16;
            let prefix_ctas = k * head_tiles * plan.prefix_splits;
            assert!(
                prefix_ctas <= hy4_split::TU102_SM_COUNT,
                "n={n} k={k}: prefix_ctas={prefix_ctas} exceeded 68 SMs"
            );
            assert!(
                prefix_ctas * 100 >= hy4_split::TU102_SM_COUNT * 70,
                "n={n} k={k}: prefix_ctas={prefix_ctas} under-utilized 68 SMs"
            );
            assert!(plan.suffix_splits <= 4);
            if k <= 2 {
                assert!(
                    plan.should_split_prefix_suffix(n),
                    "n={n} k={k}: expected split prefix/suffix plan, got {plan:?}"
                );
            }
        }
    }

    let mut c1_keys = BTreeSet::new();
    for pos in 0..=4096i32 {
        let mut dsa_l = [0usize; 1];
        let mut swa_l = [0usize; 1];
        hy4_split::hy4_layer_context_lengths(&[pos], false, 1024, false, 2048, &mut dsa_l);
        hy4_split::hy4_layer_context_lengths(&[pos], true, 1024, false, 2048, &mut swa_l);
        let dp = hy4_split::plan_hy4_mla_split_k(&dsa_l, 64, false, hy4_scratch);
        let sp = hy4_split::plan_hy4_mla_split_k(&swa_l, 64, true, hy4_scratch);
        assert!(hy4_split::HY4_DSA_SPLIT_BUCKETS.contains(&dp.suffix_splits));
        assert!(hy4_split::HY4_SWA_SPLIT_BUCKETS.contains(&sp.suffix_splits));
        c1_keys.insert(hy4_split::DecodeGraphKey::from_plans(1, false, dp, sp));
    }
    assert!(
        c1_keys.len() <= 6,
        "c=1 DecodeGraphKey cardinality across pos=0..=4096 must stay coarsely bucketed, got {}",
        c1_keys.len()
    );

    let dsa_a = hy4_split::plan_hy4_mla_split_k(&[16_384, 256, 256, 256], 64, false, hy4_scratch);
    let dsa_b = hy4_split::plan_hy4_mla_split_k(&[16_384, 16_384, 256, 256], 64, false, hy4_scratch);
    let swa = hy4_split::plan_hy4_mla_split_k(&[1024, 256, 256, 256], 64, true, hy4_scratch);
    let ka = hy4_split::DecodeGraphKey::from_plans(4, false, dsa_a, swa);
    let kb = hy4_split::DecodeGraphKey::from_plans(4, false, dsa_b, swa);
    let kc = hy4_split::DecodeGraphKey::from_plans(4, true, dsa_a, swa);
    assert_ne!(ka, kb);
    assert_ne!(ka, kc);
    assert_ne!(kb, kc);

    let adapt_1 = hy4_split::MlaSplitPlan {
        profile: hy4_split::MlaSplitProfile::Adaptive,
        prefix_rows: 4,
        prefix_splits: 16,
        suffix_splits: 4,
    };
    let adapt_2 = hy4_split::MlaSplitPlan {
        profile: hy4_split::MlaSplitProfile::Adaptive,
        prefix_rows: 4,
        prefix_splits: 8,
        suffix_splits: 4,
    };
    let unif_4 = hy4_split::MlaSplitPlan {
        profile: hy4_split::MlaSplitProfile::Uniform,
        prefix_rows: 4,
        prefix_splits: 4,
        suffix_splits: 4,
    };
    let dom_collapsed = hy4_split::MlaSplitPlan {
        profile: hy4_split::MlaSplitProfile::DominantPrefix(3),
        prefix_rows: 3,
        prefix_splits: 4,
        suffix_splits: 4,
    };
    let k_a1 = hy4_split::DecodeGraphKey::from_plans(4, false, adapt_1, swa);
    let k_a2 = hy4_split::DecodeGraphKey::from_plans(4, false, adapt_2, swa);
    let k_u4 = hy4_split::DecodeGraphKey::from_plans(4, false, unif_4, swa);
    let k_dc = hy4_split::DecodeGraphKey::from_plans(4, false, dom_collapsed, swa);
    assert_eq!(k_a1, k_a2);
    assert_eq!(k_a1, k_u4);
    assert_eq!(k_a1, k_dc);
}

fn run_bmc_lru_graph_cache_sync() {
    for cap in 0..=4usize {
        let log = Rc::new(RefCell::new(Vec::<CacheEvent>::new()));
        let mut cache: LruCacheCore<usize, TrackedGraph> = LruCacheCore::new(cap);
        let mut next_id = 1u64;

        for key in 0..8usize {
            let before_len = log.borrow().len();
            let will_drop = cache.would_drop_on_insert(&key);
            let res: Result<bool, &str> = cache.insert_with_sync(
                key,
                TrackedGraph {
                    id: next_id,
                    log: Rc::clone(&log),
                },
                || {
                    log.borrow_mut().push(CacheEvent::Sync);
                    Ok(())
                },
            );
            next_id += 1;
            let dropped = res.expect("sync succeeded");
            assert_eq!(dropped, will_drop);
            assert!(cache.len() <= cap);
            {
                let log_ref = log.borrow();
                let slice = &log_ref[before_len..];
                if !will_drop {
                    assert!(
                        slice.is_empty(),
                        "cap={cap} key={key}: non-evicting insert must not call sync or drop"
                    );
                } else {
                    assert_eq!(slice.first(), Some(&CacheEvent::Sync));
                    assert!(slice.len() == 2 && matches!(slice[1], CacheEvent::Drop(_)));
                }
            }
            log.borrow_mut().push(CacheEvent::OpEnd);
        }

        if cap >= 2 {
            let oldest = *cache.lru_key().expect("non-empty cache has LRU key");
            assert!(cache.peek(&oldest).is_some());
            assert_eq!(cache.lru_key(), Some(&oldest));
            assert!(cache.get(&oldest).is_some());
            assert_ne!(cache.lru_key(), Some(&oldest));

            let victim_before = *cache.lru_key().expect("still has LRU key");
            let len_before = cache.len();
            let err_res: Result<bool, &str> = cache.insert_with_sync(
                999,
                TrackedGraph {
                    id: next_id,
                    log: Rc::clone(&log),
                },
                || Err("simulated sync failure"),
            );
            assert!(err_res.is_err());
            assert_eq!(cache.len(), len_before);
            assert!(cache.contains_key(&victim_before));
            assert!(!cache.contains_key(&999));
            let _ = log.borrow_mut().pop();
        }

        let clear_start = log.borrow().len();
        let cleared: usize = cache
            .clear_with_sync(|| {
                log.borrow_mut().push(CacheEvent::Sync);
                Ok::<(), &str>(())
            })
            .expect("clear sync succeeded");
        {
            let log_ref = log.borrow();
            let clear_slice = &log_ref[clear_start..];
            assert_eq!(clear_slice.first(), Some(&CacheEvent::Sync));
            assert_eq!(clear_slice.len(), 1 + cleared);
        }
        log.borrow_mut().push(CacheEvent::OpEnd);
        verify_sync_before_every_drop(&log.borrow(), &format!("bmc cap={cap}"));
    }

    let mut wrap_cache: LruCacheCore<usize, usize> = LruCacheCore::with_initial_tick(3, u64::MAX - 2);
    assert!(wrap_cache.insert(10, 100).is_none());
    assert!(wrap_cache.insert(20, 200).is_none());
    assert!(wrap_cache.insert(30, 300).is_none());
    assert_eq!(wrap_cache.get(&10), Some(&100));
    let ev = wrap_cache.insert(40, 400);
    assert_eq!(ev, Some((20, 200)));
    assert!(wrap_cache.contains_key(&10));
    assert!(wrap_cache.contains_key(&30));
    assert!(wrap_cache.contains_key(&40));
}

#[test]
fn infire_warp_topk_router_dst_and_f64_diff() {
    let cfg = SimConfig::from_env();
    for &seed in &cfg.seeds {
        let mut rng = SimRng::new(seed ^ 0xA11C_E001);

        for &(n_exp, top_k, scale) in &[(384usize, 6usize, 2.5f32), (512, 8, 1.0f32)] {
            let mut logits = vec![0.0f32; n_exp];
            let mut bias = vec![0.0f32; n_exp];
            for v in &mut logits {
                *v = rng.signed_f32(6.0);
            }
            for v in &mut bias {
                *v = rng.signed_f32(0.4);
            }
            logits[0] = 25.0;
            logits[1] = -25.0;
            bias[0] = 0.0;
            bias[1] = 0.0;

            let (w_ids, w_ws) = sim_dsv41_warp_route_row(&logits, &bias, top_k, scale);
            let (ref_ids, ref_ws) = oracle_f64_dsv41_route_row(&logits, &bias, top_k, scale);
            assert_eq!(w_ids, ref_ids, "DSV41 warp router IDs mismatch seed={seed}");
            let err = rel_l2_f64(&w_ws, &ref_ws);
            assert!(err <= 1e-6, "DSV41 warp router weights rel_l2={err:.3e} seed={seed}");

            let tie_val = 4.0f32;
            let tie_bias = 0.5f32;
            let tie_slots = [5usize, 37, 69, 101, 133, 165, 197, 229];
            for &s in &tie_slots {
                logits[s] = tie_val;
                bias[s] = tie_bias;
            }
            for e in 0..n_exp {
                if !tie_slots.contains(&e) {
                    logits[e] = -10.0;
                    bias[e] = -1.0;
                }
            }
            let (tie_ids, tie_ws) = sim_dsv41_warp_route_row(&logits, &bias, top_k, scale);
            let expected_ties: Vec<i32> = tie_slots.iter().take(top_k).map(|&x| x as i32).collect();
            assert_eq!(tie_ids, expected_ties, "DSV41 tie-break failed seed={seed}");
            let sum_w: f32 = tie_ws.iter().sum();
            assert!((sum_w - scale).abs() <= 1e-5);
        }

        for &(n_exp, top_k, scale) in &[(256usize, 8usize, 2.5f32), (512, 16, 2.5f32)] {
            let mut logits = vec![0.0f32; n_exp];
            let mut bias = vec![0.0f32; n_exp];
            for v in &mut logits {
                *v = rng.signed_f32(5.0);
            }
            for v in &mut bias {
                *v = rng.signed_f32(0.25);
            }
            let tie_slots = [7usize, 39, 71, 103];
            for &s in &tie_slots {
                logits[s] = 3.0;
                bias[s] = 0.75;
            }

            let (w_ids, w_ws) = sim_hy4_warp_route_row(&logits, &bias, top_k, scale);
            let (prod_ids, prod_ws) = hy4_route_topk_prod(&logits, &bias, 1, n_exp, top_k, scale);
            let (ref_ids, ref_ws) = oracle_f64_hy4_route_row(&logits, &bias, top_k, scale);

            assert_eq!(w_ids, prod_ids, "Hy4 warp vs prod IDs mismatch seed={seed}");
            assert_eq!(w_ids, ref_ids, "Hy4 warp vs f64 IDs mismatch seed={seed}");
            assert_eq!(&w_ids[..4], &[7, 39, 71, 103]);
            let err_f64 = rel_l2_f64(&w_ws, &ref_ws);
            let prod_f64: Vec<f64> = prod_ws.iter().map(|&v| v as f64).collect();
            let err_prod = rel_l2_f64(&w_ws, &prod_f64);
            assert!(err_f64 <= 1e-6, "Hy4 warp vs f64 rel_l2={err_f64:.3e}");
            assert!(err_prod <= 1e-6, "Hy4 warp vs prod rel_l2={err_prod:.3e}");
        }
    }
}

#[test]
fn infire_fused_mla_latent_frontend_f64_diff() {
    let cfg = SimConfig::from_env();
    for &seed in cfg.heavy_seeds() {
        let mut rng = SimRng::new(seed ^ 0xF05E_D002);

        let q_dim_hy4 = 1536usize;
        let mut q_a = vec![0.0f32; q_dim_hy4];
        let mut q_w = vec![0.0f32; q_dim_hy4];
        let mut kv_a = vec![0.0f32; 576];
        let mut kv_w = vec![0.0f32; 512];
        for v in &mut q_a {
            *v = rng.signed_f32(2.0);
        }
        for v in &mut q_w {
            *v = 0.5 + rng.next_f32();
        }
        for v in &mut kv_a {
            *v = rng.signed_f32(2.0);
        }
        for v in &mut kv_w {
            *v = 0.5 + rng.next_f32();
        }
        let pos = rng.range_i32(0, 262_144);
        let theta = 10_000_000.0f32;
        let eps = 1e-6f32;

        let ref_qr = oracle_f64_rmsnorm(&q_a, &q_w, eps as f64);
        let ref_kvc = oracle_f64_rmsnorm(&kv_a[..512], &kv_w, eps as f64);
        let mut ref_kpe = vec![0.0f64; 64];
        for p in 0..32 {
            let (sn, cs) = rope_sincos_f64(pos, p, theta as f64);
            let k0 = kv_a[512 + 2 * p] as f64;
            let k1 = kv_a[512 + 2 * p + 1] as f64;
            ref_kpe[2 * p] = k0 * cs - k1 * sn;
            ref_kpe[2 * p + 1] = k0 * sn + k1 * cs;
        }

        for &(fp16_round, hi, kv_q8) in &[
            (false, true, true),
            (true, true, true),
            (false, false, false),
            (true, false, false),
        ] {
            let (qr, qr_deq, kvc_out, kpe_out) = sim_hy4_fused_mla_frontend_row(
                &q_a, &q_w, &kv_a, &kv_w, pos, theta, eps, fp16_round, hi, kv_q8,
            );
            let tol_qr = if fp16_round { 5e-4 } else { 1e-5 };
            assert!(
                rel_l2_f64(&qr, &ref_qr) <= tol_qr,
                "Hy4 fused qr rel_l2 exceeded tol={tol_qr}"
            );
            let tol_q8 = if hi {
                if fp16_round { 6e-4 } else { 2e-4 }
            } else {
                2e-2
            };
            assert!(
                rel_l2_f64(&qr_deq, &ref_qr) <= tol_q8,
                "Hy4 fused Q8_1 deq rel_l2 exceeded tol={tol_q8}"
            );
            let tol_kvc = if kv_q8 { 2e-2 } else { 1e-3 };
            assert!(
                rel_l2_f64(&kvc_out, &ref_kvc) <= tol_kvc,
                "Hy4 fused kv_c rel_l2 exceeded tol={tol_kvc}"
            );
            assert!(
                rel_l2_f64(&kpe_out, &ref_kpe) <= 1e-3,
                "Hy4 fused k_pe RoPE rel_l2 exceeded 1e-3 at pos={pos}"
            );
        }

        let q_dim_dsv = 1280usize;
        let mut d_qr = vec![0.0f32; q_dim_dsv];
        let mut d_qw = vec![0.0f32; q_dim_dsv];
        let mut d_kv = vec![0.0f32; 512];
        let mut d_kvw = vec![0.0f32; 512];
        for v in &mut d_qr {
            *v = rng.signed_f32(2.0);
        }
        for v in &mut d_qw {
            *v = 0.5 + rng.next_f32();
        }
        for v in &mut d_kv {
            *v = rng.signed_f32(2.0);
        }
        for v in &mut d_kvw {
            *v = 0.5 + rng.next_f32();
        }
        let d_pos = rng.range_i32(0, 4096);
        let d_theta = 10_000.0f32;
        let (qr_o, qr_q8_o, kv_o, ring_o) =
            sim_dsv41_fused_mla_frontend_row(&d_qr, &d_qw, &d_kv, &d_kvw, d_pos, d_theta, eps);
        let ref_d_qr = oracle_f64_rmsnorm(&d_qr, &d_qw, eps as f64);
        let mut ref_d_kv = oracle_f64_rmsnorm(&d_kv, &d_kvw, eps as f64);
        let d_nope = 512usize - 64usize;
        for p in 0..32 {
            let freq = 1.0f64 / (d_theta as f64).powf((2 * p) as f64 / 64.0f64);
            let ang = (d_pos as f64) * freq;
            let (sn, cs) = ang.sin_cos();
            let x0 = ref_d_kv[d_nope + 2 * p];
            let x1 = ref_d_kv[d_nope + 2 * p + 1];
            ref_d_kv[d_nope + 2 * p] = x0 * cs - x1 * sn;
            ref_d_kv[d_nope + 2 * p + 1] = x0 * sn + x1 * cs;
        }
        assert!(rel_l2_f64(&qr_o, &ref_d_qr) <= 1e-5);
        assert!(rel_l2_f64(&qr_q8_o, &ref_d_qr) <= 2e-2);
        assert!(rel_l2_f64(&kv_o, &ref_d_kv) <= 1e-5);
        assert!(rel_l2_f64(&ring_o, &ref_d_kv) <= 1e-3);
    }
}

#[test]
fn infire_mla_split_profile_bmc_and_dst() {
    run_bmc_mla_split_profile();

    let cfg = SimConfig::from_env();
    for &seed in &cfg.seeds {
        let mut rng = SimRng::new(seed ^ 0x5917_0003);
        for _ in 0..64 {
            let n = rng.range_usize(1, 8);
            let mut lens_usize = vec![0usize; n];
            let mode = rng.next_usize(4);
            match mode {
                0 => {
                    let base = rng.range_usize(32, 32_768);
                    for slot in &mut lens_usize {
                        *slot = base.saturating_add(rng.next_usize(64));
                    }
                }
                1 => {
                    let dom = rng.range_usize(1, n.min(4));
                    let long_len = rng.range_usize(4096, 65_536);
                    let short_len = rng.range_usize(1, 512);
                    for (i, slot) in lens_usize.iter_mut().enumerate() {
                        *slot = if i < dom {
                            long_len.saturating_sub(i * 32)
                        } else {
                            short_len
                        };
                    }
                }
                2 => {
                    for slot in &mut lens_usize {
                        let exp = rng.range_usize(0, 16);
                        *slot = (1usize << exp) + rng.next_usize(64);
                    }
                }
                _ => {
                    for slot in &mut lens_usize {
                        *slot = rng.range_usize(0, 131_072);
                    }
                }
            }
            let lens_u64: Vec<u64> = lens_usize.iter().map(|&x| x as u64).collect();
            let scratch = match rng.next_usize(4) {
                0 => 0usize,
                1 => 256 * 1024,
                2 => 8 * 1024 * 1024,
                _ => 22_282_240,
            };
            assert_all_split_invariants_for_batch(&lens_u64, &lens_usize, scratch);

            let pos: Vec<i32> = lens_usize.iter().map(|&l| l.saturating_sub(1) as i32).collect();
            let mut out = [0usize; 8];
            let cnt = hy4_split::hy4_layer_context_lengths(&pos, true, 1024, false, 2048, &mut out);
            assert_eq!(cnt, n);
            for &cl in &out[..cnt] {
                assert!(cl >= 1 && cl <= 1024);
            }
            let cnt_sp = hy4_split::hy4_layer_context_lengths(&pos, false, 1024, true, 2048, &mut out);
            assert_eq!(cnt_sp, n);
            for &cl in &out[..cnt_sp] {
                assert!(cl >= 1 && cl <= 2048);
            }
        }
    }
}

#[test]
fn infire_bounded_lru_graph_cache_bmc_and_dst() {
    run_bmc_lru_graph_cache_sync();

    let cfg = SimConfig::from_env();
    for &seed in &cfg.seeds {
        let mut rng = SimRng::new(seed ^ 0x6AA9_0004);
        let cap = hy4_split::HY4_DECODE_GRAPH_CACHE_CAP;
        let log = Rc::new(RefCell::new(Vec::<CacheEvent>::new()));
        let mut cache: LruCacheCore<hy4_split::DecodeGraphKey, TrackedGraph> =
            LruCacheCore::new(cap);
        let mut next_id = 1u64;
        let mut expected_evictions = 0u64;

        for _ in 0..cfg.ticks.min(256) {
            let m = rng.range_usize(1, 8);
            let sparse = rng.chance(1, 2);
            let mut lens = [256usize; 8];
            if m >= 4 && rng.chance(2, 3) {
                let dom = rng.range_usize(1, 4.min(m - 1));
                for slot in lens.iter_mut().take(dom) {
                    *slot = rng.range_usize(4096, 65_536);
                }
            } else {
                for slot in lens.iter_mut().take(m) {
                    *slot = rng.range_usize(32, 32_768);
                }
            }
            let dsa_plan = hy4_split::plan_hy4_mla_split_k(&lens[..m], 64, false, 22_282_240);
            let swa_plan = hy4_split::plan_hy4_mla_split_k(&lens[..m], 64, true, 22_282_240);
            let key = hy4_split::DecodeGraphKey::from_plans(m, sparse, dsa_plan, swa_plan);

            let op = rng.next_usize(10);
            if op < 5 {
                let is_hit = cache.contains_key(&key);
                let is_full_evict = !is_hit && cache.len() >= cap;
                let before_len = log.borrow().len();
                let dropped: bool = cache
                    .insert_with_sync(
                        key,
                        TrackedGraph {
                            id: next_id,
                            log: Rc::clone(&log),
                        },
                        || {
                            log.borrow_mut().push(CacheEvent::Sync);
                            Ok::<(), ()>(())
                        },
                    )
                    .expect("sync ok");
                next_id += 1;
                if is_full_evict {
                    expected_evictions += 1;
                }
                assert_eq!(dropped, is_hit || is_full_evict);
                {
                    let log_ref = log.borrow();
                    let slice = &log_ref[before_len..];
                    if dropped {
                        assert_eq!(slice.first(), Some(&CacheEvent::Sync));
                    } else {
                        assert!(slice.is_empty());
                    }
                }
                log.borrow_mut().push(CacheEvent::OpEnd);
            } else if op < 8 {
                let _ = cache.get(&key);
            } else if op == 8 {
                let _ = cache
                    .remove_with_sync(&key, || {
                        log.borrow_mut().push(CacheEvent::Sync);
                        Ok::<(), ()>(())
                    })
                    .expect("sync ok");
                log.borrow_mut().push(CacheEvent::OpEnd);
            } else {
                let _ = cache
                    .clear_with_sync(|| {
                        log.borrow_mut().push(CacheEvent::Sync);
                        Ok::<(), ()>(())
                    })
                    .expect("sync ok");
                log.borrow_mut().push(CacheEvent::OpEnd);
            }
            assert!(cache.len() <= cap);
            assert_eq!(cache.evictions(), expected_evictions);
        }

        let _ = cache
            .clear_with_sync(|| {
                log.borrow_mut().push(CacheEvent::Sync);
                Ok::<(), ()>(())
            })
            .expect("final clear sync ok");
        log.borrow_mut().push(CacheEvent::OpEnd);
        assert!(cache.is_empty());
        verify_sync_before_every_drop(&log.borrow(), &format!("dst seed={seed}"));
    }
}
