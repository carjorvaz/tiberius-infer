use crate::attn_res::rmsnorm_no_gamma_f32;
use crate::loop_state::Inkling2KvSlot;

#[inline]
pub fn log_pos_scale_f32(pos: usize, floor: usize, alpha: f32) -> f32 {
    assert!(floor > 0);
    let ratio = (((pos as f64) + 1.0) / (floor as f64)).max(1.0);
    (1.0 + (alpha as f64) * ratio.ln()) as f32
}

pub fn l2_clip_heads_f32(
    x: &mut [f32],
    scale: Option<&[f32]>,
    n_heads: usize,
    head_dim: usize,
    threshold: f32,
) {
    assert_eq!(x.len(), n_heads * head_dim);
    if let Some(sc) = scale {
        assert_eq!(sc.len(), n_heads * head_dim);
    }
    let thr = threshold as f64;
    for h in 0..n_heads {
        let base = h * head_dim;
        let slice = &mut x[base..base + head_dim];
        if let Some(sc) = scale {
            let sc_h = &sc[base..base + head_dim];
            for d in 0..head_dim {
                slice[d] = ((slice[d] as f64) * (sc_h[d] as f64)) as f32;
            }
        }
        let mut sq = 0.0f64;
        for &v in slice.iter() {
            let vf = v as f64;
            sq += vf * vf;
        }
        let norm = sq.sqrt();
        if norm > thr && norm > 0.0 {
            let factor = thr / norm;
            for v in slice.iter_mut() {
                *v = ((*v as f64) * factor) as f32;
            }
        }
    }
}

pub fn v_rmsnorm_no_gamma_heads_f32(
    v: &mut [f32],
    n_head_kv: usize,
    head_dim: usize,
    eps: f32,
) {
    assert_eq!(v.len(), n_head_kv * head_dim);
    let mut tmp = vec![0.0f32; head_dim];
    for h in 0..n_head_kv {
        let base = h * head_dim;
        rmsnorm_no_gamma_f32(&v[base..base + head_dim], eps, &mut tmp);
        v[base..base + head_dim].copy_from_slice(&tmp);
    }
}

pub fn compute_rel_bias_table_f32(
    r_cur: &[f32],
    attn_rel_bias: &[f32],
    sinks: &[f32],
    n_head: usize,
    d_rel: usize,
    n_extent: usize,
) -> Vec<f32> {
    assert_eq!(r_cur.len(), n_head * d_rel);
    assert_eq!(attn_rel_bias.len(), n_extent * d_rel);
    assert_eq!(sinks.len(), n_head);

    let stride = n_extent + 1;
    let mut table = vec![0.0f32; n_head * stride];
    for h in 0..n_head {
        let rh = &r_cur[h * d_rel..(h + 1) * d_rel];
        let sink = sinks[h] as f64;
        let out_h = &mut table[h * stride..(h + 1) * stride];
        for d in 0..n_extent {
            let brow = &attn_rel_bias[d * d_rel..(d + 1) * d_rel];
            let mut dot = 0.0f64;
            for k in 0..d_rel {
                dot += (brow[k] as f64) * (rh[k] as f64);
            }
            out_h[d] = (dot - sink) as f32;
        }
        out_h[n_extent] = (-sink) as f32;
    }
    table
}

pub fn gqa_rel_zero_sink_step_f32(
    q: &[f32],
    kv_slot: &Inkling2KvSlot,
    bias_table: &[f32],
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    pos: usize,
    n_extent: usize,
    out: &mut [f32],
) {
    assert_eq!(q.len(), n_head * head_dim);
    assert_eq!(out.len(), n_head * head_dim);
    assert_eq!(n_head % n_head_kv, 0);
    let stride = n_extent + 1;
    assert_eq!(bias_table.len(), n_head * stride);
    assert!(pos < kv_slot.len);

    let group = n_head / n_head_kv;
    let kv_dim = n_head_kv * head_dim;
    let scale = 1.0f64 / (head_dim as f64).sqrt();
    let start_t = if kv_slot.is_swa && pos >= kv_slot.window {
        pos - kv_slot.window + 1
    } else {
        0
    };
    let n_keys = pos - start_t + 1;
    let mut scores = vec![0.0f64; n_keys];

    for h in 0..n_head {
        let kvh = h / group;
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        let bh = &bias_table[h * stride..(h + 1) * stride];

        let mut max_s = 0.0f64;
        for (ki, t) in (start_t..=pos).enumerate() {
            let kh = &kv_slot.k[t * kv_dim + kvh * head_dim..t * kv_dim + (kvh + 1) * head_dim];
            let mut dot = 0.0f64;
            for d in 0..head_dim {
                dot += (qh[d] as f64) * (kh[d] as f64);
            }
            let dist = pos - t;
            let b_idx = if dist < n_extent { dist } else { n_extent };
            let s = dot * scale + (bh[b_idx] as f64);
            scores[ki] = s;
            if s > max_s {
                max_s = s;
            }
        }

        let mut denom = (-max_s).exp();
        for sc in &mut scores {
            let w = (*sc - max_s).exp();
            *sc = w;
            denom += w;
        }
        let inv_denom = 1.0f64 / denom;

        let oh = &mut out[h * head_dim..(h + 1) * head_dim];
        for d in 0..head_dim {
            let mut acc = 0.0f64;
            for (ki, t) in (start_t..=pos).enumerate() {
                let vh =
                    &kv_slot.v[t * kv_dim + kvh * head_dim..t * kv_dim + (kvh + 1) * head_dim];
                acc += (scores[ki] * inv_denom) * (vh[d] as f64);
            }
            oh[d] = acc as f32;
        }
    }
}

pub fn apply_sigmoid_gate_inplace_f32(attn_out: &mut [f32], gate_logits: &[f32]) {
    assert_eq!(attn_out.len(), gate_logits.len());
    for (o, &g) in attn_out.iter_mut().zip(gate_logits.iter()) {
        let sig = 1.0f64 / (1.0f64 + (-(g as f64)).exp());
        *o = ((*o as f64) * sig) as f32;
    }
}

pub fn apply_final_logit_softcap_inplace_f32(logits: &mut [f32], cap: f32) {
    if cap <= 0.0 {
        return;
    }
    let c = cap as f64;
    let inv_c = 1.0f64 / c;
    for v in logits.iter_mut() {
        *v = (c * ((*v as f64) * inv_c).tanh()) as f32;
    }
}
