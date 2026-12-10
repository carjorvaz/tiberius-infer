use crate::config::GLM53_FLASH_HC_MULT;
use crate::quants::{rmsnorm_unweighted_f32, sigmoid_f32};
use crate::repack_r4::R4Matrix;

pub const MHC_MULT: usize = GLM53_FLASH_HC_MULT;
pub const MHC_MIX_DIM: usize = (2 + MHC_MULT) * MHC_MULT;

#[derive(Clone, Debug)]
pub struct MhcSublayerWeights {
    pub hc_fn: R4Matrix,
    pub hc_base: [f32; MHC_MIX_DIM],
    pub hc_scale: [f32; 3],
}

#[derive(Clone, Debug)]
pub struct MhcLayerWeights {
    pub attn: MhcSublayerWeights,
    pub ffn: MhcSublayerWeights,
}

#[derive(Clone, Debug)]
pub struct MhcPreResult {
    pub mixed: Vec<f32>,
    pub pre: [f32; MHC_MULT],
    pub post: [f32; MHC_MULT],
    pub comb: [[f32; MHC_MULT]; MHC_MULT],
}

pub fn mhc_init_streams(x: &[f32]) -> Vec<f32> {
    let d = x.len();
    let mut out = vec![0.0f32; MHC_MULT * d];
    for s in 0..MHC_MULT {
        out[s * d..(s + 1) * d].copy_from_slice(x);
    }
    out
}

pub fn mhc_sinkhorn(logits: &[f32; MHC_MULT * MHC_MULT], iters: usize, eps: f32) -> [[f32; MHC_MULT]; MHC_MULT] {
    let eps64 = eps as f64;
    let mut c = [[0.0f64; MHC_MULT]; MHC_MULT];

    for src in 0..MHC_MULT {
        let mut max_v = f64::NEG_INFINITY;
        for dst in 0..MHC_MULT {
            let v = logits[src * MHC_MULT + dst] as f64;
            if v > max_v {
                max_v = v;
            }
        }
        let mut sum = 0.0f64;
        for dst in 0..MHC_MULT {
            let e = ((logits[src * MHC_MULT + dst] as f64) - max_v).exp();
            c[src][dst] = e;
            sum += e;
        }
        let inv = 1.0f64 / sum;
        for dst in 0..MHC_MULT {
            c[src][dst] = c[src][dst] * inv + eps64;
        }
    }

    let norm_cols = |m: &mut [[f64; MHC_MULT]; MHC_MULT]| {
        for dst in 0..MHC_MULT {
            let mut col_sum = eps64;
            for row in m.iter() {
                col_sum += row[dst];
            }
            let inv = 1.0f64 / col_sum;
            for row in m.iter_mut() {
                row[dst] *= inv;
            }
        }
    };

    let norm_rows = |m: &mut [[f64; MHC_MULT]; MHC_MULT]| {
        for row in m.iter_mut() {
            let mut row_sum = eps64;
            for &val in row.iter() {
                row_sum += val;
            }
            let inv = 1.0f64 / row_sum;
            for val in row.iter_mut() {
                *val *= inv;
            }
        }
    };

    norm_cols(&mut c);
    for _ in 1..iters {
        norm_rows(&mut c);
        norm_cols(&mut c);
    }

    let mut out = [[0.0f32; MHC_MULT]; MHC_MULT];
    for src in 0..MHC_MULT {
        for dst in 0..MHC_MULT {
            out[src][dst] = c[src][dst] as f32;
        }
    }
    out
}

pub fn mhc_pre(
    streams: &[f32],
    w: &MhcSublayerWeights,
    n_embd: usize,
    rms_eps: f32,
    sinkhorn_iters: usize,
    hc_eps: f32,
) -> Result<MhcPreResult, String> {
    let hc_dim = MHC_MULT * n_embd;
    if streams.len() != hc_dim {
        return Err(format!(
            "mhc_pre streams len {} != expected {hc_dim}",
            streams.len()
        ));
    }
    let mut flat_norm = vec![0.0f32; hc_dim];
    rmsnorm_unweighted_f32(streams, rms_eps, &mut flat_norm);

    let mut mixes = [0.0f32; MHC_MIX_DIM];
    w.hc_fn.matvec(&flat_norm, &mut mixes);

    let s_pre = w.hc_scale[0];
    let s_post = w.hc_scale[1];
    let s_comb = w.hc_scale[2];

    let mut pre = [0.0f32; MHC_MULT];
    let mut post = [0.0f32; MHC_MULT];
    for i in 0..MHC_MULT {
        pre[i] = sigmoid_f32(mixes[i] * s_pre + w.hc_base[i]) + hc_eps;
        post[i] = 2.0f32 * sigmoid_f32(mixes[MHC_MULT + i] * s_post + w.hc_base[MHC_MULT + i]);
    }

    let mut comb_logits = [0.0f32; MHC_MULT * MHC_MULT];
    for k in 0..(MHC_MULT * MHC_MULT) {
        let idx = 2 * MHC_MULT + k;
        comb_logits[k] = mixes[idx] * s_comb + w.hc_base[idx];
    }
    let comb = mhc_sinkhorn(&comb_logits, sinkhorn_iters, hc_eps);

    let mut mixed = vec![0.0f32; n_embd];
    for j in 0..n_embd {
        let mut acc = 0.0f64;
        for s in 0..MHC_MULT {
            acc += (pre[s] as f64) * (streams[s * n_embd + j] as f64);
        }
        mixed[j] = acc as f32;
    }

    Ok(MhcPreResult {
        mixed,
        pre,
        post,
        comb,
    })
}

pub fn mhc_post(
    sublayer_out: &[f32],
    residual: &[f32],
    pre_res: &MhcPreResult,
    n_embd: usize,
    out_streams: &mut [f32],
) -> Result<(), String> {
    let hc_dim = MHC_MULT * n_embd;
    if sublayer_out.len() != n_embd || residual.len() != hc_dim || out_streams.len() != hc_dim {
        return Err("mhc_post slice dimension mismatch".to_string());
    }
    for dst in 0..MHC_MULT {
        let p_dst = pre_res.post[dst] as f64;
        let dst_off = dst * n_embd;
        for j in 0..n_embd {
            let mut acc = p_dst * (sublayer_out[j] as f64);
            for src in 0..MHC_MULT {
                acc += (pre_res.comb[src][dst] as f64) * (residual[src * n_embd + j] as f64);
            }
            out_streams[dst_off + j] = acc as f32;
        }
    }
    Ok(())
}

pub fn mhc_collapse_mean(streams: &[f32], n_embd: usize, out: &mut [f32]) -> Result<(), String> {
    let hc_dim = MHC_MULT * n_embd;
    if streams.len() != hc_dim || out.len() != n_embd {
        return Err("mhc_collapse_mean slice dimension mismatch".to_string());
    }
    let inv = 1.0f64 / (MHC_MULT as f64);
    for j in 0..n_embd {
        let mut acc = 0.0f64;
        for s in 0..MHC_MULT {
            acc += streams[s * n_embd + j] as f64;
        }
        out[j] = (acc * inv) as f32;
    }
    Ok(())
}
