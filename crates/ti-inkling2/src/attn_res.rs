pub fn rmsnorm_no_gamma_f32(x: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    assert_eq!(out.len(), n);
    if n == 0 {
        return;
    }
    let mut sum_sq = 0.0f64;
    for &v in x {
        let vf = v as f64;
        sum_sq += vf * vf;
    }
    let inv = 1.0f64 / ((sum_sq / (n as f64)) + (eps as f64)).sqrt();
    for i in 0..n {
        out[i] = ((x[i] as f64) * inv) as f32;
    }
}

pub fn rmsnorm_weighted_f32(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    assert_eq!(weight.len(), n);
    assert_eq!(out.len(), n);
    if n == 0 {
        return;
    }
    let mut sum_sq = 0.0f64;
    for &v in x {
        let vf = v as f64;
        sum_sq += vf * vf;
    }
    let inv = 1.0f64 / ((sum_sq / (n as f64)) + (eps as f64)).sqrt();
    for i in 0..n {
        out[i] = ((x[i] as f64) * inv * (weight[i] as f64)) as f32;
    }
}

pub fn attn_res_mix_f32(
    blocks: &[Vec<f32>],
    cur: &[f32],
    queries: &[f32],
    n_queries: usize,
    eps: f32,
) -> Vec<Vec<f32>> {
    let n_embd = cur.len();
    assert_eq!(queries.len(), n_queries * n_embd);

    let n_states = blocks.len() + 1;
    let mut states = Vec::with_capacity(n_states);
    for blk in blocks.iter().rev() {
        assert_eq!(blk.len(), n_embd);
        let mut normed = vec![0.0f32; n_embd];
        rmsnorm_no_gamma_f32(blk, eps, &mut normed);
        states.push(normed);
    }
    let mut cur_normed = vec![0.0f32; n_embd];
    rmsnorm_no_gamma_f32(cur, eps, &mut cur_normed);
    states.push(cur_normed);

    let scale = 1.0f64 / (n_embd as f64).sqrt();
    let mut out = Vec::with_capacity(n_queries);
    let mut scores = vec![0.0f64; n_states];

    for qi in 0..n_queries {
        let q = &queries[qi * n_embd..(qi + 1) * n_embd];
        let mut max_s = f64::NEG_INFINITY;
        for s_idx in 0..n_states {
            let st = &states[s_idx];
            let mut dot = 0.0f64;
            for j in 0..n_embd {
                dot += (st[j] as f64) * (q[j] as f64);
            }
            let sc = dot * scale;
            scores[s_idx] = sc;
            if sc > max_s {
                max_s = sc;
            }
        }
        let mut sum_exp = 0.0f64;
        for sc in &mut scores {
            let e = (*sc - max_s).exp();
            *sc = e;
            sum_exp += e;
        }
        let inv_sum = 1.0f64 / sum_exp;
        let mut mixed = vec![0.0f32; n_embd];
        for j in 0..n_embd {
            let mut acc = 0.0f64;
            for s_idx in 0..n_states {
                acc += (scores[s_idx] * inv_sum) * (states[s_idx][j] as f64);
            }
            mixed[j] = acc as f32;
        }
        out.push(mixed);
    }
    out
}

pub fn apply_attn_res_block_boundary(
    phys_layer: usize,
    attn_res_block_size: usize,
    inp_sa: &[f32],
    attn_out: &[f32],
    blocks: &mut Vec<Vec<f32>>,
) -> Vec<f32> {
    assert_eq!(inp_sa.len(), attn_out.len());
    assert!(attn_res_block_size > 0);
    if phys_layer % attn_res_block_size == 0 {
        blocks.push(inp_sa.to_vec());
        attn_out.to_vec()
    } else {
        let mut ffn_inp = Vec::with_capacity(inp_sa.len());
        for (&a, &b) in inp_sa.iter().zip(attn_out.iter()) {
            ffn_inp.push(((a as f64) + (b as f64)) as f32);
        }
        ffn_inp
    }
}
