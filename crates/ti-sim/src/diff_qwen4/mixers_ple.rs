use core::f64::consts::TAU;
use ti_format::gguf::GgmlType;
use ti_qwen4::config::{DEFAULT_PLE_EOS_TOKEN_ID, DEFAULT_PLE_MULTIPLIERS};
use super::oracle::{gdn_chunked_wy_f64, gdn_step_f64, hc_combine_f64, hc_mix_fused_f64, hc_mix_split_f64, imrope_fp64_inplace, matvec_f64, oracle_ple_hash_sequence, ple_step_f64, qsa_step_f64, quantize_q8_f64, dequantize_q8_f64, rms_norm_f64, silu_f64, MiniQwen4State, OracleGdnState, OracleGdnWeights, OraclePleHashConfig, OraclePleState, OracleQsaCache, OracleQsaWeights};
use ti_qwen4::ple::{ple_hash_histories, ple_hash_sequence, PleConvState, PleHashConfig, PleTable};
use crate::harness::{check_close_f64, check_invariant, SimFailure, SimRng};
use crate::oracle_quants::independent_dequant_f64;
use super::oracle::{build_mini_qwen4_model, rand_f64_vec};
use super::quants_r4::make_quant_matrix;
use super::SUITE;

pub(super) fn run_hc_split_vs_fused_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "hc_split_eq_fused_and_combine";
    let mut rng = SimRng::new(seed ^ 0x4100_0004);
    let d = 32usize;
    let hc = 4usize;
    let hc_lr = 16usize;
    let hc_dim = d * hc;
    let eps = 1e-6f64;

    let res_hc = rand_f64_vec(&mut rng, hc_dim, 1.0);
    let w_norm: Vec<f64> = (0..hc_dim).map(|_| 0.8 + rng.next_f64() * 0.4).collect();
    let w_down = rand_f64_vec(&mut rng, hc_lr * hc_dim, 0.25);
    let w_inject = rand_f64_vec(&mut rng, hc * hc_dim, 0.25);
    let mut w_down_inject = Vec::with_capacity((hc_lr + hc) * hc_dim);
    w_down_inject.extend_from_slice(&w_down);
    w_down_inject.extend_from_slice(&w_inject);
    let w_up = rand_f64_vec(&mut rng, hc_dim * hc_lr, 0.25);

    let (m_split, inj_split_opt) =
        hc_mix_split_f64(&res_hc, &w_norm, &w_down, &w_up, Some(&w_inject), d, hc, hc_lr, eps);
    let inj_split = inj_split_opt.expect("inject present");
    let (m_fused, inj_fused) =
        hc_mix_fused_f64(&res_hc, &w_norm, &w_down_inject, &w_up, d, hc, hc_lr, eps);

    for i in 0..d {
        check_invariant(
            SUITE,
            scenario,
            seed,
            i as u64,
            m_split[i].to_bits() == m_fused[i].to_bits(),
            "HC split mixed == HC fused mixed bit-exact (0.0 diff)",
            || format!("i={i} split={} fused={}", m_split[i], m_fused[i]),
        )?;
    }
    for c in 0..hc {
        check_invariant(
            SUITE,
            scenario,
            seed,
            (d + c) as u64,
            inj_split[c].to_bits() == inj_fused[c].to_bits(),
            "HC split inject == HC fused inject bit-exact (0.0 diff)",
            || format!("c={c} split={} fused={}", inj_split[c], inj_fused[c]),
        )?;
    }

    let block_out = rand_f64_vec(&mut rng, d, 0.8);
    let combined = hc_combine_f64(&res_hc, &block_out, &inj_fused, d, hc);
    for c in 0..hc {
        let w = 2.0 / (1.0 + (-inj_fused[c]).exp());
        for i in 0..d {
            let exp = res_hc[c * d + i] + w * block_out[i];
            check_close_f64(
                SUITE,
                scenario,
                seed,
                (c * d + i) as u64,
                "hc_combine_f64 uses 2*sigmoid(inject)",
                combined[c * d + i],
                exp,
                1e-13,
                1e-13,
            )?;
        }
    }

    Ok(3)
}

pub(super) fn run_gdn_step_vs_chunked_wy_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "gdn_step_vs_chunked_wy_cs64_sigmoid_cyclic";
    let mut rng = SimRng::new(seed ^ 0x4100_0005);
    let mut checks = 0u64;

    let d = 16usize;
    let s_dim = 8usize;
    let h_k = 2usize;
    let h_v = 6usize;
    let conv_k = 4usize;
    let conv_ch = (2 * h_k + h_v) * s_dim;
    let val_dim = h_v * s_dim;

    let weights = OracleGdnWeights {
        d,
        s_dim,
        h_k,
        h_v,
        conv_k,
        w_qkv: rand_f64_vec(&mut rng, conv_ch * d, 0.2),
        w_gate: rand_f64_vec(&mut rng, val_dim * d, 0.25),
        w_beta: rand_f64_vec(&mut rng, h_v * d, 0.25),
        w_alpha: rand_f64_vec(&mut rng, h_v * d, 0.2),
        ssm_conv1d: rand_f64_vec(&mut rng, conv_ch * conv_k, 0.3),
        ssm_dt_bias: rand_f64_vec(&mut rng, h_v, 0.3),
        ssm_a: (0..h_v).map(|_| -(0.15 + rng.next_f64() * 0.45)).collect(),
        ssm_norm: (0..s_dim).map(|_| 0.8 + rng.next_f64() * 0.4).collect(),
        ssm_out: rand_f64_vec(&mut rng, d * val_dim, 0.2),
        eps: 1e-6,
    };

    let n_tokens = 150usize;
    let x_seq = rand_f64_vec(&mut rng, n_tokens * d, 0.6);

    let mut st_step = OracleGdnState::new(s_dim, h_k, h_v, conv_k);
    let mut out_step = Vec::with_capacity(n_tokens * d);
    for t in 0..n_tokens {
        let y = gdn_step_f64(&weights, &mut st_step, &x_seq[t * d..(t + 1) * d]);
        out_step.extend_from_slice(&y);
    }

    let mut st_wy = OracleGdnState::new(s_dim, h_k, h_v, conv_k);
    let out_wy = gdn_chunked_wy_f64(&weights, &mut st_wy, &x_seq, n_tokens, 64);

    for i in 0..out_step.len() {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            i as u64,
            "GDN step vs chunked WY CS=64 output",
            out_wy[i],
            out_step[i],
            1e-11,
            1e-11,
        )?;
    }
    for i in 0..st_step.s_mat.len() {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            i as u64,
            "GDN step vs chunked WY CS=64 final S matrix",
            st_wy.s_mat[i],
            st_step.s_mat[i],
            1e-11,
            1e-11,
        )?;
    }
    for i in 0..st_step.conv_buf.len() {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            i as u64,
            "GDN step vs chunked WY CS=64 final conv_buf",
            st_wy.conv_buf[i],
            st_step.conv_buf[i],
            1e-13,
            1e-13,
        )?;
    }
    checks += 3;

    let mut w_sig = weights.clone();
    w_sig.w_qkv.fill(0.0);
    for ch in 0..conv_ch {
        w_sig.w_qkv[ch * d] = 1.0;
        w_sig.ssm_conv1d[ch * conv_k + (conv_k - 1)] = 1.0;
    }
    w_sig.w_gate.fill(0.0);
    for r in 0..val_dim {
        w_sig.w_gate[r * d] = -4.0;
    }
    w_sig.ssm_norm.fill(1.0);
    w_sig.ssm_out.fill(0.0);
    for c in 0..val_dim {
        w_sig.ssm_out[c] = 1.0;
    }
    let mut x_pos = vec![0.0f64; d];
    x_pos[0] = 1.0;
    let mut st_sig = OracleGdnState::new(s_dim, h_k, h_v, conv_k);
    let y_sig = gdn_step_f64(&w_sig, &mut st_sig, &x_pos);
    check_invariant(
        SUITE,
        scenario,
        seed,
        999,
        y_sig[0] > 0.0,
        "GDN gate uses positive sigmoid(z) (NOT negative silu(z)) when z = -4.0",
        || format!("y_sig[0]={}", y_sig[0]),
    )?;
    checks += 1;

    Ok(checks)
}

pub(super) fn run_qsa_imrope_1m_and_indexer_diff(seed: u64, is_heavy: bool) -> Result<u64, SimFailure> {
    let scenario = "qsa_imrope_1m_q8kv_indexer_tail";
    let mut rng = SimRng::new(seed ^ 0x4100_0006);
    let mut checks = 0u64;

    let head_dim = 256usize;
    let n_rot = 64usize;
    let pos = 1_048_576usize;
    let freq_base = 10_000_000.0f64;

    let orig = rand_f64_vec(&mut rng, head_dim, 1.5);
    let mut got = orig.clone();
    imrope_fp64_inplace(&mut got, n_rot, pos, freq_base);

    let half = n_rot / 2;
    let mut norm_in = 0.0f64;
    let mut norm_out = 0.0f64;
    for i in 0..head_dim {
        norm_in += orig[i] * orig[i];
        norm_out += got[i] * got[i];
    }
    check_close_f64(
        SUITE,
        scenario,
        seed,
        0,
        "IMRoPE @ 1,048,576 preserves L2 norm",
        norm_out.sqrt(),
        norm_in.sqrt(),
        1e-12,
        1e-12,
    )?;

    for i in n_rot..head_dim {
        check_invariant(
            SUITE,
            scenario,
            seed,
            i as u64,
            got[i].to_bits() == orig[i].to_bits(),
            "IMRoPE leaves 75% NoPE dims 64..256 bit-exact untouched",
            || format!("dim={i} got={} orig={}", got[i], orig[i]),
        )?;
    }

    for i in 0..half {
        let inv_f = freq_base.powf(-(2.0 * (i as f64)) / (n_rot as f64));
        let ang = ((pos as f64) * inv_f).rem_euclid(TAU);
        let (s, c) = ang.sin_cos();
        let exp0 = orig[i] * c - orig[i + half] * s;
        let exp1 = orig[i] * s + orig[i + half] * c;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            i as u64,
            "IMRoPE @ 1M NeoX half-split low lane",
            got[i],
            exp0,
            1e-13,
            1e-13,
        )?;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            (half + i) as u64,
            "IMRoPE @ 1M NeoX half-split high lane",
            got[i + half],
            exp1,
            1e-13,
            1e-13,
        )?;
    }
    checks += 2;

    let v_sample = rand_f64_vec(&mut rng, head_dim, 2.0);
    let (qs, sc) = quantize_q8_f64(&v_sample);
    let deq = dequantize_q8_f64(&qs, sc);
    let amax = v_sample.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    let q_bound = (amax / 127.0) * 0.5001 + 1e-12;
    for i in 0..head_dim {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            i as u64,
            "Q8 KV roundtrip error <= 0.5 LSB",
            deq[i],
            v_sample[i],
            q_bound,
            0.0,
        )?;
    }
    checks += 1;

    if is_heavy {
        let d = 16usize;
        let n_head = 4usize;
        let n_head_kv = 2usize;
        let hd = 16usize;
        let nr = 8usize;
        let idx_h = 2usize;
        let idx_dim = 8usize;
        let r = 4usize;
        let top_k = 8usize;

        let qw = OracleQsaWeights {
            d,
            n_head,
            n_head_kv,
            head_dim: hd,
            n_rot: nr,
            rope_freq_base: 10_000_000.0,
            idx_n_head: idx_h,
            idx_dim,
            compress_ratio: r,
            idx_top_k: top_k,
            eps: 1e-6,
            w_q: rand_f64_vec(&mut rng, n_head * hd * 2 * d, 0.2),
            w_k: rand_f64_vec(&mut rng, n_head_kv * hd * d, 0.2),
            w_v: rand_f64_vec(&mut rng, n_head_kv * hd * d, 0.2),
            w_o: rand_f64_vec(&mut rng, d * n_head * hd, 0.2),
            q_norm: (0..hd).map(|_| 0.9 + rng.next_f64() * 0.2).collect(),
            k_norm: (0..hd).map(|_| 0.9 + rng.next_f64() * 0.2).collect(),
            idx_q_proj: rand_f64_vec(&mut rng, idx_h * idx_dim * d, 0.25),
            idx_k_proj: rand_f64_vec(&mut rng, idx_dim * d, 0.25),
            idx_q_norm: (0..idx_dim).map(|_| 0.9 + rng.next_f64() * 0.2).collect(),
            idx_k_norm: (0..idx_dim).map(|_| 0.9 + rng.next_f64() * 0.2).collect(),
        };

        let mut cache_f64 = OracleQsaCache::new(false);
        let mut cache_q8 = OracleQsaCache::new(true);
        let seq_len = 22usize;
        let mut last_f64 = Vec::new();
        let mut last_q8 = Vec::new();
        for pos_i in 0..seq_len {
            let x = rand_f64_vec(&mut rng, d, 0.7);
            last_f64 = qsa_step_f64(&qw, &mut cache_f64, &x, pos_i);
            last_q8 = qsa_step_f64(&qw, &mut cache_q8, &x, pos_i);
        }
        for i in 0..d {
            check_close_f64(
                SUITE,
                scenario,
                seed,
                i as u64,
                "QSA Q8 KV vs FP64 KV over sparse r=4 indexer (n_kv=22 > top_k+r-1=11)",
                last_q8[i],
                last_f64[i],
                2e-2,
                5e-2,
            )?;
        }

        let mut tail_cache = cache_f64.clone();
        for c in 20..22 {
            for elem in tail_cache.v_cache[c].iter_mut() {
                *elem += 100.0;
            }
        }
        let x_probe = rand_f64_vec(&mut rng, d, 0.7);
        let mut c_base = cache_f64.clone();
        let y_base = qsa_step_f64(&qw, &mut c_base, &x_probe, seq_len);
        let y_tail = qsa_step_f64(&qw, &mut tail_cache, &x_probe, seq_len);
        let tail_delta: f64 = y_base
            .iter()
            .zip(y_tail.iter())
            .map(|(&a, &b)| (a - b).abs())
            .sum();
        check_invariant(
            SUITE,
            scenario,
            seed,
            100,
            tail_delta > 1e-2,
            "QSA r=4 indexer (+1e9 local tail) forces incomplete tail tokens into active set",
            || format!("tail_delta={tail_delta:.6e}"),
        )?;
        checks += 2;
    }

    Ok(checks)
}

fn independent_ple_hash_row(
    cfg: &PleHashConfig,
    tokens: &[i32],
    pos: usize,
) -> Vec<u32> {
    let eos = cfg.eos_token_id as u64;
    let eos_i32 = cfg.eos_token_id as i32;
    let mut ctx = vec![eos; cfg.ngram_size];
    ctx[0] = if tokens[pos] < 0 { eos } else { tokens[pos] as u64 };
    for s in 1..cfg.ngram_size {
        if pos < s {
            break;
        }
        let prev = tokens[pos - s];
        if prev < 0 || prev == eos_i32 {
            break;
        }
        ctx[s] = prev as u64;
    }
    let mut out = vec![0u32; cfg.n_heads];
    let mut rolling = ctx[0].wrapping_mul(cfg.multipliers[0]);
    for o in 1..cfg.ngram_size {
        rolling ^= ctx[o].wrapping_mul(cfg.multipliers[o]);
        for h in 0..cfg.heads_per_ngram {
            let col = (o - 1) * cfg.heads_per_ngram + h;
            let b = (rolling % (cfg.head_vocab_sizes[col] as u64)) as u32;
            out[col] = b + cfg.head_offsets[col];
        }
    }
    out
}

pub(super) fn run_ple_3gram_table_and_dilated_conv_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "ple_3gram_eos248044_table_dilated_conv";
    let mut rng = SimRng::new(seed ^ 0x4100_0007);
    let mut checks = 0u64;

    let head_vocab = 64u32;
    let pcfg = PleHashConfig {
        ngram_size: 3,
        heads_per_ngram: 2,
        n_heads: 4,
        head_dim: 32,
        eos_token_id: DEFAULT_PLE_EOS_TOKEN_ID,
        image_token_id: 248_056,
        multipliers: DEFAULT_PLE_MULTIPLIERS.to_vec(),
        head_offsets: vec![0, head_vocab, 2 * head_vocab, 3 * head_vocab],
        head_vocab_sizes: vec![head_vocab; 4],
    };

    let eos = DEFAULT_PLE_EOS_TOKEN_ID as i32;
    let tokens = vec![
        101,
        202,
        303,
        eos,
        555,
        666,
        777,
        rng.range_i32(1, 240_000),
        rng.range_i32(1, 240_000),
    ];
    let mut got_seq = vec![0u32; tokens.len() * pcfg.n_heads];
    ple_hash_sequence(&pcfg, &tokens, 0, &mut got_seq);

    let oracle_pcfg = OraclePleHashConfig {
        ngram_size: pcfg.ngram_size,
        heads_per_ngram: pcfg.heads_per_ngram,
        n_heads: pcfg.n_heads,
        head_dim: pcfg.head_dim,
        eos_token_id: pcfg.eos_token_id,
        image_token_id: pcfg.image_token_id,
        multipliers: pcfg.multipliers.clone(),
        head_offsets: pcfg.head_offsets.clone(),
        head_vocab_sizes: pcfg.head_vocab_sizes.clone(),
    };
    let mut oracle_seq = vec![0u32; tokens.len() * pcfg.n_heads];
    oracle_ple_hash_sequence(&oracle_pcfg, &tokens, 0, &mut oracle_seq);
    check_invariant(
        SUITE,
        scenario,
        seed,
        49,
        oracle_seq == got_seq,
        "independent oracle_ple_hash_sequence matches production ple_hash_sequence bit-exact",
        || format!("got={got_seq:?} oracle={oracle_seq:?}"),
    )?;

    for pos in 0..tokens.len() {
        let exp = independent_ple_hash_row(&pcfg, &tokens, pos);
        for h in 0..pcfg.n_heads {
            check_invariant(
                SUITE,
                scenario,
                seed,
                ((pos << 4) | h) as u64,
                got_seq[pos * pcfg.n_heads + h] == exp[h],
                "ple_hash_sequence matches independent 3-gram XOR oracle",
                || format!("pos={pos} h={h} got={} exp={}", got_seq[pos * pcfg.n_heads + h], exp[h]),
            )?;
        }
    }

    let fresh = vec![555i32, 666, 777];
    let mut got_fresh = vec![0u32; fresh.len() * pcfg.n_heads];
    ple_hash_sequence(&pcfg, &fresh, 0, &mut got_fresh);
    check_invariant(
        SUITE,
        scenario,
        seed,
        50,
        got_seq[4 * pcfg.n_heads..7 * pcfg.n_heads] == got_fresh[..],
        "EOS=248044 resets PLE 3-gram window identically to fresh sequence",
        || format!("post_eos={:?} fresh={:?}", &got_seq[4 * pcfg.n_heads..7 * pcfg.n_heads], got_fresh),
    )?;

    let hists: Vec<&[i32]> = (1..=tokens.len()).map(|end| &tokens[..end]).collect();
    let mut got_hist = vec![0u32; tokens.len() * pcfg.n_heads];
    ple_hash_histories(&pcfg, &hists, &mut got_hist);
    check_invariant(
        SUITE,
        scenario,
        seed,
        51,
        got_hist == got_seq,
        "ple_hash_histories == ple_hash_sequence bit-exact",
        || "ple_hash_histories diverged from ple_hash_sequence".to_string(),
    )?;
    checks += 3;

    let n_rows = (4 * head_vocab) as usize;
    let hd = pcfg.head_dim;
    for (ti, &ty) in [GgmlType::IQ4_NL, GgmlType::BF16, GgmlType::Q8_0, GgmlType::F16, GgmlType::F32]
        .iter()
        .enumerate()
    {
        let raw = make_quant_matrix(&mut rng, ty, n_rows, hd);
        let rb = ty.nbytes(hd).unwrap();
        let tbl = PleTable::from_owned(ty, hd, raw.clone())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, ti as u64, "PleTable::from_owned", e.to_string()))?;
        let sample_ids = &got_seq[..8];
        let mut out_f32 = vec![0.0f32; sample_ids.len() * hd];
        tbl.gather_f32(sample_ids, &mut out_f32, None)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, ti as u64, "PleTable::gather_f32", e.to_string()))?;
        for (ri, &rid) in sample_ids.iter().enumerate() {
            let r_u = rid as usize;
            let exp = independent_dequant_f64(ty, &raw[r_u * rb..(r_u + 1) * rb], hd);
            for c in 0..hd {
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    ((ti << 10) | (ri << 6) | c) as u64,
                    &format!("PleTable {ty:?} gather_f32 vs f64 oracle"),
                    out_f32[ri * hd + c] as f64,
                    exp[c],
                    1e-5,
                    1e-5,
                )?;
            }
        }
        checks += 1;
    }

    let hc_dim = 16usize;
    let conv_k = 4usize;
    let dil = 3usize;
    let n_steps = 16usize;
    let w_conv: Vec<f32> = (0..hc_dim * conv_k).map(|_| rng.signed_f32(0.5)).collect();
    let seq_in: Vec<f32> = (0..n_steps * hc_dim).map(|_| rng.signed_f32(1.0)).collect();

    let mut st = PleConvState::new(hc_dim, conv_k, dil);
    check_invariant(
        SUITE,
        scenario,
        seed,
        200,
        st.history_len == 9,
        "dilated conv1d (k=4, dil=3) has history_len == 9",
        || format!("history_len={}", st.history_len),
    )?;
    let mut got_conv = vec![0.0f32; n_steps * hc_dim];
    st.forward_sequence(&seq_in, n_steps, &w_conv, &mut got_conv);

    for t in 0..n_steps {
        for ch in 0..hc_dim {
            let mut acc = 0.0f64;
            for k in 0..conv_k {
                let lag = (conv_k - 1 - k) * dil;
                let xv = if t >= lag {
                    seq_in[(t - lag) * hc_dim + ch] as f64
                } else {
                    0.0
                };
                acc += (w_conv[ch * conv_k + k] as f64) * xv;
            }
            let exp = silu_f64(acc);
            check_close_f64(
                SUITE,
                scenario,
                seed,
                ((t << 6) | ch) as u64,
                "PleConvState dilated conv1d (k=4, dil=3) + SiLU vs f64 oracle",
                got_conv[t * hc_dim + ch] as f64,
                exp,
                1e-5,
                1e-5,
            )?;
        }
    }
    checks += 1;

    Ok(checks)
}

pub(super) fn run_output_hc_and_mtp_oracle_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "output_hc_and_mtp_blk40_end_to_end";
    let mut rng = SimRng::new(seed ^ 0x4100_0008);
    let mut checks = 0u64;

    let model = build_mini_qwen4_model(&mut rng);
    let mut st = MiniQwen4State::new(&model, false);
    let prompt = [1i32, 7, 13, 4, 19, 2];

    let mut last_out = None;
    for (ti, &tok) in prompt.iter().enumerate() {
        let step = model.forward_token(&mut st, tok);
        let (final_h, inj) = hc_mix_split_f64(
            &step.pre_output_hc,
            &model.output_hc_norm,
            &model.output_hc_down,
            &model.output_hc_up,
            None,
            model.d,
            model.hc,
            model.hc_lr,
            model.eps,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            ti as u64,
            inj.is_none(),
            "output_hc has no inject projection and no separate output_norm",
            || "unexpected inject on output_hc".to_string(),
        )?;
        let exp_logits = matvec_f64(&model.output, &final_h, model.vocab, model.d);
        for v in 0..model.vocab {
            check_close_f64(
                SUITE,
                scenario,
                seed,
                ((ti << 6) | v) as u64,
                "output_hc logits match independent head projection",
                step.logits[v],
                exp_logits[v],
                1e-12,
                1e-12,
            )?;
        }
        last_out = Some(step);
        checks += 1;
    }

    let trunk_step = last_out.unwrap();
    let mut cur_h = trunk_step.pre_output_hc;
    let mut cur_tok = trunk_step
        .logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as i32;
    let mtp = model.mtp.as_ref().unwrap();

    for step_idx in 0..3usize {
        let pos = prompt.len() - 1 + step_idx;
        let mtp_out = model.forward_mtp_step(&mut st, &cur_h, cur_tok, pos);
        let (head_h, _) = hc_mix_split_f64(
            &mtp_out.pre_output_hc,
            &mtp.hc_head_norm,
            &mtp.hc_head_down,
            &mtp.hc_head_up,
            None,
            model.d,
            model.hc,
            model.hc_lr,
            model.eps,
        );
        let exp_logits = matvec_f64(&model.output, &head_h, model.vocab, model.d);
        for v in 0..model.vocab {
            check_close_f64(
                SUITE,
                scenario,
                seed,
                ((step_idx << 6) | v) as u64,
                "MTP blk.40 hc_head + shared output matches independent projection",
                mtp_out.logits[v],
                exp_logits[v],
                1e-12,
                1e-12,
            )?;
        }

        let h_n = rms_norm_f64(&cur_h, &mtp.hnorm, model.eps);
        let e_n = rms_norm_f64(
            &model.tok_embd[(cur_tok as usize) * model.d..(cur_tok as usize + 1) * model.d],
            &mtp.enorm,
            model.eps,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            (500 + step_idx) as u64,
            h_n.iter().all(|x| x.is_finite())
                && e_n.iter().all(|x| x.is_finite())
                && st.mtp_qsa.as_ref().unwrap().k_cache.len() == step_idx + 1,
            "MTP blk.40 advances its dedicated QSA cache and keeps all activations finite",
            || format!("step={step_idx}"),
        )?;

        cur_h = mtp_out.pre_output_hc;
        cur_tok = mtp_out
            .logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as i32;
        checks += 1;
    }

    let ple_w = model.layers[0].ple.as_ref().unwrap();
    let mut ple_st_a = OraclePleState::new(model.d * model.hc, ple_w.conv_k, ple_w.dilation);
    let mut ple_st_b = ple_st_a.clone();
    let res_hc = rand_f64_vec(&mut rng, model.d * model.hc, 0.5);
    let out_a = ple_step_f64(ple_w, &mut ple_st_a, &[1, 7, 13], &res_hc);
    let out_b = ple_step_f64(ple_w, &mut ple_st_b, &[1, 7, 13], &res_hc);
    check_invariant(
        SUITE,
        scenario,
        seed,
        600,
        out_a == out_b && ple_st_a.ring == ple_st_b.ring,
        "ple_step_f64 is deterministic bit-exact",
        || "ple_step_f64 mismatch".to_string(),
    )?;
    checks += 1;

    Ok(checks)
}
