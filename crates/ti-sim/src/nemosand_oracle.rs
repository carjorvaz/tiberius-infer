use std::collections::{BTreeMap, BTreeSet};
#[cfg(not(miri))]
use std::sync::Arc;

use ti_engram::donor_bpe::{
    build_gpt2_byte_tables, split_cjk_kana, split_numbers_1_to_3, split_step3_regex,
    DonorBpeTokenizer, DONOR_BPE_DEFAULT_CACHE_CAP,
};
use ti_engram::graft::{
    apply_engram_gate_inject_f32, apply_engram_gate_inject_f64, compute_ds41_engram_row_ids,
    dequant_q8_0_row, dequant_q8_0_row_scalar, engram_signed_sqrt_gate_f32,
    engram_signed_sqrt_gate_f64, engram_signed_sqrt_sigmoid_f32, engram_signed_sqrt_sigmoid_f64,
    f16_to_f32, f32_to_f16, is_tekken_control, matvec_f16_rows_f32, matvec_q8_0_rows_f32,
    parse_token_map_bytes, quantize_f16_rows_to_q8_0, shuffle_in_bucket_splitmix64,
    CausalSuffixBridge, Ds41Q8EngramTable, EngramGraftMeta, NemoSandAdapterWeights,
    DEFAULT_ENGRAM_ALPHA, DEFAULT_ENGRAM_CACHE_SLOTS, DEFAULT_ENGRAM_SHUFFLE_SEED,
    DEFAULT_ENGRAM_STREAM_MASK, DEFAULT_ENGRAM_TAU, DEFAULT_ENGRAM_WINDOW, DS41_BLK1_MULTIPLIERS,
    DS41_ENGRAM_HEADS_PER_NGRAM, DS41_ENGRAM_HEAD_DIM, DS41_ENGRAM_NGRAM_SIZE, DS41_ENGRAM_N_COLS,
    DS41_ENGRAM_Q8_0_BLOCK_BYTES, DS41_ENGRAM_Q8_0_BLOCK_SIZE, DS41_ENGRAM_Q8_0_ROW_BYTES,
    DS41_ENGRAM_ROW_DIM, TEKKEN_CONTROL_ID_CUTOFF, TEKKEN_INST_CLOSE_ID, TEKKEN_THINK_CLOSE_ID,
    TEKKEN_THINK_OPEN_ID,
};
#[cfg(not(miri))]
use ti_format::gguf::GgufModel;
use ti_format::gguf::{GgufArray, GgufValue};
#[cfg(not(miri))]
use ti_format::ortho_proj::{composite_adapter_cache_key_with_engram, OrthoProjMode};
#[cfg(not(miri))]
use ti_kv::{KvDtype, PagedKvPool, KV_BLOCK_SIZE};
use ti_nemochonk::config::{NemoChonkEngramConfig, NemoChonkRuntimeConfig};
#[cfg(not(miri))]
use ti_nemochonk::config::{NemoChonkConfig, NemoChonkTensorMap};
#[cfg(not(miri))]
use ti_nemochonk::cpu_moe::CpuMoePrecision;
#[cfg(not(miri))]
use ti_nemochonk::forward_cpu::{
    forward_token_cpu, forward_token_cpu_with_adapters, CpuEngramStepInput, CpuForwardAdapters,
    NemoChonkCpuModel,
};
#[cfg(not(miri))]
use ti_nemochonk::state::{CheckpointPhase, NemoChonkState, StateSpecMode};

use crate::bmc_dst::BmcStats;
#[cfg(not(miri))]
use crate::diff_nemochonk::{
    argmax_f32, argmax_f64, build_synth_nemochonk_gguf_bytes, oracle_dense_ffn, oracle_gdp_step,
    oracle_latent_moe, oracle_matvec_f64, oracle_mqa_dsa_step_with_margin, oracle_wide_init,
    oracle_wide_read, oracle_wide_write, OracleFfnF64, OracleMixerF64, OracleNemoChonkModelF64,
    OracleNemoChonkStateF64, OracleStepOutputF64, SynthNemoChonkVariant,
};
use crate::diff_nemochonk::rel_l2_f64;
#[cfg(not(miri))]
use crate::harness::TempFileGuard;
use crate::harness::{
    check_invariant, run_seeds_parallel, sim_threads, SimConfig, SimFailure, SimReport, SimRng,
};

pub const SUITE: &str = "nemosand_oracle";

const DEMO_DS_IDS: [i32; 28] = [
    43, 62, 62, 60, 51, 44, 63, 62, 47, 55, 61, 58, 47, 45, 51, 48, 51, 47, 60, 55, 61, 47, 59,
    63, 47, 56, 45, 47,
];

const DEMO_TRUE_HASH: [u32; DS41_ENGRAM_N_COLS] = [
    14_459_485, 22_372_737, 46_286_154, 54_199_616, 78_113_247, 86_026_919, 109_940_764,
    117_854_646, 138_414_538, 145_502_962, 168_591_559, 191_680_256, 198_768_972, 221_857_867,
    228_946_777, 252_035_870, 266_659_427, 276_912_467, 303_165_664, 313_418_834, 323_672_068,
    349_925_465, 360_178_829, 370_432_257,
];

const DEMO_SHUFFLED_HASH: [u32; DS41_ENGRAM_N_COLS] = [
    6_835_256, 25_684_223, 43_202_219, 52_434_350, 77_023_865, 94_987_736, 96_054_058,
    116_484_637, 139_327_861, 157_655_863, 174_617_283, 184_487_880, 205_507_981, 208_004_166,
    230_417_475, 251_488_842, 258_299_178, 284_326_672, 294_572_779, 316_908_869, 327_628_422,
    337_437_318, 353_400_214, 380_976_154,
];

const DEMO_PRIMES: [u32; DS41_ENGRAM_N_COLS] = [
    16_000_057, 16_000_059, 16_000_061, 16_000_063, 16_000_065, 16_000_067, 16_000_069,
    16_000_071, 16_000_073, 16_000_075, 16_000_077, 16_000_079, 16_000_081, 16_000_083,
    16_000_085, 16_000_087, 16_000_089, 16_000_091, 16_000_093, 16_000_095, 16_000_097,
    16_000_099, 16_000_101, 16_000_103,
];

const DEMO_OFFSETS: [u32; DS41_ENGRAM_N_COLS] = [
    0, 16_000_200, 32_000_400, 48_000_600, 64_000_800, 80_001_000, 96_001_200, 112_001_400,
    128_001_600, 144_001_800, 160_002_000, 176_002_200, 192_002_400, 208_002_600, 224_002_800,
    240_003_000, 256_003_200, 272_003_400, 288_003_600, 304_003_800, 320_004_000, 336_004_200,
    352_004_400, 368_004_600,
];

const SYNTH_HEAD_DIM: usize = 32;
const SYNTH_ROW_DIM: usize = DS41_ENGRAM_N_COLS * SYNTH_HEAD_DIM;
const SYNTH_PRIMES: [u32; DS41_ENGRAM_N_COLS] = [
    17, 19, 23, 29, 31, 37, 41, 43, 17, 19, 23, 29, 31, 37, 41, 43, 17, 19, 23, 29, 31, 37, 41,
    43,
];
const SYNTH_OFFSETS: [u32; DS41_ENGRAM_N_COLS] = [
    0, 17, 36, 59, 88, 119, 156, 197, 240, 257, 276, 299, 328, 359, 396, 437, 480, 497, 516, 539,
    568, 599, 636, 677,
];
const SYNTH_NUM_ROWS: usize = 720;

#[inline]
fn fold_hash(h: &mut u64, x: u64) {
    *h ^= x;
    *h = h.wrapping_mul(0x0000_0100_0000_01b3);
}

#[inline]
fn oracle_f16_to_f64(bits: u16) -> f64 {
    let sign = if (bits & 0x8000) != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x03ff) as u32;
    if exp == 0 {
        if frac == 0 {
            sign * 0.0
        } else {
            sign * (frac as f64) * 2.0f64.powi(-24)
        }
    } else if exp == 31 {
        if frac == 0 {
            sign * f64::INFINITY
        } else {
            f64::NAN
        }
    } else {
        sign * (1.0 + (frac as f64) / 1024.0) * 2.0f64.powi(exp - 15)
    }
}

#[inline]
fn oracle_f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = frac | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        return sign | ((m + half) >> shift) as u16;
    }
    let rounded = frac + 0x0000_1000;
    if rounded >= 0x0080_0000 {
        let e2 = e + 1;
        if e2 >= 31 {
            sign | 0x7c00
        } else {
            sign | ((e2 as u16) << 10)
        }
    } else {
        sign | ((e as u16) << 10) | ((rounded >> 13) as u16)
    }
}

fn oracle_dequant_q8_0_row_f64(raw: &[u8], len: usize) -> Vec<f64> {
    let nb = len / 32;
    let mut out = vec![0.0f64; len];
    for b in 0..nb {
        let off = b * 34;
        let scale = oracle_f16_to_f64(u16::from_le_bytes([raw[off], raw[off + 1]]));
        for i in 0..32 {
            out[b * 32 + i] = scale * (raw[off + 2 + i] as i8 as f64);
        }
    }
    out
}

fn oracle_quantize_q8_0_vec(vals: &[f32]) -> Vec<u8> {
    let nb = vals.len() / 32;
    let mut out = vec![0u8; nb * 34];
    for b in 0..nb {
        let sl = &vals[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in sl {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d = amax / 127.0f32;
        let id = if d != 0.0 { 1.0f32 / d } else { 0.0f32 };
        let d16 = oracle_f32_to_f16(d).to_le_bytes();
        let off = b * 34;
        out[off] = d16[0];
        out[off + 1] = d16[1];
        for i in 0..32 {
            out[off + 2 + i] = (sl[i] * id).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
    out
}

#[inline]
fn oracle_shuffle_in_bucket(
    row_id: u32,
    offset: u32,
    prime: u32,
    seed: u64,
    slot: usize,
    col: usize,
) -> u32 {
    let r = row_id.wrapping_sub(offset) as u64;
    let salt = seed
        .wrapping_mul(64)
        .wrapping_add((slot as u64).wrapping_mul(24))
        .wrapping_add(col as u64)
        .wrapping_add(1);
    let mut x = r.wrapping_add(0x9e37_79b9_7f4a_7c15u64.wrapping_mul(salt));
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9u64);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11ebu64);
    x ^= x >> 31;
    offset.wrapping_add((x % (prime as u64)) as u32)
}

#[allow(clippy::too_many_arguments)]
fn oracle_hash_24(
    mult: &[u64; 4],
    offs: &[u32; 24],
    primes: &[u32; 24],
    token_map: &[i32],
    pad_mapped: i32,
    ds_ids: &[i32],
    shuffled: bool,
    seed: u64,
    slot: usize,
) -> Option<[u32; 24]> {
    if ds_ids.is_empty() {
        return None;
    }
    let cid = |t: i32| -> i32 {
        if t >= 0 && (t as usize) < token_map.len() {
            token_map[t as usize]
        } else {
            -1
        }
    };
    let n = ds_ids.len();
    let c0 = cid(ds_ids[n - 1]);
    if c0 < 0 {
        return None;
    }
    let mut toks = [0u64; 4];
    toks[0] = c0 as u64;
    let mut blocked = false;
    for s in 1..4 {
        let c = if n > s { cid(ds_ids[n - 1 - s]) } else { -1 };
        if c < 0 {
            blocked = true;
        }
        toks[s] = if blocked { pad_mapped as u64 } else { c as u64 };
    }
    let mut rolling = toks[0].wrapping_mul(mult[0]);
    let mut out = [0u32; 24];
    for o in 1..4 {
        rolling ^= toks[o].wrapping_mul(mult[o]);
        for h in 0..8 {
            let col = (o - 1) * 8 + h;
            let mut rid = offs[col].wrapping_add((rolling % (primes[col] as u64)) as u32);
            if shuffled {
                rid = oracle_shuffle_in_bucket(rid, offs[col], primes[col], seed, slot, col);
            }
            out[col] = rid;
        }
    }
    Some(out)
}

#[inline]
fn oracle_signed_sqrt_sigmoid_f64(dot: f64) -> f64 {
    let mag = dot.abs().max(1e-6).sqrt();
    let smag = if dot < 0.0 { -mag } else { mag };
    1.0 / (1.0 + (-smag).exp())
}

#[inline]
fn oracle_signed_sqrt_gate_f64(dot: f64, tau: f64, smooth_temp: f64) -> f64 {
    let g_sig = oracle_signed_sqrt_sigmoid_f64(dot);
    if smooth_temp > 0.0 {
        let z = (g_sig - tau) / smooth_temp;
        let sig = 1.0 / (1.0 + (-z).exp());
        let ind = (1.03019738 * sig - 0.03019738).clamp(0.0, 1.0);
        (g_sig * ind).clamp(0.0, 1.0)
    } else {
        (g_sig - tau).clamp(0.0, 1.0)
    }
}

fn oracle_matvec_plain_f64(mat: &[f64], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; rows];
    for r in 0..rows {
        let row = &mat[r * cols..(r + 1) * cols];
        let mut acc = 0.0f64;
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        out[r] = acc;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn oracle_engram_gate_inject_f64(
    streams: &mut [f64],
    kv_out: &[f64],
    w_gate: &[f64],
    smask: &[f64],
    keep: f64,
    alpha: f64,
    d: usize,
    n_streams: usize,
    shared_key: bool,
    rms_eps: f64,
    tau: f64,
    smooth_temp: f64,
) {
    if alpha == 0.0 || keep == 0.0 {
        return;
    }
    let val_off = (if shared_key { 1 } else { n_streams }) * d;
    let val = &kv_out[val_off..val_off + d];
    let inv_sqrt_d = 1.0 / (d as f64).sqrt();

    for s in 0..n_streams {
        let sm = smask[s];
        if sm == 0.0 {
            continue;
        }
        let x_s = &mut streams[s * d..(s + 1) * d];
        let k_off = if shared_key { 0 } else { s * d };
        let k_s = &kv_out[k_off..k_off + d];
        let g_s = &w_gate[s * d..(s + 1) * d];

        let mut ss_x = 0.0f64;
        let mut ss_k = 0.0f64;
        for i in 0..d {
            ss_x += x_s[i] * x_s[i];
            ss_k += k_s[i] * k_s[i];
        }
        let inv_x = 1.0 / ((ss_x / (d as f64)) + rms_eps).sqrt();
        let inv_k = 1.0 / ((ss_k / (d as f64)) + rms_eps).sqrt();
        let mut dot = 0.0f64;
        for i in 0..d {
            let xn = x_s[i] * inv_x;
            let kn = k_s[i] * inv_k;
            dot += xn * kn * g_s[i];
        }
        dot *= inv_sqrt_d;
        let g_eff = oracle_signed_sqrt_gate_f64(dot, tau, smooth_temp);
        let scale = g_eff * sm * keep * alpha;
        if scale != 0.0 {
            for i in 0..d {
                x_s[i] += scale * val[i];
            }
        }
    }
}

#[cfg(not(miri))]
#[allow(clippy::too_many_arguments)]
fn oracle_forward_nano_with_nemosand_f64(
    model: &OracleNemoChonkModelF64,
    st: &mut OracleNemoChonkStateF64,
    tok: usize,
    engram_row_f64: Option<&[f64]>,
    w_kv_f64: &[f64],
    kv_rows: usize,
    row_dim: usize,
    shared_key: bool,
    w_gate_f64: &[f64],
    smask: &[f64],
    keep: f64,
    alpha: f64,
    tau: f64,
    smooth_temp: f64,
) -> OracleStepOutputF64 {
    let emb = &model.token_embd[tok * model.n_embd..(tok + 1) * model.n_embd];
    let mut streams = oracle_wide_init(emb, model.wide_streams);
    let mut layer_routes = Vec::new();
    let mut mqa_selected = Vec::new();
    let mut min_idx_margin = f64::INFINITY;

    for blk in &model.trunk {
        if blk.layer == 1 {
            if let Some(erow) = engram_row_f64 {
                if alpha != 0.0 && keep != 0.0 {
                    let kv_out = oracle_matvec_plain_f64(w_kv_f64, kv_rows, row_dim, erow);
                    let mut flat_streams = Vec::with_capacity(model.wide_streams * model.n_embd);
                    for s in 0..model.wide_streams {
                        flat_streams.extend_from_slice(&streams[s]);
                    }
                    oracle_engram_gate_inject_f64(
                        &mut flat_streams,
                        &kv_out,
                        w_gate_f64,
                        smask,
                        keep,
                        alpha,
                        model.n_embd,
                        model.wide_streams,
                        shared_key,
                        model.rms_eps,
                        tau,
                        smooth_temp,
                    );
                    for s in 0..model.wide_streams {
                        streams[s].copy_from_slice(
                            &flat_streams[s * model.n_embd..(s + 1) * model.n_embd],
                        );
                    }
                }
            }
        }
        let cur = oracle_wide_read(&streams, &blk.hc_attn_read, &blk.attn_norm, model.rms_eps);
        let shortcut_opt = match &blk.ffn {
            OracleFfnF64::LatentMoE {
                ffn_pre_exp_norm,
                hc_moe_read,
                ..
            } => Some(oracle_wide_read(
                &streams,
                hc_moe_read,
                ffn_pre_exp_norm,
                model.rms_eps,
            )),
            _ => None,
        };
        let mixer_out = match &blk.mixer {
            OracleMixerF64::Gdp { gdp_idx, weights } => oracle_gdp_step(
                weights,
                &mut st.gdp_states[*gdp_idx],
                &cur,
                model.rms_eps,
                model.l2_eps,
                model.decay_min,
            ),
            OracleMixerF64::MqaDsa { mqa_idx, weights } => {
                let (out, sel, margin) = oracle_mqa_dsa_step_with_margin(
                    weights,
                    &mut st.mqa_caches[*mqa_idx],
                    &cur,
                    model.ln_eps,
                );
                if margin < min_idx_margin {
                    min_idx_margin = margin;
                }
                mqa_selected.push((blk.layer, sel));
                out
            }
        };
        oracle_wide_write(
            &mut streams,
            &blk.hc_attn_mix,
            &blk.hc_attn_write,
            &mixer_out,
        );
        match &blk.ffn {
            OracleFfnF64::None => {}
            OracleFfnF64::Dense {
                ffn_norm,
                hc_ffn_read,
                hc_ffn_write,
                hc_ffn_mix,
                weights,
            } => {
                let cur_ffn = oracle_wide_read(&streams, hc_ffn_read, ffn_norm, model.rms_eps);
                let ffn_out = oracle_dense_ffn(weights, &cur_ffn, model.relu2_clamp);
                oracle_wide_write(&mut streams, hc_ffn_mix, hc_ffn_write, &ffn_out);
            }
            OracleFfnF64::LatentMoE {
                ffn_norm,
                hc_ffn_read,
                hc_ffn_write,
                hc_ffn_mix,
                weights,
                ..
            } => {
                let cur_ffn = oracle_wide_read(&streams, hc_ffn_read, ffn_norm, model.rms_eps);
                let routed_in = shortcut_opt.as_deref().unwrap_or(&cur_ffn);
                let (ffn_out, dec) = oracle_latent_moe(
                    weights,
                    &cur_ffn,
                    routed_in,
                    model.rms_eps,
                    model.relu2_clamp,
                );
                layer_routes.push((blk.layer, dec));
                oracle_wide_write(&mut streams, hc_ffn_mix, hc_ffn_write, &ffn_out);
            }
        }
    }

    let h_final = oracle_wide_read(&streams, &model.hc_head_read, &model.output_norm, model.rms_eps);
    let logits = oracle_matvec_f64(&model.output, model.vocab_size, model.n_embd, &h_final);
    let greedy_tok = argmax_f64(&logits);
    let mut best = f64::NEG_INFINITY;
    let mut second = f64::NEG_INFINITY;
    for &v in &logits {
        if v > best {
            second = best;
            best = v;
        } else if v > second {
            second = v;
        }
    }
    st.trunk_pos += 1;
    OracleStepOutputF64 {
        h_final,
        logits,
        greedy_tok,
        top1_margin: (best - second).abs(),
        min_idx_margin,
        layer_routes,
        mqa_selected,
    }
}

fn build_demo_donor_tokenizer() -> Result<DonorBpeTokenizer, String> {
    let mut tokens: Vec<String> = (0..80).map(|i| format!("<u{i}>")).collect();
    let mappings: [(usize, &str); 15] = [
        (43, "a"),
        (44, "b"),
        (45, "c"),
        (47, "e"),
        (48, "f"),
        (51, "i"),
        (55, "-"),
        (56, "n"),
        (58, "p"),
        (59, "q"),
        (60, "r"),
        (61, "s"),
        (62, "t"),
        (63, "u"),
        (64, " "),
    ];
    for &(id, s) in &mappings {
        tokens[id] = s.to_string();
    }
    DonorBpeTokenizer::from_parts(tokens, Vec::new(), None)
}

fn build_synth_donor_tokenizer() -> Result<DonorBpeTokenizer, String> {
    let (byte_to_char, _) = build_gpt2_byte_tables();
    let mut tokens = Vec::with_capacity(280);
    let mut types = Vec::with_capacity(280);
    tokens.push("<|bos|>".to_string());
    types.push(3i32);
    tokens.push("<|eos|>".to_string());
    types.push(3i32);
    tokens.push("<|pad|>".to_string());
    types.push(1i32);
    tokens.push("<|unused|>".to_string());
    types.push(5i32);
    for b in 0..256usize {
        tokens.push(byte_to_char[b].to_string());
        types.push(1i32);
    }
    let sp = byte_to_char[b' ' as usize];
    tokens.push("ab".to_string());
    types.push(1i32);
    tokens.push("abc".to_string());
    types.push(1i32);
    tokens.push(format!("{sp}th"));
    types.push(1i32);
    tokens.push(format!("{sp}the"));
    types.push(1i32);
    tokens.push("unmergedword".to_string());
    types.push(1i32);
    let merges = vec![
        "a b".to_string(),
        "ab c".to_string(),
        format!("{sp}t h"),
        format!("{sp}th e"),
    ];
    DonorBpeTokenizer::from_parts(tokens, merges, Some(&types))
}

fn build_synth_engram_table_bytes(rng: &mut SimRng, num_rows: usize, head_dim: usize) -> Vec<u8> {
    let nb = head_dim / DS41_ENGRAM_Q8_0_BLOCK_SIZE;
    let row_bytes = nb * DS41_ENGRAM_Q8_0_BLOCK_BYTES;
    let data_offset = 64usize;
    let mut bytes = vec![0u8; data_offset + num_rows * row_bytes];
    let mut row_f32 = vec![0.0f32; head_dim];
    for r in 0..num_rows {
        for j in 0..head_dim {
            row_f32[j] = rng.signed_f32(0.85);
        }
        let q8 = oracle_quantize_q8_0_vec(&row_f32);
        let off = data_offset + r * row_bytes;
        bytes[off..off + row_bytes].copy_from_slice(&q8);
    }
    bytes
}

fn build_synth_adapter_slices(
    rng: &mut SimRng,
    d: usize,
    row_dim: usize,
    n_streams: usize,
    identical_keys: bool,
) -> (Vec<u8>, Vec<u8>, Vec<f64>, Vec<f64>) {
    let block_elems = d * row_dim;
    let mut kv_f16 = Vec::with_capacity((n_streams + 1) * block_elems * 2);
    let mut kv_f64 = Vec::with_capacity((n_streams + 1) * block_elems);
    let mut key0_f16 = Vec::with_capacity(block_elems * 2);
    let mut key0_f64 = Vec::with_capacity(block_elems);
    for _ in 0..block_elems {
        let v = rng.signed_f32(0.18);
        let h = oracle_f32_to_f16(v);
        key0_f16.extend_from_slice(&h.to_le_bytes());
        key0_f64.push(oracle_f16_to_f64(h));
    }
    for s in 0..n_streams {
        if identical_keys || s == 0 {
            kv_f16.extend_from_slice(&key0_f16);
            kv_f64.extend_from_slice(&key0_f64);
        } else {
            for _ in 0..block_elems {
                let v = rng.signed_f32(0.18);
                let h = oracle_f32_to_f16(v);
                kv_f16.extend_from_slice(&h.to_le_bytes());
                kv_f64.push(oracle_f16_to_f64(h));
            }
        }
    }
    for _ in 0..block_elems {
        let v = rng.signed_f32(0.12);
        let h = oracle_f32_to_f16(v);
        kv_f16.extend_from_slice(&h.to_le_bytes());
        kv_f64.push(oracle_f16_to_f64(h));
    }
    let mut gate_bytes = Vec::with_capacity(n_streams * d * 4);
    let mut gate_f64 = Vec::with_capacity(n_streams * d);
    let mut g0 = Vec::with_capacity(d);
    for _ in 0..d {
        g0.push(rng.signed_f32(1.2));
    }
    for s in 0..n_streams {
        if identical_keys || s == 0 {
            for &v in &g0 {
                gate_bytes.extend_from_slice(&v.to_le_bytes());
                gate_f64.push(v as f64);
            }
        } else {
            for _ in 0..d {
                let v = rng.signed_f32(1.2);
                gate_bytes.extend_from_slice(&v.to_le_bytes());
                gate_f64.push(v as f64);
            }
        }
    }
    (kv_f16, gate_bytes, kv_f64, gate_f64)
}

fn build_synth_meta(vocab: usize) -> Result<EngramGraftMeta, String> {
    let mut tmap = vec![-1i32; vocab];
    for (i, slot) in tmap.iter_mut().enumerate() {
        if i == 2 {
            *slot = 2;
        } else if i >= 4 {
            *slot = (i as i32) - 1;
        }
    }
    EngramGraftMeta::new(
        SYNTH_HEAD_DIM,
        SYNTH_NUM_ROWS as u64,
        2,
        2,
        DS41_BLK1_MULTIPLIERS,
        SYNTH_OFFSETS,
        SYNTH_PRIMES,
        tmap,
    )
}

pub fn run_bmc_nemosand() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_nemosand_exhaustive";
    let mut transitions = 0u64;
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        DS41_ENGRAM_NGRAM_SIZE == 4
            && DS41_ENGRAM_HEADS_PER_NGRAM == 8
            && DS41_ENGRAM_N_COLS == 24
            && DS41_ENGRAM_HEAD_DIM == 256
            && DS41_ENGRAM_ROW_DIM == 6144
            && DS41_ENGRAM_Q8_0_BLOCK_SIZE == 32
            && DS41_ENGRAM_Q8_0_BLOCK_BYTES == 34
            && DS41_ENGRAM_Q8_0_ROW_BYTES == 272
            && TEKKEN_CONTROL_ID_CUTOFF == 1000
            && DEFAULT_ENGRAM_WINDOW == 8
            && DEFAULT_ENGRAM_CACHE_SLOTS == 131_072
            && (DEFAULT_ENGRAM_ALPHA - 0.80).abs() < 1e-6
            && (DEFAULT_ENGRAM_TAU - 0.05).abs() < 1e-6
            && DEFAULT_ENGRAM_SHUFFLE_SEED == 42
            && DEFAULT_ENGRAM_STREAM_MASK == [0.0, 0.0, 1.0]
            && DONOR_BPE_DEFAULT_CACHE_CAP == 65_536,
        "NemoSand ABI constants match verified spec #608",
        || "NemoSand constant mismatch".to_string(),
    )?;
    checks += 1;

    let demo_tmap: Vec<i32> = (0..80i32).collect();
    let demo_meta = EngramGraftMeta::new(
        DS41_ENGRAM_HEAD_DIM,
        400_000_000,
        2,
        2,
        DS41_BLK1_MULTIPLIERS,
        DEMO_OFFSETS,
        DEMO_PRIMES,
        demo_tmap.clone(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "demo_meta", e))?;

    let mut true_direct = [0u32; DS41_ENGRAM_N_COLS];
    let ok_t = compute_ds41_engram_row_ids(&demo_meta, &DEMO_DS_IDS, false, 42, 0, &mut true_direct);
    let mut shuf_direct = [0u32; DS41_ENGRAM_N_COLS];
    let ok_s = compute_ds41_engram_row_ids(&demo_meta, &DEMO_DS_IDS, true, 42, 0, &mut shuf_direct);
    let mut shuf_fn = [0u32; DS41_ENGRAM_N_COLS];
    for c in 0..DS41_ENGRAM_N_COLS {
        shuf_fn[c] = shuffle_in_bucket_splitmix64(
            DEMO_TRUE_HASH[c],
            DEMO_OFFSETS[c],
            DEMO_PRIMES[c],
            42,
            0,
            c,
        );
    }
    let oracle_t = oracle_hash_24(
        &DS41_BLK1_MULTIPLIERS,
        &DEMO_OFFSETS,
        &DEMO_PRIMES,
        &demo_tmap,
        2,
        &DEMO_DS_IDS,
        false,
        42,
        0,
    );
    let oracle_s = oracle_hash_24(
        &DS41_BLK1_MULTIPLIERS,
        &DEMO_OFFSETS,
        &DEMO_PRIMES,
        &demo_tmap,
        2,
        &DEMO_DS_IDS,
        true,
        42,
        0,
    );
    transitions += 2;
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        ok_t
            && ok_s
            && true_direct == DEMO_TRUE_HASH
            && shuf_direct == DEMO_SHUFFLED_HASH
            && shuf_fn == DEMO_SHUFFLED_HASH
            && oracle_t == Some(DEMO_TRUE_HASH)
            && oracle_s == Some(DEMO_SHUFFLED_HASH),
        "NemoSand hash-demo 24-head TRUE_HASH and SHUFFLED_HASH (seed=42) match golden vectors 24/24 bit-exact",
        || format!("true={true_direct:?} shuf={shuf_direct:?}"),
    )?;
    checks += 1;

    let mut demo_tok = build_demo_donor_tokenizer()
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "demo_tok", e))?;
    let bridge = CausalSuffixBridge::new(8, 0)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "bridge(8,0)", e))?;
    let pieces_a = ["attribute", "-", "specifier", "-", "sequence"];
    let pieces_b = ["attr", "ibute-", "spec", "ifier-seq", "uence"];
    let pieces_c = ["a", "ttribute-specifier-sequenc", "e"];
    let hist_a: Vec<i32> = (0..pieces_a.len()).map(|i| 1000 + i as i32).collect();
    let hist_b: Vec<i32> = (0..pieces_b.len()).map(|i| 2000 + i as i32).collect();
    let hist_c: Vec<i32> = (0..pieces_c.len()).map(|i| 3000 + i as i32).collect();
    let mut sb = Vec::new();
    let mut sids = Vec::new();
    let mut rows_a = [0u32; DS41_ENGRAM_N_COLS];
    let mut rows_a_shuf = [0u32; DS41_ENGRAM_N_COLS];
    let mut rows_b = [0u32; DS41_ENGRAM_N_COLS];
    let mut rows_c = [0u32; DS41_ENGRAM_N_COLS];
    let alive_a = bridge.bridge_to_rows(
        &hist_a,
        hist_a.len() - 1,
        |_| false,
        |t, buf| buf.extend_from_slice(pieces_a[(t - 1000) as usize].as_bytes()),
        &mut demo_tok,
        &demo_meta,
        false,
        42,
        0,
        &mut sb,
        &mut sids,
        &mut rows_a,
    );
    let ds_ids_a = sids.clone();
    let alive_as = bridge.bridge_to_rows(
        &hist_a,
        hist_a.len() - 1,
        |_| false,
        |t, buf| buf.extend_from_slice(pieces_a[(t - 1000) as usize].as_bytes()),
        &mut demo_tok,
        &demo_meta,
        true,
        42,
        0,
        &mut sb,
        &mut sids,
        &mut rows_a_shuf,
    );
    let alive_b = bridge.bridge_to_rows(
        &hist_b,
        hist_b.len() - 1,
        |_| false,
        |t, buf| buf.extend_from_slice(pieces_b[(t - 2000) as usize].as_bytes()),
        &mut demo_tok,
        &demo_meta,
        false,
        42,
        0,
        &mut sb,
        &mut sids,
        &mut rows_b,
    );
    let alive_c = bridge.bridge_to_rows(
        &hist_c,
        hist_c.len() - 1,
        |_| false,
        |t, buf| buf.extend_from_slice(pieces_c[(t - 3000) as usize].as_bytes()),
        &mut demo_tok,
        &demo_meta,
        false,
        42,
        0,
        &mut sb,
        &mut sids,
        &mut rows_c,
    );
    transitions += 4;
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        alive_a
            && alive_as
            && alive_b
            && alive_c
            && ds_ids_a.as_slice() == DEMO_DS_IDS.as_slice()
            && rows_a == DEMO_TRUE_HASH
            && rows_a_shuf == DEMO_SHUFFLED_HASH
            && rows_b == DEMO_TRUE_HASH
            && rows_c == DEMO_TRUE_HASH,
        "CausalSuffixBridge + DonorBpeTokenizer achieves exact hash-demo ds_ids and byte-equivalence across different Tekken subword splits",
        || format!("ds_ids={ds_ids_a:?} a={rows_a:?} b={rows_b:?} c={rows_c:?}"),
    )?;
    checks += 1;

    for split_at in 0..hist_a.len() {
        let mut rows_split = [0u32; DS41_ENGRAM_N_COLS];
        let tail = &hist_a[split_at..];
        let ok_sp = bridge.bridge_split_to_rows(
            &hist_a[..split_at],
            tail,
            tail.len() - 1,
            |_| false,
            |t, buf| buf.extend_from_slice(pieces_a[(t - 1000) as usize].as_bytes()),
            &mut demo_tok,
            &demo_meta,
            false,
            42,
            0,
            &mut sb,
            &mut sids,
            &mut rows_split,
        );
        transitions += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            ok_sp && rows_split == DEMO_TRUE_HASH,
            "CausalSuffixBridge::bridge_split_to_rows is bit-identical across every prefix/tail split point",
            || format!("split_at={split_at} ok={ok_sp} rows={rows_split:?}"),
        )?;
    }
    checks += 1;

    let g0 = engram_signed_sqrt_sigmoid_f64(0.0);
    let gn = engram_signed_sqrt_sigmoid_f64(-0.25);
    let gp = engram_signed_sqrt_sigmoid_f64(0.25);
    let g0_ref = oracle_signed_sqrt_sigmoid_f64(0.0);
    let gn_ref = oracle_signed_sqrt_sigmoid_f64(-0.25);
    let gp_ref = oracle_signed_sqrt_sigmoid_f64(0.25);
    let mhc_got = [
        engram_signed_sqrt_gate_f64(0.0, 0.05, 0.0) * 0.0 * 0.80,
        engram_signed_sqrt_gate_f64(2.0, 0.05, 0.0) * 0.0 * 0.80,
        engram_signed_sqrt_gate_f64(1.0, 0.05, 0.0) * 1.0 * 0.80,
    ];
    let g0_f32 = engram_signed_sqrt_sigmoid_f32(0.0);
    let ge_f32 = engram_signed_sqrt_gate_f32(1.0, 0.05, 0.0) * 0.80;
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        (g0 - 0.500_249_999_979_166_6).abs() <= 1e-15
            && (gn - 0.377_540_668_798_145_46).abs() <= 1e-15
            && (gp - 0.622_459_331_201_854_6).abs() <= 1e-15
            && (g0 - g0_ref).abs() <= 1e-15
            && (gn - gn_ref).abs() <= 1e-15
            && (gp - gp_ref).abs() <= 1e-15
            && mhc_got[0] == 0.0
            && mhc_got[1] == 0.0
            && (mhc_got[2] - 0.544_846_862_904_003_9).abs() <= 1e-15
            && ((g0_f32 as f64) - g0).abs() <= 1e-6
            && ((ge_f32 as f64) - mhc_got[2]).abs() <= 1e-6,
        "NemoSand signed-sqrt gate(0, +-0.25) and mhc([0,2,1], tau=0.05, alpha=0.80, smask=[0,0,1]) match exact golden values",
        || format!("g=({g0:.16},{gn:.16},{gp:.16}) mhc={mhc_got:?}"),
    )?;
    checks += 1;

    let d_trap = 8usize;
    let mut x_trap_f32 = vec![0.0f32; 3 * d_trap];
    let mut kv_trap_f32 = vec![0.0f32; 2 * d_trap];
    let mut wg_trap_f32 = vec![1.0f32; 3 * d_trap];
    for s in 0..3 {
        x_trap_f32[s * d_trap] = 1.0 + s as f32;
        x_trap_f32[s * d_trap + 1] = 2.0 + s as f32;
        wg_trap_f32[s * d_trap] = 1.0;
    }
    kv_trap_f32[2] = 1.0;
    kv_trap_f32[3] = -1.0;
    for i in 0..d_trap {
        kv_trap_f32[d_trap + i] = 1.0;
    }
    let orig_trap_f32 = x_trap_f32.clone();
    apply_engram_gate_inject_f32(
        &mut x_trap_f32,
        &kv_trap_f32,
        &wg_trap_f32,
        &[0.0, 0.0, 1.0],
        1.0,
        0.80,
        d_trap,
        3,
        true,
        1e-5,
        0.05,
        0.0,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "half-open trap f32", e))?;
    let mut x_trap_f64: Vec<f64> = orig_trap_f32.iter().map(|&v| v as f64).collect();
    let kv_trap_f64: Vec<f64> = kv_trap_f32.iter().map(|&v| v as f64).collect();
    let wg_trap_f64: Vec<f64> = wg_trap_f32.iter().map(|&v| v as f64).collect();
    apply_engram_gate_inject_f64(
        &mut x_trap_f64,
        &kv_trap_f64,
        &wg_trap_f64,
        &[0.0, 0.0, 1.0],
        1.0,
        0.80,
        d_trap,
        3,
        true,
        1e-5,
        0.05,
        0.0,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "half-open trap f64", e))?;
    let exp_s2_delta = (0.500_249_999_979_166_6 - 0.05) * 0.80;
    let s01_untouched_f32 = x_trap_f32[..2 * d_trap]
        .iter()
        .zip(orig_trap_f32[..2 * d_trap].iter())
        .all(|(a, b)| a.to_bits() == b.to_bits());
    let s01_untouched_f64 = x_trap_f64[..2 * d_trap]
        .iter()
        .zip(orig_trap_f32[..2 * d_trap].iter())
        .all(|(&a, &b)| a == (b as f64));
    let s2_half_open_f64 = (0..d_trap).all(|i| {
        ((x_trap_f64[2 * d_trap + i] - (orig_trap_f32[2 * d_trap + i] as f64)) - exp_s2_delta).abs()
            <= 1e-12
    });
    let s2_half_open_f32 = (0..d_trap).all(|i| {
        (((x_trap_f32[2 * d_trap + i] - orig_trap_f32[2 * d_trap + i]) as f64) - exp_s2_delta).abs()
            <= 1e-6
    });
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        s01_untouched_f32 && s01_untouched_f64 && s2_half_open_f64 && s2_half_open_f32,
        "dot==0.0 half-open trap yields exact 0.0 delta on Streams 0 & 1 and non-zero (gate(0)-tau)*alpha on Stream 2",
        || {
            format!(
                "s01=({s01_untouched_f32},{s01_untouched_f64}) s2=({s2_half_open_f32},{s2_half_open_f64})"
            )
        },
    )?;
    checks += 1;

    let ctrl_ok = is_tekken_control(0, |_| false)
        && is_tekken_control(999, |_| false)
        && !is_tekken_control(1000, |_| false)
        && is_tekken_control(1500, |t| t == 1500);
    let mut ctrl_rows = [7u32; DS41_ENGRAM_N_COLS];
    let dead_cur = bridge.bridge_to_rows(
        &[1000, 999],
        1,
        |_| false,
        |_, buf| buf.extend_from_slice(b"abc"),
        &mut demo_tok,
        &demo_meta,
        false,
        42,
        0,
        &mut sb,
        &mut sids,
        &mut ctrl_rows,
    );
    let mut cut_bytes = Vec::new();
    let mid_ctrl_alive = bridge.extract_window_bytes(
        &[1000, 42, 1001, 1002],
        3,
        |_| false,
        |t, buf| match t {
            1000 => buf.extend_from_slice(b"OLD"),
            1001 => buf.extend_from_slice(b"hi"),
            1002 => buf.extend_from_slice(b"!"),
            _ => buf.extend_from_slice(b"CTRL"),
        },
        &mut cut_bytes,
    );
    let br_m1 = CausalSuffixBridge::new(8, 1)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "bridge(8,1)", e))?;
    let br_m2 = CausalSuffixBridge::new(8, 2)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "bridge(8,2)", e))?;
    let mut m1_bytes = Vec::new();
    let mut m2_bytes = Vec::new();
    let seq_think = [
        1000,
        TEKKEN_INST_CLOSE_ID,
        TEKKEN_THINK_OPEN_ID,
        1001,
        TEKKEN_THINK_CLOSE_ID,
        1002,
    ];
    let m1_ok = br_m1.extract_window_bytes(
        &seq_think,
        seq_think.len() - 1,
        |_| false,
        |t, buf| match t {
            1000 => buf.extend_from_slice(b"Q:"),
            1001 => buf.extend_from_slice(b"TH"),
            1002 => buf.extend_from_slice(b"A"),
            _ => {}
        },
        &mut m1_bytes,
    );
    let m2_ok = br_m2.extract_window_bytes(
        &seq_think,
        seq_think.len() - 1,
        |_| false,
        |t, buf| match t {
            1000 => buf.extend_from_slice(b"Q:"),
            1001 => buf.extend_from_slice(b"TH"),
            1002 => buf.extend_from_slice(b"A"),
            _ => {}
        },
        &mut m2_bytes,
    );
    let br_err = CausalSuffixBridge::new(0, 0).is_err()
        && CausalSuffixBridge::new(65, 0).is_err()
        && CausalSuffixBridge::new(8, 3).is_err();
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        ctrl_ok
            && !dead_cur
            && ctrl_rows == [0u32; DS41_ENGRAM_N_COLS]
            && mid_ctrl_alive
            && cut_bytes == b"hi!"
            && m1_ok
            && m1_bytes == b"THA"
            && m2_ok
            && m2_bytes == b"Q:A"
            && br_err,
        "CausalSuffixBridge enforces <1000 Tekken control DEAD/boundary, modes 0..=2 think-bridge rules, and invalid-arg checks",
        || format!("cut={cut_bytes:?} m1={m1_bytes:?} m2={m2_bytes:?} err={br_err}"),
    )?;
    checks += 1;

    let mut rich_tok = build_synth_donor_tokenizer()
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "rich_tok", e))?;
    let mut enc_abc = Vec::new();
    rich_tok.encode_utf8("abc", &mut enc_abc);
    let mut enc_unmerged = Vec::new();
    rich_tok.encode_utf8("unmergedword", &mut enc_unmerged);
    let mut enc_special = Vec::new();
    rich_tok.encode_utf8("<|bos|>", &mut enc_special);
    let mut enc_bad_utf8 = Vec::new();
    rich_tok.encode_bytes(&[0x80, 0xFF, b'a', b'b', b'c'], &mut enc_bad_utf8);
    let dec_bad = rich_tok.decode_bytes(&enc_bad_utf8);
    rich_tok.set_cache_cap(2);
    let mut tmp_ids = Vec::new();
    rich_tok.encode_utf8("alpha beta gamma delta 123456 \u{4e2d}\u{6587}!", &mut tmp_ids);
    let cap_ok = rich_tok.cache_len() <= 2;
    rich_tok.clear_cache();
    let pretok_ok = split_numbers_1_to_3("x12345y") == vec!["x", "123", "45", "y"]
        && split_cjk_kana("hi\u{4e2d}\u{6587}ok") == vec!["hi", "\u{4e2d}\u{6587}", "ok"]
        && !split_step3_regex("foo-bar  \n").is_empty();
    let mut meta_map = BTreeMap::new();
    meta_map.insert(
        "tokenizer.ggml.model".to_string(),
        GgufValue::String("gpt2".to_string()),
    );
    meta_map.insert(
        "tokenizer.ggml.pre".to_string(),
        GgufValue::String("joyai-llm".to_string()),
    );
    meta_map.insert(
        "tokenizer.ggml.tokens".to_string(),
        GgufValue::Array(GgufArray::String(vec!["a".to_string(), "b".to_string()])),
    );
    meta_map.insert(
        "tokenizer.ggml.merges".to_string(),
        GgufValue::Array(GgufArray::String(vec!["a b".to_string()])),
    );
    let tok_from_meta = DonorBpeTokenizer::from_metadata_map(&meta_map)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "tok from_metadata_map", e))?;
    meta_map.insert(
        "tokenizer.ggml.pre".to_string(),
        GgufValue::String("unsupported-pre".to_string()),
    );
    let bad_pre_err = DonorBpeTokenizer::from_metadata_map(&meta_map).is_err();
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        enc_abc == vec![261]
            && enc_unmerged.len() == "unmergedword".len()
            && !enc_special.contains(&0)
            && dec_bad == vec![0x80, 0xFF, b'a', b'b', b'c']
            && cap_ok
            && rich_tok.cache_len() == 0
            && pretok_ok
            && tok_from_meta.vocab_size() == 2
            && tok_from_meta.merge_count() == 1
            && tok_from_meta.pre_tokenizer_name() == "joyai-llm"
            && bad_pre_err,
        "DonorBpeTokenizer enforces ignore_merges=false, parse_special=false, raw-byte UTF-8 safety, bounded cache eviction, and joyai-llm pre-tokenizer validation",
        || {
            format!(
                "abc={enc_abc:?} unmerged_len={} spec={enc_special:?} dec_bad={dec_bad:?} cap={cap_ok}",
                enc_unmerged.len()
            )
        },
    )?;
    checks += 1;

    let raw_tmap: Vec<i32> = vec![-1, -1, 2, -1, 0, 1, 5, 10, 99, 12345];
    let tmap_i64_bytes: Vec<u8> = raw_tmap
        .iter()
        .flat_map(|&v| (v as i64).to_le_bytes())
        .collect();
    let tmap_i32_bytes: Vec<u8> = raw_tmap.iter().flat_map(|&v| v.to_le_bytes()).collect();
    let parsed_i64 = parse_token_map_bytes(&tmap_i64_bytes, Some(raw_tmap.len()))
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "parse i64 tmap", e))?;
    let parsed_i32 = parse_token_map_bytes(&tmap_i32_bytes, Some(raw_tmap.len()))
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "parse i32 tmap", e))?;
    let parsed_auto64 = parse_token_map_bytes(&tmap_i64_bytes, None)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "parse auto64", e))?;
    let mut bad_i64 = tmap_i64_bytes.clone();
    bad_i64[0..8].copy_from_slice(&(-2i64).to_le_bytes());
    let mut bad_i32 = tmap_i32_bytes.clone();
    bad_i32[0..4].copy_from_slice(&(-5i32).to_le_bytes());
    let tmap_errs = parse_token_map_bytes(&[], None).is_err()
        && parse_token_map_bytes(&[1, 2, 3], None).is_err()
        && parse_token_map_bytes(&tmap_i32_bytes, Some(raw_tmap.len() + 1)).is_err()
        && parse_token_map_bytes(&bad_i64, Some(raw_tmap.len())).is_err()
        && parse_token_map_bytes(&bad_i32, Some(raw_tmap.len())).is_err();

    let mult_json: Vec<String> = DS41_BLK1_MULTIPLIERS
        .iter()
        .map(|m| format!("\"{m}\""))
        .collect();
    let offs_json: Vec<String> = SYNTH_OFFSETS.iter().map(|o| o.to_string()).collect();
    let primes_json: Vec<String> = SYNTH_PRIMES.iter().map(|p| p.to_string()).collect();
    let meta_json = format!(
        "{{\"ngram_size\":4,\"heads_per_ngram\":8,\"ple_head_dim\":{SYNTH_HEAD_DIM},\"engram_ne1\":{SYNTH_NUM_ROWS},\"engram_pad_token_id\":2,\"engram_pad_mapped_id\":2,\"token_map_size\":{},\"layer_multipliers\":[{}],\"head_offsets\":[{}],\"head_vocab_sizes\":[{}]}}",
        raw_tmap.len(),
        mult_json.join(","),
        offs_json.join(","),
        primes_json.join(","),
    );
    let m_from_i64 =
        EngramGraftMeta::load_from_json_and_token_map_bytes(meta_json.as_bytes(), &tmap_i64_bytes)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "meta from i64", e))?;
    let m_from_i32 =
        EngramGraftMeta::load_from_json_and_token_map_bytes(meta_json.as_bytes(), &tmap_i32_bytes)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "meta from i32", e))?;
    let mut gmeta_map = BTreeMap::new();
    gmeta_map.insert("deepseek41.ple.ngram_size".to_string(), GgufValue::U32(4));
    gmeta_map.insert(
        "deepseek41.ple.heads_per_ngram".to_string(),
        GgufValue::U32(8),
    );
    gmeta_map.insert(
        "deepseek41.embedding_length_per_layer_input".to_string(),
        GgufValue::U32(SYNTH_HEAD_DIM as u32),
    );
    gmeta_map.insert(
        "deepseek41.ple.layer_multipliers".to_string(),
        GgufValue::Array(GgufArray::U64(DS41_BLK1_MULTIPLIERS.to_vec())),
    );
    gmeta_map.insert(
        "deepseek41.ple.head_offsets".to_string(),
        GgufValue::Array(GgufArray::U32(SYNTH_OFFSETS.to_vec())),
    );
    gmeta_map.insert(
        "deepseek41.ple.head_vocab_sizes".to_string(),
        GgufValue::Array(GgufArray::U32(SYNTH_PRIMES.to_vec())),
    );
    gmeta_map.insert(
        "deepseek41.engram.pad_token_id".to_string(),
        GgufValue::U32(2),
    );
    gmeta_map.insert(
        "deepseek41.engram.token_map".to_string(),
        GgufValue::Array(GgufArray::I32(raw_tmap.clone())),
    );
    let m_donor = EngramGraftMeta::from_metadata_map(&gmeta_map)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "meta from_metadata_map", e))?;
    let mut m_bad_donor = m_donor.clone();
    m_bad_donor.token_map[4] = 999;
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        parsed_i64 == raw_tmap
            && parsed_i32 == raw_tmap
            && parsed_auto64 == raw_tmap
            && tmap_errs
            && m_from_i64 == m_from_i32
            && m_from_i64.cross_verify(&m_donor).is_ok()
            && m_from_i64.cross_verify(&m_bad_donor).is_err()
            && m_from_i64.validate_against_table_rows(SYNTH_NUM_ROWS as u64).is_ok()
            && m_from_i64.validate_against_table_rows(100).is_err(),
        "ds41_token_map.bin i64 LE vs i32 LE loader, EngramGraftMeta JSON+GGUF cross_verify, and table bounds checks pass",
        || format!("tmap_errs={tmap_errs}"),
    )?;
    checks += 1;

    let mut rng = SimRng::new(0xA9E0_5A4D_0001);
    let tbl_bytes = build_synth_engram_table_bytes(&mut rng, SYNTH_NUM_ROWS, SYNTH_HEAD_DIM);
    let mut tbl0 = Ds41Q8EngramTable::from_bytes_with_head_dim(
        tbl_bytes.clone(),
        64,
        SYNTH_NUM_ROWS,
        SYNTH_HEAD_DIM,
        0,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "tbl0", e))?;
    let mut tbl64 = Ds41Q8EngramTable::from_bytes_with_head_dim(
        tbl_bytes.clone(),
        64,
        SYNTH_NUM_ROWS,
        SYNTH_HEAD_DIM,
        64,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "tbl64", e))?;
    let rids_a: [u32; DS41_ENGRAM_N_COLS] = core::array::from_fn(|c| SYNTH_OFFSETS[c] + (c as u32) % 7);
    let rids_b: [u32; DS41_ENGRAM_N_COLS] = core::array::from_fn(|c| SYNTH_OFFSETS[c] + ((c as u32) * 3) % 11);
    let mut out0 = vec![0.0f32; SYNTH_ROW_DIM];
    let mut out64_first = vec![0.0f32; SYNTH_ROW_DIM];
    let mut out64_hit = vec![0.0f32; SYNTH_ROW_DIM];
    tbl0.gather_row(&rids_a, &mut out0)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "tbl0 gather", e))?;
    tbl64
        .gather_row(&rids_a, &mut out64_first)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "tbl64 gather 1", e))?;
    tbl64
        .gather_row(&rids_a, &mut out64_hit)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "tbl64 gather 2", e))?;
    let mut b0 = vec![0.0f32; 3 * SYNTH_ROW_DIM];
    let mut b64 = vec![0.0f32; 3 * SYNTH_ROW_DIM];
    let batch_rids = [rids_a, rids_b, rids_a];
    let batch_keep = [1.0f32, 0.0, 1.0];
    tbl0.gather_batch_rows(&batch_rids, &batch_keep, &mut b0)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "tbl0 batch", e))?;
    tbl64
        .gather_batch_rows(&batch_rids, &batch_keep, &mut b64)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "tbl64 batch", e))?;
    let cache_bit_exact = out0
        .iter()
        .zip(out64_first.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits())
        && out0
            .iter()
            .zip(out64_hit.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
        && b0.iter().zip(b64.iter()).all(|(a, b)| a.to_bits() == b.to_bits())
        && b0[SYNTH_ROW_DIM..2 * SYNTH_ROW_DIM]
            .iter()
            .all(|&v| v == 0.0);
    let hits_before_clear = tbl64.cache_hits();
    tbl64.clear_cache();
    let oob_rids = [SYNTH_NUM_ROWS as u32; DS41_ENGRAM_N_COLS];
    let oob_err = tbl64.gather_row(&oob_rids, &mut out64_hit).is_err();
    let bad_tbl_err =
        Ds41Q8EngramTable::from_bytes_with_head_dim(tbl_bytes, 64, SYNTH_NUM_ROWS, SYNTH_HEAD_DIM, 3)
            .is_err();
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        cache_bit_exact
            && hits_before_clear >= DS41_ENGRAM_N_COLS as u64
            && tbl64.cache_misses() > 0
            && tbl64.data_offset() == 64
            && tbl64.num_rows() == SYNTH_NUM_ROWS
            && tbl64.head_dim() == SYNTH_HEAD_DIM
            && tbl64.row_dim() == SYNTH_ROW_DIM
            && tbl64.row_bytes() == DS41_ENGRAM_Q8_0_BLOCK_BYTES
            && tbl64.cache_slots() == 64
            && oob_err
            && bad_tbl_err,
        "Ds41Q8EngramTable Hot-Row cache (0 vs 64) is bit-exact across gather_row & gather_batch_rows, zeros keep=0, and rejects OOB/non-pow2",
        || format!("exact={cache_bit_exact} hits={hits_before_clear} oob={oob_err} bad={bad_tbl_err}"),
    )?;
    checks += 1;

    let d_p = 16usize;
    let rd_p = 64usize;
    let (kv_id_f16, g_id_f32, _, _) = build_synth_adapter_slices(&mut rng, d_p, rd_p, 3, true);
    let ad_pruned = NemoSandAdapterWeights::from_raw_slices(
        &kv_id_f16,
        &g_id_f32,
        d_p,
        rd_p,
        3,
        &[0.0, 0.0, 1.0],
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "ad_pruned", e))?;
    let full_q8 = quantize_f16_rows_to_q8_0(&kv_id_f16, 4 * d_p, rd_p)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "full_q8", e))?;
    let erow_p: Vec<f32> = (0..rd_p).map(|_| rng.signed_f32(0.7)).collect();
    let x_init_p: Vec<f32> = (0..3 * d_p).map(|_| rng.signed_f32(1.0)).collect();
    let mut full_kv_out = vec![0.0f32; 4 * d_p];
    matvec_q8_0_rows_f32(&full_q8, 4 * d_p, rd_p, &erow_p, &mut full_kv_out)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "full_kv_out", e))?;
    let mut pruned_kv_out = vec![0.0f32; 2 * d_p];
    ad_pruned
        .matvec_kv_q8_0_f32(&erow_p, &mut pruned_kv_out)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "pruned_kv_out", e))?;
    let pruned_kv_bit_exact = pruned_kv_out[..d_p]
        .iter()
        .zip(full_kv_out[2 * d_p..3 * d_p].iter())
        .all(|(a, b)| a.to_bits() == b.to_bits())
        && pruned_kv_out[d_p..2 * d_p]
            .iter()
            .zip(full_kv_out[3 * d_p..4 * d_p].iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());
    let mut prune_exact_all_masks = pruned_kv_bit_exact;
    for smask in [&[0.0f32, 0.0, 1.0], &[1.0, 0.0, 0.0], &[0.5, 0.25, 1.0]] {
        let mut s_pruned = x_init_p.clone();
        ad_pruned
            .eval_layer1_cpu_f32(&mut s_pruned, &erow_p, smask, 1.0, 0.80, 1e-5, 0.05, 0.0)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "eval pruned", e))?;
        let mut s_full = x_init_p.clone();
        apply_engram_gate_inject_f32(
            &mut s_full,
            &full_kv_out,
            &ad_pruned.w_gate_f32,
            smask,
            1.0,
            0.80,
            d_p,
            3,
            false,
            1e-5,
            0.05,
            0.0,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "eval full", e))?;
        let step_eq = if cfg!(miri) {
            s_pruned
                .iter()
                .zip(s_full.iter())
                .all(|(&a, &b)| a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-5)
        } else {
            s_pruned
                .iter()
                .zip(s_full.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        };
        if !step_eq {
            prune_exact_all_masks = false;
        }
    }

    let (kv_dist_f16, g_dist_f32, _, _) = build_synth_adapter_slices(&mut rng, d_p, rd_p, 3, false);
    let ad_only2 = NemoSandAdapterWeights::from_raw_slices(
        &kv_dist_f16,
        &g_dist_f32,
        d_p,
        rd_p,
        3,
        &[0.0, 0.0, 1.0],
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "ad_only2", e))?;
    let ad_multi = NemoSandAdapterWeights::from_raw_slices(
        &kv_dist_f16,
        &g_dist_f32,
        d_p,
        rd_p,
        3,
        &[1.0, 0.0, 1.0],
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "ad_multi", e))?;
    let mut only2_kv_out = vec![0.0f32; 2 * d_p];
    ad_only2
        .matvec_kv_q8_0_f32(&erow_p, &mut only2_kv_out)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "only2_kv_out", e))?;
    let mut multi_kv_out = vec![0.0f32; 4 * d_p];
    ad_multi
        .matvec_kv_q8_0_f32(&erow_p, &mut multi_kv_out)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "multi_kv_out", e))?;
    let only2_kv_bit_exact = only2_kv_out[..d_p]
        .iter()
        .zip(multi_kv_out[2 * d_p..3 * d_p].iter())
        .all(|(a, b)| a.to_bits() == b.to_bits())
        && only2_kv_out[d_p..2 * d_p]
            .iter()
            .zip(multi_kv_out[3 * d_p..4 * d_p].iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());
    let mut s_only2 = x_init_p.clone();
    ad_only2
        .eval_layer1_cpu_f32(&mut s_only2, &erow_p, &[0.0, 0.0, 1.0], 1.0, 0.80, 1e-5, 0.05, 0.0)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "eval only2", e))?;
    let mut s_multi_on_2 = x_init_p.clone();
    ad_multi
        .eval_layer1_cpu_f32(
            &mut s_multi_on_2,
            &erow_p,
            &[0.0, 0.0, 1.0],
            1.0,
            0.80,
            1e-5,
            0.05,
            0.0,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "eval multi on 2", e))?;
    let only2_exact = only2_kv_bit_exact
        && s_only2[..2 * d_p]
            .iter()
            .zip(s_multi_on_2[..2 * d_p].iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
        && if cfg!(miri) {
            s_only2[2 * d_p..]
                .iter()
                .zip(s_multi_on_2[2 * d_p..].iter())
                .all(|(&a, &b)| a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-5)
        } else {
            s_only2[2 * d_p..]
                .iter()
                .zip(s_multi_on_2[2 * d_p..].iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        };
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        ad_pruned.shared_key
            && ad_pruned.only_stream.is_none()
            && ad_pruned.kv_rows == 2 * d_p
            && ad_pruned.adapter_hash_u64 != 0
            && prune_exact_all_masks
            && ad_only2.shared_key
            && ad_only2.only_stream == Some(2)
            && ad_only2.kv_rows == 2 * d_p
            && ad_only2.validate_smask(&[0.0, 0.0, 1.0]).is_ok()
            && ad_only2.validate_smask(&[1.0, 0.0, 1.0]).is_err()
            && !ad_multi.shared_key
            && ad_multi.kv_rows == 4 * d_p
            && only2_exact,
        "NemoSandAdapterWeights 2x dead-stream W_kv pruning is bit-exact across identical-key, single-stream, and multi-stream adapters",
        || format!("prune_all={prune_exact_all_masks} only2={only2_exact}"),
    )?;
    checks += 1;

    let cfg_parsed = NemoChonkRuntimeConfig::parse_from(|k| match k {
        "TI_NEMOCHONK_ENGRAM_GRAFT_DIR" => Some("/optane/graft".to_string()),
        "TI_NEMOCHONK_ENGRAM_FILE" => Some("/optane-pool/engram.gguf".to_string()),
        "TI_NEMOCHONK_ENGRAM_DONOR_GGUF" => Some("/optane-pool/donor.gguf".to_string()),
        "TI_NEMOCHONK_ENGRAM_ALPHA" => Some("0.75".to_string()),
        "TI_NEMOCHONK_ENGRAM_TAU" => Some("0.08".to_string()),
        "TI_NEMOCHONK_ENGRAM_SMOOTH_TEMP" => Some("0.01".to_string()),
        "TI_NEMOCHONK_ENGRAM_SHUFFLED" => Some("1".to_string()),
        "TI_NEMOCHONK_ENGRAM_SHUFFLE_SEED" => Some("99".to_string()),
        "TI_NEMOCHONK_ENGRAM_SMASK" => Some("0, 0, 1.0".to_string()),
        "TI_NEMOCHONK_ENGRAM_WINDOW" => Some("12".to_string()),
        "TI_NEMOCHONK_ENGRAM_THINK_BRIDGE" => Some("2".to_string()),
        "TI_NEMOCHONK_ENGRAM_CACHE_SLOTS" => Some("2048".to_string()),
        "TI_NEMOCHONK_ENGRAM_DEFAULT_ON" => Some("true".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "engram cfg parse", e))?;
    let cfg_partial_err = NemoChonkRuntimeConfig::parse_from(|k| match k {
        "TI_NEMOCHONK_ENGRAM_GRAFT_DIR" => Some("/optane/graft".to_string()),
        _ => None,
    })
    .is_err();
    let cfg_bad_cache_err = NemoChonkRuntimeConfig::parse_from(|k| match k {
        "TI_NEMOCHONK_ENGRAM_CACHE_SLOTS" => Some("100".to_string()),
        _ => None,
    })
    .is_err();
    let cfg_bad_smask = NemoChonkEngramConfig::parse_stream_mask("0,1").is_err()
        && NemoChonkEngramConfig::parse_stream_mask("0,nan,1").is_err();
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        cfg_parsed.engram.is_configured()
            && (cfg_parsed.engram.alpha - 0.75).abs() < 1e-6
            && (cfg_parsed.engram.tau - 0.08).abs() < 1e-6
            && (cfg_parsed.engram.smooth_temp - 0.01).abs() < 1e-6
            && cfg_parsed.engram.shuffled_control
            && cfg_parsed.engram.shuffle_seed == 99
            && cfg_parsed.engram.stream_mask == [0.0, 0.0, 1.0]
            && cfg_parsed.engram.window == 12
            && cfg_parsed.engram.think_bridge_mode == 2
            && cfg_parsed.engram.cache_slots == 2048
            && cfg_parsed.engram.default_on
            && cfg_partial_err
            && cfg_bad_cache_err
            && cfg_bad_smask,
        "NemoChonkEngramConfig parses all TI_NEMOCHONK_ENGRAM_* env vars and rejects partial paths / bad cache_slots / bad stream_mask",
        || format!("partial={cfg_partial_err} cache={cfg_bad_cache_err} smask={cfg_bad_smask}"),
    )?;
    checks += 1;

    let mut q_in = [0.0f32; 32];
    for (i, v) in q_in.iter_mut().enumerate() {
        *v = ((i as f32) - 15.5) * 0.17;
    }
    let q_raw = oracle_quantize_q8_0_vec(&q_in);
    let mut dq_sc = [0.0f32; 32];
    let mut dq_simd = [0.0f32; 32];
    dequant_q8_0_row_scalar(&q_raw, &mut dq_sc);
    dequant_q8_0_row(&q_raw, &mut dq_simd)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "dequant_q8_0_row", e))?;
    let dq_ref = oracle_dequant_q8_0_row_f64(&q_raw, 32);
    let dq_exact = dq_sc
        .iter()
        .zip(dq_simd.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits())
        && dq_simd
            .iter()
            .zip(dq_ref.iter())
            .all(|(&a, &b)| ((a as f64) - b).abs() <= 1e-6);
    let f16_rt_ok = [0.0f32, -0.0, 1.0, -2.5, 0.0005, 65504.0]
        .iter()
        .all(|&v| {
            let h = f32_to_f16(v);
            let a = f16_to_f32(h) as f64;
            let b = oracle_f16_to_f64(h);
            (a - b).abs() <= 1e-6
        });
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        dq_exact && f16_rt_ok,
        "dequant_q8_0_row (AVX-512BW / scalar) and f16_to_f32 match pure-f64 oracle bit-exact",
        || format!("dq_exact={dq_exact} f16_rt={f16_rt_ok}"),
    )?;
    checks += 1;

    Ok(BmcStats {
        states_explored: 16,
        transitions_checked: transitions,
        checks_passed: checks,
    })
}

fn run_seed(seed: u64, run_heavy_model: bool) -> Result<(u64, u64), SimFailure> {
    let scenario = "nemosand_f64_oracle_and_real_room_dst";
    let mut rng = SimRng::new(seed ^ 0xA94E_05A4_D123);
    let mut checks = 0u64;
    let mut trace = 0xcbf2_9ce4_8422_2325u64;

    let meta = build_synth_meta(280)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "build_synth_meta", e))?;
    let ds_len = 1 + rng.next_usize(10);
    let mut ds_ids = Vec::with_capacity(ds_len);
    for i in 0..ds_len {
        if i + 1 < ds_len && rng.chance(1, 5) {
            ds_ids.push(0);
        } else {
            ds_ids.push(4 + rng.next_usize(240) as i32);
        }
    }
    for &shuffled in &[false, true] {
        let shuf_seed = seed.wrapping_add(42);
        let mut prod_rows = [0u32; DS41_ENGRAM_N_COLS];
        let prod_alive =
            compute_ds41_engram_row_ids(&meta, &ds_ids, shuffled, shuf_seed, 0, &mut prod_rows);
        let ref_opt = oracle_hash_24(
            &meta.slot0_multipliers,
            &meta.slot0_head_offsets,
            &meta.slot0_head_primes,
            &meta.token_map,
            meta.pad_mapped,
            &ds_ids,
            shuffled,
            shuf_seed,
            0,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            2 + u64::from(shuffled),
            prod_alive && ref_opt == Some(prod_rows),
            "compute_ds41_engram_row_ids matches independent pure-f64/u64 oracle 24/24 bit-exact",
            || format!("shuffled={shuffled} alive={prod_alive} prod={prod_rows:?} ref={ref_opt:?}"),
        )?;
        fold_hash(&mut trace, prod_rows[0] as u64 ^ ((prod_rows[23] as u64) << 32));
        checks += 1;
    }

    let mut dead_ids = ds_ids.clone();
    dead_ids.push(0);
    let mut dead_rows = [99u32; DS41_ENGRAM_N_COLS];
    let dead_alive = compute_ds41_engram_row_ids(&meta, &dead_ids, false, 42, 0, &mut dead_rows);
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        !dead_alive && dead_rows == [0u32; DS41_ENGRAM_N_COLS],
        "compute_ds41_engram_row_ids marks unmapped current token DEAD without injecting phantom PAD 4-gram",
        || format!("dead_alive={dead_alive}"),
    )?;
    checks += 1;

    let d = 64usize;
    let tbl_bytes = build_synth_engram_table_bytes(&mut rng, SYNTH_NUM_ROWS, SYNTH_HEAD_DIM);
    let mut tbl0 = Ds41Q8EngramTable::from_bytes_with_head_dim(
        tbl_bytes.clone(),
        64,
        SYNTH_NUM_ROWS,
        SYNTH_HEAD_DIM,
        0,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "tbl0", e))?;
    let mut tbl64 = Ds41Q8EngramTable::from_bytes_with_head_dim(
        tbl_bytes.clone(),
        64,
        SYNTH_NUM_ROWS,
        SYNTH_HEAD_DIM,
        64,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "tbl64", e))?;

    let mut row_ids = [0u32; DS41_ENGRAM_N_COLS];
    let _ = compute_ds41_engram_row_ids(&meta, &ds_ids, false, 42, 0, &mut row_ids);
    let mut erow0 = vec![0.0f32; SYNTH_ROW_DIM];
    let mut erow64 = vec![0.0f32; SYNTH_ROW_DIM];
    tbl0.gather_row(&row_ids, &mut erow0)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "tbl0 gather", e))?;
    tbl64
        .gather_row(&row_ids, &mut erow64)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "tbl64 gather 1", e))?;
    tbl64
        .gather_row(&row_ids, &mut erow64)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "tbl64 gather 2", e))?;

    let mut erow_ref_f64 = Vec::with_capacity(SYNTH_ROW_DIM);
    for &rid in &row_ids {
        let off = 64 + (rid as usize) * DS41_ENGRAM_Q8_0_BLOCK_BYTES;
        let dec = oracle_dequant_q8_0_row_f64(
            &tbl_bytes[off..off + DS41_ENGRAM_Q8_0_BLOCK_BYTES],
            SYNTH_HEAD_DIM,
        );
        erow_ref_f64.extend_from_slice(&dec);
    }
    let erow0_f64: Vec<f64> = erow0.iter().map(|&v| v as f64).collect();
    let tbl_rel = rel_l2_f64(&erow0_f64, &erow_ref_f64);
    let tbl_cache_eq = erow0
        .iter()
        .zip(erow64.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits());
    check_invariant(
        SUITE,
        scenario,
        seed,
        7,
        tbl_cache_eq && tbl_rel <= 1e-6,
        "Ds41Q8EngramTable gather matches pure-f64 Q8_0 dequant <= 1e-6 and cache_slots=0 vs 64 is bit-exact",
        || format!("cache_eq={tbl_cache_eq} rel={tbl_rel:.3e}"),
    )?;
    fold_hash(&mut trace, erow0[0].to_bits() as u64);
    checks += 1;

    let identical_keys = (seed & 1) == 0;
    let (kv_f16, gate_f32, kv_f64_full, gate_f64) =
        build_synth_adapter_slices(&mut rng, d, SYNTH_ROW_DIM, 3, identical_keys);
    let smask_f32 = [0.0f32, 0.0, 1.0];
    let smask_f64 = [0.0f64, 0.0, 1.0];
    let adapter = NemoSandAdapterWeights::from_raw_slices(
        &kv_f16,
        &gate_f32,
        d,
        SYNTH_ROW_DIM,
        3,
        &smask_f32,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "adapter", e))?;

    let mut w_kv_q8_f64 = Vec::with_capacity(adapter.kv_rows * SYNTH_ROW_DIM);
    let nb_row = SYNTH_ROW_DIM / DS41_ENGRAM_Q8_0_BLOCK_SIZE;
    let rb_row = nb_row * DS41_ENGRAM_Q8_0_BLOCK_BYTES;
    for r in 0..adapter.kv_rows {
        let dec = oracle_dequant_q8_0_row_f64(
            &adapter.w_kv_q8_0[r * rb_row..(r + 1) * rb_row],
            SYNTH_ROW_DIM,
        );
        w_kv_q8_f64.extend_from_slice(&dec);
    }

    let x_init_f32: Vec<f32> = (0..3 * d).map(|_| rng.signed_f32(1.2)).collect();
    let x_init_f64: Vec<f64> = x_init_f32.iter().map(|&v| v as f64).collect();
    for (ti, &smooth_temp) in [0.0f32, 0.01].iter().enumerate() {
        let mut s_q8 = x_init_f32.clone();
        adapter
            .eval_layer1_cpu_f32(
                &mut s_q8,
                &erow0,
                &smask_f32,
                1.0,
                0.80,
                1e-5,
                0.05,
                smooth_temp,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10 + ti as u64, "eval q8", e))?;
        let mut s_ref_q8 = x_init_f64.clone();
        let kv_q8_ref = oracle_matvec_plain_f64(&w_kv_q8_f64, adapter.kv_rows, SYNTH_ROW_DIM, &erow_ref_f64);
        oracle_engram_gate_inject_f64(
            &mut s_ref_q8,
            &kv_q8_ref,
            &gate_f64,
            &smask_f64,
            1.0,
            0.80,
            d,
            3,
            adapter.shared_key,
            1e-5,
            0.05,
            smooth_temp as f64,
        );
        let s_q8_f64: Vec<f64> = s_q8.iter().map(|&v| v as f64).collect();
        let rel_q8 = rel_l2_f64(&s_q8_f64, &s_ref_q8);

        let mut kv_f16_prod = vec![0.0f32; 4 * d];
        matvec_f16_rows_f32(&kv_f16, 4 * d, SYNTH_ROW_DIM, &erow0, &mut kv_f16_prod)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12 + ti as u64, "matvec_f16", e))?;
        let mut s_f16 = x_init_f32.clone();
        apply_engram_gate_inject_f32(
            &mut s_f16,
            &kv_f16_prod,
            &adapter.w_gate_f32,
            &smask_f32,
            1.0,
            0.80,
            d,
            3,
            false,
            1e-5,
            0.05,
            smooth_temp,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12 + ti as u64, "apply f16", e))?;
        let mut s_ref_f16 = x_init_f64.clone();
        let kv_f16_ref = oracle_matvec_plain_f64(&kv_f64_full, 4 * d, SYNTH_ROW_DIM, &erow_ref_f64);
        oracle_engram_gate_inject_f64(
            &mut s_ref_f16,
            &kv_f16_ref,
            &gate_f64,
            &smask_f64,
            1.0,
            0.80,
            d,
            3,
            false,
            1e-5,
            0.05,
            smooth_temp as f64,
        );
        let s_f16_f64: Vec<f64> = s_f16.iter().map(|&v| v as f64).collect();
        let rel_f16 = rel_l2_f64(&s_f16_f64, &s_ref_f16);
        let rel_q8_vs_f16 = rel_l2_f64(&s_q8_f64, &s_ref_f16);

        let mut s_alpha0 = x_init_f32.clone();
        adapter
            .eval_layer1_cpu_f32(
                &mut s_alpha0,
                &erow0,
                &smask_f32,
                1.0,
                0.0,
                1e-5,
                0.05,
                smooth_temp,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 14 + ti as u64, "alpha 0", e))?;
        let mut s_keep0 = x_init_f32.clone();
        adapter
            .eval_layer1_cpu_f32(
                &mut s_keep0,
                &erow0,
                &smask_f32,
                0.0,
                0.80,
                1e-5,
                0.05,
                smooth_temp,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 14 + ti as u64, "keep 0", e))?;

        let s01_zero_q8 = s_q8[..2 * d]
            .iter()
            .zip(x_init_f32[..2 * d].iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());
        let alpha0_exact = s_alpha0
            .iter()
            .zip(x_init_f32.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());
        let keep0_exact = s_keep0
            .iter()
            .zip(x_init_f32.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());

        check_invariant(
            SUITE,
            scenario,
            seed,
            15 + ti as u64,
            rel_q8 <= 1e-4
                && rel_f16 <= 1e-5
                && rel_q8_vs_f16 <= 2e-2
                && s01_zero_q8
                && alpha0_exact
                && keep0_exact,
            "Layer-1 NemoSand matches pure-f64 oracle (Q8_0 <= 1e-4, F16 <= 1e-5), leaves Streams 0 & 1 bit-exact untouched, and skips at alpha=0/keep=0",
            || {
                format!(
                    "st={smooth_temp} rel_q8={rel_q8:.3e} rel_f16={rel_f16:.3e} q8_vs_f16={rel_q8_vs_f16:.3e} s01={s01_zero_q8} a0={alpha0_exact} k0={keep0_exact}"
                )
            },
        )?;
        fold_hash(&mut trace, s_q8[2 * d].to_bits() as u64);
        checks += 1;
    }

    #[cfg(not(miri))]
    if run_heavy_model {
        let mut donor_tok = build_synth_donor_tokenizer()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 26, "donor_tok", e))?;
        let bridge = CausalSuffixBridge::new(8, 0)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 26, "bridge", e))?;
        let piece_for = |tid: i32, buf: &mut Vec<u8>| {
            let table: [&[u8]; 8] = [
                b"abc",
                b" the",
                b"xyz",
                b"123",
                b"foo-",
                b"bar",
                b" qux",
                b"!",
            ];
            let idx = (tid.unsigned_abs() as usize) % table.len();
            buf.extend_from_slice(table[idx]);
        };

        let seq_tekken: [i32; 6] = [1001, 1002, 42, 1003, 1004, 1005];
        let mut sb = Vec::new();
        let mut sids = Vec::new();
        let mut rids = [0u32; DS41_ENGRAM_N_COLS];
        let mut erow = vec![0.0f32; SYNTH_ROW_DIM];
        let mut pre_steps: Vec<(bool, f32, Vec<f32>, Vec<f64>)> =
            Vec::with_capacity(seq_tekken.len());
        for pos in 0..seq_tekken.len() {
            let alive = bridge.bridge_to_rows(
                &seq_tekken,
                pos,
                |_| false,
                piece_for,
                &mut donor_tok,
                &meta,
                false,
                42,
                0,
                &mut sb,
                &mut sids,
                &mut rids,
            );
            let keep = if alive {
                tbl64
                    .gather_row(&rids, &mut erow)
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 26, "gather pre", e))?;
                1.0f32
            } else {
                erow.fill(0.0);
                0.0f32
            };
            let erow_f64: Vec<f64> = erow.iter().map(|&v| v as f64).collect();
            pre_steps.push((alive, keep, erow.clone(), erow_f64));
        }

        let tmp = TempFileGuard::new("nemosand_mini_nano", seed, "gguf");
        let mut chosen_model = None;
        for attempt in 0..16u64 {
            let sub_seed = seed.wrapping_add(attempt.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let gguf_bytes = build_synth_nemochonk_gguf_bytes(sub_seed, SynthNemoChonkVariant::MiniNano);
            std::fs::write(tmp.path(), &gguf_bytes).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 20, "write mini nano", e.to_string())
            })?;
            let gm = GgufModel::open(tmp.path()).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 21, "open mini nano", e.to_string())
            })?;
            let nc_cfg = NemoChonkConfig::from_gguf(&gm).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 22, "nc_cfg", e.to_string())
            })?;
            let nc_tmap = NemoChonkTensorMap::from_gguf(&gm, &nc_cfg).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 23, "nc_tmap", e.to_string())
            })?;
            let oracle_model = OracleNemoChonkModelF64::from_gguf(&gm, &nc_cfg).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 25, "oracle_model", e)
            })?;
            let mut probe_st = oracle_model.new_state();
            let mut well_cond = true;
            for (pos, &tk) in seq_tekken.iter().enumerate() {
                let (_, keep, _, ref erow_f64) = pre_steps[pos];
                let o = oracle_forward_nano_with_nemosand_f64(
                    &oracle_model,
                    &mut probe_st,
                    (tk.unsigned_abs() as usize) % nc_cfg.vocab_size,
                    Some(erow_f64),
                    &w_kv_q8_f64,
                    adapter.kv_rows,
                    SYNTH_ROW_DIM,
                    adapter.shared_key,
                    &gate_f64,
                    &smask_f64,
                    keep as f64,
                    0.80,
                    0.05,
                    0.0,
                );
                if o.min_idx_margin <= 2e-3
                    || o.layer_routes.iter().any(|(_, dec)| dec.boundary_margin <= 2e-3)
                {
                    well_cond = false;
                    break;
                }
            }
            if well_cond || attempt == 15 {
                let cpu_model = NemoChonkCpuModel::from_gguf(&gm, &nc_cfg, &nc_tmap).map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, 24, "cpu_model", e)
                })?;
                chosen_model = Some((nc_cfg, cpu_model, oracle_model));
                break;
            }
        }
        let (nc_cfg, cpu_model, oracle_model) = chosen_model.ok_or_else(|| {
            SimFailure::new(SUITE, scenario, seed, 25, "mini nano select", "missing")
        })?;

        let mut st_prod = NemoChonkState::new(&nc_cfg, 32)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 27, "st_prod", e))?;
        let mut st_base = NemoChonkState::new(&nc_cfg, 32)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 27, "st_base", e))?;
        let mut st_a0 = NemoChonkState::new(&nc_cfg, 32)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 27, "st_a0", e))?;
        let mut st_ref = oracle_model.new_state();
        let mut trajectory_well_cond = true;
        let mut verified_steps = 0usize;
        let mut pos0_diag = String::new();

        for pos in 0..seq_tekken.len() {
            let tok_model = (seq_tekken[pos].unsigned_abs() as usize) % nc_cfg.vocab_size;
            let (alive, keep, ref erow, ref erow_f64) = pre_steps[pos];

            let out_prod = forward_token_cpu_with_adapters(
                &cpu_model,
                &mut st_prod,
                tok_model as u32,
                CpuMoePrecision::ExactF32,
                None,
                CpuForwardAdapters {
                    lora_scale: 0.0,
                    engram: Some(CpuEngramStepInput {
                        adapter: &adapter,
                        engram_row: erow,
                        stream_mask: &smask_f32,
                        keep,
                        alpha: 0.80,
                        tau: 0.05,
                        smooth_temp: 0.0,
                    }),
                    router_steer: None,
                    router_steer_strength: 0.0,
                },
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 30 + pos as u64, "fwd prod", e))?;

            let out_base = forward_token_cpu(&cpu_model, &mut st_base, tok_model as u32)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 30 + pos as u64, "fwd base", e))?;
            let out_a0 = forward_token_cpu_with_adapters(
                &cpu_model,
                &mut st_a0,
                tok_model as u32,
                CpuMoePrecision::ExactF32,
                None,
                CpuForwardAdapters {
                    lora_scale: 0.0,
                    engram: Some(CpuEngramStepInput {
                        adapter: &adapter,
                        engram_row: erow,
                        stream_mask: &smask_f32,
                        keep,
                        alpha: 0.0,
                        tau: 0.05,
                        smooth_temp: 0.0,
                    }),
                    router_steer: None,
                    router_steer_strength: 0.0,
                },
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 30 + pos as u64, "fwd a0", e))?;

            let out_ref = oracle_forward_nano_with_nemosand_f64(
                &oracle_model,
                &mut st_ref,
                tok_model,
                Some(erow_f64),
                &w_kv_q8_f64,
                adapter.kv_rows,
                SYNTH_ROW_DIM,
                adapter.shared_key,
                &gate_f64,
                &smask_f64,
                keep as f64,
                0.80,
                0.05,
                0.0,
            );

            let prod_logits_f64: Vec<f64> = out_prod.logits.iter().map(|&v| v as f64).collect();
            let prod_h_f64: Vec<f64> = out_prod.h_final.iter().map(|&v| v as f64).collect();
            let l_rel = rel_l2_f64(&prod_logits_f64, &out_ref.logits);
            let h_rel = rel_l2_f64(&prod_h_f64, &out_ref.h_final);
            let a0_exact = out_a0
                .logits
                .iter()
                .zip(out_base.logits.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
                && out_a0
                    .h_final
                    .iter()
                    .zip(out_base.h_final.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits());
            let min_rm = out_ref
                .layer_routes
                .iter()
                .map(|(_, dec)| dec.boundary_margin)
                .fold(f64::INFINITY, f64::min);
            let step_well_cond = out_ref.min_idx_margin > 2e-3 && min_rm > 2e-3;
            let routes_match = out_prod.moe_traces.len() == out_ref.layer_routes.len()
                && out_prod
                    .moe_traces
                    .iter()
                    .zip(out_ref.layer_routes.iter())
                    .all(|(p, (ril, rdec))| {
                        p.layer == *ril
                            && p.topk.len() == rdec.indices.len()
                            && p.topk
                                .iter()
                                .zip(rdec.indices.iter())
                                .all(|(&(pe, _), &re)| pe == re)
                    });
            if pos == 0 {
                pos0_diag = format!(
                    "idx_m={:.3e} rm={:.3e} routes={routes_match} l_rel={l_rel:.3e} h_rel={h_rel:.3e}",
                    out_ref.min_idx_margin, min_rm
                );
            }
            trajectory_well_cond &= step_well_cond && routes_match;
            if trajectory_well_cond {
                verified_steps += 1;
            }
            let rel_ok = !trajectory_well_cond || (l_rel <= 1e-4 && h_rel <= 1e-4);
            let top1_ok = !trajectory_well_cond
                || out_ref.top1_margin <= 1e-2
                || argmax_f32(&out_prod.logits) == out_ref.greedy_tok;
            let ctrl_dead_ok = pos != 2 || !alive;
            check_invariant(
                SUITE,
                scenario,
                seed,
                30 + pos as u64,
                rel_ok && a0_exact && top1_ok && ctrl_dead_ok && out_prod.logits.iter().all(|v| v.is_finite()),
                "Full 4-layer MiniNano Layer-1 NemoSand forward matches independent pure-f64 oracle <= 1e-4 and is bit-exact no-op at alpha=0.0",
                || {
                    format!(
                        "pos={pos} l_rel={l_rel:.3e} h_rel={h_rel:.3e} wc={trajectory_well_cond} routes={routes_match} a0={a0_exact} top1={top1_ok} alive={alive}"
                    )
                },
            )?;
            checks += 1;
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            39,
            verified_steps >= 1,
            "MiniNano Layer-1 NemoSand differential check verified at least one well-conditioned trajectory step <= 1e-4",
            || format!("verified_steps={verified_steps} pos0=({pos0_diag})"),
        )?;
        checks += 1;

        let prompt10: [i32; 10] = [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010];
        let mut run_chunked = |splits: &[usize]| -> Result<Vec<f32>, SimFailure> {
            let mut st = NemoChonkState::new(&nc_cfg, 32)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 50, "chunk st", e))?;
            let mut last_logits = Vec::new();
            let mut cursor = 0usize;
            for &end in splits {
                let prefix = &prompt10[..cursor];
                let tail = &prompt10[cursor..end];
                for r in 0..tail.len() {
                    let alive = bridge.bridge_split_to_rows(
                        prefix,
                        tail,
                        r,
                        |_| false,
                        piece_for,
                        &mut donor_tok,
                        &meta,
                        false,
                        42,
                        0,
                        &mut sb,
                        &mut sids,
                        &mut rids,
                    );
                    let keep = if alive {
                        tbl64.gather_row(&rids, &mut erow).map_err(|e| {
                            SimFailure::new(SUITE, scenario, seed, 51, "chunk gather", e)
                        })?;
                        1.0f32
                    } else {
                        erow.fill(0.0);
                        0.0f32
                    };
                    let tok_m = (tail[r].unsigned_abs() as usize) % nc_cfg.vocab_size;
                    let out = forward_token_cpu_with_adapters(
                        &cpu_model,
                        &mut st,
                        tok_m as u32,
                        CpuMoePrecision::ExactF32,
                        None,
                        CpuForwardAdapters {
                            lora_scale: 0.0,
                            engram: Some(CpuEngramStepInput {
                                adapter: &adapter,
                                engram_row: &erow,
                                stream_mask: &smask_f32,
                                keep,
                                alpha: 0.80,
                                tau: 0.05,
                                smooth_temp: 0.0,
                            }),
                            router_steer: None,
                            router_steer_strength: 0.0,
                        },
                    )
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 52, "chunk fwd", e))?;
                    last_logits = out.logits;
                }
                cursor = end;
            }
            Ok(last_logits)
        };
        let lg_1chunk = run_chunked(&[10])?;
        let lg_2chunk = run_chunked(&[4, 10])?;
        let lg_tok_by_tok = run_chunked(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10])?;
        let chunk_exact = lg_1chunk
            .iter()
            .zip(lg_2chunk.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
            && lg_1chunk
                .iter()
                .zip(lg_tok_by_tok.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits());
        check_invariant(
            SUITE,
            scenario,
            seed,
            55,
            chunk_exact,
            "Real-Room chunked prefill DST (1-chunk vs 2-chunk vs token-by-token) produces 0.0 drift with NemoSand",
            || format!("chunk_exact={chunk_exact}"),
        )?;
        checks += 1;

        let eh = adapter.adapter_hash_u64;
        let k_eng_true = composite_adapter_cache_key_with_engram(
            0,
            0.0,
            0,
            0.0,
            OrthoProjMode::HalfSpace,
            eh,
            0.80,
            0.05,
            false,
        );
        let k_eng_shuf = composite_adapter_cache_key_with_engram(
            0,
            0.0,
            0,
            0.0,
            OrthoProjMode::HalfSpace,
            eh,
            0.80,
            0.05,
            true,
        );
        let k_lora_eng = composite_adapter_cache_key_with_engram(
            0xABCD_1234,
            1.0,
            0,
            0.0,
            OrthoProjMode::HalfSpace,
            eh,
            0.80,
            0.05,
            false,
        );
        let mut pool = PagedKvPool::new(vec![true, false], 64, KvDtype::Q8, 16, 4);
        let full_prompt: Vec<i32> = (0..(KV_BLOCK_SIZE + 4)).map(|i| 1000 + (i as i32)).collect();
        let prefix_blk = &full_prompt[..KV_BLOCK_SIZE];
        let suffix_blk = &full_prompt[KV_BLOCK_SIZE..];
        let (mut sq0, _) = pool
            .allocate_seq_for_adapter(prefix_blk, k_eng_true)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 60, "radix alloc 0", e))?;
        pool.reserve_positions(&mut sq0, KV_BLOCK_SIZE)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 60, "radix reserve", e))?;
        pool.commit_prefix(&sq0, prefix_blk, &[(0usize, Arc::new(vec![1u8; 8]))]);
        pool.free_seq(sq0);

        let (sq_hit, _) = pool
            .allocate_seq_for_adapter(&full_prompt, k_eng_true)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 61, "radix hit", e))?;
        let hit_toks = sq_hit.cached_tokens;
        pool.free_seq(sq_hit);
        let (sq_base, _) = pool
            .allocate_seq_for_adapter(&full_prompt, 0)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 62, "radix miss base", e))?;
        let base_cached = sq_base.cached_tokens;
        pool.free_seq(sq_base);
        let (sq_shuf, _) = pool
            .allocate_seq_for_adapter(&full_prompt, k_eng_shuf)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 63, "radix miss shuf", e))?;
        let shuf_cached = sq_shuf.cached_tokens;
        pool.free_seq(sq_shuf);
        let (sq_lora, _) = pool
            .allocate_seq_for_adapter(&full_prompt, k_lora_eng)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 64, "radix miss lora", e))?;
        let lora_cached = sq_lora.cached_tokens;
        pool.free_seq(sq_lora);

        let mut st_uncached = NemoChonkState::new(&nc_cfg, 64)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 65, "st_uncached", e))?;
        let mut st_cached = NemoChonkState::new(&nc_cfg, 64)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 65, "st_cached", e))?;
        let mut lg_uncached = Vec::new();
        for pos in 0..full_prompt.len() {
            let alive = bridge.bridge_to_rows(
                &full_prompt,
                pos,
                |_| false,
                piece_for,
                &mut donor_tok,
                &meta,
                false,
                42,
                0,
                &mut sb,
                &mut sids,
                &mut rids,
            );
            let keep = if alive {
                tbl64.gather_row(&rids, &mut erow).map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, 66, "radix gather unc", e)
                })?;
                1.0f32
            } else {
                erow.fill(0.0);
                0.0f32
            };
            let tok_m = (full_prompt[pos].unsigned_abs() as usize) % nc_cfg.vocab_size;
            let out = forward_token_cpu_with_adapters(
                &cpu_model,
                &mut st_uncached,
                tok_m as u32,
                CpuMoePrecision::ExactF32,
                None,
                CpuForwardAdapters {
                    lora_scale: 0.0,
                    engram: Some(CpuEngramStepInput {
                        adapter: &adapter,
                        engram_row: &erow,
                        stream_mask: &smask_f32,
                        keep,
                        alpha: 0.80,
                        tau: 0.05,
                        smooth_temp: 0.0,
                    }),
                    router_steer: None,
                    router_steer_strength: 0.0,
                },
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 66, "radix fwd unc", e))?;
            if pos + 1 == KV_BLOCK_SIZE {
                st_cached = st_uncached.clone();
            }
            lg_uncached = out.logits;
        }
        let trailing_8_prefix = &prefix_blk[prefix_blk.len().saturating_sub(8)..];
        let mut lg_cached = Vec::new();
        for r in 0..suffix_blk.len() {
            let alive = bridge.bridge_split_to_rows(
                trailing_8_prefix,
                suffix_blk,
                r,
                |_| false,
                piece_for,
                &mut donor_tok,
                &meta,
                false,
                42,
                0,
                &mut sb,
                &mut sids,
                &mut rids,
            );
            let keep = if alive {
                tbl64.gather_row(&rids, &mut erow).map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, 67, "radix gather hit", e)
                })?;
                1.0f32
            } else {
                erow.fill(0.0);
                0.0f32
            };
            let tok_m = (suffix_blk[r].unsigned_abs() as usize) % nc_cfg.vocab_size;
            let out = forward_token_cpu_with_adapters(
                &cpu_model,
                &mut st_cached,
                tok_m as u32,
                CpuMoePrecision::ExactF32,
                None,
                CpuForwardAdapters {
                    lora_scale: 0.0,
                    engram: Some(CpuEngramStepInput {
                        adapter: &adapter,
                        engram_row: &erow,
                        stream_mask: &smask_f32,
                        keep,
                        alpha: 0.80,
                        tau: 0.05,
                        smooth_temp: 0.0,
                    }),
                    router_steer: None,
                    router_steer_strength: 0.0,
                },
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 67, "radix fwd hit", e))?;
            lg_cached = out.logits;
        }
        let radix_bit_exact = lg_cached
            .iter()
            .zip(lg_uncached.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());
        check_invariant(
            SUITE,
            scenario,
            seed,
            68,
            hit_toks == KV_BLOCK_SIZE
                && base_cached == 0
                && shuf_cached == 0
                && lora_cached == 0
                && radix_bit_exact
                && pool.active_dsa_blocks() == 0
                && pool.check_invariants().is_ok(),
            "Real-Room Radix KV prefix hit reconstructs trailing-8 NemoSand tokens bit-exact and isolates base/shuffled/lora adapters",
            || {
                format!(
                    "hit={hit_toks} misses=({base_cached},{shuf_cached},{lora_cached}) exact={radix_bit_exact}"
                )
            },
        )?;
        checks += 1;

        let committed_prefix = [1001i32, 1002, 1003];
        let spec_window = [1004i32, 1005, 1006, 1007];
        let follow_tok = 1011i32;

        let mut st_pre = NemoChonkState::new(&nc_cfg, 32)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 70, "mtp st_pre", e))?;
        for pos in 0..committed_prefix.len() {
            let alive = bridge.bridge_to_rows(
                &committed_prefix,
                pos,
                |_| false,
                piece_for,
                &mut donor_tok,
                &meta,
                false,
                42,
                0,
                &mut sb,
                &mut sids,
                &mut rids,
            );
            let keep = if alive {
                tbl64.gather_row(&rids, &mut erow).map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, 70, "mtp gather pre", e)
                })?;
                1.0f32
            } else {
                erow.fill(0.0);
                0.0f32
            };
            let tok_m = (committed_prefix[pos].unsigned_abs() as usize) % nc_cfg.vocab_size;
            let _ = forward_token_cpu_with_adapters(
                &cpu_model,
                &mut st_pre,
                tok_m as u32,
                CpuMoePrecision::ExactF32,
                None,
                CpuForwardAdapters {
                    lora_scale: 0.0,
                    engram: Some(CpuEngramStepInput {
                        adapter: &adapter,
                        engram_row: &erow,
                        stream_mask: &smask_f32,
                        keep,
                        alpha: 0.80,
                        tau: 0.05,
                        smooth_temp: 0.0,
                    }),
                    router_steer: None,
                    router_steer_strength: 0.0,
                },
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 70, "mtp fwd pre", e))?;
        }

        let mut st_full_rej = st_pre.clone();
        let mut full_cp = st_full_rej
            .begin_speculation()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 71, "begin_speculation", e))?;
        for r in 0..spec_window.len() {
            let alive = bridge.bridge_split_to_rows(
                &committed_prefix,
                &spec_window,
                r,
                |_| false,
                piece_for,
                &mut donor_tok,
                &meta,
                false,
                42,
                0,
                &mut sb,
                &mut sids,
                &mut rids,
            );
            let keep = if alive {
                tbl64.gather_row(&rids, &mut erow).map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, 71, "mtp gather rej", e)
                })?;
                1.0f32
            } else {
                erow.fill(0.0);
                0.0f32
            };
            let tok_m = (spec_window[r].unsigned_abs() as usize) % nc_cfg.vocab_size;
            let _ = forward_token_cpu_with_adapters(
                &cpu_model,
                &mut st_full_rej,
                tok_m as u32,
                CpuMoePrecision::ExactF32,
                None,
                CpuForwardAdapters {
                    lora_scale: 0.0,
                    engram: Some(CpuEngramStepInput {
                        adapter: &adapter,
                        engram_row: &erow,
                        stream_mask: &smask_f32,
                        keep,
                        alpha: 0.80,
                        tau: 0.05,
                        smooth_temp: 0.0,
                    }),
                    router_steer: None,
                    router_steer_strength: 0.0,
                },
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 71, "mtp fwd rej", e))?;
        }
        st_full_rej
            .rollback_speculation(&mut full_cp)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 72, "rollback_speculation", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            72,
            full_cp.phase == CheckpointPhase::RolledBack
                && st_full_rej.spec_mode == StateSpecMode::Normal
                && st_full_rej.seq_len == st_pre.seq_len
                && st_full_rej.gdp_states == st_pre.gdp_states,
            "MTP-3 full rollback after 4-token SpecVerify with NemoSand restores pre-spec state bit-exact",
            || format!("seq={}/{}", st_full_rej.seq_len, st_pre.seq_len),
        )?;
        checks += 1;

        for accepted_row in 0..3usize {
            let mut st_spec = st_pre.clone();
            let mut row_snaps = Vec::with_capacity(spec_window.len());
            for r in 0..spec_window.len() {
                let alive = bridge.bridge_split_to_rows(
                    &committed_prefix,
                    &spec_window,
                    r,
                    |_| false,
                    piece_for,
                    &mut donor_tok,
                    &meta,
                    false,
                    42,
                    0,
                    &mut sb,
                    &mut sids,
                    &mut rids,
                );
                let keep = if alive {
                    tbl64.gather_row(&rids, &mut erow).map_err(|e| {
                        SimFailure::new(SUITE, scenario, seed, 75 + accepted_row as u64, "spec gather", e)
                    })?;
                    1.0f32
                } else {
                    erow.fill(0.0);
                    0.0f32
                };
                let tok_m = (spec_window[r].unsigned_abs() as usize) % nc_cfg.vocab_size;
                let _ = forward_token_cpu_with_adapters(
                    &cpu_model,
                    &mut st_spec,
                    tok_m as u32,
                    CpuMoePrecision::ExactF32,
                    None,
                    CpuForwardAdapters {
                        lora_scale: 0.0,
                        engram: Some(CpuEngramStepInput {
                            adapter: &adapter,
                            engram_row: &erow,
                            stream_mask: &smask_f32,
                            keep,
                            alpha: 0.80,
                            tau: 0.05,
                            smooth_temp: 0.0,
                        }),
                        router_steer: None,
                        router_steer_strength: 0.0,
                    },
                )
                .map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, 75 + accepted_row as u64, "spec fwd", e)
                })?;
                row_snaps.push(st_spec.snapshot());
            }
            st_spec.rollback_to(&row_snaps[accepted_row]).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 78 + accepted_row as u64, "partial rollback", e)
            })?;
            let mut slot_toks = committed_prefix.to_vec();
            slot_toks.extend_from_slice(&spec_window[..=accepted_row]);
            slot_toks.push(follow_tok);

            let alive_f = bridge.bridge_to_rows(
                &slot_toks,
                slot_toks.len() - 1,
                |_| false,
                piece_for,
                &mut donor_tok,
                &meta,
                false,
                42,
                0,
                &mut sb,
                &mut sids,
                &mut rids,
            );
            let keep_f = if alive_f {
                tbl64.gather_row(&rids, &mut erow).map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, 80 + accepted_row as u64, "follow gather", e)
                })?;
                1.0f32
            } else {
                erow.fill(0.0);
                0.0f32
            };
            let out_spec_next = forward_token_cpu_with_adapters(
                &cpu_model,
                &mut st_spec,
                (follow_tok.unsigned_abs() as usize % nc_cfg.vocab_size) as u32,
                CpuMoePrecision::ExactF32,
                None,
                CpuForwardAdapters {
                    lora_scale: 0.0,
                    engram: Some(CpuEngramStepInput {
                        adapter: &adapter,
                        engram_row: &erow,
                        stream_mask: &smask_f32,
                        keep: keep_f,
                        alpha: 0.80,
                        tau: 0.05,
                        smooth_temp: 0.0,
                    }),
                    router_steer: None,
                    router_steer_strength: 0.0,
                },
            )
            .map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 81 + accepted_row as u64, "spec follow", e)
            })?;

            let mut st_nonspec = NemoChonkState::new(&nc_cfg, 32)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 82 + accepted_row as u64, "nonspec st", e))?;
            let mut out_nonspec_last = Vec::new();
            for p in 0..slot_toks.len() {
                let alive_n = bridge.bridge_to_rows(
                    &slot_toks,
                    p,
                    |_| false,
                    piece_for,
                    &mut donor_tok,
                    &meta,
                    false,
                    42,
                    0,
                    &mut sb,
                    &mut sids,
                    &mut rids,
                );
                let keep_n = if alive_n {
                    tbl64.gather_row(&rids, &mut erow).map_err(|e| {
                        SimFailure::new(SUITE, scenario, seed, 83 + accepted_row as u64, "nonspec gather", e)
                    })?;
                    1.0f32
                } else {
                    erow.fill(0.0);
                    0.0f32
                };
                let tok_m = (slot_toks[p].unsigned_abs() as usize) % nc_cfg.vocab_size;
                let o = forward_token_cpu_with_adapters(
                    &cpu_model,
                    &mut st_nonspec,
                    tok_m as u32,
                    CpuMoePrecision::ExactF32,
                    None,
                    CpuForwardAdapters {
                        lora_scale: 0.0,
                        engram: Some(CpuEngramStepInput {
                            adapter: &adapter,
                            engram_row: &erow,
                            stream_mask: &smask_f32,
                            keep: keep_n,
                            alpha: 0.80,
                            tau: 0.05,
                            smooth_temp: 0.0,
                        }),
                        router_steer: None,
                        router_steer_strength: 0.0,
                    },
                )
                .map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, 84 + accepted_row as u64, "nonspec fwd", e)
                })?;
                out_nonspec_last = o.logits;
            }
            let drift_zero = out_spec_next
                .logits
                .iter()
                .zip(out_nonspec_last.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
                && st_spec.gdp_states == st_nonspec.gdp_states;
            check_invariant(
                SUITE,
                scenario,
                seed,
                85 + accepted_row as u64,
                drift_zero,
                "MTP-3 SpecVerify + partial rollback (accepted_row in 0..=2) + next decode step has 0.0 drift vs non-spec decode",
                || format!("accepted_row={accepted_row} drift_zero={drift_zero}"),
            )?;
            fold_hash(&mut trace, out_spec_next.logits[0].to_bits() as u64);
            checks += 1;
        }
    }
    #[cfg(miri)]
    let _ = run_heavy_model;

    let mut seen_rids = BTreeSet::new();
    for &r in &row_ids {
        seen_rids.insert(r);
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        95,
        seen_rids.len() == DS41_ENGRAM_N_COLS,
        "24-head NemoSand row IDs reside in 24 disjoint bucket ranges with zero collisions",
        || format!("unique={} rids={row_ids:?}", seen_rids.len()),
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
    report.ticks_total += 32;
    report.checks_passed += c0;

    if seeds.len() > 1 {
        let rest: Vec<u64> = seeds[1..].to_vec();
        let res = run_seeds_parallel(&rest, sim_threads(), |idx, seed| {
            run_seed(seed, idx < 3)
        })?;
        for (c, _) in res {
            report.seeds_run += 1;
            report.ticks_total += 32;
            report.checks_passed += c;
        }
    }

    let (_, t0_replay) = run_seed(first_seed, true)?;
    check_invariant(
        SUITE,
        "deterministic_replay",
        first_seed,
        0,
        t0_replay == t0,
        "nemosand_oracle deterministic replay matches bit-exact",
        || format!("replay=0x{t0_replay:016x} exp=0x{t0:016x}"),
    )?;
    report.checks_passed += 1;
    Ok(report)
}
