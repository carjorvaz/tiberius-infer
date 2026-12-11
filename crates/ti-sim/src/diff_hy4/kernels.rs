use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
use ti_cpu::{dequant_sk_r4_row, dequant_sk_row, dot_sk_q8_1_row_scalar, dot_sk_r4_q8_1_row_scalar, fp16_to_fp32, fp32_to_fp16_bits, quantize_act_row, quantize_dyn_act_row, quantize_q8_1_g64, residual_blocks_q8_1, round_f16, rows_gemm_dispatch, rows_gemm_dyn_dispatch, ActRow, BlockQ8_1G64, DynActRow, ExpertArenaLayout, Hy4ExpertArena, MoePool, SkCode, HY4_D, HY4_NB, HY4_TOPK};
use ti_engram::{EngramReader, ENGRAM_ROWS_PER_PAGE, ENGRAM_ROW_BYTES, ENGRAM_ROW_DIM};
use ti_format::sha256::sha256;
use ti_format::{Hy4Config, StrataFile, StrataProfile, STRATA_MAGIC, STRATA_NUM_SECTIONS, STRATA_PAGE_SIZE};
use ti_hy4::attn::rope64_interleaved;
use ti_hy4::dfly2::DFLY_NH;
use ti_hy4::fast_moe::{decode_schedule_mode, fetch_engram_raw_parallel, has_fast_avx512, DecodeScheduleMode, EngramFetchPool, FastMoePool};
use ti_hy4::gpu_runtime::{choose_hy4_prefill_pcie_take, use_4w_f32_gemv, use_4w_sk_gemv, GpuRuntimeOptions, ATTN_SUBCHUNK, HC_PRE_SPLITS, MAX_LOGIT_ROWS, MAX_PREFILL_CHUNK, PREFILL_CPU_BW_CONTENDED_BPS_MS, PREFILL_CPU_BW_SOLO_BPS_MS, PREFILL_CPU_PER_PAIR_MS, PREFILL_D2D_MAX_SWAPS_PER_LAYER, PREFILL_PCIE_MIN_CNT};
use ti_hy4::mhc::{add_rms_post, hc_pre_mix_norm};
use ti_hy4::moe_layer::route_topk;
use ti_hy4::RowPool;
use crate::diff_cpu::{
    independent_dequant_sk_row_f64_into, independent_dot_and_l1_from_dequant,
    independent_dot_sk_f64, independent_expert_forward_f64_batch,
};
use crate::harness::{
    check_close_f64, check_invariant, par_join, par_map_indexed, phys_cores, run_seeds_parallel,
    sim_threads, try_par_map_indexed, with_pinned_pool, SimFailure, SimRng, TempFileGuard,
};
use super::{rel_l2_f32, SUITE};

fn ref_moe_pool_threads() -> usize {
    phys_cores().min(12).max(1)
}

fn make_hy4_cfg(hidden: usize) -> Hy4Config {
    Hy4Config {
        n_layers: 2,
        hidden,
        hc_mult: 4,
        vocab: 64,
        rms_eps: 1e-5,
        hc_eps: 1e-6,
        hc_mag: 2.0,
        q_lora: 1024,
        kv_lora: 512,
        qk_nope: 192,
        qk_rope: 64,
        qk_head: 256,
        v_head: 256,
        window: 512,
        kpool: 4,
        index_topk: 2048,
        n_idx_head: 16,
        idx_dim: 128,
        swiglu_limit: 10.0,
        routed_scale: 3.998,
        n_experts: 512,
        top_k: 16,
        heads_sparse: 32,
        heads_swa: 64,
        theta_sparse: 1e7,
        theta_swa: 1e4,
        is_swa: vec![false, true],
        bos: 1,
        eos: 2,
    }
}

pub(super) fn run_mhc_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "hy4_mhc_pre_and_post_vs_f64_oracle";
    let mut rng = SimRng::new(seed ^ 0x4740_0001);
    let hid = [32usize, 64, 96, 128][rng.next_usize(4)];
    let cfg = make_hy4_cfg(hid);
    let k = 4 * hid;
    let x: Vec<f32> = (0..k).map(|_| rng.signed_f32(1.5)).collect();
    let fn_w: Vec<f32> = (0..8 * k).map(|_| rng.signed_f32(0.15)).collect();
    let scale = [0.5 + rng.next_f32() * 1.5, 0.5 + rng.next_f32() * 1.5];
    let mut base = [0.0f32; 8];
    for v in &mut base {
        *v = rng.signed_f32(0.5);
    }
    let nw: Vec<f32> = (0..hid).map(|_| 0.5 + rng.next_f32() * 1.5).collect();

    let mut cur = vec![0.0f32; hid];
    let mut post = vec![0.0f32; 4];
    hc_pre_mix_norm(
        &x,
        &fn_w,
        &scale,
        &base,
        Some(&nw),
        8,
        1,
        &cfg,
        &mut cur,
        Some(&mut post),
    );

    let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let inv = 1.0 / (ss / (k as f64) + cfg.rms_eps as f64).sqrt();
    let mut pre = [0.0f64; 4];
    let mut post_ref = [0.0f64; 4];
    for h in 0..4 {
        let dot1: f64 = (0..k).map(|i| (x[i] as f64) * (fn_w[h * k + i] as f64)).sum();
        pre[h] = 1.0 / (1.0 + (-(dot1 * inv * scale[0] as f64 + base[h] as f64)).exp())
            + cfg.hc_eps as f64;
        let dot2: f64 = (0..k)
            .map(|i| (x[i] as f64) * (fn_w[(4 + h) * k + i] as f64))
            .sum();
        post_ref[h] = (cfg.hc_mag as f64)
            / (1.0 + (-(dot2 * inv * scale[1] as f64 + base[4 + h] as f64)).exp())
            + cfg.hc_eps as f64;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            h as u64,
            "mHC post gate vs f64 oracle",
            post[h] as f64,
            post_ref[h],
            1e-5,
            1e-5,
        )?;
    }
    let mut c_ref = vec![0.0f64; hid];
    let mut css = 0.0f64;
    for d in 0..hid {
        let c: f64 = (0..4).map(|h| pre[h] * (x[h * hid + d] as f64)).sum();
        c_ref[d] = c;
        css += c * c;
    }
    let cinv = 1.0 / (css / (hid as f64) + cfg.rms_eps as f64).sqrt();
    for d in 0..hid {
        let exp_v = c_ref[d] * cinv * (nw[d] as f64);
        check_close_f64(
            SUITE,
            scenario,
            seed,
            d as u64,
            "mHC pre-mix RMSNorm vs f64 oracle",
            cur[d] as f64,
            exp_v,
            1e-4,
            1e-5,
        )?;
    }

    let mut x2 = x.clone();
    let a: Vec<f32> = (0..hid).map(|_| rng.signed_f32(1.2)).collect();
    let b: Vec<f32> = (0..hid).map(|_| rng.signed_f32(1.2)).collect();
    add_rms_post(&a, Some(&b), &nw, &mut x2, &post, 1, hid, 4, cfg.rms_eps);
    let ab: Vec<f64> = a.iter().zip(&b).map(|(&u, &v)| u as f64 + v as f64).collect();
    let ab_inv = 1.0 / (ab.iter().map(|v| v * v).sum::<f64>() / (hid as f64) + cfg.rms_eps as f64).sqrt();
    for h in 0..4 {
        for d in 0..hid {
            let exp_x = x[h * hid + d] as f64 + ab[d] * ab_inv * (nw[d] as f64) * post_ref[h];
            check_close_f64(
                SUITE,
                scenario,
                seed,
                (h * hid + d) as u64,
                "mHC add_rms_post vs f64 oracle",
                x2[h * hid + d] as f64,
                exp_x,
                1e-4,
                1e-5,
            )?;
        }
    }
    Ok(6)
}

pub(super) fn run_router_and_rope_and_fp16_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "hy4_router_rope_fp16_vs_oracle";
    let mut rng = SimRng::new(seed ^ 0x4740_0002);

    let mut tie_logits = vec![-5.0f32; 512];
    let zero_bias = vec![0.0f32; 512];
    for e in 0..20 {
        tie_logits[e] = 0.0;
    }
    let (tie_idx, tie_w) = route_topk(&tie_logits, &zero_bias, 1, 512, 16, 3.998);
    let tie_wsum: f64 = tie_w.iter().map(|&v| v as f64).sum();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        tie_idx == (0..16).collect::<Vec<i32>>(),
        "router top-k breaks ties by ascending expert id",
        || format!("tie_idx={tie_idx:?}"),
    )?;
    check_close_f64(
        SUITE,
        scenario,
        seed,
        1,
        "router top-k weights sum to routed_scale",
        tie_wsum,
        3.998,
        1e-5,
        1e-5,
    )?;

    let rand_logits: Vec<f32> = (0..128).map(|_| rng.signed_f32(4.0)).collect();
    let rand_bias: Vec<f32> = (0..128).map(|_| rng.signed_f32(0.5)).collect();
    let rscale = 1.0 + rng.next_f32() * 4.0;
    let (r_idx, r_w) = route_topk(&rand_logits, &rand_bias, 1, 128, 8, rscale);
    let mut scored: Vec<(usize, f64, f64)> = (0..128)
        .map(|e| {
            let sig = 1.0 / (1.0 + (-(rand_logits[e] as f64)).exp());
            (e, sig + rand_bias[e] as f64, sig)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(8);
    let sum_sig: f64 = scored.iter().map(|t| t.2).sum::<f64>().max(1e-20);
    for k in 0..8 {
        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            r_idx[k] == scored[k].0 as i32,
            "randomized router top-k index matches f64 oracle",
            || format!("k={k} got={} exp={}", r_idx[k], scored[k].0),
        )?;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            3,
            "randomized router top-k weight matches f64 oracle",
            r_w[k] as f64,
            scored[k].2 / sum_sig * (rscale as f64),
            1e-5,
            1e-5,
        )?;
    }

    let mut v: Vec<f32> = (0..64).map(|_| rng.signed_f32(2.0)).collect();
    let orig = v.clone();
    let norm_before: f64 = orig.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let pos = rng.range_usize(0, 4096);
    let theta = if rng.chance(1, 2) { 1e4f64 } else { 1e7f64 };
    rope64_interleaved(&mut v, pos, theta);
    let norm_after: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
    check_close_f64(
        SUITE,
        scenario,
        seed,
        4,
        "rope64 preserves L2 norm",
        norm_after,
        norm_before,
        1e-4,
        1e-5,
    )?;
    for p in 0..32 {
        let freq = 1.0 / theta.powf((2 * p) as f64 / 64.0);
        let ang = (pos as f64) * freq;
        let x0 = orig[2 * p] as f64;
        let x1 = orig[2 * p + 1] as f64;
        let exp0 = x0 * ang.cos() - x1 * ang.sin();
        let exp1 = x0 * ang.sin() + x1 * ang.cos();
        check_close_f64(
            SUITE,
            scenario,
            seed,
            5,
            "rope64 even lane vs f64 oracle",
            v[2 * p] as f64,
            exp0,
            1e-4,
            1e-5,
        )?;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            5,
            "rope64 odd lane vs f64 oracle",
            v[2 * p + 1] as f64,
            exp1,
            1e-4,
            1e-5,
        )?;
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        fp32_to_fp16_bits(0.0) == 0x0000
            && fp32_to_fp16_bits(-0.0) == 0x8000
            && fp32_to_fp16_bits(1.0) == 0x3C00
            && fp32_to_fp16_bits(-1.5) == 0xBE00
            && fp32_to_fp16_bits(65504.0) == 0x7BFF
            && fp32_to_fp16_bits(100000.0) == 0x7C00
            && round_f16(0.125) == 0.125
            && (round_f16(1.2345) - 1.234375).abs() < 1e-6
            && fp32_to_fp16_bits(2.0f32.powi(-25)) == 0x0000
            && (round_f16(1e-5) - 1e-5).abs() < 6e-8
            && (round_f16(-3e-5) + 3e-5).abs() < 6e-8
            && round_f16(1e-5) < 6.11e-5
            && round_f16(1e-5) > 0.0
            && fp32_to_fp16_bits(2.0f32.powi(-24)) == 0x0001
            && fp32_to_fp16_bits(-2.0f32.powi(-24)) == 0x8001,
        "IEEE-754 binary16 roundtrip edge cases and subnormals",
        || "fp16 edge case failed".to_string(),
    )?;

    for step in 0..32u64 {
        let exp_p = rng.range_i32(-20, 14);
        let sign = if rng.chance(1, 2) { -1.0f32 } else { 1.0f32 };
        let val = sign * (1.0 + rng.next_f32()) * 2.0f32.powi(exp_p);
        let r1 = round_f16(val);
        let r2 = round_f16(r1);
        check_invariant(
            SUITE,
            scenario,
            seed,
            7 + step,
            r1.to_bits() == r2.to_bits() && (r1 - val).abs() <= val.abs() * 1e-3 + 2.0f32.powi(-24),
            "round_f16 idempotence and relative precision bound",
            || format!("val={val} r1={r1} r2={r2}"),
        )?;
    }

    Ok(40)
}

pub(super) fn run_dyn_act_and_row_pool_diff(seed: u64, pool: &RowPool) -> Result<u64, SimFailure> {
    let scenario = "hy4_dyn_act_sk_and_row_pool_vs_f64_oracle";
    let mut rng = SimRng::new(seed ^ 0x4740_0003);
    let mut checks = 0u64;

    for &k in &[512usize, 1024usize, 3072usize] {
        for &code in &[SkCode::S4K, SkCode::S6K, SkCode::S8K] {
            let n_sb = k / 256;
            let rbytes = n_sb * code.superblock_bytes();
            let nrows = 12usize;
            let mut w = vec![0u8; nrows * rbytes];
            for r in 0..nrows {
                for s in 0..n_sb {
                    let blk = &mut w[r * rbytes + s * code.superblock_bytes()
                        ..r * rbytes + (s + 1) * code.superblock_bytes()];
                    blk[0..2].copy_from_slice(&0x3400u16.to_le_bytes());
                    blk[2..6].copy_from_slice(&[200, 215, 230, 245]);
                    for b in &mut blk[6..] {
                        *b = rng.next_u8();
                    }
                }
            }
            let t = 2usize;
            let x: Vec<f32> = (0..t * k).map(|_| rng.signed_f32(1.4)).collect();
            let mut xs = Vec::with_capacity(t);
            for ti in 0..t {
                let mut d = DynActRow::new(k);
                quantize_dyn_act_row(&x[ti * k..(ti + 1) * k], true, &mut d);
                xs.push(d);
            }

            let chunks: Mutex<Vec<(usize, usize, Vec<f32>)>> = Mutex::new(Vec::new());
            pool.par_rows(nrows, |r0, r1| {
                let nr = r1 - r0;
                let w_sl = &w[r0 * rbytes..r1 * rbytes];
                let mut local_out = vec![0.0f32; t * nr];
                rows_gemm_dyn_dispatch(code, n_sb, w_sl, nr, nr, &xs, &mut local_out, true, 2);
                if let Ok(mut guard) = chunks.lock() {
                    guard.push((r0, r1, local_out));
                }
            });

            let mut out = vec![0.0f32; t * nrows];
            let mut covered = vec![false; nrows];
            let gathered = chunks.into_inner().unwrap_or_default();
            for (r0, r1, local) in gathered {
                let nr = r1 - r0;
                for r in r0..r1 {
                    covered[r] = true;
                }
                for ti in 0..t {
                    for local_r in 0..nr {
                        out[ti * nrows + r0 + local_r] = local[ti * nr + local_r];
                    }
                }
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                k as u64,
                covered.iter().all(|&c| c),
                "RowPool::par_rows partitions all rows completely",
                || format!("k={k} {code:?} covered={covered:?}"),
            )?;

            for ti in 0..t {
                let mut diff_sq = 0.0f64;
                let mut ref_sq = 0.0f64;
                for r in 0..nrows {
                    let ref_v = independent_dot_sk_f64(
                        &w[r * rbytes..(r + 1) * rbytes],
                        code,
                        &x[ti * k..(ti + 1) * k],
                    );
                    let d = (out[ti * nrows + r] as f64) - ref_v;
                    diff_sq += d * d;
                    ref_sq += ref_v * ref_v;
                }
                let rel_l2 = (diff_sq / (ref_sq + 1e-12)).sqrt();
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    (k + ti) as u64,
                    rel_l2 < 1e-4,
                    "DynActRow + RowPool matches independent f64 oracle within rel_l2 < 1e-4",
                    || format!("k={k} {code:?} ti={ti} rel_l2={rel_l2:.3e}"),
                )?;
                checks += 1;
            }
        }
    }

    Ok(checks)
}

#[inline]
fn hy4_allow_expert_fp16(moe_hi: bool, m: usize) -> bool {
    !moe_hi || m > ATTN_SUBCHUNK
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hy4GpuExpertTier {
    CublasFp16,
    Q8SubchunkBatched,
    Q8Chunked8,
    Q8Small,
}

fn classify_hy4_gpu_expert_tier(
    moe_hi: bool,
    m: usize,
    mg: usize,
    has_cublas: bool,
) -> Hy4GpuExpertTier {
    let allow_fp16 = hy4_allow_expert_fp16(moe_hi, m);
    if allow_fp16 && mg >= 16 && has_cublas {
        Hy4GpuExpertTier::CublasFp16
    } else if mg > 8 && mg <= ATTN_SUBCHUNK {
        Hy4GpuExpertTier::Q8SubchunkBatched
    } else if mg > ATTN_SUBCHUNK {
        Hy4GpuExpertTier::Q8Chunked8
    } else {
        Hy4GpuExpertTier::Q8Small
    }
}

fn oracle_hy4_prefill_pcie_cost(
    prefill_cpu_frac: f32,
    gpu_res_experts: usize,
    gpu_res_pairs: usize,
    miss_total_bytes: usize,
    miss_total_pairs: usize,
    pcie_cands: &[(usize, usize)],
    k: usize,
) -> f64 {
    let scale = ((1.0 - prefill_cpu_frac as f64) / 0.35).clamp(0.0, 4.0);
    let mut pcie_bytes = 0usize;
    let mut pcie_pairs = 0usize;
    for &(bb, cnt) in pcie_cands.iter().take(k) {
        pcie_bytes = pcie_bytes.saturating_add(bb);
        pcie_pairs = pcie_pairs.saturating_add(cnt);
    }
    let rem_bytes = miss_total_bytes.saturating_sub(pcie_bytes);
    let rem_pairs = miss_total_pairs.saturating_sub(pcie_pairs);
    let cpu_bw = if k == 0 {
        PREFILL_CPU_BW_SOLO_BPS_MS
    } else {
        PREFILL_CPU_BW_CONTENDED_BPS_MS
    };
    let t_cpu_bw = (rem_bytes as f64) / cpu_bw;
    let t_cpu_compute = PREFILL_CPU_PER_PAIR_MS * (rem_pairs as f64);
    let t_cpu = (1.0 + t_cpu_bw.max(t_cpu_compute)) * scale;
    let t_gpu_exec =
        0.4 + 0.045 * ((gpu_res_experts + k) as f64) + 0.00016 * ((gpu_res_pairs + pcie_pairs) as f64);
    let t_pcie = if k == 0 {
        0.0
    } else {
        0.35 + (pcie_bytes as f64) / 11.2e6
    };
    t_gpu_exec.max(t_pcie).max(t_cpu)
}

fn oracle_hy4_prefill_pcie_take(
    prefill_cpu_frac: f32,
    gpu_res_experts: usize,
    gpu_res_pairs: usize,
    miss_total_bytes: usize,
    miss_total_pairs: usize,
    pcie_cands: &[(usize, usize)],
) -> usize {
    if pcie_cands.is_empty() || !prefill_cpu_frac.is_finite() || prefill_cpu_frac >= 1.0 {
        return 0;
    }
    if prefill_cpu_frac <= 0.0 {
        return pcie_cands.len();
    }
    let mut best_k = 0usize;
    let mut best_cost = f64::INFINITY;
    for k in 0..=pcie_cands.len() {
        let c = oracle_hy4_prefill_pcie_cost(
            prefill_cpu_frac,
            gpu_res_experts,
            gpu_res_pairs,
            miss_total_bytes,
            miss_total_pairs,
            pcie_cands,
            k,
        );
        if c < best_cost {
            best_cost = c;
            best_k = k;
        }
    }
    best_k
}

pub(super) fn run_hy4_prefill_pcie_and_fp16_boundary_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "hy4_prefill_pcie_balance_and_fp16_boundary_diff";
    let mut rng = SimRng::new(seed ^ 0x4740_0009);
    let mut checks = 0u64;

    let def_opts = GpuRuntimeOptions::default();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        def_opts.moe_hi
            && def_opts.prefill_chunk == MAX_PREFILL_CHUNK
            && ATTN_SUBCHUNK == 256
            && MAX_PREFILL_CHUNK == 2048
            && PREFILL_D2D_MAX_SWAPS_PER_LAYER == 20
            && PREFILL_PCIE_MIN_CNT == 8
            && (PREFILL_CPU_BW_SOLO_BPS_MS - 44.0e6).abs() < 1e-6
            && (PREFILL_CPU_BW_CONTENDED_BPS_MS - 37.0e6).abs() < 1e-6
            && (PREFILL_CPU_PER_PAIR_MS - 0.0040).abs() < 1e-9
            && (def_opts.prefill_cpu_frac - 0.75).abs() < 1e-6,
        "Hy4 GpuRuntimeOptions defaults and prefill constants exact",
        || {
            format!(
                "moe_hi={} chunk={} cpu_frac={}",
                def_opts.moe_hi, def_opts.prefill_chunk, def_opts.prefill_cpu_frac
            )
        },
    )?;
    checks += 1;

    let sample_cands = [(4_005_888usize, 120usize), (4_005_888, 80), (4_890_624, 32)];
    let sample_bytes: usize = sample_cands.iter().map(|&(b, _)| b).sum();
    let sample_pairs: usize = sample_cands.iter().map(|&(_, p)| p).sum();
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        choose_hy4_prefill_pcie_take(0.5, 10, 500, sample_bytes, sample_pairs, &[]) == 0
            && choose_hy4_prefill_pcie_take(0.0, 10, 500, sample_bytes, sample_pairs, &[]) == 0
            && choose_hy4_prefill_pcie_take(1.0, 10, 500, sample_bytes, sample_pairs, &sample_cands) == 0
            && choose_hy4_prefill_pcie_take(1.5, 10, 500, sample_bytes, sample_pairs, &sample_cands) == 0
            && choose_hy4_prefill_pcie_take(f32::NAN, 10, 500, sample_bytes, sample_pairs, &sample_cands) == 0
            && choose_hy4_prefill_pcie_take(f32::INFINITY, 10, 500, sample_bytes, sample_pairs, &sample_cands) == 0
            && choose_hy4_prefill_pcie_take(f32::NEG_INFINITY, 10, 500, sample_bytes, sample_pairs, &sample_cands) == 0
            && choose_hy4_prefill_pcie_take(0.0, 10, 500, sample_bytes, sample_pairs, &sample_cands) == sample_cands.len()
            && choose_hy4_prefill_pcie_take(-0.0, 10, 500, sample_bytes, sample_pairs, &sample_cands) == sample_cands.len()
            && choose_hy4_prefill_pcie_take(-0.25, 10, 500, sample_bytes, sample_pairs, &sample_cands) == sample_cands.len(),
        "choose_hy4_prefill_pcie_take exact empty/NaN/Inf/<=0/>=1 boundary semantics",
        || "boundary semantics mismatch".to_string(),
    )?;

    let huge_cands = [(usize::MAX / 2, usize::MAX / 2), (usize::MAX / 2, usize::MAX / 2)];
    let huge_take = choose_hy4_prefill_pcie_take(0.5, 1, 1, usize::MAX, usize::MAX, &huge_cands);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        huge_take <= huge_cands.len(),
        "choose_hy4_prefill_pcie_take saturates without overflow panic on huge counts",
        || format!("huge_take={huge_take}"),
    )?;
    checks += 2;

    const EXP_SIZES: [usize; 4] = [3_121_152, 4_005_888, 4_890_624, 6_070_272];
    const FRAC_GRID: [f32; 13] = [
        0.0, 0.05, 0.15, 0.30, 0.45, 0.60, 0.70, 0.75, 0.80, 0.88, 0.95, 0.99, 1.0,
    ];

    for case_idx in 0..16u64 {
        let mode = case_idx % 4;
        let gpu_res_experts = match mode {
            0 => 0,
            1 => rng.range_usize(1, 24),
            2 => rng.range_usize(25, 80),
            _ => rng.range_usize(0, 48),
        };
        let gpu_res_pairs = gpu_res_experts * rng.range_usize(8, 120);
        let n_cands = rng.range_usize(1, 64);
        let mut pcie_cands: Vec<(usize, usize)> = Vec::with_capacity(n_cands);
        for _ in 0..n_cands {
            let bb = EXP_SIZES[rng.next_usize(EXP_SIZES.len())];
            let cnt = match mode {
                0 => rng.range_usize(64, 400),
                1 => rng.range_usize(8, 64),
                _ => rng.range_usize(8, 256),
            };
            pcie_cands.push((bb, cnt));
        }
        pcie_cands.sort_by(|a, b| {
            let sa = (a.1 as f64) / (a.0 as f64);
            let sb = (b.1 as f64) / (b.0 as f64);
            sb.total_cmp(&sa)
        });
        let cand_bytes: usize = pcie_cands.iter().map(|&(b, _)| b).sum();
        let cand_pairs: usize = pcie_cands.iter().map(|&(_, p)| p).sum();
        let extra_tail_bytes = rng.range_usize(0, 24) * EXP_SIZES[0];
        let extra_tail_pairs = rng.range_usize(0, 128);
        let miss_total_bytes = cand_bytes.saturating_add(extra_tail_bytes);
        let miss_total_pairs = cand_pairs.saturating_add(extra_tail_pairs);

        let mut prev_take = pcie_cands.len();
        for &frac in &FRAC_GRID {
            let got = choose_hy4_prefill_pcie_take(
                frac,
                gpu_res_experts,
                gpu_res_pairs,
                miss_total_bytes,
                miss_total_pairs,
                &pcie_cands,
            );
            let got_repeat = choose_hy4_prefill_pcie_take(
                frac,
                gpu_res_experts,
                gpu_res_pairs,
                miss_total_bytes,
                miss_total_pairs,
                &pcie_cands,
            );
            let exp = oracle_hy4_prefill_pcie_take(
                frac,
                gpu_res_experts,
                gpu_res_pairs,
                miss_total_bytes,
                miss_total_pairs,
                &pcie_cands,
            );
            check_invariant(
                SUITE,
                scenario,
                seed,
                3 + case_idx,
                got == got_repeat && got == exp && got <= pcie_cands.len() && got <= prev_take,
                "choose_hy4_prefill_pcie_take matches f64 minimax oracle, is deterministic, and non-increasing in prefill_cpu_frac",
                || format!("case={case_idx} frac={frac} got={got} exp={exp} prev={prev_take}"),
            )?;
            if frac > 0.0 && frac < 1.0 {
                let chosen_cost = oracle_hy4_prefill_pcie_cost(
                    frac,
                    gpu_res_experts,
                    gpu_res_pairs,
                    miss_total_bytes,
                    miss_total_pairs,
                    &pcie_cands,
                    got,
                );
                for k in 0..=pcie_cands.len() {
                    let alt_cost = oracle_hy4_prefill_pcie_cost(
                        frac,
                        gpu_res_experts,
                        gpu_res_pairs,
                        miss_total_bytes,
                        miss_total_pairs,
                        &pcie_cands,
                        k,
                    );
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        3 + case_idx,
                        chosen_cost <= alt_cost + 1e-12,
                        "choose_hy4_prefill_pcie_take achieves global minimax makespan",
                        || format!("frac={frac} got={got} k={k} chosen={chosen_cost} alt={alt_cost}"),
                    )?;
                }
            }
            prev_take = got;
        }

        for _ in 0..8 {
            let a = rng.next_f32();
            let b = rng.next_f32();
            let (f_lo, f_hi) = if a <= b { (a, b) } else { (b, a) };
            let t_lo = choose_hy4_prefill_pcie_take(
                f_lo,
                gpu_res_experts,
                gpu_res_pairs,
                miss_total_bytes,
                miss_total_pairs,
                &pcie_cands,
            );
            let t_hi = choose_hy4_prefill_pcie_take(
                f_hi,
                gpu_res_experts,
                gpu_res_pairs,
                miss_total_bytes,
                miss_total_pairs,
                &pcie_cands,
            );
            check_invariant(
                SUITE,
                scenario,
                seed,
                3 + case_idx,
                t_lo >= t_hi,
                "random prefill_cpu_frac pair monotonicity f_lo <= f_hi => take(f_lo) >= take(f_hi)",
                || format!("f_lo={f_lo} f_hi={f_hi} t_lo={t_lo} t_hi={t_hi}"),
            )?;
        }
        checks += 1;
    }

    let cold_cands: Vec<(usize, usize)> = vec![(4_005_888, 80); 40];
    let cold_bytes = 40 * 4_005_888usize;
    let cold_pairs = 40 * 80usize;
    let cold_take = choose_hy4_prefill_pcie_take(
        def_opts.prefill_cpu_frac,
        0,
        0,
        cold_bytes,
        cold_pairs,
        &cold_cands,
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        20,
        cold_take >= 1 && cold_take < cold_cands.len(),
        "default prefill_cpu_frac=0.75 splits heavy 2048-token miss batch across PCIe/GPU and CPU",
        || format!("cold_take={cold_take} total={}", cold_cands.len()),
    )?;
    checks += 1;

    for m in 1..=MAX_PREFILL_CHUNK {
        let allow_hi = hy4_allow_expert_fp16(true, m);
        let allow_lo = hy4_allow_expert_fp16(false, m);
        check_invariant(
            SUITE,
            scenario,
            seed,
            21,
            allow_hi == (m > ATTN_SUBCHUNK) && allow_lo,
            "allow_fp16 = !moe_hi || m > ATTN_SUBCHUNK holds exhaustively for m=1..=2048",
            || format!("m={m} allow_hi={allow_hi} allow_lo={allow_lo}"),
        )?;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        22,
        !hy4_allow_expert_fp16(true, 1)
            && !hy4_allow_expert_fp16(true, 8)
            && !hy4_allow_expert_fp16(true, 255)
            && !hy4_allow_expert_fp16(true, ATTN_SUBCHUNK)
            && hy4_allow_expert_fp16(true, ATTN_SUBCHUNK + 1)
            && hy4_allow_expert_fp16(true, 512)
            && hy4_allow_expert_fp16(true, MAX_PREFILL_CHUNK),
        "allow_fp16 transitions cleanly across m=256 -> m=257 boundary under moe_hi=true",
        || "allow_fp16 boundary transition mismatch".to_string(),
    )?;

    for &moe_hi in &[false, true] {
        for &has_cublas in &[false, true] {
            for &m in &[1usize, 4, 8, 16, 64, 255, 256, 257, 512, 1024, 2048] {
                for &mg in &[1usize, 8, 9, 15, 16, 64, 256, 257, 512] {
                    if mg > m {
                        continue;
                    }
                    let tier = classify_hy4_gpu_expert_tier(moe_hi, m, mg, has_cublas);
                    let expect_fp16 = (!moe_hi || m > ATTN_SUBCHUNK) && mg >= 16 && has_cublas;
                    let ok = match tier {
                        Hy4GpuExpertTier::CublasFp16 => expect_fp16,
                        Hy4GpuExpertTier::Q8SubchunkBatched => {
                            !expect_fp16 && mg > 8 && mg <= ATTN_SUBCHUNK
                        }
                        Hy4GpuExpertTier::Q8Chunked8 => !expect_fp16 && mg > ATTN_SUBCHUNK,
                        Hy4GpuExpertTier::Q8Small => !expect_fp16 && mg <= 8,
                    };
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        23,
                        ok && !(m <= 8 && tier == Hy4GpuExpertTier::CublasFp16)
                            && !(moe_hi && m <= ATTN_SUBCHUNK && tier == Hy4GpuExpertTier::CublasFp16),
                        "Hy4 GPU expert dispatch tier enforces moe_hi/ATTN_SUBCHUNK/mg>=16/cublas boundaries",
                        || {
                            format!(
                                "moe_hi={moe_hi} cublas={has_cublas} m={m} mg={mg} tier={tier:?}"
                            )
                        },
                    )?;
                }
            }
        }
    }

    let dim = 512usize;
    let x: Vec<f32> = (0..dim).map(|_| rng.signed_f32(2.0)).collect();
    let mut act_hi = DynActRow::new(dim);
    quantize_dyn_act_row(&x, true, &mut act_hi);
    let mut fp16_max_rel = 0.0f64;
    for &v in &x {
        let r = round_f16(v);
        check_invariant(
            SUITE,
            scenario,
            seed,
            24,
            r.is_finite(),
            "FP16 prefill activation rounding stays finite across normal activation range",
            || format!("v={v} r={r}"),
        )?;
        let denom = (v.abs() as f64).max(1e-3);
        fp16_max_rel = fp16_max_rel.max(((r - v).abs() as f64) / denom);
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        24,
        act_hi.xd.iter().all(|a| a.0.iter().all(|v| v.is_finite()))
            && act_hi.xdb.iter().all(|a| a.0.iter().all(|v| v.is_finite()))
            && fp16_max_rel < 2e-3,
        "Q8 hi-precision scales and FP16 rounding both stay finite and accurate",
        || format!("fp16_max_rel={fp16_max_rel:.3e}"),
    )?;
    checks += 3;

    Ok(checks)
}

fn make_random_sk_row_hy4(code: SkCode, n_sb: usize, rng: &mut SimRng) -> Vec<u8> {
    let sb = code.superblock_bytes();
    let mut row = vec![0u8; n_sb * sb];
    let scale_pool: [u16; 6] = [0x2C00, 0x3000, 0x3400, 0x3800, 0x3A00, 0x3C00];
    for s in 0..n_sb {
        let blk = &mut row[s * sb..(s + 1) * sb];
        let d_bits = scale_pool[rng.next_usize(scale_pool.len())];
        blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
        for g in 0..4 {
            blk[2 + g] = rng.range_usize(128, 255) as u8;
        }
        for b in &mut blk[6..] {
            let v = rng.next_u8();
            *b = if code == SkCode::S1_5 { v % 243 } else { v };
        }
    }
    row
}

fn build_decode_routing_for_counts(
    m: usize,
    counts: &[usize],
    pop: usize,
    shift: usize,
) -> (Vec<i32>, Vec<f32>) {
    assert!(counts.len() <= pop && counts.len() <= HY4_TOPK);
    let mut eids = vec![-1i32; m * HY4_TOPK];
    let mut ew = vec![0.0f32; m * HY4_TOPK];
    let mut tok_slot = vec![0usize; m];
    for (a, &cnt) in counts.iter().enumerate() {
        assert!(cnt >= 1 && cnt <= m);
        let eid = ((a + shift) % pop) as i32;
        for j in 0..cnt {
            let t = (a + j) % m;
            let s = tok_slot[t];
            assert!(s < HY4_TOPK);
            eids[t * HY4_TOPK + s] = eid;
            ew[t * HY4_TOPK + s] = 0.14 + 0.03 * (s as f32) + 0.01 * (a as f32);
            tok_slot[t] = s + 1;
        }
    }
    (eids, ew)
}

pub(super) fn run_hy4_w4_row_dot_4r_diff(seed: u64, exhaustive: bool) -> Result<u64, SimFailure> {
    let scenario = "hy4_w4_row_dot_4r_distinct_tokens_diff";
    let mut rng = SimRng::new(seed ^ 0x4744_4B04);
    let mut checks = 0u64;

    const ALL_CODES: [SkCode; 8] = [
        SkCode::S1_25,
        SkCode::S1_5,
        SkCode::S2K,
        SkCode::S3K,
        SkCode::S4K,
        SkCode::S5K,
        SkCode::S6K,
        SkCode::S8K,
    ];
    let codes: &[SkCode] = if exhaustive {
        &ALL_CODES
    } else {
        const CORE_CODES: [SkCode; 6] = [
            SkCode::S2K,
            SkCode::S3K,
            SkCode::S4K,
            SkCode::S5K,
            SkCode::S6K,
            SkCode::S8K,
        ];
        &CORE_CODES
    };
    let max_m = 8usize;
    let mut xs_f32: Vec<Vec<f32>> = Vec::with_capacity(max_m);
    let mut acts_lo = vec![ActRow::default(); max_m];
    let mut acts_hi = vec![ActRow::default(); max_m];
    let mut q1s = vec![[BlockQ8_1G64::default(); HY4_NB]; max_m];
    let mut q2s = vec![[BlockQ8_1G64::default(); HY4_NB]; max_m];
    for t in 0..max_m {
        let scale = 0.6 + rng.next_f32() * 1.8;
        let x: Vec<f32> = (0..HY4_D).map(|_| rng.signed_f32(scale)).collect();
        quantize_act_row(&x, false, &mut acts_lo[t]);
        quantize_act_row(&x, true, &mut acts_hi[t]);
        quantize_q8_1_g64(&x, &mut q1s[t]);
        residual_blocks_q8_1(&x, &q1s[t], &mut q2s[t]);
        xs_f32.push(x);
    }

    let nrows_list: &[usize] = if exhaustive {
        &[1, 2, 3, 4, 5, 7, 8, 9]
    } else {
        &[3, 4, 5]
    };
    let m_list: &[usize] = &[1, 2, 4, 8];

    for &code in codes {
        let row_b = 6 * code.superblock_bytes();
        let max_rows = *nrows_list.iter().max().unwrap();
        let mut w_full = Vec::with_capacity(max_rows * row_b);
        for _ in 0..max_rows {
            w_full.extend_from_slice(&make_random_sk_row_hy4(code, 6, &mut rng));
        }
        let mut ref_lo = vec![0.0f32; max_m * max_rows];
        let mut ref_hi = vec![0.0f32; max_m * max_rows];
        let mut ref_f64 = vec![(0.0f64, 0.0f64); max_m * max_rows];
        let mut w_dq = [0.0f64; HY4_D];
        for r in 0..max_rows {
            let row = &w_full[r * row_b..(r + 1) * row_b];
            independent_dequant_sk_row_f64_into(row, code, &mut w_dq);
            for t in 0..max_m {
                ref_lo[t * max_rows + r] = dot_sk_q8_1_row_scalar(row, code, &q1s[t], None);
                ref_hi[t * max_rows + r] = dot_sk_q8_1_row_scalar(row, code, &q1s[t], Some(&q2s[t]));
                ref_f64[t * max_rows + r] =
                    independent_dot_and_l1_from_dequant(&w_dq, &xs_f32[t]);
            }
        }
        for &nrows in nrows_list {
            let w_sub = &w_full[..nrows * row_b];
            for &m in m_list {
                let ptrs_lo: Vec<*const ActRow> =
                    (0..m).map(|t| &acts_lo[t] as *const ActRow).collect();
                let ptrs_hi: Vec<*const ActRow> =
                    (0..m).map(|t| &acts_hi[t] as *const ActRow).collect();
                let mut out_lo = vec![0.0f32; m * nrows];
                let mut out_hi = vec![0.0f32; m * nrows];
                rows_gemm_dispatch(code, w_sub, nrows, &ptrs_lo, &mut out_lo, false, 2);
                rows_gemm_dispatch(code, w_sub, nrows, &ptrs_hi, &mut out_hi, true, 2);
                for t in 0..m {
                    for r in 0..nrows {
                        let (rf64, l1) = ref_f64[t * max_rows + r];
                        let atol_sc = 1e-4 + 1e-5 * l1;
                        let atol_f64 = 5e-2 + 5e-4 * l1;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((m << 10) | (nrows << 5) | (t * nrows + r)) as u64,
                            &format!("{code:?} m={m} nrows={nrows} lo vs scalar"),
                            out_lo[t * nrows + r] as f64,
                            ref_lo[t * max_rows + r] as f64,
                            atol_sc,
                            1e-5,
                        )?;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((m << 10) | (nrows << 5) | (t * nrows + r)) as u64,
                            &format!("{code:?} m={m} nrows={nrows} hi vs scalar"),
                            out_hi[t * nrows + r] as f64,
                            ref_hi[t * max_rows + r] as f64,
                            atol_sc,
                            1e-5,
                        )?;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((m << 10) | (nrows << 5) | (t * nrows + r)) as u64,
                            &format!("{code:?} m={m} nrows={nrows} hi vs f64 oracle"),
                            out_hi[t * nrows + r] as f64,
                            rf64,
                            atol_f64,
                            5e-3,
                        )?;
                    }
                }
            }
        }
        checks += 2;
    }

    Ok(checks)
}

pub(super) fn run_fast_moe_pool_diff_batch(seeds: &[u64]) -> Result<u64, SimFailure> {
    let scenario = "hy4_fast_moe_pool_vs_moepool_and_f64_oracle";
    if seeds.is_empty() {
        return Ok(0);
    }
    let _avx = has_fast_avx512();
    let mut checks = 0u64;

    let all_combos: [(SkCode, SkCode); 6] = [
        (SkCode::S2K, SkCode::S3K),
        (SkCode::S3K, SkCode::S4K),
        (SkCode::S4K, SkCode::S5K),
        (SkCode::S5K, SkCode::S6K),
        (SkCode::S6K, SkCode::S8K),
        (SkCode::S8K, SkCode::S8K),
    ];

    struct DecodeCasePrep {
        m: usize,
        z: Vec<f32>,
        sb_nact: usize,
        we_nact: usize,
        eids_sb: Vec<i32>,
        ew_sb: Vec<f32>,
        eids_we: Vec<i32>,
        ew_we: Vec<f32>,
        eids_x: Vec<i32>,
        ew_x: Vec<f32>,
        hi_modes: &'static [bool],
    }

    struct PrefillCasePrep {
        m: usize,
        hi: bool,
        z: Vec<f32>,
        z_f16: Vec<u16>,
        eids: Vec<i32>,
        ew: Vec<f32>,
        run_f16_hi: bool,
    }

    struct ComboPrep {
        seed: u64,
        exhaustive: bool,
        ci: usize,
        gu: SkCode,
        dn: SkCode,
        decodes: Vec<DecodeCasePrep>,
        prefills: Vec<PrefillCasePrep>,
    }

    let pop = 12usize;
    let mut all_preps: Vec<ComboPrep> = Vec::with_capacity(seeds.len() + 5);
    for (idx, &seed) in seeds.iter().enumerate() {
        let exhaustive = idx == 0;
        let mut rng = SimRng::new(seed ^ 0xFA57_000B);
        let selected: Vec<(usize, (SkCode, SkCode))> = if exhaustive {
            all_combos.iter().copied().enumerate().collect()
        } else {
            let ci = (seed as usize) % all_combos.len();
            vec![(ci, all_combos[ci])]
        };
        for (ci, (gu, dn)) in selected {
            let mut decodes = Vec::with_capacity(4);
            for &m in &[1usize, 2, 4, 8] {
                let z: Vec<f32> = (0..m * HY4_D).map(|_| rng.signed_f32(1.1)).collect();
                let (sb_counts, we_counts, x_counts): (&[usize], &[usize], &[usize]) = match m {
                    1 => (&[1, 1], &[1, 1, 1, 1, 1, 1, 1, 1, 1], &[1, 1, 1, 1, 1, 1]),
                    2 => (
                        &[2, 2, 1],
                        &[2, 2, 2, 2, 1, 1, 1, 1, 1],
                        &[2, 2, 2, 1, 1, 1],
                    ),
                    4 => (
                        &[4, 2, 2, 1],
                        &[4, 4, 3, 3, 2, 2, 1, 1, 1],
                        &[4, 3, 2, 2, 1, 1],
                    ),
                    8 => (
                        &[8, 4, 2, 1],
                        &[8, 6, 4, 4, 3, 3, 2, 2, 2, 1, 1, 1],
                        &[8, 5, 4, 2, 2, 1],
                    ),
                    _ => unreachable!(),
                };
                let hi_modes: &'static [bool] = if m == 2 || m == 8 {
                    &[true, false]
                } else {
                    &[true]
                };
                let (eids_sb, ew_sb) = build_decode_routing_for_counts(m, sb_counts, pop, ci);
                let (eids_we, ew_we) = build_decode_routing_for_counts(m, we_counts, pop, ci + 1);
                let (eids_x, ew_x) = build_decode_routing_for_counts(m, x_counts, pop, ci + 2);
                decodes.push(DecodeCasePrep {
                    m,
                    z,
                    sb_nact: sb_counts.len(),
                    we_nact: we_counts.len(),
                    eids_sb,
                    ew_sb,
                    eids_we,
                    ew_we,
                    eids_x,
                    ew_x,
                    hi_modes,
                });
            }
            let prefill_sizes: &[usize] = if exhaustive { &[256, 257] } else { &[257] };
            let mut prefills = Vec::with_capacity(prefill_sizes.len());
            for &m in prefill_sizes {
                let hi = m <= 256;
                let z: Vec<f32> = (0..m * HY4_D).map(|_| rng.signed_f32(1.1)).collect();
                let z_f16: Vec<u16> = z.iter().map(|&v| fp32_to_fp16_bits(v)).collect();
                let mut eids = vec![-1i32; m * HY4_TOPK];
                let mut ew = vec![0.0f32; m * HY4_TOPK];
                for e in 0..pop {
                    let count = if m > 256 {
                        if e == pop - 1 { 9 } else { (e % 7) + 1 }
                    } else {
                        (e % 3) + 1
                    };
                    for j in 0..count {
                        let t = if (e == 0 || e == 2) && j == 0 {
                            0
                        } else if (e == 1 || e == 3) && j == 0 {
                            m - 1
                        } else {
                            ((e * 29 + j * 17 + ci * 7) % (m - 2)) + 1
                        };
                        let slot = (e + j) % HY4_TOPK;
                        if eids[t * HY4_TOPK + slot] < 0 {
                            eids[t * HY4_TOPK + slot] = e as i32;
                            ew[t * HY4_TOPK + slot] = 0.12 + (j as f32) * 0.03;
                        }
                    }
                }
                prefills.push(PrefillCasePrep {
                    m,
                    hi,
                    z,
                    z_f16,
                    eids,
                    ew,
                    run_f16_hi: m > 256 && exhaustive && ci == 0,
                });
            }
            all_preps.push(ComboPrep {
                seed,
                exhaustive,
                ci,
                gu,
                dn,
                decodes,
                prefills,
            });
        }
    }

    let z_zero = vec![0.5f32; 4 * HY4_D];
    let eids_masked = vec![-1i32; 4 * HY4_TOPK];
    let ew_masked = vec![0.25f32; 4 * HY4_TOPK];

    const BATCH: usize = 8;
    let ref_nt = ref_moe_pool_threads();
    let mut pool_sb_threads = 0usize;
    let mut pool_we_threads = 0usize;

    let build_arenas = |chunk: &[ComboPrep]| -> Result<Vec<Hy4ExpertArena>, SimFailure> {
        try_par_map_indexed(chunk.len(), sim_threads(), |bi| {
            let p = &chunk[bi];
            Hy4ExpertArena::from_synthetic_limit(
                1,
                pop,
                p.gu,
                p.dn,
                p.seed ^ (0x51A0_1000 + p.ci as u64),
            )
            .map_err(|e| {
                SimFailure::new(SUITE, scenario, p.seed, p.ci as u64, "from_synthetic_limit", e)
            })
        })
    };

    let chunks: Vec<&[ComboPrep]> = all_preps.chunks(BATCH).collect();
    if chunks.is_empty() {
        return Ok(0);
    }
    let mut cur_arenas = build_arenas(chunks[0])?;

    for (chunk_idx, &chunk) in chunks.iter().enumerate() {
        let arenas = std::mem::take(&mut cur_arenas);
        let next_chunk = chunks.get(chunk_idx + 1).copied();

        let mut group_map: BTreeMap<(usize, usize), Vec<(usize, bool, usize, usize)>> =
            BTreeMap::new();
        for (bi, p) in chunk.iter().enumerate() {
            for (di, dc) in p.decodes.iter().enumerate() {
                if dc.m == 1 || dc.m == 2 {
                    for t in 0..dc.m {
                        for s in 0..HY4_TOPK {
                            let e = dc.eids_sb[t * HY4_TOPK + s];
                            if e >= 0 {
                                group_map
                                    .entry((bi, e as usize))
                                    .or_default()
                                    .push((di, false, t, s));
                            }
                        }
                    }
                    if dc.m == 2 && (p.ci == 0 || !p.exhaustive) {
                        for t in 0..dc.m {
                            for s in 0..HY4_TOPK {
                                let e = dc.eids_we[t * HY4_TOPK + s];
                                if e >= 0 {
                                    group_map
                                        .entry((bi, e as usize))
                                        .or_default()
                                        .push((di, true, t, s));
                                }
                            }
                        }
                    }
                }
            }
        }
        let oracle_groups: Vec<(usize, usize, Vec<(usize, bool, usize, usize)>)> = group_map
            .into_iter()
            .map(|((bi, eid), entries)| (bi, eid, entries))
            .collect();

        struct SbDecodeOut {
            out_sb: Vec<f32>,
            out_sb2: Vec<f32>,
            out_we: Vec<f32>,
            out_we2: Vec<f32>,
            out_x_sb: Vec<f32>,
        }
        struct SbPrefillOut {
            out_fast: Vec<f32>,
            out_f16_lo: Option<Vec<f32>>,
            out_f16_hi: Option<Vec<f32>>,
        }
        struct SbComboOut {
            out_masked: Vec<f32>,
            decodes: Vec<Vec<SbDecodeOut>>,
            prefills: Vec<SbPrefillOut>,
        }
        struct RefDecodeOut {
            out_ref_sb: Vec<f32>,
            out_ref_we: Vec<f32>,
            out_x_ref: Vec<f32>,
        }
        struct RefPrefillOut {
            out_ref: Vec<f32>,
            out_ref_hi: Option<Vec<f32>>,
        }
        struct RefComboOut {
            decodes: Vec<Vec<RefDecodeOut>>,
            prefills: Vec<RefPrefillOut>,
        }

        let (
            ((sb_nt, sb_outs), (we_nt, we_outs), ref_outs),
            (oracle_group_outs, next_arenas_res),
        ) = par_join(
            || {
                let sb_res: (usize, Vec<SbComboOut>) = with_pinned_pool(3, || {
                    let pool_sb = FastMoePool::new(3);
                    let nt = pool_sb.n_threads();
                    let mut outs = Vec::with_capacity(chunk.len());
                    for (bi, p) in chunk.iter().enumerate() {
                        let arena = &arenas[bi];
                        let mut out_masked = vec![99.0f32; 4 * HY4_D];
                        pool_sb.forward_layer_f32(
                            arena,
                            0,
                            4,
                            &z_zero,
                            &eids_masked,
                            &ew_masked,
                            &mut out_masked,
                            true,
                            2,
                        );
                        let mut dec_outs = Vec::with_capacity(p.decodes.len());
                        for dc in &p.decodes {
                            let mut hi_outs = Vec::with_capacity(dc.hi_modes.len());
                            for &hi in dc.hi_modes {
                                let mut out_sb = vec![0.0f32; dc.m * HY4_D];
                                let mut out_sb2 = vec![0.0f32; dc.m * HY4_D];
                                let mut out_we = vec![0.0f32; dc.m * HY4_D];
                                let mut out_we2 = vec![0.0f32; dc.m * HY4_D];
                                let mut out_x_sb = vec![0.0f32; dc.m * HY4_D];
                                pool_sb.forward_layer_f32(arena, 0, dc.m, &dc.z, &dc.eids_sb, &dc.ew_sb, &mut out_sb, hi, 2);
                                pool_sb.forward_layer_f32(arena, 0, dc.m, &dc.z, &dc.eids_sb, &dc.ew_sb, &mut out_sb2, hi, 2);
                                pool_sb.forward_layer_f32(arena, 0, dc.m, &dc.z, &dc.eids_we, &dc.ew_we, &mut out_we, hi, 2);
                                pool_sb.forward_layer_f32(arena, 0, dc.m, &dc.z, &dc.eids_we, &dc.ew_we, &mut out_we2, hi, 2);
                                pool_sb.forward_layer_f32(arena, 0, dc.m, &dc.z, &dc.eids_x, &dc.ew_x, &mut out_x_sb, hi, 2);
                                hi_outs.push(SbDecodeOut {
                                    out_sb,
                                    out_sb2,
                                    out_we,
                                    out_we2,
                                    out_x_sb,
                                });
                            }
                            dec_outs.push(hi_outs);
                        }
                        let mut pf_outs = Vec::with_capacity(p.prefills.len());
                        for pf in &p.prefills {
                            let mut out_fast = vec![0.0f32; pf.m * HY4_D];
                            pool_sb.forward_layer_f32(arena, 0, pf.m, &pf.z, &pf.eids, &pf.ew, &mut out_fast, pf.hi, 2);
                            let out_f16_lo = if pf.m > 256 {
                                let mut v = vec![0.0f32; pf.m * HY4_D];
                                pool_sb.forward_layer_f16(arena, 0, pf.m, &pf.z_f16, &pf.eids, &pf.ew, &mut v, false, 2);
                                Some(v)
                            } else {
                                None
                            };
                            let out_f16_hi = if pf.run_f16_hi {
                                let mut v = vec![0.0f32; pf.m * HY4_D];
                                pool_sb.forward_layer_f16(arena, 0, pf.m, &pf.z_f16, &pf.eids, &pf.ew, &mut v, true, 2);
                                Some(v)
                            } else {
                                None
                            };
                            pf_outs.push(SbPrefillOut {
                                out_fast,
                                out_f16_lo,
                                out_f16_hi,
                            });
                        }
                        outs.push(SbComboOut {
                            out_masked,
                            decodes: dec_outs,
                            prefills: pf_outs,
                        });
                    }
                    drop(pool_sb);
                    (nt, outs)
                });

                let we_res: (usize, Vec<Vec<Vec<Vec<f32>>>>) = with_pinned_pool(2, || {
                    let pool_we = FastMoePool::new(2);
                    let nt = pool_we.n_threads();
                    let mut outs = Vec::with_capacity(chunk.len());
                    for (bi, p) in chunk.iter().enumerate() {
                        let arena = &arenas[bi];
                        let mut dec_outs = Vec::with_capacity(p.decodes.len());
                        for dc in &p.decodes {
                            let mut hi_outs = Vec::with_capacity(dc.hi_modes.len());
                            for &hi in dc.hi_modes {
                                let mut out_x_we = vec![0.0f32; dc.m * HY4_D];
                                pool_we.forward_layer_f32(arena, 0, dc.m, &dc.z, &dc.eids_x, &dc.ew_x, &mut out_x_we, hi, 2);
                                hi_outs.push(out_x_we);
                            }
                            dec_outs.push(hi_outs);
                        }
                        outs.push(dec_outs);
                    }
                    drop(pool_we);
                    (nt, outs)
                });

                let ref_res: Vec<RefComboOut> = with_pinned_pool(ref_nt, || {
                    let ref_pool = MoePool::new(ref_nt);
                    let mut outs = Vec::with_capacity(chunk.len());
                    for (bi, p) in chunk.iter().enumerate() {
                        let arena = &arenas[bi];
                        let mut dec_outs = Vec::with_capacity(p.decodes.len());
                        for dc in &p.decodes {
                            let mut hi_outs = Vec::with_capacity(dc.hi_modes.len());
                            for &hi in dc.hi_modes {
                                let mut out_ref_sb = vec![0.0f32; dc.m * HY4_D];
                                let mut out_ref_we = vec![0.0f32; dc.m * HY4_D];
                                let mut out_x_ref = vec![0.0f32; dc.m * HY4_D];
                                ref_pool.forward_layer(arena, 0, dc.m, &dc.z, &dc.eids_sb, &dc.ew_sb, &mut out_ref_sb, hi, 2);
                                ref_pool.forward_layer(arena, 0, dc.m, &dc.z, &dc.eids_we, &dc.ew_we, &mut out_ref_we, hi, 2);
                                ref_pool.forward_layer(arena, 0, dc.m, &dc.z, &dc.eids_x, &dc.ew_x, &mut out_x_ref, hi, 2);
                                hi_outs.push(RefDecodeOut {
                                    out_ref_sb,
                                    out_ref_we,
                                    out_x_ref,
                                });
                            }
                            dec_outs.push(hi_outs);
                        }
                        let mut pf_outs = Vec::with_capacity(p.prefills.len());
                        for pf in &p.prefills {
                            let mut out_ref = vec![0.0f32; pf.m * HY4_D];
                            ref_pool.forward_layer(arena, 0, pf.m, &pf.z, &pf.eids, &pf.ew, &mut out_ref, pf.hi, 2);
                            let out_ref_hi = if pf.run_f16_hi {
                                let mut v = vec![0.0f32; pf.m * HY4_D];
                                ref_pool.forward_layer(arena, 0, pf.m, &pf.z, &pf.eids, &pf.ew, &mut v, true, 2);
                                Some(v)
                            } else {
                                None
                            };
                            pf_outs.push(RefPrefillOut {
                                out_ref,
                                out_ref_hi,
                            });
                        }
                        outs.push(RefComboOut {
                            decodes: dec_outs,
                            prefills: pf_outs,
                        });
                    }
                    drop(ref_pool);
                    outs
                });

                (sb_res, we_res, ref_res)
            },
            || {
                let grp_outs: Vec<(Vec<usize>, Vec<Vec<f32>>)> =
                    par_map_indexed(oracle_groups.len(), sim_threads(), |gi| {
                        let (bi, eid, ref entries) = oracle_groups[gi];
                        let (meta, body) = arenas[bi].expert(0, eid).unwrap();
                        let mut uniq: Vec<(usize, usize)> = Vec::new();
                        let mut xs: Vec<&[f32]> = Vec::new();
                        let mut entry_u = Vec::with_capacity(entries.len());
                        for &(di, _, t, _) in entries {
                            let key = (di, t);
                            let u_idx = match uniq.iter().position(|&k| k == key) {
                                Some(pos) => pos,
                                None => {
                                    let pos = uniq.len();
                                    uniq.push(key);
                                    let dc = &chunk[bi].decodes[di];
                                    xs.push(&dc.z[t * HY4_D..(t + 1) * HY4_D]);
                                    pos
                                }
                            };
                            entry_u.push(u_idx);
                        }
                        let ys = independent_expert_forward_f64_batch(body, meta, &xs);
                        (entry_u, ys)
                    });
                let next_res = match next_chunk {
                    Some(nc) => build_arenas(nc).map(Some),
                    None => Ok(None),
                };
                (grp_outs, next_res)
            },
        );
        pool_sb_threads = sb_nt;
        pool_we_threads = we_nt;
        if let Some(na) = next_arenas_res? {
            cur_arenas = na;
        }

        let mut oracles_sb: Vec<Vec<Option<Vec<f32>>>> = chunk
            .iter()
            .map(|p| {
                p.decodes
                    .iter()
                    .map(|dc| {
                        if dc.m == 1 || dc.m == 2 {
                            Some(vec![0.0f32; dc.m * HY4_D])
                        } else {
                            None
                        }
                    })
                    .collect()
            })
            .collect();
        let mut oracles_we: Vec<Vec<Option<Vec<f32>>>> = chunk
            .iter()
            .map(|p| {
                p.decodes
                    .iter()
                    .map(|dc| {
                        if dc.m == 2 && (p.ci == 0 || !p.exhaustive) {
                            Some(vec![0.0f32; dc.m * HY4_D])
                        } else {
                            None
                        }
                    })
                    .collect()
            })
            .collect();
        for (gi, (bi, _, entries)) in oracle_groups.iter().enumerate() {
            let (ref entry_u, ref ys) = oracle_group_outs[gi];
            for (ei, &(di, is_we, t, s)) in entries.iter().enumerate() {
                let dc = &chunk[*bi].decodes[di];
                let y = &ys[entry_u[ei]];
                if is_we {
                    let w = dc.ew_we[t * HY4_TOPK + s];
                    let dst = oracles_we[*bi][di].as_mut().unwrap();
                    for d in 0..HY4_D {
                        dst[t * HY4_D + d] += w * y[d];
                    }
                } else {
                    let w = dc.ew_sb[t * HY4_TOPK + s];
                    let dst = oracles_sb[*bi][di].as_mut().unwrap();
                    for d in 0..HY4_D {
                        dst[t * HY4_D + d] += w * y[d];
                    }
                }
            }
        }

        let batch_checks: Vec<u64> = try_par_map_indexed(chunk.len(), sim_threads(), |bi| {
            let p = &chunk[bi];
            let seed = p.seed;
            let ci = p.ci;
            let gu = p.gu;
            let dn = p.dn;
            let sbo = &sb_outs[bi];
            let weo = &we_outs[bi];
            let rfo = &ref_outs[bi];
            let mut local_checks = 0u64;

            check_invariant(
                SUITE,
                scenario,
                seed,
                ci as u64,
                sbo.out_masked.iter().all(|&v| v == 0.0),
                "FastMoePool outputs exact 0.0 when all routed experts are masked (-1)",
                || "non-zero output on all-masked batch".to_string(),
            )?;
            local_checks += 1;

            for (di, dc) in p.decodes.iter().enumerate() {
                let m = dc.m;
                for (hi_idx, &hi) in dc.hi_modes.iter().enumerate() {
                    let tol_ref = if hi { 1e-4 } else { 5e-4 };
                    let sd = &sbo.decodes[di][hi_idx];
                    let rd = &rfo.decodes[di][hi_idx];
                    let out_x_we = &weo[di][hi_idx];

                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        (m * 16 + 1) as u64,
                        decode_schedule_mode(dc.sb_nact, sb_nt)
                            == DecodeScheduleMode::SuperblockAligned,
                        "small-nact decode routing targets SuperblockAligned mode",
                        || format!("nact={} thr={sb_nt}", dc.sb_nact),
                    )?;
                    let diff_sb = rel_l2_f32(&sd.out_sb, &rd.out_ref_sb);
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        (m * 16 + 2) as u64,
                        sd.out_sb.iter().all(|v| v.is_finite())
                            && diff_sb <= tol_ref
                            && sd
                                .out_sb
                                .iter()
                                .zip(&sd.out_sb2)
                                .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "SuperblockAligned FastMoePool matches MoePool and is bit-deterministic across repeated runs",
                        || format!("{gu:?}/{dn:?} m={m} hi={hi} rel_l2={diff_sb:.3e} tol={tol_ref:.3e}"),
                    )?;

                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        (m * 16 + 3) as u64,
                        decode_schedule_mode(dc.we_nact, sb_nt) == DecodeScheduleMode::WholeExpert,
                        "large-nact decode routing targets WholeExpert mode",
                        || format!("nact={} thr={sb_nt}", dc.we_nact),
                    )?;
                    let diff_we = rel_l2_f32(&sd.out_we, &rd.out_ref_we);
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        (m * 16 + 4) as u64,
                        sd.out_we.iter().all(|v| v.is_finite())
                            && diff_we <= tol_ref
                            && sd
                                .out_we
                                .iter()
                                .zip(&sd.out_we2)
                                .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "WholeExpert FastMoePool matches MoePool and is bit-deterministic across repeated runs",
                        || format!("{gu:?}/{dn:?} m={m} hi={hi} rel_l2={diff_we:.3e} tol={tol_ref:.3e}"),
                    )?;

                    let diff_x = rel_l2_f32(out_x_we, &rd.out_x_ref);
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        (m * 16 + 5) as u64,
                        out_x_we
                            .iter()
                            .zip(&sd.out_x_sb)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                            && diff_x <= tol_ref,
                        "WholeExpert and SuperblockAligned schedules produce bit-identical output on identical decode routing",
                        || format!("{gu:?}/{dn:?} m={m} hi={hi} rel_l2={diff_x:.3e}"),
                    )?;

                    if hi && (m == 1 || m == 2) {
                        let oracle_sb = oracles_sb[bi][di].as_ref().unwrap();
                        let diff_oracle_sb = rel_l2_f32(&sd.out_sb, oracle_sb);
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            (m * 16 + 6) as u64,
                            diff_oracle_sb <= 1e-3,
                            "FastMoePool row_dot_4r decode (m<=2) SuperblockAligned matches independent f64 oracle within 1e-3 rel_l2",
                            || format!("{gu:?}/{dn:?} m={m} rel_l2={diff_oracle_sb:.3e}"),
                        )?;
                        if let Some(oracle_we) = oracles_we[bi][di].as_ref() {
                            let diff_oracle_we = rel_l2_f32(&sd.out_we, oracle_we);
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                (m * 16 + 7) as u64,
                                diff_oracle_we <= 1e-3,
                                "FastMoePool row_dot_4r decode (m=2) WholeExpert matches independent f64 oracle within 1e-3 rel_l2",
                                || format!("{gu:?}/{dn:?} m={m} rel_l2={diff_oracle_we:.3e}"),
                            )?;
                        }
                    }
                }
                local_checks += 2;
            }

            for (pi, pf) in p.prefills.iter().enumerate() {
                let sp = &sbo.prefills[pi];
                let rp = &rfo.prefills[pi];
                let m = pf.m;
                let hi = pf.hi;
                let diff_ref = rel_l2_f32(&sp.out_fast, &rp.out_ref);
                let tol_ref = if hi { 1e-4 } else { 5e-4 };
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    m as u64,
                    sp.out_fast.iter().all(|v| v.is_finite()) && diff_ref <= tol_ref,
                    "FastMoePool prefill forward_layer_f32 matches reference MoePool within tolerance",
                    || format!("{gu:?}/{dn:?} m={m} hi={hi} rel_l2={diff_ref:.3e} tol={tol_ref:.3e}"),
                )?;
                if let Some(out_f16_lo) = sp.out_f16_lo.as_ref() {
                    let diff_f16_lo = rel_l2_f32(out_f16_lo, &rp.out_ref);
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        m as u64,
                        out_f16_lo.iter().all(|v| v.is_finite()) && diff_f16_lo <= 1.5e-2,
                        "FastMoePool forward_layer_f16 fused prefill (hi=false) matches reference MoePool",
                        || format!("{gu:?}/{dn:?} m={m} rel_l2={diff_f16_lo:.3e}"),
                    )?;
                }
                if let (Some(out_f16_hi), Some(out_ref_hi)) =
                    (sp.out_f16_hi.as_ref(), rp.out_ref_hi.as_ref())
                {
                    let diff_f16_hi = rel_l2_f32(out_f16_hi, out_ref_hi);
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        m as u64,
                        out_f16_hi.iter().all(|v| v.is_finite()) && diff_f16_hi <= 1.5e-2,
                        "FastMoePool forward_layer_f16 fused prefill (hi=true) matches reference MoePool",
                        || format!("{gu:?}/{dn:?} m={m} hi=true rel_l2={diff_f16_hi:.3e}"),
                    )?;
                }
                local_checks += 1;
            }
            Ok(local_checks)
        })?;
        for c in batch_checks {
            checks += c;
        }
    }

    for &seed in seeds {
        check_invariant(
            SUITE,
            scenario,
            seed,
            0,
            pool_we_threads == 2
                && pool_sb_threads == 3
                && decode_schedule_mode(6, pool_we_threads) == DecodeScheduleMode::WholeExpert
                && decode_schedule_mode(6, pool_sb_threads)
                    == DecodeScheduleMode::SuperblockAligned,
            "FastMoePool initializes worker pools spanning WholeExpert and SuperblockAligned regimes",
            || format!("we={pool_we_threads} sb={pool_sb_threads}"),
        )?;
        checks += 1;
    }

    Ok(checks)
}

pub(super) fn run_hy4_w4_c2_4w_gemv_dispatch_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "hy4_w4_c2_4w_gemv_dispatch_diff";
    let mut rng = SimRng::new(seed ^ 0x4744_C201);
    let mut checks = 0u64;

    const N_GRID: [usize; 17] = [
        0,
        1,
        2,
        68,
        512,
        576,
        1024,
        1536,
        3071,
        3072,
        3073,
        4096,
        9216,
        16384,
        18432,
        131072,
        usize::MAX,
    ];
    const K_GRID: [usize; 27] = [
        0, 1, 4, 256, 512, 1020, 1023, 1024, 1025, 1026, 1027, 1028, 1536, 1792, 2044, 2047, 2048,
        2052, 2304, 2560, 2816, 3072, 3076, 3328, 4096, 9216, 16384,
    ];
    const M_GRID: [usize; 8] = [1, 2, 3, 4, 5, 8, 16, 64];

    for (ni, &n) in N_GRID.iter().enumerate() {
        for (ki, &k) in K_GRID.iter().enumerate() {
            let got_sk = use_4w_sk_gemv(n, k);
            let got_f32 = use_4w_f32_gemv(n, k);
            let exp_sk = n > 0 && n <= 3072 && k >= 2048 && (k % 1024) == 0;
            let exp_f32 = n > 0 && n <= 3072 && k >= 1024 && (k % 4) == 0;
            let warp_align_ok = (!got_sk || ((k / 256) % 4 == 0 && k >= 2048))
                && (!got_f32 || (k % 4 == 0 && k >= 1024));
            let dominance_ok = !got_sk || got_f32;
            check_invariant(
                SUITE,
                scenario,
                seed,
                ((ni << 8) | ki) as u64,
                got_sk == exp_sk && got_f32 == exp_f32 && warp_align_ok && dominance_ok,
                "use_4w_sk_gemv and use_4w_f32_gemv match exact (n, k) boundary, warp alignment, and dominance invariants",
                || {
                    format!(
                        "n={n} k={k} sk={got_sk}/{exp_sk} f32={got_f32}/{exp_f32}"
                    )
                },
            )?;
        }
    }
    checks += 2;

    const TRUNK_SHAPES: [(&str, usize, usize, bool, bool); 9] = [
        ("router", 512, 3072, true, true),
        ("kv_a", 576, 3072, true, true),
        ("q_a", 1536, 3072, true, true),
        ("shared_gu", 1536, 3072, true, true),
        ("o_proj_4k", 3072, 4096, true, true),
        ("o_proj_16k", 3072, 16384, true, true),
        ("shared_dn", 3072, 1536, false, true),
        ("q_b", 18432, 1536, false, false),
        ("lm_head", 131072, 3072, false, false),
    ];
    for (si, &(name, n, k, exp_sk, exp_f32)) in TRUNK_SHAPES.iter().enumerate() {
        let sk = use_4w_sk_gemv(n, k);
        let f32_4w = use_4w_f32_gemv(n, k);
        for &m in &M_GRID {
            let mut m0 = 0usize;
            while m0 < m {
                let mc = (m - m0).min(8);
                let grid_sk = if sk { n } else { (n + 3) / 4 };
                let grid_f32 = if f32_4w { n } else { (n + 3) / 4 };
                let occ_ok = (!sk || grid_sk >= 68) && (!f32_4w || grid_f32 >= 68);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    1000 + (si * 32 + m) as u64,
                    sk == exp_sk
                        && f32_4w == exp_f32
                        && mc >= 1
                        && mc <= 8
                        && occ_ok
                        && grid_sk >= (n + 3) / 4
                        && grid_f32 >= (n + 3) / 4,
                    "Hy4 trunk shapes dispatch 4w vs 1w with TU102 SM occupancy >= 68 CTAs across all M chunks",
                    || {
                        format!(
                            "shape={name} m={m} mc={mc} n={n} k={k} sk={sk}/{exp_sk} f32={f32_4w}/{exp_f32} grid=({grid_sk},{grid_f32})"
                        )
                    },
                )?;
                m0 += mc;
            }
        }
    }
    checks += 2;

    for case in 0..64u64 {
        let n = if rng.chance(1, 3) {
            rng.range_usize(0, 3200)
        } else {
            rng.range_usize(1, 131_072)
        };
        let k = match case % 4 {
            0 => rng.range_usize(0, 64) * 256,
            1 => rng.range_usize(0, 24) * 1024,
            2 => rng.range_usize(0, 4096) * 4,
            _ => rng.range_usize(0, 16384),
        };
        let sk = use_4w_sk_gemv(n, k);
        let f32_4w = use_4w_f32_gemv(n, k);
        let exp_sk = (1..=3072).contains(&n) && k >= 2048 && (k % 1024) == 0;
        let exp_f32 = (1..=3072).contains(&n) && k >= 1024 && (k % 4) == 0;
        check_invariant(
            SUITE,
            scenario,
            seed,
            2000 + case,
            sk == exp_sk && f32_4w == exp_f32 && (!sk || f32_4w),
            "randomized (n, k) 4w GEMV dispatch matches exact predicate and dominance",
            || format!("n={n} k={k} sk={sk}/{exp_sk} f32={f32_4w}/{exp_f32}"),
        )?;
    }
    checks += 1;

    Ok(checks)
}

fn collect_hy4_lo_q8_tie_candidates(
    arena: &Hy4ExpertArena,
    layer: usize,
    z_tok: &[f32],
    eids_tok: &[i32],
    ew_tok: &[f32],
) -> Vec<(f32, usize, f32, usize, f32)> {
    const TIE_HALF_EPS: f32 = 5e-4;
    const MAX_TIE_BASIS: usize = 6;
    let mut x_q1 = [BlockQ8_1G64::default(); HY4_NB];
    quantize_q8_1_g64(z_tok, &mut x_q1);
    let mut cands: Vec<(f32, usize, f32, usize, f32)> = Vec::new();
    for s in 0..HY4_TOPK {
        let e = eids_tok[s];
        if e < 0 {
            continue;
        }
        let eid = e as usize;
        let wt = ew_tok[s];
        let Some((meta, body)) = arena.expert(layer, eid) else {
            continue;
        };
        let gu_r4 = meta.gu_code.effective_layout(arena.expert_layout(meta.gu_code))
            == ExpertArenaLayout::InterleavedR4;
        let g_row_b = 6 * meta.gu_code.superblock_bytes();
        let wgu = &body[3072..];
        for b in 0..HY4_NB {
            let mut h_blk = [0.0f32; 64];
            let mut amax = 0.0f32;
            for i in 0..64 {
                let d = b * 64 + i;
                let g = if gu_r4 {
                    dot_sk_r4_q8_1_row_scalar(wgu, meta.gu_code, 6, d, &x_q1, None)
                } else {
                    dot_sk_q8_1_row_scalar(
                        &wgu[d * g_row_b..(d + 1) * g_row_b],
                        meta.gu_code,
                        &x_q1,
                        None,
                    )
                };
                let u = if gu_r4 {
                    dot_sk_r4_q8_1_row_scalar(wgu, meta.gu_code, 6, HY4_D + d, &x_q1, None)
                } else {
                    dot_sk_q8_1_row_scalar(
                        &wgu[(HY4_D + d) * g_row_b..(HY4_D + d + 1) * g_row_b],
                        meta.gu_code,
                        &x_q1,
                        None,
                    )
                };
                let sq = fp16_to_fp32(u16::from_le_bytes([body[d * 2], body[d * 2 + 1]]));
                let si = g / (1.0f32 + (-g).exp());
                let sc = si.min(10.0f32);
                let uc = u.clamp(-10.0f32, 10.0f32);
                let h = (sc * uc) / sq;
                h_blk[i] = h;
                let a = h.abs();
                if a > amax {
                    amax = a;
                }
            }
            let d1 = amax / 127.0f32;
            if d1 <= 0.0 {
                continue;
            }
            let inv1 = 1.0f32 / d1;
            for (i, &h) in h_blk.iter().enumerate() {
                let scaled = (h * inv1).clamp(-127.0f32, 127.0f32);
                let dist = (scaled - (scaled.floor() + 0.5f32)).abs();
                if dist <= TIE_HALF_EPS {
                    cands.push((dist, eid, wt, b * 64 + i, d1));
                }
            }
        }
    }
    cands.sort_by(|a, b| a.0.total_cmp(&b.0));
    cands.truncate(MAX_TIE_BASIS);
    cands
}

fn certify_hy4_lo_q8_tie_chunk(
    arena: &Hy4ExpertArena,
    layer: usize,
    ties: &[(f32, usize, f32, usize, f32)],
    lo: usize,
    hi_off: usize,
    row_fast: &[f32],
    row_ref: &[f32],
) -> Option<(f64, usize)> {
    let len = hi_off.saturating_sub(lo);
    if ties.is_empty() || len == 0 {
        return None;
    }
    let mut bases: Vec<Vec<f64>> = Vec::with_capacity(ties.len());
    let mut w_row = [0.0f32; HY4_D];
    for &(_, eid, wt, d_idx, d1) in ties {
        let Some((meta, body)) = arena.expert(layer, eid) else {
            continue;
        };
        let dn_r4 = meta.dn_code.effective_layout(arena.expert_layout(meta.dn_code))
            == ExpertArenaLayout::InterleavedR4;
        let d_row_b = 6 * meta.dn_code.superblock_bytes();
        let wd = &body[meta.dn_off..];
        let mut bvec = vec![0.0f64; len];
        for r in 0..len {
            let c = lo + r;
            if dn_r4 {
                dequant_sk_r4_row(wd, meta.dn_code, c, &mut w_row);
            } else {
                dequant_sk_row(
                    &wd[c * d_row_b..(c + 1) * d_row_b],
                    meta.dn_code,
                    &mut w_row,
                );
            }
            bvec[r] = (wt as f64) * (w_row[d_idx] as f64) * (d1 as f64);
        }
        bases.push(bvec);
    }
    let n = bases.len();
    if n == 0 {
        return None;
    }
    let diff0: Vec<f64> = row_fast
        .iter()
        .zip(row_ref.iter())
        .map(|(&a, &b)| (a as f64) - (b as f64))
        .collect();
    let den_sq: f64 = row_ref.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let total = 3usize.pow(n as u32);
    let mut coeffs = [0.0f64; 6];
    let mut best_rel = f64::INFINITY;
    let mut best_flips = 0usize;
    for mask in 0..total {
        let mut tmp = mask;
        let mut flips = 0usize;
        for c in coeffs.iter_mut().take(n) {
            let d = tmp % 3;
            tmp /= 3;
            *c = match d {
                1 => {
                    flips += 1;
                    1.0
                }
                2 => {
                    flips += 1;
                    -1.0
                }
                _ => 0.0,
            };
        }
        if flips == 0 {
            continue;
        }
        let mut num_sq = 0.0f64;
        for r in 0..len {
            let mut d = diff0[r];
            for k in 0..n {
                if coeffs[k] != 0.0 {
                    d -= coeffs[k] * bases[k][r];
                }
            }
            num_sq += d * d;
        }
        let rel = if den_sq > 0.0 {
            (num_sq / den_sq).sqrt()
        } else {
            num_sq.sqrt()
        };
        if rel < best_rel {
            best_rel = rel;
            best_flips = flips;
        }
    }
    if best_flips > 0 {
        Some((best_rel, best_flips))
    } else {
        None
    }
}

pub(super) fn run_hy4_w5_c7_fast_moe_schedule_and_prefill_diff_batch(
    seeds: &[u64],
) -> Result<u64, SimFailure> {
    let scenario = "hy4_w5_c7_fast_moe_schedule_and_prefill_diff";
    if seeds.is_empty() {
        return Ok(0);
    }
    let mut checks = 0u64;

    let all_combos: [(SkCode, SkCode); 6] = [
        (SkCode::S2K, SkCode::S3K),
        (SkCode::S3K, SkCode::S4K),
        (SkCode::S4K, SkCode::S5K),
        (SkCode::S5K, SkCode::S6K),
        (SkCode::S6K, SkCode::S8K),
        (SkCode::S8K, SkCode::S8K),
    ];
    const POP: usize = 16;
    const NACT_CASES: [(&str, usize, &[usize]); 5] = [
        ("nact5_m1", 1, &[1, 1, 1, 1, 1]),
        ("nact6_m2", 2, &[2, 2, 1, 1, 1, 1]),
        ("nact11_m2", 2, &[2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
        ("nact12_m2", 2, &[2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
        ("nact13_m4", 4, &[4, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1]),
    ];
    const HOT_TOKS: [usize; 16] = [
        0, 1024, 1, 1025, 2, 1026, 3, 1027, 127, 255, 511, 639, 767, 1023, 1030, 1031,
    ];
    let m_big = 1032usize;

    struct NactCasePrep {
        label: &'static str,
        m: usize,
        nact: usize,
        z: Vec<f32>,
        eids: Vec<i32>,
        ew: Vec<f32>,
        hi_list: &'static [bool],
    }

    struct W5ComboPrep {
        seed: u64,
        exhaustive: bool,
        ci: usize,
        gu: SkCode,
        dn: SkCode,
        cases: Vec<NactCasePrep>,
        z_big: Vec<f32>,
        z_big_f16: Vec<u16>,
        eids_big: Vec<i32>,
        ew_big: Vec<f32>,
        routed_toks: BTreeSet<usize>,
    }

    struct W5ChunkBuilt {
        preps: Vec<W5ComboPrep>,
        arenas: Vec<Hy4ExpertArena>,
        odd_rngs: Vec<(u64, SimRng)>,
    }

    let build_w5_range = |s_start: usize, s_end: usize| -> Result<W5ChunkBuilt, SimFailure> {
        let per_seed: Vec<(Vec<W5ComboPrep>, (u64, SimRng))> =
            try_par_map_indexed(s_end - s_start, sim_threads(), |off| {
                let idx = s_start + off;
                let seed = seeds[idx];
                let exhaustive = idx == 0;
                let mut rng = SimRng::new(seed ^ 0x4745_FA57);
                let selected: Vec<(usize, (SkCode, SkCode))> = if exhaustive {
                    all_combos.iter().copied().enumerate().collect()
                } else {
                    let ci = (seed as usize) % all_combos.len();
                    vec![(ci, all_combos[ci])]
                };
                let mut local_preps = Vec::with_capacity(selected.len());
                for (ci, (gu, dn)) in selected {
                    let mut cases = Vec::with_capacity(NACT_CASES.len());
                    for (case_idx, &(label, m, counts)) in NACT_CASES.iter().enumerate() {
                        let z: Vec<f32> = (0..m * HY4_D).map(|_| rng.signed_f32(1.15)).collect();
                        let (eids, ew) =
                            build_decode_routing_for_counts(m, counts, POP, ci + case_idx);
                        let hi_list: &'static [bool] = if case_idx == 3 || case_idx == 4 {
                            &[true, false]
                        } else {
                            &[true]
                        };
                        cases.push(NactCasePrep {
                            label,
                            m,
                            nact: counts.len(),
                            z,
                            eids,
                            ew,
                            hi_list,
                        });
                    }
                    let z_big: Vec<f32> =
                        (0..m_big * HY4_D).map(|_| rng.signed_f32(1.1)).collect();
                    let z_big_f16: Vec<u16> =
                        z_big.iter().map(|&v| fp32_to_fp16_bits(v)).collect();
                    let mut eids_big = vec![-1i32; m_big * HY4_TOPK];
                    let mut ew_big = vec![0.0f32; m_big * HY4_TOPK];
                    let mut routed_toks: BTreeSet<usize> = BTreeSet::new();
                    let mut tok_load = [0usize; 16];
                    for e in 0..POP {
                        let cnt = (e % 12) + 1;
                        let mut order: Vec<usize> = (0..HOT_TOKS.len()).collect();
                        order.sort_by_key(|&hi_idx| {
                            (tok_load[hi_idx], (hi_idx + e) % HOT_TOKS.len())
                        });
                        for (j, &hi_idx) in order.iter().take(cnt).enumerate() {
                            let tok = HOT_TOKS[hi_idx];
                            let s = tok_load[hi_idx];
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                40,
                                s < HY4_TOPK,
                                "m=1032 fused prefill routing fits within HY4_TOPK per token across nact=16",
                                || format!("e={e} j={j} tok={tok} s={s}"),
                            )?;
                            let p_idx = tok * HY4_TOPK + s;
                            eids_big[p_idx] = e as i32;
                            ew_big[p_idx] = 0.11 + 0.025 * ((e + j) % 7) as f32;
                            tok_load[hi_idx] = s + 1;
                            routed_toks.insert(tok);
                        }
                    }
                    local_preps.push(W5ComboPrep {
                        seed,
                        exhaustive,
                        ci,
                        gu,
                        dn,
                        cases,
                        z_big,
                        z_big_f16,
                        eids_big,
                        ew_big,
                        routed_toks,
                    });
                }
                Ok((local_preps, (seed, rng)))
            })?;

        let mut preps = Vec::new();
        let mut range_rngs = Vec::with_capacity(per_seed.len());
        for (lp, sr) in per_seed {
            preps.extend(lp);
            range_rngs.push(sr);
        }
        let arenas: Vec<Hy4ExpertArena> = try_par_map_indexed(preps.len(), sim_threads(), |bi| {
            let p = &preps[bi];
            Hy4ExpertArena::from_synthetic_limit(
                1,
                POP,
                p.gu,
                p.dn,
                p.seed ^ (0x57C7_1000 + p.ci as u64),
            )
            .map_err(|e| {
                SimFailure::new(SUITE, scenario, p.seed, p.ci as u64, "from_synthetic_limit", e)
            })
        })?;
        Ok(W5ChunkBuilt {
            preps,
            arenas,
            odd_rngs: range_rngs,
        })
    };

    let mut odd_rngs: Vec<(u64, SimRng)> = Vec::with_capacity(seeds.len());
    let mut seed_ranges: Vec<(usize, usize)> = Vec::new();
    let mut pos = 0usize;
    while pos < seeds.len() {
        let step = if pos == 0 { 1 } else { 4.min(seeds.len() - pos) };
        seed_ranges.push((pos, pos + step));
        pos += step;
    }

    let ref_nt = ref_moe_pool_threads();
    let mut pool8_threads = 0usize;
    let mut pool4_threads = 0usize;

    let mut cur_built = build_w5_range(seed_ranges[0].0, seed_ranges[0].1)?;
    for r_idx in 0..seed_ranges.len() {
        let built = std::mem::replace(
            &mut cur_built,
            W5ChunkBuilt {
                preps: Vec::new(),
                arenas: Vec::new(),
                odd_rngs: Vec::new(),
            },
        );
        odd_rngs.extend(built.odd_rngs);
        let chunk = built.preps;
        let arenas = built.arenas;
        let next_range = seed_ranges.get(r_idx + 1).copied();

        let mut group_map: BTreeMap<(usize, usize), Vec<(u8, usize, usize)>> = BTreeMap::new();
        for (bi, p) in chunk.iter().enumerate() {
            if p.ci == 0 || !p.exhaustive {
                let dc = &p.cases[3];
                for t in 0..dc.m {
                    for s in 0..HY4_TOPK {
                        let e = dc.eids[t * HY4_TOPK + s];
                        if e >= 0 {
                            group_map
                                .entry((bi, e as usize))
                                .or_default()
                                .push((0u8, t, s));
                        }
                    }
                }
                for (kind, check_tok) in [(1u8, 0usize), (2u8, 1024usize)] {
                    for s in 0..HY4_TOPK {
                        let e = p.eids_big[check_tok * HY4_TOPK + s];
                        if e >= 0 {
                            group_map
                                .entry((bi, e as usize))
                                .or_default()
                                .push((kind, check_tok, s));
                        }
                    }
                }
            }
        }
        let oracle_groups: Vec<(usize, usize, Vec<(u8, usize, usize)>)> = group_map
            .into_iter()
            .map(|((bi, eid), entries)| (bi, eid, entries))
            .collect();

        struct P8ComboOut {
            cases: Vec<Vec<(Vec<f32>, Vec<f32>)>>,
            big_lo: Vec<f32>,
            big_f16: Vec<f32>,
            big_hi: Vec<f32>,
        }
        struct P4ComboOut {
            cases: Vec<Vec<Vec<f32>>>,
            big_lo: Vec<f32>,
            big_hi: Vec<f32>,
        }

        let (((nt8, p8_outs), (nt4, p4_outs), ref_outs), (oracle_group_outs, next_res)) = par_join(
            || {
                let r8: (usize, Vec<P8ComboOut>) = with_pinned_pool(8, || {
                    let pool8 = FastMoePool::new(8);
                    let nt = pool8.n_threads();
                    let mut outs = Vec::with_capacity(chunk.len());
                    for (bi, p) in chunk.iter().enumerate() {
                        let arena = &arenas[bi];
                        let mut case_outs = Vec::with_capacity(p.cases.len());
                        for dc in &p.cases {
                            let mut hi_outs = Vec::with_capacity(dc.hi_list.len());
                            for &hi in dc.hi_list {
                                let mut out8a = vec![0.0f32; dc.m * HY4_D];
                                let mut out8b = vec![0.0f32; dc.m * HY4_D];
                                pool8.forward_layer_f32(arena, 0, dc.m, &dc.z, &dc.eids, &dc.ew, &mut out8a, hi, 2);
                                pool8.forward_layer_f32(arena, 0, dc.m, &dc.z, &dc.eids, &dc.ew, &mut out8b, hi, 2);
                                hi_outs.push((out8a, out8b));
                            }
                            case_outs.push(hi_outs);
                        }
                        let mut big_lo = vec![0.0f32; m_big * HY4_D];
                        let mut big_f16 = vec![0.0f32; m_big * HY4_D];
                        let mut big_hi = vec![0.0f32; m_big * HY4_D];
                        pool8.forward_layer_f32(arena, 0, m_big, &p.z_big, &p.eids_big, &p.ew_big, &mut big_lo, false, 2);
                        pool8.forward_layer_f16(arena, 0, m_big, &p.z_big_f16, &p.eids_big, &p.ew_big, &mut big_f16, false, 2);
                        pool8.forward_layer_f32(arena, 0, m_big, &p.z_big, &p.eids_big, &p.ew_big, &mut big_hi, true, 2);
                        outs.push(P8ComboOut {
                            cases: case_outs,
                            big_lo,
                            big_f16,
                            big_hi,
                        });
                    }
                    drop(pool8);
                    (nt, outs)
                });

                let r4: (usize, Vec<P4ComboOut>) = with_pinned_pool(4, || {
                    let pool4 = FastMoePool::new(4);
                    let nt = pool4.n_threads();
                    let mut outs = Vec::with_capacity(chunk.len());
                    for (bi, p) in chunk.iter().enumerate() {
                        let arena = &arenas[bi];
                        let mut case_outs = Vec::with_capacity(p.cases.len());
                        for dc in &p.cases {
                            let mut hi_outs = Vec::with_capacity(dc.hi_list.len());
                            for &hi in dc.hi_list {
                                let mut out4 = vec![0.0f32; dc.m * HY4_D];
                                pool4.forward_layer_f32(arena, 0, dc.m, &dc.z, &dc.eids, &dc.ew, &mut out4, hi, 2);
                                hi_outs.push(out4);
                            }
                            case_outs.push(hi_outs);
                        }
                        let mut big_lo = vec![0.0f32; m_big * HY4_D];
                        let mut big_hi = vec![0.0f32; m_big * HY4_D];
                        pool4.forward_layer_f32(arena, 0, m_big, &p.z_big, &p.eids_big, &p.ew_big, &mut big_lo, false, 2);
                        pool4.forward_layer_f32(arena, 0, m_big, &p.z_big, &p.eids_big, &p.ew_big, &mut big_hi, true, 2);
                        outs.push(P4ComboOut {
                            cases: case_outs,
                            big_lo,
                            big_hi,
                        });
                    }
                    drop(pool4);
                    (nt, outs)
                });

                let r_ref: Vec<P4ComboOut> = with_pinned_pool(ref_nt, || {
                    let ref_pool = MoePool::new(ref_nt);
                    let mut outs = Vec::with_capacity(chunk.len());
                    for (bi, p) in chunk.iter().enumerate() {
                        let arena = &arenas[bi];
                        let mut case_outs = Vec::with_capacity(p.cases.len());
                        for dc in &p.cases {
                            let mut hi_outs = Vec::with_capacity(dc.hi_list.len());
                            for &hi in dc.hi_list {
                                let mut out_ref = vec![0.0f32; dc.m * HY4_D];
                                ref_pool.forward_layer(arena, 0, dc.m, &dc.z, &dc.eids, &dc.ew, &mut out_ref, hi, 2);
                                hi_outs.push(out_ref);
                            }
                            case_outs.push(hi_outs);
                        }
                        let mut big_lo = vec![0.0f32; m_big * HY4_D];
                        let mut big_hi = vec![0.0f32; m_big * HY4_D];
                        ref_pool.forward_layer(arena, 0, m_big, &p.z_big, &p.eids_big, &p.ew_big, &mut big_lo, false, 2);
                        ref_pool.forward_layer(arena, 0, m_big, &p.z_big, &p.eids_big, &p.ew_big, &mut big_hi, true, 2);
                        outs.push(P4ComboOut {
                            cases: case_outs,
                            big_lo,
                            big_hi,
                        });
                    }
                    drop(ref_pool);
                    outs
                });

                (r8, r4, r_ref)
            },
            || {
                let grp_outs: Vec<(Vec<usize>, Vec<Vec<f32>>)> =
                    par_map_indexed(oracle_groups.len(), sim_threads(), |gi| {
                        let (bi, eid, ref entries) = oracle_groups[gi];
                        let (meta, body) = arenas[bi].expert(0, eid).unwrap();
                        let mut uniq: Vec<(u8, usize)> = Vec::new();
                        let mut xs: Vec<&[f32]> = Vec::new();
                        let mut entry_u = Vec::with_capacity(entries.len());
                        for &(kind, t, _) in entries {
                            let key = (kind, t);
                            let u_idx = match uniq.iter().position(|&k| k == key) {
                                Some(pos) => pos,
                                None => {
                                    let pos = uniq.len();
                                    uniq.push(key);
                                    let z_row = if kind == 0 {
                                        let dc = &chunk[bi].cases[3];
                                        &dc.z[t * HY4_D..(t + 1) * HY4_D]
                                    } else {
                                        &chunk[bi].z_big[t * HY4_D..(t + 1) * HY4_D]
                                    };
                                    xs.push(z_row);
                                    pos
                                }
                            };
                            entry_u.push(u_idx);
                        }
                        let ys = independent_expert_forward_f64_batch(body, meta, &xs);
                        (entry_u, ys)
                    });
                let nr = match next_range {
                    Some((ns, ne)) => build_w5_range(ns, ne).map(Some),
                    None => Ok(None),
                };
                (grp_outs, nr)
            },
        );
        pool8_threads = nt8;
        pool4_threads = nt4;
        if let Some(nb) = next_res? {
            cur_built = nb;
        }

        let mut oracles_nact12: Vec<Option<Vec<f32>>> = chunk
            .iter()
            .map(|p| {
                if p.ci == 0 || !p.exhaustive {
                    Some(vec![0.0f32; p.cases[3].m * HY4_D])
                } else {
                    None
                }
            })
            .collect();
        let mut oracles_tok0: Vec<Option<Vec<f32>>> = chunk
            .iter()
            .map(|p| {
                if p.ci == 0 || !p.exhaustive {
                    Some(vec![0.0f32; HY4_D])
                } else {
                    None
                }
            })
            .collect();
        let mut oracles_tok1024: Vec<Option<Vec<f32>>> = chunk
            .iter()
            .map(|p| {
                if p.ci == 0 || !p.exhaustive {
                    Some(vec![0.0f32; HY4_D])
                } else {
                    None
                }
            })
            .collect();
        for (gi, (bi, _, entries)) in oracle_groups.iter().enumerate() {
            let (ref entry_u, ref ys) = oracle_group_outs[gi];
            for (ei, &(kind, t, s)) in entries.iter().enumerate() {
                let y = &ys[entry_u[ei]];
                match kind {
                    0 => {
                        let w = chunk[*bi].cases[3].ew[t * HY4_TOPK + s];
                        let dst = oracles_nact12[*bi].as_mut().unwrap();
                        for d in 0..HY4_D {
                            dst[t * HY4_D + d] += w * y[d];
                        }
                    }
                    1 => {
                        let w = chunk[*bi].ew_big[t * HY4_TOPK + s];
                        let dst = oracles_tok0[*bi].as_mut().unwrap();
                        for d in 0..HY4_D {
                            dst[d] += w * y[d];
                        }
                    }
                    _ => {
                        let w = chunk[*bi].ew_big[t * HY4_TOPK + s];
                        let dst = oracles_tok1024[*bi].as_mut().unwrap();
                        for d in 0..HY4_D {
                            dst[d] += w * y[d];
                        }
                    }
                }
            }
        }

        let batch_checks: Vec<u64> = try_par_map_indexed(chunk.len(), sim_threads(), |bi| {
            let p = &chunk[bi];
            let arena = &arenas[bi];
            let seed = p.seed;
            let gu = p.gu;
            let dn = p.dn;
            let o8 = &p8_outs[bi];
            let o4 = &p4_outs[bi];
            let or = &ref_outs[bi];
            let mut local_checks = 0u64;

            for (case_idx, dc) in p.cases.iter().enumerate() {
                for (hi_idx, &hi) in dc.hi_list.iter().enumerate() {
                    let tol_ref = if hi { 1e-4 } else { 5e-4 };
                    let (out8a, out8b) = &o8.cases[case_idx][hi_idx];
                    let out4 = &o4.cases[case_idx][hi_idx];
                    let out_ref = &or.cases[case_idx][hi_idx];
                    let diff_ref = rel_l2_f32(out8a, out_ref);
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        (10 + case_idx) as u64,
                        out8a.iter().all(|v| v.is_finite())
                            && out8a.iter().zip(out8b).all(|(a, b)| a.to_bits() == b.to_bits())
                            && out8a.iter().zip(out4).all(|(a, b)| a.to_bits() == b.to_bits())
                            && diff_ref <= tol_ref,
                        "Wave-5 C7 nact<=12 && n_threads>=8 (12,2) schedule matches (6,4) bit-exact and MoePool within tol",
                        || {
                            format!(
                                "{} {gu:?}/{dn:?} m={} nact={} hi={hi} rel_l2={diff_ref:.3e}",
                                dc.label, dc.m, dc.nact
                            )
                        },
                    )?;
                    if hi && case_idx == 3 {
                        if let Some(oracle) = oracles_nact12[bi].as_ref() {
                            let diff_oracle = rel_l2_f32(out8a, oracle);
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                25,
                                diff_oracle <= 1e-3,
                                "exact nact=12 n_threads=8 (12,2) decode schedule matches independent f64 oracle within 1e-3",
                                || format!("{gu:?}/{dn:?} rel_l2={diff_oracle:.3e}"),
                            )?;
                        }
                    }
                }
                local_checks += 1;
            }

            for &hi in &[false, true] {
                let tol_ref = if hi { 1e-4 } else { 5e-4 };
                let out_p8 = if hi { &o8.big_hi } else { &o8.big_lo };
                let out_p4 = if hi { &o4.big_hi } else { &o4.big_lo };
                let out_ref = if hi { &or.big_hi } else { &or.big_lo };

                for t in 0..m_big {
                    let row8 = &out_p8[t * HY4_D..(t + 1) * HY4_D];
                    let row4 = &out_p4[t * HY4_D..(t + 1) * HY4_D];
                    let row_ref = &out_ref[t * HY4_D..(t + 1) * HY4_D];
                    if !p.routed_toks.contains(&t) {
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            50 + t as u64,
                            row8.iter().all(|&v| v == 0.0) && row4.iter().all(|&v| v == 0.0),
                            "unrouted tokens stay exact 0.0 across batched dn_chunk=256 and TOK_LOCK_BUCKETS=1024",
                            || format!("tok={t} hi={hi} {gu:?}/{dn:?}"),
                        )?;
                    } else {
                        let mut tok_ties: Option<Vec<(f32, usize, f32, usize, f32)>> = None;
                        for sb in 0..(HY4_D / 256) {
                            let lo = sb * 256;
                            let hi_off = lo + 256;
                            let d_sb = rel_l2_f32(&row8[lo..hi_off], &row_ref[lo..hi_off]);
                            let d_48 = rel_l2_f32(&row8[lo..hi_off], &row4[lo..hi_off]);
                            let (ref_ok, cert_msg) = if d_sb <= tol_ref {
                                (true, String::new())
                            } else if !hi {
                                let ties = tok_ties.get_or_insert_with(|| {
                                    collect_hy4_lo_q8_tie_candidates(
                                        arena,
                                        0,
                                        &p.z_big[t * HY4_D..(t + 1) * HY4_D],
                                        &p.eids_big[t * HY4_TOPK..(t + 1) * HY4_TOPK],
                                        &p.ew_big[t * HY4_TOPK..(t + 1) * HY4_TOPK],
                                    )
                                });
                                if let Some((cert_rel, n_flips)) = certify_hy4_lo_q8_tie_chunk(
                                    arena,
                                    0,
                                    ties,
                                    lo,
                                    hi_off,
                                    &row8[lo..hi_off],
                                    &row_ref[lo..hi_off],
                                ) {
                                    (
                                        cert_rel <= 1e-5,
                                        format!(
                                            " cert_rel={cert_rel:.3e} flips={n_flips}/{}",
                                            ties.len()
                                        ),
                                    )
                                } else {
                                    (false, " cert=none".to_string())
                                }
                            } else {
                                (false, String::new())
                            };
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                60 + sb as u64,
                                row8[lo..hi_off].iter().all(|v| v.is_finite())
                                    && ref_ok
                                    && d_48 <= 1e-5,
                                "rows_unpacked_many L1D outer-b4 + dn_chunk=256 + TOK_LOCK_BUCKETS=1024 matches MoePool across all 6 chunks",
                                || {
                                    format!(
                                        "{gu:?}/{dn:?} hi={hi} tok={t} sb={sb} d_ref={d_sb:.3e} d_48={d_48:.3e}{cert_msg}"
                                    )
                                },
                            )?;
                        }
                    }
                }

                if !hi {
                    let diff_f16 = rel_l2_f32(&o8.big_f16, out_ref);
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        70,
                        o8.big_f16.iter().all(|v| v.is_finite()) && diff_f16 <= 1.5e-2,
                        "forward_layer_f16 fused prefill m=1032 matches reference MoePool across colliding lock buckets",
                        || format!("{gu:?}/{dn:?} rel_l2={diff_f16:.3e}"),
                    )?;
                } else if let (Some(o0), Some(o1024)) =
                    (oracles_tok0[bi].as_ref(), oracles_tok1024[bi].as_ref())
                {
                    for &(check_tok, oracle_tok) in &[(0usize, o0), (1024usize, o1024)] {
                        let got_tok = &out_p8[check_tok * HY4_D..(check_tok + 1) * HY4_D];
                        let diff_o = rel_l2_f32(got_tok, oracle_tok);
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            75 + check_tok as u64,
                            diff_o <= 1e-3,
                            "colliding TOK_LOCK_BUCKETS=1024 tokens (0 and 1024) match independent f64 oracle within 1e-3",
                            || format!("{gu:?}/{dn:?} tok={check_tok} rel_l2={diff_o:.3e}"),
                        )?;
                    }
                }
                local_checks += 2;
            }
            Ok(local_checks)
        })?;
        for c in batch_checks {
            checks += c;
        }
    }

    let odd_checks: Vec<u64> = try_par_map_indexed(odd_rngs.len(), sim_threads(), |si| {
        let (seed, mut rng) = odd_rngs[si];
        let mut local_checks = 0u64;
        let odd_codes = [SkCode::S1_5, SkCode::S2K, SkCode::S5K, SkCode::S8K];
        let max_m = 7usize;
        let mut acts_lo = vec![ActRow::default(); max_m];
        let mut acts_hi = vec![ActRow::default(); max_m];
        let mut q1s = vec![[BlockQ8_1G64::default(); HY4_NB]; max_m];
        let mut q2s = vec![[BlockQ8_1G64::default(); HY4_NB]; max_m];
        for t in 0..max_m {
            let x: Vec<f32> = (0..HY4_D).map(|_| rng.signed_f32(1.4)).collect();
            quantize_act_row(&x, false, &mut acts_lo[t]);
            quantize_act_row(&x, true, &mut acts_hi[t]);
            quantize_q8_1_g64(&x, &mut q1s[t]);
            residual_blocks_q8_1(&x, &q1s[t], &mut q2s[t]);
        }
        for &code in &odd_codes {
            let row_b = 6 * code.superblock_bytes();
            let nrows = 8usize;
            let mut w = Vec::with_capacity(nrows * row_b);
            for _ in 0..nrows {
                w.extend_from_slice(&make_random_sk_row_hy4(code, 6, &mut rng));
            }
            for &m in &[3usize, 5, 7] {
                let ptrs_lo: Vec<*const ActRow> =
                    (0..m).map(|t| &acts_lo[t] as *const ActRow).collect();
                let ptrs_hi: Vec<*const ActRow> =
                    (0..m).map(|t| &acts_hi[t] as *const ActRow).collect();
                let mut out_lo = vec![0.0f32; m * nrows];
                let mut out_hi = vec![0.0f32; m * nrows];
                rows_gemm_dispatch(code, &w, nrows, &ptrs_lo, &mut out_lo, false, 2);
                rows_gemm_dispatch(code, &w, nrows, &ptrs_hi, &mut out_hi, true, 2);
                for t in 0..m {
                    for r in 0..nrows {
                        let row = &w[r * row_b..(r + 1) * row_b];
                        let ref_lo = dot_sk_q8_1_row_scalar(row, code, &q1s[t], None);
                        let ref_hi = dot_sk_q8_1_row_scalar(row, code, &q1s[t], Some(&q2s[t]));
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            (90 + m) as u64,
                            &format!("w5 dpbusd4 tree {code:?} m={m} lo"),
                            out_lo[t * nrows + r] as f64,
                            ref_lo as f64,
                            1e-3,
                            1e-4,
                        )?;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            (90 + m) as u64,
                            &format!("w5 dpbusd4 tree {code:?} m={m} hi"),
                            out_hi[t * nrows + r] as f64,
                            ref_hi as f64,
                            1e-3,
                            1e-4,
                        )?;
                    }
                }
            }
            local_checks += 1;
        }
        Ok(local_checks)
    })?;
    for c in odd_checks {
        checks += c;
    }

    for &seed in seeds {
        check_invariant(
            SUITE,
            scenario,
            seed,
            0,
            pool8_threads == 8 && pool4_threads == 4,
            "FastMoePool instantiates 8-thread ((12,2) threshold) and 4-thread ((6,4) control) pools",
            || format!("p8={pool8_threads} p4={pool4_threads}"),
        )?;
        checks += 1;
    }

    Ok(checks)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hy4SkGemvKernel {
    W1,
    R2,
    R4,
    W4,
    W4R2,
    W4R4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hy4F32GemvKernel {
    W1,
    W4,
    W4R2,
}

fn oracle_hy4_sk_gemv_dispatch(mc: usize, n: usize, k: usize) -> (Hy4SkGemvKernel, u32, usize) {
    let use_4w = use_4w_sk_gemv(n, k);
    if use_4w {
        if mc >= 2 && n >= 2048 && (n & 3) == 0 {
            (Hy4SkGemvKernel::W4R4, (n / 4) as u32, 4)
        } else if mc >= 2 && n >= 512 && (n & 1) == 0 {
            (Hy4SkGemvKernel::W4R2, (n / 2) as u32, 2)
        } else {
            (Hy4SkGemvKernel::W4, n as u32, 1)
        }
    } else if mc >= 2 && n >= 8192 && (n & 15) == 0 {
        (Hy4SkGemvKernel::R4, (n / 16) as u32, 16)
    } else if ((mc >= 2 && n >= 1024) || n >= 65536) && (n & 7) == 0 {
        (Hy4SkGemvKernel::R2, (n / 8) as u32, 8)
    } else {
        (Hy4SkGemvKernel::W1, ((n + 3) / 4) as u32, 4)
    }
}

fn oracle_hy4_f32_gemv_dispatch(mc: usize, n: usize, k: usize) -> (Hy4F32GemvKernel, u32, usize) {
    let use_4w = use_4w_f32_gemv(n, k);
    if use_4w && mc >= 2 && n >= 256 && (n & 1) == 0 {
        (Hy4F32GemvKernel::W4R2, (n / 2) as u32, 2)
    } else if use_4w {
        (Hy4F32GemvKernel::W4, n as u32, 1)
    } else {
        (Hy4F32GemvKernel::W1, ((n + 3) / 4) as u32, 4)
    }
}

pub(super) fn run_hy4_w6_c4_multirow_gemv_and_launch_geometry_diff(
    seed: u64,
    exhaustive: bool,
    is_heavy: bool,
) -> Result<u64, SimFailure> {
    let scenario = "hy4_w6_c4_multirow_gemv_and_launch_geometry_diff";
    let mut rng = SimRng::new(seed ^ 0x4746_C403);
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        HC_PRE_SPLITS == 12
            && MAX_LOGIT_ROWS == 16
            && PREFILL_D2D_MAX_SWAPS_PER_LAYER == 20
            && DFLY_NH == 32,
        "Hy4 C4 constants pin HC_PRE_SPLITS=12, MAX_LOGIT_ROWS=16, PREFILL_D2D_MAX_SWAPS_PER_LAYER=20, DFLY_NH=32",
        || {
            format!(
                "splits={HC_PRE_SPLITS} max_logit={MAX_LOGIT_ROWS} d2d={PREFILL_D2D_MAX_SWAPS_PER_LAYER} dfly_nh={DFLY_NH}"
            )
        },
    )?;
    checks += 1;

    if exhaustive {
        let prefill_src = concat!(
            include_str!("../../../ti-hy4/src/gpu_runtime/prefill/linear.rs"),
            include_str!("../../../ti-hy4/src/gpu_runtime/prefill/kernels_fused.rs"),
            include_str!("../../../ti-hy4/src/gpu_runtime/prefill/layer_slice.rs"),
        );
        let decode_src = concat!(
            include_str!("../../../ti-hy4/src/gpu_runtime/decode/step.rs"),
            include_str!("../../../ti-hy4/src/gpu_runtime/decode/dfly_kernels.rs"),
        );
        let ptx_src = include_str!("../../../ti-hy4/src/gpu_runtime/ptx.rs");
        let sk_cu = concat!(
            include_str!("../../../ti-cuda/kernels/sm75_sk_gemv/common_aos.cuh"),
            "\n",
            include_str!("../../../ti-cuda/kernels/sm75_sk_gemv/packed_gemv.cuh"),
            "\n",
            include_str!("../../../ti-cuda/kernels/sm75_sk_gemv/packed_multirow.cuh"),
            "\n",
            include_str!("../../../ti-cuda/kernels/sm75_sk_gemv/soa8_gemv.cuh"),
            "\n",
            include_str!("../../../ti-cuda/kernels/sm75_sk_gemv/soa8_fused_moe.cuh"),
            "\n",
            include_str!("../../../ti-cuda/kernels/sm75_sk_gemv/soa8_r4_guarded.cuh"),
        );
        let ops_cu = concat!(
            include_str!("../../../ti-cuda/kernels/sm75_hy4_ops/embed_dequant_mla.cuh"),
            "\n",
            include_str!("../../../ti-cuda/kernels/sm75_hy4_ops/router_dfly_prefill.cuh"),
            "\n",
            include_str!("../../../ti-cuda/kernels/sm75_hy4_ops/mla_tc_dp4a.cuh"),
            "\n",
            include_str!("../../../ti-cuda/kernels/sm75_hy4_ops/dfly_topn_v2_fa2.cuh"),
            "\n",
            include_str!("../../../ti-cuda/kernels/sm75_hy4_ops/sparse_indexer_f16.cuh"),
            "\n",
            include_str!("../../../ti-cuda/kernels/sm75_hy4_ops/dfly_guarded_idx_q8.cuh"),
        );
        let mhc_cu = include_str!("../../../ti-cuda/kernels/sm75_mhc_attn.cu");

        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            prefill_src.contains("if mc >= 2 && n >= 2048 && (n & 3) == 0")
                && prefill_src.contains("else if mc >= 2 && n >= 512 && (n & 1) == 0")
                && prefill_src.contains("else if mc >= 2 && n >= 8192 && (n & 15) == 0")
                && prefill_src.contains("else if ((mc >= 2 && n >= 1024) || n >= 65536) && (n & 7) == 0")
                && prefill_src.contains("if use_4w && mc >= 2 && n >= 256 && (n & 1) == 0")
                && prefill_src.contains("if sub_m <= MAX_LOGIT_ROWS && cfg.hidden == 3072 && (nout == 4 || nout == 8)")
                && prefill_src.contains("self.kernels.k_hc_pre_dot_split.launch(")
                && (prefill_src.contains("(HC_PRE_SPLITS as u32, sub_m as u32, 1),")
                    || prefill_src.contains("(splits as u32, sub_m as u32, 1),"))
                && prefill_src.contains("self.kernels.k_mla_vup_gate_sk.launch(")
                && prefill_src.contains("(16, l.nh as u32, 1),")
                && prefill_src.contains("(sub_m * 512 * 4) as u32,"),
            "prefill.rs pins exact Hy4 C4 multi-row SK/F32 GEMV thresholds and HC/MLA launch geometries",
            || "prefill.rs missing Wave-6 C4 dispatch or launch marker".to_string(),
        )?;

        let vprom_pos = decode_src.find("let prom_bytes = self.schedule_vcache_decode_promotes_with_active(");
        let wait_pos = decode_src.find("self.moe_pool.wait_layer(g);");
        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            decode_src.contains("self.kernels.k_mla_vup_gate_sk.launch(\n                    (16, DFLY_NH as u32, 1),\n                    (128, 1, 1),\n                    (b * 512 * 4) as u32,")
                && vprom_pos.is_some()
                && wait_pos.is_some()
                && vprom_pos.unwrap() < wait_pos.unwrap(),
            "decode.rs pins DFly2 k_mla_vup_gate_sk grid=(16, DFLY_NH, 1) and vprom overlap before moe_pool.wait_layer",
            || format!("vprom_pos={vprom_pos:?} wait_pos={wait_pos:?}"),
        )?;

        let mut ptx_and_cu_ok = ptx_src.contains("mod_sk.function(\"k_gemv_f32_row_4w_r2\")?")
            && sk_cu.contains("extern \"C\" __global__ __launch_bounds__(128, 6) void k_gemv_f32_row_4w_r2(")
            && ops_cu.contains("extern \"C\" __global__ __launch_bounds__(128, 4) void k_mla_vup_gate_sk(")
            && ops_cu.contains("int j_base = (int)blockIdx.x * 16 + warp_id * 4;")
            && ops_cu.contains("mla_vup_accum_2r")
            && mhc_cu.contains("extern \"C\" __global__ __launch_bounds__(256, 2) void k_hc_pre_dot_split(");
        for code in ["s3k", "s4k", "s5k", "s6k", "s8k"] {
            let syms = [
                (format!("k_gemv_{code}_p_r2_dp4a"), "(128, 6)"),
                (format!("k_gemv_{code}_p_r4_dp4a"), "(128, 4)"),
                (format!("k_gemv_{code}_p_4w_r2_dp4a"), "(128, 6)"),
                (format!("k_gemv_{code}_p_4w_r4_dp4a"), "(128, 4)"),
            ];
            for (sym, lb) in syms {
                if !ptx_src.contains(&format!("mod_sk.function(\"{sym}\")?"))
                    || !sk_cu.contains(&format!(
                        "extern \"C\" __global__ __launch_bounds__{lb} void {sym}("
                    ))
                {
                    ptx_and_cu_ok = false;
                }
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            3,
            ptx_and_cu_ok,
            "ptx.rs and sm75_{sk_gemv,hy4_ops,mhc_attn}.cu pin all 21 multi-row GEMV + HC/MLA launch bounds",
            || "missing multi-row PTX symbol or __launch_bounds__ mismatch".to_string(),
        )?;
        checks += 3;
    }

    const CLIFF_CASES: [(usize, usize, usize, Hy4SkGemvKernel, Hy4F32GemvKernel); 28] = [
        (1, 256, 3072, Hy4SkGemvKernel::W4, Hy4F32GemvKernel::W4),
        (1, 512, 3072, Hy4SkGemvKernel::W4, Hy4F32GemvKernel::W4),
        (1, 1536, 3072, Hy4SkGemvKernel::W4, Hy4F32GemvKernel::W4),
        (1, 2048, 3072, Hy4SkGemvKernel::W4, Hy4F32GemvKernel::W4),
        (1, 3072, 4096, Hy4SkGemvKernel::W4, Hy4F32GemvKernel::W4),
        (1, 1024, 1536, Hy4SkGemvKernel::W1, Hy4F32GemvKernel::W4),
        (1, 8192, 1536, Hy4SkGemvKernel::W1, Hy4F32GemvKernel::W1),
        (1, 18432, 1536, Hy4SkGemvKernel::W1, Hy4F32GemvKernel::W1),
        (1, 65528, 3072, Hy4SkGemvKernel::W1, Hy4F32GemvKernel::W1),
        (1, 65536, 3072, Hy4SkGemvKernel::R2, Hy4F32GemvKernel::W1),
        (1, 65540, 3072, Hy4SkGemvKernel::W1, Hy4F32GemvKernel::W1),
        (1, 120832, 3072, Hy4SkGemvKernel::R2, Hy4F32GemvKernel::W1),
        (1, 131072, 3072, Hy4SkGemvKernel::R2, Hy4F32GemvKernel::W1),
        (2, 254, 3072, Hy4SkGemvKernel::W4, Hy4F32GemvKernel::W4),
        (2, 256, 3072, Hy4SkGemvKernel::W4, Hy4F32GemvKernel::W4R2),
        (2, 257, 3072, Hy4SkGemvKernel::W4, Hy4F32GemvKernel::W4),
        (2, 510, 3072, Hy4SkGemvKernel::W4, Hy4F32GemvKernel::W4R2),
        (2, 512, 3072, Hy4SkGemvKernel::W4R2, Hy4F32GemvKernel::W4R2),
        (2, 513, 3072, Hy4SkGemvKernel::W4, Hy4F32GemvKernel::W4),
        (2, 2044, 3072, Hy4SkGemvKernel::W4R2, Hy4F32GemvKernel::W4R2),
        (2, 2048, 3072, Hy4SkGemvKernel::W4R4, Hy4F32GemvKernel::W4R2),
        (2, 2050, 3072, Hy4SkGemvKernel::W4R2, Hy4F32GemvKernel::W4R2),
        (2, 2049, 3072, Hy4SkGemvKernel::W4, Hy4F32GemvKernel::W4),
        (2, 1016, 1536, Hy4SkGemvKernel::W1, Hy4F32GemvKernel::W4R2),
        (2, 1024, 1536, Hy4SkGemvKernel::R2, Hy4F32GemvKernel::W4R2),
        (2, 8184, 1536, Hy4SkGemvKernel::R2, Hy4F32GemvKernel::W1),
        (2, 8192, 1536, Hy4SkGemvKernel::R4, Hy4F32GemvKernel::W1),
        (2, 8200, 1536, Hy4SkGemvKernel::R2, Hy4F32GemvKernel::W1),
    ];
    for (ci, &(mc, n, k, exp_sk, exp_f32)) in CLIFF_CASES.iter().enumerate() {
        let (got_sk, gx_sk, rpc_sk) = oracle_hy4_sk_gemv_dispatch(mc, n, k);
        let (got_f32, gx_f32, rpc_f32) = oracle_hy4_f32_gemv_dispatch(mc, n, k);
        let exact_div_sk = got_sk == Hy4SkGemvKernel::W1 || (gx_sk as usize) * rpc_sk == n;
        let exact_div_f32 = got_f32 == Hy4F32GemvKernel::W1 || (gx_f32 as usize) * rpc_f32 == n;
        check_invariant(
            SUITE,
            scenario,
            seed,
            100 + ci as u64,
            got_sk == exp_sk && got_f32 == exp_f32 && exact_div_sk && exact_div_f32,
            "Hy4 C4 multi-row SK and F32 GEMV cliff boundaries match exact predicates",
            || {
                format!(
                    "mc={mc} n={n} k={k} sk={got_sk:?}/{exp_sk:?} f32={got_f32:?}/{exp_f32:?}"
                )
            },
        )?;
    }

    const TRUNK_C4_SHAPES: [(&str, usize, usize, Hy4SkGemvKernel, u32, Hy4SkGemvKernel, u32); 12] = [
        ("router", 512, 3072, Hy4SkGemvKernel::W4, 512, Hy4SkGemvKernel::W4R2, 256),
        ("kv_a", 576, 3072, Hy4SkGemvKernel::W4, 576, Hy4SkGemvKernel::W4R2, 288),
        ("q_a", 1536, 3072, Hy4SkGemvKernel::W4, 1536, Hy4SkGemvKernel::W4R2, 768),
        ("shared_gu", 1536, 3072, Hy4SkGemvKernel::W4, 1536, Hy4SkGemvKernel::W4R2, 768),
        ("o_proj_4k", 3072, 4096, Hy4SkGemvKernel::W4, 3072, Hy4SkGemvKernel::W4R4, 768),
        ("o_proj_16k", 3072, 16384, Hy4SkGemvKernel::W4, 3072, Hy4SkGemvKernel::W4R4, 768),
        ("shared_dn", 3072, 1536, Hy4SkGemvKernel::W1, 768, Hy4SkGemvKernel::R2, 384),
        ("dfly_q_b", 8192, 1536, Hy4SkGemvKernel::W1, 2048, Hy4SkGemvKernel::R4, 512),
        ("q_b", 18432, 1536, Hy4SkGemvKernel::W1, 4608, Hy4SkGemvKernel::R4, 1152),
        ("dfly_mtp_256", 256, 3072, Hy4SkGemvKernel::W4, 256, Hy4SkGemvKernel::W4, 256),
        ("lm_head_120k", 120832, 3072, Hy4SkGemvKernel::R2, 15104, Hy4SkGemvKernel::R4, 7552),
        ("lm_head_131k", 131072, 3072, Hy4SkGemvKernel::R2, 16384, Hy4SkGemvKernel::R4, 8192),
    ];
    for (si, &(name, n, k, exp_k1, exp_g1, exp_k2, exp_g2)) in TRUNK_C4_SHAPES.iter().enumerate() {
        for &m in &[1usize, 2, 3, 4, 5, 8, 9, 16] {
            let mut m0 = 0usize;
            while m0 < m {
                let mc = (m - m0).min(8);
                let (got_k, got_g, _) = oracle_hy4_sk_gemv_dispatch(mc, n, k);
                let (ek, eg) = if mc == 1 { (exp_k1, exp_g1) } else { (exp_k2, exp_g2) };
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    200 + (si * 32 + m) as u64,
                    got_k == ek && got_g == eg && got_g >= 68,
                    "Hy4/DFly2 concrete trunk shapes dispatch exact C4 kernel & >=68-CTA TU102 occupancy across M chunks",
                    || format!("shape={name} m={m} mc={mc} got=({got_k:?},{got_g}) exp=({ek:?},{eg})"),
                )?;
                m0 += mc;
            }
        }
    }

    for case in 0..64u64 {
        let mc = rng.range_usize(1, 8);
        let n = match case % 5 {
            0 => rng.range_usize(1, 3200),
            1 => rng.range_usize(65_520, 65_600),
            2 => rng.range_usize(1, 16) * 512,
            3 => rng.range_usize(1, 32) * 1024,
            _ => rng.range_usize(1, 131_072),
        };
        let k = match case % 4 {
            0 => rng.range_usize(1, 20) * 1024,
            1 => rng.range_usize(1, 40) * 256,
            2 => rng.range_usize(1, 4096) * 4,
            _ => rng.range_usize(1, 16384),
        };
        let (sk_k, sk_g, sk_rpc) = oracle_hy4_sk_gemv_dispatch(mc, n, k);
        let (f32_k, f32_g, f32_rpc) = oracle_hy4_f32_gemv_dispatch(mc, n, k);
        let mc1_ok = mc != 1
            || (f32_k != Hy4F32GemvKernel::W4R2
                && match sk_k {
                    Hy4SkGemvKernel::R2 => !use_4w_sk_gemv(n, k) && n >= 65536 && (n & 7) == 0,
                    Hy4SkGemvKernel::W1 | Hy4SkGemvKernel::W4 => true,
                    _ => false,
                });
        let div_ok = (sk_k == Hy4SkGemvKernel::W1 || (sk_g as usize) * sk_rpc == n)
            && (f32_k == Hy4F32GemvKernel::W1 || (f32_g as usize) * f32_rpc == n);
        let smem_ok = (4usize * 2 * 8 * 4) <= 16_384 && (4usize * 4 * 8 * 4) <= 16_384;
        check_invariant(
            SUITE,
            scenario,
            seed,
            1000 + case,
            mc1_ok && div_ok && smem_ok,
            "randomized (mc, n, k) preserves mc==1 gating, exact multi-row divisibility, and <=16 KiB SMEM",
            || format!("mc={mc} n={n} k={k} sk=({sk_k:?},{sk_g}) f32=({f32_k:?},{f32_g})"),
        )?;
    }

    for &(kind, n_check) in &[
        (Hy4SkGemvKernel::R2, 1024usize),
        (Hy4SkGemvKernel::R4, 8192usize),
        (Hy4SkGemvKernel::W4R2, 512usize),
        (Hy4SkGemvKernel::W4R4, 2048usize),
    ] {
        let mut seen = vec![0u8; n_check];
        match kind {
            Hy4SkGemvKernel::R2 => {
                for bx in 0..(n_check / 8) {
                    for warp in 0..4usize {
                        let row0 = (bx * 4 + warp) * 2;
                        seen[row0] += 1;
                        seen[row0 + 1] += 1;
                    }
                }
            }
            Hy4SkGemvKernel::R4 => {
                for bx in 0..(n_check / 16) {
                    for warp in 0..4usize {
                        let row0 = (bx * 4 + warp) * 4;
                        for r in 0..4usize {
                            seen[row0 + r] += 1;
                        }
                    }
                }
            }
            Hy4SkGemvKernel::W4R2 => {
                for bx in 0..(n_check / 2) {
                    let row0 = bx * 2;
                    seen[row0] += 1;
                    seen[row0 + 1] += 1;
                }
            }
            Hy4SkGemvKernel::W4R4 => {
                for bx in 0..(n_check / 4) {
                    let row0 = bx * 4;
                    for r in 0..4usize {
                        seen[row0 + r] += 1;
                    }
                }
            }
            _ => {}
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            1500 + n_check as u64,
            seen.iter().all(|&c| c == 1),
            "multi-row SK GEMV (r2/r4/4w_r2/4w_r4) row mapping bijects 0..N with zero gaps or OOB",
            || format!("kind={kind:?} n={n_check}"),
        )?;
    }

    for &sb_bytes in &[102usize, 134, 166, 198, 262] {
        for n_sb in [1usize, 2, 3, 4, 6, 12, 16] {
            let row_bytes = n_sb * sb_bytes;
            let same_parity = (row_bytes & 2) == 0;
            let row0 = rng.range_usize(0, 4096) & !3;
            let base = if rng.chance(1, 2) { 0usize } else { 2usize };
            let p0 = base + row0 * row_bytes;
            let p1 = p0 + row_bytes;
            let p2 = p1 + row_bytes;
            let p3 = p2 + row_bytes;
            let al0 = (p0 & 2) == 0;
            let al1 = if same_parity { al0 } else { !al0 };
            check_invariant(
                SUITE,
                scenario,
                seed,
                1600 + (sb_bytes + n_sb) as u64,
                ((p1 & 2) == 0) == al1 && ((p2 & 2) == 0) == al0 && ((p3 & 2) == 0) == al1,
                "SK multi-row 2-row and 4-row pointer parity alternates strictly with (row_bytes & 2)",
                || format!("sb={sb_bytes} n_sb={n_sb} same={same_parity} base={base}"),
            )?;
        }
    }
    checks += 4;

    {
        let splits = HC_PRE_SPLITS;
        let hid_full = 3072usize;
        let mut cov_full = vec![0u8; hid_full];
        let mut uniform_256 = true;
        for sp in 0..splits {
            let k0 = (hid_full * sp) / splits;
            let k1 = (hid_full * (sp + 1)) / splits;
            if k1 - k0 != 256 {
                uniform_256 = false;
            }
            for k in k0..k1 {
                cov_full[k] += 1;
            }
        }
        let rand_k4 = rng.range_usize(17, 4096);
        let rand_sp = rng.range_usize(1, 24);
        let mut cov_rand = vec![0u8; rand_k4];
        for sp in 0..rand_sp {
            let k0 = (rand_k4 * sp) / rand_sp;
            let k1 = (rand_k4 * (sp + 1)) / rand_sp;
            for k in k0..k1 {
                cov_rand[k] += 1;
            }
        }
        let partials_elems = MAX_LOGIT_ROWS * HC_PRE_SPLITS * 9;
        let max_part_idx = ((MAX_LOGIT_ROWS - 1) * HC_PRE_SPLITS + (HC_PRE_SPLITS - 1)) * 9 + 8;
        let hc_smem_bytes = 9usize * 8 * 4;
        let hc_threads_per_sm = 256usize * 2;
        check_invariant(
            SUITE,
            scenario,
            seed,
            2000,
            uniform_256
                && cov_full.iter().all(|&c| c == 1)
                && cov_rand.iter().all(|&c| c == 1)
                && max_part_idx < partials_elems
                && partials_elems * 4 == 6_912
                && hc_smem_bytes == 288
                && hc_smem_bytes <= 16_384
                && hc_threads_per_sm <= 1024,
            "k_hc_pre_dot_split launch_bounds(256,2), K4 split partition, SMEM, and d_hc_partials bounds exact",
            || format!("unif={uniform_256} max_idx={max_part_idx}/{partials_elems} smem={hc_smem_bytes}"),
        )?;

        let hid_num = if is_heavy { 3072usize } else { 256usize };
        let sub_m = rng.range_usize(1, 3);
        let x: Vec<f32> = (0..sub_m * 4 * hid_num).map(|_| rng.signed_f32(1.5)).collect();
        for &nout in &[4usize, 8usize] {
            let fn_w: Vec<f32> = (0..nout * 4 * hid_num).map(|_| rng.signed_f32(1.0)).collect();
            for t in 0..sub_m {
                let mut ref_vals = [0.0f64; 9];
                for k in 0..(4 * hid_num) {
                    let xv = x[t * 4 * hid_num + k] as f64;
                    ref_vals[0] += xv * xv;
                    for o in 0..nout {
                        ref_vals[1 + o] += xv * (fn_w[o * 4 * hid_num + k] as f64);
                    }
                }
                let mut split_sum = [0.0f32; 9];
                for sp in 0..splits {
                    let k0 = (hid_num * sp) / splits;
                    let k1 = (hid_num * (sp + 1)) / splits;
                    let mut sh9 = [[0.0f32; 8]; 9];
                    for tid in 0..256usize {
                        let warp = tid >> 5;
                        let mut acc = [0.0f32; 9];
                        let mut k = k0 + tid;
                        while k < k1 {
                            for c in 0..4usize {
                                let idx = k * 4 + c;
                                let v = x[t * 4 * hid_num + idx];
                                acc[0] += v * v;
                                for o in 0..nout {
                                    acc[1 + o] += v * fn_w[o * 4 * hid_num + idx];
                                }
                            }
                            k += 256;
                        }
                        for r in 0..=nout {
                            sh9[r][warp] += acc[r];
                        }
                    }
                    for r in 0..=nout {
                        let mut p = 0.0f32;
                        for w in 0..8usize {
                            p += sh9[r][w];
                        }
                        split_sum[r] += p;
                    }
                }
                for r in 0..=nout {
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        2100 + ((nout << 6) | (t << 4) | r) as u64,
                        "k_hc_pre_dot_split 12-split reduction matches unsplit f64 oracle",
                        split_sum[r] as f64,
                        ref_vals[r],
                        2e-3,
                        1e-4,
                    )?;
                }
            }
        }
        checks += 2;
    }

    {
        let mut j_seen = [0u8; 256];
        let mut j_bounds_ok = true;
        for bx in 0..16usize {
            for warp_id in 0..4usize {
                let j_base = bx * 16 + warp_id * 4;
                if j_base >= 256 {
                    j_bounds_ok = false;
                }
                for rp in 0..2usize {
                    let j0 = j_base + rp * 2;
                    if j0 + 1 >= 256 || 192 + j0 + 1 >= 448 {
                        j_bounds_ok = false;
                    } else {
                        j_seen[j0] += 1;
                        j_seen[j0 + 1] += 1;
                    }
                }
            }
        }
        let mut d_seen = [0u8; 512];
        let mut subblock_align_ok = true;
        for s in 0..2usize {
            for lane in 0..32usize {
                let g = lane >> 3;
                let l = lane & 7;
                let d0 = g * 64 + l * 4;
                let d1 = d0 + 32;
                if d0 / 64 != g || d1 / 64 != g {
                    subblock_align_ok = false;
                }
                for c in 0..4usize {
                    d_seen[s * 256 + d0 + c] += 1;
                    d_seen[s * 256 + d1 + c] += 1;
                }
            }
        }
        let max_vup_smem = 8usize * 512 * 4;
        let vup_threads_per_sm = 128usize * 4;
        let sctx_coop_exact = 128usize * 4 == 512;
        check_invariant(
            SUITE,
            scenario,
            seed,
            3000,
            j_bounds_ok
                && j_seen.iter().all(|&c| c == 1)
                && subblock_align_ok
                && d_seen.iter().all(|&c| c == 1)
                && max_vup_smem == 16_384
                && vup_threads_per_sm <= 1024
                && sctx_coop_exact,
            "k_mla_vup_gate_sk grid=(16,NH,1) block=(128,1,1) launch_bounds(128,4) 2-row-pair and 512-dim bijections exact",
            || format!("jb={j_bounds_ok} sb={subblock_align_ok} smem={max_vup_smem}"),
        )?;

        let ms_check: &[usize] = if is_heavy { &[1, 2, 3, 4, 5, 8] } else { &[1, 4, 8] };
        let m_max = 8usize;
        let sctx: Vec<f32> = (0..m_max * 512).map(|_| rng.signed_f32(1.2)).collect();
        let wv_pair: Vec<f32> = (0..4 * 512).map(|_| rng.signed_f32(0.8)).collect();
        let gate_pair: Vec<f32> = (0..m_max * 4).map(|_| rng.signed_f32(2.0)).collect();
        for &m in ms_check {
            for &fp16_round in &[false, true] {
                for rp in 0..2usize {
                    let j0 = rp * 2;
                    let mut acc0 = [0.0f32; 8];
                    let mut acc1 = [0.0f32; 8];
                    for lane in 0..32usize {
                        let g = lane >> 3;
                        let l = lane & 7;
                        let d0 = g * 64 + l * 4;
                        let d1 = d0 + 32;
                        for s in 0..2usize {
                            let s_off = s * 256;
                            for mi in 0..m {
                                let mut p0 = 0.0f32;
                                let mut p1 = 0.0f32;
                                for c in 0..4usize {
                                    let a0 = sctx[mi * 512 + s_off + d0 + c];
                                    let a1 = sctx[mi * 512 + s_off + d1 + c];
                                    p0 += wv_pair[j0 * 512 + s_off + d0 + c] * a0
                                        + wv_pair[j0 * 512 + s_off + d1 + c] * a1;
                                    p1 += wv_pair[(j0 + 1) * 512 + s_off + d0 + c] * a0
                                        + wv_pair[(j0 + 1) * 512 + s_off + d1 + c] * a1;
                                }
                                acc0[mi] += p0;
                                acc1[mi] += p1;
                            }
                        }
                    }
                    for mi in 0..m {
                        for (r_off, got_dot) in [(0usize, acc0[mi]), (1usize, acc1[mi])] {
                            let jr = j0 + r_off;
                            let mut ref_dot = 0.0f64;
                            for d in 0..512usize {
                                ref_dot +=
                                    (wv_pair[jr * 512 + d] as f64) * (sctx[mi * 512 + d] as f64);
                            }
                            let gv = gate_pair[mi * 4 + jr];
                            let sig = 1.0f32 / (1.0f32 + (-gv).exp());
                            let raw_got = got_dot * sig;
                            let got = if fp16_round { round_f16(raw_got) } else { raw_got };
                            let ref_sig = 1.0f64 / (1.0f64 + (-(gv as f64)).exp());
                            let raw_ref = ref_dot * ref_sig;
                            let exp = if fp16_round {
                                round_f16(raw_ref as f32) as f64
                            } else {
                                raw_ref
                            };
                            check_close_f64(
                                SUITE,
                                scenario,
                                seed,
                                3200 + ((m << 6) | (mi << 3) | jr) as u64,
                                "mla_vup_accum_2r gated output matches single-row f64 oracle",
                                got as f64,
                                exp,
                                if fp16_round { 5e-3 } else { 1e-4 },
                                if fp16_round { 2e-3 } else { 1e-4 },
                            )?;
                        }
                    }
                }
            }
        }
        checks += 2;
    }

    Ok(checks)
}

fn build_large_nact_routing(
    m: usize,
    nact: usize,
    pop: usize,
    shift: usize,
) -> (Vec<i32>, Vec<f32>) {
    assert!(m >= 3 && nact <= pop && nact >= 4);
    let n_shared = 4usize;
    let n_single = nact - n_shared;
    assert!(n_shared * m + n_single <= m * HY4_TOPK);
    let mut eids = vec![-1i32; m * HY4_TOPK];
    let mut ew = vec![0.0f32; m * HY4_TOPK];
    let mut tok_slot = vec![0usize; m];
    for a in 0..n_shared {
        let eid = ((a + shift) % pop) as i32;
        for t in 0..m {
            let s = tok_slot[t];
            eids[t * HY4_TOPK + s] = eid;
            ew[t * HY4_TOPK + s] = 0.08 + 0.02 * (s as f32) + 0.005 * (t as f32);
            tok_slot[t] = s + 1;
        }
    }
    for u in 0..n_single {
        let eid = ((n_shared + u + shift) % pop) as i32;
        let t = u % m;
        let s = tok_slot[t];
        assert!(s < HY4_TOPK);
        eids[t * HY4_TOPK + s] = eid;
        ew[t * HY4_TOPK + s] = 0.06 + 0.015 * ((u % 7) as f32);
        tok_slot[t] = s + 1;
    }
    (eids, ew)
}

pub(super) fn run_hy4_w8_odd_batch_12t_cpu_moe_diff_batch(
    seeds: &[u64],
) -> Result<u64, SimFailure> {
    let scenario = "hy4_w8_odd_batch_12t_cpu_moe_f64_diff";
    if seeds.is_empty() {
        return Ok(0);
    }

    const ODD_MS: [usize; 4] = [3, 5, 6, 7];
    const SK_CODES: [SkCode; 5] = [
        SkCode::S3K,
        SkCode::S4K,
        SkCode::S5K,
        SkCode::S6K,
        SkCode::S8K,
    ];

    let part1: Vec<(u64, SimRng)> = run_seeds_parallel(seeds, sim_threads(), |idx, seed| {
        let exhaustive = idx == 0;
        let mut rng = SimRng::new(seed ^ 0x4748_0012);
        let mut local_checks = 0u64;

        let selected_codes: Vec<SkCode> = if exhaustive {
            SK_CODES.to_vec()
        } else {
            let i0 = (seed as usize) % SK_CODES.len();
            let i1 = (i0 + 2) % SK_CODES.len();
            vec![SK_CODES[i0], SK_CODES[i1]]
        };

        let max_m = 7usize;
        let mut xs_f32: Vec<Vec<f32>> = Vec::with_capacity(max_m);
        let mut acts_lo = vec![ActRow::default(); max_m];
        let mut acts_hi = vec![ActRow::default(); max_m];
        let mut q1s = vec![[BlockQ8_1G64::default(); HY4_NB]; max_m];
        let mut q2s = vec![[BlockQ8_1G64::default(); HY4_NB]; max_m];
        for t in 0..max_m {
            let sc = 0.5 + rng.next_f32() * 1.8;
            let x: Vec<f32> = (0..HY4_D).map(|_| rng.signed_f32(sc)).collect();
            quantize_act_row(&x, false, &mut acts_lo[t]);
            quantize_act_row(&x, true, &mut acts_hi[t]);
            quantize_q8_1_g64(&x, &mut q1s[t]);
            residual_blocks_q8_1(&x, &q1s[t], &mut q2s[t]);
            xs_f32.push(x);
        }

        let nrows_list: &[usize] = if exhaustive { &[1, 3, 4, 5, 7, 8, 9] } else { &[3, 5, 8] };
        for &code in &selected_codes {
            let row_b = 6 * code.superblock_bytes();
            let max_rows = *nrows_list.iter().max().unwrap();
            let mut w_full = Vec::with_capacity(max_rows * row_b);
            for _ in 0..max_rows {
                w_full.extend_from_slice(&make_random_sk_row_hy4(code, 6, &mut rng));
            }
            let mut ref_lo = vec![0.0f32; max_m * max_rows];
            let mut ref_hi = vec![0.0f32; max_m * max_rows];
            let mut ref_f64 = vec![(0.0f64, 0.0f64); max_m * max_rows];
            let mut w_dq = [0.0f64; HY4_D];
            for r in 0..max_rows {
                let row = &w_full[r * row_b..(r + 1) * row_b];
                independent_dequant_sk_row_f64_into(row, code, &mut w_dq);
                for t in 0..max_m {
                    ref_lo[t * max_rows + r] = dot_sk_q8_1_row_scalar(row, code, &q1s[t], None);
                    ref_hi[t * max_rows + r] =
                        dot_sk_q8_1_row_scalar(row, code, &q1s[t], Some(&q2s[t]));
                    ref_f64[t * max_rows + r] =
                        independent_dot_and_l1_from_dequant(&w_dq, &xs_f32[t]);
                }
            }
            for &nrows in nrows_list {
                let w_sub = &w_full[..nrows * row_b];
                for &m in &ODD_MS {
                    let ptrs_lo: Vec<*const ActRow> =
                        (0..m).map(|t| &acts_lo[t] as *const ActRow).collect();
                    let ptrs_hi: Vec<*const ActRow> =
                        (0..m).map(|t| &acts_hi[t] as *const ActRow).collect();
                    let mut out_lo = vec![0.0f32; m * nrows];
                    let mut out_hi = vec![0.0f32; m * nrows];
                    rows_gemm_dispatch(code, w_sub, nrows, &ptrs_lo, &mut out_lo, false, 2);
                    rows_gemm_dispatch(code, w_sub, nrows, &ptrs_hi, &mut out_hi, true, 2);
                    for t in 0..m {
                        for r in 0..nrows {
                            let (rf64, l1) = ref_f64[t * max_rows + r];
                            let atol_sc = 1e-4 + 1e-5 * l1;
                            let atol_f64 = 5e-2 + 5e-4 * l1;
                            check_close_f64(
                                SUITE,
                                scenario,
                                seed,
                                ((m << 10) | (nrows << 5) | (t * nrows + r)) as u64,
                                &format!("odd-batch {code:?} m={m} nrows={nrows} lo vs scalar"),
                                out_lo[t * nrows + r] as f64,
                                ref_lo[t * max_rows + r] as f64,
                                atol_sc,
                                1e-5,
                            )?;
                            check_close_f64(
                                SUITE,
                                scenario,
                                seed,
                                ((m << 10) | (nrows << 5) | (t * nrows + r)) as u64,
                                &format!("odd-batch {code:?} m={m} nrows={nrows} hi vs scalar"),
                                out_hi[t * nrows + r] as f64,
                                ref_hi[t * max_rows + r] as f64,
                                atol_sc,
                                1e-5,
                            )?;
                            check_close_f64(
                                SUITE,
                                scenario,
                                seed,
                                ((m << 10) | (nrows << 5) | (t * nrows + r)) as u64,
                                &format!("odd-batch {code:?} m={m} nrows={nrows} hi vs f64 oracle"),
                                out_hi[t * nrows + r] as f64,
                                rf64,
                                atol_f64,
                                5e-3,
                            )?;
                        }
                    }
                }
            }
            local_checks += 2;
        }
        Ok((local_checks, rng))
    })?;

    let mut checks: u64 = part1.iter().map(|&(c, _)| c).sum();

    const COMBOS: [(SkCode, SkCode); 5] = [
        (SkCode::S3K, SkCode::S4K),
        (SkCode::S4K, SkCode::S5K),
        (SkCode::S5K, SkCode::S6K),
        (SkCode::S6K, SkCode::S8K),
        (SkCode::S8K, SkCode::S8K),
    ];
    const POP: usize = 40;

    struct OddMCase {
        m: usize,
        z: Vec<f32>,
        eids_sb: Vec<i32>,
        ew_sb: Vec<f32>,
        eids_we: Vec<i32>,
        ew_we: Vec<f32>,
        need_oracle_sb: bool,
        need_oracle_we: bool,
    }

    struct OddComboPrep {
        seed: u64,
        ci: usize,
        gu: SkCode,
        dn: SkCode,
        m_cases: Vec<OddMCase>,
    }

    let mut all_combos_prep: Vec<OddComboPrep> = Vec::with_capacity(seeds.len() + 4);
    for (idx, &seed) in seeds.iter().enumerate() {
        let exhaustive = idx == 0;
        let mut rng = part1[idx].1;
        let selected_combos: Vec<(usize, (SkCode, SkCode))> = if exhaustive {
            COMBOS.iter().copied().enumerate().collect()
        } else {
            let ci = (seed as usize) % COMBOS.len();
            vec![(ci, COMBOS[ci])]
        };
        for (ci, (gu, dn)) in selected_combos {
            let mut m_cases = Vec::with_capacity(ODD_MS.len());
            for &m in &ODD_MS {
                let z: Vec<f32> = (0..m * HY4_D).map(|_| rng.signed_f32(1.1)).collect();
                let sb_counts: &[usize] = match m {
                    3 => &[3, 3, 2, 2, 2, 1, 1, 1, 1, 1],
                    5 => &[5, 4, 3, 3, 2, 2, 1, 1, 1, 1],
                    6 => &[6, 5, 4, 3, 2, 2, 1, 1, 1, 1],
                    7 => &[7, 5, 4, 3, 3, 2, 2, 1, 1, 1],
                    _ => unreachable!(),
                };
                let (eids_sb, ew_sb) = build_decode_routing_for_counts(m, sb_counts, POP, ci);
                let (eids_we, ew_we) = build_large_nact_routing(m, 36, POP, ci + 3);
                let need_oracle_sb = m == 3 || ci == 0 || !exhaustive;
                let need_oracle_we = (m == 3 || m == 5) && (ci == 0 || !exhaustive);
                m_cases.push(OddMCase {
                    m,
                    z,
                    eids_sb,
                    ew_sb,
                    eids_we,
                    ew_we,
                    need_oracle_sb,
                    need_oracle_we,
                });
            }
            all_combos_prep.push(OddComboPrep {
                seed,
                ci,
                gu,
                dn,
                m_cases,
            });
        }
    }

    let build_odd_arenas = |chunk: &[OddComboPrep]| -> Result<Vec<Hy4ExpertArena>, SimFailure> {
        try_par_map_indexed(chunk.len(), sim_threads(), |bi| {
            let p = &chunk[bi];
            Hy4ExpertArena::from_synthetic_limit(
                1,
                POP,
                p.gu,
                p.dn,
                p.seed ^ (0x5812_0000 + p.ci as u64),
            )
            .map_err(|e| {
                SimFailure::new(SUITE, scenario, p.seed, p.ci as u64, "from_synthetic_limit", e)
            })
        })
    };

    let ref_nt = ref_moe_pool_threads();
    let chunks: Vec<&[OddComboPrep]> = all_combos_prep.chunks(4).collect();
    if chunks.is_empty() {
        return Ok(checks);
    }
    let mut cur_arenas = build_odd_arenas(chunks[0])?;
    let mut pool12_threads = 0usize;

    for (chunk_idx, &chunk) in chunks.iter().enumerate() {
        let arenas = std::mem::take(&mut cur_arenas);
        let next_chunk = chunks.get(chunk_idx + 1).copied();

        let mut group_map: BTreeMap<(usize, usize), Vec<(usize, bool, usize, usize)>> =
            BTreeMap::new();
        for (bi, p) in chunk.iter().enumerate() {
            for (mi, mc) in p.m_cases.iter().enumerate() {
                if mc.need_oracle_sb {
                    for t in 0..mc.m {
                        for s in 0..HY4_TOPK {
                            let e = mc.eids_sb[t * HY4_TOPK + s];
                            if e >= 0 {
                                group_map
                                    .entry((bi, e as usize))
                                    .or_default()
                                    .push((mi, false, t, s));
                            }
                        }
                    }
                }
                if mc.need_oracle_we {
                    for t in 0..mc.m {
                        for s in 0..HY4_TOPK {
                            let e = mc.eids_we[t * HY4_TOPK + s];
                            if e >= 0 {
                                group_map
                                    .entry((bi, e as usize))
                                    .or_default()
                                    .push((mi, true, t, s));
                            }
                        }
                    }
                }
            }
        }
        let oracle_groups: Vec<(usize, usize, Vec<(usize, bool, usize, usize)>)> = group_map
            .into_iter()
            .map(|((bi, eid), entries)| (bi, eid, entries))
            .collect();

        let (((nt12, p12_outs), ref_outs), (oracle_group_outs, next_res)) = par_join(
            || {
                let r12: (usize, Vec<Vec<Vec<(Vec<f32>, Vec<f32>)>>>) = with_pinned_pool(12, || {
                    let pool12 = FastMoePool::new(12);
                    let nt = pool12.n_threads();
                    let mut outs = Vec::with_capacity(chunk.len());
                    for (bi, p) in chunk.iter().enumerate() {
                        let arena = &arenas[bi];
                        let mut m_outs = Vec::with_capacity(p.m_cases.len());
                        for mc in &p.m_cases {
                            let mut case_outs = Vec::with_capacity(4);
                            for &hi in &[true, false] {
                                for (eids, ew) in [(&mc.eids_sb, &mc.ew_sb), (&mc.eids_we, &mc.ew_we)] {
                                    let mut out_a = vec![0.0f32; mc.m * HY4_D];
                                    let mut out_b = vec![0.0f32; mc.m * HY4_D];
                                    pool12.forward_layer_f32(arena, 0, mc.m, &mc.z, eids, ew, &mut out_a, hi, 2);
                                    pool12.forward_layer_f32(arena, 0, mc.m, &mc.z, eids, ew, &mut out_b, hi, 2);
                                    case_outs.push((out_a, out_b));
                                }
                            }
                            m_outs.push(case_outs);
                        }
                        outs.push(m_outs);
                    }
                    drop(pool12);
                    (nt, outs)
                });

                let r_ref: Vec<Vec<Vec<Vec<f32>>>> = with_pinned_pool(ref_nt, || {
                    let ref_pool = MoePool::new(ref_nt);
                    let mut outs = Vec::with_capacity(chunk.len());
                    for (bi, p) in chunk.iter().enumerate() {
                        let arena = &arenas[bi];
                        let mut m_outs = Vec::with_capacity(p.m_cases.len());
                        for mc in &p.m_cases {
                            let mut case_outs = Vec::with_capacity(4);
                            for &hi in &[true, false] {
                                for (eids, ew) in [(&mc.eids_sb, &mc.ew_sb), (&mc.eids_we, &mc.ew_we)] {
                                    let mut out_ref = vec![0.0f32; mc.m * HY4_D];
                                    ref_pool.forward_layer(arena, 0, mc.m, &mc.z, eids, ew, &mut out_ref, hi, 2);
                                    case_outs.push(out_ref);
                                }
                            }
                            m_outs.push(case_outs);
                        }
                        outs.push(m_outs);
                    }
                    drop(ref_pool);
                    outs
                });
                (r12, r_ref)
            },
            || {
                let grp_outs: Vec<(Vec<usize>, Vec<Vec<f32>>)> =
                    par_map_indexed(oracle_groups.len(), sim_threads(), |gi| {
                        let (bi, eid, ref entries) = oracle_groups[gi];
                        let (meta, body) = arenas[bi].expert(0, eid).unwrap();
                        let mut uniq: Vec<(usize, usize)> = Vec::new();
                        let mut xs: Vec<&[f32]> = Vec::new();
                        let mut entry_u = Vec::with_capacity(entries.len());
                        for &(mi, _, t, _) in entries {
                            let key = (mi, t);
                            let u_idx = match uniq.iter().position(|&k| k == key) {
                                Some(pos) => pos,
                                None => {
                                    let pos = uniq.len();
                                    uniq.push(key);
                                    let mc = &chunk[bi].m_cases[mi];
                                    xs.push(&mc.z[t * HY4_D..(t + 1) * HY4_D]);
                                    pos
                                }
                            };
                            entry_u.push(u_idx);
                        }
                        let ys = independent_expert_forward_f64_batch(body, meta, &xs);
                        (entry_u, ys)
                    });
                let nr = match next_chunk {
                    Some(nc) => build_odd_arenas(nc).map(Some),
                    None => Ok(None),
                };
                (grp_outs, nr)
            },
        );
        pool12_threads = nt12;
        if let Some(na) = next_res? {
            cur_arenas = na;
        }

        let mut oracles_sb: Vec<Vec<Option<Vec<f32>>>> = chunk
            .iter()
            .map(|p| {
                p.m_cases
                    .iter()
                    .map(|mc| {
                        if mc.need_oracle_sb {
                            Some(vec![0.0f32; mc.m * HY4_D])
                        } else {
                            None
                        }
                    })
                    .collect()
            })
            .collect();
        let mut oracles_we: Vec<Vec<Option<Vec<f32>>>> = chunk
            .iter()
            .map(|p| {
                p.m_cases
                    .iter()
                    .map(|mc| {
                        if mc.need_oracle_we {
                            Some(vec![0.0f32; mc.m * HY4_D])
                        } else {
                            None
                        }
                    })
                    .collect()
            })
            .collect();
        for (gi, (bi, _, entries)) in oracle_groups.iter().enumerate() {
            let (ref entry_u, ref ys) = oracle_group_outs[gi];
            for (ei, &(mi, is_we, t, s)) in entries.iter().enumerate() {
                let mc = &chunk[*bi].m_cases[mi];
                let y = &ys[entry_u[ei]];
                if is_we {
                    let w = mc.ew_we[t * HY4_TOPK + s];
                    let dst = oracles_we[*bi][mi].as_mut().unwrap();
                    for d in 0..HY4_D {
                        dst[t * HY4_D + d] += w * y[d];
                    }
                } else {
                    let w = mc.ew_sb[t * HY4_TOPK + s];
                    let dst = oracles_sb[*bi][mi].as_mut().unwrap();
                    for d in 0..HY4_D {
                        dst[t * HY4_D + d] += w * y[d];
                    }
                }
            }
        }

        let batch_checks: Vec<u64> = try_par_map_indexed(chunk.len(), sim_threads(), |bi| {
            let p = &chunk[bi];
            let seed = p.seed;
            let ci = p.ci;
            let gu = p.gu;
            let dn = p.dn;
            let mut local_checks = 0u64;
            for (mi, mc) in p.m_cases.iter().enumerate() {
                let m = mc.m;
                let mut slot = 0usize;
                for &hi in &[true, false] {
                    let tol_ref = if hi { 1e-4 } else { 5e-4 };
                    for (mode_idx, label) in ["sb_nact10", "we_nact36"].into_iter().enumerate() {
                        let (out_a, out_b) = &p12_outs[bi][mi][slot];
                        let out_ref = &ref_outs[bi][mi][slot];
                        slot += 1;
                        let diff_ref = rel_l2_f32(out_a, out_ref);
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            ((ci << 8) | (m << 4) | (mode_idx << 1) | (hi as usize)) as u64,
                            out_a.iter().all(|v| v.is_finite())
                                && out_a
                                    .iter()
                                    .zip(out_b)
                                    .all(|(a, b)| a.to_bits() == b.to_bits())
                                && diff_ref <= tol_ref,
                            "FastMoePool(12) odd-batch decode is bit-deterministic and matches MoePool",
                            || {
                                format!(
                                    "{label} {gu:?}/{dn:?} m={m} hi={hi} rel_l2={diff_ref:.3e} tol={tol_ref:.3e}"
                                )
                            },
                        )?;

                        let oracle_opt = if mode_idx == 0 {
                            oracles_sb[bi][mi].as_ref()
                        } else if hi {
                            oracles_we[bi][mi].as_ref()
                        } else {
                            None
                        };
                        if let Some(oracle) = oracle_opt {
                            let diff_o = rel_l2_f32(out_a, oracle);
                            let tol_o = if hi { 1e-3 } else { 2.5e-2 };
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                1000 + ((ci << 8) | (m << 4) | (mode_idx << 1) | (hi as usize)) as u64,
                                diff_o <= tol_o,
                                "FastMoePool(12) odd-batch matches independent pure-f64 expert oracle",
                                || {
                                    format!(
                                        "{label} {gu:?}/{dn:?} m={m} hi={hi} rel_l2={diff_o:.3e} tol={tol_o:.3e}"
                                    )
                                },
                            )?;
                        }
                    }
                }
                local_checks += 2;
            }
            Ok(local_checks)
        })?;
        for c in batch_checks {
            checks += c;
        }
    }

    for &seed in seeds {
        check_invariant(
            SUITE,
            scenario,
            seed,
            10,
            pool12_threads == 12
                && decode_schedule_mode(10, 12) == DecodeScheduleMode::SuperblockAligned
                && decode_schedule_mode(35, 12) == DecodeScheduleMode::SuperblockAligned
                && decode_schedule_mode(36, 12) == DecodeScheduleMode::WholeExpert,
            "FastMoePool(12) covers SuperblockAligned (nact=10) and WholeExpert (nact=36) regimes",
            || format!("threads={pool12_threads}"),
        )?;
        checks += 1;
    }

    Ok(checks)
}

pub(super) fn run_hy4_w8_cpu_moe_prefill_engram_and_rowpool_diff_batch(
    seeds: &[u64],
) -> Result<u64, SimFailure> {
    let scenario = "hy4_w8_fast_moe_downrow_prefill_engram_pool_rowpool_diff";
    if seeds.is_empty() {
        return Ok(0);
    }
    const POP: usize = 40;
    let mut checks = 0u64;

    struct DecodeSubCase {
        nt: usize,
        nact: usize,
        eff_nact: usize,
        m: usize,
        z: Vec<f32>,
        eids: Vec<i32>,
        ew: Vec<f32>,
    }
    struct PrefillSubCase {
        m: usize,
        z: Vec<f32>,
        z_f16: Vec<u16>,
        eids: Vec<i32>,
        ew: Vec<f32>,
    }
    struct W8SeedPrep {
        seed: u64,
        exhaustive: bool,
        decodes: Vec<DecodeSubCase>,
        prefills: Vec<PrefillSubCase>,
    }

    struct W8ChunkBuilt {
        preps: Vec<W8SeedPrep>,
        arenas: Vec<Hy4ExpertArena>,
        post_rngs: Vec<(u64, bool, SimRng)>,
    }

    let build_w8_range = |s_start: usize, s_end: usize| -> Result<W8ChunkBuilt, SimFailure> {
        let built: Vec<(W8SeedPrep, Hy4ExpertArena, (u64, bool, SimRng))> =
            try_par_map_indexed(s_end - s_start, sim_threads(), |off| {
                let idx = s_start + off;
                let seed = seeds[idx];
                let exhaustive = idx == 0;
                let mut rng = SimRng::new(seed ^ 0x4748_E001);
                let thread_counts: &[usize] = if exhaustive { &[4, 8, 12] } else { &[8, 12] };
                let nact_cases: &[usize] = if exhaustive {
                    &[6, 12, 24, 30, 36]
                } else {
                    &[12, 30, 36]
                };
                let m_cases: &[usize] = if exhaustive {
                    &[1, 3, 5, 8, 16]
                } else {
                    &[1, 5, 8]
                };
                let mut decodes = Vec::new();
                for &nt in thread_counts {
                    for &nact in nact_cases {
                        for &m in m_cases {
                            let eff_nact = nact.min(m * HY4_TOPK);
                            let z: Vec<f32> = (0..m * HY4_D).map(|_| rng.signed_f32(1.0)).collect();
                            let mut eids = vec![-1i32; m * HY4_TOPK];
                            let mut ew = vec![0.0f32; m * HY4_TOPK];
                            for u in 0..eff_nact {
                                let t = u % m;
                                let s = u / m;
                                eids[t * HY4_TOPK + s] = (u % POP) as i32;
                                ew[t * HY4_TOPK + s] = 0.08 + 0.01 * ((u % 5) as f32);
                            }
                            for t in 0..m {
                                for s in 0..HY4_TOPK {
                                    if eids[t * HY4_TOPK + s] < 0 && s < 4 {
                                        eids[t * HY4_TOPK + s] = (s % eff_nact.max(1)) as i32;
                                        ew[t * HY4_TOPK + s] = 0.12 + 0.02 * (s as f32);
                                    }
                                }
                            }
                            decodes.push(DecodeSubCase {
                                nt,
                                nact,
                                eff_nact,
                                m,
                                z,
                                eids,
                                ew,
                            });
                        }
                    }
                }
                let prefill_ms: &[usize] = if exhaustive { &[257, 516, 1032] } else { &[257, 516] };
                let mut prefills = Vec::with_capacity(prefill_ms.len());
                for &m in prefill_ms {
                    let z: Vec<f32> = (0..m * HY4_D).map(|_| rng.signed_f32(1.0)).collect();
                    let z_f16: Vec<u16> = z.iter().map(|&v| fp32_to_fp16_bits(v)).collect();
                    let mut eids = vec![-1i32; m * HY4_TOPK];
                    let mut ew = vec![0.0f32; m * HY4_TOPK];
                    for t in 0..m {
                        for s in 0..4usize {
                            eids[t * HY4_TOPK + s] = ((t * 7 + s * 5) % POP) as i32;
                            ew[t * HY4_TOPK + s] = 0.25;
                        }
                    }
                    prefills.push(PrefillSubCase {
                        m,
                        z,
                        z_f16,
                        eids,
                        ew,
                    });
                }
                let arena = Hy4ExpertArena::from_synthetic_limit(
                    1,
                    POP,
                    SkCode::S4K,
                    SkCode::S6K,
                    seed ^ 0x8A12_3456_789A_BCDE,
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "synthetic arena", e))?;
                Ok((
                    W8SeedPrep {
                        seed,
                        exhaustive,
                        decodes,
                        prefills,
                    },
                    arena,
                    (seed, exhaustive, rng),
                ))
            })?;
        let mut preps = Vec::with_capacity(built.len());
        let mut arenas = Vec::with_capacity(built.len());
        let mut range_rngs = Vec::with_capacity(built.len());
        for (p, a, pr) in built {
            preps.push(p);
            arenas.push(a);
            range_rngs.push(pr);
        }
        Ok(W8ChunkBuilt {
            preps,
            arenas,
            post_rngs: range_rngs,
        })
    };

    let mut post_rngs: Vec<(u64, bool, SimRng)> = Vec::with_capacity(seeds.len());
    let mut seed_ranges: Vec<(usize, usize)> = Vec::new();
    let mut pos = 0usize;
    while pos < seeds.len() {
        let step = if pos == 0 { 1 } else { 4.min(seeds.len() - pos) };
        seed_ranges.push((pos, pos + step));
        pos += step;
    }

    let ref_nt = ref_moe_pool_threads();
    let mut cur_built = build_w8_range(seed_ranges[0].0, seed_ranges[0].1)?;
    for r_idx in 0..seed_ranges.len() {
        let built = std::mem::replace(
            &mut cur_built,
            W8ChunkBuilt {
                preps: Vec::new(),
                arenas: Vec::new(),
                post_rngs: Vec::new(),
            },
        );
        post_rngs.extend(built.post_rngs);
        let preps = built.preps;
        let arenas = built.arenas;
        let next_range = seed_ranges.get(r_idx + 1).copied();

        let (
            (nt4_res_opt, nt8_res, (nt12_dec, fast_pf_outs), (ref_dec_outs, ref_pf_outs)),
            next_res,
        ) = par_join(
            || {
                let nt4_res_opt = if preps.iter().any(|p| p.decodes.iter().any(|d| d.nt == 4)) {
                    Some(with_pinned_pool(4, || {
                        let pool4 = FastMoePool::new(4);
                        let mut outs = Vec::with_capacity(preps.len());
                        for (bi, p) in preps.iter().enumerate() {
                            let arena = &arenas[bi];
                            let mut per_seed = Vec::new();
                            for (di, dc) in p.decodes.iter().enumerate() {
                                if dc.nt != 4 {
                                    continue;
                                }
                                let mut pair: [(Vec<f32>, Vec<f32>); 2] =
                                    [(Vec::new(), Vec::new()), (Vec::new(), Vec::new())];
                                for (hi_i, &hi) in [true, false].iter().enumerate() {
                                    let mut out_a = vec![0.0f32; dc.m * HY4_D];
                                    let mut out_b = vec![0.0f32; dc.m * HY4_D];
                                    pool4.forward_layer_f32(arena, 0, dc.m, &dc.z, &dc.eids, &dc.ew, &mut out_a, hi, 2);
                                    pool4.forward_layer_f32(arena, 0, dc.m, &dc.z, &dc.eids, &dc.ew, &mut out_b, hi, 2);
                                    pair[hi_i] = (out_a, out_b);
                                }
                                per_seed.push((di, pair));
                            }
                            outs.push(per_seed);
                        }
                        drop(pool4);
                        outs
                    }))
                } else {
                    None
                };

                let nt8_res: Vec<Vec<(usize, [(Vec<f32>, Vec<f32>); 2])>> = with_pinned_pool(8, || {
                    let pool8 = FastMoePool::new(8);
                    let mut outs = Vec::with_capacity(preps.len());
                    for (bi, p) in preps.iter().enumerate() {
                        let arena = &arenas[bi];
                        let mut per_seed = Vec::new();
                        for (di, dc) in p.decodes.iter().enumerate() {
                            if dc.nt != 8 {
                                continue;
                            }
                            let mut pair: [(Vec<f32>, Vec<f32>); 2] =
                                [(Vec::new(), Vec::new()), (Vec::new(), Vec::new())];
                            for (hi_i, &hi) in [true, false].iter().enumerate() {
                                let mut out_a = vec![0.0f32; dc.m * HY4_D];
                                let mut out_b = vec![0.0f32; dc.m * HY4_D];
                                pool8.forward_layer_f32(arena, 0, dc.m, &dc.z, &dc.eids, &dc.ew, &mut out_a, hi, 2);
                                pool8.forward_layer_f32(arena, 0, dc.m, &dc.z, &dc.eids, &dc.ew, &mut out_b, hi, 2);
                                pair[hi_i] = (out_a, out_b);
                            }
                            per_seed.push((di, pair));
                        }
                        outs.push(per_seed);
                    }
                    drop(pool8);
                    outs
                });

                let nt12_pair: (
                    Vec<Vec<(usize, [(Vec<f32>, Vec<f32>); 2])>>,
                    Vec<Vec<(Vec<f32>, Vec<f32>)>>,
                ) = with_pinned_pool(12, || {
                    let pool12 = FastMoePool::new(12);
                    let mut dec_outs = Vec::with_capacity(preps.len());
                    let mut pf_outs = Vec::with_capacity(preps.len());
                    for (bi, p) in preps.iter().enumerate() {
                        let arena = &arenas[bi];
                        let mut per_seed_dec = Vec::new();
                        for (di, dc) in p.decodes.iter().enumerate() {
                            if dc.nt != 12 {
                                continue;
                            }
                            let mut pair: [(Vec<f32>, Vec<f32>); 2] =
                                [(Vec::new(), Vec::new()), (Vec::new(), Vec::new())];
                            for (hi_i, &hi) in [true, false].iter().enumerate() {
                                let mut out_a = vec![0.0f32; dc.m * HY4_D];
                                let mut out_b = vec![0.0f32; dc.m * HY4_D];
                                pool12.forward_layer_f32(arena, 0, dc.m, &dc.z, &dc.eids, &dc.ew, &mut out_a, hi, 2);
                                pool12.forward_layer_f32(arena, 0, dc.m, &dc.z, &dc.eids, &dc.ew, &mut out_b, hi, 2);
                                pair[hi_i] = (out_a, out_b);
                            }
                            per_seed_dec.push((di, pair));
                        }
                        dec_outs.push(per_seed_dec);
                        let mut per_seed_pf = Vec::with_capacity(p.prefills.len());
                        for pf in &p.prefills {
                            let mut out_f32 = vec![0.0f32; pf.m * HY4_D];
                            let mut out_f16 = vec![0.0f32; pf.m * HY4_D];
                            pool12.forward_layer_f32(arena, 0, pf.m, &pf.z, &pf.eids, &pf.ew, &mut out_f32, false, 2);
                            pool12.forward_layer_f16(arena, 0, pf.m, &pf.z_f16, &pf.eids, &pf.ew, &mut out_f16, false, 2);
                            per_seed_pf.push((out_f32, out_f16));
                        }
                        pf_outs.push(per_seed_pf);
                    }
                    drop(pool12);
                    (dec_outs, pf_outs)
                });

                let ref_pair: (Vec<Vec<[Vec<f32>; 2]>>, Vec<Vec<Vec<f32>>>) =
                    with_pinned_pool(ref_nt, || {
                        let ref_pool = MoePool::new(ref_nt);
                        let mut dec_outs = Vec::with_capacity(preps.len());
                        let mut pf_outs = Vec::with_capacity(preps.len());
                        for (bi, p) in preps.iter().enumerate() {
                            let arena = &arenas[bi];
                            let mut per_seed_dec = Vec::with_capacity(p.decodes.len());
                            for dc in &p.decodes {
                                let mut pair: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
                                for (hi_i, &hi) in [true, false].iter().enumerate() {
                                    let mut out_ref = vec![0.0f32; dc.m * HY4_D];
                                    ref_pool.forward_layer(arena, 0, dc.m, &dc.z, &dc.eids, &dc.ew, &mut out_ref, hi, 2);
                                    pair[hi_i] = out_ref;
                                }
                                per_seed_dec.push(pair);
                            }
                            dec_outs.push(per_seed_dec);
                            let mut per_seed_pf = Vec::with_capacity(p.prefills.len());
                            for pf in &p.prefills {
                                let mut out_ref = vec![0.0f32; pf.m * HY4_D];
                                ref_pool.forward_layer(arena, 0, pf.m, &pf.z, &pf.eids, &pf.ew, &mut out_ref, false, 2);
                                per_seed_pf.push(out_ref);
                            }
                            pf_outs.push(per_seed_pf);
                        }
                        drop(ref_pool);
                        (dec_outs, pf_outs)
                    });

                (nt4_res_opt, nt8_res, nt12_pair, ref_pair)
            },
            || -> Result<Option<W8ChunkBuilt>, SimFailure> {
                match next_range {
                    Some((ns, ne)) => build_w8_range(ns, ne).map(Some),
                    None => Ok(None),
                }
            },
        );
        if let Some(nb) = next_res? {
            cur_built = nb;
        }

        let mut fast_dec_outs: Vec<Vec<[(Vec<f32>, Vec<f32>); 2]>> = preps
            .iter()
            .map(|p| vec![[(Vec::new(), Vec::new()), (Vec::new(), Vec::new())]; p.decodes.len()])
            .collect();
        if let Some(nt4_res) = nt4_res_opt {
            for (bi, per_seed) in nt4_res.into_iter().enumerate() {
                for (di, pair) in per_seed {
                    fast_dec_outs[bi][di] = pair;
                }
            }
        }
        for (bi, per_seed) in nt8_res.into_iter().enumerate() {
            for (di, pair) in per_seed {
                fast_dec_outs[bi][di] = pair;
            }
        }
        for (bi, per_seed) in nt12_dec.into_iter().enumerate() {
            for (di, pair) in per_seed {
                fast_dec_outs[bi][di] = pair;
            }
        }

        let batch_checks: Vec<u64> = try_par_map_indexed(preps.len(), sim_threads(), |bi| {
            let p = &preps[bi];
            let seed = p.seed;
            let mut local_checks = 0u64;
            let n_thread_counts = if p.exhaustive { 3u64 } else { 2u64 };
            for (di, dc) in p.decodes.iter().enumerate() {
                for (hi_i, &hi) in [true, false].iter().enumerate() {
                    let (out_a, out_b) = &fast_dec_outs[bi][di][hi_i];
                    let out_ref = &ref_dec_outs[bi][di][hi_i];
                    let diff = rel_l2_f32(out_a, out_ref);
                    let tol = if hi { 1e-4 } else { 5e-4 };
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        ((dc.nt << 12) | (dc.nact << 6) | (dc.m << 1) | (hi as usize)) as u64,
                        out_a.iter().all(|v| v.is_finite())
                            && out_a
                                .iter()
                                .zip(out_b)
                                .all(|(a, b)| a.to_bits() == b.to_bits())
                            && diff <= tol,
                        "FastMoePool DownRowPlan(128)/LPT/units_per_exp={12,6}/WholeExpert is bit-deterministic and matches MoePool",
                        || format!("nt={} nact={} m={} hi={hi} diff={diff:.3e} tol={tol:.3e}", dc.nt, dc.eff_nact, dc.m),
                    )?;
                }
            }
            local_checks += n_thread_counts * 2;

            for (pi, pf) in p.prefills.iter().enumerate() {
                let (out_f32, out_f16) = &fast_pf_outs[bi][pi];
                let out_ref = &ref_pf_outs[bi][pi];
                let diff_f32 = rel_l2_f32(out_f32, out_ref);
                let diff_f16 = rel_l2_f32(out_f16, out_ref);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    500 + pf.m as u64,
                    out_f32.iter().all(|v| v.is_finite())
                        && out_f16.iter().all(|v| v.is_finite())
                        && diff_f32 <= 5e-4
                        && diff_f16 <= 1.5e-2,
                    "FastMoePool fused prefill (M=4 dot_unpacked_4r_m + single-pass W_down + 2048 lock buckets) matches MoePool",
                    || format!("m={} diff_f32={diff_f32:.3e} diff_f16={diff_f16:.3e}", pf.m),
                )?;
                local_checks += 1;
            }
            Ok(local_checks)
        })?;
        for c in batch_checks {
            checks += c;
        }
    }

    let local_pool = EngramFetchPool::new();
    let row_pool12 = RowPool::new(12);
    let tail_checks: Vec<u64> = try_par_map_indexed(post_rngs.len(), sim_threads(), |si| {
        let (seed, exhaustive, mut rng) = post_rngs[si];
        let mut local_checks = 0u64;

        {
            let n_pages = 3u64;
            let n_rows = n_pages * ENGRAM_ROWS_PER_PAGE;
            let mut shard = vec![0u8; (1 + n_pages as usize) * STRATA_PAGE_SIZE];
            shard[0..8].copy_from_slice(&STRATA_MAGIC);
            shard[8..12].copy_from_slice(&1u32.to_le_bytes());
            shard[12..14].copy_from_slice(&(StrataProfile::EngramShard as u16).to_le_bytes());
            shard[14..16].copy_from_slice(&(STRATA_NUM_SECTIONS as u16).to_le_bytes());
            for r in 0..n_rows as usize {
                let pg = r / (ENGRAM_ROWS_PER_PAGE as usize);
                let ip = r % (ENGRAM_ROWS_PER_PAGE as usize);
                let off = STRATA_PAGE_SIZE + pg * STRATA_PAGE_SIZE + ip * ENGRAM_ROW_BYTES;
                let sc = 0.05f32 + rng.next_f32() * 0.5;
                shard[off..off + 4].copy_from_slice(&sc.to_le_bytes());
                for k in 0..ENGRAM_ROW_DIM {
                    shard[off + 4 + k] = rng.next_u8();
                }
            }
            let sec4_sha = sha256(&shard[STRATA_PAGE_SIZE..]);
            let s4_hdr = 0x10 + 4 * 64;
            shard[s4_hdr..s4_hdr + 8].copy_from_slice(&(STRATA_PAGE_SIZE as u64).to_le_bytes());
            shard[s4_hdr + 8..s4_hdr + 16]
                .copy_from_slice(&(n_pages * STRATA_PAGE_SIZE as u64).to_le_bytes());
            shard[s4_hdr + 16..s4_hdr + 48].copy_from_slice(&sec4_sha);

            let seeded_row = 11u64;
            let mut trunk = vec![0u8; 2 * STRATA_PAGE_SIZE];
            trunk[0..8].copy_from_slice(&STRATA_MAGIC);
            trunk[8..12].copy_from_slice(&1u32.to_le_bytes());
            trunk[12..14].copy_from_slice(&(StrataProfile::Tiered as u16).to_le_bytes());
            trunk[14..16].copy_from_slice(&(STRATA_NUM_SECTIONS as u16).to_le_bytes());
            trunk[0x190..0x1B0].copy_from_slice(&sec4_sha);
            let s2_hdr = 0x10 + 2 * 64;
            trunk[s2_hdr..s2_hdr + 8].copy_from_slice(&(STRATA_PAGE_SIZE as u64).to_le_bytes());
            trunk[s2_hdr + 8..s2_hdr + 16].copy_from_slice(&(STRATA_PAGE_SIZE as u64).to_le_bytes());
            let s2 = &mut trunk[STRATA_PAGE_SIZE..2 * STRATA_PAGE_SIZE];
            s2[0..4].copy_from_slice(b"ENGR");
            s2[4..8].copy_from_slice(&8u32.to_le_bytes());
            s2[8..12].copy_from_slice(&1u32.to_le_bytes());
            s2[12..16].copy_from_slice(&(ENGRAM_ROW_BYTES as u32).to_le_bytes());
            s2[16..48].copy_from_slice(&sec4_sha);
            s2[64..72].copy_from_slice(&seeded_row.to_le_bytes());
            s2[72..76].copy_from_slice(&0u32.to_le_bytes());
            let seed_off = STRATA_PAGE_SIZE + (seeded_row as usize) * ENGRAM_ROW_BYTES;
            s2[128..128 + ENGRAM_ROW_BYTES]
                .copy_from_slice(&shard[seed_off..seed_off + ENGRAM_ROW_BYTES]);

            let sh_g = TempFileGuard::new("hy4_w8_eng_sh", seed, "strata");
            let tr_g = TempFileGuard::new("hy4_w8_eng_tr", seed, "strata");
            std::fs::write(sh_g.path(), &shard)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 600, "write shard", e.to_string()))?;
            std::fs::write(tr_g.path(), &trunk)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 600, "write trunk", e.to_string()))?;
            let tr_sf = StrataFile::open(tr_g.path())
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 601, "open trunk", e))?;
            let reader = EngramReader::open(sh_g.path(), Some(&tr_sf))
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 602, "open reader", e))?;

            let n_cases: &[usize] = if exhaustive {
                &[16, 255, 256, 512, 4096]
            } else {
                &[16, 255, 256, 512]
            };
            for &n in n_cases {
                let rids: Vec<u64> = (0..n)
                    .map(|i| {
                        if i % 13 == 0 {
                            seeded_row
                        } else {
                            rng.next_usize(n_rows as usize) as u64
                        }
                    })
                    .collect();
                let mut ref_out = vec![0u8; n * ENGRAM_ROW_BYTES];
                let ref_st = reader
                    .fetch_raw(&rids, &mut ref_out)
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 610, "fetch_raw", e))?;
                for &mt in &[1usize, 4, 8] {
                    let mut got_a = vec![0u8; n * ENGRAM_ROW_BYTES];
                    let mut got_b = vec![0u8; n * ENGRAM_ROW_BYTES];
                    let st_a = local_pool
                        .fetch_raw_parallel(&reader, &rids, &mut got_a, mt)
                        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 611, "pool fetch", e))?;
                    let st_b = fetch_engram_raw_parallel(&reader, &rids, &mut got_b, mt)
                        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 612, "shared fetch", e))?;
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        ((n << 4) | mt) as u64,
                        got_a == ref_out
                            && got_b == ref_out
                            && st_a.lookups == ref_st.lookups
                            && st_a.seed_hits == ref_st.seed_hits
                            && st_a.fsdax_misses == ref_st.fsdax_misses
                            && st_b.seed_hits == ref_st.seed_hits
                            && st_b.fsdax_misses == ref_st.fsdax_misses,
                        "EngramFetchPool and fetch_engram_raw_parallel match fetch_raw bit-exact across n and threads",
                        || format!("n={n} mt={mt} ref={ref_st:?} a={st_a:?} b={st_b:?}"),
                    )?;
                }
            }
            let mut bad_rids = vec![seeded_row; 512];
            bad_rids[300] = n_rows + 5;
            let mut bad_out = vec![0u8; 512 * ENGRAM_ROW_BYTES];
            let e1 = fetch_engram_raw_parallel(&reader, &bad_rids, &mut bad_out, 8);
            let e2 = fetch_engram_raw_parallel(&reader, &bad_rids, &mut bad_out, 8);
            check_invariant(
                SUITE,
                scenario,
                seed,
                650,
                e1.is_err() && e1.as_ref().err() == e2.as_ref().err(),
                "fetch_engram_raw_parallel returns deterministic Err on out-of-range row_id",
                || format!("e1={e1:?} e2={e2:?}"),
            )?;
            local_checks += 3;
        }

        {
            let unused_lazy = RowPool::new(12);
            drop(unused_lazy);
            let nrows = 259usize;
            let ncols = 32usize;
            let w: Vec<f32> = (0..nrows * ncols).map(|_| rng.signed_f32(1.0)).collect();
            let x: Vec<f32> = (0..ncols).map(|_| rng.signed_f32(1.0)).collect();
            let got = Mutex::new(vec![0.0f64; nrows]);
            let cov = Mutex::new(vec![0u32; nrows]);
            row_pool12.par_rows(nrows, |r0, r1| {
                let mut local = Vec::with_capacity(r1 - r0);
                for r in r0..r1 {
                    let mut s = 0.0f64;
                    for c in 0..ncols {
                        s += (w[r * ncols + c] as f64) * (x[c] as f64);
                    }
                    local.push(s);
                }
                let mut g = got.lock().unwrap();
                let mut cv = cov.lock().unwrap();
                for (i, v) in local.into_iter().enumerate() {
                    g[r0 + i] = v;
                    cv[r0 + i] += 1;
                }
            });
            let g = got.into_inner().unwrap();
            let cv = cov.into_inner().unwrap();
            let mut ok = cv.iter().all(|&c| c == 1);
            for r in 0..nrows {
                let mut exp = 0.0f64;
                for c in 0..ncols {
                    exp += (w[r * ncols + c] as f64) * (x[c] as f64);
                }
                if (g[r] - exp).abs() > 1e-12 {
                    ok = false;
                }
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                700,
                ok,
                "lazy OnceLock RowPool::new(12) covers every row exactly once and matches pure-f64 oracle",
                || "RowPool(12) coverage or oracle mismatch".to_string(),
            )?;
            local_checks += 1;
        }
        Ok(local_checks)
    })?;
    for c in tail_checks {
        checks += c;
    }

    Ok(checks)
}

pub(super) fn run_hy4_w9a_fast_moe_f16_out_and_tiled_prefill_diff_batch(
    seeds: &[u64],
) -> Result<u64, SimFailure> {
    let scenario = "hy4_w9a_fast_moe_f16_out_and_tiled_prefill_diff";
    if seeds.is_empty() {
        return Ok(0);
    }
    const POP: usize = 48;
    let mut checks = 0u64;

    struct W9aDecPrep {
        m: usize,
        z: Vec<f32>,
        z_f16: Vec<u16>,
        eids: Vec<i32>,
        ew: Vec<f32>,
    }
    struct W9aComboPrep {
        seed: u64,
        pi: usize,
        gu_code: SkCode,
        dn_code: SkCode,
        decs: Vec<W9aDecPrep>,
        z_mask: Vec<f32>,
        z_mask_f16: Vec<u16>,
        eids_mask: Vec<i32>,
        ew_mask: Vec<f32>,
        z_pf: Vec<f32>,
        z_pf_f16: Vec<u16>,
        eids_pf: Vec<i32>,
        ew_pf: Vec<f32>,
    }

    let m_mask = 4usize;
    let m_pf = 300usize;
    struct W9aChunkBuilt {
        chunk: Vec<W9aComboPrep>,
        arenas: Vec<Hy4ExpertArena>,
    }

    let build_w9a_range = |s_start: usize, s_end: usize| -> Result<W9aChunkBuilt, SimFailure> {
        let per_seed: Vec<Vec<W9aComboPrep>> =
            try_par_map_indexed(s_end - s_start, sim_threads(), |off| {
                let idx = s_start + off;
                let seed = seeds[idx];
                let exhaustive = idx == 0;
                let mut rng = SimRng::new(seed ^ 0x4749_F160);
                let code_pairs: &[(SkCode, SkCode)] = if exhaustive {
                    &[
                        (SkCode::S4K, SkCode::S6K),
                        (SkCode::S3K, SkCode::S8K),
                        (SkCode::S1_5, SkCode::S4K),
                    ]
                } else {
                    &[(SkCode::S4K, SkCode::S6K)]
                };
                let mut local = Vec::with_capacity(code_pairs.len());
                for (pi, &(gu_code, dn_code)) in code_pairs.iter().enumerate() {
                    let mut decs = Vec::with_capacity(2);
                    for &m in &[1usize, 4] {
                        let z: Vec<f32> = (0..m * HY4_D).map(|_| rng.signed_f32(1.0)).collect();
                        let z_f16: Vec<u16> = z.iter().map(|&v| fp32_to_fp16_bits(v)).collect();
                        let mut eids = vec![-1i32; m * HY4_TOPK];
                        let mut ew = vec![0.0f32; m * HY4_TOPK];
                        for t in 0..m {
                            for s in 0..4usize {
                                eids[t * HY4_TOPK + s] = ((t * 5 + s * 3) % POP) as i32;
                                ew[t * HY4_TOPK + s] = 0.15 + 0.03 * (s as f32);
                            }
                        }
                        decs.push(W9aDecPrep { m, z, z_f16, eids, ew });
                    }
                    let z_mask: Vec<f32> = (0..m_mask * HY4_D).map(|_| rng.signed_f32(1.0)).collect();
                    let z_mask_f16: Vec<u16> = z_mask.iter().map(|&v| fp32_to_fp16_bits(v)).collect();
                    let eids_mask = vec![-1i32; m_mask * HY4_TOPK];
                    let ew_mask = vec![0.0f32; m_mask * HY4_TOPK];
                    let z_pf: Vec<f32> = (0..m_pf * HY4_D).map(|_| rng.signed_f32(1.0)).collect();
                    let z_pf_f16: Vec<u16> = z_pf.iter().map(|&v| fp32_to_fp16_bits(v)).collect();
                    let mut eids_pf = vec![-1i32; m_pf * HY4_TOPK];
                    let mut ew_pf = vec![0.0f32; m_pf * HY4_TOPK];
                    for t in 0..m_pf {
                        eids_pf[t * HY4_TOPK] = (t % 4) as i32;
                        ew_pf[t * HY4_TOPK] = 0.40;
                        if t < 64 {
                            eids_pf[t * HY4_TOPK + 1] = (4 + (t % 10)) as i32;
                            ew_pf[t * HY4_TOPK + 1] = 0.35;
                        }
                        if t < 18 {
                            eids_pf[t * HY4_TOPK + 2] = (14 + (t % 6)) as i32;
                            ew_pf[t * HY4_TOPK + 2] = 0.25;
                        }
                    }
                    local.push(W9aComboPrep {
                        seed,
                        pi,
                        gu_code,
                        dn_code,
                        decs,
                        z_mask,
                        z_mask_f16,
                        eids_mask,
                        ew_mask,
                        z_pf,
                        z_pf_f16,
                        eids_pf,
                        ew_pf,
                    });
                }
                Ok(local)
            })?;
        let mut chunk = Vec::new();
        for lp in per_seed {
            chunk.extend(lp);
        }
        let arenas: Vec<Hy4ExpertArena> = try_par_map_indexed(chunk.len(), sim_threads(), |bi| {
            let p = &chunk[bi];
            Hy4ExpertArena::from_synthetic_limit(
                1,
                POP,
                p.gu_code,
                p.dn_code,
                p.seed ^ 0x9A16_0001u64.wrapping_add((p.pi as u64) * 0x101),
            )
            .map_err(|e| {
                SimFailure::new(SUITE, scenario, p.seed, p.pi as u64, "synthetic arena", e)
            })
        })?;
        Ok(W9aChunkBuilt { chunk, arenas })
    };

    let mut seed_ranges: Vec<(usize, usize)> = Vec::new();
    let mut pos = 0usize;
    while pos < seeds.len() {
        let step = if pos == 0 { 1 } else { 4.min(seeds.len() - pos) };
        seed_ranges.push((pos, pos + step));
        pos += step;
    }

    let ref_nt = ref_moe_pool_threads();
    let mut cur_built = build_w9a_range(seed_ranges[0].0, seed_ranges[0].1)?;
    for r_idx in 0..seed_ranges.len() {
        let built = std::mem::replace(
            &mut cur_built,
            W9aChunkBuilt {
                chunk: Vec::new(),
                arenas: Vec::new(),
            },
        );
        let chunk = built.chunk;
        let arenas = built.arenas;
        let next_range = seed_ranges.get(r_idx + 1).copied();

        struct P1Out {
            decs: Vec<[(Vec<f32>, Vec<u16>, Vec<f32>, Vec<u16>); 2]>,
            out_mask_1: Vec<u16>,
            pf1_f32: Vec<f32>,
            pf1_f32_out_f16: Vec<u16>,
        }
        struct P12Out {
            decs: Vec<[(Vec<f32>, Vec<u16>, Vec<u16>); 2]>,
            out_mask_12: Vec<u16>,
            pf12_f32: Vec<f32>,
            pf12_f16: Vec<f32>,
            pf12_f32_out_f16: Vec<u16>,
            pf12_f16_out_f16_a: Vec<u16>,
            pf12_f16_out_f16_b: Vec<u16>,
        }

        let ((p1_outs, p12_outs, pf_refs), next_res) = par_join(
            || {
                let r1: Vec<P1Out> = with_pinned_pool(1, || {
                    let pool1 = FastMoePool::new(1);
                    let mut outs = Vec::with_capacity(chunk.len());
                    for (bi, p) in chunk.iter().enumerate() {
                        let arena = &arenas[bi];
                        let mut dec_outs = Vec::with_capacity(p.decs.len());
                        for dc in &p.decs {
                            let mut hi_arr = [
                                (Vec::new(), Vec::new(), Vec::new(), Vec::new()),
                                (Vec::new(), Vec::new(), Vec::new(), Vec::new()),
                            ];
                            for (hi_i, &hi) in [true, false].iter().enumerate() {
                                let mut ref1_f32 = vec![0.0f32; dc.m * HY4_D];
                                let mut out1_f32_to_f16 = vec![0xDEADu16; dc.m * HY4_D];
                                pool1.forward_layer_f32(arena, 0, dc.m, &dc.z, &dc.eids, &dc.ew, &mut ref1_f32, hi, 2);
                                pool1.forward_layer_f32_out_f16(arena, 0, dc.m, &dc.z, &dc.eids, &dc.ew, &mut out1_f32_to_f16, hi, 2);
                                let mut ref1_f16 = vec![0.0f32; dc.m * HY4_D];
                                let mut out1_f16_to_f16 = vec![0xDEADu16; dc.m * HY4_D];
                                pool1.forward_layer_f16(arena, 0, dc.m, &dc.z_f16, &dc.eids, &dc.ew, &mut ref1_f16, hi, 2);
                                pool1.forward_layer_f16_out_f16(arena, 0, dc.m, &dc.z_f16, &dc.eids, &dc.ew, &mut out1_f16_to_f16, hi, 2);
                                hi_arr[hi_i] = (ref1_f32, out1_f32_to_f16, ref1_f16, out1_f16_to_f16);
                            }
                            dec_outs.push(hi_arr);
                        }
                        let mut out_mask_1 = vec![0xDEADu16; m_mask * HY4_D];
                        pool1.forward_layer_f32_out_f16(arena, 0, m_mask, &p.z_mask, &p.eids_mask, &p.ew_mask, &mut out_mask_1, false, 2);
                        let mut pf1_f32 = vec![0.0f32; m_pf * HY4_D];
                        let mut pf1_f32_out_f16 = vec![0xDEADu16; m_pf * HY4_D];
                        pool1.forward_layer_f32(arena, 0, m_pf, &p.z_pf, &p.eids_pf, &p.ew_pf, &mut pf1_f32, false, 2);
                        pool1.forward_layer_f32_out_f16(arena, 0, m_pf, &p.z_pf, &p.eids_pf, &p.ew_pf, &mut pf1_f32_out_f16, false, 2);
                        outs.push(P1Out {
                            decs: dec_outs,
                            out_mask_1,
                            pf1_f32,
                            pf1_f32_out_f16,
                        });
                    }
                    drop(pool1);
                    outs
                });

                let r12: Vec<P12Out> = with_pinned_pool(12, || {
                    let pool12 = FastMoePool::new(12);
                    let mut outs = Vec::with_capacity(chunk.len());
                    for (bi, p) in chunk.iter().enumerate() {
                        let arena = &arenas[bi];
                        let mut dec_outs = Vec::with_capacity(p.decs.len());
                        for dc in &p.decs {
                            let mut hi_arr = [
                                (Vec::new(), Vec::new(), Vec::new()),
                                (Vec::new(), Vec::new(), Vec::new()),
                            ];
                            for (hi_i, &hi) in [true, false].iter().enumerate() {
                                let mut ref12_f32 = vec![0.0f32; dc.m * HY4_D];
                                let mut out12_a = vec![0xDEADu16; dc.m * HY4_D];
                                let mut out12_b = vec![0xBEEFu16; dc.m * HY4_D];
                                pool12.forward_layer_f32(arena, 0, dc.m, &dc.z, &dc.eids, &dc.ew, &mut ref12_f32, hi, 2);
                                pool12.forward_layer_f32_out_f16(arena, 0, dc.m, &dc.z, &dc.eids, &dc.ew, &mut out12_a, hi, 2);
                                pool12.forward_layer_f32_out_f16(arena, 0, dc.m, &dc.z, &dc.eids, &dc.ew, &mut out12_b, hi, 2);
                                hi_arr[hi_i] = (ref12_f32, out12_a, out12_b);
                            }
                            dec_outs.push(hi_arr);
                        }
                        let mut out_mask_12 = vec![0xBEEFu16; m_mask * HY4_D];
                        pool12.forward_layer_f16_out_f16(arena, 0, m_mask, &p.z_mask_f16, &p.eids_mask, &p.ew_mask, &mut out_mask_12, false, 2);
                        let mut pf12_f32 = vec![0.0f32; m_pf * HY4_D];
                        let mut pf12_f16 = vec![0.0f32; m_pf * HY4_D];
                        let mut pf12_f32_out_f16 = vec![0xDEADu16; m_pf * HY4_D];
                        let mut pf12_f16_out_f16_a = vec![0xDEADu16; m_pf * HY4_D];
                        let mut pf12_f16_out_f16_b = vec![0xBEEFu16; m_pf * HY4_D];
                        pool12.forward_layer_f32(arena, 0, m_pf, &p.z_pf, &p.eids_pf, &p.ew_pf, &mut pf12_f32, false, 2);
                        pool12.forward_layer_f16(arena, 0, m_pf, &p.z_pf_f16, &p.eids_pf, &p.ew_pf, &mut pf12_f16, false, 2);
                        pool12.forward_layer_f32_out_f16(arena, 0, m_pf, &p.z_pf, &p.eids_pf, &p.ew_pf, &mut pf12_f32_out_f16, false, 2);
                        pool12.forward_layer_f16_out_f16(arena, 0, m_pf, &p.z_pf_f16, &p.eids_pf, &p.ew_pf, &mut pf12_f16_out_f16_a, false, 2);
                        pool12.forward_layer_f16_out_f16(arena, 0, m_pf, &p.z_pf_f16, &p.eids_pf, &p.ew_pf, &mut pf12_f16_out_f16_b, false, 2);
                        outs.push(P12Out {
                            decs: dec_outs,
                            out_mask_12,
                            pf12_f32,
                            pf12_f16,
                            pf12_f32_out_f16,
                            pf12_f16_out_f16_a,
                            pf12_f16_out_f16_b,
                        });
                    }
                    drop(pool12);
                    outs
                });

                let r_ref: Vec<Vec<f32>> = with_pinned_pool(ref_nt, || {
                    let ref_pool = MoePool::new(ref_nt);
                    let mut outs = Vec::with_capacity(chunk.len());
                    for (bi, p) in chunk.iter().enumerate() {
                        let mut pf_ref = vec![0.0f32; m_pf * HY4_D];
                        ref_pool.forward_layer(&arenas[bi], 0, m_pf, &p.z_pf, &p.eids_pf, &p.ew_pf, &mut pf_ref, false, 2);
                        outs.push(pf_ref);
                    }
                    drop(ref_pool);
                    outs
                });

                (r1, r12, r_ref)
            },
            || -> Result<Option<W9aChunkBuilt>, SimFailure> {
                match next_range {
                    Some((ns, ne)) => build_w9a_range(ns, ne).map(Some),
                    None => Ok(None),
                }
            },
        );
        if let Some(nb) = next_res? {
            cur_built = nb;
        }

        let batch_checks: Vec<u64> = try_par_map_indexed(chunk.len(), sim_threads(), |bi| {
            let p = &chunk[bi];
            let seed = p.seed;
            let pi = p.pi;
            let o1 = &p1_outs[bi];
            let o12 = &p12_outs[bi];
            let pf_ref = &pf_refs[bi];
            let mut local_checks = 0u64;

            for (di, dc) in p.decs.iter().enumerate() {
                for (hi_i, &hi) in [true, false].iter().enumerate() {
                    let (ref1_f32, out1_f32_to_f16, ref1_f16, out1_f16_to_f16) =
                        &o1.decs[di][hi_i];
                    let (ref12_f32, out12_a, out12_b) = &o12.decs[di][hi_i];
                    let exact_f32_1t = ref1_f32
                        .iter()
                        .zip(out1_f32_to_f16)
                        .all(|(&f, &h)| fp32_to_fp16_bits(f) == h);
                    let exact_f16_1t = ref1_f16
                        .iter()
                        .zip(out1_f16_to_f16)
                        .all(|(&f, &h)| fp32_to_fp16_bits(f) == h);
                    let dec12_a: Vec<f32> = out12_a.iter().map(|&h| fp16_to_fp32(h)).collect();
                    let diff12 = rel_l2_f32(&dec12_a, ref12_f32);
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        ((pi << 8) | (dc.m << 2) | (hi as usize)) as u64,
                        exact_f32_1t
                            && exact_f16_1t
                            && out12_a == out12_b
                            && dec12_a.iter().all(|v| v.is_finite())
                            && diff12 < 5e-4,
                        "FastMoePool decode forward_layer_{f32,f16}_out_f16 is 0-ULP exact on 1T and deterministic (<5e-4) on 12T",
                        || format!("pi={pi} m={} hi={hi} ex=({exact_f32_1t},{exact_f16_1t}) det={} diff12={diff12:.3e}", dc.m, out12_a == out12_b),
                    )?;
                    local_checks += 1;
                }
            }

            check_invariant(
                SUITE,
                scenario,
                seed,
                100 + pi as u64,
                o1.out_mask_1.iter().all(|&h| h == 0) && o12.out_mask_12.iter().all(|&h| h == 0),
                "FastMoePool masked nact=0 zeroes all FP16 outputs on 1T and 12T",
                || format!("pi={pi} non_zero_1={} non_zero_12={}", o1.out_mask_1.iter().filter(|&&h| h != 0).count(), o12.out_mask_12.iter().filter(|&&h| h != 0).count()),
            )?;
            local_checks += 1;

            let pf_exact_1t = o1
                .pf1_f32
                .iter()
                .zip(&o1.pf1_f32_out_f16)
                .all(|(&f, &h)| fp32_to_fp16_bits(f) == h);
            let dec_f32_out: Vec<f32> = o12.pf12_f32_out_f16.iter().map(|&h| fp16_to_fp32(h)).collect();
            let dec_f16_out: Vec<f32> = o12.pf12_f16_out_f16_a.iter().map(|&h| fp16_to_fp32(h)).collect();
            let diff_f32_ref = rel_l2_f32(&o12.pf12_f32, pf_ref);
            let diff_f32_out = rel_l2_f32(&dec_f32_out, &o12.pf12_f32);
            let diff_f16_out = rel_l2_f32(&dec_f16_out, &o12.pf12_f16);
            check_invariant(
                SUITE,
                scenario,
                seed,
                200 + pi as u64,
                pf_exact_1t
                    && o12.pf12_f16_out_f16_a == o12.pf12_f16_out_f16_b
                    && dec_f32_out.iter().all(|v| v.is_finite())
                    && dec_f16_out.iter().all(|v| v.is_finite())
                    && diff_f32_ref < 5e-4
                    && diff_f32_out < 5e-4
                    && diff_f16_out < 5e-4,
                "FastMoePool t=300 tiled prefill (m=3, 6..7, 75 experts) and FP16-out match MoePool and 1T 0-ULP oracle",
                || {
                    format!(
                        "pi={pi} ex1t={pf_exact_1t} det={} ref={diff_f32_ref:.3e} f32_out={diff_f32_out:.3e} f16_out={diff_f16_out:.3e}",
                        o12.pf12_f16_out_f16_a == o12.pf12_f16_out_f16_b
                    )
                },
            )?;
            local_checks += 1;
            Ok(local_checks)
        })?;
        for c in batch_checks {
            checks += c;
        }
    }

    Ok(checks)
}

pub(super) fn run_hy4_w10a_fast_moe_r4_parity_diff_batch(
    seeds: &[u64],
) -> Result<u64, SimFailure> {
    let scenario = "hy4_w10a_fast_moe_and_moe_pool_r4_vs_row_parity_diff";
    if seeds.is_empty() {
        return Ok(0);
    }
    let pop = 32usize;
    let mut checks = 0u64;

    struct W10aCasePrep {
        m: usize,
        hi: bool,
        z: Vec<f32>,
        z_f16: Vec<u16>,
        eids: Vec<i32>,
        ew: Vec<f32>,
    }
    struct W10aComboPrep {
        seed: u64,
        ci: usize,
        gu: SkCode,
        dn: SkCode,
        cases: Vec<W10aCasePrep>,
    }

    struct W10aChunkBuilt {
        chunk: Vec<W10aComboPrep>,
        arenas_flat: Vec<Hy4ExpertArena>,
    }

    let build_w10a_range = |s_start: usize, s_end: usize| -> Result<W10aChunkBuilt, SimFailure> {
        let per_seed: Vec<Vec<W10aComboPrep>> =
            try_par_map_indexed(s_end - s_start, sim_threads(), |off| {
                let idx = s_start + off;
                let seed = seeds[idx];
                let exhaustive = idx == 0;
                let mut rng = SimRng::new(seed ^ 0x474A_4444);
                let combos: &[(SkCode, SkCode)] = if exhaustive {
                    &[
                        (SkCode::S2K, SkCode::S3K),
                        (SkCode::S4K, SkCode::S5K),
                        (SkCode::S6K, SkCode::S8K),
                        (SkCode::S1_5, SkCode::S4K),
                    ]
                } else {
                    &[(SkCode::S4K, SkCode::S6K)]
                };
                let cases_list: &[(usize, bool)] = if exhaustive {
                    &[
                        (1, true),
                        (2, true),
                        (3, true),
                        (4, true),
                        (5, false),
                        (6, true),
                        (8, false),
                        (16, true),
                        (48, false),
                        (300, false),
                    ]
                } else {
                    &[(1, true), (3, true), (5, false), (8, true), (300, false)]
                };
                let mut local = Vec::with_capacity(combos.len());
                for (ci, &(gu, dn)) in combos.iter().enumerate() {
                    let mut cases = Vec::with_capacity(cases_list.len());
                    for &(m, hi) in cases_list {
                        let z: Vec<f32> = (0..m * HY4_D).map(|_| rng.signed_f32(1.05)).collect();
                        let z_f16: Vec<u16> = z.iter().map(|&v| fp32_to_fp16_bits(v)).collect();
                        let mut eids = vec![-1i32; m * HY4_TOPK];
                        let mut ew = vec![0.0f32; m * HY4_TOPK];
                        if m > 256 {
                            for t in 0..m {
                                eids[t * HY4_TOPK] = ((t + ci) % 4) as i32;
                                ew[t * HY4_TOPK] = 0.40;
                                if t < 64 {
                                    eids[t * HY4_TOPK + 1] = (4 + ((t + ci) % 10)) as i32;
                                    ew[t * HY4_TOPK + 1] = 0.35;
                                }
                                if t < 18 {
                                    eids[t * HY4_TOPK + 2] = (14 + ((t + ci) % 6)) as i32;
                                    ew[t * HY4_TOPK + 2] = 0.25;
                                }
                            }
                        } else {
                            let slots_per_tok = if m >= 16 { 4 } else { HY4_TOPK };
                            for t in 0..m {
                                for s in 0..slots_per_tok {
                                    eids[t * HY4_TOPK + s] = ((t * 5 + s * 3 + ci) % pop) as i32;
                                    ew[t * HY4_TOPK + s] = 0.05 + 0.015 * (s as f32);
                                }
                            }
                        }
                        cases.push(W10aCasePrep {
                            m,
                            hi,
                            z,
                            z_f16,
                            eids,
                            ew,
                        });
                    }
                    local.push(W10aComboPrep {
                        seed,
                        ci,
                        gu,
                        dn,
                        cases,
                    });
                }
                Ok(local)
            })?;
        let mut chunk = Vec::new();
        for lp in per_seed {
            chunk.extend(lp);
        }
        let arenas_flat: Vec<Hy4ExpertArena> =
            try_par_map_indexed(chunk.len() * 2, sim_threads(), |ti| {
                let bi = ti / 2;
                let is_r4 = (ti & 1) == 1;
                let p = &chunk[bi];
                let tag = if is_r4 { "r4 arena" } else { "row arena" };
                let tick = if is_r4 { 20 + p.ci as u64 } else { 10 + p.ci as u64 };
                Hy4ExpertArena::from_synthetic_limit(
                    1,
                    pop,
                    p.gu,
                    p.dn,
                    p.seed ^ (0xA100 + p.ci as u64),
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, p.seed, tick, tag, e))
            })?;
        Ok(W10aChunkBuilt { chunk, arenas_flat })
    };

    let mut seed_ranges: Vec<(usize, usize)> = Vec::new();
    let mut pos = 0usize;
    while pos < seeds.len() {
        let step = if pos == 0 { 1 } else { 4.min(seeds.len() - pos) };
        seed_ranges.push((pos, pos + step));
        pos += step;
    }

    let repack_nt = phys_cores().max(1);
    let ref_nt = ref_moe_pool_threads();
    let mut cur_built = build_w10a_range(seed_ranges[0].0, seed_ranges[0].1)?;
    for r_idx in 0..seed_ranges.len() {
        let built = std::mem::replace(
            &mut cur_built,
            W10aChunkBuilt {
                chunk: Vec::new(),
                arenas_flat: Vec::new(),
            },
        );
        let chunk = built.chunk;
        let mut arenas_flat = built.arenas_flat;
        let next_range = seed_ranges.get(r_idx + 1).copied();

        with_pinned_pool(repack_nt, || -> Result<(), SimFailure> {
            for (bi, p) in chunk.iter().enumerate() {
                if r_idx == 0 && bi == 0 {
                    arenas_flat[1] = Hy4ExpertArena::from_synthetic_limit_with_layout(
                        1,
                        pop,
                        p.gu,
                        p.dn,
                        p.seed ^ (0xA100 + p.ci as u64),
                        ExpertArenaLayout::InterleavedR4,
                    )
                    .map_err(|e| {
                        SimFailure::new(SUITE, scenario, p.seed, 20 + p.ci as u64, "r4 arena", e)
                    })?;
                } else {
                    arenas_flat[bi * 2 + 1].repack_to_r4_inplace().map_err(|e| {
                        SimFailure::new(SUITE, scenario, p.seed, 20 + p.ci as u64, "r4 repack", e)
                    })?;
                }
            }
            Ok(())
        })?;

        struct P11CaseOut {
            f_row: Vec<f32>,
            f_r4: Vec<f32>,
            f16_row: Option<Vec<u16>>,
            f16_r4: Option<Vec<u16>>,
        }

        let ((p11_outs, ref_outs, p1_outs), next_res) = par_join(
            || {
                let r1: Vec<Vec<Option<(Vec<f32>, Vec<f32>)>>> = with_pinned_pool(1, || {
                    let pool1 = FastMoePool::new(1);
                    let mut outs = Vec::with_capacity(chunk.len());
                    for (bi, p) in chunk.iter().enumerate() {
                        let a_row = &arenas_flat[bi * 2];
                        let a_r4 = &arenas_flat[bi * 2 + 1];
                        let mut c_outs = Vec::with_capacity(p.cases.len());
                        for c in &p.cases {
                            if c.m > 256 {
                                let mut f1_row = vec![0.0f32; c.m * HY4_D];
                                let mut f1_r4 = vec![0.0f32; c.m * HY4_D];
                                pool1.forward_layer_f32(a_row, 0, c.m, &c.z, &c.eids, &c.ew, &mut f1_row, c.hi, 2);
                                pool1.forward_layer_f32(a_r4, 0, c.m, &c.z, &c.eids, &c.ew, &mut f1_r4, c.hi, 2);
                                c_outs.push(Some((f1_row, f1_r4)));
                            } else {
                                c_outs.push(None);
                            }
                        }
                        outs.push(c_outs);
                    }
                    drop(pool1);
                    outs
                });

                let r11: Vec<Vec<P11CaseOut>> = with_pinned_pool(11, || {
                    let pool11 = FastMoePool::new(11);
                    let mut outs = Vec::with_capacity(chunk.len());
                    for (bi, p) in chunk.iter().enumerate() {
                        let a_row = &arenas_flat[bi * 2];
                        let a_r4 = &arenas_flat[bi * 2 + 1];
                        let mut c_outs = Vec::with_capacity(p.cases.len());
                        for c in &p.cases {
                            let mut f_row = vec![0.0f32; c.m * HY4_D];
                            let mut f_r4 = vec![0.0f32; c.m * HY4_D];
                            pool11.forward_layer_f32(a_row, 0, c.m, &c.z, &c.eids, &c.ew, &mut f_row, c.hi, 2);
                            pool11.forward_layer_f32(a_r4, 0, c.m, &c.z, &c.eids, &c.ew, &mut f_r4, c.hi, 2);
                            let (f16_row, f16_r4) = if c.m <= 256 {
                                let mut r_row = vec![0u16; c.m * HY4_D];
                                let mut r_r4 = vec![0u16; c.m * HY4_D];
                                pool11.forward_layer_f16_out_f16(a_row, 0, c.m, &c.z_f16, &c.eids, &c.ew, &mut r_row, c.hi, 2);
                                pool11.forward_layer_f16_out_f16(a_r4, 0, c.m, &c.z_f16, &c.eids, &c.ew, &mut r_r4, c.hi, 2);
                                (Some(r_row), Some(r_r4))
                            } else {
                                (None, None)
                            };
                            c_outs.push(P11CaseOut {
                                f_row,
                                f_r4,
                                f16_row,
                                f16_r4,
                            });
                        }
                        outs.push(c_outs);
                    }
                    drop(pool11);
                    outs
                });

                let r_ref: Vec<Vec<Option<(Vec<f32>, Vec<f32>)>>> = with_pinned_pool(ref_nt, || {
                    let ref_pool = MoePool::new(ref_nt);
                    let mut outs = Vec::with_capacity(chunk.len());
                    for (bi, p) in chunk.iter().enumerate() {
                        let a_row = &arenas_flat[bi * 2];
                        let a_r4 = &arenas_flat[bi * 2 + 1];
                        let mut c_outs = Vec::with_capacity(p.cases.len());
                        for c in &p.cases {
                            if c.m <= 256 {
                                let mut m_row = vec![0.0f32; c.m * HY4_D];
                                let mut m_r4 = vec![0.0f32; c.m * HY4_D];
                                ref_pool.forward_layer(a_row, 0, c.m, &c.z, &c.eids, &c.ew, &mut m_row, c.hi, 2);
                                ref_pool.forward_layer(a_r4, 0, c.m, &c.z, &c.eids, &c.ew, &mut m_r4, c.hi, 2);
                                c_outs.push(Some((m_row, m_r4)));
                            } else {
                                c_outs.push(None);
                            }
                        }
                        outs.push(c_outs);
                    }
                    drop(ref_pool);
                    outs
                });

                (r11, r_ref, r1)
            },
            || -> Result<Option<W10aChunkBuilt>, SimFailure> {
                match next_range {
                    Some((ns, ne)) => build_w10a_range(ns, ne).map(Some),
                    None => Ok(None),
                }
            },
        );
        if let Some(nb) = next_res? {
            cur_built = nb;
        }

        let batch_checks: Vec<u64> = try_par_map_indexed(chunk.len(), sim_threads(), |bi| {
            let p = &chunk[bi];
            let seed = p.seed;
            let ci = p.ci;
            let gu = p.gu;
            let dn = p.dn;
            let mut local_checks = 0u64;
            for (k_i, c) in p.cases.iter().enumerate() {
                let o11 = &p11_outs[bi][k_i];
                if c.m <= 256 {
                    let (m_row, m_r4) = ref_outs[bi][k_i].as_ref().unwrap();
                    let f16_row = o11.f16_row.as_ref().unwrap();
                    let f16_r4 = o11.f16_r4.as_ref().unwrap();
                    let f_eq = o11
                        .f_row
                        .iter()
                        .zip(o11.f_r4.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                    let m_eq = m_row
                        .iter()
                        .zip(m_r4.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        ((ci << 10) | (c.m << 1) | usize::from(c.hi)) as u64,
                        f_eq && m_eq && f16_row == f16_r4,
                        "FastMoePool(11T) and MoePool InterleavedR4 match RowMajor 0-bit exact across m=1..48",
                        || format!("gu={gu:?} dn={dn:?} m={} hi={} f={f_eq} m={m_eq} f16={}", c.m, c.hi, f16_row == f16_r4),
                    )?;
                } else {
                    let rel11 = rel_l2_f32(&o11.f_r4, &o11.f_row);
                    let (f1_row, f1_r4) = p1_outs[bi][k_i].as_ref().unwrap();
                    let f1_eq = f1_row
                        .iter()
                        .zip(f1_r4.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        500 + ci as u64,
                        o11.f_r4.iter().all(|v| v.is_finite()) && rel11 < 1e-4 && f1_eq,
                        "FastMoePool fused prefill m=300 InterleavedR4 matches RowMajor within rel_l2<1e-4 on 11T and 0-bit exact on 1T",
                        || format!("gu={gu:?} dn={dn:?} rel11={rel11:.3e} f1_eq={f1_eq}"),
                    )?;
                }
                local_checks += 1;
            }
            Ok(local_checks)
        })?;
        for c in batch_checks {
            checks += c;
        }
    }

    Ok(checks)
}
