use std::collections::BTreeSet;
use std::io::Write;
use ti_dsv41::config::Dsv41Config;
use ti_dsv41::cpu_iq::Dsv41CpuPool;
use ti_dsv41::dspark::{argmax_f32_fast, sample_compact_draft_candidates, DsparkConfidenceScheduler, LiveVerifyCostTracker, PrunedDraftVocab, DSPARK_BLOCK_SIZE, DSPARK_LOGIT_COMPACT_CAP};
use ti_dsv41::engram::{
    engram_hash_sequence, engram_row_bytes, gather_engram_rows_f32, gather_engram_rows_f32_typed,
    gather_engram_rows_pread, gather_engram_rows_pread_typed,
};
use ti_dsv41::kv::DSV41_MAX_SPEC_M;
use ti_dsv41::suffix::{VerifyCostModel, SUFFIX_MAX_K};
use ti_dsv41::tables::KVALUES_IQ4NL;
use ti_dsv41::vcache::align_page_range;
use ti_format::gguf::GgmlType;
use crate::harness::{check_close_f64, check_invariant, SimFailure, SimRng, TempFileGuard};
use crate::oracle_quants::{independent_dequant_f64, oracle_f16_to_f64};
use super::moe_r4::inward_align_4k_range;
use super::SUITE;

pub(super) fn dummy_dsv41_engram_cfg(rng: &mut SimRng) -> Dsv41Config {
    let mut token_map = vec![10i32, 11, 2, -1, 40];
    for _ in 0..8 {
        if rng.chance(1, 5) {
            token_map.push(-1);
        } else {
            token_map.push(rng.range_i32(50, 200));
        }
    }
    Dsv41Config {
        block_count: 40,
        n_embd: 5120,
        context_length: 1048576,
        n_head: 64,
        n_head_kv: 1,
        n_embd_head_k: 512,
        n_embd_head_v: 512,
        n_rot: 64,
        n_lora_q: 1280,
        o_lora_rank: 1024,
        o_group_count: 8,
        sliding_window: 128,
        n_expert: 384,
        n_expert_used: 6,
        n_expert_shared: 1,
        n_ff_exp: 2304,
        expert_gating_func: 4,
        expert_weights_scale: 1.5,
        expert_weights_norm: true,
        swiglu_clamp_exp: vec![10.0; 40],
        swiglu_clamp_shexp: vec![10.0; 40],
        rope_freq_base: 10000.0,
        rope_freq_scale: 1.0 / 16.0,
        rope_orig_ctx: 65536,
        yarn_beta_fast: 32.0,
        yarn_beta_slow: 1.0,
        rms_eps: 1e-20,
        indexer_head_count: 32,
        indexer_key_length: 128,
        indexer_top_k: 512,
        compress_ratios: vec![0; 43],
        compress_rope_freq_base: 160000.0,
        kv_src: vec![-1; 40],
        topk_src: vec![-1; 40],
        cand_src: 20,
        cand_topk_blocks: 2048,
        cand_block_size: 8,
        hc_mult: 4,
        hc_sinkhorn_iters: 20,
        hc_eps: 1e-6,
        ple_layers: vec![1, 14],
        ple_ngram_size: 4,
        ple_heads_per_ngram: 2,
        ple_head_dim: 256,
        ple_n_heads: 6,
        ple_layer_multipliers: vec![101, 203, 307, 409, 503, 607, 709, 809],
        ple_head_offsets: vec![0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100],
        ple_head_vocab_sizes: vec![97, 89, 83, 79, 73, 71, 67, 61, 59, 53, 47, 43],
        engram_pad_token_id: 2,
        engram_token_map: token_map,
    }
}

pub(super) fn run_dsv41_engram_pure(
    seed: u64,
    run_pread: bool,
) -> Result<(u64, Option<(Vec<u8>, Vec<u32>, Vec<f32>)>), SimFailure> {
    let scenario = "dsv41_engram_hash_and_iq4_nl_gather";
    let mut rng = SimRng::new(seed ^ 0xD541_0003);
    let cfg = dummy_dsv41_engram_cfg(&mut rng);
    let seq_len = rng.range_usize(6, 20);
    let mut tokens = vec![3i32, 4, 0, 1];
    while tokens.len() < seq_len {
        tokens.push(rng.range_i32(0, cfg.engram_token_map.len() as i32 - 1));
    }

    let mut out = vec![0u32; seq_len * cfg.ple_n_heads];
    engram_hash_sequence(&cfg, 0, &tokens, 0, &mut out);

    let pad_cid = cfg.engram_token_map[cfg.engram_pad_token_id] as u64;
    let mult = &cfg.ple_layer_multipliers[0..cfg.ple_ngram_size];
    for pos in 0..seq_len {
        let mut slots = vec![pad_cid; cfg.ple_ngram_size];
        let mut blocked = false;
        for g in 0..cfg.ple_ngram_size {
            if blocked || pos < g {
                slots[g] = pad_cid;
                continue;
            }
            let tid = tokens[pos - g];
            let cid = if tid >= 0 && (tid as usize) < cfg.engram_token_map.len() {
                cfg.engram_token_map[tid as usize]
            } else {
                -1
            };
            if cid < 0 {
                blocked = true;
                slots[g] = pad_cid;
            } else {
                slots[g] = cid as u64;
            }
        }
        let mut h = slots[0].wrapping_mul(mult[0]);
        for n in 2..=cfg.ple_ngram_size {
            h ^= slots[n - 1].wrapping_mul(mult[n - 1]);
            for k in 0..cfg.ple_heads_per_ngram {
                let h_idx = (n - 2) * cfg.ple_heads_per_ngram + k;
                let exp = (h % (cfg.ple_head_vocab_sizes[h_idx] as u64)) as u32
                    + cfg.ple_head_offsets[h_idx];
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    pos as u64,
                    out[pos * cfg.ple_n_heads + h_idx] == exp,
                    "dsv41 engram_hash_sequence matches independent blocked-propagation oracle",
                    || {
                        format!(
                            "pos={pos} head={h_idx} got={} exp={exp}",
                            out[pos * cfg.ple_n_heads + h_idx]
                        )
                    },
                )?;
            }
        }
    }

    let mut tbl = vec![0u8; 8 * 144];
    for row in 0..8usize {
        let r = &mut tbl[row * 144..(row + 1) * 144];
        for b in 0..8usize {
            let blk = &mut r[b * 18..(b + 1) * 18];
            let d16 = 0x3800u16 + (row as u16) * 16 + (b as u16);
            blk[0..2].copy_from_slice(&d16.to_le_bytes());
            for k in 2..18 {
                blk[k] = rng.next_u8();
            }
        }
    }
    let ids: Vec<u32> = (0..64).map(|_| rng.next_usize(8) as u32).collect();
    let mut gathered = vec![0.0f32; ids.len() * 256];
    gather_engram_rows_f32(&tbl, 256, &ids, &mut gathered);
    for (qi, &rid) in ids.iter().enumerate() {
        let row_bytes = &tbl[(rid as usize) * 144..(rid as usize + 1) * 144];
        for b in 0..8usize {
            let blk = &row_bytes[b * 18..(b + 1) * 18];
            let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
            for j in 0..16 {
                let lo = KVALUES_IQ4NL[(blk[2 + j] & 0x0f) as usize] as f64;
                let hi = KVALUES_IQ4NL[(blk[2 + j] >> 4) as usize] as f64;
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    qi as u64,
                    "IQ4_NL gather low",
                    gathered[qi * 256 + b * 32 + j] as f64,
                    d * lo,
                    1e-5,
                    1e-5,
                )?;
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    qi as u64,
                    "IQ4_NL gather high",
                    gathered[qi * 256 + b * 32 + 16 + j] as f64,
                    d * hi,
                    1e-5,
                    1e-5,
                )?;
            }
        }
    }
    let mut checks = 2u64;

    let engram_types: [(GgmlType, usize); 6] = [
        (GgmlType::IQ4_NL, 144),
        (GgmlType::Q5_K, 176),
        (GgmlType::Q6_K, 210),
        (GgmlType::Q8_0, 272),
        (GgmlType::F16, 512),
        (GgmlType::BF16, 512),
    ];
    for &(ty, exp_rb) in &engram_types {
        check_invariant(
            SUITE,
            scenario,
            seed,
            50,
            engram_row_bytes(ty, 256).ok() == Some(exp_rb)
                && engram_row_bytes(ty, 128).is_err()
                && engram_row_bytes(ty, 0).is_err(),
            "engram_row_bytes exact row size and head_dim validation",
            || format!("ty={ty:?} got={:?} exp={exp_rb}", engram_row_bytes(ty, 256)),
        )?;
        let typed_tbl = make_random_engram_table(ty, 8, &mut rng);
        let mut typed_out = vec![0.0f32; ids.len() * 256];
        gather_engram_rows_f32_typed(&typed_tbl, ty, 256, &ids, &mut typed_out).map_err(|e| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                51,
                "gather_engram_rows_f32_typed",
                e.to_string(),
            )
        })?;
        for (qi, &rid) in ids.iter().enumerate() {
            let row_slice = &typed_tbl[(rid as usize) * exp_rb..(rid as usize + 1) * exp_rb];
            let oracle_row = independent_dequant_f64(ty, row_slice, 256);
            for j in 0..256 {
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    qi as u64,
                    &format!("engram typed mmap {ty:?} vs independent f64 oracle"),
                    typed_out[qi * 256 + j] as f64,
                    oracle_row[j],
                    1e-5,
                    1e-5,
                )?;
            }
        }
        let mut bad_out = vec![0.0f32; 256];
        check_invariant(
            SUITE,
            scenario,
            seed,
            52,
            gather_engram_rows_f32_typed(&typed_tbl, ty, 256, &[8u32], &mut bad_out).is_err()
                && gather_engram_rows_f32_typed(&typed_tbl, ty, 256, &[0u32], &mut bad_out[..128])
                    .is_err(),
            "gather_engram_rows_f32_typed rejects out-of-bounds row and wrong output length",
            || format!("ty={ty:?}"),
        )?;
        checks += 2;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        53,
        engram_row_bytes(GgmlType::Q3_K, 256).is_err()
            && engram_row_bytes(GgmlType::F32, 256).is_err(),
        "engram_row_bytes rejects unsupported quant types",
        || "expected Err for Q3_K and F32".to_string(),
    )?;
    checks += 1;

    let pread_payload = if run_pread {
        Some((tbl, ids, gathered))
    } else {
        None
    };

    Ok((checks, pread_payload))
}

fn make_random_engram_table(ty: GgmlType, nrows: usize, rng: &mut SimRng) -> Vec<u8> {
    let rb = engram_row_bytes(ty, 256).unwrap();
    let mut tbl = vec![0u8; nrows * rb];
    for row in 0..nrows {
        let r = &mut tbl[row * rb..(row + 1) * rb];
        match ty {
            GgmlType::IQ4_NL => {
                for b in 0..8usize {
                    let blk = &mut r[b * 18..(b + 1) * 18];
                    let d16 = 0x3400u16.wrapping_add((rng.next_u32() & 0x07FF) as u16);
                    blk[0..2].copy_from_slice(&d16.to_le_bytes());
                    for k in 2..18 {
                        blk[k] = rng.next_u8();
                    }
                }
            }
            GgmlType::Q5_K => {
                let d16 = 0x3000u16.wrapping_add((rng.next_u32() & 0x07FF) as u16);
                let dm16 = 0x2C00u16.wrapping_add((rng.next_u32() & 0x07FF) as u16);
                r[0..2].copy_from_slice(&d16.to_le_bytes());
                r[2..4].copy_from_slice(&dm16.to_le_bytes());
                for byte in &mut r[4..176] {
                    *byte = rng.next_u8();
                }
            }
            GgmlType::Q6_K => {
                for byte in &mut r[0..208] {
                    *byte = rng.next_u8();
                }
                let sign = if rng.chance(1, 2) { 0x8000u16 } else { 0u16 };
                let d16 = sign | 0x2C00u16.wrapping_add((rng.next_u32() & 0x07FF) as u16);
                r[208..210].copy_from_slice(&d16.to_le_bytes());
            }
            GgmlType::Q8_0 => {
                for b in 0..8usize {
                    let blk = &mut r[b * 34..(b + 1) * 34];
                    let sign = if rng.chance(1, 2) { 0x8000u16 } else { 0u16 };
                    let d16 = sign | 0x3000u16.wrapping_add((rng.next_u32() & 0x07FF) as u16);
                    blk[0..2].copy_from_slice(&d16.to_le_bytes());
                    for k in 2..34 {
                        blk[k] = rng.next_u8();
                    }
                }
            }
            GgmlType::F16 => {
                for j in 0..256usize {
                    let sign = if rng.chance(1, 2) { 0x8000u16 } else { 0u16 };
                    let h = sign | ((((rng.next_u32() % 24) as u16) + 3) << 10) | ((rng.next_u32() as u16) & 0x03FF);
                    r[j * 2..j * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
            GgmlType::BF16 => {
                for j in 0..256usize {
                    let sign = if rng.chance(1, 2) { 0x8000u16 } else { 0u16 };
                    let b = sign | ((((rng.next_u32() % 64) as u16) + 96) << 7) | ((rng.next_u32() as u16) & 0x007F);
                    r[j * 2..j * 2 + 2].copy_from_slice(&b.to_le_bytes());
                }
            }
            _ => unreachable!(),
        }
    }
    tbl
}

pub(super) fn run_dsv41_engram_pread_with_pool(
    seed: u64,
    tbl: &[u8],
    ids: &[u32],
    gathered: &[f32],
    pool: &Dsv41CpuPool,
) -> Result<u64, SimFailure> {
    let scenario = "dsv41_engram_hash_and_iq4_nl_gather";
    let guard = TempFileGuard::new("dsv41_eng_pread", seed, "bin");
    let pad = vec![0xA5u8; 64];
    {
        let mut f = std::fs::File::create(guard.path()).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 100, "create pread file", e.to_string())
        })?;
        f.write_all(&pad)
            .and_then(|_| f.write_all(tbl))
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 100, "write pread file", e.to_string()))?;
    }
    let f = std::fs::File::open(guard.path()).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 101, "open pread file", e.to_string())
    })?;
    let mut pread_out = vec![0.0f32; ids.len() * 256];
    gather_engram_rows_pread(&f, 64, 256, ids, &mut pread_out, Some(pool)).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 101, "gather_engram_rows_pread", e.to_string())
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        101,
        pread_out == gathered,
        "gather_engram_rows_pread matches gather_engram_rows_f32 bit-exact",
        || "pread vs mmap output mismatch".to_string(),
    )?;

    let mut rng = SimRng::new(seed ^ 0xE67A_1214);
    let par_ids: Vec<u32> = (0..160).map(|_| rng.next_usize(10) as u32).collect();
    let mut checks = 1u64;
    for (ti, ty) in [
        GgmlType::IQ4_NL,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::Q8_0,
        GgmlType::F16,
        GgmlType::BF16,
    ]
    .into_iter()
    .enumerate()
    {
        let rb = engram_row_bytes(ty, 256).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 110 + ti as u64, "engram_row_bytes", e.to_string())
        })?;
        let t_tbl = make_random_engram_table(ty, 10, &mut rng);
        let mut mmap_out = vec![0.0f32; par_ids.len() * 256];
        gather_engram_rows_f32_typed(&t_tbl, ty, 256, &par_ids, &mut mmap_out).map_err(|e| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                110 + ti as u64,
                "gather_engram_rows_f32_typed",
                e.to_string(),
            )
        })?;

        let t_guard = TempFileGuard::new("dsv41_eng_pread_typed", seed, "bin");
        {
            let mut tf = std::fs::File::create(t_guard.path()).map_err(|e| {
                SimFailure::new(
                    SUITE,
                    scenario,
                    seed,
                    110 + ti as u64,
                    "create typed pread file",
                    e.to_string(),
                )
            })?;
            tf.write_all(&pad)
                .and_then(|_| tf.write_all(&t_tbl))
                .map_err(|e| {
                    SimFailure::new(
                        SUITE,
                        scenario,
                        seed,
                        110 + ti as u64,
                        "write typed pread file",
                        e.to_string(),
                    )
                })?;
        }
        let tf = std::fs::File::open(t_guard.path()).map_err(|e| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                110 + ti as u64,
                "open typed pread file",
                e.to_string(),
            )
        })?;
        let mut pread_par = vec![0.0f32; par_ids.len() * 256];
        let mut pread_ser = vec![0.0f32; par_ids.len() * 256];
        gather_engram_rows_pread_typed(&tf, 64, ty, 256, &par_ids, &mut pread_par, Some(pool))
            .map_err(|e| {
                SimFailure::new(
                    SUITE,
                    scenario,
                    seed,
                    110 + ti as u64,
                    "gather_engram_rows_pread_typed parallel",
                    e.to_string(),
                )
            })?;
        gather_engram_rows_pread_typed(&tf, 64, ty, 256, &par_ids, &mut pread_ser, None)
            .map_err(|e| {
                SimFailure::new(
                    SUITE,
                    scenario,
                    seed,
                    110 + ti as u64,
                    "gather_engram_rows_pread_typed serial",
                    e.to_string(),
                )
            })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            110 + ti as u64,
            pread_par == mmap_out && pread_ser == mmap_out,
            "gather_engram_rows_pread_typed parallel and serial match mmap bit-exact",
            || format!("ty={ty:?} rb={rb}"),
        )?;
        for &rid in &[0u32, 5, 9] {
            let oracle_row = independent_dequant_f64(
                ty,
                &t_tbl[(rid as usize) * rb..(rid as usize + 1) * rb],
                256,
            );
            if let Some(qi) = par_ids.iter().position(|&id| id == rid) {
                for j in 0..256 {
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        110 + ti as u64,
                        &format!("engram pread {ty:?} vs independent f64 oracle"),
                        pread_par[qi * 256 + j] as f64,
                        oracle_row[j],
                        1e-5,
                        1e-5,
                    )?;
                }
            }
        }
        checks += 2;
    }

    Ok(checks)
}

fn oracle_inward_4k_pages(offset: u64, len: usize) -> Option<(u64, u64)> {
    const PAGE: u64 = 4096;
    let raw_end = offset.checked_add(len as u64)?;
    let first_page = offset / PAGE;
    let mut start_page: Option<u64> = None;
    let mut end_page: u64 = 0;
    let max_pages = (len as u64) / PAGE + 2;
    for step in 0..=max_pages {
        let Some(p) = first_page.checked_add(step) else {
            break;
        };
        let Some(p_start) = p.checked_mul(PAGE) else {
            break;
        };
        let Some(p_end) = p_start.checked_add(PAGE) else {
            break;
        };
        if p_start >= raw_end {
            break;
        }
        if p_start >= offset && p_end <= raw_end {
            if start_page.is_none() {
                start_page = Some(p_start);
            }
            end_page = p_end;
        }
    }
    start_page.map(|s| (s, end_page - s))
}

fn oracle_expected_tokens_f64(p_hats: &[f32], k: usize) -> f64 {
    let mut expected = 1.0f64;
    let mut survival = 1.0f64;
    for &p in p_hats.iter().take(k) {
        survival *= (p.clamp(0.0, 1.0)) as f64;
        expected += survival;
    }
    expected
}

fn oracle_optimal_k_f64(
    cm: &VerifyCostModel,
    p_hats: &[f32],
    draft_overhead_ms: f32,
    min_speedup: f32,
) -> (usize, f64, f64) {
    let t1 = cm.cost_ms(1) as f64;
    let max_k = p_hats.len().min(SUFFIX_MAX_K);
    if max_k == 0 {
        return (0, 1.0, 1.0);
    }
    let mut best_k = 0usize;
    let mut best_sp = 1.0f64;
    let mut second_sp = 1.0f64;
    let mut expected = 1.0f64;
    let mut survival = 1.0f64;
    let d_ms = draft_overhead_ms.max(0.0) as f64;
    for k in 1..=max_k {
        survival *= (p_hats[k - 1].clamp(0.0, 1.0)) as f64;
        expected += survival;
        let total_ms = d_ms + cm.cost_ms(k + 1) as f64;
        let sp = (expected / total_ms) * t1;
        if sp > best_sp {
            second_sp = best_sp;
            best_sp = sp;
            best_k = k;
        } else if sp > second_sp {
            second_sp = sp;
        }
    }
    let margin = (best_sp - second_sp).abs().min((best_sp - min_speedup as f64).abs());
    if best_sp >= min_speedup as f64 {
        (best_k, best_sp, margin)
    } else {
        (0, 1.0, margin)
    }
}

fn oracle_select_post_draft_k_f64(
    sched: &DsparkConfidenceScheduler,
    raw_confs: &[f32],
) -> (usize, f64, f64) {
    let n = raw_confs.len().min(DSPARK_BLOCK_SIZE);
    if n == 0 {
        return (0, 1.0, 1.0);
    }
    let mut cal = [0.0f64; DSPARK_BLOCK_SIZE];
    for i in 0..n {
        cal[i] = ((raw_confs[i] * sched.conf_calib).clamp(0.0, 1.0)) as f64;
    }
    let t1 = sched.cost_model.cost_ms(1) as f64;
    let draft_ms = sched.draft_ms.max(0.0) as f64;
    let mut best_k = 0usize;
    let mut best_amort = 0.0f64;
    let mut second_amort = 0.0f64;
    let mut best_sunk = 1.0f64;
    let mut min_gate_margin = 1.0f64;
    let mut expected = 1.0f64;
    let mut survival = 1.0f64;
    for k in 1..=n {
        survival *= cal[k - 1];
        expected += survival;
        let v_ms = sched.cost_model.cost_ms(k + 1) as f64;
        let sunk_sp = (expected / v_ms) * t1;
        min_gate_margin = min_gate_margin.min((sunk_sp - 1.0).abs());
        if sunk_sp >= 1.0 {
            let amort = expected / (draft_ms + v_ms);
            if amort > best_amort {
                second_amort = best_amort;
                best_amort = amort;
                best_k = k;
                best_sunk = sunk_sp;
            } else if amort > second_amort {
                second_amort = amort;
            }
        }
    }
    if best_k > 0 {
        let margin = min_gate_margin.min((best_amort - second_amort).abs());
        (best_k, best_sunk, margin)
    } else if n >= 2 && cal[0] >= (0.65f32 as f64) && cal[1] >= (0.55f32 as f64) {
        let exp = 1.0 + cal[0] + cal[0] * cal[1];
        let fb_margin = min_gate_margin
            .min((cal[0] - 0.65f32 as f64).abs())
            .min((cal[1] - 0.55f32 as f64).abs());
        (2, exp * t1 / sched.cost_model.cost_ms(3) as f64, fb_margin)
    } else if cal[0] >= (0.55f32 as f64) {
        let fb_margin = min_gate_margin
            .min((cal[0] - 0.65f32 as f64).abs())
            .min((cal[0] - 0.55f32 as f64).abs());
        (1, (1.0 + cal[0]) * t1 / sched.cost_model.cost_ms(2) as f64, fb_margin)
    } else {
        let fb_margin = min_gate_margin.min((cal[0] - 0.55f32 as f64).abs());
        (0, 1.0, fb_margin)
    }
}

pub(super) fn run_dsv41_spec_k_selection_and_page_align_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "dsv41_spec_k_selection_and_page_align_diff";
    let mut rng = SimRng::new(seed ^ 0xD541_0007);
    let mut checks = 0u64;

    let mut spiked_cm = VerifyCostModel::tiberius_regime_b();
    for m in 2..=DSV41_MAX_SPEC_M {
        for _ in 0..8 {
            spiked_cm.observe_ms(m, 521.0);
        }
    }
    let models = [
        VerifyCostModel::tiberius_regime_a(),
        VerifyCostModel::tiberius_regime_b(),
        spiked_cm,
        VerifyCostModel {
            costs_ms: [0.0, 20.0, 25.0, 30.0, 36.0, 42.0, 49.0, 56.0, 64.0],
            ema_alpha: 0.10,
        },
        VerifyCostModel {
            costs_ms: [0.0, 120.0, 198.0, 276.0, 354.0, 432.0, 510.0, 588.0, 666.0],
            ema_alpha: 0.10,
        },
    ];

    let extreme_inputs: [&[f32]; 7] = [
        &[],
        &[0.0, 0.0, 0.0, 0.0, 0.0],
        &[-1.0, -0.5, 0.0, 2.5, 100.0],
        &[f32::NAN, 0.9, 0.9, 0.9, 0.9],
        &[0.8, f32::NAN, 0.9, 0.9, 0.9],
        &[f32::INFINITY, f32::NEG_INFINITY, 0.8, 0.7],
        &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    ];
    let extreme_drafts: [f32; 7] = [0.0, -5.0, 8.5, 521.0, 1.0e5, f32::NAN, f32::INFINITY];

    for (mi, cm) in models.iter().enumerate() {
        for &d_ms in &extreme_drafts {
            let sched = DsparkConfidenceScheduler {
                cost_model: cm.clone(),
                draft_ms: d_ms,
                min_speedup: 1.02,
                p_min_early_stop: 0.30,
                conf_calib: 1.0,
            };
            for (ei, &confs) in extreme_inputs.iter().enumerate() {
                let (k_post, sp_post) = sched.select_post_draft_k(confs);
                let max_k = confs.len().min(DSPARK_BLOCK_SIZE);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    (mi * 64 + ei) as u64,
                    k_post <= max_k && sp_post.is_finite() && sp_post > 0.0,
                    "select_post_draft_k never produces NaN/Inf/out-of-bounds under extreme inputs",
                    || format!("mi={mi} d_ms={d_ms} ei={ei} k={k_post}/{max_k} sp={sp_post}"),
                )?;
                if confs.is_empty() || confs.iter().all(|&c| c == 0.0) {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        (mi * 64 + ei) as u64,
                        k_post == 0 && (sp_post - 1.0).abs() < 1e-6,
                        "empty or zero-confidence input returns (0, 1.0)",
                        || format!("k={k_post} sp={sp_post}"),
                    )?;
                }
                let (k_opt, sp_opt) = cm.optimal_k(confs, d_ms, 1.02);
                let max_opt = confs.len().min(SUFFIX_MAX_K);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    (mi * 64 + ei) as u64,
                    k_opt <= max_opt && sp_opt.is_finite() && sp_opt >= 1.0,
                    "VerifyCostModel::optimal_k stays bounded and finite >= 1.0 under extreme inputs",
                    || format!("mi={mi} d_ms={d_ms} ei={ei} k_opt={k_opt}/{max_opt} sp_opt={sp_opt}"),
                )?;
            }
        }
    }
    checks += 1;

    let probe_sched = DsparkConfidenceScheduler {
        cost_model: VerifyCostModel {
            costs_ms: [0.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0],
            ema_alpha: 0.10,
        },
        draft_ms: 12.0,
        min_speedup: 1.02,
        p_min_early_stop: 0.30,
        conf_calib: 1.0,
    };
    let (kp2, sp2) = probe_sched.select_post_draft_k(&[0.68, 0.60, 0.20, 0.10]);
    let (kp1, sp1) = probe_sched.select_post_draft_k(&[0.58, 0.20, 0.10, 0.10]);
    let (kp0, sp0) = probe_sched.select_post_draft_k(&[0.54, 0.99, 0.99, 0.99]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        10,
        kp2 == 2
            && sp2.is_finite()
            && sp2 > 0.0
            && kp1 == 1
            && sp1.is_finite()
            && sp1 > 0.0
            && kp0 == 0
            && (sp0 - 1.0).abs() < 1e-6,
        "select_post_draft_k probe fallback prevents 0-verify deadlock at high conf and gates low conf",
        || format!("kp2=({kp2},{sp2}) kp1=({kp1},{sp1}) kp0=({kp0},{sp0})"),
    )?;
    checks += 1;

    const DRAFT_GRID: [f32; 8] = [0.0, 1.0, 4.0, 8.5, 12.5, 25.0, 60.0, 200.0];
    for case_idx in 0..32u64 {
        let cm = &models[rng.next_usize(models.len())];
        let n_confs = rng.range_usize(1, 7);
        let mut confs: Vec<f32> = (0..n_confs).map(|_| rng.next_f32()).collect();
        if rng.chance(1, 2) {
            confs.sort_by(|a, b| b.total_cmp(a));
        }
        let conf_calib = 0.65 + rng.next_f32() * 0.50;
        let draft_ms = DRAFT_GRID[rng.next_usize(DRAFT_GRID.len())];
        let min_sp = 1.0 + rng.next_f32() * 0.35;

        let (k_opt, sp_opt) = cm.optimal_k(&confs, draft_ms, min_sp);
        let (ok_ref, osp_ref, omargin) = oracle_optimal_k_f64(cm, &confs, draft_ms, min_sp);
        check_invariant(
            SUITE,
            scenario,
            seed,
            20 + case_idx,
            k_opt <= confs.len().min(SUFFIX_MAX_K)
                && sp_opt.is_finite()
                && sp_opt >= 1.0
                && (k_opt == 0 || sp_opt + 1e-6 >= min_sp),
            "optimal_k output satisfies range and min_speedup contract",
            || format!("k={k_opt} sp={sp_opt} min_sp={min_sp}"),
        )?;
        if omargin > 1e-4 {
            check_invariant(
                SUITE,
                scenario,
                seed,
                20 + case_idx,
                k_opt == ok_ref && ((sp_opt as f64) - osp_ref).abs() <= 1e-4,
                "optimal_k matches independent f64 oracle",
                || format!("got=({k_opt},{sp_opt}) ref=({ok_ref},{osp_ref}) margin={omargin}"),
            )?;
        }

        let confs_hi: Vec<f32> = confs
            .iter()
            .map(|&c| (c + rng.next_f32() * 0.35).min(1.0))
            .collect();
        let (_, sp_hi) = cm.optimal_k(&confs_hi, draft_ms, min_sp);
        let (k_hi_draft, sp_hi_draft) = cm.optimal_k(&confs, draft_ms + 25.0, min_sp);
        let (k_hi_minsp, _) = cm.optimal_k(&confs, draft_ms, min_sp + 0.25);
        check_invariant(
            SUITE,
            scenario,
            seed,
            20 + case_idx,
            sp_hi + 1e-5 >= sp_opt
                && sp_hi_draft <= sp_opt + 1e-5
                && (k_opt > 0 || k_hi_draft == 0)
                && (k_hi_minsp == 0 || k_hi_minsp == k_opt),
            "optimal_k monotonicity in confidences, draft_ms, and min_speedup",
            || {
                format!(
                    "sp_opt={sp_opt} sp_hi={sp_hi} sp_hi_draft={sp_hi_draft} k_opt={k_opt} k_hi_draft={k_hi_draft} k_hi_minsp={k_hi_minsp}"
                )
            },
        )?;

        let mut prev_k = 0usize;
        let mut prev_had_main = false;
        for &dm in &DRAFT_GRID {
            let sched = DsparkConfidenceScheduler {
                cost_model: cm.clone(),
                draft_ms: dm,
                min_speedup: min_sp,
                p_min_early_stop: 0.30,
                conf_calib,
            };
            let (kp, sp) = sched.select_post_draft_k(&confs);
            let (ko, _) = sched.select_optimal_k(&confs);
            let (pk_ref, psp_ref, pmargin) = oracle_select_post_draft_k_f64(&sched, &confs);
            let n_eff = confs.len().min(DSPARK_BLOCK_SIZE);
            let cal_f32: Vec<f32> = confs
                .iter()
                .take(n_eff)
                .map(|&c| (c * conf_calib).clamp(0.0, 1.0))
                .collect();
            check_invariant(
                SUITE,
                scenario,
                seed,
                20 + case_idx,
                kp <= n_eff && sp.is_finite() && sp > 0.0 && (ko == 0 || kp >= 1),
                "select_post_draft_k stays in 0..=max_k, finite > 0, and dominates select_optimal_k activation",
                || format!("dm={dm} kp={kp} sp={sp} ko={ko} n_eff={n_eff}"),
            )?;
            if kp >= 1 {
                let exp_tok = oracle_expected_tokens_f64(&cal_f32, kp);
                let amort_tps = exp_tok / (dm as f64 + cm.cost_ms(kp + 1) as f64);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    20 + case_idx,
                    amort_tps.is_finite() && amort_tps > 0.0 && exp_tok >= 1.0,
                    "select_post_draft_k yields strictly positive finite amortized throughput when k >= 1",
                    || format!("dm={dm} kp={kp} exp_tok={exp_tok} amort_tps={amort_tps}"),
                )?;
            }
            if pmargin > 1e-4 {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    20 + case_idx,
                    kp == pk_ref && ((sp as f64) - psp_ref).abs() <= 1e-4,
                    "select_post_draft_k matches independent f64 oracle",
                    || format!("dm={dm} got=({kp},{sp}) ref=({pk_ref},{psp_ref}) margin={pmargin}"),
                )?;
            }
            let in_main = kp >= 1 && sp >= 1.0 - 1e-6;
            if in_main && prev_had_main {
                let amort_cur =
                    oracle_expected_tokens_f64(&cal_f32, kp) / (dm as f64 + cm.cost_ms(kp + 1) as f64);
                let amort_prev = oracle_expected_tokens_f64(&cal_f32, prev_k)
                    / (dm as f64 + cm.cost_ms(prev_k + 1) as f64);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    20 + case_idx,
                    kp >= prev_k || (amort_cur - amort_prev).abs() <= 1e-6,
                    "select_post_draft_k k is monotonically non-decreasing in draft_ms amortization",
                    || format!("dm={dm} prev_k={prev_k} kp={kp} amort_prev={amort_prev} amort_cur={amort_cur}"),
                )?;
            }
            if in_main {
                prev_k = kp;
                prev_had_main = true;
            }
        }
        checks += 1;
    }

    let boundary_cases: [(u64, usize, Option<(u64, u64)>); 14] = [
        (0, 0, None),
        (0, 1, None),
        (0, 4095, None),
        (0, 4096, Some((0, 4096))),
        (1, 4095, None),
        (1, 4096, None),
        (4095, 4096, None),
        (1, 8190, None),
        (1, 8191, Some((4096, 4096))),
        (4096, 8192, Some((4096, 8192))),
        (4097, 8192, Some((8192, 4096))),
        (u64::MAX - 100, 200, None),
        (u64::MAX - 10, 5, None),
        (u64::MAX, 0, None),
    ];
    for (bi, &(off, len, exp)) in boundary_cases.iter().enumerate() {
        let got = inward_align_4k_range(off, len);
        let ore = oracle_inward_4k_pages(off, len);
        check_invariant(
            SUITE,
            scenario,
            seed,
            100 + bi as u64,
            got == exp && got == ore,
            "inward 4 KiB page-cache range exact boundary cases",
            || format!("off={off} len={len} got={got:?} exp={exp:?} oracle={ore:?}"),
        )?;
    }

    for i in 0..256u64 {
        let off = if i < 64 {
            rng.range_usize(0, 16_384) as u64
        } else if i < 128 {
            ((rng.range_usize(0, 64) as u64) << 30) + rng.range_usize(0, 8192) as u64
        } else {
            (rng.range_usize(1, 1024) as u64) * 4096 + rng.range_usize(0, 4095) as u64
        };
        let len = if i % 4 == 0 {
            rng.range_usize(0, 4095)
        } else if i % 4 == 1 {
            rng.range_usize(4096, 12_288)
        } else {
            rng.range_usize(0, 262_144)
        };
        let got = inward_align_4k_range(off, len);
        let ore = oracle_inward_4k_pages(off, len);
        check_invariant(
            SUITE,
            scenario,
            seed,
            200 + i,
            got == ore,
            "inward 4 KiB alignment matches brute-force page-set oracle",
            || format!("off={off} len={len} got={got:?} oracle={ore:?}"),
        )?;
        if len < 4096 {
            check_invariant(
                SUITE,
                scenario,
                seed,
                200 + i,
                got.is_none(),
                "spans < 4096 bytes always produce empty inward 4 KiB drop range",
                || format!("off={off} len={len} got={got:?}"),
            )?;
        }
        if let Some((start, alen)) = got {
            let end = start + alen;
            let raw_end = off + len as u64;
            let prev_ok = start < 4096 || (start - 4096) < off;
            let next_ok = end.saturating_add(4096) > raw_end;
            check_invariant(
                SUITE,
                scenario,
                seed,
                200 + i,
                (start & 4095) == 0
                    && (alen & 4095) == 0
                    && alen >= 4096
                    && start >= off
                    && end <= raw_end
                    && prev_ok
                    && next_ok,
                "inward 4 KiB drop range is strictly aligned, contained inside [off, off+len), and maximal",
                || format!("off={off} len={len} start={start} alen={alen} raw_end={raw_end}"),
            )?;
            if off > 0 && off <= (usize::MAX / 2) as u64 {
                let out_rng = align_page_range(off as usize, len);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    200 + i,
                    out_rng.map_or(false, |(os, olen)| {
                        (os as u64) <= off
                            && ((os + olen) as u64) >= raw_end
                            && (os as u64) <= start
                            && ((os + olen) as u64) >= end
                    }),
                    "inward fadvise range is strictly nested inside [off, off+len) inside outward align_page_range",
                    || format!("off={off} len={len} in=({start},{alen}) out={out_rng:?}"),
                )?;
            }
        }
    }
    checks += 2;

    Ok(checks)
}

fn oracle_sample_draft_logits_slice(
    logits: &[f32],
    pruned: Option<&PrunedDraftVocab>,
    temperature: f32,
    top_k: usize,
    top_n_qdist: usize,
    rng_u01: f64,
) -> (i32, Vec<(i32, f32)>) {
    let map_id = |idx: usize| -> i32 {
        match pruned {
            Some(pv) => pv.to_full_id(idx),
            None => idx as i32,
        }
    };
    let is_greedy = temperature <= 0.0 || top_k == 1;
    if is_greedy {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return (map_id(best_i), Vec::new());
    }
    let inv_t = 1.0f32 / temperature.max(1e-5);
    let k_keep = if top_k > 0 {
        top_k.min(top_n_qdist.max(1)).min(logits.len())
    } else {
        top_n_qdist.max(1).min(logits.len())
    };
    let mut pairs: Vec<(usize, f32)> = if logits.len() >= 1024 && k_keep < logits.len() {
        let mut max_l = f32::NEG_INFINITY;
        for &v in logits {
            if v > max_l {
                max_l = v;
            }
        }
        if max_l.is_finite() {
            let cutoff = max_l - 20.0 / inv_t;
            let filtered: Vec<(usize, f32)> = logits
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, v)| v >= cutoff)
                .collect();
            if !filtered.is_empty() && (top_k == 0 || filtered.len() >= k_keep) {
                filtered
            } else {
                logits.iter().copied().enumerate().collect()
            }
        } else {
            logits.iter().copied().enumerate().collect()
        }
    } else {
        logits.iter().copied().enumerate().collect()
    };
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pairs.truncate(k_keep);
    let max_l = pairs[0].1;
    let mut probs = Vec::with_capacity(pairs.len());
    let mut psum = 0.0f64;
    for &(idx, lg) in &pairs {
        let p = (((lg - max_l) * inv_t) as f64).exp();
        probs.push((map_id(idx), p));
        psum += p;
    }
    if psum <= 0.0 {
        let tid = probs[0].0;
        return (tid, vec![(tid, 1.0)]);
    }
    let target_u = rng_u01.clamp(0.0, 1.0 - 1e-12) * psum;
    let mut acc = 0.0f64;
    let mut chosen = probs[probs.len() - 1].0;
    let mut picked = false;
    let mut q_dist = Vec::with_capacity(probs.len());
    for &(fid, p) in &probs {
        acc += p;
        if !picked && acc >= target_u {
            chosen = fid;
            picked = true;
        }
        q_dist.push((fid, (p / psum) as f32));
    }
    (chosen, q_dist)
}

#[allow(clippy::too_many_arguments)]
fn check_compact_sample_bounds(
    scenario: &'static str,
    seed: u64,
    tick: u64,
    chosen: i32,
    q_dist: &[(i32, f32)],
    is_greedy: bool,
    k_keep: usize,
    compact_len: usize,
    full_vocab: usize,
) -> Result<(), SimFailure> {
    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        chosen >= 0 && (chosen as usize) < full_vocab,
        "sample_compact_draft_candidates chosen token stays in 0..full_vocab",
        || format!("chosen={chosen} full_vocab={full_vocab}"),
    )?;
    if is_greedy {
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            q_dist.is_empty(),
            "sample_compact_draft_candidates greedy mode emits empty q_dist",
            || format!("q_dist_len={}", q_dist.len()),
        )?;
        return Ok(());
    }
    let max_len = k_keep.min(compact_len);
    let mut seen = BTreeSet::new();
    let mut sum_p = 0.0f64;
    let mut chosen_in_dist = false;
    let mut prev_p = f32::INFINITY;
    let mut ok = !q_dist.is_empty() && q_dist.len() <= max_len;
    for &(fid, p) in q_dist {
        if fid < 0 || (fid as usize) >= full_vocab || !p.is_finite() || p < 0.0 || p > 1.0 + 1e-6 {
            ok = false;
        }
        if p > prev_p + 1e-7 {
            ok = false;
        }
        prev_p = p;
        if !seen.insert(fid) {
            ok = false;
        }
        if fid == chosen {
            chosen_in_dist = true;
        }
        sum_p += p as f64;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        ok && chosen_in_dist && (sum_p - 1.0).abs() <= 1e-5,
        "sample_compact_draft_candidates q_dist probabilities are normalized, sorted, distinct, and contain chosen",
        || {
            format!(
                "len={}/{} sum_p={sum_p:.8} chosen={chosen} in_dist={chosen_in_dist} ok={ok}",
                q_dist.len(),
                max_len
            )
        },
    )
}

fn oracle_select_live_post_draft_k_f64(
    sched: &DsparkConfidenceScheduler,
    raw_confs: &[f32],
    live_costs: &LiveVerifyCostTracker,
) -> (usize, f64, f64) {
    let n = raw_confs.len().min(DSPARK_BLOCK_SIZE);
    if n == 0 {
        return (0, 1.0, 1.0);
    }
    let mut cal = [0.0f64; DSPARK_BLOCK_SIZE];
    for i in 0..n {
        cal[i] = ((raw_confs[i] as f64) * (sched.conf_calib as f64)).clamp(0.0, 1.0);
    }
    let t1 = live_costs.cost_ms(1) as f64;
    let draft_ms = (sched.draft_ms.max(0.0)) as f64;
    let mut best_k = 0usize;
    let mut best_amort_tps = 0.0f64;
    let mut best_sunk_sp = 1.0f64;
    let mut runner_up_tps = 0.0f64;
    let mut min_thresh_dist = f64::INFINITY;
    let mut expected = 1.0f64;
    let mut survival = 1.0f64;
    for k in 1..=n {
        survival *= cal[k - 1];
        expected += survival;
        let v_ms = live_costs.cost_ms(k + 1) as f64;
        let sunk_sp = (expected / v_ms) * t1;
        min_thresh_dist = min_thresh_dist.min((sunk_sp - 1.02).abs());
        if sunk_sp >= 1.02 {
            let amort_tps = expected / (draft_ms + v_ms);
            if amort_tps > best_amort_tps {
                runner_up_tps = best_amort_tps;
                best_amort_tps = amort_tps;
                best_k = k;
                best_sunk_sp = sunk_sp;
            } else if amort_tps > runner_up_tps {
                runner_up_tps = amort_tps;
            }
        }
    }
    let tps_margin = if best_k > 0 && runner_up_tps > 0.0 {
        (best_amort_tps - runner_up_tps) / best_amort_tps.max(1e-12)
    } else {
        1.0
    };
    let margin = min_thresh_dist.min(tps_margin);
    if best_k > 0 {
        (best_k, best_sunk_sp, margin)
    } else {
        (0, 1.0, margin)
    }
}

pub(super) fn run_dsv41_w4_compact_sampler_and_live_roi_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "dsv41_w4_compact_sampler_and_live_roi_diff";
    let mut rng = SimRng::new(seed ^ 0xD544_000C);
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        DSPARK_LOGIT_COMPACT_CAP == 1024,
        "DSPARK_LOGIT_COMPACT_CAP equals 1024",
        || format!("got={DSPARK_LOGIT_COMPACT_CAP}"),
    )?;
    checks += 1;

    let full_vocab_small = 256usize;
    let pruned_small = 96usize;
    let scores_small: Vec<f32> = (0..full_vocab_small).map(|_| rng.next_f32()).collect();
    let pv_small = PrunedDraftVocab::build(
        full_vocab_small,
        pruned_small,
        &[0, 1, 7, 42, 128],
        Some(&scores_small),
    );

    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        sample_compact_draft_candidates(&[0], &[1.0], 0, None, 0.7, 8, 32, 0.5).is_none()
            && sample_compact_draft_candidates(&[], &[], pruned_small, None, 0.7, 8, 32, 0.5)
                .is_none()
            && sample_compact_draft_candidates(&[], &[], pruned_small, Some(&pv_small), 0.0, 0, 32, 0.5)
                .is_none()
            && sample_compact_draft_candidates(&[0, 1], &[1.0], pruned_small, None, 0.7, 0, 32, 0.5)
                .is_none()
            && sample_compact_draft_candidates(
                &[0, pruned_small as u32],
                &[1.0, 2.0],
                pruned_small,
                None,
                0.0,
                0,
                32,
                0.5,
            )
            .is_none()
            && sample_compact_draft_candidates(
                &[0, pruned_small as u32],
                &[1.0, 2.0],
                pruned_small,
                Some(&pv_small),
                0.8,
                0,
                32,
                0.5,
            )
            .is_none()
            && sample_compact_draft_candidates(
                &[0, 1, 2, 3],
                &[4.0, 3.0, 2.0, 1.0],
                pruned_small,
                None,
                0.8,
                8,
                32,
                0.5,
            )
            .is_none()
            && sample_compact_draft_candidates(
                &[0, 1],
                &[f32::NAN, 1.0],
                pruned_small,
                None,
                0.8,
                0,
                32,
                0.5,
            )
            .is_none()
            && sample_compact_draft_candidates(
                &[0, 1],
                &[f32::INFINITY, 1.0],
                pruned_small,
                None,
                0.8,
                0,
                32,
                0.5,
            )
            .is_none()
            && sample_compact_draft_candidates(
                &[0, 1],
                &[f32::NEG_INFINITY, f32::NEG_INFINITY],
                pruned_small,
                None,
                0.8,
                0,
                32,
                0.5,
            )
            .is_none()
            && sample_compact_draft_candidates(
                &[0, 1],
                &[f32::NAN, f32::NAN],
                pruned_small,
                None,
                0.0,
                0,
                32,
                0.5,
            )
            .is_none(),
        "sample_compact_draft_candidates returns None on empty, mismatch, OOB id, strict top_k shortage, and non-finite max",
        || "expected None fallback on malformed compact candidate input".to_string(),
    )?;
    let no_topk_short = sample_compact_draft_candidates(
        &[3, 1, 5],
        &[2.0, 2.5, 1.0],
        pruned_small,
        Some(&pv_small),
        0.8,
        0,
        32,
        0.25,
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        no_topk_short.as_ref().is_some_and(|(_, qd)| qd.len() == 3),
        "sample_compact_draft_candidates with top_k=0 accepts compact subsets smaller than top_n_qdist",
        || format!("res={no_topk_short:?}"),
    )?;
    let overflow_cnt = DSPARK_LOGIT_COMPACT_CAP + 1;
    let compact_fast_allowed = |cnt: usize, max_l: f32| -> bool {
        max_l.is_finite() && cnt > 0 && cnt <= DSPARK_LOGIT_COMPACT_CAP
    };
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        !compact_fast_allowed(0, 1.0)
            && compact_fast_allowed(1, 1.0)
            && compact_fast_allowed(DSPARK_LOGIT_COMPACT_CAP, 1.0)
            && !compact_fast_allowed(overflow_cnt, 1.0)
            && !compact_fast_allowed(16, f32::NAN),
        "compact buffer overflow (> DSPARK_LOGIT_COMPACT_CAP), empty (0), or non-finite max triggers full-D2H fallback",
        || format!("cap={DSPARK_LOGIT_COMPACT_CAP} overflow_cnt={overflow_cnt}"),
    )?;
    checks += 3;

    let greedy_cases: [(f32, usize); 3] = [(0.0, 0), (-0.5, 16), (0.85, 1)];
    for (gi, &(temp, top_k)) in greedy_cases.iter().enumerate() {
        let mut full = vec![-25.0f32; pruned_small];
        for v in &mut full {
            *v = rng.signed_f32(4.0);
        }
        let t0 = rng.range_usize(1, 20);
        let t1 = rng.range_usize(25, 55);
        let t2 = rng.range_usize(60, pruned_small - 1);
        full[t0] = 9.25;
        full[t1] = 9.25;
        full[t2] = 9.25;

        let mut subset_idx: Vec<usize> = vec![t2, t1, t0];
        let mut used = BTreeSet::from([t0, t1, t2]);
        let extra_n = rng.range_usize(4, 24);
        for _ in 0..extra_n {
            let idx = rng.next_usize(pruned_small);
            if used.insert(idx) {
                subset_idx.push(idx);
            }
        }
        rng.shuffle(&mut subset_idx);
        let c_ids: Vec<u32> = subset_idx.iter().map(|&i| i as u32).collect();
        let c_vals: Vec<f32> = subset_idx.iter().map(|&i| full[i]).collect();

        let got_unpruned = sample_compact_draft_candidates(
            &c_ids,
            &c_vals,
            pruned_small,
            None,
            temp,
            top_k,
            32,
            0.42,
        );
        let ref_unpruned = oracle_sample_draft_logits_slice(&full, None, temp, top_k, 32, 0.42);
        let argmax_fast = argmax_f32_fast(&full) as i32;
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + gi as u64,
            got_unpruned.as_ref() == Some(&ref_unpruned)
                && ref_unpruned.0 == t0 as i32
                && argmax_fast == t0 as i32
                && ref_unpruned.1.is_empty(),
            "greedy compact sampler matches argmax_f32_fast and breaks ties to lowest id regardless of shuffle order",
            || {
                format!(
                    "temp={temp} top_k={top_k} got={got_unpruned:?} ref={ref_unpruned:?} t0={t0}"
                )
            },
        )?;

        let got_pruned = sample_compact_draft_candidates(
            &c_ids,
            &c_vals,
            pruned_small,
            Some(&pv_small),
            temp,
            top_k,
            32,
            0.42,
        );
        let ref_pruned = pv_small.sample_pruned_draft(&full, temp, top_k, 32, 0.42);
        check_invariant(
            SUITE,
            scenario,
            seed,
            15 + gi as u64,
            got_pruned.as_ref() == Some(&ref_pruned) && ref_pruned.0 == pv_small.to_full_id(t0),
            "greedy compact sampler with PrunedDraftVocab matches sample_pruned_draft bit-exact",
            || format!("got={got_pruned:?} ref={ref_pruned:?}"),
        )?;
    }
    checks += 2;

    let full_vocab_big = 2048usize;
    let eff_vocab_big = 1536usize;
    let scores_big: Vec<f32> = (0..full_vocab_big).map(|_| rng.next_f32()).collect();
    let pv_big = PrunedDraftVocab::build(
        full_vocab_big,
        eff_vocab_big,
        &[0, 1, 2, 17, 1024],
        Some(&scores_big),
    );

    let stoch_configs: [(f32, usize, usize, usize); 8] = [
        (0.7, 0, 32, 12),
        (0.7, 16, 32, 24),
        (0.85, 24, 16, 8),
        (1.2, 8, 64, 48),
        (0.25, 0, 16, 5),
        (0.6, 5, 5, 10),
        (1.0, 0, 1, 9),
        (0.9, 32, 64, 64),
    ];
    for (ci, &(temp, top_k, top_n, peak_cnt)) in stoch_configs.iter().enumerate() {
        let mut full = vec![-120.0f32; eff_vocab_big];
        let mut peak_ids: Vec<usize> = Vec::with_capacity(peak_cnt);
        let mut chosen_set = BTreeSet::new();
        while peak_ids.len() < peak_cnt {
            let idx = rng.next_usize(eff_vocab_big);
            if chosen_set.insert(idx) {
                peak_ids.push(idx);
            }
        }
        let tie_val = 11.5f32;
        for (pi, &idx) in peak_ids.iter().enumerate() {
            full[idx] = if pi < 3 {
                tie_val
            } else {
                tie_val - 0.15 * (pi as f32) - rng.next_f32() * 0.25
            };
        }
        let inv_t = 1.0f32 / temp.max(1e-5);
        let max_l = full.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let cutoff = max_l - 20.0 / inv_t;
        let mut comp: Vec<(u32, f32)> = full
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, v)| v >= cutoff)
            .map(|(i, v)| (i as u32, v))
            .collect();
        rng.shuffle(&mut comp);
        let c_ids: Vec<u32> = comp.iter().map(|&(i, _)| i).collect();
        let c_vals: Vec<f32> = comp.iter().map(|&(_, v)| v).collect();

        let k_keep = if top_k > 0 {
            top_k.min(top_n.max(1)).min(eff_vocab_big)
        } else {
            top_n.max(1).min(eff_vocab_big)
        };
        let u_draw = match ci % 4 {
            0 => 0.0,
            1 => 1.0 - 1e-12,
            2 => -0.5,
            _ => rng.next_f64(),
        };

        let got_un = sample_compact_draft_candidates(
            &c_ids,
            &c_vals,
            eff_vocab_big,
            None,
            temp,
            top_k,
            top_n,
            u_draw,
        );
        let got_pr = sample_compact_draft_candidates(
            &c_ids,
            &c_vals,
            eff_vocab_big,
            Some(&pv_big),
            temp,
            top_k,
            top_n,
            u_draw,
        );

        if top_k > 0 && c_ids.len() < k_keep {
            check_invariant(
                SUITE,
                scenario,
                seed,
                30 + ci as u64,
                got_un.is_none() && got_pr.is_none(),
                "strict top_k compact subset smaller than k_keep returns None for fallback",
                || format!("ci={ci} len={} k_keep={k_keep}", c_ids.len()),
            )?;
        } else {
            let ref_un = oracle_sample_draft_logits_slice(&full, None, temp, top_k, top_n, u_draw);
            let ref_pr = pv_big.sample_pruned_draft(&full, temp, top_k, top_n, u_draw);
            let ref_pr_oracle = oracle_sample_draft_logits_slice(
                &full,
                Some(&pv_big),
                temp,
                top_k,
                top_n,
                u_draw,
            );

            let (u_tok, u_qd) = got_un.ok_or_else(|| {
                SimFailure::new(
                    SUITE,
                    scenario,
                    seed,
                    30 + ci as u64,
                    "unpruned compact sampler returned Some",
                    format!("ci={ci} unexpected None"),
                )
            })?;
            let (p_tok, p_qd) = got_pr.ok_or_else(|| {
                SimFailure::new(
                    SUITE,
                    scenario,
                    seed,
                    30 + ci as u64,
                    "pruned compact sampler returned Some",
                    format!("ci={ci} unexpected None"),
                )
            })?;

            check_compact_sample_bounds(
                scenario,
                seed,
                30 + ci as u64,
                u_tok,
                &u_qd,
                false,
                k_keep,
                c_ids.len(),
                eff_vocab_big,
            )?;
            check_compact_sample_bounds(
                scenario,
                seed,
                30 + ci as u64,
                p_tok,
                &p_qd,
                false,
                k_keep,
                c_ids.len(),
                full_vocab_big,
            )?;

            let un_exact = u_tok == ref_un.0
                && u_qd.len() == ref_un.1.len()
                && u_qd
                    .iter()
                    .zip(&ref_un.1)
                    .all(|(a, b)| a.0 == b.0 && a.1.to_bits() == b.1.to_bits());
            let pr_exact = p_tok == ref_pr.0
                && p_qd.len() == ref_pr.1.len()
                && p_qd
                    .iter()
                    .zip(&ref_pr.1)
                    .all(|(a, b)| a.0 == b.0 && a.1.to_bits() == b.1.to_bits())
                && ref_pr.0 == ref_pr_oracle.0
                && ref_pr.1.len() == ref_pr_oracle.1.len()
                && ref_pr
                    .1
                    .iter()
                    .zip(&ref_pr_oracle.1)
                    .all(|(a, b)| a.0 == b.0 && a.1.to_bits() == b.1.to_bits());

            check_invariant(
                SUITE,
                scenario,
                seed,
                30 + ci as u64,
                un_exact && pr_exact,
                "sample_compact_draft_candidates matches sample_draft_logits_slice and PrunedDraftVocab::sample_pruned_draft bit-exact",
                || format!("ci={ci} temp={temp} top_k={top_k} top_n={top_n} un_exact={un_exact} pr_exact={pr_exact}"),
            )?;

            let mut perm_ids = comp.clone();
            rng.shuffle(&mut perm_ids);
            let p2_ids: Vec<u32> = perm_ids.iter().map(|&(i, _)| i).collect();
            let p2_vals: Vec<f32> = perm_ids.iter().map(|&(_, v)| v).collect();
            let got_perm = sample_compact_draft_candidates(
                &p2_ids,
                &p2_vals,
                eff_vocab_big,
                Some(&pv_big),
                temp,
                top_k,
                top_n,
                u_draw,
            );
            check_invariant(
                SUITE,
                scenario,
                seed,
                40 + ci as u64,
                got_perm.as_ref().is_some_and(|(t2, q2)| {
                    *t2 == p_tok
                        && q2.len() == p_qd.len()
                        && q2
                            .iter()
                            .zip(&p_qd)
                            .all(|(a, b)| a.0 == b.0 && a.1.to_bits() == b.1.to_bits())
                }),
                "sample_compact_draft_candidates is bit-identical across arbitrary candidate permutations",
                || format!("ci={ci} permutation changed result"),
            )?;
        }
    }
    checks += 4;

    let eq_ids: Vec<u32> = vec![15, 3, 27, 9, 0, 21];
    let eq_vals: Vec<f32> = vec![4.25; 6];
    let (eq_tok0, eq_qd) = sample_compact_draft_candidates(
        &eq_ids,
        &eq_vals,
        pruned_small,
        None,
        0.75,
        4,
        16,
        0.0,
    )
    .ok_or_else(|| {
        SimFailure::new(SUITE, scenario, seed, 50, "all-equal logits returned Some", "None")
    })?;
    let (eq_tok1, _) = sample_compact_draft_candidates(
        &eq_ids,
        &eq_vals,
        pruned_small,
        None,
        0.75,
        4,
        16,
        1.5,
    )
    .ok_or_else(|| {
        SimFailure::new(SUITE, scenario, seed, 50, "all-equal logits clamped rng returned Some", "None")
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        50,
        eq_qd.len() == 4
            && eq_qd.iter().map(|&(id, _)| id).collect::<Vec<_>>() == vec![0, 3, 9, 15]
            && eq_qd.iter().all(|&(_, p)| (p - 0.25).abs() < 1e-6)
            && eq_tok0 == 0
            && eq_tok1 == 15,
        "all-equal compact logits break ties ascending by id with exact uniform 1/k probabilities and clamped CDF bounds",
        || format!("eq_tok0={eq_tok0} eq_tok1={eq_tok1} eq_qd={eq_qd:?}"),
    )?;

    let extreme_ids = [2u32, 9, 4];
    let extreme_vals = [-5000.0f32, 5000.0, -4999.0];
    let (ext_tok, ext_qd) = sample_compact_draft_candidates(
        &extreme_ids,
        &extreme_vals,
        pruned_small,
        None,
        1e-6,
        0,
        16,
        0.5,
    )
    .ok_or_else(|| {
        SimFailure::new(SUITE, scenario, seed, 51, "tiny temperature extreme spread returned Some", "None")
    })?;
    check_compact_sample_bounds(
        scenario,
        seed,
        51,
        ext_tok,
        &ext_qd,
        false,
        16,
        extreme_ids.len(),
        pruned_small,
    )?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        51,
        ext_tok == 9 && ext_qd[0].0 == 9 && (ext_qd[0].1 - 1.0).abs() < 1e-6,
        "tiny temperature with extreme logit spread stays finite and concentrates mass on max",
        || format!("ext_tok={ext_tok} ext_qd={ext_qd:?}"),
    )?;
    checks += 2;

    let mut lc_init_zero = LiveVerifyCostTracker::new(0.0);
    let lc_init_neg = LiveVerifyCostTracker::new(-12.0);
    let lc_init_nan = LiveVerifyCostTracker::new(f32::NAN);
    for (ti, lc_i) in [&lc_init_zero, &lc_init_neg, &lc_init_nan].iter().enumerate() {
        for m in 1..=DSV41_MAX_SPEC_M {
            let exp = 1.0 + 0.50 * ((m - 1) as f32);
            check_close_f64(
                SUITE,
                scenario,
                seed,
                60 + ti as u64,
                "LiveVerifyCostTracker::new clamps non-positive/NaN base to 1.0",
                lc_i.cost_ms(m) as f64,
                exp as f64,
                1e-5,
                1e-5,
            )?;
        }
    }
    lc_init_zero.observe_ms(3, 120.0);
    lc_init_zero.observe_ms(1, 40.0);
    check_invariant(
        SUITE,
        scenario,
        seed,
        63,
        (lc_init_zero.cost_ms(1) - 40.0).abs() < 1e-4
            && (lc_init_zero.cost_ms(2) - 60.0).abs() < 1e-4
            && (lc_init_zero.cost_ms(3) - 120.0).abs() < 1e-4
            && (lc_init_zero.cost_ms(4) - 100.0).abs() < 1e-4
            && lc_init_zero.samples[1] == 1
            && lc_init_zero.samples[2] == 0
            && lc_init_zero.samples[3] == 1,
        "first m=1 observation rescales unobserved M>=2 without clobbering already-observed M",
        || format!("ema={:?} samples={:?}", lc_init_zero.ema_ms, lc_init_zero.samples),
    )?;
    checks += 2;

    let t1_base = 30.0 + rng.next_f32() * 15.0;
    let mut lc = LiveVerifyCostTracker::new(t1_base);
    let mut oracle_ema = [0.0f64; DSV41_MAX_SPEC_M + 1];
    let mut oracle_samples = [0u32; DSV41_MAX_SPEC_M + 1];
    for m in 1..=DSV41_MAX_SPEC_M {
        oracle_ema[m] = (t1_base.max(1.0) as f64) * (1.0 + 0.50 * ((m - 1) as f64));
    }
    for step in 0..48u64 {
        let (m, val) = match step % 12 {
            0 => (0usize, 50.0f32),
            1 => (DSV41_MAX_SPEC_M + 1, 50.0f32),
            2 => (2, f32::NAN),
            3 => (3, f32::INFINITY),
            4 => (4, f32::NEG_INFINITY),
            5 => (2, 0.05),
            6 => (2, -10.0),
            _ => {
                let m = rng.range_usize(1, DSV41_MAX_SPEC_M);
                let v = if m == 1 {
                    32.0 + rng.next_f32() * 12.0
                } else {
                    20.0 + rng.next_f32() * 220.0
                };
                (m, v)
            }
        };
        lc.observe_ms(m, val);
        if m >= 1 && m <= DSV41_MAX_SPEC_M && val.is_finite() && val > 0.1 {
            let n = oracle_samples[m];
            if n == 0 {
                oracle_ema[m] = val as f64;
                if m == 1 {
                    for k in 2..=DSV41_MAX_SPEC_M {
                        if oracle_samples[k] == 0 {
                            oracle_ema[k] = (val as f64) * (1.0 + 0.50 * ((k - 1) as f64));
                        }
                    }
                }
            } else {
                let alpha = if n < 4 { 0.35 } else { 0.15 };
                oracle_ema[m] = (1.0 - alpha) * oracle_ema[m] + alpha * (val as f64);
            }
            oracle_samples[m] = n.saturating_add(1);
        }
        for k in 1..=DSV41_MAX_SPEC_M {
            check_invariant(
                SUITE,
                scenario,
                seed,
                70 + step,
                lc.samples[k] == oracle_samples[k] && lc.cost_ms(k).is_finite(),
                "LiveVerifyCostTracker samples match oracle and cost_ms stays finite",
                || format!("step={step} k={k} samples={}/{}", lc.samples[k], oracle_samples[k]),
            )?;
            check_close_f64(
                SUITE,
                scenario,
                seed,
                70 + step,
                "LiveVerifyCostTracker unclamped EMA vs f64 oracle",
                lc.cost_ms(k) as f64,
                oracle_ema[k].max(1.0),
                1e-3,
                1e-4,
            )?;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        125,
        lc.cost_ms(0).to_bits() == lc.cost_ms(1).to_bits()
            && lc.cost_ms(DSV41_MAX_SPEC_M + 9).to_bits()
                == lc.cost_ms(DSV41_MAX_SPEC_M).to_bits(),
        "LiveVerifyCostTracker::cost_ms clamps out-of-range m to [1..=DSV41_MAX_SPEC_M]",
        || format!("c0={} c1={}", lc.cost_ms(0), lc.cost_ms(1)),
    )?;
    checks += 2;

    let mut unclamped_steep = LiveVerifyCostTracker::new(40.0);
    unclamped_steep.observe_ms(1, 40.0);
    unclamped_steep.observe_ms(2, 84.0);
    unclamped_steep.observe_ms(3, 136.0);
    unclamped_steep.observe_ms(4, 192.0);
    unclamped_steep.observe_ms(5, 250.0);
    unclamped_steep.observe_ms(6, 310.0);
    let mut old_clamped_cm = VerifyCostModel::tiberius_regime_b();
    old_clamped_cm.observe_ms(1, 40.0);
    for _ in 0..24 {
        old_clamped_cm.observe_ms(2, 84.0);
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        130,
        (unclamped_steep.cost_ms(2) - 84.0).abs() < 1e-4
            && unclamped_steep.cost_ms(2) > 2.0 * unclamped_steep.cost_ms(1)
            && old_clamped_cm.cost_ms(2) <= 1.65 * old_clamped_cm.cost_ms(1) + 0.05,
        "LiveVerifyCostTracker tracks unclamped >2x M=2 cost without 1.65x ceiling distortion",
        || {
            format!(
                "live_t1={} live_t2={} old_t1={} old_t2={}",
                unclamped_steep.cost_ms(1),
                unclamped_steep.cost_ms(2),
                old_clamped_cm.cost_ms(1),
                old_clamped_cm.cost_ms(2)
            )
        },
    )?;

    let mut unclamped_flat = LiveVerifyCostTracker::new(40.0);
    unclamped_flat.observe_ms(1, 40.0);
    unclamped_flat.observe_ms(2, 42.0);
    check_invariant(
        SUITE,
        scenario,
        seed,
        131,
        (unclamped_flat.cost_ms(2) - 42.0).abs() < 1e-4
            && unclamped_flat.cost_ms(2) < 1.15 * unclamped_flat.cost_ms(1),
        "LiveVerifyCostTracker tracks sub-1.15x M=2 cost without floor distortion",
        || format!("flat_t1={} flat_t2={}", unclamped_flat.cost_ms(1), unclamped_flat.cost_ms(2)),
    )?;

    let sched_roi = DsparkConfidenceScheduler::regime_b();
    let (k_neg_perfect, sp_neg_perfect) =
        sched_roi.select_live_post_draft_k(&[1.0], &unclamped_steep);
    let (k_neg_hi, sp_neg_hi) =
        sched_roi.select_live_post_draft_k(&[0.98, 0.90, 0.85, 0.80, 0.75], &unclamped_steep);
    let (k_old_forced, _) = sched_roi.select_post_draft_k(&[0.98, 0.0, 0.0, 0.0, 0.0]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        132,
        k_neg_perfect == 0
            && (sp_neg_perfect - 1.0).abs() < 1e-6
            && k_neg_hi == 0
            && (sp_neg_hi - 1.0).abs() < 1e-6
            && !sched_roi.can_reach_live_roi_from_step0(1.0, 5, &unclamped_steep)
            && k_old_forced >= 1,
        "select_live_post_draft_k strictly skips net-negative k=1 when M=2 is slower per token than M=1",
        || {
            format!(
                "k_neg_perfect=({k_neg_perfect},{sp_neg_perfect}) k_neg_hi=({k_neg_hi},{sp_neg_hi}) k_old={k_old_forced}"
            )
        },
    )?;

    let mut skip_k1_pick_k3 = LiveVerifyCostTracker::new(40.0);
    skip_k1_pick_k3.observe_ms(1, 40.0);
    skip_k1_pick_k3.observe_ms(2, 82.0);
    skip_k1_pick_k3.observe_ms(3, 98.0);
    skip_k1_pick_k3.observe_ms(4, 110.0);
    skip_k1_pick_k3.observe_ms(5, 130.0);
    let (k_skip1, sp_skip1) =
        sched_roi.select_live_post_draft_k(&[0.95, 0.93, 0.91, 0.10], &skip_k1_pick_k3);
    let (k_only1, _) = sched_roi.select_live_post_draft_k(&[0.95], &skip_k1_pick_k3);
    check_invariant(
        SUITE,
        scenario,
        seed,
        133,
        k_only1 == 0
            && !sched_roi.can_reach_live_roi_from_step0(0.95, 1, &skip_k1_pick_k3)
            && sched_roi.can_reach_live_roi_from_step0(0.95, 4, &skip_k1_pick_k3)
            && k_skip1 >= 2
            && sp_skip1 >= 1.02,
        "select_live_post_draft_k skips net-negative k=1 while selecting positive-ROI k>=2",
        || format!("k_only1={k_only1} k_skip1={k_skip1} sp_skip1={sp_skip1}"),
    )?;
    checks += 4;

    let live_curves = [
        unclamped_steep.clone(),
        unclamped_flat.clone(),
        skip_k1_pick_k3.clone(),
        LiveVerifyCostTracker::new(34.0),
        lc.clone(),
    ];
    let extreme_live_confs: [&[f32]; 7] = [
        &[],
        &[0.0, 0.0, 0.0, 0.0, 0.0],
        &[f32::NAN, 0.99, 0.99, 0.99, 0.99],
        &[0.95, f32::NAN, 0.95, 0.95],
        &[f32::INFINITY, f32::NEG_INFINITY, 0.9, 0.9],
        &[-2.0, 5.0, 0.8, 0.7],
        &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    ];
    let extreme_live_drafts: [f32; 5] = [0.0, -5.0, 8.5, f32::NAN, f32::INFINITY];
    for (ci, curve) in live_curves.iter().enumerate() {
        for &d_ms in &extreme_live_drafts {
            let s = DsparkConfidenceScheduler {
                cost_model: VerifyCostModel::tiberius_regime_b(),
                draft_ms: d_ms,
                min_speedup: 1.02,
                p_min_early_stop: 0.30,
                conf_calib: 1.0,
            };
            for (ei, &confs) in extreme_live_confs.iter().enumerate() {
                let (kl, spl) = s.select_live_post_draft_k(confs, curve);
                let lim = confs.len().min(DSPARK_BLOCK_SIZE);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    140 + (ci * 16 + ei) as u64,
                    kl <= lim && spl.is_finite() && spl >= 1.0 && (kl == 0 || spl >= 1.02 - 1e-6),
                    "select_live_post_draft_k stays finite, in-bounds, and >= 1.02 when k > 0 under extreme inputs",
                    || format!("ci={ci} d_ms={d_ms} ei={ei} kl={kl}/{lim} spl={spl}"),
                )?;
                if !confs.is_empty() {
                    let can0 = s.can_reach_live_roi_from_step0(confs[0], lim, curve);
                    if confs[0].is_nan() {
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            140 + (ci * 16 + ei) as u64,
                            !can0 && kl == 0,
                            "NaN conf0 always prunes step 0 and emits k=0",
                            || format!("can0={can0} kl={kl}"),
                        )?;
                    } else if !can0 {
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            140 + (ci * 16 + ei) as u64,
                            kl == 0 || spl < 1.02 + 1e-5,
                            "can_reach_live_roi_from_step0 == false precludes positive-ROI k",
                            || format!("ci={ci} ei={ei} kl={kl} spl={spl}"),
                        )?;
                    }
                }
            }
        }
    }
    checks += 2;

    for case_idx in 0..32u64 {
        let curve = &live_curves[rng.next_usize(live_curves.len())];
        let n_confs = rng.range_usize(1, 7);
        let confs: Vec<f32> = (0..n_confs).map(|_| rng.next_f32()).collect();
        let conf_calib = 0.60 + rng.next_f32() * 0.55;
        let draft_ms = [0.0f32, 3.5, 8.5, 18.0, 80.0][rng.next_usize(5)];
        let s = DsparkConfidenceScheduler {
            cost_model: VerifyCostModel::tiberius_regime_b(),
            draft_ms,
            min_speedup: 1.02,
            p_min_early_stop: 0.30,
            conf_calib,
        };
        let (kl, spl) = s.select_live_post_draft_k(&confs, curve);
        let (rk, rsp, margin) = oracle_select_live_post_draft_k_f64(&s, &confs, curve);
        let lim = n_confs.min(DSPARK_BLOCK_SIZE);
        check_invariant(
            SUITE,
            scenario,
            seed,
            240 + case_idx,
            kl <= lim && spl.is_finite() && spl >= 1.0 && (kl == 0 || spl >= 1.02 - 1e-6),
            "select_live_post_draft_k randomized contract",
            || format!("kl={kl}/{lim} spl={spl}"),
        )?;
        if margin > 1e-4 {
            check_invariant(
                SUITE,
                scenario,
                seed,
                240 + case_idx,
                kl == rk && ((spl as f64) - rsp).abs() <= 1e-4,
                "select_live_post_draft_k matches independent f64 oracle",
                || format!("got=({kl},{spl}) ref=({rk},{rsp}) margin={margin}"),
            )?;
        }

        let can0 = s.can_reach_live_roi_from_step0(confs[0], lim, curve);
        let can_zero = s.can_reach_live_roi_from_step0(confs[0], 0, curve);
        let can_big = s.can_reach_live_roi_from_step0(confs[0], DSPARK_BLOCK_SIZE + 5, curve);
        let can_cap = s.can_reach_live_roi_from_step0(confs[0], DSPARK_BLOCK_SIZE, curve);
        let can_hi = s.can_reach_live_roi_from_step0((confs[0] + 0.25).min(1.0), lim, curve);
        let c0_f64 = ((confs[0] as f64) * (conf_calib as f64)).clamp(0.0, 1.0);
        let t1_f64 = curve.cost_ms(1) as f64;
        let mut max_opt_sp = 0.0f64;
        for k in 1..=lim {
            let opt_sp = ((1.0 + c0_f64 * (k as f64)) / (curve.cost_ms(k + 1) as f64)) * t1_f64;
            max_opt_sp = max_opt_sp.max(opt_sp);
        }
        let mut optimistic_confs = vec![2.0f32; lim];
        optimistic_confs[0] = confs[0];
        let (k_opt_tail, _) = s.select_live_post_draft_k(&optimistic_confs, curve);

        check_invariant(
            SUITE,
            scenario,
            seed,
            280 + case_idx,
            !can_zero
                && can_big == can_cap
                && (!can0 || can_hi)
                && (can0 || kl == 0 || spl < 1.02 + 1e-5)
                && ((max_opt_sp - 1.02).abs() <= 1e-4 || (can0 == (k_opt_tail > 0))),
            "can_reach_live_roi_from_step0 satisfies zero-bound, cap, monotonicity, soundness, and tightness",
            || {
                format!(
                    "can0={can0} can_hi={can_hi} kl={kl} spl={spl} k_opt_tail={k_opt_tail} max_opt_sp={max_opt_sp}"
                )
            },
        )?;
    }
    checks += 2;

    let mut lc_r = LiveVerifyCostTracker::new(80.0);
    lc_r.observe_ms(1, 80.0);
    lc_r.observe_ms(2, 120.0);
    lc_r.observe_ms(3, 176.0);
    lc_r.observe_ms(5, 240.0);
    let snap_ema = lc_r.ema_ms;
    let snap_samples = lc_r.samples;
    for (bi, bad_prev) in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        0.1,
        -10.0,
    ]
    .into_iter()
    .enumerate()
    {
        lc_r.rescale_ratios_after_t1_update(bad_prev);
        check_invariant(
            SUITE,
            scenario,
            seed,
            320 + bi as u64,
            lc_r.samples == snap_samples
                && lc_r
                    .ema_ms
                    .iter()
                    .zip(&snap_ema)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            "rescale_ratios_after_t1_update is a bit-exact no-op on non-finite or <=0.1 prev_t1",
            || format!("bad_prev={bad_prev} ema={:?}", lc_r.ema_ms),
        )?;
    }

    let prev_t1_drop = lc_r.ema_ms[1];
    lc_r.ema_ms[1] = 20.0;
    lc_r.rescale_ratios_after_t1_update(prev_t1_drop);
    check_invariant(
        SUITE,
        scenario,
        seed,
        330,
        lc_r.samples == snap_samples
            && (lc_r.ema_ms[2] - 60.0).abs() < 1e-4
            && (lc_r.ema_ms[3] - 88.0).abs() < 1e-4
            && (lc_r.ema_ms[4] - 50.0).abs() < 1e-4
            && (lc_r.ema_ms[5] - 120.0).abs() < 1e-4
            && (lc_r.ema_ms[6] - 70.0).abs() < 1e-4,
        "rescale_ratios_after_t1_update clamps extreme downward ratio at 0.5 and refreshes unobserved M",
        || format!("ema={:?}", lc_r.ema_ms),
    )?;

    let prev_t1_jump = lc_r.ema_ms[1];
    lc_r.ema_ms[1] = 150.0;
    lc_r.rescale_ratios_after_t1_update(prev_t1_jump);
    check_invariant(
        SUITE,
        scenario,
        seed,
        331,
        lc_r.samples == snap_samples
            && (lc_r.ema_ms[2] - 150.0).abs() < 1e-4
            && (lc_r.ema_ms[3] - 176.0).abs() < 1e-4
            && (lc_r.ema_ms[4] - 375.0).abs() < 1e-4
            && (lc_r.ema_ms[5] - 240.0).abs() < 1e-4,
        "rescale_ratios_after_t1_update clamps extreme upward ratio at 2.0 and enforces >= new_t1 floor",
        || format!("ema={:?}", lc_r.ema_ms),
    )?;

    for rcase in 0..16u64 {
        let init_t1 = 25.0 + rng.next_f32() * 90.0;
        let mut lc_rand = LiveVerifyCostTracker::new(init_t1);
        lc_rand.observe_ms(1, init_t1);
        for k in 2..=DSV41_MAX_SPEC_M {
            if rng.chance(2, 3) {
                lc_rand.observe_ms(k, init_t1 * (0.9 + rng.next_f32() * 3.0));
            }
        }
        let before_ema = lc_rand.ema_ms;
        let before_samples = lc_rand.samples;
        let prev_t1 = before_ema[1];
        let new_t1 = 10.0 + rng.next_f32() * 140.0;
        lc_rand.ema_ms[1] = new_t1;
        lc_rand.rescale_ratios_after_t1_update(prev_t1);
        let scale_f64 = ((new_t1 as f64) / (prev_t1 as f64)).clamp(0.5, 2.0);
        check_invariant(
            SUITE,
            scenario,
            seed,
            340 + rcase,
            lc_rand.samples == before_samples,
            "rescale_ratios_after_t1_update never mutates sample counts",
            || format!("got={:?} exp={:?}", lc_rand.samples, before_samples),
        )?;
        for k in 2..=DSV41_MAX_SPEC_M {
            let exp_k = if before_samples[k] > 0 {
                ((before_ema[k] as f64) * scale_f64).max(new_t1 as f64)
            } else {
                (new_t1 as f64) * (1.0 + 0.50 * ((k - 1) as f64))
            };
            check_close_f64(
                SUITE,
                scenario,
                seed,
                340 + rcase,
                "rescale_ratios_after_t1_update vs independent f64 oracle",
                lc_rand.ema_ms[k] as f64,
                exp_k,
                1e-3,
                1e-4,
            )?;
        }
    }
    checks += 3;

    Ok(checks)
}
