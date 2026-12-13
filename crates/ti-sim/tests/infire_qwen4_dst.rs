#![forbid(unsafe_code)]

use std::cell::RefCell;
use std::rc::Rc;

use ti_cuda::{CopySlotPhase, CopySlotState, LruCacheCore};
use ti_qwen4::moe::{can_use_warp_topk_router, route_softmax_topk_warp_f32};
use ti_qwen4::runtime::async_step::{
    PureVramAsyncPipeline, PureVramAsyncState, ASYNC_STEP_OUT_OFFSETS_BYTES, ASYNC_STEP_RING_SLOTS,
};
use ti_qwen4::runtime::cuda_graphs::{
    DecodeGraphKey, DEFAULT_DECODE_GRAPH_CAP, PHASE_FULL_RESIDENT_CONTINUE_R0,
    PHASE_FULL_RESIDENT_CONTINUE_R1, PHASE_FULL_RESIDENT_SEED_ARGMAX_R0, PHASE_FULL_RESIDENT_STEP,
};
use ti_qwen4::runtime::plan::{
    assign_qsa_row_splits, moe_grouped_chunk_grid_bound, plan_qsa_split_profile,
    qsa_effective_cells, qsa_single_row_splits, QsaSplitProfile, MOE_GROUPED_TILE_M,
};
use ti_qwen4::runtime::{DECODE_BATCH_MAX, QSA_DECODE_MAX_SPLITS, QSA_TOPK_MAX_CELLS};
use ti_sim::harness::{SimConfig, SimRng, ZipfSampler};

fn oracle_softmax_topk_f64(
    logits: &[f32],
    m: usize,
    n_expert: usize,
    k_top: usize,
) -> (Vec<i32>, Vec<f64>) {
    let mut out_ids = vec![0i32; m * k_top];
    let mut out_wts = vec![0.0f64; m * k_top];
    for t in 0..m {
        let row = &logits[t * n_expert..(t + 1) * n_expert];
        let mut gmax = f64::NEG_INFINITY;
        for &v in row {
            let vf = v as f64;
            if vf > gmax {
                gmax = vf;
            }
        }
        let mut exps = Vec::with_capacity(n_expert);
        let mut sum = 0.0f64;
        for &v in row {
            let e = (v as f64 - gmax).exp();
            exps.push(e);
            sum += e;
        }
        let inv_s = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        let mut pairs: Vec<(usize, f64)> = exps
            .into_iter()
            .enumerate()
            .map(|(idx, e)| (idx, e * inv_s))
            .collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let wsum: f64 = pairs[..k_top].iter().map(|&(_, w)| w).sum();
        let inv_w = if wsum > 0.0 { 1.0 / wsum } else { 1.0 };
        for k in 0..k_top {
            out_ids[t * k_top + k] = pairs[k].0 as i32;
            out_wts[t * k_top + k] = pairs[k].1 * inv_w;
        }
    }
    (out_ids, out_wts)
}

fn run_diff_warp_topk_router(cfg: &SimConfig) -> Result<(), String> {
    for m in 0..=10usize {
        for &e in &[0usize, 1, 31, 32, 64, 128, 256, 300, 512, 513] {
            for &k in &[0usize, 1, 4, 8, 10, 32, 33] {
                let got = can_use_warp_topk_router(m, e, k);
                let exp = (1..=8).contains(&m) && (1..=512).contains(&e) && (1..=32).contains(&k) && k <= e;
                if got != exp {
                    return Err(format!(
                        "can_use_warp_topk_router mismatch m={m} e={e} k={k}: got={got} exp={exp}"
                    ));
                }
            }
        }
    }

    let shapes = [
        (1usize, 32usize, 1usize),
        (2, 45, 4),
        (4, 64, 8),
        (6, 128, 8),
        (8, 256, 8),
        (5, 300, 10),
        (8, 512, 10),
        (3, 512, 16),
    ];

    for (si, &seed) in cfg.seeds.iter().enumerate() {
        let mut rng = SimRng::new(seed ^ 0xA11C_E001);
        let (m, n_expert, k_top) = shapes[si % shapes.len()];
        let mut logits = vec![0.0f32; m * n_expert];
        let mode = si % 4;
        for t in 0..m {
            for e in 0..n_expert {
                logits[t * n_expert + e] = match mode {
                    0 => {
                        let q = rng.range_i32(-40, 40);
                        (q as f32) * 0.125
                    }
                    1 => 0.0f32,
                    2 => {
                        if e % 13 == 0 {
                            2.5f32
                        } else if e % 7 == 0 {
                            2.5f32
                        } else {
                            rng.signed_f32(3.0)
                        }
                    }
                    _ => rng.signed_f32(60.0),
                };
            }
        }

        let mut got_ids = vec![0i32; m * k_top];
        let mut got_wts = vec![0.0f32; m * k_top];
        route_softmax_topk_warp_f32(&logits, m, n_expert, k_top, &mut got_ids, &mut got_wts)?;

        let mut got_ids_2 = vec![0i32; m * k_top];
        let mut got_wts_2 = vec![0.0f32; m * k_top];
        route_softmax_topk_warp_f32(&logits, m, n_expert, k_top, &mut got_ids_2, &mut got_wts_2)?;
        if got_ids != got_ids_2 {
            return Err(format!("warp router non-deterministic ids seed={seed}"));
        }
        for i in 0..got_wts.len() {
            if got_wts[i].to_bits() != got_wts_2[i].to_bits() {
                return Err(format!("warp router non-deterministic wts seed={seed} i={i}"));
            }
        }

        let (ref_ids, ref_wts) = oracle_softmax_topk_f64(&logits, m, n_expert, k_top);
        for t in 0..m {
            let mut sum_w = 0.0f64;
            let mut seen = vec![false; n_expert];
            for k in 0..k_top {
                let id = got_ids[t * k_top + k];
                let wt = got_wts[t * k_top + k];
                if id < 0 || (id as usize) >= n_expert {
                    return Err(format!("out-of-range expert id {id} seed={seed} t={t} k={k}"));
                }
                if seen[id as usize] {
                    return Err(format!("duplicate expert id {id} seed={seed} t={t} k={k}"));
                }
                seen[id as usize] = true;
                if !wt.is_finite() || wt < 0.0 || wt > 1.0001 {
                    return Err(format!("invalid weight {wt} seed={seed} t={t} k={k}"));
                }
                if k > 0 && got_wts[t * k_top + k - 1] + 1e-7 < wt {
                    return Err(format!("non-monotonic weights seed={seed} t={t} k={k}"));
                }
                sum_w += wt as f64;
                if mode == 1 || mode == 2 {
                    if id != ref_ids[t * k_top + k] {
                        return Err(format!(
                            "tie-break id mismatch mode={mode} seed={seed} t={t} k={k}: got={id} ref={}",
                            ref_ids[t * k_top + k]
                        ));
                    }
                } else if id == ref_ids[t * k_top + k] {
                    let err = (wt as f64 - ref_wts[t * k_top + k]).abs();
                    if err > 2e-5 {
                        return Err(format!(
                            "weight drift seed={seed} t={t} k={k}: got={wt} ref={} err={err}",
                            ref_wts[t * k_top + k]
                        ));
                    }
                } else {
                    let got_l = logits[t * n_expert + id as usize] as f64;
                    let ref_l = logits[t * n_expert + ref_ids[t * k_top + k] as usize] as f64;
                    if (got_l - ref_l).abs() > 1e-5 {
                        return Err(format!(
                            "id mismatch with non-tied logits seed={seed} t={t} k={k}: got={id}({got_l}) ref={}({ref_l})",
                            ref_ids[t * k_top + k]
                        ));
                    }
                }
            }
            if (sum_w - 1.0).abs() > 2e-5 {
                return Err(format!(
                    "weights do not sum to 1 seed={seed} t={t}: sum={sum_w}"
                ));
            }
        }
    }
    Ok(())
}

#[derive(Default)]
struct SyncDropLedger {
    sync_count: u64,
    drop_count: u64,
    stream_busy: bool,
    unsynced_drop_violation: bool,
    dropped_ids: Vec<u64>,
}

struct TrackedGraphExec {
    id: u64,
    ledger: Rc<RefCell<SyncDropLedger>>,
}

impl Drop for TrackedGraphExec {
    fn drop(&mut self) {
        let mut lg = self.ledger.borrow_mut();
        lg.drop_count = lg.drop_count.saturating_add(1);
        lg.dropped_ids.push(self.id);
        if lg.stream_busy {
            lg.unsynced_drop_violation = true;
        }
    }
}

fn run_dst_decode_graphs_lru(cfg: &SimConfig) -> Result<(), String> {
    if DEFAULT_DECODE_GRAPH_CAP != 256 {
        return Err(format!(
            "DEFAULT_DECODE_GRAPH_CAP {} != 256",
            DEFAULT_DECODE_GRAPH_CAP
        ));
    }

    for &cap in &[1usize, 2, 4, 8, 32] {
        let ledger = Rc::new(RefCell::new(SyncDropLedger::default()));
        let mut cache: LruCacheCore<DecodeGraphKey, TrackedGraphExec> = LruCacheCore::new(cap);
        for i in 0..cap {
            let key = DecodeGraphKey {
                slot_id: 0,
                layer: i,
                phase: PHASE_FULL_RESIDENT_STEP,
                batch_m: 1,
            };
            ledger.borrow_mut().stream_busy = true;
            let dropped = cache.insert_with_sync(
                key,
                TrackedGraphExec {
                    id: i as u64,
                    ledger: Rc::clone(&ledger),
                },
                || -> Result<(), String> {
                    let mut lg = ledger.borrow_mut();
                    lg.sync_count += 1;
                    lg.stream_busy = false;
                    Ok(())
                },
            )?;
            if dropped {
                return Err(format!("unexpected drop before cap={cap} at i={i}"));
            }
        }
        if ledger.borrow().sync_count != 0 {
            return Err(format!("unexpected sync on non-evicting fill cap={cap}"));
        }
        if cap >= 2 {
            let hot_key = DecodeGraphKey {
                slot_id: 0,
                layer: 0,
                phase: PHASE_FULL_RESIDENT_STEP,
                batch_m: 1,
            };
            if cache.get(&hot_key).is_none() {
                return Err(format!("missing hot_key cap={cap}"));
            }
        }
        let fail_key = DecodeGraphKey {
            slot_id: 1,
            layer: 99,
            phase: PHASE_FULL_RESIDENT_STEP,
            batch_m: 1,
        };
        ledger.borrow_mut().stream_busy = false;
        let pre_len = cache.len();
        let err_res = cache.insert_with_sync(
            fail_key,
            TrackedGraphExec {
                id: 9999,
                ledger: Rc::clone(&ledger),
            },
            || -> Result<(), String> { Err("injected sync failure".to_string()) },
        );
        if err_res.is_ok() || cache.len() != pre_len {
            return Err(format!("sync failure did not preserve cache cap={cap}"));
        }

        ledger.borrow_mut().stream_busy = true;
        let evict_key = DecodeGraphKey {
            slot_id: 2,
            layer: 0,
            phase: PHASE_FULL_RESIDENT_STEP,
            batch_m: 1,
        };
        let dropped = cache.insert_with_sync(
            evict_key,
            TrackedGraphExec {
                id: 5000,
                ledger: Rc::clone(&ledger),
            },
            || -> Result<(), String> {
                let mut lg = ledger.borrow_mut();
                lg.sync_count += 1;
                lg.stream_busy = false;
                Ok(())
            },
        )?;
        if !dropped || cache.len() != cap || ledger.borrow().unsynced_drop_violation {
            return Err(format!("sync-before-evict failed cap={cap}"));
        }
        if cap >= 2 {
            let expected_victim = 1u64;
            if ledger.borrow().dropped_ids.last().copied() != Some(expected_victim) {
                return Err(format!(
                    "LRU victim mismatch cap={cap}: got {:?} exp Some({expected_victim})",
                    ledger.borrow().dropped_ids.last()
                ));
            }
        }

        ledger.borrow_mut().stream_busy = true;
        cache.clear_with_sync(|| -> Result<(), String> {
            let mut lg = ledger.borrow_mut();
            lg.sync_count += 1;
            lg.stream_busy = false;
            Ok(())
        })?;
        if !cache.is_empty() || ledger.borrow().unsynced_drop_violation {
            return Err(format!("sync-before-clear failed cap={cap}"));
        }
    }

    for &seed in &cfg.seeds {
        let mut rng = SimRng::new(seed ^ 0xD00D_F00D);
        let cap = rng.range_usize(1, 32);
        let ledger = Rc::new(RefCell::new(SyncDropLedger::default()));
        let mut cache: LruCacheCore<DecodeGraphKey, TrackedGraphExec> = LruCacheCore::new(cap);
        let mut next_id = 1u64;
        for _ in 0..cfg.ticks {
            let key = DecodeGraphKey {
                slot_id: rng.next_usize(4),
                layer: rng.next_usize(16),
                phase: match rng.next_usize(4) {
                    0 => PHASE_FULL_RESIDENT_STEP,
                    1 => PHASE_FULL_RESIDENT_SEED_ARGMAX_R0,
                    2 => PHASE_FULL_RESIDENT_CONTINUE_R0,
                    _ => PHASE_FULL_RESIDENT_CONTINUE_R1,
                },
                batch_m: rng.range_usize(1, 8),
            };
            ledger.borrow_mut().stream_busy = true;
            let op = rng.next_usize(10);
            if op < 5 {
                let _ = cache.get(&key);
            } else if op < 9 {
                let id = next_id;
                next_id += 1;
                let _ = cache.insert_with_sync(
                    key,
                    TrackedGraphExec {
                        id,
                        ledger: Rc::clone(&ledger),
                    },
                    || -> Result<(), String> {
                        let mut lg = ledger.borrow_mut();
                        lg.sync_count += 1;
                        lg.stream_busy = false;
                        Ok(())
                    },
                )?;
            } else {
                let _ = cache.clear_with_sync(|| -> Result<(), String> {
                    let mut lg = ledger.borrow_mut();
                    lg.sync_count += 1;
                    lg.stream_busy = false;
                    Ok(())
                })?;
            }
            if cache.len() > cap {
                return Err(format!("cache len {} > cap {cap} seed={seed}", cache.len()));
            }
            if ledger.borrow().unsynced_drop_violation {
                return Err(format!("unsynced drop violation detected seed={seed}"));
            }
        }
        ledger.borrow_mut().stream_busy = true;
        cache.clear_with_sync(|| -> Result<(), String> {
            let mut lg = ledger.borrow_mut();
            lg.sync_count += 1;
            lg.stream_busy = false;
            Ok(())
        })?;
        if ledger.borrow().unsynced_drop_violation {
            return Err(format!("unsynced drop on final clear seed={seed}"));
        }
    }
    Ok(())
}

fn run_bmc_and_dst_qsa_split_profile(cfg: &SimConfig) -> Result<(), String> {
    if qsa_effective_cells(0) != 1
        || qsa_effective_cells(QSA_TOPK_MAX_CELLS - 1) != QSA_TOPK_MAX_CELLS
        || qsa_effective_cells(100_000) != QSA_TOPK_MAX_CELLS
    {
        return Err("qsa_effective_cells boundary mismatch".to_string());
    }
    if qsa_single_row_splits(32, QSA_DECODE_MAX_SPLITS) != 1
        || qsa_single_row_splits(64, QSA_DECODE_MAX_SPLITS) != 4
        || qsa_single_row_splits(256, QSA_DECODE_MAX_SPLITS) != 16
        || qsa_single_row_splits(1024, QSA_DECODE_MAX_SPLITS) != QSA_DECODE_MAX_SPLITS
    {
        return Err("qsa_single_row_splits threshold mismatch".to_string());
    }

    let dom_cases = [
        vec![2051usize, 32, 32, 32],
        vec![16usize, 2051, 32, 48, 24, 12, 40, 18],
        vec![32usize, 64, 2051, 2051, 48, 16],
        vec![40usize, 32, 16, 1500, 12, 20, 28, 1600],
    ];
    for cells in &dom_cases {
        let m = cells.len();
        let uniform = QSA_DECODE_MAX_SPLITS / m;
        let (prof, splits, offs, total) = assign_qsa_row_splits(cells, QSA_DECODE_MAX_SPLITS);
        let QsaSplitProfile::DominantPrefix {
            dominant_rows,
            dom_splits,
            rest_splits,
        } = prof
        else {
            return Err(format!("expected DominantPrefix for {cells:?}, got {prof:?}"));
        };
        if dom_splits <= uniform || rest_splits == 0 || dominant_rows == 0 || dominant_rows >= m {
            return Err(format!("invalid DominantPrefix params {prof:?} for {cells:?}"));
        }
        if total > QSA_DECODE_MAX_SPLITS {
            return Err(format!(
                "total splits {total} > max {QSA_DECODE_MAX_SPLITS} for {cells:?}"
            ));
        }
        let mut cursor = 0usize;
        let mut dom_seen = 0usize;
        for t in 0..m {
            if offs[t] != cursor {
                return Err(format!("non-contiguous offset t={t}: {} != {cursor}", offs[t]));
            }
            if splits[t] == dom_splits {
                dom_seen += 1;
            } else if splits[t] != rest_splits {
                return Err(format!("unexpected split {} at t={t}", splits[t]));
            }
            cursor += splits[t];
        }
        if dom_seen != dominant_rows || cursor != total {
            return Err(format!(
                "dominant count/total mismatch dom_seen={dom_seen}/{dominant_rows} cursor={cursor}/{total}"
            ));
        }
    }

    let bal = [2051usize; 8];
    if plan_qsa_split_profile(&bal, QSA_DECODE_MAX_SPLITS)
        != (QsaSplitProfile::Uniform { n_splits: 4 })
    {
        return Err("balanced batch should plan Uniform { n_splits: 4 }".to_string());
    }

    for &seed in &cfg.seeds {
        let mut rng = SimRng::new(seed ^ 0x51A7_C0DE);
        for _ in 0..cfg.ticks {
            let m = rng.range_usize(1, DECODE_BATCH_MAX);
            let max_splits = [8usize, 16, 24, 32][rng.next_usize(4)];
            let mut cells = [0usize; DECODE_BATCH_MAX];
            for c in &mut cells[..m] {
                *c = match rng.next_usize(4) {
                    0 => rng.range_usize(1, 64),
                    1 => rng.range_usize(65, 512),
                    2 => rng.range_usize(513, QSA_TOPK_MAX_CELLS),
                    _ => QSA_TOPK_MAX_CELLS,
                };
            }
            let (prof, splits, offs, total) = assign_qsa_row_splits(&cells[..m], max_splits);
            if total > max_splits {
                return Err(format!(
                    "QSA split budget exceeded seed={seed} m={m} total={total} > {max_splits}"
                ));
            }
            let mut cursor = 0usize;
            for t in 0..m {
                if splits[t] == 0 {
                    return Err(format!("row {t} received 0 splits seed={seed}"));
                }
                if offs[t] != cursor {
                    return Err(format!("offset discontinuity seed={seed} t={t}"));
                }
                cursor += splits[t];
            }
            if cursor != total {
                return Err(format!("split sum mismatch seed={seed}: {cursor} != {total}"));
            }
            if let QsaSplitProfile::DominantPrefix { dom_splits, .. } = prof {
                let max_c = cells[..m].iter().copied().max().unwrap_or(0);
                let uniform_sp = (max_splits / m).max(1);
                let dom_ceil = (max_c + dom_splits - 1) / dom_splits;
                let uni_ceil = (max_c + uniform_sp - 1) / uniform_sp;
                if dom_ceil > uni_ceil {
                    return Err(format!(
                        "DominantPrefix regressed max-row cells/split seed={seed}: {dom_ceil} > {uni_ceil}"
                    ));
                }
            }
        }
    }
    Ok(())
}

fn actual_grouped_chunks(counts: &[usize], tile_m: usize) -> usize {
    counts
        .iter()
        .map(|&c| if c == 0 { 0 } else { (c + tile_m - 1) / tile_m })
        .sum()
}

fn run_bmc_and_dst_moe_chunk_bound(cfg: &SimConfig) -> Result<(), String> {
    if moe_grouped_chunk_grid_bound(0, 128, 4) != 0
        || moe_grouped_chunk_grid_bound(64, 0, 4) != 0
        || moe_grouped_chunk_grid_bound(64, 128, 0) != 0
    {
        return Err("moe_grouped_chunk_grid_bound zero-arg guard failed".to_string());
    }

    for r in 1..=48usize {
        for e in 1..=32usize {
            for t in 1..=6usize {
                let bound = moe_grouped_chunk_grid_bound(r, e, t);
                let active = r.min(e);
                let mut worst = vec![0usize; e];
                for slot in worst.iter_mut().take(active) {
                    *slot = 1;
                }
                worst[0] += r - active;
                let realized = actual_grouped_chunks(&worst, t);
                if realized != bound {
                    return Err(format!(
                        "chunk bound not tight r={r} e={e} t={t}: bound={bound} realized={realized}"
                    ));
                }
            }
        }
    }

    for &seed in &cfg.seeds {
        let mut rng = SimRng::new(seed ^ 0x600D_B0AD);
        for _ in 0..cfg.ticks {
            let m = rng.range_usize(1, DECODE_BATCH_MAX);
            let k_top = [4usize, 8, 10, 16][rng.next_usize(4)];
            let r = m * k_top;
            let n_exp = [1usize, 4, 8, 16, 32, 64, 128, 256, 512][rng.next_usize(9)];
            let tile_m = [1usize, 2, MOE_GROUPED_TILE_M, 8][rng.next_usize(4)];
            let bound = moe_grouped_chunk_grid_bound(r, n_exp, tile_m);
            let mut counts = vec![0usize; n_exp];
            let mode = rng.next_usize(4);
            match mode {
                0 => {
                    for _ in 0..r {
                        counts[rng.next_usize(n_exp)] += 1;
                    }
                }
                1 => {
                    let zipf = ZipfSampler::new(n_exp, 1.2);
                    for _ in 0..r {
                        counts[zipf.sample(&mut rng)] += 1;
                    }
                }
                2 => {
                    counts[rng.next_usize(n_exp)] = r;
                }
                _ => {
                    for i in 0..r {
                        counts[i % n_exp] += 1;
                    }
                }
            }
            let chunks = actual_grouped_chunks(&counts, tile_m);
            if chunks > bound {
                return Err(format!(
                    "chunk bound violated seed={seed} r={r} e={n_exp} t={tile_m}: chunks={chunks} > bound={bound}"
                ));
            }
        }
    }
    Ok(())
}

fn synth_next_token(slot_id: usize, pos: usize, in_tok: i32) -> i32 {
    let x = ((slot_id as u64).wrapping_mul(1_000_003))
        ^ ((pos as u64).wrapping_mul(97_531))
        ^ ((in_tok as u64).wrapping_mul(31_337));
    ((x.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as i32) & 0x7fff
}

fn run_bmc_and_dst_async_continue(cfg: &SimConfig) -> Result<(), String> {
    if ASYNC_STEP_RING_SLOTS != 2
        || ASYNC_STEP_OUT_OFFSETS_BYTES[0] == ASYNC_STEP_OUT_OFFSETS_BYTES[1]
    {
        return Err("async step ring slot offsets must be distinct".to_string());
    }

    let mut pipe = PureVramAsyncPipeline::new();
    if pipe.state() != PureVramAsyncState::Idle {
        return Err("new pipeline must start Idle".to_string());
    }
    if pipe.plan_continue(0, 64).is_ok() {
        return Err("continue while Idle must fail".to_string());
    }
    if pipe.complete_finish().is_ok() {
        return Err("finish while Idle must fail".to_string());
    }
    if pipe.begin_seed(0, 7, 64, 64).is_ok() {
        return Err("begin_seed at pos == max_ctx must fail".to_string());
    }

    let s0 = pipe.begin_seed(1, 42, 10, 12)?;
    if s0.ring_slot != 0 || s0.pos != 10 || s0.input_tok != Some(42) {
        return Err("unexpected seed step fields".to_string());
    }
    if pipe.begin_seed(1, 43, 11, 12).is_ok() {
        return Err("second begin_seed while InFlight must fail".to_string());
    }
    if pipe.plan_continue(0, 12).is_ok() {
        return Err("continue with wrong slot_id must fail".to_string());
    }
    let (_, mut bad_next) = pipe.plan_continue(1, 12)?;
    bad_next.ring_slot = s0.ring_slot;
    if pipe.commit_continue(bad_next, 99).is_ok() {
        return Err("commit_continue with same ring_slot must fail".to_string());
    }
    let (prev, next) = pipe.step_continue_with_token(1, 12, 99)?;
    if prev.pos != 10 || next.pos != 11 || next.ring_slot != 1 || next.input_tok != Some(99) {
        return Err("unexpected step_continue_with_token transition".to_string());
    }
    if pipe.plan_continue(1, 12).is_ok() {
        return Err("continue past max_ctx must fail".to_string());
    }
    let fin = pipe.complete_finish()?;
    if fin.pos != 11 || pipe.is_in_flight() {
        return Err("complete_finish failed to transition to Idle".to_string());
    }

    let mut copy_slot = CopySlotState::new();
    if copy_slot.phase() != CopySlotPhase::Idle {
        return Err("CopySlotState must start Idle".to_string());
    }
    copy_slot.mark_submitted()?;
    if copy_slot.mark_submitted().is_ok() {
        return Err("CopySlotState allowed double submit without wait".to_string());
    }
    if !copy_slot.mark_completed() || copy_slot.is_in_flight() {
        return Err("CopySlotState failed to return to Idle".to_string());
    }

    for &seed in &cfg.seeds {
        let mut rng = SimRng::new(seed ^ 0xC047_140E);
        let max_ctx = rng.range_usize(16, 96);
        let start_pos = rng.range_usize(0, max_ctx / 2);
        let n_steps = rng.range_usize(1, max_ctx - start_pos);
        let slot_id = rng.next_usize(4);
        let first_tok = rng.range_i32(1, 32_000);

        let mut sync_history = Vec::with_capacity(n_steps);
        let mut sync_outputs = Vec::with_capacity(n_steps);
        let mut sync_cur = first_tok;
        for step in 0..n_steps {
            let pos = start_pos + step;
            let out_tok = synth_next_token(slot_id, pos, sync_cur);
            sync_history.push(sync_cur);
            sync_outputs.push(out_tok);
            sync_cur = out_tok;
        }

        let mut async_pipe = PureVramAsyncPipeline::new();
        let mut copy_state = CopySlotState::new();
        let mut ring_buf = [0i32; ASYNC_STEP_RING_SLOTS];
        let mut async_history = Vec::with_capacity(n_steps);
        let mut async_outputs = Vec::with_capacity(n_steps);
        let mut dev_tok: i32;
        let mut dev_pos: usize;

        copy_state.mark_submitted()?;
        let seed_step = async_pipe.begin_seed(slot_id, first_tok, start_pos, max_ctx)?;
        dev_tok = first_tok;
        dev_pos = start_pos;
        copy_state.mark_completed();
        ring_buf[seed_step.ring_slot] = synth_next_token(slot_id, dev_pos, dev_tok);

        let abort_at = if rng.chance(1, 4) && n_steps >= 4 {
            Some(rng.range_usize(1, n_steps - 2))
        } else {
            None
        };

        let mut cur_step = 1usize;
        while cur_step < n_steps {
            if abort_at == Some(cur_step) {
                let Some(in_f) = async_pipe.in_flight() else {
                    return Err(format!("missing in_flight before abort seed={seed}"));
                };
                let prev_out = ring_buf[in_f.ring_slot];
                if let Some(in_tok) = in_f.input_tok {
                    async_history.push(in_tok);
                }
                async_outputs.push(prev_out);
                let _ = async_pipe.abort_to_idle();
                if async_pipe.is_in_flight() {
                    return Err(format!("abort_to_idle left pipeline busy seed={seed}"));
                }
                copy_state.mark_submitted()?;
                let re_step =
                    async_pipe.begin_seed(slot_id, prev_out, start_pos + cur_step, max_ctx)?;
                dev_tok = prev_out;
                dev_pos = start_pos + cur_step;
                copy_state.mark_completed();
                ring_buf[re_step.ring_slot] = synth_next_token(slot_id, dev_pos, dev_tok);
                cur_step += 1;
                continue;
            }

            let (prev_plan, next_plan) = async_pipe.plan_continue(slot_id, max_ctx)?;
            if prev_plan.ring_slot == next_plan.ring_slot {
                return Err(format!("ring slot collision seed={seed} step={cur_step}"));
            }
            let chained_tok = ring_buf[prev_plan.ring_slot];
            dev_tok = chained_tok;
            dev_pos += 1;
            if dev_pos != next_plan.pos {
                return Err(format!(
                    "device pos drift seed={seed}: dev={dev_pos} plan={}",
                    next_plan.pos
                ));
            }
            ring_buf[next_plan.ring_slot] = synth_next_token(slot_id, dev_pos, dev_tok);
            let committed_prev = async_pipe.commit_continue(next_plan, chained_tok)?;
            if let Some(in_tok) = committed_prev.input_tok {
                async_history.push(in_tok);
            }
            async_outputs.push(chained_tok);
            cur_step += 1;
        }

        let last_step = async_pipe.complete_finish()?;
        let last_out = ring_buf[last_step.ring_slot];
        if let Some(in_tok) = last_step.input_tok {
            async_history.push(in_tok);
        }
        async_outputs.push(last_out);

        if async_outputs != sync_outputs {
            return Err(format!(
                "async Continue outputs diverged from sync seed={seed}: async={async_outputs:?} sync={sync_outputs:?}"
            ));
        }
        if async_history != sync_history {
            return Err(format!(
                "async Continue token_history diverged from sync seed={seed}"
            ));
        }
        if async_pipe.is_in_flight() {
            return Err(format!("pipeline not Idle after finish seed={seed}"));
        }
    }
    Ok(())
}

#[test]
fn diff_infire_qwen4_warp_topk_router() {
    let cfg = SimConfig::from_env();
    if let Err(err) = run_diff_warp_topk_router(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn dst_infire_qwen4_decode_graphs_lru_sync_before_evict() {
    let cfg = SimConfig::from_env();
    if let Err(err) = run_dst_decode_graphs_lru(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn bmc_infire_qwen4_qsa_split_profile_planner() {
    let cfg = SimConfig::from_env();
    if let Err(err) = run_bmc_and_dst_qsa_split_profile(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn bmc_infire_qwen4_moe_grouped_chunk_grid_bound() {
    let cfg = SimConfig::from_env();
    if let Err(err) = run_bmc_and_dst_moe_chunk_bound(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn bmc_infire_qwen4_pure_vram_async_continue_pipeline() {
    let cfg = SimConfig::from_env();
    if let Err(err) = run_bmc_and_dst_async_continue(&cfg) {
        panic!("{err}");
    }
}
