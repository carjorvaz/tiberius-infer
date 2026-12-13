#![forbid(unsafe_code)]

use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use ti_cuda::cublaslt::{
    matrix_alignment_bytes, ptr_alignment_bytes, CublasLtAlgoCache, CublasLtCacheEntry,
    CublasLtCachedAlgo, CublasLtGemmKey, CublasLtMatmulAlgo, CublasLtMatmulHeuristicResult,
    CUBLASLT_MATMUL_DESC_TRANSA, CUBLASLT_MATMUL_DESC_TRANSB,
    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
    CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, CUBLASLT_MATRIX_LAYOUT_ORDER,
    CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, CUBLASLT_MAX_ALIGNMENT_BYTES, CUBLASLT_ORDER_COL,
    CUBLASLT_ORDER_ROW, CUBLASLT_REDUCTION_SCHEME_NONE, CUBLAS_STATUS_NOT_SUPPORTED,
    DEFAULT_CUBLASLT_CACHE_CAPACITY,
};
use ti_cuda::{
    BgDropQueue, CopySlotPhase, CopySlotState, LruCacheCore, ScratchArenaBuilder,
    ScratchArenaLayout, ScratchRegion, DEFAULT_ARENA_ALIGNMENT, DEFAULT_GRAPH_CACHE_CAPACITY,
    DEFER_DROP_QUEUE_CAP, PHASE_MASK_ALL,
};
use ti_sim::harness::{check_invariant, SimConfig, SimFailure, SimRng};

const SUITE: &str = "infire_cuda_core_dst";

#[derive(Clone, Debug)]
struct RefLru {
    cap: usize,
    evictions: u64,
    order: VecDeque<(u8, u32)>,
}

impl RefLru {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            evictions: 0,
            order: VecDeque::new(),
        }
    }

    fn get(&mut self, key: u8) -> Option<u32> {
        let pos = self.order.iter().position(|&(k, _)| k == key)?;
        let item = self.order.remove(pos)?;
        let val = item.1;
        self.order.push_back(item);
        Some(val)
    }

    fn peek(&self, key: u8) -> Option<u32> {
        self.order.iter().find(|&&(k, _)| k == key).map(|&(_, v)| v)
    }

    fn insert(&mut self, key: u8, val: u32) -> Option<(u8, u32)> {
        if self.cap == 0 {
            return Some((key, val));
        }
        if let Some(pos) = self.order.iter().position(|&(k, _)| k == key) {
            let old = self.order.remove(pos)?;
            self.order.push_back((key, val));
            return Some((key, old.1));
        }
        let evicted = if self.order.len() >= self.cap {
            self.evictions += 1;
            self.order.pop_front()
        } else {
            None
        };
        self.order.push_back((key, val));
        evicted
    }

    fn remove(&mut self, key: u8) -> Option<(u8, u32)> {
        let pos = self.order.iter().position(|&(k, _)| k == key)?;
        self.order.remove(pos)
    }

    fn lru_key(&self) -> Option<u8> {
        self.order.front().map(|&(k, _)| k)
    }
}

fn verify_lru_matches(
    scenario: &'static str,
    tick: u64,
    prod: &LruCacheCore<u8, u32>,
    model: &RefLru,
) -> Result<(), SimFailure> {
    check_invariant(
        SUITE,
        scenario,
        0,
        tick,
        prod.capacity() == model.cap
            && prod.len() == model.order.len()
            && prod.is_empty() == model.order.is_empty()
            && prod.is_full() == (model.order.len() >= model.cap)
            && prod.is_enabled() == (model.cap > 0)
            && prod.evictions() == model.evictions
            && prod.lru_key().copied() == model.lru_key(),
        "LruCacheCore metadata matches reference LRU model",
        || {
            format!(
                "prod=(cap={},len={},ev={},lru={:?}) model=(cap={},len={},ev={},lru={:?})",
                prod.capacity(),
                prod.len(),
                prod.evictions(),
                prod.lru_key(),
                model.cap,
                model.order.len(),
                model.evictions,
                model.lru_key()
            )
        },
    )?;
    for k in 0u8..=4 {
        check_invariant(
            SUITE,
            scenario,
            0,
            tick,
            prod.peek(&k).copied() == model.peek(k) && prod.contains_key(&k) == model.peek(k).is_some(),
            "LruCacheCore peek/contains_key matches reference model",
            || format!("k={k} prod={:?} model={:?}", prod.peek(&k), model.peek(k)),
        )?;
    }
    Ok(())
}

fn run_bmc_lru_cache_core() -> Result<u64, SimFailure> {
    let scenario = "bmc_lru_cache_core_exhaustive";
    let mut checks = 0u64;
    let max_depth: usize = if cfg!(miri) { 3 } else { 4 };
    let ops_per_step = 9usize;

    for cap in [0usize, 1, 2, 3] {
        let mut total_seqs = 1usize;
        for _ in 0..max_depth {
            total_seqs *= ops_per_step;
        }
        for seq_id in 0..total_seqs {
            let mut prod: LruCacheCore<u8, u32> = LruCacheCore::new(cap);
            let mut model = RefLru::new(cap);
            let mut code = seq_id;
            for step in 0..max_depth {
                let op = code % ops_per_step;
                code /= ops_per_step;
                let key = (op % 3) as u8;
                let val = ((seq_id as u32) << 4) | (step as u32);
                match op / 3 {
                    0 => {
                        let p = prod.insert(key, val);
                        let m = model.insert(key, val);
                        check_invariant(
                            SUITE,
                            scenario,
                            seq_id as u64,
                            step as u64,
                            p == m,
                            "insert evicted pair matches reference LRU",
                            || format!("cap={cap} key={key} prod={p:?} model={m:?}"),
                        )?;
                    }
                    1 => {
                        let p = prod.get(&key).copied();
                        let m = model.get(key);
                        check_invariant(
                            SUITE,
                            scenario,
                            seq_id as u64,
                            step as u64,
                            p == m,
                            "get result matches reference LRU",
                            || format!("cap={cap} key={key} prod={p:?} model={m:?}"),
                        )?;
                    }
                    _ => {
                        let p = prod.remove(&key);
                        let m = model.remove(key);
                        check_invariant(
                            SUITE,
                            scenario,
                            seq_id as u64,
                            step as u64,
                            p == m,
                            "remove result matches reference LRU",
                            || format!("cap={cap} key={key} prod={p:?} model={m:?}"),
                        )?;
                    }
                }
                verify_lru_matches(scenario, checks, &prod, &model)?;
                checks += 1;
            }
        }
    }

    let mut near_max: LruCacheCore<u8, u32> = LruCacheCore::with_initial_tick(3, u64::MAX - 2);
    check_invariant(
        SUITE,
        scenario,
        0,
        checks,
        near_max.insert(10, 100).is_none()
            && near_max.insert(20, 200).is_none()
            && near_max.insert(30, 300).is_none(),
        "initial inserts across u64::MAX tick compaction succeed",
        || "unexpected eviction during fill".to_string(),
    )?;
    check_invariant(
        SUITE,
        scenario,
        0,
        checks + 1,
        near_max.get(&10) == Some(&100)
            && near_max.lru_key() == Some(&20)
            && near_max.insert(40, 400) == Some((20, 200))
            && near_max.lru_key() == Some(&30)
            && near_max.current_tick() <= 16,
        "tick compaction preserves exact LRU recency across u64::MAX rollover",
        || format!("tick={} lru={:?}", near_max.current_tick(), near_max.lru_key()),
    )?;
    checks += 2;

    Ok(checks)
}

#[derive(Debug, Default)]
struct SyncDropLog {
    sync_calls: u64,
    live_count: usize,
    drops_total: u64,
    unsynced_drop_detected: bool,
    sync_epoch_before_op: u64,
    dropped_ids: Vec<(u64, u64)>,
}

struct MockGraphExec {
    id: u64,
    log: Rc<RefCell<SyncDropLog>>,
    require_sync_on_drop: bool,
}

impl MockGraphExec {
    fn new(id: u64, log: Rc<RefCell<SyncDropLog>>, require_sync_on_drop: bool) -> Self {
        log.borrow_mut().live_count += 1;
        Self {
            id,
            log,
            require_sync_on_drop,
        }
    }
}

impl Drop for MockGraphExec {
    fn drop(&mut self) {
        let mut st = self.log.borrow_mut();
        st.live_count = st.live_count.saturating_sub(1);
        st.drops_total += 1;
        if self.require_sync_on_drop && st.sync_calls <= st.sync_epoch_before_op {
            st.unsynced_drop_detected = true;
        }
        let epoch = st.sync_calls;
        st.dropped_ids.push((self.id, epoch));
    }
}

fn run_dst_lru_sync_before_evict(cfg: &SimConfig) -> Result<u64, SimFailure> {
    let scenario = "dst_lru_sync_before_evict_ordering";
    let mut checks = 0u64;
    let max_seeds = if cfg!(miri) { 2 } else { cfg.seeds.len().max(16) };
    let steps_per_cap = if cfg!(miri) { 24usize } else { 128usize };

    for &seed in cfg.seeds.iter().take(max_seeds) {
        let mut rng = SimRng::new(seed ^ 0x4C52_5553_594E_4301);
        let caps: &[usize] = if cfg!(miri) {
            &[0, 1, 4]
        } else {
            &[0, 1, 2, 8, DEFAULT_GRAPH_CACHE_CAPACITY]
        };

        for &cap in caps {
            let log = Rc::new(RefCell::new(SyncDropLog::default()));
            let mut cache: LruCacheCore<u16, MockGraphExec> = LruCacheCore::new(cap);
            let mut next_id = 1u64;
            let key_space = if cap == 0 {
                4
            } else if cap == DEFAULT_GRAPH_CACHE_CAPACITY {
                DEFAULT_GRAPH_CACHE_CAPACITY + 32
            } else {
                cap * 2 + 2
            };

            for step in 0..steps_per_cap {
                let action = rng.next_usize(10);
                if action < 5 {
                    let key = rng.next_usize(key_space) as u16;
                    let would_drop = cache.would_drop_on_insert(&key);
                    let inject_sync_err = would_drop && rng.chance(1, 7);
                    let before_sync = log.borrow().sync_calls;
                    let before_len = cache.len();
                    let before_ev = cache.evictions();
                    let before_live = log.borrow().live_count;
                    log.borrow_mut().sync_epoch_before_op = before_sync;

                    let exec = MockGraphExec::new(next_id, Rc::clone(&log), !inject_sync_err);
                    next_id += 1;

                    let res = if step % 2 == 0 {
                        cache
                            .insert_with_sync(key, exec, || {
                                if inject_sync_err {
                                    Err("injected stream sync failure".to_string())
                                } else {
                                    log.borrow_mut().sync_calls += 1;
                                    Ok(())
                                }
                            })
                            .map(|_| ())
                    } else {
                        cache
                            .insert_with_sync_ref(key, exec, || {
                                if inject_sync_err {
                                    Err("injected stream sync failure".to_string())
                                } else {
                                    log.borrow_mut().sync_calls += 1;
                                    Ok(())
                                }
                            })
                            .map(|opt| {
                                if cap > 0 {
                                    assert!(opt.is_some());
                                } else {
                                    assert!(opt.is_none());
                                }
                            })
                    };

                    if inject_sync_err {
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            step as u64,
                            res.is_err()
                                && cache.len() == before_len
                                && cache.evictions() == before_ev
                                && log.borrow().live_count == before_live
                                && !log.borrow().unsynced_drop_detected,
                            "sync failure aborts insert without dropping cached entries",
                            || {
                                format!(
                                    "cap={cap} res={res:?} len={} before_len={before_len} live={} before_live={before_live}",
                                    cache.len(),
                                    log.borrow().live_count
                                )
                            },
                        )?;
                    } else {
                        let expected_sync = if would_drop {
                            before_sync + 1
                        } else {
                            before_sync
                        };
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            step as u64,
                            res.is_ok()
                                && log.borrow().sync_calls == expected_sync
                                && !log.borrow().unsynced_drop_detected
                                && cache.len() <= cap
                                && log.borrow().live_count == cache.len(),
                            "insert_with_sync synchronizes strictly before drop and skips sync when room exists",
                            || {
                                format!(
                                    "cap={cap} would_drop={would_drop} sync={} expected={expected_sync} unsynced={} live={} len={}",
                                    log.borrow().sync_calls,
                                    log.borrow().unsynced_drop_detected,
                                    log.borrow().live_count,
                                    cache.len()
                                )
                            },
                        )?;
                    }
                    checks += 1;
                } else if action < 7 {
                    let key = rng.next_usize(key_space) as u16;
                    let _ = cache.get(&key);
                } else if action < 9 {
                    let key = rng.next_usize(key_space) as u16;
                    let existed = cache.contains_key(&key);
                    let inject_err = existed && rng.chance(1, 6);
                    let before_sync = log.borrow().sync_calls;
                    let before_len = cache.len();
                    log.borrow_mut().sync_epoch_before_op = before_sync;
                    let res = cache.remove_with_sync(&key, || {
                        if inject_err {
                            Err("injected remove sync failure".to_string())
                        } else {
                            log.borrow_mut().sync_calls += 1;
                            Ok(())
                        }
                    });
                    if inject_err {
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            step as u64,
                            res.is_err()
                                && cache.len() == before_len
                                && !log.borrow().unsynced_drop_detected,
                            "remove_with_sync failure preserves entry without dropping",
                            || format!("res={res:?} len={} before={before_len}", cache.len()),
                        )?;
                    } else {
                        let expected_sync = if existed {
                            before_sync + 1
                        } else {
                            before_sync
                        };
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            step as u64,
                            res == Ok(existed)
                                && log.borrow().sync_calls == expected_sync
                                && !log.borrow().unsynced_drop_detected
                                && log.borrow().live_count == cache.len(),
                            "remove_with_sync synchronizes strictly before drop",
                            || {
                                format!(
                                    "existed={existed} res={res:?} sync={} expected={expected_sync}",
                                    log.borrow().sync_calls
                                )
                            },
                        )?;
                    }
                    checks += 1;
                } else {
                    let inject_err = rng.chance(1, 5);
                    let before_sync = log.borrow().sync_calls;
                    let before_len = cache.len();
                    log.borrow_mut().sync_epoch_before_op = before_sync;
                    let res = cache.clear_with_sync(|| {
                        if inject_err {
                            Err("injected clear sync failure".to_string())
                        } else {
                            log.borrow_mut().sync_calls += 1;
                            Ok(())
                        }
                    });
                    if inject_err {
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            step as u64,
                            res.is_err()
                                && cache.len() == before_len
                                && log.borrow().live_count == before_len
                                && !log.borrow().unsynced_drop_detected,
                            "clear_with_sync failure retains all cached graphs without drop",
                            || format!("res={res:?} len={} before={before_len}", cache.len()),
                        )?;
                    } else {
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            step as u64,
                            res == Ok(before_len)
                                && cache.is_empty()
                                && log.borrow().live_count == 0
                                && log.borrow().sync_calls == before_sync + 1
                                && !log.borrow().unsynced_drop_detected,
                            "clear_with_sync always synchronizes before dropping all entries",
                            || {
                                format!(
                                    "res={res:?} before_len={before_len} live={} sync={}",
                                    log.borrow().live_count,
                                    log.borrow().sync_calls
                                )
                            },
                        )?;
                    }
                    checks += 1;
                }
            }

            let before_final = log.borrow().sync_calls;
            log.borrow_mut().sync_epoch_before_op = before_final;
            let cleared = cache.clear_with_sync(|| {
                log.borrow_mut().sync_calls += 1;
                Ok::<(), String>(())
            });
            check_invariant(
                SUITE,
                scenario,
                seed,
                steps_per_cap as u64,
                cleared.is_ok()
                    && cache.is_empty()
                    && log.borrow().live_count == 0
                    && !log.borrow().unsynced_drop_detected,
                "final clear_with_sync leaves zero leaked graphs and zero unsynced drops",
                || {
                    format!(
                        "cleared={cleared:?} live={} unsynced={}",
                        log.borrow().live_count,
                        log.borrow().unsynced_drop_detected
                    )
                },
            )?;
            checks += 1;
        }
    }

    Ok(checks)
}

fn independent_verify_arena_layout(
    scenario: &'static str,
    seed: u64,
    tick: u64,
    layout: &ScratchArenaLayout,
    expected_specs: &[(&str, usize, u64, usize)],
) -> Result<(), SimFailure> {
    let arena_align = layout.alignment();
    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        arena_align.is_power_of_two()
            && (layout.total_bytes() % arena_align == 0)
            && layout.len() == expected_specs.len()
            && layout.verify().is_ok(),
        "ScratchArenaLayout alignment, count, and self-verify hold",
        || format!("align={arena_align} total={} len={}", layout.total_bytes(), layout.len()),
    )?;

    let mut intervals: Vec<(&str, usize, usize, u64)> = Vec::with_capacity(expected_specs.len());
    for &(name, bytes, mask, req_align) in expected_specs {
        let Some(r) = layout.region(name) else {
            return Err(SimFailure::new(
                SUITE,
                scenario,
                seed,
                tick,
                "missing expected region in ScratchArenaLayout",
                format!("region '{name}' missing"),
            ));
        };
        let eff_align = req_align.max(arena_align);
        let end = r.offset.checked_add(r.bytes);
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            r.bytes == bytes
                && r.phase_mask == mask
                && r.alignment == eff_align
                && (r.offset % eff_align == 0)
                && end.is_some_and(|e| e <= layout.total_bytes())
                && layout.offset(name) == Ok(r.offset)
                && layout.range(name) == Ok((r.offset, r.bytes)),
            "ScratchRegion matches exact spec, alignment, and bounds",
            || format!("region={r:?} spec=({name},{bytes},{mask:#x},{eff_align})"),
        )?;
        intervals.push((name, r.offset, r.offset + r.bytes, mask));
    }

    for i in 0..intervals.len() {
        let (ni, si, ei, mi) = intervals[i];
        for &(nj, sj, ej, mj) in &intervals[i + 1..] {
            if (mi & mj) != 0 {
                let disjoint = ei <= sj || ej <= si;
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    tick,
                    disjoint,
                    "live overlapping phases never alias in ScratchArenaLayout",
                    || format!("{ni} [{si}..{ei}) mask={mi:#x} overlaps {nj} [{sj}..{ej}) mask={mj:#x}"),
                )?;
            }
        }
    }

    Ok(())
}

fn run_bmc_scratch_arena_layout() -> Result<u64, SimFailure> {
    let scenario = "bmc_scratch_arena_layout_exhaustive";
    let mut checks = 0u64;

    let empty = ScratchArenaBuilder::new().build();
    check_invariant(
        SUITE,
        scenario,
        0,
        checks,
        empty.as_ref().is_ok_and(|l| {
            l.is_empty()
                && l.total_bytes() == 0
                && l.alignment() == DEFAULT_ARENA_ALIGNMENT
                && l.offset("missing").is_err()
        }),
        "empty ScratchArenaBuilder builds clean zero-byte layout",
        || format!("empty={empty:?}"),
    )?;
    checks += 1;

    for bad_align in [0usize, 3, 5, 100, 255, 300] {
        let res = ScratchArenaBuilder::with_alignment(bad_align)
            .shared("a", 64)
            .build();
        check_invariant(
            SUITE,
            scenario,
            0,
            checks,
            res.is_err(),
            "non-power-of-two arena alignment rejected",
            || format!("bad_align={bad_align} res={res:?}"),
        )?;
        checks += 1;
    }

    let reject_cases: [(&str, Result<ScratchArenaLayout, String>); 8] = [
        ("empty_name", ScratchArenaBuilder::new().shared("", 64).build()),
        (
            "duplicate_name",
            ScratchArenaBuilder::new()
                .shared("dup", 64)
                .phase("dup", 128, 1)
                .build(),
        ),
        (
            "zero_size_shared",
            ScratchArenaBuilder::new().shared("z", 0).build(),
        ),
        (
            "zero_size_phase",
            ScratchArenaBuilder::new().phase("z", 0, 1).build(),
        ),
        (
            "zero_phase_mask",
            ScratchArenaBuilder::new().phase("m", 64, 0).build(),
        ),
        (
            "bad_region_align",
            ScratchArenaBuilder::new().phase_aligned("a", 64, 1, 24).build(),
        ),
        (
            "size_align_overflow",
            ScratchArenaBuilder::new()
                .shared("big", usize::MAX - 16)
                .build(),
        ),
        (
            "cumulative_offset_overflow",
            ScratchArenaBuilder::new()
                .shared("a", usize::MAX - 512)
                .shared("b", 1024)
                .build(),
        ),
    ];
    for (label, res) in reject_cases {
        check_invariant(
            SUITE,
            scenario,
            0,
            checks,
            res.is_err(),
            "invalid ScratchArenaBuilder configuration rejected cleanly",
            || format!("case={label} unexpectedly succeeded: {res:?}"),
        )?;
        checks += 1;
    }

    let tight = ScratchArenaBuilder::new()
        .shared("hidden", 1000)
        .phase("attn_q", 2048, 0b001)
        .phase("attn_k", 1024, 0b001)
        .phase("mlp_g", 4096, 0b010)
        .phase("logits", 3072, 0b100)
        .build()
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, checks, "tight layout build", e))?;
    independent_verify_arena_layout(
        scenario,
        0,
        checks,
        &tight,
        &[
            ("hidden", 1000, PHASE_MASK_ALL, 256),
            ("attn_q", 2048, 0b001, 256),
            ("attn_k", 1024, 0b001, 256),
            ("mlp_g", 4096, 0b010, 256),
            ("logits", 3072, 0b100, 256),
        ],
    )?;
    check_invariant(
        SUITE,
        scenario,
        0,
        checks,
        tight.total_bytes() == 1024 + 4096
            && tight.offset("hidden") == Ok(0)
            && tight.offset("mlp_g") == Ok(1024)
            && tight.offset("logits") == Ok(1024)
            && tight.offset("attn_q") == Ok(1024)
            && tight.offset("attn_k") == Ok(3072)
            && tight.saved_bytes() == 2048 + 1024 + 3072,
        "disjoint phases alias tightly right after shared region",
        || format!("tight={tight:?}"),
    )?;
    checks += 1;

    let base_ok: u64 = 0x1_0000_0000;
    check_invariant(
        SUITE,
        scenario,
        0,
        checks,
        tight.device_ptr_from_base(base_ok, "mlp_g") == Ok(base_ok + 1024)
            && tight.device_range_from_base(base_ok, "attn_k") == Ok((base_ok + 3072, 1024))
            && tight.device_ptr_from_base(0, "hidden").is_err()
            && tight.device_ptr_from_base(base_ok, "nonexistent").is_err()
            && tight.device_ptr_from_base(u64::MAX - 512, "mlp_g").is_err()
            && tight.device_range_from_base(u64::MAX - 1024, "mlp_g").is_err(),
        "device_ptr_from_base / device_range_from_base enforce null, lookup, and u64 overflow bounds",
        || "base pointer check failed".to_string(),
    )?;
    checks += 1;

    let masks: [u64; 7] = [0b001, 0b010, 0b100, 0b011, 0b110, 0b101, PHASE_MASK_ALL];
    let sizes: [usize; 3] = [128, 512, 1024];
    let mask_limit = if cfg!(miri) { 4 } else { masks.len() };
    for &m0 in &masks[..mask_limit] {
        for &m1 in &masks[..mask_limit] {
            for &m2 in &masks[..mask_limit] {
                let layout = ScratchArenaBuilder::with_alignment(256)
                    .phase("r0", sizes[0], m0)
                    .phase("r1", sizes[1], m1)
                    .phase("r2", sizes[2], m2)
                    .build()
                    .map_err(|e| SimFailure::new(SUITE, scenario, 0, checks, "exhaustive masks", e))?;
                independent_verify_arena_layout(
                    scenario,
                    0,
                    checks,
                    &layout,
                    &[
                        ("r0", sizes[0], m0, 256),
                        ("r1", sizes[1], m1, 256),
                        ("r2", sizes[2], m2, 256),
                    ],
                )?;
                checks += 1;
            }
        }
    }

    let overlap_rejected = ScratchArenaLayout::from_regions_checked(
        256,
        1024,
        vec![
            ScratchRegion {
                name: "a".to_string(),
                offset: 0,
                bytes: 300,
                phase_mask: 0b011,
                alignment: 256,
            },
            ScratchRegion {
                name: "b".to_string(),
                offset: 256,
                bytes: 256,
                phase_mask: 0b010,
                alignment: 256,
            },
        ],
    );
    let misaligned_rejected = ScratchArenaLayout::from_regions_checked(
        256,
        1024,
        vec![ScratchRegion {
            name: "a".to_string(),
            offset: 128,
            bytes: 256,
            phase_mask: 0b001,
            alignment: 256,
        }],
    );
    let oob_rejected = ScratchArenaLayout::from_regions_checked(
        256,
        512,
        vec![ScratchRegion {
            name: "a".to_string(),
            offset: 256,
            bytes: 512,
            phase_mask: 0b001,
            alignment: 256,
        }],
    );
    check_invariant(
        SUITE,
        scenario,
        0,
        checks,
        overlap_rejected.is_err() && misaligned_rejected.is_err() && oob_rejected.is_err(),
        "from_regions_checked rejects live overlap, misalignment, and out-of-bounds regions",
        || {
            format!(
                "overlap={overlap_rejected:?} misalign={misaligned_rejected:?} oob={oob_rejected:?}"
            )
        },
    )?;
    checks += 1;

    Ok(checks)
}

fn run_dst_scratch_arena_packing(cfg: &SimConfig) -> Result<u64, SimFailure> {
    let scenario = "dst_scratch_arena_random_packing";
    let mut checks = 0u64;
    let max_seeds = if cfg!(miri) { 2 } else { cfg.seeds.len().max(16) };
    let iters = if cfg!(miri) { 4usize } else { 24usize };

    for &seed in cfg.seeds.iter().take(max_seeds) {
        let mut rng = SimRng::new(seed ^ 0xA8E4_A000_0001);
        for iter in 0..iters {
            let align_shift = rng.range_usize(4, 10);
            let arena_align = 1usize << align_shift;
            let n_regions = rng.range_usize(1, if cfg!(miri) { 8 } else { 24 });
            let mut b1 = ScratchArenaBuilder::with_alignment(arena_align);
            let mut b2 = ScratchArenaBuilder::with_alignment(arena_align);
            let mut names: Vec<String> = Vec::with_capacity(n_regions);
            let mut spec_meta: Vec<(usize, u64, usize)> = Vec::with_capacity(n_regions);

            for idx in 0..n_regions {
                let name = format!("buf_{idx:02}");
                let bytes = rng.range_usize(1, 32_768);
                let mask = if rng.chance(1, 5) {
                    PHASE_MASK_ALL
                } else {
                    let raw = (rng.next_u8() as u64) & 0xFF;
                    if raw == 0 { 1 } else { raw }
                };
                let reg_align = if rng.chance(1, 4) {
                    1usize << rng.range_usize(4, 12)
                } else {
                    arena_align
                };
                b1.add_phase_aligned(name.clone(), bytes, mask, reg_align);
                b2.add_phase_aligned(name.clone(), bytes, mask, reg_align);
                names.push(name);
                spec_meta.push((bytes, mask, reg_align));
            }

            let l1 = b1
                .build()
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, iter as u64, "build l1", e))?;
            let l2 = b2
                .build()
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, iter as u64, "build l2", e))?;
            check_invariant(
                SUITE,
                scenario,
                seed,
                iter as u64,
                l1 == l2
                    && l1.total_bytes() <= l1.unaliased_bytes()
                    && l1.saved_bytes() == l1.unaliased_bytes().saturating_sub(l1.total_bytes()),
                "ScratchArenaBuilder packing is deterministic and never exceeds unaliased size",
                || format!("total={} unaliased={}", l1.total_bytes(), l1.unaliased_bytes()),
            )?;

            let spec_refs: Vec<(&str, usize, u64, usize)> = names
                .iter()
                .zip(spec_meta.iter())
                .map(|(n, &(b, m, a))| (n.as_str(), b, m, a))
                .collect();
            independent_verify_arena_layout(scenario, seed, iter as u64, &l1, &spec_refs)?;
            checks += 1;
        }
    }

    Ok(checks)
}

fn run_dst_cublaslt_cache_and_abi(cfg: &SimConfig) -> Result<u64, SimFailure> {
    let scenario = "dst_cublaslt_algo_cache_and_abi";
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        0,
        checks,
        core::mem::size_of::<CublasLtMatmulAlgo>() == 64
            && core::mem::align_of::<CublasLtMatmulAlgo>() == 8
            && core::mem::size_of::<CublasLtMatmulHeuristicResult>() == 96
            && core::mem::align_of::<CublasLtMatmulHeuristicResult>() == 8
            && DEFAULT_CUBLASLT_CACHE_CAPACITY == 256
            && CUBLASLT_MAX_ALIGNMENT_BYTES == 256
            && CUBLAS_STATUS_NOT_SUPPORTED == 15
            && CUBLASLT_MATMUL_DESC_TRANSA == 3
            && CUBLASLT_MATMUL_DESC_TRANSB == 4
            && CUBLASLT_MATRIX_LAYOUT_ORDER == 1
            && CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT == 5
            && CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET == 6
            && CUBLASLT_ORDER_COL == 0
            && CUBLASLT_ORDER_ROW == 1
            && CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES == 1
            && CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK == 3
            && CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES == 5
            && CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES == 6
            && CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES == 7
            && CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES == 8
            && CUBLASLT_REDUCTION_SCHEME_NONE == 0,
        "cuBLASLt ABI struct layouts and enum constants match CUDA 12/13 ABI",
        || "cuBLASLt ABI mismatch".to_string(),
    )?;
    checks += 1;

    check_invariant(
        SUITE,
        scenario,
        0,
        checks,
        ptr_alignment_bytes(0) == 0
            && ptr_alignment_bytes(0x1002) == 2
            && ptr_alignment_bytes(0x1004) == 4
            && ptr_alignment_bytes(0x1010) == 16
            && ptr_alignment_bytes(0x1000) == 256
            && matrix_alignment_bytes(0x1000, 1, 3, 2) == Ok(256)
            && matrix_alignment_bytes(0x1000, 4, 3, 2) == Ok(2)
            && matrix_alignment_bytes(0x1000, 4, 0, 2) == Ok(256)
            && matrix_alignment_bytes(0x1000, 4, -8, 2) == Ok(16)
            && matrix_alignment_bytes(0x1008, 4, 16, 4) == Ok(8)
            && matrix_alignment_bytes(0, 1, 0, 2).is_err()
            && matrix_alignment_bytes(0x1000, 2, i64::MAX, 4).is_err(),
        "ptr_alignment_bytes and matrix_alignment_bytes compute exact pow2 alignment capped at 256",
        || "alignment helper mismatch".to_string(),
    )?;
    checks += 1;

    check_invariant(
        SUITE,
        scenario,
        0,
        checks,
        CublasLtGemmKey::new(0, 64, 64, 1).is_err()
            && CublasLtGemmKey::new(64, 0, 64, 1).is_err()
            && CublasLtGemmKey::new(64, 64, 0, 1).is_err()
            && CublasLtGemmKey::new(64, 64, 64, 0).is_err()
            && CublasLtGemmKey::new((i32::MAX as usize) + 1, 64, 64, 1).is_err()
            && CublasLtGemmKey::with_alignments(16, 64, 64, 1, 0, 256, 256).is_err()
            && CublasLtGemmKey::with_alignments(16, 64, 64, 1, 3, 256, 256).is_err()
            && CublasLtGemmKey::with_alignments(16, 64, 64, 1, 512, 256, 256).is_err()
            && CublasLtGemmKey::new(16, 4096, 2048, 1).is_ok()
            && CublasLtGemmKey::with_alignments(16, 4096, 2048, 1, 256, 2, 4)
                != CublasLtGemmKey::new(16, 4096, 2048, 1),
        "CublasLtGemmKey validates dimension/alignment bounds and separates alignment classes",
        || "CublasLtGemmKey validation failed".to_string(),
    )?;
    checks += 1;

    let mut align_cache = CublasLtAlgoCache::new(8);
    let k_aligned = CublasLtGemmKey::with_alignments(32, 1024, 512, 1, 256, 256, 256)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, checks, "k_aligned", e))?;
    let k_sliced = CublasLtGemmKey::with_alignments(32, 1024, 512, 1, 256, 2, 4)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, checks, "k_sliced", e))?;
    let a_hi = CublasLtCachedAlgo {
        algo: CublasLtMatmulAlgo { data: [0xAA; 8] },
        workspace_bytes: 0,
    };
    let a_lo = CublasLtCachedAlgo {
        algo: CublasLtMatmulAlgo { data: [0x55; 8] },
        workspace_bytes: 0,
    };
    let r1 = align_cache.get_or_query(k_aligned, |_| Ok(Some(a_hi)));
    let r2 = align_cache.get_or_query(k_sliced, |_| Ok(Some(a_lo)));
    check_invariant(
        SUITE,
        scenario,
        0,
        checks,
        r1 == Ok(a_hi)
            && r2 == Ok(a_lo)
            && align_cache.peek(&k_aligned) == Some(a_hi)
            && align_cache.peek(&k_sliced) == Some(a_lo)
            && align_cache.len() == 2,
        "256B-aligned cached algo is never reused for 2B/4B row-sliced pointer alignment class",
        || format!("r1={r1:?} r2={r2:?} len={}", align_cache.len()),
    )?;
    checks += 1;

    #[cfg(not(miri))]
    {
        let _ = ti_cuda::LibCublasLt::load();
    }

    let max_seeds = if cfg!(miri) { 2 } else { cfg.seeds.len().max(16) };
    let steps = if cfg!(miri) { 32usize } else { 192usize };
    let aligns: [u16; 4] = [2, 4, 16, 256];

    for &seed in cfg.seeds.iter().take(max_seeds) {
        let mut rng = SimRng::new(seed ^ 0xC0B1_A517_0001);
        let caps: &[usize] = if cfg!(miri) {
            &[0, 1, 4]
        } else {
            &[0, 1, 8, DEFAULT_CUBLASLT_CACHE_CAPACITY]
        };
        for &cap in caps {
            let mut cache = CublasLtAlgoCache::new(cap);
            let mut model_order: VecDeque<(CublasLtGemmKey, CublasLtCacheEntry)> = VecDeque::new();
            let mut model_hits = 0u64;
            let mut model_neg_hits = 0u64;
            let mut model_misses = 0u64;
            let mut model_evictions = 0u64;
            let key_pool = if cap == DEFAULT_CUBLASLT_CACHE_CAPACITY {
                DEFAULT_CUBLASLT_CACHE_CAPACITY + 24
            } else {
                cap * 2 + 4
            };

            for step in 0..steps {
                let idx = rng.next_usize(key_pool);
                let key = CublasLtGemmKey {
                    m: 1 + (idx % 16),
                    n: 128 * (1 + ((idx / 16) % 16)),
                    k: 256 * (1 + (idx / 256)),
                    batch: 1 + (idx % 3),
                    align_a: aligns[idx % aligns.len()],
                    align_b: aligns[(idx / 2) % aligns.len()],
                    align_c: aligns[1 + (idx % 3)],
                };
                let outcome_roll = rng.next_usize(10);
                let mut query_invoked = false;
                let expected_hit = model_order.iter().position(|&(k, _)| k == key);

                let res = cache.get_or_query(key, |k| {
                    query_invoked = true;
                    if outcome_roll == 0 {
                        return Err("transient driver error".to_string());
                    }
                    if outcome_roll == 1 || outcome_roll == 2 {
                        return Ok(None);
                    }
                    let tag = (k.m as u64)
                        .wrapping_mul(31)
                        .wrapping_add(k.n as u64)
                        .wrapping_mul(17)
                        .wrapping_add(k.k as u64)
                        .wrapping_add(k.align_b as u64);
                    Ok(Some(CublasLtCachedAlgo {
                        algo: CublasLtMatmulAlgo { data: [tag; 8] },
                        workspace_bytes: (k.batch - 1) * 4096,
                    }))
                });

                if let Some(pos) = expected_hit {
                    let Some(item) = model_order.remove(pos) else {
                        return Err(SimFailure::new(
                            SUITE,
                            scenario,
                            seed,
                            step as u64,
                            "model_order remove",
                            "unexpected empty position",
                        ));
                    };
                    model_order.push_back(item);
                    match item.1 {
                        CublasLtCacheEntry::Algo(algo) => {
                            model_hits += 1;
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                step as u64,
                                !query_invoked && res == Ok(algo),
                                "CublasLtAlgoCache positive hit skips query and returns exact algo",
                                || format!("query_invoked={query_invoked} res={res:?}"),
                            )?;
                        }
                        CublasLtCacheEntry::Unsupported => {
                            model_neg_hits += 1;
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                step as u64,
                                !query_invoked && res.is_err(),
                                "CublasLtAlgoCache negative hit skips query and returns Err",
                                || format!("query_invoked={query_invoked} res={res:?}"),
                            )?;
                        }
                    }
                } else {
                    model_misses += 1;
                    if outcome_roll == 0 {
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            step as u64,
                            query_invoked && res.is_err() && cache.len() == model_order.len(),
                            "transient heuristic error propagates Err without poisoning cache",
                            || format!("res={res:?} len={} model_len={}", cache.len(), model_order.len()),
                        )?;
                    } else if outcome_roll == 1 || outcome_roll == 2 {
                        if cap > 0 {
                            if model_order.len() >= cap {
                                let _ = model_order.pop_front();
                                model_evictions += 1;
                            }
                            model_order.push_back((key, CublasLtCacheEntry::Unsupported));
                        }
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            step as u64,
                            query_invoked && res.is_err() && cache.len() == model_order.len(),
                            "unsupported heuristic result is negatively cached within capacity",
                            || format!("res={res:?} len={} model_len={}", cache.len(), model_order.len()),
                        )?;
                    } else {
                        let Ok(val) = res else {
                            return Err(SimFailure::new(
                                SUITE,
                                scenario,
                                seed,
                                step as u64,
                                "expected Ok from get_or_query",
                                format!("got {res:?}"),
                            ));
                        };
                        if cap > 0 {
                            if model_order.len() >= cap {
                                let _ = model_order.pop_front();
                                model_evictions += 1;
                            }
                            model_order.push_back((key, CublasLtCacheEntry::Algo(val)));
                        }
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            step as u64,
                            query_invoked && cache.len() == model_order.len(),
                            "CublasLtAlgoCache miss inserts heuristic result within capacity",
                            || format!("len={} model_len={}", cache.len(), model_order.len()),
                        )?;
                    }
                }

                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    step as u64,
                    cache.hits() == model_hits
                        && cache.negative_hits() == model_neg_hits
                        && cache.misses() == model_misses
                        && cache.evictions() == model_evictions
                        && cache.len() <= cap,
                    "CublasLtAlgoCache hit/negative_hit/miss/eviction counters match reference oracle",
                    || {
                        format!(
                            "prod=({},{},{},{},len={}) model=({},{},{},{},len={})",
                            cache.hits(),
                            cache.negative_hits(),
                            cache.misses(),
                            cache.evictions(),
                            cache.len(),
                            model_hits,
                            model_neg_hits,
                            model_misses,
                            model_evictions,
                            model_order.len()
                        )
                    },
                )?;
                checks += 1;
            }

            cache.clear();
            check_invariant(
                SUITE,
                scenario,
                seed,
                steps as u64,
                cache.is_empty() && cache.len() == 0,
                "CublasLtAlgoCache::clear empties cache cleanly",
                || format!("len={}", cache.len()),
            )?;
            checks += 1;
        }
    }

    Ok(checks)
}

struct CountingDropPayload {
    drops: Arc<AtomicUsize>,
    signal: Option<Arc<(Mutex<bool>, Condvar)>>,
    _data: Vec<u8>,
}

impl Drop for CountingDropPayload {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
        if let Some(ref sig) = self.signal {
            let (mu, cv) = &**sig;
            if let Ok(mut done) = mu.lock() {
                *done = true;
                cv.notify_all();
            }
        }
    }
}

struct BlockingDropPayload {
    drops: Arc<AtomicUsize>,
    started: Arc<(Mutex<bool>, Condvar)>,
    release: Arc<(Mutex<bool>, Condvar)>,
}

impl Drop for BlockingDropPayload {
    fn drop(&mut self) {
        {
            let (mu, cv) = &*self.started;
            let mut st = mu.lock().unwrap_or_else(|e| e.into_inner());
            *st = true;
            cv.notify_all();
        }
        {
            let (mu, cv) = &*self.release;
            let mut rel = mu.lock().unwrap_or_else(|e| e.into_inner());
            while !*rel {
                rel = cv.wait(rel).unwrap_or_else(|e| e.into_inner());
            }
        }
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

fn run_miri_copy_slot_and_bg_drop(cfg: &SimConfig) -> Result<u64, SimFailure> {
    let scenario = "miri_copy_slot_and_bg_drop";
    let mut checks = 0u64;
    let max_seeds = if cfg!(miri) { 2 } else { cfg.seeds.len().max(16) };

    for &seed in cfg.seeds.iter().take(max_seeds) {
        let mut rng = SimRng::new(seed ^ 0xC091_5107);
        let mut state = CopySlotState::new();
        let mut model_in_flight = false;
        let mut model_uploads = 0u64;
        let mut model_waits = 0u64;
        let mut model_fallback_syncs = 0u64;

        for step in 0..(if cfg!(miri) { 24 } else { 128 }) {
            let op = rng.next_usize(4);
            if op == 0 {
                let res = state.mark_submitted();
                let expect_ok = !model_in_flight;
                if expect_ok {
                    model_in_flight = true;
                    model_uploads += 1;
                }
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    step,
                    res.is_ok() == expect_ok
                        && state.is_in_flight() == model_in_flight
                        && state.phase()
                            == (if model_in_flight {
                                CopySlotPhase::InFlight
                            } else {
                                CopySlotPhase::Idle
                            })
                        && state.uploads() == model_uploads
                        && state.waits() == model_waits
                        && state.fallback_syncs() == model_fallback_syncs,
                    "CopySlotState::mark_submitted prevents overlapping in-flight overwrite",
                    || format!("res={res:?} state={state:?} model_in_flight={model_in_flight}"),
                )?;
            } else if op == 1 {
                let waited = state.mark_completed();
                let expect_wait = model_in_flight;
                if expect_wait {
                    model_in_flight = false;
                    model_waits += 1;
                }
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    step,
                    waited == expect_wait
                        && state.is_in_flight() == model_in_flight
                        && state.uploads() == model_uploads
                        && state.waits() == model_waits
                        && state.fallback_syncs() == model_fallback_syncs,
                    "CopySlotState::mark_completed transitions InFlight->Idle exactly once",
                    || format!("waited={waited} state={state:?} model_in_flight={model_in_flight}"),
                )?;
            } else {
                let fault = rng.next_usize(3);
                let mut copy_ran = false;
                let mut rec_ran = false;
                let mut sync_ran = false;
                let res = state.submit_with_copy_and_record(
                    || {
                        copy_ran = true;
                        if fault == 1 {
                            Err("injected HtoD copy failure".to_string())
                        } else {
                            Ok(())
                        }
                    },
                    || {
                        rec_ran = true;
                        if fault == 2 {
                            Err("injected cuEventRecord failure".to_string())
                        } else {
                            Ok(())
                        }
                    },
                    || {
                        sync_ran = true;
                        Ok(())
                    },
                );
                if model_in_flight {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        step,
                        res.is_err() && !copy_ran && !rec_ran && !sync_ran,
                        "submit_with_copy_and_record rejects before DMA when slot is already in-flight",
                        || format!("res={res:?} ran=({copy_ran},{rec_ran},{sync_ran})"),
                    )?;
                } else if fault == 0 {
                    model_in_flight = true;
                    model_uploads += 1;
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        step,
                        res.is_ok()
                            && copy_ran
                            && rec_ran
                            && !sync_ran
                            && state.is_in_flight()
                            && state.uploads() == model_uploads,
                        "submit_with_copy_and_record succeeds without extra stream sync",
                        || format!("res={res:?} state={state:?}"),
                    )?;
                } else if fault == 1 {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        step,
                        res.is_err()
                            && copy_ran
                            && !rec_ran
                            && !sync_ran
                            && !state.is_in_flight()
                            && state.fallback_syncs() == model_fallback_syncs,
                        "copy failure leaves slot Idle without spurious record or sync",
                        || format!("res={res:?} ran=({copy_ran},{rec_ran},{sync_ran})"),
                    )?;
                } else {
                    model_fallback_syncs += 1;
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        step,
                        res.is_err()
                            && copy_ran
                            && rec_ran
                            && sync_ran
                            && !state.is_in_flight()
                            && state.fallback_syncs() == model_fallback_syncs,
                        "record failure after enqueued copy synchronizes stream before returning Err",
                        || format!("res={res:?} ran=({copy_ran},{rec_ran},{sync_ran}) state={state:?}"),
                    )?;
                }
            }
            checks += 1;
        }
    }

    let zero_q = BgDropQueue::new(0);
    let zero_drops = Arc::new(AtomicUsize::new(0));
    let queued0 = zero_q.try_defer(CountingDropPayload {
        drops: Arc::clone(&zero_drops),
        signal: None,
        _data: vec![0x11u8; 64],
    });
    check_invariant(
        SUITE,
        scenario,
        0,
        checks,
        !queued0
            && zero_q.capacity() == 0
            && zero_q.dropped_inline() == 1
            && zero_q.dropped_bg() == 0
            && zero_drops.load(Ordering::SeqCst) == 1
            && DEFER_DROP_QUEUE_CAP == 64,
        "BgDropQueue cap=0 falls back cleanly to inline drop",
        || format!("queued0={queued0} inline={} bg={}", zero_q.dropped_inline(), zero_q.dropped_bg()),
    )?;
    checks += 1;

    let drops_all = Arc::new(AtomicUsize::new(0));
    let started = Arc::new((Mutex::new(false), Condvar::new()));
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let q = BgDropQueue::new(2);

    let q0 = q.try_defer(BlockingDropPayload {
        drops: Arc::clone(&drops_all),
        started: Arc::clone(&started),
        release: Arc::clone(&release),
    });
    {
        let (mu, cv) = &*started;
        let mut st = mu.lock().unwrap_or_else(|e| e.into_inner());
        while !*st {
            st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }
    let q1 = q.try_defer(CountingDropPayload {
        drops: Arc::clone(&drops_all),
        signal: None,
        _data: vec![0x22u8; 128],
    });
    let q2 = q.try_defer(CountingDropPayload {
        drops: Arc::clone(&drops_all),
        signal: None,
        _data: vec![0x33u8; 128],
    });
    let inline_drops = Arc::new(AtomicUsize::new(0));
    let q3 = q.try_defer(CountingDropPayload {
        drops: Arc::clone(&inline_drops),
        signal: None,
        _data: vec![0x44u8; 128],
    });

    check_invariant(
        SUITE,
        scenario,
        0,
        checks,
        q0 && q1
            && q2
            && !q3
            && inline_drops.load(Ordering::SeqCst) == 1
            && q.dropped_inline() == 1,
        "saturated BgDropQueue drops overflow payload inline without blocking or spawning extra threads",
        || {
            format!(
                "queued=({q0},{q1},{q2},{q3}) inline_drops={} q_inline={}",
                inline_drops.load(Ordering::SeqCst),
                q.dropped_inline()
            )
        },
    )?;
    checks += 1;

    {
        let (mu, cv) = &*release;
        let mut rel = mu.lock().unwrap_or_else(|e| e.into_inner());
        *rel = true;
        cv.notify_all();
    }
    q.flush();
    check_invariant(
        SUITE,
        scenario,
        0,
        checks,
        drops_all.load(Ordering::SeqCst) == 3
            && q.dropped_bg() == 3
            && q.dropped_inline() == 1,
        "BgDropQueue drains all queued items on single worker thread and joins cleanly on flush",
        || {
            format!(
                "drops_all={} bg={} inline={}",
                drops_all.load(Ordering::SeqCst),
                q.dropped_bg(),
                q.dropped_inline()
            )
        },
    )?;
    checks += 1;

    #[cfg(not(miri))]
    {
        let drops_bg = Arc::new(AtomicUsize::new(0));
        let signal = Arc::new((Mutex::new(false), Condvar::new()));
        ti_cuda::defer_drop_bg(CountingDropPayload {
            drops: Arc::clone(&drops_bg),
            signal: Some(Arc::clone(&signal)),
            _data: vec![0x5Au8; 4096],
        });
        let (mu, cv) = &*signal;
        let mut done = mu.lock().unwrap_or_else(|e| e.into_inner());
        while !*done {
            done = cv.wait(done).unwrap_or_else(|e| e.into_inner());
        }
        check_invariant(
            SUITE,
            scenario,
            0,
            checks,
            drops_bg.load(Ordering::SeqCst) == 1,
            "global defer_drop_bg drops payload on bounded background worker",
            || format!("drops_bg={}", drops_bg.load(Ordering::SeqCst)),
        )?;
        checks += 1;
    }

    Ok(checks)
}

#[test]
fn bmc_infire_cuda_lru_cache_core() {
    let _cfg = SimConfig::from_env();
    if let Err(err) = run_bmc_lru_cache_core() {
        panic!("{err}");
    }
}

#[test]
fn dst_infire_cuda_lru_sync_before_evict() {
    let cfg = SimConfig::from_env();
    if let Err(err) = run_dst_lru_sync_before_evict(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn bmc_infire_cuda_scratch_arena_layout() {
    let _cfg = SimConfig::from_env();
    if let Err(err) = run_bmc_scratch_arena_layout() {
        panic!("{err}");
    }
}

#[test]
fn dst_infire_cuda_scratch_arena_packing() {
    let cfg = SimConfig::from_env();
    if let Err(err) = run_dst_scratch_arena_packing(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn dst_infire_cuda_cublaslt_cache_and_abi() {
    let cfg = SimConfig::from_env();
    if let Err(err) = run_dst_cublaslt_cache_and_abi(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn miri_infire_cuda_copy_slot_and_bg_drop() {
    let cfg = SimConfig::from_env();
    if let Err(err) = run_miri_copy_slot_and_bg_drop(&cfg) {
        panic!("{err}");
    }
}
