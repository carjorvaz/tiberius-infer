use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use ti_kv::{KvDtype, PagedKvPool, SeqKvState};
use ti_sched::{AtomicPromptProgressTable, BatchedSpecDraftReq, DraftCandidate, EngineMetrics, FinishReason, MockModelRunner, ModelRunner, Priority, PromptProgress, RequestSubmission, SamplingParams, Scheduler, SchedulerConfig, StepDelta, StepEvent, ThinkGuardConfig, DEFAULT_MAX_PENDING, DEFAULT_STEP_CHANNEL_CAP, DEFAULT_THINK_WRAP_FRAC, PROMPT_PROGRESS_SLOTS};
use crate::harness::{check_invariant, FaultConfig, SimClock, SimFailure, SimRng};
use super::SUITE;

struct SpyRunner {
    inner: MockModelRunner,
    seen_batches: Vec<Vec<(i32, usize)>>,
    commits: Vec<usize>,
}

impl ModelRunner for SpyRunner {
    fn kv_window(&self) -> usize {
        self.inner.kv_window()
    }
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
    fn allocate_seq(&mut self, p: &[i32]) -> Result<SeqKvState, String> {
        self.inner.allocate_seq(p)
    }
    fn reserve_positions(&mut self, s: &mut SeqKvState, n: usize) -> Result<Vec<(usize, usize)>, String> {
        self.inner.reserve_positions(s, n)
    }
    fn commit_prefix(&mut self, s: &SeqKvState, full: &[i32]) {
        self.commits.push(full.len());
        self.inner.commit_prefix(s, full);
    }
    fn free_seq(&mut self, s: SeqKvState) {
        self.inner.free_seq(s);
    }
    fn step_batch(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        self.seen_batches.push(
            positions
                .iter()
                .zip(seq_states.iter())
                .map(|(&p, s)| (p, s.swa_ring_id))
                .collect(),
        );
        self.inner
            .step_batch(tokens, positions, tok_histories, seq_states, phys_slots, logit_rows)
    }
}

pub(super) fn run_chunked_prefill_swa_invariant(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "chunked_prefill_swa_window_guard";
    let mut rng = SimRng::new(seed ^ 0xC40C_0002);
    let len_a = rng.range_usize(540, 640);
    let len_b = rng.range_usize(520, 600);
    let max_a = rng.range_usize(5, 7);
    let req_b_prio = if (seed & 1) == 0 {
        Priority::Interactive
    } else {
        Priority::Batch
    };

    let spy = SpyRunner {
        inner: MockModelRunner::new(256, vec![10, 11, 12, 13, 14, 15], 99),
        seen_batches: Vec::new(),
        commits: Vec::new(),
    };
    let mut sched = Scheduler::new(
        spy,
        SchedulerConfig {
            max_slots: 2,
            max_batch_tokens: 1024,
            prefill_chunk_size: 1024,
            interactive_batch_prefill_cap: 16,
            max_pending: DEFAULT_MAX_PENDING,
            ..Default::default()
        },
        Arc::new(EngineMetrics::default()),
    );

    let (tx_a, rx_a) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
    sched
        .submit(RequestSubmission {
            req_id: 1,
            priority: Priority::Interactive,
            prompt_tokens: (0..len_a as i32).collect(),
            sampling: SamplingParams {
                max_tokens: max_a,
                stop_tokens: vec![99],
                ..Default::default()
            },
            tx: tx_a,
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "submit a", e))?;
    sched.step().map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "pure prefill step", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        sched.runner.seen_batches[0].len() == len_a,
        "pure single-seq prefill >512 runs in one contiguous batch",
        || format!("got={} expected={len_a}", sched.runner.seen_batches[0].len()),
    )?;
    let ring_a = sched.runner.seen_batches[0][0].1;

    let (tx_b, rx_b) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
    sched
        .submit(RequestSubmission {
            req_id: 2,
            priority: req_b_prio,
            prompt_tokens: (1000..1000 + len_b as i32).collect(),
            sampling: SamplingParams {
                max_tokens: 2,
                stop_tokens: vec![99],
                ..Default::default()
            },
            tx: tx_b,
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "submit b", e))?;
    let mut tick = 1u64;
    while sched.has_work() {
        sched.step().map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "mixed prefill step", e))?;
        tick += 1;
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            tick < 1000,
            "bounded scheduler progress",
            || "exceeded 1000 steps in chunked prefill scenario".to_string(),
        )?;
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        rx_a.try_iter().count() == max_a && rx_b.try_iter().count() == 2,
        "exact output token count for mixed decode+prefill",
        || format!("max_a={max_a}"),
    )?;

    let mut mixed_batches = 0usize;
    for (bi, batch) in sched.runner.seen_batches[1..].iter().enumerate() {
        let has_req1 = batch.iter().any(|&(_, r)| r == ring_a);
        let prefill_pos: Vec<i32> = batch
            .iter()
            .filter(|&&(_, r)| r != ring_a)
            .map(|&(p, _)| p)
            .collect();
        if has_req1 && !prefill_pos.is_empty() {
            mixed_batches += 1;
            check_invariant(
                SUITE,
                scenario,
                seed,
                bi as u64 + 1,
                batch.len() <= 256,
                "mixed decode+prefill batch stays <= 256",
                || format!("batch.len()={}", batch.len()),
            )?;
            if req_b_prio == Priority::Batch {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    bi as u64 + 1,
                    prefill_pos.len() <= 16,
                    "mixed batch enforces interactive_batch_prefill_cap",
                    || format!("prefill_len={}", prefill_pos.len()),
                )?;
            }
            let has_below = prefill_pos.iter().any(|&p| p < 512);
            let has_above = prefill_pos.iter().any(|&p| p >= 512);
            check_invariant(
                SUITE,
                scenario,
                seed,
                bi as u64 + 1,
                !(has_below && has_above),
                "mixed batch never wraps SWA window=512 boundary",
                || format!("prefill_pos={prefill_pos:?}"),
            )?;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        mixed_batches >= 1,
        "mixed decode+prefill batches were exercised",
        || format!("mixed_batches={mixed_batches}"),
    )?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        !sched.runner.commits.is_empty(),
        "prefix commit invoked",
        || "no prefix commits recorded".to_string(),
    )?;

    let pack_n = rng.range_usize(2, 5);
    let pack_len = rng.range_usize(24, 48);
    let mut s2 = Scheduler::new(
        SpyRunner {
            inner: MockModelRunner::new(256, vec![10], 99),
            seen_batches: Vec::new(),
            commits: Vec::new(),
        },
        SchedulerConfig {
            max_slots: 8,
            max_batch_tokens: 1024,
            prefill_chunk_size: 1024,
            interactive_batch_prefill_cap: 16,
            max_pending: DEFAULT_MAX_PENDING,
            ..Default::default()
        },
        Arc::new(EngineMetrics::default()),
    );
    let mut rxs = Vec::new();
    for rid in 1..=(pack_n as u64) {
        let (tx, rx) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        rxs.push(rx);
        s2.submit(RequestSubmission {
            req_id: rid,
            priority: Priority::Interactive,
            prompt_tokens: vec![rid as i32; pack_len],
            sampling: SamplingParams {
                max_tokens: 1,
                stop_tokens: vec![99],
                ..Default::default()
            },
            tx,
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "submit packed", e))?;
    }
    s2.step().map_err(|e| SimFailure::new(SUITE, scenario, seed, tick + 1, "packed prefill step", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        tick + 1,
        s2.runner.seen_batches[0].len() == pack_n * pack_len,
        "concurrent short prompts pack into one batch",
        || format!("got={} expected={}", s2.runner.seen_batches[0].len(), pack_n * pack_len),
    )?;
    Ok(6)
}

pub(super) fn run_oom_abort_scenario(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "kv_oom_clean_abort_no_spin_no_leak";
    let mut rng = SimRng::new(seed ^ 0x0011_0004);
    let pool_blocks = rng.range_usize(2, 6);
    let max_rings = rng.range_usize(2, 4);
    let mut runner = MockModelRunner::new(256, vec![11, 12], 99);
    runner.kv_pool = PagedKvPool::new(
        runner.kv_pool.is_swa.clone(),
        512,
        KvDtype::Q8,
        pool_blocks,
        max_rings,
    );
    let mut sched = Scheduler::new(
        runner,
        SchedulerConfig::default(),
        Arc::new(EngineMetrics::default()),
    );
    let oversized_len = (pool_blocks + rng.range_usize(2, 6)) * 16;
    let (tx, rx) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
    sched
        .submit(RequestSubmission {
            req_id: 42,
            priority: Priority::Interactive,
            prompt_tokens: (1..=oversized_len as i32).collect(),
            sampling: SamplingParams {
                max_tokens: 4,
                ..Default::default()
            },
            tx,
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "submit oom", e))?;
    let res = sched.step();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        res.as_ref().err().map_or(false, |e| e.contains("PagedKvPool")),
        "oversized prompt fails cleanly with PagedKvPool OOM error",
        || format!("res={res:?}"),
    )?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        !sched.has_work(),
        "aborted OOM request does not spin in scheduler",
        || "sched.has_work() remained true after OOM".to_string(),
    )?;
    let deltas: Vec<StepDelta> = rx.try_iter().collect();
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        deltas.len() == 1
            && deltas[0].is_finished()
            && deltas[0].finish_reason() == Some(FinishReason::Length),
        "OOM emits terminal FinishReason::Length delta",
        || format!("deltas={deltas:?}"),
    )?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        sched.runner.kv_pool.free_dsa_blocks() == pool_blocks
            && sched.runner.kv_pool.free_swa_rings() == max_rings,
        "OOM abort leaks zero DSA blocks or SWA rings",
        || {
            format!(
                "free_dsa={} exp={pool_blocks} free_swa={} exp={max_rings}",
                sched.runner.kv_pool.free_dsa_blocks(),
                sched.runner.kv_pool.free_swa_rings(),
            )
        },
    )?;
    Ok(4)
}

struct TrackedReq {
    req_id: u64,
    priority: Priority,
    max_tokens: usize,
    stop_tokens: Vec<i32>,
    rx: Option<Receiver<StepDelta>>,
    emitted: Vec<i32>,
    finished: bool,
    finish_reason: Option<FinishReason>,
    cached_tokens: usize,
    oom_aborted: bool,
}

pub(super) fn run_chaotic_continuous_batching_dst(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "chaotic_continuous_batching_dst";
    let mut rng = SimRng::new(seed);
    let faults = FaultConfig::for_seed(seed);
    let mut clock = SimClock::new();

    let max_slots = rng.range_usize(2, 6);
    let pool_blocks = rng.range_usize(12, 48);
    let mut runner = MockModelRunner::new(512, vec![10, 11, 12, 13, 14, 15, 16, 17], 99);
    runner.kv_pool = PagedKvPool::new(
        runner.kv_pool.is_swa.clone(),
        512,
        KvDtype::Q8,
        pool_blocks,
        max_slots + 2,
    );
    let metrics = Arc::new(EngineMetrics::default());
    let mut sched = Scheduler::new(
        runner,
        SchedulerConfig {
            max_slots,
            max_batch_tokens: rng.range_usize(8, 64),
            prefill_chunk_size: rng.range_usize(8, 32),
            interactive_batch_prefill_cap: rng.range_usize(2, 8),
            max_pending: DEFAULT_MAX_PENDING,
            ..Default::default()
        },
        Arc::clone(&metrics),
    );

    let shared_prefix: Vec<i32> = (1..=32).collect();
    let mut next_req_id = 1u64;
    let mut tracked: BTreeMap<u64, TrackedReq> = BTreeMap::new();
    let mut saw_interactive_priority = false;
    let mut prev_cached_total = 0u64;
    let mut checks = 0u64;
    let mut trace_hash = seed;

    let arrival_ticks = (ticks / 2).max(16);
    for _ in 0..arrival_ticks {
        let tick = clock.step();

        if tracked.len() < 48 && (tracked.is_empty() || rng.chance(3, 5)) {
            let rid = next_req_id;
            next_req_id += 1;
            let priority = if rng.chance(1, 2) {
                Priority::Interactive
            } else {
                Priority::Batch
            };
            let prompt = if rng.chance(1, 2) {
                let mut p = shared_prefix.clone();
                let tail = rng.range_usize(1, 20);
                for _ in 0..tail {
                    p.push(rng.range_i32(200, 450));
                }
                p
            } else {
                let len = rng.range_usize(3, 56);
                (0..len).map(|_| rng.range_i32(1, 450)).collect()
            };
            let max_tokens = rng.range_usize(1, 8);
            let stop_tokens = if rng.chance(1, 3) { vec![99, 13] } else { vec![99] };
            let (tx, rx) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
            sched
                .submit(RequestSubmission {
                    req_id: rid,
                    priority,
                    prompt_tokens: prompt,
                    sampling: SamplingParams {
                        max_tokens,
                        stop_tokens: stop_tokens.clone(),
                        seed: seed ^ rid,
                        ..Default::default()
                    },
                    tx,
                })
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "submit chaos", e))?;
            tracked.insert(
                rid,
                TrackedReq {
                    req_id: rid,
                    priority,
                    max_tokens,
                    stop_tokens,
                    rx: Some(rx),
                    emitted: Vec::new(),
                    finished: false,
                    finish_reason: None,
                    cached_tokens: 0,
                    oom_aborted: false,
                },
            );
        }

        if rng.chance(faults.cancel_pct as u64, 200) {
            let live_ids: Vec<u64> = tracked
                .values()
                .filter(|r| !r.finished && r.rx.is_some())
                .map(|r| r.req_id)
                .collect();
            if !live_ids.is_empty() {
                let victim = live_ids[rng.next_usize(live_ids.len())];
                if let Some(tr) = tracked.get_mut(&victim) {
                    tr.rx = None;
                    trace_hash = trace_hash.wrapping_mul(31).wrapping_add(victim);
                }
            }
        }

        if sched.has_work() {
            match sched.step() {
                Ok(n_tok) => {
                    trace_hash = trace_hash.wrapping_mul(31).wrapping_add(n_tok as u64);
                }
                Err(e) => {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        e.contains("PagedKvPool"),
                        "only expected step error under pressure is PagedKvPool OOM",
                        || format!("unexpected step error: {e}"),
                    )?;
                    for tr in tracked.values_mut() {
                        if let Some(ref rx) = tr.rx {
                            for d in rx.try_iter() {
                                if let Some(tok) = d.token_id() {
                                    tr.emitted.push(tok);
                                }
                                if d.is_finished() {
                                    tr.finished = true;
                                    tr.finish_reason = d.finish_reason();
                                    if tr.emitted.len() < tr.max_tokens {
                                        tr.oom_aborted = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        for tr in tracked.values_mut() {
            if let Some(ref rx) = tr.rx {
                for d in rx.try_iter() {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        !tr.finished,
                        "no deltas delivered after finished==true",
                        || format!("req_id={} extra delta={d:?}", tr.req_id),
                    )?;
                    if tr.emitted.is_empty() {
                        tr.cached_tokens = d.cached_tokens;
                    }
                    if let Some(tok) = d.token_id() {
                        tr.emitted.push(tok);
                        trace_hash = trace_hash.wrapping_mul(31).wrapping_add(tok as u64);
                    }
                    if d.is_finished() {
                        tr.finished = true;
                        tr.finish_reason = d.finish_reason();
                        if d.token_id().is_none() && tr.emitted.len() < tr.max_tokens {
                            tr.oom_aborted = true;
                        }
                    }
                }
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                tr.emitted.len() <= tr.max_tokens,
                "emitted tokens never exceed max_tokens",
                || format!("req={} emitted={} max={}", tr.req_id, tr.emitted.len(), tr.max_tokens),
            )?;
        }

        if metrics.interactive_steps_total.load(Ordering::Relaxed) > 0 {
            saw_interactive_priority = true;
        }
        let cur_cached = metrics.cached_tokens_total.load(Ordering::Relaxed);
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            cur_cached >= prev_cached_total,
            "cached_tokens_total metric is monotonic",
            || format!("cur={cur_cached} prev={prev_cached_total}"),
        )?;
        prev_cached_total = cur_cached;
        checks += 1;
    }

    let mut drain_steps = 0u64;
    while sched.has_work() {
        let tick = clock.step();
        drain_steps += 1;
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            drain_steps <= 2000,
            "scheduler drains within bounded steps (no deadlock/starvation)",
            || format!("still has_work after {drain_steps} drain steps"),
        )?;
        if let Err(e) = sched.step() {
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                e.contains("PagedKvPool"),
                "drain error must be PagedKvPool OOM",
                || format!("unexpected drain error: {e}"),
            )?;
        }
        for tr in tracked.values_mut() {
            if let Some(ref rx) = tr.rx {
                for d in rx.try_iter() {
                    if tr.emitted.is_empty() {
                        tr.cached_tokens = d.cached_tokens;
                    }
                    if let Some(tok) = d.token_id() {
                        tr.emitted.push(tok);
                    }
                    if d.is_finished() {
                        tr.finished = true;
                        tr.finish_reason = d.finish_reason();
                        if d.token_id().is_none() && tr.emitted.len() < tr.max_tokens {
                            tr.oom_aborted = true;
                        }
                    }
                }
            }
        }
    }

    let end_tick = clock.now();
    let mut completed_set = BTreeSet::new();
    for tr in tracked.values() {
        if tr.rx.is_some() {
            check_invariant(
                SUITE,
                scenario,
                seed,
                end_tick,
                tr.finished,
                "every non-cancelled request terminates cleanly",
                || format!("req_id={} priority={:?} did not finish", tr.req_id, tr.priority),
            )?;
            if !tr.oom_aborted && tr.finish_reason == Some(FinishReason::Length) {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    end_tick,
                    tr.emitted.len() == tr.max_tokens,
                    "non-OOM Length completion produces exact max_tokens",
                    || format!("req={} emitted={} max={}", tr.req_id, tr.emitted.len(), tr.max_tokens),
                )?;
            }
            if tr.finish_reason == Some(FinishReason::Stop) {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    end_tick,
                    tr.emitted
                        .last()
                        .map_or(true, |last| tr.stop_tokens.contains(last) || *last == 99),
                    "Stop finish reason corresponds to stop token",
                    || format!("req={} emitted={:?} stops={:?}", tr.req_id, tr.emitted, tr.stop_tokens),
                )?;
            }
            completed_set.insert(tr.req_id);
        }
    }

    let any_interactive = tracked.values().any(|r| r.priority == Priority::Interactive);
    if any_interactive {
        check_invariant(
            SUITE,
            scenario,
            seed,
            end_tick,
            saw_interactive_priority,
            "interactive steps counter advances when interactive requests run",
            || "interactive_steps_total remained 0".to_string(),
        )?;
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        end_tick,
        sched.runner.kv_pool.free_dsa_blocks() + sched.runner.kv_pool.radix.num_cached_blocks()
            == sched.runner.kv_pool.max_dsa_blocks
            && sched.runner.kv_pool.free_swa_rings() == sched.runner.kv_pool.max_swa_rings,
        "zero DSA/SWA leaks after full scheduler drain",
        || {
            format!(
                "free_dsa={} cached={} max_dsa={} free_swa={} max_swa={}",
                sched.runner.kv_pool.free_dsa_blocks(),
                sched.runner.kv_pool.radix.num_cached_blocks(),
                sched.runner.kv_pool.max_dsa_blocks,
                sched.runner.kv_pool.free_swa_rings(),
                sched.runner.kv_pool.max_swa_rings,
            )
        },
    )?;

    let prom = metrics.render_prometheus();
    check_invariant(
        SUITE,
        scenario,
        seed,
        end_tick,
        prom.contains("ti_requests_total") && prom.contains("ti_generation_tokens_total"),
        "prometheus metrics rendering contains core counters",
        || format!("prom len={}", prom.len()),
    )?;

    let (tx_follow, rx_follow) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
    let mut follow_prompt = shared_prefix.clone();
    follow_prompt.extend([500, 501, 502]);
    let had_cached_shared = sched
        .runner
        .kv_pool
        .radix
        .missing_swa_blocks(&shared_prefix)
        .len()
        < 2
        || sched.runner.kv_pool.radix.num_cached_blocks() > 0;
    sched
        .submit(RequestSubmission {
            req_id: next_req_id,
            priority: Priority::Interactive,
            prompt_tokens: follow_prompt,
            sampling: SamplingParams {
                max_tokens: 2,
                stop_tokens: vec![99],
                ..Default::default()
            },
            tx: tx_follow,
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, end_tick, "submit follow", e))?;
    while sched.has_work() {
        let _ = sched.step();
    }
    let follow_deltas: Vec<StepDelta> = rx_follow.try_iter().collect();
    if had_cached_shared && !follow_deltas.is_empty() {
        trace_hash = trace_hash
            .wrapping_mul(31)
            .wrapping_add(follow_deltas[0].cached_tokens as u64);
    }

    checks += completed_set.len() as u64 + 4;
    Ok((checks, trace_hash))
}

struct FaultInjectingRunner {
    inner: MockModelRunner,
    rng: SimRng,
    enable_single_spec: bool,
    enable_batched_spec: bool,
    fail_step_pct: u64,
    fail_snap_pct: u64,
    remaining_step_faults: usize,
    remaining_snap_faults: usize,
    force_next_step_fault: bool,
    force_spec_step_fault: bool,
    force_next_snap_fault: bool,
    fail_once_on_tokens: Vec<i32>,
    step_faults_injected: usize,
    snap_faults_injected: usize,
    rollback_calls: usize,
    think_close_id: Option<i32>,
    answer_seq: Vec<i32>,
}

impl FaultInjectingRunner {
    #[allow(clippy::too_many_arguments)]
    fn new(
        vocab: usize,
        reply_tokens: Vec<i32>,
        eos_token: i32,
        seed: u64,
        enable_single_spec: bool,
        enable_batched_spec: bool,
        fail_step_pct: u64,
        fail_snap_pct: u64,
        max_step_faults: usize,
        max_snap_faults: usize,
    ) -> Self {
        Self {
            inner: MockModelRunner::new(vocab, reply_tokens, eos_token),
            rng: SimRng::new(seed ^ 0xFA01_7001),
            enable_single_spec,
            enable_batched_spec,
            fail_step_pct,
            fail_snap_pct,
            remaining_step_faults: max_step_faults,
            remaining_snap_faults: max_snap_faults,
            force_next_step_fault: false,
            force_spec_step_fault: false,
            force_next_snap_fault: false,
            fail_once_on_tokens: Vec::new(),
            step_faults_injected: 0,
            snap_faults_injected: 0,
            rollback_calls: 0,
            think_close_id: None,
            answer_seq: Vec::new(),
        }
    }

    fn oracle_next(&self, hist: &[i32]) -> i32 {
        if let Some(close_id) = self.think_close_id {
            if let Some(close_pos) = hist.iter().rposition(|&t| t == close_id) {
                let ans_seen = hist.len().saturating_sub(close_pos + 1);
                return if ans_seen < self.answer_seq.len() {
                    self.answer_seq[ans_seen]
                } else {
                    self.inner.eos_token
                };
            }
            return self.inner.reply_tokens[hist.len() % self.inner.reply_tokens.len().max(1)];
        }
        let mut matched = 0usize;
        for k in (1..=self.inner.reply_tokens.len()).rev() {
            if hist.ends_with(&self.inner.reply_tokens[..k]) {
                matched = k;
                break;
            }
        }
        if matched < self.inner.reply_tokens.len() {
            self.inner.reply_tokens[matched]
        } else {
            self.inner.eos_token
        }
    }
}

impl ModelRunner for FaultInjectingRunner {
    fn kv_window(&self) -> usize {
        self.inner.kv_window()
    }

    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        self.inner.allocate_seq(prompt_tokens)
    }

    fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        self.inner.reserve_positions(seq, add_tokens)
    }

    fn rollback_reserved_positions(&mut self, seq: &mut SeqKvState, orig_len: usize) {
        self.rollback_calls += 1;
        self.inner.rollback_reserved_positions(seq, orig_len);
    }

    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.inner.commit_prefix(seq, full_tokens);
    }

    fn commit_prefix_dsa_only(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.inner.commit_prefix_dsa_only(seq, full_tokens);
    }

    fn free_seq(&mut self, seq: SeqKvState) {
        self.inner.free_seq(seq);
    }

    fn supports_batched_spec(&self) -> bool {
        self.enable_batched_spec
    }

    fn draft_tokens_with_history(
        &mut self,
        anchor_tok: i32,
        _anchor_pos: usize,
        _seq: &SeqKvState,
        history: &[i32],
        max_draft: usize,
        _sampling: &SamplingParams,
        _rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        if !self.enable_single_spec || max_draft == 0 {
            return Ok(Vec::new());
        }
        let mut h = history.to_vec();
        h.push(anchor_tok);
        let k = max_draft.min(3);
        let mut out = Vec::with_capacity(k);
        for _ in 0..k {
            let t = self.oracle_next(&h);
            out.push(DraftCandidate {
                token_id: t,
                q_dist: vec![(t, 1.0)],
            });
            h.push(t);
        }
        Ok(out)
    }

    fn draft_batch_k1(
        &mut self,
        reqs: &[BatchedSpecDraftReq<'_>],
        max_drafted_slots: usize,
    ) -> Result<Vec<(Option<DraftCandidate>, u64)>, String> {
        let mut out = Vec::with_capacity(reqs.len());
        let mut used = 0usize;
        for r in reqs {
            if !r.eligible || used >= max_drafted_slots {
                out.push((None, r.rng_state));
                continue;
            }
            let mut h = r.history.to_vec();
            h.push(r.anchor_tok);
            let t = self.oracle_next(&h);
            used += 1;
            out.push((
                Some(DraftCandidate {
                    token_id: t,
                    q_dist: vec![(t, 1.0)],
                }),
                r.rng_state,
            ));
        }
        Ok(out)
    }

    fn snapshot_swa_for_spec(&mut self, _swa_slots: &[usize]) -> Result<(), String> {
        if self.force_next_snap_fault {
            self.force_next_snap_fault = false;
            self.snap_faults_injected += 1;
            return Err("injected forced snapshot_swa_for_spec failure".to_string());
        }
        if self.remaining_snap_faults > 0 && self.rng.chance(self.fail_snap_pct, 100) {
            self.remaining_snap_faults -= 1;
            self.snap_faults_injected += 1;
            return Err("injected snapshot_swa_for_spec failure".to_string());
        }
        Ok(())
    }

    fn finish_spec_verify(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        _accepted_row: usize,
        _all_swa_slots: &[usize],
        _rollback_from: usize,
    ) -> Result<(), String> {
        self.inner.kv_pool.rollback_seq(seq, new_len);
        Ok(())
    }

    fn step_batch(
        &mut self,
        tokens: &[i32],
        _positions: &[i32],
        tok_histories: &[&[i32]],
        _seq_states: &[&SeqKvState],
        _phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        if let Some(pos) = self
            .fail_once_on_tokens
            .iter()
            .position(|t| tokens.contains(t))
        {
            self.fail_once_on_tokens.remove(pos);
            self.step_faults_injected += 1;
            return Err("injected token-targeted step_batch failure".to_string());
        }
        if self.force_next_step_fault {
            self.force_next_step_fault = false;
            self.step_faults_injected += 1;
            return Err("injected forced step_batch failure".to_string());
        }
        if self.force_spec_step_fault && logit_rows.len() > 1 {
            self.force_spec_step_fault = false;
            self.step_faults_injected += 1;
            return Err("injected forced spec step_batch failure".to_string());
        }
        if self.remaining_step_faults > 0 && self.rng.chance(self.fail_step_pct, 100) {
            self.remaining_step_faults -= 1;
            self.step_faults_injected += 1;
            return Err("injected step_batch failure".to_string());
        }
        if logit_rows.is_empty() {
            return Ok(Vec::new());
        }
        let mut logits = vec![-10.0f32; logit_rows.len() * self.inner.vocab];
        for (out_i, &bi) in logit_rows.iter().enumerate() {
            let chosen = self.oracle_next(tok_histories[bi]);
            let cid = (chosen as usize).min(self.inner.vocab - 1);
            logits[out_i * self.inner.vocab + cid] = 20.0;
        }
        Ok(logits)
    }
}

pub(super) fn run_transactional_rollback_and_bounded_actor_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "transactional_rollback_and_bounded_actor_dst";
    let mut rng = SimRng::new(seed ^ 0x78A1_5AC7);
    let mut checks = 0u64;

    let reply: Vec<i32> = (0..12).map(|i| 40 + i * 3 + (seed as i32 % 5)).collect();
    let eos = 250i32;
    let prompt_a: Vec<i32> = (0..22).map(|i| 1 + (i + (seed as i32 % 11))).collect();
    let prompt_b: Vec<i32> = (0..18).map(|i| 100 + i).collect();

    let mut oracle = Scheduler::new(
        MockModelRunner::new(256, reply.clone(), eos),
        SchedulerConfig {
            max_slots: 4,
            max_batch_tokens: 16,
            prefill_chunk_size: 8,
            interactive_batch_prefill_cap: 4,
            max_pending: DEFAULT_MAX_PENDING,
            ..Default::default()
        },
        Arc::new(EngineMetrics::default()),
    );
    let (tx_oa, rx_oa) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
    let (tx_ob, rx_ob) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
    oracle
        .submit(RequestSubmission {
            req_id: 1,
            priority: Priority::Interactive,
            prompt_tokens: prompt_a.clone(),
            sampling: SamplingParams {
                max_tokens: 10,
                stop_tokens: vec![eos],
                ..Default::default()
            },
            tx: tx_oa,
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "oracle submit a", e))?;
    oracle
        .submit(RequestSubmission {
            req_id: 2,
            priority: Priority::Batch,
            prompt_tokens: prompt_b.clone(),
            sampling: SamplingParams {
                max_tokens: 8,
                stop_tokens: vec![eos],
                ..Default::default()
            },
            tx: tx_ob,
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "oracle submit b", e))?;
    while oracle.has_work() {
        oracle
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "oracle step", e))?;
    }
    let oracle_a: Vec<i32> = rx_oa.try_iter().filter_map(|d| d.token_id()).collect();
    let oracle_b: Vec<i32> = rx_ob.try_iter().filter_map(|d| d.token_id()).collect();

    {
        let tracker = Arc::new(AtomicPromptProgressTable::new());
        let mut runner = FaultInjectingRunner::new(
            256,
            reply.clone(),
            eos,
            seed ^ 1,
            false,
            false,
            55,
            0,
            8,
            0,
        );
        runner.force_next_step_fault = true;
        let mut sched = Scheduler::new(
            runner,
            SchedulerConfig {
                max_slots: 4,
                max_batch_tokens: 16,
                prefill_chunk_size: 8,
                interactive_batch_prefill_cap: 4,
                max_pending: DEFAULT_MAX_PENDING,
                ..Default::default()
            },
            Arc::new(EngineMetrics::default()),
        );
        sched.set_progress_tracker(Arc::clone(&tracker));
        let (tx_a, rx_a) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        let (tx_b, rx_b) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        sched
            .submit(RequestSubmission {
                req_id: 0,
                priority: Priority::Interactive,
                prompt_tokens: prompt_a.clone(),
                sampling: SamplingParams {
                    max_tokens: 10,
                    stop_tokens: vec![eos],
                    ..Default::default()
                },
                tx: tx_a,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "fault submit a", e))?;
        sched
            .submit(RequestSubmission {
                req_id: 2,
                priority: Priority::Batch,
                prompt_tokens: prompt_b.clone(),
                sampling: SamplingParams {
                    max_tokens: 8,
                    stop_tokens: vec![eos],
                    ..Default::default()
                },
                tx: tx_b,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "fault submit b", e))?;

        let mut err_steps = 0usize;
        let mut steps = 0usize;
        while sched.has_work() && steps < 256 {
            let prog_before = tracker.get(0);
            match sched.step() {
                Ok(_) => {}
                Err(_) => {
                    err_steps += 1;
                    let prog_after = tracker.get(0);
                    let no_premature_advance = match (prog_before, prog_after) {
                        (Some(b), Some(a)) => a.processed == b.processed,
                        (None, Some(a)) => a.processed == a.cache,
                        _ => true,
                    };
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        steps as u64,
                        no_premature_advance
                            && sched.runner.inner.kv_pool.check_invariants().is_ok(),
                        "BatchStaging rolls back KV and defers prompt progress cleanly on step_batch Err",
                        || format!("before={prog_before:?} after={prog_after:?}"),
                    )?;
                }
            }
            steps += 1;
        }
        let got_a: Vec<i32> = rx_a.try_iter().filter_map(|d| d.token_id()).collect();
        let got_b: Vec<i32> = rx_b.try_iter().filter_map(|d| d.token_id()).collect();
        let pool = &sched.runner.inner.kv_pool;
        let conserved = !sched.has_work()
            && pool.free_dsa_blocks() + pool.radix.num_cached_blocks() == pool.max_dsa_blocks
            && pool.free_swa_rings() == pool.max_swa_rings
            && pool.check_invariants().is_ok();
        check_invariant(
            SUITE,
            scenario,
            seed,
            10,
            err_steps >= 1
                && sched.runner.rollback_calls >= err_steps
                && got_a == oracle_a
                && got_b == oracle_b
                && tracker.get(0).is_none()
                && tracker.get(2).is_none()
                && conserved,
            "repeated step_batch faults across prefill and decode never strand AwaitingSample and match oracle bit-for-bit",
            || {
                format!(
                    "errs={err_steps} rb={} a_eq={} b_eq={} p0={:?} p2={:?} cons={conserved}",
                    sched.runner.rollback_calls,
                    got_a == oracle_a,
                    got_b == oracle_b,
                    tracker.get(0),
                    tracker.get(2)
                )
            },
        )?;
        checks += 2;
    }

    {
        let mut runner = FaultInjectingRunner::new(
            256,
            reply.clone(),
            eos,
            seed ^ 2,
            true,
            false,
            40,
            40,
            6,
            4,
        );
        runner.force_next_snap_fault = true;
        runner.force_spec_step_fault = true;
        let mut sched = Scheduler::new(
            runner,
            SchedulerConfig::default(),
            Arc::new(EngineMetrics::default()),
        );
        let (tx, rx) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        sched
            .submit(RequestSubmission {
                req_id: 10,
                priority: Priority::Interactive,
                prompt_tokens: prompt_a.clone(),
                sampling: SamplingParams {
                    max_tokens: 10,
                    stop_tokens: vec![eos],
                    ..Default::default()
                },
                tx,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20, "single spec submit", e))?;
        let mut steps = 0usize;
        while sched.has_work() && steps < 256 {
            let _ = sched.step();
            check_invariant(
                SUITE,
                scenario,
                seed,
                20 + steps as u64,
                sched.runner.inner.kv_pool.check_invariants().is_ok(),
                "single-seq spec step_batch/snapshot_swa faults preserve KV pool invariants every tick",
                || format!("inv={:?}", sched.runner.inner.kv_pool.check_invariants()),
            )?;
            steps += 1;
        }
        let got: Vec<i32> = rx.try_iter().filter_map(|d| d.token_id()).collect();
        let pool = &sched.runner.inner.kv_pool;
        let conserved = !sched.has_work()
            && pool.free_dsa_blocks() + pool.radix.num_cached_blocks() == pool.max_dsa_blocks
            && pool.free_swa_rings() == pool.max_swa_rings
            && pool.check_invariants().is_ok();
        let total_faults =
            sched.runner.step_faults_injected + sched.runner.snap_faults_injected;
        check_invariant(
            SUITE,
            scenario,
            seed,
            29,
            sched.runner.step_faults_injected >= 1
                && sched.runner.snap_faults_injected >= 1
                && sched.runner.rollback_calls >= total_faults
                && got == oracle_a
                && conserved,
            "single-seq spec rolls back reserved KV positions on snapshot_swa and step_batch Err with zero leaks",
            || {
                format!(
                    "step_f={} snap_f={} rb={} eq={} cons={conserved}",
                    sched.runner.step_faults_injected,
                    sched.runner.snap_faults_injected,
                    sched.runner.rollback_calls,
                    got == oracle_a
                )
            },
        )?;
        checks += 1;
    }

    {
        let mut runner = FaultInjectingRunner::new(
            256,
            reply.clone(),
            eos,
            seed ^ 3,
            false,
            true,
            40,
            40,
            6,
            4,
        );
        runner.force_next_snap_fault = true;
        runner.force_spec_step_fault = true;
        let mut sched = Scheduler::new(
            runner,
            SchedulerConfig {
                max_slots: 4,
                max_batch_tokens: 16,
                prefill_chunk_size: 16,
                interactive_batch_prefill_cap: 8,
                max_pending: DEFAULT_MAX_PENDING,
                ..Default::default()
            },
            Arc::new(EngineMetrics::default()),
        );
        let (tx_a, rx_a) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        let (tx_b, rx_b) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        sched
            .submit(RequestSubmission {
                req_id: 21,
                priority: Priority::Interactive,
                prompt_tokens: prompt_a.clone(),
                sampling: SamplingParams {
                    max_tokens: 10,
                    stop_tokens: vec![eos],
                    ..Default::default()
                },
                tx: tx_a,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 30, "bspec fault a", e))?;
        sched
            .submit(RequestSubmission {
                req_id: 22,
                priority: Priority::Interactive,
                prompt_tokens: prompt_b.clone(),
                sampling: SamplingParams {
                    max_tokens: 8,
                    stop_tokens: vec![eos],
                    ..Default::default()
                },
                tx: tx_b,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 30, "bspec fault b", e))?;
        let mut steps = 0usize;
        while sched.has_work() && steps < 256 {
            let _ = sched.step();
            steps += 1;
        }
        let got_a: Vec<i32> = rx_a.try_iter().filter_map(|d| d.token_id()).collect();
        let got_b: Vec<i32> = rx_b.try_iter().filter_map(|d| d.token_id()).collect();
        let pool = &sched.runner.inner.kv_pool;
        let conserved = !sched.has_work()
            && pool.free_dsa_blocks() + pool.radix.num_cached_blocks() == pool.max_dsa_blocks
            && pool.free_swa_rings() == pool.max_swa_rings
            && pool.check_invariants().is_ok();
        check_invariant(
            SUITE,
            scenario,
            seed,
            35,
            got_a == oracle_a && got_b == oracle_b && conserved,
            "batched spec step_batch/snapshot faults roll back all slots cleanly and match oracle bit-for-bit",
            || format!("a_eq={} b_eq={} cons={conserved}", got_a == oracle_a, got_b == oracle_b),
        )?;
        checks += 1;
    }

    {
        let loop_pat: Vec<i32> = (0..10).map(|i| 30 + i).collect();
        let ans = vec![150, 151, 152];
        let tg = ThinkGuardConfig {
            think_open_id: Some(200),
            think_close_id: Some(201),
            wrap_tokens: vec![210, 211, 212, 213, 201],
            wrap_frac: DEFAULT_THINK_WRAP_FRAC,
            enable_loop_break: true,
        };
        let mut prompt_tg = vec![1, 2, 3, 4, 200];
        prompt_tg.push(198);

        let run_inject =
            |fail_pct: u64, max_faults: usize, target_toks: Vec<i32>| -> Result<(Vec<i32>, bool, usize), SimFailure> {
                let mut r = FaultInjectingRunner::new(
                    256,
                    loop_pat.clone(),
                    eos,
                    seed ^ 4,
                    false,
                    false,
                    fail_pct,
                    0,
                    max_faults,
                    0,
                );
                r.think_close_id = Some(201);
                r.answer_seq = ans.clone();
                r.fail_once_on_tokens = target_toks;
                let mut sched = Scheduler::new(
                    r,
                    SchedulerConfig {
                        max_slots: 2,
                        max_batch_tokens: 16,
                        prefill_chunk_size: 2,
                        interactive_batch_prefill_cap: 2,
                        max_pending: DEFAULT_MAX_PENDING,
                        ..Default::default()
                    },
                    Arc::new(EngineMetrics::default()),
                )
                .with_think_guard(tg.clone());
                let (tx, rx) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
                sched
                    .submit(RequestSubmission {
                        req_id: 30,
                        priority: Priority::Interactive,
                        prompt_tokens: prompt_tg.clone(),
                        sampling: SamplingParams {
                            max_tokens: 128,
                            stop_tokens: vec![eos],
                            ..Default::default()
                        },
                        tx,
                    })
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 40, "inject submit", e))?;
                let mut steps = 0usize;
                while sched.has_work() && steps < 512 {
                    let _ = sched.step();
                    steps += 1;
                }
                let toks: Vec<i32> = rx.try_iter().filter_map(|d| d.token_id()).collect();
                let pool = &sched.runner.inner.kv_pool;
                let ok = !sched.has_work()
                    && pool.free_dsa_blocks() + pool.radix.num_cached_blocks()
                        == pool.max_dsa_blocks
                    && pool.free_swa_rings() == pool.max_swa_rings
                    && pool.check_invariants().is_ok();
                Ok((toks, ok, sched.runner.step_faults_injected))
            };

        let (ref_inj, ref_ok, _) = run_inject(0, 0, Vec::new())?;
        let (flt_inj, flt_ok, inj_faults) = run_inject(25, 8, vec![210, 201])?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            41,
            ref_ok && flt_ok && inj_faults >= 2 && flt_inj == ref_inj && flt_inj.contains(&201),
            "multi-chunk RequestPhase::Inject rolls back partial and final chunks on step_batch Err identically to oracle",
            || format!("ref_ok={ref_ok} flt_ok={flt_ok} faults={inj_faults} eq={} len={}", flt_inj == ref_inj, flt_inj.len()),
        )?;
        checks += 1;
    }

    {
        let cap = rng.range_usize(2, 6);
        let metrics = Arc::new(EngineMetrics::default());
        let mut sched = Scheduler::new(
            MockModelRunner::new(256, reply.clone(), eos),
            SchedulerConfig {
                max_slots: 1,
                max_batch_tokens: 16,
                prefill_chunk_size: 16,
                interactive_batch_prefill_cap: 8,
                max_pending: cap,
                ..Default::default()
            },
            Arc::clone(&metrics),
        );
        let mut rxs = Vec::new();
        for i in 0..cap {
            let (tx, rx) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
            sched
                .submit(RequestSubmission {
                    req_id: i as u64 + 1,
                    priority: Priority::Batch,
                    prompt_tokens: vec![1, 2, 3],
                    sampling: SamplingParams {
                        max_tokens: 2,
                        stop_tokens: vec![eos],
                        ..Default::default()
                    },
                    tx,
                })
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 50, "submit within cap", e))?;
            rxs.push(rx);
        }
        let (tx_ov, _rx_ov) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        let ov_res = sched.submit(RequestSubmission {
            req_id: 999,
            priority: Priority::Interactive,
            prompt_tokens: vec![1, 2, 3],
            sampling: SamplingParams::default(),
            tx: tx_ov,
        });
        check_invariant(
            SUITE,
            scenario,
            seed,
            51,
            sched.pending_len() == cap
                && ov_res.is_err()
                && metrics.requests_total.load(Ordering::Relaxed) == cap as u64,
            "Scheduler::submit enforces explicit max_pending upper bound without inflating requests_total",
            || {
                format!(
                    "pending={} cap={cap} ov={ov_res:?} total={}",
                    sched.pending_len(),
                    metrics.requests_total.load(Ordering::Relaxed)
                )
            },
        )?;
        checks += 1;
    }

    {
        let mut sched = Scheduler::new(
            MockModelRunner::new(256, reply, eos),
            SchedulerConfig {
                max_slots: 4,
                max_batch_tokens: 32,
                prefill_chunk_size: 32,
                interactive_batch_prefill_cap: 16,
                max_pending: DEFAULT_MAX_PENDING,
                ..Default::default()
            },
            Arc::new(EngineMetrics::default()),
        );
        let (tx_stalled, rx_stalled) = mpsc::sync_channel(2);
        let (tx_fast, rx_fast) = mpsc::sync_channel(64);
        sched
            .submit(RequestSubmission {
                req_id: 1001,
                priority: Priority::Interactive,
                prompt_tokens: vec![1, 2, 3, 4],
                sampling: SamplingParams {
                    max_tokens: 8,
                    stop_tokens: vec![eos],
                    ..Default::default()
                },
                tx: tx_stalled,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 60, "submit stalled", e))?;
        sched
            .submit(RequestSubmission {
                req_id: 1002,
                priority: Priority::Interactive,
                prompt_tokens: vec![5, 6, 7, 8],
                sampling: SamplingParams {
                    max_tokens: 6,
                    stop_tokens: vec![eos],
                    ..Default::default()
                },
                tx: tx_fast,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 60, "submit fast", e))?;
        let mut steps = 0usize;
        while sched.has_work() && steps < 64 {
            sched
                .step()
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 61, "backpressure step", e))?;
            steps += 1;
        }
        let stalled_deltas: Vec<StepDelta> = rx_stalled.try_iter().collect();
        let fast_deltas: Vec<StepDelta> = rx_fast.try_iter().collect();
        let pool = &sched.runner.kv_pool;
        let fast_finished = fast_deltas
            .last()
            .is_some_and(|d| matches!(d.event, StepEvent::Finished { .. }));
        let stalled_only_tokens = stalled_deltas
            .iter()
            .all(|d| matches!(d.event, StepEvent::Token(_)));
        check_invariant(
            SUITE,
            scenario,
            seed,
            62,
            !sched.has_work()
                && stalled_deltas.len() == 2
                && stalled_only_tokens
                && fast_deltas.len() == 6
                && fast_finished
                && pool.free_swa_rings() == pool.max_swa_rings
                && pool.check_invariants().is_ok(),
            "bounded SyncSender try_send evicts stalled consumer cleanly without HOL-blocking peers or leaking KV",
            || {
                format!(
                    "stalled={} fast={} fast_fin={fast_finished} free_swa={}/{}",
                    stalled_deltas.len(),
                    fast_deltas.len(),
                    pool.free_swa_rings(),
                    pool.max_swa_rings
                )
            },
        )?;
        checks += 1;
    }

    {
        let tbl = AtomicPromptProgressTable::new();
        tbl.update(
            0,
            PromptProgress {
                total: 100,
                cache: 32,
                processed: 64,
            },
        );
        tbl.update(
            u64::MAX,
            PromptProgress {
                total: 50,
                cache: 999,
                processed: 999,
            },
        );
        let p0 = tbl.get(0);
        let pmax = tbl.get(u64::MAX);
        tbl.clear(0);
        let p0_cleared = tbl.get(0);
        for id in 1..=(PROMPT_PROGRESS_SLOTS as u64 + 8) {
            tbl.update(
                id,
                PromptProgress {
                    total: 16,
                    cache: 0,
                    processed: 8,
                },
            );
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            70,
            p0 == Some(PromptProgress {
                total: 100,
                cache: 32,
                processed: 64,
            }) && pmax
                == Some(PromptProgress {
                    total: 50,
                    cache: 50,
                    processed: 50,
                })
                && p0_cleared.is_none()
                && tbl.get(1).is_some(),
            "AtomicPromptProgressTable handles req_id=0, u64::MAX, clamping, clear, and >64 slot saturation cleanly",
            || format!("p0={p0:?} pmax={pmax:?} clr={p0_cleared:?}"),
        )?;
        checks += 1;
    }

    Ok(checks)
}
