#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;

use ti_kv::{
    logical_blocks_for_request, KvDtype, KvPageBudget, KvPageReservation, PagedKvPool, SeqKvState,
    DEFAULT_KV_PREFILL_HEADROOM_BLOCKS, KV_BLOCK_SIZE,
};
use ti_sched::{
    apply_sampling_penalties, apply_sampling_penalties_compact,
    apply_sampling_penalties_compact_split, apply_sampling_penalties_split,
    apply_sampling_penalties_to_logit, apply_sampling_penalties_to_logit_split,
    compute_target_probs_compact_with_z_and_history,
    compute_target_probs_compact_with_z_and_split_history, compute_target_probs_with_history,
    compute_target_probs_with_split_history, compute_target_probs_with_tracker,
    sample_token_compact_with_entropy_and_history, sample_token_with_entropy,
    sample_token_with_entropy_and_history, sample_token_with_entropy_and_tracker,
    sample_token_with_history, sample_token_with_split_history, AtomicPromptProgressTable,
    DraftCandidate, EngineMetrics, FinishReason, LogitRow, ModelRunner, PenaltyTracker, Priority,
    RequestSubmission, SamplingParams, Scheduler, SchedulerConfig, StepDelta, ThinkGuardConfig,
    DEFAULT_MAX_PENDING, DEFAULT_STEP_CHANNEL_CAP, DEFAULT_THINK_WRAP_FRAC,
};
use ti_sim::harness::{
    check_close_f64, check_invariant, run_seeds_parallel, sim_threads, SimConfig, SimFailure,
    SimRng,
};

const SUITE: &str = "infire_sched_kv_dst";

fn tiny_is_swa() -> Vec<bool> {
    vec![true, false, true, false]
}

struct FlexibleRunner {
    pool: PagedKvPool,
    vocab: usize,
    reply_tokens: Vec<i32>,
    eos_token: i32,
    report_budget: bool,
    claim_compact: bool,
    claim_compact_with_z: bool,
    inject_reserve_oom: bool,
    inject_step_err: bool,
    inject_alloc_err: bool,
    decode_orders: Vec<Vec<(usize, usize)>>,
    step_calls: usize,
    compact_calls: usize,
    full_calls: usize,
    single_spec: bool,
    loop_reply: bool,
    constant_logits: Option<Vec<f32>>,
}

impl FlexibleRunner {
    fn new(
        vocab: usize,
        reply_tokens: Vec<i32>,
        eos_token: i32,
        max_dsa_blocks: usize,
        max_swa_rings: usize,
        report_budget: bool,
    ) -> Self {
        Self {
            pool: PagedKvPool::new(
                tiny_is_swa(),
                512,
                KvDtype::Q8,
                max_dsa_blocks,
                max_swa_rings,
            ),
            vocab,
            reply_tokens,
            eos_token,
            report_budget,
            claim_compact: false,
            claim_compact_with_z: false,
            inject_reserve_oom: false,
            inject_step_err: false,
            inject_alloc_err: false,
            decode_orders: Vec::new(),
            step_calls: 0,
            compact_calls: 0,
            full_calls: 0,
            single_spec: false,
            loop_reply: false,
            constant_logits: None,
        }
    }

    fn oracle_next(&self, hist: &[i32]) -> i32 {
        if self.loop_reply && !self.reply_tokens.is_empty() {
            return self.reply_tokens[hist.len() % self.reply_tokens.len()];
        }
        let mut matched = 0usize;
        for k in (1..=self.reply_tokens.len()).rev() {
            if hist.ends_with(&self.reply_tokens[..k]) {
                matched = k;
                break;
            }
        }
        if matched < self.reply_tokens.len() {
            self.reply_tokens[matched]
        } else {
            self.eos_token
        }
    }
}

impl ModelRunner for FlexibleRunner {
    fn kv_window(&self) -> usize {
        self.pool.window
    }

    fn kv_budget_blocks(&self) -> Option<usize> {
        if self.report_budget {
            Some(self.pool.max_dsa_blocks)
        } else {
            None
        }
    }

    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        if self.inject_alloc_err {
            self.inject_alloc_err = false;
            return Err("PagedKvPool injected allocate_seq error".to_string());
        }
        Ok(self.pool.allocate_seq(prompt_tokens)?.0)
    }

    fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        if self.inject_reserve_oom {
            self.inject_reserve_oom = false;
            return Err("PagedKvPool injected reserve_positions OOM".to_string());
        }
        self.pool.reserve_positions(seq, add_tokens)
    }

    fn rollback_reserved_positions(&mut self, seq: &mut SeqKvState, orig_len: usize) {
        self.pool.rollback_seq(seq, orig_len);
    }

    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.pool.commit_prefix(seq, full_tokens, &[]);
    }

    fn commit_prefix_dsa_only(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.pool.commit_prefix(seq, full_tokens, &[]);
    }

    fn free_seq(&mut self, seq: SeqKvState) {
        self.pool.free_seq(seq);
    }

    fn supports_compact_logits(&self) -> bool {
        self.claim_compact
    }

    fn supports_compact_logits_with_z(&self) -> bool {
        self.claim_compact_with_z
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
        if !self.single_spec || max_draft == 0 {
            return Ok(Vec::new());
        }
        let mut h = history.to_vec();
        h.push(anchor_tok);
        let t0 = if let Some(ref c) = self.constant_logits {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in c.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            best_i as i32
        } else {
            self.oracle_next(&h)
        };
        Ok(vec![DraftCandidate {
            token_id: t0,
            q_dist: vec![(t0, 1.0)],
        }])
    }

    fn finish_spec_verify(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        _accepted_row: usize,
        _all_swa_slots: &[usize],
        _rollback_from: usize,
    ) -> Result<(), String> {
        self.pool.rollback_seq(seq, new_len);
        Ok(())
    }

    fn step_batch_compact_with_z(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
        _row_margins: &[f32],
        _row_min_counts: &[usize],
        _row_sampling: &[&SamplingParams],
    ) -> Result<Vec<LogitRow>, String> {
        self.compact_calls += 1;
        let flat = self.step_batch(
            tokens,
            positions,
            tok_histories,
            seq_states,
            phys_slots,
            logit_rows,
        )?;
        let mut out = Vec::with_capacity(logit_rows.len());
        for i in 0..logit_rows.len() {
            let row = &flat[i * self.vocab..(i + 1) * self.vocab];
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (j, &v) in row.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = j;
                }
            }
            out.push(LogitRow::CompactWithZ {
                pairs: vec![(best_i, best_v)],
                sum_exp_all: 1.0,
            });
        }
        Ok(out)
    }

    fn step_batch(
        &mut self,
        _tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        _phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        self.step_calls += 1;
        self.full_calls += 1;
        if self.inject_step_err {
            self.inject_step_err = false;
            return Err("injected step_batch failure".to_string());
        }
        let row_meta: Vec<(usize, usize)> = logit_rows
            .iter()
            .map(|&bi| (seq_states[bi].swa_ring_id, positions[bi] as usize))
            .collect();
        self.decode_orders.push(row_meta);
        if logit_rows.is_empty() {
            return Ok(Vec::new());
        }
        let mut logits = vec![-10.0f32; logit_rows.len() * self.vocab];
        for (out_i, &bi) in logit_rows.iter().enumerate() {
            if let Some(ref custom) = self.constant_logits {
                logits[out_i * self.vocab..(out_i + 1) * self.vocab].copy_from_slice(custom);
            } else {
                let chosen = self.oracle_next(tok_histories[bi]);
                let cid = (chosen as usize).min(self.vocab - 1);
                logits[out_i * self.vocab + cid] = 20.0;
            }
        }
        Ok(logits)
    }
}

fn run_raii_lease_budget_dst(seed: u64, ticks: u64) -> Result<u64, SimFailure> {
    let scenario = "raii_kv_page_budget_conservation_dst";
    let mut rng = SimRng::new(seed ^ 0xB0D6_0001);
    let mut checks = 0u64;

    let zero_budget = KvPageBudget::new(0, DEFAULT_KV_PREFILL_HEADROOM_BLOCKS);
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        zero_budget.capacity_blocks() == 0
            && zero_budget.reserve(1).is_none()
            && zero_budget.reserve(0).is_some()
            && zero_budget.reserved_blocks() == 0
            && zero_budget.check_invariants().is_ok(),
        "zero-capacity KvPageBudget rejects positive leases and handles zero-block leases cleanly",
        || format!("cap={} res={}", zero_budget.capacity_blocks(), zero_budget.reserved_blocks()),
    )?;
    checks += 1;

    let total_blocks = rng.range_usize(4, 48);
    let headroom = rng.range_usize(0, 20);
    let budget = KvPageBudget::new(total_blocks, headroom);
    let expected_cap = if total_blocks > headroom {
        total_blocks - headroom
    } else {
        total_blocks
    };
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        budget.total_blocks() == total_blocks
            && budget.headroom_blocks() == headroom
            && budget.capacity_blocks() == expected_cap
            && budget.available_blocks() == expected_cap,
        "KvPageBudget applies configurable prefill headroom without collapsing small pools",
        || format!("total={total_blocks} headroom={headroom} cap={} exp={expected_cap}", budget.capacity_blocks()),
    )?;
    checks += 1;

    let mut leases: Vec<KvPageReservation> = Vec::new();
    let mut expected_reserved = 0usize;
    let mut saw_deferral = false;
    let mut saw_oversized_admit = false;

    for tick in 0..ticks {
        let op = rng.next_usize(100);
        if op < 55 {
            let prompt_toks = rng.range_usize(1, (total_blocks + 8) * KV_BLOCK_SIZE);
            let max_toks = rng.range_usize(0, 8 * KV_BLOCK_SIZE);
            let req_blocks = logical_blocks_for_request(prompt_toks, max_toks);
            let eff = req_blocks.min(expected_cap);
            match budget.reserve(req_blocks) {
                Some(lease) => {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        lease.blocks() == eff && expected_reserved + eff <= expected_cap,
                        "successful KvPageReservation matches clamped logical blocks within capacity",
                        || format!("lease={} eff={eff} exp_res={expected_reserved} cap={expected_cap}", lease.blocks()),
                    )?;
                    expected_reserved += lease.blocks();
                    if req_blocks > expected_cap {
                        saw_oversized_admit = true;
                    }
                    leases.push(lease);
                }
                None => {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        expected_reserved + eff > expected_cap,
                        "KvPageBudget rejects only when reserved + effective exceeds capacity",
                        || format!("exp_res={expected_reserved} eff={eff} cap={expected_cap}"),
                    )?;
                    saw_deferral = true;
                }
            }
        } else if !leases.is_empty() {
            let idx = rng.next_usize(leases.len());
            let dropped = leases.swap_remove(idx);
            expected_reserved -= dropped.blocks();
            drop(dropped);
        }

        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            budget.reserved_blocks() == expected_reserved
                && budget.available_blocks() == expected_cap - expected_reserved
                && budget.check_invariants().is_ok(),
            "KvPageBudget reserved/available exactness every tick",
            || format!("res={} exp={expected_reserved} avail={}", budget.reserved_blocks(), budget.available_blocks()),
        )?;
        checks += 1;
    }

    drop(leases);
    check_invariant(
        SUITE,
        scenario,
        seed,
        ticks,
        budget.reserved_blocks() == 0
            && budget.available_blocks() == expected_cap
            && budget.check_invariants().is_ok(),
        "dropping all KvPageReservations reclaims 100% of reserved budget",
        || format!("res={}", budget.reserved_blocks()),
    )?;
    if !saw_oversized_admit {
        let oversized = budget.reserve(expected_cap + 17);
        check_invariant(
            SUITE,
            scenario,
            seed,
            ticks + 1,
            oversized.as_ref().is_some_and(|l| l.blocks() == expected_cap)
                && budget.reserve(1).is_none(),
            "individually oversized request enters idle budget alone and blocks concurrent overlap",
            || format!("oversized={oversized:?} res={}", budget.reserved_blocks()),
        )?;
        drop(oversized);
        check_invariant(
            SUITE,
            scenario,
            seed,
            ticks + 2,
            budget.reserved_blocks() == 0,
            "oversized lease auto-releases on drop",
            || format!("res={}", budget.reserved_blocks()),
        )?;
    }
    let _ = saw_deferral;
    Ok(checks + 2)
}

fn run_preempt_replay_and_oom_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "preemption_to_replay_vs_solitary_oom_dst";
    let mut rng = SimRng::new(seed ^ 0x9E0E_0002);
    let mut checks = 0u64;

    let reply: Vec<i32> = (0..18).map(|i| 50 + ((seed as i32 + i * 7) & 0x7F)).collect();
    let eos = 250i32;

    let prompt_a: Vec<i32> = (0..26).map(|i| 10 + i).collect();
    let prompt_b: Vec<i32> = (0..26).map(|i| 120 + i).collect();
    let max_a = rng.range_usize(10, 14);
    let max_b = rng.range_usize(10, 14);

    let run_oracle = |prompt: &[i32], max_tok: usize, rid: u64| -> Result<Vec<i32>, SimFailure> {
        let mut sched = Scheduler::new(
            FlexibleRunner::new(256, reply.clone(), eos, 64, 4, true),
            SchedulerConfig {
                max_slots: 2,
                max_batch_tokens: 64,
                prefill_chunk_size: 64,
                interactive_batch_prefill_cap: 16,
                max_pending: DEFAULT_MAX_PENDING,
                kv_prefill_headroom_blocks: 0,
                kv_budget_blocks_override: None,
            },
            Arc::new(EngineMetrics::default()),
        );
        let (tx, rx) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        sched
            .submit(RequestSubmission {
                req_id: rid,
                priority: Priority::Interactive,
                prompt_tokens: prompt.to_vec(),
                sampling: SamplingParams {
                    max_tokens: max_tok,
                    stop_tokens: vec![eos],
                    seed: seed ^ rid,
                    ..Default::default()
                },
                tx,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "oracle submit", e))?;
        while sched.has_work() {
            sched
                .step()
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "oracle step", e))?;
        }
        Ok(rx.try_iter().filter_map(|d| d.token_id()).collect())
    };
    let oracle_a = run_oracle(&prompt_a, max_a, 1)?;
    let oracle_b = run_oracle(&prompt_b, max_b, 2)?;

    {
        let metrics = Arc::new(EngineMetrics::default());
        let mut sched = Scheduler::new(
            FlexibleRunner::new(256, reply.clone(), eos, 4, 4, false),
            SchedulerConfig {
                max_slots: 4,
                max_batch_tokens: 64,
                prefill_chunk_size: 64,
                interactive_batch_prefill_cap: 16,
                max_pending: DEFAULT_MAX_PENDING,
                kv_prefill_headroom_blocks: 0,
                kv_budget_blocks_override: None,
            },
            Arc::clone(&metrics),
        );
        let (tx_a, rx_a) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        let (tx_b, rx_b) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        sched
            .submit(RequestSubmission {
                req_id: 1,
                priority: Priority::Interactive,
                prompt_tokens: prompt_a.clone(),
                sampling: SamplingParams {
                    max_tokens: max_a,
                    stop_tokens: vec![eos],
                    seed: seed ^ 1,
                    ..Default::default()
                },
                tx: tx_a,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "submit a", e))?;
        sched
            .submit(RequestSubmission {
                req_id: 2,
                priority: Priority::Batch,
                prompt_tokens: prompt_b.clone(),
                sampling: SamplingParams {
                    max_tokens: max_b,
                    stop_tokens: vec![eos],
                    seed: seed ^ 2,
                    ..Default::default()
                },
                tx: tx_b,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "submit b", e))?;

        let mut steps = 0u64;
        while sched.has_work() {
            sched
                .step()
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, steps, "preempt step", e))?;
            steps += 1;
            check_invariant(
                SUITE,
                scenario,
                seed,
                steps,
                steps <= 256 && sched.runner.pool.check_invariants().is_ok(),
                "mid-decode preemption recovers cleanly without infinite loop or KV corruption",
                || format!("steps={steps}"),
            )?;
        }
        let deltas_a: Vec<StepDelta> = rx_a.try_iter().collect();
        let deltas_b: Vec<StepDelta> = rx_b.try_iter().collect();
        let toks_a: Vec<i32> = deltas_a.iter().filter_map(|d| d.token_id()).collect();
        let toks_b: Vec<i32> = deltas_b.iter().filter_map(|d| d.token_id()).collect();
        let prompt_len_preserved = deltas_b
            .iter()
            .all(|d| d.prompt_tokens == prompt_b.len());
        let monotonic_b = deltas_b
            .windows(2)
            .all(|w| w[1].completion_tokens == w[0].completion_tokens + 1);
        check_invariant(
            SUITE,
            scenario,
            seed,
            steps,
            metrics.kv_preemptions_total.load(Ordering::Relaxed) == 1
                && toks_a == oracle_a
                && toks_b == oracle_b
                && prompt_len_preserved
                && monotonic_b
                && sched.runner.pool.active_dsa_blocks() == 0
                && sched.runner.pool.free_swa_rings() == 4,
            "mid-decode physical KV pressure preempts Batch once (with hysteresis) and replays bit-identically to oracle",
            || {
                format!(
                    "preempts={} a_eq={} b_eq={} plen_ok={prompt_len_preserved} mono={monotonic_b}",
                    metrics.kv_preemptions_total.load(Ordering::Relaxed),
                    toks_a == oracle_a,
                    toks_b == oracle_b
                )
            },
        )?;
        checks += 2;
    }

    {
        let metrics = Arc::new(EngineMetrics::default());
        let mut sched = Scheduler::new(
            FlexibleRunner::new(256, reply.clone(), eos, 16, 4, true),
            SchedulerConfig {
                max_slots: 4,
                max_batch_tokens: 64,
                prefill_chunk_size: 64,
                interactive_batch_prefill_cap: 16,
                max_pending: DEFAULT_MAX_PENDING,
                kv_prefill_headroom_blocks: 2,
                kv_budget_blocks_override: Some(10),
            },
            Arc::clone(&metrics),
        );
        let (tx_ia, _rx_ia) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        let (tx_b, _rx_b) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        let (tx_ic, _rx_ic) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        sched
            .submit(RequestSubmission {
                req_id: 201,
                priority: Priority::Interactive,
                prompt_tokens: (0..49).collect(),
                sampling: SamplingParams {
                    max_tokens: 16,
                    stop_tokens: vec![eos],
                    ..Default::default()
                },
                tx: tx_ia,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12, "submit ia", e))?;
        sched
            .submit(RequestSubmission {
                req_id: 202,
                priority: Priority::Batch,
                prompt_tokens: (0..10).collect(),
                sampling: SamplingParams {
                    max_tokens: 10,
                    stop_tokens: vec![eos],
                    ..Default::default()
                },
                tx: tx_b,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12, "submit b", e))?;
        sched
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 13, "admit ia+b", e))?;
        sched
            .submit(RequestSubmission {
                req_id: 203,
                priority: Priority::Interactive,
                prompt_tokens: (0..33).collect(),
                sampling: SamplingParams {
                    max_tokens: 16,
                    stop_tokens: vec![eos],
                    ..Default::default()
                },
                tx: tx_ic,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 14, "submit ic", e))?;
        sched
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 14, "insufficient reclaim step 1", e))?;
        let defer_1 = metrics.kv_budget_deferrals_total.load(Ordering::Relaxed);
        sched
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 15, "insufficient reclaim step 2", e))?;
        let defer_2 = metrics.kv_budget_deferrals_total.load(Ordering::Relaxed);
        check_invariant(
            SUITE,
            scenario,
            seed,
            15,
            metrics.kv_preemptions_total.load(Ordering::Relaxed) == 0
                && sched.running_len() == 2
                && sched.pending_len() == 1
                && sched.is_pending(203)
                && !sched.is_pending(201)
                && !sched.is_pending(202)
                && defer_1 == 1
                && defer_2 == 1,
            "zero wasted preemptions when available + reclaimable Batch < Interactive need, and deferral counted once per wait",
            || {
                format!(
                    "preempts={} run={} pend={} defer1={defer_1} defer2={defer_2}",
                    metrics.kv_preemptions_total.load(Ordering::Relaxed),
                    sched.running_len(),
                    sched.pending_len()
                )
            },
        )?;
        checks += 1;
    }

    {
        let metrics = Arc::new(EngineMetrics::default());
        let mut sched = Scheduler::new(
            FlexibleRunner::new(256, reply.clone(), eos, 20, 4, true),
            SchedulerConfig {
                max_slots: 4,
                max_batch_tokens: 128,
                prefill_chunk_size: 128,
                interactive_batch_prefill_cap: 16,
                max_pending: DEFAULT_MAX_PENDING,
                kv_prefill_headroom_blocks: 2,
                kv_budget_blocks_override: Some(12),
            },
            Arc::clone(&metrics),
        );
        let (tx_ia, _rx_ia) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        let (tx_b1, _rx_b1) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        let (tx_b2, _rx_b2) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        let (tx_ic, _rx_ic) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        sched
            .submit(RequestSubmission {
                req_id: 301,
                priority: Priority::Interactive,
                prompt_tokens: (0..49).collect(),
                sampling: SamplingParams {
                    max_tokens: 16,
                    stop_tokens: vec![eos],
                    ..Default::default()
                },
                tx: tx_ia,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 16, "submit min ia", e))?;
        sched
            .submit(RequestSubmission {
                req_id: 302,
                priority: Priority::Batch,
                prompt_tokens: (0..10).collect(),
                sampling: SamplingParams {
                    max_tokens: 10,
                    stop_tokens: vec![eos],
                    ..Default::default()
                },
                tx: tx_b1,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 16, "submit min b1", e))?;
        sched
            .submit(RequestSubmission {
                req_id: 303,
                priority: Priority::Batch,
                prompt_tokens: (0..10).collect(),
                sampling: SamplingParams {
                    max_tokens: 10,
                    stop_tokens: vec![eos],
                    ..Default::default()
                },
                tx: tx_b2,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 16, "submit min b2", e))?;
        sched
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 17, "admit ia+b1+b2", e))?;
        sched
            .submit(RequestSubmission {
                req_id: 304,
                priority: Priority::Interactive,
                prompt_tokens: (0..18).collect(),
                sampling: SamplingParams {
                    max_tokens: 10,
                    stop_tokens: vec![eos],
                    ..Default::default()
                },
                tx: tx_ic,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 18, "submit min ic", e))?;
        sched
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 18, "minimal preempt step", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            18,
            metrics.kv_preemptions_total.load(Ordering::Relaxed) == 1
                && sched.running_len() == 3
                && sched.pending_len() == 1
                && sched.is_pending(303)
                && !sched.is_pending(302)
                && !sched.is_pending(304),
            "Interactive preempts ONLY newest Batch (just enough) and leaves older Batch running",
            || {
                format!(
                    "preempts={} run={} pend={}",
                    metrics.kv_preemptions_total.load(Ordering::Relaxed),
                    sched.running_len(),
                    sched.pending_len()
                )
            },
        )?;
        checks += 1;
    }

    {
        let metrics = Arc::new(EngineMetrics::default());
        let mut sched = Scheduler::new(
            FlexibleRunner::new(256, reply.clone(), eos, 8, 4, true),
            SchedulerConfig {
                max_slots: 4,
                max_batch_tokens: 64,
                prefill_chunk_size: 64,
                interactive_batch_prefill_cap: 16,
                max_pending: DEFAULT_MAX_PENDING,
                kv_prefill_headroom_blocks: 2,
                kv_budget_blocks_override: Some(6),
            },
            Arc::clone(&metrics),
        );
        let (tx_b1, rx_b1) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        let (tx_b2, rx_b2) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        sched
            .submit(RequestSubmission {
                req_id: 10,
                priority: Priority::Batch,
                prompt_tokens: prompt_b.clone(),
                sampling: SamplingParams {
                    max_tokens: max_b,
                    stop_tokens: vec![eos],
                    seed: seed ^ 10,
                    ..Default::default()
                },
                tx: tx_b1,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20, "submit b1", e))?;
        sched
            .submit(RequestSubmission {
                req_id: 11,
                priority: Priority::Batch,
                prompt_tokens: prompt_b.clone(),
                sampling: SamplingParams {
                    max_tokens: max_b,
                    stop_tokens: vec![eos],
                    seed: seed ^ 11,
                    ..Default::default()
                },
                tx: tx_b2,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20, "submit b2", e))?;

        sched
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 21, "batch admit step", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            21,
            metrics.kv_budget_deferrals_total.load(Ordering::Relaxed) >= 1
                && sched.running_len() == 1
                && sched.pending_len() == 1,
            "proactive KvPageBudget defers second Batch request when budget would overflow",
            || {
                format!(
                    "defers={} run={} pend={} res={:?}",
                    metrics.kv_budget_deferrals_total.load(Ordering::Relaxed),
                    sched.running_len(),
                    sched.pending_len(),
                    sched.kv_budget().map(|b| b.reserved_blocks())
                )
            },
        )?;

        let (tx_i, rx_i) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        sched
            .submit(RequestSubmission {
                req_id: 12,
                priority: Priority::Interactive,
                prompt_tokens: prompt_a.clone(),
                sampling: SamplingParams {
                    max_tokens: max_a,
                    stop_tokens: vec![eos],
                    seed: seed ^ 12,
                    ..Default::default()
                },
                tx: tx_i,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 22, "submit interactive", e))?;
        sched
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 22, "interactive preempt step", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            22,
            metrics.kv_preemptions_total.load(Ordering::Relaxed) >= 1,
            "Interactive arrival under KV budget pressure preempts running Batch request",
            || format!("preempts={}", metrics.kv_preemptions_total.load(Ordering::Relaxed)),
        )?;

        let mut steps = 0u64;
        let mut interactive_done_step = None;
        let mut batch1_done_step = None;
        let mut toks_i = Vec::new();
        let mut toks_b1 = Vec::new();
        let mut toks_b2 = Vec::new();
        while sched.has_work() {
            sched
                .step()
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 23 + steps, "drain budget", e))?;
            steps += 1;
            for d in rx_i.try_iter() {
                if let Some(t) = d.token_id() {
                    toks_i.push(t);
                }
                if d.is_finished() && interactive_done_step.is_none() {
                    interactive_done_step = Some(steps);
                }
            }
            for d in rx_b1.try_iter() {
                if let Some(t) = d.token_id() {
                    toks_b1.push(t);
                }
                if d.is_finished() && batch1_done_step.is_none() {
                    batch1_done_step = Some(steps);
                }
            }
            for d in rx_b2.try_iter() {
                if let Some(t) = d.token_id() {
                    toks_b2.push(t);
                }
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                23 + steps,
                steps <= 256,
                "budget preemption drain bounded",
                || format!("steps={steps}"),
            )?;
        }
        let budget_res = sched.kv_budget().map(|b| b.reserved_blocks());
        let prom = metrics.render_prometheus();
        check_invariant(
            SUITE,
            scenario,
            seed,
            300,
            toks_i == oracle_a
                && toks_b1 == oracle_b
                && toks_b2 == oracle_b
                && interactive_done_step.is_some()
                && batch1_done_step.is_some()
                && interactive_done_step < batch1_done_step
                && budget_res == Some(0)
                && sched.runner.pool.active_dsa_blocks() == 0
                && prom.contains("ti_kv_preemptions_total")
                && prom.contains("ti_kv_budget_deferrals_total")
                && prom.contains("ti_requests_cancelled_total"),
            "Interactive completes before preempted Batch, all replay bit-exact, zero lease/KV leaks, Prometheus exports counters",
            || {
                format!(
                    "i_step={interactive_done_step:?} b1_step={batch1_done_step:?} res={budget_res:?}"
                )
            },
        )?;
        checks += 3;
    }

    {
        let metrics = Arc::new(EngineMetrics::default());
        let mut sched = Scheduler::new(
            FlexibleRunner::new(256, reply.clone(), eos, 2, 2, true),
            SchedulerConfig {
                max_slots: 2,
                max_batch_tokens: 128,
                prefill_chunk_size: 128,
                interactive_batch_prefill_cap: 16,
                max_pending: DEFAULT_MAX_PENDING,
                kv_prefill_headroom_blocks: 0,
                kv_budget_blocks_override: None,
            },
            Arc::clone(&metrics),
        );
        let budget_handle = sched.kv_budget().cloned();
        let (tx_ov, rx_ov) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        sched
            .submit(RequestSubmission {
                req_id: 99,
                priority: Priority::Interactive,
                prompt_tokens: (0..64).collect(),
                sampling: SamplingParams {
                    max_tokens: 4,
                    ..Default::default()
                },
                tx: tx_ov,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 400, "submit solitary oom", e))?;
        let res = sched.step();
        let deltas: Vec<StepDelta> = rx_ov.try_iter().collect();
        check_invariant(
            SUITE,
            scenario,
            seed,
            401,
            res.is_err()
                && !sched.has_work()
                && deltas.len() == 1
                && deltas[0].finish_reason() == Some(FinishReason::Length)
                && budget_handle.as_ref().map(|b| b.reserved_blocks()) == Some(0)
                && sched.runner.pool.free_dsa_blocks() == 2
                && sched.runner.pool.free_swa_rings() == 2,
            "solitary request exceeding total pool capacity falls back to abort_request_kv_oom with zero leaks",
            || format!("res={res:?} deltas={deltas:?} budget={:?}", budget_handle.as_ref().map(|b| b.reserved_blocks())),
        )?;
        checks += 1;
    }

    {
        let mut sched = Scheduler::new(
            FlexibleRunner::new(256, reply, eos, 32, 4, true),
            SchedulerConfig {
                max_slots: 4,
                max_batch_tokens: 64,
                prefill_chunk_size: 64,
                interactive_batch_prefill_cap: 16,
                max_pending: DEFAULT_MAX_PENDING,
                kv_prefill_headroom_blocks: 4,
                kv_budget_blocks_override: None,
            },
            Arc::new(EngineMetrics::default()),
        );
        let budget_handle = sched.kv_budget().cloned();
        sched.runner.inject_alloc_err = true;
        let (tx, _rx) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        sched
            .submit(RequestSubmission {
                req_id: 500,
                priority: Priority::Interactive,
                prompt_tokens: vec![1, 2, 3, 4],
                sampling: SamplingParams {
                    max_tokens: 16,
                    ..Default::default()
                },
                tx,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 410, "submit drop test", e))?;
        sched
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 410, "alloc err step", e))?;
        let after_alloc_err = budget_handle.as_ref().map(|b| b.reserved_blocks());
        check_invariant(
            SUITE,
            scenario,
            seed,
            410,
            after_alloc_err == Some(0) && sched.running_len() == 0 && sched.pending_len() == 1,
            "allocate_seq failure drops KvPageReservation without leaking budget and leaves request pending",
            || format!("after_alloc_err={after_alloc_err:?} run={} pend={}", sched.running_len(), sched.pending_len()),
        )?;
        sched
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 411, "step drop test", e))?;
        let active_reserved = budget_handle.as_ref().map(|b| b.reserved_blocks()).unwrap_or(0);
        drop(sched);
        let after_drop = budget_handle.as_ref().map(|b| b.reserved_blocks());
        check_invariant(
            SUITE,
            scenario,
            seed,
            412,
            active_reserved > 0 && after_drop == Some(0),
            "dropping Scheduler mid-flight automatically releases all RAII KvPageReservations",
            || format!("before={active_reserved} after={after_drop:?}"),
        )?;
        checks += 2;
    }

    Ok(checks)
}

fn run_longest_first_ordering_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "longest_first_decode_ordering_dst";
    let mut rng = SimRng::new(seed ^ 0x1046_0003);
    let mut checks = 0u64;

    let reply: Vec<i32> = (0..12).map(|i| 40 + i).collect();
    let mut sched = Scheduler::new(
        FlexibleRunner::new(256, reply, 250, 128, 8, true),
        SchedulerConfig {
            max_slots: 6,
            max_batch_tokens: 512,
            prefill_chunk_size: 512,
            interactive_batch_prefill_cap: 512,
            max_pending: DEFAULT_MAX_PENDING,
            kv_prefill_headroom_blocks: 8,
            kv_budget_blocks_override: None,
        },
        Arc::new(EngineMetrics::default()),
    );

    let mut specs = vec![
        (10u64, Priority::Batch, rng.range_usize(10, 20)),
        (11u64, Priority::Batch, rng.range_usize(45, 60)),
        (12u64, Priority::Batch, 30usize),
        (13u64, Priority::Batch, 30usize),
        (20u64, Priority::Interactive, rng.range_usize(8, 16)),
        (21u64, Priority::Interactive, rng.range_usize(40, 55)),
    ];
    rng.shuffle(&mut specs);

    let mut rxs = Vec::new();
    for &(rid, prio, plen) in &specs {
        let (tx, rx) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        sched
            .submit(RequestSubmission {
                req_id: rid,
                priority: prio,
                prompt_tokens: (0..plen as i32)
                    .map(|i| 100 + (((rid as i32) * 7 + i) % 120))
                    .collect(),
                sampling: SamplingParams {
                    max_tokens: 5,
                    stop_tokens: vec![250],
                    seed: seed ^ rid,
                    ..Default::default()
                },
                tx,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "submit order req", e))?;
        rxs.push((rid, prio, plen, rx));
    }

    sched
        .step()
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "prefill step", e))?;

    let mut ring_to_meta: BTreeMap<usize, (u64, Priority, usize)> = BTreeMap::new();
    let first_batch = sched.runner.decode_orders[0].clone();
    let mut expected_init: Vec<(u64, Priority, usize)> = specs.clone();
    expected_init.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        first_batch.len() == expected_init.len(),
        "initial prefill batch includes all submitted requests",
        || format!("first_len={} exp={}", first_batch.len(), expected_init.len()),
    )?;
    for (&(ring_id, last_pos), &(rid, prio, plen)) in
        first_batch.iter().zip(expected_init.iter())
    {
        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            last_pos + 1 == plen,
            "initial prefill order follows (priority DESC, req_id ASC) when all_tokens.len()==0",
            || format!("ring={ring_id} last_pos={last_pos} rid={rid} plen={plen}"),
        )?;
        ring_to_meta.insert(ring_id, (rid, prio, plen));
    }

    for step in 2..=5u64 {
        sched
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, step, "decode step", e))?;
        let batch = &sched.runner.decode_orders[sched.runner.decode_orders.len() - 1];
        check_invariant(
            SUITE,
            scenario,
            seed,
            step,
            batch.len() == specs.len(),
            "all active decode requests launched together",
            || format!("batch_len={} expected={}", batch.len(), specs.len()),
        )?;

        let mut prev_key: Option<(Priority, usize, u64)> = None;
        for &(ring_id, pos) in batch {
            let &(rid, prio, _) = ring_to_meta.get(&ring_id).ok_or_else(|| {
                SimFailure::new(
                    SUITE,
                    scenario,
                    seed,
                    step,
                    "ring_id mapped",
                    format!("unmapped ring_id={ring_id}"),
                )
            })?;
            let cur_key = (prio, pos, rid);
            if let Some((pp, plen, prid)) = prev_key {
                let ordered = pp > prio
                    || (pp == prio && (plen > pos || (plen == pos && prid < rid)));
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    step,
                    ordered,
                    "decode rows ordered by (priority DESC, all_tokens.len() DESC, req_id ASC)",
                    || format!("prev={prev_key:?} cur={cur_key:?} batch={batch:?}"),
                )?;
            }
            prev_key = Some(cur_key);
        }
        checks += 1;
    }

    while sched.has_work() {
        sched
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "drain order", e))?;
    }
    for (_, _, _, rx) in rxs {
        let cnt = rx.try_iter().filter(|d| d.token_id().is_some()).count();
        check_invariant(
            SUITE,
            scenario,
            seed,
            11,
            cnt == 5,
            "every ordered request emits exact max_tokens",
            || format!("cnt={cnt}"),
        )?;
    }
    Ok(checks + 1)
}

fn run_immediate_cancel_request_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "immediate_cancel_request_all_phases_dst";
    let mut rng = SimRng::new(seed ^ 0xCA4C_0004);
    let mut checks = 0u64;

    let reply: Vec<i32> = (0..20).map(|i| 30 + i).collect();
    let eos = 250i32;
    let metrics = Arc::new(EngineMetrics::default());
    let progress = Arc::new(AtomicPromptProgressTable::new());
    let mut sched = Scheduler::new(
        FlexibleRunner::new(256, reply, eos, 32, 4, true),
        SchedulerConfig {
            max_slots: 2,
            max_batch_tokens: 64,
            prefill_chunk_size: 16,
            interactive_batch_prefill_cap: 16,
            max_pending: DEFAULT_MAX_PENDING,
            kv_prefill_headroom_blocks: 4,
            kv_budget_blocks_override: None,
        },
        Arc::clone(&metrics),
    );
    sched.set_progress_tracker(Arc::clone(&progress));
    let budget = sched.kv_budget().cloned();

    let (tx_pend, rx_pend) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
    sched
        .submit(RequestSubmission {
            req_id: 1,
            priority: Priority::Batch,
            prompt_tokens: vec![1, 2, 3, 4],
            sampling: SamplingParams {
                max_tokens: 4,
                ..Default::default()
            },
            tx: tx_pend,
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "submit pending", e))?;
    let was_pending = sched.is_pending(1);
    let c1 = sched.cancel_request(1);
    let c1_dup = sched.cancel_request(1);
    let pend_deltas: Vec<StepDelta> = rx_pend.try_iter().collect();
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        was_pending
            && !sched.is_pending(1)
            && c1
            && !c1_dup
            && !sched.has_work()
            && pend_deltas.len() == 1
            && pend_deltas[0].finish_reason() == Some(FinishReason::Cancelled)
            && metrics.requests_cancelled_total.load(Ordering::Relaxed) == 1,
        "cancel_request immediately cancels pending request and is idempotent",
        || format!("was_pend={was_pending} c1={c1} dup={c1_dup} deltas={pend_deltas:?}"),
    )?;
    checks += 1;

    let prefix_len = (rng.range_usize(3, 5)) * KV_BLOCK_SIZE + 5;
    let shared_prompt: Vec<i32> = (0..prefix_len as i32).map(|i| 100 + i).collect();
    let (tx_pf, rx_pf) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
    sched
        .submit(RequestSubmission {
            req_id: 2,
            priority: Priority::Interactive,
            prompt_tokens: shared_prompt.clone(),
            sampling: SamplingParams {
                max_tokens: 6,
                ..Default::default()
            },
            tx: tx_pf,
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "submit mid-prefill", e))?;
    sched
        .step()
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "prefill chunk 1", e))?;
    let prog_mid = progress.get(2);
    let res_mid = budget.as_ref().map(|b| b.reserved_blocks()).unwrap_or(0);
    let c2 = sched.cancel_request(2);
    let pf_deltas: Vec<StepDelta> = rx_pf.try_iter().collect();
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        prog_mid.is_some()
            && res_mid > 0
            && c2
            && !sched.has_work()
            && progress.get(2).is_none()
            && budget.as_ref().map(|b| b.reserved_blocks()) == Some(0)
            && sched.runner.pool.active_dsa_blocks() == 0
            && sched.runner.pool.free_swa_rings() == 4
            && sched.runner.pool.radix.num_cached_blocks() >= 1
            && pf_deltas.len() == 1
            && pf_deltas[0].finish_reason() == Some(FinishReason::Cancelled),
        "mid-prefill cancel_request commits safe full blocks, frees KV & lease, clears progress, stops prefill",
        || {
            format!(
                "c2={c2} prog={:?} res={:?} cached={} deltas={pf_deltas:?}",
                progress.get(2),
                budget.as_ref().map(|b| b.reserved_blocks()),
                sched.runner.pool.radix.num_cached_blocks(),
            )
        },
    )?;
    checks += 1;

    let (tx_hit, rx_hit) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
    sched
        .submit(RequestSubmission {
            req_id: 3,
            priority: Priority::Interactive,
            prompt_tokens: shared_prompt,
            sampling: SamplingParams {
                max_tokens: 5,
                ..Default::default()
            },
            tx: tx_hit,
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "submit cache hit", e))?;
    let mut got_first_token = false;
    while !got_first_token && sched.has_work() {
        sched
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "step to decode", e))?;
        for d in rx_hit.try_iter() {
            check_invariant(
                SUITE,
                scenario,
                seed,
                5,
                d.cached_tokens >= KV_BLOCK_SIZE,
                "follow-up prompt reuses full prefix blocks committed by mid-prefill cancel_request",
                || format!("cached_tokens={}", d.cached_tokens),
            )?;
            if d.token_id().is_some() {
                got_first_token = true;
            }
        }
    }
    let c3 = sched.cancel_request(3);
    let dec_deltas: Vec<StepDelta> = rx_hit.try_iter().collect();
    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        got_first_token
            && c3
            && !sched.has_work()
            && budget.as_ref().map(|b| b.reserved_blocks()) == Some(0)
            && sched.runner.pool.active_dsa_blocks() == 0
            && sched.runner.pool.free_swa_rings() == 4
            && dec_deltas.last().and_then(|d| d.finish_reason()) == Some(FinishReason::Cancelled)
            && metrics.requests_cancelled_total.load(Ordering::Relaxed) == 3,
        "mid-decode cancel_request immediately stops generation and releases KV & budget",
        || format!("c3={c3} deltas={dec_deltas:?}"),
    )?;
    checks += 1;

    let tg = ThinkGuardConfig {
        think_open_id: Some(200),
        think_close_id: Some(201),
        wrap_tokens: vec![210, 211, 212, 213, 214, 215, 201],
        wrap_frac: DEFAULT_THINK_WRAP_FRAC,
        enable_loop_break: true,
    };
    let mut inj_runner =
        FlexibleRunner::new(256, vec![31, 32, 33, 34, 35, 36, 37, 38], eos, 32, 4, true);
    inj_runner.loop_reply = true;
    let mut inj_sched = Scheduler::new(
        inj_runner,
        SchedulerConfig {
            max_slots: 2,
            max_batch_tokens: 16,
            prefill_chunk_size: 2,
            interactive_batch_prefill_cap: 2,
            max_pending: DEFAULT_MAX_PENDING,
            kv_prefill_headroom_blocks: 4,
            kv_budget_blocks_override: None,
        },
        Arc::clone(&metrics),
    )
    .with_think_guard(tg);
    let inj_budget = inj_sched.kv_budget().cloned();
    let (tx_inj, rx_inj) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
    inj_sched
        .submit(RequestSubmission {
            req_id: 4,
            priority: Priority::Interactive,
            prompt_tokens: vec![1, 2, 200, 198],
            sampling: SamplingParams {
                max_tokens: 128,
                stop_tokens: vec![eos],
                ..Default::default()
            },
            tx: tx_inj,
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 7, "submit inject", e))?;
    let mut saw_loop_break = false;
    for _ in 0..80 {
        inj_sched
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "step inject", e))?;
        if metrics.think_loop_broken_total.load(Ordering::Relaxed) > 0 {
            saw_loop_break = true;
            break;
        }
    }
    let c4 = inj_sched.cancel_request(4);
    let inj_deltas: Vec<StepDelta> = rx_inj.try_iter().collect();
    check_invariant(
        SUITE,
        scenario,
        seed,
        9,
        saw_loop_break
            && c4
            && !inj_sched.has_work()
            && inj_budget.as_ref().map(|b| b.reserved_blocks()) == Some(0)
            && inj_sched.runner.pool.active_dsa_blocks() == 0
            && inj_deltas.last().and_then(|d| d.finish_reason()) == Some(FinishReason::Cancelled)
            && !inj_sched.cancel_request(9999),
        "mid-inject cancel_request frees KV & lease cleanly and unknown req_id returns false",
        || format!("loop_break={saw_loop_break} c4={c4}"),
    )?;
    checks += 1;

    Ok(checks)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InfireBmcAction {
    SubmitInteractiveShort,
    SubmitInteractiveOversized,
    SubmitBatch,
    StepNormal,
    StepInjectOom,
    StepInjectBatchErr,
    CancelOldest,
    CancelNewest,
}

const INFIRE_BMC_ACTIONS: &[InfireBmcAction] = &[
    InfireBmcAction::SubmitInteractiveShort,
    InfireBmcAction::SubmitInteractiveOversized,
    InfireBmcAction::SubmitBatch,
    InfireBmcAction::StepNormal,
    InfireBmcAction::StepInjectOom,
    InfireBmcAction::StepInjectBatchErr,
    InfireBmcAction::CancelOldest,
    InfireBmcAction::CancelNewest,
];

struct InfireBmcTrack {
    req_id: u64,
    rx: Receiver<StepDelta>,
    max_tokens: usize,
    prev_completion: usize,
    emitted: usize,
    finish_count: usize,
    finish_reason: Option<FinishReason>,
    cancelled: bool,
}

type InfireBmcKey = (
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    Vec<(usize, usize, bool, u8)>,
);

struct InfireBmcWorld {
    sched: Scheduler<FlexibleRunner>,
    metrics: Arc<EngineMetrics>,
    next_id: u64,
    tracks: Vec<InfireBmcTrack>,
    solitary_ooms: u64,
    step_errs: u64,
}

impl InfireBmcWorld {
    fn new() -> Self {
        let metrics = Arc::new(EngineMetrics::default());
        let cfg = SchedulerConfig {
            max_slots: 3,
            max_batch_tokens: 16,
            prefill_chunk_size: 16,
            interactive_batch_prefill_cap: 4,
            max_pending: 3,
            kv_prefill_headroom_blocks: 2,
            kv_budget_blocks_override: Some(6),
        };
        let runner = FlexibleRunner::new(32, vec![1, 2, 3, 4, 5], 31, 4, 3, true);
        Self {
            sched: Scheduler::new(runner, cfg, Arc::clone(&metrics)),
            metrics,
            next_id: 1,
            tracks: Vec::new(),
            solitary_ooms: 0,
            step_errs: 0,
        }
    }

    fn drain_and_verify(&mut self, step: u64) -> Result<(), SimFailure> {
        let scenario = "bmc_infire_sched_kv";
        for tr in &mut self.tracks {
            for d in tr.rx.try_iter() {
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    tr.finish_count == 0
                        && d.completion_tokens >= tr.prev_completion
                        && d.completion_tokens <= tr.max_tokens,
                    "monotonic completion_tokens and zero deltas after terminal FinishReason",
                    || format!("req={} prev={} cur={} fin={}", tr.req_id, tr.prev_completion, d.completion_tokens, tr.finish_count),
                )?;
                tr.prev_completion = d.completion_tokens;
                if d.token_id().is_some() {
                    tr.emitted += 1;
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        step,
                        tr.emitted <= tr.max_tokens,
                        "emitted tokens never exceed max_tokens",
                        || format!("req={} emitted={} max={}", tr.req_id, tr.emitted, tr.max_tokens),
                    )?;
                }
                if let Some(fr) = d.finish_reason() {
                    tr.finish_count += 1;
                    tr.finish_reason = Some(fr);
                }
            }
        }
        self.sched
            .runner
            .pool
            .check_invariants()
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "pool invariants", e))?;
        let budget = self.sched.kv_budget().ok_or_else(|| {
            SimFailure::new(SUITE, scenario, 0, step, "budget present", "missing budget")
        })?;
        budget
            .check_invariants()
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "budget invariants", e))?;
        let run = self.sched.running_len();
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            run <= 3
                && self.metrics.requests_active.load(Ordering::Relaxed) == run as u64
                && (run > 0 || budget.reserved_blocks() == 0),
            "requests_active tracks running_len and zero budget reserved when running is empty",
            || format!("run={run} active_m={} res={}", self.metrics.requests_active.load(Ordering::Relaxed), budget.reserved_blocks()),
        )?;
        if !self.sched.has_work() {
            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                budget.reserved_blocks() == 0
                    && self.sched.runner.pool.active_dsa_blocks() == 0
                    && self.sched.runner.pool.free_swa_rings() == 3,
                "idle scheduler leaks zero leases, zero DSA blocks, and zero SWA rings",
                || format!("res={} act={} swa={}", budget.reserved_blocks(), self.sched.runner.pool.active_dsa_blocks(), self.sched.runner.pool.free_swa_rings()),
            )?;
            for tr in &self.tracks {
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    tr.finish_count == 1
                        && (!tr.cancelled || tr.finish_reason == Some(FinishReason::Cancelled)),
                    "every tracked request finishes exactly once with matching terminal reason",
                    || format!("req={} cancelled={} fin={} fr={:?}", tr.req_id, tr.cancelled, tr.finish_count, tr.finish_reason),
                )?;
            }
        }
        Ok(())
    }

    fn apply(&mut self, act: InfireBmcAction, step: u64) -> Result<bool, SimFailure> {
        match act {
            InfireBmcAction::SubmitInteractiveShort
            | InfireBmcAction::SubmitInteractiveOversized
            | InfireBmcAction::SubmitBatch => {
                if self.tracks.len() >= 4 {
                    return Ok(false);
                }
                let (prio, prompt, max_tokens) = match act {
                    InfireBmcAction::SubmitInteractiveShort => {
                        (Priority::Interactive, vec![10, 11, 12], 3)
                    }
                    InfireBmcAction::SubmitInteractiveOversized => (
                        Priority::Interactive,
                        (0..(5 * KV_BLOCK_SIZE) as i32).collect(),
                        2,
                    ),
                    _ => (Priority::Batch, (0..18).collect(), 3),
                };
                let (tx, rx) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
                let rid = self.next_id;
                match self.sched.submit(RequestSubmission {
                    req_id: rid,
                    priority: prio,
                    prompt_tokens: prompt,
                    sampling: SamplingParams {
                        max_tokens,
                        stop_tokens: vec![31],
                        ..Default::default()
                    },
                    tx,
                }) {
                    Ok(()) => {
                        self.next_id += 1;
                        self.tracks.push(InfireBmcTrack {
                            req_id: rid,
                            rx,
                            max_tokens,
                            prev_completion: 0,
                            emitted: 0,
                            finish_count: 0,
                            finish_reason: None,
                            cancelled: false,
                        });
                        self.drain_and_verify(step)?;
                        Ok(true)
                    }
                    Err(_) => {
                        self.drain_and_verify(step)?;
                        Ok(false)
                    }
                }
            }
            InfireBmcAction::StepNormal
            | InfireBmcAction::StepInjectOom
            | InfireBmcAction::StepInjectBatchErr => {
                if !self.sched.has_work() {
                    return Ok(false);
                }
                self.sched.runner.inject_reserve_oom = act == InfireBmcAction::StepInjectOom;
                self.sched.runner.inject_step_err = act == InfireBmcAction::StepInjectBatchErr;
                let res = self.sched.step();
                if let Err(ref e) = res {
                    if e.contains("PagedKvPool") {
                        self.solitary_ooms += 1;
                    } else {
                        self.step_errs += 1;
                    }
                }
                self.sched.runner.inject_reserve_oom = false;
                self.sched.runner.inject_step_err = false;
                self.drain_and_verify(step)?;
                Ok(true)
            }
            InfireBmcAction::CancelOldest | InfireBmcAction::CancelNewest => {
                let idx = if act == InfireBmcAction::CancelOldest {
                    self.tracks
                        .iter()
                        .position(|t| !t.cancelled && t.finish_count == 0)
                } else {
                    self.tracks
                        .iter()
                        .rposition(|t| !t.cancelled && t.finish_count == 0)
                };
                let Some(idx) = idx else {
                    return Ok(false);
                };
                let rid = self.tracks[idx].req_id;
                let ok = self.sched.cancel_request(rid);
                check_invariant(
                    SUITE,
                    "bmc_infire_sched_kv",
                    0,
                    step,
                    ok,
                    "cancel_request returns true for live unfinished request",
                    || format!("req_id={rid}"),
                )?;
                self.tracks[idx].cancelled = true;
                self.drain_and_verify(step)?;
                Ok(true)
            }
        }
    }

    fn drain_to_idle(&mut self, step: u64) -> Result<(), SimFailure> {
        self.sched.runner.inject_reserve_oom = false;
        self.sched.runner.inject_step_err = false;
        let mut guard = 0usize;
        while self.sched.has_work() {
            let _ = self.sched.step();
            self.drain_and_verify(step)?;
            guard += 1;
            check_invariant(
                SUITE,
                "bmc_infire_sched_kv",
                0,
                step,
                guard <= 48,
                "every reachable scheduler state drains to idle without preemption livelock",
                || format!("guard={guard} run={} pend={}", self.sched.running_len(), self.sched.pending_len()),
            )?;
        }
        self.drain_and_verify(step)
    }

    fn state_key(&self) -> InfireBmcKey {
        let pool = &self.sched.runner.pool;
        let res = self
            .sched
            .kv_budget()
            .map(|b| b.reserved_blocks())
            .unwrap_or(0);
        let mut live: Vec<(usize, usize, bool, u8)> = self
            .tracks
            .iter()
            .filter(|t| t.finish_count == 0)
            .map(|t| {
                let code = match t.finish_reason {
                    None => 0,
                    Some(FinishReason::Stop) => 1,
                    Some(FinishReason::Length) => 2,
                    Some(FinishReason::Cancelled) => 3,
                };
                (t.prev_completion, t.max_tokens, t.cancelled, code)
            })
            .collect();
        live.sort_unstable();
        (
            self.sched.running_len(),
            self.sched.pending_len(),
            res,
            pool.active_dsa_blocks(),
            pool.free_swa_rings(),
            pool.cached_idle_dsa_blocks(),
            live,
        )
    }
}

fn run_bmc_infire_sched_kv() -> Result<(), SimFailure> {
    let scenario = "bmc_infire_sched_kv";
    let max_depth = if cfg!(miri) { 3usize } else { 5usize };
    let max_states = if cfg!(miri) { 64usize } else { 280usize };
    let mut visited: BTreeSet<InfireBmcKey> = BTreeSet::new();
    let mut queue: VecDeque<Vec<InfireBmcAction>> = VecDeque::new();
    let mut init = InfireBmcWorld::new();
    init.drain_and_verify(0)?;
    visited.insert(init.state_key());
    queue.push_back(Vec::new());

    let mut transitions = 0u64;
    let mut total_preempts = 0u64;
    let mut total_deferrals = 0u64;
    let mut total_cancels = 0u64;
    let mut total_solitary_ooms = 0u64;
    let mut total_step_errs = 0u64;

    while let Some(trace) = queue.pop_front() {
        if trace.len() >= max_depth {
            continue;
        }
        for &act in INFIRE_BMC_ACTIONS {
            let mut w = InfireBmcWorld::new();
            for &prev in &trace {
                let _ = w.apply(prev, transitions)?;
            }
            let pre_p = w.metrics.kv_preemptions_total.load(Ordering::Relaxed);
            let pre_d = w.metrics.kv_budget_deferrals_total.load(Ordering::Relaxed);
            let pre_c = w.metrics.requests_cancelled_total.load(Ordering::Relaxed);
            let pre_o = w.solitary_ooms;
            let pre_e = w.step_errs;

            let changed = w.apply(act, transitions)?;
            transitions += 1;
            total_preempts += w.metrics.kv_preemptions_total.load(Ordering::Relaxed) - pre_p;
            total_deferrals += w.metrics.kv_budget_deferrals_total.load(Ordering::Relaxed) - pre_d;
            total_cancels += w.metrics.requests_cancelled_total.load(Ordering::Relaxed) - pre_c;
            total_solitary_ooms += w.solitary_ooms - pre_o;
            total_step_errs += w.step_errs - pre_e;

            if !changed {
                continue;
            }
            let key = w.state_key();
            if visited.len() < max_states && visited.insert(key) {
                let mut next_trace = Vec::with_capacity(trace.len() + 1);
                next_trace.extend_from_slice(&trace);
                next_trace.push(act);
                queue.push_back(next_trace);
                w.drain_to_idle(transitions)?;
            }
        }
    }

    let min_states = if cfg!(miri) { 12 } else { 40 };
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        visited.len() >= min_states
            && total_preempts > 0
            && total_deferrals > 0
            && total_cancels > 0
            && total_solitary_ooms > 0
            && total_step_errs > 0,
        "exhaustive BMC covered preemptions, budget deferrals, immediate cancels, solitary OOMs, and step rollbacks",
        || {
            format!(
                "states={} trans={transitions} preempt={total_preempts} defer={total_deferrals} cancel={total_cancels} oom={total_solitary_ooms} err={total_step_errs}",
                visited.len()
            )
        },
    )?;
    Ok(())
}

fn oracle_penalized_logits_split_f64(
    logits: &[f32],
    prompt: &[i32],
    generated: &[i32],
    rep: f64,
    pres: f64,
    freq: f64,
) -> Vec<f64> {
    let mut total_counts: BTreeMap<usize, u32> = BTreeMap::new();
    let mut gen_counts: BTreeMap<usize, u32> = BTreeMap::new();
    for &t in prompt {
        if t >= 0 {
            let entry = total_counts.entry(t as usize).or_insert(0);
            *entry = entry.saturating_add(1);
        }
    }
    for &t in generated {
        if t >= 0 {
            let te = total_counts.entry(t as usize).or_insert(0);
            *te = te.saturating_add(1);
            let ge = gen_counts.entry(t as usize).or_insert(0);
            *ge = ge.saturating_add(1);
        }
    }
    logits
        .iter()
        .enumerate()
        .map(|(i, &raw)| {
            let mut v = raw as f64;
            let total = total_counts.get(&i).copied().unwrap_or(0);
            let gen = gen_counts.get(&i).copied().unwrap_or(0);
            if (total > 0 || gen > 0) && v.is_finite() {
                if total > 0 && rep.is_finite() && rep > 0.0 && rep != 1.0 {
                    if v <= 0.0 {
                        v *= rep;
                    } else {
                        v /= rep;
                    }
                }
                if gen > 0 {
                    if freq.is_finite() && freq != 0.0 {
                        v -= (gen as f64) * freq;
                    }
                    if pres.is_finite() && pres != 0.0 {
                        v -= pres;
                    }
                }
            }
            v
        })
        .collect()
}

fn oracle_penalized_logits_f64(
    logits: &[f32],
    history: &[i32],
    rep: f64,
    pres: f64,
    freq: f64,
) -> Vec<f64> {
    oracle_penalized_logits_split_f64(logits, &[], history, rep, pres, freq)
}

fn oracle_target_probs_f64(
    penalized: &[f64],
    temperature: f32,
    top_k: usize,
    top_p: f32,
) -> Vec<(usize, f64)> {
    if penalized.is_empty() {
        return Vec::new();
    }
    let inv_t = 1.0f64 / (temperature.max(1e-5) as f64);
    let mut cands: Vec<(usize, f64)> = penalized.iter().copied().enumerate().collect();
    cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if top_k > 0 && top_k < cands.len() {
        cands.truncate(top_k);
    } else {
        let max_l = cands[0].1;
        let cutoff = max_l - 25.0 / inv_t;
        cands.retain(|&(_, v)| v >= cutoff);
        if cands.is_empty() {
            cands.push((0, penalized[0]));
        }
    }
    let max_l = cands[0].1;
    let mut probs: Vec<(usize, f64)> = cands
        .iter()
        .map(|&(id, lg)| (id, ((lg - max_l) * inv_t).exp()))
        .collect();
    let psum: f64 = probs.iter().map(|&(_, p)| p).sum();
    if psum <= 0.0 {
        return vec![(cands[0].0, 1.0)];
    }
    let tp = top_p.clamp(1e-6, 1.0) as f64;
    let mut cum = 0.0f64;
    let mut keep = probs.len();
    for (idx, &(_, p)) in probs.iter().enumerate() {
        cum += p / psum;
        if cum >= tp {
            keep = idx + 1;
            break;
        }
    }
    probs.truncate(keep);
    let sub_sum: f64 = probs.iter().map(|&(_, p)| p).sum();
    if sub_sum > 0.0 {
        for x in &mut probs {
            x.1 /= sub_sum;
        }
    }
    probs
}

fn run_penalty_f64_diff_seed(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "sampling_penalties_f64_diff_oracle";
    let mut rng = SimRng::new(seed ^ 0xD1FF_0005);
    let mut checks = 0u64;

    let vocab = rng.range_usize(16, 48);
    let logits: Vec<f32> = (0..vocab).map(|_| rng.signed_f32(6.0)).collect();
    let hist_len = rng.range_usize(4, 24);
    let mut history: Vec<i32> = (0..hist_len)
        .map(|_| rng.range_i32(0, (vocab as i32) - 1))
        .collect();
    history.push(-1);
    history.push((vocab + 5) as i32);

    let neutral = SamplingParams {
        temperature: 0.8,
        top_p: 0.9,
        top_k: 8,
        seed,
        ..Default::default()
    };
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        !neutral.has_penalties(),
        "default penalties (1.0/0.0/0.0) report has_penalties() == false",
        || format!("neutral={neutral:?}"),
    )?;
    let mut r1 = seed ^ 0x1111;
    let mut r2 = seed ^ 0x1111;
    let base_s = sample_token_with_entropy(&logits, &neutral, &mut r1);
    let hist_s = sample_token_with_entropy_and_history(&logits, &history, &neutral, &mut r2);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        base_s == hist_s && r1 == r2,
        "neutral penalties match baseline sample_token_with_entropy bit-identically",
        || format!("base={base_s:?} hist={hist_s:?}"),
    )?;
    checks += 2;

    let penalty_cases = [
        (1.35f32, 0.0f32, 0.0f32),
        (0.80f32, 0.0f32, 0.0f32),
        (1.0f32, 0.75f32, 0.0f32),
        (1.0f32, 0.0f32, 0.45f32),
        (1.25f32, 0.6f32, 0.35f32),
        (1.15f32, -0.5f32, -0.25f32),
    ];

    for (ci, &(rep, pres, freq)) in penalty_cases.iter().enumerate() {
        let params = SamplingParams {
            temperature: 0.6 + rng.next_f32() * 0.9,
            top_p: if ci % 2 == 0 { 0.95 } else { 1.0 },
            top_k: if ci % 3 == 0 { 8 } else { 0 },
            max_tokens: 1,
            seed: seed ^ (ci as u64),
            stop_tokens: Vec::new(),
            repetition_penalty: rep,
            presence_penalty: pres,
            frequency_penalty: freq,
            ..Default::default()
        };
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + ci as u64,
            params.has_penalties(),
            "non-neutral penalty tuple reports has_penalties() == true",
            || format!("params={params:?}"),
        )?;

        let ref_logits =
            oracle_penalized_logits_f64(&logits, &history, rep as f64, pres as f64, freq as f64);
        let mut got_logits = logits.clone();
        apply_sampling_penalties(&mut got_logits, &history, &params);
        for i in 0..vocab {
            check_close_f64(
                SUITE,
                scenario,
                seed,
                10 + ci as u64,
                "apply_sampling_penalties vs pure-f64 oracle",
                got_logits[i] as f64,
                ref_logits[i],
                1e-5,
                1e-5,
            )?;
        }

        let mut compact: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        apply_sampling_penalties_compact(&mut compact, &history, &params);
        for &(id, v) in &compact {
            check_close_f64(
                SUITE,
                scenario,
                seed,
                10 + ci as u64,
                "apply_sampling_penalties_compact vs full",
                v as f64,
                got_logits[id] as f64,
                1e-6,
                1e-6,
            )?;
        }

        let mut greedy_p = params.clone();
        greedy_p.temperature = 0.0;
        let mut rg = seed ^ 0x77;
        let got_greedy = sample_token_with_history(&logits, &history, &greedy_p, &mut rg);
        let mut exp_greedy = 0usize;
        let mut exp_best = f64::NEG_INFINITY;
        for (i, &v) in ref_logits.iter().enumerate() {
            if v > exp_best {
                exp_best = v;
                exp_greedy = i;
            }
        }
        let best_diff = (ref_logits[got_greedy as usize] - exp_best).abs();
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + ci as u64,
            got_greedy as usize == exp_greedy || best_diff < 1e-5,
            "greedy penalized argmax matches independent pure-f64 oracle",
            || format!("got={got_greedy} exp={exp_greedy} diff={best_diff}"),
        )?;

        let got_probs = compute_target_probs_with_history(&logits, &history, &params);
        let ref_probs =
            oracle_target_probs_f64(&ref_logits, params.temperature, params.top_k, params.top_p);
        let got_sum: f64 = got_probs.iter().map(|&(_, p)| p).sum();
        check_close_f64(
            SUITE,
            scenario,
            seed,
            10 + ci as u64,
            "penalized target probs sum to 1",
            got_sum,
            1.0,
            1e-6,
            1e-6,
        )?;
        for &(id, rp) in &ref_probs {
            let gp = got_probs
                .iter()
                .find(|&&(gid, _)| gid == id)
                .map(|&(_, p)| p)
                .unwrap_or(0.0);
            if rp > 1e-3 {
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    10 + ci as u64,
                    "compute_target_probs_with_history vs pure-f64 oracle",
                    gp,
                    rp,
                    2e-4,
                    2e-3,
                )?;
            }
        }

        let full_compact: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        let raw_max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let inv_t = 1.0f32 / params.temperature.max(1e-5);
        let raw_z: f64 = logits
            .iter()
            .map(|&v| (((v - raw_max) * inv_t) as f64).exp())
            .sum();
        let got_cz =
            compute_target_probs_compact_with_z_and_history(&full_compact, &history, &params, raw_z);
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + ci as u64,
            got_cz.len() == got_probs.len(),
            "CompactWithZ penalized distribution matches full-vocab support",
            || format!("cz_len={} full_len={}", got_cz.len(), got_probs.len()),
        )?;
        for ((id_a, p_a), (id_b, p_b)) in got_cz.iter().zip(got_probs.iter()) {
            check_invariant(
                SUITE,
                scenario,
                seed,
                10 + ci as u64,
                id_a == id_b,
                "CompactWithZ penalized token ranking matches full vocab",
                || format!("id_a={id_a} id_b={id_b}"),
            )?;
            check_close_f64(
                SUITE,
                scenario,
                seed,
                10 + ci as u64,
                "CompactWithZ penalized probability matches full vocab",
                *p_a,
                *p_b,
                1e-6,
                1e-6,
            )?;
        }

        let mut rc1 = seed ^ 0x5555;
        let mut rc2 = seed ^ 0x5555;
        let s_full = sample_token_with_entropy_and_history(&logits, &history, &params, &mut rc1);
        let s_cz = sample_token_compact_with_entropy_and_history(
            &full_compact,
            &history,
            &params,
            raw_z,
            &mut rc2,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + ci as u64,
            s_full.0 == s_cz.0,
            "CompactWithZ penalized sampling matches full-vocab sampling",
            || format!("full={s_full:?} cz={s_cz:?}"),
        )?;

        checks += 4;
    }

    let prompt_only_len = rng.range_usize(4, 16);
    let mut prompt_part: Vec<i32> = (0..prompt_only_len)
        .map(|_| rng.range_i32(0, (vocab as i32) - 1))
        .collect();
    prompt_part.push(-2);
    let gen_only_len = rng.range_usize(3, 14);
    let mut gen_part: Vec<i32> = (0..gen_only_len)
        .map(|_| rng.range_i32(0, (vocab as i32) - 1))
        .collect();
    gen_part.push((vocab + 3) as i32);

    let pres_only_params = SamplingParams {
        temperature: 0.7,
        top_p: 0.95,
        repetition_penalty: 1.0,
        presence_penalty: 1.5,
        frequency_penalty: 1.25,
        ..Default::default()
    };
    let pres_only_tracker = PenaltyTracker::new(&pres_only_params, &prompt_part);
    let mut prompt_only_logits = logits.clone();
    apply_sampling_penalties_split(&mut prompt_only_logits, &prompt_part, &[], &pres_only_params);
    check_invariant(
        SUITE,
        scenario,
        seed,
        90,
        pres_only_tracker.is_empty() && prompt_only_logits == logits,
        "presence/frequency without repetition_penalty never scan or penalize prompt-only tokens",
        || format!("tracker_len={}", pres_only_tracker.len()),
    )?;

    for (ci, &(rep, pres, freq)) in penalty_cases.iter().enumerate() {
        let params = SamplingParams {
            temperature: 0.65 + rng.next_f32() * 0.7,
            top_p: if ci % 2 == 0 { 0.9 } else { 1.0 },
            top_k: if ci % 3 == 0 { 6 } else { 0 },
            max_tokens: 1,
            seed: seed ^ (ci as u64) ^ 0xA5A5,
            stop_tokens: Vec::new(),
            repetition_penalty: rep,
            presence_penalty: pres,
            frequency_penalty: freq,
            ..Default::default()
        };
        let split_at = gen_part.len() / 2;
        let base_gen = &gen_part[..split_at];
        let extra_gen = &gen_part[split_at..];
        let tracker = PenaltyTracker::from_split(&params, &prompt_part, base_gen);

        let ref_split = oracle_penalized_logits_split_f64(
            &logits,
            &prompt_part,
            &gen_part,
            rep as f64,
            pres as f64,
            freq as f64,
        );
        let mut got_split = logits.clone();
        apply_sampling_penalties_split(&mut got_split, &prompt_part, &gen_part, &params);
        let mut got_compact_split: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        apply_sampling_penalties_compact_split(
            &mut got_compact_split,
            &prompt_part,
            &gen_part,
            &params,
        );
        for i in 0..vocab {
            check_close_f64(
                SUITE,
                scenario,
                seed,
                91 + ci as u64,
                "split apply_sampling_penalties vs pure-f64 split oracle",
                got_split[i] as f64,
                ref_split[i],
                1e-5,
                1e-5,
            )?;
            check_close_f64(
                SUITE,
                scenario,
                seed,
                91 + ci as u64,
                "split compact penalties vs split full",
                got_compact_split[i].1 as f64,
                got_split[i] as f64,
                1e-6,
                1e-6,
            )?;
        }

        let probs_split =
            compute_target_probs_with_split_history(&logits, &prompt_part, &gen_part, &params);
        let probs_tracker =
            compute_target_probs_with_tracker(&logits, &tracker, extra_gen, &params);
        let ref_probs_split =
            oracle_target_probs_f64(&ref_split, params.temperature, params.top_k, params.top_p);
        check_invariant(
            SUITE,
            scenario,
            seed,
            91 + ci as u64,
            probs_split.len() == probs_tracker.len(),
            "incremental PenaltyTracker + extra_gen matches full split history support",
            || format!("split={} tracker={}", probs_split.len(), probs_tracker.len()),
        )?;
        for ((id_a, p_a), (id_b, p_b)) in probs_split.iter().zip(probs_tracker.iter()) {
            check_invariant(
                SUITE,
                scenario,
                seed,
                91 + ci as u64,
                id_a == id_b,
                "incremental PenaltyTracker token ordering matches split history",
                || format!("id_a={id_a} id_b={id_b}"),
            )?;
            check_close_f64(
                SUITE,
                scenario,
                seed,
                91 + ci as u64,
                "incremental PenaltyTracker probs match split history",
                *p_a,
                *p_b,
                1e-9,
                1e-9,
            )?;
        }
        for &(id, rp) in &ref_probs_split {
            let gp = probs_tracker
                .iter()
                .find(|&&(gid, _)| gid == id)
                .map(|&(_, p)| p)
                .unwrap_or(0.0);
            if rp > 1e-3 {
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    91 + ci as u64,
                    "PenaltyTracker probs vs pure-f64 split oracle",
                    gp,
                    rp,
                    2e-4,
                    2e-3,
                )?;
            }
        }

        let full_compact: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        let raw_max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let inv_t = 1.0f32 / params.temperature.max(1e-5);
        let raw_z: f64 = logits
            .iter()
            .map(|&v| (((v - raw_max) * inv_t) as f64).exp())
            .sum();
        let probs_cz_split = compute_target_probs_compact_with_z_and_split_history(
            &full_compact,
            &prompt_part,
            &gen_part,
            &params,
            raw_z,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            91 + ci as u64,
            probs_cz_split.len() == probs_split.len(),
            "CompactWithZ split history matches full split support",
            || format!("cz={} full={}", probs_cz_split.len(), probs_split.len()),
        )?;

        let mut rt1 = seed ^ 0xCAFE;
        let mut rt2 = seed ^ 0xCAFE;
        let st_split =
            sample_token_with_split_history(&logits, &prompt_part, &gen_part, &params, &mut rt1);
        let st_tracker = sample_token_with_entropy_and_tracker(
            &logits,
            &tracker,
            extra_gen,
            &params,
            &mut rt2,
        )
        .0;
        check_invariant(
            SUITE,
            scenario,
            seed,
            91 + ci as u64,
            st_split == st_tracker && rt1 == rt2,
            "PenaltyTracker sampling matches split history sampling bit-identically",
            || format!("split={st_split} tracker={st_tracker}"),
        )?;
        checks += 2;
    }

    let split_v = apply_sampling_penalties_to_logit_split(
        4.0,
        2,
        0,
        &SamplingParams {
            repetition_penalty: 2.0,
            presence_penalty: 1.5,
            frequency_penalty: 1.5,
            ..Default::default()
        },
    );
    check_close_f64(
        SUITE,
        scenario,
        seed,
        99,
        "prompt-only token receives repetition_penalty only (zero presence/frequency)",
        split_v as f64,
        2.0,
        1e-6,
        1e-6,
    )?;

    let neg_v = apply_sampling_penalties_to_logit(
        -2.0,
        3,
        &SamplingParams {
            repetition_penalty: 1.5,
            presence_penalty: 0.5,
            frequency_penalty: 0.25,
            ..Default::default()
        },
    );
    let exp_neg = -2.0 * 1.5 - 3.0 * 0.25 - 0.5;
    check_close_f64(
        SUITE,
        scenario,
        seed,
        100,
        "negative logit repetition_penalty multiplies magnitude then subtracts freq/pres",
        neg_v as f64,
        exp_neg,
        1e-6,
        1e-6,
    )?;

    {
        let mut runner = FlexibleRunner::new(16, vec![2, 2, 2, 2], 15, 16, 4, true);
        runner.claim_compact = true;
        runner.claim_compact_with_z = true;
        let mut custom = vec![-5.0f32; 16];
        custom[2] = 6.0;
        custom[5] = 4.0;
        runner.constant_logits = Some(custom);
        let mut sched = Scheduler::new(
            runner,
            SchedulerConfig {
                max_slots: 2,
                max_batch_tokens: 32,
                prefill_chunk_size: 32,
                interactive_batch_prefill_cap: 16,
                max_pending: DEFAULT_MAX_PENDING,
                kv_prefill_headroom_blocks: 2,
                kv_budget_blocks_override: None,
            },
            Arc::new(EngineMetrics::default()),
        );
        let (tx, rx) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        sched
            .submit(RequestSubmission {
                req_id: 76,
                priority: Priority::Interactive,
                prompt_tokens: vec![1, 2, 2],
                sampling: SamplingParams {
                    temperature: 0.0,
                    max_tokens: 3,
                    stop_tokens: vec![15],
                    repetition_penalty: 1.0,
                    presence_penalty: 1.5,
                    frequency_penalty: 1.5,
                    ..Default::default()
                },
                tx,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 100, "submit gen-only sched", e))?;
        while sched.has_work() {
            sched
                .step()
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 100, "step gen-only sched", e))?;
        }
        let emitted: Vec<i32> = rx.try_iter().filter_map(|d| d.token_id()).collect();
        check_invariant(
            SUITE,
            scenario,
            seed,
            100,
            emitted == vec![2, 5, 2],
            "Scheduler applies presence/frequency penalties ONLY to generated tokens (prompt tokens unpenalized when rep=1.0)",
            || format!("emitted={emitted:?}"),
        )?;
    }

    let mut runner = FlexibleRunner::new(16, vec![2, 2, 2, 2], 15, 16, 4, true);
    runner.claim_compact = true;
    runner.claim_compact_with_z = true;
    runner.single_spec = true;
    let mut custom = vec![-5.0f32; 16];
    custom[2] = 6.0;
    custom[5] = 4.2;
    custom[7] = 3.5;
    runner.constant_logits = Some(custom);
    let mut sched = Scheduler::new(
        runner,
        SchedulerConfig {
            max_slots: 2,
            max_batch_tokens: 32,
            prefill_chunk_size: 32,
            interactive_batch_prefill_cap: 16,
            max_pending: DEFAULT_MAX_PENDING,
            kv_prefill_headroom_blocks: 2,
            kv_budget_blocks_override: None,
        },
        Arc::new(EngineMetrics::default()),
    );
    let (tx, rx) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
    sched
        .submit(RequestSubmission {
            req_id: 77,
            priority: Priority::Interactive,
            prompt_tokens: vec![1, 2, 2],
            sampling: SamplingParams {
                temperature: 0.0,
                max_tokens: 3,
                stop_tokens: vec![15],
                repetition_penalty: 1.5,
                presence_penalty: 0.5,
                frequency_penalty: 0.5,
                ..Default::default()
            },
            tx,
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 101, "submit penalty sched", e))?;
    while sched.has_work() {
        sched
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 102, "step penalty sched", e))?;
    }
    let emitted: Vec<i32> = rx.try_iter().filter_map(|d| d.token_id()).collect();
    check_invariant(
        SUITE,
        scenario,
        seed,
        103,
        emitted == vec![5, 2, 7] && sched.runner.compact_calls == 0 && sched.runner.full_calls >= 2,
        "Scheduler applies split repetition (prompt+gen) and presence/frequency (gen-only) penalties accurately across decode and single-spec verification using full logits",
        || format!("emitted={emitted:?} compact={} full={}", sched.runner.compact_calls, sched.runner.full_calls),
    )?;
    checks += 3;

    Ok(checks)
}

#[test]
fn dst_infire_raii_lease_and_preempt_replay() {
    let cfg = SimConfig::from_env();
    let res = run_seeds_parallel(&cfg.seeds, sim_threads(), |_, seed| {
        let mut c = 0u64;
        c += run_raii_lease_budget_dst(seed, cfg.ticks.min(128))?;
        c += run_preempt_replay_and_oom_dst(seed)?;
        Ok(c)
    });
    if let Err(err) = res {
        panic!("{err}");
    }
}

#[test]
fn dst_infire_longest_first_ordering() {
    let cfg = SimConfig::from_env();
    let res = run_seeds_parallel(&cfg.seeds, sim_threads(), |_, seed| {
        run_longest_first_ordering_dst(seed)
    });
    if let Err(err) = res {
        panic!("{err}");
    }
}

#[test]
fn dst_infire_immediate_cancel_request() {
    let cfg = SimConfig::from_env();
    let res = run_seeds_parallel(&cfg.seeds, sim_threads(), |_, seed| {
        run_immediate_cancel_request_dst(seed)
    });
    if let Err(err) = res {
        panic!("{err}");
    }
}

#[test]
fn bmc_infire_sched_kv_exhaustive() {
    if let Err(err) = run_bmc_infire_sched_kv() {
        panic!("{err}");
    }
}

#[test]
fn diff_infire_sampling_penalties_f64_oracle() {
    let cfg = SimConfig::from_env();
    let res = run_seeds_parallel(&cfg.seeds, sim_threads(), |_, seed| {
        run_penalty_f64_diff_seed(seed)
    });
    if let Err(err) = res {
        panic!("{err}");
    }
}
