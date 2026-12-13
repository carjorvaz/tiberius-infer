use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::sync::Arc;
use ti_kv::{KvDtype, PagedKvPool, SeqKvState, KV_BLOCK_SIZE};
use ti_sched::{detect_think_passage_loop, detect_think_repetition_loop, BatchedSpecDraftReq, DraftCandidate, EngineMetrics, FinishReason, MockModelRunner, ModelRunner, Priority, RequestSubmission, SamplingParams, Scheduler, SchedulerConfig, StepDelta, SuffixDrafter, ThinkGuardConfig, DEFAULT_MAX_PENDING, DEFAULT_STEP_CHANNEL_CAP, DEFAULT_THINK_WRAP_FRAC, SUFFIX_HASH_BUCKETS, SUFFIX_RING_CAP, THINK_LOOP_MAX_SPAN, THINK_LOOP_MIN_SPAN, THINK_LOOP_REPEAT_THRESHOLD, THINK_PASSAGE_CHECK_STRIDE, THINK_PASSAGE_COVERAGE_THRESHOLD, THINK_PASSAGE_HISTORY_CAP, THINK_PASSAGE_MIN_OCCURRENCES, THINK_PASSAGE_NGRAM, THINK_PASSAGE_WINDOW, THINK_SINGLE_TOK_RUN_THRESHOLD, THINK_WRAP_LARGE_CAP_MIN_RESERVE_TOKENS, THINK_WRAP_LARGE_CAP_THRESHOLD, THINK_WRAP_MAX_RESERVE_TOKENS, THINK_WRAP_MIN_MAX_TOKENS};
use crate::harness::{check_invariant, SimFailure, SimRng};
use super::SUITE;

pub(super) fn run_exact_priority_and_radix_scenario(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "priority_overtake_and_exact_radix_reuse";
    let runner = MockModelRunner::new(1024, vec![10, 11, 12], 99);
    let metrics = Arc::new(EngineMetrics::default());
    let mut sched = Scheduler::new(
        runner,
        SchedulerConfig {
            max_slots: 4,
            max_batch_tokens: 8,
            prefill_chunk_size: 8,
            interactive_batch_prefill_cap: 2,
            max_pending: DEFAULT_MAX_PENDING,
            ..Default::default()
        },
        Arc::clone(&metrics),
    );

    let (tx_b, rx_b) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
    sched
        .submit(RequestSubmission {
            req_id: 1,
            priority: Priority::Batch,
            prompt_tokens: (1..41).collect(),
            sampling: SamplingParams {
                max_tokens: 4,
                stop_tokens: vec![99],
                ..Default::default()
            },
            tx: tx_b,
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "submit batch", e))?;
    let (tx_i, rx_i) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
    sched
        .submit(RequestSubmission {
            req_id: 2,
            priority: Priority::Interactive,
            prompt_tokens: vec![5, 6, 7],
            sampling: SamplingParams {
                max_tokens: 3,
                stop_tokens: vec![99],
                ..Default::default()
            },
            tx: tx_i,
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "submit interactive", e))?;
    let mut interactive_finish_step = None;
    let mut batch_finish_step = None;
    let mut step = 0u64;
    while sched.has_work() {
        sched.step().map_err(|e| SimFailure::new(SUITE, scenario, seed, step, "step", e))?;
        step += 1;
        if interactive_finish_step.is_none()
            && rx_i.try_iter().any(|d| d.is_finished())
        {
            interactive_finish_step = Some(step);
        }
        if batch_finish_step.is_none()
            && rx_b.try_iter().any(|d| d.is_finished())
        {
            batch_finish_step = Some(step);
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        step,
        interactive_finish_step.is_some()
            && batch_finish_step.is_some()
            && interactive_finish_step <= batch_finish_step,
        "Interactive request overtakes Batch prefill and completes first",
        || format!("i_step={interactive_finish_step:?} b_step={batch_finish_step:?}"),
    )?;

    let (tx_c, rx_c) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
    let mut prompt_c: Vec<i32> = (1..33).collect();
    prompt_c.extend([500, 501, 502]);
    sched
        .submit(RequestSubmission {
            req_id: 3,
            priority: Priority::Interactive,
            prompt_tokens: prompt_c,
            sampling: SamplingParams {
                max_tokens: 2,
                stop_tokens: vec![99],
                ..Default::default()
            },
            tx: tx_c,
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, step, "submit follow", e))?;
    while sched.has_work() {
        sched.step().map_err(|e| SimFailure::new(SUITE, scenario, seed, step, "follow step", e))?;
    }
    let c_events: Vec<StepDelta> = rx_c.try_iter().collect();
    check_invariant(
        SUITE,
        scenario,
        seed,
        step + 1,
        c_events.len() == 2
            && c_events[0].cached_tokens == 32
            && metrics.cached_tokens_total.load(Ordering::Relaxed) >= 32,
        "follow-up request hits exact 32-token radix cache",
        || format!("c_events={c_events:?}"),
    )?;
    Ok(3)
}

struct CommitCountingRunner {
    inner: MockModelRunner,
    enable_single_spec: bool,
    enable_batched_spec: bool,
    full_commits: usize,
    dsa_only_commits: usize,
    full_commit_lens: Vec<usize>,
    dsa_only_commit_lens: Vec<usize>,
}

impl CommitCountingRunner {
    fn new(
        vocab: usize,
        reply_tokens: Vec<i32>,
        eos_token: i32,
        enable_single_spec: bool,
        enable_batched_spec: bool,
    ) -> Self {
        Self {
            inner: MockModelRunner::new(vocab, reply_tokens, eos_token),
            enable_single_spec,
            enable_batched_spec,
            full_commits: 0,
            dsa_only_commits: 0,
            full_commit_lens: Vec::new(),
            dsa_only_commit_lens: Vec::new(),
        }
    }

    fn oracle_next(&self, hist: &[i32]) -> i32 {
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

impl ModelRunner for CommitCountingRunner {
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
        self.inner.rollback_reserved_positions(seq, orig_len);
    }

    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.full_commits += 1;
        self.full_commit_lens.push(full_tokens.len());
        self.inner.commit_prefix(seq, full_tokens);
    }

    fn commit_prefix_dsa_only(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.dsa_only_commits += 1;
        self.dsa_only_commit_lens.push(full_tokens.len());
        self.inner.commit_prefix_dsa_only(seq, full_tokens);
    }

    fn free_seq(&mut self, seq: SeqKvState) {
        self.inner.free_seq(seq);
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
        let k = max_draft.min(2);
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

    fn supports_batched_spec(&self) -> bool {
        self.enable_batched_spec
    }

    fn draft_batch_k1(
        &mut self,
        reqs: &[BatchedSpecDraftReq<'_>],
        _max_drafted_slots: usize,
    ) -> Result<Vec<(Option<DraftCandidate>, u64)>, String> {
        let mut out = Vec::with_capacity(reqs.len());
        for r in reqs {
            let mut h = r.history.to_vec();
            h.push(r.anchor_tok);
            let t = self.oracle_next(&h);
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
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        self.inner.step_batch(
            tokens,
            positions,
            tok_histories,
            seq_states,
            phys_slots,
            logit_rows,
        )
    }
}

pub(super) fn run_wave11_long_suffix_and_dsa_only_commit_dst(
    seed: u64,
    is_heavy: bool,
    is_first: bool,
) -> Result<u64, SimFailure> {
    let scenario = "wave11_256k_suffix_and_dsa_only_decode_commit";
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        SUFFIX_RING_CAP == 262_144 && SUFFIX_HASH_BUCKETS == 65_536,
        "Wave-11 SuffixDrafter constants lifted to SUFFIX_RING_CAP=262_144 and SUFFIX_HASH_BUCKETS=65_536",
        || format!("cap={SUFFIX_RING_CAP} buckets={SUFFIX_HASH_BUCKETS}"),
    )?;
    checks += 1;

    if is_first || is_heavy {
        let span = if is_first { 196_608usize } else { 72_000usize };
        let sig = [90_001, 90_002, 90_003, 90_004, 90_005, 90_006, 90_007, 90_008];
        let cont = [91_001, 91_002, 91_003, 91_004, 91_005, 91_006];
        let mut hist = Vec::with_capacity(span + 160);
        for i in 0..96i32 {
            hist.push(10_000 + i);
        }
        hist.extend_from_slice(&sig);
        hist.extend_from_slice(&cont);
        for i in 0..span {
            hist.push(20_000 + ((i.wrapping_mul(131) ^ (i >> 3)) % 59_999) as i32);
        }
        hist.extend_from_slice(&sig);
        let mut sd = SuffixDrafter::new(SUFFIX_RING_CAP);
        sd.sync_from_slice(&hist);
        let sm = sd.draft(4, 4);
        let matched_long = sm.is_some_and(|m| {
            m.len == 4
                && m.match_len >= sig.len()
                && m.tokens[0] == cont[0]
                && m.tokens[1] == cont[1]
                && m.tokens[2] == cont[2]
                && m.tokens[3] == cont[3]
        });
        let mut wrap_ok = true;
        if is_first {
            let mut wrapped = hist;
            for i in 0..100_000usize {
                wrapped.push(20_000 + (((i + span).wrapping_mul(137) ^ (i >> 2)) % 59_999) as i32);
            }
            sd.sync_from_slice(&wrapped);
            let sm_wrap = sd.draft(4, 6);
            wrap_ok = sd.len() <= SUFFIX_RING_CAP && sm_wrap.is_none();
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            matched_long && wrap_ok,
            "SuffixDrafter matches and drafts exact continuation across >64K..196K span and wraps cleanly past 262K",
            || format!("span={span} matched={matched_long} wrap_ok={wrap_ok} sm={sm:?}"),
        )?;
        checks += 1;
    }

    let reply: Vec<i32> = (0..44i32).map(|i| 500 + i).collect();
    let eos = 999i32;

    for mode in 0..3usize {
        let (single_spec, batched_spec, n_reqs) = match mode {
            0 => (false, false, 1usize),
            1 => (true, false, 1usize),
            _ => (false, true, 2usize),
        };
        let runner = CommitCountingRunner::new(1024, reply.clone(), eos, single_spec, batched_spec);
        let metrics = Arc::new(EngineMetrics::default());
        let mut sched = Scheduler::new(
            runner,
            SchedulerConfig {
                max_slots: 4,
                max_batch_tokens: 256,
                prefill_chunk_size: 256,
                interactive_batch_prefill_cap: 64,
                max_pending: DEFAULT_MAX_PENDING,
                ..Default::default()
            },
            Arc::clone(&metrics),
        );
        let mut rxs = Vec::with_capacity(n_reqs);
        for r in 0..n_reqs {
            let prompt: Vec<i32> = (0..48i32)
                .map(|i| 10 + (r as i32) * 200 + i)
                .collect();
            let (tx, rx) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
            sched
                .submit(RequestSubmission {
                    req_id: (mode as u64) * 10 + (r as u64) + 1,
                    priority: Priority::Interactive,
                    prompt_tokens: prompt,
                    sampling: SamplingParams {
                        temperature: 0.0,
                        top_p: 1.0,
                        top_k: 0,
                        max_tokens: 38,
                        seed,
                        stop_tokens: vec![eos],
                        ..Default::default()
                    },
                    tx,
                })
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10 + mode as u64, "submit w11", e))?;
            rxs.push(rx);
        }

        let mut decode_steps_seen = 0usize;
        let mut mid_decode_full_commits = 0usize;
        let mut steps = 0usize;
        while steps < 256 {
            let prev_full = sched.runner.full_commits;
            let active_before = metrics.requests_active.load(Ordering::Relaxed) as usize;
            let ran = sched
                .step()
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10 + mode as u64, "step", e))?;
            if ran == 0 {
                break;
            }
            steps += 1;
            let active_after = metrics.requests_active.load(Ordering::Relaxed) as usize;
            let full_delta = sched.runner.full_commits - prev_full;
            if active_before == n_reqs && active_after == n_reqs && steps > n_reqs {
                decode_steps_seen += 1;
                mid_decode_full_commits += full_delta;
            }
        }
        let mut total_emitted = 0usize;
        for rx in rxs {
            while let Ok(ev) = rx.try_recv() {
                if ev.token_id().is_some() {
                    total_emitted += 1;
                }
            }
        }
        let expected_full = 3 * n_reqs;
        let spec_steps = metrics.spec_verify_steps_total.load(Ordering::Relaxed);
        let spec_ok = if mode == 0 {
            spec_steps == 0
        } else {
            spec_steps > 0
        };
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + mode as u64,
            mid_decode_full_commits == n_reqs
                && decode_steps_seen > 0
                && spec_ok
                && sched.runner.full_commits == expected_full
                && sched.runner.dsa_only_commits >= n_reqs
                && total_emitted == 38 * n_reqs
                && sched.runner.inner.kv_pool.check_invariants().is_ok(),
            "Scheduler closes 31->32 SWA gap once on first post-prefill block, uses DSA-only within swa_stride, and commits full SWA at prefill completion & finish",
            || {
                format!(
                    "mode={mode} mid_full={mid_decode_full_commits} dsteps={decode_steps_seen} spec_steps={spec_steps} full={}/{expected_full} dsa_only={} emitted={} full_lens={:?} dsa_lens={:?}",
                    sched.runner.full_commits,
                    sched.runner.dsa_only_commits,
                    total_emitted,
                    sched.runner.full_commit_lens,
                    sched.runner.dsa_only_commit_lens
                )
            },
        )?;
        checks += 1;
    }

    Ok(checks)
}

struct HermesGuardAndSwaRunner {
    kv_pool: PagedKvPool,
    vocab: usize,
    think_close_id: i32,
    think_seq: Vec<i32>,
    answer_seq: Vec<i32>,
    eos_token: i32,
    full_commits: usize,
    dsa_only_commits: usize,
}

impl HermesGuardAndSwaRunner {
    fn new(
        vocab: usize,
        kv_blocks: usize,
        think_close_id: i32,
        think_seq: Vec<i32>,
        answer_seq: Vec<i32>,
        eos_token: i32,
    ) -> Self {
        let sparse = [0usize, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41];
        let is_swa: Vec<bool> = (0..42).map(|l| !sparse.contains(&l)).collect();
        let kv_pool = PagedKvPool::new(is_swa, 512, KvDtype::Q8, kv_blocks, KV_BLOCK_SIZE);
        Self {
            kv_pool,
            vocab,
            think_close_id,
            think_seq,
            answer_seq,
            eos_token,
            full_commits: 0,
            dsa_only_commits: 0,
        }
    }
}

impl ModelRunner for HermesGuardAndSwaRunner {
    fn kv_window(&self) -> usize {
        self.kv_pool.window
    }

    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        Ok(self.kv_pool.allocate_seq(prompt_tokens)?.0)
    }

    fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        self.kv_pool.reserve_positions(seq, add_tokens)
    }

    fn rollback_reserved_positions(&mut self, seq: &mut SeqKvState, orig_len: usize) {
        self.kv_pool.rollback_seq(seq, orig_len);
    }

    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.full_commits += 1;
        let seq_len = full_tokens.len();
        let n_full = seq_len / KV_BLOCK_SIZE;
        let min_b = seq_len
            .saturating_sub(self.kv_pool.window)
            .div_ceil(KV_BLOCK_SIZE);
        let snaps: Vec<(usize, Arc<Vec<u8>>)> = (min_b..n_full)
            .map(|b| (b, Arc::new(vec![0xA5u8; 4])))
            .collect();
        self.kv_pool.commit_prefix(seq, full_tokens, &snaps);
    }

    fn commit_prefix_dsa_only(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.dsa_only_commits += 1;
        self.kv_pool.commit_prefix(seq, full_tokens, &[]);
    }

    fn free_seq(&mut self, seq: SeqKvState) {
        self.kv_pool.free_seq(seq);
    }

    fn step_batch(
        &mut self,
        _tokens: &[i32],
        _positions: &[i32],
        tok_histories: &[&[i32]],
        _seq_states: &[&SeqKvState],
        _phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        if logit_rows.is_empty() {
            return Ok(Vec::new());
        }
        let mut logits = vec![-10.0f32; logit_rows.len() * self.vocab];
        for (out_i, &bi) in logit_rows.iter().enumerate() {
            let hist = tok_histories[bi];
            let chosen = if let Some(close_pos) = hist.iter().rposition(|&t| t == self.think_close_id) {
                let ans_seen = hist.len().saturating_sub(close_pos + 1);
                if ans_seen < self.answer_seq.len() {
                    self.answer_seq[ans_seen]
                } else {
                    self.eos_token
                }
            } else {
                let idx = hist.len() % self.think_seq.len().max(1);
                if self.think_seq.is_empty() {
                    self.eos_token
                } else {
                    self.think_seq[idx]
                }
            };
            let cid = (chosen as usize).min(self.vocab - 1);
            logits[out_i * self.vocab + cid] = 20.0;
        }
        Ok(logits)
    }
}

pub(super) fn run_hermes_polish_swa_gap_and_think_guard_dst(
    seed: u64,
    is_heavy: bool,
) -> Result<u64, SimFailure> {
    let scenario = "hermes_polish_swa_gap_and_think_guard_dst";
    let mut rng = SimRng::new(seed ^ 0x4E8E_5A01);
    let mut checks = 0u64;

    let tg_def = ThinkGuardConfig {
        think_open_id: Some(900),
        think_close_id: Some(901),
        wrap_tokens: vec![910, 911, 912, 901],
        wrap_frac: DEFAULT_THINK_WRAP_FRAC,
        enable_loop_break: true,
    };
    let tg_off = ThinkGuardConfig {
        wrap_frac: 0.0,
        ..tg_def.clone()
    };
    let tg_nan = ThinkGuardConfig {
        wrap_frac: f32::NAN,
        ..tg_def.clone()
    };
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        THINK_WRAP_MIN_MAX_TOKENS == 2048
            && THINK_WRAP_LARGE_CAP_THRESHOLD == 4096
            && THINK_WRAP_LARGE_CAP_MIN_RESERVE_TOKENS == 1536
            && THINK_WRAP_MAX_RESERVE_TOKENS == 4096
            && THINK_LOOP_MIN_SPAN == 8
            && THINK_LOOP_MAX_SPAN == 64
            && THINK_LOOP_REPEAT_THRESHOLD == 5
            && tg_def.think_budget_for_max_tokens(24_576) == Some(20_480)
            && tg_def.think_budget_for_max_tokens(8_192) == Some(6_553)
            && tg_def.think_budget_for_max_tokens(4_096) == Some(2_560)
            && tg_def.think_budget_for_max_tokens(2_048) == Some(1_638)
            && tg_def.think_budget_for_max_tokens(2_047).is_none()
            && tg_off.think_budget_for_max_tokens(24_576).is_none()
            && tg_nan.think_budget_for_max_tokens(24_576).is_none(),
        "ThinkGuardConfig budget calculation reserves max(1536, min(ceil((1-frac)*max_tokens), 4096)) for >=4096, preserves 2048->1638, and disables cleanly at <2048 or frac=0/NaN",
        || {
            format!(
                "24k={:?} 8k={:?} 4k={:?} 2k={:?} 2047={:?}",
                tg_def.think_budget_for_max_tokens(24_576),
                tg_def.think_budget_for_max_tokens(8_192),
                tg_def.think_budget_for_max_tokens(4_096),
                tg_def.think_budget_for_max_tokens(2_048),
                tg_def.think_budget_for_max_tokens(2_047)
            )
        },
    )?;
    checks += 1;

    for &period in &[1usize, 2, 3, 4, 8, 12, 16, 29, 32, 64] {
        let pat: Vec<i32> = (0..period).map(|i| 100 + ((i * 7 + (seed as usize)) % 400) as i32).collect();
        let reps = (THINK_LOOP_MIN_SPAN.div_ceil(period) * THINK_LOOP_REPEAT_THRESHOLD).max(THINK_LOOP_REPEAT_THRESHOLD);
        let mut seq: Vec<i32> = (0..7).map(|i| 700 + i).collect();
        for _ in 0..reps {
            seq.extend_from_slice(&pat);
        }
        let det = detect_think_repetition_loop(&seq);
        let mut mutated = seq.clone();
        if let Some(last) = mutated.last_mut() {
            *last ^= 0x1FF;
        }
        let det_mut = detect_think_repetition_loop(&mutated);
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + period as u64,
            det.is_some() && det_mut.is_none(),
            "detect_think_repetition_loop fires on >=5x repeats for periods 1..=64 and rejects 1-token divergence",
            || format!("period={period} det={det:?} det_mut={det_mut:?}"),
        )?;
    }

    let span_short = rng.range_usize(8, 32);
    let pat_short: Vec<i32> = (0..span_short).map(|i| 200 + i as i32).collect();
    let mut only_4x = Vec::with_capacity(span_short * 4);
    for _ in 0..4 {
        only_4x.extend_from_slice(&pat_short);
    }
    let pat_65: Vec<i32> = (0..65).map(|i| 300 + i as i32).collect();
    let mut five_65 = Vec::with_capacity(65 * 5);
    for _ in 0..5 {
        five_65.extend_from_slice(&pat_65);
    }
    let rand_nonrep: Vec<i32> = (0..400).map(|i| 1000 + i * 3 + (rng.next_u32() % 2) as i32).collect();
    check_invariant(
        SUITE,
        scenario,
        seed,
        90,
        detect_think_repetition_loop(&only_4x).is_none()
            && detect_think_repetition_loop(&five_65).is_none()
            && detect_think_repetition_loop(&rand_nonrep).is_none(),
        "detect_think_repetition_loop has zero false positives on 4x repeats, L=65 repeats, and varied reasoning streams",
        || {
            format!(
                "4x={:?} 65={:?} rand={:?}",
                detect_think_repetition_loop(&only_4x),
                detect_think_repetition_loop(&five_65),
                detect_think_repetition_loop(&rand_nonrep)
            )
        },
    )?;
    checks += 2;

    let (qfn_vocab, qfn_open, qfn_close, qfn_eos, qfn_nl, qfn_wrap) = if seed == (crate::harness::BASE_SEED_OFFSET + 1) {
        (
            248_320usize,
            248_068i32,
            248_069i32,
            248_046i32,
            198i32,
            vec![198, 200, 201, 248_069],
        )
    } else {
        (1024usize, 900i32, 901i32, 999i32, 198i32, vec![910, 911, 912, 901])
    };
    let tg_qfn = ThinkGuardConfig {
        think_open_id: Some(qfn_open),
        think_close_id: Some(qfn_close),
        wrap_tokens: qfn_wrap.clone(),
        wrap_frac: DEFAULT_THINK_WRAP_FRAC,
        enable_loop_break: true,
    };
    let qfn_loop_pat: Vec<i32> = (0..10)
        .map(|i| 40 + ((i * 3 + (seed as usize)) % 120) as i32)
        .collect();
    let qfn_ans = vec![501i32, 502, 503];
    let mut qfn_ans_eos = qfn_ans.clone();
    qfn_ans_eos.push(qfn_eos);

    let mut p_qfn_think: Vec<i32> = (0..14).map(|i| 10 + i).collect();
    p_qfn_think.push(qfn_open);
    p_qfn_think.push(qfn_nl);
    let runner_qfn_on = HermesGuardAndSwaRunner::new(
        qfn_vocab,
        128,
        qfn_close,
        qfn_loop_pat.clone(),
        qfn_ans.clone(),
        qfn_eos,
    );
    let m_qfn_on = Arc::new(EngineMetrics::default());
    let mut sched_qfn_on = Scheduler::new(
        runner_qfn_on,
        SchedulerConfig::default(),
        Arc::clone(&m_qfn_on),
    )
    .with_think_guard(tg_qfn.clone());
    let (tx_qo, rx_qo) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
    sched_qfn_on
        .submit(RequestSubmission {
            req_id: 40,
            priority: Priority::Interactive,
            prompt_tokens: p_qfn_think,
            sampling: SamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                max_tokens: 128,
                seed,
                stop_tokens: vec![qfn_eos],
                ..Default::default()
            },
            tx: tx_qo,
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 95, "submit qfn think", e))?;
    for _ in 0..256 {
        if sched_qfn_on
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 95, "qfn think-nl step", e))?
            == 0
        {
            break;
        }
    }
    let mut qo_toks = Vec::new();
    let mut qo_fr = None;
    while let Ok(ev) = rx_qo.try_recv() {
        if let Some(tid) = ev.token_id() {
            qo_toks.push(tid);
        }
        if ev.is_finished() {
            qo_fr = ev.finish_reason();
        }
    }
    let qo_has_wrap = qo_toks
        .windows(qfn_wrap.len())
        .any(|w| w == qfn_wrap.as_slice());
    check_invariant(
        SUITE,
        scenario,
        seed,
        96,
        m_qfn_on.think_loop_broken_total.load(Ordering::Relaxed) == 1
            && qo_has_wrap
            && qo_toks.ends_with(&qfn_ans_eos)
            && qo_fr == Some(FinishReason::Stop),
        "QFN prompt ending [..., think_open_id (248068), 198 (\\n)] activates ThinkGuard on admit_pending",
        || {
            format!(
                "lb={} has_wrap={qo_has_wrap} len={} fr={qo_fr:?}",
                m_qfn_on.think_loop_broken_total.load(Ordering::Relaxed),
                qo_toks.len()
            )
        },
    )?;

    let nothink_prompts = [
        vec![10, 11, 12, 13, qfn_open, qfn_close],
        vec![10, 11, 12, 13, qfn_open, qfn_nl, qfn_nl, qfn_close],
        vec![10, 11, 12, 13, qfn_open, qfn_nl, qfn_nl, qfn_close, qfn_nl, qfn_nl],
    ];
    for (ni, nt_prompt) in nothink_prompts.iter().enumerate() {
        let runner_nt = HermesGuardAndSwaRunner::new(
            qfn_vocab,
            128,
            -1,
            qfn_loop_pat.clone(),
            qfn_ans.clone(),
            qfn_eos,
        );
        let m_nt = Arc::new(EngineMetrics::default());
        let mut sched_nt = Scheduler::new(
            runner_nt,
            SchedulerConfig::default(),
            Arc::clone(&m_nt),
        )
        .with_think_guard(tg_qfn.clone());
        let (tx_nt, rx_nt) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        sched_nt
            .submit(RequestSubmission {
                req_id: 50 + ni as u64,
                priority: Priority::Interactive,
                prompt_tokens: nt_prompt.clone(),
                sampling: SamplingParams {
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: 0,
                    max_tokens: 96,
                    seed,
                    stop_tokens: vec![qfn_eos],
                    ..Default::default()
                },
                tx: tx_nt,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, (97 + ni) as u64, "submit nothink", e))?;
        for _ in 0..160 {
            if sched_nt
                .step()
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, (97 + ni) as u64, "nothink step", e))?
                == 0
            {
                break;
            }
        }
        let mut nt_toks = Vec::new();
        while let Ok(ev) = rx_nt.try_recv() {
            if let Some(tid) = ev.token_id() {
                nt_toks.push(tid);
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            (97 + ni) as u64,
            m_nt.think_loop_broken_total.load(Ordering::Relaxed) == 0
                && m_nt.think_soft_closed_total.load(Ordering::Relaxed) == 0
                && nt_toks.len() == 96
                && !nt_toks.contains(&qfn_close),
            "NoThink prompts ([..., open, close] and [..., open, \\n, \\n, close]) do NOT activate ThinkGuard",
            || {
                format!(
                    "ni={ni} lb={} sc={} len={}",
                    m_nt.think_loop_broken_total.load(Ordering::Relaxed),
                    m_nt.think_soft_closed_total.load(Ordering::Relaxed),
                    nt_toks.len()
                )
            },
        )?;
    }
    checks += 4;

    if !is_heavy {
        return Ok(checks);
    }

    let swa_rem = 1 + (seed as usize % 15);
    let p1_len = 512 + 32 + swa_rem;
    let decode1_len = 640usize;
    let prompt1: Vec<i32> = (0..p1_len).map(|i| 20 + ((i * 13 + 7) % 600) as i32).collect();
    let nonrep_think: Vec<i32> = (0..700).map(|i| 100 + (i % 650) as i32).collect();
    let runner_swa = HermesGuardAndSwaRunner::new(1024, 256, 901, nonrep_think, vec![], 999);
    let m_swa = Arc::new(EngineMetrics::default());
    let mut sched_swa = Scheduler::new(
        runner_swa,
        SchedulerConfig {
            max_slots: 2,
            max_batch_tokens: 512,
            prefill_chunk_size: 256,
            interactive_batch_prefill_cap: 64,
            max_pending: DEFAULT_MAX_PENDING,
            ..Default::default()
        },
        Arc::clone(&m_swa),
    );
    let (tx1, rx1) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
    sched_swa
        .submit(RequestSubmission {
            req_id: 1,
            priority: Priority::Interactive,
            prompt_tokens: prompt1.clone(),
            sampling: SamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                max_tokens: decode1_len,
                seed,
                stop_tokens: vec![999],
                ..Default::default()
            },
            tx: tx1,
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 100, "submit swa turn1", e))?;
    let mut turn1_out = Vec::with_capacity(decode1_len);
    for _ in 0..2048 {
        if sched_swa
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 100, "swa turn1 step", e))?
            == 0
        {
            break;
        }
    }
    while let Ok(ev) = rx1.try_recv() {
        if let Some(tid) = ev.token_id() {
            turn1_out.push(tid);
        }
    }
    let mut prompt2 = prompt1.clone();
    prompt2.extend_from_slice(&turn1_out);
    let expected_cached = (prompt2.len() / KV_BLOCK_SIZE) * KV_BLOCK_SIZE;
    for i in 0..37i32 {
        prompt2.push(750 + i);
    }
    let (tx2, rx2) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
    sched_swa
        .submit(RequestSubmission {
            req_id: 2,
            priority: Priority::Interactive,
            prompt_tokens: prompt2,
            sampling: SamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                max_tokens: 4,
                seed,
                stop_tokens: vec![999],
                ..Default::default()
            },
            tx: tx2,
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 101, "submit swa turn2", e))?;
    for _ in 0..256 {
        if sched_swa
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 101, "swa turn2 step", e))?
            == 0
        {
            break;
        }
    }
    let mut turn2_cached = 0usize;
    while let Ok(ev) = rx2.try_recv() {
        turn2_cached = ev.cached_tokens;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        102,
        turn1_out.len() == decode1_len
            && turn2_cached == expected_cached
            && sched_swa.runner.full_commits >= 4
            && sched_swa.runner.dsa_only_commits > 0
            && sched_swa.runner.kv_pool.check_invariants().is_ok(),
        "31-vs-32 SWA stride commits close gap on unaligned seq_len%16!=0 with >=512 decode so Turn 2 hits 100% of full blocks",
        || {
            format!(
                "p1_len={p1_len} dec1={} cached={turn2_cached}/{expected_cached} full={} dsa={}",
                turn1_out.len(),
                sched_swa.runner.full_commits,
                sched_swa.runner.dsa_only_commits
            )
        },
    )?;
    checks += 1;

    let loop_pat: Vec<i32> = (0..12).map(|i| 50 + i).collect();
    let ans_toks = vec![701, 702, 703];
    let runner_lb = HermesGuardAndSwaRunner::new(1024, 128, 901, loop_pat, ans_toks.clone(), 999);
    let m_lb = Arc::new(EngineMetrics::default());
    let mut sched_lb = Scheduler::new(
        runner_lb,
        SchedulerConfig {
            max_slots: 2,
            max_batch_tokens: 512,
            prefill_chunk_size: 256,
            interactive_batch_prefill_cap: 64,
            max_pending: DEFAULT_MAX_PENDING,
            ..Default::default()
        },
        Arc::clone(&m_lb),
    )
    .with_think_guard(tg_def.clone());
    let mut p_lb: Vec<i32> = (0..450).map(|i| 10 + (i % 30) as i32).collect();
    p_lb.push(900);
    let (tx_lb, rx_lb) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
    sched_lb
        .submit(RequestSubmission {
            req_id: 10,
            priority: Priority::Interactive,
            prompt_tokens: p_lb,
            sampling: SamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                max_tokens: 256,
                seed,
                stop_tokens: vec![999],
                ..Default::default()
            },
            tx: tx_lb,
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 110, "submit loop-break", e))?;
    for _ in 0..512 {
        if sched_lb
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 110, "loop-break step", e))?
            == 0
        {
            break;
        }
    }
    let mut lb_toks = Vec::new();
    let mut lb_fr = None;
    while let Ok(ev) = rx_lb.try_recv() {
        if let Some(tid) = ev.token_id() {
            lb_toks.push(tid);
        }
        if ev.is_finished() {
            lb_fr = ev.finish_reason();
        }
    }
    let mut ans_plus_eos = ans_toks.clone();
    ans_plus_eos.push(999);
    let has_wrap = lb_toks
        .windows(tg_def.wrap_tokens.len())
        .any(|w| w == tg_def.wrap_tokens.as_slice());
    let ends_with_ans = lb_toks.ends_with(&ans_plus_eos);
    check_invariant(
        SUITE,
        scenario,
        seed,
        111,
        m_lb.think_loop_broken_total.load(Ordering::Relaxed) == 1
            && m_lb.think_soft_closed_total.load(Ordering::Relaxed) == 0
            && has_wrap
            && ends_with_ans
            && lb_fr == Some(FinishReason::Stop)
            && m_lb.render_prometheus().contains("ti_think_loop_broken_total 1")
            && sched_lb.runner.kv_pool.check_invariants().is_ok(),
        "RequestPhase::Inject breaks degenerate think loop across SWA window boundary, emits exact wrap+</think>+answer, and increments ti_think_loop_broken_total",
        || {
            format!(
                "lb={} sc={} len={} has_wrap={has_wrap} ends_ans={ends_with_ans} fr={lb_fr:?}",
                m_lb.think_loop_broken_total.load(Ordering::Relaxed),
                m_lb.think_soft_closed_total.load(Ordering::Relaxed),
                lb_toks.len()
            )
        },
    )?;
    checks += 1;

    let mut nonrep_long = Vec::with_capacity(2200);
    for i in 0..2200usize {
        let v = 10 + ((i.wrapping_mul(37) ^ (i >> 2) ^ (i * i % 7919)) % 800) as i32;
        nonrep_long.push(v);
    }
    let runner_sc =
        HermesGuardAndSwaRunner::new(1024, 256, 901, nonrep_long.clone(), ans_toks.clone(), 999);
    let m_sc = Arc::new(EngineMetrics::default());
    let mut sched_sc = Scheduler::new(
        runner_sc,
        SchedulerConfig {
            max_slots: 2,
            max_batch_tokens: 512,
            prefill_chunk_size: 256,
            interactive_batch_prefill_cap: 64,
            max_pending: DEFAULT_MAX_PENDING,
            ..Default::default()
        },
        Arc::clone(&m_sc),
    )
    .with_think_guard(tg_def.clone());
    let mut p_sc: Vec<i32> = (0..15).map(|i| 1 + i).collect();
    p_sc.push(900);
    let (tx_sc, rx_sc) = mpsc::sync_channel(2560);
    sched_sc
        .submit(RequestSubmission {
            req_id: 20,
            priority: Priority::Interactive,
            prompt_tokens: p_sc.clone(),
            sampling: SamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                max_tokens: 2048,
                seed,
                stop_tokens: vec![999],
                ..Default::default()
            },
            tx: tx_sc,
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 120, "submit soft-close", e))?;
    for _ in 0..2400 {
        if sched_sc
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 120, "soft-close step", e))?
            == 0
        {
            break;
        }
    }
    let mut sc_toks = Vec::new();
    let mut sc_fr = None;
    while let Ok(ev) = rx_sc.try_recv() {
        if let Some(tid) = ev.token_id() {
            sc_toks.push(tid);
        }
        if ev.is_finished() {
            sc_fr = ev.finish_reason();
        }
    }
    let sc_wrap_pos = sc_toks
        .windows(tg_def.wrap_tokens.len())
        .position(|w| w == tg_def.wrap_tokens.as_slice());
    check_invariant(
        SUITE,
        scenario,
        seed,
        121,
        m_sc.think_soft_closed_total.load(Ordering::Relaxed) == 1
            && m_sc.think_loop_broken_total.load(Ordering::Relaxed) == 0
            && sc_wrap_pos == Some(1638)
            && sc_toks.ends_with(&ans_plus_eos)
            && sc_fr == Some(FinishReason::Stop)
            && m_sc.render_prometheus().contains("ti_think_soft_closed_total 1")
            && sched_sc.runner.kv_pool.check_invariants().is_ok(),
        "RequestPhase::Inject triggers near-cap soft-close at exact budget 1638 (max_tokens=2048, wrap_frac=0.80), emits wrap+</think>+answer, and preserves KV invariants",
        || {
            format!(
                "sc={} lb={} wrap_pos={sc_wrap_pos:?} len={} fr={sc_fr:?}",
                m_sc.think_soft_closed_total.load(Ordering::Relaxed),
                m_sc.think_loop_broken_total.load(Ordering::Relaxed),
                sc_toks.len()
            )
        },
    )?;

    let runner_noop = HermesGuardAndSwaRunner::new(1024, 128, 901, nonrep_long, ans_toks, 999);
    let m_noop = Arc::new(EngineMetrics::default());
    let mut sched_noop = Scheduler::new(
        runner_noop,
        SchedulerConfig::default(),
        Arc::clone(&m_noop),
    )
    .with_think_guard(tg_def);
    let (tx_np, rx_np) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
    sched_noop
        .submit(RequestSubmission {
            req_id: 30,
            priority: Priority::Interactive,
            prompt_tokens: p_sc,
            sampling: SamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                max_tokens: 256,
                seed,
                stop_tokens: vec![999],
                ..Default::default()
            },
            tx: tx_np,
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 122, "submit noop", e))?;
    for _ in 0..400 {
        if sched_noop
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 122, "noop step", e))?
            == 0
        {
            break;
        }
    }
    let mut np_toks = Vec::new();
    while let Ok(ev) = rx_np.try_recv() {
        if let Some(tid) = ev.token_id() {
            np_toks.push(tid);
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        123,
        m_noop.think_soft_closed_total.load(Ordering::Relaxed) == 0
            && m_noop.think_loop_broken_total.load(Ordering::Relaxed) == 0
            && np_toks.len() == 256
            && !np_toks.contains(&901),
        "ThinkGuard soft-close stays strictly no-op when max_tokens < 2048",
        || format!("len={} sc={}", np_toks.len(), m_noop.think_soft_closed_total.load(Ordering::Relaxed)),
    )?;
    checks += 2;

    Ok(checks)
}

struct ThinkEosRetryRunner {
    kv_pool: PagedKvPool,
    vocab: usize,
    prompt_len: usize,
    think_close_id: i32,
    think_body: Vec<i32>,
    answer_seq: Vec<i32>,
    eos_token: i32,
    spec_draft_in_think: bool,
}

impl ThinkEosRetryRunner {
    fn new(
        vocab: usize,
        prompt_len: usize,
        think_close_id: i32,
        think_body: Vec<i32>,
        answer_seq: Vec<i32>,
        eos_token: i32,
        spec_draft_in_think: bool,
    ) -> Self {
        let is_swa = vec![false; 4];
        let kv_pool = PagedKvPool::new(is_swa, 512, KvDtype::Q8, 64, KV_BLOCK_SIZE);
        Self {
            kv_pool,
            vocab,
            prompt_len,
            think_close_id,
            think_body,
            answer_seq,
            eos_token,
            spec_draft_in_think,
        }
    }
}

impl ModelRunner for ThinkEosRetryRunner {
    fn kv_window(&self) -> usize {
        self.kv_pool.window
    }

    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        Ok(self.kv_pool.allocate_seq(prompt_tokens)?.0)
    }

    fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        self.kv_pool.reserve_positions(seq, add_tokens)
    }

    fn rollback_reserved_positions(&mut self, seq: &mut SeqKvState, orig_len: usize) {
        self.kv_pool.rollback_seq(seq, orig_len);
    }

    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.kv_pool.commit_prefix(seq, full_tokens, &[]);
    }

    fn free_seq(&mut self, seq: SeqKvState) {
        self.kv_pool.free_seq(seq);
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
        if !self.spec_draft_in_think
            || max_draft < 2
            || self.think_body.len() < 3
            || history.contains(&self.think_close_id)
            || anchor_tok != self.think_body[0]
        {
            return Ok(Vec::new());
        }
        Ok(vec![
            DraftCandidate {
                token_id: self.think_body[1],
                q_dist: vec![(self.think_body[1], 1.0)],
            },
            DraftCandidate {
                token_id: self.think_body[2],
                q_dist: vec![(self.think_body[2], 1.0)],
            },
        ])
    }

    fn finish_spec_verify(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        _accepted_row: usize,
        _all_swa_slots: &[usize],
        _rollback_from: usize,
    ) -> Result<(), String> {
        self.kv_pool.rollback_seq(seq, new_len);
        Ok(())
    }

    fn step_batch(
        &mut self,
        _tokens: &[i32],
        _positions: &[i32],
        tok_histories: &[&[i32]],
        _seq_states: &[&SeqKvState],
        _phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        if logit_rows.is_empty() {
            return Ok(Vec::new());
        }
        let mut logits = vec![-10.0f32; logit_rows.len() * self.vocab];
        for (out_i, &bi) in logit_rows.iter().enumerate() {
            let hist = tok_histories[bi];
            let chosen = if let Some(close_pos) = hist.iter().rposition(|&t| t == self.think_close_id) {
                let ans_seen = hist.len().saturating_sub(close_pos + 1);
                if ans_seen < self.answer_seq.len() {
                    self.answer_seq[ans_seen]
                } else {
                    self.eos_token
                }
            } else {
                let think_seen = hist.len().saturating_sub(self.prompt_len);
                if think_seen < self.think_body.len() {
                    self.think_body[think_seen]
                } else {
                    self.eos_token
                }
            };
            let cid = (chosen as usize).min(self.vocab - 1);
            logits[out_i * self.vocab + cid] = 20.0;
        }
        Ok(logits)
    }
}

pub(super) fn run_wave12_passage_loop_and_think_eos_retry_dst(
    seed: u64,
    is_heavy: bool,
) -> Result<u64, SimFailure> {
    let scenario = "wave12_passage_loop_and_think_eos_retry_dst";
    let mut rng = SimRng::new(seed ^ 0x57A1_2E05);
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        THINK_PASSAGE_NGRAM == 16
            && THINK_PASSAGE_WINDOW == 2000
            && THINK_PASSAGE_HISTORY_CAP == 8192
            && THINK_PASSAGE_CHECK_STRIDE == 256
            && THINK_PASSAGE_MIN_OCCURRENCES == 3
            && (THINK_PASSAGE_COVERAGE_THRESHOLD - 0.30).abs() < 1e-6
            && THINK_SINGLE_TOK_RUN_THRESHOLD == 64,
        "Wave-12 passage loop constants match spec (16-gram, 2000 win, >=3x, >=30%, 64x single-tok run)",
        || {
            format!(
                "ng={THINK_PASSAGE_NGRAM} win={THINK_PASSAGE_WINDOW} min={THINK_PASSAGE_MIN_OCCURRENCES} thr={THINK_PASSAGE_COVERAGE_THRESHOLD} run={THINK_SINGLE_TOK_RUN_THRESHOLD}"
            )
        },
    )?;
    checks += 1;

    let run_tok = 50 + rng.next_usize(400) as i32;
    let mut short_run: Vec<i32> = (0..32).map(|i| 600 + (i as i32)).collect();
    short_run.extend(core::iter::repeat_n(run_tok, THINK_SINGLE_TOK_RUN_THRESHOLD - 1));
    let mut exact_run = short_run.clone();
    exact_run.push(run_tok);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        detect_think_passage_loop(&short_run).is_none()
            && detect_think_passage_loop(&exact_run) == Some(1.0),
        "detect_think_passage_loop ignores 63x run and triggers Some(1.0) at 64x single-token run",
        || {
            format!(
                "short={:?} exact={:?}",
                detect_think_passage_loop(&short_run),
                detect_think_passage_loop(&exact_run)
            )
        },
    )?;
    checks += 1;

    let passage_len = 240usize;
    let passage: Vec<i32> = (0..passage_len)
        .map(|i| 10_000 + ((i * 31 + (seed as usize)) % 20_000) as i32)
        .collect();
    let mut pos_seq = Vec::with_capacity(THINK_PASSAGE_WINDOW + 32);
    for r in 0..3usize {
        pos_seq.extend_from_slice(&passage);
        let gap = 420 + (r * 17);
        for g in 0..gap {
            pos_seq.push(40_000 + (r as i32) * 2000 + (g as i32) + ((seed & 0xff) as i32));
        }
    }
    let pos_cov = detect_think_passage_loop(&pos_seq);
    let pos_short = detect_think_passage_loop(&pos_seq[..THINK_PASSAGE_WINDOW - 1]);
    let pos_exact_period = detect_think_repetition_loop(&pos_seq);

    let mut two_occ = Vec::with_capacity(THINK_PASSAGE_WINDOW + 32);
    for r in 0..2usize {
        two_occ.extend_from_slice(&passage);
        for g in 0..800usize {
            two_occ.push(70_000 + (r as i32) * 3000 + (g as i32));
        }
    }
    let two_res = detect_think_passage_loop(&two_occ);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        pos_exact_period.is_none()
            && pos_short.is_none()
            && pos_cov.is_some_and(|c| c >= THINK_PASSAGE_COVERAGE_THRESHOLD && c <= 1.0)
            && two_res.is_none(),
        "detect_think_passage_loop catches 16-tok >=3x >=30% passage loops missed by <=64 periodic detector and rejects <3x or <2000-tok windows",
        || format!("pos={pos_cov:?} short={pos_short:?} rep={pos_exact_period:?} two={two_res:?}"),
    )?;
    checks += 1;

    let mut varied = Vec::with_capacity(4096);
    let mut prev = -1i32;
    for i in 0..4096usize {
        let mut t = if i % 29 < 4 {
            100 + ((i % 29) as i32)
        } else {
            1000 + rng.next_usize(16_000) as i32
        };
        if t == prev {
            t += 1;
        }
        prev = t;
        varied.push(t);
    }
    let varied_res = detect_think_passage_loop(&varied);
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        varied_res.is_none(),
        "detect_think_passage_loop has 0 false positives on 4096 tokens of varied reasoning across all seeds",
        || format!("varied_res={varied_res:?}"),
    )?;
    checks += 1;

    let tg = ThinkGuardConfig {
        think_open_id: Some(900),
        think_close_id: Some(901),
        wrap_tokens: vec![910, 911, 901],
        wrap_frac: DEFAULT_THINK_WRAP_FRAC,
        enable_loop_break: true,
    };
    let think_body = vec![
        100 + rng.next_usize(50) as i32,
        160 + rng.next_usize(50) as i32,
        220 + rng.next_usize(50) as i32,
    ];
    let ans_seq = vec![300 + rng.next_usize(40) as i32, 350 + rng.next_usize(40) as i32];
    let eos_tok = 999i32;
    let prompt_open = vec![10, 11, 12, 900];

    for (mode_i, &use_spec) in [false, true].iter().enumerate() {
        let runner = ThinkEosRetryRunner::new(
            1024,
            prompt_open.len(),
            901,
            think_body.clone(),
            ans_seq.clone(),
            eos_tok,
            use_spec,
        );
        let metrics = Arc::new(EngineMetrics::default());
        let mut sched = Scheduler::new(runner, SchedulerConfig::default(), Arc::clone(&metrics))
            .with_think_guard(tg.clone());
        let (tx, rx) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        sched
            .submit(RequestSubmission {
                req_id: 100 + mode_i as u64,
                priority: Priority::Interactive,
                prompt_tokens: prompt_open.clone(),
                sampling: SamplingParams {
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: 0,
                    max_tokens: 64,
                    seed,
                    stop_tokens: vec![eos_tok],
                    ..Default::default()
                },
                tx,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, (10 + mode_i) as u64, "submit eos retry", e))?;
        for _ in 0..80 {
            if sched
                .step()
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, (10 + mode_i) as u64, "eos retry step", e))?
                == 0
            {
                break;
            }
        }
        let mut toks = Vec::new();
        let mut fr = None;
        while let Ok(ev) = rx.try_recv() {
            if let Some(tid) = ev.token_id() {
                toks.push(tid);
            }
            if ev.is_finished() {
                fr = ev.finish_reason();
            }
        }
        let mut expected = think_body.clone();
        expected.push(901);
        expected.extend_from_slice(&ans_seq);
        expected.push(eos_tok);
        let spec_ok = if use_spec {
            metrics.spec_verify_steps_total.load(Ordering::Relaxed) >= 1
                && metrics.spec_accepted_tokens_total.load(Ordering::Relaxed) >= 2
        } else {
            metrics.spec_verify_steps_total.load(Ordering::Relaxed) == 0
        };
        check_invariant(
            SUITE,
            scenario,
            seed,
            (10 + mode_i) as u64,
            toks == expected
                && fr == Some(FinishReason::Stop)
                && metrics.think_close_retried_total.load(Ordering::Relaxed) == 1
                && metrics.render_prometheus().contains("ti_think_close_retried_total 1")
                && spec_ok
                && sched.runner.kv_pool.check_invariants().is_ok(),
            "try_intercept_think_eos injects single </think> on premature think EOS, preserves committed spec drafts, resumes answer, and increments ti_think_close_retried_total",
            || {
                format!(
                    "use_spec={use_spec} toks={toks:?} exp={expected:?} fr={fr:?} retried={} spec_steps={} spec_acc={}",
                    metrics.think_close_retried_total.load(Ordering::Relaxed),
                    metrics.spec_verify_steps_total.load(Ordering::Relaxed),
                    metrics.spec_accepted_tokens_total.load(Ordering::Relaxed)
                )
            },
        )?;
        checks += 1;
    }

    let runner_2eos = ThinkEosRetryRunner::new(
        1024,
        prompt_open.len(),
        901,
        think_body.clone(),
        Vec::new(),
        eos_tok,
        false,
    );
    let m_2eos = Arc::new(EngineMetrics::default());
    let mut sched_2eos = Scheduler::new(runner_2eos, SchedulerConfig::default(), Arc::clone(&m_2eos))
        .with_think_guard(tg.clone());
    let (tx2, rx2) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
    sched_2eos
        .submit(RequestSubmission {
            req_id: 102,
            priority: Priority::Interactive,
            prompt_tokens: prompt_open.clone(),
            sampling: SamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                max_tokens: 32,
                seed,
                stop_tokens: vec![eos_tok],
                ..Default::default()
            },
            tx: tx2,
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12, "submit 2eos", e))?;
    for _ in 0..40 {
        if sched_2eos
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12, "second eos step", e))?
            == 0
        {
            break;
        }
    }
    let mut toks_2eos = Vec::new();
    let mut fr_2eos = None;
    while let Ok(ev) = rx2.try_recv() {
        if let Some(tid) = ev.token_id() {
            toks_2eos.push(tid);
        }
        if ev.is_finished() {
            fr_2eos = ev.finish_reason();
        }
    }
    let mut exp_2eos = think_body.clone();
    exp_2eos.push(901);
    exp_2eos.push(eos_tok);
    check_invariant(
        SUITE,
        scenario,
        seed,
        12,
        toks_2eos == exp_2eos
            && fr_2eos == Some(FinishReason::Stop)
            && m_2eos.think_close_retried_total.load(Ordering::Relaxed) == 1,
        "try_intercept_think_eos is single-shot: immediate second EOS after </think> terminates cleanly",
        || format!("toks={toks_2eos:?} fr={fr_2eos:?} retried={}", m_2eos.think_close_retried_total.load(Ordering::Relaxed)),
    )?;
    checks += 1;

    let runner_tight = ThinkEosRetryRunner::new(
        1024,
        prompt_open.len(),
        901,
        think_body.clone(),
        ans_seq.clone(),
        eos_tok,
        false,
    );
    let m_tight = Arc::new(EngineMetrics::default());
    let mut sched_tight = Scheduler::new(runner_tight, SchedulerConfig::default(), Arc::clone(&m_tight))
        .with_think_guard(tg.clone());
    let (tx3, rx3) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
    sched_tight
        .submit(RequestSubmission {
            req_id: 103,
            priority: Priority::Interactive,
            prompt_tokens: prompt_open,
            sampling: SamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                max_tokens: think_body.len() + 1,
                seed,
                stop_tokens: vec![eos_tok],
                ..Default::default()
            },
            tx: tx3,
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 13, "submit tight", e))?;
    for _ in 0..20 {
        if sched_tight
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 13, "tight cap step", e))?
            == 0
        {
            break;
        }
    }
    let mut toks_tight = Vec::new();
    let mut fr_tight = None;
    while let Ok(ev) = rx3.try_recv() {
        if let Some(tid) = ev.token_id() {
            toks_tight.push(tid);
        }
        if ev.is_finished() {
            fr_tight = ev.finish_reason();
        }
    }
    let mut exp_tight = think_body.clone();
    exp_tight.push(eos_tok);
    check_invariant(
        SUITE,
        scenario,
        seed,
        13,
        toks_tight == exp_tight
            && fr_tight == Some(FinishReason::Stop)
            && m_tight.think_close_retried_total.load(Ordering::Relaxed) == 0,
        "try_intercept_think_eos skips retry when remaining max_tokens < 2",
        || format!("toks={toks_tight:?} fr={fr_tight:?} retried={}", m_tight.think_close_retried_total.load(Ordering::Relaxed)),
    )?;
    checks += 1;

    let prompt_nothink = vec![10, 11, 900, 901];
    let runner_nt = ThinkEosRetryRunner::new(
        1024,
        prompt_nothink.len(),
        -1,
        think_body,
        Vec::new(),
        eos_tok,
        false,
    );
    let m_nt = Arc::new(EngineMetrics::default());
    let mut sched_nt = Scheduler::new(runner_nt, SchedulerConfig::default(), Arc::clone(&m_nt))
        .with_think_guard(tg.clone());
    let (tx4, rx4) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
    sched_nt
        .submit(RequestSubmission {
            req_id: 104,
            priority: Priority::Interactive,
            prompt_tokens: prompt_nothink,
            sampling: SamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                max_tokens: 32,
                seed,
                stop_tokens: vec![eos_tok],
                ..Default::default()
            },
            tx: tx4,
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 14, "submit nothink eos", e))?;
    for _ in 0..20 {
        if sched_nt
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 14, "nothink eos step", e))?
            == 0
        {
            break;
        }
    }
    let mut nt_fr = None;
    while let Ok(ev) = rx4.try_recv() {
        if ev.is_finished() {
            nt_fr = ev.finish_reason();
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        14,
        nt_fr == Some(FinishReason::Stop)
            && m_nt.think_close_retried_total.load(Ordering::Relaxed) == 0,
        "try_intercept_think_eos does not fire when prompt starts outside think (NoThink)",
        || format!("fr={nt_fr:?} retried={}", m_nt.think_close_retried_total.load(Ordering::Relaxed)),
    )?;
    checks += 1;

    if !is_heavy {
        return Ok(checks);
    }

    let para: Vec<i32> = (0..240)
        .map(|i| 100 + ((i * 19 + (seed as usize)) % 700) as i32)
        .collect();
    let mut sched_para_seq = Vec::with_capacity(2400);
    for r in 0..4usize {
        sched_para_seq.extend_from_slice(&para);
        for g in 0..(360 + r * 23) {
            sched_para_seq.push(50 + ((r * 37 + g * 13 + (seed as usize)) % 800) as i32);
        }
    }
    let runner_pl = HermesGuardAndSwaRunner::new(1024, 128, 901, sched_para_seq, ans_seq.clone(), eos_tok);
    let m_pl = Arc::new(EngineMetrics::default());
    let mut sched_pl = Scheduler::new(runner_pl, SchedulerConfig::default(), Arc::clone(&m_pl))
        .with_think_guard(tg);
    let (tx_pl, rx_pl) = mpsc::sync_channel(4200);
    sched_pl
        .submit(RequestSubmission {
            req_id: 105,
            priority: Priority::Interactive,
            prompt_tokens: vec![10, 11, 12, 900],
            sampling: SamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                max_tokens: 4096,
                seed,
                stop_tokens: vec![eos_tok],
                ..Default::default()
            },
            tx: tx_pl,
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 15, "submit passage loop", e))?;
    for _ in 0..3000 {
        if sched_pl
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 15, "passage loop sched step", e))?
            == 0
        {
            break;
        }
    }
    let mut pl_toks = Vec::new();
    let mut pl_fr = None;
    while let Ok(ev) = rx_pl.try_recv() {
        if let Some(tid) = ev.token_id() {
            pl_toks.push(tid);
        }
        if ev.is_finished() {
            pl_fr = ev.finish_reason();
        }
    }
    let mut ans_plus_eos = ans_seq;
    ans_plus_eos.push(eos_tok);
    check_invariant(
        SUITE,
        scenario,
        seed,
        15,
        m_pl.think_loop_broken_total.load(Ordering::Relaxed) == 1
            && m_pl.think_soft_closed_total.load(Ordering::Relaxed) == 0
            && pl_toks.len() < 2560
            && pl_toks.ends_with(&ans_plus_eos)
            && pl_fr == Some(FinishReason::Stop)
            && sched_pl.runner.kv_pool.check_invariants().is_ok(),
        "Scheduler breaks non-periodic 240-token passage loop via detect_think_passage_loop before soft-close budget and resumes clean answer",
        || {
            format!(
                "lb={} sc={} len={} fr={pl_fr:?}",
                m_pl.think_loop_broken_total.load(Ordering::Relaxed),
                m_pl.think_soft_closed_total.load(Ordering::Relaxed),
                pl_toks.len()
            )
        },
    )?;
    checks += 1;

    Ok(checks)
}
