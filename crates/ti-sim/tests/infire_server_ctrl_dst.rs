#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use ti_format::json::{parse_json, JVal};
use ti_kv::SeqKvState;
use ti_sched::{
    FinishReason, MockModelRunner, ModelRunner, Priority, RunnerStepMetrics, SamplingParams,
    SchedulerConfig,
};
use ti_server::http::{
    bind_and_run_background, control_channel, dispatch_request_to_writer,
    dispatch_request_to_writer_with_probe, parse_sampling_checked, parse_sampling_penalties,
    CancelOnDrop, ControlCommand, DisconnectProbe, EngineHandle, HttpRequest, ServerConfig,
    SubmitError, MAX_CONTROL_QUEUE,
};
use ti_server::telemetry::{EngineKind, PhaseMetricsSnapshot, PhaseTelemetryData};
use ti_server::tokenizer::{Hy4Tokenizer, HY4_EOS_ID};
use ti_sim::harness::{check_invariant, SimConfig, SimFailure, SimRng};

const SUITE: &str = "infire_server_ctrl_dst";

struct StepGate {
    state: Mutex<(usize, usize, usize)>,
    cv: Condvar,
}

impl StepGate {
    fn new(released: bool) -> Arc<Self> {
        let limit = if released { usize::MAX } else { 0 };
        Arc::new(Self {
            state: Mutex::new((limit, 0, 0)),
            cv: Condvar::new(),
        })
    }

    fn on_step_enter(&self) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.1 = g.1.saturating_add(1);
        self.cv.notify_all();
        let deadline = Instant::now() + Duration::from_secs(5);
        while g.1 > g.0 {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let (ng, _) = self
                .cv
                .wait_timeout(g, deadline.saturating_duration_since(now))
                .unwrap_or_else(|e| e.into_inner());
            g = ng;
        }
    }

    fn allow_up_to(&self, limit: usize) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.0 = limit;
        self.cv.notify_all();
    }

    fn on_free(&self) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.2 = g.2.saturating_add(1);
        self.cv.notify_all();
    }

    fn wait_entered(&self, min_entered: usize) -> bool {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let deadline = Instant::now() + Duration::from_secs(3);
        while g.1 < min_entered {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (ng, _) = self
                .cv
                .wait_timeout(g, deadline.saturating_duration_since(now))
                .unwrap_or_else(|e| e.into_inner());
            g = ng;
        }
        true
    }

    fn wait_freed(&self, min_freed: usize) -> bool {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let deadline = Instant::now() + Duration::from_secs(3);
        while g.2 < min_freed {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (ng, _) = self
                .cv
                .wait_timeout(g, deadline.saturating_duration_since(now))
                .unwrap_or_else(|e| e.into_inner());
            g = ng;
        }
        true
    }

    fn entered_count(&self) -> usize {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).1
    }

    fn release(&self) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.0 = usize::MAX;
        self.cv.notify_all();
    }
}

struct CountingGatedRunner {
    inner: MockModelRunner,
    gate: Arc<StepGate>,
    allocs: Arc<AtomicUsize>,
    frees: Arc<AtomicUsize>,
    step_calls: Arc<AtomicUsize>,
    step_tokens_total: Arc<AtomicUsize>,
}

impl CountingGatedRunner {
    fn new(
        vocab: usize,
        reply: Vec<i32>,
        gate: Arc<StepGate>,
    ) -> (Self, Arc<AtomicUsize>, Arc<AtomicUsize>, Arc<AtomicUsize>, Arc<AtomicUsize>) {
        let allocs = Arc::new(AtomicUsize::new(0));
        let frees = Arc::new(AtomicUsize::new(0));
        let step_calls = Arc::new(AtomicUsize::new(0));
        let step_tokens_total = Arc::new(AtomicUsize::new(0));
        let r = Self {
            inner: MockModelRunner::new(vocab, reply, HY4_EOS_ID),
            gate,
            allocs: Arc::clone(&allocs),
            frees: Arc::clone(&frees),
            step_calls: Arc::clone(&step_calls),
            step_tokens_total: Arc::clone(&step_tokens_total),
        };
        (r, allocs, frees, step_calls, step_tokens_total)
    }
}

impl ModelRunner for CountingGatedRunner {
    fn on_worker_start(&mut self) -> Result<(), String> {
        self.inner.on_worker_start()
    }

    fn kv_window(&self) -> usize {
        self.inner.kv_window()
    }

    fn take_step_metrics(&mut self) -> RunnerStepMetrics {
        self.inner.take_step_metrics()
    }

    fn flush_profile(&self) {
        self.inner.flush_profile();
    }

    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        let res = self.inner.allocate_seq(prompt_tokens)?;
        self.allocs.fetch_add(1, Ordering::AcqRel);
        Ok(res)
    }

    fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        self.inner.reserve_positions(seq, add_tokens)
    }

    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.inner.commit_prefix(seq, full_tokens);
    }

    fn free_seq(&mut self, seq: SeqKvState) {
        self.inner.free_seq(seq);
        self.frees.fetch_add(1, Ordering::AcqRel);
        self.gate.on_free();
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
        self.step_calls.fetch_add(1, Ordering::AcqRel);
        self.step_tokens_total
            .fetch_add(tokens.len(), Ordering::AcqRel);
        self.gate.on_step_enter();
        self.inner
            .step_batch(tokens, positions, tok_histories, seq_states, phys_slots, logit_rows)
    }
}

impl PhaseMetricsSnapshot for CountingGatedRunner {
    fn engine_kind(&self) -> EngineKind {
        EngineKind::Mock
    }

    fn phase_metrics_snapshot(&self) -> PhaseTelemetryData {
        PhaseTelemetryData {
            engine: EngineKind::Mock,
            ..PhaseTelemetryData::default()
        }
    }
}

struct PenaltyLogitsRunner {
    inner: MockModelRunner,
    vocab: usize,
}

impl PenaltyLogitsRunner {
    fn new(vocab: usize) -> Self {
        Self {
            inner: MockModelRunner::new(vocab, vec![b'a' as i32], HY4_EOS_ID),
            vocab,
        }
    }
}

impl ModelRunner for PenaltyLogitsRunner {
    fn vocab_size(&self) -> usize {
        self.vocab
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

    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.inner.commit_prefix(seq, full_tokens);
    }

    fn free_seq(&mut self, seq: SeqKvState) {
        self.inner.free_seq(seq);
    }

    fn step_batch(
        &mut self,
        _tokens: &[i32],
        _positions: &[i32],
        _tok_histories: &[&[i32]],
        _seq_states: &[&SeqKvState],
        _phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; logit_rows.len() * self.vocab];
        for r in 0..logit_rows.len() {
            let base = r * self.vocab;
            out[base + (b'a' as usize)] = 10.0;
            out[base + (b'b' as usize)] = 9.0;
        }
        Ok(out)
    }
}

impl PhaseMetricsSnapshot for PenaltyLogitsRunner {}

struct AtomicDisconnectProbe {
    disconnected: Arc<AtomicBool>,
}

impl DisconnectProbe for AtomicDisconnectProbe {
    fn is_disconnected(&self) -> bool {
        self.disconnected.load(Ordering::Acquire)
    }
}

struct FailAfterWriter {
    buf: Vec<u8>,
    ops_remaining: usize,
    failed: bool,
}

impl FailAfterWriter {
    fn with_limit(limit: usize) -> Self {
        Self {
            buf: Vec::new(),
            ops_remaining: limit,
            failed: false,
        }
    }
}

impl Write for FailAfterWriter {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.ops_remaining == 0 {
            self.failed = true;
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "injected SSE disconnect",
            ));
        }
        self.ops_remaining -= 1;
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.ops_remaining == 0 {
            self.failed = true;
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "injected SSE flush disconnect",
            ));
        }
        self.ops_remaining -= 1;
        Ok(())
    }
}

fn wait_until<F: Fn() -> bool>(timeout: Duration, pred: F) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        if pred() {
            return true;
        }
        let now = Instant::now();
        if now >= deadline {
            return pred();
        }
        let step = (deadline - now).min(Duration::from_millis(2));
        thread::park_timeout(step);
    }
}

fn verify_metrics_format(
    scenario: &'static str,
    seed: u64,
    step: u64,
    prom: &str,
) -> Result<(), SimFailure> {
    let required = [
        "tiberius_infer_control_queue_depth ",
        "tiberius_infer_control_queue_capacity ",
        "tiberius_infer_control_commands_sent_total ",
        "tiberius_infer_control_commands_drained_total ",
        "tiberius_infer_control_commands_dropped_total ",
        "tiberius_infer_control_cancels_requested_total ",
        "tiberius_infer_control_cancels_applied_total ",
        "tiberius_infer_control_disconnect_cancels_total ",
        "tiberius_infer_control_snapshot_drains_total ",
        "ti_kv_preemptions_total ",
        "ti_kv_budget_deferrals_total ",
        "ti_requests_cancelled_total ",
    ];
    for needle in required {
        check_invariant(
            SUITE,
            scenario,
            seed,
            step,
            prom.contains(needle),
            "Prometheus /metrics contains required control and scheduler series",
            || format!("missing={needle} body={prom}"),
        )?;
    }

    let mut seen_types = BTreeSet::new();
    for raw in prom.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("# TYPE ") {
            let name = rest.split_whitespace().next().unwrap_or("");
            check_invariant(
                SUITE,
                scenario,
                seed,
                step,
                !name.is_empty() && seen_types.insert(name.to_string()),
                "Prometheus /metrics has zero duplicate # TYPE declarations",
                || format!("duplicate TYPE for {name}"),
            )?;
            continue;
        }
        if line.starts_with('#') {
            continue;
        }
        let val_str = line.split_whitespace().last().unwrap_or("");
        let parsed = val_str.parse::<f64>();
        let ok = matches!(parsed, Ok(v) if v.is_finite() && v >= 0.0);
        check_invariant(
            SUITE,
            scenario,
            seed,
            step,
            ok,
            "every Prometheus sample value is finite non-negative",
            || format!("bad line={line}"),
        )?;
    }
    Ok(())
}

fn make_post_request(path: &str, body: &str) -> HttpRequest {
    HttpRequest {
        method: "POST".to_string(),
        path: path.to_string(),
        headers: vec![("content-type".to_string(), "application/json".to_string())],
        body: body.as_bytes().to_vec(),
        close_conn: true,
    }
}

fn run_bmc_control_channel_snapshot_and_bounds() -> Result<(), SimFailure> {
    let scenario = "bmc_control_channel_snapshot_and_bounds";
    check_invariant(
        SUITE,
        scenario,
        0,
        0,
        control_channel(0).is_err(),
        "control_channel(0) rejects zero capacity",
        || "expected Err for cap=0".to_string(),
    )?;

    let mut step = 1u64;
    for cap in [1usize, 2, 4, 8] {
        let (tx, mut rx) = control_channel(cap)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "control_channel", e))?;
        for i in 0..cap {
            let ok = tx.try_send(ControlCommand::Cancel { req_id: i as u64 + 1 });
            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                ok && tx.queue_depth() == i + 1,
                "Cancel succeeds up to exact control_channel capacity",
                || format!("cap={cap} i={i} ok={ok} depth={}", tx.queue_depth()),
            )?;
        }
        for extra in 0..3usize {
            let ok = tx.try_send(ControlCommand::Cancel {
                req_id: 1000 + extra as u64,
            });
            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                !ok && tx.queue_depth() == cap,
                "Cancel beyond capacity fails non-blocking without growing depth",
                || format!("cap={cap} extra={extra} ok={ok} depth={}", tx.queue_depth()),
            )?;
        }
        let shut_ok = tx.try_send(ControlCommand::Shutdown);
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            shut_ok && tx.queue_depth() == cap + 1,
            "Shutdown succeeds via reserved slot even when Cancel queue is 100% saturated",
            || format!("cap={cap} shut_ok={shut_ok} depth={}", tx.queue_depth()),
        )?;
        let mut got = Vec::new();
        let drained = rx.drain_snapshot(|c| got.push(c));
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            drained == cap + 1
                && got.len() == cap + 1
                && got.last() == Some(&ControlCommand::Shutdown)
                && rx.queue_depth() == 0,
            "drain_snapshot drains all queued Cancels plus reserved Shutdown in FIFO order",
            || format!("cap={cap} drained={drained} got={got:?} depth={}", rx.queue_depth()),
        )?;
        let stats = tx.stats();
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            stats.queue_capacity == cap
                && stats.commands_sent_total == (cap + 1) as u64
                && stats.commands_drained_total == (cap + 1) as u64
                && stats.commands_dropped_total == 3
                && stats.cancels_requested_total == (cap + 3) as u64
                && stats.snapshot_drains_total == 1,
            "ControlChannelStats counters match exact sent/drained/dropped counts",
            || format!("stats={stats:?}"),
        )?;
        step += 1;

        for prefill in 1..=cap {
            for re_inject in 1..=(cap + 2) {
                let (stx, mut srx) = control_channel(cap)
                    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "control_channel", e))?;
                for k in 0..prefill {
                    let ok = stx.try_send(ControlCommand::Cancel { req_id: k as u64 + 1 });
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        step,
                        ok,
                        "prefill Cancel succeeds",
                        || format!("cap={cap} prefill={prefill} k={k}"),
                    )?;
                }
                let mut seen_first = Vec::new();
                let mut injected = 0usize;
                let tx_clone = stx.clone();
                let first_drained = srx.drain_snapshot(|cmd| {
                    seen_first.push(cmd);
                    if injected < re_inject {
                        let _ = tx_clone.try_send(ControlCommand::Cancel {
                            req_id: 10_000 + injected as u64,
                        });
                        injected += 1;
                    }
                });
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    first_drained == prefill && seen_first.len() == prefill,
                    "snapshot-bounded drain_snapshot never exceeds initial snapshot count under sustained arrival",
                    || {
                        format!(
                            "cap={cap} prefill={prefill} re_inject={re_inject} first_drained={first_drained}"
                        )
                    },
                )?;
                let mut remaining = Vec::new();
                while srx.queue_depth() > 0 {
                    let d = srx.drain_snapshot(|c| remaining.push(c));
                    if d == 0 {
                        break;
                    }
                }
                let st = stx.stats();
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    srx.queue_depth() == 0
                        && st.commands_sent_total == st.commands_drained_total
                        && (seen_first.len() + remaining.len()) as u64 == st.commands_drained_total,
                    "subsequent snapshot drains flush newly arrived commands cleanly without loss",
                    || format!("stats={st:?} first={} rem={}", seen_first.len(), remaining.len()),
                )?;
                step += 1;
            }
        }
    }
    Ok(())
}

fn run_bmc_http_sampling_penalties() -> Result<(), SimFailure> {
    let scenario = "bmc_http_sampling_penalties";
    let stops = [HY4_EOS_ID];
    let mut step = 0u64;

    let empty = JVal::Obj(BTreeMap::new());
    let def = parse_sampling_checked(&empty, &stops)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "default sampling", e))?;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        def.repetition_penalty == 1.0
            && def.presence_penalty == 0.0
            && def.frequency_penalty == 0.0,
        "omitted sampling penalties default to 1.0 / 0.0 / 0.0",
        || format!("def={def:?}"),
    )?;
    step += 1;

    let invalid_rep = [
        JVal::Int(0),
        JVal::Int(-1),
        JVal::Float(0.0),
        JVal::Float(-0.0),
        JVal::Float(-0.001),
        JVal::Float(1e-50),
        JVal::Float(1e40),
        JVal::Float(f64::NAN),
        JVal::Float(f64::INFINITY),
        JVal::Float(f64::NEG_INFINITY),
        JVal::Bool(true),
        JVal::Str("1.2".to_string()),
        JVal::Arr(Vec::new()),
        JVal::Obj(BTreeMap::new()),
    ];
    for bad in &invalid_rep {
        let mut obj = BTreeMap::new();
        obj.insert("repetition_penalty".to_string(), bad.clone());
        let root = JVal::Obj(obj);
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            parse_sampling_checked(&root, &stops).is_err()
                && parse_sampling_penalties(&root).is_err(),
            "invalid repetition_penalty rejected",
            || format!("accepted bad repetition_penalty={bad:?}"),
        )?;
        step += 1;
    }

    let valid_rep = [
        (JVal::Null, 1.0f32),
        (JVal::Int(1), 1.0f32),
        (JVal::Int(2), 2.0f32),
        (JVal::Float(0.25), 0.25f32),
        (JVal::Float(1.15), 1.15f32),
        (JVal::Float(100.0), 100.0f32),
    ];
    for (val, exp) in &valid_rep {
        let mut obj = BTreeMap::new();
        obj.insert("repetition_penalty".to_string(), val.clone());
        let root = JVal::Obj(obj);
        let parsed = parse_sampling_checked(&root, &stops)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "valid repetition_penalty", e))?;
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            (parsed.repetition_penalty - *exp).abs() < 1e-6,
            "valid repetition_penalty preserved exactly",
            || format!("val={val:?} got={} exp={exp}", parsed.repetition_penalty),
        )?;
        step += 1;
    }

    let invalid_bounded = [
        JVal::Int(-3),
        JVal::Int(3),
        JVal::Float(-2.000_001),
        JVal::Float(2.000_001),
        JVal::Float(-1e40),
        JVal::Float(1e40),
        JVal::Float(f64::NAN),
        JVal::Float(f64::INFINITY),
        JVal::Float(f64::NEG_INFINITY),
        JVal::Bool(false),
        JVal::Str("0.5".to_string()),
        JVal::Arr(Vec::new()),
        JVal::Obj(BTreeMap::new()),
    ];
    for key in ["presence_penalty", "frequency_penalty"] {
        for bad in &invalid_bounded {
            let mut obj = BTreeMap::new();
            obj.insert(key.to_string(), bad.clone());
            let root = JVal::Obj(obj);
            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                parse_sampling_checked(&root, &stops).is_err(),
                "invalid presence/frequency penalty rejected",
                || format!("key={key} accepted bad={bad:?}"),
            )?;
            step += 1;
        }
        let valid_bounded = [
            (JVal::Null, 0.0f32),
            (JVal::Int(-2), -2.0f32),
            (JVal::Int(0), 0.0f32),
            (JVal::Int(2), 2.0f32),
            (JVal::Float(-2.0), -2.0f32),
            (JVal::Float(-0.0), 0.0f32),
            (JVal::Float(0.75), 0.75f32),
            (JVal::Float(2.0), 2.0f32),
        ];
        for (val, exp) in &valid_bounded {
            let mut obj = BTreeMap::new();
            obj.insert(key.to_string(), val.clone());
            let root = JVal::Obj(obj);
            let parsed = parse_sampling_checked(&root, &stops)
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "valid bounded penalty", e))?;
            let got = if key == "presence_penalty" {
                parsed.presence_penalty
            } else {
                parsed.frequency_penalty
            };
            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                (got - *exp).abs() < 1e-6 && !(got == 0.0 && got.is_sign_negative()),
                "valid presence/frequency penalty preserved and -0.0 normalized",
                || format!("key={key} val={val:?} got={got} exp={exp}"),
            )?;
            step += 1;
        }
    }

    let tok = Hy4Tokenizer::mock_tokenizer();
    let runner = PenaltyLogitsRunner::new(tok.vocab_size());
    let engine = EngineHandle::try_spawn(
        runner,
        SchedulerConfig {
            max_slots: 2,
            max_batch_tokens: 128,
            prefill_chunk_size: 128,
            ..SchedulerConfig::default()
        },
        tok,
        ServerConfig {
            model_id: "penalty-mock".to_string(),
            max_context: 1024,
            vram_experts_loaded: 0,
            total_vram_bytes: 0,
        },
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "spawn penalty engine", e))?;

    let bad_http_cases = [
        (
            "/v1/chat/completions",
            r#"{"model":"penalty-mock","messages":[{"role":"user","content":"aaaa"}],"repetition_penalty":0.0}"#,
        ),
        (
            "/v1/chat/completions",
            r#"{"model":"penalty-mock","messages":[{"role":"user","content":"aaaa"}],"presence_penalty":2.5}"#,
        ),
        (
            "/v1/chat/completions",
            r#"{"model":"penalty-mock","messages":[{"role":"user","content":"aaaa"}],"frequency_penalty":-2.5}"#,
        ),
        (
            "/v1/chat/completions",
            r#"{"model":"penalty-mock","messages":[{"role":"user","content":"aaaa"}],"repetition_penalty":"bad"}"#,
        ),
        (
            "/v1/messages",
            r#"{"model":"penalty-mock","max_tokens":1,"messages":[{"role":"user","content":"aaaa"}],"repetition_penalty":-1.0}"#,
        ),
        (
            "/v1/messages",
            r#"{"model":"penalty-mock","max_tokens":1,"messages":[{"role":"user","content":"aaaa"}],"presence_penalty":3.0}"#,
        ),
        (
            "/v1/messages",
            r#"{"model":"penalty-mock","max_tokens":1,"messages":[{"role":"user","content":"aaaa"}],"frequency_penalty":true}"#,
        ),
    ];
    for (path, body) in bad_http_cases {
        let req = make_post_request(path, body);
        let mut out = Vec::new();
        let _ = dispatch_request_to_writer(&req, &mut out, &engine);
        let text = String::from_utf8_lossy(&out);
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            text.starts_with("HTTP/1.1 400 Bad Request")
                && engine.metrics.requests_total.load(Ordering::Relaxed) == 0,
            "invalid HTTP sampling penalties return 400 Bad Request before submission",
            || format!("path={path} body={body} resp={text}"),
        )?;
        step += 1;
    }

    let oai_cases = [
        (
            r#"{"model":"penalty-mock","enable_thinking":false,"temperature":0.0,"max_tokens":2,"messages":[{"role":"user","content":"aaaa"}]}"#,
            "aa",
        ),
        (
            r#"{"model":"penalty-mock","enable_thinking":false,"temperature":0.0,"max_tokens":2,"repetition_penalty":2.0,"messages":[{"role":"user","content":"aaaa"}]}"#,
            "ba",
        ),
        (
            r#"{"model":"penalty-mock","enable_thinking":false,"temperature":0.0,"max_tokens":2,"presence_penalty":2.0,"messages":[{"role":"user","content":"aaaa"}]}"#,
            "ab",
        ),
        (
            r#"{"model":"penalty-mock","enable_thinking":false,"temperature":0.0,"max_tokens":2,"frequency_penalty":2.0,"messages":[{"role":"user","content":"aaaa"}]}"#,
            "ab",
        ),
    ];
    for (body, expected_content) in oai_cases {
        let req = make_post_request("/v1/chat/completions", body);
        let mut out = Vec::new();
        let _ = dispatch_request_to_writer(&req, &mut out, &engine);
        let text = String::from_utf8(out)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "utf8 oai", e.to_string()))?;
        let (hdr, resp_body) = text.split_once("\r\n\r\n").ok_or_else(|| {
            SimFailure::new(SUITE, scenario, 0, step, "oai split", text.clone())
        })?;
        let jv = parse_json(resp_body.as_bytes(), true)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "oai json", e))?;
        let content = jv
            .get("choices")
            .and_then(|v| v.as_arr().ok())
            .and_then(|a| a.first())
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(|v| v.as_str().ok())
            .unwrap_or("");
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            hdr.starts_with("HTTP/1.1 200 OK") && content == expected_content,
            "OpenAI HTTP penalties distinguish repetition(prompt+gen) vs presence/frequency(gen-only) E2E",
            || format!("body={body} got={content:?} exp={expected_content:?}"),
        )?;
        step += 1;
    }

    let anth_cases = [
        (
            r#"{"model":"penalty-mock","thinking":{"type":"disabled"},"temperature":0.0,"max_tokens":2,"messages":[{"role":"user","content":"aaaa"}]}"#,
            "aa",
        ),
        (
            r#"{"model":"penalty-mock","thinking":{"type":"disabled"},"temperature":0.0,"max_tokens":2,"repetition_penalty":2.0,"messages":[{"role":"user","content":"aaaa"}]}"#,
            "ba",
        ),
        (
            r#"{"model":"penalty-mock","thinking":{"type":"disabled"},"temperature":0.0,"max_tokens":2,"presence_penalty":2.0,"messages":[{"role":"user","content":"aaaa"}]}"#,
            "ab",
        ),
    ];
    for (body, expected_text) in anth_cases {
        let req = make_post_request("/v1/messages", body);
        let mut out = Vec::new();
        let _ = dispatch_request_to_writer(&req, &mut out, &engine);
        let text = String::from_utf8(out)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "utf8 anth", e.to_string()))?;
        let (hdr, resp_body) = text.split_once("\r\n\r\n").ok_or_else(|| {
            SimFailure::new(SUITE, scenario, 0, step, "anth split", text.clone())
        })?;
        let jv = parse_json(resp_body.as_bytes(), true)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "anth json", e))?;
        let got_text = jv
            .get("content")
            .and_then(|v| v.as_arr().ok())
            .and_then(|a| a.first())
            .and_then(|b| b.get("text"))
            .and_then(|v| v.as_str().ok())
            .unwrap_or("");
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            hdr.starts_with("HTTP/1.1 200 OK") && got_text == expected_text,
            "Anthropic HTTP penalties distinguish repetition(prompt+gen) vs presence(gen-only) E2E",
            || format!("body={body} got={got_text:?} exp={expected_text:?}"),
        )?;
        step += 1;
    }

    engine.shutdown();
    Ok(())
}

fn run_dst_control_channel_saturated_submit(cfg: &SimConfig) -> Result<(), SimFailure> {
    let scenario = "dst_control_channel_saturated_submit";
    for &seed in &cfg.seeds {
        let mut rng = SimRng::new(seed ^ 0xC7E1_0001);
        let cap = rng.range_usize(2, 5);
        let chunk_sz = 4usize;
        let prompt_chunks = rng.range_usize(6, 10);
        let long_prompt: Vec<i32> = (0..(prompt_chunks * chunk_sz))
            .map(|i| 40 + ((i + (seed as usize)) % 40) as i32)
            .collect();

        let gate_a = StepGate::new(false);
        let tok_a = Hy4Tokenizer::mock_tokenizer();
        let (runner_a, allocs_a, frees_a, step_calls_a, _) = CountingGatedRunner::new(
            tok_a.vocab_size(),
            vec![b'o' as i32, b'k' as i32],
            Arc::clone(&gate_a),
        );
        let eng_a = EngineHandle::try_spawn_with_caps(
            runner_a,
            SchedulerConfig {
                max_slots: 1,
                max_batch_tokens: chunk_sz,
                prefill_chunk_size: chunk_sz,
                ..SchedulerConfig::default()
            },
            Arc::new(tok_a),
            ServerConfig {
                model_id: "ctrl-sat-a".to_string(),
                max_context: 1024,
                vram_experts_loaded: 0,
                total_vram_bytes: 0,
            },
            cap,
            MAX_CONTROL_QUEUE,
            0.80,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "spawn eng_a", e))?;

        let sampling = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 4,
            seed,
            stop_tokens: vec![HY4_EOS_ID],
            ..SamplingParams::default()
        };

        let (active_id, active_rx) = eng_a
            .try_submit(Priority::Interactive, long_prompt.clone(), sampling.clone())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "submit active", e.to_string()))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            gate_a.wait_entered(1),
            "active request entered prefill chunk 1",
            || format!("entered={}", gate_a.entered_count()),
        )?;

        let mut queued = Vec::new();
        for j in 0..(cap - 1) {
            let p = vec![60 + j as i32, 61 + j as i32, 62 + j as i32];
            let pair = eng_a
                .try_submit(Priority::Batch, p, sampling.clone())
                .map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, 3, "saturate submit_tx", e.to_string())
                })?;
            queued.push(pair);
        }
        let overflow = eng_a.try_submit(Priority::Interactive, vec![99, 100], sampling.clone());
        check_invariant(
            SUITE,
            scenario,
            seed,
            3,
            matches!(overflow, Err(SubmitError::QueueFull))
                && eng_a.actor_queue_depth() == cap,
            "submit_tx is 100% saturated before sending ControlCommand::Cancel",
            || format!("overflow={overflow:?} depth={}", eng_a.actor_queue_depth()),
        )?;

        let cancel_queued_idx = rng.range_usize(0, queued.len() - 1);
        let cancel_queued_id = queued[cancel_queued_idx].0;
        let c1 = eng_a.cancel_request(cancel_queued_id);
        let c2 = eng_a.cancel_request(active_id);
        check_invariant(
            SUITE,
            scenario,
            seed,
            4,
            c1 && c2,
            "ControlCommand::Cancel succeeds on ctrl_tx while submit_tx is 100% full",
            || format!("c1={c1} c2={c2}"),
        )?;

        gate_a.release();

        let mut active_cancelled = false;
        while let Ok(ev) = active_rx.recv_timeout(Duration::from_secs(3)) {
            if ev.finish_reason() == Some(FinishReason::Cancelled) {
                active_cancelled = true;
                break;
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            5,
            active_cancelled,
            "active mid-prefill request receives FinishReason::Cancelled",
            || format!("active_id={active_id}"),
        )?;

        for (idx, (qid, qrx)) in queued.into_iter().enumerate() {
            let mut got_reason = None;
            while let Ok(ev) = qrx.recv_timeout(Duration::from_secs(3)) {
                if ev.is_finished() {
                    got_reason = ev.finish_reason();
                    break;
                }
            }
            if idx == cancel_queued_idx {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    6,
                    got_reason == Some(FinishReason::Cancelled),
                    "queued-in-submit_rx cancelled request terminates as Cancelled without running",
                    || format!("qid={qid} reason={got_reason:?}"),
                )?;
            } else {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    6,
                    matches!(got_reason, Some(FinishReason::Stop | FinishReason::Length)),
                    "non-cancelled queued requests still complete normally",
                    || format!("qid={qid} reason={got_reason:?}"),
                )?;
            }
        }

        check_invariant(
            SUITE,
            scenario,
            seed,
            7,
            wait_until(Duration::from_secs(2), || {
                eng_a.actor_queue_depth() == 0
                    && allocs_a.load(Ordering::Acquire) == frees_a.load(Ordering::Acquire)
            }) && allocs_a.load(Ordering::Acquire) == (cap - 1),
            "zero leaked QueuePermits or KV seqs and cancelled queued request never allocated KV",
            || {
                format!(
                    "depth={} allocs={} frees={} cap={cap}",
                    eng_a.actor_queue_depth(),
                    allocs_a.load(Ordering::Acquire),
                    frees_a.load(Ordering::Acquire),
                )
            },
        )?;
        let non_cancelled_steps_max = 1 + (cap - 2) * 4;
        let total_steps = step_calls_a.load(Ordering::Acquire);
        check_invariant(
            SUITE,
            scenario,
            seed,
            8,
            total_steps < prompt_chunks + (cap - 2) * 4 && total_steps <= non_cancelled_steps_max,
            "mid-prefill cancel stops burning remaining prefill chunks",
            || format!("total_steps={total_steps} prompt_chunks={prompt_chunks} cap={cap}"),
        )?;
        let st_a = eng_a.control_stats();
        check_invariant(
            SUITE,
            scenario,
            seed,
            9,
            st_a.cancels_requested_total == 2
                && st_a.cancels_applied_total == 2
                && eng_a.metrics.requests_cancelled_total.load(Ordering::Relaxed) == 2,
            "control and scheduler cancel counters agree exactly",
            || {
                format!(
                    "ctrl={st_a:?} sched_cancel={}",
                    eng_a.metrics.requests_cancelled_total.load(Ordering::Relaxed)
                )
            },
        )?;
        verify_metrics_format(scenario, seed, 9, &eng_a.render_metrics())?;
        eng_a.shutdown();

        let gate_b = StepGate::new(false);
        let tok_b = Hy4Tokenizer::mock_tokenizer();
        let (runner_b, allocs_b, frees_b, _, _) = CountingGatedRunner::new(
            tok_b.vocab_size(),
            vec![b'x' as i32],
            Arc::clone(&gate_b),
        );
        let eng_b = EngineHandle::try_spawn_with_caps(
            runner_b,
            SchedulerConfig {
                max_slots: 1,
                max_batch_tokens: 64,
                prefill_chunk_size: 64,
                ..SchedulerConfig::default()
            },
            Arc::new(tok_b),
            ServerConfig {
                model_id: "ctrl-sat-b".to_string(),
                max_context: 1024,
                vram_experts_loaded: 0,
                total_vram_bytes: 0,
            },
            cap,
            MAX_CONTROL_QUEUE,
            0.80,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "spawn eng_b", e))?;

        let (_id1, _rx1) = eng_b
            .try_submit(Priority::Interactive, vec![10, 11, 12], sampling.clone())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 11, "submit b1", e.to_string()))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            11,
            gate_b.wait_entered(1),
            "eng_b req 1 entered step_batch",
            || "timeout waiting for eng_b".to_string(),
        )?;
        let mut queued_rxs = Vec::new();
        for j in 0..(cap - 1) {
            let (_qid, qrx) = eng_b
                .try_submit(Priority::Batch, vec![20 + j as i32, 21], sampling.clone())
                .map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, 12, "fill eng_b", e.to_string())
                })?;
            queued_rxs.push(qrx);
        }
        let rej_before = eng_b.actor_rejected_total();
        let over_b = eng_b.try_submit(Priority::Batch, vec![30, 31], sampling.clone());
        check_invariant(
            SUITE,
            scenario,
            seed,
            12,
            matches!(over_b, Err(SubmitError::QueueFull))
                && eng_b.actor_queue_depth() == cap
                && eng_b.actor_rejected_total() == rej_before + 1,
            "eng_b submit_tx is 100% saturated before Shutdown",
            || format!("over={over_b:?} depth={}", eng_b.actor_queue_depth()),
        )?;

        let rej_pre_shut = eng_b.actor_rejected_total();
        let eng_b_shut = Arc::clone(&eng_b);
        let shut_thread = thread::spawn(move || {
            eng_b_shut.shutdown();
        });
        check_invariant(
            SUITE,
            scenario,
            seed,
            13,
            wait_until(Duration::from_secs(2), || eng_b.is_shutting_down()),
            "shutdown_flag raised while submit_tx is 100% saturated",
            || "timeout waiting for shutdown_flag".to_string(),
        )?;
        gate_b.release();
        shut_thread
            .join()
            .map_err(|_| SimFailure::new(SUITE, scenario, seed, 14, "join shut_thread", "panic".to_string()))?;

        for qrx in queued_rxs {
            let got = qrx.recv_timeout(Duration::from_secs(1));
            check_invariant(
                SUITE,
                scenario,
                seed,
                14,
                matches!(got, Err(std::sync::mpsc::RecvTimeoutError::Disconnected)),
                "un-admitted submit_rx requests are dropped on Shutdown without running",
                || format!("unexpected queued result={got:?}"),
            )?;
        }
        let post_shut = eng_b.try_submit(Priority::Interactive, vec![70, 71], sampling);
        check_invariant(
            SUITE,
            scenario,
            seed,
            15,
            eng_b.actor_queue_depth() == 0
                && allocs_b.load(Ordering::Acquire) == 1
                && frees_b.load(Ordering::Acquire) == 1
                && eng_b.actor_rejected_total() == rej_pre_shut
                && matches!(post_shut, Err(SubmitError::Shutdown)),
            "Shutdown on 100% saturated submit_tx drops un-admitted submits without executing them or leaking permits",
            || {
                format!(
                    "depth={} allocs={} frees={} rej={}/{} post={post_shut:?}",
                    eng_b.actor_queue_depth(),
                    allocs_b.load(Ordering::Acquire),
                    frees_b.load(Ordering::Acquire),
                    eng_b.actor_rejected_total(),
                    rej_pre_shut,
                )
            },
        )?;
    }
    Ok(())
}

fn run_dst_cancel_on_drop_mid_prefill_and_disconnect(cfg: &SimConfig) -> Result<(), SimFailure> {
    let scenario = "dst_cancel_on_drop_mid_prefill_and_disconnect";
    let chunk_sz = 4usize;
    let long_text = "abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";

    for (seed_idx, &seed) in cfg.seeds.iter().enumerate() {
        let mut rng = SimRng::new(seed ^ 0xCA11_D009);
        let is_anthropic = (seed_idx % 2) == 1;
        let is_stream = ((seed_idx / 2) % 2) == 1;

        let gate = StepGate::new(false);
        let tok = Hy4Tokenizer::mock_tokenizer();
        let (runner, allocs, frees, step_calls, _) = CountingGatedRunner::new(
            tok.vocab_size(),
            vec![b'h' as i32, b'i' as i32, b'!' as i32],
            Arc::clone(&gate),
        );
        let engine = EngineHandle::try_spawn(
            runner,
            SchedulerConfig {
                max_slots: 2,
                max_batch_tokens: chunk_sz,
                prefill_chunk_size: chunk_sz,
                ..SchedulerConfig::default()
            },
            tok,
            ServerConfig {
                model_id: "cancel-drop-mock".to_string(),
                max_context: 2048,
                vram_experts_loaded: 0,
                total_vram_bytes: 0,
            },
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "spawn engine", e))?;

        let pre_disc = engine.control_stats().disconnect_cancels_total;
        {
            let mut g_disarm = CancelOnDrop::new(&engine, 999_001);
            check_invariant(
                SUITE,
                scenario,
                seed,
                1,
                g_disarm.req_id() == 999_001 && g_disarm.is_armed(),
                "CancelOnDrop starts armed with exact req_id",
                || format!("id={} armed={}", g_disarm.req_id(), g_disarm.is_armed()),
            )?;
            g_disarm.disarm();
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            engine.control_stats().disconnect_cancels_total == pre_disc,
            "disarmed CancelOnDrop emits zero cancels on drop",
            || format!("disc={}", engine.control_stats().disconnect_cancels_total),
        )?;

        let path = if is_anthropic {
            "/v1/messages"
        } else {
            "/v1/chat/completions"
        };
        let body = if is_anthropic {
            format!(
                "{{\"model\":\"cancel-drop-mock\",\"max_tokens\":8,\"stream\":{is_stream},\"messages\":[{{\"role\":\"user\",\"content\":\"{long_text}\"}}]}}"
            )
        } else {
            format!(
                "{{\"model\":\"cancel-drop-mock\",\"max_tokens\":8,\"stream\":{is_stream},\"messages\":[{{\"role\":\"user\",\"content\":\"{long_text}\"}}]}}"
            )
        };
        let req = make_post_request(path, &body);
        let disc_flag = Arc::new(AtomicBool::new(false));
        let disc_flag_w = Arc::clone(&disc_flag);
        let eng_w = Arc::clone(&engine);
        let handler = thread::spawn(move || {
            let probe = AtomicDisconnectProbe {
                disconnected: disc_flag_w,
            };
            let mut sink = Vec::new();
            dispatch_request_to_writer_with_probe(&req, &mut sink, &eng_w, &probe)
        });

        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            gate.wait_entered(1),
            "HTTP request entered first prefill chunk",
            || format!("entered={}", gate.entered_count()),
        )?;

        disc_flag.store(true, Ordering::Release);
        let keep = handler
            .join()
            .map_err(|_| SimFailure::new(SUITE, scenario, seed, 3, "join handler", "panic".to_string()))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            3,
            !keep && engine.control_stats().disconnect_cancels_total >= 1,
            "disconnect probe exits HTTP handler early and CancelOnDrop enqueues Cancel",
            || format!("keep={keep} stats={:?}", engine.control_stats()),
        )?;

        gate.release();
        check_invariant(
            SUITE,
            scenario,
            seed,
            4,
            gate.wait_freed(1)
                && wait_until(Duration::from_secs(2), || {
                    engine.actor_queue_depth() == 0
                        && engine.control_stats().cancels_applied_total >= 1
                        && engine.metrics.requests_cancelled_total.load(Ordering::Relaxed) >= 1
                }),
            "mid-prefill Cancel frees KV seq and QueuePermit promptly",
            || {
                format!(
                    "allocs={} frees={} depth={} stats={:?} sched_cancel={}",
                    allocs.load(Ordering::Acquire),
                    frees.load(Ordering::Acquire),
                    engine.actor_queue_depth(),
                    engine.control_stats(),
                    engine.metrics.requests_cancelled_total.load(Ordering::Relaxed),
                )
            },
        )?;
        let chunks_run = step_calls.load(Ordering::Acquire);
        let min_full_chunks = long_text.len() / chunk_sz;
        check_invariant(
            SUITE,
            scenario,
            seed,
            5,
            chunks_run == 1
                && chunks_run < min_full_chunks
                && allocs.load(Ordering::Acquire) == frees.load(Ordering::Acquire)
                && engine.control_stats().cancels_applied_total >= 1
                && engine.metrics.requests_cancelled_total.load(Ordering::Relaxed) >= 1,
            "CancelOnDrop stops mid-prefill after chunk 1 without burning remaining chunks",
            || {
                format!(
                    "chunks_run={chunks_run} min_full={min_full_chunks} allocs={} frees={} stats={:?}",
                    allocs.load(Ordering::Acquire),
                    frees.load(Ordering::Acquire),
                    engine.control_stats(),
                )
            },
        )?;

        let sse_body = if is_anthropic {
            r#"{"model":"cancel-drop-mock","max_tokens":32,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#
        } else {
            r#"{"model":"cancel-drop-mock","max_tokens":32,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#
        };
        let sse_req = make_post_request(path, sse_body);
        let fail_limit = rng.range_usize(1, 3);
        let mut fail_w = FailAfterWriter::with_limit(fail_limit);
        let prev_disc = engine.control_stats().disconnect_cancels_total;
        let sse_keep = dispatch_request_to_writer(&sse_req, &mut fail_w, &engine);
        check_invariant(
            SUITE,
            scenario,
            seed,
            6,
            !sse_keep
                && fail_w.failed
                && engine.control_stats().disconnect_cancels_total == prev_disc + 1,
            "SSE BrokenPipe write failure triggers CancelOnDrop immediately",
            || {
                format!(
                    "sse_keep={sse_keep} failed={} disc={}/{}",
                    fail_w.failed,
                    engine.control_stats().disconnect_cancels_total,
                    prev_disc + 1
                )
            },
        )?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            7,
            wait_until(Duration::from_secs(2), || {
                allocs.load(Ordering::Acquire) == frees.load(Ordering::Acquire)
                    && engine.actor_queue_depth() == 0
            }),
            "SSE write-error cancel leaks zero KV seqs or permits",
            || {
                format!(
                    "allocs={} frees={} depth={}",
                    allocs.load(Ordering::Acquire),
                    frees.load(Ordering::Acquire),
                    engine.actor_queue_depth()
                )
            },
        )?;
        engine.shutdown();

        if seed_idx < 4 {
            let tcp_gate = StepGate::new(false);
            let tcp_tok = Hy4Tokenizer::mock_tokenizer();
            let (tcp_runner, tcp_allocs, tcp_frees, tcp_steps, _) = CountingGatedRunner::new(
                tcp_tok.vocab_size(),
                vec![b'o' as i32, b'k' as i32],
                Arc::clone(&tcp_gate),
            );
            let tcp_eng = EngineHandle::try_spawn(
                tcp_runner,
                SchedulerConfig {
                    max_slots: 2,
                    max_batch_tokens: chunk_sz,
                    prefill_chunk_size: chunk_sz,
                    ..SchedulerConfig::default()
                },
                tcp_tok,
                ServerConfig {
                    model_id: "tcp-eof-mock".to_string(),
                    max_context: 2048,
                    vram_experts_loaded: 0,
                    total_vram_bytes: 0,
                },
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "spawn tcp_eng", e))?;
            let stop = Arc::new(AtomicBool::new(false));
            let (addr, srv_handle) =
                bind_and_run_background("127.0.0.1:0", Arc::clone(&tcp_eng), Arc::clone(&stop))
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "bind tcp", e))?;

            let res_tcp = (|| -> Result<(), SimFailure> {
                let mut client = TcpStream::connect(addr)
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "connect", e.to_string()))?;
                let raw_req = format!(
                    "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                client
                    .write_all(raw_req.as_bytes())
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "write req", e.to_string()))?;
                client
                    .flush()
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "flush req", e.to_string()))?;

                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    9,
                    tcp_gate.wait_entered(1),
                    "live TCP request entered prefill chunk 1",
                    || format!("entered={}", tcp_gate.entered_count()),
                )?;
                drop(client);

                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    10,
                    wait_until(Duration::from_secs(2), || {
                        tcp_eng.control_stats().disconnect_cancels_total >= 1
                    }),
                    "TcpDisconnectProbe detects client FIN/EOF mid-prefill and CancelOnDrop sends Cancel",
                    || format!("stats={:?}", tcp_eng.control_stats()),
                )?;

                tcp_gate.release();
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    11,
                    tcp_gate.wait_freed(1)
                        && tcp_eng.wait_queue_depth(0, Duration::from_secs(2))
                        && tcp_steps.load(Ordering::Acquire) == 1
                        && tcp_allocs.load(Ordering::Acquire) == tcp_frees.load(Ordering::Acquire),
                    "live TCP client EOF cancels mid-prefill after 1 chunk with zero leaked KV/permits",
                    || {
                        format!(
                            "steps={} allocs={} frees={} depth={}",
                            tcp_steps.load(Ordering::Acquire),
                            tcp_allocs.load(Ordering::Acquire),
                            tcp_frees.load(Ordering::Acquire),
                            tcp_eng.actor_queue_depth()
                        )
                    },
                )?;

                let mut mclient = TcpStream::connect(addr)
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12, "metrics connect", e.to_string()))?;
                let _ = mclient.set_read_timeout(Some(Duration::from_secs(3)));
                mclient
                    .write_all(b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12, "metrics write", e.to_string()))?;
                let mut mraw = Vec::new();
                let _ = mclient.read_to_end(&mut mraw);
                let mtext = String::from_utf8(mraw)
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12, "metrics utf8", e.to_string()))?;
                let (mhdr, mbody) = mtext.split_once("\r\n\r\n").ok_or_else(|| {
                    SimFailure::new(SUITE, scenario, seed, 12, "metrics split", mtext.clone())
                })?;
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    12,
                    mhdr.starts_with("HTTP/1.1 200 OK"),
                    "GET /metrics returns 200 OK after live TCP disconnect cancel",
                    || mhdr.to_string(),
                )?;
                verify_metrics_format(scenario, seed, 12, mbody)?;
                Ok(())
            })();

            tcp_gate.release();
            stop.store(true, Ordering::SeqCst);
            let _ = srv_handle.join();
            res_tcp?;
        }
    }
    Ok(())
}

fn run_dst_sustained_control_flood_no_starvation(cfg: &SimConfig) -> Result<(), SimFailure> {
    let scenario = "dst_sustained_control_flood_no_starvation";
    for &seed in &cfg.seeds {
        let mut rng = SimRng::new(seed ^ 0xF100_D005);
        let ctrl_cap = rng.range_usize(4, 8);
        let n_reqs = rng.range_usize(3, 6);
        let gate = StepGate::new(true);
        let tok = Hy4Tokenizer::mock_tokenizer();
        let (runner, allocs, frees, _, _) = CountingGatedRunner::new(
            tok.vocab_size(),
            vec![b'o' as i32, b'k' as i32, b'!' as i32],
            Arc::clone(&gate),
        );
        let engine = EngineHandle::try_spawn_with_caps(
            runner,
            SchedulerConfig {
                max_slots: 2,
                max_batch_tokens: 32,
                prefill_chunk_size: 8,
                ..SchedulerConfig::default()
            },
            Arc::new(tok),
            ServerConfig {
                model_id: "flood-mock".to_string(),
                max_context: 1024,
                vram_experts_loaded: 0,
                total_vram_bytes: 0,
            },
            16,
            ctrl_cap,
            0.80,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "spawn flood engine", e))?;

        let flood_stop = Arc::new(AtomicBool::new(false));
        let flood_stop_w = Arc::clone(&flood_stop);
        let flood_eng = Arc::clone(&engine);
        let flooder = thread::spawn(move || {
            let mut bogus = 1_000_000u64;
            while !flood_stop_w.load(Ordering::Relaxed) {
                let _ = flood_eng.cancel_request(bogus);
                bogus = bogus.wrapping_add(1);
                if (bogus & 63) == 0 {
                    thread::yield_now();
                }
            }
        });

        let sampling = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 4,
            seed,
            stop_tokens: vec![HY4_EOS_ID],
            ..SamplingParams::default()
        };

        let mut rxs = Vec::with_capacity(n_reqs);
        for i in 0..n_reqs {
            let prompt: Vec<i32> = (0..16).map(|k| 40 + ((i + k) % 30) as i32).collect();
            let (_rid, rx) = engine
                .try_submit(Priority::Interactive, prompt, sampling.clone())
                .map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, 2, "submit under flood", e.to_string())
                })?;
            rxs.push(rx);
        }

        for (i, rx) in rxs.into_iter().enumerate() {
            let mut finished = false;
            while let Ok(ev) = rx.recv_timeout(Duration::from_secs(3)) {
                if ev.is_finished() {
                    finished = matches!(ev.finish_reason(), Some(FinishReason::Stop | FinishReason::Length));
                    break;
                }
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                3,
                finished,
                "snapshot-bounded drain_control never starves forward inference steps under control flood",
                || format!("req_idx={i} ctrl_cap={ctrl_cap} stats={:?}", engine.control_stats()),
            )?;
        }

        check_invariant(
            SUITE,
            scenario,
            seed,
            4,
            wait_until(Duration::from_secs(2), || {
                engine.actor_queue_depth() == 0
                    && allocs.load(Ordering::Acquire) == frees.load(Ordering::Acquire)
            }) && engine.control_stats().snapshot_drains_total > 0,
            "control flood leaves zero leaked permits/KV and exercises snapshot drains",
            || {
                format!(
                    "stats={:?} depth={} allocs={} frees={}",
                    engine.control_stats(),
                    engine.actor_queue_depth(),
                    allocs.load(Ordering::Acquire),
                    frees.load(Ordering::Acquire),
                )
            },
        )?;

        engine.shutdown();
        flood_stop.store(true, Ordering::Release);
        let _ = flooder.join();
        check_invariant(
            SUITE,
            scenario,
            seed,
            5,
            engine.is_shutting_down() && engine.actor_queue_depth() == 0,
            "Shutdown completes cleanly even while background Cancel flood is active",
            || format!("depth={}", engine.actor_queue_depth()),
        )?;
    }
    Ok(())
}

fn run_dst_preemption_replay_permits_and_cancel(cfg: &SimConfig) -> Result<(), SimFailure> {
    let scenario = "dst_preemption_replay_permits_and_cancel";
    for &seed in &cfg.seeds {
        let mut rng = SimRng::new(seed ^ 0x9EE0_0025);
        let chunk_sz = 4usize;
        let max_queue = 2usize;
        let gate = StepGate::new(false);
        let tok = Hy4Tokenizer::mock_tokenizer();
        let (runner, allocs, frees, _, _) = CountingGatedRunner::new(
            tok.vocab_size(),
            vec![b'o' as i32, b'k' as i32],
            Arc::clone(&gate),
        );
        let engine = EngineHandle::try_spawn_with_caps(
            runner,
            SchedulerConfig {
                max_slots: 2,
                max_batch_tokens: 32,
                prefill_chunk_size: chunk_sz,
                max_pending: max_queue,
                kv_prefill_headroom_blocks: 1,
                kv_budget_blocks_override: Some(8),
                ..SchedulerConfig::default()
            },
            Arc::new(tok),
            ServerConfig {
                model_id: "preempt-permits-mock".to_string(),
                max_context: 1024,
                vram_experts_loaded: 0,
                total_vram_bytes: 0,
            },
            max_queue,
            MAX_CONTROL_QUEUE,
            0.80,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "spawn preempt engine", e))?;

        let heavy_sampling = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 48,
            seed,
            stop_tokens: vec![HY4_EOS_ID],
            ..SamplingParams::default()
        };
        let prompt_b1: Vec<i32> = (0..32)
            .map(|i| 40 + ((i + (seed as usize)) % 30) as i32)
            .collect();
        let prompt_i1: Vec<i32> = (0..32)
            .map(|i| 70 + ((i + rng.range_usize(1, 15)) % 30) as i32)
            .collect();

        let (_b1_id, b1_rx) = engine
            .try_submit(Priority::Batch, prompt_b1, heavy_sampling.clone())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "submit B1", e.to_string()))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            gate.wait_entered(1),
            "Batch B1 entered prefill chunk 1",
            || format!("entered={}", gate.entered_count()),
        )?;

        let (_i1_id, i1_rx) = engine
            .try_submit(Priority::Interactive, prompt_i1, heavy_sampling.clone())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "submit I1", e.to_string()))?;
        gate.allow_up_to(1);
        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            gate.wait_entered(2),
            "Interactive I1 preempted Batch B1 to Replay and entered chunk 1",
            || format!("entered={}", gate.entered_count()),
        )?;
        gate.allow_up_to(2);
        check_invariant(
            SUITE,
            scenario,
            seed,
            3,
            gate.wait_entered(3)
                && wait_until(Duration::from_secs(2), || {
                    engine.actor_queue_depth() == 0
                        && engine.metrics.kv_preemptions_total.load(Ordering::Relaxed) >= 1
                }),
            "admitting I1 drops I1 QueuePermit even while preempted Batch B1 Replay sits in sched.pending",
            || {
                format!(
                    "depth={} preempts={}",
                    engine.actor_queue_depth(),
                    engine.metrics.kv_preemptions_total.load(Ordering::Relaxed)
                )
            },
        )?;

        let (f1_id, f1_rx) = engine
            .try_submit(Priority::Batch, vec![10, 11, 12, 13], heavy_sampling.clone())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "submit F1", e.to_string()))?;
        let (_f2_id, f2_rx) = engine
            .try_submit(Priority::Batch, vec![20, 21, 22, 23], heavy_sampling.clone())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "submit F2", e.to_string()))?;
        gate.allow_up_to(3);
        check_invariant(
            SUITE,
            scenario,
            seed,
            4,
            gate.wait_entered(4)
                && engine.actor_queue_depth() == max_queue
                && engine.actor_rejected_total() == 0,
            "max_queue fresh submits enter sched.pending alongside Replay with zero rejections",
            || {
                format!(
                    "depth={} rej={}",
                    engine.actor_queue_depth(),
                    engine.actor_rejected_total()
                )
            },
        )?;

        check_invariant(
            SUITE,
            scenario,
            seed,
            5,
            engine.cancel_request(f1_id),
            "cancel_request(F1) succeeds while Replay + F1 + F2 occupy sched.pending",
            || format!("f1_id={f1_id}"),
        )?;
        gate.allow_up_to(4);
        check_invariant(
            SUITE,
            scenario,
            seed,
            5,
            gate.wait_entered(5)
                && wait_until(Duration::from_secs(2), || engine.actor_queue_depth() == 1),
            "cancelling fresh F1 drops F1 QueuePermit immediately despite Replay B1 remaining in sched.pending",
            || format!("depth={}", engine.actor_queue_depth()),
        )?;

        let (_f3_id, f3_rx) = engine
            .try_submit(Priority::Batch, vec![30, 31, 32, 33], heavy_sampling)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "submit F3", e.to_string()))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            6,
            engine.actor_queue_depth() == max_queue && engine.actor_rejected_total() == 0,
            "freed permit immediately admits fresh F3 without spurious QueueFull",
            || {
                format!(
                    "depth={} rej={}",
                    engine.actor_queue_depth(),
                    engine.actor_rejected_total()
                )
            },
        )?;

        gate.release();

        let mut f1_cancelled = false;
        while let Ok(ev) = f1_rx.recv_timeout(Duration::from_secs(3)) {
            if ev.finish_reason() == Some(FinishReason::Cancelled) {
                f1_cancelled = true;
                break;
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            7,
            f1_cancelled,
            "cancelled F1 terminates with FinishReason::Cancelled",
            || format!("f1_id={f1_id}"),
        )?;

        for (label, rx) in [("I1", i1_rx), ("B1", b1_rx), ("F2", f2_rx), ("F3", f3_rx)] {
            let mut ok = false;
            while let Ok(ev) = rx.recv_timeout(Duration::from_secs(3)) {
                if ev.is_finished() {
                    ok = matches!(ev.finish_reason(), Some(FinishReason::Stop | FinishReason::Length));
                    break;
                }
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                7,
                ok,
                "I1, replayed B1, F2, and F3 all complete normally",
                || format!("label={label} failed to complete"),
            )?;
        }

        check_invariant(
            SUITE,
            scenario,
            seed,
            8,
            wait_until(Duration::from_secs(2), || {
                engine.actor_queue_depth() == 0
                    && allocs.load(Ordering::Acquire) == frees.load(Ordering::Acquire)
            }) && engine.actor_rejected_total() == 0
                && engine.metrics.kv_preemptions_total.load(Ordering::Relaxed) >= 1
                && engine.metrics.kv_budget_deferrals_total.load(Ordering::Relaxed) >= 1
                && engine.metrics.requests_cancelled_total.load(Ordering::Relaxed) >= 1,
            "zero leaked permits or KV seqs and non-zero preemption/deferral/cancel metrics",
            || {
                format!(
                    "depth={} allocs={} frees={} rej={} preempt={} defer={} cancel={}",
                    engine.actor_queue_depth(),
                    allocs.load(Ordering::Acquire),
                    frees.load(Ordering::Acquire),
                    engine.actor_rejected_total(),
                    engine.metrics.kv_preemptions_total.load(Ordering::Relaxed),
                    engine.metrics.kv_budget_deferrals_total.load(Ordering::Relaxed),
                    engine.metrics.requests_cancelled_total.load(Ordering::Relaxed),
                )
            },
        )?;
        verify_metrics_format(scenario, seed, 8, &engine.render_metrics())?;
        engine.shutdown();
    }
    Ok(())
}

#[test]
fn bmc_control_channel_snapshot_and_bounds() {
    if let Err(err) = run_bmc_control_channel_snapshot_and_bounds() {
        panic!("{err}");
    }
}

#[test]
fn bmc_http_sampling_penalties() {
    if let Err(err) = run_bmc_http_sampling_penalties() {
        panic!("{err}");
    }
}

#[test]
fn dst_control_channel_saturated_submit() {
    let cfg = SimConfig::from_env();
    if let Err(err) = run_dst_control_channel_saturated_submit(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn dst_cancel_on_drop_mid_prefill_and_disconnect() {
    let cfg = SimConfig::from_env();
    if let Err(err) = run_dst_cancel_on_drop_mid_prefill_and_disconnect(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn dst_sustained_control_flood_no_starvation() {
    let cfg = SimConfig::from_env();
    if let Err(err) = run_dst_sustained_control_flood_no_starvation(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn dst_preemption_replay_permits_and_cancel() {
    let cfg = SimConfig::from_env();
    if let Err(err) = run_dst_preemption_replay_permits_and_cancel(&cfg) {
        panic!("{err}");
    }
}
