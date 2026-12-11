use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use ti_format::json::{parse_json, JVal};
use ti_sched::{
    AtomicPromptProgressTable, EngineMetrics, FinishReason, ModelRunner, Priority, PromptProgress,
    RequestSubmission, SamplingParams, Scheduler, SchedulerConfig, SharedPromptProgress, StepDelta,
    ThinkGuardConfig, DEFAULT_STEP_CHANNEL_CAP, DEFAULT_THINK_WRAP_FRAC,
};

pub use crate::telemetry::{
    AtomicPhaseTelemetry, EngineKind, PhaseMetricsSnapshot, PhaseTelemetryData,
};
use crate::telemetry::append_prometheus_roofline;
use crate::tokenizer::{
    json_escape, jval_to_json, pin_billing_stamp, reorder_tool_messages, ChatDialect, ChatMessage,
    Hy4Tokenizer, PromptEncoder, ReasoningEffort, StreamUtf8Decoder, ToolCall, ToolOrderStabilizer,
    ToolSpec, DSV41_DSML_CALLS_OPEN, QWEN_TOOL_CALL_OPEN, TOK_TOOL_CALLS_OPEN, TOK_TOOL_CALL_OPEN,
};

pub const MAX_CONNECTIONS: usize = 64;
pub const MAX_ENGINE_QUEUE: usize = 128;
pub const MAX_HEADER_BYTES: usize = 64 * 1024;
pub const MAX_HEADER_COUNT: usize = 128;
pub const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;
pub const SOCKET_READ_TIMEOUT: Duration = Duration::from_secs(30);
pub const SOCKET_WRITE_TIMEOUT: Duration = Duration::from_secs(30);
pub const SSE_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(15);
pub const THINK_WRAP_PROMPT_TEXT: &str =
    "\n\nI have thought about this long enough; time to give my answer.\n";

pub fn build_think_guard(tok: &Hy4Tokenizer, wrap_frac: f32) -> Option<ThinkGuardConfig> {
    let close_id = tok.think_close_id?;
    let mut wrap_tokens = tok.encode_segment(THINK_WRAP_PROMPT_TEXT, false);
    wrap_tokens.push(close_id);
    Some(ThinkGuardConfig {
        think_open_id: tok.think_open_id,
        think_close_id: Some(close_id),
        wrap_tokens,
        wrap_frac: if wrap_frac.is_finite() {
            wrap_frac.clamp(0.0, 0.98)
        } else {
            DEFAULT_THINK_WRAP_FRAC
        },
        enable_loop_break: true,
    })
}

const MAX_CHUNK_LINE_BYTES: usize = 1024;
const MAX_COMPLETION_TOKENS: usize = 131_072;
const MAX_LEADING_WS_HOLDBACK: usize = 64;
const HY4_TOOL_OPEN_MARKERS: &[&str] = &[TOK_TOOL_CALLS_OPEN, TOK_TOOL_CALL_OPEN];
const DSV41_TOOL_OPEN_MARKERS: &[&str] = &[DSV41_DSML_CALLS_OPEN];
const QWEN_TOOL_OPEN_MARKERS: &[&str] = &[QWEN_TOOL_CALL_OPEN];

enum HoldbackState {
    Leading { leading_ws: String, buf: String },
    Streaming { buf: String },
    InTool { emitted_any: bool },
}

pub struct ToolTagHoldback {
    markers: &'static [&'static str],
    state: HoldbackState,
}

impl ToolTagHoldback {
    pub fn for_dialect(dialect: ChatDialect) -> Self {
        let markers = match dialect {
            ChatDialect::Hy4 => HY4_TOOL_OPEN_MARKERS,
            ChatDialect::DeepSeekV41 => DSV41_TOOL_OPEN_MARKERS,
            ChatDialect::Qwen35 | ChatDialect::Qwen4 => QWEN_TOOL_OPEN_MARKERS,
        };
        Self {
            markers,
            state: HoldbackState::Leading {
                leading_ws: String::new(),
                buf: String::new(),
            },
        }
    }

    pub fn leading_ws_only() -> Self {
        Self {
            markers: &[],
            state: HoldbackState::Leading {
                leading_ws: String::new(),
                buf: String::new(),
            },
        }
    }

    pub fn in_tool(&self) -> bool {
        matches!(self.state, HoldbackState::InTool { .. })
    }

    pub fn emitted_any(&self) -> bool {
        match self.state {
            HoldbackState::Leading { .. } => false,
            HoldbackState::Streaming { .. } => true,
            HoldbackState::InTool { emitted_any } => emitted_any,
        }
    }

    pub fn discard_leading_ws(&mut self) {
        if let HoldbackState::Leading { leading_ws, buf } = &mut self.state {
            leading_ws.clear();
            buf.clear();
        }
    }

    fn emit_segment(&mut self, seg: String) -> String {
        if seg.is_empty() {
            return seg;
        }
        match &mut self.state {
            HoldbackState::Leading { leading_ws, buf } => {
                if seg.trim().is_empty()
                    && leading_ws.len().saturating_add(seg.len()) <= MAX_LEADING_WS_HOLDBACK
                {
                    leading_ws.push_str(&seg);
                    return String::new();
                }
                let mut out = core::mem::take(leading_ws);
                out.push_str(&seg);
                let rem_buf = core::mem::take(buf);
                self.state = HoldbackState::Streaming { buf: rem_buf };
                out
            }
            HoldbackState::Streaming { .. } => seg,
            HoldbackState::InTool { .. } => String::new(),
        }
    }

    pub fn push(&mut self, piece: &str) -> String {
        if piece.is_empty() || self.in_tool() {
            return String::new();
        }
        if self.markers.is_empty() {
            return self.emit_segment(piece.to_string());
        }
        let earliest_match = {
            let buf = match &mut self.state {
                HoldbackState::Leading { buf, .. } | HoldbackState::Streaming { buf } => buf,
                HoldbackState::InTool { .. } => return String::new(),
            };
            buf.push_str(piece);
            let mut best: Option<usize> = None;
            for &m in self.markers {
                if let Some(pos) = buf.find(m) {
                    best = Some(match best {
                        Some(cur) => cur.min(pos),
                        None => pos,
                    });
                }
            }
            best
        };
        if let Some(pos) = earliest_match {
            match &mut self.state {
                HoldbackState::Leading { leading_ws, buf } => {
                    let prefix = buf[..pos].to_string();
                    if prefix.trim().is_empty() {
                        self.state = HoldbackState::InTool { emitted_any: false };
                        return String::new();
                    }
                    let mut out = core::mem::take(leading_ws);
                    out.push_str(&prefix);
                    self.state = HoldbackState::InTool { emitted_any: true };
                    return out;
                }
                HoldbackState::Streaming { buf } => {
                    let prefix = buf[..pos].to_string();
                    self.state = HoldbackState::InTool { emitted_any: true };
                    return prefix;
                }
                HoldbackState::InTool { .. } => return String::new(),
            }
        }

        let max_marker_len = self.markers.iter().map(|m| m.len()).max().unwrap_or(0);
        let emit_raw = {
            let buf = match &mut self.state {
                HoldbackState::Leading { buf, .. } | HoldbackState::Streaming { buf } => buf,
                HoldbackState::InTool { .. } => return String::new(),
            };
            let mut start = buf
                .len()
                .saturating_sub(max_marker_len.saturating_sub(1));
            while start < buf.len() && !buf.is_char_boundary(start) {
                start += 1;
            }
            let mut hold_start = buf.len();
            for (rel, _) in buf[start..].char_indices() {
                let idx = start + rel;
                let suffix = &buf[idx..];
                if self.markers.iter().any(|m| m.starts_with(suffix)) {
                    hold_start = idx;
                    break;
                }
            }
            if hold_start == 0 {
                return String::new();
            }
            if hold_start == buf.len() {
                core::mem::take(buf)
            } else {
                let s = buf[..hold_start].to_string();
                buf.drain(..hold_start);
                s
            }
        };
        self.emit_segment(emit_raw)
    }

    pub fn flush(&mut self) -> String {
        match &mut self.state {
            HoldbackState::InTool { .. } => String::new(),
            HoldbackState::Leading { leading_ws, buf } => {
                if leading_ws.is_empty() && buf.is_empty() {
                    return String::new();
                }
                let mut out = core::mem::take(leading_ws);
                out.push_str(buf);
                self.state = HoldbackState::Streaming { buf: String::new() };
                out
            }
            HoldbackState::Streaming { buf } => core::mem::take(buf),
        }
    }
}

pub fn is_fatal_cuda_error(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    const FATAL_PATTERNS: &[&str] = &[
        "curesult=700",
        "curesult=701",
        "curesult=702",
        "curesult=709",
        "curesult=710",
        "curesult=715",
        "curesult=716",
        "curesult=719",
        "curesult=999",
        "illegal memory access",
        "illegal_address",
        "context is destroyed",
        "context_is_destroyed",
        "device-side assert",
        "misaligned address",
        "illegal instruction",
        "hardware stack error",
        "ecc uncorrectable",
        "unspecified launch failure",
    ];
    FATAL_PATTERNS.iter().any(|pat| lower.contains(pat))
}

#[inline]
fn lock_unpoisoned<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

#[derive(Clone)]
pub struct ServerConfig {
    pub model_id: String,
    pub max_context: usize,
    pub vram_experts_loaded: usize,
    pub total_vram_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmitError {
    QueueFull,
    Shutdown,
}

impl std::fmt::Display for SubmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::QueueFull => write!(f, "engine queue saturated: max queued requests reached"),
            Self::Shutdown => write!(f, "engine shutting down"),
        }
    }
}

impl std::error::Error for SubmitError {}

struct QueuePermit {
    depth: Arc<AtomicUsize>,
    notify: Arc<(Mutex<()>, Condvar)>,
}

impl QueuePermit {
    fn try_acquire(
        depth: &Arc<AtomicUsize>,
        notify: &Arc<(Mutex<()>, Condvar)>,
        max: usize,
    ) -> Option<Self> {
        let mut cur = depth.load(Ordering::Acquire);
        loop {
            if cur >= max {
                return None;
            }
            match depth.compare_exchange_weak(cur, cur + 1, Ordering::SeqCst, Ordering::Acquire) {
                Ok(_) => {
                    let _g = lock_unpoisoned(&notify.0);
                    notify.1.notify_all();
                    return Some(Self {
                        depth: Arc::clone(depth),
                        notify: Arc::clone(notify),
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }
}

impl Drop for QueuePermit {
    fn drop(&mut self) {
        let prev = self.depth.fetch_sub(1, Ordering::SeqCst);
        assert!(prev > 0);
        let _g = lock_unpoisoned(&self.notify.0);
        self.notify.1.notify_all();
    }
}

enum ActorCommand {
    Submit {
        req: RequestSubmission,
        permit: QueuePermit,
    },
    Shutdown,
}

pub struct EngineHandle {
    cmd_tx: mpsc::SyncSender<ActorCommand>,
    in_flight_queued: Arc<AtomicUsize>,
    queue_notify: Arc<(Mutex<()>, Condvar)>,
    rejected_total: Arc<AtomicU64>,
    max_queue: usize,
    next_req_id: AtomicU64,
    pub tokenizer: Arc<Hy4Tokenizer>,
    prompt_encoder: Mutex<PromptEncoder>,
    tool_order: Mutex<ToolOrderStabilizer>,
    prompt_progress: SharedPromptProgress,
    pub metrics: Arc<EngineMetrics>,
    pub phase_telemetry: Arc<AtomicPhaseTelemetry>,
    pub cfg: ServerConfig,
    shutdown_flag: Arc<AtomicBool>,
    worker: Mutex<Option<thread::JoinHandle<()>>>,
}

impl EngineHandle {
    pub fn try_spawn<R: ModelRunner + PhaseMetricsSnapshot + Send + 'static>(
        runner: R,
        sched_cfg: SchedulerConfig,
        tokenizer: Hy4Tokenizer,
        srv_cfg: ServerConfig,
    ) -> Result<Arc<Self>, String> {
        Self::try_spawn_with_queue_cap(runner, sched_cfg, tokenizer, srv_cfg, MAX_ENGINE_QUEUE)
    }

    pub fn try_spawn_with_queue_cap<R: ModelRunner + PhaseMetricsSnapshot + Send + 'static>(
        runner: R,
        sched_cfg: SchedulerConfig,
        tokenizer: Hy4Tokenizer,
        srv_cfg: ServerConfig,
        max_queue: usize,
    ) -> Result<Arc<Self>, String> {
        Self::try_spawn_with_options(
            runner,
            sched_cfg,
            tokenizer,
            srv_cfg,
            max_queue,
            DEFAULT_THINK_WRAP_FRAC,
        )
    }

    pub fn try_spawn_with_think_wrap_frac<
        R: ModelRunner + PhaseMetricsSnapshot + Send + 'static,
    >(
        runner: R,
        sched_cfg: SchedulerConfig,
        tokenizer: Hy4Tokenizer,
        srv_cfg: ServerConfig,
        think_wrap_frac: f32,
    ) -> Result<Arc<Self>, String> {
        Self::try_spawn_with_options(
            runner,
            sched_cfg,
            tokenizer,
            srv_cfg,
            MAX_ENGINE_QUEUE,
            think_wrap_frac,
        )
    }

    pub fn try_spawn_with_options<R: ModelRunner + PhaseMetricsSnapshot + Send + 'static>(
        runner: R,
        sched_cfg: SchedulerConfig,
        tokenizer: Hy4Tokenizer,
        srv_cfg: ServerConfig,
        max_queue: usize,
        think_wrap_frac: f32,
    ) -> Result<Arc<Self>, String> {
        Self::try_spawn_with_shared_tokenizer(
            runner,
            sched_cfg,
            Arc::new(tokenizer),
            srv_cfg,
            max_queue,
            think_wrap_frac,
        )
    }

    pub fn try_spawn_with_shared_tokenizer<
        R: ModelRunner + PhaseMetricsSnapshot + Send + 'static,
    >(
        runner: R,
        mut sched_cfg: SchedulerConfig,
        tokenizer: Arc<Hy4Tokenizer>,
        srv_cfg: ServerConfig,
        max_queue: usize,
        think_wrap_frac: f32,
    ) -> Result<Arc<Self>, String> {
        if max_queue == 0 {
            return Err("max_queue must be >= 1".to_string());
        }
        sched_cfg.max_pending = sched_cfg.max_pending.max(max_queue);
        let think_guard = build_think_guard(&tokenizer, think_wrap_frac);
        let metrics = Arc::new(EngineMetrics::default());
        metrics
            .vram_bytes_used
            .store(srv_cfg.total_vram_bytes as u64, Ordering::Relaxed);
        metrics
            .vram_experts_loaded
            .store(srv_cfg.vram_experts_loaded as u64, Ordering::Relaxed);
        let engine_kind = runner.engine_kind();
        let phase_telemetry = Arc::new(AtomicPhaseTelemetry::new(engine_kind));
        let prompt_progress: SharedPromptProgress = Arc::new(AtomicPromptProgressTable::new());
        let (cmd_tx, cmd_rx) = mpsc::sync_channel::<ActorCommand>(max_queue.saturating_add(1));
        let in_flight_queued = Arc::new(AtomicUsize::new(0));
        let queue_notify = Arc::new((Mutex::new(()), Condvar::new()));
        let rejected_total = Arc::new(AtomicU64::new(0));
        let shutdown_flag = Arc::new(AtomicBool::new(false));

        let m_w = Arc::clone(&metrics);
        let telemetry_w = Arc::clone(&phase_telemetry);
        let progress_w = Arc::clone(&prompt_progress);
        let rejected_w = Arc::clone(&rejected_total);
        let shutdown_w = Arc::clone(&shutdown_flag);
        let worker = thread::Builder::new()
            .name("ti-scheduler".to_string())
            .spawn(move || {
                let mut runner = runner;
                if let Err(e) = runner.on_worker_start() {
                    eprintln!("[ti-scheduler] worker init error: {e}");
                    if is_fatal_cuda_error(&e) {
                        shutdown_w.store(true, Ordering::Release);
                        return;
                    }
                }
                telemetry_w.publish(&runner.phase_metrics_snapshot());
                let mut sched = Scheduler::new(runner, sched_cfg, m_w);
                if let Some(tg) = think_guard {
                    sched.set_think_guard(tg);
                }
                sched.set_progress_tracker(progress_w);
                let mut shutdown_requested = false;
                let mut mock_steps = 0u64;
                let mut mock_other_us = 0u64;
                let drain_bound = max_queue.saturating_add(1);
                let mut pending_permits: VecDeque<QueuePermit> = VecDeque::with_capacity(max_queue);

                loop {
                    if !sched.has_work() {
                        if shutdown_requested || shutdown_w.load(Ordering::Acquire) {
                            break;
                        }
                        match cmd_rx.recv_timeout(Duration::from_millis(100)) {
                            Ok(ActorCommand::Submit { req, permit }) => {
                                if let Err(e) = sched.submit(req) {
                                    eprintln!("[ti-scheduler] submit rejected: {e}");
                                    rejected_w.fetch_add(1, Ordering::Relaxed);
                                    drop(permit);
                                } else {
                                    pending_permits.push_back(permit);
                                }
                            }
                            Ok(ActorCommand::Shutdown) => {
                                shutdown_requested = true;
                            }
                            Err(mpsc::RecvTimeoutError::Timeout) => continue,
                            Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        }
                    }

                    for _ in 0..drain_bound {
                        match cmd_rx.try_recv() {
                            Ok(ActorCommand::Submit { req, permit }) => {
                                if let Err(e) = sched.submit(req) {
                                    eprintln!("[ti-scheduler] submit rejected: {e}");
                                    rejected_w.fetch_add(1, Ordering::Relaxed);
                                    drop(permit);
                                } else {
                                    pending_permits.push_back(permit);
                                }
                            }
                            Ok(ActorCommand::Shutdown) => {
                                shutdown_requested = true;
                            }
                            Err(mpsc::TryRecvError::Empty) => break,
                            Err(mpsc::TryRecvError::Disconnected) => {
                                shutdown_requested = true;
                                break;
                            }
                        }
                    }

                    let want_shutdown = shutdown_requested || shutdown_w.load(Ordering::Acquire);
                    if want_shutdown && !sched.has_work() {
                        break;
                    }

                    if sched.has_work() {
                        let t_step = Instant::now();
                        let step_res = sched.step();
                        let step_us = t_step.elapsed().as_micros() as u64;
                        let cur_pending = sched.pending_len();
                        while pending_permits.len() > cur_pending {
                            pending_permits.pop_front();
                        }
                        match step_res {
                            Err(e) => {
                                eprintln!("[ti-scheduler] step error: {e}");
                                if is_fatal_cuda_error(&e) {
                                    eprintln!(
                                        "[ti-scheduler] unrecoverable CUDA error; failing active requests and exiting worker"
                                    );
                                    shutdown_w.store(true, Ordering::Release);
                                    break;
                                }
                                thread::sleep(Duration::from_millis(5));
                            }
                            Ok(0) => {
                                if sched.running_len() == 0
                                    && (shutdown_requested || shutdown_w.load(Ordering::Acquire))
                                {
                                    break;
                                }
                                thread::sleep(Duration::from_millis(1));
                            }
                            Ok(_) => {
                                if engine_kind == EngineKind::Mock {
                                    mock_steps = mock_steps.saturating_add(1);
                                    mock_other_us = mock_other_us.saturating_add(step_us);
                                }
                            }
                        }
                        let mut snap = sched.runner.phase_metrics_snapshot();
                        if engine_kind == EngineKind::Mock {
                            snap.steps = mock_steps;
                            snap.other_us = mock_other_us;
                        }
                        telemetry_w.publish(&snap);
                    }
                }

                sched.runner.flush_profile();
                pending_permits.clear();
                let mut final_snap = sched.runner.phase_metrics_snapshot();
                if engine_kind == EngineKind::Mock {
                    final_snap.steps = mock_steps;
                    final_snap.other_us = mock_other_us;
                }
                telemetry_w.publish(&final_snap);
            })
            .map_err(|e| format!("spawn scheduler worker: {e}"))?;

        Ok(Arc::new(Self {
            cmd_tx,
            in_flight_queued,
            queue_notify,
            rejected_total,
            max_queue,
            next_req_id: AtomicU64::new(1),
            tokenizer,
            prompt_encoder: Mutex::new(PromptEncoder::new()),
            tool_order: Mutex::new(ToolOrderStabilizer::new()),
            prompt_progress,
            metrics,
            phase_telemetry,
            cfg: srv_cfg,
            shutdown_flag,
            worker: Mutex::new(Some(worker)),
        }))
    }

    pub fn spawn<R: ModelRunner + PhaseMetricsSnapshot + Send + 'static>(
        runner: R,
        sched_cfg: SchedulerConfig,
        tokenizer: Hy4Tokenizer,
        srv_cfg: ServerConfig,
    ) -> Result<Arc<Self>, String> {
        Self::try_spawn(runner, sched_cfg, tokenizer, srv_cfg)
    }

    pub fn stabilize_tools(&self, tools: Vec<ToolSpec>) -> Vec<ToolSpec> {
        let mut guard = lock_unpoisoned(&self.tool_order);
        guard.stabilize(tools)
    }

    pub fn prompt_progress(&self, req_id: u64) -> Option<PromptProgress> {
        self.prompt_progress.get(req_id)
    }

    pub fn encode_chat_prompt_cached(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        effort: ReasoningEffort,
        add_generation_prompt: bool,
    ) -> Vec<i32> {
        let mut guard = lock_unpoisoned(&self.prompt_encoder);
        guard.encode_chat_prompt(
            &self.tokenizer,
            messages,
            tools,
            effort,
            add_generation_prompt,
        )
    }

    pub fn try_submit(
        &self,
        priority: Priority,
        prompt_tokens: Vec<i32>,
        sampling: SamplingParams,
    ) -> Result<(u64, mpsc::Receiver<StepDelta>), SubmitError> {
        if self.shutdown_flag.load(Ordering::Acquire) {
            return Err(SubmitError::Shutdown);
        }
        let Some(permit) =
            QueuePermit::try_acquire(&self.in_flight_queued, &self.queue_notify, self.max_queue)
        else {
            self.rejected_total.fetch_add(1, Ordering::Relaxed);
            return Err(SubmitError::QueueFull);
        };
        let req_id = self.next_req_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
        let cmd = ActorCommand::Submit {
            req: RequestSubmission {
                req_id,
                priority,
                prompt_tokens,
                sampling,
                tx,
            },
            permit,
        };
        match self.cmd_tx.try_send(cmd) {
            Ok(()) => Ok((req_id, rx)),
            Err(mpsc::TrySendError::Full(_)) => {
                self.rejected_total.fetch_add(1, Ordering::Relaxed);
                Err(SubmitError::QueueFull)
            }
            Err(mpsc::TrySendError::Disconnected(_)) => Err(SubmitError::Shutdown),
        }
    }

    pub fn submit(
        &self,
        priority: Priority,
        prompt_tokens: Vec<i32>,
        sampling: SamplingParams,
    ) -> Result<(u64, mpsc::Receiver<StepDelta>), SubmitError> {
        self.try_submit(priority, prompt_tokens, sampling)
    }

    pub fn actor_queue_depth(&self) -> usize {
        self.in_flight_queued.load(Ordering::Acquire)
    }

    pub fn wait_queue_depth(&self, target: usize, timeout: Duration) -> bool {
        if self.in_flight_queued.load(Ordering::SeqCst) == target {
            return true;
        }
        let deadline = Instant::now() + timeout;
        let mut g = lock_unpoisoned(&self.queue_notify.0);
        loop {
            if self.in_flight_queued.load(Ordering::SeqCst) == target {
                return true;
            }
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                return self.in_flight_queued.load(Ordering::SeqCst) == target;
            };
            if rem.is_zero() {
                return self.in_flight_queued.load(Ordering::SeqCst) == target;
            }
            let (next_g, _) = self
                .queue_notify
                .1
                .wait_timeout(g, rem)
                .unwrap_or_else(|e| e.into_inner());
            g = next_g;
        }
    }

    pub fn actor_queue_capacity(&self) -> usize {
        self.max_queue
    }

    pub fn actor_rejected_total(&self) -> u64 {
        self.rejected_total.load(Ordering::Relaxed)
    }

    pub fn is_shutting_down(&self) -> bool {
        self.shutdown_flag.load(Ordering::Acquire)
    }

    pub fn phase_snapshot(&self) -> PhaseTelemetryData {
        self.phase_telemetry.load()
    }

    pub fn render_metrics(&self) -> String {
        let mut out = self.metrics.render_prometheus();
        let snap = self.phase_telemetry.load();
        append_prometheus_roofline(
            &mut out,
            &snap,
            self.actor_queue_depth(),
            self.max_queue,
            self.actor_rejected_total(),
        );
        out
    }

    pub fn shutdown(&self) {
        self.shutdown_flag.store(true, Ordering::SeqCst);
        let _ = self.cmd_tx.try_send(ActorCommand::Shutdown);
        if let Some(h) = lock_unpoisoned(&self.worker).take() {
            let _ = h.join();
        }
    }
}

impl Drop for EngineHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct ConnectionLimiter {
    active: AtomicUsize,
    max: usize,
}

struct ConnectionPermit {
    limiter: Arc<ConnectionLimiter>,
}

impl ConnectionLimiter {
    fn new(max: usize) -> Arc<Self> {
        assert!(max > 0, "max_connections must be > 0");
        Arc::new(Self {
            active: AtomicUsize::new(0),
            max,
        })
    }

    fn try_acquire(self: &Arc<Self>) -> Option<ConnectionPermit> {
        let mut cur = self.active.load(Ordering::Acquire);
        loop {
            if cur >= self.max {
                return None;
            }
            match self.active.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(ConnectionPermit {
                        limiter: Arc::clone(self),
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    fn wait_all_closed(&self) {
        const MAX_WAIT_ITERS: usize = 600;
        for _ in 0..MAX_WAIT_ITERS {
            if self.active.load(Ordering::Acquire) == 0 {
                return;
            }
            thread::sleep(Duration::from_millis(10));
        }
    }
}

impl Drop for ConnectionPermit {
    fn drop(&mut self) {
        let prev = self.limiter.active.fetch_sub(1, Ordering::AcqRel);
        assert!(prev > 0);
    }
}

pub fn serve(
    listener: TcpListener,
    engine: Arc<EngineHandle>,
    stop: Arc<AtomicBool>,
) -> Result<(), String> {
    serve_with_max_connections(listener, engine, stop, MAX_CONNECTIONS)
}

pub fn serve_with_max_connections(
    listener: TcpListener,
    engine: Arc<EngineHandle>,
    stop: Arc<AtomicBool>,
    max_connections: usize,
) -> Result<(), String> {
    assert!(max_connections > 0, "max_connections must be > 0");
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("set_nonblocking: {e}"))?;
    let limiter = ConnectionLimiter::new(max_connections);
    let mut conns: Vec<thread::JoinHandle<()>> = Vec::new();
    while !stop.load(Ordering::Relaxed) && !engine.shutdown_flag.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((mut stream, _peer)) => {
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_read_timeout(Some(SOCKET_READ_TIMEOUT));
                let _ = stream.set_write_timeout(Some(SOCKET_WRITE_TIMEOUT));
                let Some(permit) = limiter.try_acquire() else {
                    let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
                    let _ = write_json_error(
                        &mut stream,
                        "503 Service Unavailable",
                        "server saturated: max concurrent connections reached",
                        true,
                    );
                    continue;
                };
                let eng = Arc::clone(&engine);
                if let Ok(h) = thread::Builder::new()
                    .name("ti-http-conn".to_string())
                    .spawn(move || {
                        let _permit = permit;
                        handle_connection(stream, eng);
                    })
                {
                    conns.push(h);
                    conns.retain(|j| !j.is_finished());
                }
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                conns.retain(|j| !j.is_finished());
                thread::sleep(Duration::from_millis(10));
            }
            Err(e) => {
                return Err(format!("accept error: {e}"));
            }
        }
    }
    for h in conns {
        let _ = h.join();
    }
    limiter.wait_all_closed();
    engine.shutdown();
    Ok(())
}

pub fn bind_and_run_background(
    addr: &str,
    engine: Arc<EngineHandle>,
    stop: Arc<AtomicBool>,
) -> Result<(std::net::SocketAddr, thread::JoinHandle<()>), String> {
    bind_and_run_background_with_limit(addr, engine, stop, MAX_CONNECTIONS)
}

pub fn bind_and_run_background_with_limit(
    addr: &str,
    engine: Arc<EngineHandle>,
    stop: Arc<AtomicBool>,
    max_connections: usize,
) -> Result<(std::net::SocketAddr, thread::JoinHandle<()>), String> {
    let listener = TcpListener::bind(addr).map_err(|e| format!("bind {addr}: {e}"))?;
    let local = listener
        .local_addr()
        .map_err(|e| format!("local_addr: {e}"))?;
    let h = thread::Builder::new()
        .name("ti-http-accept".to_string())
        .spawn(move || {
            let _ = serve_with_max_connections(listener, engine, stop, max_connections);
        })
        .map_err(|e| format!("spawn accept thread: {e}"))?;
    Ok((local, h))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HttpParseError {
    HeadersTooLarge,
    PayloadTooLarge,
    MalformedRequest(String),
    Io(String),
}

impl HttpParseError {
    pub fn status_line(&self) -> &'static str {
        match self {
            Self::HeadersTooLarge => "431 Request Header Fields Too Large",
            Self::PayloadTooLarge => "413 Payload Too Large",
            Self::MalformedRequest(_) => "400 Bad Request",
            Self::Io(_) => "400 Bad Request",
        }
    }
}

impl std::fmt::Display for HttpParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::HeadersTooLarge => write!(f, "request headers exceed limit"),
            Self::PayloadTooLarge => write!(f, "request payload exceeds limit"),
            Self::MalformedRequest(msg) => write!(f, "malformed HTTP request: {msg}"),
            Self::Io(msg) => write!(f, "socket read error: {msg}"),
        }
    }
}

impl std::error::Error for HttpParseError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    pub close_conn: bool,
}

impl HttpRequest {
    pub fn header(&self, name: &str) -> Option<&str> {
        let low = name.to_ascii_lowercase();
        self.headers
            .iter()
            .find(|(k, _)| k == &low)
            .map(|(_, v)| v.as_str())
    }
}

fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
    too_large_err: fn() -> HttpParseError,
) -> Result<Option<String>, HttpParseError> {
    let mut raw = Vec::new();
    loop {
        let avail = match reader.fill_buf() {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(HttpParseError::Io(e.to_string())),
        };
        if avail.is_empty() {
            break;
        }
        let nl = avail.iter().position(|&b| b == b'\n');
        let take = match nl {
            Some(p) => p + 1,
            None => avail.len(),
        };
        if raw.len().saturating_add(take) > max_bytes {
            return Err(too_large_err());
        }
        raw.extend_from_slice(&avail[..take]);
        reader.consume(take);
        if nl.is_some() {
            break;
        }
    }
    if raw.is_empty() {
        return Ok(None);
    }
    String::from_utf8(raw)
        .map(Some)
        .map_err(|_| HttpParseError::MalformedRequest("invalid UTF-8 in HTTP header".to_string()))
}

pub fn read_http_request<R: Read>(
    reader: &mut BufReader<R>,
) -> Result<Option<HttpRequest>, HttpParseError> {
    read_http_request_with_limits(reader, MAX_HEADER_BYTES, MAX_BODY_BYTES)
}

pub fn read_http_request_with_limits<R: Read>(
    reader: &mut BufReader<R>,
    max_header_bytes: usize,
    max_body_bytes: usize,
) -> Result<Option<HttpRequest>, HttpParseError> {
    let Some(req_line) =
        read_bounded_line(reader, max_header_bytes, || HttpParseError::HeadersTooLarge)?
    else {
        return Ok(None);
    };
    let mut total_header_bytes = req_line.len();
    let line = req_line.trim_end_matches(['\r', '\n']);
    let mut parts = line.split_whitespace();
    let method = parts
        .next()
        .filter(|m| !m.is_empty() && m.bytes().all(|b| b.is_ascii_alphabetic()))
        .ok_or_else(|| {
            HttpParseError::MalformedRequest("missing or invalid HTTP method".to_string())
        })?
        .to_ascii_uppercase();
    let raw_target = parts
        .next()
        .filter(|t| t.starts_with('/') || *t == "*")
        .ok_or_else(|| {
            HttpParseError::MalformedRequest("missing or invalid request target".to_string())
        })?;
    let version = parts
        .next()
        .ok_or_else(|| HttpParseError::MalformedRequest("missing HTTP version".to_string()))?;
    if !version.eq_ignore_ascii_case("HTTP/1.1") && !version.eq_ignore_ascii_case("HTTP/1.0") {
        return Err(HttpParseError::MalformedRequest(format!(
            "unsupported HTTP version '{version}'"
        )));
    }
    if parts.next().is_some() {
        return Err(HttpParseError::MalformedRequest(
            "unexpected trailing tokens in request line".to_string(),
        ));
    }
    let path = raw_target
        .split('?')
        .next()
        .unwrap_or(raw_target)
        .to_string();

    let mut headers = Vec::new();
    let mut content_len: Option<usize> = None;
    let mut chunked = false;
    let mut close_conn = version.eq_ignore_ascii_case("HTTP/1.0");
    loop {
        let rem_hdr = max_header_bytes.saturating_sub(total_header_bytes);
        if rem_hdr == 0 {
            return Err(HttpParseError::HeadersTooLarge);
        }
        let Some(hline) =
            read_bounded_line(reader, rem_hdr, || HttpParseError::HeadersTooLarge)?
        else {
            return Err(HttpParseError::MalformedRequest(
                "unexpected EOF in HTTP headers".to_string(),
            ));
        };
        total_header_bytes = total_header_bytes.saturating_add(hline.len());
        let trimmed = hline.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if headers.len() >= MAX_HEADER_COUNT {
            return Err(HttpParseError::HeadersTooLarge);
        }
        let Some((k, v)) = trimmed.split_once(':') else {
            return Err(HttpParseError::MalformedRequest(
                "header line missing ':'".to_string(),
            ));
        };
        let kl = k.trim().to_ascii_lowercase();
        if kl.is_empty() {
            return Err(HttpParseError::MalformedRequest(
                "empty header name".to_string(),
            ));
        }
        let vt = v.trim().to_string();
        if kl == "content-length" {
            let parsed = vt.parse::<usize>().map_err(|_| {
                HttpParseError::MalformedRequest("invalid Content-Length".to_string())
            })?;
            if let Some(prev) = content_len {
                if prev != parsed {
                    return Err(HttpParseError::MalformedRequest(
                        "conflicting Content-Length headers".to_string(),
                    ));
                }
            }
            content_len = Some(parsed);
        } else if kl == "transfer-encoding" && vt.to_ascii_lowercase().contains("chunked") {
            chunked = true;
        } else if kl == "connection" {
            if vt.eq_ignore_ascii_case("close") {
                close_conn = true;
            } else if vt.eq_ignore_ascii_case("keep-alive") {
                close_conn = false;
            }
        }
        headers.push((kl, vt));
    }

    let mut body = Vec::new();
    if chunked {
        let mut trailer_bytes = 0usize;
        loop {
            let Some(sz_line) = read_bounded_line(reader, MAX_CHUNK_LINE_BYTES, || {
                HttpParseError::MalformedRequest("chunk header line too long".to_string())
            })?
            else {
                return Err(HttpParseError::MalformedRequest(
                    "unexpected EOF in chunked body".to_string(),
                ));
            };
            let hex = sz_line.trim().split(';').next().unwrap_or("").trim();
            let sz = usize::from_str_radix(hex, 16).map_err(|_| {
                HttpParseError::MalformedRequest(format!("invalid chunk size '{hex}'"))
            })?;
            if sz == 0 {
                loop {
                    let rem = max_header_bytes.saturating_sub(trailer_bytes);
                    if rem == 0 {
                        return Err(HttpParseError::HeadersTooLarge);
                    }
                    match read_bounded_line(reader, rem, || HttpParseError::HeadersTooLarge)? {
                        None => break,
                        Some(t) => {
                            trailer_bytes = trailer_bytes.saturating_add(t.len());
                            if t.trim_end_matches(['\r', '\n']).is_empty() {
                                break;
                            }
                        }
                    }
                }
                break;
            }
            let new_len = body
                .len()
                .checked_add(sz)
                .ok_or(HttpParseError::PayloadTooLarge)?;
            if new_len > max_body_bytes {
                return Err(HttpParseError::PayloadTooLarge);
            }
            let start = body.len();
            body.resize(new_len, 0);
            reader
                .read_exact(&mut body[start..])
                .map_err(|e| HttpParseError::Io(format!("read chunk: {e}")))?;
            let mut crlf = [0u8; 2];
            reader
                .read_exact(&mut crlf)
                .map_err(|e| HttpParseError::Io(format!("read chunk crlf: {e}")))?;
            if crlf != *b"\r\n" {
                return Err(HttpParseError::MalformedRequest(
                    "expected CRLF after chunk body".to_string(),
                ));
            }
        }
    } else if let Some(cl) = content_len {
        if cl > max_body_bytes {
            return Err(HttpParseError::PayloadTooLarge);
        }
        if cl > 0 {
            body.resize(cl, 0);
            reader
                .read_exact(&mut body)
                .map_err(|e| HttpParseError::Io(format!("read body: {e}")))?;
        }
    }

    Ok(Some(HttpRequest {
        method,
        path,
        headers,
        body,
        close_conn,
    }))
}

enum ConnState {
    Reading,
    Dispatching(HttpRequest),
    Closing,
}

pub fn handle_http_stream<R: Read, W: Write>(
    reader: &mut BufReader<R>,
    writer: &mut W,
    engine: &EngineHandle,
) {
    let mut state = ConnState::Reading;
    loop {
        state = match state {
            ConnState::Reading => match read_http_request(reader) {
                Ok(Some(req)) => ConnState::Dispatching(req),
                Ok(None) | Err(HttpParseError::Io(_)) => ConnState::Closing,
                Err(err) => {
                    let _ = write_json_error(
                        writer,
                        err.status_line(),
                        &err.to_string(),
                        true,
                    );
                    ConnState::Closing
                }
            },
            ConnState::Dispatching(req) => {
                let keep_open = dispatch_request(&req, writer, engine);
                if keep_open && !req.close_conn {
                    ConnState::Reading
                } else {
                    ConnState::Closing
                }
            }
            ConnState::Closing => break,
        };
    }
}

fn handle_connection(stream: TcpStream, engine: Arc<EngineHandle>) {
    let mut writer = match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    };
    let mut reader = BufReader::new(stream);
    handle_http_stream(&mut reader, &mut writer, &engine);
}

fn write_response<W: Write>(
    w: &mut W,
    status: &str,
    content_type: &str,
    body: &[u8],
    close_conn: bool,
) -> bool {
    let conn = if close_conn { "close" } else { "keep-alive" };
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: {conn}\r\n\r\n",
        body.len()
    );
    if w.write_all(head.as_bytes()).is_err() {
        return false;
    }
    if w.write_all(body).is_err() {
        return false;
    }
    let _ = w.flush();
    !close_conn
}

fn write_json_error<W: Write>(w: &mut W, status: &str, msg: &str, close: bool) -> bool {
    let body = format!("{{\"error\":{{\"message\":{}}}}}", json_escape(msg));
    write_response(w, status, "application/json", body.as_bytes(), close)
}

fn begin_sse<W: Write>(w: &mut W) -> bool {
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    w.write_all(head.as_bytes()).is_ok() && w.flush().is_ok()
}

fn send_sse_data<W: Write>(w: &mut W, json: &str) -> bool {
    let msg = format!("data: {json}\n\n");
    w.write_all(msg.as_bytes()).is_ok() && w.flush().is_ok()
}

fn send_sse_event<W: Write>(w: &mut W, event: &str, json: &str) -> bool {
    let msg = format!("event: {event}\ndata: {json}\n\n");
    w.write_all(msg.as_bytes()).is_ok() && w.flush().is_ok()
}

fn send_sse_comment<W: Write>(w: &mut W, comment: &str) -> bool {
    let msg = format!(": {comment}\n\n");
    w.write_all(msg.as_bytes()).is_ok() && w.flush().is_ok()
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn dispatch_request_to_writer<W: Write>(
    req: &HttpRequest,
    w: &mut W,
    engine: &EngineHandle,
) -> bool {
    dispatch_request(req, w, engine)
}

fn dispatch_request<W: Write>(req: &HttpRequest, w: &mut W, engine: &EngineHandle) -> bool {
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            if engine.is_shutting_down() {
                return write_json_error(w, "503 Service Unavailable", "engine shutting down", true);
            }
            let body = format!(
                "{{\"status\":\"ok\",\"model\":{},\"loaded\":true,\"max_context\":{},\"vram_experts\":{},\"vram_bytes\":{}}}",
                json_escape(&engine.cfg.model_id),
                engine.cfg.max_context,
                engine.cfg.vram_experts_loaded,
                engine.cfg.total_vram_bytes,
            );
            write_response(w, "200 OK", "application/json", body.as_bytes(), req.close_conn)
        }
        ("GET", "/v1/models") => {
            let body = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":{},\"owned_by\":\"tiberius-infer\",\"context_length\":{},\"max_model_len\":{}}}]}}",
                json_escape(&engine.cfg.model_id),
                unix_secs(),
                engine.cfg.max_context,
                engine.cfg.max_context,
            );
            write_response(w, "200 OK", "application/json", body.as_bytes(), req.close_conn)
        }
        ("GET", "/metrics") => {
            let text = engine.render_metrics();
            write_response(
                w,
                "200 OK",
                "text/plain; version=0.0.4",
                text.as_bytes(),
                req.close_conn,
            )
        }
        ("POST", "/v1/chat/completions") => handle_openai_chat(req, w, engine),
        ("POST", "/v1/messages") => handle_anthropic_messages(req, w, engine),
        _ => write_json_error(w, "404 Not Found", "not found", req.close_conn),
    }
}

fn extract_text_content(val: &JVal) -> String {
    match val {
        JVal::Str(s) => s.clone(),
        JVal::Arr(arr) => {
            let mut out = String::new();
            for item in arr {
                if let Some(t) = item.get("text").and_then(|v| v.as_str().ok()) {
                    out.push_str(t);
                } else if let Some(c) = item.get("content").and_then(|v| v.as_str().ok()) {
                    out.push_str(c);
                }
            }
            out
        }
        _ => String::new(),
    }
}

fn parse_priority(root: &JVal, req: &HttpRequest) -> Priority {
    let hdr = req.header("x-priority").unwrap_or("");
    let body_p = root
        .get("priority")
        .or_else(|| root.get("x_priority"))
        .and_then(|v| v.as_str().ok())
        .unwrap_or("");
    if hdr.eq_ignore_ascii_case("batch") || body_p.eq_ignore_ascii_case("batch") {
        Priority::Batch
    } else {
        Priority::Interactive
    }
}

pub fn parse_effort_openai(root: &JVal) -> ReasoningEffort {
    if matches!(root.get("enable_thinking"), Some(JVal::Bool(false))) {
        return ReasoningEffort::NoThink;
    }
    if let Some(JVal::Obj(kw)) = root.get("chat_template_kwargs") {
        if let Some(JVal::Bool(false)) = kw.get("enable_thinking") {
            return ReasoningEffort::NoThink;
        }
    }
    let effort_str = root
        .get("reasoning_effort")
        .and_then(|v| v.as_str().ok())
        .or_else(|| {
            root.get("chat_template_kwargs")
                .and_then(|kw| kw.get("reasoning_effort"))
                .and_then(|v| v.as_str().ok())
        });
    if let Some(s) = effort_str {
        return match s.to_ascii_lowercase().as_str() {
            "max" | "xhigh" => ReasoningEffort::Max,
            "medium" => ReasoningEffort::Medium,
            "low" => ReasoningEffort::Low,
            "none" | "no_think" | "disabled" | "off" => ReasoningEffort::NoThink,
            _ => ReasoningEffort::High,
        };
    }
    ReasoningEffort::High
}

pub fn parse_openai_tools(root: &JVal) -> Vec<ToolSpec> {
    let mut out = Vec::new();
    let Some(JVal::Arr(arr)) = root.get("tools") else {
        return out;
    };
    for t in arr {
        let f = t.get("function").unwrap_or(t);
        let Some(name) = f.get("name").and_then(|v| v.as_str().ok()) else {
            continue;
        };
        let description = f
            .get("description")
            .and_then(|v| v.as_str().ok())
            .unwrap_or("")
            .to_string();
        let parameters_json = f
            .get("parameters")
            .map(jval_to_json)
            .unwrap_or_else(|| "{}".to_string());
        out.push(ToolSpec {
            name: name.to_string(),
            description,
            parameters_json,
        });
    }
    out
}

pub fn parse_sampling(root: &JVal, stop_tokens: &[i32]) -> SamplingParams {
    let max_tokens = root
        .get("max_completion_tokens")
        .or_else(|| root.get("max_tokens"))
        .and_then(|v| v.as_i64().ok())
        .unwrap_or(2048)
        .clamp(1, MAX_COMPLETION_TOKENS as i64) as usize;
    let raw_temp = root
        .get("temperature")
        .and_then(|v| v.as_f64().ok())
        .unwrap_or(0.0) as f32;
    let temperature = if raw_temp.is_finite() {
        raw_temp.clamp(0.0, 100.0)
    } else {
        0.0
    };
    let raw_top_p = root
        .get("top_p")
        .and_then(|v| v.as_f64().ok())
        .unwrap_or(0.95) as f32;
    let top_p = if raw_top_p.is_finite() {
        raw_top_p.clamp(1e-6, 1.0)
    } else {
        0.95
    };
    let top_k = root
        .get("top_k")
        .and_then(|v| v.as_i64().ok())
        .unwrap_or(0)
        .clamp(0, 1_000_000) as usize;
    let seed = root
        .get("seed")
        .and_then(|v| v.as_u64().ok())
        .unwrap_or(0x9e37_79b9_7f4a_7c15);
    SamplingParams {
        temperature,
        top_p,
        top_k,
        max_tokens,
        seed,
        stop_tokens: stop_tokens.to_vec(),
    }
}

fn openai_finish_reason_str(fr: Option<FinishReason>, has_tools: bool) -> &'static str {
    if has_tools {
        "tool_calls"
    } else {
        match fr {
            Some(FinishReason::Length) => "length",
            _ => "stop",
        }
    }
}

pub fn format_tool_calls_json(calls: &[ToolCall], include_index: bool) -> String {
    let items: Vec<String> = calls
        .iter()
        .enumerate()
        .map(|(i, tc)| {
            if include_index {
                format!(
                    "{{\"index\":{i},\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
                    json_escape(&tc.id),
                    json_escape(&tc.name),
                    json_escape(&tc.arguments_json),
                )
            } else {
                format!(
                    "{{\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
                    json_escape(&tc.id),
                    json_escape(&tc.name),
                    json_escape(&tc.arguments_json),
                )
            }
        })
        .collect();
    format!("[{}]", items.join(","))
}

fn send_openai_delta<W: Write>(
    w: &mut W,
    chat_id: &str,
    model: &str,
    created: u64,
    is_think: bool,
    text: &str,
) -> bool {
    if text.is_empty() {
        return true;
    }
    let delta_field = if is_think {
        format!("{{\"reasoning_content\":{}}}", json_escape(text))
    } else {
        format!("{{\"content\":{}}}", json_escape(text))
    };
    let chunk = format!(
        "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{delta_field},\"finish_reason\":null}}]}}",
        json_escape(chat_id),
        json_escape(model),
    );
    send_sse_data(w, &chunk)
}

pub fn format_openai_timings_ms(
    prompt_total: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    prompt_ms: f64,
    predicted_ms: f64,
) -> String {
    let cache_n = cached_tokens.min(prompt_total);
    let prompt_n = prompt_total.saturating_sub(cache_n);
    let prompt_ms = if prompt_ms.is_finite() && prompt_ms > 0.0 {
        prompt_ms
    } else {
        0.0
    };
    let predicted_ms = if predicted_ms.is_finite() && predicted_ms > 0.0 {
        predicted_ms
    } else {
        0.0
    };
    let prompt_per_tok = if prompt_n > 0 {
        prompt_ms / (prompt_n as f64)
    } else {
        0.0
    };
    let prompt_per_sec = if prompt_n > 0 && prompt_ms > 0.0 {
        (prompt_n as f64) / (prompt_ms / 1000.0)
    } else {
        0.0
    };
    let decode_spans = if completion_tokens >= 2 {
        (completion_tokens - 1) as f64
    } else if completion_tokens == 1 && predicted_ms > 0.0 {
        1.0
    } else {
        0.0
    };
    let pred_per_tok = if decode_spans > 0.0 && predicted_ms > 0.0 {
        predicted_ms / decode_spans
    } else {
        0.0
    };
    let pred_per_sec = if decode_spans > 0.0 && predicted_ms > 0.0 {
        decode_spans / (predicted_ms / 1000.0)
    } else {
        0.0
    };
    format!(
        "{{\"cache_n\":{cache_n},\"prompt_n\":{prompt_n},\"prompt_ms\":{prompt_ms:.2},\"prompt_per_token_ms\":{prompt_per_tok:.3},\"prompt_per_second\":{prompt_per_sec:.2},\"predicted_n\":{completion_tokens},\"predicted_ms\":{predicted_ms:.2},\"predicted_per_token_ms\":{pred_per_tok:.3},\"predicted_per_second\":{pred_per_sec:.2}}}"
    )
}

fn format_openai_timings_json(
    prompt_total: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    t_submit: Instant,
    t_first_tok: Option<Instant>,
    t_done: Instant,
) -> String {
    let prompt_end = t_first_tok.unwrap_or(t_done);
    let prompt_ms = prompt_end.duration_since(t_submit).as_secs_f64() * 1000.0;
    let predicted_ms = t_first_tok
        .map(|t1| t_done.duration_since(t1).as_secs_f64() * 1000.0)
        .unwrap_or(0.0);
    format_openai_timings_ms(
        prompt_total,
        cached_tokens,
        completion_tokens,
        prompt_ms,
        predicted_ms,
    )
}

fn checked_openai_n(root: &JVal) -> Result<(), String> {
    if let Some(v) = root.get("n") {
        match v {
            JVal::Int(1) | JVal::Null => Ok(()),
            _ => Err("n: only 1 choice per request is supported".to_string()),
        }
    } else {
        Ok(())
    }
}

fn checked_openai_stream_options(root: &JVal, stream: bool) -> Result<bool, String> {
    let Some(opts) = root.get("stream_options") else {
        return Ok(false);
    };
    if matches!(opts, JVal::Null) {
        return Ok(false);
    }
    let JVal::Obj(_) = opts else {
        return Err("stream_options: expected an object".to_string());
    };
    let Some(inc) = opts.get("include_usage") else {
        return Ok(false);
    };
    match inc {
        JVal::Bool(b) => Ok(*b && stream),
        JVal::Null => Ok(false),
        _ => Err("stream_options.include_usage: expected a boolean".to_string()),
    }
}

fn checked_openai_return_progress(root: &JVal, stream: bool) -> Result<bool, String> {
    let Some(v) = root.get("return_progress") else {
        return Ok(false);
    };
    match v {
        JVal::Bool(b) => Ok(*b && stream),
        JVal::Null => Ok(false),
        _ => Err("return_progress: expected a boolean".to_string()),
    }
}

fn send_openai_progress_chunk<W: Write>(
    w: &mut W,
    chat_id: &str,
    model: &str,
    created: u64,
    prog: PromptProgress,
    t_submit: Instant,
) -> bool {
    let time_ms = t_submit.elapsed().as_secs_f64() * 1000.0;
    let chunk = format!(
        "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":null}},\"finish_reason\":null}}],\"prompt_progress\":{{\"total\":{},\"cache\":{},\"processed\":{},\"time_ms\":{time_ms:.2}}}}}",
        json_escape(chat_id),
        json_escape(model),
        prog.total,
        prog.cache,
        prog.processed,
    );
    send_sse_data(w, &chunk)
}

fn count_reasoning_tokens(tok: &Hy4Tokenizer, token_ids: &[i32], started_in_think: bool) -> usize {
    let mut in_think = started_in_think;
    let mut seen_close = false;
    let mut count = 0usize;
    for &tid in token_ids {
        if tok.stop_tokens.contains(&tid) {
            continue;
        }
        if in_think {
            if tok.think_close_id == Some(tid) {
                in_think = false;
                seen_close = true;
            } else if tok.think_open_id != Some(tid) {
                count += 1;
            }
        } else if tok.think_open_id == Some(tid) && !seen_close && count == 0 {
            in_think = true;
        }
    }
    count
}

fn parse_openai_role(item: &JVal) -> Result<String, String> {
    let role = item
        .get("role")
        .and_then(|v| v.as_str().ok())
        .ok_or_else(|| "message missing string 'role'".to_string())?;
    match role {
        "system" | "developer" | "user" | "assistant" | "tool" => Ok(role.to_string()),
        other => Err(format!("unsupported chat message role '{other}'")),
    }
}

fn parse_anthropic_role(item: &JVal) -> Result<String, String> {
    let role = item
        .get("role")
        .and_then(|v| v.as_str().ok())
        .ok_or_else(|| "message missing string 'role'".to_string())?;
    match role {
        "user" | "assistant" => Ok(role.to_string()),
        other => Err(format!("unsupported message role '{other}'")),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ToolMarkupMode {
    TextTags,
    TokenIds { seen_tool: bool },
}

impl ToolMarkupMode {
    #[inline]
    fn from_tokenizer(tok: &Hy4Tokenizer) -> Self {
        if tok.uses_token_id_tool_markup() {
            Self::TokenIds { seen_tool: false }
        } else {
            Self::TextTags
        }
    }

    #[inline]
    fn uses_token_ids(self) -> bool {
        matches!(self, Self::TokenIds { .. })
    }

    #[inline]
    fn should_flush_holdback(self, emitted_any: bool) -> bool {
        match self {
            Self::TextTags => true,
            Self::TokenIds { seen_tool } => !seen_tool || emitted_any,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SseContentPhase {
    Thinking,
    Content,
    InTokenIdToolCall,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamFinishState {
    Open,
    Finished(Option<FinishReason>),
}

impl StreamFinishState {
    #[inline]
    fn is_finished(self) -> bool {
        matches!(self, Self::Finished(_))
    }

    #[inline]
    fn reason(self) -> Option<FinishReason> {
        match self {
            Self::Open => None,
            Self::Finished(r) => r,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OpenAiWireState {
    Active,
    Failed,
}

pub struct OpenAiSseEncoder<'a> {
    tok: &'a Hy4Tokenizer,
    model: &'a str,
    chat_id: &'a str,
    created: u64,
    prompt_count: usize,
    started_in_think: bool,
    include_usage: bool,
    tools: &'a [ToolSpec],
}

pub struct OpenAiSseStream<'a> {
    tok: &'a Hy4Tokenizer,
    model: &'a str,
    chat_id: &'a str,
    created: u64,
    prompt_count: usize,
    started_in_think: bool,
    include_usage: bool,
    tools: &'a [ToolSpec],
    dec: StreamUtf8Decoder,
    phase: SseContentPhase,
    tool_markup: ToolMarkupMode,
    tool_filter: ToolTagHoldback,
    tok_ids: Vec<i32>,
    cached_tokens: usize,
    completion_tokens: usize,
    finish_state: StreamFinishState,
    wire: OpenAiWireState,
}

impl<'a> OpenAiSseEncoder<'a> {
    pub fn new(
        tok: &'a Hy4Tokenizer,
        model: &'a str,
        chat_id: &'a str,
        created: u64,
        prompt_count: usize,
        started_in_think: bool,
        include_usage: bool,
        tools: &'a [ToolSpec],
    ) -> Self {
        Self {
            tok,
            model,
            chat_id,
            created,
            prompt_count,
            started_in_think,
            include_usage,
            tools,
        }
    }

    pub fn start<W: Write>(self, w: &mut W) -> Option<OpenAiSseStream<'a>> {
        if !begin_sse(w) {
            return None;
        }
        let init_chunk = format!(
            "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"\"}},\"finish_reason\":null}}]}}",
            json_escape(self.chat_id),
            self.created,
            json_escape(self.model),
        );
        if !send_sse_data(w, &init_chunk) {
            return None;
        }
        let tool_markup = ToolMarkupMode::from_tokenizer(self.tok);
        let tool_filter = if tool_markup.uses_token_ids() {
            ToolTagHoldback::leading_ws_only()
        } else {
            ToolTagHoldback::for_dialect(self.tok.dialect)
        };
        let phase = if self.started_in_think {
            SseContentPhase::Thinking
        } else {
            SseContentPhase::Content
        };
        Some(OpenAiSseStream {
            tok: self.tok,
            model: self.model,
            chat_id: self.chat_id,
            created: self.created,
            prompt_count: self.prompt_count,
            started_in_think: self.started_in_think,
            include_usage: self.include_usage,
            tools: self.tools,
            dec: StreamUtf8Decoder::default(),
            phase,
            tool_markup,
            tool_filter,
            tok_ids: Vec::new(),
            cached_tokens: 0,
            completion_tokens: 0,
            finish_state: StreamFinishState::Open,
            wire: OpenAiWireState::Active,
        })
    }
}

impl<'a> OpenAiSseStream<'a> {
    #[inline]
    pub fn is_finished(&self) -> bool {
        self.finish_state.is_finished()
    }

    pub fn push_delta<W: Write>(&mut self, w: &mut W, ev: &StepDelta) -> bool {
        if self.wire == OpenAiWireState::Failed {
            return false;
        }
        if self.finish_state.is_finished() {
            return true;
        }
        self.cached_tokens = ev.cached_tokens;
        self.completion_tokens = ev.completion_tokens;
        if let Some(tid) = ev.token_id() {
            if !self.tok.stop_tokens.contains(&tid) {
                self.tok_ids.push(tid);
                match self.phase {
                    SseContentPhase::InTokenIdToolCall => {
                        assert!(self.tool_markup.uses_token_ids());
                        if self.tok.tool_call_close_id == Some(tid) {
                            let _ = self.dec.flush();
                            self.phase = SseContentPhase::Content;
                        }
                    }
                    SseContentPhase::Content => {
                        if self.tool_markup.uses_token_ids()
                            && self.tok.tool_call_open_id == Some(tid)
                        {
                            let flushed = self.dec.flush();
                            if !flushed.is_empty() {
                                let emit = self.tool_filter.push(&flushed);
                                if !send_openai_delta(
                                    w,
                                    self.chat_id,
                                    self.model,
                                    self.created,
                                    false,
                                    &emit,
                                ) {
                                    self.wire = OpenAiWireState::Failed;
                                    return false;
                                }
                            }
                            self.tool_filter.discard_leading_ws();
                            self.tool_markup = ToolMarkupMode::TokenIds { seen_tool: true };
                            self.phase = SseContentPhase::InTokenIdToolCall;
                        } else if self.tok.think_open_id == Some(tid) {
                            match self.tool_markup {
                                ToolMarkupMode::TokenIds { .. } => {
                                    self.tool_filter.discard_leading_ws();
                                }
                                ToolMarkupMode::TextTags => {
                                    let pending = self.tool_filter.flush();
                                    if !send_openai_delta(
                                        w,
                                        self.chat_id,
                                        self.model,
                                        self.created,
                                        false,
                                        &pending,
                                    ) {
                                        self.wire = OpenAiWireState::Failed;
                                        return false;
                                    }
                                }
                            }
                            self.phase = SseContentPhase::Thinking;
                        } else if self.tok.think_close_id == Some(tid) {
                            let flushed = self.dec.flush();
                            if !flushed.is_empty() {
                                let emit = self.tool_filter.push(&flushed);
                                if !send_openai_delta(
                                    w,
                                    self.chat_id,
                                    self.model,
                                    self.created,
                                    false,
                                    &emit,
                                ) {
                                    self.wire = OpenAiWireState::Failed;
                                    return false;
                                }
                            }
                        } else {
                            let piece = self.dec.push_token(self.tok, tid, true);
                            if !piece.is_empty() {
                                let emit = self.tool_filter.push(&piece);
                                if !send_openai_delta(
                                    w,
                                    self.chat_id,
                                    self.model,
                                    self.created,
                                    false,
                                    &emit,
                                ) {
                                    self.wire = OpenAiWireState::Failed;
                                    return false;
                                }
                            }
                        }
                    }
                    SseContentPhase::Thinking => {
                        if self.tok.think_open_id == Some(tid) {
                        } else if self.tok.think_close_id == Some(tid) {
                            let flushed = self.dec.flush();
                            if !flushed.is_empty()
                                && !send_openai_delta(
                                    w,
                                    self.chat_id,
                                    self.model,
                                    self.created,
                                    true,
                                    &flushed,
                                )
                            {
                                self.wire = OpenAiWireState::Failed;
                                return false;
                            }
                            self.phase = SseContentPhase::Content;
                        } else {
                            let piece = self.dec.push_token(self.tok, tid, true);
                            if !piece.is_empty()
                                && !send_openai_delta(
                                    w,
                                    self.chat_id,
                                    self.model,
                                    self.created,
                                    true,
                                    &piece,
                                )
                            {
                                self.wire = OpenAiWireState::Failed;
                                return false;
                            }
                        }
                    }
                }
            }
        }
        if ev.is_finished() {
            self.finish_state = StreamFinishState::Finished(ev.finish_reason());
        }
        true
    }

    pub fn finish<W: Write>(mut self, w: &mut W, prompt_ms: f64, predicted_ms: f64) -> bool {
        if self.wire == OpenAiWireState::Failed {
            return false;
        }
        match self.phase {
            SseContentPhase::InTokenIdToolCall => {}
            SseContentPhase::Thinking => {
                let tail = self.dec.flush();
                if !tail.is_empty()
                    && !send_openai_delta(w, self.chat_id, self.model, self.created, true, &tail)
                {
                    return false;
                }
                if self
                    .tool_markup
                    .should_flush_holdback(self.tool_filter.emitted_any())
                {
                    let held = self.tool_filter.flush();
                    if !held.is_empty()
                        && !send_openai_delta(
                            w,
                            self.chat_id,
                            self.model,
                            self.created,
                            false,
                            &held,
                        )
                    {
                        return false;
                    }
                }
            }
            SseContentPhase::Content => {
                let tail = self.dec.flush();
                if !tail.is_empty() {
                    let emit = self.tool_filter.push(&tail);
                    if !send_openai_delta(w, self.chat_id, self.model, self.created, false, &emit) {
                        return false;
                    }
                }
                if self
                    .tool_markup
                    .should_flush_holdback(self.tool_filter.emitted_any())
                {
                    let held = self.tool_filter.flush();
                    if !held.is_empty()
                        && !send_openai_delta(
                            w,
                            self.chat_id,
                            self.model,
                            self.created,
                            false,
                            &held,
                        )
                    {
                        return false;
                    }
                }
            }
        }

        let reasoning_tokens =
            count_reasoning_tokens(self.tok, &self.tok_ids, self.started_in_think);
        let parsed = self.tok.parse_completion_tokens_with_tools(
            &self.tok_ids,
            self.started_in_think,
            self.tools,
        );
        if !parsed.tool_calls.is_empty() {
            let tc_delta = format!(
                "{{\"tool_calls\":{}}}",
                format_tool_calls_json(&parsed.tool_calls, true)
            );
            let chunk = format!(
                "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{tc_delta},\"finish_reason\":null}}]}}",
                json_escape(self.chat_id),
                self.created,
                json_escape(self.model),
            );
            if !send_sse_data(w, &chunk) {
                return false;
            }
        }

        let fr = openai_finish_reason_str(self.finish_state.reason(), !parsed.tool_calls.is_empty());
        let timings = format_openai_timings_ms(
            self.prompt_count,
            self.cached_tokens,
            self.completion_tokens,
            prompt_ms,
            predicted_ms,
        );
        let usage_json = format!(
            "{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{reasoning_tokens}}}}}",
            self.prompt_count,
            self.completion_tokens,
            self.prompt_count + self.completion_tokens,
            self.cached_tokens,
        );
        if self.include_usage {
            let final_chunk = format!(
                "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}],\"usage\":null,\"timings\":{timings}}}",
                json_escape(self.chat_id),
                self.created,
                json_escape(self.model),
                json_escape(fr),
            );
            if !send_sse_data(w, &final_chunk) {
                return false;
            }
            let usage_chunk = format!(
                "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[],\"usage\":{usage_json}}}",
                json_escape(self.chat_id),
                self.created,
                json_escape(self.model),
            );
            if !send_sse_data(w, &usage_chunk) {
                return false;
            }
        } else {
            let final_chunk = format!(
                "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}],\"usage\":{usage_json},\"timings\":{timings}}}",
                json_escape(self.chat_id),
                self.created,
                json_escape(self.model),
                json_escape(fr),
            );
            if !send_sse_data(w, &final_chunk) {
                return false;
            }
        }
        w.write_all(b"data: [DONE]\n\n").is_ok() && w.flush().is_ok()
    }
}

pub fn write_openai_sse_response<W: Write>(
    w: &mut W,
    tok: &Hy4Tokenizer,
    model: &str,
    chat_id: &str,
    created: u64,
    prompt_count: usize,
    started_in_think: bool,
    include_usage: bool,
    tools: &[ToolSpec],
    deltas: &[StepDelta],
    prompt_ms: f64,
    predicted_ms: f64,
) -> bool {
    let Some(mut enc) = OpenAiSseEncoder::new(
        tok,
        model,
        chat_id,
        created,
        prompt_count,
        started_in_think,
        include_usage,
        tools,
    )
    .start(w) else {
        return false;
    };
    for ev in deltas {
        if !enc.push_delta(w, ev) {
            return false;
        }
        if ev.is_finished() {
            break;
        }
    }
    enc.finish(w, prompt_ms, predicted_ms)
}

fn handle_openai_chat<W: Write>(req: &HttpRequest, w: &mut W, engine: &EngineHandle) -> bool {
    let root = match parse_json(&req.body, true) {
        Ok(v) => v,
        Err(e) => return write_json_error(w, "400 Bad Request", &e, req.close_conn),
    };
    if let Err(e) = checked_openai_n(&root) {
        return write_json_error(w, "400 Bad Request", &e, req.close_conn);
    }
    let stream = matches!(root.get("stream"), Some(JVal::Bool(true)));
    let include_usage = match checked_openai_stream_options(&root, stream) {
        Ok(b) => b,
        Err(e) => return write_json_error(w, "400 Bad Request", &e, req.close_conn),
    };
    let return_progress = match checked_openai_return_progress(&root, stream) {
        Ok(b) => b,
        Err(e) => return write_json_error(w, "400 Bad Request", &e, req.close_conn),
    };
    let msg_arr = match root.get("messages").and_then(|v| v.as_arr().ok()) {
        Some(a) => a,
        None => {
            return write_json_error(w, "400 Bad Request", "missing 'messages'", req.close_conn)
        }
    };
    let mut messages = Vec::with_capacity(msg_arr.len());
    let mut tool_call_ids: Vec<Option<String>> = Vec::with_capacity(msg_arr.len());
    for item in msg_arr {
        let role = match parse_openai_role(item) {
            Ok(r) => r,
            Err(e) => return write_json_error(w, "400 Bad Request", &e, req.close_conn),
        };
        let raw_content = item
            .get("content")
            .map(extract_text_content)
            .unwrap_or_default();
        let content = if role == "system" || role == "developer" {
            pin_billing_stamp(&raw_content)
        } else {
            raw_content
        };
        let reasoning_content = item
            .get("reasoning_content")
            .or_else(|| item.get("reasoning"))
            .and_then(|v| v.as_str().ok())
            .map(ToString::to_string);
        let tc_id = item
            .get("tool_call_id")
            .and_then(|v| v.as_str().ok())
            .map(ToString::to_string);
        let mut tool_calls = Vec::new();
        if let Some(JVal::Arr(tcs)) = item.get("tool_calls") {
            for (idx, tc) in tcs.iter().enumerate() {
                let id = tc
                    .get("id")
                    .and_then(|v| v.as_str().ok())
                    .map(ToString::to_string)
                    .unwrap_or_else(|| format!("call_{}", idx + 1));
                let f = tc.get("function").unwrap_or(tc);
                let fn_name = f
                    .get("name")
                    .and_then(|v| v.as_str().ok())
                    .unwrap_or("")
                    .to_string();
                let args_json = match f.get("arguments") {
                    Some(JVal::Str(s)) => s.clone(),
                    Some(v) => jval_to_json(v),
                    None => "{}".to_string(),
                };
                tool_calls.push(ToolCall {
                    id,
                    name: fn_name,
                    arguments_json: args_json,
                });
            }
        }
        messages.push(ChatMessage {
            role,
            content,
            reasoning_content,
            tool_calls,
        });
        tool_call_ids.push(tc_id);
    }
    reorder_tool_messages(&mut messages, &tool_call_ids);

    let tools = engine.stabilize_tools(parse_openai_tools(&root));
    let effort = parse_effort_openai(&root);
    let priority = parse_priority(&root, req);
    let sampling = parse_sampling(&root, &engine.tokenizer.stop_tokens);

    let prompt_tokens = engine.encode_chat_prompt_cached(&messages, &tools, effort, true);
    let prompt_count = prompt_tokens.len();
    if engine.cfg.max_context > 0 && prompt_count >= engine.cfg.max_context {
        return write_json_error(
            w,
            "400 Bad Request",
            &format!(
                "prompt length {prompt_count} exceeds max_context {}",
                engine.cfg.max_context
            ),
            req.close_conn,
        );
    }
    let model = root
        .get("model")
        .and_then(|v| v.as_str().ok())
        .unwrap_or(&engine.cfg.model_id)
        .to_string();

    let t_submit = Instant::now();
    let (req_id, rx) = match engine.try_submit(priority, prompt_tokens, sampling) {
        Ok(pair) => pair,
        Err(SubmitError::QueueFull) => {
            return write_json_error(
                w,
                "503 Service Unavailable",
                "engine queue saturated: max queued requests reached",
                req.close_conn,
            );
        }
        Err(SubmitError::Shutdown) => {
            return write_json_error(w, "503 Service Unavailable", "engine shutting down", true);
        }
    };
    let chat_id = format!("chatcmpl-{req_id}");
    let created = unix_secs();
    let started_in_think = effort != ReasoningEffort::NoThink;

    if !stream {
        let mut tok_ids = Vec::new();
        let mut cached_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut finish_reason = None;
        let mut completed = false;
        let mut t_first_tok: Option<Instant> = None;
        while let Ok(ev) = rx.recv() {
            cached_tokens = ev.cached_tokens;
            completion_tokens = ev.completion_tokens;
            if let Some(tid) = ev.token_id() {
                if t_first_tok.is_none() {
                    t_first_tok = Some(Instant::now());
                }
                if !engine.tokenizer.stop_tokens.contains(&tid) {
                    tok_ids.push(tid);
                }
            }
            if ev.is_finished() {
                finish_reason = ev.finish_reason();
                completed = true;
                break;
            }
        }
        let t_done = Instant::now();
        if !completed && engine.is_shutting_down() {
            return write_json_error(w, "503 Service Unavailable", "engine shutting down", true);
        }
        let reasoning_tokens = count_reasoning_tokens(&engine.tokenizer, &tok_ids, started_in_think);
        let parsed = engine
            .tokenizer
            .parse_completion_tokens_with_tools(&tok_ids, started_in_think, &tools);
        let fr = openai_finish_reason_str(finish_reason, !parsed.tool_calls.is_empty());

        let content_json = if parsed.content.is_empty() && !parsed.tool_calls.is_empty() {
            "null".to_string()
        } else {
            json_escape(&parsed.content)
        };
        let mut extra_fields = String::new();
        if !parsed.reasoning_content.is_empty() {
            extra_fields.push_str(&format!(
                ",\"reasoning_content\":{}",
                json_escape(&parsed.reasoning_content)
            ));
        }
        if !parsed.tool_calls.is_empty() {
            extra_fields.push_str(&format!(
                ",\"tool_calls\":{}",
                format_tool_calls_json(&parsed.tool_calls, false)
            ));
        }
        let timings = format_openai_timings_json(
            prompt_count,
            cached_tokens,
            completion_tokens,
            t_submit,
            t_first_tok,
            t_done,
        );
        let body = format!(
            "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{content_json}{extra_fields}}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{prompt_count},\"completion_tokens\":{completion_tokens},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{cached_tokens}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{reasoning_tokens}}}}},\"timings\":{timings}}}",
            json_escape(&chat_id),
            json_escape(&model),
            json_escape(fr),
            prompt_count + completion_tokens,
        );
        return write_response(w, "200 OK", "application/json", body.as_bytes(), req.close_conn);
    }

    let Some(mut enc) = OpenAiSseEncoder::new(
        &engine.tokenizer,
        &model,
        &chat_id,
        created,
        prompt_count,
        started_in_think,
        include_usage,
        &tools,
    )
    .start(w) else {
        return false;
    };

    let mut completed = false;
    let mut t_first_tok: Option<Instant> = None;
    let mut reading_prompt = return_progress;
    let mut last_sent_progress: Option<PromptProgress> = None;
    let mut last_ping = Instant::now();

    loop {
        let wait_dur = if reading_prompt {
            Duration::from_millis(100)
        } else {
            SSE_KEEPALIVE_INTERVAL
        };
        let ev = match rx.recv_timeout(wait_dur) {
            Ok(ev) => ev,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if reading_prompt {
                    if let Some(p) = engine.prompt_progress(req_id) {
                        if last_sent_progress != Some(p) {
                            if !send_openai_progress_chunk(w, &chat_id, &model, created, p, t_submit)
                            {
                                return false;
                            }
                            last_sent_progress = Some(p);
                        }
                    }
                    if last_ping.elapsed() >= SSE_KEEPALIVE_INTERVAL {
                        if !send_sse_comment(w, "ping") {
                            return false;
                        }
                        last_ping = Instant::now();
                    }
                    continue;
                }
                if !send_sse_comment(w, "ping") {
                    return false;
                }
                last_ping = Instant::now();
                continue;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };
        if reading_prompt {
            reading_prompt = false;
            let final_p = PromptProgress {
                total: prompt_count,
                cache: ev.cached_tokens.min(prompt_count),
                processed: prompt_count,
            };
            if last_sent_progress != Some(final_p) {
                if !send_openai_progress_chunk(w, &chat_id, &model, created, final_p, t_submit) {
                    return false;
                }
                last_sent_progress = Some(final_p);
            }
        }
        if ev.token_id().is_some() && t_first_tok.is_none() {
            t_first_tok = Some(Instant::now());
        }
        if !enc.push_delta(w, &ev) {
            return false;
        }
        if ev.is_finished() {
            completed = true;
            break;
        }
    }
    if !completed && engine.is_shutting_down() {
        return false;
    }
    let t_done = Instant::now();
    let prompt_end = t_first_tok.unwrap_or(t_done);
    let prompt_ms = prompt_end.duration_since(t_submit).as_secs_f64() * 1000.0;
    let predicted_ms = t_first_tok
        .map(|t1| t_done.duration_since(t1).as_secs_f64() * 1000.0)
        .unwrap_or(0.0);
    let _ = enc.finish(w, prompt_ms, predicted_ms);
    false
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AnthropicBlockKind {
    Thinking,
    Text,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AnthropicWireState {
    AwaitingMessageStart,
    BetweenBlocks { next_block_idx: usize },
    InBlock { kind: AnthropicBlockKind, block_idx: usize },
    Failed,
}

impl AnthropicWireState {
    fn ensure_message_start<W: Write>(
        &mut self,
        w: &mut W,
        msg_id: &str,
        model: &str,
        input_tokens: usize,
        cached_tokens: usize,
    ) -> bool {
        match *self {
            Self::Failed => false,
            Self::BetweenBlocks { .. } | Self::InBlock { .. } => true,
            Self::AwaitingMessageStart => {
                let start_ev = format!(
                    "{{\"type\":\"message_start\",\"message\":{{\"id\":{},\"type\":\"message\",\"role\":\"assistant\",\"model\":{},\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{},\"cache_read_input_tokens\":{},\"output_tokens\":0}}}}}}",
                    json_escape(msg_id),
                    json_escape(model),
                    input_tokens,
                    cached_tokens,
                );
                if !send_sse_event(w, "message_start", &start_ev) {
                    *self = Self::Failed;
                    return false;
                }
                *self = Self::BetweenBlocks { next_block_idx: 0 };
                true
            }
        }
    }

    fn send_delta<W: Write>(
        &mut self,
        w: &mut W,
        want: AnthropicBlockKind,
        text: &str,
    ) -> bool {
        if matches!(*self, Self::Failed) {
            return false;
        }
        if text.is_empty() {
            return true;
        }
        let block_idx = match *self {
            Self::Failed | Self::AwaitingMessageStart => {
                *self = Self::Failed;
                return false;
            }
            Self::InBlock { kind, block_idx } if kind == want => block_idx,
            Self::InBlock { block_idx, .. } => {
                let stop = format!("{{\"type\":\"content_block_stop\",\"index\":{block_idx}}}");
                if !send_sse_event(w, "content_block_stop", &stop) {
                    *self = Self::Failed;
                    return false;
                }
                let next_idx = block_idx + 1;
                let payload = match want {
                    AnthropicBlockKind::Thinking => format!(
                        "{{\"type\":\"content_block_start\",\"index\":{next_idx},\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}"
                    ),
                    AnthropicBlockKind::Text => format!(
                        "{{\"type\":\"content_block_start\",\"index\":{next_idx},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}"
                    ),
                };
                if !send_sse_event(w, "content_block_start", &payload) {
                    *self = Self::Failed;
                    return false;
                }
                *self = Self::InBlock {
                    kind: want,
                    block_idx: next_idx,
                };
                next_idx
            }
            Self::BetweenBlocks { next_block_idx } => {
                let payload = match want {
                    AnthropicBlockKind::Thinking => format!(
                        "{{\"type\":\"content_block_start\",\"index\":{next_block_idx},\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}"
                    ),
                    AnthropicBlockKind::Text => format!(
                        "{{\"type\":\"content_block_start\",\"index\":{next_block_idx},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}"
                    ),
                };
                if !send_sse_event(w, "content_block_start", &payload) {
                    *self = Self::Failed;
                    return false;
                }
                *self = Self::InBlock {
                    kind: want,
                    block_idx: next_block_idx,
                };
                next_block_idx
            }
        };
        let delta = match want {
            AnthropicBlockKind::Thinking => format!(
                "{{\"type\":\"content_block_delta\",\"index\":{block_idx},\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":{}}}}}",
                json_escape(text)
            ),
            AnthropicBlockKind::Text => format!(
                "{{\"type\":\"content_block_delta\",\"index\":{block_idx},\"delta\":{{\"type\":\"text_delta\",\"text\":{}}}}}",
                json_escape(text)
            ),
        };
        if !send_sse_event(w, "content_block_delta", &delta) {
            *self = Self::Failed;
            return false;
        }
        true
    }

    fn close_open_block<W: Write>(&mut self, w: &mut W) -> bool {
        match *self {
            Self::Failed | Self::AwaitingMessageStart => {
                *self = Self::Failed;
                false
            }
            Self::BetweenBlocks { .. } => true,
            Self::InBlock { block_idx, .. } => {
                let stop = format!("{{\"type\":\"content_block_stop\",\"index\":{block_idx}}}");
                if !send_sse_event(w, "content_block_stop", &stop) {
                    *self = Self::Failed;
                    return false;
                }
                *self = Self::BetweenBlocks {
                    next_block_idx: block_idx + 1,
                };
                true
            }
        }
    }

    fn emit_tool_use_block<W: Write>(&mut self, w: &mut W, tc: &ToolCall) -> bool {
        let Self::BetweenBlocks { next_block_idx } = *self else {
            *self = Self::Failed;
            return false;
        };
        let bs = format!(
            "{{\"type\":\"content_block_start\",\"index\":{next_block_idx},\"content_block\":{{\"type\":\"tool_use\",\"id\":{},\"name\":{},\"input\":{{}}}}}}",
            json_escape(&tc.id),
            json_escape(&tc.name),
        );
        if !send_sse_event(w, "content_block_start", &bs) {
            *self = Self::Failed;
            return false;
        }
        let bd = format!(
            "{{\"type\":\"content_block_delta\",\"index\":{next_block_idx},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":{}}}}}",
            json_escape(&tc.arguments_json),
        );
        if !send_sse_event(w, "content_block_delta", &bd) {
            *self = Self::Failed;
            return false;
        }
        let be = format!("{{\"type\":\"content_block_stop\",\"index\":{next_block_idx}}}");
        if !send_sse_event(w, "content_block_stop", &be) {
            *self = Self::Failed;
            return false;
        }
        *self = Self::BetweenBlocks {
            next_block_idx: next_block_idx + 1,
        };
        true
    }
}

pub struct AnthropicSseEncoder<'a> {
    tok: &'a Hy4Tokenizer,
    model: &'a str,
    msg_id: &'a str,
    input_tokens: usize,
    started_in_think: bool,
    tools: &'a [ToolSpec],
}

pub struct AnthropicSseStream<'a> {
    tok: &'a Hy4Tokenizer,
    model: &'a str,
    msg_id: &'a str,
    input_tokens: usize,
    started_in_think: bool,
    tools: &'a [ToolSpec],
    wire: AnthropicWireState,
    dec: StreamUtf8Decoder,
    phase: SseContentPhase,
    tool_markup: ToolMarkupMode,
    tool_filter: ToolTagHoldback,
    tok_ids: Vec<i32>,
    cached_tokens: usize,
    out_tokens: usize,
    finish_state: StreamFinishState,
}

impl<'a> AnthropicSseEncoder<'a> {
    pub fn new(
        tok: &'a Hy4Tokenizer,
        model: &'a str,
        msg_id: &'a str,
        input_tokens: usize,
        started_in_think: bool,
        tools: &'a [ToolSpec],
    ) -> Self {
        Self {
            tok,
            model,
            msg_id,
            input_tokens,
            started_in_think,
            tools,
        }
    }

    pub fn start<W: Write>(self, w: &mut W) -> Option<AnthropicSseStream<'a>> {
        if !begin_sse(w) {
            return None;
        }
        let tool_markup = ToolMarkupMode::from_tokenizer(self.tok);
        let tool_filter = if tool_markup.uses_token_ids() {
            ToolTagHoldback::leading_ws_only()
        } else {
            ToolTagHoldback::for_dialect(self.tok.dialect)
        };
        let phase = if self.started_in_think {
            SseContentPhase::Thinking
        } else {
            SseContentPhase::Content
        };
        Some(AnthropicSseStream {
            tok: self.tok,
            model: self.model,
            msg_id: self.msg_id,
            input_tokens: self.input_tokens,
            started_in_think: self.started_in_think,
            tools: self.tools,
            wire: AnthropicWireState::AwaitingMessageStart,
            dec: StreamUtf8Decoder::default(),
            phase,
            tool_markup,
            tool_filter,
            tok_ids: Vec::new(),
            cached_tokens: 0,
            out_tokens: 0,
            finish_state: StreamFinishState::Open,
        })
    }
}

impl<'a> AnthropicSseStream<'a> {
    #[inline]
    pub fn is_finished(&self) -> bool {
        self.finish_state.is_finished()
    }

    pub fn push_delta<W: Write>(&mut self, w: &mut W, ev: &StepDelta) -> bool {
        if matches!(self.wire, AnthropicWireState::Failed) {
            return false;
        }
        if self.finish_state.is_finished() {
            return true;
        }
        self.cached_tokens = ev.cached_tokens;
        self.out_tokens = ev.completion_tokens;
        if !self.wire.ensure_message_start(
            w,
            self.msg_id,
            self.model,
            self.input_tokens,
            self.cached_tokens,
        ) {
            return false;
        }
        if let Some(tid) = ev.token_id() {
            if !self.tok.stop_tokens.contains(&tid) {
                self.tok_ids.push(tid);
                match self.phase {
                    SseContentPhase::InTokenIdToolCall => {
                        assert!(self.tool_markup.uses_token_ids());
                        if self.tok.tool_call_close_id == Some(tid) {
                            let _ = self.dec.flush();
                            self.phase = SseContentPhase::Content;
                        }
                    }
                    SseContentPhase::Content => {
                        if self.tool_markup.uses_token_ids()
                            && self.tok.tool_call_open_id == Some(tid)
                        {
                            let flushed = self.dec.flush();
                            if !flushed.is_empty() {
                                let emit = self.tool_filter.push(&flushed);
                                if !self.wire.send_delta(w, AnthropicBlockKind::Text, &emit) {
                                    return false;
                                }
                            }
                            self.tool_filter.discard_leading_ws();
                            self.tool_markup = ToolMarkupMode::TokenIds { seen_tool: true };
                            self.phase = SseContentPhase::InTokenIdToolCall;
                        } else if self.tok.think_open_id == Some(tid) {
                            match self.tool_markup {
                                ToolMarkupMode::TokenIds { .. } => {
                                    self.tool_filter.discard_leading_ws();
                                }
                                ToolMarkupMode::TextTags => {
                                    let pending = self.tool_filter.flush();
                                    if !self.wire.send_delta(w, AnthropicBlockKind::Text, &pending)
                                    {
                                        return false;
                                    }
                                }
                            }
                            self.phase = SseContentPhase::Thinking;
                        } else if self.tok.think_close_id == Some(tid) {
                            let flushed = self.dec.flush();
                            if !flushed.is_empty() {
                                let emit = self.tool_filter.push(&flushed);
                                if !self.wire.send_delta(w, AnthropicBlockKind::Text, &emit) {
                                    return false;
                                }
                            }
                        } else {
                            let piece = self.dec.push_token(self.tok, tid, true);
                            if !piece.is_empty() {
                                let emit = self.tool_filter.push(&piece);
                                if !self.wire.send_delta(w, AnthropicBlockKind::Text, &emit) {
                                    return false;
                                }
                            }
                        }
                    }
                    SseContentPhase::Thinking => {
                        if self.tok.think_open_id == Some(tid) {
                        } else if self.tok.think_close_id == Some(tid) {
                            let flushed = self.dec.flush();
                            if !flushed.is_empty()
                                && !self.wire.send_delta(w, AnthropicBlockKind::Thinking, &flushed)
                            {
                                return false;
                            }
                            self.phase = SseContentPhase::Content;
                        } else {
                            let piece = self.dec.push_token(self.tok, tid, true);
                            if !piece.is_empty()
                                && !self.wire.send_delta(w, AnthropicBlockKind::Thinking, &piece)
                            {
                                return false;
                            }
                        }
                    }
                }
            }
        }
        if ev.is_finished() {
            self.finish_state = StreamFinishState::Finished(ev.finish_reason());
        }
        true
    }

    pub fn finish<W: Write>(mut self, w: &mut W) -> bool {
        if !self.wire.ensure_message_start(
            w,
            self.msg_id,
            self.model,
            self.input_tokens,
            self.cached_tokens,
        ) {
            return false;
        }
        match self.phase {
            SseContentPhase::InTokenIdToolCall => {}
            SseContentPhase::Thinking => {
                let tail = self.dec.flush();
                if !tail.is_empty()
                    && !self.wire.send_delta(w, AnthropicBlockKind::Thinking, &tail)
                {
                    return false;
                }
                if self
                    .tool_markup
                    .should_flush_holdback(self.tool_filter.emitted_any())
                {
                    let held = self.tool_filter.flush();
                    if !held.is_empty()
                        && !self.wire.send_delta(w, AnthropicBlockKind::Text, &held)
                    {
                        return false;
                    }
                }
            }
            SseContentPhase::Content => {
                let tail = self.dec.flush();
                if !tail.is_empty() {
                    let emit = self.tool_filter.push(&tail);
                    if !self.wire.send_delta(w, AnthropicBlockKind::Text, &emit) {
                        return false;
                    }
                }
                if self
                    .tool_markup
                    .should_flush_holdback(self.tool_filter.emitted_any())
                {
                    let held = self.tool_filter.flush();
                    if !held.is_empty()
                        && !self.wire.send_delta(w, AnthropicBlockKind::Text, &held)
                    {
                        return false;
                    }
                }
            }
        }
        if !self.wire.close_open_block(w) {
            return false;
        }

        let parsed = self.tok.parse_completion_tokens_with_tools(
            &self.tok_ids,
            self.started_in_think,
            self.tools,
        );
        for tc in &parsed.tool_calls {
            if !self.wire.emit_tool_use_block(w, tc) {
                return false;
            }
        }

        let stop_reason = if !parsed.tool_calls.is_empty() {
            "tool_use"
        } else if self.finish_state.reason() == Some(FinishReason::Length) {
            "max_tokens"
        } else {
            "end_turn"
        };
        let md = format!(
            "{{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":{},\"stop_sequence\":null}},\"usage\":{{\"input_tokens\":{},\"cache_read_input_tokens\":{},\"output_tokens\":{}}}}}",
            json_escape(stop_reason),
            self.input_tokens,
            self.cached_tokens,
            self.out_tokens,
        );
        if !send_sse_event(w, "message_delta", &md) {
            return false;
        }
        send_sse_event(w, "message_stop", r#"{"type":"message_stop"}"#)
    }
}

pub fn write_anthropic_sse_response<W: Write>(
    w: &mut W,
    tok: &Hy4Tokenizer,
    model: &str,
    msg_id: &str,
    input_tokens: usize,
    started_in_think: bool,
    tools: &[ToolSpec],
    deltas: &[StepDelta],
) -> bool {
    let Some(mut enc) = AnthropicSseEncoder::new(
        tok,
        model,
        msg_id,
        input_tokens,
        started_in_think,
        tools,
    )
    .start(w) else {
        return false;
    };
    for ev in deltas {
        if !enc.push_delta(w, ev) {
            return false;
        }
        if ev.is_finished() {
            break;
        }
    }
    enc.finish(w)
}

fn handle_anthropic_messages<W: Write>(
    req: &HttpRequest,
    w: &mut W,
    engine: &EngineHandle,
) -> bool {
    let root = match parse_json(&req.body, true) {
        Ok(v) => v,
        Err(e) => return write_json_error(w, "400 Bad Request", &e, req.close_conn),
    };
    let mut messages = Vec::new();
    let mut tool_call_ids: Vec<Option<String>> = Vec::new();
    if let Some(sys) = root.get("system") {
        let st = pin_billing_stamp(&extract_text_content(sys));
        if !st.is_empty() {
            messages.push(ChatMessage {
                role: "system".to_string(),
                content: st,
                reasoning_content: None,
                tool_calls: vec![],
            });
            tool_call_ids.push(None);
        }
    }
    let Some(msg_arr) = root.get("messages").and_then(|v| v.as_arr().ok()) else {
        return write_json_error(w, "400 Bad Request", "missing 'messages'", req.close_conn);
    };
    for item in msg_arr {
        let role = match parse_anthropic_role(item) {
            Ok(r) => r,
            Err(e) => return write_json_error(w, "400 Bad Request", &e, req.close_conn),
        };
        match item.get("content") {
            Some(JVal::Str(s)) => {
                messages.push(ChatMessage {
                    role,
                    content: s.clone(),
                    reasoning_content: None,
                    tool_calls: vec![],
                });
                tool_call_ids.push(None);
            }
            Some(JVal::Arr(blocks)) => {
                let mut text = String::new();
                let mut thinking = String::new();
                let mut tool_calls = Vec::new();
                let mut tool_results: Vec<(String, Option<String>)> = Vec::new();
                for b in blocks {
                    let btype = b.get("type").and_then(|v| v.as_str().ok()).unwrap_or("text");
                    match btype {
                        "text" => {
                            if let Some(t) = b.get("text").and_then(|v| v.as_str().ok()) {
                                text.push_str(t);
                            }
                        }
                        "thinking" => {
                            if let Some(t) = b.get("thinking").and_then(|v| v.as_str().ok()) {
                                thinking.push_str(t);
                            }
                        }
                        "tool_use" => {
                            let id = b
                                .get("id")
                                .and_then(|v| v.as_str().ok())
                                .unwrap_or("toolu_1")
                                .to_string();
                            let name = b
                                .get("name")
                                .and_then(|v| v.as_str().ok())
                                .unwrap_or("")
                                .to_string();
                            let args = b
                                .get("input")
                                .map(jval_to_json)
                                .unwrap_or_else(|| "{}".to_string());
                            tool_calls.push(ToolCall {
                                id,
                                name,
                                arguments_json: args,
                            });
                        }
                        "tool_result" => {
                            let res = b
                                .get("content")
                                .map(extract_text_content)
                                .unwrap_or_default();
                            let tu_id = b
                                .get("tool_use_id")
                                .and_then(|v| v.as_str().ok())
                                .map(ToString::to_string);
                            tool_results.push((res, tu_id));
                        }
                        _ => {}
                    }
                }
                if !tool_results.is_empty() {
                    for (tr, tu_id) in tool_results {
                        messages.push(ChatMessage {
                            role: "tool".to_string(),
                            content: tr,
                            reasoning_content: None,
                            tool_calls: vec![],
                        });
                        tool_call_ids.push(tu_id);
                    }
                    if !text.is_empty() {
                        messages.push(ChatMessage {
                            role,
                            content: text,
                            reasoning_content: None,
                            tool_calls: vec![],
                        });
                        tool_call_ids.push(None);
                    }
                } else {
                    messages.push(ChatMessage {
                        role,
                        content: text,
                        reasoning_content: if thinking.is_empty() {
                            None
                        } else {
                            Some(thinking)
                        },
                        tool_calls,
                    });
                    tool_call_ids.push(None);
                }
            }
            _ => {}
        }
    }
    reorder_tool_messages(&mut messages, &tool_call_ids);

    let mut tools = Vec::new();
    if let Some(JVal::Arr(arr)) = root.get("tools") {
        for t in arr {
            if let Some(name) = t.get("name").and_then(|v| v.as_str().ok()) {
                tools.push(ToolSpec {
                    name: name.to_string(),
                    description: t
                        .get("description")
                        .and_then(|v| v.as_str().ok())
                        .unwrap_or("")
                        .to_string(),
                    parameters_json: t
                        .get("input_schema")
                        .map(jval_to_json)
                        .unwrap_or_else(|| "{}".to_string()),
                });
            }
        }
    }

    let tools = engine.stabilize_tools(tools);

    let effort = match root
        .get("thinking")
        .and_then(|t| t.get("type"))
        .and_then(|v| v.as_str().ok())
    {
        Some("disabled") => ReasoningEffort::NoThink,
        _ => ReasoningEffort::High,
    };
    let stream = matches!(root.get("stream"), Some(JVal::Bool(true)));
    let priority = parse_priority(&root, req);
    let sampling = parse_sampling(&root, &engine.tokenizer.stop_tokens);

    let prompt_tokens = engine.encode_chat_prompt_cached(&messages, &tools, effort, true);
    let input_tokens = prompt_tokens.len();
    if engine.cfg.max_context > 0 && input_tokens >= engine.cfg.max_context {
        return write_json_error(
            w,
            "400 Bad Request",
            &format!(
                "prompt length {input_tokens} exceeds max_context {}",
                engine.cfg.max_context
            ),
            req.close_conn,
        );
    }
    let model = root
        .get("model")
        .and_then(|v| v.as_str().ok())
        .unwrap_or(&engine.cfg.model_id)
        .to_string();

    let (req_id, rx) = match engine.try_submit(priority, prompt_tokens, sampling) {
        Ok(pair) => pair,
        Err(SubmitError::QueueFull) => {
            return write_json_error(
                w,
                "503 Service Unavailable",
                "engine queue saturated: max queued requests reached",
                req.close_conn,
            );
        }
        Err(SubmitError::Shutdown) => {
            return write_json_error(w, "503 Service Unavailable", "engine shutting down", true);
        }
    };
    let msg_id = format!("msg_{req_id}");
    let started_in_think = effort != ReasoningEffort::NoThink;

    if !stream {
        let mut tok_ids = Vec::new();
        let mut cached = 0usize;
        let mut out_tokens = 0usize;
        let mut finish_reason = None;
        let mut completed = false;
        while let Ok(ev) = rx.recv() {
            cached = ev.cached_tokens;
            out_tokens = ev.completion_tokens;
            if let Some(tid) = ev.token_id() {
                if !engine.tokenizer.stop_tokens.contains(&tid) {
                    tok_ids.push(tid);
                }
            }
            if ev.is_finished() {
                finish_reason = ev.finish_reason();
                completed = true;
                break;
            }
        }
        if !completed && engine.is_shutting_down() {
            return write_json_error(w, "503 Service Unavailable", "engine shutting down", true);
        }
        let parsed = engine
            .tokenizer
            .parse_completion_tokens_with_tools(&tok_ids, started_in_think, &tools);
        let mut blocks = Vec::new();
        if !parsed.reasoning_content.is_empty() {
            blocks.push(format!(
                "{{\"type\":\"thinking\",\"thinking\":{}}}",
                json_escape(&parsed.reasoning_content)
            ));
        }
        if !parsed.content.is_empty() || parsed.tool_calls.is_empty() {
            blocks.push(format!(
                "{{\"type\":\"text\",\"text\":{}}}",
                json_escape(&parsed.content)
            ));
        }
        for tc in &parsed.tool_calls {
            blocks.push(format!(
                "{{\"type\":\"tool_use\",\"id\":{},\"name\":{},\"input\":{}}}",
                json_escape(&tc.id),
                json_escape(&tc.name),
                if tc.arguments_json.is_empty() {
                    "{}"
                } else {
                    &tc.arguments_json
                }
            ));
        }
        let stop_reason = if !parsed.tool_calls.is_empty() {
            "tool_use"
        } else if finish_reason == Some(FinishReason::Length) {
            "max_tokens"
        } else {
            "end_turn"
        };
        let body = format!(
            "{{\"id\":{},\"type\":\"message\",\"role\":\"assistant\",\"model\":{},\"content\":[{}],\"stop_reason\":{},\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{input_tokens},\"cache_read_input_tokens\":{cached},\"output_tokens\":{out_tokens}}}}}",
            json_escape(&msg_id),
            json_escape(&model),
            blocks.join(","),
            json_escape(stop_reason),
        );
        return write_response(w, "200 OK", "application/json", body.as_bytes(), req.close_conn);
    }

    let Some(mut enc) = AnthropicSseEncoder::new(
        &engine.tokenizer,
        &model,
        &msg_id,
        input_tokens,
        started_in_think,
        &tools,
    )
    .start(w) else {
        return false;
    };

    let mut completed = false;
    loop {
        let ev = match rx.recv_timeout(SSE_KEEPALIVE_INTERVAL) {
            Ok(ev) => ev,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if !send_sse_event(w, "ping", r#"{"type":"ping"}"#) {
                    return false;
                }
                continue;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };
        if !enc.push_delta(w, &ev) {
            return false;
        }
        if ev.is_finished() {
            completed = true;
            break;
        }
    }
    if !completed && engine.is_shutting_down() {
        return false;
    }
    let _ = enc.finish(w);
    false
}
