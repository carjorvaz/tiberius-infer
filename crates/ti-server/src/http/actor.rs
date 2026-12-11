use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use ti_sched::{
    AtomicPromptProgressTable, EngineMetrics, ModelRunner, Priority, PromptProgress,
    RequestSubmission, SamplingParams, Scheduler, SchedulerConfig, SharedPromptProgress, StepDelta,
    DEFAULT_STEP_CHANNEL_CAP, DEFAULT_THINK_WRAP_FRAC,
};

use crate::telemetry::{
    append_prometheus_roofline, AtomicPhaseTelemetry, EngineKind, PhaseMetricsSnapshot,
    PhaseTelemetryData,
};
use crate::tokenizer::{
    ChatMessage, Hy4Tokenizer, PromptEncoder, ReasoningEffort, ToolOrderStabilizer, ToolSpec,
};

use super::{build_think_guard, MAX_ENGINE_QUEUE};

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
    pub(super) shutdown_flag: Arc<AtomicBool>,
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
