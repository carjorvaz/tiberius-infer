use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use ti_format::lora::validate_lora_scale;
use ti_format::ortho_proj::{
    composite_adapter_cache_key_v3, validate_engram_alpha, validate_proj_strength, OrthoProjMode,
};
use ti_format::router_steer::{validate_steer_strength, RouterSteerSpace};
use ti_moe::cassette::{mix_cassette_cache_key, validate_cassette_beta};
use ti_sched::{
    AtomicPromptProgressTable, EngineMetrics, FinishReason, ModelRunner, Priority, PromptProgress,
    RequestAdapter, RequestOptions, RequestSubmission, SamplingParams, Scheduler, SchedulerConfig,
    SharedPromptProgress, StepDelta, StepEvent, CONTRASTIVE_BETA_MAX, DEFAULT_STEP_CHANNEL_CAP,
    DEFAULT_THINK_WRAP_FRAC,
};

use crate::telemetry::{
    append_prometheus_component_detail, append_prometheus_control, append_prometheus_roofline,
    AtomicPhaseTelemetry, ControlChannelStats, EngineKind, PhaseMetricsSnapshot,
    PhaseTelemetryData,
};
use crate::tokenizer::{
    ChatMessage, Hy4Tokenizer, PromptEncoder, ReasoningEffort, ToolOrderStabilizer, ToolSpec,
};

use super::parser::CassetteRequestSpec;
use super::{build_think_guard, build_think_guard_rules, MAX_CONTROL_QUEUE, MAX_ENGINE_QUEUE};

pub const MAX_CONSECUTIVE_STEP_ERRORS: u32 = 3;
const MAX_FAILED_REQUEST_ERRORS: usize = 64;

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

pub fn is_unrecoverable_step_error(err: &str) -> bool {
    if is_fatal_cuda_error(err) {
        return true;
    }
    let lower = err.to_ascii_lowercase();
    const UNRECOVERABLE_PATTERNS: &[&str] = &[
        "unsupported dtype",
        "unsupported quant",
        "unsupported engram",
        "missing tensor",
        "invalid gguf",
        "shape mismatch",
        "dim mismatch",
        "exceeds max_context",
        "exceeds max_ctx",
        "exceeds kv",
        "invalid slot",
        "invalid token",
        "out of range",
        "dspark wo_a",
        "dspark load",
        "failed loading dspark",
    ];
    UNRECOVERABLE_PATTERNS.iter().any(|pat| lower.contains(pat))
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

#[derive(Clone, Debug, PartialEq)]
pub struct ServerLoraConfig {
    pub alias: String,
    pub adapter_hash: u64,
    pub default_scale: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ServerOrthoProjConfig {
    pub alias: String,
    pub combo_alias: Option<String>,
    pub proj_hash: u64,
    pub default_strength: f32,
    pub mode: OrthoProjMode,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ServerEngramConfig {
    pub alias: String,
    pub engram_hash: u64,
    pub default_alpha: f32,
    pub tau: f32,
    pub shuffled: bool,
    pub default_on: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ServerRouterSteerConfig {
    pub alias: String,
    pub steer_hash: u64,
    pub default_strength: f32,
    pub space: RouterSteerSpace,
    pub default_on: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ServerCassetteConfig {
    pub names: Vec<String>,
    pub cassette_hash: u64,
    pub default_beta: f32,
    pub default_on: bool,
}

pub fn resolve_cassette_request(
    cfg: Option<&ServerCassetteConfig>,
    spec: Option<&CassetteRequestSpec>,
    base_adapter: RequestAdapter,
) -> Result<RequestAdapter, String> {
    let active_cfg = cfg.filter(|c| c.cassette_hash != 0);
    let Some(req) = spec else {
        if let Some(c) = active_cfg {
            if c.default_on && c.default_beta != 0.0 {
                let beta = validate_cassette_beta(c.default_beta).map_err(|e| e.to_string())?;
                if beta != 0.0 {
                    let key = mix_cassette_cache_key(base_adapter.adapter_key, c.cassette_hash, beta);
                    return Ok(base_adapter.with_cassette_beta(beta, key));
                }
            }
        }
        return Ok(base_adapter);
    };
    if matches!(req.name.as_deref(), Some("" | "off" | "none")) {
        if let Some(b) = req.beta {
            if b != 0.0 {
                return Err("cassette is 'off' but non-zero cassette_beta was requested".to_string());
            }
        }
        return Ok(base_adapter);
    }
    if req.name.is_none() && req.beta == Some(0.0) {
        return Ok(base_adapter);
    }
    let Some(c) = active_cfg else {
        return Err("cassette requested but no --cassette is loaded on this server".to_string());
    };
    if let Some(name) = req.name.as_deref() {
        if !c.names.iter().any(|n| n == name) {
            return Err(format!(
                "unknown cassette '{name}' (loaded: [{}])",
                c.names.join(", ")
            ));
        }
    }
    let raw_beta = req.beta.unwrap_or(c.default_beta);
    let beta = validate_cassette_beta(raw_beta).map_err(|e| e.to_string())?;
    if beta == 0.0 {
        return Ok(base_adapter);
    }
    let key = mix_cassette_cache_key(base_adapter.adapter_key, c.cassette_hash, beta);
    Ok(base_adapter.with_cassette_beta(beta, key))
}

fn effective_combo_alias(base_model_id: &str, pc: &ServerOrthoProjConfig) -> String {
    match pc.combo_alias.as_deref() {
        Some(s) if !s.is_empty() => s.to_string(),
        _ => format!("{base_model_id}-uncensored-decensored"),
    }
}

fn build_served_adapter_aliases(
    base_model_id: &str,
    lora_cfg: Option<&ServerLoraConfig>,
    proj_cfg: Option<&ServerOrthoProjConfig>,
    engram_cfg: Option<&ServerEngramConfig>,
    steer_cfg: Option<&ServerRouterSteerConfig>,
) -> Vec<(String, bool, bool, bool, bool)> {
    let active_lora = lora_cfg.filter(|c| c.adapter_hash != 0);
    let active_proj = proj_cfg.filter(|c| c.proj_hash != 0);
    let active_engram = engram_cfg.filter(|c| c.engram_hash != 0);
    let active_steer = steer_cfg.filter(|c| c.steer_hash != 0);
    let mut entries: Vec<(String, bool, bool, bool, bool)> = Vec::with_capacity(16);
    let push_unique = |entries: &mut Vec<(String, bool, bool, bool, bool)>,
                       name: String,
                       use_l: bool,
                       use_p: bool,
                       use_e: bool,
                       use_s: bool| {
        if !name.is_empty() && !entries.iter().any(|(n, ..)| n == &name) {
            entries.push((name, use_l, use_p, use_e, use_s));
        }
    };
    push_unique(&mut entries, base_model_id.to_string(), false, false, false, false);
    if let Some(lc) = active_lora {
        push_unique(&mut entries, lc.alias.clone(), true, false, false, false);
    }
    if let Some(pc) = active_proj {
        push_unique(&mut entries, pc.alias.clone(), false, true, false, false);
        if active_lora.is_some() {
            let combo = effective_combo_alias(base_model_id, pc);
            push_unique(&mut entries, combo, true, true, false, false);
        }
    }
    if let Some(ec) = active_engram {
        push_unique(&mut entries, ec.alias.clone(), false, false, true, false);
        if active_lora.is_some() {
            push_unique(
                &mut entries,
                format!("{base_model_id}-uncensored-engram"),
                true,
                false,
                true,
                false,
            );
        }
        if active_proj.is_some() {
            push_unique(
                &mut entries,
                format!("{base_model_id}-decensored-engram"),
                false,
                true,
                true,
                false,
            );
        }
        if active_lora.is_some() && active_proj.is_some() {
            push_unique(
                &mut entries,
                format!("{base_model_id}-uncensored-decensored-engram"),
                true,
                true,
                true,
                false,
            );
        }
    }
    if let Some(sc) = active_steer {
        push_unique(&mut entries, sc.alias.clone(), false, false, false, true);
        if active_lora.is_some() {
            push_unique(
                &mut entries,
                format!("{base_model_id}-uncensored-steered"),
                true,
                false,
                false,
                true,
            );
        }
        if active_proj.is_some() {
            push_unique(
                &mut entries,
                format!("{base_model_id}-decensored-steered"),
                false,
                true,
                false,
                true,
            );
        }
        if active_engram.is_some() {
            push_unique(
                &mut entries,
                format!("{base_model_id}-engram-steered"),
                false,
                false,
                true,
                true,
            );
        }
        if active_lora.is_some() && active_proj.is_some() {
            push_unique(
                &mut entries,
                format!("{base_model_id}-uncensored-decensored-steered"),
                true,
                true,
                false,
                true,
            );
        }
        if active_lora.is_some() && active_engram.is_some() {
            push_unique(
                &mut entries,
                format!("{base_model_id}-uncensored-engram-steered"),
                true,
                false,
                true,
                true,
            );
        }
        if active_proj.is_some() && active_engram.is_some() {
            push_unique(
                &mut entries,
                format!("{base_model_id}-decensored-engram-steered"),
                false,
                true,
                true,
                true,
            );
        }
        if active_lora.is_some() && active_proj.is_some() && active_engram.is_some() {
            push_unique(
                &mut entries,
                format!("{base_model_id}-uncensored-decensored-engram-steered"),
                true,
                true,
                true,
                true,
            );
        }
    }
    entries
}

#[allow(clippy::too_many_arguments)]
pub fn resolve_adapter_request_v3(
    base_model_id: &str,
    lora_cfg: Option<&ServerLoraConfig>,
    proj_cfg: Option<&ServerOrthoProjConfig>,
    engram_cfg: Option<&ServerEngramConfig>,
    steer_cfg: Option<&ServerRouterSteerConfig>,
    req_model: Option<&str>,
    explicit_lora_scale: Option<f32>,
    explicit_decensor_strength: Option<f32>,
    explicit_engram_alpha: Option<f32>,
    explicit_steer_strength: Option<f32>,
) -> Result<(String, RequestAdapter), String> {
    let echoed_model = req_model
        .filter(|s| !s.is_empty())
        .unwrap_or(base_model_id)
        .to_string();
    let active_lora = lora_cfg.filter(|c| c.adapter_hash != 0);
    let active_proj = proj_cfg.filter(|c| c.proj_hash != 0);
    let active_engram = engram_cfg.filter(|c| c.engram_hash != 0);
    let active_steer = steer_cfg.filter(|c| c.steer_hash != 0);
    let aliases = build_served_adapter_aliases(
        base_model_id,
        active_lora,
        active_proj,
        active_engram,
        active_steer,
    );
    let (alias_lora, alias_proj, alias_engram, alias_steer) = req_model
        .and_then(|m| aliases.iter().find(|(n, ..)| n == m))
        .map(|&(_, l, p, e, s)| (l, p, e, s))
        .unwrap_or((false, false, false, false));

    let lora_scale = match explicit_lora_scale {
        Some(raw) => {
            let s = validate_lora_scale(raw)?;
            if s > 0.0 && active_lora.is_none() {
                return Err(
                    "lora_scale > 0 requested but no LoRA adapter is loaded on this server"
                        .to_string(),
                );
            }
            s
        }
        None => {
            if alias_lora {
                match active_lora {
                    Some(lc) => validate_lora_scale(lc.default_scale)?,
                    None => 0.0,
                }
            } else {
                0.0
            }
        }
    };

    let proj_scale = match explicit_decensor_strength {
        Some(raw) => {
            let s = validate_proj_strength(raw)?;
            if s > 0.0 && active_proj.is_none() {
                return Err(
                    "decensor_strength > 0 requested but no --decensor-basis is loaded on this server"
                        .to_string(),
                );
            }
            s
        }
        None => {
            if alias_proj {
                match active_proj {
                    Some(pc) => validate_proj_strength(pc.default_strength)?,
                    None => 0.0,
                }
            } else {
                0.0
            }
        }
    };

    let engram_alpha = match explicit_engram_alpha {
        Some(raw) => {
            let a = validate_engram_alpha(raw)?;
            if a > 0.0 && active_engram.is_none() {
                return Err(
                    "engram_alpha > 0 requested but no --engram-graft-dir is loaded on this server"
                        .to_string(),
                );
            }
            a
        }
        None => match active_engram {
            Some(ec) if alias_engram || ec.default_on => validate_engram_alpha(ec.default_alpha)?,
            _ => 0.0,
        },
    };

    let steer_strength = match explicit_steer_strength {
        Some(raw) => {
            let s = validate_steer_strength(raw)?;
            if s > 0.0 && active_steer.is_none() {
                return Err(
                    "router_steer_strength > 0 requested but no --router-steer is loaded on this server"
                        .to_string(),
                );
            }
            s
        }
        None => match active_steer {
            Some(sc) if alias_steer || sc.default_on => {
                validate_steer_strength(sc.default_strength)?
            }
            _ => 0.0,
        },
    };

    let lora_hash = active_lora.map(|c| c.adapter_hash).unwrap_or(0);
    let proj_hash = active_proj.map(|c| c.proj_hash).unwrap_or(0);
    let proj_mode = active_proj
        .map(|c| c.mode)
        .unwrap_or(OrthoProjMode::HalfSpace);
    let engram_hash = active_engram.map(|c| c.engram_hash).unwrap_or(0);
    let engram_tau = active_engram.map(|c| c.tau).unwrap_or(0.0);
    let engram_shuffled = active_engram.is_some_and(|c| c.shuffled);
    let steer_hash = active_steer.map(|c| c.steer_hash).unwrap_or(0);
    let steer_space = active_steer
        .map(|c| c.space)
        .unwrap_or(RouterSteerSpace::Selection);
    let adapter_key = composite_adapter_cache_key_v3(
        lora_hash,
        lora_scale,
        proj_hash,
        proj_scale,
        proj_mode,
        engram_hash,
        engram_alpha,
        engram_tau,
        engram_shuffled,
        steer_hash,
        steer_strength,
        steer_space,
    );
    let adapter = RequestAdapter::with_all(
        lora_scale,
        proj_scale,
        engram_alpha,
        steer_strength,
        adapter_key,
    );
    Ok((echoed_model, adapter))
}

pub fn resolve_adapter_request(
    base_model_id: &str,
    lora_cfg: Option<&ServerLoraConfig>,
    proj_cfg: Option<&ServerOrthoProjConfig>,
    req_model: Option<&str>,
    explicit_lora_scale: Option<f32>,
    explicit_decensor_strength: Option<f32>,
) -> Result<(String, RequestAdapter), String> {
    resolve_adapter_request_v3(
        base_model_id,
        lora_cfg,
        proj_cfg,
        None,
        None,
        req_model,
        explicit_lora_scale,
        explicit_decensor_strength,
        None,
        None,
    )
}

pub fn resolve_lora_request(
    base_model_id: &str,
    lora_cfg: Option<&ServerLoraConfig>,
    req_model: Option<&str>,
    explicit_scale: Option<f32>,
) -> Result<(String, RequestAdapter), String> {
    resolve_adapter_request(
        base_model_id,
        lora_cfg,
        None,
        req_model,
        explicit_scale,
        None,
    )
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlCommand {
    Cancel { req_id: u64 },
    Shutdown,
}

struct ControlShared {
    cancel_depth: AtomicUsize,
    capacity: usize,
    shutdown_queued: AtomicBool,
    sent_total: AtomicU64,
    drained_total: AtomicU64,
    dropped_total: AtomicU64,
    cancels_requested_total: AtomicU64,
    cancels_applied_total: AtomicU64,
    disconnect_cancels_total: AtomicU64,
    snapshot_drains_total: AtomicU64,
}

impl ControlShared {
    fn new(capacity: usize) -> Self {
        Self {
            cancel_depth: AtomicUsize::new(0),
            capacity,
            shutdown_queued: AtomicBool::new(false),
            sent_total: AtomicU64::new(0),
            drained_total: AtomicU64::new(0),
            dropped_total: AtomicU64::new(0),
            cancels_requested_total: AtomicU64::new(0),
            cancels_applied_total: AtomicU64::new(0),
            disconnect_cancels_total: AtomicU64::new(0),
            snapshot_drains_total: AtomicU64::new(0),
        }
    }

    #[inline]
    fn queued_depth(&self) -> usize {
        self.cancel_depth
            .load(Ordering::Acquire)
            .saturating_add(usize::from(self.shutdown_queued.load(Ordering::Acquire)))
    }

    fn stats(&self) -> ControlChannelStats {
        ControlChannelStats {
            queue_depth: self.queued_depth(),
            queue_capacity: self.capacity,
            commands_sent_total: self.sent_total.load(Ordering::Relaxed),
            commands_drained_total: self.drained_total.load(Ordering::Relaxed),
            commands_dropped_total: self.dropped_total.load(Ordering::Relaxed),
            cancels_requested_total: self.cancels_requested_total.load(Ordering::Relaxed),
            cancels_applied_total: self.cancels_applied_total.load(Ordering::Relaxed),
            disconnect_cancels_total: self.disconnect_cancels_total.load(Ordering::Relaxed),
            snapshot_drains_total: self.snapshot_drains_total.load(Ordering::Relaxed),
        }
    }
}

#[derive(Clone)]
pub struct ControlSender {
    tx: mpsc::SyncSender<ControlCommand>,
    shared: Arc<ControlShared>,
}

pub struct ControlReceiver {
    rx: mpsc::Receiver<ControlCommand>,
    shared: Arc<ControlShared>,
}

pub fn control_channel(capacity: usize) -> Result<(ControlSender, ControlReceiver), String> {
    if capacity == 0 {
        return Err("max_control_queue must be >= 1".to_string());
    }
    let (tx, rx) = mpsc::sync_channel::<ControlCommand>(capacity.saturating_add(1));
    let shared = Arc::new(ControlShared::new(capacity));
    Ok((
        ControlSender {
            tx,
            shared: Arc::clone(&shared),
        },
        ControlReceiver { rx, shared },
    ))
}

impl ControlSender {
    pub fn try_send(&self, cmd: ControlCommand) -> bool {
        match cmd {
            ControlCommand::Cancel { .. } => {
                self.shared
                    .cancels_requested_total
                    .fetch_add(1, Ordering::Relaxed);
                let mut cur = self.shared.cancel_depth.load(Ordering::Acquire);
                loop {
                    if cur >= self.shared.capacity {
                        self.shared.dropped_total.fetch_add(1, Ordering::Relaxed);
                        return false;
                    }
                    match self.shared.cancel_depth.compare_exchange_weak(
                        cur,
                        cur + 1,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => break,
                        Err(actual) => cur = actual,
                    }
                }
                match self.tx.try_send(cmd) {
                    Ok(()) => {
                        self.shared.sent_total.fetch_add(1, Ordering::Relaxed);
                        true
                    }
                    Err(_) => {
                        let prev = self.shared.cancel_depth.fetch_sub(1, Ordering::AcqRel);
                        assert!(prev > 0);
                        self.shared.dropped_total.fetch_add(1, Ordering::Relaxed);
                        false
                    }
                }
            }
            ControlCommand::Shutdown => {
                if self.shared.shutdown_queued.swap(true, Ordering::AcqRel) {
                    return true;
                }
                match self.tx.try_send(ControlCommand::Shutdown) {
                    Ok(()) => {
                        self.shared.sent_total.fetch_add(1, Ordering::Relaxed);
                        true
                    }
                    Err(_) => {
                        self.shared.shutdown_queued.store(false, Ordering::Release);
                        self.shared.dropped_total.fetch_add(1, Ordering::Relaxed);
                        false
                    }
                }
            }
        }
    }

    pub fn queue_depth(&self) -> usize {
        self.shared.queued_depth()
    }

    pub fn queue_capacity(&self) -> usize {
        self.shared.capacity
    }

    pub fn stats(&self) -> ControlChannelStats {
        self.shared.stats()
    }

    fn record_disconnect_cancel(&self) {
        self.shared
            .disconnect_cancels_total
            .fetch_add(1, Ordering::Relaxed);
    }
}

impl ControlReceiver {
    fn account_received(&self, cmd: ControlCommand) {
        match cmd {
            ControlCommand::Cancel { .. } => {
                let prev = self.shared.cancel_depth.fetch_sub(1, Ordering::AcqRel);
                assert!(prev > 0);
            }
            ControlCommand::Shutdown => {
                self.shared.shutdown_queued.store(false, Ordering::Release);
            }
        }
        self.shared.drained_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn drain_snapshot<F: FnMut(ControlCommand)>(&mut self, mut on_cmd: F) -> usize {
        let queued = self
            .shared
            .queued_depth()
            .min(self.shared.capacity.saturating_add(1));
        if queued == 0 {
            return 0;
        }
        let mut drained = 0usize;
        for _ in 0..queued {
            match self.rx.try_recv() {
                Ok(cmd) => {
                    if drained == 0 {
                        self.shared
                            .snapshot_drains_total
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    self.account_received(cmd);
                    drained += 1;
                    on_cmd(cmd);
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    on_cmd(ControlCommand::Shutdown);
                    break;
                }
            }
        }
        drained
    }

    pub fn poll_disconnected<F: FnMut(ControlCommand)>(&mut self, mut on_cmd: F) -> bool {
        match self.rx.try_recv() {
            Ok(cmd) => {
                self.account_received(cmd);
                self.shared
                    .snapshot_drains_total
                    .fetch_add(1, Ordering::Relaxed);
                on_cmd(cmd);
                false
            }
            Err(mpsc::TryRecvError::Empty) => false,
            Err(mpsc::TryRecvError::Disconnected) => true,
        }
    }

    pub fn queue_depth(&self) -> usize {
        self.shared.queued_depth()
    }

    pub fn queue_capacity(&self) -> usize {
        self.shared.capacity
    }

    pub fn stats(&self) -> ControlChannelStats {
        self.shared.stats()
    }
}

pub struct CancelOnDrop<'a> {
    engine: &'a EngineHandle,
    req_id: u64,
    armed: bool,
}

impl<'a> CancelOnDrop<'a> {
    pub fn new(engine: &'a EngineHandle, req_id: u64) -> Self {
        Self {
            engine,
            req_id,
            armed: true,
        }
    }

    #[inline]
    pub fn req_id(&self) -> u64 {
        self.req_id
    }

    #[inline]
    pub fn is_armed(&self) -> bool {
        self.armed
    }

    #[inline]
    pub fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelOnDrop<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.armed = false;
            let _ = self.engine.cancel_request_on_disconnect(self.req_id);
        }
    }
}

const STEP_ERROR_LOG_INTERVAL: Duration = Duration::from_secs(1);
const STEP_ERROR_LOG_EVERY: u64 = 100;

struct StepErrorLogThrottle {
    last_msg: Option<String>,
    last_logged_at: Option<Instant>,
    suppressed: u64,
}

impl StepErrorLogThrottle {
    fn new() -> Self {
        Self {
            last_msg: None,
            last_logged_at: None,
            suppressed: 0,
        }
    }

    fn record_error(&mut self, msg: &str, now: Instant) {
        if self.last_msg.as_deref() != Some(msg) {
            self.flush_suppressed();
            eprintln!("[ti-scheduler] step error: {msg}");
            self.last_msg = Some(msg.to_string());
            self.last_logged_at = Some(now);
            self.suppressed = 0;
            return;
        }
        self.suppressed = self.suppressed.saturating_add(1);
        let due_by_time = self
            .last_logged_at
            .map_or(true, |t| now.saturating_duration_since(t) >= STEP_ERROR_LOG_INTERVAL);
        if self.suppressed >= STEP_ERROR_LOG_EVERY || due_by_time {
            eprintln!(
                "[ti-scheduler] step error (repeated {}x): {msg}",
                self.suppressed
            );
            self.last_logged_at = Some(now);
            self.suppressed = 0;
        }
    }

    fn record_recovered(&mut self) {
        if self.last_msg.is_some() {
            self.flush_suppressed();
            self.last_msg = None;
            self.last_logged_at = None;
        }
    }

    fn flush_suppressed(&mut self) {
        if self.suppressed > 0 {
            if let Some(ref prev) = self.last_msg {
                eprintln!(
                    "[ti-scheduler] step error (suppressed {} repeated occurrences): {prev}",
                    self.suppressed
                );
            }
            self.suppressed = 0;
        }
    }
}

struct TrackedActiveSet {
    order: VecDeque<u64>,
    set: BTreeSet<u64>,
    cap: usize,
}

impl TrackedActiveSet {
    fn new(cap: usize) -> Self {
        let cap = cap.max(1);
        Self {
            order: VecDeque::with_capacity(cap.min(1024)),
            set: BTreeSet::new(),
            cap,
        }
    }

    fn insert(&mut self, req_id: u64) {
        if !self.set.insert(req_id) {
            return;
        }
        if self.order.len() >= self.cap {
            if let Some(evicted) = self.order.pop_front() {
                self.set.remove(&evicted);
            }
        }
        self.order.push_back(req_id);
    }

    fn remove(&mut self, req_id: u64) {
        if self.set.is_empty() || !self.set.remove(&req_id) {
            return;
        }
        if let Some(pos) = self.order.iter().position(|&id| id == req_id) {
            self.order.remove(pos);
        }
    }

    fn clear(&mut self) {
        self.order.clear();
        self.set.clear();
    }

    fn drain_all(&mut self) -> Vec<u64> {
        self.set.clear();
        self.order.drain(..).collect()
    }
}

struct FailedRequestErrors {
    order: VecDeque<u64>,
    map: BTreeMap<u64, String>,
    cap: usize,
}

impl FailedRequestErrors {
    fn new(cap: usize) -> Self {
        let cap = cap.max(1);
        Self {
            order: VecDeque::with_capacity(cap.min(256)),
            map: BTreeMap::new(),
            cap,
        }
    }

    fn record(&mut self, req_id: u64, msg: &str) {
        if self.map.contains_key(&req_id) {
            self.map.insert(req_id, msg.to_string());
            return;
        }
        if self.order.len() >= self.cap {
            if let Some(evicted) = self.order.pop_front() {
                self.map.remove(&evicted);
            }
        }
        self.order.push_back(req_id);
        self.map.insert(req_id, msg.to_string());
    }

    fn take(&mut self, req_id: u64) -> Option<String> {
        let val = self.map.remove(&req_id)?;
        if let Some(pos) = self.order.iter().position(|&id| id == req_id) {
            self.order.remove(pos);
        }
        Some(val)
    }
}

struct EarlyCancelSet {
    order: VecDeque<u64>,
    set: BTreeSet<u64>,
    cap: usize,
}

impl EarlyCancelSet {
    fn new(cap: usize) -> Self {
        let cap = cap.max(1);
        Self {
            order: VecDeque::with_capacity(cap.min(1024)),
            set: BTreeSet::new(),
            cap,
        }
    }

    fn insert(&mut self, req_id: u64) {
        if !self.set.insert(req_id) {
            return;
        }
        if self.order.len() >= self.cap {
            if let Some(evicted) = self.order.pop_front() {
                self.set.remove(&evicted);
            }
        }
        self.order.push_back(req_id);
    }

    fn take(&mut self, req_id: u64) -> bool {
        if self.set.is_empty() || !self.set.remove(&req_id) {
            return false;
        }
        if let Some(pos) = self.order.iter().position(|&id| id == req_id) {
            self.order.remove(pos);
        }
        true
    }
}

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

struct SubmitCommand {
    req: RequestSubmission,
    opts: RequestOptions,
    permit: QueuePermit,
}

fn cancel_in_scheduler<R: ModelRunner>(sched: &mut Scheduler<R>, req_id: u64) -> bool {
    sched.cancel_request(req_id)
}

fn fail_all_tracked_requests<R: ModelRunner>(
    sched: &mut Scheduler<R>,
    pending_permits: &mut BTreeMap<u64, QueuePermit>,
    active_req_ids: &mut TrackedActiveSet,
    failed_errors: &Mutex<FailedRequestErrors>,
    err_msg: &str,
) {
    let pending_ids: Vec<u64> = pending_permits.keys().copied().collect();
    let active_ids = active_req_ids.drain_all();
    {
        let mut errs = lock_unpoisoned(failed_errors);
        for &req_id in &pending_ids {
            errs.record(req_id, err_msg);
        }
        for &req_id in &active_ids {
            errs.record(req_id, err_msg);
        }
    }
    for req_id in pending_ids {
        let _ = sched.cancel_request(req_id);
    }
    for req_id in active_ids {
        let _ = sched.cancel_request(req_id);
    }
    pending_permits.clear();
}

fn cancel_all_tracked_requests<R: ModelRunner>(
    sched: &mut Scheduler<R>,
    pending_permits: &mut BTreeMap<u64, QueuePermit>,
    active_req_ids: &mut TrackedActiveSet,
) {
    let pending_ids: Vec<u64> = pending_permits.keys().copied().collect();
    for req_id in pending_ids {
        let _ = sched.cancel_request(req_id);
    }
    for req_id in active_req_ids.drain_all() {
        let _ = sched.cancel_request(req_id);
    }
    pending_permits.clear();
}

fn apply_control_command<R: ModelRunner>(
    cmd: ControlCommand,
    sched: &mut Scheduler<R>,
    pending_permits: &mut BTreeMap<u64, QueuePermit>,
    active_req_ids: &mut TrackedActiveSet,
    early_cancels: &mut EarlyCancelSet,
    ctrl_shared: &ControlShared,
    shutdown_requested: &mut bool,
) {
    match cmd {
        ControlCommand::Cancel { req_id } => {
            let cancelled = cancel_in_scheduler(sched, req_id);
            pending_permits.remove(&req_id);
            active_req_ids.remove(req_id);
            if cancelled {
                ctrl_shared
                    .cancels_applied_total
                    .fetch_add(1, Ordering::Relaxed);
            } else {
                early_cancels.insert(req_id);
            }
        }
        ControlCommand::Shutdown => {
            *shutdown_requested = true;
        }
    }
}

pub struct EngineHandle {
    submit_tx: mpsc::SyncSender<SubmitCommand>,
    ctrl_tx: ControlSender,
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
    pub lora_cfg: Option<ServerLoraConfig>,
    pub proj_cfg: Option<ServerOrthoProjConfig>,
    pub engram_cfg: Option<ServerEngramConfig>,
    pub steer_cfg: Option<ServerRouterSteerConfig>,
    cassette_cfg: OnceLock<ServerCassetteConfig>,
    default_contrastive_beta: AtomicU32,
    failed_errors: Arc<Mutex<FailedRequestErrors>>,
    pub(super) shutdown_flag: Arc<AtomicBool>,
    worker_thread: thread::Thread,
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
        sched_cfg: SchedulerConfig,
        tokenizer: Arc<Hy4Tokenizer>,
        srv_cfg: ServerConfig,
        max_queue: usize,
        think_wrap_frac: f32,
    ) -> Result<Arc<Self>, String> {
        Self::try_spawn_with_caps(
            runner,
            sched_cfg,
            tokenizer,
            srv_cfg,
            max_queue,
            MAX_CONTROL_QUEUE,
            think_wrap_frac,
        )
    }

    pub fn try_spawn_with_lora<R: ModelRunner + PhaseMetricsSnapshot + Send + 'static>(
        runner: R,
        sched_cfg: SchedulerConfig,
        tokenizer: Hy4Tokenizer,
        srv_cfg: ServerConfig,
        think_wrap_frac: f32,
        lora_cfg: Option<ServerLoraConfig>,
    ) -> Result<Arc<Self>, String> {
        Self::try_spawn_with_adapters(
            runner,
            sched_cfg,
            tokenizer,
            srv_cfg,
            think_wrap_frac,
            lora_cfg,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_spawn_with_all_adapters<R: ModelRunner + PhaseMetricsSnapshot + Send + 'static>(
        runner: R,
        sched_cfg: SchedulerConfig,
        tokenizer: Hy4Tokenizer,
        srv_cfg: ServerConfig,
        think_wrap_frac: f32,
        lora_cfg: Option<ServerLoraConfig>,
        proj_cfg: Option<ServerOrthoProjConfig>,
        engram_cfg: Option<ServerEngramConfig>,
        steer_cfg: Option<ServerRouterSteerConfig>,
    ) -> Result<Arc<Self>, String> {
        Self::try_spawn_with_caps_and_all_adapters(
            runner,
            sched_cfg,
            Arc::new(tokenizer),
            srv_cfg,
            MAX_ENGINE_QUEUE,
            MAX_CONTROL_QUEUE,
            think_wrap_frac,
            lora_cfg,
            proj_cfg,
            engram_cfg,
            steer_cfg,
        )
    }

    pub fn try_spawn_with_adapters<R: ModelRunner + PhaseMetricsSnapshot + Send + 'static>(
        runner: R,
        sched_cfg: SchedulerConfig,
        tokenizer: Hy4Tokenizer,
        srv_cfg: ServerConfig,
        think_wrap_frac: f32,
        lora_cfg: Option<ServerLoraConfig>,
        proj_cfg: Option<ServerOrthoProjConfig>,
    ) -> Result<Arc<Self>, String> {
        Self::try_spawn_with_all_adapters(
            runner,
            sched_cfg,
            tokenizer,
            srv_cfg,
            think_wrap_frac,
            lora_cfg,
            proj_cfg,
            None,
            None,
        )
    }

    pub fn try_spawn_with_caps<R: ModelRunner + PhaseMetricsSnapshot + Send + 'static>(
        runner: R,
        sched_cfg: SchedulerConfig,
        tokenizer: Arc<Hy4Tokenizer>,
        srv_cfg: ServerConfig,
        max_queue: usize,
        max_control_queue: usize,
        think_wrap_frac: f32,
    ) -> Result<Arc<Self>, String> {
        Self::try_spawn_with_caps_and_adapters(
            runner,
            sched_cfg,
            tokenizer,
            srv_cfg,
            max_queue,
            max_control_queue,
            think_wrap_frac,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_spawn_with_caps_and_lora<R: ModelRunner + PhaseMetricsSnapshot + Send + 'static>(
        runner: R,
        sched_cfg: SchedulerConfig,
        tokenizer: Arc<Hy4Tokenizer>,
        srv_cfg: ServerConfig,
        max_queue: usize,
        max_control_queue: usize,
        think_wrap_frac: f32,
        lora_cfg: Option<ServerLoraConfig>,
    ) -> Result<Arc<Self>, String> {
        Self::try_spawn_with_caps_and_adapters(
            runner,
            sched_cfg,
            tokenizer,
            srv_cfg,
            max_queue,
            max_control_queue,
            think_wrap_frac,
            lora_cfg,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_spawn_with_caps_and_adapters<
        R: ModelRunner + PhaseMetricsSnapshot + Send + 'static,
    >(
        runner: R,
        sched_cfg: SchedulerConfig,
        tokenizer: Arc<Hy4Tokenizer>,
        srv_cfg: ServerConfig,
        max_queue: usize,
        max_control_queue: usize,
        think_wrap_frac: f32,
        lora_cfg: Option<ServerLoraConfig>,
        proj_cfg: Option<ServerOrthoProjConfig>,
    ) -> Result<Arc<Self>, String> {
        Self::try_spawn_with_caps_and_all_adapters(
            runner,
            sched_cfg,
            tokenizer,
            srv_cfg,
            max_queue,
            max_control_queue,
            think_wrap_frac,
            lora_cfg,
            proj_cfg,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_spawn_with_caps_and_all_adapters<
        R: ModelRunner + PhaseMetricsSnapshot + Send + 'static,
    >(
        runner: R,
        mut sched_cfg: SchedulerConfig,
        tokenizer: Arc<Hy4Tokenizer>,
        srv_cfg: ServerConfig,
        max_queue: usize,
        max_control_queue: usize,
        think_wrap_frac: f32,
        lora_cfg: Option<ServerLoraConfig>,
        proj_cfg: Option<ServerOrthoProjConfig>,
        engram_cfg: Option<ServerEngramConfig>,
        steer_cfg: Option<ServerRouterSteerConfig>,
    ) -> Result<Arc<Self>, String> {
        if max_queue == 0 {
            return Err("max_queue must be >= 1".to_string());
        }
        let (ctrl_tx, mut ctrl_rx) = control_channel(max_control_queue)?;
        sched_cfg.max_pending = sched_cfg
            .max_pending
            .max(max_queue.saturating_add(sched_cfg.max_slots));
        let think_guard = build_think_guard(&tokenizer, think_wrap_frac);
        let think_guard_rules = build_think_guard_rules(&tokenizer);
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
        let (submit_tx, submit_rx) = mpsc::sync_channel::<SubmitCommand>(max_queue);
        let in_flight_queued = Arc::new(AtomicUsize::new(0));
        let queue_notify = Arc::new((Mutex::new(()), Condvar::new()));
        let rejected_total = Arc::new(AtomicU64::new(0));
        let failed_errors = Arc::new(Mutex::new(FailedRequestErrors::new(
            MAX_FAILED_REQUEST_ERRORS,
        )));
        let shutdown_flag = Arc::new(AtomicBool::new(false));

        let m_w = Arc::clone(&metrics);
        let metrics_cancel_w = Arc::clone(&metrics);
        let telemetry_w = Arc::clone(&phase_telemetry);
        let progress_w = Arc::clone(&prompt_progress);
        let rejected_w = Arc::clone(&rejected_total);
        let failed_errors_w = Arc::clone(&failed_errors);
        let shutdown_w = Arc::clone(&shutdown_flag);
        let ctrl_shared_w = Arc::clone(&ctrl_tx.shared);
        let early_cancel_cap = max_queue.saturating_add(max_control_queue).max(256);
        let active_req_cap = sched_cfg
            .max_pending
            .saturating_add(sched_cfg.max_slots.saturating_mul(64))
            .max(256);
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
                let init_detail = runner.component_detail_snapshot();
                telemetry_w.publish_with_detail(
                    &runner.phase_metrics_snapshot(),
                    init_detail.as_ref(),
                );
                let mut sched = Scheduler::new(runner, sched_cfg, m_w);
                if let Some(tg) = think_guard {
                    sched.set_think_guard(tg);
                }
                if !think_guard_rules.is_empty() {
                    sched.set_think_guard_rules(think_guard_rules);
                }
                sched.set_progress_tracker(progress_w);
                let mut shutdown_requested = false;
                let mut last_step_errored = false;
                let mut consecutive_step_errors = 0u32;
                let mut mock_steps = 0u64;
                let mut mock_other_us = 0u64;
                let drain_bound = max_queue;
                let mut pending_permits: BTreeMap<u64, QueuePermit> = BTreeMap::new();
                let mut active_req_ids = TrackedActiveSet::new(active_req_cap);
                let mut early_cancels = EarlyCancelSet::new(early_cancel_cap);
                let mut step_err_log = StepErrorLogThrottle::new();

                loop {
                    let _ = ctrl_rx.drain_snapshot(|cmd| {
                        apply_control_command(
                            cmd,
                            &mut sched,
                            &mut pending_permits,
                            &mut active_req_ids,
                            &mut early_cancels,
                            &ctrl_shared_w,
                            &mut shutdown_requested,
                        );
                    });

                    let want_shutdown = shutdown_requested || shutdown_w.load(Ordering::Acquire);
                    if want_shutdown {
                        for _ in 0..drain_bound {
                            match submit_rx.try_recv() {
                                Ok(SubmitCommand { req, opts: _, permit }) => {
                                    if early_cancels.take(req.req_id) {
                                        let prompt_tokens = req.prompt_tokens.len();
                                        let _ = req.tx.try_send(StepDelta {
                                            req_id: req.req_id,
                                            event: StepEvent::Finished {
                                                token_id: None,
                                                reason: FinishReason::Cancelled,
                                            },
                                            prompt_tokens,
                                            cached_tokens: 0,
                                            completion_tokens: 0,
                                        });
                                        ctrl_shared_w
                                            .cancels_applied_total
                                            .fetch_add(1, Ordering::Relaxed);
                                        metrics_cancel_w
                                            .requests_cancelled_total
                                            .fetch_add(1, Ordering::Relaxed);
                                    }
                                    drop(req);
                                    drop(permit);
                                }
                                Err(mpsc::TryRecvError::Empty)
                                | Err(mpsc::TryRecvError::Disconnected) => break,
                            }
                        }
                    } else {
                        for _ in 0..drain_bound {
                            match submit_rx.try_recv() {
                                Ok(SubmitCommand { req, opts, permit }) => {
                                    if early_cancels.take(req.req_id) {
                                        let prompt_tokens = req.prompt_tokens.len();
                                        let _ = req.tx.try_send(StepDelta {
                                            req_id: req.req_id,
                                            event: StepEvent::Finished {
                                                token_id: None,
                                                reason: FinishReason::Cancelled,
                                            },
                                            prompt_tokens,
                                            cached_tokens: 0,
                                            completion_tokens: 0,
                                        });
                                        ctrl_shared_w
                                            .cancels_applied_total
                                            .fetch_add(1, Ordering::Relaxed);
                                        metrics_cancel_w
                                            .requests_cancelled_total
                                            .fetch_add(1, Ordering::Relaxed);
                                        drop(req);
                                        drop(permit);
                                        continue;
                                    }
                                    let req_id = req.req_id;
                                    if let Err(e) = sched.submit_with_options(req, opts) {
                                        eprintln!("[ti-scheduler] submit rejected: {e}");
                                        rejected_w.fetch_add(1, Ordering::Relaxed);
                                        drop(permit);
                                    } else {
                                        pending_permits.insert(req_id, permit);
                                        active_req_ids.insert(req_id);
                                    }
                                }
                                Err(mpsc::TryRecvError::Empty) => break,
                                Err(mpsc::TryRecvError::Disconnected) => {
                                    shutdown_requested = true;
                                    break;
                                }
                            }
                        }
                    }

                    let _ = ctrl_rx.drain_snapshot(|cmd| {
                        apply_control_command(
                            cmd,
                            &mut sched,
                            &mut pending_permits,
                            &mut active_req_ids,
                            &mut early_cancels,
                            &ctrl_shared_w,
                            &mut shutdown_requested,
                        );
                    });

                    let want_shutdown = shutdown_requested || shutdown_w.load(Ordering::Acquire);
                    if want_shutdown && (!sched.has_work() || last_step_errored) {
                        if sched.has_work() {
                            step_err_log.flush_suppressed();
                            eprintln!(
                                "[ti-scheduler] shutdown requested after step error; failing active requests and exiting worker"
                            );
                            cancel_all_tracked_requests(
                                &mut sched,
                                &mut pending_permits,
                                &mut active_req_ids,
                            );
                            shutdown_w.store(true, Ordering::Release);
                        }
                        break;
                    }

                    if sched.has_work() {
                        let t_step = Instant::now();
                        let step_res = sched.step();
                        let step_us = t_step.elapsed().as_micros() as u64;
                        pending_permits.retain(|&id, _| sched.is_pending(id));
                        match step_res {
                            Err(e) => {
                                last_step_errored = true;
                                consecutive_step_errors = consecutive_step_errors.saturating_add(1);
                                step_err_log.record_error(&e, Instant::now());
                                let _ = ctrl_rx.drain_snapshot(|cmd| {
                                    apply_control_command(
                                        cmd,
                                        &mut sched,
                                        &mut pending_permits,
                                        &mut active_req_ids,
                                        &mut early_cancels,
                                        &ctrl_shared_w,
                                        &mut shutdown_requested,
                                    );
                                });
                                let fatal_cuda = is_fatal_cuda_error(&e);
                                let shutting_down =
                                    shutdown_requested || shutdown_w.load(Ordering::Acquire);
                                let unrecoverable = is_unrecoverable_step_error(&e)
                                    || consecutive_step_errors >= MAX_CONSECUTIVE_STEP_ERRORS;
                                if fatal_cuda || shutting_down {
                                    step_err_log.flush_suppressed();
                                    if fatal_cuda {
                                        eprintln!(
                                            "[ti-scheduler] unrecoverable CUDA error; failing active requests and exiting worker"
                                        );
                                        fail_all_tracked_requests(
                                            &mut sched,
                                            &mut pending_permits,
                                            &mut active_req_ids,
                                            &failed_errors_w,
                                            &e,
                                        );
                                    } else {
                                        eprintln!(
                                            "[ti-scheduler] shutdown requested during step error; failing active requests and exiting worker"
                                        );
                                        cancel_all_tracked_requests(
                                            &mut sched,
                                            &mut pending_permits,
                                            &mut active_req_ids,
                                        );
                                    }
                                    shutdown_w.store(true, Ordering::Release);
                                    break;
                                }
                                if unrecoverable {
                                    step_err_log.flush_suppressed();
                                    eprintln!(
                                        "[ti-scheduler] failing active request(s) after unrecoverable/repeated step error ({consecutive_step_errors}x): {e}"
                                    );
                                    fail_all_tracked_requests(
                                        &mut sched,
                                        &mut pending_permits,
                                        &mut active_req_ids,
                                        &failed_errors_w,
                                        &e,
                                    );
                                    consecutive_step_errors = 0;
                                    last_step_errored = false;
                                    step_err_log.record_recovered();
                                    continue;
                                }
                                thread::park_timeout(Duration::from_millis(5));
                            }
                            Ok(0) => {
                                last_step_errored = false;
                                consecutive_step_errors = 0;
                                step_err_log.record_recovered();
                                if !sched.has_work() {
                                    active_req_ids.clear();
                                }
                                if sched.running_len() == 0
                                    && (shutdown_requested || shutdown_w.load(Ordering::Acquire))
                                {
                                    cancel_all_tracked_requests(
                                        &mut sched,
                                        &mut pending_permits,
                                        &mut active_req_ids,
                                    );
                                    break;
                                }
                                thread::park_timeout(Duration::from_millis(1));
                            }
                            Ok(_) => {
                                last_step_errored = false;
                                consecutive_step_errors = 0;
                                step_err_log.record_recovered();
                                if !sched.has_work() {
                                    active_req_ids.clear();
                                }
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
                        let detail = sched.runner.component_detail_snapshot();
                        telemetry_w.publish_with_detail(&snap, detail.as_ref());
                    } else {
                        last_step_errored = false;
                        consecutive_step_errors = 0;
                        step_err_log.record_recovered();
                        active_req_ids.clear();
                        let disconnected = ctrl_rx.poll_disconnected(|cmd| {
                            apply_control_command(
                                cmd,
                                &mut sched,
                                &mut pending_permits,
                                &mut active_req_ids,
                                &mut early_cancels,
                                &ctrl_shared_w,
                                &mut shutdown_requested,
                            );
                        });
                        if disconnected {
                            shutdown_requested = true;
                        }
                        if shutdown_requested || shutdown_w.load(Ordering::Acquire) {
                            if !sched.has_work() {
                                break;
                            }
                            continue;
                        }
                        if ctrl_rx.queue_depth() == 0 {
                            thread::park_timeout(Duration::from_millis(50));
                        }
                    }
                }

                step_err_log.flush_suppressed();
                for _ in 0..drain_bound {
                    match submit_rx.try_recv() {
                        Ok(SubmitCommand { req, opts: _, permit }) => {
                            drop(req);
                            drop(permit);
                        }
                        Err(_) => break,
                    }
                }
                sched.runner.flush_profile();
                pending_permits.clear();
                active_req_ids.clear();
                let mut final_snap = sched.runner.phase_metrics_snapshot();
                if engine_kind == EngineKind::Mock {
                    final_snap.steps = mock_steps;
                    final_snap.other_us = mock_other_us;
                }
                let final_detail = sched.runner.component_detail_snapshot();
                telemetry_w.publish_with_detail(&final_snap, final_detail.as_ref());
            })
            .map_err(|e| format!("spawn scheduler worker: {e}"))?;

        let worker_thread = worker.thread().clone();
        Ok(Arc::new(Self {
            submit_tx,
            ctrl_tx,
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
            lora_cfg,
            proj_cfg,
            engram_cfg,
            steer_cfg,
            cassette_cfg: OnceLock::new(),
            default_contrastive_beta: AtomicU32::new(0.0f32.to_bits()),
            failed_errors,
            shutdown_flag,
            worker_thread,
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

    pub fn set_default_contrastive_beta(&self, beta: f32) {
        let clamped = if beta.is_finite() && beta > 0.0 {
            beta.min(CONTRASTIVE_BETA_MAX)
        } else {
            0.0
        };
        self.default_contrastive_beta
            .store(clamped.to_bits(), Ordering::Relaxed);
    }

    pub fn default_contrastive_beta(&self) -> f32 {
        f32::from_bits(self.default_contrastive_beta.load(Ordering::Relaxed))
    }

    pub fn set_cassette_config(&self, cfg: ServerCassetteConfig) {
        let _ = self.cassette_cfg.set(cfg);
    }

    pub fn cassette_config(&self) -> Option<&ServerCassetteConfig> {
        self.cassette_cfg.get()
    }

    pub fn apply_cassette_to_adapter(
        &self,
        base_adapter: RequestAdapter,
        spec: Option<&CassetteRequestSpec>,
    ) -> Result<RequestAdapter, String> {
        resolve_cassette_request(self.cassette_cfg.get(), spec, base_adapter)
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

    pub fn served_model_ids(&self) -> Vec<String> {
        build_served_adapter_aliases(
            &self.cfg.model_id,
            self.lora_cfg.as_ref(),
            self.proj_cfg.as_ref(),
            self.engram_cfg.as_ref(),
            self.steer_cfg.as_ref(),
        )
        .into_iter()
        .map(|(id, ..)| id)
        .collect()
    }

    pub fn resolve_request_adapter(
        &self,
        req_model: Option<&str>,
        explicit_scale: Option<f32>,
    ) -> Result<(String, RequestAdapter), String> {
        self.resolve_request_all_adapters(req_model, explicit_scale, None, None, None)
    }

    pub fn resolve_request_adapters(
        &self,
        req_model: Option<&str>,
        explicit_lora_scale: Option<f32>,
        explicit_decensor_strength: Option<f32>,
    ) -> Result<(String, RequestAdapter), String> {
        self.resolve_request_all_adapters(
            req_model,
            explicit_lora_scale,
            explicit_decensor_strength,
            None,
            None,
        )
    }

    pub fn resolve_request_all_adapters(
        &self,
        req_model: Option<&str>,
        explicit_lora_scale: Option<f32>,
        explicit_decensor_strength: Option<f32>,
        explicit_engram_alpha: Option<f32>,
        explicit_steer_strength: Option<f32>,
    ) -> Result<(String, RequestAdapter), String> {
        resolve_adapter_request_v3(
            &self.cfg.model_id,
            self.lora_cfg.as_ref(),
            self.proj_cfg.as_ref(),
            self.engram_cfg.as_ref(),
            self.steer_cfg.as_ref(),
            req_model,
            explicit_lora_scale,
            explicit_decensor_strength,
            explicit_engram_alpha,
            explicit_steer_strength,
        )
    }

    pub fn try_submit(
        &self,
        priority: Priority,
        prompt_tokens: Vec<i32>,
        sampling: SamplingParams,
    ) -> Result<(u64, mpsc::Receiver<StepDelta>), SubmitError> {
        self.try_submit_with_options(priority, prompt_tokens, sampling, RequestOptions::default())
    }

    pub fn try_submit_with_options(
        &self,
        priority: Priority,
        prompt_tokens: Vec<i32>,
        sampling: SamplingParams,
        opts: RequestOptions,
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
        let cmd = SubmitCommand {
            req: RequestSubmission {
                req_id,
                priority,
                prompt_tokens,
                sampling,
                tx,
            },
            opts,
            permit,
        };
        match self.submit_tx.try_send(cmd) {
            Ok(()) => {
                self.worker_thread.unpark();
                Ok((req_id, rx))
            }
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

    pub fn cancel_request(&self, req_id: u64) -> bool {
        let sent = self.ctrl_tx.try_send(ControlCommand::Cancel { req_id });
        if sent {
            self.worker_thread.unpark();
        }
        sent
    }

    pub(super) fn cancel_request_on_disconnect(&self, req_id: u64) -> bool {
        self.ctrl_tx.record_disconnect_cancel();
        self.cancel_request(req_id)
    }

    pub fn control_stats(&self) -> ControlChannelStats {
        self.ctrl_tx.stats()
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

    pub fn take_request_error(&self, req_id: u64) -> Option<String> {
        lock_unpoisoned(&self.failed_errors).take(req_id)
    }

    pub fn phase_snapshot(&self) -> PhaseTelemetryData {
        self.phase_telemetry.load()
    }

    pub fn render_metrics(&self) -> String {
        let mut out = self.metrics.render_prometheus();
        let (snap, detail) = self.phase_telemetry.load_with_detail();
        append_prometheus_roofline(
            &mut out,
            &snap,
            self.actor_queue_depth(),
            self.max_queue,
            self.actor_rejected_total(),
        );
        if let Some(d) = detail {
            append_prometheus_component_detail(&mut out, snap.engine, &d);
        }
        append_prometheus_control(&mut out, &self.control_stats());
        out
    }

    pub fn shutdown(&self) {
        let already = self.shutdown_flag.swap(true, Ordering::SeqCst);
        if !already {
            let _ = self.ctrl_tx.try_send(ControlCommand::Shutdown);
            self.worker_thread.unpark();
        }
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
