use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

pub const DEFAULT_STEP_CHANNEL_CAP: usize = 1024;
pub const DEFAULT_MAX_PENDING: usize = 1024;
pub const PROMPT_PROGRESS_SLOTS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Priority {
    Batch = 0,
    Interactive = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
}

impl FinishReason {
    pub fn as_openai_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::Cancelled => "stop",
        }
    }

    pub fn as_anthropic_str(self) -> &'static str {
        match self {
            Self::Stop => "end_turn",
            Self::Length => "max_tokens",
            Self::Cancelled => "stop_sequence",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepEvent {
    Token(i32),
    Finished {
        token_id: Option<i32>,
        reason: FinishReason,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepDelta {
    pub req_id: u64,
    pub event: StepEvent,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
}

impl StepDelta {
    #[inline]
    pub fn token_id(&self) -> Option<i32> {
        match self.event {
            StepEvent::Token(t) => Some(t),
            StepEvent::Finished { token_id, .. } => token_id,
        }
    }

    #[inline]
    pub fn is_finished(&self) -> bool {
        matches!(self.event, StepEvent::Finished { .. })
    }

    #[inline]
    pub fn finish_reason(&self) -> Option<FinishReason> {
        match self.event {
            StepEvent::Token(_) => None,
            StepEvent::Finished { reason, .. } => Some(reason),
        }
    }
}

#[derive(Clone, Debug)]
pub struct SchedulerConfig {
    pub max_slots: usize,
    pub max_batch_tokens: usize,
    pub prefill_chunk_size: usize,
    pub interactive_batch_prefill_cap: usize,
    pub max_pending: usize,
    pub kv_prefill_headroom_blocks: usize,
    pub kv_budget_blocks_override: Option<usize>,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_slots: 8,
            max_batch_tokens: 256,
            prefill_chunk_size: 256,
            interactive_batch_prefill_cap: 16,
            max_pending: DEFAULT_MAX_PENDING,
            kv_prefill_headroom_blocks: ti_kv::DEFAULT_KV_PREFILL_HEADROOM_BLOCKS,
            kv_budget_blocks_override: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RunnerStepMetrics {
    pub vram_hits: u64,
    pub cpu_misses: u64,
    pub engram_us: u64,
    pub attn_router_us: u64,
    pub cpu_moe_us: u64,
    pub gpu_moe_us: u64,
    pub up_post_us: u64,
    pub head_us: u64,
    pub vcache_slots: u64,
    pub vcache_promotes_total: u64,
}

#[derive(Default)]
pub struct EngineMetrics {
    pub requests_total: AtomicU64,
    pub requests_active: AtomicU64,
    pub prompt_tokens_total: AtomicU64,
    pub cached_tokens_total: AtomicU64,
    pub generation_tokens_total: AtomicU64,
    pub decode_steps_total: AtomicU64,
    pub batch_tokens_total: AtomicU64,
    pub interactive_steps_total: AtomicU64,
    pub vram_bytes_used: AtomicU64,
    pub vram_experts_loaded: AtomicU64,
    pub vram_expert_hits_total: AtomicU64,
    pub cpu_expert_misses_total: AtomicU64,
    pub phase_engram_us_total: AtomicU64,
    pub phase_attn_router_us_total: AtomicU64,
    pub phase_cpu_moe_us_total: AtomicU64,
    pub phase_gpu_moe_us_total: AtomicU64,
    pub phase_up_post_us_total: AtomicU64,
    pub phase_head_us_total: AtomicU64,
    pub vcache_slots: AtomicU64,
    pub vcache_promotes_total: AtomicU64,
    pub spec_draft_tokens_total: AtomicU64,
    pub spec_accepted_tokens_total: AtomicU64,
    pub spec_verify_steps_total: AtomicU64,
    pub think_soft_closed_total: AtomicU64,
    pub think_loop_broken_total: AtomicU64,
    pub think_close_retried_total: AtomicU64,
    pub kv_preemptions_total: AtomicU64,
    pub kv_budget_deferrals_total: AtomicU64,
    pub requests_cancelled_total: AtomicU64,
}

impl EngineMetrics {
    pub fn record_step_metrics(&self, m: &RunnerStepMetrics) {
        self.vram_expert_hits_total
            .fetch_add(m.vram_hits, Ordering::Relaxed);
        self.cpu_expert_misses_total
            .fetch_add(m.cpu_misses, Ordering::Relaxed);
        self.phase_engram_us_total
            .fetch_add(m.engram_us, Ordering::Relaxed);
        self.phase_attn_router_us_total
            .fetch_add(m.attn_router_us, Ordering::Relaxed);
        self.phase_cpu_moe_us_total
            .fetch_add(m.cpu_moe_us, Ordering::Relaxed);
        self.phase_gpu_moe_us_total
            .fetch_add(m.gpu_moe_us, Ordering::Relaxed);
        self.phase_up_post_us_total
            .fetch_add(m.up_post_us, Ordering::Relaxed);
        self.phase_head_us_total
            .fetch_add(m.head_us, Ordering::Relaxed);
        self.vcache_slots.store(m.vcache_slots, Ordering::Relaxed);
        self.vcache_promotes_total
            .store(m.vcache_promotes_total, Ordering::Relaxed);
    }

    pub fn render_prometheus(&self) -> String {
        let hits = self.vram_expert_hits_total.load(Ordering::Relaxed);
        let misses = self.cpu_expert_misses_total.load(Ordering::Relaxed);
        let hit_ratio = if hits + misses > 0 {
            hits as f64 / (hits + misses) as f64
        } else {
            0.0
        };
        let spec_draft = self.spec_draft_tokens_total.load(Ordering::Relaxed);
        let spec_acc = self.spec_accepted_tokens_total.load(Ordering::Relaxed);
        let spec_steps = self.spec_verify_steps_total.load(Ordering::Relaxed);
        let spec_rate = if spec_draft > 0 {
            spec_acc as f64 / spec_draft as f64
        } else {
            0.0
        };
        format!(
            concat!(
                "# TYPE ti_requests_total counter\nti_requests_total {}\n",
                "# TYPE ti_requests_active gauge\nti_requests_active {}\n",
                "# TYPE ti_prompt_tokens_total counter\nti_prompt_tokens_total {}\n",
                "# TYPE ti_cached_tokens_total counter\nti_cached_tokens_total {}\n",
                "# TYPE ti_generation_tokens_total counter\nti_generation_tokens_total {}\n",
                "# TYPE ti_decode_steps_total counter\nti_decode_steps_total {}\n",
                "# TYPE ti_batch_tokens_total counter\nti_batch_tokens_total {}\n",
                "# TYPE ti_interactive_steps_total counter\nti_interactive_steps_total {}\n",
                "# TYPE ti_vram_bytes_used gauge\nti_vram_bytes_used {}\n",
                "# TYPE ti_vram_experts_loaded gauge\nti_vram_experts_loaded {}\n",
                "# TYPE ti_vram_expert_hits_total counter\nti_vram_expert_hits_total {}\n",
                "# TYPE ti_cpu_expert_misses_total counter\nti_cpu_expert_misses_total {}\n",
                "# TYPE ti_vram_expert_hit_ratio gauge\nti_vram_expert_hit_ratio {:.6}\n",
                "# TYPE ti_phase_engram_us_total counter\nti_phase_engram_us_total {}\n",
                "# TYPE ti_phase_attn_router_us_total counter\nti_phase_attn_router_us_total {}\n",
                "# TYPE ti_phase_cpu_moe_us_total counter\nti_phase_cpu_moe_us_total {}\n",
                "# TYPE ti_phase_gpu_moe_us_total counter\nti_phase_gpu_moe_us_total {}\n",
                "# TYPE ti_phase_up_post_us_total counter\nti_phase_up_post_us_total {}\n",
                "# TYPE ti_phase_head_us_total counter\nti_phase_head_us_total {}\n",
                "# TYPE ti_vcache_slots gauge\nti_vcache_slots {}\n",
                "# TYPE ti_vcache_promotes_total counter\nti_vcache_promotes_total {}\n",
                "# TYPE ti_spec_draft_tokens_total counter\nti_spec_draft_tokens_total {}\n",
                "# TYPE ti_spec_accepted_tokens_total counter\nti_spec_accepted_tokens_total {}\n",
                "# TYPE ti_spec_verify_steps_total counter\nti_spec_verify_steps_total {}\n",
                "# TYPE ti_spec_accept_rate gauge\nti_spec_accept_rate {:.6}\n",
                "# TYPE ti_think_soft_closed_total counter\nti_think_soft_closed_total {}\n",
                "# TYPE ti_think_loop_broken_total counter\nti_think_loop_broken_total {}\n",
                "# TYPE ti_think_close_retried_total counter\nti_think_close_retried_total {}\n",
                "# TYPE ti_kv_preemptions_total counter\nti_kv_preemptions_total {}\n",
                "# TYPE ti_kv_budget_deferrals_total counter\nti_kv_budget_deferrals_total {}\n",
                "# TYPE ti_requests_cancelled_total counter\nti_requests_cancelled_total {}\n",
            ),
            self.requests_total.load(Ordering::Relaxed),
            self.requests_active.load(Ordering::Relaxed),
            self.prompt_tokens_total.load(Ordering::Relaxed),
            self.cached_tokens_total.load(Ordering::Relaxed),
            self.generation_tokens_total.load(Ordering::Relaxed),
            self.decode_steps_total.load(Ordering::Relaxed),
            self.batch_tokens_total.load(Ordering::Relaxed),
            self.interactive_steps_total.load(Ordering::Relaxed),
            self.vram_bytes_used.load(Ordering::Relaxed),
            self.vram_experts_loaded.load(Ordering::Relaxed),
            hits,
            misses,
            hit_ratio,
            self.phase_engram_us_total.load(Ordering::Relaxed),
            self.phase_attn_router_us_total.load(Ordering::Relaxed),
            self.phase_cpu_moe_us_total.load(Ordering::Relaxed),
            self.phase_gpu_moe_us_total.load(Ordering::Relaxed),
            self.phase_up_post_us_total.load(Ordering::Relaxed),
            self.phase_head_us_total.load(Ordering::Relaxed),
            self.vcache_slots.load(Ordering::Relaxed),
            self.vcache_promotes_total.load(Ordering::Relaxed),
            spec_draft,
            spec_acc,
            spec_steps,
            spec_rate,
            self.think_soft_closed_total.load(Ordering::Relaxed),
            self.think_loop_broken_total.load(Ordering::Relaxed),
            self.think_close_retried_total.load(Ordering::Relaxed),
            self.kv_preemptions_total.load(Ordering::Relaxed),
            self.kv_budget_deferrals_total.load(Ordering::Relaxed),
            self.requests_cancelled_total.load(Ordering::Relaxed),
        )
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PromptProgress {
    pub total: usize,
    pub cache: usize,
    pub processed: usize,
}

struct PromptProgressSlot {
    seq: AtomicU64,
    occupied: AtomicBool,
    req_id: AtomicU64,
    total: AtomicUsize,
    cache: AtomicUsize,
    processed: AtomicUsize,
}

impl PromptProgressSlot {
    fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            occupied: AtomicBool::new(false),
            req_id: AtomicU64::new(0),
            total: AtomicUsize::new(0),
            cache: AtomicUsize::new(0),
            processed: AtomicUsize::new(0),
        }
    }
}

pub struct AtomicPromptProgressTable {
    slots: [PromptProgressSlot; PROMPT_PROGRESS_SLOTS],
}

impl Default for AtomicPromptProgressTable {
    fn default() -> Self {
        Self::new()
    }
}

impl AtomicPromptProgressTable {
    pub fn new() -> Self {
        Self {
            slots: core::array::from_fn(|_| PromptProgressSlot::new()),
        }
    }

    pub fn update(&self, req_id: u64, progress: PromptProgress) {
        let start = (req_id as usize) % PROMPT_PROGRESS_SLOTS;
        let mut target: Option<usize> = None;
        let mut first_empty: Option<usize> = None;
        for step in 0..PROMPT_PROGRESS_SLOTS {
            let idx = (start + step) % PROMPT_PROGRESS_SLOTS;
            let slot = &self.slots[idx];
            let occ = slot.occupied.load(Ordering::Relaxed);
            if occ && slot.req_id.load(Ordering::Relaxed) == req_id {
                target = Some(idx);
                break;
            }
            if !occ && first_empty.is_none() {
                first_empty = Some(idx);
            }
        }
        let Some(idx) = target.or(first_empty) else {
            return;
        };
        let slot = &self.slots[idx];
        let s0 = slot.seq.load(Ordering::Relaxed);
        slot.seq.store(s0.wrapping_add(1), Ordering::Release);
        core::sync::atomic::fence(Ordering::SeqCst);
        slot.occupied.store(true, Ordering::Relaxed);
        slot.req_id.store(req_id, Ordering::Relaxed);
        slot.total.store(progress.total, Ordering::Relaxed);
        slot.cache
            .store(progress.cache.min(progress.total), Ordering::Relaxed);
        slot.processed
            .store(progress.processed.min(progress.total), Ordering::Relaxed);
        slot.seq.store(s0.wrapping_add(2), Ordering::Release);
    }

    pub fn clear(&self, req_id: u64) {
        let start = (req_id as usize) % PROMPT_PROGRESS_SLOTS;
        for step in 0..PROMPT_PROGRESS_SLOTS {
            let idx = (start + step) % PROMPT_PROGRESS_SLOTS;
            let slot = &self.slots[idx];
            if slot.occupied.load(Ordering::Relaxed)
                && slot.req_id.load(Ordering::Relaxed) == req_id
            {
                let s0 = slot.seq.load(Ordering::Relaxed);
                slot.seq.store(s0.wrapping_add(1), Ordering::Release);
                core::sync::atomic::fence(Ordering::SeqCst);
                slot.occupied.store(false, Ordering::Relaxed);
                slot.req_id.store(0, Ordering::Relaxed);
                slot.total.store(0, Ordering::Relaxed);
                slot.cache.store(0, Ordering::Relaxed);
                slot.processed.store(0, Ordering::Relaxed);
                slot.seq.store(s0.wrapping_add(2), Ordering::Release);
                return;
            }
        }
    }

    pub fn get(&self, req_id: u64) -> Option<PromptProgress> {
        let start = (req_id as usize) % PROMPT_PROGRESS_SLOTS;
        for step in 0..PROMPT_PROGRESS_SLOTS {
            let idx = (start + step) % PROMPT_PROGRESS_SLOTS;
            let slot = &self.slots[idx];
            for _attempt in 0..4 {
                let s1 = slot.seq.load(Ordering::Acquire);
                if (s1 & 1) != 0 {
                    core::hint::spin_loop();
                    continue;
                }
                let occ = slot.occupied.load(Ordering::Relaxed);
                let id = slot.req_id.load(Ordering::Relaxed);
                if !occ || id != req_id {
                    core::sync::atomic::fence(Ordering::Acquire);
                    let s2 = slot.seq.load(Ordering::Acquire);
                    if s1 == s2 {
                        break;
                    }
                    continue;
                }
                let total = slot.total.load(Ordering::Relaxed);
                let cache = slot.cache.load(Ordering::Relaxed);
                let processed = slot.processed.load(Ordering::Relaxed);
                core::sync::atomic::fence(Ordering::Acquire);
                let s2 = slot.seq.load(Ordering::Acquire);
                if s1 == s2 {
                    return Some(PromptProgress {
                        total,
                        cache,
                        processed,
                    });
                }
            }
        }
        None
    }
}

pub type SharedPromptProgress = Arc<AtomicPromptProgressTable>;
