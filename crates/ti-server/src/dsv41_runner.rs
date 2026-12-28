use std::path::Path;
use std::time::Instant;

use ti_dsv41::cpu_iq::repack_r4::R4IdlePauseGuard;
use ti_dsv41::dspark::{
    allow_dsv41_suffix_for_step, dspark_profile_enabled, dspark_prune_vocab_from_env,
    greedy_radix_tail_split, is_greedy_dsv41_sampling, CascadeDecision, Dspark1017Runner,
    DsparkBlockOutput, DsparkConfidenceScheduler, HybridDraftCascade, LiveVerifyCostTracker,
    TargetEntropyGate,
};
use ti_dsv41::kv::{
    compute_dsv41_safe_prefix_reuse, compute_dsv41_safe_prefix_reuse_with_valid_start,
    estimate_dsv41_kv_snapshot_bytes_ex, Dsv41KvSnapshot, Dsv41PrefixCacheIndex,
    Dsv41PrefixCommitDecision, DSV41_MAX_SPEC_M,
};
use ti_dsv41::ptx::{DSV41_COMPACT_LOGITS_TOP_K, DSV41_HIST1024_MAX_CANDS};
use ti_dsv41::runtime::{Dsv41CompactRow, Dsv41HeadReadout, Dsv41Runtime};
use ti_format::gguf::GgmlType;
use ti_moe::suffix::{SuffixDraftConfig, SuffixDraftPlan, SuffixDrafter, VerifyCostModel};
use ti_kv::SeqKvState;
use ti_sched::{
    compact_row_covers_top_p, DraftCandidate, LogitRow, ModelRunner, RunnerStepMetrics,
    SamplingParams,
};

use crate::telemetry::{ComponentDetailData, EngineKind, PhaseMetricsSnapshot, PhaseTelemetryData};

const RUNTIME_MULTI_LOGIT_SPEC_READY: bool = true;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dsv41SpecMode {
    Off,
    Suffix,
    Dspark,
    Hybrid,
}

impl Dsv41SpecMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "0" => Some(Self::Off),
            "suffix" | "pld" | "s1" => Some(Self::Suffix),
            "dspark" | "s3" => Some(Self::Dspark),
            "hybrid" | "cascade" => Some(Self::Hybrid),
            _ => None,
        }
    }

    pub fn from_lookup<F: FnMut(&str) -> Option<String>>(mut get: F) -> Self {
        if let Some(m) = get("TI_DSV41_SPEC_MODE").and_then(|s| Self::parse(&s)) {
            return m;
        }
        if get("TI_DSV41_DSPARK_GGUF")
            .map(|s| !s.trim().is_empty())
            .unwrap_or(false)
        {
            return Self::Hybrid;
        }
        Self::Off
    }

    pub fn from_env() -> Self {
        Self::from_lookup(|k| std::env::var(k).ok())
    }
}

#[derive(Clone, Debug)]
enum PendingDraftSource {
    None,
    Suffix(Vec<f32>),
    Dspark {
        draft_elapsed_ms: f32,
        used_confs: Vec<f32>,
    },
}

enum Dsv41SlotState {
    Idle {
        kv_tokens: Vec<i32>,
        adapter_key: u64,
    },
    Active {
        kv_tokens: Vec<i32>,
        adapter_key: u64,
    },
}

impl Dsv41SlotState {
    #[inline]
    fn idle() -> Self {
        Self::Idle {
            kv_tokens: Vec::new(),
            adapter_key: 0,
        }
    }

    #[inline]
    fn is_active(&self) -> bool {
        matches!(self, Self::Active { .. })
    }

    #[inline]
    fn adapter_key(&self) -> u64 {
        match self {
            Self::Idle { adapter_key, .. } | Self::Active { adapter_key, .. } => *adapter_key,
        }
    }

    #[inline]
    fn set_adapter_key(&mut self, key: u64) {
        match self {
            Self::Idle { adapter_key, .. } | Self::Active { adapter_key, .. } => {
                *adapter_key = key;
            }
        }
    }

    #[inline]
    fn kv_tokens(&self) -> &[i32] {
        match self {
            Self::Idle { kv_tokens, .. } | Self::Active { kv_tokens, .. } => kv_tokens,
        }
    }

    #[inline]
    fn kv_tokens_mut(&mut self) -> &mut Vec<i32> {
        match self {
            Self::Idle { kv_tokens, .. } | Self::Active { kv_tokens, .. } => kv_tokens,
        }
    }

    #[inline]
    fn activate(&mut self) {
        let adapter_key = self.adapter_key();
        let kv_tokens = core::mem::take(self.kv_tokens_mut());
        *self = Self::Active {
            kv_tokens,
            adapter_key,
        };
    }

    #[inline]
    fn release(&mut self) {
        let adapter_key = self.adapter_key();
        let kv_tokens = core::mem::take(self.kv_tokens_mut());
        *self = Self::Idle {
            kv_tokens,
            adapter_key,
        };
    }
}

pub const fn h1_full_r4_verify_cost_model() -> VerifyCostModel {
    VerifyCostModel {
        costs_ms: [0.0, 26.0, 42.3, 49.2, 56.8, 67.2, 77.7, 86.9, 96.2],
        ema_alpha: 0.10,
    }
}

pub const fn h1_full_r4_low_roi_cooldown_cap() -> usize {
    16
}

pub fn apply_h1_full_r4_entropy_gate(gate: &mut TargetEntropyGate) {
    gate.high_entropy_nats = 1.15;
    gate.wake_entropy_nats = 0.45;
    gate.wake_streak_required = 1;
    gate.base_cooldown_steps = 4;
    gate.max_cooldown_steps = 20;
}

pub struct Dsv41ModelRunner {
    pub dspark: Option<Dspark1017Runner>,
    pub rt: Dsv41Runtime,
    pub spec_mode: Dsv41SpecMode,
    pub cascade: HybridDraftCascade,
    slots: Vec<Dsv41SlotState>,
    prefix_index: Dsv41PrefixCacheIndex,
    prefix_snaps: Vec<(u64, Dsv41KvSnapshot)>,
    batch_lora_scales: Vec<f32>,
    batch_proj_scales: Vec<f32>,
    batch_steer_scales: Vec<f32>,
    batch_cassette_betas: Vec<f32>,
    suffix_sync_state: Option<(usize, usize)>,
    last_step_metrics: RunnerStepMetrics,
    pending_spec_start_pos: Option<usize>,
    pending_draft_source: PendingDraftSource,
    pending_verify_entropies: Vec<f32>,
    last_verify_elapsed_ms: Option<f32>,
    live_verify_costs: LiveVerifyCostTracker,
    verify_prior_ratios: [f32; DSV41_MAX_SPEC_M + 1],
    low_roi_cooldown_rem: usize,
    low_roi_streak: u32,
    sharp_entropy_streak: u8,
    last_target_entropy: f32,
    pending_is_greedy: bool,
    greedy_r4_pause: Option<R4IdlePauseGuard>,
    prof_low_roi_gated: u64,
    prof_last_ent_gated: u64,
    prof_dspark_wins: u64,
    prof_dspark_zero_acc: u64,
}

impl Dsv41ModelRunner {
    pub fn new(mut rt: Dsv41Runtime) -> Self {
        let spec_mode = Dsv41SpecMode::from_env();
        let use_regime_a = std::env::var("TI_DSV41_SPEC_REGIME")
            .ok()
            .as_deref()
            .map(|s| s.eq_ignore_ascii_case("a"))
            .unwrap_or(false);
        let cost_model = if use_regime_a {
            VerifyCostModel::tiberius_regime_a()
        } else {
            VerifyCostModel::tiberius_regime_b()
        };
        let mut live_verify_costs = LiveVerifyCostTracker::new_with_regime_priors(&cost_model);
        let mut verify_prior_ratios = LiveVerifyCostTracker::prior_ratios_from_model(&cost_model);
        let suffix = SuffixDrafter::new(SuffixDraftConfig {
            cost_model,
            ..Default::default()
        });
        let mut dspark_sched = if use_regime_a {
            DsparkConfidenceScheduler::regime_a()
        } else {
            let mut s = DsparkConfidenceScheduler::regime_b();
            s.draft_ms = 4.5;
            s
        };
        if let Ok(pm) = std::env::var("TI_DSV41_DSPARK_PMIN") {
            if let Ok(v) = pm.parse::<f32>() {
                if v.is_finite() {
                    dspark_sched.p_min_early_stop = v.clamp(0.0, 0.99);
                }
            }
        }

        let want_dspark = matches!(spec_mode, Dsv41SpecMode::Dspark | Dsv41SpecMode::Hybrid);
        let dspark = if want_dspark {
            match std::env::var("TI_DSV41_DSPARK_GGUF") {
                Ok(p) if !p.trim().is_empty() => {
                    let prune = dspark_prune_vocab_from_env();
                    match Dspark1017Runner::load(&mut rt, Path::new(p.trim()), prune) {
                        Ok(runner) => {
                            eprintln!(
                                "[ti-server] loaded DSpark-1017 drafter {} (VRAM={:.1} MiB, eff_vocab={}, routed={:?}, p_min={:.2})",
                                p.trim(),
                                runner.total_vram_bytes as f64 / (1024.0 * 1024.0),
                                runner.eff_vocab_size,
                                runner.model.manifest.routed_quant_type,
                                dspark_sched.p_min_early_stop,
                            );
                            Some(runner)
                        }
                        Err(e) => {
                            eprintln!(
                                "[ti-server] WARNING: failed to load TI_DSV41_DSPARK_GGUF={}: {e}; continuing without DSpark",
                                p.trim()
                            );
                            None
                        }
                    }
                }
                _ => None,
            }
        } else {
            None
        };
        let dspark_enabled = dspark.is_some();
        let n_slots = rt.max_slots();
        let slots = (0..n_slots).map(|_| Dsv41SlotState::idle()).collect();
        let mut cascade = HybridDraftCascade::new(suffix, dspark_sched, dspark_enabled);
        cascade.entropy_gate.high_entropy_nats = 0.90;
        cascade.entropy_gate.wake_entropy_nats = 0.30;
        cascade.entropy_gate.wake_streak_required = 2;
        cascade.entropy_gate.base_cooldown_steps = 6;
        cascade.entropy_gate.max_cooldown_steps = 48;
        if !use_regime_a && rt.is_h1_full_r4_resident() {
            let r4_model = h1_full_r4_verify_cost_model();
            live_verify_costs = LiveVerifyCostTracker::new_with_regime_priors(&r4_model);
            verify_prior_ratios = LiveVerifyCostTracker::prior_ratios_from_model(&r4_model);
            cascade.suffix.cfg.cost_model = r4_model.clone();
            cascade.dspark_sched.cost_model = r4_model;
            if dspark
                .as_ref()
                .is_some_and(|ds| ds.model.manifest.routed_quant_type == GgmlType::IQ2_XXS)
            {
                cascade.dspark_sched.draft_ms = 5.4;
            }
            apply_h1_full_r4_entropy_gate(&mut cascade.entropy_gate);
            eprintln!(
                "[ti-server] H1 Path A full-R4 residency active: _R4 M-curve priors (M4={:.2}x, draft_ms={:.1}ms, high_ent={:.2})",
                verify_prior_ratios[4],
                cascade.dspark_sched.draft_ms,
                cascade.entropy_gate.high_entropy_nats,
            );
        }
        Self {
            dspark,
            rt,
            spec_mode,
            cascade,
            slots,
            prefix_index: Dsv41PrefixCacheIndex::default_bounded(),
            prefix_snaps: Vec::with_capacity(8),
            batch_lora_scales: Vec::with_capacity(DSV41_MAX_SPEC_M),
            batch_proj_scales: Vec::with_capacity(DSV41_MAX_SPEC_M),
            batch_steer_scales: Vec::with_capacity(DSV41_MAX_SPEC_M),
            batch_cassette_betas: Vec::with_capacity(DSV41_MAX_SPEC_M),
            suffix_sync_state: None,
            last_step_metrics: RunnerStepMetrics::default(),
            pending_spec_start_pos: None,
            pending_draft_source: PendingDraftSource::None,
            pending_verify_entropies: Vec::new(),
            last_verify_elapsed_ms: None,
            live_verify_costs,
            verify_prior_ratios,
            low_roi_cooldown_rem: 0,
            low_roi_streak: 0,
            sharp_entropy_streak: 0,
            last_target_entropy: 0.0,
            pending_is_greedy: false,
            greedy_r4_pause: None,
            prof_low_roi_gated: 0,
            prof_last_ent_gated: 0,
            prof_dspark_wins: 0,
            prof_dspark_zero_acc: 0,
        }
    }

    #[inline]
    fn active_slot_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_active()).count()
    }

    fn plan_cascade_step(
        &mut self,
        slot_id: usize,
        anchor_tok: i32,
        max_draft: usize,
        temperature: f32,
        top_k: usize,
        allow_dspark_now: bool,
    ) -> CascadeDecision {
        let is_greedy = is_greedy_dsv41_sampling(temperature, top_k);
        let splan = if allow_dsv41_suffix_for_step(is_greedy) {
            let plan = self.cascade.suffix.draft(
                self.slots[slot_id].kv_tokens(),
                anchor_tok,
                max_draft,
                temperature,
                top_k,
            );
            if plan.tokens.len() >= self.cascade.suffix_bypass_min_k {
                return CascadeDecision::UseSuffix(plan);
            }
            if plan.tokens.is_empty() {
                None
            } else {
                Some(plan)
            }
        } else {
            None
        };
        if allow_dspark_now
            && self.cascade.dspark_enabled
            && self.cascade.entropy_gate.allow_dspark()
        {
            return CascadeDecision::RunDspark;
        }
        match splan {
            Some(plan) => CascadeDecision::UseSuffix(plan),
            None => CascadeDecision::SkipToBaseline,
        }
    }

    fn sync_single_slot_spec_state(&mut self, slot_id: usize) {
        let cur_len = self.slots[slot_id].kv_tokens().len();
        match self.suffix_sync_state {
            Some((prev_slot, prev_len)) if prev_slot == slot_id && cur_len >= prev_len => {
                if cur_len > prev_len {
                    self.cascade
                        .suffix
                        .extend_tokens(&self.slots[slot_id].kv_tokens()[prev_len..cur_len]);
                }
            }
            _ => {
                self.cascade.suffix.begin_sequence();
                let start = cur_len.saturating_sub(4096);
                if cur_len > start {
                    self.cascade
                        .suffix
                        .extend_tokens(&self.slots[slot_id].kv_tokens()[start..cur_len]);
                }
                self.cascade.entropy_gate.reset();
                self.low_roi_cooldown_rem = 0;
                self.low_roi_streak = 0;
                self.sharp_entropy_streak = 0;
                self.last_target_entropy = 0.0;
            }
        }
        self.suffix_sync_state = Some((slot_id, cur_len));
    }

    fn trigger_dspark_low_roi_backoff(&mut self) {
        self.low_roi_streak = self.low_roi_streak.saturating_add(1);
        let shift = self.low_roi_streak.saturating_sub(1).min(3);
        self.low_roi_cooldown_rem = (4usize << shift).min(32);
        if self.rt.is_h1_full_r4_resident() {
            self.low_roi_cooldown_rem = self
                .low_roi_cooldown_rem
                .min(h1_full_r4_low_roi_cooldown_cap());
        }
        self.sharp_entropy_streak = 0;
    }

    pub fn suffix_plan_to_candidates(plan: &SuffixDraftPlan) -> Vec<DraftCandidate> {
        plan.tokens
            .iter()
            .map(|t| DraftCandidate {
                token_id: t.token_id,
                q_dist: t.q_dist.clone(),
            })
            .collect()
    }

    pub fn dspark_output_to_candidates(out: &DsparkBlockOutput) -> Vec<DraftCandidate> {
        out.tokens
            .iter()
            .map(|t| DraftCandidate {
                token_id: t.token_id,
                q_dist: t.q_dist.clone(),
            })
            .collect()
    }

    pub fn compute_safe_prefix_reuse(
        kv_tokens: &[i32],
        prompt_tokens: &[i32],
        sliding_window: usize,
        raw_ring_size: usize,
    ) -> usize {
        compute_dsv41_safe_prefix_reuse(kv_tokens, prompt_tokens, sliding_window, raw_ring_size)
    }
}

impl ModelRunner for Dsv41ModelRunner {
    fn on_worker_start(&mut self) -> Result<(), String> {
        self.rt.ctx.set_current()
    }

    fn kv_window(&self) -> usize {
        self.rt.max_ctx
    }

    fn take_step_metrics(&mut self) -> RunnerStepMetrics {
        core::mem::take(&mut self.last_step_metrics)
    }

    fn flush_profile(&self) {
        let _ = self.rt.flush_expert_profile();
    }

    fn vocab_size(&self) -> usize {
        self.rt.vocab_size
    }

    fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        self.allocate_seq_with_adapter(prompt_tokens, 0)
    }

    fn allocate_seq_with_adapter(
        &mut self,
        prompt_tokens: &[i32],
        adapter_key: u64,
    ) -> Result<SeqKvState, String> {
        if prompt_tokens.len() >= self.rt.max_ctx {
            return Err(format!(
                "prompt length {} exceeds Dsv41 max_ctx {}",
                prompt_tokens.len(),
                self.rt.max_ctx
            ));
        }
        let prefer_slot0 = self.dspark.is_some() && self.active_slot_count() == 0;
        let mut chosen: Option<(usize, usize)> = None;
        for (sid, slot) in self.slots.iter().enumerate() {
            if slot.is_active() {
                continue;
            }
            let kv_tokens = slot.kv_tokens();
            let mut reuse = if slot.adapter_key() == adapter_key {
                compute_dsv41_safe_prefix_reuse_with_valid_start(
                    kv_tokens,
                    prompt_tokens,
                    self.rt.cfg.sliding_window,
                    self.rt.kv_slot(sid).raw_ring_size,
                    self.rt.kv_slot(sid).consumer_raw_valid_start,
                )
            } else {
                0
            };
            if sid == 0 {
                if let Some(ref ds) = self.dspark {
                    if reuse > 0 && !ds.can_rewind_kv(reuse, kv_tokens.len()) {
                        reuse = 0;
                    }
                }
            }
            let better = match chosen {
                None => true,
                Some((0, best_r)) if prefer_slot0 => reuse > best_r.max(32),
                Some((_, best_r)) => reuse > best_r,
            };
            if better {
                chosen = Some((sid, reuse));
            }
        }
        let Some((slot_id, vram_reuse)) = chosen else {
            return Err("Dsv41ModelRunner all KV slots are busy".to_string());
        };
        let swa = self.rt.cfg.sliding_window;
        let raw_ring_size = self.rt.kv_slot(slot_id).raw_ring_size;
        let host_hit = self
            .prefix_index
            .peek_best_match(adapter_key, prompt_tokens, swa, raw_ring_size);
        let mut reuse = vram_reuse;
        if let Some((snap_id, _host_reuse)) = host_hit {
            if let Some(snap_pos) = self.prefix_snaps.iter().position(|(id, _)| *id == snap_id) {
                let snap = &self.prefix_snaps[snap_pos].1;
                let safe_host_reuse = self
                    .prefix_index
                    .tokens_for_id(snap_id)
                    .map(|full_t| {
                        compute_dsv41_safe_prefix_reuse_with_valid_start(
                            full_t,
                            prompt_tokens,
                            swa,
                            raw_ring_size,
                            snap.consumer_raw_valid_start,
                        )
                    })
                    .unwrap_or(0);
                if safe_host_reuse > vram_reuse {
                    let restored_tokens = self
                        .prefix_index
                        .tokens_for_id(snap_id)
                        .map(|t| t[..safe_host_reuse].to_vec())
                        .unwrap_or_default();
                    if restored_tokens.len() == safe_host_reuse {
                        if self
                            .rt
                            .restore_kv_slot(slot_id, snap, safe_host_reuse)
                            .is_ok()
                        {
                            if slot_id == 0 {
                                if let Some(ref mut ds) = self.dspark {
                                    ds.invalidate_kv();
                                }
                            }
                            self.prefix_index.touch(snap_id);
                            let dst_toks = self.slots[slot_id].kv_tokens_mut();
                            dst_toks.clear();
                            dst_toks.extend_from_slice(&restored_tokens);
                            self.slots[slot_id].set_adapter_key(adapter_key);
                            reuse = safe_host_reuse;
                        }
                    }
                }
            }
        }
        if reuse == 0 {
            self.rt.reset_slot(slot_id)?;
            if slot_id == 0 {
                if let Some(ref mut ds) = self.dspark {
                    ds.reset()?;
                }
            }
            self.slots[slot_id].kv_tokens_mut().clear();
            self.slots[slot_id].set_adapter_key(adapter_key);
        } else if reuse < self.slots[slot_id].kv_tokens().len() {
            self.rt.rewind_kv_even_slot(slot_id, reuse)?;
            if slot_id == 0 {
                if let Some(ref mut ds) = self.dspark {
                    ds.rewind_kv(reuse)?;
                }
            }
            self.slots[slot_id].kv_tokens_mut().truncate(reuse);
        }
        self.slots[slot_id].activate();
        if self.active_slot_count() == 1 {
            self.cascade.suffix.begin_sequence();
            if !self.slots[slot_id].kv_tokens().is_empty() {
                self.cascade
                    .suffix
                    .extend_tokens(self.slots[slot_id].kv_tokens());
            }
            self.cascade.entropy_gate.reset();
            self.suffix_sync_state = Some((slot_id, self.slots[slot_id].kv_tokens().len()));
            self.pending_spec_start_pos = None;
            self.pending_draft_source = PendingDraftSource::None;
            self.pending_verify_entropies.clear();
            self.low_roi_cooldown_rem = 0;
            self.low_roi_streak = 0;
            self.sharp_entropy_streak = 0;
            self.last_target_entropy = 0.0;
            self.pending_is_greedy = false;
        } else {
            self.suffix_sync_state = None;
        }
        assert_eq!(self.rt.kv_slot(slot_id).seq_len, reuse);
        assert_eq!(self.slots[slot_id].kv_tokens().len(), reuse);
        Ok(SeqKvState {
            swa_ring_id: slot_id,
            seq_len: reuse,
            block_table: Vec::new(),
            cached_tokens: reuse,
        })
    }

    fn set_batch_lora_scales(&mut self, row_lora_scales: &[f32]) {
        self.batch_lora_scales.clear();
        self.batch_lora_scales.extend_from_slice(row_lora_scales);
    }

    fn set_batch_proj_scales(&mut self, row_proj_scales: &[f32]) {
        self.batch_proj_scales.clear();
        self.batch_proj_scales.extend_from_slice(row_proj_scales);
    }

    fn set_batch_steer_strengths(&mut self, row_steer_strengths: &[f32]) {
        self.batch_steer_scales.clear();
        self.batch_steer_scales
            .extend_from_slice(row_steer_strengths);
    }

    fn set_batch_cassette_betas(&mut self, row_cassette_betas: &[f32]) {
        self.batch_cassette_betas.clear();
        self.batch_cassette_betas
            .extend_from_slice(row_cassette_betas);
    }

    fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        if seq.seq_len + add_tokens > self.rt.max_ctx {
            return Err(format!(
                "Dsv41 KV capacity exceeded: {} + {} > {}",
                seq.seq_len, add_tokens, self.rt.max_ctx
            ));
        }
        let start = seq.seq_len;
        seq.seq_len += add_tokens;
        Ok((start..seq.seq_len).map(|p| (p, p)).collect())
    }

    fn rollback_reserved_positions(&mut self, seq: &mut SeqKvState, orig_len: usize) {
        if seq.seq_len > orig_len {
            seq.seq_len = orig_len;
        }
    }

    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        let slot_id = seq.swa_ring_id;
        if slot_id >= self.slots.len() {
            return;
        }
        let kv_len = self.rt.kv_slot(slot_id).seq_len;
        let slot_toks = self.slots[slot_id].kv_tokens();
        if kv_len == 0 || slot_toks.len() != kv_len {
            return;
        }
        if !full_tokens.is_empty() && !full_tokens.starts_with(slot_toks) {
            return;
        }
        let adapter_key = self.slots[slot_id].adapter_key();
        let raw_ring_size = self.rt.kv_slot(slot_id).raw_ring_size;
        let est_bytes = estimate_dsv41_kv_snapshot_bytes_ex(
            kv_len,
            raw_ring_size,
            self.rt.runtime_cfg.yoco_snapshot_split,
        );
        if !matches!(
            self.prefix_index.plan_commit(adapter_key, slot_toks, est_bytes),
            Dsv41PrefixCommitDecision::Insert { .. }
        ) {
            return;
        }
        let Ok(snap) = self.rt.snapshot_kv_slot(slot_id) else {
            return;
        };
        let actual_bytes = snap.byte_len();
        let tokens = slot_toks.to_vec();
        if let Dsv41PrefixCommitDecision::Insert { id, evict_ids } =
            self.prefix_index.apply_commit(adapter_key, tokens, actual_bytes)
        {
            if !evict_ids.is_empty() {
                self.prefix_snaps.retain(|(eid, _)| !evict_ids.contains(eid));
            }
            self.prefix_snaps.push((id, snap));
        }
    }

    fn commit_prefix_dsa_only(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.commit_prefix(seq, full_tokens);
    }

    fn free_seq(&mut self, seq: SeqKvState) {
        if seq.swa_ring_id < self.slots.len() {
            self.slots[seq.swa_ring_id].release();
        }
        if self.suffix_sync_state.is_some_and(|(s, _)| s == seq.swa_ring_id) {
            self.suffix_sync_state = None;
        }
        if self.active_slot_count() == 0 {
            self.suffix_sync_state = None;
            self.pending_spec_start_pos = None;
            self.pending_draft_source = PendingDraftSource::None;
            self.pending_verify_entropies.clear();
            self.pending_is_greedy = false;
            self.greedy_r4_pause = None;
        }
    }

    fn draft_tokens(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        seq: &SeqKvState,
        max_draft: usize,
        sampling: &SamplingParams,
        rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        self.pending_spec_start_pos = None;
        self.pending_draft_source = PendingDraftSource::None;
        self.pending_verify_entropies.clear();

        if !RUNTIME_MULTI_LOGIT_SPEC_READY
            || self.spec_mode == Dsv41SpecMode::Off
            || self.active_slot_count() != 1
        {
            return Ok(Vec::new());
        }
        let slot_id = seq.swa_ring_id;
        if slot_id >= self.slots.len() {
            return Ok(Vec::new());
        }
        let capped_draft = max_draft.min(DSV41_MAX_SPEC_M - 1);
        if capped_draft == 0
            || anchor_pos != self.rt.kv_slot(slot_id).seq_len
            || !self.rt.kv_slot(slot_id).is_spec_verify_safe(
                anchor_pos,
                1 + capped_draft,
                self.rt.cfg.sliding_window,
            )
        {
            return Ok(Vec::new());
        }

        let is_greedy = is_greedy_dsv41_sampling(sampling.temperature, sampling.top_k);
        if allow_dsv41_suffix_for_step(is_greedy) {
            self.sync_single_slot_spec_state(slot_id);
        }
        self.pending_is_greedy = is_greedy;
        if is_greedy && slot_id == 0 {
            if let Some(ref mut ds) = self.dspark {
                ds.wait_r4_ready();
            }
        }
        let deterministic = self.rt.deterministic || is_greedy;
        if self.low_roi_cooldown_rem > 0 {
            self.prof_low_roi_gated = self.prof_low_roi_gated.saturating_add(1);
        } else if self.last_target_entropy > 1.25 {
            self.prof_last_ent_gated = self.prof_last_ent_gated.saturating_add(1);
        }
        let dspark_ready_now = slot_id == 0
            && self.low_roi_cooldown_rem == 0
            && self.last_target_entropy <= 1.25
            && self.dspark.as_mut().is_some_and(|ds| {
                ds.model.committed_seq_len == anchor_pos && (deterministic || ds.poll_r4_ready())
            });
        let t_draft = Instant::now();
        let decision = match self.spec_mode {
            Dsv41SpecMode::Off => CascadeDecision::SkipToBaseline,
            Dsv41SpecMode::Dspark => {
                if dspark_ready_now && self.cascade.entropy_gate.allow_dspark() {
                    CascadeDecision::RunDspark
                } else {
                    CascadeDecision::SkipToBaseline
                }
            }
            Dsv41SpecMode::Suffix => self.plan_cascade_step(
                slot_id,
                anchor_tok,
                capped_draft,
                sampling.temperature,
                sampling.top_k,
                false,
            ),
            Dsv41SpecMode::Hybrid => self.plan_cascade_step(
                slot_id,
                anchor_tok,
                capped_draft,
                sampling.temperature,
                sampling.top_k,
                dspark_ready_now,
            ),
        };
        match decision {
            CascadeDecision::UseSuffix(plan) => {
                self.rt
                    .record_spec_draft_us(t_draft.elapsed().as_micros() as u64);
                if plan.tokens.is_empty() {
                    return Ok(Vec::new());
                }
                self.pending_spec_start_pos = Some(anchor_pos);
                self.pending_draft_source =
                    PendingDraftSource::Suffix(plan.tokens.iter().map(|t| t.p_hat).collect());
                Ok(Self::suffix_plan_to_candidates(&plan))
            }
            CascadeDecision::RunDspark => {
                if slot_id != 0 {
                    return Ok(Vec::new());
                }
                let prev_det = if is_greedy {
                    Some(self.rt.enter_step_deterministic()?)
                } else {
                    None
                };
                let draft_res = (|| -> Result<Option<DsparkBlockOutput>, String> {
                    let Some(ref mut ds) = self.dspark else {
                        return Ok(None);
                    };
                    if ds.model.committed_seq_len != anchor_pos {
                        return Ok(None);
                    }
                    if !deterministic && !ds.poll_r4_ready() {
                        return Ok(None);
                    }
                    let out = ds.draft_block_5_with_live_costs(
                        &self.rt,
                        anchor_tok,
                        anchor_pos,
                        sampling.temperature,
                        sampling.top_k,
                        rng_state,
                        &self.cascade.dspark_sched,
                        Some(&self.live_verify_costs),
                    )?;
                    Ok(Some(out))
                })();
                if let Some(prev) = prev_det {
                    self.rt.restore_step_deterministic(prev);
                }
                let Some(mut out) = draft_res? else {
                    return Ok(Vec::new());
                };
                self.rt
                    .record_spec_draft_us(t_draft.elapsed().as_micros() as u64);
                if out.tokens.len() > capped_draft {
                    out.tokens.truncate(capped_draft);
                }
                if out.low_roi_step {
                    self.trigger_dspark_low_roi_backoff();
                }
                if out.tokens.is_empty() {
                    if !is_greedy {
                        self.cascade
                            .dspark_sched
                            .observe_draft_ms(out.draft_elapsed_ms);
                    }
                    return Ok(Vec::new());
                }
                self.pending_spec_start_pos = Some(anchor_pos);
                self.pending_draft_source = PendingDraftSource::Dspark {
                    draft_elapsed_ms: out.draft_elapsed_ms,
                    used_confs: out.tokens.iter().map(|t| t.raw_conf).collect(),
                };
                Ok(Self::dspark_output_to_candidates(&out))
            }
            CascadeDecision::SkipToBaseline => Ok(Vec::new()),
        }
    }

    fn finish_spec_verify(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        accepted_row: usize,
        _all_swa_slots: &[usize],
        _rollback_from: usize,
    ) -> Result<(), String> {
        let slot_id = seq.swa_ring_id;
        if slot_id >= self.slots.len() {
            return Err(format!("Dsv41ModelRunner finish_spec_verify invalid slot {slot_id}"));
        }
        let start_pos = self
            .pending_spec_start_pos
            .take()
            .unwrap_or_else(|| new_len.saturating_sub(1 + accepted_row));
        if new_len < start_pos || new_len > self.slots[slot_id].kv_tokens().len() {
            return Err(format!(
                "Dsv41ModelRunner finish_spec_verify out of bounds: start_pos={start_pos}, new_len={new_len}, kv_tokens={}",
                self.slots[slot_id].kv_tokens().len()
            ));
        }

        if let Some(&h) = self
            .pending_verify_entropies
            .get(accepted_row)
            .or_else(|| self.pending_verify_entropies.last())
        {
            self.last_target_entropy = h;
            self.cascade.entropy_gate.observe_target_entropy(h);
        }
        self.pending_verify_entropies.clear();

        let was_greedy = self.pending_is_greedy;
        self.pending_is_greedy = false;
        let verify_ms = self.last_verify_elapsed_ms.take();
        match core::mem::replace(&mut self.pending_draft_source, PendingDraftSource::None) {
            PendingDraftSource::None => {}
            PendingDraftSource::Suffix(phats) => {
                if !phats.is_empty() && !was_greedy {
                    self.cascade.suffix.record_verification_outcome(
                        &phats,
                        accepted_row,
                        verify_ms,
                    );
                }
                self.low_roi_cooldown_rem =
                    self.low_roi_cooldown_rem.saturating_sub(1 + accepted_row);
            }
            PendingDraftSource::Dspark {
                draft_elapsed_ms,
                used_confs,
            } => {
                if !was_greedy {
                    let vms = verify_ms.unwrap_or(0.0);
                    self.cascade.dspark_sched.observe_step(
                        draft_elapsed_ms,
                        1 + used_confs.len(),
                        vms,
                        &used_confs,
                        accepted_row,
                    );
                }
                if accepted_row >= 1 {
                    self.prof_dspark_wins = self.prof_dspark_wins.saturating_add(1);
                    self.low_roi_streak = 0;
                    self.low_roi_cooldown_rem = 0;
                    self.sharp_entropy_streak = 0;
                    self.cascade.entropy_gate.record_dspark_win();
                } else if accepted_row == 0 && used_confs.len() >= 2 {
                    self.prof_dspark_zero_acc = self.prof_dspark_zero_acc.saturating_add(1);
                    self.trigger_dspark_low_roi_backoff();
                }
            }
        }

        self.slots[slot_id].kv_tokens_mut().truncate(new_len);
        if allow_dsv41_suffix_for_step(was_greedy) {
            self.sync_single_slot_spec_state(slot_id);
        }
        seq.seq_len = new_len;

        self.rt.commit_spec_kv_slot(slot_id, start_pos, new_len)?;

        if slot_id == 0 {
            if let Some(ref mut ds) = self.dspark {
                if new_len > start_pos {
                    if ds.model.committed_seq_len == start_pos || start_pos == 0 {
                        ds.inject_committed_kv_async(&self.rt, start_pos, new_len - start_pos)?;
                    } else {
                        ds.invalidate_kv();
                    }
                }
            }
        }
        Ok(())
    }

    fn supports_compact_logits_with_z(&self) -> bool {
        true
    }

    #[allow(clippy::too_many_arguments)]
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
        row_sampling: &[&SamplingParams],
    ) -> Result<Vec<LogitRow>, String> {
        assert_eq!(tokens.len(), positions.len());
        assert_eq!(tokens.len(), tok_histories.len());
        assert_eq!(tokens.len(), seq_states.len());
        assert_eq!(logit_rows.len(), row_sampling.len());
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let step_greedy = !row_sampling.is_empty()
            && row_sampling
                .iter()
                .all(|sp| is_greedy_dsv41_sampling(sp.temperature, sp.top_k));
        if step_greedy {
            if self.greedy_r4_pause.is_none() {
                self.greedy_r4_pause = Some(R4IdlePauseGuard::new());
            }
        } else {
            self.greedy_r4_pause = None;
        }
        let all_penalties = !row_sampling.is_empty()
            && row_sampling.iter().all(|sp| sp.has_penalties());
        let any_penalties = row_sampling.iter().any(|sp| sp.has_penalties());
        let mut inv_temps = Vec::new();
        let mut top_ps = Vec::new();
        let mut top_ks = Vec::new();
        let wants_hist1024 = self.rt.hist1024_sampling()
            && row_sampling.iter().any(|sp| {
                !sp.has_penalties()
                    && !is_greedy_dsv41_sampling(sp.temperature, sp.top_k)
                    && ((sp.top_k == 0 && sp.top_p < 1.0)
                        || (sp.top_k > DSV41_COMPACT_LOGITS_TOP_K
                            && sp.top_k <= DSV41_HIST1024_MAX_CANDS))
            });
        let readout = if logit_rows.is_empty() || all_penalties {
            Dsv41HeadReadout::Full
        } else if step_greedy && !any_penalties {
            let want_prob_t1 =
                self.spec_mode != Dsv41SpecMode::Off && self.active_slot_count() == 1;
            let exact_greedy_rows = row_sampling
                .iter()
                .all(|sp| sp.temperature <= 0.0 || sp.top_k == 1);
            if self.rt.runtime_cfg.greedy_argmax_4b && !want_prob_t1 && exact_greedy_rows {
                Dsv41HeadReadout::GreedyArgmax4B
            } else {
                Dsv41HeadReadout::CompactGreedy { want_prob_t1 }
            }
        } else if wants_hist1024 {
            inv_temps.reserve(row_sampling.len());
            top_ps.reserve(row_sampling.len());
            top_ks.reserve(row_sampling.len());
            for sp in row_sampling {
                if sp.has_penalties() || is_greedy_dsv41_sampling(sp.temperature, sp.top_k) {
                    inv_temps.push(0.0f32);
                    top_ps.push(1.0f32);
                    top_ks.push(1u32);
                } else {
                    inv_temps.push(1.0f32 / sp.temperature.max(1e-5));
                    top_ps.push(sp.top_p.clamp(1e-6, 1.0));
                    top_ks.push(sp.top_k.min(u32::MAX as usize) as u32);
                }
            }
            Dsv41HeadReadout::CompactHist1024 {
                inv_temps: &inv_temps,
                top_ps: &top_ps,
                top_ks: &top_ks,
            }
        } else {
            inv_temps.reserve(row_sampling.len());
            for sp in row_sampling {
                if sp.has_penalties() || is_greedy_dsv41_sampling(sp.temperature, sp.top_k) {
                    inv_temps.push(0.0f32);
                } else {
                    inv_temps.push(1.0f32 / sp.temperature.max(1e-5));
                }
            }
            Dsv41HeadReadout::CompactTopK64 {
                inv_temps: &inv_temps,
            }
        };
        let prev_det = if step_greedy {
            Some(self.rt.enter_step_deterministic()?)
        } else {
            None
        };
        let step_res = self.step_batch_exec(
            tokens,
            positions,
            tok_histories,
            seq_states,
            phys_slots,
            logit_rows,
            step_greedy,
            readout,
        );
        let out_res = step_res.and_then(|step_out| match step_out {
            Dsv41StepOutput::Full(flat) => {
                let vocab = self.rt.vocab_size;
                let mut out = Vec::with_capacity(logit_rows.len());
                for i in 0..logit_rows.len() {
                    out.push(LogitRow::Full(flat[i * vocab..(i + 1) * vocab].to_vec()));
                }
                Ok(out)
            }
            Dsv41StepOutput::Compact(rows) => {
                if rows.len() != row_sampling.len() {
                    return Err(format!(
                        "Dsv41ModelRunner compact rows len {} != row_sampling len {}",
                        rows.len(),
                        row_sampling.len()
                    ));
                }
                let mut out = Vec::with_capacity(rows.len());
                for (row_idx, (cr, &sp)) in rows.into_iter().zip(row_sampling.iter()).enumerate() {
                    if !sp.has_penalties()
                        && compact_row_covers_top_p(&cr.pairs, sp, cr.sum_exp_all)
                    {
                        out.push(LogitRow::CompactWithZ {
                            pairs: cr.pairs,
                            sum_exp_all: cr.sum_exp_all,
                        });
                    } else {
                        let full = self.rt.download_last_full_logits_row(row_idx)?;
                        out.push(LogitRow::Full(full));
                    }
                }
                Ok(out)
            }
        });
        if let Some(prev) = prev_det {
            self.rt.restore_step_deterministic(prev);
        }
        out_res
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
        let det = self.rt.deterministic;
        match self.step_batch_exec(
            tokens,
            positions,
            tok_histories,
            seq_states,
            phys_slots,
            logit_rows,
            det,
            Dsv41HeadReadout::Full,
        )? {
            Dsv41StepOutput::Full(v) => Ok(v),
            Dsv41StepOutput::Compact(_) => Err("Dsv41ModelRunner step_batch received compact output".to_string()),
        }
    }
}

enum Dsv41StepOutput {
    Full(Vec<f32>),
    Compact(Vec<Dsv41CompactRow>),
}

impl Dsv41ModelRunner {
    fn push_rt_lora_scales(&mut self, start: usize, end: usize) {
        if self.batch_lora_scales.len() >= end {
            self.rt
                .set_batch_lora_scales(&self.batch_lora_scales[start..end]);
        } else {
            self.rt.set_batch_lora_scales(&[]);
        }
        if self.batch_proj_scales.len() >= end {
            self.rt
                .set_batch_proj_scales(&self.batch_proj_scales[start..end]);
        } else {
            self.rt.set_batch_proj_scales(&[]);
        }
        if self.batch_steer_scales.len() >= end {
            self.rt
                .set_batch_steer_scales(&self.batch_steer_scales[start..end]);
        } else {
            self.rt.set_batch_steer_scales(&[]);
        }
        if self.batch_cassette_betas.len() >= end {
            self.rt
                .set_batch_cassette_betas(&self.batch_cassette_betas[start..end]);
        } else {
            self.rt.set_batch_cassette_betas(&[]);
        }
    }

    fn forward_single_slot_readout(
        &mut self,
        slot: usize,
        tokens: &[i32],
        history: &[i32],
        start_pos: usize,
        want_logits: bool,
        readout: Dsv41HeadReadout<'_>,
    ) -> Result<Option<Dsv41StepOutput>, String> {
        if !want_logits {
            let _ = self
                .rt
                .forward_chunk_for_slot(slot, tokens, history, start_pos, false)?;
            return Ok(None);
        }
        match readout {
            Dsv41HeadReadout::Full => self
                .rt
                .forward_chunk_for_slot(slot, tokens, history, start_pos, true)
                .map(|opt| opt.map(Dsv41StepOutput::Full)),
            Dsv41HeadReadout::GreedyArgmax4B
            | Dsv41HeadReadout::CompactGreedy { .. }
            | Dsv41HeadReadout::CompactTopK64 { .. }
            | Dsv41HeadReadout::CompactHist1024 { .. } => {
                let rows = self.rt.forward_chunk_compact_for_slot(
                    slot, tokens, history, start_pos, readout,
                )?;
                Ok(Some(Dsv41StepOutput::Compact(rows)))
            }
        }
    }

    fn observe_single_step_entropy(&mut self, h: f32) {
        self.last_target_entropy = h;
        self.cascade.entropy_gate.observe_target_entropy(h);
        if self.low_roi_cooldown_rem > 0 {
            if h <= 0.12 && self.cascade.entropy_gate.ema_entropy <= 0.45 {
                self.sharp_entropy_streak = self.sharp_entropy_streak.saturating_add(1);
            } else {
                self.sharp_entropy_streak = 0;
            }
            if self.sharp_entropy_streak >= 2 {
                self.low_roi_cooldown_rem = 0;
                self.low_roi_streak = 0;
                self.sharp_entropy_streak = 0;
            } else {
                self.low_roi_cooldown_rem -= 1;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_batch_exec(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        _phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
        step_greedy: bool,
        readout: Dsv41HeadReadout<'_>,
    ) -> Result<Dsv41StepOutput, String> {
        assert_eq!(tokens.len(), positions.len());
        assert_eq!(tokens.len(), tok_histories.len());
        assert_eq!(tokens.len(), seq_states.len());
        if tokens.is_empty() {
            return Ok(match readout {
                Dsv41HeadReadout::Full => Dsv41StepOutput::Full(Vec::new()),
                Dsv41HeadReadout::GreedyArgmax4B
                | Dsv41HeadReadout::CompactGreedy { .. }
                | Dsv41HeadReadout::CompactTopK64 { .. }
                | Dsv41HeadReadout::CompactHist1024 { .. } => {
                    Dsv41StepOutput::Compact(Vec::new())
                }
            });
        }

        let slot_ids: Vec<usize> = seq_states.iter().map(|s| s.swa_ring_id).collect();
        let slot0 = slot_ids[0];
        let is_single_slot = slot_ids.iter().all(|&s| s == slot0)
            && positions.windows(2).all(|w| w[1] == w[0] + 1);

        let prev_hits = self.rt.vcache.hits;
        let prev_accesses = self.rt.vcache.accesses;
        let prev_engram = self.rt.stats.engram_us;
        let prev_attn = self.rt.stats.attn_us;
        let prev_cpu_moe = self.rt.stats.cpu_moe_us;
        let prev_moe = self.rt.stats.moe_us;
        let prev_trunk = self.rt.stats.trunk_us;

        if let Some(ref mut ds) = self.dspark {
            if ds.take_inject_pending() {
                self.rt.wait_external_event(ds.inject_done_event())?;
            }
        }
        self.pending_verify_entropies.clear();

        let logits = if is_single_slot {
            if slot0 >= self.slots.len() {
                return Err(format!("Dsv41ModelRunner invalid slot {slot0}"));
            }
            let pos0 = positions[0] as usize;
            if pos0 != self.rt.kv_slot(slot0).seq_len {
                return Err(format!(
                    "Dsv41ModelRunner position mismatch: expected {}, got {pos0}",
                    self.rt.kv_slot(slot0).seq_len
                ));
            }
            let full_history = tok_histories[tokens.len() - 1];
            let want_logits = !logit_rows.is_empty();
            let is_spec_multi_logit = want_logits && logit_rows.len() > 1;
            if is_spec_multi_logit {
                let contiguous_all = logit_rows.len() == tokens.len()
                    && logit_rows.iter().enumerate().all(|(i, &r)| r == i);
                if !contiguous_all || tokens.len() > DSV41_MAX_SPEC_M {
                    return Err(format!(
                        "Dsv41ModelRunner spec verify expects logit_rows=0..nt (nt<={DSV41_MAX_SPEC_M}), got nt={} logit_rows={logit_rows:?}",
                        tokens.len()
                    ));
                }
            } else if want_logits && (logit_rows.len() != 1 || logit_rows[0] != tokens.len() - 1) {
                return Err(format!(
                    "Dsv41ModelRunner expects logit_rows=[last] for single-slot execution, got {logit_rows:?}"
                ));
            }

            let t0 = Instant::now();
            let mut eff_tail_len = tokens.len();
            let (lg_opt, elapsed_ms) = if is_spec_multi_logit {
                self.push_rt_lora_scales(0, tokens.len());
                let out = match readout {
                    Dsv41HeadReadout::Full => Dsv41StepOutput::Full(
                        self.rt
                            .forward_chunk_spec_for_slot(slot0, tokens, full_history, pos0)?,
                    ),
                    Dsv41HeadReadout::GreedyArgmax4B
                    | Dsv41HeadReadout::CompactGreedy { .. }
                    | Dsv41HeadReadout::CompactTopK64 { .. }
                    | Dsv41HeadReadout::CompactHist1024 { .. } => Dsv41StepOutput::Compact(
                        self.rt.forward_chunk_spec_compact_for_slot(
                            slot0,
                            tokens,
                            full_history,
                            pos0,
                            readout,
                        )?,
                    ),
                };
                let dt = t0.elapsed().as_secs_f64() as f32 * 1000.0;
                (Some(out), dt)
            } else if step_greedy && want_logits && tokens.len() >= 3 {
                if let Some(split) = greedy_radix_tail_split(pos0, tokens.len()) {
                    let head_len = split - pos0;
                    let head_tokens = &tokens[..head_len];
                    let tail_tokens = &tokens[head_len..];
                    let head_history = tok_histories[head_len - 1];
                    let is_sole_active = self.active_slot_count() == 1;
                    let prev_end_pos = self.rt.set_active_prompt_end_pos(Some(pos0 + tokens.len()));
                    let split_res = (|| -> Result<Option<Dsv41StepOutput>, String> {
                        self.push_rt_lora_scales(0, head_len);
                        let _ = self
                            .rt
                            .forward_chunk_for_slot(slot0, head_tokens, head_history, pos0, false)?;
                        if slot0 == 0 {
                            if let Some(ref mut ds) = self.dspark {
                                if is_sole_active && (ds.model.committed_seq_len == pos0 || pos0 == 0) {
                                    ds.inject_committed_kv_async(&self.rt, pos0, head_len)?;
                                    if ds.take_inject_pending() {
                                        self.rt.wait_external_event(ds.inject_done_event())?;
                                    }
                                } else {
                                    ds.invalidate_kv();
                                }
                            }
                        }
                        self.push_rt_lora_scales(head_len, tokens.len());
                        self.forward_single_slot_readout(
                            slot0,
                            tail_tokens,
                            full_history,
                            split,
                            true,
                            readout,
                        )
                    })();
                    let _ = self.rt.set_active_prompt_end_pos(prev_end_pos);
                    let lg = split_res?;
                    let dt = t0.elapsed().as_secs_f64() as f32 * 1000.0;
                    if slot0 == 0 {
                        if let Some(ref mut ds) = self.dspark {
                            if is_sole_active && (ds.model.committed_seq_len == split || split == 0) {
                                ds.inject_committed_kv_async(&self.rt, split, tail_tokens.len())?;
                            } else {
                                ds.invalidate_kv();
                            }
                        }
                    }
                    eff_tail_len = tail_tokens.len();
                    (lg, dt)
                } else if slot0 == 0 && self.dspark.is_some() {
                    self.push_rt_lora_scales(0, tokens.len());
                    let lg = self.forward_single_slot_readout(
                        0,
                        tokens,
                        full_history,
                        pos0,
                        want_logits,
                        readout,
                    )?;
                    let dt = t0.elapsed().as_secs_f64() as f32 * 1000.0;
                    let is_sole_active = self.active_slot_count() == 1;
                    if let Some(ref mut ds) = self.dspark {
                        if is_sole_active && (ds.model.committed_seq_len == pos0 || pos0 == 0) {
                            ds.inject_committed_kv_async(&self.rt, pos0, tokens.len())?;
                        } else {
                            ds.invalidate_kv();
                        }
                    }
                    (lg, dt)
                } else {
                    self.push_rt_lora_scales(0, tokens.len());
                    let lg = self.forward_single_slot_readout(
                        slot0,
                        tokens,
                        full_history,
                        pos0,
                        want_logits,
                        readout,
                    )?;
                    let dt = t0.elapsed().as_secs_f64() as f32 * 1000.0;
                    (lg, dt)
                }
            } else if slot0 == 0 && self.dspark.is_some() {
                self.push_rt_lora_scales(0, tokens.len());
                let lg = self.forward_single_slot_readout(
                    0,
                    tokens,
                    full_history,
                    pos0,
                    want_logits,
                    readout,
                )?;
                let dt = t0.elapsed().as_secs_f64() as f32 * 1000.0;
                let is_sole_active = self.active_slot_count() == 1;
                if let Some(ref mut ds) = self.dspark {
                    if is_sole_active
                        && (ds.model.committed_seq_len == pos0 || pos0 == 0)
                    {
                        ds.inject_committed_kv_async(&self.rt, pos0, tokens.len())?;
                    } else {
                        ds.invalidate_kv();
                    }
                }
                (lg, dt)
            } else {
                self.push_rt_lora_scales(0, tokens.len());
                let lg = self.forward_single_slot_readout(
                    slot0,
                    tokens,
                    full_history,
                    pos0,
                    want_logits,
                    readout,
                )?;
                let dt = t0.elapsed().as_secs_f64() as f32 * 1000.0;
                (lg, dt)
            };
            self.slots[slot0].kv_tokens_mut().extend_from_slice(tokens);

            if self.spec_mode != Dsv41SpecMode::Off && self.active_slot_count() == 1 {
                if !is_spec_multi_logit && self.pending_spec_start_pos.is_none() {
                    if allow_dsv41_suffix_for_step(step_greedy) {
                        self.sync_single_slot_spec_state(slot0);
                    }
                    if !step_greedy {
                        if tokens.len() == 1 {
                            self.live_verify_costs
                                .observe_m1_guarded(elapsed_ms, &self.verify_prior_ratios);
                        }
                        if tokens.len() <= DSV41_MAX_SPEC_M {
                            self.cascade
                                .suffix
                                .cfg
                                .cost_model
                                .observe_ms(tokens.len(), elapsed_ms);
                            self.cascade
                                .dspark_sched
                                .cost_model
                                .observe_ms(tokens.len(), elapsed_ms);
                        }
                    }
                    if eff_tail_len == 1 {
                        let ent_opt = match lg_opt.as_ref() {
                            Some(Dsv41StepOutput::Full(lg)) => {
                                Some(TargetEntropyGate::logits_entropy_nats(lg, 1.0))
                            }
                            Some(Dsv41StepOutput::Compact(rows)) => {
                                rows.first().map(|r| r.entropy_nats)
                            }
                            None => None,
                        };
                        if let Some(h) = ent_opt {
                            self.observe_single_step_entropy(h);
                        }
                    }
                } else {
                    self.last_verify_elapsed_ms = Some(elapsed_ms);
                    if !step_greedy {
                        self.live_verify_costs.observe_verify_guarded(
                            tokens.len(),
                            elapsed_ms,
                            &self.verify_prior_ratios,
                        );
                        if !matches!(self.pending_draft_source, PendingDraftSource::Dspark { .. }) {
                            self.cascade
                                .dspark_sched
                                .cost_model
                                .observe_ms(tokens.len(), elapsed_ms);
                        }
                    }
                    match lg_opt.as_ref() {
                        Some(Dsv41StepOutput::Full(lg)) => {
                            let vocab = self.rt.vocab_size;
                            if vocab > 0 && lg.len() >= vocab {
                                let n_rows = lg.len() / vocab;
                                self.pending_verify_entropies.reserve(n_rows);
                                for r in 0..n_rows {
                                    let h = TargetEntropyGate::logits_entropy_nats(
                                        &lg[r * vocab..(r + 1) * vocab],
                                        1.0,
                                    );
                                    self.pending_verify_entropies.push(h);
                                }
                            }
                        }
                        Some(Dsv41StepOutput::Compact(rows)) => {
                            self.pending_verify_entropies.reserve(rows.len());
                            for cr in rows {
                                self.pending_verify_entropies.push(cr.entropy_nats);
                            }
                        }
                        None => {}
                    }
                }
            } else if self.active_slot_count() != 1 {
                self.suffix_sync_state = None;
            }
            lg_opt.unwrap_or_else(|| match readout {
                Dsv41HeadReadout::Full => Dsv41StepOutput::Full(Vec::new()),
                Dsv41HeadReadout::GreedyArgmax4B
                | Dsv41HeadReadout::CompactGreedy { .. }
                | Dsv41HeadReadout::CompactTopK64 { .. }
                | Dsv41HeadReadout::CompactHist1024 { .. } => {
                    Dsv41StepOutput::Compact(Vec::new())
                }
            })
        } else {
            self.suffix_sync_state = None;
            self.push_rt_lora_scales(0, tokens.len());
            let lg = match readout {
                Dsv41HeadReadout::Full => Dsv41StepOutput::Full(self.rt.forward_batch_slots(
                    tokens,
                    positions,
                    &slot_ids,
                    tok_histories,
                    logit_rows,
                )?),
                Dsv41HeadReadout::GreedyArgmax4B
                | Dsv41HeadReadout::CompactGreedy { .. }
                | Dsv41HeadReadout::CompactTopK64 { .. }
                | Dsv41HeadReadout::CompactHist1024 { .. } => {
                    Dsv41StepOutput::Compact(self.rt.forward_batch_slots_compact(
                        tokens,
                        positions,
                        &slot_ids,
                        tok_histories,
                        logit_rows,
                        readout,
                    )?)
                }
            };
            for (&tok, &sid) in tokens.iter().zip(slot_ids.iter()) {
                if sid < self.slots.len() {
                    self.slots[sid].kv_tokens_mut().push(tok);
                }
            }
            if slot_ids.contains(&0) {
                if let Some(ref mut ds) = self.dspark {
                    ds.invalidate_kv();
                }
            }
            lg
        };
        self.batch_lora_scales.clear();
        self.batch_proj_scales.clear();
        self.batch_steer_scales.clear();
        self.batch_cassette_betas.clear();

        let d_hits = self.rt.vcache.hits.saturating_sub(prev_hits);
        let d_acc = self.rt.vcache.accesses.saturating_sub(prev_accesses);
        let d_cpu_moe = self.rt.stats.cpu_moe_us.saturating_sub(prev_cpu_moe);
        let d_moe = self.rt.stats.moe_us.saturating_sub(prev_moe);
        self.last_step_metrics = RunnerStepMetrics {
            vram_hits: d_hits,
            cpu_misses: d_acc.saturating_sub(d_hits),
            engram_us: self.rt.stats.engram_us.saturating_sub(prev_engram),
            attn_router_us: self.rt.stats.attn_us.saturating_sub(prev_attn),
            cpu_moe_us: d_cpu_moe,
            gpu_moe_us: d_moe.saturating_sub(d_cpu_moe),
            up_post_us: 0,
            head_us: self.rt.stats.trunk_us.saturating_sub(prev_trunk),
            vcache_slots: self.rt.vcache.resident_experts as u64,
            vcache_promotes_total: self.rt.vcache.swaps,
        };

        Ok(logits)
    }
}

impl PhaseMetricsSnapshot for Dsv41ModelRunner {
    fn engine_kind(&self) -> EngineKind {
        EngineKind::Dsv41
    }

    fn component_detail_snapshot(&self) -> Option<ComponentDetailData> {
        let t = self.rt.phase_telemetry();
        Some(ComponentDetailData {
            valid: true,
            gdp_us: t.prefill_gpu_trunk_us,
            attn_dsa_us: t.decode_gpu_trunk_us,
            gpu_moe_us: 0,
            overlap_saved_us: 0,
            wdown_skipped_cols: self.rt.pf20_d2d_promotes(),
            wdown_total_cols: self.rt.ddio_mailbox_layers(),
            startup_ms: 0,
            vcache_promotes: self.rt.vcache.swaps,
        })
    }

    fn phase_metrics_snapshot(&self) -> PhaseTelemetryData {
        PhaseTelemetryData::from_dsv41(self.rt.phase_telemetry())
    }
}

impl Drop for Dsv41ModelRunner {
    fn drop(&mut self) {
        if dspark_profile_enabled() && self.spec_mode != Dsv41SpecMode::Off {
            let t1 = self.live_verify_costs.cost_ms(1);
            let t2 = self.live_verify_costs.cost_ms(2);
            let t3 = self.live_verify_costs.cost_ms(3);
            let t4 = self.live_verify_costs.cost_ms(4);
            let t5 = self.live_verify_costs.cost_ms(5);
            let s = &self.live_verify_costs.samples;
            eprintln!(
                "[dsv41-spec-profile] ema_ms=[{t1:.1},{t2:.1}({:.2}x),{t3:.1}({:.2}x),{t4:.1}({:.2}x),{t5:.1}({:.2}x)] n=[{},{},{},{},{}] | draft_ms={:.2} conf_calib={:.3} | ent_allow={} ent_off={} low_roi_off={} last_ent_off={} wins={} zero_acc={}",
                t2 / t1,
                t3 / t1,
                t4 / t1,
                t5 / t1,
                s[1],
                s[2],
                s[3],
                s[4],
                s[5],
                self.cascade.dspark_sched.draft_ms,
                self.cascade.dspark_sched.conf_calib,
                self.cascade.entropy_gate.steps_allowed,
                self.cascade.entropy_gate.steps_gated_off,
                self.prof_low_roi_gated,
                self.prof_last_ent_gated,
                self.prof_dspark_wins,
                self.prof_dspark_zero_acc,
            );
        }
        let (r4_us, dax_us) = self.rt.cpu_moe_tier_us();
        if r4_us > 0 || dax_us > 0 {
            let t = self.rt.phase_telemetry();
            let r4_gb_s = if r4_us > 0 {
                (t.ddr4_bytes_moved as f64) / ((r4_us as f64) * 1e3)
            } else {
                0.0
            };
            let dax_total_us = dax_us.saturating_add(t.engram_us);
            let dax_gb_s = if dax_total_us > 0 {
                (t.optane_dax_bytes_moved as f64) / ((dax_total_us as f64) * 1e3)
            } else {
                0.0
            };
            eprintln!(
                "[dsv41-tier-split] cpu_moe_r4_s={:.2} ddr4_gb_s={:.2} ({:.1}% roofline) | cpu_moe_dax_s={:.2} engram_s={:.2} dax_gb_s={:.2} ({:.1}% roofline)",
                r4_us as f64 * 1e-6,
                r4_gb_s,
                self.rt.ddr4_r4_tier_roofline_util() * 100.0,
                dax_us as f64 * 1e-6,
                t.engram_us as f64 * 1e-6,
                dax_gb_s,
                self.rt.optane_dax_tier_roofline_util() * 100.0,
            );
        }
    }
}
