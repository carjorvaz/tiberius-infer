use ti_kv::{PagedKvPool, SeqKvState};
use ti_moe::suffix::{SuffixDraftConfig, SuffixDraftPlan, SuffixDrafter};

use crate::config::NEMOCHONK_MTP_MAX_DEPTH;

pub const NEMOCHONK_MTP_MAX_EMIT: usize = NEMOCHONK_MTP_MAX_DEPTH + 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NemoChonkMtpState {
    Idle,
    Pending {
        start_pos: usize,
        mtp_start_pos: usize,
        draft_tokens: [i32; NEMOCHONK_MTP_MAX_DEPTH],
        draft_len: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtpVerifyOutcome {
    pub accepted_draft_count: usize,
    pub rejected_draft_count: usize,
    pub bonus_token: i32,
    pub emitted_tokens: [i32; NEMOCHONK_MTP_MAX_EMIT],
    pub emitted_len: usize,
    pub needs_gdp_rollback: bool,
    pub new_trunk_pos: usize,
    pub new_mtp_pos: usize,
}

impl MtpVerifyOutcome {
    #[inline]
    pub fn emitted(&self) -> &[i32] {
        &self.emitted_tokens[..self.emitted_len]
    }
}

pub fn verify_greedy_draft(
    draft_tokens: &[i32],
    target_argmax_tokens: &[i32],
) -> Result<(usize, i32, [i32; NEMOCHONK_MTP_MAX_EMIT], usize), String> {
    let k = draft_tokens.len();
    if k == 0 || k > NEMOCHONK_MTP_MAX_DEPTH {
        return Err(format!(
            "verify_greedy_draft draft_len {k} out of range 1..={NEMOCHONK_MTP_MAX_DEPTH}"
        ));
    }
    if target_argmax_tokens.len() < k + 1 {
        return Err(format!(
            "verify_greedy_draft requires at least {} target tokens, got {}",
            k + 1,
            target_argmax_tokens.len()
        ));
    }
    let mut emitted = [0i32; NEMOCHONK_MTP_MAX_EMIT];
    let mut accepted = 0usize;
    while accepted < k {
        if target_argmax_tokens[accepted] == draft_tokens[accepted] {
            emitted[accepted] = draft_tokens[accepted];
            accepted += 1;
        } else {
            break;
        }
    }
    let bonus = target_argmax_tokens[accepted];
    emitted[accepted] = bonus;
    Ok((accepted, bonus, emitted, accepted + 1))
}

pub fn verify_stochastic_draft(
    draft_tokens: &[i32],
    draft_probs: &[f32],
    target_probs_at_draft: &[f32],
    uniform_draws: &[f64],
    resampled_on_reject: &[i32],
    bonus_token_if_all_accept: i32,
) -> Result<(usize, i32, [i32; NEMOCHONK_MTP_MAX_EMIT], usize), String> {
    let k = draft_tokens.len();
    if k == 0 || k > NEMOCHONK_MTP_MAX_DEPTH {
        return Err(format!(
            "verify_stochastic_draft draft_len {k} out of range 1..={NEMOCHONK_MTP_MAX_DEPTH}"
        ));
    }
    if draft_probs.len() < k
        || target_probs_at_draft.len() < k
        || uniform_draws.len() < k
        || resampled_on_reject.len() < k
    {
        return Err("verify_stochastic_draft slice length mismatch".to_string());
    }
    let mut emitted = [0i32; NEMOCHONK_MTP_MAX_EMIT];
    let mut accepted = 0usize;
    while accepted < k {
        let q = (draft_probs[accepted] as f64).max(1e-12);
        let p = (target_probs_at_draft[accepted] as f64).max(0.0);
        let u = uniform_draws[accepted];
        if !u.is_finite() || !(0.0..1.0).contains(&u) {
            return Err(format!("invalid uniform draw {u} (expected [0, 1))"));
        }
        let accept_prob = (p / q).min(1.0);
        if u < accept_prob {
            emitted[accepted] = draft_tokens[accepted];
            accepted += 1;
        } else {
            let bonus = resampled_on_reject[accepted];
            emitted[accepted] = bonus;
            return Ok((accepted, bonus, emitted, accepted + 1));
        }
    }
    emitted[k] = bonus_token_if_all_accept;
    Ok((k, bonus_token_if_all_accept, emitted, k + 1))
}

pub struct NemoChonkMtpController {
    state: NemoChonkMtpState,
    max_draft: usize,
    proposals: u64,
    drafted_tokens: u64,
    accepted_tokens: u64,
    rejected_tokens: u64,
    bonus_tokens: u64,
    rollbacks: u64,
    suffix_fallback: Option<SuffixDrafter>,
}

impl NemoChonkMtpController {
    pub fn new(
        max_draft: usize,
        enable_suffix_fallback: bool,
        suffix_cfg: SuffixDraftConfig,
    ) -> Result<Self, String> {
        if max_draft == 0 || max_draft > NEMOCHONK_MTP_MAX_DEPTH {
            return Err(format!(
                "NemoChonkMtpController max_draft {max_draft} out of range 1..={NEMOCHONK_MTP_MAX_DEPTH}"
            ));
        }
        Ok(Self {
            state: NemoChonkMtpState::Idle,
            max_draft,
            proposals: 0,
            drafted_tokens: 0,
            accepted_tokens: 0,
            rejected_tokens: 0,
            bonus_tokens: 0,
            rollbacks: 0,
            suffix_fallback: if enable_suffix_fallback {
                Some(SuffixDrafter::new(suffix_cfg))
            } else {
                None
            },
        })
    }

    #[inline]
    pub const fn state(&self) -> NemoChonkMtpState {
        self.state
    }

    #[inline]
    pub const fn max_draft(&self) -> usize {
        self.max_draft
    }

    #[inline]
    pub const fn proposals(&self) -> u64 {
        self.proposals
    }

    #[inline]
    pub const fn drafted_tokens(&self) -> u64 {
        self.drafted_tokens
    }

    #[inline]
    pub const fn accepted_tokens(&self) -> u64 {
        self.accepted_tokens
    }

    #[inline]
    pub const fn rejected_tokens(&self) -> u64 {
        self.rejected_tokens
    }

    #[inline]
    pub const fn bonus_tokens(&self) -> u64 {
        self.bonus_tokens
    }

    #[inline]
    pub const fn rollbacks(&self) -> u64 {
        self.rollbacks
    }

    #[inline]
    pub fn acceptance_rate_pct(&self) -> f64 {
        if self.drafted_tokens == 0 {
            0.0
        } else {
            100.0 * (self.accepted_tokens as f64) / (self.drafted_tokens as f64)
        }
    }

    #[inline]
    pub fn mean_tokens_per_step(&self) -> f64 {
        if self.proposals == 0 {
            1.0
        } else {
            ((self.accepted_tokens + self.bonus_tokens) as f64) / (self.proposals as f64)
        }
    }

    pub fn begin_sequence(&mut self) {
        self.state = NemoChonkMtpState::Idle;
        if let Some(s) = &mut self.suffix_fallback {
            s.begin_sequence();
        }
    }

    pub fn push_context_token(&mut self, tok: i32) {
        if let Some(s) = &mut self.suffix_fallback {
            s.push_token(tok);
        }
    }

    pub fn draft_suffix_if_allowed(
        &mut self,
        context_tail: &[i32],
        anchor_tok: i32,
        temperature: f32,
        top_k: usize,
        deterministic: bool,
    ) -> SuffixDraftPlan {
        if deterministic || temperature <= 0.0 || top_k == 1 {
            return SuffixDraftPlan::default();
        }
        match &mut self.suffix_fallback {
            Some(s) => s.draft(context_tail, anchor_tok, self.max_draft, temperature, top_k),
            None => SuffixDraftPlan::default(),
        }
    }

    pub fn propose(
        &mut self,
        kv_pool: &mut PagedKvPool,
        trunk_seq: &mut SeqKvState,
        mtp_start_pos: usize,
        draft_slice: &[i32],
    ) -> Result<(), String> {
        if self.state != NemoChonkMtpState::Idle {
            return Err(format!(
                "NemoChonkMtpController::propose requires Idle state, got {:?}",
                self.state
            ));
        }
        let draft_len = draft_slice.len();
        if draft_len == 0 || draft_len > self.max_draft {
            return Err(format!(
                "NemoChonkMtpController::propose draft_len {draft_len} out of range 1..={}",
                self.max_draft
            ));
        }
        let start_pos = trunk_seq.seq_len;
        let _ = kv_pool.reserve_positions(trunk_seq, draft_len + 1)?;
        let mut draft_tokens = [0i32; NEMOCHONK_MTP_MAX_DEPTH];
        draft_tokens[..draft_len].copy_from_slice(draft_slice);
        self.state = NemoChonkMtpState::Pending {
            start_pos,
            mtp_start_pos,
            draft_tokens,
            draft_len,
        };
        self.proposals += 1;
        self.drafted_tokens += draft_len as u64;
        Ok(())
    }

    pub fn verify_and_commit_greedy(
        &mut self,
        kv_pool: &mut PagedKvPool,
        trunk_seq: &mut SeqKvState,
        target_argmax_tokens: &[i32],
    ) -> Result<MtpVerifyOutcome, String> {
        let NemoChonkMtpState::Pending {
            start_pos,
            mtp_start_pos,
            draft_tokens,
            draft_len,
        } = self.state
        else {
            return Err(
                "NemoChonkMtpController::verify_and_commit_greedy called in Idle state".to_string(),
            );
        };
        let (accepted, bonus_token, emitted_tokens, emitted_len) =
            verify_greedy_draft(&draft_tokens[..draft_len], target_argmax_tokens)?;
        self.finish_commit(
            kv_pool,
            trunk_seq,
            start_pos,
            mtp_start_pos,
            draft_len,
            accepted,
            bonus_token,
            emitted_tokens,
            emitted_len,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn verify_and_commit_stochastic(
        &mut self,
        kv_pool: &mut PagedKvPool,
        trunk_seq: &mut SeqKvState,
        draft_probs: &[f32],
        target_probs_at_draft: &[f32],
        uniform_draws: &[f64],
        resampled_on_reject: &[i32],
        bonus_token_if_all_accept: i32,
    ) -> Result<MtpVerifyOutcome, String> {
        let NemoChonkMtpState::Pending {
            start_pos,
            mtp_start_pos,
            draft_tokens,
            draft_len,
        } = self.state
        else {
            return Err(
                "NemoChonkMtpController::verify_and_commit_stochastic called in Idle state"
                    .to_string(),
            );
        };
        let (accepted, bonus_token, emitted_tokens, emitted_len) = verify_stochastic_draft(
            &draft_tokens[..draft_len],
            draft_probs,
            target_probs_at_draft,
            uniform_draws,
            resampled_on_reject,
            bonus_token_if_all_accept,
        )?;
        self.finish_commit(
            kv_pool,
            trunk_seq,
            start_pos,
            mtp_start_pos,
            draft_len,
            accepted,
            bonus_token,
            emitted_tokens,
            emitted_len,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_commit(
        &mut self,
        kv_pool: &mut PagedKvPool,
        trunk_seq: &mut SeqKvState,
        start_pos: usize,
        mtp_start_pos: usize,
        draft_len: usize,
        accepted: usize,
        bonus_token: i32,
        emitted_tokens: [i32; NEMOCHONK_MTP_MAX_EMIT],
        emitted_len: usize,
    ) -> Result<MtpVerifyOutcome, String> {
        let rejected = draft_len - accepted;
        let new_trunk_pos = start_pos + accepted + 1;
        let new_mtp_pos = mtp_start_pos + accepted + 1;
        if trunk_seq.seq_len < new_trunk_pos {
            return Err(format!(
                "NemoChonkMtpController trunk seq_len {} < new_trunk_pos {new_trunk_pos}",
                trunk_seq.seq_len
            ));
        }
        let needs_gdp_rollback = rejected > 0;
        if needs_gdp_rollback {
            kv_pool.rollback_seq(trunk_seq, new_trunk_pos);
            self.rollbacks += 1;
        }
        self.accepted_tokens += accepted as u64;
        self.rejected_tokens += rejected as u64;
        self.bonus_tokens += 1;
        self.state = NemoChonkMtpState::Idle;
        Ok(MtpVerifyOutcome {
            accepted_draft_count: accepted,
            rejected_draft_count: rejected,
            bonus_token,
            emitted_tokens,
            emitted_len,
            needs_gdp_rollback,
            new_trunk_pos,
            new_mtp_pos,
        })
    }

    pub fn abort_pending(
        &mut self,
        kv_pool: &mut PagedKvPool,
        trunk_seq: &mut SeqKvState,
    ) -> Result<usize, String> {
        let NemoChonkMtpState::Pending { start_pos, .. } = self.state else {
            return Err("NemoChonkMtpController::abort_pending called in Idle state".to_string());
        };
        if trunk_seq.seq_len < start_pos {
            return Err(format!(
                "NemoChonkMtpController::abort_pending trunk seq_len {} < start_pos {start_pos}",
                trunk_seq.seq_len
            ));
        }
        kv_pool.rollback_seq(trunk_seq, start_pos);
        self.rollbacks += 1;
        self.state = NemoChonkMtpState::Idle;
        Ok(start_pos)
    }

    pub fn reset(&mut self) {
        self.state = NemoChonkMtpState::Idle;
        if let Some(s) = &mut self.suffix_fallback {
            s.clear_session();
        }
    }

    pub fn verify_invariants(&self) -> Result<(), String> {
        if self.max_draft == 0 || self.max_draft > NEMOCHONK_MTP_MAX_DEPTH {
            return Err("invalid max_draft".to_string());
        }
        if self.accepted_tokens + self.rejected_tokens > self.drafted_tokens {
            return Err("MTP accepted + rejected exceeds drafted_tokens".to_string());
        }
        if self.drafted_tokens > self.proposals.saturating_mul(self.max_draft as u64) {
            return Err("MTP drafted_tokens exceeds proposals * max_draft".to_string());
        }
        if self.bonus_tokens > self.proposals {
            return Err("MTP bonus_tokens exceeds proposals".to_string());
        }
        if self.rollbacks > self.proposals {
            return Err("MTP rollbacks exceed proposals".to_string());
        }
        if let NemoChonkMtpState::Pending { draft_len, .. } = self.state {
            if draft_len == 0 || draft_len > self.max_draft {
                return Err("invalid pending draft_len".to_string());
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdaptiveMtpMode {
    Disabled,
    Active { depth: usize },
    Cooldown { remaining_steps: usize },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveMtpConfig {
    pub enabled: bool,
    pub max_depth: usize,
    pub high_entropy_nats: f32,
    pub wake_entropy_nats: f32,
    pub cooldown_steps: usize,
    pub wake_streak_required: usize,
    pub min_roi_accept_rate: f32,
    pub stepdown_accept_rate: f32,
    pub stepup_accept_rate: f32,
    pub ema_alpha: f32,
}

impl Default for AdaptiveMtpConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_depth: NEMOCHONK_MTP_MAX_DEPTH,
            high_entropy_nats: 1.45,
            wake_entropy_nats: 0.70,
            cooldown_steps: 12,
            wake_streak_required: 2,
            min_roi_accept_rate: 0.24,
            stepdown_accept_rate: 0.36,
            stepup_accept_rate: 0.52,
            ema_alpha: 0.30,
        }
    }
}

impl AdaptiveMtpConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_depth > NEMOCHONK_MTP_MAX_DEPTH {
            return Err(format!(
                "AdaptiveMtpConfig max_depth {} > {NEMOCHONK_MTP_MAX_DEPTH}",
                self.max_depth
            ));
        }
        if !self.high_entropy_nats.is_finite()
            || !self.wake_entropy_nats.is_finite()
            || self.wake_entropy_nats < 0.0
            || self.wake_entropy_nats > self.high_entropy_nats
        {
            return Err("AdaptiveMtpConfig invalid entropy thresholds".to_string());
        }
        if self.cooldown_steps == 0 || self.cooldown_steps > 256 {
            return Err("AdaptiveMtpConfig cooldown_steps must be in 1..=256".to_string());
        }
        if self.wake_streak_required == 0 || self.wake_streak_required > 64 {
            return Err("AdaptiveMtpConfig wake_streak_required must be in 1..=64".to_string());
        }
        if !self.min_roi_accept_rate.is_finite()
            || !self.stepdown_accept_rate.is_finite()
            || !self.stepup_accept_rate.is_finite()
            || self.min_roi_accept_rate < 0.0
            || self.min_roi_accept_rate > self.stepdown_accept_rate
            || self.stepdown_accept_rate > self.stepup_accept_rate
            || self.stepup_accept_rate > 1.0
        {
            return Err("AdaptiveMtpConfig invalid acceptance thresholds".to_string());
        }
        if !self.ema_alpha.is_finite() || self.ema_alpha <= 0.0 || self.ema_alpha > 1.0 {
            return Err("AdaptiveMtpConfig ema_alpha must be in (0, 1]".to_string());
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct NemoChonkAdaptiveMtpGate {
    cfg: AdaptiveMtpConfig,
    mode: AdaptiveMtpMode,
    ema_entropy: f32,
    entropy_observed: bool,
    ema_accept_rate: f32,
    accept_observed: bool,
    steps_at_depth: usize,
    low_entropy_streak: usize,
    cooldown_entries: u64,
    depth_adjustments: u64,
}

impl NemoChonkAdaptiveMtpGate {
    pub fn new(cfg: AdaptiveMtpConfig) -> Result<Self, String> {
        cfg.validate()?;
        let mode = if cfg.max_depth == 0 {
            AdaptiveMtpMode::Disabled
        } else {
            AdaptiveMtpMode::Active {
                depth: cfg.max_depth,
            }
        };
        Ok(Self {
            cfg,
            mode,
            ema_entropy: 0.0,
            entropy_observed: false,
            ema_accept_rate: 0.5,
            accept_observed: false,
            steps_at_depth: 0,
            low_entropy_streak: 0,
            cooldown_entries: 0,
            depth_adjustments: 0,
        })
    }

    #[inline]
    pub const fn mode(&self) -> AdaptiveMtpMode {
        self.mode
    }

    #[inline]
    pub const fn config(&self) -> AdaptiveMtpConfig {
        self.cfg
    }

    #[inline]
    pub const fn ema_entropy(&self) -> f32 {
        self.ema_entropy
    }

    #[inline]
    pub const fn ema_accept_rate(&self) -> f32 {
        self.ema_accept_rate
    }

    #[inline]
    pub const fn cooldown_entries(&self) -> u64 {
        self.cooldown_entries
    }

    #[inline]
    pub const fn depth_adjustments(&self) -> u64 {
        self.depth_adjustments
    }

    pub fn reset(&mut self) {
        self.mode = if self.cfg.max_depth == 0 {
            AdaptiveMtpMode::Disabled
        } else {
            AdaptiveMtpMode::Active {
                depth: self.cfg.max_depth,
            }
        };
        self.ema_entropy = 0.0;
        self.entropy_observed = false;
        self.ema_accept_rate = 0.5;
        self.accept_observed = false;
        self.steps_at_depth = 0;
        self.low_entropy_streak = 0;
    }

    #[inline]
    pub fn recommended_depth(&self, requested_max: usize, deterministic: bool) -> usize {
        let cap = requested_max.min(self.cfg.max_depth);
        if cap == 0 {
            return 0;
        }
        if !self.cfg.enabled || deterministic {
            return cap;
        }
        match self.mode {
            AdaptiveMtpMode::Disabled | AdaptiveMtpMode::Cooldown { .. } => 0,
            AdaptiveMtpMode::Active { depth } => depth.min(cap),
        }
    }

    fn update_entropy(&mut self, entropy_nats: f32) {
        if !entropy_nats.is_finite() || entropy_nats < 0.0 {
            return;
        }
        let h = entropy_nats.min(16.0);
        if !self.entropy_observed {
            self.ema_entropy = h;
            self.entropy_observed = true;
        } else {
            let a = self.cfg.ema_alpha;
            self.ema_entropy = (1.0 - a) * self.ema_entropy + a * h;
        }
        if h <= self.cfg.wake_entropy_nats && self.ema_entropy <= self.cfg.high_entropy_nats * 0.70 {
            self.low_entropy_streak = self.low_entropy_streak.saturating_add(1);
        } else {
            self.low_entropy_streak = 0;
        }
    }

    pub fn observe_decode_entropy(&mut self, entropy_nats: f32) {
        if !self.cfg.enabled || self.cfg.max_depth == 0 {
            return;
        }
        self.update_entropy(entropy_nats);
        if let AdaptiveMtpMode::Cooldown { remaining_steps } = self.mode {
            if self.low_entropy_streak >= self.cfg.wake_streak_required || remaining_steps <= 1 {
                let wake_depth = if self.low_entropy_streak >= self.cfg.wake_streak_required {
                    self.cfg.max_depth.min(2).max(1)
                } else {
                    1
                };
                self.mode = AdaptiveMtpMode::Active { depth: wake_depth };
                self.steps_at_depth = 0;
                self.low_entropy_streak = 0;
                self.accept_observed = false;
                self.depth_adjustments = self.depth_adjustments.saturating_add(1);
            } else {
                self.mode = AdaptiveMtpMode::Cooldown {
                    remaining_steps: remaining_steps - 1,
                };
            }
        }
    }

    pub fn observe_spec_outcome(&mut self, drafted: usize, accepted: usize, entropy_nats: f32) {
        if !self.cfg.enabled || self.cfg.max_depth == 0 || drafted == 0 {
            return;
        }
        self.update_entropy(entropy_nats);
        let rate = ((accepted.min(drafted)) as f32) / (drafted as f32);
        if !self.accept_observed {
            self.ema_accept_rate = rate;
            self.accept_observed = true;
        } else {
            let a = self.cfg.ema_alpha;
            self.ema_accept_rate = (1.0 - a) * self.ema_accept_rate + a * rate;
        }
        let AdaptiveMtpMode::Active { depth } = self.mode else {
            return;
        };
        self.steps_at_depth = self.steps_at_depth.saturating_add(1);

        let high_ent_trip =
            self.entropy_observed && self.ema_entropy > self.cfg.high_entropy_nats && self.steps_at_depth >= 2;
        let low_roi_trip =
            self.steps_at_depth >= 4 && self.ema_accept_rate < self.cfg.min_roi_accept_rate;

        if high_ent_trip || low_roi_trip {
            self.mode = AdaptiveMtpMode::Cooldown {
                remaining_steps: self.cfg.cooldown_steps,
            };
            self.steps_at_depth = 0;
            self.low_entropy_streak = 0;
            self.cooldown_entries = self.cooldown_entries.saturating_add(1);
            return;
        }

        if depth > 1 && self.steps_at_depth >= 3 && self.ema_accept_rate < self.cfg.stepdown_accept_rate {
            self.mode = AdaptiveMtpMode::Active { depth: depth - 1 };
            self.steps_at_depth = 0;
            self.depth_adjustments = self.depth_adjustments.saturating_add(1);
        } else if depth < self.cfg.max_depth
            && self.steps_at_depth >= 2
            && self.ema_accept_rate >= self.cfg.stepup_accept_rate
            && (!self.entropy_observed || self.ema_entropy <= self.cfg.high_entropy_nats * 0.75)
        {
            self.mode = AdaptiveMtpMode::Active { depth: depth + 1 };
            self.steps_at_depth = 0;
            self.depth_adjustments = self.depth_adjustments.saturating_add(1);
        }
    }

    pub fn verify_invariants(&self) -> Result<(), String> {
        self.cfg.validate()?;
        if !self.ema_entropy.is_finite() || self.ema_entropy < 0.0 {
            return Err("invalid ema_entropy".to_string());
        }
        if !self.ema_accept_rate.is_finite()
            || !(0.0..=1.0).contains(&self.ema_accept_rate)
        {
            return Err("invalid ema_accept_rate".to_string());
        }
        match self.mode {
            AdaptiveMtpMode::Disabled => {
                if self.cfg.max_depth != 0 {
                    return Err("Disabled mode with nonzero max_depth".to_string());
                }
            }
            AdaptiveMtpMode::Active { depth } => {
                if depth == 0 || depth > self.cfg.max_depth {
                    return Err(format!(
                        "Active depth {depth} out of 1..={}",
                        self.cfg.max_depth
                    ));
                }
            }
            AdaptiveMtpMode::Cooldown { remaining_steps } => {
                if remaining_steps == 0 || remaining_steps > self.cfg.cooldown_steps {
                    return Err(format!(
                        "Cooldown remaining_steps {remaining_steps} out of 1..={}",
                        self.cfg.cooldown_steps
                    ));
                }
            }
        }
        Ok(())
    }
}
