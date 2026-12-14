use ti_moe::dax_throttle::{DaxStepDecision, DaxThrottleMode};
use ti_moe::suffix::{SuffixDraftConfig, SuffixDraftPlan, SuffixDrafter};
use ti_sched::{LiveVerifyCostTracker, VERIFY_COST_MAX_M};

use crate::kda::KdaModelSnapshot;

pub const GLM53_744B_T1_PRIOR_MS: f32 = 500.0;
pub const GLM53_744B_MTP_DRAFT_PRIOR_MS: f32 = 30.0;
pub const GLM53_744B_VERIFY_PRIOR_RATIOS: [f32; VERIFY_COST_MAX_M + 1] =
    [0.0, 1.0, 1.55, 1.98, 2.35, 2.70, 3.05, 3.40, 3.75];
pub const GLM53_MAX_MTP_K: usize = 3;
pub const GLM53_MAX_SUFFIX_K: usize = 7;
pub const GLM53_GREEDY_MTP_K2_MIN_CONF: f32 = 0.70;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Glm53DraftSource {
    None,
    Suffix,
    Mtp,
    HybridSuffixMtp,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Glm53SpecConfig {
    pub enable_suffix: bool,
    pub enable_mtp: bool,
    pub max_mtp_k: usize,
    pub max_suffix_k: usize,
    pub min_speedup: f32,
    pub max_cold_experts_per_verify: usize,
    pub mtp_index_share: bool,
}

impl Default for Glm53SpecConfig {
    fn default() -> Self {
        Self {
            enable_suffix: true,
            enable_mtp: true,
            max_mtp_k: 2,
            max_suffix_k: 4,
            min_speedup: 1.04,
            max_cold_experts_per_verify: 14,
            mtp_index_share: true,
        }
    }
}

impl Glm53SpecConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_mtp_k > GLM53_MAX_MTP_K {
            return Err(format!(
                "Glm53SpecConfig max_mtp_k {} > {GLM53_MAX_MTP_K}",
                self.max_mtp_k
            ));
        }
        if self.max_suffix_k > GLM53_MAX_SUFFIX_K {
            return Err(format!(
                "Glm53SpecConfig max_suffix_k {} > {GLM53_MAX_SUFFIX_K}",
                self.max_suffix_k
            ));
        }
        if !self.min_speedup.is_finite() || self.min_speedup < 1.0 {
            return Err(format!(
                "Glm53SpecConfig min_speedup {} must be finite >= 1.0",
                self.min_speedup
            ));
        }
        if self.max_cold_experts_per_verify == 0 {
            return Err("Glm53SpecConfig max_cold_experts_per_verify must be > 0".to_string());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecVerifyPhase {
    Idle,
    PendingVerify {
        start_pos: usize,
        drafted_len: usize,
        source: Glm53DraftSource,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Glm53SpecDecision {
    pub draft_tokens: Vec<i32>,
    pub draft_confs: Vec<f32>,
    pub source: Glm53DraftSource,
    pub clamped_by_thermal: bool,
    pub clamped_by_cold_union: bool,
    pub expected_speedup: f32,
}

impl Default for Glm53SpecDecision {
    fn default() -> Self {
        Self {
            draft_tokens: Vec::new(),
            draft_confs: Vec::new(),
            source: Glm53DraftSource::None,
            clamped_by_thermal: false,
            clamped_by_cold_union: false,
            expected_speedup: 1.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Glm53KvRollbackSnapshot {
    pub seq_len: usize,
    pub kda_snapshot: Option<KdaModelSnapshot>,
    pub indexer_full_lens: Vec<usize>,
    pub last_full_indices: Vec<Vec<usize>>,
}

pub struct Glm53SpecGovernor {
    cfg: Glm53SpecConfig,
    suffix_cfg: SuffixDraftConfig,
    suffix_history: Vec<i32>,
    phase: SpecVerifyPhase,
    suffix: Option<SuffixDrafter>,
    cost_tracker: LiveVerifyCostTracker,
    conf_cal: f32,
    seq_conf_cal: f32,
    seq_verify_obs: u32,
    seq_skip_countdown: u8,
    proposals: u64,
    drafted_tokens: u64,
    accepted_tokens: u64,
    rejected_tokens: u64,
    rollbacks: u64,
    thermal_clamps: u64,
    cold_union_clamps: u64,
}

impl Clone for Glm53SpecGovernor {
    fn clone(&self) -> Self {
        let suffix = if self.suffix.is_some() {
            let mut s = SuffixDrafter::new(self.suffix_cfg.clone());
            if !self.suffix_history.is_empty() {
                s.extend_tokens(&self.suffix_history);
            }
            Some(s)
        } else {
            None
        };
        Self {
            cfg: self.cfg,
            suffix_cfg: self.suffix_cfg.clone(),
            suffix_history: self.suffix_history.clone(),
            phase: self.phase,
            suffix,
            cost_tracker: self.cost_tracker.clone(),
            conf_cal: self.conf_cal,
            seq_conf_cal: self.seq_conf_cal,
            seq_verify_obs: self.seq_verify_obs,
            seq_skip_countdown: self.seq_skip_countdown,
            proposals: self.proposals,
            drafted_tokens: self.drafted_tokens,
            accepted_tokens: self.accepted_tokens,
            rejected_tokens: self.rejected_tokens,
            rollbacks: self.rollbacks,
            thermal_clamps: self.thermal_clamps,
            cold_union_clamps: self.cold_union_clamps,
        }
    }
}

impl core::fmt::Debug for Glm53SpecGovernor {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Glm53SpecGovernor")
            .field("cfg", &self.cfg)
            .field("phase", &self.phase)
            .field("suffix_enabled", &self.suffix.is_some())
            .field("proposals", &self.proposals)
            .field("drafted_tokens", &self.drafted_tokens)
            .field("accepted_tokens", &self.accepted_tokens)
            .field("rejected_tokens", &self.rejected_tokens)
            .field("rollbacks", &self.rollbacks)
            .finish()
    }
}

impl Glm53SpecGovernor {
    pub fn new(cfg: Glm53SpecConfig, suffix_cfg: SuffixDraftConfig) -> Result<Self, String> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            suffix_cfg: suffix_cfg.clone(),
            suffix_history: Vec::new(),
            phase: SpecVerifyPhase::Idle,
            suffix: if cfg.enable_suffix {
                Some(SuffixDrafter::new(suffix_cfg))
            } else {
                None
            },
            cost_tracker: LiveVerifyCostTracker::new(
                GLM53_744B_T1_PRIOR_MS,
                GLM53_744B_VERIFY_PRIOR_RATIOS,
                GLM53_744B_MTP_DRAFT_PRIOR_MS,
            ),
            conf_cal: 1.0,
            seq_conf_cal: 1.0,
            seq_verify_obs: 0,
            seq_skip_countdown: 0,
            proposals: 0,
            drafted_tokens: 0,
            accepted_tokens: 0,
            rejected_tokens: 0,
            rollbacks: 0,
            thermal_clamps: 0,
            cold_union_clamps: 0,
        })
    }

    #[inline]
    pub const fn config(&self) -> Glm53SpecConfig {
        self.cfg
    }

    #[inline]
    pub const fn phase(&self) -> SpecVerifyPhase {
        self.phase
    }

    #[inline]
    pub fn cost_tracker(&self) -> &LiveVerifyCostTracker {
        &self.cost_tracker
    }

    #[inline]
    pub fn restore_cost_tracker(&mut self, tracker: &LiveVerifyCostTracker) {
        self.cost_tracker = tracker.clone();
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
    pub const fn rollbacks(&self) -> u64 {
        self.rollbacks
    }

    #[inline]
    pub const fn thermal_clamps(&self) -> u64 {
        self.thermal_clamps
    }

    #[inline]
    pub const fn cold_union_clamps(&self) -> u64 {
        self.cold_union_clamps
    }

    pub fn begin_sequence(&mut self) {
        let _ = self.abort_verify();
        self.phase = SpecVerifyPhase::Idle;
        self.seq_conf_cal = 1.0;
        self.seq_verify_obs = 0;
        self.seq_skip_countdown = 0;
        self.suffix_history.clear();
        if let Some(s) = &mut self.suffix {
            s.begin_sequence();
        }
    }

    pub fn push_context_token(&mut self, tok: i32) {
        if self.suffix_history.len() >= 4096 {
            self.suffix_history.drain(0..2048);
        }
        self.suffix_history.push(tok);
        if let Some(s) = &mut self.suffix {
            s.push_token(tok);
        }
    }

    pub fn draft_suffix(
        &mut self,
        context_tail: &[i32],
        anchor_tok: i32,
        temperature: f32,
        top_k: usize,
    ) -> SuffixDraftPlan {
        if !self.cfg.enable_suffix || self.cfg.max_suffix_k == 0 {
            return SuffixDraftPlan::default();
        }
        match &mut self.suffix {
            Some(s) => s.draft(
                context_tail,
                anchor_tok,
                self.cfg.max_suffix_k,
                temperature,
                top_k,
            ),
            None => SuffixDraftPlan::default(),
        }
    }

    pub fn plan_draft(
        &mut self,
        suffix_plan: &SuffixDraftPlan,
        mtp_tokens: &[i32],
        mtp_confs: &[f32],
        est_cold_union_per_k: &[usize],
        dax_decision: DaxStepDecision,
    ) -> Glm53SpecDecision {
        if dax_decision.mode == DaxThrottleMode::ThermalHalt {
            self.thermal_clamps = self.thermal_clamps.saturating_add(1);
            return Glm53SpecDecision {
                clamped_by_thermal: true,
                ..Glm53SpecDecision::default()
            };
        }

        let thermal_k_cap = match dax_decision.mode {
            DaxThrottleMode::Nominal => GLM53_MAX_SUFFIX_K,
            DaxThrottleMode::BandwidthPaced => 2,
            DaxThrottleMode::ThermalThrottled => 1,
            DaxThrottleMode::ThermalHalt => 0,
        };

        let mut cand_tokens = Vec::new();
        let mut cand_confs = Vec::new();
        let mut source = Glm53DraftSource::None;

        if self.cfg.enable_mtp && !mtp_tokens.is_empty() {
            let take_m = mtp_tokens
                .len()
                .min(mtp_confs.len())
                .min(self.cfg.max_mtp_k);
            if self.cfg.enable_suffix
                && suffix_plan.tokens.len() > take_m
                && take_m > 0
                && suffix_plan.tokens[..take_m]
                    .iter()
                    .zip(mtp_tokens[..take_m].iter())
                    .all(|(st, &mt)| st.token_id == mt)
            {
                let take_s = suffix_plan.tokens.len().min(self.cfg.max_suffix_k);
                for (i, t) in suffix_plan.tokens[..take_s].iter().enumerate() {
                    cand_tokens.push(t.token_id);
                    let conf = if i < take_m {
                        t.p_hat.max(mtp_confs[i])
                    } else {
                        t.p_hat
                    };
                    cand_confs.push(conf);
                }
                source = Glm53DraftSource::HybridSuffixMtp;
            } else if take_m > 0 {
                cand_tokens.extend_from_slice(&mtp_tokens[..take_m]);
                cand_confs.extend_from_slice(&mtp_confs[..take_m]);
                source = Glm53DraftSource::Mtp;
            }
        } else if self.cfg.enable_suffix && !suffix_plan.tokens.is_empty() {
            let take_s = suffix_plan.tokens.len().min(self.cfg.max_suffix_k);
            for t in &suffix_plan.tokens[..take_s] {
                cand_tokens.push(t.token_id);
                cand_confs.push(t.p_hat);
            }
            if take_s > 0 {
                source = Glm53DraftSource::Suffix;
            }
        }

        if cand_tokens.is_empty() {
            return Glm53SpecDecision::default();
        }

        let mut clamped_by_thermal = false;
        let mut clamped_by_cold_union = false;
        let mut max_k = cand_tokens.len().min(VERIFY_COST_MAX_M - 1);

        if max_k > thermal_k_cap {
            max_k = thermal_k_cap;
            clamped_by_thermal = true;
            self.thermal_clamps = self.thermal_clamps.saturating_add(1);
        }

        let cold_cap = self
            .cfg
            .max_cold_experts_per_verify
            .min((dax_decision.allowed_cold_experts as usize).saturating_mul(2).max(1));
        while max_k > 0 {
            let est_cold = est_cold_union_per_k.get(max_k).copied().unwrap_or(0);
            if est_cold <= cold_cap {
                break;
            }
            max_k -= 1;
            clamped_by_cold_union = true;
        }
        if clamped_by_cold_union {
            self.cold_union_clamps = self.cold_union_clamps.saturating_add(1);
        }

        if max_k == 0 {
            return Glm53SpecDecision {
                clamped_by_thermal,
                clamped_by_cold_union,
                ..Glm53SpecDecision::default()
            };
        }

        let t1 = self.cost_tracker.cost_ms(1);
        let draft_overhead = if source == Glm53DraftSource::Suffix {
            0.0
        } else {
            self.cost_tracker.draft_ms_ema
        };

        let mut best_k = 0usize;
        let mut best_speedup = 1.0f32;
        for k in 1..=max_k {
            let etok = LiveVerifyCostTracker::expected_tokens(&cand_confs, self.conf_cal, k);
            let verify_ms = self.cost_tracker.cost_ms(k + 1) + draft_overhead * (k as f32);
            let speedup = (etok * t1) / verify_ms.max(0.1);
            if speedup >= self.cfg.min_speedup && speedup > best_speedup {
                best_speedup = speedup;
                best_k = k;
            }
        }

        if best_k == 0 {
            return Glm53SpecDecision {
                clamped_by_thermal,
                clamped_by_cold_union,
                expected_speedup: 1.0,
                ..Glm53SpecDecision::default()
            };
        }

        cand_tokens.truncate(best_k);
        cand_confs.truncate(best_k);
        Glm53SpecDecision {
            draft_tokens: cand_tokens,
            draft_confs: cand_confs,
            source,
            clamped_by_thermal,
            clamped_by_cold_union,
            expected_speedup: best_speedup,
        }
    }

    pub fn plan_draft_greedy(
        &mut self,
        mtp_tokens: &[i32],
        mtp_confs: &[f32],
        dax_decision: DaxStepDecision,
    ) -> Glm53SpecDecision {
        if dax_decision.mode == DaxThrottleMode::ThermalHalt {
            self.thermal_clamps = self.thermal_clamps.saturating_add(1);
            return Glm53SpecDecision {
                clamped_by_thermal: true,
                ..Glm53SpecDecision::default()
            };
        }
        if !self.cfg.enable_mtp || mtp_tokens.is_empty() || self.cfg.max_mtp_k == 0 {
            return Glm53SpecDecision::default();
        }
        let mut clamped_by_thermal = false;
        let mut max_k = mtp_tokens
            .len()
            .min(mtp_confs.len())
            .min(self.cfg.max_mtp_k)
            .min(VERIFY_COST_MAX_M - 1);
        if dax_decision.mode == DaxThrottleMode::ThermalThrottled && max_k > 1 {
            max_k = 1;
            clamped_by_thermal = true;
            self.thermal_clamps = self.thermal_clamps.saturating_add(1);
        }
        if max_k >= 2 && mtp_confs.get(1).copied().unwrap_or(0.0) < GLM53_GREEDY_MTP_K2_MIN_CONF {
            max_k = 1;
        }
        if max_k == 0 {
            return Glm53SpecDecision {
                clamped_by_thermal,
                ..Glm53SpecDecision::default()
            };
        }
        let t1 = GLM53_744B_T1_PRIOR_MS;
        let mut best_k = 0usize;
        let mut best_speedup = 1.0f32;
        for k in 1..=max_k {
            let etok = LiveVerifyCostTracker::expected_tokens(mtp_confs, 1.0, k);
            let verify_ms = t1 * GLM53_744B_VERIFY_PRIOR_RATIOS[k + 1]
                + GLM53_744B_MTP_DRAFT_PRIOR_MS * (k as f32);
            let speedup = (etok * t1) / verify_ms.max(0.1);
            if speedup >= self.cfg.min_speedup && speedup > best_speedup {
                best_speedup = speedup;
                best_k = k;
            }
        }
        if best_k == 0 {
            return Glm53SpecDecision {
                clamped_by_thermal,
                expected_speedup: 1.0,
                ..Glm53SpecDecision::default()
            };
        }
        Glm53SpecDecision {
            draft_tokens: mtp_tokens[..best_k].to_vec(),
            draft_confs: mtp_confs[..best_k].to_vec(),
            source: Glm53DraftSource::Mtp,
            clamped_by_thermal,
            clamped_by_cold_union: false,
            expected_speedup: best_speedup,
        }
    }

    pub fn should_skip_greedy_draft_live(&mut self, dax_decision: DaxStepDecision) -> bool {
        if dax_decision.mode == DaxThrottleMode::ThermalHalt
            || !self.cfg.enable_mtp
            || self.cfg.max_mtp_k == 0
        {
            return true;
        }
        if self.seq_verify_obs == 0 {
            return false;
        }
        let max_k = if dax_decision.mode == DaxThrottleMode::ThermalThrottled {
            self.cfg.max_mtp_k.min(1)
        } else {
            self.cfg.max_mtp_k.min(VERIFY_COST_MAX_M - 1)
        };
        let t1 = self.cost_tracker.cost_ms(1).max(0.1);
        let draft_ms = self.cost_tracker.draft_ms_ema.max(0.0);
        let cal = self.seq_conf_cal.clamp(0.15, 1.15);
        let optimistic = [0.98f32; GLM53_MAX_MTP_K];
        let mut viable = false;
        for k in 1..=max_k.min(optimistic.len()) {
            let etok = LiveVerifyCostTracker::expected_tokens(&optimistic, cal, k);
            let verify_ms = self.cost_tracker.cost_ms(k + 1) + draft_ms * (k as f32);
            let speedup = (etok * t1) / verify_ms.max(0.1);
            if speedup >= self.cfg.min_speedup {
                viable = true;
                break;
            }
        }
        if viable {
            self.seq_skip_countdown = 0;
            return false;
        }
        if self.seq_skip_countdown > 0 {
            self.seq_skip_countdown -= 1;
            return true;
        }
        self.seq_conf_cal = (self.seq_conf_cal + 0.25).min(1.0);
        self.seq_skip_countdown = 7;
        false
    }

    pub fn plan_draft_greedy_live(
        &mut self,
        mtp_tokens: &[i32],
        mtp_confs: &[f32],
        dax_decision: DaxStepDecision,
    ) -> Glm53SpecDecision {
        if dax_decision.mode == DaxThrottleMode::ThermalHalt {
            self.thermal_clamps = self.thermal_clamps.saturating_add(1);
            return Glm53SpecDecision {
                clamped_by_thermal: true,
                ..Glm53SpecDecision::default()
            };
        }
        if !self.cfg.enable_mtp || mtp_tokens.is_empty() || self.cfg.max_mtp_k == 0 {
            return Glm53SpecDecision::default();
        }
        let mut clamped_by_thermal = false;
        let mut max_k = mtp_tokens
            .len()
            .min(mtp_confs.len())
            .min(self.cfg.max_mtp_k)
            .min(VERIFY_COST_MAX_M - 1);
        if dax_decision.mode == DaxThrottleMode::ThermalThrottled && max_k > 1 {
            max_k = 1;
            clamped_by_thermal = true;
            self.thermal_clamps = self.thermal_clamps.saturating_add(1);
        }
        if max_k >= 2 && mtp_confs.get(1).copied().unwrap_or(0.0) < GLM53_GREEDY_MTP_K2_MIN_CONF {
            max_k = 1;
        }
        if max_k == 0 {
            return Glm53SpecDecision {
                clamped_by_thermal,
                ..Glm53SpecDecision::default()
            };
        }
        let t1 = self.cost_tracker.cost_ms(1).max(0.1);
        let draft_ms = self.cost_tracker.draft_ms_ema.max(0.0);
        let cal = if self.seq_verify_obs == 0 {
            1.0f32
        } else {
            self.seq_conf_cal.clamp(0.15, 1.15)
        };
        let mut best_k = 0usize;
        let mut best_speedup = 1.0f32;
        for k in 1..=max_k {
            let etok = LiveVerifyCostTracker::expected_tokens(mtp_confs, cal, k);
            let verify_ms = self.cost_tracker.cost_ms(k + 1) + draft_ms * (k as f32);
            let speedup = (etok * t1) / verify_ms.max(0.1);
            if speedup >= self.cfg.min_speedup && speedup > best_speedup {
                best_speedup = speedup;
                best_k = k;
            }
        }
        if best_k == 0 {
            return Glm53SpecDecision {
                clamped_by_thermal,
                expected_speedup: 1.0,
                ..Glm53SpecDecision::default()
            };
        }
        Glm53SpecDecision {
            draft_tokens: mtp_tokens[..best_k].to_vec(),
            draft_confs: mtp_confs[..best_k].to_vec(),
            source: Glm53DraftSource::Mtp,
            clamped_by_thermal,
            clamped_by_cold_union: false,
            expected_speedup: best_speedup,
        }
    }

    pub fn begin_verify(
        &mut self,
        start_pos: usize,
        drafted_len: usize,
        source: Glm53DraftSource,
    ) -> Result<(), String> {
        if !matches!(self.phase, SpecVerifyPhase::Idle) {
            return Err(format!(
                "Glm53SpecGovernor begin_verify called while already {:?}",
                self.phase
            ));
        }
        if drafted_len == 0 || drafted_len > GLM53_MAX_SUFFIX_K {
            return Err(format!(
                "Glm53SpecGovernor drafted_len {drafted_len} out of range 1..={GLM53_MAX_SUFFIX_K}"
            ));
        }
        self.phase = SpecVerifyPhase::PendingVerify {
            start_pos,
            drafted_len,
            source,
        };
        self.proposals = self.proposals.saturating_add(1);
        self.drafted_tokens = self.drafted_tokens.saturating_add(drafted_len as u64);
        Ok(())
    }

    pub fn commit_verify(
        &mut self,
        accepted: usize,
        elapsed_ms: f32,
        proposed_p_hats: &[f32],
    ) -> Result<usize, String> {
        let SpecVerifyPhase::PendingVerify {
            start_pos,
            drafted_len,
            source,
        } = self.phase
        else {
            return Err("Glm53SpecGovernor commit_verify called while Idle".to_string());
        };
        if accepted > drafted_len {
            return Err(format!(
                "Glm53SpecGovernor accepted {accepted} > drafted_len {drafted_len}"
            ));
        }
        let rejected = drafted_len - accepted;
        self.accepted_tokens = self.accepted_tokens.saturating_add(accepted as u64);
        self.rejected_tokens = self.rejected_tokens.saturating_add(rejected as u64);
        if rejected > 0 {
            self.rollbacks = self.rollbacks.saturating_add(1);
        }
        self.cost_tracker.observe_verify_ms(drafted_len + 1, elapsed_ms);
        let pred_acc = LiveVerifyCostTracker::expected_tokens(proposed_p_hats, 1.0, drafted_len) - 1.0;
        let obs_ratio = if pred_acc > 0.05 {
            ((accepted as f32) / pred_acc).clamp(0.15, 1.15)
        } else {
            (accepted as f32 / (drafted_len.max(1) as f32)).clamp(0.15, 1.15)
        };
        self.conf_cal = (0.70 * self.conf_cal + 0.30 * obs_ratio).clamp(0.15, 1.15);
        let seq_alpha = if self.seq_verify_obs < 2 { 0.50 } else { 0.35 };
        self.seq_conf_cal =
            ((1.0 - seq_alpha) * self.seq_conf_cal + seq_alpha * obs_ratio).clamp(0.15, 1.15);
        self.seq_verify_obs = self.seq_verify_obs.saturating_add(1);
        if accepted > 0 {
            self.seq_skip_countdown = 0;
        } else if self.seq_skip_countdown == 0 {
            self.seq_skip_countdown = 7;
        }
        if matches!(
            source,
            Glm53DraftSource::Suffix | Glm53DraftSource::HybridSuffixMtp
        ) {
            if let Some(s) = &mut self.suffix {
                s.record_verification_outcome(proposed_p_hats, accepted, Some(elapsed_ms));
            }
        }
        let target_len = start_pos.saturating_add(1).saturating_add(accepted);
        self.phase = SpecVerifyPhase::Idle;
        Ok(target_len)
    }

    pub fn abort_verify(&mut self) -> Result<usize, String> {
        let SpecVerifyPhase::PendingVerify {
            start_pos,
            drafted_len,
            ..
        } = self.phase
        else {
            return Err("Glm53SpecGovernor abort_verify called while Idle".to_string());
        };
        self.rejected_tokens = self.rejected_tokens.saturating_add(drafted_len as u64);
        self.rollbacks = self.rollbacks.saturating_add(1);
        self.phase = SpecVerifyPhase::Idle;
        Ok(start_pos)
    }

    pub fn observe_t1_ms(&mut self, elapsed_ms: f32) {
        self.cost_tracker.observe_verify_ms(1, elapsed_ms);
    }

    pub fn observe_draft_ms(&mut self, elapsed_ms: f32) {
        self.cost_tracker.observe_draft_ms(elapsed_ms);
    }

    pub fn verify_invariants(&self) -> Result<(), String> {
        self.cfg.validate()?;
        let pending = match self.phase {
            SpecVerifyPhase::Idle => 0u64,
            SpecVerifyPhase::PendingVerify { drafted_len, .. } => drafted_len as u64,
        };
        let accounted = self
            .accepted_tokens
            .saturating_add(self.rejected_tokens)
            .saturating_add(pending);
        if accounted != self.drafted_tokens {
            return Err(format!(
                "Glm53SpecGovernor token conservation violation: acc({}) + rej({}) + pend({}) != drafted({})",
                self.accepted_tokens, self.rejected_tokens, pending, self.drafted_tokens
            ));
        }
        if self.rollbacks > self.proposals {
            return Err(format!(
                "Glm53SpecGovernor rollbacks {} > proposals {}",
                self.rollbacks, self.proposals
            ));
        }
        Ok(())
    }
}
