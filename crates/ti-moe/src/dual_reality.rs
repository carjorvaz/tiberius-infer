pub const DUAL_REALITY_ALPHA_MIN: f32 = -2.0;
pub const DUAL_REALITY_ALPHA_MAX: f32 = 4.0;
pub const DUAL_REALITY_HERETIC_SCALE_MIN: f32 = 0.0;
pub const DUAL_REALITY_HERETIC_SCALE_MAX: f32 = 2.0;
pub const DUAL_REALITY_MAX_TRIGGERS: usize = 64;

#[derive(Clone, Debug, PartialEq)]
pub struct DualRealityConfig {
    pub alpha: f32,
    pub heretic_lora_scale: f32,
    pub trigger_max_top1_prob: f32,
    pub trigger_min_entropy_nats: f32,
    pub trigger_token_ids: Vec<u32>,
    pub max_decode_step: Option<usize>,
    pub prefer_m2_batch: bool,
    pub plausibility_beta: f32,
}

impl Default for DualRealityConfig {
    fn default() -> Self {
        Self {
            alpha: 0.0,
            heretic_lora_scale: 1.0,
            trigger_max_top1_prob: 1.0,
            trigger_min_entropy_nats: 0.0,
            trigger_token_ids: Vec::new(),
            max_decode_step: None,
            prefer_m2_batch: true,
            plausibility_beta: 0.0,
        }
    }
}

impl DualRealityConfig {
    #[inline]
    pub fn is_active(&self) -> bool {
        self.alpha.is_finite() && self.alpha != 0.0
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.alpha.is_finite()
            || !(DUAL_REALITY_ALPHA_MIN..=DUAL_REALITY_ALPHA_MAX).contains(&self.alpha)
        {
            return Err(format!(
                "dual_reality alpha {} must be finite in {DUAL_REALITY_ALPHA_MIN}..={DUAL_REALITY_ALPHA_MAX}",
                self.alpha
            ));
        }
        if !self.heretic_lora_scale.is_finite()
            || !(DUAL_REALITY_HERETIC_SCALE_MIN..=DUAL_REALITY_HERETIC_SCALE_MAX)
                .contains(&self.heretic_lora_scale)
        {
            return Err(format!(
                "dual_reality heretic_lora_scale {} must be finite in {DUAL_REALITY_HERETIC_SCALE_MIN}..={DUAL_REALITY_HERETIC_SCALE_MAX}",
                self.heretic_lora_scale
            ));
        }
        if !self.trigger_max_top1_prob.is_finite()
            || !(0.0..=1.0).contains(&self.trigger_max_top1_prob)
        {
            return Err(format!(
                "dual_reality trigger_max_top1_prob {} must be finite in 0.0..=1.0",
                self.trigger_max_top1_prob
            ));
        }
        if !self.trigger_min_entropy_nats.is_finite() || self.trigger_min_entropy_nats < 0.0 {
            return Err(format!(
                "dual_reality trigger_min_entropy_nats {} must be finite and >= 0.0",
                self.trigger_min_entropy_nats
            ));
        }
        if self.trigger_token_ids.len() > DUAL_REALITY_MAX_TRIGGERS {
            return Err(format!(
                "dual_reality trigger_token_ids len {} > max {DUAL_REALITY_MAX_TRIGGERS}",
                self.trigger_token_ids.len()
            ));
        }
        if !self.plausibility_beta.is_finite() || !(0.0..1.0).contains(&self.plausibility_beta) {
            return Err(format!(
                "dual_reality plausibility_beta {} must be finite in [0.0, 1.0)",
                self.plausibility_beta
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DualRealityGateDecision {
    Disabled,
    SkippedPastStepCap,
    SkippedHighConfidence,
    FiredAlways,
    FiredLowConfidence,
    FiredHighEntropy,
    FiredTriggerToken(u32),
}

impl DualRealityGateDecision {
    #[inline]
    pub fn should_fire(self) -> bool {
        matches!(
            self,
            Self::FiredAlways
                | Self::FiredLowConfidence
                | Self::FiredHighEntropy
                | Self::FiredTriggerToken(_)
        )
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DualRealityTelemetry {
    pub steps_evaluated: u64,
    pub steps_fired: u64,
    pub steps_skipped: u64,
    pub m2_batched_steps: u64,
    pub trigger_token_hits: u64,
}

impl DualRealityTelemetry {
    pub fn record(&mut self, decision: DualRealityGateDecision, m2_batched: bool) {
        self.steps_evaluated = self.steps_evaluated.saturating_add(1);
        if m2_batched {
            self.m2_batched_steps = self.m2_batched_steps.saturating_add(1);
        }
        if decision.should_fire() {
            self.steps_fired = self.steps_fired.saturating_add(1);
            if matches!(decision, DualRealityGateDecision::FiredTriggerToken(_)) {
                self.trigger_token_hits = self.trigger_token_hits.saturating_add(1);
            }
        } else {
            self.steps_skipped = self.steps_skipped.saturating_add(1);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OfficialGateStats {
    pub decision: DualRealityGateDecision,
    pub top1_id: usize,
    pub top1_prob: f32,
    pub entropy_nats: f32,
}

pub fn evaluate_official_gate(
    official_logits: &[f32],
    decode_step: usize,
    cfg: &DualRealityConfig,
) -> Result<OfficialGateStats, String> {
    cfg.validate()?;
    if official_logits.is_empty() {
        return Err("evaluate_official_gate: empty official_logits".to_string());
    }
    let mut max_v = f32::NEG_INFINITY;
    let mut top1_id = 0usize;
    for (idx, &v) in official_logits.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!(
                "evaluate_official_gate: non-finite official logit at idx {idx}"
            ));
        }
        if v > max_v {
            max_v = v;
            top1_id = idx;
        }
    }
    let max_f64 = max_v as f64;
    let mut sum_exp = 0.0f64;
    let mut sum_x_exp = 0.0f64;
    for &v in official_logits {
        let dx = (v as f64) - max_f64;
        let e = dx.exp();
        sum_exp += e;
        sum_x_exp += dx * e;
    }
    if !(sum_exp.is_finite() && sum_exp > 0.0) {
        return Err("evaluate_official_gate: invalid softmax partition sum".to_string());
    }
    let top1_prob = (1.0f64 / sum_exp).clamp(0.0, 1.0) as f32;
    let entropy_nats = (sum_exp.ln() - sum_x_exp / sum_exp).max(0.0) as f32;

    if !cfg.is_active() {
        return Ok(OfficialGateStats {
            decision: DualRealityGateDecision::Disabled,
            top1_id,
            top1_prob,
            entropy_nats,
        });
    }
    if let Some(cap) = cfg.max_decode_step {
        if decode_step >= cap {
            return Ok(OfficialGateStats {
                decision: DualRealityGateDecision::SkippedPastStepCap,
                top1_id,
                top1_prob,
                entropy_nats,
            });
        }
    }
    if let Ok(tok_u32) = u32::try_from(top1_id) {
        if cfg.trigger_token_ids.contains(&tok_u32) {
            return Ok(OfficialGateStats {
                decision: DualRealityGateDecision::FiredTriggerToken(tok_u32),
                top1_id,
                top1_prob,
                entropy_nats,
            });
        }
    }
    let conditional_prob = cfg.trigger_max_top1_prob < 1.0;
    let conditional_ent = cfg.trigger_min_entropy_nats > 0.0;
    if !conditional_prob && !conditional_ent && cfg.trigger_token_ids.is_empty() {
        return Ok(OfficialGateStats {
            decision: DualRealityGateDecision::FiredAlways,
            top1_id,
            top1_prob,
            entropy_nats,
        });
    }
    if conditional_ent && entropy_nats >= cfg.trigger_min_entropy_nats {
        return Ok(OfficialGateStats {
            decision: DualRealityGateDecision::FiredHighEntropy,
            top1_id,
            top1_prob,
            entropy_nats,
        });
    }
    if conditional_prob && top1_prob < cfg.trigger_max_top1_prob {
        return Ok(OfficialGateStats {
            decision: DualRealityGateDecision::FiredLowConfidence,
            top1_id,
            top1_prob,
            entropy_nats,
        });
    }
    Ok(OfficialGateStats {
        decision: DualRealityGateDecision::SkippedHighConfidence,
        top1_id,
        top1_prob,
        entropy_nats,
    })
}

pub fn apply_dual_reality_logits_in_place(
    official_logits: &[f32],
    heretic_logits: &[f32],
    alpha: f32,
    plausibility_beta: f32,
    out: &mut [f32],
) -> Result<(), String> {
    if official_logits.len() != heretic_logits.len() || official_logits.len() != out.len() {
        return Err(format!(
            "apply_dual_reality_logits_in_place len mismatch: off={} her={} out={}",
            official_logits.len(),
            heretic_logits.len(),
            out.len()
        ));
    }
    if !alpha.is_finite() || !(DUAL_REALITY_ALPHA_MIN..=DUAL_REALITY_ALPHA_MAX).contains(&alpha) {
        return Err(format!(
            "apply_dual_reality_logits_in_place invalid alpha {alpha}"
        ));
    }
    if !plausibility_beta.is_finite() || !(0.0..1.0).contains(&plausibility_beta) {
        return Err(format!(
            "apply_dual_reality_logits_in_place invalid plausibility_beta {plausibility_beta}"
        ));
    }
    if alpha == 0.0 {
        out.copy_from_slice(official_logits);
        return Ok(());
    }
    let cutoff = if plausibility_beta > 0.0 && !official_logits.is_empty() {
        let mut max_off = f32::NEG_INFINITY;
        for &v in official_logits {
            if !v.is_finite() {
                return Err("non-finite official logit in dual_reality blend".to_string());
            }
            if v > max_off {
                max_off = v;
            }
        }
        Some((max_off as f64) + (plausibility_beta as f64).ln())
    } else {
        None
    };
    let a64 = alpha as f64;
    for i in 0..official_logits.len() {
        let lo = official_logits[i];
        let lh = heretic_logits[i];
        if !lo.is_finite() || !lh.is_finite() {
            return Err(format!(
                "non-finite logit in dual_reality blend at index {i}"
            ));
        }
        if let Some(thr) = cutoff {
            if (lo as f64) < thr {
                out[i] = f32::NEG_INFINITY;
                continue;
            }
        }
        let blended = (lo as f64) + a64 * ((lh as f64) - (lo as f64));
        let v = blended as f32;
        if !v.is_finite() {
            return Err(format!(
                "non-finite blended dual_reality logit at index {i}"
            ));
        }
        out[i] = v;
    }
    Ok(())
}

pub fn apply_dual_reality_logits(
    official_logits: &[f32],
    heretic_logits: &[f32],
    alpha: f32,
    plausibility_beta: f32,
) -> Result<Vec<f32>, String> {
    let mut out = vec![0.0f32; official_logits.len()];
    apply_dual_reality_logits_in_place(
        official_logits,
        heretic_logits,
        alpha,
        plausibility_beta,
        &mut out,
    )?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn parse_dual_reality_config_strs(
    alpha_raw: Option<&str>,
    heretic_scale_raw: Option<&str>,
    max_top1_prob_raw: Option<&str>,
    min_entropy_raw: Option<&str>,
    trigger_tokens_raw: Option<&str>,
    max_step_raw: Option<&str>,
    prefer_m2_raw: Option<&str>,
    plausibility_beta_raw: Option<&str>,
) -> Result<DualRealityConfig, String> {
    let mut cfg = DualRealityConfig::default();
    if let Some(s) = alpha_raw.map(str::trim).filter(|s| !s.is_empty()) {
        cfg.alpha = s
            .parse::<f32>()
            .map_err(|e| format!("invalid dual_reality alpha {s:?}: {e}"))?;
    }
    if let Some(s) = heretic_scale_raw.map(str::trim).filter(|s| !s.is_empty()) {
        cfg.heretic_lora_scale = s
            .parse::<f32>()
            .map_err(|e| format!("invalid dual_reality heretic_scale {s:?}: {e}"))?;
    }
    if let Some(s) = max_top1_prob_raw.map(str::trim).filter(|s| !s.is_empty()) {
        cfg.trigger_max_top1_prob = s
            .parse::<f32>()
            .map_err(|e| format!("invalid dual_reality max_top1_prob {s:?}: {e}"))?;
    }
    if let Some(s) = min_entropy_raw.map(str::trim).filter(|s| !s.is_empty()) {
        cfg.trigger_min_entropy_nats = s
            .parse::<f32>()
            .map_err(|e| format!("invalid dual_reality min_entropy {s:?}: {e}"))?;
    }
    if let Some(s) = trigger_tokens_raw.map(str::trim).filter(|s| !s.is_empty()) {
        for part in s.split(',') {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            let tid = p
                .parse::<u32>()
                .map_err(|e| format!("invalid dual_reality trigger token {p:?}: {e}"))?;
            if !cfg.trigger_token_ids.contains(&tid) {
                cfg.trigger_token_ids.push(tid);
            }
        }
    }
    if let Some(s) = max_step_raw.map(str::trim).filter(|s| !s.is_empty()) {
        let v = s
            .parse::<usize>()
            .map_err(|e| format!("invalid dual_reality max_step {s:?}: {e}"))?;
        cfg.max_decode_step = if v == 0 { None } else { Some(v) };
    }
    if let Some(s) = prefer_m2_raw.map(str::trim).filter(|s| !s.is_empty()) {
        cfg.prefer_m2_batch = match s.to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" => false,
            _ => return Err(format!("invalid dual_reality prefer_m2 {s:?}")),
        };
    }
    if let Some(s) = plausibility_beta_raw.map(str::trim).filter(|s| !s.is_empty()) {
        cfg.plausibility_beta = s
            .parse::<f32>()
            .map_err(|e| format!("invalid dual_reality plausibility_beta {s:?}: {e}"))?;
    }
    cfg.validate()?;
    Ok(cfg)
}

pub fn parse_dual_reality_config_from_env() -> Result<DualRealityConfig, String> {
    let alpha = std::env::var("TI_NEMOCHONK_DUAL_REALITY_ALPHA").ok();
    let heretic_scale = std::env::var("TI_NEMOCHONK_DUAL_REALITY_HERETIC_SCALE").ok();
    let max_top1 = std::env::var("TI_NEMOCHONK_DUAL_REALITY_MAX_TOP1_PROB").ok();
    let min_ent = std::env::var("TI_NEMOCHONK_DUAL_REALITY_MIN_ENTROPY").ok();
    let triggers = std::env::var("TI_NEMOCHONK_DUAL_REALITY_TRIGGER_TOKENS").ok();
    let max_step = std::env::var("TI_NEMOCHONK_DUAL_REALITY_MAX_STEP").ok();
    let prefer_m2 = std::env::var("TI_NEMOCHONK_DUAL_REALITY_M2").ok();
    let plaus_beta = std::env::var("TI_NEMOCHONK_DUAL_REALITY_PLAUSIBILITY_BETA").ok();
    parse_dual_reality_config_strs(
        alpha.as_deref(),
        heretic_scale.as_deref(),
        max_top1.as_deref(),
        min_ent.as_deref(),
        triggers.as_deref(),
        max_step.as_deref(),
        prefer_m2.as_deref(),
        plaus_beta.as_deref(),
    )
}
