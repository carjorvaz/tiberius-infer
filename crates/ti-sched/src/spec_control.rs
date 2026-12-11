pub const VERIFY_COST_MAX_M: usize = 8;
pub const BATCHED_SPEC_MAX_PER_REQ_K: usize = 3;

#[derive(Clone, Debug)]
pub struct LiveVerifyCostTracker {
    pub ema_ms: [f32; VERIFY_COST_MAX_M + 1],
    pub samples: [u32; VERIFY_COST_MAX_M + 1],
    pub prior_ratios: [f32; VERIFY_COST_MAX_M + 1],
    pub draft_ms_ema: f32,
    pub draft_samples: u32,
}

impl LiveVerifyCostTracker {
    pub fn new(t1_prior_ms: f32, prior_ratios: [f32; VERIFY_COST_MAX_M + 1], draft_prior_ms: f32) -> Self {
        let t1 = if t1_prior_ms.is_finite() && t1_prior_ms > 0.1 {
            t1_prior_ms
        } else {
            33.5
        };
        let mut ema_ms = [0.0f32; VERIFY_COST_MAX_M + 1];
        for m in 1..=VERIFY_COST_MAX_M {
            let r = if prior_ratios[m].is_finite() && prior_ratios[m] >= 1.0 {
                prior_ratios[m]
            } else {
                1.0 + 0.28 * ((m - 1) as f32)
            };
            ema_ms[m] = t1 * r;
        }
        let draft_ms = if draft_prior_ms.is_finite() && draft_prior_ms >= 0.0 {
            draft_prior_ms
        } else {
            3.0
        };
        Self {
            ema_ms,
            samples: [0; VERIFY_COST_MAX_M + 1],
            prior_ratios,
            draft_ms_ema: draft_ms,
            draft_samples: 0,
        }
    }

    pub fn observe_verify_ms(&mut self, m: usize, elapsed_ms: f32) {
        if m == 0 || m > VERIFY_COST_MAX_M || !elapsed_ms.is_finite() || elapsed_ms <= 0.05 {
            return;
        }
        let base_t1 = if self.samples[1] > 0 {
            self.ema_ms[1]
        } else {
            self.ema_ms[1].max(1.0)
        };
        let expected = base_t1 * self.prior_ratios[m].max(1.0);
        let guarded = if self.samples[m] >= 2 {
            elapsed_ms.clamp(expected * 0.45, expected * 2.50)
        } else {
            elapsed_ms.clamp(0.2, expected * 4.0)
        };
        if self.samples[m] == 0 {
            self.ema_ms[m] = guarded;
            if m == 1 {
                for k in 2..=VERIFY_COST_MAX_M {
                    if self.samples[k] == 0 {
                        self.ema_ms[k] = guarded * self.prior_ratios[k].max(1.0);
                    }
                }
            }
        } else {
            let alpha = if self.samples[m] < 6 { 0.30 } else { 0.15 };
            self.ema_ms[m] = (1.0 - alpha) * self.ema_ms[m] + alpha * guarded;
        }
        self.samples[m] = self.samples[m].saturating_add(1);
    }

    pub fn observe_draft_ms(&mut self, elapsed_ms: f32) {
        if !elapsed_ms.is_finite() || elapsed_ms < 0.0 {
            return;
        }
        let clamped = elapsed_ms.clamp(0.0, 50.0);
        if self.draft_samples == 0 {
            self.draft_ms_ema = clamped;
        } else {
            let alpha = if self.draft_samples < 8 { 0.25 } else { 0.12 };
            self.draft_ms_ema = (1.0 - alpha) * self.draft_ms_ema + alpha * clamped;
        }
        self.draft_samples = self.draft_samples.saturating_add(1);
    }

    #[inline]
    pub fn cost_ms(&self, m: usize) -> f32 {
        let mc = m.clamp(1, VERIFY_COST_MAX_M);
        let mut c = if self.samples[mc] >= 2 {
            self.ema_ms[mc]
        } else {
            self.ema_ms[1] * self.prior_ratios[mc].max(1.0)
        };
        if mc > 1 {
            let prev = self.cost_ms(mc - 1);
            c = c.max(prev * 1.02);
        }
        c.max(0.1)
    }

    #[inline]
    pub fn expected_tokens(confs: &[f32], cal: f32, k: usize) -> f32 {
        let kc = k.min(confs.len());
        let mut surv = 1.0f32;
        let mut etok = 1.0f32;
        for &raw in &confs[..kc] {
            let p = if raw.is_finite() {
                (raw * cal).clamp(0.0, 0.99)
            } else {
                0.0
            };
            surv *= p;
            etok += surv;
        }
        etok
    }

    pub fn choose_post_draft_k(&self, confs: &[f32], cal: f32) -> usize {
        self.choose_post_draft_k_with_draft_ms(confs, cal, 0.0, 0.0)
    }

    pub fn choose_post_draft_k_with_draft_ms(
        &self,
        confs: &[f32],
        cal: f32,
        draft_ms: f32,
        sunk_ms: f32,
    ) -> usize {
        let k_max = confs.len().min(VERIFY_COST_MAX_M - 1);
        let d_ms = if draft_ms.is_finite() && draft_ms > 0.0 {
            draft_ms
        } else {
            0.0
        };
        let s_ms = if sunk_ms.is_finite() && sunk_ms > 0.0 {
            sunk_ms
        } else {
            0.0
        };
        let mut best_k = 0usize;
        let mut best_rate = 1.0f32 / (self.cost_ms(1) + s_ms);
        let mut surv = 1.0f32;
        let mut etok = 1.0f32;
        for k in 1..=k_max {
            let raw = confs[k - 1];
            let p = if raw.is_finite() {
                (raw * cal).clamp(0.0, 0.99)
            } else {
                0.0
            };
            surv *= p;
            etok += surv;
            let rate = etok / (self.cost_ms(1 + k) + d_ms);
            if rate > best_rate {
                best_rate = rate;
                best_k = k;
            }
        }
        best_k
    }

    pub fn choose_post_draft_k_per_pos_with_draft_ms(
        &self,
        confs: &[f32],
        cals: &[f32],
        draft_ms: f32,
        sunk_ms: f32,
    ) -> usize {
        let k_max = confs.len().min(VERIFY_COST_MAX_M - 1);
        let d_ms = if draft_ms.is_finite() && draft_ms > 0.0 {
            draft_ms
        } else {
            0.0
        };
        let s_ms = if sunk_ms.is_finite() && sunk_ms > 0.0 {
            sunk_ms
        } else {
            0.0
        };
        let fallback_cal = cals.last().copied().unwrap_or(1.0);
        let mut best_k = 0usize;
        let mut best_rate = 1.0f32 / (self.cost_ms(1) + s_ms);
        let mut surv = 1.0f32;
        let mut etok = 1.0f32;
        for k in 1..=k_max {
            let raw = confs[k - 1];
            let cal = cals.get(k - 1).copied().unwrap_or(fallback_cal);
            let p = if raw.is_finite() && cal.is_finite() {
                (raw * cal).clamp(0.0, 0.99)
            } else {
                0.0
            };
            surv *= p;
            etok += surv;
            let rate = etok / (self.cost_ms(1 + k) + d_ms);
            if rate > best_rate {
                best_rate = rate;
                best_k = k;
            }
        }
        best_k
    }

    pub fn should_draft_pre_check(
        &self,
        expected_p: f32,
        k: usize,
        include_draft_cost: bool,
    ) -> bool {
        let kc = k.min(VERIFY_COST_MAX_M - 1);
        if kc == 0 || !expected_p.is_finite() {
            return false;
        }
        let p = expected_p.clamp(0.0, 0.99);
        let mut surv = 1.0f32;
        let mut etok = 1.0f32;
        for _ in 0..kc {
            surv *= p;
            etok += surv;
        }
        let t1 = self.cost_ms(1);
        let draft_c = if include_draft_cost {
            self.draft_ms_ema
        } else {
            0.0
        };
        let tk = self.cost_ms(1 + kc) + draft_c;
        (etok / tk) > (1.0 / t1)
    }

    #[inline]
    pub fn j1_break_even_prob(&self, include_draft_cost: bool) -> f32 {
        let t1 = self.cost_ms(1);
        let extra = if include_draft_cost {
            self.draft_ms_ema
        } else {
            0.0
        };
        let t2 = self.cost_ms(2) + extra;
        ((t2 / t1) - 1.0).clamp(0.05, 0.98)
    }

    #[inline]
    pub fn batched_k1_min_accept(&self, batch_c: usize, per_req_draft_ms: f32) -> f32 {
        let c = batch_c.clamp(2, 4);
        let max_m = (2 * c).min(VERIFY_COST_MAX_M);
        let span = max_m.saturating_sub(c).max(1) as f32;
        let tc = self.cost_ms(c);
        let t_hi = self.cost_ms(max_m);
        let base_per_tok = (tc / (c as f32)).max(0.1);
        let marginal_per_tok = (t_hi - tc).max(0.0) / span;
        let draft_frac = if per_req_draft_ms.is_finite() && per_req_draft_ms > 0.0 {
            per_req_draft_ms / base_per_tok
        } else {
            0.0
        };
        (marginal_per_tok / base_per_tok + draft_frac + 0.03).clamp(0.35, 0.96)
    }

    #[inline]
    pub fn batched_k1_marginal_min_accept(&self, batch_c: usize, cur_m: usize) -> f32 {
        let c = batch_c.clamp(2, 4);
        let m0 = cur_m.clamp(c, VERIFY_COST_MAX_M - 1);
        let tc = self.cost_ms(c);
        let base_per_tok = (tc / (c as f32)).max(0.1);
        let marginal = (self.cost_ms(m0 + 1) - self.cost_ms(m0)).max(0.0);
        (marginal / base_per_tok + 0.02).clamp(0.35, 0.90)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateState {
    Active {
        consecutive_zero_acc: u32,
        consecutive_j1_aborts: u32,
    },
    Cooldown {
        remaining: u32,
    },
}

#[derive(Clone, Debug)]
pub struct TargetEntropyGate {
    pub ema_entropy: f32,
    pub ema_accept: f32,
    pub high_entropy_thr: f32,
    pub low_entropy_thr: f32,
    pub state: GateState,
    pub steps_allowed: u64,
    pub steps_gated_off: u64,
    pub entropy_samples: u32,
    pub j1_abort_ema: f32,
    pub j1_abort_samples: u32,
}

impl Default for TargetEntropyGate {
    fn default() -> Self {
        Self::new(2.55, 0.85)
    }
}

impl TargetEntropyGate {
    pub fn new(high_entropy_thr: f32, low_entropy_thr: f32) -> Self {
        Self {
            ema_entropy: 1.2,
            ema_accept: 0.65,
            high_entropy_thr: high_entropy_thr.max(0.5),
            low_entropy_thr: low_entropy_thr.clamp(0.05, high_entropy_thr.max(0.5)),
            state: GateState::Active {
                consecutive_zero_acc: 0,
                consecutive_j1_aborts: 0,
            },
            steps_allowed: 0,
            steps_gated_off: 0,
            entropy_samples: 0,
            j1_abort_ema: 0.0,
            j1_abort_samples: 0,
        }
    }

    #[inline]
    pub fn cooldown_rem(&self) -> u32 {
        match self.state {
            GateState::Cooldown { remaining } => remaining,
            GateState::Active { .. } => 0,
        }
    }

    #[inline]
    pub fn consecutive_zero_acc(&self) -> u32 {
        match self.state {
            GateState::Active {
                consecutive_zero_acc,
                ..
            } => consecutive_zero_acc,
            GateState::Cooldown { .. } => 0,
        }
    }

    #[inline]
    pub fn consecutive_j1_aborts(&self) -> u32 {
        match self.state {
            GateState::Active {
                consecutive_j1_aborts,
                ..
            } => consecutive_j1_aborts,
            GateState::Cooldown { .. } => 0,
        }
    }

    pub fn logits_entropy_nats(logits: &[f32], temperature: f32) -> f32 {
        if logits.is_empty() {
            return 0.0;
        }
        let inv_t = 1.0f32 / temperature.max(1e-5);
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if !max_l.is_finite() {
            return 0.0;
        }
        let cutoff = max_l - 25.0 / inv_t;
        let mut z = 0.0f64;
        let mut sum_p_logw = 0.0f64;
        for &v in logits {
            if v >= cutoff {
                let s = ((v - max_l) * inv_t) as f64;
                let w = s.exp();
                z += w;
                sum_p_logw += w * s;
            }
        }
        if z <= 0.0 {
            return 0.0;
        }
        let h = z.ln() - sum_p_logw / z;
        if h.is_finite() && h >= 0.0 {
            h as f32
        } else {
            0.0
        }
    }

    pub fn observe_entropy_opt(&mut self, entropy_nats: Option<f32>) {
        let Some(raw) = entropy_nats else {
            return;
        };
        if !raw.is_finite() || raw < 0.0 {
            return;
        }
        let e = raw.clamp(0.0, 12.0);
        if self.entropy_samples == 0 {
            self.ema_entropy = e;
        } else {
            self.ema_entropy = 0.75 * self.ema_entropy + 0.25 * e;
        }
        self.entropy_samples = self.entropy_samples.saturating_add(1);
    }

    pub fn observe_entropy(&mut self, entropy_nats: f32) {
        let opt = if entropy_nats.is_finite() && entropy_nats >= 0.0 {
            Some(entropy_nats)
        } else {
            None
        };
        self.observe_entropy_opt(opt);
    }

    pub fn observe_j1_abort(&mut self) {
        let alpha = if self.j1_abort_samples < 6 { 0.30 } else { 0.15 };
        self.j1_abort_ema = (1.0 - alpha) * self.j1_abort_ema + alpha;
        self.j1_abort_samples = self.j1_abort_samples.saturating_add(1);
        if let GateState::Active {
            consecutive_j1_aborts,
            ..
        } = &mut self.state
        {
            *consecutive_j1_aborts = consecutive_j1_aborts.saturating_add(1);
        }
    }

    pub fn observe_j1_pass(&mut self) {
        let alpha = if self.j1_abort_samples < 6 { 0.30 } else { 0.15 };
        self.j1_abort_ema = (1.0 - alpha) * self.j1_abort_ema;
        self.j1_abort_samples = self.j1_abort_samples.saturating_add(1);
        if let GateState::Active {
            consecutive_j1_aborts,
            ..
        } = &mut self.state
        {
            *consecutive_j1_aborts = 0;
        }
    }

    pub fn observe_spec_outcome(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        if self.consecutive_j1_aborts() > 0 {
            self.observe_j1_pass();
        }
        let rate = (accepted.min(drafted) as f32) / (drafted as f32);
        self.ema_accept = 0.80 * self.ema_accept + 0.20 * rate;
        if let GateState::Active {
            consecutive_zero_acc,
            ..
        } = &mut self.state
        {
            if accepted == 0 {
                *consecutive_zero_acc = consecutive_zero_acc.saturating_add(1);
            } else {
                *consecutive_zero_acc = 0;
            }
        }
    }

    pub fn recommend_k_req(&mut self, base_max_k: usize, max_expand_k: usize) -> usize {
        let base_k = base_max_k.clamp(1, VERIFY_COST_MAX_M - 1);
        let exp_k = max_expand_k.clamp(base_k, VERIFY_COST_MAX_M - 1);
        let (zero_acc, j1_aborts) = match self.state {
            GateState::Cooldown { remaining } => {
                let next = remaining.saturating_sub(1);
                self.state = if next == 0 {
                    GateState::Active {
                        consecutive_zero_acc: 0,
                        consecutive_j1_aborts: 0,
                    }
                } else {
                    GateState::Cooldown { remaining: next }
                };
                self.j1_abort_ema *= 0.85;
                self.steps_gated_off = self.steps_gated_off.saturating_add(1);
                return 0;
            }
            GateState::Active {
                consecutive_zero_acc,
                consecutive_j1_aborts,
            } => (consecutive_zero_acc, consecutive_j1_aborts),
        };
        if self.entropy_samples >= 3
            && self.ema_entropy > self.high_entropy_thr
            && self.ema_accept < 0.38
        {
            self.state = GateState::Cooldown { remaining: 3 };
            self.steps_gated_off = self.steps_gated_off.saturating_add(1);
            return 0;
        }
        if zero_acc >= 3 && self.ema_entropy > 1.75 {
            self.state = GateState::Cooldown { remaining: 2 };
            self.steps_gated_off = self.steps_gated_off.saturating_add(1);
            return 0;
        }
        if j1_aborts >= 3 {
            self.state = GateState::Cooldown { remaining: 1 };
            self.j1_abort_ema *= 0.85;
            self.steps_gated_off = self.steps_gated_off.saturating_add(1);
            return 0;
        }
        if self.entropy_samples >= 3
            && self.j1_abort_samples >= 4
            && self.ema_entropy > 2.2
            && self.j1_abort_ema > 0.55
        {
            self.state = GateState::Cooldown { remaining: 1 };
            self.j1_abort_ema *= 0.80;
            self.steps_gated_off = self.steps_gated_off.saturating_add(1);
            return 0;
        }
        self.steps_allowed = self.steps_allowed.saturating_add(1);
        if self.entropy_samples >= 3
            && self.ema_entropy < self.low_entropy_thr
            && self.ema_accept > 0.78
        {
            return exp_k;
        }
        if self.entropy_samples >= 3 && self.ema_entropy > 2.20 {
            return base_k.min(2);
        }
        base_k
    }
}

pub const CONF_CAL_MIN_FACTOR: f32 = 0.80;
pub const CONF_CAL_MAX_FACTOR: f32 = 1.15;

#[derive(Clone, Debug)]
pub struct OnlineConfCalibrator {
    pub ema_pred: f32,
    pub ema_real: f32,
    pub samples: u32,
}

impl Default for OnlineConfCalibrator {
    fn default() -> Self {
        Self {
            ema_pred: 0.65,
            ema_real: 0.65,
            samples: 0,
        }
    }
}

impl OnlineConfCalibrator {
    #[inline]
    pub fn factor(&self) -> f32 {
        if self.samples < 4 || self.ema_pred < 0.05 {
            1.0
        } else {
            (self.ema_real / self.ema_pred).clamp(CONF_CAL_MIN_FACTOR, CONF_CAL_MAX_FACTOR)
        }
    }

    pub fn observe(&mut self, confs: &[f32], accepted: usize) {
        if confs.is_empty() {
            return;
        }
        let n_check = (accepted + 1).min(confs.len());
        let alpha = if self.samples < 8 { 0.25 } else { 0.12 };
        for (i, &c) in confs[..n_check].iter().enumerate() {
            if !c.is_finite() {
                continue;
            }
            let pred = c.clamp(0.01, 0.99);
            let real = if i < accepted { 1.0f32 } else { 0.0f32 };
            self.ema_pred = (1.0 - alpha) * self.ema_pred + alpha * pred;
            self.ema_real = (1.0 - alpha) * self.ema_real + alpha * real;
            self.samples = self.samples.saturating_add(1);
        }
    }
}

pub const SPLIT_CONF_CAL_MIN_FACTOR: f32 = 0.75;
pub const SPLIT_CONF_CAL_MAX_FACTOR: f32 = 1.80;

#[derive(Clone, Debug, Default)]
pub struct SplitConfCalibrator {
    pub j1: OnlineConfCalibrator,
    pub tail: OnlineConfCalibrator,
    pub batched: OnlineConfCalibrator,
}

impl SplitConfCalibrator {
    #[inline]
    fn wide_factor(cal: &OnlineConfCalibrator) -> f32 {
        if cal.samples < 4 || cal.ema_pred < 0.05 {
            1.0
        } else {
            (cal.ema_real / cal.ema_pred)
                .clamp(SPLIT_CONF_CAL_MIN_FACTOR, SPLIT_CONF_CAL_MAX_FACTOR)
        }
    }

    pub fn observe_single(&mut self, confs: &[f32], accepted: usize) {
        if confs.is_empty() {
            return;
        }
        self.j1.observe(&confs[..1], usize::from(accepted >= 1));
        if accepted >= 1 && confs.len() > 1 {
            self.tail.observe(&confs[1..], accepted - 1);
        }
    }

    pub fn observe_batched(&mut self, conf_1: f32, accepted: bool) {
        self.batched.observe(&[conf_1], usize::from(accepted));
    }

    #[inline]
    pub fn factor_j1(&self) -> f32 {
        Self::wide_factor(&self.j1)
    }

    #[inline]
    pub fn factor_tail(&self) -> f32 {
        Self::wide_factor(&self.tail)
    }

    #[inline]
    pub fn factor_batched(&self) -> f32 {
        Self::wide_factor(&self.batched)
    }

    #[inline]
    pub fn factor_at(&self, pos: usize) -> f32 {
        if pos == 0 {
            self.factor_j1()
        } else {
            self.factor_tail()
        }
    }

    #[inline]
    pub fn factors_array(&self) -> [f32; VERIFY_COST_MAX_M] {
        let f1 = self.factor_j1();
        let ft = self.factor_tail();
        [f1, ft, ft, ft, ft, ft, ft, ft]
    }
}
