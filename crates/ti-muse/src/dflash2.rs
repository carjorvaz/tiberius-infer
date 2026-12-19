use crate::config::DFLASH2_DEFAULT_BLOCK_SIZE;

pub const HYBRIDSPEC_CANDIDATE_DEPTHS: [usize; 4] = [0, 4, 8, 15];

#[derive(Clone, Debug, PartialEq)]
pub struct DFlash2SelectorLattice {
    pub block_size: usize,
    pub top_k: usize,
    pub candidates: Vec<i32>,
    pub scores: Vec<f32>,
}

impl DFlash2SelectorLattice {
    pub fn validate(&self) -> Result<(), String> {
        if self.block_size < 2 {
            return Err(format!(
                "DFlash2SelectorLattice block_size={} < 2",
                self.block_size
            ));
        }
        if self.top_k == 0 {
            return Err("DFlash2SelectorLattice top_k=0".to_string());
        }
        let exp_cand = self
            .block_size
            .checked_mul(self.top_k)
            .ok_or_else(|| "selector candidates len overflow".to_string())?;
        let exp_scores = exp_cand
            .checked_mul(self.top_k)
            .ok_or_else(|| "selector scores len overflow".to_string())?;
        if self.candidates.len() != exp_cand {
            return Err(format!(
                "selector candidates len {} != {}",
                self.candidates.len(),
                exp_cand
            ));
        }
        if self.scores.len() != exp_scores {
            return Err(format!(
                "selector scores len {} != {}",
                self.scores.len(),
                exp_scores
            ));
        }
        Ok(())
    }
}

pub fn extract_top_k_candidates(logits: &[f32], top_k: usize) -> Result<(Vec<i32>, Vec<f32>), String> {
    if top_k == 0 || top_k > logits.len() {
        return Err(format!(
            "extract_top_k_candidates: invalid top_k={top_k} for vocab={}",
            logits.len()
        ));
    }
    let mut best: Vec<(i32, f32)> = Vec::with_capacity(top_k + 1);
    for (idx, &val) in logits.iter().enumerate() {
        let v = if val.is_nan() { f32::NEG_INFINITY } else { val };
        if best.len() < top_k {
            best.push((idx as i32, v));
            if best.len() == top_k {
                best.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            }
        } else if let Some(&(_, last_v)) = best.last() {
            if v > last_v {
                let mut pos = top_k;
                while pos > 0 && v > best[pos - 1].1 {
                    pos -= 1;
                }
                best.insert(pos, (idx as i32, v));
                best.truncate(top_k);
            }
        }
    }
    best.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let ids = best.iter().map(|&(id, _)| id).collect();
    let vals = best.iter().map(|&(_, v)| v).collect();
    Ok((ids, vals))
}

pub fn solve_dflash2_selector_chain(
    lattice: &DFlash2SelectorLattice,
    max_drafts: usize,
    p_min: f32,
) -> Result<Vec<i32>, String> {
    lattice.validate()?;
    let k = lattice.top_k;
    let limit = lattice.block_size.min(max_drafts.saturating_add(1));
    if limit <= 1 {
        return Ok(Vec::new());
    }
    let mut drafted = Vec::with_capacity(limit - 1);
    let mut pred_idx = 0usize;
    for pos in 1..limit {
        let score_off = (pos * k + pred_idx) * k;
        let row_scores = &lattice.scores[score_off..score_off + k];
        let mut best_c = 0usize;
        let mut best_s = row_scores[0];
        for (c, &s) in row_scores.iter().enumerate().skip(1) {
            if s > best_s {
                best_s = s;
                best_c = c;
            }
        }
        if p_min > 0.0 {
            let mut sum = 0.0f64;
            for &s in row_scores {
                sum += ((s - best_s) as f64).exp();
            }
            if sum > 0.0 && (1.0 / sum) < (p_min as f64) {
                break;
            }
        }
        pred_idx = best_c;
        drafted.push(lattice.candidates[pos * k + best_c]);
    }
    Ok(drafted)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DFlash2VerifyResult {
    pub accepted_count: usize,
    pub emitted_tokens: Vec<i32>,
    pub next_anchor_token: i32,
    pub target_committed_len: usize,
    pub draft_inject_count: usize,
}

pub fn verify_greedy_draft_block(
    draft_tokens: &[i32],
    target_argmax_per_pos: &[i32],
    base_pos: usize,
) -> Result<DFlash2VerifyResult, String> {
    if target_argmax_per_pos.len() != draft_tokens.len() + 1 {
        return Err(format!(
            "verify_greedy_draft_block: target len {} != draft len {} + 1",
            target_argmax_per_pos.len(),
            draft_tokens.len()
        ));
    }
    let mut accepted_count = 0usize;
    let mut emitted_tokens = Vec::with_capacity(draft_tokens.len() + 1);
    let mut rejected = false;
    for (i, &dt) in draft_tokens.iter().enumerate() {
        let tgt = target_argmax_per_pos[i];
        if tgt == dt {
            emitted_tokens.push(dt);
            accepted_count += 1;
        } else {
            emitted_tokens.push(tgt);
            rejected = true;
            break;
        }
    }
    if !rejected {
        emitted_tokens.push(target_argmax_per_pos[draft_tokens.len()]);
    }
    let next_anchor_token = emitted_tokens
        .last()
        .copied()
        .ok_or_else(|| "verify_greedy_draft_block produced empty emissions".to_string())?;
    let draft_inject_count = accepted_count + 1;
    let target_committed_len = base_pos
        .checked_add(draft_inject_count)
        .ok_or_else(|| "target_committed_len overflow".to_string())?;
    Ok(DFlash2VerifyResult {
        accepted_count,
        emitted_tokens,
        next_anchor_token,
        target_committed_len,
        draft_inject_count,
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DFlash2Phase {
    Idle,
    ReadyToDraft {
        committed_pos: usize,
        anchor_token: i32,
    },
    DraftPending {
        committed_pos: usize,
        anchor_token: i32,
        draft_tokens: Vec<i32>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DFlash2Controller {
    max_block_size: usize,
    sliding_window: usize,
    phase: DFlash2Phase,
    total_rounds: u64,
    total_drafted: u64,
    total_accepted: u64,
}

impl DFlash2Controller {
    pub fn new(max_block_size: usize, sliding_window: usize) -> Result<Self, String> {
        if max_block_size < 2 || max_block_size > 64 {
            return Err(format!("invalid DFlash2 max_block_size={max_block_size}"));
        }
        if sliding_window == 0 {
            return Err("invalid DFlash2 sliding_window=0".to_string());
        }
        Ok(Self {
            max_block_size,
            sliding_window,
            phase: DFlash2Phase::Idle,
            total_rounds: 0,
            total_drafted: 0,
            total_accepted: 0,
        })
    }

    pub fn reset(&mut self) {
        self.phase = DFlash2Phase::Idle;
    }

    pub fn on_prefill_complete(
        &mut self,
        committed_pos: usize,
        anchor_token: i32,
    ) -> Result<(), String> {
        if committed_pos == 0 {
            return Err("on_prefill_complete requires committed_pos >= 1".to_string());
        }
        self.phase = DFlash2Phase::ReadyToDraft {
            committed_pos,
            anchor_token,
        };
        Ok(())
    }

    pub fn begin_draft(&mut self, draft_tokens: Vec<i32>) -> Result<(), String> {
        let max_drafts = self.max_block_size - 1;
        if draft_tokens.is_empty() || draft_tokens.len() > max_drafts {
            return Err(format!(
                "begin_draft len={} out of range 1..={max_drafts}",
                draft_tokens.len()
            ));
        }
        match self.phase {
            DFlash2Phase::ReadyToDraft {
                committed_pos,
                anchor_token,
            } => {
                self.phase = DFlash2Phase::DraftPending {
                    committed_pos,
                    anchor_token,
                    draft_tokens,
                };
                Ok(())
            }
            _ => Err(format!(
                "begin_draft invalid in phase {:?}",
                self.phase
            )),
        }
    }

    pub fn commit_verify(
        &mut self,
        target_argmax_per_pos: &[i32],
    ) -> Result<DFlash2VerifyResult, String> {
        let (committed_pos, draft_tokens) = match &self.phase {
            DFlash2Phase::DraftPending {
                committed_pos,
                draft_tokens,
                ..
            } => (*committed_pos, draft_tokens.clone()),
            _ => {
                return Err(format!(
                    "commit_verify invalid in phase {:?}",
                    self.phase
                ));
            }
        };
        let res = verify_greedy_draft_block(&draft_tokens, target_argmax_per_pos, committed_pos)?;
        self.total_rounds = self.total_rounds.saturating_add(1);
        self.total_drafted = self.total_drafted.saturating_add(draft_tokens.len() as u64);
        self.total_accepted = self
            .total_accepted
            .saturating_add(res.accepted_count as u64);
        self.phase = DFlash2Phase::ReadyToDraft {
            committed_pos: res.target_committed_len,
            anchor_token: res.next_anchor_token,
        };
        Ok(res)
    }

    pub fn step_no_draft(&mut self, next_anchor_token: i32) -> Result<usize, String> {
        match self.phase {
            DFlash2Phase::ReadyToDraft { committed_pos, .. } => {
                let next_pos = committed_pos
                    .checked_add(1)
                    .ok_or_else(|| "step_no_draft committed_pos overflow".to_string())?;
                self.phase = DFlash2Phase::ReadyToDraft {
                    committed_pos: next_pos,
                    anchor_token: next_anchor_token,
                };
                Ok(next_pos)
            }
            _ => Err(format!("step_no_draft invalid in phase {:?}", self.phase)),
        }
    }

    #[inline]
    pub fn phase(&self) -> &DFlash2Phase {
        &self.phase
    }

    #[inline]
    pub fn committed_pos(&self) -> usize {
        match self.phase {
            DFlash2Phase::Idle => 0,
            DFlash2Phase::ReadyToDraft { committed_pos, .. }
            | DFlash2Phase::DraftPending { committed_pos, .. } => committed_pos,
        }
    }

    #[inline]
    pub fn swa_retained_range(&self) -> (usize, usize) {
        let end = self.committed_pos();
        let start = end.saturating_sub(self.sliding_window);
        (start, end)
    }

    #[inline]
    pub fn total_rounds(&self) -> u64 {
        self.total_rounds
    }

    #[inline]
    pub fn total_drafted(&self) -> u64 {
        self.total_drafted
    }

    #[inline]
    pub fn total_accepted(&self) -> u64 {
        self.total_accepted
    }

    pub fn verify_invariants(&self) -> Result<(), String> {
        if self.max_block_size < 2 || self.sliding_window == 0 {
            return Err("DFlash2Controller invalid static bounds".to_string());
        }
        if self.total_accepted > self.total_drafted {
            return Err(format!(
                "DFlash2Controller total_accepted {} > total_drafted {}",
                self.total_accepted, self.total_drafted
            ));
        }
        if let DFlash2Phase::DraftPending {
            committed_pos,
            draft_tokens,
            ..
        } = &self.phase
        {
            if *committed_pos == 0 {
                return Err("DraftPending with committed_pos == 0".to_string());
            }
            if draft_tokens.is_empty() || draft_tokens.len() >= self.max_block_size {
                return Err("DraftPending draft_tokens length out of bounds".to_string());
            }
        }
        if let DFlash2Phase::ReadyToDraft { committed_pos, .. } = self.phase {
            if committed_pos == 0 {
                return Err("ReadyToDraft with committed_pos == 0".to_string());
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct HybridSpecConfig {
    pub max_draft_tokens: usize,
    pub max_spec_batch: usize,
    pub deterministic: bool,
    pub warmup_steps: usize,
    pub cooldown_trigger_zeros: u32,
    pub cooldown_steps: u32,
    pub learning_rate: f64,
    pub draft_overhead_ratio: f64,
    pub verify_cost_base: f64,
    pub verify_cost_per_tok: f64,
}

impl Default for HybridSpecConfig {
    fn default() -> Self {
        Self {
            max_draft_tokens: DFLASH2_DEFAULT_BLOCK_SIZE - 1,
            max_spec_batch: 2,
            deterministic: false,
            warmup_steps: 2,
            cooldown_trigger_zeros: 3,
            cooldown_steps: 4,
            learning_rate: 0.15,
            draft_overhead_ratio: 0.18,
            verify_cost_base: 1.0,
            verify_cost_per_tok: 0.045,
        }
    }
}

impl HybridSpecConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_draft_tokens > 63 {
            return Err(format!("invalid max_draft_tokens={}", self.max_draft_tokens));
        }
        if self.max_spec_batch == 0 {
            return Err("invalid max_spec_batch=0".to_string());
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 || self.learning_rate > 1.0 {
            return Err(format!("invalid learning_rate={}", self.learning_rate));
        }
        if !self.draft_overhead_ratio.is_finite() || self.draft_overhead_ratio < 0.0 {
            return Err(format!(
                "invalid draft_overhead_ratio={}",
                self.draft_overhead_ratio
            ));
        }
        if !self.verify_cost_base.is_finite() || self.verify_cost_base <= 0.0 {
            return Err(format!("invalid verify_cost_base={}", self.verify_cost_base));
        }
        if !self.verify_cost_per_tok.is_finite() || self.verify_cost_per_tok < 0.0 {
            return Err(format!(
                "invalid verify_cost_per_tok={}",
                self.verify_cost_per_tok
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HybridSpecMode {
    DeterministicFixed { depth: usize },
    Warmup { steps_remaining: usize, depth: usize },
    Active { current_depth: usize, consecutive_zero_accepts: u32 },
    Cooldown { steps_remaining: u32, probe_depth: usize },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridSpecStats {
    pub observations: u64,
    pub total_drafted: u64,
    pub total_accepted: u64,
    pub logit_alpha: f64,
    pub logit_beta: f64,
    pub ema_accept_rate: f64,
}

#[derive(Clone, Debug)]
pub struct HybridSpecController {
    cfg: HybridSpecConfig,
    mode: HybridSpecMode,
    logit_alpha: f64,
    logit_beta: f64,
    ema_accept_rate: f64,
    observations: u64,
    total_drafted: u64,
    total_accepted: u64,
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

impl HybridSpecController {
    pub fn new(cfg: HybridSpecConfig) -> Result<Self, String> {
        cfg.validate()?;
        let initial_depth = snap_candidate_depth(cfg.max_draft_tokens);
        let mode = if cfg.deterministic {
            HybridSpecMode::DeterministicFixed {
                depth: initial_depth,
            }
        } else if cfg.warmup_steps > 0 && initial_depth > 0 {
            HybridSpecMode::Warmup {
                steps_remaining: cfg.warmup_steps,
                depth: initial_depth,
            }
        } else {
            HybridSpecMode::Active {
                current_depth: initial_depth,
                consecutive_zero_accepts: 0,
            }
        };
        Ok(Self {
            cfg,
            mode,
            logit_alpha: 1.1,
            logit_beta: 0.14,
            ema_accept_rate: 0.5,
            observations: 0,
            total_drafted: 0,
            total_accepted: 0,
        })
    }

    #[inline]
    pub fn mode(&self) -> HybridSpecMode {
        self.mode
    }

    #[inline]
    pub fn stats(&self) -> HybridSpecStats {
        HybridSpecStats {
            observations: self.observations,
            total_drafted: self.total_drafted,
            total_accepted: self.total_accepted,
            logit_alpha: self.logit_alpha,
            logit_beta: self.logit_beta,
            ema_accept_rate: self.ema_accept_rate,
        }
    }

    pub fn step_accept_prob(&self, step_idx: usize) -> f64 {
        let z = (self.logit_alpha - self.logit_beta * (step_idx as f64)).clamp(-12.0, 12.0);
        sigmoid_f64(z)
    }

    pub fn expected_tokens(&self, depth: usize) -> f64 {
        let mut expected = 1.0f64;
        let mut survival = 1.0f64;
        for k in 0..depth {
            survival *= self.step_accept_prob(k);
            expected += survival;
        }
        expected
    }

    pub fn relative_cost(&self, depth: usize) -> f64 {
        if depth == 0 {
            self.cfg.verify_cost_base
        } else {
            self.cfg.draft_overhead_ratio
                + self.cfg.verify_cost_base
                + self.cfg.verify_cost_per_tok * (depth as f64)
        }
    }

    pub fn throughput_score(&self, depth: usize) -> f64 {
        self.expected_tokens(depth) / self.relative_cost(depth)
    }

    fn bellman_optimal_depth(&self, cap: usize) -> usize {
        let mut best_depth = 0usize;
        let mut best_score = self.throughput_score(0);
        let mut checked_any_nonzero = false;
        for &cand in &HYBRIDSPEC_CANDIDATE_DEPTHS {
            if cand == 0 || cand > cap {
                continue;
            }
            checked_any_nonzero = true;
            let score = self.throughput_score(cand);
            if score > best_score {
                best_score = score;
                best_depth = cand;
            }
        }
        if !checked_any_nonzero && cap > 0 {
            let score = self.throughput_score(cap);
            if score > best_score {
                best_depth = cap;
            }
        }
        best_depth
    }

    pub fn select_depth(&self, remaining_budget: usize, active_batch_size: usize) -> usize {
        if remaining_budget <= 1 || self.cfg.max_draft_tokens == 0 {
            return 0;
        }
        let max_by_budget = remaining_budget.saturating_sub(1).min(self.cfg.max_draft_tokens);
        match self.mode {
            HybridSpecMode::DeterministicFixed { depth } => depth.min(max_by_budget),
            HybridSpecMode::Warmup { depth, .. } => {
                if active_batch_size > self.cfg.max_spec_batch {
                    0
                } else {
                    depth.min(max_by_budget)
                }
            }
            HybridSpecMode::Active { current_depth, .. } => {
                if active_batch_size > self.cfg.max_spec_batch {
                    0
                } else {
                    current_depth.min(max_by_budget)
                }
            }
            HybridSpecMode::Cooldown {
                steps_remaining,
                probe_depth,
            } => {
                if active_batch_size > self.cfg.max_spec_batch {
                    0
                } else if steps_remaining == 0 {
                    probe_depth.min(max_by_budget)
                } else {
                    0
                }
            }
        }
    }

    pub fn observe_outcome(&mut self, n_drafted: usize, n_accepted_in: usize) {
        let n_accepted = n_accepted_in.min(n_drafted);
        self.observations = self.observations.saturating_add(1);
        self.total_drafted = self.total_drafted.saturating_add(n_drafted as u64);
        self.total_accepted = self.total_accepted.saturating_add(n_accepted as u64);

        if let HybridSpecMode::DeterministicFixed { .. } = self.mode {
            return;
        }

        if n_drafted == 0 {
            if let HybridSpecMode::Cooldown {
                steps_remaining,
                probe_depth,
            } = self.mode
            {
                if steps_remaining > 1 {
                    self.mode = HybridSpecMode::Cooldown {
                        steps_remaining: steps_remaining - 1,
                        probe_depth,
                    };
                } else {
                    self.mode = HybridSpecMode::Cooldown {
                        steps_remaining: 0,
                        probe_depth,
                    };
                }
            }
            return;
        }

        let rate = (n_accepted as f64) / (n_drafted as f64);
        self.ema_accept_rate = 0.8 * self.ema_accept_rate + 0.2 * rate;

        let lr = self.cfg.learning_rate;
        let n_steps_observed = (n_accepted + 1).min(n_drafted);
        let scale = 1.0 / (n_steps_observed as f64);
        let mut grad_alpha = 0.0f64;
        let mut grad_beta = 0.0f64;
        for k in 0..n_steps_observed {
            let y = if k < n_accepted { 1.0 } else { 0.0 };
            let p = self.step_accept_prob(k);
            let err = y - p;
            grad_alpha += err;
            grad_beta -= err * (k as f64) * 0.25;
        }
        self.logit_alpha = (self.logit_alpha + lr * scale * grad_alpha).clamp(-4.0, 4.0);
        self.logit_beta = (self.logit_beta + lr * scale * grad_beta).clamp(0.0, 2.0);

        let opt_depth = self.bellman_optimal_depth(self.cfg.max_draft_tokens);
        let probe_depth = snap_candidate_depth(4.min(self.cfg.max_draft_tokens));

        self.mode = match self.mode {
            HybridSpecMode::DeterministicFixed { depth } => {
                HybridSpecMode::DeterministicFixed { depth }
            }
            HybridSpecMode::Warmup {
                steps_remaining,
                depth,
            } => {
                if steps_remaining > 1 {
                    HybridSpecMode::Warmup {
                        steps_remaining: steps_remaining - 1,
                        depth,
                    }
                } else {
                    HybridSpecMode::Active {
                        current_depth: opt_depth,
                        consecutive_zero_accepts: if n_accepted == 0 { 1 } else { 0 },
                    }
                }
            }
            HybridSpecMode::Active {
                consecutive_zero_accepts,
                ..
            } => {
                let zeros = if n_accepted == 0 {
                    consecutive_zero_accepts.saturating_add(1)
                } else {
                    0
                };
                if self.cfg.cooldown_trigger_zeros > 0 && zeros >= self.cfg.cooldown_trigger_zeros {
                    HybridSpecMode::Cooldown {
                        steps_remaining: self.cfg.cooldown_steps,
                        probe_depth,
                    }
                } else {
                    HybridSpecMode::Active {
                        current_depth: opt_depth,
                        consecutive_zero_accepts: zeros,
                    }
                }
            }
            HybridSpecMode::Cooldown { .. } => {
                if n_accepted > 0 {
                    HybridSpecMode::Active {
                        current_depth: opt_depth.max(probe_depth),
                        consecutive_zero_accepts: 0,
                    }
                } else {
                    HybridSpecMode::Cooldown {
                        steps_remaining: self.cfg.cooldown_steps,
                        probe_depth,
                    }
                }
            }
        };
    }

    pub fn verify_invariants(&self) -> Result<(), String> {
        self.cfg.validate()?;
        if !self.logit_alpha.is_finite() || !(-4.0..=4.0).contains(&self.logit_alpha) {
            return Err(format!("logit_alpha out of range: {}", self.logit_alpha));
        }
        if !self.logit_beta.is_finite() || !(0.0..=2.0).contains(&self.logit_beta) {
            return Err(format!("logit_beta out of range: {}", self.logit_beta));
        }
        if !self.ema_accept_rate.is_finite() || !(0.0..=1.0).contains(&self.ema_accept_rate) {
            return Err(format!(
                "ema_accept_rate out of range: {}",
                self.ema_accept_rate
            ));
        }
        if self.total_accepted > self.total_drafted {
            return Err(format!(
                "HybridSpec total_accepted {} > total_drafted {}",
                self.total_accepted, self.total_drafted
            ));
        }
        let allowed = |d: usize| HYBRIDSPEC_CANDIDATE_DEPTHS.contains(&d) || d == self.cfg.max_draft_tokens;
        match self.mode {
            HybridSpecMode::DeterministicFixed { depth }
            | HybridSpecMode::Warmup { depth, .. }
            | HybridSpecMode::Active {
                current_depth: depth,
                ..
            } => {
                if !allowed(depth) || depth > self.cfg.max_draft_tokens {
                    return Err(format!("invalid mode depth={depth}"));
                }
            }
            HybridSpecMode::Cooldown { probe_depth, .. } => {
                if !allowed(probe_depth) || probe_depth > self.cfg.max_draft_tokens {
                    return Err(format!("invalid probe_depth={probe_depth}"));
                }
            }
        }
        Ok(())
    }
}

fn snap_candidate_depth(cap: usize) -> usize {
    let mut best = 0usize;
    for &d in &HYBRIDSPEC_CANDIDATE_DEPTHS {
        if d <= cap {
            best = d;
        }
    }
    if best == 0 && cap > 0 {
        cap
    } else {
        best
    }
}
