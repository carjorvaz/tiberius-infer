pub const COMPACT_LOGITS_DEFAULT_CAP: usize = 4096;
pub const COMPACT_LOGITS_WITH_Z_MARGIN_SCALE: f32 = 12.0;

#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub max_tokens: usize,
    pub seed: u64,
    pub stop_tokens: Vec<i32>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 256,
            seed: 0x9E37_79B9_7F4A_7C15,
            stop_tokens: Vec::new(),
        }
    }
}

#[inline]
fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    if x == 0 {
        x = 0x517C_C1B7_2722_0A95;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

#[inline]
pub fn probs_entropy_nats(probs: &[(usize, f64)]) -> f32 {
    let mut h = 0.0f64;
    for &(_, p) in probs {
        if p > 1e-12 {
            h -= p * p.ln();
        }
    }
    if h.is_finite() && h >= 0.0 {
        h as f32
    } else {
        0.0
    }
}

pub fn compute_target_probs_compact(
    compact: &[(usize, f32)],
    params: &SamplingParams,
) -> Vec<(usize, f64)> {
    compute_target_probs_compact_with_z(compact, params, 0.0)
}

pub fn compact_row_covers_top_p(
    compact: &[(usize, f32)],
    params: &SamplingParams,
    sum_exp_all: f64,
) -> bool {
    if compact.is_empty() {
        return false;
    }
    if params.temperature <= 0.0 || params.top_k == 1 {
        return true;
    }
    if params.top_k > 1 {
        return compact.len() >= params.top_k;
    }
    if !sum_exp_all.is_finite() || sum_exp_all <= 0.0 {
        return false;
    }
    let inv_t = 1.0f32 / params.temperature.max(1e-5);
    let mut max_l = compact[0].1;
    for &(_, lg) in &compact[1..] {
        if lg > max_l {
            max_l = lg;
        }
    }
    if !max_l.is_finite() {
        return false;
    }
    let mut kept_sum = 0.0f64;
    for &(_, lg) in compact {
        kept_sum += (((lg - max_l) * inv_t) as f64).exp();
    }
    let top_p = params.top_p.clamp(1e-6, 1.0) as f64;
    if top_p >= 0.9999 {
        kept_sum >= 0.9999 * sum_exp_all
    } else {
        kept_sum >= (top_p + 1e-4).min(1.0) * sum_exp_all
    }
}

pub fn compute_target_probs_compact_with_z(
    compact: &[(usize, f32)],
    params: &SamplingParams,
    sum_exp_all: f64,
) -> Vec<(usize, f64)> {
    if compact.is_empty() {
        return Vec::new();
    }
    let inv_t = 1.0f32 / params.temperature.max(1e-5);
    let mut candidates: Vec<(usize, f32)> = compact.to_vec();
    if params.top_k > 0 && params.top_k < candidates.len() {
        candidates.select_nth_unstable_by(params.top_k - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        candidates.truncate(params.top_k);
    }
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let max_l = candidates[0].1;
    let cutoff = max_l - 25.0 / inv_t;
    if params.top_k == 0 {
        candidates.retain(|&(_, v)| v >= cutoff);
        if candidates.is_empty() {
            candidates.push(compact[0]);
        }
    }
    let mut probs = Vec::with_capacity(candidates.len());
    let mut psum = 0.0f64;
    for &(id, lg) in &candidates {
        let p = (((lg - max_l) * inv_t) as f64).exp();
        probs.push((id, p));
        psum += p;
    }
    if psum <= 0.0 {
        return vec![(candidates[0].0, 1.0)];
    }
    let denom = if params.top_k == 0 && sum_exp_all.is_finite() && sum_exp_all > psum {
        sum_exp_all
    } else {
        psum
    };
    let top_p = params.top_p.clamp(1e-6, 1.0) as f64;
    let mut cum = 0.0f64;
    let mut keep = probs.len();
    for (idx, &(_, p)) in probs.iter().enumerate() {
        cum += p / denom;
        if cum >= top_p {
            keep = idx + 1;
            break;
        }
    }
    probs.truncate(keep);
    let sub_sum: f64 = probs.iter().map(|x| x.1).sum();
    if sub_sum > 0.0 {
        for x in &mut probs {
            x.1 /= sub_sum;
        }
    }
    probs
}

pub fn sample_token_compact_with_entropy(
    compact: &[(usize, f32)],
    params: &SamplingParams,
    rng_state: &mut u64,
) -> (i32, Option<f32>) {
    sample_token_compact_with_entropy_and_z(compact, params, 0.0, rng_state)
}

pub fn sample_token_compact_with_entropy_and_z(
    compact: &[(usize, f32)],
    params: &SamplingParams,
    sum_exp_all: f64,
    rng_state: &mut u64,
) -> (i32, Option<f32>) {
    if compact.is_empty() {
        return (0, None);
    }
    if params.temperature <= 0.0 || params.top_k == 1 {
        let mut best_i = compact[0].0;
        let mut best_v = compact[0].1;
        for &(i, v) in &compact[1..] {
            if v > best_v || (v == best_v && i < best_i) {
                best_v = v;
                best_i = i;
            }
        }
        return (best_i as i32, None);
    }
    let inv_t = 1.0f32 / params.temperature.max(1e-5);
    let mut candidates: Vec<(usize, f32)> = compact.to_vec();
    if params.top_k > 0 && params.top_k < candidates.len() {
        candidates.select_nth_unstable_by(params.top_k - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        candidates.truncate(params.top_k);
    }
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let max_l = candidates[0].1;
    let cutoff = max_l - 25.0 / inv_t;
    if params.top_k == 0 {
        candidates.retain(|&(_, v)| v >= cutoff);
        if candidates.is_empty() {
            candidates.push(compact[0]);
        }
    }
    let mut probs = Vec::with_capacity(candidates.len());
    let mut psum = 0.0f64;
    for &(id, lg) in &candidates {
        let p = (((lg - max_l) * inv_t) as f64).exp();
        probs.push((id, p));
        psum += p;
    }
    if psum <= 0.0 {
        return (candidates[0].0 as i32, Some(0.0));
    }
    let denom = if params.top_k == 0 && sum_exp_all.is_finite() && sum_exp_all > psum {
        sum_exp_all
    } else {
        psum
    };
    let top_p = params.top_p.clamp(1e-6, 1.0) as f64;
    let mut cum = 0.0f64;
    let mut keep = probs.len();
    for (idx, &(_, p)) in probs.iter().enumerate() {
        cum += p / denom;
        if cum >= top_p {
            keep = idx + 1;
            break;
        }
    }
    let mut sub_sum = 0.0f64;
    let mut sum_p_ln_p = 0.0f64;
    for &(_, p) in &probs[..keep] {
        sub_sum += p;
        if p > 1e-30 {
            sum_p_ln_p += p * p.ln();
        }
    }
    let ent = if sub_sum > 0.0 {
        let h = sub_sum.ln() - sum_p_ln_p / sub_sum;
        if h.is_finite() && h >= 0.0 {
            h as f32
        } else {
            0.0
        }
    } else {
        0.0
    };
    let u = ((next_u64(rng_state) >> 11) as f64) / ((1u64 << 53) as f64) * sub_sum;
    let mut acc = 0.0f64;
    for &(id, p) in &probs[..keep] {
        acc += p;
        if acc >= u {
            return (id as i32, Some(ent));
        }
    }
    (probs[keep - 1].0 as i32, Some(ent))
}

pub fn sample_token_compact(
    compact: &[(usize, f32)],
    params: &SamplingParams,
    rng_state: &mut u64,
) -> i32 {
    sample_token_compact_with_entropy(compact, params, rng_state).0
}

pub fn sample_token_with_entropy(
    logits: &[f32],
    params: &SamplingParams,
    rng_state: &mut u64,
) -> (i32, Option<f32>) {
    if logits.is_empty() {
        return (0, None);
    }
    if params.temperature <= 0.0 || params.top_k == 1 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return (best_i as i32, None);
    }

    let inv_t = 1.0f32 / params.temperature.max(1e-5);
    let mut candidates: Vec<(usize, f32)> = if params.top_k > 0 && params.top_k < logits.len() {
        let mut all: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        all.select_nth_unstable_by(params.top_k - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        all.truncate(params.top_k);
        all
    } else {
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let cutoff = max_l - 25.0 / inv_t;
        let mut filtered: Vec<(usize, f32)> = logits
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, v)| v >= cutoff)
            .collect();
        if filtered.is_empty() {
            filtered.push((0, logits[0]));
        }
        filtered
    };

    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let max_l = candidates[0].1;
    let mut probs = Vec::with_capacity(candidates.len());
    let mut psum = 0.0f64;
    for &(id, lg) in &candidates {
        let p = (((lg - max_l) * inv_t) as f64).exp();
        probs.push((id, p));
        psum += p;
    }
    if psum <= 0.0 {
        return (candidates[0].0 as i32, Some(0.0));
    }
    let top_p = params.top_p.clamp(1e-6, 1.0) as f64;
    let mut cum = 0.0f64;
    let mut keep = probs.len();
    for (idx, &(_, p)) in probs.iter().enumerate() {
        cum += p / psum;
        if cum >= top_p {
            keep = idx + 1;
            break;
        }
    }
    let mut sub_sum = 0.0f64;
    let mut sum_p_ln_p = 0.0f64;
    for &(_, p) in &probs[..keep] {
        sub_sum += p;
        if p > 1e-30 {
            sum_p_ln_p += p * p.ln();
        }
    }
    let ent = if sub_sum > 0.0 {
        let h = sub_sum.ln() - sum_p_ln_p / sub_sum;
        if h.is_finite() && h >= 0.0 {
            h as f32
        } else {
            0.0
        }
    } else {
        0.0
    };
    let u = ((next_u64(rng_state) >> 11) as f64) / ((1u64 << 53) as f64) * sub_sum;
    let mut acc = 0.0f64;
    for &(id, p) in &probs[..keep] {
        acc += p;
        if acc >= u {
            return (id as i32, Some(ent));
        }
    }
    (probs[keep - 1].0 as i32, Some(ent))
}

pub fn sample_token(logits: &[f32], params: &SamplingParams, rng_state: &mut u64) -> i32 {
    sample_token_with_entropy(logits, params, rng_state).0
}

#[derive(Clone, Debug)]
pub struct DraftCandidate {
    pub token_id: i32,
    pub q_dist: Vec<(i32, f32)>,
}

pub fn compute_target_probs(logits: &[f32], params: &SamplingParams) -> Vec<(usize, f64)> {
    if logits.is_empty() {
        return Vec::new();
    }
    let inv_t = 1.0f32 / params.temperature.max(1e-5);
    let mut candidates: Vec<(usize, f32)> = if params.top_k > 0 && params.top_k < logits.len() {
        let mut all: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        all.select_nth_unstable_by(params.top_k - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        all.truncate(params.top_k);
        all
    } else {
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let cutoff = max_l - 25.0 / inv_t;
        let mut filtered: Vec<(usize, f32)> = logits
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, v)| v >= cutoff)
            .collect();
        if filtered.is_empty() {
            filtered.push((0, logits[0]));
        }
        filtered
    };
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let max_l = candidates[0].1;
    let mut probs: Vec<(usize, f64)> = Vec::with_capacity(candidates.len());
    let mut psum = 0.0f64;
    for &(id, lg) in &candidates {
        let p = (((lg - max_l) * inv_t) as f64).exp();
        probs.push((id, p));
        psum += p;
    }
    if psum <= 0.0 {
        return vec![(candidates[0].0, 1.0)];
    }
    let top_p = params.top_p.clamp(1e-6, 1.0) as f64;
    let mut cum = 0.0f64;
    let mut keep = probs.len();
    for (idx, &(_, p)) in probs.iter().enumerate() {
        cum += p / psum;
        if cum >= top_p {
            keep = idx + 1;
            break;
        }
    }
    probs.truncate(keep);
    let sub_sum: f64 = probs.iter().map(|x| x.1).sum();
    if sub_sum > 0.0 {
        for x in &mut probs {
            x.1 /= sub_sum;
        }
    }
    probs
}

pub fn specinfer_verify_step_probs(
    p_vec: &[(usize, f64)],
    draft: &DraftCandidate,
    rng_state: &mut u64,
) -> (bool, i32) {
    if p_vec.is_empty() {
        return (false, 0);
    }
    let p_draft_tok = p_vec
        .iter()
        .find(|&&(id, _)| id as i32 == draft.token_id)
        .map(|&(_, p)| p)
        .unwrap_or(0.0);
    let q_draft_tok = draft
        .q_dist
        .iter()
        .find(|&&(id, _)| id == draft.token_id)
        .map(|&(_, q)| q as f64)
        .unwrap_or(0.0);
    let accept_prob = if q_draft_tok > 0.0 {
        (p_draft_tok / q_draft_tok).min(1.0)
    } else if p_draft_tok > 0.0 {
        1.0
    } else {
        0.0
    };
    let u = ((next_u64(rng_state) >> 11) as f64) / ((1u64 << 53) as f64);
    if u <= accept_prob {
        return (true, draft.token_id);
    }
    let mut rem: Vec<(usize, f64)> = Vec::with_capacity(p_vec.len());
    let mut rsum = 0.0f64;
    for &(id, p) in p_vec {
        let q = draft
            .q_dist
            .iter()
            .find(|&&(qid, _)| qid == id as i32)
            .map(|&(_, qv)| qv as f64)
            .unwrap_or(0.0);
        let d = (p - q).max(0.0);
        if d > 0.0 {
            rem.push((id, d));
            rsum += d;
        }
    }
    if rsum <= 0.0 {
        return (false, p_vec[0].0 as i32);
    }
    let u2 = ((next_u64(rng_state) >> 11) as f64) / ((1u64 << 53) as f64) * rsum;
    let mut acc = 0.0f64;
    for &(id, d) in &rem {
        acc += d;
        if acc >= u2 {
            return (false, id as i32);
        }
    }
    let fallback = rem.last().map(|&(id, _)| id as i32).unwrap_or(p_vec[0].0 as i32);
    (false, fallback)
}

pub fn specinfer_verify_step(
    target_logits: &[f32],
    draft: &DraftCandidate,
    params: &SamplingParams,
    rng_state: &mut u64,
) -> (bool, i32) {
    let p_vec = compute_target_probs(target_logits, params);
    specinfer_verify_step_probs(&p_vec, draft, rng_state)
}

#[derive(Clone, Debug)]
pub enum LogitRow {
    Full(Vec<f32>),
    Compact(Vec<(usize, f32)>),
    CompactWithZ {
        pairs: Vec<(usize, f32)>,
        sum_exp_all: f64,
    },
}

pub(crate) enum StepLogits {
    Flat { data: Vec<f32>, vocab: usize },
    Rows(Vec<LogitRow>),
}

impl StepLogits {
    #[inline]
    pub(crate) fn sample_with_entropy(
        &self,
        row_idx: usize,
        params: &SamplingParams,
        rng_state: &mut u64,
    ) -> (i32, Option<f32>) {
        match self {
            Self::Flat { data, vocab } => {
                let row = &data[row_idx * *vocab..(row_idx + 1) * *vocab];
                sample_token_with_entropy(row, params, rng_state)
            }
            Self::Rows(rows) => match &rows[row_idx] {
                LogitRow::Full(v) => sample_token_with_entropy(v, params, rng_state),
                LogitRow::Compact(c) => sample_token_compact_with_entropy(c, params, rng_state),
                LogitRow::CompactWithZ { pairs, sum_exp_all } => {
                    sample_token_compact_with_entropy_and_z(pairs, params, *sum_exp_all, rng_state)
                }
            },
        }
    }

    #[inline]
    pub(crate) fn sample(&self, row_idx: usize, params: &SamplingParams, rng_state: &mut u64) -> i32 {
        self.sample_with_entropy(row_idx, params, rng_state).0
    }

    #[inline]
    pub(crate) fn compute_probs(&self, row_idx: usize, params: &SamplingParams) -> Vec<(usize, f64)> {
        match self {
            Self::Flat { data, vocab } => {
                let row = &data[row_idx * *vocab..(row_idx + 1) * *vocab];
                compute_target_probs(row, params)
            }
            Self::Rows(rows) => match &rows[row_idx] {
                LogitRow::Full(v) => compute_target_probs(v, params),
                LogitRow::Compact(c) => compute_target_probs_compact(c, params),
                LogitRow::CompactWithZ { pairs, sum_exp_all } => {
                    compute_target_probs_compact_with_z(pairs, params, *sum_exp_all)
                }
            },
        }
    }
}

#[inline]
pub(crate) fn logit_row_margin(params: &SamplingParams) -> f32 {
    if params.temperature <= 0.0 || params.top_k == 1 {
        0.0
    } else {
        25.0 * params.temperature.max(1e-5) + 1e-3
    }
}

#[inline]
pub fn logit_row_margin_with_z(params: &SamplingParams) -> f32 {
    if params.temperature <= 0.0 || params.top_k == 1 {
        0.0
    } else if params.top_k == 0 && params.top_p < 0.9999 {
        COMPACT_LOGITS_WITH_Z_MARGIN_SCALE * params.temperature.max(1e-5) + 1e-3
    } else {
        25.0 * params.temperature.max(1e-5) + 1e-3
    }
}

#[inline]
pub(crate) fn logit_row_min_count(params: &SamplingParams) -> usize {
    if params.temperature > 0.0 && params.top_k > 1 {
        params.top_k
    } else {
        1
    }
}
