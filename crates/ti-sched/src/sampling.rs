use std::collections::BTreeMap;

pub const COMPACT_LOGITS_DEFAULT_CAP: usize = 4096;
pub const COMPACT_LOGITS_WITH_Z_MARGIN_SCALE: f32 = 12.0;
pub const CONTRASTIVE_BETA_MAX: f32 = 10.0;
pub const CONTRASTIVE_PROB_FLOOR: f32 = 1e-6;

#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub max_tokens: usize,
    pub seed: u64,
    pub stop_tokens: Vec<i32>,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub contrastive_beta: f32,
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
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            contrastive_beta: 0.0,
        }
    }
}

impl SamplingParams {
    #[inline]
    pub fn has_repetition_penalty(&self) -> bool {
        self.repetition_penalty.is_finite()
            && self.repetition_penalty > 0.0
            && self.repetition_penalty != 1.0
    }

    #[inline]
    pub fn has_presence_or_frequency_penalty(&self) -> bool {
        let pres_active = self.presence_penalty.is_finite() && self.presence_penalty != 0.0;
        let freq_active = self.frequency_penalty.is_finite() && self.frequency_penalty != 0.0;
        pres_active || freq_active
    }

    #[inline]
    pub fn has_penalties(&self) -> bool {
        self.has_repetition_penalty() || self.has_presence_or_frequency_penalty()
    }

    #[inline]
    pub fn has_contrastive_beta(&self) -> bool {
        self.contrastive_beta.is_finite() && self.contrastive_beta > 0.0
    }
}

#[inline]
pub fn apply_sampling_penalties_to_logit_split(
    logit: f32,
    total_count: u32,
    gen_count: u32,
    params: &SamplingParams,
) -> f32 {
    if (total_count == 0 && gen_count == 0) || !logit.is_finite() {
        return logit;
    }
    let mut v = logit;
    if total_count > 0 && params.has_repetition_penalty() {
        if v <= 0.0 {
            v *= params.repetition_penalty;
        } else {
            v /= params.repetition_penalty;
        }
    }
    if gen_count > 0 {
        if params.frequency_penalty.is_finite() && params.frequency_penalty != 0.0 {
            v -= (gen_count as f32) * params.frequency_penalty;
        }
        if params.presence_penalty.is_finite() && params.presence_penalty != 0.0 {
            v -= params.presence_penalty;
        }
    }
    v
}

#[inline]
pub fn apply_sampling_penalties_to_logit(logit: f32, count: u32, params: &SamplingParams) -> f32 {
    apply_sampling_penalties_to_logit_split(logit, count, count, params)
}

#[derive(Clone, Debug, Default)]
pub struct PenaltyTracker {
    track_total: bool,
    track_gen: bool,
    counts: BTreeMap<usize, (u32, u32)>,
}

impl PenaltyTracker {
    pub fn new(params: &SamplingParams, prompt_tokens: &[i32]) -> Self {
        let track_total = params.has_repetition_penalty();
        let track_gen = params.has_presence_or_frequency_penalty();
        if !track_total && !track_gen {
            return Self {
                track_total: false,
                track_gen: false,
                counts: BTreeMap::new(),
            };
        }
        let mut counts = BTreeMap::new();
        if track_total {
            for &t in prompt_tokens {
                if let Ok(tid) = usize::try_from(t) {
                    let entry = counts.entry(tid).or_insert((0u32, 0u32));
                    entry.0 = entry.0.saturating_add(1);
                }
            }
        }
        Self {
            track_total,
            track_gen,
            counts,
        }
    }

    pub fn from_split(
        params: &SamplingParams,
        prompt_tokens: &[i32],
        generated_tokens: &[i32],
    ) -> Self {
        let mut tracker = Self::new(params, prompt_tokens);
        tracker.observe_generated_slice(generated_tokens);
        tracker
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.track_total || self.track_gen
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.counts.is_empty()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.counts.len()
    }

    #[inline]
    pub fn observe_generated(&mut self, tok: i32) {
        if !self.track_total && !self.track_gen {
            return;
        }
        let Ok(tid) = usize::try_from(tok) else {
            return;
        };
        let entry = self.counts.entry(tid).or_insert((0u32, 0u32));
        if self.track_total {
            entry.0 = entry.0.saturating_add(1);
        }
        if self.track_gen {
            entry.1 = entry.1.saturating_add(1);
        }
    }

    #[inline]
    pub fn observe_generated_slice(&mut self, toks: &[i32]) {
        if !self.track_total && !self.track_gen {
            return;
        }
        for &tok in toks {
            self.observe_generated(tok);
        }
    }

    #[inline]
    pub fn counts_for(&self, tid: usize) -> (u32, u32) {
        self.counts.get(&tid).copied().unwrap_or((0, 0))
    }

    #[inline]
    fn counts_with_extra(&self, tid: usize, extra_gen: &[i32]) -> (u32, u32) {
        let (mut total, mut gen) = self.counts_for(tid);
        for &t in extra_gen {
            if t >= 0 && (t as usize) == tid {
                if self.track_total {
                    total = total.saturating_add(1);
                }
                if self.track_gen {
                    gen = gen.saturating_add(1);
                }
            }
        }
        (total, gen)
    }
}

enum ExtraCounts {
    Inline {
        buf: [(usize, u32); 8],
        len: usize,
    },
    Heap(Vec<(usize, u32)>),
}

impl ExtraCounts {
    fn from_slice(extra_gen: &[i32]) -> Self {
        if extra_gen.is_empty() {
            return Self::Inline {
                buf: [(0, 0); 8],
                len: 0,
            };
        }
        if extra_gen.len() <= 8 {
            let mut ids = [0usize; 8];
            let mut n = 0usize;
            for &t in extra_gen {
                if let Ok(tid) = usize::try_from(t) {
                    ids[n] = tid;
                    n += 1;
                }
            }
            for i in 1..n {
                let key = ids[i];
                let mut j = i;
                while j > 0 && ids[j - 1] > key {
                    ids[j] = ids[j - 1];
                    j -= 1;
                }
                ids[j] = key;
            }
            let mut buf = [(0usize, 0u32); 8];
            let mut len = 0usize;
            for &tid in &ids[..n] {
                if len > 0 && buf[len - 1].0 == tid {
                    buf[len - 1].1 = buf[len - 1].1.saturating_add(1);
                } else {
                    buf[len] = (tid, 1);
                    len += 1;
                }
            }
            Self::Inline { buf, len }
        } else {
            let mut sorted: Vec<usize> = extra_gen
                .iter()
                .filter_map(|&t| usize::try_from(t).ok())
                .collect();
            sorted.sort_unstable();
            let mut out: Vec<(usize, u32)> = Vec::new();
            for tid in sorted {
                if let Some(last) = out.last_mut() {
                    if last.0 == tid {
                        last.1 = last.1.saturating_add(1);
                        continue;
                    }
                }
                out.push((tid, 1));
            }
            Self::Heap(out)
        }
    }

    #[inline]
    fn as_slice(&self) -> &[(usize, u32)] {
        match self {
            Self::Inline { buf, len } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

#[inline]
fn next_tracker_counts<'a, I>(iter: &mut core::iter::Peekable<I>, i: usize) -> (u32, u32)
where
    I: Iterator<Item = (&'a usize, &'a (u32, u32))>,
{
    while let Some(&(&tid, _)) = iter.peek() {
        if tid < i {
            iter.next();
        } else {
            break;
        }
    }
    if let Some(&(&tid, &(total, gen))) = iter.peek() {
        if tid == i {
            return (total, gen);
        }
    }
    (0, 0)
}

#[inline]
fn next_extra_count(extra_sorted: &[(usize, u32)], e_idx: &mut usize, i: usize) -> u32 {
    while *e_idx < extra_sorted.len() && extra_sorted[*e_idx].0 < i {
        *e_idx += 1;
    }
    if *e_idx < extra_sorted.len() && extra_sorted[*e_idx].0 == i {
        extra_sorted[*e_idx].1
    } else {
        0
    }
}

#[inline]
fn penalized_at(
    raw: f32,
    base: (u32, u32),
    extra: u32,
    track_total: bool,
    track_gen: bool,
    params: &SamplingParams,
) -> f32 {
    let total = if track_total {
        base.0.saturating_add(extra)
    } else {
        base.0
    };
    let gen = if track_gen {
        base.1.saturating_add(extra)
    } else {
        base.1
    };
    if total == 0 && gen == 0 {
        raw
    } else {
        apply_sampling_penalties_to_logit_split(raw, total, gen, params)
    }
}

pub fn apply_sampling_penalties_split(
    logits: &mut [f32],
    prompt: &[i32],
    generated: &[i32],
    params: &SamplingParams,
) {
    if logits.is_empty() || !params.has_penalties() || (prompt.is_empty() && generated.is_empty()) {
        return;
    }
    let tracker = PenaltyTracker::from_split(params, prompt, generated);
    for (&tid, &(total, gen)) in &tracker.counts {
        if tid < logits.len() {
            logits[tid] = apply_sampling_penalties_to_logit_split(logits[tid], total, gen, params);
        }
    }
}

pub fn apply_sampling_penalties(logits: &mut [f32], history: &[i32], params: &SamplingParams) {
    apply_sampling_penalties_split(logits, &[], history, params);
}

pub fn apply_sampling_penalties_compact_split(
    compact: &mut [(usize, f32)],
    prompt: &[i32],
    generated: &[i32],
    params: &SamplingParams,
) {
    if compact.is_empty() || !params.has_penalties() || (prompt.is_empty() && generated.is_empty())
    {
        return;
    }
    let tracker = PenaltyTracker::from_split(params, prompt, generated);
    if tracker.is_empty() {
        return;
    }
    for (tid, lg) in compact.iter_mut() {
        let (total, gen) = tracker.counts_for(*tid);
        if total > 0 || gen > 0 {
            *lg = apply_sampling_penalties_to_logit_split(*lg, total, gen, params);
        }
    }
}

pub fn apply_sampling_penalties_compact(
    compact: &mut [(usize, f32)],
    history: &[i32],
    params: &SamplingParams,
) {
    apply_sampling_penalties_compact_split(compact, &[], history, params);
}

fn adjust_compact_with_tracker(
    compact: &[(usize, f32)],
    tracker: &PenaltyTracker,
    extra_gen: &[i32],
    params: &SamplingParams,
    sum_exp_all: f64,
) -> (Vec<(usize, f32)>, f64) {
    let raw_max = compact
        .iter()
        .map(|&(_, v)| v)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut adjusted = compact.to_vec();
    for (tid, lg) in adjusted.iter_mut() {
        let (total, gen) = tracker.counts_with_extra(*tid, extra_gen);
        if total > 0 || gen > 0 {
            *lg = apply_sampling_penalties_to_logit_split(*lg, total, gen, params);
        }
    }
    if params.temperature <= 0.0
        || params.top_k == 1
        || !sum_exp_all.is_finite()
        || sum_exp_all <= 0.0
        || !raw_max.is_finite()
    {
        return (adjusted, 0.0);
    }
    let inv_t = 1.0f32 / params.temperature.max(1e-5);
    let mut kept_raw_sum = 0.0f64;
    for &(_, lg) in compact {
        kept_raw_sum += (((lg - raw_max) * inv_t) as f64).exp();
    }
    let tail_raw = (sum_exp_all - kept_raw_sum).max(0.0);
    let new_max = adjusted
        .iter()
        .map(|&(_, v)| v)
        .fold(f32::NEG_INFINITY, f32::max);
    if !new_max.is_finite() {
        return (adjusted, 0.0);
    }
    let mut new_kept_sum = 0.0f64;
    for &(_, lg) in &adjusted {
        new_kept_sum += (((lg - new_max) * inv_t) as f64).exp();
    }
    let tail_shifted = if tail_raw > 0.0 {
        tail_raw * (((raw_max - new_max) * inv_t) as f64).exp()
    } else {
        0.0
    };
    let adj_z = new_kept_sum + tail_shifted;
    let final_z = if adj_z.is_finite() && adj_z > 0.0 {
        adj_z
    } else {
        0.0
    };
    (adjusted, final_z)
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

pub fn sample_token_with_entropy_and_tracker(
    logits: &[f32],
    tracker: &PenaltyTracker,
    extra_gen: &[i32],
    params: &SamplingParams,
    rng_state: &mut u64,
) -> (i32, Option<f32>) {
    if logits.is_empty() {
        return (0, None);
    }
    if !params.has_penalties() || (tracker.is_empty() && extra_gen.is_empty()) {
        return sample_token_with_entropy(logits, params, rng_state);
    }
    let track_total = params.has_repetition_penalty();
    let track_gen = params.has_presence_or_frequency_penalty();
    let extra_counts = ExtraCounts::from_slice(extra_gen);
    let extra_slice = extra_counts.as_slice();
    if tracker.is_empty() && extra_slice.is_empty() {
        return sample_token_with_entropy(logits, params, rng_state);
    }

    if params.temperature <= 0.0 || params.top_k == 1 {
        let mut iter = tracker.counts.iter().peekable();
        let mut e_idx = 0usize;
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &raw) in logits.iter().enumerate() {
            let base = next_tracker_counts(&mut iter, i);
            let ex = next_extra_count(extra_slice, &mut e_idx, i);
            let v = penalized_at(raw, base, ex, track_total, track_gen, params);
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return (best_i as i32, None);
    }

    let inv_t = 1.0f32 / params.temperature.max(1e-5);
    let mut candidates: Vec<(usize, f32)> = if params.top_k > 0 && params.top_k < logits.len() {
        let mut iter = tracker.counts.iter().peekable();
        let mut e_idx = 0usize;
        let mut all: Vec<(usize, f32)> = Vec::with_capacity(logits.len());
        for (i, &raw) in logits.iter().enumerate() {
            let base = next_tracker_counts(&mut iter, i);
            let ex = next_extra_count(extra_slice, &mut e_idx, i);
            let v = penalized_at(raw, base, ex, track_total, track_gen, params);
            all.push((i, v));
        }
        all.select_nth_unstable_by(params.top_k - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        all.truncate(params.top_k);
        all
    } else {
        let mut iter = tracker.counts.iter().peekable();
        let mut e_idx = 0usize;
        let mut max_l = f32::NEG_INFINITY;
        for (i, &raw) in logits.iter().enumerate() {
            let base = next_tracker_counts(&mut iter, i);
            let ex = next_extra_count(extra_slice, &mut e_idx, i);
            let v = penalized_at(raw, base, ex, track_total, track_gen, params);
            if v > max_l {
                max_l = v;
            }
        }
        let cutoff = max_l - 25.0 / inv_t;
        let mut iter = tracker.counts.iter().peekable();
        let mut e_idx = 0usize;
        let mut filtered: Vec<(usize, f32)> = Vec::new();
        for (i, &raw) in logits.iter().enumerate() {
            let base = next_tracker_counts(&mut iter, i);
            let ex = next_extra_count(extra_slice, &mut e_idx, i);
            let v = penalized_at(raw, base, ex, track_total, track_gen, params);
            if v >= cutoff {
                filtered.push((i, v));
            }
        }
        if filtered.is_empty() {
            let (total0, gen0) = tracker.counts_with_extra(0, extra_gen);
            let v0 = apply_sampling_penalties_to_logit_split(logits[0], total0, gen0, params);
            filtered.push((0, v0));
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

pub fn sample_token_with_entropy_and_split_history(
    logits: &[f32],
    prompt: &[i32],
    generated: &[i32],
    params: &SamplingParams,
    rng_state: &mut u64,
) -> (i32, Option<f32>) {
    if !params.has_penalties() || (prompt.is_empty() && generated.is_empty()) {
        return sample_token_with_entropy(logits, params, rng_state);
    }
    let tracker = PenaltyTracker::from_split(params, prompt, generated);
    sample_token_with_entropy_and_tracker(logits, &tracker, &[], params, rng_state)
}

pub fn sample_token_with_entropy_and_history(
    logits: &[f32],
    history: &[i32],
    params: &SamplingParams,
    rng_state: &mut u64,
) -> (i32, Option<f32>) {
    sample_token_with_entropy_and_split_history(logits, &[], history, params, rng_state)
}

pub fn sample_token_with_split_history(
    logits: &[f32],
    prompt: &[i32],
    generated: &[i32],
    params: &SamplingParams,
    rng_state: &mut u64,
) -> i32 {
    sample_token_with_entropy_and_split_history(logits, prompt, generated, params, rng_state).0
}

pub fn sample_token_with_history(
    logits: &[f32],
    history: &[i32],
    params: &SamplingParams,
    rng_state: &mut u64,
) -> i32 {
    sample_token_with_entropy_and_history(logits, history, params, rng_state).0
}

pub fn sample_token_compact_with_entropy_and_tracker(
    compact: &[(usize, f32)],
    tracker: &PenaltyTracker,
    extra_gen: &[i32],
    params: &SamplingParams,
    sum_exp_all: f64,
    rng_state: &mut u64,
) -> (i32, Option<f32>) {
    if compact.is_empty() {
        return (0, None);
    }
    if !params.has_penalties() || (tracker.is_empty() && extra_gen.is_empty()) {
        return sample_token_compact_with_entropy_and_z(compact, params, sum_exp_all, rng_state);
    }
    let (adjusted, adj_z) =
        adjust_compact_with_tracker(compact, tracker, extra_gen, params, sum_exp_all);
    sample_token_compact_with_entropy_and_z(&adjusted, params, adj_z, rng_state)
}

pub fn sample_token_compact_with_entropy_and_split_history(
    compact: &[(usize, f32)],
    prompt: &[i32],
    generated: &[i32],
    params: &SamplingParams,
    sum_exp_all: f64,
    rng_state: &mut u64,
) -> (i32, Option<f32>) {
    if !params.has_penalties() || (prompt.is_empty() && generated.is_empty()) {
        return sample_token_compact_with_entropy_and_z(compact, params, sum_exp_all, rng_state);
    }
    let tracker = PenaltyTracker::from_split(params, prompt, generated);
    sample_token_compact_with_entropy_and_tracker(
        compact,
        &tracker,
        &[],
        params,
        sum_exp_all,
        rng_state,
    )
}

pub fn sample_token_compact_with_entropy_and_history(
    compact: &[(usize, f32)],
    history: &[i32],
    params: &SamplingParams,
    sum_exp_all: f64,
    rng_state: &mut u64,
) -> (i32, Option<f32>) {
    sample_token_compact_with_entropy_and_split_history(
        compact,
        &[],
        history,
        params,
        sum_exp_all,
        rng_state,
    )
}

pub fn compute_target_probs_with_tracker(
    logits: &[f32],
    tracker: &PenaltyTracker,
    extra_gen: &[i32],
    params: &SamplingParams,
) -> Vec<(usize, f64)> {
    if logits.is_empty() {
        return Vec::new();
    }
    if !params.has_penalties() || (tracker.is_empty() && extra_gen.is_empty()) {
        return compute_target_probs(logits, params);
    }
    let track_total = params.has_repetition_penalty();
    let track_gen = params.has_presence_or_frequency_penalty();
    let extra_counts = ExtraCounts::from_slice(extra_gen);
    let extra_slice = extra_counts.as_slice();
    if tracker.is_empty() && extra_slice.is_empty() {
        return compute_target_probs(logits, params);
    }
    let inv_t = 1.0f32 / params.temperature.max(1e-5);
    let mut candidates: Vec<(usize, f32)> = if params.top_k > 0 && params.top_k < logits.len() {
        let mut iter = tracker.counts.iter().peekable();
        let mut e_idx = 0usize;
        let mut all: Vec<(usize, f32)> = Vec::with_capacity(logits.len());
        for (i, &raw) in logits.iter().enumerate() {
            let base = next_tracker_counts(&mut iter, i);
            let ex = next_extra_count(extra_slice, &mut e_idx, i);
            let v = penalized_at(raw, base, ex, track_total, track_gen, params);
            all.push((i, v));
        }
        all.select_nth_unstable_by(params.top_k - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        all.truncate(params.top_k);
        all
    } else {
        let mut iter = tracker.counts.iter().peekable();
        let mut e_idx = 0usize;
        let mut max_l = f32::NEG_INFINITY;
        for (i, &raw) in logits.iter().enumerate() {
            let base = next_tracker_counts(&mut iter, i);
            let ex = next_extra_count(extra_slice, &mut e_idx, i);
            let v = penalized_at(raw, base, ex, track_total, track_gen, params);
            if v > max_l {
                max_l = v;
            }
        }
        let cutoff = max_l - 25.0 / inv_t;
        let mut iter = tracker.counts.iter().peekable();
        let mut e_idx = 0usize;
        let mut filtered: Vec<(usize, f32)> = Vec::new();
        for (i, &raw) in logits.iter().enumerate() {
            let base = next_tracker_counts(&mut iter, i);
            let ex = next_extra_count(extra_slice, &mut e_idx, i);
            let v = penalized_at(raw, base, ex, track_total, track_gen, params);
            if v >= cutoff {
                filtered.push((i, v));
            }
        }
        if filtered.is_empty() {
            let (total0, gen0) = tracker.counts_with_extra(0, extra_gen);
            let v0 = apply_sampling_penalties_to_logit_split(logits[0], total0, gen0, params);
            filtered.push((0, v0));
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

pub fn compute_target_probs_with_split_history(
    logits: &[f32],
    prompt: &[i32],
    generated: &[i32],
    params: &SamplingParams,
) -> Vec<(usize, f64)> {
    if !params.has_penalties() || (prompt.is_empty() && generated.is_empty()) {
        return compute_target_probs(logits, params);
    }
    let tracker = PenaltyTracker::from_split(params, prompt, generated);
    compute_target_probs_with_tracker(logits, &tracker, &[], params)
}

pub fn compute_target_probs_with_history(
    logits: &[f32],
    history: &[i32],
    params: &SamplingParams,
) -> Vec<(usize, f64)> {
    compute_target_probs_with_split_history(logits, &[], history, params)
}

pub fn compute_target_probs_compact_with_z_and_tracker(
    compact: &[(usize, f32)],
    tracker: &PenaltyTracker,
    extra_gen: &[i32],
    params: &SamplingParams,
    sum_exp_all: f64,
) -> Vec<(usize, f64)> {
    if compact.is_empty() {
        return Vec::new();
    }
    if !params.has_penalties() || (tracker.is_empty() && extra_gen.is_empty()) {
        return compute_target_probs_compact_with_z(compact, params, sum_exp_all);
    }
    let (adjusted, adj_z) =
        adjust_compact_with_tracker(compact, tracker, extra_gen, params, sum_exp_all);
    compute_target_probs_compact_with_z(&adjusted, params, adj_z)
}

pub fn compute_target_probs_compact_with_z_and_split_history(
    compact: &[(usize, f32)],
    prompt: &[i32],
    generated: &[i32],
    params: &SamplingParams,
    sum_exp_all: f64,
) -> Vec<(usize, f64)> {
    if !params.has_penalties() || (prompt.is_empty() && generated.is_empty()) {
        return compute_target_probs_compact_with_z(compact, params, sum_exp_all);
    }
    let tracker = PenaltyTracker::from_split(params, prompt, generated);
    compute_target_probs_compact_with_z_and_tracker(compact, &tracker, &[], params, sum_exp_all)
}

pub fn compute_target_probs_compact_with_z_and_history(
    compact: &[(usize, f32)],
    history: &[i32],
    params: &SamplingParams,
    sum_exp_all: f64,
) -> Vec<(usize, f64)> {
    compute_target_probs_compact_with_z_and_split_history(
        compact,
        &[],
        history,
        params,
        sum_exp_all,
    )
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
    let fallback = rem
        .last()
        .map(|&(id, _)| id as i32)
        .unwrap_or(p_vec[0].0 as i32);
    (false, fallback)
}

pub fn specinfer_verify_step(
    target_logits: &[f32],
    draft: &DraftCandidate,
    params: &SamplingParams,
    rng_state: &mut u64,
) -> (bool, i32) {
    let p_vec = if params.has_contrastive_beta() {
        let adjusted =
            apply_contrastive_draft_candidate(target_logits, draft, params.contrastive_beta);
        compute_target_probs(&adjusted, params)
    } else {
        compute_target_probs(target_logits, params)
    };
    specinfer_verify_step_probs(&p_vec, draft, rng_state)
}

pub fn apply_contrastive_logits_in_place(
    target_logits: &mut [f32],
    draft_logits: &[f32],
    beta: f32,
) {
    if !beta.is_finite() || beta <= 0.0 || target_logits.is_empty() || draft_logits.is_empty() {
        return;
    }
    let n = target_logits.len().min(draft_logits.len());
    for i in 0..n {
        let t = target_logits[i];
        let d = draft_logits[i];
        if t.is_finite() && d.is_finite() {
            target_logits[i] = t - beta * d;
        }
    }
}

pub fn apply_contrastive_logits(
    target_logits: &[f32],
    draft_logits: &[f32],
    beta: f32,
) -> Vec<f32> {
    let mut out = target_logits.to_vec();
    apply_contrastive_logits_in_place(&mut out, draft_logits, beta);
    out
}

pub fn apply_contrastive_draft_candidate_in_place(
    target_logits: &mut [f32],
    draft: &DraftCandidate,
    beta: f32,
) {
    if !beta.is_finite() || beta <= 0.0 || target_logits.is_empty() {
        return;
    }
    let vocab = target_logits.len();
    let mut valid_count = 0usize;
    let mut min_q = f32::INFINITY;
    for &(id, q) in &draft.q_dist {
        if id >= 0 && (id as usize) < vocab && q.is_finite() && q > 0.0 {
            valid_count += 1;
            if q < min_q {
                min_q = q;
            }
        }
    }
    if valid_count >= 2 {
        let floor_ln = min_q.max(CONTRASTIVE_PROB_FLOOR).ln();
        for &(id, q) in &draft.q_dist {
            if id >= 0 && (id as usize) < vocab && q.is_finite() && q > 0.0 {
                let idx = id as usize;
                let t = target_logits[idx];
                if t.is_finite() {
                    let rel_log_q = (q.max(CONTRASTIVE_PROB_FLOOR).ln() - floor_ln).max(0.0);
                    target_logits[idx] = t - beta * rel_log_q;
                }
            }
        }
    } else if valid_count == 1 {
        for &(id, q) in &draft.q_dist {
            if id >= 0 && (id as usize) < vocab && q.is_finite() && q > 0.0 {
                let idx = id as usize;
                let t = target_logits[idx];
                if t.is_finite() {
                    target_logits[idx] = t - beta * q.min(1.0);
                }
                break;
            }
        }
    } else if draft.token_id >= 0 && (draft.token_id as usize) < vocab {
        let idx = draft.token_id as usize;
        let t = target_logits[idx];
        if t.is_finite() {
            target_logits[idx] = t - beta;
        }
    }
}

pub fn apply_contrastive_draft_candidate(
    target_logits: &[f32],
    draft: &DraftCandidate,
    beta: f32,
) -> Vec<f32> {
    let mut out = target_logits.to_vec();
    apply_contrastive_draft_candidate_in_place(&mut out, draft, beta);
    out
}

pub fn apply_contrastive_draft_candidate_compact(
    compact: &[(usize, f32)],
    draft: &DraftCandidate,
    beta: f32,
) -> Vec<(usize, f32)> {
    if !beta.is_finite() || beta <= 0.0 || compact.is_empty() {
        return compact.to_vec();
    }
    let mut valid_count = 0usize;
    let mut min_q = f32::INFINITY;
    for &(id, q) in &draft.q_dist {
        if id >= 0 && q.is_finite() && q > 0.0 {
            valid_count += 1;
            if q < min_q {
                min_q = q;
            }
        }
    }
    let floor_ln = min_q.max(CONTRASTIVE_PROB_FLOOR).ln();
    let mut out = compact.to_vec();
    for (tok_id, logit) in &mut out {
        if !logit.is_finite() {
            continue;
        }
        let tid_i32 = *tok_id as i32;
        if valid_count >= 2 {
            if let Some(&(_, q)) = draft
                .q_dist
                .iter()
                .find(|&&(qid, qv)| qid == tid_i32 && qv.is_finite() && qv > 0.0)
            {
                let rel_log_q = (q.max(CONTRASTIVE_PROB_FLOOR).ln() - floor_ln).max(0.0);
                *logit -= beta * rel_log_q;
            }
        } else if valid_count == 1 {
            if let Some(&(_, q)) = draft
                .q_dist
                .iter()
                .find(|&&(qid, qv)| qid == tid_i32 && qv.is_finite() && qv > 0.0)
            {
                *logit -= beta * q.min(1.0);
            }
        } else if tid_i32 == draft.token_id {
            *logit -= beta;
        }
    }
    out
}

pub fn sample_token_contrastive(
    target_logits: &[f32],
    draft_logits: &[f32],
    params: &SamplingParams,
    rng_state: &mut u64,
) -> i32 {
    if !params.has_contrastive_beta() {
        return sample_token(target_logits, params, rng_state);
    }
    let adjusted = apply_contrastive_logits(target_logits, draft_logits, params.contrastive_beta);
    sample_token(&adjusted, params, rng_state)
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
        tracker: &PenaltyTracker,
        extra_gen: &[i32],
        params: &SamplingParams,
        rng_state: &mut u64,
    ) -> (i32, Option<f32>) {
        match self {
            Self::Flat { data, vocab } => {
                let row = &data[row_idx * *vocab..(row_idx + 1) * *vocab];
                sample_token_with_entropy_and_tracker(row, tracker, extra_gen, params, rng_state)
            }
            Self::Rows(rows) => match &rows[row_idx] {
                LogitRow::Full(v) => {
                    sample_token_with_entropy_and_tracker(v, tracker, extra_gen, params, rng_state)
                }
                LogitRow::Compact(c) => sample_token_compact_with_entropy_and_tracker(
                    c, tracker, extra_gen, params, 0.0, rng_state,
                ),
                LogitRow::CompactWithZ { pairs, sum_exp_all } => {
                    sample_token_compact_with_entropy_and_tracker(
                        pairs,
                        tracker,
                        extra_gen,
                        params,
                        *sum_exp_all,
                        rng_state,
                    )
                }
            },
        }
    }

    #[inline]
    pub(crate) fn sample(
        &self,
        row_idx: usize,
        tracker: &PenaltyTracker,
        extra_gen: &[i32],
        params: &SamplingParams,
        rng_state: &mut u64,
    ) -> i32 {
        self.sample_with_entropy(row_idx, tracker, extra_gen, params, rng_state)
            .0
    }

    #[inline]
    pub(crate) fn compute_probs(
        &self,
        row_idx: usize,
        tracker: &PenaltyTracker,
        extra_gen: &[i32],
        params: &SamplingParams,
    ) -> Vec<(usize, f64)> {
        match self {
            Self::Flat { data, vocab } => {
                let row = &data[row_idx * *vocab..(row_idx + 1) * *vocab];
                compute_target_probs_with_tracker(row, tracker, extra_gen, params)
            }
            Self::Rows(rows) => match &rows[row_idx] {
                LogitRow::Full(v) => {
                    compute_target_probs_with_tracker(v, tracker, extra_gen, params)
                }
                LogitRow::Compact(c) => compute_target_probs_compact_with_z_and_tracker(
                    c, tracker, extra_gen, params, 0.0,
                ),
                LogitRow::CompactWithZ { pairs, sum_exp_all } => {
                    compute_target_probs_compact_with_z_and_tracker(
                        pairs,
                        tracker,
                        extra_gen,
                        params,
                        *sum_exp_all,
                    )
                }
            },
        }
    }
    #[inline]
    pub(crate) fn sample_contrastive(
        &self,
        row_idx: usize,
        tracker: &PenaltyTracker,
        extra_gen: &[i32],
        params: &SamplingParams,
        draft: &DraftCandidate,
        rng_state: &mut u64,
    ) -> i32 {
        if !params.has_contrastive_beta() {
            return self.sample(row_idx, tracker, extra_gen, params, rng_state);
        }
        let beta = params.contrastive_beta;
        match self {
            Self::Flat { data, vocab } => {
                let row = &data[row_idx * *vocab..(row_idx + 1) * *vocab];
                let adj = apply_contrastive_draft_candidate(row, draft, beta);
                sample_token_with_entropy_and_tracker(&adj, tracker, extra_gen, params, rng_state).0
            }
            Self::Rows(rows) => match &rows[row_idx] {
                LogitRow::Full(v) => {
                    let adj = apply_contrastive_draft_candidate(v, draft, beta);
                    sample_token_with_entropy_and_tracker(
                        &adj, tracker, extra_gen, params, rng_state,
                    )
                    .0
                }
                LogitRow::Compact(c) => {
                    let adj = apply_contrastive_draft_candidate_compact(c, draft, beta);
                    sample_token_compact_with_entropy_and_tracker(
                        &adj, tracker, extra_gen, params, 0.0, rng_state,
                    )
                    .0
                }
                LogitRow::CompactWithZ { pairs, .. } => {
                    let adj = apply_contrastive_draft_candidate_compact(pairs, draft, beta);
                    sample_token_compact_with_entropy_and_tracker(
                        &adj, tracker, extra_gen, params, 0.0, rng_state,
                    )
                    .0
                }
            },
        }
    }

    #[inline]
    pub(crate) fn compute_probs_contrastive(
        &self,
        row_idx: usize,
        tracker: &PenaltyTracker,
        extra_gen: &[i32],
        params: &SamplingParams,
        draft: &DraftCandidate,
    ) -> Vec<(usize, f64)> {
        if !params.has_contrastive_beta() {
            return self.compute_probs(row_idx, tracker, extra_gen, params);
        }
        let beta = params.contrastive_beta;
        match self {
            Self::Flat { data, vocab } => {
                let row = &data[row_idx * *vocab..(row_idx + 1) * *vocab];
                let adj = apply_contrastive_draft_candidate(row, draft, beta);
                compute_target_probs_with_tracker(&adj, tracker, extra_gen, params)
            }
            Self::Rows(rows) => match &rows[row_idx] {
                LogitRow::Full(v) => {
                    let adj = apply_contrastive_draft_candidate(v, draft, beta);
                    compute_target_probs_with_tracker(&adj, tracker, extra_gen, params)
                }
                LogitRow::Compact(c) => {
                    let adj = apply_contrastive_draft_candidate_compact(c, draft, beta);
                    compute_target_probs_compact_with_z_and_tracker(
                        &adj, tracker, extra_gen, params, 0.0,
                    )
                }
                LogitRow::CompactWithZ { pairs, .. } => {
                    let adj = apply_contrastive_draft_candidate_compact(pairs, draft, beta);
                    compute_target_probs_compact_with_z_and_tracker(
                        &adj, tracker, extra_gen, params, 0.0,
                    )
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
