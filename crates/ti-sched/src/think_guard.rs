pub const DEFAULT_THINK_WRAP_FRAC: f32 = 0.80;
pub const THINK_WRAP_MIN_MAX_TOKENS: usize = 2048;
pub const THINK_WRAP_LARGE_CAP_THRESHOLD: usize = 4096;
pub const THINK_WRAP_LARGE_CAP_MIN_RESERVE_TOKENS: usize = 1536;
pub const THINK_WRAP_MAX_RESERVE_TOKENS: usize = 4096;
pub const THINK_LOOP_MIN_SPAN: usize = 8;
pub const THINK_LOOP_MAX_SPAN: usize = 64;
pub const THINK_LOOP_REPEAT_THRESHOLD: usize = 5;
pub(crate) const THINK_LOOP_TAIL_CAP: usize = THINK_LOOP_MAX_SPAN * THINK_LOOP_REPEAT_THRESHOLD * 2;
pub const THINK_PASSAGE_NGRAM: usize = 16;
pub const THINK_PASSAGE_WINDOW: usize = 2000;
pub const THINK_PASSAGE_HISTORY_CAP: usize = 8192;
pub const THINK_PASSAGE_CHECK_STRIDE: usize = 256;
pub const THINK_PASSAGE_MIN_OCCURRENCES: usize = 3;
pub const THINK_PASSAGE_COVERAGE_THRESHOLD: f32 = 0.30;
pub const THINK_SINGLE_TOK_RUN_THRESHOLD: usize = 64;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ThinkGuardChannelRules {
    pub open_seqs: Vec<Vec<i32>>,
    pub eos_retry_tokens: Vec<i32>,
}

impl ThinkGuardChannelRules {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.open_seqs.is_empty() && self.eos_retry_tokens.is_empty()
    }

    #[inline]
    pub fn matches_open_suffix(&self, tokens: &[i32]) -> bool {
        self.open_seqs
            .iter()
            .any(|seq| !seq.is_empty() && tokens.ends_with(seq))
    }
}

pub(crate) const THINK_OPEN_WINDOW_CAP: usize = 16;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ThinkOpenWindow {
    buf: [i32; THINK_OPEN_WINDOW_CAP],
    len: usize,
}

impl ThinkOpenWindow {
    #[inline]
    pub(crate) fn push(&mut self, tok: i32) {
        if self.len < THINK_OPEN_WINDOW_CAP {
            self.buf[self.len] = tok;
            self.len += 1;
        } else {
            self.buf.copy_within(1..THINK_OPEN_WINDOW_CAP, 0);
            self.buf[THINK_OPEN_WINDOW_CAP - 1] = tok;
        }
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[i32] {
        &self.buf[..self.len]
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ThinkGuardConfig {
    pub think_open_id: Option<i32>,
    pub think_close_id: Option<i32>,
    pub wrap_tokens: Vec<i32>,
    pub wrap_frac: f32,
    pub enable_loop_break: bool,
}

impl ThinkGuardConfig {
    pub fn think_budget_for_max_tokens(&self, max_tokens: usize) -> Option<usize> {
        if !self.wrap_frac.is_finite() || self.wrap_frac <= 0.0 {
            return None;
        }
        if max_tokens < THINK_WRAP_MIN_MAX_TOKENS || self.wrap_tokens.is_empty() {
            return None;
        }
        let frac = self.wrap_frac.clamp(0.05, 0.98) as f64;
        let reserve_from_frac = ((max_tokens as f64) * (1.0 - frac)).ceil() as usize;
        let floor_reserve = if max_tokens >= THINK_WRAP_LARGE_CAP_THRESHOLD {
            THINK_WRAP_LARGE_CAP_MIN_RESERVE_TOKENS
        } else {
            0
        };
        let min_reserve = self.wrap_tokens.len().saturating_add(16).max(floor_reserve);
        let reserve = reserve_from_frac
            .min(THINK_WRAP_MAX_RESERVE_TOKENS)
            .max(min_reserve);
        if reserve >= max_tokens {
            return None;
        }
        Some(max_tokens - reserve)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ThinkGuardTrigger {
    LoopBroken,
    SoftClosed,
}

pub fn detect_think_repetition_loop(tokens: &[i32]) -> Option<usize> {
    let n = tokens.len();
    let min_total = THINK_LOOP_MIN_SPAN * THINK_LOOP_REPEAT_THRESHOLD;
    if n < min_total {
        return None;
    }
    let max_span = THINK_LOOP_MAX_SPAN.min(n / THINK_LOOP_REPEAT_THRESHOLD);
    for span in THINK_LOOP_MIN_SPAN..=max_span {
        let total = span * THINK_LOOP_REPEAT_THRESHOLD;
        let base = n - total;
        let pat = &tokens[n - span..n];
        let mut all_match = true;
        for r in 0..(THINK_LOOP_REPEAT_THRESHOLD - 1) {
            if &tokens[base + r * span..base + (r + 1) * span] != pat {
                all_match = false;
                break;
            }
        }
        if all_match {
            return Some(span);
        }
    }
    None
}

#[inline]
fn hash_token_ngram(slice: &[i32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &tok in slice {
        for b in tok.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

pub fn detect_think_passage_loop(tokens: &[i32]) -> Option<f32> {
    let n = tokens.len();
    if n >= THINK_SINGLE_TOK_RUN_THRESHOLD {
        let last = tokens[n - 1];
        if tokens[n - THINK_SINGLE_TOK_RUN_THRESHOLD..n]
            .iter()
            .all(|&t| t == last)
        {
            return Some(1.0);
        }
    }
    if n < THINK_PASSAGE_WINDOW || n < THINK_PASSAGE_NGRAM {
        return None;
    }
    let n_grams = n - THINK_PASSAGE_NGRAM + 1;
    let mut hashes = Vec::with_capacity(n_grams);
    for i in 0..n_grams {
        hashes.push(hash_token_ngram(&tokens[i..i + THINK_PASSAGE_NGRAM]));
    }
    let mut sorted = hashes.clone();
    sorted.sort_unstable();
    let mut repeated = Vec::new();
    let mut i = 0usize;
    while i < sorted.len() {
        let h = sorted[i];
        let mut j = i + 1;
        while j < sorted.len() && sorted[j] == h {
            j += 1;
        }
        if j - i >= THINK_PASSAGE_MIN_OCCURRENCES {
            repeated.push(h);
        }
        i = j;
    }
    if repeated.is_empty() {
        return None;
    }
    let start = n.saturating_sub(THINK_PASSAGE_WINDOW);
    let mut mark_until = start;
    let mut covered = 0usize;
    for pos in start..n_grams {
        if repeated.binary_search(&hashes[pos]).is_ok() {
            let span_end = (pos + THINK_PASSAGE_NGRAM).min(n);
            let add_from = pos.max(mark_until);
            if span_end > add_from {
                covered += span_end - add_from;
                mark_until = span_end;
            }
        }
    }
    let window_len = n - start;
    let cov = (covered as f32) / (window_len as f32);
    if cov >= THINK_PASSAGE_COVERAGE_THRESHOLD {
        Some(cov)
    } else {
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ThinkGuardEligibility {
    Full,
    NoEosRetry,
    Exhausted,
}

#[derive(Clone, Debug)]
pub(crate) struct ThinkBuffers {
    pub(crate) tail: Vec<i32>,
    pub(crate) history: Vec<i32>,
    pub(crate) passage_next_check: usize,
}

impl ThinkBuffers {
    pub(crate) fn new() -> Self {
        Self {
            tail: Vec::new(),
            history: Vec::new(),
            passage_next_check: THINK_PASSAGE_WINDOW,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum ThinkGuardState {
    Outside {
        eligibility: ThinkGuardEligibility,
    },
    InThink {
        eligibility: ThinkGuardEligibility,
        buffers: ThinkBuffers,
    },
}

impl ThinkGuardState {
    pub(crate) fn new(in_think: bool) -> Self {
        if in_think {
            Self::InThink {
                eligibility: ThinkGuardEligibility::Full,
                buffers: ThinkBuffers::new(),
            }
        } else {
            Self::Outside {
                eligibility: ThinkGuardEligibility::Full,
            }
        }
    }

    #[inline]
    pub(crate) fn eligibility(&self) -> ThinkGuardEligibility {
        match self {
            Self::Outside { eligibility } | Self::InThink { eligibility, .. } => *eligibility,
        }
    }
}
