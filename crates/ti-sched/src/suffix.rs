use crate::sampling::DraftCandidate;

pub const SUFFIX_RING_CAP: usize = 262_144;
pub const SUFFIX_HASH_BUCKETS: usize = 65_536;
pub const SUFFIX_MAX_DRAFT: usize = 8;
pub const SUFFIX_MAX_CHAIN_STEPS: usize = 32;
pub const SUFFIX_MAX_MATCH_LEN: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SuffixMatch {
    pub tokens: [i32; SUFFIX_MAX_DRAFT],
    pub len: usize,
    pub match_len: usize,
}

impl SuffixMatch {
    pub fn to_draft_candidates(&self) -> Vec<DraftCandidate> {
        let mut out = Vec::with_capacity(self.len);
        for i in 0..self.len {
            let tok = self.tokens[i];
            out.push(DraftCandidate {
                token_id: tok,
                q_dist: vec![(tok, 1.0)],
            });
        }
        out
    }
}

#[inline]
fn suffix_hash_3gram(a: i32, b: i32, c: i32) -> usize {
    let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (c as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    (h as usize) & (SUFFIX_HASH_BUCKETS - 1)
}

pub struct SuffixDrafter {
    tokens: Vec<i32>,
    prev: Vec<u32>,
    buckets: Vec<u32>,
    ring_cap: usize,
    synced_total_len: usize,
    accept_ema: f32,
    samples: u32,
}

impl Default for SuffixDrafter {
    fn default() -> Self {
        Self::new(SUFFIX_RING_CAP)
    }
}

impl SuffixDrafter {
    pub fn new(ring_cap: usize) -> Self {
        let cap = ring_cap.clamp(64, SUFFIX_RING_CAP);
        Self {
            tokens: Vec::new(),
            prev: Vec::new(),
            buckets: vec![u32::MAX; SUFFIX_HASH_BUCKETS],
            ring_cap: cap,
            synced_total_len: 0,
            accept_ema: 0.78,
            samples: 0,
        }
    }

    pub fn reset(&mut self) {
        self.tokens.clear();
        self.prev.clear();
        self.buckets.fill(u32::MAX);
        self.synced_total_len = 0;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    #[inline]
    pub fn accept_ema(&self) -> f32 {
        self.accept_ema
    }

    #[inline]
    pub fn samples(&self) -> u32 {
        self.samples
    }

    pub fn observe(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        let rate = (accepted.min(drafted) as f32) / (drafted as f32);
        let alpha = if self.samples < 8 { 0.30 } else { 0.15 };
        self.accept_ema = (1.0 - alpha) * self.accept_ema + alpha * rate;
        self.samples = self.samples.saturating_add(1);
    }

    #[inline]
    pub fn estimated_accept_prob(&self, match_len: usize) -> f32 {
        let bonus = ((match_len.saturating_sub(3)) as f32 * 0.03).min(0.14);
        (self.accept_ema + bonus).clamp(0.10, 0.97)
    }

    fn compact_tail(&mut self) {
        let keep = self.ring_cap / 2;
        if self.tokens.len() <= keep {
            return;
        }
        let drop_n = self.tokens.len() - keep;
        self.tokens.drain(0..drop_n);
        self.prev.clear();
        self.prev.resize(self.tokens.len(), u32::MAX);
        self.buckets.fill(u32::MAX);
        for pos in 2..self.tokens.len() {
            let h = suffix_hash_3gram(
                self.tokens[pos - 2],
                self.tokens[pos - 1],
                self.tokens[pos],
            );
            self.prev[pos] = self.buckets[h];
            self.buckets[h] = pos as u32;
        }
    }

    pub fn push_token(&mut self, tok: i32) {
        if self.tokens.len() >= self.ring_cap {
            self.compact_tail();
        }
        let pos = self.tokens.len();
        self.tokens.push(tok);
        if pos >= 2 {
            let h = suffix_hash_3gram(self.tokens[pos - 2], self.tokens[pos - 1], tok);
            let old = self.buckets[h];
            self.prev.push(old);
            self.buckets[h] = pos as u32;
        } else {
            self.prev.push(u32::MAX);
        }
    }

    pub fn extend_tokens(&mut self, toks: &[i32]) {
        if toks.len() > self.ring_cap {
            self.reset();
            let start = toks.len() - self.ring_cap;
            for &t in &toks[start..] {
                self.push_token(t);
            }
            return;
        }
        for &t in toks {
            self.push_token(t);
        }
    }

    pub fn sync_from_slice(&mut self, history: &[i32]) {
        let hlen = history.len();
        let tail_matches = self.synced_total_len > 0
            && hlen >= self.synced_total_len
            && hlen - self.synced_total_len <= 64
            && !self.tokens.is_empty()
            && self.tokens[self.tokens.len() - 1] == history[self.synced_total_len - 1]
            && (self.synced_total_len < 2
                || self.tokens.len() < 2
                || self.tokens[self.tokens.len() - 2] == history[self.synced_total_len - 2])
            && (self.synced_total_len != self.tokens.len() || self.tokens[0] == history[0]);
        if tail_matches {
            for &t in &history[self.synced_total_len..] {
                self.push_token(t);
            }
            self.synced_total_len = hlen;
            return;
        }
        self.reset();
        self.extend_tokens(history);
        self.synced_total_len = hlen;
    }

    pub fn sync_with_anchor(&mut self, history: &[i32], anchor_tok: i32) {
        self.sync_from_slice(history);
        self.push_token(anchor_tok);
        self.synced_total_len = history.len().saturating_add(1);
    }

    pub fn draft(&self, max_k: usize, min_match_len: usize) -> Option<SuffixMatch> {
        let n = self.tokens.len();
        let k_cap = max_k.min(SUFFIX_MAX_DRAFT);
        let req_match = min_match_len.max(3);
        if k_cap == 0 || n < req_match + 1 {
            return None;
        }
        let tail = n - 1;
        let h = suffix_hash_3gram(self.tokens[tail - 2], self.tokens[tail - 1], self.tokens[tail]);
        let mut cur = self.buckets[h];
        if cur as usize == tail {
            cur = self.prev[tail];
        }
        let mut best_pos: Option<usize> = None;
        let mut best_mlen = 0usize;
        let mut steps = 0usize;
        while cur != u32::MAX && steps < SUFFIX_MAX_CHAIN_STEPS {
            let p = cur as usize;
            cur = self.prev[p];
            steps += 1;
            if p >= tail || p < 2 {
                continue;
            }
            if self.tokens[p] != self.tokens[tail]
                || self.tokens[p - 1] != self.tokens[tail - 1]
                || self.tokens[p - 2] != self.tokens[tail - 2]
            {
                continue;
            }
            let max_back = p.min(SUFFIX_MAX_MATCH_LEN - 1);
            let mut mlen = 3usize;
            while mlen <= max_back && self.tokens[p - mlen] == self.tokens[tail - mlen] {
                mlen += 1;
            }
            if mlen >= req_match && mlen > best_mlen {
                best_mlen = mlen;
                best_pos = Some(p);
                if best_mlen >= SUFFIX_MAX_MATCH_LEN {
                    break;
                }
            }
        }
        let p = best_pos?;
        let avail = (tail - p).min(k_cap);
        if avail == 0 {
            return None;
        }
        let mut out = [0i32; SUFFIX_MAX_DRAFT];
        for i in 0..avail {
            out[i] = self.tokens[p + 1 + i];
        }
        Some(SuffixMatch {
            tokens: out,
            len: avail,
            match_len: best_mlen,
        })
    }
}
