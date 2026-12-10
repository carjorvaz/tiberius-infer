pub const DEFAULT_MAX_SPEC_M: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecR2CommitAction {
    NoPending,
    KeepExisting,
    RestoreFromStash { row: usize },
}

pub fn plan_spec_r2_commit(
    start_pos: usize,
    stashed_nt: usize,
    new_seq_len: usize,
) -> Result<SpecR2CommitAction, String> {
    if new_seq_len < start_pos {
        return Err(format!(
            "commit_spec_kv: new_seq_len ({new_seq_len}) < start_pos ({start_pos})"
        ));
    }
    let committed = new_seq_len - start_pos;
    if committed > stashed_nt {
        return Err(format!(
            "commit_spec_kv: committed tokens ({committed}) exceeds stashed_nt ({stashed_nt})"
        ));
    }
    if (new_seq_len & 1) == 0 {
        Ok(SpecR2CommitAction::NoPending)
    } else if committed == 0 {
        Ok(SpecR2CommitAction::KeepExisting)
    } else {
        let row = (new_seq_len - 1) - start_pos;
        debug_assert!(row < stashed_nt);
        Ok(SpecR2CommitAction::RestoreFromStash { row })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StashedSpecR2 {
    nt: usize,
}

impl StashedSpecR2 {
    pub fn new(nt: usize) -> Result<Self, String> {
        Self::new_with_max(nt, DEFAULT_MAX_SPEC_M)
    }

    pub fn new_with_max(nt: usize, max_spec_m: usize) -> Result<Self, String> {
        if max_spec_m == 0 || nt == 0 || nt > max_spec_m {
            return Err(format!(
                "stash_r2_candidates: nt ({nt}) must be in 1..={max_spec_m}"
            ));
        }
        Ok(Self { nt })
    }

    #[inline]
    pub const fn nt(self) -> usize {
        self.nt
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct R2CompressPair {
    pub even_pos: usize,
    pub odd_pos: usize,
    pub comp_row: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvR2Policy {
    raw_ring_size: usize,
    max_comp_rows_r2: usize,
    max_comp_rows_r1: usize,
    max_spec_m: usize,
    seq_len: usize,
    stash: Option<StashedSpecR2>,
    stash_start_pos: Option<usize>,
}

impl KvR2Policy {
    pub fn new(max_ctx: usize, raw_ring_size: usize, max_spec_m: usize) -> Self {
        let max_comp_rows_r2 = (max_ctx / 2).max(64);
        let max_comp_rows_r1 = max_ctx.max(64);
        Self::with_exact_caps(max_comp_rows_r1, max_comp_rows_r2, raw_ring_size, max_spec_m)
    }

    pub fn with_exact_caps(
        max_comp_rows_r1: usize,
        max_comp_rows_r2: usize,
        raw_ring_size: usize,
        max_spec_m: usize,
    ) -> Self {
        assert!(raw_ring_size > 0, "raw_ring_size must be > 0");
        assert!(max_spec_m > 0, "max_spec_m must be > 0");
        Self {
            raw_ring_size,
            max_comp_rows_r2,
            max_comp_rows_r1,
            max_spec_m,
            seq_len: 0,
            stash: None,
            stash_start_pos: None,
        }
    }

    #[inline]
    pub const fn raw_ring_size(&self) -> usize {
        self.raw_ring_size
    }

    #[inline]
    pub const fn max_comp_rows_r2(&self) -> usize {
        self.max_comp_rows_r2
    }

    #[inline]
    pub const fn max_comp_rows_r1(&self) -> usize {
        self.max_comp_rows_r1
    }

    #[inline]
    pub const fn max_spec_m(&self) -> usize {
        self.max_spec_m
    }

    #[inline]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    #[inline]
    pub const fn stash(&self) -> Option<StashedSpecR2> {
        self.stash
    }

    #[inline]
    pub fn stashed_nt(&self) -> usize {
        self.stash.map_or(0, StashedSpecR2::nt)
    }

    #[inline]
    pub const fn has_pending_even_state(&self) -> bool {
        (self.seq_len & 1) == 1
    }

    #[inline]
    pub const fn raw_ring_slot(&self, pos: usize) -> usize {
        pos % self.raw_ring_size
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
        self.stash = None;
        self.stash_start_pos = None;
    }

    pub fn set_seq_len_unchecked(&mut self, seq_len: usize) {
        self.seq_len = seq_len;
    }

    pub fn rewind_even(&mut self, new_seq_len: usize) -> Result<(), String> {
        if new_seq_len > self.seq_len || (new_seq_len & 1) != 0 {
            return Err(format!(
                "invalid rewind_even({new_seq_len}) for seq_len={}",
                self.seq_len
            ));
        }
        self.seq_len = new_seq_len;
        self.stash = None;
        self.stash_start_pos = None;
        Ok(())
    }

    #[inline]
    pub fn is_spec_verify_safe(
        &self,
        start_pos: usize,
        nt: usize,
        sliding_window: usize,
    ) -> bool {
        let Some(end_pos) = start_pos.checked_add(nt) else {
            return false;
        };
        let Some(min_ring) = sliding_window.checked_add(nt).and_then(|v| v.checked_add(1)) else {
            return false;
        };
        nt > 0
            && nt <= self.max_spec_m
            && end_pos <= self.max_comp_rows_r1
            && (end_pos / 2) <= self.max_comp_rows_r2
            && self.raw_ring_size >= min_ring
    }

    pub fn record_spec_stash(&mut self, nt: usize) -> Result<StashedSpecR2, String> {
        let s = StashedSpecR2::new_with_max(nt, self.max_spec_m)?;
        self.stash = Some(s);
        self.stash_start_pos = None;
        Ok(s)
    }

    pub fn begin_spec_stash(
        &mut self,
        start_pos: usize,
        nt: usize,
    ) -> Result<StashedSpecR2, String> {
        if start_pos != self.seq_len {
            return Err(format!(
                "begin_spec_stash: start_pos ({start_pos}) != seq_len ({})",
                self.seq_len
            ));
        }
        if self.stash.is_some() {
            return Err("begin_spec_stash: previous spec stash has not been committed".to_string());
        }
        let s = StashedSpecR2::new_with_max(nt, self.max_spec_m)?;
        let end_pos = start_pos
            .checked_add(nt)
            .ok_or_else(|| "begin_spec_stash: start_pos + nt overflow".to_string())?;
        if end_pos > self.max_comp_rows_r1 || (end_pos / 2) > self.max_comp_rows_r2 {
            return Err(format!(
                "begin_spec_stash: end_pos ({end_pos}) exceeds KV caps (r1={}, r2={})",
                self.max_comp_rows_r1, self.max_comp_rows_r2
            ));
        }
        self.stash = Some(s);
        self.stash_start_pos = Some(start_pos);
        Ok(s)
    }

    pub fn plan_r2_compress_pairs(&self, start_pos: usize, nt: usize) -> Vec<R2CompressPair> {
        let mut pairs = Vec::with_capacity(nt / 2 + 1);
        for offset in 0..nt {
            let pos = start_pos.saturating_add(offset);
            if (pos & 1) == 1 {
                pairs.push(R2CompressPair {
                    even_pos: pos - 1,
                    odd_pos: pos,
                    comp_row: pos / 2,
                });
            }
        }
        pairs
    }

    pub fn commit_spec(
        &mut self,
        start_pos: usize,
        new_seq_len: usize,
    ) -> Result<SpecR2CommitAction, String> {
        if let Some(expected_start) = self.stash_start_pos {
            if start_pos != expected_start {
                return Err(format!(
                    "commit_spec_kv: start_pos ({start_pos}) != stashed start_pos ({expected_start})"
                ));
            }
        }
        if new_seq_len > self.max_comp_rows_r1 || (new_seq_len / 2) > self.max_comp_rows_r2 {
            return Err(format!(
                "commit_spec_kv: new_seq_len ({new_seq_len}) exceeds KV caps (r1={}, r2={})",
                self.max_comp_rows_r1, self.max_comp_rows_r2
            ));
        }
        let action = plan_spec_r2_commit(start_pos, self.stashed_nt(), new_seq_len)?;
        self.seq_len = new_seq_len;
        self.stash = None;
        self.stash_start_pos = None;
        Ok(action)
    }

    pub fn advance_non_spec(
        &mut self,
        start_pos: usize,
        nt: usize,
    ) -> Result<Vec<R2CompressPair>, String> {
        if self.stash.is_some() {
            return Err("advance_non_spec: uncommitted spec stash pending".to_string());
        }
        if start_pos != self.seq_len {
            return Err(format!(
                "advance_non_spec: start_pos ({start_pos}) != seq_len ({})",
                self.seq_len
            ));
        }
        let end_pos = start_pos
            .checked_add(nt)
            .ok_or_else(|| "advance_non_spec: start_pos + nt overflow".to_string())?;
        if end_pos > self.max_comp_rows_r1 || (end_pos / 2) > self.max_comp_rows_r2 {
            return Err(format!(
                "advance_non_spec: end_pos ({end_pos}) exceeds KV caps (r1={}, r2={})",
                self.max_comp_rows_r1, self.max_comp_rows_r2
            ));
        }
        let pairs = self.plan_r2_compress_pairs(start_pos, nt);
        self.seq_len = end_pos;
        Ok(pairs)
    }

    pub fn verify_invariants(&self) -> Result<(), String> {
        if self.raw_ring_size == 0 {
            return Err("raw_ring_size == 0".to_string());
        }
        if self.max_spec_m == 0 {
            return Err("max_spec_m == 0".to_string());
        }
        if self.seq_len > self.max_comp_rows_r1 {
            return Err(format!(
                "seq_len {} > max_comp_rows_r1 {}",
                self.seq_len, self.max_comp_rows_r1
            ));
        }
        if (self.seq_len / 2) > self.max_comp_rows_r2 {
            return Err(format!(
                "seq_len/2 {} > max_comp_rows_r2 {}",
                self.seq_len / 2,
                self.max_comp_rows_r2
            ));
        }
        match (self.stash, self.stash_start_pos) {
            (Some(s), Some(sp)) => {
                if s.nt() == 0 || s.nt() > self.max_spec_m {
                    return Err(format!(
                        "invalid stash nt {} (max {})",
                        s.nt(),
                        self.max_spec_m
                    ));
                }
                if sp != self.seq_len {
                    return Err(format!(
                        "stash_start_pos {} != seq_len {}",
                        sp, self.seq_len
                    ));
                }
            }
            (Some(s), None) => {
                if s.nt() == 0 || s.nt() > self.max_spec_m {
                    return Err(format!(
                        "invalid stash nt {} (max {})",
                        s.nt(),
                        self.max_spec_m
                    ));
                }
            }
            (None, Some(sp)) => {
                return Err(format!("dangling stash_start_pos {sp} with stash=None"));
            }
            (None, None) => {}
        }
        Ok(())
    }
}
