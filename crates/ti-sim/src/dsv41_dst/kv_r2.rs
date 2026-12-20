use std::collections::BTreeMap;
use ti_dsv41::dspark::{build_dspark_block_inputs, plan_dspark_kv_injection, plan_dspark_prefill_chunks, CascadeDecision, DsparkConfidenceScheduler, HybridDraftCascade, DSPARK_BLOCK_SIZE, DSPARK_CAPTURE_MAX_M, DSPARK_HISTORY_RING_SLOTS, DSPARK_NOISE_TOKEN_ID, DSPARK_SLIDING_WINDOW};
use ti_dsv41::kv::{
    compute_dsv41_safe_prefix_reuse, estimate_dsv41_kv_snapshot_bytes, Dsv41KvCache,
    Dsv41PrefixCacheIndex, Dsv41PrefixCommitDecision, DSV41_MAX_SPEC_M, DSV41_SPEC_R2_STASH_BYTES,
};
use ti_dsv41::suffix::{SuffixDraftConfig, SuffixDrafter, VerifyCostModel};
use ti_moe::kv_r2::{plan_spec_r2_commit, KvR2Policy, SpecR2CommitAction};
use ti_server::dsv41_runner::Dsv41ModelRunner;
use crate::harness::{check_invariant, SimFailure, SimRng};
use super::SUITE;

#[derive(Clone)]
pub(super) struct MockKvR2Model {
    pub(super) policy: KvR2Policy,
    pub(super) sliding_window: usize,
    pub(super) raw_ring: Vec<f32>,
    pub(super) comp_r2: Vec<Vec<f32>>,
    pub(super) comp_r1: Vec<Vec<f32>>,
    pub(super) state_kv: [Vec<f32>; 2],
    pub(super) state_score: [Vec<f32>; 2],
    pub(super) stash_kv: Vec<Vec<f32>>,
    pub(super) stash_score: Vec<Vec<f32>>,
    pub(super) seq_len: usize,
    pub(super) dim: usize,
}

impl MockKvR2Model {
    pub(super) fn new(max_ctx: usize, raw_ring_size: usize, sliding_window: usize, dim: usize) -> Self {
        let policy = KvR2Policy::new(max_ctx, raw_ring_size, DSV41_MAX_SPEC_M);
        let r2_cap = policy.max_comp_rows_r2();
        let r1_cap = policy.max_comp_rows_r1();
        Self {
            policy,
            sliding_window,
            raw_ring: vec![0.0; raw_ring_size * dim],
            comp_r2: vec![vec![0.0; dim]; r2_cap + 8],
            comp_r1: vec![vec![0.0; dim]; r1_cap + 8],
            state_kv: [vec![0.0; dim], vec![0.0; dim]],
            state_score: [vec![0.0; dim], vec![0.0; dim]],
            stash_kv: vec![vec![0.0; dim]; DSV41_MAX_SPEC_M],
            stash_score: vec![vec![0.0; dim]; DSV41_MAX_SPEC_M],
            seq_len: 0,
            dim,
        }
    }

    pub(super) fn reset(&mut self) {
        self.policy.reset();
        assert!(self.policy.verify_invariants().is_ok());
        self.seq_len = self.policy.seq_len();
        for v in &mut self.state_kv {
            v.fill(0.0);
        }
        for v in &mut self.state_score {
            v.fill(0.0);
        }
        for v in &mut self.stash_kv {
            v.fill(0.0);
        }
        for v in &mut self.stash_score {
            v.fill(0.0);
        }
    }

    pub(super) fn rewind_even(&mut self, new_seq_len: usize) -> Result<(), String> {
        self.policy.rewind_even(new_seq_len)?;
        self.policy.verify_invariants()?;
        self.seq_len = self.policy.seq_len();
        for v in &mut self.state_kv {
            v.fill(0.0);
        }
        for v in &mut self.state_score {
            v.fill(0.0);
        }
        Ok(())
    }

    pub(super) fn synth_tok(token_id: i32, pos: usize, dim: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut raw = vec![0.0f32; dim];
        let mut kv = vec![0.0f32; dim];
        let mut sc = vec![0.0f32; dim];
        for d in 0..dim {
            let x = (token_id as f32 * 0.137) + (pos as f32 * 0.031) + (d as f32 * 0.19);
            raw[d] = x.sin();
            kv[d] = (x * 1.13).cos();
            sc[d] = (x * 0.71).sin() * 1.5;
        }
        (raw, kv, sc)
    }

    pub(super) fn compress_pair(kv0: &[f32], sc0: &[f32], kv1: &[f32], sc1: &[f32]) -> Vec<f32> {
        let dim = kv0.len();
        let mut out = vec![0.0f32; dim];
        let mut ss = 0.0f32;
        for d in 0..dim {
            let mx = sc0[d].max(sc1[d]);
            let e0 = (sc0[d] - mx).exp();
            let e1 = (sc1[d] - mx).exp();
            let inv = 1.0f32 / (e0 + e1);
            let v = kv0[d] * (e0 * inv) + kv1[d] * (e1 * inv);
            out[d] = v;
            ss += v * v;
        }
        let scale = 1.0f32 / (ss / dim as f32 + 1e-6f32).sqrt();
        for v in &mut out {
            *v *= scale;
        }
        out
    }

    pub(super) fn forward_chunk(&mut self, tokens: &[i32], spec_stash: bool) {
        let start_pos = self.policy.seq_len();
        let nt = tokens.len();
        let mut chunk_kv = Vec::with_capacity(nt);
        let mut chunk_sc = Vec::with_capacity(nt);
        for (t, &tid) in tokens.iter().enumerate() {
            let pos = start_pos + t;
            let (raw, kv, sc) = Self::synth_tok(tid, pos, self.dim);
            let slot = self.policy.raw_ring_slot(pos);
            self.raw_ring[slot * self.dim..(slot + 1) * self.dim].copy_from_slice(&raw);
            self.comp_r1[pos].copy_from_slice(&kv);
            chunk_kv.push(kv);
            chunk_sc.push(sc);
        }

        let pairs = if spec_stash {
            assert!(self
                .policy
                .is_spec_verify_safe(start_pos, nt, self.sliding_window));
            self.policy
                .begin_spec_stash(start_pos, nt)
                .expect("KvR2Policy::begin_spec_stash");
            self.policy.plan_r2_compress_pairs(start_pos, nt)
        } else {
            self.policy
                .advance_non_spec(start_pos, nt)
                .expect("KvR2Policy::advance_non_spec")
        };

        for pair in pairs {
            let (kv0, sc0): (&[f32], &[f32]) = if pair.even_pos >= start_pos {
                let i0 = pair.even_pos - start_pos;
                (&chunk_kv[i0], &chunk_sc[i0])
            } else {
                let sidx = pair.even_pos & 1;
                (&self.state_kv[sidx], &self.state_score[sidx])
            };
            let i1 = pair.odd_pos - start_pos;
            self.comp_r2[pair.comp_row] =
                Self::compress_pair(kv0, sc0, &chunk_kv[i1], &chunk_sc[i1]);
        }

        if spec_stash {
            for t in 0..nt {
                self.stash_kv[t].copy_from_slice(&chunk_kv[t]);
                self.stash_score[t].copy_from_slice(&chunk_sc[t]);
            }
        } else if nt > 0 && self.policy.has_pending_even_state() {
            self.state_kv[0].copy_from_slice(&chunk_kv[nt - 1]);
            self.state_score[0].copy_from_slice(&chunk_sc[nt - 1]);
        }
        assert!(self.policy.verify_invariants().is_ok());
        self.seq_len = self.policy.seq_len();
    }

    pub(super) fn commit_spec_kv(
        &mut self,
        start_pos: usize,
        new_seq_len: usize,
        seed: u64,
        tick: u64,
    ) -> Result<(), SimFailure> {
        let act = self
            .policy
            .commit_spec(start_pos, new_seq_len)
            .map_err(|e| {
                SimFailure::new(SUITE, "dsv41_kv_r2_stash", seed, tick, "KvR2Policy::commit_spec", e)
            })?;
        if let SpecR2CommitAction::RestoreFromStash { row } = act {
            self.state_kv[0].copy_from_slice(&self.stash_kv[row]);
            self.state_score[0].copy_from_slice(&self.stash_score[row]);
        }
        self.policy.verify_invariants().map_err(|e| {
            SimFailure::new(
                SUITE,
                "dsv41_kv_r2_stash",
                seed,
                tick,
                "KvR2Policy::verify_invariants after commit_spec",
                e,
            )
        })?;
        self.seq_len = self.policy.seq_len();
        Ok(())
    }

    pub(super) fn assert_matches_bit_exact(
        &self,
        oracle: &Self,
        seed: u64,
        tick: u64,
    ) -> Result<(), SimFailure> {
        let scenario = "dsv41_kv_r2_stash";
        self.policy.verify_invariants().map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, tick, "spec KvR2Policy invariants", e)
        })?;
        oracle.policy.verify_invariants().map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, tick, "oracle KvR2Policy invariants", e)
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            self.seq_len == oracle.seq_len
                && self.policy.seq_len() == self.seq_len
                && oracle.policy.seq_len() == oracle.seq_len
                && self.policy.stash().is_none()
                && self.policy.has_pending_even_state() == ((self.seq_len & 1) == 1),
            "seq_len and KvR2Policy state bit-exact match",
            || format!("spec={} oracle={}", self.seq_len, oracle.seq_len),
        )?;
        let live_start = self.seq_len.saturating_sub(self.sliding_window);
        for p in live_start..self.seq_len {
            let slot = self.policy.raw_ring_slot(p);
            let a = &self.raw_ring[slot * self.dim..(slot + 1) * self.dim];
            let b = &oracle.raw_ring[slot * self.dim..(slot + 1) * self.dim];
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                "raw SWA ring bit-exact match",
                || format!("mismatch at pos {p}"),
            )?;
        }
        for b in 0..(self.seq_len / 2) {
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                self.comp_r2[b]
                    .iter()
                    .zip(&oracle.comp_r2[b])
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "r=2 compressed cache bit-exact match",
                || format!("mismatch at block {b} seq_len={}", self.seq_len),
            )?;
        }
        for p in 0..self.seq_len {
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                self.comp_r1[p]
                    .iter()
                    .zip(&oracle.comp_r1[p])
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "r=1 compressed cache bit-exact match",
                || format!("mismatch at pos {p}"),
            )?;
        }
        if (self.seq_len & 1) == 1 {
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                self.state_kv[0]
                    .iter()
                    .zip(&oracle.state_kv[0])
                    .all(|(x, y)| x.to_bits() == y.to_bits())
                    && self.state_score[0]
                        .iter()
                        .zip(&oracle.state_score[0])
                        .all(|(x, y)| x.to_bits() == y.to_bits()),
                "odd pending r=2 state bit-exact match",
                || format!("mismatch at odd seq_len={}", self.seq_len),
            )?;
        }
        Ok(())
    }
}

pub(super) fn run_dsv41_kv_stash_dst(seed: u64, exhaustive: bool) -> Result<u64, SimFailure> {
    let scenario = "dsv41_kv_r2_stash";
    let mut rng = SimRng::new(seed ^ 0x4B56_0003);
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        DSV41_SPEC_R2_STASH_BYTES == 96 * 1024,
        "spec r=2 stash VRAM budget is exactly 96 KiB",
        || format!("got={DSV41_SPEC_R2_STASH_BYTES}"),
    )?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        plan_spec_r2_commit(10, 4, 12).ok() == Some(SpecR2CommitAction::NoPending)
            && plan_spec_r2_commit(10, 4, 14).ok() == Some(SpecR2CommitAction::NoPending)
            && plan_spec_r2_commit(10, 4, 10).ok() == Some(SpecR2CommitAction::NoPending)
            && plan_spec_r2_commit(10, 4, 11).ok() == Some(SpecR2CommitAction::RestoreFromStash { row: 0 })
            && plan_spec_r2_commit(10, 4, 13).ok() == Some(SpecR2CommitAction::RestoreFromStash { row: 2 })
            && plan_spec_r2_commit(11, 4, 12).ok() == Some(SpecR2CommitAction::NoPending)
            && plan_spec_r2_commit(11, 4, 14).ok() == Some(SpecR2CommitAction::NoPending)
            && plan_spec_r2_commit(11, 4, 13).ok() == Some(SpecR2CommitAction::RestoreFromStash { row: 1 })
            && plan_spec_r2_commit(11, 4, 15).ok() == Some(SpecR2CommitAction::RestoreFromStash { row: 3 })
            && plan_spec_r2_commit(11, 4, 11).ok() == Some(SpecR2CommitAction::KeepExisting)
            && plan_spec_r2_commit(10, 4, 9).is_err()
            && plan_spec_r2_commit(10, 4, 15).is_err(),
        "plan_spec_r2_commit handles all 4 parity combinations and rejects out-of-bounds",
        || "plan_spec_r2_commit parity/bounds check failed".to_string(),
    )?;
    let mut neg_pol = KvR2Policy::with_exact_caps(16, 8, 24, 4);
    let _ = neg_pol.advance_non_spec(0, 5).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 2, "KvR2Policy advance_non_spec", e)
    })?;
    let bad_start = neg_pol.begin_spec_stash(4, 2).is_err();
    let bad_zero = neg_pol.begin_spec_stash(5, 0).is_err();
    let bad_over_m = neg_pol.begin_spec_stash(5, 5).is_err();
    let bad_odd_rewind = neg_pol.rewind_even(3).is_err();
    let bad_fwd_rewind = neg_pol.rewind_even(6).is_err();
    let ok_stash = neg_pol.begin_spec_stash(5, 3).is_ok();
    let bad_double_stash = neg_pol.begin_spec_stash(5, 1).is_err();
    let bad_non_spec_while_stashed = neg_pol.advance_non_spec(5, 1).is_err();
    let bad_commit_start = neg_pol.commit_spec(4, 6).is_err();
    let bad_commit_over = neg_pol.commit_spec(5, 9).is_err();
    let ok_commit = neg_pol.commit_spec(5, 7) == Ok(SpecR2CommitAction::RestoreFromStash { row: 1 });
    let inv_after_neg = neg_pol.verify_invariants().is_ok();
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        bad_start
            && bad_zero
            && bad_over_m
            && bad_odd_rewind
            && bad_fwd_rewind
            && ok_stash
            && bad_double_stash
            && bad_non_spec_while_stashed
            && bad_commit_start
            && bad_commit_over
            && ok_commit
            && inv_after_neg
            && neg_pol.seq_len() == 7
            && neg_pol.stash().is_none(),
        "KvR2Policy rejects invalid stash/commit/rewind/non-spec transitions without corrupting invariants",
        || {
            format!(
                "start={bad_start} zero={bad_zero} over_m={bad_over_m} odd={bad_odd_rewind} fwd={bad_fwd_rewind} dbl={bad_double_stash} ns={bad_non_spec_while_stashed} inv={inv_after_neg}"
            )
        },
    )?;
    checks += 3;

    let dim = 8usize;
    let swa = 128usize;
    let ring_sz = swa + 256 + 32;

    if exhaustive {
        for &start_pos in &[0usize, 1, 2, 3, 126, 127, 415, 416, 417] {
            for nt in 1..=DSV41_MAX_SPEC_M {
                for accepted in 0..=nt {
                    let mut oracle = MockKvR2Model::new(1024, ring_sz, swa, dim);
                    let mut spec = MockKvR2Model::new(1024, ring_sz, swa, dim);
                    for p in 0..start_pos {
                        let tok = (p as i32 * 7 + 3) % 1000;
                        oracle.forward_chunk(&[tok], false);
                        spec.forward_chunk(&[tok], false);
                    }
                    let mut verify_toks = Vec::with_capacity(nt);
                    for i in 0..nt {
                        if i < accepted {
                            verify_toks.push(((start_pos + i) as i32 * 11 + 5) % 1000);
                        } else {
                            verify_toks.push(99_000 + i as i32);
                        }
                    }
                    spec.forward_chunk(&verify_toks, true);
                    spec.commit_spec_kv(start_pos, start_pos + accepted, seed, start_pos as u64)?;
                    for &tok in &verify_toks[..accepted] {
                        oracle.forward_chunk(&[tok], false);
                    }
                    spec.assert_matches_bit_exact(&oracle, seed, start_pos as u64)?;
                    for extra in 0..3 {
                        let next_tok = 500 + extra * 13;
                        oracle.forward_chunk(&[next_tok], false);
                        spec.forward_chunk(&[next_tok], false);
                        spec.assert_matches_bit_exact(&oracle, seed, (start_pos + extra as usize) as u64)?;
                    }
                    checks += 1;
                }
            }
        }
    }

    let mut oracle = MockKvR2Model::new(1024, ring_sz, swa, dim);
    let mut spec = MockKvR2Model::new(1024, ring_sz, swa, dim);
    let mut tick = 0u64;
    let target_len = 520usize;
    while oracle.seq_len < target_len {
        tick += 1;
        let start_pos = spec.seq_len;
        let k = rng.range_usize(1, 7);
        let m = (1 + k).min(target_len - start_pos).min(DSV41_MAX_SPEC_M);
        let accept_n = rng.range_usize(1, m);
        let mut batch = Vec::with_capacity(m);
        for i in 0..m {
            if i < accept_n {
                batch.push(rng.range_i32(0, 129_279));
            } else {
                batch.push(120_000 + i as i32);
            }
        }
        spec.forward_chunk(&batch, true);
        spec.commit_spec_kv(start_pos, start_pos + accept_n, seed, tick)?;
        for &tok in &batch[..accept_n] {
            oracle.forward_chunk(&[tok], false);
        }
        spec.assert_matches_bit_exact(&oracle, seed, tick)?;
        checks += 1;
    }

    Ok(checks)
}

#[derive(Clone)]
pub(super) struct MockDsparkKvRing {
    pub(super) sliding_window: usize,
    pub(super) mtp_kv_ring: Vec<[u32; 4]>,
    pub(super) kv_history_ring: Vec<[u32; 4]>,
    pub(super) kv_history_valid_from: usize,
    pub(super) committed_seq_len: usize,
}

impl MockDsparkKvRing {
    pub(super) fn new(sliding_window: usize) -> Self {
        Self {
            sliding_window,
            mtp_kv_ring: vec![[0u32; 4]; sliding_window],
            kv_history_ring: vec![[0u32; 4]; DSPARK_HISTORY_RING_SLOTS],
            kv_history_valid_from: 0,
            committed_seq_len: 0,
        }
    }

    pub(super) fn synth_row(tok: i32, pos: usize) -> [u32; 4] {
        let base = ((tok as u32).wrapping_mul(0x9E37_79B1)) ^ ((pos as u32).wrapping_mul(0x85EB_CA77));
        [
            base,
            base.rotate_left(7) ^ 0xA5A5_5A5A,
            base.rotate_left(13) ^ 0x3C3C_C3C3,
            base.rotate_left(21) ^ 0xF00D_1234,
        ]
    }

    pub(super) fn reset(&mut self) {
        self.mtp_kv_ring.fill([0u32; 4]);
        self.kv_history_ring.fill([0u32; 4]);
        self.kv_history_valid_from = 0;
        self.committed_seq_len = 0;
    }

    pub(super) fn invalidate_kv(&mut self) {
        self.committed_seq_len = 0;
        self.kv_history_valid_from = usize::MAX;
    }

    pub(super) fn can_rewind_kv(&self, new_seq_len: usize, slot_seq_len: usize) -> bool {
        if self.kv_history_valid_from == usize::MAX {
            return false;
        }
        if self.committed_seq_len != slot_seq_len || new_seq_len > slot_seq_len {
            return false;
        }
        if new_seq_len == slot_seq_len {
            return true;
        }
        let need_start = new_seq_len.saturating_sub(self.sliding_window);
        need_start >= self.kv_history_valid_from
    }

    pub(super) fn inject_committed_kv(&mut self, tokens: &[i32], start_pos: usize) {
        let n_committed = tokens.len();
        if n_committed == 0 {
            return;
        }
        let cap_n = n_committed.min(DSPARK_CAPTURE_MAX_M);
        let cap_off = n_committed - cap_n;
        let cap_start_pos = start_pos + cap_off;
        let end_pos = start_pos + n_committed;
        for j in 0..cap_n {
            let pos = cap_start_pos + j;
            let row = Self::synth_row(tokens[cap_off + j], pos);
            self.mtp_kv_ring[pos % self.sliding_window] = row;
            self.kv_history_ring[pos % DSPARK_HISTORY_RING_SLOTS] = row;
        }
        if cap_start_pos != self.committed_seq_len || self.kv_history_valid_from > cap_start_pos {
            self.kv_history_valid_from = cap_start_pos;
        }
        self.kv_history_valid_from = self
            .kv_history_valid_from
            .max(end_pos.saturating_sub(DSPARK_HISTORY_RING_SLOTS));
        self.committed_seq_len = end_pos;
    }

    pub(super) fn rewind_kv(&mut self, new_seq_len: usize) -> Result<(), String> {
        if new_seq_len == self.committed_seq_len {
            return Ok(());
        }
        let swa = self.sliding_window;
        let need_start = new_seq_len.saturating_sub(swa);
        if new_seq_len > self.committed_seq_len || need_start < self.kv_history_valid_from {
            return Err(format!(
                "DSpark rewind_kv({new_seq_len}) out of history range [{}..={}]",
                self.kv_history_valid_from, self.committed_seq_len
            ));
        }
        if new_seq_len == 0 {
            self.reset();
            return Ok(());
        }
        let mut pos = need_start;
        while pos < new_seq_len {
            let dst_slot = pos % swa;
            let src_slot = pos % DSPARK_HISTORY_RING_SLOTS;
            let seg = (new_seq_len - pos)
                .min(swa - dst_slot)
                .min(DSPARK_HISTORY_RING_SLOTS - src_slot);
            for k in 0..seg {
                self.mtp_kv_ring[dst_slot + k] = self.kv_history_ring[src_slot + k];
            }
            pos += seg;
        }
        self.committed_seq_len = new_seq_len;
        Ok(())
    }

    pub(super) fn assert_live_swa_exact(
        &self,
        tokens: &[i32],
        seed: u64,
        tick: u64,
    ) -> Result<(), SimFailure> {
        let scenario = "dsv41_multislot_kv_and_dspark_rewind";
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            self.committed_seq_len == tokens.len(),
            "DSpark committed_seq_len matches slot 0 token count",
            || format!("committed={} tokens={}", self.committed_seq_len, tokens.len()),
        )?;
        let live_start = tokens.len().saturating_sub(self.sliding_window);
        for p in live_start..tokens.len() {
            let got = self.mtp_kv_ring[p % self.sliding_window];
            let exp = Self::synth_row(tokens[p], p);
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                got == exp,
                "DSpark live SWA KV ring matches fresh oracle bit-for-bit after rewind/inject",
                || format!("pos={p} len={} got={got:?} exp={exp:?}", tokens.len()),
            )?;
        }
        Ok(())
    }
}

pub(super) fn run_dsv41_multislot_kv_and_dspark_rewind_dst(
    seed: u64,
    ticks: u64,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "dsv41_multislot_kv_and_dspark_rewind";
    let mut rng = SimRng::new(seed ^ 0x5107_000A);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0xD504_5107;

    for lyr in 0..64usize {
        let got = Dsv41KvCache::comp_slot_for_src_layer(lyr);
        let exp = match lyr {
            2 => Some(0),
            8 => Some(1),
            14 => Some(2),
            20 => Some(3),
            _ => None,
        };
        check_invariant(
            SUITE,
            scenario,
            seed,
            0,
            got == exp,
            "Dsv41KvCache::comp_slot_for_src_layer maps exact source layers [2, 8, 14, 20]",
            || format!("lyr={lyr} got={got:?} exp={exp:?}"),
        )?;
    }

    let anchor_tok = rng.range_i32(0, 100_000);
    let anchor_pos = rng.range_usize(0, 8192);
    let (blk_ids, blk_pos) = build_dspark_block_inputs(anchor_tok, anchor_pos, DSPARK_NOISE_TOKEN_ID);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        blk_ids[0] == anchor_tok
            && blk_ids[1..DSPARK_BLOCK_SIZE]
                .iter()
                .all(|&t| t == DSPARK_NOISE_TOKEN_ID)
            && blk_pos
                .iter()
                .enumerate()
                .all(|(i, &p)| p == (anchor_pos + i) as i32),
        "build_dspark_block_inputs builds exact anchor + 4 noise tokens and contiguous positions",
        || format!("ids={blk_ids:?} pos={blk_pos:?}"),
    )?;

    for step in 0..16u64 {
        let sp = rng.range_usize(0, 4096);
        let nc = rng.range_usize(0, 512);
        let sw = [64usize, 128, 256][rng.next_usize(3)];
        let (local_off, first_pos, take) = plan_dspark_kv_injection(sp, nc, sw);
        check_invariant(
            SUITE,
            scenario,
            seed,
            2 + step,
            take == nc.min(sw)
                && local_off + take == nc
                && first_pos == sp + local_off
                && first_pos + take == sp + nc,
            "plan_dspark_kv_injection exact tail window math",
            || format!("sp={sp} nc={nc} sw={sw} off={local_off} first={first_pos} take={take}"),
        )?;
    }
    checks += 3;

    {
        let mut ds = MockDsparkKvRing::new(DSPARK_SLIDING_WINDOW);
        let mut toks = Vec::new();
        let total_adv = DSPARK_HISTORY_RING_SLOTS + 64;
        let mut pos = 0usize;
        while pos < total_adv {
            let chunk = rng.range_usize(1, 32).min(total_adv - pos);
            let mut seg = Vec::with_capacity(chunk);
            for j in 0..chunk {
                seg.push(((pos + j) as i32 * 17 + 11) % 50_000);
            }
            ds.inject_committed_kv(&seg, pos);
            toks.extend_from_slice(&seg);
            pos += chunk;
        }
        let valid_from = ds.kv_history_valid_from;
        let boundary_ok = valid_from + DSPARK_SLIDING_WINDOW;
        let boundary_too_old = boundary_ok - 1;
        check_invariant(
            SUITE,
            scenario,
            seed,
            20,
            !ds.can_rewind_kv(boundary_too_old, toks.len())
                && ds.rewind_kv(boundary_too_old).is_err()
                && ds.can_rewind_kv(boundary_ok, toks.len())
                && !ds.can_rewind_kv(toks.len() + 1, toks.len())
                && !ds.can_rewind_kv(boundary_ok, toks.len() - 1),
            "DSpark history ring exact boundary enforcement at 512-slot wraparound",
            || format!("valid_from={valid_from} ok={boundary_ok} too_old={boundary_too_old}"),
        )?;
        ds.rewind_kv(boundary_ok).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 21, "DSpark exact boundary rewind", e)
        })?;
        toks.truncate(boundary_ok);
        ds.assert_live_swa_exact(&toks, seed, 21)?;

        ds.invalidate_kv();
        check_invariant(
            SUITE,
            scenario,
            seed,
            22,
            !ds.can_rewind_kv(boundary_ok, toks.len())
                && !ds.can_rewind_kv(10, toks.len())
                && ds.rewind_kv(10).is_err(),
            "DSpark invalidate_kv blocks all stale prefix rewinds until reset",
            || "invalidate_kv failed to block rewind".to_string(),
        )?;
        checks += 3;
    }

    const N_SLOTS: usize = 4;
    let dim = 4usize;
    let max_ctx = 1024usize;
    let swa = 128usize;
    let ring_sz = 384usize;
    let mut slots: Vec<MockKvR2Model> = (0..N_SLOTS)
        .map(|_| MockKvR2Model::new(max_ctx, ring_sz, swa, dim))
        .collect();
    let mut slot_tokens: Vec<Vec<i32>> = vec![Vec::new(); N_SLOTS];
    let mut slot_in_use = [false; N_SLOTS];
    let mut dspark = MockDsparkKvRing::new(DSPARK_SLIDING_WINDOW);
    let mut dspark_synced = true;

    let rebuild_oracle = |toks: &[i32]| -> MockKvR2Model {
        let mut o = MockKvR2Model::new(max_ctx, ring_sz, swa, dim);
        if !toks.is_empty() {
            o.forward_chunk(toks, false);
        }
        o
    };

    let sim_ticks = ticks.min(96);
    for tick in 0..sim_ticks {
        let op = rng.next_usize(100);
        let has_free = slot_in_use.iter().any(|&u| !u);
        let active_sids: Vec<usize> = (0..N_SLOTS).filter(|&s| slot_in_use[s]).collect();

        if has_free && (active_sids.is_empty() || op < 38) {
            let mut prompt: Vec<i32> = Vec::new();
            let free_nonempty: Vec<usize> = (0..N_SLOTS)
                .filter(|&s| !slot_in_use[s] && !slot_tokens[s].is_empty())
                .collect();
            if !free_nonempty.is_empty() && rng.chance(3, 4) {
                let src = free_nonempty[rng.next_usize(free_nonempty.len())];
                let max_p = slot_tokens[src].len();
                let share = rng.range_usize(1, max_p);
                prompt.extend_from_slice(&slot_tokens[src][..share]);
                let add = rng.range_usize(1, 24).min(max_ctx - 32 - prompt.len().min(max_ctx - 33));
                for _ in 0..add.max(1) {
                    prompt.push(rng.range_i32(0, 65_535));
                }
            } else {
                let plen = if rng.chance(1, 6) {
                    rng.range_usize(260, 310)
                } else {
                    rng.range_usize(4, 48)
                };
                for _ in 0..plen {
                    prompt.push(rng.range_i32(0, 65_535));
                }
            }
            if prompt.len() >= max_ctx - 24 {
                prompt.truncate(max_ctx - 24);
            }

            let mut chosen: Option<(usize, usize)> = None;
            for sid in 0..N_SLOTS {
                if slot_in_use[sid] {
                    continue;
                }
                let mut reuse = Dsv41ModelRunner::compute_safe_prefix_reuse(
                    &slot_tokens[sid],
                    &prompt,
                    swa,
                    ring_sz,
                );
                if sid == 0 && reuse > 0 && !dspark.can_rewind_kv(reuse, slot_tokens[0].len()) {
                    reuse = 0;
                }
                if chosen.map_or(true, |(_, best_r)| reuse > best_r) {
                    chosen = Some((sid, reuse));
                }
            }
            let (sid, reuse) = chosen.unwrap();
            let peer_snaps: Vec<(usize, MockKvR2Model)> = (0..N_SLOTS)
                .filter(|&s| s != sid)
                .map(|s| (s, slots[s].clone()))
                .collect();

            if reuse == 0 {
                slots[sid].reset();
                slot_tokens[sid].clear();
                if sid == 0 {
                    dspark.reset();
                    dspark_synced = true;
                }
            } else if reuse < slot_tokens[sid].len() {
                slots[sid].rewind_even(reuse).map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, tick, "multi-slot rewind_even", e)
                })?;
                if sid == 0 {
                    dspark.rewind_kv(reuse).map_err(|e| {
                        SimFailure::new(SUITE, scenario, seed, tick, "DSpark rewind_kv", e)
                    })?;
                    dspark_synced = true;
                }
                slot_tokens[sid].truncate(reuse);
            }

            slot_in_use[sid] = true;
            let suffix = &prompt[reuse..];
            if sid == 0 && suffix.len() > DSPARK_CAPTURE_MAX_M {
                let (bulk, chunks) =
                    plan_dspark_prefill_chunks(suffix.len(), DSPARK_SLIDING_WINDOW, 64);
                if bulk > 0 {
                    slots[0].forward_chunk(&suffix[..bulk], false);
                    dspark.inject_committed_kv(&suffix[..bulk], reuse);
                }
                for (a, b) in chunks {
                    slots[0].forward_chunk(&suffix[a..b], false);
                    dspark.inject_committed_kv(&suffix[a..b], reuse + a);
                }
            } else {
                slots[sid].forward_chunk(suffix, false);
                if sid == 0 && dspark_synced {
                    dspark.inject_committed_kv(suffix, reuse);
                }
            }
            slot_tokens[sid].extend_from_slice(suffix);

            for (psid, snap) in &peer_snaps {
                slots[*psid].assert_matches_bit_exact(snap, seed, tick)?;
            }
            let oracle = rebuild_oracle(&slot_tokens[sid]);
            slots[sid].assert_matches_bit_exact(&oracle, seed, tick)?;
            if sid == 0 && dspark_synced {
                dspark.assert_live_swa_exact(&slot_tokens[0], seed, tick)?;
            }
            trace_hash = trace_hash.wrapping_mul(31).wrapping_add(
                ((sid as u64) << 20) ^ ((reuse as u64) << 8) ^ (slot_tokens[sid].len() as u64),
            );
            checks += 1;
        } else if !active_sids.is_empty() && op < 68 {
            let sid = active_sids[rng.next_usize(active_sids.len())];
            let start_pos = slots[sid].seq_len;
            if start_pos + DSV41_MAX_SPEC_M < max_ctx {
                let peer_snaps: Vec<(usize, MockKvR2Model)> = (0..N_SLOTS)
                    .filter(|&s| s != sid)
                    .map(|s| (s, slots[s].clone()))
                    .collect();
                let nt = rng.range_usize(1, DSV41_MAX_SPEC_M);
                let accepted = rng.range_usize(0, nt);
                let mut batch = Vec::with_capacity(nt);
                for i in 0..nt {
                    batch.push(if i < accepted {
                        rng.range_i32(0, 65_535)
                    } else {
                        90_000 + i as i32
                    });
                }
                slots[sid].forward_chunk(&batch, true);
                slots[sid].commit_spec_kv(start_pos, start_pos + accepted, seed, tick)?;
                slot_tokens[sid].extend_from_slice(&batch[..accepted]);
                if sid == 0 && dspark_synced && accepted > 0 {
                    dspark.inject_committed_kv(&batch[..accepted], start_pos);
                }

                for (psid, snap) in &peer_snaps {
                    slots[*psid].assert_matches_bit_exact(snap, seed, tick)?;
                }
                let oracle = rebuild_oracle(&slot_tokens[sid]);
                slots[sid].assert_matches_bit_exact(&oracle, seed, tick)?;
                if sid == 0 && dspark_synced {
                    dspark.assert_live_swa_exact(&slot_tokens[0], seed, tick)?;
                }
                trace_hash = trace_hash.wrapping_mul(131).wrapping_add(
                    ((sid as u64) << 16) ^ ((nt as u64) << 8) ^ (accepted as u64),
                );
                checks += 1;
            }
        } else if active_sids.len() >= 2 && op < 85 {
            let mut touched_slot0 = false;
            for &sid in &active_sids {
                if slots[sid].seq_len + 1 < max_ctx {
                    let tok = rng.range_i32(0, 65_535);
                    slots[sid].forward_chunk(&[tok], false);
                    slot_tokens[sid].push(tok);
                    if sid == 0 {
                        touched_slot0 = true;
                    }
                }
            }
            if touched_slot0 {
                dspark.invalidate_kv();
                dspark_synced = false;
                if !slot_tokens[0].is_empty() {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        !dspark.can_rewind_kv(slot_tokens[0].len(), slot_tokens[0].len())
                            && !dspark.can_rewind_kv(
                                (slot_tokens[0].len() / 2) & !1,
                                slot_tokens[0].len(),
                            ),
                        "multi-slot decode touching slot 0 invalidates DSpark KV cleanly",
                        || format!("slot0_len={}", slot_tokens[0].len()),
                    )?;
                }
            }
            for &sid in &active_sids {
                let oracle = rebuild_oracle(&slot_tokens[sid]);
                slots[sid].assert_matches_bit_exact(&oracle, seed, tick)?;
            }
            trace_hash = trace_hash
                .wrapping_mul(257)
                .wrapping_add(active_sids.len() as u64);
            checks += 1;
        } else if !active_sids.is_empty() {
            let sid = active_sids[rng.next_usize(active_sids.len())];
            slot_in_use[sid] = false;
            trace_hash = trace_hash.wrapping_mul(17).wrapping_add(sid as u64);
        }
    }

    Ok((checks, trace_hash))
}

pub(super) fn run_dsv41_w6_multislot_hybrid_and_spec_sync_dst(
    seed: u64,
    ticks: u64,
    exhaustive: bool,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "dsv41_w6_multislot_hybrid_and_spec_sync_dst";
    let mut rng = SimRng::new(seed ^ 0xD546_C401);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0x5746_D541_C401_0001;

    if exhaustive {
        let dspark_src = include_str!("../../../ti-dsv41/src/dspark/runner/mod.rs");
        let runner_src = include_str!("../../../ti-server/src/dsv41_runner.rs");
        let cfg_ms4_src = include_str!("../../../../configs/best-dsv41-hybrid-ms4.json");
        check_invariant(
            SUITE,
            scenario,
            seed,
            0,
            dspark_src.contains("const DSPARK_PRELOAD_SYNC_BUDGET_MS: u64 = 8_750;")
                && dspark_src.contains("if self.kv_history_valid_from == usize::MAX {\n            return false;\n        }"),
            "dspark.rs pins DSPARK_PRELOAD_SYNC_BUDGET_MS=8750 and can_rewind_kv usize::MAX sentinel",
            || "missing DSPARK_PRELOAD_SYNC_BUDGET_MS=8750 or usize::MAX sentinel in dspark.rs".to_string(),
        )?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            runner_src.contains("suffix_sync_state: Option<(usize, usize)>,")
                && runner_src.contains("fn sync_single_slot_spec_state(&mut self, slot_id: usize)")
                && runner_src.contains("let start = cur_len.saturating_sub(4096);")
                && runner_src.contains("fn plan_cascade_step(")
                && runner_src.contains("if allow_dspark_now\n            && self.cascade.dspark_enabled")
                && runner_src.contains("self.plan_cascade_step(")
                && !runner_src.contains("self.cascade.dspark_enabled =")
                && runner_src.contains("if ds.model.committed_seq_len == start_pos || start_pos == 0 {")
                && runner_src.contains("let is_sole_active = self.active_slot_count() == 1;")
                && cfg_ms4_src.contains("\"--max-slots\", \"4\"")
                && cfg_ms4_src.contains("\"TI_DSV41_SPEC_MODE\": \"hybrid\""),
            "dsv41_runner.rs and best-dsv41-hybrid-ms4.json enforce Wave-6 unified multi-slot hybrid invariants",
            || "missing Wave-6 runner or hybrid-ms4 config contract".to_string(),
        )?;
        checks += 2;
    }

    {
        let mut ds = MockDsparkKvRing::new(DSPARK_SLIDING_WINDOW);
        let init_ok = ds.kv_history_valid_from == 0
            && ds.committed_seq_len == 0
            && ds.can_rewind_kv(0, 0)
            && !ds.can_rewind_kv(1, 0)
            && !ds.can_rewind_kv(0, 1);
        ds.invalidate_kv();
        let inv_zero_blocked = ds.kv_history_valid_from == usize::MAX
            && ds.committed_seq_len == 0
            && !ds.can_rewind_kv(0, 0)
            && !ds.can_rewind_kv(0, 16)
            && !ds.can_rewind_kv(16, 16);
        let probe_len = rng.range_usize(1, 512);
        let probe_new = rng.range_usize(0, probe_len);
        let inv_rand_blocked = !ds.can_rewind_kv(probe_new, probe_len)
            && !ds.can_rewind_kv(0, probe_len)
            && ds.rewind_kv(probe_len).is_err();
        ds.reset();
        let reset_restored = ds.kv_history_valid_from == 0
            && ds.committed_seq_len == 0
            && ds.can_rewind_kv(0, 0);
        let seg: Vec<i32> = (0..12).map(|i| 100 + i + (seed as i32 & 63)).collect();
        ds.invalidate_kv();
        ds.inject_committed_kv(&seg, 0);
        let pos0_recovered = ds.kv_history_valid_from == 0
            && ds.committed_seq_len == seg.len()
            && ds.can_rewind_kv(seg.len(), seg.len())
            && ds.can_rewind_kv(6, seg.len());
        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            init_ok && inv_zero_blocked && inv_rand_blocked && reset_restored && pos0_recovered,
            "can_rewind_kv usize::MAX sentinel blocks (0, 0) and all stale rewinds until reset or pos0==0 inject",
            || {
                format!(
                    "init={init_ok} inv0={inv_zero_blocked} invr={inv_rand_blocked} rst={reset_restored} rec={pos0_recovered}"
                )
            },
        )?;
        ds.assert_live_swa_exact(&seg, seed, 2)?;
        checks += 2;
    }

    {
        let mut cascade = HybridDraftCascade::new(
            SuffixDrafter::new(SuffixDraftConfig {
                cost_model: VerifyCostModel::tiberius_regime_b(),
                ..Default::default()
            }),
            DsparkConfidenceScheduler::regime_b(),
            true,
        );
        let mut suffix_sync_state: Option<(usize, usize)> = None;
        let base_tok = rng.range_i32(2000, 12_000);
        let mut slot_a: Vec<i32> = Vec::with_capacity(4224);
        for i in 0..4224i32 {
            slot_a.push(base_tok + i);
        }
        let old_pat_anchor = base_tok + 45;
        let old_pat_ctx: Vec<i32> = (40..45).map(|i| base_tok + i).collect();
        let recent_pat_anchor = base_tok + 4125;
        let recent_pat_ctx: Vec<i32> = (4120..4125).map(|i| base_tok + i).collect();

        let sync_state = |cascade: &mut HybridDraftCascade,
                          sync_st: &mut Option<(usize, usize)>,
                          slot_id: usize,
                          toks: &[i32]|
         -> bool {
            let cur_len = toks.len();
            let full_resync = match *sync_st {
                Some((prev_slot, prev_len)) if prev_slot == slot_id && cur_len >= prev_len => {
                    if cur_len > prev_len {
                        cascade.suffix.extend_tokens(&toks[prev_len..cur_len]);
                    }
                    false
                }
                _ => {
                    cascade.suffix.begin_sequence();
                    let start = cur_len.saturating_sub(4096);
                    if cur_len > start {
                        cascade.suffix.extend_tokens(&toks[start..cur_len]);
                    }
                    cascade.entropy_gate.reset();
                    true
                }
            };
            *sync_st = Some((slot_id, cur_len));
            full_resync
        };

        cascade.entropy_gate.observe_target_entropy(3.5);
        cascade.entropy_gate.trigger_low_roi_cooldown();
        let dirty_cd = cascade.entropy_gate.cooldown_remaining;
        let did_full_4k = sync_state(&mut cascade, &mut suffix_sync_state, 2, &slot_a);
        let plan_old = cascade.suffix.draft(&old_pat_ctx, old_pat_anchor, 4, 0.0, 0);
        let plan_recent = cascade.suffix.draft(&recent_pat_ctx, recent_pat_anchor, 4, 0.0, 0);
        check_invariant(
            SUITE,
            scenario,
            seed,
            3,
            dirty_cd > 0
                && did_full_4k
                && suffix_sync_state == Some((2, slot_a.len()))
                && cascade.entropy_gate.cooldown_remaining == 0
                && cascade.entropy_gate.ema_entropy == 0.0
                && cascade.entropy_gate.consecutive_triggers == 0
                && plan_old.tokens.is_empty()
                && !plan_recent.tokens.is_empty()
                && plan_recent.tokens[0].token_id == recent_pat_anchor + 1,
            "sync_single_slot_spec_state full resync caps replay to trailing 4096 tokens and resets TargetEntropyGate",
            || {
                format!(
                    "dirty_cd={dirty_cd} full={did_full_4k} cd={} old_k={} rec_k={}",
                    cascade.entropy_gate.cooldown_remaining,
                    plan_old.tokens.len(),
                    plan_recent.tokens.len()
                )
            },
        )?;

        cascade.entropy_gate.observe_target_entropy(2.8);
        cascade.entropy_gate.trigger_low_roi_cooldown();
        let cd_before_inc = cascade.entropy_gate.cooldown_remaining;
        let ema_before_inc = cascade.entropy_gate.ema_entropy;
        slot_a.push(base_tok + 4224);
        slot_a.push(base_tok + 4225);
        let did_full_inc = sync_state(&mut cascade, &mut suffix_sync_state, 2, &slot_a);
        let did_full_idem = sync_state(&mut cascade, &mut suffix_sync_state, 2, &slot_a);
        let preserved_inc = !did_full_inc
            && !did_full_idem
            && suffix_sync_state == Some((2, slot_a.len()))
            && cascade.entropy_gate.cooldown_remaining == cd_before_inc
            && cascade.entropy_gate.ema_entropy.to_bits() == ema_before_inc.to_bits();

        slot_a.truncate(4150);
        let did_full_trunc = sync_state(&mut cascade, &mut suffix_sync_state, 2, &slot_a);
        let resync_trunc_ok = did_full_trunc
            && suffix_sync_state == Some((2, 4150))
            && cascade.entropy_gate.cooldown_remaining == 0
            && cascade.entropy_gate.ema_entropy == 0.0;

        cascade.entropy_gate.trigger_low_roi_cooldown();
        let slot_b = vec![90_001, 90_002, 90_003, 90_004, 90_005, 90_006, 90_007];
        let did_full_switch = sync_state(&mut cascade, &mut suffix_sync_state, 1, &slot_b);
        let switch_ok = did_full_switch
            && suffix_sync_state == Some((1, slot_b.len()))
            && cascade.entropy_gate.cooldown_remaining == 0;
        check_invariant(
            SUITE,
            scenario,
            seed,
            4,
            preserved_inc && resync_trunc_ok && switch_ok,
            "sync_single_slot_spec_state preserves gate on incremental/idempotent steps and resets on truncation or slot switch",
            || format!("inc={preserved_inc} trunc={resync_trunc_ok} switch={switch_ok}"),
        )?;

        let mut mask_cascade = HybridDraftCascade::new(
            SuffixDrafter::new(SuffixDraftConfig {
                cost_model: VerifyCostModel::tiberius_regime_b(),
                ..Default::default()
            }),
            DsparkConfidenceScheduler::regime_b(),
            true,
        );
        let one_tok_seq = [40_000, 40_001, 40_002, 40_003, 40_004, 40_005, 40_099];
        mask_cascade.suffix.begin_sequence();
        mask_cascade.suffix.extend_tokens(&one_tok_seq);
        mask_cascade.suffix.begin_sequence();
        let dec_unmasked = mask_cascade.plan_step(&one_tok_seq[..5], 40_005, 1, 0.0, 0);
        let saved = mask_cascade.dspark_enabled;
        mask_cascade.dspark_enabled = saved && false;
        let dec_masked_hit = mask_cascade.plan_step(&one_tok_seq[..5], 40_005, 1, 0.0, 0);
        let dec_masked_miss = mask_cascade.plan_step(&[70_001, 70_002, 70_003, 70_004, 70_005], 70_006, 4, 0.0, 0);
        mask_cascade.dspark_enabled = saved;
        check_invariant(
            SUITE,
            scenario,
            seed,
            5,
            matches!(dec_unmasked, CascadeDecision::RunDspark)
                && matches!(dec_masked_hit, CascadeDecision::UseSuffix(ref p) if p.tokens.len() == 1 && p.tokens[0].token_id == 40_099)
                && matches!(dec_masked_miss, CascadeDecision::SkipToBaseline)
                && mask_cascade.dspark_enabled,
            "masking cascade.dspark_enabled suppresses RunDspark while allowing 1-token UseSuffix fallback and restoring flag",
            || {
                format!(
                    "unmasked={dec_unmasked:?} masked_hit={dec_masked_hit:?} masked_miss={dec_masked_miss:?} restored={}",
                    mask_cascade.dspark_enabled
                )
            },
        )?;
        checks += 3;
    }

    const N_SLOTS: usize = 4;
    let dim = 4usize;
    let max_ctx = 1024usize;
    let swa = 128usize;
    let ring_sz = 384usize;
    let mut slots: Vec<MockKvR2Model> = (0..N_SLOTS)
        .map(|_| MockKvR2Model::new(max_ctx, ring_sz, swa, dim))
        .collect();
    let mut slot_tokens: Vec<Vec<i32>> = vec![Vec::new(); N_SLOTS];
    let mut slot_in_use = [false; N_SLOTS];
    let mut dspark = MockDsparkKvRing::new(DSPARK_SLIDING_WINDOW);
    let mut dspark_synced = true;
    let mut r4_ready = false;
    let mut suffix_sync_state: Option<(usize, usize)> = None;
    let mut cascade = HybridDraftCascade::new(
        SuffixDrafter::new(SuffixDraftConfig {
            cost_model: VerifyCostModel::tiberius_regime_b(),
            ..Default::default()
        }),
        DsparkConfidenceScheduler::regime_b(),
        true,
    );
    cascade.entropy_gate.high_entropy_nats = 2.10;
    cascade.entropy_gate.wake_entropy_nats = 0.95;
    cascade.entropy_gate.base_cooldown_steps = 2;
    cascade.entropy_gate.max_cooldown_steps = 12;

    let rebuild_oracle = |toks: &[i32]| -> MockKvR2Model {
        let mut o = MockKvR2Model::new(max_ctx, ring_sz, swa, dim);
        if !toks.is_empty() {
            o.forward_chunk(toks, false);
        }
        o
    };

    let sync_spec = |cascade: &mut HybridDraftCascade,
                     sync_st: &mut Option<(usize, usize)>,
                     slot_id: usize,
                     toks: &[i32]|
     -> bool {
        let cur_len = toks.len();
        let full = match *sync_st {
            Some((ps, pl)) if ps == slot_id && cur_len >= pl => {
                if cur_len > pl {
                    cascade.suffix.extend_tokens(&toks[pl..cur_len]);
                }
                false
            }
            _ => {
                cascade.suffix.begin_sequence();
                let start = cur_len.saturating_sub(4096);
                if cur_len > start {
                    cascade.suffix.extend_tokens(&toks[start..cur_len]);
                }
                cascade.entropy_gate.reset();
                true
            }
        };
        *sync_st = Some((slot_id, cur_len));
        full
    };

    let mut cnt_m1_to_multi = 0u64;
    let mut cnt_multi_to_m1_slot0 = 0u64;
    let mut cnt_multi_to_m1_peer = 0u64;
    let mut cnt_finish_spec_invalidated_guard = 0u64;
    let mut cnt_finish_spec_pos0_recover = 0u64;
    let mut cnt_masked_non_slot0 = 0u64;
    let mut cnt_masked_invalidated_slot0 = 0u64;
    let mut cnt_full_resync = 0u64;
    let mut cnt_dspark_fired = 0u64;
    let mut cnt_non_sole_slot0_inv = 0u64;
    let mut cnt_dspark_recovered = 0u64;

    let sim_ticks = ticks.clamp(80, 160);
    let r4_ready_tick = 12u64;

    let pat_base = rng.range_i32(3000, 9000);
    let make_repeating_prompt = |base: i32, extra: i32| -> Vec<i32> {
        let mut p = Vec::with_capacity(28);
        for rep in 0..2 {
            for j in 0..10 {
                p.push(base + j);
            }
            if rep == 0 {
                p.push(base + 10);
                p.push(base + 11);
            }
        }
        p.push(base + extra);
        p
    };

    for tick in 0..sim_ticks {
        if tick == r4_ready_tick {
            r4_ready = true;
        }
        let prev_active = slot_in_use.iter().filter(|&&u| u).count();

        let action = match tick {
            0 => 0usize,
            1 => 1usize,
            2 => 2usize,
            3 => 3usize,
            4 => 4usize,
            5 => 5usize,
            6 => 6usize,
            7 => 7usize,
            8 => 8usize,
            9 => 9usize,
            10 => 10usize,
            11 => 11usize,
            12 => 12usize,
            _ => 20 + rng.next_usize(100),
        };

        if action == 0 {
            let p0 = make_repeating_prompt(pat_base, 1);
            slots[0].reset();
            slot_tokens[0].clear();
            dspark.reset();
            dspark_synced = true;
            slot_in_use[0] = true;
            slots[0].forward_chunk(&p0, false);
            dspark.inject_committed_kv(&p0, 0);
            slot_tokens[0].extend_from_slice(&p0);
            cascade.suffix.begin_sequence();
            cascade.suffix.extend_tokens(&slot_tokens[0]);
            cascade.entropy_gate.reset();
            suffix_sync_state = Some((0, slot_tokens[0].len()));
        } else if action == 1 {
            let p1 = make_repeating_prompt(pat_base + 500, 2);
            let p2 = make_repeating_prompt(pat_base + 1000, 3);
            let p3 = make_repeating_prompt(pat_base + 1500, 4);
            for (sid, pr) in [(1usize, &p1), (2usize, &p2), (3usize, &p3)] {
                slots[sid].reset();
                slot_tokens[sid].clear();
                slot_in_use[sid] = true;
                slots[sid].forward_chunk(pr, false);
                slot_tokens[sid].extend_from_slice(pr);
            }
            suffix_sync_state = None;
            cnt_m1_to_multi += 1;
        } else if action == 2 {
            let pos0 = slots[0].seq_len;
            let extra_tok = pat_base + 77;
            slots[0].forward_chunk(&[extra_tok], false);
            slot_tokens[0].push(extra_tok);
            let is_sole_active = slot_in_use.iter().filter(|&&u| u).count() == 1;
            if is_sole_active && (dspark.committed_seq_len == pos0 || pos0 == 0) {
                dspark.inject_committed_kv(&[extra_tok], pos0);
                dspark_synced = true;
            } else {
                dspark.invalidate_kv();
                dspark_synced = false;
                cnt_non_sole_slot0_inv += 1;
            }
            suffix_sync_state = None;
        } else if action == 3 {
            suffix_sync_state = None;
            for sid in 0..N_SLOTS {
                if slot_in_use[sid] && slots[sid].seq_len + 1 < max_ctx {
                    let tok = pat_base + (sid as i32) * 500 + 5;
                    slots[sid].forward_chunk(&[tok], false);
                    slot_tokens[sid].push(tok);
                }
            }
            dspark.invalidate_kv();
            dspark_synced = false;
        } else if action == 4 {
            for sid in [0usize, 1, 3] {
                slot_in_use[sid] = false;
                if suffix_sync_state.is_some_and(|(s, _)| s == sid) {
                    suffix_sync_state = None;
                }
            }
            cascade.entropy_gate.observe_target_entropy(3.4);
            cascade.entropy_gate.trigger_low_roi_cooldown();
            cnt_multi_to_m1_peer += 1;
        } else if action == 5 {
            let sid = 2usize;
            let anchor_pos = slots[sid].seq_len;
            let full = sync_spec(&mut cascade, &mut suffix_sync_state, sid, &slot_tokens[sid]);
            if full {
                cnt_full_resync += 1;
            }
            let dspark_ready_now = sid == 0 && dspark.committed_seq_len == anchor_pos && r4_ready;
            let saved = cascade.dspark_enabled;
            cascade.dspark_enabled = saved && dspark_ready_now;
            let anchor_tok = *slot_tokens[sid].last().unwrap();
            let dec = cascade.plan_step(&slot_tokens[sid], anchor_tok, 4, 0.0, 0);
            cascade.dspark_enabled = saved;
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                full
                    && cascade.entropy_gate.cooldown_remaining == 0
                    && !matches!(dec, CascadeDecision::RunDspark)
                    && cascade.dspark_enabled == saved,
                "M>1 -> M=1 on peer slot 2 resyncs suffix/entropy gate and masks RunDspark cleanly",
                || format!("full={full} cd={} dec={dec:?}", cascade.entropy_gate.cooldown_remaining),
            )?;
            cnt_masked_non_slot0 += 1;
            let next_tok = pat_base + 1000 + 6;
            slots[sid].forward_chunk(&[next_tok], false);
            slot_tokens[sid].push(next_tok);
            let _ = sync_spec(&mut cascade, &mut suffix_sync_state, sid, &slot_tokens[sid]);
        } else if action == 6 {
            slot_in_use[0] = true;
            slot_in_use[2] = false;
            if suffix_sync_state.is_some_and(|(s, _)| s == 2) {
                suffix_sync_state = None;
            }
            cascade.entropy_gate.observe_target_entropy(3.2);
            cascade.entropy_gate.trigger_low_roi_cooldown();
            cnt_multi_to_m1_slot0 += 1;
        } else if action == 7 {
            let sid = 0usize;
            let anchor_pos = slots[sid].seq_len;
            let full = sync_spec(&mut cascade, &mut suffix_sync_state, sid, &slot_tokens[sid]);
            if full {
                cnt_full_resync += 1;
            }
            let dspark_ready_now = sid == 0 && dspark.committed_seq_len == anchor_pos && r4_ready;
            let saved = cascade.dspark_enabled;
            cascade.dspark_enabled = saved && dspark_ready_now;
            let anchor_tok = pat_base + 5;
            let dec = cascade.plan_step(&slot_tokens[sid], anchor_tok, 4, 0.0, 0);
            cascade.dspark_enabled = saved;
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                full
                    && !dspark_ready_now
                    && !matches!(dec, CascadeDecision::RunDspark)
                    && cascade.dspark_enabled == saved
                    && cascade.entropy_gate.cooldown_remaining == 0,
                "invalidated slot 0 masks dspark_enabled to false and prevents RunDspark while restoring flag",
                || format!("full={full} ready={dspark_ready_now} dec={dec:?}"),
            )?;
            cnt_masked_invalidated_slot0 += 1;

            let start_pos = slots[0].seq_len;
            let verify_batch = [pat_base + 6, pat_base + 7, pat_base + 8];
            let accepted = 2usize;
            slots[0].forward_chunk(&verify_batch, true);
            slot_tokens[0].extend_from_slice(&verify_batch);
            let new_len = start_pos + accepted;
            slot_tokens[0].truncate(new_len);
            let _ = sync_spec(&mut cascade, &mut suffix_sync_state, 0, &slot_tokens[0]);
            slots[0].commit_spec_kv(start_pos, new_len, seed, tick)?;
            if new_len > start_pos {
                if dspark.committed_seq_len == start_pos || start_pos == 0 {
                    dspark.inject_committed_kv(&slot_tokens[0][start_pos..new_len], start_pos);
                    dspark_synced = true;
                } else {
                    dspark.invalidate_kv();
                    dspark_synced = false;
                    cnt_finish_spec_invalidated_guard += 1;
                }
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                !dspark_synced
                    && dspark.committed_seq_len == 0
                    && dspark.kv_history_valid_from == usize::MAX
                    && !dspark.can_rewind_kv(0, 0),
                "finish_spec_verify on invalidated slot 0 with start_pos > 0 keeps DSpark invalidated",
                || {
                    format!(
                        "synced={dspark_synced} comm={} vf={}",
                        dspark.committed_seq_len, dspark.kv_history_valid_from
                    )
                },
            )?;
        } else if action == 8 {
            slot_in_use[0] = false;
            if suffix_sync_state.is_some_and(|(s, _)| s == 0) {
                suffix_sync_state = None;
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                suffix_sync_state.is_none(),
                "free_seq clears suffix_sync_state when freeing synced slot",
                || format!("suffix_sync_state={suffix_sync_state:?}"),
            )?;
        } else if action == 9 {
            slots[0].reset();
            slot_tokens[0].clear();
            dspark.invalidate_kv();
            let pre_invalid = dspark.kv_history_valid_from == usize::MAX && !dspark.can_rewind_kv(0, 0);
            slot_in_use[0] = true;
            let start_pos = 0usize;
            let batch = [pat_base + 20, pat_base + 21, pat_base + 22];
            slots[0].forward_chunk(&batch, true);
            slot_tokens[0].extend_from_slice(&batch);
            let new_len = 2usize;
            slot_tokens[0].truncate(new_len);
            let _ = sync_spec(&mut cascade, &mut suffix_sync_state, 0, &slot_tokens[0]);
            slots[0].commit_spec_kv(start_pos, new_len, seed, tick)?;
            if dspark.committed_seq_len == start_pos || start_pos == 0 {
                dspark.inject_committed_kv(&slot_tokens[0][start_pos..new_len], start_pos);
                dspark_synced = true;
                cnt_finish_spec_pos0_recover += 1;
            } else {
                dspark.invalidate_kv();
                dspark_synced = false;
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                pre_invalid && dspark_synced && dspark.committed_seq_len == new_len && dspark.kv_history_valid_from == 0,
                "finish_spec_verify at start_pos == 0 recovers DSpark KV coherence cleanly",
                || {
                    format!(
                        "synced={dspark_synced} comm={} vf={}",
                        dspark.committed_seq_len, dspark.kv_history_valid_from
                    )
                },
            )?;
        } else if action == 10 {
            slot_in_use[0] = false;
            suffix_sync_state = None;
            dspark.invalidate_kv();
            dspark_synced = false;
        } else if action == 11 {
            let mut prompt = slot_tokens[0].clone();
            prompt.extend_from_slice(&make_repeating_prompt(pat_base + 2000, 9));
            let raw_reuse = Dsv41ModelRunner::compute_safe_prefix_reuse(
                &slot_tokens[0],
                &prompt,
                swa,
                ring_sz,
            );
            let mut reuse = raw_reuse;
            if reuse > 0 && !dspark.can_rewind_kv(reuse, slot_tokens[0].len()) {
                reuse = 0;
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                raw_reuse > 0 && reuse == 0,
                "invalidated DSpark blocks non-zero prefix reuse on slot 0 and forces clean reset",
                || format!("raw_reuse={raw_reuse} reuse={reuse}"),
            )?;
            slots[0].reset();
            slot_tokens[0].clear();
            dspark.reset();
            dspark_synced = true;
            cnt_dspark_recovered += 1;
            slot_in_use[0] = true;
            slots[0].forward_chunk(&prompt, false);
            dspark.inject_committed_kv(&prompt, 0);
            slot_tokens[0].extend_from_slice(&prompt);
            cascade.suffix.begin_sequence();
            cascade.suffix.extend_tokens(&slot_tokens[0]);
            cascade.entropy_gate.reset();
            suffix_sync_state = Some((0, slot_tokens[0].len()));
        } else if action == 12 {
            let sid = 0usize;
            let anchor_pos = slots[sid].seq_len;
            let _ = sync_spec(&mut cascade, &mut suffix_sync_state, sid, &slot_tokens[sid]);
            let dspark_ready_now = sid == 0 && dspark.committed_seq_len == anchor_pos && r4_ready;
            let saved = cascade.dspark_enabled;
            cascade.dspark_enabled = saved && dspark_ready_now;
            let dec = cascade.plan_step(&slot_tokens[sid], 88_888, 4, 0.0, 0);
            cascade.dspark_enabled = saved;
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                dspark_ready_now && matches!(dec, CascadeDecision::RunDspark) && cascade.dspark_enabled == saved,
                "post-recovery ready slot 0 fires RunDspark cleanly",
                || format!("ready={dspark_ready_now} dec={dec:?}"),
            )?;
            cnt_dspark_fired += 1;
            let start_pos = slots[0].seq_len;
            let batch = [88_889, 88_890, 88_891, 88_892];
            let accepted = 3usize;
            slots[0].forward_chunk(&batch, true);
            slot_tokens[0].extend_from_slice(&batch);
            let new_len = start_pos + accepted;
            slot_tokens[0].truncate(new_len);
            let _ = sync_spec(&mut cascade, &mut suffix_sync_state, 0, &slot_tokens[0]);
            slots[0].commit_spec_kv(start_pos, new_len, seed, tick)?;
            if dspark.committed_seq_len == start_pos || start_pos == 0 {
                dspark.inject_committed_kv(&slot_tokens[0][start_pos..new_len], start_pos);
                dspark_synced = true;
            } else {
                dspark.invalidate_kv();
                dspark_synced = false;
            }
        } else {
            let op = action - 20;
            let active_sids: Vec<usize> = (0..N_SLOTS).filter(|&s| slot_in_use[s]).collect();
            let has_free = active_sids.len() < N_SLOTS;

            if has_free && (active_sids.is_empty() || op < 26) {
                let mut prompt = Vec::new();
                let free_nonempty: Vec<usize> = (0..N_SLOTS)
                    .filter(|&s| !slot_in_use[s] && !slot_tokens[s].is_empty())
                    .collect();
                if !free_nonempty.is_empty() && rng.chance(2, 3) {
                    let src = free_nonempty[rng.next_usize(free_nonempty.len())];
                    let take = rng.range_usize(1, slot_tokens[src].len().min(64));
                    prompt.extend_from_slice(&slot_tokens[src][..take]);
                    for _ in 0..rng.range_usize(2, 16) {
                        prompt.push(rng.range_i32(1000, 60_000));
                    }
                } else {
                    let base = pat_base + (rng.next_usize(6) as i32) * 300;
                    prompt = make_repeating_prompt(base, rng.range_i32(1, 20));
                }
                if prompt.len() >= max_ctx - 24 {
                    prompt.truncate(max_ctx - 24);
                }

                let prefer_slot0 = active_sids.is_empty();
                let mut chosen: Option<(usize, usize)> = None;
                for sid in 0..N_SLOTS {
                    if slot_in_use[sid] {
                        continue;
                    }
                    let mut reuse = Dsv41ModelRunner::compute_safe_prefix_reuse(
                        &slot_tokens[sid],
                        &prompt,
                        swa,
                        ring_sz,
                    );
                    if sid == 0 && reuse > 0 && !dspark.can_rewind_kv(reuse, slot_tokens[0].len()) {
                        reuse = 0;
                    }
                    let better = match chosen {
                        None => true,
                        Some((0, br)) if prefer_slot0 => reuse > br.max(32),
                        Some((_, br)) => reuse > br,
                    };
                    if better {
                        chosen = Some((sid, reuse));
                    }
                }
                let (sid, reuse) = chosen.unwrap();
                if reuse == 0 {
                    slots[sid].reset();
                    slot_tokens[sid].clear();
                    if sid == 0 {
                        dspark.reset();
                        if !dspark_synced {
                            cnt_dspark_recovered += 1;
                        }
                        dspark_synced = true;
                    }
                } else if reuse < slot_tokens[sid].len() {
                    slots[sid].rewind_even(reuse).map_err(|e| {
                        SimFailure::new(SUITE, scenario, seed, tick, "w6 rewind_even", e)
                    })?;
                    if sid == 0 {
                        dspark.rewind_kv(reuse).map_err(|e| {
                            SimFailure::new(SUITE, scenario, seed, tick, "w6 dspark rewind", e)
                        })?;
                        dspark_synced = true;
                    }
                    slot_tokens[sid].truncate(reuse);
                }
                slot_in_use[sid] = true;
                let suffix = &prompt[reuse..];
                let pos0 = slots[sid].seq_len;
                slots[sid].forward_chunk(suffix, false);
                let is_sole_active = slot_in_use.iter().filter(|&&u| u).count() == 1;
                if sid == 0 {
                    if is_sole_active && (dspark.committed_seq_len == pos0 || pos0 == 0) {
                        dspark.inject_committed_kv(suffix, pos0);
                        dspark_synced = true;
                    } else {
                        dspark.invalidate_kv();
                        dspark_synced = false;
                        if !is_sole_active {
                            cnt_non_sole_slot0_inv += 1;
                        }
                    }
                }
                slot_tokens[sid].extend_from_slice(suffix);
                if is_sole_active {
                    cascade.suffix.begin_sequence();
                    cascade.suffix.extend_tokens(&slot_tokens[sid]);
                    cascade.entropy_gate.reset();
                    suffix_sync_state = Some((sid, slot_tokens[sid].len()));
                } else {
                    suffix_sync_state = None;
                    if prev_active == 1 {
                        cnt_m1_to_multi += 1;
                    }
                }
            } else if active_sids.len() == 1 && op < 68 {
                let sid = active_sids[0];
                let start_pos = slots[sid].seq_len;
                if start_pos + DSV41_MAX_SPEC_M < max_ctx && !slot_tokens[sid].is_empty() {
                    let full = sync_spec(&mut cascade, &mut suffix_sync_state, sid, &slot_tokens[sid]);
                    if full {
                        cnt_full_resync += 1;
                    }
                    let dspark_ready_now =
                        sid == 0 && dspark.committed_seq_len == start_pos && r4_ready;
                    let saved = cascade.dspark_enabled;
                    cascade.dspark_enabled = saved && dspark_ready_now;
                    let anchor_tok = *slot_tokens[sid].last().unwrap();
                    let dec = cascade.plan_step(&slot_tokens[sid], anchor_tok, 4, 0.0, 0);
                    cascade.dspark_enabled = saved;
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        cascade.dspark_enabled == saved
                            && (dspark_ready_now || !matches!(dec, CascadeDecision::RunDspark)),
                        "draft_tokens never leaks masked dspark_enabled or returns RunDspark when not ready",
                        || format!("sid={sid} ready={dspark_ready_now} dec={dec:?}"),
                    )?;
                    if !dspark_ready_now {
                        if sid == 0 {
                            cnt_masked_invalidated_slot0 += 1;
                        } else {
                            cnt_masked_non_slot0 += 1;
                        }
                    }

                    match dec {
                        CascadeDecision::UseSuffix(plan) if !plan.tokens.is_empty() => {
                            let k = plan.tokens.len().min(DSV41_MAX_SPEC_M - 1);
                            let mut batch = Vec::with_capacity(1 + k);
                            batch.push(rng.range_i32(1000, 60_000));
                            for dt in plan.tokens.iter().take(k) {
                                batch.push(dt.token_id);
                            }
                            let accepted = 1 + rng.range_usize(0, k);
                            slots[sid].forward_chunk(&batch, true);
                            slot_tokens[sid].extend_from_slice(&batch);
                            let new_len = start_pos + accepted;
                            slot_tokens[sid].truncate(new_len);
                            let _ = sync_spec(&mut cascade, &mut suffix_sync_state, sid, &slot_tokens[sid]);
                            slots[sid].commit_spec_kv(start_pos, new_len, seed, tick)?;
                            if sid == 0 && new_len > start_pos {
                                if dspark.committed_seq_len == start_pos || start_pos == 0 {
                                    dspark.inject_committed_kv(
                                        &slot_tokens[0][start_pos..new_len],
                                        start_pos,
                                    );
                                    dspark_synced = true;
                                } else {
                                    dspark.invalidate_kv();
                                    dspark_synced = false;
                                    cnt_finish_spec_invalidated_guard += 1;
                                }
                            }
                        }
                        CascadeDecision::RunDspark => {
                            cnt_dspark_fired += 1;
                            let k = rng.range_usize(1, DSPARK_BLOCK_SIZE.min(DSV41_MAX_SPEC_M - 1));
                            let mut batch = Vec::with_capacity(1 + k);
                            for _ in 0..(1 + k) {
                                batch.push(rng.range_i32(1000, 60_000));
                            }
                            let accepted = 1 + rng.range_usize(0, k);
                            slots[0].forward_chunk(&batch, true);
                            slot_tokens[0].extend_from_slice(&batch);
                            let new_len = start_pos + accepted;
                            slot_tokens[0].truncate(new_len);
                            let _ = sync_spec(&mut cascade, &mut suffix_sync_state, 0, &slot_tokens[0]);
                            slots[0].commit_spec_kv(start_pos, new_len, seed, tick)?;
                            if dspark.committed_seq_len == start_pos || start_pos == 0 {
                                dspark.inject_committed_kv(
                                    &slot_tokens[0][start_pos..new_len],
                                    start_pos,
                                );
                                dspark_synced = true;
                            } else {
                                dspark.invalidate_kv();
                                dspark_synced = false;
                            }
                            cascade.entropy_gate.observe_target_entropy(0.4 + rng.next_f32() * 2.2);
                        }
                        _ => {
                            let tok = rng.range_i32(1000, 60_000);
                            slots[sid].forward_chunk(&[tok], false);
                            slot_tokens[sid].push(tok);
                            if sid == 0 {
                                if dspark.committed_seq_len == start_pos || start_pos == 0 {
                                    dspark.inject_committed_kv(&[tok], start_pos);
                                    dspark_synced = true;
                                } else {
                                    dspark.invalidate_kv();
                                    dspark_synced = false;
                                }
                            }
                            let _ = sync_spec(&mut cascade, &mut suffix_sync_state, sid, &slot_tokens[sid]);
                            cascade.entropy_gate.observe_target_entropy(0.3 + rng.next_f32() * 2.0);
                        }
                    }
                }
            } else if active_sids.len() >= 2 && op < 84 {
                suffix_sync_state = None;
                let mut touched0 = false;
                for &sid in &active_sids {
                    if slots[sid].seq_len + 1 < max_ctx {
                        let tok = rng.range_i32(1000, 60_000);
                        slots[sid].forward_chunk(&[tok], false);
                        slot_tokens[sid].push(tok);
                        if sid == 0 {
                            touched0 = true;
                        }
                    }
                }
                if touched0 {
                    dspark.invalidate_kv();
                    dspark_synced = false;
                }
            } else if !active_sids.is_empty() {
                let sid = active_sids[rng.next_usize(active_sids.len())];
                slot_in_use[sid] = false;
                if suffix_sync_state.is_some_and(|(s, _)| s == sid) {
                    suffix_sync_state = None;
                }
                let rem: Vec<usize> = (0..N_SLOTS).filter(|&s| slot_in_use[s]).collect();
                if rem.is_empty() {
                    suffix_sync_state = None;
                } else if prev_active >= 2 && rem.len() == 1 {
                    if rem[0] == 0 {
                        cnt_multi_to_m1_slot0 += 1;
                    } else {
                        cnt_multi_to_m1_peer += 1;
                    }
                }
            }
        }

        let active_now = slot_in_use.iter().filter(|&&u| u).count();
        check_invariant(
            SUITE,
            scenario,
            seed,
            100 + tick,
            cascade.dspark_enabled
                && (active_now <= 1 || suffix_sync_state.is_none())
                && (active_now > 0 || suffix_sync_state.is_none()),
            "Wave-6 unified multi-slot hybrid maintains suffix_sync_state and dspark_enabled invariants every tick",
            || format!("active={active_now} sync={suffix_sync_state:?} enabled={}", cascade.dspark_enabled),
        )?;
        if dspark_synced {
            check_invariant(
                SUITE,
                scenario,
                seed,
                200 + tick,
                dspark.kv_history_valid_from != usize::MAX,
                "synced DSpark never holds usize::MAX invalidation sentinel",
                || format!("vf={} comm={}", dspark.kv_history_valid_from, dspark.committed_seq_len),
            )?;
            dspark.assert_live_swa_exact(&slot_tokens[0], seed, 200 + tick)?;
        } else {
            check_invariant(
                SUITE,
                scenario,
                seed,
                200 + tick,
                dspark.committed_seq_len == 0
                    && dspark.kv_history_valid_from == usize::MAX
                    && !dspark.can_rewind_kv(0, 0)
                    && !dspark.can_rewind_kv(slot_tokens[0].len(), slot_tokens[0].len()),
                "invalidated DSpark stays sentinel-locked until reset or pos0==0 inject",
                || format!("comm={} vf={}", dspark.committed_seq_len, dspark.kv_history_valid_from),
            )?;
        }
        for sid in 0..N_SLOTS {
            if slot_in_use[sid] {
                let oracle = rebuild_oracle(&slot_tokens[sid]);
                slots[sid].assert_matches_bit_exact(&oracle, seed, 300 + tick)?;
            }
        }
        trace_hash = trace_hash
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ ((active_now as u64) << 28)
            ^ ((u64::from(dspark_synced)) << 24)
            ^ ((dspark.committed_seq_len as u64) << 12)
            ^ (suffix_sync_state.map_or(0xFFu64, |(s, l)| ((s as u64) << 8) ^ (l as u64)));
        checks += 1;
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        900,
        cnt_m1_to_multi >= 1
            && cnt_multi_to_m1_slot0 >= 1
            && cnt_multi_to_m1_peer >= 1
            && cnt_finish_spec_invalidated_guard >= 1
            && cnt_finish_spec_pos0_recover >= 1
            && cnt_masked_non_slot0 >= 1
            && cnt_masked_invalidated_slot0 >= 1
            && cnt_full_resync >= 1
            && cnt_dspark_fired >= 1
            && cnt_non_sole_slot0_inv >= 1
            && cnt_dspark_recovered >= 1,
        "Wave-6 multi-slot hybrid DST exercised all M=1<->M>1, masking, resync, and finish_spec_verify paths",
        || {
            format!(
                "m1_m={cnt_m1_to_multi} m_s0={cnt_multi_to_m1_slot0} m_p={cnt_multi_to_m1_peer} fsv_inv={cnt_finish_spec_invalidated_guard} fsv_p0={cnt_finish_spec_pos0_recover} m_ns0={cnt_masked_non_slot0} m_is0={cnt_masked_invalidated_slot0} resync={cnt_full_resync} ds_fire={cnt_dspark_fired} non_sole={cnt_non_sole_slot0_inv} rec={cnt_dspark_recovered}"
            )
        },
    )?;
    checks += 1;

    Ok((checks, trace_hash))
}

pub(super) fn run_dsv41_wave_a3_prefix_cache_and_adapter_isolation_dst(
    seed: u64,
    ticks: u64,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "dsv41_wave_a3_prefix_cache_and_adapter_isolation";
    let mut rng = SimRng::new(seed ^ 0xA301_7041_CACE);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0x9E37_79B9_7F4A_7C15;

    const N_SLOTS: usize = 4;
    let max_ctx = 128usize;
    let swa = 12usize;
    let ring_sz = 24usize;
    let dim = 4usize;

    let rebuild_oracle = |toks: &[i32]| -> MockKvR2Model {
        let mut m = MockKvR2Model::new(max_ctx, ring_sz, swa, dim);
        if !toks.is_empty() {
            m.forward_chunk(toks, false);
        }
        m
    };

    let adapters: [u64; 3] = [0, 0x101A_0000_0001 ^ seed, 0x101A_0000_0002 ^ (seed << 1)];
    let mut slots: Vec<MockKvR2Model> = (0..N_SLOTS)
        .map(|_| MockKvR2Model::new(max_ctx, ring_sz, swa, dim))
        .collect();
    let mut slot_tokens: Vec<Vec<i32>> = vec![Vec::new(); N_SLOTS];
    let mut slot_adapter: [u64; N_SLOTS] = [0; N_SLOTS];
    let mut slot_in_use: [bool; N_SLOTS] = [false; N_SLOTS];

    let max_entry_bytes = estimate_dsv41_kv_snapshot_bytes(80, ring_sz) * 3;
    let mut prefix_index = Dsv41PrefixCacheIndex::with_thresholds(3, max_entry_bytes, 16, 16);
    let mut prefix_snaps: BTreeMap<u64, (MockKvR2Model, Vec<i32>, u64)> = BTreeMap::new();

    let shared_sys_a: Vec<i32> = (0..22).map(|i| 100 + ((seed as i32) & 31) + i).collect();
    let shared_sys_b: Vec<i32> = (0..26).map(|i| 500 + ((seed as i32) & 31) + i).collect();

    let mut cnt_cross_slot_restore = 0u64;
    let mut cnt_adapter_iso_block = 0u64;
    let mut cnt_evict = 0u64;
    let mut cnt_skip_covered = 0u64;
    let mut cnt_rewind_restore = 0u64;

    let n_ticks = ticks.clamp(48, 96);
    for tick in 0..n_ticks {
        let active_sids: Vec<usize> = (0..N_SLOTS).filter(|&s| slot_in_use[s]).collect();
        let has_free = active_sids.len() < N_SLOTS;

        if tick == 0 {
            let mut p0 = shared_sys_a.clone();
            p0.extend_from_slice(&[9001, 9002, 9003, 9004]);
            slots[0].reset();
            slots[0].forward_chunk(&p0, false);
            slot_tokens[0] = p0.clone();
            slot_adapter[0] = adapters[0];
            slot_in_use[0] = true;
            let bytes = estimate_dsv41_kv_snapshot_bytes(p0.len(), ring_sz);
            let dec = prefix_index.apply_commit(adapters[0], p0.clone(), bytes);
            if let Dsv41PrefixCommitDecision::Insert { id, evict_ids } = dec {
                for eid in evict_ids {
                    prefix_snaps.remove(&eid);
                }
                prefix_snaps.insert(id, (slots[0].clone(), p0.clone(), adapters[0]));
            } else {
                return Err(SimFailure::new(
                    SUITE,
                    scenario,
                    seed,
                    tick,
                    "initial commit must Insert",
                    format!("got {dec:?}"),
                ));
            }
            let dup_dec = prefix_index.plan_commit(adapters[0], &p0, bytes);
            let mut ext_small = p0.clone();
            ext_small.extend_from_slice(&[9005, 9006]);
            let small_dec = prefix_index.plan_commit(adapters[0], &ext_small, bytes);
            let other_adapter_dec = prefix_index.plan_commit(adapters[1], &p0, bytes);
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                dup_dec == Dsv41PrefixCommitDecision::SkipCovered
                    && small_dec == Dsv41PrefixCommitDecision::SkipCovered
                    && matches!(other_adapter_dec, Dsv41PrefixCommitDecision::Insert { .. }),
                "commit_prefix deduplicates exact/sub-stride prefixes per adapter while allowing identical tokens under a different adapter_key",
                || format!("dup={dup_dec:?} small={small_dec:?} other={other_adapter_dec:?}"),
            )?;
            cnt_skip_covered += 1;

            let mut p_iso = shared_sys_a.clone();
            p_iso.extend_from_slice(&[9001, 9002, 9003, 9004, 9099]);
            let hit_other = prefix_index.peek_best_match(adapters[1], &p_iso, swa, ring_sz);
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                hit_other.is_none(),
                "host prefix cache enforces strict adapter_key isolation on identical prompts",
                || format!("hit_other={hit_other:?}"),
            )?;
            cnt_adapter_iso_block += 1;

            let hit_same = prefix_index.find_best_match(adapters[0], &p_iso, swa, ring_sz);
            let Some((hid, reuse)) = hit_same else {
                return Err(SimFailure::new(
                    SUITE,
                    scenario,
                    seed,
                    tick,
                    "expected same-adapter cross-slot prefix hit",
                    "None".to_string(),
                ));
            };
            let (snap_model, snap_toks, snap_ak) = prefix_snaps.get(&hid).unwrap();
            let runner_reuse = Dsv41ModelRunner::compute_safe_prefix_reuse(
                snap_toks,
                &p_iso,
                swa,
                ring_sz,
            );
            let kv_reuse = compute_dsv41_safe_prefix_reuse(snap_toks, &p_iso, swa, ring_sz);
            slots[1] = snap_model.clone();
            slot_tokens[1] = snap_toks[..reuse].to_vec();
            slot_adapter[1] = adapters[0];
            slot_in_use[1] = true;
            slots[1].forward_chunk(&p_iso[reuse..], false);
            slot_tokens[1].extend_from_slice(&p_iso[reuse..]);
            let oracle_1 = rebuild_oracle(&p_iso);
            slots[1].assert_matches_bit_exact(&oracle_1, seed, tick)?;
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                *snap_ak == adapters[0] && reuse == p0.len() && reuse == runner_reuse && reuse == kv_reuse,
                "cross-slot restore from host prefix cache matches cold oracle bit-exact",
                || format!("reuse={reuse} runner={runner_reuse} kv={kv_reuse}"),
            )?;
            cnt_cross_slot_restore += 1;

            let mut p_div = shared_sys_a[..20].to_vec();
            p_div.extend_from_slice(&[7777, 7778, 7779]);
            let Some((hid2, reuse2)) = prefix_index.find_best_match(adapters[0], &p_div, swa, ring_sz) else {
                return Err(SimFailure::new(
                    SUITE,
                    scenario,
                    seed,
                    tick,
                    "expected partial even-rewind prefix hit",
                    "None".to_string(),
                ));
            };
            let (snap_m2, snap_t2, _) = prefix_snaps.get(&hid2).unwrap();
            slots[2] = snap_m2.clone();
            if reuse2 < snap_t2.len() {
                slots[2].rewind_even(reuse2).map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, tick, "restore rewind_even", e)
                })?;
                cnt_rewind_restore += 1;
            }
            slot_tokens[2] = snap_t2[..reuse2].to_vec();
            slot_adapter[2] = adapters[0];
            slot_in_use[2] = true;
            slots[2].forward_chunk(&p_div[reuse2..], false);
            slot_tokens[2].extend_from_slice(&p_div[reuse2..]);
            let oracle_2 = rebuild_oracle(&p_div);
            slots[2].assert_matches_bit_exact(&oracle_2, seed, tick)?;
            slot_in_use[0] = false;
            slot_in_use[1] = false;
            slot_in_use[2] = false;
            checks += 4;
            continue;
        }

        let op = rng.next_usize(100);
        if has_free && (active_sids.is_empty() || op < 40) {
            let ak = adapters[rng.next_usize(adapters.len())];
            let mut prompt = match rng.next_usize(3) {
                0 => shared_sys_a.clone(),
                1 => shared_sys_b.clone(),
                _ => {
                    let b = rng.range_i32(2000, 9000);
                    (0..rng.range_usize(18, 30)).map(|i| b + (i as i32)).collect()
                }
            };
            let extra = rng.range_usize(2, 14);
            for _ in 0..extra {
                prompt.push(rng.range_i32(10_000, 30_000));
            }
            if prompt.len() >= max_ctx - 8 {
                prompt.truncate(max_ctx - 8);
            }

            let mut best_slot: Option<(usize, usize)> = None;
            for sid in 0..N_SLOTS {
                if slot_in_use[sid] {
                    continue;
                }
                let reuse = if slot_adapter[sid] == ak {
                    compute_dsv41_safe_prefix_reuse(&slot_tokens[sid], &prompt, swa, ring_sz)
                } else {
                    0
                };
                if best_slot.is_none_or(|(_, br)| reuse > br) {
                    best_slot = Some((sid, reuse));
                }
            }
            let (sid, slot_reuse) = best_slot.unwrap();
            let cache_hit = prefix_index.peek_best_match(ak, &prompt, swa, ring_sz);
            if let Some((cid, creuse)) = cache_hit {
                if creuse > slot_reuse {
                    prefix_index.touch(cid);
                    let (snap_m, snap_t, snap_ak) = prefix_snaps.get(&cid).unwrap();
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        100 + tick,
                        *snap_ak == ak && prefix_index.tokens_for_id(cid) == Some(snap_t.as_slice()),
                        "restored prefix entry adapter_key and tokens match index metadata",
                        || format!("cid={cid} snap_ak={snap_ak:#x} ak={ak:#x}"),
                    )?;
                    slots[sid] = snap_m.clone();
                    if creuse < snap_t.len() {
                        slots[sid].rewind_even(creuse).map_err(|e| {
                            SimFailure::new(SUITE, scenario, seed, 100 + tick, "cache rewind_even", e)
                        })?;
                        cnt_rewind_restore += 1;
                    }
                    slot_tokens[sid] = snap_t[..creuse].to_vec();
                    slot_adapter[sid] = ak;
                    slots[sid].forward_chunk(&prompt[creuse..], false);
                    slot_tokens[sid].extend_from_slice(&prompt[creuse..]);
                    cnt_cross_slot_restore += 1;
                } else {
                    if slot_reuse == 0 {
                        slots[sid].reset();
                        slot_tokens[sid].clear();
                        slot_adapter[sid] = ak;
                    } else if slot_reuse < slot_tokens[sid].len() {
                        slots[sid].rewind_even(slot_reuse).map_err(|e| {
                            SimFailure::new(SUITE, scenario, seed, 100 + tick, "slot rewind_even", e)
                        })?;
                        slot_tokens[sid].truncate(slot_reuse);
                    }
                    slots[sid].forward_chunk(&prompt[slot_reuse..], false);
                    slot_tokens[sid].extend_from_slice(&prompt[slot_reuse..]);
                }
            } else {
                let any_other_adapter_match = adapters.iter().any(|&other| {
                    other != ak
                        && prefix_index
                            .peek_best_match(other, &prompt, swa, ring_sz)
                            .is_some()
                });
                if any_other_adapter_match {
                    cnt_adapter_iso_block += 1;
                }
                if slot_reuse == 0 {
                    slots[sid].reset();
                    slot_tokens[sid].clear();
                    slot_adapter[sid] = ak;
                } else if slot_reuse < slot_tokens[sid].len() {
                    slots[sid].rewind_even(slot_reuse).map_err(|e| {
                        SimFailure::new(SUITE, scenario, seed, 100 + tick, "slot rewind_even 2", e)
                    })?;
                    slot_tokens[sid].truncate(slot_reuse);
                }
                slots[sid].forward_chunk(&prompt[slot_reuse..], false);
                slot_tokens[sid].extend_from_slice(&prompt[slot_reuse..]);
            }
            slot_in_use[sid] = true;
            let oracle = rebuild_oracle(&slot_tokens[sid]);
            slots[sid].assert_matches_bit_exact(&oracle, seed, 100 + tick)?;
        } else if !active_sids.is_empty() && op < 75 {
            let sid = active_sids[rng.next_usize(active_sids.len())];
            if slots[sid].seq_len + 4 < max_ctx {
                let add = rng.range_usize(1, 4);
                let mut toks = Vec::with_capacity(add);
                for _ in 0..add {
                    toks.push(rng.range_i32(10_000, 30_000));
                }
                slots[sid].forward_chunk(&toks, false);
                slot_tokens[sid].extend_from_slice(&toks);
                let oracle = rebuild_oracle(&slot_tokens[sid]);
                slots[sid].assert_matches_bit_exact(&oracle, seed, 200 + tick)?;
            }
            let bytes = estimate_dsv41_kv_snapshot_bytes(slot_tokens[sid].len(), ring_sz);
            let dec = prefix_index.apply_commit(
                slot_adapter[sid],
                slot_tokens[sid].clone(),
                bytes,
            );
            match dec {
                Dsv41PrefixCommitDecision::Insert { id, evict_ids } => {
                    if !evict_ids.is_empty() {
                        cnt_evict += 1;
                        for eid in evict_ids {
                            prefix_snaps.remove(&eid);
                        }
                    }
                    prefix_snaps.insert(
                        id,
                        (slots[sid].clone(), slot_tokens[sid].clone(), slot_adapter[sid]),
                    );
                }
                Dsv41PrefixCommitDecision::SkipCovered => {
                    cnt_skip_covered += 1;
                }
                Dsv41PrefixCommitDecision::SkipTooShort
                | Dsv41PrefixCommitDecision::SkipTooLarge => {}
            }
        } else if !active_sids.is_empty() {
            let sid = active_sids[rng.next_usize(active_sids.len())];
            slot_in_use[sid] = false;
        }

        let sum_bytes: usize = prefix_index.entries().iter().map(|e| e.byte_len).sum();
        check_invariant(
            SUITE,
            scenario,
            seed,
            300 + tick,
            prefix_index.len() == prefix_snaps.len()
                && prefix_index.len() <= prefix_index.max_entries()
                && prefix_index.total_bytes() == sum_bytes
                && prefix_index.total_bytes() <= prefix_index.max_bytes(),
            "host prefix snapshot table stays synchronized and within entry/byte caps every tick",
            || {
                format!(
                    "idx_len={} snap_len={} bytes={}/{}",
                    prefix_index.len(),
                    prefix_snaps.len(),
                    prefix_index.total_bytes(),
                    prefix_index.max_bytes()
                )
            },
        )?;
        trace_hash = trace_hash
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ ((prefix_index.len() as u64) << 16)
            ^ (prefix_index.total_bytes() as u64)
            ^ (cnt_cross_slot_restore << 8)
            ^ cnt_evict;
        checks += 1;
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        900,
        cnt_cross_slot_restore >= 1
            && cnt_adapter_iso_block >= 1
            && cnt_skip_covered >= 1
            && cnt_rewind_restore >= 1
            && cnt_evict >= 1,
        "Wave A3 multi-slot prefix cache DST exercised cross-slot restore, even rewind, eviction, dedup, and adapter isolation",
        || {
            format!(
                "restore={cnt_cross_slot_restore} iso={cnt_adapter_iso_block} skip={cnt_skip_covered} rewind={cnt_rewind_restore} evict={cnt_evict}"
            )
        },
    )?;
    checks += 1;

    Ok((checks, trace_hash))
}
