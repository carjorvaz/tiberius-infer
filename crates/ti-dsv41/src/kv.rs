use crate::config::DSV41_YOCO_SPLIT_LAYER;
use ti_cuda::{CudaBuffer, CudaContext, CudaStream};
pub use ti_moe::kv_r2::{
    plan_spec_r2_commit, KvR2Policy, R2CompressPair, SpecR2CommitAction, StashedSpecR2,
};

pub const DSV41_RAW_LAYERS: usize = 40;
pub const DSV41_HEAD_DIM: usize = 512;
pub const DSV41_IDX_DIM: usize = 128;
pub const DSV41_COMP_STRIDE: usize = DSV41_HEAD_DIM + DSV41_IDX_DIM;
pub const DSV41_COMP_SRC_LAYERS: [usize; 4] = [2, 8, 14, 20];
pub const DSV41_R2_SLOTS: usize = 3;
pub const DSV41_MAX_SPEC_M: usize = ti_moe::kv_r2::DEFAULT_MAX_SPEC_M;
pub const DSV41_SPEC_R2_STASH_BYTES: usize =
    DSV41_R2_SLOTS * 2 * DSV41_MAX_SPEC_M * DSV41_HEAD_DIM * 4;

pub struct Dsv41KvCache {
    pub policy: KvR2Policy,
    pub raw_ring_size: usize,
    pub max_comp_rows_r2: usize,
    pub max_comp_rows_r1: usize,
    pub raw_rings: Vec<CudaBuffer>,
    pub comp_caches: [CudaBuffer; 4],
    pub state_kv_r2: [CudaBuffer; 3],
    pub state_score_r2: [CudaBuffer; 3],
    pub spec_r2_kv: Vec<CudaBuffer>,
    pub spec_r2_score: Vec<CudaBuffer>,
    pub spec_r2_stash: Option<StashedSpecR2>,
    pub seq_len: usize,
    pub consumer_raw_valid_start: usize,
}

impl Dsv41KvCache {
    pub fn new(ctx: &CudaContext, max_ctx: usize, raw_ring_size: usize) -> Result<Self, String> {
        let mut raw_rings = Vec::with_capacity(DSV41_RAW_LAYERS);
        let ring_bytes = raw_ring_size * DSV41_HEAD_DIM * 2;
        for _ in 0..DSV41_RAW_LAYERS {
            raw_rings.push(ctx.alloc_bytes(ring_bytes)?);
        }

        let policy = KvR2Policy::new(max_ctx, raw_ring_size, DSV41_MAX_SPEC_M);
        let max_comp_rows_r2 = policy.max_comp_rows_r2();
        let max_comp_rows_r1 = policy.max_comp_rows_r1();
        let comp_caches = [
            ctx.alloc_bytes(max_comp_rows_r2 * DSV41_COMP_STRIDE * 2)?,
            ctx.alloc_bytes(max_comp_rows_r2 * DSV41_COMP_STRIDE * 2)?,
            ctx.alloc_bytes(max_comp_rows_r2 * DSV41_COMP_STRIDE * 2)?,
            ctx.alloc_bytes(max_comp_rows_r1 * DSV41_COMP_STRIDE * 2)?,
        ];

        let st_bytes = 2 * DSV41_HEAD_DIM * 4;
        let state_kv_r2 = [
            ctx.alloc_bytes(st_bytes)?,
            ctx.alloc_bytes(st_bytes)?,
            ctx.alloc_bytes(st_bytes)?,
        ];
        let state_score_r2 = [
            ctx.alloc_bytes(st_bytes)?,
            ctx.alloc_bytes(st_bytes)?,
            ctx.alloc_bytes(st_bytes)?,
        ];

        let spec_slot_bytes = DSV41_MAX_SPEC_M * DSV41_HEAD_DIM * 4;
        let mut spec_r2_kv = Vec::with_capacity(DSV41_R2_SLOTS);
        let mut spec_r2_score = Vec::with_capacity(DSV41_R2_SLOTS);
        for _ in 0..DSV41_R2_SLOTS {
            spec_r2_kv.push(ctx.alloc_bytes(spec_slot_bytes)?);
            spec_r2_score.push(ctx.alloc_bytes(spec_slot_bytes)?);
        }

        Ok(Self {
            policy,
            raw_ring_size,
            max_comp_rows_r2,
            max_comp_rows_r1,
            raw_rings,
            comp_caches,
            state_kv_r2,
            state_score_r2,
            spec_r2_kv,
            spec_r2_score,
            spec_r2_stash: None,
            seq_len: 0,
            consumer_raw_valid_start: 0,
        })
    }

    #[inline]
    pub fn spec_r2_stashed_nt(&self) -> usize {
        self.policy.stashed_nt()
    }

    pub fn reset(&mut self, stream: &CudaStream) -> Result<(), String> {
        self.policy.reset();
        self.seq_len = 0;
        self.consumer_raw_valid_start = 0;
        self.spec_r2_stash = None;
        for b in &self.state_kv_r2 {
            b.memset_zero_async(0, b.bytes(), stream)?;
        }
        for b in &self.state_score_r2 {
            b.memset_zero_async(0, b.bytes(), stream)?;
        }
        for b in &self.spec_r2_kv {
            b.memset_zero_async(0, b.bytes(), stream)?;
        }
        for b in &self.spec_r2_score {
            b.memset_zero_async(0, b.bytes(), stream)?;
        }
        Ok(())
    }

    pub fn rewind_even(&mut self, new_seq_len: usize, stream: &CudaStream) -> Result<(), String> {
        self.policy.set_seq_len_unchecked(self.seq_len);
        self.policy.rewind_even(new_seq_len)?;
        self.seq_len = self.policy.seq_len();
        self.consumer_raw_valid_start = self.consumer_raw_valid_start.min(self.seq_len);
        self.spec_r2_stash = self.policy.stash();
        for b in &self.state_kv_r2 {
            b.memset_zero_async(0, b.bytes(), stream)?;
        }
        for b in &self.state_score_r2 {
            b.memset_zero_async(0, b.bytes(), stream)?;
        }
        Ok(())
    }

    pub fn stash_r2_candidates(
        &mut self,
        kv_slot: usize,
        comp_kv_ptr: u64,
        comp_score_ptr: u64,
        nt: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if kv_slot >= DSV41_R2_SLOTS {
            return Err(format!(
                "stash_r2_candidates: kv_slot ({kv_slot}) out of range 0..{DSV41_R2_SLOTS}"
            ));
        }
        let stash = self.policy.record_spec_stash(nt)?;
        let nbytes = stash.nt() * DSV41_HEAD_DIM * 4;
        self.spec_r2_kv[kv_slot].copy_from_dev_async(0, comp_kv_ptr, nbytes, stream)?;
        self.spec_r2_score[kv_slot].copy_from_dev_async(0, comp_score_ptr, nbytes, stream)?;
        self.spec_r2_stash = self.policy.stash();
        Ok(())
    }

    pub fn commit_spec_kv(
        &mut self,
        start_pos: usize,
        new_seq_len: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.policy.set_seq_len_unchecked(self.seq_len);
        let action = self.policy.commit_spec(start_pos, new_seq_len)?;
        if let SpecR2CommitAction::RestoreFromStash { row } = action {
            let row_bytes = DSV41_HEAD_DIM * 4;
            let src_off = (row * row_bytes) as u64;
            for slot in 0..DSV41_R2_SLOTS {
                self.state_kv_r2[slot].copy_from_dev_async(
                    0,
                    self.spec_r2_kv[slot].as_device_ptr() + src_off,
                    row_bytes,
                    stream,
                )?;
                self.state_score_r2[slot].copy_from_dev_async(
                    0,
                    self.spec_r2_score[slot].as_device_ptr() + src_off,
                    row_bytes,
                    stream,
                )?;
            }
        }
        self.seq_len = self.policy.seq_len();
        self.spec_r2_stash = self.policy.stash();
        Ok(())
    }

    #[inline]
    pub fn is_spec_verify_safe(
        &self,
        start_pos: usize,
        nt: usize,
        sliding_window: usize,
    ) -> bool {
        self.policy.is_spec_verify_safe(start_pos, nt, sliding_window)
    }

    #[inline]
    pub fn comp_slot_for_src_layer(src_layer: usize) -> Option<usize> {
        match src_layer {
            2 => Some(0),
            8 => Some(1),
            14 => Some(2),
            20 => Some(3),
            _ => None,
        }
    }

    pub fn total_vram_bytes(&self) -> usize {
        let raw: usize = self.raw_rings.iter().map(|b| b.bytes()).sum();
        let comp: usize = self.comp_caches.iter().map(|b| b.bytes()).sum();
        let st: usize = self
            .state_kv_r2
            .iter()
            .chain(self.state_score_r2.iter())
            .chain(self.spec_r2_kv.iter())
            .chain(self.spec_r2_score.iter())
            .map(|b| b.bytes())
            .sum();
        raw + comp + st
    }

    pub fn snapshot_to_host(&self, stream: &CudaStream) -> Result<Dsv41KvSnapshot, String> {
        self.snapshot_to_host_ex(false, stream)
    }

    pub fn snapshot_to_host_ex(
        &self,
        producer_only: bool,
        stream: &CudaStream,
    ) -> Result<Dsv41KvSnapshot, String> {
        let valid_raw_rows = self.seq_len.min(self.raw_ring_size);
        let raw_bytes = valid_raw_rows.saturating_mul(DSV41_HEAD_DIM * 2);
        let comp_r2_bytes = (self.seq_len / 2).saturating_mul(DSV41_COMP_STRIDE * 2);
        let comp_r1_bytes = self.seq_len.saturating_mul(DSV41_COMP_STRIDE * 2);
        let st_bytes = 2 * DSV41_HEAD_DIM * 4;

        let raw_count = if producer_only {
            DSV41_YOCO_SPLIT_LAYER.min(self.raw_rings.len())
        } else {
            self.raw_rings.len()
        };
        let mut raw_rings = Vec::with_capacity(raw_count);
        for ring in &self.raw_rings[..raw_count] {
            let mut dst = vec![0u8; raw_bytes];
            if raw_bytes > 0 {
                ring.download_at_async(0, &mut dst, stream)?;
            }
            raw_rings.push(dst);
        }

        let mut c0 = vec![0u8; comp_r2_bytes];
        let mut c1 = vec![0u8; comp_r2_bytes];
        let mut c2 = vec![0u8; comp_r2_bytes];
        let mut c3 = vec![0u8; comp_r1_bytes];
        if comp_r2_bytes > 0 {
            self.comp_caches[0].download_at_async(0, &mut c0, stream)?;
            self.comp_caches[1].download_at_async(0, &mut c1, stream)?;
            self.comp_caches[2].download_at_async(0, &mut c2, stream)?;
        }
        if comp_r1_bytes > 0 {
            self.comp_caches[3].download_at_async(0, &mut c3, stream)?;
        }

        let mut sk0 = vec![0u8; st_bytes];
        let mut sk1 = vec![0u8; st_bytes];
        let mut sk2 = vec![0u8; st_bytes];
        self.state_kv_r2[0].download_at_async(0, &mut sk0, stream)?;
        self.state_kv_r2[1].download_at_async(0, &mut sk1, stream)?;
        self.state_kv_r2[2].download_at_async(0, &mut sk2, stream)?;

        let mut ss0 = vec![0u8; st_bytes];
        let mut ss1 = vec![0u8; st_bytes];
        let mut ss2 = vec![0u8; st_bytes];
        self.state_score_r2[0].download_at_async(0, &mut ss0, stream)?;
        self.state_score_r2[1].download_at_async(0, &mut ss1, stream)?;
        self.state_score_r2[2].download_at_async(0, &mut ss2, stream)?;

        stream.synchronize()?;
        Ok(Dsv41KvSnapshot {
            seq_len: self.seq_len,
            raw_ring_size: self.raw_ring_size,
            raw_rings,
            comp_caches: [c0, c1, c2, c3],
            state_kv_r2: [sk0, sk1, sk2],
            state_score_r2: [ss0, ss1, ss2],
            consumer_raw_valid_start: if producer_only {
                self.seq_len
            } else {
                self.consumer_raw_valid_start
            },
            yoco_producer_only: producer_only,
        })
    }

    pub fn restore_from_host(
        &mut self,
        snap: &Dsv41KvSnapshot,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if snap.raw_ring_size != self.raw_ring_size {
            return Err(format!(
                "Dsv41KvCache restore raw_ring_size mismatch: {} != {}",
                snap.raw_ring_size, self.raw_ring_size
            ));
        }
        let expected_producer_rings = DSV41_YOCO_SPLIT_LAYER.min(self.raw_rings.len());
        let valid_raw_len = snap.raw_rings.len() == self.raw_rings.len()
            || (snap.yoco_producer_only && snap.raw_rings.len() == expected_producer_rings);
        if !valid_raw_len {
            return Err(format!(
                "Dsv41KvCache restore raw_rings layer mismatch: {} (expected {} or producer-only {})",
                snap.raw_rings.len(),
                self.raw_rings.len(),
                expected_producer_rings
            ));
        }
        if snap.seq_len > self.max_comp_rows_r1 || (snap.seq_len / 2) > self.max_comp_rows_r2 {
            return Err(format!(
                "Dsv41KvCache restore seq_len {} exceeds capacity (r1={}, r2={})",
                snap.seq_len, self.max_comp_rows_r1, self.max_comp_rows_r2
            ));
        }
        for (dst, src) in self.raw_rings.iter().zip(snap.raw_rings.iter()) {
            if src.len() > dst.bytes() {
                return Err("Dsv41KvCache restore raw_ring snapshot exceeds capacity".to_string());
            }
        }
        for (dst, src) in self.comp_caches.iter().zip(snap.comp_caches.iter()) {
            if src.len() > dst.bytes() {
                return Err("Dsv41KvCache restore comp_cache snapshot exceeds capacity".to_string());
            }
        }
        for (dst, src) in self.state_kv_r2.iter().zip(snap.state_kv_r2.iter()) {
            if src.len() != dst.bytes() {
                return Err("Dsv41KvCache restore state_kv_r2 snapshot size mismatch".to_string());
            }
        }
        for (dst, src) in self.state_score_r2.iter().zip(snap.state_score_r2.iter()) {
            if src.len() != dst.bytes() {
                return Err("Dsv41KvCache restore state_score_r2 snapshot size mismatch".to_string());
            }
        }

        self.reset(stream)?;
        for (dst, src) in self.raw_rings.iter().zip(snap.raw_rings.iter()) {
            if !src.is_empty() {
                dst.upload_at_async(0, src, stream)?;
            }
        }
        if snap.raw_rings.len() < self.raw_rings.len() {
            for dst in &self.raw_rings[snap.raw_rings.len()..] {
                dst.memset_zero_async(0, dst.bytes(), stream)?;
            }
        }
        for (dst, src) in self.comp_caches.iter().zip(snap.comp_caches.iter()) {
            if !src.is_empty() {
                dst.upload_at_async(0, src, stream)?;
            }
        }
        for (dst, src) in self.state_kv_r2.iter().zip(snap.state_kv_r2.iter()) {
            dst.upload_at_async(0, src, stream)?;
        }
        for (dst, src) in self.state_score_r2.iter().zip(snap.state_score_r2.iter()) {
            dst.upload_at_async(0, src, stream)?;
        }
        stream.synchronize()?;
        self.seq_len = snap.seq_len;
        self.consumer_raw_valid_start = if snap.yoco_producer_only {
            snap.seq_len
        } else {
            snap.consumer_raw_valid_start.min(snap.seq_len)
        };
        self.policy.set_seq_len_unchecked(snap.seq_len);
        self.spec_r2_stash = None;
        Ok(())
    }
}

pub const DSV41_PREFIX_CACHE_MAX_ENTRIES: usize = 8;
pub const DSV41_PREFIX_CACHE_MAX_BYTES: usize = 256 * 1024 * 1024;
pub const DSV41_PREFIX_CACHE_MIN_TOKENS: usize = 16;
pub const DSV41_PREFIX_CACHE_MIN_STRIDE: usize = 64;

#[derive(Clone, Debug)]
pub struct Dsv41KvSnapshot {
    pub seq_len: usize,
    pub raw_ring_size: usize,
    pub raw_rings: Vec<Vec<u8>>,
    pub comp_caches: [Vec<u8>; 4],
    pub state_kv_r2: [Vec<u8>; 3],
    pub state_score_r2: [Vec<u8>; 3],
    pub consumer_raw_valid_start: usize,
    pub yoco_producer_only: bool,
}

impl Dsv41KvSnapshot {
    pub fn byte_len(&self) -> usize {
        let raw: usize = self.raw_rings.iter().map(Vec::len).sum();
        let comp: usize = self.comp_caches.iter().map(Vec::len).sum();
        let st: usize = self
            .state_kv_r2
            .iter()
            .chain(self.state_score_r2.iter())
            .map(Vec::len)
            .sum();
        raw.saturating_add(comp).saturating_add(st)
    }
}

#[inline]
pub const fn estimate_dsv41_kv_snapshot_bytes(seq_len: usize, raw_ring_size: usize) -> usize {
    estimate_dsv41_kv_snapshot_bytes_ex(seq_len, raw_ring_size, false)
}

#[inline]
pub const fn estimate_dsv41_kv_snapshot_bytes_ex(
    seq_len: usize,
    raw_ring_size: usize,
    producer_only: bool,
) -> usize {
    let valid_raw = if seq_len < raw_ring_size {
        seq_len
    } else {
        raw_ring_size
    };
    let raw_layers = if producer_only {
        DSV41_YOCO_SPLIT_LAYER
    } else {
        DSV41_RAW_LAYERS
    };
    let raw = raw_layers
        .saturating_mul(valid_raw)
        .saturating_mul(DSV41_HEAD_DIM * 2);
    let comp_r2 = (seq_len / 2)
        .saturating_mul(3)
        .saturating_mul(DSV41_COMP_STRIDE * 2);
    let comp_r1 = seq_len.saturating_mul(DSV41_COMP_STRIDE * 2);
    let st = DSV41_R2_SLOTS * 2 * 2 * DSV41_HEAD_DIM * 4;
    raw.saturating_add(comp_r2)
        .saturating_add(comp_r1)
        .saturating_add(st)
}

pub fn compute_dsv41_safe_prefix_reuse_with_valid_start(
    kv_tokens: &[i32],
    prompt_tokens: &[i32],
    sliding_window: usize,
    raw_ring_size: usize,
    consumer_raw_valid_start: usize,
) -> usize {
    let reuse = compute_dsv41_safe_prefix_reuse(kv_tokens, prompt_tokens, sliding_window, raw_ring_size);
    if reuse == 0 || consumer_raw_valid_start == 0 {
        return reuse;
    }
    if reuse < consumer_raw_valid_start {
        0
    } else {
        reuse
    }
}

pub fn compute_dsv41_safe_prefix_reuse(
    kv_tokens: &[i32],
    prompt_tokens: &[i32],
    sliding_window: usize,
    raw_ring_size: usize,
) -> usize {
    if kv_tokens.is_empty() || prompt_tokens.len() <= 1 {
        return 0;
    }
    let max_k = kv_tokens.len().min(prompt_tokens.len() - 1);
    let mut lcp = 0usize;
    while lcp < max_k && kv_tokens[lcp] == prompt_tokens[lcp] {
        lcp += 1;
    }
    if lcp == 0 {
        return 0;
    }
    if lcp == kv_tokens.len() {
        return lcp;
    }
    let even_lcp = lcp & !1;
    if even_lcp < 2 {
        return 0;
    }
    let q_min = even_lcp.saturating_sub(sliding_window + 2);
    if kv_tokens.len() <= q_min + raw_ring_size {
        even_lcp
    } else {
        0
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dsv41PrefixEntryMeta {
    pub id: u64,
    pub adapter_key: u64,
    pub tokens: Vec<i32>,
    pub byte_len: usize,
    pub last_used_tick: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Dsv41PrefixCommitDecision {
    SkipTooShort,
    SkipTooLarge,
    SkipCovered,
    Insert { id: u64, evict_ids: Vec<u64> },
}

#[derive(Clone, Debug)]
pub struct Dsv41PrefixCacheIndex {
    entries: Vec<Dsv41PrefixEntryMeta>,
    max_entries: usize,
    max_bytes: usize,
    min_tokens: usize,
    min_stride: usize,
    total_bytes: usize,
    next_id: u64,
    tick: u64,
}

impl Dsv41PrefixCacheIndex {
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self::with_thresholds(
            max_entries,
            max_bytes,
            DSV41_PREFIX_CACHE_MIN_TOKENS,
            DSV41_PREFIX_CACHE_MIN_STRIDE,
        )
    }

    pub fn with_thresholds(
        max_entries: usize,
        max_bytes: usize,
        min_tokens: usize,
        min_stride: usize,
    ) -> Self {
        Self {
            entries: Vec::with_capacity(max_entries),
            max_entries,
            max_bytes,
            min_tokens: min_tokens.max(1),
            min_stride,
            total_bytes: 0,
            next_id: 1,
            tick: 0,
        }
    }

    pub fn default_bounded() -> Self {
        Self::new(DSV41_PREFIX_CACHE_MAX_ENTRIES, DSV41_PREFIX_CACHE_MAX_BYTES)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    #[inline]
    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    #[inline]
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    #[inline]
    pub fn entries(&self) -> &[Dsv41PrefixEntryMeta] {
        &self.entries
    }

    pub fn tokens_for_id(&self, id: u64) -> Option<&[i32]> {
        self.entries
            .iter()
            .find(|e| e.id == id)
            .map(|e| e.tokens.as_slice())
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
    }

    pub fn plan_commit(
        &self,
        adapter_key: u64,
        tokens: &[i32],
        byte_len: usize,
    ) -> Dsv41PrefixCommitDecision {
        if self.max_entries == 0 || tokens.len() < self.min_tokens {
            return Dsv41PrefixCommitDecision::SkipTooShort;
        }
        if byte_len == 0 || byte_len > self.max_bytes {
            return Dsv41PrefixCommitDecision::SkipTooLarge;
        }
        let covered = self.entries.iter().any(|e| {
            e.adapter_key == adapter_key
                && (e.tokens.as_slice() == tokens
                    || (self.min_stride > 0
                        && tokens.starts_with(&e.tokens)
                        && tokens.len().saturating_sub(e.tokens.len()) < self.min_stride))
        });
        if covered {
            return Dsv41PrefixCommitDecision::SkipCovered;
        }
        let mut order: Vec<(u64, u64, usize)> = self
            .entries
            .iter()
            .map(|e| (e.last_used_tick, e.id, e.byte_len))
            .collect();
        order.sort_unstable_by_key(|&(t, id, _)| (t, id));
        let mut rem_count = self.entries.len();
        let mut rem_bytes = self.total_bytes;
        let mut evict_ids = Vec::new();
        for &(_, id, b) in &order {
            if rem_count < self.max_entries && rem_bytes.saturating_add(byte_len) <= self.max_bytes
            {
                break;
            }
            evict_ids.push(id);
            rem_count = rem_count.saturating_sub(1);
            rem_bytes = rem_bytes.saturating_sub(b);
        }
        if rem_count >= self.max_entries || rem_bytes.saturating_add(byte_len) > self.max_bytes {
            return Dsv41PrefixCommitDecision::SkipTooLarge;
        }
        Dsv41PrefixCommitDecision::Insert {
            id: self.next_id,
            evict_ids,
        }
    }

    pub fn apply_commit(
        &mut self,
        adapter_key: u64,
        tokens: Vec<i32>,
        byte_len: usize,
    ) -> Dsv41PrefixCommitDecision {
        let decision = self.plan_commit(adapter_key, &tokens, byte_len);
        if let Dsv41PrefixCommitDecision::Insert { id, ref evict_ids } = decision {
            if !evict_ids.is_empty() {
                self.entries.retain(|e| !evict_ids.contains(&e.id));
                self.total_bytes = self.entries.iter().map(|e| e.byte_len).sum();
            }
            self.tick = self.tick.saturating_add(1);
            self.next_id = self.next_id.saturating_add(1);
            self.entries.push(Dsv41PrefixEntryMeta {
                id,
                adapter_key,
                tokens,
                byte_len,
                last_used_tick: self.tick,
            });
            self.total_bytes = self.total_bytes.saturating_add(byte_len);
            debug_assert!(self.entries.len() <= self.max_entries);
            debug_assert!(self.total_bytes <= self.max_bytes);
        }
        decision
    }

    pub fn peek_best_match(
        &self,
        adapter_key: u64,
        prompt_tokens: &[i32],
        sliding_window: usize,
        raw_ring_size: usize,
    ) -> Option<(u64, usize)> {
        let mut best: Option<(u64, usize, bool, u64)> = None;
        for e in &self.entries {
            if e.adapter_key != adapter_key {
                continue;
            }
            let reuse = compute_dsv41_safe_prefix_reuse(
                &e.tokens,
                prompt_tokens,
                sliding_window,
                raw_ring_size,
            );
            if reuse == 0 {
                continue;
            }
            let exact = reuse == e.tokens.len();
            let better = match best {
                None => true,
                Some((bid, breuse, bexact, btick)) => {
                    (reuse, exact, e.last_used_tick, e.id) > (breuse, bexact, btick, bid)
                }
            };
            if better {
                best = Some((e.id, reuse, exact, e.last_used_tick));
            }
        }
        best.map(|(id, reuse, _, _)| (id, reuse))
    }

    pub fn touch(&mut self, id: u64) {
        if let Some(entry) = self.entries.iter_mut().find(|e| e.id == id) {
            self.tick = self.tick.saturating_add(1);
            entry.last_used_tick = self.tick;
        }
    }

    pub fn find_best_match(
        &mut self,
        adapter_key: u64,
        prompt_tokens: &[i32],
        sliding_window: usize,
        raw_ring_size: usize,
    ) -> Option<(u64, usize)> {
        let found = self.peek_best_match(adapter_key, prompt_tokens, sliding_window, raw_ring_size)?;
        self.touch(found.0);
        Some(found)
    }
}
