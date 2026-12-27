#![forbid(unsafe_code)]

mod budget;

pub use budget::{
    logical_blocks_for_request, KvPageBudget, KvPageReservation,
    DEFAULT_KV_PREFILL_HEADROOM_BLOCKS,
};

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

pub const KV_BLOCK_SIZE: usize = 16;
pub const MLA_ROW_F16_BYTES: usize = 576 * 2;
pub const MLA_ROW_Q8_BYTES: usize = 512 + 16 + 128;
pub const DEFAULT_MAX_SWA_CACHE_BYTES: usize = 512 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvDtype {
    Fp16,
    Q8,
}

impl KvDtype {
    #[inline]
    pub const fn slot_bytes(self) -> usize {
        match self {
            Self::Fp16 => MLA_ROW_F16_BYTES,
            Self::Q8 => MLA_ROW_Q8_BYTES,
        }
    }

    #[inline]
    pub const fn is_q8(self) -> bool {
        matches!(self, Self::Q8)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvBlockState {
    Free,
    Active { refs: u32, cached: bool },
    CachedIdle,
}

#[derive(Clone, Debug)]
pub struct PrefixMatch {
    pub matched_blocks: usize,
    pub cached_tokens: usize,
    pub block_ids: Vec<u32>,
    pub swa_blocks: Vec<(usize, Arc<Vec<u8>>)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingCursor {
    pub committed_blocks: usize,
    pub node_id: usize,
    pub last_block_id: u32,
}

enum RadixSlot {
    Free,
    Root {
        adapter_key: u64,
        children: BTreeMap<[i32; KV_BLOCK_SIZE], usize>,
    },
    Cached {
        children: BTreeMap<[i32; KV_BLOCK_SIZE], usize>,
        parent: (usize, [i32; KV_BLOCK_SIZE]),
        block_id: u32,
        last_used: u64,
        swa_block: Option<Arc<Vec<u8>>>,
    },
}

impl RadixSlot {
    #[inline]
    fn is_free(&self) -> bool {
        matches!(self, Self::Free)
    }

    #[inline]
    fn children(&self) -> Option<&BTreeMap<[i32; KV_BLOCK_SIZE], usize>> {
        match self {
            Self::Root { children, .. } | Self::Cached { children, .. } => Some(children),
            Self::Free => None,
        }
    }

    #[inline]
    fn children_mut(&mut self) -> Option<&mut BTreeMap<[i32; KV_BLOCK_SIZE], usize>> {
        match self {
            Self::Root { children, .. } | Self::Cached { children, .. } => Some(children),
            Self::Free => None,
        }
    }

    #[inline]
    fn has_swa_block(&self) -> bool {
        matches!(
            self,
            Self::Cached {
                swa_block: Some(_),
                ..
            }
        )
    }
}

pub struct RadixPrefixTree {
    nodes: Vec<RadixSlot>,
    adapter_roots: BTreeMap<u64, usize>,
    free_nodes: Vec<usize>,
    clock: u64,
    block_to_node: BTreeMap<u32, usize>,
    leaf_lru: BTreeSet<(u64, u32)>,
    swa_lru: BTreeSet<(u64, u32)>,
    swa_cache_bytes: usize,
    max_swa_cache_bytes: usize,
}

impl Default for RadixPrefixTree {
    fn default() -> Self {
        Self::new()
    }
}

impl RadixPrefixTree {
    pub fn new() -> Self {
        let mut adapter_roots = BTreeMap::new();
        adapter_roots.insert(0, 0);
        Self {
            nodes: vec![RadixSlot::Root {
                adapter_key: 0,
                children: BTreeMap::new(),
            }],
            adapter_roots,
            free_nodes: Vec::new(),
            clock: 0,
            block_to_node: BTreeMap::new(),
            leaf_lru: BTreeSet::new(),
            swa_lru: BTreeSet::new(),
            swa_cache_bytes: 0,
            max_swa_cache_bytes: DEFAULT_MAX_SWA_CACHE_BYTES,
        }
    }

    pub fn active_adapter_keys(&self) -> Vec<u64> {
        self.adapter_roots
            .iter()
            .filter_map(|(&ak, &nid)| {
                let non_empty = self
                    .nodes
                    .get(nid)
                    .and_then(RadixSlot::children)
                    .is_some_and(|c| !c.is_empty());
                if non_empty { Some(ak) } else { None }
            })
            .collect()
    }

    fn root_for_adapter(&self, adapter_key: u64) -> Option<usize> {
        self.adapter_roots.get(&adapter_key).copied()
    }

    fn ensure_root_for_adapter(&mut self, adapter_key: u64) -> usize {
        if let Some(&nid) = self.adapter_roots.get(&adapter_key) {
            return nid;
        }
        let nid = self.alloc_node(RadixSlot::Root {
            adapter_key,
            children: BTreeMap::new(),
        });
        self.adapter_roots.insert(adapter_key, nid);
        nid
    }

    fn reclaim_empty_adapter_root(&mut self, root_nid: usize) {
        if root_nid == 0 || root_nid >= self.nodes.len() {
            return;
        }
        let ak_opt = match &self.nodes[root_nid] {
            RadixSlot::Root {
                adapter_key,
                children,
            } if children.is_empty() => Some(*adapter_key),
            _ => None,
        };
        if let Some(ak) = ak_opt {
            self.adapter_roots.remove(&ak);
            self.nodes[root_nid] = RadixSlot::Free;
            self.free_nodes.push(root_nid);
        }
    }

    pub fn swa_cache_bytes(&self) -> usize {
        self.swa_cache_bytes
    }

    pub fn max_swa_cache_bytes(&self) -> usize {
        self.max_swa_cache_bytes
    }

    pub fn set_max_swa_cache_bytes(&mut self, max_bytes: usize) {
        self.max_swa_cache_bytes = max_bytes;
        self.prune_swa_cache();
    }

    pub fn free_node_count(&self) -> usize {
        self.free_nodes.len()
    }

    pub fn total_node_slots(&self) -> usize {
        self.nodes.len()
    }

    pub fn num_cached_blocks(&self) -> usize {
        self.block_to_node.len()
    }

    pub fn contains_block(&self, bid: u32) -> bool {
        self.block_to_node.contains_key(&bid)
    }

    pub fn cached_block_ids(&self) -> Vec<u32> {
        self.block_to_node.keys().copied().collect()
    }

    fn alloc_node(&mut self, slot: RadixSlot) -> usize {
        assert!(!slot.is_free());
        if let Some(id) = self.free_nodes.pop() {
            assert!(id != 0 && id < self.nodes.len() && self.nodes[id].is_free());
            self.nodes[id] = slot;
            id
        } else {
            let id = self.nodes.len();
            self.nodes.push(slot);
            id
        }
    }

    fn touch_node(&mut self, nid: usize, now: u64) {
        if let RadixSlot::Cached {
            children,
            block_id,
            last_used,
            swa_block,
            ..
        } = &mut self.nodes[nid]
        {
            let old_ts = *last_used;
            if old_ts == now {
                return;
            }
            let bid = *block_id;
            if children.is_empty() {
                self.leaf_lru.remove(&(old_ts, bid));
                self.leaf_lru.insert((now, bid));
            }
            if swa_block.is_some() {
                self.swa_lru.remove(&(old_ts, bid));
                self.swa_lru.insert((now, bid));
            }
            *last_used = now;
        }
    }

    fn attach_swa_block(&mut self, nid: usize, arc: Arc<Vec<u8>>) {
        if let RadixSlot::Cached {
            block_id,
            last_used,
            swa_block,
            ..
        } = &mut self.nodes[nid]
        {
            if swa_block.is_some() {
                return;
            }
            let len = arc.len();
            let bid = *block_id;
            let ts = *last_used;
            *swa_block = Some(arc);
            self.swa_cache_bytes = self.swa_cache_bytes.saturating_add(len);
            self.swa_lru.insert((ts, bid));
        }
    }

    fn prune_swa_cache(&mut self) {
        while self.swa_cache_bytes > self.max_swa_cache_bytes {
            let Some((_ts, bid)) = self.swa_lru.pop_first() else {
                break;
            };
            if let Some(&nid) = self.block_to_node.get(&bid) {
                if let RadixSlot::Cached { swa_block, .. } = &mut self.nodes[nid] {
                    if let Some(arc) = swa_block.take() {
                        self.swa_cache_bytes = self.swa_cache_bytes.saturating_sub(arc.len());
                    }
                }
            }
        }
    }

    fn is_valid_cursor(&self, nid: usize, bid: u32, block_tokens: &[i32]) -> bool {
        nid > 0
            && nid < self.nodes.len()
            && block_tokens.len() == KV_BLOCK_SIZE
            && self.block_to_node.get(&bid) == Some(&nid)
            && matches!(
                &self.nodes[nid],
                RadixSlot::Cached {
                    block_id,
                    parent: (_, k),
                    ..
                } if *block_id == bid && k.as_slice() == block_tokens
            )
    }

    pub fn check_invariants(&self, ref_counts: &[u32]) -> Result<(), String> {
        if self.nodes.is_empty() {
            return Err("radix tree missing root node".to_string());
        }
        if !matches!(
            self.nodes[0],
            RadixSlot::Root {
                adapter_key: 0,
                ..
            }
        ) {
            return Err("radix node 0 must be RadixSlot::Root for adapter_key=0".to_string());
        }
        if self.adapter_roots.get(&0) != Some(&0) {
            return Err("adapter_roots missing base root 0 -> 0".to_string());
        }
        let mut reachable = BTreeSet::new();
        let mut expected_leaves = BTreeSet::new();
        let mut expected_swa = BTreeSet::new();
        let mut expected_swa_bytes = 0usize;
        let mut stack: Vec<usize> = Vec::with_capacity(self.adapter_roots.len());
        for (&ak, &root_nid) in &self.adapter_roots {
            if root_nid >= self.nodes.len() {
                return Err(format!("adapter_root ({ak} -> {root_nid}) out of range"));
            }
            match &self.nodes[root_nid] {
                RadixSlot::Root {
                    adapter_key,
                    children,
                } => {
                    if *adapter_key != ak {
                        return Err(format!(
                            "adapter_root node {root_nid} key {adapter_key} != map key {ak}"
                        ));
                    }
                    if ak != 0 && (root_nid == 0 || children.is_empty()) {
                        return Err(format!(
                            "non-zero adapter_root ({ak} -> {root_nid}) invalid or empty"
                        ));
                    }
                }
                _ => {
                    return Err(format!(
                        "adapter_root ({ak} -> {root_nid}) is not RadixSlot::Root"
                    ));
                }
            }
            stack.push(root_nid);
        }
        while let Some(nid) = stack.pop() {
            if !reachable.insert(nid) {
                return Err(format!("cycle detected in radix tree at node {nid}"));
            }
            let children = match &self.nodes[nid] {
                RadixSlot::Root {
                    adapter_key,
                    children,
                } => {
                    if self.adapter_roots.get(adapter_key) != Some(&nid) {
                        return Err(format!(
                            "root node {nid} (adapter_key={adapter_key}) not registered in adapter_roots"
                        ));
                    }
                    children
                }
                RadixSlot::Cached {
                    children,
                    block_id,
                    last_used,
                    swa_block,
                    ..
                } => {
                    if nid == 0 {
                        return Err("root node 0 cannot be RadixSlot::Cached".to_string());
                    }
                    if children.is_empty() {
                        expected_leaves.insert((*last_used, *block_id));
                    }
                    if let Some(arc) = swa_block {
                        expected_swa.insert((*last_used, *block_id));
                        expected_swa_bytes = expected_swa_bytes.saturating_add(arc.len());
                    }
                    children
                }
                RadixSlot::Free => {
                    return Err(format!("reachable node {nid} is RadixSlot::Free"));
                }
            };
            for (key, &child_id) in children {
                if child_id == 0 || child_id >= self.nodes.len() {
                    return Err(format!("invalid child node id {child_id} under parent {nid}"));
                }
                let RadixSlot::Cached {
                    parent, block_id, ..
                } = &self.nodes[child_id]
                else {
                    return Err(format!("reachable child node {child_id} is not Cached"));
                };
                if parent != &(nid, *key) {
                    return Err(format!("mismatched parent backlink for child {child_id}"));
                }
                let bid = *block_id;
                if (bid as usize) >= ref_counts.len() {
                    return Err(format!(
                        "radix block {bid} out of range for ref_counts len {}",
                        ref_counts.len()
                    ));
                }
                if self.block_to_node.get(&bid) != Some(&child_id) {
                    return Err(format!(
                        "block_to_node mismatch for block {bid}: expected node {child_id}"
                    ));
                }
                stack.push(child_id);
            }
        }
        let non_root_reachable = reachable.len().saturating_sub(self.adapter_roots.len());
        if non_root_reachable != self.block_to_node.len() {
            return Err(format!(
                "radix reachable count {non_root_reachable} != block_to_node len {}",
                self.block_to_node.len()
            ));
        }
        let mut free_set = BTreeSet::new();
        for &fid in &self.free_nodes {
            if fid == 0 || fid >= self.nodes.len() {
                return Err(format!("free node id {fid} out of range"));
            }
            if !free_set.insert(fid) {
                return Err(format!("duplicate free node id {fid}"));
            }
            if reachable.contains(&fid) {
                return Err(format!("free node id {fid} is reachable"));
            }
            if !self.nodes[fid].is_free() {
                return Err(format!("free node slot {fid} is not RadixSlot::Free"));
            }
        }
        if reachable.len() + free_set.len() != self.nodes.len() {
            return Err(format!(
                "radix node slot conservation violated: reachable {} + free {} != {}",
                reachable.len(),
                free_set.len(),
                self.nodes.len()
            ));
        }
        if self.leaf_lru != expected_leaves {
            return Err(format!(
                "leaf_lru mismatch: len {} != expected {}",
                self.leaf_lru.len(),
                expected_leaves.len()
            ));
        }
        if self.swa_lru != expected_swa {
            return Err(format!(
                "swa_lru mismatch: len {} != expected {}",
                self.swa_lru.len(),
                expected_swa.len()
            ));
        }
        if self.swa_cache_bytes != expected_swa_bytes {
            return Err(format!(
                "swa_cache_bytes mismatch: {} != expected {}",
                self.swa_cache_bytes, expected_swa_bytes
            ));
        }
        if self.swa_cache_bytes > self.max_swa_cache_bytes {
            return Err(format!(
                "swa_cache_bytes {} exceeds budget {}",
                self.swa_cache_bytes, self.max_swa_cache_bytes
            ));
        }
        for (&bid, &nid) in &self.block_to_node {
            if nid == 0 || nid >= self.nodes.len() || !reachable.contains(&nid) {
                return Err(format!("block_to_node entry ({bid} -> {nid}) not reachable"));
            }
            if (bid as usize) >= ref_counts.len() {
                return Err(format!("block_to_node block {bid} out of range"));
            }
            if !matches!(self.nodes[nid], RadixSlot::Cached { block_id, .. } if block_id == bid) {
                return Err(format!("node {nid} block_id mismatch for {bid}"));
            }
        }
        Ok(())
    }

    pub fn match_prefix(
        &mut self,
        tokens: &[i32],
        win_blocks: usize,
        require_swa: bool,
    ) -> PrefixMatch {
        self.match_prefix_for_adapter(0, tokens, win_blocks, require_swa)
    }

    pub fn match_prefix_for_adapter(
        &mut self,
        adapter_key: u64,
        tokens: &[i32],
        win_blocks: usize,
        require_swa: bool,
    ) -> PrefixMatch {
        self.match_prefix_with_cursor(adapter_key, tokens, win_blocks, require_swa)
            .0
    }

    fn match_prefix_with_cursor(
        &mut self,
        adapter_key: u64,
        tokens: &[i32],
        win_blocks: usize,
        require_swa: bool,
    ) -> (PrefixMatch, usize) {
        if tokens.len() <= KV_BLOCK_SIZE {
            return (
                PrefixMatch {
                    matched_blocks: 0,
                    cached_tokens: 0,
                    block_ids: Vec::new(),
                    swa_blocks: Vec::new(),
                },
                0,
            );
        }
        let Some(root_nid) = self.root_for_adapter(adapter_key) else {
            return (
                PrefixMatch {
                    matched_blocks: 0,
                    cached_tokens: 0,
                    block_ids: Vec::new(),
                    swa_blocks: Vec::new(),
                },
                0,
            );
        };
        let max_blocks = (tokens.len() - 1) / KV_BLOCK_SIZE;
        let mut cur = root_nid;
        let mut matched: Vec<(u32, usize, Option<Arc<Vec<u8>>>)> = Vec::new();
        self.clock += 1;
        let now = self.clock;

        for b in 0..max_blocks {
            let mut key = [0i32; KV_BLOCK_SIZE];
            key.copy_from_slice(&tokens[b * KV_BLOCK_SIZE..(b + 1) * KV_BLOCK_SIZE]);
            let Some(next) = self.nodes[cur]
                .children()
                .and_then(|children| children.get(&key).copied())
            else {
                break;
            };
            let RadixSlot::Cached {
                block_id,
                swa_block,
                ..
            } = &self.nodes[next]
            else {
                break;
            };
            let bid = *block_id;
            let swa = swa_block.clone();
            self.touch_node(next, now);
            matched.push((bid, next, swa));
            cur = next;
        }

        let mut keep = matched.len();
        if require_swa {
            while keep > 0 {
                let tail_start = keep.saturating_sub(win_blocks.max(1));
                if matched[tail_start..keep]
                    .iter()
                    .all(|(_, _, swa)| swa.is_some())
                {
                    break;
                }
                keep -= 1;
            }
        }

        let tail_start = keep.saturating_sub(win_blocks.max(1));
        let mut swa_blocks = Vec::new();
        for b in tail_start..keep {
            if let Some(ref arc) = matched[b].2 {
                swa_blocks.push((b, Arc::clone(arc)));
            }
        }
        let block_ids: Vec<u32> = matched[..keep].iter().map(|&(bid, _, _)| bid).collect();
        let last_nid = if keep > 0 { matched[keep - 1].1 } else { 0 };
        (
            PrefixMatch {
                matched_blocks: keep,
                cached_tokens: keep * KV_BLOCK_SIZE,
                block_ids,
                swa_blocks,
            },
            last_nid,
        )
    }

    pub fn missing_swa_blocks(&self, tokens: &[i32]) -> Vec<usize> {
        self.missing_swa_blocks_for_adapter(0, tokens)
    }

    pub fn missing_swa_blocks_for_adapter(&self, adapter_key: u64, tokens: &[i32]) -> Vec<usize> {
        let n_blk = tokens.len() / KV_BLOCK_SIZE;
        let mut missing = Vec::new();
        let mut cur = self.root_for_adapter(adapter_key);
        for b in 0..n_blk {
            if let Some(c) = cur {
                let mut key = [0i32; KV_BLOCK_SIZE];
                key.copy_from_slice(&tokens[b * KV_BLOCK_SIZE..(b + 1) * KV_BLOCK_SIZE]);
                if let Some(next) = self.nodes[c]
                    .children()
                    .and_then(|children| children.get(&key).copied())
                {
                    if let RadixSlot::Cached { swa_block, .. } = &self.nodes[next] {
                        if swa_block.is_none() {
                            missing.push(b);
                        }
                        cur = Some(next);
                        continue;
                    }
                }
            }
            cur = None;
            missing.push(b);
        }
        missing
    }

    pub fn missing_swa_blocks_for_range(
        &self,
        tokens: &[i32],
        block_ids: &[u32],
        start_blk: usize,
        end_blk: usize,
    ) -> Vec<usize> {
        let limit = (tokens.len() / KV_BLOCK_SIZE)
            .min(block_ids.len())
            .min(end_blk);
        if start_blk >= limit {
            return Vec::new();
        }
        let mut missing = Vec::new();
        for b in start_blk..limit {
            let bid = block_ids[b];
            let slice = &tokens[b * KV_BLOCK_SIZE..(b + 1) * KV_BLOCK_SIZE];
            let has_swa = self.block_to_node.get(&bid).is_some_and(|&nid| {
                self.is_valid_cursor(nid, bid, slice) && self.nodes[nid].has_swa_block()
            });
            if !has_swa {
                missing.push(b);
            }
        }
        missing
    }

    pub fn insert_prefix(
        &mut self,
        tokens: &[i32],
        block_ids: &[u32],
        swa_blocks: &[(usize, Arc<Vec<u8>>)],
    ) {
        self.insert_prefix_for_adapter(0, tokens, block_ids, swa_blocks);
    }

    pub fn insert_prefix_for_adapter(
        &mut self,
        adapter_key: u64,
        tokens: &[i32],
        block_ids: &[u32],
        swa_blocks: &[(usize, Arc<Vec<u8>>)],
    ) {
        let root_nid = self.ensure_root_for_adapter(adapter_key);
        let _ = self.insert_prefix_from(root_nid, 0, tokens, block_ids, swa_blocks);
    }

    fn insert_prefix_from(
        &mut self,
        start_node: usize,
        start_blk: usize,
        tokens: &[i32],
        block_ids: &[u32],
        swa_blocks: &[(usize, Arc<Vec<u8>>)],
    ) -> Option<RingCursor> {
        let n_blk = (tokens.len() / KV_BLOCK_SIZE).min(block_ids.len());
        if n_blk == 0 {
            return None;
        }
        self.clock += 1;
        let now = self.clock;
        let mut cur = start_node;
        let mut last_blk = start_blk;
        let mut node_path = Vec::with_capacity(n_blk.saturating_sub(start_blk));
        for b in start_blk..n_blk {
            let mut key = [0i32; KV_BLOCK_SIZE];
            key.copy_from_slice(&tokens[b * KV_BLOCK_SIZE..(b + 1) * KV_BLOCK_SIZE]);
            let existing = self.nodes[cur]
                .children()
                .and_then(|children| children.get(&key).copied());
            let next = if let Some(ch) = existing {
                self.touch_node(ch, now);
                ch
            } else {
                let bid = block_ids[b];
                if self.block_to_node.contains_key(&bid) {
                    break;
                }
                if let RadixSlot::Cached {
                    children,
                    block_id: pbid,
                    last_used: plast,
                    ..
                } = &self.nodes[cur]
                {
                    if children.is_empty() {
                        self.leaf_lru.remove(&(*plast, *pbid));
                    }
                }
                let id = self.alloc_node(RadixSlot::Cached {
                    children: BTreeMap::new(),
                    parent: (cur, key),
                    block_id: bid,
                    last_used: now,
                    swa_block: None,
                });
                let parent_children = self.nodes[cur]
                    .children_mut()
                    .expect("radix insert parent must be Root or Cached");
                parent_children.insert(key, id);
                self.block_to_node.insert(bid, id);
                self.leaf_lru.insert((now, bid));
                id
            };
            node_path.push(next);
            cur = next;
            last_blk = b + 1;
        }
        let mut attached_any = false;
        for (b, arc) in swa_blocks {
            if *b >= start_blk {
                let rel = *b - start_blk;
                if rel < node_path.len() {
                    let nid = node_path[rel];
                    self.touch_node(nid, now);
                    if !self.nodes[nid].has_swa_block() {
                        self.attach_swa_block(nid, Arc::clone(arc));
                        attached_any = true;
                    }
                }
            } else if *b < n_blk {
                let bid = block_ids[*b];
                let slice = &tokens[*b * KV_BLOCK_SIZE..(*b + 1) * KV_BLOCK_SIZE];
                if let Some(&nid) = self.block_to_node.get(&bid) {
                    if self.is_valid_cursor(nid, bid, slice) {
                        self.touch_node(nid, now);
                        if !self.nodes[nid].has_swa_block() {
                            self.attach_swa_block(nid, Arc::clone(arc));
                            attached_any = true;
                        }
                    }
                }
            }
        }
        if attached_any {
            self.prune_swa_cache();
        }
        self.reclaim_empty_adapter_root(start_node);
        if last_blk > 0 && cur != start_node {
            if let RadixSlot::Cached { block_id, .. } = self.nodes[cur] {
                Some(RingCursor {
                    committed_blocks: last_blk,
                    node_id: cur,
                    last_block_id: block_id,
                })
            } else {
                None
            }
        } else {
            None
        }
    }

    pub fn evict_lru_leaf(&mut self, ref_counts: &[u32]) -> Option<u32> {
        let mut victim: Option<(u64, u32)> = None;
        for &(ts, bid) in &self.leaf_lru {
            if (bid as usize) < ref_counts.len() && ref_counts[bid as usize] == 0 {
                victim = Some((ts, bid));
                break;
            }
        }
        let (ts, bid) = victim?;
        let nid = *self.block_to_node.get(&bid)?;
        assert!(nid != 0 && nid < self.nodes.len());
        self.leaf_lru.remove(&(ts, bid));
        let removed_map = self.block_to_node.remove(&bid);
        assert_eq!(removed_map, Some(nid));
        let slot = core::mem::replace(&mut self.nodes[nid], RadixSlot::Free);
        assert!(
            matches!(slot, RadixSlot::Cached { .. }),
            "evict_lru_leaf target node {nid} is not Cached"
        );
        let RadixSlot::Cached {
            children,
            parent: (parent_id, key),
            block_id,
            swa_block,
            ..
        } = slot
        else {
            return None;
        };
        assert!(children.is_empty());
        assert_eq!(block_id, bid);
        if let Some(arc) = swa_block {
            self.swa_cache_bytes = self.swa_cache_bytes.saturating_sub(arc.len());
            self.swa_lru.remove(&(ts, bid));
        }
        assert!(
            !matches!(self.nodes[parent_id], RadixSlot::Free),
            "evict_lru_leaf parent {parent_id} is Free"
        );
        let mut reclaim_parent_root = false;
        match &mut self.nodes[parent_id] {
            RadixSlot::Root { children, .. } => {
                let removed_child = children.remove(&key);
                assert_eq!(removed_child, Some(nid));
                if parent_id != 0 && children.is_empty() {
                    reclaim_parent_root = true;
                }
            }
            RadixSlot::Cached {
                children,
                block_id: pbid,
                last_used: plast,
                ..
            } => {
                let removed_child = children.remove(&key);
                assert_eq!(removed_child, Some(nid));
                if children.is_empty() {
                    self.leaf_lru.insert((*plast, *pbid));
                }
            }
            RadixSlot::Free => {}
        }
        self.free_nodes.push(nid);
        if reclaim_parent_root {
            self.reclaim_empty_adapter_root(parent_id);
        }
        Some(bid)
    }
}

#[derive(Clone, Debug)]
pub struct SeqKvState {
    pub swa_ring_id: usize,
    pub seq_len: usize,
    pub block_table: Vec<u32>,
    pub cached_tokens: usize,
}

pub struct PagedKvPool {
    pub is_swa: Vec<bool>,
    pub n_dsa_layers: usize,
    pub n_swa_layers: usize,
    pub window: usize,
    swa_ring_cap: usize,
    pub dtype: KvDtype,
    pub max_dsa_blocks: usize,
    pub max_swa_rings: usize,
    free_dsa_blocks: VecDeque<u32>,
    block_refs: Vec<u32>,
    free_swa_rings: VecDeque<usize>,
    ring_in_use: Vec<bool>,
    ring_cursors: Vec<Option<RingCursor>>,
    ring_adapter_keys: Vec<u64>,
    pub radix: RadixPrefixTree,
    pub require_swa_snapshots: bool,
}

impl PagedKvPool {
    pub fn new(
        is_swa: Vec<bool>,
        window: usize,
        dtype: KvDtype,
        max_dsa_blocks: usize,
        max_swa_rings: usize,
    ) -> Self {
        assert!(window > 0, "kv window must be > 0");
        assert!(
            max_dsa_blocks <= u32::MAX as usize,
            "max_dsa_blocks exceeds u32::MAX"
        );
        let n_swa_layers = is_swa.iter().filter(|&&s| s).count();
        let n_dsa_layers = is_swa.len() - n_swa_layers;
        let free_dsa_blocks: VecDeque<u32> = (0..max_dsa_blocks as u32).collect();
        let block_refs = vec![0u32; max_dsa_blocks];
        let free_swa_rings: VecDeque<usize> = (0..max_swa_rings).collect();
        let ring_in_use = vec![false; max_swa_rings];
        let ring_cursors = vec![None; max_swa_rings];
        let ring_adapter_keys = vec![0u64; max_swa_rings];
        Self {
            is_swa,
            n_dsa_layers,
            n_swa_layers,
            window,
            swa_ring_cap: window,
            dtype,
            max_dsa_blocks,
            max_swa_rings,
            free_dsa_blocks,
            block_refs,
            free_swa_rings,
            ring_in_use,
            ring_cursors,
            ring_adapter_keys,
            radix: RadixPrefixTree::new(),
            require_swa_snapshots: false,
        }
    }

    pub fn adapter_key_for_ring(&self, ring_id: usize) -> u64 {
        self.ring_adapter_keys.get(ring_id).copied().unwrap_or(0)
    }

    pub fn cursor_for_ring(&self, ring_id: usize) -> (usize, usize) {
        self.ring_cursors
            .get(ring_id)
            .and_then(|c| *c)
            .map_or((0, 0), |c| (c.committed_blocks, c.node_id))
    }

    pub fn ring_cursor(&self, ring_id: usize) -> Option<RingCursor> {
        self.ring_cursors.get(ring_id).and_then(|c| *c)
    }

    pub fn missing_swa_blocks_in_window(
        &self,
        seq: &SeqKvState,
        full_tokens: &[i32],
    ) -> Vec<usize> {
        let n_full = (full_tokens.len() / KV_BLOCK_SIZE).min(seq.block_table.len());
        if n_full == 0 {
            return Vec::new();
        }
        let min_b = if seq.seq_len <= self.swa_ring_cap {
            0
        } else {
            (seq.seq_len - self.swa_ring_cap + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE
        };
        if min_b >= n_full {
            return Vec::new();
        }
        self.radix
            .missing_swa_blocks_for_range(full_tokens, &seq.block_table, min_b, n_full)
    }

    pub fn swa_ring_cap(&self) -> usize {
        self.swa_ring_cap
    }

    pub fn set_swa_ring_cap(&mut self, cap: usize) {
        assert!(
            cap >= self.window,
            "swa_ring_cap {cap} must be >= window {}",
            self.window
        );
        assert!(
            self.ring_in_use.iter().all(|&in_use| !in_use),
            "cannot change swa_ring_cap while SWA rings are active"
        );
        self.swa_ring_cap = cap;
    }

    pub fn set_require_swa_snapshots(&mut self, require: bool) {
        self.require_swa_snapshots = require;
    }

    pub fn total_vram_bytes(&self) -> usize {
        let sb = self.dtype.slot_bytes();
        let dsa_bytes = self.n_dsa_layers * self.max_dsa_blocks * KV_BLOCK_SIZE * sb;
        let swa_bytes = self.n_swa_layers * self.max_swa_rings * self.swa_ring_cap * sb;
        dsa_bytes + swa_bytes
    }

    pub fn free_dsa_blocks(&self) -> usize {
        self.free_dsa_blocks.len()
    }

    pub fn free_swa_rings(&self) -> usize {
        self.free_swa_rings.len()
    }

    pub fn ref_counts(&self) -> &[u32] {
        &self.block_refs
    }

    pub fn free_dsa_block_ids(&self) -> Vec<u32> {
        self.free_dsa_blocks.iter().copied().collect()
    }

    pub fn block_ref_count(&self, bid: u32) -> u32 {
        self.block_refs.get(bid as usize).copied().unwrap_or(0)
    }

    pub fn block_state(&self, bid: u32) -> Option<KvBlockState> {
        let refs = *self.block_refs.get(bid as usize)?;
        let cached = self.radix.contains_block(bid);
        if refs > 0 {
            Some(KvBlockState::Active { refs, cached })
        } else if cached {
            Some(KvBlockState::CachedIdle)
        } else {
            Some(KvBlockState::Free)
        }
    }

    pub fn active_dsa_blocks(&self) -> usize {
        self.block_refs.iter().filter(|&&r| r > 0).count()
    }

    pub fn cached_idle_dsa_blocks(&self) -> usize {
        self.radix
            .block_to_node
            .keys()
            .filter(|&&bid| self.block_refs.get(bid as usize).copied().unwrap_or(0) == 0)
            .count()
    }

    pub fn check_invariants(&self) -> Result<(), String> {
        if self.window == 0 {
            return Err("window must be > 0".to_string());
        }
        if self.swa_ring_cap < self.window {
            return Err(format!(
                "swa_ring_cap {} < window {}",
                self.swa_ring_cap, self.window
            ));
        }
        if self.n_dsa_layers + self.n_swa_layers != self.is_swa.len() {
            return Err("layer count mismatch".to_string());
        }
        if self.block_refs.len() != self.max_dsa_blocks {
            return Err("block_refs length != max_dsa_blocks".to_string());
        }
        if self.ring_in_use.len() != self.max_swa_rings
            || self.ring_cursors.len() != self.max_swa_rings
            || self.ring_adapter_keys.len() != self.max_swa_rings
        {
            return Err("ring tracking length != max_swa_rings".to_string());
        }
        self.radix.check_invariants(&self.block_refs)?;

        let mut free_set = BTreeSet::new();
        for &bid in &self.free_dsa_blocks {
            if (bid as usize) >= self.max_dsa_blocks {
                return Err(format!("free block id {bid} out of range"));
            }
            if !free_set.insert(bid) {
                return Err(format!("duplicate free block id {bid}"));
            }
            if self.block_refs[bid as usize] != 0 {
                return Err(format!("free block {bid} has non-zero refcount"));
            }
            if self.radix.contains_block(bid) {
                return Err(format!("free block {bid} is also in radix tree"));
            }
        }

        let mut swa_set = BTreeSet::new();
        for &rid in &self.free_swa_rings {
            if rid >= self.max_swa_rings {
                return Err(format!("free swa ring {rid} out of range"));
            }
            if !swa_set.insert(rid) {
                return Err(format!("duplicate free swa ring {rid}"));
            }
        }
        for rid in 0..self.max_swa_rings {
            let in_free = swa_set.contains(&rid);
            let in_use = self.ring_in_use[rid];
            if in_free == in_use {
                return Err(format!(
                    "swa ring {rid} conservation violated: in_free={in_free} in_use={in_use}"
                ));
            }
            if !in_use && self.ring_cursors[rid].is_some() {
                return Err(format!("free swa ring {rid} retains stale cursor"));
            }
            if !in_use && self.ring_adapter_keys[rid] != 0 {
                return Err(format!("free swa ring {rid} retains stale adapter_key"));
            }
        }

        let mut active_cnt = 0usize;
        let mut cached_idle_cnt = 0usize;
        for bid_usize in 0..self.max_dsa_blocks {
            let bid = bid_usize as u32;
            let refs = self.block_refs[bid_usize];
            let in_free = free_set.contains(&bid);
            let in_radix = self.radix.contains_block(bid);
            if refs > 0 {
                if in_free {
                    return Err(format!("active block {bid} is in free list"));
                }
                active_cnt += 1;
            } else if in_radix {
                if in_free {
                    return Err(format!("cached block {bid} is in free list"));
                }
                cached_idle_cnt += 1;
            } else if !in_free {
                return Err(format!("leaked block {bid}: ref=0, not cached, not free"));
            }
        }

        let total = free_set.len() + active_cnt + cached_idle_cnt;
        if total != self.max_dsa_blocks {
            return Err(format!(
                "block conservation violated: {total} != {}",
                self.max_dsa_blocks
            ));
        }
        Ok(())
    }

    pub fn assert_invariants(&self) {
        let res = self.check_invariants();
        assert!(res.is_ok(), "PagedKvPool invariant violation: {res:?}");
    }

    fn alloc_one_dsa_block(&mut self) -> Result<u32, String> {
        if let Some(bid) = self.free_dsa_blocks.pop_front() {
            let idx = bid as usize;
            assert!(idx < self.block_refs.len());
            assert_eq!(self.block_refs[idx], 0);
            assert!(!self.radix.contains_block(bid));
            self.block_refs[idx] = 1;
            return Ok(bid);
        }
        if let Some(evicted) = self.radix.evict_lru_leaf(&self.block_refs) {
            let idx = evicted as usize;
            assert!(idx < self.block_refs.len());
            assert_eq!(self.block_refs[idx], 0);
            self.block_refs[idx] = 1;
            return Ok(evicted);
        }
        Err("PagedKvPool out of DSA blocks (even after LRU radix eviction)".to_string())
    }

    fn release_block_ref(&mut self, bid: u32) {
        let idx = bid as usize;
        assert!(
            idx < self.block_refs.len() && self.block_refs[idx] > 0,
            "invalid or double-free DSA block {bid}"
        );
        self.block_refs[idx] -= 1;
        if self.block_refs[idx] == 0 && !self.radix.block_to_node.contains_key(&bid) {
            self.free_dsa_blocks.push_back(bid);
        }
    }

    pub fn allocate_seq(
        &mut self,
        prompt_tokens: &[i32],
    ) -> Result<(SeqKvState, Vec<(usize, Arc<Vec<u8>>)>), String> {
        self.allocate_seq_for_adapter(prompt_tokens, 0)
    }

    pub fn allocate_seq_for_adapter(
        &mut self,
        prompt_tokens: &[i32],
        adapter_key: u64,
    ) -> Result<(SeqKvState, Vec<(usize, Arc<Vec<u8>>)>), String> {
        let swa_ring_id = self
            .free_swa_rings
            .pop_front()
            .ok_or_else(|| "PagedKvPool out of SWA rings".to_string())?;
        assert!(
            swa_ring_id < self.max_swa_rings && !self.ring_in_use[swa_ring_id],
            "allocated already-in-use swa ring {swa_ring_id}"
        );
        self.ring_in_use[swa_ring_id] = true;
        self.ring_adapter_keys[swa_ring_id] = adapter_key;

        let win_blocks = (self.window / KV_BLOCK_SIZE).max(1);
        let (pm, last_nid) = self.radix.match_prefix_with_cursor(
            adapter_key,
            prompt_tokens,
            win_blocks,
            self.require_swa_snapshots,
        );
        let mut block_table = Vec::with_capacity(pm.block_ids.len());
        for &bid in &pm.block_ids {
            assert!((bid as usize) < self.block_refs.len());
            self.block_refs[bid as usize] += 1;
            block_table.push(bid);
        }
        let seq_len = pm.cached_tokens;
        self.ring_cursors[swa_ring_id] = if pm.matched_blocks > 0 && last_nid != 0 {
            Some(RingCursor {
                committed_blocks: pm.matched_blocks,
                node_id: last_nid,
                last_block_id: pm.block_ids[pm.matched_blocks - 1],
            })
        } else {
            None
        };
        Ok((
            SeqKvState {
                swa_ring_id,
                seq_len,
                block_table,
                cached_tokens: pm.cached_tokens,
            },
            pm.swa_blocks,
        ))
    }

    pub fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        assert!(
            seq.swa_ring_id < self.max_swa_rings && self.ring_in_use[seq.swa_ring_id],
            "reserve_positions on unallocated swa ring {}",
            seq.swa_ring_id
        );
        let orig_blocks = seq.block_table.len();
        let mut slots = Vec::with_capacity(add_tokens);
        for off in 0..add_tokens {
            let pos = seq.seq_len + off;
            let blk_idx = pos / KV_BLOCK_SIZE;
            if blk_idx >= seq.block_table.len() {
                match self.alloc_one_dsa_block() {
                    Ok(bid) => seq.block_table.push(bid),
                    Err(e) => {
                        while seq.block_table.len() > orig_blocks {
                            if let Some(bid) = seq.block_table.pop() {
                                self.release_block_ref(bid);
                            }
                        }
                        return Err(e);
                    }
                }
            }
            let dsa_slot =
                (seq.block_table[blk_idx] as usize) * KV_BLOCK_SIZE + (pos % KV_BLOCK_SIZE);
            let swa_slot = seq.swa_ring_id * self.swa_ring_cap + (pos % self.swa_ring_cap);
            slots.push((dsa_slot, swa_slot));
        }
        seq.seq_len += add_tokens;
        Ok(slots)
    }

    pub fn commit_prefix(
        &mut self,
        seq: &SeqKvState,
        full_tokens: &[i32],
        swa_blocks: &[(usize, Arc<Vec<u8>>)],
    ) {
        assert!(
            seq.swa_ring_id < self.max_swa_rings && self.ring_in_use[seq.swa_ring_id],
            "commit_prefix on unallocated swa ring {}",
            seq.swa_ring_id
        );
        let n_full = (full_tokens.len() / KV_BLOCK_SIZE).min(seq.block_table.len());
        if n_full == 0 {
            return;
        }
        for &bid in &seq.block_table[..n_full] {
            assert!((bid as usize) < self.block_refs.len());
        }
        let tok_slice = &full_tokens[..n_full * KV_BLOCK_SIZE];
        let blk_slice = &seq.block_table[..n_full];
        let mut use_cursor = None;
        if let Some(cur) = self.ring_cursors[seq.swa_ring_id] {
            if cur.committed_blocks > 0
                && cur.committed_blocks <= n_full
                && blk_slice[cur.committed_blocks - 1] == cur.last_block_id
                && self.radix.is_valid_cursor(
                    cur.node_id,
                    cur.last_block_id,
                    &tok_slice[(cur.committed_blocks - 1) * KV_BLOCK_SIZE
                        ..cur.committed_blocks * KV_BLOCK_SIZE],
                )
            {
                let all_prior_swa_direct = swa_blocks.iter().all(|&(b, _)| {
                    if b >= cur.committed_blocks {
                        true
                    } else if b < n_full {
                        let bid = blk_slice[b];
                        self.radix.block_to_node.get(&bid).is_some_and(|&nid| {
                            self.radix.is_valid_cursor(
                                nid,
                                bid,
                                &tok_slice[b * KV_BLOCK_SIZE..(b + 1) * KV_BLOCK_SIZE],
                            )
                        })
                    } else {
                        true
                    }
                });
                if all_prior_swa_direct {
                    use_cursor = Some((cur.committed_blocks, cur.node_id));
                }
            }
        }
        let updated = if let Some((cb, last_nid)) = use_cursor {
            self.radix
                .insert_prefix_from(last_nid, cb, tok_slice, blk_slice, swa_blocks)
        } else {
            let adapter_key = self.ring_adapter_keys[seq.swa_ring_id];
            let root_nid = self.radix.ensure_root_for_adapter(adapter_key);
            self.radix
                .insert_prefix_from(root_nid, 0, tok_slice, blk_slice, swa_blocks)
        };
        if let Some(cur) = updated {
            self.ring_cursors[seq.swa_ring_id] = Some(cur);
        }
    }

    pub fn rollback_seq(&mut self, seq: &mut SeqKvState, new_seq_len: usize) {
        assert!(
            seq.swa_ring_id < self.max_swa_rings && self.ring_in_use[seq.swa_ring_id],
            "rollback_seq on unallocated swa ring {}",
            seq.swa_ring_id
        );
        if new_seq_len >= seq.seq_len {
            return;
        }
        seq.seq_len = new_seq_len;
        let keep_blocks = (new_seq_len + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
        while seq.block_table.len() > keep_blocks {
            if let Some(bid) = seq.block_table.pop() {
                self.release_block_ref(bid);
            }
        }
        if let Some(cur) = self.ring_cursors[seq.swa_ring_id] {
            if cur.committed_blocks > seq.block_table.len() {
                self.ring_cursors[seq.swa_ring_id] = None;
            }
        }
    }

    pub fn try_free_seq(&mut self, seq: SeqKvState) -> Result<(), String> {
        if seq.swa_ring_id >= self.max_swa_rings {
            return Err(format!(
                "free_seq swa_ring_id {} out of range (max {})",
                seq.swa_ring_id, self.max_swa_rings
            ));
        }
        if !self.ring_in_use[seq.swa_ring_id] {
            return Err(format!(
                "double-free or unallocated swa_ring_id {}",
                seq.swa_ring_id
            ));
        }
        let orig_free_len = self.free_dsa_blocks.len();
        for (i, &bid) in seq.block_table.iter().enumerate() {
            let idx = bid as usize;
            if idx >= self.block_refs.len() || self.block_refs[idx] == 0 {
                self.free_dsa_blocks.truncate(orig_free_len);
                for &prev_bid in &seq.block_table[..i] {
                    self.block_refs[prev_bid as usize] += 1;
                }
                return Err(format!("invalid or double-free DSA block {bid}"));
            }
            self.block_refs[idx] -= 1;
            if self.block_refs[idx] == 0 && !self.radix.block_to_node.contains_key(&bid) {
                self.free_dsa_blocks.push_back(bid);
            }
        }
        self.ring_in_use[seq.swa_ring_id] = false;
        self.ring_cursors[seq.swa_ring_id] = None;
        self.ring_adapter_keys[seq.swa_ring_id] = 0;
        self.free_swa_rings.push_back(seq.swa_ring_id);
        Ok(())
    }

    pub fn free_seq(&mut self, seq: SeqKvState) {
        let res = self.try_free_seq(seq);
        assert!(res.is_ok(), "PagedKvPool::free_seq invariant violation: {res:?}");
    }
}
