use crate::{CudaGraphExec, CudaStream};

pub const DEFAULT_GRAPH_CACHE_CAPACITY: usize = 256;

#[derive(Debug)]
struct LruEntry<K, V> {
    key: K,
    value: V,
    last_used: u64,
}

#[derive(Debug)]
pub struct LruCacheCore<K: Ord, V> {
    capacity: usize,
    tick: u64,
    evictions: u64,
    entries: Vec<LruEntry<K, V>>,
}

impl<K: Ord, V> LruCacheCore<K, V> {
    pub fn new(capacity: usize) -> Self {
        Self::with_initial_tick(capacity, 0)
    }

    pub fn with_initial_tick(capacity: usize, initial_tick: u64) -> Self {
        Self {
            capacity,
            tick: initial_tick,
            evictions: 0,
            entries: Vec::with_capacity(capacity.min(4096)),
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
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
    pub fn is_enabled(&self) -> bool {
        self.capacity > 0
    }

    #[inline]
    pub fn is_full(&self) -> bool {
        self.entries.len() >= self.capacity
    }

    #[inline]
    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    #[inline]
    pub fn current_tick(&self) -> u64 {
        self.tick
    }

    #[inline]
    pub fn contains_key(&self, key: &K) -> bool {
        self.entries.binary_search_by(|e| e.key.cmp(key)).is_ok()
    }

    #[inline]
    pub fn peek(&self, key: &K) -> Option<&V> {
        self.entries
            .binary_search_by(|e| e.key.cmp(key))
            .ok()
            .map(|idx| &self.entries[idx].value)
    }

    pub fn get(&mut self, key: &K) -> Option<&V> {
        let idx = self.entries.binary_search_by(|e| e.key.cmp(key)).ok()?;
        let t = self.next_tick();
        self.entries[idx].last_used = t;
        Some(&self.entries[idx].value)
    }

    pub fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        let idx = self.entries.binary_search_by(|e| e.key.cmp(key)).ok()?;
        let t = self.next_tick();
        self.entries[idx].last_used = t;
        Some(&mut self.entries[idx].value)
    }

    pub fn lru_key(&self) -> Option<&K> {
        self.lru_index().map(|idx| &self.entries[idx].key)
    }

    #[inline]
    pub fn would_drop_on_insert(&self, key: &K) -> bool {
        self.capacity == 0 || self.entries.len() >= self.capacity || self.contains_key(key)
    }

    pub fn insert(&mut self, key: K, value: V) -> Option<(K, V)> {
        let (_, evicted) = self.insert_inner(key, value);
        evicted
    }

    pub fn insert_with_sync<E, F>(
        &mut self,
        key: K,
        value: V,
        sync_before_drop: F,
    ) -> Result<bool, E>
    where
        F: FnOnce() -> Result<(), E>,
    {
        let (_, dropped) = self.insert_with_sync_inner(key, value, sync_before_drop)?;
        Ok(dropped)
    }

    pub fn insert_with_sync_ref<E, F>(
        &mut self,
        key: K,
        value: V,
        sync_before_drop: F,
    ) -> Result<Option<&V>, E>
    where
        F: FnOnce() -> Result<(), E>,
    {
        let (idx_opt, _) = self.insert_with_sync_inner(key, value, sync_before_drop)?;
        Ok(idx_opt.map(|idx| &self.entries[idx].value))
    }

    pub fn remove(&mut self, key: &K) -> Option<(K, V)> {
        let idx = self.entries.binary_search_by(|e| e.key.cmp(key)).ok()?;
        let removed = self.entries.remove(idx);
        Some((removed.key, removed.value))
    }

    pub fn remove_with_sync<E, F>(&mut self, key: &K, sync_before_drop: F) -> Result<bool, E>
    where
        F: FnOnce() -> Result<(), E>,
    {
        let Ok(idx) = self.entries.binary_search_by(|e| e.key.cmp(key)) else {
            return Ok(false);
        };
        sync_before_drop()?;
        let removed = self.entries.remove(idx);
        drop(removed);
        Ok(true)
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn drain_all(&mut self) -> Vec<(K, V)> {
        self.entries.drain(..).map(|e| (e.key, e.value)).collect()
    }

    pub fn clear_with_sync<E, F>(&mut self, sync_before_drop: F) -> Result<usize, E>
    where
        F: FnOnce() -> Result<(), E>,
    {
        sync_before_drop()?;
        let count = self.entries.len();
        self.entries.clear();
        Ok(count)
    }

    fn insert_with_sync_inner<E, F>(
        &mut self,
        key: K,
        value: V,
        sync_before_drop: F,
    ) -> Result<(Option<usize>, bool), E>
    where
        F: FnOnce() -> Result<(), E>,
    {
        if self.would_drop_on_insert(&key) {
            sync_before_drop()?;
        }
        let (idx_opt, evicted) = self.insert_inner(key, value);
        let dropped = evicted.is_some();
        drop(evicted);
        Ok((idx_opt, dropped))
    }

    fn insert_inner(&mut self, key: K, value: V) -> (Option<usize>, Option<(K, V)>) {
        if self.capacity == 0 {
            return (None, Some((key, value)));
        }
        match self.entries.binary_search_by(|e| e.key.cmp(&key)) {
            Ok(idx) => {
                let t = self.next_tick();
                self.entries[idx].last_used = t;
                let prev = core::mem::replace(&mut self.entries[idx].value, value);
                (Some(idx), Some((key, prev)))
            }
            Err(insert_pos) => {
                if self.entries.len() >= self.capacity {
                    if let Some(victim_idx) = self.lru_index() {
                        let victim = self.entries.remove(victim_idx);
                        self.evictions = self.evictions.saturating_add(1);
                        let adj_pos = if insert_pos > victim_idx {
                            insert_pos - 1
                        } else {
                            insert_pos
                        };
                        let t = self.next_tick();
                        self.entries.insert(
                            adj_pos,
                            LruEntry {
                                key,
                                value,
                                last_used: t,
                            },
                        );
                        (Some(adj_pos), Some((victim.key, victim.value)))
                    } else {
                        (None, Some((key, value)))
                    }
                } else {
                    let t = self.next_tick();
                    self.entries.insert(
                        insert_pos,
                        LruEntry {
                            key,
                            value,
                            last_used: t,
                        },
                    );
                    (Some(insert_pos), None)
                }
            }
        }
    }

    fn lru_index(&self) -> Option<usize> {
        let mut best_idx: Option<usize> = None;
        let mut best_tick = u64::MAX;
        for (idx, entry) in self.entries.iter().enumerate() {
            if best_idx.is_none() || entry.last_used < best_tick {
                best_tick = entry.last_used;
                best_idx = Some(idx);
            }
        }
        best_idx
    }

    fn next_tick(&mut self) -> u64 {
        if self.tick == u64::MAX {
            self.compact_ticks();
        }
        self.tick += 1;
        self.tick
    }

    fn compact_ticks(&mut self) {
        let mut order: Vec<(usize, u64)> = self
            .entries
            .iter()
            .enumerate()
            .map(|(i, e)| (i, e.last_used))
            .collect();
        order.sort_by_key(|&(_, t)| t);
        for (rank, (idx, _)) in order.into_iter().enumerate() {
            self.entries[idx].last_used = (rank + 1) as u64;
        }
        self.tick = self.entries.len() as u64;
    }
}

pub struct LruGraphCache<K: Ord, V = CudaGraphExec> {
    core: LruCacheCore<K, V>,
}

impl<K: Ord, V> Default for LruGraphCache<K, V> {
    fn default() -> Self {
        Self::new(DEFAULT_GRAPH_CACHE_CAPACITY)
    }
}

impl<K: Ord, V> LruGraphCache<K, V> {
    pub fn new(capacity: usize) -> Self {
        Self {
            core: LruCacheCore::new(capacity),
        }
    }

    pub fn with_default_capacity() -> Self {
        Self::new(DEFAULT_GRAPH_CACHE_CAPACITY)
    }

    #[inline]
    pub fn get(&mut self, key: &K) -> Option<&V> {
        self.core.get(key)
    }

    #[inline]
    pub fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        self.core.get_mut(key)
    }

    #[inline]
    pub fn peek(&self, key: &K) -> Option<&V> {
        self.core.peek(key)
    }

    #[inline]
    pub fn contains_key(&self, key: &K) -> bool {
        self.core.contains_key(key)
    }

    pub fn insert_synced(&mut self, key: K, exec: V, stream: &CudaStream) -> Result<(), String> {
        self.core
            .insert_with_sync(key, exec, || stream.synchronize())
            .map(|_| ())
    }

    pub fn remove_synced(&mut self, key: &K, stream: &CudaStream) -> Result<bool, String> {
        self.core.remove_with_sync(key, || stream.synchronize())
    }

    pub fn clear_synced(&mut self, stream: &CudaStream) -> Result<(), String> {
        self.core
            .clear_with_sync(|| stream.synchronize())
            .map(|_| ())
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.core.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.core.is_empty()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.core.capacity()
    }

    #[inline]
    pub fn evictions(&self) -> u64 {
        self.core.evictions()
    }

    #[inline]
    pub fn core(&self) -> &LruCacheCore<K, V> {
        &self.core
    }
}

impl<K: Ord> LruGraphCache<K, CudaGraphExec> {
    pub fn capture_and_run<F>(
        &mut self,
        key: K,
        stream: &CudaStream,
        mut record_fn: F,
    ) -> Result<(), String>
    where
        F: FnMut(&CudaStream) -> Result<(), String>,
    {
        if !self.core.is_enabled() {
            return record_fn(stream);
        }
        if let Some(exec) = self.core.get(&key) {
            return exec.launch(stream);
        }
        let exec = stream.capture_graph(|s| record_fn(s))?;
        let Some(stored) = self
            .core
            .insert_with_sync_ref(key, exec, || stream.synchronize())?
        else {
            return Err("LruGraphCache failed to retain captured graph".to_string());
        };
        stored.launch(stream)
    }
}
