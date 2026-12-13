use ti_cuda::{CudaGraphExec, CudaStream, LruGraphCache, DEFAULT_GRAPH_CACHE_CAPACITY};

pub const DEFAULT_DECODE_GRAPH_CAP: usize = DEFAULT_GRAPH_CACHE_CAPACITY;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct DecodeGraphKey {
    pub slot_id: usize,
    pub layer: usize,
    pub phase: u8,
    pub batch_m: usize,
}

pub const PHASE_GDN_AND_ROUTE: u8 = 1;
pub const PHASE_OUTPUT_HEAD: u8 = 2;
pub const PHASE_FULL_RESIDENT_STEP: u8 = 3;
pub const PHASE_QSA_PRE: u8 = 4;
pub const PHASE_QSA_POST: u8 = 5;
pub const PHASE_SHEXP: u8 = 6;
pub const PHASE_WHOLE_TOKEN_DOORBELL: u8 = 7;
pub const PHASE_FULL_RESIDENT_VERIFY: u8 = 8;
pub const PHASE_MTP_DRAFT: u8 = 9;
pub const PHASE_WHOLE_TOKEN_DOORBELL_MT: u8 = 10;
pub const PHASE_DFLASH2_DRAFT: u8 = 11;
pub const PHASE_SPEC_GDN_REPLAY: u8 = 12;
pub const PHASE_BATCH_SEGS_DOORBELL: u8 = 13;
pub const PHASE_BATCH_SEGS_FULL_RES: u8 = 14;
pub const PHASE_FULL_RESIDENT_SEED_ARGMAX_R0: u8 = 15;
pub const PHASE_FULL_RESIDENT_CONTINUE_R0: u8 = 16;
pub const PHASE_FULL_RESIDENT_CONTINUE_R1: u8 = 17;
pub const PHASE_FLAG_SPEC_REPLAY: u8 = 0x40;
pub const PHASE_FLAG_DFLASH2_TAPS: u8 = 0x80;

pub struct DecodeGraphs {
    cache: LruGraphCache<DecodeGraphKey>,
}

impl Default for DecodeGraphs {
    fn default() -> Self {
        Self::new()
    }
}

impl DecodeGraphs {
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_DECODE_GRAPH_CAP)
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            cache: LruGraphCache::new(capacity),
        }
    }

    #[inline]
    pub fn get(&mut self, key: &DecodeGraphKey) -> Option<&CudaGraphExec> {
        self.cache.get(key)
    }

    #[inline]
    pub fn peek(&self, key: &DecodeGraphKey) -> Option<&CudaGraphExec> {
        self.cache.peek(key)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.cache.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.cache.is_empty()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.cache.capacity()
    }

    #[inline]
    pub fn evictions(&self) -> u64 {
        self.cache.evictions()
    }

    pub fn insert_synced(
        &mut self,
        key: DecodeGraphKey,
        exec: CudaGraphExec,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.cache.insert_synced(key, exec, stream)
    }

    pub fn insert_synced_and_launch(
        &mut self,
        key: DecodeGraphKey,
        exec: CudaGraphExec,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if self.cache.capacity() == 0 {
            exec.launch(stream)?;
            return stream.synchronize();
        }
        self.cache.insert_synced(key, exec, stream)?;
        let stored = self
            .cache
            .peek(&key)
            .ok_or_else(|| "DecodeGraphs missing freshly inserted graph".to_string())?;
        stored.launch(stream)
    }

    pub fn clear_synced(&mut self, stream: &CudaStream) -> Result<(), String> {
        self.cache.clear_synced(stream)
    }

    pub fn capture_and_run<F>(
        &mut self,
        key: DecodeGraphKey,
        stream: &CudaStream,
        record_fn: F,
    ) -> Result<(), String>
    where
        F: FnMut(&CudaStream) -> Result<(), String>,
    {
        self.cache.capture_and_run(key, stream, record_fn)
    }
}
