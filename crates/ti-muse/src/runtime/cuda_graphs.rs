use ti_cuda::{CudaGraphExec, CudaStream, LruGraphCache};

pub const DEFAULT_MUSE_GRAPH_CACHE_CAP: usize = 256;
pub const MUSE_GRAPH_MULTI_SLOT_TAG: u16 = u16::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MuseGraphKey {
    TargetDecode {
        slot: u16,
        m: u16,
        kv_bucket: u16,
        tap_dflash2: u8,
        topk_mode: u8,
        lora_active: u8,
    },
    TargetMultiSlot {
        m: u16,
        active_mask: u16,
        topk_mode: u8,
        lora_active: u8,
    },
    DFlash2Inject {
        slot: u16,
        m: u16,
    },
    DFlash2Draft {
        slot: u16,
        block_size: u16,
    },
}

pub struct MuseDecodeGraphs {
    enabled: bool,
    cache: LruGraphCache<MuseGraphKey, CudaGraphExec>,
}

impl MuseDecodeGraphs {
    pub fn new(enabled: bool) -> Self {
        let cap = if enabled {
            DEFAULT_MUSE_GRAPH_CACHE_CAP
        } else {
            0
        };
        Self {
            enabled,
            cache: LruGraphCache::new(cap),
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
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
    pub fn evictions(&self) -> u64 {
        self.cache.evictions()
    }

    pub fn run_or_capture<F>(
        &mut self,
        key: MuseGraphKey,
        stream: &CudaStream,
        record_fn: F,
    ) -> Result<(), String>
    where
        F: FnMut(&CudaStream) -> Result<(), String>,
    {
        if !self.enabled {
            let mut f = record_fn;
            return f(stream);
        }
        self.cache.capture_and_run(key, stream, record_fn)
    }

    pub fn invalidate(&mut self, stream: &CudaStream) -> Result<(), String> {
        self.cache.clear_synced(stream)
    }
}
