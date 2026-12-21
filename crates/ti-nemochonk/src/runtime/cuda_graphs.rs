use ti_cuda::{CudaGraphExec, CudaStream, LruGraphCache};

use super::hybrid_graph::{WholeStepGraphKey, DEFAULT_WHOLE_STEP_GRAPH_CACHE_CAP};

pub const DEFAULT_NEMOCHONK_GRAPH_CACHE_CAP: usize = 1024;
pub const GRAPH_MULTI_SLOT_TAG: u16 = u16::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum GraphSegmentKey {
    TrunkPreRoute { layer_idx: u16, m: u16, cache_prior: u8 },
    GdpMixerAndFfn { slot: u16, layer_idx: u16, m: u16, snap_cnt: u16, lora_active: u8 },
    MqaPreAttn { layer_idx: u16, m: u16 },
    MqaPostAndFfn { layer_idx: u16, m: u16, lora_active: u8 },
    MoeCombineWrite { layer_idx: u16, m: u16, has_cpu_miss: u8, lora_active: u8 },
    Head { m: u16, n_logits: u16 },
    MtpPreRoute { step_from_prev_h: u8 },
    MtpQkv,
    MtpPostAndShexp,
    MtpCombineHead { compute_logits: u8, has_cpu_miss: u8 },
}

pub struct NemoChonkDecodeGraphs {
    enabled: bool,
    cache: LruGraphCache<GraphSegmentKey, CudaGraphExec>,
    whole_cache: LruGraphCache<WholeStepGraphKey, CudaGraphExec>,
}

impl NemoChonkDecodeGraphs {
    pub fn new(enabled: bool) -> Self {
        let cap = if enabled {
            DEFAULT_NEMOCHONK_GRAPH_CACHE_CAP
        } else {
            0
        };
        let whole_cap = if enabled {
            DEFAULT_WHOLE_STEP_GRAPH_CACHE_CAP
        } else {
            0
        };
        Self {
            enabled,
            cache: LruGraphCache::new(cap),
            whole_cache: LruGraphCache::new(whole_cap),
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

    #[inline]
    pub fn whole_len(&self) -> usize {
        self.whole_cache.len()
    }

    #[inline]
    pub fn whole_evictions(&self) -> u64 {
        self.whole_cache.evictions()
    }

    pub fn run_or_capture<F>(
        &mut self,
        key: GraphSegmentKey,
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

    pub fn run_or_capture_whole<F>(
        &mut self,
        key: WholeStepGraphKey,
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
        self.whole_cache.capture_and_run(key, stream, record_fn)
    }

    pub fn invalidate(&mut self, stream: &CudaStream) -> Result<(), String> {
        self.cache.clear_synced(stream)?;
        self.whole_cache.clear_synced(stream)
    }
}
