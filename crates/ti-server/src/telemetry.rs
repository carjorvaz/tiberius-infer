use std::fmt::Write as _;
use std::sync::atomic::{fence, AtomicU64, AtomicUsize, Ordering};

use ti_dsv41::runtime::Dsv41PhaseTelemetry;
use ti_hy4::gguf::Hy4GgufRuntime;
use ti_hy4::gpu_runtime::Hy4PhaseTelemetry;
use ti_hy4::Hy4GpuRuntime;
use ti_sched::MockModelRunner;

const MAX_SNAPSHOT_RETRIES: usize = 64;
const SNAPSHOT_SPIN_RETRIES: usize = 8;

#[inline]
pub fn sanitize_ratio(v: f64) -> f64 {
    if v.is_finite() && v >= 0.0 {
        v
    } else {
        0.0
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EngineKind {
    #[default]
    Mock,
    Hy4,
    Dsv41,
    Qwen4,
    Glm53,
    NemoChonk,
    Muse,
    Inkling2,
}

impl EngineKind {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mock => "mock",
            Self::Hy4 => "hy4",
            Self::Dsv41 => "dsv41",
            Self::Qwen4 => "qwen4",
            Self::Glm53 => "glm53",
            Self::NemoChonk => "nemochonk",
            Self::Muse => "muse",
            Self::Inkling2 => "inkling2",
        }
    }

    #[inline]
    pub const fn as_u64(self) -> u64 {
        match self {
            Self::Mock => 0,
            Self::Hy4 => 1,
            Self::Dsv41 => 2,
            Self::Qwen4 => 3,
            Self::Glm53 => 4,
            Self::NemoChonk => 5,
            Self::Muse => 6,
            Self::Inkling2 => 7,
        }
    }

    #[inline]
    pub const fn from_u64(v: u64) -> Self {
        match v {
            1 => Self::Hy4,
            2 => Self::Dsv41,
            3 => Self::Qwen4,
            4 => Self::Glm53,
            5 => Self::NemoChonk,
            6 => Self::Muse,
            7 => Self::Inkling2,
            _ => Self::Mock,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PhaseTelemetryData {
    pub engine: EngineKind,
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub steps: u64,
    pub gpu_trunk_us: u64,
    pub cpu_moe_us: u64,
    pub pcie_dma_us: u64,
    pub kv_attn_us: u64,
    pub engram_us: u64,
    pub spec_draft_us: u64,
    pub spec_verify_us: u64,
    pub dfly2_us: u64,
    pub other_us: u64,
    pub vcache_hits: u64,
    pub vcache_misses: u64,
    pub vram_bytes_moved: u64,
    pub ddr4_bytes_moved: u64,
    pub pcie_bytes_moved: u64,
    pub optane_dax_bytes_moved: u64,
    pub r4_hits: u64,
    pub r4_misses: u64,
    pub r4_cold_bypasses: u64,
    pub r4_evictions: u64,
    pub vcache_hit_ratio: f64,
    pub r4_hit_ratio: f64,
    pub gddr6_roofline_util: f64,
    pub ddr4_roofline_util: f64,
    pub pcie_roofline_util: f64,
    pub optane_dax_roofline_util: f64,
}

impl PhaseTelemetryData {
    #[inline]
    pub fn from_hy4(t: Hy4PhaseTelemetry) -> Self {
        Self {
            engine: EngineKind::Hy4,
            prefill_tokens: t.prefill_tokens,
            decode_tokens: t.decode_tokens,
            steps: t.steps,
            gpu_trunk_us: t.gpu_trunk_us,
            cpu_moe_us: t.cpu_moe_us,
            pcie_dma_us: t.pcie_dma_us,
            kv_attn_us: t.kv_attn_us,
            engram_us: t.engram_us,
            spec_draft_us: 0,
            spec_verify_us: 0,
            dfly2_us: t.dfly2_us,
            other_us: t.other_us,
            vcache_hits: t.vcache_hits,
            vcache_misses: t.vcache_misses,
            vram_bytes_moved: t.vram_bytes_moved,
            ddr4_bytes_moved: t.ddr4_bytes_moved,
            pcie_bytes_moved: t.pcie_bytes_moved,
            optane_dax_bytes_moved: 0,
            r4_hits: 0,
            r4_misses: 0,
            r4_cold_bypasses: 0,
            r4_evictions: 0,
            vcache_hit_ratio: sanitize_ratio(t.vcache_hit_ratio()),
            r4_hit_ratio: 0.0,
            gddr6_roofline_util: sanitize_ratio(t.gddr6_roofline_util()),
            ddr4_roofline_util: sanitize_ratio(t.ddr4_roofline_util()),
            pcie_roofline_util: sanitize_ratio(t.pcie_roofline_util()),
            optane_dax_roofline_util: 0.0,
        }
    }

    #[inline]
    pub fn from_dsv41(t: Dsv41PhaseTelemetry) -> Self {
        Self {
            engine: EngineKind::Dsv41,
            prefill_tokens: t.prefill_tokens,
            decode_tokens: t.decode_tokens,
            steps: t.steps,
            gpu_trunk_us: t.gpu_trunk_us,
            cpu_moe_us: t.cpu_moe_us,
            pcie_dma_us: t.pcie_dma_us,
            kv_attn_us: t.kv_attn_us,
            engram_us: t.engram_us,
            spec_draft_us: t.spec_draft_us,
            spec_verify_us: t.spec_verify_us,
            dfly2_us: 0,
            other_us: t.other_us,
            vcache_hits: t.vcache_hits,
            vcache_misses: t.vcache_misses,
            vram_bytes_moved: t.vram_bytes_moved,
            ddr4_bytes_moved: t.ddr4_bytes_moved,
            pcie_bytes_moved: t.pcie_bytes_moved,
            optane_dax_bytes_moved: t.optane_dax_bytes_moved,
            r4_hits: t.r4_hits,
            r4_misses: t.r4_misses,
            r4_cold_bypasses: t.r4_cold_bypasses,
            r4_evictions: t.r4_evictions,
            vcache_hit_ratio: sanitize_ratio(t.vcache_hit_ratio()),
            r4_hit_ratio: sanitize_ratio(t.r4_hit_ratio()),
            gddr6_roofline_util: sanitize_ratio(t.gddr6_roofline_util()),
            ddr4_roofline_util: sanitize_ratio(t.ddr4_roofline_util()),
            pcie_roofline_util: sanitize_ratio(t.pcie_roofline_util()),
            optane_dax_roofline_util: sanitize_ratio(t.optane_dax_roofline_util()),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ComponentDetailData {
    pub valid: bool,
    pub gdp_us: u64,
    pub attn_dsa_us: u64,
    pub gpu_moe_us: u64,
    pub overlap_saved_us: u64,
    pub wdown_skipped_cols: u64,
    pub wdown_total_cols: u64,
    pub startup_ms: u64,
    pub vcache_promotes: u64,
}

pub trait PhaseMetricsSnapshot {
    fn engine_kind(&self) -> EngineKind {
        EngineKind::Mock
    }

    fn phase_metrics_snapshot(&self) -> PhaseTelemetryData {
        PhaseTelemetryData {
            engine: self.engine_kind(),
            ..PhaseTelemetryData::default()
        }
    }

    fn component_detail_snapshot(&self) -> Option<ComponentDetailData> {
        None
    }
}

impl PhaseMetricsSnapshot for MockModelRunner {}

impl PhaseMetricsSnapshot for Hy4GpuRuntime {
    fn engine_kind(&self) -> EngineKind {
        EngineKind::Hy4
    }

    fn phase_metrics_snapshot(&self) -> PhaseTelemetryData {
        PhaseTelemetryData::from_hy4(self.phase_telemetry())
    }
}

impl PhaseMetricsSnapshot for Hy4GgufRuntime {
    fn engine_kind(&self) -> EngineKind {
        EngineKind::Hy4
    }

    fn phase_metrics_snapshot(&self) -> PhaseTelemetryData {
        PhaseTelemetryData::from_hy4(self.phase_telemetry())
    }
}

struct PhaseTelemetrySlot {
    seq: AtomicU64,
    engine: AtomicU64,
    prefill_tokens: AtomicU64,
    decode_tokens: AtomicU64,
    steps: AtomicU64,
    gpu_trunk_us: AtomicU64,
    cpu_moe_us: AtomicU64,
    pcie_dma_us: AtomicU64,
    kv_attn_us: AtomicU64,
    engram_us: AtomicU64,
    spec_draft_us: AtomicU64,
    spec_verify_us: AtomicU64,
    dfly2_us: AtomicU64,
    other_us: AtomicU64,
    vcache_hits: AtomicU64,
    vcache_misses: AtomicU64,
    vram_bytes_moved: AtomicU64,
    ddr4_bytes_moved: AtomicU64,
    pcie_bytes_moved: AtomicU64,
    optane_dax_bytes_moved: AtomicU64,
    r4_hits: AtomicU64,
    r4_misses: AtomicU64,
    r4_cold_bypasses: AtomicU64,
    r4_evictions: AtomicU64,
    vcache_hit_ratio_bits: AtomicU64,
    r4_hit_ratio_bits: AtomicU64,
    gddr6_roofline_util_bits: AtomicU64,
    ddr4_roofline_util_bits: AtomicU64,
    pcie_roofline_util_bits: AtomicU64,
    optane_dax_roofline_util_bits: AtomicU64,
    detail_valid: AtomicU64,
    detail_gdp_us: AtomicU64,
    detail_attn_dsa_us: AtomicU64,
    detail_gpu_moe_us: AtomicU64,
    detail_overlap_saved_us: AtomicU64,
    detail_wdown_skipped_cols: AtomicU64,
    detail_wdown_total_cols: AtomicU64,
    detail_startup_ms: AtomicU64,
    detail_vcache_promotes: AtomicU64,
}

impl PhaseTelemetrySlot {
    fn new(engine: EngineKind) -> Self {
        let zero_bits = 0.0f64.to_bits();
        Self {
            seq: AtomicU64::new(0),
            engine: AtomicU64::new(engine.as_u64()),
            prefill_tokens: AtomicU64::new(0),
            decode_tokens: AtomicU64::new(0),
            steps: AtomicU64::new(0),
            gpu_trunk_us: AtomicU64::new(0),
            cpu_moe_us: AtomicU64::new(0),
            pcie_dma_us: AtomicU64::new(0),
            kv_attn_us: AtomicU64::new(0),
            engram_us: AtomicU64::new(0),
            spec_draft_us: AtomicU64::new(0),
            spec_verify_us: AtomicU64::new(0),
            dfly2_us: AtomicU64::new(0),
            other_us: AtomicU64::new(0),
            vcache_hits: AtomicU64::new(0),
            vcache_misses: AtomicU64::new(0),
            vram_bytes_moved: AtomicU64::new(0),
            ddr4_bytes_moved: AtomicU64::new(0),
            pcie_bytes_moved: AtomicU64::new(0),
            optane_dax_bytes_moved: AtomicU64::new(0),
            r4_hits: AtomicU64::new(0),
            r4_misses: AtomicU64::new(0),
            r4_cold_bypasses: AtomicU64::new(0),
            r4_evictions: AtomicU64::new(0),
            vcache_hit_ratio_bits: AtomicU64::new(zero_bits),
            r4_hit_ratio_bits: AtomicU64::new(zero_bits),
            gddr6_roofline_util_bits: AtomicU64::new(zero_bits),
            ddr4_roofline_util_bits: AtomicU64::new(zero_bits),
            pcie_roofline_util_bits: AtomicU64::new(zero_bits),
            optane_dax_roofline_util_bits: AtomicU64::new(zero_bits),
            detail_valid: AtomicU64::new(0),
            detail_gdp_us: AtomicU64::new(0),
            detail_attn_dsa_us: AtomicU64::new(0),
            detail_gpu_moe_us: AtomicU64::new(0),
            detail_overlap_saved_us: AtomicU64::new(0),
            detail_wdown_skipped_cols: AtomicU64::new(0),
            detail_wdown_total_cols: AtomicU64::new(0),
            detail_startup_ms: AtomicU64::new(0),
            detail_vcache_promotes: AtomicU64::new(0),
        }
    }

    fn write(&self, snap: &PhaseTelemetryData, detail: Option<&ComponentDetailData>) {
        self.seq.fetch_add(1, Ordering::Release);
        fence(Ordering::Release);
        self.engine.store(snap.engine.as_u64(), Ordering::Relaxed);
        self.prefill_tokens
            .store(snap.prefill_tokens, Ordering::Relaxed);
        self.decode_tokens
            .store(snap.decode_tokens, Ordering::Relaxed);
        self.steps.store(snap.steps, Ordering::Relaxed);
        self.gpu_trunk_us.store(snap.gpu_trunk_us, Ordering::Relaxed);
        self.cpu_moe_us.store(snap.cpu_moe_us, Ordering::Relaxed);
        self.pcie_dma_us.store(snap.pcie_dma_us, Ordering::Relaxed);
        self.kv_attn_us.store(snap.kv_attn_us, Ordering::Relaxed);
        self.engram_us.store(snap.engram_us, Ordering::Relaxed);
        self.spec_draft_us
            .store(snap.spec_draft_us, Ordering::Relaxed);
        self.spec_verify_us
            .store(snap.spec_verify_us, Ordering::Relaxed);
        self.dfly2_us.store(snap.dfly2_us, Ordering::Relaxed);
        self.other_us.store(snap.other_us, Ordering::Relaxed);
        self.vcache_hits.store(snap.vcache_hits, Ordering::Relaxed);
        self.vcache_misses
            .store(snap.vcache_misses, Ordering::Relaxed);
        self.vram_bytes_moved
            .store(snap.vram_bytes_moved, Ordering::Relaxed);
        self.ddr4_bytes_moved
            .store(snap.ddr4_bytes_moved, Ordering::Relaxed);
        self.pcie_bytes_moved
            .store(snap.pcie_bytes_moved, Ordering::Relaxed);
        self.optane_dax_bytes_moved
            .store(snap.optane_dax_bytes_moved, Ordering::Relaxed);
        self.r4_hits.store(snap.r4_hits, Ordering::Relaxed);
        self.r4_misses.store(snap.r4_misses, Ordering::Relaxed);
        self.r4_cold_bypasses
            .store(snap.r4_cold_bypasses, Ordering::Relaxed);
        self.r4_evictions
            .store(snap.r4_evictions, Ordering::Relaxed);
        self.vcache_hit_ratio_bits.store(
            sanitize_ratio(snap.vcache_hit_ratio).to_bits(),
            Ordering::Relaxed,
        );
        self.r4_hit_ratio_bits.store(
            sanitize_ratio(snap.r4_hit_ratio).to_bits(),
            Ordering::Relaxed,
        );
        self.gddr6_roofline_util_bits.store(
            sanitize_ratio(snap.gddr6_roofline_util).to_bits(),
            Ordering::Relaxed,
        );
        self.ddr4_roofline_util_bits.store(
            sanitize_ratio(snap.ddr4_roofline_util).to_bits(),
            Ordering::Relaxed,
        );
        self.pcie_roofline_util_bits.store(
            sanitize_ratio(snap.pcie_roofline_util).to_bits(),
            Ordering::Relaxed,
        );
        self.optane_dax_roofline_util_bits.store(
            sanitize_ratio(snap.optane_dax_roofline_util).to_bits(),
            Ordering::Relaxed,
        );
        if let Some(d) = detail {
            self.detail_valid.store(u64::from(d.valid), Ordering::Relaxed);
            self.detail_gdp_us.store(d.gdp_us, Ordering::Relaxed);
            self.detail_attn_dsa_us
                .store(d.attn_dsa_us, Ordering::Relaxed);
            self.detail_gpu_moe_us
                .store(d.gpu_moe_us, Ordering::Relaxed);
            self.detail_overlap_saved_us
                .store(d.overlap_saved_us, Ordering::Relaxed);
            self.detail_wdown_skipped_cols
                .store(d.wdown_skipped_cols, Ordering::Relaxed);
            self.detail_wdown_total_cols
                .store(d.wdown_total_cols, Ordering::Relaxed);
            self.detail_startup_ms
                .store(d.startup_ms, Ordering::Relaxed);
            self.detail_vcache_promotes
                .store(d.vcache_promotes, Ordering::Relaxed);
        } else {
            self.detail_valid.store(0, Ordering::Relaxed);
        }
        fence(Ordering::Release);
        self.seq.fetch_add(1, Ordering::Release);
    }

    fn load_detail_raw(&self) -> Option<ComponentDetailData> {
        if self.detail_valid.load(Ordering::Relaxed) == 0 {
            return None;
        }
        Some(ComponentDetailData {
            valid: true,
            gdp_us: self.detail_gdp_us.load(Ordering::Relaxed),
            attn_dsa_us: self.detail_attn_dsa_us.load(Ordering::Relaxed),
            gpu_moe_us: self.detail_gpu_moe_us.load(Ordering::Relaxed),
            overlap_saved_us: self.detail_overlap_saved_us.load(Ordering::Relaxed),
            wdown_skipped_cols: self.detail_wdown_skipped_cols.load(Ordering::Relaxed),
            wdown_total_cols: self.detail_wdown_total_cols.load(Ordering::Relaxed),
            startup_ms: self.detail_startup_ms.load(Ordering::Relaxed),
            vcache_promotes: self.detail_vcache_promotes.load(Ordering::Relaxed),
        })
    }

    fn load_raw(&self) -> PhaseTelemetryData {
        PhaseTelemetryData {
            engine: EngineKind::from_u64(self.engine.load(Ordering::Relaxed)),
            prefill_tokens: self.prefill_tokens.load(Ordering::Relaxed),
            decode_tokens: self.decode_tokens.load(Ordering::Relaxed),
            steps: self.steps.load(Ordering::Relaxed),
            gpu_trunk_us: self.gpu_trunk_us.load(Ordering::Relaxed),
            cpu_moe_us: self.cpu_moe_us.load(Ordering::Relaxed),
            pcie_dma_us: self.pcie_dma_us.load(Ordering::Relaxed),
            kv_attn_us: self.kv_attn_us.load(Ordering::Relaxed),
            engram_us: self.engram_us.load(Ordering::Relaxed),
            spec_draft_us: self.spec_draft_us.load(Ordering::Relaxed),
            spec_verify_us: self.spec_verify_us.load(Ordering::Relaxed),
            dfly2_us: self.dfly2_us.load(Ordering::Relaxed),
            other_us: self.other_us.load(Ordering::Relaxed),
            vcache_hits: self.vcache_hits.load(Ordering::Relaxed),
            vcache_misses: self.vcache_misses.load(Ordering::Relaxed),
            vram_bytes_moved: self.vram_bytes_moved.load(Ordering::Relaxed),
            ddr4_bytes_moved: self.ddr4_bytes_moved.load(Ordering::Relaxed),
            pcie_bytes_moved: self.pcie_bytes_moved.load(Ordering::Relaxed),
            optane_dax_bytes_moved: self.optane_dax_bytes_moved.load(Ordering::Relaxed),
            r4_hits: self.r4_hits.load(Ordering::Relaxed),
            r4_misses: self.r4_misses.load(Ordering::Relaxed),
            r4_cold_bypasses: self.r4_cold_bypasses.load(Ordering::Relaxed),
            r4_evictions: self.r4_evictions.load(Ordering::Relaxed),
            vcache_hit_ratio: sanitize_ratio(f64::from_bits(
                self.vcache_hit_ratio_bits.load(Ordering::Relaxed),
            )),
            r4_hit_ratio: sanitize_ratio(f64::from_bits(
                self.r4_hit_ratio_bits.load(Ordering::Relaxed),
            )),
            gddr6_roofline_util: sanitize_ratio(f64::from_bits(
                self.gddr6_roofline_util_bits.load(Ordering::Relaxed),
            )),
            ddr4_roofline_util: sanitize_ratio(f64::from_bits(
                self.ddr4_roofline_util_bits.load(Ordering::Relaxed),
            )),
            pcie_roofline_util: sanitize_ratio(f64::from_bits(
                self.pcie_roofline_util_bits.load(Ordering::Relaxed),
            )),
            optane_dax_roofline_util: sanitize_ratio(f64::from_bits(
                self.optane_dax_roofline_util_bits.load(Ordering::Relaxed),
            )),
        }
    }

    fn try_read_with_detail(&self) -> Option<(PhaseTelemetryData, Option<ComponentDetailData>)> {
        let s1 = self.seq.load(Ordering::Acquire);
        if (s1 & 1) != 0 {
            return None;
        }
        let snap = self.load_raw();
        let detail = self.load_detail_raw();
        fence(Ordering::Acquire);
        let s2 = self.seq.load(Ordering::Acquire);
        if s1 == s2 {
            Some((snap, detail))
        } else {
            None
        }
    }

    fn try_read(&self) -> Option<PhaseTelemetryData> {
        self.try_read_with_detail().map(|(snap, _)| snap)
    }
}

pub struct AtomicPhaseTelemetry {
    slots: [PhaseTelemetrySlot; 2],
    active: AtomicUsize,
    default_engine: EngineKind,
    read_contention_fallbacks: AtomicU64,
}

impl AtomicPhaseTelemetry {
    pub fn new(engine: EngineKind) -> Self {
        Self {
            slots: [
                PhaseTelemetrySlot::new(engine),
                PhaseTelemetrySlot::new(engine),
            ],
            active: AtomicUsize::new(0),
            default_engine: engine,
            read_contention_fallbacks: AtomicU64::new(0),
        }
    }

    pub fn publish(&self, snap: &PhaseTelemetryData) {
        self.publish_with_detail(snap, None);
    }

    pub fn publish_with_detail(
        &self,
        snap: &PhaseTelemetryData,
        detail: Option<&ComponentDetailData>,
    ) {
        let next = 1usize - (self.active.load(Ordering::Relaxed) & 1);
        self.slots[next].write(snap, detail);
        self.active.store(next, Ordering::Release);
    }

    pub fn load_with_detail(&self) -> (PhaseTelemetryData, Option<ComponentDetailData>) {
        for attempt in 0..MAX_SNAPSHOT_RETRIES {
            let idx = self.active.load(Ordering::Acquire) & 1;
            if let Some(pair) = self.slots[idx].try_read_with_detail() {
                return pair;
            }
            if attempt < SNAPSHOT_SPIN_RETRIES {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        self.read_contention_fallbacks
            .fetch_add(1, Ordering::Relaxed);
        (
            PhaseTelemetryData {
                engine: self.default_engine,
                ..PhaseTelemetryData::default()
            },
            None,
        )
    }

    pub fn try_load(&self) -> Option<PhaseTelemetryData> {
        for attempt in 0..MAX_SNAPSHOT_RETRIES {
            let idx = self.active.load(Ordering::Acquire) & 1;
            if let Some(snap) = self.slots[idx].try_read() {
                return Some(snap);
            }
            if attempt < SNAPSHOT_SPIN_RETRIES {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        None
    }

    pub fn load(&self) -> PhaseTelemetryData {
        if let Some(snap) = self.try_load() {
            return snap;
        }
        self.read_contention_fallbacks
            .fetch_add(1, Ordering::Relaxed);
        PhaseTelemetryData {
            engine: self.default_engine,
            ..PhaseTelemetryData::default()
        }
    }

    pub fn read_contention_fallbacks(&self) -> u64 {
        self.read_contention_fallbacks.load(Ordering::Relaxed)
    }
}

pub fn append_prometheus_roofline(
    out: &mut String,
    snap: &PhaseTelemetryData,
    actor_queue_depth: usize,
    actor_queue_capacity: usize,
    actor_rejected_total: u64,
) {
    let eng = snap.engine.as_str();
    let _ = writeln!(out, "# TYPE tiberius_infer_phase_us_total counter");
    let _ = writeln!(
        out,
        "tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"gpu_trunk\"}} {}",
        snap.gpu_trunk_us
    );
    let _ = writeln!(
        out,
        "tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"cpu_moe\"}} {}",
        snap.cpu_moe_us
    );
    let _ = writeln!(
        out,
        "tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"pcie_dma\"}} {}",
        snap.pcie_dma_us
    );
    let _ = writeln!(
        out,
        "tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"kv_attn\"}} {}",
        snap.kv_attn_us
    );
    let _ = writeln!(
        out,
        "tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"engram\"}} {}",
        snap.engram_us
    );
    match snap.engine {
        EngineKind::Hy4 => {
            let _ = writeln!(
                out,
                "tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"dfly2\"}} {}",
                snap.dfly2_us
            );
        }
        EngineKind::Dsv41
        | EngineKind::Qwen4
        | EngineKind::Glm53
        | EngineKind::NemoChonk
        | EngineKind::Muse
        | EngineKind::Inkling2 => {
            let _ = writeln!(
                out,
                "tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"spec_draft\"}} {}",
                snap.spec_draft_us
            );
            let _ = writeln!(
                out,
                "tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"spec_verify\"}} {}",
                snap.spec_verify_us
            );
        }
        EngineKind::Mock => {}
    }
    let _ = writeln!(
        out,
        "tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"other\"}} {}",
        snap.other_us
    );
    let _ = writeln!(out, "# TYPE tiberius_infer_vcache_hit_ratio gauge");
    let _ = writeln!(
        out,
        "tiberius_infer_vcache_hit_ratio{{engine=\"{eng}\"}} {:.6}",
        sanitize_ratio(snap.vcache_hit_ratio)
    );
    if matches!(
        snap.engine,
        EngineKind::Dsv41 | EngineKind::Qwen4 | EngineKind::Glm53 | EngineKind::NemoChonk
    ) {
        let _ = writeln!(out, "# TYPE tiberius_infer_r4_hit_ratio gauge");
        let _ = writeln!(
            out,
            "tiberius_infer_r4_hit_ratio{{engine=\"{eng}\"}} {:.6}",
            sanitize_ratio(snap.r4_hit_ratio)
        );
        let _ = writeln!(out, "# TYPE tiberius_infer_r4_events_total counter");
        let _ = writeln!(
            out,
            "tiberius_infer_r4_events_total{{engine=\"{eng}\",kind=\"hit\"}} {}",
            snap.r4_hits
        );
        let _ = writeln!(
            out,
            "tiberius_infer_r4_events_total{{engine=\"{eng}\",kind=\"miss\"}} {}",
            snap.r4_misses
        );
        let _ = writeln!(
            out,
            "tiberius_infer_r4_events_total{{engine=\"{eng}\",kind=\"cold_bypass\"}} {}",
            snap.r4_cold_bypasses
        );
        let _ = writeln!(
            out,
            "tiberius_infer_r4_events_total{{engine=\"{eng}\",kind=\"eviction\"}} {}",
            snap.r4_evictions
        );
    }
    let _ = writeln!(out, "# TYPE tiberius_infer_roofline_util_ratio gauge");
    let _ = writeln!(
        out,
        "tiberius_infer_roofline_util_ratio{{engine=\"{eng}\",resource=\"gddr6\"}} {:.6}",
        sanitize_ratio(snap.gddr6_roofline_util)
    );
    let _ = writeln!(
        out,
        "tiberius_infer_roofline_util_ratio{{engine=\"{eng}\",resource=\"ddr4\"}} {:.6}",
        sanitize_ratio(snap.ddr4_roofline_util)
    );
    let _ = writeln!(
        out,
        "tiberius_infer_roofline_util_ratio{{engine=\"{eng}\",resource=\"pcie\"}} {:.6}",
        sanitize_ratio(snap.pcie_roofline_util)
    );
    let _ = writeln!(
        out,
        "tiberius_infer_roofline_util_ratio{{engine=\"{eng}\",resource=\"optane_dax\"}} {:.6}",
        sanitize_ratio(snap.optane_dax_roofline_util)
    );
    let _ = writeln!(out, "# TYPE tiberius_infer_bytes_moved_total counter");
    let _ = writeln!(
        out,
        "tiberius_infer_bytes_moved_total{{engine=\"{eng}\",resource=\"gddr6\"}} {}",
        snap.vram_bytes_moved
    );
    let _ = writeln!(
        out,
        "tiberius_infer_bytes_moved_total{{engine=\"{eng}\",resource=\"ddr4\"}} {}",
        snap.ddr4_bytes_moved
    );
    let _ = writeln!(
        out,
        "tiberius_infer_bytes_moved_total{{engine=\"{eng}\",resource=\"pcie\"}} {}",
        snap.pcie_bytes_moved
    );
    let _ = writeln!(
        out,
        "tiberius_infer_bytes_moved_total{{engine=\"{eng}\",resource=\"optane_dax\"}} {}",
        snap.optane_dax_bytes_moved
    );
    let _ = writeln!(out, "# TYPE tiberius_infer_actor_queue_depth gauge");
    let _ = writeln!(out, "tiberius_infer_actor_queue_depth {actor_queue_depth}");
    let _ = writeln!(out, "# TYPE tiberius_infer_actor_queue_capacity gauge");
    let _ = writeln!(
        out,
        "tiberius_infer_actor_queue_capacity {actor_queue_capacity}"
    );
    let _ = writeln!(out, "# TYPE tiberius_infer_actor_rejected_total counter");
    let _ = writeln!(
        out,
        "tiberius_infer_actor_rejected_total {actor_rejected_total}"
    );
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ControlChannelStats {
    pub queue_depth: usize,
    pub queue_capacity: usize,
    pub commands_sent_total: u64,
    pub commands_drained_total: u64,
    pub commands_dropped_total: u64,
    pub cancels_requested_total: u64,
    pub cancels_applied_total: u64,
    pub disconnect_cancels_total: u64,
    pub snapshot_drains_total: u64,
}

pub fn append_prometheus_component_detail(
    out: &mut String,
    engine: EngineKind,
    detail: &ComponentDetailData,
) {
    if !detail.valid {
        return;
    }
    let eng = engine.as_str();
    if engine == EngineKind::Dsv41 {
        let _ = writeln!(out, "# TYPE tiberius_infer_component_us_total counter");
        let _ = writeln!(
            out,
            "tiberius_infer_component_us_total{{engine=\"{eng}\",component=\"prefill_gpu_trunk\"}} {}",
            detail.gdp_us
        );
        let _ = writeln!(
            out,
            "tiberius_infer_component_us_total{{engine=\"{eng}\",component=\"decode_gpu_trunk\"}} {}",
            detail.attn_dsa_us
        );
        let _ = writeln!(out, "# TYPE tiberius_infer_vcache_promotes_total counter");
        let _ = writeln!(
            out,
            "tiberius_infer_vcache_promotes_total{{engine=\"{eng}\"}} {}",
            detail.vcache_promotes
        );
        let _ = writeln!(out, "# TYPE tiberius_infer_pf20_d2d_promotes_total counter");
        let _ = writeln!(
            out,
            "tiberius_infer_pf20_d2d_promotes_total{{engine=\"{eng}\"}} {}",
            detail.wdown_skipped_cols
        );
        let _ = writeln!(out, "# TYPE tiberius_infer_ddio_mailbox_layers_total counter");
        let _ = writeln!(
            out,
            "tiberius_infer_ddio_mailbox_layers_total{{engine=\"{eng}\"}} {}",
            detail.wdown_total_cols
        );
        return;
    }
    if engine == EngineKind::Muse {
        let _ = writeln!(out, "# TYPE tiberius_infer_component_us_total counter");
        let _ = writeln!(
            out,
            "tiberius_infer_component_us_total{{engine=\"{eng}\",component=\"attn\"}} {}",
            detail.attn_dsa_us
        );
        let _ = writeln!(
            out,
            "tiberius_infer_component_us_total{{engine=\"{eng}\",component=\"ffn\"}} {}",
            detail.gpu_moe_us
        );
        let _ = writeln!(
            out,
            "tiberius_infer_component_us_total{{engine=\"{eng}\",component=\"head\"}} {}",
            detail.gdp_us
        );
        let _ = writeln!(out, "# TYPE tiberius_infer_startup_ms gauge");
        let _ = writeln!(
            out,
            "tiberius_infer_startup_ms{{engine=\"{eng}\"}} {}",
            detail.startup_ms
        );
        let _ = writeln!(out, "# TYPE tiberius_infer_cuda_graphs gauge");
        let _ = writeln!(
            out,
            "tiberius_infer_cuda_graphs{{engine=\"{eng}\"}} {}",
            detail.vcache_promotes
        );
        return;
    }
    let _ = writeln!(out, "# TYPE tiberius_infer_component_us_total counter");
    let _ = writeln!(
        out,
        "tiberius_infer_component_us_total{{engine=\"{eng}\",component=\"gdp\"}} {}",
        detail.gdp_us
    );
    let _ = writeln!(
        out,
        "tiberius_infer_component_us_total{{engine=\"{eng}\",component=\"attn_dsa\"}} {}",
        detail.attn_dsa_us
    );
    let _ = writeln!(
        out,
        "tiberius_infer_component_us_total{{engine=\"{eng}\",component=\"gpu_moe\"}} {}",
        detail.gpu_moe_us
    );
    let _ = writeln!(
        out,
        "tiberius_infer_component_us_total{{engine=\"{eng}\",component=\"overlap_saved\"}} {}",
        detail.overlap_saved_us
    );
    let _ = writeln!(out, "# TYPE tiberius_infer_wdown_cols_total counter");
    let _ = writeln!(
        out,
        "tiberius_infer_wdown_cols_total{{engine=\"{eng}\",kind=\"skipped\"}} {}",
        detail.wdown_skipped_cols
    );
    let _ = writeln!(
        out,
        "tiberius_infer_wdown_cols_total{{engine=\"{eng}\",kind=\"total\"}} {}",
        detail.wdown_total_cols
    );
    let _ = writeln!(out, "# TYPE tiberius_infer_startup_ms gauge");
    let _ = writeln!(
        out,
        "tiberius_infer_startup_ms{{engine=\"{eng}\"}} {}",
        detail.startup_ms
    );
    let _ = writeln!(out, "# TYPE tiberius_infer_vcache_promotes_total counter");
    let _ = writeln!(
        out,
        "tiberius_infer_vcache_promotes_total{{engine=\"{eng}\"}} {}",
        detail.vcache_promotes
    );
}

pub fn append_prometheus_control(out: &mut String, stats: &ControlChannelStats) {
    let _ = writeln!(out, "# TYPE tiberius_infer_control_queue_depth gauge");
    let _ = writeln!(
        out,
        "tiberius_infer_control_queue_depth {}",
        stats.queue_depth
    );
    let _ = writeln!(out, "# TYPE tiberius_infer_control_queue_capacity gauge");
    let _ = writeln!(
        out,
        "tiberius_infer_control_queue_capacity {}",
        stats.queue_capacity
    );
    let _ = writeln!(
        out,
        "# TYPE tiberius_infer_control_commands_sent_total counter"
    );
    let _ = writeln!(
        out,
        "tiberius_infer_control_commands_sent_total {}",
        stats.commands_sent_total
    );
    let _ = writeln!(
        out,
        "# TYPE tiberius_infer_control_commands_drained_total counter"
    );
    let _ = writeln!(
        out,
        "tiberius_infer_control_commands_drained_total {}",
        stats.commands_drained_total
    );
    let _ = writeln!(
        out,
        "# TYPE tiberius_infer_control_commands_dropped_total counter"
    );
    let _ = writeln!(
        out,
        "tiberius_infer_control_commands_dropped_total {}",
        stats.commands_dropped_total
    );
    let _ = writeln!(
        out,
        "# TYPE tiberius_infer_control_cancels_requested_total counter"
    );
    let _ = writeln!(
        out,
        "tiberius_infer_control_cancels_requested_total {}",
        stats.cancels_requested_total
    );
    let _ = writeln!(
        out,
        "# TYPE tiberius_infer_control_cancels_applied_total counter"
    );
    let _ = writeln!(
        out,
        "tiberius_infer_control_cancels_applied_total {}",
        stats.cancels_applied_total
    );
    let _ = writeln!(
        out,
        "# TYPE tiberius_infer_control_disconnect_cancels_total counter"
    );
    let _ = writeln!(
        out,
        "tiberius_infer_control_disconnect_cancels_total {}",
        stats.disconnect_cancels_total
    );
    let _ = writeln!(
        out,
        "# TYPE tiberius_infer_control_snapshot_drains_total counter"
    );
    let _ = writeln!(
        out,
        "tiberius_infer_control_snapshot_drains_total {}",
        stats.snapshot_drains_total
    );
}
