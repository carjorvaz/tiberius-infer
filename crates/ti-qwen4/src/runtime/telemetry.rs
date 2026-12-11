use crate::runtime::Qwen4Runtime;

#[derive(Clone, Debug, Default)]
pub struct Qwen4Stats {
    pub decode_tokens: u64,
    pub prefill_tokens: u64,
    pub ple_us: u64,
    pub gdn_us: u64,
    pub qsa_us: u64,
    pub moe_gpu_us: u64,
    pub moe_cpu_us: u64,
    pub pcie_dma_us: u64,
    pub trunk_us: u64,
    pub mtp_us: u64,
    pub mtp_drafted: u64,
    pub graph_launches: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Qwen4PhaseTelemetry {
    pub decode_tokens: u64,
    pub prefill_tokens: u64,
    pub ple_us: u64,
    pub gdn_us: u64,
    pub qsa_us: u64,
    pub moe_gpu_us: u64,
    pub moe_cpu_us: u64,
    pub pcie_dma_us: u64,
    pub trunk_us: u64,
    pub mtp_us: u64,
    pub mtp_drafted: u64,
    pub graph_launches: u64,
    pub vcache_full_resident: bool,
    pub vcache_resident_experts: usize,
    pub vcache_total_slots: usize,
    pub vcache_hits: u64,
    pub vcache_misses: u64,
    pub vcache_swaps: u64,
    pub vram_bytes: usize,
    pub checkpoint_count: usize,
    pub checkpoint_bytes: usize,
}

impl Qwen4PhaseTelemetry {
    pub fn from_runtime(rt: &Qwen4Runtime) -> Self {
        Self {
            decode_tokens: rt.stats.decode_tokens,
            prefill_tokens: rt.stats.prefill_tokens,
            ple_us: rt.stats.ple_us,
            gdn_us: rt.stats.gdn_us,
            qsa_us: rt.stats.qsa_us,
            moe_gpu_us: rt.stats.moe_gpu_us,
            moe_cpu_us: rt.stats.moe_cpu_us,
            pcie_dma_us: rt.stats.pcie_dma_us,
            trunk_us: rt.stats.trunk_us,
            mtp_us: rt.stats.mtp_us,
            mtp_drafted: rt.stats.mtp_drafted,
            graph_launches: rt.stats.graph_launches,
            vcache_full_resident: rt.vcache.full_resident,
            vcache_resident_experts: rt.vcache.resident_experts,
            vcache_total_slots: rt.vcache.total_slots,
            vcache_hits: rt.vcache.hits,
            vcache_misses: rt.vcache.misses,
            vcache_swaps: rt.vcache.swaps,
            vram_bytes: rt.vram_bytes(),
            checkpoint_count: rt.checkpoints.len(),
            checkpoint_bytes: rt.checkpoints.total_bytes(),
        }
    }
}
