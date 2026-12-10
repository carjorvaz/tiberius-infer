use std::path::Path;

use ti_cpu::HY4_E;
pub use ti_moe::profile::{TIEXPROF_MAGIC, TIEXPROF_VERSION};

pub const HY4_MOE_LAYERS: usize = 41;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepProfile {
    pub engram_us: u64,
    pub attn_router_us: u64,
    pub cpu_moe_us: u64,
    pub gpu_moe_us: u64,
    pub up_post_us: u64,
    pub head_us: u64,
    pub vram_hits: u64,
    pub cpu_misses: u64,
    pub vcache_slots: u64,
    pub vcache_promotes_total: u64,
}

impl StepProfile {
    pub fn add_assign(&mut self, other: &Self) {
        self.engram_us += other.engram_us;
        self.attn_router_us += other.attn_router_us;
        self.cpu_moe_us += other.cpu_moe_us;
        self.gpu_moe_us += other.gpu_moe_us;
        self.up_post_us += other.up_post_us;
        self.head_us += other.head_us;
        self.vram_hits += other.vram_hits;
        self.cpu_misses += other.cpu_misses;
        self.vcache_slots = other.vcache_slots;
        self.vcache_promotes_total = other.vcache_promotes_total;
    }

    pub fn vram_hit_ratio(&self) -> f64 {
        let tot = self.vram_hits + self.cpu_misses;
        if tot == 0 {
            0.0
        } else {
            self.vram_hits as f64 / tot as f64
        }
    }
}

pub fn save_expert_profile(path: &Path, counts: &[u64]) -> Result<(), String> {
    ti_moe::profile::save_expert_profile(path, HY4_MOE_LAYERS, HY4_E, counts)
}

pub fn load_expert_profile(path: &Path) -> Result<Vec<u64>, String> {
    ti_moe::profile::load_expert_profile(path, HY4_MOE_LAYERS, HY4_E)
}

pub fn rank_experts_by_profile(counts: &[u64], items: &[(usize, usize, usize)]) -> Vec<(usize, usize)> {
    ti_moe::profile::rank_experts_by_profile_generic(counts, HY4_E, items)
}
