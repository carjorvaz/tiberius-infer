use std::ffi::c_void;

use ti_cuda::{
    CudaBuffer, CudaContext, CudaEvent, CudaFunction, CudaHostRegistration, CudaPinnedBuffer,
    CudaStream,
};
use ti_format::gguf::GgmlType;
pub use ti_moe::isa::align256;
pub use ti_moe::vcache_policy::{
    compute_global_slot_allocation, effective_hysteresis, plan_prefill_hot_promotions,
    recommended_prefill_promote_budget, NewlyResidentQueue, PrefillPromoteCandidate, PromoteCmd,
    VcacheMode, VcachePolicy, VcachePolicyConfig, DEFAULT_MIN_SLOTS_PER_LAYER,
};

use crate::config::{
    Dsv41RuntimeConfig, DEFAULT_VCACHE_WARMUP_HYSTERESIS, DEFAULT_VCACHE_WARMUP_MAX_SWAPS,
};
use crate::cpu_iq::repack_r4::r4_matrix_bytes;
use crate::cpu_iq::Dsv41CpuPool;
use crate::moe::CpuMoeExperts;

pub const DSV41_VRAM_HARD_CAP_BYTES: usize = 20_700usize * 1024 * 1024;
pub const R4_PIN_MEMLOCK_HEADROOM_BYTES: usize = 512 * 1024 * 1024;
pub const PF20_MAX_HIT_WEIGHT: usize = 16;
const VPROM_RING_LEN: usize = 40;
const PRELOAD_BATCH: usize = 8;
const HOST_PAGE_SIZE: usize = 4096;

#[inline]
pub const fn effective_vcache_warmup_max_swaps(
    steady_max_swaps: usize,
    warmup_steps: u64,
) -> usize {
    let steady = if steady_max_swaps > 6 {
        6
    } else {
        steady_max_swaps
    };
    if steady == 0 || warmup_steps == 0 {
        return steady;
    }
    if steady < DEFAULT_VCACHE_WARMUP_MAX_SWAPS {
        DEFAULT_VCACHE_WARMUP_MAX_SWAPS
    } else {
        steady
    }
}

#[inline]
pub fn effective_vcache_step_policy(
    decode_steps: u64,
    warmup_steps: u64,
    steady_hysteresis: f32,
    steady_max_swaps: usize,
) -> (f32, usize) {
    let steady_sw = steady_max_swaps.min(6);
    if steady_sw == 0 {
        return (steady_hysteresis, 0);
    }
    if decode_steps < warmup_steps {
        let warm_hyst = steady_hysteresis.min(DEFAULT_VCACHE_WARMUP_HYSTERESIS);
        let warm_sw = steady_sw.max(DEFAULT_VCACHE_WARMUP_MAX_SWAPS).min(6);
        (warm_hyst, warm_sw)
    } else {
        (steady_hysteresis, steady_sw)
    }
}

#[inline]
pub const fn should_protect_warm_decode_from_prefill_scan(
    decode_steps: u64,
    warmup_steps: u64,
) -> bool {
    warmup_steps > 0 && decode_steps >= warmup_steps
}

pub fn vcache_policy_touch_scan(policy: &mut VcachePolicy, il: usize, eids: &[usize]) -> usize {
    if !policy.enabled || il >= policy.n_layers() || eids.is_empty() {
        return 0;
    }
    let _ = policy.record_and_plan_promotions(il, eids, false, 0, 1.0, 1.0);
    eids.len()
}

#[allow(clippy::too_many_arguments)]
pub fn vcache_policy_try_admit_d2d_soa16(
    policy: &mut VcachePolicy,
    is_pinned: bool,
    protect_prefill: bool,
    il: usize,
    eid: usize,
    hit_count: u32,
    hysteresis: f32,
    already_soa_entries: &mut Vec<(usize, usize)>,
    pf20_d2d_promotes: &mut u64,
) -> Option<PromoteCmd> {
    if !policy.enabled
        || policy.deterministic
        || protect_prefill
        || is_pinned
        || hit_count == 0
        || !hysteresis.is_finite()
        || hysteresis < 1.0
        || il >= policy.n_layers()
        || eid >= policy.n_expert()
    {
        return None;
    }
    if policy.lookup_slot(il, eid).is_some() || policy.layers()[il].promoting_exp[eid] {
        return None;
    }
    let weight = (hit_count as usize).min(PF20_MAX_HIT_WEIGHT);
    let eids = [eid; PF20_MAX_HIT_WEIGHT];
    let cmds = policy.record_and_plan_promotions(il, &eids[..weight], true, 1, 1.0, hysteresis);
    let cmd = cmds.into_iter().next()?;
    if cmd.new_il != il || cmd.new_eid != eid {
        policy.complete_promotion(cmd);
        return None;
    }
    if let Some(pos) = already_soa_entries
        .iter()
        .position(|&x| x == (cmd.victim_il, cmd.victim_eid))
    {
        already_soa_entries.swap_remove(pos);
    }
    policy.complete_promotion(cmd);
    if !already_soa_entries.contains(&(il, eid)) {
        already_soa_entries.push((il, eid));
    }
    *pf20_d2d_promotes = pf20_d2d_promotes.saturating_add(1);
    Some(cmd)
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct RLimit {
    rlim_cur: u64,
    rlim_max: u64,
}

#[cfg(target_os = "linux")]
extern "C" {
    fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    fn getrlimit(resource: i32, rlim: *mut RLimit) -> i32;
}

#[inline]
pub const fn effective_r4_pin_cap_bytes(
    requested_bytes: usize,
    memlock_soft_limit_bytes: Option<u64>,
) -> usize {
    if requested_bytes == 0 {
        return 0;
    }
    let Some(limit) = memlock_soft_limit_bytes else {
        return requested_bytes;
    };
    if limit == u64::MAX {
        return requested_bytes;
    }
    let avail_u64 = limit.saturating_sub(R4_PIN_MEMLOCK_HEADROOM_BYTES as u64);
    if avail_u64 >= usize::MAX as u64 {
        requested_bytes
    } else {
        let avail = avail_u64 as usize;
        if avail < requested_bytes {
            avail
        } else {
            requested_bytes
        }
    }
}

pub fn linux_memlock_soft_limit_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        const RLIMIT_MEMLOCK: i32 = 8;
        let mut rl = RLimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: rl is a valid stack-allocated RLimit passed to POSIX getrlimit(RLIMIT_MEMLOCK).
        let rc = unsafe { getrlimit(RLIMIT_MEMLOCK, &mut rl as *mut RLimit) };
        let eff = rl.rlim_cur.min(rl.rlim_max);
        if rc != 0 || eff == u64::MAX {
            None
        } else {
            Some(eff)
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

#[inline]
pub(crate) fn fadvise_sequential_file(file: &std::fs::File, offset: u64, len: usize) {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        const POSIX_FADV_SEQUENTIAL: i32 = 2;
        if len > 0 {
            // SAFETY: posix_fadvise operates on an open read-only GGUF file descriptor and valid byte range.
            unsafe {
                let _ = posix_fadvise(
                    file.as_raw_fd(),
                    offset as i64,
                    len as i64,
                    POSIX_FADV_SEQUENTIAL,
                );
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (file, offset, len);
}

#[inline]
pub(crate) fn fadvise_dontneed_file(file: &std::fs::File, offset: u64, len: usize) {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        const PAGE: u64 = 4096;
        const POSIX_FADV_DONTNEED: i32 = 4;
        let Some(raw_end) = offset.checked_add(len as u64) else {
            return;
        };
        let start = (offset + PAGE - 1) & !(PAGE - 1);
        let end = raw_end & !(PAGE - 1);
        if end > start {
            // SAFETY: posix_fadvise operates on an open read-only GGUF file descriptor and page-aligned subrange.
            unsafe {
                let _ = posix_fadvise(
                    file.as_raw_fd(),
                    start as i64,
                    (end - start) as i64,
                    POSIX_FADV_DONTNEED,
                );
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (file, offset, len);
}

#[inline]
pub(crate) fn madvise_dontneed(ptr: *const u8, len: usize) {
    #[cfg(target_os = "linux")]
    // SAFETY: madvise(MADV_DONTNEED) operates on the page-aligned subrange inside [ptr, ptr + len).
    unsafe {
        const PAGE: usize = 4096;
        const MADV_DONTNEED: i32 = 4;
        let start = (ptr as usize + PAGE - 1) & !(PAGE - 1);
        let end = (ptr as usize + len) & !(PAGE - 1);
        if end > start {
            let _ = madvise(start as *mut c_void, end - start, MADV_DONTNEED);
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (ptr, len);
}

#[inline]
pub fn align_page_range(addr: usize, len: usize) -> Option<(usize, usize)> {
    if addr == 0 || len == 0 {
        return None;
    }
    let start = addr & !(HOST_PAGE_SIZE - 1);
    let end = addr.checked_add(len)?.checked_add(HOST_PAGE_SIZE - 1)? & !(HOST_PAGE_SIZE - 1);
    if end > start {
        Some((start, end - start))
    } else {
        None
    }
}

#[derive(Default)]
pub struct PinnedHostDmaRegistry {
    ranges: Vec<(usize, usize, Option<CudaHostRegistration>)>,
    pub registered_bytes: usize,
    pub failed_attempts: usize,
}

impl PinnedHostDmaRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn try_register_region(&mut self, ctx: &CudaContext, ptr: *const u8, len: usize) -> bool {
        let Some((start, aligned_len)) = align_page_range(ptr as usize, len) else {
            return false;
        };
        let end = start + aligned_len;
        if self.is_range_covered(start, aligned_len) {
            return true;
        }
        // SAFETY: caller provides a live mapped host region whose backing allocation outlives this registry.
        match unsafe { ctx.register_host_memory(start as *mut u8, aligned_len) } {
            Ok(reg) => {
                self.ranges.push((start, end, Some(reg)));
                self.registered_bytes += aligned_len;
                true
            }
            Err(_) => {
                self.failed_attempts += 1;
                false
            }
        }
    }

    pub fn try_register_moe_layers(
        &mut self,
        ctx: &CudaContext,
        moe: &CpuMoeExperts,
        n_expert: usize,
        max_pin_bytes: usize,
    ) -> usize {
        let mut pinned_tensors = 0usize;
        for lr in &moe.layers {
            for (ptr, mat_bytes) in [
                (lr.gate_ptr, lr.gate_mat_bytes),
                (lr.up_ptr, lr.up_mat_bytes),
                (lr.down_ptr, lr.down_mat_bytes),
            ] {
                let bytes = mat_bytes.saturating_mul(n_expert);
                if bytes == 0 || self.registered_bytes + bytes > max_pin_bytes {
                    continue;
                }
                if self.try_register_region(ctx, ptr, bytes) {
                    pinned_tensors += 1;
                } else {
                    return pinned_tensors;
                }
            }
        }
        pinned_tensors
    }

    #[inline]
    pub fn is_range_covered(&self, addr: usize, len: usize) -> bool {
        if addr == 0 || len == 0 {
            return false;
        }
        let Some(end) = addr.checked_add(len) else {
            return false;
        };
        self.ranges.iter().any(|&(s, e, _)| addr >= s && end <= e)
    }

    #[inline]
    pub fn is_ptr_pinned(&self, ptr: *const u8, len: usize) -> bool {
        self.is_range_covered(ptr as usize, len)
    }

    pub fn insert_mock_range(&mut self, addr: usize, len: usize) {
        if let Some((s, alen)) = align_page_range(addr, len) {
            self.ranges.push((s, s + alen, None));
            self.registered_bytes += alen;
        }
    }
}

#[derive(Clone, Copy)]
pub struct VramExpertLoc {
    pub gate_ptr: u64,
    pub up_ptr: u64,
    pub down_ptr: u64,
    pub gate_ty: GgmlType,
    pub up_ty: GgmlType,
    pub down_ty: GgmlType,
}

#[derive(Clone, Copy)]
struct LayerSlabOffsets {
    gate_off: usize,
    up_off: usize,
    down_off: usize,
    slot_stride: usize,
    gate_ty: GgmlType,
    up_ty: GgmlType,
    down_ty: GgmlType,
}

pub struct VcacheR4DmaHooks<'a> {
    pub repack_r4_iq1_m: &'a CudaFunction,
    pub repack_r4_iq2_xxs: &'a CudaFunction,
    pub repack_r4_iq2_xs: &'a CudaFunction,
    pub repack_r4_iq2_s: &'a CudaFunction,
    pub repack_r4_iq3_xxs: &'a CudaFunction,
    pub repack_r4_iq3_s: &'a CudaFunction,
    pub repack_r4_q3_k: &'a CudaFunction,
    pub repack_r4_mxfp4: &'a CudaFunction,
    pub ff_exp: usize,
    pub d: usize,
}

impl<'a> VcacheR4DmaHooks<'a> {
    #[inline]
    pub(crate) fn func_for(&self, ty: GgmlType) -> Option<&'a CudaFunction> {
        match ty {
            GgmlType::IQ1_M => Some(self.repack_r4_iq1_m),
            GgmlType::IQ2_XXS => Some(self.repack_r4_iq2_xxs),
            GgmlType::IQ2_XS => Some(self.repack_r4_iq2_xs),
            GgmlType::IQ2_S => Some(self.repack_r4_iq2_s),
            GgmlType::IQ3_XXS => Some(self.repack_r4_iq3_xxs),
            GgmlType::IQ3_S => Some(self.repack_r4_iq3_s),
            GgmlType::Q3_K => Some(self.repack_r4_q3_k),
            GgmlType::MXFP4 => Some(self.repack_r4_mxfp4),
            _ => None,
        }
    }

    pub(crate) fn launch_r4_to_soa16(
        &self,
        ty: GgmlType,
        src_r4_dev: u64,
        dst_soa_dev: u64,
        n_out: usize,
        k_in: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let func = self
            .func_for(ty)
            .ok_or_else(|| format!("unsupported R4->SoA16 type {ty:?}"))?;
        let mut sp = src_r4_dev;
        let mut dp = dst_soa_dev;
        let mut n_i = n_out as i32;
        let mut k_i = k_in as i32;
        // SAFETY: src_r4_dev holds a packed _R4 matrix and dst_soa_dev holds a disjoint SoA16 destination with 16-row tile alignment.
        unsafe {
            func.launch(
                ((n_out >> 4) as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut sp as *mut _ as *mut c_void,
                    &mut dp as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                ],
            )
        }
    }
}

struct VpromSlot {
    pin: CudaPinnedBuffer,
    ev_evict_safe: CudaEvent,
    ev_done: CudaEvent,
    pending: Option<PromoteCmd>,
    already_soa16: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PinnedHotPlan {
    pub per_layer_eids: Vec<Vec<usize>>,
    pub total_experts: usize,
    pub total_bytes: usize,
}

pub fn compute_dynamic_floor_slots(
    configured_floor: usize,
    pin_hot_frac: f32,
    has_pinned: bool,
) -> usize {
    if !has_pinned || !pin_hot_frac.is_finite() || pin_hot_frac <= 0.0 {
        return configured_floor;
    }
    let clamped = pin_hot_frac.clamp(0.0, 1.0);
    if clamped >= 1.0 {
        return 0;
    }
    let keep_frac = (1.0 - clamped) * 0.75;
    let scaled = ((configured_floor as f32) * keep_frac).round() as usize;
    scaled.clamp(4, configured_floor.max(4))
}

pub fn build_unpinned_profile(initial_profile: &[u64], pinned_mask: &[bool]) -> Vec<u64> {
    let n = initial_profile.len().min(pinned_mask.len());
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        if pinned_mask[i] {
            out.push(0);
        } else {
            out.push(initial_profile[i].saturating_mul(1024).saturating_add(1));
        }
    }
    out
}

pub fn compute_pinned_hot_allocation(
    slot_strides: &[usize],
    n_expert: usize,
    target_bytes: usize,
    pin_hot_frac: f32,
    initial_profile: Option<&[u64]>,
    mode: VcacheMode,
) -> PinnedHotPlan {
    let n_layers = slot_strides.len();
    let empty = PinnedHotPlan {
        per_layer_eids: vec![Vec::new(); n_layers],
        total_experts: 0,
        total_bytes: 0,
    };
    if n_layers == 0
        || n_expert <= 4
        || target_bytes == 0
        || !pin_hot_frac.is_finite()
        || pin_hot_frac <= 0.0
    {
        return empty;
    }
    let Some(counts) = initial_profile.filter(|p| p.len() == n_layers * n_expert) else {
        return empty;
    };
    if !counts.iter().any(|&c| c > 0) {
        return empty;
    }
    let sum_strides: usize = slot_strides.iter().copied().sum();
    if sum_strides == 0 {
        return empty;
    }
    let clamped_frac = pin_hot_frac.clamp(0.0, 1.0);
    let full_pin = clamped_frac >= 1.0;
    let min_dyn_slots_per_layer = if full_pin {
        0
    } else {
        4usize.min(n_expert / 2).max(1)
    };
    let min_dyn_bytes = sum_strides.saturating_mul(min_dyn_slots_per_layer);
    if !full_pin && target_bytes <= min_dyn_bytes {
        return empty;
    }
    let max_pin_bytes = target_bytes.saturating_sub(min_dyn_bytes);
    let desired_pin_bytes = if full_pin {
        target_bytes
    } else {
        ((target_bytes as f64) * (clamped_frac as f64)) as usize
    };
    let pin_budget = desired_pin_bytes.min(max_pin_bytes);
    if pin_budget == 0 {
        return empty;
    }
    let max_pin_per_layer = n_expert.saturating_sub(min_dyn_slots_per_layer);
    let mut per_layer_eids = vec![Vec::new(); n_layers];
    let mut total_experts = 0usize;
    let mut total_bytes = 0usize;

    if mode == VcacheMode::Uniform {
        let per_layer_budget = pin_budget / n_layers;
        for il in 0..n_layers {
            let st = slot_strides[il];
            if st == 0 {
                continue;
            }
            let cap = (per_layer_budget / st).min(max_pin_per_layer);
            if cap == 0 {
                continue;
            }
            let base = il * n_expert;
            let mut cands: Vec<(usize, u64)> = (0..n_expert)
                .filter_map(|eid| {
                    let c = counts[base + eid];
                    if c > 0 { Some((eid, c)) } else { None }
                })
                .collect();
            cands.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for (eid, _) in cands.into_iter().take(cap) {
                per_layer_eids[il].push(eid);
                total_experts += 1;
                total_bytes = total_bytes.saturating_add(st);
            }
        }
    } else {
        let mut cands: Vec<(usize, usize, f64)> = Vec::new();
        for il in 0..n_layers {
            let st = slot_strides[il];
            if st == 0 {
                continue;
            }
            let base = il * n_expert;
            let tot = counts[base..base + n_expert]
                .iter()
                .copied()
                .sum::<u64>()
                .max(1) as f64;
            for eid in 0..n_expert {
                let c = counts[base + eid];
                if c > 0 {
                    let gain = ((c as f64) / tot) / (st as f64);
                    cands.push((il, eid, gain));
                }
            }
        }
        cands.sort_unstable_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| slot_strides[a.0].cmp(&slot_strides[b.0]))
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });
        for (il, eid, _) in cands {
            let st = slot_strides[il];
            if per_layer_eids[il].len() >= max_pin_per_layer
                || total_bytes.saturating_add(st) > pin_budget
            {
                continue;
            }
            per_layer_eids[il].push(eid);
            total_experts += 1;
            total_bytes = total_bytes.saturating_add(st);
        }
        for il in 0..n_layers {
            let base = il * n_expert;
            per_layer_eids[il].sort_unstable_by(|&a, &b| {
                counts[base + b]
                    .cmp(&counts[base + a])
                    .then_with(|| a.cmp(&b))
            });
        }
    }

    PinnedHotPlan {
        per_layer_eids,
        total_experts,
        total_bytes,
    }
}

pub struct Dsv41Vcache {
    pub policy: VcachePolicy,
    slabs: Vec<CudaBuffer>,
    pinned_slabs: Vec<Option<CudaBuffer>>,
    pinned_eids: Vec<Vec<usize>>,
    pinned_exp_to_slot: Vec<i32>,
    pinned_n_expert: usize,
    pinned_hits: u64,
    pinned_accesses: u64,
    dyn_eids_scratch: Vec<usize>,
    layer_offsets: Vec<LayerSlabOffsets>,
    copy_stream: CudaStream,
    vprom_ring: Vec<VpromSlot>,
    vprom_cursor: usize,
    vprom_r4_stage: Option<CudaBuffer>,
    vcache_r4_dma: bool,
    r4_zero_copy_safe: bool,
    already_soa_entries: Vec<(usize, usize)>,
    pinned_dma: PinnedHostDmaRegistry,
    warmup_steps: u64,
    decode_steps: u64,
    pub mode: VcacheMode,
    pub enabled: bool,
    pub deterministic: bool,
    pub max_swaps_per_layer: usize,
    pub pinned_experts: usize,
    pub resident_experts: usize,
    pub total_vram_bytes: usize,
    pub hits: u64,
    pub accesses: u64,
    pub swaps: u64,
    pub cross_layer_swaps: u64,
    pub zero_copy_promotes: u64,
    pub r4_dma_promotes: u64,
    pub pf20_d2d_promotes: u64,
    pub scan_touches: u64,
}

impl Dsv41Vcache {
    pub fn new(
        ctx: &CudaContext,
        moe: &CpuMoeExperts,
        n_expert: usize,
        budget_mib: Option<usize>,
        pool: &Dsv41CpuPool,
        initial_profile: Option<&[u64]>,
    ) -> Result<Self, String> {
        let rt_cfg = Dsv41RuntimeConfig::from_env()?;
        Self::new_with_config(ctx, moe, n_expert, budget_mib, pool, initial_profile, &rt_cfg)
    }

    pub fn new_with_config(
        ctx: &CudaContext,
        moe: &CpuMoeExperts,
        n_expert: usize,
        budget_mib: Option<usize>,
        pool: &Dsv41CpuPool,
        initial_profile: Option<&[u64]>,
        rt_cfg: &Dsv41RuntimeConfig,
    ) -> Result<Self, String> {
        rt_cfg.validate()?;
        let mode = rt_cfg.vcache_mode;
        let min_floor = rt_cfg.vcache_floor;
        let max_swaps_per_layer = rt_cfg.vcache_max_swaps.min(6);
        let warmup_steps = rt_cfg.vcache_warmup_steps;
        let policy_max_swaps = effective_vcache_warmup_max_swaps(max_swaps_per_layer, warmup_steps);
        let admit_min_score = rt_cfg.vcache_admit_min_score;
        let ema_decay_override = rt_cfg.vcache_ema_decay_override;
        let deterministic = rt_cfg.deterministic;
        let policy_cfg = VcachePolicyConfig {
            mode,
            min_floor_slots: min_floor,
            max_swaps_per_layer: policy_max_swaps,
            admit_min_score,
            ema_decay_override,
            deterministic,
        };
        let copy_stream = ctx.new_stream()?;
        let (free_b, total_b) = ctx.mem_info()?;
        let used_b = total_b.saturating_sub(free_b);

        let dspark_reserve_bytes = if budget_mib.is_none() && rt_cfg.spec_mode_wants_dspark {
            match rt_cfg.dspark_gguf.as_deref() {
                Some(p) => match crate::dspark::estimate_dspark_vram_reserve_mib_with_flags(
                    p,
                    rt_cfg.dspark_prune_vocab,
                    rt_cfg.dspark_woa_f16,
                ) {
                    Ok(mib) => mib * 1024 * 1024,
                    Err(_) => 800 * 1024 * 1024,
                },
                None => 0,
            }
        } else {
            0
        };
        let vram_hard_cap_bytes = rt_cfg.effective_vram_hard_cap_bytes();
        let eff_hard_cap = vram_hard_cap_bytes.saturating_sub(dspark_reserve_bytes);
        let n_layers = moe.layers.len();
        let slot_strides: Vec<usize> = moe
            .layers
            .iter()
            .map(|l| {
                align256(l.gate_mat_bytes)
                    + align256(l.up_mat_bytes)
                    + align256(l.down_mat_bytes)
            })
            .collect();
        let max_slot_bytes = slot_strides
            .iter()
            .copied()
            .max()
            .unwrap_or(16 * 1024 * 1024);
        let nb_embd = moe.n_embd / 256;
        let nb_ff = moe.n_ff_exp / 256;
        let max_r4_slot_bytes = if rt_cfg.vcache_r4_dma {
            moe.layers
                .iter()
                .filter_map(|l| {
                    let g = r4_matrix_bytes(l.gate_ty, moe.n_ff_exp, nb_embd)?;
                    let u = r4_matrix_bytes(l.up_ty, moe.n_ff_exp, nb_embd)?;
                    let dn = r4_matrix_bytes(l.down_ty, moe.n_embd, nb_ff)?;
                    Some(align256(g) + align256(u) + align256(dn))
                })
                .max()
                .unwrap_or(0)
        } else {
            0
        };
        let r4_stage_reserve = max_r4_slot_bytes;
        let target_bytes = match budget_mib {
            Some(0) => 0,
            Some(mib) => {
                let req = mib * 1024 * 1024;
                let max_safe = vram_hard_cap_bytes
                    .saturating_sub(used_b)
                    .saturating_sub(r4_stage_reserve);
                req.min(max_safe)
            }
            None => eff_hard_cap
                .saturating_sub(used_b)
                .saturating_sub(r4_stage_reserve)
                .min(
                    free_b
                        .saturating_sub(512 * 1024 * 1024 + dspark_reserve_bytes + r4_stage_reserve),
                ),
        };

        if target_bytes < max_slot_bytes * n_layers {
            return Ok(Self {
                policy: VcachePolicy::disabled(policy_cfg),
                slabs: Vec::new(),
                pinned_slabs: Vec::new(),
                pinned_eids: Vec::new(),
                pinned_exp_to_slot: Vec::new(),
                pinned_n_expert: n_expert,
                pinned_hits: 0,
                pinned_accesses: 0,
                dyn_eids_scratch: Vec::new(),
                layer_offsets: Vec::new(),
                copy_stream,
                vprom_ring: Vec::new(),
                vprom_cursor: 0,
                vprom_r4_stage: None,
                vcache_r4_dma: false,
                r4_zero_copy_safe: false,
                already_soa_entries: Vec::new(),
                pinned_dma: PinnedHostDmaRegistry::new(),
                warmup_steps,
                decode_steps: 0,
                mode,
                enabled: false,
                deterministic,
                max_swaps_per_layer,
                pinned_experts: 0,
                resident_experts: 0,
                total_vram_bytes: 0,
                hits: 0,
                accesses: 0,
                swaps: 0,
                cross_layer_swaps: 0,
                zero_copy_promotes: 0,
                r4_dma_promotes: 0,
                pf20_d2d_promotes: 0,
                scan_touches: 0,
            });
        }

        let pinned_plan = compute_pinned_hot_allocation(
            &slot_strides,
            n_expert,
            target_bytes,
            rt_cfg.vcache_pin_hot_frac,
            initial_profile,
            mode,
        );
        let pinned_experts = pinned_plan.total_experts;
        let mut total_vram_bytes = 0usize;
        let mut pinned_slabs: Vec<Option<CudaBuffer>> = Vec::with_capacity(n_layers);
        let mut pinned_exp_to_slot = if pinned_experts > 0 {
            vec![-1i32; n_layers * n_expert]
        } else {
            Vec::new()
        };
        if pinned_experts > 0 {
            for il in 0..n_layers {
                let peids = &pinned_plan.per_layer_eids[il];
                if peids.is_empty() {
                    pinned_slabs.push(None);
                } else {
                    let slab = ctx.alloc_bytes(peids.len() * slot_strides[il])?;
                    total_vram_bytes += slab.bytes();
                    for (slot, &eid) in peids.iter().enumerate() {
                        pinned_exp_to_slot[il * n_expert + eid] = slot as i32;
                    }
                    pinned_slabs.push(Some(slab));
                }
            }
        }
        let dyn_target_bytes = target_bytes.saturating_sub(pinned_plan.total_bytes);
        let dyn_profile_buf = if pinned_experts > 0 {
            initial_profile.map(|prof| {
                let mask: Vec<bool> = pinned_exp_to_slot.iter().map(|&s| s >= 0).collect();
                build_unpinned_profile(prof, &mask)
            })
        } else {
            None
        };
        let mut dyn_policy_cfg = policy_cfg;
        dyn_policy_cfg.min_floor_slots = compute_dynamic_floor_slots(
            min_floor,
            rt_cfg.vcache_pin_hot_frac,
            pinned_experts > 0,
        );
        let dyn_profile_ref = dyn_profile_buf.as_deref().or(initial_profile);
        let mut per_layer_dyn = compute_global_slot_allocation(
            &slot_strides,
            n_expert,
            dyn_target_bytes,
            dyn_profile_ref,
            mode,
            dyn_policy_cfg.min_floor_slots,
        );
        if pinned_experts > 0 {
            for il in 0..n_layers {
                let rem = n_expert.saturating_sub(pinned_plan.per_layer_eids[il].len());
                if per_layer_dyn[il] > rem {
                    per_layer_dyn[il] = rem;
                }
            }
        }
        let policy = VcachePolicy::from_per_layer_slots(
            &slot_strides,
            &per_layer_dyn,
            n_expert,
            dyn_profile_ref,
            dyn_policy_cfg,
        );
        if pinned_experts > 0 {
            for il in 0..n_layers {
                for &eid in &pinned_plan.per_layer_eids[il] {
                    debug_assert!(policy.lookup_slot(il, eid).is_none());
                }
            }
        }
        let mut slabs = Vec::with_capacity(policy.pools().len());
        for p in policy.pools() {
            let slab = ctx.alloc_bytes(p.n_slots * p.slot_stride)?;
            total_vram_bytes += slab.bytes();
            slabs.push(slab);
        }
        let vprom_r4_stage = if rt_cfg.vcache_r4_dma && max_r4_slot_bytes > 0 {
            let buf = ctx.alloc_bytes(max_r4_slot_bytes)?;
            total_vram_bytes += buf.bytes();
            Some(buf)
        } else {
            None
        };
        let resident_experts = pinned_experts + policy.resident_experts;

        let mut layer_offsets = Vec::with_capacity(n_layers);
        for lr in &moe.layers {
            let up_off = align256(lr.gate_mat_bytes);
            let down_off = up_off + align256(lr.up_mat_bytes);
            let slot_stride = down_off + align256(lr.down_mat_bytes);
            layer_offsets.push(LayerSlabOffsets {
                gate_off: 0,
                up_off,
                down_off,
                slot_stride,
                gate_ty: lr.gate_ty,
                up_ty: lr.up_ty,
                down_ty: lr.down_ty,
            });
        }

        let pin_slot_bytes = max_slot_bytes.max(max_r4_slot_bytes);
        let mut vprom_ring = Vec::with_capacity(VPROM_RING_LEN);
        for _ in 0..VPROM_RING_LEN {
            vprom_ring.push(VpromSlot {
                pin: ctx.alloc_pinned_bytes(pin_slot_bytes)?,
                ev_evict_safe: ctx.new_event()?,
                ev_done: ctx.new_event()?,
                pending: None,
                already_soa16: false,
            });
        }

        let mut pinned_dma = PinnedHostDmaRegistry::new();
        let pin_mib = rt_cfg.effective_vcache_pin_mib();
        if let Some(mib) = pin_mib {
            if moe.backing_is_dax() {
                eprintln!(
                    "[ti-dsv41] skipping vcache pinned zero-copy DMA registration on FSDAX backing"
                );
            } else {
                let n_reg = pinned_dma.try_register_moe_layers(
                    ctx,
                    moe,
                    n_expert,
                    mib.saturating_mul(1024 * 1024),
                );
                if n_reg == 0 && pinned_dma.failed_attempts > 0 {
                    eprintln!(
                        "[ti-dsv41] vcache pinned zero-copy DMA unavailable (RLIMIT_MEMLOCK/driver); using pinned staging fallback"
                    );
                } else if n_reg > 0 {
                    eprintln!(
                        "[ti-dsv41] vcache pinned zero-copy DMA registered {} tensors ({:.2} GiB)",
                        n_reg,
                        pinned_dma.registered_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                    );
                }
            }
        }

        let mut vcache = Self {
            policy,
            slabs,
            pinned_slabs,
            pinned_eids: pinned_plan.per_layer_eids,
            pinned_exp_to_slot,
            pinned_n_expert: n_expert,
            pinned_hits: 0,
            pinned_accesses: 0,
            dyn_eids_scratch: Vec::with_capacity(64),
            layer_offsets,
            copy_stream,
            vprom_ring,
            vprom_cursor: 0,
            vprom_r4_stage,
            vcache_r4_dma: rt_cfg.vcache_r4_dma,
            r4_zero_copy_safe: rt_cfg.r4_evict_min_age_epochs >= 64,
            already_soa_entries: Vec::new(),
            pinned_dma,
            warmup_steps,
            decode_steps: 0,
            mode,
            enabled: true,
            deterministic,
            max_swaps_per_layer,
            pinned_experts,
            resident_experts,
            total_vram_bytes,
            hits: 0,
            accesses: 0,
            swaps: 0,
            cross_layer_swaps: 0,
            zero_copy_promotes: 0,
            r4_dma_promotes: 0,
            pf20_d2d_promotes: 0,
            scan_touches: 0,
        };
        vcache.preload_all(ctx, moe, pool, max_slot_bytes)?;
        Ok(vcache)
    }

    #[inline]
    pub fn set_deterministic(&mut self, deterministic: bool) {
        self.deterministic = deterministic;
        self.policy.set_deterministic(deterministic);
    }

    pub fn try_register_host_region(&mut self, ctx: &CudaContext, ptr: *const u8, len: usize) -> bool {
        self.pinned_dma.try_register_region(ctx, ptr, len)
    }

    pub fn try_register_r4_slabs(&mut self, ctx: &CudaContext, moe: &CpuMoeExperts) -> usize {
        self.try_register_r4_slabs_capped(ctx, moe, usize::MAX)
    }

    pub fn try_register_r4_slabs_capped(
        &mut self,
        ctx: &CudaContext,
        moe: &CpuMoeExperts,
        max_pin_bytes: usize,
    ) -> usize {
        let eff_cap = effective_r4_pin_cap_bytes(max_pin_bytes, linux_memlock_soft_limit_bytes());
        if !self.enabled
            || !self.vcache_r4_dma
            || !self.r4_zero_copy_safe
            || eff_cap == 0
            || self.pinned_dma.failed_attempts > 0
        {
            return 0;
        }
        let mut newly_reg = 0usize;
        for (addr, len) in moe.r4_arena_slabs() {
            if addr == 0 || len == 0 || self.pinned_dma.is_range_covered(addr, len) {
                continue;
            }
            if self.pinned_dma.registered_bytes.saturating_add(len) > eff_cap {
                continue;
            }
            if self.pinned_dma.try_register_region(ctx, addr as *const u8, len) {
                newly_reg += 1;
            } else {
                break;
            }
        }
        newly_reg
    }

    #[inline]
    pub fn is_r4_ptr_pinned(&self, ptr: *const u8, len: usize) -> bool {
        self.r4_zero_copy_safe && self.pinned_dma.is_ptr_pinned(ptr, len)
    }

    #[inline]
    pub fn pinned_dma_bytes(&self) -> usize {
        self.pinned_dma.registered_bytes
    }

    #[inline]
    pub fn is_pinned(&self, il: usize, eid: usize) -> bool {
        if self.pinned_experts == 0 || il >= self.pinned_eids.len() || eid >= self.pinned_n_expert {
            return false;
        }
        self.pinned_exp_to_slot[il * self.pinned_n_expert + eid] >= 0
    }

    #[inline]
    pub fn is_resident(&self, il: usize, eid: usize) -> bool {
        self.is_pinned(il, eid) || self.policy.lookup_slot(il, eid).is_some()
    }

    pub fn per_layer_pinned_counts(&self) -> Vec<usize> {
        self.pinned_eids.iter().map(Vec::len).collect()
    }

    pub fn pinned_expert_mask(&self) -> Vec<bool> {
        if self.pinned_experts == 0 {
            return vec![false; self.layer_offsets.len().saturating_mul(self.pinned_n_expert)];
        }
        self.pinned_exp_to_slot.iter().map(|&s| s >= 0).collect()
    }

    pub fn resident_expert_mask(&self) -> Vec<bool> {
        let n_layers = self.layer_offsets.len();
        let n_expert = self.pinned_n_expert;
        let mut mask = vec![false; n_layers.saturating_mul(n_expert)];
        if !self.enabled {
            return mask;
        }
        for il in 0..n_layers {
            for eid in self.first_resident_eids(il, n_expert) {
                if eid < n_expert {
                    mask[il * n_expert + eid] = true;
                }
            }
        }
        mask
    }

    pub fn per_layer_resident_counts(&self) -> Vec<usize> {
        let dyn_counts = self.policy.per_layer_resident_counts();
        dyn_counts
            .into_iter()
            .enumerate()
            .map(|(il, c)| c.saturating_add(self.pinned_eids.get(il).map_or(0, Vec::len)))
            .collect()
    }

    pub fn reset_counters(&mut self) {
        self.hits = 0;
        self.accesses = 0;
        self.swaps = 0;
        self.scan_touches = 0;
        self.pinned_hits = 0;
        self.pinned_accesses = 0;
        self.policy.hits = 0;
        self.policy.accesses = 0;
        self.policy.swaps = 0;
    }

    #[inline]
    pub fn decode_steps(&self) -> u64 {
        self.decode_steps
    }

    #[inline]
    pub fn warmup_steps(&self) -> u64 {
        self.warmup_steps
    }

    #[inline]
    pub fn is_warming_up(&self) -> bool {
        self.decode_steps < self.warmup_steps
    }

    #[inline]
    pub fn advance_decode_step(&mut self) {
        self.decode_steps = self.decode_steps.saturating_add(1);
    }

    #[inline]
    pub fn effective_step_policy(&self, steady_hysteresis: f32) -> (f32, usize) {
        effective_vcache_step_policy(
            self.decode_steps,
            self.warmup_steps,
            steady_hysteresis,
            self.max_swaps_per_layer,
        )
    }

    pub fn touch_scan(&mut self, il: usize, eids: &[usize]) {
        if !self.enabled || il >= self.layer_offsets.len() || eids.is_empty() {
            return;
        }
        if self.pinned_experts > 0 {
            let base = il * self.pinned_n_expert;
            let mut dyn_hits = 0u64;
            let mut dyn_accesses = 0u64;
            for &eid in eids {
                if eid < self.pinned_n_expert && self.pinned_exp_to_slot[base + eid] >= 0 {
                    self.pinned_hits = self.pinned_hits.saturating_add(1);
                    self.pinned_accesses = self.pinned_accesses.saturating_add(1);
                } else if eid < self.pinned_n_expert {
                    dyn_accesses = dyn_accesses.saturating_add(1);
                    if self.policy.lookup_slot(il, eid).is_some() {
                        dyn_hits = dyn_hits.saturating_add(1);
                    }
                }
            }
            self.policy.hits = self.policy.hits.saturating_add(dyn_hits);
            self.policy.accesses = self.policy.accesses.saturating_add(dyn_accesses);
        } else {
            let _ = vcache_policy_touch_scan(&mut self.policy, il, eids);
        }
        self.hits = self.policy.hits.saturating_add(self.pinned_hits);
        self.accesses = self.policy.accesses.saturating_add(self.pinned_accesses);
        self.scan_touches = self.scan_touches.saturating_add(eids.len() as u64);
    }

    #[inline]
    pub fn pf20_d2d_promotes(&self) -> u64 {
        self.pf20_d2d_promotes
    }

    #[inline]
    pub fn is_pending_soa16(&self, il: usize, eid: usize) -> bool {
        self.already_soa_entries.contains(&(il, eid))
    }

    pub fn try_admit_d2d_soa16(
        &mut self,
        il: usize,
        eid: usize,
        hit_count: u32,
        hysteresis: f32,
    ) -> Option<VramExpertLoc> {
        if !self.enabled
            || self.deterministic
            || il >= self.layer_offsets.len()
            || eid >= self.pinned_n_expert
        {
            return None;
        }
        let protect_prefill =
            should_protect_warm_decode_from_prefill_scan(self.decode_steps, self.warmup_steps);
        let is_pinned = self.is_pinned(il, eid);
        let cmd = vcache_policy_try_admit_d2d_soa16(
            &mut self.policy,
            is_pinned,
            protect_prefill,
            il,
            eid,
            hit_count,
            hysteresis,
            &mut self.already_soa_entries,
            &mut self.pf20_d2d_promotes,
        )?;
        self.hits = self.policy.hits.saturating_add(self.pinned_hits);
        self.accesses = self.policy.accesses.saturating_add(self.pinned_accesses);
        self.swaps = self.policy.swaps;
        self.cross_layer_swaps = self.policy.cross_layer_swaps;
        let lo = &self.layer_offsets[il];
        let slot_base =
            self.slabs[cmd.pool_idx].as_device_ptr() + (cmd.slot * lo.slot_stride) as u64;
        Some(VramExpertLoc {
            gate_ptr: slot_base + lo.gate_off as u64,
            up_ptr: slot_base + lo.up_off as u64,
            down_ptr: slot_base + lo.down_off as u64,
            gate_ty: lo.gate_ty,
            up_ty: lo.up_ty,
            down_ty: lo.down_ty,
        })
    }

    pub fn pool_layer_groups(&self) -> Vec<Vec<usize>> {
        self.policy.pool_layer_groups()
    }

    fn preload_all(
        &mut self,
        ctx: &CudaContext,
        moe: &CpuMoeExperts,
        pool: &Dsv41CpuPool,
        max_slot_bytes: usize,
    ) -> Result<(), String> {
        let mut stages = [
            ctx.alloc_pinned_bytes(PRELOAD_BATCH * max_slot_bytes)?,
            ctx.alloc_pinned_bytes(PRELOAD_BATCH * max_slot_bytes)?,
        ];
        let evs = [ctx.new_event()?, ctx.new_event()?];
        let mut batch_idx = 0usize;

        for il in 0..self.pinned_slabs.len() {
            let Some(ref slab) = self.pinned_slabs[il] else {
                continue;
            };
            let peids = &self.pinned_eids[il];
            let n_slots = peids.len();
            let lo = self.layer_offsets[il];
            let mut s0 = 0usize;
            while s0 < n_slots {
                let count = (n_slots - s0).min(PRELOAD_BATCH);
                let bi = batch_idx & 1;
                if batch_idx >= 2 {
                    evs[bi].synchronize()?;
                }
                let stage_ptr = stages[bi].as_mut_ptr() as usize;

                struct PinnedCopyBatchCtx<'a> {
                    moe: &'a CpuMoeExperts,
                    lo: LayerSlabOffsets,
                    il: usize,
                    peids: &'a [usize],
                    stage_ptr: usize,
                    s0: usize,
                }
                let cctx = PinnedCopyBatchCtx {
                    moe,
                    lo,
                    il,
                    peids,
                    stage_ptr,
                    s0,
                };
                // SAFETY: each item in 0..count*3 writes a disjoint expert part slice inside stages[bi].
                pool.parallel_for(count * 3, &cctx, |c, item| unsafe {
                    let local = item / 3;
                    let part = item % 3;
                    let eid = c.peids[c.s0 + local];
                    let lr = &c.moe.layers[c.il];
                    let dst_base = (c.stage_ptr as *mut u8).add(local * c.lo.slot_stride);
                    let (src, dst, bytes) = match part {
                        0 => (
                            lr.gate_ptr.add(eid * lr.gate_mat_bytes),
                            dst_base.add(c.lo.gate_off),
                            lr.gate_mat_bytes,
                        ),
                        1 => (
                            lr.up_ptr.add(eid * lr.up_mat_bytes),
                            dst_base.add(c.lo.up_off),
                            lr.up_mat_bytes,
                        ),
                        _ => (
                            lr.down_ptr.add(eid * lr.down_mat_bytes),
                            dst_base.add(c.lo.down_off),
                            lr.down_mat_bytes,
                        ),
                    };
                    core::ptr::copy_nonoverlapping(src, dst, bytes);
                });

                let total_bytes = count * lo.slot_stride;
                // SAFETY: stages[bi] is pinned host memory kept alive until copy_stream synchronizes.
                unsafe {
                    slab.upload_at_async_raw(
                        s0 * lo.slot_stride,
                        stages[bi].as_ptr(),
                        total_bytes,
                        &self.copy_stream,
                    )?;
                }
                evs[bi].record(&self.copy_stream)?;

                if !moe.backing_is_dax() {
                    // SAFETY: peids indices are valid eids within moe backing mmaps.
                    unsafe {
                        let lr = &moe.layers[il];
                        for local in 0..count {
                            let eid = peids[s0 + local];
                            madvise_dontneed(
                                lr.gate_ptr.add(eid * lr.gate_mat_bytes),
                                lr.gate_mat_bytes,
                            );
                            madvise_dontneed(lr.up_ptr.add(eid * lr.up_mat_bytes), lr.up_mat_bytes);
                            madvise_dontneed(
                                lr.down_ptr.add(eid * lr.down_mat_bytes),
                                lr.down_mat_bytes,
                            );
                        }
                    }
                }

                s0 += count;
                batch_idx += 1;
            }
        }

        for (pidx, p) in self.policy.pools().iter().enumerate() {
            let slab = &self.slabs[pidx];
            let n_slots = p.n_slots;
            let mut s0 = 0usize;
            while s0 < n_slots {
                let count = (n_slots - s0).min(PRELOAD_BATCH);
                let bi = batch_idx & 1;
                if batch_idx >= 2 {
                    evs[bi].synchronize()?;
                }
                let stage_ptr = stages[bi].as_mut_ptr() as usize;

                struct CopyBatchCtx<'a> {
                    moe: &'a CpuMoeExperts,
                    layer_offsets: &'a [LayerSlabOffsets],
                    slot_owner: &'a [(u16, u16)],
                    slot_stride: usize,
                    stage_ptr: usize,
                    s0: usize,
                }
                let cctx = CopyBatchCtx {
                    moe,
                    layer_offsets: &self.layer_offsets,
                    slot_owner: &p.slot_owner,
                    slot_stride: p.slot_stride,
                    stage_ptr,
                    s0,
                };
                // SAFETY: each item in 0..count*3 writes a disjoint expert part slice inside stages[bi].
                pool.parallel_for(count * 3, &cctx, |c, item| unsafe {
                    let local = item / 3;
                    let part = item % 3;
                    let (il_u16, eid_u16) = c.slot_owner[c.s0 + local];
                    let il = il_u16 as usize;
                    let eid = eid_u16 as usize;
                    let lr = &c.moe.layers[il];
                    let lo = &c.layer_offsets[il];
                    let dst_base = (c.stage_ptr as *mut u8).add(local * c.slot_stride);
                    let (src, dst, bytes) = match part {
                        0 => (
                            lr.gate_ptr.add(eid * lr.gate_mat_bytes),
                            dst_base.add(lo.gate_off),
                            lr.gate_mat_bytes,
                        ),
                        1 => (
                            lr.up_ptr.add(eid * lr.up_mat_bytes),
                            dst_base.add(lo.up_off),
                            lr.up_mat_bytes,
                        ),
                        _ => (
                            lr.down_ptr.add(eid * lr.down_mat_bytes),
                            dst_base.add(lo.down_off),
                            lr.down_mat_bytes,
                        ),
                    };
                    core::ptr::copy_nonoverlapping(src, dst, bytes);
                });

                let total_bytes = count * p.slot_stride;
                // SAFETY: stages[bi] is pinned host memory kept alive until copy_stream synchronizes.
                unsafe {
                    slab.upload_at_async_raw(
                        s0 * p.slot_stride,
                        stages[bi].as_ptr(),
                        total_bytes,
                        &self.copy_stream,
                    )?;
                }
                evs[bi].record(&self.copy_stream)?;

                if !moe.backing_is_dax() {
                    // SAFETY: slot_owner indices are valid (il, eid) pairs within moe backing mmaps.
                    unsafe {
                        for local in 0..count {
                            let (il_u16, eid_u16) = p.slot_owner[s0 + local];
                            let lr = &moe.layers[il_u16 as usize];
                            let eid = eid_u16 as usize;
                            madvise_dontneed(
                                lr.gate_ptr.add(eid * lr.gate_mat_bytes),
                                lr.gate_mat_bytes,
                            );
                            madvise_dontneed(lr.up_ptr.add(eid * lr.up_mat_bytes), lr.up_mat_bytes);
                            madvise_dontneed(
                                lr.down_ptr.add(eid * lr.down_mat_bytes),
                                lr.down_mat_bytes,
                            );
                        }
                    }
                }

                s0 += count;
                batch_idx += 1;
            }
        }
        self.copy_stream.synchronize()?;
        Ok(())
    }

    #[inline]
    pub fn has_pending_promotions(&self) -> bool {
        self.enabled && self.vprom_ring.iter().any(|slot| slot.pending.is_some())
    }

    pub fn poll_completions(&mut self, _moe: &CpuMoeExperts) -> Result<(), String> {
        if !self.enabled {
            return Ok(());
        }
        for slot in &mut self.vprom_ring {
            if slot.pending.is_some() && slot.ev_done.query()? {
                if let Some(cmd) = slot.pending.take() {
                    let was_soa = slot.already_soa16;
                    slot.already_soa16 = false;
                    self.policy.complete_promotion(cmd);
                    if was_soa && !self.already_soa_entries.contains(&(cmd.new_il, cmd.new_eid)) {
                        self.already_soa_entries.push((cmd.new_il, cmd.new_eid));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn drain_newly_resident(&mut self) -> Vec<(usize, usize)> {
        self.already_soa_entries.clear();
        self.policy.drain_newly_resident()
    }

    pub fn drain_newly_resident_ext(&mut self) -> Vec<(usize, usize, bool)> {
        let entries = self.policy.drain_newly_resident();
        let mut out = Vec::with_capacity(entries.len());
        for (il, eid) in entries {
            let already_soa = if let Some(pos) =
                self.already_soa_entries.iter().position(|&x| x == (il, eid))
            {
                self.already_soa_entries.swap_remove(pos);
                true
            } else {
                false
            };
            out.push((il, eid, already_soa));
        }
        self.already_soa_entries.clear();
        out
    }

    pub fn first_resident_eids(&self, il: usize, k: usize) -> Vec<usize> {
        if !self.enabled || il >= self.layer_offsets.len() || k == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        if let Some(pe) = self.pinned_eids.get(il) {
            out.extend(pe.iter().copied().take(k));
        }
        if out.len() < k {
            out.extend(self.policy.first_resident_eids(il, k - out.len()));
        }
        out
    }

    #[inline]
    pub fn lookup(&self, il: usize, eid: usize, moe: &CpuMoeExperts) -> Option<VramExpertLoc> {
        if !self.enabled || il >= self.layer_offsets.len() || eid >= self.pinned_n_expert {
            return None;
        }
        if self.pinned_experts > 0 {
            let pslot = self.pinned_exp_to_slot[il * self.pinned_n_expert + eid];
            if pslot >= 0 {
                let slab = self.pinned_slabs[il].as_ref()?;
                let lo = &self.layer_offsets[il];
                let slot_base = slab.as_device_ptr() + ((pslot as usize) * lo.slot_stride) as u64;
                let lr = &moe.layers[il];
                return Some(VramExpertLoc {
                    gate_ptr: slot_base + lo.gate_off as u64,
                    up_ptr: slot_base + lo.up_off as u64,
                    down_ptr: slot_base + lo.down_off as u64,
                    gate_ty: lr.gate_ty,
                    up_ty: lr.up_ty,
                    down_ty: lr.down_ty,
                });
            }
        }
        let (pidx, slot) = self.policy.lookup_slot(il, eid)?;
        let lo = &self.layer_offsets[il];
        let slot_base = self.slabs[pidx].as_device_ptr() + (slot * lo.slot_stride) as u64;
        let lr = &moe.layers[il];
        Some(VramExpertLoc {
            gate_ptr: slot_base + lo.gate_off as u64,
            up_ptr: slot_base + lo.up_off as u64,
            down_ptr: slot_base + lo.down_off as u64,
            gate_ty: lr.gate_ty,
            up_ty: lr.up_ty,
            down_ty: lr.down_ty,
        })
    }

    #[inline]
    pub fn effective_score(mode: VcacheMode, ema: f32, freq: f32) -> f32 {
        ti_moe::vcache_policy::effective_score(mode, ema, freq)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_and_maybe_promote(
        &mut self,
        il: usize,
        eids: &[usize],
        moe: &CpuMoeExperts,
        compute_stream: &CudaStream,
        pool: &Dsv41CpuPool,
        allow_promote: bool,
        decay: f32,
        hysteresis: f32,
    ) -> Result<(), String> {
        self.record_and_maybe_promote_with_r4_dma(
            il,
            eids,
            moe,
            compute_stream,
            pool,
            allow_promote,
            decay,
            hysteresis,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_and_maybe_promote_with_r4_dma(
        &mut self,
        il: usize,
        eids: &[usize],
        moe: &CpuMoeExperts,
        compute_stream: &CudaStream,
        pool: &Dsv41CpuPool,
        allow_promote: bool,
        decay: f32,
        hysteresis: f32,
        r4_hooks: Option<&VcacheR4DmaHooks<'_>>,
    ) -> Result<(), String> {
        if !self.enabled || il >= self.layer_offsets.len() || eids.is_empty() {
            return Ok(());
        }
        self.poll_completions(moe)?;

        let (eff_hysteresis, active_max_swaps) = self.effective_step_policy(hysteresis);
        let eff_allow_promote = allow_promote && active_max_swaps > 0;
        let free_ring_slots = self
            .vprom_ring
            .iter()
            .filter(|slot| slot.pending.is_none())
            .count();
        let step_ring_budget = free_ring_slots.min(active_max_swaps);
        let cmds = if self.pinned_experts > 0 {
            let base = il * self.pinned_n_expert;
            if eids.len() <= 48 {
                let mut dyn_stack = [0usize; 48];
                let mut dyn_n = 0usize;
                for &eid in eids {
                    if eid < self.pinned_n_expert && self.pinned_exp_to_slot[base + eid] >= 0 {
                        self.pinned_hits = self.pinned_hits.saturating_add(1);
                        self.pinned_accesses = self.pinned_accesses.saturating_add(1);
                    } else {
                        dyn_stack[dyn_n] = eid;
                        dyn_n += 1;
                    }
                }
                if dyn_n > 0 {
                    self.policy.record_and_plan_promotions(
                        il,
                        &dyn_stack[..dyn_n],
                        eff_allow_promote,
                        step_ring_budget,
                        decay,
                        eff_hysteresis,
                    )
                } else {
                    Vec::new()
                }
            } else {
                self.dyn_eids_scratch.clear();
                for &eid in eids {
                    if eid < self.pinned_n_expert && self.pinned_exp_to_slot[base + eid] >= 0 {
                        self.pinned_hits = self.pinned_hits.saturating_add(1);
                        self.pinned_accesses = self.pinned_accesses.saturating_add(1);
                    } else {
                        self.dyn_eids_scratch.push(eid);
                    }
                }
                if !self.dyn_eids_scratch.is_empty() {
                    self.policy.record_and_plan_promotions(
                        il,
                        &self.dyn_eids_scratch,
                        eff_allow_promote,
                        step_ring_budget,
                        decay,
                        eff_hysteresis,
                    )
                } else {
                    Vec::new()
                }
            }
        } else {
            self.policy.record_and_plan_promotions(
                il,
                eids,
                eff_allow_promote,
                step_ring_budget,
                decay,
                eff_hysteresis,
            )
        };
        self.hits = self.policy.hits.saturating_add(self.pinned_hits);
        self.accesses = self.policy.accesses.saturating_add(self.pinned_accesses);
        self.swaps = self.policy.swaps;
        self.cross_layer_swaps = self.policy.cross_layer_swaps;

        for cmd in cmds {
            let mut free_idx = None;
            let n_ring = self.vprom_ring.len();
            for step in 0..n_ring {
                let r = (self.vprom_cursor + step) % n_ring;
                if self.vprom_ring[r].pending.is_none() {
                    free_idx = Some(r);
                    self.vprom_cursor = (r + 1) % n_ring;
                    break;
                }
            }
            let Some(ridx) = free_idx else {
                break;
            };

            let pidx = cmd.pool_idx;
            let min_slot = cmd.slot;
            let miss_e = cmd.new_eid;
            let lr = &moe.layers[il];
            let lo = self.layer_offsets[il];
            let slot_byte_off = min_slot * lo.slot_stride;

            let vprom = &mut self.vprom_ring[ridx];
            vprom.already_soa16 = false;
            vprom.ev_evict_safe.record(compute_stream)?;
            self.copy_stream.wait_event(&vprom.ev_evict_safe)?;

            let mut used_r4_dma = false;
            if self.vcache_r4_dma {
                if let (Some(hooks), Some(ref stage), Some(r4)) = (
                    r4_hooks,
                    self.vprom_r4_stage.as_ref(),
                    moe.lookup_r4_ready(il, miss_e),
                ) {
                    let r4_layout_ok = !(moe.r4_iq1m_nolut()
                        && (lr.gate_ty == GgmlType::IQ1_M
                            || lr.up_ty == GgmlType::IQ1_M
                            || lr.down_ty == GgmlType::IQ1_M));
                    let aligned_dims = (hooks.ff_exp & 15) == 0
                        && (hooks.d & 15) == 0
                        && (hooks.ff_exp & 255) == 0
                        && (hooks.d & 255) == 0;
                    let r4_up_off = align256(r4.gate_bytes);
                    let r4_down_off = r4_up_off + align256(r4.up_bytes);
                    let r4_total = r4_down_off + align256(r4.down_bytes);
                    if r4.is_valid()
                        && r4_layout_ok
                        && aligned_dims
                        && hooks.func_for(lr.gate_ty).is_some()
                        && hooks.func_for(lr.up_ty).is_some()
                        && hooks.func_for(lr.down_ty).is_some()
                        && r4_total <= stage.bytes()
                    {
                        let r4_pinned = self.r4_zero_copy_safe
                            && self.pinned_dma.is_ptr_pinned(r4.gate_ptr, r4.gate_bytes)
                            && self.pinned_dma.is_ptr_pinned(r4.up_ptr, r4.up_bytes)
                            && self.pinned_dma.is_ptr_pinned(r4.down_ptr, r4.down_bytes);
                        if r4_pinned {
                            // SAFETY: Zone-A _R4 slab is registered pinned host memory with eviction age >= 64 epochs, outliving copy_stream DMA.
                            unsafe {
                                stage.upload_at_async_raw(
                                    0,
                                    r4.gate_ptr,
                                    r4.gate_bytes,
                                    &self.copy_stream,
                                )?;
                                stage.upload_at_async_raw(
                                    r4_up_off,
                                    r4.up_ptr,
                                    r4.up_bytes,
                                    &self.copy_stream,
                                )?;
                                stage.upload_at_async_raw(
                                    r4_down_off,
                                    r4.down_ptr,
                                    r4.down_bytes,
                                    &self.copy_stream,
                                )?;
                            }
                            self.zero_copy_promotes += 1;
                            used_r4_dma = true;
                        } else if r4_total <= vprom.pin.bytes() {
                            struct R4CopyCtx {
                                gate_src: usize,
                                up_src: usize,
                                down_src: usize,
                                gate_len: usize,
                                up_len: usize,
                                down_len: usize,
                                dst_base: usize,
                                up_off: usize,
                                down_off: usize,
                            }
                            let pctx = R4CopyCtx {
                                gate_src: r4.gate_ptr as usize,
                                up_src: r4.up_ptr as usize,
                                down_src: r4.down_ptr as usize,
                                gate_len: r4.gate_bytes,
                                up_len: r4.up_bytes,
                                down_len: r4.down_bytes,
                                dst_base: vprom.pin.as_mut_ptr() as usize,
                                up_off: r4_up_off,
                                down_off: r4_down_off,
                            };
                            // SAFETY: each tid in 0..12 copies disjoint Zone-A _R4 byte ranges into vprom.pin before DMA.
                            pool.parallel_for(12, &pctx, |c, tid| unsafe {
                                for (src_b, dst_off, len) in [
                                    (c.gate_src, 0usize, c.gate_len),
                                    (c.up_src, c.up_off, c.up_len),
                                    (c.down_src, c.down_off, c.down_len),
                                ] {
                                    let s = tid * len / 12;
                                    let e = (tid + 1) * len / 12;
                                    if e > s {
                                        core::ptr::copy_nonoverlapping(
                                            (src_b as *const u8).add(s),
                                            (c.dst_base as *mut u8).add(dst_off + s),
                                            e - s,
                                        );
                                    }
                                }
                            });
                            // SAFETY: vprom.pin is pinned host memory reserved until vprom.ev_done completes.
                            unsafe {
                                stage.upload_at_async_raw(
                                    0,
                                    vprom.pin.as_ptr(),
                                    r4_total,
                                    &self.copy_stream,
                                )?;
                            }
                            used_r4_dma = true;
                        }

                        if used_r4_dma {
                            let stage_dev = stage.as_device_ptr();
                            let slab_dev = self.slabs[pidx].as_device_ptr() + slot_byte_off as u64;
                            hooks.launch_r4_to_soa16(
                                lr.gate_ty,
                                stage_dev,
                                slab_dev + lo.gate_off as u64,
                                hooks.ff_exp,
                                hooks.d,
                                &self.copy_stream,
                            )?;
                            hooks.launch_r4_to_soa16(
                                lr.up_ty,
                                stage_dev + r4_up_off as u64,
                                slab_dev + lo.up_off as u64,
                                hooks.ff_exp,
                                hooks.d,
                                &self.copy_stream,
                            )?;
                            hooks.launch_r4_to_soa16(
                                lr.down_ty,
                                stage_dev + r4_down_off as u64,
                                slab_dev + lo.down_off as u64,
                                hooks.d,
                                hooks.ff_exp,
                                &self.copy_stream,
                            )?;
                            vprom.already_soa16 = true;
                            self.r4_dma_promotes += 1;
                        }
                    }
                }
            }

            if !used_r4_dma {
                // SAFETY: miss_e < n_expert stays within the live GGUF mmap backing moe.layers[il].
                let (gate_src, up_src, down_src) = unsafe {
                    (
                        lr.gate_ptr.add(miss_e * lr.gate_mat_bytes),
                        lr.up_ptr.add(miss_e * lr.up_mat_bytes),
                        lr.down_ptr.add(miss_e * lr.down_mat_bytes),
                    )
                };

                let can_zero_copy = self.pinned_dma.is_ptr_pinned(gate_src, lr.gate_mat_bytes)
                    && self.pinned_dma.is_ptr_pinned(up_src, lr.up_mat_bytes)
                    && self.pinned_dma.is_ptr_pinned(down_src, lr.down_mat_bytes);

                if can_zero_copy {
                    let slab = &self.slabs[pidx];
                    // SAFETY: gate/up/down_src are registered pinned host regions backed by live GGUF mmaps outliving copy_stream.
                    unsafe {
                        slab.upload_at_async_raw(
                            slot_byte_off + lo.gate_off,
                            gate_src,
                            lr.gate_mat_bytes,
                            &self.copy_stream,
                        )?;
                        slab.upload_at_async_raw(
                            slot_byte_off + lo.up_off,
                            up_src,
                            lr.up_mat_bytes,
                            &self.copy_stream,
                        )?;
                        slab.upload_at_async_raw(
                            slot_byte_off + lo.down_off,
                            down_src,
                            lr.down_mat_bytes,
                            &self.copy_stream,
                        )?;
                    }
                    self.zero_copy_promotes += 1;
                } else {
                    struct PromCopyCtx {
                        gate_src: usize,
                        up_src: usize,
                        down_src: usize,
                        gate_len: usize,
                        up_len: usize,
                        down_len: usize,
                        dst_base: usize,
                        up_off: usize,
                        down_off: usize,
                    }
                    let pctx = PromCopyCtx {
                        gate_src: gate_src as usize,
                        up_src: up_src as usize,
                        down_src: down_src as usize,
                        gate_len: lr.gate_mat_bytes,
                        up_len: lr.up_mat_bytes,
                        down_len: lr.down_mat_bytes,
                        dst_base: vprom.pin.as_mut_ptr() as usize,
                        up_off: lo.up_off,
                        down_off: lo.down_off,
                    };
                    // SAFETY: each tid in 0..12 copies disjoint byte ranges into vprom.pin before DMA.
                    pool.parallel_for(12, &pctx, |c, tid| unsafe {
                        for (src_b, dst_off, len) in [
                            (c.gate_src, 0usize, c.gate_len),
                            (c.up_src, c.up_off, c.up_len),
                            (c.down_src, c.down_off, c.down_len),
                        ] {
                            let s = tid * len / 12;
                            let e = (tid + 1) * len / 12;
                            if e > s {
                                core::ptr::copy_nonoverlapping(
                                    (src_b as *const u8).add(s),
                                    (c.dst_base as *mut u8).add(dst_off + s),
                                    e - s,
                                );
                            }
                        }
                    });
                    // SAFETY: vprom.pin is pinned host memory reserved until vprom.ev_done completes.
                    unsafe {
                        self.slabs[pidx].upload_at_async_raw(
                            slot_byte_off,
                            vprom.pin.as_ptr(),
                            lo.slot_stride,
                            &self.copy_stream,
                        )?;
                    }
                }
            }

            vprom.ev_done.record(&self.copy_stream)?;
            vprom.pending = Some(cmd);
        }
        Ok(())
    }

    pub fn sync_copy_stream(&self) -> Result<(), String> {
        if self.enabled {
            self.copy_stream.synchronize()
        } else {
            Ok(())
        }
    }

    pub fn hit_rate_pct(&self) -> f64 {
        if self.accesses == 0 {
            0.0
        } else {
            (self.hits as f64) * 100.0 / (self.accesses as f64)
        }
    }
}

impl Drop for Dsv41Vcache {
    fn drop(&mut self) {
        let _ = self.copy_stream.synchronize();
    }
}
