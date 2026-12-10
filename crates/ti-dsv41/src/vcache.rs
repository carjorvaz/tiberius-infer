#[cfg(target_os = "linux")]
use std::ffi::c_void;

use ti_cuda::{
    CudaBuffer, CudaContext, CudaEvent, CudaHostRegistration, CudaPinnedBuffer, CudaStream,
};
use ti_format::gguf::GgmlType;
pub use ti_moe::isa::align256;
pub use ti_moe::vcache_policy::{
    compute_global_slot_allocation, effective_hysteresis, NewlyResidentQueue, PromoteCmd,
    VcacheMode, VcachePolicy, VcachePolicyConfig, DEFAULT_MIN_SLOTS_PER_LAYER,
};

use crate::config::Dsv41RuntimeConfig;
use crate::cpu_iq::Dsv41CpuPool;
use crate::moe::CpuMoeExperts;

pub const DSV41_VRAM_HARD_CAP_BYTES: usize = 20_700usize * 1024 * 1024;
const VPROM_RING_LEN: usize = 40;
const PRELOAD_BATCH: usize = 8;
const HOST_PAGE_SIZE: usize = 4096;

#[cfg(target_os = "linux")]
extern "C" {
    fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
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
}

struct VpromSlot {
    pin: CudaPinnedBuffer,
    ev_evict_safe: CudaEvent,
    ev_done: CudaEvent,
    pending: Option<PromoteCmd>,
}

pub struct Dsv41Vcache {
    pub policy: VcachePolicy,
    slabs: Vec<CudaBuffer>,
    layer_offsets: Vec<LayerSlabOffsets>,
    copy_stream: CudaStream,
    vprom_ring: Vec<VpromSlot>,
    vprom_cursor: usize,
    pinned_dma: PinnedHostDmaRegistry,
    pub mode: VcacheMode,
    pub enabled: bool,
    pub deterministic: bool,
    pub resident_experts: usize,
    pub total_vram_bytes: usize,
    pub hits: u64,
    pub accesses: u64,
    pub swaps: u64,
    pub cross_layer_swaps: u64,
    pub zero_copy_promotes: u64,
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
        let max_swaps_per_layer = rt_cfg.vcache_max_swaps.clamp(1, 6);
        let admit_min_score = rt_cfg.vcache_admit_min_score;
        let ema_decay_override = rt_cfg.vcache_ema_decay_override;
        let deterministic = rt_cfg.deterministic;
        let policy_cfg = VcachePolicyConfig {
            mode,
            min_floor_slots: min_floor,
            max_swaps_per_layer,
            admit_min_score,
            ema_decay_override,
            deterministic,
        };
        let copy_stream = ctx.new_stream()?;
        let (free_b, total_b) = ctx.mem_info()?;
        let used_b = total_b.saturating_sub(free_b);

        let dspark_reserve_bytes = if budget_mib.is_none() {
            match rt_cfg.dspark_gguf.as_deref() {
                Some(p) => match crate::dspark::estimate_dspark_vram_reserve_mib(
                    p,
                    rt_cfg.dspark_prune_vocab,
                ) {
                    Ok(mib) => mib * 1024 * 1024,
                    Err(_) => 800 * 1024 * 1024,
                },
                None => 0,
            }
        } else {
            0
        };
        let eff_hard_cap = DSV41_VRAM_HARD_CAP_BYTES.saturating_sub(dspark_reserve_bytes);
        let target_bytes = match budget_mib {
            Some(0) => 0,
            Some(mib) => {
                let req = mib * 1024 * 1024;
                let max_safe = DSV41_VRAM_HARD_CAP_BYTES.saturating_sub(used_b);
                req.min(max_safe)
            }
            None => eff_hard_cap
                .saturating_sub(used_b)
                .min(free_b.saturating_sub(512 * 1024 * 1024 + dspark_reserve_bytes)),
        };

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

        if target_bytes < max_slot_bytes * n_layers {
            return Ok(Self {
                policy: VcachePolicy::disabled(policy_cfg),
                slabs: Vec::new(),
                layer_offsets: Vec::new(),
                copy_stream,
                vprom_ring: Vec::new(),
                vprom_cursor: 0,
                pinned_dma: PinnedHostDmaRegistry::new(),
                mode,
                enabled: false,
                deterministic,
                resident_experts: 0,
                total_vram_bytes: 0,
                hits: 0,
                accesses: 0,
                swaps: 0,
                cross_layer_swaps: 0,
                zero_copy_promotes: 0,
            });
        }

        let policy = VcachePolicy::new(
            &slot_strides,
            n_expert,
            target_bytes,
            initial_profile,
            policy_cfg,
        );
        let mut slabs = Vec::with_capacity(policy.pools().len());
        let mut total_vram_bytes = 0usize;
        for p in policy.pools() {
            let slab = ctx.alloc_bytes(p.n_slots * p.slot_stride)?;
            total_vram_bytes += slab.bytes();
            slabs.push(slab);
        }
        let resident_experts = policy.resident_experts;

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
            });
        }

        let mut vprom_ring = Vec::with_capacity(VPROM_RING_LEN);
        for _ in 0..VPROM_RING_LEN {
            vprom_ring.push(VpromSlot {
                pin: ctx.alloc_pinned_bytes(max_slot_bytes)?,
                ev_evict_safe: ctx.new_event()?,
                ev_done: ctx.new_event()?,
                pending: None,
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
            layer_offsets,
            copy_stream,
            vprom_ring,
            vprom_cursor: 0,
            pinned_dma,
            mode,
            enabled: true,
            deterministic,
            resident_experts,
            total_vram_bytes,
            hits: 0,
            accesses: 0,
            swaps: 0,
            cross_layer_swaps: 0,
            zero_copy_promotes: 0,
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

    #[inline]
    pub fn pinned_dma_bytes(&self) -> usize {
        self.pinned_dma.registered_bytes
    }

    pub fn per_layer_resident_counts(&self) -> Vec<usize> {
        self.policy.per_layer_resident_counts()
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

    pub fn poll_completions(&mut self, _moe: &CpuMoeExperts) -> Result<(), String> {
        if !self.enabled {
            return Ok(());
        }
        for slot in &mut self.vprom_ring {
            if slot.pending.is_some() && slot.ev_done.query()? {
                if let Some(cmd) = slot.pending.take() {
                    self.policy.complete_promotion(cmd);
                }
            }
        }
        Ok(())
    }

    pub fn drain_newly_resident(&mut self) -> Vec<(usize, usize)> {
        self.policy.drain_newly_resident()
    }

    pub fn first_resident_eids(&self, il: usize, k: usize) -> Vec<usize> {
        self.policy.first_resident_eids(il, k)
    }

    #[inline]
    pub fn lookup(&self, il: usize, eid: usize, moe: &CpuMoeExperts) -> Option<VramExpertLoc> {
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
        if !self.enabled || il >= self.layer_offsets.len() || eids.is_empty() {
            return Ok(());
        }
        self.poll_completions(moe)?;

        let free_ring_slots = self
            .vprom_ring
            .iter()
            .filter(|slot| slot.pending.is_none())
            .count();
        let cmds = self.policy.record_and_plan_promotions(
            il,
            eids,
            allow_promote,
            free_ring_slots,
            decay,
            hysteresis,
        );
        self.hits = self.policy.hits;
        self.accesses = self.policy.accesses;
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

            let vprom = &mut self.vprom_ring[ridx];
            vprom.ev_evict_safe.record(compute_stream)?;
            self.copy_stream.wait_event(&vprom.ev_evict_safe)?;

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

            let slot_byte_off = min_slot * lo.slot_stride;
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
        self.policy.hit_rate_pct()
    }
}

impl Drop for Dsv41Vcache {
    fn drop(&mut self) {
        let _ = self.copy_stream.synchronize();
    }
}
