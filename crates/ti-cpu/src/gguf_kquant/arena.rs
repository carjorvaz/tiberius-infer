use crate::worker_pool::PinnedWorkerPool;

pub const HUGE_PAGE_1GIB: usize = 1024 * 1024 * 1024;
pub const HUGETLB_1G_MAX_WASTE_BYTES: usize = 256 * 1024 * 1024;
pub const DEFAULT_ZONE_A_CAP_BYTES: usize = 122 * 1024 * 1024 * 1024;
const SLOT_ALIGN: usize = 64;

#[inline]
pub const fn plan_kquant_hugetlb_1g_bytes(
    capacity: usize,
    max_zone_a_bytes: usize,
    enabled: bool,
) -> Option<usize> {
    if !enabled || capacity < HUGE_PAGE_1GIB || capacity > max_zone_a_bytes {
        return None;
    }
    let rem = capacity % HUGE_PAGE_1GIB;
    if rem == 0 {
        return Some(capacity);
    }
    let waste = HUGE_PAGE_1GIB - rem;
    if waste > HUGETLB_1G_MAX_WASTE_BYTES {
        return None;
    }
    let Some(rounded) = capacity.checked_add(waste) else {
        return None;
    };
    if rounded <= max_zone_a_bytes {
        Some(rounded)
    } else {
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZoneASlot {
    pub offset: usize,
    pub len: usize,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64", not(miri)))]
mod os_zone_a {
    use std::ffi::{c_int, c_void};

    const HUGE_PAGE_2MIB: usize = 2 * 1024 * 1024;
    const PROT_READ_WRITE: c_int = 0x3;
    const MAP_PRIVATE_ANON: c_int = 0x22;
    const MAP_HUGETLB: c_int = 0x40000;
    const MAP_HUGE_1GB: c_int = 30 << 26;
    const MAP_FAILED: *mut c_void = !0usize as *mut c_void;
    const MADV_HUGEPAGE: c_int = 14;
    const SYS_MBIND: isize = 237;
    const MPOL_BIND: usize = 2;
    const MPOL_MF_STRICT_MOVE: usize = 3;

    extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
        fn syscall(num: isize, ...) -> isize;
    }

    fn node0_has_free_hugetlb_1g_pages(needed_pages: usize) -> bool {
        if !std::path::Path::new("/sys/devices/system/node/node1").exists() {
            return true;
        }
        std::fs::read_to_string(
            "/sys/devices/system/node/node0/hugepages/hugepages-1048576kB/free_hugepages",
        )
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .is_some_and(|n| n >= needed_pages)
    }

    pub struct ZoneAStorage {
        raw_ptr: *mut u8,
        raw_len: usize,
        aligned_ptr: *mut u8,
        usable_len: usize,
        node0_bound: bool,
        hugepages_advised: bool,
        is_hugetlb_1g: bool,
    }

    // SAFETY: ZoneAStorage uniquely owns its anonymous mmap region and never aliases it.
    unsafe impl Send for ZoneAStorage {}
    // SAFETY: Shared references expose immutable slices only.
    unsafe impl Sync for ZoneAStorage {}

    impl ZoneAStorage {
        pub fn alloc(
            capacity: usize,
            max_zone_a_bytes: usize,
            strict_node0: bool,
            hugetlb_1g: bool,
        ) -> Result<Self, String> {
            if let Some(raw_len_1g) =
                super::plan_kquant_hugetlb_1g_bytes(capacity, max_zone_a_bytes, hugetlb_1g)
            {
                let needed_pages = raw_len_1g / super::HUGE_PAGE_1GIB;
                if node0_has_free_hugetlb_1g_pages(needed_pages) {
                    // SAFETY: Anonymous private 1GiB HugeTLB mmap with exact 1GiB-multiple length.
                    let raw = unsafe {
                        mmap(
                            core::ptr::null_mut(),
                            raw_len_1g,
                            PROT_READ_WRITE,
                            MAP_PRIVATE_ANON | MAP_HUGETLB | MAP_HUGE_1GB,
                            -1,
                            0,
                        )
                    };
                    if raw != MAP_FAILED && !raw.is_null() {
                        let nodemask: u64 = 1u64;
                        // SAFETY: SYS_mbind(237) binds the 1GiB HugeTLB range to NUMA node 0 before first touch.
                        let bind_rc = unsafe {
                            syscall(
                                SYS_MBIND,
                                raw,
                                raw_len_1g,
                                MPOL_BIND,
                                &nodemask as *const u64,
                                64usize,
                                MPOL_MF_STRICT_MOVE,
                            )
                        };
                        let node0_bound = bind_rc == 0;
                        if !strict_node0 || node0_bound {
                            return Ok(Self {
                                raw_ptr: raw as *mut u8,
                                raw_len: raw_len_1g,
                                aligned_ptr: raw as *mut u8,
                                usable_len: raw_len_1g,
                                node0_bound,
                                hugepages_advised: false,
                                is_hugetlb_1g: true,
                            });
                        }
                        // SAFETY: raw was returned by mmap with exact 1GiB-multiple raw_len_1g before THP fallback.
                        unsafe {
                            let _ = munmap(raw, raw_len_1g);
                        }
                    }
                }
            }

            let align_2m = capacity >= HUGE_PAGE_2MIB;
            let usable_len = if align_2m {
                capacity
                    .checked_add(HUGE_PAGE_2MIB - 1)
                    .map(|v| v & !(HUGE_PAGE_2MIB - 1))
                    .ok_or_else(|| "ZoneAStorage 2MiB alignment overflow".to_string())?
            } else {
                capacity.max(4096)
            };
            let raw_len = if align_2m {
                usable_len
                    .checked_add(HUGE_PAGE_2MIB)
                    .ok_or_else(|| "ZoneAStorage mmap length overflow".to_string())?
            } else {
                usable_len
            };

            // SAFETY: Anonymous private mmap with null hint and fd=-1 is valid on Linux.
            let raw = unsafe {
                mmap(
                    core::ptr::null_mut(),
                    raw_len,
                    PROT_READ_WRITE,
                    MAP_PRIVATE_ANON,
                    -1,
                    0,
                )
            };
            if raw == MAP_FAILED || raw.is_null() {
                return Err(format!("ZoneAStorage mmap({raw_len}) failed"));
            }

            let raw_addr = raw as usize;
            let aligned_addr = if align_2m {
                (raw_addr + (HUGE_PAGE_2MIB - 1)) & !(HUGE_PAGE_2MIB - 1)
            } else {
                raw_addr
            };
            let aligned_ptr = aligned_addr as *mut u8;

            // SAFETY: aligned_ptr..aligned_ptr+usable_len lies within raw..raw+raw_len.
            let madv_rc = unsafe { madvise(aligned_ptr as *mut c_void, usable_len, MADV_HUGEPAGE) };
            let nodemask: u64 = 1u64;
            // SAFETY: SYS_mbind(237) binds aligned_ptr..aligned_ptr+usable_len to NUMA node 0.
            let bind_rc = unsafe {
                syscall(
                    SYS_MBIND,
                    aligned_ptr as *mut c_void,
                    usable_len,
                    MPOL_BIND,
                    &nodemask as *const u64,
                    64usize,
                    MPOL_MF_STRICT_MOVE,
                )
            };
            let node0_bound = bind_rc == 0;
            if strict_node0 && !node0_bound {
                // SAFETY: raw was returned by mmap with raw_len and is unmapped on error.
                unsafe {
                    let _ = munmap(raw, raw_len);
                }
                return Err(format!(
                    "ZoneAStorage strict NUMA Node-0 MPOL_BIND failed (rc={bind_rc})"
                ));
            }
            Ok(Self {
                raw_ptr: raw as *mut u8,
                raw_len,
                aligned_ptr,
                usable_len,
                node0_bound,
                hugepages_advised: madv_rc == 0,
                is_hugetlb_1g: false,
            })
        }

        #[inline]
        pub fn as_slice(&self) -> &[u8] {
            // SAFETY: aligned_ptr..aligned_ptr+usable_len is exclusively owned readable memory.
            unsafe { core::slice::from_raw_parts(self.aligned_ptr, self.usable_len) }
        }

        #[inline]
        pub fn as_mut_slice(&mut self) -> &mut [u8] {
            // SAFETY: aligned_ptr..aligned_ptr+usable_len is exclusively owned writable memory.
            unsafe { core::slice::from_raw_parts_mut(self.aligned_ptr, self.usable_len) }
        }

        #[inline]
        pub fn len(&self) -> usize {
            self.usable_len
        }

        #[inline]
        pub fn node0_bound(&self) -> bool {
            self.node0_bound
        }

        #[inline]
        pub fn hugepages_advised(&self) -> bool {
            self.hugepages_advised
        }

        #[inline]
        pub fn is_hugetlb_1g(&self) -> bool {
            self.is_hugetlb_1g
        }
    }

    impl Drop for ZoneAStorage {
        fn drop(&mut self) {
            if !self.raw_ptr.is_null() && self.raw_len > 0 {
                // SAFETY: raw_ptr was returned by mmap with raw_len and is unmapped once on drop.
                unsafe {
                    let _ = munmap(self.raw_ptr as *mut c_void, self.raw_len);
                }
            }
        }
    }
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64", not(miri))))]
mod os_zone_a {
    pub struct ZoneAStorage {
        buf: Vec<u8>,
    }

    impl ZoneAStorage {
        pub fn alloc(
            capacity: usize,
            _max_zone_a_bytes: usize,
            _strict_node0: bool,
            _hugetlb_1g: bool,
        ) -> Result<Self, String> {
            Ok(Self {
                buf: vec![0u8; capacity.max(64)],
            })
        }

        #[inline]
        pub fn as_slice(&self) -> &[u8] {
            &self.buf
        }

        #[inline]
        pub fn as_mut_slice(&mut self) -> &mut [u8] {
            &mut self.buf
        }

        #[inline]
        pub fn len(&self) -> usize {
            self.buf.len()
        }

        #[inline]
        pub fn node0_bound(&self) -> bool {
            false
        }

        #[inline]
        pub fn hugepages_advised(&self) -> bool {
            false
        }

        #[inline]
        pub fn is_hugetlb_1g(&self) -> bool {
            false
        }
    }
}

pub struct ZoneAKQuantArena {
    storage: os_zone_a::ZoneAStorage,
    max_zone_a_bytes: usize,
    used_bytes: usize,
}

impl ZoneAKQuantArena {
    pub fn new(
        capacity_bytes: usize,
        max_zone_a_bytes: usize,
        strict_node0: bool,
        hugetlb_1g: bool,
    ) -> Result<Self, String> {
        if capacity_bytes == 0 {
            return Err("ZoneAKQuantArena: capacity_bytes must be > 0".to_string());
        }
        if capacity_bytes > max_zone_a_bytes {
            return Err(format!(
                "ZoneAKQuantArena: capacity {capacity_bytes} exceeds cap {max_zone_a_bytes}"
            ));
        }
        let storage = os_zone_a::ZoneAStorage::alloc(
            capacity_bytes,
            max_zone_a_bytes,
            strict_node0,
            hugetlb_1g,
        )?;
        Ok(Self {
            storage,
            max_zone_a_bytes,
            used_bytes: 0,
        })
    }

    pub fn alloc_slot(&mut self, len: usize) -> Result<ZoneASlot, String> {
        let aligned_off = self
            .used_bytes
            .checked_add(SLOT_ALIGN - 1)
            .map(|v| v & !(SLOT_ALIGN - 1))
            .ok_or_else(|| "ZoneAKQuantArena: offset alignment overflow".to_string())?;
        let end = aligned_off
            .checked_add(len)
            .ok_or_else(|| "ZoneAKQuantArena: slot end overflow".to_string())?;
        if end > self.storage.len() {
            return Err(format!(
                "ZoneAKQuantArena: out of space (need {end} > cap {})",
                self.storage.len()
            ));
        }
        self.used_bytes = end;
        Ok(ZoneASlot {
            offset: aligned_off,
            len,
        })
    }

    #[inline]
    pub fn slot_bytes(&self, slot: ZoneASlot) -> &[u8] {
        &self.storage.as_slice()[slot.offset..slot.offset + slot.len]
    }

    #[inline]
    pub fn slot_bytes_mut(&mut self, slot: ZoneASlot) -> &mut [u8] {
        &mut self.storage.as_mut_slice()[slot.offset..slot.offset + slot.len]
    }

    pub fn fill_disjoint_slots_parallel<F>(
        &mut self,
        pool: Option<&PinnedWorkerPool>,
        slots: &[ZoneASlot],
        f: F,
    ) -> Result<(), String>
    where
        F: Fn(usize, &mut [u8]) -> Result<(), String> + Sync,
    {
        if slots.is_empty() {
            return Ok(());
        }
        let cap = self.storage.len();
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(slots.len());
        for (idx, &slot) in slots.iter().enumerate() {
            let end = slot.offset.checked_add(slot.len).ok_or_else(|| {
                format!("ZoneAKQuantArena::fill_disjoint_slots_parallel: slot[{idx}] overflow")
            })?;
            if end > cap {
                return Err(format!(
                    "ZoneAKQuantArena::fill_disjoint_slots_parallel: slot[{idx}] end {end} > cap {cap}"
                ));
            }
            if slot.len > 0 {
                ranges.push((slot.offset, end));
            }
        }
        ranges.sort_unstable_by_key(|&(start, _)| start);
        for w in ranges.windows(2) {
            if w[0].1 > w[1].0 {
                return Err(format!(
                    "ZoneAKQuantArena::fill_disjoint_slots_parallel: overlapping slots [{}, {}) and [{}, {})",
                    w[0].0, w[0].1, w[1].0, w[1].1
                ));
            }
        }

        if let Some(wp) = pool.filter(|p| p.n_threads() > 1 && slots.len() > 1) {
            struct SyncMutPtr<T>(*mut T);
            // SAFETY: Disjoint slot ranges validated above guarantee non-aliasing per-index writes.
            unsafe impl<T> Send for SyncMutPtr<T> {}
            // SAFETY: Each parallel_for worker accesses only its own exclusive index and byte range.
            unsafe impl<T> Sync for SyncMutPtr<T> {}

            let mut errs: Vec<Option<String>> = vec![None; slots.len()];
            let base_ptr = self.storage.as_mut_slice().as_mut_ptr();

            struct Ctx<'a, F> {
                base: SyncMutPtr<u8>,
                slots: &'a [ZoneASlot],
                f: &'a F,
                errs: SyncMutPtr<Option<String>>,
            }

            fn worker<F: Fn(usize, &mut [u8]) -> Result<(), String> + Sync>(
                ctx: &Ctx<'_, F>,
                idx: usize,
            ) {
                let slot = ctx.slots[idx];
                // SAFETY: All non-empty slots were checked in-bounds and mutually disjoint above.
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(ctx.base.0.add(slot.offset), slot.len)
                };
                if let Err(e) = (ctx.f)(idx, dst) {
                    // SAFETY: idx < slots.len() owns its unique error slot.
                    unsafe {
                        *ctx.errs.0.add(idx) = Some(e);
                    }
                }
            }

            let ctx = Ctx {
                base: SyncMutPtr(base_ptr),
                slots,
                f: &f,
                errs: SyncMutPtr(errs.as_mut_ptr()),
            };
            wp.parallel_for(slots.len(), &ctx, worker::<F>);
            for err in errs.into_iter().flatten() {
                return Err(err);
            }
            return Ok(());
        }

        for (idx, &slot) in slots.iter().enumerate() {
            f(idx, self.slot_bytes_mut(slot))?;
        }
        Ok(())
    }

    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.storage.len()
    }

    #[inline]
    pub fn max_zone_a_bytes(&self) -> usize {
        self.max_zone_a_bytes
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    #[inline]
    pub fn node0_bound(&self) -> bool {
        self.storage.node0_bound()
    }

    #[inline]
    pub fn hugepages_advised(&self) -> bool {
        self.storage.hugepages_advised()
    }

    #[inline]
    pub fn is_hugetlb_1g(&self) -> bool {
        self.storage.is_hugetlb_1g()
    }
}
