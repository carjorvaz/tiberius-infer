use ti_engram::{dequant_gguf_engram_row, mix64, GgufEngramReader};

use crate::gguf::config::HY4_GGUF_MAX_ENGRAM_NODE1_CACHE_MB;

const TAG_BYTES: usize = 8;

#[cfg(all(target_os = "linux", target_arch = "x86_64", not(miri)))]
mod os_node1 {
    use std::ffi::{c_int, c_void};

    const HUGE_PAGE_2MIB: usize = 2 * 1024 * 1024;
    const PROT_READ_WRITE: c_int = 0x3;
    const MAP_PRIVATE_ANON: c_int = 0x22;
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

    pub struct Node1Storage {
        raw_ptr: *mut u8,
        raw_len: usize,
        aligned_ptr: *mut u8,
        usable_len: usize,
        node1_bound: bool,
    }

    // SAFETY: Node1Storage uniquely owns its anonymous mmap region and never aliases it.
    unsafe impl Send for Node1Storage {}
    // SAFETY: Shared references expose immutable slices only.
    unsafe impl Sync for Node1Storage {}

    impl Node1Storage {
        pub fn alloc(capacity_bytes: usize) -> Result<Self, String> {
            let align_2m = capacity_bytes >= HUGE_PAGE_2MIB;
            let mapped_usable = if align_2m {
                capacity_bytes
                    .checked_add(HUGE_PAGE_2MIB - 1)
                    .map(|v| v & !(HUGE_PAGE_2MIB - 1))
                    .ok_or_else(|| "Node1Storage 2MiB alignment overflow".to_string())?
            } else {
                capacity_bytes.max(4096)
            };
            let raw_len = if align_2m {
                mapped_usable
                    .checked_add(HUGE_PAGE_2MIB)
                    .ok_or_else(|| "Node1Storage mmap length overflow".to_string())?
            } else {
                mapped_usable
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
                return Err(format!("Node1Storage mmap({raw_len}) failed"));
            }

            let raw_addr = raw as usize;
            let aligned_addr = if align_2m {
                (raw_addr + (HUGE_PAGE_2MIB - 1)) & !(HUGE_PAGE_2MIB - 1)
            } else {
                raw_addr
            };
            let aligned_ptr = aligned_addr as *mut u8;

            // SAFETY: aligned_ptr..aligned_ptr+mapped_usable lies strictly within raw..raw+raw_len.
            let _ = unsafe { madvise(aligned_ptr as *mut c_void, mapped_usable, MADV_HUGEPAGE) };

            let node1_bound = if std::path::Path::new("/sys/devices/system/node/node1").exists() {
                let nodemask: u64 = 1u64 << 1;
                // SAFETY: SYS_mbind(237) binds aligned_ptr..aligned_ptr+mapped_usable to NUMA node 1 before first touch.
                let rc = unsafe {
                    syscall(
                        SYS_MBIND,
                        aligned_ptr as *mut c_void,
                        mapped_usable,
                        MPOL_BIND,
                        &nodemask as *const u64,
                        64usize,
                        MPOL_MF_STRICT_MOVE,
                    )
                };
                rc == 0
            } else {
                false
            };

            Ok(Self {
                raw_ptr: raw as *mut u8,
                raw_len,
                aligned_ptr,
                usable_len: capacity_bytes,
                node1_bound,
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
        pub fn node1_bound(&self) -> bool {
            self.node1_bound
        }
    }

    impl Drop for Node1Storage {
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
mod os_node1 {
    pub struct Node1Storage {
        buf: Vec<u8>,
    }

    impl Node1Storage {
        pub fn alloc(capacity_bytes: usize) -> Result<Self, String> {
            Ok(Self {
                buf: vec![0u8; capacity_bytes],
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
        pub fn node1_bound(&self) -> bool {
            false
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EngramCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub occupied_slots: usize,
    pub n_slots: usize,
    pub capacity_bytes: usize,
    pub node1_bound: bool,
}

pub struct EngramNode1Cache {
    storage: os_node1::Node1Storage,
    row_bytes: usize,
    slot_stride: usize,
    n_slots: usize,
    slot_mask: usize,
    capacity_bytes: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
    occupied_slots: usize,
    miss_out_idx: Vec<usize>,
    miss_row_ids: Vec<u64>,
    miss_raw_buf: Vec<u8>,
}

impl EngramNode1Cache {
    pub fn new(budget_bytes: usize, row_bytes: usize) -> Result<Self, String> {
        if row_bytes == 0 {
            return Err("EngramNode1Cache: row_bytes must be > 0".to_string());
        }
        let max_bytes = HY4_GGUF_MAX_ENGRAM_NODE1_CACHE_MB
            .checked_mul(1024 * 1024)
            .ok_or_else(|| "EngramNode1Cache: max budget overflow".to_string())?;
        if budget_bytes > max_bytes {
            return Err(format!(
                "EngramNode1Cache: budget_bytes {budget_bytes} exceeds cap {max_bytes}"
            ));
        }
        let raw_slot = TAG_BYTES
            .checked_add(row_bytes)
            .ok_or_else(|| "EngramNode1Cache: slot stride overflow".to_string())?;
        let slot_stride = raw_slot
            .checked_add(7)
            .map(|v| v & !7)
            .ok_or_else(|| "EngramNode1Cache: aligned slot stride overflow".to_string())?;
        let max_slots = budget_bytes / slot_stride;
        if max_slots == 0 {
            return Err(format!(
                "EngramNode1Cache: budget_bytes {budget_bytes} too small for slot_stride {slot_stride}"
            ));
        }
        let n_slots = 1usize << (usize::BITS - 1 - max_slots.leading_zeros());
        let capacity_bytes = n_slots
            .checked_mul(slot_stride)
            .ok_or_else(|| "EngramNode1Cache: capacity_bytes overflow".to_string())?;
        let storage = os_node1::Node1Storage::alloc(capacity_bytes)?;
        Ok(Self {
            storage,
            row_bytes,
            slot_stride,
            n_slots,
            slot_mask: n_slots - 1,
            capacity_bytes,
            hits: 0,
            misses: 0,
            evictions: 0,
            occupied_slots: 0,
            miss_out_idx: Vec::new(),
            miss_row_ids: Vec::new(),
            miss_raw_buf: Vec::new(),
        })
    }

    pub fn from_mb(budget_mb: usize, row_bytes: usize) -> Result<Option<Self>, String> {
        if budget_mb == 0 {
            return Ok(None);
        }
        if budget_mb > HY4_GGUF_MAX_ENGRAM_NODE1_CACHE_MB {
            return Err(format!(
                "EngramNode1Cache: budget_mb {budget_mb} exceeds cap {HY4_GGUF_MAX_ENGRAM_NODE1_CACHE_MB}"
            ));
        }
        let budget_bytes = budget_mb
            .checked_mul(1024 * 1024)
            .ok_or_else(|| "EngramNode1Cache: budget_mb byte overflow".to_string())?;
        Self::new(budget_bytes, row_bytes).map(Some)
    }

    #[inline]
    pub fn slot_stride(&self) -> usize {
        self.slot_stride
    }

    #[inline]
    pub fn n_slots(&self) -> usize {
        self.n_slots
    }

    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }

    #[inline]
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    #[inline]
    pub fn node1_bound(&self) -> bool {
        self.storage.node1_bound()
    }

    #[inline]
    pub fn stats(&self) -> EngramCacheStats {
        EngramCacheStats {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            occupied_slots: self.occupied_slots,
            n_slots: self.n_slots,
            capacity_bytes: self.capacity_bytes,
            node1_bound: self.storage.node1_bound(),
        }
    }

    #[inline]
    pub fn reset_stats(&mut self) {
        self.hits = 0;
        self.misses = 0;
        self.evictions = 0;
    }

    pub fn clear(&mut self) {
        self.storage.as_mut_slice().fill(0);
        self.occupied_slots = 0;
        self.reset_stats();
    }

    #[inline]
    fn slot_offset(&self, row_id: u64) -> usize {
        let slot = (mix64(row_id) as usize) & self.slot_mask;
        slot * self.slot_stride
    }

    #[inline]
    fn read_tag_at(buf: &[u8], off: usize) -> u64 {
        u64::from_le_bytes([
            buf[off],
            buf[off + 1],
            buf[off + 2],
            buf[off + 3],
            buf[off + 4],
            buf[off + 5],
            buf[off + 6],
            buf[off + 7],
        ])
    }

    #[inline]
    fn write_tag_at(buf: &mut [u8], off: usize, tag: u64) {
        buf[off..off + TAG_BYTES].copy_from_slice(&tag.to_le_bytes());
    }

    pub fn lookup_raw(&mut self, row_id: u64) -> Option<&[u8]> {
        let Some(tag) = row_id.checked_add(1) else {
            self.misses = self.misses.saturating_add(1);
            return None;
        };
        let off = self.slot_offset(row_id);
        let stored = Self::read_tag_at(self.storage.as_slice(), off);
        if stored == tag {
            self.hits = self.hits.saturating_add(1);
            let start = off + TAG_BYTES;
            Some(&self.storage.as_slice()[start..start + self.row_bytes])
        } else {
            self.misses = self.misses.saturating_add(1);
            None
        }
    }

    pub fn insert_raw(&mut self, row_id: u64, raw: &[u8]) -> Result<(), String> {
        let tag = row_id
            .checked_add(1)
            .ok_or_else(|| "EngramNode1Cache::insert_raw: row_id u64::MAX reserved".to_string())?;
        if raw.len() != self.row_bytes {
            return Err(format!(
                "EngramNode1Cache::insert_raw: raw len {} != row_bytes {}",
                raw.len(),
                self.row_bytes
            ));
        }
        let off = self.slot_offset(row_id);
        let buf = self.storage.as_mut_slice();
        let prev = Self::read_tag_at(buf, off);
        if prev == 0 {
            self.occupied_slots = self.occupied_slots.saturating_add(1);
        } else if prev != tag {
            self.evictions = self.evictions.saturating_add(1);
        }
        Self::write_tag_at(buf, off, tag);
        let start = off + TAG_BYTES;
        buf[start..start + self.row_bytes].copy_from_slice(raw);
        Ok(())
    }

    pub fn fetch_dequant_f32(
        &mut self,
        reader: &GgufEngramReader,
        row_ids: &[u64],
        valid: &[u8],
        out_f32: &mut [f32],
    ) -> Result<(), String> {
        if reader.row_bytes() != self.row_bytes {
            return Err(format!(
                "EngramNode1Cache::fetch_dequant_f32: reader row_bytes {} != cache row_bytes {}",
                reader.row_bytes(),
                self.row_bytes
            ));
        }
        if row_ids.len() != valid.len() {
            return Err(format!(
                "EngramNode1Cache::fetch_dequant_f32: row_ids len {} != valid len {}",
                row_ids.len(),
                valid.len()
            ));
        }
        let dim = reader.dim();
        let expected = row_ids
            .len()
            .checked_mul(dim)
            .ok_or_else(|| "EngramNode1Cache::fetch_dequant_f32 len overflow".to_string())?;
        if out_f32.len() != expected {
            return Err(format!(
                "EngramNode1Cache::fetch_dequant_f32: out_f32 len {} != expected {expected}",
                out_f32.len()
            ));
        }
        let dtype = reader.dtype();
        let row_bytes = self.row_bytes;
        let n = row_ids.len();

        self.miss_out_idx.clear();
        self.miss_row_ids.clear();

        {
            let buf = self.storage.as_slice();
            for i in 0..n {
                let dst = &mut out_f32[i * dim..(i + 1) * dim];
                if valid[i] == 0 {
                    dst.fill(0.0);
                    continue;
                }
                let rid = row_ids[i];
                let Some(tag) = rid.checked_add(1) else {
                    return Err(format!(
                        "EngramNode1Cache::fetch_dequant_f32: invalid row_id {rid}"
                    ));
                };
                let off = self.slot_offset(rid);
                if Self::read_tag_at(buf, off) == tag {
                    self.hits = self.hits.saturating_add(1);
                    let raw = &buf[off + TAG_BYTES..off + TAG_BYTES + row_bytes];
                    dequant_gguf_engram_row(dtype, raw, dst)?;
                } else {
                    self.misses = self.misses.saturating_add(1);
                    self.miss_out_idx.push(i);
                    self.miss_row_ids.push(rid);
                }
            }
        }

        let n_miss = self.miss_row_ids.len();
        if n_miss == 0 {
            return Ok(());
        }

        let need_raw = n_miss
            .checked_mul(row_bytes)
            .ok_or_else(|| "EngramNode1Cache: miss_raw_buf overflow".to_string())?;
        if self.miss_raw_buf.len() < need_raw {
            self.miss_raw_buf.resize(need_raw, 0u8);
        }
        reader.fetch_raw(&self.miss_row_ids, &mut self.miss_raw_buf[..need_raw])?;

        for k in 0..n_miss {
            let out_i = self.miss_out_idx[k];
            let rid = self.miss_row_ids[k];
            let raw_start = k * row_bytes;
            let raw_end = raw_start + row_bytes;
            let off = self.slot_offset(rid);
            let tag = rid + 1;
            {
                let buf = self.storage.as_mut_slice();
                let prev = Self::read_tag_at(buf, off);
                if prev == 0 {
                    self.occupied_slots = self.occupied_slots.saturating_add(1);
                } else if prev != tag {
                    self.evictions = self.evictions.saturating_add(1);
                }
                Self::write_tag_at(buf, off, tag);
                let dst_start = off + TAG_BYTES;
                buf[dst_start..dst_start + row_bytes]
                    .copy_from_slice(&self.miss_raw_buf[raw_start..raw_end]);
            }
            let dst = &mut out_f32[out_i * dim..(out_i + 1) * dim];
            dequant_gguf_engram_row(dtype, &self.miss_raw_buf[raw_start..raw_end], dst)?;
        }
        Ok(())
    }
}
