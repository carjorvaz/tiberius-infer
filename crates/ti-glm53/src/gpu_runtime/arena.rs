use std::collections::BTreeMap;
#[cfg(all(target_os = "linux", not(miri)))]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(all(target_os = "linux", not(miri)))]
use std::sync::OnceLock;
#[cfg(all(target_os = "linux", not(miri)))]
use std::time::Instant;

use ti_cuda::{ScratchArenaBuilder, ScratchArenaLayout, DEFAULT_ARENA_ALIGNMENT};
use ti_format::json::{parse_json, JVal};
use ti_format::safetensors::SafetensorsDtype;

use crate::config::Glm53Config;
use crate::exl3_cpu::Exlr8UnitSlice;
use crate::exl3_loader::TrellisCodebook;
use crate::exl3_math::{decode_safetensors_vec_f32, swizzle_trellis_tiles_8band};

pub const PHASE_DECODE: u64 = 1 << 0;
pub const PHASE_PREFILL: u64 = 1 << 1;
pub const PHASE_MOE_RECON: u64 = 1 << 2;
pub const ZONE_A_DEFAULT_MAX_MIB: usize = 114_688;
pub const ZONE_A_DEFAULT_MAX_BYTES: usize = ZONE_A_DEFAULT_MAX_MIB * 1024 * 1024;
pub const ZONE_A_MAX_UNIT128_PER_EXPERT: usize = 64;

const ZONE_A_ALIGN: usize = 64;
const DEFAULT_OPTANE_TEMP_C: i32 = 58;

#[cfg(all(target_os = "linux", not(miri), target_arch = "x86_64"))]
mod linux_numa {
    use std::ffi::{c_int, c_void};

    const PROT_READ_WRITE: c_int = 0x3;
    const MAP_PRIVATE_ANON: c_int = 0x22;
    const MAP_FAILED: *mut c_void = !0usize as *mut c_void;
    const MADV_HUGEPAGE: c_int = 14;
    const SYS_MBIND: isize = 237;
    const SYS_SET_MEMPOLICY: isize = 238;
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

    pub struct Node0Buffer {
        ptr: *mut u8,
        len: usize,
        node0_bound: bool,
    }

    // SAFETY: Node0Buffer uniquely owns its mmap region and is never aliased across threads.
    unsafe impl Send for Node0Buffer {}
    // SAFETY: Shared references to Node0Buffer expose immutable slices only.
    unsafe impl Sync for Node0Buffer {}

    impl Node0Buffer {
        pub fn alloc(capacity: usize) -> Result<Self, String> {
            let alloc_len = capacity.max(4096);
            // SAFETY: Anonymous private mmap with null hint and fd=-1 is valid on Linux.
            let raw = unsafe {
                mmap(
                    core::ptr::null_mut(),
                    alloc_len,
                    PROT_READ_WRITE,
                    MAP_PRIVATE_ANON,
                    -1,
                    0,
                )
            };
            if raw == MAP_FAILED || raw.is_null() {
                return Err(format!("Zone-A mmap({alloc_len}) failed"));
            }
            // SAFETY: raw..raw+alloc_len is a live anonymous mmap region.
            unsafe {
                let _ = madvise(raw, alloc_len, MADV_HUGEPAGE);
            }
            let nodemask: u64 = 1u64;
            // SAFETY: SYS_mbind(237) binds raw..raw+alloc_len to NUMA node 0 using valid nodemask pointer.
            let rc = unsafe {
                syscall(
                    SYS_MBIND,
                    raw,
                    alloc_len,
                    MPOL_BIND,
                    &nodemask as *const u64,
                    64usize,
                    MPOL_MF_STRICT_MOVE,
                )
            };
            Ok(Self {
                ptr: raw as *mut u8,
                len: alloc_len,
                node0_bound: rc == 0,
            })
        }

        #[inline]
        pub fn as_slice(&self) -> &[u8] {
            // SAFETY: self.ptr..self.ptr+self.len is exclusively owned readable memory.
            unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
        }

        #[inline]
        pub fn as_mut_slice(&mut self) -> &mut [u8] {
            // SAFETY: self.ptr..self.ptr+self.len is exclusively owned writable memory.
            unsafe { core::slice::from_raw_parts_mut(self.ptr, self.len) }
        }

        #[inline]
        pub fn len(&self) -> usize {
            self.len
        }

        #[inline]
        pub fn node0_bound(&self) -> bool {
            self.node0_bound
        }
    }

    impl Drop for Node0Buffer {
        fn drop(&mut self) {
            if !self.ptr.is_null() && self.len > 0 {
                // SAFETY: self.ptr was returned by mmap with self.len and is unmapped once on drop.
                unsafe {
                    let _ = munmap(self.ptr as *mut c_void, self.len);
                }
            }
        }
    }

    pub fn bind_process_memory_node0() -> bool {
        let nodemask: u64 = 1u64;
        // SAFETY: SYS_set_mempolicy(238) binds process/thread allocations to NUMA node 0 via a valid nodemask pointer.
        let rc = unsafe {
            syscall(
                SYS_SET_MEMPOLICY,
                MPOL_BIND,
                &nodemask as *const u64,
                64usize,
            )
        };
        rc == 0
    }
}

#[cfg(not(all(target_os = "linux", not(miri), target_arch = "x86_64")))]
mod linux_numa {
    pub struct Node0Buffer {
        buf: Vec<u8>,
    }

    impl Node0Buffer {
        pub fn alloc(capacity: usize) -> Result<Self, String> {
            let alloc_len = capacity.max(64);
            Ok(Self {
                buf: vec![0u8; alloc_len],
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
    }

    pub fn bind_process_memory_node0() -> bool {
        false
    }
}

pub fn bind_process_memory_node0() -> bool {
    linux_numa::bind_process_memory_node0()
}

#[derive(Clone, Debug)]
pub struct ZoneASlotMeta {
    pub layer: usize,
    pub expert_id: usize,
    pub gate_off: usize,
    pub gate_len: usize,
    pub up_off: usize,
    pub up_len: usize,
    pub down_off: usize,
    pub down_len: usize,
    pub gate_bits: u8,
    pub up_bits: u8,
    pub down_bits: u8,
    pub codebook: TrellisCodebook,
    pub hidden_dim: usize,
    pub inter_dim: usize,
    pub suh: Option<Vec<f32>>,
    pub svh_gate: Vec<f32>,
    pub svh_up: Vec<f32>,
    pub svh_down: Vec<f32>,
    pub suh_down: Vec<f32>,
}

#[derive(Clone, Copy, Debug)]
pub struct ZoneAExpertView<'a> {
    pub gate_swizzled: &'a [u8],
    pub up_swizzled: &'a [u8],
    pub down_swizzled: &'a [u8],
    pub gate_bits: u8,
    pub up_bits: u8,
    pub down_bits: u8,
    pub codebook: TrellisCodebook,
    pub hidden_dim: usize,
    pub inter_dim: usize,
    pub suh: Option<&'a [f32]>,
    pub svh_gate: &'a [f32],
    pub svh_up: &'a [f32],
    pub svh_down: &'a [f32],
    pub suh_down: &'a [f32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZoneAUnitRange {
    pub off: usize,
    pub len: usize,
    pub bits: u8,
    pub codebook: TrellisCodebook,
}

#[derive(Clone, Debug)]
pub struct ZoneAUnit128Meta {
    pub layer: usize,
    pub expert_id: usize,
    pub hidden_dim: usize,
    pub inter_dim: usize,
    pub gate_units: Vec<ZoneAUnitRange>,
    pub up_units: Vec<ZoneAUnitRange>,
    pub down_units: Vec<ZoneAUnitRange>,
    pub su_block_gate: Vec<f32>,
    pub gate_unit_su_idx: Vec<u8>,
    pub su_block_up: Vec<f32>,
    pub up_unit_su_idx: Vec<u8>,
    pub svh_gate: Vec<f32>,
    pub svh_up: Vec<f32>,
    pub suh_down: Vec<f32>,
    pub sv_block_down: Vec<f32>,
}

#[derive(Clone, Copy, Debug)]
pub struct ZoneAUnit128ExpertRef<'a> {
    pub hidden_dim: usize,
    pub inter_dim: usize,
    pub n_units: usize,
    pub su_block_gate: &'a [f32],
    pub gate_unit_su_idx: &'a [u8],
    pub su_block_up: &'a [f32],
    pub up_unit_su_idx: &'a [u8],
    pub svh_gate: &'a [f32],
    pub svh_up: &'a [f32],
    pub suh_down: &'a [f32],
    pub sv_block_down: &'a [f32],
}

#[derive(Clone, Debug)]
pub struct ZoneAUnit128ExpertView<'a> {
    pub hidden_dim: usize,
    pub inter_dim: usize,
    pub gate_units: Vec<Exlr8UnitSlice<'a>>,
    pub up_units: Vec<Exlr8UnitSlice<'a>>,
    pub down_units: Vec<Exlr8UnitSlice<'a>>,
    pub su_block_gate: &'a [f32],
    pub gate_unit_su_idx: &'a [u8],
    pub su_block_up: &'a [f32],
    pub up_unit_su_idx: &'a [u8],
    pub svh_gate: &'a [f32],
    pub svh_up: &'a [f32],
    pub suh_down: &'a [f32],
    pub sv_block_down: &'a [f32],
}

pub struct ZoneASwizzledArena {
    storage: linux_numa::Node0Buffer,
    used_bytes: usize,
    slots: BTreeMap<(usize, usize), ZoneASlotMeta>,
    unit128_slots: BTreeMap<(usize, usize), ZoneAUnit128Meta>,
}

impl ZoneASwizzledArena {
    pub fn new(capacity_bytes: usize) -> Result<Self, String> {
        let capped = capacity_bytes.min(ZONE_A_DEFAULT_MAX_BYTES);
        let storage = linux_numa::Node0Buffer::alloc(capped)?;
        Ok(Self {
            storage,
            used_bytes: 0,
            slots: BTreeMap::new(),
            unit128_slots: BTreeMap::new(),
        })
    }

    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.storage.len()
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    #[inline]
    pub fn remaining_bytes(&self) -> usize {
        self.storage.len().saturating_sub(self.used_bytes)
    }

    #[inline]
    pub fn numa_node0_bound(&self) -> bool {
        self.storage.node0_bound()
    }

    #[inline]
    pub fn expert_count(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn unit128_expert_count(&self) -> usize {
        self.unit128_slots.len()
    }

    #[inline]
    pub fn total_expert_count(&self) -> usize {
        self.slots.len().saturating_add(self.unit128_slots.len())
    }

    #[inline]
    pub fn contains_expert(&self, layer: usize, expert_id: usize) -> bool {
        self.slots.contains_key(&(layer, expert_id))
            || self.unit128_slots.contains_key(&(layer, expert_id))
    }

    fn alloc_aligned(&mut self, bytes: usize) -> Result<usize, String> {
        let off = (self.used_bytes + (ZONE_A_ALIGN - 1)) & !(ZONE_A_ALIGN - 1);
        let end = off
            .checked_add(bytes)
            .ok_or_else(|| "ZoneASwizzledArena offset overflow".to_string())?;
        if end > self.storage.len() {
            return Err(format!(
                "ZoneASwizzledArena out of capacity (need {end} B > {} B)",
                self.storage.len()
            ));
        }
        self.used_bytes = end;
        Ok(off)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn insert_expert_raw(
        &mut self,
        layer: usize,
        expert_id: usize,
        hidden_dim: usize,
        inter_dim: usize,
        codebook: TrellisCodebook,
        gate_raw: &[u8],
        gate_bits: u8,
        up_raw: &[u8],
        up_bits: u8,
        down_raw: &[u8],
        down_bits: u8,
        suh: Option<Vec<f32>>,
        svh_gate: Vec<f32>,
        svh_up: Vec<f32>,
        suh_down: Vec<f32>,
        svh_down: Vec<f32>,
    ) -> Result<(), String> {
        if svh_gate.len() != inter_dim
            || svh_up.len() != inter_dim
            || suh_down.len() != inter_dim
            || svh_down.len() != hidden_dim
        {
            return Err(format!(
                "ZoneASwizzledArena side-vector mismatch for layer={layer} eid={expert_id}"
            ));
        }
        if let Some(ref s) = suh {
            if s.len() != hidden_dim {
                return Err(format!(
                    "ZoneASwizzledArena suh len {} != hidden_dim {hidden_dim}",
                    s.len()
                ));
            }
        }
        let gate_sw = swizzle_trellis_tiles_8band(gate_raw, hidden_dim, inter_dim, gate_bits)?;
        let up_sw = swizzle_trellis_tiles_8band(up_raw, hidden_dim, inter_dim, up_bits)?;
        let down_sw = swizzle_trellis_tiles_8band(down_raw, inter_dim, hidden_dim, down_bits)?;

        let saved_used = self.used_bytes;
        let gate_off = self.alloc_aligned(gate_sw.len())?;
        let up_off = match self.alloc_aligned(up_sw.len()) {
            Ok(v) => v,
            Err(e) => {
                self.used_bytes = saved_used;
                return Err(e);
            }
        };
        let down_off = match self.alloc_aligned(down_sw.len()) {
            Ok(v) => v,
            Err(e) => {
                self.used_bytes = saved_used;
                return Err(e);
            }
        };

        let dst = self.storage.as_mut_slice();
        dst[gate_off..gate_off + gate_sw.len()].copy_from_slice(&gate_sw);
        dst[up_off..up_off + up_sw.len()].copy_from_slice(&up_sw);
        dst[down_off..down_off + down_sw.len()].copy_from_slice(&down_sw);

        self.slots.insert(
            (layer, expert_id),
            ZoneASlotMeta {
                layer,
                expert_id,
                gate_off,
                gate_len: gate_sw.len(),
                up_off,
                up_len: up_sw.len(),
                down_off,
                down_len: down_sw.len(),
                gate_bits,
                up_bits,
                down_bits,
                codebook,
                hidden_dim,
                inter_dim,
                suh,
                svh_gate,
                svh_up,
                svh_down,
                suh_down,
            },
        );
        Ok(())
    }

    pub fn get_expert(&self, layer: usize, expert_id: usize) -> Option<ZoneAExpertView<'_>> {
        let meta = self.slots.get(&(layer, expert_id))?;
        let buf = self.storage.as_slice();
        Some(ZoneAExpertView {
            gate_swizzled: &buf[meta.gate_off..meta.gate_off + meta.gate_len],
            up_swizzled: &buf[meta.up_off..meta.up_off + meta.up_len],
            down_swizzled: &buf[meta.down_off..meta.down_off + meta.down_len],
            gate_bits: meta.gate_bits,
            up_bits: meta.up_bits,
            down_bits: meta.down_bits,
            codebook: meta.codebook,
            hidden_dim: meta.hidden_dim,
            inter_dim: meta.inter_dim,
            suh: meta.suh.as_deref(),
            svh_gate: &meta.svh_gate,
            svh_up: &meta.svh_up,
            svh_down: &meta.svh_down,
            suh_down: &meta.suh_down,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn insert_unit128_expert(
        &mut self,
        layer: usize,
        expert_id: usize,
        hidden_dim: usize,
        inter_dim: usize,
        gate_units: &[Exlr8UnitSlice<'_>],
        up_units: &[Exlr8UnitSlice<'_>],
        down_units: &[Exlr8UnitSlice<'_>],
        su_block_gate: Vec<f32>,
        su_block_up: Vec<f32>,
        svh_gate: Vec<f32>,
        svh_up: Vec<f32>,
        suh_down: Vec<f32>,
        sv_block_down: Vec<f32>,
    ) -> Result<(), String> {
        let n_out_units = inter_dim / 128;
        self.insert_unit128_expert_mixed(
            layer,
            expert_id,
            hidden_dim,
            inter_dim,
            gate_units,
            up_units,
            down_units,
            su_block_gate,
            vec![0u8; n_out_units],
            su_block_up,
            vec![0u8; n_out_units],
            svh_gate,
            svh_up,
            suh_down,
            sv_block_down,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn insert_unit128_expert_mixed(
        &mut self,
        layer: usize,
        expert_id: usize,
        hidden_dim: usize,
        inter_dim: usize,
        gate_units: &[Exlr8UnitSlice<'_>],
        up_units: &[Exlr8UnitSlice<'_>],
        down_units: &[Exlr8UnitSlice<'_>],
        su_block_gate: Vec<f32>,
        gate_unit_su_idx: Vec<u8>,
        su_block_up: Vec<f32>,
        up_unit_su_idx: Vec<u8>,
        svh_gate: Vec<f32>,
        svh_up: Vec<f32>,
        suh_down: Vec<f32>,
        sv_block_down: Vec<f32>,
    ) -> Result<(), String> {
        if hidden_dim == 0
            || inter_dim == 0
            || hidden_dim % 128 != 0
            || inter_dim % 128 != 0
            || svh_gate.len() != inter_dim
            || svh_up.len() != inter_dim
            || suh_down.len() != inter_dim
        {
            return Err(format!(
                "ZoneASwizzledArena unit128 dim mismatch for layer={layer} eid={expert_id}"
            ));
        }
        let n_out_units = inter_dim / 128;
        let n_in_blocks = hidden_dim / 128;
        if gate_units.len() != n_out_units
            || up_units.len() != n_out_units
            || down_units.len() != n_out_units
            || gate_unit_su_idx.len() != n_out_units
            || up_unit_su_idx.len() != n_out_units
        {
            return Err(format!(
                "ZoneASwizzledArena unit128 unit count mismatch gate={} up={} down={} (exp {n_out_units})",
                gate_units.len(),
                up_units.len(),
                down_units.len()
            ));
        }
        if (!su_block_gate.is_empty() && su_block_gate.len() % n_in_blocks != 0)
            || (!su_block_up.is_empty() && su_block_up.len() % n_in_blocks != 0)
            || (!sv_block_down.is_empty() && sv_block_down.len() != n_in_blocks)
        {
            return Err(format!(
                "ZoneASwizzledArena unit128 block scale len mismatch for layer={layer} eid={expert_id}"
            ));
        }
        if !su_block_gate.is_empty() {
            let n_g_sets = su_block_gate.len() / n_in_blocks;
            if gate_unit_su_idx.iter().any(|&idx| (idx as usize) >= n_g_sets) {
                return Err(format!(
                    "ZoneASwizzledArena gate_unit_su_idx out of range for layer={layer} eid={expert_id}"
                ));
            }
        }
        if !su_block_up.is_empty() {
            let n_u_sets = su_block_up.len() / n_in_blocks;
            if up_unit_su_idx.iter().any(|&idx| (idx as usize) >= n_u_sets) {
                return Err(format!(
                    "ZoneASwizzledArena up_unit_su_idx out of range for layer={layer} eid={expert_id}"
                ));
            }
        }

        let saved_used = self.used_bytes;
        let mut copy_units = |src: &[Exlr8UnitSlice<'_>]| -> Result<Vec<ZoneAUnitRange>, String> {
            let mut ranges = Vec::with_capacity(src.len());
            for u in src {
                let off = self.alloc_aligned(u.bytes.len())?;
                self.storage.as_mut_slice()[off..off + u.bytes.len()].copy_from_slice(u.bytes);
                ranges.push(ZoneAUnitRange {
                    off,
                    len: u.bytes.len(),
                    bits: u.bits,
                    codebook: u.codebook,
                });
            }
            Ok(ranges)
        };

        let gate_ranges = match copy_units(gate_units) {
            Ok(v) => v,
            Err(e) => {
                self.used_bytes = saved_used;
                return Err(e);
            }
        };
        let up_ranges = match copy_units(up_units) {
            Ok(v) => v,
            Err(e) => {
                self.used_bytes = saved_used;
                return Err(e);
            }
        };
        let down_ranges = match copy_units(down_units) {
            Ok(v) => v,
            Err(e) => {
                self.used_bytes = saved_used;
                return Err(e);
            }
        };

        self.unit128_slots.insert(
            (layer, expert_id),
            ZoneAUnit128Meta {
                layer,
                expert_id,
                hidden_dim,
                inter_dim,
                gate_units: gate_ranges,
                up_units: up_ranges,
                down_units: down_ranges,
                su_block_gate,
                gate_unit_su_idx,
                su_block_up,
                up_unit_su_idx,
                svh_gate,
                svh_up,
                suh_down,
                sv_block_down,
            },
        );
        Ok(())
    }

    pub fn get_unit128_meta(&self, layer: usize, expert_id: usize) -> Option<&ZoneAUnit128Meta> {
        self.unit128_slots.get(&(layer, expert_id))
    }

    pub fn fill_unit128_slices<'a>(
        &'a self,
        ranges: &[ZoneAUnitRange],
        out: &mut Vec<Exlr8UnitSlice<'a>>,
    ) {
        out.clear();
        let buf = self.storage.as_slice();
        for r in ranges {
            out.push(Exlr8UnitSlice {
                bytes: &buf[r.off..r.off + r.len],
                bits: r.bits,
                codebook: r.codebook,
            });
        }
    }

    pub fn fill_unit128_expert_slices<'a>(
        &'a self,
        layer: usize,
        expert_id: usize,
        gate_out: &mut [Exlr8UnitSlice<'a>],
        up_out: &mut [Exlr8UnitSlice<'a>],
        down_out: &mut [Exlr8UnitSlice<'a>],
    ) -> Option<ZoneAUnit128ExpertRef<'a>> {
        let meta = self.unit128_slots.get(&(layer, expert_id))?;
        let n_units = meta.gate_units.len();
        if meta.up_units.len() != n_units
            || meta.down_units.len() != n_units
            || gate_out.len() < n_units
            || up_out.len() < n_units
            || down_out.len() < n_units
        {
            return None;
        }
        let buf = self.storage.as_slice();
        for i in 0..n_units {
            let rg = meta.gate_units[i];
            gate_out[i] = Exlr8UnitSlice {
                bytes: &buf[rg.off..rg.off + rg.len],
                bits: rg.bits,
                codebook: rg.codebook,
            };
            let ru = meta.up_units[i];
            up_out[i] = Exlr8UnitSlice {
                bytes: &buf[ru.off..ru.off + ru.len],
                bits: ru.bits,
                codebook: ru.codebook,
            };
            let rd = meta.down_units[i];
            down_out[i] = Exlr8UnitSlice {
                bytes: &buf[rd.off..rd.off + rd.len],
                bits: rd.bits,
                codebook: rd.codebook,
            };
        }
        Some(ZoneAUnit128ExpertRef {
            hidden_dim: meta.hidden_dim,
            inter_dim: meta.inter_dim,
            n_units,
            su_block_gate: &meta.su_block_gate,
            gate_unit_su_idx: &meta.gate_unit_su_idx,
            su_block_up: &meta.su_block_up,
            up_unit_su_idx: &meta.up_unit_su_idx,
            svh_gate: &meta.svh_gate,
            svh_up: &meta.svh_up,
            suh_down: &meta.suh_down,
            sv_block_down: &meta.sv_block_down,
        })
    }

    pub fn get_unit128_expert(
        &self,
        layer: usize,
        expert_id: usize,
    ) -> Option<ZoneAUnit128ExpertView<'_>> {
        let meta = self.unit128_slots.get(&(layer, expert_id))?;
        let buf = self.storage.as_slice();
        let to_slices = |ranges: &[ZoneAUnitRange]| -> Vec<Exlr8UnitSlice<'_>> {
            ranges
                .iter()
                .map(|r| Exlr8UnitSlice {
                    bytes: &buf[r.off..r.off + r.len],
                    bits: r.bits,
                    codebook: r.codebook,
                })
                .collect()
        };
        Some(ZoneAUnit128ExpertView {
            hidden_dim: meta.hidden_dim,
            inter_dim: meta.inter_dim,
            gate_units: to_slices(&meta.gate_units),
            up_units: to_slices(&meta.up_units),
            down_units: to_slices(&meta.down_units),
            su_block_gate: &meta.su_block_gate,
            gate_unit_su_idx: &meta.gate_unit_su_idx,
            su_block_up: &meta.su_block_up,
            up_unit_su_idx: &meta.up_unit_su_idx,
            svh_gate: &meta.svh_gate,
            svh_up: &meta.svh_up,
            suh_down: &meta.suh_down,
            sv_block_down: &meta.sv_block_down,
        })
    }
}

#[derive(Clone, Debug)]
pub struct ExpertWorkerScratch {
    pub x_rot: Vec<f32>,
    pub x_rot_aux: Vec<f32>,
    pub gate_z: Vec<f32>,
    pub up_z: Vec<f32>,
    pub act: Vec<f32>,
    pub down_rot: Vec<f32>,
    pub down_z: Vec<f32>,
    pub out: Vec<f32>,
    pub suh_tmp: Vec<f32>,
    pub svh_tmp: Vec<f32>,
    pub svh_up_tmp: Vec<f32>,
    pub su_block_gate: Vec<f32>,
    pub su_block_up: Vec<f32>,
    pub sv_block_down: Vec<f32>,
}

impl ExpertWorkerScratch {
    pub fn new(n_embd: usize, n_ff_exp: usize) -> Self {
        let max_dim = n_embd.max(n_ff_exp);
        let n_blocks = n_embd.div_ceil(128).max(1);
        Self {
            x_rot: vec![0.0f32; n_embd],
            x_rot_aux: vec![0.0f32; n_embd],
            gate_z: vec![0.0f32; n_ff_exp],
            up_z: vec![0.0f32; n_ff_exp],
            act: vec![0.0f32; n_ff_exp],
            down_rot: vec![0.0f32; n_ff_exp],
            down_z: vec![0.0f32; n_embd],
            out: vec![0.0f32; n_embd],
            suh_tmp: vec![0.0f32; max_dim],
            svh_tmp: vec![0.0f32; max_dim],
            svh_up_tmp: vec![0.0f32; n_ff_exp],
            su_block_gate: vec![0.0f32; n_blocks * 3],
            su_block_up: vec![0.0f32; n_blocks * 3],
            sv_block_down: vec![0.0f32; n_blocks],
        }
    }

    pub fn allocated_bytes(&self) -> usize {
        (self.x_rot.capacity()
            + self.x_rot_aux.capacity()
            + self.gate_z.capacity()
            + self.up_z.capacity()
            + self.act.capacity()
            + self.down_rot.capacity()
            + self.down_z.capacity()
            + self.out.capacity()
            + self.suh_tmp.capacity()
            + self.svh_tmp.capacity()
            + self.svh_up_tmp.capacity()
            + self.su_block_gate.capacity()
            + self.su_block_up.capacity()
            + self.sv_block_down.capacity())
            * 4
    }
}

#[derive(Clone, Debug)]
pub struct DecodeScratch {
    pub hidden: Vec<f32>,
    pub norm: Vec<f32>,
    pub norm_tmp: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub moe_out: Vec<f32>,
    pub shared_out: Vec<f32>,
    pub logits: Vec<f32>,
    pub qr_raw: Vec<f32>,
    pub qr: Vec<f32>,
    pub q_all: Vec<f32>,
    pub q_pe: Vec<f32>,
    pub kv_raw: Vec<f32>,
    pub kv_cmpr: Vec<f32>,
    pub k_pe: Vec<f32>,
    pub idx_q: Vec<f32>,
    pub idx_k_raw: Vec<f32>,
    pub idx_k: Vec<f32>,
    pub idx_wp: Vec<f32>,
    pub selected_pos: Vec<usize>,
    pub kv_exp: Vec<f32>,
    pub k_nope_tmp: Vec<f32>,
    pub v_tmp: Vec<f32>,
    pub attn_concat: Vec<f32>,
    pub attn_scores: Vec<f64>,
    pub attn_head_max: Vec<f64>,
    pub attn_head_sum: Vec<f64>,
    pub router_logits: Vec<f32>,
    pub routed_ids: Vec<usize>,
    pub routed_weights: Vec<f32>,
    pub dense_gate: Vec<f32>,
    pub dense_up: Vec<f32>,
    pub x_rot_shared: Vec<f32>,
    pub lowrank_mid: Vec<f32>,
    pub mat_x_rot: Vec<f32>,
    pub mat_z: Vec<f32>,
    pub mat_suh: Vec<f32>,
    pub mat_svh_or_scale: Vec<f32>,
    pub mtp_eh_in: Vec<f32>,
    pub mtp_hidden: Vec<f32>,
    pub mtp_embd: Vec<f32>,
    pub mtp_logits: Vec<f32>,
    pub expert_slots: Vec<ExpertWorkerScratch>,
}

impl DecodeScratch {
    pub fn new(cfg: &Glm53Config) -> Result<Self, String> {
        cfg.validate()?;
        let embd = cfg.n_embd;
        let vocab = cfg.vocab_size;
        let q_rank = cfg.q_lora_rank.max(1);
        let kv_rank = cfg.kv_lora_rank.max(1);
        let qk_head_dim = cfg.qk_nope_head_dim.saturating_add(cfg.qk_rope_head_dim);
        let q_all_len = cfg.n_head.saturating_mul(qk_head_dim).max(1);
        let q_pe_len = cfg.n_head.saturating_mul(cfg.qk_rope_head_dim);
        let kv_b_stride = cfg.qk_nope_head_dim.saturating_add(cfg.v_head_dim);
        let kv_exp_len = cfg.n_head.saturating_mul(kv_b_stride).max(1);
        let k_nope_len = cfg.n_head.saturating_mul(cfg.qk_nope_head_dim).max(1);
        let v_len = cfg.n_head.saturating_mul(cfg.v_head_dim).max(1);
        let idx_q_len = cfg.indexer_n_head.saturating_mul(cfg.indexer_head_dim).max(1);
        let idx_k_len = cfg.indexer_head_dim.max(1);
        let idx_wp_len = cfg.indexer_n_head.max(1);
        let sel_cap = cfg.indexer_top_k.max(2048);
        let dense_inter = cfg.dense_intermediate_size.max(cfg.n_ff_exp).max(1);
        let n_exp = cfg.n_expert.max(1);
        let n_used = cfg.n_expert_used.max(1);
        let n_ff_exp = cfg.n_ff_exp.max(1);

        let max_in_dim = embd
            .max(dense_inter)
            .max(q_rank)
            .max(kv_rank)
            .max(v_len)
            .max(2 * embd);
        let max_out_dim = embd
            .max(vocab)
            .max(dense_inter)
            .max(q_all_len)
            .max(kv_exp_len)
            .max(idx_q_len)
            .max(n_exp);
        let max_fp8_scales = max_out_dim
            .div_ceil(128)
            .saturating_mul(max_in_dim.div_ceil(128))
            .max(max_out_dim);

        let mut expert_slots = Vec::with_capacity(n_used);
        for _ in 0..n_used {
            expert_slots.push(ExpertWorkerScratch::new(embd, n_ff_exp));
        }

        Ok(Self {
            hidden: vec![0.0f32; embd],
            norm: vec![0.0f32; embd],
            norm_tmp: vec![0.0f32; embd.max(q_rank).max(kv_rank).max(idx_k_len).max(n_exp)],
            attn_out: vec![0.0f32; embd],
            moe_out: vec![0.0f32; embd],
            shared_out: vec![0.0f32; embd],
            logits: vec![0.0f32; vocab],
            qr_raw: vec![0.0f32; q_rank],
            qr: vec![0.0f32; q_rank],
            q_all: vec![0.0f32; q_all_len],
            q_pe: vec![0.0f32; q_pe_len],
            kv_raw: vec![0.0f32; kv_rank.saturating_add(cfg.qk_rope_head_dim)],
            kv_cmpr: vec![0.0f32; kv_rank],
            k_pe: vec![0.0f32; cfg.qk_rope_head_dim],
            idx_q: vec![0.0f32; idx_q_len],
            idx_k_raw: vec![0.0f32; idx_k_len],
            idx_k: vec![0.0f32; idx_k_len],
            idx_wp: vec![0.0f32; idx_wp_len],
            selected_pos: Vec::with_capacity(sel_cap),
            kv_exp: vec![0.0f32; kv_exp_len],
            k_nope_tmp: vec![0.0f32; k_nope_len],
            v_tmp: vec![0.0f32; v_len],
            attn_concat: vec![0.0f32; v_len],
            attn_scores: vec![0.0f64; sel_cap],
            attn_head_max: vec![f64::NEG_INFINITY; cfg.n_head.max(1)],
            attn_head_sum: vec![0.0f64; cfg.n_head.max(1)],
            router_logits: vec![0.0f32; n_exp],
            routed_ids: Vec::with_capacity(n_used),
            routed_weights: Vec::with_capacity(n_used),
            dense_gate: vec![0.0f32; dense_inter],
            dense_up: vec![0.0f32; dense_inter],
            x_rot_shared: vec![0.0f32; embd],
            lowrank_mid: vec![0.0f32; 256],
            mat_x_rot: vec![0.0f32; max_in_dim],
            mat_z: vec![0.0f32; max_out_dim],
            mat_suh: vec![0.0f32; max_in_dim],
            mat_svh_or_scale: vec![0.0f32; max_fp8_scales],
            mtp_eh_in: vec![0.0f32; embd.saturating_mul(2)],
            mtp_hidden: vec![0.0f32; embd],
            mtp_embd: vec![0.0f32; embd],
            mtp_logits: vec![0.0f32; vocab],
            expert_slots,
        })
    }

    pub fn clear_step(&mut self) {
        self.selected_pos.clear();
        self.routed_ids.clear();
        self.routed_weights.clear();
    }

    pub fn allocated_bytes(&self) -> usize {
        let f32_elems = self.hidden.capacity()
            + self.norm.capacity()
            + self.norm_tmp.capacity()
            + self.attn_out.capacity()
            + self.moe_out.capacity()
            + self.shared_out.capacity()
            + self.logits.capacity()
            + self.qr_raw.capacity()
            + self.qr.capacity()
            + self.q_all.capacity()
            + self.q_pe.capacity()
            + self.kv_raw.capacity()
            + self.kv_cmpr.capacity()
            + self.k_pe.capacity()
            + self.idx_q.capacity()
            + self.idx_k_raw.capacity()
            + self.idx_k.capacity()
            + self.idx_wp.capacity()
            + self.kv_exp.capacity()
            + self.k_nope_tmp.capacity()
            + self.v_tmp.capacity()
            + self.attn_concat.capacity()
            + self.router_logits.capacity()
            + self.routed_weights.capacity()
            + self.dense_gate.capacity()
            + self.dense_up.capacity()
            + self.x_rot_shared.capacity()
            + self.lowrank_mid.capacity()
            + self.mat_x_rot.capacity()
            + self.mat_z.capacity()
            + self.mat_suh.capacity()
            + self.mat_svh_or_scale.capacity()
            + self.mtp_eh_in.capacity()
            + self.mtp_hidden.capacity()
            + self.mtp_embd.capacity()
            + self.mtp_logits.capacity();
        let f64_elems = self.attn_scores.capacity()
            + self.attn_head_max.capacity()
            + self.attn_head_sum.capacity();
        let usize_elems = self.selected_pos.capacity() + self.routed_ids.capacity();
        let exp_bytes: usize = self
            .expert_slots
            .iter()
            .map(ExpertWorkerScratch::allocated_bytes)
            .sum();
        f32_elems * 4
            + f64_elems * 8
            + usize_elems * core::mem::size_of::<usize>()
            + exp_bytes
    }
}

#[derive(Clone, Debug)]
pub struct HostEmbeddingTable {
    vocab_size: usize,
    n_embd: usize,
    dtype: SafetensorsDtype,
    row_bytes: usize,
    data: Vec<u8>,
}

impl HostEmbeddingTable {
    pub fn from_bytes(
        vocab_size: usize,
        n_embd: usize,
        dtype: SafetensorsDtype,
        data: Vec<u8>,
    ) -> Result<Self, String> {
        let row_bytes = n_embd
            .checked_mul(dtype.elem_bytes())
            .ok_or_else(|| "HostEmbeddingTable row_bytes overflow".to_string())?;
        let expected = vocab_size
            .checked_mul(row_bytes)
            .ok_or_else(|| "HostEmbeddingTable total bytes overflow".to_string())?;
        if data.len() != expected {
            return Err(format!(
                "HostEmbeddingTable len {} != expected {expected} (vocab={vocab_size}, embd={n_embd}, dtype={dtype:?})",
                data.len()
            ));
        }
        Ok(Self {
            vocab_size,
            n_embd,
            dtype,
            row_bytes,
            data,
        })
    }

    pub fn from_f32_rows(vocab_size: usize, n_embd: usize, rows: &[f32]) -> Result<Self, String> {
        let expected = vocab_size
            .checked_mul(n_embd)
            .ok_or_else(|| "HostEmbeddingTable f32 count overflow".to_string())?;
        if rows.len() != expected {
            return Err(format!(
                "HostEmbeddingTable f32 len {} != expected {expected}",
                rows.len()
            ));
        }
        let mut data = Vec::with_capacity(rows.len() * 4);
        for &v in rows {
            data.extend_from_slice(&v.to_le_bytes());
        }
        Self::from_bytes(vocab_size, n_embd, SafetensorsDtype::F32, data)
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    #[inline]
    pub fn n_embd(&self) -> usize {
        self.n_embd
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.data.len()
    }

    pub fn lookup_row_f32(&self, tok: usize, out: &mut [f32]) -> Result<(), String> {
        if tok >= self.vocab_size {
            return Err(format!(
                "HostEmbeddingTable token {tok} >= vocab_size {}",
                self.vocab_size
            ));
        }
        if out.len() != self.n_embd {
            return Err(format!(
                "HostEmbeddingTable out len {} != n_embd {}",
                out.len(),
                self.n_embd
            ));
        }
        let off = tok * self.row_bytes;
        decode_safetensors_vec_f32(&self.data[off..off + self.row_bytes], self.dtype, out)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptaneTelemetrySnapshot {
    pub max_temp_c: i32,
    pub dimm_count: usize,
    pub media_all_ok: bool,
    pub live_sensor: bool,
}

impl Default for OptaneTelemetrySnapshot {
    fn default() -> Self {
        Self {
            max_temp_c: DEFAULT_OPTANE_TEMP_C,
            dimm_count: 5,
            media_all_ok: true,
            live_sensor: false,
        }
    }
}

pub fn parse_optane_temp_millic(raw: &str) -> Option<i32> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let v = trimmed.parse::<i64>().ok()?;
    let c = if v.abs() > 200 { v / 1000 } else { v };
    if (-40..=150).contains(&c) {
        Some(c as i32)
    } else {
        None
    }
}

pub fn parse_ndctl_list_dh_json(bytes: &[u8]) -> Option<OptaneTelemetrySnapshot> {
    let root = parse_json(bytes, true).ok()?;
    let mut max_temp: Option<i32> = None;
    let mut dimms = 0usize;
    let mut all_ok = true;

    let mut inspect_dimm = |obj: &JVal| {
        if let Some(st) = obj.get("state").and_then(|v| v.as_str().ok()) {
            if st.eq_ignore_ascii_case("disabled") {
                return;
            }
        }
        let Some(health) = obj.get("health") else {
            return;
        };
        if !matches!(health, JVal::Obj(_)) {
            return;
        }
        dimms += 1;
        if let Some(hs) = health.get("health_state").and_then(|v| v.as_str().ok()) {
            if !hs.eq_ignore_ascii_case("ok") {
                all_ok = false;
            }
        }
        if let Some(tf) = health.get("temperature_celsius").and_then(|v| v.as_f64().ok()) {
            if tf.is_finite() && (-40.0..=150.0).contains(&tf) {
                let tc = tf.round() as i32;
                max_temp = Some(max_temp.map_or(tc, |prev| prev.max(tc)));
            }
        }
    };

    match &root {
        JVal::Arr(arr) => {
            for item in arr {
                inspect_dimm(item);
            }
        }
        JVal::Obj(_) => inspect_dimm(&root),
        _ => return None,
    }

    let tc = max_temp?;
    Some(OptaneTelemetrySnapshot {
        max_temp_c: tc,
        dimm_count: dimms.max(1),
        media_all_ok: all_ok,
        live_sensor: true,
    })
}

#[cfg(all(target_os = "linux", not(miri)))]
const NDCTL_POLL_INTERVAL_MS: u64 = 2000;

#[cfg(all(target_os = "linux", not(miri)))]
static NDCTL_MONO_START: OnceLock<Instant> = OnceLock::new();
#[cfg(all(target_os = "linux", not(miri)))]
static NDCTL_LAST_POLL_MS: AtomicU64 = AtomicU64::new(0);
#[cfg(all(target_os = "linux", not(miri)))]
static NDCTL_CACHED_PACKED: AtomicU64 = AtomicU64::new(0);

#[cfg(all(target_os = "linux", not(miri)))]
#[inline]
fn pack_optane_snapshot(s: OptaneTelemetrySnapshot) -> u64 {
    let temp_bits = (s.max_temp_c as i16 as u16) as u64;
    let dimm_bits = (s.dimm_count.min(255) as u64) << 16;
    let ok_bit = u64::from(s.media_all_ok) << 24;
    let live_bit = u64::from(s.live_sensor) << 25;
    (1u64 << 63) | live_bit | ok_bit | dimm_bits | temp_bits
}

#[cfg(all(target_os = "linux", not(miri)))]
#[inline]
fn unpack_optane_snapshot(v: u64) -> Option<OptaneTelemetrySnapshot> {
    if (v & (1u64 << 63)) == 0 {
        return None;
    }
    Some(OptaneTelemetrySnapshot {
        max_temp_c: (v & 0xffff) as u16 as i16 as i32,
        dimm_count: ((v >> 16) & 0xff) as usize,
        media_all_ok: ((v >> 24) & 1) != 0,
        live_sensor: ((v >> 25) & 1) != 0,
    })
}

#[cfg(all(target_os = "linux", not(miri)))]
fn poll_ndctl_telemetry_cached() -> Option<OptaneTelemetrySnapshot> {
    let start = NDCTL_MONO_START.get_or_init(Instant::now);
    let now_ms = (start.elapsed().as_millis() as u64).saturating_add(1);
    let last_ms = NDCTL_LAST_POLL_MS.load(Ordering::Acquire);
    let cached = unpack_optane_snapshot(NDCTL_CACHED_PACKED.load(Ordering::Acquire));
    if last_ms > 0 && now_ms.saturating_sub(last_ms) < NDCTL_POLL_INTERVAL_MS {
        return cached;
    }
    if NDCTL_LAST_POLL_MS
        .compare_exchange(last_ms, now_ms, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return cached;
    }
    let polled = std::process::Command::new("ndctl")
        .args(["list", "-DH"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| parse_ndctl_list_dh_json(&out.stdout));
    if let Some(snap) = polled {
        NDCTL_CACHED_PACKED.store(pack_optane_snapshot(snap), Ordering::Release);
        Some(snap)
    } else {
        cached
    }
}

pub fn read_optane_telemetry() -> OptaneTelemetrySnapshot {
    #[cfg(all(target_os = "linux", not(miri)))]
    {
        let mut max_temp: Option<i32> = None;
        let mut dimms = 0usize;
        let mut all_ok = true;
        if let Ok(entries) = std::fs::read_dir("/sys/bus/nd/devices") {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let name_s = name.to_string_lossy();
                if !name_s.starts_with("nmem") {
                    continue;
                }
                let base = entry.path();
                if let Ok(st) = std::fs::read_to_string(base.join("state")) {
                    if st.trim().eq_ignore_ascii_case("disabled") {
                        continue;
                    }
                }
                if let Ok(flags) = std::fs::read_to_string(base.join("nfit/flags")) {
                    let lower = flags.to_ascii_lowercase();
                    if lower.contains("map_fail") {
                        continue;
                    }
                    if lower.contains("not_armed") {
                        all_ok = false;
                    }
                }
                dimms += 1;
                if let Ok(hwmon_dir) = std::fs::read_dir(base.join("hwmon")) {
                    for h in hwmon_dir.flatten() {
                        if let Ok(raw) = std::fs::read_to_string(h.path().join("temp1_input")) {
                            if let Some(tc) = parse_optane_temp_millic(&raw) {
                                max_temp = Some(max_temp.map_or(tc, |prev| prev.max(tc)));
                            }
                        }
                    }
                }
            }
        }
        if let Some(tc) = max_temp {
            return OptaneTelemetrySnapshot {
                max_temp_c: tc,
                dimm_count: dimms.max(1),
                media_all_ok: all_ok,
                live_sensor: true,
            };
        }
        if let Some(nd_snap) = poll_ndctl_telemetry_cached() {
            return nd_snap;
        }
    }
    OptaneTelemetrySnapshot::default()
}

pub fn build_glm53_gpu_scratch_layout(
    cfg: &Glm53Config,
    max_batch: usize,
    prefill_chunk: usize,
) -> Result<ScratchArenaLayout, String> {
    if max_batch == 0 || prefill_chunk == 0 {
        return Err("build_glm53_gpu_scratch_layout requires max_batch > 0 and prefill_chunk > 0".to_string());
    }
    let embd = cfg.n_embd.max(128);
    let vocab = cfg.vocab_size.max(64);
    let inter = cfg.n_ff_exp.max(cfg.dense_intermediate_size).max(128);
    let idx_k = cfg.indexer_top_k.max(64);
    let q_dim = cfg
        .n_head
        .saturating_mul(cfg.qk_nope_head_dim.saturating_add(cfg.qk_rope_head_dim))
        .max(embd);
    let kv_dim = cfg.kv_lora_rank.saturating_add(cfg.qk_rope_head_dim).max(128);

    let hidden_bytes = max_batch
        .checked_mul(embd)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| "scratch hidden_bytes overflow".to_string())?;
    let logits_bytes = max_batch
        .checked_mul(vocab)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| "scratch logits_bytes overflow".to_string())?;
    let idx_scores_bytes = max_batch
        .checked_mul(idx_k)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| "scratch idx_scores_bytes overflow".to_string())?;
    let mla_q_bytes = max_batch
        .checked_mul(q_dim)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| "scratch mla_q_bytes overflow".to_string())?;
    let mla_kv_bytes = max_batch
        .checked_mul(kv_dim)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| "scratch mla_kv_bytes overflow".to_string())?;
    let moe_z_bytes = max_batch
        .checked_mul(inter)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| "scratch moe_z_bytes overflow".to_string())?;
    let o_in_dim = cfg.n_head.saturating_mul(cfg.v_head_dim).max(embd);
    let recon_max_other = inter.max(q_dim).max(o_in_dim);
    let recon_w_f16_bytes = embd
        .checked_mul(recon_max_other)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| "scratch recon_w_f16_bytes overflow".to_string())?;
    let prefill_x_f16_bytes = prefill_chunk
        .checked_mul(embd)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| "scratch prefill_x_f16_bytes overflow".to_string())?;
    let prefill_y_f32_bytes = prefill_chunk
        .checked_mul(inter.min(embd))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| "scratch prefill_y_f32_bytes overflow".to_string())?;

    let layout = ScratchArenaBuilder::with_alignment(DEFAULT_ARENA_ALIGNMENT)
        .shared("hidden_f32", hidden_bytes)
        .shared("norm_f32", hidden_bytes)
        .shared("x_rot_f32", hidden_bytes)
        .shared("logits_f32", logits_bytes)
        .shared("idx_scores_f32", idx_scores_bytes)
        .phase("mla_q_f32", mla_q_bytes, PHASE_DECODE)
        .phase("mla_kv_f32", mla_kv_bytes, PHASE_DECODE)
        .phase("mla_out_f32", hidden_bytes, PHASE_DECODE)
        .phase("moe_z_f32", moe_z_bytes, PHASE_DECODE)
        .phase("recon_w_f16", recon_w_f16_bytes, PHASE_PREFILL | PHASE_MOE_RECON)
        .phase("prefill_x_f16", prefill_x_f16_bytes, PHASE_PREFILL)
        .phase("prefill_y_f32", prefill_y_f32_bytes, PHASE_PREFILL)
        .build()?;
    layout.verify()?;
    Ok(layout)
}
