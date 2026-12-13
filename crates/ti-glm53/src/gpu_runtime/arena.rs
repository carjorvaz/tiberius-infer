use std::collections::BTreeMap;

use ti_cuda::{ScratchArenaBuilder, ScratchArenaLayout, DEFAULT_ARENA_ALIGNMENT};
use ti_format::safetensors::SafetensorsDtype;

use crate::config::Glm53Config;
use crate::exl3_loader::TrellisCodebook;
use crate::exl3_math::{decode_safetensors_vec_f32, swizzle_trellis_tiles_8band};

pub const PHASE_DECODE: u64 = 1 << 0;
pub const PHASE_PREFILL: u64 = 1 << 1;
pub const PHASE_MOE_RECON: u64 = 1 << 2;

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

pub struct ZoneASwizzledArena {
    storage: linux_numa::Node0Buffer,
    used_bytes: usize,
    slots: BTreeMap<(usize, usize), ZoneASlotMeta>,
}

impl ZoneASwizzledArena {
    pub fn new(capacity_bytes: usize) -> Result<Self, String> {
        let storage = linux_numa::Node0Buffer::alloc(capacity_bytes)?;
        Ok(Self {
            storage,
            used_bytes: 0,
            slots: BTreeMap::new(),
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
    pub fn contains_expert(&self, layer: usize, expert_id: usize) -> bool {
        self.slots.contains_key(&(layer, expert_id))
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

pub fn read_optane_telemetry() -> OptaneTelemetrySnapshot {
    #[cfg(target_os = "linux")]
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
                dimms += 1;
                let base = entry.path();
                if let Ok(flags) = std::fs::read_to_string(base.join("nfit/flags")) {
                    let lower = flags.to_ascii_lowercase();
                    if lower.contains("not_armed") || lower.contains("map_fail") {
                        all_ok = false;
                    }
                }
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
    let recon_w_f16_bytes = embd
        .checked_mul(inter)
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
