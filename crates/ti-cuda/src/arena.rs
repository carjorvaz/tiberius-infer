use std::collections::BTreeSet;

use crate::ffi::CUdeviceptr;
use crate::{CudaBuffer, CudaContext, CudaStream};

pub const DEFAULT_ARENA_ALIGNMENT: usize = 256;
pub const PHASE_MASK_ALL: u64 = u64::MAX;

#[inline]
fn checked_align_up(val: usize, align: usize) -> Result<usize, String> {
    if !align.is_power_of_two() {
        return Err(format!("scratch arena alignment {align} must be a non-zero power of two"));
    }
    let mask = align - 1;
    val.checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| format!("scratch arena alignment overflow for value={val} align={align}"))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScratchRegion {
    pub name: String,
    pub offset: usize,
    pub bytes: usize,
    pub phase_mask: u64,
    pub alignment: usize,
}

impl ScratchRegion {
    #[inline]
    pub fn end(&self) -> Option<usize> {
        self.offset.checked_add(self.bytes)
    }

    #[inline]
    pub fn is_shared(&self) -> bool {
        self.phase_mask == PHASE_MASK_ALL
    }

    #[inline]
    pub fn conflicts_with(&self, other: &Self) -> bool {
        (self.phase_mask & other.phase_mask) != 0
    }
}

#[derive(Clone, Debug)]
struct RegionSpec {
    name: String,
    bytes: usize,
    phase_mask: u64,
    alignment: usize,
    decl_order: usize,
}

#[derive(Clone, Debug)]
pub struct ScratchArenaBuilder {
    alignment: usize,
    specs: Vec<RegionSpec>,
}

impl Default for ScratchArenaBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl ScratchArenaBuilder {
    pub fn new() -> Self {
        Self::with_alignment(DEFAULT_ARENA_ALIGNMENT)
    }

    pub fn with_alignment(alignment: usize) -> Self {
        Self {
            alignment,
            specs: Vec::new(),
        }
    }

    pub fn shared(mut self, name: impl Into<String>, bytes: usize) -> Self {
        let align = self.alignment;
        self.add_spec(name.into(), bytes, PHASE_MASK_ALL, align);
        self
    }

    pub fn shared_aligned(
        mut self,
        name: impl Into<String>,
        bytes: usize,
        alignment: usize,
    ) -> Self {
        self.add_spec(name.into(), bytes, PHASE_MASK_ALL, alignment);
        self
    }

    pub fn phase(mut self, name: impl Into<String>, bytes: usize, phase_mask: u64) -> Self {
        let align = self.alignment;
        self.add_spec(name.into(), bytes, phase_mask, align);
        self
    }

    pub fn phase_aligned(
        mut self,
        name: impl Into<String>,
        bytes: usize,
        phase_mask: u64,
        alignment: usize,
    ) -> Self {
        self.add_spec(name.into(), bytes, phase_mask, alignment);
        self
    }

    pub fn add_shared(&mut self, name: impl Into<String>, bytes: usize) -> &mut Self {
        let align = self.alignment;
        self.add_spec(name.into(), bytes, PHASE_MASK_ALL, align);
        self
    }

    pub fn add_shared_aligned(
        &mut self,
        name: impl Into<String>,
        bytes: usize,
        alignment: usize,
    ) -> &mut Self {
        self.add_spec(name.into(), bytes, PHASE_MASK_ALL, alignment);
        self
    }

    pub fn add_phase(
        &mut self,
        name: impl Into<String>,
        bytes: usize,
        phase_mask: u64,
    ) -> &mut Self {
        let align = self.alignment;
        self.add_spec(name.into(), bytes, phase_mask, align);
        self
    }

    pub fn add_phase_aligned(
        &mut self,
        name: impl Into<String>,
        bytes: usize,
        phase_mask: u64,
        alignment: usize,
    ) -> &mut Self {
        self.add_spec(name.into(), bytes, phase_mask, alignment);
        self
    }

    fn add_spec(&mut self, name: String, bytes: usize, phase_mask: u64, alignment: usize) {
        let decl_order = self.specs.len();
        self.specs.push(RegionSpec {
            name,
            bytes,
            phase_mask,
            alignment,
            decl_order,
        });
    }

    pub fn build(self) -> Result<ScratchArenaLayout, String> {
        if !self.alignment.is_power_of_two() {
            return Err(format!(
                "scratch arena alignment {} must be a non-zero power of two",
                self.alignment
            ));
        }

        let mut seen_names: BTreeSet<&str> = BTreeSet::new();
        for spec in &self.specs {
            if spec.name.is_empty() {
                return Err("scratch arena region name must be non-empty".to_string());
            }
            if !seen_names.insert(spec.name.as_str()) {
                return Err(format!(
                    "duplicate scratch arena region name '{}'",
                    spec.name
                ));
            }
            if spec.bytes == 0 {
                return Err(format!(
                    "scratch arena region '{}' must have non-zero size",
                    spec.name
                ));
            }
            if spec.phase_mask == 0 {
                return Err(format!(
                    "scratch arena region '{}' must have non-zero phase_mask",
                    spec.name
                ));
            }
            if !spec.alignment.is_power_of_two() {
                return Err(format!(
                    "scratch arena region '{}' alignment {} must be a non-zero power of two",
                    spec.name, spec.alignment
                ));
            }
            let eff_align = spec.alignment.max(self.alignment);
            let _ = checked_align_up(spec.bytes, eff_align)?;
        }

        let mut seq_order: Vec<usize> = (0..self.specs.len()).collect();
        seq_order.sort_by(|&a, &b| {
            let ea = self.specs[a].alignment.max(self.alignment);
            let eb = self.specs[b].alignment.max(self.alignment);
            eb.cmp(&ea)
                .then_with(|| self.specs[a].decl_order.cmp(&self.specs[b].decl_order))
        });
        let seq_pack: Option<(Vec<ScratchRegion>, usize)> = (|| {
            let mut off = 0usize;
            let mut regions = Vec::with_capacity(self.specs.len());
            for &idx in &seq_order {
                let spec = &self.specs[idx];
                let eff_align = spec.alignment.max(self.alignment);
                off = checked_align_up(off, eff_align).ok()?;
                let end = off.checked_add(spec.bytes)?;
                regions.push(ScratchRegion {
                    name: spec.name.clone(),
                    offset: off,
                    bytes: spec.bytes,
                    phase_mask: spec.phase_mask,
                    alignment: eff_align,
                });
                off = end;
            }
            let total = checked_align_up(off, self.alignment).ok()?;
            Some((regions, total))
        })();

        let mut shared_specs: Vec<(RegionSpec, usize, usize)> = Vec::new();
        let mut phased_specs: Vec<(RegionSpec, usize, usize)> = Vec::new();
        for spec in self.specs {
            let eff_align = spec.alignment.max(self.alignment);
            let aligned_sz = checked_align_up(spec.bytes, eff_align)?;
            if spec.phase_mask == PHASE_MASK_ALL {
                shared_specs.push((spec, eff_align, aligned_sz));
            } else {
                phased_specs.push((spec, eff_align, aligned_sz));
            }
        }

        shared_specs.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| a.0.decl_order.cmp(&b.0.decl_order))
        });
        phased_specs.sort_by(|a, b| {
            b.0.phase_mask
                .count_ones()
                .cmp(&a.0.phase_mask.count_ones())
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| a.0.decl_order.cmp(&b.0.decl_order))
        });

        let mut placed: Vec<ScratchRegion> = Vec::with_capacity(shared_specs.len() + phased_specs.len());
        let mut conflicts: Vec<(usize, usize)> = Vec::with_capacity(placed.capacity());
        let mut max_end = 0usize;

        for (spec, eff_align, _) in shared_specs.into_iter().chain(phased_specs.into_iter()) {
            conflicts.clear();
            for existing in &placed {
                if (existing.phase_mask & spec.phase_mask) != 0 {
                    let ex_end = existing.end().ok_or_else(|| {
                        format!(
                            "scratch arena existing region '{}' end overflow",
                            existing.name
                        )
                    })?;
                    conflicts.push((existing.offset, ex_end));
                }
            }
            conflicts.sort_by_key(|&(start, end)| (start, end));

            let mut cand = 0usize;
            for &(p_start, p_end) in &conflicts {
                let cand_end = cand.checked_add(spec.bytes).ok_or_else(|| {
                    format!(
                        "scratch arena offset overflow placing '{}' (cand={cand}, bytes={})",
                        spec.name, spec.bytes
                    )
                })?;
                if cand_end <= p_start {
                    break;
                }
                if cand < p_end {
                    cand = checked_align_up(p_end, eff_align)?;
                }
            }
            let end = cand.checked_add(spec.bytes).ok_or_else(|| {
                format!(
                    "scratch arena end overflow placing '{}' (offset={cand}, bytes={})",
                    spec.name, spec.bytes
                )
            })?;
            if end > max_end {
                max_end = end;
            }
            placed.push(ScratchRegion {
                name: spec.name,
                offset: cand,
                bytes: spec.bytes,
                phase_mask: spec.phase_mask,
                alignment: eff_align,
            });
        }

        let aliased_total = checked_align_up(max_end, self.alignment)?;
        let (mut chosen_regions, total_bytes, unaliased_bytes) = match seq_pack {
            Some((seq_regions, seq_total)) if aliased_total > seq_total => {
                (seq_regions, seq_total, seq_total)
            }
            Some((_, seq_total)) => (placed, aliased_total, seq_total),
            None => (placed, aliased_total, usize::MAX),
        };
        chosen_regions.sort_by(|a, b| a.name.cmp(&b.name));

        let layout = ScratchArenaLayout {
            alignment: self.alignment,
            total_bytes,
            unaliased_bytes,
            regions: chosen_regions,
        };
        layout.verify()?;
        Ok(layout)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScratchArenaLayout {
    alignment: usize,
    total_bytes: usize,
    unaliased_bytes: usize,
    regions: Vec<ScratchRegion>,
}

impl ScratchArenaLayout {
    pub fn from_regions_checked(
        alignment: usize,
        total_bytes: usize,
        mut regions: Vec<ScratchRegion>,
    ) -> Result<Self, String> {
        regions.sort_by(|a, b| a.name.cmp(&b.name));
        let mut unaliased_bytes = 0usize;
        for r in &regions {
            if r.alignment.is_power_of_two() && alignment.is_power_of_two() {
                let eff = r.alignment.max(alignment);
                let sz = checked_align_up(r.bytes, eff)?;
                unaliased_bytes = unaliased_bytes.saturating_add(sz);
            }
        }
        let layout = Self {
            alignment,
            total_bytes,
            unaliased_bytes,
            regions,
        };
        layout.verify()?;
        Ok(layout)
    }

    #[inline]
    pub fn alignment(&self) -> usize {
        self.alignment
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    #[inline]
    pub fn unaliased_bytes(&self) -> usize {
        self.unaliased_bytes
    }

    #[inline]
    pub fn saved_bytes(&self) -> usize {
        self.unaliased_bytes.saturating_sub(self.total_bytes)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.regions.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.regions.is_empty()
    }

    #[inline]
    pub fn regions(&self) -> &[ScratchRegion] {
        &self.regions
    }

    #[inline]
    pub fn region(&self, name: &str) -> Option<&ScratchRegion> {
        self.regions
            .binary_search_by(|r| r.name.as_str().cmp(name))
            .ok()
            .map(|idx| &self.regions[idx])
    }

    pub fn offset(&self, name: &str) -> Result<usize, String> {
        self.region(name)
            .map(|r| r.offset)
            .ok_or_else(|| format!("unknown scratch arena region '{name}'"))
    }

    pub fn range(&self, name: &str) -> Result<(usize, usize), String> {
        self.region(name)
            .map(|r| (r.offset, r.bytes))
            .ok_or_else(|| format!("unknown scratch arena region '{name}'"))
    }

    pub fn device_range_from_base(
        &self,
        base_dptr: CUdeviceptr,
        name: &str,
    ) -> Result<(CUdeviceptr, usize), String> {
        if base_dptr == 0 {
            return Err("scratch arena base device pointer is null".to_string());
        }
        let region = self
            .region(name)
            .ok_or_else(|| format!("unknown scratch arena region '{name}'"))?;
        let end = region.end().ok_or_else(|| {
            format!(
                "scratch arena region '{}' range overflow (offset={}, bytes={})",
                region.name, region.offset, region.bytes
            )
        })?;
        if end > self.total_bytes {
            return Err(format!(
                "scratch arena region '{}' [{}..{end}) exceeds total_bytes {}",
                region.name, region.offset, self.total_bytes
            ));
        }
        let off_u64 = u64::try_from(region.offset).map_err(|_| {
            format!(
                "scratch arena region '{}' offset {} exceeds u64",
                region.name, region.offset
            )
        })?;
        let len_u64 = u64::try_from(region.bytes).map_err(|_| {
            format!(
                "scratch arena region '{}' bytes {} exceeds u64",
                region.name, region.bytes
            )
        })?;
        let ptr = base_dptr.checked_add(off_u64).ok_or_else(|| {
            format!(
                "scratch arena device pointer overflow for '{}' (base={base_dptr:#x}, offset={off_u64})",
                region.name
            )
        })?;
        if ptr.checked_add(len_u64).is_none() {
            return Err(format!(
                "scratch arena device end pointer overflow for '{}' (ptr={ptr:#x}, bytes={len_u64})",
                region.name
            ));
        }
        Ok((ptr, region.bytes))
    }

    pub fn device_ptr_from_base(
        &self,
        base_dptr: CUdeviceptr,
        name: &str,
    ) -> Result<CUdeviceptr, String> {
        self.device_range_from_base(base_dptr, name)
            .map(|(ptr, _)| ptr)
    }

    pub fn verify(&self) -> Result<(), String> {
        if !self.alignment.is_power_of_two() {
            return Err(format!(
                "scratch arena alignment {} must be a non-zero power of two",
                self.alignment
            ));
        }
        if (self.total_bytes & (self.alignment - 1)) != 0 {
            return Err(format!(
                "scratch arena total_bytes {} is not aligned to {}",
                self.total_bytes, self.alignment
            ));
        }
        for i in 0..self.regions.len() {
            let ri = &self.regions[i];
            if ri.name.is_empty() {
                return Err("scratch arena contains region with empty name".to_string());
            }
            if ri.bytes == 0 {
                return Err(format!(
                    "scratch arena region '{}' has zero size",
                    ri.name
                ));
            }
            if ri.phase_mask == 0 {
                return Err(format!(
                    "scratch arena region '{}' has zero phase_mask",
                    ri.name
                ));
            }
            if !ri.alignment.is_power_of_two() || ri.alignment < self.alignment {
                return Err(format!(
                    "scratch arena region '{}' has invalid alignment {} (arena alignment {})",
                    ri.name, ri.alignment, self.alignment
                ));
            }
            if (ri.offset & (ri.alignment - 1)) != 0 {
                return Err(format!(
                    "scratch arena region '{}' offset {} is not aligned to {}",
                    ri.name, ri.offset, ri.alignment
                ));
            }
            let ri_end = ri.end().ok_or_else(|| {
                format!(
                    "scratch arena region '{}' offset {} + bytes {} overflows usize",
                    ri.name, ri.offset, ri.bytes
                )
            })?;
            if ri_end > self.total_bytes {
                return Err(format!(
                    "scratch arena region '{}' [{}..{ri_end}) exceeds total_bytes {}",
                    ri.name, ri.offset, self.total_bytes
                ));
            }
            for rj in &self.regions[i + 1..] {
                if ri.name == rj.name {
                    return Err(format!(
                        "duplicate scratch arena region name '{}'",
                        ri.name
                    ));
                }
                if (ri.phase_mask & rj.phase_mask) != 0 {
                    let rj_end = rj.end().ok_or_else(|| {
                        format!(
                            "scratch arena region '{}' offset {} + bytes {} overflows usize",
                            rj.name, rj.offset, rj.bytes
                        )
                    })?;
                    if ri.offset < rj_end && rj.offset < ri_end {
                        return Err(format!(
                            "scratch arena live-phase overlap between '{}' [{}..{ri_end}) (mask={:#x}) and '{}' [{}..{rj_end}) (mask={:#x})",
                            ri.name, ri.offset, ri.phase_mask, rj.name, rj.offset, rj.phase_mask
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

pub struct CudaScratchArena {
    layout: ScratchArenaLayout,
    buf: CudaBuffer,
}

impl CudaScratchArena {
    pub fn new(ctx: &CudaContext, layout: ScratchArenaLayout) -> Result<Self, String> {
        layout.verify()?;
        let buf = ctx.alloc_bytes(layout.total_bytes())?;
        let base = buf.as_device_ptr();
        if base == 0 {
            return Err("CudaScratchArena received null device pointer".to_string());
        }
        let total_u64 = u64::try_from(layout.total_bytes())
            .map_err(|_| "CudaScratchArena total_bytes exceeds u64".to_string())?;
        if base.checked_add(total_u64).is_none() {
            return Err(format!(
                "CudaScratchArena base {base:#x} + total_bytes {total_u64} overflows u64"
            ));
        }
        Ok(Self { layout, buf })
    }

    pub fn device_ptr(&self, name: &str) -> Result<CUdeviceptr, String> {
        self.layout.device_ptr_from_base(self.buf.as_device_ptr(), name)
    }

    pub fn device_range(&self, name: &str) -> Result<(CUdeviceptr, usize), String> {
        self.layout
            .device_range_from_base(self.buf.as_device_ptr(), name)
    }

    #[inline]
    pub fn buffer(&self) -> &CudaBuffer {
        &self.buf
    }

    #[inline]
    pub fn layout(&self) -> &ScratchArenaLayout {
        &self.layout
    }

    #[inline]
    pub fn base_device_ptr(&self) -> CUdeviceptr {
        self.buf.as_device_ptr()
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.layout.total_bytes()
    }

    pub fn zero_async(&self, stream: &CudaStream) -> Result<(), String> {
        self.buf
            .memset_zero_async(0, self.layout.total_bytes(), stream)
    }
}
