use crate::isa::{is_valid_ptx_ident, PtxGenError, SM75_SMEM_CAP_BYTES};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct SmemSym(pub u16);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmemAlloc {
    pub name: String,
    pub align: u32,
    pub bytes: u32,
}

#[derive(Debug, Clone)]
struct SmemSlotState {
    alloc: SmemAlloc,
    last_broadcast_read_epoch: Option<u32>,
    last_write_epoch: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct SmemArena {
    cap_bytes: u32,
    total_bytes: u32,
    epoch: u32,
    slots: Vec<SmemSlotState>,
}

impl SmemArena {
    pub fn new(cap_bytes: u32) -> Self {
        let clamped = if cap_bytes > SM75_SMEM_CAP_BYTES {
            SM75_SMEM_CAP_BYTES
        } else {
            cap_bytes
        };
        Self {
            cap_bytes: clamped,
            total_bytes: 0,
            epoch: 0,
            slots: Vec::new(),
        }
    }

    pub fn default_sm75() -> Self {
        Self::new(SM75_SMEM_CAP_BYTES)
    }

    pub fn alloc(&mut self, name: &str, align: u32, bytes: u32) -> Result<SmemSym, PtxGenError> {
        if !is_valid_ptx_ident(name) {
            return Err(PtxGenError::InvalidSymbol {
                name: name.to_string(),
            });
        }
        if align == 0 || !align.is_power_of_two() || align > 16 || bytes == 0 {
            return Err(PtxGenError::InvalidSpec {
                reason: format!(
                    "invalid shared allocation {} align={} bytes={}",
                    name, align, bytes
                ),
            });
        }
        if self.slots.iter().any(|s| s.alloc.name == name) {
            return Err(PtxGenError::DuplicateSymbol {
                name: name.to_string(),
            });
        }
        let aligned_base = self
            .total_bytes
            .checked_add(align - 1)
            .map(|v| v & !(align - 1))
            .ok_or(PtxGenError::SmemLimitExceeded {
                requested: u32::MAX,
                cap: self.cap_bytes,
            })?;
        let next_total = aligned_base
            .checked_add(bytes)
            .ok_or(PtxGenError::SmemLimitExceeded {
                requested: u32::MAX,
                cap: self.cap_bytes,
            })?;
        if next_total > self.cap_bytes {
            return Err(PtxGenError::SmemLimitExceeded {
                requested: next_total,
                cap: self.cap_bytes,
            });
        }
        if self.slots.len() >= usize::from(u16::MAX) {
            return Err(PtxGenError::InvalidSpec {
                reason: "too many shared symbols in arena".to_string(),
            });
        }
        let id = self.slots.len() as u16;
        self.total_bytes = next_total;
        self.slots.push(SmemSlotState {
            alloc: SmemAlloc {
                name: name.to_string(),
                align,
                bytes,
            },
            last_broadcast_read_epoch: None,
            last_write_epoch: None,
        });
        Ok(SmemSym(id))
    }

    pub fn total_bytes(&self) -> u32 {
        self.total_bytes
    }

    pub fn cap_bytes(&self) -> u32 {
        self.cap_bytes
    }

    pub fn current_epoch(&self) -> u32 {
        self.epoch
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub fn prefers_max_l1(&self) -> bool {
        self.total_bytes == 0
    }

    pub fn allocations(&self) -> Vec<SmemAlloc> {
        self.slots.iter().map(|s| s.alloc.clone()).collect()
    }

    pub fn symbol_name(&self, sym: SmemSym) -> Option<&str> {
        self.slots.get(usize::from(sym.0)).map(|s| s.alloc.name.as_str())
    }

    pub fn record_read(&mut self, sym: SmemSym, is_predicated: bool) -> Result<(), PtxGenError> {
        let slot = self
            .slots
            .get_mut(usize::from(sym.0))
            .ok_or_else(|| PtxGenError::InvalidSymbol {
                name: format!("smem#{}", sym.0),
            })?;
        if !is_predicated {
            slot.last_broadcast_read_epoch = Some(self.epoch);
        }
        Ok(())
    }

    pub fn record_write(&mut self, sym: SmemSym, is_predicated: bool) -> Result<(), PtxGenError> {
        let cur_epoch = self.epoch;
        let slot = self
            .slots
            .get_mut(usize::from(sym.0))
            .ok_or_else(|| PtxGenError::InvalidSymbol {
                name: format!("smem#{}", sym.0),
            })?;
        if is_predicated {
            if let Some(read_ep) = slot.last_broadcast_read_epoch {
                if read_ep == cur_epoch {
                    return Err(PtxGenError::BroadcastWarHazard {
                        symbol: slot.alloc.name.clone(),
                        read_epoch: read_ep,
                        write_epoch: cur_epoch,
                    });
                }
            }
        }
        slot.last_write_epoch = Some(cur_epoch);
        Ok(())
    }

    pub fn barrier_sync(&mut self) {
        self.epoch = self.epoch.saturating_add(1);
    }
}
