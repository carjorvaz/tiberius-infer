use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use crate::KV_BLOCK_SIZE;

pub const DEFAULT_KV_PREFILL_HEADROOM_BLOCKS: usize = 16;

#[inline]
pub const fn logical_blocks_for_request(prompt_tokens: usize, max_tokens: usize) -> usize {
    let prompt_blocks = prompt_tokens.div_ceil(KV_BLOCK_SIZE);
    let max_tokens_blocks = max_tokens.div_ceil(KV_BLOCK_SIZE);
    prompt_blocks.saturating_add(max_tokens_blocks)
}

#[derive(Debug)]
pub struct KvPageReservation {
    blocks: usize,
    reserved: Arc<AtomicUsize>,
}

impl KvPageReservation {
    #[inline]
    pub fn blocks(&self) -> usize {
        self.blocks
    }
}

impl Drop for KvPageReservation {
    fn drop(&mut self) {
        if self.blocks == 0 {
            return;
        }
        let prev = self.reserved.fetch_sub(self.blocks, Ordering::AcqRel);
        if prev < self.blocks {
            self.reserved.store(0, Ordering::Release);
            if !std::thread::panicking() {
                assert!(
                    prev >= self.blocks,
                    "KvPageReservation underflow: prev={prev} blocks={}",
                    self.blocks
                );
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct KvPageBudget {
    total_blocks: usize,
    headroom_blocks: usize,
    capacity_blocks: usize,
    reserved: Arc<AtomicUsize>,
}

impl KvPageBudget {
    pub fn new(total_blocks: usize, headroom_blocks: usize) -> Self {
        let capacity_blocks = if total_blocks > headroom_blocks {
            total_blocks - headroom_blocks
        } else {
            total_blocks
        };
        Self {
            total_blocks,
            headroom_blocks,
            capacity_blocks,
            reserved: Arc::new(AtomicUsize::new(0)),
        }
    }

    pub fn with_default_headroom(total_blocks: usize) -> Self {
        Self::new(total_blocks, DEFAULT_KV_PREFILL_HEADROOM_BLOCKS)
    }

    #[inline]
    pub fn total_blocks(&self) -> usize {
        self.total_blocks
    }

    #[inline]
    pub fn headroom_blocks(&self) -> usize {
        self.headroom_blocks
    }

    #[inline]
    pub fn capacity_blocks(&self) -> usize {
        self.capacity_blocks
    }

    #[inline]
    pub fn reserved_blocks(&self) -> usize {
        self.reserved.load(Ordering::Acquire)
    }

    #[inline]
    pub fn available_blocks(&self) -> usize {
        self.capacity_blocks.saturating_sub(self.reserved_blocks())
    }

    pub fn reserve(&self, blocks: usize) -> Option<KvPageReservation> {
        if blocks == 0 {
            return Some(KvPageReservation {
                blocks: 0,
                reserved: Arc::clone(&self.reserved),
            });
        }
        if self.capacity_blocks == 0 {
            return None;
        }
        let effective = blocks.min(self.capacity_blocks);
        let mut cur = self.reserved.load(Ordering::Acquire);
        loop {
            let next = cur.checked_add(effective)?;
            if next > self.capacity_blocks {
                return None;
            }
            match self.reserved.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(KvPageReservation {
                        blocks: effective,
                        reserved: Arc::clone(&self.reserved),
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    pub fn check_invariants(&self) -> Result<(), String> {
        if self.capacity_blocks > self.total_blocks {
            return Err(format!(
                "KvPageBudget capacity {} > total {}",
                self.capacity_blocks, self.total_blocks
            ));
        }
        let reserved = self.reserved_blocks();
        if reserved > self.capacity_blocks {
            return Err(format!(
                "KvPageBudget reserved {} > capacity {}",
                reserved, self.capacity_blocks
            ));
        }
        Ok(())
    }
}
