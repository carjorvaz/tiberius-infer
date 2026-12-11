use std::sync::atomic::AtomicBool;
use std::sync::OnceLock;

use ti_cpu::worker_pool::PinnedWorkerPool;
#[cfg(target_os = "linux")]
pub(crate) use ti_cpu::worker_pool::online_cpu_count;
pub use ti_cpu::worker_pool::{SpinBarrier, WorkerPoolRef as PoolRef};

#[cfg(target_os = "linux")]
// SAFETY: Preserves crate-internal unsafe signature while delegating to ti_cpu safe wrapper.
pub(crate) unsafe fn pin_to_core(core_id: usize) {
    ti_cpu::worker_pool::pin_to_core(core_id);
}

pub struct Qwen4CpuPool {
    inner: PinnedWorkerPool,
}

impl Qwen4CpuPool {
    pub fn global(n_threads: usize) -> &'static Self {
        static POOL: OnceLock<Qwen4CpuPool> = OnceLock::new();
        POOL.get_or_init(|| Self::new(n_threads))
    }

    pub fn new(n_threads: usize) -> Self {
        Self {
            inner: PinnedWorkerPool::new(n_threads),
        }
    }

    #[inline]
    pub fn parallel_for<C: Sync>(&self, items: usize, ctx: &C, func: fn(&C, usize)) {
        self.inner.parallel_for(items, ctx, func);
    }

    #[inline]
    pub fn run_team<C: Sync>(&self, ctx: &C, func: fn(&C, usize, usize, &SpinBarrier)) {
        self.inner.run_team(ctx, func);
    }

    #[inline]
    // SAFETY: Caller must keep ctx_addr backing storage valid and exclusively leased until wait_bg() returns.
    pub unsafe fn spawn_bg(&self, func: fn(&PoolRef, usize), ctx_addr: usize) {
        // SAFETY: Caller guarantees ctx_addr remains valid and exclusively leased until wait_bg().
        unsafe { self.inner.spawn_bg(func, ctx_addr) };
    }

    #[inline]
    // SAFETY: Caller must keep ctx_addr backing storage valid until stop_idle() returns.
    pub unsafe fn start_idle(
        &self,
        func: fn(usize, usize, usize, &AtomicBool),
        ctx_addr: usize,
    ) {
        // SAFETY: Caller guarantees ctx_addr remains valid until stop_idle().
        unsafe { self.inner.start_idle(func, ctx_addr) };
    }

    #[inline]
    pub fn stop_idle(&self) {
        self.inner.stop_idle();
    }

    #[inline]
    pub fn wait_bg(&self) {
        self.inner.wait_bg();
    }

    #[inline]
    pub fn n_threads(&self) -> usize {
        self.inner.n_threads()
    }
}
