use std::sync::atomic::{fence, AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::Instant;

pub const DEFAULT_SPIN_US: u64 = 20_000;
pub const MAX_SPIN_US: u64 = 60_000_000;

#[repr(align(64))]
struct CachePadded<T>(T);

pub struct SpinBarrier {
    arrived: CachePadded<AtomicUsize>,
    sense: CachePadded<AtomicUsize>,
    n: AtomicUsize,
}

impl SpinBarrier {
    pub fn new(n: usize) -> Self {
        Self {
            arrived: CachePadded(AtomicUsize::new(0)),
            sense: CachePadded(AtomicUsize::new(0)),
            n: AtomicUsize::new(n.max(1)),
        }
    }

    #[inline]
    pub fn reset(&self, n: usize) {
        self.arrived.0.store(0, Ordering::Relaxed);
        self.sense.0.store(0, Ordering::Relaxed);
        self.n.store(n.max(1), Ordering::Release);
    }

    #[inline]
    pub fn wait(&self, local_sense: &mut usize) {
        let total = self.n.load(Ordering::Relaxed);
        if total <= 1 {
            return;
        }
        let next_sense = *local_sense ^ 1;
        *local_sense = next_sense;
        if self.arrived.0.fetch_add(1, Ordering::AcqRel) + 1 == total {
            self.arrived.0.store(0, Ordering::Relaxed);
            self.sense.0.store(next_sense, Ordering::Release);
        } else {
            while self.sense.0.load(Ordering::Acquire) != next_sense {
                core::hint::spin_loop();
            }
        }
    }
}

pub fn online_cpu_count() -> usize {
    #[cfg(all(target_os = "linux", not(miri)))]
    {
        static N_CPUS: OnceLock<usize> = OnceLock::new();
        *N_CPUS.get_or_init(|| {
            const SC_NPROCESSORS_ONLN: i32 = 84;
            extern "C" {
                fn sysconf(name: i32) -> i64;
            }
            // SAFETY: sysconf(_SC_NPROCESSORS_ONLN) is thread-safe with no pointer arguments.
            let n = unsafe { sysconf(SC_NPROCESSORS_ONLN) };
            if n > 0 {
                n as usize
            } else {
                1
            }
        })
    }
    #[cfg(not(all(target_os = "linux", not(miri))))]
    {
        static N_CPUS: OnceLock<usize> = OnceLock::new();
        *N_CPUS.get_or_init(|| {
            thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(1)
        })
    }
}

pub fn pin_to_core(core_id: usize) {
    #[cfg(all(target_os = "linux", not(miri)))]
    {
        extern "C" {
            fn sched_setaffinity(
                pid: i32,
                cpusetsize: usize,
                mask: *const core::ffi::c_void,
            ) -> i32;
        }
        let n_cpus = online_cpu_count();
        let cid = core_id % n_cpus;
        let mut bits = [0u64; 16];
        let word = cid / 64;
        let bit = cid % 64;
        if word < bits.len() {
            bits[word] = 1u64 << bit;
            // SAFETY: bits is a stack-allocated 1024-bit cpu_set_t mask valid for sched_setaffinity(0, ...).
            let _ = unsafe {
                sched_setaffinity(
                    0,
                    core::mem::size_of_val(&bits),
                    bits.as_ptr() as *const core::ffi::c_void,
                )
            };
        }
    }
    #[cfg(not(all(target_os = "linux", not(miri))))]
    {
        let _ = core_id;
    }
}

#[derive(Clone, Copy)]
pub struct IdlePollHooks {
    pub has_work: fn() -> bool,
    pub run_one: fn() -> bool,
}

#[derive(Clone, Copy)]
pub struct WorkerPoolConfig {
    pub n_threads: usize,
    pub spin_us: u64,
    pub pin_main_core0: bool,
    pub idle_poll: Option<IdlePollHooks>,
}

impl WorkerPoolConfig {
    pub fn from_env(n_threads: usize) -> Self {
        let spin_us = std::env::var("TI_CPU_SPIN_US")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_SPIN_US)
            .min(MAX_SPIN_US);
        Self {
            n_threads: n_threads.max(1),
            spin_us,
            pin_main_core0: false,
            idle_poll: None,
        }
    }
}

struct PoolShared {
    n_threads: usize,
    spin_us: u64,
    idle_poll: Option<IdlePollHooks>,
    stop: AtomicBool,
    gen: AtomicU64,
    skip_leader: AtomicBool,
    task_mode: AtomicUsize,
    team_size: AtomicUsize,
    total_items: AtomicUsize,
    task_fn: AtomicUsize,
    task_ctx: AtomicUsize,
    parked_workers: AtomicUsize,
    next_item: CachePadded<AtomicUsize>,
    done: CachePadded<AtomicUsize>,
    help_state: CachePadded<AtomicUsize>,
    bar: SpinBarrier,
    mu: Mutex<()>,
    cv_work: Condvar,
    bg_gen: AtomicU64,
    bg_done: AtomicBool,
    main_sleeping: AtomicBool,
    bg_fn: AtomicUsize,
    bg_ctx: AtomicUsize,
    bg_mu: Mutex<()>,
    bg_cv: Condvar,
    idle_gen: AtomicU64,
    idle_armed: AtomicBool,
    idle_stop: AtomicBool,
    idle_active: CachePadded<AtomicUsize>,
    idle_fn: AtomicUsize,
    idle_ctx: AtomicUsize,
}

impl PoolShared {
    #[inline]
    fn wake_workers_if_parked(&self) {
        if self.parked_workers.load(Ordering::SeqCst) > 0 {
            let _lk = self.mu.lock().unwrap_or_else(|e| e.into_inner());
            self.cv_work.notify_all();
        }
    }

    #[inline]
    fn wake_idle_workers(&self) {
        fence(Ordering::SeqCst);
        self.wake_workers_if_parked();
    }

    #[inline]
    fn stop_idle(&self) {
        if !self.idle_armed.load(Ordering::Acquire)
            && self.idle_active.0.load(Ordering::Acquire) == 0
        {
            return;
        }
        self.idle_armed.store(false, Ordering::SeqCst);
        self.idle_stop.store(true, Ordering::SeqCst);
        while self.idle_active.0.load(Ordering::SeqCst) > 0 {
            core::hint::spin_loop();
        }
    }

    fn start_idle(&self, fn_addr: usize, ctx_addr: usize) {
        self.stop_idle();
        if self.n_threads <= 1 {
            return;
        }
        self.idle_fn.store(fn_addr, Ordering::Release);
        self.idle_ctx.store(ctx_addr, Ordering::Release);
        self.idle_stop.store(false, Ordering::Release);
        self.idle_armed.store(true, Ordering::SeqCst);
        self.idle_gen.fetch_add(1, Ordering::SeqCst);
        self.wake_workers_if_parked();
    }

    fn dispatch_range(&self, items: usize, ctx_addr: usize, fn_addr: usize, skip_leader: bool) {
        self.stop_idle();
        let workers = self.n_threads.saturating_sub(1);
        let expected_workers = if skip_leader {
            workers.saturating_sub(1)
        } else {
            workers
        };
        self.skip_leader.store(skip_leader, Ordering::Relaxed);
        self.task_mode.store(0, Ordering::Relaxed);
        self.task_fn.store(fn_addr, Ordering::Relaxed);
        self.task_ctx.store(ctx_addr, Ordering::Relaxed);
        self.total_items.store(items, Ordering::Relaxed);
        self.next_item.0.store(0, Ordering::Relaxed);
        self.done.0.store(0, Ordering::Relaxed);
        if expected_workers > 0 {
            self.gen.fetch_add(1, Ordering::SeqCst);
            self.wake_workers_if_parked();
        }
        if skip_leader {
            self.help_state.0.store(1, Ordering::Release);
        }

        // SAFETY: fn_addr was cast from fn(usize, usize) in caller and ctx_addr stays live until barrier exit.
        let f: fn(usize, usize) = unsafe { core::mem::transmute(fn_addr) };
        loop {
            let idx = self.next_item.0.fetch_add(1, Ordering::Relaxed);
            if idx >= items {
                break;
            }
            f(ctx_addr, idx);
        }

        while self.done.0.load(Ordering::Acquire) < expected_workers {
            core::hint::spin_loop();
        }
        if skip_leader
            && self
                .help_state
                .0
                .compare_exchange(1, 0, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
        {
            while self.help_state.0.load(Ordering::Acquire) != 0 {
                core::hint::spin_loop();
            }
        }
    }

    fn dispatch_team(&self, ctx_addr: usize, fn_addr: usize, skip_leader: bool) {
        self.stop_idle();
        let workers = self.n_threads.saturating_sub(1);
        let expected_workers = if skip_leader {
            workers.saturating_sub(1)
        } else {
            workers
        };
        let team_size = expected_workers + 1;
        self.skip_leader.store(skip_leader, Ordering::Relaxed);
        self.task_mode.store(1, Ordering::Relaxed);
        self.team_size.store(team_size, Ordering::Relaxed);
        self.task_fn.store(fn_addr, Ordering::Relaxed);
        self.task_ctx.store(ctx_addr, Ordering::Relaxed);
        self.done.0.store(0, Ordering::Relaxed);
        self.bar.reset(team_size);
        if expected_workers > 0 {
            self.gen.fetch_add(1, Ordering::SeqCst);
            self.wake_workers_if_parked();
        }

        // SAFETY: fn_addr was cast from fn(usize, usize, usize, &SpinBarrier) in caller.
        let f: fn(usize, usize, usize, &SpinBarrier) = unsafe { core::mem::transmute(fn_addr) };
        f(ctx_addr, 0, team_size, &self.bar);

        while self.done.0.load(Ordering::Acquire) < expected_workers {
            core::hint::spin_loop();
        }
    }
}

pub struct PinnedWorkerPool {
    sh: Arc<PoolShared>,
    handles: Vec<JoinHandle<()>>,
}

impl PinnedWorkerPool {
    pub fn new(n_threads: usize) -> Self {
        Self::with_config(WorkerPoolConfig::from_env(n_threads))
    }

    pub fn with_config(cfg: WorkerPoolConfig) -> Self {
        let n_threads = cfg.n_threads.max(1);
        let spin_us = cfg.spin_us.min(MAX_SPIN_US);
        let sh = Arc::new(PoolShared {
            n_threads,
            spin_us,
            idle_poll: cfg.idle_poll,
            stop: AtomicBool::new(false),
            gen: AtomicU64::new(0),
            skip_leader: AtomicBool::new(false),
            task_mode: AtomicUsize::new(0),
            team_size: AtomicUsize::new(1),
            total_items: AtomicUsize::new(0),
            task_fn: AtomicUsize::new(0),
            task_ctx: AtomicUsize::new(0),
            parked_workers: AtomicUsize::new(0),
            next_item: CachePadded(AtomicUsize::new(0)),
            done: CachePadded(AtomicUsize::new(0)),
            help_state: CachePadded(AtomicUsize::new(0)),
            bar: SpinBarrier::new(n_threads),
            mu: Mutex::new(()),
            cv_work: Condvar::new(),
            bg_gen: AtomicU64::new(0),
            bg_done: AtomicBool::new(true),
            main_sleeping: AtomicBool::new(false),
            bg_fn: AtomicUsize::new(0),
            bg_ctx: AtomicUsize::new(0),
            bg_mu: Mutex::new(()),
            bg_cv: Condvar::new(),
            idle_gen: AtomicU64::new(0),
            idle_armed: AtomicBool::new(false),
            idle_stop: AtomicBool::new(true),
            idle_active: CachePadded(AtomicUsize::new(0)),
            idle_fn: AtomicUsize::new(0),
            idle_ctx: AtomicUsize::new(0),
        });
        let workers = n_threads.saturating_sub(1);
        let leader_tid = workers;
        let mut handles = Vec::with_capacity(workers);

        for tid in 1..=workers {
            let s = Arc::clone(&sh);
            let worker_pool = WorkerPoolRef {
                sh: Arc::clone(&sh),
            };
            handles.push(thread::spawn(move || {
                pin_to_core(tid);
                let mut seen_g = 0u64;
                let mut seen_bg = 0u64;
                let mut seen_idle = 0u64;
                loop {
                    if s.stop.load(Ordering::Relaxed) {
                        return;
                    }
                    let mut g_ready = s.gen.load(Ordering::Acquire) != seen_g;
                    let mut bg_ready =
                        tid == leader_tid && s.bg_gen.load(Ordering::Acquire) != seen_bg;
                    let mut idle_ready = s.idle_gen.load(Ordering::Acquire) != seen_idle
                        && s.idle_armed.load(Ordering::Acquire);
                    if !g_ready && !bg_ready && !idle_ready {
                        if let Some(hook) = s.idle_poll {
                            if (hook.has_work)() && (hook.run_one)() {
                                continue;
                            }
                        }
                        let t0 = Instant::now();
                        let mut spins = 0u32;
                        let mut ran_idle_poll = false;
                        while !s.stop.load(Ordering::Relaxed) {
                            g_ready = s.gen.load(Ordering::Acquire) != seen_g;
                            bg_ready = tid == leader_tid
                                && s.bg_gen.load(Ordering::Acquire) != seen_bg;
                            idle_ready = s.idle_gen.load(Ordering::Acquire) != seen_idle
                                && s.idle_armed.load(Ordering::Acquire);
                            if g_ready || bg_ready || idle_ready {
                                break;
                            }
                            if let Some(hook) = s.idle_poll {
                                if (hook.has_work)() && (hook.run_one)() {
                                    ran_idle_poll = true;
                                    break;
                                }
                            }
                            core::hint::spin_loop();
                            spins = spins.wrapping_add(1);
                            if (spins & 2047) == 0
                                && (t0.elapsed().as_micros() as u64) >= s.spin_us
                            {
                                s.parked_workers.fetch_add(1, Ordering::SeqCst);
                                let mut lk = s.mu.lock().unwrap_or_else(|e| e.into_inner());
                                while !s.stop.load(Ordering::SeqCst)
                                    && s.gen.load(Ordering::SeqCst) == seen_g
                                    && (tid != leader_tid
                                        || s.bg_gen.load(Ordering::SeqCst) == seen_bg)
                                    && (s.idle_gen.load(Ordering::SeqCst) == seen_idle
                                        || !s.idle_armed.load(Ordering::SeqCst))
                                    && !s.idle_poll.map_or(false, |h| (h.has_work)())
                                {
                                    lk = s.cv_work.wait(lk).unwrap_or_else(|e| e.into_inner());
                                }
                                drop(lk);
                                s.parked_workers.fetch_sub(1, Ordering::SeqCst);
                                break;
                            }
                        }
                        if s.stop.load(Ordering::Acquire) {
                            return;
                        }
                        if ran_idle_poll {
                            continue;
                        }
                    }

                    if tid == leader_tid {
                        let bg_now = s.bg_gen.load(Ordering::Acquire);
                        if bg_now != seen_bg {
                            seen_bg = bg_now;
                            let bf_addr = s.bg_fn.load(Ordering::Relaxed);
                            let bc_addr = s.bg_ctx.load(Ordering::Relaxed);
                            // SAFETY: bf_addr was cast from fn(&WorkerPoolRef, usize) in spawn_bg.
                            let bf: fn(&WorkerPoolRef, usize) =
                                unsafe { core::mem::transmute(bf_addr) };
                            bf(&worker_pool, bc_addr);
                            seen_g = s.gen.load(Ordering::Acquire);
                            s.bg_done.store(true, Ordering::SeqCst);
                            if s.main_sleeping.load(Ordering::SeqCst) {
                                let _lk = s.bg_mu.lock().unwrap_or_else(|e| e.into_inner());
                                s.bg_cv.notify_all();
                            }
                            continue;
                        }
                    }

                    let g_now = s.gen.load(Ordering::Acquire);
                    if g_now != seen_g {
                        seen_g = g_now;
                        if !(tid == leader_tid && s.skip_leader.load(Ordering::Acquire)) {
                            let mode = s.task_mode.load(Ordering::Relaxed);
                            let f_addr = s.task_fn.load(Ordering::Relaxed);
                            let c_addr = s.task_ctx.load(Ordering::Relaxed);
                            if mode == 0 {
                                // SAFETY: f_addr was cast from fn(usize, usize) in dispatch_range.
                                let f: fn(usize, usize) = unsafe { core::mem::transmute(f_addr) };
                                let tot = s.total_items.load(Ordering::Relaxed);
                                loop {
                                    let idx = s.next_item.0.fetch_add(1, Ordering::Relaxed);
                                    if idx >= tot {
                                        break;
                                    }
                                    f(c_addr, idx);
                                }
                            } else {
                                // SAFETY: f_addr was cast from fn(usize, usize, usize, &SpinBarrier) in dispatch_team.
                                let f: fn(usize, usize, usize, &SpinBarrier) =
                                    unsafe { core::mem::transmute(f_addr) };
                                let ts = s.team_size.load(Ordering::Relaxed);
                                f(c_addr, tid, ts, &s.bar);
                            }
                            s.done.0.fetch_add(1, Ordering::Release);
                        }
                        continue;
                    }

                    let idle_now = s.idle_gen.load(Ordering::Acquire);
                    if idle_now != seen_idle {
                        seen_idle = idle_now;
                        s.idle_active.0.fetch_add(1, Ordering::SeqCst);
                        if s.idle_armed.load(Ordering::SeqCst)
                            && !s.idle_stop.load(Ordering::SeqCst)
                            && s.idle_gen.load(Ordering::SeqCst) == idle_now
                        {
                            let f_addr = s.idle_fn.load(Ordering::Acquire);
                            let c_addr = s.idle_ctx.load(Ordering::Acquire);
                            // SAFETY: f_addr was cast from fn(usize, usize, usize, &AtomicBool) and ctx lives until stop_idle drains idle_active.
                            let f: fn(usize, usize, usize, &AtomicBool) =
                                unsafe { core::mem::transmute(f_addr) };
                            f(c_addr, tid - 1, workers, &s.idle_stop);
                        }
                        s.idle_active.0.fetch_sub(1, Ordering::SeqCst);
                    }
                }
            }));
        }
        if cfg.pin_main_core0 {
            pin_to_core(0);
        }
        Self { sh, handles }
    }

    pub fn parallel_for<C: Sync>(&self, items: usize, ctx: &C, func: fn(&C, usize)) {
        if items == 0 {
            return;
        }
        if self.sh.n_threads <= 1 {
            for i in 0..items {
                func(ctx, i);
            }
            return;
        }
        struct Call<'a, C> {
            ctx: &'a C,
            func: fn(&C, usize),
        }
        fn invoke<C>(ca: usize, idx: usize) {
            // SAFETY: Call lives on caller's stack for the entire duration of dispatch_range.
            let call = unsafe { &*(ca as *const Call<'_, C>) };
            (call.func)(call.ctx, idx);
        }
        let call = Call { ctx, func };
        self.sh.dispatch_range(
            items,
            (&call as *const Call<'_, C>) as usize,
            invoke::<C> as *const () as usize,
            false,
        );
    }

    pub fn run_team<C: Sync>(&self, ctx: &C, func: fn(&C, usize, usize, &SpinBarrier)) {
        if self.sh.n_threads <= 1 {
            let b = SpinBarrier::new(1);
            func(ctx, 0, 1, &b);
            return;
        }
        struct Call<'a, C> {
            ctx: &'a C,
            func: fn(&C, usize, usize, &SpinBarrier),
        }
        fn invoke<C>(ca: usize, tid: usize, team: usize, bar: &SpinBarrier) {
            // SAFETY: Call lives on caller's stack for the entire duration of dispatch_team.
            let call = unsafe { &*(ca as *const Call<'_, C>) };
            (call.func)(call.ctx, tid, team, bar);
        }
        let call = Call { ctx, func };
        self.sh.dispatch_team(
            (&call as *const Call<'_, C>) as usize,
            invoke::<C> as *const () as usize,
            false,
        );
    }

    // SAFETY: Caller must keep ctx_addr backing storage valid and exclusively leased until wait_bg() returns.
    pub unsafe fn spawn_bg(&self, func: fn(&WorkerPoolRef, usize), ctx_addr: usize) {
        self.sh.stop_idle();
        if self.sh.n_threads <= 1 {
            let r = WorkerPoolRef {
                sh: Arc::clone(&self.sh),
            };
            self.sh.bg_done.store(false, Ordering::SeqCst);
            func(&r, ctx_addr);
            self.sh.bg_done.store(true, Ordering::SeqCst);
            return;
        }
        debug_assert!(self.sh.bg_done.load(Ordering::Acquire), "overlapping bg job");
        self.sh.bg_done.store(false, Ordering::SeqCst);
        self.sh
            .bg_fn
            .store(func as *const () as usize, Ordering::Relaxed);
        self.sh.bg_ctx.store(ctx_addr, Ordering::Relaxed);
        self.sh.bg_gen.fetch_add(1, Ordering::SeqCst);
        self.sh.wake_workers_if_parked();
    }

    // SAFETY: Caller must keep ctx_addr backing storage valid until stop_idle() returns.
    pub unsafe fn start_idle(
        &self,
        func: fn(usize, usize, usize, &AtomicBool),
        ctx_addr: usize,
    ) {
        self.sh.start_idle(func as *const () as usize, ctx_addr);
    }

    #[inline]
    pub fn stop_idle(&self) {
        self.sh.stop_idle();
    }

    pub fn wait_bg(&self) {
        if self.sh.bg_done.load(Ordering::Acquire) {
            return;
        }
        let mut t0 = Instant::now();
        let mut spins = 0u32;
        while !self.sh.bg_done.load(Ordering::Acquire) {
            if self.sh.help_state.0.load(Ordering::Relaxed) == 1
                && self
                    .sh
                    .help_state
                    .0
                    .compare_exchange(1, 2, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
            {
                let f_addr = self.sh.task_fn.load(Ordering::Relaxed);
                let c_addr = self.sh.task_ctx.load(Ordering::Relaxed);
                let tot = self.sh.total_items.load(Ordering::Relaxed);
                // SAFETY: help_state == 2 holds an exclusive lease pinning dispatch_range's stack ctx until we store 0.
                let f: fn(usize, usize) = unsafe { core::mem::transmute(f_addr) };
                loop {
                    let idx = self.sh.next_item.0.fetch_add(1, Ordering::Relaxed);
                    if idx >= tot {
                        break;
                    }
                    f(c_addr, idx);
                }
                self.sh.help_state.0.store(0, Ordering::Release);
                t0 = Instant::now();
                spins = 0;
                continue;
            }
            core::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if (spins & 2047) == 0 && (t0.elapsed().as_micros() as u64) >= self.sh.spin_us {
                self.sh.main_sleeping.store(true, Ordering::SeqCst);
                let mut lk = self.sh.bg_mu.lock().unwrap_or_else(|e| e.into_inner());
                while !self.sh.bg_done.load(Ordering::SeqCst) {
                    lk = self.sh.bg_cv.wait(lk).unwrap_or_else(|e| e.into_inner());
                }
                drop(lk);
                self.sh.main_sleeping.store(false, Ordering::Release);
                break;
            }
        }
    }

    #[inline]
    pub fn n_threads(&self) -> usize {
        self.sh.n_threads
    }

    #[inline]
    pub fn wake_idle_workers(&self) {
        self.sh.wake_idle_workers();
    }
}

impl Drop for PinnedWorkerPool {
    fn drop(&mut self) {
        self.wait_bg();
        self.sh.stop_idle();
        self.sh.stop.store(true, Ordering::SeqCst);
        {
            let _lk = self.sh.mu.lock().unwrap_or_else(|e| e.into_inner());
            self.sh.cv_work.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[derive(Clone)]
pub struct WorkerPoolRef {
    sh: Arc<PoolShared>,
}

impl WorkerPoolRef {
    #[inline]
    pub fn n_threads(&self) -> usize {
        self.sh.n_threads
    }

    #[inline]
    pub fn wake_idle_workers(&self) {
        self.sh.wake_idle_workers();
    }

    pub fn parallel_for_workers<C: Sync>(&self, items: usize, ctx: &C, func: fn(&C, usize)) {
        if items == 0 {
            return;
        }
        if self.sh.n_threads <= 1 {
            for i in 0..items {
                func(ctx, i);
            }
            return;
        }
        struct Call<'a, C> {
            ctx: &'a C,
            func: fn(&C, usize),
        }
        fn invoke<C>(ca: usize, idx: usize) {
            // SAFETY: Call lives on caller's stack for the entire duration of dispatch_range.
            let call = unsafe { &*(ca as *const Call<'_, C>) };
            (call.func)(call.ctx, idx);
        }
        let call = Call { ctx, func };
        self.sh.dispatch_range(
            items,
            (&call as *const Call<'_, C>) as usize,
            invoke::<C> as *const () as usize,
            true,
        );
    }

    pub fn run_team_workers<C: Sync>(&self, ctx: &C, func: fn(&C, usize, usize, &SpinBarrier)) {
        if self.sh.n_threads <= 2 {
            let b = SpinBarrier::new(1);
            func(ctx, 0, 1, &b);
            return;
        }
        struct Call<'a, C> {
            ctx: &'a C,
            func: fn(&C, usize, usize, &SpinBarrier),
        }
        fn invoke<C>(ca: usize, tid: usize, team: usize, bar: &SpinBarrier) {
            // SAFETY: Call lives on caller's stack for the entire duration of dispatch_team.
            let call = unsafe { &*(ca as *const Call<'_, C>) };
            (call.func)(call.ctx, tid, team, bar);
        }
        let call = Call { ctx, func };
        self.sh.dispatch_team(
            (&call as *const Call<'_, C>) as usize,
            invoke::<C> as *const () as usize,
            true,
        );
    }
}
