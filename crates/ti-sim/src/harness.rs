use std::cell::Cell;
use std::collections::VecDeque;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, Once, OnceLock};

pub const DEFAULT_SEEDS: usize = 64;
pub const DEFAULT_TICKS: u64 = 256;
pub const BASE_SEED_OFFSET: u64 = 0x51A0_0000_0000_0000;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);
pub static ENV_MUTEX: Mutex<()> = Mutex::new(());

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimRng {
    state: u64,
}

impl SimRng {
    pub fn new(seed: u64) -> Self {
        let mixed = splitmix64(seed ^ 0x9E37_79B9_7F4A_7C15);
        Self {
            state: if mixed == 0 { 0xA076_1D64_78BD_642F } else { mixed },
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    #[inline]
    pub fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }

    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        assert!(bound > 0, "SimRng::next_usize bound must be > 0");
        (self.next_u64() % (bound as u64)) as usize
    }

    #[inline]
    pub fn range_usize(&mut self, lo: usize, hi_inclusive: usize) -> usize {
        assert!(lo <= hi_inclusive, "SimRng::range_usize invalid range");
        lo + self.next_usize(hi_inclusive - lo + 1)
    }

    #[inline]
    pub fn range_i32(&mut self, lo: i32, hi_inclusive: i32) -> i32 {
        assert!(lo <= hi_inclusive, "SimRng::range_i32 invalid range");
        let span = (hi_inclusive as i64 - lo as i64 + 1) as u64;
        (lo as i64 + (self.next_u64() % span) as i64) as i32
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        self.next_f64() as f32
    }

    #[inline]
    pub fn signed_f32(&mut self, scale: f32) -> f32 {
        (self.next_f32() * 2.0 - 1.0) * scale
    }

    #[inline]
    pub fn chance(&mut self, num: u64, den: u64) -> bool {
        assert!(den > 0, "SimRng::chance denominator must be > 0");
        (self.next_u64() % den) < num
    }

    pub fn fill_bytes(&mut self, dst: &mut [u8]) {
        for b in dst.iter_mut() {
            *b = self.next_u8();
        }
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let n = slice.len();
        if n <= 1 {
            return;
        }
        for i in (1..n).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }

    pub fn fork(&mut self, salt: u64) -> Self {
        let child_seed = self.next_u64() ^ splitmix64(salt);
        Self::new(child_seed)
    }
}

#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[derive(Clone, Debug)]
pub struct ZipfSampler {
    cdf: Vec<f64>,
}

impl ZipfSampler {
    pub fn new(n: usize, alpha: f64) -> Self {
        assert!(n > 0, "ZipfSampler n must be > 0");
        let mut weights = Vec::with_capacity(n);
        let mut sum = 0.0f64;
        for i in 0..n {
            let w = 1.0 / ((i + 1) as f64).powf(alpha);
            sum += w;
            weights.push(sum);
        }
        let inv = 1.0 / sum;
        for v in &mut weights {
            *v *= inv;
        }
        if let Some(last) = weights.last_mut() {
            *last = 1.0;
        }
        Self { cdf: weights }
    }

    pub fn sample(&self, rng: &mut SimRng) -> usize {
        let u = rng.next_f64();
        let mut lo = 0usize;
        let mut hi = self.cdf.len() - 1;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.cdf[mid] < u {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SimClock {
    tick: u64,
}

impl SimClock {
    pub fn new() -> Self {
        Self { tick: 0 }
    }

    #[inline]
    pub fn now(&self) -> u64 {
        self.tick
    }

    #[inline]
    pub fn step(&mut self) -> u64 {
        self.tick = self.tick.saturating_add(1);
        self.tick
    }

    #[inline]
    pub fn advance(&mut self, delta: u64) -> u64 {
        self.tick = self.tick.saturating_add(delta);
        self.tick
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FaultConfig {
    pub oom_pressure_pct: u8,
    pub cancel_pct: u8,
    pub reject_draft_pct: u8,
    pub corrupt_byte_pct: u8,
    pub missing_swa_snap_pct: u8,
    pub phase_shift_interval: u64,
}

impl FaultConfig {
    pub fn for_seed(seed: u64) -> Self {
        let mut r = SimRng::new(seed ^ 0xF00D_CAFE_1234_5678);
        Self {
            oom_pressure_pct: (r.range_usize(10, 80)) as u8,
            cancel_pct: (r.range_usize(5, 35)) as u8,
            reject_draft_pct: (r.range_usize(10, 90)) as u8,
            corrupt_byte_pct: (r.range_usize(5, 40)) as u8,
            missing_swa_snap_pct: (r.range_usize(0, 45)) as u8,
            phase_shift_interval: r.range_usize(16, 64) as u64,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SimConfig {
    pub seeds: Vec<u64>,
    pub ticks: u64,
    pub heavy_cap: usize,
    pub explicit_single_seed: bool,
}

impl SimConfig {
    pub fn from_env() -> Self {
        let ticks = std::env::var("TI_SIM_TICKS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_TICKS);

        if let Ok(raw) = std::env::var("TI_SIM_SEED") {
            if let Some(seed) = parse_seed_str(&raw) {
                return Self {
                    seeds: vec![seed],
                    ticks,
                    heavy_cap: 1,
                    explicit_single_seed: true,
                };
            }
        }

        let count = std::env::var("TI_SIM_SEEDS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_SEEDS);

        let base = std::env::var("TI_SIM_BASE_SEED")
            .ok()
            .and_then(|v| parse_seed_str(&v))
            .unwrap_or(BASE_SEED_OFFSET + 1);

        let stress_env = std::env::var("TI_SIM_STRESS").ok();
        let stress = match stress_env.as_deref().map(str::trim) {
            Some(v) if v == "1" || v.eq_ignore_ascii_case("true") => true,
            Some(v) if v == "0" || v.eq_ignore_ascii_case("false") => false,
            _ => count > DEFAULT_SEEDS,
        };

        let heavy_override = std::env::var("TI_SIM_HEAVY_CAP")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0);

        let heavy_cap = match heavy_override {
            Some(cap) => cap.min(count),
            None if stress => count,
            None => count.min(4),
        };
        if heavy_cap < count {
            static LOGGED_HEAVY_CAP: Once = Once::new();
            LOGGED_HEAVY_CAP.call_once(|| {
                eprintln!(
                    "ti-sim: seeds={count} heavy_seeds={heavy_cap} ticks={ticks} (set TI_SIM_STRESS=1 for full {count}-seed heavy coverage)"
                );
            });
        }
        let seeds = (0..count).map(|i| base.wrapping_add(i as u64)).collect();
        Self {
            seeds,
            ticks,
            heavy_cap,
            explicit_single_seed: false,
        }
    }

    pub fn single_seed(seed: u64, ticks: u64) -> Self {
        Self {
            seeds: vec![seed],
            ticks: ticks.max(1),
            heavy_cap: 1,
            explicit_single_seed: true,
        }
    }

    pub fn multi_seed(base_seed: u64, count: usize, ticks: u64, stress: bool) -> Self {
        let n = count.max(1);
        let seeds = (0..n).map(|i| base_seed.wrapping_add(i as u64)).collect();
        Self {
            seeds,
            ticks: ticks.max(1),
            heavy_cap: if stress { n } else { n.min(4) },
            explicit_single_seed: false,
        }
    }

    pub fn heavy_seeds(&self) -> &[u64] {
        let n = self.seeds.len().min(self.heavy_cap.max(1));
        &self.seeds[..n]
    }

    pub fn heavy_seed_count(&self) -> usize {
        self.heavy_seeds().len()
    }

    pub fn is_heavy_throttled(&self) -> bool {
        self.heavy_seed_count() < self.seeds.len()
    }
}

pub fn parse_seed_str(s: &str) -> Option<u64> {
    let t = s.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else {
        t.parse::<u64>().ok()
    }
}

#[derive(Clone, Debug)]
pub struct SimFailure {
    pub suite: &'static str,
    pub scenario: &'static str,
    pub seed: u64,
    pub tick: u64,
    pub invariant: String,
    pub detail: String,
}

impl SimFailure {
    pub fn new(
        suite: &'static str,
        scenario: &'static str,
        seed: u64,
        tick: u64,
        invariant: impl Into<String>,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            suite,
            scenario,
            seed,
            tick,
            invariant: invariant.into(),
            detail: detail.into(),
        }
    }
}

impl fmt::Display for SimFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SIM_FAILURE suite={} scenario={} seed=0x{:016x} ({}) tick={} invariant=\"{}\" detail=\"{}\" repro=\"TI_SIM_SEED=0x{:016x} cargo test -p ti-sim -- --nocapture\" cli=\"ti-sim --suite {} --seed 0x{:016x}\"",
            self.suite,
            self.scenario,
            self.seed,
            self.seed,
            self.tick,
            self.invariant,
            self.detail,
            self.seed,
            self.suite,
            self.seed
        )
    }
}

impl std::error::Error for SimFailure {}

#[derive(Clone, Debug)]
pub struct SimReport {
    pub suite: &'static str,
    pub seeds_run: usize,
    pub ticks_total: u64,
    pub checks_passed: u64,
}

impl SimReport {
    pub fn new(suite: &'static str) -> Self {
        Self {
            suite,
            seeds_run: 0,
            ticks_total: 0,
            checks_passed: 0,
        }
    }

    pub fn merge(&mut self, other: &SimReport) {
        self.seeds_run = self.seeds_run.max(other.seeds_run);
        self.ticks_total += other.ticks_total;
        self.checks_passed += other.checks_passed;
    }
}

pub fn ulp_delta_f32(a: f32, b: f32) -> u32 {
    if a.is_nan() || b.is_nan() {
        return u32::MAX;
    }
    let to_ordered = |x: f32| -> u32 {
        let bits = x.to_bits();
        if (bits & 0x8000_0000) != 0 {
            !bits
        } else {
            bits ^ 0x8000_0000
        }
    };
    let oa = to_ordered(a);
    let ob = to_ordered(b);
    oa.abs_diff(ob)
}

pub fn check_close_f64(
    suite: &'static str,
    scenario: &'static str,
    seed: u64,
    tick: u64,
    label: &str,
    got: f64,
    expected: f64,
    atol: f64,
    rtol: f64,
) -> Result<(), SimFailure> {
    if !got.is_finite() || !expected.is_finite() {
        return Err(SimFailure::new(
            suite,
            scenario,
            seed,
            tick,
            format!("{label}: non-finite value"),
            format!("got={got} expected={expected}"),
        ));
    }
    let abs_err = (got - expected).abs();
    let tol = atol + rtol * expected.abs();
    if abs_err > tol {
        let rel_err = abs_err / (expected.abs().max(1e-12));
        let ulp = ulp_delta_f32(got as f32, expected as f32);
        return Err(SimFailure::new(
            suite,
            scenario,
            seed,
            tick,
            format!("{label}: numeric divergence exceeds budget"),
            format!(
                "got={got:.8e} expected={expected:.8e} abs_err={abs_err:.3e} rel_err={rel_err:.3e} tol={tol:.3e} ulp_f32={ulp}"
            ),
        ));
    }
    Ok(())
}

pub fn check_close_f32(
    suite: &'static str,
    scenario: &'static str,
    seed: u64,
    tick: u64,
    label: &str,
    got: f32,
    expected: f32,
    atol: f64,
    rtol: f64,
) -> Result<(), SimFailure> {
    check_close_f64(
        suite,
        scenario,
        seed,
        tick,
        label,
        got as f64,
        expected as f64,
        atol,
        rtol,
    )
}

pub fn check_invariant(
    suite: &'static str,
    scenario: &'static str,
    seed: u64,
    tick: u64,
    cond: bool,
    invariant: &str,
    detail: impl FnOnce() -> String,
) -> Result<(), SimFailure> {
    if cond {
        Ok(())
    } else {
        Err(SimFailure::new(suite, scenario, seed, tick, invariant, detail()))
    }
}

pub struct TempFileGuard {
    path: PathBuf,
}

impl TempFileGuard {
    pub fn new(tag: &str, seed: u64, ext: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("ti_sim_{tag}_{pid}_{seed:x}_{seq}.{ext}"));
        Self { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

pub struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    pub fn new(tag: &str, seed: u64) -> Result<Self, String> {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("ti_sim_{tag}_{pid}_{seed:x}_{seq}"));
        std::fs::create_dir_all(&path).map_err(|e| format!("create_dir_all {:?}: {e}", path))?;
        Ok(Self { path })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

thread_local! {
    static WORKER_DEPTH: Cell<usize> = const { Cell::new(0) };
}

struct WorkerDepthGuard;

impl WorkerDepthGuard {
    fn enter() -> Self {
        WORKER_DEPTH.with(|d| d.set(d.get() + 1));
        Self
    }
}

impl Drop for WorkerDepthGuard {
    fn drop(&mut self) {
        WORKER_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

fn in_sim_worker() -> bool {
    WORKER_DEPTH.with(|d| d.get() > 0)
}

pub fn sim_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        if let Ok(raw) = std::env::var("TI_SIM_THREADS") {
            if let Ok(n) = raw.trim().parse::<usize>() {
                if n > 0 {
                    return n;
                }
            }
        }
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .max(1)
    })
}

pub fn phys_cores() -> usize {
    static PHYS: OnceLock<usize> = OnceLock::new();
    let max_t = sim_threads();
    if max_t <= 1 {
        return 1;
    }
    let detected = *PHYS.get_or_init(|| {
        #[cfg(not(miri))]
        {
            let n = ti_cpu::detect_physical_cores().len();
            if n > 0 {
                return n;
            }
        }
        std::thread::available_parallelism()
            .map(|n| n.get().div_ceil(2))
            .unwrap_or(1)
            .max(1)
    });
    detected.min(max_t).max(1)
}

struct GovernorState {
    used_unpinned: usize,
    pinned_slots: usize,
    next_ticket: u64,
    pinned_waiters: VecDeque<(u64, usize)>,
}

struct ComputeGovernor {
    mu: Mutex<GovernorState>,
    cv: Condvar,
    total_slots: usize,
    phys_cores: usize,
}

struct WorkerSlotGuard<'a> {
    gov: &'a ComputeGovernor,
}

impl Drop for WorkerSlotGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.gov.mu.lock().unwrap_or_else(|e| e.into_inner());
        st.used_unpinned = st.used_unpinned.saturating_sub(1);
        self.gov.cv.notify_all();
    }
}

struct PinnedPoolGuard<'a> {
    gov: &'a ComputeGovernor,
}

impl Drop for PinnedPoolGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.gov.mu.lock().unwrap_or_else(|e| e.into_inner());
        st.pinned_slots = 0;
        self.gov.cv.notify_all();
    }
}

impl ComputeGovernor {
    fn new(total_slots: usize, phys_cores: usize) -> Self {
        let total = total_slots.max(1);
        Self {
            mu: Mutex::new(GovernorState {
                used_unpinned: 0,
                pinned_slots: 0,
                next_ticket: 0,
                pinned_waiters: VecDeque::new(),
            }),
            cv: Condvar::new(),
            total_slots: total,
            phys_cores: phys_cores.clamp(1, total),
        }
    }

    fn effective_pinned_slots(&self, n_threads: usize) -> usize {
        let n = n_threads.max(1);
        if n <= 1 {
            1
        } else if n >= self.phys_cores {
            self.total_slots
        } else {
            let scaled = n.saturating_mul(self.total_slots) / self.phys_cores;
            scaled.max(n).min(self.total_slots)
        }
    }

    fn acquire_worker_slot(&self) -> WorkerSlotGuard<'_> {
        let mut st = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let total_used = st.pinned_slots + st.used_unpinned;
            let blocked_by_cap = total_used >= self.total_slots;
            let blocked_by_waiter = if st.pinned_slots == 0 {
                st.pinned_waiters
                    .front()
                    .is_some_and(|&(_, want)| st.used_unpinned + want >= self.total_slots)
            } else {
                false
            };
            if !blocked_by_cap && !blocked_by_waiter {
                break;
            }
            st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        st.used_unpinned += 1;
        WorkerSlotGuard { gov: self }
    }

    fn acquire_pinned_pool(&self, n_threads: usize) -> PinnedPoolGuard<'_> {
        let want = self.effective_pinned_slots(n_threads);
        let mut st = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        let ticket = st.next_ticket;
        st.next_ticket = st.next_ticket.wrapping_add(1);
        st.pinned_waiters.push_back((ticket, want));
        while st.pinned_slots > 0
            || st.pinned_waiters.front().map(|&(t, _)| t) != Some(ticket)
            || st.used_unpinned + want > self.total_slots
        {
            st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        st.pinned_waiters.pop_front();
        st.pinned_slots = want;
        self.cv.notify_all();
        PinnedPoolGuard { gov: self }
    }
}

fn governor() -> &'static ComputeGovernor {
    static GOV: OnceLock<ComputeGovernor> = OnceLock::new();
    GOV.get_or_init(|| ComputeGovernor::new(sim_threads(), phys_cores()))
}

pub fn with_pinned_pool<R, F>(n_threads: usize, f: F) -> R
where
    R: Send,
    F: FnOnce() -> R + Send,
{
    assert!(
        !in_sim_worker(),
        "with_pinned_pool must not be called inside a parallel worker"
    );
    let _guard = governor().acquire_pinned_pool(n_threads);
    std::thread::scope(|s| {
        let h = s.spawn(|| {
            let _depth = WorkerDepthGuard::enter();
            f()
        });
        match h.join() {
            Ok(v) => v,
            Err(payload) => std::panic::resume_unwind(payload),
        }
    })
}

pub fn par_join<A, B, FA, FB>(fa: FA, fb: FB) -> (A, B)
where
    A: Send,
    B: Send,
    FA: FnOnce() -> A + Send,
    FB: FnOnce() -> B + Send,
{
    if sim_threads() <= 1 || in_sim_worker() {
        let a = fa();
        let b = fb();
        return (a, b);
    }
    std::thread::scope(|s| {
        let hb = s.spawn(fb);
        let a = fa();
        let b = match hb.join() {
            Ok(v) => v,
            Err(payload) => std::panic::resume_unwind(payload),
        };
        (a, b)
    })
}

pub fn try_par_map_indexed<T, E, F>(len: usize, max_workers: usize, f: F) -> Result<Vec<T>, E>
where
    T: Send,
    E: Send,
    F: Fn(usize) -> Result<T, E> + Sync,
{
    if len == 0 {
        return Ok(Vec::new());
    }
    let workers = len.min(max_workers.max(1)).min(sim_threads());
    if workers <= 1 || in_sim_worker() {
        let mut out = Vec::with_capacity(len);
        for idx in 0..len {
            out.push(f(idx)?);
        }
        return Ok(out);
    }

    let next = AtomicUsize::new(0);
    let stop_at = AtomicUsize::new(usize::MAX);
    let mut init_slots = Vec::with_capacity(len);
    for _ in 0..len {
        init_slots.push(None);
    }
    let slots: Mutex<Vec<Option<Result<T, E>>>> = Mutex::new(init_slots);
    let gov = governor();

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let _depth = WorkerDepthGuard::enter();
                loop {
                    let cur = next.load(Ordering::Relaxed);
                    if cur >= len || cur >= stop_at.load(Ordering::Acquire) {
                        break;
                    }
                    let slot_guard = gov.acquire_worker_slot();
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx >= len || idx >= stop_at.load(Ordering::Acquire) {
                        drop(slot_guard);
                        break;
                    }
                    let res = f(idx);
                    let is_err = res.is_err();
                    if is_err {
                        stop_at.fetch_min(idx, Ordering::AcqRel);
                    }
                    {
                        let mut guard = slots.lock().unwrap_or_else(|e| e.into_inner());
                        guard[idx] = Some(res);
                    }
                    drop(slot_guard);
                    if is_err {
                        break;
                    }
                }
            });
        }
    });

    let mut raw = slots.into_inner().unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::with_capacity(len);
    for slot in raw.drain(..) {
        if let Some(res) = slot {
            out.push(res?);
        }
    }
    assert_eq!(out.len(), len);
    Ok(out)
}

pub fn par_map_indexed<T, F>(len: usize, max_workers: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    match try_par_map_indexed(len, max_workers, |idx| Ok::<T, ()>(f(idx))) {
        Ok(v) => v,
        Err(()) => unreachable!(),
    }
}

pub fn run_seeds_parallel<T, F>(
    seeds: &[u64],
    max_workers: usize,
    f: F,
) -> Result<Vec<T>, SimFailure>
where
    T: Send,
    F: Fn(usize, u64) -> Result<T, SimFailure> + Sync,
{
    try_par_map_indexed(seeds.len(), max_workers, |idx| f(idx, seeds[idx]))
}
