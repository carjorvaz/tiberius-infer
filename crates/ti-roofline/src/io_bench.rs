use std::collections::BTreeMap;
use std::ffi::{c_int, c_void, CString};
use std::fs::{File, OpenOptions};
use std::hint::black_box;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

pub const PAGE_SIZE: usize = 4096;
pub const ENGRAM_ROW_BYTES: usize = 100;

#[cfg(target_os = "linux")]
const O_RDONLY: c_int = 0;
#[cfg(target_os = "linux")]
const O_DIRECT: c_int = 0o40000;

#[cfg(target_os = "macos")]
const O_RDONLY: c_int = 0;
#[cfg(target_os = "macos")]
const F_NOCACHE: c_int = 48;

const PROT_READ: c_int = 0x1;
const MAP_SHARED: c_int = 0x1;
const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
const PROT_READ_WRITE: c_int = 0x3;
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
const MAP_PRIVATE_ANON: c_int = 0x22;

extern "C" {
    fn open(path: *const std::ffi::c_char, oflag: c_int, ...) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn pread(fd: c_int, buf: *mut c_void, count: usize, offset: i64) -> isize;
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> c_int;
    fn free(ptr: *mut c_void);
    #[cfg(target_os = "macos")]
    fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
    #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
    fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
    fn syscall(num: isize, ...) -> isize;
}

struct AlignedBuf {
    ptr: *mut u8,
}

// SAFETY: AlignedBuf uniquely owns its heap allocation and is never aliased across threads.
unsafe impl Send for AlignedBuf {}
// SAFETY: AlignedBuf provides no interior mutability through shared references.
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    fn new_page_aligned(len: usize) -> io::Result<Self> {
        let alloc_len = len.max(PAGE_SIZE);
        let mut raw: *mut c_void = core::ptr::null_mut();
        // SAFETY: PAGE_SIZE is a power-of-two multiple of pointer size and raw is valid out-param.
        let rc = unsafe { posix_memalign(&mut raw, PAGE_SIZE, alloc_len) };
        if rc != 0 || raw.is_null() {
            return Err(io::Error::from_raw_os_error(rc));
        }
        // SAFETY: posix_memalign succeeded and allocated at least alloc_len writable bytes at raw.
        unsafe { core::ptr::write_bytes(raw as *mut u8, 0, alloc_len) };
        Ok(Self {
            ptr: raw as *mut u8,
        })
    }

    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        // SAFETY: self.ptr was allocated by posix_memalign and is freed once on drop.
        unsafe { free(self.ptr as *mut c_void) };
    }
}

struct MappedRegion {
    ptr: *const u8,
    len: usize,
    fd: c_int,
}

// SAFETY: MappedRegion owns an immutable PROT_READ mapping and its backing fd.
unsafe impl Send for MappedRegion {}
// SAFETY: Concurrent read-only accesses to a PROT_READ mmap are data-race free.
unsafe impl Sync for MappedRegion {}

impl MappedRegion {
    fn open_read_shared(path: &Path, len: usize) -> io::Result<Self> {
        let c_path = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "interior NUL in path"))?;
        // SAFETY: c_path is a NUL-terminated path passed to POSIX open.
        let fd = unsafe { open(c_path.as_ptr(), O_RDONLY) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: fd is a valid open file descriptor and len > 0.
        let ptr = unsafe { mmap(core::ptr::null_mut(), len, PROT_READ, MAP_SHARED, fd, 0) };
        if ptr == MAP_FAILED {
            let err = io::Error::last_os_error();
            // SAFETY: fd is open and closed once on error path.
            unsafe { close(fd) };
            return Err(err);
        }
        Ok(Self {
            ptr: ptr as *const u8,
            len,
            fd,
        })
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr is valid for len immutable bytes for the lifetime of self.
        unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for MappedRegion {
    fn drop(&mut self) {
        // SAFETY: ptr/len came from mmap and fd came from open; both are released once on drop.
        unsafe {
            munmap(self.ptr as *mut c_void, self.len);
            close(self.fd);
        }
    }
}

struct DirectFd(c_int);

impl DirectFd {
    fn open(path: &Path) -> io::Result<(Self, bool)> {
        let c_path = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "interior NUL in path"))?;
        #[cfg(target_os = "linux")]
        {
            // SAFETY: c_path is a valid NUL-terminated C string passed to POSIX open.
            let fd = unsafe { open(c_path.as_ptr(), O_RDONLY | O_DIRECT) };
            if fd >= 0 {
                return Ok((Self(fd), true));
            }
            // SAFETY: c_path is a valid NUL-terminated C string passed to POSIX open.
            let fd_fallback = unsafe { open(c_path.as_ptr(), O_RDONLY) };
            if fd_fallback < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok((Self(fd_fallback), false))
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: c_path is a valid NUL-terminated C string passed to POSIX open.
            let fd = unsafe { open(c_path.as_ptr(), O_RDONLY) };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: fd is a valid open descriptor and F_NOCACHE takes a single c_int flag.
            let rc = unsafe { fcntl(fd, F_NOCACHE, 1) };
            Ok((Self(fd), rc == 0))
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            // SAFETY: c_path is a valid NUL-terminated C string passed to POSIX open.
            let fd = unsafe { open(c_path.as_ptr(), O_RDONLY) };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok((Self(fd), false))
        }
    }
}

impl Drop for DirectFd {
    fn drop(&mut self) {
        // SAFETY: self.0 is a valid owned file descriptor closed once on drop.
        unsafe { close(self.0) };
    }
}

#[derive(Clone, Copy, Debug)]
pub struct IoBenchSummary {
    pub direct_enabled: bool,
    pub pages_per_rep: usize,
    pub threads: usize,
    pub o_direct_4k_median_ms: f64,
    pub o_direct_4k_gbps: f64,
    pub mmap_4k_median_ms: f64,
    pub mmap_4k_gbps: f64,
    pub mmap_100b_median_ms: f64,
    pub mmap_100b_miops: f64,
    pub checksum_xor: u64,
}

pub fn make_random_page_indices(total_pages: usize, count: usize, seed: u64) -> Vec<(usize, usize)> {
    assert!(total_pages > 0);
    let mut s = seed;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let page = (z as usize) % total_pages;
        let row_in_page = ((z >> 32) as usize) % 40;
        out.push((page, row_in_page * ENGRAM_ROW_BYTES));
    }
    out
}

pub fn ensure_test_file(path: &Path, size_bytes: usize) -> io::Result<()> {
    if let Ok(meta) = std::fs::metadata(path) {
        if meta.len() as usize >= size_bytes {
            return Ok(());
        }
    }
    let mut f: File = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(path)?;
    let chunk_bytes = 1024 * 1024;
    let mut buf = vec![0u8; chunk_bytes];
    let mut written = 0usize;
    let mut page_idx = 0u64;
    while written < size_bytes {
        let todo = (size_bytes - written).min(chunk_bytes);
        for off in (0..todo).step_by(PAGE_SIZE) {
            let tag = page_idx.wrapping_mul(0x517C_C1B7_2722_0A95).to_le_bytes();
            buf[off..off + 8].copy_from_slice(&tag);
            buf[off + PAGE_SIZE - 8..off + PAGE_SIZE].copy_from_slice(&tag);
            page_idx += 1;
        }
        f.write_all(&buf[..todo])?;
        written += todo;
    }
    f.sync_all()?;
    Ok(())
}

fn median_f64(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn run_pread_4k(
    fd: c_int,
    indices: &[(usize, usize)],
    threads: usize,
) -> io::Result<(f64, u64)> {
    let idx_arc = Arc::new(indices.to_vec());
    let cursor = Arc::new(AtomicUsize::new(0));
    let t0 = Instant::now();
    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let idx = Arc::clone(&idx_arc);
        let cur = Arc::clone(&cursor);
        handles.push(thread::spawn(move || -> io::Result<u64> {
            let mut buf = AlignedBuf::new_page_aligned(PAGE_SIZE)?;
            let mut xsum = 0u64;
            loop {
                let start = cur.fetch_add(64, Ordering::Relaxed);
                if start >= idx.len() {
                    break;
                }
                let end = (start + 64).min(idx.len());
                for &(page, row_off) in &idx[start..end] {
                    let off = (page * PAGE_SIZE) as i64;
                    // SAFETY: buf is PAGE_SIZE-aligned and writable for PAGE_SIZE bytes; fd stays open until join.
                    let got = unsafe {
                        pread(fd, buf.as_mut_ptr() as *mut c_void, PAGE_SIZE, off)
                    };
                    if got != PAGE_SIZE as isize {
                        return Err(io::Error::last_os_error());
                    }
                    // SAFETY: row_off <= 39 * 100 and 3900 + 8 <= PAGE_SIZE; buf was populated by pread.
                    let word = unsafe {
                        core::ptr::read_unaligned(buf.ptr.add(row_off) as *const u64)
                    };
                    xsum ^= word;
                }
            }
            Ok(xsum)
        }));
    }
    let mut total_xor = 0u64;
    for h in handles {
        let res = h
            .join()
            .map_err(|_| io::Error::other("pread worker panicked"))?;
        total_xor ^= res?;
    }
    Ok((t0.elapsed().as_secs_f64() * 1000.0, total_xor))
}

fn run_mmap_gather(
    region: &MappedRegion,
    indices: &[(usize, usize)],
    threads: usize,
    copy_bytes: usize,
) -> io::Result<(f64, u64)> {
    assert!(copy_bytes >= 8 && copy_bytes <= PAGE_SIZE);
    let base_addr = region.ptr as usize;
    let total_len = region.len;
    let cursor = AtomicUsize::new(0);
    let t0 = Instant::now();
    let total_xor = thread::scope(|s| -> io::Result<u64> {
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            handles.push(s.spawn(|| -> u64 {
                let mut scratch = vec![0u8; copy_bytes];
                let mut xsum = 0u64;
                let base = base_addr as *const u8;
                loop {
                    let start = cursor.fetch_add(64, Ordering::Relaxed);
                    if start >= indices.len() {
                        break;
                    }
                    let end = (start + 64).min(indices.len());
                    for &(page, row_off) in &indices[start..end] {
                        let byte_off = if copy_bytes == PAGE_SIZE {
                            page * PAGE_SIZE
                        } else {
                            page * PAGE_SIZE + row_off
                        };
                        assert!(byte_off + copy_bytes <= total_len);
                        // SAFETY: byte_off + copy_bytes <= total_len checked above; region outlives scope and is disjoint from scratch.
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                base.add(byte_off),
                                scratch.as_mut_ptr(),
                                copy_bytes,
                            );
                        }
                        let probe_off = if copy_bytes == PAGE_SIZE { row_off } else { 0 };
                        // SAFETY: probe_off + 8 <= copy_bytes <= scratch.len().
                        let word = unsafe {
                            core::ptr::read_unaligned(scratch.as_ptr().add(probe_off) as *const u64)
                        };
                        xsum ^= word;
                    }
                }
                xsum
            }));
        }
        let mut agg = 0u64;
        for h in handles {
            agg ^= h
                .join()
                .map_err(|_| io::Error::other("mmap worker panicked"))?;
        }
        Ok(agg)
    })?;
    Ok((t0.elapsed().as_secs_f64() * 1000.0, total_xor))
}

pub fn benchmark_optane_paths(
    path: &Path,
    file_bytes: usize,
    pages_per_rep: usize,
    threads: usize,
    reps: usize,
) -> io::Result<IoBenchSummary> {
    let file_pages = file_bytes / PAGE_SIZE;
    assert!(file_pages > 0);
    assert!(threads > 0);
    assert!(reps > 0);
    let indices = make_random_page_indices(file_pages, pages_per_rep, 0xCAFE_BABE_1234_5678);

    let (direct_fd, direct_enabled) = DirectFd::open(path)?;
    let region = MappedRegion::open_read_shared(path, file_bytes)?;

    let (_, x_pread) = run_pread_4k(direct_fd.0, &indices, threads)?;
    let (_, x_mmap4k) = run_mmap_gather(&region, &indices, threads, PAGE_SIZE)?;
    let (_, x_mmap100) = run_mmap_gather(&region, &indices, threads, ENGRAM_ROW_BYTES)?;
    if x_pread != x_mmap4k || x_pread != x_mmap100 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "checksum mismatch across IO modes: pread={x_pread:#x} mmap4k={x_mmap4k:#x} mmap100={x_mmap100:#x}"
            ),
        ));
    }

    let mut pread_ms = Vec::with_capacity(reps);
    let mut mmap4k_ms = Vec::with_capacity(reps);
    let mut mmap100_ms = Vec::with_capacity(reps);

    for _ in 0..reps {
        pread_ms.push(run_pread_4k(direct_fd.0, &indices, threads)?.0);
        mmap4k_ms.push(run_mmap_gather(&region, &indices, threads, PAGE_SIZE)?.0);
        mmap100_ms.push(run_mmap_gather(&region, &indices, threads, ENGRAM_ROW_BYTES)?.0);
    }

    let med_pread = median_f64(pread_ms);
    let med_mmap4k = median_f64(mmap4k_ms);
    let med_mmap100 = median_f64(mmap100_ms);
    let bytes_4k = (pages_per_rep * PAGE_SIZE) as f64;

    Ok(IoBenchSummary {
        direct_enabled,
        pages_per_rep,
        threads,
        o_direct_4k_median_ms: med_pread,
        o_direct_4k_gbps: (bytes_4k / 1e9) / (med_pread * 1e-3),
        mmap_4k_median_ms: med_mmap4k,
        mmap_4k_gbps: (bytes_4k / 1e9) / (med_mmap4k * 1e-3),
        mmap_100b_median_ms: med_mmap100,
        mmap_100b_miops: (pages_per_rep as f64 / 1e6) / (med_mmap100 * 1e-3),
        checksum_xor: x_pread,
    })
}

#[derive(Clone, Debug)]
pub struct ImcBenchConfig {
    pub pool_path: PathBuf,
    pub pmem0_path: PathBuf,
    pub optane_file_bytes: usize,
    pub ddr_bytes: usize,
    pub tile_bytes: usize,
    pub secs: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct ImcPhaseRow {
    pub phase: &'static str,
    pub ddr_threads: usize,
    pub pool_threads: usize,
    pub pmem0_threads: usize,
    pub ddr_gbps: f64,
    pub pool_gbps: f64,
    pub pmem0_gbps: f64,
    pub total_gbps: f64,
    pub eta_imc: f64,
}

#[derive(Clone, Debug)]
pub struct ImcBenchReport {
    pub numa_node0_bound: bool,
    pub ddr_bytes: usize,
    pub optane_file_bytes: usize,
    pub tile_bytes: usize,
    pub secs: u64,
    pub rows: Vec<ImcPhaseRow>,
    pub checksum_xor: u64,
}

#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
struct ZoneAArena {
    raw_ptr: *mut c_void,
    raw_len: usize,
    ptr: *mut u8,
    len: usize,
    numa_bound: bool,
}

#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
// SAFETY: ZoneAArena uniquely owns its anonymous mapping and is never mutably aliased after init.
unsafe impl Send for ZoneAArena {}
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
// SAFETY: ZoneAArena exposes only immutable slices after construction.
unsafe impl Sync for ZoneAArena {}

#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
impl ZoneAArena {
    fn allocate_node0(need_bytes: usize) -> io::Result<Self> {
        const HP: usize = 2usize << 20;
        const MADV_HUGEPAGE: c_int = 14;
        const MPOL_PREFERRED: c_int = 1;
        const MPOL_BIND: c_int = 2;
        #[cfg(target_arch = "x86_64")]
        const SYS_MBIND: isize = 237;
        #[cfg(target_arch = "aarch64")]
        const SYS_MBIND: isize = 235;

        let need_2m = need_bytes
            .checked_add(HP - 1)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "ddr_bytes overflow"))?
            & !(HP - 1);
        let need_2m = need_2m.max(HP);
        let map_size = need_2m
            .checked_add(HP)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "map_size overflow"))?;

        // SAFETY: anonymous private mmap with validated non-zero length and RW permissions.
        let raw_ptr = unsafe {
            mmap(
                core::ptr::null_mut(),
                map_size,
                PROT_READ_WRITE,
                MAP_PRIVATE_ANON,
                -1,
                0,
            )
        };
        if raw_ptr == MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let aligned = (((raw_ptr as usize) + HP - 1) & !(HP - 1)) as *mut u8;
        let nodemask: usize = 1usize;
        // SAFETY: aligned..aligned+need_2m is a 2 MiB-aligned valid subrange of raw_ptr..raw_ptr+map_size.
        let rc_bind = unsafe {
            syscall(
                SYS_MBIND,
                aligned as *mut c_void,
                need_2m,
                MPOL_BIND,
                &nodemask as *const usize,
                64usize,
                0u32,
            )
        };
        let numa_bound = rc_bind == 0;
        if !numa_bound {
            // SAFETY: fallback mbind with MPOL_PREFERRED on the same validated mapping.
            let _ = unsafe {
                syscall(
                    SYS_MBIND,
                    aligned as *mut c_void,
                    need_2m,
                    MPOL_PREFERRED,
                    &nodemask as *const usize,
                    64usize,
                    0u32,
                )
            };
        }
        // SAFETY: aligned..aligned+need_2m is valid writable memory and MADV_HUGEPAGE is advisory.
        unsafe {
            let _ = madvise(aligned as *mut c_void, need_2m, MADV_HUGEPAGE);
        }

        let n_pages = need_2m / PAGE_SIZE;
        let n_thr = 4usize.min(n_pages.max(1));
        let base_addr = aligned as usize;
        let pages_per = (n_pages + n_thr - 1) / n_thr;
        thread::scope(|s| {
            for t in 0..n_thr {
                let p_lo = t * pages_per;
                let p_hi = (p_lo + pages_per).min(n_pages);
                if p_lo >= p_hi {
                    continue;
                }
                s.spawn(move || {
                    let base = base_addr as *mut u8;
                    for p in p_lo..p_hi {
                        let off = p * PAGE_SIZE;
                        let tag = (p as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).to_le_bytes();
                        // SAFETY: each worker touches a disjoint page range [p_lo..p_hi) within need_2m.
                        unsafe {
                            core::ptr::copy_nonoverlapping(tag.as_ptr(), base.add(off), 8);
                            core::ptr::copy_nonoverlapping(
                                tag.as_ptr(),
                                base.add(off + PAGE_SIZE - 8),
                                8,
                            );
                        }
                    }
                });
            }
        });

        Ok(Self {
            raw_ptr,
            raw_len: map_size,
            ptr: aligned,
            len: need_2m,
            numa_bound,
        })
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr..ptr+len is initialized and immutable after allocate_node0 returns.
        unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
    }
}

#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
impl Drop for ZoneAArena {
    fn drop(&mut self) {
        // SAFETY: raw_ptr and raw_len came directly from mmap in allocate_node0 and are released once.
        unsafe {
            let _ = munmap(self.raw_ptr, self.raw_len);
        }
    }
}

#[cfg(not(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
struct ZoneAArena {
    buf: Vec<u8>,
    numa_bound: bool,
}

#[cfg(not(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
impl ZoneAArena {
    fn allocate_node0(need_bytes: usize) -> io::Result<Self> {
        let len = need_bytes.max(PAGE_SIZE);
        let mut buf = vec![0u8; len];
        let mut p = 0u64;
        for off in (0..len).step_by(PAGE_SIZE) {
            let tag = p.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_le_bytes();
            if off + 8 <= len {
                buf[off..off + 8].copy_from_slice(&tag);
            }
            p += 1;
        }
        Ok(Self {
            buf,
            numa_bound: false,
        })
    }

    fn as_slice(&self) -> &[u8] {
        &self.buf
    }
}

#[inline]
fn stream_tile_u64_sum(tile: &[u8]) -> u64 {
    let mut s0 = 0u64;
    let mut s1 = 0u64;
    let mut s2 = 0u64;
    let mut s3 = 0u64;
    let mut s4 = 0u64;
    let mut s5 = 0u64;
    let mut s6 = 0u64;
    let mut s7 = 0u64;
    for cl in tile.chunks_exact(64) {
        s0 = s0.wrapping_add(u64::from_le_bytes([
            cl[0], cl[1], cl[2], cl[3], cl[4], cl[5], cl[6], cl[7],
        ]));
        s1 = s1.wrapping_add(u64::from_le_bytes([
            cl[8], cl[9], cl[10], cl[11], cl[12], cl[13], cl[14], cl[15],
        ]));
        s2 = s2.wrapping_add(u64::from_le_bytes([
            cl[16], cl[17], cl[18], cl[19], cl[20], cl[21], cl[22], cl[23],
        ]));
        s3 = s3.wrapping_add(u64::from_le_bytes([
            cl[24], cl[25], cl[26], cl[27], cl[28], cl[29], cl[30], cl[31],
        ]));
        s4 = s4.wrapping_add(u64::from_le_bytes([
            cl[32], cl[33], cl[34], cl[35], cl[36], cl[37], cl[38], cl[39],
        ]));
        s5 = s5.wrapping_add(u64::from_le_bytes([
            cl[40], cl[41], cl[42], cl[43], cl[44], cl[45], cl[46], cl[47],
        ]));
        s6 = s6.wrapping_add(u64::from_le_bytes([
            cl[48], cl[49], cl[50], cl[51], cl[52], cl[53], cl[54], cl[55],
        ]));
        s7 = s7.wrapping_add(u64::from_le_bytes([
            cl[56], cl[57], cl[58], cl[59], cl[60], cl[61], cl[62], cl[63],
        ]));
    }
    black_box(s0 ^ s1 ^ s2 ^ s3 ^ s4 ^ s5 ^ s6 ^ s7)
}

fn stream_tier_worker(
    region: &[u8],
    tile_bytes: usize,
    worker_idx: usize,
    tier_threads: usize,
    bar: &Barrier,
    dur: Duration,
) -> (f64, u64) {
    let n_tiles = region.len() / tile_bytes;
    if n_tiles == 0 {
        bar.wait();
        return (0.0, 0);
    }
    let stride = (n_tiles / tier_threads.max(1)).max(1);
    let mut tile_idx = (worker_idx.wrapping_mul(stride)) % n_tiles;
    let warm_off = tile_idx * tile_bytes;
    let mut xsum = stream_tile_u64_sum(&region[warm_off..warm_off + tile_bytes]);
    tile_idx = (tile_idx + 1) % n_tiles;

    bar.wait();
    let t0 = Instant::now();
    let mut bytes_read = 0usize;
    loop {
        let off = tile_idx * tile_bytes;
        xsum ^= stream_tile_u64_sum(&region[off..off + tile_bytes]);
        bytes_read = bytes_read.saturating_add(tile_bytes);
        tile_idx += 1;
        if tile_idx == n_tiles {
            tile_idx = 0;
        }
        if t0.elapsed() >= dur {
            break;
        }
    }
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    ((bytes_read as f64 / 1e9) / elapsed_s, xsum)
}

fn run_imc_window(
    ddr: &[u8],
    pool: &[u8],
    pmem0: &[u8],
    ddr_threads: usize,
    pool_threads: usize,
    pmem0_threads: usize,
    tile_bytes: usize,
    dur: Duration,
) -> io::Result<(f64, f64, f64, u64)> {
    let total_thr = ddr_threads + pool_threads + pmem0_threads;
    if total_thr == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "run_imc_window requires at least 1 thread",
        ));
    }
    let bar = Barrier::new(total_thr);
    thread::scope(|s| -> io::Result<(f64, f64, f64, u64)> {
        let mut handles = Vec::with_capacity(total_thr);
        for w in 0..ddr_threads {
            let b = &bar;
            handles.push(s.spawn(move || {
                let (gbps, x) = stream_tier_worker(ddr, tile_bytes, w, ddr_threads, b, dur);
                (0u8, gbps, x)
            }));
        }
        for w in 0..pool_threads {
            let b = &bar;
            handles.push(s.spawn(move || {
                let (gbps, x) = stream_tier_worker(pool, tile_bytes, w, pool_threads, b, dur);
                (1u8, gbps, x)
            }));
        }
        for w in 0..pmem0_threads {
            let b = &bar;
            handles.push(s.spawn(move || {
                let (gbps, x) = stream_tier_worker(pmem0, tile_bytes, w, pmem0_threads, b, dur);
                (2u8, gbps, x)
            }));
        }
        let mut ddr_gbps = 0.0f64;
        let mut pool_gbps = 0.0f64;
        let mut pmem0_gbps = 0.0f64;
        let mut xsum = 0u64;
        for h in handles {
            let (tier, gbps, x) = h
                .join()
                .map_err(|_| io::Error::other("imc stream worker panicked"))?;
            match tier {
                0 => ddr_gbps += gbps,
                1 => pool_gbps += gbps,
                _ => pmem0_gbps += gbps,
            }
            xsum ^= x;
        }
        Ok((ddr_gbps, pool_gbps, pmem0_gbps, xsum))
    })
}

fn solo_ref_lookup(map: &BTreeMap<usize, f64>, thr: usize) -> f64 {
    if thr == 0 {
        return 0.0;
    }
    map.get(&thr).copied().unwrap_or(0.0)
}

pub fn benchmark_imc_contention(cfg: &ImcBenchConfig) -> io::Result<ImcBenchReport> {
    if cfg.tile_bytes < PAGE_SIZE || cfg.tile_bytes % 64 != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "tile_bytes must be >= 4096 and a multiple of 64",
        ));
    }
    if cfg.optane_file_bytes < cfg.tile_bytes || cfg.ddr_bytes < cfg.tile_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "optane_file_bytes and ddr_bytes must each be >= tile_bytes",
        ));
    }
    if cfg.secs == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "secs must be >= 1",
        ));
    }

    ensure_test_file(&cfg.pool_path, cfg.optane_file_bytes)?;
    ensure_test_file(&cfg.pmem0_path, cfg.optane_file_bytes)?;
    let pool_map = MappedRegion::open_read_shared(&cfg.pool_path, cfg.optane_file_bytes)?;
    let pmem0_map = MappedRegion::open_read_shared(&cfg.pmem0_path, cfg.optane_file_bytes)?;
    let ddr_arena = ZoneAArena::allocate_node0(cfg.ddr_bytes)?;

    let ddr = ddr_arena.as_slice();
    let pool = pool_map.as_slice();
    let pmem0 = pmem0_map.as_slice();
    let dur = Duration::from_secs(cfg.secs);

    let mut solo_ddr: BTreeMap<usize, f64> = BTreeMap::new();
    let mut solo_pool: BTreeMap<usize, f64> = BTreeMap::new();
    let mut solo_pmem0: BTreeMap<usize, f64> = BTreeMap::new();
    let mut rows = Vec::with_capacity(32);
    let mut checksum_xor = 0u64;

    for &d in &[1usize, 4, 6, 7, 8, 12] {
        let (dg, pg, qg, x) = run_imc_window(ddr, pool, pmem0, d, 0, 0, cfg.tile_bytes, dur)?;
        checksum_xor ^= x;
        solo_ddr.insert(d, dg);
        rows.push(ImcPhaseRow {
            phase: "solo_ddr",
            ddr_threads: d,
            pool_threads: 0,
            pmem0_threads: 0,
            ddr_gbps: dg,
            pool_gbps: pg,
            pmem0_gbps: qg,
            total_gbps: dg + pg + qg,
            eta_imc: 1.0,
        });
    }

    for &p in &[1usize, 3, 4, 5, 6, 8, 10, 12] {
        let (dg, pg, qg, x) = run_imc_window(ddr, pool, pmem0, 0, p, 0, cfg.tile_bytes, dur)?;
        checksum_xor ^= x;
        solo_pool.insert(p, pg);
        rows.push(ImcPhaseRow {
            phase: "solo_pool",
            ddr_threads: 0,
            pool_threads: p,
            pmem0_threads: 0,
            ddr_gbps: dg,
            pool_gbps: pg,
            pmem0_gbps: qg,
            total_gbps: dg + pg + qg,
            eta_imc: 1.0,
        });
    }

    for &q in &[1usize, 2, 4, 6] {
        let (dg, pg, qg, x) = run_imc_window(ddr, pool, pmem0, 0, 0, q, cfg.tile_bytes, dur)?;
        checksum_xor ^= x;
        solo_pmem0.insert(q, qg);
        rows.push(ImcPhaseRow {
            phase: "solo_pmem0",
            ddr_threads: 0,
            pool_threads: 0,
            pmem0_threads: q,
            ddr_gbps: dg,
            pool_gbps: pg,
            pmem0_gbps: qg,
            total_gbps: dg + pg + qg,
            eta_imc: 1.0,
        });
    }

    for &(p, q) in &[(4usize, 1usize), (6, 2), (8, 2), (10, 2)] {
        let (dg, pg, qg, x) = run_imc_window(ddr, pool, pmem0, 0, p, q, cfg.tile_bytes, dur)?;
        checksum_xor ^= x;
        let total = dg + pg + qg;
        let denom = solo_ref_lookup(&solo_pool, p) + solo_ref_lookup(&solo_pmem0, q);
        let eta = if denom > 0.0 { total / denom } else { 0.0 };
        rows.push(ImcPhaseRow {
            phase: "5dimm_optane",
            ddr_threads: 0,
            pool_threads: p,
            pmem0_threads: q,
            ddr_gbps: dg,
            pool_gbps: pg,
            pmem0_gbps: qg,
            total_gbps: total,
            eta_imc: eta,
        });
    }

    for &(d, p, q) in &[
        (6usize, 5usize, 0usize),
        (7, 4, 0),
        (8, 3, 0),
        (6, 4, 1),
        (6, 4, 2),
        (8, 3, 1),
        (4, 6, 2),
    ] {
        let (dg, pg, qg, x) = run_imc_window(ddr, pool, pmem0, d, p, q, cfg.tile_bytes, dur)?;
        checksum_xor ^= x;
        let total = dg + pg + qg;
        let denom = solo_ref_lookup(&solo_ddr, d)
            + solo_ref_lookup(&solo_pool, p)
            + solo_ref_lookup(&solo_pmem0, q);
        let eta = if denom > 0.0 { total / denom } else { 0.0 };
        rows.push(ImcPhaseRow {
            phase: "concurrent_imc",
            ddr_threads: d,
            pool_threads: p,
            pmem0_threads: q,
            ddr_gbps: dg,
            pool_gbps: pg,
            pmem0_gbps: qg,
            total_gbps: total,
            eta_imc: eta,
        });
    }

    Ok(ImcBenchReport {
        numa_node0_bound: ddr_arena.numa_bound,
        ddr_bytes: ddr.len(),
        optane_file_bytes: cfg.optane_file_bytes,
        tile_bytes: cfg.tile_bytes,
        secs: cfg.secs,
        rows,
        checksum_xor,
    })
}
