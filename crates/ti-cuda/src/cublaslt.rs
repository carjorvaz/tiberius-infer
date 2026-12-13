use std::cell::RefCell;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::Path;
use std::sync::Arc;

use crate::cublas::{
    CublasStatus, CUBLAS_COMPUTE_32F, CUBLAS_OP_N, CUBLAS_OP_T, CUBLAS_STATUS_SUCCESS, CUDA_R_16F,
    CUDA_R_32F,
};
use crate::ffi::{CUdeviceptr, CUstream};
use crate::graph_cache::LruCacheCore;
use crate::{CudaBuffer, CudaStream};

pub type CublasLtHandleRaw = *mut c_void;
pub type CublasLtMatmulDescRaw = *mut c_void;
pub type CublasLtMatrixLayoutRaw = *mut c_void;
pub type CublasLtMatmulPreferenceRaw = *mut c_void;

pub const DEFAULT_CUBLASLT_CACHE_CAPACITY: usize = 256;
pub const CUBLASLT_MAX_ALIGNMENT_BYTES: u32 = 256;
pub const CUBLAS_STATUS_NOT_SUPPORTED: CublasStatus = 15;

pub const CUBLASLT_MATMUL_DESC_TRANSA: c_int = 3;
pub const CUBLASLT_MATMUL_DESC_TRANSB: c_int = 4;

pub const CUBLASLT_MATRIX_LAYOUT_ORDER: c_int = 1;
pub const CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT: c_int = 5;
pub const CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET: c_int = 6;

pub const CUBLASLT_ORDER_COL: c_int = 0;
pub const CUBLASLT_ORDER_ROW: c_int = 1;

pub const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: c_int = 1;
pub const CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK: c_int = 3;
pub const CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES: c_int = 5;
pub const CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES: c_int = 6;
pub const CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES: c_int = 7;
pub const CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES: c_int = 8;

pub const CUBLASLT_REDUCTION_SCHEME_NONE: u32 = 0;
pub const CUBLASLT_REDUCTION_SCHEME_INPLACE: u32 = 1;
pub const CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE: u32 = 2;
pub const CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE: u32 = 4;
pub const CUBLASLT_REDUCTION_SCHEME_MASK: u32 = 7;

const RTLD_LAZY: c_int = 0x1;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CublasLtMatmulAlgo {
    pub data: [u64; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CublasLtMatmulHeuristicResult {
    pub algo: CublasLtMatmulAlgo,
    pub workspace_size: u64,
    pub state: CublasStatus,
    pub waves_count: f32,
    pub reserved: [c_int; 4],
}

const _: () = assert!(core::mem::size_of::<CublasLtMatmulAlgo>() == 64);
const _: () = assert!(core::mem::align_of::<CublasLtMatmulAlgo>() == 8);
const _: () = assert!(core::mem::size_of::<CublasLtMatmulHeuristicResult>() == 96);
const _: () = assert!(core::mem::align_of::<CublasLtMatmulHeuristicResult>() == 8);

#[inline]
pub fn ptr_alignment_bytes(ptr: CUdeviceptr) -> u32 {
    if ptr == 0 {
        return 0;
    }
    let tz = ptr.trailing_zeros().min(8);
    1u32 << tz
}

#[inline]
pub fn matrix_alignment_bytes(
    ptr: CUdeviceptr,
    batch: usize,
    stride_elems: i64,
    elem_bytes: usize,
) -> Result<u32, String> {
    if ptr == 0 || elem_bytes == 0 {
        return Err("cuBLASLt matrix alignment requires non-null ptr and non-zero elem_bytes".to_string());
    }
    let mut bits = ptr;
    if batch > 1 {
        let stride_bytes = stride_elems
            .unsigned_abs()
            .checked_mul(elem_bytes as u64)
            .ok_or_else(|| format!("cuBLASLt stride byte offset overflow (stride={stride_elems})"))?;
        bits |= stride_bytes;
    }
    let tz = bits.trailing_zeros().min(8);
    Ok(1u32 << tz)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct CublasLtGemmKey {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub batch: usize,
    pub align_a: u16,
    pub align_b: u16,
    pub align_c: u16,
}

impl CublasLtGemmKey {
    pub fn new(m: usize, n: usize, k: usize, batch: usize) -> Result<Self, String> {
        Self::with_alignments(
            m,
            n,
            k,
            batch,
            CUBLASLT_MAX_ALIGNMENT_BYTES,
            CUBLASLT_MAX_ALIGNMENT_BYTES,
            CUBLASLT_MAX_ALIGNMENT_BYTES,
        )
    }

    pub fn with_alignments(
        m: usize,
        n: usize,
        k: usize,
        batch: usize,
        align_a: u32,
        align_b: u32,
        align_c: u32,
    ) -> Result<Self, String> {
        if m == 0 || n == 0 || k == 0 || batch == 0 {
            return Err(format!(
                "cuBLASLt GEMM dimensions must be non-zero (m={m}, n={n}, k={k}, batch={batch})"
            ));
        }
        let max_dim = i32::MAX as usize;
        if m > max_dim || n > max_dim || k > max_dim || batch > max_dim {
            return Err(format!(
                "cuBLASLt GEMM dimensions exceed i32::MAX (m={m}, n={n}, k={k}, batch={batch})"
            ));
        }
        for (label, a) in [("A", align_a), ("B", align_b), ("C", align_c)] {
            if !a.is_power_of_two() || a > CUBLASLT_MAX_ALIGNMENT_BYTES {
                return Err(format!(
                    "cuBLASLt matrix {label} alignment {a} must be power of two in 1..={CUBLASLT_MAX_ALIGNMENT_BYTES}"
                ));
            }
        }
        Ok(Self {
            m,
            n,
            k,
            batch,
            align_a: align_a as u16,
            align_b: align_b as u16,
            align_c: align_c as u16,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CublasLtCachedAlgo {
    pub algo: CublasLtMatmulAlgo,
    pub workspace_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CublasLtCacheEntry {
    Algo(CublasLtCachedAlgo),
    Unsupported,
}

#[derive(Debug)]
pub struct CublasLtAlgoCache {
    core: LruCacheCore<CublasLtGemmKey, CublasLtCacheEntry>,
    hits: u64,
    negative_hits: u64,
    misses: u64,
}

impl Default for CublasLtAlgoCache {
    fn default() -> Self {
        Self::new(DEFAULT_CUBLASLT_CACHE_CAPACITY)
    }
}

impl CublasLtAlgoCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            core: LruCacheCore::new(capacity),
            hits: 0,
            negative_hits: 0,
            misses: 0,
        }
    }

    pub fn with_default_capacity() -> Self {
        Self::new(DEFAULT_CUBLASLT_CACHE_CAPACITY)
    }

    #[inline]
    pub fn get(&mut self, key: &CublasLtGemmKey) -> Option<CublasLtCachedAlgo> {
        match self.core.get(key).copied() {
            Some(CublasLtCacheEntry::Algo(algo)) => Some(algo),
            _ => None,
        }
    }

    #[inline]
    pub fn get_entry(&mut self, key: &CublasLtGemmKey) -> Option<CublasLtCacheEntry> {
        self.core.get(key).copied()
    }

    #[inline]
    pub fn peek(&self, key: &CublasLtGemmKey) -> Option<CublasLtCachedAlgo> {
        match self.core.peek(key).copied() {
            Some(CublasLtCacheEntry::Algo(algo)) => Some(algo),
            _ => None,
        }
    }

    #[inline]
    pub fn peek_entry(&self, key: &CublasLtGemmKey) -> Option<CublasLtCacheEntry> {
        self.core.peek(key).copied()
    }

    pub fn insert(
        &mut self,
        key: CublasLtGemmKey,
        entry: CublasLtCachedAlgo,
    ) -> Option<(CublasLtGemmKey, CublasLtCacheEntry)> {
        self.core.insert(key, CublasLtCacheEntry::Algo(entry))
    }

    pub fn insert_entry(
        &mut self,
        key: CublasLtGemmKey,
        entry: CublasLtCacheEntry,
    ) -> Option<(CublasLtGemmKey, CublasLtCacheEntry)> {
        self.core.insert(key, entry)
    }

    pub fn get_or_query<F>(
        &mut self,
        key: CublasLtGemmKey,
        query: F,
    ) -> Result<CublasLtCachedAlgo, String>
    where
        F: FnOnce(CublasLtGemmKey) -> Result<Option<CublasLtCachedAlgo>, String>,
    {
        if let Some(entry) = self.core.get(&key).copied() {
            return match entry {
                CublasLtCacheEntry::Algo(hit) => {
                    self.hits = self.hits.saturating_add(1);
                    Ok(hit)
                }
                CublasLtCacheEntry::Unsupported => {
                    self.negative_hits = self.negative_hits.saturating_add(1);
                    Err(format!(
                        "cuBLASLt heuristic cached as unsupported for {key:?}"
                    ))
                }
            };
        }
        self.misses = self.misses.saturating_add(1);
        match query(key)? {
            Some(computed) => {
                if self.core.is_enabled() {
                    let _ = self.core.insert(key, CublasLtCacheEntry::Algo(computed));
                }
                Ok(computed)
            }
            None => {
                if self.core.is_enabled() {
                    let _ = self.core.insert(key, CublasLtCacheEntry::Unsupported);
                }
                Err(format!(
                    "cuBLASLt heuristic found no supported algorithm for {key:?}"
                ))
            }
        }
    }

    pub fn get_or_try_insert<F>(
        &mut self,
        key: CublasLtGemmKey,
        query: F,
    ) -> Result<CublasLtCachedAlgo, String>
    where
        F: FnOnce(CublasLtGemmKey) -> Result<CublasLtCachedAlgo, String>,
    {
        self.get_or_query(key, |k| query(k).map(Some))
    }

    pub fn clear(&mut self) {
        self.core.clear();
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.core.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.core.is_empty()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.core.capacity()
    }

    #[inline]
    pub fn hits(&self) -> u64 {
        self.hits
    }

    #[inline]
    pub fn negative_hits(&self) -> u64 {
        self.negative_hits
    }

    #[inline]
    pub fn misses(&self) -> u64 {
        self.misses
    }

    #[inline]
    pub fn evictions(&self) -> u64 {
        self.core.evictions()
    }
}

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

pub struct LibCublasLt {
    handle: *mut c_void,
    pub cublaslt_create: unsafe extern "C" fn(*mut CublasLtHandleRaw) -> CublasStatus,
    pub cublaslt_destroy: unsafe extern "C" fn(CublasLtHandleRaw) -> CublasStatus,
    pub cublaslt_matmul_desc_create:
        unsafe extern "C" fn(*mut CublasLtMatmulDescRaw, c_int, c_int) -> CublasStatus,
    pub cublaslt_matmul_desc_destroy:
        unsafe extern "C" fn(CublasLtMatmulDescRaw) -> CublasStatus,
    pub cublaslt_matmul_desc_set_attribute:
        unsafe extern "C" fn(CublasLtMatmulDescRaw, c_int, *const c_void, usize) -> CublasStatus,
    pub cublaslt_matrix_layout_create:
        unsafe extern "C" fn(*mut CublasLtMatrixLayoutRaw, c_int, u64, u64, i64) -> CublasStatus,
    pub cublaslt_matrix_layout_destroy:
        unsafe extern "C" fn(CublasLtMatrixLayoutRaw) -> CublasStatus,
    pub cublaslt_matrix_layout_set_attribute:
        unsafe extern "C" fn(CublasLtMatrixLayoutRaw, c_int, *const c_void, usize) -> CublasStatus,
    pub cublaslt_matmul_preference_create:
        unsafe extern "C" fn(*mut CublasLtMatmulPreferenceRaw) -> CublasStatus,
    pub cublaslt_matmul_preference_destroy:
        unsafe extern "C" fn(CublasLtMatmulPreferenceRaw) -> CublasStatus,
    pub cublaslt_matmul_preference_set_attribute: unsafe extern "C" fn(
        CublasLtMatmulPreferenceRaw,
        c_int,
        *const c_void,
        usize,
    ) -> CublasStatus,
    pub cublaslt_matmul_algo_get_heuristic: unsafe extern "C" fn(
        CublasLtHandleRaw,
        CublasLtMatmulDescRaw,
        CublasLtMatrixLayoutRaw,
        CublasLtMatrixLayoutRaw,
        CublasLtMatrixLayoutRaw,
        CublasLtMatrixLayoutRaw,
        CublasLtMatmulPreferenceRaw,
        c_int,
        *mut CublasLtMatmulHeuristicResult,
        *mut c_int,
    ) -> CublasStatus,
    pub cublaslt_matmul: unsafe extern "C" fn(
        CublasLtHandleRaw,
        CublasLtMatmulDescRaw,
        *const c_void,
        *const c_void,
        CublasLtMatrixLayoutRaw,
        *const c_void,
        CublasLtMatrixLayoutRaw,
        *const c_void,
        *const c_void,
        CublasLtMatrixLayoutRaw,
        *mut c_void,
        CublasLtMatrixLayoutRaw,
        *const CublasLtMatmulAlgo,
        *mut c_void,
        usize,
        CUstream,
    ) -> CublasStatus,
}

// SAFETY: LibCublasLt stores an immutable dlopen handle and resolved function pointers safe to share across threads.
unsafe impl Send for LibCublasLt {}
// SAFETY: LibCublasLt stores an immutable dlopen handle and resolved function pointers safe to share across threads.
unsafe impl Sync for LibCublasLt {}

impl Drop for LibCublasLt {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: self.handle was returned by dlopen and is closed once on Drop.
            unsafe { dlclose(self.handle) };
        }
    }
}

// SAFETY: Caller must provide a valid dlopen handle and ensure resolved symbol ABI matches pointer-sized fn type T.
unsafe fn load_sym<T>(handle: *mut c_void, name: &CStr) -> Result<T, String> {
    const {
        assert!(core::mem::size_of::<T>() == core::mem::size_of::<*mut c_void>());
        assert!(core::mem::align_of::<T>() == core::mem::align_of::<*mut c_void>());
    }
    // SAFETY: Caller guarantees handle is a valid dlopen handle and name is NUL-terminated.
    let p = unsafe { dlsym(handle, name.as_ptr()) };
    if p.is_null() {
        return Err(format!(
            "missing libcublasLt symbol: {}",
            name.to_string_lossy()
        ));
    }
    // SAFETY: p is non-null, T size/align matches *mut c_void (checked above), and caller guarantees symbol ABI matches T.
    Ok(unsafe { core::mem::transmute_copy(&p) })
}

impl LibCublasLt {
    pub fn load() -> Result<Self, String> {
        let mut candidates: Vec<String> = Vec::new();
        if let Ok(p) = std::env::var("CUBLASLT_LIB") {
            if !p.is_empty() {
                candidates.push(p);
            }
        }
        candidates.extend([
            "libcublasLt.so.12".to_string(),
            "libcublasLt.so.13".to_string(),
            "libcublasLt.so".to_string(),
        ]);
        if let Ok(ldp) = std::env::var("LD_LIBRARY_PATH") {
            for dir in ldp.split(':').filter(|d| !d.is_empty()) {
                for soname in ["libcublasLt.so.12", "libcublasLt.so.13", "libcublasLt.so"] {
                    let p = Path::new(dir).join(soname);
                    if p.exists() {
                        candidates.push(p.to_string_lossy().into_owned());
                    }
                }
            }
        }
        candidates.push("/run/opengl-driver/lib/libcublasLt.so.12".to_string());
        candidates.push("/run/opengl-driver/lib/libcublasLt.so.13".to_string());
        for var in ["CUDA_HOME", "CUDA_PATH", "TI_CUDA_HOME"] {
            if let Ok(home) = std::env::var(var) {
                if home.is_empty() {
                    continue;
                }
                for sub in [
                    "lib64/libcublasLt.so.12",
                    "lib/libcublasLt.so.12",
                    "lib64/libcublasLt.so.13",
                    "lib/libcublasLt.so.13",
                    "lib64/libcublasLt.so",
                    "lib/libcublasLt.so",
                ] {
                    let p = Path::new(&home).join(sub);
                    if p.exists() {
                        candidates.push(p.to_string_lossy().into_owned());
                    }
                }
            }
        }

        let mut handle = core::ptr::null_mut();
        for c in &candidates {
            let Ok(cs) = CString::new(c.as_str()) else {
                continue;
            };
            // SAFETY: cs is a valid NUL-terminated library path.
            let h = unsafe { dlopen(cs.as_ptr(), RTLD_LAZY) };
            if !h.is_null() {
                handle = h;
                break;
            }
        }
        if handle.is_null() {
            return Err(
                "could not dlopen libcublasLt.so.12/.13 (set CUBLASLT_LIB or LD_LIBRARY_PATH)"
                    .to_string(),
            );
        }

        // SAFETY: handle is a non-null libcublasLt dlopen handle and symbol signatures match cuBLASLt ABI.
        unsafe {
            let res = (|| -> Result<Self, String> {
                Ok(Self {
                    handle,
                    cublaslt_create: load_sym(handle, c"cublasLtCreate")?,
                    cublaslt_destroy: load_sym(handle, c"cublasLtDestroy")?,
                    cublaslt_matmul_desc_create: load_sym(handle, c"cublasLtMatmulDescCreate")?,
                    cublaslt_matmul_desc_destroy: load_sym(handle, c"cublasLtMatmulDescDestroy")?,
                    cublaslt_matmul_desc_set_attribute: load_sym(
                        handle,
                        c"cublasLtMatmulDescSetAttribute",
                    )?,
                    cublaslt_matrix_layout_create: load_sym(
                        handle,
                        c"cublasLtMatrixLayoutCreate",
                    )?,
                    cublaslt_matrix_layout_destroy: load_sym(
                        handle,
                        c"cublasLtMatrixLayoutDestroy",
                    )?,
                    cublaslt_matrix_layout_set_attribute: load_sym(
                        handle,
                        c"cublasLtMatrixLayoutSetAttribute",
                    )?,
                    cublaslt_matmul_preference_create: load_sym(
                        handle,
                        c"cublasLtMatmulPreferenceCreate",
                    )?,
                    cublaslt_matmul_preference_destroy: load_sym(
                        handle,
                        c"cublasLtMatmulPreferenceDestroy",
                    )?,
                    cublaslt_matmul_preference_set_attribute: load_sym(
                        handle,
                        c"cublasLtMatmulPreferenceSetAttribute",
                    )?,
                    cublaslt_matmul_algo_get_heuristic: load_sym(
                        handle,
                        c"cublasLtMatmulAlgoGetHeuristic",
                    )?,
                    cublaslt_matmul: load_sym(handle, c"cublasLtMatmul")?,
                })
            })();
            if res.is_err() {
                dlclose(handle);
            }
            res
        }
    }
}

struct MatmulDescGuard<'a> {
    lib: &'a LibCublasLt,
    raw: CublasLtMatmulDescRaw,
}

impl<'a> MatmulDescGuard<'a> {
    fn new(lib: &'a LibCublasLt, compute_type: c_int, scale_type: c_int) -> Result<Self, String> {
        let mut raw: CublasLtMatmulDescRaw = core::ptr::null_mut();
        // SAFETY: raw is a valid writable CublasLtMatmulDescRaw out-pointer.
        let rc = unsafe { (lib.cublaslt_matmul_desc_create)(&mut raw, compute_type, scale_type) };
        if rc != CUBLAS_STATUS_SUCCESS || raw.is_null() {
            return Err(format!("cublasLtMatmulDescCreate failed: status={rc}"));
        }
        Ok(Self { lib, raw })
    }

    fn set_op(&self, attr: c_int, op: c_int) -> Result<(), String> {
        // SAFETY: self.raw is live and op is a valid c_int matching cublasOperation_t ABI.
        let rc = unsafe {
            (self.lib.cublaslt_matmul_desc_set_attribute)(
                self.raw,
                attr,
                &op as *const c_int as *const c_void,
                core::mem::size_of::<c_int>(),
            )
        };
        if rc != CUBLAS_STATUS_SUCCESS {
            return Err(format!(
                "cublasLtMatmulDescSetAttribute(attr={attr}) failed: status={rc}"
            ));
        }
        Ok(())
    }
}

impl Drop for MatmulDescGuard<'_> {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: self.raw was created by cublasLtMatmulDescCreate and is destroyed once on Drop.
            unsafe {
                let _ = (self.lib.cublaslt_matmul_desc_destroy)(self.raw);
            }
        }
    }
}

struct MatrixLayoutGuard<'a> {
    lib: &'a LibCublasLt,
    raw: CublasLtMatrixLayoutRaw,
}

impl<'a> MatrixLayoutGuard<'a> {
    fn new(
        lib: &'a LibCublasLt,
        data_type: c_int,
        rows: usize,
        cols: usize,
        ld: usize,
    ) -> Result<Self, String> {
        let mut raw: CublasLtMatrixLayoutRaw = core::ptr::null_mut();
        // SAFETY: raw is a valid writable CublasLtMatrixLayoutRaw out-pointer.
        let rc = unsafe {
            (lib.cublaslt_matrix_layout_create)(
                &mut raw,
                data_type,
                rows as u64,
                cols as u64,
                ld as i64,
            )
        };
        if rc != CUBLAS_STATUS_SUCCESS || raw.is_null() {
            return Err(format!("cublasLtMatrixLayoutCreate failed: status={rc}"));
        }
        Ok(Self { lib, raw })
    }

    fn set_batched(&self, batch_count: usize, stride: i64) -> Result<(), String> {
        let cnt = i32::try_from(batch_count)
            .map_err(|_| format!("cuBLASLt batch_count {batch_count} exceeds i32::MAX"))?;
        // SAFETY: self.raw is live and cnt matches int32_t CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT ABI.
        let rc_cnt = unsafe {
            (self.lib.cublaslt_matrix_layout_set_attribute)(
                self.raw,
                CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                &cnt as *const i32 as *const c_void,
                core::mem::size_of::<i32>(),
            )
        };
        if rc_cnt != CUBLAS_STATUS_SUCCESS {
            return Err(format!(
                "cublasLtMatrixLayoutSetAttribute(BATCH_COUNT) failed: status={rc_cnt}"
            ));
        }
        // SAFETY: self.raw is live and stride matches int64_t STRIDED_BATCH_OFFSET ABI.
        let rc_stride = unsafe {
            (self.lib.cublaslt_matrix_layout_set_attribute)(
                self.raw,
                CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                &stride as *const i64 as *const c_void,
                core::mem::size_of::<i64>(),
            )
        };
        if rc_stride != CUBLAS_STATUS_SUCCESS {
            return Err(format!(
                "cublasLtMatrixLayoutSetAttribute(STRIDED_BATCH_OFFSET) failed: status={rc_stride}"
            ));
        }
        Ok(())
    }
}

impl Drop for MatrixLayoutGuard<'_> {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: self.raw was created by cublasLtMatrixLayoutCreate and is destroyed once on Drop.
            unsafe {
                let _ = (self.lib.cublaslt_matrix_layout_destroy)(self.raw);
            }
        }
    }
}

struct MatmulPreferenceGuard<'a> {
    lib: &'a LibCublasLt,
    raw: CublasLtMatmulPreferenceRaw,
}

impl<'a> MatmulPreferenceGuard<'a> {
    fn new(lib: &'a LibCublasLt) -> Result<Self, String> {
        let mut raw: CublasLtMatmulPreferenceRaw = core::ptr::null_mut();
        // SAFETY: raw is a valid writable CublasLtMatmulPreferenceRaw out-pointer.
        let rc = unsafe { (lib.cublaslt_matmul_preference_create)(&mut raw) };
        if rc != CUBLAS_STATUS_SUCCESS || raw.is_null() {
            return Err(format!(
                "cublasLtMatmulPreferenceCreate failed: status={rc}"
            ));
        }
        Ok(Self { lib, raw })
    }

    fn set_max_workspace_bytes(&self, bytes: u64) -> Result<(), String> {
        // SAFETY: self.raw is live and bytes matches uint64_t MAX_WORKSPACE_BYTES ABI.
        let rc = unsafe {
            (self.lib.cublaslt_matmul_preference_set_attribute)(
                self.raw,
                CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                &bytes as *const u64 as *const c_void,
                core::mem::size_of::<u64>(),
            )
        };
        if rc != CUBLAS_STATUS_SUCCESS {
            return Err(format!(
                "cublasLtMatmulPreferenceSetAttribute(MAX_WORKSPACE_BYTES) failed: status={rc}"
            ));
        }
        Ok(())
    }

    fn set_reduction_scheme_mask(&self, mask: u32) -> Result<(), String> {
        // SAFETY: self.raw is live and mask matches uint32_t REDUCTION_SCHEME_MASK ABI.
        let rc = unsafe {
            (self.lib.cublaslt_matmul_preference_set_attribute)(
                self.raw,
                CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                &mask as *const u32 as *const c_void,
                core::mem::size_of::<u32>(),
            )
        };
        if rc != CUBLAS_STATUS_SUCCESS {
            return Err(format!(
                "cublasLtMatmulPreferenceSetAttribute(REDUCTION_SCHEME_MASK) failed: status={rc}"
            ));
        }
        Ok(())
    }

    fn set_min_alignment(&self, attr: c_int, align_bytes: u32) -> Result<(), String> {
        // SAFETY: self.raw is live and align_bytes matches uint32_t MIN_ALIGNMENT_*_BYTES ABI.
        let rc = unsafe {
            (self.lib.cublaslt_matmul_preference_set_attribute)(
                self.raw,
                attr,
                &align_bytes as *const u32 as *const c_void,
                core::mem::size_of::<u32>(),
            )
        };
        if rc != CUBLAS_STATUS_SUCCESS {
            return Err(format!(
                "cublasLtMatmulPreferenceSetAttribute(attr={attr}, align={align_bytes}) failed: status={rc}"
            ));
        }
        Ok(())
    }
}

impl Drop for MatmulPreferenceGuard<'_> {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: self.raw was created by cublasLtMatmulPreferenceCreate and is destroyed once on Drop.
            unsafe {
                let _ = (self.lib.cublaslt_matmul_preference_destroy)(self.raw);
            }
        }
    }
}

pub struct CublasLtHandle {
    lib: Arc<LibCublasLt>,
    handle: CublasLtHandleRaw,
    workspace: Option<CudaBuffer>,
    deterministic: bool,
    cache: RefCell<CublasLtAlgoCache>,
}

// SAFETY: CublasLtHandle owns a unique cublasLtHandle_t moved exclusively between threads.
unsafe impl Send for CublasLtHandle {}

impl CublasLtHandle {
    pub fn new() -> Result<Self, String> {
        Self::with_config(DEFAULT_CUBLASLT_CACHE_CAPACITY, None, true)
    }

    pub fn with_workspace(workspace: CudaBuffer) -> Result<Self, String> {
        Self::with_config(DEFAULT_CUBLASLT_CACHE_CAPACITY, Some(workspace), true)
    }

    pub fn with_config(
        cache_capacity: usize,
        workspace: Option<CudaBuffer>,
        deterministic: bool,
    ) -> Result<Self, String> {
        let lib = Arc::new(LibCublasLt::load()?);
        let mut handle: CublasLtHandleRaw = core::ptr::null_mut();
        // SAFETY: handle is a valid writable CublasLtHandleRaw out-pointer.
        let rc = unsafe { (lib.cublaslt_create)(&mut handle) };
        if rc != CUBLAS_STATUS_SUCCESS || handle.is_null() {
            return Err(format!("cublasLtCreate failed: status={rc}"));
        }
        Ok(Self {
            lib,
            handle,
            workspace,
            deterministic,
            cache: RefCell::new(CublasLtAlgoCache::new(cache_capacity)),
        })
    }

    #[inline]
    pub fn workspace_bytes(&self) -> usize {
        self.workspace.as_ref().map_or(0, CudaBuffer::bytes)
    }

    #[inline]
    pub fn cache_len(&self) -> usize {
        self.cache.try_borrow().map_or(0, |c| c.len())
    }

    #[inline]
    pub fn cache_capacity(&self) -> usize {
        self.cache.try_borrow().map_or(0, |c| c.capacity())
    }

    #[inline]
    pub fn cache_hits(&self) -> u64 {
        self.cache.try_borrow().map_or(0, |c| c.hits())
    }

    #[inline]
    pub fn cache_negative_hits(&self) -> u64 {
        self.cache.try_borrow().map_or(0, |c| c.negative_hits())
    }

    #[inline]
    pub fn cache_misses(&self) -> u64 {
        self.cache.try_borrow().map_or(0, |c| c.misses())
    }

    #[inline]
    pub fn cache_evictions(&self) -> u64 {
        self.cache.try_borrow().map_or(0, |c| c.evictions())
    }

    pub fn clear_cache(&self) -> Result<(), String> {
        let mut cache = self
            .cache
            .try_borrow_mut()
            .map_err(|_| "CublasLtHandle algo cache re-entrantly borrowed".to_string())?;
        cache.clear();
        Ok(())
    }

    pub fn gemm_f16_tn_f32(
        &self,
        w_f16: CUdeviceptr,
        x_f16: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.gemm_f16_tn_f32_batched(w_f16, 0, x_f16, 0, y_f32, 0, m, n, k, 1, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f16_tn_f32_batched(
        &self,
        w_f16: CUdeviceptr,
        stride_w: i64,
        x_f16: CUdeviceptr,
        stride_x: i64,
        y_f32: CUdeviceptr,
        stride_y: i64,
        m: usize,
        n: usize,
        k: usize,
        batch: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if w_f16 == 0 || x_f16 == 0 || y_f32 == 0 {
            return Err("cuBLASLt GEMM received null device pointer".to_string());
        }
        let align_a = matrix_alignment_bytes(w_f16, batch, stride_w, 2)?;
        let align_b = matrix_alignment_bytes(x_f16, batch, stride_x, 2)?;
        let align_c = matrix_alignment_bytes(y_f32, batch, stride_y, 4)?;
        if align_a < 2 || align_b < 2 || align_c < 4 {
            return Err(format!(
                "cuBLASLt GEMM misaligned device pointers or strides (align_a={align_a}, align_b={align_b}, align_c={align_c})"
            ));
        }
        let key = CublasLtGemmKey::with_alignments(m, n, k, batch, align_a, align_b, align_c)?;

        {
            let mut cache = self
                .cache
                .try_borrow_mut()
                .map_err(|_| "CublasLtHandle algo cache re-entrantly borrowed".to_string())?;
            if let Some(CublasLtCacheEntry::Unsupported) = cache.peek_entry(&key) {
                let _ = cache.get_or_query(key, |_| Ok(None));
                return Err(format!(
                    "cuBLASLt heuristic cached as unsupported for {key:?}"
                ));
            }
        }

        let desc = MatmulDescGuard::new(&self.lib, CUBLAS_COMPUTE_32F, CUDA_R_32F)?;
        desc.set_op(CUBLASLT_MATMUL_DESC_TRANSA, CUBLAS_OP_T)?;
        desc.set_op(CUBLASLT_MATMUL_DESC_TRANSB, CUBLAS_OP_N)?;

        let layout_a = MatrixLayoutGuard::new(&self.lib, CUDA_R_16F, k, n, k)?;
        let layout_b = MatrixLayoutGuard::new(&self.lib, CUDA_R_16F, k, m, k)?;
        let layout_c = MatrixLayoutGuard::new(&self.lib, CUDA_R_32F, n, m, n)?;
        if batch > 1 {
            layout_a.set_batched(batch, stride_w)?;
            layout_b.set_batched(batch, stride_x)?;
            layout_c.set_batched(batch, stride_y)?;
        }

        let max_ws = self.workspace_bytes();
        let cached = {
            let mut cache = self
                .cache
                .try_borrow_mut()
                .map_err(|_| "CublasLtHandle algo cache re-entrantly borrowed".to_string())?;
            cache.get_or_query(key, |k| {
                let pref = MatmulPreferenceGuard::new(&self.lib)?;
                pref.set_max_workspace_bytes(max_ws as u64)?;
                pref.set_min_alignment(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, k.align_a as u32)?;
                pref.set_min_alignment(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, k.align_b as u32)?;
                pref.set_min_alignment(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, k.align_c as u32)?;
                pref.set_min_alignment(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, k.align_c as u32)?;
                if self.deterministic {
                    pref.set_reduction_scheme_mask(CUBLASLT_REDUCTION_SCHEME_NONE)?;
                }
                let mut result = CublasLtMatmulHeuristicResult::default();
                let mut returned: c_int = 0;
                // SAFETY: All descriptors, handle, and output buffers are valid for cublasLtMatmulAlgoGetHeuristic.
                let rc = unsafe {
                    (self.lib.cublaslt_matmul_algo_get_heuristic)(
                        self.handle,
                        desc.raw,
                        layout_a.raw,
                        layout_b.raw,
                        layout_c.raw,
                        layout_c.raw,
                        pref.raw,
                        1,
                        &mut result,
                        &mut returned,
                    )
                };
                if rc == CUBLAS_STATUS_NOT_SUPPORTED {
                    return Ok(None);
                }
                if rc != CUBLAS_STATUS_SUCCESS {
                    return Err(format!(
                        "cublasLtMatmulAlgoGetHeuristic failed: status={rc}"
                    ));
                }
                if returned <= 0 || result.state != CUBLAS_STATUS_SUCCESS {
                    return Ok(None);
                }
                let Ok(ws_need) = usize::try_from(result.workspace_size) else {
                    return Ok(None);
                };
                if ws_need > max_ws {
                    return Ok(None);
                }
                Ok(Some(CublasLtCachedAlgo {
                    algo: result.algo,
                    workspace_bytes: ws_need,
                }))
            })?
        };

        let (ws_ptr, ws_len) = match (&self.workspace, cached.workspace_bytes) {
            (Some(buf), need) if need > 0 && need <= buf.bytes() => {
                (buf.as_device_ptr() as usize as *mut c_void, buf.bytes())
            }
            (_, 0) => (core::ptr::null_mut(), 0usize),
            _ => {
                return Err(format!(
                    "cuBLASLt cached algo requires {} B workspace > available {} B",
                    cached.workspace_bytes, max_ws
                ));
            }
        };

        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        // SAFETY: Device pointers, descriptors, algo, workspace, and stream are validated and live for cublasLtMatmul.
        let rc = unsafe {
            (self.lib.cublaslt_matmul)(
                self.handle,
                desc.raw,
                &alpha as *const f32 as *const c_void,
                w_f16 as usize as *const c_void,
                layout_a.raw,
                x_f16 as usize as *const c_void,
                layout_b.raw,
                &beta as *const f32 as *const c_void,
                y_f32 as usize as *const c_void,
                layout_c.raw,
                y_f32 as usize as *mut c_void,
                layout_c.raw,
                &cached.algo,
                ws_ptr,
                ws_len,
                stream.raw(),
            )
        };
        if rc != CUBLAS_STATUS_SUCCESS {
            return Err(format!("cublasLtMatmul failed: status={rc}"));
        }
        Ok(())
    }
}

impl Drop for CublasLtHandle {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: self.handle was created by cublasLtCreate and is destroyed once on Drop.
            unsafe {
                let _ = (self.lib.cublaslt_destroy)(self.handle);
            }
        }
    }
}
