#![deny(unsafe_op_in_unsafe_fn)]

pub mod arena;
pub mod async_copy;
pub mod cublas;
pub mod cublaslt;
pub mod ffi;
pub mod graph_cache;
pub mod ortho_proj_ptx;
pub mod ptx;
pub mod ptxgen_bridge;

pub use arena::{
    CudaScratchArena, ScratchArenaBuilder, ScratchArenaLayout, ScratchRegion,
    DEFAULT_ARENA_ALIGNMENT, PHASE_MASK_ALL,
};
pub use async_copy::{
    defer_drop_bg, defer_drop_bg_with_ctx, BgDropQueue, CopyEventSlot, CopySlotPhase,
    CopySlotState, DEFER_DROP_QUEUE_CAP,
};
pub use cublas::{CublasHandle, CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_16F, CUDA_R_32F};
pub use cublaslt::{
    matrix_alignment_bytes, ptr_alignment_bytes, CublasLtAlgoCache, CublasLtCacheEntry,
    CublasLtCachedAlgo, CublasLtGemmKey, CublasLtHandle, CublasLtMatmulAlgo,
    CublasLtMatmulHeuristicResult, LibCublasLt, CUBLASLT_MAX_ALIGNMENT_BYTES,
    DEFAULT_CUBLASLT_CACHE_CAPACITY,
};
pub use ffi::{CUtexObject, CU_CTX_SCHED_AUTO, CU_CTX_SCHED_SPIN};
pub use graph_cache::{LruCacheCore, LruGraphCache, DEFAULT_GRAPH_CACHE_CAPACITY};
pub use ortho_proj_ptx::{
    DeviceOrthoProjLayer, OrthoProjPtx, ORTHO_PROJ_MAX_RANK, ORTHO_PROJ_STATIC_SMEM_BYTES,
};
pub use ptxgen_bridge::{
    audit_and_load_ptx_source, audit_ptxgen_source, emit_and_load_ptxgen_module, fnv1a_64_ptx,
    load_ptxgen_recipe_module, parse_ptxgen_env_with, ptxgen_enabled_from_env, PtxGenCacheKey,
    PtxGenModuleCache, DEFAULT_PTXGEN_MODULE_CACHE_CAPACITY, PTXGEN_MAX_BYTES,
};

use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use ffi::{
    CUcontext, CUdevice, CUdeviceptr, CUevent, CUfunction, CUgraph, CUgraphExec,
    CUmemAccessDesc, CUmemAllocationProp, CUmemGenericAllocationHandle, CUmodule, CUstream,
    LibCuda, CUDA_ERROR_NOT_READY, CUDA_SUCCESS, CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES,
    CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY, CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS,
    CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS_V1,
    CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
    CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, CU_MEMHOSTALLOC_DEVICEMAP,
    CU_MEMHOSTREGISTER_DEVICEMAP, CU_MEMHOSTREGISTER_PORTABLE, CU_MEMHOSTREGISTER_READ_ONLY,
    CU_MEM_ALLOC_GRANULARITY_MINIMUM, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
    CU_STREAM_NON_BLOCKING, CU_STREAM_WAIT_VALUE_FLUSH, CU_STREAM_WAIT_VALUE_GEQ,
    CU_STREAM_WRITE_VALUE_DEFAULT,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sm75TargetProfile {
    pub compute_cap_major: u32,
    pub compute_cap_minor: u32,
    pub vram_mib: u32,
    pub shared_mem_per_sm_bytes: u32,
    pub dp4a_tile_smem_bytes: u32,
}

pub const TIBERIUS_SM75: Sm75TargetProfile = Sm75TargetProfile {
    compute_cap_major: 7,
    compute_cap_minor: 5,
    vram_mib: 22_528,
    shared_mem_per_sm_bytes: 65_536,
    dp4a_tile_smem_bytes: 17_920,
};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeJobDesc {
    pub expert_id: u32,
    pub n_rows: u32,
    pub k_cols: u32,
    pub block_offset: u32,
}

pub const NVCC_SM75_FLAGS: &[&str] = &[
    "-O3",
    "-arch=sm_75",
    "-std=c++17",
    "--use_fast_math",
    "-lineinfo",
];

pub const MAX_THREADS_PER_BLOCK: u32 = 1024;
pub const MAX_CTA_SMEM_BYTES: u32 = TIBERIUS_SM75.dp4a_tile_smem_bytes;

pub fn validate_launch_config(
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    smem_bytes: u32,
) -> Result<(), String> {
    if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
        return Err(format!("invalid CUDA grid dimensions: {grid:?}"));
    }
    if block.0 == 0 || block.1 == 0 || block.2 == 0 {
        return Err(format!("invalid CUDA block dimensions: {block:?}"));
    }
    let threads = block.0.saturating_mul(block.1).saturating_mul(block.2);
    if threads > MAX_THREADS_PER_BLOCK {
        return Err(format!(
            "CUDA block thread count {threads} exceeds {MAX_THREADS_PER_BLOCK}"
        ));
    }
    if smem_bytes > TIBERIUS_SM75.shared_mem_per_sm_bytes {
        return Err(format!(
            "CUDA dynamic smem {smem_bytes} B exceeds sm_75 SM limit {} B",
            TIBERIUS_SM75.shared_mem_per_sm_bytes
        ));
    }
    Ok(())
}

pub fn validate_sm75_static_smem(smem_bytes: u32) -> Result<(), String> {
    if smem_bytes > MAX_CTA_SMEM_BYTES {
        return Err(format!(
            "CUDA CTA static smem {smem_bytes} B exceeds sm_75 cap {MAX_CTA_SMEM_BYTES} B"
        ));
    }
    Ok(())
}

pub fn validate_buffer_range(
    byte_offset: usize,
    len: usize,
    capacity: usize,
) -> Result<(), String> {
    match byte_offset.checked_add(len) {
        Some(end) if end <= capacity => Ok(()),
        _ => Err(format!(
            "CUDA buffer range [{byte_offset}..+{len}) out of bounds for capacity {capacity}"
        )),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapturePhase {
    Capturing,
    Finalized,
    Aborted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CaptureStateMachine {
    phase: CapturePhase,
}

impl CaptureStateMachine {
    #[inline]
    pub const fn begin() -> Self {
        Self {
            phase: CapturePhase::Capturing,
        }
    }

    #[inline]
    pub const fn phase(self) -> CapturePhase {
        self.phase
    }

    #[inline]
    pub const fn is_active(self) -> bool {
        matches!(self.phase, CapturePhase::Capturing)
    }

    #[inline]
    pub fn finish(&mut self) -> Result<(), String> {
        if !self.is_active() {
            return Err(format!("capture already ended in phase {:?}", self.phase));
        }
        self.phase = CapturePhase::Finalized;
        Ok(())
    }

    #[inline]
    pub fn abort_on_drop(&mut self) -> bool {
        if self.is_active() {
            self.phase = CapturePhase::Aborted;
            true
        } else {
            false
        }
    }
}

#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub ordinal: i32,
    pub name: String,
    pub driver_version: i32,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub sms: i32,
    pub smem_per_sm: i32,
}

pub(crate) struct CudaContextInner {
    pub(crate) lib: Arc<LibCuda>,
    dev: CUdevice,
    ctx: CUcontext,
    ctx_flags: u32,
    can_flush_remote_writes: bool,
    can_use_stream_mem_ops_v1: bool,
}

// SAFETY: CudaContextInner owns an immutable LibCuda and live CUcontext synchronized via CUDA driver calls.
unsafe impl Send for CudaContextInner {}
// SAFETY: CudaContextInner binds its CUcontext per thread via cuCtxSetCurrent and destroys it once on final Drop.
unsafe impl Sync for CudaContextInner {}

impl CudaContextInner {
    pub(crate) fn set_current(&self) -> Result<(), String> {
        // SAFETY: self.ctx is a live CUcontext owned by self across this Arc lifetime.
        let rc = unsafe { (self.lib.cu_ctx_set_current)(self.ctx) };
        self.lib.check(rc, "cuCtxSetCurrent")
    }

    pub(crate) fn with_current<R>(&self, f: impl FnOnce() -> R) -> R {
        let mut prev: CUcontext = core::ptr::null_mut();
        let mut switched = false;
        if let Some(get_cur) = self.lib.cu_ctx_get_current {
            // SAFETY: prev is a valid writable CUcontext out-pointer.
            let rc_get = unsafe { get_cur(&mut prev) };
            if rc_get != CUDA_SUCCESS || prev != self.ctx {
                // SAFETY: self.ctx is a live CUcontext owned by self across this scope.
                let rc_set = unsafe { (self.lib.cu_ctx_set_current)(self.ctx) };
                switched = rc_set == CUDA_SUCCESS;
            }
        } else {
            // SAFETY: self.ctx is a live CUcontext owned by self across this scope.
            let rc_set = unsafe { (self.lib.cu_ctx_set_current)(self.ctx) };
            switched = rc_set == CUDA_SUCCESS;
        }
        let out = f();
        if switched {
            // SAFETY: prev was the calling thread's prior CUcontext (or NULL to unbind).
            unsafe {
                let _ = (self.lib.cu_ctx_set_current)(prev);
            }
        }
        out
    }
}

impl Drop for CudaContextInner {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            // SAFETY: self.ctx is non-null and destroyed once when the final Arc reference drops.
            unsafe {
                (self.lib.cu_ctx_destroy)(self.ctx);
            }
        }
    }
}

pub fn parse_cuda_sched_spin_env_with<F>(get_env: F) -> bool
where
    F: Fn(&str) -> Option<String>,
{
    match get_env("TI_CUDA_SCHED_SPIN") {
        Some(raw) => {
            let v = raw.trim().to_ascii_lowercase();
            v == "1" || v == "true" || v == "yes" || v == "on" || v == "spin"
        }
        None => false,
    }
}

pub fn cuda_ctx_flags_from_env_with<F>(get_env: F) -> u32
where
    F: Fn(&str) -> Option<String>,
{
    if parse_cuda_sched_spin_env_with(get_env) {
        CU_CTX_SCHED_SPIN
    } else {
        CU_CTX_SCHED_AUTO
    }
}

pub fn cuda_sched_spin_enabled_from_env() -> bool {
    parse_cuda_sched_spin_env_with(|k| std::env::var(k).ok())
}

pub struct CudaContext {
    inner: Arc<CudaContextInner>,
}

impl CudaContext {
    pub(crate) fn inner_arc(&self) -> Arc<CudaContextInner> {
        Arc::clone(&self.inner)
    }

    pub fn new(ordinal: i32) -> Result<Self, String> {
        let flags = cuda_ctx_flags_from_env_with(|k| std::env::var(k).ok());
        Self::new_with_flags(ordinal, flags)
    }

    pub fn new_with_flags(ordinal: i32, ctx_flags: u32) -> Result<Self, String> {
        let lib = Arc::new(LibCuda::load()?);
        // SAFETY: cuInit(0) initializes the loaded CUDA driver API.
        let rc_init = unsafe { (lib.cu_init)(0) };
        lib.check(rc_init, "cuInit")?;
        let mut count: c_int = 0;
        // SAFETY: count is a valid writable c_int out-pointer.
        let rc_cnt = unsafe { (lib.cu_device_get_count)(&mut count) };
        lib.check(rc_cnt, "cuDeviceGetCount")?;
        if ordinal < 0 || ordinal >= count {
            return Err(format!("CUDA device ordinal {ordinal} out of range (count={count})"));
        }
        let mut dev: CUdevice = 0;
        // SAFETY: ordinal is bounds-checked in 0..count and dev is a writable out-pointer.
        let rc_dev = unsafe { (lib.cu_device_get)(&mut dev, ordinal) };
        lib.check(rc_dev, "cuDeviceGet")?;
        let mut ctx: CUcontext = core::ptr::null_mut();
        // SAFETY: dev is a valid CUdevice handle and ctx is a writable out-pointer.
        let rc_ctx = unsafe { (lib.cu_ctx_create)(&mut ctx, ctx_flags as c_uint, dev) };
        lib.check(rc_ctx, "cuCtxCreate_v2")?;
        let mut flush_attr: c_int = 0;
        // SAFETY: dev is a valid CUdevice handle and flush_attr is a writable out-pointer.
        let rc_flush = unsafe {
            (lib.cu_device_get_attribute)(
                &mut flush_attr,
                CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES,
                dev,
            )
        };
        let can_flush_remote_writes = rc_flush == CUDA_SUCCESS && flush_attr != 0;
        let mut v1_attr: c_int = 0;
        // SAFETY: dev is a valid CUdevice handle and v1_attr is a writable out-pointer.
        let rc_v1 = unsafe {
            (lib.cu_device_get_attribute)(
                &mut v1_attr,
                CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1,
                dev,
            )
        };
        let can_use_stream_mem_ops_v1 = rc_v1 == CUDA_SUCCESS && v1_attr != 0;
        Ok(Self {
            inner: Arc::new(CudaContextInner {
                lib,
                dev,
                ctx,
                ctx_flags,
                can_flush_remote_writes,
                can_use_stream_mem_ops_v1,
            }),
        })
    }

    pub fn ctx_flags(&self) -> u32 {
        self.inner.ctx_flags
    }

    pub fn device_info(&self, ordinal: i32) -> Result<DeviceInfo, String> {
        let mut driver_version: c_int = 0;
        // SAFETY: driver_version is a valid writable c_int out-pointer.
        let rc_ver = unsafe { (self.inner.lib.cu_driver_get_version)(&mut driver_version) };
        self.inner.lib.check(rc_ver, "cuDriverGetVersion")?;
        let mut name_buf = [0u8; 128];
        // SAFETY: name_buf provides name_buf.len() writable bytes for self.inner.dev.
        let rc_name = unsafe {
            (self.inner.lib.cu_device_get_name)(
                name_buf.as_mut_ptr() as *mut c_char,
                name_buf.len() as c_int,
                self.inner.dev,
            )
        };
        self.inner.lib.check(rc_name, "cuDeviceGetName")?;
        let nul = name_buf.iter().position(|&b| b == 0).unwrap_or(name_buf.len());
        let name = String::from_utf8_lossy(&name_buf[..nul]).into_owned();
        let attr = |a: c_int| -> Result<i32, String> {
            let mut v: c_int = 0;
            // SAFETY: v is a valid writable c_int out-pointer for self.inner.dev.
            let rc_attr = unsafe { (self.inner.lib.cu_device_get_attribute)(&mut v, a, self.inner.dev) };
            self.inner.lib.check(rc_attr, "cuDeviceGetAttribute")?;
            Ok(v)
        };
        Ok(DeviceInfo {
            ordinal,
            name,
            driver_version,
            cc_major: attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
            cc_minor: attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
            sms: attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
            smem_per_sm: attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR)?,
        })
    }

    pub fn load_ptx(&self, ptx_nul_terminated: &[u8]) -> Result<CudaModule, String> {
        let mut owned;
        let ptr = if ptx_nul_terminated.last() == Some(&0) {
            ptx_nul_terminated.as_ptr()
        } else {
            owned = Vec::with_capacity(ptx_nul_terminated.len() + 1);
            owned.extend_from_slice(ptx_nul_terminated);
            owned.push(0);
            owned.as_ptr()
        };
        let mut module: CUmodule = core::ptr::null_mut();
        // SAFETY: ptr points to a NUL-terminated PTX buffer alive across this call.
        let rc = unsafe { (self.inner.lib.cu_module_load_data)(&mut module, ptr as *const c_void) };
        self.inner.lib.check(rc, "cuModuleLoadData")?;
        Ok(CudaModule {
            ctx: Arc::clone(&self.inner),
            module,
        })
    }

    pub fn alloc_bytes(&self, bytes: usize) -> Result<CudaBuffer, String> {
        let mut dptr: CUdeviceptr = 0;
        // SAFETY: dptr is writable and allocation size is at least 4 bytes.
        let rc = unsafe { (self.inner.lib.cu_mem_alloc)(&mut dptr, bytes.max(4)) };
        self.inner.lib.check(rc, "cuMemAlloc_v2")?;
        Ok(CudaBuffer {
            ctx: Arc::clone(&self.inner),
            dptr,
            bytes,
        })
    }

    pub fn mem_info(&self) -> Result<(usize, usize), String> {
        let mut free = 0usize;
        let mut total = 0usize;
        if let Some(f) = self.inner.lib.cu_mem_get_info {
            // SAFETY: free and total are valid writable usize out-pointers.
            let rc = unsafe { f(&mut free, &mut total) };
            self.inner.lib.check(rc, "cuMemGetInfo_v2")?;
            Ok((free, total))
        } else {
            Err("cuMemGetInfo_v2 not available".to_string())
        }
    }

    pub fn alloc_pinned_bytes(&self, bytes: usize) -> Result<CudaPinnedBuffer, String> {
        let mut ptr: *mut c_void = core::ptr::null_mut();
        let alloc_bytes = bytes.max(4);
        // SAFETY: ptr is writable and alloc_bytes is non-zero.
        let rc = unsafe { (self.inner.lib.cu_mem_host_alloc)(&mut ptr, alloc_bytes, 0) };
        self.inner.lib.check(rc, "cuMemHostAlloc")?;
        Ok(CudaPinnedBuffer {
            ctx: Arc::clone(&self.inner),
            ptr: ptr as *mut u8,
            bytes: alloc_bytes,
        })
    }

    pub fn alloc_mapped_pinned_bytes(&self, bytes: usize) -> Result<CudaMappedPinnedBuffer, String> {
        self.set_current()?;
        let dptr_fn = self
            .inner
            .lib
            .cu_mem_host_get_device_pointer
            .ok_or_else(|| "cuMemHostGetDevicePointer_v2 unavailable in libcuda".to_string())?;
        let mut ptr: *mut c_void = core::ptr::null_mut();
        let alloc_bytes = bytes.max(16);
        // SAFETY: ptr is writable and alloc_bytes is at least 16 bytes.
        let rc_alloc = unsafe {
            (self.inner.lib.cu_mem_host_alloc)(&mut ptr, alloc_bytes, CU_MEMHOSTALLOC_DEVICEMAP)
        };
        self.inner.lib.check(rc_alloc, "cuMemHostAlloc(DEVICEMAP)")?;
        let mut dptr: CUdeviceptr = 0;
        // SAFETY: ptr was allocated with CU_MEMHOSTALLOC_DEVICEMAP and dptr is writable.
        let rc = unsafe { dptr_fn(&mut dptr, ptr, 0) };
        if rc != CUDA_SUCCESS || dptr == 0 {
            // SAFETY: ptr was returned by cuMemHostAlloc and is freed on error rollback.
            unsafe {
                (self.inner.lib.cu_mem_free_host)(ptr);
            }
            self.inner.lib.check(rc, "cuMemHostGetDevicePointer_v2")?;
            return Err("cuMemHostGetDevicePointer_v2 returned null device pointer".to_string());
        }
        Ok(CudaMappedPinnedBuffer {
            ctx: Arc::clone(&self.inner),
            ptr: ptr as *mut u8,
            dptr,
            bytes: alloc_bytes,
        })
    }

    pub fn new_stream(&self) -> Result<CudaStream, String> {
        let mut stream: CUstream = core::ptr::null_mut();
        // SAFETY: stream is a valid writable CUstream out-pointer.
        let rc = unsafe { (self.inner.lib.cu_stream_create)(&mut stream, 0) };
        self.inner.lib.check(rc, "cuStreamCreate")?;
        Ok(CudaStream {
            ctx: Arc::clone(&self.inner),
            stream,
        })
    }

    pub fn new_stream_low_priority(&self) -> Result<CudaStream, String> {
        self.set_current()?;
        if let (Some(get_range), Some(create_prio)) = (
            self.inner.lib.cu_ctx_get_stream_priority_range,
            self.inner.lib.cu_stream_create_with_priority,
        ) {
            let mut least: c_int = 0;
            let mut greatest: c_int = 0;
            // SAFETY: least and greatest are valid writable c_int out-pointers.
            let rc_range = unsafe { get_range(&mut least, &mut greatest) };
            if rc_range == CUDA_SUCCESS {
                let mut stream: CUstream = core::ptr::null_mut();
                // SAFETY: stream is writable and least was returned by cuCtxGetStreamPriorityRange.
                let rc_prio = unsafe { create_prio(&mut stream, CU_STREAM_NON_BLOCKING, least) };
                if rc_prio == CUDA_SUCCESS {
                    return Ok(CudaStream {
                        ctx: Arc::clone(&self.inner),
                        stream,
                    });
                }
            }
        }
        self.new_stream()
    }

    pub fn set_current(&self) -> Result<(), String> {
        self.inner.set_current()
    }

    pub fn new_event(&self) -> Result<CudaEvent, String> {
        let mut ev: CUevent = core::ptr::null_mut();
        // SAFETY: ev is a valid writable CUevent out-pointer.
        let rc = unsafe { (self.inner.lib.cu_event_create)(&mut ev, 0) };
        self.inner.lib.check(rc, "cuEventCreate")?;
        Ok(CudaEvent {
            ctx: Arc::clone(&self.inner),
            ev,
        })
    }
}

// SAFETY: CUDA driver handles are safe to transfer across threads when externally synchronized.
unsafe impl Send for CudaContext {}
// SAFETY: CUDA module handles belong to the context and may move with synchronized ownership.
unsafe impl Send for CudaModule {}
// SAFETY: CUDA function handles are immutable pointers into their owning module.
unsafe impl Send for CudaFunction {}
// SAFETY: CUDA stream handles are safe to transfer across threads with exclusive ownership.
unsafe impl Send for CudaStream {}

pub struct CudaBuffer {
    ctx: Arc<CudaContextInner>,
    dptr: CUdeviceptr,
    bytes: usize,
}

impl CudaBuffer {
    #[inline]
    pub fn as_device_ptr(&self) -> CUdeviceptr {
        self.dptr
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn upload_async<T>(&self, src: &[T], stream: &CudaStream) -> Result<(), String> {
        let nbytes = core::mem::size_of_val(src);
        assert!(nbytes <= self.bytes);
        // SAFETY: nbytes <= self.bytes and src provides nbytes readable host bytes.
        let rc = unsafe {
            (self.ctx.lib.cu_memcpy_htod_async)(
                self.dptr,
                src.as_ptr() as *const c_void,
                nbytes,
                stream.raw(),
            )
        };
        self.ctx.lib.check(rc, "cuMemcpyHtoDAsync_v2")
    }

    pub fn download_async<T>(&self, dst: &mut [T], stream: &CudaStream) -> Result<(), String> {
        self.download_at_async(0, dst, stream)
    }

    pub fn upload_at_async<T>(
        &self,
        byte_offset: usize,
        src: &[T],
        stream: &CudaStream,
    ) -> Result<(), String> {
        let nbytes = core::mem::size_of_val(src);
        assert!(byte_offset.checked_add(nbytes).is_some_and(|end| end <= self.bytes));
        if nbytes == 0 {
            return Ok(());
        }
        // SAFETY: byte_offset + nbytes <= self.bytes and src provides nbytes readable host bytes.
        let rc = unsafe {
            (self.ctx.lib.cu_memcpy_htod_async)(
                self.dptr + byte_offset as u64,
                src.as_ptr() as *const c_void,
                nbytes,
                stream.raw(),
            )
        };
        self.ctx.lib.check(rc, "cuMemcpyHtoDAsync_v2")
    }

    // SAFETY: Caller must guarantee host_ptr..host_ptr+len remains valid and readable until stream completes.
    pub unsafe fn upload_at_async_raw(
        &self,
        byte_offset: usize,
        host_ptr: *const u8,
        len: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        assert!(byte_offset.checked_add(len).is_some_and(|end| end <= self.bytes));
        assert!(len == 0 || !host_ptr.is_null());
        if len == 0 {
            return Ok(());
        }
        // SAFETY: Device range is bounds-checked above and caller upholds host_ptr..host_ptr+len validity.
        let rc = unsafe {
            (self.ctx.lib.cu_memcpy_htod_async)(
                self.dptr + byte_offset as u64,
                host_ptr as *const c_void,
                len,
                stream.raw(),
            )
        };
        self.ctx.lib.check(rc, "cuMemcpyHtoDAsync_v2")
    }

    pub fn download_at_async<T>(
        &self,
        byte_offset: usize,
        dst: &mut [T],
        stream: &CudaStream,
    ) -> Result<(), String> {
        let nbytes = core::mem::size_of_val(dst);
        assert!(byte_offset.checked_add(nbytes).is_some_and(|end| end <= self.bytes));
        if nbytes == 0 {
            return Ok(());
        }
        // SAFETY: byte_offset + nbytes <= self.bytes and dst provides nbytes writable host bytes.
        let rc = unsafe {
            (self.ctx.lib.cu_memcpy_dtoh_async)(
                dst.as_mut_ptr() as *mut c_void,
                self.dptr + byte_offset as u64,
                nbytes,
                stream.raw(),
            )
        };
        self.ctx.lib.check(rc, "cuMemcpyDtoHAsync_v2")
    }

    pub fn copy_from_dev_async(
        &self,
        dst_byte_offset: usize,
        src_dptr: CUdeviceptr,
        nbytes: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        assert!(dst_byte_offset.checked_add(nbytes).is_some_and(|end| end <= self.bytes));
        if nbytes == 0 {
            return Ok(());
        }
        // SAFETY: dst_byte_offset + nbytes <= self.bytes and src_dptr is a valid device range on stream.
        let rc = unsafe {
            (self.ctx.lib.cu_memcpy_dtod_async)(
                self.dptr + dst_byte_offset as u64,
                src_dptr,
                nbytes,
                stream.raw(),
            )
        };
        self.ctx.lib.check(rc, "cuMemcpyDtoDAsync_v2")
    }

    pub fn memset_zero_async(
        &self,
        byte_offset: usize,
        nbytes: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        assert!(byte_offset.checked_add(nbytes).is_some_and(|end| end <= self.bytes));
        if nbytes == 0 {
            return Ok(());
        }
        // SAFETY: byte_offset + nbytes <= self.bytes for self.dptr.
        let rc = unsafe {
            (self.ctx.lib.cu_memset_d8_async)(
                self.dptr + byte_offset as u64,
                0,
                nbytes,
                stream.raw(),
            )
        };
        self.ctx.lib.check(rc, "cuMemsetD8Async")
    }
}

pub struct CudaPinnedBuffer {
    ctx: Arc<CudaContextInner>,
    ptr: *mut u8,
    bytes: usize,
}

// SAFETY: CudaPinnedBuffer owns exclusive cuMemHostAlloc memory valid until Drop.
unsafe impl Send for CudaPinnedBuffer {}
// SAFETY: Shared immutable access to pinned host memory is thread-safe.
unsafe impl Sync for CudaPinnedBuffer {}

impl CudaPinnedBuffer {
    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr..ptr+bytes is owned pinned host memory valid for &self lifetime.
        unsafe { core::slice::from_raw_parts(self.ptr, self.bytes) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: ptr..ptr+bytes is exclusively owned pinned host memory valid for &mut self.
        unsafe { core::slice::from_raw_parts_mut(self.ptr, self.bytes) }
    }
}

impl Drop for CudaPinnedBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let ptr = self.ptr as *mut c_void;
            self.ctx.with_current(|| {
                // SAFETY: ptr is non-null, allocated by cuMemHostAlloc on self.ctx, and freed once on Drop.
                unsafe {
                    (self.ctx.lib.cu_mem_free_host)(ptr);
                }
            });
        }
    }
}

pub struct CudaMappedPinnedBuffer {
    ctx: Arc<CudaContextInner>,
    ptr: *mut u8,
    dptr: CUdeviceptr,
    bytes: usize,
}

// SAFETY: CudaMappedPinnedBuffer owns exclusive mapped pinned host memory valid until Drop.
unsafe impl Send for CudaMappedPinnedBuffer {}
// SAFETY: Shared access to mapped pinned pointers is externally synchronized across CPU and GPU.
unsafe impl Sync for CudaMappedPinnedBuffer {}

impl CudaMappedPinnedBuffer {
    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub fn as_device_ptr(&self) -> CUdeviceptr {
        self.dptr
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr..ptr+bytes is owned mapped pinned memory valid for &self lifetime.
        unsafe { core::slice::from_raw_parts(self.ptr, self.bytes) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: ptr..ptr+bytes is exclusively owned mapped pinned memory valid for &mut self lifetime.
        unsafe { core::slice::from_raw_parts_mut(self.ptr, self.bytes) }
    }
}

impl Drop for CudaMappedPinnedBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let ptr = self.ptr as *mut c_void;
            self.ctx.with_current(|| {
                // SAFETY: ptr is non-null, allocated by cuMemHostAlloc on self.ctx, and freed once on Drop.
                unsafe {
                    (self.ctx.lib.cu_mem_free_host)(ptr);
                }
            });
        }
    }
}

pub struct CudaVmmChunk {
    ctx: Arc<CudaContextInner>,
    handle: CUmemGenericAllocationHandle,
    bytes: usize,
}

// SAFETY: CudaVmmChunk owns a unique CUmemGenericAllocationHandle released once on Drop.
unsafe impl Send for CudaVmmChunk {}

impl CudaVmmChunk {
    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for CudaVmmChunk {
    fn drop(&mut self) {
        if self.handle != 0 {
            if let Some(rel) = self.ctx.lib.cu_mem_release {
                let handle = self.handle;
                self.ctx.with_current(|| {
                    // SAFETY: handle was allocated by cuMemCreate on self.ctx and is unmapped before Drop.
                    unsafe {
                        let _ = rel(handle);
                    }
                });
            }
        }
    }
}

pub struct CudaVmmRange {
    ctx: Arc<CudaContextInner>,
    dev: CUdevice,
    base: CUdeviceptr,
    granularity: usize,
    total_chunks: usize,
    mapped: Vec<CudaVmmChunk>,
}

// SAFETY: CudaVmmRange owns a unique reserved VA range and mapped VMM chunks freed on Drop.
unsafe impl Send for CudaVmmRange {}

impl CudaVmmRange {
    #[inline]
    pub fn as_device_ptr(&self) -> CUdeviceptr {
        self.base
    }

    #[inline]
    pub fn granularity(&self) -> usize {
        self.granularity
    }

    #[inline]
    pub fn reserved_bytes(&self) -> usize {
        self.total_chunks * self.granularity
    }

    #[inline]
    pub fn mapped_chunks(&self) -> usize {
        self.mapped.len()
    }

    #[inline]
    pub fn mapped_bytes(&self) -> usize {
        self.mapped.len() * self.granularity
    }

    #[inline]
    pub fn capacity_chunks(&self) -> usize {
        self.total_chunks
    }

    pub fn map_chunk(&mut self, chunk: CudaVmmChunk) -> Result<(), (CudaVmmChunk, String)> {
        if self.mapped.len() >= self.total_chunks {
            return Err((chunk, "CudaVmmRange reserved VA capacity exhausted".to_string()));
        }
        if chunk.bytes != self.granularity {
            return Err((chunk, "CudaVmmChunk granularity mismatch".to_string()));
        }
        let (Some(map_fn), Some(acc_fn)) = (self.ctx.lib.cu_mem_map, self.ctx.lib.cu_mem_set_access) else {
            return Err((chunk, "CUDA VMM symbols unavailable".to_string()));
        };
        let va = self.base + (self.mapped.len() * self.granularity) as u64;
        // SAFETY: va is granularity-aligned inside reserved range and chunk.handle is a valid allocation.
        let rc_map = unsafe { map_fn(va, self.granularity, 0, chunk.handle, 0) };
        if rc_map != CUDA_SUCCESS {
            let err = match self.ctx.lib.check(rc_map, "cuMemMap") {
                Err(e) => e,
                Ok(()) => format!("cuMemMap failed (CUresult={rc_map})"),
            };
            return Err((chunk, err));
        }
        let desc = CUmemAccessDesc::device_rw(self.dev);
        // SAFETY: va..va+granularity was just mapped and desc points to valid CUmemAccessDesc.
        let rc_acc = unsafe { acc_fn(va, self.granularity, &desc, 1) };
        if rc_acc != CUDA_SUCCESS {
            if let Some(unmap_fn) = self.ctx.lib.cu_mem_unmap {
                // SAFETY: Roll back mapping after cuMemSetAccess failure.
                unsafe {
                    let _ = unmap_fn(va, self.granularity);
                }
            }
            let err = match self.ctx.lib.check(rc_acc, "cuMemSetAccess") {
                Err(e) => e,
                Ok(()) => format!("cuMemSetAccess failed (CUresult={rc_acc})"),
            };
            return Err((chunk, err));
        }
        self.mapped.push(chunk);
        Ok(())
    }

    pub fn unmap_pop(&mut self) -> Result<Option<CudaVmmChunk>, String> {
        let Some(chunk) = self.mapped.pop() else {
            return Ok(None);
        };
        let unmap_fn = self
            .ctx
            .lib
            .cu_mem_unmap
            .ok_or_else(|| "cuMemUnmap unavailable".to_string())?;
        let va = self.base + (self.mapped.len() * self.granularity) as u64;
        // SAFETY: va..va+granularity is currently mapped by this CudaVmmRange.
        let rc = unsafe { unmap_fn(va, self.granularity) };
        self.ctx.lib.check(rc, "cuMemUnmap")?;
        Ok(Some(chunk))
    }

    pub fn upload_at_async<T>(
        &self,
        byte_offset: usize,
        src: &[T],
        stream: &CudaStream,
    ) -> Result<(), String> {
        let nbytes = core::mem::size_of_val(src);
        let mapped = self.mapped_bytes();
        if byte_offset.checked_add(nbytes).is_none_or(|end| end > mapped) {
            return Err(format!(
                "CudaVmmRange::upload_at_async out of bounds: off={byte_offset} len={nbytes} mapped={mapped}"
            ));
        }
        if nbytes == 0 {
            return Ok(());
        }
        // SAFETY: byte_offset + nbytes <= mapped_bytes() and src provides nbytes readable host bytes.
        let rc = unsafe {
            (self.ctx.lib.cu_memcpy_htod_async)(
                self.base + byte_offset as u64,
                src.as_ptr() as *const c_void,
                nbytes,
                stream.raw(),
            )
        };
        self.ctx.lib.check(rc, "cuMemcpyHtoDAsync_v2")
    }

    // SAFETY: Caller must guarantee host_ptr..host_ptr+len remains valid and readable until stream completes.
    pub unsafe fn upload_at_async_raw(
        &self,
        byte_offset: usize,
        host_ptr: *const u8,
        len: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let mapped = self.mapped_bytes();
        if byte_offset.checked_add(len).is_none_or(|end| end > mapped) {
            return Err(format!(
                "CudaVmmRange::upload_at_async_raw out of bounds: off={byte_offset} len={len} mapped={mapped}"
            ));
        }
        if len > 0 && host_ptr.is_null() {
            return Err("CudaVmmRange::upload_at_async_raw null host pointer".to_string());
        }
        if len == 0 {
            return Ok(());
        }
        // SAFETY: Device range is bounds-checked against mapped_bytes() and caller guarantees host_ptr validity.
        let rc = unsafe {
            (self.ctx.lib.cu_memcpy_htod_async)(
                self.base + byte_offset as u64,
                host_ptr as *const c_void,
                len,
                stream.raw(),
            )
        };
        self.ctx.lib.check(rc, "cuMemcpyHtoDAsync_v2")
    }

    pub fn download_at_async<T>(
        &self,
        byte_offset: usize,
        dst: &mut [T],
        stream: &CudaStream,
    ) -> Result<(), String> {
        let nbytes = core::mem::size_of_val(dst);
        let mapped = self.mapped_bytes();
        if byte_offset.checked_add(nbytes).is_none_or(|end| end > mapped) {
            return Err(format!(
                "CudaVmmRange::download_at_async out of bounds: off={byte_offset} len={nbytes} mapped={mapped}"
            ));
        }
        if nbytes == 0 {
            return Ok(());
        }
        // SAFETY: byte_offset + nbytes <= mapped_bytes() and dst provides nbytes writable host bytes.
        let rc = unsafe {
            (self.ctx.lib.cu_memcpy_dtoh_async)(
                dst.as_mut_ptr() as *mut c_void,
                self.base + byte_offset as u64,
                nbytes,
                stream.raw(),
            )
        };
        self.ctx.lib.check(rc, "cuMemcpyDtoHAsync_v2")
    }

    pub fn memset_zero_async(
        &self,
        byte_offset: usize,
        nbytes: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let mapped = self.mapped_bytes();
        if byte_offset.checked_add(nbytes).is_none_or(|end| end > mapped) {
            return Err(format!(
                "CudaVmmRange::memset_zero_async out of bounds: off={byte_offset} len={nbytes} mapped={mapped}"
            ));
        }
        if nbytes == 0 {
            return Ok(());
        }
        // SAFETY: byte_offset + nbytes <= mapped_bytes() for self.base.
        let rc = unsafe {
            (self.ctx.lib.cu_memset_d8_async)(
                self.base + byte_offset as u64,
                0,
                nbytes,
                stream.raw(),
            )
        };
        self.ctx.lib.check(rc, "cuMemsetD8Async")
    }
}

pub struct CudaTexObject {
    ctx: Arc<CudaContextInner>,
    tex: CUtexObject,
}

// SAFETY: CudaTexObject owns a unique CUtexObject handle destroyed once on Drop.
unsafe impl Send for CudaTexObject {}
// SAFETY: Immutable texture object handles are safe to read concurrently across streams and threads.
unsafe impl Sync for CudaTexObject {}

impl CudaTexObject {
    #[inline]
    pub fn as_raw(&self) -> CUtexObject {
        self.tex
    }
}

impl Drop for CudaTexObject {
    fn drop(&mut self) {
        if self.tex != 0 {
            let tex = self.tex;
            self.ctx.with_current(|| {
                if let Some(destroy_fn) = self.ctx.lib.cu_tex_object_destroy {
                    // SAFETY: tex was created by cuTexObjectCreate on self.ctx and is destroyed once on Drop.
                    unsafe {
                        let _ = destroy_fn(tex);
                    }
                }
            });
            self.tex = 0;
        }
    }
}

impl Drop for CudaVmmRange {
    fn drop(&mut self) {
        if self.base != 0 {
            let base = self.base;
            let n = self.mapped.len();
            let gran = self.granularity;
            let total_bytes = self.total_chunks * gran;
            self.ctx.with_current(|| {
                if let Some(unmap_fn) = self.ctx.lib.cu_mem_unmap {
                    if n > 0 {
                        // SAFETY: Mapped tail spans base..base + n * granularity on self.ctx.
                        unsafe {
                            let _ = unmap_fn(base, n * gran);
                        }
                    }
                }
                self.mapped.clear();
                if let Some(free_fn) = self.ctx.lib.cu_mem_address_free {
                    // SAFETY: base..base+reserved_bytes was reserved by cuMemAddressReserve and is unmapped.
                    unsafe {
                        let _ = free_fn(base, total_bytes);
                    }
                }
            });
            self.base = 0;
        }
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        if self.dptr != 0 {
            let dptr = self.dptr;
            self.ctx.with_current(|| {
                // SAFETY: dptr is non-zero, allocated by cuMemAlloc on self.ctx, and freed once on Drop.
                unsafe {
                    (self.ctx.lib.cu_mem_free)(dptr);
                }
            });
        }
    }
}

pub struct CudaModule {
    ctx: Arc<CudaContextInner>,
    module: CUmodule,
}

impl CudaModule {
    pub fn function(&self, name: &str) -> Result<CudaFunction, String> {
        let cname = CString::new(name).map_err(|_| "NUL in kernel name".to_string())?;
        let mut func: CUfunction = core::ptr::null_mut();
        // SAFETY: self.module is live, cname is NUL-terminated, and func is writable.
        let rc =
            unsafe { (self.ctx.lib.cu_module_get_function)(&mut func, self.module, cname.as_ptr()) };
        self.ctx.lib.check(rc, "cuModuleGetFunction")?;
        Ok(CudaFunction {
            lib: Arc::clone(&self.ctx.lib),
            func,
        })
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        if !self.module.is_null() {
            let module = self.module;
            self.ctx.with_current(|| {
                // SAFETY: module is non-null, loaded on self.ctx, and unloaded once on Drop.
                unsafe {
                    (self.ctx.lib.cu_module_unload)(module);
                }
            });
        }
    }
}

#[derive(Clone)]
pub struct CudaFunction {
    lib: Arc<LibCuda>,
    func: CUfunction,
}

impl CudaFunction {
    pub fn set_max_dynamic_shared_bytes(&self, bytes: usize) -> Result<(), String> {
        let set_attr = self
            .lib
            .cu_func_set_attribute
            .ok_or_else(|| "cuFuncSetAttribute unavailable in libcuda".to_string())?;
        // SAFETY: self.func is a valid CUfunction and attribute id is CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES.
        let rc = unsafe {
            set_attr(
                self.func,
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                bytes as c_int,
            )
        };
        self.lib.check(rc, "cuFuncSetAttribute(MAX_DYNAMIC_SHARED)")
    }

    // SAFETY: Caller must ensure params match the exact CUDA kernel ABI and pointers remain valid.
    pub unsafe fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem_bytes: u32,
        stream: &CudaStream,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        assert!(grid.0 > 0 && grid.1 > 0 && grid.2 > 0);
        assert!(block.0 > 0 && block.1 > 0 && block.2 > 0);
        assert!(block.0.saturating_mul(block.1).saturating_mul(block.2) <= 1024);
        assert!(smem_bytes <= TIBERIUS_SM75.shared_mem_per_sm_bytes);
        // SAFETY: Grid/block/smem checked above and caller guarantees params match kernel ABI.
        let rc = unsafe {
            (self.lib.cu_launch_kernel)(
                self.func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                smem_bytes,
                stream.raw(),
                params.as_mut_ptr(),
                core::ptr::null_mut(),
            )
        };
        self.lib.check(rc, "cuLaunchKernel")
    }
}

pub struct CudaStream {
    ctx: Arc<CudaContextInner>,
    stream: CUstream,
}

impl CudaStream {
    #[inline]
    pub fn raw(&self) -> CUstream {
        self.stream
    }

    pub fn synchronize(&self) -> Result<(), String> {
        // SAFETY: self.stream is a live CUstream owned by self.
        let rc = unsafe { (self.ctx.lib.cu_stream_synchronize)(self.stream) };
        self.ctx.lib.check(rc, "cuStreamSynchronize")
    }

    pub fn wait_event(&self, ev: &CudaEvent) -> Result<(), String> {
        // SAFETY: self.stream and ev.ev are live CUDA handles.
        let rc = unsafe { (self.ctx.lib.cu_stream_wait_event)(self.stream, ev.ev, 0) };
        self.ctx.lib.check(rc, "cuStreamWaitEvent")
    }

    pub fn wait_value64_geq(
        &self,
        dev_ptr: CUdeviceptr,
        value: u64,
        flush: bool,
    ) -> Result<(), String> {
        if dev_ptr == 0 || (dev_ptr & 7) != 0 {
            return Err(format!(
                "wait_value64_geq requires non-null 8-byte aligned CUdeviceptr, got 0x{dev_ptr:x}"
            ));
        }
        let wait_fn = self
            .ctx
            .lib
            .cu_stream_wait_value64
            .ok_or_else(|| "cuStreamWaitValue64_v2 unavailable in libcuda".to_string())?;
        let flags = if flush
            && self.ctx.can_flush_remote_writes
            && self.ctx.can_use_stream_mem_ops_v1
        {
            CU_STREAM_WAIT_VALUE_GEQ | CU_STREAM_WAIT_VALUE_FLUSH
        } else {
            CU_STREAM_WAIT_VALUE_GEQ
        };
        // SAFETY: self.stream is live and dev_ptr is a non-null 8-byte aligned device/mapped pointer.
        let rc = unsafe { wait_fn(self.stream, dev_ptr, value, flags) };
        self.ctx.lib.check(rc, "cuStreamWaitValue64")
    }

    pub fn write_value64(&self, dev_ptr: CUdeviceptr, value: u64) -> Result<(), String> {
        if dev_ptr == 0 || (dev_ptr & 7) != 0 {
            return Err(format!(
                "write_value64 requires non-null 8-byte aligned CUdeviceptr, got 0x{dev_ptr:x}"
            ));
        }
        let write_fn = self
            .ctx
            .lib
            .cu_stream_write_value64
            .ok_or_else(|| "cuStreamWriteValue64_v2 unavailable in libcuda".to_string())?;
        // SAFETY: self.stream is live and dev_ptr is a non-null 8-byte aligned device/mapped pointer.
        let rc = unsafe { write_fn(self.stream, dev_ptr, value, CU_STREAM_WRITE_VALUE_DEFAULT) };
        self.ctx.lib.check(rc, "cuStreamWriteValue64")
    }

    pub fn probe_stream_mem_ops_graph_safe(&self, ctx: &CudaContext) -> bool {
        if !ctx.can_use_stream_mem_ops_64() {
            return false;
        }
        let Ok(buf) = ctx.alloc_mapped_pinned_bytes(64) else {
            return false;
        };
        let host_ptr = buf.as_ptr();
        let dptr0 = buf.as_device_ptr();
        if (host_ptr as usize) & 7 != 0 || (dptr0 & 7) != 0 || buf.bytes() < 16 {
            return false;
        }
        let dptr1 = dptr0 + 8;
        // SAFETY: buf owns >= 64 bytes of 8-byte aligned mapped pinned memory live through synchronize().
        let (slot0, slot1) = unsafe {
            (
                &*(host_ptr as *const AtomicU64),
                &*(host_ptr.add(8) as *const AtomicU64),
            )
        };
        slot0.store(0, Ordering::Release);
        slot1.store(0, Ordering::Release);
        if self.write_value64(dptr0, 42).is_err()
            || self.wait_value64_geq(dptr0, 42, true).is_err()
            || self.write_value64(dptr1, 99).is_err()
            || self.synchronize().is_err()
        {
            return false;
        }
        if slot0.load(Ordering::Acquire) != 42 || slot1.load(Ordering::Acquire) != 99 {
            return false;
        }

        slot0.store(0, Ordering::Release);
        slot1.store(0, Ordering::Release);
        let Ok(graph) = self.capture_graph(|s| {
            s.write_value64(dptr0, 123)?;
            s.wait_value64_geq(dptr0, 123, true)?;
            s.write_value64(dptr1, 456)
        }) else {
            return false;
        };
        if graph.launch(self).is_err() || self.synchronize().is_err() {
            return false;
        }
        if slot0.load(Ordering::Acquire) != 123 || slot1.load(Ordering::Acquire) != 456 {
            return false;
        }

        slot0.store(0, Ordering::Release);
        slot1.store(0, Ordering::Release);
        if graph.launch(self).is_err() || self.synchronize().is_err() {
            return false;
        }
        slot0.load(Ordering::Acquire) == 123 && slot1.load(Ordering::Acquire) == 456
    }

    // SAFETY: dst_dptr must reference >= len valid mapped device bytes and host_ptr >= len valid readable host bytes.
    pub unsafe fn copy_htod_raw_async(
        &self,
        dst_dptr: CUdeviceptr,
        host_ptr: *const u8,
        len: usize,
    ) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        // SAFETY: Caller guarantees dst_dptr and host_ptr are valid for len bytes on self.stream.
        let rc = unsafe {
            (self.ctx.lib.cu_memcpy_htod_async)(
                dst_dptr,
                host_ptr as *const c_void,
                len,
                self.stream,
            )
        };
        self.ctx.lib.check(rc, "cuMemcpyHtoDAsync_v2")
    }

    // SAFETY: dst_dptr and src_dptr must reference >= len valid non-overlapping mapped device bytes.
    pub unsafe fn copy_dtod_raw_async(
        &self,
        dst_dptr: CUdeviceptr,
        src_dptr: CUdeviceptr,
        len: usize,
    ) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        // SAFETY: Caller guarantees dst_dptr and src_dptr are valid non-overlapping device ranges for len bytes.
        let rc =
            unsafe { (self.ctx.lib.cu_memcpy_dtod_async)(dst_dptr, src_dptr, len, self.stream) };
        self.ctx.lib.check(rc, "cuMemcpyDtoDAsync_v2")
    }

    // SAFETY: dst_dptr must reference >= len valid mapped device bytes.
    pub unsafe fn memset_d8_raw_async(
        &self,
        dst_dptr: CUdeviceptr,
        val: u8,
        len: usize,
    ) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        // SAFETY: Caller guarantees dst_dptr is a valid device range for len bytes on self.stream.
        let rc = unsafe { (self.ctx.lib.cu_memset_d8_async)(dst_dptr, val, len, self.stream) };
        self.ctx.lib.check(rc, "cuMemsetD8Async")
    }

    pub fn begin_capture(&self) -> Result<(), String> {
        self.ctx.set_current()?;
        // SAFETY: self.stream is a live CUstream owned by self.
        let rc = unsafe {
            (self.ctx.lib.cu_stream_begin_capture)(self.stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        };
        self.ctx.lib.check(rc, "cuStreamBeginCapture_v2")
    }

    pub fn begin_capture_guard(&self) -> Result<CudaCaptureGuard<'_>, String> {
        self.begin_capture()?;
        Ok(CudaCaptureGuard {
            stream: self,
            state: CaptureStateMachine::begin(),
        })
    }

    pub fn capture_graph<F>(&self, f: F) -> Result<CudaGraphExec, String>
    where
        F: FnOnce(&CudaStream) -> Result<(), String>,
    {
        let guard = self.begin_capture_guard()?;
        f(guard.stream())?;
        guard.finish()
    }

    pub fn abort_capture(&self) -> Result<(), String> {
        self.ctx.set_current()?;
        let mut graph: CUgraph = core::ptr::null_mut();
        // SAFETY: self.stream is a live CUstream and graph is a writable out-pointer.
        let rc = unsafe { (self.ctx.lib.cu_stream_end_capture)(self.stream, &mut graph) };
        if !graph.is_null() {
            // SAFETY: graph was returned by cuStreamEndCapture and is destroyed on capture abort.
            unsafe { (self.ctx.lib.cu_graph_destroy)(graph) };
        }
        self.ctx.lib.check(rc, "cuStreamEndCapture(abort)")
    }

    pub fn end_capture_instantiate(&self) -> Result<CudaGraphExec, String> {
        self.ctx.set_current()?;
        let mut graph: CUgraph = core::ptr::null_mut();
        // SAFETY: self.stream is a live CUstream and graph is a writable out-pointer.
        let rc_end = unsafe { (self.ctx.lib.cu_stream_end_capture)(self.stream, &mut graph) };
        self.ctx.lib.check(rc_end, "cuStreamEndCapture")?;
        let mut exec: CUgraphExec = core::ptr::null_mut();
        // SAFETY: graph was returned by cuStreamEndCapture and exec is writable.
        let rc = unsafe {
            (self.ctx.lib.cu_graph_instantiate)(
                &mut exec,
                graph,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                0,
            )
        };
        if !graph.is_null() {
            // SAFETY: graph was returned by cuStreamEndCapture and is destroyed after instantiation.
            unsafe { (self.ctx.lib.cu_graph_destroy)(graph) };
        }
        self.ctx.lib.check(rc, "cuGraphInstantiate_v2")?;
        Ok(CudaGraphExec {
            ctx: Arc::clone(&self.ctx),
            exec,
        })
    }
}

pub struct CudaCaptureGuard<'a> {
    stream: &'a CudaStream,
    state: CaptureStateMachine,
}

impl<'a> CudaCaptureGuard<'a> {
    #[inline]
    pub fn stream(&self) -> &'a CudaStream {
        self.stream
    }

    #[inline]
    pub fn phase(&self) -> CapturePhase {
        self.state.phase()
    }

    pub fn finish(mut self) -> Result<CudaGraphExec, String> {
        self.state.finish()?;
        self.stream.end_capture_instantiate()
    }

    pub fn abort(mut self) -> Result<(), String> {
        if self.state.abort_on_drop() {
            self.stream.abort_capture()
        } else {
            Ok(())
        }
    }
}

impl Drop for CudaCaptureGuard<'_> {
    fn drop(&mut self) {
        if self.state.abort_on_drop() {
            let _ = self.stream.abort_capture();
        }
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.stream.is_null() {
            let stream = self.stream;
            self.ctx.with_current(|| {
                // SAFETY: stream is non-null, created on self.ctx, and destroyed once on Drop.
                unsafe {
                    (self.ctx.lib.cu_stream_destroy)(stream);
                }
            });
        }
    }
}

pub struct CudaGraphExec {
    ctx: Arc<CudaContextInner>,
    exec: CUgraphExec,
}

// SAFETY: CudaGraphExec owns a unique CUgraphExec destroyed once on Drop.
unsafe impl Send for CudaGraphExec {}

impl CudaGraphExec {
    pub fn launch(&self, stream: &CudaStream) -> Result<(), String> {
        self.ctx.set_current()?;
        // SAFETY: self.exec and stream.raw() are live CUDA handles.
        let rc = unsafe { (self.ctx.lib.cu_graph_launch)(self.exec, stream.raw()) };
        self.ctx.lib.check(rc, "cuGraphLaunch")
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            let exec = self.exec;
            self.ctx.with_current(|| {
                // SAFETY: exec is non-null, created on self.ctx, and destroyed once on Drop.
                unsafe {
                    (self.ctx.lib.cu_graph_exec_destroy)(exec);
                }
            });
        }
    }
}

pub struct CudaEvent {
    ctx: Arc<CudaContextInner>,
    ev: CUevent,
}

// SAFETY: CudaEvent owns a unique CUevent destroyed once on Drop.
unsafe impl Send for CudaEvent {}

impl CudaEvent {
    pub fn record(&self, stream: &CudaStream) -> Result<(), String> {
        // SAFETY: self.ev and stream.raw() are live CUDA handles.
        let rc = unsafe { (self.ctx.lib.cu_event_record)(self.ev, stream.raw()) };
        self.ctx.lib.check(rc, "cuEventRecord")
    }

    pub fn query(&self) -> Result<bool, String> {
        // SAFETY: self.ev is a live CUevent handle.
        let rc = unsafe { (self.ctx.lib.cu_event_query)(self.ev) };
        if rc == CUDA_SUCCESS {
            Ok(true)
        } else if rc == CUDA_ERROR_NOT_READY {
            Ok(false)
        } else {
            self.ctx.lib.check(rc, "cuEventQuery").map(|_| false)
        }
    }

    pub fn synchronize(&self) -> Result<(), String> {
        // SAFETY: self.ev is a live CUevent handle.
        let rc = unsafe { (self.ctx.lib.cu_event_synchronize)(self.ev) };
        self.ctx.lib.check(rc, "cuEventSynchronize")
    }

    pub fn elapsed_ms_since(&self, start: &CudaEvent) -> Result<f32, String> {
        let mut ms = 0.0f32;
        // SAFETY: start.ev and self.ev are live CUevent handles and ms is writable.
        let rc = unsafe { (self.ctx.lib.cu_event_elapsed_time)(&mut ms, start.ev, self.ev) };
        self.ctx.lib.check(rc, "cuEventElapsedTime")?;
        Ok(ms)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.ev.is_null() {
            let ev = self.ev;
            self.ctx.with_current(|| {
                // SAFETY: ev is non-null, created on self.ctx, and destroyed once on Drop.
                unsafe {
                    (self.ctx.lib.cu_event_destroy)(ev);
                }
            });
        }
    }
}

pub struct CudaHostRegistration {
    ctx: Arc<CudaContextInner>,
    ptr: *mut c_void,
}

// SAFETY: CudaHostRegistration owns a unique host memory registration unregistered on Drop.
unsafe impl Send for CudaHostRegistration {}
// SAFETY: CudaHostRegistration holds an immutable pointer unregistered only in Drop.
unsafe impl Sync for CudaHostRegistration {}

impl Drop for CudaHostRegistration {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            if let Some(unreg) = self.ctx.lib.cu_mem_host_unregister {
                let ptr = self.ptr;
                self.ctx.with_current(|| {
                    // SAFETY: ptr was registered by cuMemHostRegister on self.ctx and is unregistered once on Drop.
                    unsafe {
                        let _ = unreg(ptr);
                    }
                });
            }
        }
    }
}

pub struct MappedHostBuf {
    _reg: CudaHostRegistration,
    dptr: CUdeviceptr,
    bytes: usize,
}

impl MappedHostBuf {
    #[inline]
    pub fn as_device_ptr(&self) -> CUdeviceptr {
        self.dptr
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

pub struct HostMappedMmap {
    mapped: Option<MappedHostBuf>,
    ptr: *mut u8,
    aligned_len: usize,
    bytes: usize,
    dptr: CUdeviceptr,
    numa_bound: bool,
}

// SAFETY: HostMappedMmap owns an exclusive anonymous mmap and CUDA DEVICEMAP registration freed in Drop.
unsafe impl Send for HostMappedMmap {}
// SAFETY: Shared immutable access to HostMappedMmap pointers and metadata is thread-safe.
unsafe impl Sync for HostMappedMmap {}

impl HostMappedMmap {
    #[inline]
    pub fn as_device_ptr(&self) -> CUdeviceptr {
        self.dptr
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub fn numa_bound(&self) -> bool {
        self.numa_bound
    }
}

impl Drop for HostMappedMmap {
    fn drop(&mut self) {
        drop(self.mapped.take());
        if !self.ptr.is_null() && self.aligned_len > 0 {
            // SAFETY: self.mapped has been unregistered above; ptr/aligned_len were returned by os_mmap_anon_rw.
            unsafe {
                let _ = ffi::os_munmap(self.ptr, self.aligned_len);
            }
        }
    }
}

impl CudaContext {
    pub fn can_map_host_memory(&self) -> Result<bool, String> {
        let mut v: c_int = 0;
        // SAFETY: self.inner.dev is a valid CUdevice handle for this context.
        let rc = unsafe {
            (self.inner.lib.cu_device_get_attribute)(
                &mut v,
                CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY,
                self.inner.dev,
            )
        };
        self.inner.lib.check(rc, "cuDeviceGetAttribute")?;
        Ok(v != 0)
    }

    #[inline]
    pub fn can_flush_remote_writes(&self) -> bool {
        self.inner.can_flush_remote_writes
    }

    #[inline]
    pub fn can_use_stream_mem_ops_v1(&self) -> bool {
        self.inner.can_use_stream_mem_ops_v1
    }

    pub fn can_use_stream_mem_ops_64(&self) -> bool {
        if self.inner.lib.cu_stream_wait_value64.is_none()
            || self.inner.lib.cu_stream_write_value64.is_none()
        {
            return false;
        }
        let query_attr = |attr: c_int| -> bool {
            let mut v: c_int = 0;
            // SAFETY: self.inner.dev is a valid CUdevice handle and v is a writable out-pointer.
            let rc = unsafe { (self.inner.lib.cu_device_get_attribute)(&mut v, attr, self.inner.dev) };
            rc == CUDA_SUCCESS && v != 0
        };
        if query_attr(CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS) {
            return true;
        }
        query_attr(CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1)
            && query_attr(CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS_V1)
    }

    // SAFETY: Caller must guarantee ptr..ptr+bytes remains valid and unmoved until CudaHostRegistration drops.
    pub unsafe fn register_host_memory(
        &self,
        ptr: *mut u8,
        bytes: usize,
    ) -> Result<CudaHostRegistration, String> {
        if ptr.is_null() || bytes == 0 {
            return Err("cannot register null or empty host range".to_string());
        }
        self.set_current()?;
        let reg = self
            .inner
            .lib
            .cu_mem_host_register
            .ok_or_else(|| "cuMemHostRegister_v2 unavailable in libcuda".to_string())?;
        // SAFETY: Non-null range checked above and caller guarantees ptr..ptr+bytes outlives registration.
        let rc = unsafe { reg(ptr as *mut c_void, bytes, 0) };
        self.inner.lib.check(rc, "cuMemHostRegister_v2")?;
        Ok(CudaHostRegistration {
            ctx: Arc::clone(&self.inner),
            ptr: ptr as *mut c_void,
        })
    }

    // SAFETY: Caller must guarantee ptr..ptr+bytes remains valid and unmoved until CudaHostRegistration drops.
    pub unsafe fn register_host_memory_ro(
        &self,
        ptr: *mut u8,
        bytes: usize,
    ) -> Result<CudaHostRegistration, String> {
        if ptr.is_null() || bytes == 0 {
            return Err("cannot register null or empty host range".to_string());
        }
        self.set_current()?;
        let reg = self
            .inner
            .lib
            .cu_mem_host_register
            .ok_or_else(|| "cuMemHostRegister_v2 unavailable in libcuda".to_string())?;
        // SAFETY: Caller guarantees ptr..ptr+bytes remains valid until CudaHostRegistration is dropped.
        let mut rc = unsafe { reg(ptr as *mut c_void, bytes, CU_MEMHOSTREGISTER_READ_ONLY) };
        if rc != CUDA_SUCCESS {
            // SAFETY: Fallback to default flags when driver rejects READ_ONLY registration.
            rc = unsafe { reg(ptr as *mut c_void, bytes, 0) };
        }
        self.inner.lib.check(rc, "cuMemHostRegister_v2(READ_ONLY)")?;
        Ok(CudaHostRegistration {
            ctx: Arc::clone(&self.inner),
            ptr: ptr as *mut c_void,
        })
    }

    // SAFETY: Caller must guarantee ptr..ptr+bytes remains valid and unmoved until CudaHostRegistration drops.
    pub unsafe fn register_host_memory_portable(
        &self,
        ptr: *mut u8,
        bytes: usize,
        read_only: bool,
    ) -> Result<CudaHostRegistration, String> {
        if ptr.is_null() || bytes == 0 {
            return Err("cannot register null or empty host range".to_string());
        }
        self.set_current()?;
        let reg = self
            .inner
            .lib
            .cu_mem_host_register
            .ok_or_else(|| "cuMemHostRegister_v2 unavailable in libcuda".to_string())?;
        let primary = if read_only {
            CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_READ_ONLY
        } else {
            CU_MEMHOSTREGISTER_PORTABLE
        };
        // SAFETY: Caller guarantees ptr..ptr+bytes remains valid until CudaHostRegistration is dropped.
        let mut rc = unsafe { reg(ptr as *mut c_void, bytes, primary) };
        if rc != CUDA_SUCCESS && read_only {
            // SAFETY: Retry with CU_MEMHOSTREGISTER_PORTABLE when driver rejects READ_ONLY flag.
            rc = unsafe { reg(ptr as *mut c_void, bytes, CU_MEMHOSTREGISTER_PORTABLE) };
        }
        if rc != CUDA_SUCCESS {
            // SAFETY: Retry with default flags when driver rejects PORTABLE flag.
            rc = unsafe { reg(ptr as *mut c_void, bytes, 0) };
        }
        self.inner.lib.check(rc, "cuMemHostRegister_v2(PORTABLE)")?;
        Ok(CudaHostRegistration {
            ctx: Arc::clone(&self.inner),
            ptr: ptr as *mut c_void,
        })
    }

    pub fn vmm_granularity(&self) -> Result<Option<usize>, String> {
        self.set_current()?;
        let (Some(gran_fn), Some(_), Some(_), Some(_), Some(_), Some(_), Some(_), Some(_)) = (
            self.inner.lib.cu_mem_get_allocation_granularity,
            self.inner.lib.cu_mem_address_reserve,
            self.inner.lib.cu_mem_address_free,
            self.inner.lib.cu_mem_create,
            self.inner.lib.cu_mem_release,
            self.inner.lib.cu_mem_map,
            self.inner.lib.cu_mem_unmap,
            self.inner.lib.cu_mem_set_access,
        ) else {
            return Ok(None);
        };
        let mut supported: c_int = 0;
        // SAFETY: self.inner.dev is a valid CUdevice for this context.
        let rc = unsafe {
            (self.inner.lib.cu_device_get_attribute)(
                &mut supported,
                CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                self.inner.dev,
            )
        };
        if rc != CUDA_SUCCESS || supported == 0 {
            return Ok(None);
        }
        let prop = CUmemAllocationProp::device_pinned(self.inner.dev);
        let mut gran: usize = 0;
        // SAFETY: prop is initialized for device pinned memory and gran is writable.
        let rc_g = unsafe { gran_fn(&mut gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) };
        if rc_g != CUDA_SUCCESS || gran == 0 {
            return Ok(None);
        }
        Ok(Some(gran))
    }

    pub fn create_vmm_chunk(&self, granularity: usize) -> Result<CudaVmmChunk, String> {
        self.set_current()?;
        let create_fn = self
            .inner
            .lib
            .cu_mem_create
            .ok_or_else(|| "cuMemCreate unavailable in libcuda".to_string())?;
        let prop = CUmemAllocationProp::device_pinned(self.inner.dev);
        let mut handle: CUmemGenericAllocationHandle = 0;
        // SAFETY: prop describes device pinned allocation of granularity bytes.
        let rc = unsafe { create_fn(&mut handle, granularity, &prop, 0) };
        self.inner.lib.check(rc, "cuMemCreate")?;
        Ok(CudaVmmChunk {
            ctx: Arc::clone(&self.inner),
            handle,
            bytes: granularity,
        })
    }

    pub fn reserve_vmm_range(&self, reserve_bytes: usize) -> Result<CudaVmmRange, String> {
        self.set_current()?;
        let gran = self
            .vmm_granularity()?
            .ok_or_else(|| "CUDA VMM not supported on this device/driver".to_string())?;
        let reserve_fn = self
            .inner
            .lib
            .cu_mem_address_reserve
            .ok_or_else(|| "cuMemAddressReserve unavailable in libcuda".to_string())?;
        let total_chunks = reserve_bytes.max(gran).div_ceil(gran);
        let aligned = total_chunks
            .checked_mul(gran)
            .ok_or_else(|| "CudaVmmRange reserve overflow".to_string())?;
        let mut base: CUdeviceptr = 0;
        // SAFETY: aligned is a multiple of gran and base is writable.
        let rc = unsafe { reserve_fn(&mut base, aligned, 0, 0, 0) };
        self.inner.lib.check(rc, "cuMemAddressReserve")?;
        Ok(CudaVmmRange {
            ctx: Arc::clone(&self.inner),
            dev: self.inner.dev,
            base,
            granularity: gran,
            total_chunks,
            mapped: Vec::with_capacity(total_chunks),
        })
    }

    pub fn create_tex1d_u32x2(
        &self,
        buf: &CudaBuffer,
        count: usize,
    ) -> Result<CudaTexObject, String> {
        self.set_current()?;
        let create_fn = self
            .inner
            .lib
            .cu_tex_object_create
            .ok_or_else(|| "cuTexObjectCreate unavailable in libcuda".to_string())?;
        let nbytes = count
            .checked_mul(8)
            .ok_or_else(|| "create_tex1d_u32x2 size overflow".to_string())?;
        if nbytes == 0 || nbytes > buf.bytes() {
            return Err(format!(
                "create_tex1d_u32x2 out of bounds: count={count} ({nbytes} B) > buf={} B",
                buf.bytes()
            ));
        }
        let res = ffi::CudaResourceDescLinear::linear_u32(buf.as_device_ptr(), 2, nbytes as u64);
        let td = ffi::CudaTextureDesc::point_read_as_integer();
        let mut tex: CUtexObject = 0;
        // SAFETY: buf.as_device_ptr()..+nbytes is valid device memory and res/td match CUDA Driver ABI.
        let rc = unsafe { create_fn(&mut tex, &res, &td, core::ptr::null()) };
        self.inner.lib.check(rc, "cuTexObjectCreate")?;
        Ok(CudaTexObject {
            ctx: Arc::clone(&self.inner),
            tex,
        })
    }

    // SAFETY: Caller must guarantee ptr..ptr+bytes remains valid and unmoved until MappedHostBuf drops.
    pub unsafe fn register_host_memory_devicemap(
        &self,
        ptr: *mut u8,
        bytes: usize,
        read_only: bool,
    ) -> Result<MappedHostBuf, String> {
        if ptr.is_null() || bytes == 0 {
            return Err("cannot map null or empty host range".to_string());
        }
        self.set_current()?;
        if !self.can_map_host_memory()? {
            return Err("CUDA device does not support mapped host memory".to_string());
        }
        let reg_fn = self
            .inner
            .lib
            .cu_mem_host_register
            .ok_or_else(|| "cuMemHostRegister_v2 unavailable in libcuda".to_string())?;
        let dptr_fn = self
            .inner
            .lib
            .cu_mem_host_get_device_pointer
            .ok_or_else(|| "cuMemHostGetDevicePointer_v2 unavailable in libcuda".to_string())?;
        let flags = if read_only {
            CU_MEMHOSTREGISTER_DEVICEMAP | CU_MEMHOSTREGISTER_READ_ONLY
        } else {
            CU_MEMHOSTREGISTER_DEVICEMAP
        };
        // SAFETY: Caller guarantees ptr..ptr+bytes remains alive until MappedHostBuf is dropped.
        let mut rc = unsafe { reg_fn(ptr as *mut c_void, bytes, flags) };
        if rc != CUDA_SUCCESS && read_only {
            // SAFETY: Retry without CU_MEMHOSTREGISTER_READ_ONLY if driver/kernel rejects read-only mapping.
            rc = unsafe { reg_fn(ptr as *mut c_void, bytes, CU_MEMHOSTREGISTER_DEVICEMAP) };
        }
        self.inner.lib.check(rc, "cuMemHostRegister_v2(DEVICEMAP)")?;
        let reg = CudaHostRegistration {
            ctx: Arc::clone(&self.inner),
            ptr: ptr as *mut c_void,
        };
        let mut dptr: CUdeviceptr = 0;
        // SAFETY: reg successfully registered ptr with CU_MEMHOSTREGISTER_DEVICEMAP.
        let rc_ptr = unsafe { dptr_fn(&mut dptr, ptr as *mut c_void, 0) };
        self.inner.lib.check(rc_ptr, "cuMemHostGetDevicePointer_v2")?;
        if dptr == 0 {
            return Err("cuMemHostGetDevicePointer_v2 returned null device pointer".to_string());
        }
        Ok(MappedHostBuf {
            _reg: reg,
            dptr,
            bytes,
        })
    }

    pub fn alloc_host_mapped_numa_preferred(
        &self,
        bytes: usize,
        prefer_node: Option<u32>,
    ) -> Result<HostMappedMmap, String> {
        let req = bytes.max(ffi::OS_PAGE_SIZE);
        let mask = ffi::OS_PAGE_SIZE - 1;
        let aligned_len = req
            .checked_add(mask)
            .map(|v| v & !mask)
            .ok_or_else(|| format!("host mapped allocation size overflow: {bytes}"))?;
        let ptr = ffi::os_mmap_anon_rw(aligned_len)?;
        let numa_bound = match prefer_node {
            Some(node) => ffi::os_mbind_preferred(ptr, aligned_len, node),
            None => false,
        };
        // SAFETY: ptr..ptr+aligned_len is owned by HostMappedMmap and unmapped only after mapped drops.
        match unsafe { self.register_host_memory_devicemap(ptr, aligned_len, false) } {
            Ok(mapped) => {
                let dptr = mapped.as_device_ptr();
                Ok(HostMappedMmap {
                    mapped: Some(mapped),
                    ptr,
                    aligned_len,
                    bytes,
                    dptr,
                    numa_bound,
                })
            }
            Err(e) => {
                // SAFETY: registration failed so ptr..ptr+aligned_len is unpinned and owned exclusively here.
                unsafe {
                    let _ = ffi::os_munmap(ptr, aligned_len);
                }
                Err(e)
            }
        }
    }
}
