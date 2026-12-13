use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;

use crate::{
    validate_buffer_range, CudaBuffer, CudaContext, CudaContextInner, CudaEvent,
    CudaMappedPinnedBuffer, CudaPinnedBuffer, CudaStream,
};

pub const DEFER_DROP_QUEUE_CAP: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopySlotPhase {
    Idle,
    InFlight,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopySlotState {
    phase: CopySlotPhase,
    uploads: u64,
    waits: u64,
    fallback_syncs: u64,
}

impl Default for CopySlotState {
    fn default() -> Self {
        Self::new()
    }
}

impl CopySlotState {
    #[inline]
    pub const fn new() -> Self {
        Self {
            phase: CopySlotPhase::Idle,
            uploads: 0,
            waits: 0,
            fallback_syncs: 0,
        }
    }

    #[inline]
    pub const fn phase(self) -> CopySlotPhase {
        self.phase
    }

    #[inline]
    pub const fn is_in_flight(self) -> bool {
        matches!(self.phase, CopySlotPhase::InFlight)
    }

    #[inline]
    pub const fn uploads(self) -> u64 {
        self.uploads
    }

    #[inline]
    pub const fn waits(self) -> u64 {
        self.waits
    }

    #[inline]
    pub const fn fallback_syncs(self) -> u64 {
        self.fallback_syncs
    }

    #[inline]
    pub fn mark_submitted(&mut self) -> Result<(), String> {
        if self.is_in_flight() {
            return Err(
                "CopyEventSlot already has an in-flight copy; wait_copy_done before reuse"
                    .to_string(),
            );
        }
        self.phase = CopySlotPhase::InFlight;
        self.uploads = self.uploads.saturating_add(1);
        Ok(())
    }

    #[inline]
    pub fn mark_completed(&mut self) -> bool {
        if self.is_in_flight() {
            self.phase = CopySlotPhase::Idle;
            self.waits = self.waits.saturating_add(1);
            true
        } else {
            false
        }
    }

    pub fn submit_with_copy_and_record<FCopy, FRecord, FSync>(
        &mut self,
        enqueue_copy: FCopy,
        record_event: FRecord,
        fallback_sync: FSync,
    ) -> Result<(), String>
    where
        FCopy: FnOnce() -> Result<(), String>,
        FRecord: FnOnce() -> Result<(), String>,
        FSync: FnOnce() -> Result<(), String>,
    {
        if self.is_in_flight() {
            return Err(
                "CopyEventSlot already has an in-flight copy; wait_copy_done before upload"
                    .to_string(),
            );
        }
        enqueue_copy()?;
        match record_event() {
            Ok(()) => {
                self.phase = CopySlotPhase::InFlight;
                self.uploads = self.uploads.saturating_add(1);
                Ok(())
            }
            Err(rec_err) => {
                let _ = fallback_sync();
                self.fallback_syncs = self.fallback_syncs.saturating_add(1);
                self.phase = CopySlotPhase::Idle;
                Err(rec_err)
            }
        }
    }
}

pub struct CopyEventSlot<B = CudaPinnedBuffer> {
    buf: B,
    ev_copy_done: CudaEvent,
    state: CopySlotState,
}

impl<B> CopyEventSlot<B> {
    pub fn new(buf: B, ctx: &CudaContext) -> Result<Self, String> {
        let ev_copy_done = ctx.new_event()?;
        Ok(Self::from_parts(buf, ev_copy_done))
    }

    pub fn from_parts(buf: B, ev_copy_done: CudaEvent) -> Self {
        Self {
            buf,
            ev_copy_done,
            state: CopySlotState::new(),
        }
    }

    #[inline]
    pub fn buffer(&self) -> &B {
        &self.buf
    }

    #[inline]
    pub fn event(&self) -> &CudaEvent {
        &self.ev_copy_done
    }

    #[inline]
    pub fn state(&self) -> CopySlotState {
        self.state
    }

    #[inline]
    pub fn is_in_flight(&self) -> bool {
        self.state.is_in_flight()
    }

    pub fn mark_copy_done(&mut self, stream: &CudaStream) -> Result<(), String> {
        self.state.submit_with_copy_and_record(
            || Ok(()),
            || self.ev_copy_done.record(stream),
            || stream.synchronize(),
        )
    }

    pub fn wait_copy_done(&mut self) -> Result<(), String> {
        if self.state.is_in_flight() {
            self.ev_copy_done.synchronize()?;
            self.state.mark_completed();
        }
        Ok(())
    }

    pub fn poll_copy_done(&mut self) -> Result<bool, String> {
        if !self.state.is_in_flight() {
            return Ok(true);
        }
        let ready = self.ev_copy_done.query()?;
        if ready {
            self.state.mark_completed();
        }
        Ok(ready)
    }

    pub fn wait_and_buffer_mut(&mut self) -> Result<&mut B, String> {
        self.wait_copy_done()?;
        Ok(&mut self.buf)
    }
}

impl CopyEventSlot<CudaPinnedBuffer> {
    pub fn new_pinned(ctx: &CudaContext, bytes: usize) -> Result<Self, String> {
        let buf = ctx.alloc_pinned_bytes(bytes)?;
        Self::new(buf, ctx)
    }

    pub fn upload_to_buffer_async(
        &mut self,
        dst: &CudaBuffer,
        dst_byte_offset: usize,
        len: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if self.state.is_in_flight() {
            return Err(
                "CopyEventSlot already has an in-flight copy; wait_copy_done before upload"
                    .to_string(),
            );
        }
        if len > self.buf.bytes() {
            return Err(format!(
                "CopyEventSlot upload len {len} exceeds staging capacity {}",
                self.buf.bytes()
            ));
        }
        validate_buffer_range(dst_byte_offset, len, dst.bytes())?;
        if len == 0 {
            return Ok(());
        }
        let slice = &self.buf.as_slice()[..len];
        let ev = &self.ev_copy_done;
        self.state.submit_with_copy_and_record(
            || dst.upload_at_async(dst_byte_offset, slice, stream),
            || ev.record(stream),
            || stream.synchronize(),
        )
    }

    pub fn stage_and_upload_async(
        &mut self,
        src: &[u8],
        dst: &CudaBuffer,
        dst_byte_offset: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.wait_copy_done()?;
        if src.len() > self.buf.bytes() {
            return Err(format!(
                "CopyEventSlot stage len {} exceeds staging capacity {}",
                src.len(),
                self.buf.bytes()
            ));
        }
        validate_buffer_range(dst_byte_offset, src.len(), dst.bytes())?;
        if src.is_empty() {
            return Ok(());
        }
        self.buf.as_mut_slice()[..src.len()].copy_from_slice(src);
        let slice = &self.buf.as_slice()[..src.len()];
        let ev = &self.ev_copy_done;
        self.state.submit_with_copy_and_record(
            || dst.upload_at_async(dst_byte_offset, slice, stream),
            || ev.record(stream),
            || stream.synchronize(),
        )
    }
}

impl CopyEventSlot<CudaMappedPinnedBuffer> {
    pub fn new_mapped_pinned(ctx: &CudaContext, bytes: usize) -> Result<Self, String> {
        let buf = ctx.alloc_mapped_pinned_bytes(bytes)?;
        Self::new(buf, ctx)
    }

    pub fn upload_to_buffer_async(
        &mut self,
        dst: &CudaBuffer,
        dst_byte_offset: usize,
        len: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if self.state.is_in_flight() {
            return Err(
                "CopyEventSlot already has an in-flight copy; wait_copy_done before upload"
                    .to_string(),
            );
        }
        if len > self.buf.bytes() {
            return Err(format!(
                "CopyEventSlot upload len {len} exceeds staging capacity {}",
                self.buf.bytes()
            ));
        }
        validate_buffer_range(dst_byte_offset, len, dst.bytes())?;
        if len == 0 {
            return Ok(());
        }
        let slice = &self.buf.as_slice()[..len];
        let ev = &self.ev_copy_done;
        self.state.submit_with_copy_and_record(
            || dst.upload_at_async(dst_byte_offset, slice, stream),
            || ev.record(stream),
            || stream.synchronize(),
        )
    }

    pub fn stage_and_upload_async(
        &mut self,
        src: &[u8],
        dst: &CudaBuffer,
        dst_byte_offset: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.wait_copy_done()?;
        if src.len() > self.buf.bytes() {
            return Err(format!(
                "CopyEventSlot stage len {} exceeds staging capacity {}",
                src.len(),
                self.buf.bytes()
            ));
        }
        validate_buffer_range(dst_byte_offset, src.len(), dst.bytes())?;
        if src.is_empty() {
            return Ok(());
        }
        self.buf.as_mut_slice()[..src.len()].copy_from_slice(src);
        let slice = &self.buf.as_slice()[..src.len()];
        let ev = &self.ev_copy_done;
        self.state.submit_with_copy_and_record(
            || dst.upload_at_async(dst_byte_offset, slice, stream),
            || ev.record(stream),
            || stream.synchronize(),
        )
    }
}

impl<B> Drop for CopyEventSlot<B> {
    fn drop(&mut self) {
        if self.state.is_in_flight() {
            let _ = self.ev_copy_done.synchronize();
            self.state.mark_completed();
        }
    }
}

type DropJob = Box<dyn FnOnce() + Send + 'static>;

struct DropRxState {
    rx: Receiver<DropJob>,
    worker_running: bool,
    worker_handle: Option<JoinHandle<()>>,
}

struct BgDropShared {
    capacity: usize,
    tx: SyncSender<DropJob>,
    rx_state: Mutex<DropRxState>,
    dropped_bg: AtomicU64,
    dropped_inline: AtomicU64,
}

impl BgDropShared {
    fn new(capacity: usize) -> Arc<Self> {
        let (tx, rx) = mpsc::sync_channel(capacity.max(1));
        Arc::new(Self {
            capacity,
            tx,
            rx_state: Mutex::new(DropRxState {
                rx,
                worker_running: false,
                worker_handle: None,
            }),
            dropped_bg: AtomicU64::new(0),
            dropped_inline: AtomicU64::new(0),
        })
    }

    fn drain_inline(self: &Arc<Self>) {
        loop {
            let next_job = {
                let st = self.rx_state.lock().unwrap_or_else(|e| e.into_inner());
                st.rx.try_recv().ok()
            };
            match next_job {
                Some(job) => {
                    job();
                    self.dropped_inline.fetch_add(1, Ordering::Relaxed);
                }
                None => break,
            }
        }
    }

    fn try_defer_job(self: &Arc<Self>, job: DropJob) -> bool {
        if self.capacity == 0 {
            job();
            self.dropped_inline.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        match self.tx.try_send(job) {
            Ok(()) => {}
            Err(TrySendError::Full(job)) | Err(TrySendError::Disconnected(job)) => {
                job();
                self.dropped_inline.fetch_add(1, Ordering::Relaxed);
                return false;
            }
        }

        let prev_handle = {
            let mut st = self.rx_state.lock().unwrap_or_else(|e| e.into_inner());
            if st.worker_running {
                return true;
            }
            st.worker_handle.take()
        };
        if let Some(h) = prev_handle {
            let _ = h.join();
        }

        let mut st = self.rx_state.lock().unwrap_or_else(|e| e.into_inner());
        if st.worker_running {
            return true;
        }

        let shared = Arc::clone(self);
        let spawned = std::thread::Builder::new()
            .name("ti-bg-drop".to_string())
            .spawn(move || loop {
                let next_job = {
                    let mut st = shared.rx_state.lock().unwrap_or_else(|e| e.into_inner());
                    match st.rx.try_recv() {
                        Ok(job) => Some(job),
                        Err(_) => {
                            st.worker_running = false;
                            None
                        }
                    }
                };
                match next_job {
                    Some(job) => {
                        job();
                        shared.dropped_bg.fetch_add(1, Ordering::Relaxed);
                    }
                    None => break,
                }
            });

        match spawned {
            Ok(handle) => {
                st.worker_running = true;
                st.worker_handle = Some(handle);
                true
            }
            Err(_) => {
                drop(st);
                self.drain_inline();
                false
            }
        }
    }

    fn flush(self: &Arc<Self>) {
        loop {
            let handle = {
                let mut st = self.rx_state.lock().unwrap_or_else(|e| e.into_inner());
                st.worker_handle.take()
            };
            match handle {
                Some(h) => {
                    let _ = h.join();
                }
                None => break,
            }
        }
    }
}

pub struct BgDropQueue {
    shared: Arc<BgDropShared>,
}

impl Default for BgDropQueue {
    fn default() -> Self {
        Self::new(DEFER_DROP_QUEUE_CAP)
    }
}

impl BgDropQueue {
    pub fn new(capacity: usize) -> Self {
        Self {
            shared: BgDropShared::new(capacity),
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.shared.capacity
    }

    #[inline]
    pub fn dropped_bg(&self) -> u64 {
        self.shared.dropped_bg.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn dropped_inline(&self) -> u64 {
        self.shared.dropped_inline.load(Ordering::Relaxed)
    }

    pub fn try_defer<T: Send + 'static>(&self, val: T) -> bool {
        self.shared.try_defer_job(Box::new(move || drop(val)))
    }

    pub fn try_defer_with_ctx<T: Send + 'static>(&self, ctx: &CudaContext, val: T) -> bool {
        let ctx_inner: Arc<CudaContextInner> = ctx.inner_arc();
        self.shared.try_defer_job(Box::new(move || {
            ctx_inner.with_current(|| drop(val));
        }))
    }

    pub fn flush(&self) {
        self.shared.flush();
    }
}

impl Drop for BgDropQueue {
    fn drop(&mut self) {
        self.shared.flush();
    }
}

fn global_drop_queue() -> &'static BgDropQueue {
    static GLOBAL: OnceLock<BgDropQueue> = OnceLock::new();
    GLOBAL.get_or_init(|| BgDropQueue::new(DEFER_DROP_QUEUE_CAP))
}

pub fn defer_drop_bg<T: Send + 'static>(val: T) {
    let _ = global_drop_queue().try_defer(val);
}

pub fn defer_drop_bg_with_ctx<T: Send + 'static>(ctx: &CudaContext, val: T) {
    let _ = global_drop_queue().try_defer_with_ctx(ctx, val);
}
