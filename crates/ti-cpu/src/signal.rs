use std::sync::atomic::{AtomicBool, Ordering};

static SHUTDOWN_SIGNAL: AtomicBool = AtomicBool::new(false);

#[cfg(all(unix, not(miri)))]
extern "C" fn handle_shutdown_signal(_sig: i32) {
    SHUTDOWN_SIGNAL.store(true, Ordering::SeqCst);
}

#[cfg(all(unix, not(miri)))]
pub fn install_shutdown_handler() -> &'static AtomicBool {
    extern "C" {
        fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    }
    const SIGINT: i32 = 2;
    const SIGTERM: i32 = 15;
    // SAFETY: handle_shutdown_signal is async-signal-safe and only writes static AtomicBool.
    unsafe {
        let _ = signal(SIGINT, handle_shutdown_signal);
        let _ = signal(SIGTERM, handle_shutdown_signal);
    }
    &SHUTDOWN_SIGNAL
}

#[cfg(not(all(unix, not(miri))))]
pub fn install_shutdown_handler() -> &'static AtomicBool {
    &SHUTDOWN_SIGNAL
}

pub fn shutdown_requested() -> bool {
    SHUTDOWN_SIGNAL.load(Ordering::Acquire)
}
