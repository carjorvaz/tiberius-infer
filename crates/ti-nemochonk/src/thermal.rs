use std::ffi::OsString;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use ti_format::json::{parse_json, JVal};

pub const DEFAULT_THERMAL_POLL_INTERVAL_MS: u64 = 2_000;
pub const MIN_THERMAL_POLL_INTERVAL_MS: u64 = 250;
pub const MAX_THERMAL_POLL_INTERVAL_MS: u64 = 30_000;
const POLLER_SLEEP_SLICE_MS: u64 = 50;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptaneThermalSample {
    pub max_temp_c: i32,
    pub dimm_count: usize,
    pub media_all_ok: bool,
    pub live_sensor: bool,
}

impl Default for OptaneThermalSample {
    fn default() -> Self {
        Self {
            max_temp_c: 0,
            dimm_count: 0,
            media_all_ok: true,
            live_sensor: false,
        }
    }
}

pub fn parse_thermal_poll_interval_ms(raw: Option<&str>) -> Result<u64, String> {
    let Some(s) = raw else {
        return Ok(DEFAULT_THERMAL_POLL_INTERVAL_MS);
    };
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Ok(DEFAULT_THERMAL_POLL_INTERVAL_MS);
    }
    let parsed = trimmed
        .parse::<u64>()
        .map_err(|_| format!("invalid TI_NEMOCHONK_THERMAL_POLL_MS={trimmed:?}"))?;
    if !(MIN_THERMAL_POLL_INTERVAL_MS..=MAX_THERMAL_POLL_INTERVAL_MS).contains(&parsed) {
        return Err(format!(
            "TI_NEMOCHONK_THERMAL_POLL_MS={parsed} out of range {MIN_THERMAL_POLL_INTERVAL_MS}..={MAX_THERMAL_POLL_INTERVAL_MS}"
        ));
    }
    Ok(parsed)
}

pub fn parse_optane_temp_millic(raw: &str) -> Option<i32> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let v = trimmed.parse::<i64>().ok()?;
    let c = if v.abs() > 200 { v / 1000 } else { v };
    if (-40..=150).contains(&c) {
        Some(c as i32)
    } else {
        None
    }
}

pub fn parse_ndctl_list_dh_json(bytes: &[u8]) -> Option<OptaneThermalSample> {
    let root = parse_json(bytes, true).ok()?;
    let mut max_temp: Option<i32> = None;
    let mut dimms = 0usize;
    let mut all_ok = true;

    let mut inspect_dimm = |obj: &JVal| {
        if let Some(st) = obj.get("state").and_then(|v| v.as_str().ok()) {
            if st.eq_ignore_ascii_case("disabled") {
                return;
            }
        }
        let Some(health) = obj.get("health") else {
            return;
        };
        if !matches!(health, JVal::Obj(_)) {
            return;
        }
        dimms = dimms.saturating_add(1);
        if let Some(hs) = health.get("health_state").and_then(|v| v.as_str().ok()) {
            if !hs.eq_ignore_ascii_case("ok") {
                all_ok = false;
            }
        }
        if let Some(tf) = health
            .get("temperature_celsius")
            .and_then(|v| v.as_f64().ok())
        {
            if tf.is_finite() && (-40.0..=150.0).contains(&tf) {
                let tc = tf.round() as i32;
                max_temp = Some(max_temp.map_or(tc, |prev| prev.max(tc)));
            }
        }
    };

    match &root {
        JVal::Arr(arr) => {
            for item in arr {
                inspect_dimm(item);
            }
        }
        JVal::Obj(_) => inspect_dimm(&root),
        _ => return None,
    }

    let tc = max_temp?;
    Some(OptaneThermalSample {
        max_temp_c: tc,
        dimm_count: dimms.max(1),
        media_all_ok: all_ok,
        live_sensor: true,
    })
}

pub fn parse_sysfs_optane_entries(
    entries: &[(&str, Option<&str>, Option<&str>, Option<&str>)],
) -> Option<OptaneThermalSample> {
    let mut max_temp: Option<i32> = None;
    let mut dimms = 0usize;
    let mut all_ok = true;

    for &(dev_name, state_opt, flags_opt, temp_raw_opt) in entries {
        if !dev_name.starts_with("nmem") {
            continue;
        }
        if let Some(st) = state_opt {
            if st.trim().eq_ignore_ascii_case("disabled") {
                continue;
            }
        }
        if let Some(flags) = flags_opt {
            let lower = flags.to_ascii_lowercase();
            if lower.contains("map_fail") {
                continue;
            }
            if lower.contains("not_armed")
                || lower.contains("smart_event")
                || lower.contains("flush_fail")
            {
                all_ok = false;
            }
        }
        dimms = dimms.saturating_add(1);
        if let Some(raw) = temp_raw_opt {
            if let Some(tc) = parse_optane_temp_millic(raw) {
                max_temp = Some(max_temp.map_or(tc, |prev| prev.max(tc)));
            }
        }
    }

    let tc = max_temp?;
    Some(OptaneThermalSample {
        max_temp_c: tc,
        dimm_count: dimms.max(1),
        media_all_ok: all_ok,
        live_sensor: true,
    })
}

pub fn resolve_ndctl_program() -> OsString {
    if let Some(val) = std::env::var_os("TI_NDCTL_BIN") {
        if !val.is_empty() {
            return val;
        }
    }
    OsString::from("ndctl")
}

#[cfg(all(target_os = "linux", not(miri)))]
fn read_sysfs_optane_sample() -> Option<OptaneThermalSample> {
    let mut max_temp: Option<i32> = None;
    let mut dimms = 0usize;
    let mut all_ok = true;
    let entries = std::fs::read_dir("/sys/bus/nd/devices").ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_s = name.to_string_lossy();
        if !name_s.starts_with("nmem") {
            continue;
        }
        let base = entry.path();
        if let Ok(st) = std::fs::read_to_string(base.join("state")) {
            if st.trim().eq_ignore_ascii_case("disabled") {
                continue;
            }
        }
        if let Ok(flags) = std::fs::read_to_string(base.join("nfit/flags")) {
            let lower = flags.to_ascii_lowercase();
            if lower.contains("map_fail") {
                continue;
            }
            if lower.contains("not_armed")
                || lower.contains("smart_event")
                || lower.contains("flush_fail")
            {
                all_ok = false;
            }
        }
        dimms = dimms.saturating_add(1);
        if let Ok(hwmon_dir) = std::fs::read_dir(base.join("hwmon")) {
            for h in hwmon_dir.flatten() {
                if let Ok(raw) = std::fs::read_to_string(h.path().join("temp1_input")) {
                    if let Some(tc) = parse_optane_temp_millic(&raw) {
                        max_temp = Some(max_temp.map_or(tc, |prev| prev.max(tc)));
                    }
                }
            }
        }
    }
    let tc = max_temp?;
    Some(OptaneThermalSample {
        max_temp_c: tc,
        dimm_count: dimms.max(1),
        media_all_ok: all_ok,
        live_sensor: true,
    })
}

pub fn read_optane_thermal_sample_once() -> Option<OptaneThermalSample> {
    #[cfg(all(target_os = "linux", not(miri)))]
    {
        if let Some(sys_snap) = read_sysfs_optane_sample() {
            return Some(sys_snap);
        }
        let prog = resolve_ndctl_program();
        let out = std::process::Command::new(prog)
            .args(["list", "-DH"])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        return parse_ndctl_list_dh_json(&out.stdout);
    }
    #[cfg(not(all(target_os = "linux", not(miri))))]
    {
        None
    }
}

pub struct OptaneThermalPoller {
    max_temp_c: Arc<AtomicI32>,
    dimm_count: Arc<AtomicUsize>,
    media_all_ok: Arc<AtomicBool>,
    live_sensor: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    poll_interval_ms: u64,
}

impl OptaneThermalPoller {
    pub fn spawn(poll_interval_ms: u64) -> Result<Self, String> {
        let interval_ms = poll_interval_ms
            .clamp(MIN_THERMAL_POLL_INTERVAL_MS, MAX_THERMAL_POLL_INTERVAL_MS);
        let initial = read_optane_thermal_sample_once().unwrap_or_default();
        let max_temp_c = Arc::new(AtomicI32::new(initial.max_temp_c));
        let dimm_count = Arc::new(AtomicUsize::new(initial.dimm_count));
        let media_all_ok = Arc::new(AtomicBool::new(initial.media_all_ok));
        let live_sensor = Arc::new(AtomicBool::new(initial.live_sensor));
        let stop = Arc::new(AtomicBool::new(false));

        let t_temp = Arc::clone(&max_temp_c);
        let t_dimms = Arc::clone(&dimm_count);
        let t_ok = Arc::clone(&media_all_ok);
        let t_live = Arc::clone(&live_sensor);
        let t_stop = Arc::clone(&stop);

        let handle = thread::Builder::new()
            .name("ti-nc-optane-therm".to_string())
            .spawn(move || {
                let slice_ms = POLLER_SLEEP_SLICE_MS;
                let slices = interval_ms.div_ceil(slice_ms).max(1);
                while !t_stop.load(Ordering::Acquire) {
                    for _ in 0..slices {
                        if t_stop.load(Ordering::Acquire) {
                            return;
                        }
                        thread::sleep(Duration::from_millis(slice_ms));
                    }
                    if t_stop.load(Ordering::Acquire) {
                        return;
                    }
                    if let Some(sample) = read_optane_thermal_sample_once() {
                        t_temp.store(sample.max_temp_c, Ordering::Release);
                        t_dimms.store(sample.dimm_count, Ordering::Release);
                        t_ok.store(sample.media_all_ok, Ordering::Release);
                        t_live.store(sample.live_sensor, Ordering::Release);
                    }
                }
            })
            .map_err(|e| format!("spawn OptaneThermalPoller thread failed: {e}"))?;

        Ok(Self {
            max_temp_c,
            dimm_count,
            media_all_ok,
            live_sensor,
            stop,
            handle: Some(handle),
            poll_interval_ms: interval_ms,
        })
    }

    #[inline]
    pub fn poll_interval_ms(&self) -> u64 {
        self.poll_interval_ms
    }

    #[inline]
    pub fn snapshot(&self) -> OptaneThermalSample {
        let live = self.live_sensor.load(Ordering::Acquire);
        OptaneThermalSample {
            max_temp_c: self.max_temp_c.load(Ordering::Acquire),
            dimm_count: self.dimm_count.load(Ordering::Acquire),
            media_all_ok: self.media_all_ok.load(Ordering::Acquire),
            live_sensor: live,
        }
    }
}

impl Drop for OptaneThermalPoller {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
