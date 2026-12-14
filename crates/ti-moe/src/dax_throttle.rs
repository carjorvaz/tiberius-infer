pub const DEFAULT_DAX_MAX_READ_MB_PER_S: u32 = 12_000;
pub const DEFAULT_DAX_THROTTLE_TEMP_C: i32 = 72;
pub const DEFAULT_DAX_RESUME_TEMP_C: i32 = 68;
pub const DEFAULT_DAX_CRITICAL_TEMP_C: i32 = 77;
pub const OPTANE_HARD_TEMP_CAP_C: i32 = 78;
pub const MAX_WINDOW_EPOCHS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DaxThrottleMode {
    Nominal,
    BandwidthPaced,
    ThermalThrottled,
    ThermalHalt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DaxThrottleConfig {
    pub max_read_mb_per_s: u32,
    pub throttle_temp_c: i32,
    pub resume_temp_c: i32,
    pub critical_temp_c: i32,
    pub window_epochs: u32,
    pub epoch_ms: u32,
    pub max_cold_experts_nominal: u16,
    pub max_cold_experts_paced: u16,
    pub max_cold_experts_thermal: u16,
}

impl Default for DaxThrottleConfig {
    fn default() -> Self {
        Self {
            max_read_mb_per_s: DEFAULT_DAX_MAX_READ_MB_PER_S,
            throttle_temp_c: DEFAULT_DAX_THROTTLE_TEMP_C,
            resume_temp_c: DEFAULT_DAX_RESUME_TEMP_C,
            critical_temp_c: DEFAULT_DAX_CRITICAL_TEMP_C,
            window_epochs: 4,
            epoch_ms: 25,
            max_cold_experts_nominal: 10,
            max_cold_experts_paced: 4,
            max_cold_experts_thermal: 2,
        }
    }
}

impl DaxThrottleConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_read_mb_per_s == 0 {
            return Err("max_read_mb_per_s must be > 0".to_string());
        }
        if self.window_epochs == 0 || (self.window_epochs as usize) > MAX_WINDOW_EPOCHS {
            return Err(format!(
                "window_epochs {} must be in 1..={MAX_WINDOW_EPOCHS}",
                self.window_epochs
            ));
        }
        if self.epoch_ms == 0 {
            return Err("epoch_ms must be > 0".to_string());
        }
        if self.critical_temp_c >= OPTANE_HARD_TEMP_CAP_C {
            return Err(format!(
                "critical_temp_c {} must be < {OPTANE_HARD_TEMP_CAP_C}",
                self.critical_temp_c
            ));
        }
        if self.throttle_temp_c >= self.critical_temp_c {
            return Err(format!(
                "throttle_temp_c {} must be < critical_temp_c {}",
                self.throttle_temp_c, self.critical_temp_c
            ));
        }
        if self.resume_temp_c >= self.throttle_temp_c {
            return Err(format!(
                "resume_temp_c {} must be < throttle_temp_c {}",
                self.resume_temp_c, self.throttle_temp_c
            ));
        }
        if self.max_cold_experts_nominal == 0 {
            return Err("max_cold_experts_nominal must be > 0".to_string());
        }
        if self.max_cold_experts_paced > self.max_cold_experts_nominal {
            return Err(format!(
                "max_cold_experts_paced {} > max_cold_experts_nominal {}",
                self.max_cold_experts_paced, self.max_cold_experts_nominal
            ));
        }
        if self.max_cold_experts_thermal > self.max_cold_experts_paced {
            return Err(format!(
                "max_cold_experts_thermal {} > max_cold_experts_paced {}",
                self.max_cold_experts_thermal, self.max_cold_experts_paced
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DaxStepDecision {
    pub mode: DaxThrottleMode,
    pub allowed_cold_experts: u16,
    pub allow_bg_repack: bool,
    pub pace_delay_us: u32,
    pub window_read_mb_per_s: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DaxThermalThrottle {
    cfg: DaxThrottleConfig,
    mode: DaxThrottleMode,
    last_temp_c: i32,
    media_all_ok: bool,
    ring_bytes: [u64; MAX_WINDOW_EPOCHS],
    ring_ms: [u32; MAX_WINDOW_EPOCHS],
    ring_len: usize,
    ring_head: usize,
    window_bytes: u64,
    window_ms: u64,
    total_bytes_read: u64,
    total_epochs: u64,
    thermal_throttle_epochs: u64,
    bw_paced_epochs: u64,
    halt_epochs: u64,
}

impl DaxThermalThrottle {
    pub fn new(cfg: DaxThrottleConfig) -> Result<Self, String> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            mode: DaxThrottleMode::Nominal,
            last_temp_c: cfg.resume_temp_c.saturating_sub(10),
            media_all_ok: true,
            ring_bytes: [0u64; MAX_WINDOW_EPOCHS],
            ring_ms: [0u32; MAX_WINDOW_EPOCHS],
            ring_len: 0,
            ring_head: 0,
            window_bytes: 0,
            window_ms: 0,
            total_bytes_read: 0,
            total_epochs: 0,
            thermal_throttle_epochs: 0,
            bw_paced_epochs: 0,
            halt_epochs: 0,
        })
    }

    #[inline]
    pub const fn config(&self) -> DaxThrottleConfig {
        self.cfg
    }

    #[inline]
    pub const fn mode(&self) -> DaxThrottleMode {
        self.mode
    }

    #[inline]
    pub const fn last_temp_c(&self) -> i32 {
        self.last_temp_c
    }

    #[inline]
    pub const fn media_all_ok(&self) -> bool {
        self.media_all_ok
    }

    #[inline]
    pub const fn total_bytes_read(&self) -> u64 {
        self.total_bytes_read
    }

    #[inline]
    pub const fn total_epochs(&self) -> u64 {
        self.total_epochs
    }

    #[inline]
    pub const fn thermal_throttle_epochs(&self) -> u64 {
        self.thermal_throttle_epochs
    }

    #[inline]
    pub const fn bw_paced_epochs(&self) -> u64 {
        self.bw_paced_epochs
    }

    #[inline]
    pub const fn halt_epochs(&self) -> u64 {
        self.halt_epochs
    }

    #[inline]
    pub const fn window_bytes(&self) -> u64 {
        self.window_bytes
    }

    #[inline]
    pub const fn window_ms(&self) -> u64 {
        self.window_ms
    }

    pub fn window_slots(&self) -> Vec<(u64, u32)> {
        let win = self.cfg.window_epochs as usize;
        let mut out = Vec::with_capacity(self.ring_len);
        for i in 0..self.ring_len {
            let idx = (self.ring_head + i) % win;
            out.push((self.ring_bytes[idx], self.ring_ms[idx]));
        }
        out
    }

    #[inline]
    pub fn window_read_mb_per_s(&self) -> u32 {
        if self.window_bytes == 0 || self.window_ms == 0 {
            return 0;
        }
        let denom = (self.window_ms as u128).saturating_mul(1_000);
        let rate = ((self.window_bytes as u128).saturating_add(denom - 1)) / denom;
        rate.min(u32::MAX as u128) as u32
    }

    pub fn reset(&mut self) {
        self.mode = DaxThrottleMode::Nominal;
        self.last_temp_c = self.cfg.resume_temp_c.saturating_sub(10);
        self.media_all_ok = true;
        self.ring_bytes = [0u64; MAX_WINDOW_EPOCHS];
        self.ring_ms = [0u32; MAX_WINDOW_EPOCHS];
        self.ring_len = 0;
        self.ring_head = 0;
        self.window_bytes = 0;
        self.window_ms = 0;
        self.total_bytes_read = 0;
        self.total_epochs = 0;
        self.thermal_throttle_epochs = 0;
        self.bw_paced_epochs = 0;
        self.halt_epochs = 0;
    }

    pub fn observe_epoch(
        &mut self,
        bytes_read: u64,
        elapsed_ms: u32,
        temp_c: i32,
        media_all_ok: bool,
    ) -> DaxStepDecision {
        let win = self.cfg.window_epochs as usize;
        let dt_ms = elapsed_ms.max(1);

        if self.ring_len == win {
            let evict_idx = self.ring_head;
            self.ring_bytes[evict_idx] = bytes_read;
            self.ring_ms[evict_idx] = dt_ms;
            self.ring_head = (self.ring_head + 1) % win;
        } else {
            let insert_idx = (self.ring_head + self.ring_len) % win;
            self.ring_bytes[insert_idx] = bytes_read;
            self.ring_ms[insert_idx] = dt_ms;
            self.ring_len += 1;
        }

        let mut sum_bytes = 0u64;
        let mut sum_ms = 0u64;
        for i in 0..self.ring_len {
            let idx = (self.ring_head + i) % win;
            sum_bytes = sum_bytes.saturating_add(self.ring_bytes[idx]);
            sum_ms = sum_ms.saturating_add(self.ring_ms[idx] as u64);
        }
        self.window_bytes = sum_bytes;
        self.window_ms = sum_ms;
        self.total_bytes_read = self.total_bytes_read.saturating_add(bytes_read);
        self.total_epochs = self.total_epochs.saturating_add(1);
        self.last_temp_c = temp_c;
        self.media_all_ok = media_all_ok;

        let bw = self.window_read_mb_per_s();
        let in_thermal_hysteresis = matches!(
            self.mode,
            DaxThrottleMode::ThermalThrottled | DaxThrottleMode::ThermalHalt
        ) && temp_c > self.cfg.resume_temp_c;

        let next_mode = if !media_all_ok || temp_c >= self.cfg.critical_temp_c {
            self.halt_epochs = self.halt_epochs.saturating_add(1);
            DaxThrottleMode::ThermalHalt
        } else if temp_c >= self.cfg.throttle_temp_c || in_thermal_hysteresis {
            self.thermal_throttle_epochs = self.thermal_throttle_epochs.saturating_add(1);
            DaxThrottleMode::ThermalThrottled
        } else if bw > self.cfg.max_read_mb_per_s {
            self.bw_paced_epochs = self.bw_paced_epochs.saturating_add(1);
            DaxThrottleMode::BandwidthPaced
        } else {
            DaxThrottleMode::Nominal
        };
        self.mode = next_mode;
        self.decide_now()
    }

    pub fn decide_now(&self) -> DaxStepDecision {
        let bw = self.window_read_mb_per_s();
        let base_us = self.cfg.epoch_ms.saturating_mul(1_000);
        match self.mode {
            DaxThrottleMode::Nominal => DaxStepDecision {
                mode: DaxThrottleMode::Nominal,
                allowed_cold_experts: self.cfg.max_cold_experts_nominal,
                allow_bg_repack: true,
                pace_delay_us: 0,
                window_read_mb_per_s: bw,
            },
            DaxThrottleMode::BandwidthPaced => {
                let cap = self.cfg.max_read_mb_per_s.max(1) as u64;
                let excess = bw.saturating_sub(self.cfg.max_read_mb_per_s) as u64;
                let scaled = ((base_us as u64).saturating_mul(excess) / cap).max(500);
                let delay = scaled.min(base_us.saturating_mul(4) as u64) as u32;
                DaxStepDecision {
                    mode: DaxThrottleMode::BandwidthPaced,
                    allowed_cold_experts: self.cfg.max_cold_experts_paced,
                    allow_bg_repack: false,
                    pace_delay_us: delay,
                    window_read_mb_per_s: bw,
                }
            }
            DaxThrottleMode::ThermalThrottled => {
                let over_c = self
                    .last_temp_c
                    .saturating_sub(self.cfg.resume_temp_c)
                    .max(1) as u32;
                let delay = base_us.saturating_mul(over_c).min(base_us.saturating_mul(8));
                DaxStepDecision {
                    mode: DaxThrottleMode::ThermalThrottled,
                    allowed_cold_experts: self.cfg.max_cold_experts_thermal,
                    allow_bg_repack: false,
                    pace_delay_us: delay,
                    window_read_mb_per_s: bw,
                }
            }
            DaxThrottleMode::ThermalHalt => DaxStepDecision {
                mode: DaxThrottleMode::ThermalHalt,
                allowed_cold_experts: 0,
                allow_bg_repack: false,
                pace_delay_us: base_us.saturating_mul(10),
                window_read_mb_per_s: bw,
            },
        }
    }

    pub fn verify_invariants(&self) -> Result<(), String> {
        self.cfg.validate()?;
        let win = self.cfg.window_epochs as usize;
        if self.ring_len > win {
            return Err(format!("ring_len {} > window_epochs {win}", self.ring_len));
        }
        if self.ring_head >= win {
            return Err(format!("ring_head {} >= window_epochs {win}", self.ring_head));
        }
        let mut sum_bytes = 0u64;
        let mut sum_ms = 0u64;
        for i in 0..self.ring_len {
            let idx = (self.ring_head + i) % win;
            if self.ring_ms[idx] == 0 {
                return Err(format!("active ring slot {idx} has zero elapsed_ms"));
            }
            sum_bytes = sum_bytes.saturating_add(self.ring_bytes[idx]);
            sum_ms = sum_ms.saturating_add(self.ring_ms[idx] as u64);
        }
        if sum_bytes != self.window_bytes {
            return Err(format!(
                "window_bytes {} != ring sum {sum_bytes}",
                self.window_bytes
            ));
        }
        if sum_ms != self.window_ms {
            return Err(format!("window_ms {} != ring sum {sum_ms}", self.window_ms));
        }
        let throttled_sum = self
            .thermal_throttle_epochs
            .saturating_add(self.bw_paced_epochs)
            .saturating_add(self.halt_epochs);
        if throttled_sum > self.total_epochs {
            return Err(format!(
                "throttled epochs {throttled_sum} > total_epochs {}",
                self.total_epochs
            ));
        }
        if (!self.media_all_ok || self.last_temp_c >= self.cfg.critical_temp_c)
            && self.mode != DaxThrottleMode::ThermalHalt
        {
            return Err(format!(
                "critical condition (media_ok={}, temp={}C) not in ThermalHalt (got {:?})",
                self.media_all_ok, self.last_temp_c, self.mode
            ));
        }
        if self.media_all_ok
            && self.last_temp_c >= self.cfg.throttle_temp_c
            && self.last_temp_c < self.cfg.critical_temp_c
            && self.mode != DaxThrottleMode::ThermalThrottled
        {
            return Err(format!(
                "thermal throttle condition (temp={}C) not in ThermalThrottled (got {:?})",
                self.last_temp_c, self.mode
            ));
        }
        let bw = self.window_read_mb_per_s();
        if self.mode == DaxThrottleMode::Nominal {
            if !self.media_all_ok
                || self.last_temp_c >= self.cfg.throttle_temp_c
                || bw > self.cfg.max_read_mb_per_s
            {
                return Err(format!(
                    "Nominal mode violates safety bounds (media_ok={}, temp={}C, bw={bw} MB/s)",
                    self.media_all_ok, self.last_temp_c
                ));
            }
        }
        let dec = self.decide_now();
        if dec.mode != self.mode {
            return Err("decide_now mode mismatch".to_string());
        }
        if dec.mode == DaxThrottleMode::ThermalHalt
            && (dec.allowed_cold_experts != 0 || dec.allow_bg_repack)
        {
            return Err("ThermalHalt must allow zero cold experts and disable bg repack".to_string());
        }
        if dec.mode != DaxThrottleMode::Nominal && dec.allow_bg_repack {
            return Err("non-Nominal mode must disable background repack".to_string());
        }
        Ok(())
    }
}
