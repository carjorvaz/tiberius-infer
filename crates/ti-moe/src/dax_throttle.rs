pub const DEFAULT_DAX_MAX_READ_MB_PER_S: u32 = 12_000;
pub const DEFAULT_DAX_THROTTLE_TEMP_C: i32 = 72;
pub const DEFAULT_DAX_RESUME_TEMP_C: i32 = 68;
pub const DEFAULT_DAX_CRITICAL_TEMP_C: i32 = 77;
pub const OPTANE_HARD_TEMP_CAP_C: i32 = 78;
pub const DEFAULT_CACHE_PRIOR_TEMP_C: i32 = 70;
pub const DEFAULT_CACHE_PRIOR_RESUME_TEMP_C: i32 = 67;
pub const DEFAULT_CACHE_PRIOR_PROTECTED_K: u8 = 2;
pub const DEFAULT_CACHE_PRIOR_BONUS_BPS: u16 = 20_000;
pub const DEFAULT_CACHE_PRIOR_SKIP_LAYERS: u8 = 2;
pub const CACHE_PRIOR_ROUTER_NORM_EPS: f64 = 1.0 / 16_384.0;
pub const DEFAULT_THERMAL_PACE_OVER1_US: u32 = 15_000;
pub const DEFAULT_THERMAL_PACE_OVER2_US: u32 = 35_000;
pub const DEFAULT_THERMAL_PACE_OVER3_US: u32 = 75_000;
pub const DEFAULT_THERMAL_PACE_OVER4_US: u32 = 150_000;
pub const MAX_WINDOW_EPOCHS: usize = 16;

#[inline]
pub const fn thermal_pace_delay_us(temp_c: i32, throttle_temp_c: i32) -> u32 {
    if temp_c <= throttle_temp_c {
        0
    } else {
        match temp_c.saturating_sub(throttle_temp_c) {
            1 => DEFAULT_THERMAL_PACE_OVER1_US,
            2 => DEFAULT_THERMAL_PACE_OVER2_US,
            3 => DEFAULT_THERMAL_PACE_OVER3_US,
            _ => DEFAULT_THERMAL_PACE_OVER4_US,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DaxThrottleMode {
    Nominal,
    BandwidthPaced,
    ThermalThrottled,
    ThermalHalt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DaxThrottleState {
    Nominal,
    BandwidthPaced,
    CachePrior,
    ThermalThrottled,
    ThermalHalt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DaxCachePriorConfig {
    pub enabled: bool,
    pub trigger_temp_c: i32,
    pub resume_temp_c: i32,
    pub protected_top_k: u8,
    pub bonus_bps: u16,
    pub skip_layers: u8,
    pub force_active: bool,
}

impl Default for DaxCachePriorConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            trigger_temp_c: DEFAULT_CACHE_PRIOR_TEMP_C,
            resume_temp_c: DEFAULT_CACHE_PRIOR_RESUME_TEMP_C,
            protected_top_k: DEFAULT_CACHE_PRIOR_PROTECTED_K,
            bonus_bps: DEFAULT_CACHE_PRIOR_BONUS_BPS,
            skip_layers: DEFAULT_CACHE_PRIOR_SKIP_LAYERS,
            force_active: false,
        }
    }
}

impl DaxCachePriorConfig {
    #[inline]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            trigger_temp_c: DEFAULT_CACHE_PRIOR_TEMP_C,
            resume_temp_c: DEFAULT_CACHE_PRIOR_RESUME_TEMP_C,
            protected_top_k: DEFAULT_CACHE_PRIOR_PROTECTED_K,
            bonus_bps: DEFAULT_CACHE_PRIOR_BONUS_BPS,
            skip_layers: DEFAULT_CACHE_PRIOR_SKIP_LAYERS,
            force_active: false,
        }
    }

    #[inline]
    pub const fn forced_2x() -> Self {
        Self {
            enabled: true,
            trigger_temp_c: DEFAULT_CACHE_PRIOR_TEMP_C,
            resume_temp_c: DEFAULT_CACHE_PRIOR_RESUME_TEMP_C,
            protected_top_k: DEFAULT_CACHE_PRIOR_PROTECTED_K,
            bonus_bps: DEFAULT_CACHE_PRIOR_BONUS_BPS,
            skip_layers: DEFAULT_CACHE_PRIOR_SKIP_LAYERS,
            force_active: true,
        }
    }

    pub fn validate_with_dax(&self, dax: &DaxThrottleConfig) -> Result<(), String> {
        dax.validate()?;
        if !self.enabled {
            return Ok(());
        }
        if self.protected_top_k == 0 {
            return Err("DaxCachePriorConfig::protected_top_k must be >= 1".to_string());
        }
        if self.bonus_bps < 10_000 {
            return Err(format!(
                "DaxCachePriorConfig::bonus_bps {} must be >= 10000",
                self.bonus_bps
            ));
        }
        if self.resume_temp_c >= self.trigger_temp_c {
            return Err(format!(
                "cache_prior resume_temp_c {} must be < trigger_temp_c {}",
                self.resume_temp_c, self.trigger_temp_c
            ));
        }
        if self.trigger_temp_c >= dax.throttle_temp_c {
            return Err(format!(
                "cache_prior trigger_temp_c {} must be < throttle_temp_c {}",
                self.trigger_temp_c, dax.throttle_temp_c
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DaxCachePriorDecision {
    pub state: DaxThrottleState,
    pub cache_prior_active: bool,
    pub protected_top_k: u8,
    pub cache_prior_bonus_bps: u16,
    pub cache_prior_skip_layers: u8,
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
    cache_prior_cfg: DaxCachePriorConfig,
    mode: DaxThrottleMode,
    cache_prior_active: bool,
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
    cache_prior_epochs: u64,
    halt_epochs: u64,
}

impl DaxThermalThrottle {
    pub fn new(cfg: DaxThrottleConfig) -> Result<Self, String> {
        Self::new_with_cache_prior(cfg, DaxCachePriorConfig::disabled())
    }

    pub fn new_with_cache_prior(
        cfg: DaxThrottleConfig,
        cache_prior_cfg: DaxCachePriorConfig,
    ) -> Result<Self, String> {
        cfg.validate()?;
        cache_prior_cfg.validate_with_dax(&cfg)?;
        let initial_cp = cache_prior_cfg.enabled && cache_prior_cfg.force_active;
        Ok(Self {
            cfg,
            cache_prior_cfg,
            mode: DaxThrottleMode::Nominal,
            cache_prior_active: initial_cp,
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
            cache_prior_epochs: 0,
            halt_epochs: 0,
        })
    }

    #[inline]
    pub const fn config(&self) -> DaxThrottleConfig {
        self.cfg
    }

    #[inline]
    pub const fn cache_prior_config(&self) -> DaxCachePriorConfig {
        self.cache_prior_cfg
    }

    pub fn set_cache_prior_config(&mut self, cache_prior_cfg: DaxCachePriorConfig) -> Result<(), String> {
        cache_prior_cfg.validate_with_dax(&self.cfg)?;
        self.cache_prior_cfg = cache_prior_cfg;
        if !cache_prior_cfg.enabled || self.mode == DaxThrottleMode::ThermalHalt {
            self.cache_prior_active = false;
        } else if cache_prior_cfg.force_active || self.last_temp_c >= cache_prior_cfg.trigger_temp_c {
            self.cache_prior_active = true;
        } else if self.last_temp_c <= cache_prior_cfg.resume_temp_c {
            self.cache_prior_active = false;
        }
        Ok(())
    }

    #[inline]
    pub const fn mode(&self) -> DaxThrottleMode {
        self.mode
    }

    #[inline]
    pub const fn state(&self) -> DaxThrottleState {
        match self.mode {
            DaxThrottleMode::ThermalHalt => DaxThrottleState::ThermalHalt,
            DaxThrottleMode::ThermalThrottled => DaxThrottleState::ThermalThrottled,
            DaxThrottleMode::Nominal | DaxThrottleMode::BandwidthPaced if self.cache_prior_active => {
                DaxThrottleState::CachePrior
            }
            DaxThrottleMode::BandwidthPaced => DaxThrottleState::BandwidthPaced,
            DaxThrottleMode::Nominal => DaxThrottleState::Nominal,
        }
    }

    #[inline]
    pub const fn cache_prior_active(&self) -> bool {
        self.cache_prior_active
    }

    #[inline]
    pub const fn cache_prior_epochs(&self) -> u64 {
        self.cache_prior_epochs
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
        self.cache_prior_active = self.cache_prior_cfg.enabled && self.cache_prior_cfg.force_active;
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
        self.cache_prior_epochs = 0;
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
        let next_cache_prior = if !self.cache_prior_cfg.enabled
            || next_mode == DaxThrottleMode::ThermalHalt
        {
            false
        } else if self.cache_prior_cfg.force_active
            || temp_c >= self.cache_prior_cfg.trigger_temp_c
        {
            true
        } else {
            self.cache_prior_active && temp_c > self.cache_prior_cfg.resume_temp_c
        };
        self.cache_prior_active = next_cache_prior;
        if next_cache_prior {
            self.cache_prior_epochs = self.cache_prior_epochs.saturating_add(1);
        }
        self.decide_now()
    }

    #[inline]
    pub const fn cache_prior_decision(&self) -> DaxCachePriorDecision {
        DaxCachePriorDecision {
            state: self.state(),
            cache_prior_active: self.cache_prior_active,
            protected_top_k: self.cache_prior_cfg.protected_top_k,
            cache_prior_bonus_bps: self.cache_prior_cfg.bonus_bps,
            cache_prior_skip_layers: self.cache_prior_cfg.skip_layers,
        }
    }

    #[inline]
    pub const fn cache_prior_decision_for_step(
        &self,
        deterministic: bool,
        allow_optane_dax: bool,
        is_prefill: bool,
        layer_idx: usize,
    ) -> DaxCachePriorDecision {
        let base = self.cache_prior_decision();
        let allow_layer = !deterministic
            && allow_optane_dax
            && !is_prefill
            && layer_idx >= (base.cache_prior_skip_layers as usize);
        DaxCachePriorDecision {
            state: base.state,
            cache_prior_active: base.cache_prior_active && allow_layer,
            protected_top_k: base.protected_top_k,
            cache_prior_bonus_bps: base.cache_prior_bonus_bps,
            cache_prior_skip_layers: base.cache_prior_skip_layers,
        }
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
                let delay = thermal_pace_delay_us(self.last_temp_c, self.cfg.throttle_temp_c);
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
        self.cache_prior_cfg.validate_with_dax(&self.cfg)?;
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
        if self.cache_prior_epochs > self.total_epochs {
            return Err(format!(
                "cache_prior_epochs {} > total_epochs {}",
                self.cache_prior_epochs, self.total_epochs
            ));
        }
        if (!self.cache_prior_cfg.enabled || self.mode == DaxThrottleMode::ThermalHalt)
            && self.cache_prior_active
        {
            return Err("cache_prior_active must be false when disabled or halted".to_string());
        }
        if self.cache_prior_cfg.enabled
            && self.mode != DaxThrottleMode::ThermalHalt
            && self.last_temp_c >= self.cache_prior_cfg.trigger_temp_c
            && !self.cache_prior_active
        {
            return Err(format!(
                "cache_prior must be active at temp {}C >= trigger {}C",
                self.last_temp_c, self.cache_prior_cfg.trigger_temp_c
            ));
        }
        if self.cache_prior_cfg.enabled
            && !self.cache_prior_cfg.force_active
            && self.last_temp_c <= self.cache_prior_cfg.resume_temp_c
            && self.cache_prior_active
        {
            return Err(format!(
                "cache_prior must clear at temp {}C <= resume {}C",
                self.last_temp_c, self.cache_prior_cfg.resume_temp_c
            ));
        }
        Ok(())
    }
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

#[inline]
fn is_better_candidate(a_score: f64, a_id: usize, b_score: f64, b_id: usize) -> bool {
    match a_score.total_cmp(&b_score) {
        core::cmp::Ordering::Greater => true,
        core::cmp::Ordering::Less => false,
        core::cmp::Ordering::Equal => a_id < b_id,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn apply_cache_prior_rerank(
    logits: &[f32],
    bias: Option<&[f32]>,
    bias_in_logit_space: bool,
    resident_bits: &[u32],
    top_k: usize,
    protected_k: usize,
    bonus_bps: u16,
    norm_topk_prob: bool,
    routed_scale: f32,
) -> Result<(Vec<usize>, Vec<f32>), String> {
    let n = logits.len();
    if n == 0 || top_k == 0 || top_k > n {
        return Err(format!(
            "apply_cache_prior_rerank invalid dims: n_expert={n} top_k={top_k}"
        ));
    }
    if let Some(b) = bias {
        if b.len() != n {
            return Err(format!(
                "apply_cache_prior_rerank bias len {} != n_expert {n}",
                b.len()
            ));
        }
    }
    if bonus_bps < 10_000 {
        return Err(format!(
            "apply_cache_prior_rerank bonus_bps {bonus_bps} must be >= 10000"
        ));
    }
    if !routed_scale.is_finite() {
        return Err(format!(
            "apply_cache_prior_rerank non-finite routed_scale {routed_scale}"
        ));
    }

    let mut probs = Vec::with_capacity(n);
    let mut base_sel = Vec::with_capacity(n);
    for e in 0..n {
        let z = logits[e] as f64;
        if !z.is_finite() {
            return Err(format!("apply_cache_prior_rerank non-finite logit at expert {e}"));
        }
        let p = sigmoid_f64(z);
        let b = match bias {
            Some(bs) => {
                let bv = bs[e] as f64;
                if !bv.is_finite() {
                    return Err(format!("apply_cache_prior_rerank non-finite bias at expert {e}"));
                }
                bv
            }
            None => 0.0,
        };
        let sel = if bias_in_logit_space { z + b } else { p + b };
        probs.push(p);
        base_sel.push(sel);
    }

    let eff_protected = protected_k.min(top_k);
    let mut chosen = vec![false; n];
    let mut selected_ids = Vec::with_capacity(top_k);

    for _ in 0..eff_protected {
        let mut best_id = usize::MAX;
        let mut best_score = f64::NEG_INFINITY;
        for e in 0..n {
            if chosen[e] {
                continue;
            }
            if best_id == usize::MAX || is_better_candidate(base_sel[e], e, best_score, best_id) {
                best_id = e;
                best_score = base_sel[e];
            }
        }
        if best_id == usize::MAX {
            return Err("apply_cache_prior_rerank protected selection failed".to_string());
        }
        chosen[best_id] = true;
        selected_ids.push(best_id);
    }

    let mult = (bonus_bps as f64) / 10_000.0;
    let log_bonus = mult.ln();
    let apply_bonus = bonus_bps > 10_000;
    let rem = top_k.saturating_sub(eff_protected);
    for _ in 0..rem {
        let mut best_id = usize::MAX;
        let mut best_score = f64::NEG_INFINITY;
        for e in 0..n {
            if chosen[e] {
                continue;
            }
            let word = resident_bits.get(e >> 5).copied().unwrap_or(0);
            let is_resident = (word & (1u32 << (e & 31))) != 0;
            let score = if apply_bonus && is_resident {
                if bias_in_logit_space {
                    base_sel[e] + log_bonus
                } else {
                    let b = bias.map_or(0.0, |bs| bs[e] as f64);
                    mult * probs[e] + b
                }
            } else {
                base_sel[e]
            };
            if best_id == usize::MAX || is_better_candidate(score, e, best_score, best_id) {
                best_id = e;
                best_score = score;
            }
        }
        if best_id == usize::MAX {
            return Err("apply_cache_prior_rerank rerank selection failed".to_string());
        }
        chosen[best_id] = true;
        selected_ids.push(best_id);
    }

    let scale = if norm_topk_prob {
        let mut sum_p = 0.0f64;
        for &e in &selected_ids {
            sum_p += probs[e];
        }
        let denom = sum_p.max(CACHE_PRIOR_ROUTER_NORM_EPS);
        (routed_scale as f64) / denom
    } else {
        routed_scale as f64
    };

    let mut weights = Vec::with_capacity(top_k);
    for &e in &selected_ids {
        weights.push((probs[e] * scale) as f32);
    }
    Ok((selected_ids, weights))
}
