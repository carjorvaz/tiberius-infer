use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::OnceLock;

pub const TI_CPU_PREFETCH_MODE_ENV: &str = "TI_CPU_PREFETCH_MODE";
pub const CPU_PREFETCH_AUTO_T0_MIN_M: usize = 4;

const OVERRIDE_UNSET: u8 = u8::MAX;
static PREFETCH_OVERRIDE: AtomicU8 = AtomicU8::new(OVERRIDE_UNSET);
static PREFETCH_ENV_CACHE: OnceLock<CpuPrefetchMode> = OnceLock::new();

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CpuPrefetchMode {
    #[default]
    Auto = 0,
    T0 = 1,
    Nta = 2,
    None = 3,
}

impl CpuPrefetchMode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "t0" => Ok(Self::T0),
            "nta" => Ok(Self::Nta),
            "none" => Ok(Self::None),
            other => Err(format!(
                "invalid {TI_CPU_PREFETCH_MODE_ENV}='{other}' (expected auto|none|t0|nta)"
            )),
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::T0 => "t0",
            Self::Nta => "nta",
            Self::None => "none",
        }
    }

    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Auto,
            1 => Self::T0,
            2 => Self::Nta,
            _ => Self::None,
        }
    }

    #[inline]
    pub const fn resolve_for_m(self, m: usize) -> Self {
        match self {
            Self::Auto => {
                if m >= CPU_PREFETCH_AUTO_T0_MIN_M {
                    Self::T0
                } else {
                    Self::None
                }
            }
            other => other,
        }
    }
}

pub fn parse_cpu_prefetch_mode<F>(mut get: F) -> Result<CpuPrefetchMode, String>
where
    F: FnMut(&str) -> Option<String>,
{
    match get(TI_CPU_PREFETCH_MODE_ENV) {
        Some(v) if !v.trim().is_empty() => CpuPrefetchMode::parse(&v),
        _ => Ok(CpuPrefetchMode::Auto),
    }
}

pub fn cpu_prefetch_mode_from_env() -> Result<CpuPrefetchMode, String> {
    parse_cpu_prefetch_mode(|k| std::env::var(k).ok())
}

#[inline]
pub fn active_cpu_prefetch_mode() -> CpuPrefetchMode {
    let ov = PREFETCH_OVERRIDE.load(Ordering::Relaxed);
    if ov != OVERRIDE_UNSET {
        return CpuPrefetchMode::from_u8(ov);
    }
    *PREFETCH_ENV_CACHE
        .get_or_init(|| cpu_prefetch_mode_from_env().unwrap_or(CpuPrefetchMode::Auto))
}

#[inline]
pub fn set_cpu_prefetch_mode_override(mode: Option<CpuPrefetchMode>) {
    let v = match mode {
        Some(m) => m.as_u8(),
        None => OVERRIDE_UNSET,
    };
    PREFETCH_OVERRIDE.store(v, Ordering::Relaxed);
}
