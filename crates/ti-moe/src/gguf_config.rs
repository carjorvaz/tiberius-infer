use std::io;

pub const CUDA_SLAB_BYTES: usize = 2 * 1024 * 1024;

#[inline]
pub const fn align_up(v: usize, align: usize) -> usize {
    if align <= 1 {
        return v;
    }
    let rem = v % align;
    if rem == 0 {
        v
    } else {
        v.saturating_add(align - rem)
    }
}

#[inline]
pub const fn align_2mib(v: usize) -> usize {
    align_up(v, CUDA_SLAB_BYTES)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GgufMetaVal<'a> {
    Bool(bool),
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Str(&'a str),
    BoolArray(&'a [bool]),
    U8Array(&'a [u8]),
    U32Array(&'a [u32]),
    I32Array(&'a [i32]),
    U64Array(&'a [u64]),
    I64Array(&'a [i64]),
    F32Array(&'a [f32]),
    F64Array(&'a [f64]),
    StrArray(&'a [String]),
    Other,
}

impl<'a> GgufMetaVal<'a> {
    pub fn as_u32(self) -> Option<u32> {
        match self {
            Self::U32(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u32),
            Self::U64(v) => u32::try_from(v).ok(),
            Self::I64(v) if v >= 0 => u32::try_from(v).ok(),
            Self::U16(v) => Some(v as u32),
            Self::I16(v) if v >= 0 => Some(v as u32),
            Self::U8(v) => Some(v as u32),
            Self::I8(v) if v >= 0 => Some(v as u32),
            _ => None,
        }
    }

    pub fn as_i32(self) -> Option<i32> {
        match self {
            Self::I32(v) => Some(v),
            Self::I16(v) => Some(v as i32),
            Self::I8(v) => Some(v as i32),
            Self::U16(v) => Some(v as i32),
            Self::U8(v) => Some(v as i32),
            Self::U32(v) => i32::try_from(v).ok(),
            Self::I64(v) => i32::try_from(v).ok(),
            Self::U64(v) => i32::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_u64(self) -> Option<u64> {
        match self {
            Self::U64(v) => Some(v),
            Self::U32(v) => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::U8(v) => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I16(v) if v >= 0 => Some(v as u64),
            Self::I8(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_usize(self) -> Option<usize> {
        self.as_u64().and_then(|v| usize::try_from(v).ok())
    }

    pub fn as_f32(self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub const fn as_bool(self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub const fn as_str(self) -> Option<&'a str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    pub const fn as_str_slice(self) -> Option<&'a [String]> {
        match self {
            Self::StrArray(s) => Some(s),
            _ => None,
        }
    }
}

pub trait GgufMetaSource {
    fn meta_val<'a>(&'a self, key: &str) -> Option<GgufMetaVal<'a>>;
}

pub struct SliceMetaSource<'a>(pub &'a [(&'a str, GgufMetaVal<'a>)]);

impl GgufMetaSource for SliceMetaSource<'_> {
    fn meta_val<'a>(&'a self, key: &str) -> Option<GgufMetaVal<'a>> {
        self.0.iter().find(|&&(k, _)| k == key).map(|&(_, v)| v)
    }
}

pub fn req_val<'a, M: GgufMetaSource + ?Sized>(m: &'a M, key: &str) -> io::Result<GgufMetaVal<'a>> {
    m.meta_val(key).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, format!("missing GGUF KV {key}"))
    })
}

pub fn req_u32<M: GgufMetaSource + ?Sized>(m: &M, key: &str) -> io::Result<u32> {
    req_val(m, key)?.as_u32().ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, format!("bad u32 KV {key}"))
    })
}

pub fn req_usize<M: GgufMetaSource + ?Sized>(m: &M, key: &str) -> io::Result<usize> {
    req_val(m, key)?.as_usize().ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, format!("bad int KV {key}"))
    })
}

pub fn req_f32<M: GgufMetaSource + ?Sized>(m: &M, key: &str) -> io::Result<f32> {
    req_val(m, key)?.as_f32().ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, format!("bad f32 KV {key}"))
    })
}

pub fn req_bool<M: GgufMetaSource + ?Sized>(m: &M, key: &str) -> io::Result<bool> {
    req_val(m, key)?.as_bool().ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, format!("bad bool KV {key}"))
    })
}

pub fn req_str<'a, M: GgufMetaSource + ?Sized>(m: &'a M, key: &str) -> io::Result<&'a str> {
    req_val(m, key)?.as_str().ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, format!("bad str KV {key}"))
    })
}

pub fn opt_u32<M: GgufMetaSource + ?Sized>(m: &M, key: &str, default: u32) -> u32 {
    m.meta_val(key).and_then(GgufMetaVal::as_u32).unwrap_or(default)
}

pub fn opt_usize<M: GgufMetaSource + ?Sized>(m: &M, key: &str, default: usize) -> usize {
    m.meta_val(key).and_then(GgufMetaVal::as_usize).unwrap_or(default)
}

pub fn opt_f32<M: GgufMetaSource + ?Sized>(m: &M, key: &str, default: f32) -> f32 {
    m.meta_val(key).and_then(GgufMetaVal::as_f32).unwrap_or(default)
}

pub fn opt_bool<M: GgufMetaSource + ?Sized>(m: &M, key: &str, default: bool) -> bool {
    m.meta_val(key).and_then(GgufMetaVal::as_bool).unwrap_or(default)
}

pub fn meta_arch_any<'a, M: GgufMetaSource + ?Sized>(
    m: &'a M,
    arch_raw: &str,
    canonical: &str,
    suffix: &str,
) -> Option<GgufMetaVal<'a>> {
    let k1 = format!("{arch_raw}.{suffix}");
    if let Some(v) = m.meta_val(&k1) {
        return Some(v);
    }
    if arch_raw != canonical {
        let k2 = format!("{canonical}.{suffix}");
        return m.meta_val(&k2);
    }
    None
}

pub fn req_usize_any<M: GgufMetaSource + ?Sized>(m: &M, keys: &[&str]) -> io::Result<usize> {
    for &k in keys {
        if let Some(v) = m.meta_val(k) {
            match v {
                GgufMetaVal::I32(x) if x < 0 => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("negative integer GGUF KV {k} value {x}"),
                    ));
                }
                GgufMetaVal::I64(x) if x < 0 => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("negative integer GGUF KV {k} value {x}"),
                    ));
                }
                GgufMetaVal::I16(x) if x < 0 => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("negative integer GGUF KV {k} value {x}"),
                    ));
                }
                GgufMetaVal::I8(x) if x < 0 => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("negative integer GGUF KV {k} value {x}"),
                    ));
                }
                GgufMetaVal::U32Array(sl) => {
                    if let Some(&first) = sl.first() {
                        return Ok(first as usize);
                    }
                }
                GgufMetaVal::I32Array(sl) => {
                    if let Some(&bad) = sl.iter().find(|&&x| x < 0) {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("negative integer GGUF KV {k} element {bad}"),
                        ));
                    }
                    if let Some(&first) = sl.first() {
                        return Ok(first as usize);
                    }
                }
                GgufMetaVal::U64Array(sl) => {
                    if let Some(&first) = sl.first() {
                        return usize::try_from(first).map_err(|_| {
                            io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!("integer overflow in GGUF KV {k}"),
                            )
                        });
                    }
                }
                GgufMetaVal::I64Array(sl) => {
                    if let Some(&bad) = sl.iter().find(|&&x| x < 0) {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("negative integer GGUF KV {k} element {bad}"),
                        ));
                    }
                    if let Some(&first) = sl.first() {
                        return usize::try_from(first).map_err(|_| {
                            io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!("integer overflow in GGUF KV {k}"),
                            )
                        });
                    }
                }
                other => {
                    if let Some(u) = other.as_usize() {
                        return Ok(u);
                    }
                }
            }
        }
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        format!("missing integer GGUF KV among {keys:?}"),
    ))
}

pub fn opt_usize_any<M: GgufMetaSource + ?Sized>(m: &M, keys: &[&str], default: usize) -> usize {
    req_usize_any(m, keys).unwrap_or(default)
}

pub fn opt_f32_any<M: GgufMetaSource + ?Sized>(m: &M, keys: &[&str], default: f32) -> f32 {
    for &k in keys {
        if let Some(v) = m.meta_val(k).and_then(GgufMetaVal::as_f32) {
            return v;
        }
    }
    default
}

pub fn opt_bool_any<M: GgufMetaSource + ?Sized>(m: &M, keys: &[&str], default: bool) -> bool {
    for &k in keys {
        if let Some(v) = m.meta_val(k).and_then(GgufMetaVal::as_bool) {
            return v;
        }
    }
    default
}

pub fn val_bool_vec(v: GgufMetaVal<'_>) -> Option<Vec<bool>> {
    match v {
        GgufMetaVal::Bool(b) => Some(vec![b]),
        GgufMetaVal::BoolArray(a) => Some(a.to_vec()),
        GgufMetaVal::U8Array(a) => Some(a.iter().map(|&x| x != 0).collect()),
        GgufMetaVal::U32Array(a) => Some(a.iter().map(|&x| x != 0).collect()),
        GgufMetaVal::I32Array(a) => Some(a.iter().map(|&x| x != 0).collect()),
        _ => None,
    }
}

pub fn val_u32_vec(v: GgufMetaVal<'_>) -> Option<Vec<u32>> {
    match v {
        GgufMetaVal::U32(x) => Some(vec![x]),
        GgufMetaVal::I32(x) => Some(vec![x as u32]),
        GgufMetaVal::U64(x) => Some(vec![x as u32]),
        GgufMetaVal::U32Array(a) => Some(a.to_vec()),
        GgufMetaVal::I32Array(a) => Some(a.iter().map(|&x| x as u32).collect()),
        GgufMetaVal::U64Array(a) => Some(a.iter().map(|&x| x as u32).collect()),
        GgufMetaVal::I64Array(a) => Some(a.iter().map(|&x| x as u32).collect()),
        _ => None,
    }
}

pub fn val_u64_vec(v: GgufMetaVal<'_>) -> Option<Vec<u64>> {
    match v {
        GgufMetaVal::U64(x) => Some(vec![x]),
        GgufMetaVal::I64(x) => Some(vec![x as u64]),
        GgufMetaVal::U32(x) => Some(vec![x as u64]),
        GgufMetaVal::I32(x) => Some(vec![x as u64]),
        GgufMetaVal::U64Array(a) => Some(a.to_vec()),
        GgufMetaVal::I64Array(a) => Some(a.iter().map(|&x| x as u64).collect()),
        GgufMetaVal::U32Array(a) => Some(a.iter().map(|&x| x as u64).collect()),
        GgufMetaVal::I32Array(a) => Some(a.iter().map(|&x| x as u64).collect()),
        _ => None,
    }
}

pub fn val_i32_vec(v: GgufMetaVal<'_>) -> Option<Vec<i32>> {
    match v {
        GgufMetaVal::I32(x) => Some(vec![x]),
        GgufMetaVal::U32(x) => Some(vec![x as i32]),
        GgufMetaVal::I32Array(a) => Some(a.to_vec()),
        GgufMetaVal::U32Array(a) => Some(a.iter().map(|&x| x as i32).collect()),
        GgufMetaVal::I64Array(a) => Some(a.iter().map(|&x| x as i32).collect()),
        _ => None,
    }
}

pub fn val_usize_vec(v: GgufMetaVal<'_>) -> Option<Vec<usize>> {
    match v {
        GgufMetaVal::U32(x) => Some(vec![x as usize]),
        GgufMetaVal::U64(x) => usize::try_from(x).ok().map(|u| vec![u]),
        GgufMetaVal::I32(x) if x >= 0 => Some(vec![x as usize]),
        GgufMetaVal::I64(x) if x >= 0 => usize::try_from(x).ok().map(|u| vec![u]),
        GgufMetaVal::U32Array(a) => Some(a.iter().map(|&x| x as usize).collect()),
        GgufMetaVal::U64Array(a) => a.iter().map(|&x| usize::try_from(x).ok()).collect(),
        GgufMetaVal::I32Array(a) => {
            if a.iter().all(|&x| x >= 0) {
                Some(a.iter().map(|&x| x as usize).collect())
            } else {
                None
            }
        }
        GgufMetaVal::I64Array(a) => {
            if a.iter().all(|&x| x >= 0) {
                a.iter().map(|&x| usize::try_from(x).ok()).collect()
            } else {
                None
            }
        }
        _ => None,
    }
}

pub fn val_f32_vec(v: GgufMetaVal<'_>) -> Option<Vec<f32>> {
    match v {
        GgufMetaVal::F32(x) => Some(vec![x]),
        GgufMetaVal::F64(x) => Some(vec![x as f32]),
        GgufMetaVal::F32Array(a) => Some(a.to_vec()),
        GgufMetaVal::F64Array(a) => Some(a.iter().map(|&x| x as f32).collect()),
        _ => None,
    }
}

pub fn env_nonempty(raw: Option<String>) -> Option<String> {
    raw.and_then(|v| {
        let t = v.trim();
        if t.is_empty() {
            None
        } else {
            Some(t.to_string())
        }
    })
}

pub fn parse_env_bool(name: &str, raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Ok(true),
        "0" | "false" | "off" | "no" => Ok(false),
        other => Err(format!("invalid boolean for {name}: {other:?}")),
    }
}

pub fn parse_env_usize(name: &str, raw: &str) -> Result<usize, String> {
    raw.trim()
        .parse::<usize>()
        .map_err(|e| format!("invalid usize for {name}: {raw:?} ({e})"))
}

pub fn parse_env_usize_bounded(
    name: &str,
    raw: &str,
    min: usize,
    max: usize,
) -> Result<usize, String> {
    let v = parse_env_usize(name, raw)?;
    if v < min || v > max {
        return Err(format!("{name}={v} out of range {min}..={max}"));
    }
    Ok(v)
}

pub fn parse_env_u8(name: &str, raw: &str) -> Result<u8, String> {
    raw.trim()
        .parse::<u8>()
        .map_err(|e| format!("invalid u8 for {name}: {raw:?} ({e})"))
}

pub fn parse_env_u32(name: &str, raw: &str) -> Result<u32, String> {
    raw.trim()
        .parse::<u32>()
        .map_err(|e| format!("invalid u32 for {name}: {raw:?} ({e})"))
}

pub fn parse_env_u64(name: &str, raw: &str) -> Result<u64, String> {
    raw.trim()
        .parse::<u64>()
        .map_err(|e| format!("invalid u64 for {name}: {raw:?} ({e})"))
}

pub fn parse_env_i32(name: &str, raw: &str) -> Result<i32, String> {
    raw.trim()
        .parse::<i32>()
        .map_err(|e| format!("invalid i32 for {name}: {raw:?} ({e})"))
}

pub fn parse_env_f32(name: &str, raw: &str) -> Result<f32, String> {
    let v = raw
        .trim()
        .parse::<f32>()
        .map_err(|e| format!("invalid f32 for {name}: {raw:?} ({e})"))?;
    if !v.is_finite() {
        return Err(format!("non-finite f32 for {name}: {raw:?}"));
    }
    Ok(v)
}
