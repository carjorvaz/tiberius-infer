use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use ti_format::gguf::{
    GgmlType, GgufArray, GgufModel, GgufValue, GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION,
};
use ti_format::json::{parse_json, JVal};
use ti_format::MmapFile;

use crate::donor_bpe::DonorBpeTokenizer;

pub const DS41_ENGRAM_NGRAM_SIZE: usize = 4;
pub const DS41_ENGRAM_HEADS_PER_NGRAM: usize = 8;
pub const DS41_ENGRAM_N_COLS: usize = 24;
pub const DS41_ENGRAM_HEAD_DIM: usize = 256;
pub const DS41_ENGRAM_ROW_DIM: usize = DS41_ENGRAM_N_COLS * DS41_ENGRAM_HEAD_DIM;
pub const DS41_ENGRAM_Q8_0_BLOCK_SIZE: usize = 32;
pub const DS41_ENGRAM_Q8_0_BLOCK_BYTES: usize = 34;
pub const DS41_ENGRAM_Q8_0_ROW_BYTES: usize =
    (DS41_ENGRAM_HEAD_DIM / DS41_ENGRAM_Q8_0_BLOCK_SIZE) * DS41_ENGRAM_Q8_0_BLOCK_BYTES;

pub const DS41_BLK1_MULTIPLIERS: [u64; DS41_ENGRAM_NGRAM_SIZE] = [
    76_632_096_046_245,
    4_839_876_093_313,
    35_959_672_319_349,
    73_987_337_458_391,
];

pub const TEKKEN_CONTROL_ID_CUTOFF: i32 = 1000;
pub const TEKKEN_THINK_OPEN_ID: i32 = 34;
pub const TEKKEN_THINK_CLOSE_ID: i32 = 35;
pub const TEKKEN_INST_CLOSE_ID: i32 = 4;

pub const DEFAULT_ENGRAM_WINDOW: usize = 8;
pub const MAX_ENGRAM_WINDOW: usize = 64;
pub const DEFAULT_ENGRAM_CACHE_SLOTS: usize = 131_072;
pub const MAX_ENGRAM_CACHE_SLOTS: usize = 1 << 22;
pub const DEFAULT_ENGRAM_ALPHA: f32 = 0.80;
pub const DEFAULT_ENGRAM_TAU: f32 = 0.05;
pub const DEFAULT_ENGRAM_SHUFFLE_SEED: u64 = 42;
pub const DEFAULT_ENGRAM_STREAM_MASK: [f32; 3] = [0.0, 0.0, 1.0];

pub const ADAPTER_KV_F16_FILENAME: &str = "adapter_m4mx_slot0_kv_f16.bin";
pub const ADAPTER_GATE_F32_FILENAME: &str = "adapter_m4mx_slot0_gate_f32.bin";
pub const DS41_ENGRAM_META_FILENAME: &str = "ds41_engram_meta.json";
pub const DS41_TOKEN_MAP_FILENAME: &str = "ds41_token_map.bin";

const MAX_GGUF_DEPTH: usize = 32;
const MAX_GGUF_DIMS: usize = 16;
const MIN_STANDALONE_HDR_CAP: usize = 4usize << 20;
const MAX_STANDALONE_HDR_CAP: usize = 64usize << 20;

#[inline]
pub fn is_tekken_control<F: Fn(i32) -> bool>(tok: i32, vocab_is_control: F) -> bool {
    tok < TEKKEN_CONTROL_ID_CUTOFF || vocab_is_control(tok)
}

#[inline]
fn is_turn_boundary_token(tok: i32) -> bool {
    matches!(tok, 1 | 2 | 3 | 4 | 7 | 8 | 17 | 18)
}

#[inline]
fn is_turn_boundary_except_inst_close(tok: i32) -> bool {
    matches!(tok, 1 | 2 | 3 | 7 | 8 | 17 | 18)
}

#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = (h >> 10) & 0x1f;
    let frac = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = -14i32;
            let mut m = frac;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | (((exp as u32) + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

#[inline(always)]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = frac | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        return sign | ((m + half) >> shift) as u16;
    }
    let rounded = frac + 0x0000_1000;
    if rounded >= 0x0080_0000 {
        let e2 = e + 1;
        if e2 >= 31 {
            sign | 0x7c00
        } else {
            sign | ((e2 as u16) << 10)
        }
    } else {
        sign | ((e as u16) << 10) | ((rounded >> 13) as u16)
    }
}

#[inline]
fn fnv1a_update(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

#[inline]
fn splitmix64_nonzero(h: u64) -> u64 {
    let mut z = h.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    if z == 0 {
        1
    } else {
        z
    }
}

pub(crate) struct StandaloneGgufTensor {
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    pub file_offset: usize,
    pub nbytes: usize,
}

pub(crate) struct StandaloneGgufHeader {
    pub metadata: BTreeMap<String, GgufValue>,
    pub tensors: BTreeMap<String, StandaloneGgufTensor>,
    pub file_len: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HdrErrKind {
    Eof,
    Invalid,
}

struct HdrErr {
    kind: HdrErrKind,
    msg: String,
}

impl HdrErr {
    fn eof(msg: impl Into<String>) -> Self {
        Self {
            kind: HdrErrKind::Eof,
            msg: msg.into(),
        }
    }

    fn invalid(msg: impl Into<String>) -> Self {
        Self {
            kind: HdrErrKind::Invalid,
            msg: msg.into(),
        }
    }
}

struct GgufCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> GgufCursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], HdrErr> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| HdrErr::invalid("GGUF cursor offset overflow"))?;
        if end > self.buf.len() {
            return Err(HdrErr::eof("unexpected EOF parsing GGUF header"));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, HdrErr> {
        Ok(self.take(1)?[0])
    }

    fn i8(&mut self) -> Result<i8, HdrErr> {
        Ok(self.u8()? as i8)
    }

    fn u16(&mut self) -> Result<u16, HdrErr> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn i16(&mut self) -> Result<i16, HdrErr> {
        let b = self.take(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, HdrErr> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self) -> Result<i32, HdrErr> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn f32(&mut self) -> Result<f32, HdrErr> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64, HdrErr> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn i64(&mut self) -> Result<i64, HdrErr> {
        let b = self.take(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn f64(&mut self) -> Result<f64, HdrErr> {
        let b = self.take(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn string(&mut self) -> Result<String, HdrErr> {
        let len_u64 = self.u64()?;
        let len = usize::try_from(len_u64)
            .map_err(|_| HdrErr::invalid("GGUF string length overflows usize"))?;
        let raw = self.take(len)?;
        match core::str::from_utf8(raw) {
            Ok(s) => Ok(s.to_string()),
            Err(_) => Ok(String::from_utf8_lossy(raw).into_owned()),
        }
    }

    fn value(&mut self, vty: u32, depth: usize) -> Result<GgufValue, HdrErr> {
        if depth > MAX_GGUF_DEPTH {
            return Err(HdrErr::invalid("GGUF value nesting exceeds max depth"));
        }
        match vty {
            0 => Ok(GgufValue::U8(self.u8()?)),
            1 => Ok(GgufValue::I8(self.i8()?)),
            2 => Ok(GgufValue::U16(self.u16()?)),
            3 => Ok(GgufValue::I16(self.i16()?)),
            4 => Ok(GgufValue::U32(self.u32()?)),
            5 => Ok(GgufValue::I32(self.i32()?)),
            6 => Ok(GgufValue::F32(self.f32()?)),
            7 => Ok(GgufValue::Bool(self.u8()? != 0)),
            8 => Ok(GgufValue::String(self.string()?)),
            9 => {
                let elem_ty = self.u32()?;
                let len_u64 = self.u64()?;
                let len = usize::try_from(len_u64)
                    .map_err(|_| HdrErr::invalid("GGUF array length overflows usize"))?;
                let arr = match elem_ty {
                    0 => GgufArray::U8(self.take(len)?.to_vec()),
                    1 => {
                        let raw = self.take(len)?;
                        GgufArray::I8(raw.iter().map(|&x| x as i8).collect())
                    }
                    2 => {
                        let raw = self.take(
                            len.checked_mul(2)
                                .ok_or_else(|| HdrErr::invalid("GGUF u16 array overflow"))?,
                        )?;
                        GgufArray::U16(
                            raw.chunks_exact(2)
                                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                                .collect(),
                        )
                    }
                    3 => {
                        let raw = self.take(
                            len.checked_mul(2)
                                .ok_or_else(|| HdrErr::invalid("GGUF i16 array overflow"))?,
                        )?;
                        GgufArray::I16(
                            raw.chunks_exact(2)
                                .map(|c| i16::from_le_bytes([c[0], c[1]]))
                                .collect(),
                        )
                    }
                    4 => {
                        let raw = self.take(
                            len.checked_mul(4)
                                .ok_or_else(|| HdrErr::invalid("GGUF u32 array overflow"))?,
                        )?;
                        GgufArray::U32(
                            raw.chunks_exact(4)
                                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                .collect(),
                        )
                    }
                    5 => {
                        let raw = self.take(
                            len.checked_mul(4)
                                .ok_or_else(|| HdrErr::invalid("GGUF i32 array overflow"))?,
                        )?;
                        GgufArray::I32(
                            raw.chunks_exact(4)
                                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                .collect(),
                        )
                    }
                    6 => {
                        let raw = self.take(
                            len.checked_mul(4)
                                .ok_or_else(|| HdrErr::invalid("GGUF f32 array overflow"))?,
                        )?;
                        GgufArray::F32(
                            raw.chunks_exact(4)
                                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                .collect(),
                        )
                    }
                    7 => {
                        let raw = self.take(len)?;
                        GgufArray::Bool(raw.iter().map(|&x| x != 0).collect())
                    }
                    8 => {
                        let mut out = Vec::with_capacity(len.min(1 << 20));
                        for _ in 0..len {
                            out.push(self.string()?);
                        }
                        GgufArray::String(out)
                    }
                    10 => {
                        let raw = self.take(
                            len.checked_mul(8)
                                .ok_or_else(|| HdrErr::invalid("GGUF u64 array overflow"))?,
                        )?;
                        GgufArray::U64(
                            raw.chunks_exact(8)
                                .map(|c| {
                                    u64::from_le_bytes([
                                        c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                                    ])
                                })
                                .collect(),
                        )
                    }
                    11 => {
                        let raw = self.take(
                            len.checked_mul(8)
                                .ok_or_else(|| HdrErr::invalid("GGUF i64 array overflow"))?,
                        )?;
                        GgufArray::I64(
                            raw.chunks_exact(8)
                                .map(|c| {
                                    i64::from_le_bytes([
                                        c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                                    ])
                                })
                                .collect(),
                        )
                    }
                    12 => {
                        let raw = self.take(
                            len.checked_mul(8)
                                .ok_or_else(|| HdrErr::invalid("GGUF f64 array overflow"))?,
                        )?;
                        GgufArray::F64(
                            raw.chunks_exact(8)
                                .map(|c| {
                                    f64::from_le_bytes([
                                        c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                                    ])
                                })
                                .collect(),
                        )
                    }
                    9 => {
                        let mut out = Vec::with_capacity(len.min(4096));
                        for _ in 0..len {
                            out.push(self.value(9, depth + 1)?);
                        }
                        GgufArray::Nested(out)
                    }
                    other => {
                        return Err(HdrErr::invalid(format!(
                            "unsupported GGUF array elem type {other}"
                        )));
                    }
                };
                Ok(GgufValue::Array(arr))
            }
            10 => Ok(GgufValue::U64(self.u64()?)),
            11 => Ok(GgufValue::I64(self.i64()?)),
            12 => Ok(GgufValue::F64(self.f64()?)),
            other => Err(HdrErr::invalid(format!(
                "unsupported GGUF value type {other}"
            ))),
        }
    }
}

fn parse_standalone_gguf_header_bytes(
    buf: &[u8],
    file_len: usize,
) -> Result<StandaloneGgufHeader, HdrErr> {
    let mut cur = GgufCursor::new(buf);
    if cur.take(4)? != GGUF_MAGIC {
        return Err(HdrErr::invalid("invalid GGUF magic"));
    }
    let version = cur.u32()?;
    if version != GGUF_VERSION {
        return Err(HdrErr::invalid(format!(
            "unsupported GGUF version {version}"
        )));
    }
    let tensor_count = usize::try_from(cur.u64()?)
        .map_err(|_| HdrErr::invalid("GGUF tensor_count overflow"))?;
    let kv_count =
        usize::try_from(cur.u64()?).map_err(|_| HdrErr::invalid("GGUF kv_count overflow"))?;

    let mut metadata = BTreeMap::new();
    let mut alignment = GGUF_DEFAULT_ALIGNMENT;
    for _ in 0..kv_count {
        let key = cur.string()?;
        let vty = cur.u32()?;
        let val = cur.value(vty, 0)?;
        if key == "general.alignment" {
            if let Some(a) = val.as_u64() {
                let parsed = usize::try_from(a)
                    .map_err(|_| HdrErr::invalid("GGUF general.alignment overflow"))?;
                if parsed == 0 || !parsed.is_power_of_two() {
                    return Err(HdrErr::invalid(format!(
                        "invalid GGUF general.alignment {parsed}"
                    )));
                }
                alignment = parsed;
            }
        }
        metadata.insert(key, val);
    }

    let mut raw_tensors = Vec::with_capacity(tensor_count.min(4096));
    for _ in 0..tensor_count {
        let name = cur.string()?;
        let n_dims = cur.u32()? as usize;
        if n_dims > MAX_GGUF_DIMS {
            return Err(HdrErr::invalid(format!(
                "GGUF tensor '{name}' n_dims={n_dims} > {MAX_GGUF_DIMS}"
            )));
        }
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(cur.u64()?);
        }
        let ggml_type = GgmlType::from_u32(cur.u32()?)
            .map_err(|e| HdrErr::invalid(format!("GGUF tensor '{name}' type error: {e}")))?;
        let rel_off = usize::try_from(cur.u64()?)
            .map_err(|_| HdrErr::invalid(format!("GGUF tensor '{name}' offset overflow")))?;
        let nelems = dims.iter().try_fold(1usize, |acc, &d| {
            let du = usize::try_from(d)
                .map_err(|_| HdrErr::invalid(format!("GGUF tensor '{name}' dim overflow")))?;
            acc.checked_mul(du)
                .ok_or_else(|| HdrErr::invalid(format!("GGUF tensor '{name}' nelems overflow")))
        })?;
        let nbytes = ggml_type
            .nbytes(nelems)
            .map_err(|e| HdrErr::invalid(format!("GGUF tensor '{name}' nbytes error: {e}")))?;
        raw_tensors.push((name, dims, ggml_type, rel_off, nbytes));
    }

    let rem = cur.pos % alignment;
    let data_start = if rem == 0 {
        cur.pos
    } else {
        cur.pos
            .checked_add(alignment - rem)
            .ok_or_else(|| HdrErr::invalid("GGUF data_start overflow"))?
    };

    let mut tensors = BTreeMap::new();
    for (name, dims, ggml_type, rel_off, nbytes) in raw_tensors {
        let file_offset = data_start
            .checked_add(rel_off)
            .ok_or_else(|| HdrErr::invalid(format!("GGUF tensor '{name}' abs offset overflow")))?;
        let end = file_offset
            .checked_add(nbytes)
            .ok_or_else(|| HdrErr::invalid(format!("GGUF tensor '{name}' end overflow")))?;
        if end > file_len {
            return Err(HdrErr::invalid(format!(
                "GGUF tensor '{name}' [{file_offset}..{end}] exceeds file_len {file_len}"
            )));
        }
        tensors.insert(
            name,
            StandaloneGgufTensor {
                dims,
                ggml_type,
                file_offset,
                nbytes,
            },
        );
    }

    Ok(StandaloneGgufHeader {
        metadata,
        tensors,
        file_len,
    })
}

pub(crate) fn parse_standalone_gguf_header_file(path: &Path) -> Result<StandaloneGgufHeader, String> {
    let mut file = File::open(path)
        .map_err(|e| format!("failed to open GGUF {}: {e}", path.display()))?;
    let len_u64 = file
        .metadata()
        .map_err(|e| format!("failed to stat GGUF {}: {e}", path.display()))?
        .len();
    let file_len = usize::try_from(len_u64)
        .map_err(|_| format!("GGUF {} exceeds usize addressable range", path.display()))?;
    if file_len == 0 {
        return Err(format!("GGUF {} is empty", path.display()));
    }
    let mut cap = MIN_STANDALONE_HDR_CAP;
    let mut buf = Vec::new();
    for _ in 0..8 {
        let read_len = file_len.min(cap);
        buf.resize(read_len, 0);
        file.seek(SeekFrom::Start(0))
            .map_err(|e| format!("seek {} failed: {e}", path.display()))?;
        file.read_exact(&mut buf)
            .map_err(|e| format!("read {} failed: {e}", path.display()))?;
        match parse_standalone_gguf_header_bytes(&buf, file_len) {
            Ok(hdr) => return Ok(hdr),
            Err(e) if e.kind == HdrErrKind::Eof && cap < MAX_STANDALONE_HDR_CAP && read_len < file_len => {
                cap = (cap * 2).min(MAX_STANDALONE_HDR_CAP);
            }
            Err(e) => {
                return Err(format!("{}: {}", path.display(), e.msg));
            }
        }
    }
    Err(format!(
        "{}: GGUF header exceeds {MAX_STANDALONE_HDR_CAP} bytes",
        path.display()
    ))
}

fn gguf_val_to_u64_vec(v: &GgufValue) -> Option<Vec<u64>> {
    match v {
        GgufValue::Array(GgufArray::U64(a)) => Some(a.clone()),
        GgufValue::Array(GgufArray::I64(a)) => {
            a.iter().map(|&x| u64::try_from(x).ok()).collect()
        }
        GgufValue::Array(GgufArray::U32(a)) => Some(a.iter().map(|&x| x as u64).collect()),
        GgufValue::Array(GgufArray::I32(a)) => {
            a.iter().map(|&x| u64::try_from(x).ok()).collect()
        }
        _ => None,
    }
}

fn gguf_val_to_u32_vec(v: &GgufValue) -> Option<Vec<u32>> {
    match v {
        GgufValue::Array(GgufArray::U32(a)) => Some(a.clone()),
        GgufValue::Array(GgufArray::I32(a)) => {
            a.iter().map(|&x| u32::try_from(x).ok()).collect()
        }
        GgufValue::Array(GgufArray::U64(a)) => {
            a.iter().map(|&x| u32::try_from(x).ok()).collect()
        }
        GgufValue::Array(GgufArray::I64(a)) => {
            a.iter().map(|&x| u32::try_from(x).ok()).collect()
        }
        _ => None,
    }
}

fn gguf_val_to_i32_vec(v: &GgufValue) -> Option<Vec<i32>> {
    match v {
        GgufValue::Array(GgufArray::I32(a)) => Some(a.clone()),
        GgufValue::Array(GgufArray::U32(a)) => {
            a.iter().map(|&x| i32::try_from(x).ok()).collect()
        }
        GgufValue::Array(GgufArray::I64(a)) => {
            a.iter().map(|&x| i32::try_from(x).ok()).collect()
        }
        GgufValue::Array(GgufArray::U64(a)) => {
            a.iter().map(|&x| i32::try_from(x).ok()).collect()
        }
        _ => None,
    }
}

pub fn parse_token_map_bytes(bytes: &[u8], expected_vocab: Option<usize>) -> Result<Vec<i32>, String> {
    if bytes.is_empty() {
        return Err("ds41_token_map.bin is empty".to_string());
    }
    let width = if let Some(nv) = expected_vocab {
        if nv == 0 {
            return Err("expected_vocab must be > 0".to_string());
        }
        let b8 = nv
            .checked_mul(8)
            .ok_or_else(|| "token_map i64 byte size overflow".to_string())?;
        let b4 = nv
            .checked_mul(4)
            .ok_or_else(|| "token_map i32 byte size overflow".to_string())?;
        if bytes.len() == b8 {
            8usize
        } else if bytes.len() == b4 {
            4usize
        } else {
            return Err(format!(
                "ds41_token_map.bin len {} matches neither {}*8 ({b8}) nor {}*4 ({b4})",
                bytes.len(),
                nv,
                nv
            ));
        }
    } else if bytes.len() % 8 == 0 && bytes.len() >= 8 {
        let mut looks_i64 = true;
        for chunk in bytes.chunks_exact(8).take(64) {
            let v = i64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            if v < -1 || v > i32::MAX as i64 {
                looks_i64 = false;
                break;
            }
        }
        if looks_i64 {
            8usize
        } else if bytes.len() % 4 == 0 {
            4usize
        } else {
            return Err(format!("invalid ds41_token_map.bin byte len {}", bytes.len()));
        }
    } else if bytes.len() % 4 == 0 {
        4usize
    } else {
        return Err(format!(
            "ds41_token_map.bin len {} is not a multiple of 4 or 8",
            bytes.len()
        ));
    };

    if width == 8 {
        let mut out = Vec::with_capacity(bytes.len() / 8);
        for (idx, c) in bytes.chunks_exact(8).enumerate() {
            let v = i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            if v < -1 || v > i32::MAX as i64 {
                return Err(format!(
                    "ds41_token_map.bin i64[{idx}]={v} out of valid i32/-1 range"
                ));
            }
            out.push(v as i32);
        }
        Ok(out)
    } else {
        let mut out = Vec::with_capacity(bytes.len() / 4);
        for (idx, c) in bytes.chunks_exact(4).enumerate() {
            let v = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            if v < -1 {
                return Err(format!(
                    "ds41_token_map.bin i32[{idx}]={v} < -1"
                ));
            }
            out.push(v);
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramGraftMeta {
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub n_cols: usize,
    pub head_dim: usize,
    pub row_dim: usize,
    pub engram_num_rows: u64,
    pub pad_token_id: usize,
    pub pad_mapped: i32,
    pub slot0_multipliers: [u64; DS41_ENGRAM_NGRAM_SIZE],
    pub slot0_head_offsets: [u32; DS41_ENGRAM_N_COLS],
    pub slot0_head_primes: [u32; DS41_ENGRAM_N_COLS],
    pub token_map: Vec<i32>,
}

impl EngramGraftMeta {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        head_dim: usize,
        engram_num_rows: u64,
        pad_token_id: usize,
        pad_mapped: i32,
        slot0_multipliers: [u64; DS41_ENGRAM_NGRAM_SIZE],
        slot0_head_offsets: [u32; DS41_ENGRAM_N_COLS],
        slot0_head_primes: [u32; DS41_ENGRAM_N_COLS],
        token_map: Vec<i32>,
    ) -> Result<Self, String> {
        if head_dim == 0 || head_dim % DS41_ENGRAM_Q8_0_BLOCK_SIZE != 0 {
            return Err(format!(
                "EngramGraftMeta invalid head_dim={head_dim} (must be non-zero multiple of {DS41_ENGRAM_Q8_0_BLOCK_SIZE})"
            ));
        }
        if token_map.is_empty() {
            return Err("EngramGraftMeta token_map must be non-empty".to_string());
        }
        if pad_mapped < 0 {
            return Err(format!("EngramGraftMeta invalid pad_mapped={pad_mapped}"));
        }
        if pad_token_id < token_map.len() && token_map[pad_token_id] != pad_mapped {
            return Err(format!(
                "EngramGraftMeta token_map[{pad_token_id}]={} != pad_mapped={pad_mapped}",
                token_map[pad_token_id]
            ));
        }
        let meta = Self {
            ngram_size: DS41_ENGRAM_NGRAM_SIZE,
            heads_per_ngram: DS41_ENGRAM_HEADS_PER_NGRAM,
            n_cols: DS41_ENGRAM_N_COLS,
            head_dim,
            row_dim: DS41_ENGRAM_N_COLS.saturating_mul(head_dim),
            engram_num_rows,
            pad_token_id,
            pad_mapped,
            slot0_multipliers,
            slot0_head_offsets,
            slot0_head_primes,
            token_map,
        };
        meta.validate_against_table_rows(engram_num_rows)?;
        Ok(meta)
    }

    pub fn validate_against_table_rows(&self, table_rows: u64) -> Result<(), String> {
        if table_rows == 0 {
            return Err("EngramGraftMeta table_rows must be > 0".to_string());
        }
        for c in 0..DS41_ENGRAM_N_COLS {
            let p = self.slot0_head_primes[c];
            let o = self.slot0_head_offsets[c];
            if p == 0 {
                return Err(format!("EngramGraftMeta slot0_head_primes[{c}] == 0"));
            }
            let end = (o as u64)
                .checked_add(p as u64)
                .ok_or_else(|| format!("EngramGraftMeta col {c} offset+prime overflow"))?;
            if end > table_rows {
                return Err(format!(
                    "EngramGraftMeta col {c} range [{o}..{end}) exceeds table_rows={table_rows}"
                ));
            }
        }
        Ok(())
    }

    pub fn from_metadata_map(meta: &BTreeMap<String, GgufValue>) -> Result<Self, String> {
        let ngram_size = meta
            .get("deepseek41.ple.ngram_size")
            .and_then(GgufValue::as_u64)
            .ok_or_else(|| "missing deepseek41.ple.ngram_size".to_string())? as usize;
        let heads_per_ngram = meta
            .get("deepseek41.ple.heads_per_ngram")
            .and_then(GgufValue::as_u64)
            .ok_or_else(|| "missing deepseek41.ple.heads_per_ngram".to_string())? as usize;
        if ngram_size != DS41_ENGRAM_NGRAM_SIZE || heads_per_ngram != DS41_ENGRAM_HEADS_PER_NGRAM {
            return Err(format!(
                "unsupported donor PLE shape ngram_size={ngram_size} heads_per_ngram={heads_per_ngram} (expected 4, 8)"
            ));
        }
        let head_dim = meta
            .get("deepseek41.embedding_length_per_layer_input")
            .and_then(GgufValue::as_u64)
            .ok_or_else(|| "missing deepseek41.embedding_length_per_layer_input".to_string())?
            as usize;
        let mults = meta
            .get("deepseek41.ple.layer_multipliers")
            .and_then(gguf_val_to_u64_vec)
            .ok_or_else(|| "missing deepseek41.ple.layer_multipliers".to_string())?;
        let offsets = meta
            .get("deepseek41.ple.head_offsets")
            .and_then(gguf_val_to_u32_vec)
            .ok_or_else(|| "missing deepseek41.ple.head_offsets".to_string())?;
        let primes = meta
            .get("deepseek41.ple.head_vocab_sizes")
            .and_then(gguf_val_to_u32_vec)
            .ok_or_else(|| "missing deepseek41.ple.head_vocab_sizes".to_string())?;
        let pad_token_id = meta
            .get("deepseek41.engram.pad_token_id")
            .and_then(GgufValue::as_u64)
            .ok_or_else(|| "missing deepseek41.engram.pad_token_id".to_string())? as usize;
        let token_map = meta
            .get("deepseek41.engram.token_map")
            .and_then(gguf_val_to_i32_vec)
            .ok_or_else(|| "missing deepseek41.engram.token_map".to_string())?;
        if mults.len() < DS41_ENGRAM_NGRAM_SIZE {
            return Err(format!(
                "deepseek41.ple.layer_multipliers len {} < {DS41_ENGRAM_NGRAM_SIZE}",
                mults.len()
            ));
        }
        if offsets.len() < DS41_ENGRAM_N_COLS || primes.len() < DS41_ENGRAM_N_COLS {
            return Err(format!(
                "deepseek41.ple head_offsets/vocab_sizes len ({}, {}) < {DS41_ENGRAM_N_COLS}",
                offsets.len(),
                primes.len()
            ));
        }
        let mut slot0_mult = [0u64; DS41_ENGRAM_NGRAM_SIZE];
        slot0_mult.copy_from_slice(&mults[..DS41_ENGRAM_NGRAM_SIZE]);
        let mut slot0_offs = [0u32; DS41_ENGRAM_N_COLS];
        slot0_offs.copy_from_slice(&offsets[..DS41_ENGRAM_N_COLS]);
        let mut slot0_primes = [0u32; DS41_ENGRAM_N_COLS];
        slot0_primes.copy_from_slice(&primes[..DS41_ENGRAM_N_COLS]);
        let mut total_rows = 0u64;
        for (&o, &p) in offsets.iter().zip(primes.iter()) {
            let end = (o as u64)
                .checked_add(p as u64)
                .ok_or_else(|| "donor head offset+prime overflow".to_string())?;
            if end > total_rows {
                total_rows = end;
            }
        }
        let pad_mapped = token_map
            .get(pad_token_id)
            .copied()
            .ok_or_else(|| format!("pad_token_id={pad_token_id} out of token_map range"))?;
        Self::new(
            head_dim,
            total_rows,
            pad_token_id,
            pad_mapped,
            slot0_mult,
            slot0_offs,
            slot0_primes,
            token_map,
        )
    }

    pub fn from_gguf(model: &GgufModel) -> Result<Self, String> {
        let mut map = BTreeMap::new();
        for key in [
            "deepseek41.ple.ngram_size",
            "deepseek41.ple.heads_per_ngram",
            "deepseek41.embedding_length_per_layer_input",
            "deepseek41.ple.layer_multipliers",
            "deepseek41.ple.head_offsets",
            "deepseek41.ple.head_vocab_sizes",
            "deepseek41.engram.pad_token_id",
            "deepseek41.engram.token_map",
        ] {
            if let Some(v) = model.meta(key) {
                map.insert(key.to_string(), v.clone());
            }
        }
        Self::from_metadata_map(&map)
    }

    pub fn from_gguf_path(path: &Path) -> Result<Self, String> {
        let hdr = parse_standalone_gguf_header_file(path)?;
        Self::from_metadata_map(&hdr.metadata)
    }

    pub fn load_from_json_and_token_map_bytes(
        json_bytes: &[u8],
        token_map_bytes: &[u8],
    ) -> Result<Self, String> {
        let root = parse_json(json_bytes, true)
            .map_err(|e| format!("failed to parse {DS41_ENGRAM_META_FILENAME}: {e}"))?;
        let ngram_size = root.req("ngram_size")?.as_u64()? as usize;
        let heads_per_ngram = root.req("heads_per_ngram")?.as_u64()? as usize;
        if ngram_size != DS41_ENGRAM_NGRAM_SIZE || heads_per_ngram != DS41_ENGRAM_HEADS_PER_NGRAM {
            return Err(format!(
                "ds41_engram_meta.json unsupported ngram_size={ngram_size} heads_per_ngram={heads_per_ngram}"
            ));
        }
        let head_dim = match root.get("ple_head_dim").or_else(|| root.get("engram_ne0")) {
            Some(v) => v.as_u64()? as usize,
            None => DS41_ENGRAM_HEAD_DIM,
        };
        let engram_num_rows = match root
            .get("engram_ne1")
            .or_else(|| root.get("total_vocab_sum_check"))
        {
            Some(v) => v.as_u64()?,
            None => return Err("ds41_engram_meta.json missing engram_ne1".to_string()),
        };
        let pad_token_id = root.req("engram_pad_token_id")?.as_u64()? as usize;
        let expected_vocab = match root.get("token_map_size") {
            Some(v) => Some(v.as_u64()? as usize),
            None => None,
        };
        let token_map = parse_token_map_bytes(token_map_bytes, expected_vocab)?;
        let pad_mapped = match root.get("engram_pad_mapped_id") {
            Some(v) => i32::try_from(v.as_i64()?)
                .map_err(|_| "engram_pad_mapped_id out of i32 range".to_string())?,
            None => token_map
                .get(pad_token_id)
                .copied()
                .ok_or_else(|| format!("pad_token_id={pad_token_id} out of token_map range"))?,
        };

        let mult_arr = match root.get("layer_multipliers") {
            Some(v) => v.as_arr()?,
            None => root.req("layer_multipliers_u64")?.as_arr()?,
        };
        if mult_arr.len() < DS41_ENGRAM_NGRAM_SIZE {
            return Err(format!(
                "ds41_engram_meta.json layer_multipliers len {} < {DS41_ENGRAM_NGRAM_SIZE}",
                mult_arr.len()
            ));
        }
        let mut slot0_mult = [0u64; DS41_ENGRAM_NGRAM_SIZE];
        for i in 0..DS41_ENGRAM_NGRAM_SIZE {
            slot0_mult[i] = match &mult_arr[i] {
                JVal::Str(s) => s.trim().parse::<u64>().map_err(|e| {
                    format!("ds41_engram_meta.json bad layer_multipliers[{i}] {s:?}: {e}")
                })?,
                other => other.as_u64()?,
            };
        }

        let off_arr = root.req("head_offsets")?.as_arr()?;
        let prime_arr = root.req("head_vocab_sizes")?.as_arr()?;
        if off_arr.len() < DS41_ENGRAM_N_COLS || prime_arr.len() < DS41_ENGRAM_N_COLS {
            return Err(format!(
                "ds41_engram_meta.json head_offsets/head_vocab_sizes len ({}, {}) < {DS41_ENGRAM_N_COLS}",
                off_arr.len(),
                prime_arr.len()
            ));
        }
        let mut slot0_offs = [0u32; DS41_ENGRAM_N_COLS];
        let mut slot0_primes = [0u32; DS41_ENGRAM_N_COLS];
        for c in 0..DS41_ENGRAM_N_COLS {
            slot0_offs[c] = u32::try_from(off_arr[c].as_u64()?)
                .map_err(|_| format!("head_offsets[{c}] overflows u32"))?;
            slot0_primes[c] = u32::try_from(prime_arr[c].as_u64()?)
                .map_err(|_| format!("head_vocab_sizes[{c}] overflows u32"))?;
        }

        Self::new(
            head_dim,
            engram_num_rows,
            pad_token_id,
            pad_mapped,
            slot0_mult,
            slot0_offs,
            slot0_primes,
            token_map,
        )
    }

    pub fn cross_verify(&self, donor: &Self) -> Result<(), String> {
        if self.head_dim != donor.head_dim {
            return Err(format!(
                "EngramGraftMeta head_dim mismatch: dir={} donor={}",
                self.head_dim, donor.head_dim
            ));
        }
        if self.pad_token_id != donor.pad_token_id || self.pad_mapped != donor.pad_mapped {
            return Err(format!(
                "EngramGraftMeta pad mismatch: dir=({},{}) donor=({},{})",
                self.pad_token_id, self.pad_mapped, donor.pad_token_id, donor.pad_mapped
            ));
        }
        if self.slot0_multipliers != donor.slot0_multipliers {
            return Err("EngramGraftMeta slot0_multipliers mismatch vs donor GGUF".to_string());
        }
        if self.slot0_head_offsets != donor.slot0_head_offsets {
            return Err("EngramGraftMeta slot0_head_offsets mismatch vs donor GGUF".to_string());
        }
        if self.slot0_head_primes != donor.slot0_head_primes {
            return Err("EngramGraftMeta slot0_head_primes mismatch vs donor GGUF".to_string());
        }
        if self.token_map != donor.token_map {
            return Err(format!(
                "EngramGraftMeta token_map mismatch vs donor GGUF (dir len={}, donor len={})",
                self.token_map.len(),
                donor.token_map.len()
            ));
        }
        Ok(())
    }

    pub fn load_from_dir_and_gguf(
        graft_dir: &Path,
        donor_gguf_path: Option<&Path>,
    ) -> Result<Self, String> {
        let meta_path = graft_dir.join(DS41_ENGRAM_META_FILENAME);
        let tmap_path = graft_dir.join(DS41_TOKEN_MAP_FILENAME);
        let donor_meta = match donor_gguf_path {
            Some(p) => Some(Self::from_gguf_path(p)?),
            None => None,
        };
        if meta_path.exists() && tmap_path.exists() {
            let json_bytes = std::fs::read(&meta_path).map_err(|e| {
                format!("failed to read {}: {e}", meta_path.display())
            })?;
            let tmap_bytes = std::fs::read(&tmap_path).map_err(|e| {
                format!("failed to read {}: {e}", tmap_path.display())
            })?;
            let dir_meta = Self::load_from_json_and_token_map_bytes(&json_bytes, &tmap_bytes)?;
            if let Some(ref dm) = donor_meta {
                dir_meta.cross_verify(dm)?;
            }
            Ok(dir_meta)
        } else if let Some(dm) = donor_meta {
            Ok(dm)
        } else {
            Err(format!(
                "missing {} / {} in {} and no donor GGUF provided",
                DS41_ENGRAM_META_FILENAME,
                DS41_TOKEN_MAP_FILENAME,
                graft_dir.display()
            ))
        }
    }

    #[inline]
    pub fn canonical_id(&self, ds_token_id: i32) -> i32 {
        if ds_token_id >= 0 && (ds_token_id as usize) < self.token_map.len() {
            self.token_map[ds_token_id as usize]
        } else {
            -1
        }
    }
}

#[inline]
pub fn shuffle_in_bucket_splitmix64(
    row_id: u32,
    offset: u32,
    prime: u32,
    seed: u64,
    slot: usize,
    col: usize,
) -> u32 {
    if prime == 0 {
        return offset;
    }
    let r = row_id.wrapping_sub(offset) as u64;
    let salt = seed
        .wrapping_mul(64)
        .wrapping_add((slot as u64).wrapping_mul(24))
        .wrapping_add(col as u64)
        .wrapping_add(1);
    let mut x = r.wrapping_add(0x9e37_79b9_7f4a_7c15u64.wrapping_mul(salt));
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9u64);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11ebu64);
    x ^= x >> 31;
    offset.wrapping_add((x % (prime as u64)) as u32)
}

pub fn compute_ds41_engram_row_ids(
    meta: &EngramGraftMeta,
    ds_ids: &[i32],
    shuffled: bool,
    shuffle_seed: u64,
    slot: usize,
    out_rows: &mut [u32; DS41_ENGRAM_N_COLS],
) -> bool {
    let n_ds = ds_ids.len();
    if n_ds == 0 {
        out_rows.fill(0);
        return false;
    }
    let c0 = meta.canonical_id(ds_ids[n_ds - 1]);
    if c0 < 0 {
        out_rows.fill(0);
        return false;
    }
    let mut toks = [0u64; DS41_ENGRAM_NGRAM_SIZE];
    toks[0] = c0 as u64;
    let mut blocked = false;
    let pad = meta.pad_mapped as u64;
    for s in 1..DS41_ENGRAM_NGRAM_SIZE {
        let c = if n_ds > s {
            meta.canonical_id(ds_ids[n_ds - 1 - s])
        } else {
            -1
        };
        if c < 0 {
            blocked = true;
        }
        toks[s] = if blocked { pad } else { c as u64 };
    }

    let mult = &meta.slot0_multipliers;
    let offsets = &meta.slot0_head_offsets;
    let primes = &meta.slot0_head_primes;
    let mut rolling = toks[0].wrapping_mul(mult[0]);
    for o in 1..DS41_ENGRAM_NGRAM_SIZE {
        rolling ^= toks[o].wrapping_mul(mult[o]);
        let col_base = (o - 1) * DS41_ENGRAM_HEADS_PER_NGRAM;
        for h in 0..DS41_ENGRAM_HEADS_PER_NGRAM {
            let col = col_base + h;
            let prime = primes[col];
            let offset = offsets[col];
            let mut rid = if prime > 0 {
                offset.wrapping_add((rolling % (prime as u64)) as u32)
            } else {
                offset
            };
            if shuffled {
                rid = shuffle_in_bucket_splitmix64(rid, offset, prime, shuffle_seed, slot, col);
            }
            out_rows[col] = rid;
        }
    }
    true
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CausalSuffixBridge {
    pub window: usize,
    pub think_bridge_mode: u8,
}

impl Default for CausalSuffixBridge {
    fn default() -> Self {
        Self {
            window: DEFAULT_ENGRAM_WINDOW,
            think_bridge_mode: 0,
        }
    }
}

impl CausalSuffixBridge {
    pub fn new(window: usize, think_bridge_mode: u8) -> Result<Self, String> {
        if window == 0 || window > MAX_ENGRAM_WINDOW {
            return Err(format!(
                "CausalSuffixBridge window={window} must be in 1..={MAX_ENGRAM_WINDOW}"
            ));
        }
        if think_bridge_mode > 2 {
            return Err(format!(
                "CausalSuffixBridge think_bridge_mode={think_bridge_mode} must be in 0..=2"
            ));
        }
        Ok(Self {
            window,
            think_bridge_mode,
        })
    }

    pub fn extract_window_bytes_split<C, D>(
        &self,
        prefix: &[i32],
        tail: &[i32],
        tail_pos: usize,
        vocab_is_control: C,
        mut decode_piece: D,
        out_bytes: &mut Vec<u8>,
    ) -> bool
    where
        C: Fn(i32) -> bool,
        D: FnMut(i32, &mut Vec<u8>),
    {
        out_bytes.clear();
        if tail_pos >= tail.len() {
            return false;
        }
        let cur_tok = tail[tail_pos];
        if is_tekken_control(cur_tok, &vocab_is_control) {
            return false;
        }
        let total_len = prefix.len().saturating_add(tail_pos + 1);
        let token_at = |idx: usize| -> i32 {
            if idx < prefix.len() {
                prefix[idx]
            } else {
                tail[idx - prefix.len()]
            }
        };

        let mut collected = [0i32; MAX_ENGRAM_WINDOW];
        let mut count = 0usize;
        let max_w = self.window.min(MAX_ENGRAM_WINDOW);

        match self.think_bridge_mode {
            0 => {
                let start = total_len.saturating_sub(max_w);
                let mut idx = total_len;
                while idx > start {
                    idx -= 1;
                    let tok = token_at(idx);
                    if is_tekken_control(tok, &vocab_is_control) {
                        break;
                    }
                    collected[count] = tok;
                    count += 1;
                }
            }
            1 => {
                let mut idx = total_len;
                while idx > 0 && count < max_w {
                    idx -= 1;
                    let tok = token_at(idx);
                    if tok == TEKKEN_THINK_OPEN_ID || tok == TEKKEN_THINK_CLOSE_ID {
                        continue;
                    }
                    if is_turn_boundary_token(tok) || is_tekken_control(tok, &vocab_is_control) {
                        break;
                    }
                    collected[count] = tok;
                    count += 1;
                }
            }
            _ => {
                let mut idx = total_len;
                let mut skipping_think = false;
                while idx > 0 && count < max_w {
                    idx -= 1;
                    let tok = token_at(idx);
                    if skipping_think {
                        if tok == TEKKEN_THINK_OPEN_ID {
                            skipping_think = false;
                            continue;
                        }
                        if is_turn_boundary_except_inst_close(tok) {
                            break;
                        }
                        continue;
                    }
                    if tok == TEKKEN_THINK_CLOSE_ID {
                        skipping_think = true;
                        continue;
                    }
                    if tok == TEKKEN_THINK_OPEN_ID || tok == TEKKEN_INST_CLOSE_ID {
                        continue;
                    }
                    if is_turn_boundary_except_inst_close(tok)
                        || is_tekken_control(tok, &vocab_is_control)
                    {
                        break;
                    }
                    collected[count] = tok;
                    count += 1;
                }
            }
        }

        if count == 0 {
            return false;
        }
        let mut i = count;
        while i > 0 {
            i -= 1;
            decode_piece(collected[i], out_bytes);
        }
        !out_bytes.is_empty()
    }

    pub fn extract_window_bytes<C, D>(
        &self,
        history: &[i32],
        pos: usize,
        vocab_is_control: C,
        decode_piece: D,
        out_bytes: &mut Vec<u8>,
    ) -> bool
    where
        C: Fn(i32) -> bool,
        D: FnMut(i32, &mut Vec<u8>),
    {
        self.extract_window_bytes_split(&[], history, pos, vocab_is_control, decode_piece, out_bytes)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bridge_split_to_rows<C, D>(
        &self,
        prefix: &[i32],
        tail: &[i32],
        tail_pos: usize,
        vocab_is_control: C,
        decode_piece: D,
        donor_bpe: &mut DonorBpeTokenizer,
        meta: &EngramGraftMeta,
        shuffled: bool,
        shuffle_seed: u64,
        slot: usize,
        scratch_bytes: &mut Vec<u8>,
        scratch_ds_ids: &mut Vec<i32>,
        out_rows: &mut [u32; DS41_ENGRAM_N_COLS],
    ) -> bool
    where
        C: Fn(i32) -> bool,
        D: FnMut(i32, &mut Vec<u8>),
    {
        scratch_bytes.clear();
        scratch_ds_ids.clear();
        if !self.extract_window_bytes_split(
            prefix,
            tail,
            tail_pos,
            vocab_is_control,
            decode_piece,
            scratch_bytes,
        ) {
            out_rows.fill(0);
            return false;
        }
        donor_bpe.encode_bytes(scratch_bytes, scratch_ds_ids);
        compute_ds41_engram_row_ids(meta, scratch_ds_ids, shuffled, shuffle_seed, slot, out_rows)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bridge_to_rows<C, D>(
        &self,
        history: &[i32],
        pos: usize,
        vocab_is_control: C,
        decode_piece: D,
        donor_bpe: &mut DonorBpeTokenizer,
        meta: &EngramGraftMeta,
        shuffled: bool,
        shuffle_seed: u64,
        slot: usize,
        scratch_bytes: &mut Vec<u8>,
        scratch_ds_ids: &mut Vec<i32>,
        out_rows: &mut [u32; DS41_ENGRAM_N_COLS],
    ) -> bool
    where
        C: Fn(i32) -> bool,
        D: FnMut(i32, &mut Vec<u8>),
    {
        self.bridge_split_to_rows(
            &[],
            history,
            pos,
            vocab_is_control,
            decode_piece,
            donor_bpe,
            meta,
            shuffled,
            shuffle_seed,
            slot,
            scratch_bytes,
            scratch_ds_ids,
            out_rows,
        )
    }
}

#[inline]
pub fn dequant_q8_0_row_scalar(src: &[u8], out: &mut [f32]) {
    let nb = out.len() / DS41_ENGRAM_Q8_0_BLOCK_SIZE;
    debug_assert_eq!(out.len(), nb * DS41_ENGRAM_Q8_0_BLOCK_SIZE);
    debug_assert_eq!(src.len(), nb * DS41_ENGRAM_Q8_0_BLOCK_BYTES);
    for b in 0..nb {
        let boff = b * DS41_ENGRAM_Q8_0_BLOCK_BYTES;
        let d = f16_to_f32(u16::from_le_bytes([src[boff], src[boff + 1]]));
        let qs = &src[boff + 2..boff + DS41_ENGRAM_Q8_0_BLOCK_BYTES];
        let dst = &mut out[b * DS41_ENGRAM_Q8_0_BLOCK_SIZE..(b + 1) * DS41_ENGRAM_Q8_0_BLOCK_SIZE];
        for i in 0..DS41_ENGRAM_Q8_0_BLOCK_SIZE {
            dst[i] = (qs[i] as i8 as f32) * d;
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
// SAFETY: Caller guarantees x86_64 avx512f/bw/vl CPU support and exact block-aligned slice lengths.
unsafe fn dequant_q8_0_row_avx512(src: &[u8], out: &mut [f32]) {
    use core::arch::x86_64::{
        __m128i, _mm512_cvtepi32_ps, _mm512_cvtepi8_epi32, _mm512_mul_ps, _mm512_set1_ps,
        _mm512_storeu_ps, _mm_loadu_si128,
    };
    let nb = out.len() / DS41_ENGRAM_Q8_0_BLOCK_SIZE;
    let src_ptr = src.as_ptr();
    let dst_ptr = out.as_mut_ptr();
    for b in 0..nb {
        let boff = b * DS41_ENGRAM_Q8_0_BLOCK_BYTES;
        // SAFETY: b < nb guarantees boff + 34 <= src.len() and b * 32 + 32 <= out.len().
        unsafe {
            let bptr = src_ptr.add(boff);
            let d_bits = u16::from_le_bytes([*bptr, *bptr.add(1)]);
            let vd = _mm512_set1_ps(f16_to_f32(d_bits));
            let q_lo = _mm_loadu_si128(bptr.add(2) as *const __m128i);
            let q_hi = _mm_loadu_si128(bptr.add(18) as *const __m128i);
            let f_lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_lo)), vd);
            let f_hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_hi)), vd);
            let dptr = dst_ptr.add(b * DS41_ENGRAM_Q8_0_BLOCK_SIZE);
            _mm512_storeu_ps(dptr, f_lo);
            _mm512_storeu_ps(dptr.add(16), f_hi);
        }
    }
}

#[inline]
pub fn dequant_q8_0_row(src: &[u8], out: &mut [f32]) -> Result<(), String> {
    if out.is_empty() || out.len() % DS41_ENGRAM_Q8_0_BLOCK_SIZE != 0 {
        return Err(format!(
            "dequant_q8_0_row out len {} must be non-zero multiple of {DS41_ENGRAM_Q8_0_BLOCK_SIZE}",
            out.len()
        ));
    }
    let expected = (out.len() / DS41_ENGRAM_Q8_0_BLOCK_SIZE) * DS41_ENGRAM_Q8_0_BLOCK_BYTES;
    if src.len() != expected {
        return Err(format!(
            "dequant_q8_0_row src len {} != expected {expected}",
            src.len()
        ));
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
        {
            // SAFETY: CPU features verified above and exact slice lengths validated above.
            unsafe {
                dequant_q8_0_row_avx512(src, out);
            }
            return Ok(());
        }
    }
    dequant_q8_0_row_scalar(src, out);
    Ok(())
}

#[inline]
fn prefetch_engram_row(ptr: *const u8, row_bytes: usize) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    // SAFETY: _mm_prefetch is a non-faulting hint; caller bounds-checks row_id < num_rows.
    unsafe {
        use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        let mut off = 0usize;
        while off < row_bytes {
            _mm_prefetch(ptr.add(off) as *const i8, _MM_HINT_T0);
            off += 64;
        }
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    let _ = (ptr, row_bytes);
}

#[cfg(all(target_os = "linux", not(miri)))]
fn advise_willneed_pages(pages: &mut Vec<usize>) {
    use std::ffi::{c_int, c_void};
    const MADV_WILLNEED: c_int = 3;
    const PAGE_SIZE: usize = 4096;
    extern "C" {
        fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    }
    if pages.is_empty() {
        return;
    }
    pages.sort_unstable();
    pages.dedup();
    let mut run_start = pages[0];
    let mut run_end = run_start.saturating_add(PAGE_SIZE);
    for &p in pages.iter().skip(1) {
        if p == run_end {
            run_end = run_end.saturating_add(PAGE_SIZE);
        } else {
            // SAFETY: run_start..run_end consists of 4KiB-aligned addresses inside live mmap backing.
            unsafe {
                let _ = madvise(run_start as *mut c_void, run_end - run_start, MADV_WILLNEED);
            }
            run_start = p;
            run_end = p.saturating_add(PAGE_SIZE);
        }
    }
    // SAFETY: run_start..run_end consists of 4KiB-aligned addresses inside live mmap backing.
    unsafe {
        let _ = madvise(run_start as *mut c_void, run_end - run_start, MADV_WILLNEED);
    }
}

#[cfg(not(all(target_os = "linux", not(miri))))]
fn advise_willneed_pages(pages: &mut Vec<usize>) {
    pages.clear();
}

enum TableBacking {
    Mmap(MmapFile),
    Owned(Vec<u8>),
}

impl TableBacking {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m.as_bytes(),
            Self::Owned(v) => v.as_slice(),
        }
    }

    #[inline]
    fn is_mmap(&self) -> bool {
        matches!(self, Self::Mmap(_))
    }
}

pub struct Ds41Q8EngramTable {
    backing: TableBacking,
    data_offset: usize,
    num_rows: usize,
    head_dim: usize,
    row_bytes: usize,
    cache_slots: usize,
    cache_shift: u32,
    cache_tags: Vec<u32>,
    cache_vals: Vec<f32>,
    cache_hits: u64,
    cache_misses: u64,
    madvise_pages: Vec<usize>,
}

impl Ds41Q8EngramTable {
    pub fn open(path: &Path, cache_slots: usize) -> Result<Self, String> {
        let hdr = parse_standalone_gguf_header_file(path)?;
        let tinfo = hdr
            .tensors
            .get("per_layer_token_embd.weight")
            .ok_or_else(|| {
                format!(
                    "{}: missing tensor 'per_layer_token_embd.weight'",
                    path.display()
                )
            })?;
        if tinfo.ggml_type != GgmlType::Q8_0 {
            return Err(format!(
                "{}: per_layer_token_embd.weight expected Q8_0, got {:?}",
                path.display(),
                tinfo.ggml_type
            ));
        }
        if tinfo.dims.len() != 2 {
            return Err(format!(
                "{}: per_layer_token_embd.weight expected 2D dims, got {:?}",
                path.display(),
                tinfo.dims
            ));
        }
        let head_dim = usize::try_from(tinfo.dims[0])
            .map_err(|_| "engram head_dim overflow".to_string())?;
        let num_rows = usize::try_from(tinfo.dims[1])
            .map_err(|_| "engram num_rows overflow".to_string())?;
        let expected_nbytes = (head_dim / DS41_ENGRAM_Q8_0_BLOCK_SIZE)
            .checked_mul(DS41_ENGRAM_Q8_0_BLOCK_BYTES)
            .and_then(|rb| rb.checked_mul(num_rows))
            .ok_or_else(|| "engram expected nbytes overflow".to_string())?;
        if head_dim % DS41_ENGRAM_Q8_0_BLOCK_SIZE != 0 || tinfo.nbytes != expected_nbytes {
            return Err(format!(
                "{}: per_layer_token_embd.weight nbytes {} != expected {expected_nbytes}",
                path.display(),
                tinfo.nbytes
            ));
        }
        let mmap = MmapFile::open(path)
            .map_err(|e| format!("failed to mmap engram {}: {e}", path.display()))?;
        if mmap.len() != hdr.file_len {
            return Err(format!(
                "{}: mmap len {} != header file_len {}",
                path.display(),
                mmap.len(),
                hdr.file_len
            ));
        }
        Self::from_backing(
            TableBacking::Mmap(mmap),
            tinfo.file_offset,
            num_rows,
            head_dim,
            cache_slots,
        )
    }

    pub fn from_bytes(
        bytes: Vec<u8>,
        data_offset: usize,
        num_rows: usize,
        cache_slots: usize,
    ) -> Result<Self, String> {
        Self::from_bytes_with_head_dim(
            bytes,
            data_offset,
            num_rows,
            DS41_ENGRAM_HEAD_DIM,
            cache_slots,
        )
    }

    pub fn from_bytes_with_head_dim(
        bytes: Vec<u8>,
        data_offset: usize,
        num_rows: usize,
        head_dim: usize,
        cache_slots: usize,
    ) -> Result<Self, String> {
        Self::from_backing(
            TableBacking::Owned(bytes),
            data_offset,
            num_rows,
            head_dim,
            cache_slots,
        )
    }

    fn from_backing(
        backing: TableBacking,
        data_offset: usize,
        num_rows: usize,
        head_dim: usize,
        cache_slots: usize,
    ) -> Result<Self, String> {
        if head_dim == 0 || head_dim % DS41_ENGRAM_Q8_0_BLOCK_SIZE != 0 {
            return Err(format!(
                "Ds41Q8EngramTable head_dim={head_dim} must be non-zero multiple of {DS41_ENGRAM_Q8_0_BLOCK_SIZE}"
            ));
        }
        if num_rows == 0 || num_rows > (u32::MAX as usize) {
            return Err(format!(
                "Ds41Q8EngramTable num_rows={num_rows} must be in 1..={}",
                u32::MAX
            ));
        }
        if cache_slots != 0 && (!cache_slots.is_power_of_two() || cache_slots > MAX_ENGRAM_CACHE_SLOTS) {
            return Err(format!(
                "Ds41Q8EngramTable cache_slots={cache_slots} must be 0 or power-of-two <= {MAX_ENGRAM_CACHE_SLOTS}"
            ));
        }
        let row_bytes = (head_dim / DS41_ENGRAM_Q8_0_BLOCK_SIZE)
            .checked_mul(DS41_ENGRAM_Q8_0_BLOCK_BYTES)
            .ok_or_else(|| "Ds41Q8EngramTable row_bytes overflow".to_string())?;
        let payload = num_rows
            .checked_mul(row_bytes)
            .ok_or_else(|| "Ds41Q8EngramTable payload overflow".to_string())?;
        let end = data_offset
            .checked_add(payload)
            .ok_or_else(|| "Ds41Q8EngramTable end offset overflow".to_string())?;
        let file_len = backing.as_bytes().len();
        if end > file_len {
            return Err(format!(
                "Ds41Q8EngramTable payload [{data_offset}..{end}) exceeds backing len {file_len}"
            ));
        }
        let cache_shift = if cache_slots > 1 {
            32u32.saturating_sub(cache_slots.trailing_zeros())
        } else {
            0
        };
        let cache_tags = vec![u32::MAX; cache_slots];
        let cache_vals = vec![0.0f32; cache_slots.saturating_mul(head_dim)];
        Ok(Self {
            backing,
            data_offset,
            num_rows,
            head_dim,
            row_bytes,
            cache_slots,
            cache_shift,
            cache_tags,
            cache_vals,
            cache_hits: 0,
            cache_misses: 0,
            madvise_pages: Vec::new(),
        })
    }

    #[inline]
    pub fn data_offset(&self) -> usize {
        self.data_offset
    }

    #[inline]
    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    #[inline]
    pub fn row_dim(&self) -> usize {
        DS41_ENGRAM_N_COLS.saturating_mul(self.head_dim)
    }

    #[inline]
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    #[inline]
    pub fn cache_slots(&self) -> usize {
        self.cache_slots
    }

    #[inline]
    pub fn cache_hits(&self) -> u64 {
        self.cache_hits
    }

    #[inline]
    pub fn cache_misses(&self) -> u64 {
        self.cache_misses
    }

    pub fn clear_cache(&mut self) {
        self.cache_tags.fill(u32::MAX);
    }

    #[inline]
    fn cache_slot_for(&self, rid: u32) -> usize {
        if self.cache_slots <= 1 {
            0
        } else {
            (rid.wrapping_mul(2_654_435_761u32) >> self.cache_shift) as usize
        }
    }

    fn read_row_into(&mut self, rid: u32, dst: &mut [f32]) -> Result<(), String> {
        let r = rid as usize;
        if r >= self.num_rows {
            return Err(format!(
                "Ds41Q8EngramTable row_id {rid} >= num_rows {}",
                self.num_rows
            ));
        }
        if self.cache_slots > 0 {
            let slot = self.cache_slot_for(rid);
            let off = slot * self.head_dim;
            if self.cache_tags[slot] == rid {
                self.cache_hits = self.cache_hits.saturating_add(1);
                dst.copy_from_slice(&self.cache_vals[off..off + self.head_dim]);
                return Ok(());
            }
            self.cache_misses = self.cache_misses.saturating_add(1);
            let raw_off = self.data_offset + r * self.row_bytes;
            let bytes = self.backing.as_bytes();
            let raw_row = &bytes[raw_off..raw_off + self.row_bytes];
            let slot_vals = &mut self.cache_vals[off..off + self.head_dim];
            dequant_q8_0_row(raw_row, slot_vals)?;
            self.cache_tags[slot] = rid;
            dst.copy_from_slice(slot_vals);
            Ok(())
        } else {
            self.cache_misses = self.cache_misses.saturating_add(1);
            let raw_off = self.data_offset + r * self.row_bytes;
            let bytes = self.backing.as_bytes();
            dequant_q8_0_row(&bytes[raw_off..raw_off + self.row_bytes], dst)
        }
    }

    pub fn gather_row(
        &mut self,
        row_ids: &[u32; DS41_ENGRAM_N_COLS],
        out: &mut [f32],
    ) -> Result<(), String> {
        let row_dim = self.row_dim();
        if out.len() != row_dim {
            return Err(format!(
                "Ds41Q8EngramTable::gather_row out len {} != expected {row_dim}",
                out.len()
            ));
        }
        for &rid in row_ids {
            if (rid as usize) >= self.num_rows {
                return Err(format!(
                    "Ds41Q8EngramTable::gather_row row_id {rid} >= num_rows {}",
                    self.num_rows
                ));
            }
        }
        let base_ptr = self.backing.as_bytes().as_ptr();
        for &rid in row_ids {
            let is_hit = self.cache_slots > 0 && self.cache_tags[self.cache_slot_for(rid)] == rid;
            if !is_hit {
                let raw_off = self.data_offset + (rid as usize) * self.row_bytes;
                // SAFETY: rid < num_rows and data_offset + num_rows * row_bytes <= backing.len().
                let rptr = unsafe { base_ptr.add(raw_off) };
                prefetch_engram_row(rptr, self.row_bytes);
            }
        }
        for (c, &rid) in row_ids.iter().enumerate() {
            let dst = &mut out[c * self.head_dim..(c + 1) * self.head_dim];
            self.read_row_into(rid, dst)?;
        }
        Ok(())
    }

    pub fn gather_batch_rows(
        &mut self,
        rows: &[[u32; DS41_ENGRAM_N_COLS]],
        keep: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        let nt = rows.len();
        if keep.len() != nt {
            return Err(format!(
                "Ds41Q8EngramTable::gather_batch_rows keep len {} != nt {nt}",
                keep.len()
            ));
        }
        let row_dim = self.row_dim();
        let expected_out = nt
            .checked_mul(row_dim)
            .ok_or_else(|| "Ds41Q8EngramTable::gather_batch_rows out size overflow".to_string())?;
        if out.len() != expected_out {
            return Err(format!(
                "Ds41Q8EngramTable::gather_batch_rows out len {} != expected {expected_out}",
                out.len()
            ));
        }
        if nt == 0 {
            return Ok(());
        }
        if nt == 1 {
            if keep[0] == 0.0 {
                out.fill(0.0);
                return Ok(());
            }
            return self.gather_row(&rows[0], out);
        }

        if self.backing.is_mmap() {
            let base_addr = self.backing.as_bytes().as_ptr() as usize;
            const PAGE_MASK: usize = !(4096usize - 1);
            self.madvise_pages.clear();
            for (t, rids) in rows.iter().enumerate() {
                if keep[t] == 0.0 {
                    continue;
                }
                for &rid in rids {
                    let r = rid as usize;
                    if r >= self.num_rows {
                        return Err(format!(
                            "Ds41Q8EngramTable::gather_batch_rows row_id {rid} >= num_rows {}",
                            self.num_rows
                        ));
                    }
                    let is_hit =
                        self.cache_slots > 0 && self.cache_tags[self.cache_slot_for(rid)] == rid;
                    if !is_hit {
                        let start_addr = base_addr + self.data_offset + r * self.row_bytes;
                        let end_addr = start_addr + self.row_bytes - 1;
                        let p0 = start_addr & PAGE_MASK;
                        let p1 = end_addr & PAGE_MASK;
                        self.madvise_pages.push(p0);
                        if p1 != p0 {
                            self.madvise_pages.push(p1);
                        }
                    }
                }
            }
            advise_willneed_pages(&mut self.madvise_pages);
        }

        for (t, rids) in rows.iter().enumerate() {
            let row_out = &mut out[t * row_dim..(t + 1) * row_dim];
            if keep[t] == 0.0 {
                row_out.fill(0.0);
                continue;
            }
            for (c, &rid) in rids.iter().enumerate() {
                let dst = &mut row_out[c * self.head_dim..(c + 1) * self.head_dim];
                self.read_row_into(rid, dst)?;
            }
        }
        Ok(())
    }
}

pub fn quantize_f16_rows_to_q8_0(
    f16_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<u8>, String> {
    if rows == 0 || cols == 0 || cols % DS41_ENGRAM_Q8_0_BLOCK_SIZE != 0 {
        return Err(format!(
            "quantize_f16_rows_to_q8_0 invalid dims rows={rows} cols={cols}"
        ));
    }
    let expected_in = rows
        .checked_mul(cols)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| "quantize_f16_rows_to_q8_0 input size overflow".to_string())?;
    if f16_bytes.len() != expected_in {
        return Err(format!(
            "quantize_f16_rows_to_q8_0 input len {} != expected {expected_in}",
            f16_bytes.len()
        ));
    }
    let nb = cols / DS41_ENGRAM_Q8_0_BLOCK_SIZE;
    let out_bytes = rows
        .checked_mul(nb)
        .and_then(|v| v.checked_mul(DS41_ENGRAM_Q8_0_BLOCK_BYTES))
        .ok_or_else(|| "quantize_f16_rows_to_q8_0 output size overflow".to_string())?;
    let mut out = vec![0u8; out_bytes];
    let mut vals = [0.0f32; DS41_ENGRAM_Q8_0_BLOCK_SIZE];
    for r in 0..rows {
        let row_in = r * cols * 2;
        let row_out = r * nb * DS41_ENGRAM_Q8_0_BLOCK_BYTES;
        for b in 0..nb {
            let blk_in = row_in + b * DS41_ENGRAM_Q8_0_BLOCK_SIZE * 2;
            let mut amax = 0.0f32;
            for i in 0..DS41_ENGRAM_Q8_0_BLOCK_SIZE {
                let off = blk_in + i * 2;
                let v = f16_to_f32(u16::from_le_bytes([f16_bytes[off], f16_bytes[off + 1]]));
                let fv = if v.is_finite() { v } else { 0.0f32 };
                vals[i] = fv;
                let av = fv.abs();
                if av > amax {
                    amax = av;
                }
            }
            let d = amax / 127.0f32;
            let id = if d != 0.0f32 { 1.0f32 / d } else { 0.0f32 };
            let blk_out = row_out + b * DS41_ENGRAM_Q8_0_BLOCK_BYTES;
            let d_f16 = f32_to_f16(d).to_le_bytes();
            out[blk_out] = d_f16[0];
            out[blk_out + 1] = d_f16[1];
            for i in 0..DS41_ENGRAM_Q8_0_BLOCK_SIZE {
                let q = (vals[i] * id).round().clamp(-127.0f32, 127.0f32) as i8;
                out[blk_out + 2 + i] = q as u8;
            }
        }
    }
    Ok(out)
}

pub fn matvec_f16_rows_f32(
    f16_bytes: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    let expected_in = rows
        .checked_mul(cols)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| "matvec_f16_rows_f32 size overflow".to_string())?;
    if f16_bytes.len() != expected_in || x.len() != cols || out.len() != rows {
        return Err("matvec_f16_rows_f32 dimension mismatch".to_string());
    }
    for r in 0..rows {
        let base = r * cols * 2;
        let mut acc = 0.0f64;
        for c in 0..cols {
            let off = base + c * 2;
            let w = f16_to_f32(u16::from_le_bytes([f16_bytes[off], f16_bytes[off + 1]]));
            acc += (w as f64) * (x[c] as f64);
        }
        out[r] = acc as f32;
    }
    Ok(())
}

pub fn matvec_q8_0_rows_f32(
    q8_bytes: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if rows == 0 || cols == 0 || cols % DS41_ENGRAM_Q8_0_BLOCK_SIZE != 0 {
        return Err(format!("matvec_q8_0_rows_f32 invalid dims rows={rows} cols={cols}"));
    }
    let nb = cols / DS41_ENGRAM_Q8_0_BLOCK_SIZE;
    let row_bytes = nb * DS41_ENGRAM_Q8_0_BLOCK_BYTES;
    let expected = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| "matvec_q8_0_rows_f32 byte size overflow".to_string())?;
    if q8_bytes.len() != expected || x.len() != cols || out.len() != rows {
        return Err("matvec_q8_0_rows_f32 dimension mismatch".to_string());
    }
    for r in 0..rows {
        let rbase = r * row_bytes;
        let mut acc = 0.0f64;
        for b in 0..nb {
            let boff = rbase + b * DS41_ENGRAM_Q8_0_BLOCK_BYTES;
            let d = f16_to_f32(u16::from_le_bytes([q8_bytes[boff], q8_bytes[boff + 1]])) as f64;
            let qs = &q8_bytes[boff + 2..boff + DS41_ENGRAM_Q8_0_BLOCK_BYTES];
            let xb = &x[b * DS41_ENGRAM_Q8_0_BLOCK_SIZE..(b + 1) * DS41_ENGRAM_Q8_0_BLOCK_SIZE];
            let mut bsum = 0.0f64;
            for i in 0..DS41_ENGRAM_Q8_0_BLOCK_SIZE {
                bsum += (qs[i] as i8 as f64) * (xb[i] as f64);
            }
            acc += d * bsum;
        }
        out[r] = acc as f32;
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct NemoSandAdapterWeights {
    pub hidden_dim: usize,
    pub row_dim: usize,
    pub n_streams: usize,
    pub shared_key: bool,
    pub only_stream: Option<usize>,
    pub kv_rows: usize,
    pub w_kv_q8_0: Vec<u8>,
    pub w_gate_f32: Vec<f32>,
    pub adapter_hash_u64: u64,
}

impl NemoSandAdapterWeights {
    pub fn load_from_dir(
        dir: &Path,
        hidden_dim: usize,
        row_dim: usize,
        n_streams: usize,
        smask: &[f32],
    ) -> Result<Self, String> {
        let kv_path = dir.join(ADAPTER_KV_F16_FILENAME);
        let gate_path = dir.join(ADAPTER_GATE_F32_FILENAME);
        let kv_bytes = std::fs::read(&kv_path)
            .map_err(|e| format!("failed to read {}: {e}", kv_path.display()))?;
        let gate_bytes = std::fs::read(&gate_path)
            .map_err(|e| format!("failed to read {}: {e}", gate_path.display()))?;
        Self::from_raw_slices(&kv_bytes, &gate_bytes, hidden_dim, row_dim, n_streams, smask)
    }

    pub fn from_raw_slices(
        kv_f16_bytes: &[u8],
        gate_f32_bytes: &[u8],
        hidden_dim: usize,
        row_dim: usize,
        n_streams: usize,
        smask: &[f32],
    ) -> Result<Self, String> {
        if hidden_dim == 0 || n_streams == 0 || row_dim == 0 || row_dim % DS41_ENGRAM_Q8_0_BLOCK_SIZE != 0 {
            return Err(format!(
                "NemoSandAdapterWeights invalid dims hidden_dim={hidden_dim} row_dim={row_dim} n_streams={n_streams}"
            ));
        }
        if smask.len() != n_streams {
            return Err(format!(
                "NemoSandAdapterWeights smask len {} != n_streams {n_streams}",
                smask.len()
            ));
        }
        let block_bytes = hidden_dim
            .checked_mul(row_dim)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| "NemoSandAdapterWeights block byte size overflow".to_string())?;
        let expected_kv = (n_streams + 1)
            .checked_mul(block_bytes)
            .ok_or_else(|| "NemoSandAdapterWeights kv byte size overflow".to_string())?;
        if kv_f16_bytes.len() != expected_kv {
            return Err(format!(
                "NemoSandAdapterWeights kv_f16 len {} != expected {expected_kv}",
                kv_f16_bytes.len()
            ));
        }
        let gate_elems = n_streams
            .checked_mul(hidden_dim)
            .ok_or_else(|| "NemoSandAdapterWeights gate elems overflow".to_string())?;
        let expected_gate = gate_elems
            .checked_mul(4)
            .ok_or_else(|| "NemoSandAdapterWeights gate byte size overflow".to_string())?;
        if gate_f32_bytes.len() != expected_gate {
            return Err(format!(
                "NemoSandAdapterWeights gate_f32 len {} != expected {expected_gate}",
                gate_f32_bytes.len()
            ));
        }
        let mut w_gate_f32 = Vec::with_capacity(gate_elems);
        for (idx, c) in gate_f32_bytes.chunks_exact(4).enumerate() {
            let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            if !v.is_finite() {
                return Err(format!("NemoSandAdapterWeights gate_f32[{idx}] is non-finite"));
            }
            w_gate_f32.push(v);
        }

        let block_slice = |b: usize| -> &[u8] { &kv_f16_bytes[b * block_bytes..(b + 1) * block_bytes] };
        let key0 = block_slice(0);
        let all_keys_identical = (1..n_streams).all(|s| block_slice(s) == key0);
        let active_streams: Vec<usize> = smask
            .iter()
            .enumerate()
            .filter_map(|(s, &m)| if m != 0.0 { Some(s) } else { None })
            .collect();

        let (shared_key, only_stream, kv_rows, w_kv_q8_0) = if all_keys_identical {
            let mut packed = Vec::with_capacity(block_bytes * 2);
            packed.extend_from_slice(block_slice(n_streams - 1));
            packed.extend_from_slice(block_slice(n_streams));
            let q8 = quantize_f16_rows_to_q8_0(&packed, 2 * hidden_dim, row_dim)?;
            (true, None, 2 * hidden_dim, q8)
        } else if active_streams.len() == 1 {
            let s_act = active_streams[0];
            let mut packed = Vec::with_capacity(block_bytes * 2);
            packed.extend_from_slice(block_slice(s_act));
            packed.extend_from_slice(block_slice(n_streams));
            let q8 = quantize_f16_rows_to_q8_0(&packed, 2 * hidden_dim, row_dim)?;
            (true, Some(s_act), 2 * hidden_dim, q8)
        } else {
            let q8 = quantize_f16_rows_to_q8_0(kv_f16_bytes, (n_streams + 1) * hidden_dim, row_dim)?;
            (false, None, (n_streams + 1) * hidden_dim, q8)
        };

        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fnv1a_update(&mut h, b"TI_NEMOSAND_ADAPTER_V1");
        fnv1a_update(&mut h, &(hidden_dim as u64).to_le_bytes());
        fnv1a_update(&mut h, &(row_dim as u64).to_le_bytes());
        fnv1a_update(&mut h, &(n_streams as u64).to_le_bytes());
        fnv1a_update(&mut h, &[u8::from(shared_key)]);
        fnv1a_update(
            &mut h,
            &(only_stream.map_or(u64::MAX, |s| s as u64)).to_le_bytes(),
        );
        fnv1a_update(&mut h, &w_kv_q8_0);
        for &g in &w_gate_f32 {
            let norm = if g == 0.0 { 0.0f32 } else { g };
            fnv1a_update(&mut h, &norm.to_bits().to_le_bytes());
        }
        let adapter_hash_u64 = splitmix64_nonzero(h);

        Ok(Self {
            hidden_dim,
            row_dim,
            n_streams,
            shared_key,
            only_stream,
            kv_rows,
            w_kv_q8_0,
            w_gate_f32,
            adapter_hash_u64,
        })
    }

    pub fn validate_smask(&self, smask: &[f32]) -> Result<(), String> {
        if smask.len() != self.n_streams {
            return Err(format!(
                "NemoSandAdapterWeights smask len {} != n_streams {}",
                smask.len(),
                self.n_streams
            ));
        }
        for (idx, &v) in smask.iter().enumerate() {
            if !v.is_finite() {
                return Err(format!("NemoSandAdapterWeights smask[{idx}] is non-finite"));
            }
            if let Some(s_act) = self.only_stream {
                if idx != s_act && v != 0.0 {
                    return Err(format!(
                        "NemoSandAdapterWeights pruned to stream {s_act} cannot activate stream {idx}"
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn matvec_kv_q8_0_f32(&self, engram_row: &[f32], out_kv: &mut [f32]) -> Result<(), String> {
        matvec_q8_0_rows_f32(
            &self.w_kv_q8_0,
            self.kv_rows,
            self.row_dim,
            engram_row,
            out_kv,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eval_layer1_cpu_f32(
        &self,
        streams: &mut [f32],
        engram_row: &[f32],
        smask: &[f32],
        keep: f32,
        alpha: f32,
        rms_eps: f32,
        tau: f32,
        smooth_temp: f32,
    ) -> Result<(), String> {
        if alpha == 0.0 || keep == 0.0 {
            return Ok(());
        }
        self.validate_smask(smask)?;
        let mut kv_out = vec![0.0f32; self.kv_rows];
        self.matvec_kv_q8_0_f32(engram_row, &mut kv_out)?;
        apply_engram_gate_inject_f32(
            streams,
            &kv_out,
            &self.w_gate_f32,
            smask,
            keep,
            alpha,
            self.hidden_dim,
            self.n_streams,
            self.shared_key,
            rms_eps,
            tau,
            smooth_temp,
        )
    }
}

#[inline]
pub fn engram_signed_sqrt_sigmoid_f32(dot: f32) -> f32 {
    let mag = dot.abs().max(1e-6f32).sqrt();
    let smag = if dot < 0.0 { -mag } else { mag };
    1.0f32 / (1.0f32 + (-smag).exp())
}

#[inline]
pub fn engram_signed_sqrt_sigmoid_f64(dot: f64) -> f64 {
    let mag = dot.abs().max(1e-6f64).sqrt();
    let smag = if dot < 0.0 { -mag } else { mag };
    1.0f64 / (1.0f64 + (-smag).exp())
}

#[inline]
pub fn engram_signed_sqrt_gate_f32(dot: f32, tau: f32, smooth_temp: f32) -> f32 {
    let g_sig = engram_signed_sqrt_sigmoid_f32(dot);
    if smooth_temp > 0.0 {
        let z = (g_sig - tau) / smooth_temp;
        let sig = 1.0f32 / (1.0f32 + (-z).exp());
        let ind = (1.03019738f32 * sig - 0.03019738f32).clamp(0.0, 1.0);
        (g_sig * ind).clamp(0.0, 1.0)
    } else {
        (g_sig - tau).clamp(0.0, 1.0)
    }
}

#[inline]
pub fn engram_signed_sqrt_gate_f64(dot: f64, tau: f64, smooth_temp: f64) -> f64 {
    let g_sig = engram_signed_sqrt_sigmoid_f64(dot);
    if smooth_temp > 0.0 {
        let z = (g_sig - tau) / smooth_temp;
        let sig = 1.0f64 / (1.0f64 + (-z).exp());
        let ind = (1.03019738f64 * sig - 0.03019738f64).clamp(0.0, 1.0);
        (g_sig * ind).clamp(0.0, 1.0)
    } else {
        (g_sig - tau).clamp(0.0, 1.0)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn apply_engram_gate_inject_f32(
    streams: &mut [f32],
    kv_out: &[f32],
    w_gate: &[f32],
    smask: &[f32],
    keep: f32,
    alpha: f32,
    hidden_dim: usize,
    n_streams: usize,
    shared_key: bool,
    rms_eps: f32,
    tau: f32,
    smooth_temp: f32,
) -> Result<(), String> {
    if hidden_dim == 0 || n_streams == 0 {
        return Err("apply_engram_gate_inject_f32 invalid dims".to_string());
    }
    let expected_streams = n_streams
        .checked_mul(hidden_dim)
        .ok_or_else(|| "apply_engram_gate_inject_f32 streams overflow".to_string())?;
    let kv_blocks = if shared_key { 2 } else { n_streams + 1 };
    let expected_kv = kv_blocks
        .checked_mul(hidden_dim)
        .ok_or_else(|| "apply_engram_gate_inject_f32 kv overflow".to_string())?;
    if streams.len() != expected_streams
        || kv_out.len() != expected_kv
        || w_gate.len() != expected_streams
        || smask.len() != n_streams
    {
        return Err("apply_engram_gate_inject_f32 slice length mismatch".to_string());
    }
    if alpha == 0.0 || keep == 0.0 {
        return Ok(());
    }
    let val_off = (if shared_key { 1 } else { n_streams }) * hidden_dim;
    let val = &kv_out[val_off..val_off + hidden_dim];
    let inv_sqrt_d = 1.0f32 / (hidden_dim as f32).sqrt();

    for s in 0..n_streams {
        let sm = smask[s];
        if sm == 0.0 {
            continue;
        }
        let x_s = &mut streams[s * hidden_dim..(s + 1) * hidden_dim];
        let k_off = if shared_key { 0 } else { s * hidden_dim };
        let k_s = &kv_out[k_off..k_off + hidden_dim];
        let g_s = &w_gate[s * hidden_dim..(s + 1) * hidden_dim];

        let mut tot_x = 0.0f32;
        let mut tot_k = 0.0f32;
        let mut tot_dot = 0.0f32;
        for i in 0..hidden_dim {
            let xi = x_s[i];
            let ki = k_s[i];
            tot_x += xi * xi;
            tot_k += ki * ki;
            tot_dot += xi * ki * g_s[i];
        }
        let inv_x = 1.0f32 / ((tot_x / (hidden_dim as f32)) + rms_eps).sqrt();
        let inv_k = 1.0f32 / ((tot_k / (hidden_dim as f32)) + rms_eps).sqrt();
        let dot = tot_dot * inv_x * inv_k * inv_sqrt_d;
        let g_eff = engram_signed_sqrt_gate_f32(dot, tau, smooth_temp);
        let scale = g_eff * sm * keep * alpha;
        if scale != 0.0 {
            for i in 0..hidden_dim {
                x_s[i] = scale.mul_add(val[i], x_s[i]);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn apply_engram_gate_inject_f64(
    streams: &mut [f64],
    kv_out: &[f64],
    w_gate: &[f64],
    smask: &[f64],
    keep: f64,
    alpha: f64,
    hidden_dim: usize,
    n_streams: usize,
    shared_key: bool,
    rms_eps: f64,
    tau: f64,
    smooth_temp: f64,
) -> Result<(), String> {
    if hidden_dim == 0 || n_streams == 0 {
        return Err("apply_engram_gate_inject_f64 invalid dims".to_string());
    }
    let expected_streams = n_streams
        .checked_mul(hidden_dim)
        .ok_or_else(|| "apply_engram_gate_inject_f64 streams overflow".to_string())?;
    let kv_blocks = if shared_key { 2 } else { n_streams + 1 };
    let expected_kv = kv_blocks
        .checked_mul(hidden_dim)
        .ok_or_else(|| "apply_engram_gate_inject_f64 kv overflow".to_string())?;
    if streams.len() != expected_streams
        || kv_out.len() != expected_kv
        || w_gate.len() != expected_streams
        || smask.len() != n_streams
    {
        return Err("apply_engram_gate_inject_f64 slice length mismatch".to_string());
    }
    if alpha == 0.0 || keep == 0.0 {
        return Ok(());
    }
    let val_off = (if shared_key { 1 } else { n_streams }) * hidden_dim;
    let val = &kv_out[val_off..val_off + hidden_dim];
    let inv_sqrt_d = 1.0f64 / (hidden_dim as f64).sqrt();

    for s in 0..n_streams {
        let sm = smask[s];
        if sm == 0.0 {
            continue;
        }
        let x_s = &mut streams[s * hidden_dim..(s + 1) * hidden_dim];
        let k_off = if shared_key { 0 } else { s * hidden_dim };
        let k_s = &kv_out[k_off..k_off + hidden_dim];
        let g_s = &w_gate[s * hidden_dim..(s + 1) * hidden_dim];

        let mut tot_x = 0.0f64;
        let mut tot_k = 0.0f64;
        let mut tot_dot = 0.0f64;
        for i in 0..hidden_dim {
            let xi = x_s[i];
            let ki = k_s[i];
            tot_x += xi * xi;
            tot_k += ki * ki;
            tot_dot += xi * ki * g_s[i];
        }
        let inv_x = 1.0f64 / ((tot_x / (hidden_dim as f64)) + rms_eps).sqrt();
        let inv_k = 1.0f64 / ((tot_k / (hidden_dim as f64)) + rms_eps).sqrt();
        let dot = tot_dot * inv_x * inv_k * inv_sqrt_d;
        let g_eff = engram_signed_sqrt_gate_f64(dot, tau, smooth_temp);
        let scale = g_eff * sm * keep * alpha;
        if scale != 0.0 {
            for i in 0..hidden_dim {
                x_s[i] += scale * val[i];
            }
        }
    }
    Ok(())
}
