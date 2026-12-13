use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

use crate::gguf::{
    parse_mountinfo_is_dax, path_is_fsdax, ShardBacking, DEFAULT_NO_MMAP_LIMIT_BYTES,
};
use crate::json::{parse_json, JVal};
use crate::MmapFile;

pub const MAX_SAFETENSORS_HEADER_BYTES: usize = 100 * 1024 * 1024;
pub const MAX_SAFETENSORS_SHARDS: usize = 4096;
pub const MAX_SAFETENSORS_DIMS: usize = 16;
pub const SAFETENSORS_DATA_ALIGNMENT: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SafetensorsDtype {
    F32,
    F16,
    BF16,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F8E4M3,
}

impl SafetensorsDtype {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "I8" => Ok(Self::I8),
            "U8" => Ok(Self::U8),
            "I16" => Ok(Self::I16),
            "U16" => Ok(Self::U16),
            "I32" => Ok(Self::I32),
            "U32" => Ok(Self::U32),
            "I64" => Ok(Self::I64),
            "U64" => Ok(Self::U64),
            "F8_E4M3" | "F8E4M3" => Ok(Self::F8E4M3),
            other => Err(format!("unsupported safetensors dtype {other:?}")),
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::I8 => "I8",
            Self::U8 => "U8",
            Self::I16 => "I16",
            Self::U16 => "U16",
            Self::I32 => "I32",
            Self::U32 => "U32",
            Self::I64 => "I64",
            Self::U64 => "U64",
            Self::F8E4M3 => "F8_E4M3",
        }
    }

    #[inline]
    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::I8 | Self::U8 | Self::F8E4M3 => 1,
            Self::F16 | Self::BF16 | Self::I16 | Self::U16 => 2,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::I64 | Self::U64 => 8,
        }
    }

    #[inline]
    pub fn nbytes(self, nelems: usize) -> Result<usize, String> {
        nelems
            .checked_mul(self.elem_bytes())
            .ok_or_else(|| format!("{self:?} nbytes overflow for nelems={nelems}"))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafetensorsTensorHeader {
    pub name: String,
    pub dtype: SafetensorsDtype,
    pub shape: Vec<u64>,
    pub data_start: usize,
    pub nbytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafetensorsTensorInfo {
    pub name: String,
    pub dtype: SafetensorsDtype,
    pub shape: Vec<u64>,
    pub shard_idx: usize,
    pub data_start: usize,
    pub file_offset: usize,
    pub nbytes: usize,
}

impl SafetensorsTensorInfo {
    #[inline]
    pub fn nelems(&self) -> Option<u64> {
        self.shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
    }

    #[inline]
    pub fn data_end(&self) -> Option<usize> {
        self.data_start.checked_add(self.nbytes)
    }
}

pub struct SafetensorsShard {
    pub path: PathBuf,
    pub canonical_path: PathBuf,
    pub file: File,
    pub file_len: usize,
    pub backing: ShardBacking,
    pub header_len: usize,
    pub data_start: usize,
    pub metadata: BTreeMap<String, String>,
    pub tensor_count: usize,
}

impl SafetensorsShard {
    #[inline]
    pub fn is_dax(&self) -> bool {
        self.backing.is_dax()
    }

    #[inline]
    pub fn mmap(&self) -> Option<&MmapFile> {
        self.backing.as_mmap()
    }
}

pub struct SafetensorsModel {
    pub shards: Vec<SafetensorsShard>,
    pub metadata: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, SafetensorsTensorInfo>,
    pub tensor_order: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct SafetensorsWriteEntry<'a> {
    pub name: &'a str,
    pub dtype: SafetensorsDtype,
    pub shape: &'a [u64],
    pub data: &'a [u8],
}

#[inline]
fn align_up_checked(pos: usize, align: usize) -> Result<usize, String> {
    if align <= 1 {
        return Ok(pos);
    }
    let rem = pos % align;
    if rem == 0 {
        Ok(pos)
    } else {
        pos.checked_add(align - rem)
            .ok_or_else(|| "safetensors alignment overflow".to_string())
    }
}

fn validate_rel_shard_path(rel_name: &str) -> io::Result<&Path> {
    if rel_name.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "empty safetensors shard filename",
        ));
    }
    let p = Path::new(rel_name);
    for comp in p.components() {
        match comp {
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unsafe safetensors shard path {rel_name:?}"),
                ));
            }
            Component::CurDir | Component::Normal(_) => {}
        }
    }
    Ok(p)
}

pub fn resolve_shard_path(
    base_dir: &Path,
    extra_dirs: &[PathBuf],
    rel_name: &str,
) -> io::Result<PathBuf> {
    let rel = validate_rel_shard_path(rel_name)?;
    let primary = base_dir.join(rel);
    if primary.exists() {
        return Ok(primary);
    }
    for dir in extra_dirs {
        let cand = dir.join(rel);
        if cand.exists() {
            return Ok(cand);
        }
        if let Some(fname) = rel.file_name() {
            let flat = dir.join(fname);
            if flat.exists() {
                return Ok(flat);
            }
        }
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!(
            "safetensors shard {rel_name:?} not found under {} or {} extra dirs",
            base_dir.display(),
            extra_dirs.len()
        ),
    ))
}

pub fn classify_shard_dax_paths(mountinfo: &str, canonical_paths: &[PathBuf]) -> Vec<bool> {
    canonical_paths
        .iter()
        .map(|p| parse_mountinfo_is_dax(mountinfo, p))
        .collect()
}

pub fn parse_safetensors_index_json(
    bytes: &[u8],
) -> Result<(BTreeMap<String, String>, Vec<String>), String> {
    let root = parse_json(bytes, true)?;
    let wm_val = root.req("weight_map")?;
    let JVal::Obj(wm_obj) = wm_val else {
        return Err("safetensors index json: 'weight_map' must be an object".to_string());
    };
    let mut weight_map = BTreeMap::new();
    let mut unique_shards = BTreeSet::new();
    for (tensor_name, shard_val) in wm_obj {
        let shard_name = shard_val.as_str()?.to_string();
        if shard_name.is_empty() {
            return Err(format!(
                "safetensors index json: empty shard filename for tensor {tensor_name:?}"
            ));
        }
        unique_shards.insert(shard_name.clone());
        weight_map.insert(tensor_name.clone(), shard_name);
    }
    if unique_shards.len() > MAX_SAFETENSORS_SHARDS {
        return Err(format!(
            "safetensors shard count {} exceeds limit {MAX_SAFETENSORS_SHARDS}",
            unique_shards.len()
        ));
    }
    let shards: Vec<String> = unique_shards.into_iter().collect();
    Ok((weight_map, shards))
}

pub fn parse_safetensors_header_bytes(
    buf: &[u8],
    file_len: usize,
) -> io::Result<(usize, usize, BTreeMap<String, String>, Vec<SafetensorsTensorHeader>)> {
    if buf.len() < 8 || file_len < 8 {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "safetensors file shorter than 8-byte header length",
        ));
    }
    let hdr_len_u64 = u64::from_le_bytes([
        buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
    ]);
    let header_len = usize::try_from(hdr_len_u64).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "safetensors header length overflows usize",
        )
    })?;
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid safetensors header length {header_len}"),
        ));
    }
    let data_start = 8usize.checked_add(header_len).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, "safetensors data_start overflow")
    })?;
    if data_start > file_len {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!("safetensors header end {data_start} exceeds file len {file_len}"),
        ));
    }
    if data_start > buf.len() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!("buffer len {} shorter than header end {data_start}", buf.len()),
        ));
    }
    let hdr_bytes = &buf[8..data_start];
    let root = parse_json(hdr_bytes, true)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let JVal::Obj(obj) = root else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "safetensors header JSON must be an object",
        ));
    };

    let mut metadata = BTreeMap::new();
    let mut tensors = Vec::with_capacity(obj.len());
    let payload_len = file_len - data_start;

    for (key, val) in obj {
        if key == "__metadata__" {
            let JVal::Obj(meta_obj) = val else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "safetensors __metadata__ must be an object",
                ));
            };
            for (mk, mv) in meta_obj {
                let s = match mv {
                    JVal::Str(v) => v,
                    JVal::Int(v) => v.to_string(),
                    JVal::Float(v) => v.to_string(),
                    JVal::Bool(v) => v.to_string(),
                    JVal::Null => "null".to_string(),
                    JVal::Arr(_) | JVal::Obj(_) => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("safetensors __metadata__[{mk:?}] must be a scalar value"),
                        ));
                    }
                };
                metadata.insert(mk, s);
            }
            continue;
        }

        let dtype_str = val
            .req("dtype")
            .and_then(JVal::as_str)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("{key}: {e}")))?;
        let dtype = SafetensorsDtype::parse(dtype_str)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("{key}: {e}")))?;

        let shape_arr = val
            .req("shape")
            .and_then(JVal::as_arr)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("{key}: {e}")))?;
        if shape_arr.len() > MAX_SAFETENSORS_DIMS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "tensor {key} has {} dims > max {MAX_SAFETENSORS_DIMS}",
                    shape_arr.len()
                ),
            ));
        }
        let mut shape = Vec::with_capacity(shape_arr.len());
        let mut nelems = 1usize;
        for d in shape_arr {
            let dim_u64 = d
                .as_u64()
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("{key}: {e}")))?;
            let dim_usize = usize::try_from(dim_u64).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, format!("{key}: dim overflow"))
            })?;
            nelems = nelems.checked_mul(dim_usize).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, format!("{key}: nelems overflow"))
            })?;
            shape.push(dim_u64);
        }

        let off_arr = val
            .req("data_offsets")
            .and_then(JVal::as_arr)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("{key}: {e}")))?;
        if off_arr.len() != 2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{key}: data_offsets must have length 2"),
            ));
        }
        let begin = usize::try_from(
            off_arr[0]
                .as_u64()
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("{key}: {e}")))?,
        )
        .map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, format!("{key}: offset begin overflow"))
        })?;
        let end = usize::try_from(
            off_arr[1]
                .as_u64()
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("{key}: {e}")))?,
        )
        .map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, format!("{key}: offset end overflow"))
        })?;
        if begin > end {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{key}: data_offsets begin {begin} > end {end}"),
            ));
        }
        if end > payload_len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("{key}: data_offsets end {end} exceeds payload len {payload_len}"),
            ));
        }
        let nbytes = end - begin;
        let expected_nbytes = dtype
            .nbytes(nelems)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("{key}: {e}")))?;
        if nbytes != expected_nbytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "{key}: data_offsets span {nbytes} != expected {expected_nbytes} ({dtype:?} x {nelems})"
                ),
            ));
        }

        tensors.push(SafetensorsTensorHeader {
            name: key,
            dtype,
            shape,
            data_start: begin,
            nbytes,
        });
    }

    Ok((header_len, data_start, metadata, tensors))
}

fn discover_shard_paths(path: &Path, extra_dirs: &[PathBuf]) -> io::Result<Vec<PathBuf>> {
    if path.is_dir() {
        let index_path = path.join("model.safetensors.index.json");
        if index_path.is_file() {
            return discover_shard_paths(&index_path, extra_dirs);
        }
        let single_path = path.join("model.safetensors");
        if single_path.is_file() {
            return Ok(vec![single_path]);
        }
        let mut found = Vec::new();
        for entry in std::fs::read_dir(path)? {
            let entry = entry?;
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) == Some("safetensors") && p.is_file() {
                found.push(p);
            }
        }
        found.sort();
        if found.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("no .safetensors files found in {}", path.display()),
            ));
        }
        if found.len() > MAX_SAFETENSORS_SHARDS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "discovered {} shards > limit {MAX_SAFETENSORS_SHARDS}",
                    found.len()
                ),
            ));
        }
        return Ok(found);
    }

    if path.extension().and_then(|s| s.to_str()) == Some("json") {
        let bytes = std::fs::read(path)?;
        let (_, shard_rels) = parse_safetensors_index_json(&bytes)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        if shard_rels.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{}: index json lists zero shards", path.display()),
            ));
        }
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
        let mut resolved = Vec::with_capacity(shard_rels.len());
        for rel in &shard_rels {
            resolved.push(resolve_shard_path(base_dir, extra_dirs, rel)?);
        }
        return Ok(resolved);
    }

    Ok(vec![path.to_path_buf()])
}

impl SafetensorsModel {
    pub fn open(path: &Path) -> io::Result<Self> {
        Self::open_with_search_dirs(path, &[])
    }

    pub fn open_with_search_dirs(path: &Path, extra_dirs: &[PathBuf]) -> io::Result<Self> {
        let shard_paths = discover_shard_paths(path, extra_dirs)?;
        Self::open_shards_with_mmap_limit(&shard_paths, DEFAULT_NO_MMAP_LIMIT_BYTES, true)
    }

    pub fn open_shards(shard_paths: &[PathBuf]) -> io::Result<Self> {
        Self::open_shards_with_mmap_limit(shard_paths, DEFAULT_NO_MMAP_LIMIT_BYTES, true)
    }

    pub fn open_shards_with_mmap_limit(
        shard_paths: &[PathBuf],
        max_mmap_bytes: usize,
        allow_dax_bypass: bool,
    ) -> io::Result<Self> {
        if shard_paths.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cannot open SafetensorsModel with zero shards",
            ));
        }
        if shard_paths.len() > MAX_SAFETENSORS_SHARDS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "safetensors shard count {} exceeds limit {MAX_SAFETENSORS_SHARDS}",
                    shard_paths.len()
                ),
            ));
        }

        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut metadata = BTreeMap::new();
        let mut tensors = BTreeMap::new();
        let mut tensor_order = Vec::new();

        for (shard_idx, spath) in shard_paths.iter().enumerate() {
            let mut file = File::open(spath)?;
            let len_u64 = file.metadata()?.len();
            let file_len = usize::try_from(len_u64).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "safetensors shard exceeds addressable usize range",
                )
            })?;
            if file_len < 8 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!("{}: file shorter than 8 bytes", spath.display()),
                ));
            }

            let canonical_path = std::fs::canonicalize(spath).unwrap_or_else(|_| spath.clone());
            let is_dax = path_is_fsdax(&canonical_path);
            let should_mmap = file_len <= max_mmap_bytes || (allow_dax_bypass && is_dax);

            let (backing, parsed) = if should_mmap {
                let mmap = MmapFile::open(spath)?;
                let parsed = parse_safetensors_header_bytes(mmap.as_bytes(), file_len)?;
                (ShardBacking::Mmap { mmap, is_dax }, parsed)
            } else {
                let mut len_buf = [0u8; 8];
                file.seek(SeekFrom::Start(0))?;
                file.read_exact(&mut len_buf)?;
                let hdr_len_u64 = u64::from_le_bytes(len_buf);
                let hdr_len = usize::try_from(hdr_len_u64).map_err(|_| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "safetensors header length overflows usize",
                    )
                })?;
                if hdr_len == 0 || hdr_len > MAX_SAFETENSORS_HEADER_BYTES {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("{}: invalid header len {hdr_len}", spath.display()),
                    ));
                }
                let total_hdr = 8usize.checked_add(hdr_len).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "header len overflow")
                })?;
                if total_hdr > file_len {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!(
                            "{}: header end {total_hdr} exceeds file len {file_len}",
                            spath.display()
                        ),
                    ));
                }
                let mut hdr_buf = vec![0u8; total_hdr];
                hdr_buf[..8].copy_from_slice(&len_buf);
                file.read_exact(&mut hdr_buf[8..])?;
                let parsed = parse_safetensors_header_bytes(&hdr_buf, file_len)?;
                (ShardBacking::FileOnly { is_dax }, parsed)
            };

            let (header_len, data_start, shard_meta, raw_tensors) = parsed;
            if shard_idx == 0 {
                metadata.extend(shard_meta.clone());
            } else {
                for (mk, mv) in &shard_meta {
                    metadata.entry(mk.clone()).or_insert_with(|| mv.clone());
                }
            }

            let tensor_count = raw_tensors.len();
            for th in raw_tensors {
                let file_offset = data_start.checked_add(th.data_start).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "tensor file_offset overflow")
                })?;
                let end = file_offset.checked_add(th.nbytes).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "tensor end overflow")
                })?;
                if end > file_len {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!(
                            "{}: tensor {} [{file_offset}..{end}] exceeds shard len {file_len}",
                            spath.display(),
                            th.name
                        ),
                    ));
                }
                let name = th.name;
                let info = SafetensorsTensorInfo {
                    name: name.clone(),
                    dtype: th.dtype,
                    shape: th.shape,
                    shard_idx,
                    data_start: th.data_start,
                    file_offset,
                    nbytes: th.nbytes,
                };
                if tensors.insert(name.clone(), info).is_some() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("duplicate safetensors tensor {name}"),
                    ));
                }
                tensor_order.push(name);
            }

            shards.push(SafetensorsShard {
                path: spath.clone(),
                canonical_path,
                file,
                file_len,
                backing,
                header_len,
                data_start,
                metadata: shard_meta,
                tensor_count,
            });
        }

        Ok(Self {
            shards,
            metadata,
            tensors,
            tensor_order,
        })
    }

    #[inline]
    pub fn meta(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).map(String::as_str)
    }

    #[inline]
    pub fn tensor_info(&self, name: &str) -> Option<&SafetensorsTensorInfo> {
        self.tensors.get(name)
    }

    #[inline]
    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let info = self.tensors.get(name)?;
        let shard = self.shards.get(info.shard_idx)?;
        let mmap = shard.mmap()?;
        let end = info.file_offset.checked_add(info.nbytes)?;
        mmap.as_bytes().get(info.file_offset..end)
    }

    #[inline]
    pub fn tensor_file_loc(&self, name: &str) -> Option<(&File, u64, usize)> {
        let info = self.tensors.get(name)?;
        let shard = self.shards.get(info.shard_idx)?;
        Some((&shard.file, info.file_offset as u64, info.nbytes))
    }

    #[inline]
    pub fn shard_is_dax(&self, shard_idx: usize) -> bool {
        self.shards.get(shard_idx).is_some_and(SafetensorsShard::is_dax)
    }

    #[inline]
    pub fn all_shards_dax(&self) -> bool {
        !self.shards.is_empty() && self.shards.iter().all(SafetensorsShard::is_dax)
    }

    #[inline]
    pub fn any_shard_dax(&self) -> bool {
        self.shards.iter().any(SafetensorsShard::is_dax)
    }

    #[inline]
    pub fn tensor_is_dax(&self, name: &str) -> bool {
        self.tensors
            .get(name)
            .is_some_and(|info| self.shard_is_dax(info.shard_idx))
    }

    #[inline]
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    #[inline]
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }
}

fn push_json_escaped(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let v = c as u32;
                out.push_str(&format!("\\u{v:04x}"));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

pub fn write_safetensors_bytes(
    metadata: Option<&BTreeMap<String, String>>,
    entries: &[SafetensorsWriteEntry<'_>],
) -> Result<Vec<u8>, String> {
    let mut sorted: Vec<&SafetensorsWriteEntry<'_>> = entries.iter().collect();
    sorted.sort_by(|a, b| a.name.cmp(b.name));

    let mut offsets: Vec<(usize, usize)> = Vec::with_capacity(sorted.len());
    let mut cur_off = 0usize;
    for (idx, entry) in sorted.iter().enumerate() {
        if entry.name.is_empty() || entry.name == "__metadata__" {
            return Err(format!("invalid safetensors tensor name {:?}", entry.name));
        }
        if idx > 0 && sorted[idx - 1].name == entry.name {
            return Err(format!("duplicate safetensors tensor name {:?}", entry.name));
        }
        if entry.shape.len() > MAX_SAFETENSORS_DIMS {
            return Err(format!(
                "tensor {:?} has {} dims > max {MAX_SAFETENSORS_DIMS}",
                entry.name,
                entry.shape.len()
            ));
        }
        let mut nelems = 1usize;
        for &d in entry.shape {
            let du = usize::try_from(d)
                .map_err(|_| format!("tensor {:?} dim {d} overflows usize", entry.name))?;
            nelems = nelems
                .checked_mul(du)
                .ok_or_else(|| format!("tensor {:?} nelems overflow", entry.name))?;
        }
        let expected = entry.dtype.nbytes(nelems)?;
        if entry.data.len() != expected {
            return Err(format!(
                "tensor {:?} data len {} != expected {expected} ({:?} x {nelems})",
                entry.name,
                entry.data.len(),
                entry.dtype
            ));
        }
        let aligned_start = align_up_checked(cur_off, SAFETENSORS_DATA_ALIGNMENT)?;
        let end = aligned_start
            .checked_add(entry.data.len())
            .ok_or_else(|| format!("tensor {:?} payload offset overflow", entry.name))?;
        offsets.push((aligned_start, end));
        cur_off = end;
    }

    let mut hdr = String::new();
    hdr.push('{');
    let mut first_field = true;
    if let Some(meta) = metadata {
        if !meta.is_empty() {
            hdr.push_str("\"__metadata__\":{");
            for (mi, (mk, mv)) in meta.iter().enumerate() {
                if mi > 0 {
                    hdr.push(',');
                }
                push_json_escaped(&mut hdr, mk);
                hdr.push(':');
                push_json_escaped(&mut hdr, mv);
            }
            hdr.push('}');
            first_field = false;
        }
    }
    for (entry, &(begin, end)) in sorted.iter().zip(offsets.iter()) {
        if !first_field {
            hdr.push(',');
        }
        first_field = false;
        push_json_escaped(&mut hdr, entry.name);
        hdr.push_str(":{\"dtype\":");
        push_json_escaped(&mut hdr, entry.dtype.as_str());
        hdr.push_str(",\"shape\":[");
        for (di, &d) in entry.shape.iter().enumerate() {
            if di > 0 {
                hdr.push(',');
            }
            hdr.push_str(&d.to_string());
        }
        hdr.push_str(&format!("],\"data_offsets\":[{begin},{end}]}}"));
    }
    hdr.push('}');

    let total_unpadded = 8usize
        .checked_add(hdr.len())
        .ok_or_else(|| "safetensors header size overflow".to_string())?;
    let data_start = align_up_checked(total_unpadded, SAFETENSORS_DATA_ALIGNMENT)?;
    let pad = data_start - total_unpadded;
    for _ in 0..pad {
        hdr.push(' ');
    }
    if hdr.len() > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(format!(
            "serialized safetensors header {} exceeds limit {MAX_SAFETENSORS_HEADER_BYTES}",
            hdr.len()
        ));
    }

    let total_len = data_start
        .checked_add(cur_off)
        .ok_or_else(|| "safetensors total file size overflow".to_string())?;
    let mut out = vec![0u8; total_len];
    out[..8].copy_from_slice(&(hdr.len() as u64).to_le_bytes());
    out[8..data_start].copy_from_slice(hdr.as_bytes());
    for (entry, &(begin, end)) in sorted.iter().zip(offsets.iter()) {
        out[data_start + begin..data_start + end].copy_from_slice(entry.data);
    }
    Ok(out)
}

pub fn write_safetensors_index_json(
    weight_map: &BTreeMap<String, String>,
    total_size: u64,
) -> Vec<u8> {
    let mut out = String::new();
    out.push_str(&format!("{{\"metadata\":{{\"total_size\":{total_size}}},\"weight_map\":{{"));
    for (idx, (k, v)) in weight_map.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        push_json_escaped(&mut out, k);
        out.push(':');
        push_json_escaped(&mut out, v);
    }
    out.push_str("}}");
    out.into_bytes()
}
