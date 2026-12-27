use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::Path;

use ti_cpu::gguf_kquant::{
    bf16_to_f32, dequantize_row_any, dot_row_any_f32, f16_to_f32, matmul_row_major_f32,
    quantize_row_q4_0_gguf, quantize_row_q8_0_gguf, swiglu_unclamped_inplace, BLOCK_Q4_0_BYTES,
    BLOCK_Q8_0_BYTES, QK_Q4_0, QK_Q8_0,
};
use ti_format::gguf::{GgmlType, GgufMemoryModel, GgufModel, GgufValue, GGUF_MAGIC};
use ti_format::safetensors::{
    parse_safetensors_header_bytes, SafetensorsDtype, SafetensorsModel, SafetensorsTensorHeader,
};
use ti_moe::gguf_config::{
    opt_bool_any, opt_f32_any, opt_usize_any, val_u32_vec, GgufMetaSource,
};

use super::config::{DFly21QuantMode, GgufMetaAdapter, Hy4GgufConfig, Hy4GgufSource};

pub const DFLY21_GGUF_ARCH: &str = "hy_v4_flash_dfly";
pub const DFLY21_DEFAULT_BLOCK_SIZE: usize = 8;
pub const DFLY21_DEFAULT_MASK_TOKEN_ID: i32 = 120_009;
pub const DFLY21_DEFAULT_TARGET_KV_LAYERS: [usize; 5] = [25, 29, 33, 37, 41];
pub const DFLY21_DEFAULT_LC_RANK: usize = 128;
pub const DFLY21_DEFAULT_LC_SLOTS: usize = 7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DFly21SourceKind {
    Gguf,
    Safetensors,
}

#[derive(Clone, Debug)]
pub struct DFly21Matrix {
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<u8>,
}

impl DFly21Matrix {
    pub fn new(ty: GgmlType, rows: usize, cols: usize, data: Vec<u8>) -> Result<Self, String> {
        let rb = ty
            .nbytes(cols)
            .map_err(|e| format!("DFly21Matrix({ty:?}, {rows}x{cols}): {e}"))?;
        let expected = rows
            .checked_mul(rb)
            .ok_or_else(|| "DFly21Matrix byte size overflow".to_string())?;
        if data.len() != expected {
            return Err(format!(
                "DFly21Matrix({ty:?}, {rows}x{cols}): len {} != expected {expected}",
                data.len()
            ));
        }
        Ok(Self {
            ty,
            rows,
            cols,
            data,
        })
    }

    #[inline]
    pub fn nbytes(&self) -> usize {
        self.data.len()
    }

    pub fn matmul_f32(&self, x: &[f32], m: usize, out: &mut [f32]) -> Result<(), String> {
        matmul_row_major_f32(self.ty, &self.data, self.rows, self.cols, x, m, out)
    }
}

#[derive(Clone, Debug)]
pub struct DFly21HeadMatrices {
    pub ty: GgmlType,
    pub n_heads: usize,
    pub rows_per_head: usize,
    pub cols: usize,
    pub data: Vec<u8>,
}

impl DFly21HeadMatrices {
    pub fn new(
        ty: GgmlType,
        n_heads: usize,
        rows_per_head: usize,
        cols: usize,
        data: Vec<u8>,
    ) -> Result<Self, String> {
        let rb = ty
            .nbytes(cols)
            .map_err(|e| format!("DFly21HeadMatrices({ty:?}): {e}"))?;
        let expected = n_heads
            .checked_mul(rows_per_head)
            .and_then(|v| v.checked_mul(rb))
            .ok_or_else(|| "DFly21HeadMatrices byte size overflow".to_string())?;
        if data.len() != expected {
            return Err(format!(
                "DFly21HeadMatrices({ty:?}, {n_heads}x{rows_per_head}x{cols}): len {} != expected {expected}",
                data.len()
            ));
        }
        Ok(Self {
            ty,
            n_heads,
            rows_per_head,
            cols,
            data,
        })
    }

    #[inline]
    pub fn nbytes(&self) -> usize {
        self.data.len()
    }

    pub fn head_bytes(&self, h: usize) -> Result<&[u8], String> {
        if h >= self.n_heads {
            return Err(format!("DFly21HeadMatrices: head {h} >= {}", self.n_heads));
        }
        let head_len = self.data.len() / self.n_heads;
        Ok(&self.data[h * head_len..(h + 1) * head_len])
    }

    pub fn matvec_head(&self, h: usize, x: &[f32], out: &mut [f32]) -> Result<(), String> {
        if x.len() != self.cols || out.len() != self.rows_per_head {
            return Err(format!(
                "DFly21HeadMatrices::matvec_head dim mismatch: x={} cols={} out={} rows={}",
                x.len(),
                self.cols,
                out.len(),
                self.rows_per_head
            ));
        }
        let hb = self.head_bytes(h)?;
        let rb = hb.len() / self.rows_per_head;
        for r in 0..self.rows_per_head {
            out[r] = dot_row_any_f32(self.ty, &hb[r * rb..(r + 1) * rb], x)?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct DFly21Config {
    pub n_layers: usize,
    pub hidden: usize,
    pub ff_inter: usize,
    pub vocab: usize,
    pub n_heads: usize,
    pub q_lora: usize,
    pub kv_lora: usize,
    pub qk_nope: usize,
    pub qk_rope: usize,
    pub qk_head: usize,
    pub v_head: usize,
    pub attn_scale: f32,
    pub rms_eps: f32,
    pub rope_theta: f64,
    pub block_size: usize,
    pub mask_token_id: i32,
    pub target_kv_layers: Vec<usize>,
    pub target_index_topk: usize,
    pub sample_from_anchor: bool,
    pub fuse012: bool,
    pub enable_hidden_correction: bool,
    pub enable_logit_correction: bool,
    pub lc_rank: usize,
    pub lc_inter: usize,
    pub lc_num_slots: usize,
    pub enable_confidence_head: bool,
    pub confidence_head_with_lc: bool,
}

impl DFly21Config {
    #[inline]
    pub fn max_draft_k(&self) -> usize {
        self.lc_num_slots.min(self.block_size.saturating_sub(1))
    }

    #[inline]
    pub fn slot_offset(&self) -> usize {
        if self.sample_from_anchor {
            0
        } else {
            1
        }
    }
}

#[derive(Clone, Debug)]
pub struct DFly21LayerWeights {
    pub input_norm: Vec<f32>,
    pub post_attn_norm: Vec<f32>,
    pub post_proj_norm: Vec<f32>,
    pub q_a: DFly21Matrix,
    pub q_a_norm: Vec<f32>,
    pub q_b: DFly21Matrix,
    pub kv_a: DFly21Matrix,
    pub kv_a_norm: Vec<f32>,
    pub k_b: DFly21HeadMatrices,
    pub v_b: DFly21HeadMatrices,
    pub linear_gate: DFly21Matrix,
    pub sinks: Vec<f32>,
    pub o_proj: DFly21Matrix,
    pub mlp_gate: DFly21Matrix,
    pub mlp_up: DFly21Matrix,
    pub mlp_down: DFly21Matrix,
}

impl DFly21LayerWeights {
    pub fn nbytes(&self) -> usize {
        (self.input_norm.len()
            + self.post_attn_norm.len()
            + self.post_proj_norm.len()
            + self.q_a_norm.len()
            + self.kv_a_norm.len()
            + self.sinks.len())
            * 4
            + self.q_a.nbytes()
            + self.q_b.nbytes()
            + self.kv_a.nbytes()
            + self.k_b.nbytes()
            + self.v_b.nbytes()
            + self.linear_gate.nbytes()
            + self.o_proj.nbytes()
            + self.mlp_gate.nbytes()
            + self.mlp_up.nbytes()
            + self.mlp_down.nbytes()
    }
}

#[derive(Clone, Debug)]
pub struct DFly21Weights {
    pub cfg: DFly21Config,
    pub source_kind: DFly21SourceKind,
    pub quant_mode: DFly21QuantMode,
    pub mtp_eh_proj: DFly21Matrix,
    pub mtp_enorm: Vec<f32>,
    pub mtp_hnorm: Vec<f32>,
    pub mtp_gate: Vec<f32>,
    pub mtp_gate1: Vec<f32>,
    pub mtp_gate2: Vec<f32>,
    pub layers: Vec<DFly21LayerWeights>,
    pub final_norm: Vec<f32>,
    pub lc_embed_norm: Vec<f32>,
    pub lc_hidden_norm: Vec<f32>,
    pub lc_gate: DFly21Matrix,
    pub lc_up: DFly21Matrix,
    pub lc_down: DFly21Matrix,
    pub lc_out: DFly21Matrix,
    pub lc_slot_scale: Vec<f32>,
    pub conf_proj_w: Vec<f32>,
    pub conf_proj_b: f32,
}

fn decode_f32_vec_from_gguf<S: Hy4GgufSource + ?Sized>(
    src: &S,
    candidates: &[String],
    expected_len: usize,
) -> Result<Vec<f32>, String> {
    for name in candidates {
        if let Some(info) = src.gguf_tensor_info(name) {
            let nelems = info
                .nelems()
                .ok_or_else(|| format!("tensor '{name}' nelems overflow"))?
                as usize;
            if nelems != expected_len {
                return Err(format!(
                    "DFly2.1 GGUF tensor '{name}' nelems {nelems} != expected {expected_len}"
                ));
            }
            let raw = src.gguf_read_tensor_owned(name)?;
            let mut out = vec![0.0f32; expected_len];
            dequantize_row_any(info.ggml_type, &raw, &mut out)?;
            return Ok(out);
        }
    }
    Err(format!("missing DFly2.1 GGUF f32 tensor (tried {candidates:?})"))
}

fn load_gguf_matrix<S: Hy4GgufSource + ?Sized>(
    src: &S,
    name: &str,
    expected_rows: usize,
    expected_cols: usize,
    quant: DFly21QuantMode,
    allow_q4_0: bool,
) -> Result<DFly21Matrix, String> {
    let info = src
        .gguf_tensor_info(name)
        .ok_or_else(|| format!("missing DFly2.1 GGUF tensor '{name}'"))?;
    if info.dims.len() < 2
        || info.dims[0] != expected_cols as u64
        || info.dims[1] != expected_rows as u64
        || info.dims[2..].iter().any(|&d| d != 1)
    {
        return Err(format!(
            "DFly2.1 GGUF tensor '{name}' dims {:?} != expected [{expected_cols}, {expected_rows}]",
            info.dims
        ));
    }
    let raw = src.gguf_read_tensor_owned(name)?;
    let target_ty = match quant {
        DFly21QuantMode::Auto | DFly21QuantMode::Native => info.ggml_type,
        DFly21QuantMode::Q8_0 => GgmlType::Q8_0,
        DFly21QuantMode::Q4_0 => {
            if allow_q4_0 && expected_cols % QK_Q4_0 == 0 {
                GgmlType::Q4_0
            } else {
                GgmlType::Q8_0
            }
        }
    };
    if target_ty == info.ggml_type {
        return DFly21Matrix::new(info.ggml_type, expected_rows, expected_cols, raw);
    }
    let src_rb = info
        .ggml_type
        .nbytes(expected_cols)
        .map_err(|e| format!("DFly2.1 '{name}' src row bytes: {e}"))?;
    let mut row_f32 = vec![0.0f32; expected_cols];
    match target_ty {
        GgmlType::Q8_0 => {
            if expected_cols % QK_Q8_0 != 0 {
                return DFly21Matrix::new(info.ggml_type, expected_rows, expected_cols, raw);
            }
            let dst_rb = (expected_cols / QK_Q8_0) * BLOCK_Q8_0_BYTES;
            let mut dst = vec![0u8; expected_rows * dst_rb];
            for r in 0..expected_rows {
                dequantize_row_any(info.ggml_type, &raw[r * src_rb..(r + 1) * src_rb], &mut row_f32)?;
                quantize_row_q8_0_gguf(&row_f32, &mut dst[r * dst_rb..(r + 1) * dst_rb]);
            }
            DFly21Matrix::new(GgmlType::Q8_0, expected_rows, expected_cols, dst)
        }
        GgmlType::Q4_0 => {
            let dst_rb = (expected_cols / QK_Q4_0) * BLOCK_Q4_0_BYTES;
            let mut dst = vec![0u8; expected_rows * dst_rb];
            for r in 0..expected_rows {
                dequantize_row_any(info.ggml_type, &raw[r * src_rb..(r + 1) * src_rb], &mut row_f32)?;
                quantize_row_q4_0_gguf(&row_f32, &mut dst[r * dst_rb..(r + 1) * dst_rb]);
            }
            DFly21Matrix::new(GgmlType::Q4_0, expected_rows, expected_cols, dst)
        }
        _ => DFly21Matrix::new(info.ggml_type, expected_rows, expected_cols, raw),
    }
}

fn split_kv_b_gguf_raw(
    ty: GgmlType,
    raw: &[u8],
    n_heads: usize,
    qk_nope: usize,
    v_head: usize,
    kv_lora: usize,
    quant: DFly21QuantMode,
) -> Result<(DFly21HeadMatrices, DFly21HeadMatrices), String> {
    let head_rows = qk_nope + v_head;
    let total_rows = n_heads * head_rows;
    let src_rb = ty
        .nbytes(kv_lora)
        .map_err(|e| format!("split_kv_b_gguf_raw({ty:?}): {e}"))?;
    if raw.len() != total_rows * src_rb {
        return Err(format!(
            "split_kv_b_gguf_raw({ty:?}): len {} != expected {}",
            raw.len(),
            total_rows * src_rb
        ));
    }

    let kb_ty = if matches!(quant, DFly21QuantMode::Native)
        || (matches!(quant, DFly21QuantMode::Auto) && ty == GgmlType::F32)
        || qk_nope % QK_Q8_0 != 0
    {
        GgmlType::F32
    } else {
        GgmlType::Q8_0
    };
    let kb_rb = kb_ty.nbytes(qk_nope).map_err(|e| e.to_string())?;
    let mut kb_data = vec![0u8; n_heads * kv_lora * kb_rb];

    let vb_ty = match quant {
        DFly21QuantMode::Auto | DFly21QuantMode::Native => ty,
        DFly21QuantMode::Q8_0 | DFly21QuantMode::Q4_0 => {
            if kv_lora % QK_Q8_0 == 0 {
                GgmlType::Q8_0
            } else {
                GgmlType::F32
            }
        }
    };
    let vb_rb = vb_ty.nbytes(kv_lora).map_err(|e| e.to_string())?;
    let mut vb_data = vec![0u8; n_heads * v_head * vb_rb];

    let mut wk_f32 = vec![0.0f32; qk_nope * kv_lora];
    let mut col_f32 = vec![0.0f32; qk_nope];
    let mut vrow_f32 = vec![0.0f32; kv_lora];

    for h in 0..n_heads {
        let base_row = h * head_rows;
        for i in 0..qk_nope {
            let r = base_row + i;
            dequantize_row_any(
                ty,
                &raw[r * src_rb..(r + 1) * src_rb],
                &mut wk_f32[i * kv_lora..(i + 1) * kv_lora],
            )?;
        }
        for k in 0..kv_lora {
            for i in 0..qk_nope {
                col_f32[i] = wk_f32[i * kv_lora + k];
            }
            let dst_off = (h * kv_lora + k) * kb_rb;
            if kb_ty == GgmlType::Q8_0 {
                quantize_row_q8_0_gguf(&col_f32, &mut kb_data[dst_off..dst_off + kb_rb]);
            } else {
                for (i, &val) in col_f32.iter().enumerate() {
                    kb_data[dst_off + i * 4..dst_off + (i + 1) * 4]
                        .copy_from_slice(&val.to_le_bytes());
                }
            }
        }

        for j in 0..v_head {
            let r = base_row + qk_nope + j;
            let src_slice = &raw[r * src_rb..(r + 1) * src_rb];
            let dst_off = (h * v_head + j) * vb_rb;
            if vb_ty == ty {
                vb_data[dst_off..dst_off + vb_rb].copy_from_slice(src_slice);
            } else if vb_ty == GgmlType::Q8_0 {
                dequantize_row_any(ty, src_slice, &mut vrow_f32)?;
                quantize_row_q8_0_gguf(&vrow_f32, &mut vb_data[dst_off..dst_off + vb_rb]);
            } else {
                dequantize_row_any(ty, src_slice, &mut vrow_f32)?;
                for (i, &val) in vrow_f32.iter().enumerate() {
                    vb_data[dst_off + i * 4..dst_off + (i + 1) * 4]
                        .copy_from_slice(&val.to_le_bytes());
                }
            }
        }
    }

    let k_b = DFly21HeadMatrices::new(kb_ty, n_heads, kv_lora, qk_nope, kb_data)?;
    let v_b = DFly21HeadMatrices::new(vb_ty, n_heads, v_head, kv_lora, vb_data)?;
    Ok((k_b, v_b))
}

trait StSource {
    fn has(&self, name: &str) -> bool;
    fn shape(&self, name: &str) -> Option<&[u64]>;
    fn dtype(&self, name: &str) -> Option<SafetensorsDtype>;
    fn read_owned(&self, name: &str) -> Result<Vec<u8>, String>;
}

struct StModelSource<'a>(&'a SafetensorsModel);

impl StSource for StModelSource<'_> {
    fn has(&self, name: &str) -> bool {
        self.0.tensor_info(name).is_some()
    }
    fn shape(&self, name: &str) -> Option<&[u64]> {
        self.0.tensor_info(name).map(|i| i.shape.as_slice())
    }
    fn dtype(&self, name: &str) -> Option<SafetensorsDtype> {
        self.0.tensor_info(name).map(|i| i.dtype)
    }
    fn read_owned(&self, name: &str) -> Result<Vec<u8>, String> {
        if let Some(sl) = self.0.tensor_bytes(name) {
            return Ok(sl.to_vec());
        }
        let (file, offset, nbytes) = self
            .0
            .tensor_file_loc(name)
            .ok_or_else(|| format!("missing safetensors tensor '{name}'"))?;
        let mut buf = vec![0u8; nbytes];
        #[cfg(unix)]
        {
            file.read_exact_at(&mut buf, offset)
                .map_err(|e| format!("read_exact_at failed for safetensors '{name}': {e}"))?;
        }
        #[cfg(not(unix))]
        {
            let _ = (file, offset);
            return Err(format!(
                "non-mmap safetensors read unsupported on non-unix for '{name}'"
            ));
        }
        Ok(buf)
    }
}

struct StBytesSource<'a> {
    buf: &'a [u8],
    data_start: usize,
    tensors: BTreeMap<String, SafetensorsTensorHeader>,
}

impl StSource for StBytesSource<'_> {
    fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }
    fn shape(&self, name: &str) -> Option<&[u64]> {
        self.tensors.get(name).map(|i| i.shape.as_slice())
    }
    fn dtype(&self, name: &str) -> Option<SafetensorsDtype> {
        self.tensors.get(name).map(|i| i.dtype)
    }
    fn read_owned(&self, name: &str) -> Result<Vec<u8>, String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing memory safetensors tensor '{name}'"))?;
        let start = self.data_start + info.data_start;
        let end = start + info.nbytes;
        self.buf
            .get(start..end)
            .map(|s| s.to_vec())
            .ok_or_else(|| format!("safetensors tensor '{name}' out of bounds"))
    }
}

fn st_resolve_name<S: StSource>(src: &S, candidates: &[String]) -> Result<String, String> {
    for c in candidates {
        if src.has(c) {
            return Ok(c.clone());
        }
    }
    Err(format!(
        "missing DFly2.1 safetensors tensor (tried {candidates:?})"
    ))
}

fn decode_st_f32_slice(dtype: SafetensorsDtype, raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    match dtype {
        SafetensorsDtype::F32 => {
            if raw.len() != out.len() * 4 {
                return Err(format!(
                    "safetensors F32 len {} != expected {}",
                    raw.len(),
                    out.len() * 4
                ));
            }
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = f32::from_le_bytes([
                    raw[i * 4],
                    raw[i * 4 + 1],
                    raw[i * 4 + 2],
                    raw[i * 4 + 3],
                ]);
            }
            Ok(())
        }
        SafetensorsDtype::BF16 => {
            if raw.len() != out.len() * 2 {
                return Err(format!(
                    "safetensors BF16 len {} != expected {}",
                    raw.len(),
                    out.len() * 2
                ));
            }
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = bf16_to_f32(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]));
            }
            Ok(())
        }
        SafetensorsDtype::F16 => {
            if raw.len() != out.len() * 2 {
                return Err(format!(
                    "safetensors F16 len {} != expected {}",
                    raw.len(),
                    out.len() * 2
                ));
            }
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = f16_to_f32(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]));
            }
            Ok(())
        }
        other => Err(format!("unsupported DFly2.1 safetensors dtype {other:?}")),
    }
}

fn st_read_f32_vec<S: StSource>(
    src: &S,
    candidates: &[String],
    expected_len: usize,
) -> Result<Vec<f32>, String> {
    let name = st_resolve_name(src, candidates)?;
    let dtype = src
        .dtype(&name)
        .ok_or_else(|| format!("missing dtype for '{name}'"))?;
    let raw = src.read_owned(&name)?;
    let mut out = vec![0.0f32; expected_len];
    decode_st_f32_slice(dtype, &raw, &mut out)?;
    Ok(out)
}

fn st_load_matrix<S: StSource>(
    src: &S,
    candidates: &[String],
    expected_rows: usize,
    expected_cols: usize,
    quant: DFly21QuantMode,
    allow_q4_0: bool,
) -> Result<DFly21Matrix, String> {
    let name = st_resolve_name(src, candidates)?;
    let shape = src
        .shape(&name)
        .ok_or_else(|| format!("missing shape for '{name}'"))?;
    if shape.len() != 2 || shape[0] != expected_rows as u64 || shape[1] != expected_cols as u64 {
        return Err(format!(
            "DFly2.1 safetensors '{name}' shape {shape:?} != expected [{expected_rows}, {expected_cols}]"
        ));
    }
    let dtype = src
        .dtype(&name)
        .ok_or_else(|| format!("missing dtype for '{name}'"))?;
    let raw = src.read_owned(&name)?;
    if matches!(quant, DFly21QuantMode::Native) {
        let ggml_ty = match dtype {
            SafetensorsDtype::BF16 => GgmlType::BF16,
            SafetensorsDtype::F16 => GgmlType::F16,
            SafetensorsDtype::F32 => GgmlType::F32,
            other => return Err(format!("unsupported DFly2.1 safetensors dtype {other:?}")),
        };
        return DFly21Matrix::new(ggml_ty, expected_rows, expected_cols, raw);
    }
    let elem_b = dtype.elem_bytes();
    let src_rb = expected_cols * elem_b;
    let use_q4 = matches!(quant, DFly21QuantMode::Q4_0)
        && allow_q4_0
        && expected_cols % QK_Q4_0 == 0;
    let use_q8 = !use_q4 && expected_cols % QK_Q8_0 == 0;

    let mut row_f32 = vec![0.0f32; expected_cols];
    if use_q4 {
        let dst_rb = (expected_cols / QK_Q4_0) * BLOCK_Q4_0_BYTES;
        let mut dst = vec![0u8; expected_rows * dst_rb];
        for r in 0..expected_rows {
            decode_st_f32_slice(dtype, &raw[r * src_rb..(r + 1) * src_rb], &mut row_f32)?;
            quantize_row_q4_0_gguf(&row_f32, &mut dst[r * dst_rb..(r + 1) * dst_rb]);
        }
        DFly21Matrix::new(GgmlType::Q4_0, expected_rows, expected_cols, dst)
    } else if use_q8 {
        let dst_rb = (expected_cols / QK_Q8_0) * BLOCK_Q8_0_BYTES;
        let mut dst = vec![0u8; expected_rows * dst_rb];
        for r in 0..expected_rows {
            decode_st_f32_slice(dtype, &raw[r * src_rb..(r + 1) * src_rb], &mut row_f32)?;
            quantize_row_q8_0_gguf(&row_f32, &mut dst[r * dst_rb..(r + 1) * dst_rb]);
        }
        DFly21Matrix::new(GgmlType::Q8_0, expected_rows, expected_cols, dst)
    } else {
        let mut dst = vec![0u8; expected_rows * expected_cols * 4];
        for r in 0..expected_rows {
            decode_st_f32_slice(dtype, &raw[r * src_rb..(r + 1) * src_rb], &mut row_f32)?;
            for c in 0..expected_cols {
                let off = (r * expected_cols + c) * 4;
                dst[off..off + 4].copy_from_slice(&row_f32[c].to_le_bytes());
            }
        }
        DFly21Matrix::new(GgmlType::F32, expected_rows, expected_cols, dst)
    }
}

fn st_split_kv_b<S: StSource>(
    src: &S,
    candidates: &[String],
    n_heads: usize,
    qk_nope: usize,
    v_head: usize,
    kv_lora: usize,
    quant: DFly21QuantMode,
) -> Result<(DFly21HeadMatrices, DFly21HeadMatrices), String> {
    let name = st_resolve_name(src, candidates)?;
    let head_rows = qk_nope + v_head;
    let total_rows = n_heads * head_rows;
    let shape = src
        .shape(&name)
        .ok_or_else(|| format!("missing shape for '{name}'"))?;
    if shape.len() != 2 || shape[0] != total_rows as u64 || shape[1] != kv_lora as u64 {
        return Err(format!(
            "DFly2.1 safetensors '{name}' shape {shape:?} != expected [{total_rows}, {kv_lora}]"
        ));
    }
    let dtype = src
        .dtype(&name)
        .ok_or_else(|| format!("missing dtype for '{name}'"))?;
    let raw = src.read_owned(&name)?;
    let ggml_src_ty = match dtype {
        SafetensorsDtype::BF16 => GgmlType::BF16,
        SafetensorsDtype::F16 => GgmlType::F16,
        SafetensorsDtype::F32 => GgmlType::F32,
        other => return Err(format!("unsupported kv_b_proj safetensors dtype {other:?}")),
    };
    let eff_quant = match quant {
        DFly21QuantMode::Native => DFly21QuantMode::Native,
        _ => DFly21QuantMode::Q8_0,
    };
    split_kv_b_gguf_raw(
        ggml_src_ty,
        &raw,
        n_heads,
        qk_nope,
        v_head,
        kv_lora,
        eff_quant,
    )
}

impl DFly21Weights {
    pub fn load(
        path: &Path,
        quant: DFly21QuantMode,
        target_cfg: &Hy4GgufConfig,
    ) -> Result<Self, String> {
        let mut magic = [0u8; 4];
        {
            let mut f = File::open(path)
                .map_err(|e| format!("failed opening DFly2.1 {}: {e}", path.display()))?;
            f.read_exact(&mut magic)
                .map_err(|e| format!("failed reading DFly2.1 header {}: {e}", path.display()))?;
        }
        if magic == GGUF_MAGIC {
            let model = GgufModel::open(path)
                .map_err(|e| format!("failed opening DFly2.1 GGUF {}: {e}", path.display()))?;
            Self::from_gguf(&model, quant, target_cfg)
        } else {
            let st = SafetensorsModel::open(path).map_err(|e| {
                format!("failed opening DFly2.1 safetensors {}: {e}", path.display())
            })?;
            Self::from_safetensors(&st, quant, target_cfg)
        }
    }

    pub fn from_gguf(
        model: &GgufModel,
        quant: DFly21QuantMode,
        target_cfg: &Hy4GgufConfig,
    ) -> Result<Self, String> {
        Self::from_gguf_source(model, quant, target_cfg)
    }

    pub fn from_gguf_bytes(
        bytes: Vec<u8>,
        quant: DFly21QuantMode,
        target_cfg: &Hy4GgufConfig,
    ) -> Result<Self, String> {
        let mem = GgufMemoryModel::from_bytes(bytes)
            .map_err(|e| format!("DFly21Weights::from_gguf_bytes: {e}"))?;
        Self::from_gguf_source(&mem, quant, target_cfg)
    }

    fn from_gguf_source<S: Hy4GgufSource + ?Sized>(
        src: &S,
        quant: DFly21QuantMode,
        target_cfg: &Hy4GgufConfig,
    ) -> Result<Self, String> {
        let meta = GgufMetaAdapter(src);
        let arch = src
            .gguf_meta("general.architecture")
            .and_then(GgufValue::as_str)
            .unwrap_or(DFLY21_GGUF_ARCH);
        if arch != DFLY21_GGUF_ARCH && arch != "hy_v4_flash" {
            return Err(format!(
                "DFly21Weights: unexpected GGUF architecture '{arch}' (expected '{DFLY21_GGUF_ARCH}')"
            ));
        }

        let k = |s: &str| format!("{arch}.{s}");
        let kc = |s: &str| format!("{DFLY21_GGUF_ARCH}.{s}");

        let mut inferred_layers = 0usize;
        while src
            .gguf_tensor_info(&format!("blk.{inferred_layers}.attn_q_a.weight"))
            .is_some()
        {
            inferred_layers += 1;
        }
        let n_layers = opt_usize_any(
            &meta,
            &[&k("block_count"), &kc("block_count")],
            inferred_layers,
        );
        if n_layers == 0 {
            return Err("DFly21Weights GGUF: found 0 DFly layers".to_string());
        }

        let hidden = opt_usize_any(
            &meta,
            &[&k("embedding_length"), &kc("embedding_length")],
            target_cfg.hidden,
        );
        let q_lora = src
            .gguf_tensor_info("blk.0.attn_q_a.weight")
            .and_then(|t| t.dims.get(1).copied())
            .map(|v| v as usize)
            .unwrap_or(target_cfg.q_lora);
        let kv_lora = src
            .gguf_tensor_info("blk.0.attn_kv_a_norm.weight")
            .and_then(|t| t.dims.first().copied())
            .map(|v| v as usize)
            .unwrap_or(target_cfg.kv_lora);
        let qk_rope = opt_usize_any(
            &meta,
            &[&k("rope.dimension_count"), &kc("rope.dimension_count")],
            target_cfg.qk_rope,
        );
        let qk_head = opt_usize_any(
            &meta,
            &[
                &k("attention.key_length_mla"),
                &kc("attention.key_length_mla"),
            ],
            target_cfg.qk_head,
        );
        let qk_nope = qk_head.saturating_sub(qk_rope);
        let v_head = opt_usize_any(
            &meta,
            &[
                &k("attention.value_length_mla"),
                &kc("attention.value_length_mla"),
            ],
            target_cfg.v_head,
        );
        let n_heads = src
            .gguf_tensor_info("blk.0.attn_sinks.weight")
            .or_else(|| src.gguf_tensor_info("blk.0.attn_sinks"))
            .and_then(|t| t.dims.first().copied())
            .map(|v| v as usize)
            .unwrap_or_else(|| {
                opt_usize_any(
                    &meta,
                    &[&k("attention.head_count"), &kc("attention.head_count")],
                    target_cfg.heads_at(0),
                )
            });
        let ff_inter = src
            .gguf_tensor_info("blk.0.ffn_gate.weight")
            .and_then(|t| t.dims.get(1).copied())
            .map(|v| v as usize)
            .unwrap_or_else(|| {
                opt_usize_any(
                    &meta,
                    &[&k("feed_forward_length"), &kc("feed_forward_length")],
                    target_cfg.ff_dense,
                )
            });

        let lc_out_info = src
            .gguf_tensor_info("dfly2.lc_out.weight")
            .ok_or_else(|| "DFly21Weights GGUF: missing dfly2.lc_out.weight".to_string())?;
        let lc_rank = opt_usize_any(
            &meta,
            &["dfly2.logit_correction_rank"],
            lc_out_info.dims.first().copied().unwrap_or(0) as usize,
        );
        let vocab = lc_out_info
            .dims
            .get(1)
            .copied()
            .map(|v| v as usize)
            .unwrap_or(target_cfg.vocab);
        let lc_inter = src
            .gguf_tensor_info("dfly2.lc_gate.weight")
            .and_then(|t| t.dims.get(1).copied())
            .map(|v| v as usize)
            .unwrap_or_else(|| {
                opt_usize_any(&meta, &["dfly2.logit_correction_intermediate_size"], hidden)
            });
        let lc_num_slots = src
            .gguf_tensor_info("dfly2.lc_slot_scale.weight")
            .or_else(|| src.gguf_tensor_info("dfly2.lc_slot_scale"))
            .and_then(|t| t.dims.first().copied())
            .map(|v| v as usize)
            .unwrap_or_else(|| {
                opt_usize_any(&meta, &["dfly2.logit_correction_num_slots"], DFLY21_DEFAULT_LC_SLOTS)
            });
        let block_size = opt_usize_any(&meta, &["dfly2.block_size"], lc_num_slots + 1);
        let mask_token_id = src
            .gguf_meta("dfly2.mask_token_id")
            .and_then(GgufValue::as_i32)
            .unwrap_or(DFLY21_DEFAULT_MASK_TOKEN_ID);
        let target_kv_layers: Vec<usize> = meta
            .meta_val("dfly2.target_kv_layers")
            .and_then(val_u32_vec)
            .map(|v| v.into_iter().map(|x| x as usize).collect())
            .unwrap_or_else(|| {
                if target_cfg.n_layers >= 42 && n_layers == 5 {
                    DFLY21_DEFAULT_TARGET_KV_LAYERS.to_vec()
                } else {
                    let start = target_cfg.n_layers.saturating_sub(n_layers);
                    (start..target_cfg.n_layers).collect()
                }
            });
        if target_kv_layers.len() != n_layers {
            return Err(format!(
                "DFly21Weights: target_kv_layers len {} != n_layers {n_layers}",
                target_kv_layers.len()
            ));
        }

        let target_index_topk =
            opt_usize_any(&meta, &["dfly2.target_index_topk"], target_cfg.idx_topk);
        let sample_from_anchor = opt_bool_any(&meta, &["dfly2.sample_from_anchor"], true);
        let fuse012 = src
            .gguf_meta("dfly2.mtp_fusion")
            .and_then(GgufValue::as_str)
            .map(|s| s == "fuse012")
            .unwrap_or_else(|| src.gguf_tensor_info("dfly2.mtp_gate1.weight").is_some());
        let enable_hidden_correction =
            opt_bool_any(&meta, &["dfly2.enable_hidden_correction"], false);
        let enable_logit_correction =
            opt_bool_any(&meta, &["dfly2.enable_logit_correction"], true);
        let enable_confidence_head = opt_bool_any(&meta, &["dfly2.enable_confidence_head"], true);
        let confidence_head_with_lc =
            opt_bool_any(&meta, &["dfly2.confidence_head_with_lc"], true);
        let rms_eps = opt_f32_any(
            &meta,
            &[
                &k("attention.layer_norm_rms_epsilon"),
                &kc("attention.layer_norm_rms_epsilon"),
            ],
            target_cfg.rms_eps,
        );
        let rope_theta = opt_f32_any(
            &meta,
            &[&k("rope.freq_base"), &kc("rope.freq_base")],
            target_cfg.theta_sparse as f32,
        ) as f64;

        let cfg = DFly21Config {
            n_layers,
            hidden,
            ff_inter,
            vocab,
            n_heads,
            q_lora,
            kv_lora,
            qk_nope,
            qk_rope,
            qk_head,
            v_head,
            attn_scale: 1.0f32 / (qk_head as f32).sqrt(),
            rms_eps,
            rope_theta,
            block_size,
            mask_token_id,
            target_kv_layers,
            target_index_topk,
            sample_from_anchor,
            fuse012,
            enable_hidden_correction,
            enable_logit_correction,
            lc_rank,
            lc_inter,
            lc_num_slots,
            enable_confidence_head,
            confidence_head_with_lc,
        };

        let mtp_eh_proj =
            load_gguf_matrix(src, "dfly2.mtp_eh_proj.weight", hidden, 2 * hidden, quant, false)?;
        let mtp_enorm = decode_f32_vec_from_gguf(src, &["dfly2.mtp_enorm.weight".to_string()], hidden)?;
        let mtp_hnorm = decode_f32_vec_from_gguf(src, &["dfly2.mtp_hnorm.weight".to_string()], hidden)?;
        let mtp_gate = decode_f32_vec_from_gguf(
            src,
            &["dfly2.mtp_gate.weight".to_string(), "dfly2.mtp_gate".to_string()],
            hidden,
        )?;
        let mtp_gate1 = if fuse012 {
            decode_f32_vec_from_gguf(
                src,
                &["dfly2.mtp_gate1.weight".to_string(), "dfly2.mtp_gate1".to_string()],
                hidden,
            )?
        } else {
            vec![0.0f32; hidden]
        };
        let mtp_gate2 = if fuse012 {
            decode_f32_vec_from_gguf(
                src,
                &["dfly2.mtp_gate2.weight".to_string(), "dfly2.mtp_gate2".to_string()],
                hidden,
            )?
        } else {
            vec![0.0f32; hidden]
        };

        let mut layers = Vec::with_capacity(n_layers);
        for d in 0..n_layers {
            let p = format!("blk.{d}");
            let input_norm =
                decode_f32_vec_from_gguf(src, &[format!("{p}.attn_norm.weight")], hidden)?;
            let post_attn_norm =
                decode_f32_vec_from_gguf(src, &[format!("{p}.ffn_norm.weight")], hidden)?;
            let post_proj_norm = decode_f32_vec_from_gguf(
                src,
                &[format!("{p}.post_attention_norm.weight")],
                hidden,
            )?;
            let q_a = load_gguf_matrix(
                src,
                &format!("{p}.attn_q_a.weight"),
                q_lora,
                hidden,
                quant,
                false,
            )?;
            let q_a_norm =
                decode_f32_vec_from_gguf(src, &[format!("{p}.attn_q_a_norm.weight")], q_lora)?;
            let q_b = load_gguf_matrix(
                src,
                &format!("{p}.attn_q_b.weight"),
                n_heads * qk_head,
                q_lora,
                quant,
                true,
            )?;
            let kv_a = load_gguf_matrix(
                src,
                &format!("{p}.attn_kv_a_mqa.weight"),
                kv_lora + qk_rope,
                hidden,
                quant,
                false,
            )?;
            let kv_a_norm =
                decode_f32_vec_from_gguf(src, &[format!("{p}.attn_kv_a_norm.weight")], kv_lora)?;

            let kv_b_name = format!("{p}.attn_kv_b.weight");
            let kv_b_info = src
                .gguf_tensor_info(&kv_b_name)
                .ok_or_else(|| format!("missing DFly2.1 GGUF tensor '{kv_b_name}'"))?;
            let kv_b_raw = src.gguf_read_tensor_owned(&kv_b_name)?;
            let (k_b, v_b) = split_kv_b_gguf_raw(
                kv_b_info.ggml_type,
                &kv_b_raw,
                n_heads,
                qk_nope,
                v_head,
                kv_lora,
                quant,
            )?;

            let linear_gate = load_gguf_matrix(
                src,
                &format!("{p}.attn_gate.weight"),
                n_heads * v_head,
                hidden,
                quant,
                true,
            )?;
            let sinks = decode_f32_vec_from_gguf(
                src,
                &[format!("{p}.attn_sinks.weight"), format!("{p}.attn_sinks")],
                n_heads,
            )?;
            let o_proj = load_gguf_matrix(
                src,
                &format!("{p}.attn_output.weight"),
                hidden,
                n_heads * v_head,
                quant,
                true,
            )?;
            let mlp_gate = load_gguf_matrix(
                src,
                &format!("{p}.ffn_gate.weight"),
                ff_inter,
                hidden,
                quant,
                true,
            )?;
            let mlp_up = load_gguf_matrix(
                src,
                &format!("{p}.ffn_up.weight"),
                ff_inter,
                hidden,
                quant,
                true,
            )?;
            let mlp_down = load_gguf_matrix(
                src,
                &format!("{p}.ffn_down.weight"),
                hidden,
                ff_inter,
                quant,
                true,
            )?;
            layers.push(DFly21LayerWeights {
                input_norm,
                post_attn_norm,
                post_proj_norm,
                q_a,
                q_a_norm,
                q_b,
                kv_a,
                kv_a_norm,
                k_b,
                v_b,
                linear_gate,
                sinks,
                o_proj,
                mlp_gate,
                mlp_up,
                mlp_down,
            });
        }

        let final_norm =
            decode_f32_vec_from_gguf(src, &["output_norm.weight".to_string()], hidden)?;
        let lc_embed_norm = decode_f32_vec_from_gguf(
            src,
            &["dfly2.lc_embed_norm.weight".to_string()],
            hidden,
        )?;
        let lc_hidden_norm = decode_f32_vec_from_gguf(
            src,
            &["dfly2.lc_hidden_norm.weight".to_string()],
            hidden,
        )?;
        let lc_gate = load_gguf_matrix(
            src,
            "dfly2.lc_gate.weight",
            lc_inter,
            2 * hidden,
            quant,
            false,
        )?;
        let lc_up = load_gguf_matrix(
            src,
            "dfly2.lc_up.weight",
            lc_inter,
            2 * hidden,
            quant,
            false,
        )?;
        let lc_down = load_gguf_matrix(
            src,
            "dfly2.lc_down.weight",
            lc_rank,
            lc_inter,
            quant,
            false,
        )?;
        let lc_out = load_gguf_matrix(
            src,
            "dfly2.lc_out.weight",
            vocab,
            lc_rank,
            quant,
            false,
        )?;
        let lc_slot_scale = decode_f32_vec_from_gguf(
            src,
            &[
                "dfly2.lc_slot_scale.weight".to_string(),
                "dfly2.lc_slot_scale".to_string(),
            ],
            lc_num_slots,
        )?;
        let conf_dim = if confidence_head_with_lc {
            hidden + lc_rank
        } else {
            hidden
        };
        let conf_proj_w = decode_f32_vec_from_gguf(
            src,
            &["dfly2.conf_proj.weight".to_string()],
            conf_dim,
        )?;
        let conf_proj_b = if src.gguf_tensor_info("dfly2.conf_proj.bias").is_some()
            || src.gguf_tensor_info("dfly2.conf_proj.bias.weight").is_some()
        {
            decode_f32_vec_from_gguf(
                src,
                &[
                    "dfly2.conf_proj.bias".to_string(),
                    "dfly2.conf_proj.bias.weight".to_string(),
                ],
                1,
            )?[0]
        } else {
            0.0f32
        };

        Ok(Self {
            cfg,
            source_kind: DFly21SourceKind::Gguf,
            quant_mode: quant,
            mtp_eh_proj,
            mtp_enorm,
            mtp_hnorm,
            mtp_gate,
            mtp_gate1,
            mtp_gate2,
            layers,
            final_norm,
            lc_embed_norm,
            lc_hidden_norm,
            lc_gate,
            lc_up,
            lc_down,
            lc_out,
            lc_slot_scale,
            conf_proj_w,
            conf_proj_b,
        })
    }

    pub fn from_safetensors(
        st: &SafetensorsModel,
        quant: DFly21QuantMode,
        target_cfg: &Hy4GgufConfig,
    ) -> Result<Self, String> {
        let src = StModelSource(st);
        Self::from_st_source(&src, quant, target_cfg)
    }

    pub fn from_safetensors_bytes(
        bytes: &[u8],
        quant: DFly21QuantMode,
        target_cfg: &Hy4GgufConfig,
    ) -> Result<Self, String> {
        let (_hdr_len, data_start, _meta, raw_tensors) =
            parse_safetensors_header_bytes(bytes, bytes.len())
                .map_err(|e| format!("DFly21Weights::from_safetensors_bytes: {e}"))?;
        let mut tensors = BTreeMap::new();
        for t in raw_tensors {
            tensors.insert(t.name.clone(), t);
        }
        let src = StBytesSource {
            buf: bytes,
            data_start,
            tensors,
        };
        Self::from_st_source(&src, quant, target_cfg)
    }

    fn from_st_source<S: StSource>(
        src: &S,
        quant: DFly21QuantMode,
        target_cfg: &Hy4GgufConfig,
    ) -> Result<Self, String> {
        let layer_prefix = |d: usize, suffix: &str| -> Vec<String> {
            vec![
                format!("model.dfly_layers.{d}.{suffix}"),
                format!("model.dfly_layers.layers.{d}.{suffix}"),
                format!("dfly_layers.{d}.{suffix}"),
            ]
        };

        let mut n_layers = 0usize;
        while layer_prefix(n_layers, "self_attn.q_a_proj.weight")
            .iter()
            .any(|c| src.has(c))
        {
            n_layers += 1;
        }
        if n_layers == 0 {
            return Err("DFly21Weights safetensors: found 0 dfly_layers".to_string());
        }

        let qa0 = st_resolve_name(src, &layer_prefix(0, "self_attn.q_a_proj.weight"))?;
        let qa0_shape = src
            .shape(&qa0)
            .ok_or_else(|| "missing q_a_proj shape".to_string())?;
        if qa0_shape.len() != 2 {
            return Err(format!("invalid q_a_proj shape {qa0_shape:?}"));
        }
        let q_lora = qa0_shape[0] as usize;
        let hidden = qa0_shape[1] as usize;

        let kva0 = st_resolve_name(src, &layer_prefix(0, "self_attn.kv_a_layernorm.weight"))?;
        let kv_lora = src
            .shape(&kva0)
            .and_then(|s| s.first().copied())
            .ok_or_else(|| "missing kv_a_layernorm shape".to_string())?
            as usize;
        let kvam0 = st_resolve_name(src, &layer_prefix(0, "self_attn.kv_a_proj_with_mqa.weight"))?;
        let kv_mqa_rows = src
            .shape(&kvam0)
            .and_then(|s| s.first().copied())
            .ok_or_else(|| "missing kv_a_proj_with_mqa shape".to_string())?
            as usize;
        let qk_rope = kv_mqa_rows.saturating_sub(kv_lora);

        let sink0 = st_resolve_name(src, &layer_prefix(0, "self_attn.learnable_sink_param"))?;
        let n_heads = src
            .shape(&sink0)
            .and_then(|s| s.first().copied())
            .ok_or_else(|| "missing learnable_sink_param shape".to_string())?
            as usize;

        let qb0 = st_resolve_name(src, &layer_prefix(0, "self_attn.q_b_proj.weight"))?;
        let qb_rows = src
            .shape(&qb0)
            .and_then(|s| s.first().copied())
            .ok_or_else(|| "missing q_b_proj shape".to_string())?
            as usize;
        let qk_head = qb_rows / n_heads;
        let qk_nope = qk_head.saturating_sub(qk_rope);

        let gate0 = st_resolve_name(src, &layer_prefix(0, "self_attn.linear_gate.weight"))?;
        let gate_rows = src
            .shape(&gate0)
            .and_then(|s| s.first().copied())
            .ok_or_else(|| "missing linear_gate shape".to_string())?
            as usize;
        let v_head = gate_rows / n_heads;

        let mlpg0 = st_resolve_name(src, &layer_prefix(0, "mlp.gate_proj.weight"))?;
        let ff_inter = src
            .shape(&mlpg0)
            .and_then(|s| s.first().copied())
            .ok_or_else(|| "missing mlp.gate_proj shape".to_string())?
            as usize;

        let lc_out_name = st_resolve_name(
            src,
            &[
                "logit_correction.out_proj.weight".to_string(),
                "model.logit_correction.out_proj.weight".to_string(),
                "model.dfly_layers.logit_correction.out_proj.weight".to_string(),
            ],
        )?;
        let lc_out_shape = src
            .shape(&lc_out_name)
            .ok_or_else(|| "missing logit_correction.out_proj shape".to_string())?;
        if lc_out_shape.len() != 2 {
            return Err(format!("invalid logit_correction.out_proj shape {lc_out_shape:?}"));
        }
        let vocab = lc_out_shape[0] as usize;
        let lc_rank = lc_out_shape[1] as usize;

        let lc_gate_name = st_resolve_name(
            src,
            &[
                "logit_correction.gate_proj.weight".to_string(),
                "model.logit_correction.gate_proj.weight".to_string(),
                "model.dfly_layers.logit_correction.gate_proj.weight".to_string(),
            ],
        )?;
        let lc_inter = src
            .shape(&lc_gate_name)
            .and_then(|s| s.first().copied())
            .ok_or_else(|| "missing logit_correction.gate_proj shape".to_string())?
            as usize;

        let lc_ss_name = st_resolve_name(
            src,
            &[
                "logit_correction.slot_scale".to_string(),
                "logit_correction.slot_scale.weight".to_string(),
                "model.logit_correction.slot_scale".to_string(),
                "model.dfly_layers.logit_correction.slot_scale".to_string(),
            ],
        )?;
        let lc_num_slots = src
            .shape(&lc_ss_name)
            .and_then(|s| s.first().copied())
            .ok_or_else(|| "missing logit_correction.slot_scale shape".to_string())?
            as usize;

        let target_kv_layers = if target_cfg.n_layers >= 42 && n_layers == 5 {
            DFLY21_DEFAULT_TARGET_KV_LAYERS.to_vec()
        } else {
            let start = target_cfg.n_layers.saturating_sub(n_layers);
            (start..target_cfg.n_layers).collect()
        };

        let fuse012 = [
            "mtp_fusion.gate1",
            "mtp_fusion.gate1.weight",
            "model.mtp_fusion.gate1",
            "model.dfly_layers.mtp_fusion.gate1",
        ]
        .iter()
        .any(|c| src.has(c));

        let conf_w_cands = vec![
            "confidence_head.proj.weight".to_string(),
            "model.confidence_head.proj.weight".to_string(),
            "model.dfly_layers.confidence_head.proj.weight".to_string(),
        ];
        let conf_w_name = st_resolve_name(src, &conf_w_cands)?;
        let conf_nelems: usize = src
            .shape(&conf_w_name)
            .ok_or_else(|| "missing confidence_head.proj.weight shape".to_string())?
            .iter()
            .map(|&d| d as usize)
            .product();
        let confidence_head_with_lc = conf_nelems == hidden + lc_rank;
        if !confidence_head_with_lc && conf_nelems != hidden {
            return Err(format!(
                "confidence_head.proj.weight nelems {conf_nelems} != {} or {}",
                hidden + lc_rank,
                hidden
            ));
        }

        let cfg = DFly21Config {
            n_layers,
            hidden,
            ff_inter,
            vocab,
            n_heads,
            q_lora,
            kv_lora,
            qk_nope,
            qk_rope,
            qk_head,
            v_head,
            attn_scale: 1.0f32 / (qk_head as f32).sqrt(),
            rms_eps: target_cfg.rms_eps,
            rope_theta: target_cfg.theta_sparse,
            block_size: lc_num_slots + 1,
            mask_token_id: DFLY21_DEFAULT_MASK_TOKEN_ID,
            target_kv_layers,
            target_index_topk: target_cfg.idx_topk,
            sample_from_anchor: true,
            fuse012,
            enable_hidden_correction: false,
            enable_logit_correction: true,
            lc_rank,
            lc_inter,
            lc_num_slots,
            enable_confidence_head: true,
            confidence_head_with_lc,
        };

        let mtp_eh_proj = st_load_matrix(
            src,
            &[
                "mtp_fusion.eh_proj.weight".to_string(),
                "model.mtp_fusion.eh_proj.weight".to_string(),
                "model.dfly_layers.mtp_fusion.eh_proj.weight".to_string(),
            ],
            hidden,
            2 * hidden,
            quant,
            false,
        )?;
        let mtp_enorm = st_read_f32_vec(
            src,
            &[
                "mtp_fusion.enorm.weight".to_string(),
                "model.mtp_fusion.enorm.weight".to_string(),
                "model.dfly_layers.mtp_fusion.enorm.weight".to_string(),
            ],
            hidden,
        )?;
        let mtp_hnorm = st_read_f32_vec(
            src,
            &[
                "mtp_fusion.hnorm.weight".to_string(),
                "model.mtp_fusion.hnorm.weight".to_string(),
                "model.dfly_layers.mtp_fusion.hnorm.weight".to_string(),
            ],
            hidden,
        )?;
        let mtp_gate = st_read_f32_vec(
            src,
            &[
                "mtp_fusion.gate".to_string(),
                "mtp_fusion.gate.weight".to_string(),
                "model.mtp_fusion.gate".to_string(),
                "model.dfly_layers.mtp_fusion.gate".to_string(),
            ],
            hidden,
        )?;
        let mtp_gate1 = if fuse012 {
            st_read_f32_vec(
                src,
                &[
                    "mtp_fusion.gate1".to_string(),
                    "mtp_fusion.gate1.weight".to_string(),
                    "model.mtp_fusion.gate1".to_string(),
                    "model.dfly_layers.mtp_fusion.gate1".to_string(),
                ],
                hidden,
            )?
        } else {
            vec![0.0f32; hidden]
        };
        let mtp_gate2 = if fuse012 {
            st_read_f32_vec(
                src,
                &[
                    "mtp_fusion.gate2".to_string(),
                    "mtp_fusion.gate2.weight".to_string(),
                    "model.mtp_fusion.gate2".to_string(),
                    "model.dfly_layers.mtp_fusion.gate2".to_string(),
                ],
                hidden,
            )?
        } else {
            vec![0.0f32; hidden]
        };

        let mut layers = Vec::with_capacity(n_layers);
        for d in 0..n_layers {
            let input_norm =
                st_read_f32_vec(src, &layer_prefix(d, "input_layernorm.weight"), hidden)?;
            let post_attn_norm =
                st_read_f32_vec(src, &layer_prefix(d, "post_attention_layernorm.weight"), hidden)?;
            let post_proj_norm = st_read_f32_vec(
                src,
                &layer_prefix(d, "self_attn.post_proj_norm.weight"),
                hidden,
            )?;
            let q_a = st_load_matrix(
                src,
                &layer_prefix(d, "self_attn.q_a_proj.weight"),
                q_lora,
                hidden,
                quant,
                false,
            )?;
            let q_a_norm = st_read_f32_vec(
                src,
                &layer_prefix(d, "self_attn.q_a_layernorm.weight"),
                q_lora,
            )?;
            let q_b = st_load_matrix(
                src,
                &layer_prefix(d, "self_attn.q_b_proj.weight"),
                n_heads * qk_head,
                q_lora,
                quant,
                false,
            )?;
            let kv_a = st_load_matrix(
                src,
                &layer_prefix(d, "self_attn.kv_a_proj_with_mqa.weight"),
                kv_lora + qk_rope,
                hidden,
                quant,
                false,
            )?;
            let kv_a_norm = st_read_f32_vec(
                src,
                &layer_prefix(d, "self_attn.kv_a_layernorm.weight"),
                kv_lora,
            )?;
            let (k_b, v_b) = st_split_kv_b(
                src,
                &layer_prefix(d, "self_attn.kv_b_proj.weight"),
                n_heads,
                qk_nope,
                v_head,
                kv_lora,
                quant,
            )?;
            let linear_gate = st_load_matrix(
                src,
                &layer_prefix(d, "self_attn.linear_gate.weight"),
                n_heads * v_head,
                hidden,
                quant,
                false,
            )?;
            let sinks = st_read_f32_vec(
                src,
                &layer_prefix(d, "self_attn.learnable_sink_param"),
                n_heads,
            )?;
            let o_proj = st_load_matrix(
                src,
                &layer_prefix(d, "self_attn.o_proj.weight"),
                hidden,
                n_heads * v_head,
                quant,
                false,
            )?;
            let mlp_gate = st_load_matrix(
                src,
                &layer_prefix(d, "mlp.gate_proj.weight"),
                ff_inter,
                hidden,
                quant,
                true,
            )?;
            let mlp_up = st_load_matrix(
                src,
                &layer_prefix(d, "mlp.up_proj.weight"),
                ff_inter,
                hidden,
                quant,
                true,
            )?;
            let mlp_down = st_load_matrix(
                src,
                &layer_prefix(d, "mlp.down_proj.weight"),
                hidden,
                ff_inter,
                quant,
                true,
            )?;
            layers.push(DFly21LayerWeights {
                input_norm,
                post_attn_norm,
                post_proj_norm,
                q_a,
                q_a_norm,
                q_b,
                kv_a,
                kv_a_norm,
                k_b,
                v_b,
                linear_gate,
                sinks,
                o_proj,
                mlp_gate,
                mlp_up,
                mlp_down,
            });
        }

        let final_norm = st_read_f32_vec(
            src,
            &[
                "final_norm.weight".to_string(),
                "model.final_norm.weight".to_string(),
                "model.dfly_layers.final_norm.weight".to_string(),
            ],
            hidden,
        )?;
        let lc_embed_norm = st_read_f32_vec(
            src,
            &[
                "logit_correction.embed_norm.weight".to_string(),
                "model.logit_correction.embed_norm.weight".to_string(),
                "model.dfly_layers.logit_correction.embed_norm.weight".to_string(),
            ],
            hidden,
        )?;
        let lc_hidden_norm = st_read_f32_vec(
            src,
            &[
                "logit_correction.hidden_norm.weight".to_string(),
                "model.logit_correction.hidden_norm.weight".to_string(),
                "model.dfly_layers.logit_correction.hidden_norm.weight".to_string(),
            ],
            hidden,
        )?;
        let lc_gate = st_load_matrix(
            src,
            &[
                "logit_correction.gate_proj.weight".to_string(),
                "model.logit_correction.gate_proj.weight".to_string(),
                "model.dfly_layers.logit_correction.gate_proj.weight".to_string(),
            ],
            lc_inter,
            2 * hidden,
            quant,
            false,
        )?;
        let lc_up = st_load_matrix(
            src,
            &[
                "logit_correction.up_proj.weight".to_string(),
                "model.logit_correction.up_proj.weight".to_string(),
                "model.dfly_layers.logit_correction.up_proj.weight".to_string(),
            ],
            lc_inter,
            2 * hidden,
            quant,
            false,
        )?;
        let lc_down = st_load_matrix(
            src,
            &[
                "logit_correction.down_proj.weight".to_string(),
                "model.logit_correction.down_proj.weight".to_string(),
                "model.dfly_layers.logit_correction.down_proj.weight".to_string(),
            ],
            lc_rank,
            lc_inter,
            quant,
            false,
        )?;
        let lc_out = st_load_matrix(
            src,
            &[
                "logit_correction.out_proj.weight".to_string(),
                "model.logit_correction.out_proj.weight".to_string(),
                "model.dfly_layers.logit_correction.out_proj.weight".to_string(),
            ],
            vocab,
            lc_rank,
            quant,
            false,
        )?;
        let lc_slot_scale = st_read_f32_vec(
            src,
            &[
                "logit_correction.slot_scale".to_string(),
                "logit_correction.slot_scale.weight".to_string(),
                "model.logit_correction.slot_scale".to_string(),
                "model.dfly_layers.logit_correction.slot_scale".to_string(),
            ],
            lc_num_slots,
        )?;
        let conf_proj_w = st_read_f32_vec(src, &conf_w_cands, conf_nelems)?;
        let conf_b_cands = vec![
            "confidence_head.proj.bias".to_string(),
            "model.confidence_head.proj.bias".to_string(),
            "model.dfly_layers.confidence_head.proj.bias".to_string(),
        ];
        let conf_proj_b = if conf_b_cands.iter().any(|c| src.has(c)) {
            st_read_f32_vec(src, &conf_b_cands, 1)?[0]
        } else {
            0.0f32
        };

        Ok(Self {
            cfg,
            source_kind: DFly21SourceKind::Safetensors,
            quant_mode: quant,
            mtp_eh_proj,
            mtp_enorm,
            mtp_hnorm,
            mtp_gate,
            mtp_gate1,
            mtp_gate2,
            layers,
            final_norm,
            lc_embed_norm,
            lc_hidden_norm,
            lc_gate,
            lc_up,
            lc_down,
            lc_out,
            lc_slot_scale,
            conf_proj_w,
            conf_proj_b,
        })
    }

    pub fn estimated_vram_bytes(&self) -> usize {
        let mut total = self.mtp_eh_proj.nbytes()
            + (self.mtp_enorm.len()
                + self.mtp_hnorm.len()
                + self.mtp_gate.len()
                + self.mtp_gate1.len()
                + self.mtp_gate2.len()
                + self.final_norm.len()
                + self.lc_embed_norm.len()
                + self.lc_hidden_norm.len()
                + self.lc_slot_scale.len()
                + self.conf_proj_w.len()
                + 1)
                * 4
            + self.lc_gate.nbytes()
            + self.lc_up.nbytes()
            + self.lc_down.nbytes()
            + self.lc_out.nbytes();
        for l in &self.layers {
            total += l.nbytes();
        }
        total
    }
}

#[derive(Clone, Copy)]
pub struct DFly21TargetKvLayerView<'a> {
    pub kv_cache: &'a [f32],
    pub kv_row_stride: usize,
    pub sparse_keys: Option<&'a [usize]>,
}

#[derive(Clone, Debug)]
pub struct DFly21DraftOutput {
    pub draft_tokens: Vec<i32>,
    pub confs: Vec<f32>,
    pub h_final: Vec<f32>,
    pub lc_low: Vec<f32>,
    pub slot_logits: Vec<Vec<f32>>,
}

#[inline]
fn rmsnorm_slice(x: &[f32], w: &[f32], out: &mut [f32], eps: f32) {
    let d = x.len();
    let mut ss = 0.0f64;
    for &v in x {
        let vf = v as f64;
        ss += vf * vf;
    }
    let inv = 1.0f64 / (ss / (d as f64) + (eps as f64)).sqrt();
    for i in 0..d {
        out[i] = ((x[i] as f64) * inv * (w[i] as f64)) as f32;
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

#[inline]
fn rope_interleaved_gen(slice: &mut [f32], pos: usize, theta: f64) {
    let half = slice.len() / 2;
    let dim_f = slice.len() as f64;
    for i in 0..half {
        let freq = 1.0f64 / theta.powf((2 * i) as f64 / dim_f);
        let ang = (pos as f64) * freq;
        let sn = ang.sin() as f32;
        let cs = ang.cos() as f32;
        let x0 = slice[2 * i];
        let x1 = slice[2 * i + 1];
        slice[2 * i] = x0 * cs - x1 * sn;
        slice[2 * i + 1] = x0 * sn + x1 * cs;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn dfly21_draft_block_cpu<FE, FL>(
    weights: &DFly21Weights,
    anchor_tok: i32,
    target_h_anchor: &[f32],
    anchor_pos: usize,
    k_req: usize,
    target_kv: &[DFly21TargetKvLayerView<'_>],
    mut embed_tok: FE,
    mut lm_head_batch: FL,
) -> Result<DFly21DraftOutput, String>
where
    FE: FnMut(i32, &mut [f32]) -> Result<(), String>,
    FL: FnMut(&[f32], usize, &mut [f32]) -> Result<(), String>,
{
    let cfg = &weights.cfg;
    let d = cfg.hidden;
    if target_h_anchor.len() != d {
        return Err(format!(
            "dfly21_draft_block_cpu: target_h len {} != hidden {d}",
            target_h_anchor.len()
        ));
    }
    if target_kv.len() != cfg.n_layers {
        return Err(format!(
            "dfly21_draft_block_cpu: target_kv len {} != n_layers {}",
            target_kv.len(),
            cfg.n_layers
        ));
    }
    let k_eff = k_req.min(cfg.max_draft_k());
    if k_eff == 0 {
        return Ok(DFly21DraftOutput {
            draft_tokens: Vec::new(),
            confs: Vec::new(),
            h_final: Vec::new(),
            lc_low: Vec::new(),
            slot_logits: Vec::new(),
        });
    }
    let slot_off = cfg.slot_offset();
    let b = (slot_off + k_eff).min(cfg.block_size);
    let nh = cfg.n_heads;
    let kv_row = cfg.kv_lora + cfg.qk_rope;

    let mut h = vec![0.0f32; b * d];
    embed_tok(anchor_tok, &mut h[0..d])?;
    if b > 1 {
        let mut mask_emb = vec![0.0f32; d];
        embed_tok(cfg.mask_token_id, &mut mask_emb)?;
        for j in 1..b {
            h[j * d..(j + 1) * d].copy_from_slice(&mask_emb);
        }
    }

    let mut fuse_cat = vec![0.0f32; 2 * d];
    rmsnorm_slice(&h[0..d], &weights.mtp_enorm, &mut fuse_cat[0..d], cfg.rms_eps);
    rmsnorm_slice(target_h_anchor, &weights.mtp_hnorm, &mut fuse_cat[d..2 * d], cfg.rms_eps);
    let mut fused = vec![0.0f32; d];
    weights.mtp_eh_proj.matmul_f32(&fuse_cat, 1, &mut fused)?;
    for i in 0..d {
        h[i] += weights.mtp_gate[i] * fused[i];
    }
    if cfg.fuse012 {
        if b > 1 {
            for i in 0..d {
                h[d + i] += weights.mtp_gate1[i] * fused[i];
            }
        }
        if b > 2 {
            for i in 0..d {
                h[2 * d + i] += weights.mtp_gate2[i] * fused[i];
            }
        }
    }

    let mut cur = vec![0.0f32; b * d];
    let mut q_a = vec![0.0f32; b * cfg.q_lora];
    let mut qr = vec![0.0f32; b * cfg.q_lora];
    let mut q_b = vec![0.0f32; b * nh * cfg.qk_head];
    let mut kv_a = vec![0.0f32; b * kv_row];
    let mut gate = vec![0.0f32; b * nh * cfg.v_head];
    let mut draft_kv = vec![0.0f32; b * kv_row];
    let mut qa = vec![0.0f32; b * nh * kv_row];
    let mut o_in = vec![0.0f32; b * nh * cfg.v_head];
    let mut o_out = vec![0.0f32; b * d];
    let mut normed_o = vec![0.0f32; d];
    let mut mlp_g = vec![0.0f32; b * cfg.ff_inter];
    let mut mlp_u = vec![0.0f32; b * cfg.ff_inter];
    let mut mlp_out = vec![0.0f32; b * d];
    let mut ctx_h = vec![0.0f32; cfg.kv_lora];
    let mut v_h = vec![0.0f32; cfg.v_head];

    for (di, dl) in weights.layers.iter().enumerate() {
        for j in 0..b {
            rmsnorm_slice(
                &h[j * d..(j + 1) * d],
                &dl.input_norm,
                &mut cur[j * d..(j + 1) * d],
                cfg.rms_eps,
            );
        }

        dl.q_a.matmul_f32(&cur, b, &mut q_a)?;
        for j in 0..b {
            rmsnorm_slice(
                &q_a[j * cfg.q_lora..(j + 1) * cfg.q_lora],
                &dl.q_a_norm,
                &mut qr[j * cfg.q_lora..(j + 1) * cfg.q_lora],
                cfg.rms_eps,
            );
        }
        dl.q_b.matmul_f32(&qr, b, &mut q_b)?;
        dl.kv_a.matmul_f32(&cur, b, &mut kv_a)?;
        dl.linear_gate.matmul_f32(&cur, b, &mut gate)?;

        for j in 0..b {
            let pos = anchor_pos + j;
            let row = &kv_a[j * kv_row..(j + 1) * kv_row];
            let dst = &mut draft_kv[j * kv_row..(j + 1) * kv_row];
            rmsnorm_slice(
                &row[..cfg.kv_lora],
                &dl.kv_a_norm,
                &mut dst[..cfg.kv_lora],
                cfg.rms_eps,
            );
            dst[cfg.kv_lora..kv_row].copy_from_slice(&row[cfg.kv_lora..kv_row]);
            rope_interleaved_gen(&mut dst[cfg.kv_lora..kv_row], pos, cfg.rope_theta);
        }

        for j in 0..b {
            let pos = anchor_pos + j;
            for head in 0..nh {
                let qb_h = &q_b[(j * nh + head) * cfg.qk_head..(j * nh + head + 1) * cfg.qk_head];
                let qa_h = &mut qa[(j * nh + head) * kv_row..(j * nh + head + 1) * kv_row];
                dl.k_b
                    .matvec_head(head, &qb_h[..cfg.qk_nope], &mut qa_h[..cfg.kv_lora])?;
                qa_h[cfg.kv_lora..kv_row].copy_from_slice(&qb_h[cfg.qk_nope..cfg.qk_head]);
                rope_interleaved_gen(&mut qa_h[cfg.kv_lora..kv_row], pos, cfg.rope_theta);
            }
        }

        let tkv = target_kv[di];
        if tkv.kv_row_stride != kv_row {
            return Err(format!(
                "dfly21_draft_block_cpu: target_kv[{di}] row stride {} != expected {kv_row}",
                tkv.kv_row_stride
            ));
        }

        let mut scores: Vec<(bool, usize, f64)> = Vec::new();
        let mut ctx_h_f64 = vec![0.0f64; cfg.kv_lora];
        let attn_scale_f64 = cfg.attn_scale as f64;
        for j in 0..b {
            for head in 0..nh {
                let qa_h = &qa[(j * nh + head) * kv_row..(j * nh + head + 1) * kv_row];
                scores.clear();
                let sink_h = dl.sinks[head] as f64;
                let mut max_s = sink_h;

                if let Some(sk) = tkv.sparse_keys {
                    for &kp in sk {
                        if kp < anchor_pos {
                            let kr = &tkv.kv_cache[kp * kv_row..(kp + 1) * kv_row];
                            let mut dot = 0.0f64;
                            for i in 0..kv_row {
                                dot += (qa_h[i] as f64) * (kr[i] as f64);
                            }
                            let s = dot * attn_scale_f64;
                            if s > max_s {
                                max_s = s;
                            }
                            scores.push((false, kp, s));
                        }
                    }
                } else {
                    for kp in 0..anchor_pos {
                        let kr = &tkv.kv_cache[kp * kv_row..(kp + 1) * kv_row];
                        let mut dot = 0.0f64;
                        for i in 0..kv_row {
                            dot += (qa_h[i] as f64) * (kr[i] as f64);
                        }
                        let s = dot * attn_scale_f64;
                        if s > max_s {
                            max_s = s;
                        }
                        scores.push((false, kp, s));
                    }
                }

                for dj in 0..=j {
                    let kr = &draft_kv[dj * kv_row..(dj + 1) * kv_row];
                    let mut dot = 0.0f64;
                    for i in 0..kv_row {
                        dot += (qa_h[i] as f64) * (kr[i] as f64);
                    }
                    let s = dot * attn_scale_f64;
                    if s > max_s {
                        max_s = s;
                    }
                    scores.push((true, dj, s));
                }

                let mut l_sum = (sink_h - max_s).exp();
                ctx_h_f64.fill(0.0);
                for &(is_draft, idx, s) in &scores {
                    let w_exp = (s - max_s).exp();
                    l_sum += w_exp;
                    let vr = if is_draft {
                        &draft_kv[idx * kv_row..idx * kv_row + cfg.kv_lora]
                    } else {
                        &tkv.kv_cache[idx * kv_row..idx * kv_row + cfg.kv_lora]
                    };
                    for i in 0..cfg.kv_lora {
                        ctx_h_f64[i] += w_exp * (vr[i] as f64);
                    }
                }
                let inv_l = 1.0f64 / l_sum;
                for i in 0..cfg.kv_lora {
                    ctx_h[i] = (ctx_h_f64[i] * inv_l) as f32;
                }

                dl.v_b.matvec_head(head, &ctx_h, &mut v_h)?;
                let g_base = (j * nh + head) * cfg.v_head;
                for i in 0..cfg.v_head {
                    o_in[g_base + i] = v_h[i] * sigmoid_f32(gate[g_base + i]);
                }
            }
        }

        dl.o_proj.matmul_f32(&o_in, b, &mut o_out)?;
        for j in 0..b {
            rmsnorm_slice(
                &o_out[j * d..(j + 1) * d],
                &dl.post_proj_norm,
                &mut normed_o,
                cfg.rms_eps,
            );
            for i in 0..d {
                h[j * d + i] += normed_o[i];
            }
            rmsnorm_slice(
                &h[j * d..(j + 1) * d],
                &dl.post_attn_norm,
                &mut cur[j * d..(j + 1) * d],
                cfg.rms_eps,
            );
        }

        dl.mlp_gate.matmul_f32(&cur, b, &mut mlp_g)?;
        dl.mlp_up.matmul_f32(&cur, b, &mut mlp_u)?;
        swiglu_unclamped_inplace(&mut mlp_g, &mlp_u);
        dl.mlp_down.matmul_f32(&mlp_g, b, &mut mlp_out)?;
        for i in 0..(b * d) {
            h[i] += mlp_out[i];
        }
    }

    let mut h_final = vec![0.0f32; b * d];
    for j in 0..b {
        rmsnorm_slice(
            &h[j * d..(j + 1) * d],
            &weights.final_norm,
            &mut h_final[j * d..(j + 1) * d],
            cfg.rms_eps,
        );
    }

    let mut base_logits = vec![0.0f32; k_eff * cfg.vocab];
    lm_head_batch(
        &h_final[slot_off * d..(slot_off + k_eff) * d],
        k_eff,
        &mut base_logits,
    )?;

    let mut draft_tokens = Vec::with_capacity(k_eff);
    let mut confs = Vec::with_capacity(k_eff);
    let mut lc_low_all = vec![0.0f32; k_eff * cfg.lc_rank];
    let mut slot_logits = Vec::with_capacity(k_eff);

    let mut prev_tok = anchor_tok;
    let mut prev_emb = vec![0.0f32; d];
    let mut lc_cat = vec![0.0f32; 2 * d];
    let mut lc_g = vec![0.0f32; cfg.lc_inter];
    let mut lc_u = vec![0.0f32; cfg.lc_inter];
    let mut lc_delta = vec![0.0f32; cfg.vocab];

    for s in 0..k_eff {
        let hs = &h_final[(slot_off + s) * d..(slot_off + s + 1) * d];
        let lc_low = &mut lc_low_all[s * cfg.lc_rank..(s + 1) * cfg.lc_rank];
        let mut logits = base_logits[s * cfg.vocab..(s + 1) * cfg.vocab].to_vec();

        if cfg.enable_logit_correction {
            embed_tok(prev_tok, &mut prev_emb)?;
            rmsnorm_slice(hs, &weights.lc_hidden_norm, &mut lc_cat[0..d], cfg.rms_eps);
            rmsnorm_slice(
                &prev_emb,
                &weights.lc_embed_norm,
                &mut lc_cat[d..2 * d],
                cfg.rms_eps,
            );
            weights.lc_gate.matmul_f32(&lc_cat, 1, &mut lc_g)?;
            weights.lc_up.matmul_f32(&lc_cat, 1, &mut lc_u)?;
            swiglu_unclamped_inplace(&mut lc_g, &lc_u);
            weights.lc_down.matmul_f32(&lc_g, 1, lc_low)?;
            let scale = weights.lc_slot_scale[s];
            for v in lc_low.iter_mut() {
                *v *= scale;
            }
            weights.lc_out.matmul_f32(lc_low, 1, &mut lc_delta)?;
            for i in 0..cfg.vocab {
                logits[i] += lc_delta[i];
            }
        }

        let mut conf_dot = weights.conf_proj_b as f64;
        for i in 0..d {
            conf_dot += (weights.conf_proj_w[i] as f64) * (hs[i] as f64);
        }
        if cfg.confidence_head_with_lc {
            for i in 0..cfg.lc_rank {
                conf_dot += (weights.conf_proj_w[d + i] as f64) * (lc_low[i] as f64);
            }
        }
        let conf = (1.0f64 / (1.0f64 + (-conf_dot).exp())) as f32;

        let mut best_id = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &lv) in logits.iter().enumerate() {
            if lv > best_v {
                best_v = lv;
                best_id = i;
            }
        }
        prev_tok = best_id as i32;
        draft_tokens.push(prev_tok);
        confs.push(conf);
        slot_logits.push(logits);
    }

    Ok(DFly21DraftOutput {
        draft_tokens,
        confs,
        h_final,
        lc_low: lc_low_all,
        slot_logits,
    })
}
