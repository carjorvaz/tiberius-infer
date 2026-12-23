use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use ti_cuda::cublas::CublasHandle;
use ti_cuda::ffi::CUdeviceptr;
use ti_cuda::{CudaBuffer, CudaContext, CudaStream, DeviceOrthoProjLayer};
use ti_format::gguf::{GgmlType, GgufModel};
use ti_format::ortho_proj::{OrthoProjBasis, OrthoProjMode};

use crate::config::{
    DFlash2Config, DFlash2TensorMap, MuseConfig, MuseTensorMap, MuseTensorSpec,
    MuseTokenEmbdPolicy,
};
use crate::ptx::{
    MusePtx, MUSE_DFLASH2_CB_BF16, MUSE_DFLASH2_CB_F32, MUSE_DFLASH2_CB_Q4_0, MUSE_DFLASH2_CB_Q8_0,
    MUSE_Q4_0_BLOCK_BYTES,
};
use crate::quants::dequantize_row_any;

pub fn ggml_type_to_embed_code(ty: GgmlType) -> Option<i32> {
    match ty {
        GgmlType::F32 => Some(0),
        GgmlType::F16 => Some(1),
        GgmlType::Q4_0 => Some(2),
        GgmlType::Q8_0 => Some(8),
        GgmlType::Q4_K => Some(12),
        GgmlType::Q5_K => Some(13),
        GgmlType::Q6_K => Some(14),
        GgmlType::BF16 => Some(30),
        _ => None,
    }
}

pub fn dflash2_codebook_dtype(ty: GgmlType) -> Option<i32> {
    match ty {
        GgmlType::F32 => Some(MUSE_DFLASH2_CB_F32),
        GgmlType::BF16 => Some(MUSE_DFLASH2_CB_BF16),
        GgmlType::Q8_0 => Some(MUSE_DFLASH2_CB_Q8_0),
        GgmlType::Q4_0 => Some(MUSE_DFLASH2_CB_Q4_0),
        _ => None,
    }
}

pub fn alloc_tracked(
    ctx: &CudaContext,
    bytes: usize,
    vram_used: &mut usize,
    vram_cap: usize,
) -> Result<CudaBuffer, String> {
    let alloc_bytes = bytes.max(4);
    let next = vram_used
        .checked_add(alloc_bytes)
        .ok_or_else(|| "Muse VRAM byte counter overflow".to_string())?;
    if next > vram_cap {
        return Err(format!(
            "Muse VRAM cap exceeded: need {:.2} MiB > cap {:.2} MiB",
            next as f64 / (1024.0 * 1024.0),
            vram_cap as f64 / (1024.0 * 1024.0)
        ));
    }
    let buf = ctx.alloc_bytes(alloc_bytes)?;
    *vram_used = next;
    Ok(buf)
}

pub fn upload_f32_vec(
    ctx: &CudaContext,
    stream: &CudaStream,
    data: &[f32],
    vram_used: &mut usize,
    vram_cap: usize,
) -> Result<CudaBuffer, String> {
    let bytes = data
        .len()
        .checked_mul(4)
        .ok_or_else(|| "upload_f32_vec byte size overflow".to_string())?;
    let buf = alloc_tracked(ctx, bytes, vram_used, vram_cap)?;
    if !data.is_empty() {
        buf.upload_async(data, stream)?;
    }
    Ok(buf)
}

fn read_file_range(file: &File, offset: u64, len: usize) -> Result<Vec<u8>, String> {
    let mut f = file
        .try_clone()
        .map_err(|e| format!("clone GGUF file handle: {e}"))?;
    f.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("seek GGUF offset {offset}: {e}"))?;
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf)
        .map_err(|e| format!("read GGUF range {offset}..+{len}: {e}"))?;
    Ok(buf)
}

pub fn read_tensor_bytes(m: &GgufModel, spec: &MuseTensorSpec) -> Result<Vec<u8>, String> {
    if let Some(bytes) = m.tensor_bytes(&spec.name) {
        if bytes.len() != spec.nbytes {
            return Err(format!(
                "tensor {} len {} != spec.nbytes {}",
                spec.name,
                bytes.len(),
                spec.nbytes
            ));
        }
        return Ok(bytes.to_vec());
    }
    if let Some((file, off, len)) = m.tensor_file_loc(&spec.name) {
        if len != spec.nbytes {
            return Err(format!(
                "tensor {} file len {len} != spec.nbytes {}",
                spec.name, spec.nbytes
            ));
        }
        return read_file_range(file, off, len);
    }
    Err(format!("missing tensor data for {}", spec.name))
}

fn read_tensor_f32_vec(
    m: &GgufModel,
    spec: &MuseTensorSpec,
    expected_len: usize,
) -> Result<Vec<f32>, String> {
    let mut out = vec![0.0f32; expected_len];
    if let Some(bytes) = m.tensor_bytes(&spec.name) {
        dequantize_row_any(spec.ggml_type, bytes, &mut out)
            .map_err(|e| format!("dequant {}: {e}", spec.name))?;
        return Ok(out);
    }
    let raw = read_tensor_bytes(m, spec)?;
    dequantize_row_any(spec.ggml_type, &raw, &mut out)
        .map_err(|e| format!("dequant {}: {e}", spec.name))?;
    Ok(out)
}

fn upload_gguf_f32(
    ctx: &CudaContext,
    stream: &CudaStream,
    m: &GgufModel,
    spec: &MuseTensorSpec,
    expected_len: usize,
    vram_used: &mut usize,
    vram_cap: usize,
) -> Result<CudaBuffer, String> {
    let v = read_tensor_f32_vec(m, spec, expected_len)?;
    upload_f32_vec(ctx, stream, &v, vram_used, vram_cap)
}

pub struct MuseGemmCtx<'a> {
    pub cublas: Option<&'a CublasHandle>,
    pub d_x_f16: CUdeviceptr,
    pub d_w_f16: CUdeviceptr,
    pub w_f16_max_elems: usize,
    pub x_f16_max_elems: usize,
    pub use_int8_tc: bool,
    pub prefer_f16_tc_prefill: bool,
    pub allow_cublas: bool,
}

pub struct MuseGpuMatrix {
    pub buf: CudaBuffer,
    pub is_q4_0_soa: bool,
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
}

impl MuseGpuMatrix {
    #[allow(clippy::too_many_arguments)]
    pub fn upload_raw(
        ctx: &CudaContext,
        stream: &CudaStream,
        ty: GgmlType,
        rows: usize,
        cols: usize,
        raw: &[u8],
        vram_used: &mut usize,
        vram_cap: usize,
    ) -> Result<Self, String> {
        let (store_ty, upload_bytes): (GgmlType, Vec<u8>) = match ty {
            GgmlType::Q4_K
            | GgmlType::Q4_0
            | GgmlType::Q8_0
            | GgmlType::Q5_K
            | GgmlType::Q6_K
            | GgmlType::Q2_0
            | GgmlType::Q2_K
            | GgmlType::Q3_K
            | GgmlType::IQ1_S
            | GgmlType::IQ1_M
            | GgmlType::IQ2_XXS
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ3_S
            | GgmlType::IQ4_XS
            | GgmlType::F32 => {
                let row_b = ty.nbytes(cols).map_err(|e| e.to_string())?;
                if raw.len() != rows.saturating_mul(row_b) {
                    return Err(format!(
                        "MuseGpuMatrix::upload_raw len {} != expected {} for {ty:?} {rows}x{cols}",
                        raw.len(),
                        rows.saturating_mul(row_b)
                    ));
                }
                (ty, raw.to_vec())
            }
            other => {
                let row_b = other.nbytes(cols).map_err(|e| e.to_string())?;
                if raw.len() != rows.saturating_mul(row_b) {
                    return Err(format!(
                        "MuseGpuMatrix::upload_raw len {} != expected {} for {other:?} {rows}x{cols}",
                        raw.len(),
                        rows.saturating_mul(row_b)
                    ));
                }
                let mut f32_buf = vec![0.0f32; rows.saturating_mul(cols)];
                for r in 0..rows {
                    let src = &raw[r * row_b..(r + 1) * row_b];
                    let dst = &mut f32_buf[r * cols..(r + 1) * cols];
                    dequantize_row_any(other, src, dst)?;
                }
                let mut bytes = Vec::with_capacity(f32_buf.len() * 4);
                for &v in &f32_buf {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                (GgmlType::F32, bytes)
            }
        };
        let buf = alloc_tracked(ctx, upload_bytes.len(), vram_used, vram_cap)?;
        buf.upload_async(&upload_bytes, stream)?;
        Ok(Self {
            buf,
            is_q4_0_soa: false,
            ty: store_ty,
            rows,
            cols,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_raw_q4_0_soa_inplace(
        ctx: &CudaContext,
        ptx: &MusePtx,
        stream: &CudaStream,
        ty: GgmlType,
        rows: usize,
        cols: usize,
        raw: &[u8],
        vram_used: &mut usize,
        vram_cap: usize,
    ) -> Result<Self, String> {
        let wants_soa = ty == GgmlType::Q4_0
            && cols > 0
            && cols % 32 == 0
            && (rows > 256 || cols < 2048);
        if !wants_soa {
            return Self::upload_raw(ctx, stream, ty, rows, cols, raw, vram_used, vram_cap);
        }
        let total_blks = rows
            .checked_mul(cols >> 5)
            .ok_or_else(|| "MuseGpuMatrix Q4_0 SOA block count overflow".to_string())?;
        let soa_bytes = total_blks
            .checked_mul(MUSE_Q4_0_BLOCK_BYTES)
            .ok_or_else(|| "MuseGpuMatrix Q4_0 SOA byte size overflow".to_string())?;
        if raw.len() != soa_bytes {
            return Err(format!(
                "MuseGpuMatrix Q4_0 raw len {} != expected {soa_bytes} for {rows}x{cols}",
                raw.len()
            ));
        }
        if vram_used.saturating_add(soa_bytes.saturating_mul(2)) > vram_cap {
            return Self::upload_raw(ctx, stream, ty, rows, cols, raw, vram_used, vram_cap);
        }
        let soa_buf = alloc_tracked(ctx, soa_bytes, vram_used, vram_cap)?;
        let tmp_raw = ctx.alloc_bytes(soa_bytes.max(4))?;
        tmp_raw.upload_async(raw, stream)?;
        ptx.repack_q4_0_to_soa(
            tmp_raw.as_device_ptr(),
            soa_buf.as_device_ptr(),
            total_blks as u64,
            stream,
        )?;
        stream.synchronize()?;
        drop(tmp_raw);
        Ok(Self {
            buf: soa_buf,
            is_q4_0_soa: true,
            ty: GgmlType::Q4_0,
            rows,
            cols,
        })
    }

    #[inline]
    pub fn as_device_ptr(&self) -> CUdeviceptr {
        self.buf.as_device_ptr()
    }

    #[inline]
    pub fn can_use_int8_tc(&self, gemm: &MuseGemmCtx<'_>, m: usize) -> bool {
        if !gemm.use_int8_tc || m < 17 {
            return false;
        }
        match self.ty {
            GgmlType::Q4_K => self.cols % 256 == 0,
            GgmlType::Q4_0 => self.cols % 32 == 0,
            _ => false,
        }
    }

    #[inline]
    pub fn can_use_f16_tc(&self, gemm: &MuseGemmCtx<'_>, m: usize) -> bool {
        let ty_aligned = match self.ty {
            GgmlType::Q4_K
            | GgmlType::Q5_K
            | GgmlType::Q6_K
            | GgmlType::Q2_K
            | GgmlType::Q3_K
            | GgmlType::IQ1_S
            | GgmlType::IQ1_M
            | GgmlType::IQ2_XXS
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ3_S
            | GgmlType::IQ4_XS => self.cols % 256 == 0,
            GgmlType::Q2_0 => self.cols % 64 == 0,
            GgmlType::Q4_0 | GgmlType::Q8_0 => self.cols % 32 == 0,
            _ => false,
        };
        !self.is_q4_0_soa
            && gemm.allow_cublas
            && m >= 17
            && self.rows >= 64
            && self.cols >= 64
            && ty_aligned
            && gemm.cublas.is_some()
            && gemm.d_w_f16 != 0
            && gemm.d_x_f16 != 0
            && gemm.w_f16_max_elems >= self.cols
            && m.saturating_mul(self.cols) <= gemm.x_f16_max_elems
    }

    #[allow(clippy::too_many_arguments)]
    pub fn matmul_from_q8_1(
        &self,
        ptx: &MusePtx,
        gemm: &MuseGemmCtx<'_>,
        x_f32: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.matmul_from_q8_1_ext(ptx, gemm, x_f32, x_q8_1, y_f32, m, false, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn matmul_from_q8_1_ext(
        &self,
        ptx: &MusePtx,
        gemm: &MuseGemmCtx<'_>,
        x_f32: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        x_f16_ready: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        let prefer_f16 = gemm.prefer_f16_tc_prefill
            && m >= 128
            && self.can_use_f16_tc(gemm, m)
            && (x_f16_ready || x_f32 != 0);
        if !prefer_f16 && self.can_use_int8_tc(gemm, m) {
            return match self.ty {
                GgmlType::Q4_K => ptx.gemm_q4_k_q8_1_i8tc(
                    self.buf.as_device_ptr(),
                    x_q8_1,
                    y_f32,
                    m,
                    self.rows,
                    self.cols,
                    stream,
                ),
                GgmlType::Q4_0 => {
                    if self.is_q4_0_soa {
                        ptx.gemm_q4_0_soa_q8_1_i8tc(
                            self.buf.as_device_ptr(),
                            x_q8_1,
                            y_f32,
                            m,
                            self.rows,
                            self.cols,
                            stream,
                        )
                    } else {
                        ptx.gemm_q4_0_q8_1_i8tc(
                            self.buf.as_device_ptr(),
                            x_q8_1,
                            y_f32,
                            m,
                            self.rows,
                            self.cols,
                            stream,
                        )
                    }
                }
                _ => Err("unreachable int8_tc dtype".to_string()),
            };
        }
        if self.can_use_f16_tc(gemm, m) && (x_f16_ready || x_f32 != 0) {
            if let Some(cb) = gemm.cublas {
                if !x_f16_ready {
                    let x_elems = m
                        .checked_mul(self.cols)
                        .ok_or_else(|| "f16_tc x_elems overflow".to_string())?;
                    ptx.f32_to_f16(x_f32, gemm.d_x_f16, x_elems as u64, stream)?;
                }
                return match self.ty {
                    GgmlType::Q4_K => ptx.gemm_q4_k_f16_tc_from_f16_x(
                        cb,
                        self.buf.as_device_ptr(),
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    GgmlType::Q4_0 => ptx.gemm_q4_0_f16_tc_from_f16_x(
                        cb,
                        self.buf.as_device_ptr(),
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    GgmlType::Q8_0 => ptx.gemm_q8_0_f16_tc_from_f16_x(
                        cb,
                        self.buf.as_device_ptr(),
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    GgmlType::Q5_K => ptx.gemm_q5_k_f16_tc_from_f16_x(
                        cb,
                        self.buf.as_device_ptr(),
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    GgmlType::Q6_K => ptx.gemm_q6_k_f16_tc_from_f16_x(
                        cb,
                        self.buf.as_device_ptr(),
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    GgmlType::Q2_0 => ptx.gemm_q2_0_f16_tc_from_f16_x(
                        cb,
                        self.buf.as_device_ptr(),
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    GgmlType::Q2_K => ptx.gemm_q2_k_f16_tc_from_f16_x(
                        cb,
                        self.buf.as_device_ptr(),
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    GgmlType::Q3_K => ptx.gemm_q3_k_f16_tc_from_f16_x(
                        cb,
                        self.buf.as_device_ptr(),
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    GgmlType::IQ1_S => ptx.gemm_iq1_s_f16_tc_from_f16_x(
                        cb,
                        self.buf.as_device_ptr(),
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    GgmlType::IQ1_M => ptx.gemm_iq1_m_f16_tc_from_f16_x(
                        cb,
                        self.buf.as_device_ptr(),
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    GgmlType::IQ2_XXS => ptx.gemm_iq2_xxs_f16_tc_from_f16_x(
                        cb,
                        self.buf.as_device_ptr(),
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    GgmlType::IQ2_XS => ptx.gemm_iq2_xs_f16_tc_from_f16_x(
                        cb,
                        self.buf.as_device_ptr(),
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    GgmlType::IQ2_S => ptx.gemm_iq2_s_f16_tc_from_f16_x(
                        cb,
                        self.buf.as_device_ptr(),
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    GgmlType::IQ3_XXS => ptx.gemm_iq3_xxs_f16_tc_from_f16_x(
                        cb,
                        self.buf.as_device_ptr(),
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    GgmlType::IQ3_S => ptx.gemm_iq3_s_f16_tc_from_f16_x(
                        cb,
                        self.buf.as_device_ptr(),
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    GgmlType::IQ4_XS => ptx.gemm_iq4_xs_f16_tc_from_f16_x(
                        cb,
                        self.buf.as_device_ptr(),
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    _ => Err("unreachable f16_tc dtype".to_string()),
                };
            }
        }
        match self.ty {
            GgmlType::Q4_K => {
                ptx.gemv_q4_k_q8_1(self.buf.as_device_ptr(), x_q8_1, y_f32, m, self.rows, self.cols, stream)
            }
            GgmlType::Q4_0 => {
                if self.is_q4_0_soa {
                    ptx.gemv_q4_0_soa_q8_1(
                        self.buf.as_device_ptr(),
                        x_q8_1,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        stream,
                    )
                } else {
                    ptx.gemv_q4_0_q8_1(
                        self.buf.as_device_ptr(),
                        x_q8_1,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        stream,
                    )
                }
            }
            GgmlType::Q8_0 => {
                ptx.gemv_q8_0_q8_1(self.buf.as_device_ptr(), x_q8_1, y_f32, m, self.rows, self.cols, stream)
            }
            GgmlType::Q5_K => {
                ptx.gemv_q5_k_q8_1(self.buf.as_device_ptr(), x_q8_1, y_f32, m, self.rows, self.cols, stream)
            }
            GgmlType::Q6_K => {
                ptx.gemv_q6_k_q8_1(self.buf.as_device_ptr(), x_q8_1, y_f32, m, self.rows, self.cols, stream)
            }
            GgmlType::Q2_0 => {
                ptx.gemv_q2_0_q8_1(self.buf.as_device_ptr(), x_q8_1, y_f32, m, self.rows, self.cols, stream)
            }
            GgmlType::Q2_K => {
                ptx.gemv_q2_k_q8_1(self.buf.as_device_ptr(), x_q8_1, y_f32, m, self.rows, self.cols, stream)
            }
            GgmlType::Q3_K => {
                ptx.gemv_q3_k_q8_1(self.buf.as_device_ptr(), x_q8_1, y_f32, m, self.rows, self.cols, stream)
            }
            GgmlType::IQ1_S => {
                ptx.gemv_iq1_s_q8_1(self.buf.as_device_ptr(), x_q8_1, y_f32, m, self.rows, self.cols, stream)
            }
            GgmlType::IQ1_M => {
                ptx.gemv_iq1_m_q8_1(self.buf.as_device_ptr(), x_q8_1, y_f32, m, self.rows, self.cols, stream)
            }
            GgmlType::IQ2_XXS => {
                ptx.gemv_iq2_xxs_q8_1(self.buf.as_device_ptr(), x_q8_1, y_f32, m, self.rows, self.cols, stream)
            }
            GgmlType::IQ2_XS => {
                ptx.gemv_iq2_xs_q8_1(self.buf.as_device_ptr(), x_q8_1, y_f32, m, self.rows, self.cols, stream)
            }
            GgmlType::IQ2_S => {
                ptx.gemv_iq2_s_q8_1(self.buf.as_device_ptr(), x_q8_1, y_f32, m, self.rows, self.cols, stream)
            }
            GgmlType::IQ3_XXS => {
                ptx.gemv_iq3_xxs_q8_1(self.buf.as_device_ptr(), x_q8_1, y_f32, m, self.rows, self.cols, stream)
            }
            GgmlType::IQ3_S => {
                ptx.gemv_iq3_s_q8_1(self.buf.as_device_ptr(), x_q8_1, y_f32, m, self.rows, self.cols, stream)
            }
            GgmlType::IQ4_XS => {
                ptx.gemv_iq4_xs_q8_1(self.buf.as_device_ptr(), x_q8_1, y_f32, m, self.rows, self.cols, stream)
            }
            GgmlType::F32 => {
                if x_f32 == 0 {
                    return Err("MuseGpuMatrix::matmul_from_q8_1 F32 requires x_f32 != 0".to_string());
                }
                ptx.gemv_f32(self.buf.as_device_ptr(), x_f32, y_f32, m, self.rows, self.cols, stream)
            }
            other => Err(format!("MuseGpuMatrix unsupported dtype {other:?}")),
        }
    }
}

fn upload_gguf_matrix(
    ctx: &CudaContext,
    stream: &CudaStream,
    m: &GgufModel,
    spec: &MuseTensorSpec,
    vram_used: &mut usize,
    vram_cap: usize,
) -> Result<MuseGpuMatrix, String> {
    let raw = read_tensor_bytes(m, spec)?;
    MuseGpuMatrix::upload_raw(
        ctx,
        stream,
        spec.ggml_type,
        spec.rows,
        spec.cols,
        &raw,
        vram_used,
        vram_cap,
    )
}

pub enum TokenEmbdStorage {
    Gpu {
        buf: CudaBuffer,
        ty: GgmlType,
        embed_code: i32,
        vocab_size: usize,
        hidden_size: usize,
    },
    Host {
        raw: Vec<u8>,
        ty: GgmlType,
        row_bytes: usize,
        vocab_size: usize,
        hidden_size: usize,
    },
}

impl TokenEmbdStorage {
    pub fn lookup_host_into(&self, tok_ids: &[i32], dst: &mut [f32]) -> Result<(), String> {
        let TokenEmbdStorage::Host {
            raw,
            ty,
            row_bytes,
            vocab_size,
            hidden_size,
        } = self
        else {
            return Err("TokenEmbdStorage::lookup_host_into called on GPU storage".to_string());
        };
        let need = tok_ids
            .len()
            .checked_mul(*hidden_size)
            .ok_or_else(|| "token_embd host lookup size overflow".to_string())?;
        if dst.len() < need {
            return Err(format!(
                "token_embd host lookup dst len {} < need {need}",
                dst.len()
            ));
        }
        for (row_idx, &tok) in tok_ids.iter().enumerate() {
            let out_row = &mut dst[row_idx * *hidden_size..(row_idx + 1) * *hidden_size];
            if tok < 0 || (tok as usize) >= *vocab_size {
                out_row.fill(0.0);
                continue;
            }
            let off = (tok as usize)
                .checked_mul(*row_bytes)
                .ok_or_else(|| "token_embd row offset overflow".to_string())?;
            let end = off
                .checked_add(*row_bytes)
                .ok_or_else(|| "token_embd row end overflow".to_string())?;
            if end > raw.len() {
                return Err(format!("token_embd row {tok} out of bounds"));
            }
            dequantize_row_any(*ty, &raw[off..end], out_row)?;
        }
        Ok(())
    }

    #[inline]
    pub fn is_gpu(&self) -> bool {
        matches!(self, Self::Gpu { .. })
    }
}

pub struct MuseGpuLayer {
    pub layer_idx: usize,
    pub is_swa: bool,
    pub attn_norm: CudaBuffer,
    pub post_attention_norm: CudaBuffer,
    pub attn_q: MuseGpuMatrix,
    pub attn_k: MuseGpuMatrix,
    pub attn_v: MuseGpuMatrix,
    pub attn_gate: MuseGpuMatrix,
    pub attn_output: MuseGpuMatrix,
    pub attn_q_norm: CudaBuffer,
    pub attn_k_norm: CudaBuffer,
    pub ffn_norm: CudaBuffer,
    pub post_ffw_norm: CudaBuffer,
    pub ffn_gate: MuseGpuMatrix,
    pub ffn_up: MuseGpuMatrix,
    pub ffn_down: MuseGpuMatrix,
}

pub struct MuseGpuWeights {
    pub token_embd: TokenEmbdStorage,
    pub output: MuseGpuMatrix,
    pub output_norm: CudaBuffer,
    pub layers: Vec<MuseGpuLayer>,
    pub active_weight_bytes: usize,
    pub ortho_proj_layers: Vec<Option<DeviceOrthoProjLayer>>,
    pub ortho_proj_mode: OrthoProjMode,
    pub ortho_proj_hash: u64,
    pub ortho_proj_active_layers: usize,
    pub ortho_proj_vram_bytes: usize,
}

impl MuseGpuWeights {
    pub fn attach_ortho_proj(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        basis: &OrthoProjBasis,
        mode_override: Option<OrthoProjMode>,
        vram_cap_bytes: usize,
    ) -> Result<(), String> {
        let arch = basis.architecture.trim();
        if !arch.is_empty()
            && !arch.eq_ignore_ascii_case("muse-glimmer")
            && !arch.eq_ignore_ascii_case("muse")
            && !arch.eq_ignore_ascii_case("muse_glimmer")
        {
            return Err(format!(
                "MuseGpuWeights::attach_ortho_proj architecture mismatch: expected 'muse-glimmer', got '{arch}'"
            ));
        }
        let d = self.output.cols;
        if basis.hidden_dim != d {
            return Err(format!(
                "MuseGpuWeights::attach_ortho_proj hidden_dim {} != model hidden_size {d}",
                basis.hidden_dim
            ));
        }
        let n_layers = self.layers.len();
        let mut staged: Vec<Option<DeviceOrthoProjLayer>> = (0..n_layers).map(|_| None).collect();
        let mut added_bytes = 0usize;
        let base_vram = self.active_weight_bytes.saturating_sub(self.ortho_proj_vram_bytes);
        let mut active_count = 0usize;
        for (&il, lb) in &basis.layers {
            if il >= n_layers {
                return Err(format!(
                    "MuseGpuWeights::attach_ortho_proj layer {il} out of range 0..{n_layers}"
                ));
            }
            let dev = DeviceOrthoProjLayer::upload(
                ctx,
                stream,
                &lb.basis,
                Some(&lb.thresholds),
                d,
                lb.rank,
            )?;
            let b = dev.vram_bytes();
            added_bytes = added_bytes
                .checked_add(b)
                .ok_or_else(|| "MuseGpuWeights::attach_ortho_proj VRAM overflow".to_string())?;
            if base_vram.saturating_add(added_bytes) > vram_cap_bytes {
                return Err(format!(
                    "MuseGpuWeights::attach_ortho_proj VRAM cap exceeded: need {:.2} MiB > cap {:.2} MiB",
                    base_vram.saturating_add(added_bytes) as f64 / (1024.0 * 1024.0),
                    vram_cap_bytes as f64 / (1024.0 * 1024.0)
                ));
            }
            staged[il] = Some(dev);
            active_count += 1;
        }
        if active_count == 0 {
            return Err("MuseGpuWeights::attach_ortho_proj basis has 0 active layers".to_string());
        }
        stream.synchronize()?;
        self.ortho_proj_layers = staged;
        self.ortho_proj_mode = basis.effective_mode(mode_override);
        self.ortho_proj_hash = basis.proj_hash_u64();
        self.ortho_proj_active_layers = active_count;
        self.active_weight_bytes = base_vram.saturating_add(added_bytes);
        self.ortho_proj_vram_bytes = added_bytes;
        Ok(())
    }

    pub fn clear_ortho_proj(&mut self) {
        for slot in &mut self.ortho_proj_layers {
            *slot = None;
        }
        self.active_weight_bytes = self
            .active_weight_bytes
            .saturating_sub(self.ortho_proj_vram_bytes);
        self.ortho_proj_vram_bytes = 0;
        self.ortho_proj_active_layers = 0;
        self.ortho_proj_hash = 0;
        self.ortho_proj_mode = OrthoProjMode::HalfSpace;
    }
}

pub struct DFlash2GpuLayer {
    pub layer_idx: usize,
    pub attn_norm: CudaBuffer,
    pub ffn_norm: CudaBuffer,
    pub attn_q_norm: CudaBuffer,
    pub attn_k_norm: CudaBuffer,
    pub attn_q: MuseGpuMatrix,
    pub attn_k: MuseGpuMatrix,
    pub attn_v: MuseGpuMatrix,
    pub attn_output: MuseGpuMatrix,
    pub attn_conv_base: CudaBuffer,
    pub attn_conv_proj: MuseGpuMatrix,
    pub ffn_gate: MuseGpuMatrix,
    pub ffn_up: MuseGpuMatrix,
    pub ffn_down: MuseGpuMatrix,
    pub ffn_conv_base: CudaBuffer,
    pub ffn_conv_proj: MuseGpuMatrix,
}

pub struct DFlash2GpuWeights {
    pub cfg: DFlash2Config,
    pub enc_output_norm: CudaBuffer,
    pub output_norm: CudaBuffer,
    pub fc: MuseGpuMatrix,
    pub selector_hidden: MuseGpuMatrix,
    pub selector_predecessor: CudaBuffer,
    pub pred_cb_dtype: i32,
    pub selector_successor: CudaBuffer,
    pub succ_cb_dtype: i32,
    pub layers: Vec<DFlash2GpuLayer>,
    pub weight_bytes: usize,
}

#[allow(clippy::too_many_arguments)]
pub fn load_muse_gpu_weights_from_gguf(
    ctx: &CudaContext,
    stream: &CudaStream,
    m: &GgufModel,
    cfg: &MuseConfig,
    tmap: &MuseTensorMap,
    prefer_gpu_embd: bool,
    vram_used: &mut usize,
    vram_cap: usize,
) -> Result<MuseGpuWeights, String> {
    let vram_start = *vram_used;
    let d = cfg.hidden_size;
    let hd = cfg.head_dim;

    let tok_raw = read_tensor_bytes(m, &tmap.token_embd)?;
    let tok_row_bytes = tmap
        .token_embd
        .ggml_type
        .nbytes(d)
        .map_err(|e| e.to_string())?;
    let embd_policy = MuseTokenEmbdPolicy::from_env()?;
    let host_stage_embd = embd_policy.should_host_stage(
        tmap.token_embd.ggml_type,
        tmap.token_embd.nbytes,
        !prefer_gpu_embd,
    );
    let can_fit_gpu_embd = !host_stage_embd
        && ggml_type_to_embed_code(tmap.token_embd.ggml_type).is_some()
        && vram_used
            .saturating_add(tmap.total_bytes)
            .saturating_add(1536 * 1024 * 1024)
            <= vram_cap;

    let token_embd = if can_fit_gpu_embd {
        let embed_code = ggml_type_to_embed_code(tmap.token_embd.ggml_type)
            .ok_or_else(|| format!("unsupported GPU embed dtype {:?}", tmap.token_embd.ggml_type))?;
        let buf = alloc_tracked(ctx, tok_raw.len(), vram_used, vram_cap)?;
        buf.upload_async(&tok_raw, stream)?;
        TokenEmbdStorage::Gpu {
            buf,
            ty: tmap.token_embd.ggml_type,
            embed_code,
            vocab_size: cfg.vocab_size,
            hidden_size: d,
        }
    } else {
        TokenEmbdStorage::Host {
            raw: tok_raw,
            ty: tmap.token_embd.ggml_type,
            row_bytes: tok_row_bytes,
            vocab_size: cfg.vocab_size,
            hidden_size: d,
        }
    };

    let output = upload_gguf_matrix(ctx, stream, m, &tmap.output, vram_used, vram_cap)?;
    let output_norm = upload_gguf_f32(ctx, stream, m, &tmap.output_norm, d, vram_used, vram_cap)?;

    let mut layers = Vec::with_capacity(cfg.n_layers);
    for lt in &tmap.layers {
        let layer = MuseGpuLayer {
            layer_idx: lt.layer_idx,
            is_swa: lt.is_swa,
            attn_norm: upload_gguf_f32(ctx, stream, m, &lt.attn_norm, d, vram_used, vram_cap)?,
            post_attention_norm: upload_gguf_f32(
                ctx,
                stream,
                m,
                &lt.post_attention_norm,
                d,
                vram_used,
                vram_cap,
            )?,
            attn_q: upload_gguf_matrix(ctx, stream, m, &lt.attn_q, vram_used, vram_cap)?,
            attn_k: upload_gguf_matrix(ctx, stream, m, &lt.attn_k, vram_used, vram_cap)?,
            attn_v: upload_gguf_matrix(ctx, stream, m, &lt.attn_v, vram_used, vram_cap)?,
            attn_gate: upload_gguf_matrix(ctx, stream, m, &lt.attn_gate, vram_used, vram_cap)?,
            attn_output: upload_gguf_matrix(ctx, stream, m, &lt.attn_output, vram_used, vram_cap)?,
            attn_q_norm: upload_gguf_f32(ctx, stream, m, &lt.attn_q_norm, hd, vram_used, vram_cap)?,
            attn_k_norm: upload_gguf_f32(ctx, stream, m, &lt.attn_k_norm, hd, vram_used, vram_cap)?,
            ffn_norm: upload_gguf_f32(ctx, stream, m, &lt.ffn_norm, d, vram_used, vram_cap)?,
            post_ffw_norm: upload_gguf_f32(
                ctx,
                stream,
                m,
                &lt.post_ffw_norm,
                d,
                vram_used,
                vram_cap,
            )?,
            ffn_gate: upload_gguf_matrix(ctx, stream, m, &lt.ffn_gate, vram_used, vram_cap)?,
            ffn_up: upload_gguf_matrix(ctx, stream, m, &lt.ffn_up, vram_used, vram_cap)?,
            ffn_down: upload_gguf_matrix(ctx, stream, m, &lt.ffn_down, vram_used, vram_cap)?,
        };
        layers.push(layer);
    }

    stream.synchronize()?;
    let active_weight_bytes = vram_used.saturating_sub(vram_start);
    let n_layers = layers.len();
    Ok(MuseGpuWeights {
        token_embd,
        output,
        output_norm,
        layers,
        active_weight_bytes,
        ortho_proj_layers: (0..n_layers).map(|_| None).collect(),
        ortho_proj_mode: OrthoProjMode::HalfSpace,
        ortho_proj_hash: 0,
        ortho_proj_active_layers: 0,
        ortho_proj_vram_bytes: 0,
    })
}

fn upload_codebook_buf(
    ctx: &CudaContext,
    stream: &CudaStream,
    m: &GgufModel,
    spec: &MuseTensorSpec,
    vram_used: &mut usize,
    vram_cap: usize,
) -> Result<(CudaBuffer, i32), String> {
    if let Some(code) = dflash2_codebook_dtype(spec.ggml_type) {
        let raw = read_tensor_bytes(m, spec)?;
        let buf = alloc_tracked(ctx, raw.len(), vram_used, vram_cap)?;
        buf.upload_async(&raw, stream)?;
        return Ok((buf, code));
    }
    let nelems = spec
        .rows
        .checked_mul(spec.cols)
        .ok_or_else(|| format!("codebook {} nelems overflow", spec.name))?;
    let f32s = read_tensor_f32_vec(m, spec, nelems)?;
    let buf = upload_f32_vec(ctx, stream, &f32s, vram_used, vram_cap)?;
    Ok((buf, MUSE_DFLASH2_CB_F32))
}

#[allow(clippy::too_many_arguments)]
fn upload_gguf_matrix_q4_0_soa(
    ctx: &CudaContext,
    ptx: &MusePtx,
    stream: &CudaStream,
    m: &GgufModel,
    spec: &MuseTensorSpec,
    vram_used: &mut usize,
    vram_cap: usize,
) -> Result<MuseGpuMatrix, String> {
    let raw = read_tensor_bytes(m, spec)?;
    MuseGpuMatrix::upload_raw_q4_0_soa_inplace(
        ctx,
        ptx,
        stream,
        spec.ggml_type,
        spec.rows,
        spec.cols,
        &raw,
        vram_used,
        vram_cap,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn load_dflash2_gpu_weights_from_gguf(
    ctx: &CudaContext,
    ptx: &MusePtx,
    stream: &CudaStream,
    m: &GgufModel,
    cfg: &DFlash2Config,
    tmap: &DFlash2TensorMap,
    vram_used: &mut usize,
    vram_cap: usize,
) -> Result<DFlash2GpuWeights, String> {
    let vram_start = *vram_used;
    let d = cfg.hidden_size;
    let hd = cfg.head_dim;
    let conv_base_len = d
        .checked_mul(cfg.conv_kernel_size)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| "dflash2 conv_base_len overflow".to_string())?;

    let enc_output_norm =
        upload_gguf_f32(ctx, stream, m, &tmap.enc_output_norm, d, vram_used, vram_cap)?;
    let output_norm =
        upload_gguf_f32(ctx, stream, m, &tmap.output_norm, d, vram_used, vram_cap)?;
    let fc = upload_gguf_matrix_q4_0_soa(ctx, ptx, stream, m, &tmap.fc, vram_used, vram_cap)?;
    let selector_hidden = upload_gguf_matrix_q4_0_soa(
        ctx,
        ptx,
        stream,
        m,
        &tmap.selector_hidden,
        vram_used,
        vram_cap,
    )?;
    let (selector_predecessor, pred_cb_dtype) =
        upload_codebook_buf(ctx, stream, m, &tmap.selector_predecessor, vram_used, vram_cap)?;
    let (selector_successor, succ_cb_dtype) =
        upload_codebook_buf(ctx, stream, m, &tmap.selector_successor, vram_used, vram_cap)?;

    let mut layers = Vec::with_capacity(cfg.n_layers);
    for lt in &tmap.layers {
        layers.push(DFlash2GpuLayer {
            layer_idx: lt.layer_idx,
            attn_norm: upload_gguf_f32(ctx, stream, m, &lt.attn_norm, d, vram_used, vram_cap)?,
            ffn_norm: upload_gguf_f32(ctx, stream, m, &lt.ffn_norm, d, vram_used, vram_cap)?,
            attn_q_norm: upload_gguf_f32(ctx, stream, m, &lt.attn_q_norm, hd, vram_used, vram_cap)?,
            attn_k_norm: upload_gguf_f32(ctx, stream, m, &lt.attn_k_norm, hd, vram_used, vram_cap)?,
            attn_q: upload_gguf_matrix_q4_0_soa(ctx, ptx, stream, m, &lt.attn_q, vram_used, vram_cap)?,
            attn_k: upload_gguf_matrix_q4_0_soa(ctx, ptx, stream, m, &lt.attn_k, vram_used, vram_cap)?,
            attn_v: upload_gguf_matrix_q4_0_soa(ctx, ptx, stream, m, &lt.attn_v, vram_used, vram_cap)?,
            attn_output: upload_gguf_matrix_q4_0_soa(
                ctx,
                ptx,
                stream,
                m,
                &lt.attn_output,
                vram_used,
                vram_cap,
            )?,
            attn_conv_base: upload_gguf_f32(
                ctx,
                stream,
                m,
                &lt.attn_conv_base,
                conv_base_len,
                vram_used,
                vram_cap,
            )?,
            attn_conv_proj: upload_gguf_matrix_q4_0_soa(
                ctx,
                ptx,
                stream,
                m,
                &lt.attn_conv_proj,
                vram_used,
                vram_cap,
            )?,
            ffn_gate: upload_gguf_matrix_q4_0_soa(
                ctx,
                ptx,
                stream,
                m,
                &lt.ffn_gate,
                vram_used,
                vram_cap,
            )?,
            ffn_up: upload_gguf_matrix_q4_0_soa(ctx, ptx, stream, m, &lt.ffn_up, vram_used, vram_cap)?,
            ffn_down: upload_gguf_matrix_q4_0_soa(
                ctx,
                ptx,
                stream,
                m,
                &lt.ffn_down,
                vram_used,
                vram_cap,
            )?,
            ffn_conv_base: upload_gguf_f32(
                ctx,
                stream,
                m,
                &lt.ffn_conv_base,
                conv_base_len,
                vram_used,
                vram_cap,
            )?,
            ffn_conv_proj: upload_gguf_matrix_q4_0_soa(
                ctx,
                ptx,
                stream,
                m,
                &lt.ffn_conv_proj,
                vram_used,
                vram_cap,
            )?,
        });
    }

    stream.synchronize()?;
    let weight_bytes = vram_used.saturating_sub(vram_start);
    Ok(DFlash2GpuWeights {
        cfg: cfg.clone(),
        enc_output_norm,
        output_norm,
        fc,
        selector_hidden,
        selector_predecessor,
        pred_cb_dtype,
        selector_successor,
        succ_cb_dtype,
        layers,
        weight_bytes,
    })
}
