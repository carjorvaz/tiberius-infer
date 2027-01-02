use std::fs::File;
#[cfg(unix)]
use std::os::unix::fs::FileExt;

use ti_cpu::worker_pool::PinnedWorkerPool;
use ti_cuda::cublas::CublasHandle;
use ti_cuda::ffi::CUdeviceptr;
use ti_cuda::{
    CudaBuffer, CudaContext, CudaEvent, CudaPinnedBuffer, CudaStream, CudaVmmChunk, CudaVmmRange,
    DeviceOrthoProjLayer, OrthoProjPtx,
};
use ti_engram::graft::{
    NemoSandAdapterWeights, DS41_ENGRAM_Q8_0_BLOCK_BYTES, DS41_ENGRAM_Q8_0_BLOCK_SIZE,
    DS41_ENGRAM_ROW_DIM,
};
use ti_format::gguf::{GgmlType, GgufModel};
use ti_format::lora::LoraAdapter;
use ti_format::ortho_proj::{OrthoProjBasis, OrthoProjMode};
use ti_format::router_steer::{RouterSteerBias, RouterSteerSpace};
use ti_moe::dax_throttle::DaxThrottleConfig;
use ti_moe::vcache_policy::PromoteCmd;

use crate::config::{
    sparse_wdown_enabled_for_matrix, target_trunk_tensor_dtype, NemoChonkBlockControlTensors,
    NemoChonkConfig, NemoChonkFfnTensors, NemoChonkMixerTensors, NemoChonkTensorMap,
    NemoChonkTensorSpec, NemoChonkTrunkQuant, WDownMatrixKind,
};
use crate::forward_cpu::{
    parse_nemochonk_lora_target, CpuFfnWeights, CpuLoraPair, CpuMixerWeights, LatentMoeCpuWeights,
    NemoChonkCpuModel, NemoChonkLoraTarget, RawWeightMatrix, RoutedExpertsStorage,
};
use crate::ptx::{
    NemoChonkPtx, NC_BLOCK_Q8_1_BYTES, NC_LORA_MAX_RANK, NEMOCHONK_L2_W_TILE_MAX_ELEMS,
};
use crate::quants::{
    dequantize_row_any, quantize_bf16_matrix_to_q8_0_parallel, quantize_matrix_to_q4_k_parallel,
};
use crate::repack_r4::{
    col_major_mxfp4_bytes, r4_matrix_bytes, repack_bf16_to_col_major_parallel,
    repack_q4_k_to_col_major_parallel, repack_q8_0_to_col_major_parallel,
    unrepack_col_major_mxfp4_wdown_into, unrepack_col_major_mxfp4_wdown_parallel,
    unrepack_mxfp4_from_r4_parallel, NemochonkCpuArena, OptaneDaxDirectStore,
};
use crate::vcache::NemoChonkVcache;

#[derive(Clone, Copy, Debug)]
pub enum SharedF16X {
    None,
    OnePass(CUdeviceptr),
    Split2 { hi: CUdeviceptr, lo: CUdeviceptr },
}

pub struct GpuGemmCtx<'a> {
    pub cublas: Option<&'a CublasHandle>,
    pub d_w_f16: CUdeviceptr,
    pub d_x_f16: CUdeviceptr,
    pub w_f16_max_elems: usize,
    pub x_f16_max_elems: usize,
}

pub const DEFAULT_TC_W_STAGE_ELEMS: usize = NEMOCHONK_L2_W_TILE_MAX_ELEMS;

pub fn max_trunk_gemm_weight_elems(cfg: &NemoChonkConfig) -> usize {
    let d = cfg.n_embd;
    let max_dense_ff = cfg
        .feed_forward_length
        .iter()
        .copied()
        .max()
        .unwrap_or(0);
    let max_exp_ff = cfg
        .expert_feed_forward_length
        .iter()
        .copied()
        .max()
        .unwrap_or(0);
    let q_gdp = cfg.gdp_q_dim().saturating_mul(d);
    let k_gdp = cfg.gdp_k_dim().saturating_mul(d);
    let v_gdp = cfg.gdp_v_dim().saturating_mul(d);
    let o_gdp = cfg.ssm_inner_size.saturating_mul(d);
    let q_mqa = cfg.n_head.saturating_mul(cfg.head_dim).saturating_mul(d);
    let o_mqa = cfg
        .n_head
        .saturating_mul(cfg.value_head_dim)
        .saturating_mul(d);
    let dense = max_dense_ff.saturating_mul(d);
    let shexp = max_exp_ff.saturating_mul(d);
    let mtp_eh = d.saturating_mul(2 * d);
    let max_k = d
        .max(2 * d)
        .max(max_dense_ff)
        .max(max_exp_ff)
        .max(cfg.ssm_inner_size)
        .max(cfg.n_head.saturating_mul(cfg.value_head_dim));
    let min_tile = max_k.saturating_mul(16);
    q_gdp
        .max(k_gdp)
        .max(v_gdp)
        .max(o_gdp)
        .max(q_mqa)
        .max(o_mqa)
        .max(dense)
        .max(shexp)
        .max(mtp_eh)
        .min(DEFAULT_TC_W_STAGE_ELEMS)
        .max(min_tile)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuMatrixLayout {
    RowMajor,
    ColMajor,
}

pub struct GpuMatrix {
    pub buf: CudaBuffer,
    pub ty: GgmlType,
    pub layout: GpuMatrixLayout,
    pub rows: usize,
    pub cols: usize,
}

impl GpuMatrix {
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
        let (store_ty, upload_bytes) = prepare_gpu_matrix_bytes(ty, rows, cols, raw)?;
        let buf = alloc_tracked(ctx, upload_bytes.as_slice().len(), vram_used, vram_cap)?;
        buf.upload_async(upload_bytes.as_slice(), stream)?;
        Ok(Self {
            buf,
            ty: store_ty,
            layout: GpuMatrixLayout::RowMajor,
            rows,
            cols,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_raw_staged(
        ctx: &CudaContext,
        stream: &CudaStream,
        ty: GgmlType,
        rows: usize,
        cols: usize,
        raw: &[u8],
        staging: &mut PinnedUploadStaging,
        vram_used: &mut usize,
        vram_cap: usize,
    ) -> Result<Self, String> {
        let (store_ty, upload_bytes) = prepare_gpu_matrix_bytes(ty, rows, cols, raw)?;
        let slice = upload_bytes.as_slice();
        let buf = alloc_tracked(ctx, slice.len(), vram_used, vram_cap)?;
        staging.upload_bytes(&buf, 0, slice, stream)?;
        Ok(Self {
            buf,
            ty: store_ty,
            layout: GpuMatrixLayout::RowMajor,
            rows,
            cols,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_col_major(
        ctx: &CudaContext,
        stream: &CudaStream,
        ty: GgmlType,
        rows: usize,
        cols: usize,
        raw: &[u8],
        pool: Option<&PinnedWorkerPool>,
        vram_used: &mut usize,
        vram_cap: usize,
    ) -> Result<Self, String> {
        let col_bytes_opt = match ty {
            GgmlType::Q8_0 if cols > 0 && cols % 32 == 0 => {
                Some(repack_q8_0_to_col_major_parallel(raw, rows, cols, pool)?)
            }
            GgmlType::Q4_K if cols > 0 && cols % 256 == 0 => {
                Some(repack_q4_k_to_col_major_parallel(raw, rows, cols, pool)?)
            }
            GgmlType::BF16 if cols > 0 && cols % 32 == 0 => {
                Some(repack_bf16_to_col_major_parallel(raw, rows, cols, pool)?)
            }
            _ => None,
        };
        if let Some(col_bytes) = col_bytes_opt {
            let buf = alloc_tracked(ctx, col_bytes.len(), vram_used, vram_cap)?;
            buf.upload_async(&col_bytes, stream)?;
            return Ok(Self {
                buf,
                ty,
                layout: GpuMatrixLayout::ColMajor,
                rows,
                cols,
            });
        }
        Self::upload_raw(ctx, stream, ty, rows, cols, raw, vram_used, vram_cap)
    }

    pub fn gemv(
        &self,
        ptx: &NemoChonkPtx,
        x_f32: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if self.layout != GpuMatrixLayout::RowMajor {
            return Err(format!(
                "GpuMatrix::gemv requires RowMajor layout, got {:?}",
                self.layout
            ));
        }
        match self.ty {
            GgmlType::BF16 => {
                ptx.gemv_bf16(self.buf.as_device_ptr(), x_f32, y_f32, m, self.rows, self.cols, stream)
            }
            GgmlType::F32 => {
                ptx.gemv_f32(self.buf.as_device_ptr(), x_f32, y_f32, m, self.rows, self.cols, stream)
            }
            GgmlType::Q8_0 => {
                if x_q8_1 == 0 {
                    return Err("GpuMatrix::gemv Q8_0 requires non-null x_q8_1 buffer".to_string());
                }
                ptx.quantize_q8_1(x_f32, x_q8_1, m, self.cols, stream)?;
                ptx.gemv_q8_0(self.buf.as_device_ptr(), x_q8_1, y_f32, m, self.rows, self.cols, stream)
            }
            GgmlType::Q4_K => {
                if x_q8_1 == 0 {
                    return Err("GpuMatrix::gemv Q4_K requires non-null x_q8_1 buffer".to_string());
                }
                ptx.quantize_q8_1(x_f32, x_q8_1, m, self.cols, stream)?;
                ptx.gemv_q4_k(self.buf.as_device_ptr(), x_q8_1, y_f32, m, self.rows, self.cols, stream)
            }
            other => Err(format!("GpuMatrix::gemv unsupported dtype {other:?}")),
        }
    }

    pub fn gemv_relu2(
        &self,
        ptx: &NemoChonkPtx,
        x_f32: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        clamp: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        match self.ty {
            GgmlType::BF16 => ptx.gemv_bf16_relu2(
                self.buf.as_device_ptr(),
                x_f32,
                y_f32,
                m,
                self.rows,
                self.cols,
                clamp,
                stream,
            ),
            GgmlType::Q8_0 => {
                if x_q8_1 == 0 {
                    return Err(
                        "GpuMatrix::gemv_relu2 Q8_0 requires non-null x_q8_1 buffer".to_string()
                    );
                }
                ptx.quantize_q8_1(x_f32, x_q8_1, m, self.cols, stream)?;
                ptx.gemv_q8_0_relu2(
                    self.buf.as_device_ptr(),
                    x_q8_1,
                    y_f32,
                    m,
                    self.rows,
                    self.cols,
                    clamp,
                    stream,
                )
            }
            GgmlType::Q4_K => {
                if x_q8_1 == 0 {
                    return Err(
                        "GpuMatrix::gemv_relu2 Q4_K requires non-null x_q8_1 buffer".to_string()
                    );
                }
                ptx.quantize_q8_1(x_f32, x_q8_1, m, self.cols, stream)?;
                ptx.gemv_q4_k_relu2(
                    self.buf.as_device_ptr(),
                    x_q8_1,
                    y_f32,
                    m,
                    self.rows,
                    self.cols,
                    clamp,
                    stream,
                )
            }
            GgmlType::F32 => {
                ptx.gemv_f32(
                    self.buf.as_device_ptr(),
                    x_f32,
                    y_f32,
                    m,
                    self.rows,
                    self.cols,
                    stream,
                )?;
                ptx.relu2_tanh16_f32(y_f32, y_f32, m.saturating_mul(self.rows), clamp, stream)
            }
            other => Err(format!("GpuMatrix::gemv_relu2 unsupported dtype {other:?}")),
        }
    }

    pub fn gemv_from_q8_1(
        &self,
        ptx: &NemoChonkPtx,
        x_f32: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        match self.ty {
            GgmlType::Q8_0 => {
                if x_q8_1 == 0 {
                    return Err(
                        "GpuMatrix::gemv_from_q8_1 Q8_0 requires non-null x_q8_1 buffer"
                            .to_string(),
                    );
                }
                ptx.gemv_q8_0_from_q8_1(
                    self.buf.as_device_ptr(),
                    x_q8_1,
                    y_f32,
                    m,
                    self.rows,
                    self.cols,
                    stream,
                )
            }
            GgmlType::Q4_K => {
                if x_q8_1 == 0 {
                    return Err(
                        "GpuMatrix::gemv_from_q8_1 Q4_K requires non-null x_q8_1 buffer"
                            .to_string(),
                    );
                }
                ptx.gemv_q4_k_from_q8_1(
                    self.buf.as_device_ptr(),
                    x_q8_1,
                    y_f32,
                    m,
                    self.rows,
                    self.cols,
                    stream,
                )
            }
            GgmlType::BF16 => ptx.gemv_bf16(
                self.buf.as_device_ptr(),
                x_f32,
                y_f32,
                m,
                self.rows,
                self.cols,
                stream,
            ),
            GgmlType::F32 => ptx.gemv_f32(
                self.buf.as_device_ptr(),
                x_f32,
                y_f32,
                m,
                self.rows,
                self.cols,
                stream,
            ),
            other => Err(format!("GpuMatrix::gemv_from_q8_1 unsupported dtype {other:?}")),
        }
    }

    pub fn gemv_relu2_from_q8_1(
        &self,
        ptx: &NemoChonkPtx,
        x_f32: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        clamp: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        match self.ty {
            GgmlType::Q8_0 => {
                if x_q8_1 == 0 {
                    return Err(
                        "GpuMatrix::gemv_relu2_from_q8_1 Q8_0 requires non-null x_q8_1 buffer"
                            .to_string(),
                    );
                }
                ptx.gemv_q8_0_relu2_from_q8_1(
                    self.buf.as_device_ptr(),
                    x_q8_1,
                    y_f32,
                    m,
                    self.rows,
                    self.cols,
                    clamp,
                    stream,
                )
            }
            GgmlType::Q4_K => {
                if x_q8_1 == 0 {
                    return Err(
                        "GpuMatrix::gemv_relu2_from_q8_1 Q4_K requires non-null x_q8_1 buffer"
                            .to_string(),
                    );
                }
                ptx.gemv_q4_k_relu2_from_q8_1(
                    self.buf.as_device_ptr(),
                    x_q8_1,
                    y_f32,
                    m,
                    self.rows,
                    self.cols,
                    clamp,
                    stream,
                )
            }
            _ => self.gemv_relu2(ptx, x_f32, x_q8_1, y_f32, m, clamp, stream),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_prefix_from_q8_1(
        &self,
        ptx: &NemoChonkPtx,
        x_f32: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        x_q8_prequant: bool,
        y_f32: CUdeviceptr,
        m: usize,
        rows_limit: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if rows_limit == 0 || rows_limit > self.rows {
            return Err(format!(
                "GpuMatrix::gemv_prefix_from_q8_1 rows_limit {rows_limit} out of 1..={}",
                self.rows
            ));
        }
        match self.ty {
            GgmlType::Q8_0 => {
                if x_q8_1 == 0 {
                    return Err(
                        "GpuMatrix::gemv_prefix_from_q8_1 Q8_0 requires non-null x_q8_1 buffer"
                            .to_string(),
                    );
                }
                if !x_q8_prequant {
                    ptx.quantize_q8_1(x_f32, x_q8_1, m, self.cols, stream)?;
                }
                ptx.gemv_q8_0_from_q8_1(
                    self.buf.as_device_ptr(),
                    x_q8_1,
                    y_f32,
                    m,
                    rows_limit,
                    self.cols,
                    stream,
                )
            }
            GgmlType::Q4_K => {
                if x_q8_1 == 0 {
                    return Err(
                        "GpuMatrix::gemv_prefix_from_q8_1 Q4_K requires non-null x_q8_1 buffer"
                            .to_string(),
                    );
                }
                if !x_q8_prequant {
                    ptx.quantize_q8_1(x_f32, x_q8_1, m, self.cols, stream)?;
                }
                ptx.gemv_q4_k_from_q8_1(
                    self.buf.as_device_ptr(),
                    x_q8_1,
                    y_f32,
                    m,
                    rows_limit,
                    self.cols,
                    stream,
                )
            }
            GgmlType::BF16 => ptx.gemv_bf16(
                self.buf.as_device_ptr(),
                x_f32,
                y_f32,
                m,
                rows_limit,
                self.cols,
                stream,
            ),
            GgmlType::F32 => ptx.gemv_f32(
                self.buf.as_device_ptr(),
                x_f32,
                y_f32,
                m,
                rows_limit,
                self.cols,
                stream,
            ),
            other => Err(format!(
                "GpuMatrix::gemv_prefix_from_q8_1 unsupported dtype {other:?}"
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_shortlist_from_q8_1(
        &self,
        ptx: &NemoChonkPtx,
        x_f32: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        x_q8_prequant: bool,
        d_shortlist_ids: CUdeviceptr,
        shortlist_n: usize,
        y_f32: CUdeviceptr,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if shortlist_n == 0 {
            return Err("GpuMatrix::gemv_shortlist_from_q8_1 requires shortlist_n > 0".to_string());
        }
        match self.ty {
            GgmlType::Q8_0 => {
                if x_q8_1 == 0 {
                    return Err(
                        "GpuMatrix::gemv_shortlist_from_q8_1 Q8_0 requires non-null x_q8_1 buffer"
                            .to_string(),
                    );
                }
                if !x_q8_prequant {
                    ptx.quantize_q8_1(x_f32, x_q8_1, m, self.cols, stream)?;
                }
                ptx.lm_head_shortlist_q8_0(
                    self.buf.as_device_ptr(),
                    x_q8_1,
                    d_shortlist_ids,
                    y_f32,
                    m,
                    shortlist_n,
                    self.rows,
                    self.cols,
                    stream,
                )
            }
            GgmlType::Q4_K => {
                if x_q8_1 == 0 {
                    return Err(
                        "GpuMatrix::gemv_shortlist_from_q8_1 Q4_K requires non-null x_q8_1 buffer"
                            .to_string(),
                    );
                }
                if !x_q8_prequant {
                    ptx.quantize_q8_1(x_f32, x_q8_1, m, self.cols, stream)?;
                }
                ptx.lm_head_shortlist_q4_k(
                    self.buf.as_device_ptr(),
                    x_q8_1,
                    d_shortlist_ids,
                    y_f32,
                    m,
                    shortlist_n,
                    self.rows,
                    self.cols,
                    stream,
                )
            }
            GgmlType::BF16 => ptx.lm_head_shortlist_bf16(
                self.buf.as_device_ptr(),
                x_f32,
                d_shortlist_ids,
                y_f32,
                m,
                shortlist_n,
                self.rows,
                self.cols,
                stream,
            ),
            GgmlType::F32 => ptx.lm_head_shortlist_f32(
                self.buf.as_device_ptr(),
                x_f32,
                d_shortlist_ids,
                y_f32,
                m,
                shortlist_n,
                self.rows,
                self.cols,
                stream,
            ),
            other => Err(format!(
                "GpuMatrix::gemv_shortlist_from_q8_1 unsupported dtype {other:?}"
            )),
        }
    }

    #[inline]
    pub fn uses_q8_1_act(&self) -> bool {
        matches!(self.ty, GgmlType::Q8_0 | GgmlType::Q4_K)
    }

    #[inline]
    pub fn can_use_tc(&self, gemm: &GpuGemmCtx<'_>, m: usize) -> bool {
        let dtype_ok = match self.ty {
            GgmlType::BF16 | GgmlType::Q8_0 => true,
            GgmlType::Q4_K => self.cols % 256 == 0,
            _ => false,
        };
        m >= 16
            && self.rows >= 64
            && self.cols >= 64
            && dtype_ok
            && gemm.cublas.is_some()
            && gemm.d_w_f16 != 0
            && gemm.d_x_f16 != 0
            && gemm.w_f16_max_elems >= self.cols
            && m.saturating_mul(self.cols) <= gemm.x_f16_max_elems
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_or_gemv_from_shared(
        &self,
        ptx: &NemoChonkPtx,
        gemm: &GpuGemmCtx<'_>,
        x_f32: CUdeviceptr,
        shared_f16: SharedF16X,
        x_q8_1: CUdeviceptr,
        x_q8_prequant: bool,
        y_f32: CUdeviceptr,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if self.can_use_tc(gemm, m) {
            if let Some(cb) = gemm.cublas {
                return match (self.ty, shared_f16) {
                    (GgmlType::Q8_0, SharedF16X::OnePass(x_f16)) if x_f16 != 0 => {
                        ptx.gemm_q8_0_tc_1pass_from_f16_x(
                            cb,
                            self.buf.as_device_ptr(),
                            x_f16,
                            gemm.d_w_f16,
                            y_f32,
                            m,
                            self.rows,
                            self.cols,
                            gemm.w_f16_max_elems,
                            stream,
                        )
                    }
                    (GgmlType::Q8_0, SharedF16X::Split2 { hi, lo }) if hi != 0 && lo != 0 => {
                        ptx.gemm_q8_0_tc_split2_from_f16_x(
                            cb,
                            self.buf.as_device_ptr(),
                            hi,
                            lo,
                            gemm.d_w_f16,
                            y_f32,
                            m,
                            self.rows,
                            self.cols,
                            gemm.w_f16_max_elems,
                            stream,
                        )
                    }
                    (GgmlType::Q8_0, _) => ptx.gemm_q8_0_tc_1pass(
                        cb,
                        self.buf.as_device_ptr(),
                        x_f32,
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    (GgmlType::Q4_K, SharedF16X::OnePass(x_f16)) if x_f16 != 0 => {
                        ptx.gemm_q4_k_tc_1pass_from_f16_x(
                            cb,
                            self.buf.as_device_ptr(),
                            x_f16,
                            gemm.d_w_f16,
                            y_f32,
                            m,
                            self.rows,
                            self.cols,
                            gemm.w_f16_max_elems,
                            stream,
                        )
                    }
                    (GgmlType::Q4_K, SharedF16X::Split2 { hi, lo }) if hi != 0 && lo != 0 => {
                        ptx.gemm_q4_k_tc_split2_from_f16_x(
                            cb,
                            self.buf.as_device_ptr(),
                            hi,
                            lo,
                            gemm.d_w_f16,
                            y_f32,
                            m,
                            self.rows,
                            self.cols,
                            gemm.w_f16_max_elems,
                            stream,
                        )
                    }
                    (GgmlType::Q4_K, _) => ptx.gemm_q4_k_tc_1pass(
                        cb,
                        self.buf.as_device_ptr(),
                        x_f32,
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    (GgmlType::BF16, SharedF16X::Split2 { hi, lo }) if hi != 0 && lo != 0 => {
                        ptx.gemm_bf16_tc_split2_from_f16_x(
                            cb,
                            self.buf.as_device_ptr(),
                            hi,
                            lo,
                            gemm.d_w_f16,
                            y_f32,
                            m,
                            self.rows,
                            self.cols,
                            gemm.w_f16_max_elems,
                            stream,
                        )
                    }
                    (GgmlType::BF16, _) => ptx.gemm_bf16_tc(
                        cb,
                        self.buf.as_device_ptr(),
                        x_f32,
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    _ => self.gemv(ptx, x_f32, x_q8_1, y_f32, m, stream),
                };
            }
        }
        if x_q8_prequant && self.uses_q8_1_act() {
            self.gemv_from_q8_1(ptx, x_f32, x_q8_1, y_f32, m, stream)
        } else {
            self.gemv(ptx, x_f32, x_q8_1, y_f32, m, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_or_gemv(
        &self,
        ptx: &NemoChonkPtx,
        gemm: &GpuGemmCtx<'_>,
        x_f32: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if self.can_use_tc(gemm, m) {
            if let Some(cb) = gemm.cublas {
                return match self.ty {
                    GgmlType::BF16 => ptx.gemm_bf16_tc(
                        cb,
                        self.buf.as_device_ptr(),
                        x_f32,
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    GgmlType::Q8_0 => ptx.gemm_q8_0_tc_1pass(
                        cb,
                        self.buf.as_device_ptr(),
                        x_f32,
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    GgmlType::Q4_K => ptx.gemm_q4_k_tc_1pass(
                        cb,
                        self.buf.as_device_ptr(),
                        x_f32,
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    _ => self.gemv(ptx, x_f32, x_q8_1, y_f32, m, stream),
                };
            }
        }
        self.gemv(ptx, x_f32, x_q8_1, y_f32, m, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_or_gemv_from_q8_1(
        &self,
        ptx: &NemoChonkPtx,
        gemm: &GpuGemmCtx<'_>,
        x_f32: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        x_q8_prequant: bool,
        y_f32: CUdeviceptr,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if !self.can_use_tc(gemm, m) && x_q8_prequant && self.uses_q8_1_act() {
            self.gemv_from_q8_1(ptx, x_f32, x_q8_1, y_f32, m, stream)
        } else {
            self.gemm_or_gemv(ptx, gemm, x_f32, x_q8_1, y_f32, m, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_or_gemv_relu2(
        &self,
        ptx: &NemoChonkPtx,
        gemm: &GpuGemmCtx<'_>,
        x_f32: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        clamp: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if self.can_use_tc(gemm, m) {
            if let Some(cb) = gemm.cublas {
                return match self.ty {
                    GgmlType::BF16 => ptx.gemm_bf16_relu2_tc(
                        cb,
                        self.buf.as_device_ptr(),
                        x_f32,
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        clamp,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    GgmlType::Q8_0 => ptx.gemm_q8_0_relu2_tc_1pass(
                        cb,
                        self.buf.as_device_ptr(),
                        x_f32,
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        clamp,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    GgmlType::Q4_K => ptx.gemm_q4_k_relu2_tc_1pass(
                        cb,
                        self.buf.as_device_ptr(),
                        x_f32,
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        clamp,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    _ => self.gemv_relu2(ptx, x_f32, x_q8_1, y_f32, m, clamp, stream),
                };
            }
        }
        self.gemv_relu2(ptx, x_f32, x_q8_1, y_f32, m, clamp, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_or_sparse_gemv(
        &self,
        ptx: &NemoChonkPtx,
        gemm: &GpuGemmCtx<'_>,
        x_f32: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        d_mid_mask: CUdeviceptr,
        d_union_mask: CUdeviceptr,
        d_sum_y_sub: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if self.layout == GpuMatrixLayout::RowMajor {
            return self.gemm_or_gemv(ptx, gemm, x_f32, x_q8_1, y_f32, m, stream);
        }
        if m == 0 || self.rows == 0 || self.cols == 0 {
            return Ok(());
        }
        if self.can_use_tc(gemm, m) {
            if let Some(cb) = gemm.cublas {
                return match self.ty {
                    GgmlType::Q8_0 => ptx.gemm_col_q8_0_tc_1pass(
                        cb,
                        self.buf.as_device_ptr(),
                        x_f32,
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    GgmlType::Q4_K => ptx.gemm_col_q4_k_tc_1pass(
                        cb,
                        self.buf.as_device_ptr(),
                        x_f32,
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    GgmlType::BF16 => ptx.gemm_col_bf16_tc(
                        cb,
                        self.buf.as_device_ptr(),
                        x_f32,
                        gemm.d_x_f16,
                        gemm.d_w_f16,
                        y_f32,
                        m,
                        self.rows,
                        self.cols,
                        gemm.w_f16_max_elems,
                        stream,
                    ),
                    other => Err(format!(
                        "GpuMatrix::gemm_or_sparse_gemv ColMajor unsupported dtype {other:?}"
                    )),
                };
            }
        }
        if d_union_mask == 0 {
            return Err(
                "GpuMatrix::gemm_or_sparse_gemv ColMajor requires non-null d_union_mask".to_string(),
            );
        }
        if self.ty == GgmlType::Q4_K && d_sum_y_sub == 0 {
            return Err(
                "GpuMatrix::gemm_or_sparse_gemv ColMajor Q4_K requires non-null d_sum_y_sub"
                    .to_string(),
            );
        }
        let mut m0 = 0usize;
        while m0 < m {
            let mc = (m - m0).min(8);
            let x_off = m0
                .checked_mul(self.cols)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| "GpuMatrix::gemm_or_sparse_gemv x offset overflow".to_string())?;
            let y_off = m0
                .checked_mul(self.rows)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| "GpuMatrix::gemm_or_sparse_gemv y offset overflow".to_string())?;
            let x_ptr = x_f32 + x_off as u64;
            let y_ptr = y_f32 + y_off as u64;
            let sum_ptr = if self.ty == GgmlType::Q4_K {
                d_sum_y_sub
            } else {
                0
            };
            ptx.relu2_build_mask_f32(
                x_ptr,
                d_mid_mask,
                d_union_mask,
                sum_ptr,
                mc,
                self.cols,
                stream,
            )?;
            match self.ty {
                GgmlType::Q8_0 => ptx.gemv_col_q8_0_sparse_f32(
                    self.buf.as_device_ptr(),
                    x_ptr,
                    d_union_mask,
                    y_ptr,
                    mc,
                    self.rows,
                    self.cols,
                    stream,
                )?,
                GgmlType::Q4_K => ptx.gemv_col_q4_k_sparse_f32(
                    self.buf.as_device_ptr(),
                    x_ptr,
                    d_union_mask,
                    d_sum_y_sub,
                    y_ptr,
                    mc,
                    self.rows,
                    self.cols,
                    stream,
                )?,
                GgmlType::BF16 => ptx.gemv_col_bf16_sparse_f32(
                    self.buf.as_device_ptr(),
                    x_ptr,
                    d_union_mask,
                    y_ptr,
                    mc,
                    self.rows,
                    self.cols,
                    stream,
                )?,
                other => {
                    return Err(format!(
                        "GpuMatrix::gemm_or_sparse_gemv ColMajor unsupported dtype {other:?}"
                    ));
                }
            }
            m0 += mc;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_or_gemv_relu2_from_q8_1(
        &self,
        ptx: &NemoChonkPtx,
        gemm: &GpuGemmCtx<'_>,
        x_f32: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        x_q8_prequant: bool,
        y_f32: CUdeviceptr,
        m: usize,
        clamp: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if !self.can_use_tc(gemm, m) && x_q8_prequant && self.uses_q8_1_act() {
            self.gemv_relu2_from_q8_1(ptx, x_f32, x_q8_1, y_f32, m, clamp, stream)
        } else {
            self.gemm_or_gemv_relu2(ptx, gemm, x_f32, x_q8_1, y_f32, m, clamp, stream)
        }
    }
}

pub struct GpuLoraPair {
    pub a: CudaBuffer,
    pub b_t: CudaBuffer,
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
}

impl GpuLoraPair {
    pub fn upload_f32(
        ctx: &CudaContext,
        stream: &CudaStream,
        rank: usize,
        in_dim: usize,
        out_dim: usize,
        a: &[f32],
        b_t: &[f32],
        vram_used: &mut usize,
        vram_cap: usize,
    ) -> Result<Self, String> {
        if rank == 0 || rank > NC_LORA_MAX_RANK {
            return Err(format!(
                "GpuLoraPair rank {rank} must be in 1..={NC_LORA_MAX_RANK}"
            ));
        }
        if a.len() != rank.saturating_mul(in_dim) {
            return Err(format!(
                "GpuLoraPair A len {} != rank*in_dim {}",
                a.len(),
                rank.saturating_mul(in_dim)
            ));
        }
        if b_t.len() != rank.saturating_mul(out_dim) {
            return Err(format!(
                "GpuLoraPair B_T len {} != rank*out_dim {}",
                b_t.len(),
                rank.saturating_mul(out_dim)
            ));
        }
        let a_buf = upload_f32_vec(ctx, stream, a, vram_used, vram_cap)?;
        let bt_buf = upload_f32_vec(ctx, stream, b_t, vram_used, vram_cap)?;
        Ok(Self {
            a: a_buf,
            b_t: bt_buf,
            rank,
            in_dim,
            out_dim,
        })
    }

    #[inline]
    pub fn apply_f32(
        &self,
        ptx: &NemoChonkPtx,
        x_f32: CUdeviceptr,
        y_f32: CUdeviceptr,
        d_row_scales: CUdeviceptr,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        ptx.lora_add_r8_f32(
            self.a.as_device_ptr(),
            self.b_t.as_device_ptr(),
            x_f32,
            y_f32,
            d_row_scales,
            m,
            self.in_dim,
            self.out_dim,
            self.rank,
            stream,
        )
    }
}

pub struct GpuGdpWeights {
    pub attn_q: GpuMatrix,
    pub attn_k: GpuMatrix,
    pub attn_v: GpuMatrix,
    pub attn_output: GpuMatrix,
    pub attn_output_lora: Option<GpuLoraPair>,
    pub attn_gate: GpuMatrix,
    pub ssm_conv1d: CudaBuffer,
    pub ssm_alpha: GpuMatrix,
    pub ssm_beta: GpuMatrix,
    pub ssm_a: CudaBuffer,
    pub ssm_dt_bias: CudaBuffer,
    pub ssm_norm: CudaBuffer,
}

pub struct GpuMqaDsaWeights {
    pub attn_q: GpuMatrix,
    pub attn_k: GpuMatrix,
    pub attn_v: GpuMatrix,
    pub attn_output: GpuMatrix,
    pub attn_output_lora: Option<GpuLoraPair>,
    pub idx_q_norm_w: CudaBuffer,
    pub idx_q_norm_b: CudaBuffer,
    pub idx_k_norm_w: CudaBuffer,
    pub idx_k_norm_b: CudaBuffer,
    pub idx_attn_q_b: GpuMatrix,
    pub idx_attn_k: GpuMatrix,
    pub idx_proj: GpuMatrix,
}

pub enum GpuMixerWeights {
    Gdp(GpuGdpWeights),
    MqaDsa(GpuMqaDsaWeights),
}

pub struct GpuLatentMoeWeights {
    pub layer_idx: usize,
    pub moe_idx: usize,
    pub expert_ff: usize,
    pub ffn_norm: CudaBuffer,
    pub ffn_pre_exp_norm: Option<CudaBuffer>,
    pub ffn_gate_inp: GpuMatrix,
    pub exp_probs_b: CudaBuffer,
    pub ffn_latent_down: GpuMatrix,
    pub ffn_latent_up: GpuMatrix,
    pub ffn_latent_up_lora: Option<GpuLoraPair>,
    pub ffn_routed_norm: CudaBuffer,
    pub ffn_up_shexp: GpuMatrix,
    pub ffn_down_shexp: GpuMatrix,
    pub ffn_down_shexp_lora: Option<GpuLoraPair>,
    pub router_steer_bias: Option<CudaBuffer>,
    pub router_steer_logit_space: bool,
}

pub enum GpuFfnWeights {
    None,
    Dense {
        inter_dim: usize,
        ffn_norm: CudaBuffer,
        ffn_up: GpuMatrix,
        ffn_down: GpuMatrix,
    },
    LatentMoE(GpuLatentMoeWeights),
}

pub struct GpuWideResFfn {
    pub hc_ffn_read: CudaBuffer,
    pub hc_ffn_write: CudaBuffer,
    pub hc_ffn_mix: CudaBuffer,
}

pub struct GpuTrunkLayer {
    pub layer_idx: usize,
    pub attn_norm: CudaBuffer,
    pub hc_attn_read: CudaBuffer,
    pub hc_attn_write: CudaBuffer,
    pub hc_attn_mix: CudaBuffer,
    pub hc_ffn: Option<GpuWideResFfn>,
    pub hc_moe_read: Option<CudaBuffer>,
    pub mixer: GpuMixerWeights,
    pub ffn: GpuFfnWeights,
}

pub struct GpuMtpWeights {
    pub layer_idx: usize,
    pub nextn_eh_proj: GpuMatrix,
    pub nextn_enorm: CudaBuffer,
    pub nextn_hnorm: CudaBuffer,
    pub nextn_shared_head_norm: CudaBuffer,
    pub attn_norm: CudaBuffer,
    pub mixer: GpuMqaDsaWeights,
    pub moe: GpuLatentMoeWeights,
}

pub enum GpuPoolSlab {
    Eager(CudaBuffer),
    Vmm(CudaVmmRange),
}

impl GpuPoolSlab {
    #[inline]
    pub fn as_device_ptr(&self) -> CUdeviceptr {
        match self {
            Self::Eager(b) => b.as_device_ptr(),
            Self::Vmm(r) => r.as_device_ptr(),
        }
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        match self {
            Self::Eager(b) => b.bytes(),
            Self::Vmm(r) => r.mapped_bytes(),
        }
    }

    #[inline]
    pub fn is_vmm(&self) -> bool {
        matches!(self, Self::Vmm(_))
    }

    #[inline]
    pub fn vmm_mapped_chunks(&self) -> usize {
        match self {
            Self::Eager(_) => 0,
            Self::Vmm(r) => r.mapped_chunks(),
        }
    }

    #[inline]
    pub fn vmm_capacity_chunks(&self) -> usize {
        match self {
            Self::Eager(_) => 0,
            Self::Vmm(r) => r.capacity_chunks(),
        }
    }

    #[inline]
    pub fn upload_at_async<T>(
        &self,
        byte_offset: usize,
        src: &[T],
        stream: &CudaStream,
    ) -> Result<(), String> {
        match self {
            Self::Eager(b) => b.upload_at_async(byte_offset, src, stream),
            Self::Vmm(r) => r.upload_at_async(byte_offset, src, stream),
        }
    }

    #[inline]
    pub fn download_at_async<T>(
        &self,
        byte_offset: usize,
        dst: &mut [T],
        stream: &CudaStream,
    ) -> Result<(), String> {
        match self {
            Self::Eager(b) => b.download_at_async(byte_offset, dst, stream),
            Self::Vmm(r) => r.download_at_async(byte_offset, dst, stream),
        }
    }

    #[inline]
    pub fn memset_zero_async(
        &self,
        byte_offset: usize,
        nbytes: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        match self {
            Self::Eager(b) => b.memset_zero_async(byte_offset, nbytes, stream),
            Self::Vmm(r) => r.memset_zero_async(byte_offset, nbytes, stream),
        }
    }
}

pub struct GpuVramExpertPool {
    pub pool_bufs: Vec<GpuPoolSlab>,
    pub pool_strides: Vec<usize>,
    pub moe_up_bytes: Vec<usize>,
    pub moe_down_bytes: Vec<usize>,
    pub moe_soa16: Vec<bool>,
    pub moe_down_col_major: Vec<bool>,
    pub resident_experts: usize,
    pub promote_stage_up: Option<CudaBuffer>,
    pub promote_stage_dn: Option<CudaBuffer>,
    pub max_exp_up_bytes: usize,
    pub max_exp_dn_bytes: usize,
    pub d_vram_table: Option<CudaBuffer>,
    pub vram_table_n_moe: usize,
    pub vram_table_n_expert: usize,
    pub d_resident_masks: Option<CudaBuffer>,
    pub resident_masks_n_moe: usize,
}

impl GpuVramExpertPool {
    pub fn empty() -> Self {
        Self {
            pool_bufs: Vec::new(),
            pool_strides: Vec::new(),
            moe_up_bytes: Vec::new(),
            moe_down_bytes: Vec::new(),
            moe_soa16: Vec::new(),
            moe_down_col_major: Vec::new(),
            resident_experts: 0,
            promote_stage_up: None,
            promote_stage_dn: None,
            max_exp_up_bytes: 0,
            max_exp_dn_bytes: 0,
            d_vram_table: None,
            vram_table_n_moe: 0,
            vram_table_n_expert: 0,
            d_resident_masks: None,
            resident_masks_n_moe: 0,
        }
    }

    #[inline]
    pub fn resident_mask_layer_ptr(&self, moe_idx: usize) -> Option<CUdeviceptr> {
        let buf = self.d_resident_masks.as_ref()?;
        if moe_idx >= self.resident_masks_n_moe {
            return None;
        }
        Some(buf.as_device_ptr() + (moe_idx.saturating_mul(64)) as u64)
    }

    pub fn ensure_resident_masks(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        vcache: &NemoChonkVcache,
        n_moe: usize,
        vram_used: &mut usize,
        vram_cap: usize,
    ) -> Result<(), String> {
        if self.d_resident_masks.is_some() || n_moe == 0 {
            return Ok(());
        }
        let mut host = vec![0u32; n_moe.saturating_mul(16)];
        for il in 0..n_moe {
            let words = vcache.resident_bitset_u32_words(il);
            host[il * 16..(il + 1) * 16].copy_from_slice(&words);
        }
        let buf = alloc_tracked(ctx, host.len().saturating_mul(4), vram_used, vram_cap)?;
        buf.upload_async(&host, stream)?;
        self.d_resident_masks = Some(buf);
        self.resident_masks_n_moe = n_moe;
        Ok(())
    }

    pub fn sync_resident_mask_layer(
        &self,
        vcache: &NemoChonkVcache,
        moe_idx: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let Some(buf) = self.d_resident_masks.as_ref() else {
            return Ok(());
        };
        if moe_idx >= self.resident_masks_n_moe {
            return Ok(());
        }
        let words = vcache.resident_bitset_u32_words(moe_idx);
        buf.upload_at_async(moe_idx.saturating_mul(64), &words, stream)?;
        stream.synchronize()
    }

    #[inline]
    pub fn vram_table_layer_ptr(&self, moe_idx: usize) -> Option<CUdeviceptr> {
        let tbl = self.d_vram_table.as_ref()?;
        if moe_idx >= self.vram_table_n_moe || self.vram_table_n_expert == 0 {
            return None;
        }
        let off = moe_idx
            .checked_mul(self.vram_table_n_expert)?
            .checked_mul(8)?;
        Some(tbl.as_device_ptr() + off as u64)
    }

    #[inline]
    pub fn slot_device_ptr_and_stride(&self, pool_idx: usize, slot: usize) -> Option<(CUdeviceptr, usize)> {
        let buf = self.pool_bufs.get(pool_idx)?;
        let stride = *self.pool_strides.get(pool_idx)?;
        let off = slot.checked_mul(stride)?;
        if off.checked_add(stride)? > buf.bytes() {
            return None;
        }
        Some((buf.as_device_ptr() + off as u64, stride))
    }

    pub fn ensure_vram_table(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        vcache: &NemoChonkVcache,
        n_moe: usize,
        n_expert: usize,
        vram_used: &mut usize,
        vram_cap: usize,
    ) -> Result<(), String> {
        if self.d_vram_table.is_some() || n_moe == 0 || n_expert == 0 {
            return Ok(());
        }
        let tbl = build_vram_expert_table(
            ctx,
            stream,
            &self.pool_bufs,
            &self.pool_strides,
            vcache,
            n_moe,
            n_expert,
            vram_used,
            vram_cap,
        )?;
        self.d_vram_table = tbl;
        self.vram_table_n_moe = n_moe;
        self.vram_table_n_expert = n_expert;
        Ok(())
    }

    pub fn sync_vram_table_after_promote(
        &self,
        cmd: PromoteCmd,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let Some(tbl) = self.d_vram_table.as_ref() else {
            return Ok(());
        };
        let n_moe = self.vram_table_n_moe;
        let n_exp = self.vram_table_n_expert;
        if n_moe == 0 || n_exp == 0 {
            return Ok(());
        }
        let mut wrote = false;
        if cmd.victim_il < n_moe && cmd.victim_eid < n_exp {
            let off = (cmd.victim_il * n_exp + cmd.victim_eid) * 8;
            let zero = [0u64];
            tbl.upload_at_async(off, &zero, stream)?;
            wrote = true;
        }
        if cmd.new_il < n_moe && cmd.new_eid < n_exp {
            if let Some((base, _)) = self.slot_device_ptr_and_stride(cmd.pool_idx, cmd.slot) {
                let off = (cmd.new_il * n_exp + cmd.new_eid) * 8;
                let ptr_val = [base];
                tbl.upload_at_async(off, &ptr_val, stream)?;
                wrote = true;
            }
        }
        if wrote {
            stream.synchronize()?;
        }
        Ok(())
    }

    #[inline]
    pub fn lookup_ptrs(
        &self,
        vcache: &NemoChonkVcache,
        moe_idx: usize,
        eid: usize,
    ) -> Option<(CUdeviceptr, CUdeviceptr)> {
        let (pidx, slot) = vcache.lookup_vram_slot(moe_idx, eid)?;
        let buf = self.pool_bufs.get(pidx)?;
        let stride = *self.pool_strides.get(pidx)?;
        let up_b = *self.moe_up_bytes.get(moe_idx)?;
        let base = buf.as_device_ptr() + (slot.saturating_mul(stride)) as u64;
        Some((base, base + up_b as u64))
    }

    #[inline]
    pub fn is_soa16(&self, moe_idx: usize) -> bool {
        self.moe_soa16.get(moe_idx).copied().unwrap_or(false)
    }

    #[inline]
    pub fn is_down_col_major(&self, moe_idx: usize) -> bool {
        self.moe_down_col_major.get(moe_idx).copied().unwrap_or(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_promoted_raw_expert(
        &self,
        ptx: &NemoChonkPtx,
        cmd: PromoteCmd,
        fe: usize,
        dl: usize,
        up_raw: &[u8],
        dn_raw: &[u8],
        stream: &CudaStream,
    ) -> Result<usize, String> {
        let Some(pool_buf) = self.pool_bufs.get(cmd.pool_idx) else {
            return Ok(0);
        };
        let stride = *self
            .pool_strides
            .get(cmd.pool_idx)
            .ok_or_else(|| "upload_promoted_raw_expert invalid pool_idx".to_string())?;
        let up_b = *self
            .moe_up_bytes
            .get(cmd.new_il)
            .ok_or_else(|| "upload_promoted_raw_expert invalid moe_idx".to_string())?;
        let dn_b = *self
            .moe_down_bytes
            .get(cmd.new_il)
            .ok_or_else(|| "upload_promoted_raw_expert invalid moe_idx".to_string())?;
        if up_raw.len() != up_b || dn_raw.len() != dn_b {
            return Err(format!(
                "upload_promoted_raw_expert size mismatch: up={} vs {up_b}, dn={} vs {dn_b}",
                up_raw.len(),
                dn_raw.len()
            ));
        }
        let slot_off = cmd.slot.saturating_mul(stride);
        let dst_base = pool_buf.as_device_ptr() + slot_off as u64;
        if self.is_soa16(cmd.new_il) {
            let su = self.promote_stage_up.as_ref().ok_or_else(|| {
                "upload_promoted_raw_expert missing promote_stage_up for SoA16".to_string()
            })?;
            su.upload_at_async(0, up_raw, stream)?;
            ptx.repack_mxfp4_soa16(su.as_device_ptr(), dst_base, fe, dl, stream)?;
        } else {
            pool_buf.upload_at_async(slot_off, up_raw, stream)?;
        }
        if self.is_down_col_major(cmd.new_il) {
            let sd = self.promote_stage_dn.as_ref().ok_or_else(|| {
                "upload_promoted_raw_expert missing promote_stage_dn for ColMajor".to_string()
            })?;
            sd.upload_at_async(0, dn_raw, stream)?;
            ptx.repack_mxfp4_col_major(
                sd.as_device_ptr(),
                dst_base + up_b as u64,
                dl,
                fe,
                stream,
            )?;
        } else if self.is_soa16(cmd.new_il) {
            let sd = self.promote_stage_dn.as_ref().ok_or_else(|| {
                "upload_promoted_raw_expert missing promote_stage_dn for SoA16".to_string()
            })?;
            sd.upload_at_async(0, dn_raw, stream)?;
            ptx.repack_mxfp4_soa16(
                sd.as_device_ptr(),
                dst_base + up_b as u64,
                dl,
                fe,
                stream,
            )?;
        } else {
            pool_buf.upload_at_async(slot_off + up_b, dn_raw, stream)?;
        }
        stream.synchronize()?;
        Ok(up_b.saturating_add(dn_b))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn promote_expert_from_arena(
        &self,
        ptx: &NemoChonkPtx,
        arena: &NemochonkCpuArena,
        moe_layer_indices: &[usize],
        cmd: PromoteCmd,
        fe: usize,
        dl: usize,
        up_scratch: &mut [u8],
        dn_scratch: &mut [u8],
        pool: Option<&PinnedWorkerPool>,
        stream: &CudaStream,
    ) -> Result<usize, String> {
        let Some(&layer_idx) = moe_layer_indices.get(cmd.new_il) else {
            return Ok(0);
        };
        let Some(view) = arena.get_expert(layer_idx, cmd.new_eid) else {
            return Ok(0);
        };
        let up_b = *self
            .moe_up_bytes
            .get(cmd.new_il)
            .ok_or_else(|| "promote_expert_from_arena invalid moe_idx".to_string())?;
        let dn_b = *self
            .moe_down_bytes
            .get(cmd.new_il)
            .ok_or_else(|| "promote_expert_from_arena invalid moe_idx".to_string())?;
        if up_scratch.len() < up_b {
            return Err(format!(
                "promote_expert_from_arena up scratch too small: {} < {up_b}",
                up_scratch.len()
            ));
        }
        unrepack_mxfp4_from_r4_parallel(view.w_up_r4, fe, dl, &mut up_scratch[..up_b], pool)?;
        if self.is_down_col_major(cmd.new_il) {
            let Some(pool_buf) = self.pool_bufs.get(cmd.pool_idx) else {
                return Ok(0);
            };
            let stride = *self
                .pool_strides
                .get(cmd.pool_idx)
                .ok_or_else(|| "promote_expert_from_arena invalid pool_idx".to_string())?;
            if view.w_down_col.data.len() != dn_b {
                return Err(format!(
                    "promote_expert_from_arena ColMajor dn len {} != expected {dn_b}",
                    view.w_down_col.data.len()
                ));
            }
            let slot_off = cmd.slot.saturating_mul(stride);
            let dst_base = pool_buf.as_device_ptr() + slot_off as u64;
            if self.is_soa16(cmd.new_il) {
                let su = self.promote_stage_up.as_ref().ok_or_else(|| {
                    "promote_expert_from_arena missing promote_stage_up for SoA16".to_string()
                })?;
                su.upload_at_async(0, &up_scratch[..up_b], stream)?;
                ptx.repack_mxfp4_soa16(su.as_device_ptr(), dst_base, fe, dl, stream)?;
            } else {
                pool_buf.upload_at_async(slot_off, &up_scratch[..up_b], stream)?;
            }
            pool_buf.upload_at_async(slot_off + up_b, view.w_down_col.data, stream)?;
            stream.synchronize()?;
            return Ok(up_b.saturating_add(dn_b));
        }
        if dn_scratch.len() < dn_b {
            return Err(format!(
                "promote_expert_from_arena dn scratch too small: {} < {dn_b}",
                dn_scratch.len()
            ));
        }
        unrepack_col_major_mxfp4_wdown_parallel(
            view.w_down_col.data,
            dl,
            fe,
            &mut dn_scratch[..dn_b],
            pool,
        )?;
        self.upload_promoted_raw_expert(
            ptx,
            cmd,
            fe,
            dl,
            &up_scratch[..up_b],
            &dn_scratch[..dn_b],
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn promote_expert_from_dax(
        &self,
        ptx: &NemoChonkPtx,
        dax: &OptaneDaxDirectStore,
        moe_layer_indices: &[usize],
        cmd: PromoteCmd,
        fe: usize,
        dl: usize,
        up_scratch: &mut [u8],
        dn_scratch: &mut [u8],
        stream: &CudaStream,
    ) -> Result<usize, String> {
        let Some(&layer_idx) = moe_layer_indices.get(cmd.new_il) else {
            return Ok(0);
        };
        let Some(view) = dax.get_expert_checked(layer_idx, cmd.new_eid)? else {
            return Ok(0);
        };
        let up_b = view.raw_w_up.len();
        let dn_b = view.raw_w_down.len();
        if up_scratch.len() < up_b || dn_scratch.len() < dn_b {
            return Err(format!(
                "promote_expert_from_dax scratch too small: up={} < {up_b} or dn={} < {dn_b}",
                up_scratch.len(),
                dn_scratch.len()
            ));
        }
        up_scratch[..up_b].copy_from_slice(view.raw_w_up);
        dn_scratch[..dn_b].copy_from_slice(view.raw_w_down);
        dax.record_cold_read(1, up_b.saturating_add(dn_b));
        self.upload_promoted_raw_expert(
            ptx,
            cmd,
            fe,
            dl,
            &up_scratch[..up_b],
            &dn_scratch[..dn_b],
            stream,
        )
    }

    pub fn download_victim_raw_expert(
        &self,
        cmd: PromoteCmd,
        fe: usize,
        dl: usize,
        stream: &CudaStream,
    ) -> Result<Option<(Vec<u8>, Vec<u8>)>, String> {
        let Some(pool_buf) = self.pool_bufs.get(cmd.pool_idx) else {
            return Ok(None);
        };
        let Some(&stride) = self.pool_strides.get(cmd.pool_idx) else {
            return Ok(None);
        };
        let Some(&up_b) = self.moe_up_bytes.get(cmd.victim_il) else {
            return Ok(None);
        };
        let Some(&dn_b) = self.moe_down_bytes.get(cmd.victim_il) else {
            return Ok(None);
        };
        let slot_off = cmd.slot.saturating_mul(stride);
        if slot_off.saturating_add(up_b).saturating_add(dn_b) > pool_buf.bytes() {
            return Err("download_victim_raw_expert slot offset out of pool bounds".to_string());
        }
        let mut up_buf = vec![0u8; up_b];
        let mut dn_buf = vec![0u8; dn_b];
        pool_buf.download_at_async(slot_off, &mut up_buf, stream)?;
        pool_buf.download_at_async(slot_off + up_b, &mut dn_buf, stream)?;
        stream.synchronize()?;
        let raw_up = if self.is_soa16(cmd.victim_il) {
            let mut out = vec![0u8; up_b];
            unrepack_mxfp4_soa16_to_raw(&up_buf, fe, dl, &mut out)?;
            out
        } else {
            up_buf
        };
        let raw_dn = if self.is_down_col_major(cmd.victim_il) {
            let mut out = vec![0u8; dn_b];
            unrepack_col_major_mxfp4_wdown_into(&dn_buf, dl, fe, &mut out)?;
            out
        } else if self.is_soa16(cmd.victim_il) {
            let mut out = vec![0u8; dn_b];
            unrepack_mxfp4_soa16_to_raw(&dn_buf, dl, fe, &mut out)?;
            out
        } else {
            dn_buf
        };
        Ok(Some((raw_up, raw_dn)))
    }

    pub fn available_vmm_shrink_chunks(&self) -> usize {
        self.pool_bufs
            .iter()
            .map(GpuPoolSlab::vmm_mapped_chunks)
            .fold(0usize, usize::saturating_add)
    }

    pub fn shrink_vmm_for_kv(
        &mut self,
        vcache: &mut NemoChonkVcache,
        want_chunks: usize,
        stream: &CudaStream,
    ) -> Result<Vec<CudaVmmChunk>, String> {
        if want_chunks == 0 || !vcache.can_evict_vram_without_copy() {
            return Ok(Vec::new());
        }
        let n_pools = self.pool_bufs.len();
        let mut take_per_pool = vec![0usize; n_pools];
        let mut planned = 0usize;
        for _ in 0..want_chunks {
            let mut best_pidx: Option<usize> = None;
            let mut best_rem = 0usize;
            for pidx in 0..n_pools {
                let rem = self.pool_bufs[pidx]
                    .vmm_mapped_chunks()
                    .saturating_sub(take_per_pool[pidx]);
                if rem > best_rem {
                    best_rem = rem;
                    best_pidx = Some(pidx);
                }
            }
            let Some(pidx) = best_pidx else {
                break;
            };
            take_per_pool[pidx] += 1;
            planned += 1;
        }
        if planned == 0 {
            return Ok(Vec::new());
        }
        let mut evicted_layers: Vec<usize> = Vec::new();
        for (pidx, &take) in take_per_pool.iter().enumerate() {
            if take == 0 {
                continue;
            }
            let stride = self.pool_strides.get(pidx).copied().unwrap_or(0);
            let (gran, mapped) = match &self.pool_bufs[pidx] {
                GpuPoolSlab::Vmm(r) => (r.granularity(), r.mapped_chunks()),
                GpuPoolSlab::Eager(_) => continue,
            };
            let new_mapped_bytes = mapped.saturating_sub(take).saturating_mul(gran);
            let new_n_slots = if stride > 0 {
                new_mapped_bytes / stride
            } else {
                0
            };
            let evicted = vcache.shrink_pool_tail(pidx, new_n_slots)?;
            if let Some(tbl) = self.d_vram_table.as_ref() {
                let n_moe = self.vram_table_n_moe;
                let n_exp = self.vram_table_n_expert;
                let zero = [0u64];
                for &(il, eid) in &evicted {
                    if il < n_moe && eid < n_exp {
                        let off = (il * n_exp + eid) * 8;
                        tbl.upload_at_async(off, &zero, stream)?;
                    }
                }
            }
            for &(il, _) in &evicted {
                if !evicted_layers.contains(&il) {
                    evicted_layers.push(il);
                }
            }
        }
        if let Some(buf) = self.d_resident_masks.as_ref() {
            for &il in &evicted_layers {
                if il < self.resident_masks_n_moe {
                    let words = vcache.resident_bitset_u32_words(il);
                    buf.upload_at_async(il.saturating_mul(64), &words, stream)?;
                }
            }
        }
        stream.synchronize()?;
        let mut donated = Vec::with_capacity(planned);
        for (pidx, &take) in take_per_pool.iter().enumerate() {
            if take == 0 {
                continue;
            }
            if let GpuPoolSlab::Vmm(r) = &mut self.pool_bufs[pidx] {
                for _ in 0..take {
                    if let Some(chunk) = r.unmap_pop()? {
                        donated.push(chunk);
                    }
                }
            }
        }
        self.resident_experts = vcache.policy().resident_experts;
        Ok(donated)
    }

    pub fn regrow_vmm_from_kv(
        &mut self,
        vcache: &mut NemoChonkVcache,
        chunks: Vec<CudaVmmChunk>,
    ) -> Result<usize, String> {
        let mut regrown = 0usize;
        for chunk in chunks {
            let cbytes = chunk.bytes();
            let mut best_pidx: Option<usize> = None;
            let mut best_deficit = 0usize;
            for (pidx, slab) in self.pool_bufs.iter().enumerate() {
                if let GpuPoolSlab::Vmm(r) = slab {
                    if r.granularity() == cbytes {
                        let def = r.capacity_chunks().saturating_sub(r.mapped_chunks());
                        if def > best_deficit {
                            best_deficit = def;
                            best_pidx = Some(pidx);
                        }
                    }
                }
            }
            let Some(pidx) = best_pidx else {
                drop(chunk);
                continue;
            };
            let stride = self.pool_strides.get(pidx).copied().unwrap_or(0);
            if let GpuPoolSlab::Vmm(r) = &mut self.pool_bufs[pidx] {
                match r.map_chunk(chunk) {
                    Ok(()) => {
                        let new_n_slots = if stride > 0 {
                            r.mapped_bytes() / stride
                        } else {
                            0
                        };
                        let _ = vcache.grow_pool_tail(pidx, new_n_slots);
                        regrown += 1;
                    }
                    Err((_c, e)) => return Err(e),
                }
            }
        }
        self.resident_experts = vcache.policy().resident_experts;
        Ok(regrown)
    }
}

fn unrepack_mxfp4_soa16_to_raw(
    soa: &[u8],
    n: usize,
    k: usize,
    out: &mut [u8],
) -> Result<(), String> {
    if n == 0 || k == 0 || n % 16 != 0 || k % 256 != 0 {
        return Err(format!(
            "unrepack_mxfp4_soa16_to_raw requires n % 16 == 0 and k % 256 == 0, got n={n} k={k}"
        ));
    }
    let nb = k / 256;
    let row_bytes = nb.saturating_mul(136);
    let tile_bytes = 16usize.saturating_mul(row_bytes);
    let total = (n / 16).saturating_mul(tile_bytes);
    if soa.len() != total || out.len() != total {
        return Err(format!(
            "unrepack_mxfp4_soa16_to_raw len mismatch: soa={} out={} expected={total}",
            soa.len(),
            out.len()
        ));
    }
    for tile in 0..(n / 16) {
        let src_tile = &soa[tile * tile_bytes..(tile + 1) * tile_bytes];
        let dst_tile = &mut out[tile * tile_bytes..(tile + 1) * tile_bytes];
        for b in 0..nb {
            let bp = &src_tile[b * 2176..(b + 1) * 2176];
            for lane in 0..32usize {
                let g = lane >> 3;
                let ib = lane & 7;
                let b_off = ib * 17;
                let r0 = (g * 4) * row_bytes + b * 136 + b_off;
                let r1 = (g * 4 + 1) * row_bytes + b * 136 + b_off;
                let r2 = (g * 4 + 2) * row_bytes + b * 136 + b_off;
                let r3 = (g * 4 + 3) * row_bytes + b * 136 + b_off;
                let e_off = 2048 + lane * 4;
                dst_tile[r0] = bp[e_off];
                dst_tile[r1] = bp[e_off + 1];
                dst_tile[r2] = bp[e_off + 2];
                dst_tile[r3] = bp[e_off + 3];
                for c in 0..4usize {
                    let q_base = c * 512 + lane * 16;
                    for l in 0..4usize {
                        let o = 1 + c * 4 + l;
                        let qo = q_base + l * 4;
                        dst_tile[r0 + o] = bp[qo];
                        dst_tile[r1 + o] = bp[qo + 1];
                        dst_tile[r2 + o] = bp[qo + 2];
                        dst_tile[r3 + o] = bp[qo + 3];
                    }
                }
            }
        }
    }
    Ok(())
}

pub struct GpuEngramGraft {
    pub w_kv: GpuMatrix,
    pub w_gate: CudaBuffer,
    pub d_smask: CudaBuffer,
    pub d_rows: CudaBuffer,
    pub d_keep: CudaBuffer,
    pub d_alphas: CudaBuffer,
    pub d_kv_fallback: Option<CudaBuffer>,
    pub d_x_q8_fallback: Option<CudaBuffer>,
    pub shared_key: bool,
    pub kv_rows: usize,
    pub row_dim: usize,
    pub hidden_dim: usize,
    pub n_streams: usize,
    pub max_batch: usize,
    pub tau: f32,
    pub smooth_temp: f32,
    pub adapter_hash: u64,
    pub vram_bytes: usize,
}

pub fn estimate_engram_vram_bytes(cfg: &NemoChonkConfig, max_batch: usize) -> usize {
    let d = cfg.n_embd;
    let s_cnt = cfg.wide_stream_count.max(1);
    let row_dim = DS41_ENGRAM_ROW_DIM;
    let kv_rows = 2usize.saturating_mul(d);
    let q8_bytes = kv_rows
        .saturating_mul(row_dim / DS41_ENGRAM_Q8_0_BLOCK_SIZE)
        .saturating_mul(DS41_ENGRAM_Q8_0_BLOCK_BYTES);
    let gate_bytes = s_cnt.saturating_mul(d).saturating_mul(4);
    let rows_bytes = max_batch.saturating_mul(row_dim).saturating_mul(4);
    let aux_bytes = max_batch.saturating_mul(8).saturating_add(s_cnt.saturating_mul(4));
    let raw = q8_bytes
        .saturating_add(gate_bytes)
        .saturating_add(rows_bytes)
        .saturating_add(aux_bytes);
    let align_2m = 2 * 1024 * 1024;
    raw.saturating_add(align_2m - 1) / align_2m * align_2m + align_2m
}

impl GpuEngramGraft {
    #[allow(clippy::too_many_arguments)]
    pub fn upload(
        ctx: &CudaContext,
        stream: &CudaStream,
        adapter: &NemoSandAdapterWeights,
        smask: &[f32],
        max_batch: usize,
        sc_max_ff: usize,
        sc_max_q8_cols: usize,
        tau: f32,
        smooth_temp: f32,
        vram_used: &mut usize,
        vram_cap_bytes: usize,
    ) -> Result<Self, String> {
        adapter.validate_smask(smask)?;
        if max_batch == 0 {
            return Err("GpuEngramGraft::upload max_batch must be > 0".to_string());
        }
        let vram_before = *vram_used;
        let w_kv_buf = alloc_tracked(ctx, adapter.w_kv_q8_0.len(), vram_used, vram_cap_bytes)?;
        w_kv_buf.upload_at_async(0, &adapter.w_kv_q8_0, stream)?;
        let w_kv = GpuMatrix {
            ty: GgmlType::Q8_0,
            layout: GpuMatrixLayout::RowMajor,
            rows: adapter.kv_rows,
            cols: adapter.row_dim,
            buf: w_kv_buf,
        };
        let w_gate = upload_f32_vec(ctx, stream, &adapter.w_gate_f32, vram_used, vram_cap_bytes)?;
        let d_smask = upload_f32_vec(ctx, stream, smask, vram_used, vram_cap_bytes)?;
        let rows_bytes = max_batch
            .checked_mul(adapter.row_dim)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| "GpuEngramGraft d_rows size overflow".to_string())?;
        let d_rows = alloc_tracked(ctx, rows_bytes, vram_used, vram_cap_bytes)?;
        let d_keep = alloc_tracked(ctx, max_batch * 4, vram_used, vram_cap_bytes)?;
        let d_alphas = alloc_tracked(ctx, max_batch * 4, vram_used, vram_cap_bytes)?;
        let d_kv_fallback = if sc_max_ff < adapter.kv_rows {
            let b = max_batch
                .checked_mul(adapter.kv_rows)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| "GpuEngramGraft d_kv_fallback size overflow".to_string())?;
            Some(alloc_tracked(ctx, b, vram_used, vram_cap_bytes)?)
        } else {
            None
        };
        let d_x_q8_fallback = if sc_max_q8_cols < adapter.row_dim {
            let b = max_batch
                .checked_mul(adapter.row_dim.div_ceil(32))
                .and_then(|v| v.checked_mul(NC_BLOCK_Q8_1_BYTES))
                .ok_or_else(|| "GpuEngramGraft d_x_q8_fallback size overflow".to_string())?;
            Some(alloc_tracked(ctx, b, vram_used, vram_cap_bytes)?)
        } else {
            None
        };
        stream.synchronize()?;
        let vram_bytes = vram_used.saturating_sub(vram_before);
        Ok(Self {
            w_kv,
            w_gate,
            d_smask,
            d_rows,
            d_keep,
            d_alphas,
            d_kv_fallback,
            d_x_q8_fallback,
            shared_key: adapter.shared_key,
            kv_rows: adapter.kv_rows,
            row_dim: adapter.row_dim,
            hidden_dim: adapter.hidden_dim,
            n_streams: adapter.n_streams,
            max_batch,
            tau,
            smooth_temp,
            adapter_hash: adapter.adapter_hash_u64,
            vram_bytes,
        })
    }
}

pub struct GpuModelWeights {
    pub cfg: NemoChonkConfig,
    pub output: GpuMatrix,
    pub output_norm: CudaBuffer,
    pub hc_head_read: CudaBuffer,
    pub layers: Vec<GpuTrunkLayer>,
    pub mtp: Option<GpuMtpWeights>,
    pub vram_experts: GpuVramExpertPool,
    pub moe_layer_indices: Vec<usize>,
    pub vram_weight_bytes: usize,
    pub lora_hash: u64,
    pub lora_pair_count: usize,
    pub lora_vram_bytes: usize,
    pub ortho_ptx: Option<OrthoProjPtx>,
    pub ortho_proj_layers: Vec<Option<DeviceOrthoProjLayer>>,
    pub ortho_proj_mode: OrthoProjMode,
    pub ortho_proj_hash: u64,
    pub ortho_proj_active_layers: usize,
    pub ortho_proj_vram_bytes: usize,
    pub router_steer_space: RouterSteerSpace,
    pub router_steer_hash: u64,
    pub router_steer_active_layers: usize,
    pub router_steer_vram_bytes: usize,
    pub engram_graft: Option<GpuEngramGraft>,
}

impl GpuModelWeights {
    pub fn attach_lora(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        adapter: &LoraAdapter,
        vram_cap_bytes: usize,
    ) -> Result<usize, String> {
        if let Some(arch) = adapter.architecture() {
            if !arch.eq_ignore_ascii_case("nemochonk") {
                return Err(format!(
                    "GpuModelWeights::attach_lora architecture mismatch: expected 'nemochonk', got '{arch}'"
                ));
            }
        }
        let mut vram_used = self.vram_weight_bytes;
        let vram_before = vram_used;
        let mut staged: Vec<(usize, NemoChonkLoraTarget, GpuLoraPair)> = Vec::new();
        for (base_name, spec) in adapter.pairs() {
            if spec.is_3d_experts {
                return Err(format!(
                    "GpuModelWeights::attach_lora unsupported 3D expert LoRA tensor '{base_name}'"
                ));
            }
            if spec.rank == 0 || spec.rank > NC_LORA_MAX_RANK {
                return Err(format!(
                    "GpuModelWeights::attach_lora '{base_name}' rank {} exceeds max {NC_LORA_MAX_RANK}",
                    spec.rank
                ));
            }
            let Some((il, target)) = parse_nemochonk_lora_target(base_name) else {
                return Err(format!(
                    "GpuModelWeights::attach_lora unsupported tensor target '{base_name}'"
                ));
            };
            let Some(layer) = self.layers.get(il) else {
                return Err(format!(
                    "GpuModelWeights::attach_lora layer {il} out of range 0..{}",
                    self.layers.len()
                ));
            };
            let (exp_in, exp_out) = match target {
                NemoChonkLoraTarget::AttnOutput => match &layer.mixer {
                    GpuMixerWeights::Gdp(w) => (w.attn_output.cols, w.attn_output.rows),
                    GpuMixerWeights::MqaDsa(w) => (w.attn_output.cols, w.attn_output.rows),
                },
                NemoChonkLoraTarget::FfnDownShexp => match &layer.ffn {
                    GpuFfnWeights::LatentMoE(m) => (m.ffn_down_shexp.cols, m.ffn_down_shexp.rows),
                    _ => {
                        return Err(format!(
                            "GpuModelWeights::attach_lora '{base_name}' targets non-MoE layer {il}"
                        ));
                    }
                },
                NemoChonkLoraTarget::FfnLatentUp => match &layer.ffn {
                    GpuFfnWeights::LatentMoE(m) => (m.ffn_latent_up.cols, m.ffn_latent_up.rows),
                    _ => {
                        return Err(format!(
                            "GpuModelWeights::attach_lora '{base_name}' targets non-MoE layer {il}"
                        ));
                    }
                },
            };
            if spec.in_dim != exp_in || spec.out_dim != exp_out {
                return Err(format!(
                    "GpuModelWeights::attach_lora '{base_name}' dim mismatch: got [{}, {}], expected [{exp_in}, {exp_out}]",
                    spec.in_dim, spec.out_dim
                ));
            }
            let (a, b_t) = adapter.load_pair_f32(base_name)?;
            let gpu_pair = GpuLoraPair::upload_f32(
                ctx,
                stream,
                spec.rank,
                spec.in_dim,
                spec.out_dim,
                &a,
                &b_t,
                &mut vram_used,
                vram_cap_bytes,
            )?;
            staged.push((il, target, gpu_pair));
        }
        if staged.is_empty() {
            return Err("GpuModelWeights::attach_lora matched 0 pairs".to_string());
        }
        stream.synchronize()?;
        for layer in &mut self.layers {
            match &mut layer.mixer {
                GpuMixerWeights::Gdp(w) => w.attn_output_lora = None,
                GpuMixerWeights::MqaDsa(w) => w.attn_output_lora = None,
            }
            if let GpuFfnWeights::LatentMoE(m) = &mut layer.ffn {
                m.ffn_down_shexp_lora = None;
                m.ffn_latent_up_lora = None;
            }
        }
        let attached = staged.len();
        for (il, target, pair) in staged {
            let layer = &mut self.layers[il];
            match target {
                NemoChonkLoraTarget::AttnOutput => match &mut layer.mixer {
                    GpuMixerWeights::Gdp(w) => w.attn_output_lora = Some(pair),
                    GpuMixerWeights::MqaDsa(w) => w.attn_output_lora = Some(pair),
                },
                NemoChonkLoraTarget::FfnDownShexp => {
                    if let GpuFfnWeights::LatentMoE(m) = &mut layer.ffn {
                        m.ffn_down_shexp_lora = Some(pair);
                    }
                }
                NemoChonkLoraTarget::FfnLatentUp => {
                    if let GpuFfnWeights::LatentMoE(m) = &mut layer.ffn {
                        m.ffn_latent_up_lora = Some(pair);
                    }
                }
            }
        }
        let added = vram_used.saturating_sub(vram_before);
        self.vram_weight_bytes = self
            .vram_weight_bytes
            .saturating_sub(self.lora_vram_bytes)
            .saturating_add(added);
        self.lora_vram_bytes = added;
        self.lora_hash = adapter.adapter_hash_u64();
        self.lora_pair_count = attached;
        Ok(attached)
    }

    pub fn attach_ortho_proj(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        basis: &OrthoProjBasis,
        mode_override: Option<OrthoProjMode>,
        vram_cap_bytes: usize,
    ) -> Result<(), String> {
        let arch = basis.architecture.trim();
        if !arch.is_empty() && !arch.eq_ignore_ascii_case("nemochonk") {
            return Err(format!(
                "GpuModelWeights::attach_ortho_proj architecture mismatch: expected 'nemochonk', got '{arch}'"
            ));
        }
        let d = self.cfg.n_embd;
        if basis.hidden_dim != d {
            return Err(format!(
                "GpuModelWeights::attach_ortho_proj hidden_dim {} != model n_embd {d}",
                basis.hidden_dim
            ));
        }
        if self.ortho_ptx.is_none() {
            self.ortho_ptx = Some(OrthoProjPtx::load(ctx)?);
        }
        let n_layers = self.layers.len();
        let mut staged: Vec<Option<DeviceOrthoProjLayer>> = (0..n_layers).map(|_| None).collect();
        let mut added_bytes = 0usize;
        let base_vram = self
            .vram_weight_bytes
            .saturating_sub(self.ortho_proj_vram_bytes);
        let mut active_count = 0usize;
        for (&il, lb) in &basis.layers {
            if il >= n_layers {
                return Err(format!(
                    "GpuModelWeights::attach_ortho_proj layer {il} out of range 0..{n_layers}"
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
                .ok_or_else(|| "GpuModelWeights::attach_ortho_proj VRAM overflow".to_string())?;
            if base_vram.saturating_add(added_bytes) > vram_cap_bytes {
                return Err(format!(
                    "GpuModelWeights::attach_ortho_proj VRAM budget exceeded: {} MiB > cap {} MiB",
                    base_vram.saturating_add(added_bytes) >> 20,
                    vram_cap_bytes >> 20
                ));
            }
            staged[il] = Some(dev);
            active_count += 1;
        }
        if active_count == 0 {
            return Err("GpuModelWeights::attach_ortho_proj basis has 0 active layers".to_string());
        }
        stream.synchronize()?;
        self.ortho_proj_layers = staged;
        self.ortho_proj_mode = basis.effective_mode(mode_override);
        self.ortho_proj_hash = basis.proj_hash_u64();
        self.ortho_proj_active_layers = active_count;
        self.vram_weight_bytes = base_vram.saturating_add(added_bytes);
        self.ortho_proj_vram_bytes = added_bytes;
        Ok(())
    }

    pub fn clear_ortho_proj(&mut self) {
        for slot in &mut self.ortho_proj_layers {
            *slot = None;
        }
        self.vram_weight_bytes = self
            .vram_weight_bytes
            .saturating_sub(self.ortho_proj_vram_bytes);
        self.ortho_proj_vram_bytes = 0;
        self.ortho_proj_active_layers = 0;
        self.ortho_proj_hash = 0;
        self.ortho_proj_mode = OrthoProjMode::HalfSpace;
    }

    pub fn attach_router_steer(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        bias: &RouterSteerBias,
        vram_cap_bytes: usize,
    ) -> Result<(), String> {
        let arch = bias.architecture.trim();
        if !arch.is_empty() && !arch.eq_ignore_ascii_case("nemochonk") {
            return Err(format!(
                "GpuModelWeights::attach_router_steer architecture mismatch: expected 'nemochonk', got '{arch}'"
            ));
        }
        let n_layers = self.layers.len();
        let n_exp = self.cfg.n_expert;
        if bias.n_experts != n_exp {
            return Err(format!(
                "GpuModelWeights::attach_router_steer n_experts {} != model n_expert {n_exp}",
                bias.n_experts
            ));
        }
        if bias.n_layers > n_layers {
            return Err(format!(
                "GpuModelWeights::attach_router_steer n_layers {} > model layers {n_layers}",
                bias.n_layers
            ));
        }
        let base_vram = self
            .vram_weight_bytes
            .saturating_sub(self.router_steer_vram_bytes);
        let mut staged: Vec<Option<CudaBuffer>> = (0..n_layers).map(|_| None).collect();
        let mut added_bytes = 0usize;
        let mut active_count = 0usize;
        for il in 0..bias.n_layers {
            if !matches!(self.layers[il].ffn, GpuFfnWeights::LatentMoE(_)) {
                continue;
            }
            if !bias.has_nonzero_layer(il) {
                continue;
            }
            if let Some(row) = bias.layer_bias(il) {
                let bytes = n_exp.saturating_mul(4);
                let mut vram_u = base_vram.saturating_add(added_bytes);
                let buf = upload_f32_vec(ctx, stream, row, &mut vram_u, vram_cap_bytes)?;
                added_bytes = added_bytes.saturating_add(bytes);
                staged[il] = Some(buf);
                active_count += 1;
            }
        }
        if active_count == 0 {
            return Err(
                "GpuModelWeights::attach_router_steer bias has 0 non-zero MoE layers".to_string(),
            );
        }
        stream.synchronize()?;
        let logit_space = bias.space.is_logit_space();
        for (il, lyr) in self.layers.iter_mut().enumerate() {
            if let GpuFfnWeights::LatentMoE(ref mut moe) = lyr.ffn {
                moe.router_steer_bias = staged[il].take();
                moe.router_steer_logit_space = logit_space;
            }
        }
        self.router_steer_space = bias.space;
        self.router_steer_hash = bias.steer_hash_u64();
        self.router_steer_active_layers = active_count;
        self.vram_weight_bytes = base_vram.saturating_add(added_bytes);
        self.router_steer_vram_bytes = added_bytes;
        Ok(())
    }

    pub fn clear_router_steer(&mut self) {
        for lyr in &mut self.layers {
            if let GpuFfnWeights::LatentMoE(ref mut moe) = lyr.ffn {
                moe.router_steer_bias = None;
                moe.router_steer_logit_space = false;
            }
        }
        self.vram_weight_bytes = self
            .vram_weight_bytes
            .saturating_sub(self.router_steer_vram_bytes);
        self.router_steer_vram_bytes = 0;
        self.router_steer_active_layers = 0;
        self.router_steer_hash = 0;
        self.router_steer_space = RouterSteerSpace::Selection;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attach_engram_graft(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        adapter: &NemoSandAdapterWeights,
        smask: &[f32],
        max_batch: usize,
        sc_max_ff: usize,
        sc_max_q8_cols: usize,
        tau: f32,
        smooth_temp: f32,
        vram_cap_bytes: usize,
    ) -> Result<usize, String> {
        if adapter.hidden_dim != self.cfg.n_embd
            || adapter.n_streams != self.cfg.wide_stream_count
        {
            return Err(format!(
                "GpuModelWeights::attach_engram_graft adapter dims ({}, {}) != model ({}, {})",
                adapter.hidden_dim,
                adapter.n_streams,
                self.cfg.n_embd,
                self.cfg.wide_stream_count
            ));
        }
        let prev_b = self.engram_graft.as_ref().map_or(0, |g| g.vram_bytes);
        let mut vram_u = self.vram_weight_bytes.saturating_sub(prev_b);
        let graft = GpuEngramGraft::upload(
            ctx,
            stream,
            adapter,
            smask,
            max_batch,
            sc_max_ff,
            sc_max_q8_cols,
            tau,
            smooth_temp,
            &mut vram_u,
            vram_cap_bytes,
        )?;
        let bytes = graft.vram_bytes;
        self.engram_graft = Some(graft);
        self.vram_weight_bytes = vram_u;
        Ok(bytes)
    }

    pub fn clear_engram_graft(&mut self) {
        if let Some(g) = self.engram_graft.take() {
            self.vram_weight_bytes = self.vram_weight_bytes.saturating_sub(g.vram_bytes);
        }
    }
}

pub fn alloc_tracked(
    ctx: &CudaContext,
    bytes: usize,
    vram_used: &mut usize,
    vram_cap: usize,
) -> Result<CudaBuffer, String> {
    let alloc_b = bytes.max(4);
    let next = vram_used
        .checked_add(alloc_b)
        .ok_or_else(|| "VRAM accounting overflow".to_string())?;
    if next > vram_cap {
        return Err(format!(
            "VRAM budget exceeded: {} MiB > cap {} MiB",
            next >> 20,
            vram_cap >> 20
        ));
    }
    let buf = ctx.alloc_bytes(alloc_b)?;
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
    let buf = alloc_tracked(ctx, data.len().saturating_mul(4), vram_used, vram_cap)?;
    buf.upload_async(data, stream)?;
    Ok(buf)
}

fn align_up_64(x: usize) -> Result<usize, String> {
    x.checked_add(63)
        .map(|v| v & !63)
        .ok_or_else(|| "64-byte alignment overflow".to_string())
}

fn read_file_range(file: &File, offset: u64, len: usize) -> Result<Vec<u8>, String> {
    #[cfg(unix)]
    {
        let mut buf = vec![0u8; len];
        file.read_exact_at(&mut buf, offset)
            .map_err(|e| format!("read_exact_at(off={offset}, len={len}) failed: {e}"))?;
        Ok(buf)
    }
    #[cfg(not(unix))]
    {
        let _ = (file, offset, len);
        Err("non-mmap GGUF reading requires unix FileExt::read_exact_at".to_string())
    }
}

const PINNED_UPLOAD_SLOT_BYTES: usize = 32 * 1024 * 1024;
const PINNED_UPLOAD_FALLBACK_SLOT_BYTES: usize = 8 * 1024 * 1024;

enum TensorBytes<'a> {
    Borrowed(&'a [u8]),
    Owned(Vec<u8>),
}

impl<'a> TensorBytes<'a> {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(v) => v.as_slice(),
        }
    }
}

fn prepare_gpu_matrix_bytes<'a>(
    ty: GgmlType,
    rows: usize,
    cols: usize,
    raw: &'a [u8],
) -> Result<(GgmlType, TensorBytes<'a>), String> {
    match ty {
        GgmlType::BF16 | GgmlType::F32 | GgmlType::Q8_0 => Ok((ty, TensorBytes::Borrowed(raw))),
        GgmlType::Q4_K => {
            if cols % 256 != 0 {
                return Err(format!(
                    "GpuMatrix::upload_raw Q4_K requires cols % 256 == 0, got {rows}x{cols}"
                ));
            }
            let row_b = GgmlType::Q4_K.nbytes(cols).map_err(|e| e.to_string())?;
            if raw.len() != rows.saturating_mul(row_b) {
                return Err(format!(
                    "GpuMatrix::upload_raw len {} != expected {} for Q4_K {rows}x{cols}",
                    raw.len(),
                    rows.saturating_mul(row_b)
                ));
            }
            Ok((GgmlType::Q4_K, TensorBytes::Borrowed(raw)))
        }
        other => {
            let row_b = other.nbytes(cols).map_err(|e| e.to_string())?;
            if raw.len() != rows.saturating_mul(row_b) {
                return Err(format!(
                    "GpuMatrix::upload_raw len {} != expected {} for {other:?} {rows}x{cols}",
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
            Ok((GgmlType::F32, TensorBytes::Owned(bytes)))
        }
    }
}

struct PinnedUploadSlot {
    buf: CudaPinnedBuffer,
    ev: CudaEvent,
    armed: bool,
}

struct PinnedUploadStaging {
    slots: Option<[PinnedUploadSlot; 2]>,
    next_slot: usize,
}

impl PinnedUploadStaging {
    fn alloc_pair(ctx: &CudaContext, slot_bytes: usize) -> Option<[PinnedUploadSlot; 2]> {
        let b0 = ctx.alloc_pinned_bytes(slot_bytes).ok()?;
        let e0 = ctx.new_event().ok()?;
        let b1 = ctx.alloc_pinned_bytes(slot_bytes).ok()?;
        let e1 = ctx.new_event().ok()?;
        Some([
            PinnedUploadSlot {
                buf: b0,
                ev: e0,
                armed: false,
            },
            PinnedUploadSlot {
                buf: b1,
                ev: e1,
                armed: false,
            },
        ])
    }

    fn new(ctx: &CudaContext) -> Self {
        let slots = Self::alloc_pair(ctx, PINNED_UPLOAD_SLOT_BYTES)
            .or_else(|| Self::alloc_pair(ctx, PINNED_UPLOAD_FALLBACK_SLOT_BYTES));
        Self {
            slots,
            next_slot: 0,
        }
    }

    #[inline]
    fn is_pinned(&self) -> bool {
        self.slots.is_some()
    }

    #[inline]
    fn slot_bytes(&self) -> usize {
        self.slots.as_ref().map(|s| s[0].buf.bytes()).unwrap_or(0)
    }

    fn acquire_slot_idx(&mut self) -> Result<Option<usize>, String> {
        let Some(slots) = &mut self.slots else {
            return Ok(None);
        };
        let idx = self.next_slot & 1;
        self.next_slot ^= 1;
        if slots[idx].armed {
            slots[idx].ev.synchronize()?;
            slots[idx].armed = false;
        }
        Ok(Some(idx))
    }

    fn upload_bytes(
        &mut self,
        dst: &CudaBuffer,
        dst_offset: usize,
        src: &[u8],
        stream: &CudaStream,
    ) -> Result<(), String> {
        if src.is_empty() {
            return Ok(());
        }
        let chunk_cap = self.slot_bytes();
        if chunk_cap == 0 {
            return dst.upload_at_async(dst_offset, src, stream);
        }
        let mut off = 0usize;
        while off < src.len() {
            let take = (src.len() - off).min(chunk_cap);
            let Some(idx) = self.acquire_slot_idx()? else {
                return dst.upload_at_async(dst_offset + off, &src[off..], stream);
            };
            if let Some(slots) = &mut self.slots {
                let slot = &mut slots[idx];
                slot.buf.as_mut_slice()[..take].copy_from_slice(&src[off..off + take]);
                dst.upload_at_async(dst_offset + off, &slot.buf.as_slice()[..take], stream)?;
                slot.ev.record(stream)?;
                slot.armed = true;
            }
            off += take;
        }
        Ok(())
    }

    fn upload_bytes_slab(
        &mut self,
        dst: &GpuPoolSlab,
        dst_offset: usize,
        src: &[u8],
        stream: &CudaStream,
    ) -> Result<(), String> {
        if src.is_empty() {
            return Ok(());
        }
        let chunk_cap = self.slot_bytes();
        if chunk_cap == 0 {
            return dst.upload_at_async(dst_offset, src, stream);
        }
        let mut off = 0usize;
        while off < src.len() {
            let take = (src.len() - off).min(chunk_cap);
            let Some(idx) = self.acquire_slot_idx()? else {
                return dst.upload_at_async(dst_offset + off, &src[off..], stream);
            };
            if let Some(slots) = &mut self.slots {
                let slot = &mut slots[idx];
                slot.buf.as_mut_slice()[..take].copy_from_slice(&src[off..off + take]);
                dst.upload_at_async(dst_offset + off, &slot.buf.as_slice()[..take], stream)?;
                slot.ev.record(stream)?;
                slot.armed = true;
            }
            off += take;
        }
        Ok(())
    }

    fn finish(&mut self, stream: &CudaStream) -> Result<(), String> {
        stream.synchronize()?;
        if let Some(slots) = &mut self.slots {
            for slot in slots.iter_mut() {
                slot.armed = false;
            }
        }
        Ok(())
    }
}

impl Drop for PinnedUploadStaging {
    fn drop(&mut self) {
        if let Some(slots) = &mut self.slots {
            for slot in slots.iter_mut() {
                if slot.armed {
                    let _ = slot.ev.synchronize();
                    slot.armed = false;
                }
            }
        }
    }
}

fn read_tensor_bytes_cow<'a>(
    m: &'a GgufModel,
    spec: &NemoChonkTensorSpec,
) -> Result<TensorBytes<'a>, String> {
    if let Some(bytes) = m.tensor_bytes(&spec.name) {
        if bytes.len() != spec.nbytes {
            return Err(format!(
                "tensor {} len {} != spec.nbytes {}",
                spec.name,
                bytes.len(),
                spec.nbytes
            ));
        }
        return Ok(TensorBytes::Borrowed(bytes));
    }
    if let Some((file, off, len)) = m.tensor_file_loc(&spec.name) {
        if len != spec.nbytes {
            return Err(format!(
                "tensor {} file len {len} != spec.nbytes {}",
                spec.name, spec.nbytes
            ));
        }
        return Ok(TensorBytes::Owned(read_file_range(file, off, len)?));
    }
    Err(format!("missing tensor data for {}", spec.name))
}

fn read_tensor_bytes(m: &GgufModel, spec: &NemoChonkTensorSpec) -> Result<Vec<u8>, String> {
    match read_tensor_bytes_cow(m, spec)? {
        TensorBytes::Borrowed(bytes) => Ok(bytes.to_vec()),
        TensorBytes::Owned(buf) => Ok(buf),
    }
}

fn read_tensor_f32_vec(
    m: &GgufModel,
    spec: &NemoChonkTensorSpec,
    expected_len: usize,
) -> Result<Vec<f32>, String> {
    let mut out = vec![0.0f32; expected_len];
    if let Some(bytes) = m.tensor_bytes(&spec.name) {
        dequantize_row_any(spec.ty, bytes, &mut out)
            .map_err(|e| format!("dequant {}: {e}", spec.name))?;
        return Ok(out);
    }
    let raw = read_tensor_bytes(m, spec)?;
    dequantize_row_any(spec.ty, &raw, &mut out)
        .map_err(|e| format!("dequant {}: {e}", spec.name))?;
    Ok(out)
}

fn upload_gguf_f32(
    ctx: &CudaContext,
    stream: &CudaStream,
    m: &GgufModel,
    spec: &NemoChonkTensorSpec,
    expected_len: usize,
    vram_used: &mut usize,
    vram_cap: usize,
) -> Result<CudaBuffer, String> {
    let v = read_tensor_f32_vec(m, spec, expected_len)?;
    upload_f32_vec(ctx, stream, &v, vram_used, vram_cap)
}

#[allow(clippy::too_many_arguments)]
fn upload_gguf_matrix(
    ctx: &CudaContext,
    stream: &CudaStream,
    m: &GgufModel,
    spec: &NemoChonkTensorSpec,
    expected_cols: usize,
    expected_rows: usize,
    trunk_quant: NemoChonkTrunkQuant,
    trunk_q4k_head: bool,
    pool: Option<&PinnedWorkerPool>,
    staging: &mut PinnedUploadStaging,
    vram_used: &mut usize,
    vram_cap: usize,
) -> Result<GpuMatrix, String> {
    if spec.dims_2d() != Some((expected_cols, expected_rows)) {
        return Err(format!(
            "tensor {} dims {:?} != [{expected_cols}, {expected_rows}]",
            spec.name, spec.dims
        ));
    }
    let raw = read_tensor_bytes_cow(m, spec)?;
    match target_trunk_tensor_dtype(spec, trunk_quant, trunk_q4k_head) {
        Some(GgmlType::Q8_0) if spec.ty == GgmlType::BF16 => {
            let q8_raw = quantize_bf16_matrix_to_q8_0_parallel(
                raw.as_slice(),
                expected_rows,
                expected_cols,
                pool,
            )?;
            GpuMatrix::upload_raw_staged(
                ctx,
                stream,
                GgmlType::Q8_0,
                expected_rows,
                expected_cols,
                &q8_raw,
                staging,
                vram_used,
                vram_cap,
            )
        }
        Some(GgmlType::Q4_K) => {
            let q4k_raw = quantize_matrix_to_q4_k_parallel(
                spec.ty,
                raw.as_slice(),
                expected_rows,
                expected_cols,
                pool,
            )?;
            GpuMatrix::upload_raw_staged(
                ctx,
                stream,
                GgmlType::Q4_K,
                expected_rows,
                expected_cols,
                &q4k_raw,
                staging,
                vram_used,
                vram_cap,
            )
        }
        _ => GpuMatrix::upload_raw_staged(
            ctx,
            stream,
            spec.ty,
            expected_rows,
            expected_cols,
            raw.as_slice(),
            staging,
            vram_used,
            vram_cap,
        ),
    }
}

fn read_expert_slice_into_slice(
    m: &GgufModel,
    spec: &NemoChonkTensorSpec,
    eid: usize,
    dst: &mut [u8],
) -> Result<(), String> {
    let expert_bytes = dst.len();
    let off = eid
        .checked_mul(expert_bytes)
        .ok_or_else(|| format!("{} expert offset overflow", spec.name))?;
    let end = off
        .checked_add(expert_bytes)
        .ok_or_else(|| format!("{} expert end overflow", spec.name))?;
    if end > spec.nbytes {
        return Err(format!(
            "{} expert {eid} slice {off}..{end} exceeds {}",
            spec.name, spec.nbytes
        ));
    }
    if let Some(bytes) = m.tensor_bytes(&spec.name) {
        dst.copy_from_slice(&bytes[off..end]);
        return Ok(());
    }
    if let Some((file, base_off, _)) = m.tensor_file_loc(&spec.name) {
        #[cfg(unix)]
        {
            file.read_exact_at(dst, base_off + off as u64).map_err(|e| {
                format!(
                    "read_exact_at {} expert {eid} failed: {e}",
                    spec.name
                )
            })?;
            return Ok(());
        }
        #[cfg(not(unix))]
        {
            let _ = (file, base_off);
            return Err("non-mmap GGUF expert read requires unix FileExt".to_string());
        }
    }
    Err(format!("missing tensor data for {}", spec.name))
}

#[inline]
pub fn mxfp4_soa16_supported(fe: usize, dl: usize) -> bool {
    fe > 0 && dl > 0 && fe % 256 == 0 && dl % 256 == 0
}

#[allow(clippy::too_many_arguments)]
fn build_vram_expert_table(
    ctx: &CudaContext,
    stream: &CudaStream,
    pool_bufs: &[GpuPoolSlab],
    pool_strides: &[usize],
    vcache: &NemoChonkVcache,
    n_moe: usize,
    n_expert: usize,
    vram_used: &mut usize,
    vram_cap: usize,
) -> Result<Option<CudaBuffer>, String> {
    if n_moe == 0 || n_expert == 0 {
        return Ok(None);
    }
    let total = n_moe
        .checked_mul(n_expert)
        .ok_or_else(|| "vram_expert_table size overflow".to_string())?;
    let mut host = vec![0u64; total];
    for il in 0..n_moe {
        for eid in 0..n_expert {
            if let Some((pidx, slot)) = vcache.lookup_vram_slot(il, eid) {
                if let (Some(buf), Some(&stride)) = (pool_bufs.get(pidx), pool_strides.get(pidx)) {
                    host[il * n_expert + eid] =
                        buf.as_device_ptr() + (slot.saturating_mul(stride)) as u64;
                }
            }
        }
    }
    let buf = alloc_tracked(ctx, total.saturating_mul(8), vram_used, vram_cap)?;
    buf.upload_async(&host, stream)?;
    Ok(Some(buf))
}

#[allow(clippy::too_many_arguments)]
pub fn load_gpu_and_cpu_arena_from_gguf(
    ctx: &CudaContext,
    ptx: &NemoChonkPtx,
    stream: &CudaStream,
    m: &GgufModel,
    cfg: &NemoChonkConfig,
    tmap: &NemoChonkTensorMap,
    vcache: &NemoChonkVcache,
    vram_cap_bytes: usize,
    strict_node0: bool,
    trunk_quant: NemoChonkTrunkQuant,
    trunk_q4k_head: bool,
    dax_cfg: DaxThrottleConfig,
    hugetlb_1g: bool,
    sparse_wdown: bool,
    use_vmm_vcache: bool,
    pool: Option<&PinnedWorkerPool>,
) -> Result<
    (
        GpuModelWeights,
        RawWeightMatrix,
        Option<NemochonkCpuArena>,
        Option<OptaneDaxDirectStore>,
    ),
    String,
> {
    let d = cfg.n_embd;
    let s_cnt = cfg.wide_stream_count;
    let dl = cfg.moe_latent_size;
    let mut vram_used = 0usize;
    let mut staging = PinnedUploadStaging::new(ctx);

    let tok_raw = read_tensor_bytes(m, &tmap.token_embd)?;
    let token_embd = RawWeightMatrix::from_bytes(tmap.token_embd.ty, cfg.vocab_size, d, tok_raw)?;

    let output = upload_gguf_matrix(
        ctx,
        stream,
        m,
        &tmap.output,
        d,
        cfg.vocab_size,
        trunk_quant,
        trunk_q4k_head,
        pool,
        &mut staging,
        &mut vram_used,
        vram_cap_bytes,
    )?;
    let output_norm = upload_gguf_f32(
        ctx,
        stream,
        m,
        &tmap.output_norm,
        d,
        &mut vram_used,
        vram_cap_bytes,
    )?;
    let hc_head_read = upload_gguf_f32(
        ctx,
        stream,
        m,
        &tmap.hc_head_read,
        s_cnt,
        &mut vram_used,
        vram_cap_bytes,
    )?;

    let mut moe_layer_indices: Vec<usize> = Vec::new();
    let mut moe_up_bytes: Vec<usize> = Vec::new();
    let mut moe_down_bytes: Vec<usize> = Vec::new();
    let mut moe_soa16: Vec<bool> = Vec::new();
    let mut moe_down_col_major: Vec<bool> = Vec::new();
    let mut arena_need_bytes = 0usize;
    let mut max_exp_up_b = 0usize;
    let mut max_exp_dn_b = 0usize;
    let mut max_stage_up_b = 0usize;
    let mut max_stage_dn_b = 0usize;

    for lt in &tmap.layers {
        if let NemoChonkFfnTensors::LatentMoE {
            ffn_up_exps,
            ffn_down_exps,
            ..
        } = &lt.ffn
        {
            let il = lt.layer;
            let fe = cfg.expert_feed_forward_length[il];
            if ffn_up_exps.ty != GgmlType::MXFP4 || ffn_down_exps.ty != GgmlType::MXFP4 {
                return Err(format!(
                    "GPU runtime currently requires MXFP4 routed experts on blk.{il}, got up={:?} down={:?}",
                    ffn_up_exps.ty, ffn_down_exps.ty
                ));
            }
            let up_b = GgmlType::MXFP4
                .nbytes(dl)
                .map_err(|e| e.to_string())?
                .saturating_mul(fe);
            let dn_b = GgmlType::MXFP4
                .nbytes(fe)
                .map_err(|e| e.to_string())?
                .saturating_mul(dl);
            max_exp_up_b = max_exp_up_b.max(up_b);
            max_exp_dn_b = max_exp_dn_b.max(dn_b);
            moe_layer_indices.push(il);
            moe_up_bytes.push(up_b);
            moe_down_bytes.push(dn_b);
            moe_soa16.push(mxfp4_soa16_supported(fe, dl));
            moe_down_col_major.push(sparse_wdown_enabled_for_matrix(
                sparse_wdown,
                WDownMatrixKind::RoutedExpertMxfp4,
                ffn_down_exps.ty,
                fe,
                dl,
            ));

            let raw_r4_up_b = r4_matrix_bytes(fe, dl)?;
            let raw_cm_dn_b = col_major_mxfp4_bytes(dl, fe)?;
            max_stage_up_b = max_stage_up_b.max(up_b).max(raw_r4_up_b);
            max_stage_dn_b = max_stage_dn_b.max(dn_b).max(raw_cm_dn_b);
            let r4_up_b = align_up_64(raw_r4_up_b)?;
            let cm_dn_b = align_up_64(raw_cm_dn_b)?;
            let per_exp = r4_up_b
                .checked_add(cm_dn_b)
                .ok_or_else(|| "Zone-A per-expert overflow".to_string())?;
            let moe_idx = moe_layer_indices.len() - 1;
            let mut zone_a_cnt = 0usize;
            for eid in 0..cfg.n_expert {
                if (!vcache.arena_exclusive() && !vcache.allow_optane_dax())
                    || vcache.lookup_tier(moe_idx, eid) == crate::vcache::NemoChonkExpertTier::ZoneAR4
                {
                    zone_a_cnt += 1;
                }
            }
            arena_need_bytes = arena_need_bytes
                .checked_add(per_exp.saturating_mul(zone_a_cnt))
                .ok_or_else(|| "Zone-A arena size overflow".to_string())?;
        }
    }

    let mut arena = if arena_need_bytes > 0 {
        Some(NemochonkCpuArena::new_indexed_with_hugetlb(
            arena_need_bytes.saturating_add(4096),
            cfg.block_count(),
            cfg.n_expert,
            strict_node0,
            hugetlb_1g,
        )?)
    } else {
        None
    };

    let dax_store = if vcache.allow_optane_dax() {
        Some(OptaneDaxDirectStore::from_gguf(m, cfg, tmap, dax_cfg)?)
    } else {
        None
    };

    let mut pool_bufs = Vec::with_capacity(vcache.policy().pools().len());
    let mut pool_strides = Vec::with_capacity(vcache.policy().pools().len());
    let vmm_gran = if use_vmm_vcache {
        ctx.vmm_granularity()?.unwrap_or(0)
    } else {
        0
    };
    for pool in vcache.policy().pools() {
        let pbytes = pool.n_slots.saturating_mul(pool.slot_stride);
        let slab = if use_vmm_vcache && vmm_gran > 0 && pbytes > 0 {
            let n_chunks = pbytes.div_ceil(vmm_gran);
            let alloc_b = n_chunks
                .checked_mul(vmm_gran)
                .ok_or_else(|| "VMM vcache pool size overflow".to_string())?;
            let next = vram_used
                .checked_add(alloc_b)
                .ok_or_else(|| "VRAM accounting overflow".to_string())?;
            if next > vram_cap_bytes {
                return Err(format!(
                    "VRAM budget exceeded allocating VMM vcache pool: {} MiB > cap {} MiB",
                    next >> 20,
                    vram_cap_bytes >> 20
                ));
            }
            let mut range = ctx.reserve_vmm_range(alloc_b)?;
            for _ in 0..n_chunks {
                let chunk = ctx.create_vmm_chunk(vmm_gran)?;
                range.map_chunk(chunk).map_err(|(_, e)| e)?;
            }
            vram_used = next;
            GpuPoolSlab::Vmm(range)
        } else {
            GpuPoolSlab::Eager(alloc_tracked(ctx, pbytes, &mut vram_used, vram_cap_bytes)?)
        };
        pool_bufs.push(slab);
        pool_strides.push(pool.slot_stride);
    }

    let stage_up = if max_stage_up_b > 0 {
        Some(alloc_tracked(
            ctx,
            max_stage_up_b.saturating_add(128),
            &mut vram_used,
            vram_cap_bytes,
        )?)
    } else {
        None
    };
    let stage_dn = if max_stage_dn_b > 0 {
        Some(alloc_tracked(
            ctx,
            max_stage_dn_b.saturating_add(128),
            &mut vram_used,
            vram_cap_bytes,
        )?)
    } else {
        None
    };

    let mut layers = Vec::with_capacity(cfg.n_layer);
    let mut mtp: Option<GpuMtpWeights> = None;
    let mut moe_cursor = 0usize;
    let mut up_scratch = Vec::new();
    let mut dn_scratch = Vec::new();

    for lt in &tmap.layers {
        let il = lt.layer;
        let attn_norm = upload_gguf_f32(ctx, stream, m, &lt.attn_norm, d, &mut vram_used, vram_cap_bytes)?;

        let load_mqa = |mixer_t: &NemoChonkMixerTensors,
                        stg: &mut PinnedUploadStaging,
                        vram_u: &mut usize|
         -> Result<GpuMqaDsaWeights, String> {
            let NemoChonkMixerTensors::MqaDsa {
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                idx_q_norm_w,
                idx_q_norm_b,
                idx_k_norm_w,
                idx_k_norm_b,
                idx_attn_q_b,
                idx_attn_k,
                idx_proj,
            } = mixer_t
            else {
                return Err(format!("expected MqaDsa mixer on blk.{il}"));
            };
            let n_kv = cfg.n_head_kv_per_layer[il];
            Ok(GpuMqaDsaWeights {
                attn_q: upload_gguf_matrix(ctx, stream, m, attn_q, d, cfg.n_head * cfg.head_dim, trunk_quant, trunk_q4k_head, pool, stg, vram_u, vram_cap_bytes)?,
                attn_k: upload_gguf_matrix(ctx, stream, m, attn_k, d, n_kv * cfg.head_dim, trunk_quant, trunk_q4k_head, pool, stg, vram_u, vram_cap_bytes)?,
                attn_v: upload_gguf_matrix(ctx, stream, m, attn_v, d, n_kv * cfg.value_head_dim, trunk_quant, trunk_q4k_head, pool, stg, vram_u, vram_cap_bytes)?,
                attn_output: upload_gguf_matrix(ctx, stream, m, attn_output, cfg.n_head * cfg.value_head_dim, d, trunk_quant, trunk_q4k_head, pool, stg, vram_u, vram_cap_bytes)?,
                attn_output_lora: None,
                idx_q_norm_w: upload_gguf_f32(ctx, stream, m, idx_q_norm_w, d, vram_u, vram_cap_bytes)?,
                idx_q_norm_b: upload_gguf_f32(ctx, stream, m, idx_q_norm_b, d, vram_u, vram_cap_bytes)?,
                idx_k_norm_w: upload_gguf_f32(ctx, stream, m, idx_k_norm_w, cfg.indexer_head_dim, vram_u, vram_cap_bytes)?,
                idx_k_norm_b: upload_gguf_f32(ctx, stream, m, idx_k_norm_b, cfg.indexer_head_dim, vram_u, vram_cap_bytes)?,
                idx_attn_q_b: upload_gguf_matrix(ctx, stream, m, idx_attn_q_b, d, cfg.indexer_n_head * cfg.indexer_head_dim, trunk_quant, trunk_q4k_head, pool, stg, vram_u, vram_cap_bytes)?,
                idx_attn_k: upload_gguf_matrix(ctx, stream, m, idx_attn_k, d, cfg.indexer_head_dim, trunk_quant, trunk_q4k_head, pool, stg, vram_u, vram_cap_bytes)?,
                idx_proj: upload_gguf_matrix(ctx, stream, m, idx_proj, d, cfg.indexer_n_head, trunk_quant, trunk_q4k_head, pool, stg, vram_u, vram_cap_bytes)?,
            })
        };

        let mut load_moe = |ffn_t: &NemoChonkFfnTensors,
                            stg: &mut PinnedUploadStaging,
                            vram_u: &mut usize|
         -> Result<GpuLatentMoeWeights, String> {
            let NemoChonkFfnTensors::LatentMoE {
                ffn_norm,
                ffn_pre_exp_norm,
                ffn_gate_inp,
                exp_probs_b,
                ffn_latent_down,
                ffn_latent_up,
                ffn_routed_norm,
                ffn_up_exps,
                ffn_down_exps,
                ffn_up_shexp,
                ffn_down_shexp,
            } = ffn_t
            else {
                return Err(format!("expected LatentMoE ffn on blk.{il}"));
            };
            let moe_idx = moe_cursor;
            moe_cursor += 1;
            let fe = cfg.expert_feed_forward_length[il];
            let up_b = moe_up_bytes[moe_idx];
            let dn_b = moe_down_bytes[moe_idx];
            let use_soa16 = moe_soa16[moe_idx];
            let use_down_col = moe_down_col_major[moe_idx];

            let mut zone_a_eids = Vec::with_capacity(cfg.n_expert);
            let mut vram_eids = Vec::new();
            for eid in 0..cfg.n_expert {
                if let Some((pidx, slot)) = vcache.lookup_vram_slot(moe_idx, eid) {
                    vram_eids.push((eid, pidx, slot));
                }
                if (!vcache.arena_exclusive() && !vcache.allow_optane_dax())
                    || vcache.lookup_tier(moe_idx, eid) == crate::vcache::NemoChonkExpertTier::ZoneAR4
                {
                    zone_a_eids.push(eid);
                }
            }

            if !zone_a_eids.is_empty() {
                if let Some(ar) = &mut arena {
                    ar.insert_layer_mxfp4_from_gguf_parallel(
                        m,
                        il,
                        ffn_up_exps,
                        ffn_down_exps,
                        dl,
                        fe,
                        &zone_a_eids,
                        pool,
                    )?;
                }
            }

            let per_exp_b = up_b
                .checked_add(dn_b)
                .ok_or_else(|| "VRAM expert staging size overflow".to_string())?;
            let slot_cap = stg.slot_bytes();
            if slot_cap >= per_exp_b && per_exp_b > 0 {
                let batch_cap = (slot_cap / per_exp_b).max(1);
                let mut start = 0usize;
                while start < vram_eids.len() {
                    let end = (start + batch_cap).min(vram_eids.len());
                    let batch = &vram_eids[start..end];
                    if let Some(slot_idx) = stg.acquire_slot_idx()? {
                        if let Some(slots) = &mut stg.slots {
                            let slot = &mut slots[slot_idx];
                            {
                                let dst_all = slot.buf.as_mut_slice();
                                for (bi, &(eid, _, _)) in batch.iter().enumerate() {
                                    let base = bi * per_exp_b;
                                    read_expert_slice_into_slice(
                                        m,
                                        ffn_up_exps,
                                        eid,
                                        &mut dst_all[base..base + up_b],
                                    )?;
                                    read_expert_slice_into_slice(
                                        m,
                                        ffn_down_exps,
                                        eid,
                                        &mut dst_all[base + up_b..base + per_exp_b],
                                    )?;
                                }
                            }
                            let src_all = slot.buf.as_slice();
                            for (bi, &(_eid, pidx, slot_id)) in batch.iter().enumerate() {
                                let base = bi * per_exp_b;
                                let up_slice = &src_all[base..base + up_b];
                                let dn_slice = &src_all[base + up_b..base + per_exp_b];
                                let slot_off = slot_id.saturating_mul(pool_strides[pidx]);
                                let dst_base = pool_bufs[pidx].as_device_ptr() + slot_off as u64;
                                let dst_up = dst_base;
                                let dst_dn = dst_base + up_b as u64;
                                if use_soa16 {
                                    let su = stage_up.as_ref().ok_or_else(|| {
                                        "load_gpu_and_cpu_arena_from_gguf missing stage_up for SoA16"
                                            .to_string()
                                    })?;
                                    su.upload_at_async(0, up_slice, stream)?;
                                    ptx.repack_mxfp4_soa16(su.as_device_ptr(), dst_up, fe, dl, stream)?;
                                } else {
                                    pool_bufs[pidx].upload_at_async(slot_off, up_slice, stream)?;
                                }
                                if use_down_col {
                                    let sd = stage_dn.as_ref().ok_or_else(|| {
                                        "load_gpu_and_cpu_arena_from_gguf missing stage_dn for ColMajor"
                                            .to_string()
                                    })?;
                                    sd.upload_at_async(0, dn_slice, stream)?;
                                    ptx.repack_mxfp4_col_major(sd.as_device_ptr(), dst_dn, dl, fe, stream)?;
                                } else if use_soa16 {
                                    let sd = stage_dn.as_ref().ok_or_else(|| {
                                        "load_gpu_and_cpu_arena_from_gguf missing stage_dn for SoA16"
                                            .to_string()
                                    })?;
                                    sd.upload_at_async(0, dn_slice, stream)?;
                                    ptx.repack_mxfp4_soa16(sd.as_device_ptr(), dst_dn, dl, fe, stream)?;
                                } else {
                                    pool_bufs[pidx].upload_at_async(slot_off + up_b, dn_slice, stream)?;
                                }
                            }
                            slot.ev.record(stream)?;
                            slot.armed = true;
                        }
                    }
                    start = end;
                }
            } else {
                for &(eid, pidx, slot) in &vram_eids {
                    up_scratch.resize(up_b, 0);
                    dn_scratch.resize(dn_b, 0);
                    read_expert_slice_into_slice(m, ffn_up_exps, eid, &mut up_scratch)?;
                    read_expert_slice_into_slice(m, ffn_down_exps, eid, &mut dn_scratch)?;
                    let slot_off = slot.saturating_mul(pool_strides[pidx]);
                    let dst_base = pool_bufs[pidx].as_device_ptr() + slot_off as u64;
                    let dst_up = dst_base;
                    let dst_dn = dst_base + up_b as u64;
                    if use_soa16 {
                        let su = stage_up.as_ref().ok_or_else(|| {
                            "load_gpu_and_cpu_arena_from_gguf missing stage_up for SoA16".to_string()
                        })?;
                        stg.upload_bytes(su, 0, &up_scratch, stream)?;
                        ptx.repack_mxfp4_soa16(su.as_device_ptr(), dst_up, fe, dl, stream)?;
                    } else {
                        stg.upload_bytes_slab(&pool_bufs[pidx], slot_off, &up_scratch, stream)?;
                    }
                    if use_down_col {
                        let sd = stage_dn.as_ref().ok_or_else(|| {
                            "load_gpu_and_cpu_arena_from_gguf missing stage_dn for ColMajor".to_string()
                        })?;
                        stg.upload_bytes(sd, 0, &dn_scratch, stream)?;
                        ptx.repack_mxfp4_col_major(sd.as_device_ptr(), dst_dn, dl, fe, stream)?;
                    } else if use_soa16 {
                        let sd = stage_dn.as_ref().ok_or_else(|| {
                            "load_gpu_and_cpu_arena_from_gguf missing stage_dn for SoA16".to_string()
                        })?;
                        stg.upload_bytes(sd, 0, &dn_scratch, stream)?;
                        ptx.repack_mxfp4_soa16(sd.as_device_ptr(), dst_dn, dl, fe, stream)?;
                    } else {
                        stg.upload_bytes_slab(&pool_bufs[pidx], slot_off + up_b, &dn_scratch, stream)?;
                    }
                    if !stg.is_pinned() {
                        stream.synchronize()?;
                    }
                }
            }

            let pre_norm = match ffn_pre_exp_norm {
                Some(spec) => Some(upload_gguf_f32(ctx, stream, m, spec, d, vram_u, vram_cap_bytes)?),
                None => None,
            };

            Ok(GpuLatentMoeWeights {
                layer_idx: il,
                moe_idx,
                expert_ff: fe,
                ffn_norm: upload_gguf_f32(ctx, stream, m, ffn_norm, d, vram_u, vram_cap_bytes)?,
                ffn_pre_exp_norm: pre_norm,
                ffn_gate_inp: upload_gguf_matrix(ctx, stream, m, ffn_gate_inp, d, cfg.n_expert, trunk_quant, trunk_q4k_head, pool, stg, vram_u, vram_cap_bytes)?,
                exp_probs_b: upload_gguf_f32(ctx, stream, m, exp_probs_b, cfg.n_expert, vram_u, vram_cap_bytes)?,
                ffn_latent_down: upload_gguf_matrix(ctx, stream, m, ffn_latent_down, d, dl, trunk_quant, trunk_q4k_head, pool, stg, vram_u, vram_cap_bytes)?,
                ffn_latent_up: upload_gguf_matrix(ctx, stream, m, ffn_latent_up, dl, d, trunk_quant, trunk_q4k_head, pool, stg, vram_u, vram_cap_bytes)?,
                ffn_latent_up_lora: None,
                ffn_routed_norm: upload_gguf_f32(ctx, stream, m, ffn_routed_norm, dl, vram_u, vram_cap_bytes)?,
                ffn_up_shexp: upload_gguf_matrix(ctx, stream, m, ffn_up_shexp, d, fe, trunk_quant, trunk_q4k_head, pool, stg, vram_u, vram_cap_bytes)?,
                ffn_down_shexp: upload_gguf_matrix(ctx, stream, m, ffn_down_shexp, fe, d, trunk_quant, trunk_q4k_head, pool, stg, vram_u, vram_cap_bytes)?,
                ffn_down_shexp_lora: None,
                router_steer_bias: None,
                router_steer_logit_space: false,
            })
        };

        match &lt.control {
            NemoChonkBlockControlTensors::Trunk {
                hc_attn_read,
                hc_attn_write,
                hc_attn_mix,
                hc_ffn,
                hc_moe_read,
            } => {
                let hc_attn_read_b = upload_gguf_f32(ctx, stream, m, hc_attn_read, s_cnt, &mut vram_used, vram_cap_bytes)?;
                let hc_attn_write_b = upload_gguf_f32(ctx, stream, m, hc_attn_write, s_cnt, &mut vram_used, vram_cap_bytes)?;
                let hc_attn_mix_b = upload_gguf_f32(ctx, stream, m, hc_attn_mix, s_cnt * s_cnt, &mut vram_used, vram_cap_bytes)?;
                let hc_ffn_b = match hc_ffn {
                    Some(wf) => Some(GpuWideResFfn {
                        hc_ffn_read: upload_gguf_f32(ctx, stream, m, &wf.hc_ffn_read, s_cnt, &mut vram_used, vram_cap_bytes)?,
                        hc_ffn_write: upload_gguf_f32(ctx, stream, m, &wf.hc_ffn_write, s_cnt, &mut vram_used, vram_cap_bytes)?,
                        hc_ffn_mix: upload_gguf_f32(ctx, stream, m, &wf.hc_ffn_mix, s_cnt * s_cnt, &mut vram_used, vram_cap_bytes)?,
                    }),
                    None => None,
                };
                let hc_moe_read_b = match hc_moe_read {
                    Some(spec) => Some(upload_gguf_f32(ctx, stream, m, spec, s_cnt, &mut vram_used, vram_cap_bytes)?),
                    None => None,
                };

                let mixer = match &lt.mixer {
                    NemoChonkMixerTensors::Gdp {
                        attn_q,
                        attn_k,
                        attn_v,
                        attn_output,
                        attn_gate,
                        ssm_conv1d,
                        ssm_alpha,
                        ssm_beta,
                        ssm_a,
                        ssm_dt_bias,
                        ssm_norm,
                    } => {
                        let q_dim = cfg.gdp_q_dim();
                        let k_dim = cfg.gdp_k_dim();
                        let v_dim = cfg.gdp_v_dim();
                        let h_cnt = cfg.ssm_group_count;
                        let r_cnt = cfg.ssm_num_householder;
                        let inner = cfg.ssm_inner_size;
                        let ch = cfg.gdp_conv_channels();
                        GpuMixerWeights::Gdp(GpuGdpWeights {
                            attn_q: upload_gguf_matrix(ctx, stream, m, attn_q, d, q_dim, trunk_quant, trunk_q4k_head, pool, &mut staging, &mut vram_used, vram_cap_bytes)?,
                            attn_k: upload_gguf_matrix(ctx, stream, m, attn_k, d, k_dim, trunk_quant, trunk_q4k_head, pool, &mut staging, &mut vram_used, vram_cap_bytes)?,
                            attn_v: upload_gguf_matrix(ctx, stream, m, attn_v, d, v_dim, trunk_quant, trunk_q4k_head, pool, &mut staging, &mut vram_used, vram_cap_bytes)?,
                            attn_output: upload_gguf_matrix(ctx, stream, m, attn_output, inner, d, trunk_quant, trunk_q4k_head, pool, &mut staging, &mut vram_used, vram_cap_bytes)?,
                            attn_output_lora: None,
                            attn_gate: upload_gguf_matrix(ctx, stream, m, attn_gate, d, inner, trunk_quant, trunk_q4k_head, pool, &mut staging, &mut vram_used, vram_cap_bytes)?,
                            ssm_conv1d: upload_gguf_f32(ctx, stream, m, ssm_conv1d, cfg.ssm_conv_kernel * ch, &mut vram_used, vram_cap_bytes)?,
                            ssm_alpha: upload_gguf_matrix(ctx, stream, m, ssm_alpha, d, h_cnt, trunk_quant, trunk_q4k_head, pool, &mut staging, &mut vram_used, vram_cap_bytes)?,
                            ssm_beta: upload_gguf_matrix(ctx, stream, m, ssm_beta, d, h_cnt * r_cnt, trunk_quant, trunk_q4k_head, pool, &mut staging, &mut vram_used, vram_cap_bytes)?,
                            ssm_a: upload_gguf_f32(ctx, stream, m, ssm_a, h_cnt, &mut vram_used, vram_cap_bytes)?,
                            ssm_dt_bias: upload_gguf_f32(ctx, stream, m, ssm_dt_bias, h_cnt, &mut vram_used, vram_cap_bytes)?,
                            ssm_norm: upload_gguf_f32(ctx, stream, m, ssm_norm, inner, &mut vram_used, vram_cap_bytes)?,
                        })
                    }
                    NemoChonkMixerTensors::MqaDsa { .. } => {
                        GpuMixerWeights::MqaDsa(load_mqa(&lt.mixer, &mut staging, &mut vram_used)?)
                    }
                };

                let ffn = match &lt.ffn {
                    NemoChonkFfnTensors::None => GpuFfnWeights::None,
                    NemoChonkFfnTensors::Dense {
                        ffn_norm,
                        ffn_up,
                        ffn_down,
                    } => {
                        let inter = cfg.feed_forward_length[il];
                        GpuFfnWeights::Dense {
                            inter_dim: inter,
                            ffn_norm: upload_gguf_f32(ctx, stream, m, ffn_norm, d, &mut vram_used, vram_cap_bytes)?,
                            ffn_up: upload_gguf_matrix(ctx, stream, m, ffn_up, d, inter, trunk_quant, trunk_q4k_head, pool, &mut staging, &mut vram_used, vram_cap_bytes)?,
                            ffn_down: upload_gguf_matrix(ctx, stream, m, ffn_down, inter, d, trunk_quant, trunk_q4k_head, pool, &mut staging, &mut vram_used, vram_cap_bytes)?,
                        }
                    }
                    NemoChonkFfnTensors::LatentMoE { .. } => {
                        GpuFfnWeights::LatentMoE(load_moe(&lt.ffn, &mut staging, &mut vram_used)?)
                    }
                };

                layers.push(GpuTrunkLayer {
                    layer_idx: il,
                    attn_norm,
                    hc_attn_read: hc_attn_read_b,
                    hc_attn_write: hc_attn_write_b,
                    hc_attn_mix: hc_attn_mix_b,
                    hc_ffn: hc_ffn_b,
                    hc_moe_read: hc_moe_read_b,
                    mixer,
                    ffn,
                });
            }
            NemoChonkBlockControlTensors::Mtp {
                nextn_eh_proj,
                nextn_enorm,
                nextn_hnorm,
                nextn_shared_head_norm,
            } => {
                let mixer = load_mqa(&lt.mixer, &mut staging, &mut vram_used)?;
                let moe = load_moe(&lt.ffn, &mut staging, &mut vram_used)?;
                mtp = Some(GpuMtpWeights {
                    layer_idx: il,
                    nextn_eh_proj: upload_gguf_matrix(ctx, stream, m, nextn_eh_proj, 2 * d, d, trunk_quant, trunk_q4k_head, pool, &mut staging, &mut vram_used, vram_cap_bytes)?,
                    nextn_enorm: upload_gguf_f32(ctx, stream, m, nextn_enorm, d, &mut vram_used, vram_cap_bytes)?,
                    nextn_hnorm: upload_gguf_f32(ctx, stream, m, nextn_hnorm, d, &mut vram_used, vram_cap_bytes)?,
                    nextn_shared_head_norm: upload_gguf_f32(ctx, stream, m, nextn_shared_head_norm, d, &mut vram_used, vram_cap_bytes)?,
                    attn_norm,
                    mixer,
                    moe,
                });
            }
        }
    }

    staging.finish(stream)?;

    let n_layers = layers.len();
    let weights = GpuModelWeights {
        cfg: cfg.clone(),
        output,
        output_norm,
        hc_head_read,
        layers,
        mtp,
        vram_experts: GpuVramExpertPool {
            pool_bufs,
            pool_strides,
            moe_up_bytes,
            moe_down_bytes,
            moe_soa16,
            moe_down_col_major,
            resident_experts: vcache.policy().resident_experts,
            promote_stage_up: stage_up,
            promote_stage_dn: stage_dn,
            max_exp_up_bytes: max_exp_up_b,
            max_exp_dn_bytes: max_exp_dn_b,
            d_vram_table: None,
            vram_table_n_moe: 0,
            vram_table_n_expert: 0,
            d_resident_masks: None,
            resident_masks_n_moe: 0,
        },
        moe_layer_indices,
        vram_weight_bytes: vram_used,
        lora_hash: 0,
        lora_pair_count: 0,
        lora_vram_bytes: 0,
        ortho_ptx: None,
        ortho_proj_layers: (0..n_layers).map(|_| None).collect(),
        ortho_proj_mode: OrthoProjMode::HalfSpace,
        ortho_proj_hash: 0,
        ortho_proj_active_layers: 0,
        ortho_proj_vram_bytes: 0,
        router_steer_space: RouterSteerSpace::Selection,
        router_steer_hash: 0,
        router_steer_active_layers: 0,
        router_steer_vram_bytes: 0,
        engram_graft: None,
    };

    Ok((weights, token_embd, arena, dax_store))
}

fn upload_raw_matrix_from_cpu(
    ctx: &CudaContext,
    stream: &CudaStream,
    mat: &RawWeightMatrix,
    staging: &mut PinnedUploadStaging,
    vram_used: &mut usize,
    vram_cap: usize,
) -> Result<GpuMatrix, String> {
    GpuMatrix::upload_raw_staged(
        ctx, stream, mat.ty, mat.rows, mat.cols, &mat.raw, staging, vram_used, vram_cap,
    )
}

fn upload_opt_lora_from_cpu(
    ctx: &CudaContext,
    stream: &CudaStream,
    pair: Option<&CpuLoraPair>,
    vram_used: &mut usize,
    vram_cap: usize,
) -> Result<Option<GpuLoraPair>, String> {
    match pair {
        Some(p) => Ok(Some(GpuLoraPair::upload_f32(
            ctx, stream, p.rank, p.in_dim, p.out_dim, &p.a, &p.b_t, vram_used, vram_cap,
        )?)),
        None => Ok(None),
    }
}

#[allow(clippy::too_many_arguments)]
fn upload_mqa_from_cpu(
    ctx: &CudaContext,
    stream: &CudaStream,
    w: &crate::forward_cpu::MqaDsaCpuWeights,
    attn_output_lora: Option<&CpuLoraPair>,
    staging: &mut PinnedUploadStaging,
    vram_used: &mut usize,
    vram_cap: usize,
) -> Result<GpuMqaDsaWeights, String> {
    Ok(GpuMqaDsaWeights {
        attn_q: upload_raw_matrix_from_cpu(ctx, stream, &w.attn_q, staging, vram_used, vram_cap)?,
        attn_k: upload_raw_matrix_from_cpu(ctx, stream, &w.attn_k, staging, vram_used, vram_cap)?,
        attn_v: upload_raw_matrix_from_cpu(ctx, stream, &w.attn_v, staging, vram_used, vram_cap)?,
        attn_output: upload_raw_matrix_from_cpu(ctx, stream, &w.attn_output, staging, vram_used, vram_cap)?,
        attn_output_lora: upload_opt_lora_from_cpu(ctx, stream, attn_output_lora, vram_used, vram_cap)?,
        idx_q_norm_w: upload_f32_vec(ctx, stream, &w.idx_q_norm_w, vram_used, vram_cap)?,
        idx_q_norm_b: upload_f32_vec(ctx, stream, &w.idx_q_norm_b, vram_used, vram_cap)?,
        idx_k_norm_w: upload_f32_vec(ctx, stream, &w.idx_k_norm_w, vram_used, vram_cap)?,
        idx_k_norm_b: upload_f32_vec(ctx, stream, &w.idx_k_norm_b, vram_used, vram_cap)?,
        idx_attn_q_b: upload_raw_matrix_from_cpu(ctx, stream, &w.idx_attn_q_b, staging, vram_used, vram_cap)?,
        idx_attn_k: upload_raw_matrix_from_cpu(ctx, stream, &w.idx_attn_k, staging, vram_used, vram_cap)?,
        idx_proj: upload_raw_matrix_from_cpu(ctx, stream, &w.idx_proj, staging, vram_used, vram_cap)?,
    })
}

#[allow(clippy::too_many_arguments)]
fn upload_moe_from_cpu(
    ctx: &CudaContext,
    stream: &CudaStream,
    moe: &LatentMoeCpuWeights,
    moe_idx: usize,
    ffn_latent_up_lora: Option<&CpuLoraPair>,
    ffn_down_shexp_lora: Option<&CpuLoraPair>,
    staging: &mut PinnedUploadStaging,
    vram_used: &mut usize,
    vram_cap: usize,
) -> Result<GpuLatentMoeWeights, String> {
    let pre_norm = match &moe.ffn_pre_exp_norm {
        Some(v) => Some(upload_f32_vec(ctx, stream, v, vram_used, vram_cap)?),
        None => None,
    };
    Ok(GpuLatentMoeWeights {
        layer_idx: moe.layer_idx,
        moe_idx,
        expert_ff: moe.expert_ff,
        ffn_norm: upload_f32_vec(ctx, stream, &moe.ffn_norm, vram_used, vram_cap)?,
        ffn_pre_exp_norm: pre_norm,
        ffn_gate_inp: upload_raw_matrix_from_cpu(ctx, stream, &moe.ffn_gate_inp, staging, vram_used, vram_cap)?,
        exp_probs_b: upload_f32_vec(ctx, stream, &moe.exp_probs_b, vram_used, vram_cap)?,
        ffn_latent_down: upload_raw_matrix_from_cpu(ctx, stream, &moe.ffn_latent_down, staging, vram_used, vram_cap)?,
        ffn_latent_up: upload_raw_matrix_from_cpu(ctx, stream, &moe.ffn_latent_up, staging, vram_used, vram_cap)?,
        ffn_latent_up_lora: upload_opt_lora_from_cpu(ctx, stream, ffn_latent_up_lora, vram_used, vram_cap)?,
        ffn_routed_norm: upload_f32_vec(ctx, stream, &moe.ffn_routed_norm, vram_used, vram_cap)?,
        ffn_up_shexp: upload_raw_matrix_from_cpu(ctx, stream, &moe.ffn_up_shexp, staging, vram_used, vram_cap)?,
        ffn_down_shexp: upload_raw_matrix_from_cpu(ctx, stream, &moe.ffn_down_shexp, staging, vram_used, vram_cap)?,
        ffn_down_shexp_lora: upload_opt_lora_from_cpu(ctx, stream, ffn_down_shexp_lora, vram_used, vram_cap)?,
        router_steer_bias: None,
        router_steer_logit_space: false,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn upload_gpu_from_cpu_model(
    ctx: &CudaContext,
    ptx: &NemoChonkPtx,
    stream: &CudaStream,
    cpu_model: &NemoChonkCpuModel,
    vcache: &NemoChonkVcache,
    vram_cap_bytes: usize,
    sparse_wdown: bool,
) -> Result<(GpuModelWeights, RawWeightMatrix, Option<NemochonkCpuArena>), String> {
    let cfg = &cpu_model.cfg;
    let dl = cfg.moe_latent_size;
    let mut vram_used = 0usize;
    let mut staging = PinnedUploadStaging::new(ctx);

    let output = upload_raw_matrix_from_cpu(
        ctx,
        stream,
        &cpu_model.output,
        &mut staging,
        &mut vram_used,
        vram_cap_bytes,
    )?;
    let output_norm = upload_f32_vec(ctx, stream, &cpu_model.output_norm, &mut vram_used, vram_cap_bytes)?;
    let hc_head_read = upload_f32_vec(ctx, stream, &cpu_model.hc_head_read, &mut vram_used, vram_cap_bytes)?;

    let mut moe_layer_indices = Vec::new();
    let mut moe_up_bytes = Vec::new();
    let mut moe_down_bytes = Vec::new();
    let mut moe_soa16 = Vec::new();
    let mut moe_down_col_major = Vec::new();
    let mut layers = Vec::with_capacity(cpu_model.layers.len());
    let mut arena_need_bytes = 0usize;
    let mut max_exp_up_b = 0usize;
    let mut max_exp_dn_b = 0usize;
    let mut max_stage_up_b = 0usize;
    let mut max_stage_dn_b = 0usize;

    let mut register_moe = |moe: &LatentMoeCpuWeights| -> Result<usize, String> {
        let moe_idx = moe_layer_indices.len();
        let fe = moe.expert_ff;
        let up_b = GgmlType::MXFP4
            .nbytes(dl)
            .map_err(|e| e.to_string())?
            .saturating_mul(fe);
        let dn_b = GgmlType::MXFP4
            .nbytes(fe)
            .map_err(|e| e.to_string())?
            .saturating_mul(dl);
        max_exp_up_b = max_exp_up_b.max(up_b);
        max_exp_dn_b = max_exp_dn_b.max(dn_b);
        moe_layer_indices.push(moe.layer_idx);
        moe_up_bytes.push(up_b);
        moe_down_bytes.push(dn_b);
        moe_soa16.push(mxfp4_soa16_supported(fe, dl));
        moe_down_col_major.push(sparse_wdown_enabled_for_matrix(
            sparse_wdown,
            WDownMatrixKind::RoutedExpertMxfp4,
            GgmlType::MXFP4,
            fe,
            dl,
        ));
        let raw_r4_up_b = r4_matrix_bytes(fe, dl)?;
        let raw_cm_dn_b = col_major_mxfp4_bytes(dl, fe)?;
        max_stage_up_b = max_stage_up_b.max(up_b).max(raw_r4_up_b);
        max_stage_dn_b = max_stage_dn_b.max(dn_b).max(raw_cm_dn_b);
        let r4_up_b = align_up_64(raw_r4_up_b)?;
        let cm_dn_b = align_up_64(raw_cm_dn_b)?;
        arena_need_bytes = arena_need_bytes
            .saturating_add((r4_up_b + cm_dn_b).saturating_mul(cfg.n_expert));
        Ok(moe_idx)
    };

    for l in &cpu_model.layers {
        let attn_norm = upload_f32_vec(ctx, stream, &l.attn_norm, &mut vram_used, vram_cap_bytes)?;
        let hc_attn_read = upload_f32_vec(ctx, stream, &l.hc_attn_read, &mut vram_used, vram_cap_bytes)?;
        let hc_attn_write = upload_f32_vec(ctx, stream, &l.hc_attn_write, &mut vram_used, vram_cap_bytes)?;
        let hc_attn_mix = upload_f32_vec(ctx, stream, &l.hc_attn_mix, &mut vram_used, vram_cap_bytes)?;
        let hc_ffn = match &l.hc_ffn {
            Some(wf) => Some(GpuWideResFfn {
                hc_ffn_read: upload_f32_vec(ctx, stream, &wf.hc_ffn_read, &mut vram_used, vram_cap_bytes)?,
                hc_ffn_write: upload_f32_vec(ctx, stream, &wf.hc_ffn_write, &mut vram_used, vram_cap_bytes)?,
                hc_ffn_mix: upload_f32_vec(ctx, stream, &wf.hc_ffn_mix, &mut vram_used, vram_cap_bytes)?,
            }),
            None => None,
        };
        let hc_moe_read = match &l.hc_moe_read {
            Some(v) => Some(upload_f32_vec(ctx, stream, v, &mut vram_used, vram_cap_bytes)?),
            None => None,
        };
        let ll = cpu_model.lora_layers.get(l.layer_idx);
        let lora_vram_start = vram_used;
        let mixer = match &l.mixer {
            CpuMixerWeights::Gdp(g) => GpuMixerWeights::Gdp(GpuGdpWeights {
                attn_q: upload_raw_matrix_from_cpu(ctx, stream, &g.attn_q, &mut staging, &mut vram_used, vram_cap_bytes)?,
                attn_k: upload_raw_matrix_from_cpu(ctx, stream, &g.attn_k, &mut staging, &mut vram_used, vram_cap_bytes)?,
                attn_v: upload_raw_matrix_from_cpu(ctx, stream, &g.attn_v, &mut staging, &mut vram_used, vram_cap_bytes)?,
                attn_output: upload_raw_matrix_from_cpu(ctx, stream, &g.attn_output, &mut staging, &mut vram_used, vram_cap_bytes)?,
                attn_output_lora: upload_opt_lora_from_cpu(
                    ctx,
                    stream,
                    ll.and_then(|x| x.attn_output.as_ref()),
                    &mut vram_used,
                    vram_cap_bytes,
                )?,
                attn_gate: upload_raw_matrix_from_cpu(ctx, stream, &g.attn_gate, &mut staging, &mut vram_used, vram_cap_bytes)?,
                ssm_conv1d: upload_f32_vec(ctx, stream, &g.ssm_conv1d, &mut vram_used, vram_cap_bytes)?,
                ssm_alpha: upload_raw_matrix_from_cpu(ctx, stream, &g.ssm_alpha, &mut staging, &mut vram_used, vram_cap_bytes)?,
                ssm_beta: upload_raw_matrix_from_cpu(ctx, stream, &g.ssm_beta, &mut staging, &mut vram_used, vram_cap_bytes)?,
                ssm_a: upload_f32_vec(ctx, stream, &g.ssm_a, &mut vram_used, vram_cap_bytes)?,
                ssm_dt_bias: upload_f32_vec(ctx, stream, &g.ssm_dt_bias, &mut vram_used, vram_cap_bytes)?,
                ssm_norm: upload_f32_vec(ctx, stream, &g.ssm_norm, &mut vram_used, vram_cap_bytes)?,
            }),
            CpuMixerWeights::MqaDsa(mqa) => GpuMixerWeights::MqaDsa(upload_mqa_from_cpu(
                ctx,
                stream,
                mqa,
                ll.and_then(|x| x.attn_output.as_ref()),
                &mut staging,
                &mut vram_used,
                vram_cap_bytes,
            )?),
        };
        let ffn = match &l.ffn {
            CpuFfnWeights::None => GpuFfnWeights::None,
            CpuFfnWeights::Dense {
                inter_dim,
                ffn_norm,
                ffn_up,
                ffn_down,
            } => GpuFfnWeights::Dense {
                inter_dim: *inter_dim,
                ffn_norm: upload_f32_vec(ctx, stream, ffn_norm, &mut vram_used, vram_cap_bytes)?,
                ffn_up: upload_raw_matrix_from_cpu(ctx, stream, ffn_up, &mut staging, &mut vram_used, vram_cap_bytes)?,
                ffn_down: upload_raw_matrix_from_cpu(ctx, stream, ffn_down, &mut staging, &mut vram_used, vram_cap_bytes)?,
            },
            CpuFfnWeights::LatentMoE(moe) => {
                let moe_idx = register_moe(moe)?;
                GpuFfnWeights::LatentMoE(upload_moe_from_cpu(
                    ctx,
                    stream,
                    moe,
                    moe_idx,
                    ll.and_then(|x| x.ffn_latent_up.as_ref()),
                    ll.and_then(|x| x.ffn_down_shexp.as_ref()),
                    &mut staging,
                    &mut vram_used,
                    vram_cap_bytes,
                )?)
            }
        };
        let _ = lora_vram_start;
        layers.push(GpuTrunkLayer {
            layer_idx: l.layer_idx,
            attn_norm,
            hc_attn_read,
            hc_attn_write,
            hc_attn_mix,
            hc_ffn,
            hc_moe_read,
            mixer,
            ffn,
        });
    }

    let mtp = match &cpu_model.mtp {
        Some(m) => {
            let moe_idx = register_moe(&m.moe)?;
            Some(GpuMtpWeights {
                layer_idx: m.layer_idx,
                nextn_eh_proj: upload_raw_matrix_from_cpu(ctx, stream, &m.nextn_eh_proj, &mut staging, &mut vram_used, vram_cap_bytes)?,
                nextn_enorm: upload_f32_vec(ctx, stream, &m.nextn_enorm, &mut vram_used, vram_cap_bytes)?,
                nextn_hnorm: upload_f32_vec(ctx, stream, &m.nextn_hnorm, &mut vram_used, vram_cap_bytes)?,
                nextn_shared_head_norm: upload_f32_vec(ctx, stream, &m.nextn_shared_head_norm, &mut vram_used, vram_cap_bytes)?,
                attn_norm: upload_f32_vec(ctx, stream, &m.attn_norm, &mut vram_used, vram_cap_bytes)?,
                mixer: upload_mqa_from_cpu(ctx, stream, &m.mixer, None, &mut staging, &mut vram_used, vram_cap_bytes)?,
                moe: upload_moe_from_cpu(ctx, stream, &m.moe, moe_idx, None, None, &mut staging, &mut vram_used, vram_cap_bytes)?,
            })
        }
        None => None,
    };

    let mut arena = if arena_need_bytes > 0 {
        Some(NemochonkCpuArena::new_indexed(
            arena_need_bytes.saturating_add(4096),
            cfg.block_count(),
            cfg.n_expert,
            false,
        )?)
    } else {
        None
    };

    let mut pool_bufs = Vec::with_capacity(vcache.policy().pools().len());
    let mut pool_strides = Vec::with_capacity(vcache.policy().pools().len());
    for pool in vcache.policy().pools() {
        let pbytes = pool.n_slots.saturating_mul(pool.slot_stride);
        let buf = alloc_tracked(ctx, pbytes, &mut vram_used, vram_cap_bytes)?;
        pool_bufs.push(GpuPoolSlab::Eager(buf));
        pool_strides.push(pool.slot_stride);
    }

    let stage_up = if max_stage_up_b > 0 {
        Some(alloc_tracked(
            ctx,
            max_stage_up_b.saturating_add(128),
            &mut vram_used,
            vram_cap_bytes,
        )?)
    } else {
        None
    };
    let stage_dn = if max_stage_dn_b > 0 {
        Some(alloc_tracked(
            ctx,
            max_stage_dn_b.saturating_add(128),
            &mut vram_used,
            vram_cap_bytes,
        )?)
    } else {
        None
    };

    let mut copy_layer_experts = |moe: &LatentMoeCpuWeights, moe_idx: usize| -> Result<(), String> {
        let fe = moe.expert_ff;
        let up_b = moe_up_bytes[moe_idx];
        let dn_b = moe_down_bytes[moe_idx];
        let use_soa16 = moe_soa16[moe_idx];
        let use_down_col = moe_down_col_major[moe_idx];
        let mut raw_up = vec![0u8; up_b];
        let mut raw_dn = vec![0u8; dn_b];
        for eid in 0..cfg.n_expert {
            let mut arena_dn_col: Option<&[u8]> = None;
            match &moe.routed_storage {
                RoutedExpertsStorage::ArenaMxfp4 => {
                    let src_ar = cpu_model
                        .arena
                        .as_ref()
                        .ok_or_else(|| "cpu_model missing arena for ArenaMxfp4".to_string())?;
                    let view = src_ar
                        .get_expert(moe.layer_idx, eid)
                        .ok_or_else(|| format!("missing arena expert ({}, {eid})", moe.layer_idx))?;
                    crate::repack_r4::unrepack_mxfp4_from_r4_into(
                        view.w_up_r4,
                        fe,
                        dl,
                        &mut raw_up,
                    )?;
                    crate::repack_r4::unrepack_col_major_mxfp4_wdown_into(
                        view.w_down_col.data,
                        dl,
                        fe,
                        &mut raw_dn,
                    )?;
                    arena_dn_col = Some(view.w_down_col.data);
                }
                RoutedExpertsStorage::RawFallback {
                    ty_up,
                    ty_down,
                    up_expert_bytes,
                    down_expert_bytes,
                    up_raw,
                    down_raw,
                } => {
                    if *ty_up != GgmlType::MXFP4 || *ty_down != GgmlType::MXFP4 {
                        return Err(format!(
                            "upload_gpu_from_cpu_model requires MXFP4 routed experts, got up={ty_up:?} down={ty_down:?}"
                        ));
                    }
                    raw_up.copy_from_slice(&up_raw[eid * up_expert_bytes..(eid + 1) * up_expert_bytes]);
                    raw_dn.copy_from_slice(&down_raw[eid * down_expert_bytes..(eid + 1) * down_expert_bytes]);
                }
            }
            if let Some((pidx, slot)) = vcache.lookup_vram_slot(moe_idx, eid) {
                let slot_off = slot.saturating_mul(pool_strides[pidx]);
                let dst_base = pool_bufs[pidx].as_device_ptr() + slot_off as u64;
                if use_soa16 {
                    let su = stage_up.as_ref().ok_or_else(|| {
                        "upload_gpu_from_cpu_model missing stage_up for SoA16".to_string()
                    })?;
                    staging.upload_bytes(su, 0, &raw_up, stream)?;
                    ptx.repack_mxfp4_soa16(su.as_device_ptr(), dst_base, fe, dl, stream)?;
                } else {
                    staging.upload_bytes_slab(&pool_bufs[pidx], slot_off, &raw_up, stream)?;
                }
                if use_down_col {
                    if let Some(dn_col_slice) = arena_dn_col {
                        staging.upload_bytes_slab(&pool_bufs[pidx], slot_off + up_b, dn_col_slice, stream)?;
                    } else {
                        let sd = stage_dn.as_ref().ok_or_else(|| {
                            "upload_gpu_from_cpu_model missing stage_dn for ColMajor".to_string()
                        })?;
                        staging.upload_bytes(sd, 0, &raw_dn, stream)?;
                        ptx.repack_mxfp4_col_major(
                            sd.as_device_ptr(),
                            dst_base + up_b as u64,
                            dl,
                            fe,
                            stream,
                        )?;
                    }
                } else if use_soa16 {
                    let sd = stage_dn.as_ref().ok_or_else(|| {
                        "upload_gpu_from_cpu_model missing stage_dn for SoA16".to_string()
                    })?;
                    staging.upload_bytes(sd, 0, &raw_dn, stream)?;
                    ptx.repack_mxfp4_soa16(
                        sd.as_device_ptr(),
                        dst_base + up_b as u64,
                        dl,
                        fe,
                        stream,
                    )?;
                } else {
                    staging.upload_bytes_slab(&pool_bufs[pidx], slot_off + up_b, &raw_dn, stream)?;
                }
                if !staging.is_pinned() {
                    stream.synchronize()?;
                }
            }
            if let Some(ar) = &mut arena {
                ar.insert_expert_mxfp4(moe.layer_idx, eid, dl, fe, &raw_up, &raw_dn)?;
            }
        }
        Ok(())
    };

    let mut cur_moe = 0usize;
    for l in &cpu_model.layers {
        if let CpuFfnWeights::LatentMoE(moe) = &l.ffn {
            copy_layer_experts(moe, cur_moe)?;
            cur_moe += 1;
        }
    }
    if let Some(m) = &cpu_model.mtp {
        copy_layer_experts(&m.moe, cur_moe)?;
    }

    staging.finish(stream)?;

    let n_layers = layers.len();
    let weights = GpuModelWeights {
        cfg: cfg.clone(),
        output,
        output_norm,
        hc_head_read,
        layers,
        mtp,
        vram_experts: GpuVramExpertPool {
            pool_bufs,
            pool_strides,
            moe_up_bytes,
            moe_down_bytes,
            moe_soa16,
            moe_down_col_major,
            resident_experts: vcache.policy().resident_experts,
            promote_stage_up: stage_up,
            promote_stage_dn: stage_dn,
            max_exp_up_bytes: max_exp_up_b,
            max_exp_dn_bytes: max_exp_dn_b,
            d_vram_table: None,
            vram_table_n_moe: 0,
            vram_table_n_expert: 0,
            d_resident_masks: None,
            resident_masks_n_moe: 0,
        },
        moe_layer_indices,
        vram_weight_bytes: vram_used,
        lora_hash: cpu_model.lora_hash,
        lora_pair_count: cpu_model.lora_pair_count,
        lora_vram_bytes: 0,
        ortho_ptx: None,
        ortho_proj_layers: (0..n_layers).map(|_| None).collect(),
        ortho_proj_mode: OrthoProjMode::HalfSpace,
        ortho_proj_hash: 0,
        ortho_proj_active_layers: 0,
        ortho_proj_vram_bytes: 0,
        router_steer_space: RouterSteerSpace::Selection,
        router_steer_hash: 0,
        router_steer_active_layers: 0,
        router_steer_vram_bytes: 0,
        engram_graft: None,
    };

    Ok((weights, cpu_model.token_embd.clone(), arena))
}
