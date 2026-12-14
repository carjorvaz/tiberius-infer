use std::collections::BTreeMap;

use ti_cuda::ffi::CUdeviceptr;
use ti_cuda::CudaBuffer;

use crate::exl3_loader::TrellisCodebook;
use crate::exl3_math::EXL3_HADAMARD_DIM;

use super::gpu_weights::GpuMatrix;
use super::trunk::Glm53CudaKernels;

pub const GLM53_DEFAULT_PREFILL_CHUNK: usize = 8192;
pub const GLM53_DEFAULT_ATTN_SUB_CHUNK: usize = 2048;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillChunkPlan {
    pub token_start: usize,
    pub token_len: usize,
    pub attn_sub_chunks: usize,
    pub recon_scratch_bytes: usize,
}

pub fn plan_prefill_chunks(
    prompt_len: usize,
    max_chunk: usize,
    attn_sub_chunk: usize,
    recon_scratch_bytes: usize,
) -> Result<Vec<PrefillChunkPlan>, String> {
    if max_chunk == 0 || attn_sub_chunk == 0 {
        return Err("plan_prefill_chunks requires max_chunk > 0 and attn_sub_chunk > 0".to_string());
    }
    if recon_scratch_bytes == 0 {
        return Err("plan_prefill_chunks requires recon_scratch_bytes > 0".to_string());
    }
    if prompt_len == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(prompt_len.div_ceil(max_chunk));
    let mut pos = 0usize;
    while pos < prompt_len {
        let len = (prompt_len - pos).min(max_chunk);
        out.push(PrefillChunkPlan {
            token_start: pos,
            token_len: len,
            attn_sub_chunks: len.div_ceil(attn_sub_chunk),
            recon_scratch_bytes,
        });
        pos += len;
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq)]
pub struct BatchedExpertRouting {
    pub expert_id: usize,
    pub token_indices: Vec<usize>,
    pub weights: Vec<f32>,
}

pub fn group_routed_tokens_by_expert(
    per_token_topk: &[Vec<(usize, f32)>],
) -> Vec<BatchedExpertRouting> {
    let mut map: BTreeMap<usize, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
    for (tok_idx, topk) in per_token_topk.iter().enumerate() {
        for &(eid, w) in topk {
            let entry = map.entry(eid).or_insert_with(|| (Vec::new(), Vec::new()));
            entry.0.push(tok_idx);
            entry.1.push(w);
        }
    }
    map.into_iter()
        .map(|(expert_id, (token_indices, weights))| BatchedExpertRouting {
            expert_id,
            token_indices,
            weights,
        })
        .collect()
}

pub struct Glm53PrefillPipeline {
    max_chunk: usize,
    attn_sub_chunk: usize,
    trellis_stage_dev: CudaBuffer,
    x_rot_stage_dev: CudaBuffer,
    z_stage_dev: CudaBuffer,
}

impl Glm53PrefillPipeline {
    pub fn new(
        kernels: &Glm53CudaKernels,
        max_chunk: usize,
        attn_sub_chunk: usize,
        max_trellis_matrix_bytes: usize,
    ) -> Result<Self, String> {
        if max_chunk == 0 || attn_sub_chunk == 0 {
            return Err(
                "Glm53PrefillPipeline requires max_chunk > 0 and attn_sub_chunk > 0".to_string(),
            );
        }
        let stage_bytes = max_trellis_matrix_bytes.max(64 * 1024);
        let trellis_stage_dev = kernels.context().alloc_bytes(stage_bytes)?;
        let (_, x_cap) = kernels.scratch().device_range("prefill_x_f16")?;
        let (_, y_cap) = kernels.scratch().device_range("prefill_y_f32")?;
        let rot_cap = (x_cap.saturating_mul(2)).clamp(64 * 1024, 32 * 1024 * 1024);
        let z_cap = y_cap.clamp(64 * 1024, 32 * 1024 * 1024);
        let x_rot_stage_dev = kernels.context().alloc_bytes(rot_cap)?;
        let z_stage_dev = kernels.context().alloc_bytes(z_cap)?;
        Ok(Self {
            max_chunk,
            attn_sub_chunk,
            trellis_stage_dev,
            x_rot_stage_dev,
            z_stage_dev,
        })
    }

    #[inline]
    pub fn max_chunk(&self) -> usize {
        self.max_chunk
    }

    #[inline]
    pub fn attn_sub_chunk(&self) -> usize {
        self.attn_sub_chunk
    }

    #[inline]
    pub fn stage_bytes(&self) -> usize {
        self.trellis_stage_dev
            .bytes()
            .saturating_add(self.x_rot_stage_dev.bytes())
            .saturating_add(self.z_stage_dev.bytes())
    }

    pub fn plan(
        &self,
        prompt_len: usize,
        recon_scratch_bytes: usize,
    ) -> Result<Vec<PrefillChunkPlan>, String> {
        plan_prefill_chunks(
            prompt_len,
            self.max_chunk,
            self.attn_sub_chunk,
            recon_scratch_bytes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn weight_stationary_trellis_gemm(
        &self,
        kernels: &mut Glm53CudaKernels,
        trellis_host: &[u8],
        k: usize,
        n: usize,
        m_tokens: usize,
        bits: u8,
        codebook: TrellisCodebook,
    ) -> Result<bool, String> {
        if trellis_host.len() > self.trellis_stage_dev.bytes() {
            return Err(format!(
                "prefill trellis matrix {} B > stage capacity {} B",
                trellis_host.len(),
                self.trellis_stage_dev.bytes()
            ));
        }
        let (recon_ptr, recon_cap) = kernels.scratch().device_range("recon_w_f16")?;
        let need_recon = k
            .checked_mul(n)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| "prefill recon_w_f16 bytes overflow".to_string())?;
        if need_recon > recon_cap {
            return Err(format!(
                "prefill recon_w_f16 need {need_recon} B > scratch cap {recon_cap} B"
            ));
        }

        let _ = kernels.stage_h2d_async(trellis_host, &self.trellis_stage_dev, 0)?;
        kernels.launch_exl3_reconstruct_f16_nk(
            self.trellis_stage_dev.as_device_ptr(),
            recon_ptr,
            k,
            n,
            bits,
            codebook,
        )?;

        let (x_ptr, x_cap) = kernels.scratch().device_range("prefill_x_f16")?;
        let (y_ptr, y_cap) = kernels.scratch().device_range("prefill_y_f32")?;
        let need_x = m_tokens.saturating_mul(k).saturating_mul(2);
        let need_y = m_tokens.saturating_mul(n).saturating_mul(4);
        if need_x <= x_cap && need_y <= y_cap {
            if let Some(lt) = kernels.cublaslt() {
                lt.gemm_f16_tn_f32(
                    recon_ptr,
                    x_ptr,
                    y_ptr,
                    m_tokens,
                    n,
                    k,
                    kernels.compute_stream(),
                )?;
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub fn reconstruct_matrix_for_gemm(
        &self,
        kernels: &Glm53CudaKernels,
        mat: &GpuMatrix,
    ) -> Result<bool, String> {
        if kernels.cublaslt().is_none() {
            return Ok(false);
        }
        let k = mat.in_features();
        let n = mat.out_features();
        if k == 0 || n == 0 {
            return Ok(false);
        }
        let (recon_ptr, recon_cap) = kernels.scratch().device_range("recon_w_f16")?;
        let is_native_f16 = matches!(mat, GpuMatrix::DenseF16 { .. });
        if !is_native_f16 && k.saturating_mul(n).saturating_mul(2) > recon_cap {
            return Ok(false);
        }
        if !is_native_f16 {
            mat.reconstruct_f16_nk(kernels, recon_ptr)?;
        }
        Ok(true)
    }

    pub fn dense_matrix_gemm_f32_with_recon(
        &self,
        kernels: &Glm53CudaKernels,
        mat: &GpuMatrix,
        x_f32_dptr: CUdeviceptr,
        out_f32_dptr: CUdeviceptr,
        m_tokens: usize,
    ) -> Result<bool, String> {
        self.dense_matrix_gemm_f32_inner(kernels, mat, x_f32_dptr, out_f32_dptr, m_tokens, true)
    }

    pub fn dense_matrix_gemm_f32(
        &self,
        kernels: &Glm53CudaKernels,
        mat: &GpuMatrix,
        x_f32_dptr: CUdeviceptr,
        out_f32_dptr: CUdeviceptr,
        m_tokens: usize,
    ) -> Result<bool, String> {
        self.dense_matrix_gemm_f32_inner(kernels, mat, x_f32_dptr, out_f32_dptr, m_tokens, false)
    }

    fn dense_matrix_gemm_f32_inner(
        &self,
        kernels: &Glm53CudaKernels,
        mat: &GpuMatrix,
        x_f32_dptr: CUdeviceptr,
        out_f32_dptr: CUdeviceptr,
        m_tokens: usize,
        pre_reconstructed: bool,
    ) -> Result<bool, String> {
        if m_tokens == 0 {
            return Ok(true);
        }
        let Some(lt) = kernels.cublaslt() else {
            return Ok(false);
        };
        let k = mat.in_features();
        let n = mat.out_features();
        if k == 0 || n == 0 {
            return Ok(false);
        }
        let (recon_ptr, recon_cap) = kernels.scratch().device_range("recon_w_f16")?;
        let (x_f16_ptr, x_f16_cap) = kernels.scratch().device_range("prefill_x_f16")?;
        let is_native_f16 = matches!(mat, GpuMatrix::DenseF16 { .. });
        if !is_native_f16 && k.saturating_mul(n).saturating_mul(2) > recon_cap {
            return Ok(false);
        }
        let m_by_xf16 = x_f16_cap / (k.saturating_mul(2).max(1));
        let m_by_xrot = self.x_rot_stage_dev.bytes() / (k.saturating_mul(4).max(1));
        let m_by_z = self.z_stage_dev.bytes() / (n.saturating_mul(4).max(1));
        let m_tile = match mat {
            GpuMatrix::Trellis16x16 { .. } | GpuMatrix::Unit128MixedOut { .. } => {
                m_tokens.min(m_by_xf16).min(m_by_xrot).min(m_by_z)
            }
            _ => m_tokens.min(m_by_xf16),
        };
        if m_tile == 0 {
            return Ok(false);
        }
        if !is_native_f16 && !pre_reconstructed {
            mat.reconstruct_f16_nk(kernels, recon_ptr)?;
        }
        let mut m0 = 0usize;
        while m0 < m_tokens {
            let cur = (m_tokens - m0).min(m_tile);
            let x_cur = x_f32_dptr + (m0 * k * 4) as u64;
            let o_cur = out_f32_dptr + (m0 * n * 4) as u64;
            match mat {
                GpuMatrix::Trellis16x16 { suh, svh, .. } => {
                    let x_tot = cur.saturating_mul(k);
                    let y_tot = cur.saturating_mul(n);
                    kernels.launch_fwht128_f32(
                        x_cur,
                        suh.as_device_ptr(),
                        0,
                        self.x_rot_stage_dev.as_device_ptr(),
                        x_tot,
                        k,
                    )?;
                    kernels.launch_f32_to_f16_convert(
                        self.x_rot_stage_dev.as_device_ptr(),
                        x_f16_ptr,
                        x_tot,
                    )?;
                    lt.gemm_f16_tn_f32(
                        recon_ptr,
                        x_f16_ptr,
                        self.z_stage_dev.as_device_ptr(),
                        cur,
                        n,
                        k,
                        kernels.compute_stream(),
                    )?;
                    kernels.launch_fwht128_f32(
                        self.z_stage_dev.as_device_ptr(),
                        0,
                        svh.as_device_ptr(),
                        o_cur,
                        y_tot,
                        n,
                    )?;
                }
                GpuMatrix::Unit128MixedOut {
                    suh_table,
                    svh,
                    unit_order,
                    suh_groups,
                    ..
                } => {
                    let x_tot = cur.saturating_mul(k);
                    for &(suh_idx, grp_unit_start, grp_unit_count) in suh_groups {
                        let n_grp = grp_unit_count.saturating_mul(EXL3_HADAMARD_DIM);
                        let suh_ptr = suh_table.as_device_ptr() + (suh_idx * k * 4) as u64;
                        let w_grp_ptr = recon_ptr
                            + (grp_unit_start * EXL3_HADAMARD_DIM * k * 2) as u64;
                        kernels.launch_fwht128_f32(
                            x_cur,
                            suh_ptr,
                            0,
                            self.x_rot_stage_dev.as_device_ptr(),
                            x_tot,
                            k,
                        )?;
                        kernels.launch_f32_to_f16_convert(
                            self.x_rot_stage_dev.as_device_ptr(),
                            x_f16_ptr,
                            x_tot,
                        )?;
                        lt.gemm_f16_tn_f32(
                            w_grp_ptr,
                            x_f16_ptr,
                            self.z_stage_dev.as_device_ptr(),
                            cur,
                            n_grp,
                            k,
                            kernels.compute_stream(),
                        )?;
                        kernels.launch_fwht128_scatter_units_f32(
                            self.z_stage_dev.as_device_ptr(),
                            svh.as_device_ptr(),
                            unit_order.as_device_ptr(),
                            o_cur,
                            cur,
                            grp_unit_start,
                            grp_unit_count,
                            n,
                        )?;
                    }
                }
                GpuMatrix::DenseF16 { data, .. } => {
                    let x_tot = cur.saturating_mul(k);
                    kernels.launch_f32_to_f16_convert(x_cur, x_f16_ptr, x_tot)?;
                    lt.gemm_f16_tn_f32(
                        data.as_device_ptr(),
                        x_f16_ptr,
                        o_cur,
                        cur,
                        n,
                        k,
                        kernels.compute_stream(),
                    )?;
                }
                _ => {
                    let x_tot = cur.saturating_mul(k);
                    kernels.launch_f32_to_f16_convert(x_cur, x_f16_ptr, x_tot)?;
                    lt.gemm_f16_tn_f32(
                        recon_ptr,
                        x_f16_ptr,
                        o_cur,
                        cur,
                        n,
                        k,
                        kernels.compute_stream(),
                    )?;
                }
            }
            m0 += cur;
        }
        Ok(true)
    }

    pub fn dense_matrix_batched_f32(
        &self,
        kernels: &Glm53CudaKernels,
        mat: &GpuMatrix,
        x_f32_dptr: CUdeviceptr,
        out_f32_dptr: CUdeviceptr,
        m_tokens: usize,
    ) -> Result<bool, String> {
        self.dense_matrix_batched_f32_mode(
            kernels,
            mat,
            x_f32_dptr,
            out_f32_dptr,
            m_tokens,
            m_tokens > 8,
        )
    }

    pub fn dense_matrix_batched_f32_mode(
        &self,
        kernels: &Glm53CudaKernels,
        mat: &GpuMatrix,
        x_f32_dptr: CUdeviceptr,
        out_f32_dptr: CUdeviceptr,
        m_tokens: usize,
        allow_tensor_core: bool,
    ) -> Result<bool, String> {
        if m_tokens == 0 {
            return Ok(true);
        }
        if allow_tensor_core
            && self.dense_matrix_gemm_f32(kernels, mat, x_f32_dptr, out_f32_dptr, m_tokens)?
        {
            return Ok(true);
        }
        let k = mat.in_features();
        let n = mat.out_features();
        if k == 0 || n == 0 {
            return Ok(false);
        }
        let m_tile = match mat {
            GpuMatrix::Trellis16x16 { .. } => {
                let m_rot = self.x_rot_stage_dev.bytes() / k.saturating_mul(4).max(1);
                let m_z = self.z_stage_dev.bytes() / n.saturating_mul(4).max(1);
                m_tokens.min(8).min(m_rot).min(m_z)
            }
            GpuMatrix::Unit128MixedOut { n_suh, .. } => {
                let m_rot = self.x_rot_stage_dev.bytes()
                    / k.saturating_mul(*n_suh).saturating_mul(4).max(1);
                let m_z = self.z_stage_dev.bytes() / n.saturating_mul(4).max(1);
                m_tokens.min(8).min(m_rot).min(m_z)
            }
            GpuMatrix::DenseBf16 { .. }
            | GpuMatrix::Fp8E4m3Block128 { .. }
            | GpuMatrix::Int8G64 { .. }
            | GpuMatrix::MxFp8 { .. }
            | GpuMatrix::DenseF16 { .. } => m_tokens.min(8),
            GpuMatrix::DenseF32 { .. } => 0,
        };
        if m_tile == 0 {
            return Ok(false);
        }
        let x_rot_ptr = self.x_rot_stage_dev.as_device_ptr();
        let z_ptr = self.z_stage_dev.as_device_ptr();
        let mut m0 = 0usize;
        while m0 < m_tokens {
            let cur = (m_tokens - m0).min(m_tile);
            let x_cur = x_f32_dptr + (m0 * k * 4) as u64;
            let o_cur = out_f32_dptr + (m0 * n * 4) as u64;
            if !mat.matvec_batch_f32(kernels, x_cur, o_cur, cur, x_rot_ptr, z_ptr)? {
                return Ok(false);
            }
            m0 += cur;
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dense_matrix_batched_add_f32_mode(
        &self,
        kernels: &Glm53CudaKernels,
        mat: &GpuMatrix,
        x_f32_dptr: CUdeviceptr,
        out_accum_f32_dptr: CUdeviceptr,
        tmp_out_f32_dptr: CUdeviceptr,
        m_tokens: usize,
        allow_tensor_core: bool,
    ) -> Result<bool, String> {
        if m_tokens == 0 {
            return Ok(true);
        }
        if allow_tensor_core
            && self.dense_matrix_gemm_f32(kernels, mat, x_f32_dptr, tmp_out_f32_dptr, m_tokens)?
        {
            kernels.launch_vec_add_f32(
                out_accum_f32_dptr,
                tmp_out_f32_dptr,
                m_tokens.saturating_mul(mat.out_features()),
            )?;
            return Ok(true);
        }
        let k = mat.in_features();
        let n = mat.out_features();
        if k == 0 || n == 0 {
            return Ok(false);
        }
        let m_tile = match mat {
            GpuMatrix::Trellis16x16 { .. } => {
                let m_rot = self.x_rot_stage_dev.bytes() / k.saturating_mul(4).max(1);
                let m_z = self.z_stage_dev.bytes() / n.saturating_mul(4).max(1);
                m_tokens.min(8).min(m_rot).min(m_z)
            }
            GpuMatrix::Unit128MixedOut { n_suh, .. } => {
                let m_rot = self.x_rot_stage_dev.bytes()
                    / k.saturating_mul(*n_suh).saturating_mul(4).max(1);
                let m_z = self.z_stage_dev.bytes() / n.saturating_mul(4).max(1);
                m_tokens.min(8).min(m_rot).min(m_z)
            }
            GpuMatrix::DenseBf16 { .. }
            | GpuMatrix::Fp8E4m3Block128 { .. }
            | GpuMatrix::Int8G64 { .. }
            | GpuMatrix::MxFp8 { .. }
            | GpuMatrix::DenseF16 { .. } => m_tokens.min(8),
            GpuMatrix::DenseF32 { .. } => 0,
        };
        if m_tile == 0 {
            return Ok(false);
        }
        let x_rot_ptr = self.x_rot_stage_dev.as_device_ptr();
        let z_ptr = self.z_stage_dev.as_device_ptr();
        let mut m0 = 0usize;
        while m0 < m_tokens {
            let cur = (m_tokens - m0).min(m_tile);
            let x_cur = x_f32_dptr + (m0 * k * 4) as u64;
            let o_cur = out_accum_f32_dptr + (m0 * n * 4) as u64;
            let tmp_cur = tmp_out_f32_dptr + (m0 * n * 4) as u64;
            if !mat.matvec_batch_add_f32(kernels, x_cur, o_cur, cur, x_rot_ptr, z_ptr, tmp_cur)? {
                return Ok(false);
            }
            m0 += cur;
        }
        Ok(true)
    }
}
