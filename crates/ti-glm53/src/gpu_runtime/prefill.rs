use ti_cuda::CudaBuffer;

use crate::exl3_loader::TrellisCodebook;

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

pub struct Glm53PrefillPipeline {
    max_chunk: usize,
    attn_sub_chunk: usize,
    trellis_stage_dev: CudaBuffer,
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
        Ok(Self {
            max_chunk,
            attn_sub_chunk,
            trellis_stage_dev,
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
        self.trellis_stage_dev.bytes()
    }

    pub fn plan(&self, prompt_len: usize, recon_scratch_bytes: usize) -> Result<Vec<PrefillChunkPlan>, String> {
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
        kernels.launch_exl3_reconstruct_f16(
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
                lt.gemm_f16_tn_f32(recon_ptr, x_ptr, y_ptr, m_tokens, n, k, kernels.compute_stream())?;
                return Ok(true);
            }
        }
        Ok(false)
    }
}
