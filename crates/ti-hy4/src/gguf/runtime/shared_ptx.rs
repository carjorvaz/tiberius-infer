use ti_cuda::{CudaContext, CudaFunction, CudaModule, OrthoProjPtx};

use crate::gguf::ptx::{load_or_compile_hy4_gguf_ptx, Hy4GgufPtx};
use crate::gpu_runtime::load_or_compile_ptx;

pub(super) struct SharedHy4Kernels {
    _mod_mhc: CudaModule,
    _mod_ops: CudaModule,
    pub(super) gguf: Hy4GgufPtx,
    pub(super) ortho: OrthoProjPtx,
    pub(super) k_hc_pre: CudaFunction,
    pub(super) k_hc_post: CudaFunction,
    pub(super) k_rmsnorm: CudaFunction,
    pub(super) k_kv_write_f16: CudaFunction,
    pub(super) k_kv_write_q8: CudaFunction,
    pub(super) k_f32_to_f16: CudaFunction,
    pub(super) k_f32_to_f16_v4: CudaFunction,
    pub(super) k_zero_f32: CudaFunction,
    pub(super) k_add_vec: CudaFunction,
    pub(super) k_gather_rows_f16: CudaFunction,
    pub(super) k_expert_scatter_add: CudaFunction,
    pub(super) k_dfly_rms_resid: CudaFunction,
    pub(super) k_mla_paged_attn_tc_split: CudaFunction,
    pub(super) k_mla_paged_attn_tc_reduce: CudaFunction,
    pub(super) k_mla_paged_attn_sparse_tc_split: CudaFunction,
    pub(super) k_swa_snapshot: CudaFunction,
    pub(super) k_swa_restore: CudaFunction,
    pub(super) k_idx_pool_from_tail: CudaFunction,
    pub(super) k_idx_pool_from_tail_q8: CudaFunction,
    pub(super) k_idx_q_rope_f16: CudaFunction,
    pub(super) k_idx_score_tc: CudaFunction,
    pub(super) k_idx_score_tc_q8: CudaFunction,
    pub(super) k_idx_topk511: CudaFunction,
    pub(super) k_dfly_paged_attn_tc_split: CudaFunction,
    pub(super) k_dfly_paged_attn_sparse_tc_split: CudaFunction,
}

impl SharedHy4Kernels {
    pub(super) fn load(ctx: &CudaContext) -> Result<Self, String> {
        let (ptx_mhc, ptx_ops, ptx_gguf) = std::thread::scope(|s| -> Result<_, String> {
            let h_mhc = s.spawn(|| load_or_compile_ptx("sm75_mhc_attn"));
            let h_ops = s.spawn(|| load_or_compile_ptx("sm75_hy4_ops"));
            let ptx_gguf = load_or_compile_hy4_gguf_ptx()?;
            let ptx_mhc = h_mhc
                .join()
                .map_err(|_| "sm75_mhc_attn PTX load thread panicked".to_string())??;
            let ptx_ops = h_ops
                .join()
                .map_err(|_| "sm75_hy4_ops PTX load thread panicked".to_string())??;
            Ok((ptx_mhc, ptx_ops, ptx_gguf))
        })?;

        let mod_mhc = ctx.load_ptx(&ptx_mhc)?;
        let mod_ops = ctx.load_ptx(&ptx_ops)?;
        let gguf = Hy4GgufPtx::from_ptx_bytes(ctx, &ptx_gguf)?;
        let ortho = OrthoProjPtx::load(ctx)?;

        Ok(Self {
            k_hc_pre: mod_mhc.function("k_hc_pre_mix_norm_f32")?,
            k_hc_post: mod_mhc.function("k_add_rms_post_f32")?,
            k_rmsnorm: mod_ops.function("k_rmsnorm_f32")?,
            k_kv_write_f16: mod_ops.function("k_kv_write_paged_f16")?,
            k_kv_write_q8: mod_ops.function("k_kv_write_paged_q8")?,
            k_f32_to_f16: mod_ops.function("k_f32_to_f16")?,
            k_f32_to_f16_v4: mod_ops.function("k_f32_to_f16_v4")?,
            k_zero_f32: mod_ops.function("k_zero_f32")?,
            k_add_vec: mod_ops.function("k_add_vec_f32")?,
            k_gather_rows_f16: mod_ops.function("k_gather_rows_f16")?,
            k_expert_scatter_add: mod_ops.function("k_expert_scatter_add_f32")?,
            k_dfly_rms_resid: mod_ops.function("k_dfly_rms_resid_f32")?,
            k_mla_paged_attn_tc_split: mod_ops.function("k_mla_paged_attn_tc_split")?,
            k_mla_paged_attn_tc_reduce: mod_ops.function("k_mla_paged_attn_tc_reduce")?,
            k_mla_paged_attn_sparse_tc_split: mod_ops
                .function("k_mla_paged_attn_sparse_tc_split")?,
            k_swa_snapshot: mod_ops.function("k_swa_snapshot_slots")?,
            k_swa_restore: mod_ops.function("k_swa_restore_slots")?,
            k_idx_pool_from_tail: mod_ops.function("k_idx_pool_from_tail")?,
            k_idx_pool_from_tail_q8: mod_ops.function("k_idx_pool_from_tail_q8")?,
            k_idx_q_rope_f16: mod_ops.function("k_idx_q_rope_f16")?,
            k_idx_score_tc: mod_ops.function("k_idx_score_tc")?,
            k_idx_score_tc_q8: mod_ops.function("k_idx_score_tc_q8")?,
            k_idx_topk511: mod_ops.function("k_idx_topk511")?,
            k_dfly_paged_attn_tc_split: mod_ops.function("k_dfly_paged_attn_tc_split")?,
            k_dfly_paged_attn_sparse_tc_split: mod_ops
                .function("k_dfly_paged_attn_sparse_tc_split")?,
            gguf,
            ortho,
            _mod_mhc: mod_mhc,
            _mod_ops: mod_ops,
        })
    }
}
