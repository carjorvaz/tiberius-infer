use std::ffi::c_void;

use ti_cuda::ffi::CUdeviceptr;
use ti_cuda::{
    validate_launch_config, CopyEventSlot, CublasLtHandle, CudaBuffer, CudaContext, CudaFunction,
    CudaModule, CudaPinnedBuffer, CudaScratchArena, CudaStream, LruGraphCache,
};
use ti_kv::{KvDtype, KvPageBudget, PagedKvPool, SeqKvState, KV_BLOCK_SIZE};

use crate::config::{Glm53Config, Glm53KvQuant};
use crate::exl3_loader::TrellisCodebook;
use crate::exl3_math::{codebook_kernel_id, is_valid_trellis_bits};
use crate::ptx::{
    load_or_compile_glm53_exl3_ptx, load_or_compile_glm53_ptx, GLM53_EXL3_K_FP8_E4M3_B128_GEMV,
    GLM53_EXL3_K_FWHT128_F32, GLM53_EXL3_K_INT8_G64_GEMV, GLM53_EXL3_K_MUL1_GEMV_BATCH,
    GLM53_EXL3_K_MUL1_GEMV_M1, GLM53_EXL3_K_MXFP8_G32_GEMV, GLM53_EXL3_K_RECONSTRUCT_F16,
};

use super::arena::build_glm53_gpu_scratch_layout;

const CUBLASLT_WORKSPACE_BYTES: usize = 4 * 1024 * 1024;
const DEFAULT_H2D_STAGE_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Glm53GraphKey {
    pub m_batch: u16,
    pub layer_group: u8,
    pub kv_bucket: u16,
}

pub struct Glm53CudaKernels {
    ctx: CudaContext,
    compute_stream: CudaStream,
    h2d_stream: CudaStream,
    _base_mod: CudaModule,
    _exl3_mod: CudaModule,
    fn_exl3_gemv_m1: CudaFunction,
    fn_exl3_gemv_batch: CudaFunction,
    fn_exl3_reconstruct_f16: CudaFunction,
    fn_fwht128_f32: CudaFunction,
    fn_fp8_b128_gemv: CudaFunction,
    fn_int8_g64_gemv: CudaFunction,
    fn_mxfp8_g32_gemv: CudaFunction,
    scratch: CudaScratchArena,
    cublaslt: Option<CublasLtHandle>,
    graph_cache: LruGraphCache<Glm53GraphKey>,
    h2d_slots: [CopyEventSlot<CudaPinnedBuffer>; 2],
    h2d_cursor: usize,
    device_name: String,
    cc_major: i32,
    cc_minor: i32,
    vram_allocated_bytes: usize,
}

impl Glm53CudaKernels {
    pub fn new(
        device_id: i32,
        cfg: &Glm53Config,
        max_batch: usize,
        prefill_chunk: usize,
        graph_cache_capacity: usize,
        h2d_stage_bytes: usize,
    ) -> Result<Self, String> {
        let ctx = CudaContext::new(device_id)?;
        let info = ctx.device_info(device_id)?;
        let compute_stream = ctx.new_stream()?;
        let h2d_stream = ctx.new_stream_low_priority()?;

        let base_ptx = load_or_compile_glm53_ptx()?;
        let exl3_ptx = load_or_compile_glm53_exl3_ptx()?;
        let base_mod = ctx.load_ptx(&base_ptx)?;
        let exl3_mod = ctx.load_ptx(&exl3_ptx)?;

        let fn_exl3_gemv_m1 = exl3_mod.function(GLM53_EXL3_K_MUL1_GEMV_M1)?;
        let fn_exl3_gemv_batch = exl3_mod.function(GLM53_EXL3_K_MUL1_GEMV_BATCH)?;
        let fn_exl3_reconstruct_f16 = exl3_mod.function(GLM53_EXL3_K_RECONSTRUCT_F16)?;
        let fn_fwht128_f32 = exl3_mod.function(GLM53_EXL3_K_FWHT128_F32)?;
        let fn_fp8_b128_gemv = exl3_mod.function(GLM53_EXL3_K_FP8_E4M3_B128_GEMV)?;
        let fn_int8_g64_gemv = exl3_mod.function(GLM53_EXL3_K_INT8_G64_GEMV)?;
        let fn_mxfp8_g32_gemv = exl3_mod.function(GLM53_EXL3_K_MXFP8_G32_GEMV)?;

        let layout = build_glm53_gpu_scratch_layout(cfg, max_batch, prefill_chunk)?;
        let scratch = CudaScratchArena::new(&ctx, layout)?;
        let mut vram_allocated_bytes = scratch.total_bytes();

        let cublaslt = match ctx.alloc_bytes(CUBLASLT_WORKSPACE_BYTES) {
            Ok(ws) => {
                vram_allocated_bytes = vram_allocated_bytes.saturating_add(ws.bytes());
                CublasLtHandle::with_workspace(ws).ok()
            }
            Err(_) => None,
        };

        let stage_cap = h2d_stage_bytes.max(DEFAULT_H2D_STAGE_BYTES.min(64 * 1024));
        let slot0 = CopyEventSlot::new_pinned(&ctx, stage_cap)?;
        let slot1 = CopyEventSlot::new_pinned(&ctx, stage_cap)?;

        Ok(Self {
            ctx,
            compute_stream,
            h2d_stream,
            _base_mod: base_mod,
            _exl3_mod: exl3_mod,
            fn_exl3_gemv_m1,
            fn_exl3_gemv_batch,
            fn_exl3_reconstruct_f16,
            fn_fwht128_f32,
            fn_fp8_b128_gemv,
            fn_int8_g64_gemv,
            fn_mxfp8_g32_gemv,
            scratch,
            cublaslt,
            graph_cache: LruGraphCache::new(graph_cache_capacity),
            h2d_slots: [slot0, slot1],
            h2d_cursor: 0,
            device_name: info.name,
            cc_major: info.cc_major,
            cc_minor: info.cc_minor,
            vram_allocated_bytes,
        })
    }

    #[inline]
    pub fn context(&self) -> &CudaContext {
        &self.ctx
    }

    #[inline]
    pub fn compute_stream(&self) -> &CudaStream {
        &self.compute_stream
    }

    #[inline]
    pub fn h2d_stream(&self) -> &CudaStream {
        &self.h2d_stream
    }

    #[inline]
    pub fn scratch(&self) -> &CudaScratchArena {
        &self.scratch
    }

    #[inline]
    pub fn cublaslt(&self) -> Option<&CublasLtHandle> {
        self.cublaslt.as_ref()
    }

    #[inline]
    pub fn graph_cache(&self) -> &LruGraphCache<Glm53GraphKey> {
        &self.graph_cache
    }

    #[inline]
    pub fn graph_cache_mut(&mut self) -> &mut LruGraphCache<Glm53GraphKey> {
        &mut self.graph_cache
    }

    #[inline]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    #[inline]
    pub fn compute_cap(&self) -> (i32, i32) {
        (self.cc_major, self.cc_minor)
    }

    #[inline]
    pub fn vram_allocated_bytes(&self) -> usize {
        self.vram_allocated_bytes
    }

    pub fn stage_h2d_async(
        &mut self,
        src: &[u8],
        dst: &CudaBuffer,
        dst_byte_offset: usize,
    ) -> Result<usize, String> {
        let slot_idx = self.h2d_cursor & 1;
        self.h2d_cursor = self.h2d_cursor.wrapping_add(1);
        self.h2d_slots[slot_idx].stage_and_upload_async(
            src,
            dst,
            dst_byte_offset,
            &self.h2d_stream,
        )?;
        self.compute_stream
            .wait_event(self.h2d_slots[slot_idx].event())?;
        Ok(slot_idx)
    }

    pub fn sync_all(&mut self) -> Result<(), String> {
        self.h2d_slots[0].wait_copy_done()?;
        self.h2d_slots[1].wait_copy_done()?;
        self.h2d_stream.synchronize()?;
        self.compute_stream.synchronize()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_exl3_mul1_gemv_m1(
        &self,
        trellis_dptr: CUdeviceptr,
        x_rot_dptr: CUdeviceptr,
        out_z_dptr: CUdeviceptr,
        k: usize,
        n: usize,
        bits: u8,
        codebook: TrellisCodebook,
    ) -> Result<(), String> {
        if !is_valid_trellis_bits(bits) || k == 0 || n == 0 || k % 16 != 0 || n % 16 != 0 {
            return Err(format!(
                "launch_exl3_mul1_gemv_m1 invalid shape k={k} n={n} bits={bits}"
            ));
        }
        let grid = ((n / 16) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_t = trellis_dptr;
        let mut p_x = x_rot_dptr;
        let mut p_y = out_z_dptr;
        let mut k_i = k as i32;
        let mut n_i = n as i32;
        let mut b_i = bits as i32;
        let mut cb_i = codebook_kernel_id(codebook);
        let mut params: [*mut c_void; 7] = [
            &mut p_t as *mut CUdeviceptr as *mut c_void,
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_y as *mut CUdeviceptr as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut b_i as *mut i32 as *mut c_void,
            &mut cb_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_exl3_mul1_gemv_m1 and grid/block/shape are validated above.
        unsafe {
            self.fn_exl3_gemv_m1
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_exl3_mul1_gemv_batch(
        &self,
        trellis_dptr: CUdeviceptr,
        x_rot_batch_dptr: CUdeviceptr,
        out_z_batch_dptr: CUdeviceptr,
        m_batch: usize,
        k: usize,
        n: usize,
        bits: u8,
        codebook: TrellisCodebook,
    ) -> Result<(), String> {
        if !is_valid_trellis_bits(bits)
            || m_batch == 0
            || m_batch > 8
            || k == 0
            || n == 0
            || k % 16 != 0
            || n % 16 != 0
        {
            return Err(format!(
                "launch_exl3_mul1_gemv_batch invalid args m={m_batch} k={k} n={n} bits={bits}"
            ));
        }
        let grid = ((n / 16) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_t = trellis_dptr;
        let mut p_x = x_rot_batch_dptr;
        let mut p_y = out_z_batch_dptr;
        let mut m_i = m_batch as i32;
        let mut k_i = k as i32;
        let mut n_i = n as i32;
        let mut b_i = bits as i32;
        let mut cb_i = codebook_kernel_id(codebook);
        let mut params: [*mut c_void; 8] = [
            &mut p_t as *mut CUdeviceptr as *mut c_void,
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_y as *mut CUdeviceptr as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut b_i as *mut i32 as *mut c_void,
            &mut cb_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_exl3_mul1_gemv_batch and grid/block/shape are validated above.
        unsafe {
            self.fn_exl3_gemv_batch
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_exl3_reconstruct_f16(
        &self,
        trellis_dptr: CUdeviceptr,
        out_f16_dptr: CUdeviceptr,
        k: usize,
        n: usize,
        bits: u8,
        codebook: TrellisCodebook,
    ) -> Result<(), String> {
        if !is_valid_trellis_bits(bits) || k == 0 || n == 0 || k % 16 != 0 || n % 16 != 0 {
            return Err(format!(
                "launch_exl3_reconstruct_f16 invalid shape k={k} n={n} bits={bits}"
            ));
        }
        let total_tiles = (k / 16).saturating_mul(n / 16);
        let grid = (total_tiles.div_ceil(8) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_t = trellis_dptr;
        let mut p_o = out_f16_dptr;
        let mut k_i = k as i32;
        let mut n_i = n as i32;
        let mut b_i = bits as i32;
        let mut cb_i = codebook_kernel_id(codebook);
        let mut params: [*mut c_void; 6] = [
            &mut p_t as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut b_i as *mut i32 as *mut c_void,
            &mut cb_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_exl3_reconstruct_f16 and grid/block/shape are validated above.
        unsafe {
            self.fn_exl3_reconstruct_f16
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_fwht128_f32(
        &self,
        x_dptr: CUdeviceptr,
        scale_pre_dptr: CUdeviceptr,
        scale_post_dptr: CUdeviceptr,
        out_dptr: CUdeviceptr,
        total_elems: usize,
        vec_dim: usize,
    ) -> Result<(), String> {
        if total_elems == 0 || total_elems % 128 != 0 {
            return Err(format!(
                "launch_fwht128_f32 total_elems {total_elems} must be positive multiple of 128"
            ));
        }
        let n_blocks = total_elems / 128;
        let grid = (n_blocks.div_ceil(8) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_x = x_dptr;
        let mut p_pre = scale_pre_dptr;
        let mut p_post = scale_post_dptr;
        let mut p_out = out_dptr;
        let mut tot_i = total_elems as i32;
        let mut vd_i = vec_dim as i32;
        let mut params: [*mut c_void; 6] = [
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_pre as *mut CUdeviceptr as *mut c_void,
            &mut p_post as *mut CUdeviceptr as *mut c_void,
            &mut p_out as *mut CUdeviceptr as *mut c_void,
            &mut tot_i as *mut i32 as *mut c_void,
            &mut vd_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_fwht128_f32 and grid/block/dims are validated above.
        unsafe {
            self.fn_fwht128_f32
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_fp8_e4m3_b128_gemv(
        &self,
        qweight_dptr: CUdeviceptr,
        scale_inv_dptr: CUdeviceptr,
        x_dptr: CUdeviceptr,
        out_dptr: CUdeviceptr,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        if rows == 0 || cols == 0 {
            return Err(format!(
                "launch_fp8_e4m3_b128_gemv invalid dims rows={rows} cols={cols}"
            ));
        }
        let grid = (rows.div_ceil(8) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_w = qweight_dptr;
        let mut p_s = scale_inv_dptr;
        let mut p_x = x_dptr;
        let mut p_o = out_dptr;
        let mut r_i = rows as i32;
        let mut c_i = cols as i32;
        let mut params: [*mut c_void; 6] = [
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut c_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_fp8_e4m3_b128_gemv and grid/block/dims are validated above.
        unsafe {
            self.fn_fp8_b128_gemv
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_int8_g64_gemv(
        &self,
        qweight_dptr: CUdeviceptr,
        scales_f16_dptr: CUdeviceptr,
        x_dptr: CUdeviceptr,
        out_dptr: CUdeviceptr,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        if rows == 0 || cols == 0 || cols % 64 != 0 {
            return Err(format!(
                "launch_int8_g64_gemv invalid dims rows={rows} cols={cols}"
            ));
        }
        let grid = (rows.div_ceil(8) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_w = qweight_dptr;
        let mut p_s = scales_f16_dptr;
        let mut p_x = x_dptr;
        let mut p_o = out_dptr;
        let mut r_i = rows as i32;
        let mut c_i = cols as i32;
        let mut params: [*mut c_void; 6] = [
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut c_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_int8_g64_gemv and grid/block/dims are validated above.
        unsafe {
            self.fn_int8_g64_gemv
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_mxfp8_g32_gemv(
        &self,
        qweight_dptr: CUdeviceptr,
        e8m0_dptr: CUdeviceptr,
        x_dptr: CUdeviceptr,
        out_dptr: CUdeviceptr,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        if rows == 0 || cols == 0 || cols % 32 != 0 {
            return Err(format!(
                "launch_mxfp8_g32_gemv invalid dims rows={rows} cols={cols}"
            ));
        }
        let grid = (rows.div_ceil(8) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_w = qweight_dptr;
        let mut p_s = e8m0_dptr;
        let mut p_x = x_dptr;
        let mut p_o = out_dptr;
        let mut r_i = rows as i32;
        let mut c_i = cols as i32;
        let mut params: [*mut c_void; 6] = [
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut c_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_mxfp8_g32_gemv and grid/block/dims are validated above.
        unsafe {
            self.fn_mxfp8_g32_gemv
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }
}

pub struct Glm53KvPool {
    paged: PagedKvPool,
    budget: KvPageBudget,
    max_context: usize,
    n_full_indexer_layers: usize,
}

impl Glm53KvPool {
    pub fn new(
        cfg: &Glm53Config,
        kv_quant: Glm53KvQuant,
        max_context: usize,
        max_slots: usize,
    ) -> Result<Self, String> {
        if max_context == 0 || max_slots == 0 {
            return Err("Glm53KvPool requires max_context > 0 and max_slots > 0".to_string());
        }
        let total_tokens = max_context
            .checked_mul(max_slots)
            .ok_or_else(|| "Glm53KvPool total_tokens overflow".to_string())?;
        let total_blocks = total_tokens.div_ceil(KV_BLOCK_SIZE).max(4);
        let n_kv_layers = cfg.n_layer.saturating_add(cfg.n_layer_nextn).max(1);
        let is_swa = vec![false; n_kv_layers];
        let dtype = match kv_quant {
            Glm53KvQuant::Q8_0 => KvDtype::Q8,
            Glm53KvQuant::F16 => KvDtype::Fp16,
        };
        let n_full_indexer_layers = cfg.indexer_is_full.iter().filter(|&&f| f).count();
        let paged = PagedKvPool::new(
            is_swa,
            max_context.max(KV_BLOCK_SIZE),
            dtype,
            total_blocks,
            max_slots,
        );
        let headroom = if total_blocks > 32 { 16 } else { 0 };
        let budget = KvPageBudget::new(total_blocks, headroom);
        Ok(Self {
            paged,
            budget,
            max_context,
            n_full_indexer_layers,
        })
    }

    #[inline]
    pub fn paged(&self) -> &PagedKvPool {
        &self.paged
    }

    #[inline]
    pub fn paged_mut(&mut self) -> &mut PagedKvPool {
        &mut self.paged
    }

    #[inline]
    pub fn budget(&self) -> &KvPageBudget {
        &self.budget
    }

    #[inline]
    pub fn max_context(&self) -> usize {
        self.max_context
    }

    #[inline]
    pub fn n_full_indexer_layers(&self) -> usize {
        self.n_full_indexer_layers
    }

    pub fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        let (seq, _swa) = self.paged.allocate_seq(prompt_tokens)?;
        Ok(seq)
    }

    pub fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        self.paged.reserve_positions(seq, add_tokens)
    }

    pub fn rollback_reserved_positions(&mut self, seq: &mut SeqKvState, orig_len: usize) {
        self.paged.rollback_seq(seq, orig_len);
    }

    pub fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.paged.commit_prefix(seq, full_tokens, &[]);
    }

    pub fn free_seq(&mut self, seq: SeqKvState) {
        self.paged.free_seq(seq);
    }
}
