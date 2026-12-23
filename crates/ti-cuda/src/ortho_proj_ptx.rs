use std::ffi::c_void;

use crate::ptx::{load_or_compile_embedded_ptx, EmbeddedPtxSpec};
use crate::{CudaBuffer, CudaContext, CudaFunction, CudaModule, CudaStream};

pub const ORTHO_PROJ_MAX_RANK: usize = 8;
pub const ORTHO_PROJ_STATIC_SMEM_BYTES: u32 = 288;

const ORTHO_PROJ_CU_SRC: &str = include_str!("../kernels/sm75_ortho_proj.cu");

pub struct DeviceOrthoProjLayer {
    pub basis: CudaBuffer,
    pub thresh: Option<CudaBuffer>,
    pub rank: usize,
    pub d: usize,
}

impl DeviceOrthoProjLayer {
    pub fn upload(
        ctx: &CudaContext,
        stream: &CudaStream,
        basis_f32: &[f32],
        thresh_f32: Option<&[f32]>,
        d: usize,
        rank: usize,
    ) -> Result<Self, String> {
        if rank == 0 || rank > ORTHO_PROJ_MAX_RANK {
            return Err(format!(
                "ortho_proj rank {rank} out of bounds 1..={ORTHO_PROJ_MAX_RANK}"
            ));
        }
        if d == 0 {
            return Err("ortho_proj hidden_dim must be > 0".to_string());
        }
        let expected = rank
            .checked_mul(d)
            .ok_or_else(|| "ortho_proj basis length overflow".to_string())?;
        if basis_f32.len() != expected {
            return Err(format!(
                "ortho_proj basis length {} != rank ({rank}) * d ({d})",
                basis_f32.len()
            ));
        }
        let basis_bytes = expected
            .checked_mul(4)
            .ok_or_else(|| "ortho_proj basis bytes overflow".to_string())?;
        let basis = ctx.alloc_bytes(basis_bytes)?;
        basis.upload_at_async(0, basis_f32, stream)?;
        let thresh = if let Some(th) = thresh_f32 {
            if th.len() != rank {
                return Err(format!(
                    "ortho_proj thresh length {} != rank ({rank})",
                    th.len()
                ));
            }
            let tb = ctx.alloc_bytes(rank * 4)?;
            tb.upload_at_async(0, th, stream)?;
            Some(tb)
        } else {
            None
        };
        stream.synchronize()?;
        Ok(Self {
            basis,
            thresh,
            rank,
            d,
        })
    }

    pub fn vram_bytes(&self) -> usize {
        self.basis.bytes() + self.thresh.as_ref().map_or(0, CudaBuffer::bytes)
    }

    pub fn thresh_device_ptr(&self) -> u64 {
        self.thresh.as_ref().map_or(0, CudaBuffer::as_device_ptr)
    }
}

pub struct OrthoProjPtx {
    _module: CudaModule,
    k_ortho_proj_f32: CudaFunction,
}

impl OrthoProjPtx {
    pub fn load(ctx: &CudaContext) -> Result<Self, String> {
        let ptx = load_or_compile_embedded_ptx(&EmbeddedPtxSpec {
            env_override: "TI_ORTHO_PROJ_PTX",
            stem: "sm75_ortho_proj",
            cache_prefix: "ti-ortho-proj-ptx",
            src: ORTHO_PROJ_CU_SRC,
        })?;
        let module = ctx.load_ptx(&ptx)?;
        let k_ortho_proj_f32 = module.function("k_ortho_proj_f32")?;
        Ok(Self {
            _module: module,
            k_ortho_proj_f32,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_f32(
        &self,
        x_dev: u64,
        basis_dev: u64,
        thresh_dev: u64,
        row_scales_dev: u64,
        nt: usize,
        n_streams: usize,
        d: usize,
        rank: usize,
        half_space: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if nt == 0 || n_streams == 0 || d == 0 || rank == 0 {
            return Ok(());
        }
        if rank > ORTHO_PROJ_MAX_RANK {
            return Err(format!(
                "OrthoProjPtx::apply_f32 rank {rank} > {ORTHO_PROJ_MAX_RANK}"
            ));
        }
        let total_rows = nt
            .checked_mul(n_streams)
            .ok_or_else(|| "OrthoProjPtx::apply_f32 row count overflow".to_string())?;
        let grid_x = u32::try_from(total_rows)
            .map_err(|_| format!("OrthoProjPtx::apply_f32 grid_x overflow ({total_rows})"))?;
        let mut x_p = x_dev;
        let mut b_p = basis_dev;
        let mut t_p = thresh_dev;
        let mut s_p = row_scales_dev;
        let mut nt_i = i32::try_from(nt)
            .map_err(|_| format!("OrthoProjPtx::apply_f32 nt overflow ({nt})"))?;
        let mut ns_i = i32::try_from(n_streams)
            .map_err(|_| format!("OrthoProjPtx::apply_f32 n_streams overflow ({n_streams})"))?;
        let mut d_i = i32::try_from(d)
            .map_err(|_| format!("OrthoProjPtx::apply_f32 d overflow ({d})"))?;
        let mut r_i = rank as i32;
        let mut hs_i = i32::from(half_space);
        // SAFETY: caller provides valid device pointers for x [nt*n_streams, d], basis [rank, d], optional thresh [rank], and row_scales [nt].
        unsafe {
            self.k_ortho_proj_f32.launch(
                (grid_x, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut x_p as *mut _ as *mut c_void,
                    &mut b_p as *mut _ as *mut c_void,
                    &mut t_p as *mut _ as *mut c_void,
                    &mut s_p as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut ns_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut r_i as *mut _ as *mut c_void,
                    &mut hs_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_layer_f32(
        &self,
        x_dev: u64,
        layer: &DeviceOrthoProjLayer,
        row_scales_dev: u64,
        nt: usize,
        n_streams: usize,
        half_space: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.apply_f32(
            x_dev,
            layer.basis.as_device_ptr(),
            layer.thresh_device_ptr(),
            row_scales_dev,
            nt,
            n_streams,
            layer.d,
            layer.rank,
            half_space,
            stream,
        )
    }
}
