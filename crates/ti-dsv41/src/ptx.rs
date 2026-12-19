use std::ffi::c_void;

use ti_cuda::ffi::CUdeviceptr;
pub use ti_cuda::ptx::audit_ptx_sm75;
use ti_cuda::{CudaFunction, CudaModule, CudaStream, MAX_CTA_SMEM_BYTES};

pub const DSV41_CUDA_SRC: &str = concat!(
    include_str!("../kernels/dsv41_sm75/common_dense.cuh"),
    "\n",
    include_str!("../kernels/dsv41_sm75/norm_hc_engram_route.cuh"),
    "\n",
    include_str!("../kernels/dsv41_sm75/kv_indexer_attn.cuh"),
    "\n",
    include_str!("../kernels/dsv41_sm75/gemv_q5k_q8_iq.cuh"),
    "\n",
    include_str!("../kernels/dsv41_sm75/moe_aos_q8soa.cuh"),
    "\n",
    include_str!("../kernels/dsv41_sm75/attn_tc_dspark_r2.cuh"),
    "\n",
    include_str!("../kernels/dsv41_sm75/moe_soa16_iq1_iq2.cuh"),
    "\n",
    include_str!("../kernels/dsv41_sm75/moe_iq2s_iq3xxs.cuh"),
    "\n",
    include_str!("../kernels/dsv41_sm75/moe_iq3s_mxfp4_r4.cuh"),
    "\n",
    include_str!("../kernels/dsv41_sm75/moe_q3k.cuh"),
);

pub const DSV41_LORA_MAX_RANK: usize = 8;
pub const DSV41_LORA_ADD_R8_SMEM_BYTES: u32 = 288;

pub const DSV41_K_LORA_ADD_R8_F32: &str = "k_lora_add_r8_f32";
pub const DSV41_K_LORA_ADD_R8_F16: &str = "k_lora_add_r8_f16";
pub const DSV41_K_LORA_ADD_R8_Q8_1: &str = "k_lora_add_r8_q8_1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dsv41KernelSmemSpec {
    pub name: &'static str,
    pub static_smem_bytes: u32,
    pub dynamic_smem_bytes: u32,
}

impl Dsv41KernelSmemSpec {
    #[inline]
    pub const fn total_smem_bytes(self) -> u32 {
        self.static_smem_bytes.saturating_add(self.dynamic_smem_bytes)
    }
}

pub const DSV41_LORA_KERNEL_SMEM_TABLE: &[Dsv41KernelSmemSpec] = &[
    Dsv41KernelSmemSpec {
        name: DSV41_K_LORA_ADD_R8_F32,
        static_smem_bytes: DSV41_LORA_ADD_R8_SMEM_BYTES,
        dynamic_smem_bytes: 0,
    },
    Dsv41KernelSmemSpec {
        name: DSV41_K_LORA_ADD_R8_F16,
        static_smem_bytes: DSV41_LORA_ADD_R8_SMEM_BYTES,
        dynamic_smem_bytes: 0,
    },
    Dsv41KernelSmemSpec {
        name: DSV41_K_LORA_ADD_R8_Q8_1,
        static_smem_bytes: DSV41_LORA_ADD_R8_SMEM_BYTES,
        dynamic_smem_bytes: 0,
    },
];

pub fn validate_lora_smem_caps() -> Result<(), String> {
    for spec in DSV41_LORA_KERNEL_SMEM_TABLE {
        let total = spec.total_smem_bytes();
        if total > MAX_CTA_SMEM_BYTES {
            return Err(format!(
                "kernel {} SMEM {} B exceeds Turing sm_75 cap {} B",
                spec.name, total, MAX_CTA_SMEM_BYTES
            ));
        }
    }
    Ok(())
}

pub fn load_or_compile_dsv41_ptx() -> Result<Vec<u8>, String> {
    validate_lora_smem_caps()?;
    ti_cuda::ptx::load_or_compile_embedded_ptx(&ti_cuda::ptx::EmbeddedPtxSpec {
        env_override: "TI_DSV41_PTX_PATH",
        stem: "dsv41_sm75",
        cache_prefix: "ti-dsv41-ptx",
        src: DSV41_CUDA_SRC,
    })
}

#[inline]
fn to_i32(v: usize, label: &str) -> Result<i32, String> {
    i32::try_from(v).map_err(|_| format!("CUDA arg {label}={v} exceeds i32::MAX"))
}

#[inline]
fn to_u32_nonzero(v: usize, label: &str) -> Result<u32, String> {
    if v == 0 {
        return Err(format!("CUDA grid dim {label} must be > 0"));
    }
    u32::try_from(v).map_err(|_| format!("CUDA grid dim {label}={v} exceeds u32::MAX"))
}

#[inline]
fn lora_grid_x(m: usize, out_dim: usize) -> u32 {
    if m >= 16 {
        1
    } else if out_dim <= 6144 {
        2
    } else {
        8
    }
}

pub struct Dsv41LoraPtx {
    pub lora_add_r8_f32: CudaFunction,
    pub lora_add_r8_f16: CudaFunction,
    pub lora_add_r8_q8_1: CudaFunction,
}

impl Dsv41LoraPtx {
    pub fn from_module(module: &CudaModule) -> Result<Self, String> {
        validate_lora_smem_caps()?;
        let lora_add_r8_f32 = module.function(DSV41_K_LORA_ADD_R8_F32)?;
        let lora_add_r8_f16 = module.function(DSV41_K_LORA_ADD_R8_F16)?;
        let lora_add_r8_q8_1 = module.function(DSV41_K_LORA_ADD_R8_Q8_1)?;
        Ok(Self {
            lora_add_r8_f32,
            lora_add_r8_f16,
            lora_add_r8_q8_1,
        })
    }

    pub fn lora_add_r8_f32(
        &self,
        a: CUdeviceptr,
        b_t: CUdeviceptr,
        x: CUdeviceptr,
        y: CUdeviceptr,
        d_row_scales: CUdeviceptr,
        m: usize,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        lora_add_r8_f32(
            &self.lora_add_r8_f32,
            a,
            b_t,
            x,
            y,
            d_row_scales,
            m,
            in_dim,
            out_dim,
            rank,
            stream,
        )
    }

    pub fn lora_add_r8_f16(
        &self,
        a: CUdeviceptr,
        b_t: CUdeviceptr,
        x_f16: CUdeviceptr,
        y: CUdeviceptr,
        d_row_scales: CUdeviceptr,
        m: usize,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        lora_add_r8_f16(
            &self.lora_add_r8_f16,
            a,
            b_t,
            x_f16,
            y,
            d_row_scales,
            m,
            in_dim,
            out_dim,
            rank,
            stream,
        )
    }

    pub fn lora_add_r8_q8_1(
        &self,
        a: CUdeviceptr,
        b_t: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        y: CUdeviceptr,
        d_row_scales: CUdeviceptr,
        m: usize,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        lora_add_r8_q8_1(
            &self.lora_add_r8_q8_1,
            a,
            b_t,
            x_q8_1,
            y,
            d_row_scales,
            m,
            in_dim,
            out_dim,
            rank,
            stream,
        )
    }
}

pub fn lora_add_r8_f32(
    func: &CudaFunction,
    a: CUdeviceptr,
    b_t: CUdeviceptr,
    x: CUdeviceptr,
    y: CUdeviceptr,
    d_row_scales: CUdeviceptr,
    m: usize,
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    stream: &CudaStream,
) -> Result<(), String> {
    if m == 0 || in_dim == 0 || out_dim == 0 {
        return Ok(());
    }
    if rank == 0 || rank > DSV41_LORA_MAX_RANK {
        return Err(format!(
            "lora_add_r8_f32 requires rank in 1..={DSV41_LORA_MAX_RANK}, got {rank}"
        ));
    }
    let grid_x = lora_grid_x(m, out_dim);
    let grid_y = to_u32_nonzero(m, "m")?;
    let mut a_p = a;
    let mut bt_p = b_t;
    let mut x_p = x;
    let mut y_p = y;
    let mut sc_p = d_row_scales;
    let mut m_i = to_i32(m, "m")?;
    let mut in_i = to_i32(in_dim, "in_dim")?;
    let mut out_i = to_i32(out_dim, "out_dim")?;
    let mut r_i = to_i32(rank, "rank")?;
    let mut params = [
        &mut a_p as *mut u64 as *mut c_void,
        &mut bt_p as *mut u64 as *mut c_void,
        &mut x_p as *mut u64 as *mut c_void,
        &mut y_p as *mut u64 as *mut c_void,
        &mut sc_p as *mut u64 as *mut c_void,
        &mut m_i as *mut i32 as *mut c_void,
        &mut in_i as *mut i32 as *mut c_void,
        &mut out_i as *mut i32 as *mut c_void,
        &mut r_i as *mut i32 as *mut c_void,
    ];
    // SAFETY: Parameter layout matches k_lora_add_r8_f32 ABI and rank in 1..=8 is validated.
    unsafe { func.launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params) }
}

pub fn lora_add_r8_f16(
    func: &CudaFunction,
    a: CUdeviceptr,
    b_t: CUdeviceptr,
    x_f16: CUdeviceptr,
    y: CUdeviceptr,
    d_row_scales: CUdeviceptr,
    m: usize,
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    stream: &CudaStream,
) -> Result<(), String> {
    if m == 0 || in_dim == 0 || out_dim == 0 {
        return Ok(());
    }
    if rank == 0 || rank > DSV41_LORA_MAX_RANK {
        return Err(format!(
            "lora_add_r8_f16 requires rank in 1..={DSV41_LORA_MAX_RANK}, got {rank}"
        ));
    }
    let grid_x = lora_grid_x(m, out_dim);
    let grid_y = to_u32_nonzero(m, "m")?;
    let mut a_p = a;
    let mut bt_p = b_t;
    let mut x_p = x_f16;
    let mut y_p = y;
    let mut sc_p = d_row_scales;
    let mut m_i = to_i32(m, "m")?;
    let mut in_i = to_i32(in_dim, "in_dim")?;
    let mut out_i = to_i32(out_dim, "out_dim")?;
    let mut r_i = to_i32(rank, "rank")?;
    let mut params = [
        &mut a_p as *mut u64 as *mut c_void,
        &mut bt_p as *mut u64 as *mut c_void,
        &mut x_p as *mut u64 as *mut c_void,
        &mut y_p as *mut u64 as *mut c_void,
        &mut sc_p as *mut u64 as *mut c_void,
        &mut m_i as *mut i32 as *mut c_void,
        &mut in_i as *mut i32 as *mut c_void,
        &mut out_i as *mut i32 as *mut c_void,
        &mut r_i as *mut i32 as *mut c_void,
    ];
    // SAFETY: Parameter layout matches k_lora_add_r8_f16 ABI and rank in 1..=8 is validated.
    unsafe { func.launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params) }
}

pub fn lora_add_r8_q8_1(
    func: &CudaFunction,
    a: CUdeviceptr,
    b_t: CUdeviceptr,
    x_q8_1: CUdeviceptr,
    y: CUdeviceptr,
    d_row_scales: CUdeviceptr,
    m: usize,
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    stream: &CudaStream,
) -> Result<(), String> {
    if m == 0 || in_dim == 0 || out_dim == 0 {
        return Ok(());
    }
    if rank == 0 || rank > DSV41_LORA_MAX_RANK {
        return Err(format!(
            "lora_add_r8_q8_1 requires rank in 1..={DSV41_LORA_MAX_RANK}, got {rank}"
        ));
    }
    if in_dim % 32 != 0 {
        return Err(format!(
            "lora_add_r8_q8_1 requires in_dim % 32 == 0, got {in_dim}"
        ));
    }
    let grid_x = lora_grid_x(m, out_dim);
    let grid_y = to_u32_nonzero(m, "m")?;
    let mut a_p = a;
    let mut bt_p = b_t;
    let mut x_p = x_q8_1;
    let mut y_p = y;
    let mut sc_p = d_row_scales;
    let mut m_i = to_i32(m, "m")?;
    let mut in_i = to_i32(in_dim, "in_dim")?;
    let mut out_i = to_i32(out_dim, "out_dim")?;
    let mut r_i = to_i32(rank, "rank")?;
    let mut params = [
        &mut a_p as *mut u64 as *mut c_void,
        &mut bt_p as *mut u64 as *mut c_void,
        &mut x_p as *mut u64 as *mut c_void,
        &mut y_p as *mut u64 as *mut c_void,
        &mut sc_p as *mut u64 as *mut c_void,
        &mut m_i as *mut i32 as *mut c_void,
        &mut in_i as *mut i32 as *mut c_void,
        &mut out_i as *mut i32 as *mut c_void,
        &mut r_i as *mut i32 as *mut c_void,
    ];
    // SAFETY: Parameter layout matches k_lora_add_r8_q8_1 ABI, in_dim % 32 == 0, and rank in 1..=8.
    unsafe { func.launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params) }
}
