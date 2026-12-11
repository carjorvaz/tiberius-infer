#[path = "../repack_r4.rs"]
pub mod repack_r4;

#[cfg(target_arch = "x86_64")]
mod avx512;
mod dispatch_r4;
mod dispatch_raw;
mod pool;

pub use ti_cpu::worker_pool::WorkerPoolRef as PoolRef;
pub use ti_moe::isa::has_cascadelake_vnni;

#[cfg(target_arch = "x86_64")]
pub(crate) use avx512::dpbusd_epi32;

pub const MAX_PACKED_M: usize = 32;

pub(crate) use dispatch_r4::{matmul_r4_m1_slice_ext_cfg, matmul_r4_packed_ptr_ext_cfg};
pub use dispatch_r4::{
    avx512_r4_gather_vs_scalar, matmul_r4_m1, matmul_r4_m1_ext, matmul_r4_m1_slice,
    matmul_r4_m1_slice_ext, matmul_r4_packed, matmul_r4_packed_ext, matmul_r4_packed_ptr,
    matmul_r4_packed_ptr_ext, matmul_r4_scalar, matmul_r4_scalar_ext,
};
pub(crate) use dispatch_raw::{
    matmul_rows_m1_slice_cfg, matmul_rows_mt_ptr_cfg, matmul_rows_packed_ptr_cfg,
    matmul_rows_packed_tile_ptr_cfg,
};
pub use dispatch_raw::{
    active_isa_label, active_isa_label_for, avx512_parity_signs_u64, avx512_raw_gather_vs_scalar,
    dot_row_mt, fmadd_scaled_f32, matmul_rows_m1_slice, matmul_rows_mt, matmul_rows_mt_ptr,
    matmul_rows_packed, matmul_rows_packed_ptr, matmul_rows_packed_tile_ptr, resolve_vpgather,
    scale_copy_f32, swiglu_clamp_inplace,
};
pub use pool::{eval_routed_expert_mt, Dsv41CpuPool};
