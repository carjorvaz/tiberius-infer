pub use ti_cuda::ptx::audit_ptx_sm75;

pub const ERGO_CUDA_SRC: &str = include_str!("../kernels/ergo_sm75.cu");
pub const ERGO_MAX_CTA_SMEM_BYTES: u32 = 4096;

pub fn load_or_compile_ergo_ptx() -> Result<Vec<u8>, String> {
    ti_cuda::ptx::load_or_compile_embedded_ptx(&ti_cuda::ptx::EmbeddedPtxSpec {
        env_override: "TI_ERGO_PTX_PATH",
        stem: "ergo_sm75",
        cache_prefix: "ti-ergo-ptx",
        src: ERGO_CUDA_SRC,
    })
}
