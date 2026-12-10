pub use ti_cuda::ptx::audit_ptx_sm75;

pub const DSV41_CUDA_SRC: &str = include_str!("../kernels/dsv41_sm75.cu");

pub fn load_or_compile_dsv41_ptx() -> Result<Vec<u8>, String> {
    ti_cuda::ptx::load_or_compile_embedded_ptx(&ti_cuda::ptx::EmbeddedPtxSpec {
        env_override: "TI_DSV41_PTX_PATH",
        stem: "dsv41_sm75",
        cache_prefix: "ti-dsv41-ptx",
        src: DSV41_CUDA_SRC,
    })
}
