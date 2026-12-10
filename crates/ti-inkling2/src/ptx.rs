pub use ti_cuda::ptx::audit_ptx_sm75;

pub const INKLING2_CUDA_SRC: &str = include_str!("../kernels/inkling2_sm75.cu");
pub const INKLING2_MAX_CTA_SMEM_BYTES: u32 = 9_728;

pub fn load_or_compile_inkling2_ptx() -> Result<Vec<u8>, String> {
    ti_cuda::ptx::load_or_compile_embedded_ptx(&ti_cuda::ptx::EmbeddedPtxSpec {
        env_override: "TI_INKLING2_PTX_PATH",
        stem: "inkling2_sm75",
        cache_prefix: "ti-inkling2-ptx",
        src: INKLING2_CUDA_SRC,
    })
}
