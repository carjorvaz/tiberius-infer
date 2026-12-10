pub use ti_cuda::ptx::audit_ptx_sm75;

pub const GLM53_CUDA_SRC: &str = include_str!("../kernels/glm53_sm75.cu");
pub const GLM53_MAX_CTA_SMEM_BYTES: u32 = 8192;

pub fn load_or_compile_glm53_ptx() -> Result<Vec<u8>, String> {
    ti_cuda::ptx::load_or_compile_embedded_ptx(&ti_cuda::ptx::EmbeddedPtxSpec {
        env_override: "TI_GLM53_PTX_PATH",
        stem: "glm53_sm75",
        cache_prefix: "ti-glm53-ptx",
        src: GLM53_CUDA_SRC,
    })
}
