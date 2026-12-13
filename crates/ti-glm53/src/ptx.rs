pub use ti_cuda::ptx::audit_ptx_sm75;

pub const GLM53_CUDA_SRC: &str = include_str!("../kernels/glm53_sm75.cu");
pub const GLM53_MAX_CTA_SMEM_BYTES: u32 = 8192;

pub const GLM53_EXL3_CUDA_SRC: &str = include_str!("../kernels/glm53_exl3_sm75.cu");
pub const GLM53_EXL3_MAX_CTA_SMEM_BYTES: u32 = 8192;

pub const GLM53_EXL3_K_MUL1_GEMV_M1: &str = "k_exl3_mul1_gemv_m1";
pub const GLM53_EXL3_K_MUL1_GEMV_BATCH: &str = "k_exl3_mul1_gemv_batch";
pub const GLM53_EXL3_K_RECONSTRUCT_F16: &str = "k_exl3_reconstruct_f16";
pub const GLM53_EXL3_K_FWHT128_F32: &str = "k_fwht128_f32";
pub const GLM53_EXL3_K_FP8_E4M3_B128_GEMV: &str = "k_fp8_e4m3_b128_gemv";
pub const GLM53_EXL3_K_INT8_G64_GEMV: &str = "k_int8_g64_gemv";
pub const GLM53_EXL3_K_MXFP8_G32_GEMV: &str = "k_mxfp8_g32_gemv";

pub fn load_or_compile_glm53_ptx() -> Result<Vec<u8>, String> {
    ti_cuda::ptx::load_or_compile_embedded_ptx(&ti_cuda::ptx::EmbeddedPtxSpec {
        env_override: "TI_GLM53_PTX_PATH",
        stem: "glm53_sm75",
        cache_prefix: "ti-glm53-ptx",
        src: GLM53_CUDA_SRC,
    })
}

pub fn load_or_compile_glm53_exl3_ptx() -> Result<Vec<u8>, String> {
    ti_cuda::ptx::load_or_compile_embedded_ptx(&ti_cuda::ptx::EmbeddedPtxSpec {
        env_override: "TI_GLM53_EXL3_PTX_PATH",
        stem: "glm53_exl3_sm75",
        cache_prefix: "ti-glm53-exl3-ptx",
        src: GLM53_EXL3_CUDA_SRC,
    })
}
