pub use ti_cuda::ptx::audit_ptx_sm75;

pub const QWEN4_CUDA_SRC: &str = include_str!("../kernels/qwen4_sm75.cu");

pub fn load_or_compile_qwen4_ptx() -> Result<Vec<u8>, String> {
    ti_cuda::ptx::load_or_compile_embedded_ptx(&ti_cuda::ptx::EmbeddedPtxSpec {
        env_override: "TI_QWEN4_PTX_PATH",
        stem: "qwen4_sm75",
        cache_prefix: "ti-qwen4-ptx",
        src: QWEN4_CUDA_SRC,
    })
}
