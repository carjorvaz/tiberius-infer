pub use ti_cuda::ptx::audit_ptx_sm75;

pub const QWEN4_CUDA_SRC: &str = concat!(
    include_str!("../kernels/qwen4_sm75/common.cuh"),
    "\n",
    include_str!("../kernels/qwen4_sm75/norm_hc_ple_gdn.cuh"),
    "\n",
    include_str!("../kernels/qwen4_sm75/qsa_route.cuh"),
    "\n",
    include_str!("../kernels/qwen4_sm75/gemv_quants.cuh"),
    "\n",
    include_str!("../kernels/qwen4_sm75/moe_soa16_hi.cuh"),
    "\n",
    include_str!("../kernels/qwen4_sm75/moe_soa16_lo.cuh"),
    "\n",
    include_str!("../kernels/qwen4_sm75/tc_prefill_doorbell.cuh"),
    "\n",
    include_str!("../kernels/qwen4_sm75/gdn_chunk_scan.cuh"),
    "\n",
    include_str!("../kernels/qwen4_sm75/qsa_step_tc_moe.cuh"),
    "\n",
    include_str!("../kernels/qwen4_sm75/dflash2.cuh"),
    "\n",
    include_str!("../kernels/qwen4_sm75/spec_segs.cuh"),
    "\n",
    include_str!("../kernels/qwen4_sm75/r4_dequant_repack.cuh"),
);

pub fn load_or_compile_qwen4_ptx() -> Result<Vec<u8>, String> {
    ti_cuda::ptx::load_or_compile_embedded_ptx(&ti_cuda::ptx::EmbeddedPtxSpec {
        env_override: "TI_QWEN4_PTX_PATH",
        stem: "qwen4_sm75",
        cache_prefix: "ti-qwen4-ptx",
        src: QWEN4_CUDA_SRC,
    })
}
