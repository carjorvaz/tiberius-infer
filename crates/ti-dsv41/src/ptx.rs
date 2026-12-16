pub use ti_cuda::ptx::audit_ptx_sm75;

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

pub fn load_or_compile_dsv41_ptx() -> Result<Vec<u8>, String> {
    ti_cuda::ptx::load_or_compile_embedded_ptx(&ti_cuda::ptx::EmbeddedPtxSpec {
        env_override: "TI_DSV41_PTX_PATH",
        stem: "dsv41_sm75",
        cache_prefix: "ti-dsv41-ptx",
        src: DSV41_CUDA_SRC,
    })
}
