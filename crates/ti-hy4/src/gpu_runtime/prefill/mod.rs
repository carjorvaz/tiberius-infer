mod dfly_kernels;
mod dsa_indexer;
mod kernels_fused;
mod layer_hoisted;
mod layer_slice;
mod linear;

pub(super) use linear::is_soa8_eligible;
