#![deny(unsafe_op_in_unsafe_fn)]

pub mod attn;
pub mod dfly2;
pub mod engram_layer;
pub mod fast_moe;
pub mod gguf;
pub mod gpu_runtime;
pub mod mhc;
pub mod mla_split;
pub mod model;
pub mod moe_layer;
pub mod npy;
pub mod profile;
pub mod vcache;
pub mod weights;

pub use gguf::{
    hy4g_decode_graph_eligible, hy4g_decode_graph_key, hy4g_greedy_argmax_batch_eligible,
    hy4g_greedy_argmax_row_eligible, hy4g_group_cpu_moe_pairs, DFly21QuantMode, DFly21Weights,
    EngramCacheStats, EngramNode1Cache, Hy4GgufConfig, Hy4GgufDecodeGraphKey, Hy4GgufRuntime,
    Hy4GgufRuntimeConfig, Hy4GgufRuntimeOptions, HY4G_DECODE_GRAPH_CACHE_CAP,
    HY4_GGUF_MAX_ENGRAM_NODE1_CACHE_MB,
};
pub use gpu_runtime::{BatchTokenStep, Hy4GpuRuntime, Hy4PhaseTelemetry};
pub use model::Hy4Runtime;
pub use npy::{argmax_f32, compare_f32, parse_npy_f32, read_npy_f32, ErrorStats, NpyTensor};
pub use profile::{load_expert_profile, rank_experts_by_profile, save_expert_profile, StepProfile};
pub use weights::{Hy4Weights, RowPool};
