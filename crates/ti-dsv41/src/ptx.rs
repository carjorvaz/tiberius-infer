use std::cell::{OnceCell, RefCell};
use std::collections::BTreeMap;
use std::ffi::c_void;

use ti_cuda::ffi::CUdeviceptr;
pub use ti_cuda::ptx::audit_ptx_sm75;
use ti_cuda::ptxgen_bridge::emit_and_load_ptxgen_module;
use ti_cuda::{CudaBuffer, CudaContext, CudaFunction, CudaModule, CudaStream, MAX_CTA_SMEM_BYTES};
use ti_format::gguf::{GgmlType, GgufModel};
use ti_ptxgen::SM75_SM_COUNT;

use crate::config::{
    build_non_bos_guarded_bias, compute_dsv41_non_bos_guard_gguf_sha256,
    dsv41_non_bos_guard_split_runs, Dsv41Config, Dsv41NonBosGuardPolicy,
};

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
    "\n",
    include_str!("../kernels/dsv41_sm75/compact_shortlist.cuh"),
);

pub const DSV41_LORA_MAX_RANK: usize = 8;
pub const DSV41_LORA_ADD_R8_SMEM_BYTES: u32 = 288;

pub const DSV41_COMPACT_LOGITS_TOP_K: usize = 64;
pub const DSV41_COMPACT_LOGITS_PARTS: usize = 64;
pub const DSV41_ARGMAX_PROB_PARTS: usize = 64;
pub const DSV41_SHORTLIST_MAX_VOCAB: usize = 32_768;
pub const DSV41_HIST1024_BINS: usize = 1024;
pub const DSV41_HIST1024_PARTS: usize = 64;
pub const DSV41_HIST1024_MAX_CANDS: usize = 2048;
pub const DSV41_HIST1024_RANGE_LOGITS: f32 = 16.0;

pub const DSV41_ARGMAX_PROB_S1_SMEM_BYTES: u32 = 128;
pub const DSV41_ARGMAX_PROB_S2_SMEM_BYTES: u32 = 64;
pub const DSV41_LOGITS_TOPK64_Z_S1_SMEM_BYTES: u32 = 656;
pub const DSV41_LOGITS_TOPK64_Z_S2_SMEM_BYTES: u32 = 624;
pub const DSV41_LOGITS_HIST1024_S1_SMEM_BYTES: u32 = 128;
pub const DSV41_LOGITS_HIST1024_S2_SMEM_BYTES: u32 = 8192;
pub const DSV41_LM_HEAD_SHORTLIST_SMEM_BYTES: u32 = 0;

pub const DSV41_K_LORA_ADD_R8_F32: &str = "k_lora_add_r8_f32";
pub const DSV41_K_LORA_ADD_R8_F16: &str = "k_lora_add_r8_f16";
pub const DSV41_K_LORA_ADD_R8_Q8_1: &str = "k_lora_add_r8_q8_1";

pub const DSV41_K_ARGMAX_PROB_S1: &str = "k_dsv41_argmax_prob_s1";
pub const DSV41_K_ARGMAX_PROB_S2: &str = "k_dsv41_argmax_prob_s2";
pub const DSV41_K_ARGMAX_ID_4B_S2: &str = "k_dsv41_argmax_id_4b_s2";
pub const DSV41_K_ADD_CASSETTE_BIAS_F32: &str = "k_dsv41_add_cassette_bias_f32";
pub const DSV41_K_LOGITS_TOPK64_Z_S1: &str = "k_dsv41_logits_topk64_z_s1";
pub const DSV41_K_LOGITS_TOPK64_Z_S2: &str = "k_dsv41_logits_topk64_z_s2";
pub const DSV41_K_LOGITS_HIST1024_S1: &str = "k_dsv41_logits_hist1024_s1";
pub const DSV41_K_LOGITS_HIST1024_S2: &str = "k_dsv41_logits_hist1024_s2";
pub const DSV41_K_LM_HEAD_SHORTLIST_Q5_K: &str = "k_dsv41_lm_head_shortlist_q5_k";
pub const DSV41_K_LM_HEAD_SHORTLIST_Q6_K: &str = "k_dsv41_lm_head_shortlist_q6_k";
pub const DSV41_K_LM_HEAD_SHORTLIST_Q8_0: &str = "k_dsv41_lm_head_shortlist_q8_0";
pub const DSV41_K_LM_HEAD_SHORTLIST_Q8_0_SOA: &str = "k_dsv41_lm_head_shortlist_q8_0_soa";
pub const DSV41_K_LM_HEAD_SHORTLIST_Q4_K: &str = "k_dsv41_lm_head_shortlist_q4_k";
pub const DSV41_K_LM_HEAD_SHORTLIST_Q4_0: &str = "k_dsv41_lm_head_shortlist_q4_0";
pub const DSV41_K_LM_HEAD_SHORTLIST_F16: &str = "k_dsv41_lm_head_shortlist_f16";
pub const DSV41_K_LM_HEAD_SHORTLIST_BF16: &str = "k_dsv41_lm_head_shortlist_bf16";
pub const DSV41_K_LM_HEAD_SHORTLIST_F32: &str = "k_dsv41_lm_head_shortlist_f32";

pub const DSV41_PTXGEN_K_HFUSED_MLA_Q8_0: &str = "k_ptxgen_dsv41_hfused_mla_q8_0";
pub const DSV41_PTXGEN_K_MOE_IQ2_XXS_SOA16: &str = "k_ptxgen_dsv41_moe_iq2_xxs_soa16";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dsv41KernelSmemSpec {
    pub name: &'static str,
    pub static_smem_bytes: u32,
    pub dynamic_smem_bytes: u32,
}

impl Dsv41KernelSmemSpec {
    #[inline]
    pub const fn total_smem_bytes(self) -> u32 {
        self.static_smem_bytes.saturating_add(self.dynamic_smem_bytes)
    }
}

pub const DSV41_LORA_KERNEL_SMEM_TABLE: &[Dsv41KernelSmemSpec] = &[
    Dsv41KernelSmemSpec {
        name: DSV41_K_LORA_ADD_R8_F32,
        static_smem_bytes: DSV41_LORA_ADD_R8_SMEM_BYTES,
        dynamic_smem_bytes: 0,
    },
    Dsv41KernelSmemSpec {
        name: DSV41_K_LORA_ADD_R8_F16,
        static_smem_bytes: DSV41_LORA_ADD_R8_SMEM_BYTES,
        dynamic_smem_bytes: 0,
    },
    Dsv41KernelSmemSpec {
        name: DSV41_K_LORA_ADD_R8_Q8_1,
        static_smem_bytes: DSV41_LORA_ADD_R8_SMEM_BYTES,
        dynamic_smem_bytes: 0,
    },
];

pub const DSV41_COMPACT_SHORTLIST_KERNEL_SMEM_TABLE: &[Dsv41KernelSmemSpec] = &[
    Dsv41KernelSmemSpec {
        name: DSV41_K_ARGMAX_PROB_S1,
        static_smem_bytes: DSV41_ARGMAX_PROB_S1_SMEM_BYTES,
        dynamic_smem_bytes: 0,
    },
    Dsv41KernelSmemSpec {
        name: DSV41_K_ARGMAX_PROB_S2,
        static_smem_bytes: DSV41_ARGMAX_PROB_S2_SMEM_BYTES,
        dynamic_smem_bytes: 0,
    },
    Dsv41KernelSmemSpec {
        name: DSV41_K_ARGMAX_ID_4B_S2,
        static_smem_bytes: DSV41_ARGMAX_PROB_S2_SMEM_BYTES,
        dynamic_smem_bytes: 0,
    },
    Dsv41KernelSmemSpec {
        name: DSV41_K_ADD_CASSETTE_BIAS_F32,
        static_smem_bytes: 0,
        dynamic_smem_bytes: 0,
    },
    Dsv41KernelSmemSpec {
        name: DSV41_K_LOGITS_TOPK64_Z_S1,
        static_smem_bytes: DSV41_LOGITS_TOPK64_Z_S1_SMEM_BYTES,
        dynamic_smem_bytes: 0,
    },
    Dsv41KernelSmemSpec {
        name: DSV41_K_LOGITS_TOPK64_Z_S2,
        static_smem_bytes: DSV41_LOGITS_TOPK64_Z_S2_SMEM_BYTES,
        dynamic_smem_bytes: 0,
    },
    Dsv41KernelSmemSpec {
        name: DSV41_K_LOGITS_HIST1024_S1,
        static_smem_bytes: DSV41_LOGITS_HIST1024_S1_SMEM_BYTES,
        dynamic_smem_bytes: 0,
    },
    Dsv41KernelSmemSpec {
        name: DSV41_K_LOGITS_HIST1024_S2,
        static_smem_bytes: DSV41_LOGITS_HIST1024_S2_SMEM_BYTES,
        dynamic_smem_bytes: 0,
    },
    Dsv41KernelSmemSpec {
        name: DSV41_K_LM_HEAD_SHORTLIST_Q5_K,
        static_smem_bytes: DSV41_LM_HEAD_SHORTLIST_SMEM_BYTES,
        dynamic_smem_bytes: 0,
    },
    Dsv41KernelSmemSpec {
        name: DSV41_K_LM_HEAD_SHORTLIST_Q6_K,
        static_smem_bytes: DSV41_LM_HEAD_SHORTLIST_SMEM_BYTES,
        dynamic_smem_bytes: 0,
    },
    Dsv41KernelSmemSpec {
        name: DSV41_K_LM_HEAD_SHORTLIST_Q8_0,
        static_smem_bytes: DSV41_LM_HEAD_SHORTLIST_SMEM_BYTES,
        dynamic_smem_bytes: 0,
    },
    Dsv41KernelSmemSpec {
        name: DSV41_K_LM_HEAD_SHORTLIST_Q8_0_SOA,
        static_smem_bytes: DSV41_LM_HEAD_SHORTLIST_SMEM_BYTES,
        dynamic_smem_bytes: 0,
    },
    Dsv41KernelSmemSpec {
        name: DSV41_K_LM_HEAD_SHORTLIST_Q4_K,
        static_smem_bytes: DSV41_LM_HEAD_SHORTLIST_SMEM_BYTES,
        dynamic_smem_bytes: 0,
    },
    Dsv41KernelSmemSpec {
        name: DSV41_K_LM_HEAD_SHORTLIST_Q4_0,
        static_smem_bytes: DSV41_LM_HEAD_SHORTLIST_SMEM_BYTES,
        dynamic_smem_bytes: 0,
    },
    Dsv41KernelSmemSpec {
        name: DSV41_K_LM_HEAD_SHORTLIST_F16,
        static_smem_bytes: DSV41_LM_HEAD_SHORTLIST_SMEM_BYTES,
        dynamic_smem_bytes: 0,
    },
    Dsv41KernelSmemSpec {
        name: DSV41_K_LM_HEAD_SHORTLIST_BF16,
        static_smem_bytes: DSV41_LM_HEAD_SHORTLIST_SMEM_BYTES,
        dynamic_smem_bytes: 0,
    },
    Dsv41KernelSmemSpec {
        name: DSV41_K_LM_HEAD_SHORTLIST_F32,
        static_smem_bytes: DSV41_LM_HEAD_SHORTLIST_SMEM_BYTES,
        dynamic_smem_bytes: 0,
    },
];

fn validate_smem_table(table: &[Dsv41KernelSmemSpec]) -> Result<(), String> {
    for spec in table {
        let total = spec.total_smem_bytes();
        if total > MAX_CTA_SMEM_BYTES {
            return Err(format!(
                "kernel {} SMEM {} B exceeds Turing sm_75 cap {} B",
                spec.name, total, MAX_CTA_SMEM_BYTES
            ));
        }
    }
    Ok(())
}

pub fn validate_lora_smem_caps() -> Result<(), String> {
    validate_smem_table(DSV41_LORA_KERNEL_SMEM_TABLE)
}

pub fn validate_compact_shortlist_smem_caps() -> Result<(), String> {
    validate_smem_table(DSV41_COMPACT_SHORTLIST_KERNEL_SMEM_TABLE)
}

pub fn load_or_compile_dsv41_ptx() -> Result<Vec<u8>, String> {
    validate_lora_smem_caps()?;
    validate_compact_shortlist_smem_caps()?;
    ti_cuda::ptx::load_or_compile_embedded_ptx(&ti_cuda::ptx::EmbeddedPtxSpec {
        env_override: "TI_DSV41_PTX_PATH",
        stem: "dsv41_sm75",
        cache_prefix: "ti-dsv41-ptx",
        src: DSV41_CUDA_SRC,
    })
}

#[inline]
fn to_i32(v: usize, label: &str) -> Result<i32, String> {
    i32::try_from(v).map_err(|_| format!("CUDA arg {label}={v} exceeds i32::MAX"))
}

#[inline]
fn to_u32_nonzero(v: usize, label: &str) -> Result<u32, String> {
    if v == 0 {
        return Err(format!("CUDA grid dim {label} must be > 0"));
    }
    u32::try_from(v).map_err(|_| format!("CUDA grid dim {label}={v} exceeds u32::MAX"))
}

#[inline]
fn to_u32(v: usize, label: &str) -> Result<u32, String> {
    u32::try_from(v).map_err(|_| format!("CUDA arg {label}={v} exceeds u32::MAX"))
}

fn format_sha256_hex(hash: [u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for b in hash {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub struct Dsv41PtxGenKernels {
    _module: CudaModule,
    pub hfused_mla_q8_0: CudaFunction,
    pub moe_iq2_xxs_soa16: CudaFunction,
}

impl Dsv41PtxGenKernels {
    pub fn load(ctx: &CudaContext) -> Result<Self, String> {
        let ptx_mod = ti_ptxgen::emit_dsv41_builtin_module()
            .map_err(|e| format!("ti-ptxgen dsv41 module emit failed: {e}"))?;
        let module = emit_and_load_ptxgen_module(ctx, &ptx_mod)?;
        let hfused_mla_q8_0 = module.function(DSV41_PTXGEN_K_HFUSED_MLA_Q8_0)?;
        let moe_iq2_xxs_soa16 = module.function(DSV41_PTXGEN_K_MOE_IQ2_XXS_SOA16)?;
        Ok(Self {
            _module: module,
            hfused_mla_q8_0,
            moe_iq2_xxs_soa16,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hfused_mla_q8_0(
        &self,
        w_qa: CUdeviceptr,
        w_kva: CUdeviceptr,
        w_ki: CUdeviceptr,
        w_is: CUdeviceptr,
        x_q8: CUdeviceptr,
        y_qa: CUdeviceptr,
        y_kva: CUdeviceptr,
        y_ki: CUdeviceptr,
        y_is: CUdeviceptr,
        n_qa: usize,
        n_kva: usize,
        n_ki: usize,
        n_is: usize,
        m: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || k == 0 || (n_qa == 0 && n_kva == 0 && n_ki == 0 && n_is == 0) {
            return Ok(());
        }
        if k % 32 != 0 {
            return Err(format!(
                "dsv41 ptxgen hfused_mla_q8_0 requires k % 32 == 0, got k={k}"
            ));
        }
        let mut wqa_p = w_qa;
        let mut wkva_p = w_kva;
        let mut wki_p = w_ki;
        let mut wis_p = w_is;
        let mut x_p = x_q8;
        let mut yqa_p = y_qa;
        let mut ykva_p = y_kva;
        let mut yki_p = y_ki;
        let mut yis_p = y_is;
        let mut nqa_u = to_u32(n_qa, "n_qa")?;
        let mut nkva_u = to_u32(n_kva, "n_kva")?;
        let mut nki_u = to_u32(n_ki, "n_ki")?;
        let mut nis_u = to_u32(n_is, "n_is")?;
        let mut m_u = to_u32(m, "m")?;
        let mut k_u = to_u32(k, "k")?;
        let mut params = [
            &mut wqa_p as *mut u64 as *mut c_void,
            &mut wkva_p as *mut u64 as *mut c_void,
            &mut wki_p as *mut u64 as *mut c_void,
            &mut wis_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut yqa_p as *mut u64 as *mut c_void,
            &mut ykva_p as *mut u64 as *mut c_void,
            &mut yki_p as *mut u64 as *mut c_void,
            &mut yis_p as *mut u64 as *mut c_void,
            &mut nqa_u as *mut u32 as *mut c_void,
            &mut nkva_u as *mut u32 as *mut c_void,
            &mut nki_u as *mut u32 as *mut c_void,
            &mut nis_u as *mut u32 as *mut c_void,
            &mut m_u as *mut u32 as *mut c_void,
            &mut k_u as *mut u32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_ptxgen_dsv41_hfused_mla_q8_0 ABI and k % 32 == 0 is validated.
        unsafe {
            self.hfused_mla_q8_0
                .launch((SM75_SM_COUNT, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }
}

pub struct Dsv41NonBosGuardDevice {
    active: bool,
    checkpoint_sha256: Option<[u8; 32]>,
    dev_biases: BTreeMap<usize, CudaBuffer>,
    host_biases: BTreeMap<usize, Vec<f32>>,
}

impl Dsv41NonBosGuardDevice {
    pub fn disabled() -> Self {
        Self {
            active: false,
            checkpoint_sha256: None,
            dev_biases: BTreeMap::new(),
            host_biases: BTreeMap::new(),
        }
    }

    pub fn init_from_model(
        ctx: &CudaContext,
        stream: &CudaStream,
        model: &GgufModel,
        cfg: &Dsv41Config,
        host_exp_probs_b: &[Vec<f32>],
        policy: Dsv41NonBosGuardPolicy,
    ) -> Result<Self, String> {
        if !policy.enabled {
            return Ok(Self::disabled());
        }
        let hash = compute_dsv41_non_bos_guard_gguf_sha256(model, cfg)?;
        if !policy.is_checkpoint_authorized(hash) {
            eprintln!(
                "[ti-dsv41] TI_DSV41_NON_BOS_GUARD skipped: checkpoint gate SHA-256 {} not authorized",
                format_sha256_hex(hash)
            );
            return Ok(Self {
                active: false,
                checkpoint_sha256: Some(hash),
                dev_biases: BTreeMap::new(),
                host_biases: BTreeMap::new(),
            });
        }
        let mut dev_biases = BTreeMap::new();
        let mut host_biases = BTreeMap::new();
        for (il, orig) in host_exp_probs_b.iter().enumerate() {
            if let Some(guarded) = build_non_bos_guarded_bias(il, orig) {
                let buf = ctx.alloc_bytes(guarded.len().saturating_mul(4))?;
                buf.upload_async(&guarded, stream)?;
                dev_biases.insert(il, buf);
                host_biases.insert(il, guarded);
            }
        }
        stream.synchronize()?;
        eprintln!(
            "[ti-dsv41] TI_DSV41_NON_BOS_GUARD armed for checkpoint {} ({} guarded layers)",
            format_sha256_hex(hash),
            dev_biases.len()
        );
        Ok(Self {
            active: !dev_biases.is_empty(),
            checkpoint_sha256: Some(hash),
            dev_biases,
            host_biases,
        })
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.active
    }

    #[inline]
    pub fn checkpoint_sha256(&self) -> Option<[u8; 32]> {
        self.checkpoint_sha256
    }

    #[inline]
    pub fn dev_bias_ptr(&self, layer_idx: usize) -> Option<CUdeviceptr> {
        self.dev_biases.get(&layer_idx).map(CudaBuffer::as_device_ptr)
    }

    #[inline]
    pub fn host_bias(&self, layer_idx: usize) -> Option<&[f32]> {
        self.host_biases.get(&layer_idx).map(Vec::as_slice)
    }
}

struct Dsv41NonBosBatchTracker {
    positions: Vec<i32>,
    has_bos: bool,
    mixed_bos: bool,
}

impl Dsv41NonBosBatchTracker {
    fn new() -> Self {
        Self {
            positions: Vec::new(),
            has_bos: false,
            mixed_bos: false,
        }
    }

    fn set_contiguous(&mut self, start_pos: usize, nt: usize) -> (bool, bool) {
        self.positions.clear();
        self.positions.reserve(nt);
        for i in 0..nt {
            self.positions.push((start_pos.saturating_add(i)) as i32);
        }
        self.has_bos = start_pos == 0 && nt > 0;
        self.mixed_bos = start_pos == 0 && nt > 1;
        (self.has_bos, self.mixed_bos)
    }

    fn set_positions(&mut self, positions: &[i32]) -> (bool, bool) {
        self.positions.clear();
        self.positions.extend_from_slice(positions);
        let mut any_bos = false;
        let mut any_non_bos = false;
        for &p in positions {
            if p == 0 {
                any_bos = true;
            } else {
                any_non_bos = true;
            }
        }
        self.has_bos = any_bos;
        self.mixed_bos = any_bos && any_non_bos;
        (self.has_bos, self.mixed_bos)
    }

    #[inline]
    fn row_is_non_bos(&self, row: usize) -> bool {
        self.positions.get(row).copied().map_or(true, |p| p != 0)
    }

    fn subchunk_runs(&self, sub0: usize, sub_m: usize) -> Vec<(usize, usize, bool)> {
        if sub_m == 0 {
            return Vec::new();
        }
        if sub0.saturating_add(sub_m) <= self.positions.len() {
            dsv41_non_bos_guard_split_runs(&self.positions[sub0..sub0 + sub_m])
        } else {
            vec![(0, sub_m, true)]
        }
    }
}

#[inline]
fn lora_grid_x(m: usize, out_dim: usize) -> u32 {
    if m >= 16 {
        1
    } else if out_dim <= 6144 {
        2
    } else {
        8
    }
}

pub struct Dsv41LoraPtx {
    pub lora_add_r8_f32: CudaFunction,
    pub lora_add_r8_f16: CudaFunction,
    pub lora_add_r8_q8_1: CudaFunction,
}

impl Dsv41LoraPtx {
    pub fn from_module(module: &CudaModule) -> Result<Self, String> {
        validate_lora_smem_caps()?;
        let lora_add_r8_f32 = module.function(DSV41_K_LORA_ADD_R8_F32)?;
        let lora_add_r8_f16 = module.function(DSV41_K_LORA_ADD_R8_F16)?;
        let lora_add_r8_q8_1 = module.function(DSV41_K_LORA_ADD_R8_Q8_1)?;
        Ok(Self {
            lora_add_r8_f32,
            lora_add_r8_f16,
            lora_add_r8_q8_1,
        })
    }

    pub fn lora_add_r8_f32(
        &self,
        a: CUdeviceptr,
        b_t: CUdeviceptr,
        x: CUdeviceptr,
        y: CUdeviceptr,
        d_row_scales: CUdeviceptr,
        m: usize,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        lora_add_r8_f32(
            &self.lora_add_r8_f32,
            a,
            b_t,
            x,
            y,
            d_row_scales,
            m,
            in_dim,
            out_dim,
            rank,
            stream,
        )
    }

    pub fn lora_add_r8_f16(
        &self,
        a: CUdeviceptr,
        b_t: CUdeviceptr,
        x_f16: CUdeviceptr,
        y: CUdeviceptr,
        d_row_scales: CUdeviceptr,
        m: usize,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        lora_add_r8_f16(
            &self.lora_add_r8_f16,
            a,
            b_t,
            x_f16,
            y,
            d_row_scales,
            m,
            in_dim,
            out_dim,
            rank,
            stream,
        )
    }

    pub fn lora_add_r8_q8_1(
        &self,
        a: CUdeviceptr,
        b_t: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        y: CUdeviceptr,
        d_row_scales: CUdeviceptr,
        m: usize,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        lora_add_r8_q8_1(
            &self.lora_add_r8_q8_1,
            a,
            b_t,
            x_q8_1,
            y,
            d_row_scales,
            m,
            in_dim,
            out_dim,
            rank,
            stream,
        )
    }
}

pub fn lora_add_r8_f32(
    func: &CudaFunction,
    a: CUdeviceptr,
    b_t: CUdeviceptr,
    x: CUdeviceptr,
    y: CUdeviceptr,
    d_row_scales: CUdeviceptr,
    m: usize,
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    stream: &CudaStream,
) -> Result<(), String> {
    if m == 0 || in_dim == 0 || out_dim == 0 {
        return Ok(());
    }
    if rank == 0 || rank > DSV41_LORA_MAX_RANK {
        return Err(format!(
            "lora_add_r8_f32 requires rank in 1..={DSV41_LORA_MAX_RANK}, got {rank}"
        ));
    }
    let grid_x = lora_grid_x(m, out_dim);
    let grid_y = to_u32_nonzero(m, "m")?;
    let mut a_p = a;
    let mut bt_p = b_t;
    let mut x_p = x;
    let mut y_p = y;
    let mut sc_p = d_row_scales;
    let mut m_i = to_i32(m, "m")?;
    let mut in_i = to_i32(in_dim, "in_dim")?;
    let mut out_i = to_i32(out_dim, "out_dim")?;
    let mut r_i = to_i32(rank, "rank")?;
    let mut params = [
        &mut a_p as *mut u64 as *mut c_void,
        &mut bt_p as *mut u64 as *mut c_void,
        &mut x_p as *mut u64 as *mut c_void,
        &mut y_p as *mut u64 as *mut c_void,
        &mut sc_p as *mut u64 as *mut c_void,
        &mut m_i as *mut i32 as *mut c_void,
        &mut in_i as *mut i32 as *mut c_void,
        &mut out_i as *mut i32 as *mut c_void,
        &mut r_i as *mut i32 as *mut c_void,
    ];
    // SAFETY: Parameter layout matches k_lora_add_r8_f32 ABI and rank in 1..=8 is validated.
    unsafe { func.launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params) }
}

pub fn lora_add_r8_f16(
    func: &CudaFunction,
    a: CUdeviceptr,
    b_t: CUdeviceptr,
    x_f16: CUdeviceptr,
    y: CUdeviceptr,
    d_row_scales: CUdeviceptr,
    m: usize,
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    stream: &CudaStream,
) -> Result<(), String> {
    if m == 0 || in_dim == 0 || out_dim == 0 {
        return Ok(());
    }
    if rank == 0 || rank > DSV41_LORA_MAX_RANK {
        return Err(format!(
            "lora_add_r8_f16 requires rank in 1..={DSV41_LORA_MAX_RANK}, got {rank}"
        ));
    }
    let grid_x = lora_grid_x(m, out_dim);
    let grid_y = to_u32_nonzero(m, "m")?;
    let mut a_p = a;
    let mut bt_p = b_t;
    let mut x_p = x_f16;
    let mut y_p = y;
    let mut sc_p = d_row_scales;
    let mut m_i = to_i32(m, "m")?;
    let mut in_i = to_i32(in_dim, "in_dim")?;
    let mut out_i = to_i32(out_dim, "out_dim")?;
    let mut r_i = to_i32(rank, "rank")?;
    let mut params = [
        &mut a_p as *mut u64 as *mut c_void,
        &mut bt_p as *mut u64 as *mut c_void,
        &mut x_p as *mut u64 as *mut c_void,
        &mut y_p as *mut u64 as *mut c_void,
        &mut sc_p as *mut u64 as *mut c_void,
        &mut m_i as *mut i32 as *mut c_void,
        &mut in_i as *mut i32 as *mut c_void,
        &mut out_i as *mut i32 as *mut c_void,
        &mut r_i as *mut i32 as *mut c_void,
    ];
    // SAFETY: Parameter layout matches k_lora_add_r8_f16 ABI and rank in 1..=8 is validated.
    unsafe { func.launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params) }
}

pub fn lora_add_r8_q8_1(
    func: &CudaFunction,
    a: CUdeviceptr,
    b_t: CUdeviceptr,
    x_q8_1: CUdeviceptr,
    y: CUdeviceptr,
    d_row_scales: CUdeviceptr,
    m: usize,
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    stream: &CudaStream,
) -> Result<(), String> {
    if m == 0 || in_dim == 0 || out_dim == 0 {
        return Ok(());
    }
    if rank == 0 || rank > DSV41_LORA_MAX_RANK {
        return Err(format!(
            "lora_add_r8_q8_1 requires rank in 1..={DSV41_LORA_MAX_RANK}, got {rank}"
        ));
    }
    if in_dim % 32 != 0 {
        return Err(format!(
            "lora_add_r8_q8_1 requires in_dim % 32 == 0, got {in_dim}"
        ));
    }
    let grid_x = lora_grid_x(m, out_dim);
    let grid_y = to_u32_nonzero(m, "m")?;
    let mut a_p = a;
    let mut bt_p = b_t;
    let mut x_p = x_q8_1;
    let mut y_p = y;
    let mut sc_p = d_row_scales;
    let mut m_i = to_i32(m, "m")?;
    let mut in_i = to_i32(in_dim, "in_dim")?;
    let mut out_i = to_i32(out_dim, "out_dim")?;
    let mut r_i = to_i32(rank, "rank")?;
    let mut params = [
        &mut a_p as *mut u64 as *mut c_void,
        &mut bt_p as *mut u64 as *mut c_void,
        &mut x_p as *mut u64 as *mut c_void,
        &mut y_p as *mut u64 as *mut c_void,
        &mut sc_p as *mut u64 as *mut c_void,
        &mut m_i as *mut i32 as *mut c_void,
        &mut in_i as *mut i32 as *mut c_void,
        &mut out_i as *mut i32 as *mut c_void,
        &mut r_i as *mut i32 as *mut c_void,
    ];
    // SAFETY: Parameter layout matches k_lora_add_r8_q8_1 ABI, in_dim % 32 == 0, and rank in 1..=8.
    unsafe { func.launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params) }
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct Dsv41CompactLogitsWire {
    pub max_logit: f32,
    pub count: i32,
    pub sum_exp_all: f64,
    pub ids: [i32; DSV41_COMPACT_LOGITS_TOP_K],
    pub vals: [f32; DSV41_COMPACT_LOGITS_TOP_K],
}

impl Default for Dsv41CompactLogitsWire {
    fn default() -> Self {
        Self {
            max_logit: f32::NEG_INFINITY,
            count: 0,
            sum_exp_all: 1.0,
            ids: [i32::MAX; DSV41_COMPACT_LOGITS_TOP_K],
            vals: [f32::NEG_INFINITY; DSV41_COMPACT_LOGITS_TOP_K],
        }
    }
}

impl Dsv41CompactLogitsWire {
    pub fn unpack_pairs(&self, vocab_size: usize) -> Vec<(usize, f32)> {
        let n = (self.count.max(0) as usize).min(DSV41_COMPACT_LOGITS_TOP_K);
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let id = self.ids[i];
            if id >= 0 && (id as usize) < vocab_size {
                out.push((id as usize, self.vals[i]));
            }
        }
        out
    }
}

#[repr(C, align(8))]
#[derive(Clone, Copy, Debug)]
pub struct Dsv41ArgmaxProbWire {
    pub token_id: i32,
    pub max_logit: f32,
    pub top1_prob: f32,
    pub _pad0: u32,
    pub sum_exp_all: f64,
}

impl Default for Dsv41ArgmaxProbWire {
    fn default() -> Self {
        Self {
            token_id: 0,
            max_logit: f32::NEG_INFINITY,
            top1_prob: 1.0,
            _pad0: 0,
            sum_exp_all: 1.0,
        }
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct Dsv41Hist1024Wire {
    pub sum_exp_all: f64,
    pub global_max: f32,
    pub cutoff_bin: i32,
    pub count: u32,
    pub overflow: u32,
    pub log_z: f64,
    pub ids: [i32; DSV41_HIST1024_MAX_CANDS],
    pub vals: [f32; DSV41_HIST1024_MAX_CANDS],
}

impl Default for Dsv41Hist1024Wire {
    fn default() -> Self {
        Self {
            sum_exp_all: 0.0,
            global_max: f32::NEG_INFINITY,
            cutoff_bin: 0,
            count: 0,
            overflow: 1,
            log_z: 0.0,
            ids: [-1; DSV41_HIST1024_MAX_CANDS],
            vals: [f32::NEG_INFINITY; DSV41_HIST1024_MAX_CANDS],
        }
    }
}

impl Dsv41Hist1024Wire {
    #[inline]
    pub const fn is_overflow(&self) -> bool {
        self.overflow != 0 || (self.count as usize) > DSV41_HIST1024_MAX_CANDS
    }

    pub fn to_pairs_and_z(&self, vocab_size: usize) -> Option<(Vec<(usize, f32)>, f64)> {
        if self.is_overflow() || !self.sum_exp_all.is_finite() || self.sum_exp_all <= 0.0 {
            return None;
        }
        let n = (self.count as usize).min(DSV41_HIST1024_MAX_CANDS);
        if n == 0 {
            return None;
        }
        let mut pairs = Vec::with_capacity(n);
        for i in 0..n {
            let id = self.ids[i];
            let v = self.vals[i];
            if id >= 0 && (id as usize) < vocab_size && v.is_finite() {
                pairs.push((id as usize, v));
            }
        }
        if pairs.is_empty() {
            return None;
        }
        Some((pairs, self.sum_exp_all))
    }
}

const _: () = assert!(core::mem::size_of::<Dsv41CompactLogitsWire>() == 528);
const _: () = assert!(core::mem::align_of::<Dsv41CompactLogitsWire>() == 16);
const _: () = assert!(core::mem::size_of::<Dsv41ArgmaxProbWire>() == 24);
const _: () = assert!(core::mem::align_of::<Dsv41ArgmaxProbWire>() == 8);
const _: () = assert!(core::mem::size_of::<Dsv41Hist1024Wire>() == 16416);
const _: () = assert!(core::mem::align_of::<Dsv41Hist1024Wire>() == 16);

#[inline]
const fn align256_usize(n: usize) -> usize {
    (n.saturating_add(255)) & !255usize
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dsv41CompactLogitsScratchLayout {
    pub part_max_off: usize,
    pub part_sum_off: usize,
    pub part_ids_off: usize,
    pub part_vals_off: usize,
    pub total_bytes: usize,
    pub n_parts: usize,
}

impl Dsv41CompactLogitsScratchLayout {
    pub const fn with_parts(max_m: usize, n_parts: usize) -> Self {
        let parts = if n_parts == 0 { 1 } else { n_parts };
        let m_eff = if max_m == 0 { 1 } else { max_m };
        let scalar_bytes = align256_usize(m_eff.saturating_mul(parts).saturating_mul(4));
        let topk_bytes = align256_usize(
            m_eff
                .saturating_mul(parts)
                .saturating_mul(DSV41_COMPACT_LOGITS_TOP_K)
                .saturating_mul(4),
        );
        let part_max_off = 0;
        let part_sum_off = scalar_bytes;
        let part_ids_off = part_sum_off.saturating_add(scalar_bytes);
        let part_vals_off = part_ids_off.saturating_add(topk_bytes);
        let total_bytes = part_vals_off.saturating_add(topk_bytes);
        Self {
            part_max_off,
            part_sum_off,
            part_ids_off,
            part_vals_off,
            total_bytes,
            n_parts: parts,
        }
    }

    pub const fn for_batch(max_m: usize) -> Self {
        Self::with_parts(max_m, DSV41_COMPACT_LOGITS_PARTS)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dsv41ArgmaxProbScratchLayout {
    pub part_max_off: usize,
    pub part_sum_off: usize,
    pub part_ids_off: usize,
    pub part_vals_off: usize,
    pub total_bytes: usize,
    pub n_parts: usize,
}

impl Dsv41ArgmaxProbScratchLayout {
    pub const fn with_parts(max_m: usize, n_parts: usize) -> Self {
        let parts = if n_parts == 0 { 1 } else { n_parts };
        let m_eff = if max_m == 0 { 1 } else { max_m };
        let block_bytes = align256_usize(m_eff.saturating_mul(parts).saturating_mul(4));
        let part_max_off = 0;
        let part_sum_off = block_bytes;
        let part_ids_off = part_sum_off.saturating_add(block_bytes);
        let part_vals_off = part_ids_off.saturating_add(block_bytes);
        let total_bytes = part_vals_off.saturating_add(block_bytes);
        Self {
            part_max_off,
            part_sum_off,
            part_ids_off,
            part_vals_off,
            total_bytes,
            n_parts: parts,
        }
    }

    pub const fn for_batch(max_m: usize) -> Self {
        Self::with_parts(max_m, DSV41_ARGMAX_PROB_PARTS)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dsv41Hist1024ScratchLayout {
    pub part_max_off: usize,
    pub part_sum_off: usize,
    pub part_best_id_off: usize,
    pub total_bytes: usize,
    pub n_parts: usize,
}

impl Dsv41Hist1024ScratchLayout {
    pub const fn with_parts(max_m: usize, n_parts: usize) -> Self {
        let parts = if n_parts == 0 { 1 } else { n_parts };
        let m_eff = if max_m == 0 { 1 } else { max_m };
        let f32_bytes = align256_usize(m_eff.saturating_mul(parts).saturating_mul(4));
        let f64_bytes = align256_usize(m_eff.saturating_mul(parts).saturating_mul(8));
        let part_max_off = 0;
        let part_sum_off = f32_bytes;
        let part_best_id_off = part_sum_off.saturating_add(f64_bytes);
        let total_bytes = part_best_id_off.saturating_add(f32_bytes);
        Self {
            part_max_off,
            part_sum_off,
            part_best_id_off,
            total_bytes,
            n_parts: parts,
        }
    }

    pub const fn for_batch(max_m: usize) -> Self {
        Self::with_parts(max_m, DSV41_HIST1024_PARTS)
    }
}

pub struct Dsv41CompactShortlistPtx {
    pub argmax_prob_s1: CudaFunction,
    pub argmax_prob_s2: CudaFunction,
    pub argmax_id_4b_s2: CudaFunction,
    pub add_cassette_bias_f32: CudaFunction,
    pub logits_topk64_z_s1: CudaFunction,
    pub logits_topk64_z_s2: CudaFunction,
    pub logits_hist1024_s1: CudaFunction,
    pub logits_hist1024_s2: CudaFunction,
    pub lm_head_shortlist_q5_k: CudaFunction,
    pub lm_head_shortlist_q6_k: CudaFunction,
    pub lm_head_shortlist_q8_0: CudaFunction,
    pub lm_head_shortlist_q8_0_soa: CudaFunction,
    pub lm_head_shortlist_q4_k: CudaFunction,
    pub lm_head_shortlist_q4_0: CudaFunction,
    pub lm_head_shortlist_f16: CudaFunction,
    pub lm_head_shortlist_bf16: CudaFunction,
    pub lm_head_shortlist_f32: CudaFunction,
    ptxgen: OnceCell<Option<Dsv41PtxGenKernels>>,
    non_bos_guard: OnceCell<Dsv41NonBosGuardDevice>,
    non_bos_batch: RefCell<Dsv41NonBosBatchTracker>,
}

impl Dsv41CompactShortlistPtx {
    pub fn from_module(module: &CudaModule) -> Result<Self, String> {
        validate_compact_shortlist_smem_caps()?;
        Ok(Self {
            argmax_prob_s1: module.function(DSV41_K_ARGMAX_PROB_S1)?,
            argmax_prob_s2: module.function(DSV41_K_ARGMAX_PROB_S2)?,
            argmax_id_4b_s2: module.function(DSV41_K_ARGMAX_ID_4B_S2)?,
            add_cassette_bias_f32: module.function(DSV41_K_ADD_CASSETTE_BIAS_F32)?,
            logits_topk64_z_s1: module.function(DSV41_K_LOGITS_TOPK64_Z_S1)?,
            logits_topk64_z_s2: module.function(DSV41_K_LOGITS_TOPK64_Z_S2)?,
            logits_hist1024_s1: module.function(DSV41_K_LOGITS_HIST1024_S1)?,
            logits_hist1024_s2: module.function(DSV41_K_LOGITS_HIST1024_S2)?,
            lm_head_shortlist_q5_k: module.function(DSV41_K_LM_HEAD_SHORTLIST_Q5_K)?,
            lm_head_shortlist_q6_k: module.function(DSV41_K_LM_HEAD_SHORTLIST_Q6_K)?,
            lm_head_shortlist_q8_0: module.function(DSV41_K_LM_HEAD_SHORTLIST_Q8_0)?,
            lm_head_shortlist_q8_0_soa: module.function(DSV41_K_LM_HEAD_SHORTLIST_Q8_0_SOA)?,
            lm_head_shortlist_q4_k: module.function(DSV41_K_LM_HEAD_SHORTLIST_Q4_K)?,
            lm_head_shortlist_q4_0: module.function(DSV41_K_LM_HEAD_SHORTLIST_Q4_0)?,
            lm_head_shortlist_f16: module.function(DSV41_K_LM_HEAD_SHORTLIST_F16)?,
            lm_head_shortlist_bf16: module.function(DSV41_K_LM_HEAD_SHORTLIST_BF16)?,
            lm_head_shortlist_f32: module.function(DSV41_K_LM_HEAD_SHORTLIST_F32)?,
            ptxgen: OnceCell::new(),
            non_bos_guard: OnceCell::new(),
            non_bos_batch: RefCell::new(Dsv41NonBosBatchTracker::new()),
        })
    }

    pub fn ensure_ptxgen(
        &self,
        ctx: &CudaContext,
        enable_ptxgen: bool,
    ) -> Result<Option<&Dsv41PtxGenKernels>, String> {
        if !enable_ptxgen {
            return Ok(None);
        }
        if let Some(opt) = self.ptxgen.get() {
            return Ok(opt.as_ref());
        }
        let loaded = Dsv41PtxGenKernels::load(ctx)?;
        let _ = self.ptxgen.set(Some(loaded));
        Ok(self.ptxgen.get().and_then(|opt| opt.as_ref()))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ptxgen_hfused_mla_q8_0(
        &self,
        ctx: &CudaContext,
        enable_ptxgen: bool,
        w_qa: CUdeviceptr,
        w_kva: CUdeviceptr,
        w_ki: CUdeviceptr,
        w_is: CUdeviceptr,
        x_q8: CUdeviceptr,
        y_qa: CUdeviceptr,
        y_kva: CUdeviceptr,
        y_ki: CUdeviceptr,
        y_is: CUdeviceptr,
        n_qa: usize,
        n_kva: usize,
        n_ki: usize,
        n_is: usize,
        m: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<bool, String> {
        let Some(g) = self.ensure_ptxgen(ctx, enable_ptxgen)? else {
            return Ok(false);
        };
        g.hfused_mla_q8_0(
            w_qa, w_kva, w_ki, w_is, x_q8, y_qa, y_kva, y_ki, y_is, n_qa, n_kva, n_ki, n_is, m, k,
            stream,
        )?;
        Ok(true)
    }

    pub fn ensure_non_bos_guard(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        model: &GgufModel,
        cfg: &Dsv41Config,
        host_exp_probs_b: &[Vec<f32>],
        policy: Dsv41NonBosGuardPolicy,
    ) -> Result<bool, String> {
        if let Some(dev) = self.non_bos_guard.get() {
            return Ok(dev.is_active());
        }
        let dev = Dsv41NonBosGuardDevice::init_from_model(
            ctx,
            stream,
            model,
            cfg,
            host_exp_probs_b,
            policy,
        )?;
        let active = dev.is_active();
        let _ = self.non_bos_guard.set(dev);
        Ok(active)
    }

    #[inline]
    pub fn non_bos_guard_active(&self) -> bool {
        self.non_bos_guard
            .get()
            .is_some_and(Dsv41NonBosGuardDevice::is_active)
    }

    #[inline]
    pub fn non_bos_guard_checkpoint_sha256(&self) -> Option<[u8; 32]> {
        self.non_bos_guard
            .get()
            .and_then(Dsv41NonBosGuardDevice::checkpoint_sha256)
    }

    pub fn set_non_bos_batch_contiguous(&self, start_pos: usize, nt: usize) -> (bool, bool) {
        self.non_bos_batch
            .borrow_mut()
            .set_contiguous(start_pos, nt)
    }

    pub fn set_non_bos_batch_positions(&self, positions: &[i32]) -> (bool, bool) {
        self.non_bos_batch.borrow_mut().set_positions(positions)
    }

    #[inline]
    pub fn non_bos_guarded_bias_dev(&self, layer_idx: usize) -> Option<CUdeviceptr> {
        let dev = self.non_bos_guard.get()?;
        if !dev.is_active() {
            return None;
        }
        dev.dev_bias_ptr(layer_idx)
    }

    #[inline]
    pub fn non_bos_bias_host_for_row(&self, layer_idx: usize, row_idx: usize) -> Option<&[f32]> {
        let dev = self.non_bos_guard.get()?;
        if !dev.is_active() {
            return None;
        }
        if !self.non_bos_batch.borrow().row_is_non_bos(row_idx) {
            return None;
        }
        dev.host_bias(layer_idx)
    }

    pub fn non_bos_subchunk_runs(&self, sub0: usize, sub_m: usize) -> Vec<(usize, usize, bool)> {
        self.non_bos_batch.borrow().subchunk_runs(sub0, sub_m)
    }

    #[inline]
    pub const fn shortlist_uses_q8_1(ty: GgmlType) -> bool {
        matches!(
            ty,
            GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::Q8_0 | GgmlType::Q4_K | GgmlType::Q4_0
        )
    }

    pub fn argmax_prob(
        &self,
        logits: CUdeviceptr,
        inv_temps: CUdeviceptr,
        scalar_inv_temp: f32,
        scratch: CUdeviceptr,
        layout: Dsv41ArgmaxProbScratchLayout,
        out_wire: CUdeviceptr,
        m: usize,
        vocab: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        if vocab == 0 {
            return Err("argmax_prob requires vocab > 0".to_string());
        }
        if layout.n_parts == 0 || layout.n_parts > 256 {
            return Err(format!(
                "argmax_prob requires n_parts in 1..=256, got {}",
                layout.n_parts
            ));
        }
        let grid_parts = to_u32_nonzero(layout.n_parts, "n_parts")?;
        let grid_m = to_u32_nonzero(m, "m")?;
        let mut l_p = logits;
        let mut it_p = inv_temps;
        let mut sc_it = scalar_inv_temp;
        let mut pm_p = scratch.wrapping_add(layout.part_max_off as u64);
        let mut ps_p = scratch.wrapping_add(layout.part_sum_off as u64);
        let mut pi_p = scratch.wrapping_add(layout.part_ids_off as u64);
        let mut pv_p = scratch.wrapping_add(layout.part_vals_off as u64);
        let mut out_p = out_wire;
        let mut m_i = to_i32(m, "m")?;
        let mut np_i = to_i32(layout.n_parts, "n_parts")?;
        let mut v_i = to_i32(vocab, "vocab")?;

        let mut p1 = [
            &mut l_p as *mut u64 as *mut c_void,
            &mut it_p as *mut u64 as *mut c_void,
            &mut sc_it as *mut f32 as *mut c_void,
            &mut pm_p as *mut u64 as *mut c_void,
            &mut ps_p as *mut u64 as *mut c_void,
            &mut pi_p as *mut u64 as *mut c_void,
            &mut pv_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut v_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_dsv41_argmax_prob_s1 ABI and validated scratch partitions.
        unsafe {
            self.argmax_prob_s1
                .launch((grid_parts, grid_m, 1), (256, 1, 1), 0, stream, &mut p1)?;
        }

        let mut p2 = [
            &mut pm_p as *mut u64 as *mut c_void,
            &mut ps_p as *mut u64 as *mut c_void,
            &mut pi_p as *mut u64 as *mut c_void,
            &mut pv_p as *mut u64 as *mut c_void,
            &mut it_p as *mut u64 as *mut c_void,
            &mut sc_it as *mut f32 as *mut c_void,
            &mut out_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut np_i as *mut i32 as *mut c_void,
            &mut v_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_dsv41_argmax_prob_s2 ABI and Dsv41ArgmaxProbWireDevice.
        unsafe {
            self.argmax_prob_s2
                .launch((grid_m, 1, 1), (256, 1, 1), 0, stream, &mut p2)
        }
    }

    pub fn argmax_id_4b(
        &self,
        logits: CUdeviceptr,
        scratch: CUdeviceptr,
        layout: Dsv41ArgmaxProbScratchLayout,
        out_ids: CUdeviceptr,
        m: usize,
        vocab: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        if vocab == 0 {
            return Err("argmax_id_4b requires vocab > 0".to_string());
        }
        if layout.n_parts == 0 || layout.n_parts > 256 {
            return Err(format!(
                "argmax_id_4b requires n_parts in 1..=256, got {}",
                layout.n_parts
            ));
        }
        let grid_parts = to_u32_nonzero(layout.n_parts, "n_parts")?;
        let grid_m = to_u32_nonzero(m, "m")?;
        let mut l_p = logits;
        let mut it_p: u64 = 0;
        let mut sc_it = 0.0f32;
        let mut pm_p = scratch.wrapping_add(layout.part_max_off as u64);
        let mut ps_p = scratch.wrapping_add(layout.part_sum_off as u64);
        let mut pi_p = scratch.wrapping_add(layout.part_ids_off as u64);
        let mut pv_p = scratch.wrapping_add(layout.part_vals_off as u64);
        let mut out_p = out_ids;
        let mut m_i = to_i32(m, "m")?;
        let mut np_i = to_i32(layout.n_parts, "n_parts")?;
        let mut v_i = to_i32(vocab, "vocab")?;

        let mut p1 = [
            &mut l_p as *mut u64 as *mut c_void,
            &mut it_p as *mut u64 as *mut c_void,
            &mut sc_it as *mut f32 as *mut c_void,
            &mut pm_p as *mut u64 as *mut c_void,
            &mut ps_p as *mut u64 as *mut c_void,
            &mut pi_p as *mut u64 as *mut c_void,
            &mut pv_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut v_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_dsv41_argmax_prob_s1 ABI and validated scratch partitions.
        unsafe {
            self.argmax_prob_s1
                .launch((grid_parts, grid_m, 1), (256, 1, 1), 0, stream, &mut p1)?;
        }

        let mut p2 = [
            &mut pi_p as *mut u64 as *mut c_void,
            &mut pv_p as *mut u64 as *mut c_void,
            &mut out_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut np_i as *mut i32 as *mut c_void,
            &mut v_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_dsv41_argmax_id_4b_s2 ABI with packed i32[m] output.
        unsafe {
            self.argmax_id_4b_s2
                .launch((grid_m, 1, 1), (256, 1, 1), 0, stream, &mut p2)
        }
    }

    pub fn add_cassette_bias_f32(
        &self,
        logits: CUdeviceptr,
        unit_bias: CUdeviceptr,
        row_betas: CUdeviceptr,
        nt: usize,
        n_exp: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if nt == 0 || n_exp == 0 || unit_bias == 0 || row_betas == 0 {
            return Ok(());
        }
        let total = nt
            .checked_mul(n_exp)
            .ok_or_else(|| "add_cassette_bias_f32 overflow".to_string())?;
        let grid_x = to_u32_nonzero(total.div_ceil(256), "grid_x")?;
        let mut l_p = logits;
        let mut ub_p = unit_bias;
        let mut rb_p = row_betas;
        let mut nt_i = to_i32(nt, "nt")?;
        let mut ne_i = to_i32(n_exp, "n_exp")?;
        let mut params = [
            &mut l_p as *mut u64 as *mut c_void,
            &mut ub_p as *mut u64 as *mut c_void,
            &mut rb_p as *mut u64 as *mut c_void,
            &mut nt_i as *mut i32 as *mut c_void,
            &mut ne_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_dsv41_add_cassette_bias_f32 ABI.
        unsafe {
            self.add_cassette_bias_f32
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn logits_topk64_z(
        &self,
        logits: CUdeviceptr,
        inv_temps: CUdeviceptr,
        scalar_inv_temp: f32,
        top_k_req: usize,
        scratch: CUdeviceptr,
        layout: Dsv41CompactLogitsScratchLayout,
        out_wire: CUdeviceptr,
        m: usize,
        vocab: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        if vocab == 0 {
            return Err("logits_topk64_z requires vocab > 0".to_string());
        }
        if layout.n_parts == 0 || layout.n_parts > 256 {
            return Err(format!(
                "logits_topk64_z requires n_parts in 1..=256, got {}",
                layout.n_parts
            ));
        }
        let grid_parts = to_u32_nonzero(layout.n_parts, "n_parts")?;
        let grid_m = to_u32_nonzero(m, "m")?;
        let top_k_clamped = top_k_req.clamp(1, DSV41_COMPACT_LOGITS_TOP_K);
        let mut l_p = logits;
        let mut it_p = inv_temps;
        let mut sc_it = scalar_inv_temp;
        let mut tk_i = to_i32(top_k_clamped, "top_k_req")?;
        let mut pm_p = scratch.wrapping_add(layout.part_max_off as u64);
        let mut ps_p = scratch.wrapping_add(layout.part_sum_off as u64);
        let mut pi_p = scratch.wrapping_add(layout.part_ids_off as u64);
        let mut pv_p = scratch.wrapping_add(layout.part_vals_off as u64);
        let mut out_p = out_wire;
        let mut m_i = to_i32(m, "m")?;
        let mut np_i = to_i32(layout.n_parts, "n_parts")?;
        let mut v_i = to_i32(vocab, "vocab")?;

        let mut p1 = [
            &mut l_p as *mut u64 as *mut c_void,
            &mut it_p as *mut u64 as *mut c_void,
            &mut sc_it as *mut f32 as *mut c_void,
            &mut tk_i as *mut i32 as *mut c_void,
            &mut pm_p as *mut u64 as *mut c_void,
            &mut ps_p as *mut u64 as *mut c_void,
            &mut pi_p as *mut u64 as *mut c_void,
            &mut pv_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut v_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_dsv41_logits_topk64_z_s1 ABI and validated scratch buffers.
        unsafe {
            self.logits_topk64_z_s1
                .launch((grid_parts, grid_m, 1), (256, 1, 1), 0, stream, &mut p1)?;
        }

        let mut p2 = [
            &mut pm_p as *mut u64 as *mut c_void,
            &mut ps_p as *mut u64 as *mut c_void,
            &mut pi_p as *mut u64 as *mut c_void,
            &mut pv_p as *mut u64 as *mut c_void,
            &mut it_p as *mut u64 as *mut c_void,
            &mut sc_it as *mut f32 as *mut c_void,
            &mut tk_i as *mut i32 as *mut c_void,
            &mut out_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut np_i as *mut i32 as *mut c_void,
            &mut v_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_dsv41_logits_topk64_z_s2 ABI and Dsv41CompactLogitsWireDevice.
        unsafe {
            self.logits_topk64_z_s2
                .launch((grid_m, 1, 1), (256, 1, 1), 0, stream, &mut p2)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn logits_hist1024(
        &self,
        logits: CUdeviceptr,
        inv_temps: CUdeviceptr,
        top_ps: CUdeviceptr,
        top_ks: CUdeviceptr,
        scalar_inv_temp: f32,
        scalar_top_p: f32,
        scalar_top_k: u32,
        scratch: CUdeviceptr,
        layout: Dsv41Hist1024ScratchLayout,
        out_wire: CUdeviceptr,
        m: usize,
        vocab: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        if vocab == 0 {
            return Err("logits_hist1024 requires vocab > 0".to_string());
        }
        if layout.n_parts == 0 || layout.n_parts > 256 {
            return Err(format!(
                "logits_hist1024 requires n_parts in 1..=256, got {}",
                layout.n_parts
            ));
        }
        let grid_parts = to_u32_nonzero(layout.n_parts, "n_parts")?;
        let grid_m = to_u32_nonzero(m, "m")?;
        let mut l_p = logits;
        let mut it_p = inv_temps;
        let mut tp_p = top_ps;
        let mut tk_p = top_ks;
        let mut sc_it = scalar_inv_temp;
        let mut sc_tp = scalar_top_p;
        let mut sc_tk = scalar_top_k;
        let mut pm_p = scratch.wrapping_add(layout.part_max_off as u64);
        let mut ps_p = scratch.wrapping_add(layout.part_sum_off as u64);
        let mut pi_p = scratch.wrapping_add(layout.part_best_id_off as u64);
        let mut out_p = out_wire;
        let mut m_i = to_i32(m, "m")?;
        let mut np_i = to_i32(layout.n_parts, "n_parts")?;
        let mut v_i = to_i32(vocab, "vocab")?;

        let mut p1 = [
            &mut l_p as *mut u64 as *mut c_void,
            &mut it_p as *mut u64 as *mut c_void,
            &mut sc_it as *mut f32 as *mut c_void,
            &mut pm_p as *mut u64 as *mut c_void,
            &mut ps_p as *mut u64 as *mut c_void,
            &mut pi_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut v_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_dsv41_logits_hist1024_s1 ABI and validated scratch partitions.
        unsafe {
            self.logits_hist1024_s1
                .launch((grid_parts, grid_m, 1), (256, 1, 1), 0, stream, &mut p1)?;
        }

        let mut p2 = [
            &mut l_p as *mut u64 as *mut c_void,
            &mut pm_p as *mut u64 as *mut c_void,
            &mut ps_p as *mut u64 as *mut c_void,
            &mut pi_p as *mut u64 as *mut c_void,
            &mut it_p as *mut u64 as *mut c_void,
            &mut tp_p as *mut u64 as *mut c_void,
            &mut tk_p as *mut u64 as *mut c_void,
            &mut sc_it as *mut f32 as *mut c_void,
            &mut sc_tp as *mut f32 as *mut c_void,
            &mut sc_tk as *mut u32 as *mut c_void,
            &mut out_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut np_i as *mut i32 as *mut c_void,
            &mut v_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_dsv41_logits_hist1024_s2 ABI and Dsv41Hist1024WireDevice.
        unsafe {
            self.logits_hist1024_s2
                .launch((grid_m, 1, 1), (256, 1, 1), 0, stream, &mut p2)
        }
    }

    fn launch_shortlist_common(
        func: &CudaFunction,
        label: &str,
        k_align: usize,
        w: CUdeviceptr,
        shortlist_ids: CUdeviceptr,
        x: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n_sub: usize,
        vocab_full: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n_sub == 0 {
            return Ok(());
        }
        if vocab_full == 0 || k == 0 {
            return Err(format!("{label} requires vocab_full > 0 and k > 0"));
        }
        if k_align > 1 && (k % k_align) != 0 {
            return Err(format!("{label} requires k % {k_align} == 0, got {k}"));
        }
        let grid_x = to_u32_nonzero(n_sub.div_ceil(4), "n_sub_blocks")?;
        let mut w_p = w;
        let mut ids_p = shortlist_ids;
        let mut x_p = x;
        let mut y_p = y;
        let mut m_i = to_i32(m, "m")?;
        let mut n_sub_i = to_i32(n_sub, "n_sub")?;
        let mut vf_i = to_i32(vocab_full, "vocab_full")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut ids_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut n_sub_i as *mut i32 as *mut c_void,
            &mut vf_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_dsv41_lm_head_shortlist_* ABI with validated K alignment and dims.
        unsafe { func.launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params) }
    }

    pub fn lm_head_shortlist_q5_k(
        &self,
        w: CUdeviceptr,
        shortlist_ids: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n_sub: usize,
        vocab_full: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        Self::launch_shortlist_common(
            &self.lm_head_shortlist_q5_k,
            DSV41_K_LM_HEAD_SHORTLIST_Q5_K,
            256,
            w,
            shortlist_ids,
            x_q8_1,
            y,
            m,
            n_sub,
            vocab_full,
            k,
            stream,
        )
    }

    pub fn lm_head_shortlist_q6_k(
        &self,
        w: CUdeviceptr,
        shortlist_ids: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n_sub: usize,
        vocab_full: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        Self::launch_shortlist_common(
            &self.lm_head_shortlist_q6_k,
            DSV41_K_LM_HEAD_SHORTLIST_Q6_K,
            256,
            w,
            shortlist_ids,
            x_q8_1,
            y,
            m,
            n_sub,
            vocab_full,
            k,
            stream,
        )
    }

    pub fn lm_head_shortlist_q8_0(
        &self,
        w: CUdeviceptr,
        shortlist_ids: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n_sub: usize,
        vocab_full: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        Self::launch_shortlist_common(
            &self.lm_head_shortlist_q8_0,
            DSV41_K_LM_HEAD_SHORTLIST_Q8_0,
            32,
            w,
            shortlist_ids,
            x_q8_1,
            y,
            m,
            n_sub,
            vocab_full,
            k,
            stream,
        )
    }

    pub fn lm_head_shortlist_q8_0_soa(
        &self,
        w: CUdeviceptr,
        shortlist_ids: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n_sub: usize,
        vocab_full: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        Self::launch_shortlist_common(
            &self.lm_head_shortlist_q8_0_soa,
            DSV41_K_LM_HEAD_SHORTLIST_Q8_0_SOA,
            32,
            w,
            shortlist_ids,
            x_q8_1,
            y,
            m,
            n_sub,
            vocab_full,
            k,
            stream,
        )
    }

    pub fn lm_head_shortlist_q4_k(
        &self,
        w: CUdeviceptr,
        shortlist_ids: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n_sub: usize,
        vocab_full: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        Self::launch_shortlist_common(
            &self.lm_head_shortlist_q4_k,
            DSV41_K_LM_HEAD_SHORTLIST_Q4_K,
            256,
            w,
            shortlist_ids,
            x_q8_1,
            y,
            m,
            n_sub,
            vocab_full,
            k,
            stream,
        )
    }

    pub fn lm_head_shortlist_q4_0(
        &self,
        w: CUdeviceptr,
        shortlist_ids: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n_sub: usize,
        vocab_full: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        Self::launch_shortlist_common(
            &self.lm_head_shortlist_q4_0,
            DSV41_K_LM_HEAD_SHORTLIST_Q4_0,
            32,
            w,
            shortlist_ids,
            x_q8_1,
            y,
            m,
            n_sub,
            vocab_full,
            k,
            stream,
        )
    }

    pub fn lm_head_shortlist_f16(
        &self,
        w: CUdeviceptr,
        shortlist_ids: CUdeviceptr,
        x_f32: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n_sub: usize,
        vocab_full: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        Self::launch_shortlist_common(
            &self.lm_head_shortlist_f16,
            DSV41_K_LM_HEAD_SHORTLIST_F16,
            1,
            w,
            shortlist_ids,
            x_f32,
            y,
            m,
            n_sub,
            vocab_full,
            k,
            stream,
        )
    }

    pub fn lm_head_shortlist_bf16(
        &self,
        w: CUdeviceptr,
        shortlist_ids: CUdeviceptr,
        x_f32: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n_sub: usize,
        vocab_full: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        Self::launch_shortlist_common(
            &self.lm_head_shortlist_bf16,
            DSV41_K_LM_HEAD_SHORTLIST_BF16,
            1,
            w,
            shortlist_ids,
            x_f32,
            y,
            m,
            n_sub,
            vocab_full,
            k,
            stream,
        )
    }

    pub fn lm_head_shortlist_f32(
        &self,
        w: CUdeviceptr,
        shortlist_ids: CUdeviceptr,
        x_f32: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n_sub: usize,
        vocab_full: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        Self::launch_shortlist_common(
            &self.lm_head_shortlist_f32,
            DSV41_K_LM_HEAD_SHORTLIST_F32,
            1,
            w,
            shortlist_ids,
            x_f32,
            y,
            m,
            n_sub,
            vocab_full,
            k,
            stream,
        )
    }

    pub fn lm_head_shortlist_dispatch(
        &self,
        ty: GgmlType,
        is_q8_0_soa: bool,
        w: CUdeviceptr,
        shortlist_ids: CUdeviceptr,
        x: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n_sub: usize,
        vocab_full: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        match ty {
            GgmlType::Q5_K => self.lm_head_shortlist_q5_k(w, shortlist_ids, x, y, m, n_sub, vocab_full, k, stream),
            GgmlType::Q6_K => self.lm_head_shortlist_q6_k(w, shortlist_ids, x, y, m, n_sub, vocab_full, k, stream),
            GgmlType::Q8_0 => {
                if is_q8_0_soa {
                    self.lm_head_shortlist_q8_0_soa(w, shortlist_ids, x, y, m, n_sub, vocab_full, k, stream)
                } else {
                    self.lm_head_shortlist_q8_0(w, shortlist_ids, x, y, m, n_sub, vocab_full, k, stream)
                }
            }
            GgmlType::Q4_K => self.lm_head_shortlist_q4_k(w, shortlist_ids, x, y, m, n_sub, vocab_full, k, stream),
            GgmlType::Q4_0 => self.lm_head_shortlist_q4_0(w, shortlist_ids, x, y, m, n_sub, vocab_full, k, stream),
            GgmlType::F16 => self.lm_head_shortlist_f16(w, shortlist_ids, x, y, m, n_sub, vocab_full, k, stream),
            GgmlType::BF16 => self.lm_head_shortlist_bf16(w, shortlist_ids, x, y, m, n_sub, vocab_full, k, stream),
            GgmlType::F32 => self.lm_head_shortlist_f32(w, shortlist_ids, x, y, m, n_sub, vocab_full, k, stream),
            other => Err(format!("unsupported shortlist lm_head dtype {other:?}")),
        }
    }
}
