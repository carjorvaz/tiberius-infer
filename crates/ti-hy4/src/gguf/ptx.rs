use std::ffi::c_void;
use std::path::{Path, PathBuf};

use ti_cuda::ffi::CUdeviceptr;
use ti_cuda::{CudaContext, CudaFunction, CudaModule, CudaStream};
use ti_format::gguf::GgmlType;

pub const HY4G_SMEM_CAP_BYTES: usize = 17_920;
pub const HY4G_BLOCK_Q8_1_BYTES: usize = 40;
pub const HY4G_TOPK64_PARTS: usize = 64;
pub const HY4G_TOPK64_K: usize = 64;
pub const HY4G_HIST1024_BINS: usize = 1024;
pub const HY4G_HIST1024_PARTS: usize = 64;
pub const HY4G_HIST1024_MAX_CANDS: usize = 2048;
pub const HY4G_HIST1024_RANGE_LOGITS: f32 = 16.0;
pub const HY4G_LOGITS_HIST1024_S1_SMEM_BYTES: u32 = 128;
pub const HY4G_LOGITS_HIST1024_S2_SMEM_BYTES: u32 = 8192;

pub const HY4G_K_LOGITS_TOPK64_S1: &str = "k_hy4g_logits_topk64_z_s1";
pub const HY4G_K_LOGITS_TOPK64_S2: &str = "k_hy4g_logits_topk64_z_s2";
pub const HY4G_K_LOGITS_HIST1024_S1: &str = "k_hy4g_logits_hist1024_s1";
pub const HY4G_K_LOGITS_HIST1024_S2: &str = "k_hy4g_logits_hist1024_s2";

pub const HY4G_SMEM_TABLE: &[(&str, usize)] = &[
    ("k_hy4g_rmsnorm_q8_1_f32", 32),
    ("k_hy4g_mla_prep_q_q8_0", 320),
    ("k_hy4g_mla_prep_q_generic", 1024),
    ("k_hy4g_mla_vup_gate_q8_0", 640),
    ("k_hy4g_mla_vup_gate_q4_k", 640),
    ("k_hy4g_mla_vup_gate_generic", 2048),
    ("k_hy4g_engram_apply_f32", 144),
    ("k_hy4g_idx_kvg_pool_write_f32", 2576),
    ("k_hy4g_idx_ivg_write_f32", 528),
    ("k_hy4g_dequant_iq4_xs_f16", 16),
    ("k_hy4g_dequant_iq4_xs_r4_f16", 16),
    ("k_hy4g_dequant_iq4_xs_soa16_f16", 16),
    ("k_hy4g_mla_swa_attn_tc_split", 13448),
    ("k_hy4g_dfly21_fuse012_prep_q8", 64),
    ("k_hy4g_dfly21_lc_cat_rmsnorm_q8", 64),
    ("k_hy4g_dfly21_conf_lc_f32", 32),
    ("k_hy4g_argmax_f32", 64),
    ("k_hy4g_logits_topk64_z_s1", 2120),
    ("k_hy4g_logits_topk64_z_s2", 864),
    ("k_hy4g_logits_hist1024_s1", 128),
    ("k_hy4g_logits_hist1024_s2", 8192),
];

pub fn validate_smem_caps() -> Result<(), String> {
    for &(name, bytes) in HY4G_SMEM_TABLE {
        if bytes > HY4G_SMEM_CAP_BYTES {
            return Err(format!(
                "hy4_gguf kernel `{name}` SMEM {bytes} B > cap {HY4G_SMEM_CAP_BYTES} B"
            ));
        }
    }
    Ok(())
}

#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default)]
pub struct Hy4gMoeGroupDesc {
    pub gate_ptr: u64,
    pub up_ptr: u64,
    pub down_ptr: u64,
    pub m_cnt: i32,
    pub mid_base: i32,
    pub tok_ids: [i32; 8],
    pub weights: [f32; 8],
}

const _: () = {
    assert!(core::mem::size_of::<Hy4gMoeGroupDesc>() == 96);
    assert!(core::mem::align_of::<Hy4gMoeGroupDesc>() == 8);
};

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct Hy4gCompactTopK64Wire {
    pub max_logit: f32,
    pub count: i32,
    pub sum_exp_all: f64,
    pub ids: [i32; HY4G_TOPK64_K],
    pub vals: [f32; HY4G_TOPK64_K],
}

impl Default for Hy4gCompactTopK64Wire {
    fn default() -> Self {
        Self {
            max_logit: f32::NEG_INFINITY,
            count: 0,
            sum_exp_all: 0.0,
            ids: [-1; HY4G_TOPK64_K],
            vals: [f32::NEG_INFINITY; HY4G_TOPK64_K],
        }
    }
}

impl Hy4gCompactTopK64Wire {
    pub fn to_pairs_and_z(&self, vocab_size: usize) -> (Vec<(usize, f32)>, f64) {
        let n = (self.count.max(0) as usize).min(HY4G_TOPK64_K);
        let mut pairs = Vec::with_capacity(n);
        for i in 0..n {
            let id = self.ids[i];
            let v = self.vals[i];
            if id >= 0 && (id as usize) < vocab_size && v.is_finite() {
                pairs.push((id as usize, v));
            }
        }
        let z = if self.sum_exp_all.is_finite() && self.sum_exp_all > 0.0 {
            self.sum_exp_all
        } else {
            0.0
        };
        (pairs, z)
    }
}

const _: () = {
    assert!(core::mem::size_of::<Hy4gCompactTopK64Wire>() == 528);
    assert!(core::mem::align_of::<Hy4gCompactTopK64Wire>() == 16);
};

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct Hy4gHist1024Wire {
    pub sum_exp_all: f64,
    pub log_z: f64,
    pub max_logit: f32,
    pub count: u32,
    pub overflow: u32,
    pub pad0: u32,
    pub ids: [i32; HY4G_HIST1024_MAX_CANDS],
    pub vals: [f32; HY4G_HIST1024_MAX_CANDS],
}

impl Default for Hy4gHist1024Wire {
    fn default() -> Self {
        Self {
            sum_exp_all: 0.0,
            log_z: 0.0,
            max_logit: f32::NEG_INFINITY,
            count: 0,
            overflow: 1,
            pad0: 0,
            ids: [-1; HY4G_HIST1024_MAX_CANDS],
            vals: [f32::NEG_INFINITY; HY4G_HIST1024_MAX_CANDS],
        }
    }
}

impl Hy4gHist1024Wire {
    #[inline]
    pub const fn is_overflow(&self) -> bool {
        self.overflow != 0 || self.count == 0 || self.count as usize > HY4G_HIST1024_MAX_CANDS
    }

    pub fn to_pairs_and_z(&self, vocab_size: usize) -> Option<(Vec<(usize, f32)>, f64)> {
        if self.is_overflow() || !self.sum_exp_all.is_finite() || self.sum_exp_all <= 0.0 {
            return None;
        }
        let n = (self.count as usize).min(HY4G_HIST1024_MAX_CANDS);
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

const _: () = {
    assert!(core::mem::size_of::<Hy4gHist1024Wire>() == 16_416);
    assert!(core::mem::align_of::<Hy4gHist1024Wire>() == 16);
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hy4gCompactLogitsScratchLayout {
    pub max_rows: usize,
    pub part_max_off: usize,
    pub part_sum_off: usize,
    pub part_ids_off: usize,
    pub part_vals_off: usize,
    pub total_bytes: usize,
}

impl Hy4gCompactLogitsScratchLayout {
    pub fn for_max_rows(max_rows: usize) -> Self {
        let align256 = |n: usize| (n + 255) & !255;
        let part_max_off = 0;
        let part_sum_off = align256(part_max_off + max_rows * HY4G_TOPK64_PARTS * 4);
        let part_ids_off = align256(part_sum_off + max_rows * HY4G_TOPK64_PARTS * 8);
        let part_vals_off =
            align256(part_ids_off + max_rows * HY4G_TOPK64_PARTS * HY4G_TOPK64_K * 4);
        let total_bytes =
            align256(part_vals_off + max_rows * HY4G_TOPK64_PARTS * HY4G_TOPK64_K * 4);
        Self {
            max_rows,
            part_max_off,
            part_sum_off,
            part_ids_off,
            part_vals_off,
            total_bytes,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hy4gHist1024ScratchLayout {
    pub max_rows: usize,
    pub part_max_off: usize,
    pub part_sum_off: usize,
    pub total_bytes: usize,
}

impl Hy4gHist1024ScratchLayout {
    pub fn for_max_rows(max_rows: usize) -> Self {
        let align256 = |n: usize| (n + 255) & !255;
        let part_max_off = 0;
        let part_sum_off = align256(part_max_off + max_rows * HY4G_HIST1024_PARTS * 4);
        let total_bytes = align256(part_sum_off + max_rows * HY4G_HIST1024_PARTS * 8);
        Self {
            max_rows,
            part_max_off,
            part_sum_off,
            total_bytes,
        }
    }
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hy4gMoeFmt {
    Q4K = 0,
    Q5K = 1,
    Q6K = 2,
    Iq4Xs = 3,
    Q8_0 = 4,
    Q4KSoa16 = 5,
    Q5KSoa16 = 6,
    Q6KSoa16 = 7,
    Iq4XsSoa16 = 8,
    F32 = 9,
    Q2K = 10,
    Q3K = 11,
    Q2KSoa16 = 12,
    Q3KSoa16 = 13,
}

impl Hy4gMoeFmt {
    pub fn from_ggml(dt: GgmlType, soa16: bool) -> Result<Self, String> {
        match (dt, soa16) {
            (GgmlType::Q4_K, false) => Ok(Self::Q4K),
            (GgmlType::Q5_K, false) => Ok(Self::Q5K),
            (GgmlType::Q6_K, false) => Ok(Self::Q6K),
            (GgmlType::IQ4_XS, false) => Ok(Self::Iq4Xs),
            (GgmlType::Q8_0, _) => Ok(Self::Q8_0),
            (GgmlType::Q4_K, true) => Ok(Self::Q4KSoa16),
            (GgmlType::Q5_K, true) => Ok(Self::Q5KSoa16),
            (GgmlType::Q6_K, true) => Ok(Self::Q6KSoa16),
            (GgmlType::IQ4_XS, true) => Ok(Self::Iq4XsSoa16),
            (GgmlType::F32, _) => Ok(Self::F32),
            (GgmlType::Q2_K, false) => Ok(Self::Q2K),
            (GgmlType::Q3_K, false) => Ok(Self::Q3K),
            (GgmlType::Q2_K, true) => Ok(Self::Q2KSoa16),
            (GgmlType::Q3_K, true) => Ok(Self::Q3KSoa16),
            _ => Err(format!("unsupported Hy4gMoeFmt dtype: {dt:?} (soa16={soa16})")),
        }
    }

    #[inline]
    pub fn needs_q8_1(self) -> bool {
        !matches!(self, Self::F32)
    }

    #[inline]
    pub fn supports_soa16(dt: GgmlType) -> bool {
        matches!(
            dt,
            GgmlType::Q2_K
                | GgmlType::Q3_K
                | GgmlType::Q4_K
                | GgmlType::Q5_K
                | GgmlType::Q6_K
                | GgmlType::IQ4_XS
        )
    }
}

pub fn load_or_compile_hy4_gguf_ptx() -> Result<Vec<u8>, String> {
    if let Ok(path) = std::env::var("TI_HY4_GGUF_PTX_PATH") {
        if !path.is_empty() {
            let p = PathBuf::from(&path);
            if p.is_file() {
                let bytes =
                    std::fs::read(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
                ti_cuda::ptx::audit_ptx_opcodes("hy4_gguf_sm75", &bytes)?;
                return Ok(bytes);
            }
        }
    }
    if let Ok(dir) = std::env::var("TI_PTX_DIR") {
        if !dir.is_empty() {
            let p = Path::new(&dir).join("hy4_gguf_sm75.ptx");
            if p.is_file() {
                let bytes =
                    std::fs::read(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
                ti_cuda::ptx::audit_ptx_opcodes("hy4_gguf_sm75", &bytes)?;
                return Ok(bytes);
            }
        }
    }
    if let Some(build_ptx) = option_env!("TI_HY4_GGUF_BUILD_PTX") {
        if !build_ptx.is_empty() {
            let p = Path::new(build_ptx);
            if p.is_file() {
                let bytes =
                    std::fs::read(p).map_err(|e| format!("read {}: {e}", p.display()))?;
                ti_cuda::ptx::audit_ptx_opcodes("hy4_gguf_sm75", &bytes)?;
                return Ok(bytes);
            }
        }
    }
    let cwd_ptx = Path::new("ptx_out/hy4_gguf_sm75.ptx");
    if cwd_ptx.is_file() {
        let bytes =
            std::fs::read(cwd_ptx).map_err(|e| format!("read {}: {e}", cwd_ptx.display()))?;
        ti_cuda::ptx::audit_ptx_opcodes("hy4_gguf_sm75", &bytes)?;
        return Ok(bytes);
    }
    let manifest_cu = Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/hy4_gguf_sm75.cu");
    ti_cuda::ptx::load_or_compile_disk_ptx("hy4_gguf_sm75", &manifest_cu, true)
}

#[inline]
fn div_ceil_u32(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

pub struct Hy4GgufPtx {
    _module: CudaModule,
    pub k_quantize_q8_1: CudaFunction,
    pub k_rmsnorm_q8_1: CudaFunction,
    pub k_replicate_hc: CudaFunction,
    pub k_embed_q8_0: CudaFunction,
    pub k_embed_bf16: CudaFunction,
    pub k_embed_f16: CudaFunction,
    pub k_embed_f32: CudaFunction,
    pub k_embed_kquant: CudaFunction,
    pub k_repack_q8_0_to_soa: CudaFunction,
    pub k_gemv_q8_0: CudaFunction,
    pub k_gemv_q8_0_soa: CudaFunction,
    pub k_gemv_q8_0_f32: CudaFunction,
    pub k_gemv_q8_0_soa_f32: CudaFunction,
    pub k_gemv_q2_k: CudaFunction,
    pub k_gemv_q3_k: CudaFunction,
    pub k_gemv_q4_k: CudaFunction,
    pub k_gemv_q5_k: CudaFunction,
    pub k_gemv_q6_k: CudaFunction,
    pub k_gemv_q4_0: CudaFunction,
    pub k_gemv_iq4_xs: CudaFunction,
    pub k_gemv_bf16: CudaFunction,
    pub k_gemv_f16: CudaFunction,
    pub k_gemv_f32: CudaFunction,
    pub k_dequant_q8_0_f16: CudaFunction,
    pub k_dequant_q8_0_soa_f16: CudaFunction,
    pub k_dequant_q2_k_f16: CudaFunction,
    pub k_dequant_q3_k_f16: CudaFunction,
    pub k_dequant_q4_k_f16: CudaFunction,
    pub k_dequant_q5_k_f16: CudaFunction,
    pub k_dequant_q6_k_f16: CudaFunction,
    pub k_dequant_q4_0_f16: CudaFunction,
    pub k_dequant_iq4_xs_f16: CudaFunction,
    pub k_dequant_bf16_f16: CudaFunction,
    pub k_dequant_f32_f16: CudaFunction,
    pub k_dequant_q8_0_r4_f16: CudaFunction,
    pub k_dequant_q2_k_r4_f16: CudaFunction,
    pub k_dequant_q3_k_r4_f16: CudaFunction,
    pub k_dequant_q4_k_r4_f16: CudaFunction,
    pub k_dequant_q5_k_r4_f16: CudaFunction,
    pub k_dequant_q6_k_r4_f16: CudaFunction,
    pub k_dequant_iq4_xs_r4_f16: CudaFunction,
    pub k_mla_prep_q_q8_0: CudaFunction,
    pub k_mla_prep_q_generic: CudaFunction,
    pub k_mla_vup_gate_q8_0: CudaFunction,
    pub k_mla_vup_gate_q4_k: CudaFunction,
    pub k_mla_vup_gate_generic: CudaFunction,
    pub k_mla_swa_attn_tc_split: CudaFunction,
    pub k_engram_rows: CudaFunction,
    pub k_engram_apply: CudaFunction,
    pub k_idx_kvg_pool_write: CudaFunction,
    pub k_idx_ivg_write: CudaFunction,
    pub k_router_topk_warp: CudaFunction,
    pub k_swiglu_clamp10: CudaFunction,
    pub k_swiglu_unclamped: CudaFunction,
    pub k_moe_reduce_pairs: CudaFunction,
    pub k_repack_q2_k_soa16: CudaFunction,
    pub k_repack_q3_k_soa16: CudaFunction,
    pub k_repack_q4_k_soa16: CudaFunction,
    pub k_repack_q5_k_soa16: CudaFunction,
    pub k_repack_q6_k_soa16: CudaFunction,
    pub k_repack_iq4_xs_soa16: CudaFunction,
    pub k_dequant_q2_k_soa16_f16: CudaFunction,
    pub k_dequant_q3_k_soa16_f16: CudaFunction,
    pub k_dequant_q4_k_soa16_f16: CudaFunction,
    pub k_dequant_q5_k_soa16_f16: CudaFunction,
    pub k_dequant_q6_k_soa16_f16: CudaFunction,
    pub k_dequant_iq4_xs_soa16_f16: CudaFunction,
    pub k_moe_grouped_gu_swiglu10: CudaFunction,
    pub k_moe_grouped_down_pairs: CudaFunction,
    pub k_dfly21_fuse012_prep_q8: CudaFunction,
    pub k_dfly21_fuse012_add: CudaFunction,
    pub k_dfly21_lc_cat_rmsnorm_q8: CudaFunction,
    pub k_dfly21_lc_scale_q8: CudaFunction,
    pub k_dfly21_conf_lc: CudaFunction,
    pub k_dfly21_add_out_proj_q8_0: CudaFunction,
    pub k_dfly21_add_out_proj_generic: CudaFunction,
    pub k_argmax: CudaFunction,
    pub k_logits_topk64_s1: CudaFunction,
    pub k_logits_topk64_s2: CudaFunction,
    pub k_logits_hist1024_s1: CudaFunction,
    pub k_logits_hist1024_s2: CudaFunction,
}

impl Hy4GgufPtx {
    pub fn load(ctx: &CudaContext) -> Result<Self, String> {
        validate_smem_caps()?;
        let ptx = load_or_compile_hy4_gguf_ptx()?;
        Self::from_ptx_bytes(ctx, &ptx)
    }

    pub fn from_ptx_bytes(ctx: &CudaContext, ptx: &[u8]) -> Result<Self, String> {
        validate_smem_caps()?;
        let module = ctx.load_ptx(ptx)?;
        Ok(Self {
            k_quantize_q8_1: module.function("k_hy4g_quantize_q8_1_f32")?,
            k_rmsnorm_q8_1: module.function("k_hy4g_rmsnorm_q8_1_f32")?,
            k_replicate_hc: module.function("k_hy4g_replicate_hc_f32")?,
            k_embed_q8_0: module.function("k_hy4g_embed_q8_0_f32")?,
            k_embed_bf16: module.function("k_hy4g_embed_bf16_f32")?,
            k_embed_f16: module.function("k_hy4g_embed_f16_f32")?,
            k_embed_f32: module.function("k_hy4g_embed_f32_f32")?,
            k_embed_kquant: module.function("k_hy4g_embed_kquant_f32")?,
            k_repack_q8_0_to_soa: module.function("k_hy4g_repack_q8_0_to_soa")?,
            k_gemv_q8_0: module.function("k_hy4g_gemv_q8_0_q8_1")?,
            k_gemv_q8_0_soa: module.function("k_hy4g_gemv_q8_0_soa_q8_1")?,
            k_gemv_q8_0_f32: module.function("k_hy4g_gemv_q8_0_f32")?,
            k_gemv_q8_0_soa_f32: module.function("k_hy4g_gemv_q8_0_soa_f32")?,
            k_gemv_q2_k: module.function("k_hy4g_gemv_q2_k_q8_1")?,
            k_gemv_q3_k: module.function("k_hy4g_gemv_q3_k_q8_1")?,
            k_gemv_q4_k: module.function("k_hy4g_gemv_q4_k_q8_1")?,
            k_gemv_q5_k: module.function("k_hy4g_gemv_q5_k_q8_1")?,
            k_gemv_q6_k: module.function("k_hy4g_gemv_q6_k_q8_1")?,
            k_gemv_q4_0: module.function("k_hy4g_gemv_q4_0_q8_1")?,
            k_gemv_iq4_xs: module.function("k_hy4g_gemv_iq4_xs_q8_1")?,
            k_gemv_bf16: module.function("k_hy4g_gemv_bf16_f32")?,
            k_gemv_f16: module.function("k_hy4g_gemv_f16_f32")?,
            k_gemv_f32: module.function("k_hy4g_gemv_f32_f32")?,
            k_dequant_q8_0_f16: module.function("k_hy4g_dequant_q8_0_f16")?,
            k_dequant_q8_0_soa_f16: module.function("k_hy4g_dequant_q8_0_soa_f16")?,
            k_dequant_q2_k_f16: module.function("k_hy4g_dequant_q2_k_f16")?,
            k_dequant_q3_k_f16: module.function("k_hy4g_dequant_q3_k_f16")?,
            k_dequant_q4_k_f16: module.function("k_hy4g_dequant_q4_k_f16")?,
            k_dequant_q5_k_f16: module.function("k_hy4g_dequant_q5_k_f16")?,
            k_dequant_q6_k_f16: module.function("k_hy4g_dequant_q6_k_f16")?,
            k_dequant_q4_0_f16: module.function("k_hy4g_dequant_q4_0_f16")?,
            k_dequant_iq4_xs_f16: module.function("k_hy4g_dequant_iq4_xs_f16")?,
            k_dequant_bf16_f16: module.function("k_hy4g_dequant_bf16_f16")?,
            k_dequant_f32_f16: module.function("k_hy4g_dequant_f32_f16")?,
            k_dequant_q8_0_r4_f16: module.function("k_hy4g_dequant_q8_0_r4_f16")?,
            k_dequant_q2_k_r4_f16: module.function("k_hy4g_dequant_q2_k_r4_f16")?,
            k_dequant_q3_k_r4_f16: module.function("k_hy4g_dequant_q3_k_r4_f16")?,
            k_dequant_q4_k_r4_f16: module.function("k_hy4g_dequant_q4_k_r4_f16")?,
            k_dequant_q5_k_r4_f16: module.function("k_hy4g_dequant_q5_k_r4_f16")?,
            k_dequant_q6_k_r4_f16: module.function("k_hy4g_dequant_q6_k_r4_f16")?,
            k_dequant_iq4_xs_r4_f16: module.function("k_hy4g_dequant_iq4_xs_r4_f16")?,
            k_mla_prep_q_q8_0: module.function("k_hy4g_mla_prep_q_q8_0")?,
            k_mla_prep_q_generic: module.function("k_hy4g_mla_prep_q_generic")?,
            k_mla_vup_gate_q8_0: module.function("k_hy4g_mla_vup_gate_q8_0")?,
            k_mla_vup_gate_q4_k: module.function("k_hy4g_mla_vup_gate_q4_k")?,
            k_mla_vup_gate_generic: module.function("k_hy4g_mla_vup_gate_generic")?,
            k_mla_swa_attn_tc_split: module.function("k_hy4g_mla_swa_attn_tc_split")?,
            k_engram_rows: module.function("k_hy4g_engram_rows_f32")?,
            k_engram_apply: module.function("k_hy4g_engram_apply_f32")?,
            k_idx_kvg_pool_write: module.function("k_hy4g_idx_kvg_pool_write_f32")?,
            k_idx_ivg_write: module.function("k_hy4g_idx_ivg_write_f32")?,
            k_router_topk_warp: module.function("k_hy4g_router_topk_warp")?,
            k_swiglu_clamp10: module.function("k_hy4g_swiglu_clamp10_f32")?,
            k_swiglu_unclamped: module.function("k_hy4g_swiglu_unclamped_f32")?,
            k_moe_reduce_pairs: module.function("k_hy4g_moe_reduce_pairs_f32")?,
            k_repack_q2_k_soa16: module.function("k_hy4g_repack_q2_k_soa16")?,
            k_repack_q3_k_soa16: module.function("k_hy4g_repack_q3_k_soa16")?,
            k_repack_q4_k_soa16: module.function("k_hy4g_repack_q4_k_soa16")?,
            k_repack_q5_k_soa16: module.function("k_hy4g_repack_q5_k_soa16")?,
            k_repack_q6_k_soa16: module.function("k_hy4g_repack_q6_k_soa16")?,
            k_repack_iq4_xs_soa16: module.function("k_hy4g_repack_iq4_xs_soa16")?,
            k_dequant_q2_k_soa16_f16: module.function("k_hy4g_dequant_q2_k_soa16_f16")?,
            k_dequant_q3_k_soa16_f16: module.function("k_hy4g_dequant_q3_k_soa16_f16")?,
            k_dequant_q4_k_soa16_f16: module.function("k_hy4g_dequant_q4_k_soa16_f16")?,
            k_dequant_q5_k_soa16_f16: module.function("k_hy4g_dequant_q5_k_soa16_f16")?,
            k_dequant_q6_k_soa16_f16: module.function("k_hy4g_dequant_q6_k_soa16_f16")?,
            k_dequant_iq4_xs_soa16_f16: module.function("k_hy4g_dequant_iq4_xs_soa16_f16")?,
            k_moe_grouped_gu_swiglu10: module.function("k_hy4g_moe_grouped_gu_swiglu10")?,
            k_moe_grouped_down_pairs: module.function("k_hy4g_moe_grouped_down_pairs")?,
            k_dfly21_fuse012_prep_q8: module.function("k_hy4g_dfly21_fuse012_prep_q8")?,
            k_dfly21_fuse012_add: module.function("k_hy4g_dfly21_fuse012_add")?,
            k_dfly21_lc_cat_rmsnorm_q8: module.function("k_hy4g_dfly21_lc_cat_rmsnorm_q8")?,
            k_dfly21_lc_scale_q8: module.function("k_hy4g_dfly21_lc_scale_q8")?,
            k_dfly21_conf_lc: module.function("k_hy4g_dfly21_conf_lc_f32")?,
            k_dfly21_add_out_proj_q8_0: module.function("k_hy4g_dfly21_add_out_proj_q8_0")?,
            k_dfly21_add_out_proj_generic: module.function("k_hy4g_dfly21_add_out_proj_generic")?,
            k_argmax: module.function("k_hy4g_argmax_f32")?,
            k_logits_topk64_s1: module.function(HY4G_K_LOGITS_TOPK64_S1)?,
            k_logits_topk64_s2: module.function(HY4G_K_LOGITS_TOPK64_S2)?,
            k_logits_hist1024_s1: module.function(HY4G_K_LOGITS_HIST1024_S1)?,
            k_logits_hist1024_s2: module.function(HY4G_K_LOGITS_HIST1024_S2)?,
            _module: module,
        })
    }

    pub fn quantize_q8_1(
        &self,
        x_ptr: CUdeviceptr,
        out_q8_ptr: CUdeviceptr,
        m: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || k == 0 {
            return Ok(());
        }
        if (k & 31) != 0 {
            return Err(format!("quantize_q8_1: K ({k}) must be a multiple of 32"));
        }
        let total_blks = m * (k >> 5);
        let (mut px, mut po, mut m_i, mut k_i) = (x_ptr, out_q8_ptr, m as i32, k as i32);
        // SAFETY: x_ptr holds m*k f32 elements and out_q8_ptr holds m*(k/32)*40 bytes.
        unsafe {
            self.k_quantize_q8_1.launch(
                (div_ceil_u32(total_blks, 8), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut px as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_q8_1(
        &self,
        x_ptr: CUdeviceptr,
        w_ptr: CUdeviceptr,
        out_f32_opt: CUdeviceptr,
        out_q8_ptr: CUdeviceptr,
        m: usize,
        d: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        if (d & 31) != 0 {
            return Err(format!("rmsnorm_q8_1: D ({d}) must be a multiple of 32"));
        }
        let (mut px, mut pw, mut pof, mut poq) = (x_ptr, w_ptr, out_f32_opt, out_q8_ptr);
        let (mut m_i, mut d_i, mut eps_f) = (m as i32, d as i32, eps);
        // SAFETY: x_ptr, w_ptr, optional out_f32_opt, and out_q8_ptr cover m rows of d elements.
        unsafe {
            self.k_rmsnorm_q8_1.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut pof as *mut _ as *mut c_void,
                    &mut poq as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut eps_f as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub fn replicate_hc(
        &self,
        src_ptr: CUdeviceptr,
        dst_ptr: CUdeviceptr,
        m: usize,
        hid: usize,
        n_streams: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        let (mut ps, mut pd, mut m_i, mut h_i, mut ns_i) =
            (src_ptr, dst_ptr, m as i32, hid as i32, n_streams as i32);
        // SAFETY: src_ptr holds m*hid f32 and dst_ptr holds m*n_streams*hid f32.
        unsafe {
            self.k_replicate_hc.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut ps as *mut _ as *mut c_void,
                    &mut pd as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut h_i as *mut _ as *mut c_void,
                    &mut ns_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn embed_lookup(
        &self,
        dtype: GgmlType,
        w_ptr: CUdeviceptr,
        ids_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        m: usize,
        hid: usize,
        n_streams: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        let (mut pw, mut pi, mut po) = (w_ptr, ids_ptr, out_ptr);
        let (mut m_i, mut h_i, mut ns_i) = (m as i32, hid as i32, n_streams as i32);
        match dtype {
            GgmlType::Q8_0 | GgmlType::BF16 | GgmlType::F16 | GgmlType::F32 => {
                let func = match dtype {
                    GgmlType::Q8_0 => &self.k_embed_q8_0,
                    GgmlType::BF16 => &self.k_embed_bf16,
                    GgmlType::F16 => &self.k_embed_f16,
                    GgmlType::F32 => &self.k_embed_f32,
                    _ => unreachable!(),
                };
                // SAFETY: w_ptr matches dtype with valid ids in ids_ptr and out_ptr holds m*n_streams*hid f32.
                unsafe {
                    func.launch(
                        (m as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut [
                            &mut pw as *mut _ as *mut c_void,
                            &mut pi as *mut _ as *mut c_void,
                            &mut po as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut h_i as *mut _ as *mut c_void,
                            &mut ns_i as *mut _ as *mut c_void,
                        ],
                    )
                }
            }
            GgmlType::Q2_K | GgmlType::Q3_K | GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K => {
                let mut qkind: i32 = match dtype {
                    GgmlType::Q2_K => 2,
                    GgmlType::Q3_K => 3,
                    GgmlType::Q4_K => 4,
                    GgmlType::Q5_K => 5,
                    GgmlType::Q6_K => 6,
                    _ => unreachable!(),
                };
                // SAFETY: w_ptr matches K-quant dtype with valid ids in ids_ptr and out_ptr holds m*n_streams*hid f32.
                unsafe {
                    self.k_embed_kquant.launch(
                        (m as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut [
                            &mut pw as *mut _ as *mut c_void,
                            &mut pi as *mut _ as *mut c_void,
                            &mut po as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut h_i as *mut _ as *mut c_void,
                            &mut ns_i as *mut _ as *mut c_void,
                            &mut qkind as *mut _ as *mut c_void,
                        ],
                    )
                }
            }
            other => Err(format!("embed_lookup: unsupported dtype {other:?}")),
        }
    }

    pub fn repack_q8_0_to_soa(
        &self,
        src_ptr: CUdeviceptr,
        dst_ptr: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if (k & 31) != 0 {
            return Err(format!("repack_q8_0_to_soa: K ({k}) must be multiple of 32"));
        }
        let total = n * (k >> 5);
        let (mut ps, mut pd, mut n_i, mut k_i) = (src_ptr, dst_ptr, n as i32, k as i32);
        // SAFETY: src_ptr and dst_ptr hold n*(k/32)*34 bytes each and do not alias.
        unsafe {
            self.k_repack_q8_0_to_soa.launch(
                (div_ceil_u32(total, 8), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut ps as *mut _ as *mut c_void,
                    &mut pd as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_quant_q8_1(
        &self,
        dtype: GgmlType,
        is_soa: bool,
        w_ptr: CUdeviceptr,
        x_q8_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        let func = match (dtype, is_soa) {
            (GgmlType::Q8_0, false) => &self.k_gemv_q8_0,
            (GgmlType::Q8_0, true) => &self.k_gemv_q8_0_soa,
            (GgmlType::Q2_K, false) => &self.k_gemv_q2_k,
            (GgmlType::Q3_K, false) => &self.k_gemv_q3_k,
            (GgmlType::Q4_K, false) => &self.k_gemv_q4_k,
            (GgmlType::Q5_K, false) => &self.k_gemv_q5_k,
            (GgmlType::Q6_K, false) => &self.k_gemv_q6_k,
            (GgmlType::Q4_0, false) => &self.k_gemv_q4_0,
            (GgmlType::IQ4_XS, false) => &self.k_gemv_iq4_xs,
            _ => {
                return Err(format!(
                    "gemv_quant_q8_1: unsupported dtype {dtype:?} (soa={is_soa})"
                ))
            }
        };
        let (mut pw, mut px, mut py) = (w_ptr, x_q8_ptr, y_ptr);
        let (mut m_i, mut n_i, mut k_i) = (m as i32, n as i32, k as i32);
        // SAFETY: w_ptr, x_q8_ptr, and y_ptr match dtype, m, n, k dimensions.
        unsafe {
            func.launch(
                (div_ceil_u32(n, 8), div_ceil_u32(m, 4), 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut pw as *mut _ as *mut c_void,
                    &mut px as *mut _ as *mut c_void,
                    &mut py as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q8_0_f32(
        &self,
        is_soa: bool,
        w_ptr: CUdeviceptr,
        x_f32_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        if (k & 31) != 0 {
            return Err(format!("gemv_q8_0_f32: K ({k}) must be multiple of 32"));
        }
        let func = if is_soa {
            &self.k_gemv_q8_0_soa_f32
        } else {
            &self.k_gemv_q8_0_f32
        };
        let (mut pw, mut px, mut py) = (w_ptr, x_f32_ptr, y_ptr);
        let (mut m_i, mut n_i, mut k_i) = (m as i32, n as i32, k as i32);
        // SAFETY: w_ptr holds Q8_0 (or Q8_0 SoA) [n, k], x_f32_ptr holds [m, k] f32, y_ptr holds [m, n] f32.
        unsafe {
            func.launch(
                (div_ceil_u32(n, 8), div_ceil_u32(m, 4), 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut pw as *mut _ as *mut c_void,
                    &mut px as *mut _ as *mut c_void,
                    &mut py as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_float_f32(
        &self,
        dtype: GgmlType,
        w_ptr: CUdeviceptr,
        x_f32_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        if (k & 3) != 0 {
            return Err(format!("gemv_float_f32: K ({k}) must be multiple of 4"));
        }
        let (func, gy) = match dtype {
            GgmlType::BF16 => (&self.k_gemv_bf16, div_ceil_u32(m, 8)),
            GgmlType::F16 => (&self.k_gemv_f16, div_ceil_u32(m, 4)),
            GgmlType::F32 => (&self.k_gemv_f32, div_ceil_u32(m, 4)),
            other => return Err(format!("gemv_float_f32: unsupported dtype {other:?}")),
        };
        let (mut pw, mut px, mut py) = (w_ptr, x_f32_ptr, y_ptr);
        let (mut m_i, mut n_i, mut k_i) = (m as i32, n as i32, k as i32);
        // SAFETY: w_ptr, x_f32_ptr, and y_ptr match dtype, m, n, k dimensions.
        unsafe {
            func.launch(
                (div_ceil_u32(n, 8), gy, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut pw as *mut _ as *mut c_void,
                    &mut px as *mut _ as *mut c_void,
                    &mut py as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dequant_to_f16(
        &self,
        dtype: GgmlType,
        is_soa: bool,
        w_ptr: CUdeviceptr,
        dst_f16_ptr: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        match (dtype, is_soa) {
            (GgmlType::BF16, _) | (GgmlType::F32, _) => {
                let elems = n * k;
                let (mut pw, mut pd, mut n_i) = (w_ptr, dst_f16_ptr, elems as i32);
                let func = if dtype == GgmlType::BF16 {
                    &self.k_dequant_bf16_f16
                } else {
                    &self.k_dequant_f32_f16
                };
                // SAFETY: w_ptr holds n*k elements of dtype and dst_f16_ptr holds n*k f16 elements.
                unsafe {
                    func.launch(
                        (div_ceil_u32(elems, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut [
                            &mut pw as *mut _ as *mut c_void,
                            &mut pd as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                        ],
                    )
                }
            }
            (GgmlType::F16, _) => {
                if w_ptr == dst_f16_ptr {
                    Ok(())
                } else {
                    Err("dequant_to_f16: F16 weights are already FP16; pass w_ptr directly".to_string())
                }
            }
            (GgmlType::Q8_0, _) | (GgmlType::Q4_0, _) => {
                let total = n * (k >> 5);
                let func = match (dtype, is_soa) {
                    (GgmlType::Q8_0, false) => &self.k_dequant_q8_0_f16,
                    (GgmlType::Q8_0, true) => &self.k_dequant_q8_0_soa_f16,
                    (GgmlType::Q4_0, _) => &self.k_dequant_q4_0_f16,
                    _ => unreachable!(),
                };
                let (mut pw, mut pd, mut n_i, mut k_i) = (w_ptr, dst_f16_ptr, n as i32, k as i32);
                // SAFETY: w_ptr holds quantized [n, k] weights and dst_f16_ptr holds n*k f16 elements.
                unsafe {
                    func.launch(
                        (div_ceil_u32(total, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut [
                            &mut pw as *mut _ as *mut c_void,
                            &mut pd as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                }
            }
            (
                GgmlType::Q2_K
                | GgmlType::Q3_K
                | GgmlType::Q4_K
                | GgmlType::Q5_K
                | GgmlType::Q6_K
                | GgmlType::IQ4_XS,
                false,
            ) => {
                let total = n * (k >> 8);
                let func = match dtype {
                    GgmlType::Q2_K => &self.k_dequant_q2_k_f16,
                    GgmlType::Q3_K => &self.k_dequant_q3_k_f16,
                    GgmlType::Q4_K => &self.k_dequant_q4_k_f16,
                    GgmlType::Q5_K => &self.k_dequant_q5_k_f16,
                    GgmlType::Q6_K => &self.k_dequant_q6_k_f16,
                    GgmlType::IQ4_XS => &self.k_dequant_iq4_xs_f16,
                    _ => unreachable!(),
                };
                let (mut pw, mut pd, mut n_i, mut k_i) = (w_ptr, dst_f16_ptr, n as i32, k as i32);
                // SAFETY: w_ptr holds superblock-quantized [n, k] weights and dst_f16_ptr holds n*k f16 elements.
                unsafe {
                    func.launch(
                        (div_ceil_u32(total, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut [
                            &mut pw as *mut _ as *mut c_void,
                            &mut pd as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                }
            }
            (
                GgmlType::Q2_K
                | GgmlType::Q3_K
                | GgmlType::Q4_K
                | GgmlType::Q5_K
                | GgmlType::Q6_K
                | GgmlType::IQ4_XS,
                true,
            ) => {
                let func = match dtype {
                    GgmlType::Q2_K => &self.k_dequant_q2_k_soa16_f16,
                    GgmlType::Q3_K => &self.k_dequant_q3_k_soa16_f16,
                    GgmlType::Q4_K => &self.k_dequant_q4_k_soa16_f16,
                    GgmlType::Q5_K => &self.k_dequant_q5_k_soa16_f16,
                    GgmlType::Q6_K => &self.k_dequant_q6_k_soa16_f16,
                    GgmlType::IQ4_XS => &self.k_dequant_iq4_xs_soa16_f16,
                    _ => unreachable!(),
                };
                let (mut pw, mut pd, mut n_i, mut k_i) = (w_ptr, dst_f16_ptr, n as i32, k as i32);
                // SAFETY: w_ptr holds SoA16 [n, k] weights (n%16==0, k%256==0) and dst_f16_ptr holds n*k f16.
                unsafe {
                    func.launch(
                        (div_ceil_u32(n, 16), (k >> 8) as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut [
                            &mut pw as *mut _ as *mut c_void,
                            &mut pd as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                }
            }
            _ => Err(format!(
                "dequant_to_f16: unsupported dtype {dtype:?} (soa={is_soa})"
            )),
        }
    }

    pub fn dequant_r4_to_f16(
        &self,
        dtype: GgmlType,
        w_r4_ptr: CUdeviceptr,
        dst_f16_ptr: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        let (func, nb) = match dtype {
            GgmlType::Q8_0 => {
                if k % 32 != 0 {
                    return Err(format!("dequant_r4_to_f16 Q8_0 k={k} not multiple of 32"));
                }
                (&self.k_dequant_q8_0_r4_f16, k >> 5)
            }
            GgmlType::Q2_K => {
                if k % 256 != 0 {
                    return Err(format!("dequant_r4_to_f16 Q2_K k={k} not multiple of 256"));
                }
                (&self.k_dequant_q2_k_r4_f16, k >> 8)
            }
            GgmlType::Q3_K => {
                if k % 256 != 0 {
                    return Err(format!("dequant_r4_to_f16 Q3_K k={k} not multiple of 256"));
                }
                (&self.k_dequant_q3_k_r4_f16, k >> 8)
            }
            GgmlType::Q4_K => {
                if k % 256 != 0 {
                    return Err(format!("dequant_r4_to_f16 Q4_K k={k} not multiple of 256"));
                }
                (&self.k_dequant_q4_k_r4_f16, k >> 8)
            }
            GgmlType::Q5_K => {
                if k % 256 != 0 {
                    return Err(format!("dequant_r4_to_f16 Q5_K k={k} not multiple of 256"));
                }
                (&self.k_dequant_q5_k_r4_f16, k >> 8)
            }
            GgmlType::Q6_K => {
                if k % 256 != 0 {
                    return Err(format!("dequant_r4_to_f16 Q6_K k={k} not multiple of 256"));
                }
                (&self.k_dequant_q6_k_r4_f16, k >> 8)
            }
            GgmlType::IQ4_XS => {
                if k % 256 != 0 {
                    return Err(format!("dequant_r4_to_f16 IQ4_XS k={k} not multiple of 256"));
                }
                (&self.k_dequant_iq4_xs_r4_f16, k >> 8)
            }
            _ => {
                return Err(format!("dequant_r4_to_f16: unsupported dtype {dtype:?}"));
            }
        };
        let (mut pw, mut pd, mut n_i, mut k_i) = (w_r4_ptr, dst_f16_ptr, n as i32, k as i32);
        // SAFETY: w_r4_ptr holds R4-packed [n, k] weights and dst_f16_ptr holds n*k f16 elements.
        unsafe {
            func.launch(
                (div_ceil_u32(n, 8), nb as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut pw as *mut _ as *mut c_void,
                    &mut pd as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mla_prep_q(
        &self,
        kb_dtype: GgmlType,
        q_b_ptr: CUdeviceptr,
        k_b_ptr: CUdeviceptr,
        pos_ptr: CUdeviceptr,
        q_abs_ptr: CUdeviceptr,
        m: usize,
        nh: usize,
        qk_nope: usize,
        kv_lora: usize,
        theta: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        let (mut pq, mut pk, mut pp, mut po) = (q_b_ptr, k_b_ptr, pos_ptr, q_abs_ptr);
        let (mut m_i, mut nh_i, mut qn_i, mut kvl_i, mut th_f) = (
            m as i32,
            nh as i32,
            qk_nope as i32,
            kv_lora as i32,
            theta,
        );
        match kb_dtype {
            GgmlType::Q8_0 => {
                // SAFETY: q_b, k_b(Q8_0), pos, and q_abs match [m, nh, qk_nope+64] / [nh, kv_lora, qk_nope].
                unsafe {
                    self.k_mla_prep_q_q8_0.launch(
                        (nh as u32, m as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut [
                            &mut pq as *mut _ as *mut c_void,
                            &mut pk as *mut _ as *mut c_void,
                            &mut pp as *mut _ as *mut c_void,
                            &mut po as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut nh_i as *mut _ as *mut c_void,
                            &mut qn_i as *mut _ as *mut c_void,
                            &mut kvl_i as *mut _ as *mut c_void,
                            &mut th_f as *mut _ as *mut c_void,
                        ],
                    )
                }
            }
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => {
                let mut kind: i32 = match kb_dtype {
                    GgmlType::F32 => 0,
                    GgmlType::F16 => 1,
                    GgmlType::BF16 => 2,
                    _ => unreachable!(),
                };
                // SAFETY: q_b, k_b(generic float), pos, and q_abs match [m, nh, qk_nope+64] / [nh, kv_lora, qk_nope].
                unsafe {
                    self.k_mla_prep_q_generic.launch(
                        (nh as u32, m as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut [
                            &mut pq as *mut _ as *mut c_void,
                            &mut pk as *mut _ as *mut c_void,
                            &mut pp as *mut _ as *mut c_void,
                            &mut po as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut nh_i as *mut _ as *mut c_void,
                            &mut qn_i as *mut _ as *mut c_void,
                            &mut kvl_i as *mut _ as *mut c_void,
                            &mut th_f as *mut _ as *mut c_void,
                            &mut kind as *mut _ as *mut c_void,
                        ],
                    )
                }
            }
            other => Err(format!("mla_prep_q: unsupported k_b dtype {other:?}")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mla_vup_gate(
        &self,
        vb_dtype: GgmlType,
        ctx_ptr: CUdeviceptr,
        v_b_ptr: CUdeviceptr,
        gate_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        m: usize,
        nh: usize,
        v_head: usize,
        kv_lora: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        let (mut pc, mut pv, mut pg, mut po) = (ctx_ptr, v_b_ptr, gate_ptr, out_ptr);
        let (mut m_i, mut nh_i, mut vh_i, mut kvl_i) =
            (m as i32, nh as i32, v_head as i32, kv_lora as i32);
        match vb_dtype {
            GgmlType::Q8_0 | GgmlType::Q4_K => {
                let func = if vb_dtype == GgmlType::Q8_0 {
                    &self.k_mla_vup_gate_q8_0
                } else {
                    &self.k_mla_vup_gate_q4_k
                };
                // SAFETY: ctx, v_b, gate, and out cover [m, nh, kv_lora] / [nh, v_head, kv_lora] / [m, nh, v_head].
                unsafe {
                    func.launch(
                        (nh as u32, m as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut [
                            &mut pc as *mut _ as *mut c_void,
                            &mut pv as *mut _ as *mut c_void,
                            &mut pg as *mut _ as *mut c_void,
                            &mut po as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut nh_i as *mut _ as *mut c_void,
                            &mut vh_i as *mut _ as *mut c_void,
                            &mut kvl_i as *mut _ as *mut c_void,
                        ],
                    )
                }
            }
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => {
                let mut kind: i32 = match vb_dtype {
                    GgmlType::F32 => 0,
                    GgmlType::F16 => 1,
                    GgmlType::BF16 => 2,
                    _ => unreachable!(),
                };
                // SAFETY: ctx, v_b, gate, and out cover [m, nh, kv_lora] / [nh, v_head, kv_lora] / [m, nh, v_head].
                unsafe {
                    self.k_mla_vup_gate_generic.launch(
                        (nh as u32, m as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut [
                            &mut pc as *mut _ as *mut c_void,
                            &mut pv as *mut _ as *mut c_void,
                            &mut pg as *mut _ as *mut c_void,
                            &mut po as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut nh_i as *mut _ as *mut c_void,
                            &mut vh_i as *mut _ as *mut c_void,
                            &mut kvl_i as *mut _ as *mut c_void,
                            &mut kind as *mut _ as *mut c_void,
                        ],
                    )
                }
            }
            other => Err(format!("mla_vup_gate: unsupported v_b dtype {other:?}")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mla_swa_attn_tc_split(
        &self,
        qa_ptr: CUdeviceptr,
        cache_ptr: CUdeviceptr,
        sinks_ptr: CUdeviceptr,
        out_ctx_ptr: CUdeviceptr,
        part_acc_ptr: CUdeviceptr,
        part_m_ptr: CUdeviceptr,
        part_l_ptr: CUdeviceptr,
        swa_rings_ptr: CUdeviceptr,
        seq_lens_ptr: CUdeviceptr,
        window: usize,
        ring_cap: usize,
        kv_q8: bool,
        fp16_round: bool,
        nh: usize,
        m: usize,
        split_kv: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || nh == 0 || split_kv == 0 {
            return Ok(());
        }
        if ring_cap < window || window == 0 {
            return Err(format!(
                "mla_swa_attn_tc_split: invalid window={window} ring_cap={ring_cap}"
            ));
        }
        let (mut pqa, mut pcache, mut psinks, mut pctx, mut pacc, mut pm, mut pl, mut prings, mut psl) = (
            qa_ptr,
            cache_ptr,
            sinks_ptr,
            out_ctx_ptr,
            part_acc_ptr,
            part_m_ptr,
            part_l_ptr,
            swa_rings_ptr,
            seq_lens_ptr,
        );
        let (mut win_i, mut rcap_i, mut kvq8_i, mut fpr_i, mut nh_i, mut m_i, mut skv_i) = (
            window as i32,
            ring_cap as i32,
            i32::from(kv_q8),
            i32::from(fp16_round),
            nh as i32,
            m as i32,
            split_kv as i32,
        );
        let grid_h = div_ceil_u32(nh, 16);
        // SAFETY: qa, cache (strided by ring_cap), sinks, out_ctx, partial accumulators, swa_rings, and seq_lens cover m tokens.
        unsafe {
            self.k_mla_swa_attn_tc_split.launch(
                (grid_h, split_kv as u32, m as u32),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut pqa as *mut _ as *mut c_void,
                    &mut pcache as *mut _ as *mut c_void,
                    &mut psinks as *mut _ as *mut c_void,
                    &mut pctx as *mut _ as *mut c_void,
                    &mut pacc as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pl as *mut _ as *mut c_void,
                    &mut prings as *mut _ as *mut c_void,
                    &mut psl as *mut _ as *mut c_void,
                    &mut win_i as *mut _ as *mut c_void,
                    &mut rcap_i as *mut _ as *mut c_void,
                    &mut kvq8_i as *mut _ as *mut c_void,
                    &mut fpr_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut skv_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn engram_rows(
        &self,
        raw_f32_ptr: CUdeviceptr,
        lnw_ptr: CUdeviceptr,
        valid_ptr: CUdeviceptr,
        er_out_ptr: CUdeviceptr,
        m: usize,
        n_cols: usize,
        ple_dim: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        let (mut pr, mut pl, mut pv, mut po) = (raw_f32_ptr, lnw_ptr, valid_ptr, er_out_ptr);
        let (mut m_i, mut nc_i, mut pd_i) = (m as i32, n_cols as i32, ple_dim as i32);
        // SAFETY: raw_f32, lnw, valid, and er_out cover m rows of n_cols*ple_dim.
        unsafe {
            self.k_engram_rows.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut pr as *mut _ as *mut c_void,
                    &mut pl as *mut _ as *mut c_void,
                    &mut pv as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut nc_i as *mut _ as *mut c_void,
                    &mut pd_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn engram_apply(
        &self,
        x_ptr: CUdeviceptr,
        kv_tok_major_ptr: CUdeviceptr,
        kvb_ptr: CUdeviceptr,
        egate_ptr: CUdeviceptr,
        pre_gamma_ptr: CUdeviceptr,
        hcs_ptr: CUdeviceptr,
        valid_ptr: CUdeviceptr,
        m: usize,
        hid: usize,
        n_cols: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        let (mut px, mut pkv, mut pkvb, mut peg, mut ppg, mut phc, mut pv) = (
            x_ptr,
            kv_tok_major_ptr,
            kvb_ptr,
            egate_ptr,
            pre_gamma_ptr,
            hcs_ptr,
            valid_ptr,
        );
        let (mut m_i, mut h_i, mut nc_i) = (m as i32, hid as i32, n_cols as i32);
        // SAFETY: x holds [m, 4, hid], kv_tok_major holds [m, 5, hid], and Engram param buffers match hid.
        unsafe {
            self.k_engram_apply.launch(
                (m as u32, 4, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut px as *mut _ as *mut c_void,
                    &mut pkv as *mut _ as *mut c_void,
                    &mut pkvb as *mut _ as *mut c_void,
                    &mut peg as *mut _ as *mut c_void,
                    &mut ppg as *mut _ as *mut c_void,
                    &mut phc as *mut _ as *mut c_void,
                    &mut pv as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut h_i as *mut _ as *mut c_void,
                    &mut nc_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn idx_kvg_pool_write_f32(
        &self,
        ik_f_ptr: CUdeviceptr,
        tk_nw_ptr: CUdeviceptr,
        w_kv_f32_ptr: CUdeviceptr,
        w_kg_f32_ptr: CUdeviceptr,
        ape_ptr: CUdeviceptr,
        knw_ptr: CUdeviceptr,
        phys_dsa_ptr: CUdeviceptr,
        kpool_ptr: CUdeviceptr,
        g_tok0: usize,
        n_grp: usize,
        p0: i32,
        theta: f32,
        eps: f32,
        kpool_q8: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_grp == 0 {
            return Ok(());
        }
        let (mut pik, mut ptn, mut pkv, mut pkg, mut pape, mut pkn, mut pph, mut pkp) = (
            ik_f_ptr,
            tk_nw_ptr,
            w_kv_f32_ptr,
            w_kg_f32_ptr,
            ape_ptr,
            knw_ptr,
            phys_dsa_ptr,
            kpool_ptr,
        );
        let (mut gt0_i, mut ng_i, mut p0_i, mut th_f, mut ep_f, mut q8_i) = (
            g_tok0 as i32,
            n_grp as i32,
            p0,
            theta,
            eps,
            if kpool_q8 { 1i32 } else { 0i32 },
        );
        // SAFETY: indexer buffers and paged kpool cover n_grp 4-token groups starting at g_tok0.
        unsafe {
            self.k_idx_kvg_pool_write.launch(
                (n_grp as u32, 1, 1),
                (128, 1, 1),
                0,
                stream,
                &mut [
                    &mut pik as *mut _ as *mut c_void,
                    &mut ptn as *mut _ as *mut c_void,
                    &mut pkv as *mut _ as *mut c_void,
                    &mut pkg as *mut _ as *mut c_void,
                    &mut pape as *mut _ as *mut c_void,
                    &mut pkn as *mut _ as *mut c_void,
                    &mut pph as *mut _ as *mut c_void,
                    &mut pkp as *mut _ as *mut c_void,
                    &mut gt0_i as *mut _ as *mut c_void,
                    &mut ng_i as *mut _ as *mut c_void,
                    &mut p0_i as *mut _ as *mut c_void,
                    &mut th_f as *mut _ as *mut c_void,
                    &mut ep_f as *mut _ as *mut c_void,
                    &mut q8_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn idx_ivg_write_f32(
        &self,
        ik_f_ptr: CUdeviceptr,
        tk_nw_ptr: CUdeviceptr,
        w_kv_f32_ptr: CUdeviceptr,
        w_kg_f32_ptr: CUdeviceptr,
        pos_ptr: CUdeviceptr,
        swa_rings_ptr: CUdeviceptr,
        ivg_tail_ptr: CUdeviceptr,
        m: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        let (mut pik, mut ptn, mut pkv, mut pkg, mut ppo, mut prg, mut ptl) = (
            ik_f_ptr,
            tk_nw_ptr,
            w_kv_f32_ptr,
            w_kg_f32_ptr,
            pos_ptr,
            swa_rings_ptr,
            ivg_tail_ptr,
        );
        let (mut m_i, mut ep_f) = (m as i32, eps);
        // SAFETY: indexer token keys, F32 compressor weights, and ivg_tail stay within allocated device buffers.
        unsafe {
            self.k_idx_ivg_write.launch(
                (m as u32, 1, 1),
                (128, 1, 1),
                0,
                stream,
                &mut [
                    &mut pik as *mut _ as *mut c_void,
                    &mut ptn as *mut _ as *mut c_void,
                    &mut pkv as *mut _ as *mut c_void,
                    &mut pkg as *mut _ as *mut c_void,
                    &mut ppo as *mut _ as *mut c_void,
                    &mut prg as *mut _ as *mut c_void,
                    &mut ptl as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut ep_f as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn router_topk_warp(
        &self,
        logits_ptr: CUdeviceptr,
        bias_ptr: CUdeviceptr,
        steer_opt_ptr: CUdeviceptr,
        steer_strength: f32,
        idx_out_ptr: CUdeviceptr,
        w_out_ptr: CUdeviceptr,
        n_expert: usize,
        top_k: usize,
        scale: f32,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        if n_expert == 0 || n_expert > 512 || top_k == 0 || top_k > 32 {
            return Err(format!(
                "router_topk_warp: invalid n_expert={n_expert}, top_k={top_k}"
            ));
        }
        let (mut pl, mut pb, mut ps, mut ss, mut pi, mut pw) = (
            logits_ptr,
            bias_ptr,
            steer_opt_ptr,
            steer_strength,
            idx_out_ptr,
            w_out_ptr,
        );
        let (mut e_i, mut k_i, mut sc_f, mut m_i) =
            (n_expert as i32, top_k as i32, scale, m as i32);
        // SAFETY: router logits [m, E], bias [E], optional steer [E], and outputs [m, K] are valid device pointers.
        unsafe {
            self.k_router_topk_warp.launch(
                (div_ceil_u32(m, 4), 1, 1),
                (128, 1, 1),
                0,
                stream,
                &mut [
                    &mut pl as *mut _ as *mut c_void,
                    &mut pb as *mut _ as *mut c_void,
                    &mut ps as *mut _ as *mut c_void,
                    &mut ss as *mut _ as *mut c_void,
                    &mut pi as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut e_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut sc_f as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub fn swiglu_clamp10(
        &self,
        gate_ptr: CUdeviceptr,
        up_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        n: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let (mut pg, mut pu, mut po, mut n_i) = (gate_ptr, up_ptr, out_ptr, n as i32);
        // SAFETY: gate, up, and out hold at least n f32 elements.
        unsafe {
            self.k_swiglu_clamp10.launch(
                (div_ceil_u32(n, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut pg as *mut _ as *mut c_void,
                    &mut pu as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub fn swiglu_unclamped(
        &self,
        gate_ptr: CUdeviceptr,
        up_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        n: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let (mut pg, mut pu, mut po, mut n_i) = (gate_ptr, up_ptr, out_ptr, n as i32);
        // SAFETY: gate, up, and out hold at least n f32 elements.
        unsafe {
            self.k_swiglu_unclamped.launch(
                (div_ceil_u32(n, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut pg as *mut _ as *mut c_void,
                    &mut pu as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_reduce_pairs(
        &self,
        y_pairs_ptr: CUdeviceptr,
        pair_map_ptr: CUdeviceptr,
        pair_w_ptr: CUdeviceptr,
        dst_y_ptr: CUdeviceptr,
        m: usize,
        k_slots: usize,
        d: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || k_slots == 0 || d == 0 {
            return Ok(());
        }
        let (mut py, mut pm, mut pw, mut pd) = (y_pairs_ptr, pair_map_ptr, pair_w_ptr, dst_y_ptr);
        let (mut m_i, mut ks_i, mut d_i) = (m as i32, k_slots as i32, d as i32);
        // SAFETY: pair_map/pair_w cover [m, k_slots] referencing valid rows in y_pairs, dst_y covers [m, d].
        unsafe {
            self.k_moe_reduce_pairs.launch(
                (div_ceil_u32(d, 256), m as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut py as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut pd as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut ks_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub fn repack_soa16(
        &self,
        dtype: GgmlType,
        src_ptr: CUdeviceptr,
        dst_ptr: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if (n & 15) != 0 || (k & 255) != 0 {
            return Err(format!(
                "repack_soa16: N ({n}) % 16 == 0 and K ({k}) % 256 == 0 required"
            ));
        }
        let func = match dtype {
            GgmlType::Q2_K => &self.k_repack_q2_k_soa16,
            GgmlType::Q3_K => &self.k_repack_q3_k_soa16,
            GgmlType::Q4_K => &self.k_repack_q4_k_soa16,
            GgmlType::Q5_K => &self.k_repack_q5_k_soa16,
            GgmlType::Q6_K => &self.k_repack_q6_k_soa16,
            GgmlType::IQ4_XS => &self.k_repack_iq4_xs_soa16,
            other => return Err(format!("repack_soa16: unsupported dtype {other:?}")),
        };
        let (mut ps, mut pd, mut n_i, mut k_i) = (src_ptr, dst_ptr, n as i32, k as i32);
        // SAFETY: src_ptr and dst_ptr are non-overlapping device buffers sized for [n, k] of dtype.
        unsafe {
            func.launch(
                ((n >> 4) as u32, (k >> 8) as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut ps as *mut _ as *mut c_void,
                    &mut pd as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_gu_swiglu10(
        &self,
        descs_ptr: CUdeviceptr,
        x_q8_ptr: CUdeviceptr,
        x_f32_ptr: CUdeviceptr,
        mid_f32_ptr: CUdeviceptr,
        n_groups: usize,
        ff_exp: usize,
        k: usize,
        gate_fmt: Hy4gMoeFmt,
        up_fmt: Hy4gMoeFmt,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_groups == 0 {
            return Ok(());
        }
        let (mut pd, mut pxq, mut pxf, mut pm) = (descs_ptr, x_q8_ptr, x_f32_ptr, mid_f32_ptr);
        let (mut ng_i, mut ff_i, mut k_i, mut gf_i, mut uf_i) = (
            n_groups as i32,
            ff_exp as i32,
            k as i32,
            gate_fmt as i32,
            up_fmt as i32,
        );
        // SAFETY: descs_ptr holds n_groups valid Hy4gMoeGroupDesc entries matching gate_fmt/up_fmt, x_q8_ptr/x_f32_ptr, and mid_f32_ptr.
        unsafe {
            self.k_moe_grouped_gu_swiglu10.launch(
                (div_ceil_u32(ff_exp, 8), n_groups as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut pd as *mut _ as *mut c_void,
                    &mut pxq as *mut _ as *mut c_void,
                    &mut pxf as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut ng_i as *mut _ as *mut c_void,
                    &mut ff_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut gf_i as *mut _ as *mut c_void,
                    &mut uf_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_down_pairs(
        &self,
        descs_ptr: CUdeviceptr,
        mid_q8_ptr: CUdeviceptr,
        mid_f32_ptr: CUdeviceptr,
        y_pairs_ptr: CUdeviceptr,
        n_groups: usize,
        d: usize,
        ff_exp: usize,
        fmt: Hy4gMoeFmt,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_groups == 0 {
            return Ok(());
        }
        let (mut pd, mut pmq, mut pmf, mut py) = (descs_ptr, mid_q8_ptr, mid_f32_ptr, y_pairs_ptr);
        let (mut ng_i, mut d_i, mut ff_i, mut fmt_i) =
            (n_groups as i32, d as i32, ff_exp as i32, fmt as i32);
        // SAFETY: descs_ptr holds n_groups valid Hy4gMoeGroupDesc entries matching fmt, mid_q8_ptr/mid_f32_ptr, and y_pairs_ptr.
        unsafe {
            self.k_moe_grouped_down_pairs.launch(
                (div_ceil_u32(d, 8), n_groups as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut pd as *mut _ as *mut c_void,
                    &mut pmq as *mut _ as *mut c_void,
                    &mut pmf as *mut _ as *mut c_void,
                    &mut py as *mut _ as *mut c_void,
                    &mut ng_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut ff_i as *mut _ as *mut c_void,
                    &mut fmt_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dfly21_fuse012_prep_q8(
        &self,
        embed0_ptr: CUdeviceptr,
        target_h_ptr: CUdeviceptr,
        enorm_ptr: CUdeviceptr,
        hnorm_ptr: CUdeviceptr,
        cat_f32_opt: CUdeviceptr,
        cat_q8_ptr: CUdeviceptr,
        d: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let (mut pe, mut ph, mut pen, mut phn, mut pcf, mut pcq) = (
            embed0_ptr,
            target_h_ptr,
            enorm_ptr,
            hnorm_ptr,
            cat_f32_opt,
            cat_q8_ptr,
        );
        let (mut d_i, mut ep_f) = (d as i32, eps);
        // SAFETY: input vectors and norm weights hold d f32; cat_q8 holds (2*d/32)*40 bytes.
        unsafe {
            self.k_dfly21_fuse012_prep_q8.launch(
                (1, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut pe as *mut _ as *mut c_void,
                    &mut ph as *mut _ as *mut c_void,
                    &mut pen as *mut _ as *mut c_void,
                    &mut phn as *mut _ as *mut c_void,
                    &mut pcf as *mut _ as *mut c_void,
                    &mut pcq as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut ep_f as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dfly21_fuse012_add(
        &self,
        blocks_ptr: CUdeviceptr,
        fused_ptr: CUdeviceptr,
        gate0_ptr: CUdeviceptr,
        gate1_ptr: CUdeviceptr,
        gate2_ptr: CUdeviceptr,
        b: usize,
        d: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let (mut pb, mut pf, mut pg0, mut pg1, mut pg2) =
            (blocks_ptr, fused_ptr, gate0_ptr, gate1_ptr, gate2_ptr);
        let (mut b_i, mut d_i) = (b as i32, d as i32);
        // SAFETY: blocks holds [b, d] f32 and fused/gates hold d f32 each.
        unsafe {
            self.k_dfly21_fuse012_add.launch(
                (div_ceil_u32(d, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut pb as *mut _ as *mut c_void,
                    &mut pf as *mut _ as *mut c_void,
                    &mut pg0 as *mut _ as *mut c_void,
                    &mut pg1 as *mut _ as *mut c_void,
                    &mut pg2 as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dfly21_lc_cat_rmsnorm_q8(
        &self,
        h_slot_ptr: CUdeviceptr,
        embed_prev_ptr: CUdeviceptr,
        hidden_norm_ptr: CUdeviceptr,
        embed_norm_ptr: CUdeviceptr,
        cat_f32_opt: CUdeviceptr,
        cat_q8_ptr: CUdeviceptr,
        d: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let (mut ph, mut pe, mut phn, mut pen, mut pcf, mut pcq) = (
            h_slot_ptr,
            embed_prev_ptr,
            hidden_norm_ptr,
            embed_norm_ptr,
            cat_f32_opt,
            cat_q8_ptr,
        );
        let (mut d_i, mut ep_f) = (d as i32, eps);
        // SAFETY: h_slot, embed_prev, and norm weights hold d f32; cat_q8 holds (2*d/32)*40 bytes.
        unsafe {
            self.k_dfly21_lc_cat_rmsnorm_q8.launch(
                (1, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut ph as *mut _ as *mut c_void,
                    &mut pe as *mut _ as *mut c_void,
                    &mut phn as *mut _ as *mut c_void,
                    &mut pen as *mut _ as *mut c_void,
                    &mut pcf as *mut _ as *mut c_void,
                    &mut pcq as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut ep_f as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub fn dfly21_lc_scale_q8(
        &self,
        lc_low_ptr: CUdeviceptr,
        lc_low_q8_ptr: CUdeviceptr,
        slot_scale: f32,
        rank: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if rank == 0 || (rank & 31) != 0 || rank > 128 {
            return Err(format!(
                "dfly21_lc_scale_q8: rank ({rank}) must be in 32..=128 and multiple of 32"
            ));
        }
        let (mut pl, mut pq, mut sc, mut r_i) = (lc_low_ptr, lc_low_q8_ptr, slot_scale, rank as i32);
        // SAFETY: lc_low holds rank f32 and lc_low_q8 holds (rank/32)*40 bytes.
        unsafe {
            self.k_dfly21_lc_scale_q8.launch(
                (1, 1, 1),
                (128, 1, 1),
                0,
                stream,
                &mut [
                    &mut pl as *mut _ as *mut c_void,
                    &mut pq as *mut _ as *mut c_void,
                    &mut sc as *mut _ as *mut c_void,
                    &mut r_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dfly21_conf_lc(
        &self,
        h_slot_ptr: CUdeviceptr,
        lc_low_ptr: CUdeviceptr,
        conf_w_ptr: CUdeviceptr,
        conf_b: f32,
        conf_out_ptr: CUdeviceptr,
        d: usize,
        rank: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let (mut ph, mut pl, mut pw, mut cb, mut po, mut d_i, mut r_i) = (
            h_slot_ptr,
            lc_low_ptr,
            conf_w_ptr,
            conf_b,
            conf_out_ptr,
            d as i32,
            rank as i32,
        );
        // SAFETY: h_slot holds d f32, lc_low holds rank f32, conf_w holds d+rank f32, conf_out holds 1 f32.
        unsafe {
            self.k_dfly21_conf_lc.launch(
                (1, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut ph as *mut _ as *mut c_void,
                    &mut pl as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut cb as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut r_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dfly21_add_out_proj(
        &self,
        out_proj_dtype: GgmlType,
        base_logits_ptr: CUdeviceptr,
        out_proj_ptr: CUdeviceptr,
        lc_low_f32_or_q8_ptr: CUdeviceptr,
        out_logits_ptr: CUdeviceptr,
        vocab: usize,
        rank: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let (mut pb, mut pw, mut pl, mut po, mut v_i, mut r_i) = (
            base_logits_ptr,
            out_proj_ptr,
            lc_low_f32_or_q8_ptr,
            out_logits_ptr,
            vocab as i32,
            rank as i32,
        );
        match out_proj_dtype {
            GgmlType::Q8_0 => {
                // SAFETY: base/out logits hold vocab f32, out_proj holds [vocab, rank] Q8_0, lc_low holds Q8_1.
                unsafe {
                    self.k_dfly21_add_out_proj_q8_0.launch(
                        (div_ceil_u32(vocab, 64), 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut [
                            &mut pb as *mut _ as *mut c_void,
                            &mut pw as *mut _ as *mut c_void,
                            &mut pl as *mut _ as *mut c_void,
                            &mut po as *mut _ as *mut c_void,
                            &mut v_i as *mut _ as *mut c_void,
                            &mut r_i as *mut _ as *mut c_void,
                        ],
                    )
                }
            }
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => {
                let mut kind: i32 = match out_proj_dtype {
                    GgmlType::F32 => 0,
                    GgmlType::F16 => 1,
                    GgmlType::BF16 => 2,
                    _ => unreachable!(),
                };
                // SAFETY: base/out logits hold vocab f32, out_proj holds [vocab, rank] float, lc_low holds rank f32.
                unsafe {
                    self.k_dfly21_add_out_proj_generic.launch(
                        (div_ceil_u32(vocab, 64), 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut [
                            &mut pb as *mut _ as *mut c_void,
                            &mut pw as *mut _ as *mut c_void,
                            &mut pl as *mut _ as *mut c_void,
                            &mut po as *mut _ as *mut c_void,
                            &mut v_i as *mut _ as *mut c_void,
                            &mut r_i as *mut _ as *mut c_void,
                            &mut kind as *mut _ as *mut c_void,
                        ],
                    )
                }
            }
            other => Err(format!(
                "dfly21_add_out_proj: unsupported dtype {other:?}"
            )),
        }
    }

    pub fn argmax_f32(
        &self,
        logits_ptr: CUdeviceptr,
        out_ids_ptr: CUdeviceptr,
        out_vals_opt: CUdeviceptr,
        vocab: usize,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        let (mut pl, mut pi, mut pv, mut v_i, mut m_i) =
            (logits_ptr, out_ids_ptr, out_vals_opt, vocab as i32, m as i32);
        // SAFETY: logits holds [m, vocab] f32, out_ids holds m i32, optional out_vals holds m f32.
        unsafe {
            self.k_argmax.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut pl as *mut _ as *mut c_void,
                    &mut pi as *mut _ as *mut c_void,
                    &mut pv as *mut _ as *mut c_void,
                    &mut v_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn logits_topk64_z(
        &self,
        logits_ptr: CUdeviceptr,
        inv_temps_opt: CUdeviceptr,
        scalar_inv_temp: f32,
        scratch_ptr: CUdeviceptr,
        layout: Hy4gCompactLogitsScratchLayout,
        out_wires_ptr: CUdeviceptr,
        m: usize,
        vocab: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        if m > layout.max_rows {
            return Err(format!(
                "logits_topk64_z: m ({m}) > scratch max_rows ({})",
                layout.max_rows
            ));
        }
        let mut p_max = scratch_ptr + layout.part_max_off as u64;
        let mut p_sum = scratch_ptr + layout.part_sum_off as u64;
        let mut p_ids = scratch_ptr + layout.part_ids_off as u64;
        let mut p_vals = scratch_ptr + layout.part_vals_off as u64;
        let (mut pl, mut pinv, mut sinv, mut m_i, mut v_i) =
            (logits_ptr, inv_temps_opt, scalar_inv_temp, m as i32, vocab as i32);
        // SAFETY: logits, scratch sub-regions, and inv_temps_opt cover m rows of vocab.
        unsafe {
            self.k_logits_topk64_s1.launch(
                (HY4G_TOPK64_PARTS as u32, m as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut pl as *mut _ as *mut c_void,
                    &mut pinv as *mut _ as *mut c_void,
                    &mut sinv as *mut _ as *mut c_void,
                    &mut p_max as *mut _ as *mut c_void,
                    &mut p_sum as *mut _ as *mut c_void,
                    &mut p_ids as *mut _ as *mut c_void,
                    &mut p_vals as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut v_i as *mut _ as *mut c_void,
                ],
            )?;
        }
        let mut pout = out_wires_ptr;
        // SAFETY: scratch sub-regions and out_wires_ptr cover m Hy4gCompactTopK64Wire outputs.
        unsafe {
            self.k_logits_topk64_s2.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut p_max as *mut _ as *mut c_void,
                    &mut p_sum as *mut _ as *mut c_void,
                    &mut p_ids as *mut _ as *mut c_void,
                    &mut p_vals as *mut _ as *mut c_void,
                    &mut pinv as *mut _ as *mut c_void,
                    &mut sinv as *mut _ as *mut c_void,
                    &mut pout as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn logits_hist1024(
        &self,
        logits_ptr: CUdeviceptr,
        inv_temps_opt: CUdeviceptr,
        top_ps_opt: CUdeviceptr,
        top_ks_opt: CUdeviceptr,
        scalar_inv_temp: f32,
        scalar_top_p: f32,
        scalar_top_k: u32,
        scratch_ptr: CUdeviceptr,
        layout: Hy4gHist1024ScratchLayout,
        out_wires_ptr: CUdeviceptr,
        m: usize,
        vocab: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        if m > layout.max_rows {
            return Err(format!(
                "logits_hist1024: m ({m}) > scratch max_rows ({})",
                layout.max_rows
            ));
        }
        let mut p_max = scratch_ptr + layout.part_max_off as u64;
        let mut p_sum = scratch_ptr + layout.part_sum_off as u64;
        let (mut pl, mut pinv, mut ptp, mut ptk) =
            (logits_ptr, inv_temps_opt, top_ps_opt, top_ks_opt);
        let (mut sinv, mut stp, mut stk, mut pout, mut m_i, mut v_i) = (
            scalar_inv_temp,
            scalar_top_p,
            scalar_top_k,
            out_wires_ptr,
            m as i32,
            vocab as i32,
        );
        // SAFETY: logits, scratch sub-regions, and inv_temps_opt cover m rows of vocab.
        unsafe {
            self.k_logits_hist1024_s1.launch(
                (HY4G_HIST1024_PARTS as u32, m as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut pl as *mut _ as *mut c_void,
                    &mut pinv as *mut _ as *mut c_void,
                    &mut sinv as *mut _ as *mut c_void,
                    &mut p_max as *mut _ as *mut c_void,
                    &mut p_sum as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut v_i as *mut _ as *mut c_void,
                ],
            )?;
        }
        // SAFETY: logits, scratch, optional per-row sampling arrays, and out_wires cover m Hy4gHist1024Wire outputs.
        unsafe {
            self.k_logits_hist1024_s2.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut pl as *mut _ as *mut c_void,
                    &mut p_max as *mut _ as *mut c_void,
                    &mut p_sum as *mut _ as *mut c_void,
                    &mut pinv as *mut _ as *mut c_void,
                    &mut ptp as *mut _ as *mut c_void,
                    &mut ptk as *mut _ as *mut c_void,
                    &mut sinv as *mut _ as *mut c_void,
                    &mut stp as *mut _ as *mut c_void,
                    &mut stk as *mut _ as *mut c_void,
                    &mut pout as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut v_i as *mut _ as *mut c_void,
                ],
            )
        }
    }
}
