use ti_dsv41::forward_cpu::{
    forward_dense_trunk_layer_cpu, parse_dsv41_lora_target, Dsv41CpuLoraModel,
    Dsv41DenseTrunkCpuLayer, Dsv41LoraDims, Dsv41LoraTarget,
};
use ti_format::gguf::{GgmlType, GgufModel, GGUF_MAGIC};
use ti_format::lora::{adapter_cache_key, validate_lora_scale, LoraAdapter};
use ti_nemochonk::config::{NemoChonkConfig, NemoChonkTensorMap};
use ti_nemochonk::cpu_moe::CpuMoePrecision;
use ti_nemochonk::forward_cpu::{
    forward_token_cpu_with_lora, CpuLoraPair, NemoChonkCpuModel,
};
use ti_nemochonk::state::NemoChonkState;

use crate::diff_nemochonk::{
    build_synth_nemochonk_gguf_bytes, OracleFfnF64, OracleMixerF64, OracleNemoChonkModelF64,
    SynthNemoChonkVariant,
};
use crate::harness::{
    check_invariant, run_seeds_parallel, sim_threads, SimConfig, SimFailure, SimReport, SimRng,
    TempFileGuard,
};

pub const SUITE: &str = "diff_lora";

#[inline]
pub fn rel_l2_f64(got: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(got.len(), expected.len());
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&g, &e) in got.iter().zip(expected.iter()) {
        let d = g - e;
        diff_sq += d * d;
        ref_sq += e * e;
    }
    (diff_sq / (ref_sq + 1e-12)).sqrt()
}

#[inline]
pub fn oracle_f16_to_f64(h: u16) -> f64 {
    let sign = if (h & 0x8000) != 0 { -1.0f64 } else { 1.0f64 };
    let exp = ((h >> 10) & 0x1F) as i32;
    let frac = (h & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            sign * 0.0
        } else {
            sign * (frac as f64) * 2.0f64.powi(-24)
        }
    } else if exp == 31 {
        if frac == 0 {
            sign * f64::INFINITY
        } else {
            f64::NAN
        }
    } else {
        sign * (1.0 + (frac as f64) / 1024.0) * 2.0f64.powi(exp - 15)
    }
}

#[inline]
pub fn oracle_f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = frac | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        return sign | ((m + half) >> shift) as u16;
    }
    let rounded = frac + 0x0000_1000;
    if rounded >= 0x0080_0000 {
        let e2 = e + 1;
        if e2 >= 31 {
            sign | 0x7C00
        } else {
            sign | ((e2 as u16) << 10)
        }
    } else {
        sign | ((e as u16) << 10) | ((rounded >> 13) as u16)
    }
}

#[inline]
pub fn oracle_f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

#[inline]
pub fn oracle_bf16_to_f64(b: u16) -> f64 {
    f32::from_bits((b as u32) << 16) as f64
}

pub fn oracle_encode_f32_slice(ty: GgmlType, vals: &[f32]) -> (Vec<u8>, Vec<f64>) {
    match ty {
        GgmlType::F32 => {
            let mut raw = Vec::with_capacity(vals.len() * 4);
            let mut exact = Vec::with_capacity(vals.len());
            for &v in vals {
                raw.extend_from_slice(&v.to_le_bytes());
                exact.push(v as f64);
            }
            (raw, exact)
        }
        GgmlType::F16 => {
            let mut raw = Vec::with_capacity(vals.len() * 2);
            let mut exact = Vec::with_capacity(vals.len());
            for &v in vals {
                let h = oracle_f32_to_f16(v);
                raw.extend_from_slice(&h.to_le_bytes());
                exact.push(oracle_f16_to_f64(h));
            }
            (raw, exact)
        }
        GgmlType::BF16 => {
            let mut raw = Vec::with_capacity(vals.len() * 2);
            let mut exact = Vec::with_capacity(vals.len());
            for &v in vals {
                let b = oracle_f32_to_bf16(v);
                raw.extend_from_slice(&b.to_le_bytes());
                exact.push(oracle_bf16_to_f64(b));
            }
            (raw, exact)
        }
        other => panic!("unsupported LoRA oracle tensor type {other:?}"),
    }
}

#[derive(Clone, Debug)]
pub struct OracleLoraPairF64 {
    pub base_name: String,
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub alpha: f64,
    pub a_row_major: Vec<f64>,
    pub b_row_major: Vec<f64>,
}

impl OracleLoraPairF64 {
    #[inline]
    pub fn base_scale(&self) -> f64 {
        self.alpha / (self.rank as f64)
    }

    pub fn b_transposed_scaled_f64(&self) -> Vec<f64> {
        let bs = self.base_scale();
        let mut out = vec![0.0f64; self.rank * self.out_dim];
        for o in 0..self.out_dim {
            for k in 0..self.rank {
                out[k * self.out_dim + o] = bs * self.b_row_major[o * self.rank + k];
            }
        }
        out
    }

    pub fn apply_delta_f64(&self, x: &[f64], req_scale: f64) -> Vec<f64> {
        assert_eq!(x.len(), self.in_dim);
        if req_scale == 0.0 {
            return vec![0.0f64; self.out_dim];
        }
        let mut h = vec![0.0f64; self.rank];
        for k in 0..self.rank {
            let row = &self.a_row_major[k * self.in_dim..(k + 1) * self.in_dim];
            let mut dot = 0.0f64;
            for i in 0..self.in_dim {
                dot += row[i] * x[i];
            }
            h[k] = dot * req_scale * self.base_scale();
        }
        let mut y = vec![0.0f64; self.out_dim];
        for o in 0..self.out_dim {
            let brow = &self.b_row_major[o * self.rank..(o + 1) * self.rank];
            let mut acc = 0.0f64;
            for k in 0..self.rank {
                acc += brow[k] * h[k];
            }
            y[o] = acc;
        }
        y
    }

    pub fn merge_into_base_matrix_f64(&self, w_base: &mut [f64], req_scale: f64) {
        assert_eq!(w_base.len(), self.out_dim * self.in_dim);
        if req_scale == 0.0 {
            return;
        }
        let eff = req_scale * self.base_scale();
        for o in 0..self.out_dim {
            let w_row = &mut w_base[o * self.in_dim..(o + 1) * self.in_dim];
            let b_row = &self.b_row_major[o * self.rank..(o + 1) * self.rank];
            for k in 0..self.rank {
                let bk = eff * b_row[k];
                let a_row = &self.a_row_major[k * self.in_dim..(k + 1) * self.in_dim];
                for i in 0..self.in_dim {
                    w_row[i] += bk * a_row[i];
                }
            }
        }
    }
}

pub fn oracle_merge_lora_into_nemochonk_f64(
    base: &OracleNemoChonkModelF64,
    pairs: &[OracleLoraPairF64],
    req_scale: f64,
) -> OracleNemoChonkModelF64 {
    let mut merged = base.clone();
    if req_scale == 0.0 {
        return merged;
    }
    for pair in pairs {
        for blk in &mut merged.trunk {
            let attn_name = format!("blk.{}.attn_output.weight", blk.layer);
            if pair.base_name == attn_name {
                match &mut blk.mixer {
                    OracleMixerF64::Gdp { weights, .. } => {
                        pair.merge_into_base_matrix_f64(&mut weights.attn_output, req_scale);
                    }
                    OracleMixerF64::MqaDsa { weights, .. } => {
                        pair.merge_into_base_matrix_f64(&mut weights.attn_output, req_scale);
                    }
                }
            }
            if let OracleFfnF64::LatentMoE { weights, .. } = &mut blk.ffn {
                let lat_up_name = format!("blk.{}.ffn_latent_up.weight", blk.layer);
                let shexp_name = format!("blk.{}.ffn_down_shexp.weight", blk.layer);
                if pair.base_name == lat_up_name {
                    pair.merge_into_base_matrix_f64(&mut weights.latent_up, req_scale);
                } else if pair.base_name == shexp_name {
                    pair.merge_into_base_matrix_f64(&mut weights.sh_down, req_scale);
                }
            }
        }
    }
    merged
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SynthLoraAlphaMode {
    AdapterLoraAlpha(u32),
    LegacyLoraAlpha(u32),
    Omitted,
}

enum LoraKvVal {
    U32(u32),
    F32(f32),
    Str(String),
}

struct LoraSynthTensor {
    name: String,
    dims: Vec<u64>,
    ty: GgmlType,
    data: Vec<u8>,
}

pub struct SynthLoraGgufBuilder {
    kvs: Vec<(String, LoraKvVal)>,
    tensors: Vec<LoraSynthTensor>,
    trailing_unit_dims: bool,
}

impl SynthLoraGgufBuilder {
    pub fn new(trailing_unit_dims: bool) -> Self {
        Self {
            kvs: Vec::new(),
            tensors: Vec::new(),
            trailing_unit_dims,
        }
    }

    pub fn add_str(&mut self, k: &str, v: &str) {
        self.kvs.push((k.to_string(), LoraKvVal::Str(v.to_string())));
    }

    pub fn add_f32(&mut self, k: &str, v: f32) {
        self.kvs.push((k.to_string(), LoraKvVal::F32(v)));
    }

    pub fn add_u32(&mut self, k: &str, v: u32) {
        self.kvs.push((k.to_string(), LoraKvVal::U32(v)));
    }

    pub fn add_tensor_raw(&mut self, name: String, mut dims: Vec<u64>, ty: GgmlType, data: Vec<u8>) {
        if self.trailing_unit_dims {
            while dims.len() < 4 {
                dims.push(1);
            }
        }
        self.tensors.push(LoraSynthTensor {
            name,
            dims,
            ty,
            data,
        });
    }

    pub fn add_pair_2d(
        &mut self,
        rng: &mut SimRng,
        base_name: &str,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        alpha: f64,
        ty_a: GgmlType,
        ty_b: GgmlType,
        scale_a: f32,
        scale_b: f32,
    ) -> OracleLoraPairF64 {
        let a_vals: Vec<f32> = (0..(rank * in_dim))
            .map(|_| rng.signed_f32(scale_a))
            .collect();
        let b_vals: Vec<f32> = (0..(out_dim * rank))
            .map(|_| rng.signed_f32(scale_b))
            .collect();
        let (a_raw, a_f64) = oracle_encode_f32_slice(ty_a, &a_vals);
        let (b_raw, b_f64) = oracle_encode_f32_slice(ty_b, &b_vals);
        self.add_tensor_raw(
            format!("{base_name}.lora_a"),
            vec![in_dim as u64, rank as u64],
            ty_a,
            a_raw,
        );
        self.add_tensor_raw(
            format!("{base_name}.lora_b"),
            vec![rank as u64, out_dim as u64],
            ty_b,
            b_raw,
        );
        OracleLoraPairF64 {
            base_name: base_name.to_string(),
            in_dim,
            out_dim,
            rank,
            alpha,
            a_row_major: a_f64,
            b_row_major: b_f64,
        }
    }

    pub fn add_pair_3d_experts(
        &mut self,
        rng: &mut SimRng,
        base_name: &str,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        n_experts: usize,
        ty: GgmlType,
    ) {
        let a_vals: Vec<f32> = (0..(n_experts * rank * in_dim))
            .map(|_| rng.signed_f32(0.05))
            .collect();
        let b_vals: Vec<f32> = (0..(n_experts * out_dim * rank))
            .map(|_| rng.signed_f32(0.05))
            .collect();
        let (a_raw, _) = oracle_encode_f32_slice(ty, &a_vals);
        let (b_raw, _) = oracle_encode_f32_slice(ty, &b_vals);
        self.add_tensor_raw(
            format!("{base_name}.lora_a"),
            vec![in_dim as u64, rank as u64, n_experts as u64],
            ty,
            a_raw,
        );
        self.add_tensor_raw(
            format!("{base_name}.lora_b"),
            vec![rank as u64, out_dim as u64, n_experts as u64],
            ty,
            b_raw,
        );
    }

    fn write_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    pub fn finish(self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());

        for (k, v) in &self.kvs {
            Self::write_str(&mut buf, k);
            match v {
                LoraKvVal::U32(x) => {
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&x.to_le_bytes());
                }
                LoraKvVal::F32(x) => {
                    buf.extend_from_slice(&6u32.to_le_bytes());
                    buf.extend_from_slice(&x.to_le_bytes());
                }
                LoraKvVal::Str(s) => {
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    Self::write_str(&mut buf, s);
                }
            }
        }

        let align = 32usize;
        let mut rel_off = 0usize;
        let mut offsets = Vec::with_capacity(self.tensors.len());
        for t in &self.tensors {
            let aligned = rel_off.next_multiple_of(align);
            offsets.push(aligned);
            rel_off = aligned + t.data.len();
        }
        for (t, &off) in self.tensors.iter().zip(offsets.iter()) {
            Self::write_str(&mut buf, &t.name);
            buf.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&(t.ty as u32).to_le_bytes());
            buf.extend_from_slice(&(off as u64).to_le_bytes());
        }

        let pad = buf.len().next_multiple_of(align) - buf.len();
        buf.resize(buf.len() + pad, 0);
        let data_start = buf.len();
        for (t, &off) in self.tensors.iter().zip(offsets.iter()) {
            let target = data_start + off;
            if buf.len() < target {
                buf.resize(target, 0);
            }
            buf.extend_from_slice(&t.data);
        }
        buf
    }
}

pub fn build_synth_nemochonk_lora_gguf(
    seed: u64,
    rank: usize,
    alpha_mode: SynthLoraAlphaMode,
    trailing_unit_dims: bool,
) -> (Vec<u8>, Vec<OracleLoraPairF64>) {
    let mut rng = SimRng::new(seed ^ 0x4C4F_5241_4E43_0001);
    let mut b = SynthLoraGgufBuilder::new(trailing_unit_dims);
    b.add_str("general.type", "adapter");
    b.add_str("general.architecture", "nemochonk");
    b.add_u32("general.alignment", 32);
    let eff_alpha = match alpha_mode {
        SynthLoraAlphaMode::AdapterLoraAlpha(bits) => {
            let a = f32::from_bits(bits);
            b.add_str("adapter.type", "lora");
            b.add_f32("adapter.lora.alpha", a);
            a as f64
        }
        SynthLoraAlphaMode::LegacyLoraAlpha(bits) => {
            let a = f32::from_bits(bits);
            b.add_str("general.adapter.type", "lora");
            b.add_f32("adapter.lora_alpha", a);
            a as f64
        }
        SynthLoraAlphaMode::Omitted => {
            b.add_str("adapter.type", "lora");
            rank as f64
        }
    };

    let targets: [(&str, usize, usize, GgmlType, GgmlType); 8] = [
        ("blk.0.attn_output.weight", 32, 64, GgmlType::F32, GgmlType::F32),
        ("blk.1.attn_output.weight", 32, 64, GgmlType::F16, GgmlType::F16),
        ("blk.2.attn_output.weight", 128, 64, GgmlType::BF16, GgmlType::BF16),
        ("blk.3.attn_output.weight", 32, 64, GgmlType::F32, GgmlType::BF16),
        ("blk.2.ffn_latent_up.weight", 32, 64, GgmlType::F16, GgmlType::F32),
        ("blk.3.ffn_latent_up.weight", 32, 64, GgmlType::BF16, GgmlType::F16),
        ("blk.2.ffn_down_shexp.weight", 96, 64, GgmlType::F32, GgmlType::F32),
        ("blk.3.ffn_down_shexp.weight", 96, 64, GgmlType::BF16, GgmlType::BF16),
    ];

    let mut pairs = Vec::with_capacity(targets.len());
    for &(name, in_dim, out_dim, ty_a, ty_b) in &targets {
        pairs.push(b.add_pair_2d(
            &mut rng, name, in_dim, out_dim, rank, eff_alpha, ty_a, ty_b, 0.22, 0.22,
        ));
    }
    (b.finish(), pairs)
}

pub fn build_synth_dsv41_lora_gguf(
    seed: u64,
    rank: usize,
    alpha_mode: SynthLoraAlphaMode,
    include_3d_exps: bool,
    trailing_unit_dims: bool,
) -> (Vec<u8>, Vec<OracleLoraPairF64>) {
    let mut rng = SimRng::new(seed ^ 0x4C4F_5241_4453_0002);
    let mut b = SynthLoraGgufBuilder::new(trailing_unit_dims);
    b.add_str("general.type", "adapter");
    b.add_str("general.architecture", "deepseek2");
    b.add_u32("general.alignment", 32);
    let eff_alpha = match alpha_mode {
        SynthLoraAlphaMode::AdapterLoraAlpha(bits) => {
            let a = f32::from_bits(bits);
            b.add_str("adapter.type", "lora");
            b.add_f32("adapter.lora.alpha", a);
            a as f64
        }
        SynthLoraAlphaMode::LegacyLoraAlpha(bits) => {
            let a = f32::from_bits(bits);
            b.add_str("general.adapter.type", "lora");
            b.add_f32("adapter.lora_alpha", a);
            a as f64
        }
        SynthLoraAlphaMode::Omitted => {
            b.add_str("adapter.type", "lora");
            rank as f64
        }
    };

    let targets: [(&str, usize, usize, GgmlType, GgmlType); 5] = [
        ("blk.0.attn_output_b.weight", 64, 48, GgmlType::F32, GgmlType::F32),
        ("blk.1.attn_output_b.weight", 64, 48, GgmlType::F16, GgmlType::BF16),
        ("blk.0.ffn_down_shexp.weight", 32, 48, GgmlType::BF16, GgmlType::BF16),
        ("blk.1.ffn_down_shexp.weight", 32, 48, GgmlType::F16, GgmlType::F16),
        ("blk.0.engram_kv.weight", 64, 160, GgmlType::F32, GgmlType::F32),
    ];

    let mut pairs = Vec::with_capacity(targets.len());
    for &(name, in_dim, out_dim, ty_a, ty_b) in &targets {
        pairs.push(b.add_pair_2d(
            &mut rng, name, in_dim, out_dim, rank, eff_alpha, ty_a, ty_b, 0.20, 0.20,
        ));
    }
    if include_3d_exps {
        b.add_pair_3d_experts(&mut rng, "blk.0.ffn_down_exps.weight", 32, 48, rank, 4, GgmlType::BF16);
        b.add_pair_3d_experts(&mut rng, "blk.1.ffn_down_exps.weight", 32, 48, rank, 4, GgmlType::F16);
    }
    (b.finish(), pairs)
}

pub fn build_malformed_lora_gguf_cases() -> Vec<(&'static str, Vec<u8>)> {
    let mut cases: Vec<(&'static str, Vec<u8>)> = Vec::new();
    let f32_8 = vec![0u8; 8 * 4];

    {
        let mut b = SynthLoraGgufBuilder::new(false);
        b.add_str("adapter.type", "not_lora");
        b.add_f32("adapter.lora.alpha", 1.0);
        b.add_tensor_raw("blk.0.attn_output.weight.lora_a".to_string(), vec![4, 2], GgmlType::F32, f32_8.clone());
        b.add_tensor_raw("blk.0.attn_output.weight.lora_b".to_string(), vec![2, 4], GgmlType::F32, f32_8.clone());
        cases.push(("bad_adapter_type", b.finish()));
    }
    {
        let mut b = SynthLoraGgufBuilder::new(false);
        b.add_str("adapter.type", "lora");
        b.add_f32("adapter.lora.alpha", 0.0);
        b.add_tensor_raw("blk.0.attn_output.weight.lora_a".to_string(), vec![4, 2], GgmlType::F32, f32_8.clone());
        b.add_tensor_raw("blk.0.attn_output.weight.lora_b".to_string(), vec![2, 4], GgmlType::F32, f32_8.clone());
        cases.push(("zero_alpha", b.finish()));
    }
    {
        let mut b = SynthLoraGgufBuilder::new(false);
        b.add_str("adapter.type", "lora");
        b.add_f32("adapter.lora.alpha", -1.5);
        b.add_tensor_raw("blk.0.attn_output.weight.lora_a".to_string(), vec![4, 2], GgmlType::F32, f32_8.clone());
        b.add_tensor_raw("blk.0.attn_output.weight.lora_b".to_string(), vec![2, 4], GgmlType::F32, f32_8.clone());
        cases.push(("negative_alpha", b.finish()));
    }
    {
        let mut b = SynthLoraGgufBuilder::new(false);
        b.add_str("adapter.type", "lora");
        b.add_f32("adapter.lora.alpha", f32::NAN);
        b.add_tensor_raw("blk.0.attn_output.weight.lora_a".to_string(), vec![4, 2], GgmlType::F32, f32_8.clone());
        b.add_tensor_raw("blk.0.attn_output.weight.lora_b".to_string(), vec![2, 4], GgmlType::F32, f32_8.clone());
        cases.push(("nan_alpha", b.finish()));
    }
    {
        let mut b = SynthLoraGgufBuilder::new(false);
        b.add_str("adapter.type", "lora");
        b.add_f32("adapter.lora.alpha", f32::INFINITY);
        b.add_tensor_raw("blk.0.attn_output.weight.lora_a".to_string(), vec![4, 2], GgmlType::F32, f32_8.clone());
        b.add_tensor_raw("blk.0.attn_output.weight.lora_b".to_string(), vec![2, 4], GgmlType::F32, f32_8.clone());
        cases.push(("inf_alpha", b.finish()));
    }
    {
        let mut b = SynthLoraGgufBuilder::new(false);
        b.add_str("adapter.type", "lora");
        b.add_f32("adapter.lora.alpha", 2.0);
        b.add_tensor_raw("blk.0.attn_output.weight.lora_a".to_string(), vec![4, 2], GgmlType::F32, f32_8.clone());
        cases.push(("orphan_lora_a", b.finish()));
    }
    {
        let mut b = SynthLoraGgufBuilder::new(false);
        b.add_str("adapter.type", "lora");
        b.add_f32("adapter.lora.alpha", 2.0);
        b.add_tensor_raw("blk.0.attn_output.weight.lora_b".to_string(), vec![2, 4], GgmlType::F32, f32_8.clone());
        cases.push(("orphan_lora_b", b.finish()));
    }
    {
        let mut b = SynthLoraGgufBuilder::new(false);
        b.add_str("adapter.type", "lora");
        b.add_f32("adapter.lora.alpha", 2.0);
        b.add_tensor_raw("blk.0.attn_output.weight.lora_a".to_string(), vec![4, 2], GgmlType::F32, f32_8.clone());
        b.add_tensor_raw("blk.0.attn_output.weight.lora_b".to_string(), vec![3, 4], GgmlType::F32, vec![0u8; 12 * 4]);
        cases.push(("rank_mismatch", b.finish()));
    }
    {
        let mut b = SynthLoraGgufBuilder::new(false);
        b.add_str("adapter.type", "lora");
        b.add_f32("adapter.lora.alpha", 2.0);
        b.add_tensor_raw("blk.0.attn_output.weight.lora_a".to_string(), vec![4, 0], GgmlType::F32, Vec::new());
        b.add_tensor_raw("blk.0.attn_output.weight.lora_b".to_string(), vec![0, 4], GgmlType::F32, Vec::new());
        cases.push(("zero_rank", b.finish()));
    }
    {
        let mut b = SynthLoraGgufBuilder::new(false);
        b.add_str("adapter.type", "lora");
        b.add_f32("adapter.lora.alpha", 2.0);
        b.add_tensor_raw("blk.0.attn_output.weight.lora_a".to_string(), vec![32, 2], GgmlType::Q4_0, vec![0u8; 36]);
        b.add_tensor_raw("blk.0.attn_output.weight.lora_b".to_string(), vec![2, 32], GgmlType::F32, vec![0u8; 64 * 4]);
        cases.push(("unsupported_quant_type", b.finish()));
    }
    {
        let mut b = SynthLoraGgufBuilder::new(false);
        b.add_str("adapter.type", "lora");
        b.add_f32("adapter.lora.alpha", 2.0);
        b.add_tensor_raw("blk.0.attn_output.weight.lora_a".to_string(), vec![4, 2], GgmlType::F32, f32_8.clone());
        b.add_tensor_raw("blk.0.attn_output.weight.lora_b".to_string(), vec![2, 4], GgmlType::F32, f32_8);
        let mut raw = b.finish();
        raw.truncate(raw.len().saturating_sub(12));
        cases.push(("truncated_payload", raw));
    }
    cases.push(("bad_magic", b"NOPE\x03\x00\x00\x00".to_vec()));
    cases
}

pub fn lora_oracle_err(
    scenario: &'static str,
    seed: u64,
    step: u64,
    op: &'static str,
    msg: String,
) -> SimFailure {
    SimFailure::new(SUITE, scenario, seed, step, op, msg)
}

fn check_vec_rel_l2(
    scenario: &'static str,
    seed: u64,
    step: u64,
    label: &str,
    got_f32: &[f32],
    expected_f64: &[f64],
    tol: f64,
) -> Result<(), SimFailure> {
    check_invariant(
        SUITE,
        scenario,
        seed,
        step,
        got_f32.len() == expected_f64.len() && got_f32.iter().all(|v| v.is_finite()),
        "LoRA vector length matches oracle and all values are finite",
        || format!("{label}: got len {} exp {}", got_f32.len(), expected_f64.len()),
    )?;
    let got_f64: Vec<f64> = got_f32.iter().map(|&v| v as f64).collect();
    let err = rel_l2_f64(&got_f64, expected_f64);
    check_invariant(
        SUITE,
        scenario,
        seed,
        step,
        err.is_finite() && err <= tol,
        "LoRA output matches pure-f64 W_eff = W_base + scale*(alpha/r)*(B@A) within rel_l2",
        || format!("{label}: rel_l2={err:.3e} > tol={tol:.3e}"),
    )
}

fn run_lora_format_and_matvec_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "lora_format_and_matvec_diff";
    let mut rng = SimRng::new(seed ^ 0x4C4F_5241_0F01);
    let mut checks = 0u64;

    let configs = [
        (1usize, SynthLoraAlphaMode::LegacyLoraAlpha(1.0f32.to_bits()), false),
        (3usize, SynthLoraAlphaMode::AdapterLoraAlpha(3.0f32.to_bits()), false),
        (3usize, SynthLoraAlphaMode::AdapterLoraAlpha(6.0f32.to_bits()), true),
        (8usize, SynthLoraAlphaMode::Omitted, true),
    ];

    for (ci, &(rank, alpha_mode, trailing_unit_dims)) in configs.iter().enumerate() {
        let (nc_bytes, nc_pairs) =
            build_synth_nemochonk_lora_gguf(seed ^ (ci as u64), rank, alpha_mode, trailing_unit_dims);
        let mem_adapter = LoraAdapter::from_bytes(&nc_bytes)
            .map_err(|e| lora_oracle_err(scenario, seed, ci as u64, "from_bytes", e))?;

        let (ds_bytes, ds_pairs) = build_synth_dsv41_lora_gguf(
            seed ^ (ci as u64) ^ 0x1234,
            rank,
            alpha_mode,
            true,
            trailing_unit_dims,
        );
        let ds_adapter = LoraAdapter::from_bytes(&ds_bytes)
            .map_err(|e| lora_oracle_err(scenario, seed, 10 + ci as u64, "ds_from_bytes", e))?;

        check_invariant(
            SUITE,
            scenario,
            seed,
            20 + ci as u64,
            mem_adapter.num_2d_pairs() == nc_pairs.len()
                && mem_adapter.num_3d_pairs() == 0
                && mem_adapter.max_rank_2d() == rank
                && ds_adapter.num_2d_pairs() == ds_pairs.len()
                && ds_adapter.num_3d_pairs() == 2
                && mem_adapter.adapter_hash_u64() != ds_adapter.adapter_hash_u64()
                && adapter_cache_key(mem_adapter.adapter_hash_u64(), 0.0) == 0
                && adapter_cache_key(mem_adapter.adapter_hash_u64(), 1.0) != 0
                && validate_lora_scale(1.0) == Ok(1.0),
            "LoraAdapter parses ranks 1/3/8, alpha fallbacks, nd=4, and 3D expert skipping",
            || format!("case={ci} rank={rank}"),
        )?;

        for (pi, op) in nc_pairs.iter().enumerate() {
            let (a_f32, bt_f32) = mem_adapter
                .load_pair_f32(&op.base_name)
                .map_err(|e| lora_oracle_err(scenario, seed, 30 + pi as u64, "load_pair_f32", e))?;
            let exp_bt = op.b_transposed_scaled_f64();
            check_vec_rel_l2(scenario, seed, 30 + pi as u64, "lora_A", &a_f32, &op.a_row_major, 1e-6)?;
            check_vec_rel_l2(scenario, seed, 40 + pi as u64, "lora_B_T", &bt_f32, &exp_bt, 1e-6)?;

            let pair = CpuLoraPair::new(op.rank, op.in_dim, op.out_dim, a_f32, bt_f32)
                .map_err(|e| lora_oracle_err(scenario, seed, 50 + pi as u64, "CpuLoraPair", e))?;
            let x_f32: Vec<f32> = (0..op.in_dim).map(|_| rng.signed_f32(1.2)).collect();
            let x_f64: Vec<f64> = x_f32.iter().map(|&v| v as f64).collect();
            let base_y: Vec<f32> = (0..op.out_dim).map(|_| rng.signed_f32(0.8)).collect();

            let mut y_zero = base_y.clone();
            pair.apply_add(&x_f32, &mut y_zero, 0.0)
                .map_err(|e| lora_oracle_err(scenario, seed, 60 + pi as u64, "apply_0", e))?;
            check_invariant(
                SUITE,
                scenario,
                seed,
                60 + pi as u64,
                y_zero
                    .iter()
                    .zip(base_y.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "CpuLoraPair::apply_add at scale=0.0 is bit-exact no-op",
                || format!("pair={}", op.base_name),
            )?;

            for (si, &sc) in [0.5f32, 1.0f32].iter().enumerate() {
                let mut y_got = base_y.clone();
                pair.apply_add(&x_f32, &mut y_got, sc)
                    .map_err(|e| lora_oracle_err(scenario, seed, 70 + si as u64, "apply_sc", e))?;
                let delta_ref = op.apply_delta_f64(&x_f64, sc as f64);
                let y_ref: Vec<f64> = base_y
                    .iter()
                    .zip(delta_ref.iter())
                    .map(|(&b, &d)| (b as f64) + d)
                    .collect();
                check_vec_rel_l2(
                    scenario,
                    seed,
                    70 + (pi * 2 + si) as u64,
                    "apply_add_vs_oracle",
                    &y_got,
                    &y_ref,
                    1e-5,
                )?;
            }
        }

        for (pi, op) in ds_pairs.iter().enumerate() {
            let (a_f32, bt_f32) = ds_adapter
                .load_pair_f32(&op.base_name)
                .map_err(|e| lora_oracle_err(scenario, seed, 100 + pi as u64, "ds_load_pair", e))?;
            let exp_bt = op.b_transposed_scaled_f64();
            check_vec_rel_l2(scenario, seed, 100 + pi as u64, "ds_lora_A", &a_f32, &op.a_row_major, 1e-6)?;
            check_vec_rel_l2(scenario, seed, 110 + pi as u64, "ds_lora_B_T", &bt_f32, &exp_bt, 1e-6)?;
        }
        for eidx in 0..4usize {
            let (ea, ebt) = ds_adapter
                .load_pair_expert_f32("blk.0.ffn_down_exps.weight", eidx)
                .map_err(|e| lora_oracle_err(scenario, seed, 120 + eidx as u64, "ds_3d_expert", e))?;
            check_invariant(
                SUITE,
                scenario,
                seed,
                120 + eidx as u64,
                ea.len() == rank * 32
                    && ebt.len() == rank * 48
                    && ea.iter().all(|v| v.is_finite())
                    && ebt.iter().all(|v| v.is_finite()),
                "3D DSv4.1 expert LoRA slice decodes cleanly for every expert index",
                || format!("eidx={eidx} ea={} ebt={}", ea.len(), ebt.len()),
            )?;
        }
        checks += 4;
    }

    Ok(checks)
}

fn oracle_lora_trajectory_conditioned(
    model: &OracleNemoChonkModelF64,
    tok_seq: &[usize],
) -> bool {
    let mut st = model.new_state();
    for &tok in tok_seq {
        let out = model.forward_token(&mut st, tok);
        if out.min_idx_margin < 2e-3 {
            return false;
        }
        for (_, r) in &out.layer_routes {
            if r.boundary_margin < 2e-3 {
                return false;
            }
        }
    }
    true
}

fn run_nemochonk_e2e_lora_diff(
    seed: u64,
    rank: usize,
    alpha_mode: SynthLoraAlphaMode,
    trailing_unit_dims: bool,
) -> Result<u64, SimFailure> {
    let scenario = "nemochonk_e2e_lora_diff";
    let mut checks = 0u64;
    let start_tok = (seed as usize) % 32;
    let tok_seq = [
        start_tok,
        (start_tok + 5) % 32,
        (start_tok + 11) % 32,
        (start_tok + 19) % 32,
    ];

    let base_guard = TempFileGuard::new("lora_nc_base", seed ^ (rank as u64), "gguf");
    let lora_guard = TempFileGuard::new("lora_nc_adapter", seed ^ (rank as u64), "gguf");

    let mut chosen = None;
    for attempt in 0..12u64 {
        let s = seed.wrapping_add(attempt.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let base_bytes = build_synth_nemochonk_gguf_bytes(s, SynthNemoChonkVariant::MiniNano);
        let (lora_bytes, lora_pairs) =
            build_synth_nemochonk_lora_gguf(s, rank, alpha_mode, trailing_unit_dims);
        std::fs::write(base_guard.path(), &base_bytes)
            .map_err(|e| lora_oracle_err(scenario, seed, attempt, "write_base", e.to_string()))?;
        std::fs::write(lora_guard.path(), &lora_bytes)
            .map_err(|e| lora_oracle_err(scenario, seed, attempt, "write_lora", e.to_string()))?;

        let gm = GgufModel::open(base_guard.path())
            .map_err(|e| lora_oracle_err(scenario, seed, attempt, "open_base", e.to_string()))?;
        let cfg = NemoChonkConfig::from_gguf(&gm)
            .map_err(|e| lora_oracle_err(scenario, seed, attempt, "cfg_base", e.to_string()))?;
        let tmap = NemoChonkTensorMap::from_gguf(&gm, &cfg)
            .map_err(|e| lora_oracle_err(scenario, seed, attempt, "tmap_base", e.to_string()))?;
        let oracle_base = OracleNemoChonkModelF64::from_gguf(&gm, &cfg)
            .map_err(|e| lora_oracle_err(scenario, seed, attempt, "oracle_base", e))?;
        let oracle_s10 = oracle_merge_lora_into_nemochonk_f64(&oracle_base, &lora_pairs, 1.0);
        let oracle_s05 = oracle_merge_lora_into_nemochonk_f64(&oracle_base, &lora_pairs, 0.5);
        if (oracle_lora_trajectory_conditioned(&oracle_base, &tok_seq)
            && oracle_lora_trajectory_conditioned(&oracle_s05, &tok_seq)
            && oracle_lora_trajectory_conditioned(&oracle_s10, &tok_seq))
            || attempt == 11
        {
            chosen = Some((gm, cfg, tmap, oracle_base, oracle_s05, oracle_s10, lora_bytes, lora_pairs));
            break;
        }
    }

    let (gm, cfg, tmap, oracle_base, oracle_s05, oracle_s10, lora_bytes, lora_pairs) = chosen
        .ok_or_else(|| lora_oracle_err(scenario, seed, 0, "choose_fixture", "missing".to_string()))?;

    let adapter_disk = LoraAdapter::open(lora_guard.path())
        .map_err(|e| lora_oracle_err(scenario, seed, 1, "LoraAdapter::open", e))?;
    let adapter_mem = LoraAdapter::from_bytes(&lora_bytes)
        .map_err(|e| lora_oracle_err(scenario, seed, 2, "LoraAdapter::from_bytes", e))?;
    let lora_gguf = GgufModel::open(lora_guard.path())
        .map_err(|e| lora_oracle_err(scenario, seed, 3, "open_lora_gguf", e.to_string()))?;
    let adapter_ref = LoraAdapter::from_gguf(&lora_gguf)
        .map_err(|e| lora_oracle_err(scenario, seed, 4, "LoraAdapter::from_gguf", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        adapter_disk.adapter_hash_u64() == adapter_mem.adapter_hash_u64()
            && adapter_disk.adapter_hash_u64() == adapter_ref.adapter_hash_u64()
            && adapter_disk.num_2d_pairs() == lora_pairs.len(),
        "LoraAdapter::open, from_gguf, and from_bytes produce identical adapter_hash_u64",
        || {
            format!(
                "disk={:#x} mem={:#x} ref={:#x}",
                adapter_disk.adapter_hash_u64(),
                adapter_mem.adapter_hash_u64(),
                adapter_ref.adapter_hash_u64()
            )
        },
    )?;
    checks += 1;

    let cpu_base = NemoChonkCpuModel::from_gguf(&gm, &cfg, &tmap)
        .map_err(|e| lora_oracle_err(scenario, seed, 6, "cpu_base", e))?;
    let mut cpu_lora = NemoChonkCpuModel::from_gguf(&gm, &cfg, &tmap)
        .map_err(|e| lora_oracle_err(scenario, seed, 7, "cpu_lora", e))?;
    let attached = cpu_lora
        .attach_lora(&adapter_disk)
        .map_err(|e| lora_oracle_err(scenario, seed, 8, "attach_lora", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        9,
        attached == lora_pairs.len()
            && cpu_lora.lora_pair_count == lora_pairs.len()
            && cpu_lora.lora_hash == adapter_disk.adapter_hash_u64(),
        "NemoChonkCpuModel::attach_lora binds all 8 MiniNano LoRA pairs cleanly",
        || format!("attached={attached} expected={}", lora_pairs.len()),
    )?;
    checks += 1;

    let mut st_no_adapter = NemoChonkState::new(&cfg, 16)
        .map_err(|e| lora_oracle_err(scenario, seed, 10, "st_base", e))?;
    let mut st_scale0 = NemoChonkState::new(&cfg, 16)
        .map_err(|e| lora_oracle_err(scenario, seed, 11, "st_s0", e))?;
    let mut st_scale05 = NemoChonkState::new(&cfg, 16)
        .map_err(|e| lora_oracle_err(scenario, seed, 12, "st_s05", e))?;
    let mut st_scale10 = NemoChonkState::new(&cfg, 16)
        .map_err(|e| lora_oracle_err(scenario, seed, 13, "st_s10", e))?;
    let mut ost_base = oracle_base.new_state();
    let mut ost_s05 = oracle_s05.new_state();
    let mut ost_s10 = oracle_s10.new_state();

    for (pos, &tok) in tok_seq.iter().enumerate() {
        let out_no = forward_token_cpu_with_lora(
            &cpu_base,
            &mut st_no_adapter,
            tok as u32,
            CpuMoePrecision::ExactF32,
            None,
            0.0,
        )
        .map_err(|e| lora_oracle_err(scenario, seed, 20 + pos as u64, "fwd_no", e))?;
        let out_s0 = forward_token_cpu_with_lora(
            &cpu_lora,
            &mut st_scale0,
            tok as u32,
            CpuMoePrecision::ExactF32,
            None,
            0.0,
        )
        .map_err(|e| lora_oracle_err(scenario, seed, 30 + pos as u64, "fwd_s0", e))?;
        let out_s05 = forward_token_cpu_with_lora(
            &cpu_lora,
            &mut st_scale05,
            tok as u32,
            CpuMoePrecision::ExactF32,
            None,
            0.5,
        )
        .map_err(|e| lora_oracle_err(scenario, seed, 40 + pos as u64, "fwd_s05", e))?;
        let out_s10 = forward_token_cpu_with_lora(
            &cpu_lora,
            &mut st_scale10,
            tok as u32,
            CpuMoePrecision::ExactF32,
            None,
            1.0,
        )
        .map_err(|e| lora_oracle_err(scenario, seed, 50 + pos as u64, "fwd_s10", e))?;

        let ref_base = oracle_base.forward_token(&mut ost_base, tok);
        let ref_s05 = oracle_s05.forward_token(&mut ost_s05, tok);
        let ref_s10 = oracle_s10.forward_token(&mut ost_s10, tok);

        check_invariant(
            SUITE,
            scenario,
            seed,
            60 + pos as u64,
            out_s0
                .logits
                .iter()
                .zip(out_no.logits.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
                && out_s0
                    .h_final
                    .iter()
                    .zip(out_no.h_final.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            "attached LoRA at scale=0.0 is bit-exact identical to no-adapter Official baseline",
            || format!("pos={pos} scale=0.0 diverged from baseline"),
        )?;

        check_vec_rel_l2(scenario, seed, 70 + pos as u64, "base_logits", &out_no.logits, &ref_base.logits, 1e-5)?;
        check_vec_rel_l2(scenario, seed, 80 + pos as u64, "s05_logits", &out_s05.logits, &ref_s05.logits, 1e-5)?;
        check_vec_rel_l2(scenario, seed, 90 + pos as u64, "s05_h_final", &out_s05.h_final, &ref_s05.h_final, 1e-5)?;
        check_vec_rel_l2(scenario, seed, 100 + pos as u64, "s10_logits", &out_s10.logits, &ref_s10.logits, 1e-5)?;
        check_vec_rel_l2(scenario, seed, 110 + pos as u64, "s10_h_final", &out_s10.h_final, &ref_s10.h_final, 1e-5)?;

        let s10_vs_base = rel_l2_f64(
            &out_s10.logits.iter().map(|&v| v as f64).collect::<Vec<_>>(),
            &ref_base.logits,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            120 + pos as u64,
            s10_vs_base > 1e-3,
            "scale=1.0 LoRA actively shifts logits relative to scale=0.0 baseline",
            || format!("pos={pos} s10_vs_base={s10_vs_base:.3e}"),
        )?;

        checks += 4;
    }

    cpu_lora.clear_lora();
    check_invariant(
        SUITE,
        scenario,
        seed,
        140,
        cpu_lora.lora_pair_count == 0 && cpu_lora.lora_hash == 0,
        "NemoChonkCpuModel::clear_lora resets adapter state cleanly",
        || "clear_lora did not zero fields".to_string(),
    )?;
    checks += 1;

    Ok(checks)
}

fn ensure_lora_probe_signal(x: &mut [f32], pair: &OracleLoraPairF64) {
    let a0 = &pair.a_row_major[..pair.in_dim];
    let dot: f64 = x
        .iter()
        .zip(a0.iter())
        .map(|(&xi, &ai)| (xi as f64) * ai)
        .sum();
    let sign = if dot >= 0.0 { 1.0f64 } else { -1.0f64 };
    for (xi, &ai) in x.iter_mut().zip(a0.iter()) {
        *xi += (sign * ai) as f32;
    }
}

fn oracle_matvec_f64(w: &[f64], out_dim: usize, in_dim: usize, x: &[f64]) -> Vec<f64> {
    assert_eq!(w.len(), out_dim * in_dim);
    assert_eq!(x.len(), in_dim);
    let mut y = vec![0.0f64; out_dim];
    for o in 0..out_dim {
        let row = &w[o * in_dim..(o + 1) * in_dim];
        let mut acc = 0.0f64;
        for i in 0..in_dim {
            acc += row[i] * x[i];
        }
        y[o] = acc;
    }
    y
}

fn run_dsv41_dense_trunk_lora_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "dsv41_dense_trunk_lora_diff";
    let mut rng = SimRng::new(seed ^ 0x4453_5634_4C52);
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        parse_dsv41_lora_target("blk.0.attn_output_b.weight")
            == Some((0, Dsv41LoraTarget::AttnOutputB))
            && parse_dsv41_lora_target("blk.1.ffn_down_shexp.weight")
                == Some((1, Dsv41LoraTarget::FfnDownShexp))
            && parse_dsv41_lora_target("blk.0.engram_kv.weight")
                == Some((0, Dsv41LoraTarget::EngramKv))
            && parse_dsv41_lora_target("blk.0.ffn_down_exps.weight")
                == Some((0, Dsv41LoraTarget::FfnDownExps))
            && parse_dsv41_lora_target("blk.0.unknown.weight").is_none(),
        "parse_dsv41_lora_target maps all 4 DSv4.1 LoRA target families",
        || "parse_dsv41_lora_target mismatch".to_string(),
    )?;
    checks += 1;

    let dims = Dsv41LoraDims {
        n_layers: 2,
        n_embd: 48,
        wo_b_in_dim: 64,
        n_ff_exp: 32,
        engram_in_dim: 64,
        engram_out_dim: 160,
    };

    let configs = [
        (1usize, SynthLoraAlphaMode::LegacyLoraAlpha(1.0f32.to_bits()), false),
        (3usize, SynthLoraAlphaMode::AdapterLoraAlpha(3.0f32.to_bits()), true),
        (8usize, SynthLoraAlphaMode::Omitted, true),
    ];

    for (ci, &(rank, alpha_mode, trailing)) in configs.iter().enumerate() {
        let (ds_bytes, ds_pairs) =
            build_synth_dsv41_lora_gguf(seed ^ (ci as u64), rank, alpha_mode, true, trailing);
        let adapter = LoraAdapter::from_bytes(&ds_bytes)
            .map_err(|e| lora_oracle_err(scenario, seed, ci as u64, "ds_from_bytes", e))?;

        let include_exps_err = Dsv41CpuLoraModel::from_adapter(dims, &adapter, true).is_err();
        let lora_model = Dsv41CpuLoraModel::from_adapter(dims, &adapter, false)
            .map_err(|e| lora_oracle_err(scenario, seed, 10 + ci as u64, "from_adapter", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            20 + ci as u64,
            include_exps_err
                && lora_model.pair_count == 5
                && lora_model.skipped_3d_pairs == 2
                && lora_model.adapter_hash == adapter.adapter_hash_u64()
                && lora_model.layers[0].attn_output_b.is_some()
                && lora_model.layers[0].ffn_down_shexp.is_some()
                && lora_model.layers[0].engram_kv.is_some()
                && lora_model.layers[1].attn_output_b.is_some()
                && lora_model.layers[1].ffn_down_shexp.is_some()
                && lora_model.layers[1].engram_kv.is_none(),
            "Dsv41CpuLoraModel loads 5 dense-trunk pairs, skips 2 3D expert pairs, and rejects include_experts=true",
            || format!("pair_count={} skipped={}", lora_model.pair_count, lora_model.skipped_3d_pairs),
        )?;

        let wo_b_f32: Vec<f32> = (0..(dims.n_embd * dims.wo_b_in_dim))
            .map(|_| rng.signed_f32(0.18))
            .collect();
        let shexp_f32: Vec<f32> = (0..(dims.n_embd * dims.n_ff_exp))
            .map(|_| rng.signed_f32(0.18))
            .collect();
        let ekv_f32: Vec<f32> = (0..(dims.engram_out_dim * dims.engram_in_dim))
            .map(|_| rng.signed_f32(0.15))
            .collect();

        let layer0 = Dsv41DenseTrunkCpuLayer {
            wo_b: wo_b_f32.clone(),
            wo_b_in_dim: dims.wo_b_in_dim,
            n_embd: dims.n_embd,
            ffn_down_shexp: shexp_f32.clone(),
            n_ff_exp: dims.n_ff_exp,
            engram_kv: Some(ekv_f32.clone()),
            engram_in_dim: dims.engram_in_dim,
            engram_out_dim: dims.engram_out_dim,
        };
        let p_wo = &ds_pairs[0];
        let p_sh = &ds_pairs[2];
        let p_en = &ds_pairs[4];
        let mut x_oa: Vec<f32> = (0..dims.wo_b_in_dim).map(|_| rng.signed_f32(1.1)).collect();
        let mut x_sh: Vec<f32> = (0..dims.n_ff_exp).map(|_| rng.signed_f32(1.1)).collect();
        let mut x_en: Vec<f32> = (0..dims.engram_in_dim).map(|_| rng.signed_f32(1.1)).collect();
        ensure_lora_probe_signal(&mut x_oa, p_wo);
        ensure_lora_probe_signal(&mut x_sh, p_sh);
        ensure_lora_probe_signal(&mut x_en, p_en);
        let x_oa_f64: Vec<f64> = x_oa.iter().map(|&v| v as f64).collect();
        let x_sh_f64: Vec<f64> = x_sh.iter().map(|&v| v as f64).collect();
        let x_en_f64: Vec<f64> = x_en.iter().map(|&v| v as f64).collect();

        let out_no = forward_dense_trunk_layer_cpu(&layer0, None, &x_oa, &x_sh, Some(&x_en), 0.0)
            .map_err(|e| lora_oracle_err(scenario, seed, 30 + ci as u64, "ds_fwd_no", e))?;
        let out_s0 = forward_dense_trunk_layer_cpu(
            &layer0,
            Some(&lora_model.layers[0]),
            &x_oa,
            &x_sh,
            Some(&x_en),
            0.0,
        )
        .map_err(|e| lora_oracle_err(scenario, seed, 35 + ci as u64, "ds_fwd_s0", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            40 + ci as u64,
            out_s0
                .attn_out_b
                .iter()
                .zip(out_no.attn_out_b.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
                && out_s0
                    .shexp_down
                    .iter()
                    .zip(out_no.shexp_down.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
                && out_s0
                    .engram_kv_proj
                    .as_ref()
                    .zip(out_no.engram_kv_proj.as_ref())
                    .is_some_and(|(a, b)| a.iter().zip(b.iter()).all(|(x, y)| x.to_bits() == y.to_bits())),
            "DSv4.1 CPU forward at lora_scale=0.0 is bit-exact identical to no-adapter baseline",
            || format!("case={ci} scale=0.0 diverged"),
        )?;

        for (si, &sc) in [0.5f32, 1.0f32].iter().enumerate() {
            let out_sc = forward_dense_trunk_layer_cpu(
                &layer0,
                Some(&lora_model.layers[0]),
                &x_oa,
                &x_sh,
                Some(&x_en),
                sc,
            )
            .map_err(|e| lora_oracle_err(scenario, seed, 50 + si as u64, "ds_fwd_sc", e))?;

            let mut w_wo_eff: Vec<f64> = wo_b_f32.iter().map(|&v| v as f64).collect();
            let mut w_sh_eff: Vec<f64> = shexp_f32.iter().map(|&v| v as f64).collect();
            let mut w_en_eff: Vec<f64> = ekv_f32.iter().map(|&v| v as f64).collect();
            p_wo.merge_into_base_matrix_f64(&mut w_wo_eff, sc as f64);
            p_sh.merge_into_base_matrix_f64(&mut w_sh_eff, sc as f64);
            p_en.merge_into_base_matrix_f64(&mut w_en_eff, sc as f64);

            let ref_wo = oracle_matvec_f64(&w_wo_eff, dims.n_embd, dims.wo_b_in_dim, &x_oa_f64);
            let ref_sh = oracle_matvec_f64(&w_sh_eff, dims.n_embd, dims.n_ff_exp, &x_sh_f64);
            let ref_en = oracle_matvec_f64(&w_en_eff, dims.engram_out_dim, dims.engram_in_dim, &x_en_f64);

            check_vec_rel_l2(scenario, seed, 60 + si as u64, "ds_wo_b", &out_sc.attn_out_b, &ref_wo, 1e-5)?;
            check_vec_rel_l2(scenario, seed, 70 + si as u64, "ds_shexp", &out_sc.shexp_down, &ref_sh, 1e-5)?;
            let got_en = out_sc.engram_kv_proj.as_deref().ok_or_else(|| {
                lora_oracle_err(scenario, seed, 80, "ds_engram", "missing engram_kv_proj".to_string())
            })?;
            check_vec_rel_l2(scenario, seed, 80 + si as u64, "ds_engram_kv", got_en, &ref_en, 1e-5)?;

            if (sc - 1.0).abs() < 1e-6 {
                let shift_wo = rel_l2_f64(
                    &out_sc.attn_out_b.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                    &out_no.attn_out_b.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                );
                let shift_sh = rel_l2_f64(
                    &out_sc.shexp_down.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                    &out_no.shexp_down.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                );
                let base_en = out_no.engram_kv_proj.as_deref().ok_or_else(|| {
                    lora_oracle_err(scenario, seed, 84, "ds_engram_no", "missing engram_kv_proj".to_string())
                })?;
                let shift_en = rel_l2_f64(
                    &got_en.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                    &base_en.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                );
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    85,
                    shift_wo > 1e-3 && shift_sh > 1e-3 && shift_en > 1e-3,
                    "DSv4.1 LoRA at scale=1.0 actively modifies attn_output_b, ffn_down_shexp, and engram_kv",
                    || format!("shift_wo={shift_wo:.3e} shift_sh={shift_sh:.3e} shift_en={shift_en:.3e}"),
                )?;
            }
        }

        if let Some(ref pair_wo) = lora_model.layers[0].attn_output_b {
            let row_scales = [0.0f32, 1.0, 0.5, 0.0];
            let mut x_batch = Vec::with_capacity(4 * dims.wo_b_in_dim);
            let mut y_base_batch = Vec::with_capacity(4 * dims.n_embd);
            for _ in 0..4 {
                for _ in 0..dims.wo_b_in_dim {
                    x_batch.push(rng.signed_f32(1.0));
                }
                for _ in 0..dims.n_embd {
                    y_base_batch.push(rng.signed_f32(0.7));
                }
            }
            let mut y_batch = y_base_batch.clone();
            pair_wo
                .apply_add_batch(&x_batch, &mut y_batch, &row_scales)
                .map_err(|e| lora_oracle_err(scenario, seed, 90, "apply_add_batch", e))?;
            for (r, &sc) in row_scales.iter().enumerate() {
                let got_r = &y_batch[r * dims.n_embd..(r + 1) * dims.n_embd];
                let base_r = &y_base_batch[r * dims.n_embd..(r + 1) * dims.n_embd];
                if sc == 0.0 {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        91 + r as u64,
                        got_r.iter().zip(base_r.iter()).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "mixed-batch apply_add_batch leaves scale=0.0 Official rows bit-exact untouched",
                        || format!("row={r} modified despite scale=0.0"),
                    )?;
                } else {
                    let xr_f64: Vec<f64> = x_batch[r * dims.wo_b_in_dim..(r + 1) * dims.wo_b_in_dim]
                        .iter()
                        .map(|&v| v as f64)
                        .collect();
                    let delta = p_wo.apply_delta_f64(&xr_f64, sc as f64);
                    let ref_r: Vec<f64> = base_r
                        .iter()
                        .zip(delta.iter())
                        .map(|(&b, &d)| (b as f64) + d)
                        .collect();
                    check_vec_rel_l2(scenario, seed, 91 + r as u64, "ds_batch_row", got_r, &ref_r, 1e-5)?;
                }
            }
        }
        checks += 6;
    }

    Ok(checks)
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);

    let phase1 = run_seeds_parallel(&cfg.seeds, sim_threads(), |_idx, seed| {
        let c1 = run_lora_format_and_matvec_diff(seed)?;
        let c2 = run_dsv41_dense_trunk_lora_diff(seed)?;
        Ok(c1 + c2)
    })?;
    for &c in &phase1 {
        report.seeds_run += 1;
        report.ticks_total += 8;
        report.checks_passed += c;
    }

    for &seed in cfg.heavy_seeds() {
        report.checks_passed += run_nemochonk_e2e_lora_diff(
            seed,
            3,
            SynthLoraAlphaMode::AdapterLoraAlpha(3.0f32.to_bits()),
            false,
        )?;
        report.checks_passed += run_nemochonk_e2e_lora_diff(
            seed ^ 0x55AA_1234,
            1,
            SynthLoraAlphaMode::LegacyLoraAlpha(1.0f32.to_bits()),
            true,
        )?;
        report.checks_passed += run_nemochonk_e2e_lora_diff(
            seed ^ 0xAA55_5678,
            8,
            SynthLoraAlphaMode::Omitted,
            true,
        )?;
        report.ticks_total += 12;
    }

    Ok(report)
}
