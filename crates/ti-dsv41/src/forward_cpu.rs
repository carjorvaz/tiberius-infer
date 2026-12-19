use ti_format::lora::{validate_lora_scale, LoraAdapter};

use crate::ptx::DSV41_LORA_MAX_RANK;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dsv41LoraTarget {
    AttnOutputB,
    FfnDownShexp,
    EngramKv,
    FfnDownExps,
}

pub fn parse_dsv41_lora_target(base_name: &str) -> Option<(usize, Dsv41LoraTarget)> {
    let rest = base_name.strip_prefix("blk.")?;
    let dot = rest.find('.')?;
    let layer = rest[..dot].parse::<usize>().ok()?;
    let suffix = &rest[dot + 1..];
    let stem = suffix.strip_suffix(".weight").unwrap_or(suffix);
    let target = match stem {
        "attn_output_b" => Dsv41LoraTarget::AttnOutputB,
        "ffn_down_shexp" => Dsv41LoraTarget::FfnDownShexp,
        "engram_kv" => Dsv41LoraTarget::EngramKv,
        "ffn_down_exps" => Dsv41LoraTarget::FfnDownExps,
        _ => return None,
    };
    Some((layer, target))
}

#[derive(Clone, Debug)]
pub struct Dsv41CpuLoraPair {
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub a: Vec<f32>,
    pub b_t: Vec<f32>,
}

impl Dsv41CpuLoraPair {
    pub fn new(
        rank: usize,
        in_dim: usize,
        out_dim: usize,
        a: Vec<f32>,
        b_t: Vec<f32>,
    ) -> Result<Self, String> {
        if rank == 0 || rank > DSV41_LORA_MAX_RANK {
            return Err(format!(
                "dsv41 LoRA rank {rank} outside supported 1..={DSV41_LORA_MAX_RANK}"
            ));
        }
        if a.len() != rank.saturating_mul(in_dim) {
            return Err(format!(
                "dsv41 LoRA A len {} != rank*in_dim ({rank}*{in_dim})",
                a.len()
            ));
        }
        if b_t.len() != rank.saturating_mul(out_dim) {
            return Err(format!(
                "dsv41 LoRA B_T len {} != rank*out_dim ({rank}*{out_dim})",
                b_t.len()
            ));
        }
        Ok(Self {
            rank,
            in_dim,
            out_dim,
            a,
            b_t,
        })
    }

    pub fn apply_add(&self, x: &[f32], y: &mut [f32], scale: f32) -> Result<(), String> {
        if scale == 0.0 {
            return Ok(());
        }
        if x.len() != self.in_dim {
            return Err(format!(
                "dsv41 LoRA x len {} != in_dim {}",
                x.len(),
                self.in_dim
            ));
        }
        if y.len() != self.out_dim {
            return Err(format!(
                "dsv41 LoRA y len {} != out_dim {}",
                y.len(),
                self.out_dim
            ));
        }
        let mut h = [0.0f32; DSV41_LORA_MAX_RANK];
        for r in 0..self.rank {
            let a_row = &self.a[r * self.in_dim..(r + 1) * self.in_dim];
            let mut acc = 0.0f32;
            for i in 0..self.in_dim {
                acc += a_row[i] * x[i];
            }
            h[r] = acc * scale;
        }
        for r in 0..self.rank {
            let hr = h[r];
            let b_row = &self.b_t[r * self.out_dim..(r + 1) * self.out_dim];
            for o in 0..self.out_dim {
                y[o] += hr * b_row[o];
            }
        }
        Ok(())
    }

    pub fn apply_add_batch(
        &self,
        x: &[f32],
        y: &mut [f32],
        row_scales: &[f32],
    ) -> Result<(), String> {
        let m = row_scales.len();
        if x.len() != m.saturating_mul(self.in_dim) {
            return Err(format!(
                "dsv41 LoRA batch x len {} != m*in_dim ({m}*{})",
                x.len(),
                self.in_dim
            ));
        }
        if y.len() != m.saturating_mul(self.out_dim) {
            return Err(format!(
                "dsv41 LoRA batch y len {} != m*out_dim ({m}*{})",
                y.len(),
                self.out_dim
            ));
        }
        for row in 0..m {
            let s = row_scales[row];
            if s == 0.0 {
                continue;
            }
            self.apply_add(
                &x[row * self.in_dim..(row + 1) * self.in_dim],
                &mut y[row * self.out_dim..(row + 1) * self.out_dim],
                s,
            )?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default)]
pub struct Dsv41LayerCpuLora {
    pub attn_output_b: Option<Dsv41CpuLoraPair>,
    pub ffn_down_shexp: Option<Dsv41CpuLoraPair>,
    pub engram_kv: Option<Dsv41CpuLoraPair>,
}

#[derive(Clone, Debug)]
pub struct Dsv41CpuLoraModel {
    pub layers: Vec<Dsv41LayerCpuLora>,
    pub adapter_hash: u64,
    pub pair_count: usize,
    pub skipped_3d_pairs: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Dsv41LoraDims {
    pub n_layers: usize,
    pub n_embd: usize,
    pub wo_b_in_dim: usize,
    pub n_ff_exp: usize,
    pub engram_in_dim: usize,
    pub engram_out_dim: usize,
}

impl Dsv41CpuLoraModel {
    pub fn from_adapter(
        dims: Dsv41LoraDims,
        adapter: &LoraAdapter,
        include_experts: bool,
    ) -> Result<Self, String> {
        if let Some(arch) = adapter.architecture() {
            if !matches!(arch, "deepseek41" | "deepseek2") {
                return Err(format!(
                    "dsv41 LoRA architecture mismatch: expected deepseek41/deepseek2, got {arch}"
                ));
            }
        }
        let mut layers = vec![Dsv41LayerCpuLora::default(); dims.n_layers];
        let mut pair_count = 0usize;
        let mut skipped_3d_pairs = 0usize;
        for (base_name, spec) in adapter.pairs() {
            let Some((il, target)) = parse_dsv41_lora_target(base_name) else {
                if spec.is_3d_experts && !include_experts {
                    skipped_3d_pairs = skipped_3d_pairs.saturating_add(1);
                    continue;
                }
                return Err(format!("unsupported dsv41 LoRA target '{base_name}'"));
            };
            if il >= dims.n_layers {
                return Err(format!(
                    "dsv41 LoRA target '{base_name}' layer {il} >= block_count {}",
                    dims.n_layers
                ));
            }
            if target == Dsv41LoraTarget::FfnDownExps || spec.is_3d_experts {
                if !include_experts {
                    skipped_3d_pairs = skipped_3d_pairs.saturating_add(1);
                    continue;
                }
                return Err(format!(
                    "dsv41 3D routed expert LoRA '{base_name}' requested via --lora-include-experts is unsupported in live dense-trunk LoRA mode"
                ));
            }
            if spec.rank == 0 || spec.rank > DSV41_LORA_MAX_RANK {
                return Err(format!(
                    "dsv41 LoRA '{base_name}' rank {} outside 1..={DSV41_LORA_MAX_RANK}",
                    spec.rank
                ));
            }
            let (exp_in, exp_out) = match target {
                Dsv41LoraTarget::AttnOutputB => (dims.wo_b_in_dim, dims.n_embd),
                Dsv41LoraTarget::FfnDownShexp => (dims.n_ff_exp, dims.n_embd),
                Dsv41LoraTarget::EngramKv => (dims.engram_in_dim, dims.engram_out_dim),
                Dsv41LoraTarget::FfnDownExps => {
                    return Err(format!("dsv41 3D routed expert LoRA '{base_name}' unsupported"));
                }
            };
            if spec.in_dim != exp_in || spec.out_dim != exp_out {
                return Err(format!(
                    "dsv41 LoRA '{base_name}' shape ({}, {}) != expected ({exp_in}, {exp_out})",
                    spec.in_dim, spec.out_dim
                ));
            }
            let (a, b_t) = adapter.load_pair_f32(base_name)?;
            let pair = Dsv41CpuLoraPair::new(spec.rank, spec.in_dim, spec.out_dim, a, b_t)?;
            match target {
                Dsv41LoraTarget::AttnOutputB => layers[il].attn_output_b = Some(pair),
                Dsv41LoraTarget::FfnDownShexp => layers[il].ffn_down_shexp = Some(pair),
                Dsv41LoraTarget::EngramKv => layers[il].engram_kv = Some(pair),
                Dsv41LoraTarget::FfnDownExps => {}
            }
            pair_count = pair_count.saturating_add(1);
        }
        Ok(Self {
            layers,
            adapter_hash: adapter.adapter_hash_u64(),
            pair_count,
            skipped_3d_pairs,
        })
    }
}

#[derive(Clone, Debug)]
pub struct Dsv41DenseTrunkCpuLayer {
    pub wo_b: Vec<f32>,
    pub wo_b_in_dim: usize,
    pub n_embd: usize,
    pub ffn_down_shexp: Vec<f32>,
    pub n_ff_exp: usize,
    pub engram_kv: Option<Vec<f32>>,
    pub engram_in_dim: usize,
    pub engram_out_dim: usize,
}

#[derive(Clone, Debug)]
pub struct Dsv41DenseTrunkCpuOut {
    pub attn_out_b: Vec<f32>,
    pub shexp_down: Vec<f32>,
    pub engram_kv_proj: Option<Vec<f32>>,
}

fn matvec_row_major_f32(w: &[f32], x: &[f32], out_dim: usize, in_dim: usize) -> Result<Vec<f32>, String> {
    if x.len() != in_dim {
        return Err(format!("matvec x len {} != in_dim {in_dim}", x.len()));
    }
    if w.len() != out_dim.saturating_mul(in_dim) {
        return Err(format!(
            "matvec w len {} != out_dim*in_dim ({out_dim}*{in_dim})",
            w.len()
        ));
    }
    let mut y = vec![0.0f32; out_dim];
    for o in 0..out_dim {
        let row = &w[o * in_dim..(o + 1) * in_dim];
        let mut acc = 0.0f32;
        for i in 0..in_dim {
            acc += row[i] * x[i];
        }
        y[o] = acc;
    }
    Ok(y)
}

pub fn forward_dense_trunk_layer_cpu(
    layer: &Dsv41DenseTrunkCpuLayer,
    lora: Option<&Dsv41LayerCpuLora>,
    x_oa: &[f32],
    x_shexp_mid: &[f32],
    x_engram: Option<&[f32]>,
    lora_scale: f32,
) -> Result<Dsv41DenseTrunkCpuOut, String> {
    let scale = validate_lora_scale(lora_scale)?;
    let mut attn_out_b = matvec_row_major_f32(&layer.wo_b, x_oa, layer.n_embd, layer.wo_b_in_dim)?;
    let mut shexp_down =
        matvec_row_major_f32(&layer.ffn_down_shexp, x_shexp_mid, layer.n_embd, layer.n_ff_exp)?;
    let mut engram_kv_proj = match (&layer.engram_kv, x_engram) {
        (Some(w_ekv), Some(xe)) => Some(matvec_row_major_f32(
            w_ekv,
            xe,
            layer.engram_out_dim,
            layer.engram_in_dim,
        )?),
        (None, None) => None,
        (Some(_), None) => {
            return Err("dsv41 dense trunk layer has engram_kv weight but no x_engram input".to_string());
        }
        (None, Some(_)) => {
            return Err("dsv41 dense trunk layer got x_engram input without engram_kv weight".to_string());
        }
    };

    if scale != 0.0 {
        if let Some(ll) = lora {
            if let Some(ref pair) = ll.attn_output_b {
                pair.apply_add(x_oa, &mut attn_out_b, scale)?;
            }
            if let Some(ref pair) = ll.ffn_down_shexp {
                pair.apply_add(x_shexp_mid, &mut shexp_down, scale)?;
            }
            if let (Some(ref pair), Some(xe), Some(ref mut y_ekv)) =
                (&ll.engram_kv, x_engram, &mut engram_kv_proj)
            {
                pair.apply_add(xe, y_ekv, scale)?;
            }
        }
    }

    Ok(Dsv41DenseTrunkCpuOut {
        attn_out_b,
        shexp_down,
        engram_kv_proj,
    })
}
