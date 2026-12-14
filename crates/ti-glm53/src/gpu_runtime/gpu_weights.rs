use std::collections::BTreeMap;

use ti_cuda::ffi::CUdeviceptr;
use ti_cuda::{CudaBuffer, CudaContext, CudaPinnedBuffer, CudaStream};
use ti_format::safetensors::{SafetensorsDtype, SafetensorsModel};

use crate::config::{Glm53Config, Glm53KvQuant};
use crate::exl3_cpu::repack_unit128_to_row_major_tiles;
use crate::exl3_loader::{
    DenseTensorSpec, Exl3IndexerTensors, Exl3KvBProj, Exl3LayerMlpTensors, Exl3LayerTensors,
    Exl3ModelMap, Exl3MtpTensors, Exlr8QhealOverlay, Exlr8UnitLayout,
    Exlr8V4DenseLayerMap, Exlr8V4OpenedRelease, Glm53MatrixSpec, Glm53MatrixView, TrellisCodebook,
    EXLR8_PROJ_DOWN, EXLR8_PROJ_GATE, EXLR8_PROJ_UP,
};
use crate::exl3_math::{
    codebook_kernel_id, decode_safetensors_vec_f32, f32_to_f16_rne, EXL3_HADAMARD_DIM,
};

use super::trunk::Glm53CudaKernels;

fn upload_bytes(
    ctx: &CudaContext,
    stream: &CudaStream,
    bytes: &[u8],
) -> Result<(CudaBuffer, usize), String> {
    let alloc_len = bytes.len().max(16);
    let buf = ctx.alloc_bytes(alloc_len)?;
    if !bytes.is_empty() {
        buf.upload_async(bytes, stream)?;
    }
    Ok((buf, alloc_len))
}

fn upload_f32_slice(
    ctx: &CudaContext,
    stream: &CudaStream,
    data: &[f32],
) -> Result<(CudaBuffer, usize), String> {
    let nbytes = data.len().saturating_mul(4).max(16);
    let buf = ctx.alloc_bytes(nbytes)?;
    if !data.is_empty() {
        buf.upload_async(data, stream)?;
    }
    Ok((buf, nbytes))
}

fn upload_u32_slice(
    ctx: &CudaContext,
    stream: &CudaStream,
    data: &[u32],
) -> Result<(CudaBuffer, usize), String> {
    let nbytes = data.len().saturating_mul(4).max(16);
    let buf = ctx.alloc_bytes(nbytes)?;
    if !data.is_empty() {
        buf.upload_async(data, stream)?;
    }
    Ok((buf, nbytes))
}

fn upload_u16_slice(
    ctx: &CudaContext,
    stream: &CudaStream,
    data: &[u16],
) -> Result<(CudaBuffer, usize), String> {
    let nbytes = data.len().saturating_mul(2).max(16);
    let buf = ctx.alloc_bytes(nbytes)?;
    if !data.is_empty() {
        buf.upload_async(data, stream)?;
    }
    Ok((buf, nbytes))
}

fn decode_dense_with_override_f32(
    st: &SafetensorsModel,
    spec: &DenseTensorSpec,
    layer: Option<usize>,
    qheal: Option<&Exlr8QhealOverlay>,
) -> Result<Vec<f32>, String> {
    let raw = if let Some(ov) = qheal {
        if let Some(il) = layer {
            if let Some(b) = ov.dense_override_bytes(il, &spec.key) {
                b
            } else if let Some(b) = ov.vocab_override_bytes(&spec.key) {
                b
            } else {
                st.tensor_bytes(&spec.key)
                    .ok_or_else(|| format!("missing safetensors tensor {}", spec.key))?
            }
        } else if let Some(b) = ov.vocab_override_bytes(&spec.key) {
            b
        } else if let Some(b) = ov.dense_overrides.get(&spec.key) {
            b.as_slice()
        } else {
            st.tensor_bytes(&spec.key)
                .ok_or_else(|| format!("missing safetensors tensor {}", spec.key))?
        }
    } else {
        st.tensor_bytes(&spec.key)
            .ok_or_else(|| format!("missing safetensors tensor {}", spec.key))?
    };
    let elem_b = spec.dtype.elem_bytes().max(1);
    let elems = raw.len() / elem_b;
    let mut out = vec![0.0f32; elems];
    decode_safetensors_vec_f32(raw, spec.dtype, &mut out)?;
    Ok(out)
}

fn transpose_bf16_bytes(src: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>, String> {
    let expected = rows
        .checked_mul(cols)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| "transpose_bf16_bytes size overflow".to_string())?;
    if src.len() != expected {
        return Err(format!(
            "transpose_bf16_bytes len {} != expected {expected} (rows={rows}, cols={cols})",
            src.len()
        ));
    }
    let mut dst = vec![0u8; expected];
    for r in 0..rows {
        for c in 0..cols {
            let s = (r * cols + c) * 2;
            let d = (c * rows + r) * 2;
            dst[d] = src[s];
            dst[d + 1] = src[s + 1];
        }
    }
    Ok(dst)
}

pub enum GpuMatrix {
    Trellis16x16 {
        trellis: CudaBuffer,
        suh: CudaBuffer,
        svh: CudaBuffer,
        k: usize,
        n: usize,
        bits: u8,
        codebook: TrellisCodebook,
        bytes: usize,
    },
    Unit128MixedOut {
        trellis: CudaBuffer,
        suh_table: CudaBuffer,
        svh: CudaBuffer,
        unit_desc: CudaBuffer,
        unit_order: CudaBuffer,
        suh_groups: Vec<(usize, usize, usize)>,
        n_suh: usize,
        n_units: usize,
        k: usize,
        n: usize,
        bytes: usize,
    },
    Fp8E4m3Block128 {
        qweight: CudaBuffer,
        scale_inv: CudaBuffer,
        rows: usize,
        cols: usize,
        bytes: usize,
    },
    Int8G64 {
        qweight: CudaBuffer,
        scales_f16: CudaBuffer,
        rows: usize,
        cols: usize,
        bytes: usize,
    },
    MxFp8 {
        qweight: CudaBuffer,
        e8m0: CudaBuffer,
        rows: usize,
        cols: usize,
        bytes: usize,
    },
    DenseBf16 {
        data: CudaBuffer,
        rows: usize,
        cols: usize,
        bytes: usize,
    },
    DenseF16 {
        data: CudaBuffer,
        rows: usize,
        cols: usize,
        bytes: usize,
    },
    DenseF32 {
        data: CudaBuffer,
        rows: usize,
        cols: usize,
        bytes: usize,
    },
}

impl GpuMatrix {
    pub fn upload(
        ctx: &CudaContext,
        stream: &CudaStream,
        st: &SafetensorsModel,
        spec: &Glm53MatrixSpec,
    ) -> Result<Self, String> {
        let view = spec.resolve_view(st)?;
        Self::upload_view(ctx, stream, &view)
    }

    pub fn upload_view(
        ctx: &CudaContext,
        stream: &CudaStream,
        view: &Glm53MatrixView<'_>,
    ) -> Result<Self, String> {
        match *view {
            Glm53MatrixView::Trellis16x16 {
                trellis,
                suh,
                suh_dtype,
                svh,
                svh_dtype,
                codebook,
                bits,
                in_features,
                out_features,
                had_k,
                had_n,
                ..
            } => {
                if had_k != EXL3_HADAMARD_DIM || had_n != EXL3_HADAMARD_DIM {
                    return Err(format!(
                        "GpuMatrix::Trellis16x16 requires had_k=had_n={EXL3_HADAMARD_DIM}, got ({had_k},{had_n})"
                    ));
                }
                let mut suh_f32 = vec![0.0f32; in_features];
                let mut svh_f32 = vec![0.0f32; out_features];
                decode_safetensors_vec_f32(suh, suh_dtype, &mut suh_f32)?;
                decode_safetensors_vec_f32(svh, svh_dtype, &mut svh_f32)?;
                let (d_t, b_t) = upload_bytes(ctx, stream, trellis)?;
                let (d_suh, b_suh) = upload_f32_slice(ctx, stream, &suh_f32)?;
                let (d_svh, b_svh) = upload_f32_slice(ctx, stream, &svh_f32)?;
                Ok(Self::Trellis16x16 {
                    trellis: d_t,
                    suh: d_suh,
                    svh: d_svh,
                    k: in_features,
                    n: out_features,
                    bits,
                    codebook,
                    bytes: b_t + b_suh + b_svh,
                })
            }
            Glm53MatrixView::Unit128Trellis {
                trellis,
                suh,
                suh_dtype,
                svh,
                svh_dtype,
                codebook,
                bits,
                layout,
                in_features,
                out_features,
                ..
            } => {
                let repacked = repack_unit128_to_row_major_tiles(
                    trellis,
                    in_features,
                    out_features,
                    bits,
                    layout,
                )?;
                let mut suh_f32 = vec![0.0f32; in_features];
                let mut svh_f32 = vec![0.0f32; out_features];
                decode_safetensors_vec_f32(suh, suh_dtype, &mut suh_f32)?;
                decode_safetensors_vec_f32(svh, svh_dtype, &mut svh_f32)?;
                let (d_t, b_t) = upload_bytes(ctx, stream, &repacked)?;
                let (d_suh, b_suh) = upload_f32_slice(ctx, stream, &suh_f32)?;
                let (d_svh, b_svh) = upload_f32_slice(ctx, stream, &svh_f32)?;
                Ok(Self::Trellis16x16 {
                    trellis: d_t,
                    suh: d_suh,
                    svh: d_svh,
                    k: in_features,
                    n: out_features,
                    bits,
                    codebook,
                    bytes: b_t + b_suh + b_svh,
                })
            }
            Glm53MatrixView::Fp8E4m3Block128 {
                weights,
                scale_inv,
                scale_dtype,
                in_features,
                out_features,
                ..
            } => {
                let s_rows = out_features.div_ceil(128);
                let s_cols = in_features.div_ceil(128);
                let mut s_f32 = vec![0.0f32; s_rows * s_cols];
                decode_safetensors_vec_f32(scale_inv, scale_dtype, &mut s_f32)?;
                let (d_w, b_w) = upload_bytes(ctx, stream, weights)?;
                let (d_s, b_s) = upload_f32_slice(ctx, stream, &s_f32)?;
                Ok(Self::Fp8E4m3Block128 {
                    qweight: d_w,
                    scale_inv: d_s,
                    rows: out_features,
                    cols: in_features,
                    bytes: b_w + b_s,
                })
            }
            Glm53MatrixView::Int8G64 {
                weights,
                scales,
                scale_dtype,
                in_features,
                out_features,
                group_size,
                ..
            } => {
                let groups = in_features / group_size.max(1);
                let n_scales = out_features.saturating_mul(groups);
                let scales_u16: Vec<u16> = if scale_dtype == SafetensorsDtype::F16 {
                    scales
                        .chunks_exact(2)
                        .map(|ch| u16::from_le_bytes([ch[0], ch[1]]))
                        .collect()
                } else {
                    let mut sf = vec![0.0f32; n_scales];
                    decode_safetensors_vec_f32(scales, scale_dtype, &mut sf)?;
                    sf.into_iter().map(f32_to_f16_rne).collect()
                };
                let (d_w, b_w) = upload_bytes(ctx, stream, weights)?;
                let (d_s, b_s) = upload_u16_slice(ctx, stream, &scales_u16)?;
                Ok(Self::Int8G64 {
                    qweight: d_w,
                    scales_f16: d_s,
                    rows: out_features,
                    cols: in_features,
                    bytes: b_w + b_s,
                })
            }
            Glm53MatrixView::MxFp8 {
                weights,
                e8m0,
                in_features,
                out_features,
                ..
            } => {
                let (d_w, b_w) = upload_bytes(ctx, stream, weights)?;
                let (d_e, b_e) = upload_bytes(ctx, stream, e8m0)?;
                Ok(Self::MxFp8 {
                    qweight: d_w,
                    e8m0: d_e,
                    rows: out_features,
                    cols: in_features,
                    bytes: b_w + b_e,
                })
            }
            Glm53MatrixView::Dense {
                data,
                dtype,
                in_features,
                out_features,
                ..
            } => match dtype {
                SafetensorsDtype::BF16 => {
                    let (d_w, b_w) = upload_bytes(ctx, stream, data)?;
                    Ok(Self::DenseBf16 {
                        data: d_w,
                        rows: out_features,
                        cols: in_features,
                        bytes: b_w,
                    })
                }
                SafetensorsDtype::F16 => {
                    let (d_w, b_w) = upload_bytes(ctx, stream, data)?;
                    Ok(Self::DenseF16 {
                        data: d_w,
                        rows: out_features,
                        cols: in_features,
                        bytes: b_w,
                    })
                }
                SafetensorsDtype::F32 => {
                    let (d_w, b_w) = upload_bytes(ctx, stream, data)?;
                    Ok(Self::DenseF32 {
                        data: d_w,
                        rows: out_features,
                        cols: in_features,
                        bytes: b_w,
                    })
                }
                other => {
                    let elems = out_features.saturating_mul(in_features);
                    let mut f32_buf = vec![0.0f32; elems];
                    decode_safetensors_vec_f32(data, other, &mut f32_buf)?;
                    let (d_w, b_w) = upload_f32_slice(ctx, stream, &f32_buf)?;
                    Ok(Self::DenseF32 {
                        data: d_w,
                        rows: out_features,
                        cols: in_features,
                        bytes: b_w,
                    })
                }
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_exlr8_v4_gate_or_up(
        ctx: &CudaContext,
        stream: &CudaStream,
        rel: &Exlr8V4OpenedRelease,
        layer: usize,
        shared: bool,
        expert: usize,
        is_up: bool,
    ) -> Result<Self, String> {
        let idx = rel
            .expert_index(layer)
            .ok_or_else(|| format!("exlr8 v4 missing expert index for layer {layer}"))?;
        let proj = if is_up {
            EXLR8_PROJ_UP
        } else {
            EXLR8_PROJ_GATE
        };
        let hidden_dim = idx.hidden_dim;
        let inter_dim = idx.inter_dim;
        let n_units = idx.n_units;
        let n_blocks = idx.n_blocks_in;
        let signs_in = idx.signs_in_raw()?;

        let mut bindings = Vec::with_capacity(n_units);
        rel.fill_expert_units(layer, shared, expert, proj, &mut bindings)?;
        let Some(first) = bindings.first().copied() else {
            return Err(format!(
                "exlr8 v4 L{layer} shared={shared} e={expert} proj={proj} has zero units"
            ));
        };
        let uniform = bindings
            .iter()
            .all(|b| b.bits == first.bits && b.codebook == first.codebook);

        if uniform {
            let mut su_block = vec![0.0f32; n_blocks];
            let mut svh = vec![0.0f32; inter_dim];
            idx.decode_gate_up_su_block_f32(
                shared,
                first.bits,
                is_up,
                expert,
                rel.qheal.as_ref(),
                &mut su_block,
            )?;
            idx.decode_gate_up_svh_f32(
                shared,
                first.bits,
                is_up,
                expert,
                rel.qheal.as_ref(),
                &mut svh,
            )?;
            let mut suh = vec![0.0f32; hidden_dim];
            for b in 0..n_blocks {
                let sc = su_block[b];
                let base = b * EXL3_HADAMARD_DIM;
                for i in 0..EXL3_HADAMARD_DIM {
                    suh[base + i] = (signs_in[base + i] as i8 as f32) * sc;
                }
            }
            let total_raw: usize = bindings.iter().map(|b| b.bytes.len()).sum();
            let mut concat = Vec::with_capacity(total_raw);
            for b in &bindings {
                concat.extend_from_slice(b.bytes);
            }
            let repacked = repack_unit128_to_row_major_tiles(
                &concat,
                hidden_dim,
                inter_dim,
                first.bits,
                Exlr8UnitLayout::OutMajor,
            )?;
            let (d_t, b_t) = upload_bytes(ctx, stream, &repacked)?;
            let (d_suh, b_suh) = upload_f32_slice(ctx, stream, &suh)?;
            let (d_svh, b_svh) = upload_f32_slice(ctx, stream, &svh)?;
            return Ok(Self::Trellis16x16 {
                trellis: d_t,
                suh: d_suh,
                svh: d_svh,
                k: hidden_dim,
                n: inter_dim,
                bits: first.bits,
                codebook: first.codebook,
                bytes: b_t + b_suh + b_svh,
            });
        }

        let mut unique_bits: Vec<u8> = Vec::new();
        let mut suh_table_host: Vec<f32> = Vec::new();
        let mut svh_host = vec![0.0f32; inter_dim];
        let mut trellis_concat: Vec<u8> = Vec::new();
        let mut unit_meta: Vec<(u32, u8, u8, u8)> = Vec::with_capacity(n_units);
        let mut su_block_tmp = vec![0.0f32; n_blocks];

        for (u, binding) in bindings.iter().enumerate() {
            if binding.bytes.len() % 4 != 0 {
                return Err(format!(
                    "exlr8 v4 L{layer} e={expert} u={u} trellis bytes {} not u32-aligned",
                    binding.bytes.len()
                ));
            }
            let suh_idx = if let Some(pos) = unique_bits.iter().position(|&b| b == binding.bits) {
                pos
            } else {
                let pos = unique_bits.len();
                if pos >= 8 {
                    return Err(format!(
                        "exlr8 v4 L{layer} e={expert} exceeds max 8 distinct unit widths"
                    ));
                }
                unique_bits.push(binding.bits);
                idx.decode_gate_up_su_block_f32(
                    shared,
                    binding.bits,
                    is_up,
                    expert,
                    rel.qheal.as_ref(),
                    &mut su_block_tmp,
                )?;
                let base_suh = suh_table_host.len();
                suh_table_host.resize(base_suh + hidden_dim, 0.0);
                for b in 0..n_blocks {
                    let sc = su_block_tmp[b];
                    let base = b * EXL3_HADAMARD_DIM;
                    for i in 0..EXL3_HADAMARD_DIM {
                        suh_table_host[base_suh + base + i] = (signs_in[base + i] as i8 as f32) * sc;
                    }
                }
                pos
            };
            idx.decode_gate_up_svh_unit_f32(
                shared,
                binding.bits,
                is_up,
                expert,
                u,
                rel.qheal.as_ref(),
                &mut svh_host[u * EXL3_HADAMARD_DIM..(u + 1) * EXL3_HADAMARD_DIM],
            )?;
            let off_u32 = u32::try_from(trellis_concat.len() / 4)
                .map_err(|_| format!("exlr8 v4 L{layer} e={expert} trellis offset u32 overflow"))?;
            trellis_concat.extend_from_slice(binding.bytes);
            let cb_id = codebook_kernel_id(binding.codebook) as u8;
            unit_meta.push((off_u32, binding.bits, cb_id, suh_idx as u8));
        }

        Self::upload_unit128_mixed_packed(
            ctx,
            stream,
            &trellis_concat,
            &suh_table_host,
            &svh_host,
            &unit_meta,
            unique_bits.len(),
            hidden_dim,
            inter_dim,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_unit128_mixed_packed(
        ctx: &CudaContext,
        stream: &CudaStream,
        trellis_concat: &[u8],
        suh_table_host: &[f32],
        svh_host: &[f32],
        unit_meta: &[(u32, u8, u8, u8)],
        n_suh: usize,
        k: usize,
        n: usize,
    ) -> Result<Self, String> {
        let n_units = unit_meta.len();
        if n_units == 0 || n_units > 255 || n_suh == 0 || n_suh > 8 {
            return Err(format!(
                "Unit128MixedOut invalid n_units={n_units} n_suh={n_suh}"
            ));
        }
        let mut grp_pos_of_unit = vec![0u8; n_units];
        let mut unit_order_host = Vec::with_capacity(n_units);
        let mut suh_groups = Vec::with_capacity(n_suh);
        for s in 0..n_suh {
            let grp_start = unit_order_host.len();
            for (u, &(_, _, _, suh_idx)) in unit_meta.iter().enumerate() {
                if suh_idx as usize == s {
                    grp_pos_of_unit[u] = unit_order_host.len() as u8;
                    unit_order_host.push(u as u32);
                }
            }
            let grp_cnt = unit_order_host.len() - grp_start;
            if grp_cnt > 0 {
                suh_groups.push((s, grp_start, grp_cnt));
            }
        }
        let mut unit_desc_host = Vec::with_capacity(n_units * 2);
        for (u, &(off_u32, bits, cb_id, suh_idx)) in unit_meta.iter().enumerate() {
            let meta = (bits as u32)
                | ((cb_id as u32) << 8)
                | ((suh_idx as u32) << 16)
                | ((grp_pos_of_unit[u] as u32) << 24);
            unit_desc_host.push(off_u32);
            unit_desc_host.push(meta);
        }
        let (d_t, b_t) = upload_bytes(ctx, stream, trellis_concat)?;
        let (d_suh, b_suh) = upload_f32_slice(ctx, stream, suh_table_host)?;
        let (d_svh, b_svh) = upload_f32_slice(ctx, stream, svh_host)?;
        let (d_desc, b_desc) = upload_u32_slice(ctx, stream, &unit_desc_host)?;
        let (d_ord, b_ord) = upload_u32_slice(ctx, stream, &unit_order_host)?;
        Ok(Self::Unit128MixedOut {
            trellis: d_t,
            suh_table: d_suh,
            svh: d_svh,
            unit_desc: d_desc,
            unit_order: d_ord,
            suh_groups,
            n_suh,
            n_units,
            k,
            n,
            bytes: b_t + b_suh + b_svh + b_desc + b_ord,
        })
    }

    pub fn upload_exlr8_v4_down(
        ctx: &CudaContext,
        stream: &CudaStream,
        rel: &Exlr8V4OpenedRelease,
        layer: usize,
        shared: bool,
        expert: usize,
    ) -> Result<Self, String> {
        let idx = rel
            .expert_index(layer)
            .ok_or_else(|| format!("exlr8 v4 missing expert index for layer {layer}"))?;
        let hidden_dim = idx.hidden_dim;
        let inter_dim = idx.inter_dim;
        let n_units = idx.n_units;
        let n_blocks = idx.n_blocks_in;
        let signs_out = idx.signs_out_raw()?;

        let mut bindings = Vec::with_capacity(n_units);
        rel.fill_expert_units(layer, shared, expert, EXLR8_PROJ_DOWN, &mut bindings)?;
        let Some(first) = bindings.first().copied() else {
            return Err(format!(
                "exlr8 v4 L{layer} shared={shared} e={expert} down has zero units"
            ));
        };
        if !bindings
            .iter()
            .all(|b| b.bits == first.bits && b.codebook == first.codebook)
        {
            return Err(format!(
                "exlr8 v4 L{layer} shared={shared} e={expert} down has heterogeneous unit widths"
            ));
        }
        let mut suh_down = vec![0.0f32; inter_dim];
        let mut sv_block = vec![0.0f32; n_blocks];
        idx.decode_down_suh_f32(
            shared,
            first.bits,
            expert,
            rel.qheal.as_ref(),
            &mut suh_down,
        )?;
        idx.decode_down_sv_block_f32(
            shared,
            first.bits,
            expert,
            rel.qheal.as_ref(),
            &mut sv_block,
        )?;
        let mut svh_down = vec![0.0f32; hidden_dim];
        for b in 0..n_blocks {
            let sc = sv_block[b];
            let base = b * EXL3_HADAMARD_DIM;
            for i in 0..EXL3_HADAMARD_DIM {
                svh_down[base + i] = (signs_out[base + i] as i8 as f32) * sc;
            }
        }
        let total_raw: usize = bindings.iter().map(|b| b.bytes.len()).sum();
        let mut concat = Vec::with_capacity(total_raw);
        for b in &bindings {
            concat.extend_from_slice(b.bytes);
        }
        let repacked = repack_unit128_to_row_major_tiles(
            &concat,
            inter_dim,
            hidden_dim,
            first.bits,
            Exlr8UnitLayout::InMajor,
        )?;
        let (d_t, b_t) = upload_bytes(ctx, stream, &repacked)?;
        let (d_suh, b_suh) = upload_f32_slice(ctx, stream, &suh_down)?;
        let (d_svh, b_svh) = upload_f32_slice(ctx, stream, &svh_down)?;
        Ok(Self::Trellis16x16 {
            trellis: d_t,
            suh: d_suh,
            svh: d_svh,
            k: inter_dim,
            n: hidden_dim,
            bits: first.bits,
            codebook: first.codebook,
            bytes: b_t + b_suh + b_svh,
        })
    }

    #[inline]
    pub const fn in_features(&self) -> usize {
        match self {
            Self::Trellis16x16 { k, .. } | Self::Unit128MixedOut { k, .. } => *k,
            Self::Fp8E4m3Block128 { cols, .. }
            | Self::Int8G64 { cols, .. }
            | Self::MxFp8 { cols, .. }
            | Self::DenseBf16 { cols, .. }
            | Self::DenseF16 { cols, .. }
            | Self::DenseF32 { cols, .. } => *cols,
        }
    }

    #[inline]
    pub const fn out_features(&self) -> usize {
        match self {
            Self::Trellis16x16 { n, .. } | Self::Unit128MixedOut { n, .. } => *n,
            Self::Fp8E4m3Block128 { rows, .. }
            | Self::Int8G64 { rows, .. }
            | Self::MxFp8 { rows, .. }
            | Self::DenseBf16 { rows, .. }
            | Self::DenseF16 { rows, .. }
            | Self::DenseF32 { rows, .. } => *rows,
        }
    }

    #[inline]
    pub const fn bytes(&self) -> usize {
        match self {
            Self::Trellis16x16 { bytes, .. }
            | Self::Unit128MixedOut { bytes, .. }
            | Self::Fp8E4m3Block128 { bytes, .. }
            | Self::Int8G64 { bytes, .. }
            | Self::MxFp8 { bytes, .. }
            | Self::DenseBf16 { bytes, .. }
            | Self::DenseF16 { bytes, .. }
            | Self::DenseF32 { bytes, .. } => *bytes,
        }
    }

    pub fn matvec_f32(
        &self,
        kernels: &Glm53CudaKernels,
        x_dptr: CUdeviceptr,
        out_dptr: CUdeviceptr,
        x_rot_scratch: CUdeviceptr,
        z_scratch: CUdeviceptr,
    ) -> Result<(), String> {
        match self {
            Self::Trellis16x16 {
                trellis,
                suh,
                svh,
                k,
                n,
                bits,
                codebook,
                ..
            } => {
                kernels.launch_fwht128_f32(x_dptr, suh.as_device_ptr(), 0, x_rot_scratch, *k, *k)?;
                kernels.launch_exl3_mul1_gemv_m1(
                    trellis.as_device_ptr(),
                    x_rot_scratch,
                    z_scratch,
                    *k,
                    *n,
                    *bits,
                    *codebook,
                )?;
                kernels.launch_fwht128_f32(z_scratch, 0, svh.as_device_ptr(), out_dptr, *n, *n)
            }
            Self::Unit128MixedOut {
                trellis,
                suh_table,
                svh,
                unit_desc,
                n_suh,
                n_units,
                k,
                n,
                ..
            } => {
                kernels.launch_fwht128_multi_suh_f32(
                    x_dptr,
                    suh_table.as_device_ptr(),
                    x_rot_scratch,
                    1,
                    *n_suh,
                    *k,
                )?;
                kernels.launch_exl3_unit128_mixed_gemv_m1(
                    trellis.as_device_ptr(),
                    unit_desc.as_device_ptr(),
                    x_rot_scratch,
                    z_scratch,
                    *k,
                    *n_units,
                )?;
                kernels.launch_fwht128_f32(z_scratch, 0, svh.as_device_ptr(), out_dptr, *n, *n)
            }
            Self::Fp8E4m3Block128 {
                qweight,
                scale_inv,
                rows,
                cols,
                ..
            } => kernels.launch_fp8_e4m3_b128_gemv(
                qweight.as_device_ptr(),
                scale_inv.as_device_ptr(),
                x_dptr,
                out_dptr,
                *rows,
                *cols,
            ),
            Self::Int8G64 {
                qweight,
                scales_f16,
                rows,
                cols,
                ..
            } => kernels.launch_int8_g64_gemv(
                qweight.as_device_ptr(),
                scales_f16.as_device_ptr(),
                x_dptr,
                out_dptr,
                *rows,
                *cols,
            ),
            Self::MxFp8 {
                qweight,
                e8m0,
                rows,
                cols,
                ..
            } => kernels.launch_mxfp8_g32_gemv(
                qweight.as_device_ptr(),
                e8m0.as_device_ptr(),
                x_dptr,
                out_dptr,
                *rows,
                *cols,
            ),
            Self::DenseBf16 {
                data, rows, cols, ..
            } => kernels.launch_bf16_gemv_m1(data.as_device_ptr(), x_dptr, out_dptr, *rows, *cols),
            Self::DenseF16 {
                data, rows, cols, ..
            } => kernels.launch_f16_gemv_m1(data.as_device_ptr(), x_dptr, out_dptr, *rows, *cols),
            Self::DenseF32 {
                data, rows, cols, ..
            } => kernels.launch_f32_gemv_m1(data.as_device_ptr(), x_dptr, out_dptr, *rows, *cols),
        }
    }

    pub fn matvec_add_f32(
        &self,
        kernels: &Glm53CudaKernels,
        x_dptr: CUdeviceptr,
        out_accum_dptr: CUdeviceptr,
        x_rot_scratch: CUdeviceptr,
        z_scratch: CUdeviceptr,
        tmp_out_scratch: CUdeviceptr,
    ) -> Result<(), String> {
        match self {
            Self::Trellis16x16 {
                trellis,
                suh,
                svh,
                k,
                n,
                bits,
                codebook,
                ..
            } => {
                kernels.launch_fwht128_f32(x_dptr, suh.as_device_ptr(), 0, x_rot_scratch, *k, *k)?;
                kernels.launch_exl3_mul1_gemv_m1(
                    trellis.as_device_ptr(),
                    x_rot_scratch,
                    z_scratch,
                    *k,
                    *n,
                    *bits,
                    *codebook,
                )?;
                kernels.launch_fwht128_add_f32(
                    z_scratch,
                    svh.as_device_ptr(),
                    out_accum_dptr,
                    *n,
                    *n,
                )
            }
            Self::Unit128MixedOut {
                trellis,
                suh_table,
                svh,
                unit_desc,
                n_suh,
                n_units,
                k,
                n,
                ..
            } => {
                kernels.launch_fwht128_multi_suh_f32(
                    x_dptr,
                    suh_table.as_device_ptr(),
                    x_rot_scratch,
                    1,
                    *n_suh,
                    *k,
                )?;
                kernels.launch_exl3_unit128_mixed_gemv_m1(
                    trellis.as_device_ptr(),
                    unit_desc.as_device_ptr(),
                    x_rot_scratch,
                    z_scratch,
                    *k,
                    *n_units,
                )?;
                kernels.launch_fwht128_add_f32(
                    z_scratch,
                    svh.as_device_ptr(),
                    out_accum_dptr,
                    *n,
                    *n,
                )
            }
            _ => {
                self.matvec_f32(kernels, x_dptr, tmp_out_scratch, x_rot_scratch, z_scratch)?;
                kernels.launch_vec_add_f32(out_accum_dptr, tmp_out_scratch, self.out_features())
            }
        }
    }

    pub fn matvec_batch_f32(
        &self,
        kernels: &Glm53CudaKernels,
        x_batch_dptr: CUdeviceptr,
        out_batch_dptr: CUdeviceptr,
        m_batch: usize,
        x_rot_batch_scratch: CUdeviceptr,
        z_batch_scratch: CUdeviceptr,
    ) -> Result<bool, String> {
        if m_batch == 0 {
            return Ok(true);
        }
        if m_batch > 8 {
            return Ok(false);
        }
        match self {
            Self::Trellis16x16 {
                trellis,
                suh,
                svh,
                k,
                n,
                bits,
                codebook,
                ..
            } => {
                let x_tot = m_batch.saturating_mul(*k);
                let y_tot = m_batch.saturating_mul(*n);
                kernels.launch_fwht128_f32(
                    x_batch_dptr,
                    suh.as_device_ptr(),
                    0,
                    x_rot_batch_scratch,
                    x_tot,
                    *k,
                )?;
                kernels.launch_exl3_mul1_gemv_batch(
                    trellis.as_device_ptr(),
                    x_rot_batch_scratch,
                    z_batch_scratch,
                    m_batch,
                    *k,
                    *n,
                    *bits,
                    *codebook,
                )?;
                kernels.launch_fwht128_f32(
                    z_batch_scratch,
                    0,
                    svh.as_device_ptr(),
                    out_batch_dptr,
                    y_tot,
                    *n,
                )?;
                Ok(true)
            }
            Self::DenseBf16 {
                data, rows, cols, ..
            } => {
                kernels.launch_bf16_gemv_batch(
                    data.as_device_ptr(),
                    x_batch_dptr,
                    out_batch_dptr,
                    m_batch,
                    *rows,
                    *cols,
                )?;
                Ok(true)
            }
            Self::Fp8E4m3Block128 {
                qweight,
                scale_inv,
                rows,
                cols,
                ..
            } => {
                kernels.launch_fp8_e4m3_b128_gemv_batch(
                    qweight.as_device_ptr(),
                    scale_inv.as_device_ptr(),
                    x_batch_dptr,
                    out_batch_dptr,
                    m_batch,
                    *rows,
                    *cols,
                )?;
                Ok(true)
            }
            Self::Int8G64 {
                qweight,
                scales_f16,
                rows,
                cols,
                ..
            } => {
                kernels.launch_int8_g64_gemv_batch(
                    qweight.as_device_ptr(),
                    scales_f16.as_device_ptr(),
                    x_batch_dptr,
                    out_batch_dptr,
                    m_batch,
                    *rows,
                    *cols,
                )?;
                Ok(true)
            }
            Self::MxFp8 {
                qweight,
                e8m0,
                rows,
                cols,
                ..
            } => {
                kernels.launch_mxfp8_g32_gemv_batch(
                    qweight.as_device_ptr(),
                    e8m0.as_device_ptr(),
                    x_batch_dptr,
                    out_batch_dptr,
                    m_batch,
                    *rows,
                    *cols,
                )?;
                Ok(true)
            }
            Self::DenseF16 {
                data, rows, cols, ..
            } => {
                kernels.launch_f16_gemv_batch(
                    data.as_device_ptr(),
                    x_batch_dptr,
                    out_batch_dptr,
                    m_batch,
                    *rows,
                    *cols,
                )?;
                Ok(true)
            }
            Self::Unit128MixedOut {
                trellis,
                suh_table,
                svh,
                unit_desc,
                n_suh,
                n_units,
                k,
                n,
                ..
            } => {
                let y_tot = m_batch.saturating_mul(*n);
                kernels.launch_fwht128_multi_suh_f32(
                    x_batch_dptr,
                    suh_table.as_device_ptr(),
                    x_rot_batch_scratch,
                    m_batch,
                    *n_suh,
                    *k,
                )?;
                kernels.launch_exl3_unit128_mixed_gemv_batch(
                    trellis.as_device_ptr(),
                    unit_desc.as_device_ptr(),
                    x_rot_batch_scratch,
                    z_batch_scratch,
                    m_batch,
                    *k,
                    *n_units,
                )?;
                kernels.launch_fwht128_f32(
                    z_batch_scratch,
                    0,
                    svh.as_device_ptr(),
                    out_batch_dptr,
                    y_tot,
                    *n,
                )?;
                Ok(true)
            }
            Self::DenseF32 { .. } => Ok(false),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn matvec_batch_add_f32(
        &self,
        kernels: &Glm53CudaKernels,
        x_batch_dptr: CUdeviceptr,
        out_accum_batch_dptr: CUdeviceptr,
        m_batch: usize,
        x_rot_batch_scratch: CUdeviceptr,
        z_batch_scratch: CUdeviceptr,
        tmp_out_batch_scratch: CUdeviceptr,
    ) -> Result<bool, String> {
        if m_batch == 0 {
            return Ok(true);
        }
        if m_batch > 8 {
            return Ok(false);
        }
        match self {
            Self::Trellis16x16 {
                trellis,
                suh,
                svh,
                k,
                n,
                bits,
                codebook,
                ..
            } => {
                let x_tot = m_batch.saturating_mul(*k);
                let y_tot = m_batch.saturating_mul(*n);
                kernels.launch_fwht128_f32(
                    x_batch_dptr,
                    suh.as_device_ptr(),
                    0,
                    x_rot_batch_scratch,
                    x_tot,
                    *k,
                )?;
                kernels.launch_exl3_mul1_gemv_batch(
                    trellis.as_device_ptr(),
                    x_rot_batch_scratch,
                    z_batch_scratch,
                    m_batch,
                    *k,
                    *n,
                    *bits,
                    *codebook,
                )?;
                kernels.launch_fwht128_add_f32(
                    z_batch_scratch,
                    svh.as_device_ptr(),
                    out_accum_batch_dptr,
                    y_tot,
                    *n,
                )?;
                Ok(true)
            }
            Self::Unit128MixedOut {
                trellis,
                suh_table,
                svh,
                unit_desc,
                n_suh,
                n_units,
                k,
                n,
                ..
            } => {
                let y_tot = m_batch.saturating_mul(*n);
                kernels.launch_fwht128_multi_suh_f32(
                    x_batch_dptr,
                    suh_table.as_device_ptr(),
                    x_rot_batch_scratch,
                    m_batch,
                    *n_suh,
                    *k,
                )?;
                kernels.launch_exl3_unit128_mixed_gemv_batch(
                    trellis.as_device_ptr(),
                    unit_desc.as_device_ptr(),
                    x_rot_batch_scratch,
                    z_batch_scratch,
                    m_batch,
                    *k,
                    *n_units,
                )?;
                kernels.launch_fwht128_add_f32(
                    z_batch_scratch,
                    svh.as_device_ptr(),
                    out_accum_batch_dptr,
                    y_tot,
                    *n,
                )?;
                Ok(true)
            }
            _ => {
                if self.matvec_batch_f32(
                    kernels,
                    x_batch_dptr,
                    tmp_out_batch_scratch,
                    m_batch,
                    x_rot_batch_scratch,
                    z_batch_scratch,
                )? {
                    kernels.launch_vec_add_f32(
                        out_accum_batch_dptr,
                        tmp_out_batch_scratch,
                        m_batch.saturating_mul(self.out_features()),
                    )?;
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mla_absorb_q_batch(
        &self,
        kernels: &Glm53CudaKernels,
        q_all_batch_dptr: CUdeviceptr,
        q_abs_batch_dptr: CUdeviceptr,
        m_batch: usize,
        n_head: usize,
        qk_nope_dim: usize,
        rope_dim: usize,
        w_head_stride: usize,
        kv_lora_rank: usize,
        recon_ptr: CUdeviceptr,
        recon_cap: usize,
    ) -> Result<bool, String> {
        match self {
            Self::Int8G64 {
                qweight,
                scales_f16,
                ..
            } if kv_lora_rank % 64 == 0 => {
                kernels.launch_mla_absorb_q_int8_g64_batch(
                    q_all_batch_dptr,
                    qweight.as_device_ptr(),
                    scales_f16.as_device_ptr(),
                    q_abs_batch_dptr,
                    m_batch,
                    n_head,
                    qk_nope_dim,
                    rope_dim,
                    w_head_stride,
                    kv_lora_rank,
                )?;
                Ok(true)
            }
            Self::Fp8E4m3Block128 {
                qweight, scale_inv, ..
            } => {
                kernels.launch_mla_absorb_q_fp8_b128_batch(
                    q_all_batch_dptr,
                    qweight.as_device_ptr(),
                    scale_inv.as_device_ptr(),
                    q_abs_batch_dptr,
                    m_batch,
                    n_head,
                    qk_nope_dim,
                    rope_dim,
                    w_head_stride,
                    kv_lora_rank,
                )?;
                Ok(true)
            }
            Self::DenseBf16 { data, .. } => {
                kernels.launch_mla_absorb_q_bf16_batch(
                    q_all_batch_dptr,
                    data.as_device_ptr(),
                    q_abs_batch_dptr,
                    m_batch,
                    n_head,
                    qk_nope_dim,
                    rope_dim,
                    w_head_stride,
                    kv_lora_rank,
                )?;
                Ok(true)
            }
            Self::DenseF16 { data, .. } => {
                kernels.launch_mla_absorb_q_f16_batch(
                    q_all_batch_dptr,
                    data.as_device_ptr(),
                    q_abs_batch_dptr,
                    m_batch,
                    n_head,
                    qk_nope_dim,
                    rope_dim,
                    w_head_stride,
                    kv_lora_rank,
                )?;
                Ok(true)
            }
            _ => {
                if let Some(w_f16) = self.f16_nk_dptr(kernels, recon_ptr, recon_cap)? {
                    kernels.launch_mla_absorb_q_f16_batch(
                        q_all_batch_dptr,
                        w_f16,
                        q_abs_batch_dptr,
                        m_batch,
                        n_head,
                        qk_nope_dim,
                        rope_dim,
                        w_head_stride,
                        kv_lora_rank,
                    )?;
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mla_project_v_batch(
        &self,
        kernels: &Glm53CudaKernels,
        out_latent_batch_dptr: CUdeviceptr,
        out_concat_batch_dptr: CUdeviceptr,
        m_batch: usize,
        n_head: usize,
        v_head_dim: usize,
        w_head_stride: usize,
        v_row_offset: usize,
        kv_lora_rank: usize,
        recon_ptr: CUdeviceptr,
        recon_cap: usize,
    ) -> Result<bool, String> {
        match self {
            Self::Int8G64 {
                qweight,
                scales_f16,
                ..
            } if kv_lora_rank % 64 == 0 => {
                kernels.launch_mla_project_v_int8_g64_batch(
                    qweight.as_device_ptr(),
                    scales_f16.as_device_ptr(),
                    out_latent_batch_dptr,
                    out_concat_batch_dptr,
                    m_batch,
                    n_head,
                    v_head_dim,
                    w_head_stride,
                    v_row_offset,
                    kv_lora_rank,
                )?;
                Ok(true)
            }
            Self::Fp8E4m3Block128 {
                qweight, scale_inv, ..
            } => {
                kernels.launch_mla_project_v_fp8_b128_batch(
                    qweight.as_device_ptr(),
                    scale_inv.as_device_ptr(),
                    out_latent_batch_dptr,
                    out_concat_batch_dptr,
                    m_batch,
                    n_head,
                    v_head_dim,
                    w_head_stride,
                    v_row_offset,
                    kv_lora_rank,
                )?;
                Ok(true)
            }
            Self::DenseBf16 { data, .. } => {
                kernels.launch_mla_project_v_bf16_batch(
                    data.as_device_ptr(),
                    out_latent_batch_dptr,
                    out_concat_batch_dptr,
                    m_batch,
                    n_head,
                    v_head_dim,
                    w_head_stride,
                    v_row_offset,
                    kv_lora_rank,
                )?;
                Ok(true)
            }
            Self::DenseF16 { data, .. } => {
                kernels.launch_mla_project_v_f16_batch(
                    data.as_device_ptr(),
                    out_latent_batch_dptr,
                    out_concat_batch_dptr,
                    m_batch,
                    n_head,
                    v_head_dim,
                    w_head_stride,
                    v_row_offset,
                    kv_lora_rank,
                )?;
                Ok(true)
            }
            _ => {
                if let Some(w_f16) = self.f16_nk_dptr(kernels, recon_ptr, recon_cap)? {
                    kernels.launch_mla_project_v_f16_batch(
                        w_f16,
                        out_latent_batch_dptr,
                        out_concat_batch_dptr,
                        m_batch,
                        n_head,
                        v_head_dim,
                        w_head_stride,
                        v_row_offset,
                        kv_lora_rank,
                    )?;
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
        }
    }

    pub fn reconstruct_f16_nk(
        &self,
        kernels: &Glm53CudaKernels,
        out_f16_nk_dptr: CUdeviceptr,
    ) -> Result<(), String> {
        match self {
            Self::Trellis16x16 {
                trellis,
                k,
                n,
                bits,
                codebook,
                ..
            } => kernels.launch_exl3_reconstruct_f16_nk(
                trellis.as_device_ptr(),
                out_f16_nk_dptr,
                *k,
                *n,
                *bits,
                *codebook,
            ),
            Self::Fp8E4m3Block128 {
                qweight,
                scale_inv,
                rows,
                cols,
                ..
            } => kernels.launch_fp8_e4m3_b128_reconstruct_f16(
                qweight.as_device_ptr(),
                scale_inv.as_device_ptr(),
                out_f16_nk_dptr,
                *rows,
                *cols,
            ),
            Self::Int8G64 {
                qweight,
                scales_f16,
                rows,
                cols,
                ..
            } => kernels.launch_int8_g64_reconstruct_f16(
                qweight.as_device_ptr(),
                scales_f16.as_device_ptr(),
                out_f16_nk_dptr,
                *rows,
                *cols,
            ),
            Self::MxFp8 {
                qweight,
                e8m0,
                rows,
                cols,
                ..
            } => kernels.launch_mxfp8_g32_reconstruct_f16(
                qweight.as_device_ptr(),
                e8m0.as_device_ptr(),
                out_f16_nk_dptr,
                *rows,
                *cols,
            ),
            Self::DenseBf16 {
                data, rows, cols, ..
            } => kernels.launch_bf16_to_f16_reconstruct(
                data.as_device_ptr(),
                out_f16_nk_dptr,
                rows.saturating_mul(*cols),
            ),
            Self::DenseF32 {
                data, rows, cols, ..
            } => kernels.launch_f32_to_f16_convert(
                data.as_device_ptr(),
                out_f16_nk_dptr,
                rows.saturating_mul(*cols),
            ),
            Self::DenseF16 { .. } => Ok(()),
            Self::Unit128MixedOut {
                trellis,
                unit_desc,
                n_units,
                k,
                ..
            } => kernels.launch_exl3_unit128_mixed_reconstruct_f16_nk_grouped(
                trellis.as_device_ptr(),
                unit_desc.as_device_ptr(),
                out_f16_nk_dptr,
                *k,
                *n_units,
            ),
        }
    }

    pub fn f16_nk_dptr(
        &self,
        kernels: &Glm53CudaKernels,
        recon_ptr: CUdeviceptr,
        recon_cap: usize,
    ) -> Result<Option<CUdeviceptr>, String> {
        match self {
            Self::DenseF16 { data, .. } => Ok(Some(data.as_device_ptr())),
            Self::Fp8E4m3Block128 { rows, cols, .. }
            | Self::Int8G64 { rows, cols, .. }
            | Self::MxFp8 { rows, cols, .. }
            | Self::DenseBf16 { rows, cols, .. }
            | Self::DenseF32 { rows, cols, .. } => {
                let need = rows.saturating_mul(*cols).saturating_mul(2);
                if need == 0 || need > recon_cap {
                    return Ok(None);
                }
                self.reconstruct_f16_nk(kernels, recon_ptr)?;
                Ok(Some(recon_ptr))
            }
            Self::Trellis16x16 { .. } | Self::Unit128MixedOut { .. } => Ok(None),
        }
    }

    pub fn gemm_f32_batched(
        &self,
        kernels: &Glm53CudaKernels,
        x_f32_dptr: CUdeviceptr,
        out_f32_dptr: CUdeviceptr,
        m_tokens: usize,
        x_rot_f32_dptr: CUdeviceptr,
        x_f16_dptr: CUdeviceptr,
        w_f16_nk_dptr: CUdeviceptr,
        z_f32_dptr: CUdeviceptr,
    ) -> Result<bool, String> {
        if m_tokens == 0 {
            return Ok(true);
        }
        let k = self.in_features();
        let n = self.out_features();
        let Some(lt) = kernels.cublaslt() else {
            return Ok(false);
        };
        match self {
            Self::Trellis16x16 { suh, svh, .. } => {
                let x_tot = m_tokens.saturating_mul(k);
                let y_tot = m_tokens.saturating_mul(n);
                kernels.launch_fwht128_f32(
                    x_f32_dptr,
                    suh.as_device_ptr(),
                    0,
                    x_rot_f32_dptr,
                    x_tot,
                    k,
                )?;
                kernels.launch_f32_to_f16_convert(x_rot_f32_dptr, x_f16_dptr, x_tot)?;
                self.reconstruct_f16_nk(kernels, w_f16_nk_dptr)?;
                lt.gemm_f16_tn_f32(
                    w_f16_nk_dptr,
                    x_f16_dptr,
                    z_f32_dptr,
                    m_tokens,
                    n,
                    k,
                    kernels.compute_stream(),
                )?;
                kernels.launch_fwht128_f32(
                    z_f32_dptr,
                    0,
                    svh.as_device_ptr(),
                    out_f32_dptr,
                    y_tot,
                    n,
                )?;
                Ok(true)
            }
            Self::Unit128MixedOut {
                suh_table,
                svh,
                unit_order,
                suh_groups,
                ..
            } => {
                self.reconstruct_f16_nk(kernels, w_f16_nk_dptr)?;
                for &(suh_idx, grp_unit_start, grp_unit_count) in suh_groups {
                    let n_grp = grp_unit_count.saturating_mul(EXL3_HADAMARD_DIM);
                    let x_tot = m_tokens.saturating_mul(k);
                    let suh_ptr = suh_table.as_device_ptr() + (suh_idx * k * 4) as u64;
                    let w_grp_ptr = w_f16_nk_dptr
                        + (grp_unit_start * EXL3_HADAMARD_DIM * k * 2) as u64;
                    kernels.launch_fwht128_f32(
                        x_f32_dptr,
                        suh_ptr,
                        0,
                        x_rot_f32_dptr,
                        x_tot,
                        k,
                    )?;
                    kernels.launch_f32_to_f16_convert(x_rot_f32_dptr, x_f16_dptr, x_tot)?;
                    lt.gemm_f16_tn_f32(
                        w_grp_ptr,
                        x_f16_dptr,
                        z_f32_dptr,
                        m_tokens,
                        n_grp,
                        k,
                        kernels.compute_stream(),
                    )?;
                    kernels.launch_fwht128_scatter_units_f32(
                        z_f32_dptr,
                        svh.as_device_ptr(),
                        unit_order.as_device_ptr(),
                        out_f32_dptr,
                        m_tokens,
                        grp_unit_start,
                        grp_unit_count,
                        n,
                    )?;
                }
                Ok(true)
            }
            Self::DenseF16 { data, .. } => {
                let x_tot = m_tokens.saturating_mul(k);
                kernels.launch_f32_to_f16_convert(x_f32_dptr, x_f16_dptr, x_tot)?;
                lt.gemm_f16_tn_f32(
                    data.as_device_ptr(),
                    x_f16_dptr,
                    out_f32_dptr,
                    m_tokens,
                    n,
                    k,
                    kernels.compute_stream(),
                )?;
                Ok(true)
            }
            _ => {
                let x_tot = m_tokens.saturating_mul(k);
                kernels.launch_f32_to_f16_convert(x_f32_dptr, x_f16_dptr, x_tot)?;
                self.reconstruct_f16_nk(kernels, w_f16_nk_dptr)?;
                lt.gemm_f16_tn_f32(
                    w_f16_nk_dptr,
                    x_f16_dptr,
                    out_f32_dptr,
                    m_tokens,
                    n,
                    k,
                    kernels.compute_stream(),
                )?;
                Ok(true)
            }
        }
    }
}

pub struct GpuIndexerWeights {
    pub k_norm_weight: CudaBuffer,
    pub k_norm_bias: CudaBuffer,
    pub proj: GpuMatrix,
    pub attn_k: GpuMatrix,
    pub attn_q_b: GpuMatrix,
    pub bytes: usize,
}

impl GpuIndexerWeights {
    fn upload(
        ctx: &CudaContext,
        stream: &CudaStream,
        st: &SafetensorsModel,
        spec: &Exl3IndexerTensors,
        layer: usize,
        qheal: Option<&Exlr8QhealOverlay>,
    ) -> Result<Self, String> {
        let kn_w = decode_dense_with_override_f32(st, &spec.k_norm_weight, Some(layer), qheal)?;
        let kn_b = decode_dense_with_override_f32(st, &spec.k_norm_bias, Some(layer), qheal)?;
        let (k_norm_weight, bw) = upload_f32_slice(ctx, stream, &kn_w)?;
        let (k_norm_bias, bb) = upload_f32_slice(ctx, stream, &kn_b)?;
        let proj = GpuMatrix::upload(ctx, stream, st, &spec.proj)?;
        let attn_k = GpuMatrix::upload(ctx, stream, st, &spec.attn_k)?;
        let attn_q_b = GpuMatrix::upload(ctx, stream, st, &spec.attn_q_b)?;
        let bytes = bw + bb + proj.bytes() + attn_k.bytes() + attn_q_b.bytes();
        Ok(Self {
            k_norm_weight,
            k_norm_bias,
            proj,
            attn_k,
            attn_q_b,
            bytes,
        })
    }

    fn upload_exlr8_v4(
        ctx: &CudaContext,
        stream: &CudaStream,
        rel: &Exlr8V4OpenedRelease,
        st: &SafetensorsModel,
        layer: usize,
        spec: &Exl3IndexerTensors,
    ) -> Result<Self, String> {
        let mut kn_w = vec![0.0f32; spec.k_norm_weight.nbytes / spec.k_norm_weight.dtype.elem_bytes().max(1)];
        let mut kn_b = vec![0.0f32; spec.k_norm_bias.nbytes / spec.k_norm_bias.dtype.elem_bytes().max(1)];
        rel.decode_dense_norm_f32(layer, &spec.k_norm_weight, &mut kn_w)?;
        rel.decode_dense_norm_f32(layer, &spec.k_norm_bias, &mut kn_b)?;
        let (k_norm_weight, bw) = upload_f32_slice(ctx, stream, &kn_w)?;
        let (k_norm_bias, bb) = upload_f32_slice(ctx, stream, &kn_b)?;
        let proj = GpuMatrix::upload(ctx, stream, st, &spec.proj)?;
        let attn_k = GpuMatrix::upload(ctx, stream, st, &spec.attn_k)?;
        let attn_q_b = GpuMatrix::upload(ctx, stream, st, &spec.attn_q_b)?;
        let bytes = bw + bb + proj.bytes() + attn_k.bytes() + attn_q_b.bytes();
        Ok(Self {
            k_norm_weight,
            k_norm_bias,
            proj,
            attn_k,
            attn_q_b,
            bytes,
        })
    }
}

pub enum GpuKvBProj {
    Unified(GpuMatrix),
    Split { k_b: GpuMatrix, v_b: GpuMatrix },
}

impl GpuKvBProj {
    pub fn bytes(&self) -> usize {
        match self {
            Self::Unified(m) => m.bytes(),
            Self::Split { k_b, v_b } => k_b.bytes() + v_b.bytes(),
        }
    }

    pub fn uses_recon_for_mla(&self, kv_lora_rank: usize) -> bool {
        let mat_needs = |m: &GpuMatrix| match m {
            GpuMatrix::Int8G64 { .. } => kv_lora_rank % 64 != 0,
            GpuMatrix::Fp8E4m3Block128 { .. }
            | GpuMatrix::DenseBf16 { .. }
            | GpuMatrix::DenseF16 { .. } => false,
            _ => true,
        };
        match self {
            Self::Unified(m) => mat_needs(m),
            Self::Split { k_b, v_b } => mat_needs(k_b) || mat_needs(v_b),
        }
    }
}

pub struct GpuMlaAttnWeights {
    pub q_a_proj: GpuMatrix,
    pub q_a_layernorm: CudaBuffer,
    pub q_b_proj: GpuMatrix,
    pub kv_a_proj_with_mqa: GpuMatrix,
    pub kv_a_layernorm: CudaBuffer,
    pub kv_b_proj: GpuKvBProj,
    pub o_proj: GpuMatrix,
    pub indexer: Option<GpuIndexerWeights>,
    pub bytes: usize,
}

pub enum GpuLayerMlp {
    Dense {
        gate_proj: GpuMatrix,
        up_proj: GpuMatrix,
        down_proj: GpuMatrix,
        bytes: usize,
    },
    SparseMoE {
        router: GpuMatrix,
        router_bias: Option<CudaBuffer>,
        shared_gate: GpuMatrix,
        shared_up: GpuMatrix,
        shared_down: GpuMatrix,
        lowrank_a_t: Option<(CudaBuffer, usize, usize)>,
        lowrank_b_t: Option<(CudaBuffer, usize, usize)>,
        bytes: usize,
    },
}

impl GpuLayerMlp {
    pub fn bytes(&self) -> usize {
        match self {
            Self::Dense { bytes, .. } | Self::SparseMoE { bytes, .. } => *bytes,
        }
    }
}

pub struct GpuLayerWeights {
    pub layer: usize,
    pub input_layernorm: CudaBuffer,
    pub post_attention_layernorm: CudaBuffer,
    pub attn: GpuMlaAttnWeights,
    pub mlp: GpuLayerMlp,
    pub bytes: usize,
}

impl GpuLayerWeights {
    fn upload(
        ctx: &CudaContext,
        stream: &CudaStream,
        st: &SafetensorsModel,
        spec: &Exl3LayerTensors,
        qheal: Option<&Exlr8QhealOverlay>,
    ) -> Result<Self, String> {
        let il = spec.layer;
        let in_ln = decode_dense_with_override_f32(st, &spec.input_layernorm, Some(il), qheal)?;
        let post_ln =
            decode_dense_with_override_f32(st, &spec.post_attention_layernorm, Some(il), qheal)?;
        let (input_layernorm, b_in) = upload_f32_slice(ctx, stream, &in_ln)?;
        let (post_attention_layernorm, b_post) = upload_f32_slice(ctx, stream, &post_ln)?;

        let q_a_proj = GpuMatrix::upload(ctx, stream, st, &spec.attn.q_a_proj)?;
        let q_a_ln_v =
            decode_dense_with_override_f32(st, &spec.attn.q_a_layernorm, Some(il), qheal)?;
        let (q_a_layernorm, b_qln) = upload_f32_slice(ctx, stream, &q_a_ln_v)?;
        let q_b_proj = GpuMatrix::upload(ctx, stream, st, &spec.attn.q_b_proj)?;
        let kv_a_proj_with_mqa =
            GpuMatrix::upload(ctx, stream, st, &spec.attn.kv_a_proj_with_mqa)?;
        let kv_a_ln_v =
            decode_dense_with_override_f32(st, &spec.attn.kv_a_layernorm, Some(il), qheal)?;
        let (kv_a_layernorm, b_kvln) = upload_f32_slice(ctx, stream, &kv_a_ln_v)?;
        let kv_b_proj = match &spec.attn.kv_b_proj {
            Exl3KvBProj::Unified(u) => GpuKvBProj::Unified(GpuMatrix::upload(ctx, stream, st, u)?),
            Exl3KvBProj::Split { k_b, v_b } => GpuKvBProj::Split {
                k_b: GpuMatrix::upload(ctx, stream, st, k_b)?,
                v_b: GpuMatrix::upload(ctx, stream, st, v_b)?,
            },
        };
        let o_proj = GpuMatrix::upload(ctx, stream, st, &spec.attn.o_proj)?;
        let indexer = match &spec.attn.indexer {
            Some(ix) => Some(GpuIndexerWeights::upload(ctx, stream, st, ix, il, qheal)?),
            None => None,
        };
        let attn_bytes = q_a_proj.bytes()
            + b_qln
            + q_b_proj.bytes()
            + kv_a_proj_with_mqa.bytes()
            + b_kvln
            + kv_b_proj.bytes()
            + o_proj.bytes()
            + indexer.as_ref().map(|i| i.bytes).unwrap_or(0);
        let attn = GpuMlaAttnWeights {
            q_a_proj,
            q_a_layernorm,
            q_b_proj,
            kv_a_proj_with_mqa,
            kv_a_layernorm,
            kv_b_proj,
            o_proj,
            indexer,
            bytes: attn_bytes,
        };

        let mlp = match &spec.mlp {
            Exl3LayerMlpTensors::Dense {
                gate_proj,
                up_proj,
                down_proj,
            } => {
                let g = GpuMatrix::upload(ctx, stream, st, gate_proj)?;
                let u = GpuMatrix::upload(ctx, stream, st, up_proj)?;
                let d = GpuMatrix::upload(ctx, stream, st, down_proj)?;
                let mb = g.bytes() + u.bytes() + d.bytes();
                GpuLayerMlp::Dense {
                    gate_proj: g,
                    up_proj: u,
                    down_proj: d,
                    bytes: mb,
                }
            }
            Exl3LayerMlpTensors::SparseMoE {
                router,
                router_bias,
                shared_gate,
                shared_up,
                shared_down,
                lowrank_a,
                lowrank_b,
                ..
            } => {
                let r = GpuMatrix::upload(ctx, stream, st, router)?;
                let (rb, b_rb) = match router_bias {
                    Some(bs) => {
                        let bv = decode_dense_with_override_f32(st, bs, Some(il), qheal)?;
                        let (buf, b) = upload_f32_slice(ctx, stream, &bv)?;
                        (Some(buf), b)
                    }
                    None => (None, 0),
                };
                let sg = GpuMatrix::upload(ctx, stream, st, shared_gate)?;
                let su = GpuMatrix::upload(ctx, stream, st, shared_up)?;
                let sd = GpuMatrix::upload(ctx, stream, st, shared_down)?;

                let (lowrank_a_t, lowrank_b_t, b_lr) = match (lowrank_a, lowrank_b) {
                    (Some(la), Some(lb))
                        if la.dtype == SafetensorsDtype::BF16
                            && lb.dtype == SafetensorsDtype::BF16
                            && la.shape.len() == 2
                            && lb.shape.len() == 2 =>
                    {
                        let dim = la.shape[0] as usize;
                        let rank = la.shape[1] as usize;
                        let a_raw = st
                            .tensor_bytes(&la.key)
                            .ok_or_else(|| format!("missing lowrank_a {}", la.key))?;
                        let b_raw = st
                            .tensor_bytes(&lb.key)
                            .ok_or_else(|| format!("missing lowrank_b {}", lb.key))?;
                        let a_t = transpose_bf16_bytes(a_raw, dim, rank)?;
                        let b_t = transpose_bf16_bytes(b_raw, rank, dim)?;
                        let (da, ba) = upload_bytes(ctx, stream, &a_t)?;
                        let (db, bb) = upload_bytes(ctx, stream, &b_t)?;
                        (Some((da, rank, dim)), Some((db, dim, rank)), ba + bb)
                    }
                    _ => (None, None, 0),
                };

                let mb = r.bytes() + b_rb + sg.bytes() + su.bytes() + sd.bytes() + b_lr;
                GpuLayerMlp::SparseMoE {
                    router: r,
                    router_bias: rb,
                    shared_gate: sg,
                    shared_up: su,
                    shared_down: sd,
                    lowrank_a_t,
                    lowrank_b_t,
                    bytes: mb,
                }
            }
        };

        let bytes = b_in + b_post + attn.bytes + mlp.bytes();
        Ok(Self {
            layer: spec.layer,
            input_layernorm,
            post_attention_layernorm,
            attn,
            mlp,
            bytes,
        })
    }

    fn upload_exlr8_v4(
        ctx: &CudaContext,
        stream: &CudaStream,
        rel: &Exlr8V4OpenedRelease,
        dm: &Exlr8V4DenseLayerMap,
    ) -> Result<Self, String> {
        let il = dm.layer;
        let st = rel
            .dense_layer_model(il)
            .ok_or_else(|| format!("exlr8 v4 missing dense model for layer {il}"))?;
        let decode_norm = |spec: &DenseTensorSpec| -> Result<Vec<f32>, String> {
            let mut v = vec![0.0f32; spec.nbytes / spec.dtype.elem_bytes().max(1)];
            rel.decode_dense_norm_f32(il, spec, &mut v)?;
            Ok(v)
        };
        let (input_layernorm, b_in) = upload_f32_slice(ctx, stream, &decode_norm(&dm.input_layernorm)?)?;
        let (post_attention_layernorm, b_post) =
            upload_f32_slice(ctx, stream, &decode_norm(&dm.post_attention_layernorm)?)?;

        let q_a_proj = GpuMatrix::upload(ctx, stream, st, &dm.attn.q_a_proj)?;
        let (q_a_layernorm, b_qln) =
            upload_f32_slice(ctx, stream, &decode_norm(&dm.attn.q_a_layernorm)?)?;
        let q_b_proj = GpuMatrix::upload(ctx, stream, st, &dm.attn.q_b_proj)?;
        let kv_a_proj_with_mqa =
            GpuMatrix::upload(ctx, stream, st, &dm.attn.kv_a_proj_with_mqa)?;
        let (kv_a_layernorm, b_kvln) =
            upload_f32_slice(ctx, stream, &decode_norm(&dm.attn.kv_a_layernorm)?)?;
        let kv_b_proj = match &dm.attn.kv_b_proj {
            Exl3KvBProj::Unified(u) => GpuKvBProj::Unified(GpuMatrix::upload(ctx, stream, st, u)?),
            Exl3KvBProj::Split { k_b, v_b } => GpuKvBProj::Split {
                k_b: GpuMatrix::upload(ctx, stream, st, k_b)?,
                v_b: GpuMatrix::upload(ctx, stream, st, v_b)?,
            },
        };
        let o_proj = GpuMatrix::upload(ctx, stream, st, &dm.attn.o_proj)?;
        let indexer = match &dm.attn.indexer {
            Some(ix) => Some(GpuIndexerWeights::upload_exlr8_v4(
                ctx, stream, rel, st, il, ix,
            )?),
            None => None,
        };
        let attn_bytes = q_a_proj.bytes()
            + b_qln
            + q_b_proj.bytes()
            + kv_a_proj_with_mqa.bytes()
            + b_kvln
            + kv_b_proj.bytes()
            + o_proj.bytes()
            + indexer.as_ref().map(|i| i.bytes).unwrap_or(0);
        let attn = GpuMlaAttnWeights {
            q_a_proj,
            q_a_layernorm,
            q_b_proj,
            kv_a_proj_with_mqa,
            kv_a_layernorm,
            kv_b_proj,
            o_proj,
            indexer,
            bytes: attn_bytes,
        };

        let mlp = if let Some((ref gate_proj, ref up_proj, ref down_proj)) = dm.dense_mlp {
            let g = GpuMatrix::upload(ctx, stream, st, gate_proj)?;
            let u = GpuMatrix::upload(ctx, stream, st, up_proj)?;
            let d = GpuMatrix::upload(ctx, stream, st, down_proj)?;
            let mb = g.bytes() + u.bytes() + d.bytes();
            GpuLayerMlp::Dense {
                gate_proj: g,
                up_proj: u,
                down_proj: d,
                bytes: mb,
            }
        } else {
            let router_spec = dm
                .router
                .as_ref()
                .ok_or_else(|| format!("exlr8 v4 MoE layer {il} missing router"))?;
            let r = GpuMatrix::upload(ctx, stream, st, router_spec)?;
            let (rb, b_rb) = match &dm.router_bias {
                Some(bs) => {
                    let (buf, b) = upload_f32_slice(ctx, stream, &decode_norm(bs)?)?;
                    (Some(buf), b)
                }
                None => (None, 0),
            };
            let sg = GpuMatrix::upload_exlr8_v4_gate_or_up(ctx, stream, rel, il, true, 0, false)?;
            let su = GpuMatrix::upload_exlr8_v4_gate_or_up(ctx, stream, rel, il, true, 0, true)?;
            let sd = GpuMatrix::upload_exlr8_v4_down(ctx, stream, rel, il, true, 0)?;
            let mb = r.bytes() + b_rb + sg.bytes() + su.bytes() + sd.bytes();
            GpuLayerMlp::SparseMoE {
                router: r,
                router_bias: rb,
                shared_gate: sg,
                shared_up: su,
                shared_down: sd,
                lowrank_a_t: None,
                lowrank_b_t: None,
                bytes: mb,
            }
        };

        let bytes = b_in + b_post + attn.bytes + mlp.bytes();
        Ok(Self {
            layer: il,
            input_layernorm,
            post_attention_layernorm,
            attn,
            mlp,
            bytes,
        })
    }
}

pub struct GpuMtpWeights {
    pub eh_proj: GpuMatrix,
    pub enorm: CudaBuffer,
    pub hnorm: CudaBuffer,
    pub shared_head_norm: Option<CudaBuffer>,
    pub shared_head_head: Option<GpuMatrix>,
    pub layer: GpuLayerWeights,
    pub bytes: usize,
}

impl GpuMtpWeights {
    fn upload(
        ctx: &CudaContext,
        stream: &CudaStream,
        st: &SafetensorsModel,
        spec: &Exl3MtpTensors,
        qheal: Option<&Exlr8QhealOverlay>,
    ) -> Result<Self, String> {
        let bid = spec.block_id;
        let eh_proj = GpuMatrix::upload(ctx, stream, st, &spec.eh_proj)?;
        let ev = decode_dense_with_override_f32(st, &spec.enorm, Some(bid), qheal)?;
        let hv = decode_dense_with_override_f32(st, &spec.hnorm, Some(bid), qheal)?;
        let (enorm, b_e) = upload_f32_slice(ctx, stream, &ev)?;
        let (hnorm, b_h) = upload_f32_slice(ctx, stream, &hv)?;
        let (shared_head_norm, b_shn) = match &spec.shared_head_norm {
            Some(sn) => {
                let sv = decode_dense_with_override_f32(st, sn, Some(bid), qheal)?;
                let (buf, b) = upload_f32_slice(ctx, stream, &sv)?;
                (Some(buf), b)
            }
            None => (None, 0),
        };
        let (shared_head_head, b_shh) = match &spec.shared_head_head {
            Some(sh) => {
                let m = GpuMatrix::upload(ctx, stream, st, sh)?;
                let b = m.bytes();
                (Some(m), b)
            }
            None => (None, 0),
        };
        let layer = GpuLayerWeights::upload(ctx, stream, st, &spec.layer, qheal)?;
        let bytes = eh_proj.bytes() + b_e + b_h + b_shn + b_shh + layer.bytes;
        Ok(Self {
            eh_proj,
            enorm,
            hnorm,
            shared_head_norm,
            shared_head_head,
            layer,
            bytes,
        })
    }

    fn upload_exlr8_v4(
        ctx: &CudaContext,
        stream: &CudaStream,
        rel: &Exlr8V4OpenedRelease,
        dm: &Exlr8V4DenseLayerMap,
    ) -> Result<Self, String> {
        let bid = dm.layer;
        let st = rel
            .dense_layer_model(bid)
            .ok_or_else(|| format!("exlr8 v4 missing MTP dense model for layer {bid}"))?;
        let eh_spec = dm
            .mtp_eh_proj
            .as_ref()
            .ok_or_else(|| format!("exlr8 v4 MTP layer {bid} missing eh_proj"))?;
        let en_spec = dm
            .mtp_enorm
            .as_ref()
            .ok_or_else(|| format!("exlr8 v4 MTP layer {bid} missing enorm"))?;
        let hn_spec = dm
            .mtp_hnorm
            .as_ref()
            .ok_or_else(|| format!("exlr8 v4 MTP layer {bid} missing hnorm"))?;
        let eh_proj = GpuMatrix::upload(ctx, stream, st, eh_spec)?;
        let mut ev = vec![0.0f32; en_spec.nbytes / en_spec.dtype.elem_bytes().max(1)];
        let mut hv = vec![0.0f32; hn_spec.nbytes / hn_spec.dtype.elem_bytes().max(1)];
        rel.decode_dense_norm_f32(bid, en_spec, &mut ev)?;
        rel.decode_dense_norm_f32(bid, hn_spec, &mut hv)?;
        let (enorm, b_e) = upload_f32_slice(ctx, stream, &ev)?;
        let (hnorm, b_h) = upload_f32_slice(ctx, stream, &hv)?;
        let (shared_head_norm, b_shn) = match &dm.mtp_shared_head_norm {
            Some(sn) => {
                let mut sv = vec![0.0f32; sn.nbytes / sn.dtype.elem_bytes().max(1)];
                rel.decode_dense_norm_f32(bid, sn, &mut sv)?;
                let (buf, b) = upload_f32_slice(ctx, stream, &sv)?;
                (Some(buf), b)
            }
            None => (None, 0),
        };
        let layer = GpuLayerWeights::upload_exlr8_v4(ctx, stream, rel, dm)?;
        let bytes = eh_proj.bytes() + b_e + b_h + b_shn + layer.bytes;
        Ok(Self {
            eh_proj,
            enorm,
            hnorm,
            shared_head_norm,
            shared_head_head: None,
            layer,
            bytes,
        })
    }
}

pub struct GpuDenseTrunk {
    pub layers: Vec<GpuLayerWeights>,
    pub output_norm: CudaBuffer,
    pub output: GpuMatrix,
    pub mtp: Option<GpuMtpWeights>,
    pub total_bytes: usize,
}

impl GpuDenseTrunk {
    pub fn upload(
        ctx: &CudaContext,
        stream: &CudaStream,
        st: &SafetensorsModel,
        map: &Exl3ModelMap,
        qheal: Option<&Exlr8QhealOverlay>,
        vram_budget_bytes: usize,
    ) -> Result<Self, String> {
        let mut total_bytes = 0usize;
        let out_ln_v = decode_dense_with_override_f32(st, &map.output_norm, None, qheal)?;
        let (output_norm, b_on) = upload_f32_slice(ctx, stream, &out_ln_v)?;
        total_bytes = total_bytes.saturating_add(b_on);

        let output = GpuMatrix::upload(ctx, stream, st, &map.output)?;
        total_bytes = total_bytes.saturating_add(output.bytes());
        if total_bytes > vram_budget_bytes {
            return Err(format!(
                "GpuDenseTrunk output_norm+lm_head {} MiB exceeds budget {} MiB",
                total_bytes >> 20,
                vram_budget_bytes >> 20
            ));
        }

        let mut layers = Vec::with_capacity(map.layers.len());
        for l_spec in &map.layers {
            let lw = GpuLayerWeights::upload(ctx, stream, st, l_spec, qheal)?;
            total_bytes = total_bytes.saturating_add(lw.bytes);
            if total_bytes > vram_budget_bytes {
                return Err(format!(
                    "GpuDenseTrunk layer {} exceeded VRAM budget ({} MiB > {} MiB)",
                    l_spec.layer,
                    total_bytes >> 20,
                    vram_budget_bytes >> 20
                ));
            }
            layers.push(lw);
        }

        let mtp = match &map.mtp {
            Some(m_spec) => {
                let mw = GpuMtpWeights::upload(ctx, stream, st, m_spec, qheal)?;
                if total_bytes.saturating_add(mw.bytes) <= vram_budget_bytes {
                    total_bytes = total_bytes.saturating_add(mw.bytes);
                    Some(mw)
                } else {
                    None
                }
            }
            None => None,
        };

        stream.synchronize()?;
        Ok(Self {
            layers,
            output_norm,
            output,
            mtp,
            total_bytes,
        })
    }

    pub fn upload_exlr8_v4(
        ctx: &CudaContext,
        stream: &CudaStream,
        rel: &Exlr8V4OpenedRelease,
        vram_budget_bytes: usize,
    ) -> Result<Self, String> {
        let vt = rel
            .vocab_tensors
            .as_ref()
            .ok_or_else(|| "exlr8 v4 release missing vocab tensors".to_string())?;
        let vocab_st = rel
            .vocab_model
            .as_ref()
            .ok_or_else(|| "exlr8 v4 release missing vocab model".to_string())?;
        let mut total_bytes = 0usize;
        let mut out_ln_v = vec![0.0f32; rel.cfg.n_embd];
        rel.decode_vocab_norm_f32(&mut out_ln_v)?;
        let (output_norm, b_on) = upload_f32_slice(ctx, stream, &out_ln_v)?;
        total_bytes = total_bytes.saturating_add(b_on);

        let output = GpuMatrix::upload(ctx, stream, vocab_st, &vt.lm_head)?;
        total_bytes = total_bytes.saturating_add(output.bytes());
        if total_bytes > vram_budget_bytes {
            return Err(format!(
                "GpuDenseTrunk(exlr8-v4) output_norm+lm_head {} MiB exceeds budget {} MiB",
                total_bytes >> 20,
                vram_budget_bytes >> 20
            ));
        }

        let mut layers = Vec::with_capacity(rel.cfg.n_layer);
        for il in 0..rel.cfg.n_layer {
            let dm = rel
                .dense_layer_map(il)
                .ok_or_else(|| format!("exlr8 v4 missing dense layer map {il}"))?;
            let lw = GpuLayerWeights::upload_exlr8_v4(ctx, stream, rel, dm)?;
            total_bytes = total_bytes.saturating_add(lw.bytes);
            if total_bytes > vram_budget_bytes {
                return Err(format!(
                    "GpuDenseTrunk(exlr8-v4) layer {il} exceeded VRAM budget ({} MiB > {} MiB)",
                    total_bytes >> 20,
                    vram_budget_bytes >> 20
                ));
            }
            layers.push(lw);
        }

        let mtp = if rel.cfg.has_mtp() {
            if let Some(dm) = rel.dense_layer_map(rel.cfg.n_layer) {
                let mw = GpuMtpWeights::upload_exlr8_v4(ctx, stream, rel, dm)?;
                if total_bytes.saturating_add(mw.bytes) <= vram_budget_bytes {
                    total_bytes = total_bytes.saturating_add(mw.bytes);
                    Some(mw)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        stream.synchronize()?;
        Ok(Self {
            layers,
            output_norm,
            output,
            mtp,
            total_bytes,
        })
    }
}

pub struct GpuExpertWeights {
    pub layer: usize,
    pub expert_id: usize,
    pub gate: GpuMatrix,
    pub up: GpuMatrix,
    pub down: GpuMatrix,
    pub bytes: usize,
}

pub struct Glm53VramExpertPool {
    experts: Vec<GpuExpertWeights>,
    index: BTreeMap<(usize, usize), usize>,
    used_bytes: usize,
    cap_bytes: usize,
}

impl Glm53VramExpertPool {
    pub fn upload_planned_experts(
        ctx: &CudaContext,
        stream: &CudaStream,
        st: &SafetensorsModel,
        map: &Exl3ModelMap,
        planned: &[(usize, usize)],
        vcache_budget_bytes: usize,
    ) -> Result<Self, String> {
        let mut experts = Vec::new();
        let mut index = BTreeMap::new();
        let mut used_bytes = 0usize;

        if vcache_budget_bytes == 0 || planned.is_empty() {
            return Ok(Self {
                experts,
                index,
                used_bytes: 0,
                cap_bytes: vcache_budget_bytes,
            });
        }

        let mut layer_lookup: BTreeMap<usize, usize> = BTreeMap::new();
        for (idx_l, l) in map.layers.iter().enumerate() {
            layer_lookup.insert(l.layer, idx_l);
        }

        for &(il, eid) in planned {
            if index.contains_key(&(il, eid)) {
                continue;
            }
            let Some(&l_pos) = layer_lookup.get(&il) else {
                continue;
            };
            let Exl3LayerMlpTensors::SparseMoE {
                experts: ref layer_exps,
                ..
            } = map.layers[l_pos].mlp
            else {
                continue;
            };
            let Some(e) = layer_exps.iter().find(|ex| ex.expert_id == eid) else {
                continue;
            };
            let est = e
                .gate_proj
                .total_bytes()
                .saturating_add(e.up_proj.total_bytes())
                .saturating_add(e.down_proj.total_bytes())
                .saturating_add(64 * 1024);
            if used_bytes.saturating_add(est) > vcache_budget_bytes {
                continue;
            }
            let gate = GpuMatrix::upload(ctx, stream, st, &e.gate_proj)?;
            let up = GpuMatrix::upload(ctx, stream, st, &e.up_proj)?;
            let down = GpuMatrix::upload(ctx, stream, st, &e.down_proj)?;
            let eb = gate.bytes() + up.bytes() + down.bytes();
            let slot = experts.len();
            index.insert((il, eid), slot);
            experts.push(GpuExpertWeights {
                layer: il,
                expert_id: eid,
                gate,
                up,
                down,
                bytes: eb,
            });
            used_bytes = used_bytes.saturating_add(eb);
        }
        stream.synchronize()?;
        Ok(Self {
            experts,
            index,
            used_bytes,
            cap_bytes: vcache_budget_bytes,
        })
    }

    pub fn upload_planned_experts_exlr8_v4(
        ctx: &CudaContext,
        stream: &CudaStream,
        rel: &Exlr8V4OpenedRelease,
        planned: &[(usize, usize)],
        vcache_budget_bytes: usize,
    ) -> Result<Self, String> {
        let mut experts = Vec::new();
        let mut index = BTreeMap::new();
        let mut used_bytes = 0usize;

        if vcache_budget_bytes == 0 || planned.is_empty() {
            return Ok(Self {
                experts,
                index,
                used_bytes: 0,
                cap_bytes: vcache_budget_bytes,
            });
        }

        for &(il, eid) in planned {
            if rel.cfg.is_dense_layer(il) || index.contains_key(&(il, eid)) {
                continue;
            }
            let Some(eidx) = rel.expert_index(il) else {
                continue;
            };
            if eid >= eidx.n_experts {
                continue;
            }
            let unit_elems = eidx.hidden_dim.saturating_mul(EXL3_HADAMARD_DIM);
            let mut trellis_bytes = 0usize;
            for u in 0..eidx.n_units {
                let g_bits =
                    rel.manifest
                        .unit_width_for(il, false, eid, EXLR8_PROJ_GATE, u) as usize;
                let u_bits =
                    rel.manifest
                        .unit_width_for(il, false, eid, EXLR8_PROJ_UP, u) as usize;
                let d_bits =
                    rel.manifest
                        .unit_width_for(il, false, eid, EXLR8_PROJ_DOWN, u) as usize;
                trellis_bytes = trellis_bytes
                    .saturating_add(unit_elems.saturating_mul(g_bits + u_bits + d_bits) / 8);
            }
            let est = trellis_bytes.saturating_add(128 * 1024);
            if used_bytes.saturating_add(est) > vcache_budget_bytes {
                continue;
            }
            let gate =
                GpuMatrix::upload_exlr8_v4_gate_or_up(ctx, stream, rel, il, false, eid, false)?;
            let up =
                GpuMatrix::upload_exlr8_v4_gate_or_up(ctx, stream, rel, il, false, eid, true)?;
            let down = GpuMatrix::upload_exlr8_v4_down(ctx, stream, rel, il, false, eid)?;
            let eb = gate.bytes() + up.bytes() + down.bytes();
            let slot = experts.len();
            index.insert((il, eid), slot);
            experts.push(GpuExpertWeights {
                layer: il,
                expert_id: eid,
                gate,
                up,
                down,
                bytes: eb,
            });
            used_bytes = used_bytes.saturating_add(eb);
        }
        stream.synchronize()?;
        Ok(Self {
            experts,
            index,
            used_bytes,
            cap_bytes: vcache_budget_bytes,
        })
    }

    #[inline]
    pub fn get(&self, layer: usize, expert_id: usize) -> Option<&GpuExpertWeights> {
        let &slot = self.index.get(&(layer, expert_id))?;
        self.experts.get(slot)
    }

    #[inline]
    pub fn contains(&self, layer: usize, expert_id: usize) -> bool {
        self.index.contains_key(&(layer, expert_id))
    }

    #[inline]
    pub fn slot_count(&self) -> usize {
        self.experts.len()
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    #[inline]
    pub fn cap_bytes(&self) -> usize {
        self.cap_bytes
    }
}

pub struct GpuLayerKvBuffers {
    pub kv_q8: CudaBuffer,
    pub kv_scales: CudaBuffer,
    pub kv_f32: Option<CudaBuffer>,
    pub k_pe: CudaBuffer,
    pub idx_k: Option<CudaBuffer>,
    pub idx_k_scales: Option<CudaBuffer>,
    pub compact_q8: bool,
    pub bytes: usize,
}

pub struct Glm53GpuKvCache {
    max_slots: usize,
    max_context: usize,
    total_tokens: usize,
    mtp_slot_tokens: usize,
    n_layers: usize,
    kv_lora_rank: usize,
    rope_dim: usize,
    kv_quant: Glm53KvQuant,
    compact_q8: bool,
    layers: Vec<GpuLayerKvBuffers>,
    mtp_kv: Option<GpuLayerKvBuffers>,
    seq_lens: Vec<usize>,
    total_bytes: usize,
}

impl Glm53GpuKvCache {
    pub fn new(
        ctx: &CudaContext,
        cfg: &Glm53Config,
        kv_quant: Glm53KvQuant,
        max_slots: usize,
        max_context: usize,
        total_blocks: usize,
    ) -> Result<Self, String> {
        if max_slots == 0 || max_context == 0 || total_blocks == 0 {
            return Err(
                "Glm53GpuKvCache requires max_slots > 0, max_context > 0, and total_blocks > 0"
                    .to_string(),
            );
        }
        let compact_q8 = kv_quant == Glm53KvQuant::Q8_0;
        let total_toks = total_blocks
            .checked_mul(ti_kv::KV_BLOCK_SIZE)
            .ok_or_else(|| "Glm53GpuKvCache total_toks overflow".to_string())?;
        let kv_q8_bytes = total_toks
            .checked_mul(cfg.kv_lora_rank)
            .ok_or_else(|| "Glm53GpuKvCache kv_q8 overflow".to_string())?
            .max(16);
        let kv_groups = cfg.kv_lora_rank.div_ceil(32);
        let scale_elem_b = if compact_q8 { 2usize } else { 4usize };
        let kv_scales_bytes = total_toks
            .checked_mul(kv_groups)
            .and_then(|v| v.checked_mul(scale_elem_b))
            .ok_or_else(|| "Glm53GpuKvCache kv_scales overflow".to_string())?
            .max(16);
        let kv_f32_bytes = total_toks
            .checked_mul(cfg.kv_lora_rank)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| "Glm53GpuKvCache kv_f32 overflow".to_string())?
            .max(16);
        let k_pe_elem_b = if compact_q8 { 2usize } else { 4usize };
        let k_pe_bytes = total_toks
            .checked_mul(cfg.qk_rope_head_dim.max(1))
            .and_then(|v| v.checked_mul(k_pe_elem_b))
            .ok_or_else(|| "Glm53GpuKvCache k_pe overflow".to_string())?
            .max(16);
        let idx_k_elem_b = if compact_q8 { 1usize } else { 4usize };
        let idx_k_bytes = total_toks
            .checked_mul(cfg.indexer_head_dim.max(1))
            .and_then(|v| v.checked_mul(idx_k_elem_b))
            .ok_or_else(|| "Glm53GpuKvCache idx_k overflow".to_string())?
            .max(16);
        let idx_groups = cfg.indexer_head_dim.max(32).div_ceil(32);
        let idx_k_scales_bytes = total_toks
            .checked_mul(idx_groups)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| "Glm53GpuKvCache idx_k_scales overflow".to_string())?
            .max(16);

        let keep_f32 = !compact_q8;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        let mut total_bytes = 0usize;
        for il in 0..cfg.n_layer {
            let kv_q8 = ctx.alloc_bytes(kv_q8_bytes)?;
            let kv_scales = ctx.alloc_bytes(kv_scales_bytes)?;
            let kv_f32 = if keep_f32 {
                Some(ctx.alloc_bytes(kv_f32_bytes)?)
            } else {
                None
            };
            let k_pe = ctx.alloc_bytes(k_pe_bytes)?;
            let is_full = cfg.is_indexer_full(il);
            let idx_k = if is_full {
                Some(ctx.alloc_bytes(idx_k_bytes)?)
            } else {
                None
            };
            let idx_k_scales = if is_full && compact_q8 {
                Some(ctx.alloc_bytes(idx_k_scales_bytes)?)
            } else {
                None
            };
            let lb = kv_q8_bytes
                + kv_scales_bytes
                + if keep_f32 { kv_f32_bytes } else { 0 }
                + k_pe_bytes
                + if is_full { idx_k_bytes } else { 0 }
                + if is_full && compact_q8 {
                    idx_k_scales_bytes
                } else {
                    0
                };
            total_bytes = total_bytes.saturating_add(lb);
            layers.push(GpuLayerKvBuffers {
                kv_q8,
                kv_scales,
                kv_f32,
                k_pe,
                idx_k,
                idx_k_scales,
                compact_q8,
                bytes: lb,
            });
        }

        let mtp_slot_tokens = 16usize;
        let mtp_toks = max_slots.saturating_mul(mtp_slot_tokens).max(16);
        let mtp_kv = if cfg.has_mtp() {
            let m_q8_b = mtp_toks.saturating_mul(cfg.kv_lora_rank).max(16);
            let m_sc_b = mtp_toks
                .saturating_mul(kv_groups)
                .saturating_mul(scale_elem_b)
                .max(16);
            let m_f32_b = mtp_toks
                .saturating_mul(cfg.kv_lora_rank)
                .saturating_mul(4)
                .max(16);
            let m_pe_b = mtp_toks
                .saturating_mul(cfg.qk_rope_head_dim.max(1))
                .saturating_mul(k_pe_elem_b)
                .max(16);
            let kv_q8 = ctx.alloc_bytes(m_q8_b)?;
            let kv_scales = ctx.alloc_bytes(m_sc_b)?;
            let kv_f32 = if keep_f32 {
                Some(ctx.alloc_bytes(m_f32_b)?)
            } else {
                None
            };
            let k_pe = ctx.alloc_bytes(m_pe_b)?;
            let lb = m_q8_b + m_sc_b + if keep_f32 { m_f32_b } else { 0 } + m_pe_b;
            total_bytes = total_bytes.saturating_add(lb);
            Some(GpuLayerKvBuffers {
                kv_q8,
                kv_scales,
                kv_f32,
                k_pe,
                idx_k: None,
                idx_k_scales: None,
                compact_q8,
                bytes: lb,
            })
        } else {
            None
        };

        Ok(Self {
            max_slots,
            max_context,
            total_tokens: total_toks,
            mtp_slot_tokens,
            n_layers: cfg.n_layer,
            kv_lora_rank: cfg.kv_lora_rank,
            rope_dim: cfg.qk_rope_head_dim,
            kv_quant,
            compact_q8,
            layers,
            mtp_kv,
            seq_lens: vec![0usize; max_slots],
            total_bytes,
        })
    }

    #[inline]
    pub fn kv_quant(&self) -> Glm53KvQuant {
        self.kv_quant
    }

    #[inline]
    pub fn is_compact_q8(&self) -> bool {
        self.compact_q8
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    #[inline]
    pub fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    #[inline]
    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    #[inline]
    pub fn mtp_slot_base_token(&self, slot_id: usize) -> Result<usize, String> {
        if slot_id >= self.max_slots {
            return Err(format!(
                "Glm53GpuKvCache slot_id {slot_id} >= max_slots {}",
                self.max_slots
            ));
        }
        Ok(slot_id * self.mtp_slot_tokens)
    }

    #[inline]
    pub fn layer(&self, il: usize) -> Option<&GpuLayerKvBuffers> {
        self.layers.get(il)
    }

    #[inline]
    pub fn mtp_layer(&self) -> Option<&GpuLayerKvBuffers> {
        self.mtp_kv.as_ref()
    }

    #[inline]
    pub fn seq_len(&self, slot_id: usize) -> usize {
        self.seq_lens.get(slot_id).copied().unwrap_or(0)
    }

    #[inline]
    pub fn set_seq_len(&mut self, slot_id: usize, len: usize) {
        if let Some(s) = self.seq_lens.get_mut(slot_id) {
            *s = len.min(self.max_context);
        }
    }

    #[inline]
    pub fn kv_q8_base_dptr(&self, il: usize) -> Result<CUdeviceptr, String> {
        let l = self
            .layers
            .get(il)
            .ok_or_else(|| format!("Glm53GpuKvCache layer {il} out of bounds"))?;
        Ok(l.kv_q8.as_device_ptr())
    }

    #[inline]
    pub fn kv_scales_base_dptr(&self, il: usize) -> Result<CUdeviceptr, String> {
        let l = self
            .layers
            .get(il)
            .ok_or_else(|| format!("Glm53GpuKvCache layer {il} out of bounds"))?;
        Ok(l.kv_scales.as_device_ptr())
    }

    #[inline]
    pub fn k_pe_base_dptr(&self, il: usize) -> Result<CUdeviceptr, String> {
        let l = self
            .layers
            .get(il)
            .ok_or_else(|| format!("Glm53GpuKvCache layer {il} out of bounds"))?;
        Ok(l.k_pe.as_device_ptr())
    }

    #[inline]
    pub fn kv_f32_base_dptr(&self, il: usize) -> Result<Option<CUdeviceptr>, String> {
        let l = self
            .layers
            .get(il)
            .ok_or_else(|| format!("Glm53GpuKvCache layer {il} out of bounds"))?;
        Ok(l.kv_f32.as_ref().map(CudaBuffer::as_device_ptr))
    }

    #[inline]
    pub fn idx_k_base_dptr(&self, il: usize) -> Result<Option<CUdeviceptr>, String> {
        let l = self
            .layers
            .get(il)
            .ok_or_else(|| format!("Glm53GpuKvCache layer {il} out of bounds"))?;
        Ok(l.idx_k.as_ref().map(CudaBuffer::as_device_ptr))
    }

    #[inline]
    pub fn idx_k_scales_base_dptr(&self, il: usize) -> Result<Option<CUdeviceptr>, String> {
        let l = self
            .layers
            .get(il)
            .ok_or_else(|| format!("Glm53GpuKvCache layer {il} out of bounds"))?;
        Ok(l.idx_k_scales.as_ref().map(CudaBuffer::as_device_ptr))
    }

    #[inline]
    pub fn mtp_kv_q8_dptr(&self, slot_id: usize) -> Result<Option<CUdeviceptr>, String> {
        let base_tok = self.mtp_slot_base_token(slot_id)?;
        Ok(self
            .mtp_kv
            .as_ref()
            .map(|b| b.kv_q8.as_device_ptr() + (base_tok * self.kv_lora_rank) as u64))
    }

    #[inline]
    pub fn mtp_kv_scales_dptr(&self, slot_id: usize) -> Result<Option<CUdeviceptr>, String> {
        let base_tok = self.mtp_slot_base_token(slot_id)?;
        let groups = self.kv_lora_rank.div_ceil(32);
        let eb = if self.compact_q8 { 2usize } else { 4usize };
        Ok(self
            .mtp_kv
            .as_ref()
            .map(|b| b.kv_scales.as_device_ptr() + (base_tok * groups * eb) as u64))
    }

    #[inline]
    pub fn mtp_kv_f32_dptr(&self, slot_id: usize) -> Result<Option<CUdeviceptr>, String> {
        let base_tok = self.mtp_slot_base_token(slot_id)?;
        Ok(self.mtp_kv.as_ref().and_then(|l| {
            l.kv_f32
                .as_ref()
                .map(|b| b.as_device_ptr() + (base_tok * self.kv_lora_rank * 4) as u64)
        }))
    }

    #[inline]
    pub fn mtp_k_pe_dptr(&self, slot_id: usize) -> Result<Option<CUdeviceptr>, String> {
        let base_tok = self.mtp_slot_base_token(slot_id)?;
        let eb = if self.compact_q8 { 2usize } else { 4usize };
        Ok(self
            .mtp_kv
            .as_ref()
            .map(|b| b.k_pe.as_device_ptr() + (base_tok * self.rope_dim.max(1) * eb) as u64))
    }
}

pub struct Glm53PrefillBatchBuffers {
    pub m_macro_max: usize,
    pub m_hoist_max: usize,
    pub m_attn_max: usize,
    pub m_idx_score_max: usize,
    pub batch_sel_stride: usize,
    pub g_buf_elems: usize,
    pub d_x: CudaBuffer,
    pub d_norm: CudaBuffer,
    pub d_qr_raw: CudaBuffer,
    pub d_qr: CudaBuffer,
    pub d_q_all: CudaBuffer,
    pub d_q_pe: CudaBuffer,
    pub d_kv_raw: CudaBuffer,
    pub d_concat: CudaBuffer,
    pub d_attn_out: CudaBuffer,
    pub d_g: CudaBuffer,
    pub d_u: CudaBuffer,
    pub d_mid: CudaBuffer,
    pub d_moe_out: CudaBuffer,
    pub d_cpu_moe: CudaBuffer,
    pub d_router: CudaBuffer,
    pub d_topk_ids: CudaBuffer,
    pub d_topk_weights: CudaBuffer,
    pub d_vcache_ids: CudaBuffer,
    pub d_vcache_weights: CudaBuffer,
    pub d_vcache_in: CudaBuffer,
    pub d_vcache_out: CudaBuffer,
    pub d_idx_q: CudaBuffer,
    pub d_idx_k_raw: CudaBuffer,
    pub d_idx_k: CudaBuffer,
    pub d_idx_wp: CudaBuffer,
    pub d_idx_seq_lens: CudaBuffer,
    pub d_idx_scores: CudaBuffer,
    pub d_batch_pos: CudaBuffer,
    pub d_batch_phys: CudaBuffer,
    pub d_batch_sel_len: CudaBuffer,
    pub d_batch_sel_pos: CudaBuffer,
    pub total_bytes: usize,
}

impl Glm53PrefillBatchBuffers {
    pub fn new(
        ctx: &CudaContext,
        cfg: &Glm53Config,
        prefill_chunk_tokens: usize,
        max_context: usize,
        budget_bytes: usize,
    ) -> Result<Option<Self>, String> {
        let n_embd = cfg.n_embd.max(64);
        let q_lora = cfg.q_lora_rank.max(64);
        let kv_lora = cfg.kv_lora_rank.max(64);
        let qk_dim = cfg.qk_nope_head_dim.saturating_add(cfg.qk_rope_head_dim);
        let q_all_dim = cfg.n_head.saturating_mul(qk_dim).max(n_embd);
        let q_pe_dim = cfg.n_head.saturating_mul(cfg.qk_rope_head_dim.max(1));
        let q_abs_dim = cfg.n_head.saturating_mul(kv_lora);
        let kv_raw_dim = kv_lora.saturating_add(cfg.qk_rope_head_dim.max(1));
        let concat_dim = cfg.n_head.saturating_mul(cfg.v_head_dim).max(n_embd);
        let max_inter = cfg.dense_intermediate_size.max(cfg.n_ff_exp).max(64);
        let n_exp = cfg.n_expert.max(16);
        let idx_h = cfg.indexer_n_head.max(1);
        let idx_hd = cfg.indexer_head_dim.max(16);
        let idx_q_dim = idx_h.saturating_mul(idx_hd);
        let batch_sel_stride = cfg.indexer_top_k.max(64).min(max_context.max(64));

        let macro_per_tok = (n_embd * 4 + n_exp + 64).saturating_mul(4).max(4096);
        let hoist_per_tok = (q_lora + kv_raw_dim + idx_hd + idx_h + 2)
            .saturating_mul(4)
            .max(1024);
        let attn_per_tok = (q_lora
            + q_all_dim
            + q_pe_dim
            + concat_dim
            + n_embd * 3
            + max_inter * 3
            + idx_q_dim
            + idx_hd
            + batch_sel_stride
            + 2)
        .saturating_mul(4)
        .max(4096);
        let idx_score_cap = (4 * 1024 * 1024).min(budget_bytes / 12);

        let mut m_attn_max = ((budget_bytes / 3) / attn_per_tok)
            .min(prefill_chunk_tokens.max(2))
            .min(64);
        if m_attn_max < 2 {
            m_attn_max = (budget_bytes / (macro_per_tok + hoist_per_tok + attn_per_tok))
                .min(prefill_chunk_tokens.max(2))
                .min(64);
        }
        if m_attn_max < 2 {
            return Ok(None);
        }
        let attn_bytes_est = m_attn_max.saturating_mul(attn_per_tok);
        let m_idx_score_max = (idx_score_cap / max_context.max(64).saturating_mul(4))
            .clamp(1, m_attn_max);
        let idx_score_bytes = m_idx_score_max
            .saturating_mul(max_context.max(64))
            .saturating_mul(4);
        let rem_for_macro_hoist = budget_bytes
            .saturating_sub(attn_bytes_est)
            .saturating_sub(idx_score_bytes);
        let max_hoist_cap = prefill_chunk_tokens.max(2).min(512);
        let m_hoist_max = (rem_for_macro_hoist / (macro_per_tok + hoist_per_tok))
            .min(max_hoist_cap)
            .max(m_attn_max);
        let hoist_bytes_est = m_hoist_max.saturating_mul(hoist_per_tok);
        let rem_for_macro = rem_for_macro_hoist.saturating_sub(hoist_bytes_est);
        let m_macro_max = (rem_for_macro / macro_per_tok)
            .min(prefill_chunk_tokens.max(2))
            .min(2048)
            .max(m_hoist_max);
        let total_est = m_macro_max
            .saturating_mul(macro_per_tok)
            .saturating_add(hoist_bytes_est)
            .saturating_add(attn_bytes_est)
            .saturating_add(idx_score_bytes);
        let (m_macro_max, m_hoist_max, m_attn_max) = if total_est > budget_bytes {
            let scaled = (budget_bytes.saturating_sub(idx_score_bytes)
                / (macro_per_tok + hoist_per_tok + attn_per_tok))
                .min(prefill_chunk_tokens.max(2))
                .min(64);
            if scaled < 2 {
                return Ok(None);
            }
            (scaled, scaled, scaled)
        } else {
            (m_macro_max, m_hoist_max, m_attn_max)
        };
        let m_idx_score_max = m_idx_score_max.min(m_attn_max).max(1);
        let g_buf_elems = m_attn_max.saturating_mul(max_inter);

        let mut total_bytes = 0usize;
        let mut alloc = |elems: usize| -> Result<CudaBuffer, String> {
            let b = elems.saturating_mul(4).max(16);
            total_bytes = total_bytes.saturating_add(b);
            ctx.alloc_bytes(b)
        };
        let d_x = alloc(m_macro_max * n_embd)?;
        let d_norm = alloc(m_macro_max * n_embd)?;
        let d_qr_raw = alloc(m_attn_max * q_lora)?;
        let d_qr = alloc(m_hoist_max * q_lora)?;
        let d_q_all = alloc(m_attn_max * q_all_dim)?;
        let d_q_pe = alloc(m_attn_max * q_pe_dim)?;
        let d_kv_raw = alloc(m_hoist_max * kv_raw_dim)?;
        let d_concat = alloc(m_attn_max * concat_dim)?;
        let d_attn_out = alloc(m_attn_max * n_embd)?;
        let d_g = alloc(g_buf_elems)?;
        let d_u = alloc(g_buf_elems)?;
        let d_mid = alloc(g_buf_elems)?;
        let moe_or_mla_elems = (m_macro_max * n_embd).max(m_attn_max * q_abs_dim);
        let d_moe_out = alloc(moe_or_mla_elems)?;
        let d_cpu_moe = alloc(moe_or_mla_elems)?;
        let d_router = alloc(m_macro_max * n_exp)?;
        let d_topk_ids = alloc(m_macro_max * 16)?;
        let d_topk_weights = alloc(m_macro_max * 16)?;
        let d_vcache_ids = alloc(m_macro_max * 16)?;
        let d_vcache_weights = alloc(m_macro_max * 16)?;
        let d_vcache_in = alloc(m_attn_max * n_embd)?;
        let d_vcache_out = alloc(m_attn_max * n_embd)?;
        let d_idx_q = alloc(m_attn_max * idx_q_dim)?;
        let d_idx_k_raw = alloc(m_attn_max * idx_hd)?;
        let d_idx_k = alloc(m_hoist_max * idx_hd)?;
        let d_idx_wp = alloc(m_hoist_max * idx_h)?;
        let d_idx_seq_lens = alloc(m_attn_max)?;
        let d_idx_scores = alloc(m_idx_score_max * max_context.max(64))?;
        let d_batch_pos = alloc(m_hoist_max)?;
        let d_batch_phys = alloc(m_hoist_max)?;
        let d_batch_sel_len = alloc(m_attn_max)?;
        let d_batch_sel_pos = alloc(m_attn_max * batch_sel_stride)?;

        Ok(Some(Self {
            m_macro_max,
            m_hoist_max,
            m_attn_max,
            m_idx_score_max,
            batch_sel_stride,
            g_buf_elems,
            d_x,
            d_norm,
            d_qr_raw,
            d_qr,
            d_q_all,
            d_q_pe,
            d_kv_raw,
            d_concat,
            d_attn_out,
            d_g,
            d_u,
            d_mid,
            d_moe_out,
            d_cpu_moe,
            d_router,
            d_topk_ids,
            d_topk_weights,
            d_vcache_ids,
            d_vcache_weights,
            d_vcache_in,
            d_vcache_out,
            d_idx_q,
            d_idx_k_raw,
            d_idx_k,
            d_idx_wp,
            d_idx_seq_lens,
            d_idx_scores,
            d_batch_pos,
            d_batch_phys,
            d_batch_sel_len,
            d_batch_sel_pos,
            total_bytes,
        }))
    }
}

pub struct Glm53GpuWorkspace {
    pub x_f32: CudaBuffer,
    pub x_norm_f32: CudaBuffer,
    pub attn_out_f32: CudaBuffer,
    pub moe_out_f32: CudaBuffer,
    pub logits_f32: CudaBuffer,
    pub x_rot_f32: CudaBuffer,
    pub z_tmp_f32: CudaBuffer,
    pub qr_raw_f32: CudaBuffer,
    pub qr_f32: CudaBuffer,
    pub q_all_f32: CudaBuffer,
    pub q_pe_f32: CudaBuffer,
    pub q_abs_f32: CudaBuffer,
    pub out_latent_f32: CudaBuffer,
    pub kv_raw_f32: CudaBuffer,
    pub kv_cmpr_f32: CudaBuffer,
    pub k_pe_f32: CudaBuffer,
    pub iq_f32: CudaBuffer,
    pub ik_raw_f32: CudaBuffer,
    pub ik_f32: CudaBuffer,
    pub idx_wp_f32: CudaBuffer,
    pub idx_scores_f32: CudaBuffer,
    pub block_table_i32: CudaBuffer,
    pub sel_pos_i32: CudaBuffer,
    pub sel_latent_f32: Option<CudaBuffer>,
    pub sel_kv_exp_f32: Option<CudaBuffer>,
    pub split_k_nope_f32: CudaBuffer,
    pub concat_out_f32: CudaBuffer,
    pub router_logits_f32: CudaBuffer,
    pub topk_ids_i32: CudaBuffer,
    pub topk_weights_f32: CudaBuffer,
    pub expert_g_f32: CudaBuffer,
    pub expert_u_f32: CudaBuffer,
    pub expert_mid_f32: CudaBuffer,
    pub vcache_outs_f32: CudaBuffer,
    pub vcache_weights_f32: CudaBuffer,
    pub vcache_weights_pinned: CudaPinnedBuffer,
    pub lowrank_mid_f32: CudaBuffer,
    pub lowrank_tmp_f32: CudaBuffer,
    pub cpu_moe_in_f32: CudaBuffer,
    pub mtp_concat_f32: CudaBuffer,
    pub mtp_h_norm_f32: CudaBuffer,
    pub d_step_pos: CudaBuffer,
    pub d_step_phys: CudaBuffer,
    pub d_step_sel_len: CudaBuffer,
    pub mla_split_out_f32: CudaBuffer,
    pub mla_split_lse_f32: CudaBuffer,
    pub mla_split_k: usize,
    pub step_meta_pinned: CudaPinnedBuffer,
    pub router_ids_pinned: CudaPinnedBuffer,
    pub router_wts_pinned: CudaPinnedBuffer,
    pub router_norm_pinned: CudaPinnedBuffer,
    pub cpu_moe_pinned: CudaPinnedBuffer,
    pub emb_pinned: CudaPinnedBuffer,
    pub logits_pinned: CudaPinnedBuffer,
    pub sel_pos_pinned: CudaPinnedBuffer,
    pub idx_scores_pinned: CudaPinnedBuffer,
    pub block_table_pinned: CudaPinnedBuffer,
    pub sel_kv_cap: usize,
    pub total_bytes: usize,
}

impl Glm53GpuWorkspace {
    pub fn new(
        ctx: &CudaContext,
        cfg: &Glm53Config,
        max_context: usize,
        kv_quant: Glm53KvQuant,
    ) -> Result<Self, String> {
        let compact_q8 = kv_quant == Glm53KvQuant::Q8_0;
        let embd = cfg.n_embd.max(128);
        let vocab = cfg.vocab_size.max(64);
        let inter = cfg.n_ff_exp.max(cfg.dense_intermediate_size).max(128);
        let q_lora = cfg.q_lora_rank.max(64);
        let kv_lora = cfg.kv_lora_rank.max(64);
        let qk_dim = cfg.qk_nope_head_dim.saturating_add(cfg.qk_rope_head_dim);
        let q_all = cfg.n_head.saturating_mul(qk_dim).max(embd);
        let q_pe = cfg.n_head.saturating_mul(cfg.qk_rope_head_dim.max(1));
        let q_abs = cfg.n_head.saturating_mul(kv_lora).max(embd);
        let kv_raw = kv_lora.saturating_add(cfg.qk_rope_head_dim.max(1));
        let idx_q = cfg
            .indexer_n_head
            .max(1)
            .saturating_mul(cfg.indexer_head_dim.max(16));
        let idx_k = cfg.indexer_head_dim.max(16);
        let idx_h = cfg.indexer_n_head.max(1);
        let kv_exp_tok = cfg
            .n_head
            .saturating_mul(cfg.qk_nope_head_dim.saturating_add(cfg.v_head_dim))
            .max(embd);
        let sel_cap = if compact_q8 {
            cfg.indexer_top_k.max(64).min(max_context.max(64))
        } else {
            let sel_cap_by_mem = (256 * 1024 * 1024) / (kv_exp_tok.saturating_mul(4).max(4));
            cfg.indexer_top_k
                .max(64)
                .min(max_context.max(64))
                .min(sel_cap_by_mem.max(64))
        };
        let concat_dim = cfg.n_head.saturating_mul(cfg.v_head_dim).max(embd);
        let max_vec = embd
            .max(inter)
            .max(q_all)
            .max(kv_exp_tok)
            .max(vocab)
            .max(embd.saturating_mul(8));
        let max_k = cfg.n_expert_used.max(8);

        let mut total_bytes = 0usize;
        let mut alloc = |elems: usize, elem_bytes: usize| -> Result<CudaBuffer, String> {
            let b = elems.saturating_mul(elem_bytes).max(16);
            total_bytes = total_bytes.saturating_add(b);
            ctx.alloc_bytes(b)
        };

        let x_f32 = alloc(embd, 4)?;
        let x_norm_f32 = alloc(embd, 4)?;
        let attn_out_f32 = alloc(embd, 4)?;
        let moe_out_f32 = alloc(embd, 4)?;
        let logits_f32 = alloc(vocab.saturating_mul(3), 4)?;
        let x_rot_f32 = alloc(max_vec, 4)?;
        let z_tmp_f32 = alloc(max_vec, 4)?;
        let qr_raw_f32 = alloc(q_lora, 4)?;
        let qr_f32 = alloc(q_lora, 4)?;
        let q_all_f32 = alloc(q_all, 4)?;
        let q_pe_f32 = alloc(q_pe, 4)?;
        let q_abs_f32 = alloc(q_abs, 4)?;
        let out_latent_f32 = alloc(q_abs, 4)?;
        let kv_raw_f32 = alloc(kv_raw, 4)?;
        let kv_cmpr_f32 = alloc(kv_lora, 4)?;
        let k_pe_f32 = alloc(cfg.qk_rope_head_dim.max(1), 4)?;
        let iq_f32 = alloc(idx_q, 4)?;
        let ik_raw_f32 = alloc(idx_k, 4)?;
        let ik_f32 = alloc(idx_k, 4)?;
        let idx_wp_f32 = alloc(idx_h, 4)?;
        let idx_scores_f32 = alloc(max_context.max(64), 4)?;
        let block_table_i32 = alloc(max_context.div_ceil(ti_kv::KV_BLOCK_SIZE).max(16), 4)?;
        let sel_pos_i32 = alloc(sel_cap, 4)?;
        let (sel_latent_f32, sel_kv_exp_f32) = if compact_q8 {
            (None, None)
        } else {
            (
                Some(alloc(sel_cap.saturating_mul(kv_lora), 4)?),
                Some(alloc(sel_cap.saturating_mul(kv_exp_tok), 4)?),
            )
        };
        let split_k_nope_f32 = alloc(cfg.n_head.saturating_mul(cfg.qk_nope_head_dim).max(16), 4)?;
        let concat_out_f32 = alloc(concat_dim, 4)?;
        let router_logits_f32 = alloc(cfg.n_expert.max(16), 4)?;
        let topk_ids_i32 = alloc(16, 4)?;
        let topk_weights_f32 = alloc(16, 4)?;
        let expert_g_f32 = alloc(inter, 4)?;
        let expert_u_f32 = alloc(inter, 4)?;
        let expert_mid_f32 = alloc(inter, 4)?;
        let vcache_outs_f32 = alloc(max_k.saturating_mul(embd), 4)?;
        let vcache_weights_f32 = alloc(max_k, 4)?;
        let vcache_weights_pinned =
            ctx.alloc_pinned_bytes(cfg.n_layer.max(80).saturating_mul(16).saturating_mul(4))?;
        let lowrank_mid_f32 = alloc(256, 4)?;
        let lowrank_tmp_f32 = alloc(embd, 4)?;
        let cpu_moe_in_f32 = alloc(embd, 4)?;
        let mtp_concat_f32 = alloc(embd.saturating_mul(2), 4)?;
        let mtp_h_norm_f32 = alloc(embd, 4)?;
        let mla_split_k = 8usize;
        let d_step_pos = alloc(4, 4)?;
        let d_step_phys = alloc(4, 4)?;
        let d_step_sel_len = alloc(4, 4)?;
        let mla_split_out_f32 = alloc(
            cfg.n_head
                .max(1)
                .saturating_mul(mla_split_k)
                .saturating_mul(kv_lora),
            4,
        )?;
        let mla_split_lse_f32 = alloc(cfg.n_head.max(1).saturating_mul(mla_split_k), 4)?;
        let step_meta_pinned = ctx.alloc_pinned_bytes(256)?;
        let router_ids_pinned = ctx.alloc_pinned_bytes(8 * 16 * 4)?;
        let router_wts_pinned = ctx.alloc_pinned_bytes(8 * 16 * 4)?;
        let router_norm_pinned = ctx.alloc_pinned_bytes(embd.saturating_mul(8).saturating_mul(4))?;
        let cpu_moe_pinned = ctx.alloc_pinned_bytes(embd.saturating_mul(8).saturating_mul(4))?;
        let emb_pinned = ctx.alloc_pinned_bytes(embd.saturating_mul(8).saturating_mul(4))?;
        let logits_pinned = ctx.alloc_pinned_bytes(vocab.saturating_mul(3).saturating_mul(4))?;
        let sel_pos_pinned = ctx.alloc_pinned_bytes(sel_cap.saturating_mul(4).max(64))?;
        let idx_scores_pinned = ctx.alloc_pinned_bytes(max_context.max(64).saturating_mul(4))?;
        let block_table_pinned = ctx.alloc_pinned_bytes(
            max_context
                .div_ceil(ti_kv::KV_BLOCK_SIZE)
                .max(16)
                .saturating_mul(4),
        )?;

        Ok(Self {
            x_f32,
            x_norm_f32,
            attn_out_f32,
            moe_out_f32,
            logits_f32,
            x_rot_f32,
            z_tmp_f32,
            qr_raw_f32,
            qr_f32,
            q_all_f32,
            q_pe_f32,
            q_abs_f32,
            out_latent_f32,
            kv_raw_f32,
            kv_cmpr_f32,
            k_pe_f32,
            iq_f32,
            ik_raw_f32,
            ik_f32,
            idx_wp_f32,
            idx_scores_f32,
            block_table_i32,
            sel_pos_i32,
            sel_latent_f32,
            sel_kv_exp_f32,
            split_k_nope_f32,
            concat_out_f32,
            router_logits_f32,
            topk_ids_i32,
            topk_weights_f32,
            expert_g_f32,
            expert_u_f32,
            expert_mid_f32,
            vcache_outs_f32,
            vcache_weights_f32,
            vcache_weights_pinned,
            lowrank_mid_f32,
            lowrank_tmp_f32,
            cpu_moe_in_f32,
            mtp_concat_f32,
            mtp_h_norm_f32,
            d_step_pos,
            d_step_phys,
            d_step_sel_len,
            mla_split_out_f32,
            mla_split_lse_f32,
            mla_split_k,
            step_meta_pinned,
            router_ids_pinned,
            router_wts_pinned,
            router_norm_pinned,
            cpu_moe_pinned,
            emb_pinned,
            logits_pinned,
            sel_pos_pinned,
            idx_scores_pinned,
            block_table_pinned,
            sel_kv_cap: sel_cap,
            total_bytes,
        })
    }
}

pub fn pinned_as_f32_slice(buf: &CudaPinnedBuffer, elems: usize) -> Result<&[f32], String> {
    let need = elems
        .checked_mul(4)
        .ok_or_else(|| "pinned_as_f32_slice byte count overflow".to_string())?;
    if need > buf.bytes() {
        return Err(format!(
            "pinned_as_f32_slice need={need} > cap={}",
            buf.bytes()
        ));
    }
    let ptr = buf.as_ptr();
    if (ptr as usize) % core::mem::align_of::<f32>() != 0 {
        return Err("pinned_as_f32_slice misaligned pointer".to_string());
    }
    // SAFETY: ptr is page-aligned pinned host memory with at least elems*4 valid bytes.
    Ok(unsafe { core::slice::from_raw_parts(ptr as *const f32, elems) })
}

pub fn pinned_as_f32_mut(buf: &mut CudaPinnedBuffer, elems: usize) -> Result<&mut [f32], String> {
    let need = elems
        .checked_mul(4)
        .ok_or_else(|| "pinned_as_f32_mut byte count overflow".to_string())?;
    if need > buf.bytes() {
        return Err(format!(
            "pinned_as_f32_mut need={need} > cap={}",
            buf.bytes()
        ));
    }
    let ptr = buf.as_mut_ptr();
    if (ptr as usize) % core::mem::align_of::<f32>() != 0 {
        return Err("pinned_as_f32_mut misaligned pointer".to_string());
    }
    // SAFETY: ptr is exclusively owned page-aligned pinned host memory with at least elems*4 bytes.
    Ok(unsafe { core::slice::from_raw_parts_mut(ptr as *mut f32, elems) })
}

pub fn pinned_as_i32_slice(buf: &CudaPinnedBuffer, elems: usize) -> Result<&[i32], String> {
    let need = elems
        .checked_mul(4)
        .ok_or_else(|| "pinned_as_i32_slice byte count overflow".to_string())?;
    if need > buf.bytes() {
        return Err(format!(
            "pinned_as_i32_slice need={need} > cap={}",
            buf.bytes()
        ));
    }
    let ptr = buf.as_ptr();
    if (ptr as usize) % core::mem::align_of::<i32>() != 0 {
        return Err("pinned_as_i32_slice misaligned pointer".to_string());
    }
    // SAFETY: ptr is page-aligned pinned host memory with at least elems*4 valid bytes.
    Ok(unsafe { core::slice::from_raw_parts(ptr as *const i32, elems) })
}

pub fn pinned_as_i32_mut(buf: &mut CudaPinnedBuffer, elems: usize) -> Result<&mut [i32], String> {
    let need = elems
        .checked_mul(4)
        .ok_or_else(|| "pinned_as_i32_mut byte count overflow".to_string())?;
    if need > buf.bytes() {
        return Err(format!(
            "pinned_as_i32_mut need={need} > cap={}",
            buf.bytes()
        ));
    }
    let ptr = buf.as_mut_ptr();
    if (ptr as usize) % core::mem::align_of::<i32>() != 0 {
        return Err("pinned_as_i32_mut misaligned pointer".to_string());
    }
    // SAFETY: ptr is exclusively owned page-aligned pinned host memory with at least elems*4 bytes.
    Ok(unsafe { core::slice::from_raw_parts_mut(ptr as *mut i32, elems) })
}
