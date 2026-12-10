use ti_cpu::worker_pool::PinnedWorkerPool;
use ti_format::gguf::GgmlType;
use ti_moe::tables::{IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS};

pub const QK_K: usize = 256;
pub const QK8_0: usize = 32;

#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = (h >> 10) & 0x1f;
    let frac = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = -14i32;
            let mut m = frac;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | (((exp as u32) + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

#[inline(always)]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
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
            sign | 0x7c00
        } else {
            sign | ((e2 as u16) << 10)
        }
    } else {
        sign | ((e as u16) << 10) | ((rounded >> 13) as u16)
    }
}

#[inline(always)]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

pub fn dequantize_row_any(ty: GgmlType, raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    let k = out.len();
    let expected = ty.nbytes(k).map_err(|e| e.to_string())?;
    if raw.len() != expected {
        return Err(format!(
            "dequantize_row_any({ty:?}, k={k}): raw len {} != expected {expected}",
            raw.len()
        ));
    }
    match ty {
        GgmlType::F32 => {
            for i in 0..k {
                let b = [raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]];
                out[i] = f32::from_le_bytes(b);
            }
            Ok(())
        }
        GgmlType::F16 => {
            for i in 0..k {
                out[i] = f16_to_f32(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]));
            }
            Ok(())
        }
        GgmlType::BF16 => {
            for i in 0..k {
                out[i] = bf16_to_f32(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]));
            }
            Ok(())
        }
        GgmlType::Q8_0 => {
            let nb = k / QK8_0;
            for bi in 0..nb {
                let blk = &raw[bi * 34..(bi + 1) * 34];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let base = bi * QK8_0;
                for j in 0..QK8_0 {
                    out[base + j] = d * (blk[2 + j] as i8 as f32);
                }
            }
            Ok(())
        }
        GgmlType::Q4_K => {
            let nb = k / QK_K;
            for bi in 0..nb {
                let blk = &raw[bi * 144..(bi + 1) * 144];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                for chunk in 0..4 {
                    let is = chunk * 2;
                    let (sc0, m0) = get_scale_min_k4(is, scales);
                    let (sc1, m1) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * (sc0 as f32);
                    let min1 = dmin * (m0 as f32);
                    let d2 = d * (sc1 as f32);
                    let min2 = dmin * (m1 as f32);
                    let q = &qs[chunk * 32..chunk * 32 + 32];
                    let base = bi * QK_K + chunk * 64;
                    for l in 0..32 {
                        out[base + l] = d1 * ((q[l] & 0x0f) as f32) - min1;
                        out[base + 32 + l] = d2 * ((q[l] >> 4) as f32) - min2;
                    }
                }
            }
            Ok(())
        }
        GgmlType::IQ3_S => {
            let nb = k / QK_K;
            for bi in 0..nb {
                let blk = &raw[bi * 110..(bi + 1) * 110];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..66];
                let qh = &blk[66..74];
                let signs = &blk[74..106];
                let scales = &blk[106..110];
                let mut y = bi * QK_K;
                for ib32 in 0..8 {
                    let s_nib = if (ib32 & 1) == 0 {
                        scales[ib32 / 2] & 0x0f
                    } else {
                        scales[ib32 / 2] >> 4
                    };
                    let db = d * (1 + 2 * (s_nib as i32)) as f32;
                    let qh_b = qh[ib32] as usize;
                    for l in 0..4 {
                        let idx1 = (qs[8 * ib32 + 2 * l] as usize) | ((qh_b << (8 - 2 * l)) & 256);
                        let idx2 =
                            (qs[8 * ib32 + 2 * l + 1] as usize) | ((qh_b << (7 - 2 * l)) & 256);
                        let g1 = IQ3S_GRID[idx1].to_le_bytes();
                        let g2 = IQ3S_GRID[idx2].to_le_bytes();
                        let sb = signs[4 * ib32 + l];
                        for j in 0..4 {
                            let s1 = if (sb & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                            let s2 = if (sb & KMASK_IQ2XS[j + 4]) != 0 { -1.0 } else { 1.0 };
                            out[y + j] = db * (g1[j] as f32) * s1;
                            out[y + j + 4] = db * (g2[j] as f32) * s2;
                        }
                        y += 8;
                    }
                }
            }
            Ok(())
        }
        GgmlType::IQ3_XXS => {
            let nb = k / QK_K;
            for bi in 0..nb {
                let blk = &raw[bi * 98..(bi + 1) * 98];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..66];
                let aux = &blk[66..98];
                let mut y = bi * QK_K;
                for ib32 in 0..8 {
                    let aux32 = u32::from_le_bytes([
                        aux[ib32 * 4],
                        aux[ib32 * 4 + 1],
                        aux[ib32 * 4 + 2],
                        aux[ib32 * 4 + 3],
                    ]);
                    let db = d * (0.5 + ((aux32 >> 28) as f32)) * 0.5;
                    for l in 0..4 {
                        let g1 = IQ3XXS_GRID[qs[ib32 * 8 + l * 2] as usize].to_le_bytes();
                        let g2 = IQ3XXS_GRID[qs[ib32 * 8 + l * 2 + 1] as usize].to_le_bytes();
                        let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                        for j in 0..4 {
                            let s1 = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                            let s2 = if (signs & KMASK_IQ2XS[4 + j]) != 0 { -1.0 } else { 1.0 };
                            out[y + j] = db * (g1[j] as f32) * s1;
                            out[y + 4 + j] = db * (g2[j] as f32) * s2;
                        }
                        y += 8;
                    }
                }
            }
            Ok(())
        }
        other => Err(format!("unsupported Inkling2 quant type {other:?}")),
    }
}

pub fn quant_dot_row_f32(ty: GgmlType, raw_row: &[u8], x: &[f32]) -> Result<f32, String> {
    if ty == GgmlType::F32 {
        if raw_row.len() != x.len() * 4 {
            return Err("F32 row length mismatch".to_string());
        }
        let mut acc = 0.0f64;
        for (i, &xv) in x.iter().enumerate() {
            let w = f32::from_le_bytes([
                raw_row[i * 4],
                raw_row[i * 4 + 1],
                raw_row[i * 4 + 2],
                raw_row[i * 4 + 3],
            ]);
            acc += (w as f64) * (xv as f64);
        }
        return Ok(acc as f32);
    }
    let mut deq = vec![0.0f32; x.len()];
    dequantize_row_any(ty, raw_row, &mut deq)?;
    let mut acc = 0.0f64;
    for (&w, &xv) in deq.iter().zip(x.iter()) {
        acc += (w as f64) * (xv as f64);
    }
    Ok(acc as f32)
}

#[inline(always)]
pub fn situ_activation_f32(gate: f32, up: f32, beta: f32, linear_beta: f32) -> f32 {
    let g = gate as f64;
    let u = up as f64;
    let b = beta as f64;
    let sig = 1.0f64 / (1.0f64 + (-g).exp());
    let act = b * (g / b).tanh() * sig;
    let u_cap = if linear_beta > 0.0 {
        let lb = linear_beta as f64;
        lb * (u / lb).tanh()
    } else {
        u
    };
    (act * u_cap) as f32
}

pub fn route_sigmoid_bias_inkling2(
    logits: &[f32],
    bias: Option<&[f32]>,
    top_k: usize,
    route_scale: f32,
    norm_eps: f32,
) -> Result<Vec<(usize, f32)>, String> {
    let n = logits.len();
    if n == 0 || top_k == 0 || top_k > n {
        return Err(format!("invalid router dims: n={n} top_k={top_k}"));
    }
    if let Some(b) = bias {
        if b.len() != n {
            return Err(format!("router bias len {} != n_expert {n}", b.len()));
        }
    }

    let mut probs = Vec::with_capacity(n);
    let mut scored = Vec::with_capacity(n);
    for e in 0..n {
        let p = 1.0f64 / (1.0f64 + (-(logits[e] as f64)).exp());
        let sel = if let Some(b) = bias {
            p + (b[e] as f64)
        } else {
            p
        };
        probs.push(p);
        scored.push((e, sel));
    }

    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k);

    let mut sum_w = 0.0f64;
    for &(e, _) in &scored {
        sum_w += probs[e];
    }
    let denom = sum_w + (norm_eps as f64);
    let scale = route_scale as f64;
    let mut out = Vec::with_capacity(top_k);
    for &(e, _) in &scored {
        let w = (probs[e] / denom) * scale;
        out.push((e, w as f32));
    }
    Ok(out)
}

#[derive(Clone, Debug)]
pub struct Inkling2ExpertBank {
    pub ggml_type_gate_up: GgmlType,
    pub ggml_type_down: GgmlType,
    pub n_expert: usize,
    pub n_embd: usize,
    pub n_ff_exp: usize,
    pub gate_up_raw: Vec<u8>,
    pub down_raw: Vec<u8>,
    pub gate_up_row_bytes: usize,
    pub down_row_bytes: usize,
}

impl Inkling2ExpertBank {
    pub fn from_raw(
        ggml_type_gate_up: GgmlType,
        gate_up_raw: Vec<u8>,
        ggml_type_down: GgmlType,
        down_raw: Vec<u8>,
        n_expert: usize,
        n_embd: usize,
        n_ff_exp: usize,
    ) -> Result<Self, String> {
        let gate_up_row_bytes = ggml_type_gate_up
            .nbytes(n_embd)
            .map_err(|e| e.to_string())?;
        let down_row_bytes = ggml_type_down
            .nbytes(n_ff_exp)
            .map_err(|e| e.to_string())?;
        let exp_gu = n_expert
            .checked_mul(2 * n_ff_exp)
            .and_then(|v| v.checked_mul(gate_up_row_bytes))
            .ok_or("gate_up size overflow")?;
        let exp_dn = n_expert
            .checked_mul(n_embd)
            .and_then(|v| v.checked_mul(down_row_bytes))
            .ok_or("down size overflow")?;
        if gate_up_raw.len() != exp_gu {
            return Err(format!(
                "gate_up_raw len {} != expected {exp_gu}",
                gate_up_raw.len()
            ));
        }
        if down_raw.len() != exp_dn {
            return Err(format!(
                "down_raw len {} != expected {exp_dn}",
                down_raw.len()
            ));
        }
        Ok(Self {
            ggml_type_gate_up,
            ggml_type_down,
            n_expert,
            n_embd,
            n_ff_exp,
            gate_up_raw,
            down_raw,
            gate_up_row_bytes,
            down_row_bytes,
        })
    }

    pub fn eval_single_expert(
        &self,
        expert_id: usize,
        x: &[f32],
        situ_beta: f32,
        situ_linear_beta: f32,
        out: &mut [f32],
    ) -> Result<(), String> {
        if expert_id >= self.n_expert {
            return Err(format!(
                "expert_id {expert_id} >= n_expert {}",
                self.n_expert
            ));
        }
        if x.len() != self.n_embd || out.len() != self.n_embd {
            return Err("expert eval dimension mismatch".to_string());
        }

        let gu_stride = 2 * self.n_ff_exp * self.gate_up_row_bytes;
        let gu_base = expert_id * gu_stride;
        let mut hidden = vec![0.0f32; self.n_ff_exp];
        for j in 0..self.n_ff_exp {
            let g_off = gu_base + j * self.gate_up_row_bytes;
            let u_off = gu_base + (self.n_ff_exp + j) * self.gate_up_row_bytes;
            let gate = quant_dot_row_f32(
                self.ggml_type_gate_up,
                &self.gate_up_raw[g_off..g_off + self.gate_up_row_bytes],
                x,
            )?;
            let up = quant_dot_row_f32(
                self.ggml_type_gate_up,
                &self.gate_up_raw[u_off..u_off + self.gate_up_row_bytes],
                x,
            )?;
            hidden[j] = situ_activation_f32(gate, up, situ_beta, situ_linear_beta);
        }

        let dn_stride = self.n_embd * self.down_row_bytes;
        let dn_base = expert_id * dn_stride;
        for r in 0..self.n_embd {
            let r_off = dn_base + r * self.down_row_bytes;
            out[r] = quant_dot_row_f32(
                self.ggml_type_down,
                &self.down_raw[r_off..r_off + self.down_row_bytes],
                &hidden,
            )?;
        }
        Ok(())
    }

    pub fn eval_routed_moe(
        &self,
        selected: &[(usize, f32)],
        x: &[f32],
        situ_beta: f32,
        situ_linear_beta: f32,
        pool: Option<&PinnedWorkerPool>,
        out: &mut [f32],
    ) -> Result<(), String> {
        if x.len() != self.n_embd || out.len() != self.n_embd {
            return Err("routed MoE dimension mismatch".to_string());
        }
        let k = selected.len();
        if k == 0 {
            out.fill(0.0);
            return Ok(());
        }

        let mut per_expert_out = vec![vec![0.0f32; self.n_embd]; k];
        if let Some(p) = pool {
            if p.n_threads() > 1 && k > 1 {
                struct Ctx<'a> {
                    bank: &'a Inkling2ExpertBank,
                    selected: &'a [(usize, f32)],
                    x: &'a [f32],
                    situ_beta: f32,
                    situ_linear_beta: f32,
                    outs_ptr: usize,
                    errs_ptr: usize,
                }
                let mut errs: Vec<Option<String>> = vec![None; k];
                let ctx = Ctx {
                    bank: self,
                    selected,
                    x,
                    situ_beta,
                    situ_linear_beta,
                    outs_ptr: per_expert_out.as_mut_ptr() as usize,
                    errs_ptr: errs.as_mut_ptr() as usize,
                };
                fn work(c: &Ctx<'_>, idx: usize) {
                    // SAFETY: idx in 0..k indexes a disjoint element in per_expert_out and errs owned by caller for the duration of parallel_for.
                    let dst = unsafe { &mut *(c.outs_ptr as *mut Vec<f32>).add(idx) };
                    // SAFETY: idx in 0..k indexes a disjoint Option<String> slot in errs owned by caller for the duration of parallel_for.
                    let err_slot = unsafe { &mut *(c.errs_ptr as *mut Option<String>).add(idx) };
                    let (eid, _) = c.selected[idx];
                    if let Err(e) = c.bank.eval_single_expert(
                        eid,
                        c.x,
                        c.situ_beta,
                        c.situ_linear_beta,
                        dst,
                    ) {
                        *err_slot = Some(e);
                    }
                }
                p.parallel_for(k, &ctx, work);
                for err in errs.into_iter().flatten() {
                    return Err(err);
                }
            } else {
                for (i, &(eid, _)) in selected.iter().enumerate() {
                    self.eval_single_expert(
                        eid,
                        x,
                        situ_beta,
                        situ_linear_beta,
                        &mut per_expert_out[i],
                    )?;
                }
            }
        } else {
            for (i, &(eid, _)) in selected.iter().enumerate() {
                self.eval_single_expert(
                    eid,
                    x,
                    situ_beta,
                    situ_linear_beta,
                    &mut per_expert_out[i],
                )?;
            }
        }

        for r in 0..self.n_embd {
            let mut acc = 0.0f64;
            for (i, &(_, w)) in selected.iter().enumerate() {
                acc += (w as f64) * (per_expert_out[i][r] as f64);
            }
            out[r] = acc as f32;
        }
        Ok(())
    }
}
