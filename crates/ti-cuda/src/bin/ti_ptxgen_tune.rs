use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::process::Command;

use ti_cuda::{audit_ptxgen_source, load_ptxgen_recipe_module, CudaContext};
use ti_ptxgen::{
    dump_all_builtin_ptx, enumerate_recipes, EpilogueOp, KernelOpKind, KernelRecipe, QuantFormat,
    ShapeBucket, BLOCK_Q8_1_BYTES, TUNED_RECIPES,
};

const GDDR6_ROOFLINE_GBPS: f64 = 616.0;
const ORACLE_REL_L2_CAP: f64 = 1e-4;
const ORACLE_MAX_ABS_CAP: f64 = 1e-3;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32_signed(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
        (u * 2.0 - 1.0) * scale
    }
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return if mant != 0 {
            sign | 0x7e00
        } else {
            sign | 0x7c00
        };
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - half_exp);
        return sign | ((m + 1) >> 1) as u16;
    }
    let rounded = mant + 0x0000_0fff + ((mant >> 13) & 1);
    if (rounded & 0x0080_0000) != 0 {
        let ne = half_exp + 1;
        if ne >= 31 {
            sign | 0x7c00
        } else {
            sign | ((ne as u16) << 10)
        }
    } else {
        sign | ((half_exp as u16) << 10) | ((rounded >> 13) as u16)
    }
}

fn f16_bits_to_f64(h: u16) -> f64 {
    let sign = if (h & 0x8000) != 0 { -1.0f64 } else { 1.0f64 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            sign * 0.0
        } else {
            sign * (mant as f64) * 2.0f64.powi(-24)
        }
    } else if exp == 31 {
        if mant == 0 {
            sign * f64::INFINITY
        } else {
            f64::NAN
        }
    } else {
        sign * (1.0 + (mant as f64) / 1024.0) * 2.0f64.powi(exp - 15)
    }
}

fn quantize_q8_1_row(x: &[f32]) -> Result<Vec<u8>, String> {
    if x.len() % 32 != 0 {
        return Err(format!("q8_1 input len {} not multiple of 32", x.len()));
    }
    let nb = x.len() / 32;
    let mut out = vec![0u8; nb * BLOCK_Q8_1_BYTES];
    for b in 0..nb {
        let blk = &x[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in blk {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        let dst = &mut out[b * BLOCK_Q8_1_BYTES..(b + 1) * BLOCK_Q8_1_BYTES];
        let mut sum_q = 0i32;
        for j in 0..32 {
            let q = (blk[j] * inv_d).round().clamp(-127.0, 127.0) as i8;
            dst[8 + j] = q as u8;
            sum_q += q as i32;
        }
        let s = d * (sum_q as f32);
        dst[0..4].copy_from_slice(&d.to_le_bytes());
        dst[4..8].copy_from_slice(&s.to_le_bytes());
    }
    Ok(out)
}

fn dequant_q8_1_row_f64(raw: &[u8], k: usize) -> Vec<f64> {
    let nb = k / 32;
    let mut out = vec![0.0f64; k];
    for b in 0..nb {
        let src = &raw[b * BLOCK_Q8_1_BYTES..(b + 1) * BLOCK_Q8_1_BYTES];
        let d = f32::from_le_bytes([src[0], src[1], src[2], src[3]]) as f64;
        for j in 0..32 {
            let q = src[8 + j] as i8;
            out[b * 32 + j] = d * (q as f64);
        }
    }
    out
}

fn unpack_q4k_scale_min(j: usize, sc: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (sc[j] & 63, sc[j + 4] & 63)
    } else {
        (
            (sc[j + 4] & 0x0f) | ((sc[j - 4] >> 6) << 4),
            (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4),
        )
    }
}

fn build_synth_weights(
    quant: QuantFormat,
    n: usize,
    k: usize,
    seed: u64,
) -> Result<Vec<u8>, String> {
    let be = quant.block_elems();
    let bb = quant.block_bytes();
    if k % be != 0 {
        return Err(format!(
            "K={k} must be multiple of {} block_elems {be}",
            quant.name()
        ));
    }
    let nb = k / be;
    let mut rng = SplitMix64(seed);
    let mut out = vec![0u8; n * nb * bb];
    match quant {
        QuantFormat::Q8_0 => {
            for r in 0..n {
                for b in 0..nb {
                    let off = (r * nb + b) * 34;
                    let d = f32_to_f16_bits(rng.next_f32_signed(0.04).abs() + 0.002);
                    out[off..off + 2].copy_from_slice(&d.to_le_bytes());
                    for j in 0..32 {
                        let q = ((rng.next_u64() % 251) as i32 - 125) as i8;
                        out[off + 2 + j] = q as u8;
                    }
                }
            }
        }
        QuantFormat::Q4K => {
            for r in 0..n {
                for b in 0..nb {
                    let off = (r * nb + b) * 144;
                    let d = f32_to_f16_bits(rng.next_f32_signed(0.015).abs() + 0.001);
                    let dm = f32_to_f16_bits(rng.next_f32_signed(0.012).abs() + 0.001);
                    out[off..off + 2].copy_from_slice(&d.to_le_bytes());
                    out[off + 2..off + 4].copy_from_slice(&dm.to_le_bytes());
                    for j in 0..12 {
                        out[off + 4 + j] = (rng.next_u64() & 0x3f) as u8;
                    }
                    for j in 0..128 {
                        out[off + 16 + j] = (rng.next_u64() & 0xff) as u8;
                    }
                }
            }
        }
        QuantFormat::Q5K => {
            for r in 0..n {
                for b in 0..nb {
                    let off = (r * nb + b) * 176;
                    let d = f32_to_f16_bits(rng.next_f32_signed(0.012).abs() + 0.001);
                    let dm = f32_to_f16_bits(rng.next_f32_signed(0.010).abs() + 0.001);
                    out[off..off + 2].copy_from_slice(&d.to_le_bytes());
                    out[off + 2..off + 4].copy_from_slice(&dm.to_le_bytes());
                    for j in 0..12 {
                        out[off + 4 + j] = (rng.next_u64() & 0x3f) as u8;
                    }
                    for j in 0..32 {
                        out[off + 16 + j] = (rng.next_u64() & 0xff) as u8;
                    }
                    for j in 0..128 {
                        out[off + 48 + j] = (rng.next_u64() & 0xff) as u8;
                    }
                }
            }
        }
        QuantFormat::Q6K => {
            for r in 0..n {
                for b in 0..nb {
                    let off = (r * nb + b) * 210;
                    for j in 0..128 {
                        out[off + j] = (rng.next_u64() & 0xff) as u8;
                    }
                    for j in 0..64 {
                        out[off + 128 + j] = (rng.next_u64() & 0xff) as u8;
                    }
                    for j in 0..16 {
                        let s = ((rng.next_u64() % 31) as i32 - 15) as i8;
                        out[off + 192 + j] = s as u8;
                    }
                    let d = f32_to_f16_bits(rng.next_f32_signed(0.01).abs() + 0.001);
                    out[off + 208..off + 210].copy_from_slice(&d.to_le_bytes());
                }
            }
        }
        other => {
            return Err(format!(
                "unsupported --tune-tiberius quant format: {}",
                other.name()
            ));
        }
    }
    Ok(out)
}

fn oracle_gemv_f64(
    quant: QuantFormat,
    w: &[u8],
    x_q8: &[u8],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f64>, String> {
    let be = quant.block_elems();
    let nb = k / be;
    let x_row_bytes = (k / 32) * BLOCK_Q8_1_BYTES;
    let mut x_rows = Vec::with_capacity(m);
    for mi in 0..m {
        x_rows.push(dequant_q8_1_row_f64(
            &x_q8[mi * x_row_bytes..(mi + 1) * x_row_bytes],
            k,
        ));
    }
    let mut out = vec![0.0f64; m * n];
    let mut w_row = vec![0.0f64; k];
    for r in 0..n {
        match quant {
            QuantFormat::Q8_0 => {
                for b in 0..nb {
                    let src = &w[(r * nb + b) * 34..(r * nb + b + 1) * 34];
                    let d = f16_bits_to_f64(u16::from_le_bytes([src[0], src[1]]));
                    for j in 0..32 {
                        w_row[b * 32 + j] = d * ((src[2 + j] as i8) as f64);
                    }
                }
            }
            QuantFormat::Q4K => {
                for b in 0..nb {
                    let src = &w[(r * nb + b) * 144..(r * nb + b + 1) * 144];
                    let d = f16_bits_to_f64(u16::from_le_bytes([src[0], src[1]]));
                    let dm = f16_bits_to_f64(u16::from_le_bytes([src[2], src[3]]));
                    let mut sc = [0u8; 12];
                    sc.copy_from_slice(&src[4..16]);
                    let qs = &src[16..144];
                    let mut is = 0usize;
                    for chunk in 0..4 {
                        let (s0, m0) = unpack_q4k_scale_min(is, &sc);
                        let (s1, m1) = unpack_q4k_scale_min(is + 1, &sc);
                        let d1 = d * (s0 as f64);
                        let min1 = dm * (m0 as f64);
                        let d2 = d * (s1 as f64);
                        let min2 = dm * (m1 as f64);
                        let qbase = chunk * 32;
                        let out_base = b * 256 + chunk * 64;
                        for l in 0..32 {
                            let byte = qs[qbase + l];
                            w_row[out_base + l] = d1 * ((byte & 0x0f) as f64) - min1;
                            w_row[out_base + 32 + l] = d2 * ((byte >> 4) as f64) - min2;
                        }
                        is += 2;
                    }
                }
            }
            QuantFormat::Q5K => {
                for b in 0..nb {
                    let src = &w[(r * nb + b) * 176..(r * nb + b + 1) * 176];
                    let d = f16_bits_to_f64(u16::from_le_bytes([src[0], src[1]]));
                    let dm = f16_bits_to_f64(u16::from_le_bytes([src[2], src[3]]));
                    let mut sc = [0u8; 12];
                    sc.copy_from_slice(&src[4..16]);
                    let qh = &src[16..48];
                    let qs = &src[48..176];
                    let mut is = 0usize;
                    let mut u1 = 1u8;
                    let mut u2 = 2u8;
                    for chunk in 0..4 {
                        let (s0, m0) = unpack_q4k_scale_min(is, &sc);
                        let (s1, m1) = unpack_q4k_scale_min(is + 1, &sc);
                        let d1 = d * (s0 as f64);
                        let min1 = dm * (m0 as f64);
                        let d2 = d * (s1 as f64);
                        let min2 = dm * (m1 as f64);
                        let qbase = chunk * 32;
                        let out_base = b * 256 + chunk * 64;
                        for l in 0..32 {
                            let byte = qs[qbase + l];
                            let hb = qh[l];
                            let q0 = (byte & 0x0f) + if (hb & u1) != 0 { 16 } else { 0 };
                            let q1 = (byte >> 4) + if (hb & u2) != 0 { 16 } else { 0 };
                            w_row[out_base + l] = d1 * (q0 as f64) - min1;
                            w_row[out_base + 32 + l] = d2 * (q1 as f64) - min2;
                        }
                        is += 2;
                        u1 <<= 2;
                        u2 <<= 2;
                    }
                }
            }
            QuantFormat::Q6K => {
                for b in 0..nb {
                    let src = &w[(r * nb + b) * 210..(r * nb + b + 1) * 210];
                    let ql = &src[0..128];
                    let qh = &src[128..192];
                    let sc = &src[192..208];
                    let d = f16_bits_to_f64(u16::from_le_bytes([src[208], src[209]]));
                    for half in 0..2 {
                        let ql_b = half * 64;
                        let qh_b = half * 32;
                        let sc_b = half * 8;
                        let out_b = b * 256 + half * 128;
                        for l in 0..32 {
                            let is = l / 16;
                            let q1 = ((ql[ql_b + l] & 0x0f) | ((qh[qh_b + l] & 3) << 4)) as i32 - 32;
                            let q2 = ((ql[ql_b + l + 32] & 0x0f) | (((qh[qh_b + l] >> 2) & 3) << 4)) as i32 - 32;
                            let q3 = ((ql[ql_b + l] >> 4) | (((qh[qh_b + l] >> 4) & 3) << 4)) as i32 - 32;
                            let q4 = ((ql[ql_b + l + 32] >> 4) | (((qh[qh_b + l] >> 6) & 3) << 4)) as i32 - 32;
                            w_row[out_b + l] = d * ((sc[sc_b + is] as i8) as f64) * (q1 as f64);
                            w_row[out_b + l + 32] = d * ((sc[sc_b + is + 2] as i8) as f64) * (q2 as f64);
                            w_row[out_b + l + 64] = d * ((sc[sc_b + is + 4] as i8) as f64) * (q3 as f64);
                            w_row[out_b + l + 96] = d * ((sc[sc_b + is + 6] as i8) as f64) * (q4 as f64);
                        }
                    }
                }
            }
            _ => return Err(format!("unsupported oracle quant {}", quant.name())),
        }
        for mi in 0..m {
            let mut acc = 0.0f64;
            let xr = &x_rows[mi];
            for col in 0..k {
                acc += w_row[col] * xr[col];
            }
            out[mi * n + r] = acc;
        }
    }
    Ok(out)
}

fn query_nvml_power_temp() -> (f64, f64) {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=power.draw,temperature.gpu",
            "--format=csv,noheader,nounits",
        ])
        .output();
    let Ok(out) = out else {
        return (0.0, 0.0);
    };
    if !out.status.success() {
        return (0.0, 0.0);
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let Some(first) = text.lines().next() else {
        return (0.0, 0.0);
    };
    let mut parts = first.split(',');
    let w = parts
        .next()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .unwrap_or(0.0);
    let t = parts
        .next()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .unwrap_or(0.0);
    (w, t)
}

fn parse_quant(raw: &str) -> Result<QuantFormat, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "q4k" | "q4_k" => Ok(QuantFormat::Q4K),
        "q5k" | "q5_k" => Ok(QuantFormat::Q5K),
        "q6k" | "q6_k" => Ok(QuantFormat::Q6K),
        "q8_0" | "q80" => Ok(QuantFormat::Q8_0),
        other => Err(format!(
            "unsupported --quant '{other}' (expected q4k|q5k|q6k|q8_0)"
        )),
    }
}

fn parse_shape_bucket(n: usize) -> ShapeBucket {
    if n <= 1024 {
        ShapeBucket::SmallN
    } else if n <= 6144 {
        ShapeBucket::MediumD
    } else {
        ShapeBucket::LargeFfn
    }
}

fn dump_ptx_dir(out_dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("create {}: {e}", out_dir.display()))?;
    let modules = dump_all_builtin_ptx().map_err(|e| format!("dump_all_builtin_ptx: {e:?}"))?;
    if modules.is_empty() {
        return Err("dump_all_builtin_ptx returned 0 modules".to_string());
    }
    let mut total_bytes = 0usize;
    for (stem, ptx_src) in &modules {
        audit_ptxgen_source(stem, ptx_src)?;
        let out_path = out_dir.join(format!("{stem}.ptx"));
        std::fs::write(&out_path, ptx_src)
            .map_err(|e| format!("write {}: {e}", out_path.display()))?;
        total_bytes = total_bytes.saturating_add(ptx_src.len());
        println!("  dumped {} ({} B)", out_path.display(), ptx_src.len());
    }
    println!(
        "ti-ptxgen-tune: dumped {} PTX modules ({} B total) into {}",
        modules.len(),
        total_bytes,
        out_dir.display()
    );
    Ok(())
}

fn list_recipes() {
    println!("Built-in TUNED_RECIPES ({} entries):", TUNED_RECIPES.len());
    for tr in TUNED_RECIPES {
        println!(
            "  op={:?} quant={} shape={:?} regime={:?} warps={} rpw={} m={} uk={} st={} vw={} min_cta={} ur={} compact={} est_R={} est_UR={}",
            tr.op,
            tr.quant.name(),
            tr.shape,
            tr.regime,
            tr.recipe.warps_per_cta,
            tr.recipe.rows_per_warp,
            tr.recipe.m_tile,
            tr.recipe.unroll_k,
            tr.recipe.prefetch_stages,
            tr.recipe.vec_width,
            tr.recipe.min_ctas_per_sm,
            tr.recipe.ur_hoist,
            tr.recipe.compact_icache,
            tr.expected_r_used,
            tr.expected_ur_used,
        );
    }
    for quant in [
        QuantFormat::Q4K,
        QuantFormat::Q5K,
        QuantFormat::Q6K,
        QuantFormat::Q8_0,
    ] {
        for shape in [
            ShapeBucket::SmallN,
            ShapeBucket::MediumD,
            ShapeBucket::LargeFfn,
        ] {
            let cands = enumerate_recipes(KernelOpKind::Gemv, quant, shape);
            println!(
                "  search_space Gemv/{}/{:?}: {} valid recipes",
                quant.name(),
                shape,
                cands.len()
            );
        }
    }
}

struct TuneResult {
    recipe: KernelRecipe,
    kernel_name: String,
    us: f64,
    eff_gbps: f64,
    pct_roofline: f64,
    watts: f64,
    uj_per_call: f64,
    temp_c: f64,
    rel_l2: f64,
    max_abs: f64,
    ok: bool,
}

#[allow(clippy::too_many_arguments)]
fn tune_tiberius(
    quant: QuantFormat,
    n: usize,
    k: usize,
    warmup: usize,
    iters: usize,
    max_power_w: f64,
    max_temp_c: f64,
    limit: usize,
    out_json: Option<&Path>,
) -> Result<(), String> {
    let ctx = CudaContext::new(0)?;
    let info = ctx.device_info(0)?;
    println!(
        "ti-ptxgen-tune: device={} sm_{}{} SMs={} quant={} N={} K={} warmup={} iters={}",
        info.name, info.cc_major, info.cc_minor, info.sms, quant.name(), n, k, warmup, iters
    );

    let shape = parse_shape_bucket(n);
    let mut recipes = enumerate_recipes(KernelOpKind::Gemv, quant, shape);
    if recipes.is_empty() {
        return Err(format!(
            "no valid recipes for Gemv/{}/{:?}",
            quant.name(),
            shape
        ));
    }
    if limit > 0 && recipes.len() > limit {
        recipes.truncate(limit);
    }

    let h_w = build_synth_weights(quant, n, k, 0xA120_0001)?;
    let mut rng_x = SplitMix64(0xA120_0002);
    let max_m = recipes
        .iter()
        .map(|r| r.m_tile as usize)
        .max()
        .unwrap_or(1)
        .max(1);
    let mut h_x_f32 = vec![0.0f32; max_m * k];
    for v in &mut h_x_f32 {
        *v = rng_x.next_f32_signed(0.75);
    }
    let x_row_bytes = (k / 32) * BLOCK_Q8_1_BYTES;
    let mut h_x_q8 = Vec::with_capacity(max_m * x_row_bytes);
    for mi in 0..max_m {
        let row_q8 = quantize_q8_1_row(&h_x_f32[mi * k..(mi + 1) * k])?;
        h_x_q8.extend_from_slice(&row_q8);
    }
    let oracle_all = oracle_gemv_f64(quant, &h_w, &h_x_q8, max_m, n, k)?;

    let stream = ctx.new_stream()?;
    let ev0 = ctx.new_event()?;
    let ev1 = ctx.new_event()?;
    let d_w = ctx.alloc_bytes(h_w.len())?;
    let d_x = ctx.alloc_bytes(h_x_q8.len())?;
    let d_y = ctx.alloc_bytes(max_m * n * 4)?;
    d_w.upload_async(&h_w, &stream)?;
    d_x.upload_async(&h_x_q8, &stream)?;
    stream.synchronize()?;

    let mut results: Vec<TuneResult> = Vec::with_capacity(recipes.len());
    for recipe in recipes {
        let (module, _ptx_src, loaded) =
            load_ptxgen_recipe_module(&ctx, KernelOpKind::Gemv, quant, recipe, EpilogueOp::StoreF32)?;
        let Some(kmeta) = module.kernels.first() else {
            return Err("emitted recipe module contains 0 kernels".to_string());
        };
        let kname = kmeta.name.clone();
        let func = loaded.function(&kname)?;
        let m_run = (recipe.m_tile as usize).max(1);
        let threads = (recipe.warps_per_cta as u32) * 32;
        let rows_per_cta = (recipe.warps_per_cta as usize) * (recipe.rows_per_warp as usize);
        let grid_x = ((n + rows_per_cta - 1) / rows_per_cta).max(1) as u32;
        let tile_m = (recipe.m_tile as usize).max(1);
        let grid_y = ((m_run + tile_m - 1) / tile_m).max(1) as u32;

        let mut d_w_p = d_w.as_device_ptr();
        let mut d_x_p = d_x.as_device_ptr();
        let mut d_y_p = d_y.as_device_ptr();
        let mut m_i = m_run as i32;
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let has_m_param = kmeta.params.len() == 6;

        let launch_once = |params_5: &mut [*mut c_void; 5],
                           params_6: &mut [*mut c_void; 6]|
         -> Result<(), String> {
            if has_m_param {
                // SAFETY: params_6 match 6-arg GEMV PTX ABI and device buffers stay live through sync.
                unsafe {
                    func.launch((grid_x, grid_y, 1), (threads, 1, 1), 0, &stream, params_6)
                }
            } else {
                // SAFETY: params_5 match 5-arg M1 GEMV PTX ABI and device buffers stay live through sync.
                unsafe {
                    func.launch((grid_x, 1, 1), (threads, 1, 1), 0, &stream, params_5)
                }
            }
        };

        let mut params_5: [*mut c_void; 5] = [
            &mut d_w_p as *mut _ as *mut c_void,
            &mut d_x_p as *mut _ as *mut c_void,
            &mut d_y_p as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
        ];
        let mut params_6: [*mut c_void; 6] = [
            &mut d_w_p as *mut _ as *mut c_void,
            &mut d_x_p as *mut _ as *mut c_void,
            &mut d_y_p as *mut _ as *mut c_void,
            &mut m_i as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
        ];

        launch_once(&mut params_5, &mut params_6)?;
        let mut got = vec![0.0f32; m_run * n];
        d_y.download_async(&mut got, &stream)?;
        stream.synchronize()?;

        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        let mut max_abs = 0.0f64;
        let mut finite_ok = true;
        for idx in 0..(m_run * n) {
            let g = got[idx] as f64;
            if !g.is_finite() {
                finite_ok = false;
                break;
            }
            let r = oracle_all[idx];
            let d = (g - r).abs();
            err_sq += d * d;
            ref_sq += r * r;
            if d > max_abs {
                max_abs = d;
            }
        }
        let rel_l2 = if finite_ok {
            (err_sq / ref_sq.max(1e-24)).sqrt()
        } else {
            f64::INFINITY
        };
        let oracle_ok = finite_ok && rel_l2 <= ORACLE_REL_L2_CAP && max_abs <= ORACLE_MAX_ABS_CAP;

        for _ in 0..warmup {
            launch_once(&mut params_5, &mut params_6)?;
        }
        ev0.record(&stream)?;
        for _ in 0..iters {
            launch_once(&mut params_5, &mut params_6)?;
        }
        ev1.record(&stream)?;
        stream.synchronize()?;
        let elapsed_ms = ev1.elapsed_ms_since(&ev0)? as f64;
        let us = (elapsed_ms * 1000.0) / (iters.max(1) as f64);
        let total_bytes = (h_w.len() + m_run * x_row_bytes + m_run * n * 4) as f64;
        let eff_gbps = if us > 0.0 {
            total_bytes / (us * 1000.0)
        } else {
            0.0
        };
        let pct_roofline = 100.0 * eff_gbps / GDDR6_ROOFLINE_GBPS;
        let (watts, temp_c) = query_nvml_power_temp();
        let uj_per_call = watts * us;
        let thermal_ok = (watts <= max_power_w || watts == 0.0) && (temp_c < max_temp_c || temp_c == 0.0);
        let ok = oracle_ok && thermal_ok;

        println!(
            "  {kname} w={} rpw={} m={} uk={} st={} vw={} cta={} ur={} | us={:.2} gbps={:.1} ({:.1}%) W={:.1} T={:.0}C rel_l2={:.2e} ok={}",
            recipe.warps_per_cta,
            recipe.rows_per_warp,
            recipe.m_tile,
            recipe.unroll_k,
            recipe.prefetch_stages,
            recipe.vec_width,
            recipe.min_ctas_per_sm,
            recipe.ur_hoist,
            us,
            eff_gbps,
            pct_roofline,
            watts,
            temp_c,
            rel_l2,
            ok,
        );
        results.push(TuneResult {
            recipe,
            kernel_name: kname,
            us,
            eff_gbps,
            pct_roofline,
            watts,
            uj_per_call,
            temp_c,
            rel_l2,
            max_abs,
            ok,
        });
    }

    if let Some(best) = results
        .iter()
        .filter(|r| r.ok)
        .min_by(|a, b| a.us.total_cmp(&b.us))
    {
        println!(
            "WINNER: {} us={:.2} eff_gbps={:.1} ({:.1}% of 616 GB/s) W={:.1} uJ={:.1} rel_l2={:.2e}",
            best.kernel_name,
            best.us,
            best.eff_gbps,
            best.pct_roofline,
            best.watts,
            best.uj_per_call,
            best.rel_l2
        );
    } else {
        return Err("no candidate passed numerical oracle & thermal caps".to_string());
    }

    if let Some(path) = out_json {
        let mut json = String::from("[\n");
        for (idx, r) in results.iter().enumerate() {
            if idx > 0 {
                json.push_str(",\n");
            }
            json.push_str(&format!(
                "  {{\"kernel\":\"{}\",\"warps\":{},\"rows_per_warp\":{},\"m_tile\":{},\"unroll_k\":{},\"prefetch_stages\":{},\"vec_width\":{},\"min_ctas_per_sm\":{},\"ur_hoist\":{},\"us\":{:.4},\"eff_gbps\":{:.3},\"pct_616_roofline\":{:.2},\"watts\":{:.2},\"uj_per_call\":{:.3},\"temp_c\":{:.1},\"rel_l2\":{:.6e},\"max_abs\":{:.6e},\"ok\":{}}}",
                r.kernel_name,
                r.recipe.warps_per_cta,
                r.recipe.rows_per_warp,
                r.recipe.m_tile,
                r.recipe.unroll_k,
                r.recipe.prefetch_stages,
                r.recipe.vec_width,
                r.recipe.min_ctas_per_sm,
                r.recipe.ur_hoist,
                r.us,
                r.eff_gbps,
                r.pct_roofline,
                r.watts,
                r.uj_per_call,
                r.temp_c,
                r.rel_l2,
                r.max_abs,
                r.ok
            ));
        }
        json.push_str("\n]\n");
        std::fs::write(path, json).map_err(|e| format!("write {}: {e}", path.display()))?;
        println!("ti-ptxgen-tune: wrote {}", path.display());
    }
    Ok(())
}

fn req_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn print_help() {
    println!(
        "ti-ptxgen-tune — Offline PTX dumper and live tiberius sm_75 superoptimizer\n\
         \n\
         USAGE:\n\
           ti-ptxgen-tune --dump-ptx <DIR>\n\
           ti-ptxgen-tune --list-recipes\n\
           ti-ptxgen-tune --tune-tiberius [--quant q4k|q5k|q6k|q8_0] [--n 4096] [--k 6656] [--warmup 50] [--iters 200] [--limit 16] [--out-json PATH]\n"
    );
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() <= 1 {
        print_help();
        return Ok(());
    }
    let mut dump_dir: Option<PathBuf> = None;
    let mut do_list = false;
    let mut do_tune = false;
    let mut quant = QuantFormat::Q4K;
    let mut n = 4096usize;
    let mut k = 6656usize;
    let mut warmup = 50usize;
    let mut iters = 200usize;
    let mut max_power_w = 250.0f64;
    let mut max_temp_c = 78.0f64;
    let mut limit = 16usize;
    let mut out_json: Option<PathBuf> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--dump-ptx" => {
                dump_dir = Some(PathBuf::from(req_arg(&args, &mut i, "--dump-ptx")?));
            }
            "--list-recipes" => {
                do_list = true;
            }
            "--tune-tiberius" => {
                do_tune = true;
            }
            "--quant" => {
                quant = parse_quant(req_arg(&args, &mut i, "--quant")?)?;
            }
            "--n" => {
                n = req_arg(&args, &mut i, "--n")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --n".to_string())?;
            }
            "--k" => {
                k = req_arg(&args, &mut i, "--k")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --k".to_string())?;
            }
            "--warmup" => {
                warmup = req_arg(&args, &mut i, "--warmup")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --warmup".to_string())?;
            }
            "--iters" => {
                iters = req_arg(&args, &mut i, "--iters")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --iters".to_string())?;
            }
            "--limit" => {
                limit = req_arg(&args, &mut i, "--limit")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --limit".to_string())?;
            }
            "--max-power-w" => {
                max_power_w = req_arg(&args, &mut i, "--max-power-w")?
                    .parse::<f64>()
                    .map_err(|_| "invalid --max-power-w".to_string())?;
            }
            "--max-temp-c" => {
                max_temp_c = req_arg(&args, &mut i, "--max-temp-c")?
                    .parse::<f64>()
                    .map_err(|_| "invalid --max-temp-c".to_string())?;
            }
            "--out-json" => {
                out_json = Some(PathBuf::from(req_arg(&args, &mut i, "--out-json")?));
            }
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            other => {
                return Err(format!("unknown argument: {other}"));
            }
        }
        i += 1;
    }

    if let Some(dir) = dump_dir {
        dump_ptx_dir(&dir)?;
    }
    if do_list {
        list_recipes();
    }
    if do_tune {
        tune_tiberius(
            quant,
            n,
            k,
            warmup,
            iters,
            max_power_w,
            max_temp_c,
            limit,
            out_json.as_deref(),
        )?;
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("ti-ptxgen-tune error: {e}");
        std::process::exit(1);
    }
}
