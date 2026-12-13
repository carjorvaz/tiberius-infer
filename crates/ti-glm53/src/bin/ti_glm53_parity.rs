use std::path::{Path, PathBuf};
use std::process::ExitCode;

use ti_format::gguf::GgufModel;
use ti_format::json::{parse_json, JVal};
use ti_glm53::config::{
    Glm53Arch, Glm53Config, Glm53RuntimeConfig, Glm53TensorMap, Glm53Track,
    GLM53_744B_ROPE_THETA, GLM53_DEFAULT_LN_EPS, GLM53_DEFAULT_RMS_EPS,
    GLM53_DEFAULT_ROUTED_SCALE, GLM53_FLASH_KDA_GATE_LOWER_BOUND,
};
use ti_glm53::exl3_cpu::{
    apply_fwht128_svh, apply_suh_fwht128, exl3_cpu_isa_label, exl3_trellis_matmul_raw,
    exl3_trellis_matmul_raw_scalar, exl3_trellis_matmul_swizzled, exl3_trellis_matvec_raw_scalar,
    fp8_e4m3_block128_matvec, fp8_e4m3_block128_matvec_scalar, int8_g64_matvec,
    int8_g64_matvec_scalar, mxfp8_matvec, mxfp8_matvec_scalar,
};
use ti_glm53::exl3_loader::TrellisCodebook;
use ti_glm53::exl3_math::{
    decode_trellis_tile_f16_bits, f32_to_f16_rne, swizzle_trellis_tiles_8band, trellis_tile_bytes,
    EXL3_TILE_ELEMS,
};
use ti_glm53::gpu_runtime::{
    Glm53CudaKernels, Glm53GpuConfig, Glm53GpuRuntime, Glm53ModelSource, ImcScheduleConfig,
    ImcScheduler, ProMoEPrefetcher,
};
use ti_glm53::kda::{kda_compute_log_decay, kda_step_layer, KdaLayerState, KdaLayerWeights};
use ti_glm53::mhc::mhc_sinkhorn;
use ti_glm53::mla_dsa::KpoolIndexerCache;
use ti_glm53::quants::{apply_rope_interleaved_heads_f32, swiglu_clamp_scalar_f32};
use ti_glm53::repack_r4::R4Matrix;
use ti_glm53::runtime::{verify_glm53_sm75_kernels, Glm53CpuModel, Glm53CpuState};
use ti_kv::SeqKvState;
use ti_moe::dax_throttle::{DaxStepDecision, DaxThrottleMode};

struct CliArgs {
    gguf: Option<PathBuf>,
    exlr8: Option<PathBuf>,
    exl3: Option<PathBuf>,
    model_dir: Option<PathBuf>,
    extra_shard_dirs: Vec<PathBuf>,
    ref_json: Option<PathBuf>,
    use_gpu: bool,
    check_determinism: bool,
    kernel_self_test: bool,
    cpu_self_test: bool,
    device_id: i32,
}

fn print_usage() {
    println!("Usage: ti-glm53-parity [OPTIONS]");
    println!("  --gguf <path>             Inspect and run parity smoke on a GLM-5.3 GGUF");
    println!("  --exlr8 <manifest>        Inspect and run parity on an EXLR8 JSON/safetensors manifest");
    println!("  --exl3 <dir>              Inspect and run parity on an EXL3 safetensors directory");
    println!("  --model-dir <dir>         Override model directory for --exlr8");
    println!("  --extra-shard-dir <dir>   Additional shard directory (repeatable)");
    println!("  --ref-json <path>         Compare logits against a JSON reference oracle");
    println!("  --gpu                     Use live CUDA runtime instead of CPU fallback");
    println!("  --check-determinism       Verify bit-exact repeatability across 2 runs");
    println!("  --kernel-self-test        Run live sm_75 CUDA kernel parity self-test");
    println!("  --cpu-self-test           Run offline CPU KDA/mHC/kpool/EXL3/EXLR8 self-test");
    println!("  --device <id>             CUDA device ordinal (default: 0)");
    println!("  -h, --help                Show this help");
}

fn parse_args() -> Result<Option<CliArgs>, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut out = CliArgs {
        gguf: None,
        exlr8: None,
        exl3: None,
        model_dir: None,
        extra_shard_dirs: Vec::new(),
        ref_json: None,
        use_gpu: false,
        check_determinism: false,
        kernel_self_test: false,
        cpu_self_test: false,
        device_id: 0,
    };
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(None);
            }
            "--gguf" => {
                let v = args.get(i + 1).ok_or("--gguf requires a path")?;
                out.gguf = Some(PathBuf::from(v));
                i += 2;
            }
            "--exlr8" => {
                let v = args.get(i + 1).ok_or("--exlr8 requires a manifest path")?;
                out.exlr8 = Some(PathBuf::from(v));
                i += 2;
            }
            "--exl3" => {
                let v = args.get(i + 1).ok_or("--exl3 requires a model dir")?;
                out.exl3 = Some(PathBuf::from(v));
                i += 2;
            }
            "--model-dir" => {
                let v = args.get(i + 1).ok_or("--model-dir requires a directory")?;
                out.model_dir = Some(PathBuf::from(v));
                i += 2;
            }
            "--extra-shard-dir" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--extra-shard-dir requires a directory")?;
                out.extra_shard_dirs.push(PathBuf::from(v));
                i += 2;
            }
            "--ref-json" => {
                let v = args.get(i + 1).ok_or("--ref-json requires a file path")?;
                out.ref_json = Some(PathBuf::from(v));
                i += 2;
            }
            "--gpu" => {
                out.use_gpu = true;
                i += 1;
            }
            "--check-determinism" => {
                out.check_determinism = true;
                i += 1;
            }
            "--kernel-self-test" => {
                out.kernel_self_test = true;
                i += 1;
            }
            "--cpu-self-test" => {
                out.cpu_self_test = true;
                i += 1;
            }
            "--device" => {
                let v = args.get(i + 1).ok_or("--device requires an integer")?;
                out.device_id = v
                    .parse::<i32>()
                    .map_err(|e| format!("invalid --device {v:?}: {e}"))?;
                i += 2;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(Some(out))
}

fn rel_l2_f32(a: &[f32], b: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x as f64) - (y as f64);
        num += d * d;
        den += (y as f64) * (y as f64);
    }
    if den == 0.0 {
        num.sqrt()
    } else {
        (num / den).sqrt()
    }
}

fn synthetic_trellis_bytes(k: usize, n: usize, bits: u8, salt: usize) -> Result<Vec<u8>, String> {
    let tb = trellis_tile_bytes(bits)?;
    let total = (k / 16) * (n / 16) * tb;
    let mut out = vec![0u8; total];
    for (j, dst) in out.iter_mut().enumerate() {
        *dst = ((37usize.wrapping_mul(j).wrapping_add(11 + salt * 13)) & 0xff) as u8;
    }
    Ok(out)
}

fn tiny_kernel_test_config() -> Glm53Config {
    Glm53Config {
        arch: Glm53Arch::GlmDsa,
        n_layer: 2,
        n_layer_nextn: 0,
        n_embd: 128,
        vocab_size: 256,
        context_length: 1024,
        n_head: 4,
        n_head_kv_per_layer: vec![4, 4],
        q_lora_rank: 64,
        kv_lora_rank: 64,
        qk_nope_head_dim: 32,
        qk_rope_head_dim: 16,
        v_head_dim: 32,
        rms_eps: GLM53_DEFAULT_RMS_EPS,
        ln_eps: GLM53_DEFAULT_LN_EPS,
        rope_freq_base: GLM53_744B_ROPE_THETA,
        kda_head_dim: 0,
        ssm_conv_kernel: 0,
        kda_gate_lower_bound: 0.0,
        indexer_n_head: 4,
        indexer_head_dim: 32,
        indexer_top_k: 64,
        indexer_kpool: 0,
        indexer_kpool_select_tail: false,
        indexer_is_full: vec![true, false],
        hc_mult: 1,
        hc_sinkhorn_iters: 0,
        hc_eps: 1e-6,
        first_k_dense_replace: 1,
        dense_intermediate_size: 256,
        n_expert: 8,
        n_expert_used: 2,
        n_expert_shared: 1,
        n_ff_exp: 128,
        routed_scaling_factor: GLM53_DEFAULT_ROUTED_SCALE,
        norm_topk_prob: true,
        swiglu_clamp_exp: vec![0.0, 0.0],
        swiglu_clamp_shexp: vec![0.0, 0.0],
        tokenizer_pre: "glm4".to_string(),
    }
}

struct Exl3KernelSelfTestReport {
    m1_max_rel_l2: f64,
    batch_max_rel_l2: f64,
    recon_exact_codebooks: usize,
    fwht_rel_l2: f64,
    fp8_rel_l2: f64,
    int8_rel_l2: f64,
    mxfp8_rel_l2: f64,
}

fn verify_glm53_exl3_sm75_kernels(device_id: i32) -> Result<Exl3KernelSelfTestReport, String> {
    let cfg = tiny_kernel_test_config();
    let mut kernels = Glm53CudaKernels::new(device_id, &cfg, 4, 256, 4, 256 * 1024)?;
    let ctx = kernels.context();
    let stream = kernels.compute_stream();

    let k = 128usize;
    let n = 128usize;
    let x_host: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.17 + 0.3).sin() * 0.5).collect();
    let d_x = ctx.alloc_bytes(k * 4)?;
    let d_y = ctx.alloc_bytes(n * 4)?;
    d_x.upload_async(&x_host, stream)?;

    let cases: [(u8, TrellisCodebook); 10] = [
        (2, TrellisCodebook::Mul1E4m3),
        (3, TrellisCodebook::Mul1F16),
        (4, TrellisCodebook::Mul1F16Exact),
        (2, TrellisCodebook::Mcg),
        (3, TrellisCodebook::McgE4m3),
        (4, TrellisCodebook::ThreeInst),
        (2, TrellisCodebook::Pmul1x),
        (3, TrellisCodebook::Pmul1xF16),
        (4, TrellisCodebook::PmcgX),
        (6, TrellisCodebook::PmcgXF16),
    ];

    let max_t_bytes = (k / 16) * (n / 16) * trellis_tile_bytes(6)?;
    let d_trellis = ctx.alloc_bytes(max_t_bytes)?;

    let mut m1_max_rel_l2 = 0.0f64;
    for (ci, &(bits, cb)) in cases.iter().enumerate() {
        let trellis = synthetic_trellis_bytes(k, n, bits, ci)?;
        let mut ref_y = vec![0.0f32; n];
        exl3_trellis_matvec_raw_scalar(&trellis, k, n, bits, cb, &x_host, &mut ref_y)?;
        let _ = kernels.stage_h2d_async(&trellis, &d_trellis, 0)?;
        kernels.launch_exl3_mul1_gemv_m1(
            d_trellis.as_device_ptr(),
            d_x.as_device_ptr(),
            d_y.as_device_ptr(),
            k,
            n,
            bits,
            cb,
        )?;
        let mut gpu_y = vec![0.0f32; n];
        d_y.download_async(&mut gpu_y, kernels.compute_stream())?;
        kernels.sync_all()?;
        let err = rel_l2_f32(&gpu_y, &ref_y);
        if !err.is_finite() || err > 1e-4 {
            return Err(format!(
                "k_exl3_mul1_gemv_m1 bits={bits} cb={cb:?} rel_l2={err:.3e} > 1e-4"
            ));
        }
        m1_max_rel_l2 = m1_max_rel_l2.max(err);
    }

    let mut batch_max_rel_l2 = 0.0f64;
    let d_xb = kernels.context().alloc_bytes(4 * k * 4)?;
    let d_yb = kernels.context().alloc_bytes(4 * n * 4)?;
    for &(bits, cb) in &[(3u8, TrellisCodebook::Mul1E4m3), (3u8, TrellisCodebook::Pmul1x)] {
        let trellis = synthetic_trellis_bytes(k, n, bits, 19)?;
        let _ = kernels.stage_h2d_async(&trellis, &d_trellis, 0)?;
        for m_batch in [1usize, 2, 4] {
            let mut xb_flat = vec![0.0f32; m_batch * k];
            for m in 0..m_batch {
                for j in 0..k {
                    xb_flat[m * k + j] = (((m * k + j) as f32) * 0.13 + (m as f32) * 0.7).cos();
                }
            }
            d_xb.upload_async(&xb_flat, kernels.compute_stream())?;
            let x_slices: Vec<&[f32]> = (0..m_batch).map(|m| &xb_flat[m * k..(m + 1) * k]).collect();
            let mut ref_vecs: Vec<Vec<f32>> = vec![vec![0.0f32; n]; m_batch];
            let mut ref_slices: Vec<&mut [f32]> =
                ref_vecs.iter_mut().map(|v| v.as_mut_slice()).collect();
            exl3_trellis_matmul_raw_scalar(&trellis, k, n, bits, cb, &x_slices, &mut ref_slices)?;

            kernels.launch_exl3_mul1_gemv_batch(
                d_trellis.as_device_ptr(),
                d_xb.as_device_ptr(),
                d_yb.as_device_ptr(),
                m_batch,
                k,
                n,
                bits,
                cb,
            )?;
            let mut gpu_flat = vec![0.0f32; m_batch * n];
            d_yb.download_async(&mut gpu_flat, kernels.compute_stream())?;
            kernels.sync_all()?;
            for m in 0..m_batch {
                let err = rel_l2_f32(&gpu_flat[m * n..(m + 1) * n], &ref_vecs[m]);
                if !err.is_finite() || err > 1e-4 {
                    return Err(format!(
                        "k_exl3_mul1_gemv_batch m={m_batch} row={m} cb={cb:?} rel_l2={err:.3e} > 1e-4"
                    ));
                }
                batch_max_rel_l2 = batch_max_rel_l2.max(err);
            }
        }
    }

    let rk = 64usize;
    let rn = 64usize;
    let d_recon = kernels.context().alloc_bytes(rk * rn * 2)?;
    let recon_cases: [(u8, TrellisCodebook); 6] = [
        (3, TrellisCodebook::Mul1E4m3),
        (4, TrellisCodebook::McgE4m3),
        (2, TrellisCodebook::Mul1F16Exact),
        (3, TrellisCodebook::Pmul1x),
        (4, TrellisCodebook::PmcgX),
        (2, TrellisCodebook::Pmul1xF16),
    ];
    for (ci, &(bits, cb)) in recon_cases.iter().enumerate() {
        let trellis = synthetic_trellis_bytes(rk, rn, bits, 30 + ci)?;
        let tb = trellis_tile_bytes(bits)?;
        let mut ref_f16 = vec![0u16; rk * rn];
        let mut tile_buf = [0u16; EXL3_TILE_ELEMS];
        let n_tiles = rn / 16;
        for kt in 0..(rk / 16) {
            for nt in 0..n_tiles {
                let off = (kt * n_tiles + nt) * tb;
                decode_trellis_tile_f16_bits(&trellis[off..off + tb], bits, cb, &mut tile_buf)?;
                for r in 0..16 {
                    let dst = (kt * 16 + r) * rn + nt * 16;
                    ref_f16[dst..dst + 16].copy_from_slice(&tile_buf[r * 16..r * 16 + 16]);
                }
            }
        }
        let _ = kernels.stage_h2d_async(&trellis, &d_trellis, 0)?;
        kernels.launch_exl3_reconstruct_f16(
            d_trellis.as_device_ptr(),
            d_recon.as_device_ptr(),
            rk,
            rn,
            bits,
            cb,
        )?;
        let mut gpu_f16 = vec![0u16; rk * rn];
        d_recon.download_async(&mut gpu_f16, kernels.compute_stream())?;
        kernels.sync_all()?;
        if gpu_f16 != ref_f16 {
            let mismatch = gpu_f16
                .iter()
                .zip(ref_f16.iter())
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            return Err(format!(
                "k_exl3_reconstruct_f16 bit mismatch cb={cb:?} bits={bits} at [{mismatch}]: gpu=0x{:04x} ref=0x{:04x}",
                gpu_f16[mismatch], ref_f16[mismatch]
            ));
        }
    }

    let fw_tot = 256usize;
    let fw_dim = 128usize;
    let fw_in: Vec<f32> = (0..fw_tot).map(|i| ((i as f32) * 0.23).sin()).collect();
    let fw_pre: Vec<f32> = (0..fw_dim)
        .map(|i| if (i & 1) == 0 { 1.0f32 } else { -1.0f32 })
        .collect();
    let fw_post: Vec<f32> = (0..fw_dim)
        .map(|i| 0.5 + 0.5 * ((i as f32) * 0.11).cos())
        .collect();
    let mut fw_ref = vec![0.0f32; fw_tot];
    for b in 0..2 {
        let mut tmp = vec![0.0f32; fw_dim];
        apply_suh_fwht128(&fw_in[b * fw_dim..(b + 1) * fw_dim], &fw_pre, &mut tmp)?;
        for i in 0..fw_dim {
            fw_ref[b * fw_dim + i] = tmp[i] * fw_post[i];
        }
    }
    let d_fw_in = kernels.context().alloc_bytes(fw_tot * 4)?;
    let d_fw_pre = kernels.context().alloc_bytes(fw_dim * 4)?;
    let d_fw_post = kernels.context().alloc_bytes(fw_dim * 4)?;
    let d_fw_out = kernels.context().alloc_bytes(fw_tot * 4)?;
    d_fw_in.upload_async(&fw_in, kernels.compute_stream())?;
    d_fw_pre.upload_async(&fw_pre, kernels.compute_stream())?;
    d_fw_post.upload_async(&fw_post, kernels.compute_stream())?;
    kernels.launch_fwht128_f32(
        d_fw_in.as_device_ptr(),
        d_fw_pre.as_device_ptr(),
        d_fw_post.as_device_ptr(),
        d_fw_out.as_device_ptr(),
        fw_tot,
        fw_dim,
    )?;
    let mut fw_gpu = vec![0.0f32; fw_tot];
    d_fw_out.download_async(&mut fw_gpu, kernels.compute_stream())?;
    kernels.sync_all()?;
    let fwht_rel_l2 = rel_l2_f32(&fw_gpu, &fw_ref);
    if !fwht_rel_l2.is_finite() || fwht_rel_l2 > 1e-4 {
        return Err(format!("k_fwht128_f32 rel_l2={fwht_rel_l2:.3e} > 1e-4"));
    }

    let fp8_r = 192usize;
    let fp8_c = 256usize;
    let fp8_w: Vec<u8> = (0..fp8_r * fp8_c)
        .map(|i| {
            let b = ((i * 29 + 7) & 0xff) as u8;
            if (b & 0x7f) == 0x7f {
                b & 0xfe
            } else {
                b
            }
        })
        .collect();
    let fp8_s: Vec<f32> = (0..fp8_r.div_ceil(128) * fp8_c.div_ceil(128))
        .map(|i| 0.02 + 0.01 * (i as f32))
        .collect();
    let fp8_x: Vec<f32> = (0..fp8_c).map(|i| ((i as f32) * 0.09).cos()).collect();
    let mut fp8_ref = vec![0.0f32; fp8_r];
    fp8_e4m3_block128_matvec_scalar(&fp8_w, &fp8_s, fp8_r, fp8_c, &fp8_x, &mut fp8_ref)?;
    let d_fp8_w = kernels.context().alloc_bytes(fp8_w.len())?;
    let d_fp8_s = kernels.context().alloc_bytes(fp8_s.len() * 4)?;
    let d_fp8_x = kernels.context().alloc_bytes(fp8_x.len() * 4)?;
    let d_fp8_o = kernels.context().alloc_bytes(fp8_r * 4)?;
    d_fp8_w.upload_async(&fp8_w, kernels.compute_stream())?;
    d_fp8_s.upload_async(&fp8_s, kernels.compute_stream())?;
    d_fp8_x.upload_async(&fp8_x, kernels.compute_stream())?;
    kernels.launch_fp8_e4m3_b128_gemv(
        d_fp8_w.as_device_ptr(),
        d_fp8_s.as_device_ptr(),
        d_fp8_x.as_device_ptr(),
        d_fp8_o.as_device_ptr(),
        fp8_r,
        fp8_c,
    )?;
    let mut fp8_gpu = vec![0.0f32; fp8_r];
    d_fp8_o.download_async(&mut fp8_gpu, kernels.compute_stream())?;
    kernels.sync_all()?;
    let fp8_rel_l2 = rel_l2_f32(&fp8_gpu, &fp8_ref);
    if !fp8_rel_l2.is_finite() || fp8_rel_l2 > 1e-4 {
        return Err(format!("k_fp8_e4m3_b128_gemv rel_l2={fp8_rel_l2:.3e} > 1e-4"));
    }

    let i8_r = 64usize;
    let i8_c = 192usize;
    let i8_w: Vec<i8> = (0..i8_r * i8_c)
        .map(|i| (((i * 17 + 5) % 251) as i32 - 125) as i8)
        .collect();
    let i8_s: Vec<u16> = (0..i8_r * (i8_c / 64))
        .map(|i| f32_to_f16_rne(0.005 + 0.002 * ((i % 7) as f32)))
        .collect();
    let i8_x: Vec<f32> = (0..i8_c).map(|i| ((i as f32) * 0.11).sin()).collect();
    let mut i8_ref = vec![0.0f32; i8_r];
    int8_g64_matvec_scalar(&i8_w, &i8_s, i8_r, i8_c, &i8_x, &mut i8_ref)?;
    let d_i8_w = kernels.context().alloc_bytes(i8_w.len())?;
    let d_i8_s = kernels.context().alloc_bytes(i8_s.len() * 2)?;
    let d_i8_x = kernels.context().alloc_bytes(i8_x.len() * 4)?;
    let d_i8_o = kernels.context().alloc_bytes(i8_r * 4)?;
    d_i8_w.upload_async(&i8_w, kernels.compute_stream())?;
    d_i8_s.upload_async(&i8_s, kernels.compute_stream())?;
    d_i8_x.upload_async(&i8_x, kernels.compute_stream())?;
    kernels.launch_int8_g64_gemv(
        d_i8_w.as_device_ptr(),
        d_i8_s.as_device_ptr(),
        d_i8_x.as_device_ptr(),
        d_i8_o.as_device_ptr(),
        i8_r,
        i8_c,
    )?;
    let mut i8_gpu = vec![0.0f32; i8_r];
    d_i8_o.download_async(&mut i8_gpu, kernels.compute_stream())?;
    kernels.sync_all()?;
    let int8_rel_l2 = rel_l2_f32(&i8_gpu, &i8_ref);
    if !int8_rel_l2.is_finite() || int8_rel_l2 > 1e-4 {
        return Err(format!("k_int8_g64_gemv rel_l2={int8_rel_l2:.3e} > 1e-4"));
    }

    let mx_r = 64usize;
    let mx_c = 192usize;
    let mx_w: Vec<u8> = (0..mx_r * mx_c)
        .map(|i| {
            let b = ((i * 41 + 3) & 0xff) as u8;
            if (b & 0x7f) == 0x7f {
                b & 0xfe
            } else {
                b
            }
        })
        .collect();
    let mx_e8m0: Vec<u8> = (0..mx_r * (mx_c / 32))
        .map(|i| 122u8 + ((i % 10) as u8))
        .collect();
    let mx_x: Vec<f32> = (0..mx_c).map(|i| ((i as f32) * 0.14).cos()).collect();
    let mut mx_ref = vec![0.0f32; mx_r];
    mxfp8_matvec_scalar(&mx_w, &mx_e8m0, mx_r, mx_c, &mx_x, &mut mx_ref)?;
    let d_mx_w = kernels.context().alloc_bytes(mx_w.len())?;
    let d_mx_s = kernels.context().alloc_bytes(mx_e8m0.len())?;
    let d_mx_x = kernels.context().alloc_bytes(mx_x.len() * 4)?;
    let d_mx_o = kernels.context().alloc_bytes(mx_r * 4)?;
    d_mx_w.upload_async(&mx_w, kernels.compute_stream())?;
    d_mx_s.upload_async(&mx_e8m0, kernels.compute_stream())?;
    d_mx_x.upload_async(&mx_x, kernels.compute_stream())?;
    kernels.launch_mxfp8_g32_gemv(
        d_mx_w.as_device_ptr(),
        d_mx_s.as_device_ptr(),
        d_mx_x.as_device_ptr(),
        d_mx_o.as_device_ptr(),
        mx_r,
        mx_c,
    )?;
    let mut mx_gpu = vec![0.0f32; mx_r];
    d_mx_o.download_async(&mut mx_gpu, kernels.compute_stream())?;
    kernels.sync_all()?;
    let mxfp8_rel_l2 = rel_l2_f32(&mx_gpu, &mx_ref);
    if !mxfp8_rel_l2.is_finite() || mxfp8_rel_l2 > 1e-4 {
        return Err(format!("k_mxfp8_g32_gemv rel_l2={mxfp8_rel_l2:.3e} > 1e-4"));
    }

    Ok(Exl3KernelSelfTestReport {
        m1_max_rel_l2,
        batch_max_rel_l2,
        recon_exact_codebooks: recon_cases.len(),
        fwht_rel_l2,
        fp8_rel_l2,
        int8_rel_l2,
        mxfp8_rel_l2,
    })
}

fn run_cpu_self_test() -> Result<(), String> {
    let g_clamped = swiglu_clamp_scalar_f32(25.0, -20.0, 10.0);
    let g_ref = (10.0f64 / (1.0 + (-10.0f64).exp())) * (-10.0f64);
    if ((g_clamped as f64) - g_ref).abs() > 1e-4 {
        return Err(format!("swiglu_clamp mismatch: got={g_clamped} ref={g_ref}"));
    }

    let log_g = kda_compute_log_decay(1.2, -0.8, GLM53_FLASH_KDA_GATE_LOWER_BOUND);
    if !(GLM53_FLASH_KDA_GATE_LOWER_BOUND..=0.0).contains(&log_g) {
        return Err(format!("kda_compute_log_decay out of bounds: {log_g}"));
    }

    let mut logits = [0.0f32; 16];
    for (i, v) in logits.iter_mut().enumerate() {
        *v = ((i as f32) * 0.37).sin();
    }
    let comb = mhc_sinkhorn(&logits, 20, 1e-6);
    for r in 0..4 {
        let rsum: f32 = comb[r].iter().sum();
        if (rsum - 1.0).abs() > 1e-3 {
            return Err(format!("mhc_sinkhorn row {r} sum={rsum} != 1.0"));
        }
    }

    let mut kc = KpoolIndexerCache::new(8, 4)?;
    let ape = vec![0.1f32; 32];
    for t in 0..6 {
        let k = vec![(t + 1) as f32 * 0.25; 8];
        let g = vec![(t as f32) * 0.05; 8];
        kc.push_token(&k, &g, &ape)?;
    }
    if kc.num_pools() != 1 || kc.tail_len() != 2 {
        return Err(format!(
            "kpool state mismatch: pools={} tail={}",
            kc.num_pools(),
            kc.tail_len()
        ));
    }
    kc.rollback(4);
    if kc.num_pools() != 1 || kc.tail_len() != 0 {
        return Err("kpool rollback mismatch".to_string());
    }

    let n_embd = 8usize;
    let n_heads = 2usize;
    let head_dim = 4usize;
    let d_inner = n_heads * head_dim;
    let make_mat = |rows: usize, cols: usize, seed: f32| -> Result<R4Matrix, String> {
        let v: Vec<f32> = (0..rows * cols)
            .map(|i| (((i as f32) * 0.13 + seed).sin()) * 0.2)
            .collect();
        R4Matrix::from_f32_slice(&v, rows, cols)
    };
    let kw = KdaLayerWeights {
        n_embd,
        n_heads,
        head_dim,
        d_conv: 4,
        w_q: make_mat(d_inner, n_embd, 1.0)?,
        w_k: make_mat(d_inner, n_embd, 2.0)?,
        w_v: make_mat(d_inner, n_embd, 3.0)?,
        w_o: make_mat(n_embd, d_inner, 4.0)?,
        conv_q: vec![0.25; d_inner * 4],
        conv_k: vec![0.25; d_inner * 4],
        conv_v: vec![0.25; d_inner * 4],
        w_f_a: make_mat(head_dim, n_embd, 5.0)?,
        w_f_b: make_mat(d_inner, head_dim, 6.0)?,
        dt_bias: vec![0.1; d_inner],
        ssm_a: vec![-1.0; n_heads],
        w_beta: make_mat(n_heads, n_embd, 7.0)?,
        w_g_a: make_mat(head_dim, n_embd, 8.0)?,
        w_g_b: make_mat(d_inner, head_dim, 9.0)?,
        o_norm: vec![1.0; head_dim],
    };
    let mut kst = KdaLayerState::new(n_heads, head_dim, 4)?;
    let x = vec![0.3f32; n_embd];
    let mut y1 = vec![0.0f32; n_embd];
    let mut y2 = vec![0.0f32; n_embd];
    let snap = kst.snapshot();
    kda_step_layer(&kw, &mut kst, &x, 1e-5, GLM53_FLASH_KDA_GATE_LOWER_BOUND, &mut y1)?;
    kst.restore(&snap)?;
    kda_step_layer(&kw, &mut kst, &x, 1e-5, GLM53_FLASH_KDA_GATE_LOWER_BOUND, &mut y2)?;
    if y1 != y2 {
        return Err("KDA snapshot/restore replay mismatch".to_string());
    }

    let mut rope_v = vec![1.0f32, 0.0, 0.5, -0.5, 0.2, 0.3, -0.1, 0.4];
    let norm_before: f64 = rope_v.iter().map(|&v| (v as f64) * (v as f64)).sum();
    apply_rope_interleaved_heads_f32(&mut rope_v, 1, 8, 4, 13, 8_000_000.0);
    let norm_after: f64 = rope_v.iter().map(|&v| (v as f64) * (v as f64)).sum();
    if (norm_before - norm_after).abs() > 1e-5 {
        return Err("interleaved RoPE did not preserve L2 norm".to_string());
    }

    let k = 128usize;
    let n = 128usize;
    let vx: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.19).sin()).collect();
    let suh: Vec<f32> = (0..k).map(|i| if (i & 1) == 0 { 1.0 } else { -1.0 }).collect();
    let mut x_rot = vec![0.0f32; k];
    apply_suh_fwht128(&vx, &suh, &mut x_rot)?;
    let mut back = vec![0.0f32; k];
    apply_fwht128_svh(&x_rot, &suh, &mut back)?;
    if rel_l2_f32(&back, &vx) > 1e-5 {
        return Err("FWHT128 roundtrip mismatch".to_string());
    }

    let all_cbs = [
        (2u8, TrellisCodebook::Mul1E4m3),
        (3, TrellisCodebook::Mul1F16),
        (4, TrellisCodebook::Mul1F16Exact),
        (2, TrellisCodebook::Mcg),
        (3, TrellisCodebook::McgE4m3),
        (4, TrellisCodebook::ThreeInst),
        (2, TrellisCodebook::Pmul1x),
        (3, TrellisCodebook::Pmul1xF16),
        (4, TrellisCodebook::PmcgX),
        (6, TrellisCodebook::PmcgXF16),
    ];
    for (idx, &(bits, cb)) in all_cbs.iter().enumerate() {
        let raw = synthetic_trellis_bytes(k, n, bits, idx)?;
        let sw = swizzle_trellis_tiles_8band(&raw, k, n, bits)?;
        let mut y_ref = vec![0.0f32; n];
        let mut y_raw = vec![0.0f32; n];
        let mut y_sw = vec![0.0f32; n];
        let xs = [x_rot.as_slice()];
        {
            let mut outs = [y_ref.as_mut_slice()];
            exl3_trellis_matmul_raw_scalar(&raw, k, n, bits, cb, &xs, &mut outs)?;
        }
        {
            let mut outs = [y_raw.as_mut_slice()];
            exl3_trellis_matmul_raw(&raw, k, n, bits, cb, &xs, &mut outs)?;
        }
        {
            let mut outs = [y_sw.as_mut_slice()];
            exl3_trellis_matmul_swizzled(&sw, k, n, bits, cb, &xs, &mut outs)?;
        }
        if rel_l2_f32(&y_raw, &y_ref) > 1e-4 || rel_l2_f32(&y_sw, &y_ref) > 1e-4 {
            return Err(format!("EXL3 CPU parity mismatch for cb={cb:?} bits={bits}"));
        }
    }

    let mx_w = vec![0x38u8; 32 * 64];
    let mx_e = vec![127u8; 32 * 2];
    let mx_x: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.1).cos()).collect();
    let mut mx_s = vec![0.0f32; 32];
    let mut mx_v = vec![0.0f32; 32];
    mxfp8_matvec_scalar(&mx_w, &mx_e, 32, 64, &mx_x, &mut mx_s)?;
    mxfp8_matvec(&mx_w, &mx_e, 32, 64, &mx_x, &mut mx_v)?;
    if rel_l2_f32(&mx_v, &mx_s) > 1e-5 {
        return Err("MxFp8 CPU parity mismatch".to_string());
    }

    let i8_w = vec![3i8; 16 * 64];
    let i8_sc = vec![f32_to_f16_rne(0.25); 16];
    let mut i8_s = vec![0.0f32; 16];
    let mut i8_v = vec![0.0f32; 16];
    int8_g64_matvec_scalar(&i8_w, &i8_sc, 16, 64, &mx_x, &mut i8_s)?;
    int8_g64_matvec(&i8_w, &i8_sc, 16, 64, &mx_x, &mut i8_v)?;
    if rel_l2_f32(&i8_v, &i8_s) > 1e-5 {
        return Err("Int8G64 CPU parity mismatch".to_string());
    }

    let fp8_w = vec![0x38u8; 16 * 64];
    let fp8_sc = vec![1.0f32];
    let mut fp8_s = vec![0.0f32; 16];
    let mut fp8_v = vec![0.0f32; 16];
    fp8_e4m3_block128_matvec_scalar(&fp8_w, &fp8_sc, 16, 64, &mx_x, &mut fp8_s)?;
    fp8_e4m3_block128_matvec(&fp8_w, &fp8_sc, 16, 64, &mx_x, &mut fp8_v)?;
    if rel_l2_f32(&fp8_v, &fp8_s) > 1e-5 {
        return Err("Fp8E4m3 CPU parity mismatch".to_string());
    }

    let mut imc = ImcScheduler::new(ImcScheduleConfig::tiberius_calibrated())?;
    let nom = DaxStepDecision {
        mode: DaxThrottleMode::Nominal,
        allowed_cold_experts: 8,
        allow_bg_repack: true,
        window_read_mb_per_s: 0,
        pace_delay_us: 0,
    };
    let plan = imc.plan(8, 3, 1, nom);
    imc.verify_plan_invariants(plan, 8, nom)?;
    let mut promoe = ProMoEPrefetcher::new(4)?;
    let _ = promoe.begin_layer(0, nom);
    promoe.verify_invariants()?;

    println!(
        "GLM53_CPU_SELF_TEST_OK isa=\"{}\" kda_replay=exact mhc_sinkhorn=ok kpool=ok rope_norm=ok exl3_codebooks=10 mxfp8=ok imc=ok",
        exl3_cpu_isa_label()
    );
    Ok(())
}

fn check_ref_json(rt: &mut Glm53GpuRuntime, ref_path: &Path) -> Result<(), String> {
    let raw = std::fs::read(ref_path)
        .map_err(|e| format!("read ref-json {}: {e}", ref_path.display()))?;
    let val = parse_json(&raw, false).map_err(|e| format!("parse ref-json: {e}"))?;
    let JVal::Obj(_) = &val else {
        return Err("ref-json root must be a JSON object".to_string());
    };
    let tokens: Vec<i32> = match val.get("tokens") {
        Some(tv) => {
            let arr = tv.as_arr()?;
            let mut toks = Vec::with_capacity(arr.len());
            for item in arr {
                toks.push(item.as_i64()? as i32);
            }
            toks
        }
        None => vec![0],
    };
    if tokens.is_empty() {
        return Err("ref-json tokens array must be non-empty".to_string());
    }
    let positions: Vec<i32> = (0..tokens.len()).map(|i| i as i32).collect();
    let last_row = [tokens.len() - 1];
    let mut seq = rt.allocate_seq(&tokens)?;
    let slots = rt.reserve_positions(&mut seq, tokens.len())?;
    let seq_refs: Vec<&SeqKvState> = vec![&seq; tokens.len()];
    let logits = rt.step_batch(&tokens, &positions, &seq_refs, &slots, &last_row)?;
    rt.free_seq(seq);

    let top1 = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0);
    if let Some(tv) = val.get("top1") {
        let expected_top1 = tv.as_u64()? as usize;
        if top1 != expected_top1 {
            return Err(format!(
                "ref-json top1 mismatch: got={top1} expected={expected_top1}"
            ));
        }
    }
    if let Some(lv) = val.get("logits") {
        let ref_arr = lv.as_arr()?;
        let mut ref_logits = Vec::with_capacity(ref_arr.len());
        for item in ref_arr {
            ref_logits.push(item.as_f64()? as f32);
        }
        if ref_logits.len() != logits.len() {
            return Err(format!(
                "ref-json logits len {} != got {}",
                ref_logits.len(),
                logits.len()
            ));
        }
        let err = rel_l2_f32(&logits, &ref_logits);
        if !err.is_finite() || err > 1e-4 {
            return Err(format!("ref-json logits rel_l2={err:.3e} > 1e-4"));
        }
        println!("GLM53_REF_JSON_OK top1={top1} rel_l2={err:.3e}");
    } else {
        println!("GLM53_REF_JSON_OK top1={top1}");
    }
    Ok(())
}

fn run_runtime_target(
    source: Glm53ModelSource,
    track: Glm53Track,
    device_id: i32,
    use_gpu: bool,
    check_determinism: bool,
    ref_json: Option<&Path>,
) -> Result<(), String> {
    let mut rt_cfg = Glm53RuntimeConfig::default_for_track(track);
    rt_cfg.device_id = device_id;
    let gpu_cfg = Glm53GpuConfig::default_for(source, rt_cfg);
    let mut rt = if use_gpu {
        Glm53GpuRuntime::open(gpu_cfg)?
    } else {
        Glm53GpuRuntime::open_cpu_fallback(gpu_cfg)?
    };
    let tel = rt.telemetry();
    println!(
        "GLM53_RUNTIME_OK track={} arch={:?} layers={} embd={} vocab={} gpu={} isa=\"{}\" vram_mib={} zone_a_mib={} qheal={}",
        rt.track().as_str(),
        rt.model_config().arch,
        rt.model_config().n_layer,
        rt.model_config().n_embd,
        rt.vocab_size(),
        tel.gpu_active,
        tel.active_isa,
        tel.vram_used_bytes >> 20,
        tel.zone_a_used_bytes >> 20,
        rt.has_qheal_overlay()
    );
    if check_determinism {
        rt.check_determinism_smoke(&[0, 1])?;
        println!("GLM53_DETERMINISM_OK exact_match=true");
    }
    if let Some(rp) = ref_json {
        check_ref_json(&mut rt, rp)?;
    }
    Ok(())
}

fn run_gguf_inspect(
    path: &Path,
    device_id: i32,
    use_gpu: bool,
    check_determinism: bool,
    ref_json: Option<&Path>,
) -> Result<(), String> {
    let model = GgufModel::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let cfg = Glm53Config::from_gguf(&model).map_err(|e| e.to_string())?;
    let tmap = Glm53TensorMap::from_gguf(&model, &cfg).map_err(|e| e.to_string())?;
    println!(
        "GLM53_GGUF_OK arch={:?} layers={} (kda={}, dsa={}, full_idx={}, shared_idx={}, mtp={}) embd={} vocab={} dense_mib={} routed_mib={} mtp_mib={}",
        cfg.arch,
        cfg.n_layer,
        cfg.n_kda_layers(),
        cfg.n_dsa_layers(),
        cfg.n_full_indexer_layers(),
        cfg.n_shared_indexer_layers(),
        cfg.n_layer_nextn,
        cfg.n_embd,
        cfg.vocab_size,
        tmap.total_dense_bytes >> 20,
        tmap.total_routed_bytes >> 20,
        tmap.total_mtp_bytes >> 20,
    );
    if check_determinism || ref_json.is_some() || use_gpu {
        let track = if cfg.arch == Glm53Arch::Glm5Next {
            Glm53Track::FlashIq3S
        } else {
            Glm53Track::Full744bIq2Xxs
        };
        return run_runtime_target(
            Glm53ModelSource::Gguf {
                path: path.to_path_buf(),
            },
            track,
            device_id,
            use_gpu,
            check_determinism,
            ref_json,
        );
    }
    if tmap.total_dense_bytes + tmap.total_routed_bytes + tmap.total_mtp_bytes <= 256 * 1024 * 1024
    {
        let cpu = Glm53CpuModel::from_gguf(&model)?;
        let mut st = Glm53CpuState::new(&cpu.cfg)?;
        let (logits, h_normed, tel) = cpu.forward_token(0, 0, &mut st, None)?;
        let top1 = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let mtp_top1 = if cpu.mtp.is_some() {
            let (ml, _) = cpu.forward_mtp_token(top1, &h_normed, 0, &mut st, None)?;
            Some(
                ml.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i)
                    .unwrap_or(0),
            )
        } else {
            None
        };
        println!(
            "GLM53_CPU_SMOKE_OK top1={top1} mtp_top1={mtp_top1:?} kda_layers={} dsa_layers={} routed_evals={}",
            tel.kda_layers_run, tel.dsa_layers_run, tel.moe.routed_evals
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(Some(a)) => a,
        Ok(None) => return ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };

    if !args.kernel_self_test
        && !args.cpu_self_test
        && args.gguf.is_none()
        && args.exlr8.is_none()
        && args.exl3.is_none()
    {
        print_usage();
        return ExitCode::from(2);
    }

    if args.cpu_self_test {
        if let Err(e) = run_cpu_self_test() {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }

    if args.kernel_self_test {
        let base_rep = match verify_glm53_sm75_kernels(args.device_id) {
            Ok(rep) => rep,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        };
        let exl3_rep = match verify_glm53_exl3_sm75_kernels(args.device_id) {
            Ok(rep) => rep,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        };
        println!(
            "GLM53_KERNEL_SELF_TEST_OK dev={} cc={}.{} rms={:.3e} ln={:.3e} swiglu={:.3e} mhc={:.3e} kpool={:.3e} idx={:.3e} rope={:.3e} exl3_m1={:.3e} exl3_batch={:.3e} exl3_recon_exact={} fwht={:.3e} fp8={:.3e} int8={:.3e} mxfp8={:.3e}",
            base_rep.device_name,
            base_rep.cc_major,
            base_rep.cc_minor,
            base_rep.rmsnorm_rel_l2,
            base_rep.layernorm_rel_l2,
            base_rep.swiglu_clamp_rel_l2,
            base_rep.mhc_sinkhorn_rel_l2,
            base_rep.kpool_compress_rel_l2,
            base_rep.indexer_score_rel_l2,
            base_rep.rope_interleaved_rel_l2,
            exl3_rep.m1_max_rel_l2,
            exl3_rep.batch_max_rel_l2,
            exl3_rep.recon_exact_codebooks,
            exl3_rep.fwht_rel_l2,
            exl3_rep.fp8_rel_l2,
            exl3_rep.int8_rel_l2,
            exl3_rep.mxfp8_rel_l2
        );
    }

    if let Some(path) = args.gguf {
        if let Err(e) = run_gguf_inspect(
            &path,
            args.device_id,
            args.use_gpu,
            args.check_determinism,
            args.ref_json.as_deref(),
        ) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }

    if let Some(manifest_path) = args.exlr8 {
        let model_dir = args.model_dir.unwrap_or_else(|| {
            manifest_path
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("."))
        });
        let source = Glm53ModelSource::Exlr8 {
            manifest_path,
            model_dir,
            extra_shard_dirs: args.extra_shard_dirs.clone(),
        };
        if let Err(e) = run_runtime_target(
            source,
            Glm53Track::Full744bExlr8Bit332,
            args.device_id,
            args.use_gpu,
            args.check_determinism,
            args.ref_json.as_deref(),
        ) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }

    if let Some(model_dir) = args.exl3 {
        let source = Glm53ModelSource::Exl3 {
            model_dir,
            extra_shard_dirs: args.extra_shard_dirs,
        };
        if let Err(e) = run_runtime_target(
            source,
            Glm53Track::Full744bExl3MixedK,
            args.device_id,
            args.use_gpu,
            args.check_determinism,
            args.ref_json.as_deref(),
        ) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }

    ExitCode::SUCCESS
}
