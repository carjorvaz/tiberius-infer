use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use ti_format::gguf::GgufModel;
use ti_format::json::{parse_json, JVal};
use ti_glm53::config::{
    Glm53Arch, Glm53Config, Glm53KvQuant, Glm53RuntimeConfig, Glm53TensorMap, Glm53Track,
    GLM53_744B_ROPE_THETA, GLM53_DEFAULT_LN_EPS, GLM53_DEFAULT_RMS_EPS,
    GLM53_DEFAULT_ROUTED_SCALE, GLM53_FLASH_KDA_GATE_LOWER_BOUND,
};
use ti_glm53::exl3_cpu::{
    apply_fwht128_svh, apply_suh_fwht128, bench_unit128_cpu_gbps_full,
    bench_unit128_cpu_gbps_with_hint, bench_unit128_prefill_gbps, exl3_cpu_isa_label,
    exl3_linear_forward_raw,
    exl3_trellis_matmul_raw, exl3_trellis_matmul_raw_scalar, exl3_trellis_matmul_swizzled,
    exl3_trellis_matvec_raw_scalar, fp8_e4m3_block128_matvec, fp8_e4m3_block128_matvec_scalar,
    int8_g64_matvec, int8_g64_matvec_scalar, mxfp8_matvec, mxfp8_matvec_scalar, Exlr8PrefetchHint,
};
use ti_glm53::exl3_loader::TrellisCodebook;
use ti_glm53::exl3_math::{
    codebook_kernel_id, decode_trellis_tile_f16_bits, f16_bits_to_f32, f32_to_f16_rne,
    swizzle_trellis_tiles_8band, trellis_tile_bytes, E4M3_TO_F32, E8M0_TO_F32, EXL3_TILE_ELEMS,
};
use ti_glm53::gpu_runtime::{
    read_optane_telemetry, Glm53CudaKernels, Glm53GpuConfig, Glm53GpuRuntime, Glm53ModelSource,
    Glm53PrefillPipeline, GpuMatrix, ImcScheduleConfig, ImcScheduler, ProMoEPrefetcher,
};
use ti_glm53::kda::{kda_compute_log_decay, kda_step_layer, KdaLayerState, KdaLayerWeights};
use ti_glm53::mhc::mhc_sinkhorn;
use ti_glm53::mla_dsa::KpoolIndexerCache;
use ti_glm53::moe::route_sigmoid_bias;
use ti_glm53::quants::{
    apply_rope_interleaved_heads_f32, layernorm_f32, rmsnorm_f32, swiglu_clamp_scalar_f32,
};
use ti_glm53::repack_r4::R4Matrix;
use ti_glm53::runtime::{verify_glm53_sm75_kernels, Glm53CpuModel, Glm53CpuState};
use ti_kv::SeqKvState;
use ti_moe::dax_throttle::{DaxStepDecision, DaxThrottleMode};
use ti_sched::SamplingParams;

struct CliArgs {
    gguf: Option<PathBuf>,
    exlr8: Option<PathBuf>,
    exl3: Option<PathBuf>,
    model_dir: Option<PathBuf>,
    extra_shard_dirs: Vec<PathBuf>,
    expert_profile: Option<PathBuf>,
    save_profile: Option<PathBuf>,
    ref_json: Option<PathBuf>,
    dump_logits: Option<PathBuf>,
    prompt_tokens: Option<Vec<i32>>,
    prompt_text: Option<String>,
    bench_decode: Option<usize>,
    max_context: Option<usize>,
    vram_cap_mib: Option<usize>,
    threads: Option<usize>,
    no_mtp: bool,
    use_gpu: bool,
    check_determinism: bool,
    check_radix_greedy: bool,
    kernel_self_test: bool,
    cpu_self_test: bool,
    cpu_bench: bool,
    profile_gpu_trunk: bool,
    device_id: i32,
}

fn print_usage() {
    println!("Usage: ti-glm53-parity [OPTIONS]");
    println!("  --gguf <path>             Inspect and run parity smoke on a GLM-5.3 GGUF");
    println!("  --exlr8 <manifest>        Inspect and run parity on an EXLR8 JSON/safetensors manifest");
    println!("  --exl3 <dir>              Inspect and run parity on an EXL3 safetensors directory");
    println!("  --model-dir <dir>         Override model directory for --exlr8");
    println!("  --extra-shard-dir <dir>   Additional shard directory (repeatable)");
    println!("  --expert-profile <path>   Load TIEXPROF expert heat profile for placement");
    println!("  --save-profile <path>     Save accumulated TIEXPROF expert heat profile");
    println!("  --ref-json <path>         Compare logits against a JSON reference oracle");
    println!("  --dump-logits <path>      Dump logits (.bf16/.bin or .json) for eval_fidelity.py");
    println!("  --prompt-tokens <csv>     Comma-separated prompt token IDs");
    println!("  --prompt-text <text>      Prompt text tokenized via <model_dir>/tokenizer.json");
    println!("  --bench-decode <N>        Run greedy c=1 decode bench (N tokens, off vs mtp)");
    println!("  --max-context <N>         Override runtime max_context");
    println!("  --vram-cap-mib <N>        Override runtime VRAM cap in MiB");
    println!("  --threads <N>             Override CPU worker thread count");
    println!("  --no-mtp                  Skip MTP comparison during --bench-decode");
    println!("  --gpu                     Use live CUDA runtime instead of CPU fallback");
    println!("  --check-determinism       Verify bit-exact repeatability across 2 runs");
    println!("  --check-radix-greedy      Verify bit-exact cold vs radix-cached greedy + MTP decode");
    println!("  --kernel-self-test        Run live sm_75 CUDA kernel + E2E GPU-vs-CPU parity self-test");
    println!("  --cpu-self-test           Run offline CPU KDA/mHC/kpool/EXL3/EXLR8 self-test");
    println!("  --cpu-bench               Run in-memory Xeon AVX-512 M=1/2/3/16/32 unit128 GB/s microbench");
    println!("  --profile-gpu-trunk       Profile per-op M=1 GPU trunk breakdown (us/layer + ms/tok)");
    println!("  --device <id>             CUDA device ordinal (default: 0)");
    println!("  -h, --help                Show this help");
}

fn parse_csv_tokens(raw: &str) -> Result<Vec<i32>, String> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let t = part.trim();
        if t.is_empty() {
            continue;
        }
        let v = t
            .parse::<i32>()
            .map_err(|e| format!("invalid token id {t:?} in --prompt-tokens: {e}"))?;
        if v < 0 {
            return Err(format!("negative token id {v} in --prompt-tokens"));
        }
        out.push(v);
    }
    if out.is_empty() {
        return Err("--prompt-tokens requires at least one token id".to_string());
    }
    Ok(out)
}

fn parse_args() -> Result<Option<CliArgs>, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut out = CliArgs {
        gguf: None,
        exlr8: None,
        exl3: None,
        model_dir: None,
        extra_shard_dirs: Vec::new(),
        expert_profile: None,
        save_profile: None,
        ref_json: None,
        dump_logits: None,
        prompt_tokens: None,
        prompt_text: None,
        bench_decode: None,
        max_context: None,
        vram_cap_mib: None,
        threads: None,
        no_mtp: false,
        use_gpu: false,
        check_determinism: false,
        check_radix_greedy: false,
        kernel_self_test: false,
        cpu_self_test: false,
        cpu_bench: false,
        profile_gpu_trunk: false,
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
            "--expert-profile" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--expert-profile requires a file path")?;
                out.expert_profile = Some(PathBuf::from(v));
                i += 2;
            }
            "--save-profile" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--save-profile requires a file path")?;
                out.save_profile = Some(PathBuf::from(v));
                i += 2;
            }
            "--ref-json" => {
                let v = args.get(i + 1).ok_or("--ref-json requires a file path")?;
                out.ref_json = Some(PathBuf::from(v));
                i += 2;
            }
            "--dump-logits" => {
                let v = args.get(i + 1).ok_or("--dump-logits requires a file path")?;
                out.dump_logits = Some(PathBuf::from(v));
                i += 2;
            }
            "--prompt-tokens" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--prompt-tokens requires a comma-separated list")?;
                out.prompt_tokens = Some(parse_csv_tokens(v)?);
                i += 2;
            }
            "--prompt-text" => {
                let v = args.get(i + 1).ok_or("--prompt-text requires a string")?;
                out.prompt_text = Some(v.clone());
                i += 2;
            }
            "--bench-decode" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--bench-decode requires an integer")?;
                let n = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --bench-decode {v:?}: {e}"))?;
                if n == 0 {
                    return Err("--bench-decode must be > 0".to_string());
                }
                out.bench_decode = Some(n);
                i += 2;
            }
            "--max-context" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--max-context requires an integer")?;
                out.max_context = Some(
                    v.parse::<usize>()
                        .map_err(|e| format!("invalid --max-context {v:?}: {e}"))?,
                );
                i += 2;
            }
            "--vram-cap-mib" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--vram-cap-mib requires an integer")?;
                out.vram_cap_mib = Some(
                    v.parse::<usize>()
                        .map_err(|e| format!("invalid --vram-cap-mib {v:?}: {e}"))?,
                );
                i += 2;
            }
            "--threads" => {
                let v = args.get(i + 1).ok_or("--threads requires an integer")?;
                out.threads = Some(
                    v.parse::<usize>()
                        .map_err(|e| format!("invalid --threads {v:?}: {e}"))?,
                );
                i += 2;
            }
            "--no-mtp" => {
                out.no_mtp = true;
                i += 1;
            }
            "--gpu" => {
                out.use_gpu = true;
                i += 1;
            }
            "--check-determinism" => {
                out.check_determinism = true;
                i += 1;
            }
            "--check-radix-greedy" => {
                out.check_radix_greedy = true;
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
            "--cpu-bench" => {
                out.cpu_bench = true;
                i += 1;
            }
            "--profile-gpu-trunk" => {
                out.profile_gpu_trunk = true;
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

fn f32_to_bf16_u16_rne(val: f32) -> u16 {
    let bits = val.to_bits();
    if (bits & 0x7f80_0000) == 0x7f80_0000 {
        let high = ((bits >> 16) & 0xffff) as u16;
        if (bits & 0x007f_ffff) != 0 {
            return high | 0x0040;
        }
        return high;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff).wrapping_add(lsb) >> 16) as u16
}

fn bf16_u16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn argmax_f32(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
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
        n_embd: 256,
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
        dense_intermediate_size: 512,
        n_expert: 8,
        n_expert_used: 2,
        n_expert_shared: 1,
        n_ff_exp: 384,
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
    recon_nk_exact_codebooks: usize,
    fwht_rel_l2: f64,
    fp8_rel_l2: f64,
    int8_rel_l2: f64,
    mxfp8_rel_l2: f64,
    dense_gemv_max_rel_l2: f64,
    recon_aux_max_rel_l2: f64,
    router_rel_l2: f64,
    mla_q8_rel_l2: f64,
    mla_batch_rel_l2: f64,
    mla_expanded_rel_l2: f64,
    cublaslt_gemm_rel_l2: f64,
    e2e_f16_max_rel_l2: f64,
    e2e_q8_rel_l2: f64,
    e2e_vcache_slots: usize,
    e2e_mtp_drafted: usize,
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

    let cases: [(u8, TrellisCodebook); 15] = [
        (2, TrellisCodebook::Mul1E4m3),
        (3, TrellisCodebook::Mul1F16),
        (4, TrellisCodebook::Mul1E4m3),
        (4, TrellisCodebook::Mul1F16Exact),
        (5, TrellisCodebook::Mul1E4m3),
        (6, TrellisCodebook::Mul1E4m3),
        (6, TrellisCodebook::Mul1F16Exact),
        (8, TrellisCodebook::Mul1E4m3),
        (2, TrellisCodebook::Mcg),
        (3, TrellisCodebook::McgE4m3),
        (4, TrellisCodebook::ThreeInst),
        (2, TrellisCodebook::Pmul1x),
        (3, TrellisCodebook::Pmul1xF16),
        (4, TrellisCodebook::PmcgX),
        (6, TrellisCodebook::PmcgXF16),
    ];

    let max_t_bytes = (k / 16) * (n / 16) * trellis_tile_bytes(8)?;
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

    {
        let sk_k = 2048usize;
        let sk_n = 64usize;
        let sk_x: Vec<f32> = (0..sk_k).map(|i| ((i as f32) * 0.037).sin()).collect();
        let sk_trellis = synthetic_trellis_bytes(sk_k, sk_n, 6, 41)?;
        let mut sk_ref = vec![0.0f32; sk_n];
        exl3_trellis_matvec_raw_scalar(
            &sk_trellis,
            sk_k,
            sk_n,
            6,
            TrellisCodebook::Mul1F16Exact,
            &sk_x,
            &mut sk_ref,
        )?;
        let d_sk_t = kernels.context().alloc_bytes(sk_trellis.len())?;
        let d_sk_x = kernels.context().alloc_bytes(sk_k * 4)?;
        let d_sk_y = kernels.context().alloc_bytes(sk_n * 4)?;
        d_sk_t.upload_async(&sk_trellis, kernels.compute_stream())?;
        d_sk_x.upload_async(&sk_x, kernels.compute_stream())?;
        kernels.launch_exl3_mul1f16_k6_gemv_m1_splitk(
            d_sk_t.as_device_ptr(),
            d_sk_x.as_device_ptr(),
            d_sk_y.as_device_ptr(),
            sk_k,
            sk_n,
        )?;
        let mut sk_gpu = vec![0.0f32; sk_n];
        d_sk_y.download_async(&mut sk_gpu, kernels.compute_stream())?;
        kernels.sync_all()?;
        let sk_err = rel_l2_f32(&sk_gpu, &sk_ref);
        if !sk_err.is_finite() || sk_err > 1e-4 {
            return Err(format!(
                "k_exl3_mul1f16_k6_gemv_m1_splitk({sk_k}x{sk_n}) rel_l2={sk_err:.3e} > 1e-4"
            ));
        }
        m1_max_rel_l2 = m1_max_rel_l2.max(sk_err);
        kernels.launch_exl3_mul1_gemv_m1(
            d_sk_t.as_device_ptr(),
            d_sk_x.as_device_ptr(),
            d_sk_y.as_device_ptr(),
            sk_k,
            sk_n,
            6,
            TrellisCodebook::Mul1F16Exact,
        )?;
        d_sk_y.download_async(&mut sk_gpu, kernels.compute_stream())?;
        kernels.sync_all()?;
        let sk_auto_err = rel_l2_f32(&sk_gpu, &sk_ref);
        if !sk_auto_err.is_finite() || sk_auto_err > 1e-4 {
            return Err(format!(
                "k_exl3_mul1_gemv_m1 auto-splitk({sk_k}x{sk_n}) rel_l2={sk_auto_err:.3e} > 1e-4"
            ));
        }
        m1_max_rel_l2 = m1_max_rel_l2.max(sk_auto_err);
    }

    let mut batch_max_rel_l2 = 0.0f64;
    let d_xb = kernels.context().alloc_bytes(4 * k * 4)?;
    let d_yb = kernels.context().alloc_bytes(4 * n * 4)?;
    for &(bits, cb) in &[
        (3u8, TrellisCodebook::Mul1E4m3),
        (4u8, TrellisCodebook::Mul1E4m3),
        (6u8, TrellisCodebook::Mul1E4m3),
        (6u8, TrellisCodebook::Mul1F16Exact),
        (3u8, TrellisCodebook::Pmul1x),
    ] {
        let trellis = synthetic_trellis_bytes(k, n, bits, 19)?;
        let _ = kernels.stage_h2d_async(&trellis, &d_trellis, 0)?;
        for m_batch in [1usize, 2, 3, 4] {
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
    let recon_cases: [(u8, TrellisCodebook); 7] = [
        (3, TrellisCodebook::Mul1E4m3),
        (4, TrellisCodebook::McgE4m3),
        (2, TrellisCodebook::Mul1F16Exact),
        (6, TrellisCodebook::Mul1F16Exact),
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

    let fw_add_base: Vec<f32> = (0..fw_tot).map(|i| ((i as f32) * 0.17).cos() * 0.4).collect();
    let mut fw_add_ref = fw_add_base.clone();
    let fw_ones = vec![1.0f32; fw_dim];
    for b in 0..2 {
        let mut tmp = vec![0.0f32; fw_dim];
        apply_suh_fwht128(&fw_in[b * fw_dim..(b + 1) * fw_dim], &fw_ones, &mut tmp)?;
        for i in 0..fw_dim {
            fw_add_ref[b * fw_dim + i] += tmp[i] * fw_post[i];
        }
    }
    d_fw_out.upload_async(&fw_add_base, kernels.compute_stream())?;
    kernels.launch_fwht128_add_f32(
        d_fw_in.as_device_ptr(),
        d_fw_post.as_device_ptr(),
        d_fw_out.as_device_ptr(),
        fw_tot,
        fw_dim,
    )?;
    d_fw_out.download_async(&mut fw_gpu, kernels.compute_stream())?;
    kernels.sync_all()?;
    let fwht_add_err = rel_l2_f32(&fw_gpu, &fw_add_ref);
    if !fwht_add_err.is_finite() || fwht_add_err > 1e-4 {
        return Err(format!("k_fwht128_add_f32 rel_l2={fwht_add_err:.3e} > 1e-4"));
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

    for &(tr_r, tr_c) in &[(64usize, 512usize), (1088usize, 256usize)] {
        let tw: Vec<i8> = (0..tr_r * tr_c)
            .map(|i| (((i * 23 + 7) % 251) as i32 - 125) as i8)
            .collect();
        let ts: Vec<u16> = (0..tr_r * (tr_c / 64))
            .map(|i| f32_to_f16_rne(0.004 + 0.002 * ((i % 7) as f32)))
            .collect();
        let tx: Vec<f32> = (0..tr_c).map(|i| ((i as f32) * 0.09).sin()).collect();
        let mut tref = vec![0.0f32; tr_r];
        int8_g64_matvec_scalar(&tw, &ts, tr_r, tr_c, &tx, &mut tref)?;
        let d_tw = kernels.context().alloc_bytes(tw.len())?;
        let d_ts = kernels.context().alloc_bytes(ts.len() * 2)?;
        let d_tx = kernels.context().alloc_bytes(tx.len() * 4)?;
        let d_to = kernels.context().alloc_bytes(tr_r * 4)?;
        d_tw.upload_async(&tw, kernels.compute_stream())?;
        d_ts.upload_async(&ts, kernels.compute_stream())?;
        d_tx.upload_async(&tx, kernels.compute_stream())?;
        kernels.launch_int8_g64_gemv(
            d_tw.as_device_ptr(),
            d_ts.as_device_ptr(),
            d_tx.as_device_ptr(),
            d_to.as_device_ptr(),
            tr_r,
            tr_c,
        )?;
        let mut tgpu = vec![0.0f32; tr_r];
        d_to.download_async(&mut tgpu, kernels.compute_stream())?;
        kernels.sync_all()?;
        let err = rel_l2_f32(&tgpu, &tref);
        if !err.is_finite() || err > 1e-4 {
            return Err(format!(
                "k_int8_g64_gemv({tr_r}x{tr_c}) rel_l2={err:.3e} > 1e-4"
            ));
        }

        let mw: Vec<u8> = (0..tr_r * tr_c)
            .map(|i| {
                let b = ((i * 37 + 5) & 0xff) as u8;
                if (b & 0x7f) == 0x7f { b & 0xfe } else { b }
            })
            .collect();
        let me: Vec<u8> = (0..tr_r * (tr_c / 32))
            .map(|i| 122u8 + ((i % 9) as u8))
            .collect();
        let mut mref = vec![0.0f32; tr_r];
        mxfp8_matvec_scalar(&mw, &me, tr_r, tr_c, &tx, &mut mref)?;
        let d_mw = kernels.context().alloc_bytes(mw.len())?;
        let d_me = kernels.context().alloc_bytes(me.len())?;
        d_mw.upload_async(&mw, kernels.compute_stream())?;
        d_me.upload_async(&me, kernels.compute_stream())?;
        kernels.launch_mxfp8_g32_gemv(
            d_mw.as_device_ptr(),
            d_me.as_device_ptr(),
            d_tx.as_device_ptr(),
            d_to.as_device_ptr(),
            tr_r,
            tr_c,
        )?;
        d_to.download_async(&mut tgpu, kernels.compute_stream())?;
        kernels.sync_all()?;
        let merr = rel_l2_f32(&tgpu, &mref);
        if !merr.is_finite() || merr > 1e-4 {
            return Err(format!(
                "k_mxfp8_g32_gemv({tr_r}x{tr_c}) rel_l2={merr:.3e} > 1e-4"
            ));
        }

        let bw: Vec<u16> = (0..tr_r * tr_c)
            .map(|i| f32_to_bf16_u16_rne((((i * 13 + 3) as f32) * 0.02).cos() * 0.35))
            .collect();
        let mut bref = vec![0.0f32; tr_r];
        for r in 0..tr_r {
            for c in 0..tr_c {
                bref[r] += bf16_u16_to_f32(bw[r * tr_c + c]) * tx[c];
            }
        }
        let d_bw = kernels.context().alloc_bytes(bw.len() * 2)?;
        d_bw.upload_async(&bw, kernels.compute_stream())?;
        kernels.launch_bf16_gemv_m1(
            d_bw.as_device_ptr(),
            d_tx.as_device_ptr(),
            d_to.as_device_ptr(),
            tr_r,
            tr_c,
        )?;
        d_to.download_async(&mut tgpu, kernels.compute_stream())?;
        kernels.sync_all()?;
        let berr = rel_l2_f32(&tgpu, &bref);
        if !berr.is_finite() || berr > 1e-4 {
            return Err(format!(
                "k_bf16_gemv_m1({tr_r}x{tr_c}) rel_l2={berr:.3e} > 1e-4"
            ));
        }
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

    let d_recon_nk = kernels.context().alloc_bytes(rk * rn * 2)?;
    for (ci, &(bits, cb)) in recon_cases.iter().enumerate() {
        let trellis = synthetic_trellis_bytes(rk, rn, bits, 30 + ci)?;
        let tb = trellis_tile_bytes(bits)?;
        let mut ref_nk = vec![0u16; rn * rk];
        let mut tile_buf = [0u16; EXL3_TILE_ELEMS];
        let n_tiles = rn / 16;
        for kt in 0..(rk / 16) {
            for nt in 0..n_tiles {
                let off = (kt * n_tiles + nt) * tb;
                decode_trellis_tile_f16_bits(&trellis[off..off + tb], bits, cb, &mut tile_buf)?;
                for r in 0..16 {
                    for c in 0..16 {
                        ref_nk[(nt * 16 + c) * rk + (kt * 16 + r)] = tile_buf[r * 16 + c];
                    }
                }
            }
        }
        let _ = kernels.stage_h2d_async(&trellis, &d_trellis, 0)?;
        kernels.launch_exl3_reconstruct_f16_nk(
            d_trellis.as_device_ptr(),
            d_recon_nk.as_device_ptr(),
            rk,
            rn,
            bits,
            cb,
        )?;
        let mut gpu_nk = vec![0u16; rn * rk];
        d_recon_nk.download_async(&mut gpu_nk, kernels.compute_stream())?;
        kernels.sync_all()?;
        if gpu_nk != ref_nk {
            return Err(format!(
                "k_exl3_reconstruct_f16_nk bit mismatch cb={cb:?} bits={bits}"
            ));
        }
    }

    let dg_r = 48usize;
    let dg_c = 64usize;
    let dg_x: Vec<f32> = (0..dg_c).map(|i| ((i as f32) * 0.21).sin()).collect();
    let dg_w_f32: Vec<f32> = (0..dg_r * dg_c)
        .map(|i| (((i * 19 + 3) as f32) * 0.03).cos() * 0.4)
        .collect();
    let dg_w_bf16: Vec<u16> = dg_w_f32.iter().map(|&v| f32_to_bf16_u16_rne(v)).collect();
    let dg_w_f16: Vec<u16> = dg_w_f32.iter().map(|&v| f32_to_f16_rne(v)).collect();
    let mut ref_bf16 = vec![0.0f32; dg_r];
    let mut ref_f32 = vec![0.0f32; dg_r];
    let mut ref_f16 = vec![0.0f32; dg_r];
    for r in 0..dg_r {
        for c in 0..dg_c {
            ref_bf16[r] += bf16_u16_to_f32(dg_w_bf16[r * dg_c + c]) * dg_x[c];
            ref_f32[r] += dg_w_f32[r * dg_c + c] * dg_x[c];
            ref_f16[r] += f16_bits_to_f32(dg_w_f16[r * dg_c + c]) * dg_x[c];
        }
    }
    let d_dg_x = kernels.context().alloc_bytes(dg_c * 4)?;
    let d_dg_o = kernels.context().alloc_bytes(dg_r * 4)?;
    let d_dg_bf = kernels.context().alloc_bytes(dg_w_bf16.len() * 2)?;
    let d_dg_f32 = kernels.context().alloc_bytes(dg_w_f32.len() * 4)?;
    let d_dg_f16 = kernels.context().alloc_bytes(dg_w_f16.len() * 2)?;
    d_dg_x.upload_async(&dg_x, kernels.compute_stream())?;
    d_dg_bf.upload_async(&dg_w_bf16, kernels.compute_stream())?;
    d_dg_f32.upload_async(&dg_w_f32, kernels.compute_stream())?;
    d_dg_f16.upload_async(&dg_w_f16, kernels.compute_stream())?;
    let mut gpu_dg = vec![0.0f32; dg_r];
    let mut dense_gemv_max_rel_l2 = 0.0f64;

    kernels.launch_bf16_gemv_m1(
        d_dg_bf.as_device_ptr(),
        d_dg_x.as_device_ptr(),
        d_dg_o.as_device_ptr(),
        dg_r,
        dg_c,
    )?;
    d_dg_o.download_async(&mut gpu_dg, kernels.compute_stream())?;
    kernels.sync_all()?;
    dense_gemv_max_rel_l2 = dense_gemv_max_rel_l2.max(rel_l2_f32(&gpu_dg, &ref_bf16));

    kernels.launch_f32_gemv_m1(
        d_dg_f32.as_device_ptr(),
        d_dg_x.as_device_ptr(),
        d_dg_o.as_device_ptr(),
        dg_r,
        dg_c,
    )?;
    d_dg_o.download_async(&mut gpu_dg, kernels.compute_stream())?;
    kernels.sync_all()?;
    dense_gemv_max_rel_l2 = dense_gemv_max_rel_l2.max(rel_l2_f32(&gpu_dg, &ref_f32));

    kernels.launch_f16_gemv_m1(
        d_dg_f16.as_device_ptr(),
        d_dg_x.as_device_ptr(),
        d_dg_o.as_device_ptr(),
        dg_r,
        dg_c,
    )?;
    d_dg_o.download_async(&mut gpu_dg, kernels.compute_stream())?;
    kernels.sync_all()?;
    dense_gemv_max_rel_l2 = dense_gemv_max_rel_l2.max(rel_l2_f32(&gpu_dg, &ref_f16));

    let bf_m = 3usize;
    let bf_xb: Vec<f32> = (0..bf_m * dg_c)
        .map(|i| ((i as f32) * 0.17 + 0.5).cos())
        .collect();
    let d_bf_xb = kernels.context().alloc_bytes(bf_xb.len() * 4)?;
    let d_bf_ob = kernels.context().alloc_bytes(bf_m * dg_r * 4)?;
    d_bf_xb.upload_async(&bf_xb, kernels.compute_stream())?;
    kernels.launch_bf16_gemv_batch(
        d_dg_bf.as_device_ptr(),
        d_bf_xb.as_device_ptr(),
        d_bf_ob.as_device_ptr(),
        bf_m,
        dg_r,
        dg_c,
    )?;
    let mut gpu_bfb = vec![0.0f32; bf_m * dg_r];
    d_bf_ob.download_async(&mut gpu_bfb, kernels.compute_stream())?;
    kernels.sync_all()?;
    for m in 0..bf_m {
        let mut ref_row = vec![0.0f32; dg_r];
        for r in 0..dg_r {
            for c in 0..dg_c {
                ref_row[r] += bf16_u16_to_f32(dg_w_bf16[r * dg_c + c]) * bf_xb[m * dg_c + c];
            }
        }
        dense_gemv_max_rel_l2 =
            dense_gemv_max_rel_l2.max(rel_l2_f32(&gpu_bfb[m * dg_r..(m + 1) * dg_r], &ref_row));
    }

    kernels.launch_f16_gemv_batch(
        d_dg_f16.as_device_ptr(),
        d_bf_xb.as_device_ptr(),
        d_bf_ob.as_device_ptr(),
        bf_m,
        dg_r,
        dg_c,
    )?;
    d_bf_ob.download_async(&mut gpu_bfb, kernels.compute_stream())?;
    kernels.sync_all()?;
    for m in 0..bf_m {
        let mut ref_row = vec![0.0f32; dg_r];
        for r in 0..dg_r {
            for c in 0..dg_c {
                ref_row[r] += f16_bits_to_f32(dg_w_f16[r * dg_c + c]) * bf_xb[m * dg_c + c];
            }
        }
        dense_gemv_max_rel_l2 =
            dense_gemv_max_rel_l2.max(rel_l2_f32(&gpu_bfb[m * dg_r..(m + 1) * dg_r], &ref_row));
    }

    let fp8_xb: Vec<f32> = (0..bf_m * fp8_c)
        .map(|i| ((i as f32) * 0.13 + 0.2).cos())
        .collect();
    let d_fp8_xb = kernels.context().alloc_bytes(fp8_xb.len() * 4)?;
    let d_fp8_ob = kernels.context().alloc_bytes(bf_m * fp8_r * 4)?;
    d_fp8_xb.upload_async(&fp8_xb, kernels.compute_stream())?;
    kernels.launch_fp8_e4m3_b128_gemv_batch(
        d_fp8_w.as_device_ptr(),
        d_fp8_s.as_device_ptr(),
        d_fp8_xb.as_device_ptr(),
        d_fp8_ob.as_device_ptr(),
        bf_m,
        fp8_r,
        fp8_c,
    )?;
    let mut gpu_fp8b = vec![0.0f32; bf_m * fp8_r];
    d_fp8_ob.download_async(&mut gpu_fp8b, kernels.compute_stream())?;
    kernels.sync_all()?;
    for m in 0..bf_m {
        let mut ref_row = vec![0.0f32; fp8_r];
        fp8_e4m3_block128_matvec_scalar(
            &fp8_w,
            &fp8_s,
            fp8_r,
            fp8_c,
            &fp8_xb[m * fp8_c..(m + 1) * fp8_c],
            &mut ref_row,
        )?;
        dense_gemv_max_rel_l2 =
            dense_gemv_max_rel_l2.max(rel_l2_f32(&gpu_fp8b[m * fp8_r..(m + 1) * fp8_r], &ref_row));
    }

    let i8_xb: Vec<f32> = (0..bf_m * i8_c)
        .map(|i| ((i as f32) * 0.11 + 0.4).sin())
        .collect();
    let d_i8_xb = kernels.context().alloc_bytes(i8_xb.len() * 4)?;
    let d_i8_ob = kernels.context().alloc_bytes(bf_m * i8_r * 4)?;
    d_i8_xb.upload_async(&i8_xb, kernels.compute_stream())?;
    kernels.launch_int8_g64_gemv_batch(
        d_i8_w.as_device_ptr(),
        d_i8_s.as_device_ptr(),
        d_i8_xb.as_device_ptr(),
        d_i8_ob.as_device_ptr(),
        bf_m,
        i8_r,
        i8_c,
    )?;
    let mut gpu_i8b = vec![0.0f32; bf_m * i8_r];
    d_i8_ob.download_async(&mut gpu_i8b, kernels.compute_stream())?;
    kernels.sync_all()?;
    for m in 0..bf_m {
        let mut ref_row = vec![0.0f32; i8_r];
        int8_g64_matvec_scalar(
            &i8_w,
            &i8_s,
            i8_r,
            i8_c,
            &i8_xb[m * i8_c..(m + 1) * i8_c],
            &mut ref_row,
        )?;
        dense_gemv_max_rel_l2 =
            dense_gemv_max_rel_l2.max(rel_l2_f32(&gpu_i8b[m * i8_r..(m + 1) * i8_r], &ref_row));
    }

    let mx_xb: Vec<f32> = (0..bf_m * mx_c)
        .map(|i| ((i as f32) * 0.15 + 0.3).cos())
        .collect();
    let d_mx_xb = kernels.context().alloc_bytes(mx_xb.len() * 4)?;
    let d_mx_ob = kernels.context().alloc_bytes(bf_m * mx_r * 4)?;
    d_mx_xb.upload_async(&mx_xb, kernels.compute_stream())?;
    kernels.launch_mxfp8_g32_gemv_batch(
        d_mx_w.as_device_ptr(),
        d_mx_s.as_device_ptr(),
        d_mx_xb.as_device_ptr(),
        d_mx_ob.as_device_ptr(),
        bf_m,
        mx_r,
        mx_c,
    )?;
    let mut gpu_mxb = vec![0.0f32; bf_m * mx_r];
    d_mx_ob.download_async(&mut gpu_mxb, kernels.compute_stream())?;
    kernels.sync_all()?;
    for m in 0..bf_m {
        let mut ref_row = vec![0.0f32; mx_r];
        mxfp8_matvec_scalar(
            &mx_w,
            &mx_e8m0,
            mx_r,
            mx_c,
            &mx_xb[m * mx_c..(m + 1) * mx_c],
            &mut ref_row,
        )?;
        dense_gemv_max_rel_l2 =
            dense_gemv_max_rel_l2.max(rel_l2_f32(&gpu_mxb[m * mx_r..(m + 1) * mx_r], &ref_row));
    }

    if !dense_gemv_max_rel_l2.is_finite() || dense_gemv_max_rel_l2 > 1e-4 {
        return Err(format!(
            "dense BF16/F16/F32/FP8/INT8/MXFP8 GEMV kernels rel_l2={dense_gemv_max_rel_l2:.3e} > 1e-4"
        ));
    }

    let mut recon_aux_max_rel_l2 = 0.0f64;
    let d_fp8_rec = kernels.context().alloc_bytes(fp8_r * fp8_c * 2)?;
    kernels.launch_fp8_e4m3_b128_reconstruct_f16(
        d_fp8_w.as_device_ptr(),
        d_fp8_s.as_device_ptr(),
        d_fp8_rec.as_device_ptr(),
        fp8_r,
        fp8_c,
    )?;
    let mut fp8_rec_u16 = vec![0u16; fp8_r * fp8_c];
    d_fp8_rec.download_async(&mut fp8_rec_u16, kernels.compute_stream())?;
    kernels.sync_all()?;
    let fp8_rec_f32: Vec<f32> = fp8_rec_u16.iter().map(|&u| f16_bits_to_f32(u)).collect();
    let fp8_scols = fp8_c.div_ceil(128);
    let mut fp8_exp_f32 = vec![0.0f32; fp8_r * fp8_c];
    for r in 0..fp8_r {
        for c in 0..fp8_c {
            let s = fp8_s[(r / 128) * fp8_scols + (c / 128)];
            fp8_exp_f32[r * fp8_c + c] =
                f16_bits_to_f32(f32_to_f16_rne(E4M3_TO_F32[fp8_w[r * fp8_c + c] as usize] * s));
        }
    }
    recon_aux_max_rel_l2 = recon_aux_max_rel_l2.max(rel_l2_f32(&fp8_rec_f32, &fp8_exp_f32));

    let d_i8_rec = kernels.context().alloc_bytes(i8_r * i8_c * 2)?;
    kernels.launch_int8_g64_reconstruct_f16(
        d_i8_w.as_device_ptr(),
        d_i8_s.as_device_ptr(),
        d_i8_rec.as_device_ptr(),
        i8_r,
        i8_c,
    )?;
    let mut i8_rec_u16 = vec![0u16; i8_r * i8_c];
    d_i8_rec.download_async(&mut i8_rec_u16, kernels.compute_stream())?;
    kernels.sync_all()?;
    let i8_rec_f32: Vec<f32> = i8_rec_u16.iter().map(|&u| f16_bits_to_f32(u)).collect();
    let i8_ng = i8_c / 64;
    let mut i8_exp_f32 = vec![0.0f32; i8_r * i8_c];
    for r in 0..i8_r {
        for c in 0..i8_c {
            let s = f16_bits_to_f32(i8_s[r * i8_ng + (c / 64)]);
            i8_exp_f32[r * i8_c + c] =
                f16_bits_to_f32(f32_to_f16_rne((i8_w[r * i8_c + c] as f32) * s));
        }
    }
    recon_aux_max_rel_l2 = recon_aux_max_rel_l2.max(rel_l2_f32(&i8_rec_f32, &i8_exp_f32));

    let d_mx_rec = kernels.context().alloc_bytes(mx_r * mx_c * 2)?;
    kernels.launch_mxfp8_g32_reconstruct_f16(
        d_mx_w.as_device_ptr(),
        d_mx_s.as_device_ptr(),
        d_mx_rec.as_device_ptr(),
        mx_r,
        mx_c,
    )?;
    let mut mx_rec_u16 = vec![0u16; mx_r * mx_c];
    d_mx_rec.download_async(&mut mx_rec_u16, kernels.compute_stream())?;
    kernels.sync_all()?;
    let mx_rec_f32: Vec<f32> = mx_rec_u16.iter().map(|&u| f16_bits_to_f32(u)).collect();
    let mx_ng = mx_c / 32;
    let mut mx_exp_f32 = vec![0.0f32; mx_r * mx_c];
    for r in 0..mx_r {
        for c in 0..mx_c {
            let s = E8M0_TO_F32[mx_e8m0[r * mx_ng + (c / 32)] as usize];
            mx_exp_f32[r * mx_c + c] =
                f16_bits_to_f32(f32_to_f16_rne(E4M3_TO_F32[mx_w[r * mx_c + c] as usize] * s));
        }
    }
    recon_aux_max_rel_l2 = recon_aux_max_rel_l2.max(rel_l2_f32(&mx_rec_f32, &mx_exp_f32));

    let d_conv_f16 = kernels.context().alloc_bytes(dg_w_bf16.len() * 2)?;
    kernels.launch_bf16_to_f16_reconstruct(
        d_dg_bf.as_device_ptr(),
        d_conv_f16.as_device_ptr(),
        dg_w_bf16.len(),
    )?;
    let mut bf_to_f16 = vec![0u16; dg_w_bf16.len()];
    d_conv_f16.download_async(&mut bf_to_f16, kernels.compute_stream())?;
    kernels.sync_all()?;
    for (idx, (&g, &b)) in bf_to_f16.iter().zip(dg_w_bf16.iter()).enumerate() {
        let exp = f32_to_f16_rne(bf16_u16_to_f32(b));
        if g != exp {
            return Err(format!(
                "k_bf16_to_f16_reconstruct mismatch at {idx}: got=0x{g:04x} exp=0x{exp:04x}"
            ));
        }
    }
    kernels.launch_f32_to_f16_convert(
        d_dg_f32.as_device_ptr(),
        d_conv_f16.as_device_ptr(),
        dg_w_f32.len(),
    )?;
    let mut f32_to_f16 = vec![0u16; dg_w_f32.len()];
    d_conv_f16.download_async(&mut f32_to_f16, kernels.compute_stream())?;
    kernels.sync_all()?;
    for (idx, (&g, &v)) in f32_to_f16.iter().zip(dg_w_f32.iter()).enumerate() {
        let exp = f32_to_f16_rne(v);
        if g != exp {
            return Err(format!(
                "k_f32_to_f16_convert mismatch at {idx}: got=0x{g:04x} exp=0x{exp:04x}"
            ));
        }
    }
    if !recon_aux_max_rel_l2.is_finite() || recon_aux_max_rel_l2 > 1e-4 {
        return Err(format!(
            "aux FP8/Int8/MxFp8 reconstruct_f16 rel_l2={recon_aux_max_rel_l2:.3e} > 1e-4"
        ));
    }

    let vn = 128usize;
    let va: Vec<f32> = (0..vn).map(|i| (i as f32) * 0.1).collect();
    let vb: Vec<f32> = (0..vn).map(|i| ((i as f32) * 0.2).sin()).collect();
    let d_va = kernels.context().alloc_bytes(vn * 4)?;
    let d_vb = kernels.context().alloc_bytes(vn * 4)?;
    d_va.upload_async(&va, kernels.compute_stream())?;
    d_vb.upload_async(&vb, kernels.compute_stream())?;
    kernels.launch_vec_add_f32(d_va.as_device_ptr(), d_vb.as_device_ptr(), vn)?;
    kernels.launch_vec_scale_add_f32(d_va.as_device_ptr(), d_vb.as_device_ptr(), 0.75, vn)?;
    let mut v_gpu = vec![0.0f32; vn];
    d_va.download_async(&mut v_gpu, kernels.compute_stream())?;
    kernels.sync_all()?;
    let v_ref: Vec<f32> = (0..vn).map(|i| va[i] + 1.75 * vb[i]).collect();
    if rel_l2_f32(&v_gpu, &v_ref) > 1e-5 {
        return Err("k_glm53_vec_{add,scale_add}_f32 parity mismatch".to_string());
    }

    let vc: Vec<f32> = (0..vn).map(|i| ((i as f32) * 0.31).cos() * 0.5).collect();
    let d_vc = kernels.context().alloc_bytes(vn * 4)?;
    d_va.upload_async(&va, kernels.compute_stream())?;
    d_vc.upload_async(&vc, kernels.compute_stream())?;
    kernels.launch_vec_add2_f32(
        d_va.as_device_ptr(),
        d_vb.as_device_ptr(),
        d_vc.as_device_ptr(),
        vn,
    )?;
    d_va.download_async(&mut v_gpu, kernels.compute_stream())?;
    kernels.sync_all()?;
    let v2_ref: Vec<f32> = (0..vn).map(|i| va[i] + vb[i] + vc[i]).collect();
    if rel_l2_f32(&v_gpu, &v2_ref) > 1e-5 {
        return Err("k_glm53_vec_add2_f32 parity mismatch".to_string());
    }

    let sc_k = 3usize;
    let sc_outs: Vec<f32> = (0..sc_k * vn)
        .map(|i| ((i as f32) * 0.13).cos())
        .collect();
    let sc_w = vec![0.4f32, 0.35, 0.25];
    let d_sc_e = kernels.context().alloc_bytes(sc_outs.len() * 4)?;
    let d_sc_w = kernels.context().alloc_bytes(sc_w.len() * 4)?;
    d_sc_e.upload_async(&sc_outs, kernels.compute_stream())?;
    d_sc_w.upload_async(&sc_w, kernels.compute_stream())?;
    d_va.upload_async(&va, kernels.compute_stream())?;
    kernels.launch_vcache_swiglu_scatter(
        d_sc_e.as_device_ptr(),
        d_sc_w.as_device_ptr(),
        d_va.as_device_ptr(),
        sc_k,
        vn,
    )?;
    d_va.download_async(&mut v_gpu, kernels.compute_stream())?;
    kernels.sync_all()?;
    let sc_ref: Vec<f32> = (0..vn)
        .map(|i| {
            va[i]
                + sc_w[0] * sc_outs[i]
                + sc_w[1] * sc_outs[vn + i]
                + sc_w[2] * sc_outs[2 * vn + i]
        })
        .collect();
    if rel_l2_f32(&v_gpu, &sc_ref) > 1e-5 {
        return Err("k_glm53_vcache_swiglu_scatter parity mismatch".to_string());
    }

    let r_ne = 256usize;
    let r_tk = 8usize;
    let r_logits: Vec<f32> = (0..r_ne)
        .map(|i| ((i as f32) * 0.37 - 1.1).sin() * 2.5)
        .collect();
    let r_bias: Vec<f32> = (0..r_ne).map(|i| ((i as f32) * 0.19).cos() * 0.15).collect();
    let r_ref = route_sigmoid_bias(&r_logits, Some(&r_bias), r_tk, true, 2.5)?;
    let d_rl = kernels.context().alloc_bytes(r_ne * 4)?;
    let d_rb = kernels.context().alloc_bytes(r_ne * 4)?;
    let d_ri = kernels.context().alloc_bytes(r_tk * 4)?;
    let d_rw = kernels.context().alloc_bytes(r_tk * 4)?;
    d_rl.upload_async(&r_logits, kernels.compute_stream())?;
    d_rb.upload_async(&r_bias, kernels.compute_stream())?;
    kernels.launch_router_sigmoid_bias_topk(
        d_rl.as_device_ptr(),
        d_rb.as_device_ptr(),
        r_ne,
        r_tk,
        true,
        2.5,
        d_ri.as_device_ptr(),
        d_rw.as_device_ptr(),
    )?;
    let mut gpu_ri = vec![0i32; r_tk];
    let mut gpu_rw = vec![0.0f32; r_tk];
    d_ri.download_async(&mut gpu_ri, kernels.compute_stream())?;
    d_rw.download_async(&mut gpu_rw, kernels.compute_stream())?;
    kernels.sync_all()?;
    let ref_ids: Vec<i32> = r_ref.iter().map(|&(id, _)| id as i32).collect();
    let ref_wts: Vec<f32> = r_ref.iter().map(|&(_, w)| w).collect();
    if gpu_ri != ref_ids {
        return Err(format!(
            "k_glm53_router_sigmoid_bias_topk ids mismatch gpu={gpu_ri:?} ref={ref_ids:?}"
        ));
    }
    let router_rel_l2 = rel_l2_f32(&gpu_rw, &ref_wts);
    if !router_rel_l2.is_finite() || router_rel_l2 > 1e-4 {
        return Err(format!(
            "k_glm53_router_sigmoid_bias_topk weights rel_l2={router_rel_l2:.3e} > 1e-4"
        ));
    }

    {
        let tie_tk = 10usize;
        let mut tie_logits = vec![-1.0f32; r_ne];
        let tie_bias = vec![0.25f32; r_ne];
        for &idx in &[255usize, 192, 128, 64, 33, 32, 31, 17, 16, 5, 4, 2, 1, 0] {
            tie_logits[idx] = 1.75f32;
        }
        tie_logits[200] = 2.5f32;
        tie_logits[7] = 2.5f32;
        let tie_ref = route_sigmoid_bias(&tie_logits, Some(&tie_bias), tie_tk, true, 2.5)?;
        let d_ti = kernels.context().alloc_bytes(tie_tk * 4)?;
        let d_tw = kernels.context().alloc_bytes(tie_tk * 4)?;
        d_rl.upload_async(&tie_logits, kernels.compute_stream())?;
        d_rb.upload_async(&tie_bias, kernels.compute_stream())?;
        kernels.launch_router_sigmoid_bias_topk(
            d_rl.as_device_ptr(),
            d_rb.as_device_ptr(),
            r_ne,
            tie_tk,
            true,
            2.5,
            d_ti.as_device_ptr(),
            d_tw.as_device_ptr(),
        )?;
        let mut gpu_ti = vec![0i32; tie_tk];
        let mut gpu_tw = vec![0.0f32; tie_tk];
        d_ti.download_async(&mut gpu_ti, kernels.compute_stream())?;
        d_tw.download_async(&mut gpu_tw, kernels.compute_stream())?;
        kernels.sync_all()?;
        let ref_tids: Vec<i32> = tie_ref.iter().map(|&(id, _)| id as i32).collect();
        let ref_twts: Vec<f32> = tie_ref.iter().map(|&(_, w)| w).collect();
        if gpu_ti != ref_tids {
            return Err(format!(
                "k_glm53_router_sigmoid_bias_topk tie-break ids mismatch gpu={gpu_ti:?} ref={ref_tids:?}"
            ));
        }
        let tie_err = rel_l2_f32(&gpu_tw, &ref_twts);
        if !tie_err.is_finite() || tie_err > 1e-4 {
            return Err(format!(
                "k_glm53_router_sigmoid_bias_topk tie-break weights rel_l2={tie_err:.3e} > 1e-4"
            ));
        }
    }

    let nh = 4usize;
    let qn_d = 32usize;
    let rp_d = 16usize;
    let v_d = 32usize;
    let q_all_host: Vec<f32> = (0..nh * (qn_d + rp_d))
        .map(|i| ((i as f32) * 0.13).sin())
        .collect();
    let d_qa = kernels.context().alloc_bytes(q_all_host.len() * 4)?;
    let d_qp = kernels.context().alloc_bytes(nh * rp_d * 4)?;
    d_qa.upload_async(&q_all_host, kernels.compute_stream())?;
    kernels.launch_extract_q_pe_f32(d_qa.as_device_ptr(), d_qp.as_device_ptr(), nh, qn_d, rp_d)?;
    let mut gpu_qp = vec![0.0f32; nh * rp_d];
    d_qp.download_async(&mut gpu_qp, kernels.compute_stream())?;
    kernels.sync_all()?;
    for h in 0..nh {
        for r in 0..rp_d {
            let exp = q_all_host[h * (qn_d + rp_d) + qn_d + r];
            if gpu_qp[h * rp_d + r].to_bits() != exp.to_bits() {
                return Err("k_glm53_extract_q_pe_f32 exact mismatch".to_string());
            }
        }
    }

    let k_sp: Vec<f32> = (0..nh * qn_d).map(|i| (i as f32) * 0.05).collect();
    let v_sp: Vec<f32> = (0..nh * v_d).map(|i| -(i as f32) * 0.03).collect();
    let d_ksp = kernels.context().alloc_bytes(k_sp.len() * 4)?;
    let d_vsp = kernels.context().alloc_bytes(v_sp.len() * 4)?;
    let d_isp = kernels.context().alloc_bytes(nh * (qn_d + v_d) * 4)?;
    d_ksp.upload_async(&k_sp, kernels.compute_stream())?;
    d_vsp.upload_async(&v_sp, kernels.compute_stream())?;
    kernels.launch_interleave_kv_split_f32(
        d_ksp.as_device_ptr(),
        d_vsp.as_device_ptr(),
        d_isp.as_device_ptr(),
        nh,
        qn_d,
        v_d,
    )?;
    let mut gpu_isp = vec![0.0f32; nh * (qn_d + v_d)];
    d_isp.download_async(&mut gpu_isp, kernels.compute_stream())?;
    kernels.sync_all()?;
    for h in 0..nh {
        for r in 0..qn_d {
            if gpu_isp[h * (qn_d + v_d) + r].to_bits() != k_sp[h * qn_d + r].to_bits() {
                return Err("k_glm53_interleave_kv_split_f32 k mismatch".to_string());
            }
        }
        for r in 0..v_d {
            if gpu_isp[h * (qn_d + v_d) + qn_d + r].to_bits() != v_sp[h * v_d + r].to_bits() {
                return Err("k_glm53_interleave_kv_split_f32 v mismatch".to_string());
            }
        }
    }

    let kv_r = 64usize;
    let n_seq = 4usize;
    let d_kv_q8 = kernels.context().alloc_bytes(n_seq * kv_r)?;
    let d_kv_sc = kernels.context().alloc_bytes(n_seq * (kv_r / 32) * 4)?;
    let d_kpe_c = kernels.context().alloc_bytes(n_seq * rp_d * 4)?;
    let d_lat_in = kernels.context().alloc_bytes(kv_r * 4)?;
    let d_kpe_in = kernels.context().alloc_bytes(rp_d * 4)?;
    let mut kv_lats = Vec::new();
    let mut kpes = Vec::new();
    for pos in 0..n_seq {
        let lat: Vec<f32> = (0..kv_r)
            .map(|i| (((pos * 31 + i) as f32) * 0.17).sin() * 1.2)
            .collect();
        let kp: Vec<f32> = (0..rp_d)
            .map(|i| (((pos * 19 + i) as f32) * 0.23).cos() * 0.8)
            .collect();
        d_lat_in.upload_async(&lat, kernels.compute_stream())?;
        d_kpe_in.upload_async(&kp, kernels.compute_stream())?;
        kernels.launch_mla_kv_q8_store(
            d_lat_in.as_device_ptr(),
            d_kpe_in.as_device_ptr(),
            d_kv_q8.as_device_ptr(),
            d_kv_sc.as_device_ptr(),
            d_kpe_c.as_device_ptr(),
            pos,
            kv_r,
            rp_d,
        )?;
        kv_lats.push(lat);
        kpes.push(kp);
    }
    let sel_ids = [0i32, 1, 2, 3];
    let d_sel = kernels.context().alloc_bytes(sel_ids.len() * 4)?;
    let d_deq = kernels.context().alloc_bytes(n_seq * kv_r * 4)?;
    d_sel.upload_async(&sel_ids, kernels.compute_stream())?;
    kernels.launch_mla_kv_q8_dequant_batch(
        d_kv_q8.as_device_ptr(),
        d_kv_sc.as_device_ptr(),
        d_sel.as_device_ptr(),
        n_seq,
        d_deq.as_device_ptr(),
        kv_r,
    )?;
    let mut deq_gpu = vec![0.0f32; n_seq * kv_r];
    d_deq.download_async(&mut deq_gpu, kernels.compute_stream())?;
    kernels.sync_all()?;
    for pos in 0..n_seq {
        let deq_err = rel_l2_f32(&deq_gpu[pos * kv_r..(pos + 1) * kv_r], &kv_lats[pos]);
        if !deq_err.is_finite() || deq_err > 2e-2 {
            return Err(format!("k_glm53_mla_kv_q8_dequant_batch rel_l2={deq_err:.3e} > 2e-2"));
        }
    }

    let q_abs_h: Vec<f32> = (0..nh * kv_r).map(|i| ((i as f32) * 0.11).sin()).collect();
    let d_qabs = kernels.context().alloc_bytes(q_abs_h.len() * 4)?;
    let d_lat_out = kernels.context().alloc_bytes(nh * kv_r * 4)?;
    d_qabs.upload_async(&q_abs_h, kernels.compute_stream())?;
    let kq_sc = 1.0f32 / ((qn_d + rp_d) as f32).sqrt();
    kernels.launch_mla_q8_attn_decode(
        d_qabs.as_device_ptr(),
        d_qp.as_device_ptr(),
        d_kv_q8.as_device_ptr(),
        d_kv_sc.as_device_ptr(),
        d_kpe_c.as_device_ptr(),
        d_sel.as_device_ptr(),
        n_seq,
        d_lat_out.as_device_ptr(),
        nh,
        kv_r,
        rp_d,
        kq_sc,
    )?;
    let mut gpu_q8_attn = vec![0.0f32; nh * kv_r];
    d_lat_out.download_async(&mut gpu_q8_attn, kernels.compute_stream())?;
    kernels.sync_all()?;
    let mut ref_q8_attn = vec![0.0f32; nh * kv_r];
    for h in 0..nh {
        let mut scores = vec![0.0f64; n_seq];
        let mut mx = f64::NEG_INFINITY;
        for t in 0..n_seq {
            let mut dot = 0.0f64;
            for r in 0..kv_r {
                dot += (q_abs_h[h * kv_r + r] as f64) * (deq_gpu[t * kv_r + r] as f64);
            }
            for r in 0..rp_d {
                dot += (gpu_qp[h * rp_d + r] as f64) * (kpes[t][r] as f64);
            }
            scores[t] = dot * (kq_sc as f64);
            mx = mx.max(scores[t]);
        }
        let mut sum_e = 0.0f64;
        for t in 0..n_seq {
            let w = (scores[t] - mx).exp();
            sum_e += w;
            for r in 0..kv_r {
                ref_q8_attn[h * kv_r + r] += (w as f32) * deq_gpu[t * kv_r + r];
            }
        }
        for r in 0..kv_r {
            ref_q8_attn[h * kv_r + r] /= sum_e as f32;
        }
    }
    let mla_q8_rel_l2 = rel_l2_f32(&gpu_q8_attn, &ref_q8_attn);
    if !mla_q8_rel_l2.is_finite() || mla_q8_rel_l2 > 1e-4 {
        return Err(format!(
            "k_glm53_mla_q8_attn_decode rel_l2={mla_q8_rel_l2:.3e} > 1e-4"
        ));
    }

    let kv_exp_tok = nh * (qn_d + v_d);
    let sel_kv_exp: Vec<f32> = (0..n_seq * kv_exp_tok)
        .map(|i| ((i as f32) * 0.07).cos() * 0.6)
        .collect();
    let d_skv = kernels.context().alloc_bytes(sel_kv_exp.len() * 4)?;
    let d_concat = kernels.context().alloc_bytes(nh * v_d * 4)?;
    d_skv.upload_async(&sel_kv_exp, kernels.compute_stream())?;
    kernels.launch_mla_expanded_attn_decode(
        d_qa.as_device_ptr(),
        d_qp.as_device_ptr(),
        d_skv.as_device_ptr(),
        d_kpe_c.as_device_ptr(),
        d_sel.as_device_ptr(),
        n_seq,
        d_concat.as_device_ptr(),
        nh,
        qn_d,
        rp_d,
        v_d,
        kq_sc,
    )?;
    let mut gpu_exp_attn = vec![0.0f32; nh * v_d];
    d_concat.download_async(&mut gpu_exp_attn, kernels.compute_stream())?;
    kernels.sync_all()?;
    let mut ref_exp_attn = vec![0.0f32; nh * v_d];
    for h in 0..nh {
        let mut scores = vec![0.0f64; n_seq];
        let mut mx = f64::NEG_INFINITY;
        for t in 0..n_seq {
            let kn_off = t * kv_exp_tok + h * (qn_d + v_d);
            let mut dot = 0.0f64;
            for r in 0..qn_d {
                dot += (q_all_host[h * (qn_d + rp_d) + r] as f64) * (sel_kv_exp[kn_off + r] as f64);
            }
            for r in 0..rp_d {
                dot += (gpu_qp[h * rp_d + r] as f64) * (kpes[t][r] as f64);
            }
            scores[t] = dot * (kq_sc as f64);
            mx = mx.max(scores[t]);
        }
        let mut sum_e = 0.0f64;
        for t in 0..n_seq {
            let w = (scores[t] - mx).exp();
            sum_e += w;
            let v_off = t * kv_exp_tok + h * (qn_d + v_d) + qn_d;
            for d in 0..v_d {
                ref_exp_attn[h * v_d + d] += (w as f32) * sel_kv_exp[v_off + d];
            }
        }
        for d in 0..v_d {
            ref_exp_attn[h * v_d + d] /= sum_e as f32;
        }
    }
    let mla_expanded_rel_l2 = rel_l2_f32(&gpu_exp_attn, &ref_exp_attn);
    if !mla_expanded_rel_l2.is_finite() || mla_expanded_rel_l2 > 1e-4 {
        return Err(format!(
            "k_glm53_mla_expanded_attn_decode rel_l2={mla_expanded_rel_l2:.3e} > 1e-4"
        ));
    }

    let d_kv_q8_c = kernels.context().alloc_bytes(n_seq * kv_r)?;
    let d_kv_sc_f16 = kernels.context().alloc_bytes(n_seq * (kv_r / 32) * 2)?;
    let d_kpe_f16 = kernels.context().alloc_bytes(n_seq * rp_d * 2)?;
    for pos in 0..n_seq {
        d_lat_in.upload_async(&kv_lats[pos], kernels.compute_stream())?;
        d_kpe_in.upload_async(&kpes[pos], kernels.compute_stream())?;
        kernels.launch_mla_kv_q8_f16kpe_store(
            d_lat_in.as_device_ptr(),
            d_kpe_in.as_device_ptr(),
            d_kv_q8_c.as_device_ptr(),
            d_kv_sc_f16.as_device_ptr(),
            d_kpe_f16.as_device_ptr(),
            pos,
            kv_r,
            rp_d,
        )?;
    }
    let w_head_s = qn_d + v_d;
    let w_kv_f16: Vec<u16> = (0..nh * w_head_s * kv_r)
        .map(|i| f32_to_f16_rne((((i * 13 + 7) as f32) * 0.03).sin() * 0.25))
        .collect();
    let d_w_kv_f16 = kernels.context().alloc_bytes(w_kv_f16.len() * 2)?;
    d_w_kv_f16.upload_async(&w_kv_f16, kernels.compute_stream())?;
    kernels.launch_mla_absorb_q_f16(
        d_qa.as_device_ptr(),
        d_w_kv_f16.as_device_ptr(),
        d_qabs.as_device_ptr(),
        nh,
        qn_d,
        rp_d,
        w_head_s,
        kv_r,
    )?;
    let mut gpu_qabs = vec![0.0f32; nh * kv_r];
    d_qabs.download_async(&mut gpu_qabs, kernels.compute_stream())?;
    kernels.sync_all()?;
    let mut ref_qabs = vec![0.0f32; nh * kv_r];
    for h in 0..nh {
        for r in 0..kv_r {
            let mut acc = 0.0f64;
            for d in 0..qn_d {
                let qv = q_all_host[h * (qn_d + rp_d) + d] as f64;
                let wv = f16_bits_to_f32(w_kv_f16[(h * w_head_s + d) * kv_r + r]) as f64;
                acc += qv * wv;
            }
            ref_qabs[h * kv_r + r] = acc as f32;
        }
    }
    let absorb_err = rel_l2_f32(&gpu_qabs, &ref_qabs);
    if !absorb_err.is_finite() || absorb_err > 1e-4 {
        return Err(format!("k_glm53_mla_absorb_q_f16 rel_l2={absorb_err:.3e} > 1e-4"));
    }

    kernels.launch_mla_q8_f16kpe_attn_decode(
        d_qabs.as_device_ptr(),
        d_qp.as_device_ptr(),
        d_kv_q8_c.as_device_ptr(),
        d_kv_sc_f16.as_device_ptr(),
        d_kpe_f16.as_device_ptr(),
        d_sel.as_device_ptr(),
        n_seq,
        d_lat_out.as_device_ptr(),
        nh,
        kv_r,
        rp_d,
        kq_sc,
    )?;
    let mut gpu_abs_lat = vec![0.0f32; nh * kv_r];
    d_lat_out.download_async(&mut gpu_abs_lat, kernels.compute_stream())?;
    kernels.launch_mla_project_v_f16(
        d_w_kv_f16.as_device_ptr(),
        d_lat_out.as_device_ptr(),
        d_concat.as_device_ptr(),
        nh,
        v_d,
        w_head_s,
        qn_d,
        kv_r,
    )?;
    let mut gpu_proj_v = vec![0.0f32; nh * v_d];
    d_concat.download_async(&mut gpu_proj_v, kernels.compute_stream())?;
    kernels.sync_all()?;

    let mut ref_proj_v = vec![0.0f32; nh * v_d];
    for h in 0..nh {
        for v in 0..v_d {
            let mut acc = 0.0f64;
            for r in 0..kv_r {
                let wv = f16_bits_to_f32(w_kv_f16[(h * w_head_s + qn_d + v) * kv_r + r]) as f64;
                acc += wv * (gpu_abs_lat[h * kv_r + r] as f64);
            }
            ref_proj_v[h * v_d + v] = acc as f32;
        }
    }
    let proj_v_err = rel_l2_f32(&gpu_proj_v, &ref_proj_v);
    if !proj_v_err.is_finite() || proj_v_err > 1e-4 {
        return Err(format!("k_glm53_mla_project_v_f16 rel_l2={proj_v_err:.3e} > 1e-4"));
    }

    let mut ref_abs_out = vec![0.0f32; nh * kv_r];
    for h in 0..nh {
        let mut sc = vec![0.0f64; n_seq];
        let mut mx = f64::NEG_INFINITY;
        for t in 0..n_seq {
            let mut dot = 0.0f64;
            for r in 0..kv_r {
                dot += (ref_qabs[h * kv_r + r] as f64) * (kv_lats[t][r] as f64);
            }
            for r in 0..rp_d {
                dot += (gpu_qp[h * rp_d + r] as f64) * (kpes[t][r] as f64);
            }
            sc[t] = dot * (kq_sc as f64);
            mx = mx.max(sc[t]);
        }
        let mut den = 0.0f64;
        for t in 0..n_seq {
            let w = (sc[t] - mx).exp();
            den += w;
            for r in 0..kv_r {
                ref_abs_out[h * kv_r + r] += (w as f32) * kv_lats[t][r];
            }
        }
        for r in 0..kv_r {
            ref_abs_out[h * kv_r + r] /= den as f32;
        }
    }
    let abs_q8_err = rel_l2_f32(&gpu_abs_lat, &ref_abs_out);
    if !abs_q8_err.is_finite() || abs_q8_err > 2e-2 {
        return Err(format!(
            "k_glm53_mla_q8_f16kpe_attn_decode rel_l2={abs_q8_err:.3e} > 2e-2"
        ));
    }

    let idx_h = 4usize;
    let idx_d = 64usize;
    let iq_h: Vec<f32> = (0..idx_h * idx_d)
        .map(|i| ((i as f32) * 0.13 + 0.1).sin())
        .collect();
    let iw_h: Vec<f32> = (0..idx_h).map(|i| 0.5 + 0.2 * (i as f32)).collect();
    let d_iq = kernels.context().alloc_bytes(iq_h.len() * 4)?;
    let d_iw = kernels.context().alloc_bytes(iw_h.len() * 4)?;
    let d_ik_in = kernels.context().alloc_bytes(idx_d * 4)?;
    let d_ik_q8 = kernels.context().alloc_bytes(n_seq * idx_d)?;
    let d_ik_sc = kernels.context().alloc_bytes(n_seq * (idx_d / 32) * 2)?;
    let d_isc = kernels.context().alloc_bytes(n_seq * 4)?;
    d_iq.upload_async(&iq_h, kernels.compute_stream())?;
    d_iw.upload_async(&iw_h, kernels.compute_stream())?;
    let mut ik_vecs = Vec::new();
    for pos in 0..n_seq {
        let kv: Vec<f32> = (0..idx_d)
            .map(|i| (((pos * 23 + i) as f32) * 0.19).cos() * 0.9)
            .collect();
        d_ik_in.upload_async(&kv, kernels.compute_stream())?;
        kernels.launch_idx_k_q8_store(
            d_ik_in.as_device_ptr(),
            d_ik_q8.as_device_ptr(),
            d_ik_sc.as_device_ptr(),
            pos,
            idx_d,
        )?;
        ik_vecs.push(kv);
    }
    kernels.launch_indexer_score_q8(
        d_iq.as_device_ptr(),
        d_ik_q8.as_device_ptr(),
        d_ik_sc.as_device_ptr(),
        d_iw.as_device_ptr(),
        d_isc.as_device_ptr(),
        n_seq,
        idx_h,
        idx_d,
    )?;
    let mut gpu_isc = vec![0.0f32; n_seq];
    d_isc.download_async(&mut gpu_isc, kernels.compute_stream())?;
    kernels.sync_all()?;
    let mut ref_isc = vec![0.0f32; n_seq];
    let isc_scale = 1.0f64 / ((idx_h * idx_d) as f64).sqrt();
    for pos in 0..n_seq {
        let mut s = 0.0f64;
        for h in 0..idx_h {
            let mut dot = 0.0f64;
            for d in 0..idx_d {
                dot += (iq_h[h * idx_d + d] as f64) * (ik_vecs[pos][d] as f64);
            }
            if dot > 0.0 {
                s += dot * (iw_h[h] as f64) * isc_scale;
            }
        }
        ref_isc[pos] = s as f32;
    }
    let idx_q8_err = rel_l2_f32(&gpu_isc, &ref_isc);
    if !idx_q8_err.is_finite() || idx_q8_err > 3e-2 {
        return Err(format!("k_glm53_indexer_score_q8 rel_l2={idx_q8_err:.3e} > 3e-2"));
    }

    let pf = Glm53PrefillPipeline::new(&kernels, 64, 32, 256 * 1024)?;
    let gm_m = 8usize;
    let gm_tr = synthetic_trellis_bytes(k, n, 4, 77)?;
    let gm_suh: Vec<f32> = (0..k).map(|i| if (i & 1) == 0 { 1.0 } else { -1.0 }).collect();
    let gm_svh: Vec<f32> = (0..n).map(|i| 0.5 + 0.002 * (i as f32)).collect();
    let gm_suh_b: Vec<u8> = gm_suh.iter().flat_map(|v| v.to_le_bytes()).collect();
    let gm_svh_b: Vec<u8> = gm_svh.iter().flat_map(|v| v.to_le_bytes()).collect();
    let gm_view = ti_glm53::exl3_loader::Glm53MatrixView::Trellis16x16 {
        trellis: &gm_tr,
        suh: &gm_suh_b,
        suh_dtype: ti_format::safetensors::SafetensorsDtype::F32,
        svh: &gm_svh_b,
        svh_dtype: ti_format::safetensors::SafetensorsDtype::F32,
        codebook: TrellisCodebook::Mul1E4m3,
        bits: 4,
        in_features: k,
        out_features: n,
        had_k: 128,
        had_n: 128,
        shared_suh: false,
        is_dax: false,
    };
    let gm_mat = GpuMatrix::upload_view(kernels.context(), kernels.compute_stream(), &gm_view)?;
    let gm_x: Vec<f32> = (0..gm_m * k)
        .map(|i| ((i as f32) * 0.11 + 0.2).sin() * 0.5)
        .collect();
    let d_gm_x = kernels.context().alloc_bytes(gm_x.len() * 4)?;
    let d_gm_o = kernels.context().alloc_bytes(gm_m * n * 4)?;
    d_gm_x.upload_async(&gm_x, kernels.compute_stream())?;
    let ran_lt = pf.dense_matrix_gemm_f32(
        &kernels,
        &gm_mat,
        d_gm_x.as_device_ptr(),
        d_gm_o.as_device_ptr(),
        gm_m,
    )?;
    if !ran_lt {
        return Err("Glm53PrefillPipeline::dense_matrix_gemm_f32 did not run cublaslt".to_string());
    }
    let mut gm_gpu = vec![0.0f32; gm_m * n];
    d_gm_o.download_async(&mut gm_gpu, kernels.compute_stream())?;
    kernels.sync_all()?;
    let mut cublaslt_gemm_rel_l2 = 0.0f64;
    for m in 0..gm_m {
        let mut ref_row = vec![0.0f32; n];
        exl3_linear_forward_raw(
            &gm_tr,
            &gm_suh,
            &gm_svh,
            k,
            n,
            4,
            TrellisCodebook::Mul1E4m3,
            &gm_x[m * k..(m + 1) * k],
            &mut ref_row,
        )?;
        cublaslt_gemm_rel_l2 =
            cublaslt_gemm_rel_l2.max(rel_l2_f32(&gm_gpu[m * n..(m + 1) * n], &ref_row));
    }
    if !cublaslt_gemm_rel_l2.is_finite() || cublaslt_gemm_rel_l2 > 5e-3 {
        return Err(format!(
            "cublaslt batched trellis GEMM rel_l2={cublaslt_gemm_rel_l2:.3e} > 5e-3"
        ));
    }

    let u_k = 256usize;
    let u_units = 3usize;
    let u_n = u_units * 128;
    let u_bits = [4u8, 6u8, 3u8];
    let u_suh_idx = [0u8, 1u8, 0u8];
    let u_suh0: Vec<f32> = (0..u_k)
        .map(|i| if (i & 1) == 0 { 0.5 } else { -0.5 })
        .collect();
    let u_suh1: Vec<f32> = (0..u_k)
        .map(|i| if (i % 3) == 0 { -0.4 } else { 0.4 })
        .collect();
    let mut u_suh_table = Vec::with_capacity(2 * u_k);
    u_suh_table.extend_from_slice(&u_suh0);
    u_suh_table.extend_from_slice(&u_suh1);
    let u_svh: Vec<f32> = (0..u_n).map(|i| 0.4 + 0.001 * (i as f32)).collect();
    let mut u_trellis_concat = Vec::new();
    let mut u_unit_trs: Vec<Vec<u8>> = Vec::with_capacity(u_units);
    let mut u_meta: Vec<(u32, u8, u8, u8)> = Vec::with_capacity(u_units);
    for ui in 0..u_units {
        let tr = synthetic_trellis_bytes(u_k, 128, u_bits[ui], 140 + ui)?;
        let off = (u_trellis_concat.len() / 4) as u32;
        u_trellis_concat.extend_from_slice(&tr);
        u_unit_trs.push(tr);
        u_meta.push((
            off,
            u_bits[ui],
            codebook_kernel_id(TrellisCodebook::Mul1E4m3) as u8,
            u_suh_idx[ui],
        ));
    }
    let u_mat = GpuMatrix::upload_unit128_mixed_packed(
        kernels.context(),
        kernels.compute_stream(),
        &u_trellis_concat,
        &u_suh_table,
        &u_svh,
        &u_meta,
        2,
        u_k,
        u_n,
    )?;
    let u_m_max = 8usize;
    let u_x: Vec<f32> = (0..u_m_max * u_k)
        .map(|i| ((i as f32) * 0.09 + 0.3).sin() * 0.5)
        .collect();
    let mut u_ref_all = vec![0.0f32; u_m_max * u_n];
    for mi in 0..u_m_max {
        let xr = &u_x[mi * u_k..(mi + 1) * u_k];
        for ui in 0..u_units {
            let suh = if u_suh_idx[ui] == 0 { &u_suh0 } else { &u_suh1 };
            let svh = &u_svh[ui * 128..(ui + 1) * 128];
            exl3_linear_forward_raw(
                &u_unit_trs[ui],
                suh,
                svh,
                u_k,
                128,
                u_bits[ui],
                TrellisCodebook::Mul1E4m3,
                xr,
                &mut u_ref_all[mi * u_n + ui * 128..mi * u_n + (ui + 1) * 128],
            )?;
        }
    }
    let d_ux = kernels.context().alloc_bytes(u_x.len() * 4)?;
    let d_uo = kernels.context().alloc_bytes(u_m_max * u_n * 4)?;
    let d_urot = kernels.context().alloc_bytes(u_m_max * 2 * u_k * 4)?;
    let d_uz = kernels.context().alloc_bytes(u_m_max * u_n * 4)?;
    d_ux.upload_async(&u_x, kernels.compute_stream())?;

    u_mat.matvec_f32(
        &kernels,
        d_ux.as_device_ptr(),
        d_uo.as_device_ptr(),
        d_urot.as_device_ptr(),
        d_uz.as_device_ptr(),
    )?;
    let mut u_gpu_m1 = vec![0.0f32; u_n];
    d_uo.download_at_async(0, &mut u_gpu_m1, kernels.compute_stream())?;
    kernels.sync_all()?;
    let u_m1_err = rel_l2_f32(&u_gpu_m1, &u_ref_all[..u_n]);
    if !u_m1_err.is_finite() || u_m1_err > 1e-4 {
        return Err(format!(
            "Unit128MixedOut matvec_f32 rel_l2={u_m1_err:.3e} > 1e-4"
        ));
    }

    let u_mb = 4usize;
    let ran_ub = u_mat.matvec_batch_f32(
        &kernels,
        d_ux.as_device_ptr(),
        d_uo.as_device_ptr(),
        u_mb,
        d_urot.as_device_ptr(),
        d_uz.as_device_ptr(),
    )?;
    if !ran_ub {
        return Err("Unit128MixedOut matvec_batch_f32 returned false".to_string());
    }
    let mut u_gpu_mb = vec![0.0f32; u_mb * u_n];
    d_uo.download_at_async(0, &mut u_gpu_mb, kernels.compute_stream())?;
    kernels.sync_all()?;
    for mi in 0..u_mb {
        let err = rel_l2_f32(
            &u_gpu_mb[mi * u_n..(mi + 1) * u_n],
            &u_ref_all[mi * u_n..(mi + 1) * u_n],
        );
        if !err.is_finite() || err > 1e-4 {
            return Err(format!(
                "Unit128MixedOut matvec_batch_f32 row {mi} rel_l2={err:.3e} > 1e-4"
            ));
        }
    }

    let ran_ug = pf.dense_matrix_gemm_f32(
        &kernels,
        &u_mat,
        d_ux.as_device_ptr(),
        d_uo.as_device_ptr(),
        u_m_max,
    )?;
    if !ran_ug {
        return Err("Unit128MixedOut dense_matrix_gemm_f32 returned false".to_string());
    }
    let mut u_gpu_gm = vec![0.0f32; u_m_max * u_n];
    d_uo.download_at_async(0, &mut u_gpu_gm, kernels.compute_stream())?;
    kernels.sync_all()?;
    for mi in 0..u_m_max {
        let err = rel_l2_f32(
            &u_gpu_gm[mi * u_n..(mi + 1) * u_n],
            &u_ref_all[mi * u_n..(mi + 1) * u_n],
        );
        if !err.is_finite() || err > 5e-3 {
            return Err(format!(
                "Unit128MixedOut dense_matrix_gemm_f32 row {mi} rel_l2={err:.3e} > 5e-3"
            ));
        }
        cublaslt_gemm_rel_l2 = cublaslt_gemm_rel_l2.max(err);
    }

    let bn_m = 5usize;
    let bn_d = 128usize;
    let bn_x: Vec<f32> = (0..bn_m * bn_d)
        .map(|i| ((i as f32) * 0.13 + 0.2).sin() * 1.1)
        .collect();
    let bn_w: Vec<f32> = (0..bn_d).map(|i| 0.8 + 0.003 * (i as f32)).collect();
    let bn_b: Vec<f32> = (0..bn_d).map(|i| -0.2 + 0.004 * (i as f32)).collect();
    let d_bn_x = kernels.context().alloc_bytes(bn_x.len() * 4)?;
    let d_bn_w = kernels.context().alloc_bytes(bn_w.len() * 4)?;
    let d_bn_b = kernels.context().alloc_bytes(bn_b.len() * 4)?;
    let d_bn_o = kernels.context().alloc_bytes(bn_x.len() * 4)?;
    d_bn_x.upload_async(&bn_x, kernels.compute_stream())?;
    d_bn_w.upload_async(&bn_w, kernels.compute_stream())?;
    d_bn_b.upload_async(&bn_b, kernels.compute_stream())?;

    kernels.launch_rmsnorm_batch_f32(
        d_bn_x.as_device_ptr(),
        d_bn_w.as_device_ptr(),
        d_bn_o.as_device_ptr(),
        bn_m,
        bn_d,
        GLM53_DEFAULT_RMS_EPS,
    )?;
    let mut gpu_bn = vec![0.0f32; bn_m * bn_d];
    d_bn_o.download_async(&mut gpu_bn, kernels.compute_stream())?;
    kernels.sync_all()?;
    let mut ref_bn_row = vec![0.0f32; bn_d];
    for r in 0..bn_m {
        rmsnorm_f32(
            &bn_x[r * bn_d..(r + 1) * bn_d],
            &bn_w,
            GLM53_DEFAULT_RMS_EPS,
            &mut ref_bn_row,
        );
        let err = rel_l2_f32(&gpu_bn[r * bn_d..(r + 1) * bn_d], &ref_bn_row);
        if !err.is_finite() || err > 1e-4 {
            return Err(format!("k_glm53_rmsnorm_batch_f32 row {r} rel_l2={err:.3e} > 1e-4"));
        }
    }

    kernels.launch_layernorm_batch_f32(
        d_bn_x.as_device_ptr(),
        d_bn_w.as_device_ptr(),
        d_bn_b.as_device_ptr(),
        d_bn_o.as_device_ptr(),
        bn_m,
        bn_d,
        GLM53_DEFAULT_LN_EPS,
    )?;
    d_bn_o.download_async(&mut gpu_bn, kernels.compute_stream())?;
    kernels.sync_all()?;
    for r in 0..bn_m {
        layernorm_f32(
            &bn_x[r * bn_d..(r + 1) * bn_d],
            &bn_w,
            &bn_b,
            GLM53_DEFAULT_LN_EPS,
            &mut ref_bn_row,
        );
        let err = rel_l2_f32(&gpu_bn[r * bn_d..(r + 1) * bn_d], &ref_bn_row);
        if !err.is_finite() || err > 1e-4 {
            return Err(format!("k_glm53_layernorm_batch_f32 row {r} rel_l2={err:.3e} > 1e-4"));
        }
    }

    let rb_m = 6usize;
    let rb_ne = 64usize;
    let rb_tk = 8usize;
    let rb_logits: Vec<f32> = (0..rb_m * rb_ne)
        .map(|i| (((i * 23 + 5) as f32) * 0.19).sin() * 2.0)
        .collect();
    let rb_bias: Vec<f32> = (0..rb_ne).map(|i| ((i as f32) * 0.11).cos() * 0.3).collect();
    let d_rb_l = kernels.context().alloc_bytes(rb_logits.len() * 4)?;
    let d_rb_b = kernels.context().alloc_bytes(rb_bias.len() * 4)?;
    let d_rb_ids = kernels.context().alloc_bytes(rb_m * rb_tk * 4)?;
    let d_rb_wts = kernels.context().alloc_bytes(rb_m * rb_tk * 4)?;
    d_rb_l.upload_async(&rb_logits, kernels.compute_stream())?;
    d_rb_b.upload_async(&rb_bias, kernels.compute_stream())?;
    kernels.launch_router_sigmoid_bias_topk_batch(
        d_rb_l.as_device_ptr(),
        d_rb_b.as_device_ptr(),
        rb_m,
        rb_ne,
        rb_tk,
        true,
        GLM53_DEFAULT_ROUTED_SCALE,
        d_rb_ids.as_device_ptr(),
        d_rb_wts.as_device_ptr(),
    )?;
    let mut gpu_rb_ids = vec![0i32; rb_m * rb_tk];
    let mut gpu_rb_wts = vec![0.0f32; rb_m * rb_tk];
    d_rb_ids.download_async(&mut gpu_rb_ids, kernels.compute_stream())?;
    d_rb_wts.download_async(&mut gpu_rb_wts, kernels.compute_stream())?;
    kernels.sync_all()?;
    for r in 0..rb_m {
        let ref_tk = route_sigmoid_bias(
            &rb_logits[r * rb_ne..(r + 1) * rb_ne],
            Some(&rb_bias),
            rb_tk,
            true,
            GLM53_DEFAULT_ROUTED_SCALE,
        )?;
        let ref_w: Vec<f32> = ref_tk.iter().map(|&(_, w)| w).collect();
        for k_i in 0..rb_tk {
            if gpu_rb_ids[r * rb_tk + k_i] as usize != ref_tk[k_i].0 {
                return Err(format!(
                    "k_glm53_router_sigmoid_bias_topk_batch row {r} slot {k_i} id mismatch gpu={} ref={}",
                    gpu_rb_ids[r * rb_tk + k_i],
                    ref_tk[k_i].0
                ));
            }
        }
        let err = rel_l2_f32(&gpu_rb_wts[r * rb_tk..(r + 1) * rb_tk], &ref_w);
        if !err.is_finite() || err > 1e-4 {
            return Err(format!(
                "k_glm53_router_sigmoid_bias_topk_batch row {r} weight rel_l2={err:.3e} > 1e-4"
            ));
        }
    }

    let pg_blks = [2i32, 0i32, 1i32];
    let pg_total_phys = 3 * 16usize;
    let pg_mq = 3usize;
    let pg_seq_lens = [17i32, 25i32, 36i32];
    let pg_max_sl = 36usize;
    let pg_q: Vec<f32> = (0..pg_mq * idx_h * idx_d)
        .map(|i| ((i as f32) * 0.11 + 0.1).sin())
        .collect();
    let pg_wp: Vec<f32> = (0..pg_mq * idx_h)
        .map(|i| 0.4 + 0.15 * ((i % 5) as f32))
        .collect();
    let d_pg_q = kernels.context().alloc_bytes(pg_q.len() * 4)?;
    let d_pg_wp = kernels.context().alloc_bytes(pg_wp.len() * 4)?;
    let d_pg_bt = kernels.context().alloc_bytes(pg_blks.len() * 4)?;
    let d_pg_sl = kernels.context().alloc_bytes(pg_seq_lens.len() * 4)?;
    let d_pg_kq8 = kernels.context().alloc_bytes(pg_total_phys * idx_d)?;
    let d_pg_ksc = kernels.context().alloc_bytes(pg_total_phys * (idx_d / 32) * 2)?;
    let d_pg_kf32 = kernels.context().alloc_bytes(pg_total_phys * idx_d * 4)?;
    let d_pg_sc = kernels.context().alloc_bytes(pg_mq * pg_max_sl * 4)?;
    d_pg_q.upload_async(&pg_q, kernels.compute_stream())?;
    d_pg_wp.upload_async(&pg_wp, kernels.compute_stream())?;
    d_pg_bt.upload_async(&pg_blks, kernels.compute_stream())?;
    d_pg_sl.upload_async(&pg_seq_lens, kernels.compute_stream())?;
    let mut pg_k_logical: Vec<Vec<f32>> = Vec::with_capacity(pg_max_sl);
    for t in 0..pg_max_sl {
        let phys = ((pg_blks[t >> 4] as usize) << 4) | (t & 15);
        let kv: Vec<f32> = (0..idx_d)
            .map(|d| (((t * 17 + d) as f32) * 0.21).cos() * 0.85)
            .collect();
        d_ik_in.upload_async(&kv, kernels.compute_stream())?;
        kernels.launch_idx_k_q8_store(
            d_ik_in.as_device_ptr(),
            d_pg_kq8.as_device_ptr(),
            d_pg_ksc.as_device_ptr(),
            phys,
            idx_d,
        )?;
        d_pg_kf32.upload_at_async(phys * idx_d * 4, &kv, kernels.compute_stream())?;
        pg_k_logical.push(kv);
    }
    let mut ref_pg_sc = vec![0.0f32; pg_mq * pg_max_sl];
    for qi in 0..pg_mq {
        let sl = pg_seq_lens[qi] as usize;
        for t in 0..sl {
            let mut s = 0.0f64;
            for h in 0..idx_h {
                let mut dot = 0.0f64;
                for d in 0..idx_d {
                    let qv = pg_q[(qi * idx_h + h) * idx_d + d] as f64;
                    dot += qv * (pg_k_logical[t][d] as f64);
                }
                if dot > 0.0 {
                    s += dot * (pg_wp[qi * idx_h + h] as f64) * isc_scale;
                }
            }
            ref_pg_sc[qi * pg_max_sl + t] = s as f32;
        }
    }
    kernels.launch_indexer_score_q8_paged_batch(
        d_pg_q.as_device_ptr(),
        d_pg_kq8.as_device_ptr(),
        d_pg_ksc.as_device_ptr(),
        d_pg_wp.as_device_ptr(),
        d_pg_bt.as_device_ptr(),
        d_pg_sl.as_device_ptr(),
        d_pg_sc.as_device_ptr(),
        pg_mq,
        pg_max_sl,
        idx_h,
        idx_d,
    )?;
    let mut gpu_pg_sc = vec![0.0f32; pg_mq * pg_max_sl];
    d_pg_sc.download_async(&mut gpu_pg_sc, kernels.compute_stream())?;
    kernels.sync_all()?;
    for qi in 0..pg_mq {
        let sl = pg_seq_lens[qi] as usize;
        let err = rel_l2_f32(
            &gpu_pg_sc[qi * pg_max_sl..qi * pg_max_sl + sl],
            &ref_pg_sc[qi * pg_max_sl..qi * pg_max_sl + sl],
        );
        if !err.is_finite() || err > 3e-2 {
            return Err(format!(
                "k_glm53_indexer_score_q8_paged_batch qi={qi} rel_l2={err:.3e} > 3e-2"
            ));
        }
    }
    if kernels.cublaslt().is_some() {
        let d_tc_qk = kernels.context().alloc_bytes(2 * 1024 * 1024)?;
        let d_tc_dots = kernels.context().alloc_bytes(4 * 1024 * 1024)?;
        let zeros_sc = vec![0.0f32; pg_mq * pg_max_sl];
        d_pg_sc.upload_async(&zeros_sc, kernels.compute_stream())?;
        let ran_tc = kernels.try_indexer_score_q8_paged_batch_tc(
            d_pg_q.as_device_ptr(),
            d_pg_kq8.as_device_ptr(),
            d_pg_ksc.as_device_ptr(),
            d_pg_wp.as_device_ptr(),
            d_pg_bt.as_device_ptr(),
            d_pg_sl.as_device_ptr(),
            d_pg_sc.as_device_ptr(),
            pg_mq,
            pg_max_sl,
            idx_h,
            idx_d,
            d_tc_qk.as_device_ptr(),
            d_tc_qk.bytes(),
            d_tc_dots.as_device_ptr(),
            d_tc_dots.bytes(),
        )?;
        if !ran_tc {
            return Err("try_indexer_score_q8_paged_batch_tc returned false with cublaslt".to_string());
        }
        let mut tc_pg_sc = vec![0.0f32; pg_mq * pg_max_sl];
        d_pg_sc.download_async(&mut tc_pg_sc, kernels.compute_stream())?;
        kernels.sync_all()?;
        for qi in 0..pg_mq {
            let sl = pg_seq_lens[qi] as usize;
            let err_ref = rel_l2_f32(
                &tc_pg_sc[qi * pg_max_sl..qi * pg_max_sl + sl],
                &ref_pg_sc[qi * pg_max_sl..qi * pg_max_sl + sl],
            );
            let err_q8 = rel_l2_f32(
                &tc_pg_sc[qi * pg_max_sl..qi * pg_max_sl + sl],
                &gpu_pg_sc[qi * pg_max_sl..qi * pg_max_sl + sl],
            );
            if !err_ref.is_finite() || err_ref > 3e-2 || !err_q8.is_finite() || err_q8 > 3e-3 {
                return Err(format!(
                    "try_indexer_score_q8_paged_batch_tc qi={qi} ref={err_ref:.3e} q8={err_q8:.3e}"
                ));
            }
        }

        let lg_mq = 8usize;
        let lg_max_sl = 32_000usize;
        let lg_h = 32usize;
        let lg_d = 128usize;
        let lg_sel_lim = 2048usize;
        let lg_n_blks = lg_max_sl.div_ceil(16);
        let lg_blks: Vec<i32> = (0..lg_n_blks)
            .map(|b| ((b * 37 + 11) % lg_n_blks) as i32)
            .collect();
        let lg_seq_lens: Vec<i32> = vec![
            lg_max_sl as i32,
            lg_max_sl as i32,
            1536,
            (lg_sel_lim + 1) as i32,
            4096,
            16_384,
            24_576,
            lg_max_sl as i32,
        ];
        let mut lg_scores_edge = vec![0.0f32; lg_mq * lg_max_sl];
        for t in 0..lg_max_sl {
            let v0 = if t % 5 == 0 {
                0.0f32
            } else {
                (((t * 17 + 3) % 997) as f32) * 0.01 - 2.5
            };
            lg_scores_edge[t] = v0;
            lg_scores_edge[lg_max_sl + t] = 0.0f32;
            lg_scores_edge[2 * lg_max_sl + t] = (t as f32) * 0.001;
            lg_scores_edge[3 * lg_max_sl + t] = if t == 777 { -99.0f32 } else { 1.0f32 };
            lg_scores_edge[4 * lg_max_sl + t] = ((t as f32) * 0.031).sin();
            lg_scores_edge[5 * lg_max_sl + t] = ((t as f32) * 0.019).cos();
            lg_scores_edge[6 * lg_max_sl + t] = if t % 3 == 0 { 0.25f32 } else { -0.25f32 };
            lg_scores_edge[7 * lg_max_sl + t] = (((t * 131 + 7) % 4099) as f32) * 0.002 - 1.0;
        }
        let d_lg_bt = kernels.context().alloc_bytes(lg_blks.len() * 4)?;
        let d_lg_sl = kernels.context().alloc_bytes(lg_seq_lens.len() * 4)?;
        let d_lg_sc = kernels.context().alloc_bytes(lg_mq * lg_max_sl * 4)?;
        let d_lg_sel = kernels.context().alloc_bytes(lg_mq * lg_sel_lim * 4)?;
        d_lg_bt.upload_async(&lg_blks, kernels.compute_stream())?;
        d_lg_sl.upload_async(&lg_seq_lens, kernels.compute_stream())?;
        d_lg_sc.upload_async(&lg_scores_edge, kernels.compute_stream())?;
        kernels.launch_idx_topk_radix_i32(
            d_lg_sc.as_device_ptr(),
            d_lg_sl.as_device_ptr(),
            d_lg_bt.as_device_ptr(),
            d_lg_sel.as_device_ptr(),
            lg_mq,
            lg_max_sl,
            lg_sel_lim,
            lg_sel_lim,
        )?;
        let mut gpu_lg_sel = vec![0i32; lg_mq * lg_sel_lim];
        d_lg_sel.download_async(&mut gpu_lg_sel, kernels.compute_stream())?;
        kernels.sync_all()?;
        for qi in 0..lg_mq {
            let sl = lg_seq_lens[qi] as usize;
            let take = sl.min(lg_sel_lim);
            let mut pairs: Vec<(usize, f32)> = (0..sl)
                .map(|t| (t, lg_scores_edge[qi * lg_max_sl + t]))
                .collect();
            if sl > take {
                pairs.select_nth_unstable_by(take - 1, |a, b| {
                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                });
                pairs.truncate(take);
                pairs.sort_unstable_by_key(|&(t, _)| t);
            }
            for (i, &(t, _)) in pairs.iter().enumerate() {
                let exp_phys = ((lg_blks[t >> 4] as usize) << 4) | (t & 15);
                let got_phys = gpu_lg_sel[qi * lg_sel_lim + i] as usize;
                if got_phys != exp_phys {
                    return Err(format!(
                        "k_glm53_idx_topk_radix_i32 qi={qi} sl={sl} i={i} got={got_phys} exp={exp_phys}"
                    ));
                }
            }
        }

        let lg_q: Vec<f32> = (0..lg_mq * lg_h * lg_d)
            .map(|i| (((i * 19 + 5) as f32) * 0.013).sin() * 0.4)
            .collect();
        let lg_wp: Vec<f32> = (0..lg_mq * lg_h)
            .map(|i| 0.1 + (((i * 7 + 3) as f32) * 0.11).cos() * 0.25)
            .collect();
        let lg_kq8: Vec<i8> = (0..lg_max_sl * lg_d)
            .map(|i| (((i * 29 + 13) % 251) as i32 - 125) as i8)
            .collect();
        let lg_ksc: Vec<u16> = (0..lg_max_sl * (lg_d / 32))
            .map(|i| f32_to_f16_rne(0.005 + (((i * 11 + 1) % 31) as f32) * 0.001))
            .collect();
        let d_lg_q = kernels.context().alloc_bytes(lg_q.len() * 4)?;
        let d_lg_wp = kernels.context().alloc_bytes(lg_wp.len() * 4)?;
        let d_lg_kq8 = kernels.context().alloc_bytes(lg_kq8.len())?;
        let d_lg_ksc = kernels.context().alloc_bytes(lg_ksc.len() * 2)?;
        let d_lg_qk_scr = kernels.context().alloc_bytes(48 * 1024 * 1024)?;
        let d_lg_dots_scr = kernels.context().alloc_bytes(48 * 1024 * 1024)?;
        d_lg_q.upload_async(&lg_q, kernels.compute_stream())?;
        d_lg_wp.upload_async(&lg_wp, kernels.compute_stream())?;
        d_lg_kq8.upload_async(&lg_kq8, kernels.compute_stream())?;
        d_lg_ksc.upload_async(&lg_ksc, kernels.compute_stream())?;
        let ran_tc_32k = kernels.try_indexer_score_q8_paged_batch_tc(
            d_lg_q.as_device_ptr(),
            d_lg_kq8.as_device_ptr(),
            d_lg_ksc.as_device_ptr(),
            d_lg_wp.as_device_ptr(),
            d_lg_bt.as_device_ptr(),
            d_lg_sl.as_device_ptr(),
            d_lg_sc.as_device_ptr(),
            lg_mq,
            lg_max_sl,
            lg_h,
            lg_d,
            d_lg_qk_scr.as_device_ptr(),
            d_lg_qk_scr.bytes(),
            d_lg_dots_scr.as_device_ptr(),
            d_lg_dots_scr.bytes(),
        )?;
        if !ran_tc_32k {
            return Err(
                "try_indexer_score_q8_paged_batch_tc returned false on 32K indexed geometry"
                    .to_string(),
            );
        }
        kernels.launch_idx_topk_radix_i32(
            d_lg_sc.as_device_ptr(),
            d_lg_sl.as_device_ptr(),
            d_lg_bt.as_device_ptr(),
            d_lg_sel.as_device_ptr(),
            lg_mq,
            lg_max_sl,
            lg_sel_lim,
            lg_sel_lim,
        )?;
        let mut tc_32k_sc = vec![0.0f32; lg_mq * lg_max_sl];
        d_lg_sc.download_async(&mut tc_32k_sc, kernels.compute_stream())?;
        d_lg_sel.download_async(&mut gpu_lg_sel, kernels.compute_stream())?;
        let d_lg_ref_row = kernels.context().alloc_bytes(lg_max_sl * 4)?;
        kernels.launch_indexer_score_q8_paged_batch(
            d_lg_q.as_device_ptr() + ((lg_mq - 1) * lg_h * lg_d * 4) as u64,
            d_lg_kq8.as_device_ptr(),
            d_lg_ksc.as_device_ptr(),
            d_lg_wp.as_device_ptr() + ((lg_mq - 1) * lg_h * 4) as u64,
            d_lg_bt.as_device_ptr(),
            d_lg_sl.as_device_ptr() + ((lg_mq - 1) * 4) as u64,
            d_lg_ref_row.as_device_ptr(),
            1,
            lg_max_sl,
            lg_h,
            lg_d,
        )?;
        let mut ref_32k_row = vec![0.0f32; lg_max_sl];
        d_lg_ref_row.download_async(&mut ref_32k_row, kernels.compute_stream())?;
        kernels.sync_all()?;
        let last_row_off = (lg_mq - 1) * lg_max_sl;
        let err_32k = rel_l2_f32(&tc_32k_sc[last_row_off..last_row_off + lg_max_sl], &ref_32k_row);
        if !err_32k.is_finite() || err_32k > 5e-3 {
            return Err(format!(
                "try_indexer_score_q8_paged_batch_tc 32K parity rel_l2={err_32k:.3e} > 5e-3"
            ));
        }
        let mut pairs_32k: Vec<(usize, f32)> = (0..lg_max_sl)
            .map(|t| (t, tc_32k_sc[last_row_off + t]))
            .collect();
        pairs_32k.select_nth_unstable_by(lg_sel_lim - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        pairs_32k.truncate(lg_sel_lim);
        pairs_32k.sort_unstable_by_key(|&(t, _)| t);
        for (i, &(t, _)) in pairs_32k.iter().enumerate() {
            let exp_phys = ((lg_blks[t >> 4] as usize) << 4) | (t & 15);
            let got_phys = gpu_lg_sel[(lg_mq - 1) * lg_sel_lim + i] as usize;
            if got_phys != exp_phys {
                return Err(format!(
                    "32K TC+radix top-k mismatch i={i} got={got_phys} exp={exp_phys}"
                ));
            }
        }
    }
    kernels.launch_indexer_score_f32_paged_batch(
        d_pg_q.as_device_ptr(),
        d_pg_kf32.as_device_ptr(),
        d_pg_wp.as_device_ptr(),
        d_pg_bt.as_device_ptr(),
        d_pg_sl.as_device_ptr(),
        d_pg_sc.as_device_ptr(),
        pg_mq,
        pg_max_sl,
        idx_h,
        idx_d,
    )?;
    d_pg_sc.download_async(&mut gpu_pg_sc, kernels.compute_stream())?;
    kernels.sync_all()?;
    for qi in 0..pg_mq {
        let sl = pg_seq_lens[qi] as usize;
        let err = rel_l2_f32(
            &gpu_pg_sc[qi * pg_max_sl..qi * pg_max_sl + sl],
            &ref_pg_sc[qi * pg_max_sl..qi * pg_max_sl + sl],
        );
        if !err.is_finite() || err > 1e-4 {
            return Err(format!(
                "k_glm53_indexer_score_f32_paged_batch qi={qi} rel_l2={err:.3e} > 1e-4"
            ));
        }
    }

    let gs_rows = 8usize;
    let gs_dim = 128usize;
    let gs_src: Vec<f32> = (0..gs_rows * gs_dim)
        .map(|i| ((i as f32) * 0.07).sin() * 0.9)
        .collect();
    let gs_ids = [7i32, 2i32, 5i32, 0i32];
    let gs_wts = [0.6f32, 1.25f32, -0.4f32, 0.85f32];
    let gs_base: Vec<f32> = (0..gs_rows * gs_dim)
        .map(|i| ((i as f32) * 0.05).cos() * 0.3)
        .collect();
    let d_gs_src = kernels.context().alloc_bytes(gs_src.len() * 4)?;
    let d_gs_ids = kernels.context().alloc_bytes(gs_ids.len() * 4)?;
    let d_gs_wts = kernels.context().alloc_bytes(gs_wts.len() * 4)?;
    let d_gs_gath = kernels.context().alloc_bytes(gs_ids.len() * gs_dim * 4)?;
    let d_gs_dst = kernels.context().alloc_bytes(gs_base.len() * 4)?;
    d_gs_src.upload_async(&gs_src, kernels.compute_stream())?;
    d_gs_ids.upload_async(&gs_ids, kernels.compute_stream())?;
    d_gs_wts.upload_async(&gs_wts, kernels.compute_stream())?;
    d_gs_dst.upload_async(&gs_base, kernels.compute_stream())?;
    kernels.launch_gather_rows_f32(
        d_gs_src.as_device_ptr(),
        d_gs_ids.as_device_ptr(),
        d_gs_gath.as_device_ptr(),
        gs_ids.len(),
        gs_dim,
    )?;
    kernels.launch_scatter_weighted_add_f32(
        d_gs_gath.as_device_ptr(),
        d_gs_ids.as_device_ptr(),
        d_gs_wts.as_device_ptr(),
        d_gs_dst.as_device_ptr(),
        gs_ids.len(),
        gs_dim,
    )?;
    let mut gpu_gs_dst = vec![0.0f32; gs_rows * gs_dim];
    d_gs_dst.download_async(&mut gpu_gs_dst, kernels.compute_stream())?;
    kernels.sync_all()?;
    let mut ref_gs_dst = gs_base;
    for (mi, (&rid, &wt)) in gs_ids.iter().zip(gs_wts.iter()).enumerate() {
        let _ = mi;
        let r = rid as usize;
        for c in 0..gs_dim {
            ref_gs_dst[r * gs_dim + c] += wt * gs_src[r * gs_dim + c];
        }
    }
    let gs_err = rel_l2_f32(&gpu_gs_dst, &ref_gs_dst);
    if !gs_err.is_finite() || gs_err > 1e-5 {
        return Err(format!(
            "k_glm53_gather/scatter_weighted_add rel_l2={gs_err:.3e} > 1e-5"
        ));
    }

    let mla_batch_rel_l2 = verify_glm53_mla_prefill_batch_parity(&kernels)?;

    {
        let dim = 128usize;
        let x_in: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.13).sin() + 0.5).collect();
        let w_in: Vec<f32> = (0..dim)
            .map(|i| 0.8 + 0.2 * ((i as f32) * 0.07).cos())
            .collect();
        let mut ref_out = vec![0.0f32; dim];
        rmsnorm_f32(&x_in, &w_in, GLM53_DEFAULT_RMS_EPS, &mut ref_out);
        let d_in = kernels.context().alloc_bytes(dim * 4)?;
        let d_w = kernels.context().alloc_bytes(dim * 4)?;
        let d_out = kernels.context().alloc_bytes(dim * 4)?;
        d_in.upload_async(&x_in, kernels.compute_stream())?;
        d_w.upload_async(&w_in, kernels.compute_stream())?;
        kernels.sync_all()?;
        drop(pf);
        let (kernels_t1, g_t1, d_in_t1, d_w_t1, d_out_t1) = std::thread::spawn(move || {
            let st = kernels.compute_stream();
            let g = st.capture_graph(|_| {
                kernels.launch_rmsnorm_f32(
                    d_in.as_device_ptr(),
                    d_w.as_device_ptr(),
                    d_out.as_device_ptr(),
                    dim,
                    GLM53_DEFAULT_RMS_EPS,
                )
            })?;
            g.launch(st)?;
            let mut got = vec![0.0f32; dim];
            d_out.download_async(&mut got, st)?;
            st.synchronize()?;
            let err = rel_l2_f32(&got, &ref_out);
            if !err.is_finite() || err > 1e-5 {
                return Err(format!(
                    "secondary-thread CudaGraphExec capture/launch rel_l2={err:.3e} > 1e-5"
                ));
            }
            let zeros = vec![0.0f32; dim];
            d_out.upload_async(&zeros, st)?;
            st.synchronize()?;
            Ok((kernels, g, d_in, d_w, d_out))
        })
        .join()
        .map_err(|_| "secondary-thread CUDA graph capture panicked".to_string())??;
        let ref_out2 = {
            let mut v = vec![0.0f32; dim];
            rmsnorm_f32(&x_in, &w_in, GLM53_DEFAULT_RMS_EPS, &mut v);
            v
        };
        std::thread::spawn(move || -> Result<(), String> {
            let st = kernels_t1.compute_stream();
            g_t1.launch(st)?;
            let mut got = vec![0.0f32; dim];
            d_out_t1.download_async(&mut got, st)?;
            st.synchronize()?;
            let err = rel_l2_f32(&got, &ref_out2);
            if !err.is_finite() || err > 1e-5 {
                return Err(format!(
                    "cross-thread CudaGraphExec replay rel_l2={err:.3e} > 1e-5"
                ));
            }
            drop(g_t1);
            drop(d_in_t1);
            drop(d_w_t1);
            drop(d_out_t1);
            drop(kernels_t1);
            Ok(())
        })
        .join()
        .map_err(|_| "cross-thread CUDA graph replay panicked".to_string())??;
    }

    let (e2e_f16_max_rel_l2, e2e_q8_rel_l2, e2e_vcache_slots, e2e_mtp_drafted) =
        verify_glm53_gpu_e2e_parity(device_id)?;

    Ok(Exl3KernelSelfTestReport {
        m1_max_rel_l2,
        batch_max_rel_l2,
        recon_exact_codebooks: recon_cases.len(),
        recon_nk_exact_codebooks: recon_cases.len(),
        fwht_rel_l2,
        fp8_rel_l2,
        int8_rel_l2,
        mxfp8_rel_l2,
        dense_gemv_max_rel_l2,
        recon_aux_max_rel_l2,
        router_rel_l2,
        mla_q8_rel_l2,
        mla_batch_rel_l2,
        mla_expanded_rel_l2,
        cublaslt_gemm_rel_l2,
        e2e_f16_max_rel_l2,
        e2e_q8_rel_l2,
        e2e_vcache_slots,
        e2e_mtp_drafted,
    })
}

fn verify_glm53_mla_prefill_batch_parity(kernels: &Glm53CudaKernels) -> Result<f64, String> {
    let ctx = kernels.context();
    let stream = kernels.compute_stream();
    let m_batch = 20usize;
    let n_head = 4usize;
    let kv_lora = 512usize;
    let qk_nope = 192usize;
    let rope_dim = 64usize;
    let v_dim = 256usize;
    let head_stride = qk_nope + v_dim;
    let qk_dim = qk_nope + rope_dim;
    let q_all_dim = n_head * qk_dim;
    let kv_raw_dim = kv_lora + rope_dim;
    let concat_dim = n_head * v_dim;
    let kq_scale = 1.0f32 / (qk_dim as f32).sqrt();
    let rms_eps = GLM53_DEFAULT_RMS_EPS;
    let rope_theta = GLM53_744B_ROPE_THETA;
    let block_table = [2i32, 0i32];
    let total_slots = 48usize;
    let n_groups = kv_lora / 32;

    let batch_pos: Vec<i32> = (0..m_batch).map(|k| k as i32).collect();
    let batch_phys: Vec<i32> = (0..m_batch)
        .map(|k| block_table[k / 16] * 16 + (k % 16) as i32)
        .collect();
    let q_all_h: Vec<f32> = (0..m_batch * q_all_dim)
        .map(|i| (((i * 13 + 7) as f32) * 0.017).sin() * 0.65)
        .collect();
    let kv_raw_h: Vec<f32> = (0..m_batch * kv_raw_dim)
        .map(|i| (((i * 19 + 3) as f32) * 0.023).cos() * 0.75)
        .collect();
    let kv_norm_w: Vec<f32> = (0..kv_lora)
        .map(|i| 0.85 + 0.3 * ((i as f32) * 0.09).sin())
        .collect();
    let w_f16_h: Vec<u16> = (0..n_head * head_stride * kv_lora)
        .map(|i| f32_to_f16_rne((((i * 29 + 11) as f32) * 0.011).sin() * 0.12))
        .collect();

    let d_q_all = ctx.alloc_bytes(q_all_h.len() * 4)?;
    let d_kv_raw = ctx.alloc_bytes(kv_raw_h.len() * 4)?;
    let d_kv_raw_ref = ctx.alloc_bytes(kv_raw_h.len() * 4)?;
    let d_kv_nw = ctx.alloc_bytes(kv_norm_w.len() * 4)?;
    let d_w_f16 = ctx.alloc_bytes(w_f16_h.len() * 2)?;
    let d_bt = ctx.alloc_bytes(block_table.len() * 4)?;
    let d_bpos = ctx.alloc_bytes(batch_pos.len() * 4)?;
    let d_bphys = ctx.alloc_bytes(batch_phys.len() * 4)?;
    d_q_all.upload_async(&q_all_h, stream)?;
    d_kv_raw.upload_async(&kv_raw_h, stream)?;
    d_kv_raw_ref.upload_async(&kv_raw_h, stream)?;
    d_kv_nw.upload_async(&kv_norm_w, stream)?;
    d_w_f16.upload_async(&w_f16_h, stream)?;
    d_bt.upload_async(&block_table, stream)?;
    d_bpos.upload_async(&batch_pos, stream)?;
    d_bphys.upload_async(&batch_phys, stream)?;

    let d_kv_q8_b = ctx.alloc_bytes(total_slots * kv_lora)?;
    let d_kv_sc_b = ctx.alloc_bytes(total_slots * n_groups * 2)?;
    let d_kpe_b = ctx.alloc_bytes(total_slots * rope_dim * 2)?;
    let d_q_pe_b = ctx.alloc_bytes(m_batch * n_head * rope_dim * 4)?;
    let d_q_abs_b = ctx.alloc_bytes(m_batch * n_head * kv_lora * 4)?;
    let d_lat_b = ctx.alloc_bytes(m_batch * n_head * kv_lora * 4)?;
    let d_concat_b = ctx.alloc_bytes(m_batch * concat_dim * 4)?;
    let sel_stride = 16usize;
    let d_sel_len_z = ctx.alloc_bytes(m_batch * 4)?;
    let d_sel_pos_b = ctx.alloc_bytes(m_batch * sel_stride * 4)?;
    let sel_len_zeros = vec![0i32; m_batch];
    d_sel_len_z.upload_async(&sel_len_zeros, stream)?;

    kernels.launch_mla_prep_kv_store_q8_batch(
        d_kv_raw.as_device_ptr(),
        d_kv_nw.as_device_ptr(),
        d_bpos.as_device_ptr(),
        d_bphys.as_device_ptr(),
        d_kv_q8_b.as_device_ptr(),
        d_kv_sc_b.as_device_ptr(),
        d_kpe_b.as_device_ptr(),
        m_batch,
        kv_lora,
        rope_dim,
        rms_eps,
        rope_theta,
    )?;
    kernels.launch_mla_extract_rope_q_pe_batch(
        d_q_all.as_device_ptr(),
        d_bpos.as_device_ptr(),
        d_q_pe_b.as_device_ptr(),
        m_batch,
        n_head,
        qk_nope,
        rope_dim,
        rope_theta,
    )?;
    kernels.launch_mla_absorb_q_f16_batch(
        d_q_all.as_device_ptr(),
        d_w_f16.as_device_ptr(),
        d_q_abs_b.as_device_ptr(),
        m_batch,
        n_head,
        qk_nope,
        rope_dim,
        head_stride,
        kv_lora,
    )?;
    kernels.launch_mla_prefill_batch_f32(
        d_q_abs_b.as_device_ptr(),
        d_q_pe_b.as_device_ptr(),
        d_kv_q8_b.as_device_ptr(),
        d_kv_sc_b.as_device_ptr(),
        d_kpe_b.as_device_ptr(),
        d_bt.as_device_ptr(),
        d_bpos.as_device_ptr(),
        d_sel_pos_b.as_device_ptr(),
        d_sel_len_z.as_device_ptr(),
        sel_stride,
        d_lat_b.as_device_ptr(),
        m_batch,
        n_head,
        kv_lora,
        rope_dim,
        kq_scale,
    )?;
    kernels.launch_mla_project_v_f16_batch(
        d_w_f16.as_device_ptr(),
        d_lat_b.as_device_ptr(),
        d_concat_b.as_device_ptr(),
        m_batch,
        n_head,
        v_dim,
        head_stride,
        qk_nope,
        kv_lora,
    )?;
    let mut gpu_concat_causal = vec![0.0f32; m_batch * concat_dim];
    d_concat_b.download_async(&mut gpu_concat_causal, stream)?;

    let d_kv_q8_r = ctx.alloc_bytes(total_slots * kv_lora)?;
    let d_kv_sc_r = ctx.alloc_bytes(total_slots * n_groups * 2)?;
    let d_kpe_r = ctx.alloc_bytes(total_slots * rope_dim * 2)?;
    let d_kv_cmpr_r = ctx.alloc_bytes(kv_lora * 4)?;
    let d_q_pe_r = ctx.alloc_bytes(n_head * rope_dim * 4)?;
    let d_q_abs_r = ctx.alloc_bytes(n_head * kv_lora * 4)?;
    let d_lat_r = ctx.alloc_bytes(n_head * kv_lora * 4)?;
    let d_sel_r = ctx.alloc_bytes(m_batch * 4)?;
    let d_concat_r = ctx.alloc_bytes(m_batch * concat_dim * 4)?;

    for k in 0..m_batch {
        let pos = batch_pos[k] as usize;
        let phys = batch_phys[k] as usize;
        let q_all_t = d_q_all.as_device_ptr() + (k * q_all_dim * 4) as u64;
        let kv_raw_t = d_kv_raw_ref.as_device_ptr() + (k * kv_raw_dim * 4) as u64;
        let k_pe_t = kv_raw_t + (kv_lora * 4) as u64;
        let concat_t = d_concat_r.as_device_ptr() + (k * concat_dim * 4) as u64;
        kernels.launch_rmsnorm_f32(
            kv_raw_t,
            d_kv_nw.as_device_ptr(),
            d_kv_cmpr_r.as_device_ptr(),
            kv_lora,
            rms_eps,
        )?;
        kernels.launch_extract_q_pe_f32(
            q_all_t,
            d_q_pe_r.as_device_ptr(),
            n_head,
            qk_nope,
            rope_dim,
        )?;
        kernels.launch_mla_rope_interleaved_f32(
            d_q_pe_r.as_device_ptr(),
            n_head,
            rope_dim,
            rope_dim,
            pos,
            rope_theta,
        )?;
        kernels.launch_mla_rope_interleaved_f32(
            k_pe_t,
            1,
            rope_dim,
            rope_dim,
            pos,
            rope_theta,
        )?;
        kernels.launch_mla_kv_q8_f16kpe_store(
            d_kv_cmpr_r.as_device_ptr(),
            k_pe_t,
            d_kv_q8_r.as_device_ptr(),
            d_kv_sc_r.as_device_ptr(),
            d_kpe_r.as_device_ptr(),
            phys,
            kv_lora,
            rope_dim,
        )?;
        let sel_k: Vec<i32> = (0..=pos).map(|t| batch_phys[t]).collect();
        d_sel_r.upload_at_async(0, &sel_k, stream)?;
        kernels.launch_mla_absorb_q_f16(
            q_all_t,
            d_w_f16.as_device_ptr(),
            d_q_abs_r.as_device_ptr(),
            n_head,
            qk_nope,
            rope_dim,
            head_stride,
            kv_lora,
        )?;
        kernels.launch_mla_q8_f16kpe_attn_decode(
            d_q_abs_r.as_device_ptr(),
            d_q_pe_r.as_device_ptr(),
            d_kv_q8_r.as_device_ptr(),
            d_kv_sc_r.as_device_ptr(),
            d_kpe_r.as_device_ptr(),
            d_sel_r.as_device_ptr(),
            sel_k.len(),
            d_lat_r.as_device_ptr(),
            n_head,
            kv_lora,
            rope_dim,
            kq_scale,
        )?;
        kernels.launch_mla_project_v_f16(
            d_w_f16.as_device_ptr(),
            d_lat_r.as_device_ptr(),
            concat_t,
            n_head,
            v_dim,
            head_stride,
            qk_nope,
            kv_lora,
        )?;
    }
    let mut ref_concat_causal = vec![0.0f32; m_batch * concat_dim];
    d_concat_r.download_async(&mut ref_concat_causal, stream)?;
    stream.synchronize()?;

    let err_causal = rel_l2_f32(&gpu_concat_causal, &ref_concat_causal);
    if !err_causal.is_finite() || err_causal > 1e-4 {
        return Err(format!(
            "batched MLA prefill causal parity rel_l2={err_causal:.3e} > 1e-4"
        ));
    }

    let mut sel_lens_idx = vec![0i32; m_batch];
    let mut sel_pos_idx = vec![0i32; m_batch * sel_stride];
    for k in 0..m_batch {
        if k >= 8 {
            let take = ((k + 1) / 2).min(sel_stride);
            sel_lens_idx[k] = take as i32;
            for j in 0..take {
                sel_pos_idx[k * sel_stride + j] = batch_phys[j * 2];
            }
        }
    }
    d_sel_len_z.upload_async(&sel_lens_idx, stream)?;
    d_sel_pos_b.upload_async(&sel_pos_idx, stream)?;
    kernels.launch_mla_prefill_batch_f32(
        d_q_abs_b.as_device_ptr(),
        d_q_pe_b.as_device_ptr(),
        d_kv_q8_b.as_device_ptr(),
        d_kv_sc_b.as_device_ptr(),
        d_kpe_b.as_device_ptr(),
        d_bt.as_device_ptr(),
        d_bpos.as_device_ptr(),
        d_sel_pos_b.as_device_ptr(),
        d_sel_len_z.as_device_ptr(),
        sel_stride,
        d_lat_b.as_device_ptr(),
        m_batch,
        n_head,
        kv_lora,
        rope_dim,
        kq_scale,
    )?;
    kernels.launch_mla_project_v_f16_batch(
        d_w_f16.as_device_ptr(),
        d_lat_b.as_device_ptr(),
        d_concat_b.as_device_ptr(),
        m_batch,
        n_head,
        v_dim,
        head_stride,
        qk_nope,
        kv_lora,
    )?;
    let mut gpu_concat_idx = vec![0.0f32; m_batch * concat_dim];
    d_concat_b.download_async(&mut gpu_concat_idx, stream)?;

    for k in 0..m_batch {
        let q_abs_t = d_q_abs_b.as_device_ptr() + (k * n_head * kv_lora * 4) as u64;
        let q_pe_t = d_q_pe_b.as_device_ptr() + (k * n_head * rope_dim * 4) as u64;
        let concat_t = d_concat_r.as_device_ptr() + (k * concat_dim * 4) as u64;
        let sel_k: Vec<i32> = if sel_lens_idx[k] > 0 {
            let sl = sel_lens_idx[k] as usize;
            sel_pos_idx[k * sel_stride..k * sel_stride + sl].to_vec()
        } else {
            (0..=k).map(|t| batch_phys[t]).collect()
        };
        d_sel_r.upload_at_async(0, &sel_k, stream)?;
        kernels.launch_mla_q8_f16kpe_attn_decode(
            q_abs_t,
            q_pe_t,
            d_kv_q8_b.as_device_ptr(),
            d_kv_sc_b.as_device_ptr(),
            d_kpe_b.as_device_ptr(),
            d_sel_r.as_device_ptr(),
            sel_k.len(),
            d_lat_r.as_device_ptr(),
            n_head,
            kv_lora,
            rope_dim,
            kq_scale,
        )?;
        kernels.launch_mla_project_v_f16(
            d_w_f16.as_device_ptr(),
            d_lat_r.as_device_ptr(),
            concat_t,
            n_head,
            v_dim,
            head_stride,
            qk_nope,
            kv_lora,
        )?;
    }
    let mut ref_concat_idx = vec![0.0f32; m_batch * concat_dim];
    d_concat_r.download_async(&mut ref_concat_idx, stream)?;
    stream.synchronize()?;

    let err_idx = rel_l2_f32(&gpu_concat_idx, &ref_concat_idx);
    if !err_idx.is_finite() || err_idx > 1e-4 {
        return Err(format!(
            "batched MLA prefill indexed parity rel_l2={err_idx:.3e} > 1e-4"
        ));
    }

    if kernels.cublaslt().is_some() {
        let qk_lat = kv_lora + rope_dim;
        let d_tc_q = ctx.alloc_bytes(m_batch * n_head * qk_lat * 2)?;
        let d_tc_kv = ctx.alloc_bytes(16 * 1024 * 1024)?;
        let ran_tc_causal = kernels.try_mla_prefill_batch_tc(
            d_q_abs_b.as_device_ptr(),
            d_q_pe_b.as_device_ptr(),
            d_kv_q8_b.as_device_ptr(),
            d_kv_sc_b.as_device_ptr(),
            d_kpe_b.as_device_ptr(),
            d_bt.as_device_ptr(),
            d_bpos.as_device_ptr(),
            0,
            0,
            0,
            d_lat_b.as_device_ptr(),
            m_batch,
            n_head,
            kv_lora,
            rope_dim,
            kq_scale,
            false,
            m_batch,
            d_tc_q.as_device_ptr(),
            d_tc_q.bytes(),
            d_tc_kv.as_device_ptr(),
            d_tc_kv.bytes(),
        )?;
        if !ran_tc_causal {
            return Err("try_mla_prefill_batch_tc causal returned false with cublaslt".to_string());
        }
        kernels.launch_mla_project_v_f16_batch(
            d_w_f16.as_device_ptr(),
            d_lat_b.as_device_ptr(),
            d_concat_b.as_device_ptr(),
            m_batch,
            n_head,
            v_dim,
            head_stride,
            qk_nope,
            kv_lora,
        )?;
        let mut tc_concat_causal = vec![0.0f32; m_batch * concat_dim];
        d_concat_b.download_async(&mut tc_concat_causal, stream)?;
        stream.synchronize()?;
        let err_tc_c = rel_l2_f32(&tc_concat_causal, &gpu_concat_causal);
        if !err_tc_c.is_finite() || err_tc_c > 5e-3 {
            return Err(format!(
                "try_mla_prefill_batch_tc causal parity rel_l2={err_tc_c:.3e} > 5e-3"
            ));
        }

        let mut all_idx_lens = vec![0i32; m_batch];
        let mut all_idx_pos = vec![0i32; m_batch * sel_stride];
        let mut max_all_sel = 0usize;
        for k in 0..m_batch {
            let take = ((k + 2) / 2).clamp(1, sel_stride);
            all_idx_lens[k] = take as i32;
            max_all_sel = max_all_sel.max(take);
            for j in 0..take {
                all_idx_pos[k * sel_stride + j] = batch_phys[(j * 2).min(m_batch - 1)];
            }
        }
        d_sel_len_z.upload_async(&all_idx_lens, stream)?;
        d_sel_pos_b.upload_async(&all_idx_pos, stream)?;
        kernels.launch_mla_prefill_batch_f32(
            d_q_abs_b.as_device_ptr(),
            d_q_pe_b.as_device_ptr(),
            d_kv_q8_b.as_device_ptr(),
            d_kv_sc_b.as_device_ptr(),
            d_kpe_b.as_device_ptr(),
            d_bt.as_device_ptr(),
            d_bpos.as_device_ptr(),
            d_sel_pos_b.as_device_ptr(),
            d_sel_len_z.as_device_ptr(),
            sel_stride,
            d_lat_b.as_device_ptr(),
            m_batch,
            n_head,
            kv_lora,
            rope_dim,
            kq_scale,
        )?;
        kernels.launch_mla_project_v_f16_batch(
            d_w_f16.as_device_ptr(),
            d_lat_b.as_device_ptr(),
            d_concat_b.as_device_ptr(),
            m_batch,
            n_head,
            v_dim,
            head_stride,
            qk_nope,
            kv_lora,
        )?;
        let mut ref_all_idx = vec![0.0f32; m_batch * concat_dim];
        d_concat_b.download_async(&mut ref_all_idx, stream)?;
        let ran_tc_idx = kernels.try_mla_prefill_batch_tc(
            d_q_abs_b.as_device_ptr(),
            d_q_pe_b.as_device_ptr(),
            d_kv_q8_b.as_device_ptr(),
            d_kv_sc_b.as_device_ptr(),
            d_kpe_b.as_device_ptr(),
            d_bt.as_device_ptr(),
            d_bpos.as_device_ptr(),
            d_sel_pos_b.as_device_ptr(),
            d_sel_len_z.as_device_ptr(),
            sel_stride,
            d_lat_b.as_device_ptr(),
            m_batch,
            n_head,
            kv_lora,
            rope_dim,
            kq_scale,
            true,
            max_all_sel,
            d_tc_q.as_device_ptr(),
            d_tc_q.bytes(),
            d_tc_kv.as_device_ptr(),
            d_tc_kv.bytes(),
        )?;
        if !ran_tc_idx {
            return Err("try_mla_prefill_batch_tc indexed returned false with cublaslt".to_string());
        }
        kernels.launch_mla_project_v_f16_batch(
            d_w_f16.as_device_ptr(),
            d_lat_b.as_device_ptr(),
            d_concat_b.as_device_ptr(),
            m_batch,
            n_head,
            v_dim,
            head_stride,
            qk_nope,
            kv_lora,
        )?;
        let mut tc_concat_idx = vec![0.0f32; m_batch * concat_dim];
        d_concat_b.download_async(&mut tc_concat_idx, stream)?;
        stream.synchronize()?;
        let err_tc_i = rel_l2_f32(&tc_concat_idx, &ref_all_idx);
        if !err_tc_i.is_finite() || err_tc_i > 5e-3 {
            return Err(format!(
                "try_mla_prefill_batch_tc indexed parity rel_l2={err_tc_i:.3e} > 5e-3"
            ));
        }

        let lg_m = 18usize;
        let lg_nh = 64usize;
        let lg_sel_k = 2048usize;
        let lg_kv_slots = 4096usize;
        let lg_q_abs: Vec<f32> = (0..lg_m * lg_nh * kv_lora)
            .map(|i| (((i * 13 + 7) % 1009) as f32) * 0.001 - 0.5)
            .collect();
        let lg_q_pe: Vec<f32> = (0..lg_m * lg_nh * rope_dim)
            .map(|i| (((i * 17 + 3) % 503) as f32) * 0.002 - 0.5)
            .collect();
        let lg_kv_q8: Vec<i8> = (0..lg_kv_slots * kv_lora)
            .map(|i| (((i * 23 + 11) % 241) as i32 - 120) as i8)
            .collect();
        let lg_kv_sc: Vec<u16> = (0..lg_kv_slots * n_groups)
            .map(|i| f32_to_f16_rne(0.004 + (((i * 5 + 1) % 29) as f32) * 0.0005))
            .collect();
        let lg_kpe: Vec<u16> = (0..lg_kv_slots * rope_dim)
            .map(|i| f32_to_f16_rne((((i * 19 + 1) % 257) as f32) * 0.004 - 0.5))
            .collect();
        let lg_sel_lens_v = vec![lg_sel_k as i32; lg_m];
        let mut lg_sel_pos_v = vec![0i32; lg_m * lg_sel_k];
        for k in 0..lg_m {
            for j in 0..lg_sel_k {
                lg_sel_pos_v[k * lg_sel_k + j] = ((j * 2 + (k % 2)) % lg_kv_slots) as i32;
            }
        }
        let d_lg_qa = ctx.alloc_bytes(lg_q_abs.len() * 4)?;
        let d_lg_qp = ctx.alloc_bytes(lg_q_pe.len() * 4)?;
        let d_lg_kq8 = ctx.alloc_bytes(lg_kv_q8.len())?;
        let d_lg_ksc = ctx.alloc_bytes(lg_kv_sc.len() * 2)?;
        let d_lg_kpe = ctx.alloc_bytes(lg_kpe.len() * 2)?;
        let d_lg_sl = ctx.alloc_bytes(lg_sel_lens_v.len() * 4)?;
        let d_lg_sp = ctx.alloc_bytes(lg_sel_pos_v.len() * 4)?;
        let d_lg_lat_tc = ctx.alloc_bytes(lg_m * lg_nh * kv_lora * 4)?;
        let d_lg_lat_ref = ctx.alloc_bytes(lg_m * lg_nh * kv_lora * 4)?;
        let d_lg_q_scr = ctx.alloc_bytes(24 * 1024 * 1024)?;
        let d_lg_kv_scr = ctx.alloc_bytes(128 * 1024 * 1024)?;
        d_lg_qa.upload_async(&lg_q_abs, stream)?;
        d_lg_qp.upload_async(&lg_q_pe, stream)?;
        d_lg_kq8.upload_async(&lg_kv_q8, stream)?;
        d_lg_ksc.upload_async(&lg_kv_sc, stream)?;
        d_lg_kpe.upload_async(&lg_kpe, stream)?;
        d_lg_sl.upload_async(&lg_sel_lens_v, stream)?;
        d_lg_sp.upload_async(&lg_sel_pos_v, stream)?;
        let ran_tc_mla_2048 = kernels.try_mla_prefill_batch_tc(
            d_lg_qa.as_device_ptr(),
            d_lg_qp.as_device_ptr(),
            d_lg_kq8.as_device_ptr(),
            d_lg_ksc.as_device_ptr(),
            d_lg_kpe.as_device_ptr(),
            0,
            0,
            d_lg_sp.as_device_ptr(),
            d_lg_sl.as_device_ptr(),
            lg_sel_k,
            d_lg_lat_tc.as_device_ptr(),
            lg_m,
            lg_nh,
            kv_lora,
            rope_dim,
            kq_scale,
            true,
            lg_sel_k,
            d_lg_q_scr.as_device_ptr(),
            d_lg_q_scr.bytes(),
            d_lg_kv_scr.as_device_ptr(),
            d_lg_kv_scr.bytes(),
        )?;
        if !ran_tc_mla_2048 {
            return Err(
                "try_mla_prefill_batch_tc returned false on GLM-5.3 64-head indexed-2048 geometry"
                    .to_string(),
            );
        }
        kernels.launch_mla_prefill_batch_f32(
            d_lg_qa.as_device_ptr(),
            d_lg_qp.as_device_ptr(),
            d_lg_kq8.as_device_ptr(),
            d_lg_ksc.as_device_ptr(),
            d_lg_kpe.as_device_ptr(),
            0,
            0,
            d_lg_sp.as_device_ptr(),
            d_lg_sl.as_device_ptr(),
            lg_sel_k,
            d_lg_lat_ref.as_device_ptr(),
            lg_m,
            lg_nh,
            kv_lora,
            rope_dim,
            kq_scale,
        )?;
        let mut tc_lat_2048 = vec![0.0f32; lg_m * lg_nh * kv_lora];
        let mut ref_lat_2048 = vec![0.0f32; lg_m * lg_nh * kv_lora];
        d_lg_lat_tc.download_async(&mut tc_lat_2048, stream)?;
        d_lg_lat_ref.download_async(&mut ref_lat_2048, stream)?;
        stream.synchronize()?;
        let err_mla_2048 = rel_l2_f32(&tc_lat_2048, &ref_lat_2048);
        if !err_mla_2048.is_finite() || err_mla_2048 > 5e-3 {
            return Err(format!(
                "try_mla_prefill_batch_tc 64-head indexed-2048 parity rel_l2={err_mla_2048:.3e} > 5e-3"
            ));
        }
    }

    let n_splits = 8usize;
    let d_sp_pos = ctx.alloc_bytes(16)?;
    let d_sp_slen = ctx.alloc_bytes(16)?;
    let d_sp_out = ctx.alloc_bytes(n_head * n_splits * kv_lora * 4)?;
    let d_sp_lse = ctx.alloc_bytes(n_head * n_splits * 4)?;
    let d_sp_lat = ctx.alloc_bytes(n_head * kv_lora * 4)?;
    for &(tok_k, custom_sel_len) in &[(4usize, 0usize), (19usize, 0usize), (19usize, 10usize)] {
        let q_abs_t = d_q_abs_b.as_device_ptr() + (tok_k * n_head * kv_lora * 4) as u64;
        let q_pe_t = d_q_pe_b.as_device_ptr() + (tok_k * n_head * rope_dim * 4) as u64;
        let pos_arr = [tok_k as i32];
        let slen_arr = [custom_sel_len as i32];
        d_sp_pos.upload_at_async(0, &pos_arr, stream)?;
        d_sp_slen.upload_at_async(0, &slen_arr, stream)?;
        let sel_k: Vec<i32> = if custom_sel_len > 0 {
            (0..custom_sel_len).map(|j| batch_phys[j * 2]).collect()
        } else {
            (0..=tok_k).map(|t| batch_phys[t]).collect()
        };
        d_sel_r.upload_at_async(0, &sel_k, stream)?;
        kernels.launch_mla_q8_f16kpe_attn_decode(
            q_abs_t,
            q_pe_t,
            d_kv_q8_b.as_device_ptr(),
            d_kv_sc_b.as_device_ptr(),
            d_kpe_b.as_device_ptr(),
            d_sel_r.as_device_ptr(),
            sel_k.len(),
            d_lat_r.as_device_ptr(),
            n_head,
            kv_lora,
            rope_dim,
            kq_scale,
        )?;
        let mut ref_sp = vec![0.0f32; n_head * kv_lora];
        d_lat_r.download_async(&mut ref_sp, stream)?;
        stream.synchronize()?;

        for &(mode_lbl, direct_out_ptr) in &[
            ("direct_single", d_sp_lat.as_device_ptr()),
            ("splitk_combine", 0u64),
        ] {
            kernels.launch_mla_q8_splitk_f32(
                q_abs_t,
                q_pe_t,
                d_kv_q8_b.as_device_ptr(),
                d_kv_sc_b.as_device_ptr(),
                d_kpe_b.as_device_ptr(),
                d_bt.as_device_ptr(),
                d_sp_pos.as_device_ptr(),
                d_sel_r.as_device_ptr(),
                d_sp_slen.as_device_ptr(),
                d_sp_out.as_device_ptr(),
                d_sp_lse.as_device_ptr(),
                direct_out_ptr,
                n_head,
                n_splits,
                kv_lora,
                rope_dim,
                kq_scale,
            )?;
            kernels.launch_mla_q8_splitk_combine_f32(
                d_sp_out.as_device_ptr(),
                d_sp_lse.as_device_ptr(),
                d_sp_lat.as_device_ptr(),
                n_head,
                n_splits,
                kv_lora,
            )?;
            let mut got_sp = vec![0.0f32; n_head * kv_lora];
            d_sp_lat.download_async(&mut got_sp, stream)?;
            stream.synchronize()?;
            let sp_err = rel_l2_f32(&got_sp, &ref_sp);
            if !sp_err.is_finite() || sp_err > 1e-4 {
                return Err(format!(
                    "k_glm53_mla_q8_splitk({mode_lbl}) tok={tok_k} sel={custom_sel_len} rel_l2={sp_err:.3e} > 1e-4"
                ));
            }
        }
    }

    let w_rows = n_head * head_stride;
    let w_i8: Vec<i8> = (0..w_rows * kv_lora)
        .map(|i| (((i * 19 + 5) % 241) as i32 - 120) as i8)
        .collect();
    let w_i8_ng = kv_lora / 64;
    let w_i8_s: Vec<u16> = (0..w_rows * w_i8_ng)
        .map(|i| f32_to_f16_rne(0.002 + 0.001 * ((i % 5) as f32)))
        .collect();
    let d_wi8 = ctx.alloc_bytes(w_i8.len())?;
    let d_wi8s = ctx.alloc_bytes(w_i8_s.len() * 2)?;
    let d_wf16_tmp = ctx.alloc_bytes(w_rows * kv_lora * 2)?;
    d_wi8.upload_async(&w_i8, stream)?;
    d_wi8s.upload_async(&w_i8_s, stream)?;
    kernels.launch_int8_g64_reconstruct_f16(
        d_wi8.as_device_ptr(),
        d_wi8s.as_device_ptr(),
        d_wf16_tmp.as_device_ptr(),
        w_rows,
        kv_lora,
    )?;

    let w_fp8: Vec<u8> = (0..w_rows * kv_lora)
        .map(|i| {
            let b = ((i * 23 + 11) & 0x3f) as u8 | if (i & 1) == 0 { 0 } else { 0x80 };
            if (b & 0x7f) == 0x7f { b & 0xfe } else { b }
        })
        .collect();
    let w_fp8_s: Vec<f32> = (0..w_rows.div_ceil(128) * kv_lora.div_ceil(128))
        .map(|i| 0.03 + 0.01 * ((i % 4) as f32))
        .collect();
    let d_wfp8 = ctx.alloc_bytes(w_fp8.len())?;
    let d_wfp8s = ctx.alloc_bytes(w_fp8_s.len() * 4)?;
    let d_wf16_fp8 = ctx.alloc_bytes(w_rows * kv_lora * 2)?;
    d_wfp8.upload_async(&w_fp8, stream)?;
    d_wfp8s.upload_async(&w_fp8_s, stream)?;
    kernels.launch_fp8_e4m3_b128_reconstruct_f16(
        d_wfp8.as_device_ptr(),
        d_wfp8s.as_device_ptr(),
        d_wf16_fp8.as_device_ptr(),
        w_rows,
        kv_lora,
    )?;

    let w_bf16: Vec<u16> = (0..w_rows * kv_lora)
        .map(|i| f32_to_bf16_u16_rne((((i * 31 + 7) as f32) * 0.013).sin() * 0.14))
        .collect();
    let d_wbf16 = ctx.alloc_bytes(w_bf16.len() * 2)?;
    let d_wf16_bf = ctx.alloc_bytes(w_rows * kv_lora * 2)?;
    d_wbf16.upload_async(&w_bf16, stream)?;
    kernels.launch_bf16_to_f16_reconstruct(
        d_wbf16.as_device_ptr(),
        d_wf16_bf.as_device_ptr(),
        w_bf16.len(),
    )?;

    let d_qabs_dir = ctx.alloc_bytes(m_batch * n_head * kv_lora * 4)?;
    let d_qabs_ref = ctx.alloc_bytes(m_batch * n_head * kv_lora * 4)?;
    let d_conc_dir = ctx.alloc_bytes(m_batch * concat_dim * 4)?;
    let d_conc_ref = ctx.alloc_bytes(m_batch * concat_dim * 4)?;
    for &mb in &[1usize, m_batch] {
        kernels.launch_mla_absorb_q_int8_g64_batch(
            d_q_all.as_device_ptr(),
            d_wi8.as_device_ptr(),
            d_wi8s.as_device_ptr(),
            d_qabs_dir.as_device_ptr(),
            mb,
            n_head,
            qk_nope,
            rope_dim,
            head_stride,
            kv_lora,
        )?;
        kernels.launch_mla_absorb_q_f16_batch(
            d_q_all.as_device_ptr(),
            d_wf16_tmp.as_device_ptr(),
            d_qabs_ref.as_device_ptr(),
            mb,
            n_head,
            qk_nope,
            rope_dim,
            head_stride,
            kv_lora,
        )?;
        kernels.launch_mla_project_v_int8_g64_batch(
            d_wi8.as_device_ptr(),
            d_wi8s.as_device_ptr(),
            d_lat_b.as_device_ptr(),
            d_conc_dir.as_device_ptr(),
            mb,
            n_head,
            v_dim,
            head_stride,
            qk_nope,
            kv_lora,
        )?;
        kernels.launch_mla_project_v_f16_batch(
            d_wf16_tmp.as_device_ptr(),
            d_lat_b.as_device_ptr(),
            d_conc_ref.as_device_ptr(),
            mb,
            n_head,
            v_dim,
            head_stride,
            qk_nope,
            kv_lora,
        )?;
        let mut gq = vec![0.0f32; mb * n_head * kv_lora];
        let mut rq = vec![0.0f32; mb * n_head * kv_lora];
        let mut gc = vec![0.0f32; mb * concat_dim];
        let mut rc = vec![0.0f32; mb * concat_dim];
        d_qabs_dir.download_at_async(0, &mut gq, stream)?;
        d_qabs_ref.download_at_async(0, &mut rq, stream)?;
        d_conc_dir.download_at_async(0, &mut gc, stream)?;
        d_conc_ref.download_at_async(0, &mut rc, stream)?;
        stream.synchronize()?;
        let e1 = rel_l2_f32(&gq, &rq);
        let e2 = rel_l2_f32(&gc, &rc);
        if !e1.is_finite() || e1 > 1e-3 || !e2.is_finite() || e2 > 1e-3 {
            return Err(format!(
                "direct MLA int8_g64 m={mb} absorb={e1:.3e} proj_v={e2:.3e} > 1e-3"
            ));
        }

        kernels.launch_mla_absorb_q_fp8_b128_batch(
            d_q_all.as_device_ptr(),
            d_wfp8.as_device_ptr(),
            d_wfp8s.as_device_ptr(),
            d_qabs_dir.as_device_ptr(),
            mb,
            n_head,
            qk_nope,
            rope_dim,
            head_stride,
            kv_lora,
        )?;
        kernels.launch_mla_absorb_q_f16_batch(
            d_q_all.as_device_ptr(),
            d_wf16_fp8.as_device_ptr(),
            d_qabs_ref.as_device_ptr(),
            mb,
            n_head,
            qk_nope,
            rope_dim,
            head_stride,
            kv_lora,
        )?;
        kernels.launch_mla_project_v_fp8_b128_batch(
            d_wfp8.as_device_ptr(),
            d_wfp8s.as_device_ptr(),
            d_lat_b.as_device_ptr(),
            d_conc_dir.as_device_ptr(),
            mb,
            n_head,
            v_dim,
            head_stride,
            qk_nope,
            kv_lora,
        )?;
        kernels.launch_mla_project_v_f16_batch(
            d_wf16_fp8.as_device_ptr(),
            d_lat_b.as_device_ptr(),
            d_conc_ref.as_device_ptr(),
            mb,
            n_head,
            v_dim,
            head_stride,
            qk_nope,
            kv_lora,
        )?;
        d_qabs_dir.download_at_async(0, &mut gq, stream)?;
        d_qabs_ref.download_at_async(0, &mut rq, stream)?;
        d_conc_dir.download_at_async(0, &mut gc, stream)?;
        d_conc_ref.download_at_async(0, &mut rc, stream)?;
        stream.synchronize()?;
        let f1 = rel_l2_f32(&gq, &rq);
        let f2 = rel_l2_f32(&gc, &rc);
        if !f1.is_finite() || f1 > 1e-3 || !f2.is_finite() || f2 > 1e-3 {
            return Err(format!(
                "direct MLA fp8_b128 m={mb} absorb={f1:.3e} proj_v={f2:.3e} > 1e-3"
            ));
        }

        kernels.launch_mla_absorb_q_bf16_batch(
            d_q_all.as_device_ptr(),
            d_wbf16.as_device_ptr(),
            d_qabs_dir.as_device_ptr(),
            mb,
            n_head,
            qk_nope,
            rope_dim,
            head_stride,
            kv_lora,
        )?;
        kernels.launch_mla_absorb_q_f16_batch(
            d_q_all.as_device_ptr(),
            d_wf16_bf.as_device_ptr(),
            d_qabs_ref.as_device_ptr(),
            mb,
            n_head,
            qk_nope,
            rope_dim,
            head_stride,
            kv_lora,
        )?;
        kernels.launch_mla_project_v_bf16_batch(
            d_wbf16.as_device_ptr(),
            d_lat_b.as_device_ptr(),
            d_conc_dir.as_device_ptr(),
            mb,
            n_head,
            v_dim,
            head_stride,
            qk_nope,
            kv_lora,
        )?;
        kernels.launch_mla_project_v_f16_batch(
            d_wf16_bf.as_device_ptr(),
            d_lat_b.as_device_ptr(),
            d_conc_ref.as_device_ptr(),
            mb,
            n_head,
            v_dim,
            head_stride,
            qk_nope,
            kv_lora,
        )?;
        d_qabs_dir.download_at_async(0, &mut gq, stream)?;
        d_qabs_ref.download_at_async(0, &mut rq, stream)?;
        d_conc_dir.download_at_async(0, &mut gc, stream)?;
        d_conc_ref.download_at_async(0, &mut rc, stream)?;
        stream.synchronize()?;
        let b1 = rel_l2_f32(&gq, &rq);
        let b2 = rel_l2_f32(&gc, &rc);
        if !b1.is_finite() || b1 > 1e-3 || !b2.is_finite() || b2 > 1e-3 {
            return Err(format!(
                "direct MLA bf16 m={mb} absorb={b1:.3e} proj_v={b2:.3e} > 1e-3"
            ));
        }
    }

    let idx_h = 4usize;
    let idx_d = 128usize;
    let idx_g = idx_d / 32;
    let iq_init: Vec<f32> = (0..m_batch * idx_h * idx_d)
        .map(|i| (((i * 7 + 5) as f32) * 0.031).sin() * 0.8)
        .collect();
    let ik_init: Vec<f32> = (0..m_batch * idx_d)
        .map(|i| (((i * 11 + 2) as f32) * 0.043).cos() * 0.9)
        .collect();
    let d_iq_b = ctx.alloc_bytes(iq_init.len() * 4)?;
    let d_ik_b = ctx.alloc_bytes(ik_init.len() * 4)?;
    let d_iq_r = ctx.alloc_bytes(iq_init.len() * 4)?;
    let d_ik_r = ctx.alloc_bytes(ik_init.len() * 4)?;
    let d_ik_q8_b = ctx.alloc_bytes(total_slots * idx_d)?;
    let d_ik_sc_b = ctx.alloc_bytes(total_slots * idx_g * 2)?;
    let d_ik_q8_r = ctx.alloc_bytes(total_slots * idx_d)?;
    let d_ik_sc_r = ctx.alloc_bytes(total_slots * idx_g * 2)?;
    d_iq_b.upload_async(&iq_init, stream)?;
    d_ik_b.upload_async(&ik_init, stream)?;
    d_iq_r.upload_async(&iq_init, stream)?;
    d_ik_r.upload_async(&ik_init, stream)?;

    kernels.launch_idx_rope_store_q8_batch(
        d_iq_b.as_device_ptr(),
        d_ik_b.as_device_ptr(),
        d_bpos.as_device_ptr(),
        d_bphys.as_device_ptr(),
        d_ik_q8_b.as_device_ptr(),
        d_ik_sc_b.as_device_ptr(),
        m_batch,
        idx_h,
        idx_d,
        rope_dim,
        rope_theta,
    )?;
    for k in 0..m_batch {
        let pos = batch_pos[k] as usize;
        let phys = batch_phys[k] as usize;
        let iq_t = d_iq_r.as_device_ptr() + (k * idx_h * idx_d * 4) as u64;
        let ik_t = d_ik_r.as_device_ptr() + (k * idx_d * 4) as u64;
        kernels.launch_mla_rope_interleaved_f32(iq_t, idx_h, idx_d, rope_dim, pos, rope_theta)?;
        kernels.launch_mla_rope_interleaved_f32(ik_t, 1, idx_d, rope_dim, pos, rope_theta)?;
        kernels.launch_idx_k_q8_store(
            ik_t,
            d_ik_q8_r.as_device_ptr(),
            d_ik_sc_r.as_device_ptr(),
            phys,
            idx_d,
        )?;
    }
    let mut got_iq = vec![0.0f32; iq_init.len()];
    let mut ref_iq = vec![0.0f32; iq_init.len()];
    let mut got_q8 = vec![0u8; total_slots * idx_d];
    let mut ref_q8 = vec![0u8; total_slots * idx_d];
    let mut got_sc = vec![0u16; total_slots * idx_g];
    let mut ref_sc = vec![0u16; total_slots * idx_g];
    d_iq_b.download_async(&mut got_iq, stream)?;
    d_iq_r.download_async(&mut ref_iq, stream)?;
    d_ik_q8_b.download_async(&mut got_q8, stream)?;
    d_ik_q8_r.download_async(&mut ref_q8, stream)?;
    d_ik_sc_b.download_async(&mut got_sc, stream)?;
    d_ik_sc_r.download_async(&mut ref_sc, stream)?;
    stream.synchronize()?;

    let iq_err = rel_l2_f32(&got_iq, &ref_iq);
    if !iq_err.is_finite() || iq_err > 1e-6 {
        return Err(format!(
            "k_glm53_idx_rope_store_q8_batch iq rel_l2={iq_err:.3e} > 1e-6"
        ));
    }
    for &phys_i in &batch_phys {
        let p = phys_i as usize;
        if got_q8[p * idx_d..(p + 1) * idx_d] != ref_q8[p * idx_d..(p + 1) * idx_d] {
            return Err(format!(
                "k_glm53_idx_rope_store_q8_batch q8 mismatch at phys={p}"
            ));
        }
        if got_sc[p * idx_g..(p + 1) * idx_g] != ref_sc[p * idx_g..(p + 1) * idx_g] {
            return Err(format!(
                "k_glm53_idx_rope_store_q8_batch scales mismatch at phys={p}"
            ));
        }
    }

    Ok(err_causal.max(err_idx))
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct SynthSafetensors {
    tensors: BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>,
    meta: BTreeMap<String, String>,
}

impl SynthSafetensors {
    fn new() -> Self {
        Self {
            tensors: BTreeMap::new(),
            meta: BTreeMap::new(),
        }
    }

    fn add(&mut self, name: &str, dtype: &'static str, shape: Vec<usize>, bytes: Vec<u8>) {
        self.tensors.insert(name.to_string(), (dtype, shape, bytes));
    }

    fn add_f32(&mut self, name: &str, shape: Vec<usize>, vals: &[f32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.add(name, "F32", shape, bytes);
    }

    fn add_bf16(&mut self, name: &str, shape: Vec<usize>, vals: &[f32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            bytes.extend_from_slice(&f32_to_bf16_u16_rne(v).to_le_bytes());
        }
        self.add(name, "BF16", shape, bytes);
    }

    fn add_trellis_16x16(
        &mut self,
        prefix: &str,
        in_f: usize,
        out_f: usize,
        bits: u8,
        salt: usize,
        shared_suh: bool,
    ) -> Result<(), String> {
        let tr = synthetic_trellis_bytes(in_f, out_f, bits, salt)?;
        let kt = in_f / 16;
        let nt = out_f / 16;
        self.add(
            &format!("{prefix}.trellis"),
            "I16",
            vec![kt, nt, 16 * (bits as usize)],
            tr,
        );
        if !shared_suh {
            let suh: Vec<f32> = (0..in_f)
                .map(|i| if ((i + salt) & 1) == 0 { 0.25 } else { -0.25 })
                .collect();
            self.add_f32(&format!("{prefix}.suh"), vec![in_f], &suh);
        }
        let svh: Vec<f32> = (0..out_f)
            .map(|i| 0.08 + 0.01 * (((i + salt) % 7) as f32))
            .collect();
        self.add_f32(&format!("{prefix}.svh"), vec![out_f], &svh);
        self.add(
            &format!("{prefix}.mul1"),
            "U32",
            vec![1],
            0x83DC_D12Du32.to_le_bytes().to_vec(),
        );
        Ok(())
    }

    fn add_unit128_trellis(
        &mut self,
        prefix: &str,
        in_f: usize,
        out_f: usize,
        bits: u8,
        in_major: bool,
        salt: usize,
    ) -> Result<(), String> {
        let tb = trellis_tile_bytes(bits)?;
        let (n_units, unit_bytes) = if in_major {
            (in_f / 128, (out_f / 128) * 64 * tb)
        } else {
            (out_f / 128, (in_f / 16) * 8 * tb)
        };
        let mut raw = vec![0u8; n_units * unit_bytes];
        for (j, dst) in raw.iter_mut().enumerate() {
            *dst = ((53usize.wrapping_mul(j).wrapping_add(17 + salt * 11)) & 0xff) as u8;
        }
        self.add(
            &format!("{prefix}.trellis"),
            "U8",
            vec![n_units, unit_bytes],
            raw,
        );
        let suh: Vec<f32> = (0..in_f)
            .map(|i| if ((i + salt) & 1) == 0 { 0.2 } else { -0.2 })
            .collect();
        let svh: Vec<f32> = (0..out_f)
            .map(|i| 0.07 + 0.01 * (((i + salt) % 5) as f32))
            .collect();
        self.add_f32(&format!("{prefix}.suh"), vec![in_f], &suh);
        self.add_f32(&format!("{prefix}.svh"), vec![out_f], &svh);
        Ok(())
    }

    fn add_mxfp8(&mut self, prefix: &str, out_f: usize, in_f: usize, salt: usize) {
        let w: Vec<u8> = (0..out_f * in_f)
            .map(|i| {
                let b = (((i * 23 + salt * 7 + 5) & 0x3f) as u8) | if (i & 1) == 0 { 0 } else { 0x80 };
                if (b & 0x7f) == 0x7f {
                    b & 0xfe
                } else {
                    b
                }
            })
            .collect();
        let e8m0 = vec![123u8; out_f * (in_f / 32)];
        self.add(&format!("{prefix}.fp8"), "F8_E4M3", vec![out_f, in_f], w);
        self.add(&format!("{prefix}.e8m0"), "U8", vec![out_f, in_f / 32], e8m0);
    }

    fn add_fp8_b128(&mut self, prefix: &str, out_f: usize, in_f: usize, salt: usize) {
        let w: Vec<u8> = (0..out_f * in_f)
            .map(|i| {
                let b = (((i * 19 + salt * 5 + 3) & 0x3f) as u8) | if (i & 1) == 0 { 0 } else { 0x80 };
                if (b & 0x7f) == 0x7f {
                    b & 0xfe
                } else {
                    b
                }
            })
            .collect();
        let sr = out_f.div_ceil(128);
        let sc = in_f.div_ceil(128);
        let scales = vec![0.04f32; sr * sc];
        self.add(&format!("{prefix}.weight"), "F8_E4M3", vec![out_f, in_f], w);
        self.add_f32(&format!("{prefix}.weight_scale_inv"), vec![sr, sc], &scales);
    }

    fn add_int8_g64(&mut self, prefix: &str, out_f: usize, in_f: usize, salt: usize) {
        let w: Vec<u8> = (0..out_f * in_f)
            .map(|i| ((((i * 13 + salt * 11) % 61) as i32 - 30) as i8) as u8)
            .collect();
        let ng = in_f / 64;
        let mut s_bytes = Vec::with_capacity(out_f * ng * 2);
        for i in 0..(out_f * ng) {
            let s = f32_to_f16_rne(0.015 + 0.002 * ((i % 5) as f32));
            s_bytes.extend_from_slice(&s.to_le_bytes());
        }
        self.add(&format!("{prefix}.q8"), "I8", vec![out_f, in_f], w);
        self.add(&format!("{prefix}.s8"), "F16", vec![out_f, ng], s_bytes);
    }

    fn write_to(&self, path: &Path) -> Result<(), String> {
        let mut hdr = String::from("{");
        let mut first = true;
        if !self.meta.is_empty() {
            hdr.push_str("\"__metadata__\":{");
            for (mi, (k, v)) in self.meta.iter().enumerate() {
                if mi > 0 {
                    hdr.push(',');
                }
                hdr.push('"');
                hdr.push_str(k);
                hdr.push_str("\":\"");
                for ch in v.chars() {
                    if ch == '"' || ch == '\\' {
                        hdr.push('\\');
                    }
                    hdr.push(ch);
                }
                hdr.push('"');
            }
            hdr.push('}');
            first = false;
        }
        let mut cur_off = 0usize;
        let mut blob = Vec::new();
        for (name, (dtype, shape, bytes)) in &self.tensors {
            let start = cur_off;
            let end = start + bytes.len();
            blob.extend_from_slice(bytes);
            cur_off = end;
            if !first {
                hdr.push(',');
            }
            first = false;
            hdr.push('"');
            hdr.push_str(name);
            hdr.push_str("\":{\"dtype\":\"");
            hdr.push_str(dtype);
            hdr.push_str("\",\"shape\":[");
            for (si, dim) in shape.iter().enumerate() {
                if si > 0 {
                    hdr.push(',');
                }
                hdr.push_str(&dim.to_string());
            }
            hdr.push_str(&format!("],\"data_offsets\":[{start},{end}]}}"));
        }
        hdr.push('}');
        let hdr_bytes = hdr.as_bytes();
        let mut out = Vec::with_capacity(8 + hdr_bytes.len() + blob.len());
        out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(hdr_bytes);
        out.extend_from_slice(&blob);
        std::fs::write(path, &out).map_err(|e| format!("write {}: {e}", path.display()))
    }
}

fn build_synthetic_e2e_model_dir(dir: &Path) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    let embd = 128usize;
    let vocab = 256usize;
    let n_head = 4usize;
    let q_lora = 128usize;
    let kv_lora = 128usize;
    let qk_nope = 32usize;
    let qk_rope = 32usize;
    let v_dim = 32usize;
    let q_all = n_head * (qk_nope + qk_rope);
    let kv_exp = n_head * (qk_nope + v_dim);
    let idx_h = 4usize;
    let idx_d = 32usize;
    let inter = 128usize;
    let n_exp = 8usize;

    let cfg_json = format!(
        r#"{{
  "model_type": "glm_moe_dsa",
  "num_hidden_layers": 2,
  "num_nextn_predict_layers": 1,
  "hidden_size": {embd},
  "vocab_size": {vocab},
  "max_position_embeddings": 1024,
  "num_attention_heads": {n_head},
  "q_lora_rank": {q_lora},
  "kv_lora_rank": {kv_lora},
  "qk_nope_head_dim": {qk_nope},
  "qk_rope_head_dim": {qk_rope},
  "v_head_dim": {v_dim},
  "index_n_heads": {idx_h},
  "index_head_dim": {idx_d},
  "index_topk": 64,
  "index_topk_freq": 2,
  "index_skip_topk_offset": 1,
  "first_k_dense_replace": 1,
  "intermediate_size": {inter},
  "n_routed_experts": {n_exp},
  "num_experts_per_tok": 2,
  "n_shared_experts": 1,
  "moe_intermediate_size": {inter},
  "routed_scaling_factor": 2.5,
  "norm_topk_prob": true
}}"#
    );
    std::fs::write(dir.join("config.json"), cfg_json)
        .map_err(|e| format!("write config.json: {e}"))?;

    let manifest_json = r#"{
  "format": "exlr8-e4m3-v4",
  "profile": "synth-e2e",
  "codebook": "mul1-e4m3",
  "default_bits": 4,
  "shared_suh": true,
  "shards": ["model.safetensors"],
  "experts": {
    "1": {
      "0": {"gate": 4, "up": 4, "down": 4, "tier": "vram"},
      "1": {"gate": 4, "up": 4, "down": 4, "tier": "vram"},
      "2": {"gate": 3, "up": 3, "down": 3, "tier": "zone_a"},
      "3": {"gate": 3, "up": 3, "down": 3, "tier": "zone_a"},
      "4": {"gate": 3, "up": 3, "down": 3, "tier": "zone_a"},
      "5": {"gate": 4, "up": 4, "down": 4, "tier": "optane_pool"},
      "6": {"gate": 3, "up": 3, "down": 3, "tier": "optane_pool"},
      "7": {"gate": 2, "up": 2, "down": 2, "tier": "optane_pool"}
    }
  }
}"#;
    let manifest_path = dir.join("manifest.json");
    std::fs::write(&manifest_path, manifest_json)
        .map_err(|e| format!("write manifest.json: {e}"))?;

    let mut st = SynthSafetensors::new();
    st.meta.insert("format".to_string(), "exlr8-v2".to_string());
    let emb_vals: Vec<f32> = (0..vocab * embd)
        .map(|i| (((i * 17 + 3) as f32) * 0.05).sin() * 0.35)
        .collect();
    st.add_bf16("model.embed_tokens.weight", vec![vocab, embd], &emb_vals);
    st.add_f32("model.norm.weight", vec![embd], &vec![1.0f32; embd]);
    st.add_int8_g64("lm_head", vocab, embd, 3);

    for il in 0..3usize {
        let lp = format!("model.layers.{il}");
        st.add_f32(
            &format!("{lp}.input_layernorm.weight"),
            vec![embd],
            &vec![1.0f32; embd],
        );
        st.add_f32(
            &format!("{lp}.post_attention_layernorm.weight"),
            vec![embd],
            &vec![1.0f32; embd],
        );
        let ap = format!("{lp}.self_attn");
        if il == 0 {
            st.add_unit128_trellis(&format!("{ap}.q_a_proj"), embd, q_lora, 4, false, 10 + il)?;
            st.add_unit128_trellis(&format!("{ap}.o_proj"), n_head * v_dim, embd, 4, true, 20 + il)?;
        } else {
            st.add_trellis_16x16(&format!("{ap}.q_a_proj"), embd, q_lora, 4, 10 + il, false)?;
            st.add_trellis_16x16(&format!("{ap}.o_proj"), n_head * v_dim, embd, 4, 20 + il, false)?;
        }
        st.add_f32(
            &format!("{ap}.q_a_layernorm.weight"),
            vec![q_lora],
            &vec![1.0f32; q_lora],
        );
        st.add_trellis_16x16(&format!("{ap}.q_b_proj"), q_lora, q_all, 4, 30 + il, false)?;
        st.add_mxfp8(&format!("{ap}.kv_a_proj_with_mqa"), kv_lora + qk_rope, embd, 40 + il);
        st.add_f32(
            &format!("{ap}.kv_a_layernorm.weight"),
            vec![kv_lora],
            &vec![1.0f32; kv_lora],
        );
        if il == 2 {
            let kb_vals: Vec<f32> = (0..(n_head * qk_nope) * kv_lora)
                .map(|i| (((i * 7 + 5) as f32) * 0.04).sin() * 0.15)
                .collect();
            let vb_vals: Vec<f32> = (0..(n_head * v_dim) * kv_lora)
                .map(|i| (((i * 11 + 2) as f32) * 0.04).cos() * 0.15)
                .collect();
            st.add_bf16(&format!("{ap}.k_b_proj.weight"), vec![n_head * qk_nope, kv_lora], &kb_vals);
            st.add_bf16(&format!("{ap}.v_b_proj.weight"), vec![n_head * v_dim, kv_lora], &vb_vals);
        } else {
            st.add_fp8_b128(&format!("{ap}.kv_b_proj"), kv_exp, kv_lora, 50 + il);
        }

        if il == 0 {
            let ip = format!("{ap}.indexer");
            st.add_f32(&format!("{ip}.k_norm.weight"), vec![idx_d], &vec![1.0f32; idx_d]);
            st.add_f32(&format!("{ip}.k_norm.bias"), vec![idx_d], &vec![0.0f32; idx_d]);
            let wp_vals: Vec<f32> = (0..idx_h * embd)
                .map(|i| (((i * 13 + 1) as f32) * 0.03).sin() * 0.2)
                .collect();
            let wk_vals: Vec<f32> = (0..idx_d * embd)
                .map(|i| (((i * 17 + 2) as f32) * 0.03).cos() * 0.2)
                .collect();
            let wq_vals: Vec<f32> = (0..(idx_h * idx_d) * q_lora)
                .map(|i| (((i * 19 + 4) as f32) * 0.03).sin() * 0.2)
                .collect();
            st.add_bf16(&format!("{ip}.weights_proj.weight"), vec![idx_h, embd], &wp_vals);
            st.add_bf16(&format!("{ip}.wk.weight"), vec![idx_d, embd], &wk_vals);
            st.add_bf16(&format!("{ip}.wq_b.weight"), vec![idx_h * idx_d, q_lora], &wq_vals);

            let mp = format!("{lp}.mlp");
            st.add_trellis_16x16(&format!("{mp}.gate_proj"), embd, inter, 4, 60, false)?;
            st.add_trellis_16x16(&format!("{mp}.up_proj"), embd, inter, 4, 61, false)?;
            st.add_trellis_16x16(&format!("{mp}.down_proj"), inter, embd, 4, 62, false)?;
        } else {
            let mp = format!("{lp}.mlp");
            let rw_vals: Vec<f32> = (0..n_exp * embd)
                .map(|i| (((i * 29 + il * 7) as f32) * 0.05).sin() * 0.3)
                .collect();
            let rb_vals: Vec<f32> = (0..n_exp).map(|e| (e as f32) * 0.05).collect();
            st.add_bf16(&format!("{mp}.gate.weight"), vec![n_exp, embd], &rw_vals);
            st.add_f32(&format!("{mp}.gate.e_score_correction_bias"), vec![n_exp], &rb_vals);
            st.add_trellis_16x16(&format!("{mp}.shared_experts.gate_proj"), embd, inter, 4, 70 + il, false)?;
            st.add_trellis_16x16(&format!("{mp}.shared_experts.up_proj"), embd, inter, 4, 71 + il, false)?;
            st.add_trellis_16x16(&format!("{mp}.shared_experts.down_proj"), inter, embd, 4, 72 + il, false)?;
            let shared_suh: Vec<f32> = (0..embd)
                .map(|i| if (i & 1) == 0 { 0.25 } else { -0.25 })
                .collect();
            st.add_f32(&format!("{mp}.experts.suh"), vec![embd], &shared_suh);
            if il == 1 {
                let rank = 16usize;
                let la_vals: Vec<f32> = (0..embd * rank)
                    .map(|i| (((i * 11 + 3) as f32) * 0.05).sin() * 0.1)
                    .collect();
                let lb_vals: Vec<f32> = (0..rank * embd)
                    .map(|i| (((i * 13 + 5) as f32) * 0.05).cos() * 0.1)
                    .collect();
                st.add_bf16(&format!("{mp}.lowrank_a"), vec![embd, rank], &la_vals);
                st.add_bf16(&format!("{mp}.lowrank_b"), vec![rank, embd], &lb_vals);
            }
            for eid in 0..n_exp {
                let bits = match eid {
                    0 | 1 | 5 => 4u8,
                    7 => 2u8,
                    _ => 3u8,
                };
                let ep = format!("{mp}.experts.{eid}");
                let s = 100 + il * 30 + eid * 3;
                st.add_trellis_16x16(&format!("{ep}.gate_proj"), embd, inter, bits, s, true)?;
                st.add_trellis_16x16(&format!("{ep}.up_proj"), embd, inter, bits, s + 1, true)?;
                st.add_trellis_16x16(&format!("{ep}.down_proj"), inter, embd, bits, s + 2, false)?;
            }
        }
    }

    st.add_mxfp8("model.layers.2.eh_proj", embd, embd * 2, 200);
    st.add_f32("model.layers.2.enorm.weight", vec![embd], &vec![1.0f32; embd]);
    st.add_f32("model.layers.2.hnorm.weight", vec![embd], &vec![1.0f32; embd]);
    st.add_f32(
        "model.layers.2.shared_head.norm.weight",
        vec![embd],
        &vec![1.0f32; embd],
    );

    st.write_to(&dir.join("model.safetensors"))?;
    Ok(manifest_path)
}

fn verify_glm53_gpu_e2e_parity(device_id: i32) -> Result<(f64, f64, usize, usize), String> {
    let dir = std::env::temp_dir().join(format!(
        "ti_glm53_e2e_parity_{}",
        std::process::id()
    ));
    let _guard = TempDirGuard(dir.clone());
    let manifest_path = build_synthetic_e2e_model_dir(&dir)?;

    let make_cfg = |kv_quant: Glm53KvQuant, vcache_bytes: usize| {
        let mut rt_cfg = Glm53RuntimeConfig::default_for_track(Glm53Track::Full744bExlr8Bit332);
        rt_cfg.device_id = device_id;
        rt_cfg.max_context = 256;
        rt_cfg.max_slots = 2;
        rt_cfg.kv_quant = kv_quant;
        rt_cfg.n_threads = 4;
        rt_cfg.enable_mtp = true;
        rt_cfg.zone_a_cap_mib = 64;
        let mut gcfg = Glm53GpuConfig::default_for(
            Glm53ModelSource::Exlr8 {
                manifest_path: manifest_path.clone(),
                model_dir: dir.clone(),
                extra_shard_dirs: Vec::new(),
            },
            rt_cfg,
        );
        gcfg.prefill_chunk_tokens = 128;
        gcfg.attn_sub_chunk_tokens = 32;
        gcfg.vram_vcache_bytes = vcache_bytes;
        gcfg.zone_a_arena_bytes = 8 * 1024 * 1024;
        gcfg
    };

    let prompt = [1i32, 7, 13, 29];
    let pos_pf = [0i32, 1, 2, 3];
    let last_row = [prompt.len() - 1];

    let mut cpu_rt = Glm53GpuRuntime::open_cpu_fallback(make_cfg(Glm53KvQuant::F16, 0))?;
    let mut cpu_seq = cpu_rt.allocate_seq(&prompt)?;
    let cpu_slots = cpu_rt.reserve_positions(&mut cpu_seq, prompt.len())?;
    let cpu_refs = vec![&cpu_seq; prompt.len()];
    let cpu_l0 = cpu_rt.step_batch(&prompt, &pos_pf, &cpu_refs, &cpu_slots, &last_row)?;
    let tok1 = argmax_f32(&cpu_l0) as i32;
    let cpu_s1 = cpu_rt.reserve_positions(&mut cpu_seq, 1)?;
    let cpu_l1 = cpu_rt.step_batch(&[tok1], &[4], &[&cpu_seq], &cpu_s1, &[0])?;
    let tok2 = argmax_f32(&cpu_l1) as i32;
    let cpu_s2 = cpu_rt.reserve_positions(&mut cpu_seq, 1)?;
    let cpu_l2 = cpu_rt.step_batch(&[tok2], &[5], &[&cpu_seq], &cpu_s2, &[0])?;
    cpu_rt.free_seq(cpu_seq);

    let mut gpu_f16 = Glm53GpuRuntime::open(make_cfg(Glm53KvQuant::F16, 120 * 1024))?;
    let vcache_slots = gpu_f16.vcache_slot_count();
    if vcache_slots == 0 {
        return Err("E2E GPU parity expected vcache_slot_count() > 0".to_string());
    }
    let mut g_seq = gpu_f16.allocate_seq(&prompt)?;
    let g_slots = gpu_f16.reserve_positions(&mut g_seq, prompt.len())?;
    let g_refs = vec![&g_seq; prompt.len()];
    let gpu_l0 = gpu_f16.step_batch(&prompt, &pos_pf, &g_refs, &g_slots, &last_row)?;
    let g_s1 = gpu_f16.reserve_positions(&mut g_seq, 1)?;
    let gpu_l1 = gpu_f16.step_batch(&[tok1], &[4], &[&g_seq], &g_s1, &[0])?;
    let g_s2 = gpu_f16.reserve_positions(&mut g_seq, 1)?;
    let gpu_l2 = gpu_f16.step_batch(&[tok2], &[5], &[&g_seq], &g_s2, &[0])?;
    gpu_f16.free_seq(g_seq);

    let mut e2e_f16_max_rel_l2 = 0.0f64;
    for (step_idx, (gl, cl)) in [(&gpu_l0, &cpu_l0), (&gpu_l1, &cpu_l1), (&gpu_l2, &cpu_l2)]
        .iter()
        .enumerate()
    {
        let err = rel_l2_f32(gl, cl);
        if !err.is_finite() || err > 1e-4 {
            return Err(format!(
                "E2E GPU-vs-CPU F16 step {step_idx} rel_l2={err:.3e} > 1e-4"
            ));
        }
        let g_top = argmax_f32(gl);
        let c_top = argmax_f32(cl);
        if g_top != c_top {
            return Err(format!(
                "E2E GPU-vs-CPU F16 step {step_idx} top1 mismatch gpu={g_top} cpu={c_top}"
            ));
        }
        e2e_f16_max_rel_l2 = e2e_f16_max_rel_l2.max(err);
    }
    drop(gpu_f16);

    let mut gpu_q8 = Glm53GpuRuntime::open(make_cfg(Glm53KvQuant::Q8_0, 120 * 1024))?;
    let mut q_seq = gpu_q8.allocate_seq(&prompt)?;
    let q_slots = gpu_q8.reserve_positions(&mut q_seq, prompt.len())?;
    let q_refs = vec![&q_seq; prompt.len()];
    let q8_l0 = gpu_q8.step_batch(&prompt, &pos_pf, &q_refs, &q_slots, &last_row)?;
    let q_s1 = gpu_q8.reserve_positions(&mut q_seq, 1)?;
    let q8_l1 = gpu_q8.step_batch(&[tok1], &[4], &[&q_seq], &q_s1, &[0])?;
    let q_s2 = gpu_q8.reserve_positions(&mut q_seq, 1)?;
    let q8_l2 = gpu_q8.step_batch(&[tok2], &[5], &[&q_seq], &q_s2, &[0])?;
    let mut e2e_q8_rel_l2 = 0.0f64;
    for (step_idx, (ql, cl)) in [(&q8_l0, &cpu_l0), (&q8_l1, &cpu_l1), (&q8_l2, &cpu_l2)]
        .iter()
        .enumerate()
    {
        let err = rel_l2_f32(ql, cl);
        if !err.is_finite() || err > 5e-2 {
            return Err(format!(
                "E2E GPU Q8_0 step {step_idx} rel_l2={err:.3e} > 5e-2"
            ));
        }
        if argmax_f32(ql) != argmax_f32(cl) {
            return Err(format!(
                "E2E GPU Q8_0 step {step_idx} top1 mismatch gpu={} cpu={}",
                argmax_f32(ql),
                argmax_f32(cl)
            ));
        }
        e2e_q8_rel_l2 = e2e_q8_rel_l2.max(err);
    }
    let mut rng_state = 42u64;
    let tok3 = argmax_f32(&cpu_l2) as i32;
    let mut hist_q = prompt.to_vec();
    hist_q.push(tok1);
    hist_q.push(tok2);
    let drafts = gpu_q8.draft_tokens_with_history(
        tok3,
        5,
        &q_seq,
        &hist_q,
        2,
        &SamplingParams::default(),
        &mut rng_state,
    )?;
    let e2e_mtp_drafted = drafts.len();
    if !drafts.is_empty() {
        gpu_q8.finish_spec_verify(&mut q_seq, hist_q.len(), 0, hist_q.len())?;
        gpu_q8.notify_spec_outcome(e2e_mtp_drafted, 0, 1.0);
    }
    gpu_q8.free_seq(q_seq);
    gpu_q8.check_determinism_smoke(&prompt)?;

    let radix_24: Vec<i32> = (0..24).map(|i| ((i * 7 + 3) % 60) as i32).collect();
    let (r24_cached, _) = gpu_q8.check_radix_greedy_smoke(&radix_24, 6)?;
    if r24_cached != 16 {
        return Err(format!(
            "E2E radix-24 greedy parity expected cached=16, got {r24_cached}"
        ));
    }

    let radix_80: Vec<i32> = (0..80).map(|i| ((i * 11 + 5) % 60) as i32).collect();
    let pos_80: Vec<i32> = (0..80).map(|i| i as i32).collect();
    let mut cpu_s80 = cpu_rt.allocate_seq(&radix_80)?;
    let cpu_sl80 = cpu_rt.reserve_positions(&mut cpu_s80, radix_80.len())?;
    let cpu_r80 = vec![&cpu_s80; radix_80.len()];
    let cpu_l80 = cpu_rt.step_batch(
        &radix_80,
        &pos_80,
        &cpu_r80,
        &cpu_sl80,
        &[radix_80.len() - 1],
    )?;
    cpu_rt.free_seq(cpu_s80);

    let mut gpu_s80 = gpu_q8.allocate_seq(&radix_80)?;
    let gpu_sl80 = gpu_q8.reserve_positions(&mut gpu_s80, radix_80.len())?;
    let gpu_r80 = vec![&gpu_s80; radix_80.len()];
    let gpu_l80 = gpu_q8.step_batch(
        &radix_80,
        &pos_80,
        &gpu_r80,
        &gpu_sl80,
        &[radix_80.len() - 1],
    )?;
    gpu_q8.free_seq(gpu_s80);
    let tc80_err = rel_l2_f32(&gpu_l80, &cpu_l80);
    if !tc80_err.is_finite() || tc80_err > 1.5e-1 {
        return Err(format!(
            "E2E GPU Q8_0 80-tok TC prefill rel_l2={tc80_err:.3e} > 1.5e-1 (recon_w_f16 aliasing?)"
        ));
    }

    let (r80_cached, _) = gpu_q8.check_radix_greedy_smoke(&radix_80, 4)?;
    if r80_cached != 64 {
        return Err(format!(
            "E2E radix-80 greedy parity expected cached=64, got {r80_cached}"
        ));
    }

    let run_graph_vs_eager = |rt: &mut Glm53GpuRuntime, graphs: bool| -> Result<Vec<Vec<f32>>, String> {
        rt.set_cuda_graphs_enabled(graphs);
        let mut outs = Vec::new();
        let mut s = rt.allocate_seq(&radix_80)?;
        let sl0 = rt.reserve_positions(&mut s, radix_80.len())?;
        let r0 = vec![&s; radix_80.len()];
        let l0 = rt.step_batch(&radix_80, &pos_80, &r0, &sl0, &[radix_80.len() - 1])?;
        let t_next = argmax_f32(&l0) as i32;
        outs.push(l0);
        for d in 0..2usize {
            let p = radix_80.len() + d;
            let s1 = rt.reserve_positions(&mut s, 1)?;
            let ld = rt.step_batch(&[t_next], &[p as i32], &[&s], &s1, &[0])?;
            outs.push(ld);
        }
        rt.free_seq(s);

        let mut sc = rt.allocate_seq(&prompt)?;
        let sc0 = rt.reserve_positions(&mut sc, prompt.len())?;
        let rc0 = vec![&sc; prompt.len()];
        let _ = rt.step_batch(&prompt, &pos_pf, &rc0, &sc0, &[prompt.len() - 1])?;
        for &(m_ver, base_p) in &[(1usize, 4i32), (1usize, 5i32), (2usize, 6i32), (3usize, 8i32), (3usize, 11i32)] {
            let toks: Vec<i32> = (0..m_ver).map(|j| ((base_p as usize + j * 5) % 60) as i32).collect();
            let poss: Vec<i32> = (0..m_ver).map(|j| base_p + j as i32).collect();
            let slots = rt.reserve_positions(&mut sc, m_ver)?;
            let refs = vec![&sc; m_ver];
            let rows: Vec<usize> = (0..m_ver).collect();
            let lv = rt.step_batch(&toks, &poss, &refs, &slots, &rows)?;
            outs.push(lv);
        }
        rt.free_seq(sc);
        Ok(outs)
    };
    let graph_outs = run_graph_vs_eager(&mut gpu_q8, true)?;
    let eager_outs = run_graph_vs_eager(&mut gpu_q8, false)?;
    gpu_q8.set_cuda_graphs_enabled(true);
    for (idx, (go, eo)) in graph_outs.iter().zip(eager_outs.iter()).enumerate() {
        let err = rel_l2_f32(go, eo);
        if !err.is_finite() || err > 1e-6 {
            return Err(format!(
                "CUDA-Graph vs Eager parity step {idx} rel_l2={err:.3e} > 1e-6"
            ));
        }
        if argmax_f32(go) != argmax_f32(eo) {
            return Err(format!(
                "CUDA-Graph vs Eager parity step {idx} argmax mismatch graph={} eager={}",
                argmax_f32(go),
                argmax_f32(eo)
            ));
        }
    }

    Ok((
        e2e_f16_max_rel_l2,
        e2e_q8_rel_l2,
        vcache_slots,
        e2e_mtp_drafted,
    ))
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

fn dump_logits_file(
    rt: &mut Glm53GpuRuntime,
    out_path: &Path,
    tokens: &[i32],
) -> Result<(), String> {
    if tokens.is_empty() {
        return Err("--dump-logits requires non-empty prompt tokens".to_string());
    }
    let vocab = rt.vocab_size();
    let positions: Vec<i32> = (0..tokens.len()).map(|i| i as i32).collect();
    let logit_rows: Vec<usize> = (0..tokens.len()).collect();
    let mut seq = rt.allocate_seq(tokens)?;
    let slots = rt.reserve_positions(&mut seq, tokens.len())?;
    let seq_refs: Vec<&SeqKvState> = vec![&seq; tokens.len()];
    let flat_logits = rt.step_batch(tokens, &positions, &seq_refs, &slots, &logit_rows)?;
    rt.free_seq(seq);

    let ext = out_path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if ext == "bf16" || ext == "bin" {
        let mut raw = Vec::with_capacity(flat_logits.len() * 2);
        for &v in &flat_logits {
            raw.extend_from_slice(&f32_to_bf16_u16_rne(v).to_le_bytes());
        }
        std::fs::write(out_path, &raw)
            .map_err(|e| format!("write bf16 logits {}: {e}", out_path.display()))?;
        println!(
            "GLM53_DUMP_LOGITS_OK format=bf16 path={} steps={} vocab={vocab}",
            out_path.display(),
            tokens.len()
        );
        return Ok(());
    }

    let mut json = format!(
        "{{\"model\":\"glm-5.3\",\"quant_tier\":\"{}\",\"vocab_size\":{vocab},\"steps\":[",
        rt.track().as_str()
    );
    for step in 0..tokens.len() {
        if step > 0 {
            json.push(',');
        }
        json.push('{');
        if step + 1 < tokens.len() {
            json.push_str(&format!("\"target_id\":{},", tokens[step + 1]));
        }
        json.push_str("\"logits\":[");
        let row = &flat_logits[step * vocab..(step + 1) * vocab];
        for (vi, &lv) in row.iter().enumerate() {
            if vi > 0 {
                json.push(',');
            }
            json.push_str(&format!("{lv:.6}"));
        }
        json.push_str("]}");
    }
    json.push_str("]}");
    std::fs::write(out_path, json.as_bytes())
        .map_err(|e| format!("write json logits {}: {e}", out_path.display()))?;
    println!(
        "GLM53_DUMP_LOGITS_OK format=json path={} steps={} vocab={vocab}",
        out_path.display(),
        tokens.len()
    );
    Ok(())
}

struct SimpleHfVocab {
    piece_to_id: BTreeMap<String, i32>,
    id_to_piece: BTreeMap<i32, String>,
    max_piece_bytes: usize,
}

impl SimpleHfVocab {
    fn load(model_dir: &Path) -> Option<Self> {
        let path = model_dir.join("tokenizer.json");
        let raw = std::fs::read(&path).ok()?;
        let root = parse_json(&raw, false).ok()?;
        let mut piece_to_id = BTreeMap::new();
        let mut id_to_piece = BTreeMap::new();
        let mut max_piece_bytes = 1usize;

        if let Some(model_v) = root.get("model") {
            if let Some(JVal::Obj(vocab_entries)) = model_v.get("vocab") {
                for (piece, id_v) in vocab_entries {
                    if let Ok(id_i64) = id_v.as_i64() {
                        if id_i64 >= 0 {
                            let id = id_i64 as i32;
                            max_piece_bytes = max_piece_bytes.max(piece.len());
                            piece_to_id.insert(piece.clone(), id);
                            id_to_piece.insert(id, piece.clone());
                        }
                    }
                }
            }
        }
        if let Some(JVal::Arr(added)) = root.get("added_tokens") {
            for item in added {
                if let (Some(c_v), Some(id_v)) = (item.get("content"), item.get("id")) {
                    if let (Ok(piece), Ok(id_i64)) = (c_v.as_str(), id_v.as_i64()) {
                        if id_i64 >= 0 {
                            let id = id_i64 as i32;
                            max_piece_bytes = max_piece_bytes.max(piece.len());
                            piece_to_id.insert(piece.to_string(), id);
                            id_to_piece.insert(id, piece.to_string());
                        }
                    }
                }
            }
        }
        if piece_to_id.is_empty() {
            return None;
        }
        Some(Self {
            piece_to_id,
            id_to_piece,
            max_piece_bytes: max_piece_bytes.min(64),
        })
    }

    fn encode(&self, text: &str) -> Vec<i32> {
        let mut mapped = String::with_capacity(text.len() + 16);
        for ch in text.chars() {
            match ch {
                ' ' => mapped.push('\u{0120}'),
                '\n' => mapped.push('\u{010A}'),
                '\t' => mapped.push('\u{0109}'),
                other => mapped.push(other),
            }
        }
        let mut out = Vec::new();
        let bytes = mapped.as_bytes();
        let mut pos = 0usize;
        while pos < bytes.len() {
            let max_end = (pos + self.max_piece_bytes).min(bytes.len());
            let mut found = None;
            let mut end = max_end;
            while end > pos {
                if mapped.is_char_boundary(end) {
                    if let Some(&id) = self.piece_to_id.get(&mapped[pos..end]) {
                        found = Some((id, end));
                        break;
                    }
                }
                end -= 1;
            }
            if let Some((id, next_pos)) = found {
                out.push(id);
                pos = next_pos;
            } else {
                let mut next = pos + 1;
                while next < bytes.len() && !mapped.is_char_boundary(next) {
                    next += 1;
                }
                let fallback_ch = &mapped[pos..next];
                if let Some(&id) = self.piece_to_id.get(fallback_ch) {
                    out.push(id);
                } else {
                    out.push((bytes[pos] as i32).max(1));
                }
                pos = next;
            }
        }
        if out.is_empty() {
            out.push(1);
        }
        out
    }

    fn decode(&self, ids: &[i32]) -> String {
        let mut raw = String::new();
        for &id in ids {
            if let Some(piece) = self.id_to_piece.get(&id) {
                raw.push_str(piece);
            } else {
                raw.push_str(&format!("<{id}>"));
            }
        }
        raw.replace('\u{0120}', " ")
            .replace('\u{010A}', "\\n")
            .replace('\u{0109}', "\\t")
    }
}

fn infer_exlr8_track(manifest: &Path) -> Glm53Track {
    let fname = manifest
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if fname.contains("hxh") {
        Glm53Track::Full744bExlr8Hxh
    } else if fname.contains("up1")
        || fname.contains("bit387")
        || fname.contains("qh387")
        || fname.contains("bit400")
    {
        Glm53Track::Full744bExlr8Up1
    } else {
        Glm53Track::Full744bExlr8Bit332
    }
}

fn run_bench_decode(
    rt: &mut Glm53GpuRuntime,
    prompt: &[i32],
    n_decode: usize,
    run_mtp: bool,
    vocab: Option<&SimpleHfVocab>,
) -> Result<(), String> {
    if prompt.is_empty() {
        return Err("--bench-decode requires non-empty prompt".to_string());
    }
    let positions_pf: Vec<i32> = (0..prompt.len()).map(|i| i as i32).collect();
    let last_row = [prompt.len() - 1];

    let tel_pf_before = rt.telemetry().clone();
    let mut seq = rt.allocate_seq(prompt)?;
    let pf_slots = rt.reserve_positions(&mut seq, prompt.len())?;
    let pf_refs: Vec<&SeqKvState> = vec![&seq; prompt.len()];
    let t_pf = Instant::now();
    let pf_logits = rt.step_batch(prompt, &positions_pf, &pf_refs, &pf_slots, &last_row)?;
    let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
    let pf_tok_s = (prompt.len() as f64) / (pf_ms / 1000.0).max(1e-9);
    let tel_pf_after = rt.telemetry().clone();
    let pf_attn_ms = (tel_pf_after
        .attn_router_us_total
        .saturating_sub(tel_pf_before.attn_router_us_total) as f64)
        / 1000.0;
    let pf_gpu_moe_ms = (tel_pf_after
        .gpu_moe_us_total
        .saturating_sub(tel_pf_before.gpu_moe_us_total) as f64)
        / 1000.0;
    let pf_za_us = tel_pf_after
        .cpu_zone_a_us_total
        .saturating_sub(tel_pf_before.cpu_zone_a_us_total);
    let pf_opt_us = tel_pf_after
        .cpu_optane_us_total
        .saturating_sub(tel_pf_before.cpu_optane_us_total);
    let pf_head_ms = (tel_pf_after
        .head_us_total
        .saturating_sub(tel_pf_before.head_us_total) as f64)
        / 1000.0;
    let pf_za_bytes = tel_pf_after
        .zone_a_bytes_read
        .saturating_sub(tel_pf_before.zone_a_bytes_read);
    let pf_opt_bytes = tel_pf_after
        .optane_bytes_read
        .saturating_sub(tel_pf_before.optane_bytes_read);
    let pf_za_gb_s = if pf_za_us > 0 {
        (pf_za_bytes as f64 / 1e9) / (pf_za_us as f64 / 1e6)
    } else {
        0.0
    };
    let pf_opt_gb_s = if pf_opt_us > 0 {
        (pf_opt_bytes as f64 / 1e9) / (pf_opt_us as f64 / 1e6)
    } else {
        0.0
    };

    let mut cur_tok = argmax_f32(&pf_logits) as i32;
    let mut gen_off = Vec::with_capacity(n_decode);
    gen_off.push(cur_tok);

    let tel_before = rt.telemetry().clone();
    let t_off = Instant::now();
    let mut cur_pos = prompt.len();
    for _ in 1..n_decode {
        let sl = rt.reserve_positions(&mut seq, 1)?;
        let logits = rt.step_batch(&[cur_tok], &[cur_pos as i32], &[&seq], &sl, &[0])?;
        cur_tok = argmax_f32(&logits) as i32;
        gen_off.push(cur_tok);
        cur_pos += 1;
    }
    let off_ms = t_off.elapsed().as_secs_f64() * 1000.0;
    let off_steps = n_decode.saturating_sub(1);
    let off_tok_s = if off_steps > 0 {
        (off_steps as f64) / (off_ms / 1000.0).max(1e-9)
    } else {
        0.0
    };
    rt.free_seq(seq);

    let tel_after = rt.telemetry().clone();
    let d_vram = tel_after.vram_hits.saturating_sub(tel_before.vram_hits);
    let d_za = tel_after.zone_a_hits.saturating_sub(tel_before.zone_a_hits);
    let d_pool = tel_after
        .optane_pool_hits
        .saturating_sub(tel_before.optane_pool_hits);
    let d_pmem0 = tel_after
        .optane_pmem0_hits
        .saturating_sub(tel_before.optane_pmem0_hits);
    let d_tot = (d_vram + d_za + d_pool + d_pmem0).max(1) as f64;
    let d_za_bytes = tel_after
        .zone_a_bytes_read
        .saturating_sub(tel_before.zone_a_bytes_read);
    let d_opt_bytes = tel_after
        .optane_bytes_read
        .saturating_sub(tel_before.optane_bytes_read);
    let d_attn_us = tel_after
        .attn_router_us_total
        .saturating_sub(tel_before.attn_router_us_total);
    let d_gpu_moe_us = tel_after
        .gpu_moe_us_total
        .saturating_sub(tel_before.gpu_moe_us_total);
    let d_za_us = tel_after
        .cpu_zone_a_us_total
        .saturating_sub(tel_before.cpu_zone_a_us_total);
    let d_opt_us = tel_after
        .cpu_optane_us_total
        .saturating_sub(tel_before.cpu_optane_us_total);
    let d_head_us = tel_after
        .head_us_total
        .saturating_sub(tel_before.head_us_total);
    let denom_toks = off_steps.max(1) as f64;
    let attn_ms_tok = (d_attn_us as f64) / (denom_toks * 1000.0);
    let gpu_moe_ms_tok = (d_gpu_moe_us as f64) / (denom_toks * 1000.0);
    let za_ms_tok = (d_za_us as f64) / (denom_toks * 1000.0);
    let opt_ms_tok = (d_opt_us as f64) / (denom_toks * 1000.0);
    let head_ms_tok = (d_head_us as f64) / (denom_toks * 1000.0);
    let zone_a_gb_s = if d_za_us > 0 {
        (d_za_bytes as f64 / 1e9) / (d_za_us as f64 / 1e6)
    } else {
        0.0
    };
    let optane_gb_s = if d_opt_us > 0 {
        (d_opt_bytes as f64 / 1e9) / (d_opt_us as f64 / 1e6)
    } else {
        0.0
    };
    let opt_bw_mb_s = (d_opt_bytes as f64 / (1024.0 * 1024.0)) / (off_ms / 1000.0).max(1e-9);
    let opt_snap = read_optane_telemetry();

    let ids_csv: Vec<String> = gen_off.iter().map(ToString::to_string).collect();
    println!(
        "GLM53_BENCH_PREFILL prompt_toks={} prefill_ms={:.1} prefill_tok_s={:.2} attn_ms={:.2} gpu_moe_ms={:.2} za_ms={:.2} opt_ms={:.2} head_ms={:.2} zone_a_gb_s={:.2} optane_gb_s={:.2}",
        prompt.len(),
        pf_ms,
        pf_tok_s,
        pf_attn_ms,
        pf_gpu_moe_ms,
        (pf_za_us as f64) / 1000.0,
        (pf_opt_us as f64) / 1000.0,
        pf_head_ms,
        pf_za_gb_s,
        pf_opt_gb_s,
    );
    println!(
        "GLM53_BENCH_OFF prompt_toks={} prefill_ms={:.1} prefill_tok_s={:.2} decode_toks={} decode_ms={:.1} decode_tok_s={:.3} attn_ms/tok={:.2} gpu_moe_ms/tok={:.2} za_ms/tok={:.2} opt_ms/tok={:.2} head_ms/tok={:.2} zone_a_gb_s={:.2} optane_gb_s={:.2} vram_hit={:.1}% zone_a_hit={:.1}% pool_hit={:.1}% pmem0_hit={:.1}% optane_mib={:.1} optane_bw_mb_s={:.1} optane_temp_c={} optane_media_ok={} gen_ids=[{}]",
        prompt.len(),
        pf_ms,
        pf_tok_s,
        off_steps,
        off_ms,
        off_tok_s,
        attn_ms_tok,
        gpu_moe_ms_tok,
        za_ms_tok,
        opt_ms_tok,
        head_ms_tok,
        zone_a_gb_s,
        optane_gb_s,
        100.0 * (d_vram as f64) / d_tot,
        100.0 * (d_za as f64) / d_tot,
        100.0 * (d_pool as f64) / d_tot,
        100.0 * (d_pmem0 as f64) / d_tot,
        d_opt_bytes as f64 / (1024.0 * 1024.0),
        opt_bw_mb_s,
        opt_snap.max_temp_c,
        opt_snap.media_all_ok,
        ids_csv.join(","),
    );
    if let Some(v) = vocab {
        println!("GLM53_BENCH_TEXT \"{}\"", v.decode(&gen_off));
    }

    if run_mtp && rt.model_config().has_mtp() && n_decode > 1 {
        let mut m_seq = rt.allocate_seq(prompt)?;
        let m_pf_slots = rt.reserve_positions(&mut m_seq, prompt.len())?;
        let m_pf_refs: Vec<&SeqKvState> = vec![&m_seq; prompt.len()];
        let m_pf_logits = rt.step_batch(prompt, &positions_pf, &m_pf_refs, &m_pf_slots, &last_row)?;
        let mut anchor = argmax_f32(&m_pf_logits) as i32;
        let mut gen_mtp = Vec::with_capacity(n_decode);
        gen_mtp.push(anchor);
        let mut hist = prompt.to_vec();
        let mut cur_p = prompt.len();
        let mut rng_state = 1u64;
        let mut total_drafted = 0usize;
        let mut total_accepted = 0usize;
        let mut mtp_draft_steps = 0usize;
        let vocab_sz = rt.vocab_size();
        let tel_m_before = rt.telemetry().clone();
        let t_mtp = Instant::now();

        while gen_mtp.len() < n_decode {
            let rem = n_decode - gen_mtp.len();
            let draft_k = 2usize.min(rem);
            let drafts = rt.draft_tokens_with_history(
                anchor,
                cur_p,
                &m_seq,
                &hist,
                draft_k,
                &SamplingParams::default(),
                &mut rng_state,
            )?;
            if drafts.is_empty() {
                let sl = rt.reserve_positions(&mut m_seq, 1)?;
                let logits = rt.step_batch(&[anchor], &[cur_p as i32], &[&m_seq], &sl, &[0])?;
                hist.push(anchor);
                anchor = argmax_f32(&logits) as i32;
                gen_mtp.push(anchor);
                cur_p += 1;
                continue;
            }
            mtp_draft_steps += 1;
            let k_len = drafts.len();
            total_drafted += k_len;
            let mut verify_toks = Vec::with_capacity(k_len + 1);
            let mut verify_pos = Vec::with_capacity(k_len + 1);
            let mut logit_rows = Vec::with_capacity(k_len + 1);
            verify_toks.push(anchor);
            verify_pos.push(cur_p as i32);
            logit_rows.push(0usize);
            for (di, d) in drafts.iter().enumerate() {
                verify_toks.push(d.token_id);
                verify_pos.push((cur_p + 1 + di) as i32);
                logit_rows.push(di + 1);
            }
            let orig_len = cur_p;
            let v_slots = rt.reserve_positions(&mut m_seq, verify_toks.len())?;
            let v_refs: Vec<&SeqKvState> = vec![&m_seq; verify_toks.len()];
            let t_ver = Instant::now();
            let flat = rt.step_batch(&verify_toks, &verify_pos, &v_refs, &v_slots, &logit_rows)?;
            let ver_ms = (t_ver.elapsed().as_secs_f32() * 1000.0).max(0.1);
            let mut accepted = 0usize;
            let mut next_tok = anchor;
            for di in 0..k_len {
                let pred = argmax_f32(&flat[di * vocab_sz..(di + 1) * vocab_sz]) as i32;
                if pred == drafts[di].token_id {
                    accepted += 1;
                    hist.push(verify_toks[di]);
                    gen_mtp.push(pred);
                    next_tok = pred;
                    if gen_mtp.len() >= n_decode {
                        break;
                    }
                } else {
                    hist.push(verify_toks[di]);
                    gen_mtp.push(pred);
                    next_tok = pred;
                    break;
                }
            }
            if accepted == k_len && gen_mtp.len() < n_decode {
                let bonus = argmax_f32(&flat[k_len * vocab_sz..(k_len + 1) * vocab_sz]) as i32;
                hist.push(verify_toks[k_len]);
                gen_mtp.push(bonus);
                next_tok = bonus;
            }
            total_accepted += accepted;
            let final_len = orig_len + accepted + 1;
            rt.finish_spec_verify(&mut m_seq, final_len, accepted, orig_len + verify_toks.len())?;
            rt.notify_spec_outcome(k_len, accepted, ver_ms);
            cur_p = final_len;
            anchor = next_tok;
        }
        let mtp_ms = t_mtp.elapsed().as_secs_f64() * 1000.0;
        let tel_m_after = rt.telemetry().clone();
        let mtp_steps = n_decode.saturating_sub(1);
        let mtp_tok_s = (mtp_steps as f64) / (mtp_ms / 1000.0).max(1e-9);
        let m_denom = mtp_steps.max(1) as f64;
        let m_attn_ms = (tel_m_after
            .attn_router_us_total
            .saturating_sub(tel_m_before.attn_router_us_total) as f64)
            / (m_denom * 1000.0);
        let m_gpu_moe_ms = (tel_m_after
            .gpu_moe_us_total
            .saturating_sub(tel_m_before.gpu_moe_us_total) as f64)
            / (m_denom * 1000.0);
        let m_za_us = tel_m_after
            .cpu_zone_a_us_total
            .saturating_sub(tel_m_before.cpu_zone_a_us_total);
        let m_opt_us = tel_m_after
            .cpu_optane_us_total
            .saturating_sub(tel_m_before.cpu_optane_us_total);
        let m_head_ms = (tel_m_after
            .head_us_total
            .saturating_sub(tel_m_before.head_us_total) as f64)
            / (m_denom * 1000.0);
        let m_draft_us = tel_m_after
            .mtp_draft_us_total
            .saturating_sub(tel_m_before.mtp_draft_us_total);
        let m_draft_ms_step = (m_draft_us as f64) / (mtp_draft_steps.max(1) as f64 * 1000.0);
        let m_za_bytes = tel_m_after
            .zone_a_bytes_read
            .saturating_sub(tel_m_before.zone_a_bytes_read);
        let m_opt_bytes = tel_m_after
            .optane_bytes_read
            .saturating_sub(tel_m_before.optane_bytes_read);
        let m_za_gb_s = if m_za_us > 0 {
            (m_za_bytes as f64 / 1e9) / (m_za_us as f64 / 1e6)
        } else {
            0.0
        };
        let m_opt_gb_s = if m_opt_us > 0 {
            (m_opt_bytes as f64 / 1e9) / (m_opt_us as f64 / 1e6)
        } else {
            0.0
        };
        let accept_pct = if total_drafted > 0 {
            100.0 * (total_accepted as f64) / (total_drafted as f64)
        } else {
            0.0
        };
        let exact_match = gen_mtp == gen_off;
        let opt_snap_m = read_optane_telemetry();
        rt.free_seq(m_seq);
        println!(
            "GLM53_BENCH_MTP decode_toks={} decode_ms={:.1} decode_tok_s={:.3} speedup={:.2}x attn_ms/tok={:.2} gpu_moe_ms/tok={:.2} za_ms/tok={:.2} opt_ms/tok={:.2} head_ms/tok={:.2} zone_a_gb_s={:.2} optane_gb_s={:.2} mtp_draft_ms/step={:.2} mtp_drafted={} mtp_accepted={} mtp_accept_pct={:.1}% exact_match={} optane_temp_c={} optane_media_ok={}",
            mtp_steps,
            mtp_ms,
            mtp_tok_s,
            if off_tok_s > 0.0 {
                mtp_tok_s / off_tok_s
            } else {
                0.0
            },
            m_attn_ms,
            m_gpu_moe_ms,
            (m_za_us as f64) / (m_denom * 1000.0),
            (m_opt_us as f64) / (m_denom * 1000.0),
            m_head_ms,
            m_za_gb_s,
            m_opt_gb_s,
            m_draft_ms_step,
            total_drafted,
            total_accepted,
            accept_pct,
            exact_match,
            opt_snap_m.max_temp_c,
            opt_snap_m.media_all_ok,
        );
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_runtime_target(
    source: Glm53ModelSource,
    track: Glm53Track,
    model_dir_for_tok: Option<&Path>,
    args: &CliArgs,
) -> Result<(), String> {
    let mut rt_cfg = Glm53RuntimeConfig::from_env(track)?;
    if args.device_id != 0 {
        rt_cfg.device_id = args.device_id;
    }
    if let Some(mc) = args.max_context {
        rt_cfg.max_context = mc;
    } else if args.bench_decode.is_some() {
        rt_cfg.max_context = 32_768;
    }
    if let Some(vc) = args.vram_cap_mib {
        rt_cfg.vram_cap_mib = vc;
    }
    if let Some(th) = args.threads {
        rt_cfg.n_threads = th;
    }
    if let Some(ref ep) = args.expert_profile {
        rt_cfg.expert_profile_path = Some(ep.clone());
    }
    if args.no_mtp {
        rt_cfg.enable_mtp = false;
    }
    let gpu_cfg = Glm53GpuConfig::default_for(source, rt_cfg);
    let t_load = Instant::now();
    let mut rt = if args.use_gpu {
        Glm53GpuRuntime::open(gpu_cfg)?
    } else {
        Glm53GpuRuntime::open_cpu_fallback(gpu_cfg)?
    };
    let load_s = t_load.elapsed().as_secs_f64();
    let tel = rt.telemetry();
    let (pmem0_abs, pmem0_tot) = rt.pmem0_coverage_counts();
    let pmem0_pct = if pmem0_tot > 0 {
        100.0 * (pmem0_abs as f64) / (pmem0_tot as f64)
    } else {
        100.0
    };
    println!(
        "GLM53_RUNTIME_OK load_s={:.2} track={} arch={:?} layers={} embd={} vocab={} gpu={} isa=\"{}\" vram_mib={} vcache_experts={} zone_a_mib={} zone_a_experts={} numa_node0={} pmem0_covered={}/{} ({:.1}%) qheal={}",
        load_s,
        rt.track().as_str(),
        rt.model_config().arch,
        rt.model_config().n_layer,
        rt.model_config().n_embd,
        rt.vocab_size(),
        tel.gpu_active,
        tel.active_isa,
        tel.vram_used_bytes >> 20,
        rt.vram_expert_count(),
        tel.zone_a_used_bytes >> 20,
        rt.zone_a_expert_count(),
        tel.numa_node0_bound,
        pmem0_abs,
        pmem0_tot,
        pmem0_pct,
        rt.has_qheal_overlay()
    );

    let vocab = model_dir_for_tok.and_then(SimpleHfVocab::load);
    let resolved_prompt: Option<Vec<i32>> = if let Some(ref toks) = args.prompt_tokens {
        Some(toks.clone())
    } else if let Some(ref txt) = args.prompt_text {
        if let Some(ref v) = vocab {
            Some(v.encode(txt))
        } else {
            let max_v = rt.vocab_size().max(2) as i32;
            Some(
                txt.bytes()
                    .take(64)
                    .map(|b| (b as i32 % (max_v - 1)) + 1)
                    .collect(),
            )
        }
    } else {
        None
    };

    if args.check_determinism {
        let toks = resolved_prompt.as_deref().unwrap_or(&[0, 1]);
        rt.check_determinism_smoke(toks)?;
        println!("GLM53_DETERMINISM_OK exact_match=true");
    }
    if args.check_radix_greedy {
        let vocab_mod = rt.vocab_size().min(256).max(2) as i32;
        let default_radix: Vec<i32> = (0..24)
            .map(|i| (((i * 7 + 3) as i32) % (vocab_mod - 1)) + 1)
            .collect();
        let toks = match resolved_prompt.as_deref() {
            Some(p) if p.len() > ti_kv::KV_BLOCK_SIZE => p,
            _ => &default_radix,
        };
        let decode_steps = 6usize;
        let (cached, mtp_drafted) = rt.check_radix_greedy_smoke(toks, decode_steps)?;
        println!(
            "GLM53_RADIX_GREEDY_OK prompt_len={} cached={} decode_steps={} mtp_drafted={} exact_match=true",
            toks.len(),
            cached,
            decode_steps,
            mtp_drafted
        );
    }
    if let Some(ref rp) = args.ref_json {
        check_ref_json(&mut rt, rp)?;
    }
    if let Some(n_dec) = args.bench_decode {
        let default_prompt: Vec<i32> = if let Some(ref v) = vocab {
            v.encode("The capital of France is")
        } else {
            vec![1, 2, 3, 4]
        };
        let toks = resolved_prompt.as_deref().unwrap_or(&default_prompt);
        run_bench_decode(&mut rt, toks, n_dec, !args.no_mtp, vocab.as_ref())?;
    }
    if args.profile_gpu_trunk {
        let toks = resolved_prompt.as_deref().unwrap_or(&[1, 2, 3, 4]);
        let mut seq = rt.allocate_seq(toks)?;
        let cached = seq.seq_len;
        let rem_toks = &toks[cached..];
        if !rem_toks.is_empty() {
            let rem_pos: Vec<i32> = (cached..toks.len()).map(|i| i as i32).collect();
            let slots = rt.reserve_positions(&mut seq, rem_toks.len())?;
            let refs: Vec<&SeqKvState> = vec![&seq; rem_toks.len()];
            let _ = rt.step_batch(rem_toks, &rem_pos, &refs, &slots, &[rem_toks.len() - 1])?;
        }
        let next_pos = toks.len();
        let _ = rt.reserve_positions(&mut seq, 2)?;
        let _ = rt.profile_gpu_trunk_m1(&seq, toks[0].max(0) as usize, next_pos)?;
        let prof = rt.profile_gpu_trunk_m1(&seq, toks[0].max(0) as usize, next_pos + 1)?;
        rt.free_seq(seq);
        let nl = prof.n_layers.max(1) as f64;
        let n_moe = prof.n_moe_layers.max(1) as f64;
        let n_dense = prof.n_dense_layers.max(1) as f64;
        println!(
            "GLM53_GPU_TRUNK_PROFILE_OK layers={} (dense={} moe={}) total_ms={:.2} q_a_ms={:.2} ({:.1}us/l) q_b_ms={:.2} ({:.1}us/l) kv_a_ms={:.2} ({:.1}us/l) idx_ms={:.2} absorb_q_ms={:.2} ({:.1}us/l) splitk_ms={:.2} ({:.1}us/l) proj_v_ms={:.2} ({:.1}us/l) o_proj_ms={:.2} ({:.1}us/l) dense_ms={:.2} ({:.1}us/dl) router_ms={:.2} ({:.1}us/ml) shexp_ms={:.2} ({:.1}us/ml) norm_rope_ms={:.2} head_ms={:.2}",
            prof.n_layers,
            prof.n_dense_layers,
            prof.n_moe_layers,
            (prof.total_us() as f64) / 1000.0,
            (prof.q_a_us as f64) / 1000.0,
            (prof.q_a_us as f64) / nl,
            (prof.q_b_us as f64) / 1000.0,
            (prof.q_b_us as f64) / nl,
            (prof.kv_a_us as f64) / 1000.0,
            (prof.kv_a_us as f64) / nl,
            (prof.idx_us as f64) / 1000.0,
            (prof.absorb_q_us as f64) / 1000.0,
            (prof.absorb_q_us as f64) / nl,
            (prof.splitk_us as f64) / 1000.0,
            (prof.splitk_us as f64) / nl,
            (prof.proj_v_us as f64) / 1000.0,
            (prof.proj_v_us as f64) / nl,
            (prof.o_proj_us as f64) / 1000.0,
            (prof.o_proj_us as f64) / nl,
            (prof.dense_mlp_us as f64) / 1000.0,
            (prof.dense_mlp_us as f64) / n_dense,
            (prof.router_us as f64) / 1000.0,
            (prof.router_us as f64) / n_moe,
            (prof.shexp_us as f64) / 1000.0,
            (prof.shexp_us as f64) / n_moe,
            (prof.norm_rope_us as f64) / 1000.0,
            (prof.head_us as f64) / 1000.0,
        );
    }
    if let Some(ref dp) = args.dump_logits {
        let toks = resolved_prompt.as_deref().unwrap_or(&[0, 1, 2, 3]);
        dump_logits_file(&mut rt, dp, toks)?;
    }
    if let Some(ref sp) = args.save_profile {
        rt.save_profile_to(sp)?;
        println!("GLM53_PROFILE_SAVED path={}", sp.display());
    }
    Ok(())
}

fn run_gguf_inspect(path: &Path, args: &CliArgs) -> Result<(), String> {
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
    if args.check_determinism
        || args.check_radix_greedy
        || args.ref_json.is_some()
        || args.dump_logits.is_some()
        || args.bench_decode.is_some()
        || args.profile_gpu_trunk
        || args.use_gpu
    {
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
            None,
            args,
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
    let _ = ti_glm53::gpu_runtime::arena::bind_process_memory_node0();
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
        && !args.cpu_bench
        && args.gguf.is_none()
        && args.exlr8.is_none()
        && args.exl3.is_none()
    {
        print_usage();
        return ExitCode::from(2);
    }

    if args.cpu_bench {
        let r = bench_unit128_cpu_gbps_full(64);
        println!(
            "GLM53_CPU_BENCH_OK isa=\"{}\" m1_gb_s={:.2} m2_gb_s={:.2} m3_gb_s={:.2} m16_gb_s={:.2} m32_gb_s={:.2}",
            exl3_cpu_isa_label(),
            r.m1_gb_s,
            r.m2_gb_s,
            r.m3_gb_s,
            r.m16_gb_s,
            r.m32_gb_s
        );
        for &(lbl, hint) in &[
            ("t0-burst", Exlr8PrefetchHint::T0Burst),
            ("t0-paced", Exlr8PrefetchHint::T0Paced),
            ("two-level", Exlr8PrefetchHint::TwoLevel),
            ("off", Exlr8PrefetchHint::Off),
        ] {
            let rh = bench_unit128_cpu_gbps_with_hint(32, hint);
            let pf32 = bench_unit128_prefill_gbps(2, 32, hint);
            let pf80 = bench_unit128_prefill_gbps(2, 80, hint);
            println!(
                "GLM53_CPU_BENCH_HINT hint={} m1_gb_s={:.2} m2_gb_s={:.2} m3_gb_s={:.2} m16_gb_s={:.2} m32_gb_s={:.2} pf32_gb_s={:.2} pf80_gb_s={:.2}",
                lbl, rh.m1_gb_s, rh.m2_gb_s, rh.m3_gb_s, rh.m16_gb_s, rh.m32_gb_s, pf32, pf80
            );
        }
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
            "GLM53_KERNEL_SELF_TEST_OK dev={} cc={}.{} rms={:.3e} ln={:.3e} swiglu={:.3e} mhc={:.3e} kpool={:.3e} idx={:.3e} rope={:.3e} exl3_m1={:.3e} exl3_batch={:.3e} exl3_recon_exact={} exl3_recon_nk_exact={} fwht={:.3e} fp8={:.3e} int8={:.3e} mxfp8={:.3e} dense_gemv={:.3e} recon_aux={:.3e} router={:.3e} mla_q8={:.3e} mla_batch={:.3e} mla_exp={:.3e} cublaslt={:.3e} e2e_f16={:.3e} e2e_q8={:.3e} vcache={} mtp_draft={}",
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
            exl3_rep.recon_nk_exact_codebooks,
            exl3_rep.fwht_rel_l2,
            exl3_rep.fp8_rel_l2,
            exl3_rep.int8_rel_l2,
            exl3_rep.mxfp8_rel_l2,
            exl3_rep.dense_gemv_max_rel_l2,
            exl3_rep.recon_aux_max_rel_l2,
            exl3_rep.router_rel_l2,
            exl3_rep.mla_q8_rel_l2,
            exl3_rep.mla_batch_rel_l2,
            exl3_rep.mla_expanded_rel_l2,
            exl3_rep.cublaslt_gemm_rel_l2,
            exl3_rep.e2e_f16_max_rel_l2,
            exl3_rep.e2e_q8_rel_l2,
            exl3_rep.e2e_vcache_slots,
            exl3_rep.e2e_mtp_drafted
        );
    }

    if let Some(ref path) = args.gguf {
        if let Err(e) = run_gguf_inspect(path, &args) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }

    if let Some(ref manifest_path) = args.exlr8 {
        let model_dir = args.model_dir.clone().unwrap_or_else(|| {
            let parent = manifest_path
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("."));
            if parent.file_name().and_then(|s| s.to_str()) == Some("manifests") {
                parent.parent().map(Path::to_path_buf).unwrap_or(parent)
            } else {
                parent
            }
        });
        let track = infer_exlr8_track(manifest_path);
        let source = Glm53ModelSource::Exlr8 {
            manifest_path: manifest_path.clone(),
            model_dir: model_dir.clone(),
            extra_shard_dirs: args.extra_shard_dirs.clone(),
        };
        if let Err(e) = run_runtime_target(source, track, Some(&model_dir), &args) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }

    if let Some(ref model_dir) = args.exl3 {
        let source = Glm53ModelSource::Exl3 {
            model_dir: model_dir.clone(),
            extra_shard_dirs: args.extra_shard_dirs.clone(),
        };
        if let Err(e) = run_runtime_target(
            source,
            Glm53Track::Full744bExl3MixedK,
            Some(model_dir),
            &args,
        ) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }

    ExitCode::SUCCESS
}
