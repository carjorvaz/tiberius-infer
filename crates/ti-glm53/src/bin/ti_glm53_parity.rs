use std::path::Path;
use std::process::ExitCode;

use ti_format::gguf::GgufModel;
use ti_glm53::config::{Glm53Config, Glm53TensorMap, GLM53_FLASH_KDA_GATE_LOWER_BOUND};
use ti_glm53::kda::{kda_compute_log_decay, kda_step_layer, KdaLayerState, KdaLayerWeights};
use ti_glm53::mhc::mhc_sinkhorn;
use ti_glm53::mla_dsa::KpoolIndexerCache;
use ti_glm53::quants::{apply_rope_interleaved_heads_f32, swiglu_clamp_scalar_f32};
use ti_glm53::repack_r4::R4Matrix;
use ti_glm53::runtime::{verify_glm53_sm75_kernels, Glm53CpuModel, Glm53CpuState};

struct CliArgs {
    gguf: Option<String>,
    kernel_self_test: bool,
    cpu_self_test: bool,
    device_id: i32,
}

fn print_usage() {
    println!("Usage: ti-glm53-parity [OPTIONS]");
    println!("  --gguf <path>         Inspect and run parity smoke on a GLM-5.3 GGUF");
    println!("  --kernel-self-test    Run live sm_75 CUDA kernel parity self-test");
    println!("  --cpu-self-test       Run offline CPU KDA/mHC/kpool/RoPE/SwiGLU self-test");
    println!("  --device <id>         CUDA device ordinal (default: 0)");
    println!("  -h, --help            Show this help");
}

fn parse_args() -> Result<Option<CliArgs>, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut out = CliArgs {
        gguf: None,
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
                out.gguf = Some(v.clone());
                i += 2;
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

    println!("GLM53_CPU_SELF_TEST_OK kda_replay=exact mhc_sinkhorn=ok kpool=ok rope_norm=ok");
    Ok(())
}

fn run_gguf_inspect(path: &Path) -> Result<(), String> {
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
    if tmap.total_dense_bytes + tmap.total_routed_bytes + tmap.total_mtp_bytes <= 256 * 1024 * 1024 {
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

    if !args.kernel_self_test && !args.cpu_self_test && args.gguf.is_none() {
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
        match verify_glm53_sm75_kernels(args.device_id) {
            Ok(rep) => {
                println!(
                    "GLM53_KERNEL_SELF_TEST_OK dev={} cc={}.{} rms={:.3e} ln={:.3e} swiglu={:.3e} mhc={:.3e} kpool={:.3e} idx={:.3e} rope={:.3e}",
                    rep.device_name,
                    rep.cc_major,
                    rep.cc_minor,
                    rep.rmsnorm_rel_l2,
                    rep.layernorm_rel_l2,
                    rep.swiglu_clamp_rel_l2,
                    rep.mhc_sinkhorn_rel_l2,
                    rep.kpool_compress_rel_l2,
                    rep.indexer_score_rel_l2,
                    rep.rope_interleaved_rel_l2
                );
            }
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    if let Some(path) = args.gguf {
        if let Err(e) = run_gguf_inspect(Path::new(&path)) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }

    ExitCode::SUCCESS
}
