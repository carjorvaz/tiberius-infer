use std::path::Path;
use std::process::ExitCode;

use ti_ergo::config::{ErgoConfig, ErgoTensorMap};
use ti_ergo::repack_col_wdown::{ColMajorStorage, ColMajorWDown};
use ti_ergo::runtime::{verify_ergo_sm75_kernels, ErgoCpuKvCache, ErgoCpuModel};
use ti_format::gguf::GgufModel;

struct CliArgs {
    gguf: Option<String>,
    kernel_self_test: bool,
    cpu_self_test: bool,
    device_id: i32,
}

fn print_usage() {
    println!("Usage: ti-ergo-parity [OPTIONS]");
    println!("  --gguf <path>         Inspect and run parity smoke on an Ergo GGUF");
    println!("  --kernel-self-test    Run live sm_75 CUDA kernel parity self-test");
    println!("  --cpu-self-test       Run offline CPU ReLU^2 col-major W_down self-test");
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
    let out_dim = 64usize;
    let inter_dim = 128usize;
    let cols: Vec<f32> = (0..inter_dim * out_dim)
        .map(|i| ((i as f32) * 0.071).sin() * 0.4)
        .collect();
    let h: Vec<f32> = (0..inter_dim)
        .map(|j| if j % 10 == 0 { ((j + 1) as f32) * 0.1 } else { 0.0 })
        .collect();
    let cm = ColMajorWDown::from_dense_col_major_f32(cols.clone(), out_dim, inter_dim)?;
    let mut got = vec![0.0f32; out_dim];
    let st = cm.sparse_matvec_into(&h, &mut got);
    let mut ref_out = vec![0.0f64; out_dim];
    for c in 0..inter_dim {
        for r in 0..out_dim {
            ref_out[r] += (h[c] as f64) * (cols[c * out_dim + r] as f64);
        }
    }
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for r in 0..out_dim {
        let d = (got[r] as f64) - ref_out[r];
        diff_sq += d * d;
        ref_sq += ref_out[r] * ref_out[r];
    }
    let rel = (diff_sq / (ref_sq + 1e-12)).sqrt();
    if rel > 1e-6 || st.active_cols >= st.total_cols {
        return Err(format!(
            "cpu self-test failed: rel_l2={rel:.3e} active={}/{}",
            st.active_cols, st.total_cols
        ));
    }
    println!(
        "ERGO_CPU_SELF_TEST_OK rel_l2={rel:.3e} active_cols={}/{} bytes_read={}/{}",
        st.active_cols, st.total_cols, st.bytes_read, st.dense_bytes
    );
    Ok(())
}

fn run_gguf_inspect(path: &Path) -> Result<(), String> {
    let model = GgufModel::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let cfg = ErgoConfig::from_gguf(&model).map_err(|e| e.to_string())?;
    let tmap = ErgoTensorMap::from_gguf(&model, &cfg).map_err(|e| e.to_string())?;
    println!(
        "ERGO_GGUF_OK layers={} (swa={}, global={}, dense={}, moe={}) embd={} vocab={} dense_mib={} routed_mib={}",
        cfg.n_layer,
        cfg.n_swa_layers(),
        cfg.n_global_layers(),
        cfg.num_dense_blocks,
        cfg.n_moe_layers(),
        cfg.n_embd,
        cfg.vocab_size,
        tmap.total_dense_bytes >> 20,
        tmap.total_routed_bytes >> 20,
    );
    if tmap.total_dense_bytes + tmap.total_routed_bytes <= 256 * 1024 * 1024 {
        let cpu = ErgoCpuModel::from_gguf(&model, ColMajorStorage::F32)?;
        let mut kv = ErgoCpuKvCache::new(&cpu.cfg, 16);
        let (logits, tel) = cpu.forward_token(0, 0, &mut kv, None)?;
        let top1 = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
        println!(
            "ERGO_CPU_SMOKE_OK top1={top1} routed_evals={} active_wdown={}/{}",
            tel.moe.routed_evals, tel.moe.active_wdown_cols, tel.moe.total_wdown_cols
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
        match verify_ergo_sm75_kernels(args.device_id) {
            Ok(rep) => {
                println!(
                    "ERGO_KERNEL_SELF_TEST_OK dev={} cc={}.{} rms={:.3e} gate={:.3e} wdown={:.3e} markov={:.3e}",
                    rep.device_name,
                    rep.cc_major,
                    rep.cc_minor,
                    rep.rmsnorm_rel_l2,
                    rep.gated_res_rel_l2,
                    rep.sparse_wdown_rel_l2,
                    rep.markov_rel_l2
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
