use std::path::Path;
use std::process::ExitCode;

use ti_format::gguf::GgufModel;
use ti_inkling2::config::{Inkling2Config, Inkling2TensorMap};
use ti_inkling2::loop_state::{Inkling2LoopState, LoopSchedule};
use ti_inkling2::moe::situ_activation_f32;
use ti_inkling2::runtime::{verify_inkling2_sm75_kernels, Inkling2CpuModel};
use ti_inkling2::sconv::SConvSlotState;

struct CliArgs {
    gguf: Option<String>,
    kernel_self_test: bool,
    cpu_self_test: bool,
    device_id: i32,
}

fn print_usage() {
    println!("Usage: ti-inkling2-parity [OPTIONS]");
    println!("  --gguf <path>         Inspect and run parity smoke on an inkling2_loop GGUF");
    println!("  --kernel-self-test    Run live sm_75 CUDA kernel parity self-test");
    println!("  --cpu-self-test       Run offline CPU loop/SConv4/SITU self-test");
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
    let cfg = Inkling2Config::official_mini();
    let sched = LoopSchedule::from_config(&cfg)?;
    sched.verify_bijection()?;

    let mut sconv = SConvSlotState::new(4, 16)?;
    let x = [0.25f32; 16];
    let w = [0.5f32; 64];
    let mut y = [0.0f32; 16];
    sconv.step_channel_slice(0, &x, &w, None, &mut y)?;
    let expected = (0.25f64 + 0.25f64 * 0.5f64) / 5.0f64.sqrt();
    let err = ((y[0] as f64) - expected).abs();
    let situ = situ_activation_f32(1.5, 2.0, 4.0, 25.0);
    let situ_exp =
        (4.0f64 * (1.5f64 / 4.0).tanh() * (1.0 / (1.0 + (-1.5f64).exp()))) * (25.0 * (2.0f64 / 25.0).tanh());
    let situ_err = ((situ as f64) - situ_exp).abs();
    if err > 1e-6 || situ_err > 1e-6 {
        return Err(format!(
            "cpu self-test failed: sconv_err={err:.3e} situ_err={situ_err:.3e}"
        ));
    }
    println!(
        "INKLING2_CPU_SELF_TEST_OK phys={} logical={} swa={} global={} sconv_err={err:.3e} situ_err={situ_err:.3e}",
        cfg.n_layer_phys,
        cfg.n_logical_layers(),
        cfg.n_swa_logical(),
        cfg.n_global_logical()
    );
    Ok(())
}

fn run_gguf_inspect(path: &Path) -> Result<(), String> {
    let model = GgufModel::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let cfg = Inkling2Config::from_gguf(&model).map_err(|e| e.to_string())?;
    let tmap = Inkling2TensorMap::from_gguf(&model, &cfg).map_err(|e| e.to_string())?;
    println!(
        "INKLING2_GGUF_OK phys={} logical={} (swa={}, global={}) embd={} vocab={}/{} trunk_mib={} experts_mib={} loop_mib={}",
        cfg.n_layer_phys,
        cfg.n_logical_layers(),
        cfg.n_swa_logical(),
        cfg.n_global_logical(),
        cfg.n_embd,
        cfg.vocab_size_unpadded,
        cfg.vocab_size_padded,
        tmap.total_trunk_bytes >> 20,
        tmap.total_expert_bytes >> 20,
        tmap.total_loop_ctrl_bytes >> 20,
    );
    if tmap.total_model_bytes() <= 256 * 1024 * 1024 {
        let cpu = Inkling2CpuModel::from_gguf(&model)?;
        let mut st = Inkling2LoopState::new(&cpu.cfg, 16)?;
        let (logits, tel, taps) = cpu.forward_token(0, 0, &mut st, None)?;
        let top1 = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
        println!(
            "INKLING2_CPU_SMOKE_OK top1={top1} visits={} ctrls={} sconv={} routed_evals={} taps={}",
            tel.visits_executed,
            tel.cross_pass_controls,
            tel.sconv_ops,
            tel.routed_expert_evals,
            taps.len()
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
        match verify_inkling2_sm75_kernels(args.device_id) {
            Ok(rep) => {
                println!(
                    "INKLING2_KERNEL_SELF_TEST_OK dev={} cc={}.{} rms={:.3e} clip={:.3e} sconv4={:.3e} situ={:.3e} gemv={:.3e} m1_m4_exact={} markov={:.3e}",
                    rep.device_name,
                    rep.cc_major,
                    rep.cc_minor,
                    rep.rmsnorm_rel_l2,
                    rep.l2_clip_rel_l2,
                    rep.sconv4_rel_l2,
                    rep.situ_rel_l2,
                    rep.det_gemv_rel_l2,
                    rep.det_gemv_m1_m4_bit_exact,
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
