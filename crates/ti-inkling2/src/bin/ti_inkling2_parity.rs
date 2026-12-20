use std::path::Path;
use std::process::ExitCode;

use ti_format::gguf::{GgmlType, GgufModel};
use ti_inkling2::config::{Inkling2Config, Inkling2TensorMap};
use ti_inkling2::loop_state::{Inkling2LoopState, LoopSchedule};
use ti_inkling2::moe::{
    dequantize_row_any, dequantize_row_q2_0_scalar, dot_q2_0_f32, dot_q2_0_f32_scalar, f32_to_f16,
    situ_activation_f32, BLOCK_Q2_0_BYTES, QK2_0,
};
use ti_inkling2::runtime::{verify_inkling2_sm75_kernels, Inkling2CpuModel};
use ti_inkling2::sconv::SConvSlotState;

struct CliArgs {
    gguf: Option<String>,
    kernel_self_test: bool,
    cpu_self_test: bool,
    smoke_tokens: usize,
    device_id: i32,
}

fn print_usage() {
    println!("Usage: ti-inkling2-parity [OPTIONS]");
    println!("  --gguf <path>         Inspect and run parity smoke on an inkling2_loop GGUF");
    println!("  --smoke-tokens <n>    Run <n> forward smoke tokens on --gguf (even > 256 MiB)");
    println!("  --kernel-self-test    Run live sm_75 CUDA kernel parity self-test");
    println!("  --cpu-self-test       Run offline CPU loop/SConv4/SITU/Q2_0 self-test");
    println!("  --device <id>         CUDA device ordinal (default: 0)");
    println!("  -h, --help            Show this help");
}

fn parse_args() -> Result<Option<CliArgs>, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut out = CliArgs {
        gguf: None,
        kernel_self_test: false,
        cpu_self_test: false,
        smoke_tokens: 0,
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
            "--smoke-tokens" => {
                let v = args.get(i + 1).ok_or("--smoke-tokens requires an integer")?;
                out.smoke_tokens = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --smoke-tokens {v:?}: {e}"))?;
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
    let mut q2_raw = [0u8; 2 * BLOCK_Q2_0_BYTES];
    for bi in 0..2 {
        let d = f32_to_f16(0.125 + 0.0625 * (bi as f32));
        q2_raw[bi * BLOCK_Q2_0_BYTES..bi * BLOCK_Q2_0_BYTES + 2].copy_from_slice(&d.to_le_bytes());
        for j in 0..16 {
            q2_raw[bi * BLOCK_Q2_0_BYTES + 2 + j] = ((bi * 37 + j * 19 + 5) & 0xff) as u8;
        }
    }
    let mut q2_deq = [0.0f32; 2 * QK2_0];
    let mut q2_ref = [0.0f32; 2 * QK2_0];
    dequantize_row_any(GgmlType::Q2_0, &q2_raw, &mut q2_deq)?;
    dequantize_row_q2_0_scalar(&q2_raw, &mut q2_ref)?;
    if (0..q2_deq.len()).any(|i| q2_deq[i].to_bits() != q2_ref[i].to_bits()) {
        return Err("Q2_0 dequantize_row_any vs scalar mismatch".to_string());
    }
    let q2_x: Vec<f32> = (0..2 * QK2_0).map(|i| ((i as f32) * 0.13).sin()).collect();
    let d_fast = dot_q2_0_f32(&q2_raw, &q2_x)?;
    let d_ref = dot_q2_0_f32_scalar(&q2_raw, &q2_x)?;
    let q2_dot_err = ((d_fast as f64) - (d_ref as f64)).abs();
    if q2_dot_err > 1e-5 {
        return Err(format!("Q2_0 dot fast vs scalar err={q2_dot_err:.3e}"));
    }
    let mut iq_out = [0.0f32; 256];
    let mut iq1s_blk = [0u8; 50];
    iq1s_blk[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
    dequantize_row_any(GgmlType::IQ1_S, &iq1s_blk, &mut iq_out)?;
    if ((iq_out[0] as f64) - (-0.875f64)).abs() > 1e-6 {
        return Err(format!("IQ1_S analytic check failed: got {}", iq_out[0]));
    }
    for (ty, bsz) in [
        (GgmlType::IQ1_M, 56usize),
        (GgmlType::IQ2_XXS, 66usize),
        (GgmlType::IQ2_XS, 74usize),
        (GgmlType::IQ2_S, 82usize),
    ] {
        let mut blk = vec![0u8; bsz];
        if ty != GgmlType::IQ1_M {
            blk[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        } else {
            blk[48..56].copy_from_slice(&[0x00, 0x38, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
        }
        dequantize_row_any(ty, &blk, &mut iq_out)?;
        if iq_out.iter().any(|v| !v.is_finite()) {
            return Err(format!("{ty:?} dequant produced non-finite value"));
        }
    }

    println!(
        "INKLING2_CPU_SELF_TEST_OK phys={} logical={} swa={} global={} sconv_err={err:.3e} situ_err={situ_err:.3e} q2_0_dot_err={q2_dot_err:.3e}",
        cfg.n_layer_phys,
        cfg.n_logical_layers(),
        cfg.n_swa_logical(),
        cfg.n_global_logical()
    );
    Ok(())
}

fn run_gguf_inspect(path: &Path, smoke_tokens: usize) -> Result<(), String> {
    let model = GgufModel::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let cfg = Inkling2Config::from_gguf(&model).map_err(|e| e.to_string())?;
    let tmap = Inkling2TensorMap::from_gguf(&model, &cfg).map_err(|e| e.to_string())?;
    let (gu_ty, dn_ty) = tmap
        .layers
        .first()
        .map(|l| (l.ffn_gate_up_exps.ggml_type, l.ffn_down_exps.ggml_type))
        .unwrap_or((GgmlType::F32, GgmlType::F32));
    println!(
        "INKLING2_GGUF_OK phys={} logical={} (swa={}, global={}) embd={} vocab={}/{} trunk_mib={} experts_mib={} loop_mib={} gu_ty={gu_ty:?} dn_ty={dn_ty:?} embd_ty={:?} out_ty={:?}",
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
        tmap.token_embd.ggml_type,
        tmap.output.ggml_type,
    );
    let n_smoke = if smoke_tokens > 0 {
        smoke_tokens
    } else if tmap.total_model_bytes() <= 256 * 1024 * 1024 {
        1
    } else {
        0
    };
    if n_smoke > 0 {
        let cpu = Inkling2CpuModel::from_gguf(&model)?;
        let mut st = Inkling2LoopState::new(&cpu.cfg, n_smoke.max(16))?;
        let mut tok = 0usize;
        for step in 0..n_smoke {
            let (logits, tel, taps) = cpu.forward_token(tok, step, &mut st, None)?;
            let top1 = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0);
            println!(
                "INKLING2_CPU_SMOKE_OK step={step} in_tok={tok} top1={top1} visits={} ctrls={} sconv={} routed_evals={} taps={}",
                tel.visits_executed,
                tel.cross_pass_controls,
                tel.sconv_ops,
                tel.routed_expert_evals,
                taps.len()
            );
            tok = top1;
        }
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
        if let Err(e) = run_gguf_inspect(Path::new(&path), args.smoke_tokens) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }

    ExitCode::SUCCESS
}
