#![deny(unsafe_op_in_unsafe_fn)]

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use ti_format::gguf::GgmlType;
use ti_format::json::{parse_json, JVal};
use ti_qwen4::config::{Qwen4KvQuant, Qwen4RuntimeConfig};
use ti_qwen4::cpu_iq::{active_isa_label, Qwen4CpuPool};
use ti_qwen4::moe::OwnedCpuMoe;
use ti_qwen4::quants::f32_to_f16;
#[cfg(feature = "gpu-self-test")]
use ti_qwen4::runtime::telemetry::verify_qwen4_sm75_kernels;
use ti_qwen4::runtime::{Qwen4Runtime, DECODE_BATCH_MAX};

const QWEN_EOS_IM_END: i32 = 248_046;
const QWEN_EOS_EOT: i32 = 248_044;
const DEFAULT_DETERMINISM_TOKENS: usize = 160;

struct CliArgs {
    gguf: Option<String>,
    ple_gguf: Option<String>,
    ref_json: Option<String>,
    case_filter: Option<String>,
    kernel_self_test: bool,
    cpu_self_test: bool,
    qsa_kv_host: bool,
    deterministic: bool,
    no_graphs: bool,
    max_context: Option<usize>,
    bench_decode: Option<usize>,
    kv_quant: Option<Qwen4KvQuant>,
    hc_q8: Option<bool>,
    kv_rot: Option<bool>,
    kv_grow: Option<bool>,
    decode_pcie_auto: Option<bool>,
    vcache_max_swaps: Option<usize>,
    mtp_draft_len: Option<usize>,
    dflash2: Option<PathBuf>,
    dflash2_max_k: Option<usize>,
    eval_bf16_ref: Option<(String, String)>,
    dump_logits_bin: Option<(String, String)>,
    passage_json: Option<String>,
    check_determinism: bool,
    passage_name: Option<String>,
    eval_begin: usize,
    eval_end: Option<usize>,
    eval_batch: usize,
    quant_tier: Option<String>,
    quant_bpw: Option<f64>,
    out_json: Option<String>,
    device_id: i32,
}

fn print_usage() {
    println!("Usage: ti-qwen4-parity [OPTIONS]");
    println!("  --gguf <path>            Path to Qwen4/QFN GGUF (or shard 00001-of-N)");
    println!("  --ple-gguf <path>        Optional explicit PLE GGUF path check");
    println!("  --ref-json <path>        Path to strata/llama.cpp reference JSON");
    println!("  --case <id>              Run only the named reference case ID");
    println!("  --eval-bf16-ref <passage.json> <ref.bin>");
    println!("                           Stream exact f64 fidelity vs raw LE BF16 reference logits");
    println!("  --dump-logits-bin <passage.json> <out.bf16.bin>");
    println!("                           Dump teacher-forced raw LE BF16 [N, vocab] logits binary");
    println!("  --passage <passage.json> Optional passage JSON for --check-determinism");
    println!("  --check-determinism      Run two teacher-forced passes across reset_slot(0) and fail on any bit diff");
    println!("  --passage-name <name>    Select passage key inside <passage.json>");
    println!("  --begin <N>              Start token index for BF16 eval/dump (default: 0)");
    println!("  --end <M>                Exclusive end token index for BF16 eval/dump");
    println!("  --eval-batch <N>         Teacher-forced forward batch size 1..=8 (default: 8)");
    println!("  --quant-tier <tier>      Optional quant_tier metadata for JSON output");
    println!("  --quant-bpw <bpw>        Optional quant_bpw metadata for JSON output");
    println!("  --out-json <path>        Optional path to write clean fidelity JSON report");
    println!("  --kernel-self-test       Run live sm_75 CUDA kernel parity self-test");
    println!("  --cpu-self-test          Run offline CPU MoE R4 + async bg parity test");
    println!("  --qsa-kv-host            Place QSA KV + indexer pool in Zone-B Host-UVA");
    println!("  --max-context <N>        Override maximum context length");
    println!("  --kv-quant <q>           KV quant: int8 | q8_0 (GPU Q8_0 only; f16 fails explicitly)");
    println!("  --hc-q8 / --no-hc-q8     Quantize BF16 hyper-connection weights to Q8_0 (default: on)");
    println!("  --kv-rot / --no-kv-rot   Lossless FWHT-256 QSA KV rotation before >=8-bit quant (default: off)");
    println!("  --kv-grow / --no-kv-grow Elastic VMM KV growth from 16K so spare VRAM feeds vcache (default: on)");
    println!("  --decode-pcie-auto       Auto-balance decode miss PCIe vs CPU split (default: on)");
    println!("  --no-decode-pcie-auto    Disable decode miss PCIe auto-balancing");
    println!("  --vcache-max-swaps <N>   Max vcache swaps per layer per step (0..=512)");
    println!("  --mtp-draft-len <N>      Override MTP draft length");
    println!("  --dflash2 <path>         Path to QFN DFlash2 DF2P .pack drafter");
    println!("  --dflash2-max-k <N>      Override DFlash2 max draft depth (0..=7)");
    println!("  --bench-decode <N>       Run N steady-state greedy decode tokens");
    println!("  --deterministic          Disable dynamic vcache swaps during run");
    println!("  --no-graphs              Disable CUDA graph capture");
    println!("  --device <id>            CUDA device index (default: 0)");
    println!("  -h, --help               Show this help");
}

fn parse_args() -> Result<Option<CliArgs>, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut out = CliArgs {
        gguf: None,
        ple_gguf: None,
        ref_json: None,
        case_filter: None,
        kernel_self_test: false,
        cpu_self_test: false,
        qsa_kv_host: false,
        deterministic: false,
        no_graphs: false,
        max_context: None,
        bench_decode: None,
        kv_quant: None,
        hc_q8: None,
        kv_rot: None,
        kv_grow: None,
        decode_pcie_auto: None,
        vcache_max_swaps: None,
        mtp_draft_len: None,
        dflash2: None,
        dflash2_max_k: None,
        eval_bf16_ref: None,
        dump_logits_bin: None,
        passage_json: None,
        check_determinism: false,
        passage_name: None,
        eval_begin: 0,
        eval_end: None,
        eval_batch: DECODE_BATCH_MAX,
        quant_tier: None,
        quant_bpw: None,
        out_json: None,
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
            "--ple-gguf" => {
                let v = args.get(i + 1).ok_or("--ple-gguf requires a path")?;
                out.ple_gguf = Some(v.clone());
                i += 2;
            }
            "--ref-json" => {
                let v = args.get(i + 1).ok_or("--ref-json requires a path")?;
                out.ref_json = Some(v.clone());
                i += 2;
            }
            "--case" => {
                let v = args.get(i + 1).ok_or("--case requires an id")?;
                out.case_filter = Some(v.clone());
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
            "--qsa-kv-host" => {
                out.qsa_kv_host = true;
                i += 1;
            }
            "--deterministic" => {
                out.deterministic = true;
                i += 1;
            }
            "--no-graphs" => {
                out.no_graphs = true;
                i += 1;
            }
            "--max-context" => {
                let v = args.get(i + 1).ok_or("--max-context requires an integer")?;
                let n = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --max-context {v:?}: {e}"))?;
                out.max_context = Some(n);
                i += 2;
            }
            "--bench-decode" => {
                let v = args.get(i + 1).ok_or("--bench-decode requires an integer")?;
                let n = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --bench-decode {v:?}: {e}"))?;
                out.bench_decode = Some(n);
                i += 2;
            }
            "--kv-quant" => {
                let v = args.get(i + 1).ok_or("--kv-quant requires a value")?;
                let q = Qwen4KvQuant::parse(v)
                    .ok_or_else(|| format!("invalid --kv-quant {v:?} (expected int8|q8_0|f16)"))?;
                out.kv_quant = Some(q);
                i += 2;
            }
            "--hc-q8" => {
                out.hc_q8 = Some(true);
                i += 1;
            }
            "--no-hc-q8" => {
                out.hc_q8 = Some(false);
                i += 1;
            }
            "--kv-rot" => {
                out.kv_rot = Some(true);
                i += 1;
            }
            "--no-kv-rot" => {
                out.kv_rot = Some(false);
                i += 1;
            }
            "--kv-grow" => {
                out.kv_grow = Some(true);
                i += 1;
            }
            "--no-kv-grow" => {
                out.kv_grow = Some(false);
                i += 1;
            }
            "--decode-pcie-auto" => {
                out.decode_pcie_auto = Some(true);
                i += 1;
            }
            "--no-decode-pcie-auto" => {
                out.decode_pcie_auto = Some(false);
                i += 1;
            }
            "--vcache-max-swaps" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--vcache-max-swaps requires an integer")?;
                let n = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --vcache-max-swaps {v:?}: {e}"))?;
                out.vcache_max_swaps = Some(n);
                i += 2;
            }
            "--mtp-draft-len" => {
                let v = args.get(i + 1).ok_or("--mtp-draft-len requires an integer")?;
                let n = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --mtp-draft-len {v:?}: {e}"))?;
                out.mtp_draft_len = Some(n);
                i += 2;
            }
            "--dflash2" => {
                let v = args.get(i + 1).ok_or("--dflash2 requires a path")?;
                out.dflash2 = Some(PathBuf::from(v));
                i += 2;
            }
            "--dflash2-max-k" => {
                let v = args.get(i + 1).ok_or("--dflash2-max-k requires an integer")?;
                let n = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --dflash2-max-k {v:?}: {e}"))?;
                out.dflash2_max_k = Some(n);
                i += 2;
            }
            "--eval-bf16-ref" => {
                let p = args
                    .get(i + 1)
                    .ok_or("--eval-bf16-ref requires <passage.json> <ref.bin>")?;
                let r = args
                    .get(i + 2)
                    .ok_or("--eval-bf16-ref requires <passage.json> <ref.bin>")?;
                out.eval_bf16_ref = Some((p.clone(), r.clone()));
                i += 3;
            }
            "--dump-logits-bin" => {
                let p = args
                    .get(i + 1)
                    .ok_or("--dump-logits-bin requires <passage.json> <out.bf16.bin>")?;
                let o = args
                    .get(i + 2)
                    .ok_or("--dump-logits-bin requires <passage.json> <out.bf16.bin>")?;
                out.dump_logits_bin = Some((p.clone(), o.clone()));
                i += 3;
            }
            "--passage" => {
                let v = args.get(i + 1).ok_or("--passage requires a path")?;
                out.passage_json = Some(v.clone());
                i += 2;
            }
            "--check-determinism" => {
                out.check_determinism = true;
                i += 1;
            }
            "--passage-name" => {
                let v = args.get(i + 1).ok_or("--passage-name requires a name")?;
                out.passage_name = Some(v.clone());
                i += 2;
            }
            "--begin" => {
                let v = args.get(i + 1).ok_or("--begin requires an integer")?;
                let n = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --begin {v:?}: {e}"))?;
                out.eval_begin = n;
                i += 2;
            }
            "--end" => {
                let v = args.get(i + 1).ok_or("--end requires an integer")?;
                let n = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --end {v:?}: {e}"))?;
                out.eval_end = Some(n);
                i += 2;
            }
            "--eval-batch" => {
                let v = args.get(i + 1).ok_or("--eval-batch requires an integer")?;
                let n = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --eval-batch {v:?}: {e}"))?;
                if n == 0 || n > DECODE_BATCH_MAX {
                    return Err(format!(
                        "--eval-batch {n} out of range 1..={DECODE_BATCH_MAX}"
                    ));
                }
                out.eval_batch = n;
                i += 2;
            }
            "--quant-tier" => {
                let v = args.get(i + 1).ok_or("--quant-tier requires a string")?;
                if v.trim().is_empty() {
                    return Err("--quant-tier must be non-empty".to_string());
                }
                out.quant_tier = Some(v.clone());
                i += 2;
            }
            "--quant-bpw" => {
                let v = args.get(i + 1).ok_or("--quant-bpw requires a number")?;
                let b = v
                    .parse::<f64>()
                    .map_err(|e| format!("invalid --quant-bpw {v:?}: {e}"))?;
                if !b.is_finite() || b <= 0.0 {
                    return Err(format!("--quant-bpw must be finite > 0, got {b}"));
                }
                out.quant_bpw = Some(b);
                i += 2;
            }
            "--out-json" => {
                let v = args.get(i + 1).ok_or("--out-json requires a path")?;
                out.out_json = Some(v.clone());
                i += 2;
            }
            "--device" => {
                let v = args.get(i + 1).ok_or("--device requires an integer")?;
                let d = v
                    .parse::<i32>()
                    .map_err(|e| format!("invalid --device {v:?}: {e}"))?;
                out.device_id = d;
                i += 2;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    if !out.kernel_self_test && !out.cpu_self_test && out.gguf.is_none() {
        return Err("provide --gguf <path>, --kernel-self-test, or --cpu-self-test".to_string());
    }
    Ok(Some(out))
}

fn fill_synth_quant(seed: u64, ty: GgmlType, n_rows: usize, k_cols: usize) -> Vec<u8> {
    let rb = ty.nbytes(k_cols).expect("valid quant row bytes");
    let mut buf = vec![0u8; n_rows * rb];
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    for b in &mut buf {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *b = (s & 0xff) as u8;
    }
    let scale = f32_to_f16(0.25).to_le_bytes();
    for row in buf.chunks_exact_mut(rb) {
        let blk_sz = match ty {
            GgmlType::Q2_0 | GgmlType::IQ4_NL => 18,
            GgmlType::IQ2_S => 82,
            GgmlType::IQ3_XXS => 98,
            GgmlType::IQ3_S => 110,
            GgmlType::IQ4_XS => 136,
            _ => continue,
        };
        for blk in row.chunks_exact_mut(blk_sz) {
            blk[0..2].copy_from_slice(&scale);
        }
    }
    buf
}

fn run_cpu_moe_bg_self_test() -> Result<(), String> {
    let pool = Qwen4CpuPool::global(4);
    let specs = [
        (512usize, 640usize, GgmlType::IQ2_S, GgmlType::IQ3_S, GgmlType::Q2_0),
        (512, 640, GgmlType::IQ3_XXS, GgmlType::IQ4_XS, GgmlType::IQ4_NL),
        (512, 512, GgmlType::IQ3_S, GgmlType::IQ3_S, GgmlType::IQ3_S),
    ];
    let mut cases = 0usize;
    let mut max_diff = 0.0f32;
    for (si, &(d, ff, g_ty, u_ty, d_ty)) in specs.iter().enumerate() {
        let n_exp = 4usize;
        let g_buf = fill_synth_quant(0x100 + si as u64, g_ty, n_exp * ff, d);
        let u_buf = fill_synth_quant(0x200 + si as u64, u_ty, n_exp * ff, d);
        let d_buf = fill_synth_quant(0x300 + si as u64, d_ty, n_exp * d, ff);
        let mut moe = OwnedCpuMoe::new_synthetic_layer(
            d, ff, n_exp, 2, g_ty, g_buf, u_ty, u_buf, d_ty, d_buf, true,
        )?;
        for &m in &[1usize, 2, 4, 8] {
            let x: Vec<f32> = (0..m * d)
                .map(|i| (((i * 29 + si * 7 + m * 13) % 89) as f32 - 44.0) * 0.015)
                .collect();
            let mut jobs = Vec::with_capacity(m * 2);
            for t in 0..m {
                jobs.push((t, t % n_exp, 0.6));
                jobs.push((t, (t + 1) % n_exp, 0.4));
            }
            let mut out_fg = vec![0.0f32; m * d];
            let mut out_bg = vec![0.0f32; m * d];
            moe.dispatch.eval_layer_batch(pool, 0, &x, m, &jobs, &mut out_fg);
            // SAFETY: x, jobs, and out_bg stay pinned on stack until finish_bg completes immediately below.
            unsafe {
                moe.dispatch
                    .launch_layer_batch_bg(pool, 0, &x, m, &jobs, &mut out_bg);
            }
            moe.dispatch.finish_bg(pool);
            for (i, (&a, &b)) in out_fg.iter().zip(out_bg.iter()).enumerate() {
                let diff = (a - b).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
                if a.to_bits() != b.to_bits() {
                    return Err(format!(
                        "CPU MoE bg vs fg mismatch spec={si} m={m} i={i} fg={a} bg={b}"
                    ));
                }
            }
            cases += 1;
        }
    }
    println!(
        "QWEN4_CPU_MOE_BG_OK cases={cases} max_abs_diff={max_diff:.6e} isa={}",
        active_isa_label()
    );
    Ok(())
}

struct Top1Stats {
    token_id: i32,
    logprob: f64,
    margin: f64,
}

fn analyze_logits_top1(logits: &[f32]) -> Top1Stats {
    if logits.is_empty() {
        return Top1Stats {
            token_id: 0,
            logprob: f64::NEG_INFINITY,
            margin: 0.0,
        };
    }
    let mut best_i = 0usize;
    let mut best_v = f64::NEG_INFINITY;
    let mut second_v = f64::NEG_INFINITY;
    for (i, &val) in logits.iter().enumerate() {
        let v = val as f64;
        if v > best_v {
            second_v = best_v;
            best_v = v;
            best_i = i;
        } else if v > second_v {
            second_v = v;
        }
    }
    let mut sum_exp = 0.0f64;
    for &val in logits {
        let d = (val as f64) - best_v;
        if d > -60.0 {
            sum_exp += d.exp();
        }
    }
    let logprob = -sum_exp.ln();
    let margin = if second_v.is_finite() {
        best_v - second_v
    } else {
        0.0
    };
    Top1Stats {
        token_id: best_i as i32,
        logprob,
        margin,
    }
}

fn parse_i32_arr(v: &JVal) -> Result<Vec<i32>, String> {
    let arr = v.as_arr()?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(item.as_i64()? as i32);
    }
    Ok(out)
}

fn parse_opt_i32_arr(v: &JVal) -> Vec<Option<i32>> {
    let Ok(arr) = v.as_arr() else {
        return Vec::new();
    };
    arr.iter()
        .map(|item| match item {
            JVal::Null => None,
            _ => item.as_i64().ok().map(|x| x as i32),
        })
        .collect()
}

fn parse_ref_logprobs(v: &JVal) -> Vec<Option<f64>> {
    let Ok(arr) = v.as_arr() else {
        return Vec::new();
    };
    arr.iter()
        .map(|item| item.get("logprob").and_then(|lp| lp.as_f64().ok()))
        .collect()
}

fn run_ref_json_parity(
    rt: &mut Qwen4Runtime,
    ref_path: &str,
    case_filter: Option<&str>,
) -> Result<(), String> {
    let bytes = std::fs::read(ref_path)
        .map_err(|e| format!("failed reading ref-json {ref_path}: {e}"))?;
    let root = parse_json(&bytes, false)?;
    let cases = root.req("cases")?.as_arr()?;

    let mut total_cases = 0usize;
    let mut exact_cases = 0usize;
    let mut total_ref_tokens = 0usize;
    let mut total_matched_tokens = 0usize;
    let mut sum_pf_tps = 0.0f64;
    let mut sum_dec_tps = 0.0f64;
    let mut dec_tps_cases = 0usize;

    for case in cases {
        let id = case.req("id")?.as_str()?;
        if let Some(filt) = case_filter {
            if id != filt {
                continue;
            }
        }
        let prompt_ids = parse_i32_arr(case.req("prompt_ids")?)?;
        let max_tokens = case
            .get("max_tokens")
            .and_then(|v| v.as_u64().ok())
            .unwrap_or(32) as usize;
        let retok = case
            .get("output_ids_retok")
            .and_then(|v| parse_i32_arr(v).ok())
            .unwrap_or_default();
        let from_lp = case
            .get("output_ids_from_logprobs")
            .map(parse_opt_i32_arr)
            .unwrap_or_default();
        let ref_lps = case
            .get("logprobs")
            .map(parse_ref_logprobs)
            .unwrap_or_default();

        let ref_ids: Vec<Option<i32>> = if !retok.is_empty() {
            retok.iter().map(|&t| Some(t)).collect()
        } else if !from_lp.is_empty() {
            from_lp
        } else {
            Vec::new()
        };
        let target_steps = if !ref_ids.is_empty() {
            ref_ids.len()
        } else {
            max_tokens.max(1)
        };

        rt.reset_slot(0)?;
        let t_pf = Instant::now();
        let mut logits = rt.forward_chunk_for_slot(0, &prompt_ids)?;
        let pf_s = t_pf.elapsed().as_secs_f64().max(1e-9);
        let pf_tps = (prompt_ids.len() as f64) / pf_s;

        let mut gen_ids = Vec::with_capacity(target_steps);
        let mut gen_lps = Vec::with_capacity(target_steps);
        let mut gen_margins = Vec::with_capacity(target_steps);
        let t_dec = Instant::now();
        let mut dec_steps = 0usize;

        for step in 0..target_steps {
            let st = analyze_logits_top1(&logits);
            gen_ids.push(st.token_id);
            gen_lps.push(st.logprob);
            gen_margins.push(st.margin);
            let is_eos = st.token_id == QWEN_EOS_IM_END || st.token_id == QWEN_EOS_EOT;
            if is_eos && ref_ids.is_empty() {
                break;
            }
            if step + 1 < target_steps {
                logits = rt.forward_token_slot(0, st.token_id)?;
                dec_steps += 1;
            }
        }
        let dec_s = t_dec.elapsed().as_secs_f64().max(1e-9);
        let dec_tps = if dec_steps > 0 {
            (dec_steps as f64) / dec_s
        } else {
            0.0
        };

        let mut comparable = 0usize;
        let mut matched = 0usize;
        let mut prefix_match = 0usize;
        let mut prefix_open = true;
        let mut first_div: Option<(usize, i32, i32, f64, f64)> = None;
        let mut max_lp_err = 0.0f64;

        for (step, &ref_opt) in ref_ids.iter().enumerate() {
            let Some(ref_tok) = ref_opt else {
                continue;
            };
            comparable += 1;
            let got_tok = gen_ids.get(step).copied().unwrap_or(-1);
            let got_lp = gen_lps.get(step).copied().unwrap_or(f64::NAN);
            let got_margin = gen_margins.get(step).copied().unwrap_or(0.0);
            if got_tok == ref_tok {
                matched += 1;
                if prefix_open {
                    prefix_match += 1;
                }
                if let Some(Some(rlp)) = ref_lps.get(step) {
                    let e = (got_lp - *rlp).abs();
                    if e > max_lp_err {
                        max_lp_err = e;
                    }
                }
            } else {
                prefix_open = false;
                if first_div.is_none() {
                    first_div = Some((step, got_tok, ref_tok, got_lp, got_margin));
                }
            }
        }

        total_cases += 1;
        total_ref_tokens += comparable;
        total_matched_tokens += matched;
        if comparable == 0 || matched == comparable {
            exact_cases += 1;
        }
        sum_pf_tps += pf_tps;
        if dec_steps > 0 {
            sum_dec_tps += dec_tps;
            dec_tps_cases += 1;
        }

        let div_str = match first_div {
            None => "none".to_string(),
            Some((s, g, r, lp, mg)) => {
                format!("step={s}(got={g},ref={r},lp={lp:.4},margin={mg:.4})")
            }
        };
        println!(
            "CASE id={id} prompt={} gen={} ref={} match={matched}/{comparable} prefix={prefix_match} first_div={div_str} max_lp_err={max_lp_err:.4} prefill_tps={pf_tps:.1} decode_tps={dec_tps:.2}",
            prompt_ids.len(),
            gen_ids.len(),
            comparable
        );
        if first_div.is_some() || comparable == 0 {
            let show = gen_ids.len().min(12);
            println!("  gen_head={:?}", &gen_ids[..show]);
            if !ref_ids.is_empty() {
                let rshow = ref_ids.len().min(12);
                println!("  ref_head={:?}", &ref_ids[..rshow]);
            }
        }
    }

    let avg_pf = if total_cases > 0 {
        sum_pf_tps / (total_cases as f64)
    } else {
        0.0
    };
    let avg_dec = if dec_tps_cases > 0 {
        sum_dec_tps / (dec_tps_cases as f64)
    } else {
        0.0
    };
    let tel = rt.phase_telemetry();
    println!(
        "QWEN4_PARITY_SUMMARY cases={total_cases} matched_tokens={total_matched_tokens}/{total_ref_tokens} exact_cases={exact_cases}/{total_cases} avg_prefill_tps={avg_pf:.1} avg_decode_tps={avg_dec:.2} vram_mib={} vcache_hits={} vcache_misses={} vcache_swaps={}",
        tel.vram_bytes >> 20,
        tel.vcache_hits,
        tel.vcache_misses,
        tel.vcache_swaps
    );
    Ok(())
}

fn run_bench_decode(rt: &mut Qwen4Runtime, n_tokens: usize) -> Result<(), String> {
    if n_tokens == 0 {
        return Ok(());
    }
    rt.reset_slot(0)?;
    let seed_prompt = [151_644i32, 872, 198, 3838, 374, 220, 17, 489, 17, 30, 151_645, 198];
    let safe_prompt: Vec<i32> = seed_prompt
        .iter()
        .map(|&t| if (t as usize) < rt.vocab_size { t } else { 1 })
        .collect();
    let mut logits = rt.forward_chunk_for_slot(0, &safe_prompt)?;
    let t0 = Instant::now();
    let mut last_tok = analyze_logits_top1(&logits).token_id;
    for _ in 0..n_tokens {
        logits = rt.forward_token_slot(0, last_tok)?;
        last_tok = analyze_logits_top1(&logits).token_id;
    }
    let elapsed = t0.elapsed();
    let tps = (n_tokens as f64) / elapsed.as_secs_f64().max(1e-9);
    let tel = rt.phase_telemetry();
    println!(
        "QWEN4_BENCH_DECODE tokens={n_tokens} elapsed_ms={:.2} decode_tps={tps:.2} vram_mib={} ple_us={} gdn_us={} qsa_us={} moe_gpu_us={} moe_cpu_us={} trunk_us={} vcache_hits={} vcache_misses={} vcache_swaps={} graph_launches={}",
        elapsed.as_secs_f64() * 1000.0,
        tel.vram_bytes >> 20,
        tel.ple_us,
        tel.gdn_us,
        tel.qsa_us,
        tel.moe_gpu_us,
        tel.moe_cpu_us,
        tel.trunk_us,
        tel.vcache_hits,
        tel.vcache_misses,
        tel.vcache_swaps,
        tel.graph_launches
    );
    Ok(())
}

#[inline]
fn bf16_le_to_f64(b0: u8, b1: u8) -> f64 {
    let bits = u16::from_le_bytes([b0, b1]);
    f32::from_bits((bits as u32) << 16) as f64
}

#[inline]
fn f32_to_bf16_le(v: f32) -> [u8; 2] {
    let bits = v.to_bits();
    let u = if (bits & 0x7f80_0000) == 0x7f80_0000 {
        let high = (bits >> 16) as u16;
        if (bits & 0x007f_ffff) != 0 {
            high | 0x0040
        } else {
            high
        }
    } else {
        let lsb = (bits >> 16) & 1;
        (bits.wrapping_add(0x7fffu32 + lsb) >> 16) as u16
    };
    u.to_le_bytes()
}

fn round_dp(x: f64, dp: i32) -> f64 {
    if !x.is_finite() || x.abs() > 1e11 {
        return x;
    }
    let scale = 10.0f64.powi(dp);
    let r = (x * scale).round() / scale;
    if r == 0.0 {
        0.0
    } else {
        r
    }
}

fn percentile_f64(values: &mut [f64], pct: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    if values.len() == 1 {
        return values[0];
    }
    let rank = (pct / 100.0) * ((values.len() - 1) as f64);
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    if lo == hi {
        values[lo]
    } else {
        let frac = rank - (lo as f64);
        values[lo] * (1.0 - frac) + values[hi] * frac
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn parse_checked_token_ids(v: &JVal, vocab_size: usize) -> Result<Vec<i32>, String> {
    let arr = v.as_arr()?;
    if arr.is_empty() {
        return Err("passage token ids array is empty".to_string());
    }
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let raw = item
            .as_i64()
            .map_err(|e| format!("passage token[{idx}]: {e}"))?;
        if raw < 0 || (raw as u64) >= (vocab_size as u64) {
            return Err(format!(
                "passage token[{idx}]={raw} out of vocab range [0, {vocab_size})"
            ));
        }
        out.push(raw as i32);
    }
    Ok(out)
}

fn extract_ids_from_entry(v: &JVal, vocab_size: usize) -> Result<Vec<i32>, String> {
    if matches!(v, JVal::Arr(_)) {
        return parse_checked_token_ids(v, vocab_size);
    }
    if let Some(ids) = v.get("ids") {
        return parse_checked_token_ids(ids, vocab_size);
    }
    if let Some(ids) = v.get("token_ids") {
        return parse_checked_token_ids(ids, vocab_size);
    }
    Err("passage entry missing 'ids' or 'token_ids' array".to_string())
}

fn load_passage_ids(
    path: &str,
    passage_name: Option<&str>,
    vocab_size: usize,
) -> Result<(String, Vec<i32>), String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("failed reading passage json {path}: {e}"))?;
    let root = parse_json(&bytes, false)?;
    let fallback = Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("passage")
        .to_string();

    match &root {
        JVal::Arr(_) => {
            let name = passage_name.map(str::to_string).unwrap_or(fallback);
            let ids = parse_checked_token_ids(&root, vocab_size)?;
            Ok((name, ids))
        }
        JVal::Obj(map) => {
            if let Some(name) = passage_name {
                if let Some(entry) = map.get(name) {
                    let ids = extract_ids_from_entry(entry, vocab_size)?;
                    return Ok((name.to_string(), ids));
                }
                if matches!(map.get("ids"), Some(JVal::Arr(_)))
                    || matches!(map.get("token_ids"), Some(JVal::Arr(_)))
                {
                    let ids = extract_ids_from_entry(&root, vocab_size)?;
                    return Ok((name.to_string(), ids));
                }
                let keys: Vec<&str> = map.keys().map(String::as_str).collect();
                return Err(format!(
                    "passage {name:?} not found in {path}; available keys: {keys:?}"
                ));
            }
            if matches!(map.get("ids"), Some(JVal::Arr(_)))
                || matches!(map.get("token_ids"), Some(JVal::Arr(_)))
            {
                let ids = extract_ids_from_entry(&root, vocab_size)?;
                return Ok((fallback, ids));
            }
            if map.len() == 1 {
                let (k, v) = map.iter().next().ok_or("passage json object is empty")?;
                let ids = extract_ids_from_entry(v, vocab_size)?;
                return Ok((k.clone(), ids));
            }
            if map.is_empty() {
                return Err(format!("passage json {path} object is empty"));
            }
            let keys: Vec<&str> = map.keys().map(String::as_str).collect();
            Err(format!(
                "passage json {path} has multiple entries {keys:?}; pass --passage-name <name>"
            ))
        }
        _ => Err(format!(
            "passage json {path} must be a JSON object or array of token IDs"
        )),
    }
}

fn resolve_eval_range(
    n_ids: usize,
    begin: usize,
    end_opt: Option<usize>,
    max_ctx: usize,
) -> Result<(usize, usize), String> {
    let end = end_opt.unwrap_or(n_ids);
    if begin >= end {
        return Err(format!("invalid eval range [{begin}, {end})"));
    }
    if end > n_ids {
        return Err(format!("--end {end} exceeds passage length {n_ids}"));
    }
    if end > max_ctx {
        return Err(format!(
            "eval end {end} exceeds runtime max_ctx {max_ctx} (raise --max-context)"
        ));
    }
    Ok((begin, end))
}

struct RowFidelity {
    kld: f64,
    cos: f64,
    top1_hit: bool,
    nll_pair: Option<(f64, f64)>,
}

fn score_logit_row_f64(
    ref_row: &[f64],
    cand_row: &[f32],
    target_id: Option<usize>,
    tok_idx: usize,
) -> Result<RowFidelity, String> {
    let vocab = ref_row.len();
    if vocab == 0 || cand_row.len() != vocab {
        return Err(format!(
            "token {tok_idx}: logit row vocab mismatch ref={vocab} cand={}",
            cand_row.len()
        ));
    }
    let mut max_r = f64::NEG_INFINITY;
    let mut argmax_r = 0usize;
    let mut max_c = f64::NEG_INFINITY;
    let mut argmax_c = 0usize;
    let mut dot = 0.0f64;
    let mut nr2 = 0.0f64;
    let mut nc2 = 0.0f64;

    for i in 0..vocab {
        let r = ref_row[i];
        let c = cand_row[i] as f64;
        if !r.is_finite() {
            return Err(format!("non-finite ref logit at token {tok_idx} vocab {i}"));
        }
        if !c.is_finite() {
            return Err(format!("non-finite cand logit at token {tok_idx} vocab {i}"));
        }
        if r > max_r {
            max_r = r;
            argmax_r = i;
        }
        if c > max_c {
            max_c = c;
            argmax_c = i;
        }
        dot += r * c;
        nr2 += r * r;
        nc2 += c * c;
    }

    let mut sum_exp_r = 0.0f64;
    let mut sum_exp_c = 0.0f64;
    for i in 0..vocab {
        sum_exp_r += (ref_row[i] - max_r).exp();
        sum_exp_c += ((cand_row[i] as f64) - max_c).exp();
    }
    let lse_r = max_r + sum_exp_r.ln();
    let lse_c = max_c + sum_exp_c.ln();

    let mut kld = 0.0f64;
    for i in 0..vocab {
        let lr = ref_row[i] - lse_r;
        let lc = (cand_row[i] as f64) - lse_c;
        let p = lr.exp();
        if p > 0.0 {
            kld += p * (lr - lc);
        }
    }
    if kld < 0.0 {
        kld = 0.0;
    }

    let cos = if nr2 == 0.0 && nc2 == 0.0 {
        1.0
    } else if nr2 == 0.0 || nc2 == 0.0 {
        0.0
    } else {
        (dot / (nr2.sqrt() * nc2.sqrt())).clamp(-1.0, 1.0)
    };

    let nll_pair = match target_id {
        Some(tgt) => {
            if tgt >= vocab {
                return Err(format!(
                    "token {tok_idx}: target_id {tgt} out of vocab range [0, {vocab})"
                ));
            }
            let nll_r = -(ref_row[tgt] - lse_r);
            let nll_c = -((cand_row[tgt] as f64) - lse_c);
            Some((nll_r, nll_c))
        }
        None => None,
    };

    Ok(RowFidelity {
        kld,
        cos,
        top1_hit: argmax_r == argmax_c,
        nll_pair,
    })
}

fn forward_teacher_step(
    rt: &mut Qwen4Runtime,
    chunk: &[i32],
) -> Result<Vec<f32>, String> {
    if chunk.len() == 1 {
        return rt.forward_token_slot(0, chunk[0]);
    }
    let logits = rt.forward_chunk_spec_for_slot(0, chunk)?;
    if rt.has_dflash2() {
        rt.dflash2_commit_accepted(0, chunk.len())?;
    }
    Ok(logits)
}

fn run_eval_bf16_ref(
    rt: &mut Qwen4Runtime,
    passage_path: &str,
    ref_bin_path: &str,
    cli: &CliArgs,
) -> Result<(), String> {
    let vocab = rt.vocab_size;
    let (passage_name, ids) =
        load_passage_ids(passage_path, cli.passage_name.as_deref(), vocab)?;
    let (begin, end) = resolve_eval_range(ids.len(), cli.eval_begin, cli.eval_end, rt.max_ctx)?;

    let row_bytes = vocab
        .checked_mul(2)
        .ok_or("vocab_size * 2 overflow".to_string())?;
    let expected_bytes = (ids.len() as u64)
        .checked_mul(row_bytes as u64)
        .ok_or("reference binary byte size overflow".to_string())?;

    let ref_file = File::open(ref_bin_path)
        .map_err(|e| format!("failed opening ref bf16 bin {ref_bin_path}: {e}"))?;
    let actual_bytes = ref_file
        .metadata()
        .map_err(|e| format!("failed stating ref bf16 bin {ref_bin_path}: {e}"))?
        .len();
    if actual_bytes != expected_bytes {
        let actual_rows = actual_bytes / (row_bytes as u64);
        return Err(format!(
            "ref bf16 bin {ref_bin_path} size mismatch: got {actual_bytes} B ({actual_rows} rows), expected {expected_bytes} B ({} rows x {vocab} vocab x 2 B)",
            ids.len()
        ));
    }

    let mut reader = BufReader::with_capacity(4 * 1024 * 1024, ref_file);
    let seek_off = (begin as u64)
        .checked_mul(row_bytes as u64)
        .ok_or("seek offset overflow".to_string())?;
    reader
        .seek(SeekFrom::Start(seek_off))
        .map_err(|e| format!("failed seeking ref bf16 bin {ref_bin_path}: {e}"))?;

    rt.reset_slot(0)?;
    let t0 = Instant::now();
    if begin > 0 {
        let _ = rt.forward_chunk_for_slot(0, &ids[..begin])?;
    }

    let n_eval = end - begin;
    let mut ref_raw = vec![0u8; row_bytes];
    let mut ref_f64 = vec![0.0f64; vocab];
    let mut klds = Vec::with_capacity(n_eval);
    let mut sum_kld = 0.0f64;
    let mut sum_cos = 0.0f64;
    let mut sum_nll_ref = 0.0f64;
    let mut sum_nll_cand = 0.0f64;
    let mut n_ppl = 0usize;
    let mut top1_hits = 0usize;

    let mut pos = begin;
    while pos < end {
        let step_m = cli.eval_batch.min(end - pos);
        let logits = forward_teacher_step(rt, &ids[pos..pos + step_m])?;
        if logits.len() != step_m * vocab {
            return Err(format!(
                "forward logits length mismatch at pos={pos}: got {}, expected {}",
                logits.len(),
                step_m * vocab
            ));
        }
        for r in 0..step_m {
            let tok_idx = pos + r;
            reader.read_exact(&mut ref_raw).map_err(|e| {
                format!("failed reading ref bf16 row {tok_idx} from {ref_bin_path}: {e}")
            })?;
            for (dst, pair) in ref_f64.iter_mut().zip(ref_raw.chunks_exact(2)) {
                *dst = bf16_le_to_f64(pair[0], pair[1]);
            }
            let cand_row = &logits[r * vocab..(r + 1) * vocab];
            let target_id = if tok_idx + 1 < ids.len() {
                Some(ids[tok_idx + 1] as usize)
            } else {
                None
            };
            let row = score_logit_row_f64(&ref_f64, cand_row, target_id, tok_idx)?;
            klds.push(row.kld);
            sum_kld += row.kld;
            sum_cos += row.cos;
            if row.top1_hit {
                top1_hits += 1;
            }
            if let Some((nr, nc)) = row.nll_pair {
                sum_nll_ref += nr;
                sum_nll_cand += nc;
                n_ppl += 1;
            }
        }
        pos += step_m;
    }

    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    let eval_tps = (n_eval as f64) / elapsed_s;
    let n_f = n_eval as f64;
    let kld_mean = round_dp(sum_kld / n_f, 6);
    let kld_p99 = round_dp(percentile_f64(&mut klds, 99.0), 6);
    let logit_cos = round_dp(sum_cos / n_f, 6);
    let top1_agree_pct = round_dp(100.0 * (top1_hits as f64) / n_f, 2);

    let (ppl_ref, ppl_cand, ppl_delta_pct) = if n_ppl > 0 {
        let mean_nll_ref = sum_nll_ref / (n_ppl as f64);
        let mean_nll_cand = sum_nll_cand / (n_ppl as f64);
        let ppl_ref_raw = mean_nll_ref.min(700.0).exp();
        let ppl_cand_raw = mean_nll_cand.min(700.0).exp();
        let delta = if ppl_ref_raw > 0.0 {
            Some(round_dp(
                100.0 * (ppl_cand_raw - ppl_ref_raw) / ppl_ref_raw,
                3,
            ))
        } else {
            None
        };
        (
            Some(round_dp(ppl_ref_raw, 4)),
            Some(round_dp(ppl_cand_raw, 4)),
            delta,
        )
    } else {
        (None, None, None)
    };

    let ppl_cand_s = match ppl_cand {
        Some(v) => format!("{v:.4}"),
        None => "null".to_string(),
    };
    let ppl_ref_s = match ppl_ref {
        Some(v) => format!("{v:.4}"),
        None => "null".to_string(),
    };
    let ppl_delta_s = match ppl_delta_pct {
        Some(v) => format!("{v:.3}"),
        None => "null".to_string(),
    };
    let tier_s = match &cli.quant_tier {
        Some(t) => format!("\"{}\"", json_escape(t)),
        None => "null".to_string(),
    };
    let bpw_s = match cli.quant_bpw {
        Some(b) => format!("{:.3}", round_dp(b, 3)),
        None => "null".to_string(),
    };

    let json_payload = format!(
        "{{\n  \"passage\": \"{}\",\n  \"begin\": {begin},\n  \"end\": {end},\n  \"n_tokens\": {n_eval},\n  \"n_ppl_tokens\": {n_ppl},\n  \"vocab_size\": {vocab},\n  \"kld_mean\": {kld_mean:.6},\n  \"kld_p99\": {kld_p99:.6},\n  \"ppl_wikitext2\": {ppl_cand_s},\n  \"ppl_ref\": {ppl_ref_s},\n  \"ppl_delta_pct\": {ppl_delta_s},\n  \"logit_cos\": {logit_cos:.6},\n  \"top1_agree_pct\": {top1_agree_pct:.2},\n  \"quant_tier\": {tier_s},\n  \"quant_bpw\": {bpw_s},\n  \"elapsed_s\": {elapsed_s:.3},\n  \"eval_tps\": {eval_tps:.2}\n}}",
        json_escape(&passage_name)
    );

    if let Some(out_path) = &cli.out_json {
        let p = Path::new(out_path);
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("failed creating dir for {out_path}: {e}"))?;
            }
        }
        std::fs::write(p, format!("{json_payload}\n"))
            .map_err(|e| format!("failed writing {out_path}: {e}"))?;
    }

    println!("{json_payload}");
    Ok(())
}

fn run_dump_logits_bin(
    rt: &mut Qwen4Runtime,
    passage_path: &str,
    out_bin_path: &str,
    cli: &CliArgs,
) -> Result<(), String> {
    let vocab = rt.vocab_size;
    let (passage_name, ids) =
        load_passage_ids(passage_path, cli.passage_name.as_deref(), vocab)?;
    let (begin, end) = resolve_eval_range(ids.len(), cli.eval_begin, cli.eval_end, rt.max_ctx)?;

    let out_p = Path::new(out_bin_path);
    if let Some(parent) = out_p.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed creating dir for {out_bin_path}: {e}"))?;
        }
    }
    let out_file = File::create(out_p)
        .map_err(|e| format!("failed creating {out_bin_path}: {e}"))?;
    let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, out_file);

    rt.reset_slot(0)?;
    let t0 = Instant::now();
    if begin > 0 {
        let _ = rt.forward_chunk_for_slot(0, &ids[..begin])?;
    }

    let n_eval = end - begin;
    let row_bytes = vocab
        .checked_mul(2)
        .ok_or("vocab_size * 2 overflow".to_string())?;
    let mut out_row = vec![0u8; row_bytes];
    let mut pos = begin;
    while pos < end {
        let step_m = cli.eval_batch.min(end - pos);
        let logits = forward_teacher_step(rt, &ids[pos..pos + step_m])?;
        if logits.len() != step_m * vocab {
            return Err(format!(
                "forward logits length mismatch at pos={pos}: got {}, expected {}",
                logits.len(),
                step_m * vocab
            ));
        }
        for r in 0..step_m {
            let tok_idx = pos + r;
            let cand_row = &logits[r * vocab..(r + 1) * vocab];
            for (i, (&val, dst)) in cand_row.iter().zip(out_row.chunks_exact_mut(2)).enumerate() {
                if !val.is_finite() {
                    return Err(format!(
                        "non-finite cand logit at token {tok_idx} vocab {i}"
                    ));
                }
                let le = f32_to_bf16_le(val);
                dst[0] = le[0];
                dst[1] = le[1];
            }
            writer
                .write_all(&out_row)
                .map_err(|e| format!("failed writing {out_bin_path} at token {tok_idx}: {e}"))?;
        }
        pos += step_m;
    }
    writer
        .flush()
        .map_err(|e| format!("failed flushing {out_bin_path}: {e}"))?;

    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    let eval_tps = (n_eval as f64) / elapsed_s;
    let total_bytes = (n_eval as u64) * (row_bytes as u64);
    println!(
        "QWEN4_DUMP_LOGITS_BIN_OK passage={passage_name} begin={begin} end={end} n_tokens={n_eval} vocab={vocab} bytes={total_bytes} elapsed_s={elapsed_s:.2} eval_tps={eval_tps:.2} path={out_bin_path}"
    );
    Ok(())
}

fn synth_determinism_tokens(n_tokens: usize, vocab_size: usize) -> Vec<i32> {
    let seed_prefix = [
        151_644i32, 872, 198, 3838, 374, 220, 17, 489, 17, 30, 151_645, 198,
    ];
    let v_mod = vocab_size.max(2) as u64;
    let mut out = Vec::with_capacity(n_tokens);
    for &t in &seed_prefix {
        if out.len() >= n_tokens {
            break;
        }
        let safe = if (t as usize) < vocab_size { t } else { 1 };
        out.push(safe);
    }
    let mut state = 0x517c_c1b7_2722_0a95u64;
    while out.len() < n_tokens {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let tok = (1 + (state % (v_mod - 1))) as i32;
        out.push(tok);
    }
    out
}

fn run_check_determinism_passes(
    rt: &mut Qwen4Runtime,
    passage_name: &str,
    ids: &[i32],
    begin: usize,
    end: usize,
    eval_batch: usize,
) -> Result<(), String> {
    let vocab = rt.vocab_size;
    let n_eval = end - begin;
    let total_elems = n_eval
        .checked_mul(vocab)
        .ok_or("determinism logits buffer size overflow".to_string())?;

    let t0 = Instant::now();
    rt.reset_slot(0)?;
    if begin > 0 {
        let _ = rt.forward_chunk_for_slot(0, &ids[..begin])?;
    }
    let mut pass1 = Vec::with_capacity(total_elems);
    let mut pos = begin;
    while pos < end {
        let step_m = eval_batch.min(end - pos);
        let logits = forward_teacher_step(rt, &ids[pos..pos + step_m])?;
        if logits.len() != step_m * vocab {
            return Err(format!(
                "determinism pass1 logits length mismatch at pos={pos}: got {}, expected {}",
                logits.len(),
                step_m * vocab
            ));
        }
        pass1.extend_from_slice(&logits);
        pos += step_m;
    }

    rt.reset_slot(0)?;
    if begin > 0 {
        let _ = rt.forward_chunk_for_slot(0, &ids[..begin])?;
    }
    let mut diff_elems: usize = 0;
    let mut max_abs_diff: f64 = 0.0;
    let mut first_diff: Option<(usize, usize, f32, f32)> = None;
    let mut pos2 = begin;
    while pos2 < end {
        let step_m = eval_batch.min(end - pos2);
        let logits2 = forward_teacher_step(rt, &ids[pos2..pos2 + step_m])?;
        if logits2.len() != step_m * vocab {
            return Err(format!(
                "determinism pass2 logits length mismatch at pos={pos2}: got {}, expected {}",
                logits2.len(),
                step_m * vocab
            ));
        }
        for r in 0..step_m {
            let tok_idx = pos2 + r;
            let row_off = (tok_idx - begin) * vocab;
            let row1 = &pass1[row_off..row_off + vocab];
            let row2 = &logits2[r * vocab..(r + 1) * vocab];
            for v in 0..vocab {
                let a = row1[v];
                let b = row2[v];
                if !a.is_finite() || !b.is_finite() || a.to_bits() != b.to_bits() {
                    diff_elems += 1;
                    let abs_d = if a.is_finite() && b.is_finite() {
                        ((a as f64) - (b as f64)).abs()
                    } else {
                        f64::INFINITY
                    };
                    if abs_d > max_abs_diff {
                        max_abs_diff = abs_d;
                    }
                    if first_diff.is_none() {
                        first_diff = Some((tok_idx, v, a, b));
                    }
                }
            }
        }
        pos2 += step_m;
    }

    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    if diff_elems != 0 || max_abs_diff != 0.0 {
        let (first_pos_s, detail_s) = match first_diff {
            Some((tok_idx, v, a, b)) => (
                format!("{tok_idx}"),
                format!("vocab={v} pass1={a:.6e} pass2={b:.6e}"),
            ),
            None => ("none".to_string(), "none".to_string()),
        };
        return Err(format!(
            "QWEN4_DETERMINISM_FAIL passage={passage_name} begin={begin} end={end} n_tokens={n_eval} eval_batch={eval_batch} first_diff_pos={first_pos_s} diff_elems={diff_elems}/{total_elems} max_abs_diff={max_abs_diff:.6e} ({detail_s})"
        ));
    }

    println!(
        "QWEN4_DETERMINISM_OK passage={passage_name} begin={begin} end={end} n_tokens={n_eval} vocab={vocab} eval_batch={eval_batch} total_elems={total_elems} diff_elems=0 max_abs_diff=0.000000e0 elapsed_s={elapsed_s:.2}"
    );
    Ok(())
}

fn run_check_determinism(rt: &mut Qwen4Runtime, cli: &CliArgs) -> Result<(), String> {
    let vocab = rt.vocab_size;
    let passage_path = cli
        .passage_json
        .as_deref()
        .or_else(|| cli.eval_bf16_ref.as_ref().map(|(p, _)| p.as_str()))
        .or_else(|| cli.dump_logits_bin.as_ref().map(|(p, _)| p.as_str()));

    let (passage_name, ids, begin, end) = if let Some(p) = passage_path {
        let (name, ids) = load_passage_ids(p, cli.passage_name.as_deref(), vocab)?;
        let default_end = cli
            .eval_begin
            .saturating_add(DEFAULT_DETERMINISM_TOKENS)
            .min(ids.len());
        let (b, e) = resolve_eval_range(
            ids.len(),
            cli.eval_begin,
            Some(cli.eval_end.unwrap_or(default_end)),
            rt.max_ctx,
        )?;
        (name, ids, b, e)
    } else {
        let target_end = cli
            .eval_end
            .unwrap_or_else(|| cli.eval_begin.saturating_add(DEFAULT_DETERMINISM_TOKENS));
        if target_end == 0 {
            return Err("determinism check requires --end > 0".to_string());
        }
        if target_end > rt.max_ctx {
            return Err(format!(
                "determinism end {target_end} exceeds runtime max_ctx {} (raise --max-context)",
                rt.max_ctx
            ));
        }
        let ids = synth_determinism_tokens(target_end, vocab);
        let (b, e) = resolve_eval_range(ids.len(), cli.eval_begin, Some(target_end), rt.max_ctx)?;
        ("synth_determinism".to_string(), ids, b, e)
    };

    let prev_det = (rt.deterministic, rt.vcache.deterministic);
    rt.deterministic = true;
    rt.vcache.deterministic = true;
    let res = run_check_determinism_passes(rt, &passage_name, &ids, begin, end, cli.eval_batch);
    rt.deterministic = prev_det.0;
    rt.vcache.deterministic = prev_det.1;
    res
}

fn run_main() -> Result<(), String> {
    let Some(cli) = parse_args()? else {
        return Ok(());
    };

    if cli.cpu_self_test {
        run_cpu_moe_bg_self_test()?;
    }

    if cli.kernel_self_test {
        #[cfg(feature = "gpu-self-test")]
        {
            let rep = verify_qwen4_sm75_kernels(cli.device_id)?;
            println!(
                "QWEN4_GPU_KERNELS_OK checked_quants={} max_gemv_rel_err={:.6e} max_soa16_rel_err={:.6e} max_gdn_wy_err={:.6e}",
                rep.checked_quants, rep.max_gemv_rel_err, rep.max_soa16_rel_err, rep.max_gdn_wy_err
            );
        }
        #[cfg(not(feature = "gpu-self-test"))]
        {
            return Err(
                "ti-qwen4-parity was built without GPU self-tests; rebuild with `--features ti-qwen4/gpu-self-test`"
                    .to_string(),
            );
        }
    }

    let pure_json_stdout = cli.eval_bf16_ref.is_some()
        && cli.ref_json.is_none()
        && cli.bench_decode.is_none()
        && cli.dump_logits_bin.is_none()
        && !cli.check_determinism
        && !cli.kernel_self_test
        && !cli.cpu_self_test;

    if let Some(gguf_path) = &cli.gguf {
        if let Some(ple_path) = &cli.ple_gguf {
            if !Path::new(ple_path).is_file() {
                return Err(format!("--ple-gguf not found: {ple_path}"));
            }
            if pure_json_stdout {
                eprintln!("QWEN4_PLE_GGUF_VERIFIED path={ple_path}");
            } else {
                println!("QWEN4_PLE_GGUF_VERIFIED path={ple_path}");
            }
        }
        let mut rt_cfg = Qwen4RuntimeConfig::from_env()?;
        if cli.qsa_kv_host {
            rt_cfg.qsa_kv_host = true;
        }
        if cli.deterministic {
            rt_cfg.deterministic = true;
        }
        if cli.no_graphs {
            rt_cfg.use_cuda_graphs = false;
        }
        if let Some(mc) = cli.max_context {
            rt_cfg.max_context = Some(mc);
        }
        if let Some(kq) = cli.kv_quant {
            rt_cfg.kv_quant = kq;
        }
        if let Some(hc_q8) = cli.hc_q8 {
            rt_cfg.hc_q8 = hc_q8;
        }
        if let Some(kv_rot) = cli.kv_rot {
            rt_cfg.kv_rot = kv_rot;
        }
        if let Some(kv_grow) = cli.kv_grow {
            rt_cfg.kv_grow = kv_grow;
        }
        if let Some(pcie_auto) = cli.decode_pcie_auto {
            rt_cfg.decode_pcie_auto = pcie_auto;
        }
        if let Some(swaps) = cli.vcache_max_swaps {
            rt_cfg.vcache_max_swaps = swaps;
        }
        if let Some(ml) = cli.mtp_draft_len {
            rt_cfg.mtp_draft_len = ml;
        }
        if let Some(df_path) = &cli.dflash2 {
            rt_cfg.dflash2_path = Some(df_path.clone());
        }
        if let Some(df_k) = cli.dflash2_max_k {
            rt_cfg.dflash2_max_k = df_k;
        }
        rt_cfg.validate()?;

        let t_load = Instant::now();
        let mut rt = Qwen4Runtime::load_with_config(Path::new(gguf_path), cli.device_id, rt_cfg)?;
        let load_s = t_load.elapsed().as_secs_f64();
        let loaded_line = format!(
            "QWEN4_LOADED variant={:?} layers={} vocab={} max_ctx={} vram_mib={} full_resident={} vcache_slots={} ple={} mtp={} dflash2={} dflash2_max_k={} qsa_kv_host={} hc_q8={} kv_rot={} kv_grow={} pcie_auto={} swaps={} load_s={load_s:.2}",
            rt.variant,
            rt.cfg.n_layer,
            rt.vocab_size,
            rt.max_ctx,
            rt.vram_bytes() >> 20,
            rt.vcache.full_resident,
            rt.vcache.total_slots,
            rt.ple_table.is_some(),
            rt.cfg.has_mtp(),
            rt.has_dflash2(),
            rt.rt_cfg.dflash2_max_k,
            rt.rt_cfg.qsa_kv_host,
            rt.rt_cfg.hc_q8,
            rt.rt_cfg.kv_rot,
            rt.rt_cfg.kv_grow,
            rt.rt_cfg.decode_pcie_auto,
            rt.rt_cfg.vcache_max_swaps
        );
        if pure_json_stdout {
            eprintln!("{loaded_line}");
        } else {
            println!("{loaded_line}");
        }

        if let Some(ref_json) = &cli.ref_json {
            run_ref_json_parity(&mut rt, ref_json, cli.case_filter.as_deref())?;
        }
        if let Some((passage_path, out_bin_path)) = &cli.dump_logits_bin {
            run_dump_logits_bin(&mut rt, passage_path, out_bin_path, &cli)?;
        }
        if let Some((passage_path, ref_bin_path)) = &cli.eval_bf16_ref {
            run_eval_bf16_ref(&mut rt, passage_path, ref_bin_path, &cli)?;
        }
        if cli.check_determinism {
            run_check_determinism(&mut rt, &cli)?;
        }
        if let Some(n_bench) = cli.bench_decode {
            run_bench_decode(&mut rt, n_bench)?;
        }
    }

    Ok(())
}

fn main() -> ExitCode {
    match run_main() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("QWEN4_PARITY_ERROR: {e}");
            ExitCode::FAILURE
        }
    }
}
