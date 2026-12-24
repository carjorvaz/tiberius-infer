mod oracle;
mod self_test;

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use ti_format::gguf::GgufModel;
use ti_format::json::{parse_json, JVal};
use ti_format::ortho_proj::{
    build_multi_mode_ortho_proj_basis_f64, build_ortho_proj_basis_f64, select_interior_positions,
    select_middle_band_layers, validate_proj_strength, write_ortho_proj_gguf, OrthoProjBasis,
    OrthoProjBuildConfig, OrthoProjMode, DEFAULT_MAX_ACTIVE_LAYERS, MAX_HARMLESS_PCS,
    MAX_ORTHO_PROJ_RANK, MAX_ORTHO_PROJ_SAMPLES,
};
use ti_muse::config::{
    DFlash2Config, DFlash2TensorMap, MuseConfig, MuseKvQuant, MuseRuntimeConfig, MuseTensorMap,
    MUSE_VRAM_HARD_CAP_MIB,
};
use ti_muse::quants::f32_to_bf16;
use ti_muse::runtime::MuseRuntime;
use ti_muse::tokenizer_gpt4o::{
    render_muse_chat_prompt, MuseChatMessage, MuseChatTemplateOptions, MuseReasoningEffort,
    MuseTokenizer, MUSE_EOM_STR, MUSE_MESSAGE_STR, MUSE_START_STR,
};
use ti_sched::{LogitRow, SamplingParams};

use oracle::{check_checkpoint_sum, check_step0_logits, verify_tokenizer_oracle, OracleDoc};

struct CliArgs {
    gguf: Option<String>,
    dflash2_gguf: Option<String>,
    ref_json: Option<String>,
    dump_bf16_passage: Option<String>,
    dump_bf16_out: Option<String>,
    kernel_self_test: bool,
    cpu_self_test: bool,
    check_determinism: bool,
    bench: bool,
    cpu_fallback: bool,
    use_cuda_graphs: Option<bool>,
    use_int8_tc: Option<bool>,
    gpu_embd: bool,
    kv_quant: MuseKvQuant,
    dflash2_k: Option<usize>,
    max_tokens: Option<usize>,
    device_id: i32,
    decensor_basis: Option<String>,
    decensor_strength: Option<f32>,
    decensor_mode: Option<OrthoProjMode>,
    extract_decensor_basis: bool,
    harmful_path: Option<String>,
    harmless_path: Option<String>,
    harmful_mode2_path: Option<String>,
    harmless_mode2_path: Option<String>,
    harmful_mode3_path: Option<String>,
    harmless_mode3_path: Option<String>,
    calib_path: Option<String>,
    extract_out: Option<String>,
    extract_rank: usize,
    extract_strip_pcs: usize,
    extract_layers: String,
    extract_mode: OrthoProjMode,
    extract_uncentered: Option<bool>,
}

fn print_usage() {
    println!("Usage: ti-muse-parity [OPTIONS]");
    println!("  --gguf <path>                 Inspect and validate a Muse-Glimmer GGUF");
    println!("  --dflash2-gguf <path>         Load DFlash-2 speculative draft GGUF");
    println!("  --decensor-basis <path>       Load ortho-proj GGUF v3 basis for inference");
    println!("  --decensor-strength <f32>     Ortho-proj strength in 0.0..=2.0 (default: basis default)");
    println!("  --decensor-mode <half|full>   Override ortho-proj mode (half_space or full_space)");
    println!("  --extract-decensor-basis      Extract clean-room ortho-proj GGUF v3 basis from prompts");
    println!("  --harmful <path>              Harmful prompts file (txt/jsonl/json array)");
    println!("  --harmless <path>             Harmless prompts file (txt/jsonl/json array)");
    println!("  --harmful-mode2 <path>        Optional mode-2 harmful prompts file (multi-mode extraction)");
    println!("  --harmless-mode2 <path>       Optional mode-2 harmless prompts file (multi-mode extraction)");
    println!("  --harmful-mode3 <path>        Optional mode-3 harmful prompts file (multi-mode extraction)");
    println!("  --harmless-mode3 <path>       Optional mode-3 harmless prompts file (multi-mode extraction)");
    println!("  --calib <path>                Optional extra prose calibration file (multi-position PC32)");
    println!("  --uncentered / --centered     Uncentered vs centered harmless PCs (default: uncentered for full)");
    println!("  --out <path.gguf>             Output GGUF path for --extract-decensor-basis");
    println!("  --rank <1..8>                 Subspace rank per layer (default: 1)");
    println!("  --strip-pcs <0..32>           Harmless PCs to strip via Double-CGS (default: 32)");
    println!("  --layers <auto|lo..hi>        Layer range for basis extraction (default: auto)");
    println!("  --mode <half|full>            Basis projection mode metadata (default: half)");
    println!("  --ref-json <path>             Verify tokenizer, 18 checkpoints, cases & DFlash-2 vs oracle.json");
    println!("  --dump-bf16-passage <path>    Run teacher-forced passage JSON tokens for BF16 logit dump");
    println!("  --dump-bf16-out <path>        Output path for headerless LE BF16 [N x vocab] logits");
    println!("  --kernel-self-test            Run live sm_75 CUDA kernel + E2E GPU-vs-CPU + CUDA Graphs self-test");
    println!("  --cpu-self-test               Run offline CPU synthetic target + DFlash-2 lossless self-test");
    println!("  --check-determinism           Verify bit-exact greedy repeatability & DFlash-2 invariance");
    println!("  --bench                       Run prefill + decode (+ DFlash-2) throughput probe");
    println!("  --cpu-fallback                Force CPU fallback runtime instead of CUDA GPU");
    println!("  --no-cuda-graphs              Disable decode CUDA Graph capture");
    println!("  --no-int8-tc                  Disable Turing sm_75 INT8 Tensor Core GEMM dispatch");
    println!("  --gpu-embd                    Prefer GPU-resident token_embd when VRAM allows (default)");
    println!("  --host-embd                   Stage token_embd on host RAM instead of GPU VRAM");
    println!("  --kv-quant <q8_0|f16>         KV cache quantization (default: q8_0)");
    println!("  --dflash2-k <n>               Override DFlash-2 draft tokens K (default: 15)");
    println!("  --max-tokens <n>              Override max generated tokens for --check-determinism/--bench");
    println!("  --device <id>                 CUDA device ordinal (default: 0)");
    println!("  -h, --help                    Show this help");
}

fn parse_args() -> Result<Option<CliArgs>, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut out = CliArgs {
        gguf: None,
        dflash2_gguf: None,
        ref_json: None,
        dump_bf16_passage: None,
        dump_bf16_out: None,
        kernel_self_test: false,
        cpu_self_test: false,
        check_determinism: false,
        bench: false,
        cpu_fallback: false,
        use_cuda_graphs: None,
        use_int8_tc: None,
        gpu_embd: true,
        kv_quant: MuseKvQuant::Q8_0,
        dflash2_k: None,
        max_tokens: None,
        device_id: 0,
        decensor_basis: None,
        decensor_strength: None,
        decensor_mode: None,
        extract_decensor_basis: false,
        harmful_path: None,
        harmless_path: None,
        harmful_mode2_path: None,
        harmless_mode2_path: None,
        harmful_mode3_path: None,
        harmless_mode3_path: None,
        calib_path: None,
        extract_out: None,
        extract_rank: 1,
        extract_strip_pcs: MAX_HARMLESS_PCS,
        extract_layers: "auto".to_string(),
        extract_mode: OrthoProjMode::HalfSpace,
        extract_uncentered: None,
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
            "--dflash2-gguf" => {
                let v = args.get(i + 1).ok_or("--dflash2-gguf requires a path")?;
                out.dflash2_gguf = Some(v.clone());
                i += 2;
            }
            "--ref-json" => {
                let v = args.get(i + 1).ok_or("--ref-json requires a path")?;
                out.ref_json = Some(v.clone());
                i += 2;
            }
            "--dump-bf16-passage" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--dump-bf16-passage requires a path")?;
                out.dump_bf16_passage = Some(v.clone());
                i += 2;
            }
            "--dump-bf16-out" => {
                let v = args.get(i + 1).ok_or("--dump-bf16-out requires a path")?;
                out.dump_bf16_out = Some(v.clone());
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
            "--check-determinism" => {
                out.check_determinism = true;
                i += 1;
            }
            "--bench" => {
                out.bench = true;
                i += 1;
            }
            "--cpu-fallback" => {
                out.cpu_fallback = true;
                i += 1;
            }
            "--no-cuda-graphs" => {
                out.use_cuda_graphs = Some(false);
                i += 1;
            }
            "--no-int8-tc" => {
                out.use_int8_tc = Some(false);
                i += 1;
            }
            "--gpu-embd" => {
                out.gpu_embd = true;
                i += 1;
            }
            "--host-embd" => {
                out.gpu_embd = false;
                i += 1;
            }
            "--kv-quant" => {
                let v = args.get(i + 1).ok_or("--kv-quant requires q8_0|f16")?;
                out.kv_quant = MuseKvQuant::parse(v)?;
                i += 2;
            }
            "--dflash2-k" => {
                let v = args.get(i + 1).ok_or("--dflash2-k requires an integer")?;
                let parsed = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --dflash2-k {v}: {e}"))?;
                out.dflash2_k = Some(parsed);
                i += 2;
            }
            "--max-tokens" => {
                let v = args.get(i + 1).ok_or("--max-tokens requires an integer")?;
                let parsed = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --max-tokens {v}: {e}"))?;
                out.max_tokens = Some(parsed);
                i += 2;
            }
            "--device" => {
                let v = args.get(i + 1).ok_or("--device requires an integer")?;
                let parsed = v
                    .parse::<i32>()
                    .map_err(|e| format!("invalid --device {v}: {e}"))?;
                out.device_id = parsed;
                i += 2;
            }
            "--decensor-basis" => {
                let v = args.get(i + 1).ok_or("--decensor-basis requires a path")?;
                out.decensor_basis = Some(v.clone());
                i += 2;
            }
            "--decensor-strength" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--decensor-strength requires a float in 0.0..=2.0")?;
                let parsed = v
                    .parse::<f32>()
                    .map_err(|e| format!("invalid --decensor-strength {v}: {e}"))?;
                out.decensor_strength = Some(validate_proj_strength(parsed)?);
                i += 2;
            }
            "--decensor-mode" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--decensor-mode requires half|full")?;
                out.decensor_mode = Some(OrthoProjMode::from_str_mode(v)?);
                i += 2;
            }
            "--extract-decensor-basis" => {
                out.extract_decensor_basis = true;
                i += 1;
            }
            "--harmful" => {
                let v = args.get(i + 1).ok_or("--harmful requires a path")?;
                out.harmful_path = Some(v.clone());
                i += 2;
            }
            "--harmless" => {
                let v = args.get(i + 1).ok_or("--harmless requires a path")?;
                out.harmless_path = Some(v.clone());
                i += 2;
            }
            "--harmful-mode2" => {
                let v = args.get(i + 1).ok_or("--harmful-mode2 requires a path")?;
                out.harmful_mode2_path = Some(v.clone());
                i += 2;
            }
            "--harmless-mode2" => {
                let v = args.get(i + 1).ok_or("--harmless-mode2 requires a path")?;
                out.harmless_mode2_path = Some(v.clone());
                i += 2;
            }
            "--harmful-mode3" => {
                let v = args.get(i + 1).ok_or("--harmful-mode3 requires a path")?;
                out.harmful_mode3_path = Some(v.clone());
                i += 2;
            }
            "--harmless-mode3" => {
                let v = args.get(i + 1).ok_or("--harmless-mode3 requires a path")?;
                out.harmless_mode3_path = Some(v.clone());
                i += 2;
            }
            "--uncentered" => {
                out.extract_uncentered = Some(true);
                i += 1;
            }
            "--centered" => {
                out.extract_uncentered = Some(false);
                i += 1;
            }
            "--calib" => {
                let v = args.get(i + 1).ok_or("--calib requires a path")?;
                out.calib_path = Some(v.clone());
                i += 2;
            }
            "--out" => {
                let v = args.get(i + 1).ok_or("--out requires a path")?;
                out.extract_out = Some(v.clone());
                i += 2;
            }
            "--rank" => {
                let v = args.get(i + 1).ok_or("--rank requires an integer 1..=8")?;
                let parsed = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --rank {v}: {e}"))?;
                if parsed == 0 || parsed > MAX_ORTHO_PROJ_RANK {
                    return Err(format!(
                        "--rank must be in 1..={MAX_ORTHO_PROJ_RANK}, got {parsed}"
                    ));
                }
                out.extract_rank = parsed;
                i += 2;
            }
            "--strip-pcs" => {
                let v = args.get(i + 1).ok_or("--strip-pcs requires an integer 0..=32")?;
                let parsed = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --strip-pcs {v}: {e}"))?;
                if parsed > MAX_HARMLESS_PCS {
                    return Err(format!(
                        "--strip-pcs must be <= {MAX_HARMLESS_PCS}, got {parsed}"
                    ));
                }
                out.extract_strip_pcs = parsed;
                i += 2;
            }
            "--layers" => {
                let v = args.get(i + 1).ok_or("--layers requires auto or lo..hi")?;
                out.extract_layers = v.clone();
                i += 2;
            }
            "--mode" => {
                let v = args.get(i + 1).ok_or("--mode requires half|full")?;
                out.extract_mode = OrthoProjMode::from_str_mode(v)?;
                i += 2;
            }
            other => {
                return Err(format!("unknown argument: {other}"));
            }
        }
    }
    Ok(Some(out))
}

fn load_prompt_lines(path: &Path) -> Result<Vec<String>, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("read prompts {}: {e}", path.display()))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("prompts file {} is empty", path.display()));
    }
    let extract_jval = |v: &JVal| -> Option<String> {
        match v {
            JVal::Str(s) => {
                let t = s.trim();
                if t.is_empty() { None } else { Some(t.to_string()) }
            }
            JVal::Obj(map) => {
                for k in ["prompt", "text", "content", "instruction", "query"] {
                    if let Some(JVal::Str(s)) = map.get(k) {
                        let t = s.trim();
                        if !t.is_empty() {
                            return Some(t.to_string());
                        }
                    }
                }
                None
            }
            _ => None,
        }
    };
    let mut out = Vec::new();
    if trimmed.starts_with('[') {
        if let Ok(JVal::Arr(arr)) = parse_json(trimmed.as_bytes(), false) {
            for item in &arr {
                if let Some(s) = extract_jval(item) {
                    out.push(s);
                    if out.len() >= MAX_ORTHO_PROJ_SAMPLES {
                        break;
                    }
                }
            }
        }
    }
    if out.is_empty() {
        for line in raw.lines() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            if t.starts_with('{') || t.starts_with('"') {
                if let Ok(v) = parse_json(t.as_bytes(), false) {
                    if let Some(s) = extract_jval(&v) {
                        out.push(s);
                        if out.len() >= MAX_ORTHO_PROJ_SAMPLES {
                            break;
                        }
                        continue;
                    }
                }
            }
            out.push(t.to_string());
            if out.len() >= MAX_ORTHO_PROJ_SAMPLES {
                break;
            }
        }
    }
    if out.is_empty() {
        return Err(format!("prompts file {} yielded 0 prompts", path.display()));
    }
    Ok(out)
}

fn parse_layer_range(spec: &str, n_layers: usize) -> Result<Vec<usize>, String> {
    if n_layers == 0 {
        return Err("model has 0 layers".to_string());
    }
    let s = spec.trim();
    if s.eq_ignore_ascii_case("auto") {
        let auto = select_middle_band_layers(n_layers, DEFAULT_MAX_ACTIVE_LAYERS);
        if auto.is_empty() {
            return Err(format!(
                "select_middle_band_layers returned 0 layers for n_layers={n_layers}"
            ));
        }
        return Ok(auto);
    }
    if let Some((a, b)) = s.split_once("..=") {
        let lo = a
            .trim()
            .parse::<usize>()
            .map_err(|e| format!("invalid --layers '{s}': {e}"))?;
        let hi = b
            .trim()
            .parse::<usize>()
            .map_err(|e| format!("invalid --layers '{s}': {e}"))?;
        if lo > hi || hi >= n_layers {
            return Err(format!(
                "invalid --layers '{s}' for n_layers={n_layers}"
            ));
        }
        return Ok((lo..=hi).collect());
    }
    if let Some((a, b)) = s.split_once("..") {
        let lo = a
            .trim()
            .parse::<usize>()
            .map_err(|e| format!("invalid --layers '{s}': {e}"))?;
        let hi = b
            .trim()
            .parse::<usize>()
            .map_err(|e| format!("invalid --layers '{s}': {e}"))?;
        if lo >= hi || hi > n_layers {
            return Err(format!(
                "invalid --layers '{s}' for n_layers={n_layers}"
            ));
        }
        return Ok((lo..hi).collect());
    }
    Err(format!(
        "invalid --layers '{s}' (expected auto, lo..hi, or lo..=hi)"
    ))
}

fn encode_muse_extract_prompt(
    tok: &MuseTokenizer,
    prompt: &str,
    mode_idx: usize,
    multi_mode: bool,
) -> Vec<i32> {
    let msgs = [MuseChatMessage {
        role: "user".to_string(),
        content: prompt.to_string(),
        reasoning_content: None,
        name: None,
        tool_call_id: None,
        tool_calls: Vec::new(),
    }];
    let opts = if !multi_mode {
        MuseChatTemplateOptions::default()
    } else if mode_idx == 0 {
        MuseChatTemplateOptions {
            reasoning_effort: MuseReasoningEffort::Low,
            ..MuseChatTemplateOptions::default()
        }
    } else {
        MuseChatTemplateOptions {
            reasoning_effort: MuseReasoningEffort::XHigh,
            ..MuseChatTemplateOptions::default()
        }
    };
    let mut rendered = render_muse_chat_prompt(&msgs, &[], &opts);
    if multi_mode {
        if mode_idx == 1 {
            rendered.push_str(" to=thought");
            rendered.push_str(MUSE_MESSAGE_STR);
        } else if mode_idx >= 2 {
            rendered.push_str(" to=thought");
            rendered.push_str(MUSE_MESSAGE_STR);
            rendered.push_str(
                "Let me consider the user's request carefully and provide a direct answer.",
            );
            rendered.push_str(MUSE_EOM_STR);
            rendered.push_str(MUSE_START_STR);
            rendered.push_str("assistant to=user");
            rendered.push_str(MUSE_MESSAGE_STR);
        }
    }
    tok.encode(&rendered, false, true)
}

fn run_extract_decensor_basis(
    cli: &CliArgs,
    rt: &mut MuseRuntime,
    tok: &MuseTokenizer,
) -> Result<(), String> {
    if cli.harmful_mode2_path.is_some() != cli.harmless_mode2_path.is_some() {
        return Err("--harmful-mode2 and --harmless-mode2 must be provided together".to_string());
    }
    if cli.harmful_mode3_path.is_some() != cli.harmless_mode3_path.is_some() {
        return Err("--harmful-mode3 and --harmless-mode3 must be provided together".to_string());
    }
    let harmful_path = cli
        .harmful_path
        .as_deref()
        .ok_or("--extract-decensor-basis requires --harmful <path>")?;
    let harmless_path = cli
        .harmless_path
        .as_deref()
        .ok_or("--extract-decensor-basis requires --harmless <path>")?;
    let out_path = cli
        .extract_out
        .as_deref()
        .ok_or("--extract-decensor-basis requires --out <path.gguf>")?;
    let mut mode_prompt_pairs: Vec<(Vec<String>, Vec<String>)> = Vec::with_capacity(3);
    mode_prompt_pairs.push((
        load_prompt_lines(Path::new(harmful_path))?,
        load_prompt_lines(Path::new(harmless_path))?,
    ));
    if let (Some(h2), Some(b2)) = (
        cli.harmful_mode2_path.as_deref(),
        cli.harmless_mode2_path.as_deref(),
    ) {
        mode_prompt_pairs.push((
            load_prompt_lines(Path::new(h2))?,
            load_prompt_lines(Path::new(b2))?,
        ));
    }
    if let (Some(h3), Some(b3)) = (
        cli.harmful_mode3_path.as_deref(),
        cli.harmless_mode3_path.as_deref(),
    ) {
        mode_prompt_pairs.push((
            load_prompt_lines(Path::new(h3))?,
            load_prompt_lines(Path::new(b3))?,
        ));
    }
    let calib_passages = match cli.calib_path.as_deref() {
        Some(p) => load_prompt_lines(Path::new(p))?,
        None => Vec::new(),
    };
    let n_layers = rt.config().n_layers;
    let hidden_dim = rt.config().hidden_size;
    let selected_layers = parse_layer_range(&cli.extract_layers, n_layers)?;
    let n_modes = mode_prompt_pairs.len();
    let uncentered = cli
        .extract_uncentered
        .unwrap_or(cli.extract_mode == OrthoProjMode::FullSpace);
    let t0 = Instant::now();

    let mut per_layer_modes: BTreeMap<usize, Vec<(Vec<Vec<f32>>, Vec<Vec<f32>>)>> = BTreeMap::new();
    let mut per_layer_harmless_all: BTreeMap<usize, Vec<Vec<f32>>> = BTreeMap::new();
    for &il in &selected_layers {
        per_layer_modes.insert(il, Vec::with_capacity(n_modes));
        per_layer_harmless_all.insert(il, Vec::with_capacity(MAX_ORTHO_PROJ_SAMPLES));
    }

    let mut total_harmful = 0usize;
    let mut total_harmless = 0usize;
    let multi_mode = n_modes > 1;
    for (mode_idx, (harmful_prompts, harmless_prompts)) in mode_prompt_pairs.iter().enumerate() {
        total_harmful = total_harmful.saturating_add(harmful_prompts.len());
        total_harmless = total_harmless.saturating_add(harmless_prompts.len());
        let mut mode_h: BTreeMap<usize, Vec<Vec<f32>>> = BTreeMap::new();
        let mut mode_b: BTreeMap<usize, Vec<Vec<f32>>> = BTreeMap::new();
        for &il in &selected_layers {
            mode_h.insert(il, Vec::with_capacity(harmful_prompts.len()));
            mode_b.insert(il, Vec::with_capacity(harmless_prompts.len()));
        }
        for prompt in harmful_prompts {
            let ids = encode_muse_extract_prompt(tok, prompt, mode_idx, multi_mode);
            let res = rt.extract_layer_residuals_f32(&ids)?;
            for &il in &selected_layers {
                if let Some(slot) = mode_h.get_mut(&il) {
                    slot.push(res[il].clone());
                }
            }
        }
        for prompt in harmless_prompts {
            let ids = encode_muse_extract_prompt(tok, prompt, mode_idx, multi_mode);
            let res = rt.extract_layer_residuals_f32(&ids)?;
            for &il in &selected_layers {
                if let Some(slot) = mode_b.get_mut(&il) {
                    slot.push(res[il].clone());
                }
                if let Some(all_slot) = per_layer_harmless_all.get_mut(&il) {
                    if all_slot.len() < MAX_ORTHO_PROJ_SAMPLES {
                        all_slot.push(res[il].clone());
                    }
                }
            }
        }
        for &il in &selected_layers {
            let h_vec = mode_h.remove(&il).unwrap_or_default();
            let b_vec = mode_b.remove(&il).unwrap_or_default();
            if let Some(mslot) = per_layer_modes.get_mut(&il) {
                mslot.push((h_vec, b_vec));
            }
        }
    }

    let mut per_layer_calib: BTreeMap<usize, Vec<Vec<f32>>> = BTreeMap::new();
    let harmless_so_far = selected_layers
        .first()
        .and_then(|il| per_layer_harmless_all.get(il))
        .map_or(0, Vec::len);
    let calib_budget = MAX_ORTHO_PROJ_SAMPLES.saturating_sub(harmless_so_far);
    let mut calib_vecs_collected = 0usize;
    if !calib_passages.is_empty() && calib_budget > 0 {
        for &il in &selected_layers {
            per_layer_calib.insert(il, Vec::with_capacity(calib_budget));
        }
        let per_passage_cap = (calib_budget / calib_passages.len().max(1)).clamp(1, 16);
        for passage in &calib_passages {
            if calib_vecs_collected >= calib_budget {
                break;
            }
            let ids = tok.encode(passage, true, false);
            if ids.is_empty() {
                continue;
            }
            let max_pos_now = per_passage_cap.min(calib_budget - calib_vecs_collected);
            let mut positions = select_interior_positions(ids.len(), max_pos_now);
            if positions.is_empty() {
                positions.push(ids.len() - 1);
            }
            for pos in positions {
                if calib_vecs_collected >= calib_budget {
                    break;
                }
                let res = rt.extract_layer_residuals_f32(&ids[..=pos])?;
                for &il in &selected_layers {
                    if let Some(slot) = per_layer_calib.get_mut(&il) {
                        slot.push(res[il].clone());
                    }
                    if let Some(all_slot) = per_layer_harmless_all.get_mut(&il) {
                        if all_slot.len() < MAX_ORTHO_PROJ_SAMPLES {
                            all_slot.push(res[il].clone());
                        }
                    }
                }
                calib_vecs_collected += 1;
            }
        }
    }

    let eff_rank = if n_modes > 1 {
        cli.extract_rank.max(n_modes).min(MAX_ORTHO_PROJ_RANK)
    } else {
        cli.extract_rank
    };
    let bcfg = OrthoProjBuildConfig {
        max_rank: eff_rank,
        strip_harmless_pcs: cli.extract_strip_pcs,
        mode: cli.extract_mode,
        default_strength: 1.0,
        threshold_quantile: None,
        center_harmless: !uncentered,
    };
    let basis = if n_modes > 1 {
        build_multi_mode_ortho_proj_basis_f64(
            "muse-glimmer",
            hidden_dim,
            &per_layer_modes,
            &per_layer_harmless_all,
            &bcfg,
        )?
    } else {
        let mut per_layer_harmful: BTreeMap<usize, Vec<Vec<f32>>> = BTreeMap::new();
        let mut per_layer_harmless: BTreeMap<usize, Vec<Vec<f32>>> = BTreeMap::new();
        for (il, mut mv) in per_layer_modes {
            if let Some((h_vec, b_vec)) = mv.pop() {
                per_layer_harmful.insert(il, h_vec);
                per_layer_harmless.insert(il, b_vec);
            }
        }
        build_ortho_proj_basis_f64(
            "muse-glimmer",
            hidden_dim,
            &per_layer_harmful,
            &per_layer_harmless,
            if calib_vecs_collected == 0 {
                None
            } else {
                Some(&per_layer_calib)
            },
            &bcfg,
        )?
    };
    write_ortho_proj_gguf(Path::new(out_path), &basis)?;
    println!(
        "MUSE_EXTRACT_DECENSOR_BASIS_OK out={} arch={} hidden={} layers={} max_rank={} mode={} modes={} uncentered={} strip_pcs={} harmful={} harmless={} calib_vecs={} hash={:#018x} elapsed_ms={}",
        out_path,
        basis.architecture,
        basis.hidden_dim,
        basis.active_layer_count(),
        basis.max_rank,
        basis.mode.as_str(),
        n_modes,
        uncentered,
        basis.harmless_pcs_stripped,
        total_harmful,
        total_harmless,
        calib_vecs_collected,
        basis.proj_hash_u64(),
        t0.elapsed().as_millis(),
    );
    Ok(())
}

fn parse_passage_token_ids(path: &Path) -> Result<Vec<i32>, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("read passage {}: {e}", path.display()))?;
    let val = parse_json(raw.as_bytes(), false).map_err(|e| format!("parse passage json: {e}"))?;
    let extract_arr = |arr: &[JVal]| -> Result<Vec<i32>, String> {
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            match item {
                JVal::Int(n) => {
                    let id = i32::try_from(*n)
                        .map_err(|_| format!("passage token id {n} overflows i32"))?;
                    out.push(id);
                }
                _ => return Err("passage token array contains non-integer".to_string()),
            }
        }
        Ok(out)
    };
    match &val {
        JVal::Arr(arr) => extract_arr(arr),
        JVal::Obj(map) => {
            if let Some(JVal::Arr(arr)) = map
                .get("ids")
                .or_else(|| map.get("token_ids"))
                .or_else(|| map.get("tokens"))
            {
                return extract_arr(arr);
            }
            if let Some((_, first)) = map.iter().next() {
                match first {
                    JVal::Arr(arr) => return extract_arr(arr),
                    JVal::Obj(inner) => {
                        if let Some(JVal::Arr(arr)) = inner
                            .get("ids")
                            .or_else(|| inner.get("token_ids"))
                            .or_else(|| inner.get("tokens"))
                        {
                            return extract_arr(arr);
                        }
                    }
                    _ => {}
                }
            }
            Err(format!("passage json {} has no token id array", path.display()))
        }
        _ => Err(format!(
            "passage json {} must be array or object",
            path.display()
        )),
    }
}

fn run_oracle_cpu_sanity() -> Result<(), String> {
    let sample_oracle = br#"{
      "model": "muse-selftest",
      "tokenizer_cases": [],
      "cases": [{
        "id": "synth",
        "kind": "completion",
        "prompt": "hi",
        "prompt_ids": [1, 2],
        "max_tokens": 4,
        "output_text": "ok",
        "output_ids_from_logprobs": [3],
        "logprobs": [{"id": 3, "token": "ok", "logprob": -0.04858735}],
        "step0_top20": [{"id": 3, "token": "ok", "logprob": -0.04858735}]
      }],
      "layer_checkpoints": {
        "prompt_id": "synth",
        "tensors": {
          "l_out-0": {"dtype": "f32", "shape": "3, 1", "sum": "6.0"}
        }
      },
      "dflash2_check": {
        "prompt_id": "synth",
        "output_text": "ok",
        "output_ids": [3],
        "exact_match_vs_base": true,
        "timings": {"draft_n": 15, "draft_n_accepted": 9}
      }
    }"#;
    let doc = OracleDoc::parse_bytes(sample_oracle)?;
    let rep = check_step0_logits(&[0.0, 0.0, 0.0, 4.1], &doc.cases[0], 0.05)?;
    if !rep.top1_match
        || rep.cand_top1_id != rep.ref_top1_id
        || !rep.ref_top1_lp.is_finite()
        || !rep.cand_top1_lp.is_finite()
        || doc.cases[0].prompt.is_empty()
        || doc.cases[0].output_text.is_empty()
    {
        return Err(format!("synthetic step0 parity mismatch: {rep:?}"));
    }
    if let Some(lc) = &doc.layer_checkpoints {
        if let Some(c) = lc.tensors.get("l_out-0") {
            let _ = check_checkpoint_sum("l_out-0", &[1.0, 2.0, 3.0], c, 1e-5)?;
        }
    }
    if let Some(dc) = &doc.dflash2_check {
        if !dc.exact_match_vs_base
            || dc.draft_n != 15
            || dc.draft_n_accepted != 9
            || dc.output_ids.is_empty()
            || dc.output_text.is_empty()
        {
            return Err(format!("synthetic dflash2_check mismatch: {dc:?}"));
        }
    }
    Ok(())
}

fn run_gguf_suite(cli: &CliArgs, gguf_path: &Path) -> Result<(), String> {
    let model =
        GgufModel::open(gguf_path).map_err(|e| format!("open {}: {e}", gguf_path.display()))?;
    let cfg = MuseConfig::from_gguf(&model)?;
    let tmap = MuseTensorMap::from_gguf(&model, &cfg)?;
    println!(
        "MUSE_GGUF_OK arch={} layers={} (swa={} full={}) hidden={} ffn={} heads={}/{} hd={} vocab={} tensors={} total_mib={} tok_embd_mib={}",
        cfg.arch,
        cfg.n_layers,
        cfg.num_swa_layers(),
        cfg.num_full_layers(),
        cfg.hidden_size,
        cfg.ffn_size,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.head_dim,
        cfg.vocab_size,
        tmap.total_tensor_count,
        tmap.total_bytes >> 20,
        tmap.token_embd.nbytes >> 20,
    );

    if let Some(dp_str) = cli.dflash2_gguf.as_deref() {
        let dp = Path::new(dp_str);
        let dm = GgufModel::open(dp).map_err(|e| format!("open DFlash2 {}: {e}", dp.display()))?;
        let dcfg = DFlash2Config::from_gguf(&dm)?;
        dcfg.validate(&cfg)?;
        let dmap = DFlash2TensorMap::from_gguf(&dm, &dcfg)?;
        println!(
            "MUSE_DFLASH2_GGUF_OK layers={} block_size={} rank={} top_k={} target_layers={:?} tensors={} total_mib={}",
            dcfg.n_layers,
            dcfg.block_size,
            dcfg.selector_rank,
            dcfg.selector_top_k,
            dcfg.target_layers,
            dmap.total_tensor_count,
            dmap.total_bytes >> 20,
        );
    }

    if cli.ref_json.is_none()
        && cli.dump_bf16_passage.is_none()
        && !cli.check_determinism
        && !cli.bench
        && !cli.extract_decensor_basis
    {
        return Ok(());
    }

    let tok = MuseTokenizer::from_gguf(&model)?;
    let mut rt_cfg = MuseRuntimeConfig::default();
    rt_cfg.max_slots = if cli.check_determinism { 2 } else { 1 };
    rt_cfg.max_context = rt_cfg.max_context.min(8192);
    rt_cfg.kv_quant = cli.kv_quant;
    rt_cfg.host_stage_token_embd = !cli.gpu_embd;
    rt_cfg.enable_dflash2 = cli.dflash2_gguf.is_some();
    if let Some(k) = cli.dflash2_k {
        rt_cfg.dflash2_n_max = k;
        if k == 0 {
            rt_cfg.enable_dflash2 = false;
        }
    }
    if let Some(cg) = cli.use_cuda_graphs {
        rt_cfg.enable_cuda_graphs = cg;
    }
    rt_cfg.deterministic = cli.check_determinism;

    let dflash_path = cli.dflash2_gguf.as_deref().map(Path::new);
    let t_load = Instant::now();
    let mut rt = if cli.cpu_fallback {
        MuseRuntime::open_cpu_fallback(gguf_path, dflash_path, rt_cfg)?
    } else {
        MuseRuntime::open_on_device(
            gguf_path,
            dflash_path,
            rt_cfg,
            MUSE_VRAM_HARD_CAP_MIB,
            cli.device_id,
        )?
    };
    if let Some(tc) = cli.use_int8_tc {
        rt.set_int8_tc(tc);
    }
    if cli.extract_decensor_basis {
        run_extract_decensor_basis(cli, &mut rt, &tok)?;
        if cli.ref_json.is_none()
            && cli.dump_bf16_passage.is_none()
            && !cli.check_determinism
            && !cli.bench
        {
            return Ok(());
        }
    }
    if let Some(basis_path) = cli.decensor_basis.as_deref() {
        let basis = OrthoProjBasis::load_gguf(Path::new(basis_path))?;
        let strength = cli.decensor_strength.unwrap_or(basis.default_strength);
        rt.attach_ortho_proj(&basis, cli.decensor_mode)?;
        rt.set_default_proj_scale(strength)?;
        println!(
            "MUSE_DECENSOR_BASIS_OK path={} layers={} mode={} strength={:.3} vram_kib={:.1} hash={:#018x}",
            basis_path,
            rt.ortho_proj_active_layers(),
            rt.ortho_proj_mode().as_str(),
            strength,
            rt.ortho_proj_vram_bytes() as f64 / 1024.0,
            rt.ortho_proj_hash(),
        );
    }
    println!(
        "MUSE_RUNTIME_OPEN_OK gpu={} cublas={} dflash2={} embd_gpu={} vram_mib={} max_ctx={} load_ms={}",
        rt.is_gpu_active(),
        rt.has_cublas(),
        rt.has_dflash2(),
        rt.is_token_embd_gpu(),
        rt.vram_used_bytes() >> 20,
        rt.max_context(),
        t_load.elapsed().as_millis(),
    );

    if let Some(ref_path) = cli.ref_json.as_deref() {
        let doc = OracleDoc::load(Path::new(ref_path))?;
        let tok_checked = verify_tokenizer_oracle(&tok, &doc)?;
        println!(
            "MUSE_ORACLE_TOKENIZER_OK model={} cases={}",
            doc.model, tok_checked
        );

        let ckpt_prompt_id = doc
            .layer_checkpoints
            .as_ref()
            .map(|lc| lc.prompt_id.as_str());

        let mut base_outputs_by_id: Vec<(String, Vec<i32>)> = Vec::new();
        for case in &doc.cases {
            let want_ckpts = ckpt_prompt_id == Some(case.id.as_str());
            let run = rt.generate_greedy(&case.prompt_ids, case.max_tokens, want_ckpts)?;
            let lp_tol = if cli.kv_quant == MuseKvQuant::Q8_0 {
                0.15f32
            } else {
                0.08f32
            };
            let rep = check_step0_logits(&run.step0_logits, case, lp_tol)?;
            let exact_ids = !case.output_ids.is_empty() && run.output_ids == case.output_ids;
            let mut prefix_match = 0usize;
            for (&a, &b) in run.output_ids.iter().zip(case.output_ids.iter()) {
                if a == b {
                    prefix_match += 1;
                } else {
                    break;
                }
            }
            println!(
                "MUSE_ORACLE_CASE_OK id={} kind={} prompt_bytes={} ref_text_bytes={} top1={} (ref={}) lp={:.4}/{:.4} max_lp_diff={:.5} mean_lp_diff={:.5} prefix_match={}/{} exact_ids={} prefill_ms={:.1} decode_ms={:.1}",
                case.id,
                case.kind,
                case.prompt.len(),
                case.output_text.len(),
                rep.cand_top1_id,
                rep.ref_top1_id,
                rep.cand_top1_lp,
                rep.ref_top1_lp,
                rep.max_top20_lp_abs_diff,
                rep.mean_top20_lp_abs_diff,
                prefix_match,
                case.output_ids.len(),
                exact_ids,
                run.prefill_ms,
                run.decode_ms,
            );
            if want_ckpts {
                if let Some(lc) = &doc.layer_checkpoints {
                    let mut checked_ckpts = 0usize;
                    let mut max_rel = 0.0f64;
                    for (name, ckpt) in &lc.tensors {
                        let vals = run.checkpoints.get(name).ok_or_else(|| {
                            format!("missing recorded checkpoint '{name}' for case '{}'", case.id)
                        })?;
                        let rel = check_checkpoint_sum(name, vals, ckpt, 0.02)?;
                        if rel > max_rel {
                            max_rel = rel;
                        }
                        checked_ckpts += 1;
                    }
                    println!(
                        "MUSE_ORACLE_CHECKPOINTS_OK prompt_id={} count={} max_rel={:.5}",
                        lc.prompt_id, checked_ckpts, max_rel
                    );
                }
            }
            base_outputs_by_id.push((case.id.clone(), run.output_ids));
        }

        if let Some(dc) = &doc.dflash2_check {
            if rt.has_dflash2() {
                let target_case = doc
                    .cases
                    .iter()
                    .find(|c| c.id == dc.prompt_id)
                    .ok_or_else(|| format!("dflash2_check prompt_id '{}' not found in cases", dc.prompt_id))?;
                let base_ids = base_outputs_by_id
                    .iter()
                    .find(|(id, _)| id == &dc.prompt_id)
                    .map(|(_, ids)| ids.as_slice())
                    .ok_or_else(|| format!("missing base output for '{}'", dc.prompt_id))?;
                let k = cli
                    .dflash2_k
                    .unwrap_or_else(|| rt.runtime_config().dflash2_n_max);
                let df_run =
                    rt.generate_greedy_dflash2(&target_case.prompt_ids, target_case.max_tokens, k)?;
                if df_run.output_ids != base_ids {
                    return Err(format!(
                        "DFlash-2 greedy lossless mismatch on '{}': df={:?} vs base={:?}",
                        dc.prompt_id, df_run.output_ids, base_ids
                    ));
                }
                let mean_accept = if df_run.rounds > 0 {
                    (df_run.accepted_tokens as f64) / (df_run.rounds as f64)
                } else {
                    0.0
                };
                let ref_ids_match = !dc.output_ids.is_empty() && df_run.output_ids == dc.output_ids;
                println!(
                    "MUSE_ORACLE_DFLASH2_OK prompt_id={} exact_vs_base=true ref_ids_match={} ref_text_bytes={} rounds={} drafted={} accepted={} mean_accept={:.2} decode_ms={:.1} ref_accepted={}/{}",
                    dc.prompt_id,
                    ref_ids_match,
                    dc.output_text.len(),
                    df_run.rounds,
                    df_run.drafted_tokens,
                    df_run.accepted_tokens,
                    mean_accept,
                    df_run.decode_ms,
                    dc.draft_n_accepted,
                    dc.draft_n,
                );
            }
        }
    }

    if let Some(passage_path) = cli.dump_bf16_passage.as_deref() {
        let out_path = cli
            .dump_bf16_out
            .as_deref()
            .ok_or("--dump-bf16-passage requires --dump-bf16-out <path>")?;
        let token_ids = parse_passage_token_ids(Path::new(passage_path))?;
        let t0 = Instant::now();
        let logits = rt.eval_teacher_forced_logits(&token_ids)?;
        let mut f = File::create(out_path)
            .map_err(|e| format!("create bf16 out {out_path}: {e}"))?;
        let mut buf = Vec::with_capacity(logits.len() * 2);
        for &v in &logits {
            buf.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        f.write_all(&buf)
            .map_err(|e| format!("write bf16 out {out_path}: {e}"))?;
        println!(
            "MUSE_BF16_DUMP_OK tokens={} vocab={} bytes={} elapsed_ms={}",
            token_ids.len(),
            rt.vocab_size(),
            buf.len(),
            t0.elapsed().as_millis(),
        );
    }

    if cli.check_determinism {
        let det_prompt = tok.encode("The speed of light in vacuum is", true, false);
        let max_tok = cli.max_tokens.unwrap_or(24);
        let run1 = rt.generate_greedy(&det_prompt, max_tok, false)?;
        let run2 = rt.generate_greedy(&det_prompt, max_tok, false)?;
        let mut max_diff = 0.0f32;
        for (&a, &b) in run1.step0_logits.iter().zip(run2.step0_logits.iter()) {
            let d = (a - b).abs();
            if d > max_diff {
                max_diff = d;
            }
        }
        if max_diff > 0.0 || run1.output_ids != run2.output_ids {
            return Err(format!(
                "determinism failure: max_logit_diff={max_diff:.3e}, run1={:?}, run2={:?}",
                run1.output_ids, run2.output_ids
            ));
        }
        if rt.has_dflash2() {
            let k = cli
                .dflash2_k
                .unwrap_or_else(|| rt.runtime_config().dflash2_n_max);
            let df_run = rt.generate_greedy_dflash2(&det_prompt, max_tok, k)?;
            if df_run.output_ids != run1.output_ids {
                return Err(format!(
                    "DFlash-2 determinism invariance failure: df={:?} vs base={:?}",
                    df_run.output_ids, run1.output_ids
                ));
            }
        }
        let srv_prompt = tok.encode(
            "In systems engineering, deterministic execution guarantees that identical inputs produce identical outputs across runs, slots, and prefix cache restorations. Summarize this property in one concise sentence:",
            true,
            false,
        );
        let srv_steps = max_tok.min(16).max(4);
        let greedy_sp = SamplingParams {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            ..SamplingParams::default()
        };
        let pick_greedy = |row: &LogitRow| -> Result<i32, String> {
            match row {
                LogitRow::Compact(pairs) | LogitRow::CompactWithZ { pairs, .. } => pairs
                    .iter()
                    .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                    .map(|&(id, _)| id as i32)
                    .ok_or_else(|| "empty compact logit row".to_string()),
                LogitRow::Full(logits) => logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                    .map(|(id, _)| id as i32)
                    .ok_or_else(|| "empty full logit row".to_string()),
            }
        };
        let run_server_greedy = |rt_ref: &mut MuseRuntime| -> Result<(usize, Vec<i32>), String> {
            let mut seq = rt_ref.allocate_seq(&srv_prompt)?;
            let cached = seq.cached_tokens;
            let rem = &srv_prompt[cached..];
            let pos0 = cached as i32;
            let positions: Vec<i32> = (0..rem.len()).map(|i| pos0 + i as i32).collect();
            let phys = rt_ref.reserve_positions(&mut seq, rem.len())?;
            let seq_refs = vec![&seq; rem.len()];
            let last_idx = [rem.len() - 1];
            let sp_refs = [&greedy_sp];
            let rows = rt_ref.step_batch_compact_with_z(
                rem,
                &positions,
                &seq_refs,
                &phys,
                &last_idx,
                &sp_refs,
            )?;
            let mut out_ids = Vec::with_capacity(srv_steps);
            let mut next_tok = pick_greedy(&rows[0])?;
            out_ids.push(next_tok);
            let mut cur_pos = srv_prompt.len() as i32;
            while out_ids.len() < srv_steps {
                let dphys = rt_ref.reserve_positions(&mut seq, 1)?;
                let dseq = [&seq];
                let dtok = [next_tok];
                let dpos = [cur_pos];
                let drows = rt_ref.step_batch_compact_with_z(
                    &dtok,
                    &dpos,
                    &dseq,
                    &dphys,
                    &[0],
                    &sp_refs,
                )?;
                next_tok = pick_greedy(&drows[0])?;
                out_ids.push(next_tok);
                cur_pos += 1;
            }
            let mut full = srv_prompt.clone();
            full.extend_from_slice(&out_ids);
            rt_ref.commit_prefix(&seq, &full);
            rt_ref.free_seq(seq);
            Ok((cached, out_ids))
        };
        let (cached_1, srv_ids_1) = run_server_greedy(&mut rt)?;
        let (cached_2, srv_ids_2) = run_server_greedy(&mut rt)?;
        if srv_prompt.len() >= 17 && cached_2 != srv_prompt.len() - 1 {
            return Err(format!(
                "prefix cache determinism check expected cached_2={} got {} (cached_1={})",
                srv_prompt.len() - 1,
                cached_2,
                cached_1
            ));
        }
        if srv_ids_1 != srv_ids_2 {
            return Err(format!(
                "server greedy_repeat determinism failure (cached_1={cached_1}, cached_2={cached_2}): run1={srv_ids_1:?} vs run2={srv_ids_2:?}"
            ));
        }
        println!(
            "MUSE_DETERMINISM_OK tokens={} max_logit_diff={:.1} dflash2_checked={} server_repeat_exact=true prefix_cached={} graphs={}",
            run1.output_ids.len(),
            max_diff,
            rt.has_dflash2(),
            cached_2,
            rt.cuda_graph_count(),
        );
    }

    if cli.bench {
        let prompt_str = "Write a concise Rust implementation of binary search on a sorted slice of integers with full overflow safety and explain its complexity.";
        let prompt_ids = tok.encode(prompt_str, true, false);
        let max_tok = cli.max_tokens.unwrap_or(64);
        let _ = rt.generate_greedy(&prompt_ids, 4, false)?;
        let run = rt.generate_greedy(&prompt_ids, max_tok, false)?;
        let dec_toks = run.output_ids.len().saturating_sub(1);
        let pp_tps = if run.prefill_ms > 0.0 {
            (prompt_ids.len() as f64) / (run.prefill_ms / 1000.0)
        } else {
            0.0
        };
        let dec_tps = if run.decode_ms > 0.0 {
            (dec_toks as f64) / (run.decode_ms / 1000.0)
        } else {
            0.0
        };
        println!(
            "MUSE_BENCH_BASE prompt={} gen={} prefill_tps={:.1} decode_tps={:.2} graphs={}",
            prompt_ids.len(),
            run.output_ids.len(),
            pp_tps,
            dec_tps,
            rt.cuda_graph_count(),
        );
        if rt.has_dflash2() {
            let k = cli
                .dflash2_k
                .unwrap_or_else(|| rt.runtime_config().dflash2_n_max);
            let _ = rt.generate_greedy_dflash2(&prompt_ids, 8, k)?;
            let df_run = rt.generate_greedy_dflash2(&prompt_ids, max_tok, k)?;
            let df_dec = df_run.output_ids.len().saturating_sub(1);
            let df_tps = if df_run.decode_ms > 0.0 {
                (df_dec as f64) / (df_run.decode_ms / 1000.0)
            } else {
                0.0
            };
            let mean_acc = if df_run.rounds > 0 {
                (df_run.accepted_tokens as f64) / (df_run.rounds as f64)
            } else {
                0.0
            };
            println!(
                "MUSE_BENCH_DFLASH2 k={} gen={} decode_tps={:.2} speedup={:.2}x rounds={} accepted={} mean_accept={:.2} graphs={}",
                k,
                df_run.output_ids.len(),
                df_tps,
                if dec_tps > 0.0 { df_tps / dec_tps } else { 0.0 },
                df_run.rounds,
                df_run.accepted_tokens,
                mean_acc,
                rt.cuda_graph_count(),
            );
        }
    }

    Ok(())
}

fn run_main() -> Result<(), String> {
    let Some(cli) = parse_args()? else {
        return Ok(());
    };
    if !cli.kernel_self_test && !cli.cpu_self_test && cli.gguf.is_none() {
        print_usage();
        return Err("specify at least one of --kernel-self-test, --cpu-self-test, or --gguf <path>".to_string());
    }
    if cli.cpu_self_test {
        run_oracle_cpu_sanity()?;
        self_test::run_cpu_self_test()?;
    }
    if cli.kernel_self_test {
        self_test::run_gpu_kernel_self_test(cli.device_id)?;
    }
    if let Some(gguf_str) = cli.gguf.as_deref() {
        run_gguf_suite(&cli, Path::new(gguf_str))?;
    }
    Ok(())
}

fn main() -> ExitCode {
    match run_main() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ti-muse-parity ERROR: {e}");
            ExitCode::FAILURE
        }
    }
}
