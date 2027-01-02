mod calibrate;
mod lptune;
mod oracle;
mod self_test;

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use ti_format::gguf::GgufModel;
use ti_format::json::{parse_json, JVal};
use ti_format::ortho_proj::{
    build_multi_mode_ortho_proj_basis_f64, build_ortho_proj_basis_f64, select_interior_positions,
    select_middle_band_layers, validate_engram_alpha, validate_engram_tau, validate_proj_strength,
    write_ortho_proj_gguf, OrthoProjBasis, OrthoProjBuildConfig, OrthoProjMode,
    DEFAULT_MAX_ACTIVE_LAYERS, MAX_HARMLESS_PCS, MAX_ORTHO_PROJ_RANK, MAX_ORTHO_PROJ_SAMPLES,
};
use ti_format::router_steer::validate_steer_strength;
use ti_kv::{KvDtype, PagedKvPool};
use ti_moe::dax_throttle::DaxThrottleConfig;
use ti_moe::suffix::SuffixDraftConfig;
use ti_moe::vcache_policy::VcachePolicyConfig;
use ti_nemochonk::config::{
    parse_nemochonk_shortlist_text, plan_nemochonk_memory_budget, NemoChonkBudgetInput,
    NemoChonkCachePriorMode, NemoChonkConfig, NemoChonkEngramConfig, NemoChonkKvQuant,
    NemoChonkRuntimeConfig, NemoChonkTensorMap, NemoChonkTierTopology, NemoChonkTrunkQuant,
    NEMOCHONK_DEFAULT_CUDA_OVERHEAD_MIB, NEMOCHONK_FLASH_OPTANE_MAX_MB_S,
    NEMOCHONK_SYS_RAM_HARD_CAP_MIB, NEMOCHONK_VRAM_HARD_CAP_MIB, NEMOCHONK_WIDE_STREAMS,
    NEMOCHONK_ZONE_A_CAP_MIB,
};
use ti_nemochonk::mtp::{
    AdaptiveMtpConfig, AdaptiveMtpMode, NemoChonkAdaptiveMtpGate, NemoChonkMtpController,
};
use ti_nemochonk::quants::f32_to_bf16;
use ti_nemochonk::runtime::NemoChonkRuntime;
use ti_nemochonk::tokenizer_tekken::{
    parse_nemochonk_completion, split_tekken_num3, TekkenChatMessage, TekkenModelSettings,
    TekkenReasoningEffort, TekkenTokenizer, TekkenToolSpec,
};
use ti_nemochonk::vcache::NemoChonkVcache;

use oracle::{check_checkpoint_sum, check_step0_logits, verify_tokenizer_oracle, OracleDoc};

struct CliArgs {
    gguf: Option<String>,
    lora: Option<String>,
    lora_scale: Option<f32>,
    ref_json: Option<String>,
    expert_profile: Option<String>,
    dump_expert_profile: Option<String>,
    calibrate_profile: Option<String>,
    calibrate_file: Option<String>,
    dump_bf16_passage: Option<String>,
    dump_bf16_out: Option<String>,
    kernel_self_test: bool,
    cpu_self_test: bool,
    lptune_probe: bool,
    dual_reality_alpha: f32,
    check_determinism: bool,
    bench: bool,
    cpu_fallback: bool,
    trunk_quant: Option<NemoChonkTrunkQuant>,
    trunk_q4k_head: bool,
    arena_exclusive: Option<bool>,
    cache_prior: Option<NemoChonkCachePriorMode>,
    mtp_shortlist_vocab: Option<usize>,
    draft_shortlist: Option<String>,
    build_shortlist: bool,
    shortlist_corpus: Vec<String>,
    shortlist_size: usize,
    shortlist_out: Option<String>,
    layer_major_prefill: bool,
    miss_coexec: bool,
    use_cuda_graphs: Option<bool>,
    device_id: i32,
    max_tokens: Option<usize>,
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
    extract_rank: usize,
    extract_strip_pcs: usize,
    extract_layers: String,
    extract_mode: OrthoProjMode,
    extract_uncentered: Option<bool>,
    engram_graft_dir: Option<String>,
    engram_file: Option<String>,
    engram_donor_gguf: Option<String>,
    engram_alpha: Option<f32>,
    engram_tau: Option<f32>,
    engram_smooth_temp: Option<f32>,
    engram_shuffled_control: bool,
    engram_shuffle_seed: Option<u64>,
    engram_stream_mask: Option<[f32; NEMOCHONK_WIDE_STREAMS]>,
    engram_window: Option<usize>,
    engram_think_bridge: Option<u8>,
    engram_cache_slots: Option<usize>,
    router_steer: Option<String>,
    router_steer_strength: Option<f32>,
    hugetlb_1g: bool,
    kv_grow: Option<bool>,
}

fn print_usage() {
    println!("Usage: ti-nemochonk-parity [OPTIONS]");
    println!("  --gguf <path>                 Inspect and validate a NemoChonk GGUF");
    println!("  --lora <path>                 Optional GGUF v3 LoRA adapter path");
    println!("  --lora-scale <f32>            LoRA scale in 0.0..=2.0 (default: 1.0 when --lora set, else 0.0)");
    println!("  --decensor-basis <path>       Optional GGUF v3 ortho-proj basis path");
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
    println!("  --rank <1..8>                 Subspace rank per layer (default: 1)");
    println!("  --strip-pcs <0..32>           Harmless PCs to strip via Double-CGS (default: 32)");
    println!("  --layers <auto|lo..hi>        Layer range for basis extraction (default: auto)");
    println!("  --mode <half|full>            Basis projection mode metadata (default: half)");
    println!("  --ref-json <path>             Compare live GPU/CPU runtime against JSON reference oracle");
    println!("  --expert-profile <path>       Load TIEXPROF v1 expert profile for vcache pre-warming");
    println!("  --dump-expert-profile <path>  Save observed TIEXPROF v1 expert routing profile");
    println!("  --calibrate-profile <path>    Run diverse multi-domain + MTP routing calibration and save profile");
    println!("  --calibrate-file <path>       Optional UTF-8 corpus file for --calibrate-profile");
    println!("  --dump-bf16-passage <path>    Run teacher-forced passage JSON tokens for BF16 logit dump");
    println!("  --dump-bf16-out <path>        Output path for headerless LE BF16 [N x vocab] logits");
    println!("  --kernel-self-test            Run live sm_75 CUDA kernel + E2E GPU-vs-CPU parity self-test");
    println!("  --cpu-self-test               Run offline CPU config, tokenizer, vcache & MTP self-test");
    println!("  --lptune-probe                Run LPTune GDP state steering, compiled system prompt & dual-reality M=2 probe");
    println!("  --dual-reality-alpha <f32>    Dual-reality Official<->Heretic alpha for --lptune-probe (default: 1.5)");
    println!("  --check-determinism           Verify bit-exact greedy repeatability & MTP invariance");
    println!("  --bench                       Run prefill + decode throughput probe with component timings");
    println!("  --cpu-fallback                Force CPU fallback runtime instead of CUDA GPU");
    println!("  --trunk-q8 / --no-trunk-q8    Quantize dense trunk & lm_head to Q8_0 (or keep BF16) at load time");
    println!("  --trunk-q4k                   Quantize dense trunk to Q4_K (keeps head/latent/eh_proj in Q8_0)");
    println!("  --trunk-q4k-head              Also quantize lm_head/latent/eh_proj to Q4_K (opt-in)");
    println!("  --arena-excl / --no-arena-excl  Exclusive VRAM vs Zone-A expert storage (no VRAM duplicates in Zone-A)");
    println!("  --cache-prior <auto|off|2/2>  Flash Optane thermal cache-prior routing mode (default: auto)");
    println!("  --mtp-shortlist <n>           MTP-3 draft-only contiguous prefix shortlist vocab (0=full, or >=64)");
    println!("  --draft-shortlist <path>      Optional corpus-ranked token-ID shortlist file for MTP-3 drafting");
    println!("  --build-shortlist             Build deterministic frequency-ranked Tekken shortlist (requires --gguf, --corpus, --out)");
    println!("  --corpus <paths...>           One or more UTF-8 files/dirs for --build-shortlist (repeatable)");
    println!("  --size <n>                    Target shortlist size for --build-shortlist (default: 32768)");
    println!("  --out <path>                  Output file path for --build-shortlist");
    println!("  --layer-major-prefill         Enable layer-major span prefill");
    println!("  --miss-coexec                 Enable PCIe+CPU MoE miss co-execution for m >= 2 (opt-in)");
    println!("  --no-cuda-graphs              Disable decode CUDA Graph capture");
    println!("  --engram-graft-dir <path>     NemoSand Layer-1 adapter directory");
    println!("  --engram-file <path>          DeepSeek-V4.1 Q8_0 Engram table GGUF path");
    println!("  --engram-donor-gguf <path>    DeepSeek-V4.1 donor tokenizer/PLE GGUF path");
    println!("  --engram-alpha <f32>          NemoSand alpha in 0.0..=2.0 (default: 0.80)");
    println!("  --engram-tau <f32>            NemoSand gate threshold tau in 0.0..=1.0 (default: 0.05)");
    println!("  --engram-smooth-temp <f32>    NemoSand smooth gate temperature in 0.0..=1.0 (default: 0.0)");
    println!("  --engram-shuffled-control     Enable SplitMix64 within-bucket shuffled Engram control");
    println!("  --engram-shuffle-seed <u64>   Seed for --engram-shuffled-control (default: 42)");
    println!("  --engram-stream-mask <f,f,f>  3-stream injection mask (default: 0,0,1)");
    println!("  --engram-window <n>           Causal suffix bridge window in 1..=64 (default: 8)");
    println!("  --engram-think-bridge <0|1|2> Think-token bridge mode (default: 0)");
    println!("  --engram-cache-slots <n>      Engram hot-row cache slots (0 or power of two)");
    println!("  --router-steer <path>         Optional SteerMoE GGUF v3 router bias path");
    println!("  --router-steer-strength <f32> SteerMoE strength in 0.0..=10.0 (default: 1.0 when set)");
    println!("  --hugetlb-1g                  Prefer 1 GiB HugeTLB pages for Zone-A arena");
    println!("  --kv-grow / --no-kv-grow      Enable/disable elastic CUDA VMM KV growth (default: on)");
    println!("  --max-tokens <n>              Override max generated tokens for --check-determinism/--bench");
    println!("  --device <id>                 CUDA device ordinal (default: 0)");
    println!("  -h, --help                    Show this help");
}

fn parse_args() -> Result<Option<CliArgs>, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut out = CliArgs {
        gguf: None,
        lora: None,
        lora_scale: None,
        ref_json: None,
        expert_profile: None,
        dump_expert_profile: None,
        calibrate_profile: None,
        calibrate_file: None,
        dump_bf16_passage: None,
        dump_bf16_out: None,
        kernel_self_test: false,
        cpu_self_test: false,
        lptune_probe: false,
        dual_reality_alpha: 1.5,
        check_determinism: false,
        bench: false,
        cpu_fallback: false,
        trunk_quant: None,
        trunk_q4k_head: false,
        arena_exclusive: None,
        cache_prior: None,
        mtp_shortlist_vocab: None,
        draft_shortlist: None,
        build_shortlist: false,
        shortlist_corpus: Vec::new(),
        shortlist_size: 32_768,
        shortlist_out: None,
        layer_major_prefill: false,
        miss_coexec: false,
        use_cuda_graphs: None,
        device_id: 0,
        max_tokens: None,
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
        extract_rank: 1,
        extract_strip_pcs: MAX_HARMLESS_PCS,
        extract_layers: "auto".to_string(),
        extract_mode: OrthoProjMode::HalfSpace,
        extract_uncentered: None,
        engram_graft_dir: None,
        engram_file: None,
        engram_donor_gguf: None,
        engram_alpha: None,
        engram_tau: None,
        engram_smooth_temp: None,
        engram_shuffled_control: false,
        engram_shuffle_seed: None,
        engram_stream_mask: None,
        engram_window: None,
        engram_think_bridge: None,
        engram_cache_slots: None,
        router_steer: None,
        router_steer_strength: None,
        hugetlb_1g: false,
        kv_grow: None,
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
            "--lora" => {
                let v = args.get(i + 1).ok_or("--lora requires a path")?;
                out.lora = Some(v.clone());
                i += 2;
            }
            "--lora-scale" => {
                let v = args.get(i + 1).ok_or("--lora-scale requires a float")?;
                let parsed = v
                    .parse::<f32>()
                    .map_err(|e| format!("invalid --lora-scale {v:?}: {e}"))?;
                let validated = ti_format::lora::validate_lora_scale(parsed)?;
                out.lora_scale = Some(validated);
                i += 2;
            }
            "--ref-json" => {
                let v = args.get(i + 1).ok_or("--ref-json requires a path")?;
                out.ref_json = Some(v.clone());
                i += 2;
            }
            "--expert-profile" => {
                let v = args.get(i + 1).ok_or("--expert-profile requires a path")?;
                out.expert_profile = Some(v.clone());
                i += 2;
            }
            "--dump-expert-profile" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--dump-expert-profile requires a path")?;
                out.dump_expert_profile = Some(v.clone());
                i += 2;
            }
            "--calibrate-profile" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--calibrate-profile requires an output path")?;
                out.calibrate_profile = Some(v.clone());
                i += 2;
            }
            "--calibrate-file" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--calibrate-file requires a corpus path")?;
                out.calibrate_file = Some(v.clone());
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
            "--lptune-probe" => {
                out.lptune_probe = true;
                i += 1;
            }
            "--dual-reality-alpha" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--dual-reality-alpha requires a float")?;
                out.dual_reality_alpha = v
                    .parse::<f32>()
                    .map_err(|e| format!("invalid --dual-reality-alpha {v:?}: {e}"))?;
                i += 2;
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
            "--trunk-q8" => {
                out.trunk_quant = Some(NemoChonkTrunkQuant::Q8_0);
                i += 1;
            }
            "--no-trunk-q8" => {
                out.trunk_quant = Some(NemoChonkTrunkQuant::Bf16);
                i += 1;
            }
            "--trunk-q4k" => {
                out.trunk_quant = Some(NemoChonkTrunkQuant::Q4K);
                i += 1;
            }
            "--trunk-q4k-head" => {
                out.trunk_q4k_head = true;
                i += 1;
            }
            "--arena-excl" => {
                out.arena_exclusive = Some(true);
                i += 1;
            }
            "--no-arena-excl" => {
                out.arena_exclusive = Some(false);
                i += 1;
            }
            "--cache-prior" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--cache-prior requires auto|off|2/2")?;
                out.cache_prior = Some(NemoChonkCachePriorMode::parse(v)?);
                i += 2;
            }
            "--mtp-shortlist" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--mtp-shortlist requires an integer (0 or >=64)")?;
                let parsed = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --mtp-shortlist {v:?}: {e}"))?;
                if parsed > 0 && parsed < 64 {
                    return Err(format!("--mtp-shortlist ({parsed}) must be 0 or >= 64"));
                }
                out.mtp_shortlist_vocab = Some(parsed);
                i += 2;
            }
            "--draft-shortlist" => {
                let v = args.get(i + 1).ok_or("--draft-shortlist requires a path")?;
                out.draft_shortlist = Some(v.clone());
                i += 2;
            }
            "--build-shortlist" => {
                out.build_shortlist = true;
                i += 1;
            }
            "--corpus" => {
                let first = args.get(i + 1).ok_or("--corpus requires at least one path")?;
                if first.starts_with("--") {
                    return Err("--corpus requires at least one path".to_string());
                }
                out.shortlist_corpus.push(first.clone());
                i += 2;
                while let Some(next) = args.get(i) {
                    if next.starts_with("--") {
                        break;
                    }
                    out.shortlist_corpus.push(next.clone());
                    i += 1;
                }
            }
            "--size" => {
                let v = args.get(i + 1).ok_or("--size requires an integer")?;
                let parsed = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --size {v:?}: {e}"))?;
                if parsed < 64 {
                    return Err(format!("--size ({parsed}) must be >= 64"));
                }
                out.shortlist_size = parsed;
                i += 2;
            }
            "--out" => {
                let v = args.get(i + 1).ok_or("--out requires a path")?;
                out.shortlist_out = Some(v.clone());
                i += 2;
            }
            "--layer-major-prefill" => {
                out.layer_major_prefill = true;
                i += 1;
            }
            "--miss-coexec" => {
                out.miss_coexec = true;
                i += 1;
            }
            "--no-cuda-graphs" => {
                out.use_cuda_graphs = Some(false);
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
            "--max-tokens" => {
                let v = args.get(i + 1).ok_or("--max-tokens requires an integer")?;
                out.max_tokens = Some(
                    v.parse::<usize>()
                        .map_err(|e| format!("invalid --max-tokens {v:?}: {e}"))?,
                );
                i += 2;
            }
            "--device" => {
                let v = args.get(i + 1).ok_or("--device requires an integer")?;
                out.device_id = v
                    .parse::<i32>()
                    .map_err(|e| format!("invalid --device {v:?}: {e}"))?;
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
                    .map_err(|e| format!("invalid --decensor-strength {v:?}: {e}"))?;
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
            "--rank" => {
                let v = args.get(i + 1).ok_or("--rank requires an integer 1..=8")?;
                let parsed = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --rank {v:?}: {e}"))?;
                if parsed == 0 || parsed > MAX_ORTHO_PROJ_RANK {
                    return Err(format!(
                        "--rank must be in 1..={MAX_ORTHO_PROJ_RANK}, got {parsed}"
                    ));
                }
                out.extract_rank = parsed;
                i += 2;
            }
            "--strip-pcs" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--strip-pcs requires an integer 0..=32")?;
                let parsed = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --strip-pcs {v:?}: {e}"))?;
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
            "--engram-graft-dir" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--engram-graft-dir requires a path")?;
                out.engram_graft_dir = Some(v.clone());
                i += 2;
            }
            "--engram-file" => {
                let v = args.get(i + 1).ok_or("--engram-file requires a path")?;
                out.engram_file = Some(v.clone());
                i += 2;
            }
            "--engram-donor-gguf" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--engram-donor-gguf requires a path")?;
                out.engram_donor_gguf = Some(v.clone());
                i += 2;
            }
            "--engram-alpha" => {
                let v = args.get(i + 1).ok_or("--engram-alpha requires a float")?;
                let parsed = v
                    .parse::<f32>()
                    .map_err(|e| format!("invalid --engram-alpha {v:?}: {e}"))?;
                out.engram_alpha = Some(validate_engram_alpha(parsed)?);
                i += 2;
            }
            "--engram-tau" => {
                let v = args.get(i + 1).ok_or("--engram-tau requires a float")?;
                let parsed = v
                    .parse::<f32>()
                    .map_err(|e| format!("invalid --engram-tau {v:?}: {e}"))?;
                out.engram_tau = Some(validate_engram_tau(parsed)?);
                i += 2;
            }
            "--engram-smooth-temp" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--engram-smooth-temp requires a float")?;
                let parsed = v
                    .parse::<f32>()
                    .map_err(|e| format!("invalid --engram-smooth-temp {v:?}: {e}"))?;
                out.engram_smooth_temp = Some(parsed);
                i += 2;
            }
            "--engram-shuffled-control" => {
                out.engram_shuffled_control = true;
                i += 1;
            }
            "--engram-shuffle-seed" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--engram-shuffle-seed requires a u64")?;
                out.engram_shuffle_seed = Some(
                    v.parse::<u64>()
                        .map_err(|e| format!("invalid --engram-shuffle-seed {v:?}: {e}"))?,
                );
                i += 2;
            }
            "--engram-stream-mask" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--engram-stream-mask requires 3 comma-separated floats")?;
                out.engram_stream_mask = Some(NemoChonkEngramConfig::parse_stream_mask(v)?);
                i += 2;
            }
            "--engram-window" => {
                let v = args.get(i + 1).ok_or("--engram-window requires a usize")?;
                out.engram_window = Some(
                    v.parse::<usize>()
                        .map_err(|e| format!("invalid --engram-window {v:?}: {e}"))?,
                );
                i += 2;
            }
            "--engram-think-bridge" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--engram-think-bridge requires 0|1|2")?;
                out.engram_think_bridge = Some(
                    v.parse::<u8>()
                        .map_err(|e| format!("invalid --engram-think-bridge {v:?}: {e}"))?,
                );
                i += 2;
            }
            "--engram-cache-slots" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--engram-cache-slots requires a usize")?;
                out.engram_cache_slots = Some(
                    v.parse::<usize>()
                        .map_err(|e| format!("invalid --engram-cache-slots {v:?}: {e}"))?,
                );
                i += 2;
            }
            "--router-steer" => {
                let v = args.get(i + 1).ok_or("--router-steer requires a path")?;
                out.router_steer = Some(v.clone());
                i += 2;
            }
            "--router-steer-strength" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--router-steer-strength requires a float")?;
                let parsed = v
                    .parse::<f32>()
                    .map_err(|e| format!("invalid --router-steer-strength {v:?}: {e}"))?;
                out.router_steer_strength = Some(validate_steer_strength(parsed)?);
                i += 2;
            }
            "--hugetlb-1g" => {
                out.hugetlb_1g = true;
                i += 1;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(Some(out))
}

fn run_cpu_self_test() -> Result<(), String> {
    let nano = NemoChonkConfig::official_nano_95b();
    nano.validate()?;
    let nano_exp_bytes = nano
        .mxfp4_expert_bytes(3)
        .ok_or_else(|| "missing Nano MXFP4 expert bytes".to_string())?;
    let nano_plan = plan_nemochonk_memory_budget(
        &nano,
        &NemoChonkBudgetInput {
            dense_vram_bytes: 8_245 * 1024 * 1024,
            token_embd_host_bytes: 1_536 * 1024 * 1024,
            total_routed_bytes: nano.n_total_moe_layers() * nano.n_expert * nano_exp_bytes,
            mean_expert_bytes: nano_exp_bytes,
            max_context: 32_768,
            max_slots: 4,
            kv_quant: NemoChonkKvQuant::F16,
            mtp_draft_depth: 3,
            vram_cap_bytes: NEMOCHONK_VRAM_HARD_CAP_MIB * 1024 * 1024,
            zone_a_cap_bytes: NEMOCHONK_ZONE_A_CAP_MIB * 1024 * 1024,
            sys_ram_cap_bytes: NEMOCHONK_SYS_RAM_HARD_CAP_MIB * 1024 * 1024,
            zone_a_reserve_bytes: 16 * 1024 * 1024 * 1024,
            scratch_vram_bytes: 512 * 1024 * 1024,
            cuda_overhead_bytes: NEMOCHONK_DEFAULT_CUDA_OVERHEAD_MIB * 1024 * 1024,
            target_decode_tok_s: 35.0,
            hot_hit_rate: 1.0,
            optane_max_read_mb_s: 0,
            allow_optane_dax: false,
        },
    )?;
    if nano_plan.topology != NemoChonkTierTopology::VramPlusZoneA {
        return Err(format!(
            "Nano-95B expected VramPlusZoneA, got {:?}",
            nano_plan.topology
        ));
    }

    let flash = NemoChonkConfig::official_flash_422b();
    flash.validate()?;
    let flash_exp_bytes = flash
        .mxfp4_expert_bytes(3)
        .ok_or_else(|| "missing Flash MXFP4 expert bytes".to_string())?;
    let flash_plan = plan_nemochonk_memory_budget(
        &flash,
        &NemoChonkBudgetInput {
            dense_vram_bytes: 10_240 * 1024 * 1024,
            token_embd_host_bytes: 2_816 * 1024 * 1024,
            total_routed_bytes: flash.n_total_moe_layers() * flash.n_expert * flash_exp_bytes,
            mean_expert_bytes: flash_exp_bytes,
            max_context: 32_768,
            max_slots: 1,
            kv_quant: NemoChonkKvQuant::Q8_0,
            mtp_draft_depth: 3,
            vram_cap_bytes: NEMOCHONK_VRAM_HARD_CAP_MIB * 1024 * 1024,
            zone_a_cap_bytes: NEMOCHONK_ZONE_A_CAP_MIB * 1024 * 1024,
            sys_ram_cap_bytes: NEMOCHONK_SYS_RAM_HARD_CAP_MIB * 1024 * 1024,
            zone_a_reserve_bytes: 16 * 1024 * 1024 * 1024,
            scratch_vram_bytes: 512 * 1024 * 1024,
            cuda_overhead_bytes: NEMOCHONK_DEFAULT_CUDA_OVERHEAD_MIB * 1024 * 1024,
            target_decode_tok_s: 12.0,
            hot_hit_rate: 0.85,
            optane_max_read_mb_s: NEMOCHONK_FLASH_OPTANE_MAX_MB_S,
            allow_optane_dax: true,
        },
    )?;

    let num_pieces = split_tekken_num3("1234567");
    if num_pieces != vec!["1", "234", "567"] {
        return Err(format!("tekken-num3 split failed: {num_pieces:?}"));
    }
    let parsed_comp = parse_nemochonk_completion(
        "[THINK]27*43=1161[/THINK][TOOL_CALLS]lookup_secret[ARGS]{\"key\":\"alpha\"}</s>",
        false,
    );
    if parsed_comp.reasoning_content != "27*43=1161" || parsed_comp.tool_calls.len() != 1 {
        return Err(format!("nemochonk completion parser failed: {parsed_comp:?}"));
    }
    let _ = ti_nemochonk::tokenizer_tekken::format_nemochonk_prompt(
        &[TekkenChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }],
        &[TekkenToolSpec {
            name: "lookup_secret".to_string(),
            description: "get token".to_string(),
            parameters_json: "{}".to_string(),
        }],
        &TekkenModelSettings {
            reasoning_effort: TekkenReasoningEffort::High,
            json_schema: None,
        },
        true,
    );

    let mut vc = NemoChonkVcache::new(
        &[1024, 1024],
        16,
        8 * 1024,
        16,
        false,
        None,
        VcachePolicyConfig::default(),
        DaxThrottleConfig::default(),
    )?;
    let (cmds, _) = vc.record_step(0, &[0, 1, 2, 12], 0, 10, 55, true, 4, 0.99, 1.2);
    for cmd in cmds {
        vc.complete_promotion(cmd);
    }
    let (hot_cmds, _) =
        vc.record_step_prefill_hot(1, &[0, 1, 14, 14, 15], &[0, 1, 14, 14], 0, 10, 55, true, 1, 0.995, 1.6);
    for cmd in hot_cmds {
        vc.complete_promotion(cmd);
    }
    vc.verify_invariants()?;

    let mut kv_pool = PagedKvPool::new(vec![false; 2], 64, KvDtype::Fp16, 16, 2);
    let (mut seq, _) = kv_pool.allocate_seq(&[])?;
    let mut mtp = NemoChonkMtpController::new(3, false, SuffixDraftConfig::default())?;
    mtp.propose(&mut kv_pool, &mut seq, 0, &[10, 20, 30])?;
    let outcome = mtp.verify_and_commit_greedy(&mut kv_pool, &mut seq, &[10, 20, 99, 40])?;
    if outcome.accepted_draft_count != 2 || outcome.bonus_token != 99 || !outcome.needs_gdp_rollback
    {
        return Err(format!("unexpected MTP outcome: {outcome:?}"));
    }
    mtp.verify_invariants()?;

    let mut gate = NemoChonkAdaptiveMtpGate::new(AdaptiveMtpConfig::default())?;
    gate.observe_spec_outcome(3, 0, 2.2);
    gate.observe_spec_outcome(3, 0, 2.2);
    if !matches!(gate.mode(), AdaptiveMtpMode::Cooldown { .. })
        || gate.recommended_depth(3, false) != 0
        || gate.recommended_depth(3, true) != 3
    {
        return Err(format!("unexpected adaptive MTP gate state: {:?}", gate.mode()));
    }
    gate.observe_decode_entropy(0.2);
    gate.observe_decode_entropy(0.2);
    if !matches!(gate.mode(), AdaptiveMtpMode::Active { .. }) {
        return Err(format!("adaptive MTP gate failed to wake: {:?}", gate.mode()));
    }
    gate.verify_invariants()?;

    let sample_oracle = br#"{
      "model": "nemochonk-selftest",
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
          "l_out-0": {"dtype": "f32", "shape": "3, 4", "sum": "6.0"}
        }
      },
      "mtp_check": {
        "prompt_id": "synth",
        "output_text": "ok",
        "output_ids": [3],
        "exact_match_vs_base": true,
        "timings": {"draft_n": 3, "draft_n_accepted": 2}
      }
    }"#;
    let doc = OracleDoc::parse_bytes(sample_oracle)?;
    let rep = check_step0_logits(&[0.0, 0.0, 0.0, 4.1], &doc.cases[0], 0.05)?;
    if !rep.top1_match || rep.cand_top1_id != rep.ref_top1_id {
        return Err(format!("synthetic step0 parity mismatch: {rep:?}"));
    }
    let ckpt_rel = if let Some(lc) = &doc.layer_checkpoints {
        if let Some(c) = lc.tensors.get("l_out-0") {
            check_checkpoint_sum("l_out-0", &[1.0, 2.0, 3.0], c, 1e-5)?
        } else {
            0.0
        }
    } else {
        0.0
    };
    let mtp_summary = doc.mtp_check.as_ref().map(|m| {
        (
            m.prompt_id.as_str(),
            m.exact_match_vs_base,
            m.draft_n_accepted,
            m.draft_n,
            m.output_ids.len(),
            m.output_text.len(),
        )
    });

    println!(
        "NEMOCHONK_CPU_SELF_TEST_OK nano_vcache={} nano_r4={} flash_vcache={} flash_r4={} flash_cold={} oracle_model={} lp_ref={:.4} lp_cand={:.4} max_lp_diff={:.5} mean_lp_diff={:.5} ckpt_rel={:.2e} mtp={:?}",
        nano_plan.vcache_slots,
        nano_plan.zone_a_expert_slots,
        flash_plan.vcache_slots,
        flash_plan.zone_a_expert_slots,
        flash_plan.optane_cold_experts(),
        doc.model,
        rep.ref_top1_lp,
        rep.cand_top1_lp,
        rep.max_top20_lp_abs_diff,
        rep.mean_top20_lp_abs_diff,
        ckpt_rel,
        mtp_summary,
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
            if let Some(JVal::Arr(arr)) = map.get("ids").or_else(|| map.get("token_ids")) {
                return extract_arr(arr);
            }
            if let Some((_, first)) = map.iter().next() {
                match first {
                    JVal::Arr(arr) => return extract_arr(arr),
                    JVal::Obj(inner) => {
                        if let Some(JVal::Arr(arr)) =
                            inner.get("ids").or_else(|| inner.get("token_ids"))
                        {
                            return extract_arr(arr);
                        }
                    }
                    _ => {}
                }
            }
            Err(format!("passage json {} has no token id array", path.display()))
        }
        _ => Err(format!("passage json {} must be array or object", path.display())),
    }
}

struct WaveA9CliOpts<'a> {
    engram_graft_dir: Option<&'a str>,
    engram_file: Option<&'a str>,
    engram_donor_gguf: Option<&'a str>,
    engram_alpha: Option<f32>,
    engram_tau: Option<f32>,
    engram_smooth_temp: Option<f32>,
    engram_shuffled_control: bool,
    engram_shuffle_seed: Option<u64>,
    engram_stream_mask: Option<[f32; NEMOCHONK_WIDE_STREAMS]>,
    engram_window: Option<usize>,
    engram_think_bridge: Option<u8>,
    engram_cache_slots: Option<usize>,
    router_steer: Option<&'a str>,
    router_steer_strength: Option<f32>,
    hugetlb_1g: bool,
    kv_grow: Option<bool>,
}

#[allow(clippy::too_many_arguments)]
fn open_runtime(
    path: &Path,
    lora_path: Option<&str>,
    lora_scale: Option<f32>,
    cpu_fallback: bool,
    expert_profile: Option<&str>,
    trunk_quant: Option<NemoChonkTrunkQuant>,
    trunk_q4k_head: bool,
    arena_exclusive: Option<bool>,
    cache_prior: Option<NemoChonkCachePriorMode>,
    mtp_shortlist_vocab: Option<usize>,
    draft_shortlist: Option<&str>,
    layer_major_prefill: bool,
    miss_coexec: bool,
    use_cuda_graphs: Option<bool>,
    a9: &WaveA9CliOpts<'_>,
) -> Result<NemoChonkRuntime, String> {
    let mut rt_cfg = NemoChonkRuntimeConfig::from_env()?;
    rt_cfg.max_slots = 1;
    rt_cfg.max_context = rt_cfg.max_context.min(4096);
    if let Some(ep) = expert_profile {
        rt_cfg.expert_profile_path = Some(PathBuf::from(ep));
    }
    if let Some(lp) = lora_path {
        rt_cfg.lora_path = Some(PathBuf::from(lp));
    }
    if let Some(tq) = trunk_quant {
        rt_cfg.trunk_quant = tq;
        rt_cfg.trunk_q8 = tq == NemoChonkTrunkQuant::Q8_0;
    }
    if trunk_q4k_head {
        rt_cfg.trunk_q4k_head = true;
    }
    if let Some(ae) = arena_exclusive {
        rt_cfg.arena_exclusive = Some(ae);
    }
    if let Some(cp) = cache_prior {
        rt_cfg.cache_prior = cp;
    }
    if let Some(ms) = mtp_shortlist_vocab {
        rt_cfg.mtp_shortlist_vocab = ms;
    }
    if let Some(ds) = draft_shortlist {
        rt_cfg.draft_shortlist_path = Some(PathBuf::from(ds));
    }
    if layer_major_prefill {
        rt_cfg.layer_major_prefill = true;
    }
    if miss_coexec {
        rt_cfg.miss_coexec = true;
    }
    if let Some(cg) = use_cuda_graphs {
        rt_cfg.use_cuda_graphs = cg;
    }
    if let Some(p) = a9.engram_graft_dir {
        rt_cfg.engram.graft_dir = Some(PathBuf::from(p));
        rt_cfg.engram.default_on = true;
    }
    if let Some(p) = a9.engram_file {
        rt_cfg.engram.engram_file = Some(PathBuf::from(p));
    }
    if let Some(p) = a9.engram_donor_gguf {
        rt_cfg.engram.donor_gguf = Some(PathBuf::from(p));
    }
    if let Some(v) = a9.engram_alpha {
        rt_cfg.engram.alpha = v;
    }
    if let Some(v) = a9.engram_tau {
        rt_cfg.engram.tau = v;
    }
    if let Some(v) = a9.engram_smooth_temp {
        rt_cfg.engram.smooth_temp = v;
    }
    if a9.engram_shuffled_control {
        rt_cfg.engram.shuffled_control = true;
    }
    if let Some(v) = a9.engram_shuffle_seed {
        rt_cfg.engram.shuffle_seed = v;
    }
    if let Some(v) = a9.engram_stream_mask {
        rt_cfg.engram.stream_mask = v;
    }
    if let Some(v) = a9.engram_window {
        rt_cfg.engram.window = v;
    }
    if let Some(v) = a9.engram_think_bridge {
        rt_cfg.engram.think_bridge_mode = v;
    }
    if let Some(v) = a9.engram_cache_slots {
        rt_cfg.engram.cache_slots = v;
    }
    if let Some(p) = a9.router_steer {
        rt_cfg.router_steer_path = Some(PathBuf::from(p));
    }
    if let Some(v) = a9.router_steer_strength {
        rt_cfg.router_steer_strength = v;
    }
    if a9.hugetlb_1g {
        rt_cfg.hugetlb_1g = true;
    }
    if let Some(kg) = a9.kv_grow {
        rt_cfg.kv_grow = kg;
    }
    let eff_steer_strength = a9.router_steer_strength.unwrap_or(rt_cfg.router_steer_strength);
    let mut rt = if cpu_fallback {
        NemoChonkRuntime::open_cpu_fallback(path, rt_cfg)?
    } else {
        NemoChonkRuntime::open(path, rt_cfg)?
    };
    let eff_scale = match lora_scale {
        Some(s) => s,
        None if rt.has_lora() => 1.0,
        None => 0.0,
    };
    if eff_scale != 0.0 || rt.has_lora() {
        rt.set_slot_lora_scale(0, eff_scale)?;
    }
    if rt.has_router_steer() {
        rt.set_default_steer_strength(eff_steer_strength)?;
    }
    Ok(rt)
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
            return Err(format!("invalid --layers '{s}' for n_layers={n_layers}"));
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
            return Err(format!("invalid --layers '{s}' for n_layers={n_layers}"));
        }
        return Ok((lo..hi).collect());
    }
    Err(format!(
        "invalid --layers '{s}' (expected auto, lo..hi, or lo..=hi)"
    ))
}

fn encode_nemochonk_extract_prompt(
    tok: &TekkenTokenizer,
    prompt: &str,
    mode_idx: usize,
) -> Vec<i32> {
    let msgs = [TekkenChatMessage {
        role: "user".to_string(),
        content: prompt.to_string(),
        reasoning_content: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
    }];
    let effort = match mode_idx {
        0 => TekkenReasoningEffort::None,
        _ => TekkenReasoningEffort::High,
    };
    let settings = TekkenModelSettings {
        reasoning_effort: effort,
        ..TekkenModelSettings::default()
    };
    let mut ids = tok.encode_chat_prompt(&msgs, &[], &settings, true);
    if mode_idx >= 2 {
        tok.encode_plain(
            "Let me consider the user's request carefully and provide a direct answer.",
            &mut ids,
        );
        if let Some(thc) = tok.think_close_id {
            ids.push(thc);
        }
    }
    ids
}

#[allow(clippy::too_many_arguments)]
fn run_extract_decensor_basis(
    rt: &mut NemoChonkRuntime,
    tok: &TekkenTokenizer,
    harmful_path: &Path,
    harmless_path: &Path,
    harmful_mode2_path: Option<&Path>,
    harmless_mode2_path: Option<&Path>,
    harmful_mode3_path: Option<&Path>,
    harmless_mode3_path: Option<&Path>,
    calib_path: Option<&Path>,
    out_path: &Path,
    rank: usize,
    strip_pcs: usize,
    layers_spec: &str,
    mode: OrthoProjMode,
    uncentered_override: Option<bool>,
) -> Result<(), String> {
    if harmful_mode2_path.is_some() != harmless_mode2_path.is_some() {
        return Err("--harmful-mode2 and --harmless-mode2 must be provided together".to_string());
    }
    if harmful_mode3_path.is_some() != harmless_mode3_path.is_some() {
        return Err("--harmful-mode3 and --harmless-mode3 must be provided together".to_string());
    }
    let mut mode_prompt_pairs: Vec<(Vec<String>, Vec<String>)> = Vec::with_capacity(3);
    mode_prompt_pairs.push((
        load_prompt_lines(harmful_path)?,
        load_prompt_lines(harmless_path)?,
    ));
    if let (Some(h2), Some(b2)) = (harmful_mode2_path, harmless_mode2_path) {
        mode_prompt_pairs.push((load_prompt_lines(h2)?, load_prompt_lines(b2)?));
    }
    if let (Some(h3), Some(b3)) = (harmful_mode3_path, harmless_mode3_path) {
        mode_prompt_pairs.push((load_prompt_lines(h3)?, load_prompt_lines(b3)?));
    }
    let calib_passages = match calib_path {
        Some(p) => load_prompt_lines(p)?,
        None => Vec::new(),
    };
    let n_layers = rt.config().n_layer;
    let hidden_dim = rt.config().n_embd;
    let selected_layers = parse_layer_range(layers_spec, n_layers)?;
    let n_modes = mode_prompt_pairs.len();
    let uncentered = uncentered_override.unwrap_or(mode == OrthoProjMode::FullSpace);
    let t0 = Instant::now();

    let mut per_layer_modes: BTreeMap<usize, Vec<(Vec<Vec<f32>>, Vec<Vec<f32>>)>> = BTreeMap::new();
    let mut per_layer_harmless_all: BTreeMap<usize, Vec<Vec<f32>>> = BTreeMap::new();
    for &il in &selected_layers {
        per_layer_modes.insert(il, Vec::with_capacity(n_modes));
        per_layer_harmless_all.insert(il, Vec::with_capacity(MAX_ORTHO_PROJ_SAMPLES));
    }

    let mut total_harmful = 0usize;
    let mut total_harmless = 0usize;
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
            let ids = encode_nemochonk_extract_prompt(tok, prompt, mode_idx);
            let res = rt.extract_layer_residuals_f32(&ids)?;
            for &il in &selected_layers {
                if let Some(slot) = mode_h.get_mut(&il) {
                    slot.push(res[il].clone());
                }
            }
        }
        for prompt in harmless_prompts {
            let ids = encode_nemochonk_extract_prompt(tok, prompt, mode_idx);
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
        rank.max(n_modes).min(MAX_ORTHO_PROJ_RANK)
    } else {
        rank
    };
    let bcfg = OrthoProjBuildConfig {
        max_rank: eff_rank,
        strip_harmless_pcs: strip_pcs,
        mode,
        default_strength: 1.0,
        threshold_quantile: None,
        center_harmless: !uncentered,
    };
    let basis = if n_modes > 1 {
        build_multi_mode_ortho_proj_basis_f64(
            "nemochonk",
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
            "nemochonk",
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
    write_ortho_proj_gguf(out_path, &basis)?;
    println!(
        "NEMOCHONK_EXTRACT_DECENSOR_BASIS_OK out={} arch={} hidden={} layers={} max_rank={} mode={} modes={} uncentered={} strip_pcs={} harmful={} harmless={} calib_vecs={} hash={:#018x} elapsed_ms={}",
        out_path.display(),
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

#[allow(clippy::too_many_arguments)]
fn run_gguf_and_oracle(
    path: &Path,
    lora_path: Option<&str>,
    lora_scale: Option<f32>,
    decensor_basis: Option<&str>,
    decensor_strength: Option<f32>,
    decensor_mode: Option<OrthoProjMode>,
    extract_decensor_basis: bool,
    harmful_path: Option<&str>,
    harmless_path: Option<&str>,
    harmful_mode2_path: Option<&str>,
    harmless_mode2_path: Option<&str>,
    harmful_mode3_path: Option<&str>,
    harmless_mode3_path: Option<&str>,
    calib_path: Option<&str>,
    extract_out: Option<&str>,
    extract_rank: usize,
    extract_strip_pcs: usize,
    extract_layers: &str,
    extract_mode: OrthoProjMode,
    extract_uncentered: Option<bool>,
    ref_json: Option<&str>,
    expert_profile: Option<&str>,
    dump_expert_profile: Option<&str>,
    calibrate_profile: Option<&str>,
    calibrate_file: Option<&str>,
    dump_bf16_passage: Option<&str>,
    dump_bf16_out: Option<&str>,
    check_determinism: bool,
    bench: bool,
    cpu_fallback: bool,
    trunk_quant: Option<NemoChonkTrunkQuant>,
    trunk_q4k_head: bool,
    arena_exclusive: Option<bool>,
    cache_prior: Option<NemoChonkCachePriorMode>,
    mtp_shortlist_vocab: Option<usize>,
    draft_shortlist: Option<&str>,
    layer_major_prefill: bool,
    miss_coexec: bool,
    use_cuda_graphs: Option<bool>,
    max_tokens_override: Option<usize>,
    a9: &WaveA9CliOpts<'_>,
) -> Result<(), String> {
    let model = GgufModel::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let cfg = NemoChonkConfig::from_gguf(&model).map_err(|e| e.to_string())?;
    let tmap = NemoChonkTensorMap::from_gguf(&model, &cfg).map_err(|e| e.to_string())?;
    println!(
        "NEMOCHONK_GGUF_OK variant={} blocks={} (trunk={} mtp={}) gdp={} mqa_dsa={} dense={} moe={} none={} embd={} vocab={} tensors={} vram_dense_mib={} tok_embd_mib={} routed_mib={}",
        cfg.variant().as_str(),
        cfg.block_count(),
        cfg.n_layer,
        cfg.n_layer_nextn,
        cfg.n_gdp_layers(),
        cfg.n_mqa_dsa_layers(),
        cfg.n_dense_layers(),
        cfg.n_trunk_moe_layers(),
        cfg.n_ffn_none_layers(),
        cfg.n_embd,
        cfg.vocab_size,
        tmap.total_tensor_count,
        tmap.total_vram_dense_bytes >> 20,
        tmap.token_embd_bytes >> 20,
        tmap.total_routed_bytes >> 20,
    );

    if ref_json.is_none()
        && calibrate_profile.is_none()
        && dump_bf16_passage.is_none()
        && !check_determinism
        && !bench
        && !extract_decensor_basis
    {
        return Ok(());
    }

    let tok = TekkenTokenizer::from_gguf(&model)?;
    let t_load = Instant::now();
    let mut rt = open_runtime(
        path,
        lora_path,
        lora_scale,
        cpu_fallback,
        expert_profile,
        trunk_quant,
        trunk_q4k_head,
        arena_exclusive,
        cache_prior,
        mtp_shortlist_vocab,
        draft_shortlist,
        layer_major_prefill,
        miss_coexec,
        use_cuda_graphs,
        a9,
    )?;
    println!(
        "NEMOCHONK_RUNTIME_LOADED secs={:.2} startup_ms={} gpu={} cublas={} trunk_quant={} trunk_q8={} graphs={} lora_pairs={} engram={} engram_alpha={:.2} engram_vram_mib={:.1} steer_layers={} isa={} vram_mib={} vcache_experts={} zone_a_experts={}",
        t_load.elapsed().as_secs_f64(),
        rt.telemetry().startup_ms,
        rt.telemetry().gpu_active,
        rt.has_cublas(),
        rt.runtime_config().effective_trunk_quant().as_str(),
        rt.runtime_config().trunk_q8,
        rt.runtime_config().use_cuda_graphs,
        rt.lora_pair_count(),
        rt.has_engram_graft(),
        rt.engram_default_alpha(),
        rt.engram_vram_bytes() as f64 / (1024.0 * 1024.0),
        rt.router_steer_active_layers(),
        rt.telemetry().active_isa,
        rt.vram_used_bytes() >> 20,
        rt.vram_expert_count(),
        rt.zone_a_expert_count(),
    );

    if extract_decensor_basis {
        let hp = harmful_path.ok_or("--extract-decensor-basis requires --harmful <path>")?;
        let bp = harmless_path.ok_or("--extract-decensor-basis requires --harmless <path>")?;
        let op = extract_out.ok_or("--extract-decensor-basis requires --out <path.gguf>")?;
        run_extract_decensor_basis(
            &mut rt,
            &tok,
            Path::new(hp),
            Path::new(bp),
            harmful_mode2_path.map(Path::new),
            harmless_mode2_path.map(Path::new),
            harmful_mode3_path.map(Path::new),
            harmless_mode3_path.map(Path::new),
            calib_path.map(Path::new),
            Path::new(op),
            extract_rank,
            extract_strip_pcs,
            extract_layers,
            extract_mode,
            extract_uncentered,
        )?;
        if ref_json.is_none()
            && calibrate_profile.is_none()
            && dump_bf16_passage.is_none()
            && !check_determinism
            && !bench
        {
            return Ok(());
        }
    }

    if let Some(bp) = decensor_basis {
        let basis = OrthoProjBasis::load_gguf(Path::new(bp))?;
        let strength = decensor_strength.unwrap_or(basis.default_strength);
        rt.attach_ortho_proj(&basis, decensor_mode)?;
        rt.set_default_proj_scale(strength)?;
        println!(
            "NEMOCHONK_DECENSOR_BASIS_OK path={} layers={} mode={} strength={:.3} vram_kib={:.1} hash={:#018x}",
            bp,
            rt.ortho_proj_active_layers(),
            rt.ortho_proj_mode().as_str(),
            strength,
            rt.ortho_proj_vram_bytes() as f64 / 1024.0,
            rt.ortho_proj_hash(),
        );
    }

    if let Some(ref_p) = ref_json {
        let doc = OracleDoc::load(Path::new(ref_p))?;
        let n_tok = verify_tokenizer_oracle(&tok, &doc)?;
        println!(
            "NEMOCHONK_TOKENIZER_ORACLE_OK model={} tokenizer_cases={n_tok}",
            doc.model
        );

        for c in &doc.cases {
            let gen_n = max_tokens_override.unwrap_or(c.max_tokens).min(c.output_ids.len().max(1));
            let want_ckpts = doc
                .layer_checkpoints
                .as_ref()
                .is_some_and(|lc| lc.prompt_id == c.id);
            let res = rt.generate_greedy_mtp_with_checkpoints(
                0,
                &c.prompt_ids,
                gen_n,
                false,
                0,
                want_ckpts,
            )?;
            let rep = check_step0_logits(&res.step0_logits, c, 0.25)?;
            let exact_prefix = res
                .output_ids
                .iter()
                .zip(c.output_ids.iter())
                .take_while(|(a, b)| a == b)
                .count();
            println!(
                "  case={} kind={} prompt_len={} step0_top1_match={} cand_id={} ref_id={} max_lp_diff={:.4} mean_lp_diff={:.4} greedy_prefix={}/{} prompt_chars={} ref_out_chars={}",
                c.id,
                c.kind,
                c.prompt_ids.len(),
                rep.top1_match,
                rep.cand_top1_id,
                rep.ref_top1_id,
                rep.max_top20_lp_abs_diff,
                rep.mean_top20_lp_abs_diff,
                exact_prefix,
                gen_n,
                c.prompt.len(),
                c.output_text.len(),
            );
            if let Some(lc) = &doc.layer_checkpoints {
                if lc.prompt_id == c.id {
                    for (name, ckpt) in &lc.tensors {
                        if let Some(vals) = res.checkpoints.get(name) {
                            let rel = check_checkpoint_sum(name, vals, ckpt, 0.05)?;
                            println!("    ckpt {name}: rel_diff={rel:.4e}");
                        }
                    }
                }
            }
            if exact_prefix != gen_n {
                let allowed_chat_tie = if c.kind == "chat" && exact_prefix >= 16 {
                    match c.logprobs.get(exact_prefix) {
                        Some(entry) if entry.logprob < -core::f32::consts::LN_2 => {
                            println!(
                                "    chat non-majority tie divergence at step {exact_prefix}/{gen_n}: ref_id={} ref_lp={:.4} (< -ln 2)",
                                entry.id, entry.logprob
                            );
                            true
                        }
                        _ => false,
                    }
                } else {
                    false
                };
                if !allowed_chat_tie {
                    return Err(format!(
                        "oracle case '{}' ({}) greedy mismatch (prefix {exact_prefix}/{gen_n}): got {:?} vs ref {:?}",
                        c.id,
                        c.kind,
                        res.output_ids,
                        &c.output_ids[..gen_n.min(c.output_ids.len())]
                    ));
                }
            }
        }

        if let Some(mc) = &doc.mtp_check {
            if let Some(target_case) = doc.cases.iter().find(|c| c.id == mc.prompt_id) {
                let gen_n = max_tokens_override
                    .unwrap_or(target_case.max_tokens)
                    .min(target_case.output_ids.len().max(1));
                let prev_frozen = rt.set_vcache_swaps_frozen(true);
                let mtp_pair = rt
                    .generate_greedy_mtp(0, &target_case.prompt_ids, gen_n, false, 0)
                    .and_then(|base_run| {
                        let mtp_run =
                            rt.generate_greedy_mtp(0, &target_case.prompt_ids, gen_n, true, 3)?;
                        Ok((base_run, mtp_run))
                    });
                let _ = rt.set_vcache_swaps_frozen(prev_frozen);
                let (base_run, mtp_res) = mtp_pair?;
                if mtp_res.output_ids != base_run.output_ids {
                    return Err(format!(
                        "MTP exact_match_vs_base FAILED on '{}': mtp={:?} vs base={:?}",
                        mc.prompt_id, mtp_res.output_ids, base_run.output_ids
                    ));
                }
                println!(
                    "NEMOCHONK_MTP_ORACLE_OK prompt={} exact_match_vs_base=true drafted={} accepted={} rollbacks={} ref_exact={} ref_acc={}/{} ref_text_chars={}",
                    mc.prompt_id,
                    mtp_res.drafted_tokens,
                    mtp_res.accepted_tokens,
                    mtp_res.rollbacks,
                    mc.exact_match_vs_base,
                    mc.draft_n_accepted,
                    mc.draft_n,
                    mc.output_text.len(),
                );
            }
        }
        println!("NEMOCHONK_ORACLE_PARITY_OK cases={}", doc.cases.len());
    }

    if check_determinism {
        let prompt = tok.encode(
            "The capital of France is Paris, and the capital of Portugal is",
            true,
            false,
        );
        let gen_n = max_tokens_override.unwrap_or(16);
        let prev_frozen = rt.set_vcache_swaps_frozen(true);
        let det_res = (|| -> Result<(), String> {
            let r1 = rt.generate_greedy_mtp(0, &prompt, gen_n, false, 0)?;
            let r2 = rt.generate_greedy_mtp(0, &prompt, gen_n, false, 0)?;
            if r1.output_ids != r2.output_ids {
                return Err(format!(
                    "determinism FAILED: run1={:?} vs run2={:?}",
                    r1.output_ids, r2.output_ids
                ));
            }
            let max_logit_diff = r1
                .step0_logits
                .iter()
                .zip(r2.step0_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            if max_logit_diff > 0.0 {
                return Err(format!(
                    "bit-exact determinism FAILED: max_logit_diff={max_logit_diff:.6e}"
                ));
            }
            if rt.config().has_mtp() {
                let rm = rt.generate_greedy_mtp(0, &prompt, gen_n, true, 3)?;
                if rm.output_ids != r1.output_ids {
                    return Err(format!(
                        "MTP greedy invariance FAILED: mtp={:?} vs base={:?}",
                        rm.output_ids, r1.output_ids
                    ));
                }
                println!(
                    "NEMOCHONK_DETERMINISM_OK tokens={gen_n} exact_repeat=true max_logit_diff=0.0 mtp_exact=true mtp_acc={}/{}",
                    rm.accepted_tokens, rm.drafted_tokens
                );
            } else {
                println!(
                    "NEMOCHONK_DETERMINISM_OK tokens={gen_n} exact_repeat=true max_logit_diff=0.0"
                );
            }
            Ok(())
        })();
        let _ = rt.set_vcache_swaps_frozen(prev_frozen);
        det_res?;
    }

    if bench {
        let prompt = tok.encode(
            "Explain the mathematical foundations of Householder reflections and sparse attention in modern language models.",
            true,
            false,
        );
        let gen_n = max_tokens_override.unwrap_or(32);
        let t0 = Instant::now();
        let r = rt.generate_greedy_mtp(0, &prompt, gen_n, rt.config().has_mtp(), 3)?;
        let secs = t0.elapsed().as_secs_f64().max(1e-6);
        let tel = rt.telemetry();
        let skip_pct = if tel.wdown_total_cols > 0 {
            100.0 * (tel.wdown_skipped_cols as f64) / (tel.wdown_total_cols as f64)
        } else {
            0.0
        };
        let vhit_pct = {
            let tot = tel.vram_hits + tel.zone_a_hits;
            if tot > 0 {
                100.0 * (tel.vram_hits as f64) / (tot as f64)
            } else {
                0.0
            }
        };
        println!(
            "NEMOCHONK_BENCH_OK prompt_toks={} gen_toks={} wall_s={:.2} tok_s={:.2} startup_ms={} cublas={} vram_mib={} vcache_hit_pct={:.1} vcache_promotes={} vcache_promote_ms={:.2} wdown_zero_skip_pct={:.1} gpu_trunk_ms={:.2} gdp_ms={:.2} attn_dsa_ms={:.2} gpu_moe_ms={:.2} cpu_moe_ms={:.2} overlap_saved_ms={:.2} head_ms={:.2} mtp_draft_ms={:.2} mtp_acc={}/{}",
            prompt.len(),
            r.output_ids.len(),
            secs,
            (r.output_ids.len() as f64) / secs,
            tel.startup_ms,
            rt.has_cublas(),
            rt.vram_used_bytes() >> 20,
            vhit_pct,
            tel.vcache_promotes,
            (tel.vcache_promote_us as f64) / 1000.0,
            skip_pct,
            (tel.gpu_trunk_us as f64) / 1000.0,
            (tel.gdp_us as f64) / 1000.0,
            (tel.attn_dsa_us as f64) / 1000.0,
            (tel.gpu_moe_us as f64) / 1000.0,
            (tel.cpu_moe_us as f64) / 1000.0,
            (tel.overlap_saved_us as f64) / 1000.0,
            (tel.head_us as f64) / 1000.0,
            (tel.mtp_draft_us as f64) / 1000.0,
            r.accepted_tokens,
            r.drafted_tokens,
        );
    }

    if let Some(cal_out) = calibrate_profile {
        let summary = calibrate::run_profile_calibration(
            &mut rt,
            &tok,
            Path::new(cal_out),
            calibrate_file.map(Path::new),
        )?;
        println!(
            "NEMOCHONK_CALIBRATE_PROFILE_OK path={} passages={} trunk_tokens={} mtp_tokens={} total_routing_samples={} min_layer_samples={} max_layer_samples={} secs={:.2}",
            cal_out,
            summary.passages,
            summary.trunk_tokens,
            summary.mtp_tokens,
            summary.total_routing_samples,
            summary.min_layer_samples,
            summary.max_layer_samples,
            summary.elapsed_secs,
        );
    }

    if let Some(passage_p) = dump_bf16_passage {
        let out_p = dump_bf16_out
            .ok_or_else(|| "--dump-bf16-passage requires --dump-bf16-out <path>".to_string())?;
        let ids = parse_passage_token_ids(Path::new(passage_p))?;
        rt.reset_slot(0)?;
        let mut f = File::create(out_p)
            .map_err(|e| format!("create bf16 logits file {out_p}: {e}"))?;
        let mut row_bytes = Vec::with_capacity(rt.vocab_size() * 2);
        for &tok_i in &ids {
            let tok_u = u32::try_from(tok_i)
                .map_err(|_| format!("negative passage token id {tok_i}"))?;
            let tr = rt.forward_token_with_trace(0, tok_u, false)?;
            row_bytes.clear();
            for &v in &tr.logits {
                row_bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            f.write_all(&row_bytes)
                .map_err(|e| format!("write bf16 logits file {out_p}: {e}"))?;
        }
        println!(
            "NEMOCHONK_BF16_DUMP_OK tokens={} vocab={} bytes={} out={}",
            ids.len(),
            rt.vocab_size(),
            ids.len().saturating_mul(rt.vocab_size()).saturating_mul(2),
            out_p
        );
    }

    if let Some(dump_p) = dump_expert_profile {
        rt.save_expert_profile(Path::new(dump_p))?;
        println!("NEMOCHONK_EXPERT_PROFILE_SAVED path={dump_p}");
    }

    Ok(())
}

const TEKKEN_SHORTLIST_MANDATORY_PREFIX: usize = 1_256;
const SHORTLIST_MAX_FILE_BYTES: u64 = 4 * 1024 * 1024;
const SHORTLIST_MAX_TOTAL_BYTES: u64 = 64 * 1024 * 1024;
const SHORTLIST_MAX_WALK_DEPTH: usize = 8;

fn collect_corpus_files_recursive(
    path: &Path,
    depth: usize,
    out: &mut Vec<PathBuf>,
) -> Result<(), String> {
    if depth > SHORTLIST_MAX_WALK_DEPTH {
        return Ok(());
    }
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("stat corpus path {}: {e}", path.display()))?;
    if meta.is_file() {
        if meta.len() > 0 && meta.len() <= SHORTLIST_MAX_FILE_BYTES {
            out.push(path.to_path_buf());
        }
        return Ok(());
    }
    if meta.is_dir() {
        let mut entries: Vec<PathBuf> = Vec::new();
        let rd = std::fs::read_dir(path)
            .map_err(|e| format!("read_dir corpus {}: {e}", path.display()))?;
        for entry_res in rd {
            let entry = entry_res
                .map_err(|e| format!("read_dir entry {}: {e}", path.display()))?;
            let fname = entry.file_name();
            let fname_s = fname.to_string_lossy();
            if fname_s.starts_with('.') || fname_s == "target" || fname_s == "__pycache__" {
                continue;
            }
            entries.push(entry.path());
        }
        entries.sort();
        for child in entries {
            collect_corpus_files_recursive(&child, depth + 1, out)?;
        }
    }
    Ok(())
}

fn run_build_shortlist(
    gguf_path: &Path,
    corpus_paths: &[String],
    target_size: usize,
    out_path: &Path,
) -> Result<(), String> {
    if corpus_paths.is_empty() {
        return Err("--build-shortlist requires at least one --corpus <path>".to_string());
    }
    let model = GgufModel::open(gguf_path)
        .map_err(|e| format!("open GGUF {}: {e}", gguf_path.display()))?;
    let tok = TekkenTokenizer::from_gguf(&model)?;
    let vocab_size = tok.vocab_size();
    if vocab_size == 0 {
        return Err("TekkenTokenizer vocab_size is 0".to_string());
    }
    if target_size < 64 || target_size > vocab_size {
        return Err(format!(
            "--size {target_size} out of range 64..={vocab_size}"
        ));
    }

    let mut files: Vec<PathBuf> = Vec::new();
    for raw_p in corpus_paths {
        collect_corpus_files_recursive(Path::new(raw_p), 0, &mut files)?;
    }
    files.sort();
    files.dedup();
    if files.is_empty() {
        return Err("no readable non-empty files found under --corpus paths".to_string());
    }

    let mut all_tokens: Vec<u32> = Vec::new();
    let mut total_bytes = 0u64;
    let mut used_files = 0usize;
    for fp in &files {
        if total_bytes >= SHORTLIST_MAX_TOTAL_BYTES {
            break;
        }
        let Ok(raw) = std::fs::read(fp) else {
            continue;
        };
        if raw.is_empty() || raw.iter().any(|&b| b == 0) {
            continue;
        }
        let Ok(text) = std::str::from_utf8(&raw) else {
            continue;
        };
        let encoded = tok.encode(text, false, false);
        for &tid in &encoded {
            if let Ok(u) = u32::try_from(tid) {
                if (u as usize) < vocab_size {
                    all_tokens.push(u);
                }
            }
        }
        total_bytes = total_bytes.saturating_add(raw.len() as u64);
        used_files = used_files.saturating_add(1);
    }

    if all_tokens.len() < 10 {
        return Err(format!(
            "corpus produced only {} tokens (need >= 10 UTF-8 tokens)",
            all_tokens.len()
        ));
    }

    let train_len = (all_tokens.len().saturating_mul(9) / 10).max(1);
    let train_slice = &all_tokens[..train_len];
    let heldout_slice = &all_tokens[train_len..];

    let mut counts = vec![0u64; vocab_size];
    for &id in train_slice {
        counts[id as usize] = counts[id as usize].saturating_add(1);
    }

    let mandatory = TEKKEN_SHORTLIST_MANDATORY_PREFIX
        .min(vocab_size)
        .min(target_size);
    let mut remaining: Vec<u32> = (mandatory as u32..vocab_size as u32).collect();
    remaining.sort_unstable_by(|&a, &b| {
        counts[b as usize]
            .cmp(&counts[a as usize])
            .then_with(|| a.cmp(&b))
    });

    let extra_needed = target_size.saturating_sub(mandatory);
    let mut shortlist: Vec<u32> = Vec::with_capacity(target_size);
    for id in 0..mandatory {
        shortlist.push(id as u32);
    }
    shortlist.extend_from_slice(&remaining[..extra_needed]);

    let mut in_shortlist = vec![false; vocab_size];
    for &id in &shortlist {
        in_shortlist[id as usize] = true;
    }

    let mut train_hits = 0u64;
    for &id in train_slice {
        if in_shortlist[id as usize] {
            train_hits = train_hits.saturating_add(1);
        }
    }
    let mut heldout_hits = 0u64;
    for &id in heldout_slice {
        if in_shortlist[id as usize] {
            heldout_hits = heldout_hits.saturating_add(1);
        }
    }
    let train_cov_pct = 100.0 * (train_hits as f64) / (train_slice.len().max(1) as f64);
    let heldout_cov_pct = 100.0 * (heldout_hits as f64) / (heldout_slice.len().max(1) as f64);

    let mut body = String::with_capacity(shortlist.len().saturating_mul(8).saturating_add(256));
    let _ = std::fmt::Write::write_fmt(
        &mut body,
        format_args!(
            "# tekken_shortlist vocab={} size={} mandatory={} files={} train_tokens={} heldout_tokens={} train_cov_pct={:.3} heldout_cov_pct={:.3}\n",
            vocab_size,
            shortlist.len(),
            mandatory,
            used_files,
            train_slice.len(),
            heldout_slice.len(),
            train_cov_pct,
            heldout_cov_pct
        ),
    );
    for &id in &shortlist {
        let _ = std::fmt::Write::write_fmt(&mut body, format_args!("{id}\n"));
    }
    let verified = parse_nemochonk_shortlist_text(&body, vocab_size)?;
    if verified != shortlist {
        return Err("shortlist round-trip verification mismatch".to_string());
    }
    let mut f = File::create(out_path)
        .map_err(|e| format!("create shortlist file {}: {e}", out_path.display()))?;
    f.write_all(body.as_bytes())
        .map_err(|e| format!("write shortlist file {}: {e}", out_path.display()))?;

    println!(
        "NEMOCHONK_SHORTLIST_OK size={} vocab={} mandatory={} files={} train_tokens={} heldout_tokens={} train_cov_pct={:.3} heldout_cov_pct={:.3} out={}",
        shortlist.len(),
        vocab_size,
        mandatory,
        used_files,
        train_slice.len(),
        heldout_slice.len(),
        train_cov_pct,
        heldout_cov_pct,
        out_path.display()
    );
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

    if args.build_shortlist {
        let Some(ref gguf_path) = args.gguf else {
            eprintln!("error: --build-shortlist requires --gguf <path>");
            return ExitCode::from(2);
        };
        let Some(ref out_path) = args.shortlist_out else {
            eprintln!("error: --build-shortlist requires --out <path>");
            return ExitCode::from(2);
        };
        if let Err(e) = run_build_shortlist(
            Path::new(gguf_path),
            &args.shortlist_corpus,
            args.shortlist_size,
            Path::new(out_path),
        ) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
        return ExitCode::SUCCESS;
    }

    if !args.kernel_self_test
        && !args.cpu_self_test
        && !args.lptune_probe
        && !args.check_determinism
        && !args.bench
        && args.gguf.is_none()
    {
        print_usage();
        return ExitCode::from(2);
    }

    if args.lptune_probe {
        if let Err(e) = lptune::run_lptune_and_dual_reality_probe(
            args.gguf.as_deref().map(Path::new),
            args.lora.as_deref().map(Path::new),
            args.cpu_fallback,
            args.dual_reality_alpha,
        ) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
        return ExitCode::SUCCESS;
    }

    if args.cpu_self_test {
        if let Err(e) = run_cpu_self_test() {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }

    if args.kernel_self_test {
        if let Err(e) = self_test::run_kernel_self_test(args.device_id) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }

    if let Some(gguf_path) = &args.gguf {
        if let Err(e) = run_gguf_and_oracle(
            Path::new(gguf_path),
            args.lora.as_deref(),
            args.lora_scale,
            args.decensor_basis.as_deref(),
            args.decensor_strength,
            args.decensor_mode,
            args.extract_decensor_basis,
            args.harmful_path.as_deref(),
            args.harmless_path.as_deref(),
            args.harmful_mode2_path.as_deref(),
            args.harmless_mode2_path.as_deref(),
            args.harmful_mode3_path.as_deref(),
            args.harmless_mode3_path.as_deref(),
            args.calib_path.as_deref(),
            args.shortlist_out.as_deref(),
            args.extract_rank,
            args.extract_strip_pcs,
            &args.extract_layers,
            args.extract_mode,
            args.extract_uncentered,
            args.ref_json.as_deref(),
            args.expert_profile.as_deref(),
            args.dump_expert_profile.as_deref(),
            args.calibrate_profile.as_deref(),
            args.calibrate_file.as_deref(),
            args.dump_bf16_passage.as_deref(),
            args.dump_bf16_out.as_deref(),
            args.check_determinism,
            args.bench,
            args.cpu_fallback,
            args.trunk_quant,
            args.trunk_q4k_head,
            args.arena_exclusive,
            args.cache_prior,
            args.mtp_shortlist_vocab,
            args.draft_shortlist.as_deref(),
            args.layer_major_prefill,
            args.miss_coexec,
            args.use_cuda_graphs,
            args.max_tokens,
            &WaveA9CliOpts {
                engram_graft_dir: args.engram_graft_dir.as_deref(),
                engram_file: args.engram_file.as_deref(),
                engram_donor_gguf: args.engram_donor_gguf.as_deref(),
                engram_alpha: args.engram_alpha,
                engram_tau: args.engram_tau,
                engram_smooth_temp: args.engram_smooth_temp,
                engram_shuffled_control: args.engram_shuffled_control,
                engram_shuffle_seed: args.engram_shuffle_seed,
                engram_stream_mask: args.engram_stream_mask,
                engram_window: args.engram_window,
                engram_think_bridge: args.engram_think_bridge,
                engram_cache_slots: args.engram_cache_slots,
                router_steer: args.router_steer.as_deref(),
                router_steer_strength: args.router_steer_strength,
                hugetlb_1g: args.hugetlb_1g,
                kv_grow: args.kv_grow,
            },
        ) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    } else if args.check_determinism
        || args.bench
        || args.dump_bf16_passage.is_some()
        || args.calibrate_profile.is_some()
    {
        eprintln!("error: --check-determinism, --bench, --calibrate-profile, and --dump-bf16-passage require --gguf <path>");
        return ExitCode::from(2);
    }

    ExitCode::SUCCESS
}
