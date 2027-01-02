#![forbid(unsafe_code)]

use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use ti_cpu::signal::install_shutdown_handler;
use ti_dsv41::config::DSV41_YOCO_MIN_KEEP;
use ti_dsv41::kv::DSV41_MAX_SPEC_M;
use ti_dsv41::runtime::{Dsv41Runtime, Dsv41RuntimeOptions};
use ti_format::gguf::GgufModel;
use ti_format::lora::validate_lora_scale;
use ti_format::ortho_proj::{
    validate_engram_alpha, validate_engram_tau, validate_proj_strength, OrthoProjBasis,
    OrthoProjMode,
};
use ti_format::router_steer::{validate_steer_strength, RouterSteerBias, RouterSteerSpace};
use ti_format::StrataFile;
use ti_glm53::config::{Glm53KvQuant, Glm53RuntimeConfig, Glm53Track};
use ti_glm53::gpu_runtime::spec_mtp::GLM53_MAX_MTP_K;
use ti_glm53::gpu_runtime::{Glm53GpuConfig, Glm53ModelSource};
use ti_hy4::dfly2::{DraftMode, DFLY_DEFAULT_MAX_K, DFLY_KMAX};
use ti_hy4::gguf::{DFly21QuantMode, Hy4GgufRuntimeConfig, Hy4GgufRuntimeOptions};
use ti_hy4::gpu_runtime::{GpuRuntimeOptions, DEFAULT_PREFILL_CHUNK};
use ti_hy4::Hy4GpuRuntime;
use ti_inkling2::config::{Inkling2KvQuant, Inkling2RuntimeConfig, INKLING2_VRAM_HARD_CAP_MIB};
use ti_kv::KvDtype;
use ti_moe::cassette::{
    validate_cassette_beta, validate_cassette_name, CassetteBiasTable, CassetteFile,
};
use ti_muse::config::{
    MuseKvQuant, MuseRuntimeConfig, DFLASH2_DEFAULT_BLOCK_SIZE, MUSE_VRAM_TARGET_CAP_MIB,
};
use ti_nemochonk::config::{
    NemoChonkCachePriorMode, NemoChonkEngramConfig, NemoChonkKvQuant, NemoChonkRuntimeConfig,
    NemoChonkTrunkQuant, NemoChonkVariant, NEMOCHONK_MTP_MAX_DEPTH,
};
use ti_qwen4::config::{Qwen4KvQuant, Qwen4RuntimeConfig, Qwen4Variant, MAX_DFLASH2_K};
use ti_qwen4::runtime::{Qwen4Engine, DECODE_BATCH_MAX, PREFILL_CHUNK_MAX};
use ti_sched::{
    MockModelRunner, SchedulerConfig, CONTRASTIVE_BETA_MAX, DEFAULT_THINK_WRAP_FRAC,
};
use ti_server::dsv41_runner::Dsv41ModelRunner;
use ti_server::glm53_runner::Glm53ModelRunner;
use ti_server::http::{
    serve, EngineHandle, ServerCassetteConfig, ServerConfig, ServerEngramConfig, ServerLoraConfig,
    ServerOrthoProjConfig, ServerRouterSteerConfig, MAX_ENGINE_QUEUE,
};
use ti_server::hy4_gguf_runner::Hy4GgufModelRunner;
use ti_server::inkling2_runner::Inkling2ModelRunner;
use ti_server::muse_runner::MuseModelRunner;
use ti_server::nemochonk_runner::NemoChonkModelRunner;
use ti_server::qwen4_runner::Qwen4ModelRunner;
use ti_server::tokenizer::{ChatDialect, Hy4Tokenizer, HY4_EOS_ID, HY4_THINK_CLOSE_ID};

fn print_help() {
    println!(
        "ti-server — Zero-dependency inference server (sm_75 + AVX-512 VNNI + fsdax)\n\
         \n\
         USAGE:\n\
           ti-server --strata <PATH> [OPTIONS]\n\
           ti-server --hy4-gguf <PATH> [--hy4-engram <PATH>] [--hy4-dfly21 <PATH>] [OPTIONS]\n\
           ti-server --gguf <PATH> [OPTIONS]\n\
           ti-server --qwen4-gguf <PATH> [OPTIONS]\n\
           ti-server --glm53-exlr8 <MANIFEST> [OPTIONS]\n\
           ti-server --glm53-exl3 <DIR> [OPTIONS]\n\
           ti-server --glm53-gguf <PATH> [OPTIONS]\n\
           ti-server --nemochonk-gguf <PATH> [OPTIONS]\n\
           ti-server --muse-gguf <PATH> [--dflash2-gguf <PATH>] [OPTIONS]\n\
           ti-server --inkling2-gguf <PATH> [--inkling2-dspark-gguf <PATH>] [OPTIONS]\n\
           ti-server --mock [--host 127.0.0.1] [--port 8080]\n\
           ti-server (--strata <P> | --gguf <P> | --qwen4-gguf <P> | --glm53-exlr8 <M> | --glm53-exl3 <D> | --nemochonk-gguf <P> | --muse-gguf <P> | --inkling2-gguf <P> | --tokenizer-dir <D>) --verify-tokenizer <TEXT>\n\
           ti-server --gguf <PATH> --record-profile-corpus <TXT> --record-expert-profile <OUT>\n\
         \n\
         OPTIONS:\n\
           --strata <PATH>             Path to Hy4-Flash .strata v1.0 container\n\
           --hy4-gguf <PATH>           Path to Hy4.1-flash (hy_v4_flash) GGUF shard 1\n\
           --hy4-engram <PATH>         Path to Hy4.1-flash Engram GGUF shard 2 (IQ4_NL/F8_E4M3/Q8_0/BF16)\n\
           --hy4-dfly21 <PATH>         Path to Hy4.1-flash DFly2.1 (.gguf or .safetensors)\n\
           --dfly21-quant <MODE>       DFly2.1 quant mode: auto|q8_0|q4_0|native (default: auto)\n\
           --gguf <PATH>               Path to GGUF (auto-detects DeepSeek-V4.1 / hy_v4_flash / qwen4exp / glm-dsa / glm5-next / nemochonk / muse-glimmer / inkling2_loop)\n\
           --qwen4-gguf <PATH>         Path to Qwen3.8 / Qwen4 (qwen4exp) GGUF shard 1\n\
           --glm53-exlr8 <MANIFEST>    Path to GLM-5.3 EXLR8 JSON or QAT safetensors manifest\n\
           --glm53-model-dir <DIR>     Explicit model root dir for --glm53-exlr8 (default: inferred from manifest)\n\
           --glm53-exl3 <DIR>          Path to GLM-5.3 standard EXL3 safetensors directory (e.g. Krishando mixed-K)\n\
           --glm53-gguf <PATH>         Path to GLM-5.3 (glm-dsa / glm5-next) GGUF shard 1\n\
           --glm53-track <TRACK>       GLM-5.3 track (glm53-exlr8-bit332|glm53-exlr8-up1|glm53-exlr8-hxh|glm53-exl3-mixedk|glm53-iq2xxs|glm53-flash-iq3s)\n\
           --nemochonk-gguf <PATH>     Path to NemoChonk (Mistral 5 Nano-95B / Flash-422B) MXFP4 GGUF\n\
           --nemochonk-cpu-fallback    Force CPU fallback runtime for NemoChonk\n\
           --muse-gguf <PATH>          Path to Muse-Glimmer-1.5-30B GGUF\n\
           --dflash2-gguf <PATH>       Path to official Muse DFlash-2 Q4_0 GGUF\n\
           --muse-cpu-fallback         Force CPU fallback runtime for Muse-Glimmer\n\
           --inkling2-gguf <PATH>      Path to Inkling-2-Mini (inkling2_loop) GGUF\n\
           --inkling2-dspark-gguf <P>  Optional path to Inkling-2-Mini DSpark drafter GGUF\n\
           --inkling2-cpu-fallback     Force CPU fallback runtime for Inkling-2-Mini\n\
           --draft-shortlist <PATH>    Optional corpus-ranked token-ID shortlist file for DeepSeek-V4.1 DSpark / NemoChonk MTP-3 LM-head\n\
           --extra-shard-dir <DIR>     Additional Optane shard search dir (repeatable, e.g. /optane/models/glm53-exlr8)\n\
           --tokenizer-dir <DIR>       HuggingFace tokenizer dir/file override (tokenizer.json + tokenizer_config.json)\n\
           --glm53-cpu-fallback        Force CPU fallback runtime for GLM-5.3\n\
           --engram <PATH>             Optional Optane fsdax Engram shard path (Hy4)\n\
           --dsv41-engram <PATH>       Optional standalone DeepSeek-V4.1 Engram GGUF shard path (or TI_DSV41_ENGRAM_GGUF)\n\
           --model-id <NAME>           Served model id (default: hy4-flash / deepseek-v4.1-flash / qwen3.8-flash-next / qwen4-35b-a3b / glm-5.3 / nemochonk-nano-95b)\n\
           --host <ADDR>               Bind host (default: 127.0.0.1)\n\
           --port <PORT>               Bind port (default: 8080)\n\
           --vram-experts-mib <MIB>    Hot MoE experts pinned in VRAM (Hy4 default: 11264, GGUF/GLM-5.3: auto)\n\
           --vram-cap-mib <MIB>        Hard VRAM budget cap in MiB for GLM-5.3 (default: 21504)\n\
           --max-kv-tokens <N>         KV capacity (default: 32768)\n\
           --max-context <N>           Max context length (Qwen4/QFN override, e.g. 262144 or 524288)\n\
           --max-slots <N>             Max concurrent continuous-batch slots (Hy4: 16; GGUF: 1)\n\
           --kv-q8                     Use Q8_0 KV cache (Hy4 default: on)\n\
           --kv-fp16                   Use Fp16 KV cache (Hy4/Qwen4)\n\
           --kv-quant <int8|q8_0|f16>  Qwen4/QFN QSA KV quantization (>= 8-bit required)\n\
           --kv-rot / --no-kv-rot      Lossless FWHT-256 Qwen4/QFN KV rotation before >=8-bit quant (default: off)\n\
           --kv-grow / --no-kv-grow    Elastic VMM Qwen4/QFN & NemoChonk KV growth so spare VRAM feeds vcache (default: on)\n\
           --hc-q8 / --no-hc-q8        Quantize Qwen4/QFN BF16 hyper-connection weights to Q8_0 (default: on)\n\
           --trunk-q8 / --no-trunk-q8  Quantize NemoChonk BF16 dense trunk & lm_head to Q8_0 at load (default: off)\n\
           --trunk-q4k                 Quantize NemoChonk dense trunk to Q4_K (keeps head/latent/eh_proj in Q8_0)\n\
           --trunk-q4k-head            Also quantize NemoChonk head/latent/eh_proj to Q4_K (opt-in)\n\
           --arena-excl / --no-arena-excl  NemoChonk exclusive VRAM vs Zone-A expert storage\n\
           --cache-prior <auto|off|2/2>  NemoChonk Flash Optane cache-prior routing mode (default: auto)\n\
           --mtp-shortlist <N>         NemoChonk MTP-3 draft-only contiguous prefix shortlist vocab (0=full, or >=64)\n\
           --layer-major-prefill       Enable NemoChonk / DeepSeek-V4.1 layer-major span prefill\n\
           --miss-coexec               Enable NemoChonk PCIe+CPU MoE miss co-execution for m >= 2 (opt-in)\n\
           --lora <PATH>               Optional live GGUF LoRA adapter (NemoChonk / DeepSeek-V4.1 r<=8; Muse-Glimmer r<=32)\n\
           --lora-alias <NAME>         Served model alias enabling LoRA (default: <model-id>-uncensored)\n\
           --lora-default-scale <F32>  Default LoRA scale for --lora-alias requests (default: 1.0, range 0.0..=2.0)\n\
           --lora-include-experts      Attempt loading 3D routed-expert LoRA tensors (DeepSeek-V4.1; default: skip)\n\
           --contrastive-beta <F32>    Default free drafter contrastive decoding beta (default: 0.0, range 0.0..=10.0)\n\
           --decensor-basis <PATH>     Optional live half-space ortho_proj GGUF basis (DeepSeek-V4.1 / NemoChonk / Muse / Hy4.1-flash)\n\
           --decensor-alias <NAME>     Served model alias enabling --decensor-basis (default: <model-id>-decensored)\n\
           --decensor-default-strength <F32>  Default decensor strength for --decensor-alias (default: 1.0, range 0.0..=2.0)\n\
           --decensor-mode <half|full> Override ortho_proj mode (half_space|full_space; default: basis GGUF metadata)\n\
           --combo-alias <NAME>        Served alias enabling LoRA + decensor together (default: <model-id>-uncensored-decensored)\n\
           --engram-graft-dir <DIR>    Optional NemoSand Layer-1 Engram adapter dir (NemoChonk)\n\
           --engram-file <PATH>        Donor DSv4.1 Q8_0 Engram GGUF file (required with --engram-graft-dir)\n\
           --engram-donor-gguf <PATH>  Donor DSv4.1 shard-1 GGUF vocab/metadata file (required with --engram-graft-dir)\n\
           --engram-alpha <F32>        Default NemoSand injection alpha in 0.0..=2.0 (default: 0.80)\n\
           --engram-tau <F32>          Post-sigmoid hard gate threshold tau in 0.0..=1.0 (default: 0.05)\n\
           --engram-shuffled-control   Enable deterministic SplitMix64 within-bucket negative control\n\
           --engram-shuffle-seed <U64> Seed for --engram-shuffled-control (default: 42)\n\
           --engram-stream-mask <S>    3-stream post-sigmoid mask s0,s1,s2 (default: 0,0,1)\n\
           --engram-window <N>         Causal recipient suffix window 1..=64 (default: 8)\n\
           --engram-alias <NAME>       Served model alias activating NemoSand (default: <model-id>-engram)\n\
           --engram-default-on         Activate NemoSand on base <model-id> alias by default (default: off)\n\
           --router-steer <PATH>       Optional zero-FLOP SteerMoE router_steer GGUF (DeepSeek-V4.1 / NemoChonk / Hy4.1-flash)\n\
           --router-steer-strength <F> Default router steer strength in 0.0..=10.0 (default: GGUF metadata / 1.0)\n\
           --router-steer-alias <NAME> Served model alias activating SteerMoE (default: <model-id>-steered)\n\
           --router-steer-default-on   Activate SteerMoE on base <model-id> alias by default (default: off)\n\
           --cassette <[NAME=]PATH>    Optional in-RAM TICASST1/QWEN4PT1 router bias cassette (DeepSeek-V4.1, repeatable)\n\
           --cassette-beta <F32>       Default cassette router bias scale in -10.0..=10.0 (default: 1.0)\n\
           --cassette-default-on       Activate loaded cassette on requests without explicit cassette field (default: off)\n\
           --yoco-keep <N>             Opt-in DeepSeek-V4.1 YOCO L20 compaction tail tokens (0=off or >=128; e.g. 140)\n\
           --decode-pcie-auto          Auto-balance Qwen4/QFN decode miss PCIe vs CPU split (default: on)\n\
           --no-decode-pcie-auto       Disable Qwen4/QFN decode miss PCIe auto-balancing\n\
           --dsa-kv-host               Keep Hy4 DSA KV in Zone-B host-mapped UVA RAM (saves VRAM at >=256K)\n\
           --qsa-kv-host               Keep Qwen4/QFN QSA KV in Zone-B host-mapped UVA RAM (384K-1M zero-YaRN)\n\
           --mtp-draft-len <N>         Qwen4 MTP / suffix spec draft depth 0..=7 (default: 3; 0 disables)\n\
           --dflash2 <PATH>            Path to Qwen4/QFN DFlash2 drafter pack directory/file\n\
           --dflash2-max-k <N>         Max Qwen4/QFN DFlash2 draft depth 0..=7 (default: 7)\n\
           --fp16-act                  Use quantized FP16 activation GEMV path (Hy4 default: on)\n\
           --fp32-act                  Disable FP16 activation GEMV (Hy4)\n\
           --mmap-experts              Stream experts via mmap instead of preloading (Hy4 default: on)\n\
           --preload-experts           Preload all MoE experts into DDR4 (Hy4)\n\
           --threads <N>               Cascade Lake MoE worker threads (default: 12)\n\
           --prefill-chunk <N>         Max batched prefill chunk size (Hy4: 2048, GGUF: 4096)\n\
           --prefill-cpu-frac <F32>    Fraction of prefill misses kept on CPU (Hy4 default: 0.75)\n\
           --prefill-pcie-frac <F32>   Fraction of prefill misses streamed over PCIe (GGUF default: 0.40)\n\
           --no-cuda-graphs            Disable decode CUDA Graph capture\n\
           --vcache-frac <F32>         Fraction of VRAM expert budget used as adaptive vcache (Hy4: 0.35, 0.0..=0.98)\n\
           --vcache-decay <F64>        Vcache EMA decay per step (Hy4 default: 0.992)\n\
           --vcache-max-swaps <N>      Max vcache swaps per layer per step (default: 2, range 0..=512)\n\
           --pcie-miss-frac <F32>      Fraction of decode misses computed over PCIe (Hy4)\n\
           --moe-act <q8|hi>           MoE activation precision: q8 (1-term) or hi (2-term, Hy4 default)\n\
           --draft <off|dfly2|dfly21>  Speculative decoder mode (Hy4 default: off)\n\
           --dfly-max-k <N>            Max DFly2 draft depth 1..=7 (default: 3)\n\
           --dfly-conf <F32>           DFly2 early-stop confidence threshold (default: 0.30)\n\
           --think-wrap-frac <F32>     Near-cap soft </think> budget fraction (default: 0.80; 0.0 disables)\n\
           --expert-profile <PATH>     Load TIEXPROF histogram to rank VRAM experts\n\
           --record-expert-profile <P> Save TIEXPROF routing histogram during serving / corpus pass\n\
           --record-profile-corpus <F> Tokenize UTF-8 corpus file with GGUF, profile experts, save & exit\n\
           --verify-tokenizer <TEXT>   Print BPE encode/decode self-check and exit\n\
           --mock                      Run mock CPU scheduler (for tests without GPU/model)\n\
           -h, --help                  Show this help"
    );
}

fn req_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("{flag} requires a value"))
}

fn parse_arg<T: FromStr>(args: &[String], i: &mut usize, flag: &str) -> Result<T, String> {
    let raw = req_arg(args, i, flag)?;
    raw.parse::<T>()
        .map_err(|_| format!("invalid {flag}: '{raw}'"))
}

fn parse_finite_f32(args: &[String], i: &mut usize, flag: &str) -> Result<f32, String> {
    let v: f32 = parse_arg(args, i, flag)?;
    if !v.is_finite() {
        return Err(format!("{flag} must be finite"));
    }
    Ok(v)
}

fn parse_finite_f64(args: &[String], i: &mut usize, flag: &str) -> Result<f64, String> {
    let v: f64 = parse_arg(args, i, flag)?;
    if !v.is_finite() {
        return Err(format!("{flag} must be finite"));
    }
    Ok(v)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum CliDraftMode {
    #[default]
    Off,
    Dfly2,
    Dfly21,
}

impl CliDraftMode {
    fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Ok(Self::Off),
            "dfly2" | "dflash2" => Ok(Self::Dfly2),
            "dfly21" | "dfly2.1" => Ok(Self::Dfly21),
            other => Err(format!(
                "unknown --draft mode '{other}' (expected off|dfly2|dfly21)"
            )),
        }
    }
}

#[derive(Clone, Debug)]
enum ModelTarget {
    Mock,
    Strata(PathBuf),
    Hy4Gguf(PathBuf),
    GgufAuto(PathBuf),
    Qwen4Gguf(PathBuf),
    Glm53Exlr8(PathBuf),
    Glm53Exl3(PathBuf),
    Glm53Gguf(PathBuf),
    NemoChonkGguf(PathBuf),
    MuseGguf(PathBuf),
    Inkling2Gguf(PathBuf),
}

#[derive(Clone, Debug)]
enum ResolvedModelTarget {
    Mock,
    Strata(PathBuf),
    Hy4Gguf {
        path: PathBuf,
        tokenizer_dir: Option<PathBuf>,
    },
    Dsv41Gguf(PathBuf),
    Qwen4Gguf(PathBuf),
    Glm53 {
        source: Glm53ModelSource,
        default_track: Glm53Track,
        default_model_id: &'static str,
        tokenizer_dir: Option<PathBuf>,
    },
    NemoChonkGguf(PathBuf),
    MuseGguf(PathBuf),
    Inkling2Gguf(PathBuf),
}

fn infer_exlr8_model_dir(manifest: &Path, explicit: Option<PathBuf>) -> PathBuf {
    if let Some(dir) = explicit {
        return dir;
    }
    if let Some(parent) = manifest.parent() {
        if parent.file_name().and_then(|n| n.to_str()) == Some("manifests") {
            if let Some(root) = parent.parent() {
                if !root.as_os_str().is_empty() {
                    return root.to_path_buf();
                }
            }
        }
        if !parent.as_os_str().is_empty() {
            return parent.to_path_buf();
        }
    }
    PathBuf::from(".")
}

fn infer_exlr8_default_track(manifest: &Path) -> Glm53Track {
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

fn set_model_target(slot: &mut Option<ModelTarget>, next: ModelTarget) -> Result<(), (i32, String)> {
    match (&slot, &next) {
        (None, _)
        | (Some(ModelTarget::Mock), ModelTarget::Mock)
        | (Some(ModelTarget::Strata(_)), ModelTarget::Strata(_))
        | (Some(ModelTarget::Hy4Gguf(_)), ModelTarget::Hy4Gguf(_))
        | (Some(ModelTarget::GgufAuto(_)), ModelTarget::GgufAuto(_))
        | (Some(ModelTarget::Qwen4Gguf(_)), ModelTarget::Qwen4Gguf(_))
        | (Some(ModelTarget::Glm53Exlr8(_)), ModelTarget::Glm53Exlr8(_))
        | (Some(ModelTarget::Glm53Exl3(_)), ModelTarget::Glm53Exl3(_))
        | (Some(ModelTarget::Glm53Gguf(_)), ModelTarget::Glm53Gguf(_))
        | (Some(ModelTarget::NemoChonkGguf(_)), ModelTarget::NemoChonkGguf(_))
        | (Some(ModelTarget::MuseGguf(_)), ModelTarget::MuseGguf(_))
        | (Some(ModelTarget::Inkling2Gguf(_)), ModelTarget::Inkling2Gguf(_)) => {
            *slot = Some(next);
            Ok(())
        }
        (Some(ModelTarget::Mock), _) | (_, ModelTarget::Mock) => Err((
            2,
            "--mock is mutually exclusive with --strata, --hy4-gguf, --gguf, --qwen4-gguf, --glm53-exlr8, --glm53-exl3, --glm53-gguf, --nemochonk-gguf, --muse-gguf, and --inkling2-gguf".to_string(),
        )),
        _ => Err((
            2,
            "--strata, --hy4-gguf, --gguf, --qwen4-gguf, --glm53-exlr8, --glm53-exl3, --glm53-gguf, --nemochonk-gguf, --muse-gguf, and --inkling2-gguf are mutually exclusive".to_string(),
        )),
    }
}

fn run() -> Result<(), (i32, String)> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_target: Option<ModelTarget> = None;
    let mut engram_path: Option<PathBuf> = None;
    let mut hy4_engram_path: Option<PathBuf> = None;
    let mut hy4_dfly21_path: Option<PathBuf> = None;
    let mut dfly21_quant_override: Option<DFly21QuantMode> = None;
    let mut dsv41_engram_path: Option<PathBuf> = None;
    let mut model_id_override: Option<String> = None;
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut vram_experts_mib: Option<usize> = None;
    let mut vram_cap_mib: Option<usize> = None;
    let mut max_kv_tokens: usize = 32768;
    let mut max_kv_tokens_explicit = false;
    let mut max_context_override: Option<usize> = None;
    let mut max_slots: Option<usize> = None;
    let mut kv_dtype = KvDtype::Q8;
    let mut kv_quant_override: Option<Qwen4KvQuant> = None;
    let mut glm53_kv_quant_override: Option<Glm53KvQuant> = None;
    let mut nemochonk_kv_quant_override: Option<NemoChonkKvQuant> = None;
    let mut muse_kv_quant_override: Option<MuseKvQuant> = None;
    let mut inkling2_kv_quant_override: Option<Inkling2KvQuant> = None;
    let mut glm53_model_dir: Option<PathBuf> = None;
    let mut glm53_track_override: Option<Glm53Track> = None;
    let mut extra_shard_dirs: Vec<PathBuf> = Vec::new();
    let mut tokenizer_dir: Option<PathBuf> = None;
    let mut glm53_cpu_fallback = false;
    let mut nemochonk_cpu_fallback = false;
    let mut muse_cpu_fallback = false;
    let mut inkling2_cpu_fallback = false;
    let mut inkling2_dspark_path: Option<PathBuf> = None;
    let mut draft_shortlist_path: Option<PathBuf> = None;
    let mut hc_q8_override: Option<bool> = None;
    let mut trunk_quant_override: Option<NemoChonkTrunkQuant> = None;
    let mut trunk_q4k_head = false;
    let mut arena_exclusive_override: Option<bool> = None;
    let mut cache_prior_override: Option<NemoChonkCachePriorMode> = None;
    let mut mtp_shortlist_override: Option<usize> = None;
    let mut layer_major_prefill = false;
    let mut miss_coexec = false;
    let mut kv_rot_override: Option<bool> = None;
    let mut kv_grow_override: Option<bool> = None;
    let mut decode_pcie_auto_override: Option<bool> = None;
    let mut dsa_kv_host = false;
    let mut qsa_kv_host: Option<bool> = None;
    let mut mtp_draft_len: Option<usize> = None;
    let mut dflash2_path: Option<PathBuf> = None;
    let mut dflash2_max_k: Option<usize> = None;
    let mut fp16_act = true;
    let mut mmap_experts = true;
    let mut threads: usize = 12;
    let mut threads_explicit: Option<usize> = None;
    let mut prefill_chunk: Option<usize> = None;
    let mut prefill_cpu_frac: f32 = 0.75;
    let mut prefill_pcie_frac: Option<f32> = None;
    let mut use_cuda_graphs: bool = true;
    let mut cuda_graphs_explicit: Option<bool> = None;
    let mut vcache_frac: f32 = 0.35;
    let mut vcache_frac_explicit: Option<f32> = None;
    let mut vcache_decay: f64 = 0.992;
    let mut vcache_decay_explicit: Option<f64> = None;
    let mut vcache_max_swaps: usize = 2;
    let mut vcache_max_swaps_explicit: Option<usize> = None;
    let mut pcie_miss_frac: f32 = -1.0;
    let mut moe_hi: bool = true;
    let mut cli_draft_mode = CliDraftMode::Off;
    let mut dfly_max_k: usize = DFLY_DEFAULT_MAX_K;
    let mut dfly_max_k_explicit: Option<usize> = None;
    let mut dfly_conf: f32 = 0.30;
    let mut dfly_conf_explicit: Option<f32> = None;
    let mut think_wrap_frac: f32 = DEFAULT_THINK_WRAP_FRAC;
    let mut expert_profile: Option<PathBuf> = None;
    let mut record_expert_profile: Option<PathBuf> = None;
    let mut record_profile_corpus: Option<PathBuf> = None;
    let mut lora_path: Option<PathBuf> = None;
    let mut lora_alias: Option<String> = None;
    let mut lora_default_scale: f32 = 1.0;
    let mut lora_include_experts = false;
    let mut contrastive_beta: f32 = 0.0;
    let mut decensor_basis_path: Option<PathBuf> = None;
    let mut decensor_alias: Option<String> = None;
    let mut decensor_default_strength: Option<f32> = None;
    let mut decensor_mode_override: Option<OrthoProjMode> = None;
    let mut combo_alias: Option<String> = None;
    let mut engram_graft_dir: Option<PathBuf> = None;
    let mut engram_file: Option<PathBuf> = None;
    let mut engram_donor_gguf: Option<PathBuf> = None;
    let mut engram_alpha: Option<f32> = None;
    let mut engram_tau: Option<f32> = None;
    let mut engram_shuffled_control = false;
    let mut engram_shuffle_seed: Option<u64> = None;
    let mut engram_stream_mask: Option<[f32; 3]> = None;
    let mut engram_window: Option<usize> = None;
    let mut engram_alias: Option<String> = None;
    let mut engram_default_on = false;
    let mut router_steer_path: Option<PathBuf> = None;
    let mut router_steer_strength: Option<f32> = None;
    let mut router_steer_alias: Option<String> = None;
    let mut router_steer_default_on = false;
    let mut cassette_specs: Vec<(Option<String>, PathBuf)> = Vec::new();
    let mut cassette_beta_override: Option<f32> = None;
    let mut cassette_default_on = false;
    let mut yoco_keep_override: Option<usize> = None;
    let mut verify_tok: Option<String> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            "--strata" => {
                let p = PathBuf::from(req_arg(&args, &mut i, "--strata").map_err(|e| (2, e))?);
                set_model_target(&mut model_target, ModelTarget::Strata(p))?;
            }
            "--hy4-gguf" => {
                let p = PathBuf::from(req_arg(&args, &mut i, "--hy4-gguf").map_err(|e| (2, e))?);
                set_model_target(&mut model_target, ModelTarget::Hy4Gguf(p))?;
            }
            "--hy4-engram" => {
                hy4_engram_path = Some(PathBuf::from(
                    req_arg(&args, &mut i, "--hy4-engram").map_err(|e| (2, e))?,
                ));
            }
            "--hy4-dfly21" => {
                hy4_dfly21_path = Some(PathBuf::from(
                    req_arg(&args, &mut i, "--hy4-dfly21").map_err(|e| (2, e))?,
                ));
            }
            "--dfly21-quant" => {
                let raw = req_arg(&args, &mut i, "--dfly21-quant").map_err(|e| (2, e))?;
                dfly21_quant_override = Some(DFly21QuantMode::parse(raw).map_err(|e| (2, e))?);
            }
            "--gguf" => {
                let p = PathBuf::from(req_arg(&args, &mut i, "--gguf").map_err(|e| (2, e))?);
                set_model_target(&mut model_target, ModelTarget::GgufAuto(p))?;
            }
            "--qwen4-gguf" => {
                let p = PathBuf::from(req_arg(&args, &mut i, "--qwen4-gguf").map_err(|e| (2, e))?);
                set_model_target(&mut model_target, ModelTarget::Qwen4Gguf(p))?;
            }
            "--glm53-exlr8" => {
                let p =
                    PathBuf::from(req_arg(&args, &mut i, "--glm53-exlr8").map_err(|e| (2, e))?);
                set_model_target(&mut model_target, ModelTarget::Glm53Exlr8(p))?;
            }
            "--glm53-model-dir" => {
                glm53_model_dir = Some(PathBuf::from(
                    req_arg(&args, &mut i, "--glm53-model-dir").map_err(|e| (2, e))?,
                ));
            }
            "--glm53-exl3" => {
                let p = PathBuf::from(req_arg(&args, &mut i, "--glm53-exl3").map_err(|e| (2, e))?);
                set_model_target(&mut model_target, ModelTarget::Glm53Exl3(p))?;
            }
            "--glm53-gguf" => {
                let p = PathBuf::from(req_arg(&args, &mut i, "--glm53-gguf").map_err(|e| (2, e))?);
                set_model_target(&mut model_target, ModelTarget::Glm53Gguf(p))?;
            }
            "--glm53-track" => {
                let raw = req_arg(&args, &mut i, "--glm53-track").map_err(|e| (2, e))?;
                glm53_track_override = Some(Glm53Track::parse(raw).map_err(|e| (2, e))?);
            }
            "--nemochonk-gguf" => {
                let p =
                    PathBuf::from(req_arg(&args, &mut i, "--nemochonk-gguf").map_err(|e| (2, e))?);
                set_model_target(&mut model_target, ModelTarget::NemoChonkGguf(p))?;
            }
            "--nemochonk-cpu-fallback" => nemochonk_cpu_fallback = true,
            "--muse-gguf" => {
                let p = PathBuf::from(req_arg(&args, &mut i, "--muse-gguf").map_err(|e| (2, e))?);
                set_model_target(&mut model_target, ModelTarget::MuseGguf(p))?;
            }
            "--muse-cpu-fallback" => muse_cpu_fallback = true,
            "--inkling2-gguf" => {
                let p =
                    PathBuf::from(req_arg(&args, &mut i, "--inkling2-gguf").map_err(|e| (2, e))?);
                set_model_target(&mut model_target, ModelTarget::Inkling2Gguf(p))?;
            }
            "--inkling2-dspark-gguf" => {
                inkling2_dspark_path = Some(PathBuf::from(
                    req_arg(&args, &mut i, "--inkling2-dspark-gguf").map_err(|e| (2, e))?,
                ));
            }
            "--inkling2-cpu-fallback" => inkling2_cpu_fallback = true,
            "--draft-shortlist" => {
                draft_shortlist_path = Some(PathBuf::from(
                    req_arg(&args, &mut i, "--draft-shortlist").map_err(|e| (2, e))?,
                ));
            }
            "--extra-shard-dir" => {
                extra_shard_dirs.push(PathBuf::from(
                    req_arg(&args, &mut i, "--extra-shard-dir").map_err(|e| (2, e))?,
                ));
            }
            "--tokenizer-dir" => {
                tokenizer_dir = Some(PathBuf::from(
                    req_arg(&args, &mut i, "--tokenizer-dir").map_err(|e| (2, e))?,
                ));
            }
            "--glm53-cpu-fallback" => glm53_cpu_fallback = true,
            "--engram" => {
                engram_path = Some(PathBuf::from(
                    req_arg(&args, &mut i, "--engram").map_err(|e| (2, e))?,
                ));
            }
            "--dsv41-engram" => {
                dsv41_engram_path = Some(PathBuf::from(
                    req_arg(&args, &mut i, "--dsv41-engram").map_err(|e| (2, e))?,
                ));
            }
            "--model-id" => {
                model_id_override = Some(
                    req_arg(&args, &mut i, "--model-id")
                        .map_err(|e| (2, e))?
                        .to_string(),
                );
            }
            "--host" => {
                host = req_arg(&args, &mut i, "--host")
                    .map_err(|e| (2, e))?
                    .to_string();
            }
            "--port" => {
                port = parse_arg(&args, &mut i, "--port").map_err(|e| (2, e))?;
            }
            "--vram-experts-mib" => {
                vram_experts_mib = Some(
                    parse_arg(&args, &mut i, "--vram-experts-mib").map_err(|e| (2, e))?,
                );
            }
            "--vram-cap-mib" => {
                vram_cap_mib = Some(parse_arg(&args, &mut i, "--vram-cap-mib").map_err(|e| (2, e))?);
            }
            "--max-kv-tokens" => {
                max_kv_tokens =
                    parse_arg(&args, &mut i, "--max-kv-tokens").map_err(|e| (2, e))?;
                max_kv_tokens_explicit = true;
            }
            "--max-context" => {
                max_context_override =
                    Some(parse_arg(&args, &mut i, "--max-context").map_err(|e| (2, e))?);
            }
            "--max-slots" => {
                max_slots = Some(parse_arg(&args, &mut i, "--max-slots").map_err(|e| (2, e))?);
            }
            "--kv-q8" => {
                kv_dtype = KvDtype::Q8;
                glm53_kv_quant_override = Some(Glm53KvQuant::Q8_0);
                nemochonk_kv_quant_override = Some(NemoChonkKvQuant::Q8_0);
                muse_kv_quant_override = Some(MuseKvQuant::Q8_0);
                inkling2_kv_quant_override = Some(Inkling2KvQuant::Q8_0);
            }
            "--kv-fp16" => {
                kv_dtype = KvDtype::Fp16;
                kv_quant_override = Some(Qwen4KvQuant::F16);
                glm53_kv_quant_override = Some(Glm53KvQuant::F16);
                nemochonk_kv_quant_override = Some(NemoChonkKvQuant::F16);
                muse_kv_quant_override = Some(MuseKvQuant::F16);
                inkling2_kv_quant_override = Some(Inkling2KvQuant::Fp16);
            }
            "--kv-quant" => {
                let raw = req_arg(&args, &mut i, "--kv-quant").map_err(|e| (2, e))?;
                let parsed = Qwen4KvQuant::parse(raw).ok_or_else(|| {
                    (
                        2,
                        format!(
                            "invalid --kv-quant '{raw}' (expected int8|q8_0|f16; >= 8-bit required)"
                        ),
                    )
                })?;
                kv_quant_override = Some(parsed);
                glm53_kv_quant_override = Some(Glm53KvQuant::parse(raw).map_err(|e| (2, e))?);
                nemochonk_kv_quant_override =
                    Some(NemoChonkKvQuant::parse(raw).map_err(|e| (2, e))?);
                muse_kv_quant_override = Some(MuseKvQuant::parse(raw).map_err(|e| (2, e))?);
                inkling2_kv_quant_override = Some(Inkling2KvQuant::parse(raw).map_err(|e| (2, e))?);
            }
            "--hc-q8" => hc_q8_override = Some(true),
            "--no-hc-q8" => hc_q8_override = Some(false),
            "--trunk-q8" => trunk_quant_override = Some(NemoChonkTrunkQuant::Q8_0),
            "--no-trunk-q8" => trunk_quant_override = Some(NemoChonkTrunkQuant::Bf16),
            "--trunk-q4k" => trunk_quant_override = Some(NemoChonkTrunkQuant::Q4K),
            "--trunk-q4k-head" => trunk_q4k_head = true,
            "--arena-excl" => arena_exclusive_override = Some(true),
            "--no-arena-excl" => arena_exclusive_override = Some(false),
            "--cache-prior" => {
                let raw = req_arg(&args, &mut i, "--cache-prior").map_err(|e| (2, e))?;
                cache_prior_override =
                    Some(NemoChonkCachePriorMode::parse(raw).map_err(|e| (2, e))?);
            }
            "--mtp-shortlist" => {
                let v: usize =
                    parse_arg(&args, &mut i, "--mtp-shortlist").map_err(|e| (2, e))?;
                if v > 0 && v < 64 {
                    return Err((2, format!("--mtp-shortlist ({v}) must be 0 or >= 64")));
                }
                mtp_shortlist_override = Some(v);
            }
            "--layer-major-prefill" => layer_major_prefill = true,
            "--miss-coexec" => miss_coexec = true,
            "--kv-rot" => kv_rot_override = Some(true),
            "--no-kv-rot" => kv_rot_override = Some(false),
            "--kv-grow" => kv_grow_override = Some(true),
            "--no-kv-grow" => kv_grow_override = Some(false),
            "--decode-pcie-auto" => decode_pcie_auto_override = Some(true),
            "--no-decode-pcie-auto" => decode_pcie_auto_override = Some(false),
            "--dsa-kv-host" => dsa_kv_host = true,
            "--dsa-kv-vram" => dsa_kv_host = false,
            "--qsa-kv-host" => qsa_kv_host = Some(true),
            "--qsa-kv-vram" => qsa_kv_host = Some(false),
            "--mtp-draft-len" => {
                let k = parse_arg::<usize>(&args, &mut i, "--mtp-draft-len").map_err(|e| (2, e))?;
                if k >= DECODE_BATCH_MAX {
                    return Err((
                        2,
                        format!(
                            "--mtp-draft-len must be in 0..={} (got {k})",
                            DECODE_BATCH_MAX - 1
                        ),
                    ));
                }
                mtp_draft_len = Some(k);
            }
            "--dflash2" | "--dflash2-gguf" => {
                let flag = args[i].as_str();
                dflash2_path = Some(PathBuf::from(
                    req_arg(&args, &mut i, flag).map_err(|e| (2, e))?,
                ));
            }
            "--dflash2-max-k" => {
                let k =
                    parse_arg::<usize>(&args, &mut i, "--dflash2-max-k").map_err(|e| (2, e))?;
                if k > DFLASH2_DEFAULT_BLOCK_SIZE - 1 {
                    return Err((
                        2,
                        format!(
                            "--dflash2-max-k must be in 0..={} (got {k})",
                            DFLASH2_DEFAULT_BLOCK_SIZE - 1
                        ),
                    ));
                }
                dflash2_max_k = Some(k);
            }
            "--fp16-act" => fp16_act = true,
            "--fp32-act" => fp16_act = false,
            "--mmap-experts" => mmap_experts = true,
            "--preload-experts" => mmap_experts = false,
            "--threads" => {
                threads = parse_arg(&args, &mut i, "--threads").map_err(|e| (2, e))?;
                threads_explicit = Some(threads);
            }
            "--prefill-chunk" => {
                prefill_chunk = Some(
                    parse_arg(&args, &mut i, "--prefill-chunk").map_err(|e| (2, e))?,
                );
            }
            "--prefill-cpu-frac" => {
                prefill_cpu_frac = parse_finite_f32(&args, &mut i, "--prefill-cpu-frac")
                    .map_err(|e| (2, e))?
                    .clamp(0.0, 1.0);
            }
            "--prefill-pcie-frac" => {
                prefill_pcie_frac = Some(
                    parse_finite_f32(&args, &mut i, "--prefill-pcie-frac")
                        .map_err(|e| (2, e))?
                        .clamp(0.0, 1.0),
                );
            }
            "--no-cuda-graphs" => {
                use_cuda_graphs = false;
                cuda_graphs_explicit = Some(false);
            }
            "--cuda-graphs" => {
                use_cuda_graphs = true;
                cuda_graphs_explicit = Some(true);
            }
            "--vcache-frac" => {
                vcache_frac = parse_finite_f32(&args, &mut i, "--vcache-frac")
                    .map_err(|e| (2, e))?
                    .clamp(0.0, 0.98);
                vcache_frac_explicit = Some(vcache_frac);
            }
            "--vcache-decay" => {
                vcache_decay =
                    parse_finite_f64(&args, &mut i, "--vcache-decay").map_err(|e| (2, e))?;
                vcache_decay_explicit = Some(vcache_decay);
            }
            "--vcache-max-swaps" => {
                let swaps = parse_arg::<usize>(&args, &mut i, "--vcache-max-swaps")
                    .map_err(|e| (2, e))?;
                if swaps > 512 {
                    return Err((
                        2,
                        format!("--vcache-max-swaps must be in 0..=512 (got {swaps})"),
                    ));
                }
                vcache_max_swaps = swaps;
                vcache_max_swaps_explicit = Some(swaps);
            }
            "--pcie-miss-frac" => {
                pcie_miss_frac =
                    parse_finite_f32(&args, &mut i, "--pcie-miss-frac").map_err(|e| (2, e))?;
            }
            "--moe-act" => {
                let raw = req_arg(&args, &mut i, "--moe-act").map_err(|e| (2, e))?;
                match raw {
                    "q8" | "Q8" => moe_hi = false,
                    "hi" | "HI" => moe_hi = true,
                    other => {
                        return Err((
                            2,
                            format!("unknown --moe-act '{other}' (expected q8|hi)"),
                        ));
                    }
                }
            }
            "--dfly-max-k" => {
                dfly_max_k = parse_arg::<usize>(&args, &mut i, "--dfly-max-k")
                    .map_err(|e| (2, e))?
                    .clamp(1, DFLY_KMAX);
                dfly_max_k_explicit = Some(dfly_max_k);
            }
            "--draft" => {
                let raw = req_arg(&args, &mut i, "--draft").map_err(|e| (2, e))?;
                cli_draft_mode = CliDraftMode::parse(raw).map_err(|e| (2, e))?;
            }
            "--dfly-conf" => {
                dfly_conf = parse_finite_f32(&args, &mut i, "--dfly-conf").map_err(|e| (2, e))?;
                dfly_conf_explicit = Some(dfly_conf);
            }
            "--think-wrap-frac" => {
                think_wrap_frac = parse_finite_f32(&args, &mut i, "--think-wrap-frac")
                    .map_err(|e| (2, e))?
                    .clamp(0.0, 0.98);
            }
            "--expert-profile" => {
                expert_profile = Some(PathBuf::from(
                    req_arg(&args, &mut i, "--expert-profile").map_err(|e| (2, e))?,
                ));
            }
            "--record-expert-profile" => {
                record_expert_profile = Some(PathBuf::from(
                    req_arg(&args, &mut i, "--record-expert-profile").map_err(|e| (2, e))?,
                ));
            }
            "--record-profile-corpus" => {
                record_profile_corpus = Some(PathBuf::from(
                    req_arg(&args, &mut i, "--record-profile-corpus").map_err(|e| (2, e))?,
                ));
            }
            "--lora" => {
                lora_path = Some(PathBuf::from(
                    req_arg(&args, &mut i, "--lora").map_err(|e| (2, e))?,
                ));
            }
            "--lora-alias" => {
                let raw = req_arg(&args, &mut i, "--lora-alias").map_err(|e| (2, e))?;
                if raw.trim().is_empty() {
                    return Err((2, "--lora-alias must be non-empty".to_string()));
                }
                lora_alias = Some(raw.to_string());
            }
            "--lora-default-scale" => {
                let raw = parse_finite_f32(&args, &mut i, "--lora-default-scale")
                    .map_err(|e| (2, e))?;
                lora_default_scale = validate_lora_scale(raw).map_err(|e| (2, e))?;
            }
            "--lora-include-experts" => {
                lora_include_experts = true;
            }
            "--contrastive-beta" => {
                let raw = parse_finite_f32(&args, &mut i, "--contrastive-beta")
                    .map_err(|e| (2, e))?;
                if !raw.is_finite() || !(0.0..=CONTRASTIVE_BETA_MAX).contains(&raw) {
                    return Err((
                        2,
                        format!(
                            "--contrastive-beta must be finite and within 0.0..={CONTRASTIVE_BETA_MAX}"
                        ),
                    ));
                }
                contrastive_beta = if raw == 0.0 { 0.0 } else { raw };
            }
            "--decensor-basis" => {
                decensor_basis_path = Some(PathBuf::from(
                    req_arg(&args, &mut i, "--decensor-basis").map_err(|e| (2, e))?,
                ));
            }
            "--decensor-alias" => {
                let raw = req_arg(&args, &mut i, "--decensor-alias").map_err(|e| (2, e))?;
                if raw.trim().is_empty() {
                    return Err((2, "--decensor-alias must be non-empty".to_string()));
                }
                decensor_alias = Some(raw.to_string());
            }
            "--decensor-default-strength" => {
                let raw = parse_finite_f32(&args, &mut i, "--decensor-default-strength")
                    .map_err(|e| (2, e))?;
                decensor_default_strength = Some(validate_proj_strength(raw).map_err(|e| (2, e))?);
            }
            "--decensor-mode" => {
                let raw = req_arg(&args, &mut i, "--decensor-mode").map_err(|e| (2, e))?;
                decensor_mode_override = Some(
                    OrthoProjMode::from_str_mode(raw).map_err(|e| (2, format!("--decensor-mode: {e}")))?,
                );
            }
            "--combo-alias" => {
                let raw = req_arg(&args, &mut i, "--combo-alias").map_err(|e| (2, e))?;
                if raw.trim().is_empty() {
                    return Err((2, "--combo-alias must be non-empty".to_string()));
                }
                combo_alias = Some(raw.to_string());
            }
            "--engram-graft-dir" => {
                engram_graft_dir = Some(PathBuf::from(
                    req_arg(&args, &mut i, "--engram-graft-dir").map_err(|e| (2, e))?,
                ));
            }
            "--engram-file" => {
                engram_file = Some(PathBuf::from(
                    req_arg(&args, &mut i, "--engram-file").map_err(|e| (2, e))?,
                ));
            }
            "--engram-donor-gguf" => {
                engram_donor_gguf = Some(PathBuf::from(
                    req_arg(&args, &mut i, "--engram-donor-gguf").map_err(|e| (2, e))?,
                ));
            }
            "--engram-alpha" => {
                let raw = parse_finite_f32(&args, &mut i, "--engram-alpha").map_err(|e| (2, e))?;
                engram_alpha = Some(validate_engram_alpha(raw).map_err(|e| (2, e))?);
            }
            "--engram-tau" => {
                let raw = parse_finite_f32(&args, &mut i, "--engram-tau").map_err(|e| (2, e))?;
                engram_tau = Some(validate_engram_tau(raw).map_err(|e| (2, e))?);
            }
            "--engram-shuffled-control" => {
                engram_shuffled_control = true;
            }
            "--engram-shuffle-seed" => {
                engram_shuffle_seed = Some(
                    parse_arg::<u64>(&args, &mut i, "--engram-shuffle-seed")
                        .map_err(|e| (2, e))?,
                );
            }
            "--engram-stream-mask" => {
                let raw = req_arg(&args, &mut i, "--engram-stream-mask").map_err(|e| (2, e))?;
                engram_stream_mask = Some(
                    NemoChonkEngramConfig::parse_stream_mask(raw)
                        .map_err(|e| (2, format!("--engram-stream-mask: {e}")))?,
                );
            }
            "--engram-window" => {
                let w = parse_arg::<usize>(&args, &mut i, "--engram-window").map_err(|e| (2, e))?;
                if w == 0 || w > 64 {
                    return Err((2, format!("--engram-window={w} must be in 1..=64")));
                }
                engram_window = Some(w);
            }
            "--engram-alias" => {
                let raw = req_arg(&args, &mut i, "--engram-alias").map_err(|e| (2, e))?;
                if raw.trim().is_empty() {
                    return Err((2, "--engram-alias must be non-empty".to_string()));
                }
                engram_alias = Some(raw.to_string());
            }
            "--engram-default-on" => {
                engram_default_on = true;
            }
            "--router-steer" => {
                router_steer_path = Some(PathBuf::from(
                    req_arg(&args, &mut i, "--router-steer").map_err(|e| (2, e))?,
                ));
            }
            "--router-steer-strength" => {
                let raw = parse_finite_f32(&args, &mut i, "--router-steer-strength")
                    .map_err(|e| (2, e))?;
                router_steer_strength = Some(validate_steer_strength(raw).map_err(|e| (2, e))?);
            }
            "--router-steer-alias" => {
                let raw = req_arg(&args, &mut i, "--router-steer-alias").map_err(|e| (2, e))?;
                if raw.trim().is_empty() {
                    return Err((2, "--router-steer-alias must be non-empty".to_string()));
                }
                router_steer_alias = Some(raw.to_string());
            }
            "--router-steer-default-on" => {
                router_steer_default_on = true;
            }
            "--cassette" => {
                let raw = req_arg(&args, &mut i, "--cassette").map_err(|e| (2, e))?;
                let (name_opt, path_str) = match raw.split_once('=') {
                    Some((n, p)) if !n.is_empty() && !p.is_empty() => {
                        validate_cassette_name(n).map_err(|e| (2, format!("--cassette: {e}")))?;
                        (Some(n.to_string()), p)
                    }
                    _ => (None, raw),
                };
                if path_str.trim().is_empty() {
                    return Err((2, "--cassette requires a non-empty path".to_string()));
                }
                cassette_specs.push((name_opt, PathBuf::from(path_str)));
            }
            "--cassette-beta" => {
                let raw = parse_finite_f32(&args, &mut i, "--cassette-beta")
                    .map_err(|e| (2, e))?;
                cassette_beta_override =
                    Some(validate_cassette_beta(raw).map_err(|e| (2, format!("--cassette-beta: {e}")))?);
            }
            "--cassette-default-on" => {
                cassette_default_on = true;
            }
            "--yoco-keep" => {
                let v: usize = parse_arg(&args, &mut i, "--yoco-keep").map_err(|e| (2, e))?;
                if v > 0 && v < DSV41_YOCO_MIN_KEEP {
                    return Err((
                        2,
                        format!("--yoco-keep must be 0 (off) or >= {DSV41_YOCO_MIN_KEEP} (got {v})"),
                    ));
                }
                yoco_keep_override = Some(v);
            }
            "--mock" => {
                set_model_target(&mut model_target, ModelTarget::Mock)?;
            }
            "--verify-tokenizer" => {
                verify_tok = Some(
                    req_arg(&args, &mut i, "--verify-tokenizer")
                        .map_err(|e| (2, e))?
                        .to_string(),
                );
            }
            other => {
                return Err((2, format!("unknown argument: {other}")));
            }
        }
        i += 1;
    }

    if max_kv_tokens == 0 {
        return Err((2, "--max-kv-tokens must be >= 1".to_string()));
    }
    if let Some(0) = max_context_override {
        return Err((2, "--max-context must be >= 1".to_string()));
    }
    if threads == 0 {
        return Err((2, "--threads must be >= 1".to_string()));
    }
    if let Some(0) = max_slots {
        return Err((2, "--max-slots must be >= 1".to_string()));
    }
    if lora_path.is_none() && lora_alias.is_some() {
        return Err((2, "--lora-alias requires --lora <PATH>".to_string()));
    }
    if lora_path.is_none() && lora_include_experts {
        return Err((2, "--lora-include-experts requires --lora <PATH>".to_string()));
    }
    if decensor_basis_path.is_none() && decensor_alias.is_some() {
        return Err((2, "--decensor-alias requires --decensor-basis <PATH>".to_string()));
    }
    if decensor_basis_path.is_none() && decensor_mode_override.is_some() {
        return Err((2, "--decensor-mode requires --decensor-basis <PATH>".to_string()));
    }
    if decensor_basis_path.is_none() && decensor_default_strength.is_some() {
        return Err((
            2,
            "--decensor-default-strength requires --decensor-basis <PATH>".to_string(),
        ));
    }
    if combo_alias.is_some() && (lora_path.is_none() || decensor_basis_path.is_none()) {
        return Err((
            2,
            "--combo-alias requires both --lora <PATH> and --decensor-basis <PATH>".to_string(),
        ));
    }

    if let Some(text) = verify_tok {
        match model_target {
            Some(ModelTarget::GgufAuto(gp))
            | Some(ModelTarget::Hy4Gguf(gp))
            | Some(ModelTarget::Qwen4Gguf(gp))
            | Some(ModelTarget::Glm53Gguf(gp))
            | Some(ModelTarget::NemoChonkGguf(gp))
            | Some(ModelTarget::MuseGguf(gp))
            | Some(ModelTarget::Inkling2Gguf(gp)) => {
                let gm = GgufModel::open_with_mmap_limit(&gp, 0)
                    .map_err(|e| (1, format!("open GGUF headers: {e}")))?;
                let tok = Hy4Tokenizer::from_gguf(&gm)
                    .map_err(|e| (1, format!("load GGUF tokenizer: {e}")))?;
                let ids = tok.encode(&text, false);
                let ids_bos = tok.encode(&text, true);
                let dec = tok.decode(&ids, false);
                println!("dialect={:?}", tok.dialect);
                if tok.dialect == ChatDialect::Hy4 {
                    println!("hy4_tag_namespace={}", tok.hy4_tag_namespace());
                }
                println!("vocab_size={}", tok.vocab_size());
                println!(
                    "bos={:?} eos={} think={:?}/{:?} stops={:?}",
                    tok.bos_id, tok.eos_id, tok.think_open_id, tok.think_close_id, tok.stop_tokens
                );
                println!("encode_ids={ids:?}");
                println!("encode_ids_bos={ids_bos:?}");
                println!("roundtrip={dec:?}");
                return Ok(());
            }
            Some(ModelTarget::Glm53Exlr8(mp)) => {
                let td = tokenizer_dir
                    .unwrap_or_else(|| infer_exlr8_model_dir(&mp, glm53_model_dir.clone()));
                let tok = Hy4Tokenizer::from_hf_tokenizer_dir(&td)
                    .map_err(|e| (1, format!("load HF tokenizer from {}: {e}", td.display())))?;
                let ids = tok.encode(&text, false);
                let dec = tok.decode(&ids, false);
                println!("dialect={:?}", tok.dialect);
                println!("pre_tokenizer={:?}", tok.pre_tokenizer());
                println!("vocab_size={}", tok.vocab_size());
                println!(
                    "bos={:?} eos={} think={:?}/{:?} tool={:?}/{:?} stops={:?}",
                    tok.bos_id,
                    tok.eos_id,
                    tok.think_open_id,
                    tok.think_close_id,
                    tok.tool_call_open_id,
                    tok.tool_call_close_id,
                    tok.stop_tokens
                );
                println!("encode_ids={ids:?}");
                println!("roundtrip={dec:?}");
                return Ok(());
            }
            Some(ModelTarget::Glm53Exl3(dir)) => {
                let td = tokenizer_dir.unwrap_or(dir);
                let tok = Hy4Tokenizer::from_hf_tokenizer_dir(&td)
                    .map_err(|e| (1, format!("load HF tokenizer from {}: {e}", td.display())))?;
                let ids = tok.encode(&text, false);
                let dec = tok.decode(&ids, false);
                println!("dialect={:?}", tok.dialect);
                println!("pre_tokenizer={:?}", tok.pre_tokenizer());
                println!("vocab_size={}", tok.vocab_size());
                println!(
                    "bos={:?} eos={} think={:?}/{:?} tool={:?}/{:?} stops={:?}",
                    tok.bos_id,
                    tok.eos_id,
                    tok.think_open_id,
                    tok.think_close_id,
                    tok.tool_call_open_id,
                    tok.tool_call_close_id,
                    tok.stop_tokens
                );
                println!("encode_ids={ids:?}");
                println!("roundtrip={dec:?}");
                return Ok(());
            }
            Some(ModelTarget::Strata(sp)) => {
                let sf = StrataFile::open(&sp).map_err(|e| (1, format!("open strata: {e}")))?;
                let tok = Hy4Tokenizer::from_strata(&sf)
                    .map_err(|e| (1, format!("load Section-0 tokenizer: {e}")))?;
                let ids = tok.encode(&text, false);
                let dec = tok.decode(&ids, false);
                let oracle_gen8 = [120029, 3354, 298, 2643, 688, 737, 8933, 10784];
                let dec8 = tok.decode(&oracle_gen8, false);
                println!("vocab_size={}", tok.vocab_size());
                println!("encode_ids={ids:?}");
                println!("roundtrip={dec:?}");
                println!("oracle_gen8_decode={dec8:?}");
                return Ok(());
            }
            None | Some(ModelTarget::Mock) => {
                if let Some(td) = tokenizer_dir {
                    let tok = Hy4Tokenizer::from_hf_tokenizer_dir(&td).map_err(|e| {
                        (1, format!("load HF tokenizer from {}: {e}", td.display()))
                    })?;
                    let ids = tok.encode(&text, false);
                    let dec = tok.decode(&ids, false);
                    println!("dialect={:?}", tok.dialect);
                    println!("pre_tokenizer={:?}", tok.pre_tokenizer());
                    println!("vocab_size={}", tok.vocab_size());
                    println!(
                        "bos={:?} eos={} think={:?}/{:?} tool={:?}/{:?} stops={:?}",
                        tok.bos_id,
                        tok.eos_id,
                        tok.think_open_id,
                        tok.think_close_id,
                        tok.tool_call_open_id,
                        tok.tool_call_close_id,
                        tok.stop_tokens
                    );
                    println!("encode_ids={ids:?}");
                    println!("roundtrip={dec:?}");
                    return Ok(());
                }
                return Err((
                    2,
                    "--verify-tokenizer requires --strata, --gguf, --glm53-exlr8, --glm53-exl3, or --tokenizer-dir".to_string(),
                ));
            }
        }
    }

    if let Some(corpus_path) = record_profile_corpus {
        let gp = match model_target {
            Some(ModelTarget::GgufAuto(gp)) => gp,
            _ => {
                return Err((
                    2,
                    "--record-profile-corpus requires --gguf <PATH>".to_string(),
                ));
            }
        };
        let out_profile = record_expert_profile.ok_or_else(|| {
            (
                2,
                "--record-profile-corpus requires --record-expert-profile <OUT>".to_string(),
            )
        })?;
        let corpus_text = std::fs::read_to_string(&corpus_path)
            .map_err(|e| (1, format!("read corpus {}: {e}", corpus_path.display())))?;
        let t0 = Instant::now();
        let mut rt = Dsv41Runtime::load_with_config_and_engram(
            &gp,
            Dsv41RuntimeOptions {
                max_ctx: max_kv_tokens.min(8192),
                max_slots: 1,
                vram_cache_mib: vram_experts_mib,
                prefill_pcie_frac,
                expert_profile_path: expert_profile,
                record_profile_path: Some(out_profile.clone()),
                ..Default::default()
            },
            dsv41_engram_path.as_deref(),
        )
        .map_err(|e| (1, format!("Dsv41Runtime::load failed: {e}")))?;
        let tok = Hy4Tokenizer::from_gguf(&rt.model)
            .map_err(|e| (1, format!("load GGUF tokenizer: {e}")))?;
        let tokens = tok.encode(&corpus_text, true);
        let total_toks = tokens.len();
        eprintln!(
            "[ti-server] profiling {} tokens from {} in chunks of 2048 -> {}",
            total_toks,
            corpus_path.display(),
            out_profile.display()
        );
        let chunk_sz = prefill_chunk
            .unwrap_or(2048)
            .clamp(64, rt.max_chunk.min(rt.max_ctx));
        let mut off = 0usize;
        let t_run = Instant::now();
        while off < tokens.len() {
            let take = (tokens.len() - off).min(chunk_sz);
            if rt.kv.seq_len + take > rt.max_ctx {
                rt.reset()
                    .map_err(|e| (1, format!("reset kv between corpus windows: {e}")))?;
            }
            let pos0 = rt.kv.seq_len;
            let hist_start = off - pos0;
            let hist = &tokens[hist_start..off + take];
            rt.forward_chunk(&tokens[off..off + take], hist, pos0, false)
                .map_err(|e| (1, format!("corpus forward_chunk failed at off={off}: {e}")))?;
            off += take;
            eprintln!(
                "  [profile] {off}/{total_toks} tokens ({:.1} tok/s, vcache_hit={:.2}%)",
                off as f64 / t_run.elapsed().as_secs_f64().max(1e-6),
                if rt.vcache.accesses > 0 {
                    100.0 * rt.vcache.hits as f64 / rt.vcache.accesses as f64
                } else {
                    0.0
                }
            );
        }
        rt.flush_expert_profile()
            .map_err(|e| (1, format!("flush_expert_profile failed: {e}")))?;
        eprintln!(
            "[ti-server] corpus profiling complete in {:.2}s (total {:.2}s)",
            t_run.elapsed().as_secs_f64(),
            t0.elapsed().as_secs_f64()
        );
        return Ok(());
    }

    let resolved_target = match model_target {
        Some(ModelTarget::Mock) => ResolvedModelTarget::Mock,
        Some(ModelTarget::Strata(sp)) => ResolvedModelTarget::Strata(sp),
        Some(ModelTarget::Hy4Gguf(gp)) => ResolvedModelTarget::Hy4Gguf {
            path: gp,
            tokenizer_dir,
        },
        Some(ModelTarget::Qwen4Gguf(gp)) => ResolvedModelTarget::Qwen4Gguf(gp),
        Some(ModelTarget::Glm53Exlr8(mp)) => {
            let default_track = infer_exlr8_default_track(&mp);
            let model_dir = infer_exlr8_model_dir(&mp, glm53_model_dir);
            ResolvedModelTarget::Glm53 {
                source: Glm53ModelSource::Exlr8 {
                    manifest_path: mp,
                    model_dir,
                    extra_shard_dirs,
                },
                default_track,
                default_model_id: "glm-5.3",
                tokenizer_dir,
            }
        }
        Some(ModelTarget::Glm53Exl3(dir)) => ResolvedModelTarget::Glm53 {
            source: Glm53ModelSource::Exl3 {
                model_dir: dir,
                extra_shard_dirs,
            },
            default_track: Glm53Track::Full744bExl3MixedK,
            default_model_id: "glm-5.3",
            tokenizer_dir,
        },
        Some(ModelTarget::Glm53Gguf(gp)) => {
            let hdr = GgufModel::open_with_mmap_limit(&gp, 0)
                .map_err(|e| (1, format!("open GGUF headers {}: {e}", gp.display())))?;
            let is_flash =
                hdr.meta("general.architecture").and_then(|v| v.as_str()) == Some("glm5-next");
            ResolvedModelTarget::Glm53 {
                source: Glm53ModelSource::Gguf { path: gp },
                default_track: if is_flash {
                    Glm53Track::FlashIq3S
                } else {
                    Glm53Track::Full744bIq2Xxs
                },
                default_model_id: if is_flash { "glm-5.3-flash" } else { "glm-5.3" },
                tokenizer_dir,
            }
        }
        Some(ModelTarget::NemoChonkGguf(gp)) => ResolvedModelTarget::NemoChonkGguf(gp),
        Some(ModelTarget::MuseGguf(gp)) => ResolvedModelTarget::MuseGguf(gp),
        Some(ModelTarget::Inkling2Gguf(gp)) => ResolvedModelTarget::Inkling2Gguf(gp),
        Some(ModelTarget::GgufAuto(gp)) => {
            let hdr = GgufModel::open_with_mmap_limit(&gp, 0)
                .map_err(|e| (1, format!("open GGUF headers {}: {e}", gp.display())))?;
            match hdr.meta("general.architecture").and_then(|v| v.as_str()) {
                Some("hy_v4_flash" | "hy_v4") => ResolvedModelTarget::Hy4Gguf {
                    path: gp,
                    tokenizer_dir,
                },
                Some("qwen4exp" | "qwen35moe") => ResolvedModelTarget::Qwen4Gguf(gp),
                Some("nemochonk") => ResolvedModelTarget::NemoChonkGguf(gp),
                Some("muse-glimmer") => ResolvedModelTarget::MuseGguf(gp),
                Some("inkling2_loop" | "inkling2") => ResolvedModelTarget::Inkling2Gguf(gp),
                Some("glm-dsa") => ResolvedModelTarget::Glm53 {
                    source: Glm53ModelSource::Gguf { path: gp },
                    default_track: Glm53Track::Full744bIq2Xxs,
                    default_model_id: "glm-5.3",
                    tokenizer_dir,
                },
                Some("glm5-next") => ResolvedModelTarget::Glm53 {
                    source: Glm53ModelSource::Gguf { path: gp },
                    default_track: Glm53Track::FlashIq3S,
                    default_model_id: "glm-5.3-flash",
                    tokenizer_dir,
                },
                _ => ResolvedModelTarget::Dsv41Gguf(gp),
            }
        }
        None => {
            return Err((
                2,
                "--strata, --gguf, --qwen4-gguf, --glm53-exlr8, --glm53-exl3, --glm53-gguf, or --nemochonk-gguf is required (or pass --mock)".to_string(),
            ));
        }
    };

    let gguf_slots = max_slots.unwrap_or(1);
    match &resolved_target {
        ResolvedModelTarget::Hy4Gguf { .. } if gguf_slots == 0 || gguf_slots > 16 => {
            return Err((
                2,
                format!("--hy4-gguf supports --max-slots 1..=16 (got {gguf_slots})"),
            ));
        }
        ResolvedModelTarget::Dsv41Gguf(_) if gguf_slots == 0 || gguf_slots > DSV41_MAX_SPEC_M => {
            return Err((
                2,
                format!("--gguf supports --max-slots 1..={DSV41_MAX_SPEC_M} (got {gguf_slots})"),
            ));
        }
        ResolvedModelTarget::Qwen4Gguf(_) if gguf_slots == 0 || gguf_slots > DECODE_BATCH_MAX => {
            return Err((
                2,
                format!(
                    "qwen4exp GGUF supports --max-slots 1..={DECODE_BATCH_MAX} (got {gguf_slots})"
                ),
            ));
        }
        ResolvedModelTarget::Glm53 { .. } if gguf_slots == 0 || gguf_slots > 8 => {
            return Err((
                2,
                format!("GLM-5.3 supports --max-slots 1..=8 (got {gguf_slots})"),
            ));
        }
        ResolvedModelTarget::NemoChonkGguf(_) if gguf_slots == 0 || gguf_slots > 8 => {
            return Err((
                2,
                format!("NemoChonk supports --max-slots 1..=8 (got {gguf_slots})"),
            ));
        }
        ResolvedModelTarget::MuseGguf(_) if gguf_slots == 0 || gguf_slots > 8 => {
            return Err((
                2,
                format!("Muse-Glimmer supports --max-slots 1..=8 (got {gguf_slots})"),
            ));
        }
        ResolvedModelTarget::Inkling2Gguf(_) if gguf_slots == 0 || gguf_slots > 8 => {
            return Err((
                2,
                format!("Inkling-2-Mini supports --max-slots 1..=8 (got {gguf_slots})"),
            ));
        }
        _ => {}
    }

    let stop_signal = install_shutdown_handler();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_poll = Arc::clone(&stop);
    let _ = std::thread::Builder::new()
        .name("ti-sig-poll".to_string())
        .spawn(move || {
            while !stop_poll.load(Ordering::Relaxed) {
                if stop_signal.load(Ordering::Relaxed) {
                    stop_poll.store(true, Ordering::SeqCst);
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
        });

    let loaded_decensor_basis = match &decensor_basis_path {
        Some(dp) => {
            if !matches!(
                resolved_target,
                ResolvedModelTarget::Dsv41Gguf(_)
                    | ResolvedModelTarget::NemoChonkGguf(_)
                    | ResolvedModelTarget::MuseGguf(_)
                    | ResolvedModelTarget::Hy4Gguf { .. }
            ) {
                return Err((
                    2,
                    "--decensor-basis is supported only for DeepSeek-V4.1 (--gguf), NemoChonk (--nemochonk-gguf), Muse (--muse-gguf), and Hy4.1-flash (--hy4-gguf)".to_string(),
                ));
            }
            Some(
                OrthoProjBasis::load_gguf(dp)
                    .map_err(|e| (1, format!("load --decensor-basis {}: {e}", dp.display())))?,
            )
        }
        None => None,
    };

    let any_engram_cli = engram_graft_dir.is_some()
        || engram_file.is_some()
        || engram_donor_gguf.is_some()
        || engram_alpha.is_some()
        || engram_tau.is_some()
        || engram_shuffled_control
        || engram_shuffle_seed.is_some()
        || engram_stream_mask.is_some()
        || engram_window.is_some()
        || engram_alias.is_some()
        || engram_default_on;
    if any_engram_cli && !matches!(resolved_target, ResolvedModelTarget::NemoChonkGguf(_)) {
        return Err((
            2,
            "--engram-* flags are supported only for NemoChonk (--nemochonk-gguf)".to_string(),
        ));
    }

    let any_steer_cli = router_steer_path.is_some()
        || router_steer_strength.is_some()
        || router_steer_alias.is_some()
        || router_steer_default_on;
    if any_steer_cli
        && !matches!(
            resolved_target,
            ResolvedModelTarget::Dsv41Gguf(_)
                | ResolvedModelTarget::NemoChonkGguf(_)
                | ResolvedModelTarget::Hy4Gguf { .. }
        )
    {
        return Err((
            2,
            "--router-steer* flags are supported only for DeepSeek-V4.1 (--gguf), NemoChonk (--nemochonk-gguf), and Hy4.1-flash (--hy4-gguf)".to_string(),
        ));
    }
    let loaded_router_steer = match &router_steer_path {
        Some(sp) => Some(
            RouterSteerBias::load_gguf(sp)
                .map_err(|e| (1, format!("load --router-steer {}: {e}", sp.display())))?,
        ),
        None => None,
    };
    let any_cassette_cli =
        !cassette_specs.is_empty() || cassette_beta_override.is_some() || cassette_default_on;
    if any_cassette_cli && !matches!(resolved_target, ResolvedModelTarget::Dsv41Gguf(_)) {
        return Err((
            2,
            "--cassette* flags are currently supported only for DeepSeek-V4.1 (--gguf)".to_string(),
        ));
    }
    if cassette_specs.is_empty() && (cassette_beta_override.is_some() || cassette_default_on) {
        return Err((
            2,
            "--cassette-beta/--cassette-default-on requires at least one --cassette <[NAME=]PATH>".to_string(),
        ));
    }
    if yoco_keep_override.is_some() && !matches!(resolved_target, ResolvedModelTarget::Dsv41Gguf(_)) {
        return Err((
            2,
            "--yoco-keep is supported only for DeepSeek-V4.1 (--gguf)".to_string(),
        ));
    }

    let addr = format!("{host}:{port}");
    let listener =
        TcpListener::bind(&addr).map_err(|e| (1, format!("failed binding {addr}: {e}")))?;

    match resolved_target {
        ResolvedModelTarget::Mock => {
            if lora_path.is_some() {
                return Err((
                    2,
                    "--lora is supported only for NemoChonk (--nemochonk-gguf), DeepSeek-V4.1 (--gguf), and Muse-Glimmer (--muse-gguf)".to_string(),
                ));
            }
            let hy4_slots = max_slots.unwrap_or(16);
            let chunk = prefill_chunk.unwrap_or(DEFAULT_PREFILL_CHUNK).max(16);
            let sched_cfg = SchedulerConfig {
                max_slots: hy4_slots,
                max_batch_tokens: chunk,
                prefill_chunk_size: chunk,
                interactive_batch_prefill_cap: 16,
                max_pending: MAX_ENGINE_QUEUE,
                ..SchedulerConfig::default()
            };
            let tok = Hy4Tokenizer::mock_tokenizer();
            let reply = vec![
                b'o' as i32,
                b'k' as i32,
                HY4_THINK_CLOSE_ID,
                b'h' as i32,
                b'e' as i32,
                b'l' as i32,
                b'l' as i32,
                b'o' as i32,
            ];
            let runner = MockModelRunner::new(tok.vocab_size(), reply, HY4_EOS_ID);
            let engine = EngineHandle::try_spawn_with_think_wrap_frac(
                runner,
                sched_cfg,
                tok,
                ServerConfig {
                    model_id: model_id_override.unwrap_or_else(|| "hy4-flash".to_string()),
                    max_context: max_kv_tokens,
                    vram_experts_loaded: 0,
                    total_vram_bytes: 0,
                },
                think_wrap_frac,
            )
            .map_err(|e| (1, e))?;
            eprintln!(
                "[ti-server] listening in --mock mode | think_wrap={think_wrap_frac:.2} | queue={MAX_ENGINE_QUEUE} | http://{addr}"
            );
            if contrastive_beta > 0.0 {
                engine.set_default_contrastive_beta(contrastive_beta);
            }
            let res = serve(listener, engine, Arc::clone(&stop));
            stop.store(true, Ordering::SeqCst);
            res.map_err(|e| (1, format!("[ti-server] error: {e}")))?;
            Ok(())
        }
        ResolvedModelTarget::Qwen4Gguf(gp) => {
            let mut rt_cfg = Qwen4RuntimeConfig::from_env().map_err(|e| (2, e))?;
            if let Some(t) = threads_explicit {
                rt_cfg.cpu_threads = t;
            }
            rt_cfg.max_slots = gguf_slots;
            if let Some(mc) = max_context_override {
                rt_cfg.max_context = Some(mc);
            } else if max_kv_tokens_explicit {
                rt_cfg.max_context = Some(max_kv_tokens);
            }
            if let Some(kq) = kv_quant_override {
                rt_cfg.kv_quant = kq;
            }
            if let Some(v) = hc_q8_override {
                rt_cfg.hc_q8 = v;
            }
            if let Some(v) = kv_rot_override {
                rt_cfg.kv_rot = v;
            }
            if let Some(v) = kv_grow_override {
                rt_cfg.kv_grow = v;
            }
            if let Some(v) = decode_pcie_auto_override {
                rt_cfg.decode_pcie_auto = v;
            }
            if let Some(sw) = vcache_max_swaps_explicit {
                rt_cfg.vcache_max_swaps = sw;
            }
            if let Some(host_kv) = qsa_kv_host {
                rt_cfg.qsa_kv_host = host_kv;
            }
            if let Some(k) = mtp_draft_len {
                rt_cfg.mtp_draft_len = k;
            }
            if let Some(dp) = dflash2_path {
                rt_cfg.dflash2_path = Some(dp);
            }
            if let Some(dk) = dflash2_max_k {
                rt_cfg.dflash2_max_k = dk.min(MAX_DFLASH2_K);
            }
            if let Some(vc) = vram_experts_mib {
                rt_cfg.vram_cache_mib = Some(vc);
            }
            if let Some(pf) = prefill_pcie_frac {
                rt_cfg.prefill_pcie_frac = pf;
            }
            if let Some(cg) = cuda_graphs_explicit {
                rt_cfg.use_cuda_graphs = cg;
            }
            if let Some(vc) = vram_cap_mib {
                rt_cfg.vram_cap_mib = vc;
            }
            if lora_path.is_some() {
                return Err((
                    2,
                    "--lora is supported only for NemoChonk (--nemochonk-gguf), DeepSeek-V4.1 (--gguf), and Muse-Glimmer (--muse-gguf)".to_string(),
                ));
            }
            if let Some(ep) = expert_profile.or_else(|| record_expert_profile.clone()) {
                rt_cfg.expert_profile_path = Some(ep);
            }
            rt_cfg.validate().map_err(|e| (2, e))?;
            let mut rt = Qwen4Engine::load_with_config(&gp, 0, rt_cfg)
                .map_err(|e| (1, format!("Qwen4Engine::load failed: {e}")))?;
            if let Some(rp) = record_expert_profile {
                rt.expert_profile_path = Some(rp);
                rt.expert_profile_ro = false;
            }
            let tok = Arc::new(
                Hy4Tokenizer::from_gguf(&rt._gguf)
                    .map_err(|e| (1, format!("load Qwen4 GGUF tokenizer: {e}")))?,
            );
            let total_vram_bytes = rt.vram_bytes();
            let vram_experts_loaded = rt.vcache.resident_experts;
            let qwen4_max_ctx = rt.max_ctx;
            let chunk = prefill_chunk
                .unwrap_or(PREFILL_CHUNK_MAX)
                .clamp(16, PREFILL_CHUNK_MAX);
            let default_model_id = if rt.variant == Qwen4Variant::Qwen35Moe {
                if rt.cfg.n_layer >= 48 {
                    "ornith-1.5-122b-a10b"
                } else {
                    "ornith-1.5-35b-a3b"
                }
            } else if tok.dialect == ChatDialect::Qwen4 {
                "qwen4-35b-a3b"
            } else {
                "qwen3.8-flash-next"
            };
            let model_id = model_id_override.unwrap_or_else(|| default_model_id.to_string());
            let runner = Qwen4ModelRunner::new(rt).with_tokenizer(Arc::clone(&tok));
            let dflash2_label = runner
                .rt
                .rt_cfg
                .dflash2_path
                .as_ref()
                .map(|p| format!("{} (k={})", p.display(), runner.rt.rt_cfg.dflash2_max_k))
                .unwrap_or_else(|| "off".to_string());
            eprintln!(
                "[ti-server] loaded Qwen4 GGUF {} | model={} | dialect={:?} | variant={:?} | vram={:.2} GiB | vcache_experts={} (full={}, swaps={}) | kv_quant={:?} (rot={}, grow={}) | hc_q8={} | pcie_auto={} | qsa_kv={} | profile_ro={} | slots={} | chunk={} | max_ctx={} | mtp_k={} | dflash2={} | spec={:?} | think_wrap={:.2} | queue={} | http://{}",
                gp.display(),
                model_id,
                tok.dialect,
                runner.rt.variant,
                total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                vram_experts_loaded,
                runner.rt.vcache.full_resident,
                runner.rt.rt_cfg.vcache_max_swaps,
                runner.rt.rt_cfg.kv_quant,
                runner.rt.rt_cfg.kv_rot,
                runner.rt.rt_cfg.kv_grow,
                runner.rt.rt_cfg.hc_q8,
                runner.rt.rt_cfg.decode_pcie_auto,
                if runner.rt.rt_cfg.qsa_kv_host {
                    "host-uva"
                } else {
                    "vram"
                },
                runner.rt.expert_profile_ro,
                gguf_slots,
                chunk,
                qwen4_max_ctx,
                runner.rt.rt_cfg.mtp_draft_len,
                dflash2_label,
                runner.spec_mode,
                think_wrap_frac,
                MAX_ENGINE_QUEUE,
                addr
            );
            let sched_cfg = SchedulerConfig {
                max_slots: gguf_slots,
                max_batch_tokens: chunk,
                prefill_chunk_size: chunk,
                interactive_batch_prefill_cap: 16,
                max_pending: MAX_ENGINE_QUEUE,
                ..SchedulerConfig::default()
            };
            let engine = EngineHandle::try_spawn_with_shared_tokenizer(
                runner,
                sched_cfg,
                tok,
                ServerConfig {
                    model_id,
                    max_context: qwen4_max_ctx,
                    vram_experts_loaded,
                    total_vram_bytes,
                },
                MAX_ENGINE_QUEUE,
                think_wrap_frac,
            )
            .map_err(|e| (1, e))?;
            if contrastive_beta > 0.0 {
                engine.set_default_contrastive_beta(contrastive_beta);
            }
            let res = serve(listener, engine, Arc::clone(&stop));
            stop.store(true, Ordering::SeqCst);
            res.map_err(|e| (1, format!("[ti-server] error: {e}")))?;
            Ok(())
        }
        ResolvedModelTarget::Dsv41Gguf(gp) => {
            let mut rt = Dsv41Runtime::load_with_config_and_engram(
                &gp,
                Dsv41RuntimeOptions {
                    max_ctx: max_kv_tokens,
                    max_slots: gguf_slots,
                    vram_cache_mib: vram_experts_mib,
                    prefill_pcie_frac,
                    expert_profile_path: expert_profile,
                    record_profile_path: record_expert_profile,
                    lora_path: lora_path.clone(),
                    lora_include_experts,
                    draft_shortlist_path: draft_shortlist_path.clone(),
                },
                dsv41_engram_path.as_deref(),
            )
            .map_err(|e| (1, format!("Dsv41Runtime::load failed: {e}")))?;
            rt.use_cuda_graphs = use_cuda_graphs;
            if layer_major_prefill {
                rt.runtime_cfg.layer_major_prefill = true;
            }
            if let Some(yk) = yoco_keep_override {
                rt.runtime_cfg.yoco_prefill_keep = yk;
            }
            if let Some(ref basis) = loaded_decensor_basis {
                rt.attach_ortho_proj(basis, decensor_mode_override)
                    .map_err(|e| (1, format!("Dsv41Runtime::attach_ortho_proj failed: {e}")))?;
            }
            if let Some(ref steer) = loaded_router_steer {
                rt.attach_router_steer(steer)
                    .map_err(|e| (1, format!("Dsv41Runtime::attach_router_steer failed: {e}")))?;
            }
            let cassette_cfg = if !cassette_specs.is_empty() {
                let mut loaded_files = Vec::with_capacity(cassette_specs.len());
                let mut loaded_names = Vec::with_capacity(cassette_specs.len());
                for (name_opt, cpath) in &cassette_specs {
                    let bytes = std::fs::read(cpath).map_err(|e| {
                        (1, format!("read --cassette {}: {e}", cpath.display()))
                    })?;
                    let cf = CassetteFile::parse_and_validate(
                        &bytes,
                        None,
                        rt.cfg.block_count,
                        rt.cfg.n_expert,
                    )
                    .map_err(|e| {
                        (1, format!("parse --cassette {}: {e}", cpath.display()))
                    })?;
                    let resolved_name = if let Some(n) = name_opt {
                        n.clone()
                    } else {
                        let stem = cpath
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("cassette");
                        validate_cassette_name(stem)
                            .map_err(|e| (2, format!("invalid cassette stem '{stem}': {e}")))?;
                        stem.to_string()
                    };
                    if !loaded_names.contains(&resolved_name) {
                        loaded_names.push(resolved_name);
                    }
                    loaded_files.push(cf);
                }
                let table = CassetteBiasTable::from_cassettes(
                    &loaded_files,
                    rt.cfg.block_count,
                    rt.cfg.n_expert,
                )
                .map_err(|e| (1, format!("build cassette bias table: {e}")))?;
                rt.attach_cassette_bias_table(&table)
                    .map_err(|e| (1, format!("Dsv41Runtime::attach_cassette_bias_table failed: {e}")))?;
                let default_beta = cassette_beta_override.unwrap_or(1.0);
                if cassette_default_on && default_beta != 0.0 {
                    rt.set_default_cassette_beta(default_beta)
                        .map_err(|e| (2, e))?;
                }
                Some(ServerCassetteConfig {
                    names: loaded_names,
                    cassette_hash: rt.cassette_hash(),
                    default_beta,
                    default_on: cassette_default_on,
                })
            } else {
                None
            };
            if !rt.has_router_steer()
                && (router_steer_alias.is_some()
                    || router_steer_strength.is_some()
                    || router_steer_default_on)
            {
                return Err((
                    2,
                    "--router-steer-alias/--router-steer-strength/--router-steer-default-on requires --router-steer <PATH> or TI_DSV41_ROUTER_STEER".to_string(),
                ));
            }
            let tok = Hy4Tokenizer::from_gguf(&rt.model)
                .map_err(|e| (1, format!("load GGUF tokenizer: {e}")))?;
            let total_vram_bytes = rt.total_vram_bytes();
            let vram_experts_loaded = rt.vcache.resident_experts;
            let chunk = if rt.runtime_cfg.layer_major_prefill {
                let span = rt.effective_layer_major_span_tokens().max(rt.max_chunk);
                match prefill_chunk {
                    Some(c) if c > rt.max_chunk => c.clamp(16, span),
                    _ => span,
                }
            } else {
                prefill_chunk
                    .unwrap_or(rt.max_chunk)
                    .clamp(16, rt.max_chunk)
            };
            let model_id = model_id_override.unwrap_or_else(|| "deepseek-v4.1-flash".to_string());
            let lora_cfg = if rt.has_lora() {
                let alias = lora_alias.unwrap_or_else(|| format!("{model_id}-uncensored"));
                if alias == model_id {
                    return Err((
                        2,
                        format!("--lora-alias '{alias}' must differ from base model id '{model_id}'"),
                    ));
                }
                Some(ServerLoraConfig {
                    alias,
                    adapter_hash: rt.lora_hash(),
                    default_scale: lora_default_scale,
                })
            } else {
                None
            };
            let proj_cfg = if rt.has_ortho_proj() {
                let def_strength = decensor_default_strength.unwrap_or_else(|| {
                    loaded_decensor_basis
                        .as_ref()
                        .map(|b| b.default_strength)
                        .unwrap_or(1.0)
                });
                Some(build_server_proj_config(
                    &model_id,
                    lora_cfg.as_ref(),
                    rt.ortho_proj_hash(),
                    rt.ortho_proj_mode(),
                    decensor_alias,
                    combo_alias,
                    def_strength,
                )?)
            } else {
                None
            };
            let steer_cfg = if rt.has_router_steer() {
                let def_strength = router_steer_strength.unwrap_or_else(|| {
                    loaded_router_steer
                        .as_ref()
                        .map(|b| b.default_strength)
                        .unwrap_or(rt.runtime_cfg.router_steer_strength)
                });
                Some(build_server_steer_config(
                    &model_id,
                    lora_cfg.as_ref(),
                    proj_cfg.as_ref(),
                    None,
                    rt.router_steer_hash_u64(),
                    rt.router_steer_space(),
                    router_steer_alias,
                    def_strength,
                    router_steer_default_on,
                )?)
            } else {
                None
            };
            let lora_label = lora_cfg
                .as_ref()
                .map(|c| {
                    format!(
                        "{} (pairs={}, scale={:.2}, vram={:.2}MiB)",
                        c.alias,
                        rt.lora_pair_count(),
                        c.default_scale,
                        rt.lora_vram_bytes() as f64 / (1024.0 * 1024.0)
                    )
                })
                .unwrap_or_else(|| "off".to_string());
            let decensor_label = proj_cfg
                .as_ref()
                .map(|c| {
                    format!(
                        "{} (layers={}, mode={}, strength={:.2}, vram={:.2}MiB)",
                        c.alias,
                        rt.ortho_proj_active_layers(),
                        c.mode.as_str(),
                        c.default_strength,
                        rt.ortho_proj_vram_bytes() as f64 / (1024.0 * 1024.0)
                    )
                })
                .unwrap_or_else(|| "off".to_string());
            let steer_label = steer_cfg
                .as_ref()
                .map(|c| {
                    format!(
                        "{} (layers={}, space={}, strength={:.2}, default_on={}, vram={:.1}KiB)",
                        c.alias,
                        rt.router_steer_active_layers(),
                        c.space.as_str(),
                        c.default_strength,
                        c.default_on,
                        rt.router_steer_vram_bytes() as f64 / 1024.0
                    )
                })
                .unwrap_or_else(|| "off".to_string());
            let cassette_label = cassette_cfg
                .as_ref()
                .map(|c| {
                    format!(
                        "[{}] (beta={:.2}, default_on={}, vram={:.1}KiB)",
                        c.names.join(","),
                        c.default_beta,
                        c.default_on,
                        rt.cassette_vram_bytes() as f64 / 1024.0
                    )
                })
                .unwrap_or_else(|| "off".to_string());
            eprintln!(
                "[ti-server] loaded GGUF {} | model={} | lora={} | decensor={} | steer={} | cassette={} | yoco_keep={} | vram={:.2} GiB | vcache_experts={} | slots={} | pcie_frac={:.2} | graphs={} | layer_major={} | chunk={} | max_ctx={} | think_wrap={:.2} | queue={} | http://{}",
                gp.display(),
                model_id,
                lora_label,
                decensor_label,
                steer_label,
                cassette_label,
                rt.runtime_cfg.yoco_prefill_keep,
                total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                vram_experts_loaded,
                gguf_slots,
                rt.prefill_pcie_frac,
                rt.use_cuda_graphs,
                rt.runtime_cfg.layer_major_prefill,
                chunk,
                rt.max_ctx,
                think_wrap_frac,
                MAX_ENGINE_QUEUE,
                addr
            );
            let sched_cfg = SchedulerConfig {
                max_slots: gguf_slots,
                max_batch_tokens: chunk,
                prefill_chunk_size: chunk,
                interactive_batch_prefill_cap: 16,
                max_pending: MAX_ENGINE_QUEUE,
                ..SchedulerConfig::default()
            };
            let dsv41_max_ctx = rt.max_ctx;
            let runner = Dsv41ModelRunner::new(rt);
            let engine = EngineHandle::try_spawn_with_all_adapters(
                runner,
                sched_cfg,
                tok,
                ServerConfig {
                    model_id,
                    max_context: dsv41_max_ctx,
                    vram_experts_loaded,
                    total_vram_bytes,
                },
                think_wrap_frac,
                lora_cfg,
                proj_cfg,
                None,
                steer_cfg,
            )
            .map_err(|e| (1, e))?;
            if contrastive_beta > 0.0 {
                engine.set_default_contrastive_beta(contrastive_beta);
            }
            if let Some(ccfg) = cassette_cfg {
                engine.set_cassette_config(ccfg);
            }
            let res = serve(listener, engine, Arc::clone(&stop));
            stop.store(true, Ordering::SeqCst);
            res.map_err(|e| (1, format!("[ti-server] error: {e}")))?;
            Ok(())
        }
        ResolvedModelTarget::Glm53 {
            source,
            default_track,
            default_model_id,
            tokenizer_dir,
        } => {
            let node0_policy_bound = ti_glm53::gpu_runtime::arena::bind_process_memory_node0();
            let track = glm53_track_override.unwrap_or(default_track);
            let mut rt_cfg = Glm53RuntimeConfig::from_env(track).map_err(|e| (2, e))?;
            if let Some(t) = threads_explicit {
                rt_cfg.n_threads = t;
            }
            if let Some(ms) = max_slots {
                rt_cfg.max_slots = ms;
            }
            if let Some(mc) = max_context_override {
                rt_cfg.max_context = mc;
            } else if max_kv_tokens_explicit {
                rt_cfg.max_context = max_kv_tokens;
            }
            if let Some(kq) = glm53_kv_quant_override {
                rt_cfg.kv_quant = kq;
            }
            if let Some(k) = mtp_draft_len {
                rt_cfg.enable_mtp = k > 0;
            }
            if let Some(vc) = vram_cap_mib {
                rt_cfg.vram_cap_mib = vc;
            }
            if lora_path.is_some() {
                return Err((
                    2,
                    "--lora is supported only for NemoChonk (--nemochonk-gguf), DeepSeek-V4.1 (--gguf), and Muse-Glimmer (--muse-gguf)".to_string(),
                ));
            }
            if let Some(ep) = expert_profile {
                rt_cfg.expert_profile_path = Some(ep);
            }
            rt_cfg.validate().map_err(|e| (2, e))?;

            let tok = if let Some(ref td) = tokenizer_dir {
                Hy4Tokenizer::from_hf_tokenizer_dir(td)
                    .map_err(|e| (1, format!("load HF tokenizer from {}: {e}", td.display())))?
            } else {
                match &source {
                    Glm53ModelSource::Exlr8 { model_dir, .. }
                    | Glm53ModelSource::Exl3 { model_dir, .. } => {
                        Hy4Tokenizer::from_hf_tokenizer_dir(model_dir).map_err(|e| {
                            (
                                1,
                                format!("load GLM-5.3 HF tokenizer from {}: {e}", model_dir.display()),
                            )
                        })?
                    }
                    Glm53ModelSource::Gguf { path } => {
                        let gm = GgufModel::open_with_mmap_limit(path, 0)
                            .map_err(|e| (1, format!("open GLM-5.3 GGUF {}: {e}", path.display())))?;
                        Hy4Tokenizer::from_gguf(&gm)
                            .map_err(|e| (1, format!("load GLM-5.3 GGUF tokenizer: {e}")))?
                    }
                }
            };

            let mut gpu_cfg = Glm53GpuConfig::default_for(source, rt_cfg);
            if let Some(ch) = prefill_chunk {
                gpu_cfg.prefill_chunk_tokens = ch.max(16);
            }
            if let Some(vc) = vram_experts_mib {
                gpu_cfg.vram_vcache_bytes = vc.saturating_mul(1024 * 1024);
            }
            if cuda_graphs_explicit == Some(false) {
                gpu_cfg.graph_cache_capacity = 0;
            }
            if let Some(k) = mtp_draft_len {
                if k == 0 {
                    gpu_cfg.spec.enable_mtp = false;
                    gpu_cfg.spec.max_mtp_k = 0;
                } else {
                    gpu_cfg.spec.enable_mtp = true;
                    gpu_cfg.spec.max_mtp_k = k.min(GLM53_MAX_MTP_K);
                }
            }
            gpu_cfg.validate().map_err(|e| (2, e))?;

            let mut runner = if glm53_cpu_fallback {
                Glm53ModelRunner::open_cpu_fallback(gpu_cfg)
                    .map_err(|e| (1, format!("Glm53ModelRunner::open_cpu_fallback failed: {e}")))?
            } else {
                Glm53ModelRunner::open(gpu_cfg)
                    .map_err(|e| (1, format!("Glm53ModelRunner::open failed: {e}")))?
            };
            if let Some(rp) = record_expert_profile {
                runner.set_record_profile_path(Some(rp));
            }
            let total_vram_bytes = runner.vram_used_bytes();
            let vram_experts_loaded = runner.vram_expert_count();
            let zone_a_experts_loaded = runner.zone_a_expert_count();
            let (pmem0_absorbed, pmem0_total) = runner.pmem0_coverage_counts();
            let glm53_max_ctx = runner.max_context();
            let glm53_slots = runner.rt.gpu_config().runtime.max_slots;
            let chunk = runner.rt.gpu_config().prefill_chunk_tokens.max(16);
            let model_id = model_id_override.unwrap_or_else(|| default_model_id.to_string());
            let tel = runner.telemetry();
            eprintln!(
                "[ti-server] loaded GLM-5.3 | model={} | track={} | dialect={:?} | isa={} | gpu={} | node0_policy={} | vram={:.2} GiB (vcache={}) | zone_a={:.2} GiB (experts={}, pmem0={}/{}) | optane={} MB/s {}C | slots={} | chunk={} | max_ctx={} | mtp={} (k={}) | think_wrap={:.2} | queue={} | http://{}",
                model_id,
                runner.rt.gpu_config().runtime.track.as_str(),
                tok.dialect,
                tel.active_isa,
                tel.gpu_active,
                node0_policy_bound,
                total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                vram_experts_loaded,
                tel.zone_a_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                zone_a_experts_loaded,
                pmem0_absorbed,
                pmem0_total,
                tel.last_optane_read_mb_s,
                tel.last_optane_temp_c,
                glm53_slots,
                chunk,
                glm53_max_ctx,
                runner.rt.gpu_config().spec.enable_mtp,
                runner.rt.gpu_config().spec.max_mtp_k,
                think_wrap_frac,
                MAX_ENGINE_QUEUE,
                addr
            );
            let sched_cfg = SchedulerConfig {
                max_slots: glm53_slots,
                max_batch_tokens: chunk,
                prefill_chunk_size: chunk,
                interactive_batch_prefill_cap: 16,
                max_pending: MAX_ENGINE_QUEUE,
                ..SchedulerConfig::default()
            };
            let engine = EngineHandle::try_spawn_with_think_wrap_frac(
                runner,
                sched_cfg,
                tok,
                ServerConfig {
                    model_id,
                    max_context: glm53_max_ctx,
                    vram_experts_loaded,
                    total_vram_bytes,
                },
                think_wrap_frac,
            )
            .map_err(|e| (1, e))?;
            if contrastive_beta > 0.0 {
                engine.set_default_contrastive_beta(contrastive_beta);
            }
            let res = serve(listener, engine, Arc::clone(&stop));
            stop.store(true, Ordering::SeqCst);
            res.map_err(|e| (1, format!("[ti-server] error: {e}")))?;
            Ok(())
        }
        ResolvedModelTarget::NemoChonkGguf(gp) => {
            let mut rt_cfg = NemoChonkRuntimeConfig::from_env().map_err(|e| (2, e))?;
            if let Some(t) = threads_explicit {
                rt_cfg.cpu_threads = t;
            }
            if let Some(ms) = max_slots {
                rt_cfg.max_slots = ms;
            }
            if let Some(mc) = max_context_override {
                rt_cfg.max_context = mc;
            } else if max_kv_tokens_explicit {
                rt_cfg.max_context = max_kv_tokens;
            }
            if let Some(kq) = nemochonk_kv_quant_override {
                rt_cfg.kv_quant = kq;
            }
            if let Some(kg) = kv_grow_override {
                rt_cfg.kv_grow = kg;
            }
            if let Some(k) = mtp_draft_len {
                rt_cfg.mtp_draft_depth = k.min(NEMOCHONK_MTP_MAX_DEPTH);
            }
            if let Some(vc) = vram_cap_mib {
                rt_cfg.vram_cap_mib = vc;
            }
            if let Some(sw) = vcache_max_swaps_explicit {
                rt_cfg.vcache_max_swaps = sw;
            }
            if let Some(cg) = cuda_graphs_explicit {
                rt_cfg.use_cuda_graphs = cg;
            }
            if let Some(tq) = trunk_quant_override {
                rt_cfg.trunk_quant = tq;
                rt_cfg.trunk_q8 = tq == NemoChonkTrunkQuant::Q8_0;
            }
            if trunk_q4k_head {
                rt_cfg.trunk_q4k_head = true;
            }
            if let Some(ae) = arena_exclusive_override {
                rt_cfg.arena_exclusive = Some(ae);
            }
            if let Some(cp) = cache_prior_override {
                rt_cfg.cache_prior = cp;
            }
            if let Some(ms) = mtp_shortlist_override {
                rt_cfg.mtp_shortlist_vocab = ms;
            }
            if let Some(ds) = draft_shortlist_path.clone() {
                rt_cfg.draft_shortlist_path = Some(ds);
            }
            if layer_major_prefill {
                rt_cfg.layer_major_prefill = true;
            }
            if miss_coexec {
                rt_cfg.miss_coexec = true;
            }
            if let Some(ep) = expert_profile {
                rt_cfg.expert_profile_path = Some(ep);
            }
            if let Some(lp) = lora_path.clone() {
                rt_cfg.lora_path = Some(lp);
            }
            if let Some(d) = engram_graft_dir.clone() {
                rt_cfg.engram.graft_dir = Some(d);
            }
            if let Some(f) = engram_file.clone() {
                rt_cfg.engram.engram_file = Some(f);
            }
            if let Some(dg) = engram_donor_gguf.clone() {
                rt_cfg.engram.donor_gguf = Some(dg);
            }
            if let Some(a) = engram_alpha {
                rt_cfg.engram.alpha = a;
            }
            if let Some(t) = engram_tau {
                rt_cfg.engram.tau = t;
            }
            if engram_shuffled_control {
                rt_cfg.engram.shuffled_control = true;
            }
            if let Some(seed) = engram_shuffle_seed {
                rt_cfg.engram.shuffle_seed = seed;
            }
            if let Some(sm) = engram_stream_mask {
                rt_cfg.engram.stream_mask = sm;
            }
            if let Some(w) = engram_window {
                rt_cfg.engram.window = w;
            }
            if engram_default_on {
                rt_cfg.engram.default_on = true;
            }
            if let Some(sp) = router_steer_path.clone() {
                rt_cfg.router_steer_path = Some(sp);
            }
            if let Some(ss) = router_steer_strength {
                rt_cfg.router_steer_strength = ss;
            }
            rt_cfg.validate().map_err(|e| (2, e))?;

            let gm = GgufModel::open_with_mmap_limit(&gp, 0)
                .map_err(|e| (1, format!("open NemoChonk GGUF {}: {e}", gp.display())))?;
            let tok = Hy4Tokenizer::from_gguf(&gm)
                .map_err(|e| (1, format!("load NemoChonk GGUF tokenizer: {e}")))?;
            drop(gm);

            let mut runner = if nemochonk_cpu_fallback {
                NemoChonkModelRunner::open_cpu_fallback(&gp, rt_cfg).map_err(|e| {
                    (1, format!("NemoChonkModelRunner::open_cpu_fallback failed: {e}"))
                })?
            } else {
                NemoChonkModelRunner::open(&gp, rt_cfg)
                    .map_err(|e| (1, format!("NemoChonkModelRunner::open failed: {e}")))?
            };
            if let Some(rp) = record_expert_profile {
                runner.set_record_profile_path(Some(rp));
            }
            if let Some(ref basis) = loaded_decensor_basis {
                runner
                    .rt
                    .attach_ortho_proj(basis, decensor_mode_override)
                    .map_err(|e| (1, format!("NemoChonkRuntime::attach_ortho_proj failed: {e}")))?;
            }
            if !runner.rt.has_engram_graft() && (engram_alias.is_some() || engram_default_on) {
                return Err((
                    2,
                    "--engram-alias/--engram-default-on requires --engram-graft-dir, --engram-file, and --engram-donor-gguf".to_string(),
                ));
            }
            if !runner.rt.has_router_steer()
                && (router_steer_alias.is_some()
                    || router_steer_strength.is_some()
                    || router_steer_default_on)
            {
                return Err((
                    2,
                    "--router-steer-alias/--router-steer-strength/--router-steer-default-on requires --router-steer <PATH> or TI_NEMOCHONK_ROUTER_STEER".to_string(),
                ));
            }

            let total_vram_bytes = runner.vram_used_bytes();
            let vram_experts_loaded = runner.vram_expert_count();
            let zone_a_experts_loaded = runner.zone_a_expert_count();
            let nc_max_ctx = runner.max_context();
            let nc_slots = runner.rt.runtime_config().max_slots;
            let nc_mtp_k = runner.rt.runtime_config().mtp_draft_depth;
            let nc_trunk_quant = runner.rt.runtime_config().effective_trunk_quant().as_str();
            let nc_trunk_q8 = runner.rt.runtime_config().trunk_q8;
            let nc_graphs = runner.rt.runtime_config().use_cuda_graphs;
            let chunk = prefill_chunk.unwrap_or(2048).max(16);
            let default_model_id = match runner.rt.config().variant() {
                NemoChonkVariant::Flash422B => "nemochonk-flash-422b",
                _ => "nemochonk-nano-95b",
            };
            let model_id = model_id_override.unwrap_or_else(|| default_model_id.to_string());
            let lora_cfg = if runner.rt.has_lora() {
                let alias = lora_alias.unwrap_or_else(|| format!("{model_id}-uncensored"));
                if alias == model_id {
                    return Err((
                        2,
                        format!("--lora-alias '{alias}' must differ from base model id '{model_id}'"),
                    ));
                }
                Some(ServerLoraConfig {
                    alias,
                    adapter_hash: runner.rt.lora_hash(),
                    default_scale: lora_default_scale,
                })
            } else {
                None
            };
            let proj_cfg = if runner.rt.has_ortho_proj() {
                let def_strength = decensor_default_strength.unwrap_or_else(|| {
                    loaded_decensor_basis
                        .as_ref()
                        .map(|b| b.default_strength)
                        .unwrap_or(1.0)
                });
                Some(build_server_proj_config(
                    &model_id,
                    lora_cfg.as_ref(),
                    runner.rt.ortho_proj_hash(),
                    runner.rt.ortho_proj_mode(),
                    decensor_alias,
                    combo_alias,
                    def_strength,
                )?)
            } else {
                None
            };
            let engram_cfg = if runner.rt.has_engram_graft() {
                Some(build_server_engram_config(
                    &model_id,
                    lora_cfg.as_ref(),
                    proj_cfg.as_ref(),
                    runner.rt.engram_hash(),
                    runner.rt.runtime_config().engram.alpha,
                    runner.rt.engram_tau(),
                    runner.rt.engram_shuffled(),
                    engram_alias,
                    runner.rt.runtime_config().engram.default_on,
                )?)
            } else {
                None
            };
            let steer_cfg = if runner.rt.has_router_steer() {
                let def_strength = router_steer_strength.unwrap_or_else(|| {
                    loaded_router_steer
                        .as_ref()
                        .map(|b| b.default_strength)
                        .unwrap_or(runner.rt.runtime_config().router_steer_strength)
                });
                Some(build_server_steer_config(
                    &model_id,
                    lora_cfg.as_ref(),
                    proj_cfg.as_ref(),
                    engram_cfg.as_ref(),
                    runner.rt.router_steer_hash(),
                    runner.rt.router_steer_space(),
                    router_steer_alias,
                    def_strength,
                    router_steer_default_on,
                )?)
            } else {
                None
            };
            let lora_label = lora_cfg
                .as_ref()
                .map(|c| {
                    format!(
                        "{} (pairs={}, scale={:.2})",
                        c.alias,
                        runner.rt.lora_pair_count(),
                        c.default_scale
                    )
                })
                .unwrap_or_else(|| "off".to_string());
            let decensor_label = proj_cfg
                .as_ref()
                .map(|c| {
                    format!(
                        "{} (layers={}, mode={}, strength={:.2}, vram={:.2}MiB)",
                        c.alias,
                        runner.rt.ortho_proj_active_layers(),
                        c.mode.as_str(),
                        c.default_strength,
                        runner.rt.ortho_proj_vram_bytes() as f64 / (1024.0 * 1024.0)
                    )
                })
                .unwrap_or_else(|| "off".to_string());
            let engram_label = engram_cfg
                .as_ref()
                .map(|c| {
                    format!(
                        "{} (alpha={:.2}, tau={:.2}, shuffled={}, default_on={}, vram={:.2}MiB)",
                        c.alias,
                        c.default_alpha,
                        c.tau,
                        c.shuffled,
                        c.default_on,
                        runner.rt.engram_vram_bytes() as f64 / (1024.0 * 1024.0)
                    )
                })
                .unwrap_or_else(|| "off".to_string());
            let steer_label = steer_cfg
                .as_ref()
                .map(|c| {
                    format!(
                        "{} (layers={}, space={}, strength={:.2}, default_on={}, vram={:.1}KiB)",
                        c.alias,
                        runner.rt.router_steer_active_layers(),
                        c.space.as_str(),
                        c.default_strength,
                        c.default_on,
                        runner.rt.router_steer_vram_bytes() as f64 / 1024.0
                    )
                })
                .unwrap_or_else(|| "off".to_string());
            let tel = runner.telemetry();
            eprintln!(
                "[ti-server] loaded NemoChonk {} | model={} | lora={} | decensor={} | engram={} | steer={} | variant={} | dialect={:?} | isa={} | gpu={} | cublas={} | trunk_quant={} | trunk_q8={} | graphs={} | startup_ms={} | vram={:.2} GiB (vcache={}) | zone_a={:.2} GiB (experts={}) | slots={} | chunk={} | max_ctx={} | mtp_k={} | think_wrap={:.2} | queue={} | http://{}",
                gp.display(),
                model_id,
                lora_label,
                decensor_label,
                engram_label,
                steer_label,
                runner.rt.config().variant().as_str(),
                tok.dialect,
                tel.active_isa,
                tel.gpu_active,
                runner.rt.has_cublas(),
                nc_trunk_quant,
                nc_trunk_q8,
                nc_graphs,
                tel.startup_ms,
                total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                vram_experts_loaded,
                tel.zone_a_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                zone_a_experts_loaded,
                nc_slots,
                chunk,
                nc_max_ctx,
                nc_mtp_k,
                think_wrap_frac,
                MAX_ENGINE_QUEUE,
                addr
            );
            let sched_cfg = SchedulerConfig {
                max_slots: nc_slots,
                max_batch_tokens: chunk,
                prefill_chunk_size: chunk,
                interactive_batch_prefill_cap: 16,
                max_pending: MAX_ENGINE_QUEUE,
                ..SchedulerConfig::default()
            };
            let engine = EngineHandle::try_spawn_with_all_adapters(
                runner,
                sched_cfg,
                tok,
                ServerConfig {
                    model_id,
                    max_context: nc_max_ctx,
                    vram_experts_loaded,
                    total_vram_bytes,
                },
                think_wrap_frac,
                lora_cfg,
                proj_cfg,
                engram_cfg,
                steer_cfg,
            )
            .map_err(|e| (1, e))?;
            if contrastive_beta > 0.0 {
                engine.set_default_contrastive_beta(contrastive_beta);
            }
            let res = serve(listener, engine, Arc::clone(&stop));
            stop.store(true, Ordering::SeqCst);
            res.map_err(|e| (1, format!("[ti-server] error: {e}")))?;
            Ok(())
        }
        ResolvedModelTarget::MuseGguf(gp) => {
            if lora_include_experts {
                return Err((
                    2,
                    "--lora-include-experts is only supported for MoE models (DeepSeek-V4.1)".to_string(),
                ));
            }
            let mut rt_cfg = MuseRuntimeConfig::from_env().map_err(|e| (2, e))?;
            if let Some(lp) = lora_path.clone() {
                rt_cfg.lora_path = Some(lp);
            }
            rt_cfg.host_stage_token_embd = match std::env::var("TI_MUSE_HOST_EMBD") {
                Ok(raw) => {
                    let s = raw.trim().to_ascii_lowercase();
                    matches!(s.as_str(), "1" | "true" | "yes" | "on")
                }
                Err(_) => false,
            };
            if let Some(ms) = max_slots {
                rt_cfg.max_slots = ms;
            }
            if let Some(mc) = max_context_override {
                rt_cfg.max_context = mc;
            } else if max_kv_tokens_explicit {
                rt_cfg.max_context = max_kv_tokens;
            }
            if let Some(kq) = muse_kv_quant_override {
                rt_cfg.kv_quant = kq;
            }
            if let Some(cg) = cuda_graphs_explicit {
                rt_cfg.enable_cuda_graphs = cg;
            }
            if let Ok(raw) = std::env::var("TI_MUSE_CUDA_GRAPHS") {
                let s = raw.trim().to_ascii_lowercase();
                rt_cfg.enable_cuda_graphs = !matches!(s.as_str(), "0" | "false" | "no" | "off");
            }
            if let Ok(raw) = std::env::var("TI_MUSE_ADAPTIVE_DFLASH2") {
                let s = raw.trim().to_ascii_lowercase();
                rt_cfg.enable_hybridspec = !matches!(s.as_str(), "0" | "false" | "no" | "off");
            }
            let effective_dflash2 = dflash2_path.or_else(|| {
                std::env::var("TI_MUSE_DFLASH2_GGUF")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
                    .map(PathBuf::from)
            });
            rt_cfg.enable_dflash2 = effective_dflash2.is_some();
            if let Some(dk) = dflash2_max_k {
                if dk == 0 {
                    rt_cfg.enable_dflash2 = false;
                } else {
                    rt_cfg.dflash2_n_max = dk.min(DFLASH2_DEFAULT_BLOCK_SIZE - 1);
                }
            }
            let cap_mib = vram_cap_mib.unwrap_or(MUSE_VRAM_TARGET_CAP_MIB);

            let gm = GgufModel::open_with_mmap_limit(&gp, 0)
                .map_err(|e| (1, format!("open Muse GGUF {}: {e}", gp.display())))?;
            let tok = Hy4Tokenizer::from_gguf(&gm)
                .map_err(|e| (1, format!("load Muse GGUF tokenizer: {e}")))?;
            drop(gm);

            let mut runner = if muse_cpu_fallback {
                MuseModelRunner::open_cpu_fallback(&gp, effective_dflash2.as_deref(), rt_cfg)
                    .map_err(|e| (1, format!("MuseModelRunner::open_cpu_fallback failed: {e}")))?
            } else {
                MuseModelRunner::open(&gp, effective_dflash2.as_deref(), rt_cfg, cap_mib)
                    .map_err(|e| (1, format!("MuseModelRunner::open failed: {e}")))?
            };
            if let Some(ref basis) = loaded_decensor_basis {
                runner
                    .rt
                    .attach_ortho_proj(basis, decensor_mode_override)
                    .map_err(|e| (1, format!("MuseRuntime::attach_ortho_proj failed: {e}")))?;
            }

            let total_vram_bytes = runner.vram_used_bytes();
            let muse_max_ctx = runner.max_context();
            let muse_slots = runner.rt.runtime_config().max_slots;
            let muse_graphs = runner.rt.runtime_config().enable_cuda_graphs;
            let muse_dflash2 = runner.rt.has_dflash2();
            let muse_dflash_n = runner.rt.runtime_config().dflash2_n_max;
            let muse_embd_gpu = runner.rt.is_token_embd_gpu();
            let chunk = prefill_chunk.unwrap_or(1024).max(16);
            let model_id = model_id_override.unwrap_or_else(|| "muse-glimmer-30b".to_string());
            let lora_cfg = if runner.rt.has_lora() {
                let alias = lora_alias.unwrap_or_else(|| format!("{model_id}-uncensored"));
                if alias == model_id {
                    return Err((
                        2,
                        format!("--lora-alias '{alias}' must differ from base model id '{model_id}'"),
                    ));
                }
                Some(ServerLoraConfig {
                    alias,
                    adapter_hash: runner.rt.lora_hash(),
                    default_scale: lora_default_scale,
                })
            } else {
                None
            };
            let proj_cfg = if runner.rt.has_ortho_proj() {
                let def_strength = decensor_default_strength.unwrap_or_else(|| {
                    loaded_decensor_basis
                        .as_ref()
                        .map(|b| b.default_strength)
                        .unwrap_or(1.0)
                });
                Some(build_server_proj_config(
                    &model_id,
                    lora_cfg.as_ref(),
                    runner.rt.ortho_proj_hash(),
                    runner.rt.ortho_proj_mode(),
                    decensor_alias,
                    combo_alias,
                    def_strength,
                )?)
            } else {
                None
            };
            let lora_label = lora_cfg
                .as_ref()
                .map(|c| {
                    format!(
                        "{} (pairs={}, scale={:.3}, vram={:.2}MiB)",
                        c.alias,
                        runner.rt.lora_pair_count(),
                        c.default_scale,
                        runner.rt.lora_vram_bytes() as f64 / (1024.0 * 1024.0)
                    )
                })
                .unwrap_or_else(|| "off".to_string());
            let decensor_label = proj_cfg
                .as_ref()
                .map(|c| {
                    format!(
                        "{} (layers={}, mode={}, strength={:.2}, vram={:.2}MiB)",
                        c.alias,
                        runner.rt.ortho_proj_active_layers(),
                        c.mode.as_str(),
                        c.default_strength,
                        runner.rt.ortho_proj_vram_bytes() as f64 / (1024.0 * 1024.0)
                    )
                })
                .unwrap_or_else(|| "off".to_string());
            let tel = runner.telemetry();
            eprintln!(
                "[ti-server] loaded Muse-Glimmer {} | model={} | lora={} | decensor={} | dialect={:?} | gpu={} | embd_gpu={} | cublas={} | dflash2={} (n_max={}) | graphs={} | startup_ms={} | vram={:.2} GiB | slots={} | chunk={} | max_ctx={} | think_wrap={:.2} | queue={} | http://{}",
                gp.display(),
                model_id,
                lora_label,
                decensor_label,
                tok.dialect,
                tel.gpu_active,
                muse_embd_gpu,
                runner.rt.has_cublas(),
                muse_dflash2,
                muse_dflash_n,
                muse_graphs,
                tel.startup_ms,
                total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                muse_slots,
                chunk,
                muse_max_ctx,
                think_wrap_frac,
                MAX_ENGINE_QUEUE,
                addr
            );
            let sched_cfg = SchedulerConfig {
                max_slots: muse_slots,
                max_batch_tokens: chunk,
                prefill_chunk_size: chunk,
                interactive_batch_prefill_cap: 16,
                max_pending: MAX_ENGINE_QUEUE,
                ..SchedulerConfig::default()
            };
            let engine = EngineHandle::try_spawn_with_adapters(
                runner,
                sched_cfg,
                tok,
                ServerConfig {
                    model_id,
                    max_context: muse_max_ctx,
                    vram_experts_loaded: 0,
                    total_vram_bytes,
                },
                think_wrap_frac,
                lora_cfg,
                proj_cfg,
            )
            .map_err(|e| (1, e))?;
            if contrastive_beta > 0.0 {
                engine.set_default_contrastive_beta(contrastive_beta);
            }
            let res = serve(listener, engine, Arc::clone(&stop));
            stop.store(true, Ordering::SeqCst);
            res.map_err(|e| (1, format!("[ti-server] error: {e}")))?;
            Ok(())
        }
        ResolvedModelTarget::Inkling2Gguf(gp) => {
            if lora_path.is_some() {
                return Err((
                    2,
                    "--lora is supported only for NemoChonk (--nemochonk-gguf), DeepSeek-V4.1 (--gguf), and Muse-Glimmer (--muse-gguf)".to_string(),
                ));
            }
            let mut rt_cfg = Inkling2RuntimeConfig::from_env()
                .map_err(|e| (2, format!("Inkling2RuntimeConfig::from_env failed: {e}")))?;
            if let Some(t) = threads_explicit {
                rt_cfg.n_threads = t;
            }
            if let Some(ms) = max_slots {
                rt_cfg.max_slots = ms;
            }
            if let Some(mc) = max_context_override {
                rt_cfg.max_context = mc;
            } else if max_kv_tokens_explicit {
                rt_cfg.max_context = max_kv_tokens;
            }
            if let Some(kq) = inkling2_kv_quant_override {
                rt_cfg.kv_quant = kq;
            }
            if let Some(vc) = vram_cap_mib {
                rt_cfg.vram_cap_mib = vc.min(INKLING2_VRAM_HARD_CAP_MIB);
            }
            let effective_dspark = inkling2_dspark_path.or_else(|| {
                rt_cfg.dspark_path.clone().or_else(|| {
                    std::env::var("TI_INKLING2_DSPARK_GGUF")
                        .ok()
                        .filter(|s| !s.trim().is_empty())
                        .map(PathBuf::from)
                })
            });
            rt_cfg.dspark_enabled = effective_dspark.is_some();
            rt_cfg.dspark_path = effective_dspark.clone();

            let gm = GgufModel::open_with_mmap_limit(&gp, 0)
                .map_err(|e| (1, format!("open Inkling-2 GGUF {}: {e}", gp.display())))?;
            let tok = Hy4Tokenizer::from_gguf(&gm)
                .map_err(|e| (1, format!("load Inkling-2 GGUF tokenizer: {e}")))?;
            drop(gm);

            let runner = if inkling2_cpu_fallback {
                Inkling2ModelRunner::open_cpu_fallback(&gp, effective_dspark.as_deref(), rt_cfg)
                    .map_err(|e| {
                        (1, format!("Inkling2ModelRunner::open_cpu_fallback failed: {e}"))
                    })?
            } else {
                Inkling2ModelRunner::open(&gp, effective_dspark.as_deref(), rt_cfg)
                    .map_err(|e| (1, format!("Inkling2ModelRunner::open failed: {e}")))?
            };

            let total_vram_bytes = runner.vram_used_bytes();
            let ink_max_ctx = runner.max_context();
            let ink_slots = runner.rt.runtime_config().max_slots;
            let ink_dspark = runner.rt.has_dspark();
            let chunk = prefill_chunk.unwrap_or(512).max(16);
            let model_id = model_id_override.unwrap_or_else(|| "inkling-2-mini".to_string());
            let tel = runner.telemetry();
            eprintln!(
                "[ti-server] loaded Inkling-2 {} | model={} | dialect={:?} | gpu={} | dspark={} | startup_ms={} | vram={:.2} GiB | slots={} | chunk={} | max_ctx={} | think_wrap={:.2} | queue={} | http://{}",
                gp.display(),
                model_id,
                tok.dialect,
                tel.gpu_active,
                ink_dspark,
                tel.startup_ms,
                total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                ink_slots,
                chunk,
                ink_max_ctx,
                think_wrap_frac,
                MAX_ENGINE_QUEUE,
                addr
            );
            let sched_cfg = SchedulerConfig {
                max_slots: ink_slots,
                max_batch_tokens: chunk,
                prefill_chunk_size: chunk,
                interactive_batch_prefill_cap: 16,
                max_pending: MAX_ENGINE_QUEUE,
                ..SchedulerConfig::default()
            };
            let engine = EngineHandle::try_spawn_with_think_wrap_frac(
                runner,
                sched_cfg,
                tok,
                ServerConfig {
                    model_id,
                    max_context: ink_max_ctx,
                    vram_experts_loaded: 0,
                    total_vram_bytes,
                },
                think_wrap_frac,
            )
            .map_err(|e| (1, e))?;
            if contrastive_beta > 0.0 {
                engine.set_default_contrastive_beta(contrastive_beta);
            }
            let res = serve(listener, engine, Arc::clone(&stop));
            stop.store(true, Ordering::SeqCst);
            res.map_err(|e| (1, format!("[ti-server] error: {e}")))?;
            Ok(())
        }
        ResolvedModelTarget::Hy4Gguf {
            path: gp,
            tokenizer_dir,
        } => {
            if lora_path.is_some() {
                return Err((
                    2,
                    "--lora is supported only for NemoChonk (--nemochonk-gguf), DeepSeek-V4.1 (--gguf), and Muse-Glimmer (--muse-gguf)".to_string(),
                ));
            }
            if cli_draft_mode == CliDraftMode::Dfly21 && hy4_dfly21_path.is_none() {
                return Err((2, "--draft dfly21 requires --hy4-dfly21 <PATH>".to_string()));
            }
            let hy4_draft_mode = match cli_draft_mode {
                CliDraftMode::Off => DraftMode::Off,
                CliDraftMode::Dfly2 | CliDraftMode::Dfly21 => DraftMode::Dfly2,
            };
            let env_cfg = Hy4GgufRuntimeConfig::from_env().map_err(|e| (2, e))?;
            let hy4g_slots = max_slots.unwrap_or(4);
            let eff_max_kv = max_context_override.unwrap_or(max_kv_tokens);
            let chunk = prefill_chunk.unwrap_or(DEFAULT_PREFILL_CHUNK).max(16);
            let effective_engram = hy4_engram_path.or(engram_path).or_else(|| {
                std::env::var("TI_HY4_ENGRAM_GGUF")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
                    .map(PathBuf::from)
            });

            let tok = if let Some(td) = tokenizer_dir {
                Hy4Tokenizer::from_hf_tokenizer_dir(&td)
                    .map_err(|e| (1, format!("load HF tokenizer from {}: {e}", td.display())))?
            } else {
                let hdr = GgufModel::open_with_mmap_limit(&gp, 0)
                    .map_err(|e| (1, format!("open Hy4 GGUF headers {}: {e}", gp.display())))?;
                Hy4Tokenizer::from_gguf(&hdr)
                    .map_err(|e| (1, format!("load Hy4 GGUF tokenizer: {e}")))?
            };

            let mut opts = Hy4GgufRuntimeOptions::default();
            opts.threads = threads_explicit.unwrap_or(env_cfg.threads);
            opts.vram_cap_mib = vram_cap_mib.unwrap_or(env_cfg.vram_cap_mib);
            opts.zone_a_cap_mib = env_cfg.zone_a_cap_mib;
            opts.hist1024_sampling = env_cfg.hist1024_sampling;
            opts.hugetlb_1g = env_cfg.hugetlb_1g;
            opts.deterministic = env_cfg.deterministic;
            opts.strict_node0 = env_cfg.strict_node0;
            if let Some(ve) = vram_experts_mib {
                opts.vram_experts_mib = ve;
            }
            if let Some(vf) = vcache_frac_explicit {
                opts.vcache_frac = vf;
            }
            if let Some(vd) = vcache_decay_explicit {
                opts.vcache_decay = vd as f32;
            }
            if let Some(sw) = vcache_max_swaps_explicit {
                opts.vcache_max_swaps = sw;
            }
            opts.max_kv_tokens = eff_max_kv;
            opts.kv_dtype = kv_dtype;
            opts.prec.kv_q8 = kv_dtype == KvDtype::Q8;
            opts.max_swa_slots = hy4g_slots;
            opts.dsa_kv_host = dsa_kv_host;
            opts.use_cuda_graphs = cuda_graphs_explicit.unwrap_or(use_cuda_graphs);
            opts.prefill_chunk = chunk;
            opts.draft_mode = hy4_draft_mode;
            opts.dfly21_path = hy4_dfly21_path;
            opts.dfly21_quant = dfly21_quant_override.unwrap_or(env_cfg.dfly21_quant);
            if let Some(dk) = dfly_max_k_explicit {
                opts.dfly_max_k = dk;
            }
            if let Some(dc) = dfly_conf_explicit {
                opts.dfly_conf_threshold = dc;
            }
            opts.expert_profile_path = expert_profile;
            opts.record_profile_path = record_expert_profile;
            opts.decensor_basis_path = decensor_basis_path;
            opts.decensor_strength = 0.0;
            opts.router_steer_path = router_steer_path;
            opts.router_steer_strength = 0.0;

            let model_id = model_id_override.unwrap_or_else(|| "hy4.1-flash".to_string());
            let proj_cfg = if let Some(ref basis) = loaded_decensor_basis {
                let def_strength = decensor_default_strength.unwrap_or(basis.default_strength);
                let proj_mode = decensor_mode_override.unwrap_or(basis.mode);
                Some(build_server_proj_config(
                    &model_id,
                    None,
                    basis.proj_hash_u64(),
                    proj_mode,
                    decensor_alias,
                    combo_alias,
                    def_strength,
                )?)
            } else {
                None
            };
            let steer_cfg = if let Some(ref steer) = loaded_router_steer {
                let def_strength = router_steer_strength.unwrap_or(steer.default_strength);
                Some(build_server_steer_config(
                    &model_id,
                    None,
                    proj_cfg.as_ref(),
                    None,
                    steer.steer_hash_u64(),
                    steer.space,
                    router_steer_alias,
                    def_strength,
                    router_steer_default_on,
                )?)
            } else {
                None
            };

            let dfly_max_k_eff = opts.dfly_max_k;
            let hist1024_eff = opts.hist1024_sampling;
            let hugetlb_eff = opts.hugetlb_1g;
            let dfly21_quant_eff = opts.dfly21_quant;
            let runner = Hy4GgufModelRunner::open(&gp, effective_engram.as_deref(), opts)
                .map_err(|e| (1, format!("Hy4GgufModelRunner::open failed: {e}")))?;

            let mut sched_cfg = SchedulerConfig {
                max_slots: hy4g_slots,
                max_batch_tokens: runner.max_chunk().max(16),
                prefill_chunk_size: runner.max_chunk().max(16),
                interactive_batch_prefill_cap: 16,
                max_pending: MAX_ENGINE_QUEUE,
                ..SchedulerConfig::default()
            };
            let kv_blocks = runner.rt.kv_budget_blocks();
            if kv_blocks > 0 {
                sched_cfg.kv_budget_blocks_override = Some(kv_blocks);
            }
            let total_vram_bytes = runner.vram_used_bytes();
            let vram_experts_loaded = runner.vram_expert_count();
            let hy4g_max_ctx = runner.max_context();
            let decensor_label = proj_cfg
                .as_ref()
                .map(|c| {
                    format!(
                        "{} (mode={}, strength={:.2})",
                        c.alias,
                        c.mode.as_str(),
                        c.default_strength
                    )
                })
                .unwrap_or_else(|| "off".to_string());
            let steer_label = steer_cfg
                .as_ref()
                .map(|c| {
                    format!(
                        "{} (space={}, strength={:.2}, default_on={})",
                        c.alias,
                        c.space.as_str(),
                        c.default_strength,
                        c.default_on
                    )
                })
                .unwrap_or_else(|| "off".to_string());
            eprintln!(
                "[ti-server] loaded Hy4.1 GGUF {} | model={} | tag_ns={} | engram={} | dfly21={} (quant={}, k={}) | decensor={} | steer={} | vram={:.2} GiB | zone_a={:.2} GiB | vram_experts={} | hist1024={} | hugetlb_1g={} | slots={} | chunk={} | max_kv={} | think_wrap={:.2} | queue={} | http://{}",
                gp.display(),
                model_id,
                tok.hy4_tag_namespace(),
                runner.has_engram(),
                runner.has_dfly21(),
                dfly21_quant_eff.as_str(),
                dfly_max_k_eff,
                decensor_label,
                steer_label,
                total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                runner.zone_a_used_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                vram_experts_loaded,
                hist1024_eff,
                hugetlb_eff,
                hy4g_slots,
                runner.max_chunk(),
                hy4g_max_ctx,
                think_wrap_frac,
                MAX_ENGINE_QUEUE,
                addr
            );
            let engine = EngineHandle::try_spawn_with_all_adapters(
                runner,
                sched_cfg,
                tok,
                ServerConfig {
                    model_id,
                    max_context: hy4g_max_ctx,
                    vram_experts_loaded,
                    total_vram_bytes,
                },
                think_wrap_frac,
                None,
                proj_cfg,
                None,
                steer_cfg,
            )
            .map_err(|e| (1, e))?;
            if contrastive_beta > 0.0 {
                engine.set_default_contrastive_beta(contrastive_beta);
            }
            let res = serve(listener, engine, Arc::clone(&stop));
            stop.store(true, Ordering::SeqCst);
            res.map_err(|e| (1, format!("[ti-server] error: {e}")))?;
            Ok(())
        }
        ResolvedModelTarget::Strata(sp) => {
            if lora_path.is_some() {
                return Err((
                    2,
                    "--lora is supported only for NemoChonk (--nemochonk-gguf), DeepSeek-V4.1 (--gguf), and Muse-Glimmer (--muse-gguf)".to_string(),
                ));
            }
            let draft_mode = match cli_draft_mode {
                CliDraftMode::Off => DraftMode::Off,
                CliDraftMode::Dfly2 => DraftMode::Dfly2,
                CliDraftMode::Dfly21 => {
                    return Err((
                        2,
                        "--draft dfly21 is supported only for Hy4.1-flash (--hy4-gguf)".to_string(),
                    ));
                }
            };
            let hy4_slots = max_slots.unwrap_or(16);
            let chunk = prefill_chunk.unwrap_or(DEFAULT_PREFILL_CHUNK);
            let mut sched_cfg = SchedulerConfig {
                max_slots: hy4_slots,
                max_batch_tokens: chunk.max(16),
                prefill_chunk_size: chunk.max(16),
                interactive_batch_prefill_cap: 16,
                max_pending: MAX_ENGINE_QUEUE,
                ..SchedulerConfig::default()
            };
            let tok = {
                let sf = StrataFile::open(&sp)
                    .map_err(|e| (1, format!("open strata {}: {e}", sp.display())))?;
                Hy4Tokenizer::from_strata(&sf)
                    .map_err(|e| (1, format!("load Section-0 tokenizer: {e}")))?
            };
            let mut rt = Hy4GpuRuntime::load_with_options(
                &sp,
                engram_path.as_deref(),
                GpuRuntimeOptions {
                    mmap_experts,
                    threads,
                    vram_experts_mib: vram_experts_mib.unwrap_or(11264),
                    max_kv_tokens,
                    kv_dtype,
                    dsa_kv_host,
                    max_swa_slots: hy4_slots,
                    use_cuda_graphs,
                    prefill_chunk: chunk,
                    prefill_cpu_frac,
                    vcache_frac,
                    vcache_decay,
                    vcache_max_swaps,
                    pcie_miss_frac,
                    moe_hi,
                    draft_mode,
                    dfly_max_k,
                    dfly_conf_threshold: dfly_conf,
                    expert_profile_path: expert_profile,
                    record_profile_path: record_expert_profile,
                },
            )
            .map_err(|e| (1, format!("Hy4GpuRuntime::load failed: {e}")))?;
            rt.prec.fp16_act = fp16_act;
            if rt.kv_pool.max_dsa_blocks > 0 {
                sched_cfg.kv_budget_blocks_override = Some(rt.kv_pool.max_dsa_blocks);
            }
            let total_vram_bytes = rt.total_vram_bytes;
            let vram_experts_loaded = rt.vram_experts_loaded;
            let model_id = model_id_override.unwrap_or_else(|| "hy4-flash".to_string());
            eprintln!(
                "[ti-server] loaded {} | model={} | vram={:.2} GiB | vram_experts={} (vcache={}) | moe_act={} | draft={} (k={}) | cublas={} | graphs={} | chunk={} | max_kv={} | dsa_kv={} | slots={} | think_wrap={:.2} | queue={} | http://{}",
                sp.display(),
                model_id,
                total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                vram_experts_loaded,
                rt.vcache.n_slots,
                if moe_hi { "hi" } else { "q8" },
                draft_mode.as_str(),
                dfly_max_k,
                rt.has_cublas,
                rt.use_cuda_graphs,
                rt.prefill_chunk,
                max_kv_tokens,
                if dsa_kv_host { "host-uva" } else { "vram" },
                hy4_slots,
                think_wrap_frac,
                MAX_ENGINE_QUEUE,
                addr
            );

            let engine = EngineHandle::try_spawn_with_think_wrap_frac(
                rt,
                sched_cfg,
                tok,
                ServerConfig {
                    model_id,
                    max_context: max_kv_tokens,
                    vram_experts_loaded,
                    total_vram_bytes,
                },
                think_wrap_frac,
            )
            .map_err(|e| (1, e))?;
            if contrastive_beta > 0.0 {
                engine.set_default_contrastive_beta(contrastive_beta);
            }
            let res = serve(listener, engine, Arc::clone(&stop));
            stop.store(true, Ordering::SeqCst);
            res.map_err(|e| (1, format!("[ti-server] error: {e}")))?;
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_server_proj_config(
    model_id: &str,
    lora_cfg: Option<&ServerLoraConfig>,
    proj_hash: u64,
    proj_mode: OrthoProjMode,
    decensor_alias: Option<String>,
    combo_alias: Option<String>,
    default_strength: f32,
) -> Result<ServerOrthoProjConfig, (i32, String)> {
    let alias = decensor_alias.unwrap_or_else(|| format!("{model_id}-decensored"));
    if alias == model_id {
        return Err((
            2,
            format!("--decensor-alias '{alias}' must differ from base model id '{model_id}'"),
        ));
    }
    if let Some(lc) = lora_cfg {
        if alias == lc.alias {
            return Err((
                2,
                format!(
                    "--decensor-alias '{alias}' must differ from --lora-alias '{}'",
                    lc.alias
                ),
            ));
        }
    }
    let resolved_combo = if lora_cfg.is_some() {
        let ca = combo_alias.unwrap_or_else(|| format!("{model_id}-uncensored-decensored"));
        if ca == model_id || ca == alias || lora_cfg.is_some_and(|lc| ca == lc.alias) {
            return Err((
                2,
                format!("--combo-alias '{ca}' must differ from base, lora, and decensor aliases"),
            ));
        }
        Some(ca)
    } else {
        None
    };
    Ok(ServerOrthoProjConfig {
        alias,
        combo_alias: resolved_combo,
        proj_hash,
        default_strength,
        mode: proj_mode,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_server_engram_config(
    model_id: &str,
    lora_cfg: Option<&ServerLoraConfig>,
    proj_cfg: Option<&ServerOrthoProjConfig>,
    engram_hash: u64,
    default_alpha: f32,
    tau: f32,
    shuffled: bool,
    engram_alias: Option<String>,
    default_on: bool,
) -> Result<ServerEngramConfig, (i32, String)> {
    let alias = engram_alias.unwrap_or_else(|| format!("{model_id}-engram"));
    if alias == model_id {
        return Err((
            2,
            format!("--engram-alias '{alias}' must differ from base model id '{model_id}'"),
        ));
    }
    if lora_cfg.is_some_and(|lc| alias == lc.alias) {
        return Err((
            2,
            format!("--engram-alias '{alias}' must differ from --lora-alias"),
        ));
    }
    if proj_cfg
        .is_some_and(|pc| alias == pc.alias || pc.combo_alias.as_deref() == Some(alias.as_str()))
    {
        return Err((
            2,
            format!("--engram-alias '{alias}' must differ from --decensor-alias / --combo-alias"),
        ));
    }
    Ok(ServerEngramConfig {
        alias,
        engram_hash,
        default_alpha,
        tau,
        shuffled,
        default_on,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_server_steer_config(
    model_id: &str,
    lora_cfg: Option<&ServerLoraConfig>,
    proj_cfg: Option<&ServerOrthoProjConfig>,
    engram_cfg: Option<&ServerEngramConfig>,
    steer_hash: u64,
    space: RouterSteerSpace,
    steer_alias: Option<String>,
    default_strength: f32,
    default_on: bool,
) -> Result<ServerRouterSteerConfig, (i32, String)> {
    let alias = steer_alias.unwrap_or_else(|| format!("{model_id}-steered"));
    if alias == model_id {
        return Err((
            2,
            format!("--router-steer-alias '{alias}' must differ from base model id '{model_id}'"),
        ));
    }
    if lora_cfg.is_some_and(|lc| alias == lc.alias) {
        return Err((
            2,
            format!("--router-steer-alias '{alias}' must differ from --lora-alias"),
        ));
    }
    if proj_cfg
        .is_some_and(|pc| alias == pc.alias || pc.combo_alias.as_deref() == Some(alias.as_str()))
    {
        return Err((
            2,
            format!("--router-steer-alias '{alias}' must differ from --decensor-alias / --combo-alias"),
        ));
    }
    if engram_cfg.is_some_and(|ec| alias == ec.alias) {
        return Err((
            2,
            format!("--router-steer-alias '{alias}' must differ from --engram-alias"),
        ));
    }
    Ok(ServerRouterSteerConfig {
        alias,
        steer_hash,
        default_strength,
        space,
        default_on,
    })
}

fn main() {
    if let Err((code, msg)) = run() {
        eprintln!("{msg}");
        std::process::exit(code);
    }
}
