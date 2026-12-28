mod actor;
mod anthropic;
mod holdback;
mod openai;
mod parser;
mod server;

use std::time::Duration;

use ti_sched::{ThinkGuardChannelRules, ThinkGuardConfig, DEFAULT_THINK_WRAP_FRAC};

pub use crate::telemetry::{
    AtomicPhaseTelemetry, ControlChannelStats, EngineKind, PhaseMetricsSnapshot,
    PhaseTelemetryData,
};
use crate::tokenizer::Hy4Tokenizer;

pub use actor::{
    CancelOnDrop, ControlCommand, ControlReceiver, ControlSender, EngineHandle,
    ServerCassetteConfig, ServerConfig, ServerEngramConfig, ServerLoraConfig,
    ServerOrthoProjConfig, ServerRouterSteerConfig, SubmitError, MAX_CONSECUTIVE_STEP_ERRORS,
    control_channel, is_fatal_cuda_error, is_unrecoverable_step_error, resolve_adapter_request,
    resolve_adapter_request_v3, resolve_cassette_request, resolve_lora_request,
};
pub use anthropic::{AnthropicSseEncoder, AnthropicSseStream, write_anthropic_sse_response};
pub use holdback::ToolTagHoldback;
pub use openai::{OpenAiSseEncoder, OpenAiSseStream, format_openai_timings_ms, write_openai_sse_response};
pub use parser::{
    CONTRASTIVE_BETA_MIN, CassetteRequestSpec, DECENSOR_STRENGTH_MAX, DECENSOR_STRENGTH_MIN,
    ENGRAM_ALPHA_MAX, ENGRAM_ALPHA_MIN, HttpParseError, HttpRequest, LORA_SCALE_MAX,
    LORA_SCALE_MIN, ROUTER_STEER_STRENGTH_MAX, ROUTER_STEER_STRENGTH_MIN, SamplingPenalties,
    format_tool_calls_json, parse_anthropic_thinking_budget, parse_cassette_request,
    parse_contrastive_beta, parse_decensor_strength, parse_effort_openai, parse_engram_alpha,
    parse_lora_scale, parse_openai_tools, parse_reasoning_budget_openai,
    parse_router_steer_strength, parse_sampling, parse_sampling_checked, parse_sampling_penalties,
    read_http_request, read_http_request_with_limits,
};
pub use server::{
    DisconnectProbe, NoopDisconnectProbe, TcpDisconnectProbe, bind_and_run_background,
    bind_and_run_background_with_limit, dispatch_request_to_writer,
    dispatch_request_to_writer_with_probe, handle_http_stream, handle_http_stream_with_probe,
    serve, serve_with_max_connections,
};

pub const MAX_CONNECTIONS: usize = 64;
pub const MAX_ENGINE_QUEUE: usize = 128;
pub const MAX_CONTROL_QUEUE: usize = 256;
pub const MAX_HEADER_BYTES: usize = 64 * 1024;
pub const MAX_HEADER_COUNT: usize = 128;
pub const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;
pub const SOCKET_READ_TIMEOUT: Duration = Duration::from_secs(30);
pub const SOCKET_WRITE_TIMEOUT: Duration = Duration::from_secs(30);
pub const SSE_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(15);
pub const DISCONNECT_POLL_INTERVAL: Duration = Duration::from_millis(25);
pub const THINK_WRAP_PROMPT_TEXT: &str =
    "\n\nI have thought about this long enough; time to give my answer.\n";
pub const MUSE_THINK_WRAP_SUFFIX: &str = "<|start|>assistant to=user<|message|>";

pub fn build_think_guard(tok: &Hy4Tokenizer, wrap_frac: f32) -> Option<ThinkGuardConfig> {
    let close_id = tok.think_close_id?;
    let mut wrap_tokens = tok.encode_segment(THINK_WRAP_PROMPT_TEXT, false);
    wrap_tokens.push(close_id);
    let is_muse = tok.dialect == crate::tokenizer::ChatDialect::Muse;
    if is_muse {
        wrap_tokens.extend(tok.encode_segment(MUSE_THINK_WRAP_SUFFIX, true));
    }
    Some(ThinkGuardConfig {
        think_open_id: if is_muse { None } else { tok.think_open_id },
        think_close_id: Some(close_id),
        wrap_tokens,
        wrap_frac: if wrap_frac.is_finite() {
            wrap_frac.clamp(0.0, 0.98)
        } else {
            DEFAULT_THINK_WRAP_FRAC
        },
        enable_loop_break: true,
    })
}

pub fn build_think_guard_rules(tok: &Hy4Tokenizer) -> ThinkGuardChannelRules {
    if tok.dialect != crate::tokenizer::ChatDialect::Muse {
        return ThinkGuardChannelRules::default();
    }
    let mut open_seqs = Vec::new();
    for pat in [" to=self<|message|>", "to=self<|message|>"] {
        let seq = tok.encode_segment(pat, true);
        if !seq.is_empty() && !open_seqs.contains(&seq) {
            open_seqs.push(seq);
        }
    }
    let mut eos_retry_tokens = Vec::new();
    if let Some(close_id) = tok.think_close_id {
        eos_retry_tokens.push(close_id);
        eos_retry_tokens.extend(tok.encode_segment(MUSE_THINK_WRAP_SUFFIX, true));
    }
    ThinkGuardChannelRules {
        open_seqs,
        eos_retry_tokens,
    }
}
