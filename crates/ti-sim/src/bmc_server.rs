use std::io::{self, Write};

use ti_format::json::{parse_json, JVal};
use ti_sched::{FinishReason, StepDelta, StepEvent};
use ti_server::http::{
    write_anthropic_sse_response, write_openai_sse_response, AnthropicSseEncoder, OpenAiSseEncoder,
};
use ti_server::tokenizer::{
    ChatDialect, Hy4Tokenizer, ToolSpec, DSV41_DSML_CALLS_CLOSE, DSV41_DSML_CALLS_OPEN,
    DSV41_THINK_CLOSE, DSV41_THINK_OPEN, HY4_EOS_ID, HY4_THINK_CLOSE_ID, HY4_THINK_OPEN_ID,
    QWEN_IM_END_ID, QWEN_THINK_CLOSE_ID, QWEN_THINK_OPEN_ID, QWEN_TOOL_CALL_CLOSE,
    QWEN_TOOL_CALL_CLOSE_ID, QWEN_TOOL_CALL_OPEN, QWEN_TOOL_CALL_OPEN_ID, TOK_ARG_KEY_CLOSE,
    TOK_ARG_KEY_OPEN, TOK_ARG_VAL_CLOSE, TOK_ARG_VAL_OPEN, TOK_TOOL_CALLS_CLOSE,
    TOK_TOOL_CALLS_OPEN, TOK_TOOL_CALL_CLOSE, TOK_TOOL_CALL_OPEN,
};

use crate::bmc_dst::BmcStats;
use crate::harness::{check_invariant, SimConfig, SimFailure, SimReport};

pub const SUITE: &str = "bmc_server";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SseAction {
    ThinkOpen,
    ThinkClose,
    TextAscii,
    Utf8Emoji,
    ToolBlock,
    StopTok,
}

const SSE_ACTIONS: &[SseAction] = &[
    SseAction::ThinkOpen,
    SseAction::ThinkClose,
    SseAction::TextAscii,
    SseAction::Utf8Emoji,
    SseAction::ToolBlock,
    SseAction::StopTok,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DialectCase {
    Hy4,
    Qwen35,
    DeepSeekV41,
}

struct FailAfterWriter {
    buf: Vec<u8>,
    ops_remaining: usize,
    ops_done: usize,
    failed: bool,
}

impl FailAfterWriter {
    fn unlimited() -> Self {
        Self {
            buf: Vec::new(),
            ops_remaining: usize::MAX,
            ops_done: 0,
            failed: false,
        }
    }

    fn with_limit(limit: usize) -> Self {
        Self {
            buf: Vec::new(),
            ops_remaining: limit,
            ops_done: 0,
            failed: false,
        }
    }
}

impl Write for FailAfterWriter {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.ops_remaining == 0 {
            self.failed = true;
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "bmc injected write failure",
            ));
        }
        self.ops_remaining -= 1;
        self.ops_done += 1;
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.ops_remaining == 0 {
            self.failed = true;
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "bmc injected flush failure",
            ));
        }
        self.ops_remaining -= 1;
        self.ops_done += 1;
        Ok(())
    }
}

fn build_tokenizer(dialect: DialectCase) -> Hy4Tokenizer {
    match dialect {
        DialectCase::Hy4 => Hy4Tokenizer::mock_tokenizer(),
        DialectCase::Qwen35 => Hy4Tokenizer::mock_qwen_tokenizer(ChatDialect::Qwen35),
        DialectCase::DeepSeekV41 => {
            let mut tok = Hy4Tokenizer::mock_tokenizer();
            tok.dialect = ChatDialect::DeepSeekV41;
            tok.think_open_str = DSV41_THINK_OPEN;
            tok.think_close_str = DSV41_THINK_CLOSE;
            tok
        }
    }
}

fn sample_tools() -> Vec<ToolSpec> {
    vec![ToolSpec {
        name: "read_file".to_string(),
        description: "Read file".to_string(),
        parameters_json: r#"{"type":"object","properties":{"path":{"type":"string"}}}"#.to_string(),
    }]
}

fn push_ascii(out: &mut Vec<i32>, s: &str) {
    out.extend(s.as_bytes().iter().map(|&b| b as i32));
}

fn expand_action(dialect: DialectCase, act: SseAction, out: &mut Vec<i32>) {
    match act {
        SseAction::ThinkOpen => match dialect {
            DialectCase::Hy4 | DialectCase::DeepSeekV41 => out.push(HY4_THINK_OPEN_ID),
            DialectCase::Qwen35 => out.push(QWEN_THINK_OPEN_ID),
        },
        SseAction::ThinkClose => match dialect {
            DialectCase::Hy4 | DialectCase::DeepSeekV41 => out.push(HY4_THINK_CLOSE_ID),
            DialectCase::Qwen35 => out.push(QWEN_THINK_CLOSE_ID),
        },
        SseAction::TextAscii => push_ascii(out, "hi"),
        SseAction::Utf8Emoji => {
            for &b in "🚀".as_bytes() {
                out.push(b as i32);
            }
        }
        SseAction::ToolBlock => match dialect {
            DialectCase::Hy4 => {
                let s = format!(
                    "{TOK_TOOL_CALLS_OPEN}{TOK_TOOL_CALL_OPEN}read_file{TOK_ARG_KEY_OPEN}path{TOK_ARG_KEY_CLOSE}{TOK_ARG_VAL_OPEN}/tmp/x{TOK_ARG_VAL_CLOSE}{TOK_TOOL_CALL_CLOSE}{TOK_TOOL_CALLS_CLOSE}"
                );
                push_ascii(out, &s);
            }
            DialectCase::Qwen35 => {
                out.push(QWEN_TOOL_CALL_OPEN_ID);
                push_ascii(
                    out,
                    "\n<function=read_file>\n<parameter=path>\n/tmp/x\n</parameter>\n</function>\n",
                );
                out.push(QWEN_TOOL_CALL_CLOSE_ID);
            }
            DialectCase::DeepSeekV41 => {
                let s = format!(
                    "{DSV41_DSML_CALLS_OPEN}\n<｜DSML｜ invoke name=\"read_file\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">/tmp/x</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n{DSV41_DSML_CALLS_CLOSE}"
                );
                push_ascii(out, &s);
            }
        },
        SseAction::StopTok => match dialect {
            DialectCase::Hy4 | DialectCase::DeepSeekV41 => out.push(HY4_EOS_ID),
            DialectCase::Qwen35 => out.push(QWEN_IM_END_ID),
        },
    }
}

fn build_deltas_from_actions(
    dialect: DialectCase,
    actions: &[SseAction],
    reason: FinishReason,
    append_extra_post_finish: bool,
) -> Vec<StepDelta> {
    let mut ids = Vec::new();
    for &a in actions {
        expand_action(dialect, a, &mut ids);
    }
    let mut deltas = Vec::with_capacity(ids.len() + 3);
    if ids.is_empty() {
        deltas.push(StepDelta {
            req_id: 1,
            event: StepEvent::Finished {
                token_id: None,
                reason,
            },
            prompt_tokens: 16,
            cached_tokens: 4,
            completion_tokens: 0,
        });
    } else {
        for (idx, &tid) in ids.iter().enumerate() {
            let is_last = idx + 1 == ids.len();
            deltas.push(StepDelta {
                req_id: 1,
                event: if is_last {
                    StepEvent::Finished {
                        token_id: Some(tid),
                        reason,
                    }
                } else {
                    StepEvent::Token(tid)
                },
                prompt_tokens: 16,
                cached_tokens: 4,
                completion_tokens: idx + 1,
            });
        }
    }
    if append_extra_post_finish {
        let base_c = deltas.last().map_or(0, |d| d.completion_tokens);
        deltas.push(StepDelta {
            req_id: 1,
            event: StepEvent::Token(b'Z' as i32),
            prompt_tokens: 16,
            cached_tokens: 4,
            completion_tokens: base_c + 1,
        });
        deltas.push(StepDelta {
            req_id: 1,
            event: StepEvent::Finished {
                token_id: Some(b'Q' as i32),
                reason: FinishReason::Length,
            },
            prompt_tokens: 16,
            cached_tokens: 4,
            completion_tokens: base_c + 2,
        });
    }
    deltas
}

fn verify_openai_sse_wire(
    raw: &[u8],
    include_usage: bool,
    step: u64,
) -> Result<u64, SimFailure> {
    let scenario = "bmc_server_openai_sse_exhaustive";
    let text = core::str::from_utf8(raw).map_err(|e| {
        SimFailure::new(SUITE, scenario, 0, step, "OpenAI SSE valid UTF-8", e.to_string())
    })?;
    let (hdr, body) = text.split_once("\r\n\r\n").ok_or_else(|| {
        SimFailure::new(SUITE, scenario, 0, step, "OpenAI SSE HTTP header delimiter", text.to_string())
    })?;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        hdr.starts_with("HTTP/1.1 200 OK\r\n") && hdr.contains("Content-Type: text/event-stream"),
        "OpenAI SSE begins with HTTP 200 and text/event-stream header",
        || hdr.to_string(),
    )?;

    let mut data_lines: Vec<&str> = Vec::new();
    for line in body.lines() {
        if line.is_empty() {
            continue;
        }
        let payload = line.strip_prefix("data: ").ok_or_else(|| {
            SimFailure::new(
                SUITE,
                scenario,
                0,
                step,
                "every non-empty OpenAI SSE line starts with 'data: '",
                line.to_string(),
            )
        })?;
        data_lines.push(payload);
    }

    let done_count = data_lines.iter().filter(|&&p| p == "[DONE]").count();
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        done_count == 1 && data_lines.last() == Some(&"[DONE]") && data_lines.len() >= 3,
        "OpenAI SSE emits [DONE] exactly once as final frame",
        || format!("done_count={done_count} len={}", data_lines.len()),
    )?;

    let json_lines = &data_lines[..data_lines.len() - 1];
    let mut parsed_chunks: Vec<JVal> = Vec::with_capacity(json_lines.len());
    for (ci, &pl) in json_lines.iter().enumerate() {
        let jv = parse_json(pl.as_bytes(), true).map_err(|e| {
            SimFailure::new(
                SUITE,
                scenario,
                0,
                step,
                format!("OpenAI SSE chunk {ci} valid JSON"),
                format!("{e} raw={pl}"),
            )
        })?;
        parsed_chunks.push(jv);
    }

    let first_role = parsed_chunks[0]
        .get("choices")
        .and_then(|v| v.as_arr().ok())
        .and_then(|a| a.first())
        .and_then(|c| c.get("delta"))
        .and_then(|d| d.get("role"))
        .and_then(|v| v.as_str().ok());
    let first_fr_null = parsed_chunks[0]
        .get("choices")
        .and_then(|v| v.as_arr().ok())
        .and_then(|a| a.first())
        .and_then(|c| c.get("finish_reason"))
        .is_some_and(|v| matches!(v, JVal::Null));
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        first_role == Some("assistant") && first_fr_null,
        "OpenAI SSE initial chunk declares assistant role and finish_reason=null",
        || format!("role={first_role:?} fr_null={first_fr_null}"),
    )?;

    let mut finish_indices: Vec<(usize, String)> = Vec::new();
    let mut saw_tool_calls = false;
    let mut content_accum = String::new();
    for (ci, chunk) in parsed_chunks.iter().enumerate() {
        let choices = chunk
            .get("choices")
            .and_then(|v| v.as_arr().ok())
            .ok_or_else(|| {
                SimFailure::new(SUITE, scenario, 0, step, "OpenAI chunk has choices array", format!("ci={ci}"))
            })?;
        if let Some(c0) = choices.first() {
            if let Some(fr) = c0.get("finish_reason").and_then(|v| v.as_str().ok()) {
                finish_indices.push((ci, fr.to_string()));
            }
            if let Some(delta) = c0.get("delta") {
                if let Some(c) = delta.get("content").and_then(|v| v.as_str().ok()) {
                    content_accum.push_str(c);
                }
                if delta
                    .get("tool_calls")
                    .and_then(|v| v.as_arr().ok())
                    .is_some_and(|a| !a.is_empty())
                {
                    saw_tool_calls = true;
                }
            }
        }
    }

    let valid_fr = finish_indices.len() == 1
        && matches!(
            finish_indices[0].1.as_str(),
            "stop" | "length" | "tool_calls"
        );
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        valid_fr,
        "OpenAI SSE emits exactly one valid finish_reason (zero double-finish)",
        || format!("finish_indices={finish_indices:?}"),
    )?;

    let f_idx = finish_indices[0].0;
    if include_usage {
        let last_idx = parsed_chunks.len() - 1;
        let finish_usage_null = parsed_chunks[f_idx]
            .get("usage")
            .is_some_and(|u| matches!(u, JVal::Null));
        let usage_choices_empty = parsed_chunks[last_idx]
            .get("choices")
            .and_then(|v| v.as_arr().ok())
            .is_some_and(|a| a.is_empty());
        let usage_present = parsed_chunks[last_idx]
            .get("usage")
            .and_then(|u| u.get("prompt_tokens"))
            .is_some();
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            f_idx + 1 == last_idx && finish_usage_null && usage_choices_empty && usage_present,
            "OpenAI include_usage emits finish_chunk(usage=null) followed by single empty-choices usage chunk",
            || format!("f_idx={f_idx} last={last_idx} null={finish_usage_null} empty={usage_choices_empty}"),
        )?;
    } else {
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            f_idx + 1 == parsed_chunks.len()
                && parsed_chunks[f_idx]
                    .get("usage")
                    .and_then(|u| u.get("prompt_tokens"))
                    .is_some(),
            "OpenAI default finish chunk is final JSON frame with inline usage",
            || format!("f_idx={f_idx} len={}", parsed_chunks.len()),
        )?;
    }

    if saw_tool_calls {
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            finish_indices[0].1 == "tool_calls"
                && !content_accum.contains(TOK_TOOL_CALLS_OPEN)
                && !content_accum.contains(DSV41_DSML_CALLS_OPEN)
                && !content_accum.contains(QWEN_TOOL_CALL_OPEN)
                && !content_accum.contains(QWEN_TOOL_CALL_CLOSE),
            "OpenAI SSE tool_calls turns set finish_reason=tool_calls with zero leaked tool delimiters in content",
            || format!("fr={} content={content_accum:?}", finish_indices[0].1),
        )?;
    }

    Ok(5)
}

fn verify_anthropic_sse_wire(raw: &[u8], step: u64) -> Result<u64, SimFailure> {
    let scenario = "bmc_server_anthropic_sse_exhaustive";
    let text = core::str::from_utf8(raw).map_err(|e| {
        SimFailure::new(SUITE, scenario, 0, step, "Anthropic SSE valid UTF-8", e.to_string())
    })?;
    let (hdr, body) = text.split_once("\r\n\r\n").ok_or_else(|| {
        SimFailure::new(SUITE, scenario, 0, step, "Anthropic SSE HTTP header delimiter", text.to_string())
    })?;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        hdr.starts_with("HTTP/1.1 200 OK\r\n") && hdr.contains("Content-Type: text/event-stream"),
        "Anthropic SSE begins with HTTP 200 and text/event-stream header",
        || hdr.to_string(),
    )?;

    let mut events: Vec<(&str, JVal)> = Vec::new();
    let mut lines = body.lines().peekable();
    while let Some(line) = lines.next() {
        if line.is_empty() {
            continue;
        }
        let ev_name = line.strip_prefix("event: ").ok_or_else(|| {
            SimFailure::new(
                SUITE,
                scenario,
                0,
                step,
                "Anthropic SSE frame begins with 'event: '",
                line.to_string(),
            )
        })?;
        let data_line = lines.next().ok_or_else(|| {
            SimFailure::new(
                SUITE,
                scenario,
                0,
                step,
                "Anthropic SSE event followed by data line",
                ev_name.to_string(),
            )
        })?;
        let payload = data_line.strip_prefix("data: ").ok_or_else(|| {
            SimFailure::new(
                SUITE,
                scenario,
                0,
                step,
                "Anthropic SSE data line prefix",
                data_line.to_string(),
            )
        })?;
        let jv = parse_json(payload.as_bytes(), true).map_err(|e| {
            SimFailure::new(
                SUITE,
                scenario,
                0,
                step,
                "Anthropic SSE data valid JSON",
                format!("{e} payload={payload}"),
            )
        })?;
        let j_type = jv.get("type").and_then(|v| v.as_str().ok()).unwrap_or("");
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            j_type == ev_name,
            "Anthropic SSE event name matches JSON payload type",
            || format!("event={ev_name} json_type={j_type}"),
        )?;
        events.push((ev_name, jv));
    }

    let n_start = events.iter().filter(|(e, _)| *e == "message_start").count();
    let n_delta = events.iter().filter(|(e, _)| *e == "message_delta").count();
    let n_stop = events.iter().filter(|(e, _)| *e == "message_stop").count();
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        events.len() >= 3
            && n_start == 1
            && n_delta == 1
            && n_stop == 1
            && events.first().map(|(e, _)| *e) == Some("message_start")
            && events.get(events.len() - 2).map(|(e, _)| *e) == Some("message_delta")
            && events.last().map(|(e, _)| *e) == Some("message_stop"),
        "Anthropic SSE emits exactly one message_start first, message_delta penultimate, and message_stop last",
        || format!("len={} start={n_start} delta={n_delta} stop={n_stop}", events.len()),
    )?;

    let mut open_block: Option<(usize, String)> = None;
    let mut next_idx = 0usize;
    let mut saw_tool_block = false;
    let mut text_accum = String::new();
    let mut stop_reason = String::new();

    for (ev_name, jv) in &events {
        match *ev_name {
            "content_block_start" => {
                let idx = jv
                    .get("index")
                    .and_then(|v| v.as_u64().ok())
                    .map(|v| v as usize);
                let kind = jv
                    .get("content_block")
                    .and_then(|cb| cb.get("type"))
                    .and_then(|v| v.as_str().ok())
                    .unwrap_or("");
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    open_block.is_none()
                        && idx == Some(next_idx)
                        && matches!(kind, "thinking" | "text" | "tool_use"),
                    "Anthropic content_block_start opens non-overlapping sequential block",
                    || format!("open={open_block:?} idx={idx:?} next={next_idx} kind={kind}"),
                )?;
                if kind == "tool_use" {
                    saw_tool_block = true;
                }
                open_block = Some((next_idx, kind.to_string()));
            }
            "content_block_delta" => {
                let idx = jv
                    .get("index")
                    .and_then(|v| v.as_u64().ok())
                    .map(|v| v as usize);
                let delta_ty = jv
                    .get("delta")
                    .and_then(|d| d.get("type"))
                    .and_then(|v| v.as_str().ok())
                    .unwrap_or("");
                let kind_ok = match &open_block {
                    Some((open_idx, kind)) if Some(*open_idx) == idx => match kind.as_str() {
                        "thinking" => delta_ty == "thinking_delta",
                        "text" => {
                            if let Some(t) = jv
                                .get("delta")
                                .and_then(|d| d.get("text"))
                                .and_then(|v| v.as_str().ok())
                            {
                                text_accum.push_str(t);
                            }
                            delta_ty == "text_delta"
                        }
                        "tool_use" => delta_ty == "input_json_delta",
                        _ => false,
                    },
                    _ => false,
                };
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    kind_ok,
                    "Anthropic content_block_delta targets currently open block with matching delta type",
                    || format!("open={open_block:?} idx={idx:?} delta_ty={delta_ty}"),
                )?;
            }
            "content_block_stop" => {
                let idx = jv
                    .get("index")
                    .and_then(|v| v.as_u64().ok())
                    .map(|v| v as usize);
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    open_block.as_ref().is_some_and(|(open_idx, _)| Some(*open_idx) == idx),
                    "Anthropic content_block_stop closes currently open block index",
                    || format!("open={open_block:?} idx={idx:?}"),
                )?;
                open_block = None;
                next_idx += 1;
            }
            "message_delta" => {
                let sr = jv
                    .get("delta")
                    .and_then(|d| d.get("stop_reason"))
                    .and_then(|v| v.as_str().ok())
                    .unwrap_or("");
                stop_reason = sr.to_string();
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    open_block.is_none()
                        && matches!(sr, "end_turn" | "max_tokens" | "tool_use" | "stop_sequence"),
                    "Anthropic message_delta has zero open blocks and valid stop_reason",
                    || format!("open={open_block:?} stop_reason={sr}"),
                )?;
            }
            "message_stop" => {
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    open_block.is_none(),
                    "Anthropic message_stop has zero unclosed content blocks",
                    || format!("open={open_block:?}"),
                )?;
            }
            "message_start" => {}
            other => {
                return Err(SimFailure::new(
                    SUITE,
                    scenario,
                    0,
                    step,
                    "unexpected Anthropic SSE event type",
                    other.to_string(),
                ));
            }
        }
    }

    if saw_tool_block {
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            stop_reason == "tool_use"
                && !text_accum.contains(TOK_TOOL_CALLS_OPEN)
                && !text_accum.contains(DSV41_DSML_CALLS_OPEN)
                && !text_accum.contains(QWEN_TOOL_CALL_OPEN)
                && !text_accum.contains(QWEN_TOOL_CALL_CLOSE),
            "Anthropic tool_use stream sets stop_reason=tool_use with zero leaked tool delimiters in text blocks",
            || format!("stop_reason={stop_reason} text={text_accum:?}"),
        )?;
    }

    Ok(6)
}

fn enumerate_action_sequences(max_depth: usize) -> Vec<Vec<SseAction>> {
    let mut out = vec![Vec::new()];
    let mut frontier = vec![Vec::new()];
    for _ in 0..max_depth {
        let mut next = Vec::new();
        for seq in &frontier {
            for &act in SSE_ACTIONS {
                let mut child = seq.clone();
                child.push(act);
                out.push(child.clone());
                next.push(child);
            }
        }
        frontier = next;
    }
    out
}

fn run_openai_typestate_trace(
    w: &mut FailAfterWriter,
    tok: &Hy4Tokenizer,
    started_in_think: bool,
    include_usage: bool,
    tools: &[ToolSpec],
    deltas: &[StepDelta],
) -> bool {
    let Some(mut stream) = OpenAiSseEncoder::new(
        tok,
        "bmc-model",
        "chatcmpl-bmc",
        1_700_000_000,
        16,
        started_in_think,
        include_usage,
        tools,
    )
    .start(w) else {
        return false;
    };
    for d in deltas {
        if !stream.push_delta(w, d) {
            let _ = stream.push_delta(w, d);
            let _ = stream.finish(w, 12.0, 34.0);
            return false;
        }
    }
    stream.finish(w, 12.0, 34.0)
}

fn run_anthropic_typestate_trace(
    w: &mut FailAfterWriter,
    tok: &Hy4Tokenizer,
    started_in_think: bool,
    tools: &[ToolSpec],
    deltas: &[StepDelta],
) -> bool {
    let Some(mut stream) =
        AnthropicSseEncoder::new(tok, "bmc-model", "msg-bmc", 16, started_in_think, tools).start(w)
    else {
        return false;
    };
    for d in deltas {
        if !stream.push_delta(w, d) {
            let _ = stream.push_delta(w, d);
            let _ = stream.finish(w);
            return false;
        }
    }
    stream.finish(w)
}

pub fn run_bmc_server_openai_sse() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_server_openai_sse_exhaustive";
    let tools = sample_tools();
    let tok_hy4 = build_tokenizer(DialectCase::Hy4);
    let tok_q35 = build_tokenizer(DialectCase::Qwen35);
    let tok_dsv = build_tokenizer(DialectCase::DeepSeekV41);

    let seqs_depth2 = enumerate_action_sequences(2);
    let seqs_depth3 = if cfg!(miri) {
        Vec::new()
    } else {
        enumerate_action_sequences(3)
    };

    let mut states = 0u64;
    let mut transitions = 0u64;
    let mut checks = 0u64;

    let hy4_seqs = if cfg!(miri) { &seqs_depth2 } else { &seqs_depth3 };
    for &started_in_think in &[false, true] {
        for (si, seq) in hy4_seqs.iter().enumerate() {
            let include_usage = (si & 1) == 1;
            let reason = match si % 3 {
                0 => FinishReason::Stop,
                1 => FinishReason::Length,
                _ => FinishReason::Cancelled,
            };
            let append_extra = (si % 5) == 0;
            let deltas = build_deltas_from_actions(DialectCase::Hy4, seq, reason, append_extra);
            let mut w_typestate = FailAfterWriter::unlimited();
            let ok_ts = run_openai_typestate_trace(
                &mut w_typestate,
                &tok_hy4,
                started_in_think,
                include_usage,
                &tools,
                &deltas,
            );
            let mut w_helper = Vec::new();
            let ok_h = write_openai_sse_response(
                &mut w_helper,
                &tok_hy4,
                "bmc-model",
                "chatcmpl-bmc",
                1_700_000_000,
                16,
                started_in_think,
                include_usage,
                &tools,
                &deltas,
                12.0,
                34.0,
            );
            check_invariant(
                SUITE,
                scenario,
                0,
                states,
                ok_ts && ok_h && w_typestate.buf == w_helper,
                "OpenAiSseEncoder typestate and write_openai_sse_response emit identical wire bytes",
                || format!("ok_ts={ok_ts} ok_h={ok_h} seq={seq:?}"),
            )?;
            checks += verify_openai_sse_wire(&w_typestate.buf, include_usage, states)? + 1;
            states += 1;
            transitions += deltas.len() as u64 + 1;
        }
    }

    for (dialect, tok) in [(DialectCase::Qwen35, &tok_q35), (DialectCase::DeepSeekV41, &tok_dsv)] {
        for (si, seq) in seqs_depth2.iter().enumerate() {
            let started_in_think = (si & 1) == 1;
            let include_usage = (si & 2) != 0;
            let reason = if (si % 2) == 0 {
                FinishReason::Stop
            } else {
                FinishReason::Length
            };
            let deltas = build_deltas_from_actions(dialect, seq, reason, si % 4 == 0);
            let mut w_ts = FailAfterWriter::unlimited();
            let ok = run_openai_typestate_trace(
                &mut w_ts,
                tok,
                started_in_think,
                include_usage,
                &tools,
                &deltas,
            );
            check_invariant(
                SUITE,
                scenario,
                0,
                states,
                ok,
                "OpenAiSseEncoder succeeds on unbounded writer across Qwen35/DSv41",
                || format!("dialect={dialect:?} seq={seq:?}"),
            )?;
            checks += verify_openai_sse_wire(&w_ts.buf, include_usage, states)? + 1;
            states += 1;
            transitions += deltas.len() as u64 + 1;
        }
    }

    let compound_seq = [
        SseAction::ThinkOpen,
        SseAction::TextAscii,
        SseAction::ThinkClose,
        SseAction::Utf8Emoji,
        SseAction::ToolBlock,
    ];
    for &(dialect, tok, include_usage) in &[
        (DialectCase::Hy4, &tok_hy4, true),
        (DialectCase::Qwen35, &tok_q35, false),
    ] {
        let deltas = build_deltas_from_actions(dialect, &compound_seq, FinishReason::Stop, true);
        let mut baseline = FailAfterWriter::unlimited();
        let base_ok = run_openai_typestate_trace(
            &mut baseline,
            tok,
            true,
            include_usage,
            &tools,
            &deltas,
        );
        check_invariant(
            SUITE,
            scenario,
            0,
            states,
            base_ok && baseline.ops_done > 0,
            "OpenAI fault baseline completes cleanly",
            || format!("base_ok={base_ok} ops={}", baseline.ops_done),
        )?;
        for limit in 0..=baseline.ops_done {
            let mut w_fault = FailAfterWriter::with_limit(limit);
            let ok = run_openai_typestate_trace(
                &mut w_fault,
                tok,
                true,
                include_usage,
                &tools,
                &deltas,
            );
            if limit < baseline.ops_done {
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    states,
                    !ok && w_fault.failed,
                    "OpenAiSseEncoder reports false on every injected I/O failure point",
                    || format!("dialect={dialect:?} limit={limit}/{} ok={ok}", baseline.ops_done),
                )?;
            } else {
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    states,
                    ok && !w_fault.failed && w_fault.buf == baseline.buf,
                    "OpenAiSseEncoder succeeds bit-exact at exact write budget",
                    || format!("dialect={dialect:?} limit={limit}"),
                )?;
            }
            checks += 1;
            transitions += 1;
        }
        states += 1;
    }

    Ok(BmcStats {
        states_explored: states,
        transitions_checked: transitions,
        checks_passed: checks,
    })
}

pub fn run_bmc_server_anthropic_sse() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_server_anthropic_sse_exhaustive";
    let tools = sample_tools();
    let tok_hy4 = build_tokenizer(DialectCase::Hy4);
    let tok_q35 = build_tokenizer(DialectCase::Qwen35);
    let tok_dsv = build_tokenizer(DialectCase::DeepSeekV41);

    let seqs_depth2 = enumerate_action_sequences(2);
    let seqs_depth3 = if cfg!(miri) {
        Vec::new()
    } else {
        enumerate_action_sequences(3)
    };

    let mut states = 0u64;
    let mut transitions = 0u64;
    let mut checks = 0u64;

    let hy4_seqs = if cfg!(miri) { &seqs_depth2 } else { &seqs_depth3 };
    for &started_in_think in &[false, true] {
        for (si, seq) in hy4_seqs.iter().enumerate() {
            let reason = match si % 3 {
                0 => FinishReason::Stop,
                1 => FinishReason::Length,
                _ => FinishReason::Cancelled,
            };
            let append_extra = (si % 5) == 0;
            let deltas = build_deltas_from_actions(DialectCase::Hy4, seq, reason, append_extra);
            let mut w_ts = FailAfterWriter::unlimited();
            let ok_ts =
                run_anthropic_typestate_trace(&mut w_ts, &tok_hy4, started_in_think, &tools, &deltas);
            let mut w_helper = Vec::new();
            let ok_h = write_anthropic_sse_response(
                &mut w_helper,
                &tok_hy4,
                "bmc-model",
                "msg-bmc",
                16,
                started_in_think,
                &tools,
                &deltas,
            );
            check_invariant(
                SUITE,
                scenario,
                0,
                states,
                ok_ts && ok_h && w_ts.buf == w_helper,
                "AnthropicSseEncoder typestate and write_anthropic_sse_response emit identical wire bytes",
                || format!("ok_ts={ok_ts} ok_h={ok_h} seq={seq:?}"),
            )?;
            checks += verify_anthropic_sse_wire(&w_ts.buf, states)? + 1;
            states += 1;
            transitions += deltas.len() as u64 + 1;
        }
    }

    for (dialect, tok) in [(DialectCase::Qwen35, &tok_q35), (DialectCase::DeepSeekV41, &tok_dsv)] {
        for (si, seq) in seqs_depth2.iter().enumerate() {
            let started_in_think = (si & 1) == 1;
            let reason = if (si % 2) == 0 {
                FinishReason::Stop
            } else {
                FinishReason::Length
            };
            let deltas = build_deltas_from_actions(dialect, seq, reason, si % 4 == 0);
            let mut w_ts = FailAfterWriter::unlimited();
            let ok = run_anthropic_typestate_trace(&mut w_ts, tok, started_in_think, &tools, &deltas);
            check_invariant(
                SUITE,
                scenario,
                0,
                states,
                ok,
                "AnthropicSseEncoder succeeds on unbounded writer across Qwen35/DSv41",
                || format!("dialect={dialect:?} seq={seq:?}"),
            )?;
            checks += verify_anthropic_sse_wire(&w_ts.buf, states)? + 1;
            states += 1;
            transitions += deltas.len() as u64 + 1;
        }
    }

    let compound_seq = [
        SseAction::ThinkOpen,
        SseAction::TextAscii,
        SseAction::ThinkClose,
        SseAction::Utf8Emoji,
        SseAction::ToolBlock,
    ];
    for &(dialect, tok) in &[
        (DialectCase::Hy4, &tok_hy4),
        (DialectCase::Qwen35, &tok_q35),
    ] {
        let deltas = build_deltas_from_actions(dialect, &compound_seq, FinishReason::Stop, true);
        let mut baseline = FailAfterWriter::unlimited();
        let base_ok = run_anthropic_typestate_trace(&mut baseline, tok, true, &tools, &deltas);
        check_invariant(
            SUITE,
            scenario,
            0,
            states,
            base_ok && baseline.ops_done > 0,
            "Anthropic fault baseline completes cleanly",
            || format!("base_ok={base_ok} ops={}", baseline.ops_done),
        )?;
        for limit in 0..=baseline.ops_done {
            let mut w_fault = FailAfterWriter::with_limit(limit);
            let ok = run_anthropic_typestate_trace(&mut w_fault, tok, true, &tools, &deltas);
            if limit < baseline.ops_done {
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    states,
                    !ok && w_fault.failed,
                    "AnthropicSseEncoder reports false on every injected I/O failure point",
                    || format!("dialect={dialect:?} limit={limit}/{} ok={ok}", baseline.ops_done),
                )?;
            } else {
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    states,
                    ok && !w_fault.failed && w_fault.buf == baseline.buf,
                    "AnthropicSseEncoder succeeds bit-exact at exact write budget",
                    || format!("dialect={dialect:?} limit={limit}"),
                )?;
            }
            checks += 1;
            transitions += 1;
        }
        states += 1;
    }

    Ok(BmcStats {
        states_explored: states,
        transitions_checked: transitions,
        checks_passed: checks,
    })
}

pub fn run_bmc_server() -> Result<BmcStats, SimFailure> {
    let oai = run_bmc_server_openai_sse()?;
    let anth = run_bmc_server_anthropic_sse()?;
    Ok(BmcStats {
        states_explored: oai.states_explored + anth.states_explored,
        transitions_checked: oai.transitions_checked + anth.transitions_checked,
        checks_passed: oai.checks_passed + anth.checks_passed,
    })
}

pub fn run(_cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let stats = run_bmc_server()?;
    report.seeds_run = 2;
    report.ticks_total = stats.transitions_checked;
    report.checks_passed = stats.checks_passed;
    Ok(report)
}
