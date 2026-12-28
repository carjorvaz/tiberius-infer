use std::io::Write;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use ti_format::json::{parse_json, JVal};
use ti_sched::{FinishReason, PromptProgress, RequestOptions, StepDelta};

use crate::tokenizer::{
    json_escape, jval_to_json, pin_billing_stamp, reorder_tool_messages, ChatDialect, ChatMessage,
    Hy4Tokenizer, ReasoningEffort, StreamUtf8Decoder, ToolCall, ToolSpec,
};

use super::actor::{CancelOnDrop, EngineHandle, SubmitError};
use super::holdback::{
    MuseStreamAction, MuseStreamRouter, SseContentPhase, StreamFinishState, ToolMarkupMode,
    ToolTagHoldback,
};
use super::parser::{
    begin_sse, count_reasoning_tokens, extract_text_content, format_tool_calls_json,
    parse_cassette_request, parse_contrastive_beta, parse_decensor_strength, parse_effort_openai,
    parse_engram_alpha, parse_lora_scale, parse_openai_role, parse_openai_tools, parse_priority,
    parse_reasoning_budget_openai, parse_router_steer_strength, parse_sampling_checked,
    send_sse_comment, send_sse_data, unix_secs, write_json_error, write_response, HttpRequest,
};
use super::server::DisconnectProbe;
use super::{DISCONNECT_POLL_INTERVAL, SSE_KEEPALIVE_INTERVAL};

fn openai_finish_reason_str(fr: Option<FinishReason>, has_tools: bool) -> &'static str {
    if has_tools {
        "tool_calls"
    } else {
        match fr {
            Some(FinishReason::Length) => "length",
            _ => "stop",
        }
    }
}

fn send_openai_delta<W: Write>(
    w: &mut W,
    chat_id: &str,
    model: &str,
    created: u64,
    is_think: bool,
    text: &str,
) -> bool {
    if text.is_empty() {
        return true;
    }
    let delta_field = if is_think {
        format!("{{\"reasoning_content\":{}}}", json_escape(text))
    } else {
        format!("{{\"content\":{}}}", json_escape(text))
    };
    let chunk = format!(
        "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{delta_field},\"finish_reason\":null}}]}}",
        json_escape(chat_id),
        json_escape(model),
    );
    send_sse_data(w, &chunk)
}

pub fn format_openai_timings_ms(
    prompt_total: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    prompt_ms: f64,
    predicted_ms: f64,
) -> String {
    let cache_n = cached_tokens.min(prompt_total);
    let prompt_n = prompt_total.saturating_sub(cache_n);
    let prompt_ms = if prompt_ms.is_finite() && prompt_ms > 0.0 {
        prompt_ms
    } else {
        0.0
    };
    let predicted_ms = if predicted_ms.is_finite() && predicted_ms > 0.0 {
        predicted_ms
    } else {
        0.0
    };
    let prompt_per_tok = if prompt_n > 0 {
        prompt_ms / (prompt_n as f64)
    } else {
        0.0
    };
    let prompt_per_sec = if prompt_n > 0 && prompt_ms > 0.0 {
        (prompt_n as f64) / (prompt_ms / 1000.0)
    } else {
        0.0
    };
    let decode_spans = if completion_tokens >= 2 {
        (completion_tokens - 1) as f64
    } else if completion_tokens == 1 && predicted_ms > 0.0 {
        1.0
    } else {
        0.0
    };
    let pred_per_tok = if decode_spans > 0.0 && predicted_ms > 0.0 {
        predicted_ms / decode_spans
    } else {
        0.0
    };
    let pred_per_sec = if decode_spans > 0.0 && predicted_ms > 0.0 {
        decode_spans / (predicted_ms / 1000.0)
    } else {
        0.0
    };
    format!(
        "{{\"cache_n\":{cache_n},\"prompt_n\":{prompt_n},\"prompt_ms\":{prompt_ms:.2},\"prompt_per_token_ms\":{prompt_per_tok:.3},\"prompt_per_second\":{prompt_per_sec:.2},\"predicted_n\":{completion_tokens},\"predicted_ms\":{predicted_ms:.2},\"predicted_per_token_ms\":{pred_per_tok:.3},\"predicted_per_second\":{pred_per_sec:.2}}}"
    )
}

fn format_openai_timings_json(
    prompt_total: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    t_submit: Instant,
    t_first_tok: Option<Instant>,
    t_done: Instant,
) -> String {
    let prompt_end = t_first_tok.unwrap_or(t_done);
    let prompt_ms = prompt_end.duration_since(t_submit).as_secs_f64() * 1000.0;
    let predicted_ms = t_first_tok
        .map(|t1| t_done.duration_since(t1).as_secs_f64() * 1000.0)
        .unwrap_or(0.0);
    format_openai_timings_ms(
        prompt_total,
        cached_tokens,
        completion_tokens,
        prompt_ms,
        predicted_ms,
    )
}

fn checked_openai_n(root: &JVal) -> Result<(), String> {
    if let Some(v) = root.get("n") {
        match v {
            JVal::Int(1) | JVal::Null => Ok(()),
            _ => Err("n: only 1 choice per request is supported".to_string()),
        }
    } else {
        Ok(())
    }
}

fn checked_openai_stream_options(root: &JVal, stream: bool) -> Result<bool, String> {
    let Some(opts) = root.get("stream_options") else {
        return Ok(false);
    };
    if matches!(opts, JVal::Null) {
        return Ok(false);
    }
    let JVal::Obj(_) = opts else {
        return Err("stream_options: expected an object".to_string());
    };
    let Some(inc) = opts.get("include_usage") else {
        return Ok(false);
    };
    match inc {
        JVal::Bool(b) => Ok(*b && stream),
        JVal::Null => Ok(false),
        _ => Err("stream_options.include_usage: expected a boolean".to_string()),
    }
}

fn checked_openai_return_progress(root: &JVal, stream: bool) -> Result<bool, String> {
    let Some(v) = root.get("return_progress") else {
        return Ok(false);
    };
    match v {
        JVal::Bool(b) => Ok(*b && stream),
        JVal::Null => Ok(false),
        _ => Err("return_progress: expected a boolean".to_string()),
    }
}

fn send_openai_progress_chunk<W: Write>(
    w: &mut W,
    chat_id: &str,
    model: &str,
    created: u64,
    prog: PromptProgress,
    t_submit: Instant,
) -> bool {
    let time_ms = t_submit.elapsed().as_secs_f64() * 1000.0;
    let chunk = format!(
        "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":null}},\"finish_reason\":null}}],\"prompt_progress\":{{\"total\":{},\"cache\":{},\"processed\":{},\"time_ms\":{time_ms:.2}}}}}",
        json_escape(chat_id),
        json_escape(model),
        prog.total,
        prog.cache,
        prog.processed,
    );
    send_sse_data(w, &chunk)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OpenAiWireState {
    Active,
    Failed,
}

pub struct OpenAiSseEncoder<'a> {
    tok: &'a Hy4Tokenizer,
    model: &'a str,
    chat_id: &'a str,
    created: u64,
    prompt_count: usize,
    started_in_think: bool,
    include_usage: bool,
    tools: &'a [ToolSpec],
}

pub struct OpenAiSseStream<'a> {
    tok: &'a Hy4Tokenizer,
    model: &'a str,
    chat_id: &'a str,
    created: u64,
    prompt_count: usize,
    started_in_think: bool,
    include_usage: bool,
    tools: &'a [ToolSpec],
    dec: StreamUtf8Decoder,
    phase: SseContentPhase,
    muse_router: Option<MuseStreamRouter>,
    tool_markup: ToolMarkupMode,
    tool_filter: ToolTagHoldback,
    tok_ids: Vec<i32>,
    cached_tokens: usize,
    completion_tokens: usize,
    finish_state: StreamFinishState,
    wire: OpenAiWireState,
}

impl<'a> OpenAiSseEncoder<'a> {
    pub fn new(
        tok: &'a Hy4Tokenizer,
        model: &'a str,
        chat_id: &'a str,
        created: u64,
        prompt_count: usize,
        started_in_think: bool,
        include_usage: bool,
        tools: &'a [ToolSpec],
    ) -> Self {
        Self {
            tok,
            model,
            chat_id,
            created,
            prompt_count,
            started_in_think,
            include_usage,
            tools,
        }
    }

    pub fn start<W: Write>(self, w: &mut W) -> Option<OpenAiSseStream<'a>> {
        if !begin_sse(w) {
            return None;
        }
        let init_chunk = format!(
            "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"\"}},\"finish_reason\":null}}]}}",
            json_escape(self.chat_id),
            self.created,
            json_escape(self.model),
        );
        if !send_sse_data(w, &init_chunk) {
            return None;
        }
        let tool_markup = ToolMarkupMode::from_tokenizer(self.tok);
        let tool_filter = if tool_markup.uses_token_ids() {
            ToolTagHoldback::leading_ws_only()
        } else {
            ToolTagHoldback::for_dialect(self.tok.dialect)
        };
        let muse_router = if self.tok.dialect == ChatDialect::Muse {
            Some(MuseStreamRouter::new(self.started_in_think))
        } else {
            None
        };
        let phase = if self.tok.dialect == ChatDialect::Muse {
            SseContentPhase::Content
        } else if self.started_in_think {
            SseContentPhase::Thinking
        } else {
            SseContentPhase::Content
        };
        Some(OpenAiSseStream {
            tok: self.tok,
            model: self.model,
            chat_id: self.chat_id,
            created: self.created,
            prompt_count: self.prompt_count,
            started_in_think: self.started_in_think,
            include_usage: self.include_usage,
            tools: self.tools,
            dec: StreamUtf8Decoder::default(),
            phase,
            muse_router,
            tool_markup,
            tool_filter,
            tok_ids: Vec::new(),
            cached_tokens: 0,
            completion_tokens: 0,
            finish_state: StreamFinishState::Open,
            wire: OpenAiWireState::Active,
        })
    }
}

impl<'a> OpenAiSseStream<'a> {
    #[inline]
    pub fn is_finished(&self) -> bool {
        self.finish_state.is_finished()
    }

    pub fn push_delta<W: Write>(&mut self, w: &mut W, ev: &StepDelta) -> bool {
        if self.wire == OpenAiWireState::Failed {
            return false;
        }
        if self.finish_state.is_finished() {
            return true;
        }
        self.cached_tokens = ev.cached_tokens;
        self.completion_tokens = ev.completion_tokens;
        if let Some(tid) = ev.token_id() {
            self.tok_ids.push(tid);
            if !self.tok.stop_tokens.contains(&tid) {
                if let Some(mr) = self.muse_router.as_mut() {
                    match mr.push_token(self.tok, &mut self.dec, tid) {
                        MuseStreamAction::None => {}
                        MuseStreamAction::Thinking(piece) => {
                            if !send_openai_delta(
                                w,
                                self.chat_id,
                                self.model,
                                self.created,
                                true,
                                &piece,
                            ) {
                                self.wire = OpenAiWireState::Failed;
                                return false;
                            }
                        }
                        MuseStreamAction::Content(piece) => {
                            let emit = self.tool_filter.push(&piece);
                            if !send_openai_delta(
                                w,
                                self.chat_id,
                                self.model,
                                self.created,
                                false,
                                &emit,
                            ) {
                                self.wire = OpenAiWireState::Failed;
                                return false;
                            }
                        }
                    }
                } else {
                match self.phase {
                    SseContentPhase::InTokenIdToolCall => {
                        assert!(self.tool_markup.uses_token_ids());
                        if self.tok.tool_call_close_id == Some(tid) {
                            let _ = self.dec.flush();
                            self.phase = SseContentPhase::Content;
                        }
                    }
                    SseContentPhase::Content => {
                        if self.tool_markup.uses_token_ids()
                            && self.tok.tool_call_open_id == Some(tid)
                        {
                            let flushed = self.dec.flush();
                            if !flushed.is_empty() {
                                let emit = self.tool_filter.push(&flushed);
                                if !send_openai_delta(
                                    w,
                                    self.chat_id,
                                    self.model,
                                    self.created,
                                    false,
                                    &emit,
                                ) {
                                    self.wire = OpenAiWireState::Failed;
                                    return false;
                                }
                            }
                            self.tool_filter.discard_leading_ws();
                            self.tool_markup = ToolMarkupMode::TokenIds { seen_tool: true };
                            self.phase = SseContentPhase::InTokenIdToolCall;
                        } else if self.tok.think_open_id == Some(tid) {
                            match self.tool_markup {
                                ToolMarkupMode::TokenIds { .. } => {
                                    self.tool_filter.discard_leading_ws();
                                }
                                ToolMarkupMode::TextTags => {
                                    let pending = self.tool_filter.flush();
                                    if !send_openai_delta(
                                        w,
                                        self.chat_id,
                                        self.model,
                                        self.created,
                                        false,
                                        &pending,
                                    ) {
                                        self.wire = OpenAiWireState::Failed;
                                        return false;
                                    }
                                }
                            }
                            self.phase = SseContentPhase::Thinking;
                        } else if self.tok.think_close_id == Some(tid) {
                            let flushed = self.dec.flush();
                            if !flushed.is_empty() {
                                let emit = self.tool_filter.push(&flushed);
                                if !send_openai_delta(
                                    w,
                                    self.chat_id,
                                    self.model,
                                    self.created,
                                    false,
                                    &emit,
                                ) {
                                    self.wire = OpenAiWireState::Failed;
                                    return false;
                                }
                            }
                        } else {
                            let piece = self.dec.push_token(self.tok, tid, true);
                            if !piece.is_empty() {
                                let emit = self.tool_filter.push(&piece);
                                if !send_openai_delta(
                                    w,
                                    self.chat_id,
                                    self.model,
                                    self.created,
                                    false,
                                    &emit,
                                ) {
                                    self.wire = OpenAiWireState::Failed;
                                    return false;
                                }
                            }
                        }
                    }
                    SseContentPhase::Thinking => {
                        if self.tok.think_open_id == Some(tid) {
                        } else if self.tok.think_close_id == Some(tid) {
                            let flushed = self.dec.flush();
                            if !flushed.is_empty()
                                && !send_openai_delta(
                                    w,
                                    self.chat_id,
                                    self.model,
                                    self.created,
                                    true,
                                    &flushed,
                                )
                            {
                                self.wire = OpenAiWireState::Failed;
                                return false;
                            }
                            self.phase = SseContentPhase::Content;
                        } else {
                            let piece = self.dec.push_token(self.tok, tid, true);
                            if !piece.is_empty()
                                && !send_openai_delta(
                                    w,
                                    self.chat_id,
                                    self.model,
                                    self.created,
                                    true,
                                    &piece,
                                )
                            {
                                self.wire = OpenAiWireState::Failed;
                                return false;
                            }
                        }
                    }
                }
                }
            }
        }
        if ev.is_finished() {
            self.finish_state = StreamFinishState::Finished(ev.finish_reason());
        }
        true
    }

    pub fn finish<W: Write>(mut self, w: &mut W, prompt_ms: f64, predicted_ms: f64) -> bool {
        if self.wire == OpenAiWireState::Failed {
            return false;
        }
        if let Some(mr) = self.muse_router.as_mut() {
            match mr.flush(&mut self.dec) {
                MuseStreamAction::None => {}
                MuseStreamAction::Thinking(tail) => {
                    if !send_openai_delta(w, self.chat_id, self.model, self.created, true, &tail) {
                        return false;
                    }
                }
                MuseStreamAction::Content(tail) => {
                    let emit = self.tool_filter.push(&tail);
                    if !send_openai_delta(w, self.chat_id, self.model, self.created, false, &emit) {
                        return false;
                    }
                }
            }
            let held = self.tool_filter.flush();
            if !held.is_empty()
                && !send_openai_delta(w, self.chat_id, self.model, self.created, false, &held)
            {
                return false;
            }
        } else {
        match self.phase {
            SseContentPhase::InTokenIdToolCall => {}
            SseContentPhase::Thinking => {
                let tail = self.dec.flush();
                if !tail.is_empty()
                    && !send_openai_delta(w, self.chat_id, self.model, self.created, true, &tail)
                {
                    return false;
                }
                if self
                    .tool_markup
                    .should_flush_holdback(self.tool_filter.emitted_any())
                {
                    let held = self.tool_filter.flush();
                    if !held.is_empty()
                        && !send_openai_delta(
                            w,
                            self.chat_id,
                            self.model,
                            self.created,
                            false,
                            &held,
                        )
                    {
                        return false;
                    }
                }
            }
            SseContentPhase::Content => {
                let tail = self.dec.flush();
                if !tail.is_empty() {
                    let emit = self.tool_filter.push(&tail);
                    if !send_openai_delta(w, self.chat_id, self.model, self.created, false, &emit) {
                        return false;
                    }
                }
                if self
                    .tool_markup
                    .should_flush_holdback(self.tool_filter.emitted_any())
                {
                    let held = self.tool_filter.flush();
                    if !held.is_empty()
                        && !send_openai_delta(
                            w,
                            self.chat_id,
                            self.model,
                            self.created,
                            false,
                            &held,
                        )
                    {
                        return false;
                    }
                }
            }
        }
        }

        let reasoning_tokens =
            count_reasoning_tokens(self.tok, &self.tok_ids, self.started_in_think);
        let parsed = self.tok.parse_completion_tokens_with_tools(
            &self.tok_ids,
            self.started_in_think,
            self.tools,
        );
        if self.phase == SseContentPhase::InTokenIdToolCall
            && parsed.tool_calls.is_empty()
            && !parsed.content.is_empty()
        {
            let fallback = if self.tool_filter.emitted_any() {
                self.tok.unclosed_tool_tail(&self.tok_ids)
            } else {
                parsed.content.clone()
            };
            if !fallback.is_empty()
                && !send_openai_delta(
                    w,
                    self.chat_id,
                    self.model,
                    self.created,
                    false,
                    &fallback,
                )
            {
                return false;
            }
        }
        if !parsed.tool_calls.is_empty() {
            let tc_delta = format!(
                "{{\"tool_calls\":{}}}",
                format_tool_calls_json(&parsed.tool_calls, true)
            );
            let chunk = format!(
                "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{tc_delta},\"finish_reason\":null}}]}}",
                json_escape(self.chat_id),
                self.created,
                json_escape(self.model),
            );
            if !send_sse_data(w, &chunk) {
                return false;
            }
        }

        let fr = openai_finish_reason_str(self.finish_state.reason(), !parsed.tool_calls.is_empty());
        let timings = format_openai_timings_ms(
            self.prompt_count,
            self.cached_tokens,
            self.completion_tokens,
            prompt_ms,
            predicted_ms,
        );
        let usage_json = format!(
            "{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{reasoning_tokens}}}}}",
            self.prompt_count,
            self.completion_tokens,
            self.prompt_count + self.completion_tokens,
            self.cached_tokens,
        );
        if self.include_usage {
            let final_chunk = format!(
                "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}],\"usage\":null,\"timings\":{timings}}}",
                json_escape(self.chat_id),
                self.created,
                json_escape(self.model),
                json_escape(fr),
            );
            if !send_sse_data(w, &final_chunk) {
                return false;
            }
            let usage_chunk = format!(
                "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[],\"usage\":{usage_json}}}",
                json_escape(self.chat_id),
                self.created,
                json_escape(self.model),
            );
            if !send_sse_data(w, &usage_chunk) {
                return false;
            }
        } else {
            let final_chunk = format!(
                "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}],\"usage\":{usage_json},\"timings\":{timings}}}",
                json_escape(self.chat_id),
                self.created,
                json_escape(self.model),
                json_escape(fr),
            );
            if !send_sse_data(w, &final_chunk) {
                return false;
            }
        }
        w.write_all(b"data: [DONE]\n\n").is_ok() && w.flush().is_ok()
    }
}

pub fn write_openai_sse_response<W: Write>(
    w: &mut W,
    tok: &Hy4Tokenizer,
    model: &str,
    chat_id: &str,
    created: u64,
    prompt_count: usize,
    started_in_think: bool,
    include_usage: bool,
    tools: &[ToolSpec],
    deltas: &[StepDelta],
    prompt_ms: f64,
    predicted_ms: f64,
) -> bool {
    let Some(mut enc) = OpenAiSseEncoder::new(
        tok,
        model,
        chat_id,
        created,
        prompt_count,
        started_in_think,
        include_usage,
        tools,
    )
    .start(w) else {
        return false;
    };
    for ev in deltas {
        if !enc.push_delta(w, ev) {
            return false;
        }
        if ev.is_finished() {
            break;
        }
    }
    enc.finish(w, prompt_ms, predicted_ms)
}

pub(super) fn handle_openai_chat<W: Write, P: DisconnectProbe>(
    req: &HttpRequest,
    w: &mut W,
    engine: &EngineHandle,
    probe: &P,
) -> bool {
    let root = match parse_json(&req.body, true) {
        Ok(v) => v,
        Err(e) => return write_json_error(w, "400 Bad Request", &e, req.close_conn),
    };
    if let Err(e) = checked_openai_n(&root) {
        return write_json_error(w, "400 Bad Request", &e, req.close_conn);
    }
    let stream = matches!(root.get("stream"), Some(JVal::Bool(true)));
    let include_usage = match checked_openai_stream_options(&root, stream) {
        Ok(b) => b,
        Err(e) => return write_json_error(w, "400 Bad Request", &e, req.close_conn),
    };
    let return_progress = match checked_openai_return_progress(&root, stream) {
        Ok(b) => b,
        Err(e) => return write_json_error(w, "400 Bad Request", &e, req.close_conn),
    };
    let msg_arr = match root.get("messages").and_then(|v| v.as_arr().ok()) {
        Some(a) => a,
        None => {
            return write_json_error(w, "400 Bad Request", "missing 'messages'", req.close_conn)
        }
    };
    let mut messages = Vec::with_capacity(msg_arr.len());
    let mut tool_call_ids: Vec<Option<String>> = Vec::with_capacity(msg_arr.len());
    for item in msg_arr {
        let role = match parse_openai_role(item) {
            Ok(r) => r,
            Err(e) => return write_json_error(w, "400 Bad Request", &e, req.close_conn),
        };
        let raw_content = item
            .get("content")
            .map(extract_text_content)
            .unwrap_or_default();
        let content = if role == "system" || role == "developer" {
            pin_billing_stamp(&raw_content)
        } else {
            raw_content
        };
        let reasoning_content = item
            .get("reasoning_content")
            .or_else(|| item.get("reasoning"))
            .and_then(|v| v.as_str().ok())
            .map(ToString::to_string);
        let tc_id = item
            .get("tool_call_id")
            .and_then(|v| v.as_str().ok())
            .map(ToString::to_string);
        let mut tool_calls = Vec::new();
        if let Some(JVal::Arr(tcs)) = item.get("tool_calls") {
            for (idx, tc) in tcs.iter().enumerate() {
                let id = tc
                    .get("id")
                    .and_then(|v| v.as_str().ok())
                    .map(ToString::to_string)
                    .unwrap_or_else(|| format!("call_{}", idx + 1));
                let f = tc.get("function").unwrap_or(tc);
                let fn_name = f
                    .get("name")
                    .and_then(|v| v.as_str().ok())
                    .unwrap_or("")
                    .to_string();
                let args_json = match f.get("arguments") {
                    Some(JVal::Str(s)) => s.clone(),
                    Some(v) => jval_to_json(v),
                    None => "{}".to_string(),
                };
                tool_calls.push(ToolCall {
                    id,
                    name: fn_name,
                    arguments_json: args_json,
                });
            }
        }
        messages.push(ChatMessage {
            role,
            content,
            reasoning_content,
            tool_calls,
        });
        tool_call_ids.push(tc_id);
    }
    reorder_tool_messages(&mut messages, &tool_call_ids);

    let tools = engine.stabilize_tools(parse_openai_tools(&root));
    let mut effort = parse_effort_openai(&root);
    let reasoning_budget = match parse_reasoning_budget_openai(&root) {
        Ok(b) => b,
        Err(e) => return write_json_error(w, "400 Bad Request", &e, req.close_conn),
    };
    let think_budget_tokens = match reasoning_budget {
        Some(0) => {
            effort = ReasoningEffort::NoThink;
            None
        }
        Some(n) => Some(n),
        None => None,
    };
    let explicit_lora_scale = match parse_lora_scale(&root) {
        Ok(s) => s,
        Err(e) => return write_json_error(w, "400 Bad Request", &e, req.close_conn),
    };
    let explicit_decensor_strength = match parse_decensor_strength(&root) {
        Ok(s) => s,
        Err(e) => return write_json_error(w, "400 Bad Request", &e, req.close_conn),
    };
    let explicit_engram_alpha = match parse_engram_alpha(&root) {
        Ok(s) => s,
        Err(e) => return write_json_error(w, "400 Bad Request", &e, req.close_conn),
    };
    let explicit_steer_strength = match parse_router_steer_strength(&root) {
        Ok(s) => s,
        Err(e) => return write_json_error(w, "400 Bad Request", &e, req.close_conn),
    };
    let explicit_cassette = match parse_cassette_request(&root) {
        Ok(c) => c,
        Err(e) => return write_json_error(w, "400 Bad Request", &e, req.close_conn),
    };
    let req_model = root.get("model").and_then(|v| v.as_str().ok());
    let (model, base_adapter) = match engine.resolve_request_all_adapters(
        req_model,
        explicit_lora_scale,
        explicit_decensor_strength,
        explicit_engram_alpha,
        explicit_steer_strength,
    ) {
        Ok(pair) => pair,
        Err(e) => return write_json_error(w, "400 Bad Request", &e, req.close_conn),
    };
    let adapter = match engine.apply_cassette_to_adapter(base_adapter, explicit_cassette.as_ref()) {
        Ok(a) => a,
        Err(e) => return write_json_error(w, "400 Bad Request", &e, req.close_conn),
    };
    let priority = parse_priority(&root, req);
    let explicit_contrastive_beta = match parse_contrastive_beta(&root) {
        Ok(b) => b,
        Err(e) => return write_json_error(w, "400 Bad Request", &e, req.close_conn),
    };
    let mut sampling = match parse_sampling_checked(&root, &engine.tokenizer.stop_tokens) {
        Ok(s) => s,
        Err(e) => return write_json_error(w, "400 Bad Request", &e, req.close_conn),
    };
    sampling.contrastive_beta =
        explicit_contrastive_beta.unwrap_or_else(|| engine.default_contrastive_beta());

    let prompt_tokens = engine.encode_chat_prompt_cached(&messages, &tools, effort, true);
    let prompt_count = prompt_tokens.len();
    if engine.cfg.max_context > 0 && prompt_count >= engine.cfg.max_context {
        return write_json_error(
            w,
            "400 Bad Request",
            &format!(
                "prompt length {prompt_count} exceeds max_context {}",
                engine.cfg.max_context
            ),
            req.close_conn,
        );
    }

    let t_submit = Instant::now();
    let req_opts = RequestOptions {
        adapter,
        think_budget_tokens,
    };
    let (req_id, rx) =
        match engine.try_submit_with_options(priority, prompt_tokens, sampling, req_opts) {
        Ok(pair) => pair,
        Err(SubmitError::QueueFull) => {
            return write_json_error(
                w,
                "503 Service Unavailable",
                "engine queue saturated: max queued requests reached",
                req.close_conn,
            );
        }
        Err(SubmitError::Shutdown) => {
            return write_json_error(w, "503 Service Unavailable", "engine shutting down", true);
        }
    };
    let mut cancel_guard = CancelOnDrop::new(engine, req_id);
    let chat_id = format!("chatcmpl-{req_id}");
    let created = unix_secs();
    let started_in_think = match engine.tokenizer.dialect {
        ChatDialect::NemoChonk => false,
        ChatDialect::Muse => effort != ReasoningEffort::NoThink || !tools.is_empty(),
        _ => effort != ReasoningEffort::NoThink,
    };

    if !stream {
        let mut tok_ids = Vec::new();
        let mut cached_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut finish_reason = None;
        let mut completed = false;
        let mut t_first_tok: Option<Instant> = None;
        loop {
            let ev = match rx.recv_timeout(DISCONNECT_POLL_INTERVAL) {
                Ok(ev) => ev,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if probe.is_disconnected() {
                        return false;
                    }
                    continue;
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    cancel_guard.disarm();
                    break;
                }
            };
            cached_tokens = ev.cached_tokens;
            completion_tokens = ev.completion_tokens;
            if let Some(tid) = ev.token_id() {
                if t_first_tok.is_none() {
                    t_first_tok = Some(Instant::now());
                }
                tok_ids.push(tid);
            }
            if ev.is_finished() {
                finish_reason = ev.finish_reason();
                if finish_reason != Some(FinishReason::Cancelled) {
                    completed = true;
                }
                cancel_guard.disarm();
                break;
            }
        }
        let t_done = Instant::now();
        if let Some(err_msg) = engine.take_request_error(req_id) {
            return write_json_error(
                w,
                "500 Internal Server Error",
                &format!("engine step error: {err_msg}"),
                true,
            );
        }
        if !completed {
            let msg = if engine.is_shutting_down() {
                "engine shutting down"
            } else {
                "request aborted before completion"
            };
            return write_json_error(w, "503 Service Unavailable", msg, true);
        }
        let reasoning_tokens = count_reasoning_tokens(&engine.tokenizer, &tok_ids, started_in_think);
        let parsed = engine
            .tokenizer
            .parse_completion_tokens_with_tools(&tok_ids, started_in_think, &tools);
        let fr = openai_finish_reason_str(finish_reason, !parsed.tool_calls.is_empty());

        let content_json = if parsed.content.is_empty() && !parsed.tool_calls.is_empty() {
            "null".to_string()
        } else {
            json_escape(&parsed.content)
        };
        let mut extra_fields = String::new();
        if !parsed.reasoning_content.is_empty() {
            extra_fields.push_str(&format!(
                ",\"reasoning_content\":{}",
                json_escape(&parsed.reasoning_content)
            ));
        }
        if !parsed.tool_calls.is_empty() {
            extra_fields.push_str(&format!(
                ",\"tool_calls\":{}",
                format_tool_calls_json(&parsed.tool_calls, false)
            ));
        }
        let timings = format_openai_timings_json(
            prompt_count,
            cached_tokens,
            completion_tokens,
            t_submit,
            t_first_tok,
            t_done,
        );
        let body = format!(
            "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{content_json}{extra_fields}}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{prompt_count},\"completion_tokens\":{completion_tokens},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{cached_tokens}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{reasoning_tokens}}}}},\"timings\":{timings}}}",
            json_escape(&chat_id),
            json_escape(&model),
            json_escape(fr),
            prompt_count + completion_tokens,
        );
        return write_response(w, "200 OK", "application/json", body.as_bytes(), req.close_conn);
    }

    let Some(mut enc) = OpenAiSseEncoder::new(
        &engine.tokenizer,
        &model,
        &chat_id,
        created,
        prompt_count,
        started_in_think,
        include_usage,
        &tools,
    )
    .start(w) else {
        return false;
    };

    let mut completed = false;
    let mut t_first_tok: Option<Instant> = None;
    let mut reading_prompt = return_progress;
    let mut last_sent_progress: Option<PromptProgress> = None;
    let mut last_progress_poll = Instant::now();
    let mut last_ping = Instant::now();
    let progress_poll_interval = Duration::from_millis(100);

    loop {
        let ev = match rx.recv_timeout(DISCONNECT_POLL_INTERVAL) {
            Ok(ev) => ev,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if probe.is_disconnected() {
                    return false;
                }
                if reading_prompt && last_progress_poll.elapsed() >= progress_poll_interval {
                    last_progress_poll = Instant::now();
                    if let Some(p) = engine.prompt_progress(req_id) {
                        if last_sent_progress != Some(p) {
                            if !send_openai_progress_chunk(w, &chat_id, &model, created, p, t_submit)
                            {
                                return false;
                            }
                            last_sent_progress = Some(p);
                        }
                    }
                }
                if last_ping.elapsed() >= SSE_KEEPALIVE_INTERVAL {
                    if !send_sse_comment(w, "ping") {
                        return false;
                    }
                    last_ping = Instant::now();
                }
                continue;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                cancel_guard.disarm();
                break;
            }
        };
        if reading_prompt {
            reading_prompt = false;
            let final_p = PromptProgress {
                total: prompt_count,
                cache: ev.cached_tokens.min(prompt_count),
                processed: prompt_count,
            };
            if last_sent_progress != Some(final_p) {
                if !send_openai_progress_chunk(w, &chat_id, &model, created, final_p, t_submit) {
                    return false;
                }
                last_sent_progress = Some(final_p);
            }
        }
        if ev.token_id().is_some() && t_first_tok.is_none() {
            t_first_tok = Some(Instant::now());
        }
        if ev.finish_reason() == Some(FinishReason::Cancelled) {
            cancel_guard.disarm();
            break;
        }
        if !enc.push_delta(w, &ev) {
            return false;
        }
        if ev.is_finished() {
            completed = true;
            cancel_guard.disarm();
            break;
        }
    }
    if let Some(err_msg) = engine.take_request_error(req_id) {
        let err_json = format!(
            "{{\"error\":{{\"message\":{},\"type\":\"server_error\"}}}}",
            json_escape(&format!("engine step error: {err_msg}"))
        );
        let _ = send_sse_data(w, &err_json);
        let _ = send_sse_data(w, "[DONE]");
        return false;
    }
    if !completed && engine.is_shutting_down() {
        return false;
    }
    let t_done = Instant::now();
    let prompt_end = t_first_tok.unwrap_or(t_done);
    let prompt_ms = prompt_end.duration_since(t_submit).as_secs_f64() * 1000.0;
    let predicted_ms = t_first_tok
        .map(|t1| t_done.duration_since(t1).as_secs_f64() * 1000.0)
        .unwrap_or(0.0);
    let _ = enc.finish(w, prompt_ms, predicted_ms);
    false
}
