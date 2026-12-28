use std::io::Write;
use std::sync::mpsc;
use std::time::Instant;

use ti_format::json::{parse_json, JVal};
use ti_sched::{FinishReason, RequestOptions, StepDelta};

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
    begin_sse, extract_text_content, parse_anthropic_role, parse_anthropic_thinking_budget,
    parse_cassette_request, parse_contrastive_beta, parse_decensor_strength, parse_engram_alpha,
    parse_lora_scale, parse_priority, parse_router_steer_strength, parse_sampling_checked,
    send_sse_event, write_json_error, write_response, HttpRequest,
};
use super::server::DisconnectProbe;
use super::{DISCONNECT_POLL_INTERVAL, SSE_KEEPALIVE_INTERVAL};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AnthropicBlockKind {
    Thinking,
    Text,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AnthropicWireState {
    AwaitingMessageStart,
    BetweenBlocks { next_block_idx: usize },
    InBlock { kind: AnthropicBlockKind, block_idx: usize },
    Failed,
}

impl AnthropicWireState {
    fn ensure_message_start<W: Write>(
        &mut self,
        w: &mut W,
        msg_id: &str,
        model: &str,
        input_tokens: usize,
        cached_tokens: usize,
    ) -> bool {
        match *self {
            Self::Failed => false,
            Self::BetweenBlocks { .. } | Self::InBlock { .. } => true,
            Self::AwaitingMessageStart => {
                let start_ev = format!(
                    "{{\"type\":\"message_start\",\"message\":{{\"id\":{},\"type\":\"message\",\"role\":\"assistant\",\"model\":{},\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{},\"cache_read_input_tokens\":{},\"output_tokens\":0}}}}}}",
                    json_escape(msg_id),
                    json_escape(model),
                    input_tokens,
                    cached_tokens,
                );
                if !send_sse_event(w, "message_start", &start_ev) {
                    *self = Self::Failed;
                    return false;
                }
                *self = Self::BetweenBlocks { next_block_idx: 0 };
                true
            }
        }
    }

    fn send_delta<W: Write>(
        &mut self,
        w: &mut W,
        want: AnthropicBlockKind,
        text: &str,
    ) -> bool {
        if matches!(*self, Self::Failed) {
            return false;
        }
        if text.is_empty() {
            return true;
        }
        let block_idx = match *self {
            Self::Failed | Self::AwaitingMessageStart => {
                *self = Self::Failed;
                return false;
            }
            Self::InBlock { kind, block_idx } if kind == want => block_idx,
            Self::InBlock { block_idx, .. } => {
                let stop = format!("{{\"type\":\"content_block_stop\",\"index\":{block_idx}}}");
                if !send_sse_event(w, "content_block_stop", &stop) {
                    *self = Self::Failed;
                    return false;
                }
                let next_idx = block_idx + 1;
                let payload = match want {
                    AnthropicBlockKind::Thinking => format!(
                        "{{\"type\":\"content_block_start\",\"index\":{next_idx},\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}"
                    ),
                    AnthropicBlockKind::Text => format!(
                        "{{\"type\":\"content_block_start\",\"index\":{next_idx},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}"
                    ),
                };
                if !send_sse_event(w, "content_block_start", &payload) {
                    *self = Self::Failed;
                    return false;
                }
                *self = Self::InBlock {
                    kind: want,
                    block_idx: next_idx,
                };
                next_idx
            }
            Self::BetweenBlocks { next_block_idx } => {
                let payload = match want {
                    AnthropicBlockKind::Thinking => format!(
                        "{{\"type\":\"content_block_start\",\"index\":{next_block_idx},\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}"
                    ),
                    AnthropicBlockKind::Text => format!(
                        "{{\"type\":\"content_block_start\",\"index\":{next_block_idx},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}"
                    ),
                };
                if !send_sse_event(w, "content_block_start", &payload) {
                    *self = Self::Failed;
                    return false;
                }
                *self = Self::InBlock {
                    kind: want,
                    block_idx: next_block_idx,
                };
                next_block_idx
            }
        };
        let delta = match want {
            AnthropicBlockKind::Thinking => format!(
                "{{\"type\":\"content_block_delta\",\"index\":{block_idx},\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":{}}}}}",
                json_escape(text)
            ),
            AnthropicBlockKind::Text => format!(
                "{{\"type\":\"content_block_delta\",\"index\":{block_idx},\"delta\":{{\"type\":\"text_delta\",\"text\":{}}}}}",
                json_escape(text)
            ),
        };
        if !send_sse_event(w, "content_block_delta", &delta) {
            *self = Self::Failed;
            return false;
        }
        true
    }

    fn close_open_block<W: Write>(&mut self, w: &mut W) -> bool {
        match *self {
            Self::Failed | Self::AwaitingMessageStart => {
                *self = Self::Failed;
                false
            }
            Self::BetweenBlocks { .. } => true,
            Self::InBlock { block_idx, .. } => {
                let stop = format!("{{\"type\":\"content_block_stop\",\"index\":{block_idx}}}");
                if !send_sse_event(w, "content_block_stop", &stop) {
                    *self = Self::Failed;
                    return false;
                }
                *self = Self::BetweenBlocks {
                    next_block_idx: block_idx + 1,
                };
                true
            }
        }
    }

    fn emit_tool_use_block<W: Write>(&mut self, w: &mut W, tc: &ToolCall) -> bool {
        let Self::BetweenBlocks { next_block_idx } = *self else {
            *self = Self::Failed;
            return false;
        };
        let bs = format!(
            "{{\"type\":\"content_block_start\",\"index\":{next_block_idx},\"content_block\":{{\"type\":\"tool_use\",\"id\":{},\"name\":{},\"input\":{{}}}}}}",
            json_escape(&tc.id),
            json_escape(&tc.name),
        );
        if !send_sse_event(w, "content_block_start", &bs) {
            *self = Self::Failed;
            return false;
        }
        let bd = format!(
            "{{\"type\":\"content_block_delta\",\"index\":{next_block_idx},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":{}}}}}",
            json_escape(&tc.arguments_json),
        );
        if !send_sse_event(w, "content_block_delta", &bd) {
            *self = Self::Failed;
            return false;
        }
        let be = format!("{{\"type\":\"content_block_stop\",\"index\":{next_block_idx}}}");
        if !send_sse_event(w, "content_block_stop", &be) {
            *self = Self::Failed;
            return false;
        }
        *self = Self::BetweenBlocks {
            next_block_idx: next_block_idx + 1,
        };
        true
    }
}

pub struct AnthropicSseEncoder<'a> {
    tok: &'a Hy4Tokenizer,
    model: &'a str,
    msg_id: &'a str,
    input_tokens: usize,
    started_in_think: bool,
    tools: &'a [ToolSpec],
}

pub struct AnthropicSseStream<'a> {
    tok: &'a Hy4Tokenizer,
    model: &'a str,
    msg_id: &'a str,
    input_tokens: usize,
    started_in_think: bool,
    tools: &'a [ToolSpec],
    wire: AnthropicWireState,
    dec: StreamUtf8Decoder,
    phase: SseContentPhase,
    muse_router: Option<MuseStreamRouter>,
    tool_markup: ToolMarkupMode,
    tool_filter: ToolTagHoldback,
    tok_ids: Vec<i32>,
    cached_tokens: usize,
    out_tokens: usize,
    finish_state: StreamFinishState,
}

impl<'a> AnthropicSseEncoder<'a> {
    pub fn new(
        tok: &'a Hy4Tokenizer,
        model: &'a str,
        msg_id: &'a str,
        input_tokens: usize,
        started_in_think: bool,
        tools: &'a [ToolSpec],
    ) -> Self {
        Self {
            tok,
            model,
            msg_id,
            input_tokens,
            started_in_think,
            tools,
        }
    }

    pub fn start<W: Write>(self, w: &mut W) -> Option<AnthropicSseStream<'a>> {
        if !begin_sse(w) {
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
        Some(AnthropicSseStream {
            tok: self.tok,
            model: self.model,
            msg_id: self.msg_id,
            input_tokens: self.input_tokens,
            started_in_think: self.started_in_think,
            tools: self.tools,
            wire: AnthropicWireState::AwaitingMessageStart,
            dec: StreamUtf8Decoder::default(),
            phase,
            muse_router,
            tool_markup,
            tool_filter,
            tok_ids: Vec::new(),
            cached_tokens: 0,
            out_tokens: 0,
            finish_state: StreamFinishState::Open,
        })
    }
}

impl<'a> AnthropicSseStream<'a> {
    #[inline]
    pub fn is_finished(&self) -> bool {
        self.finish_state.is_finished()
    }

    pub fn push_delta<W: Write>(&mut self, w: &mut W, ev: &StepDelta) -> bool {
        if matches!(self.wire, AnthropicWireState::Failed) {
            return false;
        }
        if self.finish_state.is_finished() {
            return true;
        }
        self.cached_tokens = ev.cached_tokens;
        self.out_tokens = ev.completion_tokens;
        if !self.wire.ensure_message_start(
            w,
            self.msg_id,
            self.model,
            self.input_tokens,
            self.cached_tokens,
        ) {
            return false;
        }
        if let Some(tid) = ev.token_id() {
            self.tok_ids.push(tid);
            if !self.tok.stop_tokens.contains(&tid) {
                if let Some(mr) = self.muse_router.as_mut() {
                    match mr.push_token(self.tok, &mut self.dec, tid) {
                        MuseStreamAction::None => {}
                        MuseStreamAction::Thinking(piece) => {
                            if !self.wire.send_delta(w, AnthropicBlockKind::Thinking, &piece) {
                                return false;
                            }
                        }
                        MuseStreamAction::Content(piece) => {
                            let emit = self.tool_filter.push(&piece);
                            if !self.wire.send_delta(w, AnthropicBlockKind::Text, &emit) {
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
                                if !self.wire.send_delta(w, AnthropicBlockKind::Text, &emit) {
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
                                    if !self.wire.send_delta(w, AnthropicBlockKind::Text, &pending)
                                    {
                                        return false;
                                    }
                                }
                            }
                            self.phase = SseContentPhase::Thinking;
                        } else if self.tok.think_close_id == Some(tid) {
                            let flushed = self.dec.flush();
                            if !flushed.is_empty() {
                                let emit = self.tool_filter.push(&flushed);
                                if !self.wire.send_delta(w, AnthropicBlockKind::Text, &emit) {
                                    return false;
                                }
                            }
                        } else {
                            let piece = self.dec.push_token(self.tok, tid, true);
                            if !piece.is_empty() {
                                let emit = self.tool_filter.push(&piece);
                                if !self.wire.send_delta(w, AnthropicBlockKind::Text, &emit) {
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
                                && !self.wire.send_delta(w, AnthropicBlockKind::Thinking, &flushed)
                            {
                                return false;
                            }
                            self.phase = SseContentPhase::Content;
                        } else {
                            let piece = self.dec.push_token(self.tok, tid, true);
                            if !piece.is_empty()
                                && !self.wire.send_delta(w, AnthropicBlockKind::Thinking, &piece)
                            {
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

    pub fn finish<W: Write>(mut self, w: &mut W) -> bool {
        if !self.wire.ensure_message_start(
            w,
            self.msg_id,
            self.model,
            self.input_tokens,
            self.cached_tokens,
        ) {
            return false;
        }
        if let Some(mr) = self.muse_router.as_mut() {
            match mr.flush(&mut self.dec) {
                MuseStreamAction::None => {}
                MuseStreamAction::Thinking(tail) => {
                    if !self.wire.send_delta(w, AnthropicBlockKind::Thinking, &tail) {
                        return false;
                    }
                }
                MuseStreamAction::Content(tail) => {
                    let emit = self.tool_filter.push(&tail);
                    if !self.wire.send_delta(w, AnthropicBlockKind::Text, &emit) {
                        return false;
                    }
                }
            }
            let held = self.tool_filter.flush();
            if !held.is_empty() && !self.wire.send_delta(w, AnthropicBlockKind::Text, &held) {
                return false;
            }
        } else {
        match self.phase {
            SseContentPhase::InTokenIdToolCall => {}
            SseContentPhase::Thinking => {
                let tail = self.dec.flush();
                if !tail.is_empty()
                    && !self.wire.send_delta(w, AnthropicBlockKind::Thinking, &tail)
                {
                    return false;
                }
                if self
                    .tool_markup
                    .should_flush_holdback(self.tool_filter.emitted_any())
                {
                    let held = self.tool_filter.flush();
                    if !held.is_empty()
                        && !self.wire.send_delta(w, AnthropicBlockKind::Text, &held)
                    {
                        return false;
                    }
                }
            }
            SseContentPhase::Content => {
                let tail = self.dec.flush();
                if !tail.is_empty() {
                    let emit = self.tool_filter.push(&tail);
                    if !self.wire.send_delta(w, AnthropicBlockKind::Text, &emit) {
                        return false;
                    }
                }
                if self
                    .tool_markup
                    .should_flush_holdback(self.tool_filter.emitted_any())
                {
                    let held = self.tool_filter.flush();
                    if !held.is_empty()
                        && !self.wire.send_delta(w, AnthropicBlockKind::Text, &held)
                    {
                        return false;
                    }
                }
            }
        }
        }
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
            if !fallback.is_empty() && !self.wire.send_delta(w, AnthropicBlockKind::Text, &fallback)
            {
                return false;
            }
        }
        if !self.wire.close_open_block(w) {
            return false;
        }
        for tc in &parsed.tool_calls {
            if !self.wire.emit_tool_use_block(w, tc) {
                return false;
            }
        }

        let stop_reason = if !parsed.tool_calls.is_empty() {
            "tool_use"
        } else if self.finish_state.reason() == Some(FinishReason::Length) {
            "max_tokens"
        } else {
            "end_turn"
        };
        let md = format!(
            "{{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":{},\"stop_sequence\":null}},\"usage\":{{\"input_tokens\":{},\"cache_read_input_tokens\":{},\"output_tokens\":{}}}}}",
            json_escape(stop_reason),
            self.input_tokens,
            self.cached_tokens,
            self.out_tokens,
        );
        if !send_sse_event(w, "message_delta", &md) {
            return false;
        }
        send_sse_event(w, "message_stop", r#"{"type":"message_stop"}"#)
    }
}

pub fn write_anthropic_sse_response<W: Write>(
    w: &mut W,
    tok: &Hy4Tokenizer,
    model: &str,
    msg_id: &str,
    input_tokens: usize,
    started_in_think: bool,
    tools: &[ToolSpec],
    deltas: &[StepDelta],
) -> bool {
    let Some(mut enc) = AnthropicSseEncoder::new(
        tok,
        model,
        msg_id,
        input_tokens,
        started_in_think,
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
    enc.finish(w)
}

pub(super) fn handle_anthropic_messages<W: Write, P: DisconnectProbe>(
    req: &HttpRequest,
    w: &mut W,
    engine: &EngineHandle,
    probe: &P,
) -> bool {
    let root = match parse_json(&req.body, true) {
        Ok(v) => v,
        Err(e) => return write_json_error(w, "400 Bad Request", &e, req.close_conn),
    };
    let mut messages = Vec::new();
    let mut tool_call_ids: Vec<Option<String>> = Vec::new();
    if let Some(sys) = root.get("system") {
        let st = pin_billing_stamp(&extract_text_content(sys));
        if !st.is_empty() {
            messages.push(ChatMessage {
                role: "system".to_string(),
                content: st,
                reasoning_content: None,
                tool_calls: vec![],
            });
            tool_call_ids.push(None);
        }
    }
    let Some(msg_arr) = root.get("messages").and_then(|v| v.as_arr().ok()) else {
        return write_json_error(w, "400 Bad Request", "missing 'messages'", req.close_conn);
    };
    for item in msg_arr {
        let role = match parse_anthropic_role(item) {
            Ok(r) => r,
            Err(e) => return write_json_error(w, "400 Bad Request", &e, req.close_conn),
        };
        match item.get("content") {
            Some(JVal::Str(s)) => {
                messages.push(ChatMessage {
                    role,
                    content: s.clone(),
                    reasoning_content: None,
                    tool_calls: vec![],
                });
                tool_call_ids.push(None);
            }
            Some(JVal::Arr(blocks)) => {
                let mut text = String::new();
                let mut thinking = String::new();
                let mut tool_calls = Vec::new();
                let mut tool_results: Vec<(String, Option<String>)> = Vec::new();
                for b in blocks {
                    let btype = b.get("type").and_then(|v| v.as_str().ok()).unwrap_or("text");
                    match btype {
                        "text" => {
                            if let Some(t) = b.get("text").and_then(|v| v.as_str().ok()) {
                                text.push_str(t);
                            }
                        }
                        "thinking" => {
                            if let Some(t) = b.get("thinking").and_then(|v| v.as_str().ok()) {
                                thinking.push_str(t);
                            }
                        }
                        "tool_use" => {
                            let id = b
                                .get("id")
                                .and_then(|v| v.as_str().ok())
                                .unwrap_or("toolu_1")
                                .to_string();
                            let name = b
                                .get("name")
                                .and_then(|v| v.as_str().ok())
                                .unwrap_or("")
                                .to_string();
                            let args = b
                                .get("input")
                                .map(jval_to_json)
                                .unwrap_or_else(|| "{}".to_string());
                            tool_calls.push(ToolCall {
                                id,
                                name,
                                arguments_json: args,
                            });
                        }
                        "tool_result" => {
                            let res = b
                                .get("content")
                                .map(extract_text_content)
                                .unwrap_or_default();
                            let tu_id = b
                                .get("tool_use_id")
                                .and_then(|v| v.as_str().ok())
                                .map(ToString::to_string);
                            tool_results.push((res, tu_id));
                        }
                        _ => {}
                    }
                }
                if !tool_results.is_empty() {
                    for (tr, tu_id) in tool_results {
                        messages.push(ChatMessage {
                            role: "tool".to_string(),
                            content: tr,
                            reasoning_content: None,
                            tool_calls: vec![],
                        });
                        tool_call_ids.push(tu_id);
                    }
                    if !text.is_empty() {
                        messages.push(ChatMessage {
                            role,
                            content: text,
                            reasoning_content: None,
                            tool_calls: vec![],
                        });
                        tool_call_ids.push(None);
                    }
                } else {
                    messages.push(ChatMessage {
                        role,
                        content: text,
                        reasoning_content: if thinking.is_empty() {
                            None
                        } else {
                            Some(thinking)
                        },
                        tool_calls,
                    });
                    tool_call_ids.push(None);
                }
            }
            _ => {}
        }
    }
    reorder_tool_messages(&mut messages, &tool_call_ids);

    let mut tools = Vec::new();
    if let Some(JVal::Arr(arr)) = root.get("tools") {
        for t in arr {
            if let Some(name) = t.get("name").and_then(|v| v.as_str().ok()) {
                tools.push(ToolSpec {
                    name: name.to_string(),
                    description: t
                        .get("description")
                        .and_then(|v| v.as_str().ok())
                        .unwrap_or("")
                        .to_string(),
                    parameters_json: t
                        .get("input_schema")
                        .map(jval_to_json)
                        .unwrap_or_else(|| "{}".to_string()),
                });
            }
        }
    }

    let tools = engine.stabilize_tools(tools);

    let mut effort = match root
        .get("thinking")
        .and_then(|t| t.get("type"))
        .and_then(|v| v.as_str().ok())
    {
        Some("disabled") => ReasoningEffort::NoThink,
        Some("enabled") | Some("adaptive") => ReasoningEffort::High,
        _ if matches!(
            engine.tokenizer.dialect,
            ChatDialect::Hy4 | ChatDialect::Glm4 | ChatDialect::NemoChonk | ChatDialect::Muse
        ) =>
        {
            ReasoningEffort::NoThink
        }
        _ => ReasoningEffort::High,
    };
    let thinking_budget = match parse_anthropic_thinking_budget(&root) {
        Ok(b) => b,
        Err(e) => return write_json_error(w, "400 Bad Request", &e, req.close_conn),
    };
    let think_budget_tokens = match thinking_budget {
        Some(0) => {
            effort = ReasoningEffort::NoThink;
            None
        }
        Some(n) if effort != ReasoningEffort::NoThink => Some(n),
        _ => None,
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
    let stream = matches!(root.get("stream"), Some(JVal::Bool(true)));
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
    let input_tokens = prompt_tokens.len();
    if engine.cfg.max_context > 0 && input_tokens >= engine.cfg.max_context {
        return write_json_error(
            w,
            "400 Bad Request",
            &format!(
                "prompt length {input_tokens} exceeds max_context {}",
                engine.cfg.max_context
            ),
            req.close_conn,
        );
    }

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
    let msg_id = format!("msg_{req_id}");
    let started_in_think = match engine.tokenizer.dialect {
        ChatDialect::NemoChonk => false,
        ChatDialect::Muse => effort != ReasoningEffort::NoThink || !tools.is_empty(),
        _ => effort != ReasoningEffort::NoThink,
    };

    if !stream {
        let mut tok_ids = Vec::new();
        let mut cached = 0usize;
        let mut out_tokens = 0usize;
        let mut finish_reason = None;
        let mut completed = false;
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
            cached = ev.cached_tokens;
            out_tokens = ev.completion_tokens;
            if let Some(tid) = ev.token_id() {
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
        let parsed = engine
            .tokenizer
            .parse_completion_tokens_with_tools(&tok_ids, started_in_think, &tools);
        let mut blocks = Vec::new();
        if !parsed.reasoning_content.is_empty() {
            blocks.push(format!(
                "{{\"type\":\"thinking\",\"thinking\":{}}}",
                json_escape(&parsed.reasoning_content)
            ));
        }
        if !parsed.content.is_empty() || parsed.tool_calls.is_empty() {
            blocks.push(format!(
                "{{\"type\":\"text\",\"text\":{}}}",
                json_escape(&parsed.content)
            ));
        }
        for tc in &parsed.tool_calls {
            blocks.push(format!(
                "{{\"type\":\"tool_use\",\"id\":{},\"name\":{},\"input\":{}}}",
                json_escape(&tc.id),
                json_escape(&tc.name),
                if tc.arguments_json.is_empty() {
                    "{}"
                } else {
                    &tc.arguments_json
                }
            ));
        }
        let stop_reason = if !parsed.tool_calls.is_empty() {
            "tool_use"
        } else if finish_reason == Some(FinishReason::Length) {
            "max_tokens"
        } else {
            "end_turn"
        };
        let body = format!(
            "{{\"id\":{},\"type\":\"message\",\"role\":\"assistant\",\"model\":{},\"content\":[{}],\"stop_reason\":{},\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{input_tokens},\"cache_read_input_tokens\":{cached},\"output_tokens\":{out_tokens}}}}}",
            json_escape(&msg_id),
            json_escape(&model),
            blocks.join(","),
            json_escape(stop_reason),
        );
        return write_response(w, "200 OK", "application/json", body.as_bytes(), req.close_conn);
    }

    let Some(mut enc) = AnthropicSseEncoder::new(
        &engine.tokenizer,
        &model,
        &msg_id,
        input_tokens,
        started_in_think,
        &tools,
    )
    .start(w) else {
        return false;
    };

    let mut completed = false;
    let mut last_ping = Instant::now();
    loop {
        let ev = match rx.recv_timeout(DISCONNECT_POLL_INTERVAL) {
            Ok(ev) => ev,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if probe.is_disconnected() {
                    return false;
                }
                if last_ping.elapsed() >= SSE_KEEPALIVE_INTERVAL {
                    if !send_sse_event(w, "ping", r#"{"type":"ping"}"#) {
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
            "{{\"type\":\"error\",\"error\":{{\"type\":\"api_error\",\"message\":{}}}}}",
            json_escape(&format!("engine step error: {err_msg}"))
        );
        let _ = send_sse_event(w, "error", &err_json);
        return false;
    }
    if !completed && engine.is_shutting_down() {
        return false;
    }
    let _ = enc.finish(w);
    false
}
