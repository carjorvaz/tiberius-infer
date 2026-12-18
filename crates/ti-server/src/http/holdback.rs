use ti_sched::FinishReason;

use crate::tokenizer::{
    ChatDialect, Hy4Tokenizer, DSV41_DSML_CALLS_OPEN, GLM4_TOOL_CALL_OPEN, QWEN_TOOL_CALL_OPEN,
    TEKKEN_TOOL_CALLS_STR, TOK_TOOL_CALLS_OPEN, TOK_TOOL_CALL_OPEN,
};

const MAX_LEADING_WS_HOLDBACK: usize = 64;
const HY4_TOOL_OPEN_MARKERS: &[&str] = &[TOK_TOOL_CALLS_OPEN, TOK_TOOL_CALL_OPEN];
const DSV41_TOOL_OPEN_MARKERS: &[&str] = &[DSV41_DSML_CALLS_OPEN];
const QWEN_TOOL_OPEN_MARKERS: &[&str] = &[QWEN_TOOL_CALL_OPEN];
const GLM4_TOOL_OPEN_MARKERS: &[&str] = &[GLM4_TOOL_CALL_OPEN];
const NEMOCHONK_TOOL_OPEN_MARKERS: &[&str] = &[TEKKEN_TOOL_CALLS_STR];

enum HoldbackState {
    Leading { leading_ws: String, buf: String },
    Streaming { buf: String },
    InTool { emitted_any: bool },
}

pub struct ToolTagHoldback {
    markers: &'static [&'static str],
    state: HoldbackState,
}

impl ToolTagHoldback {
    pub fn for_dialect(dialect: ChatDialect) -> Self {
        let markers = match dialect {
            ChatDialect::Hy4 => HY4_TOOL_OPEN_MARKERS,
            ChatDialect::DeepSeekV41 => DSV41_TOOL_OPEN_MARKERS,
            ChatDialect::Qwen35 | ChatDialect::Qwen4 => QWEN_TOOL_OPEN_MARKERS,
            ChatDialect::Glm4 => GLM4_TOOL_OPEN_MARKERS,
            ChatDialect::NemoChonk => NEMOCHONK_TOOL_OPEN_MARKERS,
        };
        Self {
            markers,
            state: HoldbackState::Leading {
                leading_ws: String::new(),
                buf: String::new(),
            },
        }
    }

    pub fn leading_ws_only() -> Self {
        Self {
            markers: &[],
            state: HoldbackState::Leading {
                leading_ws: String::new(),
                buf: String::new(),
            },
        }
    }

    pub fn in_tool(&self) -> bool {
        matches!(self.state, HoldbackState::InTool { .. })
    }

    pub fn emitted_any(&self) -> bool {
        match self.state {
            HoldbackState::Leading { .. } => false,
            HoldbackState::Streaming { .. } => true,
            HoldbackState::InTool { emitted_any } => emitted_any,
        }
    }

    pub fn discard_leading_ws(&mut self) {
        if let HoldbackState::Leading { leading_ws, buf } = &mut self.state {
            leading_ws.clear();
            buf.clear();
        }
    }

    fn emit_segment(&mut self, seg: String) -> String {
        if seg.is_empty() {
            return seg;
        }
        match &mut self.state {
            HoldbackState::Leading { leading_ws, buf } => {
                if seg.trim().is_empty()
                    && leading_ws.len().saturating_add(seg.len()) <= MAX_LEADING_WS_HOLDBACK
                {
                    leading_ws.push_str(&seg);
                    return String::new();
                }
                let mut out = core::mem::take(leading_ws);
                out.push_str(&seg);
                let rem_buf = core::mem::take(buf);
                self.state = HoldbackState::Streaming { buf: rem_buf };
                out
            }
            HoldbackState::Streaming { .. } => seg,
            HoldbackState::InTool { .. } => String::new(),
        }
    }

    pub fn push(&mut self, piece: &str) -> String {
        if piece.is_empty() || self.in_tool() {
            return String::new();
        }
        if self.markers.is_empty() {
            return self.emit_segment(piece.to_string());
        }
        let earliest_match = {
            let buf = match &mut self.state {
                HoldbackState::Leading { buf, .. } | HoldbackState::Streaming { buf } => buf,
                HoldbackState::InTool { .. } => return String::new(),
            };
            buf.push_str(piece);
            let mut best: Option<usize> = None;
            for &m in self.markers {
                if let Some(pos) = buf.find(m) {
                    best = Some(match best {
                        Some(cur) => cur.min(pos),
                        None => pos,
                    });
                }
            }
            best
        };
        if let Some(pos) = earliest_match {
            match &mut self.state {
                HoldbackState::Leading { leading_ws, buf } => {
                    let prefix = buf[..pos].to_string();
                    if prefix.trim().is_empty() {
                        self.state = HoldbackState::InTool { emitted_any: false };
                        return String::new();
                    }
                    let mut out = core::mem::take(leading_ws);
                    out.push_str(&prefix);
                    self.state = HoldbackState::InTool { emitted_any: true };
                    return out;
                }
                HoldbackState::Streaming { buf } => {
                    let prefix = buf[..pos].to_string();
                    self.state = HoldbackState::InTool { emitted_any: true };
                    return prefix;
                }
                HoldbackState::InTool { .. } => return String::new(),
            }
        }

        let max_marker_len = self.markers.iter().map(|m| m.len()).max().unwrap_or(0);
        let emit_raw = {
            let buf = match &mut self.state {
                HoldbackState::Leading { buf, .. } | HoldbackState::Streaming { buf } => buf,
                HoldbackState::InTool { .. } => return String::new(),
            };
            let mut start = buf
                .len()
                .saturating_sub(max_marker_len.saturating_sub(1));
            while start < buf.len() && !buf.is_char_boundary(start) {
                start += 1;
            }
            let mut hold_start = buf.len();
            for (rel, _) in buf[start..].char_indices() {
                let idx = start + rel;
                let suffix = &buf[idx..];
                if self.markers.iter().any(|m| m.starts_with(suffix)) {
                    hold_start = idx;
                    break;
                }
            }
            if hold_start == 0 {
                return String::new();
            }
            if hold_start == buf.len() {
                core::mem::take(buf)
            } else {
                let s = buf[..hold_start].to_string();
                buf.drain(..hold_start);
                s
            }
        };
        self.emit_segment(emit_raw)
    }

    pub fn flush(&mut self) -> String {
        match &mut self.state {
            HoldbackState::InTool { .. } => String::new(),
            HoldbackState::Leading { leading_ws, buf } => {
                if leading_ws.is_empty() && buf.is_empty() {
                    return String::new();
                }
                let mut out = core::mem::take(leading_ws);
                out.push_str(buf);
                self.state = HoldbackState::Streaming { buf: String::new() };
                out
            }
            HoldbackState::Streaming { buf } => core::mem::take(buf),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ToolMarkupMode {
    TextTags,
    TokenIds { seen_tool: bool },
}

impl ToolMarkupMode {
    #[inline]
    pub(super) fn from_tokenizer(tok: &Hy4Tokenizer) -> Self {
        if tok.uses_token_id_tool_markup() {
            Self::TokenIds { seen_tool: false }
        } else {
            Self::TextTags
        }
    }

    #[inline]
    pub(super) fn uses_token_ids(self) -> bool {
        matches!(self, Self::TokenIds { .. })
    }

    #[inline]
    pub(super) fn should_flush_holdback(self, emitted_any: bool) -> bool {
        match self {
            Self::TextTags => true,
            Self::TokenIds { seen_tool } => !seen_tool || emitted_any,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SseContentPhase {
    Thinking,
    Content,
    InTokenIdToolCall,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StreamFinishState {
    Open,
    Finished(Option<FinishReason>),
}

impl StreamFinishState {
    #[inline]
    pub(super) fn is_finished(self) -> bool {
        matches!(self, Self::Finished(_))
    }

    #[inline]
    pub(super) fn reason(self) -> Option<FinishReason> {
        match self {
            Self::Open => None,
            Self::Finished(r) => r,
        }
    }
}
