use std::io::{BufRead, BufReader, Read, Write};
use std::time::{SystemTime, UNIX_EPOCH};

use ti_format::json::JVal;
use ti_moe::cassette::{
    validate_cassette_beta, validate_cassette_name, CASSETTE_BETA_MAX, CASSETTE_BETA_MIN,
};
use ti_sched::{Priority, SamplingParams, CONTRASTIVE_BETA_MAX};

use crate::tokenizer::{
    json_escape, jval_to_json, Hy4Tokenizer, ReasoningEffort, ToolCall, ToolSpec,
};

use super::{MAX_BODY_BYTES, MAX_HEADER_BYTES, MAX_HEADER_COUNT};

const MAX_CHUNK_LINE_BYTES: usize = 1024;
const MAX_COMPLETION_TOKENS: usize = 131_072;
pub const LORA_SCALE_MIN: f32 = 0.0;
pub const LORA_SCALE_MAX: f32 = 2.0;
pub const DECENSOR_STRENGTH_MIN: f32 = ti_format::ortho_proj::ORTHO_PROJ_STRENGTH_MIN;
pub const DECENSOR_STRENGTH_MAX: f32 = ti_format::ortho_proj::ORTHO_PROJ_STRENGTH_MAX;
pub const ENGRAM_ALPHA_MIN: f32 = ti_format::ortho_proj::ENGRAM_ALPHA_MIN;
pub const ENGRAM_ALPHA_MAX: f32 = ti_format::ortho_proj::ENGRAM_ALPHA_MAX;
pub const ROUTER_STEER_STRENGTH_MIN: f32 = ti_format::router_steer::ROUTER_STEER_STRENGTH_MIN;
pub const ROUTER_STEER_STRENGTH_MAX: f32 = ti_format::router_steer::ROUTER_STEER_STRENGTH_MAX;
pub const CONTRASTIVE_BETA_MIN: f32 = 0.0;

#[derive(Clone, Debug, PartialEq)]
pub struct CassetteRequestSpec {
    pub name: Option<String>,
    pub beta: Option<f32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HttpParseError {
    HeadersTooLarge,
    PayloadTooLarge,
    MalformedRequest(String),
    Io(String),
}

impl HttpParseError {
    pub fn status_line(&self) -> &'static str {
        match self {
            Self::HeadersTooLarge => "431 Request Header Fields Too Large",
            Self::PayloadTooLarge => "413 Payload Too Large",
            Self::MalformedRequest(_) => "400 Bad Request",
            Self::Io(_) => "400 Bad Request",
        }
    }
}

impl std::fmt::Display for HttpParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::HeadersTooLarge => write!(f, "request headers exceed limit"),
            Self::PayloadTooLarge => write!(f, "request payload exceeds limit"),
            Self::MalformedRequest(msg) => write!(f, "malformed HTTP request: {msg}"),
            Self::Io(msg) => write!(f, "socket read error: {msg}"),
        }
    }
}

impl std::error::Error for HttpParseError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    pub close_conn: bool,
}

impl HttpRequest {
    pub fn header(&self, name: &str) -> Option<&str> {
        let low = name.to_ascii_lowercase();
        self.headers
            .iter()
            .find(|(k, _)| k == &low)
            .map(|(_, v)| v.as_str())
    }
}

fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
    too_large_err: fn() -> HttpParseError,
) -> Result<Option<String>, HttpParseError> {
    let mut raw = Vec::new();
    loop {
        let avail = match reader.fill_buf() {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(HttpParseError::Io(e.to_string())),
        };
        if avail.is_empty() {
            break;
        }
        let nl = avail.iter().position(|&b| b == b'\n');
        let take = match nl {
            Some(p) => p + 1,
            None => avail.len(),
        };
        if raw.len().saturating_add(take) > max_bytes {
            return Err(too_large_err());
        }
        raw.extend_from_slice(&avail[..take]);
        reader.consume(take);
        if nl.is_some() {
            break;
        }
    }
    if raw.is_empty() {
        return Ok(None);
    }
    String::from_utf8(raw)
        .map(Some)
        .map_err(|_| HttpParseError::MalformedRequest("invalid UTF-8 in HTTP header".to_string()))
}

pub fn read_http_request<R: Read>(
    reader: &mut BufReader<R>,
) -> Result<Option<HttpRequest>, HttpParseError> {
    read_http_request_with_limits(reader, MAX_HEADER_BYTES, MAX_BODY_BYTES)
}

pub fn read_http_request_with_limits<R: Read>(
    reader: &mut BufReader<R>,
    max_header_bytes: usize,
    max_body_bytes: usize,
) -> Result<Option<HttpRequest>, HttpParseError> {
    let Some(req_line) =
        read_bounded_line(reader, max_header_bytes, || HttpParseError::HeadersTooLarge)?
    else {
        return Ok(None);
    };
    let mut total_header_bytes = req_line.len();
    let line = req_line.trim_end_matches(['\r', '\n']);
    let mut parts = line.split_whitespace();
    let method = parts
        .next()
        .filter(|m| !m.is_empty() && m.bytes().all(|b| b.is_ascii_alphabetic()))
        .ok_or_else(|| {
            HttpParseError::MalformedRequest("missing or invalid HTTP method".to_string())
        })?
        .to_ascii_uppercase();
    let raw_target = parts
        .next()
        .filter(|t| t.starts_with('/') || *t == "*")
        .ok_or_else(|| {
            HttpParseError::MalformedRequest("missing or invalid request target".to_string())
        })?;
    let version = parts
        .next()
        .ok_or_else(|| HttpParseError::MalformedRequest("missing HTTP version".to_string()))?;
    if !version.eq_ignore_ascii_case("HTTP/1.1") && !version.eq_ignore_ascii_case("HTTP/1.0") {
        return Err(HttpParseError::MalformedRequest(format!(
            "unsupported HTTP version '{version}'"
        )));
    }
    if parts.next().is_some() {
        return Err(HttpParseError::MalformedRequest(
            "unexpected trailing tokens in request line".to_string(),
        ));
    }
    let path = raw_target
        .split('?')
        .next()
        .unwrap_or(raw_target)
        .to_string();

    let mut headers = Vec::new();
    let mut content_len: Option<usize> = None;
    let mut chunked = false;
    let mut close_conn = version.eq_ignore_ascii_case("HTTP/1.0");
    loop {
        let rem_hdr = max_header_bytes.saturating_sub(total_header_bytes);
        if rem_hdr == 0 {
            return Err(HttpParseError::HeadersTooLarge);
        }
        let Some(hline) =
            read_bounded_line(reader, rem_hdr, || HttpParseError::HeadersTooLarge)?
        else {
            return Err(HttpParseError::MalformedRequest(
                "unexpected EOF in HTTP headers".to_string(),
            ));
        };
        total_header_bytes = total_header_bytes.saturating_add(hline.len());
        let trimmed = hline.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if headers.len() >= MAX_HEADER_COUNT {
            return Err(HttpParseError::HeadersTooLarge);
        }
        let Some((k, v)) = trimmed.split_once(':') else {
            return Err(HttpParseError::MalformedRequest(
                "header line missing ':'".to_string(),
            ));
        };
        let kl = k.trim().to_ascii_lowercase();
        if kl.is_empty() {
            return Err(HttpParseError::MalformedRequest(
                "empty header name".to_string(),
            ));
        }
        let vt = v.trim().to_string();
        if kl == "content-length" {
            let parsed = vt.parse::<usize>().map_err(|_| {
                HttpParseError::MalformedRequest("invalid Content-Length".to_string())
            })?;
            if let Some(prev) = content_len {
                if prev != parsed {
                    return Err(HttpParseError::MalformedRequest(
                        "conflicting Content-Length headers".to_string(),
                    ));
                }
            }
            content_len = Some(parsed);
        } else if kl == "transfer-encoding" && vt.to_ascii_lowercase().contains("chunked") {
            chunked = true;
        } else if kl == "connection" {
            if vt.eq_ignore_ascii_case("close") {
                close_conn = true;
            } else if vt.eq_ignore_ascii_case("keep-alive") {
                close_conn = false;
            }
        }
        headers.push((kl, vt));
    }

    let mut body = Vec::new();
    if chunked {
        let mut trailer_bytes = 0usize;
        loop {
            let Some(sz_line) = read_bounded_line(reader, MAX_CHUNK_LINE_BYTES, || {
                HttpParseError::MalformedRequest("chunk header line too long".to_string())
            })?
            else {
                return Err(HttpParseError::MalformedRequest(
                    "unexpected EOF in chunked body".to_string(),
                ));
            };
            let hex = sz_line.trim().split(';').next().unwrap_or("").trim();
            let sz = usize::from_str_radix(hex, 16).map_err(|_| {
                HttpParseError::MalformedRequest(format!("invalid chunk size '{hex}'"))
            })?;
            if sz == 0 {
                loop {
                    let rem = max_header_bytes.saturating_sub(trailer_bytes);
                    if rem == 0 {
                        return Err(HttpParseError::HeadersTooLarge);
                    }
                    match read_bounded_line(reader, rem, || HttpParseError::HeadersTooLarge)? {
                        None => break,
                        Some(t) => {
                            trailer_bytes = trailer_bytes.saturating_add(t.len());
                            if t.trim_end_matches(['\r', '\n']).is_empty() {
                                break;
                            }
                        }
                    }
                }
                break;
            }
            let new_len = body
                .len()
                .checked_add(sz)
                .ok_or(HttpParseError::PayloadTooLarge)?;
            if new_len > max_body_bytes {
                return Err(HttpParseError::PayloadTooLarge);
            }
            let start = body.len();
            body.resize(new_len, 0);
            reader
                .read_exact(&mut body[start..])
                .map_err(|e| HttpParseError::Io(format!("read chunk: {e}")))?;
            let mut crlf = [0u8; 2];
            reader
                .read_exact(&mut crlf)
                .map_err(|e| HttpParseError::Io(format!("read chunk crlf: {e}")))?;
            if crlf != *b"\r\n" {
                return Err(HttpParseError::MalformedRequest(
                    "expected CRLF after chunk body".to_string(),
                ));
            }
        }
    } else if let Some(cl) = content_len {
        if cl > max_body_bytes {
            return Err(HttpParseError::PayloadTooLarge);
        }
        if cl > 0 {
            body.resize(cl, 0);
            reader
                .read_exact(&mut body)
                .map_err(|e| HttpParseError::Io(format!("read body: {e}")))?;
        }
    }

    Ok(Some(HttpRequest {
        method,
        path,
        headers,
        body,
        close_conn,
    }))
}

pub(super) fn write_response<W: Write>(
    w: &mut W,
    status: &str,
    content_type: &str,
    body: &[u8],
    close_conn: bool,
) -> bool {
    let conn = if close_conn { "close" } else { "keep-alive" };
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: {conn}\r\n\r\n",
        body.len()
    );
    if w.write_all(head.as_bytes()).is_err() {
        return false;
    }
    if w.write_all(body).is_err() {
        return false;
    }
    let _ = w.flush();
    !close_conn
}

pub(super) fn write_json_error<W: Write>(w: &mut W, status: &str, msg: &str, close: bool) -> bool {
    let body = format!("{{\"error\":{{\"message\":{}}}}}", json_escape(msg));
    write_response(w, status, "application/json", body.as_bytes(), close)
}

pub(super) fn begin_sse<W: Write>(w: &mut W) -> bool {
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    w.write_all(head.as_bytes()).is_ok() && w.flush().is_ok()
}

pub(super) fn send_sse_data<W: Write>(w: &mut W, json: &str) -> bool {
    let msg = format!("data: {json}\n\n");
    w.write_all(msg.as_bytes()).is_ok() && w.flush().is_ok()
}

pub(super) fn send_sse_event<W: Write>(w: &mut W, event: &str, json: &str) -> bool {
    let msg = format!("event: {event}\ndata: {json}\n\n");
    w.write_all(msg.as_bytes()).is_ok() && w.flush().is_ok()
}

pub(super) fn send_sse_comment<W: Write>(w: &mut W, comment: &str) -> bool {
    let msg = format!(": {comment}\n\n");
    w.write_all(msg.as_bytes()).is_ok() && w.flush().is_ok()
}

pub(super) fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub(super) fn extract_text_content(val: &JVal) -> String {
    match val {
        JVal::Str(s) => s.clone(),
        JVal::Arr(arr) => {
            let mut out = String::new();
            for item in arr {
                if let Some(t) = item.get("text").and_then(|v| v.as_str().ok()) {
                    out.push_str(t);
                } else if let Some(c) = item.get("content").and_then(|v| v.as_str().ok()) {
                    out.push_str(c);
                }
            }
            out
        }
        _ => String::new(),
    }
}

pub(super) fn parse_priority(root: &JVal, req: &HttpRequest) -> Priority {
    let hdr = req.header("x-priority").unwrap_or("");
    let body_p = root
        .get("priority")
        .or_else(|| root.get("x_priority"))
        .and_then(|v| v.as_str().ok())
        .unwrap_or("");
    if hdr.eq_ignore_ascii_case("batch") || body_p.eq_ignore_ascii_case("batch") {
        Priority::Batch
    } else {
        Priority::Interactive
    }
}

pub fn parse_effort_openai(root: &JVal) -> ReasoningEffort {
    if matches!(root.get("enable_thinking"), Some(JVal::Bool(false))) {
        return ReasoningEffort::NoThink;
    }
    if let Some(JVal::Obj(kw)) = root.get("chat_template_kwargs") {
        if let Some(JVal::Bool(false)) = kw.get("enable_thinking") {
            return ReasoningEffort::NoThink;
        }
    }
    let effort_str = root
        .get("reasoning_effort")
        .and_then(|v| v.as_str().ok())
        .or_else(|| {
            root.get("chat_template_kwargs")
                .and_then(|kw| kw.get("reasoning_effort"))
                .and_then(|v| v.as_str().ok())
        });
    if let Some(s) = effort_str {
        return match s.to_ascii_lowercase().as_str() {
            "max" | "xhigh" => ReasoningEffort::Max,
            "medium" => ReasoningEffort::Medium,
            "low" => ReasoningEffort::Low,
            "none" | "no_think" | "disabled" | "off" => ReasoningEffort::NoThink,
            _ => ReasoningEffort::High,
        };
    }
    ReasoningEffort::High
}

pub fn parse_openai_tools(root: &JVal) -> Vec<ToolSpec> {
    let mut out = Vec::new();
    let Some(JVal::Arr(arr)) = root.get("tools") else {
        return out;
    };
    for t in arr {
        let f = t.get("function").unwrap_or(t);
        let Some(name) = f.get("name").and_then(|v| v.as_str().ok()) else {
            continue;
        };
        let description = f
            .get("description")
            .and_then(|v| v.as_str().ok())
            .unwrap_or("")
            .to_string();
        let parameters_json = f
            .get("parameters")
            .map(jval_to_json)
            .unwrap_or_else(|| "{}".to_string());
        out.push(ToolSpec {
            name: name.to_string(),
            description,
            parameters_json,
        });
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingPenalties {
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
}

impl Default for SamplingPenalties {
    fn default() -> Self {
        Self {
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
        }
    }
}

fn parse_repetition_penalty(root: &JVal) -> Result<f32, String> {
    let Some(v) = root.get("repetition_penalty") else {
        return Ok(1.0);
    };
    if matches!(v, JVal::Null) {
        return Ok(1.0);
    }
    let raw = v
        .as_f64()
        .map_err(|_| "repetition_penalty: expected a number".to_string())?;
    if !raw.is_finite() || raw <= 0.0 {
        return Err("repetition_penalty: must be finite and > 0.0".to_string());
    }
    let val = raw as f32;
    if !val.is_finite() || val <= 0.0 {
        return Err("repetition_penalty: must be finite and > 0.0".to_string());
    }
    Ok(val)
}

fn parse_bounded_penalty(root: &JVal, key: &str) -> Result<f32, String> {
    let Some(v) = root.get(key) else {
        return Ok(0.0);
    };
    if matches!(v, JVal::Null) {
        return Ok(0.0);
    }
    let raw = v
        .as_f64()
        .map_err(|_| format!("{key}: expected a number"))?;
    if !raw.is_finite() || !(-2.0..=2.0).contains(&raw) {
        return Err(format!("{key}: must be finite and within -2.0..=2.0"));
    }
    let val = raw as f32;
    if !val.is_finite() || !(-2.0..=2.0).contains(&val) {
        return Err(format!("{key}: must be finite and within -2.0..=2.0"));
    }
    Ok(if val == 0.0 { 0.0 } else { val })
}

pub fn parse_sampling_penalties(root: &JVal) -> Result<SamplingPenalties, String> {
    Ok(SamplingPenalties {
        repetition_penalty: parse_repetition_penalty(root)?,
        presence_penalty: parse_bounded_penalty(root, "presence_penalty")?,
        frequency_penalty: parse_bounded_penalty(root, "frequency_penalty")?,
    })
}

fn parse_sampling_base(
    root: &JVal,
    stop_tokens: &[i32],
    penalties: SamplingPenalties,
) -> SamplingParams {
    let max_tokens = root
        .get("max_completion_tokens")
        .or_else(|| root.get("max_tokens"))
        .and_then(|v| v.as_i64().ok())
        .unwrap_or(2048)
        .clamp(1, MAX_COMPLETION_TOKENS as i64) as usize;
    let raw_temp = root
        .get("temperature")
        .and_then(|v| v.as_f64().ok())
        .unwrap_or(0.0) as f32;
    let temperature = if raw_temp.is_finite() {
        raw_temp.clamp(0.0, 100.0)
    } else {
        0.0
    };
    let raw_top_p = root
        .get("top_p")
        .and_then(|v| v.as_f64().ok())
        .unwrap_or(0.95) as f32;
    let top_p = if raw_top_p.is_finite() {
        raw_top_p.clamp(1e-6, 1.0)
    } else {
        0.95
    };
    let top_k = root
        .get("top_k")
        .and_then(|v| v.as_i64().ok())
        .unwrap_or(0)
        .clamp(0, 1_000_000) as usize;
    let seed = root
        .get("seed")
        .and_then(|v| v.as_u64().ok())
        .unwrap_or(0x9e37_79b9_7f4a_7c15);
    SamplingParams {
        temperature,
        top_p,
        top_k,
        max_tokens,
        seed,
        stop_tokens: stop_tokens.to_vec(),
        repetition_penalty: penalties.repetition_penalty,
        presence_penalty: penalties.presence_penalty,
        frequency_penalty: penalties.frequency_penalty,
        contrastive_beta: 0.0,
    }
}

pub fn parse_contrastive_beta(root: &JVal) -> Result<Option<f32>, String> {
    let Some(v) = root.get("contrastive_beta") else {
        return Ok(None);
    };
    if matches!(v, JVal::Null) {
        return Ok(None);
    }
    let raw = v
        .as_f64()
        .map_err(|_| "contrastive_beta: expected a finite number".to_string())?;
    if !raw.is_finite()
        || raw < (CONTRASTIVE_BETA_MIN as f64)
        || raw > (CONTRASTIVE_BETA_MAX as f64)
    {
        return Err(format!(
            "contrastive_beta: must be finite and within {CONTRASTIVE_BETA_MIN}..={CONTRASTIVE_BETA_MAX}"
        ));
    }
    let val = raw as f32;
    if !val.is_finite() || !(CONTRASTIVE_BETA_MIN..=CONTRASTIVE_BETA_MAX).contains(&val) {
        return Err(format!(
            "contrastive_beta: must be finite and within {CONTRASTIVE_BETA_MIN}..={CONTRASTIVE_BETA_MAX}"
        ));
    }
    Ok(Some(if val == 0.0 { 0.0 } else { val }))
}

pub fn parse_sampling_checked(root: &JVal, stop_tokens: &[i32]) -> Result<SamplingParams, String> {
    let penalties = parse_sampling_penalties(root)?;
    let contrastive_beta = parse_contrastive_beta(root)?.unwrap_or(0.0);
    let mut sp = parse_sampling_base(root, stop_tokens, penalties);
    sp.contrastive_beta = contrastive_beta;
    Ok(sp)
}

pub fn parse_sampling(root: &JVal, stop_tokens: &[i32]) -> SamplingParams {
    let penalties = parse_sampling_penalties(root).unwrap_or_default();
    let contrastive_beta = parse_contrastive_beta(root).ok().flatten().unwrap_or(0.0);
    let mut sp = parse_sampling_base(root, stop_tokens, penalties);
    sp.contrastive_beta = contrastive_beta;
    sp
}

pub fn parse_lora_scale(root: &JVal) -> Result<Option<f32>, String> {
    let Some(v) = root.get("lora_scale") else {
        return Ok(None);
    };
    if matches!(v, JVal::Null) {
        return Ok(None);
    }
    let raw = v
        .as_f64()
        .map_err(|_| "lora_scale: expected a finite number".to_string())?;
    if !raw.is_finite() || raw < (LORA_SCALE_MIN as f64) || raw > (LORA_SCALE_MAX as f64) {
        return Err(format!(
            "lora_scale: must be finite and within {LORA_SCALE_MIN}..={LORA_SCALE_MAX}"
        ));
    }
    let val = raw as f32;
    if !val.is_finite() || !(LORA_SCALE_MIN..=LORA_SCALE_MAX).contains(&val) {
        return Err(format!(
            "lora_scale: must be finite and within {LORA_SCALE_MIN}..={LORA_SCALE_MAX}"
        ));
    }
    Ok(Some(if val == 0.0 { 0.0 } else { val }))
}

pub fn parse_decensor_strength(root: &JVal) -> Result<Option<f32>, String> {
    let Some(v) = root.get("decensor_strength") else {
        return Ok(None);
    };
    if matches!(v, JVal::Null) {
        return Ok(None);
    }
    let raw = v
        .as_f64()
        .map_err(|_| "decensor_strength: expected a finite number".to_string())?;
    if !raw.is_finite()
        || raw < (DECENSOR_STRENGTH_MIN as f64)
        || raw > (DECENSOR_STRENGTH_MAX as f64)
    {
        return Err(format!(
            "decensor_strength: must be finite and within {DECENSOR_STRENGTH_MIN}..={DECENSOR_STRENGTH_MAX}"
        ));
    }
    let val = raw as f32;
    if !val.is_finite() || !(DECENSOR_STRENGTH_MIN..=DECENSOR_STRENGTH_MAX).contains(&val) {
        return Err(format!(
            "decensor_strength: must be finite and within {DECENSOR_STRENGTH_MIN}..={DECENSOR_STRENGTH_MAX}"
        ));
    }
    Ok(Some(if val == 0.0 { 0.0 } else { val }))
}

pub fn parse_engram_alpha(root: &JVal) -> Result<Option<f32>, String> {
    let Some(v) = root.get("engram_alpha") else {
        return Ok(None);
    };
    if matches!(v, JVal::Null) {
        return Ok(None);
    }
    let raw = v
        .as_f64()
        .map_err(|_| "engram_alpha: expected a finite number".to_string())?;
    if !raw.is_finite() || raw < (ENGRAM_ALPHA_MIN as f64) || raw > (ENGRAM_ALPHA_MAX as f64) {
        return Err(format!(
            "engram_alpha: must be finite and within {ENGRAM_ALPHA_MIN}..={ENGRAM_ALPHA_MAX}"
        ));
    }
    let val = raw as f32;
    if !val.is_finite() || !(ENGRAM_ALPHA_MIN..=ENGRAM_ALPHA_MAX).contains(&val) {
        return Err(format!(
            "engram_alpha: must be finite and within {ENGRAM_ALPHA_MIN}..={ENGRAM_ALPHA_MAX}"
        ));
    }
    Ok(Some(if val == 0.0 { 0.0 } else { val }))
}

pub fn parse_router_steer_strength(root: &JVal) -> Result<Option<f32>, String> {
    let Some(v) = root.get("router_steer_strength") else {
        return Ok(None);
    };
    if matches!(v, JVal::Null) {
        return Ok(None);
    }
    let raw = v
        .as_f64()
        .map_err(|_| "router_steer_strength: expected a finite number".to_string())?;
    if !raw.is_finite()
        || raw < (ROUTER_STEER_STRENGTH_MIN as f64)
        || raw > (ROUTER_STEER_STRENGTH_MAX as f64)
    {
        return Err(format!(
            "router_steer_strength: must be finite and within {ROUTER_STEER_STRENGTH_MIN}..={ROUTER_STEER_STRENGTH_MAX}"
        ));
    }
    let val = raw as f32;
    if !val.is_finite() || !(ROUTER_STEER_STRENGTH_MIN..=ROUTER_STEER_STRENGTH_MAX).contains(&val) {
        return Err(format!(
            "router_steer_strength: must be finite and within {ROUTER_STEER_STRENGTH_MIN}..={ROUTER_STEER_STRENGTH_MAX}"
        ));
    }
    Ok(Some(if val == 0.0 { 0.0 } else { val }))
}

fn parse_cassette_beta_value(v: &JVal, key: &str) -> Result<Option<f32>, String> {
    if matches!(v, JVal::Null) {
        return Ok(None);
    }
    let raw = v
        .as_f64()
        .map_err(|_| format!("{key}: expected a finite number"))?;
    if !raw.is_finite()
        || raw < (CASSETTE_BETA_MIN as f64)
        || raw > (CASSETTE_BETA_MAX as f64)
    {
        return Err(format!(
            "{key}: must be finite and within {CASSETTE_BETA_MIN}..={CASSETTE_BETA_MAX}"
        ));
    }
    let val = validate_cassette_beta(raw as f32).map_err(|e| format!("{key}: {e}"))?;
    Ok(Some(val))
}

fn parse_cassette_name_str(raw: &str, key: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("none")
    {
        return Ok("off".to_string());
    }
    validate_cassette_name(trimmed).map_err(|e| format!("{key}: {e}"))?;
    Ok(trimmed.to_string())
}

pub fn parse_cassette_request(root: &JVal) -> Result<Option<CassetteRequestSpec>, String> {
    let mut name: Option<String> = None;
    let mut beta: Option<f32> = None;
    if let Some(v) = root.get("cassette") {
        match v {
            JVal::Null => {}
            JVal::Str(s) => {
                name = Some(parse_cassette_name_str(s, "cassette")?);
            }
            JVal::Obj(obj) => {
                if let Some(nv) = obj.get("name") {
                    if !matches!(nv, JVal::Null) {
                        let s = nv
                            .as_str()
                            .map_err(|_| "cassette.name: expected a string".to_string())?;
                        name = Some(parse_cassette_name_str(s, "cassette.name")?);
                    }
                }
                if let Some(bv) = obj.get("beta") {
                    beta = parse_cassette_beta_value(bv, "cassette.beta")?;
                }
            }
            _ => return Err("cassette: expected a string, object, or null".to_string()),
        }
    }
    if let Some(bv) = root.get("cassette_beta") {
        if let Some(b) = parse_cassette_beta_value(bv, "cassette_beta")? {
            beta = Some(b);
        }
    }
    if name.is_none() && beta.is_none() {
        Ok(None)
    } else {
        Ok(Some(CassetteRequestSpec { name, beta }))
    }
}

fn parse_budget_int(val: &JVal, key: &str) -> Result<Option<usize>, String> {
    if matches!(val, JVal::Null) {
        return Ok(None);
    }
    let raw = val
        .as_i64()
        .map_err(|_| format!("{key}: expected an integer"))?;
    if raw < 0 || raw > MAX_COMPLETION_TOKENS as i64 {
        return Err(format!(
            "{key}: must be an integer within 0..={MAX_COMPLETION_TOKENS}"
        ));
    }
    Ok(Some(raw as usize))
}

pub fn parse_reasoning_budget_openai(root: &JVal) -> Result<Option<usize>, String> {
    if let Some(v) = root.get("reasoning_budget_tokens") {
        return parse_budget_int(v, "reasoning_budget_tokens");
    }
    if let Some(JVal::Obj(kw)) = root.get("chat_template_kwargs") {
        if let Some(v) = kw.get("reasoning_budget_tokens") {
            return parse_budget_int(v, "chat_template_kwargs.reasoning_budget_tokens");
        }
    }
    if let Some(JVal::Obj(thinking)) = root.get("thinking") {
        if let Some(v) = thinking.get("budget_tokens") {
            return parse_budget_int(v, "thinking.budget_tokens");
        }
    }
    Ok(None)
}

pub fn parse_anthropic_thinking_budget(root: &JVal) -> Result<Option<usize>, String> {
    if let Some(thinking) = root.get("thinking") {
        if matches!(thinking, JVal::Null) {
            return Ok(None);
        }
        let JVal::Obj(obj) = thinking else {
            return Err("thinking: expected an object".to_string());
        };
        if matches!(obj.get("type"), Some(JVal::Str(s)) if s == "disabled") {
            return Ok(None);
        }
        if let Some(v) = obj.get("budget_tokens") {
            return parse_budget_int(v, "thinking.budget_tokens");
        }
    }
    if let Some(v) = root.get("reasoning_budget_tokens") {
        return parse_budget_int(v, "reasoning_budget_tokens");
    }
    Ok(None)
}

pub fn format_tool_calls_json(calls: &[ToolCall], include_index: bool) -> String {
    let items: Vec<String> = calls
        .iter()
        .enumerate()
        .map(|(i, tc)| {
            if include_index {
                format!(
                    "{{\"index\":{i},\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
                    json_escape(&tc.id),
                    json_escape(&tc.name),
                    json_escape(&tc.arguments_json),
                )
            } else {
                format!(
                    "{{\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
                    json_escape(&tc.id),
                    json_escape(&tc.name),
                    json_escape(&tc.arguments_json),
                )
            }
        })
        .collect();
    format!("[{}]", items.join(","))
}

pub(super) fn count_reasoning_tokens(tok: &Hy4Tokenizer, token_ids: &[i32], started_in_think: bool) -> usize {
    if tok.dialect == crate::tokenizer::ChatDialect::Muse {
        let mut in_header = started_in_think;
        let mut in_self = false;
        let mut hdr = String::new();
        let mut count = 0usize;
        for &tid in token_ids {
            if tok.stop_tokens.contains(&tid) {
                continue;
            }
            if tid == crate::tokenizer::MUSE_START_TOKEN_ID
                || tid == crate::tokenizer::MUSE_EOM_TOKEN_ID
            {
                in_header = true;
                in_self = false;
                hdr.clear();
            } else if tid == crate::tokenizer::MUSE_MESSAGE_TOKEN_ID {
                let t = hdr.trim();
                let recipient = t.rfind("to=").map(|o| t[o + 3..].trim()).unwrap_or("user");
                in_self = recipient == "self";
                in_header = false;
                hdr.clear();
            } else if in_header {
                hdr.push_str(&tok.decode(&[tid], true));
            } else if in_self {
                count += 1;
            }
        }
        return count;
    }
    let mut in_think = started_in_think;
    let mut seen_close = false;
    let mut count = 0usize;
    for &tid in token_ids {
        if tok.stop_tokens.contains(&tid) {
            continue;
        }
        if in_think {
            if tok.think_close_id == Some(tid) {
                in_think = false;
                seen_close = true;
            } else if tok.think_open_id != Some(tid) {
                count += 1;
            }
        } else if tok.think_open_id == Some(tid) && !seen_close && count == 0 {
            in_think = true;
        }
    }
    count
}

pub(super) fn parse_openai_role(item: &JVal) -> Result<String, String> {
    let role = item
        .get("role")
        .and_then(|v| v.as_str().ok())
        .ok_or_else(|| "message missing string 'role'".to_string())?;
    match role {
        "system" | "developer" | "user" | "assistant" | "tool" => Ok(role.to_string()),
        other => Err(format!("unsupported chat message role '{other}'")),
    }
}

pub(super) fn parse_anthropic_role(item: &JVal) -> Result<String, String> {
    let role = item
        .get("role")
        .and_then(|v| v.as_str().ok())
        .ok_or_else(|| "message missing string 'role'".to_string())?;
    match role {
        "user" | "assistant" => Ok(role.to_string()),
        other => Err(format!("unsupported message role '{other}'")),
    }
}
