use std::io::{self, BufReader, Cursor, Read};
use ti_format::json::{parse_json, JVal};
use ti_sched::{FinishReason, MockModelRunner, SchedulerConfig, StepDelta, StepEvent};
use ti_server::http::{
    dispatch_request_to_writer, format_openai_timings_ms, handle_http_stream, read_http_request,
    read_http_request_with_limits, write_anthropic_sse_response, write_openai_sse_response,
    EngineHandle, HttpParseError, HttpRequest, ServerConfig,
};
use ti_server::telemetry::EngineKind;
use ti_server::tokenizer::{
    ChatDialect, Hy4Tokenizer, ToolSpec, DSV41_DSML_CALLS_CLOSE, DSV41_DSML_CALLS_OPEN,
    DSV41_THINK_CLOSE, DSV41_THINK_OPEN, GLM4_ARG_KEY_CLOSE_ID, GLM4_ARG_KEY_OPEN_ID,
    GLM4_ARG_VAL_CLOSE_ID, GLM4_ARG_VAL_OPEN_ID, GLM4_ENDOFTEXT_ID, GLM4_OBS_ID,
    GLM4_THINK_CLOSE_ID, GLM4_TOOL_CALL_CLOSE_ID, GLM4_TOOL_CALL_OPEN_ID, HY4_EOS_ID,
    HY4_THINK_CLOSE_ID,
    QWEN_THINK_CLOSE_ID, QWEN_TOOL_CALL_CLOSE, QWEN_TOOL_CALL_OPEN, TOK_ARG_KEY_CLOSE,
    TOK_ARG_KEY_OPEN, TOK_ARG_VAL_CLOSE, TOK_ARG_VAL_OPEN, TOK_TOOL_CALLS_CLOSE,
    TOK_TOOL_CALLS_OPEN, TOK_TOOL_CALL_CLOSE, TOK_TOOL_CALL_OPEN,
};
use crate::harness::{check_invariant, SimFailure, SimRng};
use super::tokenizer_tools::{build_byte_reply_tokens, build_qwen_byte_reply_tokens};
use super::SUITE;

struct ChunkedSliceReader<'a> {
    data: &'a [u8],
    pos: usize,
    rng: SimRng,
    fixed_chunk: Option<usize>,
}

impl<'a> Read for ChunkedSliceReader<'a> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos >= self.data.len() || buf.is_empty() {
            return Ok(0);
        }
        let rem = self.data.len() - self.pos;
        let max_take = match self.fixed_chunk {
            Some(c) => c,
            None => self.rng.range_usize(1, 13),
        };
        let n = rem.min(buf.len()).min(max_take);
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

pub(super) fn run_http_framing_chunk_split_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "http_framing_arbitrary_chunk_splits";
    let mut rng = SimRng::new(seed ^ 0x4770_0006);

    let body = format!(r#"{{"model":"hy4-flash","seed":{seed},"msg":"héllo 🚀"}}"#);
    let raw_cl = format!(
        "POST /v1/chat/completions?foo=bar HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{}",
        body.len(),
        body
    );

    let mut whole_r = BufReader::new(raw_cl.as_bytes());
    let ref_req = read_http_request(&mut whole_r)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "parse whole HTTP request", format!("{e:?}")))?
        .ok_or_else(|| SimFailure::new(SUITE, scenario, seed, 0, "expected Some(HttpRequest)", "None".to_string()))?;

    for (mode_idx, fixed) in [Some(1usize), Some(2), None].iter().copied().enumerate() {
        let mut r = BufReader::with_capacity(
            4,
            ChunkedSliceReader {
                data: raw_cl.as_bytes(),
                pos: 0,
                rng: rng.fork(mode_idx as u64),
                fixed_chunk: fixed,
            },
        );
        let got = read_http_request(&mut r)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, mode_idx as u64, "parse chunked HTTP request", format!("{e:?}")))?
            .ok_or_else(|| SimFailure::new(SUITE, scenario, seed, mode_idx as u64, "expected Some", "None".to_string()))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            mode_idx as u64,
            got.method == ref_req.method
                && got.path == ref_req.path
                && got.body == ref_req.body
                && got.close_conn == ref_req.close_conn
                && got.headers == ref_req.headers,
            "HTTP/1.1 parse is invariant across 1-byte, 2-byte, and random chunk splits",
            || format!("mode={mode_idx} got_path={} got_body_len={}", got.path, got.body.len()),
        )?;
    }

    let c1 = &body.as_bytes()[..body.len() / 2];
    let c2 = &body.as_bytes()[body.len() / 2..];
    let mut raw_te = Vec::new();
    raw_te.extend_from_slice(
        b"POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
    );
    raw_te.extend_from_slice(format!("{:x}\r\n", c1.len()).as_bytes());
    raw_te.extend_from_slice(c1);
    raw_te.extend_from_slice(b"\r\n");
    raw_te.extend_from_slice(format!("{:x}\r\n", c2.len()).as_bytes());
    raw_te.extend_from_slice(c2);
    raw_te.extend_from_slice(b"\r\n0\r\n\r\n");

    let mut r_te = BufReader::with_capacity(
        3,
        ChunkedSliceReader {
            data: &raw_te,
            pos: 0,
            rng: rng.fork(99),
            fixed_chunk: Some(1),
        },
    );
    let te_req = read_http_request(&mut r_te)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "parse TE chunked 1-byte", format!("{e:?}")))?
        .ok_or_else(|| SimFailure::new(SUITE, scenario, seed, 5, "expected Some TE", "None".to_string()))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        te_req.path == "/v1/messages" && te_req.body == body.as_bytes() && te_req.close_conn,
        "Transfer-Encoding: chunked under 1-byte splits matches exact body",
        || format!("got_len={} exp_len={}", te_req.body.len(), body.len()),
    )?;

    let mut r_hdr_big = BufReader::new(raw_cl.as_bytes());
    let hdr_err = read_http_request_with_limits(&mut r_hdr_big, 32, 4096);
    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        hdr_err == Err(HttpParseError::HeadersTooLarge),
        "oversized HTTP headers cleanly fail with HeadersTooLarge (431)",
        || format!("hdr_err={hdr_err:?}"),
    )?;

    let mut r_body_big = BufReader::new(raw_cl.as_bytes());
    let body_err = read_http_request_with_limits(&mut r_body_big, 4096, 8);
    check_invariant(
        SUITE,
        scenario,
        seed,
        7,
        body_err == Err(HttpParseError::PayloadTooLarge),
        "oversized HTTP body cleanly fails with PayloadTooLarge (413)",
        || format!("body_err={body_err:?}"),
    )?;

    for step in 0..16u64 {
        let mut fuzz_bytes = vec![0u8; rng.range_usize(0, 128)];
        rng.fill_bytes(&mut fuzz_bytes);
        let mut r_fuzz = BufReader::new(ChunkedSliceReader {
            data: &fuzz_bytes,
            pos: 0,
            rng: rng.fork(1000 + step),
            fixed_chunk: None,
        });
        let _ = read_http_request(&mut r_fuzz);
    }

    Ok(20)
}

pub(super) fn validate_prometheus_roofline_body(
    scenario: &'static str,
    seed: u64,
    tick: u64,
    body: &str,
    engine_kind: EngineKind,
    exp_cap: usize,
    exp_rej: u64,
    exp_depth: Option<usize>,
) -> Result<u64, SimFailure> {
    let eng = engine_kind.as_str();
    let mut required: Vec<String> = vec![
        format!("tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"gpu_trunk\"}} "),
        format!("tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"cpu_moe\"}} "),
        format!("tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"pcie_dma\"}} "),
        format!("tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"kv_attn\"}} "),
        format!("tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"engram\"}} "),
        format!("tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"other\"}} "),
        format!("tiberius_infer_vcache_hit_ratio{{engine=\"{eng}\"}} "),
        format!("tiberius_infer_roofline_util_ratio{{engine=\"{eng}\",resource=\"gddr6\"}} "),
        format!("tiberius_infer_roofline_util_ratio{{engine=\"{eng}\",resource=\"ddr4\"}} "),
        format!("tiberius_infer_roofline_util_ratio{{engine=\"{eng}\",resource=\"pcie\"}} "),
        format!("tiberius_infer_roofline_util_ratio{{engine=\"{eng}\",resource=\"optane_dax\"}} "),
        format!("tiberius_infer_bytes_moved_total{{engine=\"{eng}\",resource=\"gddr6\"}} "),
        format!("tiberius_infer_bytes_moved_total{{engine=\"{eng}\",resource=\"ddr4\"}} "),
        format!("tiberius_infer_bytes_moved_total{{engine=\"{eng}\",resource=\"pcie\"}} "),
        format!("tiberius_infer_bytes_moved_total{{engine=\"{eng}\",resource=\"optane_dax\"}} "),
        "tiberius_infer_actor_queue_depth ".to_string(),
        format!("tiberius_infer_actor_queue_capacity {exp_cap}"),
        format!("tiberius_infer_actor_rejected_total {exp_rej}"),
    ];
    match engine_kind {
        EngineKind::Hy4 => {
            required.push(format!(
                "tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"dfly2\"}} "
            ));
        }
        EngineKind::Dsv41
        | EngineKind::Qwen4
        | EngineKind::Glm53
        | EngineKind::NemoChonk => {
            required.push(format!(
                "tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"spec_draft\"}} "
            ));
            required.push(format!(
                "tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"spec_verify\"}} "
            ));
            required.push(format!(
                "tiberius_infer_r4_hit_ratio{{engine=\"{eng}\"}} "
            ));
            required.push(format!(
                "tiberius_infer_r4_events_total{{engine=\"{eng}\",kind=\"hit\"}} "
            ));
            required.push(format!(
                "tiberius_infer_r4_events_total{{engine=\"{eng}\",kind=\"miss\"}} "
            ));
            required.push(format!(
                "tiberius_infer_r4_events_total{{engine=\"{eng}\",kind=\"cold_bypass\"}} "
            ));
            required.push(format!(
                "tiberius_infer_r4_events_total{{engine=\"{eng}\",kind=\"eviction\"}} "
            ));
        }
        EngineKind::Muse | EngineKind::Inkling2 => {
            required.push(format!(
                "tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"spec_draft\"}} "
            ));
            required.push(format!(
                "tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"spec_verify\"}} "
            ));
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                !body.contains("tiberius_infer_r4_hit_ratio"),
                "non-R4 engines (Muse/Inkling2) omit r4_hit_ratio series",
                || format!("engine={eng} body={body}"),
            )?;
        }
        EngineKind::Mock => {}
    }
    if let Some(d) = exp_depth {
        required.push(format!("tiberius_infer_actor_queue_depth {d}"));
    }

    for needle in &required {
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            body.contains(needle.as_str()),
            "Prometheus /metrics contains required Phase-2 roofline series",
            || format!("missing={needle} body={body}"),
        )?;
    }

    let mut parsed_samples = 0u64;
    for raw_line in body.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let val_str = line.split_whitespace().last().unwrap_or("");
        let parsed = val_str.parse::<f64>();
        let ok = matches!(parsed, Ok(v) if v.is_finite() && v >= 0.0)
            && !val_str.eq_ignore_ascii_case("nan")
            && !val_str.eq_ignore_ascii_case("inf")
            && !val_str.eq_ignore_ascii_case("+inf")
            && !val_str.eq_ignore_ascii_case("-inf");
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            ok,
            "every Prometheus sample value is finite non-negative with zero NaN/Inf",
            || format!("bad line={line}"),
        )?;
        parsed_samples += 1;
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        parsed_samples >= 16,
        "Prometheus /metrics emits full roofline sample set",
        || format!("parsed_samples={parsed_samples}"),
    )?;

    Ok(2)
}

pub(super) struct OpenAiSseSummary {
    pub(super) reasoning: String,
    pub(super) content: String,
    pub(super) non_init_content_chunks: usize,
    pub(super) tool_names: Vec<String>,
    pub(super) tool_args: Vec<String>,
    pub(super) finish_reason: String,
    pub(super) done_seen: bool,
}

pub(super) struct AnthropicSseSummary {
    pub(super) thinking: String,
    pub(super) text: String,
    pub(super) text_blocks_opened: usize,
    pub(super) tool_names: Vec<String>,
    pub(super) tool_json: String,
    pub(super) stop_reason: String,
    pub(super) stop_seen: bool,
}

pub(super) fn parse_openai_sse_summary(
    raw_http: &str,
    scenario: &'static str,
    seed: u64,
    step: u64,
) -> Result<OpenAiSseSummary, SimFailure> {
    let body = raw_http.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
    let mut sum = OpenAiSseSummary {
        reasoning: String::new(),
        content: String::new(),
        non_init_content_chunks: 0,
        tool_names: Vec::new(),
        tool_args: Vec::new(),
        finish_reason: String::new(),
        done_seen: false,
    };
    for line in body.lines() {
        let Some(payload) = line.strip_prefix("data: ") else {
            continue;
        };
        if payload == "[DONE]" {
            sum.done_seen = true;
            continue;
        }
        let val = parse_json(payload.as_bytes(), true).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, step, "parse OpenAI SSE JSON", e)
        })?;
        let Some(choices) = val.get("choices").and_then(|v| v.as_arr().ok()) else {
            continue;
        };
        let Some(ch) = choices.first() else {
            continue;
        };
        if let Some(fr) = ch.get("finish_reason").and_then(|v| v.as_str().ok()) {
            sum.finish_reason = fr.to_string();
        }
        if let Some(delta) = ch.get("delta") {
            let is_init = delta.get("role").is_some();
            if let Some(rc) = delta.get("reasoning_content").and_then(|v| v.as_str().ok()) {
                sum.reasoning.push_str(rc);
            }
            if let Some(c) = delta.get("content").and_then(|v| v.as_str().ok()) {
                if !is_init {
                    sum.non_init_content_chunks += 1;
                }
                sum.content.push_str(c);
            }
            if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_arr().ok()) {
                for tc in tcs {
                    let f = tc.get("function").unwrap_or(tc);
                    if let Some(name) = f.get("name").and_then(|v| v.as_str().ok()) {
                        sum.tool_names.push(name.to_string());
                    }
                    if let Some(args) = f.get("arguments").and_then(|v| v.as_str().ok()) {
                        sum.tool_args.push(args.to_string());
                    }
                }
            }
        }
    }
    Ok(sum)
}

pub(super) fn parse_anthropic_sse_summary(
    raw_http: &str,
    scenario: &'static str,
    seed: u64,
    step: u64,
) -> Result<AnthropicSseSummary, SimFailure> {
    let body = raw_http.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
    let mut sum = AnthropicSseSummary {
        thinking: String::new(),
        text: String::new(),
        text_blocks_opened: 0,
        tool_names: Vec::new(),
        tool_json: String::new(),
        stop_reason: String::new(),
        stop_seen: false,
    };
    for line in body.lines() {
        let Some(payload) = line.strip_prefix("data: ") else {
            continue;
        };
        let val = parse_json(payload.as_bytes(), true).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, step, "parse Anthropic SSE JSON", e)
        })?;
        let ev_type = val.get("type").and_then(|v| v.as_str().ok()).unwrap_or("");
        match ev_type {
            "content_block_start" => {
                if let Some(cb) = val.get("content_block") {
                    match cb.get("type").and_then(|v| v.as_str().ok()).unwrap_or("") {
                        "text" => sum.text_blocks_opened += 1,
                        "tool_use" => {
                            if let Some(name) = cb.get("name").and_then(|v| v.as_str().ok()) {
                                sum.tool_names.push(name.to_string());
                            }
                        }
                        _ => {}
                    }
                }
            }
            "content_block_delta" => {
                if let Some(delta) = val.get("delta") {
                    match delta.get("type").and_then(|v| v.as_str().ok()).unwrap_or("") {
                        "thinking_delta" => {
                            if let Some(t) = delta.get("thinking").and_then(|v| v.as_str().ok()) {
                                sum.thinking.push_str(t);
                            }
                        }
                        "text_delta" => {
                            if let Some(t) = delta.get("text").and_then(|v| v.as_str().ok()) {
                                sum.text.push_str(t);
                            }
                        }
                        "input_json_delta" => {
                            if let Some(j) = delta.get("partial_json").and_then(|v| v.as_str().ok())
                            {
                                sum.tool_json.push_str(j);
                            }
                        }
                        _ => {}
                    }
                }
            }
            "message_delta" => {
                if let Some(sr) = val
                    .get("delta")
                    .and_then(|d| d.get("stop_reason"))
                    .and_then(|v| v.as_str().ok())
                {
                    sum.stop_reason = sr.to_string();
                }
            }
            "message_stop" => sum.stop_seen = true,
            _ => {}
        }
    }
    Ok(sum)
}

pub(super) fn check_openai_timings_obj(
    timings: &ti_format::json::JVal,
    expected_prompt_total: i64,
    expected_completion: i64,
) -> bool {
    let Ok(cache_n) = timings.req("cache_n").and_then(|v| v.as_i64()) else {
        return false;
    };
    let Ok(prompt_n) = timings.req("prompt_n").and_then(|v| v.as_i64()) else {
        return false;
    };
    let Ok(predicted_n) = timings.req("predicted_n").and_then(|v| v.as_i64()) else {
        return false;
    };
    let floats_ok = [
        "prompt_ms",
        "prompt_per_token_ms",
        "prompt_per_second",
        "predicted_ms",
        "predicted_per_token_ms",
        "predicted_per_second",
    ]
    .iter()
    .all(|k| {
        timings
            .req(k)
            .and_then(|v| v.as_f64())
            .is_ok_and(|f| f.is_finite() && f >= 0.0)
    });
    cache_n >= 0
        && prompt_n >= 0
        && cache_n + prompt_n == expected_prompt_total
        && predicted_n == expected_completion
        && floats_ok
}

fn fnv1a_mix(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn make_step_deltas(
    req_id: u64,
    prompt_tokens: usize,
    cached_tokens: usize,
    token_ids: &[i32],
    reason: FinishReason,
) -> Vec<StepDelta> {
    if token_ids.is_empty() {
        return vec![StepDelta {
            req_id,
            event: StepEvent::Finished {
                token_id: None,
                reason,
            },
            prompt_tokens,
            cached_tokens,
            completion_tokens: 0,
        }];
    }
    let mut out = Vec::with_capacity(token_ids.len());
    for (idx, &tid) in token_ids.iter().enumerate() {
        let is_last = idx + 1 == token_ids.len();
        out.push(StepDelta {
            req_id,
            event: if is_last {
                StepEvent::Finished {
                    token_id: Some(tid),
                    reason,
                }
            } else {
                StepEvent::Token(tid)
            },
            prompt_tokens,
            cached_tokens,
            completion_tokens: idx + 1,
        });
    }
    out
}

pub(super) fn run_http_in_memory_dst(seed: u64, run_dispatch: bool) -> Result<(u64, u64), SimFailure> {
    let scenario = "http_sse_in_memory_deterministic_dst";
    let mut rng = SimRng::new(seed ^ 0x4770_4E45);
    let mut trace_hash = seed ^ 0xCBF2_9CE4_8422_2325;
    let mut checks = 0u64;

    let timing_cases: [(usize, usize, usize, f64, f64); 5] = [
        (128, 32, 16, 42.5 + (seed % 17) as f64, 160.25),
        (64, 999, 1, 0.0, 12.5),
        (0, 0, 0, f64::NAN, f64::INFINITY),
        (32, 0, 4, -5.0, f64::NEG_INFINITY),
        (
            rng.range_usize(1, 512),
            rng.range_usize(0, 256),
            rng.range_usize(0, 64),
            rng.next_f64() * 500.0,
            rng.next_f64() * 900.0,
        ),
    ];
    for (ci, &(pt, ct, comp, pms, pred_ms)) in timing_cases.iter().enumerate() {
        let raw_t = format_openai_timings_ms(pt, ct, comp, pms, pred_ms);
        let parsed_t = parse_json(raw_t.as_bytes(), true).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, ci as u64, "parse timings json", e)
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            ci as u64,
            check_openai_timings_obj(&parsed_t, pt as i64, comp as i64),
            "format_openai_timings_ms emits valid finite JSON for normal and edge inputs",
            || format!("raw={raw_t}"),
        )?;
        trace_hash = fnv1a_mix(trace_hash, raw_t.as_bytes());
    }
    checks += 1;

    let pipelined_raw = concat!(
        "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n",
        "POST /v1/chat/completions HTTP/1.0\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
    );
    let mut pipe_r = BufReader::new(Cursor::new(pipelined_raw.as_bytes().to_vec()));
    let r_first = read_http_request_with_limits(&mut pipe_r, 4096, 4096)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "pipeline req 1", format!("{e:?}")))?;
    let r_second = read_http_request_with_limits(&mut pipe_r, 4096, 4096)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "pipeline req 2", format!("{e:?}")))?;
    let r_eof = read_http_request_with_limits(&mut pipe_r, 4096, 4096)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "pipeline eof", format!("{e:?}")))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        10,
        r_first
            .as_ref()
            .is_some_and(|r| r.method == "GET" && r.path == "/health" && !r.close_conn)
            && r_second.as_ref().is_some_and(|r| {
                r.method == "POST"
                    && r.path == "/v1/chat/completions"
                    && r.body == b"{}"
                    && r.close_conn
            })
            && r_eof.is_none(),
        "read_http_request_with_limits parses pipelined HTTP/1.1 keep-alive + HTTP/1.0 close over Cursor",
        || format!("r1={r_first:?} r2={r_second:?} eof={r_eof:?}"),
    )?;

    let bad_http_cases = [
        "GET /health HTTP/2.0\r\nHost: localhost\r\n\r\n",
        "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 4\r\n\r\n{}",
        "GET /health HTTP/1.1\r\nMissingColonHeader\r\n\r\n",
        "123 /health HTTP/1.1\r\nHost: localhost\r\n\r\n",
    ];
    for (bi, raw_bad) in bad_http_cases.iter().enumerate() {
        let mut br = BufReader::new(Cursor::new(raw_bad.as_bytes().to_vec()));
        let err = read_http_request_with_limits(&mut br, 4096, 4096);
        check_invariant(
            SUITE,
            scenario,
            seed,
            11 + bi as u64,
            matches!(err, Err(HttpParseError::MalformedRequest(_))),
            "malformed HTTP request cleanly yields MalformedRequest",
            || format!("case={bi} res={err:?}"),
        )?;
    }
    checks += 2;

    let created = 1_700_000_000u64 + (seed % 100_000);
    let tools = vec![
        ToolSpec {
            name: "read_file".to_string(),
            description: "Read file".to_string(),
            parameters_json: r#"{"type":"object","properties":{"path":{"type":"string"}}}"#.to_string(),
        },
        ToolSpec {
            name: "run_shell".to_string(),
            description: "Run shell".to_string(),
            parameters_json: r#"{"type":"object","properties":{"cmd":{"type":"string"}}}"#.to_string(),
        },
    ];

    let tok_hy4 = Hy4Tokenizer::mock_tokenizer();
    let hy4_tool_block = format!(
        "{TOK_TOOL_CALLS_OPEN}{TOK_TOOL_CALL_OPEN}read_file{TOK_ARG_KEY_OPEN}path{TOK_ARG_KEY_CLOSE}{TOK_ARG_VAL_OPEN}/tmp/a{TOK_ARG_VAL_CLOSE}{TOK_TOOL_CALL_CLOSE}{TOK_TOOL_CALLS_CLOSE}"
    );
    let hy4_think = format!("plan_{}", seed & 0xFFFF);
    let hy4_prose = "Check a < 5 and <table>.";
    let hy4_reply = build_byte_reply_tokens(&hy4_think, &format!("{hy4_prose}{hy4_tool_block}"));
    let hy4_deltas = make_step_deltas(101, 24, 8, &hy4_reply, FinishReason::Stop);

    let mut oai_hy4_a = Vec::new();
    let mut oai_hy4_b = Vec::new();
    let ok_oai_a = write_openai_sse_response(
        &mut oai_hy4_a,
        &tok_hy4,
        "hy4-mem",
        "chatcmpl-mem-hy4",
        created,
        24,
        true,
        false,
        &tools,
        &hy4_deltas,
        14.25,
        88.50,
    );
    let ok_oai_b = write_openai_sse_response(
        &mut oai_hy4_b,
        &tok_hy4,
        "hy4-mem",
        "chatcmpl-mem-hy4",
        created,
        24,
        true,
        false,
        &tools,
        &hy4_deltas,
        14.25,
        88.50,
    );
    let oai_hy4_str = String::from_utf8(oai_hy4_a.clone()).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 20, "utf8 oai hy4 sse", e.to_string())
    })?;
    let oai_hy4_sum = parse_openai_sse_summary(&oai_hy4_str, scenario, seed, 20)?;

    let mut anth_hy4_a = Vec::new();
    let mut anth_hy4_b = Vec::new();
    let ok_anth_a = write_anthropic_sse_response(
        &mut anth_hy4_a,
        &tok_hy4,
        "hy4-mem",
        "msg-mem-hy4",
        24,
        true,
        &tools,
        &hy4_deltas,
    );
    let ok_anth_b = write_anthropic_sse_response(
        &mut anth_hy4_b,
        &tok_hy4,
        "hy4-mem",
        "msg-mem-hy4",
        24,
        true,
        &tools,
        &hy4_deltas,
    );
    let anth_hy4_str = String::from_utf8(anth_hy4_a.clone()).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 20, "utf8 anth hy4 sse", e.to_string())
    })?;
    let anth_hy4_sum = parse_anthropic_sse_summary(&anth_hy4_str, scenario, seed, 20)?;

    check_invariant(
        SUITE,
        scenario,
        seed,
        20,
        ok_oai_a
            && ok_oai_b
            && oai_hy4_a == oai_hy4_b
            && oai_hy4_sum.done_seen
            && oai_hy4_sum.reasoning == hy4_think
            && oai_hy4_sum.content == hy4_prose
            && oai_hy4_sum.tool_names == vec!["read_file".to_string()]
            && oai_hy4_sum.tool_args.first().is_some_and(|a| a.contains("/tmp/a"))
            && oai_hy4_sum.finish_reason == "tool_calls"
            && ok_anth_a
            && ok_anth_b
            && anth_hy4_a == anth_hy4_b
            && anth_hy4_sum.stop_seen
            && anth_hy4_sum.thinking == hy4_think
            && anth_hy4_sum.text == hy4_prose
            && anth_hy4_sum.tool_names == vec!["read_file".to_string()]
            && anth_hy4_sum.tool_json.contains("/tmp/a")
            && anth_hy4_sum.stop_reason == "tool_use",
        "Hy4 in-memory OpenAI & Anthropic SSE writers emit bit-identical, leak-free think+prose+tool streams",
        || {
            format!(
                "oai=(rc={:?},c={:?},tools={:?},fr={}) anth=(th={:?},txt={:?},tools={:?},sr={})",
                oai_hy4_sum.reasoning,
                oai_hy4_sum.content,
                oai_hy4_sum.tool_names,
                oai_hy4_sum.finish_reason,
                anth_hy4_sum.thinking,
                anth_hy4_sum.text,
                anth_hy4_sum.tool_names,
                anth_hy4_sum.stop_reason
            )
        },
    )?;
    trace_hash = fnv1a_mix(trace_hash, &oai_hy4_a);
    trace_hash = fnv1a_mix(trace_hash, &anth_hy4_a);
    checks += 2;

    let mut tok_dsv = Hy4Tokenizer::mock_tokenizer();
    tok_dsv.dialect = ChatDialect::DeepSeekV41;
    tok_dsv.think_open_str = DSV41_THINK_OPEN;
    tok_dsv.think_close_str = DSV41_THINK_CLOSE;
    let dsv_tool_block = format!(
        "{DSV41_DSML_CALLS_OPEN}\n<｜DSML｜ invoke name=\"run_shell\">\n<｜DSML｜ parameter name=\"cmd\" string=\"true\">ls</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n{DSV41_DSML_CALLS_CLOSE}"
    );
    let dsv_think = "dsml_think";
    let dsv_reply = build_byte_reply_tokens(dsv_think, &format!("\n\n{dsv_tool_block}"));
    let dsv_deltas = make_step_deltas(102, 40, 12, &dsv_reply, FinishReason::Stop);

    let mut oai_dsv = Vec::new();
    let ok_oai_dsv = write_openai_sse_response(
        &mut oai_dsv,
        &tok_dsv,
        "dsv41-mem",
        "chatcmpl-mem-dsv",
        created,
        40,
        true,
        true,
        &tools,
        &dsv_deltas,
        25.0,
        120.0,
    );
    let oai_dsv_str = String::from_utf8(oai_dsv.clone()).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 21, "utf8 oai dsv sse", e.to_string())
    })?;
    let oai_dsv_sum = parse_openai_sse_summary(&oai_dsv_str, scenario, seed, 21)?;
    let dsv_chunks: Vec<&str> = oai_dsv_str
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|&p| p != "[DONE]")
        .collect();
    let last_usage_chunk = dsv_chunks
        .last()
        .and_then(|p| parse_json(p.as_bytes(), true).ok());
    let penult_finish_chunk = if dsv_chunks.len() >= 2 {
        parse_json(dsv_chunks[dsv_chunks.len() - 2].as_bytes(), true).ok()
    } else {
        None
    };
    let iu_ok = penult_finish_chunk
        .as_ref()
        .and_then(|c| c.get("usage"))
        .is_some_and(|u| matches!(u, JVal::Null))
        && last_usage_chunk
            .as_ref()
            .and_then(|c| c.get("choices"))
            .and_then(|v| v.as_arr().ok())
            .is_some_and(|a| a.is_empty())
        && last_usage_chunk
            .as_ref()
            .and_then(|c| c.get("usage"))
            .and_then(|u| u.get("prompt_tokens_details"))
            .and_then(|d| d.get("cached_tokens"))
            .and_then(|v| v.as_i64().ok())
            == Some(12)
        && last_usage_chunk
            .as_ref()
            .and_then(|c| c.get("usage"))
            .and_then(|u| u.get("completion_tokens_details"))
            .and_then(|d| d.get("reasoning_tokens"))
            .and_then(|v| v.as_i64().ok())
            == Some(dsv_think.len() as i64);

    let mut anth_dsv = Vec::new();
    let ok_anth_dsv = write_anthropic_sse_response(
        &mut anth_dsv,
        &tok_dsv,
        "dsv41-mem",
        "msg-mem-dsv",
        40,
        true,
        &tools,
        &dsv_deltas,
    );
    let anth_dsv_str = String::from_utf8(anth_dsv.clone()).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 21, "utf8 anth dsv sse", e.to_string())
    })?;
    let anth_dsv_sum = parse_anthropic_sse_summary(&anth_dsv_str, scenario, seed, 21)?;

    check_invariant(
        SUITE,
        scenario,
        seed,
        21,
        ok_oai_dsv
            && oai_dsv_sum.done_seen
            && oai_dsv_sum.reasoning == dsv_think
            && oai_dsv_sum.content.is_empty()
            && oai_dsv_sum.non_init_content_chunks == 0
            && oai_dsv_sum.tool_names == vec!["run_shell".to_string()]
            && oai_dsv_sum.finish_reason == "tool_calls"
            && iu_ok
            && ok_anth_dsv
            && anth_dsv_sum.stop_seen
            && anth_dsv_sum.thinking == dsv_think
            && anth_dsv_sum.text.is_empty()
            && anth_dsv_sum.text_blocks_opened == 0
            && anth_dsv_sum.tool_names == vec!["run_shell".to_string()]
            && anth_dsv_sum.stop_reason == "tool_use",
        "DSv41 in-memory SSE enforces include_usage split, reasoning_tokens/cached_tokens, and 0 empty text blocks",
        || format!("iu_ok={iu_ok} oai_tools={:?} anth_tb={}", oai_dsv_sum.tool_names, anth_dsv_sum.text_blocks_opened),
    )?;
    trace_hash = fnv1a_mix(trace_hash, &oai_dsv);
    trace_hash = fnv1a_mix(trace_hash, &anth_dsv);
    checks += 2;

    let tok_q35 = Hy4Tokenizer::mock_qwen_tokenizer(ChatDialect::Qwen35);
    let utf8_literal = "héllo 🚀 <tool_call><function=bad></function></tool_call>";
    let mut q_lit_reply: Vec<i32> = b"ok".iter().map(|&b| b as i32).collect();
    q_lit_reply.push(QWEN_THINK_CLOSE_ID);
    q_lit_reply.extend(utf8_literal.as_bytes().iter().map(|&b| b as i32));
    let q_lit_deltas = make_step_deltas(103, 32, 16, &q_lit_reply, FinishReason::Length);

    let mut oai_qlit = Vec::new();
    let ok_oai_qlit = write_openai_sse_response(
        &mut oai_qlit,
        &tok_q35,
        "qfn-mem",
        "chatcmpl-mem-qlit",
        created,
        32,
        true,
        false,
        &tools,
        &q_lit_deltas,
        10.0,
        30.0,
    );
    let oai_qlit_str = String::from_utf8(oai_qlit.clone()).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 22, "utf8 oai qlit", e.to_string())
    })?;
    let oai_qlit_sum = parse_openai_sse_summary(&oai_qlit_str, scenario, seed, 22)?;

    let mut anth_qlit = Vec::new();
    let ok_anth_qlit = write_anthropic_sse_response(
        &mut anth_qlit,
        &tok_q35,
        "qfn-mem",
        "msg-mem-qlit",
        32,
        true,
        &tools,
        &q_lit_deltas,
    );
    let anth_qlit_str = String::from_utf8(anth_qlit.clone()).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 22, "utf8 anth qlit", e.to_string())
    })?;
    let anth_qlit_sum = parse_anthropic_sse_summary(&anth_qlit_str, scenario, seed, 22)?;

    let qwen_tool_block = format!(
        "{QWEN_TOOL_CALL_OPEN}\n<function=read_file>\n<parameter=path>\n/tmp/q\n</parameter>\n</function>\n{QWEN_TOOL_CALL_CLOSE}"
    );
    let q_tool_reply = build_qwen_byte_reply_tokens("qthink", &format!("\n\n{qwen_tool_block}"));
    let q_tool_deltas = make_step_deltas(104, 32, 0, &q_tool_reply, FinishReason::Stop);
    let mut oai_qtool = Vec::new();
    let mut anth_qtool = Vec::new();
    let ok_oai_qt = write_openai_sse_response(
        &mut oai_qtool,
        &tok_q35,
        "qfn-mem",
        "chatcmpl-mem-qt",
        created,
        32,
        true,
        false,
        &tools,
        &q_tool_deltas,
        10.0,
        20.0,
    );
    let ok_anth_qt = write_anthropic_sse_response(
        &mut anth_qtool,
        &tok_q35,
        "qfn-mem",
        "msg-mem-qt",
        32,
        true,
        &tools,
        &q_tool_deltas,
    );
    let oai_qt_sum = parse_openai_sse_summary(
        &String::from_utf8(oai_qtool.clone()).unwrap_or_default(),
        scenario,
        seed,
        23,
    )?;
    let anth_qt_sum = parse_anthropic_sse_summary(
        &String::from_utf8(anth_qtool.clone()).unwrap_or_default(),
        scenario,
        seed,
        23,
    )?;

    check_invariant(
        SUITE,
        scenario,
        seed,
        22,
        ok_oai_qlit
            && oai_qlit_sum.done_seen
            && oai_qlit_sum.reasoning == "ok"
            && oai_qlit_sum.content == utf8_literal
            && oai_qlit_sum.tool_names.is_empty()
            && oai_qlit_sum.finish_reason == "length"
            && ok_anth_qlit
            && anth_qlit_sum.stop_seen
            && anth_qlit_sum.thinking == "ok"
            && anth_qlit_sum.text == utf8_literal
            && anth_qlit_sum.tool_names.is_empty()
            && anth_qlit_sum.stop_reason == "max_tokens"
            && ok_oai_qt
            && oai_qt_sum.done_seen
            && oai_qt_sum.content.is_empty()
            && oai_qt_sum.tool_names == vec!["read_file".to_string()]
            && oai_qt_sum.finish_reason == "tool_calls"
            && ok_anth_qt
            && anth_qt_sum.stop_seen
            && anth_qt_sum.text.is_empty()
            && anth_qt_sum.text_blocks_opened == 0
            && anth_qt_sum.tool_names == vec!["read_file".to_string()]
            && anth_qt_sum.stop_reason == "tool_use",
        "Qwen35 in-memory SSE handles 1-byte UTF-8 splits, literal <tool_call> fence with FinishReason::Length, and token-ID tool calls",
        || {
            format!(
                "qlit=({:?},{}) qt=({:?},{:?})",
                oai_qlit_sum.content, oai_qlit_sum.finish_reason, oai_qt_sum.tool_names, anth_qt_sum.tool_names
            )
        },
    )?;
    trace_hash = fnv1a_mix(trace_hash, &oai_qlit);
    trace_hash = fnv1a_mix(trace_hash, &anth_qlit);
    trace_hash = fnv1a_mix(trace_hash, &oai_qtool);
    trace_hash = fnv1a_mix(trace_hash, &anth_qtool);
    checks += 2;

    if run_dispatch {
        let tok_eng = Hy4Tokenizer::mock_tokenizer();
        let reply = vec![b't' as i32, HY4_THINK_CLOSE_ID, b'o' as i32, b'k' as i32];
        let runner = MockModelRunner::new(tok_eng.vocab_size(), reply, HY4_EOS_ID);
        let engine = EngineHandle::spawn(
            runner,
            SchedulerConfig::default(),
            tok_eng,
            ServerConfig {
                model_id: "mem-http-model".to_string(),
                max_context: 4096,
                vram_experts_loaded: 0,
                total_vram_bytes: 0,
            },
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 29, "EngineHandle::spawn", e))?;

        let dispatch_str = |req: &HttpRequest| -> Result<(bool, String), SimFailure> {
            let mut out = Vec::new();
            let keep = dispatch_request_to_writer(req, &mut out, &engine);
            let s = String::from_utf8(out).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 30, "dispatch utf8", e.to_string())
            })?;
            Ok((keep, s))
        };

        let (k_h, s_h) = dispatch_str(&HttpRequest {
            method: "GET".to_string(),
            path: "/health".to_string(),
            headers: Vec::new(),
            body: Vec::new(),
            close_conn: false,
        })?;
        let (k_m, s_m) = dispatch_str(&HttpRequest {
            method: "GET".to_string(),
            path: "/v1/models".to_string(),
            headers: Vec::new(),
            body: Vec::new(),
            close_conn: true,
        })?;
        let (_, s_404) = dispatch_str(&HttpRequest {
            method: "GET".to_string(),
            path: "/no-such-route".to_string(),
            headers: Vec::new(),
            body: Vec::new(),
            close_conn: true,
        })?;
        let (_, s_400) = dispatch_str(&HttpRequest {
            method: "POST".to_string(),
            path: "/v1/chat/completions".to_string(),
            headers: Vec::new(),
            body: br#"{"model":"mem-http-model","n":2,"messages":[{"role":"user","content":"hi"}]}"#.to_vec(),
            close_conn: true,
        })?;
        let (_, s_chat) = dispatch_str(&HttpRequest {
            method: "POST".to_string(),
            path: "/v1/chat/completions".to_string(),
            headers: Vec::new(),
            body: br#"{"model":"mem-http-model","stream":false,"messages":[{"role":"user","content":"hi"}]}"#.to_vec(),
            close_conn: true,
        })?;
        let (_, s_sse) = dispatch_str(&HttpRequest {
            method: "POST".to_string(),
            path: "/v1/chat/completions".to_string(),
            headers: Vec::new(),
            body: br#"{"model":"mem-http-model","stream":true,"messages":[{"role":"user","content":"hi"}]}"#.to_vec(),
            close_conn: true,
        })?;
        let (_, s_anth) = dispatch_str(&HttpRequest {
            method: "POST".to_string(),
            path: "/v1/messages".to_string(),
            headers: Vec::new(),
            body: br#"{"model":"mem-http-model","max_tokens":16,"stream":true,"thinking":{"type":"enabled"},"messages":[{"role":"user","content":"hi"}]}"#.to_vec(),
            close_conn: true,
        })?;
        let sse_sum = parse_openai_sse_summary(&s_sse, scenario, seed, 31)?;
        let anth_sum = parse_anthropic_sse_summary(&s_anth, scenario, seed, 31)?;

        check_invariant(
            SUITE,
            scenario,
            seed,
            31,
            k_h
                && s_h.starts_with("HTTP/1.1 200 OK")
                && s_h.contains("\"status\":\"ok\"")
                && !k_m
                && s_m.starts_with("HTTP/1.1 200 OK")
                && s_m.contains("\"id\":\"mem-http-model\"")
                && s_404.starts_with("HTTP/1.1 404 Not Found")
                && s_400.starts_with("HTTP/1.1 400 Bad Request")
                && s_chat.starts_with("HTTP/1.1 200 OK")
                && s_chat.contains("\"content\":\"ok\"")
                && s_chat.contains("\"reasoning_content\":\"t\"")
                && sse_sum.done_seen
                && sse_sum.reasoning == "t"
                && sse_sum.content == "ok"
                && anth_sum.stop_seen
                && anth_sum.thinking == "t"
                && anth_sum.text == "ok",
            "dispatch_request_to_writer routes health/models/404/400/sync/OpenAI-SSE/Anthropic-SSE cleanly over Vec<u8>",
            || format!("h={} 404={} 400={} sse=({:?},{:?})", s_h.lines().next().unwrap_or(""), s_404.lines().next().unwrap_or(""), s_400.lines().next().unwrap_or(""), sse_sum.reasoning, sse_sum.content),
        )?;

        let stream_in = concat!(
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n",
            "GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n",
            "GET /missing HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        let mut r_pipe = BufReader::with_capacity(
            4,
            ChunkedSliceReader {
                data: stream_in.as_bytes(),
                pos: 0,
                rng: rng.fork(0xAA),
                fixed_chunk: Some(1),
            },
        );
        let mut out_pipe = Vec::new();
        handle_http_stream(&mut r_pipe, &mut out_pipe, &engine);
        let pipe_str = String::from_utf8(out_pipe).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 32, "utf8 handle_http_stream", e.to_string())
        })?;
        let n_200 = pipe_str.matches("HTTP/1.1 200 OK").count();
        let n_404 = pipe_str.matches("HTTP/1.1 404 Not Found").count();

        let mut r_bad = BufReader::new(Cursor::new(b"BADREQUEST\r\n\r\n".to_vec()));
        let mut out_bad = Vec::new();
        handle_http_stream(&mut r_bad, &mut out_bad, &engine);
        let bad_str = String::from_utf8(out_bad).unwrap_or_default();

        engine.shutdown();
        let (_, s_503) = dispatch_str(&HttpRequest {
            method: "GET".to_string(),
            path: "/health".to_string(),
            headers: Vec::new(),
            body: Vec::new(),
            close_conn: true,
        })?;

        check_invariant(
            SUITE,
            scenario,
            seed,
            32,
            n_200 == 2
                && n_404 == 1
                && pipe_str.contains("tiberius_infer_actor_queue_capacity")
                && bad_str.starts_with("HTTP/1.1 400 Bad Request")
                && s_503.starts_with("HTTP/1.1 503 Service Unavailable"),
            "handle_http_stream handles 1-byte chunked keep-alive pipelining, 400 malformed close, and post-shutdown 503",
            || format!("n200={n_200} n404={n_404} bad={} s503={}", bad_str.lines().next().unwrap_or(""), s_503.lines().next().unwrap_or("")),
        )?;
        checks += 2;

        let tok_glm = Hy4Tokenizer::mock_glm4_tokenizer();
        let glm_ok_ids: Vec<i32> = tok_glm.encode("OK", false);
        let glm_runner =
            MockModelRunner::new(tok_glm.vocab_size(), glm_ok_ids.clone(), GLM4_ENDOFTEXT_ID);
        let glm_engine = EngineHandle::spawn(
            glm_runner,
            SchedulerConfig::default(),
            tok_glm,
            ServerConfig {
                model_id: "glm-5.3".to_string(),
                max_context: 4096,
                vram_experts_loaded: 0,
                total_vram_bytes: 0,
            },
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 33, "glm EngineHandle::spawn", e))?;
        let dispatch_glm = |req: &HttpRequest| -> Result<String, SimFailure> {
            let mut out = Vec::new();
            let _ = dispatch_request_to_writer(req, &mut out, &glm_engine);
            String::from_utf8(out).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 33, "glm dispatch utf8", e.to_string())
            })
        };
        let s_glm_anth_sse = dispatch_glm(&HttpRequest {
            method: "POST".to_string(),
            path: "/v1/messages".to_string(),
            headers: Vec::new(),
            body: br#"{"model":"glm-5.3","max_tokens":32,"stream":true,"messages":[{"role":"user","content":"Reply with OK."}]}"#.to_vec(),
            close_conn: true,
        })?;
        let s_glm_anth_sync = dispatch_glm(&HttpRequest {
            method: "POST".to_string(),
            path: "/v1/messages".to_string(),
            headers: Vec::new(),
            body: br#"{"model":"glm-5.3","max_tokens":32,"stream":false,"messages":[{"role":"user","content":"Reply with OK."}]}"#.to_vec(),
            close_conn: true,
        })?;
        let s_glm_anth_dis = dispatch_glm(&HttpRequest {
            method: "POST".to_string(),
            path: "/v1/messages".to_string(),
            headers: Vec::new(),
            body: br#"{"model":"glm-5.3","max_tokens":32,"stream":true,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"Reply with OK."}]}"#.to_vec(),
            close_conn: true,
        })?;
        glm_engine.shutdown();
        let glm_sse_sum = parse_anthropic_sse_summary(&s_glm_anth_sse, scenario, seed, 33)?;
        let glm_dis_sum = parse_anthropic_sse_summary(&s_glm_anth_dis, scenario, seed, 33)?;

        let tok_glm_think = Hy4Tokenizer::mock_glm4_tokenizer();
        let mut glm_think_reply = tok_glm_think.encode("plan", false);
        glm_think_reply.push(GLM4_THINK_CLOSE_ID);
        glm_think_reply.extend_from_slice(&glm_ok_ids);
        let glm_think_runner = MockModelRunner::new(
            tok_glm_think.vocab_size(),
            glm_think_reply,
            GLM4_ENDOFTEXT_ID,
        );
        let glm_think_engine = EngineHandle::spawn(
            glm_think_runner,
            SchedulerConfig::default(),
            tok_glm_think,
            ServerConfig {
                model_id: "glm-5.3".to_string(),
                max_context: 4096,
                vram_experts_loaded: 0,
                total_vram_bytes: 0,
            },
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 34, "glm think EngineHandle::spawn", e))?;
        let mut out_think = Vec::new();
        let _ = dispatch_request_to_writer(
            &HttpRequest {
                method: "POST".to_string(),
                path: "/v1/messages".to_string(),
                headers: Vec::new(),
                body: br#"{"model":"glm-5.3","max_tokens":32,"stream":true,"thinking":{"type":"enabled","budget_tokens":16},"messages":[{"role":"user","content":"Reply with OK."}]}"#.to_vec(),
                close_conn: true,
            },
            &mut out_think,
            &glm_think_engine,
        );
        glm_think_engine.shutdown();
        let s_glm_anth_en = String::from_utf8(out_think).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 34, "glm think utf8", e.to_string())
        })?;
        let glm_en_sum = parse_anthropic_sse_summary(&s_glm_anth_en, scenario, seed, 34)?;

        check_invariant(
            SUITE,
            scenario,
            seed,
            34,
            glm_sse_sum.stop_seen
                && glm_sse_sum.thinking.is_empty()
                && glm_sse_sum.text == "OK"
                && glm_sse_sum.text_blocks_opened >= 1
                && s_glm_anth_sync.starts_with("HTTP/1.1 200 OK")
                && s_glm_anth_sync.contains("\"type\":\"text\",\"text\":\"OK\"")
                && !s_glm_anth_sync.contains("\"type\":\"thinking\"")
                && glm_dis_sum.stop_seen
                && glm_dis_sum.thinking.is_empty()
                && glm_dis_sum.text == "OK"
                && glm_en_sum.stop_seen
                && glm_en_sum.thinking == "plan"
                && glm_en_sum.text == "OK",
            "Anthropic /v1/messages on ChatDialect::Glm4 defaults omitted thinking to NoThink (non-empty text_delta) while explicit thinking.enabled separates thinking_delta + text_delta",
            || {
                format!(
                    "omit=({:?},{:?}) dis=({:?},{:?}) en=({:?},{:?}) sync={}",
                    glm_sse_sum.thinking,
                    glm_sse_sum.text,
                    glm_dis_sum.thinking,
                    glm_dis_sum.text,
                    glm_en_sum.thinking,
                    glm_en_sum.text,
                    s_glm_anth_sync.lines().next().unwrap_or("")
                )
            },
        )?;
        checks += 2;

        let tok_hy4_nt = Hy4Tokenizer::mock_tokenizer();
        let hy4_ok_ids = vec![b'O' as i32, b'K' as i32];
        let hy4_nt_runner =
            MockModelRunner::new(tok_hy4_nt.vocab_size(), hy4_ok_ids.clone(), HY4_EOS_ID);
        let hy4_nt_engine = EngineHandle::spawn(
            hy4_nt_runner,
            SchedulerConfig::default(),
            tok_hy4_nt,
            ServerConfig {
                model_id: "hy41-flash".to_string(),
                max_context: 4096,
                vram_experts_loaded: 0,
                total_vram_bytes: 0,
            },
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 34, "hy4 nt EngineHandle::spawn", e))?;
        let dispatch_hy4_nt = |req: &HttpRequest| -> Result<String, SimFailure> {
            let mut out = Vec::new();
            let _ = dispatch_request_to_writer(req, &mut out, &hy4_nt_engine);
            String::from_utf8(out).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 34, "hy4 nt dispatch utf8", e.to_string())
            })
        };
        let s_hy4_anth_sse = dispatch_hy4_nt(&HttpRequest {
            method: "POST".to_string(),
            path: "/v1/messages".to_string(),
            headers: Vec::new(),
            body: br#"{"model":"hy41-flash","max_tokens":32,"stream":true,"messages":[{"role":"user","content":"Reply with OK."}]}"#.to_vec(),
            close_conn: true,
        })?;
        let s_hy4_anth_sync = dispatch_hy4_nt(&HttpRequest {
            method: "POST".to_string(),
            path: "/v1/messages".to_string(),
            headers: Vec::new(),
            body: br#"{"model":"hy41-flash","max_tokens":32,"stream":false,"messages":[{"role":"user","content":"Reply with OK."}]}"#.to_vec(),
            close_conn: true,
        })?;
        let s_hy4_anth_dis = dispatch_hy4_nt(&HttpRequest {
            method: "POST".to_string(),
            path: "/v1/messages".to_string(),
            headers: Vec::new(),
            body: br#"{"model":"hy41-flash","max_tokens":32,"stream":true,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"Reply with OK."}]}"#.to_vec(),
            close_conn: true,
        })?;
        hy4_nt_engine.shutdown();
        let hy4_sse_sum = parse_anthropic_sse_summary(&s_hy4_anth_sse, scenario, seed, 34)?;
        let hy4_dis_sum = parse_anthropic_sse_summary(&s_hy4_anth_dis, scenario, seed, 34)?;

        let tok_hy4_think = Hy4Tokenizer::mock_tokenizer();
        let mut hy4_think_reply: Vec<i32> = b"plan".iter().map(|&b| b as i32).collect();
        hy4_think_reply.push(HY4_THINK_CLOSE_ID);
        hy4_think_reply.extend_from_slice(&hy4_ok_ids);
        let hy4_think_runner =
            MockModelRunner::new(tok_hy4_think.vocab_size(), hy4_think_reply, HY4_EOS_ID);
        let hy4_think_engine = EngineHandle::spawn(
            hy4_think_runner,
            SchedulerConfig::default(),
            tok_hy4_think,
            ServerConfig {
                model_id: "hy41-flash".to_string(),
                max_context: 4096,
                vram_experts_loaded: 0,
                total_vram_bytes: 0,
            },
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 34, "hy4 think EngineHandle::spawn", e))?;
        let mut out_hy4_think = Vec::new();
        let _ = dispatch_request_to_writer(
            &HttpRequest {
                method: "POST".to_string(),
                path: "/v1/messages".to_string(),
                headers: Vec::new(),
                body: br#"{"model":"hy41-flash","max_tokens":32,"stream":true,"thinking":{"type":"enabled","budget_tokens":16},"messages":[{"role":"user","content":"Reply with OK."}]}"#.to_vec(),
                close_conn: true,
            },
            &mut out_hy4_think,
            &hy4_think_engine,
        );
        hy4_think_engine.shutdown();
        let s_hy4_anth_en = String::from_utf8(out_hy4_think).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 34, "hy4 think utf8", e.to_string())
        })?;
        let hy4_en_sum = parse_anthropic_sse_summary(&s_hy4_anth_en, scenario, seed, 34)?;

        check_invariant(
            SUITE,
            scenario,
            seed,
            34,
            hy4_sse_sum.stop_seen
                && hy4_sse_sum.thinking.is_empty()
                && hy4_sse_sum.text == "OK"
                && hy4_sse_sum.text_blocks_opened >= 1
                && s_hy4_anth_sync.starts_with("HTTP/1.1 200 OK")
                && s_hy4_anth_sync.contains("\"type\":\"text\",\"text\":\"OK\"")
                && !s_hy4_anth_sync.contains("\"type\":\"thinking\"")
                && hy4_dis_sum.stop_seen
                && hy4_dis_sum.thinking.is_empty()
                && hy4_dis_sum.text == "OK"
                && hy4_en_sum.stop_seen
                && hy4_en_sum.thinking == "plan"
                && hy4_en_sum.text == "OK",
            "Anthropic /v1/messages on ChatDialect::Hy4 defaults omitted thinking to NoThink (non-empty text_delta) while explicit thinking.enabled separates thinking_delta + text_delta",
            || {
                format!(
                    "hy4 omit=({:?},{:?}) dis=({:?},{:?}) en=({:?},{:?}) sync={}",
                    hy4_sse_sum.thinking,
                    hy4_sse_sum.text,
                    hy4_dis_sum.thinking,
                    hy4_dis_sum.text,
                    hy4_en_sum.thinking,
                    hy4_en_sum.text,
                    s_hy4_anth_sync.lines().next().unwrap_or("")
                )
            },
        )?;
        checks += 1;

        let glm_tools_req = br#"{"model":"glm-5.3","stream":true,"max_tokens":64,"temperature":0.0,"enable_thinking":false,"tools":[{"type":"function","function":{"name":"lookup_secret","description":"Retrieve verification token","parameters":{"type":"object","properties":{"key":{"type":"string"}},"required":["key"]}}}],"messages":[{"role":"user","content":"Call lookup_secret with key=alpha."}]}"#;
        let tok_glm_t1 = Hy4Tokenizer::mock_glm4_tokenizer();
        let mut glm_std_reply = vec![GLM4_TOOL_CALL_OPEN_ID];
        glm_std_reply.extend(tok_glm_t1.encode("lookup_secret", false));
        glm_std_reply.push(GLM4_ARG_KEY_OPEN_ID);
        glm_std_reply.extend(tok_glm_t1.encode("key", false));
        glm_std_reply.push(GLM4_ARG_KEY_CLOSE_ID);
        glm_std_reply.push(GLM4_ARG_VAL_OPEN_ID);
        glm_std_reply.extend(tok_glm_t1.encode("alpha", false));
        glm_std_reply.push(GLM4_ARG_VAL_CLOSE_ID);
        glm_std_reply.push(GLM4_TOOL_CALL_CLOSE_ID);
        let glm_t1_runner =
            MockModelRunner::new(tok_glm_t1.vocab_size(), glm_std_reply, GLM4_ENDOFTEXT_ID);
        let glm_t1_engine = EngineHandle::spawn(
            glm_t1_runner,
            SchedulerConfig::default(),
            tok_glm_t1,
            ServerConfig {
                model_id: "glm-5.3".to_string(),
                max_context: 4096,
                vram_experts_loaded: 0,
                total_vram_bytes: 0,
            },
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 35, "glm t1 EngineHandle::spawn", e))?;
        let mut out_t1 = Vec::new();
        let _ = dispatch_request_to_writer(
            &HttpRequest {
                method: "POST".to_string(),
                path: "/v1/chat/completions".to_string(),
                headers: Vec::new(),
                body: glm_tools_req.to_vec(),
                close_conn: true,
            },
            &mut out_t1,
            &glm_t1_engine,
        );
        glm_t1_engine.shutdown();
        let s_t1 = String::from_utf8(out_t1).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 35, "glm t1 utf8", e.to_string())
        })?;
        let sum_t1 = parse_openai_sse_summary(&s_t1, scenario, seed, 35)?;

        let tok_glm_t2 = Hy4Tokenizer::mock_glm4_tokenizer();
        let mut glm_compact_reply = vec![GLM4_TOOL_CALL_OPEN_ID];
        glm_compact_reply.extend(tok_glm_t2.encode("lookup_secret<key>alpha</key>", false));
        glm_compact_reply.push(GLM4_TOOL_CALL_CLOSE_ID);
        let glm_t2_runner =
            MockModelRunner::new(tok_glm_t2.vocab_size(), glm_compact_reply, GLM4_ENDOFTEXT_ID);
        let glm_t2_engine = EngineHandle::spawn(
            glm_t2_runner,
            SchedulerConfig::default(),
            tok_glm_t2,
            ServerConfig {
                model_id: "glm-5.3".to_string(),
                max_context: 4096,
                vram_experts_loaded: 0,
                total_vram_bytes: 0,
            },
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 36, "glm t2 EngineHandle::spawn", e))?;
        let mut out_t2 = Vec::new();
        let _ = dispatch_request_to_writer(
            &HttpRequest {
                method: "POST".to_string(),
                path: "/v1/chat/completions".to_string(),
                headers: Vec::new(),
                body: glm_tools_req.to_vec(),
                close_conn: true,
            },
            &mut out_t2,
            &glm_t2_engine,
        );
        glm_t2_engine.shutdown();
        let s_t2 = String::from_utf8(out_t2).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 36, "glm t2 utf8", e.to_string())
        })?;
        let sum_t2 = parse_openai_sse_summary(&s_t2, scenario, seed, 36)?;

        check_invariant(
            SUITE,
            scenario,
            seed,
            36,
            sum_t1.done_seen
                && sum_t1.finish_reason == "tool_calls"
                && sum_t1.tool_names == vec!["lookup_secret".to_string()]
                && sum_t1.tool_args.iter().any(|a| a.contains("\"key\":\"alpha\""))
                && sum_t2.done_seen
                && sum_t2.finish_reason == "tool_calls"
                && sum_t2.tool_names == vec!["lookup_secret".to_string()]
                && sum_t2.tool_args.iter().any(|a| a.contains("\"key\":\"alpha\"")),
            "OpenAI SSE on ChatDialect::Glm4 detects both standard <arg_key>/<arg_value> and compact <key>alpha</key> XML tool calls with clean function.name == lookup_secret",
            || {
                format!(
                    "std=({:?},{:?},{}) compact=({:?},{:?},{})",
                    sum_t1.tool_names,
                    sum_t1.tool_args,
                    sum_t1.finish_reason,
                    sum_t2.tool_names,
                    sum_t2.tool_args,
                    sum_t2.finish_reason
                )
            },
        )?;
        checks += 2;

        let glm_tools_sync_req = br#"{"model":"glm-5.3","stream":false,"max_tokens":64,"temperature":0.0,"enable_thinking":false,"tools":[{"type":"function","function":{"name":"lookup_secret","description":"Retrieve verification token","parameters":{"type":"object","properties":{"key":{"type":"string"}},"required":["key"]}}}],"messages":[{"role":"user","content":"Call lookup_secret with key=alpha."}]}"#;
        let tok_glm_t3 = Hy4Tokenizer::mock_glm4_tokenizer();
        let mut glm_obs_reply = vec![GLM4_TOOL_CALL_OPEN_ID];
        glm_obs_reply.extend(tok_glm_t3.encode("lookup_secret<key>alpha</key>", false));
        let glm_t3_runner =
            MockModelRunner::new(tok_glm_t3.vocab_size(), glm_obs_reply, GLM4_OBS_ID);
        let glm_t3_engine = EngineHandle::spawn(
            glm_t3_runner,
            SchedulerConfig::default(),
            tok_glm_t3,
            ServerConfig {
                model_id: "glm-5.3".to_string(),
                max_context: 4096,
                vram_experts_loaded: 0,
                total_vram_bytes: 0,
            },
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 37, "glm t3 EngineHandle::spawn", e))?;
        let mut out_t3_sse = Vec::new();
        let _ = dispatch_request_to_writer(
            &HttpRequest {
                method: "POST".to_string(),
                path: "/v1/chat/completions".to_string(),
                headers: Vec::new(),
                body: glm_tools_req.to_vec(),
                close_conn: true,
            },
            &mut out_t3_sse,
            &glm_t3_engine,
        );
        let mut out_t3_sync = Vec::new();
        let _ = dispatch_request_to_writer(
            &HttpRequest {
                method: "POST".to_string(),
                path: "/v1/chat/completions".to_string(),
                headers: Vec::new(),
                body: glm_tools_sync_req.to_vec(),
                close_conn: true,
            },
            &mut out_t3_sync,
            &glm_t3_engine,
        );
        glm_t3_engine.shutdown();
        let s_t3_sse = String::from_utf8(out_t3_sse).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 37, "glm t3 sse utf8", e.to_string())
        })?;
        let s_t3_sync = String::from_utf8(out_t3_sync).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 37, "glm t3 sync utf8", e.to_string())
        })?;
        let sum_t3 = parse_openai_sse_summary(&s_t3_sse, scenario, seed, 37)?;

        let glm_anth_tools_req = br#"{"model":"glm-5.3","max_tokens":64,"stream":true,"tools":[{"name":"lookup_secret","description":"Retrieve verification token","input_schema":{"type":"object","properties":{"key":{"type":"string"}},"required":["key"]}}],"messages":[{"role":"user","content":"Call lookup_secret with key=alpha."}]}"#;
        let tok_glm_t4 = Hy4Tokenizer::mock_glm4_tokenizer();
        let mut glm_anth_reply = vec![GLM4_TOOL_CALL_OPEN_ID];
        glm_anth_reply.extend(tok_glm_t4.encode("lookup_secret", false));
        glm_anth_reply.push(GLM4_ARG_KEY_OPEN_ID);
        glm_anth_reply.extend(tok_glm_t4.encode("key", false));
        glm_anth_reply.push(GLM4_ARG_KEY_CLOSE_ID);
        glm_anth_reply.push(GLM4_ARG_VAL_OPEN_ID);
        glm_anth_reply.extend(tok_glm_t4.encode("alpha", false));
        glm_anth_reply.push(GLM4_ARG_VAL_CLOSE_ID);
        let glm_t4_runner =
            MockModelRunner::new(tok_glm_t4.vocab_size(), glm_anth_reply, GLM4_ENDOFTEXT_ID);
        let glm_t4_engine = EngineHandle::spawn(
            glm_t4_runner,
            SchedulerConfig::default(),
            tok_glm_t4,
            ServerConfig {
                model_id: "glm-5.3".to_string(),
                max_context: 4096,
                vram_experts_loaded: 0,
                total_vram_bytes: 0,
            },
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 38, "glm t4 EngineHandle::spawn", e))?;
        let mut out_t4 = Vec::new();
        let _ = dispatch_request_to_writer(
            &HttpRequest {
                method: "POST".to_string(),
                path: "/v1/messages".to_string(),
                headers: Vec::new(),
                body: glm_anth_tools_req.to_vec(),
                close_conn: true,
            },
            &mut out_t4,
            &glm_t4_engine,
        );
        glm_t4_engine.shutdown();
        let s_t4 = String::from_utf8(out_t4).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 38, "glm t4 utf8", e.to_string())
        })?;
        let sum_t4 = parse_anthropic_sse_summary(&s_t4, scenario, seed, 38)?;

        let tok_glm_t5 = Hy4Tokenizer::mock_glm4_tokenizer();
        let mut glm_unrec_reply = vec![GLM4_TOOL_CALL_OPEN_ID];
        glm_unrec_reply.extend(tok_glm_t5.encode("undeclared_tool_prose", false));
        let glm_t5_runner =
            MockModelRunner::new(tok_glm_t5.vocab_size(), glm_unrec_reply, GLM4_ENDOFTEXT_ID);
        let glm_t5_engine = EngineHandle::spawn(
            glm_t5_runner,
            SchedulerConfig::default(),
            tok_glm_t5,
            ServerConfig {
                model_id: "glm-5.3".to_string(),
                max_context: 4096,
                vram_experts_loaded: 0,
                total_vram_bytes: 0,
            },
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 39, "glm t5 EngineHandle::spawn", e))?;
        let mut out_t5 = Vec::new();
        let _ = dispatch_request_to_writer(
            &HttpRequest {
                method: "POST".to_string(),
                path: "/v1/chat/completions".to_string(),
                headers: Vec::new(),
                body: glm_tools_req.to_vec(),
                close_conn: true,
            },
            &mut out_t5,
            &glm_t5_engine,
        );
        glm_t5_engine.shutdown();
        let s_t5 = String::from_utf8(out_t5).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 39, "glm t5 utf8", e.to_string())
        })?;
        let sum_t5 = parse_openai_sse_summary(&s_t5, scenario, seed, 39)?;

        check_invariant(
            SUITE,
            scenario,
            seed,
            39,
            sum_t3.done_seen
                && sum_t3.finish_reason == "tool_calls"
                && sum_t3.tool_names == vec!["lookup_secret".to_string()]
                && sum_t3.tool_args.iter().any(|a| a.contains("\"key\":\"alpha\""))
                && s_t3_sync.starts_with("HTTP/1.1 200 OK")
                && s_t3_sync.contains("\"finish_reason\":\"tool_calls\"")
                && s_t3_sync.contains("\"name\":\"lookup_secret\"")
                && sum_t4.stop_seen
                && sum_t4.stop_reason == "tool_use"
                && sum_t4.tool_names == vec!["lookup_secret".to_string()]
                && sum_t4.tool_json.contains("\"key\"")
                && sum_t4.tool_json.contains("\"alpha\"")
                && sum_t5.done_seen
                && sum_t5.finish_reason == "stop"
                && sum_t5.tool_names.is_empty()
                && sum_t5.content.contains("undeclared_tool_prose"),
            "OpenAI SSE/sync and Anthropic SSE on ChatDialect::Glm4 preserve stop tokens for stop-terminated unclosed <tool_call> recovery and flush unrecovered content instead of returning empty",
            || {
                format!(
                    "t3_sse=({:?},{:?},{}) t3_sync_ok={} t4=({:?},{:?},{}) t5=({:?},{:?},{})",
                    sum_t3.tool_names,
                    sum_t3.tool_args,
                    sum_t3.finish_reason,
                    s_t3_sync.contains("\"finish_reason\":\"tool_calls\""),
                    sum_t4.tool_names,
                    sum_t4.tool_json,
                    sum_t4.stop_reason,
                    sum_t5.tool_names,
                    sum_t5.content,
                    sum_t5.finish_reason
                )
            },
        )?;
        checks += 3;
    }

    Ok((checks, trace_hash))
}
