use ti_format::json::{parse_json, JVal};

use super::{
    ChatMessage, Hy4TagSet, Qwen4Segment, ReasoningEffort, ToolCall, ToolSpec,
    DSV41_DSML_CALLS_CLOSE, DSV41_DSML_CALLS_OPEN, DSV41_DSML_INVOKE_CLOSE,
    DSV41_DSML_PARAM_CLOSE, DSV41_THINK_CLOSE, DSV41_THINK_OPEN, DSV41_TOK_ASST, DSV41_TOK_BOS,
    DSV41_TOK_EOS, DSV41_TOK_SYS, DSV41_TOK_USER, GLM4_ARG_KEY_CLOSE, GLM4_ARG_KEY_OPEN,
    GLM4_ARG_VAL_CLOSE, GLM4_ARG_VAL_OPEN, GLM4_GMASK, GLM4_SOP, GLM4_THINK_CLOSE, GLM4_THINK_OPEN,
    GLM4_TOK_ASST, GLM4_TOK_OBS, GLM4_TOK_SYS, GLM4_TOK_USER, GLM4_TOOL_CALL_CLOSE,
    GLM4_TOOL_CALL_OPEN, GLM4_TOOL_RESP_CLOSE, GLM4_TOOL_RESP_OPEN, HY4_TAGS_OPENSOURCE,
    QWEN_IM_END, QWEN_IM_START, QWEN_THINK_CLOSE, QWEN_THINK_OPEN, QWEN_TOOL_CALL_CLOSE,
    QWEN_TOOL_CALL_OPEN, QWEN_TOOL_RESP_CLOSE, QWEN_TOOL_RESP_OPEN,
};

fn skip_ws_bytes(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

fn scan_json_string_end(b: &[u8], start: usize) -> Option<usize> {
    if start >= b.len() || b[start] != b'"' {
        return None;
    }
    let mut i = start + 1;
    while i < b.len() {
        match b[i] {
            b'\\' => {
                i += 2;
            }
            b'"' => return Some(i + 1),
            _ => i += 1,
        }
    }
    None
}

fn scan_json_value_end(b: &[u8], start: usize) -> Option<usize> {
    if start >= b.len() {
        return None;
    }
    match b[start] {
        b'"' => scan_json_string_end(b, start),
        b'{' | b'[' => {
            let mut depth = 0usize;
            let mut i = start;
            while i < b.len() {
                match b[i] {
                    b'"' => {
                        i = scan_json_string_end(b, i)?;
                    }
                    b'{' | b'[' => {
                        depth += 1;
                        i += 1;
                    }
                    b'}' | b']' => {
                        depth = depth.checked_sub(1)?;
                        i += 1;
                        if depth == 0 {
                            return Some(i);
                        }
                    }
                    _ => i += 1,
                }
            }
            None
        }
        _ => {
            let mut i = start;
            while i < b.len() && !matches!(b[i], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n')
            {
                i += 1;
            }
            if i > start {
                Some(i)
            } else {
                None
            }
        }
    }
}

pub fn parse_json_object_ordered_raw(raw: &str) -> Option<Vec<(String, String)>> {
    let b = raw.as_bytes();
    let mut i = skip_ws_bytes(b, 0);
    if i >= b.len() || b[i] != b'{' {
        return None;
    }
    i = skip_ws_bytes(b, i + 1);
    let mut out = Vec::new();
    if i < b.len() && b[i] == b'}' {
        i = skip_ws_bytes(b, i + 1);
        return if i == b.len() { Some(out) } else { None };
    }
    loop {
        i = skip_ws_bytes(b, i);
        let k_end = scan_json_string_end(b, i)?;
        let JVal::Str(key) = parse_json(&b[i..k_end], true).ok()? else {
            return None;
        };
        i = skip_ws_bytes(b, k_end);
        if i >= b.len() || b[i] != b':' {
            return None;
        }
        i = skip_ws_bytes(b, i + 1);
        let v_end = scan_json_value_end(b, i)?;
        let val_raw = raw[i..v_end].trim().to_string();
        out.push((key, val_raw));
        i = skip_ws_bytes(b, v_end);
        if i >= b.len() {
            return None;
        }
        if b[i] == b',' {
            i += 1;
            continue;
        }
        if b[i] == b'}' {
            i = skip_ws_bytes(b, i + 1);
            return if i == b.len() { Some(out) } else { None };
        }
        return None;
    }
}

pub fn format_hy4_prompt(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> String {
    format_hy4_prompt_with_tags(
        messages,
        tools,
        effort,
        add_generation_prompt,
        &HY4_TAGS_OPENSOURCE,
    )
}

pub fn format_hy4_prompt_with_tags(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
    tags: &Hy4TagSet,
) -> String {
    let mut out = String::new();
    let mut idx = 0usize;
    let mut sys_body = String::new();
    if let Some(first) = messages.first() {
        if first.role == "system" {
            sys_body.push_str(&first.content);
            idx = 1;
        }
    }
    if !tools.is_empty() {
        if !sys_body.is_empty() {
            sys_body.push_str("\n\n");
        }
        sys_body.push_str("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for t in tools {
            sys_body.push_str(&format!(
                "{{\"type\":\"function\",\"function\":{{\"name\":{},\"description\":{},\"parameters\":{}}}}}\n",
                json_escape(&t.name),
                json_escape(&t.description),
                if t.parameters_json.is_empty() { "{}" } else { &t.parameters_json },
            ));
        }
        sys_body.push_str(&format!(
            "</tools>\n\nFor function call returns, you should first print {}\nFor each function call, you should return object like:\n{}{{function-name}}{}{{arg-key-1}}{}{}{{arg-value-1}}{}{}{{arg-key-2}}{}{}{{arg-value-2}}{}...{}\nAt the end of function call returns, you should print {}",
            tags.tool_calls_open,
            tags.tool_call_open,
            tags.arg_key_open,
            tags.arg_key_close,
            tags.arg_val_open,
            tags.arg_val_close,
            tags.arg_key_open,
            tags.arg_key_close,
            tags.arg_val_open,
            tags.arg_val_close,
            tags.tool_call_close,
            tags.tool_calls_close,
        ));
    }
    if !sys_body.is_empty() {
        sys_body.push('\n');
    }
    sys_body.push_str(tags.reason_mode);
    sys_body.push_str("reasoning_effort:");
    let hy4_effort = match effort {
        ReasoningEffort::Max => "max",
        ReasoningEffort::NoThink => "no_think",
        ReasoningEffort::Low | ReasoningEffort::Medium | ReasoningEffort::High => "high",
    };
    sys_body.push_str(hy4_effort);

    out.push_str(tags.bos);
    out.push_str("system");
    out.push_str(tags.mid);
    out.push_str(&sys_body);
    out.push_str(tags.eos);

    let last_user_idx = messages.iter().rposition(|m| m.role == "user").unwrap_or(0);
    let keep_prev_thinking = !tools.is_empty();
    while idx < messages.len() {
        let m = &messages[idx];
        match m.role.as_str() {
            "user" => {
                out.push_str(tags.bos);
                out.push_str("user");
                out.push_str(tags.mid);
                out.push_str(&m.content);
                out.push_str(tags.eos);
            }
            "assistant" => {
                out.push_str(tags.bos);
                out.push_str("assistant");
                out.push_str(tags.mid);
                out.push_str(tags.think_open);
                if keep_prev_thinking || idx > last_user_idx {
                    if let Some(rc) = &m.reasoning_content {
                        out.push_str(rc);
                    }
                }
                out.push_str(tags.think_close);
                out.push_str(&m.content);
                if !m.tool_calls.is_empty() {
                    out.push_str(tags.tool_calls_open);
                    for tc in &m.tool_calls {
                        out.push_str(tags.tool_call_open);
                        out.push_str(&tc.name);
                        if let Some(ordered) = parse_json_object_ordered_raw(&tc.arguments_json) {
                            for (k, raw_v) in ordered {
                                out.push_str(tags.arg_key_open);
                                out.push_str(&k);
                                out.push_str(tags.arg_key_close);
                                out.push_str(tags.arg_val_open);
                                if raw_v.starts_with('"') {
                                    if let Ok(JVal::Str(s)) = parse_json(raw_v.as_bytes(), true) {
                                        out.push_str(&s);
                                    } else {
                                        out.push_str(&raw_v);
                                    }
                                } else {
                                    out.push_str(&raw_v);
                                }
                                out.push_str(tags.arg_val_close);
                            }
                        } else if let Ok(JVal::Obj(args)) =
                            parse_json(tc.arguments_json.as_bytes(), true)
                        {
                            for (k, v) in args {
                                out.push_str(tags.arg_key_open);
                                out.push_str(&k);
                                out.push_str(tags.arg_key_close);
                                out.push_str(tags.arg_val_open);
                                match v {
                                    JVal::Str(s) => out.push_str(&s),
                                    JVal::Int(n) => out.push_str(&n.to_string()),
                                    JVal::Float(f) => out.push_str(&f.to_string()),
                                    JVal::Bool(b) => out.push_str(if b { "true" } else { "false" }),
                                    JVal::Null => out.push_str("null"),
                                    other => out.push_str(&jval_to_json(&other)),
                                }
                                out.push_str(tags.arg_val_close);
                            }
                        } else if !tc.arguments_json.is_empty() {
                            out.push_str(&tc.arguments_json);
                        }
                        out.push_str(tags.tool_call_close);
                    }
                    out.push_str(tags.tool_calls_close);
                }
                out.push_str(tags.eos);
            }
            "tool" => {
                out.push_str(tags.bos);
                out.push_str("user");
                out.push_str(tags.mid);
                out.push_str(tags.tool_resp_open);
                out.push_str(&m.content);
                out.push_str(tags.tool_resp_close);
                out.push_str(tags.eos);
            }
            other => {
                out.push_str(tags.bos);
                out.push_str(other);
                out.push_str(tags.mid);
                out.push_str(&m.content);
                out.push_str(tags.eos);
            }
        }
        idx += 1;
    }

    if add_generation_prompt {
        out.push_str(tags.bos);
        out.push_str("assistant");
        out.push_str(tags.mid);
        out.push_str(tags.think_open);
        if effort == ReasoningEffort::NoThink {
            out.push_str(tags.think_close);
        }
    }
    out
}

pub fn format_dsv41_prompt(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> String {
    let is_thinking = effort != ReasoningEffort::NoThink;
    let budget = match effort {
        ReasoningEffort::Max => 100,
        ReasoningEffort::High => 75,
        ReasoningEffort::Medium => 50,
        ReasoningEffort::Low => 25,
        ReasoningEffort::NoThink => 0,
    };

    let mut out = String::new();
    out.push_str(DSV41_TOK_BOS);

    let mut idx = 0usize;
    let mut sys_body = String::new();
    if is_thinking {
        sys_body.push_str(&format!(
            "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
        ));
    }
    if let Some(first) = messages.first() {
        if first.role == "system" {
            sys_body.push_str(&first.content);
            idx = 1;
        }
    }
    if !tools.is_empty() {
        if !sys_body.is_empty() && !sys_body.ends_with("\n\n") {
            sys_body.push_str("\n\n");
        }
        sys_body.push_str(
            "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n\
             <｜DSML｜ calls>\n\
             <｜DSML｜ invoke name=\"$TOOL_NAME\">\n\
             <｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n\
             ...\n\
             </｜DSML｜ invoke>\n\
             </｜DSML｜ calls>\n\n\
             String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n\
             If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n\
             Otherwise, output directly after </think> with tool calls or final response.\n\n\
             ### Available Tool Schemas\n\n",
        );
        for t in tools {
            sys_body.push_str(&format!(
                "{{\"type\":\"function\",\"function\":{{\"name\":{},\"description\":{},\"parameters\":{}}}}}\n",
                json_escape(&t.name),
                json_escape(&t.description),
                if t.parameters_json.is_empty() {
                    "{}"
                } else {
                    &t.parameters_json
                },
            ));
        }
    }
    if !sys_body.is_empty() {
        out.push_str(DSV41_TOK_SYS);
        out.push_str(&sys_body);
    }

    let last_user_idx = messages.iter().rposition(|m| m.role == "user").unwrap_or(0);
    let keep_prev_thinking = !tools.is_empty();
    while idx < messages.len() {
        let m = &messages[idx];
        match m.role.as_str() {
            "system" => {
                out.push_str(DSV41_TOK_SYS);
                out.push_str(&m.content);
            }
            "user" => {
                out.push_str(DSV41_TOK_USER);
                out.push_str(&m.content);
            }
            "assistant" => {
                out.push_str(DSV41_TOK_ASST);
                if is_thinking && (keep_prev_thinking || idx > last_user_idx) {
                    out.push_str(DSV41_THINK_OPEN);
                    if let Some(rc) = &m.reasoning_content {
                        out.push_str(rc);
                    }
                    out.push_str(DSV41_THINK_CLOSE);
                } else {
                    out.push_str(DSV41_THINK_CLOSE);
                }
                out.push_str(&m.content);
                if !m.tool_calls.is_empty() {
                    out.push_str("\n\n");
                    out.push_str(DSV41_DSML_CALLS_OPEN);
                    out.push('\n');
                    for tc in &m.tool_calls {
                        out.push_str("<｜DSML｜ invoke name=\"");
                        out.push_str(&tc.name);
                        out.push_str("\">\n");
                        if let Some(ordered) = parse_json_object_ordered_raw(&tc.arguments_json) {
                            for (k, raw_v) in ordered {
                                let (is_str, val_s) = if raw_v.starts_with('"') {
                                    if let Ok(JVal::Str(s)) = parse_json(raw_v.as_bytes(), true) {
                                        (true, s)
                                    } else {
                                        (false, raw_v)
                                    }
                                } else {
                                    (false, raw_v)
                                };
                                out.push_str("<｜DSML｜ parameter name=\"");
                                out.push_str(&k);
                                out.push_str("\" string=\"");
                                out.push_str(if is_str { "true" } else { "false" });
                                out.push_str("\">");
                                out.push_str(&val_s);
                                out.push_str(DSV41_DSML_PARAM_CLOSE);
                                out.push('\n');
                            }
                        } else if let Ok(JVal::Obj(args)) =
                            parse_json(tc.arguments_json.as_bytes(), true)
                        {
                            for (k, v) in args {
                                let (is_str, val_s) = match v {
                                    JVal::Str(s) => (true, s),
                                    other => (false, jval_to_json(&other)),
                                };
                                out.push_str("<｜DSML｜ parameter name=\"");
                                out.push_str(&k);
                                out.push_str("\" string=\"");
                                out.push_str(if is_str { "true" } else { "false" });
                                out.push_str("\">");
                                out.push_str(&val_s);
                                out.push_str(DSV41_DSML_PARAM_CLOSE);
                                out.push('\n');
                            }
                        }
                        out.push_str(DSV41_DSML_INVOKE_CLOSE);
                        out.push('\n');
                    }
                    out.push_str(DSV41_DSML_CALLS_CLOSE);
                }
                out.push_str(DSV41_TOK_EOS);
            }
            "tool" => {
                out.push_str(DSV41_TOK_USER);
                out.push_str("<｜tool▁outputs▁begin｜><｜tool▁output▁begin｜>");
                out.push_str(&m.content);
                out.push_str("<｜tool▁output▁end｜><｜tool▁outputs▁end｜>");
            }
            _ => {
                out.push_str(DSV41_TOK_USER);
                out.push_str(&m.content);
            }
        }
        idx += 1;
    }

    if add_generation_prompt {
        out.push_str(DSV41_TOK_ASST);
        if is_thinking {
            out.push_str(DSV41_THINK_OPEN);
        } else {
            out.push_str(DSV41_THINK_CLOSE);
        }
    }
    out
}

fn push_qwen_tool_call_body(out: &mut String, tc: &ToolCall) {
    out.push_str("<function=");
    out.push_str(&tc.name);
    out.push_str(">\n");
    if let Some(ordered) = parse_json_object_ordered_raw(&tc.arguments_json) {
        for (k, raw_v) in ordered {
            out.push_str("<parameter=");
            out.push_str(&k);
            out.push_str(">\n");
            if raw_v.starts_with('"') {
                if let Ok(JVal::Str(s)) = parse_json(raw_v.as_bytes(), true) {
                    out.push_str(&s);
                } else {
                    out.push_str(&raw_v);
                }
            } else {
                out.push_str(&raw_v);
            }
            out.push_str("\n</parameter>\n");
        }
    } else if let Ok(JVal::Obj(args)) = parse_json(tc.arguments_json.as_bytes(), true) {
        for (k, v) in args {
            out.push_str("<parameter=");
            out.push_str(&k);
            out.push_str(">\n");
            match v {
                JVal::Str(s) => out.push_str(&s),
                JVal::Int(n) => out.push_str(&n.to_string()),
                JVal::Float(f) => out.push_str(&f.to_string()),
                JVal::Bool(b) => out.push_str(if b { "true" } else { "false" }),
                JVal::Null => out.push_str("null"),
                other => out.push_str(&jval_to_json(&other)),
            }
            out.push_str("\n</parameter>\n");
        }
    }
    out.push_str("</function>\n");
}

fn push_qwen_seg_coalesced(
    segs: &mut Vec<Qwen4Segment>,
    text: impl Into<String>,
    allow_special: bool,
) {
    let text = text.into();
    if text.is_empty() {
        return;
    }
    if allow_special {
        if let Some(last) = segs.last_mut() {
            if last.allow_special {
                last.text.push_str(&text);
                return;
            }
        }
    }
    segs.push(Qwen4Segment {
        text,
        allow_special,
    });
}

pub fn build_qwen35_segments(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> Vec<Qwen4Segment> {
    let mut segs = Vec::new();
    let mut num_sys = 0usize;
    let mut merged_system = String::new();
    for m in messages {
        if m.role == "system" || m.role == "developer" {
            let trimmed = m.content.trim();
            if !trimmed.is_empty() {
                if !merged_system.is_empty() {
                    merged_system.push('\n');
                }
                merged_system.push_str(trimmed);
            }
            num_sys += 1;
        } else {
            break;
        }
    }

    let reasoning_instructions = match effort {
        ReasoningEffort::High | ReasoningEffort::Max => {
            "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."
        }
        ReasoningEffort::Low => {
            "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration."
        }
        ReasoningEffort::Medium | ReasoningEffort::NoThink => "",
    };

    if !tools.is_empty() {
        push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_START}system\n"), true);
        if !reasoning_instructions.is_empty() {
            push_qwen_seg_coalesced(&mut segs, reasoning_instructions, true);
            push_qwen_seg_coalesced(&mut segs, "\n\n", true);
        }
        push_qwen_seg_coalesced(
            &mut segs,
            "# Tools\n\nYou have access to the following functions:\n\n<tools>",
            true,
        );
        for t in tools {
            push_qwen_seg_coalesced(&mut segs, "\n", true);
            let schema = format!(
                "{{\"type\":\"function\",\"function\":{{\"name\":{},\"description\":{},\"parameters\":{}}}}}",
                json_escape(&t.name),
                json_escape(&t.description),
                if t.parameters_json.is_empty() {
                    "{}"
                } else {
                    &t.parameters_json
                },
            );
            push_qwen_seg_coalesced(&mut segs, schema, false);
        }
        push_qwen_seg_coalesced(
            &mut segs,
            "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>",
            true,
        );
        if !merged_system.is_empty() {
            push_qwen_seg_coalesced(&mut segs, "\n\n", true);
            push_qwen_seg_coalesced(&mut segs, merged_system, false);
        }
        push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_END}\n"), true);
    } else if !merged_system.is_empty() {
        push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_START}system\n"), true);
        if !reasoning_instructions.is_empty() {
            push_qwen_seg_coalesced(&mut segs, reasoning_instructions, true);
            push_qwen_seg_coalesced(&mut segs, "\n\n", true);
        }
        push_qwen_seg_coalesced(&mut segs, merged_system, false);
        push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_END}\n"), true);
    } else if !reasoning_instructions.is_empty() {
        push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_START}system\n"), true);
        push_qwen_seg_coalesced(&mut segs, reasoning_instructions, true);
        push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_END}\n"), true);
    }

    let body = &messages[num_sys..];
    for (i, m) in body.iter().enumerate() {
        let content = m.content.trim();
        match m.role.as_str() {
            "user" => {
                push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_START}user\n"), true);
                push_qwen_seg_coalesced(&mut segs, content, false);
                push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_END}\n"), true);
            }
            "assistant" => {
                let rc = m.reasoning_content.as_deref().unwrap_or("").trim();
                push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_START}assistant\n"), true);
                if rc.is_empty() {
                    push_qwen_seg_coalesced(
                        &mut segs,
                        format!("{QWEN_THINK_OPEN}\n\n{QWEN_THINK_CLOSE}\n\n"),
                        true,
                    );
                } else {
                    push_qwen_seg_coalesced(&mut segs, format!("{QWEN_THINK_OPEN}\n"), true);
                    push_qwen_seg_coalesced(&mut segs, rc, false);
                    push_qwen_seg_coalesced(&mut segs, format!("\n{QWEN_THINK_CLOSE}\n\n"), true);
                }
                push_qwen_seg_coalesced(&mut segs, content, false);
                for (tc_i, tc) in m.tool_calls.iter().enumerate() {
                    if tc_i == 0 {
                        if !content.is_empty() {
                            push_qwen_seg_coalesced(&mut segs, "\n\n", true);
                        }
                    } else {
                        push_qwen_seg_coalesced(&mut segs, "\n", true);
                    }
                    push_qwen_seg_coalesced(&mut segs, format!("{QWEN_TOOL_CALL_OPEN}\n"), true);
                    let mut tc_body = String::new();
                    push_qwen_tool_call_body(&mut tc_body, tc);
                    push_qwen_seg_coalesced(&mut segs, tc_body, false);
                    push_qwen_seg_coalesced(&mut segs, QWEN_TOOL_CALL_CLOSE, true);
                }
                push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_END}\n"), true);
            }
            "tool" => {
                let prev_is_tool = i > 0 && body[i - 1].role == "tool";
                let next_is_tool = i + 1 < body.len() && body[i + 1].role == "tool";
                if !prev_is_tool {
                    push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_START}user"), true);
                }
                if content.is_empty() {
                    push_qwen_seg_coalesced(
                        &mut segs,
                        format!("\n{QWEN_TOOL_RESP_OPEN}\n\n{QWEN_TOOL_RESP_CLOSE}"),
                        true,
                    );
                } else {
                    push_qwen_seg_coalesced(&mut segs, format!("\n{QWEN_TOOL_RESP_OPEN}\n"), true);
                    push_qwen_seg_coalesced(&mut segs, content, false);
                    push_qwen_seg_coalesced(&mut segs, format!("\n{QWEN_TOOL_RESP_CLOSE}"), true);
                }
                if !next_is_tool {
                    push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_END}\n"), true);
                }
            }
            other => {
                push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_START}{other}\n"), true);
                push_qwen_seg_coalesced(&mut segs, content, false);
                push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_END}\n"), true);
            }
        }
    }

    if add_generation_prompt {
        if effort == ReasoningEffort::NoThink {
            push_qwen_seg_coalesced(
                &mut segs,
                format!("{QWEN_IM_START}assistant\n{QWEN_THINK_OPEN}\n\n{QWEN_THINK_CLOSE}\n\n"),
                true,
            );
        } else {
            push_qwen_seg_coalesced(
                &mut segs,
                format!("{QWEN_IM_START}assistant\n{QWEN_THINK_OPEN}\n"),
                true,
            );
        }
    }
    segs
}

pub fn format_qwen35_prompt(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> String {
    let segs = build_qwen35_segments(messages, tools, effort, add_generation_prompt);
    let total_len: usize = segs.iter().map(|s| s.text.len()).sum();
    let mut out = String::with_capacity(total_len);
    for seg in segs {
        out.push_str(&seg.text);
    }
    out
}

fn push_qwen4_seg(segs: &mut Vec<Qwen4Segment>, text: impl Into<String>, allow_special: bool) {
    let text = text.into();
    if !text.is_empty() {
        segs.push(Qwen4Segment {
            text,
            allow_special,
        });
    }
}

pub fn build_qwen4_segments(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> Vec<Qwen4Segment> {
    let mut segs = Vec::new();
    let effort_str = match effort {
        ReasoningEffort::Max => "xhigh",
        ReasoningEffort::High | ReasoningEffort::Medium => "high",
        ReasoningEffort::Low => "low",
        ReasoningEffort::NoThink => "off",
    };
    let effort_msg = format!("Reasoning effort is set to {effort_str}.");
    push_qwen4_seg(&mut segs, format!("{QWEN_IM_START}system\n"), true);
    push_qwen4_seg(&mut segs, effort_msg, false);
    if !tools.is_empty() {
        push_qwen4_seg(&mut segs, "\n\n", true);
        push_qwen4_seg(
            &mut segs,
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
            true,
        );
        for t in tools {
            let schema = format!(
                "{{\"type\":\"function\",\"function\":{{\"name\":{},\"description\":{},\"parameters\":{}}}}}",
                json_escape(&t.name),
                json_escape(&t.description),
                if t.parameters_json.is_empty() {
                    "{}"
                } else {
                    &t.parameters_json
                },
            );
            push_qwen4_seg(&mut segs, schema, false);
            push_qwen4_seg(&mut segs, "\n", true);
        }
        push_qwen4_seg(
            &mut segs,
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
            true,
        );
        push_qwen4_seg(&mut segs, format!("{QWEN_TOOL_CALL_OPEN}\n"), true);
        push_qwen4_seg(
            &mut segs,
            "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
            false,
        );
        push_qwen4_seg(&mut segs, QWEN_TOOL_CALL_CLOSE, true);
    }
    push_qwen4_seg(&mut segs, format!("{QWEN_IM_END}\n"), true);

    for m in messages {
        match m.role.as_str() {
            "system" | "developer" => {
                push_qwen4_seg(&mut segs, format!("{QWEN_IM_START}system\n"), true);
                push_qwen4_seg(&mut segs, m.content.as_str(), false);
                push_qwen4_seg(&mut segs, format!("{QWEN_IM_END}\n"), true);
            }
            "user" => {
                push_qwen4_seg(&mut segs, format!("{QWEN_IM_START}user\n"), true);
                push_qwen4_seg(&mut segs, m.content.as_str(), false);
                push_qwen4_seg(&mut segs, format!("{QWEN_IM_END}\n"), true);
            }
            "tool" => {
                push_qwen4_seg(&mut segs, format!("{QWEN_IM_START}tool\n"), true);
                push_qwen4_seg(&mut segs, m.content.as_str(), false);
                push_qwen4_seg(&mut segs, format!("\n{QWEN_IM_END}\n"), true);
            }
            "assistant" => {
                push_qwen4_seg(&mut segs, format!("{QWEN_IM_START}assistant\n"), true);
                let rc = m.reasoning_content.as_deref().unwrap_or("").trim();
                push_qwen4_seg(&mut segs, QWEN_THINK_OPEN, true);
                push_qwen4_seg(&mut segs, rc, false);
                push_qwen4_seg(&mut segs, QWEN_THINK_CLOSE, true);
                let content = m.content.trim();
                push_qwen4_seg(&mut segs, content, false);
                for tc in &m.tool_calls {
                    push_qwen4_seg(&mut segs, format!("{QWEN_TOOL_CALL_OPEN}\n"), true);
                    let mut body = String::new();
                    push_qwen_tool_call_body(&mut body, tc);
                    push_qwen4_seg(&mut segs, body, false);
                    push_qwen4_seg(&mut segs, QWEN_TOOL_CALL_CLOSE, true);
                }
                push_qwen4_seg(&mut segs, format!("{QWEN_IM_END}\n"), true);
            }
            other => {
                push_qwen4_seg(&mut segs, format!("{QWEN_IM_START}{other}\n"), true);
                push_qwen4_seg(&mut segs, m.content.as_str(), false);
                push_qwen4_seg(&mut segs, format!("{QWEN_IM_END}\n"), true);
            }
        }
    }

    if add_generation_prompt {
        push_qwen4_seg(&mut segs, format!("{QWEN_IM_START}assistant\n"), true);
        push_qwen4_seg(&mut segs, QWEN_THINK_OPEN, true);
        if effort == ReasoningEffort::NoThink {
            push_qwen4_seg(&mut segs, QWEN_THINK_CLOSE, true);
        }
    }
    segs
}

pub fn format_qwen4_prompt(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> String {
    let segs = build_qwen4_segments(messages, tools, effort, add_generation_prompt);
    let total_len: usize = segs.iter().map(|s| s.text.len()).sum();
    let mut out = String::with_capacity(total_len);
    for seg in segs {
        out.push_str(&seg.text);
    }
    out
}

fn push_glm4_tool_call_segments(segs: &mut Vec<Qwen4Segment>, tc: &ToolCall) {
    push_qwen_seg_coalesced(segs, GLM4_TOOL_CALL_OPEN, true);
    push_qwen_seg_coalesced(segs, tc.name.as_str(), false);
    if let Some(ordered) = parse_json_object_ordered_raw(&tc.arguments_json) {
        for (k, raw_v) in ordered {
            push_qwen_seg_coalesced(segs, GLM4_ARG_KEY_OPEN, true);
            push_qwen_seg_coalesced(segs, k, false);
            push_qwen_seg_coalesced(segs, format!("{GLM4_ARG_KEY_CLOSE}{GLM4_ARG_VAL_OPEN}"), true);
            if raw_v.starts_with('"') {
                if let Ok(JVal::Str(s)) = parse_json(raw_v.as_bytes(), true) {
                    push_qwen_seg_coalesced(segs, s, false);
                } else {
                    push_qwen_seg_coalesced(segs, raw_v, false);
                }
            } else {
                push_qwen_seg_coalesced(segs, raw_v, false);
            }
            push_qwen_seg_coalesced(segs, GLM4_ARG_VAL_CLOSE, true);
        }
    } else if let Ok(JVal::Obj(args)) = parse_json(tc.arguments_json.as_bytes(), true) {
        for (k, v) in args {
            push_qwen_seg_coalesced(segs, GLM4_ARG_KEY_OPEN, true);
            push_qwen_seg_coalesced(segs, k, false);
            push_qwen_seg_coalesced(segs, format!("{GLM4_ARG_KEY_CLOSE}{GLM4_ARG_VAL_OPEN}"), true);
            let val_s = match v {
                JVal::Str(s) => s,
                JVal::Int(n) => n.to_string(),
                JVal::Float(f) => f.to_string(),
                JVal::Bool(b) => if b { "true" } else { "false" }.to_string(),
                JVal::Null => "null".to_string(),
                other => jval_to_json(&other),
            };
            push_qwen_seg_coalesced(segs, val_s, false);
            push_qwen_seg_coalesced(segs, GLM4_ARG_VAL_CLOSE, true);
        }
    }
    push_qwen_seg_coalesced(segs, GLM4_TOOL_CALL_CLOSE, true);
}

pub fn build_glm4_segments(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> Vec<Qwen4Segment> {
    let mut segs = Vec::new();
    push_qwen_seg_coalesced(&mut segs, format!("{GLM4_GMASK}{GLM4_SOP}"), true);

    let mut num_sys = 0usize;
    let mut merged_system = String::new();
    for m in messages {
        if m.role == "system" || m.role == "developer" {
            let trimmed = m.content.trim();
            if !trimmed.is_empty() {
                if !merged_system.is_empty() {
                    merged_system.push('\n');
                }
                merged_system.push_str(trimmed);
            }
            num_sys += 1;
        } else {
            break;
        }
    }

    let effort_hdr = match effort {
        ReasoningEffort::Max => Some("Reasoning Effort: Max"),
        ReasoningEffort::High => Some("Reasoning Effort: High"),
        ReasoningEffort::Low => Some("Reasoning Effort: Low"),
        ReasoningEffort::Medium | ReasoningEffort::NoThink => None,
    };

    if effort_hdr.is_some() || !merged_system.is_empty() || !tools.is_empty() {
        push_qwen_seg_coalesced(&mut segs, GLM4_TOK_SYS, true);
        let mut need_sep = false;
        if let Some(hdr) = effort_hdr {
            push_qwen_seg_coalesced(&mut segs, hdr, false);
            need_sep = true;
        }
        if !merged_system.is_empty() {
            if need_sep {
                push_qwen_seg_coalesced(&mut segs, "\n\n", true);
            }
            push_qwen_seg_coalesced(&mut segs, merged_system.as_str(), false);
            need_sep = true;
        }
        if !tools.is_empty() {
            if need_sep {
                push_qwen_seg_coalesced(&mut segs, "\n\n", true);
            }
            push_qwen_seg_coalesced(
                &mut segs,
                "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
                true,
            );
            for t in tools {
                let schema = format!(
                    "{{\"type\":\"function\",\"function\":{{\"name\":{},\"description\":{},\"parameters\":{}}}}}",
                    json_escape(&t.name),
                    json_escape(&t.description),
                    if t.parameters_json.is_empty() {
                        "{}"
                    } else {
                        &t.parameters_json
                    },
                );
                push_qwen_seg_coalesced(&mut segs, schema, false);
                push_qwen_seg_coalesced(&mut segs, "\n", true);
            }
            push_qwen_seg_coalesced(
                &mut segs,
                "</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n",
                true,
            );
            push_qwen_seg_coalesced(
                &mut segs,
                format!(
                    "{GLM4_TOOL_CALL_OPEN}{{function-name}}{GLM4_ARG_KEY_OPEN}{{arg-key-1}}{GLM4_ARG_KEY_CLOSE}{GLM4_ARG_VAL_OPEN}{{arg-value-1}}{GLM4_ARG_VAL_CLOSE}{GLM4_ARG_KEY_OPEN}{{arg-key-2}}{GLM4_ARG_KEY_CLOSE}{GLM4_ARG_VAL_OPEN}{{arg-value-2}}{GLM4_ARG_VAL_CLOSE}{GLM4_TOOL_CALL_CLOSE}"
                ),
                false,
            );
        }
    }

    let body = &messages[num_sys..];
    let last_user_idx = body.iter().rposition(|m| m.role == "user").unwrap_or(0);
    let keep_prev_thinking = !tools.is_empty();

    for (idx, m) in body.iter().enumerate() {
        match m.role.as_str() {
            "system" | "developer" => {
                push_qwen_seg_coalesced(&mut segs, GLM4_TOK_SYS, true);
                push_qwen_seg_coalesced(&mut segs, m.content.as_str(), false);
            }
            "user" => {
                push_qwen_seg_coalesced(&mut segs, GLM4_TOK_USER, true);
                push_qwen_seg_coalesced(&mut segs, m.content.as_str(), false);
            }
            "assistant" => {
                push_qwen_seg_coalesced(&mut segs, GLM4_TOK_ASST, true);
                let rc = m.reasoning_content.as_deref().unwrap_or("").trim();
                if !rc.is_empty() && (keep_prev_thinking || idx > last_user_idx) {
                    push_qwen_seg_coalesced(&mut segs, GLM4_THINK_OPEN, true);
                    push_qwen_seg_coalesced(&mut segs, rc, false);
                    push_qwen_seg_coalesced(&mut segs, GLM4_THINK_CLOSE, true);
                } else {
                    push_qwen_seg_coalesced(
                        &mut segs,
                        format!("{GLM4_THINK_OPEN}{GLM4_THINK_CLOSE}"),
                        true,
                    );
                }
                let content = m.content.trim();
                if !content.is_empty() {
                    push_qwen_seg_coalesced(&mut segs, content, false);
                }
                for tc in &m.tool_calls {
                    push_glm4_tool_call_segments(&mut segs, tc);
                }
            }
            "tool" => {
                push_qwen_seg_coalesced(
                    &mut segs,
                    format!("{GLM4_TOK_OBS}{GLM4_TOOL_RESP_OPEN}"),
                    true,
                );
                push_qwen_seg_coalesced(&mut segs, m.content.as_str(), false);
                push_qwen_seg_coalesced(&mut segs, GLM4_TOOL_RESP_CLOSE, true);
            }
            _ => {
                push_qwen_seg_coalesced(&mut segs, GLM4_TOK_USER, true);
                push_qwen_seg_coalesced(&mut segs, m.content.as_str(), false);
            }
        }
    }

    if add_generation_prompt {
        if effort == ReasoningEffort::NoThink {
            push_qwen_seg_coalesced(
                &mut segs,
                format!("{GLM4_TOK_ASST}{GLM4_THINK_OPEN}{GLM4_THINK_CLOSE}"),
                true,
            );
        } else {
            push_qwen_seg_coalesced(
                &mut segs,
                format!("{GLM4_TOK_ASST}{GLM4_THINK_OPEN}"),
                true,
            );
        }
    }
    segs
}

pub fn format_glm4_prompt(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> String {
    let segs = build_glm4_segments(messages, tools, effort, add_generation_prompt);
    let total_len: usize = segs.iter().map(|s| s.text.len()).sum();
    let mut out = String::with_capacity(total_len);
    for seg in segs {
        out.push_str(&seg.text);
    }
    out
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_schema_key_rank(k: &str) -> u8 {
    match k {
        "type" => 0,
        "name" => 1,
        "description" => 2,
        "properties" => 3,
        "items" => 4,
        "enum" => 5,
        "required" => 6,
        _ => 7,
    }
}

pub fn jval_to_json(v: &JVal) -> String {
    match v {
        JVal::Null => "null".to_string(),
        JVal::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        JVal::Int(n) => n.to_string(),
        JVal::Float(f) => format!("{f}"),
        JVal::Str(s) => json_escape(s),
        JVal::Arr(arr) => {
            let items: Vec<String> = arr.iter().map(jval_to_json).collect();
            format!("[{}]", items.join(","))
        }
        JVal::Obj(map) => {
            let mut entries: Vec<(&String, &JVal)> = map.iter().collect();
            entries.sort_by(|(ka, _), (kb, _)| {
                json_schema_key_rank(ka)
                    .cmp(&json_schema_key_rank(kb))
                    .then_with(|| ka.cmp(kb))
            });
            let items: Vec<String> = entries
                .into_iter()
                .map(|(k, val)| format!("{}:{}", json_escape(k), jval_to_json(val)))
                .collect();
            format!("{{{}}}", items.join(","))
        }
    }
}

fn to_tekken_inputs(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: ReasoningEffort,
) -> (
    Vec<ti_nemochonk::tokenizer_tekken::TekkenChatMessage>,
    Vec<ti_nemochonk::tokenizer_tekken::TekkenToolSpec>,
    ti_nemochonk::tokenizer_tekken::TekkenModelSettings,
) {
    let t_msgs = messages
        .iter()
        .map(|m| ti_nemochonk::tokenizer_tekken::TekkenChatMessage {
            role: m.role.clone(),
            content: m.content.clone(),
            reasoning_content: m.reasoning_content.clone(),
            tool_calls: m
                .tool_calls
                .iter()
                .map(|tc| ti_nemochonk::tokenizer_tekken::TekkenToolCall {
                    id: tc.id.clone(),
                    name: tc.name.clone(),
                    arguments_json: tc.arguments_json.clone(),
                })
                .collect(),
            tool_call_id: None,
        })
        .collect();
    let t_tools = tools
        .iter()
        .map(|t| ti_nemochonk::tokenizer_tekken::TekkenToolSpec {
            name: t.name.clone(),
            description: t.description.clone(),
            parameters_json: t.parameters_json.clone(),
        })
        .collect();
    let t_effort = match effort {
        ReasoningEffort::Low => ti_nemochonk::tokenizer_tekken::TekkenReasoningEffort::Low,
        ReasoningEffort::Medium => ti_nemochonk::tokenizer_tekken::TekkenReasoningEffort::Medium,
        ReasoningEffort::High => ti_nemochonk::tokenizer_tekken::TekkenReasoningEffort::High,
        ReasoningEffort::Max => ti_nemochonk::tokenizer_tekken::TekkenReasoningEffort::Max,
        ReasoningEffort::NoThink => ti_nemochonk::tokenizer_tekken::TekkenReasoningEffort::None,
    };
    let settings = ti_nemochonk::tokenizer_tekken::TekkenModelSettings {
        reasoning_effort: t_effort,
        json_schema: None,
    };
    (t_msgs, t_tools, settings)
}

pub fn build_nemochonk_segments(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> Vec<Qwen4Segment> {
    let (t_msgs, t_tools, settings) = to_tekken_inputs(messages, tools, effort);
    ti_nemochonk::tokenizer_tekken::build_nemochonk_segments(
        &t_msgs,
        &t_tools,
        &settings,
        add_generation_prompt,
    )
    .into_iter()
    .map(|seg| Qwen4Segment {
        text: seg.text,
        allow_special: seg.allow_special,
    })
    .collect()
}

pub fn format_nemochonk_prompt(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> String {
    let (t_msgs, t_tools, settings) = to_tekken_inputs(messages, tools, effort);
    ti_nemochonk::tokenizer_tekken::format_nemochonk_prompt(
        &t_msgs,
        &t_tools,
        &settings,
        add_generation_prompt,
    )
}

fn to_muse_inputs(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> (
    Vec<ti_muse::tokenizer_gpt4o::MuseChatMessage>,
    Vec<ti_muse::tokenizer_gpt4o::MuseToolDef>,
    ti_muse::tokenizer_gpt4o::MuseChatTemplateOptions,
) {
    let m_msgs = messages
        .iter()
        .map(|m| ti_muse::tokenizer_gpt4o::MuseChatMessage {
            role: m.role.clone(),
            content: m.content.clone(),
            reasoning_content: m.reasoning_content.clone(),
            name: None,
            tool_call_id: None,
            tool_calls: m
                .tool_calls
                .iter()
                .map(|tc| ti_muse::tokenizer_gpt4o::MuseToolCall {
                    id: tc.id.clone(),
                    name: tc.name.clone(),
                    arguments_json: tc.arguments_json.clone(),
                })
                .collect(),
        })
        .collect();
    let m_tools = tools
        .iter()
        .map(|t| ti_muse::tokenizer_gpt4o::MuseToolDef {
            name: t.name.clone(),
            description: t.description.clone(),
            parameters_json: t.parameters_json.clone(),
        })
        .collect();
    let m_effort = match effort {
        ReasoningEffort::NoThink | ReasoningEffort::Low => {
            ti_muse::tokenizer_gpt4o::MuseReasoningEffort::Low
        }
        ReasoningEffort::Medium => ti_muse::tokenizer_gpt4o::MuseReasoningEffort::Medium,
        ReasoningEffort::High => ti_muse::tokenizer_gpt4o::MuseReasoningEffort::High,
        ReasoningEffort::Max => ti_muse::tokenizer_gpt4o::MuseReasoningEffort::XHigh,
    };
    let opts = ti_muse::tokenizer_gpt4o::MuseChatTemplateOptions {
        reasoning_effort: m_effort,
        add_generation_prompt,
        ..ti_muse::tokenizer_gpt4o::MuseChatTemplateOptions::default()
    };
    (m_msgs, m_tools, opts)
}

pub fn format_muse_prompt(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> String {
    let (m_msgs, m_tools, opts) = to_muse_inputs(messages, tools, effort, add_generation_prompt);
    let mut prompt = ti_muse::tokenizer_gpt4o::render_muse_chat_prompt(&m_msgs, &m_tools, &opts);
    if add_generation_prompt && effort == ReasoningEffort::NoThink && tools.is_empty() {
        prompt.push_str(" to=user");
        prompt.push_str(ti_muse::tokenizer_gpt4o::MUSE_MESSAGE_STR);
    }
    prompt
}

pub fn build_muse_segments(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> Vec<Qwen4Segment> {
    let prompt = format_muse_prompt(messages, tools, effort, add_generation_prompt);
    vec![Qwen4Segment {
        text: prompt,
        allow_special: true,
    }]
}
