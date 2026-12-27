use std::collections::BTreeMap;

use ti_format::json::{parse_json, JVal};

use super::templates::{json_escape, jval_to_json};
use super::{
    Hy4TagSet, ToolCall, ToolSpec, DSV41_DSML_CALLS_CLOSE, DSV41_DSML_CALLS_OPEN,
    DSV41_DSML_INVOKE_CLOSE, DSV41_DSML_INVOKE_PREFIX, DSV41_DSML_PARAM_CLOSE,
    DSV41_DSML_PARAM_PREFIX, DSV41_THINK_CLOSE, DSV41_THINK_OPEN, GLM4_ARG_KEY_CLOSE,
    GLM4_ARG_KEY_OPEN, GLM4_ARG_VAL_CLOSE, GLM4_ARG_VAL_OPEN, GLM4_THINK_CLOSE, GLM4_THINK_OPEN,
    GLM4_TOOL_CALL_CLOSE, GLM4_TOOL_CALL_OPEN, HY4_TAGS_OPENSOURCE, QWEN_THINK_CLOSE,
    QWEN_THINK_OPEN, QWEN_TOOL_CALL_CLOSE, QWEN_TOOL_CALL_OPEN,
};

fn strip_single_leading_eol(s: &str) -> &str {
    if let Some(rest) = s.strip_prefix("\r\n") {
        rest
    } else if let Some(rest) = s.strip_prefix('\n') {
        rest
    } else {
        s
    }
}

fn strip_single_trailing_eol(s: &str) -> &str {
    if let Some(rest) = s.strip_suffix("\r\n") {
        rest
    } else if let Some(rest) = s.strip_suffix('\n') {
        rest
    } else {
        s
    }
}

const SCHEMA_TYPE_STRING: u8 = 1 << 0;
const SCHEMA_TYPE_INTEGER: u8 = 1 << 1;
const SCHEMA_TYPE_NUMBER: u8 = 1 << 2;
const SCHEMA_TYPE_BOOLEAN: u8 = 1 << 3;
const SCHEMA_TYPE_ARRAY: u8 = 1 << 4;
const SCHEMA_TYPE_OBJECT: u8 = 1 << 5;
const SCHEMA_TYPE_NULL: u8 = 1 << 6;

fn schema_type_bit(name: &str) -> u8 {
    match name {
        "string" => SCHEMA_TYPE_STRING,
        "integer" => SCHEMA_TYPE_INTEGER,
        "number" => SCHEMA_TYPE_NUMBER,
        "boolean" => SCHEMA_TYPE_BOOLEAN,
        "array" => SCHEMA_TYPE_ARRAY,
        "object" => SCHEMA_TYPE_OBJECT,
        "null" => SCHEMA_TYPE_NULL,
        _ => 0,
    }
}

fn declared_schema_type_mask(prop: &JVal, depth: usize) -> u8 {
    if depth >= 4 {
        return 0;
    }
    let mut mask = 0u8;
    if let Some(ty) = prop.get("type") {
        match ty {
            JVal::Str(s) => mask |= schema_type_bit(s),
            JVal::Arr(arr) => {
                for item in arr {
                    if let Ok(s) = item.as_str() {
                        mask |= schema_type_bit(s);
                    }
                }
            }
            _ => {}
        }
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(JVal::Arr(variants)) = prop.get(key) {
            for v in variants {
                mask |= declared_schema_type_mask(v, depth + 1);
            }
        }
    }
    mask
}

fn tool_declared_properties(tools: &[ToolSpec], name: &str) -> BTreeMap<String, u8> {
    let mut out = BTreeMap::new();
    let Some(spec) = tools.iter().find(|t| t.name == name) else {
        return out;
    };
    let Ok(root) = parse_json(spec.parameters_json.as_bytes(), true) else {
        return out;
    };
    let Some(JVal::Obj(props)) = root.get("properties") else {
        return out;
    };
    for (k, v) in props {
        out.insert(k.clone(), declared_schema_type_mask(v, 0));
    }
    out
}

fn coerce_xml_param_value(val_raw: &str, type_mask: u8) -> String {
    if type_mask == 0 {
        let is_valid_json_non_str = !val_raw.is_empty()
            && !val_raw.starts_with('"')
            && (val_raw.starts_with('{')
                || val_raw.starts_with('[')
                || val_raw == "true"
                || val_raw == "false"
                || val_raw == "null"
                || val_raw.parse::<f64>().is_ok())
            && parse_json(val_raw.as_bytes(), true).is_ok();
        return if is_valid_json_non_str {
            val_raw.to_string()
        } else {
            json_escape(val_raw)
        };
    }
    let trimmed = val_raw.trim();
    if (type_mask & SCHEMA_TYPE_NULL) != 0 && trimmed.eq_ignore_ascii_case("null") {
        return "null".to_string();
    }
    if (type_mask & SCHEMA_TYPE_BOOLEAN) != 0 {
        let pure_bool =
            (type_mask & (SCHEMA_TYPE_INTEGER | SCHEMA_TYPE_NUMBER | SCHEMA_TYPE_STRING)) == 0;
        if trimmed.eq_ignore_ascii_case("true") || (pure_bool && trimmed == "1") {
            return "true".to_string();
        }
        if trimmed.eq_ignore_ascii_case("false") || (pure_bool && trimmed == "0") {
            return "false".to_string();
        }
    }
    if (type_mask & SCHEMA_TYPE_INTEGER) != 0 {
        if let Ok(n) = trimmed.parse::<i64>() {
            return n.to_string();
        }
        if let Ok(f) = trimmed.parse::<f64>() {
            if f.is_finite() && f.fract() == 0.0 && f >= (i64::MIN as f64) && f <= (i64::MAX as f64)
            {
                return (f as i64).to_string();
            }
        }
    }
    if (type_mask & SCHEMA_TYPE_NUMBER) != 0 {
        if let Ok(f) = trimmed.parse::<f64>() {
            if f.is_finite() {
                if parse_json(trimmed.as_bytes(), true).is_ok() {
                    return trimmed.to_string();
                }
                return format!("{f}");
            }
        }
    }
    if (type_mask & (SCHEMA_TYPE_ARRAY | SCHEMA_TYPE_OBJECT)) != 0 {
        if let Ok(parsed) = parse_json(trimmed.as_bytes(), true) {
            let matches_arr =
                (type_mask & SCHEMA_TYPE_ARRAY) != 0 && matches!(parsed, JVal::Arr(_));
            let matches_obj =
                (type_mask & SCHEMA_TYPE_OBJECT) != 0 && matches!(parsed, JVal::Obj(_));
            if matches_arr || matches_obj {
                return trimmed.to_string();
            }
        }
    }
    json_escape(val_raw)
}

pub(super) fn parse_qwen_tool_call_block_with_tools(block: &str, seq: usize, tools: &[ToolSpec]) -> ToolCall {
    let trimmed = block.trim();
    if trimmed.starts_with('{') {
        if let Ok(JVal::Obj(obj)) = parse_json(trimmed.as_bytes(), true) {
            let name = obj
                .get("name")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("unknown")
                .to_string();
            let args_json = match obj.get("arguments") {
                Some(JVal::Str(s)) => s.clone(),
                Some(v) => jval_to_json(v),
                None => "{}".to_string(),
            };
            return ToolCall {
                id: format!("call_{seq}"),
                name,
                arguments_json: args_json,
            };
        }
    }
    let Some(fn_rel) = block.find("<function=") else {
        return ToolCall {
            id: format!("call_{seq}"),
            name: "unknown".to_string(),
            arguments_json: "{}".to_string(),
        };
    };
    let fn_name_start = fn_rel + "<function=".len();
    let Some(fn_gt_rel) = block[fn_name_start..].find('>') else {
        return ToolCall {
            id: format!("call_{seq}"),
            name: "unknown".to_string(),
            arguments_json: "{}".to_string(),
        };
    };
    let name = block[fn_name_start..fn_name_start + fn_gt_rel]
        .trim()
        .to_string();
    let body_start = fn_name_start + fn_gt_rel + 1;
    let body_end = block[body_start..]
        .find("</function>")
        .map(|rel| body_start + rel)
        .unwrap_or(block.len());
    let fn_body = &block[body_start..body_end];
    let declared_props = tool_declared_properties(tools, &name);

    let body_trimmed = fn_body.trim();
    if !fn_body.contains("<parameter=") && body_trimmed.starts_with('{') {
        if let Ok(JVal::Obj(_)) = parse_json(body_trimmed.as_bytes(), true) {
            return ToolCall {
                id: format!("call_{seq}"),
                name: if name.is_empty() {
                    "unknown".to_string()
                } else {
                    name
                },
                arguments_json: body_trimmed.to_string(),
            };
        }
    }

    let mut parsed_pairs: Vec<(String, String)> = Vec::new();
    let mut cur = 0usize;
    while let Some(p_rel) = fn_body[cur..].find("<parameter=") {
        let k_start = cur + p_rel + "<parameter=".len();
        let Some(k_gt_rel) = fn_body[k_start..].find('>') else {
            break;
        };
        let key = fn_body[k_start..k_start + k_gt_rel].trim();
        let v_start = k_start + k_gt_rel + 1;
        let (raw_inner, next_cur) = if let Some(v_end_rel) = fn_body[v_start..].find("</parameter>")
        {
            (
                &fn_body[v_start..v_start + v_end_rel],
                v_start + v_end_rel + "</parameter>".len(),
            )
        } else if let Some(next_p) = fn_body[v_start..].find("<parameter=") {
            (&fn_body[v_start..v_start + next_p], v_start + next_p)
        } else {
            (&fn_body[v_start..], fn_body.len())
        };
        let val_raw = strip_single_trailing_eol(strip_single_leading_eol(raw_inner));
        let type_mask = declared_props.get(key).copied().unwrap_or(0);
        let val_json = coerce_xml_param_value(val_raw, type_mask);
        parsed_pairs.push((key.to_string(), val_json));
        cur = next_cur;
    }

    if parsed_pairs.len() == 1
        && parsed_pairs[0].0 == "arguments"
        && !declared_props.contains_key("arguments")
    {
        let inner = parsed_pairs[0].1.trim();
        if inner.starts_with('{') {
            if let Ok(JVal::Obj(_)) = parse_json(inner.as_bytes(), true) {
                return ToolCall {
                    id: format!("call_{seq}"),
                    name: if name.is_empty() {
                        "unknown".to_string()
                    } else {
                        name
                    },
                    arguments_json: inner.to_string(),
                };
            }
        }
    }

    let args: Vec<String> = parsed_pairs
        .into_iter()
        .map(|(k, v)| format!("{}:{v}", json_escape(&k)))
        .collect();

    ToolCall {
        id: format!("call_{seq}"),
        name: if name.is_empty() {
            "unknown".to_string()
        } else {
            name
        },
        arguments_json: format!("{{{}}}", args.join(",")),
    }
}

fn sanitize_tool_name(raw: &str) -> String {
    let mut s = raw.trim();
    if let Some(lt) = s.find('<') {
        s = s[..lt].trim();
    }
    if let Some(gt) = s.find('>') {
        s = s[..gt].trim();
    }
    let s = s.trim_matches(|c: char| {
        c.is_whitespace() || c == '`' || c == '"' || c == '\'' || c == '/'
    });
    if s.is_empty() {
        "unknown".to_string()
    } else {
        s.to_string()
    }
}

fn is_valid_xml_tag_name(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.')
}

fn parse_direct_xml_params(body: &str, declared_props: &BTreeMap<String, u8>) -> Vec<String> {
    let mut args = Vec::new();
    let mut cur = 0usize;
    while cur < body.len() {
        let Some(lt_rel) = body[cur..].find('<') else {
            break;
        };
        let open_start = cur + lt_rel + 1;
        let Some(gt_rel) = body[open_start..].find('>') else {
            break;
        };
        let raw_tag = body[open_start..open_start + gt_rel].trim();
        let after_open = open_start + gt_rel + 1;
        if raw_tag.is_empty()
            || raw_tag.starts_with('/')
            || raw_tag.ends_with('/')
            || raw_tag.contains('<')
        {
            cur = after_open;
            continue;
        }
        let (key, close_tag) = if let Some(rest) = raw_tag.strip_prefix("parameter=") {
            (rest.trim(), "</parameter>".to_string())
        } else {
            let k = raw_tag.split_whitespace().next().unwrap_or("");
            (k, format!("</{k}>"))
        };
        if !is_valid_xml_tag_name(key) {
            cur = after_open;
            continue;
        }
        let (raw_inner, next_cur) = if let Some(ce) = body[after_open..].find(&close_tag) {
            (
                &body[after_open..after_open + ce],
                after_open + ce + close_tag.len(),
            )
        } else if let Some(next_lt) = body[after_open..].find('<') {
            (&body[after_open..after_open + next_lt], after_open + next_lt)
        } else {
            (&body[after_open..], body.len())
        };
        let val_raw = strip_single_trailing_eol(strip_single_leading_eol(raw_inner));
        let type_mask = declared_props.get(key).copied().unwrap_or(0);
        let val_json = coerce_xml_param_value(val_raw, type_mask);
        args.push(format!("{}:{}", json_escape(key), val_json));
        cur = next_cur;
    }
    args
}

pub(super) fn parse_glm4_tool_call_block_with_tools(
    block: &str,
    seq: usize,
    tools: &[ToolSpec],
) -> ToolCall {
    let mut b = block.trim();
    while let Some(rest) = b.strip_prefix(GLM4_TOOL_CALL_OPEN) {
        b = rest.trim();
    }
    while let Some(rest) = b.strip_suffix(GLM4_TOOL_CALL_CLOSE) {
        b = rest.trim();
    }
    if b.starts_with('{') {
        if let Ok(JVal::Obj(obj)) = parse_json(b.as_bytes(), true) {
            let raw_name = obj
                .get("name")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("unknown");
            let name = sanitize_tool_name(raw_name);
            let args_json = match obj.get("arguments") {
                Some(JVal::Str(s)) => s.clone(),
                Some(v) => jval_to_json(v),
                None => "{}".to_string(),
            };
            return ToolCall {
                id: format!("call_{seq}"),
                name,
                arguments_json: args_json,
            };
        }
    }
    if b.contains("<function=") && !b.contains(GLM4_ARG_KEY_OPEN) {
        return parse_qwen_tool_call_block_with_tools(b, seq, tools);
    }
    if b.contains(GLM4_ARG_KEY_OPEN) {
        let first_key = b.find(GLM4_ARG_KEY_OPEN).unwrap_or(b.len());
        let name = sanitize_tool_name(&b[..first_key]);
        let declared_props = tool_declared_properties(tools, &name);
        let mut args = Vec::new();
        let mut cur = first_key;
        while let Some(ks) = b[cur..].find(GLM4_ARG_KEY_OPEN) {
            let k_start = cur + ks + GLM4_ARG_KEY_OPEN.len();
            let Some(ke) = b[k_start..].find(GLM4_ARG_KEY_CLOSE) else {
                break;
            };
            let key = b[k_start..k_start + ke].trim();
            let after_k = k_start + ke + GLM4_ARG_KEY_CLOSE.len();
            let Some(vs) = b[after_k..].find(GLM4_ARG_VAL_OPEN) else {
                break;
            };
            let v_start = after_k + vs + GLM4_ARG_VAL_OPEN.len();
            let (raw_inner, next_cur) = if let Some(ve) = b[v_start..].find(GLM4_ARG_VAL_CLOSE) {
                (
                    &b[v_start..v_start + ve],
                    v_start + ve + GLM4_ARG_VAL_CLOSE.len(),
                )
            } else if let Some(next_k) = b[v_start..].find(GLM4_ARG_KEY_OPEN) {
                (&b[v_start..v_start + next_k], v_start + next_k)
            } else {
                (&b[v_start..], b.len())
            };
            let val_raw = strip_single_trailing_eol(strip_single_leading_eol(raw_inner));
            let type_mask = declared_props.get(key).copied().unwrap_or(0);
            let val_json = coerce_xml_param_value(val_raw, type_mask);
            args.push(format!("{}:{}", json_escape(key), val_json));
            cur = next_cur;
        }
        return ToolCall {
            id: format!("call_{seq}"),
            name,
            arguments_json: format!("{{{}}}", args.join(",")),
        };
    }
    if let Some(first_lt) = b.find('<') {
        let prefix = b[..first_lt].trim();
        let (name, param_body) = if !prefix.is_empty() {
            (sanitize_tool_name(prefix), &b[first_lt..])
        } else if let Some(gt_rel) = b[first_lt + 1..].find('>') {
            let raw_tag = b[first_lt + 1..first_lt + 1 + gt_rel].trim();
            let tag_name = raw_tag
                .trim_start_matches('/')
                .trim_end_matches('/')
                .split_whitespace()
                .next()
                .unwrap_or("");
            let after_open = first_lt + 1 + gt_rel + 1;
            let close_tag = format!("</{tag_name}>");
            let inner = if let Some(ce) = b[after_open..].find(&close_tag) {
                &b[after_open..after_open + ce]
            } else {
                &b[after_open..]
            };
            (sanitize_tool_name(tag_name), inner)
        } else {
            ("unknown".to_string(), "")
        };
        let body_trimmed = param_body.trim();
        if body_trimmed.starts_with('{') {
            if let Ok(JVal::Obj(_)) = parse_json(body_trimmed.as_bytes(), true) {
                return ToolCall {
                    id: format!("call_{seq}"),
                    name,
                    arguments_json: body_trimmed.to_string(),
                };
            }
        }
        let declared_props = tool_declared_properties(tools, &name);
        let args = parse_direct_xml_params(param_body, &declared_props);
        return ToolCall {
            id: format!("call_{seq}"),
            name,
            arguments_json: format!("{{{}}}", args.join(",")),
        };
    }
    if let Some(brace) = b.find('{') {
        let body_trimmed = b[brace..].trim();
        if let Ok(JVal::Obj(_)) = parse_json(body_trimmed.as_bytes(), true) {
            return ToolCall {
                id: format!("call_{seq}"),
                name: sanitize_tool_name(&b[..brace]),
                arguments_json: body_trimmed.to_string(),
            };
        }
    }
    ToolCall {
        id: format!("call_{seq}"),
        name: sanitize_tool_name(b),
        arguments_json: "{}".to_string(),
    }
}

pub fn parse_glm4_completion(raw: &str, started_in_think: bool) -> ParsedCompletion {
    parse_glm4_completion_with_tools(raw, started_in_think, &[])
}

pub fn parse_glm4_completion_with_tools(
    raw: &str,
    started_in_think: bool,
    tools: &[ToolSpec],
) -> ParsedCompletion {
    let mut out = ParsedCompletion::default();
    let work = raw.strip_prefix(GLM4_THINK_OPEN).unwrap_or(raw);
    let after_think = if started_in_think || raw.contains(GLM4_THINK_OPEN) {
        if let Some((think, rest)) = work.split_once(GLM4_THINK_CLOSE) {
            out.reasoning_content = think.trim_matches('\n').to_string();
            rest
        } else {
            out.reasoning_content = work.trim_matches('\n').to_string();
            ""
        }
    } else {
        work.strip_prefix(GLM4_THINK_CLOSE).unwrap_or(work)
    };

    let mut pos = 0usize;
    let mut text_buf = String::new();
    let mut call_seq = 0usize;
    while let Some(rel) = after_think[pos..].find(GLM4_TOOL_CALL_OPEN) {
        text_buf.push_str(&after_think[pos..pos + rel]);
        let call_start = pos + rel + GLM4_TOOL_CALL_OPEN.len();
        if let Some(end_rel) = after_think[call_start..].find(GLM4_TOOL_CALL_CLOSE) {
            let block = &after_think[call_start..call_start + end_rel];
            call_seq += 1;
            out.tool_calls
                .push(parse_glm4_tool_call_block_with_tools(block, call_seq, tools));
            pos = call_start + end_rel + GLM4_TOOL_CALL_CLOSE.len();
        } else {
            text_buf.push_str(&after_think[pos + rel..]);
            pos = after_think.len();
            break;
        }
    }
    text_buf.push_str(&after_think[pos..]);
    out.content = text_buf.trim().to_string();
    out
}

pub fn parse_qwen_completion(raw: &str, started_in_think: bool) -> ParsedCompletion {
    parse_qwen_completion_with_tools(raw, started_in_think, &[])
}

pub fn parse_qwen_completion_with_tools(
    raw: &str,
    started_in_think: bool,
    tools: &[ToolSpec],
) -> ParsedCompletion {
    let mut out = ParsedCompletion::default();
    let work = raw.strip_prefix(QWEN_THINK_OPEN).unwrap_or(raw);
    let after_think = if started_in_think || raw.contains(QWEN_THINK_OPEN) {
        if let Some((think, rest)) = work.split_once(QWEN_THINK_CLOSE) {
            out.reasoning_content = think.trim_matches('\n').to_string();
            rest
        } else {
            out.reasoning_content = work.trim_matches('\n').to_string();
            ""
        }
    } else {
        work.strip_prefix(QWEN_THINK_CLOSE).unwrap_or(work)
    };

    let mut pos = 0usize;
    let mut text_buf = String::new();
    let mut call_seq = 0usize;
    while let Some(rel) = after_think[pos..].find(QWEN_TOOL_CALL_OPEN) {
        text_buf.push_str(&after_think[pos..pos + rel]);
        let call_start = pos + rel + QWEN_TOOL_CALL_OPEN.len();
        if let Some(end_rel) = after_think[call_start..].find(QWEN_TOOL_CALL_CLOSE) {
            let block = &after_think[call_start..call_start + end_rel];
            call_seq += 1;
            out.tool_calls
                .push(parse_qwen_tool_call_block_with_tools(block, call_seq, tools));
            pos = call_start + end_rel + QWEN_TOOL_CALL_CLOSE.len();
        } else {
            text_buf.push_str(&after_think[pos + rel..]);
            pos = after_think.len();
            break;
        }
    }
    text_buf.push_str(&after_think[pos..]);
    out.content = text_buf.trim().to_string();
    out
}

fn extract_xml_attr<'a>(tag: &'a str, attr: &str) -> Option<&'a str> {
    let needle = format!("{attr}=\"");
    let start = tag.find(&needle)? + needle.len();
    let end = tag[start..].find('"')?;
    Some(&tag[start..start + end])
}

pub fn parse_dsv41_completion(raw: &str, started_in_think: bool) -> ParsedCompletion {
    let mut out = ParsedCompletion::default();
    let work = raw.strip_prefix(DSV41_THINK_OPEN).unwrap_or(raw);
    let after_think = if started_in_think || raw.contains(DSV41_THINK_OPEN) {
        if let Some((think, rest)) = work.split_once(DSV41_THINK_CLOSE) {
            out.reasoning_content = think.trim_matches('\n').to_string();
            rest
        } else {
            out.reasoning_content = work.to_string();
            ""
        }
    } else {
        work.strip_prefix(DSV41_THINK_CLOSE).unwrap_or(work)
    };

    let mut pos = 0usize;
    let mut text_buf = String::new();
    let mut call_seq = 0usize;
    while let Some(rel) = after_think[pos..].find(DSV41_DSML_CALLS_OPEN) {
        text_buf.push_str(&after_think[pos..pos + rel]);
        let calls_start = pos + rel + DSV41_DSML_CALLS_OPEN.len();
        let Some(calls_end_rel) = after_think[calls_start..].find(DSV41_DSML_CALLS_CLOSE) else {
            text_buf.push_str(&after_think[pos + rel..]);
            pos = after_think.len();
            break;
        };
        let calls_body = &after_think[calls_start..calls_start + calls_end_rel];
        let mut ipos = 0usize;
        while let Some(irel) = calls_body[ipos..].find(DSV41_DSML_INVOKE_PREFIX) {
            let tag_start = ipos + irel;
            let Some(gt) = calls_body[tag_start..].find('>') else {
                break;
            };
            let open_tag = &calls_body[tag_start..tag_start + gt];
            let name = extract_xml_attr(open_tag, "name")
                .unwrap_or("unknown")
                .to_string();
            let body_start = tag_start + gt + 1;
            let Some(end_rel) = calls_body[body_start..].find(DSV41_DSML_INVOKE_CLOSE) else {
                break;
            };
            let inv_body = &calls_body[body_start..body_start + end_rel];
            let mut args = Vec::new();
            let mut ppos = 0usize;
            while let Some(prel) = inv_body[ppos..].find(DSV41_DSML_PARAM_PREFIX) {
                let pt_start = ppos + prel;
                let Some(pgt) = inv_body[pt_start..].find('>') else {
                    break;
                };
                let ptag = &inv_body[pt_start..pt_start + pgt];
                let pname = extract_xml_attr(ptag, "name").unwrap_or("arg");
                let is_str = extract_xml_attr(ptag, "string").unwrap_or("true") == "true";
                let pv_start = pt_start + pgt + 1;
                let Some(pv_end) = inv_body[pv_start..].find(DSV41_DSML_PARAM_CLOSE) else {
                    break;
                };
                let raw_val = &inv_body[pv_start..pv_start + pv_end];
                let val_json = if is_str {
                    json_escape(raw_val)
                } else {
                    let tr = raw_val.trim();
                    if tr.is_empty() {
                        "null".to_string()
                    } else {
                        tr.to_string()
                    }
                };
                args.push(format!("{}:{}", json_escape(pname), val_json));
                ppos = pv_start + pv_end + DSV41_DSML_PARAM_CLOSE.len();
            }
            call_seq += 1;
            out.tool_calls.push(ToolCall {
                id: format!("call_{call_seq}"),
                name,
                arguments_json: format!("{{{}}}", args.join(",")),
            });
            ipos = body_start + end_rel + DSV41_DSML_INVOKE_CLOSE.len();
        }
        pos = calls_start + calls_end_rel + DSV41_DSML_CALLS_CLOSE.len();
    }
    text_buf.push_str(&after_think[pos..]);
    out.content = text_buf.trim().to_string();
    out
}

#[derive(Clone, Debug, Default)]
pub struct ParsedCompletion {
    pub reasoning_content: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
}

pub fn parse_assistant_completion(raw: &str, started_in_think: bool) -> ParsedCompletion {
    parse_assistant_completion_with_tags(raw, started_in_think, &HY4_TAGS_OPENSOURCE)
}

pub fn parse_assistant_completion_with_tags(
    raw: &str,
    started_in_think: bool,
    tags: &Hy4TagSet,
) -> ParsedCompletion {
    let mut out = ParsedCompletion::default();
    let work = if let Some(rest) = raw.strip_prefix(tags.think_open) {
        rest
    } else {
        raw
    };
    let after_think = if started_in_think || raw.contains(tags.think_open) {
        if let Some((think, rest)) = work.split_once(tags.think_close) {
            out.reasoning_content = think.trim_matches('\n').to_string();
            rest
        } else {
            out.reasoning_content = work.to_string();
            ""
        }
    } else {
        work
    };

    let cleaned = after_think
        .replace(tags.tool_calls_open, "")
        .replace(tags.tool_calls_close, "");

    let mut pos = 0usize;
    let mut text_buf = String::new();
    let mut call_seq = 0usize;
    while let Some(rel) = cleaned[pos..].find(tags.tool_call_open) {
        text_buf.push_str(&cleaned[pos..pos + rel]);
        let call_start = pos + rel + tags.tool_call_open.len();
        if let Some(end_rel) = cleaned[call_start..].find(tags.tool_call_close) {
            let block = &cleaned[call_start..call_start + end_rel];
            call_seq += 1;
            out.tool_calls
                .push(parse_tool_call_block_with_tags(block, call_seq, tags));
            pos = call_start + end_rel + tags.tool_call_close.len();
        } else {
            text_buf.push_str(&cleaned[pos + rel..]);
            pos = cleaned.len();
            break;
        }
    }
    text_buf.push_str(&cleaned[pos..]);
    let trimmed = text_buf.trim().to_string();
    out.content = trimmed;
    out
}

fn parse_tool_call_block_with_tags(block: &str, seq: usize, tags: &Hy4TagSet) -> ToolCall {
    let b = block.trim();
    if b.starts_with('{') {
        if let Ok(JVal::Obj(obj)) = parse_json(b.as_bytes(), true) {
            let name = obj
                .get("name")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("unknown")
                .to_string();
            let args_json = match obj.get("arguments") {
                Some(JVal::Str(s)) => s.clone(),
                Some(v) => jval_to_json(v),
                None => "{}".to_string(),
            };
            return ToolCall {
                id: format!("call_{seq}"),
                name,
                arguments_json: args_json,
            };
        }
    }
    let first_key = b.find(tags.arg_key_open).unwrap_or(b.len());
    let name = b[..first_key].trim().to_string();
    let mut args = Vec::new();
    let mut cur = first_key;
    while let Some(ks) = b[cur..].find(tags.arg_key_open) {
        let k_start = cur + ks + tags.arg_key_open.len();
        let Some(ke) = b[k_start..].find(tags.arg_key_close) else {
            break;
        };
        let key = b[k_start..k_start + ke].trim();
        let after_k = k_start + ke + tags.arg_key_close.len();
        let Some(vs) = b[after_k..].find(tags.arg_val_open) else {
            break;
        };
        let v_start = after_k + vs + tags.arg_val_open.len();
        let Some(ve) = b[v_start..].find(tags.arg_val_close) else {
            break;
        };
        let val_raw = b[v_start..v_start + ve].trim();
        let val_json = if val_raw.starts_with('{')
            || val_raw.starts_with('[')
            || val_raw == "true"
            || val_raw == "false"
            || val_raw == "null"
            || val_raw.parse::<f64>().is_ok()
        {
            val_raw.to_string()
        } else {
            json_escape(val_raw)
        };
        args.push(format!("{}:{}", json_escape(key), val_json));
        cur = v_start + ve + tags.arg_val_close.len();
    }
    ToolCall {
        id: format!("call_{seq}"),
        name: if name.is_empty() {
            "unknown".to_string()
        } else {
            name
        },
        arguments_json: format!("{{{}}}", args.join(",")),
    }
}

pub fn parse_nemochonk_completion_with_tools(
    raw: &str,
    started_in_think: bool,
    _tools: &[ToolSpec],
) -> ParsedCompletion {
    let parsed = ti_nemochonk::tokenizer_tekken::parse_nemochonk_completion(raw, started_in_think);
    ParsedCompletion {
        reasoning_content: parsed.reasoning_content,
        content: parsed.content,
        tool_calls: parsed
            .tool_calls
            .into_iter()
            .map(|tc| ToolCall {
                id: tc.id,
                name: tc.name,
                arguments_json: tc.arguments_json,
            })
            .collect(),
    }
}

fn coerce_muse_args_to_schema(args_json: &str, declared_props: &BTreeMap<String, u8>) -> String {
    let Ok(JVal::Obj(mut entries)) = parse_json(args_json.as_bytes(), true) else {
        return args_json.to_string();
    };
    if !declared_props.contains_key("arguments") && entries.len() == 1 {
        if let Some(val) = entries.get("arguments").cloned() {
            match val {
                JVal::Obj(inner) => {
                    entries = inner;
                }
                JVal::Str(s) => {
                    if let Ok(JVal::Obj(inner)) = parse_json(s.trim().as_bytes(), true) {
                        entries = inner;
                    }
                }
                _ => {}
            }
        }
    }
    if declared_props.is_empty() {
        return jval_to_json(&JVal::Obj(entries));
    }
    let mut out = String::from("{");
    for (idx, (k, v)) in entries.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&json_escape(k));
        out.push(':');
        let mask = declared_props.get(k).copied().unwrap_or(0);
        match v {
            JVal::Str(s) if mask != 0 && (mask & SCHEMA_TYPE_STRING) == 0 => {
                out.push_str(&coerce_xml_param_value(s, mask));
            }
            other => {
                out.push_str(&jval_to_json(other));
            }
        }
    }
    out.push('}');
    out
}

pub fn parse_muse_completion_with_tools(
    raw: &str,
    _started_in_think: bool,
    tools: &[ToolSpec],
) -> ParsedCompletion {
    let parsed = ti_muse::tokenizer_gpt4o::parse_muse_assistant_output_with_arg_unwrap(
        raw,
        |fn_name| tool_declared_properties(tools, fn_name).contains_key("arguments"),
    );
    let mut content = parsed.content;
    if !parsed.commentary.is_empty() {
        if content.is_empty() {
            content = parsed.commentary;
        } else {
            content = format!("{}\n{content}", parsed.commentary);
        }
    }
    ParsedCompletion {
        reasoning_content: parsed.reasoning_content,
        content,
        tool_calls: parsed
            .tool_calls
            .into_iter()
            .map(|tc| {
                let declared_props = tool_declared_properties(tools, &tc.name);
                let arguments_json =
                    coerce_muse_args_to_schema(&tc.arguments_json, &declared_props);
                ToolCall {
                    id: tc.id,
                    name: tc.name,
                    arguments_json,
                }
            })
            .collect(),
    }
}
