use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, RwLock};

use ti_format::json::{parse_json, JVal};

use super::completion::{
    parse_assistant_completion_with_tags, parse_dsv41_completion,
    parse_glm4_completion_with_tools, parse_glm4_tool_call_block_with_tools,
    parse_muse_completion_with_tools, parse_nemochonk_completion_with_tools,
    parse_qwen_completion_with_tools, parse_qwen_tool_call_block_with_tools, ParsedCompletion,
};
use super::pretok::{
    split_cjk_kana, split_glm4_regex, split_numbers_1_to_3, split_qwen35_regex, split_step3_regex,
    utf8_char_len,
};
use super::templates::{
    build_glm4_segments, build_muse_segments, build_nemochonk_segments, build_qwen35_segments,
    build_qwen4_segments, format_dsv41_prompt, format_glm4_prompt, format_hy4_prompt_with_tags,
    format_muse_prompt, format_nemochonk_prompt, format_qwen35_prompt, format_qwen4_prompt,
};
use super::{
    split_gpt4o, split_tekken_num3, ChatDialect, ChatMessage, Hy4TagSet, PreTokenizerKind,
    ReasoningEffort, ToolCall, ToolSpec, DSV41_DSML_CALLS_OPEN, GLM4_TOOL_CALL_CLOSE,
    GLM4_TOOL_CALL_OPEN, QWEN_TOOL_CALL_OPEN, TEKKEN_TOOL_CALLS_STR,
};

#[derive(Clone, Debug)]
pub(super) struct AddedToken {
    pub(super) content: String,
    pub(super) id: i32,
    pub(super) special: bool,
}

const BPE_CACHE_MAX_ENTRIES: usize = 65_536;
const BPE_CACHE_MAX_WORD_BYTES: usize = 128;

pub(super) struct BpeWordCache {
    map: BTreeMap<Arc<str>, Vec<i32>>,
    order: VecDeque<Arc<str>>,
}

impl BpeWordCache {
    pub(super) fn new() -> Self {
        Self {
            map: BTreeMap::new(),
            order: VecDeque::new(),
        }
    }

    fn get(&self, key: &str) -> Option<Vec<i32>> {
        self.map.get(key).cloned()
    }

    fn insert(&mut self, key: String, ids: Vec<i32>) {
        if self.map.contains_key(key.as_str()) {
            return;
        }
        while self.map.len() >= BPE_CACHE_MAX_ENTRIES {
            if let Some(oldest) = self.order.pop_front() {
                self.map.remove(&oldest);
            } else {
                self.map.clear();
                break;
            }
        }
        let shared: Arc<str> = Arc::from(key);
        self.order.push_back(Arc::clone(&shared));
        self.map.insert(shared, ids);
        assert_eq!(self.map.len(), self.order.len());
        assert!(self.map.len() <= BPE_CACHE_MAX_ENTRIES);
    }
}

fn tool_has_no_required_params(tools: &[ToolSpec], name: &str) -> bool {
    let Some(spec) = tools.iter().find(|t| t.name == name) else {
        return false;
    };
    let Ok(root) = parse_json(spec.parameters_json.as_bytes(), true) else {
        return true;
    };
    match root.get("required") {
        Some(JVal::Arr(arr)) => arr.is_empty(),
        _ => true,
    }
}

pub struct Hy4Tokenizer {
    pub(super) id_to_piece: Vec<String>,
    pub(super) is_special: Vec<bool>,
    pub(super) is_added: Vec<bool>,
    pub(super) piece_to_id: BTreeMap<String, i32>,
    pub(super) merges: BTreeMap<(String, String), usize>,
    pub(super) added_by_first_byte: [Vec<AddedToken>; 256],
    pub(super) byte_to_char: [char; 256],
    pub(super) char_to_byte: BTreeMap<char, u8>,
    pub(super) bpe_cache: RwLock<BpeWordCache>,
    pub(super) pre_tokenizer: PreTokenizerKind,
    pub(super) ignore_merges: bool,
    pub dialect: ChatDialect,
    pub bos_id: Option<i32>,
    pub eos_id: i32,
    pub think_open_id: Option<i32>,
    pub think_close_id: Option<i32>,
    pub tool_call_open_id: Option<i32>,
    pub tool_call_close_id: Option<i32>,
    pub think_open_str: &'static str,
    pub think_close_str: &'static str,
    pub hy4_tags: &'static Hy4TagSet,
    pub stop_tokens: Vec<i32>,
}

pub(super) fn build_gpt2_byte_tables() -> ([char; 256], BTreeMap<char, u8>) {
    let mut keep = [false; 256];
    for b in 33u8..=126 {
        keep[b as usize] = true;
    }
    for b in 161u8..=172 {
        keep[b as usize] = true;
    }
    for b in 174u8..=255 {
        keep[b as usize] = true;
    }
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = BTreeMap::new();
    let mut next_extra = 0u32;
    for b in 0..=255u16 {
        let bu = b as u8;
        let ch = if keep[b as usize] {
            char::from(bu)
        } else {
            let c = match char::from_u32(256 + next_extra) {
                Some(ch) => ch,
                None => unreachable!(),
            };
            next_extra += 1;
            c
        };
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, bu);
    }
    (byte_to_char, char_to_byte)
}

impl Hy4Tokenizer {
    pub fn vocab_size(&self) -> usize {
        self.id_to_piece.len()
    }

    pub fn pre_tokenizer(&self) -> PreTokenizerKind {
        self.pre_tokenizer
    }

    pub fn ignore_merges(&self) -> bool {
        self.ignore_merges
    }

    pub fn hy4_tags(&self) -> &'static Hy4TagSet {
        self.hy4_tags
    }

    pub fn hy4_tag_namespace(&self) -> &'static str {
        self.hy4_tags.namespace
    }

    pub fn format_prompt(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        effort: ReasoningEffort,
        add_generation_prompt: bool,
    ) -> String {
        match self.dialect {
            ChatDialect::Hy4 => format_hy4_prompt_with_tags(
                messages,
                tools,
                effort,
                add_generation_prompt,
                self.hy4_tags,
            ),
            ChatDialect::DeepSeekV41 => {
                format_dsv41_prompt(messages, tools, effort, add_generation_prompt)
            }
            ChatDialect::Qwen35 => {
                format_qwen35_prompt(messages, tools, effort, add_generation_prompt)
            }
            ChatDialect::Qwen4 => {
                format_qwen4_prompt(messages, tools, effort, add_generation_prompt)
            }
            ChatDialect::Glm4 => {
                format_glm4_prompt(messages, tools, effort, add_generation_prompt)
            }
            ChatDialect::NemoChonk => {
                format_nemochonk_prompt(messages, tools, effort, add_generation_prompt)
            }
            ChatDialect::Muse => {
                format_muse_prompt(messages, tools, effort, add_generation_prompt)
            }
        }
    }

    pub fn encode_chat_prompt(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        effort: ReasoningEffort,
        add_generation_prompt: bool,
    ) -> Vec<i32> {
        match self.dialect {
            ChatDialect::Qwen35 => {
                let segs = build_qwen35_segments(messages, tools, effort, add_generation_prompt);
                let mut out = Vec::new();
                for seg in segs {
                    if seg.allow_special {
                        out.extend_from_slice(&self.encode(&seg.text, false));
                    } else {
                        self.encode_plain(&seg.text, &mut out);
                    }
                }
                out
            }
            ChatDialect::Qwen4 => {
                let segs = build_qwen4_segments(messages, tools, effort, add_generation_prompt);
                let mut out = Vec::new();
                for seg in segs {
                    if seg.allow_special {
                        out.extend_from_slice(&self.encode(&seg.text, false));
                    } else {
                        self.encode_plain(&seg.text, &mut out);
                    }
                }
                out
            }
            ChatDialect::Glm4 => {
                let segs = build_glm4_segments(messages, tools, effort, add_generation_prompt);
                let mut out = Vec::new();
                for seg in segs {
                    if seg.allow_special {
                        out.extend_from_slice(&self.encode(&seg.text, false));
                    } else {
                        self.encode_plain(&seg.text, &mut out);
                    }
                }
                out
            }
            ChatDialect::NemoChonk => {
                let segs = build_nemochonk_segments(messages, tools, effort, add_generation_prompt);
                let mut out = Vec::new();
                for seg in segs {
                    if seg.allow_special {
                        out.extend_from_slice(&self.encode(&seg.text, false));
                    } else {
                        self.encode_plain(&seg.text, &mut out);
                    }
                }
                out
            }
            ChatDialect::Muse => {
                let segs = build_muse_segments(messages, tools, effort, add_generation_prompt);
                let mut out = Vec::new();
                for seg in segs {
                    if seg.allow_special {
                        out.extend_from_slice(&self.encode(&seg.text, false));
                    } else {
                        self.encode_plain(&seg.text, &mut out);
                    }
                }
                out
            }
            ChatDialect::Hy4 | ChatDialect::DeepSeekV41 => {
                let prompt = self.format_prompt(messages, tools, effort, add_generation_prompt);
                self.encode(&prompt, false)
            }
        }
    }

    pub fn encode_segment(&self, text: &str, allow_special: bool) -> Vec<i32> {
        if allow_special {
            self.encode(text, false)
        } else {
            let mut out = Vec::new();
            self.encode_plain(text, &mut out);
            out
        }
    }

    pub fn parse_completion(&self, raw: &str, started_in_think: bool) -> ParsedCompletion {
        self.parse_completion_with_tools(raw, started_in_think, &[])
    }

    pub fn parse_completion_with_tools(
        &self,
        raw: &str,
        started_in_think: bool,
        tools: &[ToolSpec],
    ) -> ParsedCompletion {
        match self.dialect {
            ChatDialect::Hy4 => {
                parse_assistant_completion_with_tags(raw, started_in_think, self.hy4_tags)
            }
            ChatDialect::DeepSeekV41 => parse_dsv41_completion(raw, started_in_think),
            ChatDialect::Qwen35 | ChatDialect::Qwen4 => {
                parse_qwen_completion_with_tools(raw, started_in_think, tools)
            }
            ChatDialect::Glm4 => parse_glm4_completion_with_tools(raw, started_in_think, tools),
            ChatDialect::NemoChonk => {
                parse_nemochonk_completion_with_tools(raw, started_in_think, tools)
            }
            ChatDialect::Muse => parse_muse_completion_with_tools(raw, started_in_think, tools),
        }
    }

    pub fn uses_token_id_tool_markup(&self) -> bool {
        matches!(
            self.dialect,
            ChatDialect::Qwen35 | ChatDialect::Qwen4 | ChatDialect::Glm4
        ) && self.tool_call_open_id.is_some()
            && self.tool_call_close_id.is_some()
    }

    pub fn parse_completion_tokens_with_tools(
        &self,
        token_ids: &[i32],
        started_in_think: bool,
        tools: &[ToolSpec],
    ) -> ParsedCompletion {
        let (open_tool, close_tool) = match (
            self.dialect,
            self.tool_call_open_id,
            self.tool_call_close_id,
        ) {
            (ChatDialect::Qwen35 | ChatDialect::Qwen4 | ChatDialect::Glm4, Some(o), Some(c)) => {
                (o, c)
            }
            _ => {
                let mut dec = StreamUtf8Decoder::default();
                let mut raw = String::new();
                for &tid in token_ids {
                    if self.stop_tokens.contains(&tid) {
                        continue;
                    }
                    if self.think_open_id == Some(tid) {
                        raw.push_str(&dec.flush());
                        raw.push_str(self.think_open_str);
                    } else if self.think_close_id == Some(tid) {
                        raw.push_str(&dec.flush());
                        raw.push_str(self.think_close_str);
                    } else {
                        let skip_special = self.dialect != ChatDialect::Muse;
                        raw.push_str(&dec.push_token(self, tid, skip_special));
                    }
                }
                raw.push_str(&dec.flush());
                return self.parse_completion_with_tools(&raw, started_in_think, tools);
            }
        };
        let mut in_think = started_in_think;
        let mut seen_think_close = false;
        let mut in_tool = false;
        let mut saw_stop = false;
        let mut think_ids: Vec<i32> = Vec::new();
        let mut content_ids: Vec<i32> = Vec::new();
        let mut cur_tool_ids: Vec<i32> = Vec::new();
        let mut tool_calls: Vec<ToolCall> = Vec::new();
        let mut call_seq = 0usize;

        for &tid in token_ids {
            if in_tool && tid == close_tool {
                let block = self.decode(&cur_tool_ids, self.dialect != ChatDialect::Glm4);
                call_seq += 1;
                let tc = if self.dialect == ChatDialect::Glm4 {
                    parse_glm4_tool_call_block_with_tools(&block, call_seq, tools)
                } else {
                    parse_qwen_tool_call_block_with_tools(&block, call_seq, tools)
                };
                tool_calls.push(tc);
                cur_tool_ids.clear();
                in_tool = false;
                if self.stop_tokens.contains(&tid) {
                    saw_stop = true;
                }
                continue;
            }
            if self.stop_tokens.contains(&tid) {
                saw_stop = true;
                continue;
            }
            if in_tool {
                if tid == open_tool {
                    content_ids.push(open_tool);
                    content_ids.extend_from_slice(&cur_tool_ids);
                    cur_tool_ids.clear();
                } else {
                    cur_tool_ids.push(tid);
                }
            } else if in_think {
                if self.think_close_id == Some(tid) {
                    in_think = false;
                    seen_think_close = true;
                } else if self.think_open_id == Some(tid) && think_ids.is_empty() {
                    continue;
                } else {
                    think_ids.push(tid);
                }
            } else if self.think_open_id == Some(tid)
                && !seen_think_close
                && content_ids.is_empty()
                && tool_calls.is_empty()
            {
                in_think = true;
            } else if self.think_close_id == Some(tid)
                && content_ids.is_empty()
                && tool_calls.is_empty()
            {
                seen_think_close = true;
            } else if tid == open_tool {
                in_tool = true;
                cur_tool_ids.clear();
            } else {
                content_ids.push(tid);
            }
        }

        let mut trailing_content = String::new();
        if in_tool {
            let mut recovered = false;
            if self.dialect == ChatDialect::Glm4 {
                let tail = self.decode(&cur_tool_ids, false);
                if let Some((before_close, after_close)) = tail.split_once(GLM4_TOOL_CALL_CLOSE) {
                    call_seq += 1;
                    tool_calls.push(parse_glm4_tool_call_block_with_tools(
                        before_close,
                        call_seq,
                        tools,
                    ));
                    if !after_close.trim().is_empty() {
                        trailing_content.push_str(after_close);
                    }
                    recovered = true;
                } else if saw_stop && !tools.is_empty() {
                    let cand = parse_glm4_tool_call_block_with_tools(&tail, call_seq + 1, tools);
                    if tools.iter().any(|t| t.name == cand.name)
                        && (cand.arguments_json != "{}"
                            || tool_has_no_required_params(tools, &cand.name))
                    {
                        tool_calls.push(cand);
                        recovered = true;
                    }
                }
            }
            if !recovered {
                content_ids.push(open_tool);
                content_ids.extend_from_slice(&cur_tool_ids);
            }
        }

        let mut content = self.decode(&content_ids, true).trim().to_string();
        if !trailing_content.is_empty() {
            if !content.is_empty() {
                content.push('\n');
            }
            content.push_str(trailing_content.trim());
        }

        if self.dialect == ChatDialect::Glm4 && tool_calls.is_empty() && !tools.is_empty() {
            let raw_with_markup = self.decode(&content_ids, false);
            if !raw_with_markup.contains("```") && raw_with_markup.contains(GLM4_TOOL_CALL_OPEN) {
                let fb = parse_glm4_completion_with_tools(&raw_with_markup, false, tools);
                if !fb.tool_calls.is_empty()
                    && fb
                        .tool_calls
                        .iter()
                        .all(|tc| tools.iter().any(|t| t.name == tc.name))
                {
                    tool_calls = fb.tool_calls;
                    content = fb.content;
                } else if saw_stop {
                    if let Some((before, after)) = raw_with_markup.split_once(GLM4_TOOL_CALL_OPEN) {
                        let cand = parse_glm4_tool_call_block_with_tools(after, 1, tools);
                        if tools.iter().any(|t| t.name == cand.name)
                            && (cand.arguments_json != "{}"
                                || tool_has_no_required_params(tools, &cand.name))
                        {
                            tool_calls.push(cand);
                            content = before.trim().to_string();
                        }
                    }
                }
            }
        }

        ParsedCompletion {
            reasoning_content: self.decode(&think_ids, true).trim_matches('\n').to_string(),
            content,
            tool_calls,
        }
    }

    pub(crate) fn unclosed_tool_tail(&self, token_ids: &[i32]) -> String {
        let Some(open_id) = self.tool_call_open_id else {
            return String::new();
        };
        let Some(pos) = token_ids.iter().rposition(|&id| id == open_id) else {
            return String::new();
        };
        let tail_ids: Vec<i32> = token_ids[pos + 1..]
            .iter()
            .copied()
            .filter(|id| !self.stop_tokens.contains(id))
            .collect();
        self.decode(&tail_ids, true)
    }

    pub fn is_special_or_added_control(&self, id: i32) -> bool {
        if id < 0 || (id as usize) >= self.id_to_piece.len() {
            return true;
        }
        let idx = id as usize;
        self.is_special[idx] || self.is_added[idx]
    }

    pub fn is_tool_call_marker(&self, piece: &str, raw_full: &str) -> bool {
        match self.dialect {
            ChatDialect::Hy4 => {
                piece.contains(self.hy4_tags.tool_call_open)
                    || piece.contains(self.hy4_tags.tool_calls_open)
            }
            ChatDialect::DeepSeekV41 => {
                piece.contains(DSV41_DSML_CALLS_OPEN) || raw_full.contains(DSV41_DSML_CALLS_OPEN)
            }
            ChatDialect::Qwen35 | ChatDialect::Qwen4 => {
                piece.contains(QWEN_TOOL_CALL_OPEN) || raw_full.contains(QWEN_TOOL_CALL_OPEN)
            }
            ChatDialect::Glm4 => {
                piece.contains(GLM4_TOOL_CALL_OPEN) || raw_full.contains(GLM4_TOOL_CALL_OPEN)
            }
            ChatDialect::NemoChonk => {
                piece.contains(TEKKEN_TOOL_CALLS_STR) || raw_full.contains(TEKKEN_TOOL_CALLS_STR)
            }
            ChatDialect::Muse => {
                piece.contains("<atem:function_calls>")
                    || raw_full.contains("<atem:function_calls>")
            }
        }
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<i32> {
        let mut out = Vec::new();
        if add_bos {
            if let Some(bos) = self.bos_id {
                if bos >= 0 && (bos as usize) < self.id_to_piece.len() {
                    out.push(bos);
                }
            }
        }
        let (ids, _) = self.encode_marked(text);
        out.extend_from_slice(&ids);
        out
    }

    pub fn encode_marked(&self, text: &str) -> (Vec<i32>, Vec<(usize, usize)>) {
        let mut out = Vec::new();
        let mut resume_points = Vec::new();
        let b = text.as_bytes();
        let mut i = 0usize;
        let mut plain_start = 0usize;
        while i < b.len() {
            let bucket = &self.added_by_first_byte[b[i] as usize];
            let mut matched: Option<&AddedToken> = None;
            for cand in bucket {
                if b[i..].starts_with(cand.content.as_bytes()) {
                    matched = Some(cand);
                    break;
                }
            }
            if let Some(at) = matched {
                if i > plain_start {
                    self.encode_plain(&text[plain_start..i], &mut out);
                }
                out.push(at.id);
                let has_longer_ext = bucket.iter().any(|cand| {
                    cand.content.len() > at.content.len()
                        && cand.content.as_bytes().starts_with(at.content.as_bytes())
                });
                i += at.content.len();
                if !has_longer_ext {
                    resume_points.push((i, out.len()));
                }
                plain_start = i;
            } else {
                let ch_len = utf8_char_len(b[i]);
                i = (i + ch_len).min(b.len());
            }
        }
        if plain_start < text.len() {
            self.encode_plain(&text[plain_start..], &mut out);
        }
        (out, resume_points)
    }

    pub(super) fn encode_plain(&self, s: &str, out: &mut Vec<i32>) {
        match self.pre_tokenizer {
            PreTokenizerKind::Hy4OrDeepSeek => {
                for seg1 in split_numbers_1_to_3(s) {
                    for seg2 in split_cjk_kana(seg1) {
                        for piece in split_step3_regex(seg2) {
                            self.encode_plain_piece(piece, out);
                        }
                    }
                }
            }
            PreTokenizerKind::Qwen35 => {
                for piece in split_qwen35_regex(s) {
                    self.encode_plain_piece(piece, out);
                }
            }
            PreTokenizerKind::Glm4 => {
                for piece in split_glm4_regex(s) {
                    self.encode_plain_piece(piece, out);
                }
            }
            PreTokenizerKind::TekkenNum3 => {
                for piece in split_tekken_num3(s) {
                    self.encode_plain_piece(piece, out);
                }
            }
            PreTokenizerKind::Gpt4o => {
                for piece in split_gpt4o(s) {
                    self.encode_plain_piece(piece, out);
                }
            }
        }
    }

    fn encode_plain_piece(&self, piece: &str, out: &mut Vec<i32>) {
        if piece.is_empty() {
            return;
        }
        let mut byte_level = String::with_capacity(piece.len() * 2);
        for &byte in piece.as_bytes() {
            byte_level.push(self.byte_to_char[byte as usize]);
        }
        let cached = match self.bpe_cache.read() {
            Ok(g) => g.get(&byte_level),
            Err(p) => p.into_inner().get(&byte_level),
        };
        if let Some(cached) = cached {
            out.extend_from_slice(&cached);
            return;
        }
        let ids = self.bpe_encode_word(&byte_level);
        if byte_level.len() <= BPE_CACHE_MAX_WORD_BYTES {
            let mut g = match self.bpe_cache.write() {
                Ok(guard) => guard,
                Err(p) => p.into_inner(),
            };
            g.insert(byte_level, ids.clone());
        }
        out.extend_from_slice(&ids);
    }

    fn bpe_encode_word(&self, word: &str) -> Vec<i32> {
        if self.ignore_merges {
            if let Some(&id) = self.piece_to_id.get(word) {
                if !self.is_added[id as usize] {
                    return vec![id];
                }
            }
        }
        let mut parts: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        if parts.is_empty() {
            return Vec::new();
        }
        while parts.len() >= 2 {
            let mut best_rank = usize::MAX;
            let mut best_pair: Option<(String, String)> = None;
            for i in 0..(parts.len() - 1) {
                if let Some(&rank) = self.merges.get(&(parts[i].clone(), parts[i + 1].clone())) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = Some((parts[i].clone(), parts[i + 1].clone()));
                    }
                }
            }
            let Some((la, lb)) = best_pair else {
                break;
            };
            let mut next = Vec::with_capacity(parts.len());
            let mut i = 0;
            while i < parts.len() {
                if i + 1 < parts.len() && parts[i] == la && parts[i + 1] == lb {
                    let mut merged = String::with_capacity(la.len() + lb.len());
                    merged.push_str(&la);
                    merged.push_str(&lb);
                    next.push(merged);
                    i += 2;
                } else {
                    next.push(parts[i].clone());
                    i += 1;
                }
            }
            parts = next;
        }
        let mut out = Vec::with_capacity(parts.len());
        for p in parts {
            if let Some(&id) = self.piece_to_id.get(&p) {
                if !self.is_added[id as usize] {
                    out.push(id);
                    continue;
                }
            }
            for ch in p.chars() {
                let single = ch.to_string();
                if let Some(&id) = self.piece_to_id.get(&single) {
                    if !self.is_added[id as usize] {
                        out.push(id);
                    }
                }
            }
        }
        out
    }

    pub fn token_bytes(&self, id: i32, skip_special_tokens: bool) -> Vec<u8> {
        if id < 0 || (id as usize) >= self.id_to_piece.len() {
            return Vec::new();
        }
        let idx = id as usize;
        if skip_special_tokens && self.is_special[idx] {
            return Vec::new();
        }
        let piece = &self.id_to_piece[idx];
        if self.is_added[idx] {
            return piece.as_bytes().to_vec();
        }
        let mut raw = Vec::with_capacity(piece.len());
        for ch in piece.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                raw.push(b);
            } else {
                let mut tmp = [0u8; 4];
                raw.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
            }
        }
        raw
    }

    pub fn decode(&self, ids: &[i32], skip_special_tokens: bool) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            bytes.extend_from_slice(&self.token_bytes(id, skip_special_tokens));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[derive(Default)]
pub struct StreamUtf8Decoder {
    pending: Vec<u8>,
}

impl StreamUtf8Decoder {
    pub fn push_token(&mut self, tok: &Hy4Tokenizer, id: i32, skip_special: bool) -> String {
        let mut bytes = tok.token_bytes(id, skip_special);
        if bytes.is_empty() && self.pending.is_empty() {
            return String::new();
        }
        self.pending.append(&mut bytes);
        let mut out = String::new();
        loop {
            match core::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        if let Ok(s) = core::str::from_utf8(&self.pending[..valid]) {
                            out.push_str(s);
                        }
                    }
                    if let Some(err_len) = e.error_len() {
                        out.push('\u{FFFD}');
                        self.pending.drain(..valid + err_len);
                    } else {
                        self.pending.drain(..valid);
                        break;
                    }
                }
            }
        }
        out
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}
