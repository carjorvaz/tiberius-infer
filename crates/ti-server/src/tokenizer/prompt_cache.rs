use std::collections::BTreeMap;

use super::bpe::Hy4Tokenizer;
use super::templates::{
    build_glm4_segments, build_muse_segments, build_nemochonk_segments, build_qwen35_segments,
    build_qwen4_segments,
};
use super::{ChatDialect, ChatMessage, Qwen4Segment, ReasoningEffort, ToolSpec};

pub const BILLING_HEADER_PREFIX: &str = "x-anthropic-billing-header:";
const PROMPT_ENCODER_CAP: usize = 8;
const TOOL_ORDER_CAP: usize = 64;

pub fn pin_billing_stamp(system: &str) -> String {
    if !system.starts_with(BILLING_HEADER_PREFIX) {
        return system.to_string();
    }
    let mut bytes = system.as_bytes().to_vec();
    let mut scan_end = system.len().min(160);
    while scan_end > 0 && !system.is_char_boundary(scan_end) {
        scan_end -= 1;
    }
    let head = &system[..scan_end];
    if let Some(rel) = head[BILLING_HEADER_PREFIX.len()..].find("cch=") {
        let v_start = BILLING_HEADER_PREFIX.len() + rel + 4;
        let end_rel = system[v_start..]
            .find(|c: char| matches!(c, ';' | '\n' | '\r' | ' '))
            .unwrap_or(system.len() - v_start);
        let v_end = v_start + end_rel;
        if v_end > v_start && v_end - v_start <= 16 && system[v_start..v_end].is_ascii() {
            for b in &mut bytes[v_start..v_end] {
                *b = b'f';
            }
        }
    }
    if let Some(cv) = head.find("cc_version=") {
        let v_start = cv + "cc_version=".len();
        let end_rel = system[v_start..]
            .find(|c: char| matches!(c, ';' | '\n' | '\r' | ' '))
            .unwrap_or(system.len() - v_start);
        let v_end = v_start + end_rel;
        if v_end > v_start && v_end - v_start <= 64 && system[v_start..v_end].is_ascii() {
            let ver = &system[v_start..v_end];
            let mut dots = 0usize;
            let mut fourth_off = None;
            for (off, ch) in ver.char_indices() {
                if ch == '.' {
                    dots += 1;
                    if dots == 3 {
                        fourth_off = Some(off + 1);
                        break;
                    }
                }
            }
            if let Some(off) = fourth_off {
                let tail_start = v_start + off;
                if tail_start < v_end {
                    for b in &mut bytes[tail_start..v_end] {
                        *b = b'f';
                    }
                }
            }
        }
    }
    String::from_utf8(bytes).unwrap_or_else(|_| system.to_string())
}

#[derive(Default)]
pub struct ToolOrderStabilizer {
    orders: BTreeMap<Vec<String>, (Vec<String>, u64)>,
    tick: u64,
}

impl ToolOrderStabilizer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn stabilize(&mut self, tools: Vec<ToolSpec>) -> Vec<ToolSpec> {
        if tools.len() < 2 {
            return tools;
        }
        let mut sorted: Vec<String> = tools.iter().map(|t| t.name.clone()).collect();
        sorted.sort();
        for w in sorted.windows(2) {
            if w[0] == w[1] {
                return tools;
            }
        }
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        if let Some((canonical, last_tick)) = self.orders.get_mut(&sorted) {
            *last_tick = tick;
            let mut by_name: BTreeMap<String, ToolSpec> = BTreeMap::new();
            for t in tools {
                by_name.insert(t.name.clone(), t);
            }
            let mut out = Vec::with_capacity(canonical.len());
            for name in canonical.iter() {
                if let Some(spec) = by_name.remove(name) {
                    out.push(spec);
                }
            }
            return out;
        }
        if self.orders.len() >= TOOL_ORDER_CAP {
            if let Some(evict_key) = self
                .orders
                .iter()
                .min_by_key(|(_, (_, ts))| *ts)
                .map(|(k, _)| k.clone())
            {
                self.orders.remove(&evict_key);
            }
        }
        let first_order: Vec<String> = tools.iter().map(|t| t.name.clone()).collect();
        self.orders.insert(sorted, (first_order, tick));
        tools
    }
}

struct CachedFlatPrompt {
    text: String,
    ids: Vec<i32>,
    resume_points: Vec<(usize, usize)>,
    last_tick: u64,
}

struct CachedSegPrompt {
    segs: Vec<Qwen4Segment>,
    seg_tok_ends: Vec<usize>,
    ids: Vec<i32>,
    last_tick: u64,
}

#[derive(Default)]
pub struct PromptEncoder {
    flat_cache: Vec<CachedFlatPrompt>,
    seg_cache: Vec<CachedSegPrompt>,
    tick: u64,
}

impl PromptEncoder {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn common_byte_prefix(a: &[u8], b: &[u8]) -> usize {
        let n = a.len().min(b.len());
        let mut i = 0usize;
        while i < n && a[i] == b[i] {
            i += 1;
        }
        i
    }

    fn encode_segments_cached(&mut self, tok: &Hy4Tokenizer, segs: Vec<Qwen4Segment>) -> Vec<i32> {
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        let mut best_idx: Option<usize> = None;
        let mut best_shared_segs = 0usize;
        let mut best_shared_toks = 0usize;
        for (idx, entry) in self.seg_cache.iter().enumerate() {
            let max_n = entry.segs.len().min(segs.len());
            let mut shared = 0usize;
            while shared < max_n
                && entry.segs[shared].allow_special == segs[shared].allow_special
                && entry.segs[shared].text == segs[shared].text
            {
                shared += 1;
            }
            if shared > 0 {
                let toks = entry.seg_tok_ends[shared - 1];
                if toks > best_shared_toks
                    || (toks == best_shared_toks && shared > best_shared_segs)
                {
                    best_idx = Some(idx);
                    best_shared_segs = shared;
                    best_shared_toks = toks;
                }
            }
        }

        if let Some(idx) = best_idx {
            if best_shared_segs == segs.len() && best_shared_segs == self.seg_cache[idx].segs.len()
            {
                self.seg_cache[idx].last_tick = tick;
                return self.seg_cache[idx].ids.clone();
            }
        }

        let mut ids = Vec::with_capacity(best_shared_toks + 256);
        let mut seg_tok_ends = Vec::with_capacity(segs.len());
        if let Some(idx) = best_idx {
            let entry = &self.seg_cache[idx];
            ids.extend_from_slice(&entry.ids[..best_shared_toks]);
            seg_tok_ends.extend_from_slice(&entry.seg_tok_ends[..best_shared_segs]);
        }
        for seg in &segs[best_shared_segs..] {
            if seg.allow_special {
                ids.extend_from_slice(&tok.encode(&seg.text, false));
            } else {
                tok.encode_plain(&seg.text, &mut ids);
            }
            seg_tok_ends.push(ids.len());
        }

        let result = ids.clone();
        if self.seg_cache.len() >= PROMPT_ENCODER_CAP {
            if let Some((evict_i, _)) = self
                .seg_cache
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_tick)
            {
                self.seg_cache.remove(evict_i);
            }
        }
        self.seg_cache.push(CachedSegPrompt {
            segs,
            seg_tok_ends,
            ids,
            last_tick: tick,
        });
        result
    }

    fn encode_flat_cached(&mut self, tok: &Hy4Tokenizer, prompt: String) -> Vec<i32> {
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        let p_bytes = prompt.as_bytes();
        let mut best: Option<(usize, usize, usize)> = None;
        for (idx, entry) in self.flat_cache.iter().enumerate() {
            if entry.text == prompt {
                self.flat_cache[idx].last_tick = tick;
                return self.flat_cache[idx].ids.clone();
            }
            let lcp = Self::common_byte_prefix(entry.text.as_bytes(), p_bytes);
            if lcp == 0 {
                continue;
            }
            let pos = entry.resume_points.partition_point(|&(bo, _)| bo <= lcp);
            if pos > 0 {
                let (byte_off, tok_off) = entry.resume_points[pos - 1];
                if best.is_none_or(|(_, _, bt)| tok_off > bt) {
                    best = Some((idx, byte_off, tok_off));
                }
            }
        }

        let (ids, resume_points) = if let Some((idx, byte_off, tok_off)) = best {
            let entry = &self.flat_cache[idx];
            let mut ids = Vec::with_capacity(tok_off + 256);
            ids.extend_from_slice(&entry.ids[..tok_off]);
            let mut rps: Vec<(usize, usize)> = entry
                .resume_points
                .iter()
                .copied()
                .take_while(|&(bo, _)| bo <= byte_off)
                .collect();
            let (tail_ids, tail_rps) = tok.encode_marked(&prompt[byte_off..]);
            ids.extend_from_slice(&tail_ids);
            for (bo, to) in tail_rps {
                rps.push((byte_off + bo, tok_off + to));
            }
            (ids, rps)
        } else {
            tok.encode_marked(&prompt)
        };

        let result = ids.clone();
        if self.flat_cache.len() >= PROMPT_ENCODER_CAP {
            if let Some((evict_i, _)) = self
                .flat_cache
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_tick)
            {
                self.flat_cache.remove(evict_i);
            }
        }
        self.flat_cache.push(CachedFlatPrompt {
            text: prompt,
            ids,
            resume_points,
            last_tick: tick,
        });
        result
    }

    pub fn encode_chat_prompt(
        &mut self,
        tok: &Hy4Tokenizer,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        effort: ReasoningEffort,
        add_generation_prompt: bool,
    ) -> Vec<i32> {
        match tok.dialect {
            ChatDialect::Qwen35 => {
                let segs = build_qwen35_segments(messages, tools, effort, add_generation_prompt);
                self.encode_segments_cached(tok, segs)
            }
            ChatDialect::Qwen4 => {
                let segs = build_qwen4_segments(messages, tools, effort, add_generation_prompt);
                self.encode_segments_cached(tok, segs)
            }
            ChatDialect::Glm4 => {
                let segs = build_glm4_segments(messages, tools, effort, add_generation_prompt);
                self.encode_segments_cached(tok, segs)
            }
            ChatDialect::NemoChonk => {
                let segs = build_nemochonk_segments(messages, tools, effort, add_generation_prompt);
                self.encode_segments_cached(tok, segs)
            }
            ChatDialect::Muse => {
                let segs = build_muse_segments(messages, tools, effort, add_generation_prompt);
                self.encode_segments_cached(tok, segs)
            }
            ChatDialect::Hy4 | ChatDialect::DeepSeekV41 => {
                let prompt = tok.format_prompt(messages, tools, effort, add_generation_prompt);
                self.encode_flat_cached(tok, prompt)
            }
        }
    }
}

pub fn meet_held_prefix(tok: &Hy4Tokenizer, prompt: &[i32], held: &[i32]) -> (usize, usize) {
    let max_p = prompt.len().saturating_sub(1);
    let max_h = held.len();
    let mut pi = 0usize;
    let mut hi = 0usize;
    while pi < max_p && hi < max_h && prompt[pi] == held[hi] {
        pi += 1;
        hi += 1;
    }
    let mut best_p = pi;
    let mut best_h = hi;
    if pi >= max_p || hi >= max_h {
        return (best_p, best_h);
    }

    let mut p_buf: Vec<u8> = Vec::new();
    let mut h_buf: Vec<u8> = Vec::new();
    let mut p_off = 0usize;
    let mut h_off = 0usize;
    let mut p_loaded = false;
    let mut h_loaded = false;

    while pi < max_p && hi < max_h {
        if !p_loaded && !h_loaded {
            if prompt[pi] == held[hi] {
                pi += 1;
                hi += 1;
                best_p = pi;
                best_h = hi;
                continue;
            }
            if tok.is_special_or_added_control(prompt[pi])
                || tok.is_special_or_added_control(held[hi])
            {
                break;
            }
        }
        if !p_loaded {
            if tok.is_special_or_added_control(prompt[pi]) {
                break;
            }
            p_buf = tok.token_bytes(prompt[pi], false);
            p_off = 0;
            if p_buf.is_empty() {
                break;
            }
            p_loaded = true;
        }
        if !h_loaded {
            if tok.is_special_or_added_control(held[hi]) {
                break;
            }
            h_buf = tok.token_bytes(held[hi], false);
            h_off = 0;
            if h_buf.is_empty() {
                break;
            }
            h_loaded = true;
        }
        let step = (p_buf.len() - p_off).min(h_buf.len() - h_off);
        if p_buf[p_off..p_off + step] != h_buf[h_off..h_off + step] {
            break;
        }
        p_off += step;
        h_off += step;
        if p_off == p_buf.len() {
            pi += 1;
            p_loaded = false;
        }
        if h_off == h_buf.len() {
            hi += 1;
            h_loaded = false;
        }
        if !p_loaded && !h_loaded {
            best_p = pi;
            best_h = hi;
        }
    }
    (best_p, best_h)
}

pub fn splice_held_prefix(tok: &Hy4Tokenizer, prompt: &[i32], held: &[i32]) -> Option<Vec<i32>> {
    if prompt.len() <= 1 || held.is_empty() {
        return None;
    }
    let max_p = prompt.len() - 1;
    let mut exact_lcp = 0usize;
    while exact_lcp < max_p && exact_lcp < held.len() && prompt[exact_lcp] == held[exact_lcp] {
        exact_lcp += 1;
    }
    let (best_p, best_h) = meet_held_prefix(tok, prompt, held);
    if best_h <= exact_lcp || best_p >= prompt.len() {
        return None;
    }
    let mut out = Vec::with_capacity(best_h + (prompt.len() - best_p));
    out.extend_from_slice(&held[..best_h]);
    out.extend_from_slice(&prompt[best_p..]);
    Some(out)
}

pub fn reorder_tool_messages(messages: &mut Vec<ChatMessage>, tool_call_ids: &[Option<String>]) {
    if messages.len() != tool_call_ids.len() || messages.len() < 3 {
        return;
    }
    let mut i = 0usize;
    while i < messages.len() {
        if messages[i].role == "assistant" && messages[i].tool_calls.len() >= 2 {
            let run_start = i + 1;
            let mut run_end = run_start;
            while run_end < messages.len() && messages[run_end].role == "tool" {
                run_end += 1;
            }
            let run_len = run_end - run_start;
            if run_len >= 2 {
                let mut order: Vec<usize> = Vec::with_capacity(run_len);
                let mut used = vec![false; run_len];
                for tc in &messages[i].tool_calls {
                    if tc.id.is_empty() {
                        continue;
                    }
                    for rel in 0..run_len {
                        if !used[rel]
                            && tool_call_ids[run_start + rel].as_deref() == Some(tc.id.as_str())
                        {
                            order.push(rel);
                            used[rel] = true;
                            break;
                        }
                    }
                }
                let matched_any = !order.is_empty();
                if matched_any {
                    for (rel, &u) in used.iter().enumerate() {
                        if !u {
                            order.push(rel);
                        }
                    }
                    let already_sorted = order.iter().enumerate().all(|(idx, &rel)| idx == rel);
                    if !already_sorted {
                        let orig: Vec<ChatMessage> = messages[run_start..run_end].to_vec();
                        for (dst_rel, &src_rel) in order.iter().enumerate() {
                            messages[run_start + dst_rel] = orig[src_rel].clone();
                        }
                    }
                }
            }
            i = run_end;
        } else {
            i += 1;
        }
    }
}
