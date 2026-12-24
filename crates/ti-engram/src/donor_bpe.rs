use std::collections::{BTreeMap, VecDeque};
use std::path::Path;

use ti_format::gguf::{GgufArray, GgufModel, GgufValue};

use crate::graft::parse_standalone_gguf_header_file;

pub const DONOR_BPE_DEFAULT_CACHE_CAP: usize = 65_536;
pub const DONOR_BPE_CACHE_MAX_WORD_BYTES: usize = 128;

pub fn split_numbers_1_to_3(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut text_start = 0usize;
    let mut iter = s.char_indices().peekable();
    while let Some(&(idx, ch)) = iter.peek() {
        if ch.is_numeric() {
            if idx > text_start {
                out.push(&s[text_start..idx]);
            }
            let num_start = idx;
            let mut end = idx;
            for _ in 0..3 {
                if let Some(&(ci, c)) = iter.peek() {
                    if c.is_numeric() {
                        end = ci + c.len_utf8();
                        iter.next();
                        continue;
                    }
                }
                break;
            }
            out.push(&s[num_start..end]);
            text_start = end;
        } else {
            iter.next();
        }
    }
    if text_start < s.len() {
        out.push(&s[text_start..]);
    }
    out
}

#[inline]
fn is_cjk_or_kana(c: char) -> bool {
    ('\u{4e00}'..='\u{9fa5}').contains(&c)
        || ('\u{3040}'..='\u{309f}').contains(&c)
        || ('\u{30a0}'..='\u{30ff}').contains(&c)
}

pub fn split_cjk_kana(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut in_cjk = false;
    for (idx, ch) in s.char_indices() {
        let c = is_cjk_or_kana(ch);
        if idx == 0 {
            in_cjk = c;
        } else if c != in_cjk {
            out.push(&s[start..idx]);
            start = idx;
            in_cjk = c;
        }
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

#[inline]
fn is_ascii_punct_branch1(c: char) -> bool {
    matches!(
        c,
        '!' | '"'
            | '#'
            | '$'
            | '%'
            | '&'
            | '\''
            | '('
            | ')'
            | '*'
            | '+'
            | ','
            | '-'
            | '.'
            | '/'
            | ':'
            | ';'
            | '<'
            | '='
            | '>'
            | '?'
            | '@'
            | '['
            | '\\'
            | ']'
            | '^'
            | '_'
            | '`'
            | '{'
            | '|'
            | '}'
            | '~'
    )
}

#[inline]
fn is_combining_mark(c: char) -> bool {
    matches!(
        c,
        '\u{0300}'..='\u{036f}'
            | '\u{0483}'..='\u{0489}'
            | '\u{0591}'..='\u{05bd}'
            | '\u{05bf}'
            | '\u{05c1}'..='\u{05c2}'
            | '\u{05c4}'..='\u{05c5}'
            | '\u{05c7}'
            | '\u{0610}'..='\u{061a}'
            | '\u{064b}'..='\u{065f}'
            | '\u{0670}'
            | '\u{06d6}'..='\u{06dc}'
            | '\u{06df}'..='\u{06e4}'
            | '\u{06e7}'..='\u{06e8}'
            | '\u{06ea}'..='\u{06ed}'
            | '\u{0900}'..='\u{0903}'
            | '\u{093a}'..='\u{094f}'
            | '\u{0951}'..='\u{0957}'
            | '\u{0962}'..='\u{0963}'
            | '\u{0e31}'
            | '\u{0e34}'..='\u{0e3a}'
            | '\u{0e47}'..='\u{0e4e}'
            | '\u{1ab0}'..='\u{1aff}'
            | '\u{1dc0}'..='\u{1dff}'
            | '\u{20d0}'..='\u{20ff}'
            | '\u{3099}'..='\u{309a}'
            | '\u{fe00}'..='\u{fe0f}'
            | '\u{fe20}'..='\u{fe2f}'
            | '\u{e0100}'..='\u{e01ef}'
    )
}

#[inline]
fn is_letter_or_mark(c: char) -> bool {
    c.is_alphabetic() || is_combining_mark(c)
}

#[inline]
fn is_punct_or_sym(c: char) -> bool {
    c.is_ascii_punctuation()
        || (!c.is_alphanumeric() && !c.is_whitespace() && !c.is_control() && !is_combining_mark(c))
}

pub fn split_step3_regex(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut gap_start = 0usize;

    while i < s.len() {
        let rem = &s[i..];
        let mut chars = rem.char_indices();
        let Some((_, c0)) = chars.next() else {
            break;
        };
        let c1_opt = chars.next().map(|(off, c)| (i + off, c));

        let mut matched_end: Option<usize> = None;
        if is_ascii_punct_branch1(c0) {
            if let Some((p1, c1)) = c1_opt {
                if c1.is_ascii_alphabetic() {
                    let mut e = p1 + c1.len_utf8();
                    while e < bytes.len() && bytes[e].is_ascii_alphabetic() {
                        e += 1;
                    }
                    matched_end = Some(e);
                }
            }
        }

        if matched_end.is_none() {
            if is_letter_or_mark(c0) {
                let mut e = i + c0.len_utf8();
                for (off, ch) in s[e..].char_indices() {
                    if !is_letter_or_mark(ch) {
                        e += off;
                        break;
                    }
                    if e + off + ch.len_utf8() == s.len() {
                        e = s.len();
                    }
                }
                matched_end = Some(e);
            } else if c0 != '\r' && c0 != '\n' && !is_punct_or_sym(c0) {
                if let Some((p1, c1)) = c1_opt {
                    if is_letter_or_mark(c1) {
                        let mut e = p1 + c1.len_utf8();
                        for (off, ch) in s[e..].char_indices() {
                            if !is_letter_or_mark(ch) {
                                e += off;
                                break;
                            }
                            if e + off + ch.len_utf8() == s.len() {
                                e = s.len();
                            }
                        }
                        matched_end = Some(e);
                    }
                }
            }
        }

        if matched_end.is_none() {
            let p_start = if c0 == ' ' {
                c1_opt.filter(|(_, c1)| is_punct_or_sym(*c1)).map(|(p1, _)| p1)
            } else if is_punct_or_sym(c0) {
                Some(i)
            } else {
                None
            };
            if let Some(ps) = p_start {
                let mut e = s.len();
                for (off, ch) in s[ps..].char_indices() {
                    if !is_punct_or_sym(ch) {
                        e = ps + off;
                        break;
                    }
                }
                while e < bytes.len() && (bytes[e] == b'\r' || bytes[e] == b'\n') {
                    e += 1;
                }
                matched_end = Some(e);
            }
        }

        if matched_end.is_none() && c0.is_whitespace() {
            let mut ws_end = s.len();
            let mut last_nl_end: Option<usize> = None;
            let mut last_ws_start = i;
            for (off, ch) in rem.char_indices() {
                if !ch.is_whitespace() {
                    ws_end = i + off;
                    break;
                }
                last_ws_start = i + off;
                if ch == '\r' || ch == '\n' {
                    last_nl_end = Some(i + off + ch.len_utf8());
                }
            }
            if let Some(nle) = last_nl_end {
                matched_end = Some(nle);
            } else if ws_end == s.len() {
                matched_end = Some(ws_end);
            } else if last_ws_start > i {
                matched_end = Some(last_ws_start);
            } else {
                matched_end = Some(ws_end);
            }
        }

        if let Some(end) = matched_end {
            if i > gap_start {
                out.push(&s[gap_start..i]);
            }
            out.push(&s[i..end]);
            i = end;
            gap_start = end;
        } else {
            i += c0.len_utf8();
        }
    }
    if gap_start < s.len() {
        out.push(&s[gap_start..]);
    }
    out
}

pub fn build_gpt2_byte_tables() -> ([char; 256], BTreeMap<char, u8>) {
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
                None => '\u{0100}',
            };
            next_extra += 1;
            c
        };
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, bu);
    }
    (byte_to_char, char_to_byte)
}

#[derive(Clone, Debug)]
pub struct DonorBpeTokenizer {
    id_to_piece: Vec<String>,
    is_added: Vec<bool>,
    piece_to_id: BTreeMap<String, i32>,
    merges: BTreeMap<(String, String), usize>,
    byte_to_char: [char; 256],
    char_to_byte: BTreeMap<char, u8>,
    pre_tokenizer: String,
    cache_map: BTreeMap<String, Vec<i32>>,
    cache_order: VecDeque<String>,
    cache_cap: usize,
}

impl DonorBpeTokenizer {
    pub fn from_gguf_path(path: &Path) -> Result<Self, String> {
        let hdr = parse_standalone_gguf_header_file(path).map_err(|e| {
            format!(
                "DonorBpeTokenizer::from_gguf_path failed to open {}: {e}",
                path.display()
            )
        })?;
        Self::from_metadata_map(&hdr.metadata)
    }

    pub fn from_gguf(model: &GgufModel) -> Result<Self, String> {
        let mut map = BTreeMap::new();
        for key in [
            "tokenizer.ggml.model",
            "tokenizer.ggml.pre",
            "tokenizer.ggml.tokens",
            "tokenizer.ggml.merges",
            "tokenizer.ggml.token_type",
        ] {
            if let Some(v) = model.meta(key) {
                map.insert(key.to_string(), v.clone());
            }
        }
        Self::from_metadata_map(&map)
    }

    pub fn from_metadata_map(meta: &BTreeMap<String, GgufValue>) -> Result<Self, String> {
        if let Some(tok_model) = meta.get("tokenizer.ggml.model").and_then(GgufValue::as_str) {
            if tok_model != "gpt2" {
                return Err(format!(
                    "DonorBpeTokenizer expected tokenizer.ggml.model='gpt2', got '{tok_model}'"
                ));
            }
        }
        let pre = meta
            .get("tokenizer.ggml.pre")
            .and_then(GgufValue::as_str)
            .ok_or_else(|| "DonorBpeTokenizer missing GGUF KV tokenizer.ggml.pre".to_string())?;
        if !matches!(pre, "joyai-llm" | "deepseek-v3" | "hy-v4") {
            return Err(format!(
                "DonorBpeTokenizer unsupported tokenizer.ggml.pre='{pre}' (expected joyai-llm|deepseek-v3|hy-v4)"
            ));
        }
        let tokens = meta
            .get("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_str_slice)
            .ok_or_else(|| "DonorBpeTokenizer missing GGUF KV tokenizer.ggml.tokens".to_string())?
            .to_vec();
        let merges = meta
            .get("tokenizer.ggml.merges")
            .and_then(GgufValue::as_str_slice)
            .unwrap_or(&[])
            .to_vec();
        let token_types: Option<Vec<i32>> = match meta.get("tokenizer.ggml.token_type") {
            Some(GgufValue::Array(GgufArray::I32(v))) => Some(v.clone()),
            Some(GgufValue::Array(GgufArray::U32(v))) => {
                Some(v.iter().map(|&x| x as i32).collect())
            }
            Some(GgufValue::Array(GgufArray::I64(v))) => {
                let mut out = Vec::with_capacity(v.len());
                for &x in v {
                    let y = i32::try_from(x).map_err(|_| {
                        format!("DonorBpeTokenizer token_type entry {x} out of i32 range")
                    })?;
                    out.push(y);
                }
                Some(out)
            }
            Some(GgufValue::Array(GgufArray::U64(v))) => {
                let mut out = Vec::with_capacity(v.len());
                for &x in v {
                    let y = i32::try_from(x).map_err(|_| {
                        format!("DonorBpeTokenizer token_type entry {x} out of i32 range")
                    })?;
                    out.push(y);
                }
                Some(out)
            }
            _ => None,
        };
        Self::from_parts_with_pre(pre.to_string(), tokens, merges, token_types.as_deref())
    }

    pub fn from_parts(
        tokens: Vec<String>,
        merges: Vec<String>,
        token_types: Option<&[i32]>,
    ) -> Result<Self, String> {
        Self::from_parts_with_pre("joyai-llm".to_string(), tokens, merges, token_types)
    }

    pub fn from_parts_with_pre(
        pre_tokenizer: String,
        tokens: Vec<String>,
        merges_raw: Vec<String>,
        token_types: Option<&[i32]>,
    ) -> Result<Self, String> {
        if tokens.is_empty() {
            return Err("DonorBpeTokenizer tokens must be non-empty".to_string());
        }
        if tokens.len() > i32::MAX as usize {
            return Err("DonorBpeTokenizer vocab exceeds i32::MAX".to_string());
        }
        if let Some(tt) = token_types {
            if tt.len() != tokens.len() {
                return Err(format!(
                    "DonorBpeTokenizer token_types len {} != tokens len {}",
                    tt.len(),
                    tokens.len()
                ));
            }
        }
        let n_vocab = tokens.len();
        let mut is_added = vec![false; n_vocab];
        let mut piece_to_id = BTreeMap::new();
        for (idx, piece) in tokens.iter().enumerate() {
            let ty = token_types.and_then(|tt| tt.get(idx).copied()).unwrap_or(1);
            let added = ty == 3 || ty == 4;
            is_added[idx] = added;
            if ty != 5 && !added {
                piece_to_id.entry(piece.clone()).or_insert(idx as i32);
            }
        }
        let mut merges = BTreeMap::new();
        for (rank, entry) in merges_raw.iter().enumerate() {
            if let Some((a, b)) = entry.split_once(' ') {
                merges.entry((a.to_string(), b.to_string())).or_insert(rank);
            }
        }
        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        Ok(Self {
            id_to_piece: tokens,
            is_added,
            piece_to_id,
            merges,
            byte_to_char,
            char_to_byte,
            pre_tokenizer,
            cache_map: BTreeMap::new(),
            cache_order: VecDeque::new(),
            cache_cap: DONOR_BPE_DEFAULT_CACHE_CAP,
        })
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.id_to_piece.len()
    }

    #[inline]
    pub fn merge_count(&self) -> usize {
        self.merges.len()
    }

    #[inline]
    pub fn pre_tokenizer_name(&self) -> &str {
        &self.pre_tokenizer
    }

    #[inline]
    pub fn cache_len(&self) -> usize {
        self.cache_map.len()
    }

    pub fn set_cache_cap(&mut self, cap: usize) {
        self.cache_cap = cap;
        while self.cache_map.len() > self.cache_cap {
            if let Some(oldest) = self.cache_order.pop_front() {
                self.cache_map.remove(&oldest);
            } else {
                self.cache_map.clear();
                break;
            }
        }
    }

    pub fn clear_cache(&mut self) {
        self.cache_map.clear();
        self.cache_order.clear();
    }

    pub fn encode_utf8(&mut self, utf8: &str, out: &mut Vec<i32>) {
        if utf8.is_empty() {
            return;
        }
        for seg1 in split_numbers_1_to_3(utf8) {
            for seg2 in split_cjk_kana(seg1) {
                for piece in split_step3_regex(seg2) {
                    self.encode_raw_piece_bytes(piece.as_bytes(), out);
                }
            }
        }
    }

    pub fn encode_bytes(&mut self, raw: &[u8], out: &mut Vec<i32>) {
        let mut rem = raw;
        while !rem.is_empty() {
            match core::str::from_utf8(rem) {
                Ok(valid) => {
                    self.encode_utf8(valid, out);
                    break;
                }
                Err(err) => {
                    let valid_len = err.valid_up_to();
                    if valid_len > 0 {
                        if let Ok(valid) = core::str::from_utf8(&rem[..valid_len]) {
                            self.encode_utf8(valid, out);
                        }
                    }
                    let invalid_len = err.error_len().unwrap_or(rem.len() - valid_len);
                    let bad = &rem[valid_len..valid_len + invalid_len];
                    self.encode_raw_piece_bytes(bad, out);
                    rem = &rem[valid_len + invalid_len..];
                }
            }
        }
    }

    pub fn decode_bytes(&self, ids: &[i32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(ids.len().saturating_mul(4));
        for &id in ids {
            if id < 0 || (id as usize) >= self.id_to_piece.len() {
                continue;
            }
            let idx = id as usize;
            let piece = &self.id_to_piece[idx];
            if self.is_added[idx] {
                out.extend_from_slice(piece.as_bytes());
                continue;
            }
            for ch in piece.chars() {
                if let Some(&b) = self.char_to_byte.get(&ch) {
                    out.push(b);
                } else {
                    let mut tmp = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                }
            }
        }
        out
    }

    fn encode_raw_piece_bytes(&mut self, piece_bytes: &[u8], out: &mut Vec<i32>) {
        if piece_bytes.is_empty() {
            return;
        }
        let mut byte_level = String::with_capacity(piece_bytes.len().saturating_mul(2));
        for &b in piece_bytes {
            byte_level.push(self.byte_to_char[b as usize]);
        }
        if self.cache_cap > 0 {
            if let Some(cached) = self.cache_map.get(&byte_level) {
                out.extend_from_slice(cached);
                return;
            }
        }
        let ids = self.bpe_encode_word(&byte_level);
        if self.cache_cap > 0 && byte_level.len() <= DONOR_BPE_CACHE_MAX_WORD_BYTES {
            self.cache_insert(byte_level, ids.clone());
        }
        out.extend_from_slice(&ids);
    }

    fn cache_insert(&mut self, key: String, ids: Vec<i32>) {
        if self.cache_cap == 0 || self.cache_map.contains_key(&key) {
            return;
        }
        while self.cache_map.len() >= self.cache_cap {
            if let Some(oldest) = self.cache_order.pop_front() {
                self.cache_map.remove(&oldest);
            } else {
                self.cache_map.clear();
                break;
            }
        }
        self.cache_order.push_back(key.clone());
        self.cache_map.insert(key, ids);
    }

    fn bpe_encode_word(&self, word: &str) -> Vec<i32> {
        let mut parts: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        if parts.is_empty() {
            return Vec::new();
        }
        let max_merges = parts.len();
        for _ in 0..max_merges {
            if parts.len() < 2 {
                break;
            }
            let mut best_rank = usize::MAX;
            let mut best_pair: Option<(String, String)> = None;
            for i in 0..(parts.len() - 1) {
                let key = (parts[i].clone(), parts[i + 1].clone());
                if let Some(&rank) = self.merges.get(&key) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = Some(key);
                    }
                }
            }
            let Some((la, lb)) = best_pair else {
                break;
            };
            let mut next = Vec::with_capacity(parts.len());
            let mut i = 0usize;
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
                out.push(id);
                continue;
            }
            for ch in p.chars() {
                let single = ch.to_string();
                if let Some(&id) = self.piece_to_id.get(&single) {
                    out.push(id);
                }
            }
        }
        out
    }
}
