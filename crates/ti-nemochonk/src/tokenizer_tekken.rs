use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, RwLock};

use ti_format::gguf::{GgufArray, GgufModel, GgufValue};
use ti_format::json::{parse_json, JVal};

pub const TEKKEN_VOCAB_SIZE: usize = 262_144;
pub const TEKKEN_UNK_ID: i32 = 0;
pub const TEKKEN_BOS_ID: i32 = 1;
pub const TEKKEN_EOS_ID: i32 = 2;
pub const TEKKEN_INST_OPEN_ID: i32 = 3;
pub const TEKKEN_INST_CLOSE_ID: i32 = 4;
pub const TEKKEN_AVAIL_TOOLS_OPEN_ID: i32 = 5;
pub const TEKKEN_AVAIL_TOOLS_CLOSE_ID: i32 = 6;
pub const TEKKEN_TOOL_RESULTS_OPEN_ID: i32 = 7;
pub const TEKKEN_TOOL_RESULTS_CLOSE_ID: i32 = 8;
pub const TEKKEN_TOOL_CALLS_ID: i32 = 9;
pub const TEKKEN_IMG_ID: i32 = 10;
pub const TEKKEN_PAD_ID: i32 = 11;
pub const TEKKEN_SYSTEM_OPEN_ID: i32 = 17;
pub const TEKKEN_SYSTEM_CLOSE_ID: i32 = 18;
pub const TEKKEN_ARGS_ID: i32 = 32;
pub const TEKKEN_CALL_ID_ID: i32 = 33;
pub const TEKKEN_THINK_OPEN_ID: i32 = 34;
pub const TEKKEN_THINK_CLOSE_ID: i32 = 35;
pub const TEKKEN_MODEL_SETTINGS_OPEN_ID: i32 = 36;
pub const TEKKEN_MODEL_SETTINGS_CLOSE_ID: i32 = 37;

pub const TEKKEN_BOS_STR: &str = "<s>";
pub const TEKKEN_EOS_STR: &str = "</s>";
pub const TEKKEN_INST_OPEN_STR: &str = "[INST]";
pub const TEKKEN_INST_CLOSE_STR: &str = "[/INST]";
pub const TEKKEN_AVAIL_TOOLS_OPEN_STR: &str = "[AVAILABLE_TOOLS]";
pub const TEKKEN_AVAIL_TOOLS_CLOSE_STR: &str = "[/AVAILABLE_TOOLS]";
pub const TEKKEN_TOOL_RESULTS_OPEN_STR: &str = "[TOOL_RESULTS]";
pub const TEKKEN_TOOL_RESULTS_CLOSE_STR: &str = "[/TOOL_RESULTS]";
pub const TEKKEN_TOOL_CALLS_STR: &str = "[TOOL_CALLS]";
pub const TEKKEN_SYSTEM_OPEN_STR: &str = "[SYSTEM_PROMPT]";
pub const TEKKEN_SYSTEM_CLOSE_STR: &str = "[/SYSTEM_PROMPT]";
pub const TEKKEN_ARGS_STR: &str = "[ARGS]";
pub const TEKKEN_CALL_ID_STR: &str = "[CALL_ID]";
pub const TEKKEN_THINK_OPEN_STR: &str = "[THINK]";
pub const TEKKEN_THINK_CLOSE_STR: &str = "[/THINK]";
pub const TEKKEN_MODEL_SETTINGS_OPEN_STR: &str = "[MODEL_SETTINGS]";
pub const TEKKEN_MODEL_SETTINGS_CLOSE_STR: &str = "[/MODEL_SETTINGS]";

const TEKKEN_BPE_CACHE_MAX_ENTRIES: usize = 65_536;
const TEKKEN_BPE_CACHE_MAX_WORD_BYTES: usize = 128;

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
fn is_unicode_letter(c: char) -> bool {
    c.is_alphabetic() && !c.is_numeric()
}

#[inline]
fn is_letter_or_mark(c: char) -> bool {
    is_unicode_letter(c) || is_combining_mark(c)
}

#[inline]
fn is_tekken_a(c: char) -> bool {
    is_letter_or_mark(c) && !c.is_ascii_lowercase()
}

#[inline]
fn is_tekken_b(c: char) -> bool {
    is_letter_or_mark(c) && !c.is_ascii_uppercase()
}

#[inline]
fn is_opt_word_prefix(c: char) -> bool {
    c != '\r' && c != '\n' && !is_unicode_letter(c) && !c.is_numeric()
}

#[inline]
fn is_non_ws_non_ln(c: char) -> bool {
    !c.is_whitespace() && !is_unicode_letter(c) && !c.is_numeric()
}

fn match_a_star_b_plus(s: &str, start: usize) -> Option<usize> {
    let mut a_stops = Vec::with_capacity(16);
    a_stops.push(start);
    let mut pos = start;
    for (off, ch) in s[start..].char_indices() {
        if is_tekken_a(ch) {
            pos = start + off + ch.len_utf8();
            a_stops.push(pos);
        } else {
            break;
        }
    }
    let _ = pos;
    for &a_end in a_stops.iter().rev() {
        let mut b_end = a_end;
        for (off, ch) in s[a_end..].char_indices() {
            if is_tekken_b(ch) {
                b_end = a_end + off + ch.len_utf8();
            } else {
                break;
            }
        }
        if b_end > a_end {
            return Some(b_end);
        }
    }
    None
}

fn match_a_plus_b_star(s: &str, start: usize) -> Option<usize> {
    let mut a_end = start;
    for (off, ch) in s[start..].char_indices() {
        if is_tekken_a(ch) {
            a_end = start + off + ch.len_utf8();
        } else {
            break;
        }
    }
    if a_end == start {
        return None;
    }
    let mut b_end = a_end;
    for (off, ch) in s[a_end..].char_indices() {
        if is_tekken_b(ch) {
            b_end = a_end + off + ch.len_utf8();
        } else {
            break;
        }
    }
    Some(b_end)
}

pub fn split_tekken_num3(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut i = 0usize;
    let n = s.len();

    while i < n {
        let rem = &s[i..];
        let Some(c0) = rem.chars().next() else {
            break;
        };
        let p1 = i + c0.len_utf8();

        if is_opt_word_prefix(c0) {
            if let Some(end) = match_a_star_b_plus(s, p1) {
                out.push(&s[i..end]);
                i = end;
                continue;
            }
        }
        if let Some(end) = match_a_star_b_plus(s, i) {
            out.push(&s[i..end]);
            i = end;
            continue;
        }

        if is_opt_word_prefix(c0) {
            if let Some(end) = match_a_plus_b_star(s, p1) {
                out.push(&s[i..end]);
                i = end;
                continue;
            }
        }
        if let Some(end) = match_a_plus_b_star(s, i) {
            out.push(&s[i..end]);
            i = end;
            continue;
        }

        if c0.is_numeric() {
            let mut digit_ends: Vec<usize> = Vec::with_capacity(16);
            for (off, ch) in rem.char_indices() {
                if ch.is_numeric() {
                    digit_ends.push(i + off + ch.len_utf8());
                } else {
                    break;
                }
            }
            let total_digits = digit_ends.len();
            let first_group = match total_digits % 3 {
                0 => 3,
                r => r,
            };
            let end = digit_ends[first_group - 1];
            out.push(&s[i..end]);
            i = end;
            continue;
        }

        let punct_start = if c0 == ' ' {
            s[p1..]
                .chars()
                .next()
                .filter(|&c1| is_non_ws_non_ln(c1))
                .map(|_| p1)
        } else if is_non_ws_non_ln(c0) {
            Some(i)
        } else {
            None
        };
        if let Some(ps) = punct_start {
            let mut end = ps;
            for (off, ch) in s[ps..].char_indices() {
                if is_non_ws_non_ln(ch) {
                    end = ps + off + ch.len_utf8();
                } else {
                    break;
                }
            }
            while end < n {
                let Some(ch) = s[end..].chars().next() else {
                    break;
                };
                if ch == '\r' || ch == '\n' || ch == '/' {
                    end += ch.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&s[i..end]);
            i = end;
            continue;
        }

        if c0.is_whitespace() {
            let mut ws_ends: Vec<(usize, char)> = Vec::with_capacity(16);
            for (off, ch) in rem.char_indices() {
                if ch.is_whitespace() {
                    ws_ends.push((i + off + ch.len_utf8(), ch));
                } else {
                    break;
                }
            }
            let mut last_nl_end: Option<usize> = None;
            for &(end_pos, ch) in &ws_ends {
                if ch == '\r' || ch == '\n' {
                    last_nl_end = Some(end_pos);
                }
            }
            if let Some(nl_end) = last_nl_end {
                out.push(&s[i..nl_end]);
                i = nl_end;
                continue;
            }
            let ws_full_end = ws_ends[ws_ends.len() - 1].0;
            if ws_full_end == n {
                out.push(&s[i..ws_full_end]);
                i = ws_full_end;
                continue;
            }
            if ws_ends.len() >= 2 {
                let trimmed_end = ws_ends[ws_ends.len() - 2].0;
                out.push(&s[i..trimmed_end]);
                i = trimmed_end;
                continue;
            }
            out.push(&s[i..ws_full_end]);
            i = ws_full_end;
            continue;
        }

        out.push(&s[i..p1]);
        i = p1;
    }

    out
}

#[derive(Clone, Debug)]
struct AddedSpecial {
    content: String,
    id: i32,
}

struct TekkenWordCache {
    map: BTreeMap<Arc<str>, Vec<i32>>,
    order: VecDeque<Arc<str>>,
}

impl TekkenWordCache {
    fn new() -> Self {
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
        while self.map.len() >= TEKKEN_BPE_CACHE_MAX_ENTRIES {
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
    }
}

fn build_gpt2_byte_tables() -> ([char; 256], BTreeMap<char, u8>) {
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
            let c = char::from_u32(256 + next_extra).unwrap_or('\u{0100}');
            next_extra += 1;
            c
        };
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, bu);
    }
    (byte_to_char, char_to_byte)
}

#[inline]
fn utf8_char_len(b0: u8) -> usize {
    if b0 < 0x80 {
        1
    } else if b0 & 0xE0 == 0xC0 {
        2
    } else if b0 & 0xF0 == 0xE0 {
        3
    } else {
        4
    }
}

pub struct TekkenTokenizer {
    id_to_piece: Vec<String>,
    is_control: Vec<bool>,
    is_added: Vec<bool>,
    piece_to_id: BTreeMap<String, i32>,
    merges: BTreeMap<(String, String), usize>,
    added_by_first_byte: [Vec<AddedSpecial>; 256],
    byte_to_char: [char; 256],
    char_to_byte: BTreeMap<char, u8>,
    bpe_cache: RwLock<TekkenWordCache>,
    pub ignore_merges: bool,
    pub add_bos_token: bool,
    pub add_eos_token: bool,
    pub bos_id: i32,
    pub eos_id: i32,
    pub unk_id: i32,
    pub pad_id: i32,
    pub think_open_id: Option<i32>,
    pub think_close_id: Option<i32>,
    pub tool_calls_id: Option<i32>,
    pub args_id: Option<i32>,
}

impl TekkenTokenizer {
    pub fn from_gguf(m: &GgufModel) -> Result<Self, String> {
        let tokens = m
            .meta("tokenizer.ggml.tokens")
            .and_then(|v| v.as_str_slice())
            .ok_or_else(|| "GGUF missing tokenizer.ggml.tokens".to_string())?
            .to_vec();
        let merges = m
            .meta("tokenizer.ggml.merges")
            .and_then(|v| v.as_str_slice())
            .map(|s| s.to_vec())
            .unwrap_or_default();
        let token_types: Vec<i32> = match m.meta("tokenizer.ggml.token_type") {
            Some(GgufValue::Array(GgufArray::I32(v))) => v.clone(),
            Some(GgufValue::Array(GgufArray::U32(v))) => v.iter().map(|&x| x as i32).collect(),
            _ => Vec::new(),
        };
        let bos_id = m
            .meta("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_i32())
            .unwrap_or(TEKKEN_BOS_ID);
        let eos_id = m
            .meta("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_i32())
            .unwrap_or(TEKKEN_EOS_ID);
        let unk_id = m
            .meta("tokenizer.ggml.unknown_token_id")
            .and_then(|v| v.as_i32())
            .unwrap_or(TEKKEN_UNK_ID);
        let pad_id = m
            .meta("tokenizer.ggml.padding_token_id")
            .and_then(|v| v.as_i32())
            .unwrap_or(TEKKEN_PAD_ID);
        let add_bos_token = m
            .meta("tokenizer.ggml.add_bos_token")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let add_eos_token = m
            .meta("tokenizer.ggml.add_eos_token")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let ignore_merges = m
            .meta("tokenizer.ggml.ignore_merges")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        Self::from_parts(
            tokens,
            merges,
            token_types,
            bos_id,
            eos_id,
            unk_id,
            pad_id,
            add_bos_token,
            add_eos_token,
            ignore_merges,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        tokens: Vec<String>,
        merges_raw: Vec<String>,
        token_types: Vec<i32>,
        bos_id: i32,
        eos_id: i32,
        unk_id: i32,
        pad_id: i32,
        add_bos_token: bool,
        add_eos_token: bool,
        ignore_merges: bool,
    ) -> Result<Self, String> {
        if tokens.is_empty() {
            return Err("TekkenTokenizer requires non-empty vocab".to_string());
        }
        let n_vocab = tokens.len();
        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let mut is_control = vec![false; n_vocab];
        let mut is_added = vec![false; n_vocab];
        let mut piece_to_id = BTreeMap::new();
        let mut added_by_first_byte: [Vec<AddedSpecial>; 256] =
            core::array::from_fn(|_| Vec::new());

        for (idx, piece) in tokens.iter().enumerate() {
            let id = idx as i32;
            let ttype = token_types.get(idx).copied().unwrap_or(1);
            let ctrl = ttype == 3;
            let user_def = ttype == 4;
            let special_slot = ctrl || user_def;
            is_control[idx] = ctrl;
            is_added[idx] = special_slot;
            if ttype != 5 {
                piece_to_id.entry(piece.clone()).or_insert(id);
            }
            if special_slot && !piece.is_empty() {
                if let Some(&b0) = piece.as_bytes().first() {
                    added_by_first_byte[b0 as usize].push(AddedSpecial {
                        content: piece.clone(),
                        id,
                    });
                }
            }
        }

        for bucket in &mut added_by_first_byte {
            bucket.sort_by(|a, b| {
                b.content
                    .len()
                    .cmp(&a.content.len())
                    .then_with(|| a.content.cmp(&b.content))
                    .then_with(|| a.id.cmp(&b.id))
            });
        }

        let mut merges = BTreeMap::new();
        for (rank, entry) in merges_raw.iter().enumerate() {
            if let Some((a, b)) = entry.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank);
            }
        }

        let think_open_id = piece_to_id.get(TEKKEN_THINK_OPEN_STR).copied();
        let think_close_id = piece_to_id.get(TEKKEN_THINK_CLOSE_STR).copied();
        let tool_calls_id = piece_to_id.get(TEKKEN_TOOL_CALLS_STR).copied();
        let args_id = piece_to_id.get(TEKKEN_ARGS_STR).copied();

        Ok(Self {
            id_to_piece: tokens,
            is_control,
            is_added,
            piece_to_id,
            merges,
            added_by_first_byte,
            byte_to_char,
            char_to_byte,
            bpe_cache: RwLock::new(TekkenWordCache::new()),
            ignore_merges,
            add_bos_token,
            add_eos_token,
            bos_id,
            eos_id,
            unk_id,
            pad_id,
            think_open_id,
            think_close_id,
            tool_calls_id,
            args_id,
        })
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.id_to_piece.len()
    }

    #[inline]
    pub fn is_control_token(&self, id: i32) -> bool {
        if id < 0 || (id as usize) >= self.is_control.len() {
            true
        } else {
            self.is_control[id as usize]
        }
    }

    #[inline]
    pub fn is_added_token(&self, id: i32) -> bool {
        if id < 0 || (id as usize) >= self.is_added.len() {
            false
        } else {
            self.is_added[id as usize]
        }
    }

    pub fn encode(&self, text: &str, add_bos: bool, parse_special: bool) -> Vec<i32> {
        let mut out = Vec::new();
        if add_bos && self.bos_id >= 0 && (self.bos_id as usize) < self.id_to_piece.len() {
            out.push(self.bos_id);
        }
        if parse_special {
            self.encode_with_specials(text, &mut out);
        } else {
            self.encode_plain(text, &mut out);
        }
        out
    }

    fn encode_with_specials(&self, text: &str, out: &mut Vec<i32>) {
        let b = text.as_bytes();
        let mut i = 0usize;
        let mut plain_start = 0usize;
        while i < b.len() {
            let bucket = &self.added_by_first_byte[b[i] as usize];
            let mut matched: Option<&AddedSpecial> = None;
            for cand in bucket {
                if b[i..].starts_with(cand.content.as_bytes()) {
                    matched = Some(cand);
                    break;
                }
            }
            if let Some(sp) = matched {
                if i > plain_start {
                    self.encode_plain(&text[plain_start..i], out);
                }
                out.push(sp.id);
                i += sp.content.len();
                plain_start = i;
            } else {
                let ch_len = utf8_char_len(b[i]);
                i = (i + ch_len).min(b.len());
            }
        }
        if plain_start < text.len() {
            self.encode_plain(&text[plain_start..], out);
        }
    }

    pub fn encode_plain(&self, s: &str, out: &mut Vec<i32>) {
        for piece in split_tekken_num3(s) {
            self.encode_plain_piece(piece, out);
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
        if let Some(ids) = cached {
            out.extend_from_slice(&ids);
            return;
        }
        let ids = self.bpe_encode_word(&byte_level);
        if byte_level.len() <= TEKKEN_BPE_CACHE_MAX_WORD_BYTES {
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
            for idx in 0..(parts.len() - 1) {
                if let Some(&rank) = self.merges.get(&(parts[idx].clone(), parts[idx + 1].clone())) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = Some((parts[idx].clone(), parts[idx + 1].clone()));
                    }
                }
            }
            let Some((la, lb)) = best_pair else {
                break;
            };
            let mut next = Vec::with_capacity(parts.len());
            let mut idx = 0usize;
            while idx < parts.len() {
                if idx + 1 < parts.len() && parts[idx] == la && parts[idx + 1] == lb {
                    let mut merged = String::with_capacity(la.len() + lb.len());
                    merged.push_str(&la);
                    merged.push_str(&lb);
                    next.push(merged);
                    idx += 2;
                } else {
                    next.push(parts[idx].clone());
                    idx += 1;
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

    pub fn token_bytes(&self, id: i32, skip_control_tokens: bool) -> Vec<u8> {
        if id < 0 || (id as usize) >= self.id_to_piece.len() {
            return Vec::new();
        }
        let idx = id as usize;
        if skip_control_tokens && self.is_control[idx] {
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

    pub fn decode(&self, ids: &[i32], skip_control_tokens: bool) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            bytes.extend_from_slice(&self.token_bytes(id, skip_control_tokens));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn encode_chat_prompt(
        &self,
        messages: &[TekkenChatMessage],
        tools: &[TekkenToolSpec],
        settings: &TekkenModelSettings,
        add_generation_prompt: bool,
    ) -> Vec<i32> {
        let segs = build_nemochonk_segments(messages, tools, settings, add_generation_prompt);
        let mut out = Vec::new();
        for seg in segs {
            if seg.allow_special {
                self.encode_with_specials(&seg.text, &mut out);
            } else {
                self.encode_plain(&seg.text, &mut out);
            }
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TekkenReasoningEffort {
    Low,
    Medium,
    High,
    Max,
    None,
}

impl TekkenReasoningEffort {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Max => "max",
            Self::None => "none",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TekkenModelSettings {
    pub reasoning_effort: TekkenReasoningEffort,
    pub json_schema: Option<String>,
}

impl Default for TekkenModelSettings {
    fn default() -> Self {
        Self {
            reasoning_effort: TekkenReasoningEffort::High,
            json_schema: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TekkenToolSpec {
    pub name: String,
    pub description: String,
    pub parameters_json: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TekkenToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TekkenChatMessage {
    pub role: String,
    pub content: String,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<TekkenToolCall>,
    pub tool_call_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TekkenPromptSegment {
    pub text: String,
    pub allow_special: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TekkenParsedCompletion {
    pub reasoning_content: String,
    pub content: String,
    pub tool_calls: Vec<TekkenToolCall>,
}

fn json_escape_str(s: &str) -> String {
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

fn format_available_tools_json(tools: &[TekkenToolSpec]) -> String {
    let mut out = String::from("[");
    for (idx, t) in tools.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let params = if t.parameters_json.trim().is_empty() {
            "{}"
        } else {
            t.parameters_json.trim()
        };
        out.push_str("{\"type\":\"function\",\"function\":{\"name\":");
        out.push_str(&json_escape_str(&t.name));
        out.push_str(",\"description\":");
        out.push_str(&json_escape_str(&t.description));
        out.push_str(",\"parameters\":");
        out.push_str(params);
        out.push_str("}}");
    }
    out.push(']');
    out
}

fn format_model_settings_json(settings: &TekkenModelSettings) -> String {
    let mut out = String::from("{\"reasoning_effort\":");
    out.push_str(&json_escape_str(settings.reasoning_effort.as_str()));
    if let Some(schema) = &settings.json_schema {
        let trimmed = schema.trim();
        if !trimmed.is_empty() {
            out.push_str(",\"json_schema\":");
            out.push_str(trimmed);
        }
    }
    out.push('}');
    out
}

fn push_seg(segs: &mut Vec<TekkenPromptSegment>, text: String, allow_special: bool) {
    if text.is_empty() {
        return;
    }
    if let Some(last) = segs.last_mut() {
        if last.allow_special == allow_special {
            last.text.push_str(&text);
            return;
        }
    }
    segs.push(TekkenPromptSegment {
        text,
        allow_special,
    });
}

pub fn build_nemochonk_segments(
    messages: &[TekkenChatMessage],
    tools: &[TekkenToolSpec],
    settings: &TekkenModelSettings,
    add_generation_prompt: bool,
) -> Vec<TekkenPromptSegment> {
    let mut segs: Vec<TekkenPromptSegment> = Vec::new();
    push_seg(&mut segs, TEKKEN_BOS_STR.to_string(), true);

    let mut idx = 0usize;
    let mut system_parts: Vec<&str> = Vec::new();
    while idx < messages.len() && messages[idx].role == "system" {
        if !messages[idx].content.is_empty() {
            system_parts.push(&messages[idx].content);
        }
        idx += 1;
    }
    if !system_parts.is_empty() {
        push_seg(&mut segs, TEKKEN_SYSTEM_OPEN_STR.to_string(), true);
        push_seg(&mut segs, system_parts.join("\n\n"), false);
        push_seg(&mut segs, TEKKEN_SYSTEM_CLOSE_STR.to_string(), true);
    }

    if !tools.is_empty() {
        push_seg(&mut segs, TEKKEN_AVAIL_TOOLS_OPEN_STR.to_string(), true);
        push_seg(&mut segs, format_available_tools_json(tools), false);
        push_seg(&mut segs, TEKKEN_AVAIL_TOOLS_CLOSE_STR.to_string(), true);
    }

    push_seg(&mut segs, TEKKEN_MODEL_SETTINGS_OPEN_STR.to_string(), true);
    push_seg(&mut segs, format_model_settings_json(settings), false);
    push_seg(&mut segs, TEKKEN_MODEL_SETTINGS_CLOSE_STR.to_string(), true);

    let mut pending_call_ids: Vec<String> = Vec::new();

    while idx < messages.len() {
        let role = messages[idx].role.as_str();
        if role == "user" {
            let mut merged = String::new();
            while idx < messages.len() && messages[idx].role == "user" {
                if !merged.is_empty() {
                    merged.push_str("\n\n");
                }
                merged.push_str(&messages[idx].content);
                idx += 1;
            }
            push_seg(&mut segs, TEKKEN_INST_OPEN_STR.to_string(), true);
            push_seg(&mut segs, merged, false);
            push_seg(&mut segs, TEKKEN_INST_CLOSE_STR.to_string(), true);
            pending_call_ids.clear();
        } else if role == "assistant" {
            let msg = &messages[idx];
            let is_last_prefix = !add_generation_prompt && idx + 1 == messages.len();
            if let Some(rc) = &msg.reasoning_content {
                if !rc.is_empty() {
                    push_seg(&mut segs, TEKKEN_THINK_OPEN_STR.to_string(), true);
                    push_seg(&mut segs, rc.clone(), false);
                    push_seg(&mut segs, TEKKEN_THINK_CLOSE_STR.to_string(), true);
                }
            }
            if !msg.content.is_empty() {
                push_seg(&mut segs, msg.content.clone(), false);
            }
            pending_call_ids.clear();
            for tc in &msg.tool_calls {
                push_seg(&mut segs, TEKKEN_TOOL_CALLS_STR.to_string(), true);
                push_seg(&mut segs, tc.name.clone(), false);
                push_seg(&mut segs, TEKKEN_ARGS_STR.to_string(), true);
                let args = if tc.arguments_json.trim().is_empty() {
                    "{}".to_string()
                } else {
                    tc.arguments_json.trim().to_string()
                };
                push_seg(&mut segs, args, false);
                pending_call_ids.push(tc.id.clone());
            }
            if !is_last_prefix {
                push_seg(&mut segs, TEKKEN_EOS_STR.to_string(), true);
            }
            idx += 1;
        } else if role == "tool" {
            let mut tool_group: Vec<&TekkenChatMessage> = Vec::new();
            while idx < messages.len() && messages[idx].role == "tool" {
                tool_group.push(&messages[idx]);
                idx += 1;
            }
            if !pending_call_ids.is_empty() && tool_group.len() > 1 {
                let mut ordered: Vec<&TekkenChatMessage> = Vec::with_capacity(tool_group.len());
                let mut used = vec![false; tool_group.len()];
                for cid in &pending_call_ids {
                    for (j, tm) in tool_group.iter().enumerate() {
                        if !used[j] && tm.tool_call_id.as_deref() == Some(cid.as_str()) {
                            ordered.push(*tm);
                            used[j] = true;
                            break;
                        }
                    }
                }
                for (j, tm) in tool_group.iter().enumerate() {
                    if !used[j] {
                        ordered.push(*tm);
                    }
                }
                for tm in ordered {
                    push_seg(&mut segs, TEKKEN_TOOL_RESULTS_OPEN_STR.to_string(), true);
                    push_seg(&mut segs, tm.content.clone(), false);
                    push_seg(&mut segs, TEKKEN_TOOL_RESULTS_CLOSE_STR.to_string(), true);
                }
            } else {
                for tm in tool_group {
                    push_seg(&mut segs, TEKKEN_TOOL_RESULTS_OPEN_STR.to_string(), true);
                    push_seg(&mut segs, tm.content.clone(), false);
                    push_seg(&mut segs, TEKKEN_TOOL_RESULTS_CLOSE_STR.to_string(), true);
                }
            }
            pending_call_ids.clear();
        } else {
            idx += 1;
        }
    }

    if add_generation_prompt && settings.reasoning_effort == TekkenReasoningEffort::None {
        push_seg(&mut segs, TEKKEN_THINK_OPEN_STR.to_string(), true);
        push_seg(&mut segs, TEKKEN_THINK_CLOSE_STR.to_string(), true);
    }

    segs
}

pub fn format_nemochonk_prompt(
    messages: &[TekkenChatMessage],
    tools: &[TekkenToolSpec],
    settings: &TekkenModelSettings,
    add_generation_prompt: bool,
) -> String {
    let segs = build_nemochonk_segments(messages, tools, settings, add_generation_prompt);
    let total_len: usize = segs.iter().map(|s| s.text.len()).sum();
    let mut out = String::with_capacity(total_len);
    for seg in segs {
        out.push_str(&seg.text);
    }
    out
}

fn scan_json_end(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() && b[i].is_ascii_whitespace() {
        i += 1;
    }
    if i >= b.len() || (b[i] != b'{' && b[i] != b'[') {
        return None;
    }
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escape = false;
    while i < b.len() {
        let ch = b[i];
        if in_str {
            if escape {
                escape = false;
            } else if ch == b'\\' {
                escape = true;
            } else if ch == b'"' {
                in_str = false;
            }
        } else {
            match ch {
                b'"' => in_str = true,
                b'{' | b'[' => depth += 1,
                b'}' | b']' => {
                    depth = depth.checked_sub(1)?;
                    if depth == 0 {
                        return Some(i + 1);
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    None
}

fn parse_tool_calls_tail(tail: &str) -> (Vec<TekkenToolCall>, String) {
    let mut calls = Vec::new();
    let mut leftover = String::new();
    let mut rem = tail;
    let mut seq = 0usize;

    while let Some(pos) = rem.find(TEKKEN_TOOL_CALLS_STR) {
        let before = &rem[..pos];
        if !before.trim().is_empty() {
            if !leftover.is_empty() {
                leftover.push('\n');
            }
            leftover.push_str(before.trim());
        }
        let after_marker = &rem[pos + TEKKEN_TOOL_CALLS_STR.len()..];
        let Some(args_pos) = after_marker.find(TEKKEN_ARGS_STR) else {
            leftover.push_str(&rem[pos..]);
            return (calls, leftover);
        };
        let fn_name = after_marker[..args_pos].trim();
        let after_args = &after_marker[args_pos + TEKKEN_ARGS_STR.len()..];
        let next_call_pos = after_args
            .find(TEKKEN_TOOL_CALLS_STR)
            .unwrap_or(after_args.len());
        let candidate_slice = &after_args[..next_call_pos];
        let (args_json, consumed_len) = if let Some(json_end) = scan_json_end(candidate_slice) {
            let raw_json = candidate_slice[..json_end].trim();
            let normalized = match parse_json(raw_json.as_bytes(), true) {
                Ok(JVal::Obj(_)) => raw_json.to_string(),
                _ => raw_json.to_string(),
            };
            (normalized, json_end)
        } else {
            let trimmed = candidate_slice.trim();
            let val = if trimmed.is_empty() {
                "{}".to_string()
            } else {
                trimmed.to_string()
            };
            (val, next_call_pos)
        };
        if !fn_name.is_empty() {
            seq += 1;
            calls.push(TekkenToolCall {
                id: format!("call_{seq}"),
                name: fn_name.to_string(),
                arguments_json: args_json,
            });
        }
        rem = &after_args[consumed_len..];
    }

    if !rem.trim().is_empty() {
        if !leftover.is_empty() {
            leftover.push('\n');
        }
        leftover.push_str(rem.trim());
    }
    (calls, leftover)
}

pub fn parse_nemochonk_completion(raw: &str, started_in_think: bool) -> TekkenParsedCompletion {
    let cleaned = raw.trim_end_matches(TEKKEN_EOS_STR);
    let (reasoning, after_think) = if started_in_think {
        let stripped = cleaned
            .strip_prefix(TEKKEN_THINK_OPEN_STR)
            .unwrap_or(cleaned);
        if let Some(close_pos) = stripped.find(TEKKEN_THINK_CLOSE_STR) {
            (
                stripped[..close_pos].trim_matches('\n').to_string(),
                &stripped[close_pos + TEKKEN_THINK_CLOSE_STR.len()..],
            )
        } else {
            (stripped.trim_matches('\n').to_string(), "")
        }
    } else if let Some(open_pos) = cleaned.find(TEKKEN_THINK_OPEN_STR) {
        let lead = cleaned[..open_pos].trim();
        let after_open = &cleaned[open_pos + TEKKEN_THINK_OPEN_STR.len()..];
        if lead.is_empty() {
            if let Some(close_pos) = after_open.find(TEKKEN_THINK_CLOSE_STR) {
                (
                    after_open[..close_pos].trim_matches('\n').to_string(),
                    &after_open[close_pos + TEKKEN_THINK_CLOSE_STR.len()..],
                )
            } else {
                (after_open.trim_matches('\n').to_string(), "")
            }
        } else {
            (String::new(), cleaned)
        }
    } else if let Some(close_pos) = cleaned.find(TEKKEN_THINK_CLOSE_STR) {
        (
            cleaned[..close_pos].trim_matches('\n').to_string(),
            &cleaned[close_pos + TEKKEN_THINK_CLOSE_STR.len()..],
        )
    } else {
        (String::new(), cleaned)
    };

    if after_think.contains(TEKKEN_TOOL_CALLS_STR) {
        let (tool_calls, content) = parse_tool_calls_tail(after_think);
        TekkenParsedCompletion {
            reasoning_content: reasoning,
            content,
            tool_calls,
        }
    } else {
        TekkenParsedCompletion {
            reasoning_content: reasoning,
            content: after_think.trim().to_string(),
            tool_calls: Vec::new(),
        }
    }
}

pub fn parse_nemochonk_completion_tokens(
    tok: &TekkenTokenizer,
    token_ids: &[i32],
    started_in_think: bool,
) -> TekkenParsedCompletion {
    let mut raw = String::new();
    let mut buf_ids: Vec<i32> = Vec::new();
    let flush = |buf: &mut Vec<i32>, dst: &mut String| {
        if !buf.is_empty() {
            dst.push_str(&tok.decode(buf, true));
            buf.clear();
        }
    };
    for &tid in token_ids {
        if tid == tok.eos_id {
            break;
        }
        if tok.think_open_id == Some(tid) {
            flush(&mut buf_ids, &mut raw);
            raw.push_str(TEKKEN_THINK_OPEN_STR);
        } else if tok.think_close_id == Some(tid) {
            flush(&mut buf_ids, &mut raw);
            raw.push_str(TEKKEN_THINK_CLOSE_STR);
        } else if tok.tool_calls_id == Some(tid) {
            flush(&mut buf_ids, &mut raw);
            raw.push_str(TEKKEN_TOOL_CALLS_STR);
        } else if tok.args_id == Some(tid) {
            flush(&mut buf_ids, &mut raw);
            raw.push_str(TEKKEN_ARGS_STR);
        } else {
            buf_ids.push(tid);
        }
    }
    flush(&mut buf_ids, &mut raw);
    parse_nemochonk_completion(&raw, started_in_think)
}
