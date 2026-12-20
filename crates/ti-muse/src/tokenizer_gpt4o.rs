use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, VecDeque};
use std::sync::{Arc, RwLock};

use ti_format::gguf::{GgufArray, GgufModel, GgufValue};
use ti_format::json::{parse_json, JVal};

use crate::config::{
    MUSE_BOS_TOKEN_ID, MUSE_EOM_TOKEN_ID, MUSE_EOS_TOKEN_ID, MUSE_EOT_TOKEN_ID,
    MUSE_MESSAGE_TOKEN_ID, MUSE_PAD_TOKEN_ID, MUSE_START_TOKEN_ID,
};

pub const MUSE_BOS_STR: &str = "<|begin_of_text|>";
pub const MUSE_EOS_STR: &str = "<|end_of_text|>";
pub const MUSE_EOM_STR: &str = "<|eom|>";
pub const MUSE_EOT_STR: &str = "<|eot|>";
pub const MUSE_PAD_STR: &str = "<|pad|>";
pub const MUSE_START_STR: &str = "<|start|>";
pub const MUSE_MESSAGE_STR: &str = "<|message|>";

const GPT4O_BPE_CACHE_MAX_ENTRIES: usize = 65_536;
const GPT4O_BPE_CACHE_MAX_WORD_BYTES: usize = 128;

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
fn is_upper_ascii(c: char) -> bool {
    is_letter_or_mark(c) && !c.is_ascii_lowercase()
}

#[inline]
fn is_lower_ascii(c: char) -> bool {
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

#[inline]
fn match_contraction_ci(s: &str, pos: usize) -> usize {
    let b = s.as_bytes();
    if pos + 1 >= b.len() || b[pos] != b'\'' {
        return pos;
    }
    match b[pos + 1].to_ascii_lowercase() {
        b's' | b't' | b'm' | b'd' => pos + 2,
        b'r' if pos + 2 < b.len() && b[pos + 2].eq_ignore_ascii_case(&b'e') => pos + 3,
        b'v' if pos + 2 < b.len() && b[pos + 2].eq_ignore_ascii_case(&b'e') => pos + 3,
        b'l' if pos + 2 < b.len() && b[pos + 2].eq_ignore_ascii_case(&b'l') => pos + 3,
        _ => pos,
    }
}

fn match_upper_star_lower_plus(s: &str, start: usize) -> Option<usize> {
    let mut a_stops = Vec::with_capacity(16);
    a_stops.push(start);
    for (off, ch) in s[start..].char_indices() {
        if is_upper_ascii(ch) {
            a_stops.push(start + off + ch.len_utf8());
        } else {
            break;
        }
    }
    for &a_end in a_stops.iter().rev() {
        let mut b_end = a_end;
        for (off, ch) in s[a_end..].char_indices() {
            if is_lower_ascii(ch) {
                b_end = a_end + off + ch.len_utf8();
            } else {
                break;
            }
        }
        if b_end > a_end {
            return Some(match_contraction_ci(s, b_end));
        }
    }
    None
}

fn match_upper_plus_lower_star(s: &str, start: usize) -> Option<usize> {
    let mut a_end = start;
    for (off, ch) in s[start..].char_indices() {
        if is_upper_ascii(ch) {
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
        if is_lower_ascii(ch) {
            b_end = a_end + off + ch.len_utf8();
        } else {
            break;
        }
    }
    Some(match_contraction_ci(s, b_end))
}

pub fn split_gpt4o(s: &str) -> Vec<&str> {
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
            if let Some(end) = match_upper_star_lower_plus(s, p1) {
                out.push(&s[i..end]);
                i = end;
                continue;
            }
        }
        if let Some(end) = match_upper_star_lower_plus(s, i) {
            out.push(&s[i..end]);
            i = end;
            continue;
        }

        if is_opt_word_prefix(c0) {
            if let Some(end) = match_upper_plus_lower_star(s, p1) {
                out.push(&s[i..end]);
                i = end;
                continue;
            }
        }
        if let Some(end) = match_upper_plus_lower_star(s, i) {
            out.push(&s[i..end]);
            i = end;
            continue;
        }

        if c0.is_numeric() {
            let mut end = p1;
            let mut count = 1usize;
            for (off, ch) in s[p1..].char_indices() {
                if count >= 3 || !ch.is_numeric() {
                    break;
                }
                end = p1 + off + ch.len_utf8();
                count += 1;
            }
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
            if let Some(&(ws_full_end, _)) = ws_ends.last() {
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
        }

        out.push(&s[i..p1]);
        i = p1;
    }

    out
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

#[derive(Clone, Debug)]
struct AddedSpecial {
    content: String,
    id: i32,
}

struct WordCache {
    map: BTreeMap<Arc<str>, Vec<i32>>,
    order: VecDeque<Arc<str>>,
}

impl WordCache {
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
        while self.map.len() >= GPT4O_BPE_CACHE_MAX_ENTRIES {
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

#[derive(Clone, Copy)]
struct BpeSymbol {
    start: usize,
    len: usize,
    prev: Option<usize>,
    next: Option<usize>,
}

pub struct MuseTokenizer {
    id_to_piece: Vec<String>,
    is_control: Vec<bool>,
    is_added: Vec<bool>,
    piece_to_id: BTreeMap<String, i32>,
    merges: BTreeMap<(String, String), usize>,
    added_by_first_byte: [Vec<AddedSpecial>; 256],
    byte_to_char: [char; 256],
    char_to_byte: BTreeMap<char, u8>,
    bpe_cache: RwLock<WordCache>,
    pub pre_name: String,
    pub ignore_merges: bool,
    pub add_bos_token: bool,
    pub bos_id: i32,
    pub eos_id: i32,
    pub eot_id: i32,
    pub eom_id: i32,
    pub pad_id: i32,
    pub start_id: i32,
    pub message_id: i32,
}

impl MuseTokenizer {
    pub fn from_gguf(m: &GgufModel) -> Result<Self, String> {
        let tokens = m
            .meta("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_str_slice)
            .ok_or_else(|| "GGUF missing tokenizer.ggml.tokens".to_string())?
            .to_vec();
        let merges = m
            .meta("tokenizer.ggml.merges")
            .and_then(GgufValue::as_str_slice)
            .map(|s| s.to_vec())
            .unwrap_or_default();
        let token_types: Vec<i32> = match m.meta("tokenizer.ggml.token_type") {
            Some(GgufValue::Array(GgufArray::I32(v))) => v.clone(),
            Some(GgufValue::Array(GgufArray::U32(v))) => v.iter().map(|&x| x as i32).collect(),
            _ => Vec::new(),
        };
        let pre_name = m
            .meta("tokenizer.ggml.pre")
            .and_then(GgufValue::as_str)
            .unwrap_or("inkling2")
            .to_string();
        let bos_id = m
            .meta("tokenizer.ggml.bos_token_id")
            .and_then(GgufValue::as_i32)
            .unwrap_or(MUSE_BOS_TOKEN_ID);
        let eos_id = m
            .meta("tokenizer.ggml.eos_token_id")
            .and_then(GgufValue::as_i32)
            .unwrap_or(MUSE_EOS_TOKEN_ID);
        let eot_id = m
            .meta("tokenizer.ggml.eot_token_id")
            .and_then(GgufValue::as_i32)
            .unwrap_or(MUSE_EOT_TOKEN_ID);
        let pad_id = m
            .meta("tokenizer.ggml.padding_token_id")
            .and_then(GgufValue::as_i32)
            .unwrap_or(MUSE_PAD_TOKEN_ID);
        let add_bos_token = m
            .meta("tokenizer.ggml.add_bos_token")
            .and_then(GgufValue::as_bool)
            .unwrap_or(true);
        let default_ignore_merges = pre_name == "inkling2";
        let ignore_merges = m
            .meta("tokenizer.ggml.ignore_merges")
            .and_then(GgufValue::as_bool)
            .unwrap_or(default_ignore_merges);

        Self::from_parts(
            tokens,
            merges,
            token_types,
            pre_name,
            bos_id,
            eos_id,
            eot_id,
            pad_id,
            add_bos_token,
            ignore_merges,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        tokens: Vec<String>,
        merges_raw: Vec<String>,
        token_types: Vec<i32>,
        pre_name: String,
        bos_id: i32,
        eos_id: i32,
        eot_id_in: i32,
        pad_id: i32,
        add_bos_token: bool,
        ignore_merges: bool,
    ) -> Result<Self, String> {
        if tokens.is_empty() {
            return Err("MuseTokenizer requires non-empty vocab".to_string());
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

        let eot_id = piece_to_id
            .get(MUSE_EOT_STR)
            .copied()
            .unwrap_or(eot_id_in);
        let eom_id = piece_to_id
            .get(MUSE_EOM_STR)
            .copied()
            .unwrap_or(MUSE_EOM_TOKEN_ID);
        let start_id = piece_to_id
            .get(MUSE_START_STR)
            .copied()
            .unwrap_or(MUSE_START_TOKEN_ID);
        let message_id = piece_to_id
            .get(MUSE_MESSAGE_STR)
            .copied()
            .unwrap_or(MUSE_MESSAGE_TOKEN_ID);

        Ok(Self {
            id_to_piece: tokens,
            is_control,
            is_added,
            piece_to_id,
            merges,
            added_by_first_byte,
            byte_to_char,
            char_to_byte,
            bpe_cache: RwLock::new(WordCache::new()),
            pre_name,
            ignore_merges,
            add_bos_token,
            bos_id,
            eos_id,
            eot_id,
            eom_id,
            pad_id,
            start_id,
            message_id,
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
    pub fn is_stop_token(&self, id: i32) -> bool {
        id == self.eos_id || id == self.eot_id
    }

    pub fn token_piece(&self, id: i32) -> Option<&str> {
        if id < 0 {
            return None;
        }
        self.id_to_piece.get(id as usize).map(String::as_str)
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
        for piece in split_gpt4o(s) {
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
        if byte_level.len() <= GPT4O_BPE_CACHE_MAX_WORD_BYTES {
            let mut g = match self.bpe_cache.write() {
                Ok(guard) => guard,
                Err(p) => p.into_inner(),
            };
            g.insert(byte_level, ids.clone());
        }
        out.extend_from_slice(&ids);
    }

    fn lookup_merge_rank(&self, left: &str, right: &str) -> Option<usize> {
        self.merges
            .get(&(left.to_string(), right.to_string()))
            .copied()
    }

    fn bpe_encode_word(&self, word: &str) -> Vec<i32> {
        if self.ignore_merges {
            if let Some(&id) = self.piece_to_id.get(word) {
                if !self.is_added[id as usize] {
                    return vec![id];
                }
            }
        }
        let mut syms: Vec<BpeSymbol> = Vec::with_capacity(word.len());
        let mut prev: Option<usize> = None;
        for (start, ch) in word.char_indices() {
            let idx = syms.len();
            if let Some(p) = prev {
                syms[p].next = Some(idx);
            }
            syms.push(BpeSymbol {
                start,
                len: ch.len_utf8(),
                prev,
                next: None,
            });
            prev = Some(idx);
        }
        if syms.is_empty() {
            return Vec::new();
        }

        let mut heap: BinaryHeap<Reverse<(usize, usize, usize, usize)>> = BinaryHeap::new();
        for idx in 0..syms.len() {
            if let Some(nxt) = syms[idx].next {
                let ls = &word[syms[idx].start..syms[idx].start + syms[idx].len];
                let rs = &word[syms[nxt].start..syms[nxt].start + syms[nxt].len];
                if let Some(rank) = self.lookup_merge_rank(ls, rs) {
                    heap.push(Reverse((rank, idx, nxt, syms[idx].len + syms[nxt].len)));
                }
            }
        }

        while let Some(Reverse((_rank, left, right, merged_len))) = heap.pop() {
            if syms[left].len == 0
                || syms[right].len == 0
                || syms[left].next != Some(right)
                || syms[left].len + syms[right].len != merged_len
            {
                continue;
            }
            syms[left].len += syms[right].len;
            syms[right].len = 0;
            let right_next = syms[right].next;
            syms[left].next = right_next;
            if let Some(rn) = right_next {
                syms[rn].prev = Some(left);
            }

            if let Some(lp) = syms[left].prev {
                let ls = &word[syms[lp].start..syms[lp].start + syms[lp].len];
                let rs = &word[syms[left].start..syms[left].start + syms[left].len];
                if let Some(rank) = self.lookup_merge_rank(ls, rs) {
                    heap.push(Reverse((rank, lp, left, syms[lp].len + syms[left].len)));
                }
            }
            if let Some(rn) = right_next {
                let ls = &word[syms[left].start..syms[left].start + syms[left].len];
                let rs = &word[syms[rn].start..syms[rn].start + syms[rn].len];
                if let Some(rank) = self.lookup_merge_rank(ls, rs) {
                    heap.push(Reverse((rank, left, rn, syms[left].len + syms[rn].len)));
                }
            }
        }

        let mut out = Vec::with_capacity(syms.len());
        let mut cur = Some(0usize);
        while let Some(idx) = cur {
            let sym = syms[idx];
            if sym.len > 0 {
                let piece = &word[sym.start..sym.start + sym.len];
                if let Some(&id) = self.piece_to_id.get(piece) {
                    if !self.is_added[id as usize] {
                        out.push(id);
                    } else {
                        self.push_char_fallback(piece, &mut out);
                    }
                } else {
                    self.push_char_fallback(piece, &mut out);
                }
            }
            cur = sym.next;
        }
        out
    }

    fn push_char_fallback(&self, piece: &str, out: &mut Vec<i32>) {
        for ch in piece.chars() {
            let single = ch.to_string();
            if let Some(&id) = self.piece_to_id.get(&single) {
                if !self.is_added[id as usize] {
                    out.push(id);
                }
            }
        }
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
        let mut out = Vec::with_capacity(piece.len());
        for ch in piece.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                out.push(b);
            } else {
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
        out
    }

    pub fn decode_bytes(&self, ids: &[i32], skip_control_tokens: bool) -> Vec<u8> {
        let mut out = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            out.extend_from_slice(&self.token_bytes(id, skip_control_tokens));
        }
        out
    }

    pub fn decode(&self, ids: &[i32], skip_control_tokens: bool) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids, skip_control_tokens)).into_owned()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MuseReasoningEffort {
    Low,
    Medium,
    High,
    XHigh,
}

impl MuseReasoningEffort {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "xhigh" => Ok(Self::XHigh),
            other => Err(format!("unsupported reasoning_effort: {other}")),
        }
    }

    #[inline]
    pub const fn strength_budget(self) -> usize {
        match self {
            Self::Low => 8,
            Self::Medium => 32,
            Self::High => 256,
            Self::XHigh => 512,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MuseToolDef {
    pub name: String,
    pub description: String,
    pub parameters_json: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MuseToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MuseChatMessage {
    pub role: String,
    pub content: String,
    pub reasoning_content: Option<String>,
    pub name: Option<String>,
    pub tool_call_id: Option<String>,
    pub tool_calls: Vec<MuseToolCall>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MuseChatTemplateOptions {
    pub reasoning_effort: MuseReasoningEffort,
    pub cutoff_date: String,
    pub current_date: Option<String>,
    pub add_generation_prompt: bool,
}

impl Default for MuseChatTemplateOptions {
    fn default() -> Self {
        Self {
            reasoning_effort: MuseReasoningEffort::XHigh,
            cutoff_date: "2026-02-28".to_string(),
            current_date: None,
            add_generation_prompt: true,
        }
    }
}

fn escape_muse_content(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn escape_muse_header(s: &str) -> String {
    escape_muse_content(s).replace(['\r', '\n'], " ")
}

fn escape_muse_attr(s: &str) -> String {
    escape_muse_header(s)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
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

fn json_val_compact(v: &JVal) -> String {
    match v {
        JVal::Null => "null".to_string(),
        JVal::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        JVal::Int(n) => n.to_string(),
        JVal::Float(f) => {
            if f.is_finite() {
                f.to_string()
            } else {
                "null".to_string()
            }
        }
        JVal::Str(s) => json_escape_str(s),
        JVal::Arr(arr) => {
            let mut out = String::from("[");
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&json_val_compact(item));
            }
            out.push(']');
            out
        }
        JVal::Obj(entries) => {
            let mut out = String::from("{");
            for (i, (k, val)) in entries.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&json_escape_str(k));
                out.push(':');
                out.push_str(&json_val_compact(val));
            }
            out.push('}');
            out
        }
    }
}

fn jval_to_muse_param_str(v: &JVal) -> String {
    match v {
        JVal::Str(s) => s.clone(),
        other => json_val_compact(other),
    }
}

fn render_tool_defs_block(tools: &[MuseToolDef]) -> String {
    let mut out = String::new();
    out.push_str("In this environment you have access to a set of tools you can use to answer the user's question.\n\n");
    out.push_str("You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n");
    out.push_str("Here are the functions available in JSONSchema format:\n");
    out.push_str("// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas");
    for t in tools {
        let p = if t.parameters_json.trim().is_empty() || t.parameters_json.trim() == "{}" {
            "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_string()
        } else {
            t.parameters_json.trim().to_string()
        };
        out.push_str("\n{\"name\": ");
        out.push_str(&escape_muse_content(&json_escape_str(&t.name)));
        out.push_str(", \"description\": ");
        out.push_str(&escape_muse_content(&json_escape_str(&t.description)));
        out.push_str(", \"parameters\": ");
        out.push_str(&escape_muse_content(&p));
        out.push('}');
    }
    out.push_str("\n\nTool Use Constraints:\nYou can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
    out
}

fn render_valid_recipients_block(tools: &[MuseToolDef]) -> String {
    let mut out = String::new();
    let mut recipients = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
    out.push_str("Use the appropriate recipient for each message:\n\n");
    out.push_str("- \"self\": private reasoning and tool planning.\n");
    out.push_str("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    if let Some(first) = tools.first() {
        recipients.push(format!("\"[func_name] (e.g., {})\"", escape_muse_header(&first.name)));
        out.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    recipients.push("\"user\"".to_string());
    out.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: ");
    out.push_str(&recipients.join(", "));
    out.push('.');
    out
}

pub fn render_muse_chat_prompt(
    messages: &[MuseChatMessage],
    tools: &[MuseToolDef],
    opts: &MuseChatTemplateOptions,
) -> String {
    let mut out = String::with_capacity(1024);
    out.push_str(MUSE_BOS_STR);

    let (instructions, rest) = if let Some(first) = messages.first() {
        if first.role == "system" || first.role == "developer" {
            let esc = escape_muse_content(&first.content)
                .replace("Reasoning effort", "Reasoning strength")
                .replace("Reasoning Effort", "Reasoning Strength")
                .replace("reasoning effort", "reasoning strength")
                .replace("REASONING EFFORT", "REASONING STRENGTH");
            (Some(esc), &messages[1..])
        } else {
            (None, messages)
        }
    } else {
        (None, messages)
    };

    let mut sys_parts: Vec<String> = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs"
            .to_string(),
        format!("Knowledge cutoff: {}.", opts.cutoff_date),
    ];
    if let Some(cur_date) = &opts.current_date {
        if !cur_date.is_empty() {
            sys_parts.push(format!("Current date: {cur_date}."));
        }
    }
    if let Some(inst) = &instructions {
        if !inst.is_empty() {
            sys_parts.push(inst.clone());
        }
    }
    if !tools.is_empty() {
        sys_parts.push(render_tool_defs_block(tools));
    }
    let has_strength = instructions
        .as_deref()
        .is_some_and(|s| s.to_ascii_lowercase().contains("reasoning strength:"));
    if !has_strength {
        sys_parts.push(format!(
            "Reasoning strength: {}.",
            opts.reasoning_effort.strength_budget()
        ));
    }
    sys_parts.push(render_valid_recipients_block(tools));

    out.push_str(MUSE_START_STR);
    out.push_str("system");
    out.push_str(MUSE_MESSAGE_STR);
    out.push_str(&sys_parts.join("\n\n"));
    out.push_str(MUSE_EOT_STR);

    for (idx, msg) in rest.iter().enumerate() {
        let same_next_role = rest
            .get(idx + 1)
            .is_some_and(|next_msg| next_msg.role == msg.role);
        let end_tok = if same_next_role {
            MUSE_EOM_STR
        } else {
            MUSE_EOT_STR
        };
        match msg.role.as_str() {
            "system" | "developer" => {
                out.push_str(MUSE_START_STR);
                out.push_str(&msg.role);
                out.push_str(MUSE_MESSAGE_STR);
                out.push_str(&escape_muse_content(&msg.content));
                out.push_str(MUSE_EOT_STR);
            }
            "user" => {
                out.push_str(MUSE_START_STR);
                out.push_str("user");
                out.push_str(MUSE_MESSAGE_STR);
                out.push_str(&escape_muse_content(&msg.content));
                out.push_str(MUSE_EOT_STR);
            }
            "tool" => {
                let tname = msg
                    .name
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .or(msg.tool_call_id.as_deref())
                    .unwrap_or("tool");
                out.push_str(MUSE_START_STR);
                out.push_str("tool ");
                out.push_str(&escape_muse_header(tname));
                out.push_str(MUSE_MESSAGE_STR);
                out.push_str("<tool_output name=\"");
                out.push_str(&escape_muse_attr(tname));
                out.push_str("\">\n");
                out.push_str(&escape_muse_content(&msg.content));
                out.push_str("\n</tool_output>");
                out.push_str(end_tok);
            }
            "assistant" => {
                if let Some(r) = msg.reasoning_content.as_deref() {
                    if !r.is_empty() {
                        out.push_str(MUSE_START_STR);
                        out.push_str("assistant to=self");
                        out.push_str(MUSE_MESSAGE_STR);
                        out.push_str(&escape_muse_content(r));
                        out.push_str(MUSE_EOM_STR);
                    }
                }
                let body = escape_muse_content(&msg.content);
                if !msg.tool_calls.is_empty() {
                    if !body.is_empty() {
                        out.push_str(MUSE_START_STR);
                        out.push_str("assistant to=commentary");
                        out.push_str(MUSE_MESSAGE_STR);
                        out.push_str(&body);
                        out.push_str(MUSE_EOM_STR);
                    }
                    for (tc_idx, tc) in msg.tool_calls.iter().enumerate() {
                        out.push_str(MUSE_START_STR);
                        out.push_str("assistant to=");
                        out.push_str(&escape_muse_header(&tc.name));
                        out.push_str(MUSE_MESSAGE_STR);
                        out.push_str("<atem:function_calls>\n<atem:invoke name=\"");
                        out.push_str(&escape_muse_attr(&tc.name));
                        out.push_str("\">\n");
                        let trimmed_args = tc.arguments_json.trim();
                        if !trimmed_args.is_empty() {
                            if let Ok(JVal::Obj(entries)) =
                                parse_json(trimmed_args.as_bytes(), true)
                            {
                                for (k, v) in &entries {
                                    out.push_str("<atem:parameter name=\"");
                                    out.push_str(&escape_muse_attr(k));
                                    out.push_str("\">");
                                    out.push_str(&escape_muse_content(&jval_to_muse_param_str(v)));
                                    out.push_str("</atem:parameter>\n");
                                }
                            } else {
                                out.push_str("<atem:parameter name=\"arguments\">");
                                out.push_str(&escape_muse_content(trimmed_args));
                                out.push_str("</atem:parameter>\n");
                            }
                        }
                        out.push_str("</atem:invoke>\n</atem:function_calls>");
                        if tc_idx + 1 == msg.tool_calls.len() {
                            out.push_str(end_tok);
                        } else {
                            out.push_str(MUSE_EOM_STR);
                        }
                    }
                } else {
                    out.push_str(MUSE_START_STR);
                    out.push_str("assistant to=user");
                    out.push_str(MUSE_MESSAGE_STR);
                    out.push_str(&body);
                    out.push_str(MUSE_EOT_STR);
                }
            }
            _ => {}
        }
    }

    if opts.add_generation_prompt {
        out.push_str(MUSE_START_STR);
        out.push_str("assistant");
    }
    out
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MuseParsedOutput {
    pub reasoning_content: String,
    pub commentary: String,
    pub content: String,
    pub tool_calls: Vec<MuseToolCall>,
}

fn unescape_xml_entities(s: &str) -> String {
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

fn extract_xml_attr(tag_open: &str, attr_name: &str) -> Option<String> {
    let double_pat = format!("{attr_name}=\"");
    if let Some(pos) = tag_open.find(&double_pat) {
        let rest = &tag_open[pos + double_pat.len()..];
        if let Some(end) = rest.find('"') {
            return Some(unescape_xml_entities(&rest[..end]));
        }
    }
    let single_pat = format!("{attr_name}='");
    if let Some(pos) = tag_open.find(&single_pat) {
        let rest = &tag_open[pos + single_pat.len()..];
        if let Some(end) = rest.find('\'') {
            return Some(unescape_xml_entities(&rest[..end]));
        }
    }
    None
}

fn parse_atem_invokes_with_policy<F>(
    body: &str,
    fallback_name: &str,
    call_counter: &mut usize,
    keep_arguments_wrapper: &F,
) -> Vec<MuseToolCall>
where
    F: Fn(&str) -> bool,
{
    let mut calls = Vec::new();
    let mut rest = body;
    while let Some(inv_start) = rest.find("<atem:invoke") {
        let after_start = &rest[inv_start..];
        let Some(open_end) = after_start.find('>') else {
            break;
        };
        let open_tag = &after_start[..open_end];
        let fn_name = extract_xml_attr(open_tag, "name")
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| fallback_name.to_string());
        let after_open = &after_start[open_end + 1..];
        let (inner, next_rest) = match after_open.find("</atem:invoke>") {
            Some(close_pos) => (
                &after_open[..close_pos],
                &after_open[close_pos + "</atem:invoke>".len()..],
            ),
            None => (after_open, ""),
        };

        let mut params: Vec<(String, String)> = Vec::new();
        let mut p_rest = inner;
        while let Some(p_start) = p_rest.find("<atem:parameter") {
            let p_after = &p_rest[p_start..];
            let Some(p_open_end) = p_after.find('>') else {
                break;
            };
            let p_tag = &p_after[..p_open_end];
            let p_name = extract_xml_attr(p_tag, "name").unwrap_or_default();
            let p_body_start = &p_after[p_open_end + 1..];
            let (p_val, p_next) = match p_body_start.find("</atem:parameter>") {
                Some(cp) => (
                    &p_body_start[..cp],
                    &p_body_start[cp + "</atem:parameter>".len()..],
                ),
                None => (p_body_start, ""),
            };
            if !p_name.is_empty() {
                params.push((p_name, p_val.to_string()));
            }
            p_rest = p_next;
        }

        let unwrapped = if params.len() == 1
            && params[0].0 == "arguments"
            && !keep_arguments_wrapper(&fn_name)
        {
            let vt = params[0].1.trim();
            match parse_json(vt.as_bytes(), true) {
                Ok(JVal::Obj(obj)) => Some(json_val_compact(&JVal::Obj(obj))),
                _ => None,
            }
        } else {
            None
        };

        let json = if let Some(flat) = unwrapped {
            flat
        } else {
            let mut obj = String::from("{");
            for (idx, (k, v)) in params.iter().enumerate() {
                if idx > 0 {
                    obj.push(',');
                }
                obj.push_str(&json_escape_str(k));
                obj.push(':');
                let vt = v.trim();
                let looks_json_val = (vt.starts_with('{') && vt.ends_with('}'))
                    || (vt.starts_with('[') && vt.ends_with(']'))
                    || vt == "true"
                    || vt == "false"
                    || vt == "null";
                if looks_json_val {
                    obj.push_str(vt);
                } else {
                    obj.push_str(&json_escape_str(v));
                }
            }
            obj.push('}');
            obj
        };

        let call_id = format!("call_muse_{}", *call_counter);
        *call_counter += 1;
        calls.push(MuseToolCall {
            id: call_id,
            name: fn_name,
            arguments_json: json,
        });
        rest = next_rest;
    }
    calls
}

pub fn parse_muse_assistant_output(raw: &str) -> MuseParsedOutput {
    parse_muse_assistant_output_with_arg_unwrap(raw, |_| false)
}

pub fn parse_muse_assistant_output_with_arg_unwrap<F>(
    raw: &str,
    keep_arguments_wrapper: F,
) -> MuseParsedOutput
where
    F: Fn(&str) -> bool,
{
    let mut out = MuseParsedOutput::default();
    if !raw.contains(MUSE_MESSAGE_STR) {
        out.content = raw
            .replace(MUSE_EOT_STR, "")
            .replace(MUSE_EOM_STR, "")
            .replace(MUSE_EOS_STR, "");
        return out;
    }

    let mut call_counter = 0usize;
    let mut pos = 0usize;
    let len = raw.len();

    while pos < len {
        let rem = &raw[pos..];
        let Some(msg_off) = rem.find(MUSE_MESSAGE_STR) else {
            break;
        };
        let header = rem[..msg_off].trim();
        let recipient = if let Some(to_off) = header.rfind("to=") {
            header[to_off + 3..].trim()
        } else {
            "user"
        };

        let body_start = pos + msg_off + MUSE_MESSAGE_STR.len();
        let after_msg = &raw[body_start..];
        let end_rel = [MUSE_EOM_STR, MUSE_EOT_STR, MUSE_EOS_STR, MUSE_START_STR]
            .iter()
            .filter_map(|marker| after_msg.find(marker).map(|off| (off, marker.len())))
            .min_by_key(|&(off, _)| off);

        let (body, next_pos) = match end_rel {
            Some((off, mlen)) => {
                let marker = &after_msg[off..off + mlen];
                let advance = if marker == MUSE_START_STR {
                    body_start + off
                } else {
                    body_start + off + mlen
                };
                (&after_msg[..off], advance)
            }
            None => (after_msg, len),
        };

        match recipient {
            "self" => {
                if !out.reasoning_content.is_empty() && !body.is_empty() {
                    out.reasoning_content.push('\n');
                }
                out.reasoning_content.push_str(body);
            }
            "commentary" => {
                if !out.commentary.is_empty() && !body.is_empty() {
                    out.commentary.push('\n');
                }
                out.commentary.push_str(body);
            }
            "user" => {
                out.content.push_str(body);
            }
            tool_target => {
                if body.contains("<atem:invoke") {
                    let parsed = parse_atem_invokes_with_policy(
                        body,
                        tool_target,
                        &mut call_counter,
                        &keep_arguments_wrapper,
                    );
                    out.tool_calls.extend(parsed);
                } else if !body.is_empty() {
                    out.content.push_str(body);
                }
            }
        }

        pos = next_pos;
    }

    out
}
