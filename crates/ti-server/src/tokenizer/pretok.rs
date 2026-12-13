#[inline]
pub(super) fn utf8_char_len(b0: u8) -> usize {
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
fn is_unicode_letter(c: char) -> bool {
    c.is_alphabetic() && !c.is_numeric()
}

#[inline]
fn is_qwen_letter_or_mark(c: char) -> bool {
    is_unicode_letter(c) || is_combining_mark(c)
}

#[inline]
fn is_qwen_non_ws_non_alnum_mark(c: char) -> bool {
    !c.is_whitespace() && !is_unicode_letter(c) && !is_combining_mark(c) && !c.is_numeric()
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

pub fn split_qwen35_regex(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < s.len() {
        let rem = &s[i..];
        let mut chars = rem.char_indices();
        let Some((_, c0)) = chars.next() else {
            break;
        };
        let c1_opt = chars.next().map(|(off, c)| (i + off, c));
        let mut matched_end: Option<usize> = None;

        if c0 == '\'' && i + 1 < bytes.len() {
            match bytes[i + 1].to_ascii_lowercase() {
                b's' | b't' | b'm' | b'd' => matched_end = Some(i + 2),
                b'r' if i + 2 < bytes.len() && bytes[i + 2].eq_ignore_ascii_case(&b'e') => {
                    matched_end = Some(i + 3);
                }
                b'v' if i + 2 < bytes.len() && bytes[i + 2].eq_ignore_ascii_case(&b'e') => {
                    matched_end = Some(i + 3);
                }
                b'l' if i + 2 < bytes.len() && bytes[i + 2].eq_ignore_ascii_case(&b'l') => {
                    matched_end = Some(i + 3);
                }
                _ => {}
            }
        }

        if matched_end.is_none() {
            if is_qwen_letter_or_mark(c0) {
                let mut e = i + c0.len_utf8();
                for (off, ch) in s[e..].char_indices() {
                    if !is_qwen_letter_or_mark(ch) {
                        e += off;
                        break;
                    }
                    if e + off + ch.len_utf8() == s.len() {
                        e = s.len();
                    }
                }
                matched_end = Some(e);
            } else if c0 != '\r' && c0 != '\n' && !is_unicode_letter(c0) && !c0.is_numeric() {
                if let Some((p1, c1)) = c1_opt {
                    if is_qwen_letter_or_mark(c1) {
                        let mut e = p1 + c1.len_utf8();
                        for (off, ch) in s[e..].char_indices() {
                            if !is_qwen_letter_or_mark(ch) {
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

        if matched_end.is_none() && c0.is_numeric() {
            matched_end = Some(i + c0.len_utf8());
        }

        if matched_end.is_none() {
            let p_start = if c0 == ' ' {
                c1_opt
                    .filter(|(_, c1)| is_qwen_non_ws_non_alnum_mark(*c1))
                    .map(|(p1, _)| p1)
            } else if is_qwen_non_ws_non_alnum_mark(c0) {
                Some(i)
            } else {
                None
            };
            if let Some(ps) = p_start {
                let mut e = s.len();
                for (off, ch) in s[ps..].char_indices() {
                    if !is_qwen_non_ws_non_alnum_mark(ch) {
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

        let end = matched_end.unwrap_or(i + c0.len_utf8());
        out.push(&s[i..end]);
        i = end;
    }
    out
}

#[inline]
fn is_glm4_non_ws_non_alnum(c: char) -> bool {
    !c.is_whitespace() && !is_unicode_letter(c) && !c.is_numeric()
}

pub fn split_glm4_regex(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < s.len() {
        let rem = &s[i..];
        let mut chars = rem.char_indices();
        let Some((_, c0)) = chars.next() else {
            break;
        };
        let c1_opt = chars.next().map(|(off, c)| (i + off, c));
        let mut matched_end: Option<usize> = None;

        if c0 == '\'' && i + 1 < bytes.len() {
            match bytes[i + 1].to_ascii_lowercase() {
                b's' | b't' | b'm' | b'd' => matched_end = Some(i + 2),
                b'r' if i + 2 < bytes.len() && bytes[i + 2].eq_ignore_ascii_case(&b'e') => {
                    matched_end = Some(i + 3);
                }
                b'v' if i + 2 < bytes.len() && bytes[i + 2].eq_ignore_ascii_case(&b'e') => {
                    matched_end = Some(i + 3);
                }
                b'l' if i + 2 < bytes.len() && bytes[i + 2].eq_ignore_ascii_case(&b'l') => {
                    matched_end = Some(i + 3);
                }
                _ => {}
            }
        }

        if matched_end.is_none() {
            if is_unicode_letter(c0) {
                let base = i + c0.len_utf8();
                let mut e = base;
                for (off, ch) in s[base..].char_indices() {
                    if !is_unicode_letter(ch) {
                        break;
                    }
                    e = base + off + ch.len_utf8();
                }
                matched_end = Some(e);
            } else if c0 != '\r' && c0 != '\n' && !c0.is_numeric() {
                if let Some((p1, c1)) = c1_opt {
                    if is_unicode_letter(c1) {
                        let base = p1 + c1.len_utf8();
                        let mut e = base;
                        for (off, ch) in s[base..].char_indices() {
                            if !is_unicode_letter(ch) {
                                break;
                            }
                            e = base + off + ch.len_utf8();
                        }
                        matched_end = Some(e);
                    }
                }
            }
        }

        if matched_end.is_none() && c0.is_numeric() {
            let base = i + c0.len_utf8();
            let mut e = base;
            let mut count = 1usize;
            for (off, ch) in s[base..].char_indices() {
                if count >= 3 || !ch.is_numeric() {
                    break;
                }
                e = base + off + ch.len_utf8();
                count += 1;
            }
            matched_end = Some(e);
        }

        if matched_end.is_none() {
            let p_start = if c0 == ' ' {
                c1_opt
                    .filter(|(_, c1)| is_glm4_non_ws_non_alnum(*c1))
                    .map(|(p1, _)| p1)
            } else if is_glm4_non_ws_non_alnum(c0) {
                Some(i)
            } else {
                None
            };
            if let Some(ps) = p_start {
                let mut e = s.len();
                for (off, ch) in s[ps..].char_indices() {
                    if !is_glm4_non_ws_non_alnum(ch) {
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

        let end = matched_end.unwrap_or(i + c0.len_utf8());
        out.push(&s[i..end]);
        i = end;
    }
    out
}
