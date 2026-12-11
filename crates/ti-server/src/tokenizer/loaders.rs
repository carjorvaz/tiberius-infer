use std::collections::BTreeMap;
use std::sync::RwLock;

use ti_format::gguf::{GgufArray, GgufModel, GgufValue};
use ti_format::json::{parse_json, JVal};
use ti_format::StrataFile;

use super::bpe::{build_gpt2_byte_tables, AddedToken, BpeWordCache, Hy4Tokenizer};
use super::{
    ChatDialect, PreTokenizerKind, DSV41_BOS_ID, DSV41_EOS_ID, DSV41_THINK_CLOSE,
    DSV41_THINK_OPEN, HY4_BOS_ID, HY4_EOS_ID, HY4_EOT_ID, HY4_MID_ID, HY4_PAD_ID,
    HY4_THINK_CLOSE_ID, HY4_THINK_OPEN_ID, QWEN_ENDOFTEXT, QWEN_ENDOFTEXT_ID, QWEN_IMAGE_PAD_ID,
    QWEN_IM_END, QWEN_IM_END_ID, QWEN_IM_START, QWEN_IM_START_ID, QWEN_THINK_CLOSE,
    QWEN_THINK_CLOSE_ID, QWEN_THINK_OPEN, QWEN_THINK_OPEN_ID, QWEN_TOOL_CALL_CLOSE,
    QWEN_TOOL_CALL_CLOSE_ID, QWEN_TOOL_CALL_OPEN, QWEN_TOOL_CALL_OPEN_ID, QWEN_TOOL_RESP_CLOSE,
    QWEN_TOOL_RESP_CLOSE_ID, QWEN_TOOL_RESP_OPEN, QWEN_TOOL_RESP_OPEN_ID, QWEN_VIDEO_PAD_ID,
    QWEN_VOCAB_SIZE, TOK_BOS, TOK_EOS, TOK_MID, TOK_REASON_MODE, TOK_THINK_CLOSE, TOK_THINK_OPEN,
    TOK_TOOL_CALL_CLOSE, TOK_TOOL_CALL_OPEN,
};

impl Hy4Tokenizer {
    pub fn from_strata(sf: &StrataFile) -> Result<Self, String> {
        let man = ti_format::parse_hy4_manifest_json(sf.manifest_json(), true)?;
        let tj = man
            .tokenizer_json
            .ok_or_else(|| "Section-0 manifest missing tokenizer_json".to_string())?;
        Self::from_tokenizer_json(&tj)
    }

    pub fn from_tokenizer_json(tok_json: &str) -> Result<Self, String> {
        let root = parse_json(tok_json.as_bytes(), true)?;
        let model = root.req("model")?;
        let vocab_obj = match model.req("vocab")? {
            JVal::Obj(m) => m,
            _ => return Err("tokenizer_json model.vocab is not an object".to_string()),
        };

        let mut max_id = 0usize;
        for v in vocab_obj.values() {
            let id = v.as_i64()?;
            if id >= 0 {
                max_id = max_id.max(id as usize);
            }
        }

        let mut added_list: Vec<AddedToken> = Vec::new();
        if let Some(JVal::Arr(arr)) = root.get("added_tokens") {
            for item in arr {
                let id = item.req("id")?.as_i64()? as i32;
                let content = item.req("content")?.as_str()?.to_string();
                let special = item
                    .get("special")
                    .and_then(|v| match v {
                        JVal::Bool(b) => Some(*b),
                        _ => None,
                    })
                    .unwrap_or(false);
                if id >= 0 {
                    max_id = max_id.max(id as usize);
                }
                added_list.push(AddedToken {
                    content,
                    id,
                    special,
                });
            }
        }

        let n_vocab = max_id + 1;
        let mut id_to_piece = vec![String::new(); n_vocab];
        let mut is_special = vec![false; n_vocab];
        let mut is_added = vec![false; n_vocab];
        let mut piece_to_id = BTreeMap::new();

        for (k, v) in vocab_obj {
            let id = v.as_i64()? as i32;
            if id >= 0 && (id as usize) < n_vocab {
                id_to_piece[id as usize] = k.clone();
                piece_to_id.insert(k.clone(), id);
            }
        }

        let mut added_by_first_byte: [Vec<AddedToken>; 256] =
            core::array::from_fn(|_| Vec::new());
        for at in added_list {
            if at.id >= 0 && (at.id as usize) < n_vocab {
                let idx = at.id as usize;
                id_to_piece[idx] = at.content.clone();
                is_special[idx] = at.special;
                is_added[idx] = true;
                piece_to_id.insert(at.content.clone(), at.id);
            }
            if let Some(&b0) = at.content.as_bytes().first() {
                added_by_first_byte[b0 as usize].push(at);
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

        let merges_arr = model.req("merges")?.as_arr()?;
        let mut merges = BTreeMap::new();
        for (rank, entry) in merges_arr.iter().enumerate() {
            match entry {
                JVal::Arr(pair) if pair.len() == 2 => {
                    let a = pair[0].as_str()?.to_string();
                    let b = pair[1].as_str()?.to_string();
                    merges.insert((a, b), rank);
                }
                JVal::Str(s) => {
                    if let Some((a, b)) = s.split_once(' ') {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
                _ => {}
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let mut stop_tokens = Vec::new();
        for &cand in &[HY4_EOS_ID, HY4_EOT_ID] {
            if (cand as usize) < n_vocab && !id_to_piece[cand as usize].is_empty() {
                stop_tokens.push(cand);
            }
        }
        if stop_tokens.is_empty() {
            stop_tokens.push(HY4_EOS_ID);
        }

        let tool_call_open_id = piece_to_id.get(TOK_TOOL_CALL_OPEN).copied();
        let tool_call_close_id = piece_to_id.get(TOK_TOOL_CALL_CLOSE).copied();
        Ok(Self {
            id_to_piece,
            is_special,
            is_added,
            piece_to_id,
            merges,
            added_by_first_byte,
            byte_to_char,
            char_to_byte,
            bpe_cache: RwLock::new(BpeWordCache::new()),
            pre_tokenizer: PreTokenizerKind::Hy4OrDeepSeek,
            ignore_merges: true,
            dialect: ChatDialect::Hy4,
            bos_id: Some(HY4_BOS_ID),
            eos_id: HY4_EOS_ID,
            think_open_id: Some(HY4_THINK_OPEN_ID),
            think_close_id: Some(HY4_THINK_CLOSE_ID),
            tool_call_open_id,
            tool_call_close_id,
            think_open_str: TOK_THINK_OPEN,
            think_close_str: TOK_THINK_CLOSE,
            stop_tokens,
        })
    }

    pub fn from_gguf(model: &GgufModel) -> Result<Self, String> {
        let tokens = model
            .meta("tokenizer.ggml.tokens")
            .and_then(|v| v.as_str_slice())
            .ok_or_else(|| "GGUF missing tokenizer.ggml.tokens string array".to_string())?;
        let n_vocab = tokens.len();
        if n_vocab == 0 {
            return Err("GGUF tokenizer.ggml.tokens is empty".to_string());
        }

        let arch = model
            .meta("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let pre = model
            .meta("tokenizer.ggml.pre")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let (dialect, pre_tokenizer, ignore_merges) = if pre == "qwen4" {
            (ChatDialect::Qwen4, PreTokenizerKind::Qwen35, true)
        } else if matches!(pre, "qwen35" | "qwen2")
            || matches!(
                arch,
                "qwen4exp" | "qwen35" | "qwen35moe" | "qwen2" | "qwen3" | "qwen3moe"
            )
        {
            (ChatDialect::Qwen35, PreTokenizerKind::Qwen35, false)
        } else {
            (ChatDialect::DeepSeekV41, PreTokenizerKind::Hy4OrDeepSeek, true)
        };
        let is_qwen = matches!(dialect, ChatDialect::Qwen35 | ChatDialect::Qwen4);

        let token_types: Vec<i32> = match model.meta("tokenizer.ggml.token_type") {
            Some(GgufValue::Array(GgufArray::I32(v))) => v.clone(),
            Some(GgufValue::Array(GgufArray::U32(v))) => v.iter().map(|&x| x as i32).collect(),
            _ => vec![1i32; n_vocab],
        };

        let mut id_to_piece = Vec::with_capacity(n_vocab);
        let mut is_special = vec![false; n_vocab];
        let mut is_added = vec![false; n_vocab];
        let mut piece_to_id = BTreeMap::new();
        let mut added_by_first_byte: [Vec<AddedToken>; 256] =
            core::array::from_fn(|_| Vec::new());

        for (idx, piece) in tokens.iter().enumerate() {
            let id = idx as i32;
            let ty = token_types.get(idx).copied().unwrap_or(1);
            id_to_piece.push(piece.clone());
            if ty != 5 {
                piece_to_id.entry(piece.clone()).or_insert(id);
            }
            let is_qwen_markup = is_qwen
                && matches!(
                    piece.as_str(),
                    QWEN_THINK_OPEN
                        | QWEN_THINK_CLOSE
                        | QWEN_TOOL_CALL_OPEN
                        | QWEN_TOOL_CALL_CLOSE
                        | QWEN_TOOL_RESP_OPEN
                        | QWEN_TOOL_RESP_CLOSE
                );
            if (ty == 3 || ty == 4 || is_qwen_markup) && !piece.is_empty() {
                let special = ty == 3 && !is_qwen_markup;
                is_special[idx] = special;
                is_added[idx] = true;
                if let Some(&b0) = piece.as_bytes().first() {
                    added_by_first_byte[b0 as usize].push(AddedToken {
                        content: piece.clone(),
                        id,
                        special,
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

        let merges_slice = model
            .meta("tokenizer.ggml.merges")
            .and_then(|v| v.as_str_slice())
            .unwrap_or(&[]);
        let mut merges = BTreeMap::new();
        for (rank, entry) in merges_slice.iter().enumerate() {
            if let Some((a, b)) = entry.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank);
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let add_bos = model.meta("tokenizer.ggml.add_bos_token").and_then(|v| match v {
            GgufValue::Bool(b) => Some(*b),
            _ => None,
        });
        let bos_id = if add_bos == Some(false) || (is_qwen && add_bos != Some(true)) {
            None
        } else {
            model
                .meta("tokenizer.ggml.bos_token_id")
                .and_then(|v| v.as_i32())
                .or(Some(DSV41_BOS_ID))
        };
        let eos_id = model
            .meta("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_i32())
            .unwrap_or(if is_qwen {
                QWEN_IM_END_ID
            } else {
                DSV41_EOS_ID
            });
        let think_open_str = if is_qwen {
            QWEN_THINK_OPEN
        } else {
            DSV41_THINK_OPEN
        };
        let think_close_str = if is_qwen {
            QWEN_THINK_CLOSE
        } else {
            DSV41_THINK_CLOSE
        };
        let think_open_id = piece_to_id.get(think_open_str).copied();
        let think_close_id = piece_to_id.get(think_close_str).copied();
        let tool_call_open_id = if is_qwen {
            piece_to_id.get(QWEN_TOOL_CALL_OPEN).copied()
        } else {
            None
        };
        let tool_call_close_id = if is_qwen {
            piece_to_id.get(QWEN_TOOL_CALL_CLOSE).copied()
        } else {
            None
        };

        let mut stop_tokens = vec![eos_id];
        if is_qwen {
            for tok_str in [QWEN_IM_END, QWEN_ENDOFTEXT] {
                if let Some(&sid) = piece_to_id.get(tok_str) {
                    if !stop_tokens.contains(&sid) {
                        stop_tokens.push(sid);
                    }
                }
            }
        } else if let Some(&eot) = piece_to_id.get("<|EOT|>") {
            if !stop_tokens.contains(&eot) {
                stop_tokens.push(eot);
            }
        }

        Ok(Self {
            id_to_piece,
            is_special,
            is_added,
            piece_to_id,
            merges,
            added_by_first_byte,
            byte_to_char,
            char_to_byte,
            bpe_cache: RwLock::new(BpeWordCache::new()),
            pre_tokenizer,
            ignore_merges,
            dialect,
            bos_id,
            eos_id,
            think_open_id,
            think_close_id,
            tool_call_open_id,
            tool_call_close_id,
            think_open_str,
            think_close_str,
            stop_tokens,
        })
    }

    pub fn mock_tokenizer() -> Self {
        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let n_vocab = 120_832usize;
        let mut id_to_piece = vec![String::new(); n_vocab];
        let mut is_special = vec![false; n_vocab];
        let mut is_added = vec![false; n_vocab];
        let mut piece_to_id = BTreeMap::new();
        for b in 0u8..=255 {
            let s: String = core::iter::once(byte_to_char[b as usize]).collect();
            id_to_piece[b as usize] = s.clone();
            piece_to_id.insert(s, b as i32);
        }
        let specials = [
            (HY4_BOS_ID, TOK_BOS, true),
            (HY4_MID_ID, TOK_MID, true),
            (HY4_PAD_ID, "<｜hy_pad:opensource｜>", true),
            (HY4_EOT_ID, "<｜hy_EOT｜>", true),
            (HY4_EOS_ID, TOK_EOS, true),
            (HY4_THINK_OPEN_ID, TOK_THINK_OPEN, false),
            (HY4_THINK_CLOSE_ID, TOK_THINK_CLOSE, false),
            (120_033, TOK_TOOL_CALL_OPEN, false),
            (120_034, TOK_TOOL_CALL_CLOSE, false),
            (120_039, TOK_REASON_MODE, false),
        ];
        let mut added_by_first_byte: [Vec<AddedToken>; 256] =
            core::array::from_fn(|_| Vec::new());
        for (id, txt, sp) in specials {
            id_to_piece[id as usize] = txt.to_string();
            is_special[id as usize] = sp;
            is_added[id as usize] = true;
            piece_to_id.insert(txt.to_string(), id);
            let b0 = txt.as_bytes()[0] as usize;
            added_by_first_byte[b0].push(AddedToken {
                content: txt.to_string(),
                id,
                special: sp,
            });
        }
        for b in &mut added_by_first_byte {
            b.sort_by(|x, y| {
                y.content
                    .len()
                    .cmp(&x.content.len())
                    .then_with(|| x.content.cmp(&y.content))
                    .then_with(|| x.id.cmp(&y.id))
            });
        }
        Self {
            id_to_piece,
            is_special,
            is_added,
            piece_to_id,
            merges: BTreeMap::new(),
            added_by_first_byte,
            byte_to_char,
            char_to_byte,
            bpe_cache: RwLock::new(BpeWordCache::new()),
            pre_tokenizer: PreTokenizerKind::Hy4OrDeepSeek,
            ignore_merges: true,
            dialect: ChatDialect::Hy4,
            bos_id: Some(HY4_BOS_ID),
            eos_id: HY4_EOS_ID,
            think_open_id: Some(HY4_THINK_OPEN_ID),
            think_close_id: Some(HY4_THINK_CLOSE_ID),
            tool_call_open_id: Some(120_033),
            tool_call_close_id: Some(120_034),
            think_open_str: TOK_THINK_OPEN,
            think_close_str: TOK_THINK_CLOSE,
            stop_tokens: vec![HY4_EOS_ID, HY4_EOT_ID],
        }
    }

    pub fn mock_qwen_tokenizer(dialect: ChatDialect) -> Self {
        let resolved = match dialect {
            ChatDialect::Qwen4 => ChatDialect::Qwen4,
            _ => ChatDialect::Qwen35,
        };
        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let n_vocab = QWEN_VOCAB_SIZE;
        let mut id_to_piece = vec![String::new(); n_vocab];
        let mut is_special = vec![false; n_vocab];
        let mut is_added = vec![false; n_vocab];
        let mut piece_to_id = BTreeMap::new();
        for b in 0u8..=255 {
            let s: String = core::iter::once(byte_to_char[b as usize]).collect();
            id_to_piece[b as usize] = s.clone();
            piece_to_id.insert(s, b as i32);
        }
        let specials = [
            (QWEN_ENDOFTEXT_ID, QWEN_ENDOFTEXT, true),
            (QWEN_IM_START_ID, QWEN_IM_START, true),
            (QWEN_IM_END_ID, QWEN_IM_END, true),
            (QWEN_IMAGE_PAD_ID, "<|image_pad|>", true),
            (QWEN_VIDEO_PAD_ID, "<|video_pad|>", true),
            (QWEN_TOOL_CALL_OPEN_ID, QWEN_TOOL_CALL_OPEN, false),
            (QWEN_TOOL_CALL_CLOSE_ID, QWEN_TOOL_CALL_CLOSE, false),
            (QWEN_TOOL_RESP_OPEN_ID, QWEN_TOOL_RESP_OPEN, false),
            (QWEN_TOOL_RESP_CLOSE_ID, QWEN_TOOL_RESP_CLOSE, false),
            (QWEN_THINK_OPEN_ID, QWEN_THINK_OPEN, false),
            (QWEN_THINK_CLOSE_ID, QWEN_THINK_CLOSE, false),
        ];
        let mut added_by_first_byte: [Vec<AddedToken>; 256] =
            core::array::from_fn(|_| Vec::new());
        for (id, txt, sp) in specials {
            id_to_piece[id as usize] = txt.to_string();
            is_special[id as usize] = sp;
            is_added[id as usize] = true;
            piece_to_id.insert(txt.to_string(), id);
            let b0 = txt.as_bytes()[0] as usize;
            added_by_first_byte[b0].push(AddedToken {
                content: txt.to_string(),
                id,
                special: sp,
            });
        }
        for b in &mut added_by_first_byte {
            b.sort_by(|x, y| {
                y.content
                    .len()
                    .cmp(&x.content.len())
                    .then_with(|| x.content.cmp(&y.content))
                    .then_with(|| x.id.cmp(&y.id))
            });
        }
        Self {
            id_to_piece,
            is_special,
            is_added,
            piece_to_id,
            merges: BTreeMap::new(),
            added_by_first_byte,
            byte_to_char,
            char_to_byte,
            bpe_cache: RwLock::new(BpeWordCache::new()),
            pre_tokenizer: PreTokenizerKind::Qwen35,
            ignore_merges: resolved == ChatDialect::Qwen4,
            dialect: resolved,
            bos_id: None,
            eos_id: QWEN_IM_END_ID,
            think_open_id: Some(QWEN_THINK_OPEN_ID),
            think_close_id: Some(QWEN_THINK_CLOSE_ID),
            tool_call_open_id: Some(QWEN_TOOL_CALL_OPEN_ID),
            tool_call_close_id: Some(QWEN_TOOL_CALL_CLOSE_ID),
            think_open_str: QWEN_THINK_OPEN,
            think_close_str: QWEN_THINK_CLOSE,
            stop_tokens: vec![QWEN_IM_END_ID, QWEN_ENDOFTEXT_ID],
        }
    }
}
