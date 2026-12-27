use std::collections::BTreeMap;
use std::path::Path;
use std::sync::RwLock;

use ti_format::gguf::{GgufArray, GgufModel, GgufValue};
use ti_format::json::{parse_json, JVal};
use ti_format::StrataFile;

use super::bpe::{build_gpt2_byte_tables, AddedToken, BpeWordCache, Hy4Tokenizer};
use super::{
    ChatDialect, PreTokenizerKind, DSV41_BOS_ID, DSV41_EOS_ID, DSV41_THINK_CLOSE,
    DSV41_THINK_OPEN, DSV41_TOK_BOS, GLM4_ARG_KEY_CLOSE, GLM4_ARG_KEY_CLOSE_ID, GLM4_ARG_KEY_OPEN,
    GLM4_ARG_KEY_OPEN_ID, GLM4_ARG_VAL_CLOSE, GLM4_ARG_VAL_CLOSE_ID, GLM4_ARG_VAL_OPEN,
    GLM4_ARG_VAL_OPEN_ID, GLM4_ASST_ID, GLM4_ENDOFTEXT, GLM4_ENDOFTEXT_ID, GLM4_EOP, GLM4_EOP_ID,
    GLM4_GMASK, GLM4_GMASK_ID, GLM4_MASK, GLM4_MASK_ID, GLM4_NOTHINK, GLM4_NOTHINK_ID, GLM4_OBS_ID,
    GLM4_SMASK, GLM4_SMASK_ID, GLM4_SOP, GLM4_SOP_ID, GLM4_SYS_ID, GLM4_THINK_CLOSE,
    GLM4_THINK_CLOSE_ID, GLM4_THINK_OPEN, GLM4_THINK_OPEN_ID, GLM4_TOK_ASST, GLM4_TOK_OBS,
    GLM4_TOK_SYS, GLM4_TOK_USER, GLM4_TOOL_CALL_CLOSE, GLM4_TOOL_CALL_CLOSE_ID,
    GLM4_TOOL_CALL_OPEN, GLM4_TOOL_CALL_OPEN_ID, GLM4_TOOL_RESP_CLOSE, GLM4_TOOL_RESP_CLOSE_ID,
    GLM4_TOOL_RESP_OPEN, GLM4_TOOL_RESP_OPEN_ID, GLM4_USER_ID, GLM4_VOCAB_SIZE, HY4_BOS_ID,
    HY4_EOS_ID, HY4_EOT_ID, HY4_EOT_STR, HY4_MID_ID, HY4_PAD_ID, HY4_TAGS_ANGELSLIM,
    HY4_TAGS_OPENSOURCE, HY4_THINK_CLOSE_ID, HY4_THINK_OPEN_ID,
    MUSE_BOS_STR, MUSE_BOS_TOKEN_ID, MUSE_EOM_STR, MUSE_EOS_STR, MUSE_EOS_TOKEN_ID, MUSE_EOT_STR,
    MUSE_MESSAGE_STR, MUSE_START_STR,
    QWEN_ENDOFTEXT, QWEN_ENDOFTEXT_ID, QWEN_IMAGE_PAD_ID, QWEN_IM_END, QWEN_IM_END_ID,
    QWEN_IM_START, QWEN_IM_START_ID, QWEN_THINK_CLOSE, QWEN_THINK_CLOSE_ID, QWEN_THINK_OPEN,
    QWEN_THINK_OPEN_ID, QWEN_TOOL_CALL_CLOSE, QWEN_TOOL_CALL_CLOSE_ID, QWEN_TOOL_CALL_OPEN,
    QWEN_TOOL_CALL_OPEN_ID, QWEN_TOOL_RESP_CLOSE, QWEN_TOOL_RESP_CLOSE_ID, QWEN_TOOL_RESP_OPEN,
    QWEN_TOOL_RESP_OPEN_ID, QWEN_VIDEO_PAD_ID, QWEN_VOCAB_SIZE, TEKKEN_ARGS_ID, TEKKEN_ARGS_STR,
    TEKKEN_AVAIL_TOOLS_CLOSE_ID, TEKKEN_AVAIL_TOOLS_CLOSE_STR, TEKKEN_AVAIL_TOOLS_OPEN_ID,
    TEKKEN_AVAIL_TOOLS_OPEN_STR, TEKKEN_BOS_ID, TEKKEN_BOS_STR, TEKKEN_EOS_ID, TEKKEN_EOS_STR,
    TEKKEN_INST_CLOSE_ID, TEKKEN_INST_CLOSE_STR, TEKKEN_INST_OPEN_ID, TEKKEN_INST_OPEN_STR,
    TEKKEN_MODEL_SETTINGS_CLOSE_ID, TEKKEN_MODEL_SETTINGS_CLOSE_STR,
    TEKKEN_MODEL_SETTINGS_OPEN_ID, TEKKEN_MODEL_SETTINGS_OPEN_STR, TEKKEN_SYSTEM_CLOSE_ID,
    TEKKEN_SYSTEM_CLOSE_STR, TEKKEN_SYSTEM_OPEN_ID, TEKKEN_SYSTEM_OPEN_STR, TEKKEN_THINK_CLOSE_ID,
    TEKKEN_THINK_CLOSE_STR, TEKKEN_THINK_OPEN_ID, TEKKEN_THINK_OPEN_STR, TEKKEN_TOOL_CALLS_ID,
    TEKKEN_TOOL_CALLS_STR, TEKKEN_TOOL_RESULTS_CLOSE_ID, TEKKEN_TOOL_RESULTS_CLOSE_STR,
    TEKKEN_TOOL_RESULTS_OPEN_ID, TEKKEN_TOOL_RESULTS_OPEN_STR, TOK_BOS, TOK_EOS, TOK_MID,
    TOK_REASON_MODE, TOK_THINK_CLOSE, TOK_THINK_OPEN, TOK_TOOL_CALL_CLOSE, TOK_TOOL_CALL_OPEN,
};

struct HfTokenizerCore {
    id_to_piece: Vec<String>,
    is_special: Vec<bool>,
    is_added: Vec<bool>,
    piece_to_id: BTreeMap<String, i32>,
    merges: BTreeMap<(String, String), usize>,
    added_by_first_byte: [Vec<AddedToken>; 256],
    ignore_merges_opt: Option<bool>,
}

fn is_glm4_markup_piece(piece: &str) -> bool {
    matches!(
        piece,
        GLM4_THINK_OPEN
            | GLM4_THINK_CLOSE
            | GLM4_TOOL_CALL_OPEN
            | GLM4_TOOL_CALL_CLOSE
            | GLM4_TOOL_RESP_OPEN
            | GLM4_TOOL_RESP_CLOSE
            | GLM4_ARG_KEY_OPEN
            | GLM4_ARG_KEY_CLOSE
            | GLM4_ARG_VAL_OPEN
            | GLM4_ARG_VAL_CLOSE
    )
}

fn is_nemochonk_markup_piece(piece: &str) -> bool {
    matches!(
        piece,
        TEKKEN_THINK_OPEN_STR
            | TEKKEN_THINK_CLOSE_STR
            | TEKKEN_TOOL_CALLS_STR
            | TEKKEN_ARGS_STR
    )
}

fn parse_hf_tokenizer_core(tok_json: &str) -> Result<HfTokenizerCore, String> {
    let root = parse_json(tok_json.as_bytes(), true)?;
    let model = root.req("model")?;
    let vocab_obj = match model.req("vocab")? {
        JVal::Obj(m) => m,
        _ => return Err("tokenizer_json model.vocab is not an object".to_string()),
    };
    let ignore_merges_opt = model.get("ignore_merges").and_then(|v| match v {
        JVal::Bool(b) => Some(*b),
        _ => None,
    });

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

    let mut added_by_first_byte: [Vec<AddedToken>; 256] = core::array::from_fn(|_| Vec::new());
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

    Ok(HfTokenizerCore {
        id_to_piece,
        is_special,
        is_added,
        piece_to_id,
        merges,
        added_by_first_byte,
        ignore_merges_opt,
    })
}

fn extract_hf_token_str(val: &JVal) -> Option<&str> {
    match val {
        JVal::Str(s) => Some(s.as_str()),
        JVal::Obj(obj) => obj.get("content").and_then(|c| c.as_str().ok()),
        _ => None,
    }
}

fn collect_eos_ids_from_json(root: &JVal, out: &mut Vec<i32>) {
    if let Some(v) = root.get("eos_token_id") {
        match v {
            JVal::Int(id) => {
                let id32 = *id as i32;
                if !out.contains(&id32) {
                    out.push(id32);
                }
            }
            JVal::Arr(arr) => {
                for item in arr {
                    if let Ok(id) = item.as_i64() {
                        let id32 = id as i32;
                        if !out.contains(&id32) {
                            out.push(id32);
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

impl Hy4Tokenizer {
    pub fn from_strata(sf: &StrataFile) -> Result<Self, String> {
        let man = ti_format::parse_hy4_manifest_json(sf.manifest_json(), true)?;
        let tj = man
            .tokenizer_json
            .ok_or_else(|| "Section-0 manifest missing tokenizer_json".to_string())?;
        Self::from_tokenizer_json(&tj)
    }

    pub fn from_tokenizer_json(tok_json: &str) -> Result<Self, String> {
        let core = parse_hf_tokenizer_core(tok_json)?;
        let n_vocab = core.id_to_piece.len();
        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let hy4_tags = if core.piece_to_id.contains_key(HY4_TAGS_ANGELSLIM.bos) {
            &HY4_TAGS_ANGELSLIM
        } else {
            &HY4_TAGS_OPENSOURCE
        };
        let bos_id = core.piece_to_id.get(hy4_tags.bos).copied().or(Some(HY4_BOS_ID));
        let eos_id = core.piece_to_id.get(hy4_tags.eos).copied().unwrap_or(HY4_EOS_ID);
        let think_open_id = core
            .piece_to_id
            .get(hy4_tags.think_open)
            .copied()
            .or(Some(HY4_THINK_OPEN_ID));
        let think_close_id = core
            .piece_to_id
            .get(hy4_tags.think_close)
            .copied()
            .or(Some(HY4_THINK_CLOSE_ID));
        let tool_call_open_id = core.piece_to_id.get(hy4_tags.tool_call_open).copied();
        let tool_call_close_id = core.piece_to_id.get(hy4_tags.tool_call_close).copied();
        let mut stop_tokens = Vec::new();
        for tok_str in [hy4_tags.eos, HY4_EOT_STR] {
            if let Some(&sid) = core.piece_to_id.get(tok_str) {
                if !stop_tokens.contains(&sid) {
                    stop_tokens.push(sid);
                }
            }
        }
        if core.piece_to_id.get(hy4_tags.eos).is_none()
            && (HY4_EOS_ID as usize) < n_vocab
            && !core.id_to_piece[HY4_EOS_ID as usize].is_empty()
            && !stop_tokens.contains(&HY4_EOS_ID)
        {
            stop_tokens.push(HY4_EOS_ID);
        }
        if core.piece_to_id.get(HY4_EOT_STR).is_none()
            && (HY4_EOT_ID as usize) < n_vocab
            && !core.id_to_piece[HY4_EOT_ID as usize].is_empty()
            && !stop_tokens.contains(&HY4_EOT_ID)
        {
            stop_tokens.push(HY4_EOT_ID);
        }
        if stop_tokens.is_empty() {
            stop_tokens.push(eos_id);
        }
        Ok(Self {
            id_to_piece: core.id_to_piece,
            is_special: core.is_special,
            is_added: core.is_added,
            piece_to_id: core.piece_to_id,
            merges: core.merges,
            added_by_first_byte: core.added_by_first_byte,
            byte_to_char,
            char_to_byte,
            bpe_cache: RwLock::new(BpeWordCache::new()),
            pre_tokenizer: PreTokenizerKind::Hy4OrDeepSeek,
            ignore_merges: true,
            dialect: ChatDialect::Hy4,
            bos_id,
            eos_id,
            think_open_id,
            think_close_id,
            tool_call_open_id,
            tool_call_close_id,
            think_open_str: hy4_tags.think_open,
            think_close_str: hy4_tags.think_close,
            hy4_tags,
            stop_tokens,
        })
    }

    pub fn from_hf_tokenizer_json(
        tok_json: &str,
        tokenizer_config_json: Option<&str>,
    ) -> Result<Self, String> {
        Self::from_hf_tokenizer_json_with_gen(tok_json, tokenizer_config_json, None)
    }

    pub fn from_hf_tokenizer_json_with_gen(
        tok_json: &str,
        tokenizer_config_json: Option<&str>,
        generation_config_json: Option<&str>,
    ) -> Result<Self, String> {
        let mut core = parse_hf_tokenizer_core(tok_json)?;
        let n_vocab = core.id_to_piece.len();
        let cfg_root = match tokenizer_config_json {
            Some(s) if !s.trim().is_empty() => Some(parse_json(s.as_bytes(), true)?),
            _ => None,
        };
        let gen_root = match generation_config_json {
            Some(s) if !s.trim().is_empty() => Some(parse_json(s.as_bytes(), true)?),
            _ => None,
        };

        let hy4_tags = if core.piece_to_id.contains_key(HY4_TAGS_ANGELSLIM.bos) {
            &HY4_TAGS_ANGELSLIM
        } else {
            &HY4_TAGS_OPENSOURCE
        };
        let (dialect, pre_tokenizer, default_ignore_merges) =
            if core.piece_to_id.contains_key(TOK_BOS)
                || core.piece_to_id.contains_key(HY4_TAGS_ANGELSLIM.bos)
            {
                (ChatDialect::Hy4, PreTokenizerKind::Hy4OrDeepSeek, true)
            } else if core.piece_to_id.contains_key(GLM4_GMASK)
                || core.piece_to_id.contains_key(GLM4_TOK_OBS)
                || core.piece_to_id.contains_key(GLM4_SOP)
            {
                (ChatDialect::Glm4, PreTokenizerKind::Glm4, false)
            } else if core.piece_to_id.contains_key(DSV41_TOK_BOS) {
                (
                    ChatDialect::DeepSeekV41,
                    PreTokenizerKind::Hy4OrDeepSeek,
                    true,
                )
            } else if core.piece_to_id.contains_key(TEKKEN_MODEL_SETTINGS_OPEN_STR)
                && core.piece_to_id.contains_key(TEKKEN_INST_OPEN_STR)
            {
                (ChatDialect::NemoChonk, PreTokenizerKind::TekkenNum3, true)
            } else if core.piece_to_id.contains_key(MUSE_START_STR)
                && core.piece_to_id.contains_key(MUSE_MESSAGE_STR)
            {
                (ChatDialect::Muse, PreTokenizerKind::Gpt4o, true)
            } else if core.piece_to_id.contains_key(QWEN_IM_START) {
                (ChatDialect::Qwen35, PreTokenizerKind::Qwen35, false)
            } else {
                (ChatDialect::Glm4, PreTokenizerKind::Glm4, false)
            };
        let ignore_merges = core.ignore_merges_opt.unwrap_or(default_ignore_merges);

        if dialect == ChatDialect::Glm4
            || dialect == ChatDialect::NemoChonk
            || dialect == ChatDialect::Hy4
        {
            let mut needs_sort = [false; 256];
            for (piece, &id) in &core.piece_to_id {
                let is_markup = if dialect == ChatDialect::Glm4 {
                    is_glm4_markup_piece(piece)
                } else if dialect == ChatDialect::NemoChonk {
                    is_nemochonk_markup_piece(piece)
                } else {
                    hy4_tags.is_markup_piece(piece)
                };
                if id >= 0 && (id as usize) < n_vocab && is_markup {
                    let idx = id as usize;
                    core.is_special[idx] = false;
                    core.is_added[idx] = true;
                    if let Some(&b0) = piece.as_bytes().first() {
                        let bucket = &mut core.added_by_first_byte[b0 as usize];
                        if let Some(existing) = bucket.iter_mut().find(|a| a.id == id) {
                            existing.special = false;
                        } else {
                            bucket.push(AddedToken {
                                content: piece.clone(),
                                id,
                                special: false,
                            });
                            needs_sort[b0 as usize] = true;
                        }
                    }
                }
            }
            for (b0, dirty) in needs_sort.iter().enumerate() {
                if *dirty {
                    core.added_by_first_byte[b0].sort_by(|a, b| {
                        b.content
                            .len()
                            .cmp(&a.content.len())
                            .then_with(|| a.content.cmp(&b.content))
                            .then_with(|| a.id.cmp(&b.id))
                    });
                }
            }
        }

        let mut cfg_eos_ids: Vec<i32> = Vec::new();
        if let Some(ref c) = cfg_root {
            collect_eos_ids_from_json(c, &mut cfg_eos_ids);
            if let Some(eos_str) = c.get("eos_token").and_then(extract_hf_token_str) {
                if let Some(&id) = core.piece_to_id.get(eos_str) {
                    if !cfg_eos_ids.contains(&id) {
                        cfg_eos_ids.push(id);
                    }
                }
            }
        }
        if let Some(ref g) = gen_root {
            collect_eos_ids_from_json(g, &mut cfg_eos_ids);
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let (bos_id, eos_id, think_open_str, think_close_str, tool_open_str, tool_close_str) =
            match dialect {
                ChatDialect::Hy4 => (
                    core.piece_to_id.get(hy4_tags.bos).copied().or(Some(HY4_BOS_ID)),
                    cfg_eos_ids
                        .first()
                        .copied()
                        .or_else(|| core.piece_to_id.get(hy4_tags.eos).copied())
                        .unwrap_or(HY4_EOS_ID),
                    hy4_tags.think_open,
                    hy4_tags.think_close,
                    Some(hy4_tags.tool_call_open),
                    Some(hy4_tags.tool_call_close),
                ),
                ChatDialect::DeepSeekV41 => (
                    core.piece_to_id.get(DSV41_TOK_BOS).copied().or(Some(DSV41_BOS_ID)),
                    cfg_eos_ids.first().copied().unwrap_or(DSV41_EOS_ID),
                    DSV41_THINK_OPEN,
                    DSV41_THINK_CLOSE,
                    None,
                    None,
                ),
                ChatDialect::Qwen35 | ChatDialect::Qwen4 => (
                    None,
                    cfg_eos_ids
                        .first()
                        .copied()
                        .or_else(|| core.piece_to_id.get(QWEN_IM_END).copied())
                        .unwrap_or(QWEN_IM_END_ID),
                    QWEN_THINK_OPEN,
                    QWEN_THINK_CLOSE,
                    Some(QWEN_TOOL_CALL_OPEN),
                    Some(QWEN_TOOL_CALL_CLOSE),
                ),
                ChatDialect::Glm4 => (
                    None,
                    cfg_eos_ids
                        .first()
                        .copied()
                        .or_else(|| core.piece_to_id.get(GLM4_ENDOFTEXT).copied())
                        .unwrap_or(GLM4_ENDOFTEXT_ID),
                    GLM4_THINK_OPEN,
                    GLM4_THINK_CLOSE,
                    Some(GLM4_TOOL_CALL_OPEN),
                    Some(GLM4_TOOL_CALL_CLOSE),
                ),
                ChatDialect::NemoChonk => (
                    core.piece_to_id
                        .get(TEKKEN_BOS_STR)
                        .copied()
                        .or(Some(TEKKEN_BOS_ID)),
                    cfg_eos_ids
                        .first()
                        .copied()
                        .or_else(|| core.piece_to_id.get(TEKKEN_EOS_STR).copied())
                        .unwrap_or(TEKKEN_EOS_ID),
                    TEKKEN_THINK_OPEN_STR,
                    TEKKEN_THINK_CLOSE_STR,
                    None,
                    None,
                ),
                ChatDialect::Muse => (
                    core.piece_to_id
                        .get(MUSE_BOS_STR)
                        .copied()
                        .or(Some(MUSE_BOS_TOKEN_ID)),
                    cfg_eos_ids
                        .first()
                        .copied()
                        .or_else(|| core.piece_to_id.get(MUSE_EOS_STR).copied())
                        .unwrap_or(MUSE_EOS_TOKEN_ID),
                    MUSE_START_STR,
                    MUSE_EOM_STR,
                    None,
                    None,
                ),
            };

        let think_open_id = core.piece_to_id.get(think_open_str).copied();
        let think_close_id = core.piece_to_id.get(think_close_str).copied();
        let tool_call_open_id = tool_open_str.and_then(|s| core.piece_to_id.get(s).copied());
        let tool_call_close_id = tool_close_str.and_then(|s| core.piece_to_id.get(s).copied());

        let mut stop_tokens = vec![eos_id];
        for id in cfg_eos_ids {
            if id >= 0 && (id as usize) < n_vocab && !stop_tokens.contains(&id) {
                stop_tokens.push(id);
            }
        }
        match dialect {
            ChatDialect::Glm4 => {
                for tok_str in [GLM4_ENDOFTEXT, GLM4_TOK_USER, GLM4_TOK_OBS] {
                    if let Some(&sid) = core.piece_to_id.get(tok_str) {
                        if !stop_tokens.contains(&sid) {
                            stop_tokens.push(sid);
                        }
                    }
                }
            }
            ChatDialect::Qwen35 | ChatDialect::Qwen4 => {
                for tok_str in [QWEN_IM_END, QWEN_ENDOFTEXT] {
                    if let Some(&sid) = core.piece_to_id.get(tok_str) {
                        if !stop_tokens.contains(&sid) {
                            stop_tokens.push(sid);
                        }
                    }
                }
            }
            ChatDialect::Hy4 => {
                for tok_str in [hy4_tags.eos, HY4_EOT_STR] {
                    if let Some(&sid) = core.piece_to_id.get(tok_str) {
                        if !stop_tokens.contains(&sid) {
                            stop_tokens.push(sid);
                        }
                    }
                }
                if core.piece_to_id.get(HY4_EOT_STR).is_none()
                    && (HY4_EOT_ID as usize) < n_vocab
                    && core.is_special[HY4_EOT_ID as usize]
                    && !core.id_to_piece[HY4_EOT_ID as usize].is_empty()
                    && !stop_tokens.contains(&HY4_EOT_ID)
                {
                    stop_tokens.push(HY4_EOT_ID);
                }
            }
            ChatDialect::DeepSeekV41 => {
                if let Some(&eot) = core.piece_to_id.get("<|EOT|>") {
                    if !stop_tokens.contains(&eot) {
                        stop_tokens.push(eot);
                    }
                }
            }
            ChatDialect::NemoChonk => {
                if let Some(&eos) = core.piece_to_id.get(TEKKEN_EOS_STR) {
                    if !stop_tokens.contains(&eos) {
                        stop_tokens.push(eos);
                    }
                }
            }
            ChatDialect::Muse => {
                for tok_str in [MUSE_EOS_STR, MUSE_EOT_STR] {
                    if let Some(&sid) = core.piece_to_id.get(tok_str) {
                        if !stop_tokens.contains(&sid) {
                            stop_tokens.push(sid);
                        }
                    }
                }
            }
        }

        Ok(Self {
            id_to_piece: core.id_to_piece,
            is_special: core.is_special,
            is_added: core.is_added,
            piece_to_id: core.piece_to_id,
            merges: core.merges,
            added_by_first_byte: core.added_by_first_byte,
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
            hy4_tags,
            stop_tokens,
        })
    }

    pub fn from_hf_tokenizer_dir(dir: &Path) -> Result<Self, String> {
        let tok_path = if dir.is_file() {
            dir.to_path_buf()
        } else {
            dir.join("tokenizer.json")
        };
        let parent = tok_path.parent().unwrap_or(dir);
        let tok_json = std::fs::read_to_string(&tok_path)
            .map_err(|e| format!("read {}: {e}", tok_path.display()))?;
        let cfg_path = parent.join("tokenizer_config.json");
        let cfg_json = if cfg_path.is_file() {
            Some(
                std::fs::read_to_string(&cfg_path)
                    .map_err(|e| format!("read {}: {e}", cfg_path.display()))?,
            )
        } else {
            None
        };
        let gen_path = parent.join("generation_config.json");
        let gen_json = if gen_path.is_file() {
            Some(
                std::fs::read_to_string(&gen_path)
                    .map_err(|e| format!("read {}: {e}", gen_path.display()))?,
            )
        } else {
            None
        };
        Self::from_hf_tokenizer_json_with_gen(
            &tok_json,
            cfg_json.as_deref(),
            gen_json.as_deref(),
        )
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
        let (dialect, pre_tokenizer, ignore_merges) = if pre == "hy_v4"
            || matches!(arch, "hy_v4_flash" | "hy_v4")
        {
            (ChatDialect::Hy4, PreTokenizerKind::Hy4OrDeepSeek, true)
        } else if pre == "tekken-num3" || arch == "nemochonk" {
            (ChatDialect::NemoChonk, PreTokenizerKind::TekkenNum3, true)
        } else if matches!(pre, "inkling2" | "llama4") || arch == "muse-glimmer" {
            (ChatDialect::Muse, PreTokenizerKind::Gpt4o, true)
        } else if pre == "qwen4" {
            (ChatDialect::Qwen4, PreTokenizerKind::Qwen35, true)
        } else if matches!(pre, "qwen35" | "qwen2")
            || matches!(
                arch,
                "qwen4exp" | "qwen35" | "qwen35moe" | "qwen2" | "qwen3" | "qwen3moe"
            )
        {
            (ChatDialect::Qwen35, PreTokenizerKind::Qwen35, false)
        } else if matches!(pre, "glm4" | "glm5" | "chatglm4" | "glm-4" | "glm-5")
            || matches!(
                arch,
                "glm-dsa" | "glm5-next" | "glm4" | "glm4moe" | "glm4_moe"
            )
        {
            (ChatDialect::Glm4, PreTokenizerKind::Glm4, false)
        } else {
            (ChatDialect::DeepSeekV41, PreTokenizerKind::Hy4OrDeepSeek, true)
        };
        let is_hy4 = dialect == ChatDialect::Hy4;
        let hy4_tags = if is_hy4 && tokens.iter().any(|p| p == HY4_TAGS_ANGELSLIM.bos) {
            &HY4_TAGS_ANGELSLIM
        } else {
            &HY4_TAGS_OPENSOURCE
        };
        let is_qwen = matches!(dialect, ChatDialect::Qwen35 | ChatDialect::Qwen4);
        let is_glm4 = dialect == ChatDialect::Glm4;
        let is_nemochonk = dialect == ChatDialect::NemoChonk;
        let is_muse = dialect == ChatDialect::Muse;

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
            let is_glm4_markup = is_glm4 && is_glm4_markup_piece(piece.as_str());
            let is_nemochonk_markup = is_nemochonk && is_nemochonk_markup_piece(piece.as_str());
            let is_hy4_markup = is_hy4 && hy4_tags.is_markup_piece(piece.as_str());
            let is_hy4_control = is_hy4 && hy4_tags.is_control_piece(piece.as_str());
            if (ty == 3
                || ty == 4
                || is_qwen_markup
                || is_glm4_markup
                || is_nemochonk_markup
                || is_hy4_markup
                || is_hy4_control)
                && !piece.is_empty()
            {
                let special = (ty == 3 || is_hy4_control)
                    && !is_qwen_markup
                    && !is_glm4_markup
                    && !is_nemochonk_markup
                    && !is_hy4_markup;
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
        let bos_id =
            if !is_hy4 && (add_bos == Some(false) || ((is_qwen || is_glm4) && add_bos != Some(true))) {
                None
            } else {
                model
                    .meta("tokenizer.ggml.bos_token_id")
                    .and_then(|v| v.as_i32())
                    .or_else(|| {
                        if is_hy4 {
                            piece_to_id
                                .get(hy4_tags.bos)
                                .copied()
                                .or(Some(HY4_BOS_ID))
                        } else if is_nemochonk {
                            Some(TEKKEN_BOS_ID)
                        } else if is_muse {
                            Some(MUSE_BOS_TOKEN_ID)
                        } else {
                            Some(DSV41_BOS_ID)
                        }
                    })
            };
        let eos_id = model
            .meta("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_i32())
            .unwrap_or_else(|| {
                if is_hy4 {
                    piece_to_id.get(hy4_tags.eos).copied().unwrap_or(HY4_EOS_ID)
                } else if is_qwen {
                    QWEN_IM_END_ID
                } else if is_glm4 {
                    piece_to_id
                        .get(GLM4_ENDOFTEXT)
                        .copied()
                        .unwrap_or(GLM4_ENDOFTEXT_ID)
                } else if is_nemochonk {
                    piece_to_id
                        .get(TEKKEN_EOS_STR)
                        .copied()
                        .unwrap_or(TEKKEN_EOS_ID)
                } else if is_muse {
                    piece_to_id
                        .get(MUSE_EOS_STR)
                        .copied()
                        .unwrap_or(MUSE_EOS_TOKEN_ID)
                } else {
                    DSV41_EOS_ID
                }
            });
        let think_open_str = if is_hy4 {
            hy4_tags.think_open
        } else if is_qwen {
            QWEN_THINK_OPEN
        } else if is_glm4 {
            GLM4_THINK_OPEN
        } else if is_nemochonk {
            TEKKEN_THINK_OPEN_STR
        } else if is_muse {
            MUSE_START_STR
        } else {
            DSV41_THINK_OPEN
        };
        let think_close_str = if is_hy4 {
            hy4_tags.think_close
        } else if is_qwen {
            QWEN_THINK_CLOSE
        } else if is_glm4 {
            GLM4_THINK_CLOSE
        } else if is_nemochonk {
            TEKKEN_THINK_CLOSE_STR
        } else if is_muse {
            MUSE_EOM_STR
        } else {
            DSV41_THINK_CLOSE
        };
        let think_open_id = piece_to_id.get(think_open_str).copied().or_else(|| {
            if is_hy4 && (HY4_THINK_OPEN_ID as usize) < n_vocab {
                Some(HY4_THINK_OPEN_ID)
            } else {
                None
            }
        });
        let think_close_id = piece_to_id.get(think_close_str).copied().or_else(|| {
            if is_hy4 && (HY4_THINK_CLOSE_ID as usize) < n_vocab {
                Some(HY4_THINK_CLOSE_ID)
            } else {
                None
            }
        });
        let tool_call_open_id = if is_hy4 {
            piece_to_id.get(hy4_tags.tool_call_open).copied()
        } else if is_qwen {
            piece_to_id.get(QWEN_TOOL_CALL_OPEN).copied()
        } else if is_glm4 {
            piece_to_id.get(GLM4_TOOL_CALL_OPEN).copied()
        } else {
            None
        };
        let tool_call_close_id = if is_hy4 {
            piece_to_id.get(hy4_tags.tool_call_close).copied()
        } else if is_qwen {
            piece_to_id.get(QWEN_TOOL_CALL_CLOSE).copied()
        } else if is_glm4 {
            piece_to_id.get(GLM4_TOOL_CALL_CLOSE).copied()
        } else {
            None
        };

        let mut stop_tokens = vec![eos_id];
        if is_hy4 {
            for tok_str in [hy4_tags.eos, HY4_EOT_STR] {
                if let Some(&sid) = piece_to_id.get(tok_str) {
                    if !stop_tokens.contains(&sid) {
                        stop_tokens.push(sid);
                    }
                }
            }
            if piece_to_id.get(HY4_EOT_STR).is_none()
                && (HY4_EOT_ID as usize) < n_vocab
                && is_special[HY4_EOT_ID as usize]
                && !id_to_piece[HY4_EOT_ID as usize].is_empty()
                && !stop_tokens.contains(&HY4_EOT_ID)
            {
                stop_tokens.push(HY4_EOT_ID);
            }
        } else if is_qwen {
            for tok_str in [QWEN_IM_END, QWEN_ENDOFTEXT] {
                if let Some(&sid) = piece_to_id.get(tok_str) {
                    if !stop_tokens.contains(&sid) {
                        stop_tokens.push(sid);
                    }
                }
            }
        } else if is_glm4 {
            for tok_str in [GLM4_ENDOFTEXT, GLM4_TOK_USER, GLM4_TOK_OBS] {
                if let Some(&sid) = piece_to_id.get(tok_str) {
                    if !stop_tokens.contains(&sid) {
                        stop_tokens.push(sid);
                    }
                }
            }
        } else if is_muse {
            for tok_str in [MUSE_EOS_STR, MUSE_EOT_STR] {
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
            hy4_tags,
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
            hy4_tags: &HY4_TAGS_OPENSOURCE,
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
            hy4_tags: &HY4_TAGS_OPENSOURCE,
            stop_tokens: vec![QWEN_IM_END_ID, QWEN_ENDOFTEXT_ID],
        }
    }

    pub fn mock_glm4_tokenizer() -> Self {
        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let n_vocab = GLM4_VOCAB_SIZE;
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
            (GLM4_ENDOFTEXT_ID, GLM4_ENDOFTEXT, true),
            (GLM4_MASK_ID, GLM4_MASK, true),
            (GLM4_GMASK_ID, GLM4_GMASK, true),
            (GLM4_SMASK_ID, GLM4_SMASK, true),
            (GLM4_SOP_ID, GLM4_SOP, true),
            (GLM4_EOP_ID, GLM4_EOP, true),
            (GLM4_SYS_ID, GLM4_TOK_SYS, true),
            (GLM4_USER_ID, GLM4_TOK_USER, true),
            (GLM4_ASST_ID, GLM4_TOK_ASST, true),
            (GLM4_OBS_ID, GLM4_TOK_OBS, true),
            (GLM4_THINK_OPEN_ID, GLM4_THINK_OPEN, false),
            (GLM4_THINK_CLOSE_ID, GLM4_THINK_CLOSE, false),
            (GLM4_TOOL_CALL_OPEN_ID, GLM4_TOOL_CALL_OPEN, false),
            (GLM4_TOOL_CALL_CLOSE_ID, GLM4_TOOL_CALL_CLOSE, false),
            (GLM4_TOOL_RESP_OPEN_ID, GLM4_TOOL_RESP_OPEN, false),
            (GLM4_TOOL_RESP_CLOSE_ID, GLM4_TOOL_RESP_CLOSE, false),
            (GLM4_ARG_KEY_OPEN_ID, GLM4_ARG_KEY_OPEN, false),
            (GLM4_ARG_KEY_CLOSE_ID, GLM4_ARG_KEY_CLOSE, false),
            (GLM4_ARG_VAL_OPEN_ID, GLM4_ARG_VAL_OPEN, false),
            (GLM4_ARG_VAL_CLOSE_ID, GLM4_ARG_VAL_CLOSE, false),
            (GLM4_NOTHINK_ID, GLM4_NOTHINK, false),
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
            pre_tokenizer: PreTokenizerKind::Glm4,
            ignore_merges: false,
            dialect: ChatDialect::Glm4,
            bos_id: None,
            eos_id: GLM4_ENDOFTEXT_ID,
            think_open_id: Some(GLM4_THINK_OPEN_ID),
            think_close_id: Some(GLM4_THINK_CLOSE_ID),
            tool_call_open_id: Some(GLM4_TOOL_CALL_OPEN_ID),
            tool_call_close_id: Some(GLM4_TOOL_CALL_CLOSE_ID),
            think_open_str: GLM4_THINK_OPEN,
            think_close_str: GLM4_THINK_CLOSE,
            hy4_tags: &HY4_TAGS_OPENSOURCE,
            stop_tokens: vec![GLM4_ENDOFTEXT_ID, GLM4_USER_ID, GLM4_OBS_ID],
        }
    }

    pub fn mock_nemochonk_tokenizer() -> Self {
        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let n_vocab = 2048usize;
        let mut id_to_piece = vec![String::new(); n_vocab];
        let mut is_special = vec![false; n_vocab];
        let mut is_added = vec![false; n_vocab];
        let mut piece_to_id = BTreeMap::new();
        for b in 0u8..=255 {
            let idx = 1000 + b as usize;
            let s: String = core::iter::once(byte_to_char[b as usize]).collect();
            id_to_piece[idx] = s.clone();
            piece_to_id.insert(s, idx as i32);
        }
        let mut added_by_first_byte: [Vec<AddedToken>; 256] =
            core::array::from_fn(|_| Vec::new());
        let specials = [
            (TEKKEN_BOS_ID, TEKKEN_BOS_STR, true),
            (TEKKEN_EOS_ID, TEKKEN_EOS_STR, true),
            (TEKKEN_INST_OPEN_ID, TEKKEN_INST_OPEN_STR, true),
            (TEKKEN_INST_CLOSE_ID, TEKKEN_INST_CLOSE_STR, true),
            (TEKKEN_AVAIL_TOOLS_OPEN_ID, TEKKEN_AVAIL_TOOLS_OPEN_STR, true),
            (TEKKEN_AVAIL_TOOLS_CLOSE_ID, TEKKEN_AVAIL_TOOLS_CLOSE_STR, true),
            (TEKKEN_TOOL_RESULTS_OPEN_ID, TEKKEN_TOOL_RESULTS_OPEN_STR, true),
            (TEKKEN_TOOL_RESULTS_CLOSE_ID, TEKKEN_TOOL_RESULTS_CLOSE_STR, true),
            (TEKKEN_TOOL_CALLS_ID, TEKKEN_TOOL_CALLS_STR, false),
            (TEKKEN_SYSTEM_OPEN_ID, TEKKEN_SYSTEM_OPEN_STR, true),
            (TEKKEN_SYSTEM_CLOSE_ID, TEKKEN_SYSTEM_CLOSE_STR, true),
            (TEKKEN_ARGS_ID, TEKKEN_ARGS_STR, false),
            (TEKKEN_THINK_OPEN_ID, TEKKEN_THINK_OPEN_STR, false),
            (TEKKEN_THINK_CLOSE_ID, TEKKEN_THINK_CLOSE_STR, false),
            (TEKKEN_MODEL_SETTINGS_OPEN_ID, TEKKEN_MODEL_SETTINGS_OPEN_STR, true),
            (TEKKEN_MODEL_SETTINGS_CLOSE_ID, TEKKEN_MODEL_SETTINGS_CLOSE_STR, true),
        ];
        for (id, s, sp) in specials {
            let idx = id as usize;
            id_to_piece[idx] = s.to_string();
            is_special[idx] = sp;
            is_added[idx] = true;
            piece_to_id.insert(s.to_string(), id);
            added_by_first_byte[s.as_bytes()[0] as usize].push(AddedToken {
                content: s.to_string(),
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
            pre_tokenizer: PreTokenizerKind::TekkenNum3,
            ignore_merges: true,
            dialect: ChatDialect::NemoChonk,
            bos_id: Some(TEKKEN_BOS_ID),
            eos_id: TEKKEN_EOS_ID,
            think_open_id: Some(TEKKEN_THINK_OPEN_ID),
            think_close_id: Some(TEKKEN_THINK_CLOSE_ID),
            tool_call_open_id: None,
            tool_call_close_id: None,
            think_open_str: TEKKEN_THINK_OPEN_STR,
            think_close_str: TEKKEN_THINK_CLOSE_STR,
            hy4_tags: &HY4_TAGS_OPENSOURCE,
            stop_tokens: vec![TEKKEN_EOS_ID],
        }
    }
}
