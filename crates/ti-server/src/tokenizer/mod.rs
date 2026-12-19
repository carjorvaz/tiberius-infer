mod bpe;
mod completion;
mod loaders;
mod pretok;
mod prompt_cache;
mod templates;

pub use bpe::{Hy4Tokenizer, StreamUtf8Decoder};
pub use completion::{
    parse_assistant_completion, parse_dsv41_completion, parse_glm4_completion,
    parse_glm4_completion_with_tools, parse_muse_completion_with_tools,
    parse_nemochonk_completion_with_tools, parse_qwen_completion, parse_qwen_completion_with_tools,
    ParsedCompletion,
};
pub use pretok::{
    split_cjk_kana, split_glm4_regex, split_numbers_1_to_3, split_qwen35_regex, split_step3_regex,
};
pub use prompt_cache::{BILLING_HEADER_PREFIX, PromptEncoder, ToolOrderStabilizer, meet_held_prefix, pin_billing_stamp, reorder_tool_messages, splice_held_prefix};
pub use templates::{
    build_glm4_segments, build_muse_segments, build_nemochonk_segments, build_qwen35_segments,
    build_qwen4_segments, format_dsv41_prompt, format_glm4_prompt, format_hy4_prompt,
    format_muse_prompt, format_nemochonk_prompt, format_qwen35_prompt, format_qwen4_prompt,
    json_escape, jval_to_json, parse_json_object_ordered_raw,
};
pub use ti_muse::config::{
    MUSE_BOS_TOKEN_ID, MUSE_EOM_TOKEN_ID, MUSE_EOS_TOKEN_ID, MUSE_EOT_TOKEN_ID,
    MUSE_MESSAGE_TOKEN_ID, MUSE_PAD_TOKEN_ID, MUSE_START_TOKEN_ID,
};
pub use ti_muse::tokenizer_gpt4o::{
    split_gpt4o, MUSE_BOS_STR, MUSE_EOM_STR, MUSE_EOS_STR, MUSE_EOT_STR, MUSE_MESSAGE_STR,
    MUSE_PAD_STR, MUSE_START_STR,
};
pub use ti_nemochonk::tokenizer_tekken::{
    split_tekken_num3, TEKKEN_ARGS_ID, TEKKEN_ARGS_STR, TEKKEN_AVAIL_TOOLS_CLOSE_ID,
    TEKKEN_AVAIL_TOOLS_CLOSE_STR, TEKKEN_AVAIL_TOOLS_OPEN_ID, TEKKEN_AVAIL_TOOLS_OPEN_STR,
    TEKKEN_BOS_ID, TEKKEN_BOS_STR, TEKKEN_EOS_ID, TEKKEN_EOS_STR, TEKKEN_INST_CLOSE_ID,
    TEKKEN_INST_CLOSE_STR, TEKKEN_INST_OPEN_ID, TEKKEN_INST_OPEN_STR,
    TEKKEN_MODEL_SETTINGS_CLOSE_ID, TEKKEN_MODEL_SETTINGS_CLOSE_STR, TEKKEN_MODEL_SETTINGS_OPEN_ID,
    TEKKEN_MODEL_SETTINGS_OPEN_STR, TEKKEN_PAD_ID, TEKKEN_SYSTEM_CLOSE_ID, TEKKEN_SYSTEM_CLOSE_STR,
    TEKKEN_SYSTEM_OPEN_ID, TEKKEN_SYSTEM_OPEN_STR, TEKKEN_THINK_CLOSE_ID, TEKKEN_THINK_CLOSE_STR,
    TEKKEN_THINK_OPEN_ID, TEKKEN_THINK_OPEN_STR, TEKKEN_TOOL_CALLS_ID, TEKKEN_TOOL_CALLS_STR,
    TEKKEN_TOOL_RESULTS_CLOSE_ID, TEKKEN_TOOL_RESULTS_CLOSE_STR, TEKKEN_TOOL_RESULTS_OPEN_ID,
    TEKKEN_TOOL_RESULTS_OPEN_STR, TEKKEN_UNK_ID, TEKKEN_VOCAB_SIZE,
};

pub const HY4_BOS_ID: i32 = 120_000;
pub const HY4_MID_ID: i32 = 120_001;
pub const HY4_PAD_ID: i32 = 120_002;
pub const HY4_EOT_ID: i32 = 120_008;
pub const HY4_EOS_ID: i32 = 120_025;
pub const HY4_THINK_OPEN_ID: i32 = 120_029;
pub const HY4_THINK_CLOSE_ID: i32 = 120_030;

pub const DSV41_BOS_ID: i32 = 0;
pub const DSV41_EOS_ID: i32 = 1;

pub const QWEN_ENDOFTEXT_ID: i32 = 248_044;
pub const QWEN_IM_START_ID: i32 = 248_045;
pub const QWEN_IM_END_ID: i32 = 248_046;
pub const QWEN_IMAGE_PAD_ID: i32 = 248_056;
pub const QWEN_VIDEO_PAD_ID: i32 = 248_057;
pub const QWEN_TOOL_CALL_OPEN_ID: i32 = 248_058;
pub const QWEN_TOOL_CALL_CLOSE_ID: i32 = 248_059;
pub const QWEN_TOOL_RESP_OPEN_ID: i32 = 248_066;
pub const QWEN_TOOL_RESP_CLOSE_ID: i32 = 248_067;
pub const QWEN_THINK_OPEN_ID: i32 = 248_068;
pub const QWEN_THINK_CLOSE_ID: i32 = 248_069;
pub const QWEN_VOCAB_SIZE: usize = 248_320;

pub const TOK_BOS: &str = "<｜hy_start:opensource｜>";
pub const TOK_MID: &str = "<｜hy_middle:opensource｜>";
pub const TOK_EOS: &str = "<｜hy_end:opensource｜>";
pub const TOK_REASON_MODE: &str = "<｜reasoning_mode:opensource｜>";
pub const TOK_THINK_OPEN: &str = "<think:opensource>";
pub const TOK_THINK_CLOSE: &str = "</think:opensource>";
pub const TOK_TOOL_CALL_OPEN: &str = "<tool_call:opensource>";
pub const TOK_TOOL_CALL_CLOSE: &str = "</tool_call:opensource>";
pub const TOK_TOOL_CALLS_OPEN: &str = "<tool_calls:opensource>";
pub const TOK_TOOL_CALLS_CLOSE: &str = "</tool_calls:opensource>";
pub const TOK_TOOL_RESP_OPEN: &str = "<tool_response:opensource>";
pub const TOK_TOOL_RESP_CLOSE: &str = "</tool_response:opensource>";
pub const TOK_ARG_KEY_OPEN: &str = "<arg_key:opensource>";
pub const TOK_ARG_KEY_CLOSE: &str = "</arg_key:opensource>";
pub const TOK_ARG_VAL_OPEN: &str = "<arg_value:opensource>";
pub const TOK_ARG_VAL_CLOSE: &str = "</arg_value:opensource>";

pub const DSV41_TOK_BOS: &str = "<｜begin▁of▁sentence｜>";
pub const DSV41_TOK_EOS: &str = "<｜end▁of▁sentence｜>";
pub const DSV41_TOK_SYS: &str = "<｜System｜>";
pub const DSV41_TOK_USER: &str = "<｜User｜>";
pub const DSV41_TOK_ASST: &str = "<｜Assistant｜>";
pub const DSV41_THINK_OPEN: &str = "<think>";
pub const DSV41_THINK_CLOSE: &str = "</think>";
pub const DSV41_DSML_CALLS_OPEN: &str = "<｜DSML｜ calls>";
pub const DSV41_DSML_CALLS_CLOSE: &str = "</｜DSML｜ calls>";
pub const DSV41_DSML_INVOKE_PREFIX: &str = "<｜DSML｜ invoke";
pub const DSV41_DSML_INVOKE_CLOSE: &str = "</｜DSML｜ invoke>";
pub const DSV41_DSML_PARAM_PREFIX: &str = "<｜DSML｜ parameter";
pub const DSV41_DSML_PARAM_CLOSE: &str = "</｜DSML｜ parameter>";

pub const QWEN_ENDOFTEXT: &str = "<|endoftext|>";
pub const QWEN_IM_START: &str = "<|im_start|>";
pub const QWEN_IM_END: &str = "<|im_end|>";
pub const QWEN_THINK_OPEN: &str = "<think>";
pub const QWEN_THINK_CLOSE: &str = "</think>";
pub const QWEN_TOOL_CALL_OPEN: &str = "<tool_call>";
pub const QWEN_TOOL_CALL_CLOSE: &str = "</tool_call>";
pub const QWEN_TOOL_RESP_OPEN: &str = "<tool_response>";
pub const QWEN_TOOL_RESP_CLOSE: &str = "</tool_response>";

pub const GLM4_VOCAB_SIZE: usize = 154_880;
pub const GLM4_ENDOFTEXT_ID: i32 = 154_820;
pub const GLM4_MASK_ID: i32 = 154_821;
pub const GLM4_GMASK_ID: i32 = 154_822;
pub const GLM4_SMASK_ID: i32 = 154_823;
pub const GLM4_SOP_ID: i32 = 154_824;
pub const GLM4_EOP_ID: i32 = 154_825;
pub const GLM4_SYS_ID: i32 = 154_826;
pub const GLM4_USER_ID: i32 = 154_827;
pub const GLM4_ASST_ID: i32 = 154_828;
pub const GLM4_OBS_ID: i32 = 154_829;
pub const GLM4_THINK_OPEN_ID: i32 = 154_841;
pub const GLM4_THINK_CLOSE_ID: i32 = 154_842;
pub const GLM4_TOOL_CALL_OPEN_ID: i32 = 154_843;
pub const GLM4_TOOL_CALL_CLOSE_ID: i32 = 154_844;
pub const GLM4_TOOL_RESP_OPEN_ID: i32 = 154_845;
pub const GLM4_TOOL_RESP_CLOSE_ID: i32 = 154_846;
pub const GLM4_ARG_KEY_OPEN_ID: i32 = 154_847;
pub const GLM4_ARG_KEY_CLOSE_ID: i32 = 154_848;
pub const GLM4_ARG_VAL_OPEN_ID: i32 = 154_849;
pub const GLM4_ARG_VAL_CLOSE_ID: i32 = 154_850;
pub const GLM4_NOTHINK_ID: i32 = 154_851;

pub const GLM4_ENDOFTEXT: &str = "<|endoftext|>";
pub const GLM4_MASK: &str = "[MASK]";
pub const GLM4_GMASK: &str = "[gMASK]";
pub const GLM4_SMASK: &str = "[sMASK]";
pub const GLM4_SOP: &str = "<sop>";
pub const GLM4_EOP: &str = "<eop>";
pub const GLM4_TOK_SYS: &str = "<|system|>";
pub const GLM4_TOK_USER: &str = "<|user|>";
pub const GLM4_TOK_ASST: &str = "<|assistant|>";
pub const GLM4_TOK_OBS: &str = "<|observation|>";
pub const GLM4_THINK_OPEN: &str = "<think>";
pub const GLM4_THINK_CLOSE: &str = "</think>";
pub const GLM4_TOOL_CALL_OPEN: &str = "<tool_call>";
pub const GLM4_TOOL_CALL_CLOSE: &str = "</tool_call>";
pub const GLM4_TOOL_RESP_OPEN: &str = "<tool_response>";
pub const GLM4_TOOL_RESP_CLOSE: &str = "</tool_response>";
pub const GLM4_ARG_KEY_OPEN: &str = "<arg_key>";
pub const GLM4_ARG_KEY_CLOSE: &str = "</arg_key>";
pub const GLM4_ARG_VAL_OPEN: &str = "<arg_value>";
pub const GLM4_ARG_VAL_CLOSE: &str = "</arg_value>";
pub const GLM4_NOTHINK: &str = "/nothink";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatDialect {
    Hy4,
    DeepSeekV41,
    Qwen35,
    Qwen4,
    Glm4,
    NemoChonk,
    Muse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreTokenizerKind {
    Hy4OrDeepSeek,
    Qwen35,
    Glm4,
    TekkenNum3,
    Gpt4o,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4Segment {
    pub text: String,
    pub allow_special: bool,
}

#[derive(Clone, Debug)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

#[derive(Clone, Debug)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

#[derive(Clone, Debug)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters_json: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningEffort {
    Low,
    Medium,
    High,
    Max,
    NoThink,
}

impl ReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            ReasoningEffort::Low => "low",
            ReasoningEffort::Medium => "medium",
            ReasoningEffort::High => "high",
            ReasoningEffort::Max => "max",
            ReasoningEffort::NoThink => "no_think",
        }
    }
}
