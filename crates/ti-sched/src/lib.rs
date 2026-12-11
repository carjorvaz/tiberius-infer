#![forbid(unsafe_code)]

mod metrics;
mod runner;
mod sampling;
mod scheduler;
mod spec_control;
mod suffix;
mod think_guard;

pub use metrics::{AtomicPromptProgressTable, DEFAULT_MAX_PENDING, DEFAULT_STEP_CHANNEL_CAP, EngineMetrics, FinishReason, PROMPT_PROGRESS_SLOTS, Priority, PromptProgress, RunnerStepMetrics, SchedulerConfig, SharedPromptProgress, StepDelta, StepEvent};
pub use runner::{BatchedSpecDraftReq, MockModelRunner, ModelRunner, RequestSubmission};
pub use sampling::{COMPACT_LOGITS_DEFAULT_CAP, COMPACT_LOGITS_WITH_Z_MARGIN_SCALE, DraftCandidate, LogitRow, SamplingParams, compact_row_covers_top_p, compute_target_probs, compute_target_probs_compact, compute_target_probs_compact_with_z, logit_row_margin_with_z, probs_entropy_nats, sample_token, sample_token_compact, sample_token_compact_with_entropy, sample_token_compact_with_entropy_and_z, sample_token_with_entropy, specinfer_verify_step, specinfer_verify_step_probs};
pub use scheduler::Scheduler;
pub use spec_control::{BATCHED_SPEC_MAX_PER_REQ_K, CONF_CAL_MAX_FACTOR, CONF_CAL_MIN_FACTOR, GateState, LiveVerifyCostTracker, OnlineConfCalibrator, SPLIT_CONF_CAL_MAX_FACTOR, SPLIT_CONF_CAL_MIN_FACTOR, SplitConfCalibrator, TargetEntropyGate, VERIFY_COST_MAX_M};
pub use suffix::{SUFFIX_HASH_BUCKETS, SUFFIX_MAX_CHAIN_STEPS, SUFFIX_MAX_DRAFT, SUFFIX_MAX_MATCH_LEN, SUFFIX_RING_CAP, SuffixDrafter, SuffixMatch};
pub use think_guard::{DEFAULT_THINK_WRAP_FRAC, THINK_LOOP_MAX_SPAN, THINK_LOOP_MIN_SPAN, THINK_LOOP_REPEAT_THRESHOLD, THINK_PASSAGE_CHECK_STRIDE, THINK_PASSAGE_COVERAGE_THRESHOLD, THINK_PASSAGE_HISTORY_CAP, THINK_PASSAGE_MIN_OCCURRENCES, THINK_PASSAGE_NGRAM, THINK_PASSAGE_WINDOW, THINK_SINGLE_TOK_RUN_THRESHOLD, THINK_WRAP_LARGE_CAP_MIN_RESERVE_TOKENS, THINK_WRAP_LARGE_CAP_THRESHOLD, THINK_WRAP_MAX_RESERVE_TOKENS, THINK_WRAP_MIN_MAX_TOKENS, ThinkGuardConfig, detect_think_passage_loop, detect_think_repetition_loop};
