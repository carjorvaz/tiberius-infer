use ti_kv::{PagedKvPool, SeqKvState};

pub const ERGO_DSPARK_NUM_LAYERS: usize = 5;
pub const ERGO_DSPARK_BLOCK_SIZE: usize = 8;
pub const ERGO_DSPARK_TARGET_LAYERS: [usize; ERGO_DSPARK_NUM_LAYERS] = [1, 16, 31, 46, 61];
pub const ERGO_DSPARK_HIDDEN: usize = 8192;
pub const ERGO_DSPARK_HEADS: usize = 64;
pub const ERGO_DSPARK_KV_HEADS: usize = 8;
pub const ERGO_DSPARK_HEAD_DIM: usize = 128;
pub const ERGO_DSPARK_INTER: usize = 16_384;
pub const ERGO_DSPARK_SLIDING_WINDOW: usize = 32_768;
pub const ERGO_DSPARK_MASK_TOKEN_ID: i32 = 4;
pub const ERGO_DSPARK_MARKOV_RANK: usize = 256;
pub const ERGO_DSPARK_CONF_ALPHA: f32 = 1.0;

#[derive(Clone, Debug, PartialEq)]
pub struct ErgoDsparkConfig {
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub sliding_window: usize,
    pub block_size: usize,
    pub target_layer_ids: Vec<usize>,
    pub mask_token_id: i32,
    pub enable_confidence_head: bool,
    pub confidence_head_alpha: f32,
    pub confidence_head_with_markov: bool,
    pub markov_rank: usize,
    pub vocab_size: usize,
}

impl ErgoDsparkConfig {
    pub fn official_3b() -> Self {
        Self {
            num_hidden_layers: ERGO_DSPARK_NUM_LAYERS,
            hidden_size: ERGO_DSPARK_HIDDEN,
            num_attention_heads: ERGO_DSPARK_HEADS,
            num_key_value_heads: ERGO_DSPARK_KV_HEADS,
            head_dim: ERGO_DSPARK_HEAD_DIM,
            intermediate_size: ERGO_DSPARK_INTER,
            sliding_window: ERGO_DSPARK_SLIDING_WINDOW,
            block_size: ERGO_DSPARK_BLOCK_SIZE,
            target_layer_ids: ERGO_DSPARK_TARGET_LAYERS.to_vec(),
            mask_token_id: ERGO_DSPARK_MASK_TOKEN_ID,
            enable_confidence_head: true,
            confidence_head_alpha: ERGO_DSPARK_CONF_ALPHA,
            confidence_head_with_markov: true,
            markov_rank: ERGO_DSPARK_MARKOV_RANK,
            vocab_size: 262_144,
        }
    }

    pub fn validate(&self, target_num_layers: usize) -> Result<(), String> {
        if self.num_hidden_layers == 0 || self.hidden_size == 0 || self.vocab_size == 0 {
            return Err("ErgoDsparkConfig dims must be > 0".to_string());
        }
        if self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.head_dim == 0
            || self.num_attention_heads % self.num_key_value_heads != 0
        {
            return Err("invalid ErgoDsparkConfig GQA dims".to_string());
        }
        if self.block_size < 2 || self.block_size > 16 {
            return Err(format!(
                "ErgoDsparkConfig block_size {} must be in 2..=16",
                self.block_size
            ));
        }
        if self.target_layer_ids.len() != self.num_hidden_layers {
            return Err(format!(
                "target_layer_ids len {} != num_hidden_layers {}",
                self.target_layer_ids.len(),
                self.num_hidden_layers
            ));
        }
        for &tl in &self.target_layer_ids {
            if tl >= target_num_layers {
                return Err(format!(
                    "target_layer_id {tl} >= target_num_layers {target_num_layers}"
                ));
            }
        }
        if self.confidence_head_with_markov && self.markov_rank == 0 {
            return Err("markov_rank must be > 0 when confidence_head_with_markov is true".to_string());
        }
        if !self.confidence_head_alpha.is_finite() || self.confidence_head_alpha < 0.0 {
            return Err(format!(
                "invalid confidence_head_alpha {}",
                self.confidence_head_alpha
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn max_draft_tokens(&self) -> usize {
        self.block_size.saturating_sub(1)
    }
}

#[derive(Clone, Debug)]
pub struct MarkovConfidenceHead {
    pub vocab_size: usize,
    pub rank: usize,
    pub alpha: f32,
    pub w1: Vec<f32>,
    pub w2: Vec<f32>,
}

impl MarkovConfidenceHead {
    pub fn new(
        vocab_size: usize,
        rank: usize,
        alpha: f32,
        w1: Vec<f32>,
        w2: Vec<f32>,
    ) -> Result<Self, String> {
        if vocab_size == 0 || rank == 0 {
            return Err("MarkovConfidenceHead vocab_size and rank must be > 0".to_string());
        }
        if !alpha.is_finite() || alpha < 0.0 {
            return Err(format!("invalid MarkovConfidenceHead alpha {alpha}"));
        }
        let expected = vocab_size
            .checked_mul(rank)
            .ok_or_else(|| "MarkovConfidenceHead size overflow".to_string())?;
        if w1.len() != expected || w2.len() != expected {
            return Err(format!(
                "MarkovConfidenceHead weight lens ({}, {}) != expected {expected}",
                w1.len(),
                w2.len()
            ));
        }
        Ok(Self {
            vocab_size,
            rank,
            alpha,
            w1,
            w2,
        })
    }

    pub fn apply_markov_bias(
        &self,
        prev_token: usize,
        base_logits: &[f32],
        out_logits: &mut [f32],
    ) -> Result<(usize, f32), String> {
        if prev_token >= self.vocab_size {
            return Err(format!(
                "prev_token {prev_token} >= vocab_size {}",
                self.vocab_size
            ));
        }
        if base_logits.len() != self.vocab_size || out_logits.len() != self.vocab_size {
            return Err(format!(
                "logit slice lengths ({}, {}) != vocab_size {}",
                base_logits.len(),
                out_logits.len(),
                self.vocab_size
            ));
        }
        let w1_row = &self.w1[prev_token * self.rank..(prev_token + 1) * self.rank];
        let alpha_f64 = self.alpha as f64;
        let mut best_id = 0usize;
        let mut best_val = f64::NEG_INFINITY;
        for v in 0..self.vocab_size {
            let w2_row = &self.w2[v * self.rank..(v + 1) * self.rank];
            let mut dot = 0.0f64;
            for r in 0..self.rank {
                dot += (w1_row[r] as f64) * (w2_row[r] as f64);
            }
            let val = (base_logits[v] as f64) + alpha_f64 * dot;
            out_logits[v] = val as f32;
            if val > best_val {
                best_val = val;
                best_id = v;
            }
        }
        let mut sum_exp = 0.0f64;
        for &l in out_logits.iter() {
            sum_exp += ((l as f64) - best_val).exp();
        }
        let conf = if sum_exp > 0.0 {
            (1.0f64 / sum_exp) as f32
        } else {
            0.0f32
        };
        Ok((best_id, conf))
    }

    pub fn draft_block_greedy(
        &self,
        block_base_logits: &[Vec<f32>],
        anchor_token: usize,
    ) -> Result<Vec<(usize, f32)>, String> {
        let mut prev = anchor_token;
        let mut scratch = vec![0.0f32; self.vocab_size];
        let mut out = Vec::with_capacity(block_base_logits.len());
        for base in block_base_logits {
            let (tok, conf) = self.apply_markov_bias(prev, base, &mut scratch)?;
            out.push((tok, conf));
            prev = tok;
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpecVerifyState {
    Idle,
    Pending {
        start_pos: usize,
        draft_len: usize,
    },
}

#[derive(Clone, Debug)]
pub struct ErgoDsparkSpecSession {
    block_size: usize,
    state: SpecVerifyState,
    pub total_proposed: u64,
    pub total_accepted: u64,
    pub total_rollbacks: u64,
}

impl ErgoDsparkSpecSession {
    pub fn new(block_size: usize) -> Result<Self, String> {
        if !(2..=16).contains(&block_size) {
            return Err(format!("invalid ErgoDsparkSpecSession block_size {block_size}"));
        }
        Ok(Self {
            block_size,
            state: SpecVerifyState::Idle,
            total_proposed: 0,
            total_accepted: 0,
            total_rollbacks: 0,
        })
    }

    #[inline]
    pub fn state(&self) -> &SpecVerifyState {
        &self.state
    }

    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn begin_verify(
        &mut self,
        kv: &mut PagedKvPool,
        seq: &mut SeqKvState,
        draft_tokens: &[i32],
    ) -> Result<Vec<(usize, usize)>, String> {
        if self.state != SpecVerifyState::Idle {
            return Err("begin_verify called while previous spec verify is pending".to_string());
        }
        let max_draft = self.block_size - 1;
        if draft_tokens.is_empty() || draft_tokens.len() > max_draft {
            return Err(format!(
                "draft_tokens len {} must be in 1..={max_draft}",
                draft_tokens.len()
            ));
        }
        let start_pos = seq.seq_len;
        let slots = kv.reserve_positions(seq, draft_tokens.len() + 1)?;
        self.state = SpecVerifyState::Pending {
            start_pos,
            draft_len: draft_tokens.len(),
        };
        self.total_proposed = self.total_proposed.saturating_add(draft_tokens.len() as u64);
        Ok(slots)
    }

    pub fn commit_or_rollback(
        &mut self,
        kv: &mut PagedKvPool,
        seq: &mut SeqKvState,
        accepted_drafts: usize,
    ) -> Result<usize, String> {
        let SpecVerifyState::Pending {
            start_pos,
            draft_len,
        } = self.state
        else {
            return Err("commit_or_rollback called in Idle state".to_string());
        };
        if accepted_drafts > draft_len {
            return Err(format!(
                "accepted_drafts {accepted_drafts} > pending draft_len {draft_len}"
            ));
        }
        let committed_seq_len = start_pos + accepted_drafts + 1;
        if accepted_drafts < draft_len {
            kv.rollback_seq(seq, committed_seq_len);
            self.total_rollbacks = self.total_rollbacks.saturating_add(1);
        }
        self.total_accepted = self.total_accepted.saturating_add(accepted_drafts as u64);
        self.state = SpecVerifyState::Idle;
        Ok(committed_seq_len)
    }
}
