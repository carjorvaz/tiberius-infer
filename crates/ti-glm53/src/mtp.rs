use ti_kv::{PagedKvPool, SeqKvState};
use ti_moe::suffix::{SuffixDraftConfig, SuffixDraftPlan, SuffixDrafter};

use crate::kda::{KdaModelSnapshot, KdaModelState};
use crate::mla_dsa::DsaMlaLayerWeights;
use crate::moe::Glm53MoeLayer;
use crate::quants::rmsnorm_f32;
use crate::repack_r4::R4Matrix;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Glm53MtpState {
    Idle,
    Pending {
        start_pos: usize,
        draft_len: usize,
    },
}

#[derive(Clone, Debug)]
pub struct Glm53MtpWeights {
    pub block_id: usize,
    pub eh_proj: R4Matrix,
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    pub embed_tokens: Option<Vec<f32>>,
    pub shared_head_norm: Option<Vec<f32>>,
    pub shared_head_head: Option<R4Matrix>,
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub attn: DsaMlaLayerWeights,
    pub moe: Glm53MoeLayer,
}

pub fn eval_mtp_eh_proj(
    tok_embd: &[f32],
    h_prev: &[f32],
    enorm: &[f32],
    hnorm: &[f32],
    eh_proj: &R4Matrix,
    rms_eps: f32,
    out: &mut [f32],
) -> Result<(), String> {
    let n = tok_embd.len();
    if h_prev.len() != n
        || enorm.len() != n
        || hnorm.len() != n
        || out.len() != n
        || eh_proj.rows != n
        || eh_proj.cols != 2 * n
    {
        return Err("eval_mtp_eh_proj dimension mismatch".to_string());
    }
    let mut cat = vec![0.0f32; 2 * n];
    rmsnorm_f32(tok_embd, enorm, rms_eps, &mut cat[..n]);
    rmsnorm_f32(h_prev, hnorm, rms_eps, &mut cat[n..]);
    eh_proj.matvec(&cat, out);
    Ok(())
}

pub struct Glm53MtpSession {
    state: Glm53MtpState,
    max_draft: usize,
    proposals: u64,
    accepted_tokens: u64,
    rejected_tokens: u64,
    rollbacks: u64,
    suffix_fallback: Option<SuffixDrafter>,
}

impl Glm53MtpSession {
    pub fn new(
        max_draft: usize,
        enable_suffix_fallback: bool,
        suffix_cfg: SuffixDraftConfig,
    ) -> Result<Self, String> {
        if max_draft == 0 || max_draft > 16 {
            return Err(format!("Glm53MtpSession max_draft {max_draft} out of range 1..=16"));
        }
        Ok(Self {
            state: Glm53MtpState::Idle,
            max_draft,
            proposals: 0,
            accepted_tokens: 0,
            rejected_tokens: 0,
            rollbacks: 0,
            suffix_fallback: if enable_suffix_fallback {
                Some(SuffixDrafter::new(suffix_cfg))
            } else {
                None
            },
        })
    }

    #[inline]
    pub fn state(&self) -> Glm53MtpState {
        self.state
    }

    #[inline]
    pub fn max_draft(&self) -> usize {
        self.max_draft
    }

    #[inline]
    pub fn proposals(&self) -> u64 {
        self.proposals
    }

    #[inline]
    pub fn accepted_tokens(&self) -> u64 {
        self.accepted_tokens
    }

    #[inline]
    pub fn rejected_tokens(&self) -> u64 {
        self.rejected_tokens
    }

    #[inline]
    pub fn rollbacks(&self) -> u64 {
        self.rollbacks
    }

    pub fn begin_sequence(&mut self) {
        if let Some(s) = &mut self.suffix_fallback {
            s.begin_sequence();
        }
    }

    pub fn push_context_token(&mut self, tok: i32) {
        if let Some(s) = &mut self.suffix_fallback {
            s.push_token(tok);
        }
    }

    pub fn draft_suffix_fallback(
        &mut self,
        context_tail: &[i32],
        anchor_tok: i32,
        temperature: f32,
        top_k: usize,
    ) -> SuffixDraftPlan {
        match &mut self.suffix_fallback {
            Some(s) => s.draft(context_tail, anchor_tok, self.max_draft, temperature, top_k),
            None => SuffixDraftPlan::default(),
        }
    }

    pub fn record_suffix_outcome(
        &mut self,
        proposed_p_hats: &[f32],
        accepted: usize,
        verify_ms: Option<f32>,
    ) {
        if let Some(s) = &mut self.suffix_fallback {
            s.record_verification_outcome(proposed_p_hats, accepted, verify_ms);
        }
    }

    pub fn propose(
        &mut self,
        kv_pool: &mut PagedKvPool,
        seq: &mut SeqKvState,
        kda_state: Option<&KdaModelState>,
        draft_len: usize,
    ) -> Result<Option<KdaModelSnapshot>, String> {
        if self.state != Glm53MtpState::Idle {
            return Err(format!(
                "Glm53MtpSession::propose requires Idle state, got {:?}",
                self.state
            ));
        }
        if draft_len == 0 || draft_len > self.max_draft {
            return Err(format!(
                "Glm53MtpSession::propose draft_len {draft_len} out of range 1..={}",
                self.max_draft
            ));
        }
        let start_pos = seq.seq_len;
        let _ = kv_pool.reserve_positions(seq, draft_len)?;
        let kda_snap = kda_state.map(KdaModelState::snapshot);
        self.state = Glm53MtpState::Pending {
            start_pos,
            draft_len,
        };
        self.proposals += 1;
        Ok(kda_snap)
    }

    pub fn commit_or_rollback(
        &mut self,
        kv_pool: &mut PagedKvPool,
        seq: &mut SeqKvState,
        kda_state: Option<&mut KdaModelState>,
        kda_snap: Option<&KdaModelSnapshot>,
        accepted: usize,
    ) -> Result<usize, String> {
        let Glm53MtpState::Pending {
            start_pos,
            draft_len,
        } = self.state
        else {
            return Err("Glm53MtpSession::commit_or_rollback called in Idle state".to_string());
        };
        if accepted > draft_len {
            return Err(format!(
                "accepted {accepted} exceeds pending draft_len {draft_len}"
            ));
        }
        let rejected = draft_len - accepted;
        let target_len = start_pos + accepted;
        if rejected > 0 {
            kv_pool.rollback_seq(seq, target_len);
            if accepted == 0 {
                if let (Some(st), Some(snap)) = (kda_state, kda_snap) {
                    st.restore(snap)?;
                }
            }
            self.rollbacks += 1;
        }
        self.accepted_tokens += accepted as u64;
        self.rejected_tokens += rejected as u64;
        self.state = Glm53MtpState::Idle;
        Ok(target_len)
    }

    pub fn reset(&mut self) {
        self.state = Glm53MtpState::Idle;
        if let Some(s) = &mut self.suffix_fallback {
            s.clear_session();
        }
    }

    pub fn verify_invariants(&self) -> Result<(), String> {
        if self.max_draft == 0 || self.max_draft > 16 {
            return Err("invalid max_draft".to_string());
        }
        if self.accepted_tokens + self.rejected_tokens > self.proposals * (self.max_draft as u64) {
            return Err("MTP accounting exceeds proposals * max_draft".to_string());
        }
        if self.rollbacks > self.proposals {
            return Err("MTP rollbacks exceed proposals".to_string());
        }
        if let Glm53MtpState::Pending { draft_len, .. } = self.state {
            if draft_len == 0 || draft_len > self.max_draft {
                return Err("invalid pending draft_len".to_string());
            }
        }
        Ok(())
    }
}
