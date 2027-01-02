use std::collections::{BTreeSet, VecDeque};

use ti_format::gguf::GgmlType;
use ti_kv::{KvDtype, PagedKvPool, SeqKvState};
use ti_moe::dax_throttle::{
    DaxCachePriorConfig, DaxThrottleConfig, DaxThrottleMode, OPTANE_HARD_TEMP_CAP_C,
};
use ti_moe::suffix::SuffixDraftConfig;
use ti_moe::vcache_policy::{
    compute_global_slot_allocation, compute_global_slot_allocation_weighted, PromoteCmd,
    VcacheMode, VcachePolicy, VcachePolicyConfig, DEFAULT_MIN_SLOTS_PER_LAYER,
};
use ti_nemochonk::config::{
    elastic_kv_init_vram_bytes, elastic_kv_should_enable, elastic_kv_target_chunks,
    is_never_quantized_trunk_tensor, is_sensitive_head_or_latent_tensor,
    parse_nemochonk_shortlist_text, plan_nemochonk_memory_budget, q4_k_quantized_bytes,
    q8_0_quantized_bytes, target_trunk_tensor_dtype, ExpertGatingFunc,
    NemoChonkBlockControlTensors, NemoChonkBudgetInput, NemoChonkCachePriorMode, NemoChonkConfig,
    NemoChonkFfnTensors, NemoChonkKvQuant, NemoChonkLayerTensors, NemoChonkMixerTensors,
    NemoChonkRuntimeConfig, NemoChonkTensorMap, NemoChonkTensorSpec, NemoChonkTierTopology,
    NemoChonkTrunkQuant, NemoChonkWideResFfnTensors, RouterBiasSpace, NC_KV_VMM_INIT_TOKENS,
    NEMOCHONK_CUDA_SLAB_BYTES, NEMOCHONK_DEFAULT_CUDA_OVERHEAD_MIB, NEMOCHONK_DEFAULT_LN_EPS,
    NEMOCHONK_DEFAULT_RMS_EPS, NEMOCHONK_DEFAULT_ROPE_FREQ_BASE, NEMOCHONK_DEFAULT_ROUTED_SCALE,
    NEMOCHONK_FLASH_DECAY_MIN, NEMOCHONK_FLASH_OPTANE_MAX_MB_S, NEMOCHONK_MTP_MAX_DEPTH,
    NEMOCHONK_RELU2_TANH_CLAMP, NEMOCHONK_ROUTER_NORM_EPS, NEMOCHONK_SYS_RAM_HARD_CAP_MIB,
    NEMOCHONK_VRAM_HARD_CAP_MIB, NEMOCHONK_ZONE_A_CAP_MIB,
};
use ti_nemochonk::cpu_moe::{
    plan_miss_coexec, plan_miss_coexec_with_config, route_nemochonk_topk,
    split_miss_experts_by_multiplicity, BatchExpertRoute, CpuMoeBatchScratch, CpuMoePrecision,
    CpuMoeScratch, MissCoexecConfig, MissCoexecDecision, NemochonkCpuMoeDispatcher,
    NemochonkExpertProfiler,
};
use ti_nemochonk::forward_cpu::{
    gdp_step_cpu, mqa_dsa_step_cpu, wide_residual_read, wide_residual_write, GdpCpuWeights,
    MqaDsaCpuWeights, RawWeightMatrix,
};
use ti_nemochonk::mtp::{
    verify_greedy_draft, verify_stochastic_draft, AdaptiveMtpConfig, AdaptiveMtpMode,
    NemoChonkAdaptiveMtpGate, NemoChonkMtpController, NemoChonkMtpState,
};
use ti_nemochonk::quants::{
    relu2_tanh_clamp_f32, relu2_tanh_clamp_inplace, rmsnorm_f32, BLOCK_MXFP4_BYTES, QK_MXFP4,
};
use ti_nemochonk::repack_r4::{
    col_major_mxfp4_bytes, default_dax_throttle_config, r4_matrix_bytes, ColdDaxLayerInit,
    ColMajorMxfp4WDown, NemochonkCpuArena, OptaneDaxDirectStore, OPTANE_DAX_MAX_READ_MB_PER_S,
};
use ti_nemochonk::runtime::gpu_exec::{
    dsa_scores_scratch_bytes, dsa_scores_tile_m, DECODE_BATCH_MAX, DSA_SCORE_SCRATCH_TARGET_BYTES,
    PREFILL_CHUNK_MAX,
};
use ti_nemochonk::runtime::span_prefill::{
    max_borrowable_span_tokens, max_borrowable_span_tokens_with_w_f16,
    partition_span_misses_for_borrowed_owners, select_span_borrow_candidates,
    select_span_vram_borrow_plan, SpanActSlabLayout, SpanPrefillConfig, VcacheBorrowState,
    DEFAULT_SPAN_BORROW_SLOTS, MAX_SINGLE_PASS_SPAN_TOKENS, SPAN_ACT_SLAB_ALIGN,
};
use ti_nemochonk::runtime::{
    build_nemochonk_layer_weights, parse_mtp_vram_weight_env, resolve_vcache_min_floor_slots,
    MAX_MTP_VRAM_WEIGHT,
};
use ti_nemochonk::state::{
    CheckpointPhase, GdpLayerState, MqaDsaLayerCache, NemoChonkState, StateCheckpoint,
    StateSpecMode,
};
use ti_nemochonk::vcache::{
    rank_nemochonk_experts_by_profile, rank_nemochonk_experts_by_profile_weighted,
    NemoChonkExpertTier, NemoChonkVcache,
};

use crate::bmc_dst::BmcStats;
use crate::diff_nemochonk::{
    oracle_matvec_mxfp4_f64, oracle_relu2_tanh_clamp_f64, oracle_route_from_logits, rel_l2_f64,
};
use crate::harness::{check_invariant, SimConfig, SimFailure, SimReport};

pub const SUITE: &str = "bmc_nemochonk";

const MTP_BMC_D: usize = 4;
const MTP_BMC_S: usize = 3;
const MTP_BMC_H: usize = 1;
const MTP_BMC_DK: usize = 4;
const MTP_BMC_DV: usize = 2;
const MTP_BMC_R: usize = 3;
const MTP_BMC_CONV: usize = 4;
const MTP_BMC_N_HEAD: usize = 2;
const MTP_BMC_HD: usize = 4;
const MTP_BMC_IDX_H: usize = 1;
const MTP_BMC_IDX_DIM: usize = 2;
const MTP_BMC_IDX_TOPK: usize = 3;
const MTP_BMC_MAX_DEPTH: usize = 4;
const MTP_BMC_MAX_STATES: usize = 140;

struct MiniBmcProdModel {
    cfg: NemoChonkConfig,
    embs: [[f32; MTP_BMC_D]; 2],
    gdp: GdpCpuWeights,
    mqa: MqaDsaCpuWeights,
    mtp_mqa: MqaDsaCpuWeights,
    hc_read: [f32; MTP_BMC_S],
    hc_write: [f32; MTP_BMC_S],
    hc_mix: [f32; MTP_BMC_S * MTP_BMC_S],
    norm: [f32; MTP_BMC_D],
    eh_proj: RawWeightMatrix,
}

fn det_weights_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        let u = ((v >> 11) as f64) / ((1u64 << 53) as f64);
        out.push(((u * 2.0 - 1.0) as f32) * scale);
    }
    out
}

fn make_f32_raw_matrix(rows: usize, cols: usize, seed: u64, scale: f32) -> Result<RawWeightMatrix, String> {
    let vals = det_weights_f32(rows * cols, seed, scale);
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    RawWeightMatrix::from_bytes(GgmlType::F32, rows, cols, bytes)
}

fn make_mini_bmc_model() -> Result<MiniBmcProdModel, String> {
    let cfg = NemoChonkConfig {
        n_layer: 2,
        n_layer_nextn: 1,
        n_embd: MTP_BMC_D,
        vocab_size: 2,
        context_length: 16,
        n_head: MTP_BMC_N_HEAD,
        n_head_kv_per_layer: vec![0, 1, 1],
        head_dim: MTP_BMC_HD,
        value_head_dim: MTP_BMC_HD,
        rope_freq_base: NEMOCHONK_DEFAULT_ROPE_FREQ_BASE,
        rms_eps: NEMOCHONK_DEFAULT_RMS_EPS,
        ln_eps: NEMOCHONK_DEFAULT_LN_EPS,
        indexer_n_head: MTP_BMC_IDX_H,
        indexer_head_dim: MTP_BMC_IDX_DIM,
        indexer_top_k: MTP_BMC_IDX_TOPK,
        ssm_conv_kernel: MTP_BMC_CONV,
        ssm_group_count: MTP_BMC_H,
        ssm_state_size: MTP_BMC_DK,
        ssm_time_step_rank: MTP_BMC_H,
        ssm_inner_size: MTP_BMC_H * MTP_BMC_DV,
        ssm_num_householder: MTP_BMC_R,
        ssm_decay_min: NEMOCHONK_FLASH_DECAY_MIN,
        wide_stream_count: MTP_BMC_S,
        feed_forward_length: vec![0, 0, 0],
        expert_feed_forward_length: vec![0, 0, 4],
        n_expert: 2,
        n_expert_used: 1,
        n_expert_shared: 1,
        moe_latent_size: 4,
        routed_scaling_factor: NEMOCHONK_DEFAULT_ROUTED_SCALE,
        norm_topk_prob: true,
        expert_gating_func: ExpertGatingFunc::Sigmoid,
        router_bias_space: RouterBiasSpace::Score,
        mtp_has_shortcut: true,
        relu2_tanh_clamp: NEMOCHONK_RELU2_TANH_CLAMP,
        tokenizer_pre: "tekken-num3".to_string(),
        bos_token_id: 1,
        eos_token_id: 2,
        unk_token_id: 0,
        pad_token_id: 11,
    };
    cfg.validate()?;

    let q_dim = MTP_BMC_H * MTP_BMC_DK;
    let k_dim = MTP_BMC_R * MTP_BMC_H * MTP_BMC_DK;
    let v_dim = MTP_BMC_R * MTP_BMC_H * MTP_BMC_DV;
    let ch = q_dim + k_dim + v_dim;

    let gdp = GdpCpuWeights {
        attn_q: make_f32_raw_matrix(q_dim, MTP_BMC_D, 0x101, 0.35)?,
        attn_k: make_f32_raw_matrix(k_dim, MTP_BMC_D, 0x102, 0.35)?,
        attn_v: make_f32_raw_matrix(v_dim, MTP_BMC_D, 0x103, 0.35)?,
        attn_gate: make_f32_raw_matrix(MTP_BMC_H * MTP_BMC_DV, MTP_BMC_D, 0x104, 0.35)?,
        attn_output: make_f32_raw_matrix(MTP_BMC_D, MTP_BMC_H * MTP_BMC_DV, 0x105, 0.35)?,
        ssm_conv1d: det_weights_f32(ch * MTP_BMC_CONV, 0x106, 0.25),
        ssm_alpha: make_f32_raw_matrix(MTP_BMC_H, MTP_BMC_D, 0x107, 0.30)?,
        ssm_beta: make_f32_raw_matrix(MTP_BMC_R * MTP_BMC_H, MTP_BMC_D, 0x108, 0.30)?,
        ssm_a: vec![-0.75],
        ssm_dt_bias: vec![0.15],
        ssm_norm: vec![1.05, 0.95],
    };

    let make_mqa = |salt: u64| -> Result<MqaDsaCpuWeights, String> {
        Ok(MqaDsaCpuWeights {
            attn_q: make_f32_raw_matrix(MTP_BMC_N_HEAD * MTP_BMC_HD, MTP_BMC_D, salt + 1, 0.30)?,
            attn_k: make_f32_raw_matrix(MTP_BMC_HD, MTP_BMC_D, salt + 2, 0.30)?,
            attn_v: make_f32_raw_matrix(MTP_BMC_HD, MTP_BMC_D, salt + 3, 0.30)?,
            attn_output: make_f32_raw_matrix(MTP_BMC_D, MTP_BMC_N_HEAD * MTP_BMC_HD, salt + 4, 0.25)?,
            idx_q_norm_w: vec![1.0; MTP_BMC_D],
            idx_q_norm_b: vec![0.05; MTP_BMC_D],
            idx_k_norm_w: vec![1.0; MTP_BMC_IDX_DIM],
            idx_k_norm_b: vec![-0.05; MTP_BMC_IDX_DIM],
            idx_attn_q_b: make_f32_raw_matrix(
                MTP_BMC_IDX_H * MTP_BMC_IDX_DIM,
                MTP_BMC_D,
                salt + 5,
                0.35,
            )?,
            idx_attn_k: make_f32_raw_matrix(MTP_BMC_IDX_DIM, MTP_BMC_D, salt + 6, 0.35)?,
            idx_proj: make_f32_raw_matrix(MTP_BMC_IDX_H, MTP_BMC_D, salt + 7, 0.40)?,
        })
    };

    Ok(MiniBmcProdModel {
        cfg,
        embs: [[0.5, -0.3, 0.4, -0.2], [-0.4, 0.6, -0.25, 0.35]],
        gdp,
        mqa: make_mqa(0x200)?,
        mtp_mqa: make_mqa(0x300)?,
        hc_read: [0.4, 0.35, 0.25],
        hc_write: [0.8, 0.9, 0.7],
        hc_mix: [0.98, 0.0, 0.0, 0.0, 0.97, 0.0, 0.0, 0.0, 0.99],
        norm: [1.02, 0.98, 1.05, 0.95],
        eh_proj: make_f32_raw_matrix(MTP_BMC_D, 2 * MTP_BMC_D, 0x401, 0.28)?,
    })
}

struct MiniSpecWorld {
    kv: PagedKvPool,
    seq: SeqKvState,
    ctrl: NemoChonkMtpController,
    state: NemoChonkState,
    active_cp: Option<StateCheckpoint>,
    last_h: [f32; MTP_BMC_D],
    committed: Vec<u8>,
}

impl MiniSpecWorld {
    fn new(model: &MiniBmcProdModel) -> Result<Self, String> {
        let mut kv = PagedKvPool::new(vec![false], 16, KvDtype::Fp16, 2, 1);
        let (seq, _) = kv.allocate_seq(&[])?;
        let ctrl =
            NemoChonkMtpController::new(NEMOCHONK_MTP_MAX_DEPTH, false, SuffixDraftConfig::default())?;
        let state = NemoChonkState::new(&model.cfg, 16)?;
        Ok(Self {
            kv,
            seq,
            ctrl,
            state,
            active_cp: None,
            last_h: [0.0; MTP_BMC_D],
            committed: Vec::new(),
        })
    }

    fn reset_in_place(&mut self) -> Result<(), String> {
        let mut kv = PagedKvPool::new(vec![false], 16, KvDtype::Fp16, 2, 1);
        let (seq, _) = kv.allocate_seq(&[])?;
        let ctrl =
            NemoChonkMtpController::new(NEMOCHONK_MTP_MAX_DEPTH, false, SuffixDraftConfig::default())?;
        self.kv = kv;
        self.seq = seq;
        self.ctrl = ctrl;
        self.state.reset();
        self.active_cp = None;
        self.last_h = [0.0; MTP_BMC_D];
        self.committed.clear();
        Ok(())
    }

    fn step_trunk_only(&mut self, model: &MiniBmcProdModel, tok: u8) -> Result<[f32; MTP_BMC_D], String> {
        self.state.init_wide_streams_from_embed(&model.embs[tok as usize])?;
        let mut tmp = [0.0f32; MTP_BMC_D];
        let mut cur = [0.0f32; MTP_BMC_D];
        let mut out = [0.0f32; MTP_BMC_D];

        wide_residual_read(
            &self.state.wide_streams,
            MTP_BMC_S,
            MTP_BMC_D,
            &model.hc_read,
            &model.norm,
            model.cfg.rms_eps,
            &mut tmp,
            &mut cur,
        )?;
        let gdp_st = self
            .state
            .gdp_state_for_layer_mut(0)
            .ok_or_else(|| "missing GDP state 0".to_string())?;
        gdp_step_cpu(&model.cfg, &model.gdp, gdp_st, &cur, &mut out)?;
        wide_residual_write(
            &mut self.state.wide_streams,
            &mut self.state.wide_streams_scratch,
            MTP_BMC_S,
            MTP_BMC_D,
            &model.hc_mix,
            &model.hc_write,
            &out,
        )?;

        wide_residual_read(
            &self.state.wide_streams,
            MTP_BMC_S,
            MTP_BMC_D,
            &model.hc_read,
            &model.norm,
            model.cfg.rms_eps,
            &mut tmp,
            &mut cur,
        )?;
        let mqa_cache = self
            .state
            .mqa_cache_for_layer_mut(1)
            .ok_or_else(|| "missing MQA cache 1".to_string())?;
        mqa_dsa_step_cpu(&model.cfg, &model.mqa, mqa_cache, &cur, &mut out)?;
        wide_residual_write(
            &mut self.state.wide_streams,
            &mut self.state.wide_streams_scratch,
            MTP_BMC_S,
            MTP_BMC_D,
            &model.hc_mix,
            &model.hc_write,
            &out,
        )?;

        let mut h = [0.0f32; MTP_BMC_D];
        wide_residual_read(
            &self.state.wide_streams,
            MTP_BMC_S,
            MTP_BMC_D,
            &model.hc_read,
            &model.norm,
            model.cfg.rms_eps,
            &mut tmp,
            &mut h,
        )?;
        self.state.seq_len += 1;
        Ok(h)
    }

    fn step_mtp_only(
        &mut self,
        model: &MiniBmcProdModel,
        tok: u8,
        h_prev: &[f32; MTP_BMC_D],
    ) -> Result<[f32; MTP_BMC_D], String> {
        let mut eh = [0.0f32; 2 * MTP_BMC_D];
        rmsnorm_f32(
            &model.embs[tok as usize],
            &model.norm,
            model.cfg.rms_eps,
            &mut eh[0..MTP_BMC_D],
        )?;
        rmsnorm_f32(h_prev, &model.norm, model.cfg.rms_eps, &mut eh[MTP_BMC_D..])?;
        let mut x = [0.0f32; MTP_BMC_D];
        model.eh_proj.matvec(&eh, &mut x)?;
        let mut cur = [0.0f32; MTP_BMC_D];
        rmsnorm_f32(&x, &model.norm, model.cfg.rms_eps, &mut cur)?;
        let mut out = [0.0f32; MTP_BMC_D];
        let mtp_cache = self
            .state
            .mtp_cache
            .as_mut()
            .ok_or_else(|| "missing MTP cache".to_string())?;
        mqa_dsa_step_cpu(&model.cfg, &model.mtp_mqa, mtp_cache, &cur, &mut out)?;
        self.state.mtp_seq_len = mtp_cache.seq_len;
        let mut res = [0.0f32; MTP_BMC_D];
        for i in 0..MTP_BMC_D {
            res[i] = x[i] + out[i];
        }
        let mut h_out = [0.0f32; MTP_BMC_D];
        rmsnorm_f32(&res, &model.norm, model.cfg.rms_eps, &mut h_out)?;
        Ok(h_out)
    }

    fn step_committed_body(&mut self, model: &MiniBmcProdModel, tok: u8) -> Result<(), String> {
        let prev_h = self.last_h;
        if !self.committed.is_empty() {
            let _ = self.step_mtp_only(model, tok, &prev_h)?;
        }
        let h = self.step_trunk_only(model, tok)?;
        self.last_h = h;
        self.committed.push(tok);
        Ok(())
    }

    fn step_committed(&mut self, model: &MiniBmcProdModel, tok: u8) -> Result<(), String> {
        let _ = self.kv.reserve_positions(&mut self.seq, 1)?;
        self.step_committed_body(model, tok)
    }

    fn propose(&mut self, model: &MiniBmcProdModel, drafts: &[u8]) -> Result<(), String> {
        if self.committed.is_empty() {
            return Err("empty committed prefix".to_string());
        }
        let draft_i32: Vec<i32> = drafts.iter().map(|&t| t as i32).collect();
        self.ctrl
            .propose(&mut self.kv, &mut self.seq, self.state.mtp_seq_len, &draft_i32)?;
        let cp = self.state.begin_speculation()?;
        if self.state.begin_speculation().is_ok() {
            return Err("nested begin_speculation unexpectedly succeeded".to_string());
        }
        self.active_cp = Some(cp);
        let mut h_cur = self.last_h;
        for &dtok in drafts {
            h_cur = self.step_mtp_only(model, dtok, &h_cur)?;
            let _ = self.step_trunk_only(model, dtok)?;
        }
        let _ = self.step_trunk_only(model, drafts[drafts.len() - 1])?;
        Ok(())
    }

    fn commit_greedy(
        &mut self,
        model: &MiniBmcProdModel,
        target_accept: usize,
        bonus_tok: u8,
    ) -> Result<(usize, usize, usize), String> {
        let (draft_len, draft_tokens) = match self.ctrl.state() {
            NemoChonkMtpState::Pending {
                draft_len,
                draft_tokens,
                ..
            } => (draft_len, draft_tokens),
            NemoChonkMtpState::Idle => {
                let _ = self
                    .ctrl
                    .verify_and_commit_greedy(&mut self.kv, &mut self.seq, &[0, 1])?;
                return Err("expected idle reject".to_string());
            }
        };
        if target_accept > draft_len {
            return Err("target_accept > draft_len".to_string());
        }
        let mut target = vec![0i32; draft_len + 1];
        for i in 0..draft_len {
            if i < target_accept {
                target[i] = draft_tokens[i];
            } else if i == target_accept {
                target[i] = (draft_tokens[i] ^ 1) & 1;
            } else {
                target[i] = 0;
            }
        }
        target[draft_len] = (bonus_tok & 1) as i32;

        let outcome =
            self.ctrl
                .verify_and_commit_greedy(&mut self.kv, &mut self.seq, &target)?;
        let mut cp = self
            .active_cp
            .take()
            .ok_or_else(|| "missing active StateCheckpoint".to_string())?;
        self.state.rollback_speculation(&mut cp)?;
        if cp.phase != CheckpointPhase::RolledBack || self.state.spec_mode != StateSpecMode::Normal {
            return Err("rollback_speculation failed to restore Normal typestate".to_string());
        }
        for &tok_i32 in outcome.emitted() {
            self.step_committed_body(model, (tok_i32 & 1) as u8)?;
        }
        Ok((
            outcome.accepted_draft_count,
            outcome.new_trunk_pos,
            outcome.new_mtp_pos,
        ))
    }

    fn abort_pending(&mut self) -> Result<usize, String> {
        let start = self.ctrl.abort_pending(&mut self.kv, &mut self.seq)?;
        let mut cp = self
            .active_cp
            .take()
            .ok_or_else(|| "missing active StateCheckpoint on abort".to_string())?;
        self.state.rollback_speculation(&mut cp)?;
        if cp.phase != CheckpointPhase::RolledBack || self.state.spec_mode != StateSpecMode::Normal {
            return Err("abort rollback_speculation failed to restore Normal typestate".to_string());
        }
        Ok(start)
    }

    fn replay_from_trace(model: &MiniBmcProdModel, trace: &[MtpAction]) -> Result<Self, String> {
        let mut w = Self::new(model)?;
        for &act in trace {
            match act {
                MtpAction::Step(tok) => {
                    let _ = w.step_committed(model, tok);
                }
                MtpAction::Propose(k, dtok) => {
                    let drafts = vec![dtok; k];
                    let _ = w.propose(model, &drafts);
                }
                MtpAction::Commit(acc, bonus) => {
                    let _ = w.commit_greedy(model, acc, bonus);
                }
                MtpAction::Abort => {
                    let _ = w.abort_pending();
                }
                MtpAction::Reset => {
                    w.reset_in_place()?;
                }
            }
        }
        Ok(w)
    }

    fn key(&self) -> (usize, usize, u8, Vec<u8>) {
        let p = match self.ctrl.state() {
            NemoChonkMtpState::Idle => 0u8,
            NemoChonkMtpState::Pending {
                draft_len,
                draft_tokens,
                ..
            } => 1 + ((draft_len as u8) << 1) + ((draft_tokens[0] & 1) as u8),
        };
        (
            self.state.seq_len,
            self.state.mtp_seq_len,
            p,
            self.committed.clone(),
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MtpAction {
    Step(u8),
    Propose(usize, u8),
    Commit(usize, u8),
    Abort,
    Reset,
}

const MTP_BMC_ACTIONS: &[MtpAction] = &[
    MtpAction::Step(0),
    MtpAction::Step(1),
    MtpAction::Propose(1, 0),
    MtpAction::Propose(2, 1),
    MtpAction::Propose(3, 0),
    MtpAction::Commit(0, 1),
    MtpAction::Commit(1, 0),
    MtpAction::Commit(2, 1),
    MtpAction::Commit(3, 0),
    MtpAction::Abort,
    MtpAction::Reset,
];

fn bit_exact_f32_slice(a: &[f32], b: &[f32]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    #[cfg(not(miri))]
    {
        a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits())
    }
    #[cfg(miri)]
    {
        a.iter().zip(b.iter()).all(|(&x, &y)| {
            x.is_finite()
                && y.is_finite()
                && (x - y).abs() <= 1e-5 * (1.0 + x.abs().max(y.abs()))
        })
    }
}

fn bit_exact_gdp_state(a: &GdpLayerState, b: &GdpLayerState) -> bool {
    bit_exact_f32_slice(&a.conv_state, &b.conv_state) && bit_exact_f32_slice(&a.s_mat, &b.s_mat)
}

fn bit_exact_mqa_cache(a: &MqaDsaLayerCache, b: &MqaDsaLayerCache) -> bool {
    let ks = a.k_stride();
    let vs = a.v_stride();
    let id = a.indexer_head_dim;
    a.seq_len == b.seq_len
        && bit_exact_f32_slice(&a.k_cache[..a.seq_len * ks], &b.k_cache[..b.seq_len * ks])
        && bit_exact_f32_slice(&a.v_cache[..a.seq_len * vs], &b.v_cache[..b.seq_len * vs])
        && bit_exact_f32_slice(
            &a.idx_k_cache[..a.seq_len * id],
            &b.idx_k_cache[..b.seq_len * id],
        )
}

fn verify_state_checkpoint_guards(model: &MiniBmcProdModel, step: &mut u64) -> Result<u64, SimFailure> {
    let scenario = "bmc_nemochonk_state_checkpoint_guards";
    let mut w = MiniSpecWorld::new(model)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, *step, "MiniSpecWorld::new", e))?;
    w.step_committed(model, 0)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, *step, "step 0", e))?;
    w.step_committed(model, 1)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, *step, "step 1", e))?;

    let mut dummy_cp = w.state.snapshot();
    *step += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        *step,
        w.state.commit_speculation(&mut dummy_cp).is_err()
            && w.state.rollback_speculation(&mut dummy_cp).is_err(),
        "NemoChonkState rejects commit_speculation and rollback_speculation while Normal",
        || format!("mode={:?}", w.state.spec_mode),
    )?;

    let mut cp = w
        .state
        .begin_speculation()
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, *step, "begin_speculation", e))?;
    let mut wrong_cp = cp.clone();
    wrong_cp.id = cp.id.wrapping_add(99);
    let _ = w
        .step_trunk_only(model, 0)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, *step, "spec trunk", e))?;
    let _ = w
        .step_mtp_only(model, 1, &w.last_h.clone())
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, *step, "spec mtp", e))?;

    *step += 1;
    let bad_commit = w.state.commit_speculation(&mut wrong_cp).is_err();
    let bad_rb = w.state.rollback_speculation(&mut wrong_cp).is_err();
    let good_commit = w.state.commit_speculation(&mut cp).is_ok();
    let double_commit = w.state.commit_speculation(&mut cp).is_err();
    let fwd_rb_trunk = w
        .state
        .rollback_to(&StateCheckpoint {
            seq_len: w.state.seq_len + 1,
            ..cp.clone()
        })
        .is_err();
    let fwd_rb_mtp = w.state.rollback_mtp_only(w.state.mtp_seq_len + 1).is_err();

    let mtp_h_before = w
        .step_mtp_only(model, 0, &w.last_h.clone())
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, *step, "mtp before rb", e))?;
    let mtp_target = w.state.mtp_seq_len - 1;
    w.state
        .rollback_mtp_only(mtp_target)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, *step, "rollback_mtp_only", e))?;
    let mtp_h_after = w
        .step_mtp_only(model, 0, &w.last_h.clone())
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, *step, "mtp after rb", e))?;

    check_invariant(
        SUITE,
        scenario,
        0,
        *step,
        bad_commit
            && bad_rb
            && good_commit
            && double_commit
            && cp.phase == CheckpointPhase::Committed
            && w.state.spec_mode == StateSpecMode::Normal
            && fwd_rb_trunk
            && fwd_rb_mtp
            && bit_exact_f32_slice(&mtp_h_before, &mtp_h_after),
        "NemoChonkState enforces checkpoint ID/phase typestate, rejects forward rollback, and replays rollback_mtp_only bit-exact",
        || {
            format!(
                "bad_c={bad_commit} bad_rb={bad_rb} good_c={good_commit} dbl={double_commit} fwd_t={fwd_rb_trunk} fwd_m={fwd_rb_mtp}"
            )
        },
    )?;

    Ok(2)
}

fn run_bmc_mtp3_rollback() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_nemochonk_mtp3_rollback";
    let model = make_mini_bmc_model()
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 0, "make_mini_bmc_model", e))?;
    let mut stats = BmcStats::default();
    let mut visited: BTreeSet<(usize, usize, u8, Vec<u8>)> = BTreeSet::new();
    let mut queue: VecDeque<Vec<MtpAction>> = VecDeque::new();

    let init = MiniSpecWorld::new(&model)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 0, "MiniSpecWorld::new", e))?;
    visited.insert(init.key());
    queue.push_back(Vec::new());

    let mut saw_accept = [false; 4];
    let mut saw_invalid_propose = false;
    let mut saw_invalid_commit = false;
    let mut saw_abort = false;
    let mut saw_reset = false;
    let mut step = 0u64;

    while let Some(trace) = queue.pop_front() {
        stats.states_explored += 1;
        if trace.len() >= MTP_BMC_MAX_DEPTH {
            continue;
        }
        for &act in MTP_BMC_ACTIONS {
            step += 1;
            stats.transitions_checked += 1;
            let mut next = MiniSpecWorld::replay_from_trace(&model, &trace)
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "replay_from_trace", e))?;

            match act {
                MtpAction::Step(tok) => {
                    if next.ctrl.state() != NemoChonkMtpState::Idle || next.committed.len() >= 4 {
                        continue;
                    }
                    next.step_committed(&model, tok)
                        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "step_committed", e))?;
                }
                MtpAction::Propose(k, dtok) => {
                    let was_idle = next.ctrl.state() == NemoChonkMtpState::Idle;
                    let pre_seq = next.seq.seq_len;
                    let pre_mtp = next.state.mtp_seq_len;
                    let drafts = vec![dtok; k];
                    let res = next.propose(&model, &drafts);
                    if !was_idle || next.committed.is_empty() {
                        check_invariant(
                            SUITE,
                            scenario,
                            0,
                            step,
                            res.is_err()
                                && next.seq.seq_len == pre_seq
                                && next.state.seq_len == pre_seq
                                && next.state.mtp_seq_len == pre_mtp,
                            "NemoChonkMtpController + NemoChonkState reject propose while pending/empty without mutating KV or MTP cursor",
                            || format!("was_idle={was_idle} res={res:?}"),
                        )?;
                        saw_invalid_propose = true;
                        stats.checks_passed += 1;
                        continue;
                    }
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        step,
                        res.is_ok()
                            && matches!(next.state.spec_mode, StateSpecMode::Speculating { .. })
                            && next.seq.seq_len == pre_seq + k + 1
                            && next.state.seq_len == pre_seq + k + 1
                            && next.state.mqa_caches[0].seq_len == pre_seq + k + 1
                            && next.state.mtp_seq_len == pre_mtp + k
                            && next.state.mtp_cache.as_ref().map(|c| c.seq_len) == Some(pre_mtp + k),
                        "NemoChonkMtpController::propose + NemoChonkState::begin_speculation advance exact k+1 trunk slots and k MTP slots",
                        || {
                            format!(
                                "k={k} seq={}/{} state_seq={} mtp={}/{}",
                                next.seq.seq_len,
                                pre_seq + k + 1,
                                next.state.seq_len,
                                next.state.mtp_seq_len,
                                pre_mtp + k
                            )
                        },
                    )?;
                    stats.checks_passed += 1;
                }
                MtpAction::Commit(acc, bonus) => {
                    let pre_state = next.ctrl.state();
                    let res = next.commit_greedy(&model, acc, bonus);
                    match pre_state {
                        NemoChonkMtpState::Idle => {
                            check_invariant(
                                SUITE,
                                scenario,
                                0,
                                step,
                                res.is_err() && next.state.spec_mode == StateSpecMode::Normal,
                                "NemoChonkMtpController rejects commit while Idle",
                                || format!("acc={acc} res={res:?}"),
                            )?;
                            saw_invalid_commit = true;
                            stats.checks_passed += 1;
                            continue;
                        }
                        NemoChonkMtpState::Pending { draft_len, .. } => {
                            if acc > draft_len {
                                check_invariant(
                                    SUITE,
                                    scenario,
                                    0,
                                    step,
                                    res.is_err() && next.ctrl.state() == pre_state,
                                    "out-of-bounds target_accept leaves Pending intact",
                                    || format!("acc={acc} draft_len={draft_len}"),
                                )?;
                                stats.checks_passed += 1;
                                continue;
                            }
                            let (got_acc, new_trunk_pos, new_mtp_pos) = res.map_err(|e| {
                                SimFailure::new(SUITE, scenario, 0, step, "commit_greedy", e)
                            })?;
                            check_invariant(
                                SUITE,
                                scenario,
                                0,
                                step,
                                got_acc == acc
                                    && next.ctrl.state() == NemoChonkMtpState::Idle
                                    && next.state.spec_mode == StateSpecMode::Normal
                                    && next.seq.seq_len == new_trunk_pos
                                    && next.state.seq_len == new_trunk_pos
                                    && next.state.mqa_caches[0].seq_len == new_trunk_pos
                                    && next.state.mtp_seq_len == new_mtp_pos
                                    && next.state.mtp_cache.as_ref().map(|c| c.seq_len)
                                        == Some(new_mtp_pos),
                                "verify_and_commit_greedy + rollback_speculation align PagedKvPool, GDP, trunk KV, and MTP cursors exactly",
                                || {
                                    format!(
                                        "acc={got_acc}/{acc} trunk={}/{new_trunk_pos} mtp={}/{new_mtp_pos}",
                                        next.state.seq_len, next.state.mtp_seq_len
                                    )
                                },
                            )?;
                            saw_accept[acc] = true;
                            stats.checks_passed += 1;
                        }
                    }
                }
                MtpAction::Abort => {
                    let was_pending = next.ctrl.state() != NemoChonkMtpState::Idle;
                    let res = next.abort_pending();
                    if !was_pending {
                        check_invariant(
                            SUITE,
                            scenario,
                            0,
                            step,
                            res.is_err(),
                            "abort_pending while Idle returns Err",
                            || format!("res={res:?}"),
                        )?;
                        stats.checks_passed += 1;
                        continue;
                    }
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        step,
                        res.is_ok()
                            && next.ctrl.state() == NemoChonkMtpState::Idle
                            && next.state.spec_mode == StateSpecMode::Normal,
                        "abort_pending restores Idle/Normal and rolls back speculative KV + GDP + MTP state",
                        || format!("res={res:?}"),
                    )?;
                    saw_abort = true;
                    stats.checks_passed += 1;
                }
                MtpAction::Reset => {
                    next.reset_in_place()
                        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "reset", e))?;
                    saw_reset = true;
                }
            }

            next.kv
                .check_invariants()
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "PagedKvPool::check_invariants", e))?;
            next.ctrl
                .verify_invariants()
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "NemoChonkMtpController::verify_invariants", e))?;
            stats.checks_passed += 2;

            if next.ctrl.state() == NemoChonkMtpState::Idle {
                let mut fresh = MiniSpecWorld::new(&model)
                    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "fresh world", e))?;
                for &tok in &next.committed {
                    fresh
                        .step_committed(&model, tok)
                        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "fresh step", e))?;
                }
                let exp_mtp = next.committed.len().saturating_sub(1);
                let mtp_exact = match (&next.state.mtp_cache, &fresh.state.mtp_cache) {
                    (Some(a), Some(b)) => bit_exact_mqa_cache(a, b),
                    _ => false,
                };
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    bit_exact_gdp_state(&next.state.gdp_states[0], &fresh.state.gdp_states[0])
                        && bit_exact_mqa_cache(&next.state.mqa_caches[0], &fresh.state.mqa_caches[0])
                        && mtp_exact
                        && bit_exact_f32_slice(&next.last_h, &fresh.last_h)
                        && next.seq.seq_len == next.committed.len()
                        && next.state.seq_len == next.committed.len()
                        && next.state.mtp_seq_len == exp_mtp,
                    "after every MTP-3 accept/partial-accept/reject/abort/reset transition, real NemoChonkState GDP S, conv1d, trunk KV/idxK, and MTP KV/idxK match non-speculative decoding bit-for-bit",
                    || {
                        format!(
                            "committed={:?} seq={} state_seq={} mtp_seq={}/{exp_mtp}",
                            next.committed,
                            next.seq.seq_len,
                            next.state.seq_len,
                            next.state.mtp_seq_len
                        )
                    },
                )?;
                stats.checks_passed += 1;
            }

            let key = next.key();
            if visited.len() < MTP_BMC_MAX_STATES && visited.insert(key) {
                let mut next_trace = Vec::with_capacity(trace.len() + 1);
                next_trace.extend_from_slice(&trace);
                next_trace.push(act);
                queue.push_back(next_trace);
            }
        }
    }

    stats.checks_passed += verify_state_checkpoint_guards(&model, &mut step)?;

    check_invariant(
        SUITE,
        scenario,
        0,
        step + 1,
        stats.states_explored >= 35
            && saw_accept[0]
            && saw_accept[1]
            && saw_accept[2]
            && saw_accept[3]
            && saw_invalid_propose
            && saw_invalid_commit
            && saw_abort
            && saw_reset,
        "MTP-3 BMC exhaustively covered full reject (0), partial (1,2), full accept (3), abort, invalid guards, and reset",
        || {
            format!(
                "states={} acc={saw_accept:?} inv_p={saw_invalid_propose} inv_c={saw_invalid_commit} abort={saw_abort} rst={saw_reset}",
                stats.states_explored
            )
        },
    )?;
    stats.checks_passed += 1;
    Ok(stats)
}

fn run_bmc_router_and_relu2_edges() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_nemochonk_router_and_relu2_edges";
    let mut stats = BmcStats::default();
    let mut step = 0u64;

    let logit_cases: [[f32; 8]; 8] = [
        [0.0; 8],
        [-100.0; 8],
        [100.0; 8],
        [-20.0; 8],
        [4.0, 2.0, -0.2, -1.0, -3.0, -4.0, -5.0, -6.0],
        [1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0],
        [-1e-4, 0.0, 1e-4, -1e-4, 0.0, 1e-4, 0.0, -1e-4],
        [-50.0, -40.0, -30.0, -20.0, -10.0, -5.0, -1.0, 0.0],
    ];
    let bias_cases: [[f32; 8]; 5] = [
        [0.0; 8],
        [0.5; 8],
        [0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4],
        [2.0, -2.0, 2.0, -2.0, 2.0, -2.0, 2.0, -2.0],
    ];

    let mut saw_floor = false;
    let mut saw_space_divergence = false;
    let mut saw_exact_tie = false;

    for (li, logits32) in logit_cases.iter().enumerate() {
        let logits64: [f64; 8] = core::array::from_fn(|i| logits32[i] as f64);
        for (bi, bias32) in bias_cases.iter().enumerate() {
            let bias64: [f64; 8] = core::array::from_fn(|i| bias32[i] as f64);
            for &top_k in &[1usize, 2, 4, 8] {
                for &norm in &[false, true] {
                    let dec_score = oracle_route_from_logits(
                        &logits64,
                        &bias64,
                        top_k,
                        RouterBiasSpace::Score,
                        norm,
                        NEMOCHONK_DEFAULT_ROUTED_SCALE as f64,
                    );
                    let dec_logit = oracle_route_from_logits(
                        &logits64,
                        &bias64,
                        top_k,
                        RouterBiasSpace::Logit,
                        norm,
                        NEMOCHONK_DEFAULT_ROUTED_SCALE as f64,
                    );
                    if dec_score.indices != dec_logit.indices {
                        saw_space_divergence = true;
                    }
                    for (space, dec) in [
                        (RouterBiasSpace::Score, dec_score),
                        (RouterBiasSpace::Logit, dec_logit),
                    ] {
                        step += 1;
                        stats.states_explored += 1;
                        stats.transitions_checked += 1;

                        let mut prod_out = vec![(0usize, 0.0f32); top_k];
                        route_nemochonk_topk(
                            logits32,
                            bias32,
                            space,
                            top_k,
                            norm,
                            NEMOCHONK_DEFAULT_ROUTED_SCALE,
                            &mut prod_out,
                        )
                        .map_err(|e| {
                            SimFailure::new(SUITE, scenario, 0, step, "route_nemochonk_topk", e)
                        })?;

                        let prod_ids: Vec<usize> = prod_out.iter().map(|&(id, _)| id).collect();
                        let prod_w64: Vec<f64> = prod_out.iter().map(|&(_, w)| w as f64).collect();
                        let prod_w_err = rel_l2_f64(&prod_w64, &dec.weights);

                        let unique: BTreeSet<usize> = prod_ids.iter().copied().collect();
                        let ordered = dec.indices.windows(2).all(|w| {
                            let sa = dec.sel_scores[w[0]];
                            let sb = dec.sel_scores[w[1]];
                            sa > sb || (sa == sb && w[0] < w[1])
                        });
                        if dec
                            .indices
                            .windows(2)
                            .any(|w| dec.sel_scores[w[0]] == dec.sel_scores[w[1]])
                        {
                            saw_exact_tie = true;
                        }
                        let raw_sum: f64 = dec.indices.iter().map(|&e| dec.raw_probs[e]).sum();
                        let w_sum: f64 = dec.weights.iter().copied().sum();
                        let weight_ok = if norm {
                            if raw_sum >= NEMOCHONK_ROUTER_NORM_EPS as f64 {
                                (w_sum - NEMOCHONK_DEFAULT_ROUTED_SCALE as f64).abs() <= 1e-11
                            } else {
                                saw_floor = true;
                                let exp_sum = (raw_sum / (NEMOCHONK_ROUTER_NORM_EPS as f64))
                                    * (NEMOCHONK_DEFAULT_ROUTED_SCALE as f64);
                                (w_sum - exp_sum).abs() <= 1e-11
                            }
                        } else {
                            let exp_sum = raw_sum * (NEMOCHONK_DEFAULT_ROUTED_SCALE as f64);
                            (w_sum - exp_sum).abs() <= 1e-11
                        };
                        let all_finite = prod_out.iter().all(|&(_, w)| w.is_finite() && w >= 0.0);
                        let ids_ok = if cfg!(miri) && space == RouterBiasSpace::Score {
                            let kth = dec.sel_scores[dec.indices[top_k - 1]];
                            prod_ids
                                .iter()
                                .all(|&e| e < 8 && dec.sel_scores[e] + 1e-5 >= kth)
                                && prod_ids
                                    .windows(2)
                                    .all(|w| dec.sel_scores[w[0]] + 1e-5 >= dec.sel_scores[w[1]])
                        } else {
                            prod_ids == dec.indices
                        };
                        check_invariant(
                            SUITE,
                            scenario,
                            0,
                            step,
                            ids_ok
                                && prod_w_err <= 1e-5
                                && unique.len() == top_k
                                && prod_ids.iter().all(|&e| e < 8)
                                && ordered
                                && all_finite
                                && weight_ok,
                            "production route_nemochonk_topk exhaustively matches pure-f64 oracle on uniqueness, tie-breaking, Score/Logit bias space, unbiased weight conservation, and 2^-14 floor",
                            || {
                                format!(
                                    "li={li} bi={bi} top_k={top_k} norm={norm} space={space:?} prod={prod_ids:?} exp={:?} w_err={prod_w_err:.3e} w_sum={w_sum} raw_sum={raw_sum}",
                                    dec.indices
                                )
                            },
                        )?;
                        stats.checks_passed += 1;
                    }
                }
            }
        }
    }

    let mut bad_out = [(0usize, 0.0f32); 2];
    step += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        route_nemochonk_topk(&[], &[], RouterBiasSpace::Score, 1, true, 3.16, &mut bad_out[..1]).is_err()
            && route_nemochonk_topk(&[0.0; 4], &[0.0; 4], RouterBiasSpace::Score, 0, true, 3.16, &mut []).is_err()
            && route_nemochonk_topk(&[0.0; 2], &[0.0; 2], RouterBiasSpace::Score, 3, true, 3.16, &mut [(0, 0.0); 3]).is_err()
            && route_nemochonk_topk(&[0.0; 4], &[0.0; 3], RouterBiasSpace::Score, 2, true, 3.16, &mut bad_out).is_err()
            && route_nemochonk_topk(&[0.0; 4], &[0.0; 4], RouterBiasSpace::Score, 2, true, f32::NAN, &mut bad_out).is_err(),
        "route_nemochonk_topk rejects invalid dims and non-finite scale cleanly",
        || "invalid router input accepted".to_string(),
    )?;
    stats.checks_passed += 1;

    let grid = [
        -1e6f32, -100.0, -16.0, -1.0, -1e-4, -0.0, 0.0, 1e-4, 1e-3, 1.0, 4.0, 16.0, 64.0, 1e6,
    ];
    let mut inplace_buf = grid.to_vec();
    let inplace_act = relu2_tanh_clamp_inplace(&mut inplace_buf, NEMOCHONK_RELU2_TANH_CLAMP);
    let mut prev_act = -1.0f64;
    let mut expected_pos = 0usize;
    for (gi, &u32v) in grid.iter().enumerate() {
        step += 1;
        stats.transitions_checked += 1;
        let u = u32v as f64;
        if u32v > 0.0 {
            expected_pos += 1;
        }
        let ref_act = oracle_relu2_tanh_clamp_f64(u, NEMOCHONK_RELU2_TANH_CLAMP as f64);
        let prod_act = relu2_tanh_clamp_f32(u32v, NEMOCHONK_RELU2_TANH_CLAMP);
        let prod_inplace_eq = if cfg!(miri) {
            prod_act.is_finite()
                && inplace_buf[gi].is_finite()
                && (prod_act - inplace_buf[gi]).abs()
                    <= 1e-5 * (1.0 + prod_act.abs().max(inplace_buf[gi].abs()))
        } else {
            prod_act.to_bits() == inplace_buf[gi].to_bits()
        };
        let cap_max = if cfg!(miri) { 256.0 + 1e-10 } else { 256.0 };
        let ok = if u <= 0.0 {
            ref_act == 0.0 && prod_act == 0.0 && inplace_buf[gi] == 0.0
        } else {
            ref_act.is_finite()
                && ref_act >= 0.0
                && ref_act <= cap_max
                && ref_act >= prev_act
                && prod_inplace_eq
                && ((prod_act as f64) - ref_act).abs() <= 1e-4 * (1.0 + ref_act)
        };
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            ok,
            "production relu2_tanh_clamp_f32/inplace matches pure-f64, is 0 for u<=0, monotonic, and bounded in [0, 256]",
            || format!("u={u32v} prod={prod_act} inplace={} ref={ref_act} prev={prev_act}", inplace_buf[gi]),
        )?;
        prev_act = ref_act;
        stats.checks_passed += 1;
    }
    step += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        inplace_act == expected_pos,
        "relu2_tanh_clamp_inplace returns exact active count",
        || format!("got={inplace_act} exp={expected_pos}"),
    )?;
    stats.checks_passed += 1;

    let out_d = 4usize;
    let inter_d = QK_MXFP4;
    let mut raw_mxfp4 = vec![0u8; out_d * BLOCK_MXFP4_BYTES];
    let mut prng = 0x5555_1234_9876_ABCDu64;
    for r in 0..out_d {
        let off = r * BLOCK_MXFP4_BYTES;
        raw_mxfp4[off] = 123 + (r as u8);
        for j in 0..16 {
            prng ^= prng >> 12;
            prng ^= prng << 25;
            prng ^= prng >> 27;
            raw_mxfp4[off + 1 + j] = (prng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) as u8;
        }
    }
    let cm = ColMajorMxfp4WDown::from_row_major(&raw_mxfp4, out_d, inter_d)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "ColMajorMxfp4WDown", e))?;
    let rt = cm
        .unrepack_to_row_major()
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "unrepack ColMajor", e))?;
    step += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        rt == raw_mxfp4,
        "ColMajorMxfp4WDown roundtrip bit-exact on out_dim=4 inter_dim=32",
        || "col-major roundtrip mismatch".to_string(),
    )?;
    stats.checks_passed += 1;

    let active_positions = [0usize, 5, 11, 16, 23, 31];
    for mask in 0u8..(1u8 << active_positions.len()) {
        step += 1;
        stats.states_explored += 1;
        stats.transitions_checked += 1;
        let mut h_pre = [-0.5f32; QK_MXFP4];
        let mut expected_active = 0usize;
        for (bit, &col_idx) in active_positions.iter().enumerate() {
            if ((mask >> bit) & 1) != 0 {
                h_pre[col_idx] = 0.5 + (bit as f32) * 1.25;
                expected_active += 1;
            }
        }
        let mut h_act = h_pre;
        let act_cnt = relu2_tanh_clamp_inplace(&mut h_act, NEMOCHONK_RELU2_TANH_CLAMP);
        let h_f64: Vec<f64> = h_pre
            .iter()
            .map(|&v| oracle_relu2_tanh_clamp_f64(v as f64, NEMOCHONK_RELU2_TANH_CLAMP as f64))
            .collect();
        let y_dense = oracle_matvec_mxfp4_f64(&raw_mxfp4, out_d, inter_d, &h_f64);
        let mut y_sparse = [0.0f32; 4];
        let st = cm
            .sparse_matvec_into(&h_act, &mut y_sparse)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "sparse_matvec_into", e))?;
        let y_sp64: Vec<f64> = y_sparse.iter().map(|&v| v as f64).collect();
        let err = rel_l2_f64(&y_sp64, &y_dense);
        let bytes_ok = if expected_active == 0 {
            st.bytes_read == 0
        } else {
            st.bytes_read > 0 && st.bytes_read < st.dense_bytes
        };
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            act_cnt == expected_active
                && st.active_cols == expected_active
                && st.skipped_cols == inter_d - expected_active
                && bytes_ok
                && err <= 1e-5,
            "production ColMajorMxfp4WDown zero-skip matches pure-f64 dense MXFP4 across all 64 sparsity masks",
            || {
                format!(
                    "mask=0b{mask:06b} act={act_cnt}/{expected_active} st_act={} bytes={}/{} err={err:.3e}",
                    st.active_cols, st.bytes_read, st.dense_bytes
                )
            },
        )?;
        stats.checks_passed += 1;
    }

    check_invariant(
        SUITE,
        scenario,
        0,
        step + 1,
        saw_floor && saw_space_divergence && saw_exact_tie,
        "router BMC exercised 2^-14 denominator floor, Score vs Logit divergence, and exact tie-breaking",
        || format!("floor={saw_floor} div={saw_space_divergence} tie={saw_exact_tie}"),
    )?;
    stats.checks_passed += 1;
    Ok(stats)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TierAction {
    StepLayer {
        layer: usize,
        pat: u8,
        bytes_mb: u32,
        temp_c: i32,
        media_ok: bool,
    },
    CompletePending,
}

const TIER_ACTIONS: &[TierAction] = &[
    TierAction::StepLayer {
        layer: 0,
        pat: 0,
        bytes_mb: 100,
        temp_c: 64,
        media_ok: true,
    },
    TierAction::StepLayer {
        layer: 0,
        pat: 1,
        bytes_mb: 400,
        temp_c: 66,
        media_ok: true,
    },
    TierAction::StepLayer {
        layer: 1,
        pat: 0,
        bytes_mb: 120,
        temp_c: 72,
        media_ok: true,
    },
    TierAction::StepLayer {
        layer: 1,
        pat: 1,
        bytes_mb: 80,
        temp_c: 70,
        media_ok: true,
    },
    TierAction::StepLayer {
        layer: 0,
        pat: 0,
        bytes_mb: 50,
        temp_c: 68,
        media_ok: true,
    },
    TierAction::StepLayer {
        layer: 1,
        pat: 0,
        bytes_mb: 50,
        temp_c: 77,
        media_ok: true,
    },
    TierAction::StepLayer {
        layer: 0,
        pat: 1,
        bytes_mb: 50,
        temp_c: 78,
        media_ok: true,
    },
    TierAction::StepLayer {
        layer: 1,
        pat: 1,
        bytes_mb: 50,
        temp_c: 62,
        media_ok: false,
    },
    TierAction::CompletePending,
];

#[derive(Clone, Debug)]
struct ThreeTierWorld {
    vcache: NemoChonkVcache,
    pending_cmds: Vec<PromoteCmd>,
}

impl ThreeTierWorld {
    fn new(allow_optane_dax: bool) -> Result<Self, String> {
        let vcfg = VcachePolicyConfig {
            mode: VcacheMode::Global,
            min_floor_slots: 1,
            max_swaps_per_layer: 2,
            admit_min_score: 0.0,
            ema_decay_override: Some(0.8),
            deterministic: false,
        };
        let dcfg = DaxThrottleConfig {
            max_read_mb_per_s: NEMOCHONK_FLASH_OPTANE_MAX_MB_S,
            throttle_temp_c: 72,
            resume_temp_c: 68,
            critical_temp_c: 77,
            window_epochs: 2,
            epoch_ms: 25,
            max_cold_experts_nominal: 10,
            max_cold_experts_paced: 4,
            max_cold_experts_thermal: 2,
        };
        let zone_a_slots = if allow_optane_dax { 2usize } else { 4usize };
        let vcache = NemoChonkVcache::new(
            &[1024, 1024],
            6,
            4096,
            zone_a_slots,
            allow_optane_dax,
            None,
            vcfg,
            dcfg,
        )?;
        Ok(Self {
            vcache,
            pending_cmds: Vec::new(),
        })
    }

    fn key(&self) -> ((usize, usize, usize), usize, DaxThrottleMode, bool) {
        (
            self.vcache.count_tiers(),
            self.pending_cmds.len().min(3),
            self.vcache.dax_throttle().mode(),
            self.vcache.dax_throttle().media_all_ok(),
        )
    }
}

fn run_bmc_vcache_bfs(allow_optane_dax: bool, step_base: u64) -> Result<(BmcStats, u64), SimFailure> {
    let scenario = if allow_optane_dax {
        "bmc_nemochonk_flash_three_tier_vcache"
    } else {
        "bmc_nemochonk_nano_two_tier_vcache"
    };
    let mut stats = BmcStats::default();
    let mut step = step_base;

    let init = ThreeTierWorld::new(allow_optane_dax)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "ThreeTierWorld::new", e))?;
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(init.key());
    queue.push_back((init, 0usize));

    const MAX_DEPTH: usize = 4;
    const MAX_STATES: usize = 120;
    let mut saw_nominal = false;
    let mut saw_paced = false;
    let mut saw_thermal = false;
    let mut saw_halt = false;
    let mut saw_swap = false;

    while let Some((cur, depth)) = queue.pop_front() {
        stats.states_explored += 1;
        if depth >= MAX_DEPTH {
            continue;
        }
        for &act in TIER_ACTIONS {
            step += 1;
            stats.transitions_checked += 1;
            let mut next = cur.clone();

            match act {
                TierAction::StepLayer {
                    layer,
                    pat,
                    bytes_mb,
                    temp_c,
                    media_ok,
                } => {
                    let prev_mode = next.vcache.dax_throttle().mode();
                    let eids: &[usize] = if pat == 0 { &[0, 3, 4] } else { &[1, 4, 5] };
                    let bytes = (bytes_mb as u64) * 1_000_000;
                    let (cmds, dec) = next.vcache.record_step(
                        layer,
                        eids,
                        bytes,
                        25,
                        temp_c,
                        media_ok,
                        2,
                        0.85,
                        1.05,
                    );
                    if !cmds.is_empty() {
                        saw_swap = true;
                        next.pending_cmds.extend(cmds);
                    }
                    match dec.mode {
                        DaxThrottleMode::Nominal => saw_nominal = true,
                        DaxThrottleMode::BandwidthPaced => saw_paced = true,
                        DaxThrottleMode::ThermalThrottled => saw_thermal = true,
                        DaxThrottleMode::ThermalHalt => saw_halt = true,
                    }
                    if !media_ok || temp_c >= OPTANE_HARD_TEMP_CAP_C - 1 {
                        check_invariant(
                            SUITE,
                            scenario,
                            0,
                            step,
                            dec.mode == DaxThrottleMode::ThermalHalt
                                && dec.allowed_cold_experts == 0
                                && !dec.allow_bg_repack,
                            "Optane temp >= 77 C (< 78 C cap) or media fault enforces ThermalHalt with 0 cold experts and no bg repack",
                            || format!("temp={temp_c} ok={media_ok} dec={dec:?}"),
                        )?;
                        stats.checks_passed += 1;
                    }
                    if media_ok
                        && temp_c == 70
                        && matches!(
                            prev_mode,
                            DaxThrottleMode::ThermalThrottled | DaxThrottleMode::ThermalHalt
                        )
                    {
                        check_invariant(
                            SUITE,
                            scenario,
                            0,
                            step,
                            dec.mode == DaxThrottleMode::ThermalThrottled && !dec.allow_bg_repack,
                            "thermal hysteresis holds ThermalThrottled at 70 C until cooled to <= 68 C",
                            || format!("prev={prev_mode:?} dec={dec:?}"),
                        )?;
                        stats.checks_passed += 1;
                    }
                }
                TierAction::CompletePending => {
                    for cmd in next.pending_cmds.drain(..) {
                        next.vcache.complete_promotion(cmd);
                    }
                }
            }

            next.vcache.verify_invariants().map_err(|e| {
                SimFailure::new(SUITE, scenario, 0, step, "NemoChonkVcache::verify_invariants", e)
            })?;
            let (n_vram, n_zone_a, n_optane) = next.vcache.count_tiers();
            let total_ok = n_vram + n_zone_a + n_optane == 12;
            let tier_ok = if allow_optane_dax {
                true
            } else {
                n_optane == 0
                    && (0..2).all(|il| {
                        (0..6).all(|eid| {
                            next.vcache.lookup_tier(il, eid) != NemoChonkExpertTier::OptaneDax
                        })
                    })
            };
            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                total_ok && tier_ok,
                "NemoChonkVcache conserves experts across VRAM/Zone-A/Optane and forbids Optane spill when allow_optane_dax=false",
                || format!("vram={n_vram} zone_a={n_zone_a} optane={n_optane} dax={allow_optane_dax}"),
            )?;
            stats.checks_passed += 2;

            let key = next.key();
            if visited.len() < MAX_STATES && visited.insert(key) {
                queue.push_back((next, depth + 1));
            }
        }
    }

    let paced_req = !allow_optane_dax || saw_paced;
    check_invariant(
        SUITE,
        scenario,
        0,
        step + 1,
        visited.len() >= 12 && saw_nominal && paced_req && saw_thermal && saw_halt && saw_swap,
        "NemoChonkVcache + DaxThermalThrottle BMC exhaustively reached Nominal, Paced (Flash), ThermalThrottled, ThermalHalt, and vcache swap states",
        || {
            format!(
                "dax={allow_optane_dax} states={} nom={saw_nominal} paced={saw_paced} therm={saw_thermal} halt={saw_halt} swap={saw_swap}",
                visited.len()
            )
        },
    )?;
    stats.checks_passed += 1;
    Ok((stats, step + 1))
}

fn run_bmc_three_tier_vcache_dax() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_nemochonk_three_tier_vcache_dax";
    let mut stats = BmcStats::default();
    let mut step = 0u64;

    let nano = NemoChonkConfig::official_nano_95b();
    let flash = NemoChonkConfig::official_flash_422b();
    let nano_exp = nano.mxfp4_expert_bytes(3).unwrap_or(3_342_336);
    let flash_exp = flash.mxfp4_expert_bytes(3).unwrap_or(11_698_176);

    for &is_flash in &[false, true] {
        let cfg = if is_flash { &flash } else { &nano };
        let mean_exp = if is_flash { flash_exp } else { nano_exp };
        let total_experts = cfg.n_total_moe_layers() * cfg.n_expert;
        for &dense_mib in &[8_245usize, 10_240, 18_500, 22_000] {
            for &slots in &[1usize, 4] {
                for &kv_q in &[
                    NemoChonkKvQuant::F16,
                    NemoChonkKvQuant::Q8_0,
                    NemoChonkKvQuant::Int8,
                ] {
                    for &allow_dax in &[false, true] {
                        for &hit in &[0.20f64, 0.85, 1.0] {
                            step += 1;
                            stats.transitions_checked += 1;
                            let inp = NemoChonkBudgetInput {
                                dense_vram_bytes: dense_mib * 1024 * 1024,
                                token_embd_host_bytes: if is_flash { 2_816 } else { 1_536 }
                                    * 1024
                                    * 1024,
                                total_routed_bytes: total_experts * mean_exp,
                                mean_expert_bytes: mean_exp,
                                max_context: 32_768,
                                max_slots: slots,
                                kv_quant: kv_q,
                                mtp_draft_depth: 3,
                                vram_cap_bytes: NEMOCHONK_VRAM_HARD_CAP_MIB * 1024 * 1024,
                                zone_a_cap_bytes: NEMOCHONK_ZONE_A_CAP_MIB * 1024 * 1024,
                                sys_ram_cap_bytes: NEMOCHONK_SYS_RAM_HARD_CAP_MIB * 1024 * 1024,
                                zone_a_reserve_bytes: 16 * 1024 * 1024 * 1024,
                                scratch_vram_bytes: 512 * 1024 * 1024,
                                cuda_overhead_bytes: NEMOCHONK_DEFAULT_CUDA_OVERHEAD_MIB
                                    * 1024
                                    * 1024,
                                target_decode_tok_s: 12.0,
                                hot_hit_rate: hit,
                                optane_max_read_mb_s: NEMOCHONK_FLASH_OPTANE_MAX_MB_S,
                                allow_optane_dax: allow_dax,
                            };
                            match plan_nemochonk_memory_budget(cfg, &inp) {
                                Ok(plan) => {
                                    check_invariant(
                                        SUITE,
                                        scenario,
                                        0,
                                        step,
                                        plan.total_vram_bytes
                                            <= NEMOCHONK_VRAM_HARD_CAP_MIB * 1024 * 1024
                                            && plan.total_sys_ram_bytes
                                                <= NEMOCHONK_SYS_RAM_HARD_CAP_MIB * 1024 * 1024
                                            && plan.zone_b_spill_bytes == 0
                                            && plan.dense_vram_bytes % NEMOCHONK_CUDA_SLAB_BYTES == 0
                                            && plan.kv_indexer_vram_bytes % NEMOCHONK_CUDA_SLAB_BYTES == 0
                                            && plan.gdp_state_vram_bytes % NEMOCHONK_CUDA_SLAB_BYTES == 0
                                            && plan.vcache_vram_bytes % NEMOCHONK_CUDA_SLAB_BYTES == 0
                                            && plan.vcache_slots
                                                + plan.zone_a_expert_slots
                                                + plan.optane_cold_experts()
                                                == total_experts
                                            && (allow_dax
                                                || plan.topology
                                                    == NemoChonkTierTopology::VramPlusZoneA)
                                            && plan.projected_optane_mb_s()
                                                <= NEMOCHONK_FLASH_OPTANE_MAX_MB_S as f64,
                                        "accepted NemoChonk 3-tier memory plan strictly enforces VRAM <= 21,504 MiB, SysRAM <= 145 GiB, 0 Zone-B spill, 2MiB alignment, and expert conservation",
                                        || format!("flash={is_flash} dense_mib={dense_mib} plan={plan:?}"),
                                    )?;
                                    stats.checks_passed += 1;
                                }
                                Err(_) => {
                                    check_invariant(
                                        SUITE,
                                        scenario,
                                        0,
                                        step,
                                        dense_mib >= 18_500 || is_flash,
                                        "Nano within VRAM cap never fails unexpectedly",
                                        || format!("flash={is_flash} dense_mib={dense_mib} slots={slots}"),
                                    )?;
                                    stats.checks_passed += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let (nano_st, step2) = run_bmc_vcache_bfs(false, step)?;
    let (flash_st, _) = run_bmc_vcache_bfs(true, step2)?;
    stats.states_explored += nano_st.states_explored + flash_st.states_explored;
    stats.transitions_checked += nano_st.transitions_checked + flash_st.transitions_checked;
    stats.checks_passed += nano_st.checks_passed + flash_st.checks_passed;
    Ok(stats)
}

struct MultiSlotEntry {
    seq: SeqKvState,
    ctrl: NemoChonkMtpController,
    state: NemoChonkState,
    cp: Option<StateCheckpoint>,
    last_h: [f32; MTP_BMC_D],
    committed: Vec<u8>,
}

impl MultiSlotEntry {
    fn new(kv: &mut PagedKvPool, model: &MiniBmcProdModel) -> Result<Self, String> {
        let (seq, _) = kv.allocate_seq(&[])?;
        let ctrl =
            NemoChonkMtpController::new(NEMOCHONK_MTP_MAX_DEPTH, false, SuffixDraftConfig::default())?;
        let state = NemoChonkState::new(&model.cfg, 16)?;
        Ok(Self {
            seq,
            ctrl,
            state,
            cp: None,
            last_h: [0.0; MTP_BMC_D],
            committed: Vec::new(),
        })
    }

    fn step_trunk(&mut self, model: &MiniBmcProdModel, tok: u8) -> Result<[f32; MTP_BMC_D], String> {
        self.state.init_wide_streams_from_embed(&model.embs[tok as usize])?;
        let mut tmp = [0.0f32; MTP_BMC_D];
        let mut cur = [0.0f32; MTP_BMC_D];
        let mut out = [0.0f32; MTP_BMC_D];
        wide_residual_read(
            &self.state.wide_streams,
            MTP_BMC_S,
            MTP_BMC_D,
            &model.hc_read,
            &model.norm,
            model.cfg.rms_eps,
            &mut tmp,
            &mut cur,
        )?;
        let gdp_st = self
            .state
            .gdp_state_for_layer_mut(0)
            .ok_or_else(|| "missing GDP state 0".to_string())?;
        gdp_step_cpu(&model.cfg, &model.gdp, gdp_st, &cur, &mut out)?;
        wide_residual_write(
            &mut self.state.wide_streams,
            &mut self.state.wide_streams_scratch,
            MTP_BMC_S,
            MTP_BMC_D,
            &model.hc_mix,
            &model.hc_write,
            &out,
        )?;
        wide_residual_read(
            &self.state.wide_streams,
            MTP_BMC_S,
            MTP_BMC_D,
            &model.hc_read,
            &model.norm,
            model.cfg.rms_eps,
            &mut tmp,
            &mut cur,
        )?;
        let mqa_cache = self
            .state
            .mqa_cache_for_layer_mut(1)
            .ok_or_else(|| "missing MQA cache 1".to_string())?;
        mqa_dsa_step_cpu(&model.cfg, &model.mqa, mqa_cache, &cur, &mut out)?;
        wide_residual_write(
            &mut self.state.wide_streams,
            &mut self.state.wide_streams_scratch,
            MTP_BMC_S,
            MTP_BMC_D,
            &model.hc_mix,
            &model.hc_write,
            &out,
        )?;
        let mut h = [0.0f32; MTP_BMC_D];
        wide_residual_read(
            &self.state.wide_streams,
            MTP_BMC_S,
            MTP_BMC_D,
            &model.hc_read,
            &model.norm,
            model.cfg.rms_eps,
            &mut tmp,
            &mut h,
        )?;
        self.state.seq_len += 1;
        Ok(h)
    }

    fn step_mtp(
        &mut self,
        model: &MiniBmcProdModel,
        tok: u8,
        h_prev: &[f32; MTP_BMC_D],
    ) -> Result<[f32; MTP_BMC_D], String> {
        let mut eh = [0.0f32; 2 * MTP_BMC_D];
        rmsnorm_f32(
            &model.embs[tok as usize],
            &model.norm,
            model.cfg.rms_eps,
            &mut eh[0..MTP_BMC_D],
        )?;
        rmsnorm_f32(h_prev, &model.norm, model.cfg.rms_eps, &mut eh[MTP_BMC_D..])?;
        let mut x = [0.0f32; MTP_BMC_D];
        model.eh_proj.matvec(&eh, &mut x)?;
        let mut cur = [0.0f32; MTP_BMC_D];
        rmsnorm_f32(&x, &model.norm, model.cfg.rms_eps, &mut cur)?;
        let mut out = [0.0f32; MTP_BMC_D];
        let mtp_cache = self
            .state
            .mtp_cache
            .as_mut()
            .ok_or_else(|| "missing MTP cache".to_string())?;
        mqa_dsa_step_cpu(&model.cfg, &model.mtp_mqa, mtp_cache, &cur, &mut out)?;
        self.state.mtp_seq_len = mtp_cache.seq_len;
        let mut res = [0.0f32; MTP_BMC_D];
        for i in 0..MTP_BMC_D {
            res[i] = x[i] + out[i];
        }
        let mut h_out = [0.0f32; MTP_BMC_D];
        rmsnorm_f32(&res, &model.norm, model.cfg.rms_eps, &mut h_out)?;
        Ok(h_out)
    }

    fn step_committed_body(&mut self, model: &MiniBmcProdModel, tok: u8) -> Result<(), String> {
        let prev_h = self.last_h;
        if !self.committed.is_empty() {
            let _ = self.step_mtp(model, tok, &prev_h)?;
        }
        let h = self.step_trunk(model, tok)?;
        self.last_h = h;
        self.committed.push(tok);
        Ok(())
    }

    fn step_committed(
        &mut self,
        kv: &mut PagedKvPool,
        model: &MiniBmcProdModel,
        tok: u8,
    ) -> Result<(), String> {
        let _ = kv.reserve_positions(&mut self.seq, 1)?;
        self.step_committed_body(model, tok)
    }
}

fn run_bmc_batched_mtp_verify() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_nemochonk_batched_mtp_m2_m4_verify";
    let model = make_mini_bmc_model()
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 0, "make_mini_bmc_model", e))?;
    let mut stats = BmcStats::default();
    let mut step = 0u64;

    for draft_len in 1..=NEMOCHONK_MTP_MAX_DEPTH {
        let drafts: Vec<i32> = (0..draft_len).map(|i| (10 + i) as i32).collect();
        for accept in 0..=draft_len {
            step += 1;
            stats.states_explored += 1;
            stats.transitions_checked += 1;

            let mut target = vec![0i32; draft_len + 1];
            for i in 0..draft_len {
                target[i] = if i < accept {
                    drafts[i]
                } else if i == accept {
                    drafts[i] + 100
                } else {
                    999
                };
            }
            target[draft_len] = 777;
            let (g_acc, g_bonus, g_emitted, g_len) = verify_greedy_draft(&drafts, &target)
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "verify_greedy_draft", e))?;

            let q_probs = vec![0.5f32; draft_len];
            let p_probs: Vec<f32> = (0..draft_len)
                .map(|i| if i < accept { 0.8 } else { 0.1 })
                .collect();
            let u_draws: Vec<f64> = (0..draft_len)
                .map(|i| if i < accept { 0.25 } else { 0.90 })
                .collect();
            let resampled: Vec<i32> = (0..draft_len).map(|i| drafts[i] + 100).collect();
            let (s_acc, s_bonus, s_emitted, s_len) =
                verify_stochastic_draft(&drafts, &q_probs, &p_probs, &u_draws, &resampled, 777)
                    .map_err(|e| {
                        SimFailure::new(SUITE, scenario, 0, step, "verify_stochastic_draft", e)
                    })?;

            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                g_acc == accept
                    && s_acc == accept
                    && g_len == accept + 1
                    && s_len == accept + 1
                    && g_bonus == s_bonus
                    && g_emitted[..g_len] == s_emitted[..s_len]
                    && g_emitted[..accept] == drafts[..accept]
                    && g_emitted[accept] == g_bonus,
                "batched M=2..4 greedy & stochastic MTP verification agree on exact accepted prefix and bonus token",
                || format!("k={draft_len} acc={accept} g=({g_acc},{g_len},{g_bonus}) s=({s_acc},{s_len},{s_bonus})"),
            )?;
            stats.checks_passed += 1;
        }
    }

    step += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        verify_greedy_draft(&[], &[1]).is_err()
            && verify_greedy_draft(&[1, 2, 3, 4], &[1, 2, 3, 4, 5]).is_err()
            && verify_greedy_draft(&[1, 2], &[1, 2]).is_err()
            && verify_stochastic_draft(&[1], &[0.5], &[0.5], &[-0.1], &[2], 3).is_err()
            && verify_stochastic_draft(&[1], &[0.5], &[0.5], &[1.0], &[2], 3).is_err()
            && verify_stochastic_draft(&[1], &[0.5], &[0.5], &[f64::NAN], &[2], 3).is_err(),
        "MTP greedy & stochastic verifiers reject out-of-range draft_len, short target slices, and invalid uniform draws",
        || "invalid MTP verifier input accepted".to_string(),
    )?;
    stats.checks_passed += 1;

    let draft_depths = [1usize, 2, 3];
    for acc0 in 0..=1usize {
        for acc1 in 0..=2usize {
            for acc2 in 0..=3usize {
                step += 1;
                stats.states_explored += 1;
                stats.transitions_checked += 3;

                let mut kv = PagedKvPool::new(vec![false], 32, KvDtype::Fp16, 8, 4);
                let mut slots = [
                    MultiSlotEntry::new(&mut kv, &model)
                        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "slot0 new", e))?,
                    MultiSlotEntry::new(&mut kv, &model)
                        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "slot1 new", e))?,
                    MultiSlotEntry::new(&mut kv, &model)
                        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "slot2 new", e))?,
                ];

                for (si, slot) in slots.iter_mut().enumerate() {
                    slot.step_committed(&mut kv, &model, (si & 1) as u8)
                        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "seed tok", e))?;
                    let k = draft_depths[si];
                    let drafts_u8: Vec<u8> = (0..k).map(|j| ((si + j) & 1) as u8).collect();
                    let drafts_i32: Vec<i32> = drafts_u8.iter().map(|&t| t as i32).collect();
                    slot.ctrl
                        .propose(&mut kv, &mut slot.seq, slot.state.mtp_seq_len, &drafts_i32)
                        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "slot propose", e))?;
                    slot.cp = Some(slot.state.begin_speculation().map_err(|e| {
                        SimFailure::new(SUITE, scenario, 0, step, "begin_speculation", e)
                    })?);
                    let mut h_cur = slot.last_h;
                    for &dtok in &drafts_u8 {
                        h_cur = slot.step_mtp(&model, dtok, &h_cur).map_err(|e| {
                            SimFailure::new(SUITE, scenario, 0, step, "spec mtp", e)
                        })?;
                        let _ = slot.step_trunk(&model, dtok).map_err(|e| {
                            SimFailure::new(SUITE, scenario, 0, step, "spec trunk", e)
                        })?;
                    }
                    let _ = slot
                        .step_trunk(&model, drafts_u8[k - 1])
                        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "spec bonus", e))?;
                }
                kv.check_invariants()
                    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "kv pre-commit", e))?;

                let accepts = [acc0, acc1, acc2];
                for (si, slot) in slots.iter_mut().enumerate() {
                    let k = draft_depths[si];
                    let acc = accepts[si];
                    let pre_start = slot.committed.len();
                    let pre_mtp = slot.committed.len().saturating_sub(1);
                    let abort_mid = acc0 == 1 && acc1 == 1 && acc2 == 2 && si == 1;
                    if abort_mid {
                        let start = slot
                            .ctrl
                            .abort_pending(&mut kv, &mut slot.seq)
                            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "slot abort", e))?;
                        let mut cp = slot.cp.take().ok_or_else(|| {
                            SimFailure::new(SUITE, scenario, 0, step, "slot cp", "missing")
                        })?;
                        slot.state
                            .rollback_speculation(&mut cp)
                            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "slot rb", e))?;
                        check_invariant(
                            SUITE,
                            scenario,
                            0,
                            step,
                            start == pre_start
                                && slot.seq.seq_len == pre_start
                                && slot.state.seq_len == pre_start
                                && slot.state.mtp_seq_len == pre_mtp
                                && cp.phase == CheckpointPhase::RolledBack,
                            "concurrent multi-slot abort restores exact trunk & MTP cursors without affecting peer slots",
                            || format!("si={si} start={start}/{pre_start}"),
                        )?;
                    } else {
                        let drafts_i32: Vec<i32> = (0..k).map(|j| ((si + j) & 1) as i32).collect();
                        let mut target = vec![0i32; k + 1];
                        for j in 0..k {
                            target[j] = if j < acc {
                                drafts_i32[j]
                            } else if j == acc {
                                (drafts_i32[j] ^ 1) & 1
                            } else {
                                0
                            };
                        }
                        target[k] = ((si + acc) & 1) as i32;

                        let outcome = if si == 1 {
                            let q_p = vec![0.5f32; k];
                            let p_p: Vec<f32> = (0..k).map(|j| if j < acc { 0.8 } else { 0.1 }).collect();
                            let u_d: Vec<f64> = (0..k).map(|j| if j < acc { 0.2 } else { 0.9 }).collect();
                            let resamp: Vec<i32> =
                                (0..k).map(|j| (drafts_i32[j] ^ 1) & 1).collect();
                            slot.ctrl
                                .verify_and_commit_stochastic(
                                    &mut kv,
                                    &mut slot.seq,
                                    &q_p,
                                    &p_p,
                                    &u_d,
                                    &resamp,
                                    target[k],
                                )
                                .map_err(|e| {
                                    SimFailure::new(SUITE, scenario, 0, step, "stoch commit", e)
                                })?
                        } else {
                            slot.ctrl
                                .verify_and_commit_greedy(&mut kv, &mut slot.seq, &target)
                                .map_err(|e| {
                                    SimFailure::new(SUITE, scenario, 0, step, "greedy commit", e)
                                })?
                        };
                        let mut cp = slot.cp.take().ok_or_else(|| {
                            SimFailure::new(SUITE, scenario, 0, step, "slot cp", "missing")
                        })?;
                        slot.state
                            .rollback_speculation(&mut cp)
                            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "slot rb", e))?;
                        for &tok_i32 in outcome.emitted() {
                            slot.step_committed_body(&model, (tok_i32 & 1) as u8).map_err(|e| {
                                SimFailure::new(SUITE, scenario, 0, step, "emit replay", e)
                            })?;
                        }
                        check_invariant(
                            SUITE,
                            scenario,
                            0,
                            step,
                            outcome.accepted_draft_count == acc
                                && outcome.accepted_draft_count + outcome.rejected_draft_count == k
                                && outcome.emitted_len == acc + 1
                                && outcome.needs_gdp_rollback == (acc < k)
                                && outcome.new_trunk_pos == pre_start + acc + 1
                                && outcome.new_mtp_pos == pre_mtp + acc + 1
                                && slot.seq.seq_len == outcome.new_trunk_pos
                                && slot.state.seq_len == outcome.new_trunk_pos
                                && slot.state.mtp_seq_len == outcome.new_mtp_pos,
                            "multi-slot batched M=2..4 MTP-3 verification preserves all conservation laws across simultaneous slots",
                            || format!("si={si} k={k} acc={acc} outcome={outcome:?}"),
                        )?;
                    }
                    slot.ctrl
                        .verify_invariants()
                        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "ctrl inv", e))?;
                }
                kv.check_invariants()
                    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "kv post-commit", e))?;

                for (si, slot) in slots.iter().enumerate() {
                    let mut fresh = MiniSpecWorld::new(&model)
                        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "fresh slot", e))?;
                    for &tok in &slot.committed {
                        fresh.step_committed(&model, tok).map_err(|e| {
                            SimFailure::new(SUITE, scenario, 0, step, "fresh slot step", e)
                        })?;
                    }
                    let mtp_eq = match (&slot.state.mtp_cache, &fresh.state.mtp_cache) {
                        (Some(a), Some(b)) => bit_exact_mqa_cache(a, b),
                        _ => false,
                    };
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        step,
                        bit_exact_gdp_state(&slot.state.gdp_states[0], &fresh.state.gdp_states[0])
                            && bit_exact_mqa_cache(
                                &slot.state.mqa_caches[0],
                                &fresh.state.mqa_caches[0],
                            )
                            && mtp_eq
                            && bit_exact_f32_slice(&slot.last_h, &fresh.last_h),
                        "after concurrent multi-slot M=2..4 MTP-3 verification, every slot matches isolated non-speculative decoding bit-for-bit",
                        || format!("si={si} accs={accepts:?} committed={:?}", slot.committed),
                    )?;
                    stats.checks_passed += 1;
                }
            }
        }
    }

    Ok(stats)
}

fn run_bmc_vcache_profile_and_liveness() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_nemochonk_vcache_profile_and_liveness";
    let mut stats = BmcStats::default();
    let mut step = 0u64;

    let n_layers = 2usize;
    let n_exp = 6usize;
    let mut prof_a = NemochonkExpertProfiler::from_dims(n_layers, n_exp)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "profiler a", e))?;
    let mut prof_b = NemochonkExpertProfiler::from_dims(n_layers, n_exp)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "profiler b", e))?;
    let skewed_counts: [u64; 12] = [
        1000, 900, 800, 10, 5, 1,
        100, 2000, 20, 10, 5, 1,
    ];
    prof_a
        .merge_counts(&skewed_counts)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "merge_counts", e))?;
    prof_b
        .record_moe_layer_eids(0, &[0, 1, 2])
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "record eids", e))?;
    prof_b
        .record_moe_layer_routing(1, &[(1, 0.8), (0, 0.2)])
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "record routing", e))?;
    prof_a
        .merge_from(&prof_b)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "merge_from", e))?;
    let prof_hit_2 = prof_a.estimated_vcache_hit_rate(2);
    step += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        prof_a.total_evals() == skewed_counts.iter().sum::<u64>() + 5
            && prof_hit_2 > 0.75
            && prof_hit_2 <= 1.0,
        "NemochonkExpertProfiler accumulates counts accurately and estimates high hit rate on skewed profile",
        || format!("evals={} hit2={prof_hit_2:.4}", prof_a.total_evals()),
    )?;
    stats.checks_passed += 1;

    let vcfg = VcachePolicyConfig {
        mode: VcacheMode::Global,
        min_floor_slots: 1,
        max_swaps_per_layer: 2,
        admit_min_score: 0.0,
        ema_decay_override: Some(0.75),
        deterministic: false,
    };
    let dcfg = DaxThrottleConfig {
        max_read_mb_per_s: NEMOCHONK_FLASH_OPTANE_MAX_MB_S,
        throttle_temp_c: 72,
        resume_temp_c: 68,
        critical_temp_c: 77,
        window_epochs: 2,
        epoch_ms: 25,
        max_cold_experts_nominal: 10,
        max_cold_experts_paced: 4,
        max_cold_experts_thermal: 2,
    };

    for &allow_optane_dax in &[false, true] {
        let zone_a_slots = if allow_optane_dax { 2usize } else { 5usize };
        let mut vc_prof = NemoChonkVcache::new(
            &[1024, 1024],
            n_exp,
            4096,
            zone_a_slots,
            allow_optane_dax,
            Some(&skewed_counts),
            vcfg.clone(),
            dcfg,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "NemoChonkVcache prof", e))?;
        let vc_default = NemoChonkVcache::new(
            &[1024, 1024],
            n_exp,
            4096,
            zone_a_slots,
            allow_optane_dax,
            None,
            vcfg.clone(),
            dcfg,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "NemoChonkVcache def", e))?;

        let mut prof_hits = 0u64;
        let mut def_hits = 0u64;
        for il in 0..n_layers {
            for eid in 0..n_exp {
                let c = skewed_counts[il * n_exp + eid];
                if vc_prof.lookup_tier(il, eid) == NemoChonkExpertTier::Vram {
                    prof_hits += c;
                }
                if vc_default.lookup_tier(il, eid) == NemoChonkExpertTier::Vram {
                    def_hits += c;
                }
            }
        }
        let prewarm_top_in_vram = vc_prof.lookup_tier(0, 0) == NemoChonkExpertTier::Vram
            && vc_prof.lookup_tier(0, 1) == NemoChonkExpertTier::Vram
            && vc_prof.lookup_tier(0, 2) == NemoChonkExpertTier::Vram
            && vc_prof.lookup_tier(1, 1) == NemoChonkExpertTier::Vram;
        let tier_monotone = if allow_optane_dax {
            vc_prof.lookup_tier(1, 0) == NemoChonkExpertTier::ZoneAR4
                && vc_prof.lookup_tier(1, 5) == NemoChonkExpertTier::OptaneDax
        } else {
            vc_prof.count_tiers().2 == 0
        };
        step += 1;
        stats.states_explored += 1;
        stats.transitions_checked += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            prewarm_top_in_vram
                && tier_monotone
                && prof_hits > def_hits
                && vc_prof.verify_invariants().is_ok(),
            "profile-prewarmed NemoChonkVcache places global top-ranked experts in VRAM, strictly improves hit rate over default, and respects tier monotonicity",
            || {
                format!(
                    "dax={allow_optane_dax} prof_hits={prof_hits} def_hits={def_hits} top={prewarm_top_in_vram} mono={tier_monotone}"
                )
            },
        )?;
        stats.checks_passed += 1;

        let mut promoted_cold = false;
        let mut total_swaps_completed = 0usize;
        for tick in 0..32usize {
            step += 1;
            stats.transitions_checked += 1;
            let il = tick & 1;
            let (cmds, dec) = vc_prof.record_step(il, &[4, 5], 20_000_000, 25, 64, true, 2, 0.75, 1.05);
            for cmd in cmds {
                vc_prof.complete_promotion(cmd);
                total_swaps_completed += 1;
            }
            vc_prof
                .verify_invariants()
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "vcache inv shift", e))?;
            let (nv, nz, no) = vc_prof.count_tiers();
            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                nv + nz + no == n_layers * n_exp
                    && nv <= 4
                    && (allow_optane_dax || no == 0)
                    && dec.mode == DaxThrottleMode::Nominal,
                "vcache maintains strict slot cap and tier conservation across every promotion step",
                || format!("tick={tick} tiers=({nv},{nz},{no}) dax={allow_optane_dax}"),
            )?;
            if vc_prof.lookup_tier(0, 4) == NemoChonkExpertTier::Vram
                || vc_prof.lookup_tier(0, 5) == NemoChonkExpertTier::Vram
                || vc_prof.lookup_tier(1, 4) == NemoChonkExpertTier::Vram
                || vc_prof.lookup_tier(1, 5) == NemoChonkExpertTier::Vram
            {
                promoted_cold = true;
            }
        }
        step += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            promoted_cold
                && total_swaps_completed > 0
                && vc_prof.swaps_total() == total_swaps_completed as u64
                && vc_prof.total_routing_samples() == 64,
            "vcache promotion is non-starving under workload phase shift and accurately tracks swaps & routing counts",
            || {
                format!(
                    "dax={allow_optane_dax} promoted={promoted_cold} swaps={} samples={}",
                    vc_prof.swaps_total(),
                    vc_prof.total_routing_samples()
                )
            },
        )?;
        stats.checks_passed += 2;

        vc_prof.set_deterministic(true);
        let swaps_before_det = vc_prof.swaps_total();
        let mut det_emitted = 0usize;
        for tick in 0..8usize {
            let (cmds, _) =
                vc_prof.record_step(tick & 1, &[2, 3], 10_000_000, 25, 64, true, 2, 0.75, 1.05);
            det_emitted += cmds.len();
        }
        vc_prof.set_deterministic(false);
        let (halt_cmds, halt_dec) =
            vc_prof.record_step(0, &[3, 4], 10_000_000, 25, OPTANE_HARD_TEMP_CAP_C - 1, true, 2, 0.75, 1.05);
        vc_prof
            .merge_routing_counts(&skewed_counts)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "merge_routing_counts", e))?;
        step += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            det_emitted == 0
                && vc_prof.swaps_total() == swaps_before_det
                && halt_cmds.is_empty()
                && halt_dec.mode == DaxThrottleMode::ThermalHalt
                && halt_dec.allowed_cold_experts == 0
                && !halt_dec.allow_bg_repack
                && vc_prof.cross_layer_swaps_total() <= vc_prof.swaps_total(),
            "deterministic mode freezes vcache swaps (0 emitted) and Optane >= 77 C halts all promotions & cold reads",
            || format!("det_emitted={det_emitted} halt_cmds={} dec={halt_dec:?}", halt_cmds.len()),
        )?;
        stats.checks_passed += 1;
    }

    Ok(stats)
}

fn run_bmc_adaptive_mtp_gate() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_nemochonk_adaptive_mtp_gate";
    let mut stats = BmcStats::default();
    let mut step = 0u64;

    let base_cfg = AdaptiveMtpConfig::default();
    let invalid_cfgs = [
        AdaptiveMtpConfig {
            max_depth: NEMOCHONK_MTP_MAX_DEPTH + 1,
            ..base_cfg
        },
        AdaptiveMtpConfig {
            high_entropy_nats: f32::NAN,
            ..base_cfg
        },
        AdaptiveMtpConfig {
            high_entropy_nats: f32::INFINITY,
            ..base_cfg
        },
        AdaptiveMtpConfig {
            wake_entropy_nats: -0.01,
            ..base_cfg
        },
        AdaptiveMtpConfig {
            wake_entropy_nats: 2.0,
            high_entropy_nats: 1.5,
            ..base_cfg
        },
        AdaptiveMtpConfig {
            cooldown_steps: 0,
            ..base_cfg
        },
        AdaptiveMtpConfig {
            cooldown_steps: 257,
            ..base_cfg
        },
        AdaptiveMtpConfig {
            wake_streak_required: 0,
            ..base_cfg
        },
        AdaptiveMtpConfig {
            wake_streak_required: 65,
            ..base_cfg
        },
        AdaptiveMtpConfig {
            min_roi_accept_rate: -0.05,
            ..base_cfg
        },
        AdaptiveMtpConfig {
            min_roi_accept_rate: 0.45,
            stepdown_accept_rate: 0.35,
            ..base_cfg
        },
        AdaptiveMtpConfig {
            stepdown_accept_rate: 0.65,
            stepup_accept_rate: 0.55,
            ..base_cfg
        },
        AdaptiveMtpConfig {
            stepup_accept_rate: 1.01,
            ..base_cfg
        },
        AdaptiveMtpConfig {
            ema_alpha: 0.0,
            ..base_cfg
        },
        AdaptiveMtpConfig {
            ema_alpha: 1.05,
            ..base_cfg
        },
        AdaptiveMtpConfig {
            ema_alpha: f32::NAN,
            ..base_cfg
        },
    ];
    for (ci, cfg) in invalid_cfgs.iter().enumerate() {
        step += 1;
        stats.states_explored += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            cfg.validate().is_err() && NemoChonkAdaptiveMtpGate::new(*cfg).is_err(),
            "AdaptiveMtpConfig rejects all invalid depth, entropy, cooldown, ROI, and alpha parameters",
            || format!("invalid_cfg[{ci}] accepted: {cfg:?}"),
        )?;
        stats.checks_passed += 1;
    }

    let mut disabled_gate = NemoChonkAdaptiveMtpGate::new(AdaptiveMtpConfig {
        max_depth: 0,
        ..base_cfg
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "disabled gate", e))?;
    disabled_gate.observe_decode_entropy(0.1);
    disabled_gate.observe_spec_outcome(3, 3, 0.1);
    let mut bypassed_gate = NemoChonkAdaptiveMtpGate::new(AdaptiveMtpConfig {
        enabled: false,
        ..base_cfg
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "bypassed gate", e))?;
    for _ in 0..8 {
        bypassed_gate.observe_spec_outcome(3, 0, 5.0);
        bypassed_gate.observe_decode_entropy(5.0);
    }
    step += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        disabled_gate.mode() == AdaptiveMtpMode::Disabled
            && disabled_gate.recommended_depth(3, false) == 0
            && disabled_gate.recommended_depth(3, true) == 0
            && disabled_gate.verify_invariants().is_ok()
            && bypassed_gate.recommended_depth(3, false) == 3
            && bypassed_gate.recommended_depth(2, false) == 2
            && bypassed_gate.verify_invariants().is_ok(),
        "AdaptiveMtpGate Disabled (max_depth=0) stays 0 and enabled=false always returns capped requested depth",
        || {
            format!(
                "disabled={:?} bypassed={:?}",
                disabled_gate.mode(),
                bypassed_gate.mode()
            )
        },
    )?;
    stats.checks_passed += 1;

    let bmc_cfg = AdaptiveMtpConfig {
        enabled: true,
        max_depth: NEMOCHONK_MTP_MAX_DEPTH,
        high_entropy_nats: 1.40,
        wake_entropy_nats: 0.70,
        cooldown_steps: 4,
        wake_streak_required: 2,
        min_roi_accept_rate: 0.24,
        stepdown_accept_rate: 0.40,
        stepup_accept_rate: 0.60,
        ema_alpha: 0.50,
    };

    type GateBfsKey = (u8, u8, u8, u8);
    let mode_tag = |m: AdaptiveMtpMode| -> (u8, u8) {
        match m {
            AdaptiveMtpMode::Disabled => (0, 0),
            AdaptiveMtpMode::Active { depth } => (1, depth as u8),
            AdaptiveMtpMode::Cooldown { remaining_steps } => (2, remaining_steps as u8),
        }
    };
    let gate_key = |g: &NemoChonkAdaptiveMtpGate| -> GateBfsKey {
        let (mt, mv) = mode_tag(g.mode());
        let eb = ((g.ema_entropy() * 2.0).round().clamp(0.0, 20.0)) as u8;
        let ab = ((g.ema_accept_rate() * 10.0).round().clamp(0.0, 10.0)) as u8;
        (mt, mv, eb, ab)
    };

    let init_gate = NemoChonkAdaptiveMtpGate::new(bmc_cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "init bmc gate", e))?;
    let mut visited: BTreeSet<GateBfsKey> = BTreeSet::new();
    let mut queue: VecDeque<(NemoChonkAdaptiveMtpGate, usize)> = VecDeque::new();
    visited.insert(gate_key(&init_gate));
    queue.push_back((init_gate, 0));

    let mut seen_d3_to_d2 = false;
    let mut seen_d2_to_d1 = false;
    let mut seen_low_roi_cd = false;
    let mut seen_high_ent_cd = false;
    let mut seen_early_wake = false;
    let mut seen_natural_drain = false;
    let mut seen_d1_to_d2 = false;
    let mut seen_d2_to_d3 = false;

    const MAX_GATE_STATES: usize = 200;
    const MAX_GATE_DEPTH: usize = 7;

    while let Some((cur, depth)) = queue.pop_front() {
        stats.states_explored += 1;
        cur.verify_invariants()
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "gate inv", e))?;
        for req in 0..=4usize {
            let rec_adapt = cur.recommended_depth(req, false);
            let rec_det = cur.recommended_depth(req, true);
            let cap = req.min(bmc_cfg.max_depth);
            let expected_adapt = match cur.mode() {
                AdaptiveMtpMode::Disabled | AdaptiveMtpMode::Cooldown { .. } => 0,
                AdaptiveMtpMode::Active { depth: d } => d.min(cap),
            };
            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                rec_adapt == expected_adapt && rec_det == cap,
                "recommended_depth respects Active/Cooldown/Disabled bounds and deterministic override",
                || format!("req={req} mode={:?} adapt={rec_adapt} det={rec_det}", cur.mode()),
            )?;
        }
        if depth >= MAX_GATE_DEPTH {
            continue;
        }

        let actions: [u8; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
        for &act in &actions {
            step += 1;
            stats.transitions_checked += 1;
            let mut next = cur.clone();
            let prev_mode = cur.mode();
            match act {
                0 => {
                    let d = next.recommended_depth(3, false).max(1);
                    next.observe_spec_outcome(d, 0, 0.30);
                }
                1 => {
                    let d = next.recommended_depth(3, false).max(1);
                    next.observe_spec_outcome(d, 1.min(d), 0.30);
                }
                2 => {
                    let d = next.recommended_depth(3, false).max(1);
                    next.observe_spec_outcome(d, d, 0.20);
                }
                3 => {
                    let d = next.recommended_depth(3, false).max(1);
                    next.observe_spec_outcome(d, d, 2.40);
                }
                4 => next.observe_decode_entropy(0.20),
                5 => next.observe_decode_entropy(2.40),
                6 => {
                    next.observe_decode_entropy(f32::NAN);
                    next.observe_decode_entropy(-2.0);
                    next.observe_decode_entropy(99.0);
                }
                _ => next.reset(),
            }
            next.verify_invariants()
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "next gate inv", e))?;
            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                next.ema_entropy().is_finite()
                    && next.ema_entropy() >= 0.0
                    && next.ema_entropy() <= 16.0
                    && next.ema_accept_rate().is_finite()
                    && (0.0..=1.0).contains(&next.ema_accept_rate()),
                "AdaptiveMtpGate preserves finite clamped EMA entropy [0,16] and accept rate [0,1] even on NaN/negative/huge entropy",
                || format!("act={act} ema_h={} ema_a={}", next.ema_entropy(), next.ema_accept_rate()),
            )?;
            let next_mode = next.mode();
            match (prev_mode, next_mode) {
                (AdaptiveMtpMode::Active { depth: 3 }, AdaptiveMtpMode::Active { depth: 2 }) => {
                    seen_d3_to_d2 = true;
                }
                (AdaptiveMtpMode::Active { depth: 2 }, AdaptiveMtpMode::Active { depth: 1 }) => {
                    seen_d2_to_d1 = true;
                }
                (AdaptiveMtpMode::Active { depth: 1 }, AdaptiveMtpMode::Active { depth: 2 }) => {
                    seen_d1_to_d2 = true;
                }
                (AdaptiveMtpMode::Active { depth: 2 }, AdaptiveMtpMode::Active { depth: 3 }) => {
                    seen_d2_to_d3 = true;
                }
                (AdaptiveMtpMode::Active { .. }, AdaptiveMtpMode::Cooldown { remaining_steps }) => {
                    if remaining_steps == bmc_cfg.cooldown_steps {
                        if act == 3 {
                            seen_high_ent_cd = true;
                        } else if act == 0 {
                            seen_low_roi_cd = true;
                        }
                    }
                }
                (AdaptiveMtpMode::Cooldown { remaining_steps }, AdaptiveMtpMode::Active { depth: wd }) => {
                    if remaining_steps > 1 && wd == 2 {
                        seen_early_wake = true;
                    }
                    if remaining_steps == 1 && wd == 1 {
                        seen_natural_drain = true;
                    }
                }
                _ => {}
            }
            stats.checks_passed += 1;

            if visited.len() < MAX_GATE_STATES {
                let k = gate_key(&next);
                if visited.insert(k) {
                    queue.push_back((next, depth + 1));
                }
            }
        }
    }

    let mut ladder = NemoChonkAdaptiveMtpGate::new(bmc_cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "ladder gate", e))?;
    for _ in 0..3 {
        ladder.observe_spec_outcome(3, 1, 0.30);
    }
    if ladder.mode() == (AdaptiveMtpMode::Active { depth: 2 }) {
        seen_d3_to_d2 = true;
    }
    for _ in 0..3 {
        ladder.observe_spec_outcome(2, 0, 0.30);
    }
    if ladder.mode() == (AdaptiveMtpMode::Active { depth: 1 }) {
        seen_d2_to_d1 = true;
    }
    for _ in 0..4 {
        ladder.observe_spec_outcome(1, 0, 0.30);
    }
    if ladder.mode() == (AdaptiveMtpMode::Cooldown { remaining_steps: 4 }) {
        seen_low_roi_cd = true;
    }
    ladder.observe_decode_entropy(0.20);
    ladder.observe_decode_entropy(0.20);
    if ladder.mode() == (AdaptiveMtpMode::Active { depth: 2 }) {
        seen_early_wake = true;
    }
    for _ in 0..2 {
        ladder.observe_spec_outcome(2, 2, 0.20);
    }
    if ladder.mode() == (AdaptiveMtpMode::Active { depth: 3 }) {
        seen_d2_to_d3 = true;
    }
    for _ in 0..2 {
        ladder.observe_spec_outcome(3, 3, 2.50);
    }
    if ladder.mode() == (AdaptiveMtpMode::Cooldown { remaining_steps: 4 }) {
        seen_high_ent_cd = true;
    }
    for _ in 0..4 {
        ladder.observe_decode_entropy(2.50);
    }
    if ladder.mode() == (AdaptiveMtpMode::Active { depth: 1 }) {
        seen_natural_drain = true;
    }
    for _ in 0..2 {
        ladder.observe_spec_outcome(1, 1, 0.10);
    }
    if ladder.mode() == (AdaptiveMtpMode::Active { depth: 2 }) {
        seen_d1_to_d2 = true;
    }
    ladder.verify_invariants()
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "ladder inv", e))?;
    step += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        seen_d3_to_d2
            && seen_d2_to_d1
            && seen_low_roi_cd
            && seen_high_ent_cd
            && seen_early_wake
            && seen_natural_drain
            && seen_d1_to_d2
            && seen_d2_to_d3
            && ladder.cooldown_entries() == 2
            && ladder.depth_adjustments() >= 5,
        "NemoChonkAdaptiveMtpGate covers full 3->2->1->0 ladder, high-entropy & low-ROI cooldowns, early wake, natural drain (zero deadlock), and 1->2->3 recovery",
        || {
            format!(
                "d32={seen_d3_to_d2} d21={seen_d2_to_d1} roi={seen_low_roi_cd} ent={seen_high_ent_cd} wake={seen_early_wake} drain={seen_natural_drain} d12={seen_d1_to_d2} d23={seen_d2_to_d3}"
            )
        },
    )?;
    stats.checks_passed += 1;

    let model = make_mini_bmc_model()
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "make_mini_bmc_model", e))?;
    let mut world_a = MiniSpecWorld::new(&model)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "world_a", e))?;
    world_a
        .step_committed(&model, 0)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "world_a seed", e))?;
    let mut gate_a = NemoChonkAdaptiveMtpGate::new(bmc_cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "gate_a", e))?;
    let mut depths_seen_a = Vec::new();
    let plan_a: [(usize, f32, u8); 9] = [
        (1, 0.30, 1),
        (0, 0.30, 0),
        (0, 0.30, 1),
        (0, 2.50, 0),
        (0, 2.50, 1),
        (0, 0.10, 0),
        (0, 0.10, 1),
        (0, 0.10, 0),
        (2, 0.10, 1),
    ];
    for (ti, &(acc_req, ent, bonus)) in plan_a.iter().enumerate() {
        step += 1;
        let rec_d = gate_a.recommended_depth(NEMOCHONK_MTP_MAX_DEPTH, false);
        depths_seen_a.push(rec_d);
        if rec_d == 0 {
            world_a
                .step_committed(&model, bonus)
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "world_a cd step", e))?;
            gate_a.observe_decode_entropy(ent);
        } else {
            let drafts: Vec<u8> = (0..rec_d).map(|j| ((ti + j) & 1) as u8).collect();
            world_a
                .propose(&model, &drafts)
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "world_a propose", e))?;
            let (acc, _, _) = world_a
                .commit_greedy(&model, acc_req.min(rec_d), bonus)
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "world_a commit", e))?;
            gate_a.observe_spec_outcome(rec_d, acc, ent);
        }
        gate_a
            .verify_invariants()
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "gate_a inv", e))?;
        world_a
            .ctrl
            .verify_invariants()
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "ctrl_a inv", e))?;
        world_a
            .kv
            .check_invariants()
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "kv_a inv", e))?;
    }

    let mut ref_a = MiniSpecWorld::new(&model)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "ref_a", e))?;
    for &tok in &world_a.committed {
        ref_a
            .step_committed(&model, tok)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "ref_a step", e))?;
    }
    let mtp_eq_a = match (&world_a.state.mtp_cache, &ref_a.state.mtp_cache) {
        (Some(a), Some(b)) => bit_exact_mqa_cache(a, b),
        _ => false,
    };
    step += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        depths_seen_a.contains(&3)
            && depths_seen_a.contains(&2)
            && depths_seen_a.contains(&0)
            && world_a.state.seq_len == ref_a.state.seq_len
            && world_a.state.mtp_seq_len == ref_a.state.mtp_seq_len
            && bit_exact_gdp_state(&world_a.state.gdp_states[0], &ref_a.state.gdp_states[0])
            && bit_exact_mqa_cache(&world_a.state.mqa_caches[0], &ref_a.state.mqa_caches[0])
            && mtp_eq_a
            && bit_exact_f32_slice(&world_a.last_h, &ref_a.last_h),
        "adaptive MTP trajectory (3 -> 2 -> 0 Cooldown -> 2 Early Wake) preserves exact greedy invariance vs draft=off",
        || format!("depths={depths_seen_a:?} len={}/{}", world_a.state.seq_len, ref_a.state.seq_len),
    )?;
    stats.checks_passed += 1;

    let mut world_b = MiniSpecWorld::new(&model)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "world_b", e))?;
    world_b
        .step_committed(&model, 1)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "world_b seed", e))?;
    let mut gate_b = NemoChonkAdaptiveMtpGate::new(AdaptiveMtpConfig {
        cooldown_steps: 2,
        ..bmc_cfg
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "gate_b", e))?;
    let mut depths_seen_b = Vec::new();
    let plan_b: [(usize, f32, u8); 10] = [
        (0, 2.50, 0),
        (0, 2.50, 1),
        (0, 2.50, 0),
        (0, 2.50, 1),
        (1, 0.10, 0),
        (1, 0.10, 1),
        (1, 0.10, 0),
        (1, 0.10, 1),
        (2, 0.10, 0),
        (2, 0.10, 1),
    ];
    for (ti, &(acc_req, ent, bonus)) in plan_b.iter().enumerate() {
        step += 1;
        let rec_d = gate_b.recommended_depth(NEMOCHONK_MTP_MAX_DEPTH, false);
        depths_seen_b.push(rec_d);
        if rec_d == 0 {
            world_b
                .step_committed(&model, bonus)
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "world_b cd step", e))?;
            gate_b.observe_decode_entropy(ent);
        } else {
            let drafts: Vec<u8> = (0..rec_d).map(|j| ((ti + j + 1) & 1) as u8).collect();
            world_b
                .propose(&model, &drafts)
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "world_b propose", e))?;
            let (acc, _, _) = world_b
                .commit_greedy(&model, acc_req.min(rec_d), bonus)
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "world_b commit", e))?;
            gate_b.observe_spec_outcome(rec_d, acc, ent);
        }
        if world_b.committed.len() >= 11 {
            break;
        }
    }
    let mut ref_b = MiniSpecWorld::new(&model)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "ref_b", e))?;
    for &tok in &world_b.committed {
        ref_b
            .step_committed(&model, tok)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "ref_b step", e))?;
    }
    let mtp_eq_b = match (&world_b.state.mtp_cache, &ref_b.state.mtp_cache) {
        (Some(a), Some(b)) => bit_exact_mqa_cache(a, b),
        _ => false,
    };
    step += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        depths_seen_b.contains(&3)
            && depths_seen_b.contains(&0)
            && depths_seen_b.contains(&1)
            && world_b.state.seq_len == ref_b.state.seq_len
            && world_b.state.mtp_seq_len == ref_b.state.mtp_seq_len
            && bit_exact_gdp_state(&world_b.state.gdp_states[0], &ref_b.state.gdp_states[0])
            && bit_exact_mqa_cache(&world_b.state.mqa_caches[0], &ref_b.state.mqa_caches[0])
            && mtp_eq_b
            && bit_exact_f32_slice(&world_b.last_h, &ref_b.last_h),
        "adaptive MTP natural cooldown drain (3 -> 0 -> 1 -> 2) preserves exact greedy invariance vs draft=off",
        || format!("depths={depths_seen_b:?} len={}/{}", world_b.state.seq_len, ref_b.state.seq_len),
    )?;
    stats.checks_passed += 1;

    Ok(stats)
}

fn make_bmc_mxfp4_raw(seed: u64, rows: usize, cols: usize) -> Vec<u8> {
    let nb = cols / QK_MXFP4;
    let total_blks = rows * nb;
    let mut out = vec![0u8; total_blks * BLOCK_MXFP4_BYTES];
    let mut x = seed ^ 0xA076_1D64_78BD_642F;
    for b in 0..total_blks {
        let off = b * BLOCK_MXFP4_BYTES;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        out[off] = 121u8.wrapping_add((v % 5) as u8);
        for j in 0..16 {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            out[off + 1 + j] = (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) as u8;
        }
    }
    out
}

fn run_bmc_optane_dax_direct_store() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_nemochonk_optane_dax_direct_store";
    let mut stats = BmcStats::default();
    let mut step = 0u64;

    let dl = 32usize;
    let fe = 32usize;
    let n_exp = 4usize;
    let mut all_up = Vec::new();
    let mut all_dn = Vec::new();
    let mut up_per = Vec::with_capacity(n_exp);
    let mut dn_per = Vec::with_capacity(n_exp);
    for eid in 0..n_exp {
        let u = make_bmc_mxfp4_raw(0x1000 + eid as u64, fe, dl);
        let d = make_bmc_mxfp4_raw(0x2000 + eid as u64, dl, fe);
        all_up.extend_from_slice(&u);
        all_dn.extend_from_slice(&d);
        up_per.push(u);
        dn_per.push(d);
    }

    let over_bw_cfg = DaxThrottleConfig {
        max_read_mb_per_s: OPTANE_DAX_MAX_READ_MB_PER_S + 1,
        ..default_dax_throttle_config()
    };
    let over_temp_cfg = DaxThrottleConfig {
        critical_temp_c: OPTANE_HARD_TEMP_CAP_C,
        ..default_dax_throttle_config()
    };
    let bad_bw = OptaneDaxDirectStore::from_raw_layers(
        1,
        vec![ColdDaxLayerInit {
            layer_idx: 0,
            n_expert: n_exp,
            latent_dim: dl,
            inter_dim: fe,
            all_up_raw: all_up.clone(),
            all_down_raw: all_dn.clone(),
        }],
        over_bw_cfg,
    )
    .is_err();
    let bad_temp = OptaneDaxDirectStore::from_raw_layers(
        1,
        vec![ColdDaxLayerInit {
            layer_idx: 0,
            n_expert: n_exp,
            latent_dim: dl,
            inter_dim: fe,
            all_up_raw: all_up.clone(),
            all_down_raw: all_dn.clone(),
        }],
        over_temp_cfg,
    )
    .is_err();
    let bad_layer = OptaneDaxDirectStore::from_raw_layers(
        1,
        vec![ColdDaxLayerInit {
            layer_idx: 2,
            n_expert: n_exp,
            latent_dim: dl,
            inter_dim: fe,
            all_up_raw: all_up.clone(),
            all_down_raw: all_dn.clone(),
        }],
        default_dax_throttle_config(),
    )
    .is_err();
    step += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        bad_bw && bad_temp && bad_layer,
        "OptaneDaxDirectStore rejects >11.0 GB/s cap, >=78 C critical cap, and out-of-range layer_idx",
        || format!("bad_bw={bad_bw} bad_temp={bad_temp} bad_layer={bad_layer}"),
    )?;
    stats.checks_passed += 1;

    let up_b = r4_matrix_bytes(fe, dl)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "r4_matrix_bytes", e))?;
    let dn_b = col_major_mxfp4_bytes(dl, fe)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "col_major_mxfp4_bytes", e))?;
    let arena_cap = n_exp * (up_b + dn_b + 256) + 4096;
    let mut full_arena = NemochonkCpuArena::new_indexed(arena_cap, 1, n_exp, false)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "full_arena", e))?;
    let mut half_arena = NemochonkCpuArena::new_indexed(arena_cap, 1, n_exp, false)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "half_arena", e))?;
    for eid in 0..n_exp {
        full_arena
            .insert_expert_mxfp4(0, eid, dl, fe, &up_per[eid], &dn_per[eid])
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "full insert", e))?;
        if eid % 2 == 0 {
            half_arena
                .insert_expert_mxfp4(0, eid, dl, fe, &up_per[eid], &dn_per[eid])
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "half insert", e))?;
        }
    }

    let dcfg = DaxThrottleConfig {
        window_epochs: 1,
        epoch_ms: 25,
        ..default_dax_throttle_config()
    };
    let mut store = OptaneDaxDirectStore::from_raw_layers(
        1,
        vec![ColdDaxLayerInit {
            layer_idx: 0,
            n_expert: n_exp,
            latent_dim: dl,
            inter_dim: fe,
            all_up_raw: all_up,
            all_down_raw: all_dn,
        }],
        dcfg,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "OptaneDaxDirectStore", e))?;

    let z_vals = det_weights_f32(2 * dl, 0x7777, 1.2);
    let sel_mixed: [(usize, f32); 4] = [(0, 0.35), (1, 0.25), (2, 0.25), (3, 0.15)];
    let sel_za_only: [(usize, f32); 2] = [(0, 0.6), (2, 0.4)];
    let batch_routes: [BatchExpertRoute; 6] = [
        BatchExpertRoute { token_idx: 0, slot_idx: 0, expert_id: 0, weight: 0.4 },
        BatchExpertRoute { token_idx: 0, slot_idx: 1, expert_id: 1, weight: 0.3 },
        BatchExpertRoute { token_idx: 0, slot_idx: 2, expert_id: 3, weight: 0.3 },
        BatchExpertRoute { token_idx: 1, slot_idx: 0, expert_id: 2, weight: 0.5 },
        BatchExpertRoute { token_idx: 1, slot_idx: 1, expert_id: 1, weight: 0.3 },
        BatchExpertRoute { token_idx: 1, slot_idx: 2, expert_id: 0, weight: 0.2 },
    ];
    let disp = NemochonkCpuMoeDispatcher::new(CpuMoePrecision::ExactF32, NEMOCHONK_RELU2_TANH_CLAMP);
    let mut sc = CpuMoeScratch::new(dl, fe, 4)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "CpuMoeScratch", e))?;
    let mut bsc = CpuMoeBatchScratch::new(dl, fe, 2, 6)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "CpuMoeBatchScratch", e))?;

    let mut ref_m1 = vec![0.0f32; dl];
    let _ = disp
        .dispatch_m1(&full_arena, 0, &z_vals[..dl], &sel_mixed, &mut ref_m1, false, &mut sc, None)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "ref_m1", e))?;
    let mut ref_bg = vec![0.0f32; 2 * dl];
    let _ = disp
        .dispatch_batch_grouped(
            &full_arena,
            0,
            &z_vals,
            2,
            &batch_routes,
            &mut ref_bg,
            false,
            &mut bsc,
            None,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "ref_bg", e))?;

    let epoch_seq: [(u64, u32, i32, bool, DaxThrottleMode); 11] = [
        (200_000_000, 25, 62, true, DaxThrottleMode::Nominal),
        (275_000_000, 25, 65, true, DaxThrottleMode::Nominal),
        (275_000_001, 25, 65, true, DaxThrottleMode::BandwidthPaced),
        (350_000_000, 25, 68, true, DaxThrottleMode::BandwidthPaced),
        (100_000_000, 25, 72, true, DaxThrottleMode::ThermalThrottled),
        (100_000_000, 25, 70, true, DaxThrottleMode::ThermalThrottled),
        (100_000_000, 25, 77, true, DaxThrottleMode::ThermalHalt),
        (100_000_000, 25, 70, true, DaxThrottleMode::ThermalThrottled),
        (100_000_000, 25, 68, true, DaxThrottleMode::Nominal),
        (100_000_000, 25, 55, false, DaxThrottleMode::ThermalHalt),
        (100_000_000, 25, 60, true, DaxThrottleMode::Nominal),
    ];

    for (ei, &(bytes_read, elapsed_ms, temp_c, media_ok, exp_mode)) in epoch_seq.iter().enumerate() {
        step += 1;
        stats.states_explored += 1;
        stats.transitions_checked += 1;

        let dec = store.observe_epoch(bytes_read, elapsed_ms, temp_c, media_ok);
        let halted = store.is_thermal_halted();
        let dec_now = store.decide_now();

        let bw_cap_ok = dec.window_read_mb_per_s <= OPTANE_DAX_MAX_READ_MB_PER_S
            || dec.mode != DaxThrottleMode::Nominal;
        let pace_ok = match dec.mode {
            DaxThrottleMode::Nominal => dec.pace_delay_us == 0 && dec.allowed_cold_experts == dcfg.max_cold_experts_nominal,
            DaxThrottleMode::BandwidthPaced => {
                dec.pace_delay_us > 0
                    && dec.allowed_cold_experts == dcfg.max_cold_experts_paced
                    && !dec.allow_bg_repack
            }
            DaxThrottleMode::ThermalThrottled => {
                dec.allowed_cold_experts == dcfg.max_cold_experts_thermal && !dec.allow_bg_repack
            }
            DaxThrottleMode::ThermalHalt => {
                dec.allowed_cold_experts == 0 && !dec.allow_bg_repack
            }
        };

        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            dec == dec_now
                && dec.mode == exp_mode
                && halted == (exp_mode == DaxThrottleMode::ThermalHalt)
                && store.zone_b_spill_bytes() == 0
                && half_arena.zone_b_spill_bytes() == 0
                && bw_cap_ok
                && pace_ok,
            "OptaneDaxDirectStore + DaxThermalThrottle enforce exact 11.0 GB/s cap, <78 C thermal halt, hysteresis, media fault halt, and 0 Zone-B spill",
            || format!("ei={ei} temp={temp_c} media={media_ok} dec={dec:?} exp={exp_mode:?}"),
        )?;

        if halted {
            let mut y_refused = vec![0.0f32; dl];
            let m1_err = disp
                .dispatch_m1_tiered(
                    Some(&half_arena),
                    Some(&store),
                    0,
                    &z_vals[..dl],
                    &sel_mixed,
                    &mut y_refused,
                    false,
                    &mut sc,
                    None,
                )
                .is_err();
            let mut y_za = vec![0.0f32; dl];
            let za_st = disp
                .dispatch_m1_tiered(
                    Some(&half_arena),
                    Some(&store),
                    0,
                    &z_vals[..dl],
                    &sel_za_only,
                    &mut y_za,
                    false,
                    &mut sc,
                    None,
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "za_only on halt", e))?;
            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                store.get_expert_checked(0, 1).is_err()
                    && m1_err
                    && za_st.zone_a_experts == 2
                    && za_st.optane_hits == 0,
                "during ThermalHalt, cold Optane reads are strictly refused while Zone-A experts still execute cleanly",
                || format!("ei={ei} m1_err={m1_err} za_st={za_st:?}"),
            )?;
        } else {
            let hits_pre = store.total_optane_hits();
            let bytes_pre = store.total_optane_bytes_read();
            let mut y_m1 = vec![0.0f32; dl];
            let st_m1 = disp
                .dispatch_m1_tiered(
                    Some(&half_arena),
                    Some(&store),
                    0,
                    &z_vals[..dl],
                    &sel_mixed,
                    &mut y_m1,
                    false,
                    &mut sc,
                    None,
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "tiered m1", e))?;
            let mut y_bg = vec![0.0f32; 2 * dl];
            let st_bg = disp
                .dispatch_batch_grouped_tiered(
                    Some(&half_arena),
                    Some(&store),
                    0,
                    &z_vals,
                    2,
                    &batch_routes,
                    &mut y_bg,
                    false,
                    &mut bsc,
                    None,
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "tiered bg", e))?;
            let hits_added = store.total_optane_hits() - hits_pre;
            let bytes_added = store.total_optane_bytes_read() - bytes_pre;
            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                bit_exact_f32_slice(&y_m1, &ref_m1)
                    && bit_exact_f32_slice(&y_bg, &ref_bg)
                    && st_m1.zone_a_experts == 2
                    && st_m1.optane_hits == 2
                    && st_bg.zone_a_experts == 3
                    && st_bg.optane_hits == 3
                    && hits_added == 5
                    && bytes_added == (st_m1.optane_bytes_read + st_bg.optane_bytes_read) as u64,
                "healthy 3-tier OptaneDaxDirectStore mixed dispatch matches ZoneAR4 bit-exact with exact hit & byte conservation",
                || format!("ei={ei} hits_added={hits_added} bytes_added={bytes_added}"),
            )?;
        }
        stats.checks_passed += 2;
    }

    Ok(stats)
}

fn run_bmc_miss_coexec() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_nemochonk_miss_coexec";
    let mut stats = BmcStats::default();
    let mut step = 0u64;

    let bad_cfgs = [
        MissCoexecConfig {
            max_gpu_fraction: -0.01,
            ..MissCoexecConfig::default()
        },
        MissCoexecConfig {
            max_gpu_fraction: 1.01,
            ..MissCoexecConfig::default()
        },
        MissCoexecConfig {
            max_gpu_fraction: f64::NAN,
            ..MissCoexecConfig::default()
        },
        MissCoexecConfig {
            cpu_sparse_read_ratio: 0.0,
            ..MissCoexecConfig::default()
        },
        MissCoexecConfig {
            cpu_sparse_read_ratio: 2.5,
            ..MissCoexecConfig::default()
        },
        MissCoexecConfig {
            cpu_sparse_read_ratio: f64::INFINITY,
            ..MissCoexecConfig::default()
        },
        MissCoexecConfig {
            pcie_launch_overhead_us: -1.0,
            ..MissCoexecConfig::default()
        },
        MissCoexecConfig {
            mixer_overlap_us: -0.5,
            ..MissCoexecConfig::default()
        },
    ];
    for bc in &bad_cfgs {
        step += 1;
        stats.transitions_checked += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            bc.validate().is_err()
                && plan_miss_coexec_with_config(16, 12.0, 50.0, 3_342_336, bc).is_err(),
            "malformed MissCoexecConfig fails validate() and plan_miss_coexec_with_config explicitly",
            || format!("cfg={bc:?}"),
        )?;
        stats.checks_passed += 1;
    }

    let expert_bytes = 3_342_336usize;
    let pcie_grid = [0.0f64, 4.0, 8.0, 11.5, 16.0, 24.0, f64::NAN, -5.0];
    let cpu_grid = [0.0f64, 20.0, 45.0, 70.0, 110.0, f64::INFINITY, -10.0];
    let miss_grid = [0usize, 1, 2, 3, 4, 5, 8, 10, 16, 32, 64, 128];
    let def_cfg = MissCoexecConfig::default();

    for &nm in &miss_grid {
        for &p in &pcie_grid {
            for &c in &cpu_grid {
                let d1 = plan_miss_coexec(nm, p, c, expert_bytes);
                let d2 = plan_miss_coexec(nm, p, c, expert_bytes);
                let d_cfg = plan_miss_coexec_with_config(nm, p, c, expert_bytes, &def_cfg)
                    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "plan_with_cfg", e))?;
                step += 1;
                stats.states_explored += 1;
                stats.transitions_checked += 1;

                let p_clean = if p.is_finite() && p > 0.0 { p } else { 0.0 };
                let c_clean = if c.is_finite() && c > 0.0 { c } else { 0.0 };
                let exp_q = if p_clean + c_clean > 0.0 {
                    (p_clean / (p_clean + c_clean)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let max_gpu_ok = if nm == 0 || p_clean == 0.0 || (c_clean > 0.0 && nm < def_cfg.min_misses_for_coexec) {
                    d1.n_gpu == 0
                } else if c_clean == 0.0 {
                    d1.n_gpu == nm
                } else {
                    d1.n_gpu <= ((nm as f64) * def_cfg.max_gpu_fraction).floor() as usize
                };
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    d1 == d2
                        && d1 == d_cfg
                        && d1.verify_invariants().is_ok()
                        && d1.n_cpu + d1.n_gpu == nm
                        && (d1.q_star - exp_q).abs() <= 1e-12
                        && max_gpu_ok,
                    "plan_miss_coexec satisfies exact conservation, q*=p/(p+c), determinism, and GPU cap across all grids",
                    || format!("nm={nm} p={p} c={c} d={d1:?} exp_q={exp_q}"),
                )?;
                stats.checks_passed += 1;
            }
        }
    }

    let pos_pcie = [2.0f64, 6.0, 11.5, 18.0, 32.0, 64.0];
    let pos_cpu = [15.0f64, 30.0, 50.0, 80.0, 140.0];
    for &nm in &[4usize, 10, 24, 64] {
        for &c in &pos_cpu {
            let mut prev_gpu = 0usize;
            let mut prev_q = 0.0f64;
            for &p in &pos_pcie {
                let d = plan_miss_coexec(nm, p, c, expert_bytes);
                step += 1;
                stats.transitions_checked += 1;
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    d.n_gpu >= prev_gpu && d.q_star >= prev_q - 1e-12,
                    "plan_miss_coexec n_gpu and q_star are monotonically non-decreasing in pcie_eff_gb_s",
                    || format!("nm={nm} c={c} p={p} prev_gpu={prev_gpu} cur={}", d.n_gpu),
                )?;
                prev_gpu = d.n_gpu;
                prev_q = d.q_star;
                stats.checks_passed += 1;
            }
        }
        for &p in &pos_pcie {
            let mut prev_gpu = usize::MAX;
            let mut prev_q = 1.0f64;
            for &c in &pos_cpu {
                let d = plan_miss_coexec(nm, p, c, expert_bytes);
                step += 1;
                stats.transitions_checked += 1;
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    d.n_gpu <= prev_gpu && d.q_star <= prev_q + 1e-12,
                    "plan_miss_coexec n_gpu and q_star are monotonically non-increasing in cpu_eff_gb_s",
                    || format!("nm={nm} p={p} c={c} prev_gpu={prev_gpu} cur={}", d.n_gpu),
                )?;
                prev_gpu = d.n_gpu;
                prev_q = d.q_star;
                stats.checks_passed += 1;
            }
        }
    }

    let counts = [
        (7usize, 2usize),
        (2, 9),
        (5, 9),
        (1, 1),
        (9, 4),
        (3, 6),
        (8, 4),
        (0, 12),
    ];
    for &n_gpu_req in &[0usize, 1, 3, 5, 8, 12] {
        let dec = MissCoexecDecision {
            n_misses: counts.len(),
            n_cpu: counts.len().saturating_sub(n_gpu_req.min(counts.len())),
            n_gpu: n_gpu_req.min(counts.len()),
            q_star: 0.25,
            est_cpu_us: 10.0,
            est_gpu_us: 10.0,
            est_makespan_us: 10.0,
        };
        let (gpu_eids, cpu_eids) = split_miss_experts_by_multiplicity(&counts, &dec);
        let (gpu_eids2, cpu_eids2) = split_miss_experts_by_multiplicity(&counts, &dec);
        let count_of = |eid: usize| counts.iter().find(|&&(e, _)| e == eid).map_or(0, |&(_, m)| m);
        let min_gpu = gpu_eids.iter().map(|&e| count_of(e)).min().unwrap_or(usize::MAX);
        let max_cpu = cpu_eids.iter().map(|&e| count_of(e)).max().unwrap_or(0);
        let all_set: BTreeSet<usize> = gpu_eids.iter().chain(cpu_eids.iter()).copied().collect();
        let exp_set: BTreeSet<usize> = counts.iter().map(|&(e, _)| e).collect();
        step += 1;
        stats.transitions_checked += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            gpu_eids == gpu_eids2
                && cpu_eids == cpu_eids2
                && gpu_eids.len() == dec.n_gpu
                && cpu_eids.len() == dec.n_cpu
                && gpu_eids.len() + cpu_eids.len() == counts.len()
                && all_set == exp_set
                && min_gpu >= max_cpu,
            "split_miss_experts_by_multiplicity deterministically partitions highest-multiplicity misses to GPU",
            || format!("gpu={gpu_eids:?} cpu={cpu_eids:?}"),
        )?;
        stats.checks_passed += 1;
    }

    Ok(stats)
}

fn make_bmc_tensor_spec(name: &str, ty: GgmlType, dims: &[u64]) -> NemoChonkTensorSpec {
    let nelems: usize = dims.iter().map(|&d| d as usize).product();
    let nbytes = ty.nbytes(nelems).unwrap_or(0);
    NemoChonkTensorSpec {
        name: name.to_string(),
        ty,
        nbytes,
        dims: dims.to_vec(),
    }
}

fn build_bmc_tensor_map_for_cfg(
    cfg: &NemoChonkConfig,
    trunk_ty: GgmlType,
    shexp_ff: usize,
) -> NemoChonkTensorMap {
    let d = cfg.n_embd as u64;
    let v = cfg.vocab_size as u64;
    let s = cfg.wide_stream_count as u64;
    let token_embd = make_bmc_tensor_spec("token_embd.weight", trunk_ty, &[d, v]);
    let output = make_bmc_tensor_spec("output.weight", trunk_ty, &[d, v]);
    let output_norm = make_bmc_tensor_spec("output_norm.weight", GgmlType::F32, &[d]);
    let hc_head_read = make_bmc_tensor_spec("hc_head_read.weight", GgmlType::F32, &[s]);

    let token_embd_bytes = token_embd.nbytes;
    let output_bytes = output
        .nbytes
        .saturating_add(output_norm.nbytes)
        .saturating_add(hc_head_read.nbytes);
    let mut trunk_dense_bytes = 0usize;
    let mut mtp_dense_bytes = 0usize;
    let mut total_routed_bytes = 0usize;
    let mut total_tensor_count = 4usize;
    let mut layers = Vec::with_capacity(cfg.block_count());

    for il in 0..cfg.block_count() {
        let is_mtp = il >= cfg.n_layer;
        let mut layer_dense_bytes = 0usize;
        let attn_norm = make_bmc_tensor_spec(&format!("blk.{il}.attn_norm.weight"), GgmlType::F32, &[d]);
        layer_dense_bytes = layer_dense_bytes.saturating_add(attn_norm.nbytes);
        total_tensor_count += 1;

        let control = if is_mtp {
            let nextn_eh_proj = make_bmc_tensor_spec(
                &format!("blk.{il}.nextn.eh_proj.weight"),
                trunk_ty,
                &[d * 2, d],
            );
            let nextn_enorm =
                make_bmc_tensor_spec(&format!("blk.{il}.nextn.enorm.weight"), GgmlType::F32, &[d]);
            let nextn_hnorm =
                make_bmc_tensor_spec(&format!("blk.{il}.nextn.hnorm.weight"), GgmlType::F32, &[d]);
            let nextn_shared_head_norm = make_bmc_tensor_spec(
                &format!("blk.{il}.nextn.shared_head_norm.weight"),
                GgmlType::F32,
                &[d],
            );
            layer_dense_bytes = layer_dense_bytes
                .saturating_add(nextn_eh_proj.nbytes)
                .saturating_add(nextn_enorm.nbytes)
                .saturating_add(nextn_hnorm.nbytes)
                .saturating_add(nextn_shared_head_norm.nbytes);
            total_tensor_count += 4;
            NemoChonkBlockControlTensors::Mtp {
                nextn_eh_proj,
                nextn_enorm,
                nextn_hnorm,
                nextn_shared_head_norm,
            }
        } else {
            let hc_attn_read =
                make_bmc_tensor_spec(&format!("blk.{il}.hc_attn_read.weight"), GgmlType::F32, &[s]);
            let hc_attn_write = make_bmc_tensor_spec(
                &format!("blk.{il}.hc_attn_write.weight"),
                GgmlType::F32,
                &[s],
            );
            let hc_attn_mix = make_bmc_tensor_spec(
                &format!("blk.{il}.hc_attn_mix.weight"),
                GgmlType::F32,
                &[s, s],
            );
            layer_dense_bytes = layer_dense_bytes
                .saturating_add(hc_attn_read.nbytes)
                .saturating_add(hc_attn_write.nbytes)
                .saturating_add(hc_attn_mix.nbytes);
            total_tensor_count += 3;
            let hc_ffn = if cfg.is_ffn_none_layer(il) {
                None
            } else {
                let r = make_bmc_tensor_spec(
                    &format!("blk.{il}.hc_ffn_read.weight"),
                    GgmlType::F32,
                    &[s],
                );
                let w = make_bmc_tensor_spec(
                    &format!("blk.{il}.hc_ffn_write.weight"),
                    GgmlType::F32,
                    &[s],
                );
                let m = make_bmc_tensor_spec(
                    &format!("blk.{il}.hc_ffn_mix.weight"),
                    GgmlType::F32,
                    &[s, s],
                );
                layer_dense_bytes = layer_dense_bytes
                    .saturating_add(r.nbytes)
                    .saturating_add(w.nbytes)
                    .saturating_add(m.nbytes);
                total_tensor_count += 3;
                Some(NemoChonkWideResFfnTensors {
                    hc_ffn_read: r,
                    hc_ffn_write: w,
                    hc_ffn_mix: m,
                })
            };
            let hc_moe_read = if cfg.is_moe_layer(il) {
                let t = make_bmc_tensor_spec(
                    &format!("blk.{il}.hc_moe_read.weight"),
                    GgmlType::F32,
                    &[s],
                );
                layer_dense_bytes = layer_dense_bytes.saturating_add(t.nbytes);
                total_tensor_count += 1;
                Some(t)
            } else {
                None
            };
            NemoChonkBlockControlTensors::Trunk {
                hc_attn_read,
                hc_attn_write,
                hc_attn_mix,
                hc_ffn,
                hc_moe_read,
            }
        };

        let mixer = if cfg.is_gdp_layer(il) {
            let qd = cfg.gdp_q_dim() as u64;
            let kd = cfg.gdp_k_dim() as u64;
            let vd = cfg.gdp_v_dim() as u64;
            let inner = cfg.ssm_inner_size as u64;
            let grp = cfg.ssm_group_count as u64;
            let attn_q =
                make_bmc_tensor_spec(&format!("blk.{il}.attn_q.weight"), trunk_ty, &[d, qd]);
            let attn_k =
                make_bmc_tensor_spec(&format!("blk.{il}.attn_k.weight"), trunk_ty, &[d, kd]);
            let attn_v =
                make_bmc_tensor_spec(&format!("blk.{il}.attn_v.weight"), trunk_ty, &[d, vd]);
            let attn_output = make_bmc_tensor_spec(
                &format!("blk.{il}.attn_output.weight"),
                trunk_ty,
                &[inner, d],
            );
            let attn_gate = make_bmc_tensor_spec(
                &format!("blk.{il}.attn_gate.weight"),
                trunk_ty,
                &[d, inner],
            );
            let ssm_conv1d = make_bmc_tensor_spec(
                &format!("blk.{il}.ssm_conv1d.weight"),
                GgmlType::F32,
                &[cfg.ssm_conv_kernel as u64, cfg.gdp_conv_channels() as u64],
            );
            let ssm_alpha = make_bmc_tensor_spec(
                &format!("blk.{il}.ssm_alpha.weight"),
                GgmlType::BF16,
                &[d, grp],
            );
            let ssm_beta = make_bmc_tensor_spec(
                &format!("blk.{il}.ssm_beta.weight"),
                GgmlType::BF16,
                &[d, grp * (cfg.ssm_num_householder as u64)],
            );
            let ssm_a =
                make_bmc_tensor_spec(&format!("blk.{il}.ssm_a.weight"), GgmlType::F32, &[grp]);
            let ssm_dt_bias =
                make_bmc_tensor_spec(&format!("blk.{il}.ssm_dt.bias"), GgmlType::F32, &[grp]);
            let ssm_norm = make_bmc_tensor_spec(
                &format!("blk.{il}.ssm_norm.weight"),
                GgmlType::F32,
                &[cfg.gdp_v_head_dim() as u64],
            );
            layer_dense_bytes = layer_dense_bytes
                .saturating_add(attn_q.nbytes)
                .saturating_add(attn_k.nbytes)
                .saturating_add(attn_v.nbytes)
                .saturating_add(attn_output.nbytes)
                .saturating_add(attn_gate.nbytes)
                .saturating_add(ssm_conv1d.nbytes)
                .saturating_add(ssm_alpha.nbytes)
                .saturating_add(ssm_beta.nbytes)
                .saturating_add(ssm_a.nbytes)
                .saturating_add(ssm_dt_bias.nbytes)
                .saturating_add(ssm_norm.nbytes);
            total_tensor_count += 11;
            NemoChonkMixerTensors::Gdp {
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                attn_gate,
                ssm_conv1d,
                ssm_alpha,
                ssm_beta,
                ssm_a,
                ssm_dt_bias,
                ssm_norm,
            }
        } else {
            let nkv = cfg.n_head_kv_per_layer[il] as u64;
            let qd = (cfg.n_head * cfg.head_dim) as u64;
            let kd = nkv * (cfg.head_dim as u64);
            let vd = nkv * (cfg.value_head_dim as u64);
            let idxd = cfg.indexer_head_dim as u64;
            let idxh = cfg.indexer_n_head as u64;
            let attn_q =
                make_bmc_tensor_spec(&format!("blk.{il}.attn_q.weight"), trunk_ty, &[d, qd]);
            let attn_k =
                make_bmc_tensor_spec(&format!("blk.{il}.attn_k.weight"), trunk_ty, &[d, kd]);
            let attn_v =
                make_bmc_tensor_spec(&format!("blk.{il}.attn_v.weight"), trunk_ty, &[d, vd]);
            let attn_output =
                make_bmc_tensor_spec(&format!("blk.{il}.attn_output.weight"), trunk_ty, &[qd, d]);
            let idx_q_norm_w = make_bmc_tensor_spec(
                &format!("blk.{il}.indexer.q_norm.weight"),
                GgmlType::F32,
                &[idxd],
            );
            let idx_q_norm_b = make_bmc_tensor_spec(
                &format!("blk.{il}.indexer.q_norm.bias"),
                GgmlType::F32,
                &[idxd],
            );
            let idx_k_norm_w = make_bmc_tensor_spec(
                &format!("blk.{il}.indexer.k_norm.weight"),
                GgmlType::F32,
                &[idxd],
            );
            let idx_k_norm_b = make_bmc_tensor_spec(
                &format!("blk.{il}.indexer.k_norm.bias"),
                GgmlType::F32,
                &[idxd],
            );
            let idx_attn_q_b = make_bmc_tensor_spec(
                &format!("blk.{il}.indexer.attn_q_b.weight"),
                trunk_ty,
                &[d, idxh * idxd],
            );
            let idx_attn_k = make_bmc_tensor_spec(
                &format!("blk.{il}.indexer.attn_k.weight"),
                trunk_ty,
                &[d, idxd],
            );
            let idx_proj = make_bmc_tensor_spec(
                &format!("blk.{il}.indexer.proj.weight"),
                GgmlType::BF16,
                &[d, idxh],
            );
            layer_dense_bytes = layer_dense_bytes
                .saturating_add(attn_q.nbytes)
                .saturating_add(attn_k.nbytes)
                .saturating_add(attn_v.nbytes)
                .saturating_add(attn_output.nbytes)
                .saturating_add(idx_q_norm_w.nbytes)
                .saturating_add(idx_q_norm_b.nbytes)
                .saturating_add(idx_k_norm_w.nbytes)
                .saturating_add(idx_k_norm_b.nbytes)
                .saturating_add(idx_attn_q_b.nbytes)
                .saturating_add(idx_attn_k.nbytes)
                .saturating_add(idx_proj.nbytes);
            total_tensor_count += 11;
            NemoChonkMixerTensors::MqaDsa {
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                idx_q_norm_w,
                idx_q_norm_b,
                idx_k_norm_w,
                idx_k_norm_b,
                idx_attn_q_b,
                idx_attn_k,
                idx_proj,
            }
        };

        let ffn = if cfg.is_ffn_none_layer(il) {
            NemoChonkFfnTensors::None
        } else if cfg.is_dense_layer(il) {
            let inter = cfg.feed_forward_length[il] as u64;
            let ffn_norm =
                make_bmc_tensor_spec(&format!("blk.{il}.ffn_norm.weight"), GgmlType::F32, &[d]);
            let ffn_up =
                make_bmc_tensor_spec(&format!("blk.{il}.ffn_up.weight"), trunk_ty, &[d, inter]);
            let ffn_down =
                make_bmc_tensor_spec(&format!("blk.{il}.ffn_down.weight"), trunk_ty, &[inter, d]);
            layer_dense_bytes = layer_dense_bytes
                .saturating_add(ffn_norm.nbytes)
                .saturating_add(ffn_up.nbytes)
                .saturating_add(ffn_down.nbytes);
            total_tensor_count += 3;
            NemoChonkFfnTensors::Dense {
                ffn_norm,
                ffn_up,
                ffn_down,
            }
        } else {
            let lat = cfg.moe_latent_size as u64;
            let exp_ff = cfg.expert_feed_forward_length[il] as u64;
            let nexp = cfg.n_expert as u64;
            let sh = shexp_ff as u64;
            let ffn_norm =
                make_bmc_tensor_spec(&format!("blk.{il}.ffn_norm.weight"), GgmlType::F32, &[d]);
            let ffn_pre_exp_norm = if !is_mtp || cfg.mtp_has_shortcut {
                let t = make_bmc_tensor_spec(
                    &format!("blk.{il}.ffn_pre_exp_norm.weight"),
                    GgmlType::F32,
                    &[d],
                );
                layer_dense_bytes = layer_dense_bytes.saturating_add(t.nbytes);
                total_tensor_count += 1;
                Some(t)
            } else {
                None
            };
            let ffn_gate_inp = make_bmc_tensor_spec(
                &format!("blk.{il}.ffn_gate_inp.weight"),
                GgmlType::F32,
                &[d, nexp],
            );
            let exp_probs_b = make_bmc_tensor_spec(
                &format!("blk.{il}.exp_probs_b.bias"),
                GgmlType::F32,
                &[nexp],
            );
            let ffn_latent_down = make_bmc_tensor_spec(
                &format!("blk.{il}.ffn_latent_down.weight"),
                trunk_ty,
                &[d, lat],
            );
            let ffn_latent_up = make_bmc_tensor_spec(
                &format!("blk.{il}.ffn_latent_up.weight"),
                trunk_ty,
                &[lat, d],
            );
            let ffn_routed_norm = make_bmc_tensor_spec(
                &format!("blk.{il}.ffn_routed_norm.weight"),
                GgmlType::F32,
                &[d],
            );
            let ffn_up_exps = make_bmc_tensor_spec(
                &format!("blk.{il}.ffn_up_exps.weight"),
                GgmlType::MXFP4,
                &[lat, exp_ff, nexp],
            );
            let ffn_down_exps = make_bmc_tensor_spec(
                &format!("blk.{il}.ffn_down_exps.weight"),
                GgmlType::MXFP4,
                &[exp_ff, lat, nexp],
            );
            let ffn_up_shexp = make_bmc_tensor_spec(
                &format!("blk.{il}.ffn_up_shexp.weight"),
                trunk_ty,
                &[d, sh],
            );
            let ffn_down_shexp = make_bmc_tensor_spec(
                &format!("blk.{il}.ffn_down_shexp.weight"),
                trunk_ty,
                &[sh, d],
            );
            layer_dense_bytes = layer_dense_bytes
                .saturating_add(ffn_norm.nbytes)
                .saturating_add(ffn_gate_inp.nbytes)
                .saturating_add(exp_probs_b.nbytes)
                .saturating_add(ffn_latent_down.nbytes)
                .saturating_add(ffn_latent_up.nbytes)
                .saturating_add(ffn_routed_norm.nbytes)
                .saturating_add(ffn_up_shexp.nbytes)
                .saturating_add(ffn_down_shexp.nbytes);
            total_routed_bytes = total_routed_bytes
                .saturating_add(ffn_up_exps.nbytes)
                .saturating_add(ffn_down_exps.nbytes);
            total_tensor_count += 10;
            NemoChonkFfnTensors::LatentMoE {
                ffn_norm,
                ffn_pre_exp_norm,
                ffn_gate_inp,
                exp_probs_b,
                ffn_latent_down,
                ffn_latent_up,
                ffn_routed_norm,
                ffn_up_exps,
                ffn_down_exps,
                ffn_up_shexp,
                ffn_down_shexp,
            }
        };

        if is_mtp {
            mtp_dense_bytes = mtp_dense_bytes.saturating_add(layer_dense_bytes);
        } else {
            trunk_dense_bytes = trunk_dense_bytes.saturating_add(layer_dense_bytes);
        }
        layers.push(NemoChonkLayerTensors {
            layer: il,
            attn_norm,
            control,
            mixer,
            ffn,
        });
    }

    let total_vram_dense_bytes = output_bytes
        .saturating_add(trunk_dense_bytes)
        .saturating_add(mtp_dense_bytes);
    NemoChonkTensorMap {
        token_embd,
        output,
        output_norm,
        hc_head_read,
        layers,
        token_embd_bytes,
        output_bytes,
        trunk_dense_bytes,
        mtp_dense_bytes,
        total_vram_dense_bytes,
        total_routed_bytes,
        total_tensor_count,
    }
}

fn run_bmc_vcache_borrow_span_scoped() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_nemochonk_vcache_borrow_span_scoped";
    let mut stats = BmcStats::default();
    let mut step = 0u64;

    let def_sp = SpanPrefillConfig::default();
    step += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        DEFAULT_SPAN_BORROW_SLOTS == 4
            && def_sp.borrow_slots == 4
            && def_sp.validate().is_ok(),
        "SpanPrefillConfig pins DEFAULT_SPAN_BORROW_SLOTS == 4",
        || format!("def_sp={def_sp:?}"),
    )?;
    stats.checks_passed += 1;

    let n_moe = 4usize;
    let n_exp = 8usize;
    let stride = 1024usize;
    let strides = vec![stride; n_moe];
    let vcache = NemoChonkVcache::new(
        &strides,
        n_exp,
        12 * stride,
        n_exp,
        false,
        None,
        VcachePolicyConfig::default(),
        DaxThrottleConfig::default(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "NemoChonkVcache::new", e))?;

    for &req in &[0usize, 1, 2, 4, 20] {
        step += 1;
        stats.transitions_checked += 1;
        let cands = select_span_borrow_candidates(&vcache, req);
        let cands2 = select_span_borrow_candidates(&vcache, req);
        let uniq: BTreeSet<(usize, usize)> = cands.iter().map(|c| (c.pool_idx, c.slot)).collect();
        let all_live = cands.iter().all(|c| {
            vcache.lookup_vram_slot(c.owner_moe_idx, c.owner_eid) == Some((c.pool_idx, c.slot))
        });
        let exp_len = req.min(vcache.count_tiers().0);
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            cands == cands2 && cands.len() == exp_len && uniq.len() == cands.len() && all_live,
            "select_span_borrow_candidates returns deterministic distinct live VRAM slots",
            || format!("req={req} len={} exp={exp_len}", cands.len()),
        )?;
        stats.checks_passed += 1;
    }

    let cands4 = select_span_borrow_candidates(&vcache, 4);
    let non_borrowed_owner = (0..n_moe)
        .flat_map(|il| (0..n_exp).map(move |e| (il, e)))
        .find(|&(il, e)| {
            !cands4
                .iter()
                .any(|c| c.owner_moe_idx == il && c.owner_eid == e)
        })
        .unwrap_or((0, 0));

    let mut st = VcacheBorrowState::new();
    let dup_err = st.acquire(&[cands4[0], cands4[0]]).is_err();
    step += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        dup_err && st.active_borrowed() == 0 && st.total_borrows() == 0 && st.total_restores() == 0,
        "VcacheBorrowState rejects duplicate candidates without mutating counts",
        || format!("st={st:?}"),
    )?;
    stats.checks_passed += 1;

    for k in 0..=4usize {
        let slice = &cands4[..k];
        for outcome in 0..=k + 1 {
            step += 1;
            stats.transitions_checked += 1;
            let before_b = st.total_borrows();
            let before_r = st.total_restores();
            if outcome == 0 {
                let guard = st.acquire(slice).map_err(|e| {
                    SimFailure::new(SUITE, scenario, 0, step, "acquire ok", e)
                })?;
                let excl_ok = slice.iter().all(|c| {
                    guard.is_slot_borrowed(c.pool_idx, c.slot)
                        && guard.is_owner_borrowed(c.owner_moe_idx, c.owner_eid)
                }) && !guard.is_owner_borrowed(non_borrowed_owner.0, non_borrowed_owner.1);
                let mut restored_slots = Vec::new();
                let n_rest = guard
                    .restore_with(|s| {
                        restored_slots.push(s);
                        Ok(())
                    })
                    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "restore_with ok", e))?;
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    excl_ok
                        && n_rest == k
                        && restored_slots == slice
                        && st.active_borrowed() == 0
                        && st.total_borrows() == before_b + k as u64
                        && st.total_restores() == before_r + k as u64
                        && slice
                            .iter()
                            .all(|c| !st.is_owner_borrowed(c.owner_moe_idx, c.owner_eid)),
                    "span-scoped VcacheBorrowGuard Ok path excludes owners during borrow and restores all slots",
                    || format!("k={k} n_rest={n_rest} st={st:?}"),
                )?;
            } else if outcome <= k {
                let fault_idx = outcome - 1;
                let guard = st.acquire(slice).map_err(|e| {
                    SimFailure::new(SUITE, scenario, 0, step, "acquire err", e)
                })?;
                let mut visited = 0usize;
                let res = guard.restore_with(|_| {
                    let cur = visited;
                    visited += 1;
                    if cur == fault_idx {
                        Err("injected restore fault".to_string())
                    } else {
                        Ok(())
                    }
                });
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    res.is_err()
                        && visited == k
                        && st.active_borrowed() == 0
                        && st.total_borrows() == st.total_restores(),
                    "span-scoped VcacheBorrowGuard Err path visits every slot and leaks zero slots",
                    || format!("k={k} fault={fault_idx} visited={visited} st={st:?}"),
                )?;
            } else {
                {
                    let guard = st.acquire(slice).map_err(|e| {
                        SimFailure::new(SUITE, scenario, 0, step, "acquire drop", e)
                    })?;
                    let _ = guard.len();
                    drop(guard);
                }
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    st.active_borrowed() == 0
                        && st.total_borrows() == st.total_restores()
                        && slice
                            .iter()
                            .all(|c| !st.is_slot_borrowed(c.pool_idx, c.slot)),
                    "span-scoped VcacheBorrowGuard Drop path releases all borrowed slots with 0 leaks",
                    || format!("k={k} st={st:?}"),
                )?;
            }
            stats.checks_passed += 1;
            stats.states_explored += 1;
        }
    }

    let excl_vc = NemoChonkVcache::new_with_global_zone_a(
        &strides,
        n_exp,
        12 * stride,
        n_moe * n_exp - 12,
        false,
        true,
        None,
        VcachePolicyConfig::default(),
        DaxThrottleConfig::default(),
        DaxCachePriorConfig::disabled(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step + 1, "excl_vc init", e))?;
    let excl_cands = select_span_borrow_candidates(&excl_vc, 4);
    for il in 0..n_moe {
        let mut pcie_miss = Vec::new();
        let mut cpu_miss = Vec::new();
        for e in 0..n_exp {
            let is_vram = excl_vc.lookup_vram_slot(il, e).is_some();
            let is_bor = excl_cands
                .iter()
                .any(|c| c.owner_moe_idx == il && c.owner_eid == e);
            if !is_vram || is_bor {
                if (e & 1) == 0 {
                    pcie_miss.push(e);
                } else {
                    cpu_miss.push(e);
                }
            }
        }
        let (forced, nb_pcie, nb_cpu) =
            partition_span_misses_for_borrowed_owners(il, &excl_cands, &pcie_miss, &cpu_miss);
        let (e_forced, e_pcie, e_cpu) =
            partition_span_misses_for_borrowed_owners(il, &[], &pcie_miss, &cpu_miss);
        let bor_set: BTreeSet<usize> = excl_cands
            .iter()
            .filter(|c| c.owner_moe_idx == il)
            .map(|c| c.owner_eid)
            .collect();
        let forced_set: BTreeSet<usize> = forced.iter().copied().collect();
        let in_set: BTreeSet<usize> = pcie_miss.iter().chain(cpu_miss.iter()).copied().collect();
        let out_set: BTreeSet<usize> = forced
            .iter()
            .chain(nb_pcie.iter())
            .chain(nb_cpu.iter())
            .copied()
            .collect();
        let non_backup_all_zone_a = nb_pcie
            .iter()
            .chain(nb_cpu.iter())
            .all(|&e| {
                !bor_set.contains(&e) && excl_vc.lookup_tier(il, e) == NemoChonkExpertTier::ZoneAR4
            });
        step += 1;
        stats.transitions_checked += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            e_forced.is_empty()
                && e_pcie == pcie_miss
                && e_cpu == cpu_miss
                && forced.len() + nb_pcie.len() + nb_cpu.len() == pcie_miss.len() + cpu_miss.len()
                && out_set == in_set
                && forced_set == bor_set
                && non_backup_all_zone_a,
            "partition_span_misses_for_borrowed_owners forces all borrowed VRAM owners to backup GPU path so non_backup_pcie/cpu are 100% Zone-A backed under ARENA_EXCL with dax=None",
            || format!("il={il} bor={bor_set:?} forced={forced:?} nb_pcie={nb_pcie:?} nb_cpu={nb_cpu:?}"),
        )?;
        stats.checks_passed += 1;
        stats.states_explored += 1;
    }

    for &(max_b, max_ctx, exp_bytes) in &[
        (PREFILL_CHUNK_MAX, 262_144usize, 8 * 1024 * 1024usize),
        (PREFILL_CHUNK_MAX, 524_288usize, 16 * 1024 * 1024usize),
        (PREFILL_CHUNK_MAX, 1_048_576usize, 32 * 1024 * 1024usize),
        (2048usize, 262_144usize, 8 * 1024 * 1024usize),
        (PREFILL_CHUNK_MAX, 4_096usize, PREFILL_CHUNK_MAX * 4_096 * 4),
    ] {
        step += 1;
        stats.transitions_checked += 1;
        let got = dsa_scores_scratch_bytes(max_b, max_ctx);
        let min_dec = DECODE_BATCH_MAX.min(max_b).max(1) * max_ctx * 4;
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            got == exp_bytes
                && got >= min_dec
                && got <= max_b.saturating_mul(max_ctx).saturating_mul(4)
                && (got <= DSA_SCORE_SCRATCH_TARGET_BYTES || got == min_dec),
            "dsa_scores_scratch_bytes reclaims 256K..1M static VRAM while preserving 1-launch decode/MTP CUDA Graphs",
            || format!("max_b={max_b} max_ctx={max_ctx} got={got} exp={exp_bytes}"),
        )?;
        stats.checks_passed += 1;
        stats.states_explored += 1;
    }

    let buf_256k = dsa_scores_scratch_bytes(PREFILL_CHUNK_MAX, 262_144);
    for &(m, n_kv) in &[
        (1usize, 262_144usize),
        (4, 262_144),
        (8, 262_144),
        (64, 262_144),
        (256, 262_144),
        (256, 65_536),
        (256, 8_192),
        (256, 4_096),
    ] {
        step += 1;
        stats.transitions_checked += 1;
        let tm = dsa_scores_tile_m(buf_256k, m, n_kv, 4, 128)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "dsa_scores_tile_m", e))?;
        let decode_single_launch = m > DECODE_BATCH_MAX || tm == m;
        let aligned_or_full = tm == m || (tm % 8 == 0);
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            tm >= 1 && tm <= m && tm * n_kv * 4 <= buf_256k && decode_single_launch && aligned_or_full,
            "dsa_scores_tile_m strictly bounds tile_m*n_kv*4 <= scratch bytes and aligns Nano-95B tiles to 8",
            || format!("m={m} n_kv={n_kv} tm={tm} buf={buf_256k}"),
        )?;
        stats.checks_passed += 1;
        stats.states_explored += 1;
    }

    let sp24 = SpanPrefillConfig::single_pass_24k();
    let lay24 = SpanActSlabLayout::compute(MAX_SINGLE_PASS_SPAN_TOKENS, 768, 10)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step + 1, "SpanActSlabLayout", e))?;
    let slab_align_ok = lay24.z_lat_off % SPAN_ACT_SLAB_ALIGN == 0
        && lay24.y_lat_off % SPAN_ACT_SLAB_ALIGN == 0
        && lay24.row_ids_off % SPAN_ACT_SLAB_ALIGN == 0
        && lay24.weights_off % SPAN_ACT_SLAB_ALIGN == 0
        && lay24.total_bytes % SPAN_ACT_SLAB_ALIGN == 0
        && lay24.z_lat_off + lay24.z_lat_bytes <= lay24.y_lat_off
        && lay24.y_lat_off + lay24.y_lat_bytes <= lay24.row_ids_off
        && lay24.row_ids_off + lay24.row_ids_bytes <= lay24.weights_off
        && lay24.weights_off + lay24.weights_bytes <= lay24.total_bytes;
    step += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        sp24.span_tokens == MAX_SINGLE_PASS_SPAN_TOKENS
            && sp24.validate().is_ok()
            && slab_align_ok
            && lay24.total_bytes <= 112 * 1024 * 1024,
        "SpanActSlabLayout packs 24K Nano-95B activations with 256B alignment under 112 MiB",
        || format!("lay24={lay24:?}"),
    )?;
    stats.checks_passed += 1;

    let nano_stride = 3_342_336usize;
    let borrow_full = max_borrowable_span_tokens(&[(800, nano_stride)], 4, 768, 10, MAX_SINGLE_PASS_SPAN_TOKENS);
    let borrow_tight = max_borrowable_span_tokens(&[(24, nano_stride)], 4, 768, 10, MAX_SINGLE_PASS_SPAN_TOKENS);
    let tight_lay = SpanActSlabLayout::compute(borrow_tight, 768, 10)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step + 1, "tight SpanActSlabLayout", e))?;
    step += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        borrow_full == MAX_SINGLE_PASS_SPAN_TOKENS
            && borrow_tight > 10_000
            && borrow_tight < MAX_SINGLE_PASS_SPAN_TOKENS
            && tight_lay.total_bytes + SPAN_ACT_SLAB_ALIGN <= 20 * nano_stride,
        "max_borrowable_span_tokens unlocks full 24K on Nano-95B and prevents OOM on tight vcache pools",
        || format!("full={borrow_full} tight={borrow_tight} tight_bytes={}", tight_lay.total_bytes),
    )?;
    stats.checks_passed += 1;

    let plan_slab_bytes = 3 * stride;
    let bplan = select_span_vram_borrow_plan(&excl_vc, &[(12, stride)], plan_slab_bytes, 4, stride, stride);
    let all_b = bplan.all_borrowed_slots();
    let uniq_all: BTreeSet<(usize, usize)> = all_b.iter().map(|b| (b.pool_idx, b.slot)).collect();
    let disjoint_pcie_slab = bplan.slab.is_some_and(|sb| {
        bplan.pcie_slots.iter().all(|p| {
            p.pool_idx != sb.pool_idx
                || p.slot < sb.slot_start
                || p.slot >= sb.slot_start + sb.n_slots
        }) && bplan.slab_owners.iter().all(|o| {
            bplan
                .lookup_slab_owner_rel_slot(o.owner_moe_idx, o.owner_eid)
                .is_some_and(|rel| sb.slot_start + rel == o.slot)
        })
    });
    let mut plan_st = VcacheBorrowState::new();
    let acquire_plan_ok = plan_st.acquire(&all_b).is_ok();
    step += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        bplan.slab.is_some()
            && bplan.pcie_slots.len() == 4
            && uniq_all.len() == all_b.len()
            && disjoint_pcie_slab
            && acquire_plan_ok,
        "select_span_vram_borrow_plan produces strictly disjoint pcie_slots and slab_owners accepted by VcacheBorrowState",
        || format!("bplan={bplan:?}"),
    )?;
    stats.checks_passed += 1;

    Ok(stats)
}

fn run_bmc_arena_exclusive_tier_conservation() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_nemochonk_arena_exclusive_tier_conservation";
    let mut stats = BmcStats::default();
    let mut step = 0u64;

    let n_moe = 4usize;
    let n_exp = 12usize;
    let total = n_moe * n_exp;
    let stride = 1024usize;
    let strides = vec![stride; n_moe];
    let mut profile = vec![1u64; total];
    for il in 0..n_moe {
        for e in 0..n_exp {
            let layer_boost = (n_moe - il) * 100;
            let exp_boost = (n_exp - e) * 7;
            profile[il * n_exp + e] = (layer_boost + exp_boost) as u64;
        }
    }

    let vram_slots_target = 10usize;
    let zone_a_slots_target = 16usize;
    let mut vc = NemoChonkVcache::new_with_global_zone_a(
        &strides,
        n_exp,
        vram_slots_target * stride,
        zone_a_slots_target,
        true,
        true,
        Some(&profile),
        VcachePolicyConfig {
            mode: VcacheMode::Global,
            max_swaps_per_layer: 2,
            ..VcachePolicyConfig::default()
        },
        DaxThrottleConfig::default(),
        DaxCachePriorConfig::default(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, 1, "new_with_global_zone_a", e))?;

    let (v0, z0, o0) = vc.count_tiers();
    let mut vram_plus_za_overlap = false;
    let mut non_vram_za_min = u64::MAX;
    let mut non_vram_opt_max = 0u64;
    for il in 0..n_moe {
        for e in 0..n_exp {
            let p = profile[il * n_exp + e];
            match vc.lookup_tier(il, e) {
                NemoChonkExpertTier::Vram => {}
                NemoChonkExpertTier::ZoneAR4 => {
                    non_vram_za_min = non_vram_za_min.min(p);
                }
                NemoChonkExpertTier::OptaneDax => {
                    non_vram_opt_max = non_vram_opt_max.max(p);
                }
            }
        }
    }
    if vc.zone_a_resident_count() != z0 {
        vram_plus_za_overlap = true;
    }
    step += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        vc.arena_exclusive()
            && vc.verify_invariants().is_ok()
            && v0 + z0 + o0 == total
            && z0 == zone_a_slots_target
            && !vram_plus_za_overlap
            && non_vram_za_min >= non_vram_opt_max,
        "ARENA_EXCL global profile-ranked Zone-A initialization has exact tier conservation, 0 VRAM/Zone-A overlap, and global rank optimality",
        || {
            format!(
                "v={v0} z={z0} o={o0} za_cnt={} overlap={vram_plus_za_overlap} za_min={non_vram_za_min} opt_max={non_vram_opt_max}",
                vc.zone_a_resident_count()
            )
        },
    )?;
    stats.checks_passed += 1;

    let check_bitsets = |vcache: &NemoChonkVcache| -> bool {
        for il in 0..n_moe {
            let words = vcache.resident_bitset_u32_words(il);
            for e in 0..n_exp {
                let bit = (words[e >> 5] & (1u32 << (e & 31))) != 0;
                let exp = vcache.lookup_tier(il, e) != NemoChonkExpertTier::OptaneDax;
                if bit != exp {
                    return false;
                }
            }
            for e in n_exp..512 {
                if (words[e >> 5] & (1u32 << (e & 31))) != 0 {
                    return false;
                }
            }
        }
        vcache.resident_bitset_u32_words(n_moe) == [0u32; 16]
    };

    step += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        check_bitsets(&vc),
        "resident_bitset_u32_words matches lookup_tier != OptaneDax bit-for-bit across all layers",
        || "initial resident_bitset_u32_words mismatch".to_string(),
    )?;
    stats.checks_passed += 1;

    let mut saw_za_recycle = false;
    let mut saw_optane_promote = false;
    for t in 0..240usize {
        let il = t % n_moe;
        let hot_eids = if t < 120 {
            [(t + 3) % n_exp, (t + 7) % n_exp, n_exp - 1, n_exp - 2]
        } else {
            [n_exp - 1, n_exp - 2, n_exp - 3, 0]
        };
        let (cmds, _dec) = vc.record_step(il, &hot_eids, 0, 25, 65, true, 2, 0.9, 1.05);
        let n_cmds = cmds.len();
        for (ci, cmd) in cmds.into_iter().enumerate() {
            step += 1;
            stats.transitions_checked += 1;
            let rem_in_flight = n_cmds - 1 - ci;
            let promoted_was_za =
                vc.lookup_tier(cmd.new_il, cmd.new_eid) == NemoChonkExpertTier::ZoneAR4;
            vc.complete_promotion(cmd);
            let recycled = vc.mark_zone_a_recycle(
                cmd.new_il,
                cmd.new_eid,
                cmd.victim_il,
                cmd.victim_eid,
            );
            if promoted_was_za {
                saw_za_recycle = true;
            } else {
                saw_optane_promote = true;
            }
            let (vt, zt, ot) = vc.count_tiers();
            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                recycled == promoted_was_za
                    && vc.verify_invariants().is_ok()
                    && vt == v0.saturating_sub(rem_in_flight)
                    && zt == z0
                    && ot == o0 + rem_in_flight
                    && vt + zt + ot == total
                    && vc.zone_a_resident_count() == zt
                    && check_bitsets(&vc),
                "ARENA_EXCL promotion + mark_zone_a_recycle conserves VRAM/Zone-A/Optane counts across in-flight and completed batches with 0 overlap and bit-exact resident bitsets",
                || {
                    format!(
                        "t={t} ci={ci}/{n_cmds} rem={rem_in_flight} was_za={promoted_was_za} recycled={recycled} tiers=({vt},{zt},{ot}) za_cnt={}",
                        vc.zone_a_resident_count()
                    )
                },
            )?;
            stats.checks_passed += 1;
            stats.states_explored += 1;
        }
    }

    let bad_recycle = !vc.mark_zone_a_recycle(n_moe, 0, 0, 0)
        && !vc.mark_zone_a_recycle(0, n_exp, 0, 0)
        && !vc.mark_zone_a_recycle(0, 0, 0, 0);
    step += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        saw_za_recycle && saw_optane_promote && bad_recycle,
        "BMC ARENA_EXCL covered both Zone-A recycle and Optane promotion transitions and rejected invalid recycle args",
        || {
            format!(
                "za_rec={saw_za_recycle} opt_prom={saw_optane_promote} bad_rec={bad_recycle}"
            )
        },
    )?;
    stats.checks_passed += 1;

    let nano_excl = NemoChonkVcache::new_with_global_zone_a(
        &strides,
        n_exp,
        12 * stride,
        total - 12,
        false,
        true,
        Some(&profile),
        VcachePolicyConfig::default(),
        DaxThrottleConfig::default(),
        DaxCachePriorConfig::disabled(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step + 1, "nano arena_exclusive", e))?;
    let (nv, nz, no) = nano_excl.count_tiers();
    let spill_err = NemoChonkVcache::new_with_global_zone_a(
        &strides,
        n_exp,
        12 * stride,
        total - 13,
        false,
        true,
        Some(&profile),
        VcachePolicyConfig::default(),
        DaxThrottleConfig::default(),
        DaxCachePriorConfig::disabled(),
    )
    .is_err();
    step += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        nv + nz == total
            && no == 0
            && nano_excl.zone_a_resident_count() == nz
            && spill_err,
        "non-DAX ARENA_EXCL fits exact total-VRAM slots in Zone-A with 0 Optane spill and rejects insufficient Zone-A slots",
        || format!("nv={nv} nz={nz} no={no} za_cnt={} spill_err={spill_err}", nano_excl.zone_a_resident_count()),
    )?;
    stats.checks_passed += 1;

    Ok(stats)
}

fn run_bmc_trunk_q4k_memory_budget() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_nemochonk_trunk_q4k_memory_budget";
    let mut stats = BmcStats::default();
    let mut step = 0u64;

    let enum_ok = NemoChonkTrunkQuant::parse("bf16") == Ok(NemoChonkTrunkQuant::Bf16)
        && NemoChonkTrunkQuant::parse("q8") == Ok(NemoChonkTrunkQuant::Q8_0)
        && NemoChonkTrunkQuant::parse("q8_0") == Ok(NemoChonkTrunkQuant::Q8_0)
        && NemoChonkTrunkQuant::parse("q4k") == Ok(NemoChonkTrunkQuant::Q4K)
        && NemoChonkTrunkQuant::parse("q4_k") == Ok(NemoChonkTrunkQuant::Q4K)
        && NemoChonkTrunkQuant::parse("iq2").is_err()
        && NemoChonkTrunkQuant::Q8_0.is_q8()
        && NemoChonkTrunkQuant::Q4K.is_q4k()
        && !NemoChonkTrunkQuant::Bf16.is_q4k()
        && NemoChonkCachePriorMode::parse("auto") == Ok(NemoChonkCachePriorMode::Auto)
        && NemoChonkCachePriorMode::parse("off") == Ok(NemoChonkCachePriorMode::Off)
        && NemoChonkCachePriorMode::parse("2/2") == Ok(NemoChonkCachePriorMode::Force2Of2)
        && NemoChonkCachePriorMode::parse("force") == Ok(NemoChonkCachePriorMode::Force2Of2)
        && NemoChonkCachePriorMode::Force2Of2.as_str() == "2/2"
        && NemoChonkCachePriorMode::parse("invalid").is_err();
    step += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        enum_ok,
        "NemoChonkTrunkQuant and NemoChonkCachePriorMode parsers enforce strict typestate",
        || "trunk quant or cache prior enum parse failed".to_string(),
    )?;
    stats.checks_passed += 1;

    let never_names = [
        "blk.2.ffn_gate_inp.weight",
        "blk.0.ssm_alpha.weight",
        "blk.0.ssm_beta.weight",
        "blk.7.indexer.proj.weight",
    ];
    let sensitive_names = [
        "output.weight",
        "blk.2.ffn_latent_down.weight",
        "blk.2.ffn_latent_up.weight",
        "blk.40.nextn.eh_proj.weight",
    ];
    let general_names = [
        "blk.0.attn_q.weight",
        "blk.0.attn_output.weight",
        "blk.2.ffn_up_shexp.weight",
        "blk.2.ffn_down_shexp.weight",
    ];
    let src_tys = [GgmlType::BF16, GgmlType::Q8_0, GgmlType::F16, GgmlType::F32];

    for &name in &never_names {
        for &ty in &src_tys {
            let spec = make_bmc_tensor_spec(name, ty, &[512, 64]);
            for &mode in &[
                NemoChonkTrunkQuant::Bf16,
                NemoChonkTrunkQuant::Q8_0,
                NemoChonkTrunkQuant::Q4K,
            ] {
                for &q4k_head in &[false, true] {
                    step += 1;
                    stats.transitions_checked += 1;
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        step,
                        is_never_quantized_trunk_tensor(name)
                            && target_trunk_tensor_dtype(&spec, mode, q4k_head).is_none(),
                        "never-quantized router/alpha/beta/indexer.proj tensors are NEVER quantized under any trunk mode",
                        || format!("name={name} ty={ty:?} mode={mode:?} q4k_head={q4k_head}"),
                    )?;
                    stats.checks_passed += 1;
                }
            }
        }
    }

    for &name in &sensitive_names {
        for &ty in &src_tys {
            let spec = make_bmc_tensor_spec(name, ty, &[512, 64]);
            let d_no_head = target_trunk_tensor_dtype(&spec, NemoChonkTrunkQuant::Q4K, false);
            let d_with_head = target_trunk_tensor_dtype(&spec, NemoChonkTrunkQuant::Q4K, true);
            let exp_no_head = if ty == GgmlType::BF16 {
                Some(GgmlType::Q8_0)
            } else {
                None
            };
            step += 1;
            stats.transitions_checked += 1;
            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                is_sensitive_head_or_latent_tensor(name)
                    && d_no_head == exp_no_head
                    && d_with_head == Some(GgmlType::Q4_K),
                "sensitive output/latent/eh_proj tensors stay Q8_0 unless q4k_head=true",
                || format!("name={name} ty={ty:?} no_head={d_no_head:?} with_head={d_with_head:?}"),
            )?;
            stats.checks_passed += 1;
        }
    }

    for &name in &general_names {
        for &ty in &src_tys {
            let spec_256 = make_bmc_tensor_spec(name, ty, &[512, 64]);
            let spec_128 = make_bmc_tensor_spec(name, ty, &[128, 64]);
            let spec_1d = make_bmc_tensor_spec(name, ty, &[512]);
            let exp_128 = if ty == GgmlType::BF16 {
                Some(GgmlType::Q8_0)
            } else {
                None
            };
            step += 1;
            stats.transitions_checked += 1;
            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                target_trunk_tensor_dtype(&spec_256, NemoChonkTrunkQuant::Q4K, false)
                    == Some(GgmlType::Q4_K)
                    && target_trunk_tensor_dtype(&spec_128, NemoChonkTrunkQuant::Q4K, false)
                        == exp_128
                    && target_trunk_tensor_dtype(&spec_1d, NemoChonkTrunkQuant::Q4K, false)
                        .is_none()
                    && q4_k_quantized_bytes(&spec_256) < q8_0_quantized_bytes(&spec_256),
                "Q4K trunk quantizes BF16/Q8_0/F16/F32 2D weights with cols%256==0 and falls back safely otherwise",
                || format!("name={name} ty={ty:?}"),
            )?;
            stats.checks_passed += 1;
        }
    }

    let nano = NemoChonkConfig::official_nano_95b();
    let nano_tmap = build_bmc_tensor_map_for_cfg(&nano, GgmlType::BF16, 4096);
    let nano_bf16 = nano_tmap.effective_vram_dense_bytes_for_mode(NemoChonkTrunkQuant::Bf16, false);
    let nano_q8 = nano_tmap.effective_vram_dense_bytes_for_mode(NemoChonkTrunkQuant::Q8_0, false);
    let nano_q4k = nano_tmap.effective_vram_dense_bytes_for_mode(NemoChonkTrunkQuant::Q4K, false);
    let nano_q4k_head =
        nano_tmap.effective_vram_dense_bytes_for_mode(NemoChonkTrunkQuant::Q4K, true);
    let nano_exp = nano.mxfp4_expert_bytes(3).unwrap_or(3_342_336);
    let make_budget = |cfg: &NemoChonkConfig, dense_b: usize, embd_b: usize, mean_e: usize, allow_dax: bool, mtp_depth: usize| {
        NemoChonkBudgetInput {
            dense_vram_bytes: dense_b,
            token_embd_host_bytes: embd_b,
            total_routed_bytes: cfg.n_total_moe_layers() * cfg.n_expert * mean_e,
            mean_expert_bytes: mean_e,
            max_context: 32_768,
            max_slots: 1,
            kv_quant: NemoChonkKvQuant::F16,
            mtp_draft_depth: mtp_depth,
            vram_cap_bytes: NEMOCHONK_VRAM_HARD_CAP_MIB * 1024 * 1024,
            zone_a_cap_bytes: NEMOCHONK_ZONE_A_CAP_MIB * 1024 * 1024,
            sys_ram_cap_bytes: NEMOCHONK_SYS_RAM_HARD_CAP_MIB * 1024 * 1024,
            zone_a_reserve_bytes: 16 * 1024 * 1024 * 1024,
            scratch_vram_bytes: 512 * 1024 * 1024,
            cuda_overhead_bytes: NEMOCHONK_DEFAULT_CUDA_OVERHEAD_MIB * 1024 * 1024,
            target_decode_tok_s: 20.0,
            hot_hit_rate: 0.90,
            optane_max_read_mb_s: NEMOCHONK_FLASH_OPTANE_MAX_MB_S,
            allow_optane_dax: allow_dax,
        }
    };
    let np_q8 = plan_nemochonk_memory_budget(
        &nano,
        &make_budget(&nano, nano_q8, nano_tmap.token_embd_bytes, nano_exp, false, 3),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step + 1, "nano q8 budget", e))?;
    let np_q4k = plan_nemochonk_memory_budget(
        &nano,
        &make_budget(&nano, nano_q4k, nano_tmap.token_embd_bytes, nano_exp, false, 3),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step + 2, "nano q4k budget", e))?;
    let np_mtp0 = plan_nemochonk_memory_budget(
        &nano,
        &make_budget(&nano, nano_q4k, nano_tmap.token_embd_bytes, nano_exp, false, 0),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step + 3, "nano mtp0 budget", e))?;

    step += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        nano_q4k_head < nano_q4k
            && nano_q4k < nano_q8
            && nano_q8 < nano_bf16
            && np_q4k.vcache_slots > np_q8.vcache_slots
            && np_q4k.total_vram_bytes <= NEMOCHONK_VRAM_HARD_CAP_MIB * 1024 * 1024
            && np_q4k.zone_b_spill_bytes == 0
            && np_mtp0.gdp_state_vram_bytes <= np_q4k.gdp_state_vram_bytes,
        "Nano-95B Q4K trunk strictly cuts VRAM vs Q8_0 vs BF16, expands vcache slots, and mtp_depth=0 reduces GDP snapshot VRAM",
        || {
            format!(
                "bf16={} q8={} q4k={} q4kh={} slots={}/{} gdp={}/{}",
                nano_bf16 >> 20,
                nano_q8 >> 20,
                nano_q4k >> 20,
                nano_q4k_head >> 20,
                np_q8.vcache_slots,
                np_q4k.vcache_slots,
                np_mtp0.gdp_state_vram_bytes >> 20,
                np_q4k.gdp_state_vram_bytes >> 20
            )
        },
    )?;
    stats.checks_passed += 1;

    let mut flash_lms = NemoChonkConfig::official_flash_422b();
    for ff in &mut flash_lms.expert_feed_forward_length {
        if *ff > 0 {
            *ff = 2688;
        }
    }
    let flash_tmap = build_bmc_tensor_map_for_cfg(&flash_lms, GgmlType::Q8_0, 2688);
    let fl_q8 = flash_tmap.effective_vram_dense_bytes_for_mode(NemoChonkTrunkQuant::Q8_0, false);
    let fl_q4k = flash_tmap.effective_vram_dense_bytes_for_mode(NemoChonkTrunkQuant::Q4K, false);
    let fl_q4kh = flash_tmap.effective_vram_dense_bytes_for_mode(NemoChonkTrunkQuant::Q4K, true);
    let fl_exp = flash_lms.mxfp4_expert_bytes(3).unwrap_or(4_386_816);
    let fp_q8 = plan_nemochonk_memory_budget(
        &flash_lms,
        &make_budget(&flash_lms, fl_q8, flash_tmap.token_embd_bytes, fl_exp, true, 3),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step + 1, "flash q8 budget", e))?;
    let fp_q4k = plan_nemochonk_memory_budget(
        &flash_lms,
        &make_budget(&flash_lms, fl_q4k, flash_tmap.token_embd_bytes, fl_exp, true, 3),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step + 2, "flash q4k budget", e))?;
    let slot_gain = fp_q4k.vcache_slots.saturating_sub(fp_q8.vcache_slots);

    step += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        fl_q8 == flash_tmap.total_vram_dense_bytes
            && fl_q4kh < fl_q4k
            && fl_q4k < fl_q8
            && slot_gain >= 500
            && fp_q4k.total_vram_bytes <= NEMOCHONK_VRAM_HARD_CAP_MIB * 1024 * 1024
            && fp_q4k.total_sys_ram_bytes <= NEMOCHONK_SYS_RAM_HARD_CAP_MIB * 1024 * 1024
            && fp_q4k.zone_b_spill_bytes == 0,
        "Flash-422B Q8_0->Q4K trunk unlocks >= 500 extra VRAM expert slots within 21,504 MiB cap and 0 Zone-B spill",
        || {
            format!(
                "q8={}MiB q4k={}MiB q4kh={}MiB slots={}/{} gain={slot_gain}",
                fl_q8 >> 20,
                fl_q4k >> 20,
                fl_q4kh >> 20,
                fp_q8.vcache_slots,
                fp_q4k.vcache_slots
            )
        },
    )?;
    stats.checks_passed += 1;
    stats.states_explored += 4;

    Ok(stats)
}

fn run_bmc_shortlist_and_rejection_unbiasedness() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_nemochonk_shortlist_and_rejection_unbiasedness";
    let mut stats = BmcStats::default();
    let mut step = 0u64;

    let ok_text = "# header comment\n0 1, 2\n  5 , 10 # trailing\n15\n";
    let parsed = parse_nemochonk_shortlist_text(ok_text, 16)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 1, "parse_nemochonk_shortlist_text", e))?;
    let bad_ok = parse_nemochonk_shortlist_text("", 16).is_err()
        && parse_nemochonk_shortlist_text("# only comments\n  \n", 16).is_err()
        && parse_nemochonk_shortlist_text("0 1 1 2", 16).is_err()
        && parse_nemochonk_shortlist_text("0 16", 16).is_err()
        && parse_nemochonk_shortlist_text("0 1", 0).is_err()
        && parse_nemochonk_shortlist_text("0 abc", 16).is_err()
        && parse_nemochonk_shortlist_text("-1", 16).is_err();
    step += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        parsed == vec![0u32, 1, 2, 5, 10, 15] && bad_ok,
        "parse_nemochonk_shortlist_text parses valid shortlists and rejects empty/dup/OOB/malformed inputs",
        || format!("parsed={parsed:?} bad_ok={bad_ok}"),
    )?;
    stats.checks_passed += 1;

    let v = 16usize;
    let target_logits_cases: [[f64; 16]; 3] = [
        [2.2, 1.5, 0.8, 0.4, 0.1, -0.2, -0.5, -0.9, 1.1, 0.3, -0.4, -1.2, 0.6, -0.1, -0.8, -1.5],
        [-0.5, -0.4, -0.3, -0.2, 3.0, 2.5, 1.2, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        [0.0; 16],
    ];
    let shortlists: [&[usize]; 4] = [
        &[0, 1, 2, 3],
        &[0, 1, 2, 3, 4, 5, 6, 7],
        &[0, 2, 4, 6, 8, 10, 12, 14],
        &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    ];

    for (ci, t_logits) in target_logits_cases.iter().enumerate() {
        let max_t = t_logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut p = [0.0f64; 16];
        let mut z_p = 0.0f64;
        for i in 0..v {
            p[i] = (t_logits[i] - max_t).exp();
            z_p += p[i];
        }
        for i in 0..v {
            p[i] /= z_p;
        }

        for (si, &sl) in shortlists.iter().enumerate() {
            step += 1;
            stats.transitions_checked += 1;
            let mut q_s = [0.0f64; 16];
            let mut z_q = 0.0f64;
            for &id in sl {
                let d_logit = t_logits[id] * 0.85 + 0.15 * ((id as f64) - 7.5) * 0.1;
                q_s[id] = (d_logit - max_t).exp();
                z_q += q_s[id];
            }
            for &id in sl {
                q_s[id] /= z_q;
            }

            let mut p_accept = 0.0f64;
            let mut residual = [0.0f64; 16];
            let mut res_sum = 0.0f64;
            for i in 0..v {
                let acc_i = if q_s[i] > 0.0 {
                    q_s[i] * (p[i] / q_s[i]).min(1.0)
                } else {
                    0.0
                };
                p_accept += acc_i;
                residual[i] = (p[i] - q_s[i]).max(0.0);
                res_sum += residual[i];
            }
            let p_reject = (1.0 - p_accept).max(0.0);
            let mut max_err = 0.0f64;
            for i in 0..v {
                let acc_i = if q_s[i] > 0.0 {
                    q_s[i] * (p[i] / q_s[i]).min(1.0)
                } else {
                    0.0
                };
                let res_i = if res_sum > 0.0 {
                    p_reject * (residual[i] / res_sum)
                } else {
                    0.0
                };
                let p_out = acc_i + res_i;
                max_err = max_err.max((p_out - p[i]).abs());
            }
            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                max_err <= 1e-12 && (p_accept + p_reject - 1.0).abs() <= 1e-12,
                "shortlist draft rejection sampling produces exact unbiased target marginal over full vocabulary (including out-of-shortlist tokens)",
                || format!("case={ci} sl={si} max_err={max_err:.3e} p_acc={p_accept:.6}"),
            )?;
            stats.checks_passed += 1;
            stats.states_explored += 1;
        }
    }

    Ok(stats)
}

fn run_bmc_wave_a6_mtp_weighted_vcache() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_nemochonk_wave_a6_mtp_weighted_vcache";
    let mut stats = BmcStats::default();
    let mut step = 0u64;

    let env_defaults_ok = parse_mtp_vram_weight_env(None, 0) == Ok(0.0)
        && parse_mtp_vram_weight_env(Some("  "), 0) == Ok(0.0)
        && parse_mtp_vram_weight_env(None, 1) == Ok(1.0)
        && parse_mtp_vram_weight_env(None, 2) == Ok(2.0)
        && parse_mtp_vram_weight_env(None, 3) == Ok(3.0)
        && parse_mtp_vram_weight_env(None, 20) == Ok(MAX_MTP_VRAM_WEIGHT)
        && parse_mtp_vram_weight_env(Some("0"), 3) == Ok(0.0)
        && parse_mtp_vram_weight_env(Some("1.0"), 3) == Ok(1.0)
        && parse_mtp_vram_weight_env(Some("3.5"), 3) == Ok(3.5)
        && parse_mtp_vram_weight_env(Some("16.0"), 3) == Ok(16.0);
    let env_errs_ok = parse_mtp_vram_weight_env(Some("-0.01"), 3).is_err()
        && parse_mtp_vram_weight_env(Some("16.01"), 3).is_err()
        && parse_mtp_vram_weight_env(Some("NaN"), 3).is_err()
        && parse_mtp_vram_weight_env(Some("inf"), 3).is_err()
        && parse_mtp_vram_weight_env(Some("-inf"), 3).is_err()
        && parse_mtp_vram_weight_env(Some("bogus"), 3).is_err();
    step += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        env_defaults_ok && env_errs_ok,
        "parse_mtp_vram_weight_env defaults to K (0 at K=0) and rejects out-of-range/non-finite inputs",
        || format!("defaults={env_defaults_ok} errs={env_errs_ok}"),
    )?;
    stats.checks_passed += 1;
    stats.transitions_checked += 1;

    let nano = NemoChonkConfig::official_nano_95b();
    let flash = NemoChonkConfig::official_flash_422b();
    let nano_w = build_nemochonk_layer_weights(&nano, 3.0);
    let flash_w = build_nemochonk_layer_weights(&flash, 3.0);
    let flash_w0 = build_nemochonk_layer_weights(&flash, 0.0);
    let weights_ok = nano_w.len() == nano.n_total_moe_layers()
        && nano_w[..nano.n_trunk_moe_layers()].iter().all(|&w| w == 1.0)
        && nano_w[nano.n_trunk_moe_layers()] == 3.0
        && flash_w.len() == flash.n_total_moe_layers()
        && flash_w[..flash.n_trunk_moe_layers()].iter().all(|&w| w == 1.0)
        && flash_w[flash.n_trunk_moe_layers()] == 3.0
        && flash_w0[flash.n_trunk_moe_layers()] == 0.0;
    let floor_unweighted = resolve_vcache_min_floor_slots(512, 37, 18 * 37 * 11_698_176, 11_698_176, false);
    let floor_nano = resolve_vcache_min_floor_slots(512, 29, 70 * 29 * 3_342_336, 3_342_336, true);
    let floor_flash = resolve_vcache_min_floor_slots(512, 37, 18 * 37 * 11_698_176, 11_698_176, true);
    step += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        weights_ok
            && floor_unweighted == DEFAULT_MIN_SLOTS_PER_LAYER
            && floor_nano == DEFAULT_MIN_SLOTS_PER_LAYER
            && floor_flash == 6,
        "build_nemochonk_layer_weights and resolve_vcache_min_floor_slots match Nano/Flash geometry and floor scaling",
        || format!("w_ok={weights_ok} fl=({floor_unweighted},{floor_nano},{floor_flash})"),
    )?;
    stats.checks_passed += 1;
    stats.transitions_checked += 1;

    let n_layers = 5usize;
    let n_expert = 16usize;
    let mtp_l = n_layers - 1;
    let unit_strides = [1024usize; 5];
    let padded_strides = [1024usize, 1024, 1024, 1024, 1088];
    let target_bytes = 30 * 1024usize;
    let mut profile = vec![0u64; n_layers * n_expert];
    for il in 0..n_layers {
        for e in 0..n_expert {
            let base = if il == mtp_l && e >= 12 {
                0u64
            } else {
                1000u64 / ((e as u64) + 1)
            };
            profile[il * n_expert + e] = base;
        }
    }

    let ones = [1.0f64; 5];
    let bad_weights = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -2.5, 1.0];
    let short_weights = [3.0f64; 2];
    for &mode in &[VcacheMode::Global, VcacheMode::Uniform] {
        for &prof in &[None, Some(profile.as_slice())] {
            step += 1;
            stats.transitions_checked += 1;
            let base = compute_global_slot_allocation(&unit_strides, n_expert, target_bytes, prof, mode, 2);
            let w_none = compute_global_slot_allocation_weighted(
                &unit_strides,
                n_expert,
                target_bytes,
                prof,
                None,
                mode,
                2,
            );
            let w_ones = compute_global_slot_allocation_weighted(
                &unit_strides,
                n_expert,
                target_bytes,
                prof,
                Some(&ones),
                mode,
                2,
            );
            let w_bad = compute_global_slot_allocation_weighted(
                &unit_strides,
                n_expert,
                target_bytes,
                prof,
                Some(&bad_weights),
                mode,
                2,
            );
            let w_short = compute_global_slot_allocation_weighted(
                &unit_strides,
                n_expert,
                target_bytes,
                prof,
                Some(&short_weights),
                mode,
                2,
            );
            let mut w_zero_mtp = [1.0f64; 5];
            w_zero_mtp[mtp_l] = 0.0;
            let s_zero = compute_global_slot_allocation_weighted(
                &unit_strides,
                n_expert,
                target_bytes,
                prof,
                Some(&w_zero_mtp),
                mode,
                2,
            );
            let used_zero: usize = s_zero.iter().zip(unit_strides.iter()).map(|(s, st)| s * st).sum();
            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                w_none == base
                    && w_ones == base
                    && w_bad == base
                    && w_short == base
                    && s_zero[mtp_l] == 0
                    && used_zero <= target_bytes,
                "compute_global_slot_allocation_weighted preserves bit-exact identity at None/1.0/invalid weights and gives 0 VRAM slots at w=0.0",
                || format!("mode={mode:?} base={base:?} s_zero={s_zero:?}"),
            )?;
            stats.checks_passed += 1;
            stats.states_explored += 1;
        }
    }

    let weight_grid = [0.0f64, 0.5, 1.0, 1.5, 2.0, 3.0, 6.0, 16.0];
    for &prof in &[None, Some(profile.as_slice())] {
        let mut prev_mtp_slots = 0usize;
        let mut slots_at_1 = 0usize;
        let mut slots_at_3 = 0usize;
        for &wm in &weight_grid {
            step += 1;
            stats.transitions_checked += 1;
            let mut lw = [1.0f64; 5];
            lw[mtp_l] = wm;
            let alloc = compute_global_slot_allocation_weighted(
                &unit_strides,
                n_expert,
                target_bytes,
                prof,
                Some(&lw),
                VcacheMode::Global,
                2,
            );
            let used: usize = alloc.iter().zip(unit_strides.iter()).map(|(s, st)| s * st).sum();
            let mut pcfg = VcachePolicyConfig::default();
            pcfg.min_floor_slots = 2;
            let pol = VcachePolicy::new_weighted(
                &unit_strides,
                n_expert,
                target_bytes,
                prof,
                Some(&lw),
                pcfg,
            );
            let pol_ok = pol.verify_invariants().is_ok();
            let mono_ok = alloc[mtp_l] >= prev_mtp_slots && used <= target_bytes;
            if wm == 0.0 {
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    alloc[mtp_l] == 0 && pol_ok,
                    "weight 0.0 assigns 0 VRAM slots to MTP layer",
                    || format!("alloc={alloc:?}"),
                )?;
            }
            if (wm - 1.0).abs() < 1e-12 {
                slots_at_1 = alloc[mtp_l];
            }
            if (wm - 3.0).abs() < 1e-12 {
                slots_at_3 = alloc[mtp_l];
            }
            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                mono_ok && pol_ok,
                "MTP VRAM allocation is monotonically non-decreasing in weight and respects budget & policy invariants",
                || format!("wm={wm} prev={prev_mtp_slots} got={} used={used}/{target_bytes}", alloc[mtp_l]),
            )?;
            prev_mtp_slots = alloc[mtp_l];
            stats.checks_passed += 1;
            stats.states_explored += 1;
        }
        step += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            slots_at_3 > slots_at_1,
            "raising MTP weight 1.0 -> 3.0 strictly increases MTP VRAM slots",
            || format!("slots_at_1={slots_at_1} slots_at_3={slots_at_3}"),
        )?;
        stats.checks_passed += 1;
    }

    let mut all_items = Vec::with_capacity(n_layers * n_expert);
    for il in 0..n_layers {
        for e in 0..n_expert {
            all_items.push((il, e, padded_strides[il]));
        }
    }
    let rank_base = rank_nemochonk_experts_by_profile(&profile, n_expert, &all_items);
    let rank_none = rank_nemochonk_experts_by_profile_weighted(
        Some(&profile),
        n_layers,
        n_expert,
        &all_items,
        None,
    );
    let rank_ones = rank_nemochonk_experts_by_profile_weighted(
        Some(&profile),
        n_layers,
        n_expert,
        &all_items,
        Some(&ones),
    );
    let mut w_three = [1.0f64; 5];
    w_three[mtp_l] = 3.0;
    let rank_w3 = rank_nemochonk_experts_by_profile_weighted(
        Some(&profile),
        n_layers,
        n_expert,
        &all_items,
        Some(&w_three),
    );
    let mut w_mix = [1.0f64; 5];
    w_mix[0] = 0.0;
    w_mix[mtp_l] = 3.0;
    let rank_mix = rank_nemochonk_experts_by_profile_weighted(
        Some(&profile),
        n_layers,
        n_expert,
        &all_items,
        Some(&w_mix),
    );
    let top_mtp_all = rank_w3[..n_expert].iter().all(|&(il, _)| il == mtp_l);
    let mix_tiers_ok = rank_mix[..n_expert].iter().all(|&(il, _)| il == mtp_l)
        && rank_mix[n_expert..n_expert * 4]
            .iter()
            .all(|&(il, _)| il >= 1 && il < mtp_l)
        && rank_mix[n_expert * 4..].iter().all(|&(il, _)| il == 0);
    step += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        rank_none == rank_base && rank_ones == rank_base && top_mtp_all && mix_tiers_ok,
        "rank_nemochonk_experts_by_profile_weighted preserves unweighted identity and enforces strict 3-tier priority ordering (including 0-count tail experts)",
        || format!("top_mtp={top_mtp_all} mix_ok={mix_tiers_ok}"),
    )?;
    stats.checks_passed += 1;
    stats.transitions_checked += 1;

    let mut vcfg = VcachePolicyConfig::default();
    vcfg.min_floor_slots = 2;
    let zone_a_slots = 32usize;
    for &wm in &[0.0f64, 1.0, 3.0] {
        for &arena_excl in &[false, true] {
            for &use_prof in &[false, true] {
                step += 1;
                stats.transitions_checked += 1;
                let mut lw = [1.0f64; 5];
                lw[mtp_l] = wm;
                let strides = if wm > 0.0 { padded_strides } else { unit_strides };
                let prof_opt = if use_prof {
                    Some(profile.as_slice())
                } else {
                    None
                };
                let mut vc = NemoChonkVcache::new_with_global_zone_a_weighted(
                    &strides,
                    n_expert,
                    target_bytes,
                    zone_a_slots,
                    true,
                    arena_excl,
                    prof_opt,
                    Some(&lw),
                    vcfg.clone(),
                    DaxThrottleConfig::default(),
                    DaxCachePriorConfig::default(),
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "new_weighted_vc", e))?;
                vc.verify_invariants()
                    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "vc_inv", e))?;
                let (tot_v, tot_z, tot_o) = vc.count_tiers();
                let mut sum_v = 0usize;
                let mut sum_z = 0usize;
                let mut sum_o = 0usize;
                for il in 0..n_layers {
                    let (lv, lz, lo) = vc.count_layer_tiers(il);
                    sum_v += lv;
                    sum_z += lz;
                    sum_o += lo;
                }
                let (mtp_v, mtp_z, mtp_o) = vc.count_layer_tiers(mtp_l);
                let mtp_zero_optane = wm <= 1.0
                    || (mtp_o == 0
                        && mtp_v + mtp_z == n_expert
                        && (0..n_expert).all(|e| {
                            vc.lookup_tier(mtp_l, e) != NemoChonkExpertTier::OptaneDax
                        }));
                let mtp_zero_vram = wm > 0.0 || mtp_v == 0;

                let (cmds, _) = vc.record_step(mtp_l, &[0, 1, 14, 15], 1_000_000, 25, 62, true, 1, 0.9, 1.1);
                for cmd in cmds {
                    vc.complete_promotion(cmd);
                }
                vc.verify_invariants()
                    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "vc_inv_after", e))?;
                let (av, az, ao) = vc.count_tiers();
                let oob_zero = vc.count_layer_tiers(n_layers) == (0, 0, 0);

                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    sum_v == tot_v
                        && sum_z == tot_z
                        && sum_o == tot_o
                        && tot_v + tot_z + tot_o == n_layers * n_expert
                        && av + az + ao == n_layers * n_expert
                        && mtp_zero_optane
                        && mtp_zero_vram
                        && oob_zero,
                    "weighted NemoChonkVcache enforces tier conservation, 0 Optane spill for w=3.0 MTP layer, and 0 VRAM for w=0.0 MTP layer across promotions",
                    || {
                        format!(
                            "wm={wm} excl={arena_excl} prof={use_prof} mtp=({mtp_v},{mtp_z},{mtp_o}) tot=({tot_v},{tot_z},{tot_o})"
                        )
                    },
                )?;
                stats.checks_passed += 1;
                stats.states_explored += 1;
            }
        }
    }

    Ok(stats)
}

fn run_bmc_wave2_elastic_kv_and_qwen4_guard() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_nemochonk_wave2_elastic_kv_and_qwen4_guard";
    let mut stats = BmcStats::default();
    let mut step = 0u64;

    for draft_head_1bit in [false, true] {
        for has_dflash2 in [false, true] {
            step += 1;
            stats.transitions_checked += 1;
            let got = ti_qwen4::config::should_alloc_draft_head_1bit(draft_head_1bit, has_dflash2);
            let exp = draft_head_1bit && has_dflash2;
            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                got == exp,
                "should_alloc_draft_head_1bit allocates strictly when both draft_head_1bit and DFlash-2 are active",
                || format!("flag={draft_head_1bit} dflash2={has_dflash2} got={got} exp={exp}"),
            )?;
            stats.checks_passed += 1;
        }
    }

    let gran = 2usize * 1024 * 1024;
    for kv_grow in [false, true] {
        for can_evict in [false, true] {
            for vmm_gran in [None, Some(0usize), Some(gran)] {
                for (max_slots, max_ctx) in [(1usize, 4096usize), (1, 16384), (2, 4096), (2, 262144)] {
                    step += 1;
                    stats.transitions_checked += 1;
                    let got = elastic_kv_should_enable(kv_grow, max_slots, max_ctx, vmm_gran, can_evict);
                    let exp = kv_grow
                        && can_evict
                        && vmm_gran == Some(gran)
                        && (max_slots > 1 || max_ctx > NC_KV_VMM_INIT_TOKENS);
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        step,
                        got == exp,
                        "elastic_kv_should_enable gates on kv_grow, CPU/Optane backing, VMM granularity, and >4K or multi-slot context",
                        || format!("kv_grow={kv_grow} evict={can_evict} gran={vmm_gran:?} slots={max_slots} ctx={max_ctx} got={got} exp={exp}"),
                    )?;
                    stats.checks_passed += 1;
                }
            }
        }
    }

    let max_ctx = 262_144usize;
    let row_b = 512usize;
    let cap_chunks = max_ctx.saturating_mul(row_b).div_ceil(gran);
    let mut prev_chunks = 0usize;
    for &toks in &[0usize, 1, 128, 4096, 4097, 8192, 16384, 24576, 65536, 131072, 262144, 300000] {
        step += 1;
        stats.transitions_checked += 1;
        let ch = elastic_kv_target_chunks(toks, max_ctx, row_b, gran, cap_chunks);
        let eff_toks = toks.min(max_ctx);
        let covers = ch.saturating_mul(gran) >= eff_toks.saturating_mul(row_b);
        let zero_ok = toks > 0 || ch == 0;
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            ch >= prev_chunks && ch <= cap_chunks && covers && zero_ok,
            "elastic_kv_target_chunks is monotonic, bounded by capacity_chunks, 0 at 0, and covers requested bytes",
            || format!("toks={toks} ch={ch} prev={prev_chunks} cap={cap_chunks}"),
        )?;
        prev_chunks = ch;
        stats.checks_passed += 1;
    }

    let mut nano_kv_cfg = make_mini_bmc_model()
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "make_mini_bmc_model", e))?
        .cfg;
    nano_kv_cfg.n_layer = 32;
    nano_kv_cfg.n_layer_nextn = 1;
    nano_kv_cfg.context_length = max_ctx;
    nano_kv_cfg.head_dim = 256;
    nano_kv_cfg.value_head_dim = 256;
    nano_kv_cfg.indexer_head_dim = 128;
    let mut n_kv_per_layer = vec![0usize; 33];
    for &il in &[4usize, 9, 14, 19, 24, 29, 32] {
        n_kv_per_layer[il] = 1;
    }
    nano_kv_cfg.n_head_kv_per_layer = n_kv_per_layer;
    for (kv_q, min_savings_mib) in [(NemoChonkKvQuant::F16, 4300usize), (NemoChonkKvQuant::Q8_0, 2200usize)] {
        step += 1;
        stats.transitions_checked += 1;
        let eager_bytes = 2usize
            .saturating_mul(max_ctx)
            .saturating_mul(nano_kv_cfg.kv_and_indexer_bytes_per_tok(kv_q));
        let init_bytes = elastic_kv_init_vram_bytes(&nano_kv_cfg, kv_q, max_ctx, gran);
        let savings_mib = eager_bytes.saturating_sub(init_bytes) >> 20;
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            init_bytes > 0 && init_bytes % gran == 0 && savings_mib >= min_savings_mib,
            "Nano-95B 2x256K elastic VMM KV init stays 2 MiB aligned and frees >= 2.2-4.3 GiB for vcache",
            || format!("kv={kv_q:?} eager_mib={} init_mib={} savings_mib={savings_mib}", eager_bytes >> 20, init_bytes >> 20),
        )?;
        stats.checks_passed += 1;
    }

    for (raw, exp) in [("0", Some(false)), ("false", Some(false)), ("1", Some(true)), ("true", Some(true)), ("bogus", None)] {
        step += 1;
        stats.transitions_checked += 1;
        let parsed = NemoChonkRuntimeConfig::parse_from(|k| {
            if k == "TI_NEMOCHONK_KV_GROW" {
                Some(raw.to_string())
            } else {
                None
            }
        });
        let ok = match exp {
            Some(v) => parsed.as_ref().is_ok_and(|c| c.kv_grow == v),
            None => parsed.is_err(),
        };
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            ok,
            "TI_NEMOCHONK_KV_GROW parses booleans and fails explicitly on invalid values",
            || format!("raw={raw:?} parsed={parsed:?}"),
        )?;
        stats.checks_passed += 1;
    }

    let vcfg = VcachePolicyConfig {
        mode: VcacheMode::Global,
        min_floor_slots: 1,
        max_swaps_per_layer: 2,
        admit_min_score: 0.0,
        ema_decay_override: Some(0.8),
        deterministic: false,
    };
    let mut excl_vc = NemoChonkVcache::new_with_global_zone_a_weighted(
        &[1024, 1024],
        6,
        4096,
        12,
        false,
        true,
        None,
        None,
        vcfg.clone(),
        DaxThrottleConfig::default(),
        DaxCachePriorConfig::disabled(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "excl_vc", e))?;
    step += 1;
    stats.transitions_checked += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        !excl_vc.can_evict_vram_without_copy() && excl_vc.shrink_pool_tail(0, 2).is_err(),
        "arena_exclusive without Optane DAX rejects shrink_pool_tail fail-closed",
        || "exclusive vcache unexpectedly permitted tail shrink".to_string(),
    )?;
    stats.checks_passed += 1;

    for allow_dax in [false, true] {
        let mut vc = NemoChonkVcache::new_with_global_zone_a_weighted(
            &[1024, 1024, 2048],
            6,
            10240,
            if allow_dax { 6 } else { 18 },
            allow_dax,
            false,
            None,
            None,
            vcfg.clone(),
            DaxThrottleConfig::default(),
            DaxCachePriorConfig::disabled(),
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "elastic_vc", e))?;
        step += 1;
        stats.states_explored += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            vc.can_evict_vram_without_copy(),
            "zone_a_inclusive or Optane-backed vcache permits lossless VRAM tail eviction",
            || format!("allow_dax={allow_dax}"),
        )?;
        stats.checks_passed += 1;

        let init_slots_p0 = vc.policy().pools()[0].n_slots;
        let shrink_to = init_slots_p0 / 2;
        let evicted = vc
            .shrink_pool_tail(0, shrink_to)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "shrink_pool_tail", e))?;
        vc.verify_invariants()
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "vc_inv_after_shrink", e))?;
        let (v1, z1, o1) = vc.count_tiers();
        step += 1;
        stats.transitions_checked += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            vc.policy().pools()[0].n_slots == shrink_to
                && evicted.len() == init_slots_p0 - shrink_to
                && evicted.iter().all(|&(il, eid)| vc.lookup_vram_slot(il, eid).is_none())
                && v1 + z1 + o1 == 18,
            "shrink_pool_tail evicts exact tail experts and preserves tier conservation & invariants",
            || format!("allow_dax={allow_dax} init={init_slots_p0} shrink={shrink_to} ev={} tiers=({v1},{z1},{o1})", evicted.len()),
        )?;
        stats.checks_passed += 1;

        let added_slots = vc.grow_pool_tail(0, init_slots_p0);
        vc.verify_invariants()
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "vc_inv_after_grow", e))?;
        step += 1;
        stats.transitions_checked += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            added_slots == init_slots_p0 - shrink_to && vc.policy().pools()[0].n_slots == init_slots_p0,
            "grow_pool_tail restores exact free tail slots without corrupting resident experts",
            || format!("added={added_slots} exp={}", init_slots_p0 - shrink_to),
        )?;
        stats.checks_passed += 1;

        let mut saw_free_slot_promote = false;
        let mut saw_promoting_shrink_err = false;
        for round in 0..8usize {
            let il = round % 2;
            let miss_eids: Vec<usize> = (0..6)
                .filter(|&e| vc.lookup_vram_slot(il, e).is_none())
                .take(3)
                .collect();
            if miss_eids.is_empty() {
                continue;
            }
            let (cmds, _) = vc.record_step(il, &miss_eids, 0, 25, 62, true, 2, 0.9, 1.05);
            for &cmd in &cmds {
                if cmd.pool_idx == 0 && cmd.victim_il == usize::MAX {
                    saw_free_slot_promote = true;
                    if vc.shrink_pool_tail(0, cmd.slot).is_err() {
                        saw_promoting_shrink_err = true;
                    }
                }
            }
            for cmd in cmds {
                vc.complete_promotion(cmd);
            }
            vc.verify_invariants()
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "vc_inv_after_refill", e))?;
        }
        let (v2, z2, o2) = vc.count_tiers();
        step += 1;
        stats.transitions_checked += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            saw_free_slot_promote
                && saw_promoting_shrink_err
                && v2 > v1
                && v2 + z2 + o2 == 18,
            "regrown tail slots promote via free-slot path (victim_il == usize::MAX), block shrink while in-flight, and refill VRAM cleanly",
            || format!("allow_dax={allow_dax} free_prom={saw_free_slot_promote} prom_err={saw_promoting_shrink_err} v1={v1} v2={v2} tiers=({v2},{z2},{o2})"),
        )?;
        stats.checks_passed += 1;
        stats.states_explored += 1;
    }

    let nano_fe = 4096usize;
    let nano_dl = 768usize;
    let nano_topk = 10usize;
    let nano_w_elems = nano_fe * nano_dl;
    let nano_stride = 3_342_336usize;
    let nano_lay = SpanActSlabLayout::compute_with_w_f16(
        MAX_SINGLE_PASS_SPAN_TOKENS,
        nano_dl,
        nano_topk,
        nano_w_elems,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "nano_span_slab_w_f16", e))?;
    let nano_pool_caps = [(3923usize, nano_stride)];
    let nano_borrow_cap = max_borrowable_span_tokens_with_w_f16(
        &nano_pool_caps,
        DEFAULT_SPAN_BORROW_SLOTS,
        nano_dl,
        nano_topk,
        nano_w_elems,
        MAX_SINGLE_PASS_SPAN_TOKENS,
    );
    let nano_small_vc = NemoChonkVcache::new_with_global_zone_a_weighted(
        &[nano_stride, nano_stride],
        64,
        64 * nano_stride,
        128,
        false,
        false,
        None,
        None,
        vcfg,
        DaxThrottleConfig::default(),
        DaxCachePriorConfig::disabled(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "nano_small_vc", e))?;
    let nano_plan = select_span_vram_borrow_plan(
        &nano_small_vc,
        &[(64usize, nano_stride)],
        nano_lay.total_bytes,
        DEFAULT_SPAN_BORROW_SLOTS,
        nano_stride,
        nano_stride,
    );
    step += 1;
    stats.transitions_checked += 1;
    let slab_ok = nano_plan.slab.is_some_and(|sb| {
        sb.aligned_byte_off % SPAN_ACT_SLAB_ALIGN == 0
            && sb.aligned_byte_off + nano_lay.total_bytes <= sb.base_byte_off + sb.backup_bytes
            && nano_plan.pcie_slots.len() == DEFAULT_SPAN_BORROW_SLOTS
            && nano_plan
                .pcie_slots
                .iter()
                .all(|p| p.slot < sb.slot_start || p.slot >= sb.slot_start + sb.n_slots)
    });
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        nano_w_elems > ti_nemochonk::ptx::NEMOCHONK_L2_W_TILE_MAX_ELEMS
            && nano_lay.w_f16_bytes == nano_w_elems * 2
            && nano_lay.w_f16_off >= nano_lay.weights_off + nano_lay.weights_bytes
            && nano_lay.w_f16_off % SPAN_ACT_SLAB_ALIGN == 0
            && nano_lay.total_bytes >= nano_lay.w_f16_off + nano_lay.w_f16_bytes
            && nano_borrow_cap == MAX_SINGLE_PASS_SPAN_TOKENS
            && slab_ok,
        "Nano-95B fe=4096 dl=768 packs 6 MiB d_span_w_f16 inside borrowed contiguous vcache slab (0 B permanent VRAM) cleanly at 24K",
        || {
            format!(
                "w_elems={nano_w_elems} total_mib={} borrow_cap={nano_borrow_cap} slab={:?}",
                nano_lay.total_bytes >> 20,
                nano_plan.slab
            )
        },
    )?;
    stats.checks_passed += 1;
    stats.states_explored += 1;

    Ok(stats)
}

pub fn run_bmc_nemochonk() -> Result<BmcStats, SimFailure> {
    let s1 = run_bmc_mtp3_rollback()?;
    let s2 = run_bmc_router_and_relu2_edges()?;
    let s3 = run_bmc_three_tier_vcache_dax()?;
    let s4 = run_bmc_batched_mtp_verify()?;
    let s5 = run_bmc_vcache_profile_and_liveness()?;
    let s6 = run_bmc_adaptive_mtp_gate()?;
    let s7 = run_bmc_optane_dax_direct_store()?;
    let s8 = run_bmc_miss_coexec()?;
    let s9 = run_bmc_vcache_borrow_span_scoped()?;
    let s10 = run_bmc_arena_exclusive_tier_conservation()?;
    let s11 = run_bmc_trunk_q4k_memory_budget()?;
    let s12 = run_bmc_shortlist_and_rejection_unbiasedness()?;
    let s13 = run_bmc_wave_a6_mtp_weighted_vcache()?;
    let s14 = run_bmc_wave2_elastic_kv_and_qwen4_guard()?;
    Ok(BmcStats {
        states_explored: s1.states_explored
            + s2.states_explored
            + s3.states_explored
            + s4.states_explored
            + s5.states_explored
            + s6.states_explored
            + s7.states_explored
            + s8.states_explored
            + s9.states_explored
            + s10.states_explored
            + s11.states_explored
            + s12.states_explored
            + s13.states_explored
            + s14.states_explored,
        transitions_checked: s1.transitions_checked
            + s2.transitions_checked
            + s3.transitions_checked
            + s4.transitions_checked
            + s5.transitions_checked
            + s6.transitions_checked
            + s7.transitions_checked
            + s8.transitions_checked
            + s9.transitions_checked
            + s10.transitions_checked
            + s11.transitions_checked
            + s12.transitions_checked
            + s13.transitions_checked
            + s14.transitions_checked,
        checks_passed: s1.checks_passed
            + s2.checks_passed
            + s3.checks_passed
            + s4.checks_passed
            + s5.checks_passed
            + s6.checks_passed
            + s7.checks_passed
            + s8.checks_passed
            + s9.checks_passed
            + s10.checks_passed
            + s11.checks_passed
            + s12.checks_passed
            + s13.checks_passed
            + s14.checks_passed,
    })
}

pub fn run(_cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let st = run_bmc_nemochonk()?;
    Ok(SimReport {
        suite: SUITE,
        seeds_run: 1,
        ticks_total: st.transitions_checked,
        checks_passed: st.checks_passed,
    })
}
