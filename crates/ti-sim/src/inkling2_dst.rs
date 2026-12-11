use std::collections::BTreeMap;

use ti_cuda::validate_sm75_static_smem;
use ti_format::gguf::{GgufModel, GGUF_MAGIC};
use ti_inkling2::config::{
    plan_inkling2_vram_budget, Inkling2AttentionKind, Inkling2BudgetInput, Inkling2Config,
    Inkling2KvQuant, Inkling2RuntimeConfig, INKLING2_CUDA_SLAB_BYTES,
    INKLING2_DEFAULT_CUDA_OVERHEAD_MIB, INKLING2_VRAM_HARD_CAP_MIB,
};
use ti_inkling2::dspark::{Inkling2DsparkConfig, Inkling2SpecSession, Inkling2SpecVerifyState};
use ti_inkling2::loop_state::{Inkling2LoopState, LoopSchedule, LoopStage, SpecCheckpointPhase};
use ti_inkling2::ptx::{audit_ptx_sm75, INKLING2_CUDA_SRC, INKLING2_MAX_CTA_SMEM_BYTES};
use ti_kv::{KvDtype, PagedKvPool};

use crate::harness::{
    check_invariant, run_seeds_parallel, sim_threads, FaultConfig, SimConfig, SimFailure,
    SimReport, SimRng, TempFileGuard,
};

const SUITE: &str = "inkling2_dst";

#[inline]
fn fold_trace(acc: &mut u64, v: u64) {
    *acc = acc
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(v ^ (*acc >> 31));
}

fn run_static_invariants_once() -> Result<u64, SimFailure> {
    let scenario = "inkling2_static_invariants";
    let seed = 0u64;
    let mut checks = 0u64;

    let cfg = Inkling2Config::official_mini();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        cfg.validate().is_ok()
            && cfg.n_layer_phys == 24
            && cfg.n_logical_layers() == 48
            && cfg.n_swa_phys() == 20
            && cfg.n_global_phys() == 4
            && cfg.n_swa_logical() == 40
            && cfg.n_global_logical() == 8
            && cfg.n_embd == 2304
            && cfg.vocab_size_padded == 201_024
            && cfg.vocab_size_unpadded == 200_058
            && cfg.q_dim() == 3072
            && cfg.kv_dim() == 1024
            && cfg.rel_dim() == 384
            && cfg.sconv_channels() == 6656
            && cfg.n_shared_experts == 0
            && cfg.n_expert == 128
            && cfg.n_expert_used == 8
            && cfg.attn_kind(0) == Inkling2AttentionKind::SlidingWindow { window: 1024 }
            && cfg.attn_kind(5) == Inkling2AttentionKind::GlobalNoPeRel
            && cfg.attn_kind(11) == Inkling2AttentionKind::GlobalNoPeRel
            && cfg.attn_kind(17) == Inkling2AttentionKind::GlobalNoPeRel
            && cfg.attn_kind(23) == Inkling2AttentionKind::GlobalNoPeRel,
        "Inkling-2-Mini official geometry matches 24 phys / 48 logical 5:1 SWA-1024/global MoE",
        || format!("logical={} swa={} global={}", cfg.n_logical_layers(), cfg.n_swa_logical(), cfg.n_global_logical()),
    )?;
    checks += 1;

    let sched = LoopSchedule::from_config(&cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "LoopSchedule::from_config", e))?;
    sched
        .verify_bijection()
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "verify_bijection", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        sched.visits.len() == 48
            && sched.visits[5].stage == LoopStage::Prelude
            && sched.visits[6].stage == LoopStage::Core { pass: 0 }
            && !sched.visits[6].is_pass_reset
            && sched.visits[18].stage == LoopStage::Core { pass: 1 }
            && sched.visits[18].phys_layer == 6
            && sched.visits[18].cache_slot == 24
            && sched.visits[18].is_pass_reset
            && sched.visits[18].has_cross_pass_msg
            && sched.visits[30].stage == LoopStage::Core { pass: 2 }
            && sched.visits[30].phys_layer == 6
            && sched.visits[30].cache_slot == 36
            && sched.visits[30].is_pass_reset
            && sched.visits[42].stage == LoopStage::Coda
            && sched.visits[42].phys_layer == 18
            && sched.visits[42].cache_slot == 18,
        "LoopSchedule maps 48 visits to 48 disjoint cache slots with exact pass-reset points",
        || format!("v18={:?} v30={:?} v42={:?}", sched.visits[18], sched.visits[30], sched.visits[42]),
    )?;
    checks += 1;

    let ds_cfg = Inkling2DsparkConfig::official_mini();
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        ds_cfg.validate(cfg.n_logical_layers()).is_ok()
            && ds_cfg.num_hidden_layers == 3
            && ds_cfg.is_swa == [true, false, true]
            && ds_cfg.block_size == 8
            && ds_cfg.max_draft_tokens() == 7
            && ds_cfg.target_layer_ids == [5, 23, 41, 48]
            && ds_cfg.markov_rank == 256
            && ds_cfg.has_markov_context
            && !ds_cfg.has_confidence_head,
        "Inkling-2-Mini 0.32B DSpark config matches 3L [T,F,T] block-8 taps [5,23,41,48] RNN-Markov-256",
        || format!("ds_cfg={ds_cfg:?}"),
    )?;
    checks += 1;

    let mut env_ok = BTreeMap::new();
    env_ok.insert("TI_INKLING2_THREADS", "8");
    env_ok.insert("TI_INKLING2_MAX_CONTEXT", "32768");
    env_ok.insert("TI_INKLING2_VRAM_CAP_MIB", "21504");
    env_ok.insert("TI_INKLING2_KV_QUANT", "fp16");
    env_ok.insert("TI_INKLING2_DSPARK_ENABLED", "1");
    let parsed_ok = Inkling2RuntimeConfig::parse_from(|k| env_ok.get(k).map(|s| (*s).to_string()));
    let mut env_bad_vram = env_ok.clone();
    env_bad_vram.insert("TI_INKLING2_VRAM_CAP_MIB", "22000");
    let bad_vram =
        Inkling2RuntimeConfig::parse_from(|k| env_bad_vram.get(k).map(|s| (*s).to_string()));
    let mut env_bad_kv = env_ok;
    env_bad_kv.insert("TI_INKLING2_KV_QUANT", "q2_0");
    let bad_kv = Inkling2RuntimeConfig::parse_from(|k| env_bad_kv.get(k).map(|s| (*s).to_string()));
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        parsed_ok.is_ok() && bad_vram.is_err() && bad_kv.is_err(),
        "Inkling2RuntimeConfig accepts valid env and rejects > 21504 MiB VRAM or bad KV quant",
        || format!("ok={parsed_ok:?} vram={bad_vram:?} kv={bad_kv:?}"),
    )?;
    checks += 1;

    let base_inp = Inkling2BudgetInput {
        trunk_vram_bytes: 2_120 * 1024 * 1024,
        experts_vram_bytes: 8_800 * 1024 * 1024,
        loop_ctrl_vram_bytes: 160 * 1024 * 1024,
        dspark_vram_bytes: 610 * 1024 * 1024,
        max_context: 32_768,
        max_slots: 1,
        kv_quant: Inkling2KvQuant::Fp16,
        vram_cap_bytes: INKLING2_VRAM_HARD_CAP_MIB * 1024 * 1024,
        scratch_vram_bytes: 512 * 1024 * 1024,
        cuda_overhead_bytes: INKLING2_DEFAULT_CUDA_OVERHEAD_MIB * 1024 * 1024,
    };
    let plan = plan_inkling2_vram_budget(&cfg, &base_inp).map_err(|e| {
        SimFailure::new(
            SUITE,
            scenario,
            seed,
            4,
            "pure-VRAM 10.64 GiB IQ3_S + DSpark + 32K FP16 KV must fit <= 21504 MiB",
            e,
        )
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        plan.total_vram_bytes <= INKLING2_VRAM_HARD_CAP_MIB * 1024 * 1024
            && plan.n_logical_slots == 48
            && plan.n_swa_slots == 40
            && plan.n_global_slots == 8
            && plan.host_offload_experts == 0
            && plan.sconv_state_bytes > 0,
        "pure-VRAM Inkling-2-Mini budget accounts for all 48 KV + SConv slots with zero host offload",
        || format!("plan={plan:?}"),
    )?;

    let mut over_cap = base_inp.clone();
    over_cap.vram_cap_bytes = (INKLING2_VRAM_HARD_CAP_MIB + 64) * 1024 * 1024;
    let mut over_ctx = base_inp;
    over_ctx.max_context = 524_288;
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        plan_inkling2_vram_budget(&cfg, &over_cap).is_err()
            && plan_inkling2_vram_budget(&cfg, &over_ctx).is_err(),
        "budget planner rejects cap > 21504 MiB and over-VRAM KV allocations",
        || "expected budget rejection".to_string(),
    )?;
    checks += 2;

    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        validate_sm75_static_smem(INKLING2_MAX_CTA_SMEM_BYTES).is_ok()
            && INKLING2_MAX_CTA_SMEM_BYTES <= 17_920,
        "INKLING2_MAX_CTA_SMEM_BYTES respects Turing sm_75 17,920 B cap",
        || format!("smem={INKLING2_MAX_CTA_SMEM_BYTES}"),
    )?;
    for sym in [
        "k_inkling2_rmsnorm_f32",
        "k_inkling2_l2_clip_f32",
        "k_inkling2_sconv4_f32",
        "k_inkling2_gqa_rel_sink_f32",
        "k_inkling2_situ_f32",
        "k_inkling2_gemv_det_kt576_f32",
        "k_inkling2_dspark_rnn_step_f32",
        "k_inkling2_dspark_markov_logits_f32",
    ] {
        check_invariant(
            SUITE,
            scenario,
            seed,
            7,
            INKLING2_CUDA_SRC.contains(sym),
            "INKLING2_CUDA_SRC exports all required sm_75 kernels",
            || format!("missing kernel symbol {sym}"),
        )?;
    }
    for banned in [
        "m16n8k16",
        "m16n8k32",
        "cp.async",
        ".bf16",
        ".tf32",
        "nv_bfloat16",
        "cuda_bf16.h",
        "wgmma.",
    ] {
        check_invariant(
            SUITE,
            scenario,
            seed,
            8,
            !INKLING2_CUDA_SRC.contains(banned),
            "INKLING2_CUDA_SRC contains zero banned sm_80+ tokens",
            || format!("found banned token {banned}"),
        )?;
    }
    let clean_ptx = ".version 6.5\n.target sm_75\n.address_size 64\n.visible .entry k_ok() { ret; }\n";
    let bad_ptx = ".version 7.0\n.target sm_75\n.visible .entry k_bad() { cp.async.ca.shared.global [%r0], [%rd0], 4; ret; }\n";
    check_invariant(
        SUITE,
        scenario,
        seed,
        9,
        audit_ptx_sm75(clean_ptx).is_ok() && audit_ptx_sm75(bad_ptx).is_err(),
        "audit_ptx_sm75 accepts sm_75 PTX and rejects cp.async",
        || "audit_ptx_sm75 failed".to_string(),
    )?;
    checks += 18;

    Ok(checks)
}

fn scaled_48_slot_config() -> Inkling2Config {
    let mut cfg = Inkling2Config::official_mini();
    cfg.n_embd = 8;
    cfg.vocab_size_padded = 32;
    cfg.vocab_size_unpadded = 32;
    cfg.n_head = 2;
    cfg.n_head_kv = 1;
    cfg.head_dim = 4;
    cfg.d_rel = 2;
    cfg.rel_extent = 16;
    cfg.sliding_window = 16;
    cfg.n_expert = 4;
    cfg.n_expert_used = 2;
    cfg.n_ff_exp = 8;
    cfg.loop_cfg.gate_rank = 4;
    cfg
}

fn run_loop_sconv_kv_rollback_dst(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "inkling2_48slot_sconv_kv_rollback_dst";
    let mut rng = SimRng::new(seed ^ 0x1A2B_4850_0001);
    let faults = FaultConfig::for_seed(seed);
    let mut trace_hash = seed ^ 0x1A2B_0001;
    let cfg = scaled_48_slot_config();
    let max_seq = 128usize;

    let is_swa_logical: Vec<bool> = (0..cfg.n_logical_layers())
        .map(|slot| cfg.is_swa[cfg.slot_to_phys(slot)])
        .collect();
    let max_blocks = 32usize;
    let max_rings = 2usize;
    let mut pool = PagedKvPool::new(is_swa_logical, cfg.sliding_window, KvDtype::Fp16, max_blocks, max_rings);
    let (mut seq, _) = pool
        .allocate_seq(&[])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "allocate_seq", e))?;

    let mut loop_state = Inkling2LoopState::new(&cfg, max_seq)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "Inkling2LoopState::new", e))?;
    let mut spec = Inkling2SpecSession::new(8)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "Inkling2SpecSession::new", e))?;

    let n_ch = cfg.sconv_channels();
    let kvd = cfg.kv_dim();
    let static_w: Vec<f32> = (0..n_ch * 4).map(|i| ((i as f32) * 0.13).sin() * 0.3).collect();
    let mut committed_tokens: Vec<i32> = Vec::new();
    let mut checks = 0u64;

    let apply_one_token = |st: &mut Inkling2LoopState, pos: usize, tok: i32| -> Result<(), String> {
        let mut x = vec![0.0f32; n_ch];
        let mut out = vec![0.0f32; n_ch];
        let mut k_vec = vec![0.0f32; kvd];
        let mut v_vec = vec![0.0f32; kvd];
        for slot in 0..st.schedule.n_logical_slots {
            for c in 0..n_ch {
                x[c] = (((tok as usize) * 31 + slot * 7 + c) as f32 * 0.09).sin();
            }
            st.sconv
                .slot_mut(slot)
                .step_channel_slice(0, &x, &static_w, None, &mut out)?;
            for d in 0..kvd {
                k_vec[d] = out[d];
                v_vec[d] = out[kvd + d];
            }
            st.kv_slots[slot].write(pos, &k_vec, &v_vec)?;
        }
        st.record_step_committed(pos)
    };

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        spec.commit_or_rollback(&mut pool, &mut seq, &mut loop_state, 0, None).is_err()
            && spec.abort_rollback(&mut pool, &mut seq, &mut loop_state).is_err()
            && spec.begin_verify(&mut pool, &mut seq, &mut loop_state, &[]).is_err()
            && spec.begin_verify(&mut pool, &mut seq, &mut loop_state, &[1; 8]).is_err()
            && *spec.state() == Inkling2SpecVerifyState::Idle
            && seq.seq_len == 0
            && loop_state.seq_len == 0,
        "Inkling2SpecSession rejects Idle commit/abort and invalid draft_tokens bounds without mutating state",
        || format!("state={:?} seq_len={}", spec.state(), seq.seq_len),
    )?;
    checks += 1;

    for tick in 0..ticks {
        if committed_tokens.len() + 10 >= max_seq {
            pool.free_seq(seq);
            let (fresh, _) = pool
                .allocate_seq(&[])
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "re-allocate_seq", e))?;
            seq = fresh;
            loop_state.reset();
            committed_tokens.clear();
        }

        let k = rng.range_usize(1, 7);
        let anchor_tok = rng.range_i32(1, 31);
        let drafts: Vec<i32> = (0..k).map(|_| rng.range_i32(1, 31)).collect();
        let slots = spec
            .begin_verify(&mut pool, &mut seq, &mut loop_state, &drafts)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "begin_verify", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            slots.len() == k + 1
                && seq.seq_len == committed_tokens.len() + k + 1
                && *spec.state()
                    == Inkling2SpecVerifyState::Verifying {
                        orig_len: committed_tokens.len(),
                        draft_len: k,
                    }
                && spec.begin_verify(&mut pool, &mut seq, &mut loop_state, &[1]).is_err()
                && spec
                    .commit_or_rollback(&mut pool, &mut seq, &mut loop_state, k + 1, None)
                    .is_err(),
            "begin_verify reserves draft_len + 1 KV slots, enters Verifying, and rejects overlapping verify or accepted > draft_len",
            || format!("slots={} seq_len={}", slots.len(), seq.seq_len),
        )?;

        let orig_len = committed_tokens.len();
        let mut per_step_snaps = Vec::with_capacity(k + 1);
        let mut verify_toks = Vec::with_capacity(k + 1);
        verify_toks.push(anchor_tok);
        verify_toks.extend_from_slice(&drafts);
        for (i, &t) in verify_toks.iter().enumerate() {
            apply_one_token(&mut loop_state, orig_len + i, t)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "apply_one_token", e))?;
            per_step_snaps.push(loop_state.sconv.snapshot());
        }

        if rng.chance(faults.cancel_pct as u64, 100) {
            let rolled = spec
                .abort_rollback(&mut pool, &mut seq, &mut loop_state)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "abort_rollback", e))?;
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                rolled == orig_len
                    && seq.seq_len == orig_len
                    && loop_state.seq_len == orig_len
                    && loop_state.phase == SpecCheckpointPhase::Idle,
                "abort_rollback restores exact pre-speculate KV and SConv state",
                || format!("rolled={rolled} orig={orig_len}"),
            )?;
            fold_trace(&mut trace_hash, (rolled as u64) << 4);
        } else {
            let accepted = if rng.chance(faults.reject_draft_pct as u64, 100) {
                0
            } else {
                rng.range_usize(0, k)
            };
            let snap = &per_step_snaps[accepted];
            let committed = spec
                .commit_or_rollback(&mut pool, &mut seq, &mut loop_state, accepted, Some(snap))
                .map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, tick, "commit_or_rollback", e)
                })?;
            for &t in &verify_toks[..=accepted] {
                committed_tokens.push(t);
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                committed == committed_tokens.len()
                    && seq.seq_len == committed_tokens.len()
                    && loop_state.seq_len == committed_tokens.len()
                    && *spec.state() == Inkling2SpecVerifyState::Idle,
                "commit_or_rollback keeps exact accepted + 1 length across all 48 slots",
                || format!("committed={committed} expected={}", committed_tokens.len()),
            )?;
            fold_trace(&mut trace_hash, ((committed as u64) << 8) | ((accepted as u64) + 1));
        }

        loop_state
            .verify_invariants()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "loop_state invariants", e))?;
        pool.check_invariants()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "PagedKvPool invariants", e))?;

        if tick % 16 == 15 {
            let mut replay = Inkling2LoopState::new(&cfg, max_seq)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "replay state", e))?;
            for (pos, &tok) in committed_tokens.iter().enumerate() {
                apply_one_token(&mut replay, pos, tok)
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "replay step", e))?;
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                replay.sconv == loop_state.sconv && replay.kv_slots == loop_state.kv_slots,
                "48-slot SConv and KV state after speculative rollbacks is bit-exact with clean replay",
                || format!("len={} mismatch vs clean replay", committed_tokens.len()),
            )?;
            checks += 1;
        }
        checks += 3;
    }

    pool.free_seq(seq);
    check_invariant(
        SUITE,
        scenario,
        seed,
        ticks,
        pool.active_dsa_blocks() == 0 && pool.free_swa_rings() == max_rings,
        "zero KV block or SWA ring leaks after Inkling-2-Mini speculative rollback cycles",
        || format!("active={} free_rings={}", pool.active_dsa_blocks(), pool.free_swa_rings()),
    )?;
    checks += 1;
    Ok((checks, trace_hash))
}

fn run_pure_vram_budget_fuzz_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "inkling2_pure_vram_budget_fuzz_dst";
    let mut rng = SimRng::new(seed ^ 0x1A2B_B0D6_0002);
    let cfg = Inkling2Config::official_mini();
    let mut checks = 0u64;

    for step in 0..8u64 {
        let kv_quant = if rng.chance(1, 2) {
            Inkling2KvQuant::Fp16
        } else {
            Inkling2KvQuant::Q8_0
        };
        let ctx = 1usize << rng.range_usize(12, 16);
        let experts_mib = rng.range_usize(8_000, 12_500);
        let inp = Inkling2BudgetInput {
            trunk_vram_bytes: 2_120 * 1024 * 1024,
            experts_vram_bytes: experts_mib * 1024 * 1024,
            loop_ctrl_vram_bytes: 160 * 1024 * 1024,
            dspark_vram_bytes: 610 * 1024 * 1024,
            max_context: ctx,
            max_slots: 1,
            kv_quant,
            vram_cap_bytes: INKLING2_VRAM_HARD_CAP_MIB * 1024 * 1024,
            scratch_vram_bytes: 512 * 1024 * 1024,
            cuda_overhead_bytes: INKLING2_DEFAULT_CUDA_OVERHEAD_MIB * 1024 * 1024,
        };
        if let Ok(plan) = plan_inkling2_vram_budget(&cfg, &inp) {
            check_invariant(
                SUITE,
                scenario,
                seed,
                step,
                plan.total_vram_bytes <= inp.vram_cap_bytes
                    && plan.host_offload_experts == 0
                    && plan.n_logical_slots == 48
                    && plan.total_vram_bytes % INKLING2_CUDA_SLAB_BYTES == 0,
                "every accepted Inkling-2-Mini pure-VRAM plan respects watchdog cap and 2 MiB alignment",
                || format!("plan={plan:?}"),
            )?;
            checks += 1;
        }
    }
    Ok(checks)
}

fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_kv_str(buf: &mut Vec<u8>, kv_count: &mut u64, k: &str, v: &str) {
    write_gguf_str(buf, k);
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_gguf_str(buf, v);
    *kv_count += 1;
}

fn push_kv_u32(buf: &mut Vec<u8>, kv_count: &mut u64, k: &str, v: u32) {
    write_gguf_str(buf, k);
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
    *kv_count += 1;
}

fn push_kv_bool(buf: &mut Vec<u8>, kv_count: &mut u64, k: &str, v: bool) {
    write_gguf_str(buf, k);
    buf.extend_from_slice(&7u32.to_le_bytes());
    buf.push(u8::from(v));
    *kv_count += 1;
}

fn push_kv_i32_arr(buf: &mut Vec<u8>, kv_count: &mut u64, k: &str, vals: &[i32]) {
    write_gguf_str(buf, k);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&5u32.to_le_bytes());
    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    *kv_count += 1;
}

fn build_inkling2_i32_heads_gguf(head_count: &[i32], head_count_kv: &[i32]) -> Vec<u8> {
    let mut kv = Vec::new();
    let mut kv_count = 0u64;
    push_kv_str(&mut kv, &mut kv_count, "general.architecture", "inkling2_loop");
    push_kv_u32(&mut kv, &mut kv_count, "inkling2_loop.block_count", 24);
    push_kv_u32(&mut kv, &mut kv_count, "inkling2_loop.context_length", 1_048_576);
    push_kv_u32(&mut kv, &mut kv_count, "inkling2_loop.embedding_length", 2304);
    push_kv_u32(&mut kv, &mut kv_count, "inkling2_loop.vocab_size", 201_024);
    push_kv_u32(&mut kv, &mut kv_count, "inkling2_loop.vocab_size_unpadded", 200_058);
    push_kv_i32_arr(&mut kv, &mut kv_count, "inkling2_loop.attention.head_count", head_count);
    push_kv_i32_arr(&mut kv, &mut kv_count, "inkling2_loop.attention.head_count_kv", head_count_kv);
    push_kv_u32(&mut kv, &mut kv_count, "inkling2_loop.attention.key_length", 128);
    push_kv_u32(&mut kv, &mut kv_count, "inkling2_loop.expert_count", 128);
    push_kv_u32(&mut kv, &mut kv_count, "inkling2_loop.expert_used_count", 8);
    push_kv_u32(&mut kv, &mut kv_count, "inkling2_loop.expert_feed_forward_length", 1152);
    push_kv_u32(&mut kv, &mut kv_count, "inkling2_loop.loop.start", 6);
    push_kv_u32(&mut kv, &mut kv_count, "inkling2_loop.loop.end", 18);
    push_kv_u32(&mut kv, &mut kv_count, "inkling2_loop.loop.count", 3);
    push_kv_u32(&mut kv, &mut kv_count, "inkling2_loop.loop.gate_rank", 64);
    push_kv_bool(&mut kv, &mut kv_count, "inkling2_loop.loop.varying", false);

    let mut out = Vec::with_capacity(64 + kv.len());
    out.extend_from_slice(&GGUF_MAGIC);
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&kv_count.to_le_bytes());
    out.extend_from_slice(&kv);
    let aligned = (out.len() + 31) & !31;
    out.resize(aligned, 0);
    out
}

fn open_synth_gguf(
    tag: &str,
    step: u64,
    bytes: &[u8],
) -> Result<(TempFileGuard, GgufModel), SimFailure> {
    let scenario = "inkling2_gguf_i32_head_count_regression";
    let guard = TempFileGuard::new(tag, step, "gguf");
    std::fs::write(guard.path(), bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "write synthetic GGUF", e.to_string()))?;
    let gm = GgufModel::open(guard.path())
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "GgufModel::open", e.to_string()))?;
    Ok((guard, gm))
}

fn run_gguf_i32_head_count_regression_once() -> Result<u64, SimFailure> {
    let scenario = "inkling2_gguf_i32_head_count_regression";
    let seed = 0u64;
    let mut checks = 0u64;

    let valid_h = [24i32; 24];
    let valid_kv = [8i32; 24];
    let (_g_ok, gm_ok) = open_synth_gguf(
        "inkling2_i32_ok",
        0,
        &build_inkling2_i32_heads_gguf(&valid_h, &valid_kv),
    )?;
    let parsed_ok = Inkling2Config::from_gguf(&gm_ok)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "valid GgufArray::I32 head_count parses", e.to_string()))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        parsed_ok.n_head == 24
            && parsed_ok.n_head_kv == 8
            && parsed_ok.n_layer_phys == 24
            && parsed_ok.n_logical_layers() == 48
            && parsed_ok.vocab_size_padded == 201_024
            && parsed_ok.vocab_size_unpadded == 200_058,
        "Inkling2Config::from_gguf accepts positive GgufArray::I32 head_count and head_count_kv",
        || format!("parsed_ok={parsed_ok:?}"),
    )?;
    checks += 1;

    let mut neg_first = valid_h;
    neg_first[0] = -24;
    let mut neg_mid = valid_h;
    neg_mid[11] = -1;
    let mut neg_kv = valid_kv;
    neg_kv[5] = -8;

    let invalid_cases: [(&str, &[i32], &[i32]); 4] = [
        ("inkling2_i32_neg_first", &neg_first, &valid_kv),
        ("inkling2_i32_neg_mid", &neg_mid, &valid_kv),
        ("inkling2_i32_neg_kv", &valid_h, &neg_kv),
        ("inkling2_i32_empty", &[], &valid_kv),
    ];
    for (idx, (tag, hc, hkv)) in invalid_cases.iter().enumerate() {
        let step = (idx + 1) as u64;
        let (_g, gm) = open_synth_gguf(tag, step, &build_inkling2_i32_heads_gguf(hc, hkv))?;
        let res = Inkling2Config::from_gguf(&gm);
        check_invariant(
            SUITE,
            scenario,
            seed,
            step,
            res.is_err(),
            "Inkling2Config::from_gguf rejects negative or empty GgufArray::I32 head counts",
            || format!("case={tag} unexpectedly succeeded: {res:?}"),
        )?;
        checks += 1;
    }

    Ok(checks)
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    report.checks_passed += run_static_invariants_once()?;
    report.checks_passed += run_gguf_i32_head_count_regression_once()?;

    let ticks = cfg.ticks.max(32);
    let mut first_seed_hash: Option<(u64, u64)> = None;
    let per_seed = run_seeds_parallel(&cfg.seeds, sim_threads(), |_, seed| {
        let (c1, h1) = run_loop_sconv_kv_rollback_dst(seed, ticks)?;
        let c2 = run_pure_vram_budget_fuzz_dst(seed)?;
        Ok((seed, c1 + c2, h1))
    })?;
    for (seed, checks, h1) in per_seed {
        if first_seed_hash.is_none() {
            first_seed_hash = Some((seed, h1));
        }
        report.seeds_run += 1;
        report.ticks_total += ticks;
        report.checks_passed += checks;
    }

    if let Some((seed0, exp_hash)) = first_seed_hash {
        let (_, replay_hash) = run_loop_sconv_kv_rollback_dst(seed0, ticks)?;
        check_invariant(
            SUITE,
            "deterministic_replay",
            seed0,
            0,
            replay_hash == exp_hash,
            "inkling2_dst deterministic replay hash matches bit-exact",
            || format!("replay=0x{replay_hash:016x} exp=0x{exp_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }

    Ok(report)
}
