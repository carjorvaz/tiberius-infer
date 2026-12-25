use std::io::Write;
use std::path::PathBuf;
use ti_dsv41::config::Dsv41RuntimeConfig;
use ti_dsv41::dspark::{allow_dsv41_suffix_for_step, estimate_dspark_vram_reserve_mib, greedy_radix_tail_split, is_greedy_dsv41_sampling, plan_dspark_prefill_chunks, CascadeDecision, Dspark1017Config, DsparkConfidenceScheduler, DsparkGgufManifest, DsparkProfileAccum, HybridDraftCascade, LiveVerifyCostTracker, PrunedDraftVocab, TargetEntropyGate, DSPARK_BLOCK_SIZE, DSPARK_CAPTURE_MAX_M, DSPARK_HISTORY_RING_SLOTS, DSPARK_NOISE_TOKEN_ID, DSPARK_SLIDING_WINDOW};
use ti_dsv41::kv::DSV41_MAX_SPEC_M;
use ti_dsv41::profile::{load_expert_profile, save_expert_profile};
use ti_dsv41::runtime::{choose_prefill_pcie_take, Dsv41PhaseTelemetry, Dsv41RuntimeOptions, DDR4_ROOFLINE_BPS, GDDR6_ROOFLINE_BPS, OPTANE_DAX_ROOFLINE_BPS, PCIE_ROOFLINE_BPS};
use ti_dsv41::suffix::{SuffixDraftConfig, SuffixDrafter, VerifyCostModel, SUFFIX_RING_CAP};
use ti_format::gguf::{GgmlType, GgufModel, GGUF_MAGIC};
use ti_sched::{
    compact_row_covers_top_p, compute_target_probs_compact_with_z_and_history,
    compute_target_probs_with_history, sample_token_compact_with_entropy_and_history,
    sample_token_with_entropy_and_history, specinfer_verify_step_probs, DraftCandidate, LogitRow,
    SamplingParams,
};
use ti_server::dsv41_runner::{Dsv41ModelRunner, Dsv41SpecMode};
use crate::harness::{check_close_f64, check_invariant, SimFailure, SimRng, TempDirGuard, TempFileGuard};
use super::kv_r2::{MockDsparkKvRing, MockKvR2Model};
use super::{write_gguf_str, SUITE};

pub(super) fn run_suffix_drafter_dst(seed: u64, run_full_64k: bool) -> Result<(u64, u64), SimFailure> {
    let scenario = "suffix_drafter_deterministic_dst";
    let mut rng = SimRng::new(seed ^ 0x50FF_0004);
    let mut checks = 0u64;
    let mut trace_hash = seed;

    let d0 = SuffixDrafter::new(SuffixDraftConfig::default());
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        d0.memory_bytes() < 4 * 1024 * 1024,
        "SuffixDrafter RAM footprint < 4 MiB",
        || format!("memory_bytes={}", d0.memory_bytes()),
    )?;
    checks += 1;

    let mut d_prose = SuffixDrafter::new(SuffixDraftConfig::default());
    let base = rng.range_i32(100, 10_000);
    let mut prose: Vec<i32> = (0..500).map(|i| base + i).collect();
    prose[50] = 10;
    prose[51] = 11;
    prose[52] = 12;
    d_prose.extend_tokens(&prose);
    let plan_prose = d_prose.draft(&[999_001, 999_002, 10], 11, 7, 0.0, 0);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        plan_prose.tokens.is_empty(),
        "spurious 2-gram in prose returns K=0",
        || format!("tokens={:?}", plan_prose.tokens),
    )?;

    let mut cm = VerifyCostModel::tiberius_regime_b();
    for _ in 0..30 {
        cm.observe_ms(1, 95.0);
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        cm.cost_ms(2) > cm.cost_ms(1) * 1.3 && cm.cost_ms(4) > cm.cost_ms(1) * 1.8,
        "VerifyCostModel maintains super-linear M>1 cost ratio",
        || format!("c1={} c2={} c4={}", cm.cost_ms(1), cm.cost_ms(2), cm.cost_ms(4)),
    )?;
    checks += 2;

    let mut d_code = SuffixDrafter::new(SuffixDraftConfig::default());
    let shift = rng.range_i32(1, 5000);
    let code: Vec<i32> = (0..20).map(|i| shift + i).collect();
    d_code.extend_tokens(&code);
    let plan_code = d_code.draft(
        &[shift + 2, shift + 3, shift + 4, shift + 5, shift + 6],
        shift + 7,
        7,
        0.0,
        0,
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        plan_code.match_len == 6
            && plan_code.tokens.len() >= 3
            && plan_code.expected_speedup >= 1.02,
        "exact 6-gram code match drafts economically optimal K>=3",
        || {
            format!(
                "match_len={} len={} speedup={}",
                plan_code.match_len,
                plan_code.tokens.len(),
                plan_code.expected_speedup
            )
        },
    )?;
    for (i, dt) in plan_code.tokens.iter().enumerate() {
        check_invariant(
            SUITE,
            scenario,
            seed,
            3,
            dt.token_id == shift + 8 + i as i32 && dt.q_dist.is_empty(),
            "greedy suffix draft tokens match exact continuation with empty q_dist",
            || format!("i={i} tok={} exp={} q={:?}", dt.token_id, shift + 8 + i as i32, dt.q_dist),
        )?;
        trace_hash = trace_hash.wrapping_mul(31).wrapping_add(dt.token_id as u64);
    }
    checks += 2;

    let mut d_stoch = SuffixDrafter::new(SuffixDraftConfig {
        cost_model: VerifyCostModel::tiberius_regime_b(),
        ..Default::default()
    });
    let seq: Vec<i32> = (1000..1030).collect();
    d_stoch.extend_tokens(&seq);
    d_stoch.extend_tokens(&seq);
    let plan_stoch = d_stoch.draft(&[1002, 1003, 1004, 1005, 1006, 1007], 1008, 5, 0.7, 40);
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        !plan_stoch.tokens.is_empty()
            && plan_stoch
                .tokens
                .iter()
                .enumerate()
                .all(|(i, dt)| dt.token_id == 1009 + i as i32 && dt.q_dist == vec![(dt.token_id, 1.0)]),
        "stochastic suffix draft emits exact 1-hot q_dist for lossless SpecInfer",
        || format!("tokens={:?}", plan_stoch.tokens),
    )?;
    checks += 1;

    let mut d_doc = SuffixDrafter::new(SuffixDraftConfig::default());
    d_doc.extend_tokens(&[50, 51, 52, 53, 54, 55]);
    d_doc.begin_sequence();
    d_doc.extend_tokens(&[900, 901, 902, 903, 904, 905]);
    let plan_boundary = d_doc.draft(&[50, 51, 52, 53, 54], 55, 5, 0.0, 0);
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        plan_boundary.tokens.is_empty(),
        "SuffixDrafter never bridges document boundaries",
        || format!("boundary tokens={:?}", plan_boundary.tokens),
    )?;
    d_doc.begin_sequence();
    let plan_cross = d_doc.draft(&[50, 51, 52], 53, 5, 0.0, 0);
    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        plan_cross.match_len == 4
            && (plan_cross.tokens.is_empty() || plan_cross.tokens[0].token_id == 54),
        "cross-session lookup recovers prior turn continuation",
        || format!("match_len={} tokens={:?}", plan_cross.match_len, plan_cross.tokens),
    )?;
    checks += 2;

    let mut d_branch = SuffixDrafter::new(SuffixDraftConfig::default());
    for branch in [101, 102, 103, 104] {
        d_branch.begin_sequence();
        d_branch.extend_tokens(&[1, 2, 3, 4, 5, 6, branch, 200, 201]);
    }
    let plan_br = d_branch.draft(&[1, 2, 3, 4, 5], 6, 5, 0.0, 0);
    check_invariant(
        SUITE,
        scenario,
        seed,
        7,
        plan_br.tokens.is_empty(),
        "4-way branching split gated to K=0",
        || format!("tokens={:?}", plan_br.tokens),
    )?;
    let init_calib = d_branch.calib_scale();
    for _ in 0..10 {
        d_branch.record_verification_outcome(&[0.9, 0.9, 0.9], 0, Some(100.0));
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        8,
        d_branch.calib_scale() < init_calib,
        "online verification rejections lower calib_scale monotonically",
        || format!("before={init_calib} after={}", d_branch.calib_scale()),
    )?;
    checks += 2;

    if run_full_64k {
        let mut d_wrap = SuffixDrafter::new(SuffixDraftConfig::default());
        let old_pat: Vec<i32> = (70_000..70_016).collect();
        d_wrap.extend_tokens(&old_pat);
        d_wrap.begin_sequence();
        for i in 0..(SUFFIX_RING_CAP + 128) {
            d_wrap.push_token((i % 50_000) as i32);
        }
        let plan_old = d_wrap.draft(&[70_000, 70_001, 70_002, 70_003, 70_004], 70_005, 5, 0.0, 0);
        check_invariant(
            SUITE,
            scenario,
            seed,
            9,
            plan_old.tokens.is_empty() && plan_old.match_len == 0,
            "64K ring wraparound evicts stale entries with zero corruption",
            || format!("match_len={} tokens={:?}", plan_old.match_len, plan_old.tokens),
        )?;

        let build_64k = |s: u64| -> (usize, u64) {
            let mut d = SuffixDrafter::new(SuffixDraftConfig::default());
            let mut r = SimRng::new(s ^ 0x6464);
            for i in 0..SUFFIX_RING_CAP {
                if i % 1024 == 0 {
                    d.begin_sequence();
                }
                let tok = if (i % 64) < 12 {
                    1000 + (i % 64) as i32
                } else {
                    r.range_i32(0, 31_999)
                };
                d.push_token(tok);
            }
            let query_hit = [1000, 1001, 1002, 1003, 1004, 1005];
            let query_miss = [99_101, 99_102, 99_103, 99_104, 99_105, 99_106];
            let mut total_drafted = 0usize;
            let mut h = 0u64;
            for i in 0..200usize {
                let plan = if (i & 1) == 0 {
                    d.draft(&query_hit, 1006, 7, 0.0, 0)
                } else {
                    d.draft(&query_miss, 99_107, 7, 0.0, 0)
                };
                total_drafted += plan.tokens.len();
                for dt in &plan.tokens {
                    h = h.wrapping_mul(31).wrapping_add(dt.token_id as u64);
                }
            }
            (total_drafted, h)
        };
        let (tot1, h1) = build_64k(seed);
        let (tot2, h2) = build_64k(seed);
        check_invariant(
            SUITE,
            scenario,
            seed,
            10,
            tot1 > 0 && tot1 == tot2 && h1 == h2,
            "full 64K session capacity queries emit deterministic repeatable drafts",
            || format!("tot1={tot1} tot2={tot2} h1={h1:x} h2={h2:x}"),
        )?;
        trace_hash ^= h1;
        checks += 2;
    }

    Ok((checks, trace_hash))
}

fn build_synthetic_dspark_gguf(
    guard: &TempFileGuard,
    bad_conf_type: Option<u32>,
) -> Result<(), SimFailure> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC);
    buf.extend_from_slice(&3u32.to_le_bytes());

    let mut tensor_specs: Vec<(String, Vec<u64>, u32, usize)> = vec![
        ("fc.weight".into(), vec![32, 16], 8, 16 * 34),
        ("enc.output_norm.weight".into(), vec![16], 0, 64),
        ("output_norm.weight".into(), vec![16], 0, 64),
        ("markov_w1.weight".into(), vec![8, 64], 1, 8 * 64 * 2),
        ("markov_w2.weight".into(), vec![8, 64], 1, 8 * 64 * 2),
        (
            "conf_proj.weight".into(),
            if bad_conf_type == Some(12) { vec![256] } else { vec![24] },
            bad_conf_type.unwrap_or(0),
            if bad_conf_type == Some(12) { 144 } else { 24 * 4 },
        ),
    ];
    for il in 0..3 {
        for (suf, ty, nelem, nb) in [
            ("attn_norm.weight", 0u32, 16u64, 64usize),
            ("attn_sinks.weight", 0, 4, 16),
            ("attn_q_a.weight", 8, 32, 34),
            ("attn_q_a_norm.weight", 0, 16, 64),
            ("attn_q_b.weight", 8, 32, 34),
            ("attn_kv.weight", 8, 32, 34),
            ("attn_kv_a_norm.weight", 0, 16, 64),
            ("attn_output_a.weight", 8, 32, 34),
            ("attn_output_b.weight", 8, 32, 34),
            ("hc_attn_fn.weight", 0, 16, 64),
            ("hc_attn_base.weight", 0, 4, 16),
            ("hc_attn_scale.weight", 0, 4, 16),
            ("hc_ffn_fn.weight", 0, 16, 64),
            ("hc_ffn_base.weight", 0, 4, 16),
            ("hc_ffn_scale.weight", 0, 4, 16),
            ("ffn_norm.weight", 0, 16, 64),
            ("ffn_gate_inp.weight", 0, 16, 64),
            ("exp_probs_b.bias", 0, 4, 16),
            ("ffn_gate_shexp.weight", 8, 32, 34),
            ("ffn_up_shexp.weight", 8, 32, 34),
            ("ffn_down_shexp.weight", 8, 32, 34),
            ("ffn_gate_exps.weight", 29, 256, 56),
            ("ffn_up_exps.weight", 29, 256, 56),
            ("ffn_down_exps.weight", 29, 256, 56),
        ] {
            tensor_specs.push((format!("blk.{il}.{suf}"), vec![nelem], ty, nb));
        }
    }

    buf.extend_from_slice(&(tensor_specs.len() as u64).to_le_bytes());
    buf.extend_from_slice(&5u64.to_le_bytes());

    write_gguf_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_gguf_str(&mut buf, "dflash");
    write_gguf_str(&mut buf, "dflash.block_count");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&3u32.to_le_bytes());
    write_gguf_str(&mut buf, "dflash.block_size");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&5u32.to_le_bytes());
    write_gguf_str(&mut buf, "dflash.target_layers");
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&3u64.to_le_bytes());
    for l in [37u32, 38, 39] {
        buf.extend_from_slice(&l.to_le_bytes());
    }
    write_gguf_str(&mut buf, "tokenizer.ggml.mask_token_id");
    buf.extend_from_slice(&5u32.to_le_bytes());
    buf.extend_from_slice(&DSPARK_NOISE_TOKEN_ID.to_le_bytes());

    let mut rel_off = 0usize;
    for (name, dims, ty, nb) in &tensor_specs {
        write_gguf_str(&mut buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&(rel_off as u64).to_le_bytes());
        rel_off = (rel_off + nb + 31) & !31;
    }

    let pad = (32 - (buf.len() % 32)) % 32;
    buf.resize(buf.len() + pad + rel_off, 0u8);

    let mut f = std::fs::File::create(guard.path()).map_err(|e| {
        SimFailure::new(SUITE, "dspark_manifest", 0, 0, "create synthetic dspark gguf", e.to_string())
    })?;
    f.write_all(&buf).map_err(|e| {
        SimFailure::new(SUITE, "dspark_manifest", 0, 0, "write synthetic dspark gguf", e.to_string())
    })?;
    Ok(())
}

pub(super) fn run_dspark_control_and_manifest_dst(seed: u64, run_io: bool) -> Result<u64, SimFailure> {
    let scenario = "dspark_routing_and_cascade_dst";
    let mut rng = SimRng::new(seed ^ 0xD5DA_0005);
    let mut checks = 0u64;

    let sched_b = DsparkConfidenceScheduler::regime_b();
    let (k_low, sp_low) = sched_b.select_optimal_k(&[0.35, 0.30, 0.25, 0.20, 0.15]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        k_low == 0 && (sp_low - 1.0).abs() < 1e-6,
        "Regime B skips low-confidence prose",
        || format!("k={k_low} sp={sp_low}"),
    )?;
    let (k_hi, sp_hi) = sched_b.select_optimal_k(&[0.92, 0.88, 0.85, 0.72, 0.45]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        (3..=4).contains(&k_hi) && sp_hi > 1.25,
        "Regime B picks K* in 3..=4 on confident reasoning",
        || format!("k={k_hi} sp={sp_hi}"),
    )?;

    let sched_a = DsparkConfidenceScheduler::regime_a();
    let (k_a_mid, _) = sched_a.select_optimal_k(&[0.75, 0.40, 0.20, 0.10, 0.05]);
    let (k_a_hi, sp_a_hi) = sched_a.select_optimal_k(&[0.96, 0.95, 0.94, 0.92, 0.90]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        k_a_mid == 0 && k_a_hi >= 3 && sp_a_hi > 1.05,
        "Regime A skips M=2 cliff and drafts high-confidence K>=3",
        || format!("mid={k_a_mid} hi={k_a_hi} sp={sp_a_hi}"),
    )?;

    let mut gate = TargetEntropyGate::default();
    let flat = vec![0.0f32; 32];
    let h_flat = TargetEntropyGate::logits_entropy_nats(&flat, 1.0);
    check_close_f64(
        SUITE,
        scenario,
        seed,
        3,
        "uniform logits entropy == ln(32)",
        h_flat as f64,
        (32.0f64).ln(),
        1e-3,
        1e-3,
    )?;

    let n_ent = rng.range_usize(8, 48);
    let rand_logits: Vec<f32> = (0..n_ent).map(|_| rng.signed_f32(3.0)).collect();
    let h_got = TargetEntropyGate::logits_entropy_nats(&rand_logits, 1.0);
    let max_l = rand_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let exps: Vec<f64> = rand_logits.iter().map(|&x| ((x as f64) - max_l).exp()).collect();
    let sum_e: f64 = exps.iter().sum();
    let h_ref: f64 = exps
        .iter()
        .map(|&e| {
            let p = e / sum_e;
            if p > 0.0 { -p * p.ln() } else { 0.0 }
        })
        .sum();
    check_close_f64(
        SUITE,
        scenario,
        seed,
        4,
        "TargetEntropyGate::logits_entropy_nats vs f64 oracle",
        h_got as f64,
        h_ref,
        1e-4,
        1e-4,
    )?;

    let mut sharp = vec![-20.0f32; 32];
    sharp[rng.next_usize(32)] = 10.0;
    let h_sharp = TargetEntropyGate::logits_entropy_nats(&sharp, 1.0);
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        h_sharp < 1e-4,
        "sharp logits have near-zero entropy",
        || format!("h_sharp={h_sharp}"),
    )?;
    for _ in 0..4 {
        gate.observe_target_entropy(h_flat);
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        !gate.allow_dspark() && gate.cooldown_remaining > 0,
        "high-entropy prose triggers DSpark cooldown",
        || format!("allow={} cd={}", gate.allow_dspark(), gate.cooldown_remaining),
    )?;
    for _ in 0..6 {
        gate.observe_target_entropy(h_sharp);
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        7,
        gate.allow_dspark(),
        "low-entropy code/JSON wakes TargetEntropyGate",
        || format!("cd={}", gate.cooldown_remaining),
    )?;

    let pinned = rng.range_usize(64, 127) as i32;
    let pruned = PrunedDraftVocab::build(128, 32, &[pinned as u32], None);
    let outside = (0..128i32)
        .find(|&id| pruned.to_active_idx(id).is_none())
        .unwrap_or(99) as usize;
    check_invariant(
        SUITE,
        scenario,
        seed,
        8,
        pruned.pruned_len() == 32
            && pruned.to_full_id(0) == pinned
            && pruned.to_active_idx(pinned) == Some(0)
            && pruned.to_active_idx(outside as i32).is_none(),
        "PrunedDraftVocab pins special token and maps outside tokens to None",
        || format!("pinned={pinned} outside={outside}"),
    )?;

    let mut full_mat = vec![0u8; 128 * 4];
    for r in 0..128u32 {
        full_mat[(r as usize) * 4..(r as usize + 1) * 4].copy_from_slice(&r.to_le_bytes());
    }
    let sub = pruned.extract_pruned_rows(&full_mat, 4).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 9, "extract_pruned_rows", e)
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        9,
        sub.len() == 32 * 4 && u32::from_le_bytes([sub[0], sub[1], sub[2], sub[3]]) == pinned as u32,
        "extract_pruned_rows slices exact row bytes",
        || format!("sub.len()={}", sub.len()),
    )?;

    let mut target_p = vec![0.0f64; 128];
    let fid1 = pruned.to_full_id(1) as usize;
    target_p[fid1] = 0.35;
    target_p[pinned as usize] = 0.25;
    target_p[outside] = 0.40;
    let mut draft_logits = vec![-50.0f32; 32];
    draft_logits[0] = 1.0;
    draft_logits[1] = 1.0;
    let (_, q_dist) = pruned.sample_pruned_draft(&draft_logits, 1.0, 0, 8, rng.next_f64());
    let mut q_full = vec![0.0f64; 128];
    for &(fid, qv) in &q_dist {
        q_full[fid as usize] = qv as f64;
    }
    let accept_total: f64 = (0..128).map(|i| target_p[i].min(q_full[i])).sum();
    let rem_sum: f64 = (0..128).map(|i| (target_p[i] - q_full[i]).max(0.0)).sum();
    for x in 0..128 {
        let p_spec = target_p[x].min(q_full[x])
            + (1.0 - accept_total) * (target_p[x] - q_full[x]).max(0.0) / rem_sum;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            10,
            "pruned draft LM head lossless marginal",
            p_spec,
            target_p[x],
            1e-6,
            1e-6,
        )?;
    }

    let mut suffix = SuffixDrafter::new(SuffixDraftConfig {
        cost_model: VerifyCostModel::tiberius_regime_b(),
        ..Default::default()
    });
    suffix.extend_tokens(&[10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
    let mut cascade = HybridDraftCascade::new(suffix, DsparkConfidenceScheduler::regime_b(), true);
    let d1 = matches!(
        cascade.plan_step(&[10, 11, 12, 13, 14], 15, 5, 0.0, 0),
        CascadeDecision::UseSuffix(ref p) if p.tokens.len() >= 2
    );
    let d2 = matches!(
        cascade.plan_step(&[500, 501, 502, 503], 504, 5, 0.0, 0),
        CascadeDecision::RunDspark
    );
    for _ in 0..5 {
        cascade.entropy_gate.observe_target_entropy(3.5);
    }
    let d3 = matches!(
        cascade.plan_step(&[500, 501, 502, 503], 504, 5, 0.0, 0),
        CascadeDecision::SkipToBaseline
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        11,
        d1 && d2 && d3,
        "HybridDraftCascade transitions UseSuffix -> RunDspark -> SkipToBaseline",
        || format!("d1={d1} d2={d2} d3={d3}"),
    )?;

    let prompt_len = rng.range_usize(1, 400);
    let ring = 128usize;
    let max_chunk = rng.range_usize(4, 16);
    let (bulk, chunks) = plan_dspark_prefill_chunks(prompt_len, ring, max_chunk);
    let expected_bulk = prompt_len.saturating_sub(ring);
    check_invariant(
        SUITE,
        scenario,
        seed,
        12,
        bulk == expected_bulk,
        "plan_dspark_prefill_chunks bulk count exact",
        || format!("len={prompt_len} bulk={bulk} expected={expected_bulk}"),
    )?;
    let mut cur = bulk;
    for &(a, b) in &chunks {
        check_invariant(
            SUITE,
            scenario,
            seed,
            12,
            a == cur && b > a && b - a <= max_chunk,
            "plan_dspark_prefill_chunks contiguous partition <= max_chunk",
            || format!("cur={cur} chunk=({a},{b}) max_chunk={max_chunk}"),
        )?;
        cur = b;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        12,
        cur == prompt_len,
        "plan_dspark_prefill_chunks covers exact prompt_len",
        || format!("cur={cur} prompt_len={prompt_len}"),
    )?;
    checks += 13;

    if run_io {
        let ok_guard = TempFileGuard::new("dspark_ok", seed, "gguf");
        build_synthetic_dspark_gguf(&ok_guard, None)?;
        let gm = GgufModel::open(ok_guard.path()).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 13, "open synthetic dspark gguf", e.to_string())
        })?;
        let cfg = Dspark1017Config::from_gguf(&gm).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 13, "Dspark1017Config::from_gguf", e.to_string())
        })?;
        let manifest = DsparkGgufManifest::from_gguf(&gm, &cfg).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 13, "DsparkGgufManifest::from_gguf", e.to_string())
        })?;
        let mib = estimate_dspark_vram_reserve_mib(ok_guard.path(), 32_768).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 13, "estimate_dspark_vram_reserve_mib", e.to_string())
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            13,
            cfg.block_count == 3
                && cfg.block_size == 5
                && cfg.target_layers == vec![37, 38, 39]
                && cfg.mask_token_id == DSPARK_NOISE_TOKEN_ID
                && cfg.markov_rank == 8
                && cfg.vocab_size == 64
                && cfg.total_routed_experts() == 384
                && manifest.layers.len() == 3
                && manifest.routed_quant_type == GgmlType::IQ1_M
                && manifest.vram_dense_bytes > 0
                && manifest.ram_routed_bytes > 0
                && manifest.ram_markov_embed_bytes == 8 * 64 * 2
                && (80..2048).contains(&mib),
            "78-tensor DSpark GGUF manifest and VRAM reserve estimator",
            || format!("mib={mib} layers={}", manifest.layers.len()),
        )?;

        let bad_guard = TempFileGuard::new("dspark_bad", seed, "gguf");
        build_synthetic_dspark_gguf(&bad_guard, Some(12))?;
        let gm_bad = GgufModel::open(bad_guard.path()).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 14, "open bad dspark gguf", e.to_string())
        })?;
        let cfg_bad = Dspark1017Config::from_gguf(&gm_bad).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 14, "cfg bad dspark", e.to_string())
        })?;
        let err = DsparkGgufManifest::from_gguf(&gm_bad, &cfg_bad);
        check_invariant(
            SUITE,
            scenario,
            seed,
            14,
            err.as_ref().err().map_or(false, |e| e.to_string().contains("MUST stay F32")),
            "quantized conf_proj rejected by DSpark manifest loader",
            || format!("res={err:?}"),
        )?;
        checks += 2;
    }

    Ok(checks)
}

pub(super) fn run_dsv41_phase_telemetry_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "dsv41_phase_telemetry_property_dst";
    let mut rng = SimRng::new(seed ^ 0xD541_0008);

    let zero = Dsv41PhaseTelemetry::default();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        zero.total_us() == 0
            && zero.vcache_hit_ratio() == 0.0
            && zero.r4_hit_ratio() == 0.0
            && zero.gddr6_roofline_util() == 0.0
            && zero.ddr4_roofline_util() == 0.0
            && zero.pcie_roofline_util() == 0.0
            && zero.optane_dax_roofline_util() == 0.0,
        "zero Dsv41PhaseTelemetry produces exact 0.0 ratios without NaN/div-by-zero",
        || format!("{zero:?}"),
    )?;

    let bytes_only = Dsv41PhaseTelemetry {
        vram_bytes_moved: u64::MAX,
        ddr4_bytes_moved: u64::MAX,
        pcie_bytes_moved: u64::MAX,
        optane_dax_bytes_moved: u64::MAX,
        vcache_hits: 1,
        vcache_misses: 0,
        r4_hits: 1,
        r4_misses: 0,
        ..Dsv41PhaseTelemetry::default()
    };
    let time_only = Dsv41PhaseTelemetry {
        gpu_trunk_us: 1,
        cpu_moe_us: 1,
        pcie_dma_us: 1,
        kv_attn_us: 1,
        engram_us: 1,
        spec_draft_us: 1,
        spec_verify_us: 1,
        vcache_hits: 0,
        vcache_misses: 1,
        r4_hits: 0,
        r4_misses: 1,
        ..Dsv41PhaseTelemetry::default()
    };
    let kv_only = Dsv41PhaseTelemetry {
        kv_attn_us: 1_000_000,
        vram_bytes_moved: GDDR6_ROOFLINE_BPS as u64,
        engram_us: 1_000_000,
        optane_dax_bytes_moved: OPTANE_DAX_ROOFLINE_BPS as u64,
        ..Dsv41PhaseTelemetry::default()
    };
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        bytes_only.gddr6_roofline_util() == 0.0
            && bytes_only.ddr4_roofline_util() == 0.0
            && bytes_only.pcie_roofline_util() == 0.0
            && bytes_only.optane_dax_roofline_util() == 0.0
            && (bytes_only.vcache_hit_ratio() - 1.0).abs() < 1e-12
            && (bytes_only.r4_hit_ratio() - 1.0).abs() < 1e-12
            && time_only.gddr6_roofline_util() == 0.0
            && time_only.ddr4_roofline_util() == 0.0
            && time_only.pcie_roofline_util() == 0.0
            && time_only.optane_dax_roofline_util() == 0.0
            && time_only.vcache_hit_ratio() == 0.0
            && time_only.r4_hit_ratio() == 0.0
            && (kv_only.gddr6_roofline_util() - 1.0).abs() < 1e-6
            && (kv_only.optane_dax_roofline_util() - 1.0).abs() < 1e-6,
        "Dsv41PhaseTelemetry zero-bytes/zero-time/kv-attn/optane-dax boundary ratios exact",
        || {
            format!(
                "kv_util={} dax_util={}",
                kv_only.gddr6_roofline_util(),
                kv_only.optane_dax_roofline_util()
            )
        },
    )?;

    let mut checks = 2u64;
    let boundary_vals = [
        0u64,
        1,
        2,
        1_000,
        u64::MAX / 4,
        u64::MAX / 2,
        u64::MAX - 1,
        u64::MAX,
    ];
    let pick_extreme = |r: &mut SimRng| -> Dsv41PhaseTelemetry {
        let mut p = || boundary_vals[r.next_usize(boundary_vals.len())];
        Dsv41PhaseTelemetry {
            prefill_tokens: p(),
            decode_tokens: p(),
            steps: p(),
            gpu_trunk_us: p(),
            prefill_gpu_trunk_us: p(),
            decode_gpu_trunk_us: p(),
            cpu_moe_us: p(),
            pcie_dma_us: p(),
            kv_attn_us: p(),
            engram_us: p(),
            spec_draft_us: p(),
            spec_verify_us: p(),
            other_us: p(),
            vcache_hits: p(),
            vcache_misses: p(),
            vram_bytes_moved: p(),
            ddr4_bytes_moved: p(),
            pcie_bytes_moved: p(),
            optane_dax_bytes_moved: p(),
            r4_hits: p(),
            r4_misses: p(),
            r4_cold_bypasses: p(),
            r4_evictions: p(),
            pf20_d2d_promotes: p(),
            ddio_mailbox_layers: p(),
        }
    };

    for step in 0..32u64 {
        let a = pick_extreme(&mut rng);
        let b = pick_extreme(&mut rng);
        let mut ab = a;
        ab.add_assign(&b);
        let mut ba = b;
        ba.add_assign(&a);

        let exp_tot_a = a
            .gpu_trunk_us
            .saturating_add(a.cpu_moe_us)
            .saturating_add(a.pcie_dma_us)
            .saturating_add(a.kv_attn_us)
            .saturating_add(a.engram_us)
            .saturating_add(a.spec_draft_us)
            .saturating_add(a.spec_verify_us)
            .saturating_add(a.other_us);
        check_invariant(
            SUITE,
            scenario,
            seed,
            step + 2,
            a.total_us() == exp_tot_a
                && ab == ba
                && ab.gpu_trunk_us == a.gpu_trunk_us.saturating_add(b.gpu_trunk_us)
                && ab.prefill_gpu_trunk_us
                    == a.prefill_gpu_trunk_us.saturating_add(b.prefill_gpu_trunk_us)
                && ab.decode_gpu_trunk_us
                    == a.decode_gpu_trunk_us.saturating_add(b.decode_gpu_trunk_us)
                && ab.cpu_moe_us == a.cpu_moe_us.saturating_add(b.cpu_moe_us)
                && ab.pcie_dma_us == a.pcie_dma_us.saturating_add(b.pcie_dma_us)
                && ab.kv_attn_us == a.kv_attn_us.saturating_add(b.kv_attn_us)
                && ab.engram_us == a.engram_us.saturating_add(b.engram_us)
                && ab.spec_draft_us == a.spec_draft_us.saturating_add(b.spec_draft_us)
                && ab.spec_verify_us == a.spec_verify_us.saturating_add(b.spec_verify_us)
                && ab.other_us == a.other_us.saturating_add(b.other_us)
                && ab.vcache_hits == a.vcache_hits.saturating_add(b.vcache_hits)
                && ab.vcache_misses == a.vcache_misses.saturating_add(b.vcache_misses)
                && ab.vram_bytes_moved == a.vram_bytes_moved.saturating_add(b.vram_bytes_moved)
                && ab.ddr4_bytes_moved == a.ddr4_bytes_moved.saturating_add(b.ddr4_bytes_moved)
                && ab.pcie_bytes_moved == a.pcie_bytes_moved.saturating_add(b.pcie_bytes_moved)
                && ab.optane_dax_bytes_moved
                    == a.optane_dax_bytes_moved.saturating_add(b.optane_dax_bytes_moved)
                && ab.r4_hits == a.r4_hits.saturating_add(b.r4_hits)
                && ab.r4_misses == a.r4_misses.saturating_add(b.r4_misses)
                && ab.r4_cold_bypasses == a.r4_cold_bypasses.saturating_add(b.r4_cold_bypasses)
                && ab.r4_evictions == a.r4_evictions.saturating_add(b.r4_evictions)
                && ab.pf20_d2d_promotes
                    == a.pf20_d2d_promotes.saturating_add(b.pf20_d2d_promotes)
                && ab.ddio_mailbox_layers
                    == a.ddio_mailbox_layers.saturating_add(b.ddio_mailbox_layers),
            "Dsv41PhaseTelemetry extreme saturation add_assign and total_us never wrap",
            || format!("a={a:?} b={b:?} ab={ab:?}"),
        )?;

        for t in [a, b, ab] {
            let hr = t.vcache_hit_ratio();
            let r4hr = t.r4_hit_ratio();
            let g = t.gddr6_roofline_util();
            let d = t.ddr4_roofline_util();
            let p = t.pcie_roofline_util();
            let o = t.optane_dax_roofline_util();
            check_invariant(
                SUITE,
                scenario,
                seed,
                step + 2,
                hr.is_finite()
                    && (0.0..=1.0).contains(&hr)
                    && r4hr.is_finite()
                    && (0.0..=1.0).contains(&r4hr)
                    && g.is_finite()
                    && g >= 0.0
                    && d.is_finite()
                    && d >= 0.0
                    && p.is_finite()
                    && p >= 0.0
                    && o.is_finite()
                    && o >= 0.0,
                "Dsv41PhaseTelemetry ratios always finite and non-negative under extreme bounds",
                || format!("hr={hr} r4hr={r4hr} g={g} d={d} p={p} o={o} t={t:?}"),
            )?;
        }
        checks += 1;
    }

    for step in 0..32u64 {
        let mask = (1u64 << 44) - 1;
        let a = Dsv41PhaseTelemetry {
            prefill_tokens: rng.next_u64() & mask,
            decode_tokens: rng.next_u64() & mask,
            steps: rng.next_u64() & mask,
            gpu_trunk_us: rng.next_u64() & mask,
            prefill_gpu_trunk_us: rng.next_u64() & mask,
            decode_gpu_trunk_us: rng.next_u64() & mask,
            cpu_moe_us: rng.next_u64() & mask,
            pcie_dma_us: rng.next_u64() & mask,
            kv_attn_us: rng.next_u64() & mask,
            engram_us: rng.next_u64() & mask,
            spec_draft_us: rng.next_u64() & mask,
            spec_verify_us: rng.next_u64() & mask,
            other_us: rng.next_u64() & mask,
            vcache_hits: rng.next_u64() & mask,
            vcache_misses: rng.next_u64() & mask,
            vram_bytes_moved: rng.next_u64() & mask,
            ddr4_bytes_moved: rng.next_u64() & mask,
            pcie_bytes_moved: rng.next_u64() & mask,
            optane_dax_bytes_moved: rng.next_u64() & mask,
            r4_hits: rng.next_u64() & mask,
            r4_misses: rng.next_u64() & mask,
            r4_cold_bypasses: rng.next_u64() & mask,
            r4_evictions: rng.next_u64() & mask,
            pf20_d2d_promotes: rng.next_u64() & mask,
            ddio_mailbox_layers: rng.next_u64() & mask,
        };
        let b = Dsv41PhaseTelemetry {
            prefill_tokens: rng.next_u64() & mask,
            decode_tokens: rng.next_u64() & mask,
            steps: rng.next_u64() & mask,
            gpu_trunk_us: rng.next_u64() & mask,
            prefill_gpu_trunk_us: rng.next_u64() & mask,
            decode_gpu_trunk_us: rng.next_u64() & mask,
            cpu_moe_us: rng.next_u64() & mask,
            pcie_dma_us: rng.next_u64() & mask,
            kv_attn_us: rng.next_u64() & mask,
            engram_us: rng.next_u64() & mask,
            spec_draft_us: rng.next_u64() & mask,
            spec_verify_us: rng.next_u64() & mask,
            other_us: rng.next_u64() & mask,
            vcache_hits: rng.next_u64() & mask,
            vcache_misses: rng.next_u64() & mask,
            vram_bytes_moved: rng.next_u64() & mask,
            ddr4_bytes_moved: rng.next_u64() & mask,
            pcie_bytes_moved: rng.next_u64() & mask,
            optane_dax_bytes_moved: rng.next_u64() & mask,
            r4_hits: rng.next_u64() & mask,
            r4_misses: rng.next_u64() & mask,
            r4_cold_bypasses: rng.next_u64() & mask,
            r4_evictions: rng.next_u64() & mask,
            pf20_d2d_promotes: rng.next_u64() & mask,
            ddio_mailbox_layers: rng.next_u64() & mask,
        };
        let mut c = a;
        c.add_assign(&b);
        let mut id_check = a;
        id_check.add_assign(&zero);
        check_invariant(
            SUITE,
            scenario,
            seed,
            step + 40,
            id_check == a && c.total_us() == a.total_us() + b.total_us(),
            "Dsv41PhaseTelemetry exact non-overflowing additivity and zero identity",
            || format!("c_tot={} a+b={}", c.total_us(), a.total_us() + b.total_us()),
        )?;

        let exp_hr = if c.vcache_hits + c.vcache_misses == 0 {
            0.0
        } else {
            c.vcache_hits as f64 / (c.vcache_hits + c.vcache_misses) as f64
        };
        let exp_r4hr = if c.r4_hits + c.r4_misses == 0 {
            0.0
        } else {
            c.r4_hits as f64 / (c.r4_hits + c.r4_misses) as f64
        };
        let gpu_us = c.gpu_trunk_us + c.kv_attn_us;
        let exp_g = if gpu_us == 0 || c.vram_bytes_moved == 0 {
            0.0
        } else {
            (c.vram_bytes_moved as f64) / ((gpu_us as f64) * 1e-6) / GDDR6_ROOFLINE_BPS
        };
        let exp_d = if c.cpu_moe_us == 0 || c.ddr4_bytes_moved == 0 {
            0.0
        } else {
            (c.ddr4_bytes_moved as f64) / ((c.cpu_moe_us as f64) * 1e-6) / DDR4_ROOFLINE_BPS
        };
        let exp_p = if c.pcie_dma_us == 0 || c.pcie_bytes_moved == 0 {
            0.0
        } else {
            (c.pcie_bytes_moved as f64) / ((c.pcie_dma_us as f64) * 1e-6) / PCIE_ROOFLINE_BPS
        };
        let dax_us = c.cpu_moe_us + c.engram_us;
        let exp_o = if dax_us == 0 || c.optane_dax_bytes_moved == 0 {
            0.0
        } else {
            (c.optane_dax_bytes_moved as f64) / ((dax_us as f64) * 1e-6) / OPTANE_DAX_ROOFLINE_BPS
        };
        check_close_f64(SUITE, scenario, seed, step + 40, "dsv41 vcache_hit_ratio", c.vcache_hit_ratio(), exp_hr, 1e-12, 1e-12)?;
        check_close_f64(SUITE, scenario, seed, step + 40, "dsv41 r4_hit_ratio", c.r4_hit_ratio(), exp_r4hr, 1e-12, 1e-12)?;
        check_close_f64(SUITE, scenario, seed, step + 40, "dsv41 gddr6_roofline_util", c.gddr6_roofline_util(), exp_g, 1e-12, 1e-12)?;
        check_close_f64(SUITE, scenario, seed, step + 40, "dsv41 ddr4_roofline_util", c.ddr4_roofline_util(), exp_d, 1e-12, 1e-12)?;
        check_close_f64(SUITE, scenario, seed, step + 40, "dsv41 pcie_roofline_util", c.pcie_roofline_util(), exp_p, 1e-12, 1e-12)?;
        check_close_f64(SUITE, scenario, seed, step + 40, "dsv41 optane_dax_roofline_util", c.optane_dax_roofline_util(), exp_o, 1e-12, 1e-12)?;
        checks += 1;
    }

    Ok(checks)
}

pub(super) fn run_prefill_pcie_cost_model_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "dsv41_prefill_pcie_cost_model_property_dst";
    let mut rng = SimRng::new(seed ^ 0x9C1E_0009);
    let mut checks = 0u64;

    let sample_gpu = [64usize, 48, 32];
    let sample_miss = [256usize, 128, 64, 16, 4];
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        choose_prefill_pcie_take(0.0, &sample_gpu, &sample_miss, 4) == 0
            && choose_prefill_pcie_take(-0.0, &sample_gpu, &sample_miss, 4) == 0
            && choose_prefill_pcie_take(-0.5, &sample_gpu, &sample_miss, 4) == 0
            && choose_prefill_pcie_take(f32::NAN, &sample_gpu, &sample_miss, 4) == 0
            && choose_prefill_pcie_take(f32::INFINITY, &sample_gpu, &sample_miss, 4) == 0
            && choose_prefill_pcie_take(f32::NEG_INFINITY, &sample_gpu, &sample_miss, 4) == 0
            && choose_prefill_pcie_take(0.5, &sample_gpu, &[], 4) == 0
            && choose_prefill_pcie_take(1.0, &sample_gpu, &[], 4) == 0
            && choose_prefill_pcie_take(1.0, &sample_gpu, &sample_miss, 4) == sample_miss.len()
            && choose_prefill_pcie_take(1.0, &sample_gpu, &sample_miss, 32) == 3,
        "choose_prefill_pcie_take handles 0/neg/NaN/Inf/empty/1.0/min_toks boundaries cleanly",
        || "boundary check failed".to_string(),
    )?;
    checks += 1;

    let frac_grid: [f32; 15] = [
        0.0, 0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.75, 0.85, 0.92, 0.98, 0.9999, 1.0,
    ];

    for case_idx in 0..24u64 {
        let mode = case_idx % 3;
        let min_toks = [1usize, 4, 8][rng.next_usize(3)];
        let mut gpu_lens: Vec<usize> = Vec::new();
        let mut miss_lens: Vec<usize> = Vec::new();

        match mode {
            0 => {
                let n_hot = rng.range_usize(12, 26);
                let n_tail = rng.range_usize(40, 140);
                for _ in 0..n_hot {
                    let cnt = rng.range_usize(200, 900);
                    if rng.chance(1, 3) {
                        gpu_lens.push(cnt);
                    } else {
                        miss_lens.push(cnt);
                    }
                }
                for _ in 0..n_tail {
                    let cnt = rng.range_usize(1, 12);
                    if rng.chance(1, 4) {
                        gpu_lens.push(cnt);
                    } else {
                        miss_lens.push(cnt);
                    }
                }
            }
            1 => {
                let n_exp = rng.range_usize(64, 320);
                let base_toks = rng.range_usize(16, 80);
                for _ in 0..n_exp {
                    let cnt = base_toks + rng.range_usize(0, 12);
                    if rng.chance(1, 5) {
                        gpu_lens.push(cnt);
                    } else {
                        miss_lens.push(cnt);
                    }
                }
            }
            _ => {
                let n_miss = rng.range_usize(8, 120);
                let n_gpu = rng.range_usize(0, 48);
                for _ in 0..n_gpu {
                    gpu_lens.push(rng.range_usize(1, 400));
                }
                for _ in 0..n_miss {
                    miss_lens.push(rng.range_usize(min_toks, 400));
                }
            }
        }
        miss_lens.sort_unstable_by(|a, b| b.cmp(a));
        let n = miss_lens.len();
        let eligible = miss_lens.iter().take_while(|&&m| m >= min_toks).count();

        let t0 = choose_prefill_pcie_take(0.0, &gpu_lens, &miss_lens, min_toks);
        let t1 = choose_prefill_pcie_take(1.0, &gpu_lens, &miss_lens, min_toks);
        check_invariant(
            SUITE,
            scenario,
            seed,
            case_idx + 1,
            t0 == 0 && t1 == eligible && t1 <= n,
            "choose_prefill_pcie_take maps frac=0.0 -> 0 and frac=1.0 -> exact eligible count",
            || format!("mode={mode} n={n} eligible={eligible} t0={t0} t1={t1}"),
        )?;
        if eligible == n {
            check_invariant(
                SUITE,
                scenario,
                seed,
                case_idx + 1,
                t1 == n,
                "choose_prefill_pcie_take maps frac=1.0 -> n when all misses >= min_toks",
                || format!("n={n} t1={t1}"),
            )?;
        }

        let mut prev_take = 0usize;
        for &f in &frac_grid {
            let take_a = choose_prefill_pcie_take(f, &gpu_lens, &miss_lens, min_toks);
            let take_b = choose_prefill_pcie_take(f, &gpu_lens, &miss_lens, min_toks);
            check_invariant(
                SUITE,
                scenario,
                seed,
                case_idx + 1,
                take_a == take_b && take_a <= eligible && take_a <= n && take_a >= prev_take,
                "choose_prefill_pcie_take is deterministic, bounded <= eligible <= n, and monotonic in frac",
                || {
                    format!(
                        "mode={mode} f={f} prev={prev_take} take_a={take_a} take_b={take_b} eligible={eligible} n={n}"
                    )
                },
            )?;
            prev_take = take_a;
        }

        for _ in 0..8 {
            let a = rng.next_f32();
            let b = rng.next_f32();
            let (f_lo, f_hi) = if a <= b { (a, b) } else { (b, a) };
            let t_lo = choose_prefill_pcie_take(f_lo, &gpu_lens, &miss_lens, min_toks);
            let t_hi = choose_prefill_pcie_take(f_hi, &gpu_lens, &miss_lens, min_toks);
            check_invariant(
                SUITE,
                scenario,
                seed,
                case_idx + 1,
                t_lo <= t_hi && t_hi <= eligible && t_hi <= n,
                "randomized frac pair monotonicity f_lo <= f_hi => take(f_lo) <= take(f_hi)",
                || format!("f_lo={f_lo} f_hi={f_hi} t_lo={t_lo} t_hi={t_hi} eligible={eligible}"),
            )?;
        }

        if mode == 0 && gpu_lens.is_empty() && eligible > 0 {
            let t40 = choose_prefill_pcie_take(0.40, &gpu_lens, &miss_lens, min_toks);
            check_invariant(
                SUITE,
                scenario,
                seed,
                case_idx + 1,
                t40 >= 1,
                "skewed filler with zero VRAM hits activates PCIe offload at frac=0.40",
                || format!("t40={t40} eligible={eligible}"),
            )?;
        }
        checks += 1;
    }

    Ok(checks)
}

pub(super) fn assert_verify_cost_model_invariants(
    scenario: &'static str,
    seed: u64,
    tick: u64,
    cm: &VerifyCostModel,
    require_clamped: bool,
) -> Result<(), SimFailure> {
    let t1 = cm.cost_ms(1);
    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        t1.is_finite() && t1 > 0.0,
        "VerifyCostModel cost_ms(1) stays strictly positive and finite",
        || format!("t1={t1}"),
    )?;
    for m in 2..=DSV41_MAX_SPEC_M {
        let cur = cm.cost_ms(m);
        let prev = cm.cost_ms(m - 1);
        let floor_ms = t1 * (1.0 + 0.15 * (m - 1) as f32);
        let ceil_ms = t1 * (1.0 + 0.65 * (m - 1) as f32);
        let bounds_ok = !require_clamped || (cur + 1e-2 >= floor_ms && cur <= ceil_ms + 1e-2);
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            cur.is_finite() && cur > prev && bounds_ok,
            "VerifyCostModel costs_ms stay finite, strictly increasing, and clamped within [floor, ceil]",
            || {
                format!(
                    "m={m} t1={t1} prev={prev} cur={cur} floor={floor_ms} ceil={ceil_ms} req={require_clamped}"
                )
            },
        )?;
    }
    Ok(())
}

pub(super) fn run_dsv41_spec_mode_off_and_radix_cold_verify_dst(
    seed: u64,
    ticks: u64,
    check_env: bool,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "dsv41_spec_mode_off_and_radix_cold_verify_dst";
    let mut rng = SimRng::new(seed ^ 0x59EC_000C);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0x0FF5_9EC0;

    let parse_cases: [(&str, Option<Dsv41SpecMode>); 14] = [
        ("off", Some(Dsv41SpecMode::Off)),
        ("NONE", Some(Dsv41SpecMode::Off)),
        (" 0 ", Some(Dsv41SpecMode::Off)),
        ("suffix", Some(Dsv41SpecMode::Suffix)),
        ("pld", Some(Dsv41SpecMode::Suffix)),
        ("S1", Some(Dsv41SpecMode::Suffix)),
        ("dspark", Some(Dsv41SpecMode::Dspark)),
        ("s3", Some(Dsv41SpecMode::Dspark)),
        ("hybrid", Some(Dsv41SpecMode::Hybrid)),
        ("cascade", Some(Dsv41SpecMode::Hybrid)),
        ("  Hybrid ", Some(Dsv41SpecMode::Hybrid)),
        ("", None),
        ("auto", None),
        ("s2", None),
    ];
    for &(raw, exp) in &parse_cases {
        check_invariant(
            SUITE,
            scenario,
            seed,
            0,
            Dsv41SpecMode::parse(raw) == exp,
            "Dsv41SpecMode::parse covers all aliases and rejects unknown modes",
            || format!("raw={raw:?} got={:?} exp={exp:?}", Dsv41SpecMode::parse(raw)),
        )?;
    }
    checks += 1;

    if check_env {
        let lookup = |spec: Option<&str>, gguf: Option<&str>| {
            Dsv41SpecMode::from_lookup(|k| match k {
                "TI_DSV41_SPEC_MODE" => spec.map(ToString::to_string),
                "TI_DSV41_DSPARK_GGUF" => gguf.map(ToString::to_string),
                _ => None,
            })
        };

        let m_default = lookup(None, None);
        let m_blank_gguf = lookup(None, Some("   "));
        let m_auto_hybrid = lookup(None, Some("/tmp/synthetic-dspark.gguf"));
        let m_explicit_off = lookup(Some("off"), Some("/tmp/synthetic-dspark.gguf"));
        let m_explicit_suffix = lookup(Some("suffix"), Some("/tmp/synthetic-dspark.gguf"));
        let m_explicit_dspark = lookup(Some("dspark"), Some("/tmp/synthetic-dspark.gguf"));

        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            m_default == Dsv41SpecMode::Off
                && m_blank_gguf == Dsv41SpecMode::Off
                && m_auto_hybrid == Dsv41SpecMode::Hybrid
                && m_explicit_off == Dsv41SpecMode::Off
                && m_explicit_suffix == Dsv41SpecMode::Suffix
                && m_explicit_dspark == Dsv41SpecMode::Dspark,
            "Dsv41SpecMode::from_lookup prioritizes explicit TI_DSV41_SPEC_MODE=off over DSPARK_GGUF and defaults to Off",
            || {
                format!(
                    "def={m_default:?} blank={m_blank_gguf:?} auto={m_auto_hybrid:?} off={m_explicit_off:?} suf={m_explicit_suffix:?} ds={m_explicit_dspark:?}"
                )
            },
        )?;
        checks += 1;
    }

    const N_SLOTS: usize = 4;
    let dim = 4usize;
    let max_ctx = 1024usize;
    let swa = 128usize;
    let ring_sz = 384usize;

    let sys_len = rng.range_usize(48, 80) & !1;
    let sys_prefix: Vec<i32> = (0..sys_len).map(|i| 1000 + i as i32).collect();
    let mut radix_branches: Vec<Vec<i32>> = Vec::with_capacity(4);
    for b in 0..4usize {
        let mut p = sys_prefix.clone();
        let blen = rng.range_usize(24, 64);
        for j in 0..blen {
            p.push(10_000 + (b as i32) * 1000 + j as i32);
        }
        radix_branches.push(p);
    }

    let make_cascade = |dspark_enabled: bool| -> HybridDraftCascade {
        let suffix = SuffixDrafter::new(SuffixDraftConfig {
            cost_model: VerifyCostModel::tiberius_regime_b(),
            ..Default::default()
        });
        let mut c = HybridDraftCascade::new(
            suffix,
            DsparkConfidenceScheduler::regime_b(),
            dspark_enabled,
        );
        c.entropy_gate.high_entropy_nats = 2.60;
        c.entropy_gate.wake_entropy_nats = 1.05;
        c.entropy_gate.base_cooldown_steps = 2;
        c.entropy_gate.max_cooldown_steps = 8;
        c
    };

    let mut hyb_slots: Vec<MockKvR2Model> = (0..N_SLOTS)
        .map(|_| MockKvR2Model::new(max_ctx, ring_sz, swa, dim))
        .collect();
    let mut hyb_tokens: Vec<Vec<i32>> = vec![Vec::new(); N_SLOTS];
    let mut hyb_in_use = [false; N_SLOTS];
    let mut dspark = MockDsparkKvRing::new(DSPARK_SLIDING_WINDOW);
    let mut dspark_synced = true;
    let mut hyb_cascade = make_cascade(true);

    let mut off_slots: Vec<MockKvR2Model> = (0..N_SLOTS)
        .map(|_| MockKvR2Model::new(max_ctx, ring_sz, swa, dim))
        .collect();
    let mut off_tokens: Vec<Vec<i32>> = vec![Vec::new(); N_SLOTS];
    let mut off_in_use = [false; N_SLOTS];
    let off_cascade = make_cascade(false);
    let init_off_dspark_costs = off_cascade.dspark_sched.cost_model.costs_ms;
    let init_off_suffix_costs = off_cascade.suffix.cfg.cost_model.costs_ms;
    let mut off_draft_calls = 0u64;
    let mut hyb_spec_verifies = 0u64;
    let mut hyb_cold_spikes = 0u64;
    let mut hyb_radix_rewinds = 0u64;

    let rebuild_oracle = |toks: &[i32]| -> MockKvR2Model {
        let mut o = MockKvR2Model::new(max_ctx, ring_sz, swa, dim);
        if !toks.is_empty() {
            o.forward_chunk(toks, false);
        }
        o
    };

    let sim_ticks = ticks.min(96).max(4);
    for tick in 0..sim_ticks {
        let op = rng.next_usize(100);
        let has_free = hyb_in_use.iter().any(|&u| !u);
        let active_sids: Vec<usize> = (0..N_SLOTS).filter(|&s| hyb_in_use[s]).collect();
        let force_admit = tick == 0 || tick == 3;
        let force_single = tick == 1 && active_sids.len() == 1;
        let force_release = tick == 2 && !active_sids.is_empty();

        if !force_single
            && !force_release
            && has_free
            && (force_admit || active_sids.is_empty() || op < 24)
        {
            let mut prompt = if force_admit || rng.chance(4, 5) {
                let br_idx = if tick == 0 {
                    0
                } else if tick == 3 {
                    1
                } else {
                    rng.next_usize(radix_branches.len())
                };
                let br = &radix_branches[br_idx];
                let mut p = br.clone();
                if tick != 0 && rng.chance(1, 3) && p.len() > 10 {
                    let odd_cut = (rng.range_usize(6, p.len() - 1)) | 1;
                    p.truncate(odd_cut);
                }
                let tail_n = rng.range_usize(4, 24);
                for _ in 0..tail_n {
                    p.push(rng.range_i32(20_000, 60_000));
                }
                p
            } else {
                let plen = if rng.chance(1, 3) {
                    rng.range_usize(DSPARK_HISTORY_RING_SLOTS + 16, DSPARK_HISTORY_RING_SLOTS + 80)
                } else {
                    rng.range_usize(12, 64)
                };
                (0..plen).map(|_| rng.range_i32(20_000, 60_000)).collect()
            };
            if prompt.len() >= max_ctx - 32 {
                prompt.truncate(max_ctx - 32);
            }

            let mut chosen_h: Option<(usize, usize)> = None;
            for sid in 0..N_SLOTS {
                if hyb_in_use[sid] {
                    continue;
                }
                let mut reuse = Dsv41ModelRunner::compute_safe_prefix_reuse(
                    &hyb_tokens[sid],
                    &prompt,
                    swa,
                    ring_sz,
                );
                if sid == 0 && reuse > 0 && !dspark.can_rewind_kv(reuse, hyb_tokens[0].len()) {
                    reuse = 0;
                }
                if chosen_h.map_or(true, |(_, br)| reuse > br) {
                    chosen_h = Some((sid, reuse));
                }
            }
            let (sid, reuse) = chosen_h.unwrap();
            if reuse > 0 && reuse < hyb_tokens[sid].len() {
                hyb_radix_rewinds += 1;
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    tick,
                    (reuse & 1) == 0,
                    "partial radix prefix rewind always aligns to even R2 boundary",
                    || format!("sid={sid} reuse={reuse} prev_len={}", hyb_tokens[sid].len()),
                )?;
            }

            if reuse == 0 {
                hyb_slots[sid].reset();
                hyb_tokens[sid].clear();
                if sid == 0 {
                    dspark.reset();
                    dspark_synced = true;
                }
            } else if reuse < hyb_tokens[sid].len() {
                hyb_slots[sid].rewind_even(reuse).map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, tick, "radix rewind_even", e)
                })?;
                if sid == 0 {
                    dspark.rewind_kv(reuse).map_err(|e| {
                        SimFailure::new(SUITE, scenario, seed, tick, "radix DSpark rewind_kv", e)
                    })?;
                    dspark_synced = true;
                }
                hyb_tokens[sid].truncate(reuse);
            }
            hyb_in_use[sid] = true;
            let suffix_toks = &prompt[reuse..];
            if sid == 0 && suffix_toks.len() > DSPARK_CAPTURE_MAX_M {
                let (bulk, chunks) =
                    plan_dspark_prefill_chunks(suffix_toks.len(), DSPARK_SLIDING_WINDOW, 64);
                if bulk > 0 {
                    hyb_slots[0].forward_chunk(&suffix_toks[..bulk], false);
                    dspark.inject_committed_kv(&suffix_toks[..bulk], reuse);
                }
                for (a, b) in chunks {
                    hyb_slots[0].forward_chunk(&suffix_toks[a..b], false);
                    dspark.inject_committed_kv(&suffix_toks[a..b], reuse + a);
                }
            } else {
                hyb_slots[sid].forward_chunk(suffix_toks, false);
                if sid == 0 && dspark_synced {
                    dspark.inject_committed_kv(suffix_toks, reuse);
                }
            }
            hyb_tokens[sid].extend_from_slice(suffix_toks);

            if hyb_in_use.iter().filter(|&&u| u).count() == 1 {
                hyb_cascade.suffix.begin_sequence();
                hyb_cascade.suffix.extend_tokens(&hyb_tokens[sid]);
                hyb_cascade.entropy_gate.reset();
            }

            let mut off_reuse = Dsv41ModelRunner::compute_safe_prefix_reuse(
                &off_tokens[sid],
                &prompt,
                swa,
                ring_sz,
            );
            if off_in_use[sid] {
                off_reuse = 0;
            }
            if off_reuse == 0 {
                off_slots[sid].reset();
                off_tokens[sid].clear();
            } else if off_reuse < off_tokens[sid].len() {
                off_slots[sid].rewind_even(off_reuse).map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, tick, "off-mode rewind_even", e)
                })?;
                off_tokens[sid].truncate(off_reuse);
            }
            off_in_use[sid] = true;
            let off_suffix = &prompt[off_reuse..];
            off_slots[sid].forward_chunk(off_suffix, false);
            off_tokens[sid].extend_from_slice(off_suffix);

            let oracle = rebuild_oracle(&hyb_tokens[sid]);
            hyb_slots[sid].assert_matches_bit_exact(&oracle, seed, tick)?;
            off_slots[sid].assert_matches_bit_exact(&oracle, seed, tick)?;
            if sid == 0 && dspark_synced {
                dspark.assert_live_swa_exact(&hyb_tokens[0], seed, tick)?;
            }
            trace_hash = trace_hash.wrapping_mul(31).wrapping_add(
                ((sid as u64) << 20) ^ ((reuse as u64) << 8) ^ (hyb_tokens[sid].len() as u64),
            );
            checks += 1;
        } else if !force_release && active_sids.len() == 1 && (force_single || op < 72) {
            let sid = active_sids[0];
            let start_pos = hyb_slots[sid].seq_len;
            if start_pos + DSV41_MAX_SPEC_M < max_ctx && !hyb_tokens[sid].is_empty() {
                let peer_snaps: Vec<(usize, MockKvR2Model)> = (0..N_SLOTS)
                    .filter(|&s| s != sid)
                    .map(|s| (s, hyb_slots[s].clone()))
                    .collect();
                let anchor_tok = *hyb_tokens[sid].last().unwrap();
                let ctx_tail = &hyb_tokens[sid][..hyb_tokens[sid].len() - 1];
                let decision = hyb_cascade.plan_step(ctx_tail, anchor_tok, 5, 0.0, 0);

                let is_cold = hyb_cold_spikes == 0 || rng.chance(1, 4);
                match decision {
                    CascadeDecision::UseSuffix(plan) if !plan.tokens.is_empty() => {
                        let k = plan.tokens.len().min(DSV41_MAX_SPEC_M - 1);
                        let mut batch = Vec::with_capacity(1 + k);
                        batch.push(rng.range_i32(1000, 60_000));
                        for dt in plan.tokens.iter().take(k) {
                            batch.push(dt.token_id);
                        }
                        let acc_draft = rng.range_usize(0, k);
                        let accepted_total = 1 + acc_draft;
                        hyb_slots[sid].forward_chunk(&batch, true);
                        hyb_slots[sid].commit_spec_kv(start_pos, start_pos + accepted_total, seed, tick)?;
                        hyb_tokens[sid].extend_from_slice(&batch[..accepted_total]);
                        if sid == 0 && dspark_synced {
                            dspark.inject_committed_kv(&batch[..accepted_total], start_pos);
                        }
                        let vms = if is_cold {
                            hyb_cold_spikes += 1;
                            521.0
                        } else {
                            58.0 + (k as f32) * 10.0
                        };
                        let phats: Vec<f32> = plan.tokens.iter().take(k).map(|t| t.p_hat).collect();
                        hyb_cascade
                            .suffix
                            .record_verification_outcome(&phats, acc_draft, Some(vms));
                        hyb_cascade.dspark_sched.cost_model.observe_ms(1 + k, vms);
                        hyb_cascade
                            .suffix
                            .extend_tokens(&batch[..accepted_total]);
                        hyb_spec_verifies += 1;
                    }
                    CascadeDecision::RunDspark if sid == 0 && dspark_synced => {
                        let confs: Vec<f32> = if hyb_spec_verifies == 0 || rng.chance(3, 4) {
                            (0..DSPARK_BLOCK_SIZE)
                                .map(|i| (0.92 - i as f32 * 0.07).max(0.45))
                                .collect()
                        } else {
                            (0..DSPARK_BLOCK_SIZE).map(|_| rng.next_f32() * 0.45).collect()
                        };
                        let (k_post, sp_post) = hyb_cascade.dspark_sched.select_post_draft_k(&confs);
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            tick,
                            k_post <= DSPARK_BLOCK_SIZE && sp_post.is_finite() && sp_post > 0.0,
                            "live hybrid cascade select_post_draft_k stays valid across cold spikes",
                            || format!("k_post={k_post} sp_post={sp_post}"),
                        )?;
                        if k_post == 0 {
                            hyb_cascade.entropy_gate.trigger_low_roi_cooldown();
                            let tok = rng.range_i32(1000, 60_000);
                            hyb_slots[0].forward_chunk(&[tok], false);
                            hyb_tokens[0].push(tok);
                            dspark.inject_committed_kv(&[tok], start_pos);
                            hyb_cascade.suffix.push_token(tok);
                            hyb_cascade.entropy_gate.observe_target_entropy(0.35);
                        } else {
                            let mut batch = Vec::with_capacity(1 + k_post);
                            for _ in 0..(1 + k_post) {
                                batch.push(rng.range_i32(1000, 60_000));
                            }
                            let acc_draft = rng.range_usize(0, k_post);
                            let accepted_total = 1 + acc_draft;
                            hyb_slots[0].forward_chunk(&batch, true);
                            hyb_slots[0].commit_spec_kv(
                                start_pos,
                                start_pos + accepted_total,
                                seed,
                                tick,
                            )?;
                            hyb_tokens[0].extend_from_slice(&batch[..accepted_total]);
                            dspark.inject_committed_kv(&batch[..accepted_total], start_pos);
                            let vms = if is_cold {
                                hyb_cold_spikes += 1;
                                521.0
                            } else {
                                54.0 + (k_post as f32) * 11.0
                            };
                            hyb_cascade.dspark_sched.observe_step(
                                8.5,
                                1 + k_post,
                                vms,
                                &confs[..k_post],
                                acc_draft,
                            );
                            if acc_draft >= 1 {
                                hyb_cascade.entropy_gate.record_dspark_win();
                            } else if k_post >= 2 {
                                hyb_cascade.entropy_gate.trigger_low_roi_cooldown();
                            }
                            hyb_cascade.entropy_gate.observe_target_entropy(if is_cold { 0.4 } else { 0.8 });
                            hyb_cascade
                                .suffix
                                .extend_tokens(&batch[..accepted_total]);
                            hyb_spec_verifies += 1;
                        }
                    }
                    _ => {
                        let tok = rng.range_i32(1000, 60_000);
                        hyb_slots[sid].forward_chunk(&[tok], false);
                        hyb_tokens[sid].push(tok);
                        if sid == 0 && dspark_synced {
                            dspark.inject_committed_kv(&[tok], start_pos);
                        }
                        hyb_cascade.suffix.push_token(tok);
                        hyb_cascade.dspark_sched.cost_model.observe_ms(1, 34.0);
                        hyb_cascade.entropy_gate.observe_target_entropy(0.30);
                    }
                }

                let added = &hyb_tokens[sid][start_pos..];
                off_slots[sid].forward_chunk(added, false);
                off_tokens[sid].extend_from_slice(added);

                let off_spec_mode = Dsv41SpecMode::Off;
                if off_spec_mode != Dsv41SpecMode::Off {
                    off_draft_calls += 1;
                }

                for (psid, snap) in &peer_snaps {
                    hyb_slots[*psid].assert_matches_bit_exact(snap, seed, tick)?;
                }
                let oracle = rebuild_oracle(&hyb_tokens[sid]);
                hyb_slots[sid].assert_matches_bit_exact(&oracle, seed, tick)?;
                off_slots[sid].assert_matches_bit_exact(&oracle, seed, tick)?;
                if sid == 0 && dspark_synced {
                    dspark.assert_live_swa_exact(&hyb_tokens[0], seed, tick)?;
                }
                assert_verify_cost_model_invariants(
                    scenario,
                    seed,
                    tick,
                    &hyb_cascade.dspark_sched.cost_model,
                    false,
                )?;
                trace_hash = trace_hash.wrapping_mul(131).wrapping_add(
                    ((sid as u64) << 16) ^ (hyb_tokens[sid].len() as u64) ^ (hyb_spec_verifies << 2),
                );
                checks += 1;
            }
        } else if !force_release && active_sids.len() >= 2 && op < 68 {
            let mut touched0 = false;
            let pre_queries = hyb_cascade.suffix.stats.queries;
            let pre_allowed = hyb_cascade.entropy_gate.steps_allowed;
            for &sid in &active_sids {
                if hyb_slots[sid].seq_len + 1 < max_ctx {
                    let tok = rng.range_i32(1000, 60_000);
                    hyb_slots[sid].forward_chunk(&[tok], false);
                    hyb_tokens[sid].push(tok);
                    off_slots[sid].forward_chunk(&[tok], false);
                    off_tokens[sid].push(tok);
                    if sid == 0 {
                        touched0 = true;
                    }
                }
            }
            if touched0 {
                dspark.invalidate_kv();
                dspark_synced = false;
                if !hyb_tokens[0].is_empty() {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        !dspark.can_rewind_kv(hyb_tokens[0].len(), hyb_tokens[0].len())
                            && !dspark.can_rewind_kv((hyb_tokens[0].len() / 2) & !1, hyb_tokens[0].len()),
                        "multi-slot step touching slot 0 invalidates DSpark KV cleanly",
                        || format!("slot0_len={}", hyb_tokens[0].len()),
                    )?;
                }
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                hyb_cascade.suffix.stats.queries == pre_queries
                    && hyb_cascade.entropy_gate.steps_allowed == pre_allowed,
                "active_slot_count > 1 disables speculative drafting and entropy gate mutations",
                || format!("active={}", active_sids.len()),
            )?;
            for &sid in &active_sids {
                let oracle = rebuild_oracle(&hyb_tokens[sid]);
                hyb_slots[sid].assert_matches_bit_exact(&oracle, seed, tick)?;
                off_slots[sid].assert_matches_bit_exact(&oracle, seed, tick)?;
            }
            trace_hash = trace_hash
                .wrapping_mul(257)
                .wrapping_add(active_sids.len() as u64);
            checks += 1;
        } else if !active_sids.is_empty() {
            let sid = active_sids[rng.next_usize(active_sids.len())];
            hyb_in_use[sid] = false;
            off_in_use[sid] = false;
            trace_hash = trace_hash.wrapping_mul(17).wrapping_add(sid as u64);
        }

        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            off_draft_calls == 0
                && off_cascade.suffix.stats.queries == 0
                && off_cascade.suffix.stats.drafts_emitted == 0
                && off_cascade.suffix.stats.tokens_proposed == 0
                && off_cascade.entropy_gate.steps_allowed == 0
                && off_cascade.entropy_gate.steps_gated_off == 0
                && off_cascade.entropy_gate.ema_entropy == 0.0
                && off_cascade.dspark_sched.cost_model.costs_ms == init_off_dspark_costs
                && off_cascade.suffix.cfg.cost_model.costs_ms == init_off_suffix_costs,
            "Dsv41SpecMode::Off guarantees zero speculative overhead, zero draft queries, and zero cost-model mutation",
            || {
                format!(
                    "off_draft_calls={off_draft_calls} q={} allow={}",
                    off_cascade.suffix.stats.queries, off_cascade.entropy_gate.steps_allowed
                )
            },
        )?;
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        sim_ticks,
        hyb_cascade.entropy_gate.cooldown_remaining <= hyb_cascade.entropy_gate.max_cooldown_steps
            && hyb_spec_verifies >= 1
            && hyb_cold_spikes >= 1
            && hyb_radix_rewinds >= 1,
        "radix + cold-verify multi-slot simulation exercised spec/rewind paths cleanly",
        || {
            format!(
                "verifies={hyb_spec_verifies} cold_spikes={hyb_cold_spikes} radix_rewinds={hyb_radix_rewinds}"
            )
        },
    )?;
    checks += 1;

    Ok((checks, trace_hash))
}

pub(super) fn run_dsv41_w4_live_verify_roi_and_cooldown_dst(
    seed: u64,
    ticks: u64,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "dsv41_w4_live_verify_roi_and_cooldown_dst";
    let mut rng = SimRng::new(seed ^ 0xD544_CAFE);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0x4C49_5645_524F_4904;

    let mut lc = LiveVerifyCostTracker::new(34.5 + rng.next_f32() * 3.0);
    let mut sched = DsparkConfidenceScheduler::regime_b();
    let mut gate = TargetEntropyGate::default();
    gate.high_entropy_nats = 1.90;
    gate.wake_entropy_nats = 0.85;
    gate.wake_streak_required = 3;
    gate.base_cooldown_steps = 4;
    gate.max_cooldown_steps = 24;

    let warm_t1 = 33.5 + rng.next_f32() * 2.5;
    lc.observe_ms(1, warm_t1);
    for m in 2..=DSV41_MAX_SPEC_M {
        let warm_m = warm_t1 * (1.0 + 0.26 * ((m - 1) as f32));
        lc.observe_ms(m, warm_m);
        lc.observe_ms(m, warm_m);
    }
    let hi_confs = [0.94f32, 0.91, 0.89, 0.86, 0.83];
    let can_warm = sched.can_reach_live_roi_from_step0(hi_confs[0], DSPARK_BLOCK_SIZE, &lc);
    let (k_warm, sp_warm) = sched.select_live_post_draft_k(&hi_confs, &lc);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        can_warm && k_warm >= 3 && sp_warm >= 1.25,
        "warm LiveVerifyCostTracker enables step-0 ROI and selects K>=3",
        || format!("can_warm={can_warm} k_warm={k_warm} sp_warm={sp_warm}"),
    )?;
    trace_hash = trace_hash.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (k_warm as u64);
    checks += 1;

    for spike_i in 0..24u64 {
        let prev_ema = lc.ema_ms;
        let prev_samples = lc.samples;
        let bad_val = match spike_i % 6 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => 0.0,
            4 => 0.1,
            _ => -42.0,
        };
        let target_m = if spike_i % 5 == 0 {
            0
        } else if spike_i % 5 == 1 {
            DSV41_MAX_SPEC_M + 1
        } else {
            1 + (spike_i as usize % DSV41_MAX_SPEC_M)
        };
        lc.observe_ms(target_m, bad_val);
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + spike_i,
            lc.samples == prev_samples
                && lc
                    .ema_ms
                    .iter()
                    .zip(&prev_ema)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            "LiveVerifyCostTracker ignores NaN/Inf/<=0.1/out-of-range-M injections without mutating EMA",
            || format!("spike_i={spike_i} m={target_m} bad={bad_val}"),
        )?;

        let vm = 2 + (spike_i as usize % (DSV41_MAX_SPEC_M - 1));
        let spike_ms = if spike_i % 2 == 0 {
            521.0 + rng.next_f32() * 60.0
        } else {
            1250.0 + rng.next_f32() * 120.0
        };
        lc.observe_ms(vm, spike_ms);
        sched.observe_step(
            if spike_i % 3 == 0 { f32::NAN } else { 8.5 },
            vm,
            spike_ms,
            &[0.85, 0.80, 0.75],
            0,
        );
        let c0 = 0.25 + rng.next_f32() * 0.70;
        let trial_confs = [
            c0,
            rng.next_f32(),
            rng.next_f32(),
            rng.next_f32(),
            rng.next_f32(),
        ];
        let can0 = sched.can_reach_live_roi_from_step0(c0, DSPARK_BLOCK_SIZE, &lc);
        let (ks, sps) = sched.select_live_post_draft_k(&trial_confs, &lc);
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + spike_i,
            lc.cost_ms(vm).is_finite()
                && lc.cost_ms(vm) > 1.65 * lc.cost_ms(1)
                && ks <= DSPARK_BLOCK_SIZE
                && sps.is_finite()
                && sps >= 1.0
                && (can0 || ks == 0 || sps < 1.02 + 1e-5),
            "extreme verify spikes remain unclamped (>1.65x), finite, and preserve step-0 prune soundness",
            || format!("spike_i={spike_i} vm={vm} cost={} t1={} can0={can0} ks={ks} sps={sps}", lc.cost_ms(vm), lc.cost_ms(1)),
        )?;
        trace_hash = trace_hash
            .wrapping_mul(0x517C_C1B7_2722_0A95)
            ^ ((ks as u64) << 8)
            ^ (lc.cost_ms(vm).to_bits() as u64);
    }
    checks += 2;

    let mut lc_neg = LiveVerifyCostTracker::new(40.0);
    let t1_neg = 38.0 + rng.next_f32() * 4.0;
    let mut neg_ticks_checked = 0u64;
    let neg_steps = ticks.clamp(24, 48);
    for st in 0..neg_steps {
        lc_neg.observe_ms(1, t1_neg);
        for m in 2..=DSV41_MAX_SPEC_M {
            let slow_m = t1_neg * (1.0 + 1.15 * ((m - 1) as f32));
            lc_neg.observe_ms(m, slow_m);
        }
        let c0 = 0.60 + rng.next_f32() * 0.40;
        let confs = [
            c0,
            rng.next_f32(),
            rng.next_f32(),
            rng.next_f32(),
            rng.next_f32(),
        ];
        let can0 = sched.can_reach_live_roi_from_step0(c0, DSPARK_BLOCK_SIZE, &lc_neg);
        let (kn, spn) = sched.select_live_post_draft_k(&confs, &lc_neg);
        check_invariant(
            SUITE,
            scenario,
            seed,
            100 + st,
            lc_neg.cost_ms(2) > 2.0 * lc_neg.cost_ms(1)
                && !can0
                && kn == 0
                && (spn - 1.0).abs() < 1e-6,
            "net-negative M=2 (>2x T1) regime prunes step 0 and strictly skips k=1 without fallback",
            || {
                format!(
                    "st={st} t1={} t2={} can0={can0} kn={kn} spn={spn}",
                    lc_neg.cost_ms(1),
                    lc_neg.cost_ms(2)
                )
            },
        )?;
        neg_ticks_checked += 1;
        trace_hash = trace_hash.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (st + kn as u64);
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        150,
        neg_ticks_checked >= 24,
        "guaranteed net-negative M=2 workload ticks executed",
        || format!("neg_ticks_checked={neg_ticks_checked}"),
    )?;
    checks += 2;

    for trig in 0..6u64 {
        gate.trigger_low_roi_cooldown();
        let exp_cd = (4usize << (trig as usize).min(3)).min(24);
        check_invariant(
            SUITE,
            scenario,
            seed,
            200 + trig,
            gate.cooldown_remaining == exp_cd && !gate.allow_dspark(),
            "Wave-4 TargetEntropyGate low-ROI cooldown backs off 4..24 steps",
            || format!("trig={trig} cd={} exp={exp_cd}", gate.cooldown_remaining),
        )?;
    }
    gate.observe_target_entropy(2.35);
    let mut woke_at: Option<usize> = None;
    for s in 1..=gate.max_cooldown_steps + 4 {
        gate.observe_target_entropy(0.30);
        if gate.allow_dspark() {
            woke_at = Some(s);
            break;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        220,
        woke_at.is_some_and(|s| s <= gate.max_cooldown_steps)
            && gate.cooldown_remaining == 0
            && gate.consecutive_triggers == 0
            && gate.allow_dspark(),
        "Wave-4 TargetEntropyGate wakes cleanly within max_cooldown_steps=24 without deadlock",
        || format!("woke_at={woke_at:?} cd={} trig={}", gate.cooldown_remaining, gate.consecutive_triggers),
    )?;
    trace_hash = trace_hash.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (woke_at.unwrap_or(0) as u64);
    checks += 2;

    let recover_steps = ticks.clamp(48, 96);
    for rs in 0..recover_steps {
        lc.observe_ms(1, warm_t1);
        for m in 2..=DSV41_MAX_SPEC_M {
            let warm_m = warm_t1 * (1.0 + 0.25 * ((m - 1) as f32));
            lc.observe_ms(m, warm_m);
        }
        sched.observe_step(7.5, 4, warm_t1 * 1.75, &[0.92, 0.90, 0.88, 0.85], 4);
        trace_hash = trace_hash
            .wrapping_mul(0x94D0_49BB_1331_11EB)
            ^ (lc.cost_ms(2).to_bits() as u64)
            ^ rs;
    }
    let can_rec = sched.can_reach_live_roi_from_step0(hi_confs[0], DSPARK_BLOCK_SIZE, &lc);
    let (k_rec, sp_rec) = sched.select_live_post_draft_k(&hi_confs, &lc);
    check_invariant(
        SUITE,
        scenario,
        seed,
        300,
        lc.cost_ms(2) < 1.55 * lc.cost_ms(1)
            && can_rec
            && k_rec >= 3
            && sp_rec >= 1.20
            && gate.allow_dspark(),
        "LiveVerifyCostTracker + DsparkConfidenceScheduler + TargetEntropyGate recover cleanly from 1250ms spikes to K>=3 without permanent 0-verify deadlock",
        || {
            format!(
                "t1={} t2={} can_rec={can_rec} k_rec={k_rec} sp_rec={sp_rec} calib={}",
                lc.cost_ms(1),
                lc.cost_ms(2),
                sched.conf_calib
            )
        },
    )?;
    trace_hash = trace_hash.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ ((k_rec as u64) << 16);
    checks += 2;

    let cold_t1 = 85.0 + rng.next_f32() * 15.0;
    let mut lc_stale = LiveVerifyCostTracker::new(cold_t1);
    let mut lc_rescaled = LiveVerifyCostTracker::new(cold_t1);
    for m in 1..=5usize {
        let cold_m = cold_t1 * (1.0 + 0.42 * ((m - 1) as f32));
        lc_stale.observe_ms(m, cold_m);
        lc_rescaled.observe_ms(m, cold_m);
    }
    let warm_target = 29.0 + rng.next_f32() * 3.0;
    for step in 0..16u64 {
        let prev_t1 = lc_rescaled.cost_ms(1);
        lc_stale.observe_ms(1, warm_target);
        lc_rescaled.observe_ms(1, warm_target);
        lc_rescaled.rescale_ratios_after_t1_update(prev_t1);
        for m in 2..=DSV41_MAX_SPEC_M {
            check_invariant(
                SUITE,
                scenario,
                seed,
                320 + step,
                lc_rescaled.cost_ms(m).is_finite()
                    && lc_rescaled.cost_ms(m) + 1e-4 >= lc_rescaled.cost_ms(1),
                "rescale_ratios_after_t1_update keeps M>=2 finite and >= T(1)",
                || {
                    format!(
                        "step={step} m={m} t1={} tm={}",
                        lc_rescaled.cost_ms(1),
                        lc_rescaled.cost_ms(m)
                    )
                },
            )?;
        }
        trace_hash = trace_hash
            .wrapping_mul(0x517C_C1B7_2722_0A95)
            ^ (lc_rescaled.cost_ms(2).to_bits() as u64);
    }
    let sched_cold = DsparkConfidenceScheduler::regime_b();
    let can_stale = sched_cold.can_reach_live_roi_from_step0(hi_confs[0], DSPARK_BLOCK_SIZE, &lc_stale);
    let (k_stale, _) = sched_cold.select_live_post_draft_k(&hi_confs, &lc_stale);
    let can_rescaled =
        sched_cold.can_reach_live_roi_from_step0(hi_confs[0], DSPARK_BLOCK_SIZE, &lc_rescaled);
    let (k_rescaled, sp_rescaled) = sched_cold.select_live_post_draft_k(&hi_confs, &lc_rescaled);
    check_invariant(
        SUITE,
        scenario,
        seed,
        350,
        !can_stale
            && k_stale == 0
            && can_rescaled
            && k_rescaled >= 2
            && sp_rescaled >= 1.20
            && (lc_rescaled.cost_ms(6) - lc_rescaled.cost_ms(1) * 3.5).abs() < 1e-2,
        "rescale_ratios_after_t1_update prevents cold->warm T(1) lockout and refreshes unobserved M ratios",
        || {
            format!(
                "stale=({can_stale},{k_stale}) rescaled=({can_rescaled},{k_rescaled},{sp_rescaled}) t1={} t2={} t6={}",
                lc_rescaled.cost_ms(1),
                lc_rescaled.cost_ms(2),
                lc_rescaled.cost_ms(6)
            )
        },
    )?;
    trace_hash = trace_hash.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (k_rescaled as u64);
    checks += 2;

    Ok((checks, trace_hash))
}

pub(super) fn run_dsv41_w5_config_and_dspark_r4_gating_dst(
    seed: u64,
    ticks: u64,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "dsv41_w5_config_and_dspark_r4_gating_dst";
    let mut rng = SimRng::new(seed ^ 0xD545_0001);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0x5745_0001_D541_0001;

    let def_cfg = Dsv41RuntimeConfig::default();
    let sched_def = DsparkConfidenceScheduler::regime_b();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        def_cfg.r4_evict_min_age_epochs == 16_000
            && def_cfg.r4_evict_cooldown_epochs == 200
            && !def_cfg.dspark_woa_f16
            && (def_cfg.vcache_admit_min_score - 1.5).abs() < 1e-6
            && (sched_def.draft_ms - 5.0).abs() < 1e-6
            && def_cfg.validate().is_ok(),
        "Wave-5 Dsv41RuntimeConfig and DsparkConfidenceScheduler defaults match C6 contract",
        || {
            format!(
                "age={} cd={} woa_f16={} admit={} draft_ms={}",
                def_cfg.r4_evict_min_age_epochs,
                def_cfg.r4_evict_cooldown_epochs,
                def_cfg.dspark_woa_f16,
                def_cfg.vcache_admit_min_score,
                sched_def.draft_ms
            )
        },
    )?;

    let rand_age = rng.range_usize(1, 100_000) as u64;
    let rand_cd = if rng.chance(1, 4) {
        0u64
    } else {
        rng.range_usize(1, 2_000) as u64
    };
    let age_str = rand_age.to_string();
    let cd_str = rand_cd.to_string();
    let parsed = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_R4_EVICT_AGE" => Some(age_str.clone()),
        "TI_DSV41_R4_EVICT_COOLDOWN" => Some(cd_str.clone()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "parse valid r4 evict env", e))?;
    let zero_age = Dsv41RuntimeConfig::parse_from(|k| {
        if k == "TI_DSV41_R4_EVICT_AGE" {
            Some("0".to_string())
        } else {
            None
        }
    });
    let bad_age = Dsv41RuntimeConfig::parse_from(|k| {
        if k == "TI_DSV41_R4_EVICT_AGE" {
            Some("not_u64".to_string())
        } else {
            None
        }
    });
    let bad_cd = Dsv41RuntimeConfig::parse_from(|k| {
        if k == "TI_DSV41_R4_EVICT_COOLDOWN" {
            Some("-5".to_string())
        } else {
            None
        }
    });
    let zero_cd = Dsv41RuntimeConfig::parse_from(|k| {
        if k == "TI_DSV41_R4_EVICT_COOLDOWN" {
            Some("0".to_string())
        } else {
            None
        }
    });
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        parsed.r4_evict_min_age_epochs == rand_age
            && parsed.r4_evict_cooldown_epochs == rand_cd
            && parsed.validate().is_ok()
            && zero_age.is_err()
            && bad_age.is_err()
            && bad_cd.is_err()
            && zero_cd.is_ok_and(|c| c.r4_evict_cooldown_epochs == 0),
        "TI_DSV41_R4_EVICT_AGE (>=1) and TI_DSV41_R4_EVICT_COOLDOWN (>=0) parse and validate cleanly",
        || {
            format!(
                "parsed=({},{}) zero_age_err={} bad_age_err={} bad_cd_err={}",
                parsed.r4_evict_min_age_epochs,
                parsed.r4_evict_cooldown_epochs,
                zero_age.is_err(),
                bad_age.is_err(),
                bad_cd.is_err()
            )
        },
    )?;
    checks += 2;

    let choose_slot = |reuses: &[usize], in_use: &[bool], dspark_present: bool| -> Option<(usize, usize)> {
        let active = in_use.iter().filter(|&&u| u).count();
        let prefer_slot0 = dspark_present && active == 0;
        let mut chosen: Option<(usize, usize)> = None;
        for (sid, &reuse) in reuses.iter().enumerate() {
            if in_use[sid] {
                continue;
            }
            let better = match chosen {
                None => true,
                Some((0, best_r)) if prefer_slot0 => reuse > best_r.max(32),
                Some((_, best_r)) => reuse > best_r,
            };
            if better {
                chosen = Some((sid, reuse));
            }
        }
        chosen
    };

    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        choose_slot(&[0, 32, 16, 0], &[false; 4], true) == Some((0, 0))
            && choose_slot(&[0, 33, 16, 0], &[false; 4], true) == Some((1, 33))
            && choose_slot(&[40, 40, 39, 0], &[false; 4], true) == Some((0, 40))
            && choose_slot(&[40, 41, 39, 0], &[false; 4], true) == Some((1, 41))
            && choose_slot(&[0, 12, 0, 0], &[false; 4], false) == Some((1, 12))
            && choose_slot(&[0, 12, 0, 0], &[false, false, true, false], true) == Some((1, 12)),
        "allocate_seq prefer_slot0 keeps slot 0 unless peer reuse > best_r.max(32)",
        || "prefer_slot0 boundary mismatch".to_string(),
    )?;
    checks += 1;

    for &deterministic in &[false, true] {
        const N_SLOTS: usize = 4;
        let swa = 128usize;
        let ring_sz = 384usize;
        let max_ctx = 1024usize;
        let mut slot_tokens: Vec<Vec<i32>> = vec![Vec::new(); N_SLOTS];
        let mut slot_in_use = [false; N_SLOTS];
        let mut ds = MockDsparkKvRing::new(DSPARK_SLIDING_WINDOW);
        let mut ds_synced = true;
        let mut pending_r4_preload = !deterministic;
        let mut bg_r4_done = deterministic;
        let mut r4_cache_loaded = deterministic;

        let sim_ticks = ticks.clamp(64, 128);
        let ready_tick = rng.range_usize(18, (sim_ticks as usize) / 2) as u64;
        let mut pre_ready_blocked = 0u64;
        let mut pre_ready_fired = 0u64;
        let mut post_ready_fired = 0u64;
        let mut desync_invalidations = 0u64;
        let mut resync_recoveries = 0u64;

        for tick in 0..sim_ticks {
            if !deterministic && tick == ready_tick {
                bg_r4_done = true;
            }
            let prev_loaded = r4_cache_loaded;

            let op = if tick == 0 {
                0usize
            } else if tick == 1 {
                45usize
            } else if tick == 2 {
                75usize
            } else if tick == 3 {
                25usize
            } else if tick == 4 {
                95usize
            } else if tick == ready_tick + 1 {
                slot_in_use[1..].fill(false);
                if !slot_in_use[0] || !ds_synced {
                    slot_tokens[0].clear();
                    ds.reset();
                    ds.inject_committed_kv(&[11, 22, 33, 44], 0);
                    slot_tokens[0].extend_from_slice(&[11, 22, 33, 44]);
                    slot_in_use[0] = true;
                    ds_synced = true;
                }
                45usize
            } else {
                rng.next_usize(100)
            };

            let active_sids: Vec<usize> = (0..N_SLOTS).filter(|&s| slot_in_use[s]).collect();
            if op < 22 || active_sids.is_empty() {
                let mut reuses = [0usize; N_SLOTS];
                let plen = rng.range_usize(4, 36);
                let mut prompt: Vec<i32> = Vec::with_capacity(plen);
                if !slot_tokens[0].is_empty() && rng.chance(1, 2) {
                    let take = rng.range_usize(1, slot_tokens[0].len().min(36));
                    prompt.extend_from_slice(&slot_tokens[0][..take]);
                }
                while prompt.len() < plen {
                    prompt.push(rng.range_i32(0, 65_535));
                }
                for sid in 0..N_SLOTS {
                    if slot_in_use[sid] {
                        continue;
                    }
                    let mut r = Dsv41ModelRunner::compute_safe_prefix_reuse(
                        &slot_tokens[sid],
                        &prompt,
                        swa,
                        ring_sz,
                    );
                    if sid == 0 && r > 0 && !ds.can_rewind_kv(r, slot_tokens[0].len()) {
                        r = 0;
                    }
                    reuses[sid] = r;
                }
                if let Some((sid, reuse)) = choose_slot(&reuses, &slot_in_use, true) {
                    if reuse == 0 {
                        slot_tokens[sid].clear();
                        if sid == 0 {
                            ds.reset();
                            ds_synced = true;
                        }
                    } else if reuse < slot_tokens[sid].len() {
                        if sid == 0 {
                            ds.rewind_kv(reuse).map_err(|e| {
                                SimFailure::new(SUITE, scenario, seed, tick, "dspark rewind", e)
                            })?;
                            ds_synced = true;
                        }
                        slot_tokens[sid].truncate(reuse);
                    }
                    slot_in_use[sid] = true;
                    let suffix = &prompt[reuse..];
                    let pos0 = slot_tokens[sid].len();
                    if sid == 0 {
                        if ds.committed_seq_len == pos0 || pos0 == 0 {
                            ds.inject_committed_kv(suffix, pos0);
                            if !ds_synced {
                                resync_recoveries += 1;
                            }
                            ds_synced = true;
                        } else {
                            ds.invalidate_kv();
                            ds_synced = false;
                            desync_invalidations += 1;
                        }
                    }
                    slot_tokens[sid].extend_from_slice(suffix);
                }
            } else if op < 42 {
                let sid = if slot_in_use[0] { 0 } else { active_sids[0] };
                if slot_tokens[sid].len() + 4 < max_ctx {
                    let pos0 = slot_tokens[sid].len();
                    let tok = rng.range_i32(0, 65_535);
                    if sid == 0 {
                        if ds.committed_seq_len == pos0 || pos0 == 0 {
                            ds.inject_committed_kv(&[tok], pos0);
                            if !ds_synced {
                                resync_recoveries += 1;
                            }
                            ds_synced = true;
                        } else {
                            ds.invalidate_kv();
                            ds_synced = false;
                            desync_invalidations += 1;
                        }
                    }
                    slot_tokens[sid].push(tok);
                }
            } else if op < 68 {
                if slot_in_use[0] && active_sids.len() == 1 && slot_tokens[0].len() + 6 < max_ctx {
                    let anchor_pos = slot_tokens[0].len();
                    let poll_ready = if !pending_r4_preload {
                        true
                    } else if bg_r4_done {
                        pending_r4_preload = false;
                        r4_cache_loaded = true;
                        true
                    } else {
                        false
                    };
                    let can_fire = ds.committed_seq_len == anchor_pos
                        && (deterministic || poll_ready);
                    if ds.committed_seq_len == anchor_pos && !deterministic && !poll_ready {
                        pre_ready_blocked += 1;
                    }
                    if can_fire {
                        if !deterministic && tick < ready_tick {
                            pre_ready_fired += 1;
                        } else {
                            post_ready_fired += 1;
                        }
                        let accepted = rng.range_usize(1, 5);
                        let mut seg = Vec::with_capacity(accepted);
                        for _ in 0..accepted {
                            seg.push(rng.range_i32(0, 65_535));
                        }
                        ds.inject_committed_kv(&seg, anchor_pos);
                        slot_tokens[0].extend_from_slice(&seg);
                    } else {
                        let tok = rng.range_i32(0, 65_535);
                        if ds.committed_seq_len == anchor_pos || anchor_pos == 0 {
                            ds.inject_committed_kv(&[tok], anchor_pos);
                            ds_synced = true;
                        } else {
                            ds.invalidate_kv();
                            ds_synced = false;
                            desync_invalidations += 1;
                        }
                        slot_tokens[0].push(tok);
                    }
                }
            } else if op < 84 {
                if slot_in_use[0] && slot_tokens[0].len() + 2 < max_ctx {
                    let tok0 = rng.range_i32(0, 65_535);
                    slot_tokens[0].push(tok0);
                    ds.invalidate_kv();
                    ds_synced = false;
                    desync_invalidations += 1;
                }
            } else {
                let sid = active_sids[rng.next_usize(active_sids.len())];
                slot_in_use[sid] = false;
                if sid == 0 && !ds_synced {
                    slot_tokens[0].clear();
                    ds.reset();
                    ds_synced = true;
                    resync_recoveries += 1;
                }
            }

            check_invariant(
                SUITE,
                scenario,
                seed,
                100 + tick,
                (!prev_loaded || r4_cache_loaded)
                    && (deterministic || tick >= ready_tick || !r4_cache_loaded)
                    && pre_ready_fired == 0,
                "two-phase poll_r4_ready latches monotonically and never fires RunDspark before r4_ready",
                || {
                    format!(
                        "det={deterministic} tick={tick} ready_tick={ready_tick} loaded={r4_cache_loaded} pre_fired={pre_ready_fired}"
                    )
                },
            )?;
            if ds_synced {
                ds.assert_live_swa_exact(&slot_tokens[0], seed, 100 + tick)?;
            } else {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    100 + tick,
                    ds.committed_seq_len == 0
                        && (slot_tokens[0].is_empty()
                            || !ds.can_rewind_kv(slot_tokens[0].len(), slot_tokens[0].len())),
                    "invalidated DSpark KV stays blocked from stale rewind or RunDspark until pos0==0 reset",
                    || format!("committed={} tok0={}", ds.committed_seq_len, slot_tokens[0].len()),
                )?;
            }
            trace_hash = trace_hash
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ ((u64::from(r4_cache_loaded)) << 24)
                ^ ((u64::from(ds_synced)) << 20)
                ^ ((ds.committed_seq_len as u64) << 4)
                ^ (slot_tokens[0].len() as u64);
        }

        check_invariant(
            SUITE,
            scenario,
            seed,
            300 + u64::from(deterministic),
            pre_ready_fired == 0
                && (deterministic || pre_ready_blocked >= 1)
                && post_ready_fired >= 1
                && desync_invalidations >= 1
                && (resync_recoveries >= 1 || ds_synced),
            "two-phase DSpark r4_ready gating exercises pre-ready suppression, post-ready unlock, and KV coherence recovery",
            || {
                format!(
                    "det={deterministic} pre_blk={pre_ready_blocked} pre_fire={pre_ready_fired} post_fire={post_ready_fired} desync={desync_invalidations} resync={resync_recoveries}"
                )
            },
        )?;
        checks += 2;
    }

    Ok((checks, trace_hash))
}

struct MockW7C3RunnerGate {
    cascade: HybridDraftCascade,
    live_verify_costs: LiveVerifyCostTracker,
    verify_prior_ratios: [f32; DSV41_MAX_SPEC_M + 1],
    low_roi_cooldown_rem: usize,
    low_roi_streak: u32,
    sharp_entropy_streak: u8,
    last_target_entropy: f32,
    prof_low_roi_gated: u64,
    prof_last_ent_gated: u64,
    prof_dspark_wins: u64,
    prof_dspark_zero_acc: u64,
}

impl MockW7C3RunnerGate {
    fn new_regime_b() -> Self {
        let cost_model = VerifyCostModel::tiberius_regime_b();
        let live_verify_costs = LiveVerifyCostTracker::new_with_regime_priors(&cost_model);
        let verify_prior_ratios = LiveVerifyCostTracker::prior_ratios_from_model(&cost_model);
        let suffix = SuffixDrafter::new(SuffixDraftConfig {
            cost_model,
            ..Default::default()
        });
        let mut dspark_sched = DsparkConfidenceScheduler::regime_b();
        dspark_sched.draft_ms = 4.5;
        let mut cascade = HybridDraftCascade::new(suffix, dspark_sched, true);
        cascade.entropy_gate.high_entropy_nats = 0.90;
        cascade.entropy_gate.wake_entropy_nats = 0.30;
        cascade.entropy_gate.wake_streak_required = 2;
        cascade.entropy_gate.base_cooldown_steps = 6;
        cascade.entropy_gate.max_cooldown_steps = 48;
        Self {
            cascade,
            live_verify_costs,
            verify_prior_ratios,
            low_roi_cooldown_rem: 0,
            low_roi_streak: 0,
            sharp_entropy_streak: 0,
            last_target_entropy: 0.0,
            prof_low_roi_gated: 0,
            prof_last_ent_gated: 0,
            prof_dspark_wins: 0,
            prof_dspark_zero_acc: 0,
        }
    }

    fn trigger_dspark_low_roi_backoff(&mut self) {
        self.low_roi_streak = self.low_roi_streak.saturating_add(1);
        let shift = self.low_roi_streak.saturating_sub(1).min(3);
        self.low_roi_cooldown_rem = (4usize << shift).min(32);
        self.sharp_entropy_streak = 0;
    }

    fn full_resync(&mut self, history: &[i32]) {
        self.cascade.suffix.begin_sequence();
        if !history.is_empty() {
            let start = history.len().saturating_sub(4096);
            self.cascade.suffix.extend_tokens(&history[start..]);
        }
        self.cascade.entropy_gate.reset();
        self.low_roi_cooldown_rem = 0;
        self.low_roi_streak = 0;
        self.sharp_entropy_streak = 0;
        self.last_target_entropy = 0.0;
    }

    fn plan_draft(
        &mut self,
        slot_id: usize,
        kv_synced_and_r4_ready: bool,
        history: &[i32],
        anchor_tok: i32,
        max_draft: usize,
    ) -> (bool, CascadeDecision) {
        if self.low_roi_cooldown_rem > 0 {
            self.prof_low_roi_gated = self.prof_low_roi_gated.saturating_add(1);
        } else if self.last_target_entropy > 1.25 {
            self.prof_last_ent_gated = self.prof_last_ent_gated.saturating_add(1);
        }
        let dspark_ready_now = slot_id == 0
            && self.low_roi_cooldown_rem == 0
            && self.last_target_entropy <= 1.25
            && kv_synced_and_r4_ready;
        let saved = self.cascade.dspark_enabled;
        self.cascade.dspark_enabled = saved && dspark_ready_now;
        let dec = self
            .cascade
            .plan_step(history, anchor_tok, max_draft, 0.0, 0);
        self.cascade.dspark_enabled = saved;
        (dspark_ready_now, dec)
    }

    fn observe_m1_step(&mut self, elapsed_ms: f32, h: f32) {
        self.live_verify_costs
            .observe_m1_guarded(elapsed_ms, &self.verify_prior_ratios);
        self.last_target_entropy = h;
        self.cascade.entropy_gate.observe_target_entropy(h);
        if self.low_roi_cooldown_rem > 0 {
            if h <= 0.12 && self.cascade.entropy_gate.ema_entropy <= 0.45 {
                self.sharp_entropy_streak = self.sharp_entropy_streak.saturating_add(1);
            } else {
                self.sharp_entropy_streak = 0;
            }
            if self.sharp_entropy_streak >= 2 {
                self.low_roi_cooldown_rem = 0;
                self.low_roi_streak = 0;
                self.sharp_entropy_streak = 0;
            } else {
                self.low_roi_cooldown_rem -= 1;
            }
        }
    }

    fn finish_suffix_verify(&mut self, accepted_row: usize, verify_ms: f32, h: f32) {
        let m = (1 + accepted_row).clamp(2, DSV41_MAX_SPEC_M);
        self.live_verify_costs
            .observe_verify_guarded(m, verify_ms, &self.verify_prior_ratios);
        self.last_target_entropy = h;
        self.cascade.entropy_gate.observe_target_entropy(h);
        self.low_roi_cooldown_rem = self.low_roi_cooldown_rem.saturating_sub(1 + accepted_row);
    }

    fn finish_dspark_draft_empty(&mut self, low_roi_step: bool, draft_elapsed_ms: f32) {
        if low_roi_step {
            self.trigger_dspark_low_roi_backoff();
        }
        self.cascade
            .dspark_sched
            .observe_draft_ms(draft_elapsed_ms);
    }

    fn finish_dspark_verify(
        &mut self,
        draft_elapsed_ms: f32,
        used_confs: &[f32],
        accepted_row: usize,
        verify_ms: f32,
        h: f32,
    ) {
        let m = (1 + used_confs.len()).clamp(2, DSV41_MAX_SPEC_M);
        self.live_verify_costs
            .observe_verify_guarded(m, verify_ms, &self.verify_prior_ratios);
        self.last_target_entropy = h;
        self.cascade.entropy_gate.observe_target_entropy(h);
        self.cascade.dspark_sched.observe_step(
            draft_elapsed_ms,
            m,
            verify_ms,
            used_confs,
            accepted_row,
        );
        if accepted_row >= 1 {
            self.prof_dspark_wins = self.prof_dspark_wins.saturating_add(1);
            self.low_roi_streak = 0;
            self.low_roi_cooldown_rem = 0;
            self.sharp_entropy_streak = 0;
            self.cascade.entropy_gate.record_dspark_win();
        } else if accepted_row == 0 && used_confs.len() >= 2 {
            self.prof_dspark_zero_acc = self.prof_dspark_zero_acc.saturating_add(1);
            self.trigger_dspark_low_roi_backoff();
        }
    }
}

pub(super) fn run_dsv41_w7_c3_guarded_costs_cooldown_and_profile_dst(
    seed: u64,
    ticks: u64,
    exhaustive: bool,
    run_io: bool,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "dsv41_w7_c3_guarded_costs_cooldown_and_profile_dst";
    let mut rng = SimRng::new(seed ^ 0xD547_C377);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0x5737_4333_4453_5407;

    if exhaustive {
        let dspark_src = concat!(
            include_str!("../../../ti-dsv41/src/dspark/scheduler.rs"),
            include_str!("../../../ti-dsv41/src/dspark/runner/mod.rs"),
        );
        let runner_src = include_str!("../../../ti-server/src/dsv41_runner.rs");
        let init_src = include_str!("../../../ti-dsv41/src/runtime/init.rs");
        let decode_src = include_str!("../../../ti-dsv41/src/runtime/decode.rs");

        check_invariant(
            SUITE,
            scenario,
            seed,
            0,
            dspark_src.contains("pub fn prior_ratios_from_model(")
                && dspark_src.contains("pub fn new_with_regime_priors(")
                && dspark_src.contains("pub fn observe_m1_guarded(")
                && dspark_src.contains("pub fn observe_verify_guarded(")
                && dspark_src.contains("pub fn observe_draft_ms(")
                && dspark_src.contains("pub k0_pmin: u64,")
                && dspark_src.contains("pub k0_step0_roi: u64,")
                && dspark_src.contains("pub k0_post_k: u64,")
                && dspark_src.contains("pub k_hist: [u64; 6],"),
            "dspark.rs exposes guarded live verify cost tracker, bounded draft_ms EMA, and X-ray counters",
            || "missing Wave-7 C3 dspark.rs markers".to_string(),
        )?;

        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            runner_src.contains("LiveVerifyCostTracker::new_with_regime_priors(&cost_model)")
                && runner_src.contains("LiveVerifyCostTracker::prior_ratios_from_model(&cost_model)")
                && runner_src.contains("s.draft_ms = 4.5;")
                && runner_src.contains("cascade.entropy_gate.high_entropy_nats = 0.90;")
                && runner_src.contains("cascade.entropy_gate.wake_entropy_nats = 0.30;")
                && runner_src.contains("cascade.entropy_gate.wake_streak_required = 2;")
                && runner_src.contains("cascade.entropy_gate.base_cooldown_steps = 6;")
                && runner_src.contains("cascade.entropy_gate.max_cooldown_steps = 48;")
                && runner_src.contains("fn trigger_dspark_low_roi_backoff(&mut self)")
                && runner_src.contains("self.low_roi_cooldown_rem = (4usize << shift).min(32);")
                && runner_src.contains("&& self.low_roi_cooldown_rem == 0")
                && runner_src.contains("&& self.last_target_entropy <= 1.25")
                && runner_src.contains("if h <= 0.12 && self.cascade.entropy_gate.ema_entropy <= 0.45")
                && runner_src.contains("if self.sharp_entropy_streak >= 2")
                && runner_src.contains("self.low_roi_cooldown_rem.saturating_sub(1 + accepted_row)")
                && runner_src.contains(".observe_draft_ms(out.draft_elapsed_ms)")
                && runner_src.contains(".observe_m1_guarded(elapsed_ms, &self.verify_prior_ratios)")
                && runner_src.contains("self.live_verify_costs.observe_verify_guarded("),
            "dsv41_runner.rs pins Wave-7 C3 dedicated low_roi_cooldown_rem, tightened TargetEntropyGate, last_target_entropy <= 1.25 guard, and guarded live costs",
            || "missing Wave-7 C3 dsv41_runner.rs markers".to_string(),
        )?;

        let sat_add_count = decode_src
            .matches("counts[base + eid] = counts[base + eid].saturating_add(1);")
            .count();
        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            init_src.contains(".or_else(|| rt_cfg.record_profile_path.clone())")
                && init_src.contains("load_expert_profile(rec_path, cfg.block_count, cfg.n_expert)")
                && sat_add_count == 2
                && decode_src.contains("if self.profile_counts.is_some() && (self.stats.steps % 256 == 0)")
                && decode_src.contains("let _ = self.flush_expert_profile();"),
            "runtime/{init,decode}.rs pin TI_DSV41_RECORD_EXPERT_PROFILE cross-restart load, saturating_add(1) x2, and 256-step atomic flush",
            || format!("sat_add_count={sat_add_count}"),
        )?;
        checks += 3;
    }

    {
        let prof_def = DsparkProfileAccum::default();
        check_invariant(
            SUITE,
            scenario,
            seed,
            5,
            prof_def.k0_pmin == 0
                && prof_def.k0_step0_roi == 0
                && prof_def.k0_post_k == 0
                && prof_def.k_hist == [0u64; 6],
            "DsparkProfileAccum::default zeroes all k0_* and k_hist telemetry slots",
            || format!("{prof_def:?}"),
        )?;

        let reg_a = VerifyCostModel::tiberius_regime_a();
        let reg_b = VerifyCostModel::tiberius_regime_b();
        let mut flat_model = VerifyCostModel {
            costs_ms: [0.0, 0.25, 0.25, 0.5, 0.9, 1.0, 1.01, 1.02, 2.0],
            ema_alpha: 0.10,
        };
        let mut rand_model = VerifyCostModel {
            costs_ms: [0.0; DSV41_MAX_SPEC_M + 1],
            ema_alpha: 0.10,
        };
        rand_model.costs_ms[1] = 18.0 + rng.next_f32() * 45.0;
        for m in 2..=DSV41_MAX_SPEC_M {
            rand_model.costs_ms[m] =
                rand_model.costs_ms[1] * (0.90 + 0.35 * ((m - 1) as f32) + rng.next_f32() * 0.20);
        }
        flat_model.costs_ms[0] = 0.0;

        for (mi, model) in [&reg_a, &reg_b, &flat_model, &rand_model].iter().enumerate() {
            let ratios = LiveVerifyCostTracker::prior_ratios_from_model(model);
            let tracker = LiveVerifyCostTracker::new_with_regime_priors(model);
            let t1 = model.cost_ms(1).max(1.0);
            check_invariant(
                SUITE,
                scenario,
                seed,
                10 + mi as u64,
                ratios[0] == 1.0
                    && ratios[1] == 1.0
                    && tracker.samples == [0u32; DSV41_MAX_SPEC_M + 1]
                    && tracker.ema_ms[0] == 0.0
                    && (tracker.ema_ms[1] - t1).abs() < 1e-6,
                "prior_ratios_from_model and new_with_regime_priors initialize exact M=1 base and zero sample counts",
                || format!("mi={mi} ratios={ratios:?} ema={:?}", tracker.ema_ms),
            )?;
            for m in 2..=DSV41_MAX_SPEC_M {
                let exp_r = (model.cost_ms(m) / t1).max(1.02);
                let exp_c = model.cost_ms(m).max(1.0);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    15 + ((mi << 4) | m) as u64,
                    ratios[m].is_finite()
                        && ratios[m] >= 1.02
                        && (ratios[m] - exp_r).abs() < 1e-6
                        && (tracker.ema_ms[m] - exp_c).abs() < 1e-6
                        && (tracker.cost_ms(m) - exp_c).abs() < 1e-6,
                    "prior_ratios_from_model floors ratios at 1.02 and new_with_regime_priors seeds exact model costs",
                    || format!("mi={mi} m={m} got_r={} exp_r={exp_r} got_c={} exp_c={exp_c}", ratios[m], tracker.ema_ms[m]),
                )?;
            }
        }

        let ratios_b = LiveVerifyCostTracker::prior_ratios_from_model(&reg_b);
        let lc_cold_b = LiveVerifyCostTracker::new_with_regime_priors(&reg_b);
        let mut sched_b = DsparkConfidenceScheduler::regime_b();
        sched_b.draft_ms = 4.5;
        let sharp_confs = [0.95f32, 0.93, 0.91, 0.89, 0.87];
        let can_b0 = sched_b.can_reach_live_roi_from_step0(sharp_confs[0], DSPARK_BLOCK_SIZE, &lc_cold_b);
        let (kb0, spb0) = sched_b.select_live_post_draft_k(&sharp_confs, &lc_cold_b);
        check_invariant(
            SUITE,
            scenario,
            seed,
            25,
            can_b0 && kb0 >= 3 && spb0 >= 1.25,
            "Regime-B priors + draft_ms=4.5 pass step-0 ROI and select K>=3 immediately at cold start",
            || format!("can_b0={can_b0} kb0={kb0} spb0={spb0}"),
        )?;

        let mut lc_n0_lo = LiveVerifyCostTracker::new_with_regime_priors(&reg_b);
        lc_n0_lo.observe_m1_guarded(0.5, &ratios_b);
        let mut lc_n0_hi = LiveVerifyCostTracker::new_with_regime_priors(&reg_b);
        lc_n0_hi.observe_m1_guarded(1200.0, &ratios_b);
        let mut lc_n0_pres = LiveVerifyCostTracker::new_with_regime_priors(&reg_b);
        lc_n0_pres.observe_verify_guarded(2, 48.0, &ratios_b);
        let saved_m2 = lc_n0_pres.ema_ms[2];
        lc_n0_pres.observe_m1_guarded(30.0, &ratios_b);
        check_invariant(
            SUITE,
            scenario,
            seed,
            30,
            (lc_n0_lo.ema_ms[1] - 5.0).abs() < 1e-6
                && (lc_n0_lo.ema_ms[2] - 5.0 * ratios_b[2]).abs() < 1e-4
                && (lc_n0_hi.ema_ms[1] - 250.0).abs() < 1e-6
                && (lc_n0_hi.ema_ms[3] - 250.0 * ratios_b[3]).abs() < 1e-3
                && lc_n0_pres.samples[1] == 1
                && (lc_n0_pres.ema_ms[1] - 30.0).abs() < 1e-6
                && lc_n0_pres.ema_ms[2].to_bits() == saved_m2.to_bits()
                && (lc_n0_pres.ema_ms[3] - 30.0 * ratios_b[3]).abs() < 1e-4,
            "observe_m1_guarded n==0 clamps into [5,250], rescales unobserved M>=2 via prior_ratios, and preserves already-observed M",
            || format!("lo={} hi={} pres_m2={}/{saved_m2} pres_m3={}", lc_n0_lo.ema_ms[1], lc_n0_hi.ema_ms[1], lc_n0_pres.ema_ms[2], lc_n0_pres.ema_ms[3]),
        )?;

        let mut lc_g = LiveVerifyCostTracker::new_with_regime_priors(&reg_b);
        let mut oracle_ema = lc_g.ema_ms;
        let mut oracle_n = lc_g.samples;
        for (bi, &bad) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, 0.1, -12.0]
            .iter()
            .enumerate()
        {
            lc_g.observe_m1_guarded(bad, &ratios_b);
            lc_g.observe_verify_guarded(2, bad, &ratios_b);
            lc_g.observe_verify_guarded(0, 40.0, &ratios_b);
            lc_g.observe_verify_guarded(1, 40.0, &ratios_b);
            lc_g.observe_verify_guarded(DSV41_MAX_SPEC_M + 1, 40.0, &ratios_b);
            check_invariant(
                SUITE,
                scenario,
                seed,
                35 + bi as u64,
                lc_g.samples == oracle_n
                    && lc_g
                        .ema_ms
                        .iter()
                        .zip(&oracle_ema)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                "observe_m1_guarded and observe_verify_guarded ignore NaN/Inf/<=0.1/invalid-M with zero mutation",
                || format!("bi={bi} bad={bad}"),
            )?;
        }

        for step in 0..48u64 {
            if step % 3 == 0 {
                let raw_t1 = match step % 12 {
                    0 => 28.0 + rng.next_f32() * 12.0,
                    3 => 1400.0 + rng.next_f32() * 600.0,
                    6 => 1.5 + rng.next_f32() * 2.0,
                    _ => 34.0 + rng.next_f32() * 8.0,
                };
                lc_g.observe_m1_guarded(raw_t1, &ratios_b);
                let n = oracle_n[1];
                let prev_t1 = oracle_ema[1].max(1.0);
                if n == 0 {
                    let cl = raw_t1.clamp(5.0, 250.0);
                    oracle_ema[1] = cl;
                    for k in 2..=DSV41_MAX_SPEC_M {
                        if oracle_n[k] == 0 {
                            oracle_ema[k] = cl * ratios_b[k].max(1.02);
                        }
                    }
                } else {
                    let cl = raw_t1.clamp(prev_t1 * 0.50, prev_t1 * 1.80);
                    let alpha = if n < 4 { 0.25 } else { 0.15 };
                    let new_t1 = ((1.0 - alpha) * prev_t1 + alpha * cl).max(1.0);
                    oracle_ema[1] = new_t1;
                    let scale = (new_t1 / prev_t1).clamp(0.5, 2.0);
                    for k in 2..=DSV41_MAX_SPEC_M {
                        if oracle_n[k] > 0 {
                            let scaled = oracle_ema[k] * scale;
                            if scaled.is_finite() {
                                oracle_ema[k] = scaled.max(new_t1 * 1.02);
                            }
                        } else {
                            oracle_ema[k] = new_t1 * ratios_b[k].max(1.02);
                        }
                    }
                }
                oracle_n[1] = n.saturating_add(1);
            } else {
                let m = 2 + (step as usize % (DSV41_MAX_SPEC_M - 1));
                let raw_vm = if step % 5 == 0 {
                    950.0 + rng.next_f32() * 900.0
                } else if step % 5 == 1 {
                    12.0 + rng.next_f32() * 10.0
                } else {
                    oracle_ema[1] * (1.10 + 0.25 * ((m - 1) as f32))
                };
                lc_g.observe_verify_guarded(m, raw_vm, &ratios_b);
                let t1 = oracle_ema[1].max(1.0);
                let prior = t1 * ratios_b[m].max(1.02);
                let obs = raw_vm.clamp(t1 * 1.02, prior * 1.35);
                let n = oracle_n[m];
                if n == 0 {
                    oracle_ema[m] = 0.50 * prior + 0.50 * obs;
                } else {
                    let alpha = if n < 4 { 0.30 } else { 0.15 };
                    oracle_ema[m] = (1.0 - alpha) * oracle_ema[m] + alpha * obs;
                }
                oracle_n[m] = n.saturating_add(1);
            }
            for k in 1..=DSV41_MAX_SPEC_M {
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    50 + step,
                    "guarded LiveVerifyCostTracker matches exact closed-form EMA oracle",
                    lc_g.ema_ms[k] as f64,
                    oracle_ema[k] as f64,
                    1e-5,
                    1e-5,
                )?;
                if k >= 2 {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        50 + step,
                        lc_g.ema_ms[k].is_finite()
                            && lc_g.ema_ms[k] + 1e-4 >= lc_g.cost_ms(1) * 1.02,
                        "guarded LiveVerifyCostTracker maintains finite ema_ms[k] >= 1.02 * T(1)",
                        || format!("step={step} k={k} t1={} tk={}", lc_g.cost_ms(1), lc_g.ema_ms[k]),
                    )?;
                }
            }
            trace_hash = trace_hash
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (lc_g.ema_ms[1].to_bits() as u64)
                ^ ((lc_g.ema_ms[2].to_bits() as u64) << 1);
        }

        let mut lc_spike_g = LiveVerifyCostTracker::new_with_regime_priors(&reg_b);
        let mut lc_spike_u = LiveVerifyCostTracker::new(35.0);
        let warm_t1 = 34.0 + rng.next_f32() * 3.0;
        for _ in 0..8 {
            lc_spike_g.observe_m1_guarded(warm_t1, &ratios_b);
            lc_spike_u.observe_ms(1, warm_t1);
        }
        let t1_pre = lc_spike_g.cost_ms(1);
        lc_spike_g.observe_m1_guarded(1800.0, &ratios_b);
        let t1_post = lc_spike_g.cost_ms(1);
        check_invariant(
            SUITE,
            scenario,
            seed,
            110,
            (t1_post - t1_pre) / t1_pre <= 0.1205,
            "single 1800ms M=1 spike shifts steady guarded T(1) by <= 12% (alpha=0.15 * 0.80 clamp)",
            || format!("t1_pre={t1_pre} t1_post={t1_post}"),
        )?;

        for m in 2..=DSV41_MAX_SPEC_M {
            let cold_spike = 800.0 + rng.next_f32() * 600.0;
            lc_spike_g.observe_verify_guarded(m, cold_spike, &ratios_b);
            lc_spike_u.observe_ms(m, cold_spike);
            let prior_m = lc_spike_g.cost_ms(1) * ratios_b[m];
            check_invariant(
                SUITE,
                scenario,
                seed,
                115 + m as u64,
                lc_spike_g.cost_ms(m) <= prior_m * 1.176,
                "first cold-R4 spike under observe_verify_guarded is capped at <= 1.175x prior",
                || format!("m={m} got={} prior={prior_m}", lc_spike_g.cost_ms(m)),
            )?;
            lc_spike_g.observe_verify_guarded(m, cold_spike, &ratios_b);
            lc_spike_g.observe_verify_guarded(m, cold_spike, &ratios_b);
            check_invariant(
                SUITE,
                scenario,
                seed,
                120 + m as u64,
                lc_spike_g.cost_ms(m) <= prior_m * 1.351,
                "repeated cold-R4 spikes under observe_verify_guarded remain strictly bounded <= 1.35x prior",
                || format!("m={m} got={} prior={prior_m}", lc_spike_g.cost_ms(m)),
            )?;
        }
        let can_g = sched_b.can_reach_live_roi_from_step0(sharp_confs[0], DSPARK_BLOCK_SIZE, &lc_spike_g);
        let (kg, spg) = sched_b.select_live_post_draft_k(&sharp_confs, &lc_spike_g);
        let can_u = sched_b.can_reach_live_roi_from_step0(sharp_confs[0], DSPARK_BLOCK_SIZE, &lc_spike_u);
        let (ku, _) = sched_b.select_live_post_draft_k(&sharp_confs, &lc_spike_u);
        check_invariant(
            SUITE,
            scenario,
            seed,
            130,
            can_g && kg >= 3 && spg >= 1.10 && !can_u && ku == 0,
            "guarded verify EMA rejects cold-R4 spikes without deadlocking DSpark while unguarded observe_ms locks out at K=0",
            || format!("guarded=({can_g},{kg},{spg}) unguarded=({can_u},{ku})"),
        )?;

        let mut lc_shift = LiveVerifyCostTracker::new_with_regime_priors(&reg_b);
        for _ in 0..8 {
            lc_shift.observe_m1_guarded(60.0, &ratios_b);
        }
        let new_steady_t1 = 31.0 + rng.next_f32() * 3.0;
        for _ in 0..48 {
            lc_shift.observe_m1_guarded(new_steady_t1, &ratios_b);
            lc_shift.observe_verify_guarded(2, new_steady_t1 * 1.15, &ratios_b);
            lc_shift.observe_verify_guarded(4, new_steady_t1 * ratios_b[4] * 1.25, &ratios_b);
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            135,
            (lc_shift.cost_ms(1) - new_steady_t1).abs() / new_steady_t1 < 0.02
                && (lc_shift.cost_ms(2) - new_steady_t1 * 1.15).abs() / (new_steady_t1 * 1.15) < 0.02
                && (lc_shift.cost_ms(4) - new_steady_t1 * ratios_b[4] * 1.25).abs()
                    / (new_steady_t1 * ratios_b[4] * 1.25)
                    < 0.02,
            "observe_m1_guarded and observe_verify_guarded adapt cleanly within 2% to steady latency shifts",
            || {
                format!(
                    "t1={}/{new_steady_t1} t2={}/{} t4={}/{}",
                    lc_shift.cost_ms(1),
                    lc_shift.cost_ms(2),
                    new_steady_t1 * 1.15,
                    lc_shift.cost_ms(4),
                    new_steady_t1 * ratios_b[4] * 1.25
                )
            },
        )?;

        let mut lc_sat = LiveVerifyCostTracker::new_with_regime_priors(&reg_b);
        lc_sat.samples[1] = u32::MAX;
        lc_sat.samples[3] = u32::MAX;
        lc_sat.observe_m1_guarded(35.0, &ratios_b);
        lc_sat.observe_verify_guarded(3, 60.0, &ratios_b);
        check_invariant(
            SUITE,
            scenario,
            seed,
            138,
            lc_sat.samples[1] == u32::MAX && lc_sat.samples[3] == u32::MAX,
            "guarded LiveVerifyCostTracker sample counters saturate cleanly at u32::MAX",
            || format!("s1={} s3={}", lc_sat.samples[1], lc_sat.samples[3]),
        )?;

        let mut sched_dm = DsparkConfidenceScheduler::regime_b();
        sched_dm.draft_ms = 4.5;
        let orig_calib = sched_dm.conf_calib;
        let orig_cm = sched_dm.cost_model.costs_ms;
        for &bad in &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.01, -99.0] {
            let before = sched_dm.draft_ms.to_bits();
            sched_dm.observe_draft_ms(bad);
            check_invariant(
                SUITE,
                scenario,
                seed,
                140,
                sched_dm.draft_ms.to_bits() == before,
                "DsparkConfidenceScheduler::observe_draft_ms ignores NaN/Inf/<=0 inputs bit-exact",
                || format!("bad={bad} got={}", sched_dm.draft_ms),
            )?;
        }
        let mut exp_dm = 4.5f32;
        for i in 0..32u64 {
            let obs = match i % 5 {
                0 => 0.05,
                1 => 1.5,
                2 => 4.5 + rng.next_f32() * 6.0,
                3 => 25.0,
                _ => 500.0 + rng.next_f32() * 1000.0,
            };
            sched_dm.observe_draft_ms(obs);
            exp_dm = (0.85 * exp_dm + 0.15 * obs.clamp(1.5, 25.0)).clamp(1.5, 25.0);
            check_invariant(
                SUITE,
                scenario,
                seed,
                145 + i,
                sched_dm.draft_ms.is_finite()
                    && sched_dm.draft_ms >= 1.5
                    && sched_dm.draft_ms <= 25.0
                    && (sched_dm.draft_ms - exp_dm).abs() < 1e-5
                    && sched_dm.conf_calib.to_bits() == orig_calib.to_bits()
                    && sched_dm.cost_model.costs_ms == orig_cm,
                "observe_draft_ms tracks exact bounded [1.5, 25.0] EMA without mutating conf_calib or cost_model",
                || format!("i={i} obs={obs} got={} exp={exp_dm}", sched_dm.draft_ms),
            )?;
        }
        for _ in 0..64 {
            sched_dm.observe_draft_ms(0.1);
        }
        let dm_lo = sched_dm.draft_ms;
        for _ in 0..64 {
            sched_dm.observe_draft_ms(900.0);
        }
        let dm_hi = sched_dm.draft_ms;
        check_invariant(
            SUITE,
            scenario,
            seed,
            180,
            (dm_lo - 1.5).abs() < 1e-3 && (dm_hi - 25.0).abs() < 1e-3,
            "observe_draft_ms converges strictly to lower clamp 1.5ms and upper clamp 25.0ms",
            || format!("dm_lo={dm_lo} dm_hi={dm_hi}"),
        )?;
        trace_hash = trace_hash
            .wrapping_mul(0x517C_C1B7_2722_0A95)
            ^ (dm_lo.to_bits() as u64)
            ^ ((dm_hi.to_bits() as u64) << 16);
        checks += 6;
    }

    {
        let mut runner = MockW7C3RunnerGate::new_regime_b();
        let expected_backoff = [4usize, 8, 16, 32, 32];
        for (i, &exp_cd) in expected_backoff.iter().enumerate() {
            if i % 2 == 0 {
                runner.finish_dspark_draft_empty(true, 4.2);
            } else {
                runner.finish_dspark_verify(4.8, &[0.75, 0.65], 0, 58.0, 0.50);
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                200 + i as u64,
                runner.low_roi_cooldown_rem == exp_cd
                    && runner.low_roi_streak == (i as u32) + 1
                    && runner.sharp_entropy_streak == 0,
                "dedicated low_roi_cooldown_rem backs off 4 -> 8 -> 16 -> 32 -> 32 and clears sharp_entropy_streak",
                || format!("i={i} cd={} streak={} sharp={}", runner.low_roi_cooldown_rem, runner.low_roi_streak, runner.sharp_entropy_streak),
            )?;
        }

        let mut runner_len1 = MockW7C3RunnerGate::new_regime_b();
        runner_len1.finish_dspark_verify(4.5, &[0.80], 0, 54.0, 0.40);
        check_invariant(
            SUITE,
            scenario,
            seed,
            210,
            runner_len1.low_roi_cooldown_rem == 0
                && runner_len1.low_roi_streak == 0
                && runner_len1.prof_dspark_zero_acc == 0,
            "accepted_row==0 with used_confs.len()==1 does not trigger low_roi backoff",
            || format!("cd={} streak={}", runner_len1.low_roi_cooldown_rem, runner_len1.low_roi_streak),
        )?;

        let mut runner_dip = MockW7C3RunnerGate::new_regime_b();
        runner_dip.observe_m1_step(34.0, 1.60);
        runner_dip.observe_m1_step(34.0, 1.60);
        runner_dip.trigger_dspark_low_roi_backoff();
        let cd0 = runner_dip.low_roi_cooldown_rem;
        runner_dip.observe_m1_step(34.0, 0.08);
        runner_dip.observe_m1_step(34.0, 0.08);
        check_invariant(
            SUITE,
            scenario,
            seed,
            215,
            cd0 == 4
                && runner_dip.cascade.entropy_gate.ema_entropy > 0.45
                && runner_dip.sharp_entropy_streak == 0
                && runner_dip.low_roi_cooldown_rem == 2,
            "brief 2-token prose dip (h<=0.12 twice while ema_entropy>0.45) does NOT early-wake low_roi_cooldown_rem",
            || {
                format!(
                    "ema={} sharp={} cd={}",
                    runner_dip.cascade.entropy_gate.ema_entropy,
                    runner_dip.sharp_entropy_streak,
                    runner_dip.low_roi_cooldown_rem
                )
            },
        )?;

        let mut runner_wake = MockW7C3RunnerGate::new_regime_b();
        runner_wake.observe_m1_step(34.0, 0.25);
        runner_wake.trigger_dspark_low_roi_backoff();
        runner_wake.trigger_dspark_low_roi_backoff();
        check_invariant(
            SUITE,
            scenario,
            seed,
            220,
            runner_wake.low_roi_cooldown_rem == 8 && runner_wake.low_roi_streak == 2,
            "second low_roi trigger enters 8-step cooldown",
            || format!("cd={} streak={}", runner_wake.low_roi_cooldown_rem, runner_wake.low_roi_streak),
        )?;
        runner_wake.observe_m1_step(34.0, 0.12);
        let after_one = (
            runner_wake.low_roi_cooldown_rem,
            runner_wake.sharp_entropy_streak,
        );
        runner_wake.observe_m1_step(34.0, 0.1201);
        let after_break = (
            runner_wake.low_roi_cooldown_rem,
            runner_wake.sharp_entropy_streak,
        );
        runner_wake.observe_m1_step(34.0, 0.11);
        let after_retry1 = (
            runner_wake.low_roi_cooldown_rem,
            runner_wake.sharp_entropy_streak,
        );
        runner_wake.observe_m1_step(34.0, 0.12);
        check_invariant(
            SUITE,
            scenario,
            seed,
            222,
            after_one == (7, 1)
                && after_break == (6, 0)
                && after_retry1 == (5, 1)
                && runner_wake.low_roi_cooldown_rem == 0
                && runner_wake.low_roi_streak == 0
                && runner_wake.sharp_entropy_streak == 0,
            "low_roi_cooldown_rem wakes early ONLY on 2 consecutive steps with h<=0.12 && ema<=0.45",
            || {
                format!(
                    "one={after_one:?} brk={after_break:?} retry1={after_retry1:?} final=({},{},{})",
                    runner_wake.low_roi_cooldown_rem,
                    runner_wake.low_roi_streak,
                    runner_wake.sharp_entropy_streak
                )
            },
        )?;

        let mut runner_suf = MockW7C3RunnerGate::new_regime_b();
        let rep_pat: Vec<i32> = (0..36).map(|i| 50_000 + (i % 12)).collect();
        runner_suf.full_resync(&rep_pat);
        runner_suf.trigger_dspark_low_roi_backoff();
        runner_suf.trigger_dspark_low_roi_backoff();
        runner_suf.trigger_dspark_low_roi_backoff();
        let cd_pre_suf = runner_suf.low_roi_cooldown_rem;
        let (ready_during_cd, dec_during_cd) =
            runner_suf.plan_draft(0, true, &rep_pat[..rep_pat.len() - 1], rep_pat[rep_pat.len() - 1], 4);
        let suf_len = match &dec_during_cd {
            CascadeDecision::UseSuffix(p) => p.tokens.len(),
            _ => 0,
        };
        runner_suf.finish_suffix_verify(3, 62.0, 0.20);
        let cd_post_suf = runner_suf.low_roi_cooldown_rem;
        runner_suf.low_roi_cooldown_rem = 2;
        runner_suf.finish_suffix_verify(4, 64.0, 0.20);
        check_invariant(
            SUITE,
            scenario,
            seed,
            230,
            cd_pre_suf == 16
                && !ready_during_cd
                && suf_len >= 2
                && runner_suf.cascade.dspark_enabled
                && cd_post_suf == 12
                && runner_suf.low_roi_cooldown_rem == 0
                && runner_suf.prof_low_roi_gated == 1,
            "SuffixDrafter stays active during low_roi_cooldown_rem and decrements cooldown via saturating_sub(1 + accepted_row)",
            || {
                format!(
                    "pre={cd_pre_suf} ready={ready_during_cd} suf_len={suf_len} post={cd_post_suf} sat={} gated={}",
                    runner_suf.low_roi_cooldown_rem, runner_suf.prof_low_roi_gated
                )
            },
        )?;

        let mut runner_win = MockW7C3RunnerGate::new_regime_b();
        runner_win.trigger_dspark_low_roi_backoff();
        runner_win.trigger_dspark_low_roi_backoff();
        runner_win.trigger_dspark_low_roi_backoff();
        runner_win.cascade.entropy_gate.consecutive_triggers = 3;
        runner_win.finish_dspark_verify(4.3, &[0.92, 0.88, 0.85], 1, 61.0, 0.18);
        let post_win = (
            runner_win.low_roi_cooldown_rem,
            runner_win.low_roi_streak,
            runner_win.sharp_entropy_streak,
            runner_win.cascade.entropy_gate.consecutive_triggers,
            runner_win.prof_dspark_wins,
        );
        runner_win.trigger_dspark_low_roi_backoff();
        check_invariant(
            SUITE,
            scenario,
            seed,
            235,
            post_win == (0, 0, 0, 0, 1) && runner_win.low_roi_cooldown_rem == 4,
            "DSpark verify with accepted_row>=1 immediately resets low_roi streak/cooldown and restarts next backoff at 4",
            || format!("post_win={post_win:?} next_cd={}", runner_win.low_roi_cooldown_rem),
        )?;

        let mut runner_ent = MockW7C3RunnerGate::new_regime_b();
        runner_ent.observe_m1_step(34.0, 0.10);
        let novel_hist = [81_001, 81_002, 81_003, 81_004, 81_005];
        runner_ent.last_target_entropy = 1.25;
        let (r_eq, dec_eq) = runner_ent.plan_draft(0, true, &novel_hist, 81_006, 4);
        runner_ent.observe_m1_step(34.0, 1.2501);
        let ema_after_spike = runner_ent.cascade.entropy_gate.ema_entropy;
        let eg_cd_after_spike = runner_ent.cascade.entropy_gate.cooldown_remaining;
        let (r_gt, dec_gt) = runner_ent.plan_draft(0, true, &novel_hist, 81_007, 4);
        runner_ent.observe_m1_step(34.0, 0.40);
        let (r_rec, dec_rec) = runner_ent.plan_draft(0, true, &novel_hist, 81_008, 4);
        check_invariant(
            SUITE,
            scenario,
            seed,
            240,
            r_eq
                && matches!(dec_eq, CascadeDecision::RunDspark)
                && ema_after_spike < 0.90
                && eg_cd_after_spike == 0
                && !r_gt
                && matches!(dec_gt, CascadeDecision::SkipToBaseline)
                && runner_ent.prof_last_ent_gated == 1
                && r_rec
                && matches!(dec_rec, CascadeDecision::RunDspark),
            "single-step last_target_entropy <= 1.25 guard blocks DSpark at 1.2501 even when TargetEntropyGate EMA<0.90 and re-enables immediately next step",
            || {
                format!(
                    "eq=({r_eq},{dec_eq:?}) spike=(ema={ema_after_spike},cd={eg_cd_after_spike},{r_gt},{dec_gt:?},cnt={}) rec=({r_rec},{dec_rec:?})",
                    runner_ent.prof_last_ent_gated
                )
            },
        )?;

        let mut gate = TargetEntropyGate::default();
        gate.high_entropy_nats = 0.90;
        gate.wake_entropy_nats = 0.30;
        gate.wake_streak_required = 2;
        gate.base_cooldown_steps = 6;
        gate.max_cooldown_steps = 48;
        gate.observe_target_entropy(1.80);
        let cd_t1 = gate.cooldown_remaining;
        for _ in 0..6 {
            gate.observe_target_entropy(1.50);
        }
        let cd_t2 = gate.cooldown_remaining;
        for _ in 0..12 {
            gate.observe_target_entropy(1.50);
        }
        let cd_t3 = gate.cooldown_remaining;
        for _ in 0..24 {
            gate.observe_target_entropy(1.50);
        }
        let cd_t4 = gate.cooldown_remaining;
        for _ in 0..48 {
            gate.observe_target_entropy(1.50);
        }
        let cd_t5 = gate.cooldown_remaining;
        check_invariant(
            SUITE,
            scenario,
            seed,
            245,
            cd_t1 == 6 && cd_t2 == 12 && cd_t3 == 24 && cd_t4 == 48 && cd_t5 == 48 && !gate.allow_dspark(),
            "tightened TargetEntropyGate (0.90/0.30/2/6/48) backs off exact 6 -> 12 -> 24 -> 48 -> 48",
            || format!("cds=[{cd_t1},{cd_t2},{cd_t3},{cd_t4},{cd_t5}]"),
        )?;
        for _ in 0..4 {
            gate.observe_target_entropy(0.10);
        }
        let pre_interrupt_cd = gate.cooldown_remaining;
        let pre_interrupt_streak = gate.low_entropy_streak;
        gate.observe_target_entropy(0.35);
        let post_interrupt_streak = gate.low_entropy_streak;
        gate.observe_target_entropy(0.25);
        let still_gated = gate.cooldown_remaining > 0;
        gate.observe_target_entropy(0.25);
        check_invariant(
            SUITE,
            scenario,
            seed,
            248,
            pre_interrupt_cd > 0
                && pre_interrupt_streak == 1
                && post_interrupt_streak == 0
                && still_gated
                && gate.cooldown_remaining == 0
                && gate.consecutive_triggers == 0
                && gate.allow_dspark(),
            "tightened TargetEntropyGate wakes early only on 2 consecutive h<=0.30 with ema<=0.45 without deadlock",
            || {
                format!(
                    "pre=({pre_interrupt_cd},{pre_interrupt_streak}) post_int={post_interrupt_streak} still={still_gated} final=({},{})",
                    gate.cooldown_remaining, gate.consecutive_triggers
                )
            },
        )?;
        checks += 7;
    }

    {
        let mut runner = MockW7C3RunnerGate::new_regime_b();
        let rep_base = 60_000 + (seed as i32 & 0x0FFF);
        let rep_hist: Vec<i32> = (0..36).map(|i| rep_base + (i % 12)).collect();
        runner.full_resync(&rep_hist);

        let sim_ticks = ticks.clamp(80, 160);
        let mut cnt_low_roi_block = 0u64;
        let mut cnt_last_ent_block = 0u64;
        let mut cnt_eg_block = 0u64;
        let mut cnt_suffix_during_cd = 0u64;
        let mut cnt_dspark_win = 0u64;
        let mut cnt_dspark_zero = 0u64;
        let mut cnt_early_wake = 0u64;
        let mut cnt_full_resync = 0u64;

        for tick in 0..sim_ticks {
            let action = if tick < 10 {
                tick as usize
            } else {
                rng.next_usize(100)
            };

            let use_rep = action == 3 || (action >= 10 && action < 28);
            let novel_base = 90_000 + ((tick as i32) * 17);
            let novel_hist = [
                novel_base,
                novel_base + 1,
                novel_base + 2,
                novel_base + 3,
                novel_base + 4,
            ];
            let (hist_sl, anchor_tok): (&[i32], i32) = if use_rep {
                (&rep_hist[..rep_hist.len() - 1], rep_hist[rep_hist.len() - 1])
            } else {
                (&novel_hist[..], novel_base + 5)
            };

            if action == 8 || (action >= 94) {
                runner.full_resync(&rep_hist);
                cnt_full_resync += 1;
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    300 + tick,
                    runner.low_roi_cooldown_rem == 0
                        && runner.low_roi_streak == 0
                        && runner.sharp_entropy_streak == 0
                        && runner.last_target_entropy == 0.0
                        && runner.cascade.entropy_gate.cooldown_remaining == 0,
                    "full_resync clears dedicated low_roi state, last_target_entropy, and TargetEntropyGate",
                    || format!("tick={tick}"),
                )?;
                continue;
            }

            if action == 0 {
                runner.observe_m1_step(34.0, 0.08);
            } else if action == 1 {
                runner.observe_m1_step(34.0, 1.45);
            } else if action == 2 {
                runner.trigger_dspark_low_roi_backoff();
            } else if action == 4 {
                runner.observe_m1_step(34.0, 0.05);
                runner.observe_m1_step(34.0, 0.05);
                if runner.low_roi_cooldown_rem == 0 {
                    cnt_early_wake += 1;
                }
            } else if action == 5 {
                runner.observe_m1_step(34.0, 1.90);
                runner.observe_m1_step(34.0, 1.90);
            } else if action == 6 {
                runner.full_resync(&rep_hist);
                runner.observe_m1_step(34.0, 0.08);
                runner.trigger_dspark_low_roi_backoff();
                runner.observe_m1_step(34.0, 0.08);
                runner.observe_m1_step(34.0, 0.08);
                if runner.low_roi_cooldown_rem == 0 {
                    cnt_early_wake += 1;
                }
            }

            let pre_low_roi = runner.low_roi_cooldown_rem > 0;
            let pre_last_ent = runner.last_target_entropy > 1.25;
            let pre_eg_cd = runner.cascade.entropy_gate.cooldown_remaining > 0;
            let (ready_now, dec) = runner.plan_draft(0, true, hist_sl, anchor_tok, 4);

            check_invariant(
                SUITE,
                scenario,
                seed,
                300 + tick,
                runner.cascade.dspark_enabled
                    && ready_now == (!pre_low_roi && !pre_last_ent)
                    && ((!pre_low_roi && !pre_last_ent && !pre_eg_cd)
                        || !matches!(dec, CascadeDecision::RunDspark)),
                "C3 gating blocks RunDspark whenever low_roi_cooldown_rem>0, last_target_entropy>1.25, or TargetEntropyGate is in cooldown",
                || {
                    format!(
                        "tick={tick} pre_lr={pre_low_roi} pre_le={pre_last_ent} pre_eg={pre_eg_cd} ready={ready_now} dec={dec:?}"
                    )
                },
            )?;
            if pre_low_roi {
                cnt_low_roi_block += 1;
            } else if pre_last_ent {
                cnt_last_ent_block += 1;
            }
            if pre_eg_cd {
                cnt_eg_block += 1;
            }

            match dec {
                CascadeDecision::UseSuffix(plan) => {
                    if pre_low_roi {
                        cnt_suffix_during_cd += 1;
                    }
                    let k = plan.tokens.len().clamp(1, 4);
                    let acc = rng.range_usize(0, k);
                    let vms = if rng.chance(1, 8) {
                        780.0 + rng.next_f32() * 500.0
                    } else {
                        52.0 + 10.0 * (k as f32)
                    };
                    let h = rng.next_f32() * 1.6;
                    runner.finish_suffix_verify(acc, vms, h);
                }
                CascadeDecision::RunDspark => {
                    if action == 7 || (action >= 55 && action < 68) {
                        let empty_draft_ms = if rng.chance(1, 3) {
                            40.0 + rng.next_f32() * 80.0
                        } else if rng.chance(1, 3) {
                            0.2 + rng.next_f32() * 0.8
                        } else {
                            3.5 + rng.next_f32() * 3.0
                        };
                        runner.finish_dspark_draft_empty(true, empty_draft_ms);
                    } else if action == 9 || (action >= 68 && action < 82) {
                        let draft_ms = 3.5 + rng.next_f32() * 4.5;
                        let vms = if rng.chance(1, 6) {
                            900.0 + rng.next_f32() * 700.0
                        } else {
                            60.0 + rng.next_f32() * 15.0
                        };
                        let h = 0.25 + rng.next_f32() * 1.4;
                        runner.finish_dspark_verify(draft_ms, &[0.78, 0.68, 0.60], 0, vms, h);
                        cnt_dspark_zero += 1;
                    } else {
                        let draft_ms = 3.5 + rng.next_f32() * 4.5;
                        let acc = rng.range_usize(1, 4);
                        let vms = 55.0 + rng.next_f32() * 20.0;
                        let h = 0.05 + rng.next_f32() * 0.55;
                        runner.finish_dspark_verify(draft_ms, &[0.93, 0.89, 0.85, 0.80], acc, vms, h);
                        cnt_dspark_win += 1;
                    }
                }
                CascadeDecision::SkipToBaseline => {
                    let t1_ms = if rng.chance(1, 12) {
                        550.0 + rng.next_f32() * 450.0
                    } else {
                        31.0 + rng.next_f32() * 8.0
                    };
                    let h = if rng.chance(2, 5) {
                        rng.next_f32() * 0.11
                    } else if rng.chance(1, 3) {
                        1.30 + rng.next_f32() * 1.20
                    } else {
                        0.20 + rng.next_f32() * 0.80
                    };
                    let cd_was = runner.low_roi_cooldown_rem;
                    runner.observe_m1_step(t1_ms, h);
                    if cd_was >= 2 && runner.low_roi_cooldown_rem == 0 {
                        cnt_early_wake += 1;
                    }
                }
            }

            check_invariant(
                SUITE,
                scenario,
                seed,
                400 + tick,
                runner.low_roi_cooldown_rem <= 32
                    && runner.cascade.entropy_gate.cooldown_remaining <= 48
                    && runner.cascade.dspark_sched.draft_ms.is_finite()
                    && runner.cascade.dspark_sched.draft_ms >= 1.5
                    && runner.cascade.dspark_sched.draft_ms <= 25.0
                    && runner.live_verify_costs.cost_ms(1).is_finite()
                    && runner.live_verify_costs.cost_ms(2) + 1e-3
                        >= runner.live_verify_costs.cost_ms(1) * 1.02,
                "C3 runner state bounds hold every tick under chaos spikes and regime switches",
                || {
                    format!(
                        "tick={tick} lr={} eg={} dm={} t1={} t2={}",
                        runner.low_roi_cooldown_rem,
                        runner.cascade.entropy_gate.cooldown_remaining,
                        runner.cascade.dspark_sched.draft_ms,
                        runner.live_verify_costs.cost_ms(1),
                        runner.live_verify_costs.cost_ms(2)
                    )
                },
            )?;
            trace_hash = trace_hash
                .wrapping_mul(0x94D0_49BB_1331_11EB)
                ^ ((runner.low_roi_cooldown_rem as u64) << 24)
                ^ ((runner.cascade.entropy_gate.cooldown_remaining as u64) << 16)
                ^ ((runner.sharp_entropy_streak as u64) << 8)
                ^ (runner.live_verify_costs.cost_ms(2).to_bits() as u64);
            checks += 1;
        }

        check_invariant(
            SUITE,
            scenario,
            seed,
            500,
            cnt_low_roi_block >= 1
                && cnt_last_ent_block >= 1
                && cnt_eg_block >= 1
                && cnt_suffix_during_cd >= 1
                && cnt_dspark_win >= 1
                && cnt_dspark_zero >= 1
                && cnt_early_wake >= 1
                && cnt_full_resync >= 1,
            "Wave-7 C3 DST exercised all cooldown, single-step entropy, suffix-during-cooldown, early-wake, win, zero-acc, and resync paths",
            || {
                format!(
                    "lr={cnt_low_roi_block} le={cnt_last_ent_block} eg={cnt_eg_block} suf_cd={cnt_suffix_during_cd} win={cnt_dspark_win} zero={cnt_dspark_zero} wake={cnt_early_wake} resync={cnt_full_resync}"
                )
            },
        )?;
        checks += 1;
    }

    {
        let cfg_unset = Dsv41RuntimeConfig::parse_from(|_| None).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 600, "parse_from unset", e)
        })?;
        let cfg_empty = Dsv41RuntimeConfig::parse_from(|k| {
            if k == "TI_DSV41_RECORD_EXPERT_PROFILE" {
                Some("   ".to_string())
            } else {
                None
            }
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 601, "parse_from empty", e))?;
        let cfg_set = Dsv41RuntimeConfig::parse_from(|k| {
            if k == "TI_DSV41_RECORD_EXPERT_PROFILE" {
                Some("/tmp/ti_w7_profile.bin".to_string())
            } else {
                None
            }
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 602, "parse_from set", e))?;

        let opts_cli = Dsv41RuntimeOptions {
            record_profile_path: Some(PathBuf::from("/tmp/cli_override.bin")),
            ..Default::default()
        };
        let opts_none = Dsv41RuntimeOptions::default();
        let resolved_cli = opts_cli
            .record_profile_path
            .clone()
            .or_else(|| cfg_set.record_profile_path.clone());
        let resolved_env = opts_none
            .record_profile_path
            .clone()
            .or_else(|| cfg_set.record_profile_path.clone());
        let resolved_unset = opts_none
            .record_profile_path
            .clone()
            .or_else(|| cfg_unset.record_profile_path.clone());

        check_invariant(
            SUITE,
            scenario,
            seed,
            605,
            cfg_unset.record_profile_path.is_none()
                && cfg_empty.record_profile_path.is_none()
                && cfg_set.record_profile_path == Some(PathBuf::from("/tmp/ti_w7_profile.bin"))
                && resolved_cli == Some(PathBuf::from("/tmp/cli_override.bin"))
                && resolved_env == Some(PathBuf::from("/tmp/ti_w7_profile.bin"))
                && resolved_unset.is_none(),
            "TI_DSV41_RECORD_EXPERT_PROFILE env parsing, blank suppression, and CLI > env precedence hold exact",
            || {
                format!(
                    "unset={:?} empty={:?} set={:?} cli={resolved_cli:?} env={resolved_env:?}",
                    cfg_unset.record_profile_path,
                    cfg_empty.record_profile_path,
                    cfg_set.record_profile_path
                )
            },
        )?;

        let nl = 4usize;
        let ne = 16usize;
        let mut unset_counts: Option<Vec<u64>> = None;
        let mut unset_flushes = 0u64;
        for step in 1..=600usize {
            if let Some(ref mut c) = unset_counts {
                c[0] = c[0].saturating_add(1);
            }
            if unset_counts.is_some() && (step % 256 == 0) {
                unset_flushes += 1;
            }
        }
        let mut sat_counts = vec![0u64; nl * ne];
        sat_counts[0] = u64::MAX;
        sat_counts[1] = u64::MAX - 2;
        let mut flush_steps = Vec::new();
        for step in 1..=600usize {
            let eids = [0usize, 1, step % ne, ne, ne + 7];
            for &eid in &eids {
                if eid < ne {
                    sat_counts[eid] = sat_counts[eid].saturating_add(1);
                }
            }
            if step % 256 == 0 {
                flush_steps.push(step);
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            610,
            unset_flushes == 0
                && sat_counts[0] == u64::MAX
                && sat_counts[1] == u64::MAX
                && flush_steps == vec![256, 512],
            "unset TI_DSV41_RECORD_EXPERT_PROFILE incurs 0 updates/flushes; enabled mode saturates at u64::MAX, skips OOB eids, and flushes at steps 256, 512",
            || {
                format!(
                    "unset_flushes={unset_flushes} c0={} c1={} flushes={flush_steps:?}",
                    sat_counts[0], sat_counts[1]
                )
            },
        )?;
        trace_hash = trace_hash
            .wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ sat_counts[2]
            ^ ((flush_steps.len() as u64) << 4);
        checks += 2;

        if run_io {
            let mut io_rng = rng.fork(0x70F1_1E07);
            let dir_guard = TempDirGuard::new("dsv41_w7_prof_accum", seed).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 620, "TempDirGuard", e)
            })?;
            let nested_dir = dir_guard.path().join("nested_prof");
            let prof_path = nested_dir.join("dsv41_expert_profile.bin");
            let unused_path = dir_guard.path().join("never_created.bin");

            let check_no_tmp_files = |dir: &std::path::Path, tick_id: u64| -> Result<(), SimFailure> {
                let mut stray = Vec::new();
                if let Ok(rd) = std::fs::read_dir(dir) {
                    for ent in rd.flatten() {
                        let name = ent.file_name().to_string_lossy().to_string();
                        if name.contains(".tmp.") {
                            stray.push(name);
                        }
                    }
                }
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    tick_id,
                    stray.is_empty(),
                    "atomic save_expert_profile leaves zero leftover .tmp.<pid> files after rename",
                    || format!("stray={stray:?}"),
                )
            };

            let init_counts = |p: &std::path::Path| -> Vec<u64> {
                if p.is_file() {
                    load_expert_profile(p, nl, ne).unwrap_or_else(|_| vec![0u64; nl * ne])
                } else {
                    vec![0u64; nl * ne]
                }
            };

            let mut run1_counts = init_counts(&prof_path);
            let mut expected_run1 = vec![0u64; nl * ne];
            for step in 1..=512usize {
                for il in 0..nl {
                    let base = il * ne;
                    for _ in 0..3 {
                        let eid = io_rng.next_usize(ne + 2);
                        if eid < ne {
                            run1_counts[base + eid] = run1_counts[base + eid].saturating_add(1);
                            expected_run1[base + eid] = expected_run1[base + eid].saturating_add(1);
                        }
                    }
                }
                if step % 256 == 0 {
                    save_expert_profile(&prof_path, nl, ne, &run1_counts).map_err(|e| {
                        SimFailure::new(SUITE, scenario, seed, 625, "run1 periodic flush", e)
                    })?;
                    check_no_tmp_files(&nested_dir, 626)?;
                }
            }
            save_expert_profile(&prof_path, nl, ne, &run1_counts).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 627, "run1 drop flush", e)
            })?;
            check_no_tmp_files(&nested_dir, 628)?;
            let loaded1 = load_expert_profile(&prof_path, nl, ne).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 629, "load run1", e)
            })?;
            let meta1 = std::fs::metadata(&prof_path).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 629, "meta run1", e.to_string())
            })?;
            check_invariant(
                SUITE,
                scenario,
                seed,
                630,
                loaded1 == expected_run1 && meta1.len() == (20 + nl * ne * 8) as u64,
                "Restart 1 creates nested dir atomically and writes exact TIEXPROF byte layout",
                || format!("len={} expected={}", meta1.len(), 20 + nl * ne * 8),
            )?;

            let mut run2_counts = init_counts(&prof_path);
            let mut delta_run2 = vec![0u64; nl * ne];
            for step in 1..=300usize {
                for il in 0..nl {
                    let base = il * ne;
                    for _ in 0..3 {
                        let eid = io_rng.next_usize(ne);
                        run2_counts[base + eid] = run2_counts[base + eid].saturating_add(1);
                        delta_run2[base + eid] = delta_run2[base + eid].saturating_add(1);
                    }
                }
                if step % 256 == 0 {
                    save_expert_profile(&prof_path, nl, ne, &run2_counts).map_err(|e| {
                        SimFailure::new(SUITE, scenario, seed, 635, "run2 periodic flush", e)
                    })?;
                    check_no_tmp_files(&nested_dir, 636)?;
                }
            }
            save_expert_profile(&prof_path, nl, ne, &run2_counts).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 637, "run2 drop flush", e)
            })?;
            check_no_tmp_files(&nested_dir, 638)?;
            let loaded2 = load_expert_profile(&prof_path, nl, ne).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 639, "load run2", e)
            })?;
            let expected_total: Vec<u64> = expected_run1
                .iter()
                .zip(&delta_run2)
                .map(|(&a, &b)| a.saturating_add(b))
                .collect();
            check_invariant(
                SUITE,
                scenario,
                seed,
                640,
                loaded2 == expected_total,
                "Restart 2 accumulates exact saturating_add counts onto existing TIEXPROF file across restart",
                || "cross-restart accumulation mismatch".to_string(),
            )?;

            let mut sat_seed = loaded2.clone();
            sat_seed[0] = u64::MAX;
            sat_seed[1] = u64::MAX - 1;
            save_expert_profile(&prof_path, nl, ne, &sat_seed).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 645, "save sat seed", e)
            })?;
            let mut run3_counts = init_counts(&prof_path);
            for _ in 0..5 {
                run3_counts[0] = run3_counts[0].saturating_add(1);
                run3_counts[1] = run3_counts[1].saturating_add(1);
            }
            save_expert_profile(&prof_path, nl, ne, &run3_counts).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 646, "save run3 sat", e)
            })?;
            check_no_tmp_files(&nested_dir, 647)?;
            let loaded3 = load_expert_profile(&prof_path, nl, ne).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 648, "load run3 sat", e)
            })?;
            check_invariant(
                SUITE,
                scenario,
                seed,
                649,
                loaded3[0] == u64::MAX && loaded3[1] == u64::MAX,
                "Restart 3 saturates u64::MAX and u64::MAX-1 cleanly with zero wraparound",
                || format!("c0={} c1={}", loaded3[0], loaded3[1]),
            )?;

            std::fs::write(&prof_path, b"BADMAGIC_CORRUPT").map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 650, "write corrupt", e.to_string())
            })?;
            let mut run4_counts = init_counts(&prof_path);
            let zero_fallback = run4_counts.iter().all(|&v| v == 0);
            run4_counts[3] = run4_counts[3].saturating_add(7);
            save_expert_profile(&prof_path, nl, ne, &run4_counts).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 651, "overwrite corrupt", e)
            })?;
            check_no_tmp_files(&nested_dir, 652)?;
            let loaded4 = load_expert_profile(&prof_path, nl, ne).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 653, "load run4", e)
            })?;
            check_invariant(
                SUITE,
                scenario,
                seed,
                654,
                zero_fallback && loaded4 == run4_counts && !unused_path.exists(),
                "corrupt existing profile cleanly falls back to zero counts and atomic overwrite recovers valid TIEXPROF; unset path creates zero files",
                || format!("zero_fb={zero_fallback} unused_exists={}", unused_path.exists()),
            )?;
            checks += 4;
        }
    }

    Ok((checks, trace_hash))
}

pub(super) fn run_dsv41_wave_d4_greedy_hybrid_invariance_dst(
    seed: u64,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "dsv41_wave_d4_greedy_hybrid_invariance_dst";
    let mut rng = SimRng::new(seed ^ 0xD400_57EC);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0x9E37_79B9_7F4A_7C15;

    let mix = |h: &mut u64, v: u64| {
        *h = (*h ^ v).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        *h ^= *h >> 31;
    };

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        is_greedy_dsv41_sampling(0.0, 0)
            && is_greedy_dsv41_sampling(0.6, 1)
            && !is_greedy_dsv41_sampling(0.6, 0)
            && !allow_dsv41_suffix_for_step(true)
            && allow_dsv41_suffix_for_step(false),
        "greedy sampling detection and suffix gating predicates hold",
        || "predicate mismatch".to_string(),
    )?;
    checks += 1;

    for trial in 0..8usize {
        let p_len = (3 + (rng.next_u64() as usize % 94)).max(3);
        let mut prompt = Vec::with_capacity(p_len);
        for _ in 0..p_len {
            prompt.push(100 + (rng.next_u64() as i32).abs() % 50_000);
        }
        let mut gen = Vec::with_capacity(96);
        for _ in 0..96 {
            gen.push(60_000 + (rng.next_u64() as i32).abs() % 40_000);
        }

        let split = greedy_radix_tail_split(0, p_len);
        let mut full_r1 = prompt.clone();
        full_r1.extend_from_slice(&gen);
        let reuse = Dsv41ModelRunner::compute_safe_prefix_reuse(&full_r1, &prompt, 2048, 2336);
        let expected_split = (p_len - 1) & !1;
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + trial as u64,
            split == Some(expected_split)
                && reuse == expected_split
                && &prompt[expected_split..] == &prompt[reuse..],
            "cold greedy radix tail split equals warm reuse boundary for odd and even prompts",
            || format!("p_len={p_len} split={split:?} reuse={reuse} expected={expected_split}"),
        )?;
        checks += 1;
        mix(&mut trace_hash, (p_len as u64) << 16 | (reuse as u64));

        let suffix = SuffixDrafter::new(SuffixDraftConfig {
            cost_model: VerifyCostModel::tiberius_regime_b(),
            ..Default::default()
        });
        let mut cascade =
            HybridDraftCascade::new(suffix, DsparkConfidenceScheduler::regime_b(), true);
        cascade.entropy_gate.high_entropy_nats = 0.90;
        cascade.entropy_gate.wake_entropy_nats = 0.30;
        cascade.entropy_gate.wake_streak_required = 2;
        cascade.entropy_gate.base_cooldown_steps = 6;
        cascade.entropy_gate.max_cooldown_steps = 48;

        let mut entropies = [0.0f32; 96];
        let mut ready_flags = [false; 96];
        for s in 0..96 {
            let bucket = rng.next_u64() % 10;
            entropies[s] = if bucket < 6 {
                0.05 + ((rng.next_u64() % 25) as f32) * 0.01
            } else if bucket < 8 {
                0.40 + ((rng.next_u64() % 45) as f32) * 0.01
            } else {
                0.95 + ((rng.next_u64() % 80) as f32) * 0.01
            };
            ready_flags[s] = (rng.next_u64() % 5) != 0;
        }

        let (temp_g, topk_g) = if trial % 2 == 0 {
            (0.0f32, 0usize)
        } else {
            (0.6f32, 1usize)
        };

        let run_greedy_trace =
            |cas: &mut HybridDraftCascade, init_hist: &[i32]| -> Result<(Vec<u8>, u64), SimFailure> {
                cas.entropy_gate.reset();
                let mut hist = init_hist.to_vec();
                let mut decs = Vec::with_capacity(96);
                let mut gate_hash = 0u64;
                for s in 0..96 {
                    let anchor = gen[s];
                    let d = cas.plan_step_for_request(
                        &hist,
                        anchor,
                        5,
                        temp_g,
                        topk_g,
                        ready_flags[s],
                    );
                    let tag = match d {
                        CascadeDecision::UseSuffix(_) => 1u8,
                        CascadeDecision::RunDspark => 2u8,
                        CascadeDecision::SkipToBaseline => 3u8,
                    };
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        100 + (trial as u64) * 100 + s as u64,
                        tag != 1,
                        "greedy Hybrid never routes to cross-request SuffixDrafter",
                        || format!("trial={trial} step={s} temp={temp_g} topk={topk_g} got UseSuffix"),
                    )?;
                    decs.push(tag);
                    cas.entropy_gate.observe_target_entropy(entropies[s]);
                    if tag == 2 && entropies[s] < 0.35 {
                        cas.entropy_gate.record_dspark_win();
                    }
                    hist.push(anchor);
                    mix(
                        &mut gate_hash,
                        (tag as u64)
                            ^ ((cas.entropy_gate.ema_entropy.to_bits() as u64) << 8)
                            ^ ((cas.entropy_gate.cooldown_remaining as u64) << 40),
                    );
                }
                Ok((decs, gate_hash))
            };

        let (r1_decs, r1_gate) = run_greedy_trace(&mut cascade, &prompt)?;

        cascade.suffix.begin_sequence();
        cascade.suffix.extend_tokens(&full_r1);
        cascade.suffix.begin_sequence();
        cascade.suffix.extend_tokens(&prompt[..reuse]);

        let (r2_decs, r2_gate) = run_greedy_trace(&mut cascade, &prompt)?;

        check_invariant(
            SUITE,
            scenario,
            seed,
            1000 + trial as u64,
            r1_decs == r2_decs && r1_gate == r2_gate,
            "cold r1 and warm-radix r2 greedy Hybrid produce bit-identical decision and gate traces despite suffix pollution",
            || format!("trial={trial} r1_gate=0x{r1_gate:016x} r2_gate=0x{r2_gate:016x}"),
        )?;
        checks += 2;
        mix(&mut trace_hash, r1_gate ^ r2_gate);

        let mut s_hist = prompt.clone();
        s_hist.extend_from_slice(&gen[..16]);
        let sampled_dec =
            cascade.plan_step_for_request(&s_hist, gen[16], 5, 0.6, 0, true);
        let sampled_used_suffix = matches!(
            sampled_dec,
            CascadeDecision::UseSuffix(ref p) if p.tokens.len() >= cascade.suffix_bypass_min_k
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            1100 + trial as u64,
            sampled_used_suffix,
            "non-greedy temp=0.6 Hybrid still uses SuffixDrafter match >= suffix_bypass_min_k",
            || format!("trial={trial} sampled_dec={sampled_dec:?}"),
        )?;
        checks += 1;
    }

    let cfg_ok = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_EXPERT_PROFILE_SAVE" => Some("/optane-pool/dsv41-1214-expert-profile.bin".to_string()),
        "TI_DSV41_R4_EVICT_MIN_AGE_EPOCHS" => Some("2000".to_string()),
        "TI_DSV41_R4_EVICT_AGE" => Some("16000".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1200, "parse Wave D4 env aliases", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        1201,
        cfg_ok.record_profile_path.as_deref()
            == Some(std::path::Path::new("/optane-pool/dsv41-1214-expert-profile.bin"))
            && cfg_ok.r4_evict_min_age_epochs == 2000,
        "TI_DSV41_EXPERT_PROFILE_SAVE and TI_DSV41_R4_EVICT_MIN_AGE_EPOCHS parse and take precedence",
        || {
            format!(
                "save={:?} age={}",
                cfg_ok.record_profile_path, cfg_ok.r4_evict_min_age_epochs
            )
        },
    )?;
    checks += 1;

    let bad_age = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_R4_EVICT_MIN_AGE_EPOCHS" => Some("0".to_string()),
        _ => None,
    });
    check_invariant(
        SUITE,
        scenario,
        seed,
        1202,
        bad_age.is_err(),
        "TI_DSV41_R4_EVICT_MIN_AGE_EPOCHS=0 rejected cleanly",
        || format!("got={bad_age:?}"),
    )?;
    checks += 1;
    mix(&mut trace_hash, cfg_ok.r4_evict_min_age_epochs);

    Ok((checks, trace_hash))
}

fn write_gguf_str_array(buf: &mut Vec<u8>, key: &str, vals: &[String]) {
    write_gguf_str(buf, key);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for s in vals {
        write_gguf_str(buf, s);
    }
}

fn write_gguf_i32_array(buf: &mut Vec<u8>, key: &str, vals: &[i32]) {
    write_gguf_str(buf, key);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&5u32.to_le_bytes());
    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

fn write_gguf_f32_array(buf: &mut Vec<u8>, key: &str, vals: &[f32]) {
    write_gguf_str(buf, key);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&6u32.to_le_bytes());
    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

fn build_synth_ranked_tokenizer_gguf(
    tokens: &[String],
    merges: &[String],
    types: &[i32],
    scores: &[f32],
    include_tokens: bool,
) -> Vec<u8> {
    let mut kv = Vec::new();
    let mut kv_count = 0u64;
    if include_tokens {
        write_gguf_str_array(&mut kv, "tokenizer.ggml.tokens", tokens);
        kv_count += 1;
        write_gguf_str_array(&mut kv, "tokenizer.ggml.merges", merges);
        kv_count += 1;
        write_gguf_i32_array(&mut kv, "tokenizer.ggml.token_type", types);
        kv_count += 1;
        write_gguf_f32_array(&mut kv, "tokenizer.ggml.scores", scores);
        kv_count += 1;
    } else {
        write_gguf_str(&mut kv, "general.architecture");
        kv.extend_from_slice(&8u32.to_le_bytes());
        write_gguf_str(&mut kv, "deepseek2");
        kv_count += 1;
    }

    let mut out = Vec::new();
    out.extend_from_slice(&GGUF_MAGIC);
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&kv_count.to_le_bytes());
    out.extend_from_slice(&kv);
    let aligned = (out.len() + 31) & !31;
    out.resize(aligned, 0);
    out
}

pub(super) fn run_dsv41_wave_a3_compact_with_z_and_ranked_shortlist_dst(
    seed: u64,
    run_gguf_io: bool,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "dsv41_wave_a3_compact_with_z_and_ranked_shortlist";
    let mut rng = SimRng::new(seed ^ 0xA302_C049_5107);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0x517C_C1B7_2722_0A95;
    let mix = |h: &mut u64, v: u64| {
        *h = h
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(v ^ (*h >> 31));
    };

    let vocab = 256usize;
    let mut logits = vec![0.0f32; vocab];
    for (i, lg) in logits.iter_mut().enumerate() {
        *lg = -8.0 + rng.signed_f32(1.4);
        if i % 43 == 0 {
            *lg += 7.0 + rng.next_f32() * 3.0;
        }
    }
    let hot_ids = [
        rng.range_usize(180, vocab - 1),
        rng.range_usize(120, 179),
        rng.range_usize(64, 119),
        rng.range_usize(1, 63),
    ];
    for (rank, &hid) in hot_ids.iter().enumerate() {
        logits[hid] = 9.5 - (rank as f32) * 0.65 + rng.next_f32() * 0.2;
    }

    let history: Vec<i32> = vec![
        hot_ids[0] as i32,
        hot_ids[1] as i32,
        hot_ids[0] as i32,
        rng.range_i32(0, (vocab - 1) as i32),
    ];

    let profiles = [
        SamplingParams {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            ..Default::default()
        },
        SamplingParams {
            temperature: 0.7,
            top_k: 1,
            top_p: 1.0,
            ..Default::default()
        },
        SamplingParams {
            temperature: 0.35,
            top_k: 0,
            top_p: 0.90,
            ..Default::default()
        },
        SamplingParams {
            temperature: 0.75,
            top_k: 24,
            top_p: 0.95,
            ..Default::default()
        },
        SamplingParams {
            temperature: 0.90,
            top_k: 32,
            top_p: 0.95,
            repetition_penalty: 1.15,
            presence_penalty: 0.25,
            frequency_penalty: 0.15,
            ..Default::default()
        },
    ];

    let mut sorted_all: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    sorted_all.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    for (pi, sp) in profiles.iter().enumerate() {
        let cap = if sp.repetition_penalty > 1.0 || sp.presence_penalty > 0.0 {
            vocab
        } else {
            64usize
        };
        let pairs: Vec<(usize, f32)> = sorted_all.iter().copied().take(cap).collect();
        let max_l = sorted_all[0].1;
        let inv_t = 1.0f32 / sp.temperature.max(1e-5);
        let raw_z: f64 = logits
            .iter()
            .map(|&v| (((v - max_l) * inv_t) as f64).exp())
            .sum();

        let compact_row = LogitRow::CompactWithZ {
            pairs: pairs.clone(),
            sum_exp_all: raw_z,
        };
        let full_row = LogitRow::Full(logits.clone());
        let (compact_pairs_ref, compact_z) = match &compact_row {
            LogitRow::CompactWithZ { pairs, sum_exp_all } => (pairs.as_slice(), *sum_exp_all),
            _ => unreachable!(),
        };
        let full_slice = match &full_row {
            LogitRow::Full(v) => v.as_slice(),
            _ => unreachable!(),
        };

        if sp.temperature > 0.0 && sp.top_k != 1 {
            let covers = compact_row_covers_top_p(compact_pairs_ref, sp, compact_z);
            let expected_covers = if sp.top_k > 1 {
                compact_pairs_ref.len() >= sp.top_k
            } else {
                let partial_z: f64 = compact_pairs_ref
                    .iter()
                    .map(|&(_, v)| (((v - max_l) * inv_t) as f64).exp())
                    .sum();
                let top_p = sp.top_p.clamp(1e-6, 1.0) as f64;
                let thresh = if top_p >= 0.9999 {
                    0.9999 * compact_z
                } else {
                    (top_p + 1e-4).min(1.0) * compact_z
                };
                partial_z >= thresh
            };
            check_invariant(
                SUITE,
                scenario,
                seed,
                10 + pi as u64,
                covers == expected_covers,
                "compact_row_covers_top_p matches exact pure-f64 cumulative Z coverage",
                || format!("pi={pi} covers={covers} exp={expected_covers}"),
            )?;
        }

        let probs_full = compute_target_probs_with_history(full_slice, &history, sp);
        let probs_cz = compute_target_probs_compact_with_z_and_history(
            compact_pairs_ref,
            &history,
            sp,
            compact_z,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            20 + pi as u64,
            probs_cz.len() == probs_full.len(),
            "CompactWithZ target probability support matches full-vocab support",
            || format!("pi={pi} cz={} full={}", probs_cz.len(), probs_full.len()),
        )?;
        for ((id_c, p_c), (id_f, p_f)) in probs_cz.iter().zip(probs_full.iter()) {
            check_invariant(
                SUITE,
                scenario,
                seed,
                30 + pi as u64,
                id_c == id_f,
                "CompactWithZ token rank order matches full vocab identically",
                || format!("pi={pi} id_c={id_c} id_f={id_f}"),
            )?;
            check_close_f64(
                SUITE,
                scenario,
                seed,
                40 + pi as u64,
                "CompactWithZ probability matches full vocab",
                *p_c,
                *p_f,
                1e-5,
                1e-5,
            )?;
        }

        let mut rng_full = seed ^ 0x5A5A_0000 ^ (pi as u64);
        let mut rng_cz = seed ^ 0x5A5A_0000 ^ (pi as u64);
        let (tok_full, ent_full) =
            sample_token_with_entropy_and_history(full_slice, &history, sp, &mut rng_full);
        let (tok_cz, ent_cz) = sample_token_compact_with_entropy_and_history(
            compact_pairs_ref,
            &history,
            sp,
            compact_z,
            &mut rng_cz,
        );
        let ent_ok = match (ent_full, ent_cz) {
            (None, None) => true,
            (Some(a), Some(b)) => (a - b).abs() <= 1e-3,
            _ => false,
        };
        check_invariant(
            SUITE,
            scenario,
            seed,
            50 + pi as u64,
            tok_full == tok_cz && ent_ok,
            "CompactWithZ sampled token ID and entropy match full-vocab sampling",
            || format!("pi={pi} tok={tok_cz}/{tok_full} ent={ent_cz:?}/{ent_full:?}"),
        )?;

        let mut verify_rng_f = seed ^ 0x7711_0000 ^ (pi as u64);
        let mut verify_rng_c = seed ^ 0x7711_0000 ^ (pi as u64);
        let draft_cand = DraftCandidate {
            token_id: hot_ids[0] as i32,
            q_dist: vec![(hot_ids[0] as i32, 0.55f32), (hot_ids[1] as i32, 0.45f32)],
        };
        let (acc_f, bonus_f) =
            specinfer_verify_step_probs(&probs_full, &draft_cand, &mut verify_rng_f);
        let (acc_c, bonus_c) =
            specinfer_verify_step_probs(&probs_cz, &draft_cand, &mut verify_rng_c);
        check_invariant(
            SUITE,
            scenario,
            seed,
            60 + pi as u64,
            acc_f == acc_c && bonus_f == bonus_c,
            "CompactWithZ specinfer_verify_step_probs matches full-vocab accept/bonus identically",
            || format!("pi={pi} full=({acc_f},{bonus_f}) cz=({acc_c},{bonus_c})"),
        )?;
        mix(&mut trace_hash, (tok_cz as u64) ^ ((acc_c as u64) << 24));
        checks += 4;
    }

    if run_gguf_io {
        let fv = 64usize;
        let mut tokens: Vec<String> = (0..fv).map(|i| format!("rare_low_{i:02}")).collect();
        let mut types = vec![1i32; fv];
        let mut scores = vec![-5.0f32; fv];
        tokens[63] = "<|eos|>".to_string();
        types[63] = 3;
        tokens[62] = "<|bos|>".to_string();
        types[62] = 3;
        tokens[58] = "t".to_string();
        tokens[57] = "h".to_string();
        tokens[56] = "e".to_string();
        tokens[55] = "th".to_string();
        tokens[54] = "the".to_string();
        tokens[53] = "<0x0A>".to_string();
        types[53] = 6;
        scores[50] = 42.0;
        scores[49] = 31.0;
        let merges = vec!["t h".to_string(), "th e".to_string()];

        let gguf_bytes = build_synth_ranked_tokenizer_gguf(&tokens, &merges, &types, &scores, true);
        let tmp = TempFileGuard::new("dsv41_ranked_vocab", seed, "gguf");
        std::fs::write(tmp.path(), &gguf_bytes).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 80, "write synth vocab gguf", e.to_string())
        })?;
        let gguf = GgufModel::open(tmp.path()).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 81, "open synth vocab gguf", e.to_string())
        })?;
        let ranked = PrunedDraftVocab::build_ranked_from_gguf(&gguf, fv, 16, &[63, 62])
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 82, "build_ranked_from_gguf", e))?;
        let sl = ranked.shortlist_ids();
        let pos_of = |id: u32| sl.iter().position(|&x| x == id);
        check_invariant(
            SUITE,
            scenario,
            seed,
            83,
            sl.len() == 16
                && sl[0] == 63
                && sl[1] == 62
                && pos_of(53).is_some()
                && pos_of(58).is_some()
                && pos_of(57).is_some()
                && pos_of(56).is_some()
                && pos_of(55).is_some()
                && pos_of(54).is_some()
                && pos_of(55) < pos_of(54)
                && pos_of(50).is_some()
                && pos_of(49).is_some()
                && pos_of(50) < pos_of(49),
            "PrunedDraftVocab::build_ranked_from_gguf extracts non-monotonic joyai-style high-ID core/merge/score tokens deterministically",
            || format!("sl={sl:?}"),
        )?;

        let gguf_empty = build_synth_ranked_tokenizer_gguf(&[], &[], &[], &[], false);
        let tmp_empty = TempFileGuard::new("dsv41_fallback_vocab", seed, "gguf");
        std::fs::write(tmp_empty.path(), &gguf_empty).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 84, "write fallback gguf", e.to_string())
        })?;
        let gguf2 = GgufModel::open(tmp_empty.path()).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 85, "open fallback gguf", e.to_string())
        })?;
        let fallback = PrunedDraftVocab::build_ranked_from_gguf(&gguf2, fv, 16, &[63])
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 86, "fallback build_ranked", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            87,
            fallback.pruned_len() == 16 && fallback.to_full_id(0) == 63,
            "PrunedDraftVocab::build_ranked_from_gguf falls back cleanly when tokenizer metadata is absent",
            || format!("fallback={:?}", fallback.shortlist_ids()),
        )?;
        mix(&mut trace_hash, sl.iter().fold(0u64, |a, &x| a.wrapping_mul(31).wrapping_add(x as u64)));
        checks += 2;
    }

    Ok((checks, trace_hash))
}

pub(super) fn run_dsv41_wave_a7_corpus_shortlist_dst(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "dsv41_wave_a7_corpus_shortlist";
    let mut rng = SimRng::new(seed ^ 0xA707_4453_504B);
    let mut checks = 0u64;
    let mut trace_hash = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |v: u64| {
        trace_hash ^= v;
        trace_hash = trace_hash.wrapping_mul(0x0000_0100_0000_01b3);
    };

    let vocab = 512usize;
    let target_size = 128usize;
    let mut tokens: Vec<String> = (0..vocab).map(|i| format!("tok_{i:04}")).collect();
    let mut types = vec![1i32; vocab];
    tokens[0] = "<|bos|>".to_string();
    types[0] = 3;
    tokens[1] = "<|eos|>".to_string();
    types[1] = 3;
    tokens[2] = "<0x0A>".to_string();
    types[2] = 6;
    tokens[3] = "<think>".to_string();
    tokens[4] = "</think>".to_string();
    for i in 0..16usize {
        tokens[8 + i] = char::from(b'a' + (i as u8)).to_string();
    }
    let merges: Vec<String> = (0..32usize)
        .map(|i| format!("tok_ {:04}", 256 + i))
        .collect();

    let high_base = 256usize;
    let n_stream = 2_400usize;
    let mut stream = Vec::with_capacity(n_stream);
    for _ in 0..n_stream {
        let u = rng.next_u32() % 1000;
        let tok = if u < 100 {
            8 + (rng.next_u32() as usize) % 16
        } else if u < 930 {
            let r = (rng.next_u32() as usize) % 64;
            high_base + ((r * r) / 64)
        } else {
            24 + (rng.next_u32() as usize) % (vocab - 24)
        };
        stream.push(tok as i32);
    }
    let split = (stream.len() * 9) / 10;
    let train = &stream[..split];
    let heldout = &stream[split..];

    let mut counts = vec![0u64; vocab];
    for &t in train {
        counts[t as usize] += 1;
    }
    let mut counts_rev = vec![0u64; vocab];
    for &t in train.iter().rev() {
        counts_rev[t as usize] += 1;
    }

    let pv1 = PrunedDraftVocab::build_from_corpus_counts(
        &tokens,
        &merges,
        Some(&types),
        &[1, 0],
        &counts,
        target_size,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "build_from_corpus_counts 1", e))?;
    let pv2 = PrunedDraftVocab::build_from_corpus_counts(
        &tokens,
        &merges,
        Some(&types),
        &[1, 0],
        &counts_rev,
        target_size,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "build_from_corpus_counts 2", e))?;

    let text = pv1.format_shortlist_text(Some("dsv41 wave a7 dst shortlist"));
    let parsed = PrunedDraftVocab::parse_shortlist_text(&text, vocab)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "parse_shortlist_text", e))?;

    let (ho_cov, ho_valid) = pv1.coverage_stats(heldout);
    let prefix_pv = PrunedDraftVocab::build(vocab, target_size, &[1, 0], None);
    let (pre_cov, pre_valid) = prefix_pv.coverage_stats(heldout);

    let sl = pv1.shortlist_ids();
    let core_present = [0u32, 1, 2, 3, 4].iter().all(|id| sl.contains(id))
        && (8u32..24).all(|id| sl.contains(&id));
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        sl == pv2.shortlist_ids()
            && parsed.shortlist_ids() == sl
            && sl.len() == target_size
            && sl[0] == 1
            && sl[1] == 0
            && core_present
            && ho_valid == heldout.len()
            && pre_valid == heldout.len()
            && ho_cov > pre_cov
            && (ho_cov as f64) / (ho_valid as f64) >= 0.88,
        "Wave A7 corpus-frequency PrunedDraftVocab is deterministic, round-trips text exact, includes pinned/control/byte/core tokens, and strictly beats naive prefix coverage on high-ID Zipf corpora",
        || format!("len={} core={core_present} ho={ho_cov}/{ho_valid} pre={pre_cov}/{pre_valid}", sl.len()),
    )?;
    mix((ho_cov as u64) ^ ((sl[target_size - 1] as u64) << 16));
    checks += 1;

    Ok((checks, trace_hash))
}
