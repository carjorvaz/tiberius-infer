use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;

use ti_format::json::parse_json;
use ti_format::lora::{adapter_cache_key, validate_lora_scale, LoraAdapter, MAX_LORA_SCALE};
use ti_kv::{KvDtype, PagedKvPool, RadixPrefixTree, SeqKvState, KV_BLOCK_SIZE};
use ti_sched::{
    DraftCandidate, EngineMetrics, FinishReason, MockModelRunner, ModelRunner, Priority,
    RequestAdapter, RequestOptions, RequestSubmission, SamplingParams, Scheduler, SchedulerConfig,
    StepDelta, DEFAULT_STEP_CHANNEL_CAP,
};
use ti_server::http::{
    parse_anthropic_thinking_budget, parse_lora_scale, parse_reasoning_budget_openai,
    resolve_lora_request, ServerLoraConfig, LORA_SCALE_MAX, LORA_SCALE_MIN,
};

use crate::bmc_dst::BmcStats;
use crate::diff_lora::{
    build_malformed_lora_gguf_cases, build_synth_dsv41_lora_gguf, build_synth_nemochonk_lora_gguf,
    SynthLoraAlphaMode,
};
use crate::harness::{
    check_invariant, run_seeds_parallel, sim_threads, SimConfig, SimFailure, SimReport, SimRng,
};

pub const SUITE: &str = "lora_dst";

#[inline]
fn fold_trace(acc: &mut u64, v: u64) {
    *acc = acc
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(v ^ (*acc >> 31));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoraKvAct {
    Alloc(usize, usize),
    Reserve(usize, usize),
    Commit(usize),
    Rollback(usize),
    Free(usize),
}

const LORA_KV_ACTS: &[LoraKvAct] = &[
    LoraKvAct::Alloc(0, 0),
    LoraKvAct::Alloc(0, 1),
    LoraKvAct::Alloc(0, 2),
    LoraKvAct::Alloc(1, 0),
    LoraKvAct::Alloc(1, 1),
    LoraKvAct::Alloc(1, 2),
    LoraKvAct::Reserve(0, KV_BLOCK_SIZE),
    LoraKvAct::Reserve(1, KV_BLOCK_SIZE),
    LoraKvAct::Commit(0),
    LoraKvAct::Commit(1),
    LoraKvAct::Rollback(0),
    LoraKvAct::Free(0),
    LoraKvAct::Free(1),
];

fn apply_lora_kv_act(
    pool: &mut PagedKvPool,
    seqs: &mut [Option<(SeqKvState, Vec<i32>, u64)>; 2],
    block_owner: &mut BTreeMap<u32, u64>,
    adapters: &[u64; 3],
    prompt: &[i32],
    act: LoraKvAct,
) -> Result<(bool, u64, u64), String> {
    match act {
        LoraKvAct::Alloc(slot, ai) => {
            if seqs[slot].is_some() {
                return Ok((false, 0, 0));
            }
            let ak = adapters[ai];
            let Ok((st, _snaps)) = pool.allocate_seq_for_adapter(prompt, ak) else {
                return Ok((false, 0, 0));
            };
            if pool.adapter_key_for_ring(st.swa_ring_id) != ak {
                return Err(format!(
                    "ring {} adapter mismatch: got {} expected {ak}",
                    st.swa_ring_id,
                    pool.adapter_key_for_ring(st.swa_ring_id)
                ));
            }
            let mut hits = 0u64;
            for &bid in &st.block_table {
                if let Some(&owner) = block_owner.get(&bid) {
                    if owner != ak {
                        return Err(format!(
                            "CROSS-ADAPTER BLEED: block {bid} owned by {owner:#x} allocated to {ak:#x}"
                        ));
                    }
                }
            }
            if st.cached_tokens > 0 {
                hits = 1;
            }
            let init_toks = prompt[..st.cached_tokens.min(prompt.len())].to_vec();
            seqs[slot] = Some((st, init_toks, ak));
            Ok((true, hits, 0))
        }
        LoraKvAct::Reserve(slot, add) => {
            if let Some((ref mut st, ref mut toks, ak)) = seqs[slot] {
                let prev_len = st.block_table.len();
                let start_pos = st.seq_len;
                if pool.reserve_positions(st, add).is_ok() {
                    for &bid in &st.block_table[prev_len..] {
                        block_owner.insert(bid, ak);
                    }
                    for j in 0..add {
                        let p = start_pos + j;
                        let tok = prompt.get(p).copied().unwrap_or(20 + (j as i32));
                        toks.push(tok);
                    }
                    return Ok((true, 0, 0));
                }
            }
            Ok((false, 0, 0))
        }
        LoraKvAct::Commit(slot) => {
            if let Some((ref st, ref toks, ak)) = seqs[slot] {
                let nb = toks.len() / KV_BLOCK_SIZE;
                let snaps: Vec<(usize, Arc<Vec<u8>>)> = (0..nb)
                    .map(|bi| (bi, Arc::new(vec![(ak & 0xff) as u8; 8])))
                    .collect();
                pool.commit_prefix(st, toks, &snaps);
                for &bid in &st.block_table {
                    block_owner.insert(bid, ak);
                }
                return Ok((true, 0, 1));
            }
            Ok((false, 0, 0))
        }
        LoraKvAct::Rollback(slot) => {
            if let Some((ref mut st, ref mut toks, _)) = seqs[slot] {
                if st.seq_len > 2 {
                    let target = st.seq_len - 2;
                    pool.rollback_seq(st, target);
                    toks.truncate(target);
                    return Ok((true, 0, 0));
                }
            }
            Ok((false, 0, 0))
        }
        LoraKvAct::Free(slot) => {
            if let Some((st, _, _)) = seqs[slot].take() {
                let ring = st.swa_ring_id;
                pool.free_seq(st);
                if pool.adapter_key_for_ring(ring) != 0 {
                    return Err(format!("freed ring {ring} retained non-zero adapter_key"));
                }
                return Ok((true, 0, 0));
            }
            Ok((false, 0, 0))
        }
    }
}

pub fn run_bmc_lora() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_lora_exhaustive";
    let mut transitions = 0u64;
    let mut checks = 0u64;

    let valid_scales = [0.0f32, -0.0, 0.25, 0.5, 0.75, 1.0, 1.5, MAX_LORA_SCALE];
    for &sc in &valid_scales {
        let norm = validate_lora_scale(sc)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "validate_scale", e))?;
        transitions += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            if sc == 0.0 {
                norm.to_bits() == 0.0f32.to_bits()
            } else {
                norm.to_bits() == sc.to_bits()
            },
            "validate_lora_scale accepts 0.0..=2.0 and normalizes -0.0 to +0.0",
            || format!("sc={sc} norm={norm}"),
        )?;
        checks += 1;
    }

    let bad_scales = [-0.001f32, -1.0, 2.001, 10.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
    for &sc in &bad_scales {
        transitions += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            validate_lora_scale(sc).is_err(),
            "validate_lora_scale rejects out-of-range or non-finite scale",
            || format!("sc={sc}"),
        )?;
        checks += 1;
    }

    let hashes = [1u64, 2, 0xDEAD_BEEF_CAFE_BABE, 0x9E37_79B9_7F4A_7C15, u64::MAX];
    let nonzero_scales = [0.125f32, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0];
    let mut seen_keys: BTreeSet<u64> = BTreeSet::new();
    for &h in &hashes {
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            adapter_cache_key(h, 0.0) == 0
                && adapter_cache_key(h, -0.0) == 0
                && adapter_cache_key(h, f32::NAN) == 0
                && adapter_cache_key(h, f32::INFINITY) == 0,
            "adapter_cache_key returns 0 for zero and non-finite scales",
            || format!("h={h:#x}"),
        )?;
        checks += 1;
        for &sc in &nonzero_scales {
            let k1 = adapter_cache_key(h, sc);
            let k2 = adapter_cache_key(h, sc);
            transitions += 1;
            check_invariant(
                SUITE,
                scenario,
                0,
                transitions,
                k1 != 0 && k1 == k2 && seen_keys.insert(k1),
                "adapter_cache_key produces deterministic collision-free non-zero keys",
                || format!("h={h:#x} sc={sc} k={k1:#x}"),
            )?;
            checks += 1;
        }
    }

    let (nc_raw, _) = build_synth_nemochonk_lora_gguf(
        0x1001,
        3,
        SynthLoraAlphaMode::AdapterLoraAlpha(3.0f32.to_bits()),
        true,
    );
    let (ds_raw, _) = build_synth_dsv41_lora_gguf(
        0x2002,
        1,
        SynthLoraAlphaMode::LegacyLoraAlpha(1.0f32.to_bits()),
        true,
        true,
    );
    let nc_adapter = LoraAdapter::from_bytes(&nc_raw)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "nc_from_bytes", e))?;
    let ds_adapter = LoraAdapter::from_bytes(&ds_raw)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "ds_from_bytes", e))?;
    let h_nc = nc_adapter.adapter_hash_u64();
    let h_ds = ds_adapter.adapter_hash_u64();
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        h_nc != 0
            && h_ds != 0
            && h_nc != h_ds
            && nc_adapter.num_2d_pairs() == 8
            && nc_adapter.num_3d_pairs() == 0
            && ds_adapter.num_2d_pairs() == 5
            && ds_adapter.num_3d_pairs() == 2,
        "LoraAdapter::from_bytes parses NemoChonk 2D and DSv4.1 2D+3D nd=4 GGUFs with distinct hashes",
        || format!("h_nc={h_nc:#x} h_ds={h_ds:#x}"),
    )?;
    checks += 1;

    for (tag, bad_bytes) in build_malformed_lora_gguf_cases() {
        transitions += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            LoraAdapter::from_bytes(&bad_bytes).is_err(),
            "LoraAdapter::from_bytes rejects malformed LoRA GGUF explicitly",
            || format!("case={tag} unexpectedly succeeded"),
        )?;
        checks += 1;
    }

    let k_full = adapter_cache_key(h_nc, 1.0);
    let k_half = adapter_cache_key(h_nc, 0.5);
    let adapters = [0u64, k_full, k_half];
    let shared_prompt: Vec<i32> = (0..(KV_BLOCK_SIZE + 1)).map(|i| 1 + (i % 7) as i32).collect();
    let mut tree = RadixPrefixTree::new();
    let ref_counts = [0u32; 8];
    tree.insert_prefix_for_adapter(0, &shared_prompt, &[0], &[]);
    tree.insert_prefix_for_adapter(k_full, &shared_prompt, &[1], &[]);
    let m0 = tree.match_prefix_for_adapter(0, &shared_prompt, 4, false);
    let m1 = tree.match_prefix_for_adapter(k_full, &shared_prompt, 4, false);
    let m2 = tree.match_prefix_for_adapter(k_half, &shared_prompt, 4, false);
    let miss_half = tree.missing_swa_blocks_for_adapter(k_half, &shared_prompt);
    let active_keys = tree.active_adapter_keys();
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        m0.block_ids == [0]
            && m1.block_ids == [1]
            && m2.block_ids.is_empty()
            && miss_half == [0]
            && active_keys == [0, k_full]
            && tree.check_invariants(&ref_counts).is_ok(),
        "RadixPrefixTree strictly namespaces identical prefixes across adapter_key roots",
        || format!("m0={:?} m1={:?} m2={:?} keys={active_keys:?}", m0.block_ids, m1.block_ids, m2.block_ids),
    )?;
    let ev1 = tree.evict_lru_leaf(&ref_counts);
    let ev2 = tree.evict_lru_leaf(&ref_counts);
    let active_after = tree.active_adapter_keys();
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        ev1.is_some()
            && ev2.is_some()
            && active_after.is_empty()
            && tree.check_invariants(&ref_counts).is_ok(),
        "evicting all leaves reclaims non-zero adapter roots cleanly",
        || format!("ev1={ev1:?} ev2={ev2:?} active_after={active_after:?}"),
    )?;
    checks += 2;

    let max_blocks = 4usize;
    let max_rings = 2usize;
    let swa_win = 32usize;
    let max_depth = 4usize;
    let max_states = if cfg!(miri) { 80usize } else { 220usize };
    let bfs_prompt: Vec<i32> = (0..(KV_BLOCK_SIZE + 1)).map(|i| 3 + (i % 5) as i32).collect();

    type BmcKey = (usize, usize, usize, usize, Vec<u64>, [Option<(usize, u64)>; 2]);
    let mut visited: BTreeSet<BmcKey> = BTreeSet::new();
    let mut queue: VecDeque<Vec<LoraKvAct>> = VecDeque::new();
    visited.insert((max_blocks, 0, max_rings, 0, Vec::new(), [None, None]));
    queue.push_back(Vec::new());

    let mut total_hits = 0u64;
    let mut total_commits = 0u64;

    while let Some(trace) = queue.pop_front() {
        if trace.len() >= max_depth {
            continue;
        }
        for &act in LORA_KV_ACTS {
            let mut pool = PagedKvPool::new(
                vec![true, false],
                swa_win,
                KvDtype::Q8,
                max_blocks,
                max_rings,
            );
            pool.radix.set_max_swa_cache_bytes(64);
            let mut seqs: [Option<(SeqKvState, Vec<i32>, u64)>; 2] = [None, None];
            let mut owners: BTreeMap<u32, u64> = BTreeMap::new();
            for &prev in &trace {
                let _ = apply_lora_kv_act(
                    &mut pool,
                    &mut seqs,
                    &mut owners,
                    &adapters,
                    &bfs_prompt,
                    prev,
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "replay", e))?;
            }
            let (changed, hits, commits) = apply_lora_kv_act(
                &mut pool,
                &mut seqs,
                &mut owners,
                &adapters,
                &bfs_prompt,
                act,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "apply", e))?;
            transitions += 1;
            total_hits += hits;
            total_commits += commits;
            pool.check_invariants()
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "pool_inv", e))?;
            let conserved =
                pool.free_dsa_blocks() + pool.active_dsa_blocks() + pool.cached_idle_dsa_blocks();
            check_invariant(
                SUITE,
                scenario,
                0,
                transitions,
                conserved == max_blocks && pool.free_swa_rings() <= max_rings,
                "multi-adapter PagedKvPool conserves all KV blocks and SWA rings",
                || format!("conserved={conserved} free_rings={}", pool.free_swa_rings()),
            )?;
            checks += 1;
            if changed {
                let key: BmcKey = (
                    pool.free_dsa_blocks(),
                    pool.active_dsa_blocks(),
                    pool.free_swa_rings(),
                    pool.radix.num_cached_blocks(),
                    pool.radix.active_adapter_keys(),
                    [
                        seqs[0].as_ref().map(|(s, _, ak)| (s.seq_len, *ak)),
                        seqs[1].as_ref().map(|(s, _, ak)| (s.seq_len, *ak)),
                    ],
                );
                if visited.len() < max_states && visited.insert(key) {
                    let mut next_trace = Vec::with_capacity(trace.len() + 1);
                    next_trace.extend_from_slice(&trace);
                    next_trace.push(act);
                    queue.push_back(next_trace);
                }
            }
        }
    }

    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        visited.len() >= 16 && total_commits > 0 && total_hits > 0,
        "multi-adapter PagedKvPool BFS exercised commits, same-adapter hits, and zero cross-adapter bleed",
        || format!("states={} commits={total_commits} hits={total_hits}", visited.len()),
    )?;
    checks += 1;

    let mut sched = Scheduler::new(
        MockModelRunner::new(32, vec![1, 2, 3, 4], 31),
        SchedulerConfig {
            max_slots: 4,
            max_batch_tokens: 16,
            prefill_chunk_size: 16,
            interactive_batch_prefill_cap: 8,
            max_pending: 8,
            ..Default::default()
        },
        Arc::new(EngineMetrics::default()),
    );
    let (tx0, _rx0) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
    let (tx1, _rx1) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
    sched
        .submit_with_options(
            RequestSubmission {
                req_id: 1,
                priority: Priority::Interactive,
                prompt_tokens: vec![5, 6, 7],
                sampling: SamplingParams {
                    max_tokens: 4,
                    stop_tokens: vec![31],
                    ..Default::default()
                },
                tx: tx0,
            },
            RequestOptions {
                adapter: RequestAdapter::default(),
                think_budget_tokens: Some(16),
            },
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "submit_0", e))?;
    sched
        .submit_with_options(
            RequestSubmission {
                req_id: 2,
                priority: Priority::Interactive,
                prompt_tokens: vec![5, 6, 7],
                sampling: SamplingParams {
                    max_tokens: 4,
                    stop_tokens: vec![31],
                    ..Default::default()
                },
                tx: tx1,
            },
            RequestOptions {
                adapter: RequestAdapter::new(1.0, k_full),
                think_budget_tokens: Some(32),
            },
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "submit_1", e))?;
    let _ = sched
        .step()
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "mock_step", e))?;
    let scales_seen = sched.runner.last_batch_lora_scales.clone();
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        scales_seen.contains(&0.0) && scales_seen.contains(&1.0),
        "Scheduler delivers exact mixed per-row lora_scales (0.0 and 1.0) to MockModelRunner",
        || format!("scales_seen={scales_seen:?}"),
    )?;
    checks += 1;

    let lora_scale_json_cases: [(&str, Option<Result<Option<f32>, ()>>); 9] = [
        (r#"{"model":"base"}"#, Some(Ok(None))),
        (r#"{"lora_scale":null}"#, Some(Ok(None))),
        (r#"{"lora_scale":0.0}"#, Some(Ok(Some(0.0)))),
        (r#"{"lora_scale":0.5}"#, Some(Ok(Some(0.5)))),
        (r#"{"lora_scale":1.0}"#, Some(Ok(Some(1.0)))),
        (r#"{"lora_scale":2.0}"#, Some(Ok(Some(2.0)))),
        (r#"{"lora_scale":-0.1}"#, Some(Err(()))),
        (r#"{"lora_scale":2.5}"#, Some(Err(()))),
        (r#"{"lora_scale":"1.0"}"#, Some(Err(()))),
    ];
    for (ci, &(raw, expect)) in lora_scale_json_cases.iter().enumerate() {
        let jv = parse_json(raw.as_bytes(), false)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "parse_json", e))?;
        let got = parse_lora_scale(&jv);
        transitions += 1;
        let ok = match expect {
            Some(Ok(None)) => got == Ok(None),
            Some(Ok(Some(v))) => matches!(got, Ok(Some(g)) if (g - v).abs() < 1e-6),
            Some(Err(())) => got.is_err(),
            None => false,
        };
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            ok && (LORA_SCALE_MIN == 0.0) && (LORA_SCALE_MAX == 2.0),
            "ti-server parse_lora_scale validates finite 0.0..=2.0 bounds and rejects invalid JSON types",
            || format!("case={ci} raw={raw} got={got:?}"),
        )?;
        checks += 1;
    }

    let openai_budget_cases: [(&str, Result<Option<usize>, ()>); 7] = [
        (r#"{}"#, Ok(None)),
        (r#"{"reasoning_budget_tokens":null}"#, Ok(None)),
        (r#"{"reasoning_budget_tokens":512}"#, Ok(Some(512))),
        (r#"{"chat_template_kwargs":{"reasoning_budget_tokens":256}}"#, Ok(Some(256))),
        (r#"{"thinking":{"budget_tokens":128}}"#, Ok(Some(128))),
        (r#"{"reasoning_budget_tokens":-1}"#, Err(())),
        (r#"{"reasoning_budget_tokens":"512"}"#, Err(())),
    ];
    for (ci, &(raw, expect)) in openai_budget_cases.iter().enumerate() {
        let jv = parse_json(raw.as_bytes(), false)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "parse_json_oa", e))?;
        let got = parse_reasoning_budget_openai(&jv);
        transitions += 1;
        let ok = match expect {
            Ok(exp) => got == Ok(exp),
            Err(()) => got.is_err(),
        };
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            ok,
            "ti-server parse_reasoning_budget_openai honors top-level, chat_template_kwargs, and thinking.budget_tokens",
            || format!("case={ci} raw={raw} got={got:?}"),
        )?;
        checks += 1;
    }

    let anth_budget_cases: [(&str, Result<Option<usize>, ()>); 6] = [
        (r#"{}"#, Ok(None)),
        (r#"{"thinking":{"type":"disabled","budget_tokens":512}}"#, Ok(None)),
        (r#"{"thinking":{"type":"enabled","budget_tokens":1024}}"#, Ok(Some(1024))),
        (r#"{"reasoning_budget_tokens":64}"#, Ok(Some(64))),
        (r#"{"thinking":"enabled"}"#, Err(())),
        (r#"{"thinking":{"type":"enabled","budget_tokens":-5}}"#, Err(())),
    ];
    for (ci, &(raw, expect)) in anth_budget_cases.iter().enumerate() {
        let jv = parse_json(raw.as_bytes(), false)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "parse_json_an", e))?;
        let got = parse_anthropic_thinking_budget(&jv);
        transitions += 1;
        let ok = match expect {
            Ok(exp) => got == Ok(exp),
            Err(()) => got.is_err(),
        };
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            ok,
            "ti-server parse_anthropic_thinking_budget handles enabled/disabled/fallback and rejects invalid payloads",
            || format!("case={ci} raw={raw} got={got:?}"),
        )?;
        checks += 1;
    }

    let srv_lora = ServerLoraConfig {
        alias: "nemochonk-nano-uncensored".to_string(),
        adapter_hash: h_nc,
        default_scale: 1.0,
    };
    let r_no_base = resolve_lora_request("nemochonk-nano", None, Some("nemochonk-nano"), None);
    let r_no_zero = resolve_lora_request("nemochonk-nano", None, Some("nemochonk-nano"), Some(0.0));
    let r_no_pos = resolve_lora_request("nemochonk-nano", None, Some("nemochonk-nano"), Some(1.0));
    let r_base_def =
        resolve_lora_request("nemochonk-nano", Some(&srv_lora), Some("nemochonk-nano"), None);
    let r_alias_def = resolve_lora_request(
        "nemochonk-nano",
        Some(&srv_lora),
        Some("nemochonk-nano-uncensored"),
        None,
    );
    let r_alias_zero = resolve_lora_request(
        "nemochonk-nano",
        Some(&srv_lora),
        Some("nemochonk-nano-uncensored"),
        Some(0.0),
    );
    let r_base_half =
        resolve_lora_request("nemochonk-nano", Some(&srv_lora), Some("nemochonk-nano"), Some(0.5));
    let r_bad_scale =
        resolve_lora_request("nemochonk-nano", Some(&srv_lora), Some("nemochonk-nano"), Some(2.5));
    let r_nan_scale = resolve_lora_request(
        "nemochonk-nano",
        Some(&srv_lora),
        Some("nemochonk-nano"),
        Some(f32::NAN),
    );
    transitions += 9;
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        r_no_base == Ok(("nemochonk-nano".to_string(), RequestAdapter::default()))
            && r_no_zero == Ok(("nemochonk-nano".to_string(), RequestAdapter::default()))
            && r_no_pos.is_err()
            && r_base_def == Ok(("nemochonk-nano".to_string(), RequestAdapter::default()))
            && r_alias_def
                == Ok((
                    "nemochonk-nano-uncensored".to_string(),
                    RequestAdapter::new(1.0, k_full),
                ))
            && r_alias_zero
                == Ok(("nemochonk-nano-uncensored".to_string(), RequestAdapter::default()))
            && r_base_half
                == Ok(("nemochonk-nano".to_string(), RequestAdapter::new(0.5, k_half)))
            && r_bad_scale.is_err()
            && r_nan_scale.is_err(),
        "ti-server resolve_lora_request routes base/alias/explicit-scale cleanly and rejects invalid scales or unloaded lora_scale > 0",
        || format!("alias={r_alias_def:?} half={r_base_half:?} no_pos={r_no_pos:?}"),
    )?;
    checks += 1;

    Ok(BmcStats {
        states_explored: visited.len() as u64 + seen_keys.len() as u64,
        transitions_checked: transitions,
        checks_passed: checks,
    })
}

const DST_VOCAB: usize = 32;
const DST_EOS: i32 = 31;
const DST_MAX_BLOCKS: usize = 20;
const DST_MAX_RINGS: usize = 4;
const DST_SWA_WINDOW: usize = 32;

struct LoraZeroBleedRunner {
    pool: PagedKvPool,
    block_owner: BTreeMap<u32, u64>,
    cur_row_scales: Vec<f32>,
    hits_by_adapter: BTreeMap<u64, u64>,
    mixed_batch_steps: u64,
    bleed_violations: u64,
    scale_mismatches: u64,
}

impl LoraZeroBleedRunner {
    fn new() -> Self {
        let swa_pattern = vec![true, true, true, false, true, false];
        let mut pool = PagedKvPool::new(
            swa_pattern,
            DST_SWA_WINDOW,
            KvDtype::Q8,
            DST_MAX_BLOCKS,
            DST_MAX_RINGS,
        );
        pool.radix.set_max_swa_cache_bytes(512);
        Self {
            pool,
            block_owner: BTreeMap::new(),
            cur_row_scales: Vec::new(),
            hits_by_adapter: BTreeMap::new(),
            mixed_batch_steps: 0,
            bleed_violations: 0,
            scale_mismatches: 0,
        }
    }

    fn expected_token(hist: &[i32], lora_scale: f32) -> i32 {
        let mut h = 0x517C_C1B7_2722_0A95u64 ^ (lora_scale.to_bits() as u64);
        for &t in hist {
            h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(t as u64 + 1);
        }
        let offset = if lora_scale == 0.0 {
            0usize
        } else if (lora_scale - 0.5).abs() < 1e-6 {
            10usize
        } else {
            20usize
        };
        if hist.len() >= 44 && (h & 3) == 0 {
            DST_EOS
        } else {
            (((h >> 8) as usize % 9) + offset + 1) as i32
        }
    }
}

impl ModelRunner for LoraZeroBleedRunner {
    fn kv_window(&self) -> usize {
        self.pool.window
    }

    fn vocab_size(&self) -> usize {
        DST_VOCAB
    }

    fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        self.allocate_seq_with_adapter(prompt_tokens, 0)
    }

    fn allocate_seq_with_adapter(
        &mut self,
        prompt_tokens: &[i32],
        adapter_key: u64,
    ) -> Result<SeqKvState, String> {
        let (seq, _snaps) = self.pool.allocate_seq_for_adapter(prompt_tokens, adapter_key)?;
        if self.pool.adapter_key_for_ring(seq.swa_ring_id) != adapter_key {
            self.bleed_violations += 1;
        }
        for &bid in &seq.block_table {
            if let Some(&owner) = self.block_owner.get(&bid) {
                if owner != adapter_key {
                    self.bleed_violations += 1;
                }
            }
        }
        if seq.cached_tokens > 0 {
            *self.hits_by_adapter.entry(adapter_key).or_insert(0) += 1;
        }
        Ok(seq)
    }

    fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        let ak = self.pool.adapter_key_for_ring(seq.swa_ring_id);
        let prev_blocks = seq.block_table.len();
        let slots = self.pool.reserve_positions(seq, add_tokens)?;
        for &bid in &seq.block_table[prev_blocks..] {
            self.block_owner.insert(bid, ak);
        }
        Ok(slots)
    }

    fn rollback_reserved_positions(&mut self, seq: &mut SeqKvState, orig_len: usize) {
        self.pool.rollback_seq(seq, orig_len);
    }

    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        let ak = self.pool.adapter_key_for_ring(seq.swa_ring_id);
        let nb = full_tokens.len() / KV_BLOCK_SIZE;
        let snaps: Vec<(usize, Arc<Vec<u8>>)> = (0..nb)
            .map(|bi| (bi, Arc::new(vec![(ak & 0xff) as u8; 16])))
            .collect();
        self.pool.commit_prefix(seq, full_tokens, &snaps);
        for &bid in &seq.block_table {
            self.block_owner.insert(bid, ak);
        }
    }

    fn commit_prefix_dsa_only(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        let ak = self.pool.adapter_key_for_ring(seq.swa_ring_id);
        self.pool.commit_prefix(seq, full_tokens, &[]);
        for &bid in &seq.block_table {
            self.block_owner.insert(bid, ak);
        }
    }

    fn free_seq(&mut self, seq: SeqKvState) {
        self.pool.free_seq(seq);
    }

    fn set_batch_lora_scales(&mut self, row_lora_scales: &[f32]) {
        self.cur_row_scales.clear();
        self.cur_row_scales.extend_from_slice(row_lora_scales);
    }

    fn draft_tokens(
        &mut self,
        anchor_tok: i32,
        _anchor_pos: usize,
        _seq: &SeqKvState,
        max_draft: usize,
        _sampling: &SamplingParams,
        _rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        if max_draft == 0 {
            return Ok(Vec::new());
        }
        Ok(vec![DraftCandidate {
            token_id: ((anchor_tok + 1) % (DST_VOCAB as i32 - 1)).max(1),
            q_dist: Vec::new(),
        }])
    }

    fn finish_spec_verify(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        _accepted_row: usize,
        _all_swa_slots: &[usize],
        _rollback_from: usize,
    ) -> Result<(), String> {
        self.pool.rollback_seq(seq, new_len);
        Ok(())
    }

    fn step_batch(
        &mut self,
        _tokens: &[i32],
        _positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        _phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        if self.cur_row_scales.len() != tok_histories.len() {
            self.scale_mismatches += 1;
        }
        let mut saw_zero = false;
        let mut saw_nonzero = false;
        for (bi, st) in seq_states.iter().enumerate() {
            let sc = self.cur_row_scales.get(bi).copied().unwrap_or(-1.0);
            if sc == 0.0 {
                saw_zero = true;
            } else if sc > 0.0 {
                saw_nonzero = true;
            }
            let ak = self.pool.adapter_key_for_ring(st.swa_ring_id);
            if (sc == 0.0) != (ak == 0) {
                self.scale_mismatches += 1;
            }
            for &bid in &st.block_table {
                if let Some(&owner) = self.block_owner.get(&bid) {
                    if owner != ak {
                        self.bleed_violations += 1;
                    }
                }
            }
        }
        if saw_zero && saw_nonzero {
            self.mixed_batch_steps += 1;
        }

        let mut logits = vec![-10.0f32; logit_rows.len() * DST_VOCAB];
        for (out_i, &bi) in logit_rows.iter().enumerate() {
            let sc = self.cur_row_scales.get(bi).copied().unwrap_or(0.0);
            let exp_tok = Self::expected_token(tok_histories[bi], sc);
            logits[out_i * DST_VOCAB + exp_tok as usize] = 10.0;
        }
        Ok(logits)
    }
}

struct LoraReqTrack {
    rx: Receiver<StepDelta>,
    prompt: Vec<i32>,
    generated: Vec<i32>,
    lora_scale: f32,
    max_tokens: usize,
    finished: Option<FinishReason>,
    cancelled: bool,
}

fn run_zero_bleed_seed(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "lora_radix_zero_bleed_dst";
    let mut rng = SimRng::new(seed ^ 0x4C4F_5241_5A42_0001);
    let mut checks = 0u64;
    let mut digest = 0u64;

    let adapter_hash = 0xA1B2_C3D4_E5F6_0708u64 ^ (seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let k_full = adapter_cache_key(adapter_hash, 1.0);
    let k_half = adapter_cache_key(adapter_hash, 0.5);
    let profiles: [(f32, u64); 3] = [(0.0, 0), (1.0, k_full), (0.5, k_half)];

    let mut sched = Scheduler::new(
        LoraZeroBleedRunner::new(),
        SchedulerConfig {
            max_slots: DST_MAX_RINGS,
            max_batch_tokens: 32,
            prefill_chunk_size: 16,
            interactive_batch_prefill_cap: 16,
            max_pending: 8,
            ..Default::default()
        },
        Arc::new(EngineMetrics::default()),
    );

    let shared_prefix_a: Vec<i32> = (0..(KV_BLOCK_SIZE * 2 + 1)).map(|i| (i % 11) as i32 + 1).collect();
    let shared_prefix_b: Vec<i32> = (0..KV_BLOCK_SIZE).map(|i| (i % 9) as i32 + 5).collect();

    let mut next_req_id = 1u64;
    let mut tracks: Vec<LoraReqTrack> = Vec::new();
    let total_steps = ticks.clamp(60, 200);

    for step in 0..total_steps {
        let scripted_profile = match step {
            0 => Some((0usize, 0usize)),
            1 => Some((1usize, 0usize)),
            2 => Some((2usize, 0usize)),
            8 => Some((0usize, 0usize)),
            9 => Some((1usize, 0usize)),
            10 => Some((2usize, 0usize)),
            _ => None,
        };
        let do_submit = scripted_profile.is_some()
            || (step > 12
                && step < total_steps.saturating_sub(24)
                && tracks.len() < 16
                && rng.chance(1, 3));
        if do_submit {
            let (prof_idx, prompt_mode) = match scripted_profile {
                Some(p) => p,
                None => (rng.next_usize(3), rng.next_usize(3)),
            };
            let (lora_scale, adapter_key) = profiles[prof_idx];
            let mut prompt = match prompt_mode {
                0 => shared_prefix_a.clone(),
                1 => {
                    let mut p = shared_prefix_a.clone();
                    p.push(15 + rng.range_i32(0, 5));
                    p
                }
                _ => {
                    let mut p = shared_prefix_b.clone();
                    p.extend_from_slice(&[2, 3, 4]);
                    p
                }
            };
            if prompt.is_empty() {
                prompt.push(1);
            }
            let max_tokens = if step < 12 { 6 } else { rng.range_usize(3, 10) };
            let priority = if scripted_profile.is_some() || rng.chance(2, 3) {
                Priority::Interactive
            } else {
                Priority::Batch
            };
            let (tx, rx) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
            let req_id = next_req_id;
            let res = sched.submit_with_options(
                RequestSubmission {
                    req_id,
                    priority,
                    prompt_tokens: prompt.clone(),
                    sampling: SamplingParams {
                        max_tokens,
                        stop_tokens: vec![DST_EOS],
                        ..Default::default()
                    },
                    tx,
                },
                RequestOptions {
                    adapter: RequestAdapter::new(lora_scale, adapter_key),
                    think_budget_tokens: None,
                },
            );
            if res.is_ok() {
                next_req_id += 1;
                tracks.push(LoraReqTrack {
                    rx,
                    prompt,
                    generated: Vec::new(),
                    lora_scale,
                    max_tokens,
                    finished: None,
                    cancelled: false,
                });
            }
        }

        if step > 16 && step % 23 == 0 {
            if let Some(idx) = tracks
                .iter()
                .position(|t| t.finished.is_none() && !t.cancelled && !t.generated.is_empty())
            {
                let _ = sched.cancel_request((idx + 1) as u64);
                tracks[idx].cancelled = true;
            }
        }

        if sched.has_work() {
            let _ = sched
                .step()
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, step, "sched_step", e))?;
        }

        for (ti, tr) in tracks.iter_mut().enumerate() {
            for delta in tr.rx.try_iter() {
                if let Some(tok) = delta.token_id() {
                    let mut hist = tr.prompt.clone();
                    hist.extend_from_slice(&tr.generated);
                    let exp = LoraZeroBleedRunner::expected_token(&hist, tr.lora_scale);
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        step,
                        tok == exp,
                        "mixed-adapter request emits exact token for its own lora_scale with zero cross-row bleed",
                        || {
                            format!(
                                "req={ti} scale={} got={tok} exp={exp}",
                                tr.lora_scale
                            )
                        },
                    )?;
                    tr.generated.push(tok);
                    fold_trace(&mut digest, (tok as u64) ^ (tr.lora_scale.to_bits() as u64));
                }
                if let Some(fr) = delta.finish_reason() {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        step,
                        tr.finished.is_none() && tr.generated.len() <= tr.max_tokens,
                        "request finishes once within max_tokens",
                        || format!("req={ti} fr={fr:?}"),
                    )?;
                    tr.finished = Some(fr);
                }
            }
        }

        let pool = &sched.runner.pool;
        pool.check_invariants()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, step, "pool_inv", e))?;
        let conserved =
            pool.free_dsa_blocks() + pool.active_dsa_blocks() + pool.cached_idle_dsa_blocks();
        check_invariant(
            SUITE,
            scenario,
            seed,
            step,
            conserved == DST_MAX_BLOCKS
                && sched.runner.bleed_violations == 0
                && sched.runner.scale_mismatches == 0,
            "zero cross-adapter KV bleed, zero scale mismatches, and exact block conservation",
            || {
                format!(
                    "conserved={conserved} bleed={} scale_err={}",
                    sched.runner.bleed_violations, sched.runner.scale_mismatches
                )
            },
        )?;
        checks += 1;
    }

    let mut drain_guard = 0u64;
    while sched.has_work() && drain_guard < 256 {
        let _ = sched
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, total_steps + drain_guard, "drain", e))?;
        for tr in &mut tracks {
            for delta in tr.rx.try_iter() {
                if let Some(tok) = delta.token_id() {
                    tr.generated.push(tok);
                    fold_trace(&mut digest, tok as u64);
                }
                if let Some(fr) = delta.finish_reason() {
                    tr.finished = Some(fr);
                }
            }
        }
        drain_guard += 1;
    }

    let pool = &sched.runner.pool;
    pool.check_invariants()
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, total_steps + drain_guard, "final_pool", e))?;
    let hits_0 = sched.runner.hits_by_adapter.get(&0).copied().unwrap_or(0);
    let hits_full = sched.runner.hits_by_adapter.get(&k_full).copied().unwrap_or(0);
    let hits_half = sched.runner.hits_by_adapter.get(&k_half).copied().unwrap_or(0);
    let all_done = tracks.iter().all(|t| t.cancelled || t.finished.is_some());
    check_invariant(
        SUITE,
        scenario,
        seed,
        total_steps + drain_guard,
        !sched.has_work()
            && pool.active_dsa_blocks() == 0
            && pool.free_swa_rings() == DST_MAX_RINGS
            && sched.runner.bleed_violations == 0
            && sched.runner.scale_mismatches == 0
            && sched.runner.mixed_batch_steps > 0
            && hits_0 > 0
            && hits_full > 0
            && hits_half > 0
            && all_done,
        "128-seed LoRA DST proved zero bleed, mixed-batch isolation, same-adapter hits for all 3 adapters, and zero KV leaks",
        || {
            format!(
                "bleed={} scale_err={} mixed={} hits=({hits_0},{hits_full},{hits_half}) act={} rings={}",
                sched.runner.bleed_violations,
                sched.runner.scale_mismatches,
                sched.runner.mixed_batch_steps,
                pool.active_dsa_blocks(),
                pool.free_swa_rings()
            )
        },
    )?;
    checks += 1;

    Ok((checks, digest))
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let bmc = run_bmc_lora()?;
    report.checks_passed += bmc.checks_passed;

    let ticks = cfg.ticks;
    let per_seed = run_seeds_parallel(&cfg.seeds, sim_threads(), |_idx, seed| {
        run_zero_bleed_seed(seed, ticks)
    })?;

    for &(c, _) in &per_seed {
        report.seeds_run += 1;
        report.ticks_total += ticks;
        report.checks_passed += c;
    }

    if let Some((&seed0, &(_, exp_digest))) = cfg.seeds.first().zip(per_seed.first()) {
        let (_, replay) = run_zero_bleed_seed(seed0, ticks)?;
        check_invariant(
            SUITE,
            "deterministic_replay",
            seed0,
            0,
            replay == exp_digest,
            "lora_dst deterministic replay digest matches bit-exact",
            || format!("replay=0x{replay:016x} exp=0x{exp_digest:016x}"),
        )?;
        report.checks_passed += 1;
    }

    Ok(report)
}
