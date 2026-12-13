mod http_memory;
mod tcp_smoke;
mod tokenizer_tools;

use crate::harness::{
    check_invariant, run_seeds_parallel, sim_threads, SimConfig, SimFailure, SimReport,
};

pub(super) const SUITE: &str = "protocol_dst";

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let mut first_http_mem_hash: Option<(u64, u64)> = None;
    let heavy_len = cfg.heavy_seeds().len();

    let per_seed = run_seeds_parallel(&cfg.seeds, sim_threads(), |idx, seed| {
        let is_heavy = idx < heavy_len;
        let run_const = idx == 0;
        let mut checks = 0u64;
        checks += tokenizer_tools::run_sha256_dst(seed, run_const)?;
        checks += tokenizer_tools::run_json_and_canonical_fuzz(seed)?;
        checks += tokenizer_tools::run_strata_zstd_gguf_dst(seed, is_heavy, run_const)?;
        checks += tokenizer_tools::run_tokenizer_and_chat_parser_dst(seed, run_const)?;
        checks += tokenizer_tools::run_glm4_dialect_and_hf_tokenizer_dst(seed, run_const)?;
        checks += tcp_smoke::run_wave11_hermes_prefix_and_http_guards_dst(seed, run_const)?;
        checks += tcp_smoke::run_tool_tag_holdback_sse_dst(seed, run_const)?;
        checks +=
            tcp_smoke::run_hermes_polish_ordered_tool_args_and_think_guard_dst(seed, run_const)?;
        checks += tcp_smoke::run_qwen_qtok_and_holdback_dst(seed, run_const)?;
        checks += tcp_smoke::run_wave12_serve_steal_list_dst(seed, run_const)?;
        checks +=
            tcp_smoke::run_wave14_token_id_tools_respell_reorder_and_http_dst(seed, run_const)?;
        checks += tokenizer_tools::run_dsv41_server_runner_invariants(seed, is_heavy)?;
        checks += http_memory::run_http_framing_chunk_split_dst(seed)?;
        let (hm_checks, hm_hash) = http_memory::run_http_in_memory_dst(seed, is_heavy)?;
        checks += hm_checks;
        checks += tcp_smoke::run_atomic_phase_telemetry_and_prometheus_dst(seed, run_const)?;
        if idx < 16 || is_heavy {
            let cap = (idx % 8) + 1;
            checks += tcp_smoke::run_bounded_actor_burst_dst(seed, cap)?;
        }
        if idx == 0 {
            checks += tcp_smoke::run_mock_server_e2e_dst(seed)?;
        }
        if is_heavy {
            checks += tcp_smoke::run_server_saturation_and_roofline_metrics_dst(seed)?;
        }
        Ok((seed, checks, hm_hash))
    })?;

    for (seed, checks, hm_hash) in per_seed {
        if first_http_mem_hash.is_none() {
            first_http_mem_hash = Some((seed, hm_hash));
        }
        report.seeds_run += 1;
        report.ticks_total += 64;
        report.checks_passed += checks;
    }

    if let Some((seed, exp_hash)) = first_http_mem_hash {
        let (_, replay_hash) = http_memory::run_http_in_memory_dst(seed, false)?;
        check_invariant(
            SUITE,
            "http_in_memory_deterministic_replay",
            seed,
            0,
            replay_hash == exp_hash,
            "identical seed produces bit-identical in-memory HTTP/SSE wire output",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }

    Ok(report)
}
