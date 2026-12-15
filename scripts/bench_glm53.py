#!/usr/bin/env python3
"""Unified live HTTP benchmark & qualification harness for GLM-5.3 (EXLR8 / EXL3 / GGUF) on tiberius.

Zero external dependencies (Python 3.12+ stdlib only). Reuses scripts/bench_common.py for:
  - GPU idle preflight (util < 5%, VRAM < 50 MiB, 0 compute apps)
  - Hard 2s MemWatch (VRAM <= 21,504 MiB, SysRAM <= 145.0 GiB)
  - 6-gate HTTP qualification (load, chat, reasoning, XML tool round-trip, Anthropic SSE,
    4K/32K/128K needles, radix prefix cache, greedy repeatability)
  - Optane media (<78C, 5/5 ok), DDR4 DIMM (<80C), NUMA Zone-B spill (0.0 GiB),
    and per-track Optane read bandwidth caps (13.8 / 11.5 / 8.0 GB/s)
  - Interleaved Control -> Candidate -> Control A/B evaluation & FRONTIER.jsonl export
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from bench_common import (  # noqa: E402
    PROMPTS,
    RAM_CAP_GIB,
    VRAM_CAP_MIB,
    MemWatch,
    OpenAIClient,
    apply_final_health_checks,
    build_needle_document,
    capture_oracle,
    check_gpu_idle,
    evaluate_ab,
    export_to_frontier,
    graceful_stop_process,
    hardware_snapshot,
    log,
    looping,
    metrics_delta,
    read_numa_maps,
    resolve_launch_config,
    run_gates,
    scrape_metrics,
    show_ledger,
)

REPO_ROOT = SCRIPTS_DIR.parent
DEFAULT_LEDGER = Path("/tmp/tiberius_glm53_ledger.jsonl")
DEFAULT_FRONTIER = REPO_ROOT / "FRONTIER.jsonl"
DEFAULT_CONFIG_FILES = (
    "configs/glm53-exlr8-bit332.json",
    "configs/glm53-exlr8-up1.json",
    "configs/glm53-exlr8-hxh.json",
    "configs/glm53-exl3-mixedk.json",
)


def infer_default_track(
    cfg_name: str,
    cmd: list[str],
    env: dict[str, str],
    explicit: str | None = None,
) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    env_track = (env.get("TI_GLM53_TRACK") or "").strip()
    if env_track:
        return env_track
    for idx, arg in enumerate(cmd):
        if arg == "--glm53-track" and idx + 1 < len(cmd) and cmd[idx + 1].strip():
            return cmd[idx + 1].strip()
    joined = (cfg_name + " " + " ".join(cmd)).lower()
    if "glm53-flash" in joined or "glm-5.3-flash" in joined:
        return "glm53-flash-iq4xs" if "iq4" in joined else "glm53-flash-iq3s"
    if "mixedk" in joined or "mixed-k" in joined or "--glm53-exl3" in joined:
        return "glm53-exl3-mixedk"
    if "hxh" in joined:
        return "glm53-exlr8-hxh"
    if any(tok in joined for tok in ("up1", "bit387", "qh387", "bit400")):
        return "glm53-exlr8-up1"
    if "exlr8" in joined or "--glm53-exlr8" in joined:
        return "glm53-exlr8-bit332"
    return "glm53-iq2xxs"


def apply_glm53_track_caps(
    res: dict[str, Any],
    flags: list[str],
    track: str,
) -> None:
    import frontier  # noqa: E402

    spec = frontier.TRACKS.get(track) or {}
    opt_cap = spec.get("optane_read_max_gb_s")
    opt_read = (res.get("metrics") or {}).get("optane_read_gb_s")
    if isinstance(opt_cap, (int, float)) and isinstance(opt_read, (int, float)):
        if float(opt_read) > float(opt_cap):
            flags.append(f"OPTANE_BW_CAP_EXCEEDED:{opt_read}>{opt_cap}")
    zb_cap = spec.get("zone_b_spill_max_gib")
    zb_val = (res.get("metrics") or {}).get("zone_b_spill_gib")
    if isinstance(zb_cap, (int, float)) and isinstance(zb_val, (int, float)):
        if float(zb_val) > float(zb_cap):
            flags.append(f"ZONE_B_SPILL_EXCEEDED:{zb_val}>{zb_cap}")


def _find_reusable_needle_prefill(
    gates: dict[str, Any] | None,
    plen: int,
    reuse_min_len: int | None,
) -> tuple[float, float] | None:
    if reuse_min_len is None or plen < reuse_min_len or not isinstance(gates, dict):
        return None
    needles = gates.get("needles")
    cand: dict[str, Any] | None = None
    if isinstance(needles, dict):
        entry = needles.get(str(plen)) or needles.get(plen)
        if isinstance(entry, dict):
            cand = entry
    elif isinstance(needles, list):
        for entry in needles:
            if isinstance(entry, dict) and int(entry.get("target_tokens") or 0) == plen:
                cand = entry
                break
    if cand is None or not cand.get("ok"):
        return None
    if int(cand.get("cached_tokens") or 0) > 0:
        return None
    pt = cand.get("prompt_tokens")
    ttft_s = cand.get("ttft_s")
    if not isinstance(pt, (int, float)) or not isinstance(ttft_s, (int, float)):
        return None
    if float(pt) < 0.85 * float(plen) or float(ttft_s) <= 0.0:
        return None
    pf_tps = cand.get("prefill_tps")
    tps_val = float(pf_tps) if isinstance(pf_tps, (int, float)) and float(pf_tps) > 0.0 else float(pt) / float(ttft_s)
    return round(tps_val, 1), round(float(ttft_s), 3)


def run_benchmark(
    cfg: dict[str, Any],
    server_pid: int | None = None,
    managed_proc: subprocess.Popen[Any] | None = None,
    startup_s: float | None = None,
) -> dict[str, Any]:
    base_url = cfg.get("base_url", "http://127.0.0.1:8080")
    model = cfg.get("model", "glm-5.3")
    api_key = cfg.get("api_key")
    client = OpenAIClient(base_url, model, api_key=api_key, timeout=float(cfg.get("timeout", 900.0)))
    reps = int(cfg.get("reps", 6))
    concurrencies = [int(c) for c in cfg.get("concurrencies", [4])]
    max_toks = int(cfg.get("max_decode_tokens", 128))
    temp = float(cfg.get("temperature", 0.6))
    prefill_lens = [int(n) for n in cfg.get("prefill_lengths", [4096, 32000])]
    needle_contexts = [int(n) for n in cfg.get("needle_contexts", [4096, 32000, 128000])]
    sustained = bool(cfg.get("sustained_30s", True))
    vram_cap = float(cfg.get("vram_cap_mib", VRAM_CAP_MIB))
    ram_cap = float(cfg.get("ram_cap_gib", RAM_CAP_GIB))
    track = infer_default_track(
        str(cfg.get("name", "unnamed")),
        list(cfg.get("launch_cmd") or []),
        dict(cfg.get("env") or {}),
        explicit=cfg.get("track"),
    )

    res: dict[str, Any] = {
        "name": cfg.get("name", "unnamed"),
        "track": track,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "base_url": base_url,
        "model": model,
        "startup_s": round(startup_s, 2) if startup_s is not None else None,
        "hw_start": hardware_snapshot(server_pid),
        "flags": [],
        "ok": True,
    }
    flags: list[str] = res["flags"]

    aborted = False

    def on_trip() -> None:
        nonlocal aborted
        aborted = True
        log("WATCHDOG TRIPPED! Stopping managed server...")
        graceful_stop_process(managed_proc)

    watch = MemWatch(server_pid, on_trip, vram_cap_mib=vram_cap, ram_cap_gib=ram_cap)
    watch.start()
    metrics_before = scrape_metrics(base_url)
    numa_start = read_numa_maps(server_pid)
    t_bench_start = time.monotonic()

    try:
        if cfg.get("run_gates", True):
            log("Running 6-gate GLM-5.3 qualification...")
            gates, gflags = run_gates(
                client,
                needle_contexts=needle_contexts,
                run_anthropic=bool(cfg.get("run_anthropic", True)),
                skip_greedy=bool(cfg.get("skip_greedy", False)),
                run_radix=bool(cfg.get("run_radix", True)),
                profile="qwen4",
            )
            res["gates"] = gates
            flags.extend(gflags)
            if "GATE_LOAD_FAIL" in gflags:
                res["ok"] = False
                return res

        log("Warmup request...")
        _ = client.chat_stream(
            [{"role": "user", "content": "Say ready in one word."}],
            max_tokens=16,
            temperature=0.0,
            enable_thinking=False,
        )

        log(f"Running c=1 decode x {reps} reps (max_tokens={max_toks}, T={temp})...")
        c1_tps: list[float] = []
        c1_ttft_ms: list[float] = []
        c1_runs: list[dict[str, Any]] = []
        for idx in range(reps):
            if aborted:
                break
            r = client.chat_stream(
                [{"role": "user", "content": PROMPTS[idx % len(PROMPTS)]}],
                max_tokens=max_toks,
                temperature=temp,
                seed=100 + idx,
                enable_thinking=False,
                ignore_eos=True,
            )
            if looping(r["text"]):
                flags.append("LOOP")
            if r["decode_tps"] is not None:
                c1_tps.append(r["decode_tps"])
            c1_ttft_ms.append(r["ttft"] * 1000.0)
            c1_runs.append(
                {
                    "rep": idx,
                    "ttft_ms": round(r["ttft"] * 1000.0, 1),
                    "decode_tps": round(r["decode_tps"], 2) if r["decode_tps"] is not None else None,
                    "ct": r["completion_tokens"],
                    "pt": r["prompt_tokens"],
                    "finish": r["finish_reason"],
                }
            )
        res["c1_runs"] = c1_runs
        if c1_tps:
            res["c1_decode"] = round(statistics.median(c1_tps), 2)
            res["c1_decode_p10"] = round(sorted(c1_tps)[0], 2)
            res["c1_decode_max"] = round(max(c1_tps), 2)
        if c1_ttft_ms:
            res["ttft_short_ms"] = round(statistics.median(c1_ttft_ms), 1)

        if sustained and not aborted:
            log("Running 30s sustained decode check...")
            t_s = time.monotonic()
            s_toks = 0
            s_reqs = 0
            while time.monotonic() - t_s < 30.0 and not aborted:
                r = client.chat_stream(
                    [{"role": "user", "content": PROMPTS[s_reqs % len(PROMPTS)]}],
                    max_tokens=max_toks,
                    temperature=temp,
                    seed=300 + s_reqs,
                    enable_thinking=False,
                    ignore_eos=True,
                )
                s_toks += int(r["completion_tokens"] or 0)
                s_reqs += 1
            s_wall = max(time.monotonic() - t_s, 1e-6)
            res["sustained_30s"] = {
                "wall_s": round(s_wall, 2),
                "reqs": s_reqs,
                "tokens": s_toks,
                "agg_tps": round(s_toks / s_wall, 2),
            }

        for conc in concurrencies:
            if aborted or conc <= 1:
                continue
            log(f"Running c={conc} concurrent sweep...")
            t_c0 = time.monotonic()
            results: list[dict[str, Any]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
                futs = [
                    ex.submit(
                        client.chat_stream,
                        [{"role": "user", "content": PROMPTS[j % len(PROMPTS)]}],
                        max_toks,
                        temp,
                        500 + j,
                        None,
                        None,
                        False,
                        True,
                    )
                    for j in range(conc)
                ]
                for fut in concurrent.futures.as_completed(futs):
                    try:
                        results.append(fut.result())
                    except Exception as exc:
                        flags.append("REQ_FAIL")
                        results.append({"error": repr(exc)})
            c_wall = max(time.monotonic() - t_c0, 1e-6)
            ok_rs = [r for r in results if "error" not in r]
            tot_toks = sum(int(r.get("completion_tokens") or 0) for r in ok_rs)
            ttfts = sorted(float(r["ttft"]) * 1000.0 for r in ok_rs)
            res[f"c{conc}_aggregate"] = round(tot_toks / c_wall, 2)
            res[f"c{conc}_wall_s"] = round(c_wall, 2)
            if ttfts:
                res[f"c{conc}_ttft_ms"] = round(statistics.median(ttfts), 1)
                res[f"c{conc}_ttft_p95_ms"] = round(ttfts[min(len(ttfts) - 1, int(len(ttfts) * 0.95))], 1)

        reuse_min_raw = cfg.get("reuse_needle_prefill_min_len")
        reuse_min_len = int(reuse_min_raw) if reuse_min_raw is not None else None
        for plen in prefill_lens:
            if aborted:
                break
            reused = _find_reusable_needle_prefill(res.get("gates"), plen, reuse_min_len)
            if reused is not None:
                pf_tps, ttft_s = reused
                log(
                    f"Reusing cold needle prefill for ~{plen} tokens "
                    f"(prefill_tps={pf_tps}, ttft_s={ttft_s})..."
                )
                res[f"prefill_{plen}"] = pf_tps
                res[f"prefill_{plen}_ttft_s"] = ttft_s
                res[f"prefill_{plen}_from_needle"] = True
                continue
            log(f"Running prefill benchmark at ~{plen} tokens...")
            doc, _ = build_needle_document(plen, seed=700 + plen, needles=1)
            r_pf = client.chat_stream(
                [{"role": "user", "content": doc}],
                max_tokens=16,
                temperature=0.0,
                enable_thinking=False,
            )
            pt = r_pf.get("prompt_tokens") or plen
            ttft = max(float(r_pf["ttft"]), 1e-6)
            res[f"prefill_{plen}"] = round(pt / ttft, 1)
            res[f"prefill_{plen}_ttft_s"] = round(ttft, 3)

    except Exception as exc:
        res["error"] = repr(exc)
        flags.append(f"ERROR:{type(exc).__name__}")
        res["ok"] = False
    finally:
        bench_elapsed_s = max(time.monotonic() - t_bench_start, 1e-6)
        metrics_after = scrape_metrics(base_url)
        numa_end = read_numa_maps(server_pid)
        watch.stop_ev.set()
        watch.join(timeout=5.0)
        res["metrics"] = metrics_delta(
            metrics_before,
            metrics_after,
            elapsed_s=bench_elapsed_s,
            numa_start=numa_start,
            numa_end=numa_end,
        )
        res["peak_vram_mib"] = round(watch.peak_vram_mib, 1)
        res["peak_rss_gib"] = round(watch.peak_rss_gib, 2)
        res["peak_anon_gib"] = round(watch.peak_anon_gib, 2)
        res["peak_sys_ram_gib"] = round(watch.peak_used_ram_gib, 2)
        if watch.tripped_reason:
            flags.append(f"MEM_CAP:{watch.tripped_reason}")
        res["hw_end"] = hardware_snapshot(server_pid)
        apply_glm53_track_caps(res, flags, track)
        apply_final_health_checks(
            res,
            flags,
            res["hw_end"],
            vram_cap_mib=vram_cap,
            ram_cap_gib=ram_cap,
            allow_missing_thermals=bool(cfg.get("allow_missing_thermals", False)),
        )
        if any(f.startswith(("OPTANE_BW_CAP_EXCEEDED", "ZONE_B_SPILL_EXCEEDED")) for f in res["flags"]):
            res["ok"] = False

    return res


def cmd_run(args: argparse.Namespace) -> int:
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.name:
        cfg["name"] = args.name
    if args.track:
        cfg["track"] = args.track
    if args.skip_gates:
        cfg["run_gates"] = False
    if args.skip_greedy:
        cfg["skip_greedy"] = True
    if args.no_sustained:
        cfg["sustained_30s"] = False
    if args.reuse_needle_prefill_min_len is not None:
        cfg["reuse_needle_prefill_min_len"] = args.reuse_needle_prefill_min_len

    cmd, env = resolve_launch_config(cfg, repo_root=REPO_ROOT)
    if not cmd:
        print("Config missing launch_cmd", file=sys.stderr)
        return 2

    if not args.skip_idle_check:
        idle, reason = check_gpu_idle()
        if not idle:
            print(f"GPU not idle: {reason}", file=sys.stderr)
            return 2

    log_path = Path(cfg.get("log_path", f"/tmp/ti_{cfg.get('name', 'glm53')}.log"))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log(f"Launching: {' '.join(cmd)} (log -> {log_path})")
    t_launch = time.monotonic()
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        try:
            client = OpenAIClient(cfg.get("base_url", "http://127.0.0.1:8080"), cfg.get("model", "glm-5.3"))
            deadline = time.monotonic() + float(cfg.get("startup_timeout_s", 600.0))
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited early with rc={proc.returncode} (see {log_path})")
                if client.health():
                    break
                time.sleep(1.0)
            else:
                raise TimeoutError(f"server did not become healthy within startup timeout (see {log_path})")
            startup_s = time.monotonic() - t_launch
            log(f"Server healthy in {startup_s:.1f}s (pid={proc.pid})")
            res = run_benchmark(cfg, server_pid=proc.pid, managed_proc=proc, startup_s=startup_s)
        finally:
            graceful_stop_process(proc)

    ledger = Path(args.ledger)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=2))

    if args.export_frontier:
        track = infer_default_track(res["name"], cmd, env, explicit=args.track or cfg.get("track"))
        export_to_frontier(
            res=res,
            frontier_path=Path(args.frontier),
            track=track,
            commit=args.commit,
            status=args.status,
            notes=args.notes,
            render_md=args.render,
        )
    return 0 if res.get("ok") else 1


def cmd_live(args: argparse.Namespace) -> int:
    cfg = {
        "name": args.name,
        "track": args.track or "glm53-exlr8-bit332",
        "base_url": args.base_url,
        "model": args.model,
        "reps": args.reps,
        "concurrencies": [int(x) for x in args.concurrencies.split(",") if x.strip()],
        "max_decode_tokens": args.max_decode_tokens,
        "temperature": args.temperature,
        "prefill_lengths": [int(x) for x in args.prefill_lengths.split(",") if x.strip()],
        "needle_contexts": [int(x) for x in args.needle_contexts.split(",") if x.strip()],
        "sustained_30s": not args.no_sustained,
        "run_gates": not args.skip_gates,
        "run_anthropic": not args.skip_anthropic,
        "run_radix": not args.skip_radix,
        "skip_greedy": args.skip_greedy,
        "reuse_needle_prefill_min_len": args.reuse_needle_prefill_min_len,
    }
    res = run_benchmark(cfg, server_pid=args.pid)
    ledger = Path(args.ledger)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


def cmd_ab(args: argparse.Namespace) -> int:
    out = evaluate_ab(
        ledger_path=Path(args.ledger),
        ctl_a=args.ctl_a,
        cand=args.cand,
        ctl_b=args.ctl_b,
        metric=args.metric,
        max_regress_pct=args.max_regress_pct,
        track=args.track,
    )
    print(json.dumps(out, indent=2))
    return 0 if out["accepted"] else 1


def _self_test() -> int:
    import frontier  # noqa: E402

    for rel in DEFAULT_CONFIG_FILES:
        p = REPO_ROOT / rel
        assert p.is_file(), f"missing GLM-5.3 config {rel}"
        raw = p.read_text(encoding="utf-8")
        assert ("/" + "nix" + "/store/") not in raw, f"hardcoded store path in {rel}"
        cfg = json.loads(raw)
        assert cfg["track"] in frontier.TRACKS, f"unregistered track {cfg['track']!r} in {rel}"
        cmd, env = resolve_launch_config(cfg, environ={"TI_SERVER_BIN": "/opt/bin/ti-server", "PATH": ""}, repo_root=REPO_ROOT)
        assert cmd and cmd[0] == "/opt/bin/ti-server", (rel, cmd)
        inferred = infer_default_track(cfg["name"], cmd, env)
        assert inferred == cfg["track"], (rel, inferred, cfg["track"])
        assert cfg["needle_contexts"] == [4096, 32000, 128000], (rel, cfg["needle_contexts"])

    assert infer_default_track("glm53-exlr8-qh387", ["ti-server", "--glm53-exlr8", "exlr8-manifest-qh387.safetensors"], {}) == "glm53-exlr8-up1"
    assert infer_default_track("glm53-exlr8-qh322", ["ti-server", "--glm53-exlr8", "exlr8-manifest-qh322.safetensors"], {}) == "glm53-exlr8-bit332"
    assert infer_default_track("glm53-exlr8-hxh", ["ti-server", "--glm53-exlr8", "exlr8-manifest-tiberius-hxh.json"], {}) == "glm53-exlr8-hxh"
    assert infer_default_track("glm53-exl3-mixedk", ["ti-server", "--glm53-exl3", "/optane-pool/models/glm53-exl3-mixedk"], {}) == "glm53-exl3-mixedk"

    # Track Optane bandwidth & Zone-B spill watchdog tests
    r_ok: dict[str, Any] = {"metrics": {"optane_read_gb_s": 11.2, "zone_b_spill_gib": 0.0}}
    fl_ok: list[str] = []
    apply_glm53_track_caps(r_ok, fl_ok, "glm53-exlr8-bit332")
    assert fl_ok == [], fl_ok

    r_bw: dict[str, Any] = {"metrics": {"optane_read_gb_s": 12.1, "zone_b_spill_gib": 0.0}}
    fl_bw: list[str] = []
    apply_glm53_track_caps(r_bw, fl_bw, "glm53-exlr8-bit332")
    assert any(f.startswith("OPTANE_BW_CAP_EXCEEDED") for f in fl_bw), fl_bw

    r_up1: dict[str, Any] = {"metrics": {"optane_read_gb_s": 13.5, "zone_b_spill_gib": 0.0}}
    fl_up1: list[str] = []
    apply_glm53_track_caps(r_up1, fl_up1, "glm53-exlr8-up1")
    assert fl_up1 == [], fl_up1

    r_zb: dict[str, Any] = {"metrics": {"optane_read_gb_s": 7.5, "zone_b_spill_gib": 0.125}}
    fl_zb: list[str] = []
    apply_glm53_track_caps(r_zb, fl_zb, "glm53-exl3-mixedk")
    assert any(f.startswith("ZONE_B_SPILL_EXCEEDED") for f in fl_zb), fl_zb

    # Mock 6-gate HTTP check with 4K/32K/128K needles + tools + reasoning + Anthropic SSE + radix + greedy
    class _MockGlm53Client:
        def models(self) -> dict[str, Any]:
            return {"data": [{"id": "glm-5.3"}]}

        def anthropic_stream(self, prompt: str, max_tokens: int = 32) -> dict[str, Any]:
            return {
                "ok": True,
                "events": ["message_start", "content_block_delta", "message_stop"],
                "has_message_start": True,
                "has_message_stop": True,
                "text": "OK",
            }

        def chat_stream(
            self,
            messages: list[dict[str, Any]],
            max_tokens: int = 128,
            temperature: float = 0.6,
            seed: int | None = None,
            tools: list[dict[str, Any]] | None = None,
            extra: dict[str, Any] | None = None,
            enable_thinking: bool | None = None,
            ignore_eos: bool = False,
            timeout: float | None = None,
        ) -> dict[str, Any]:
            last = str(messages[-1].get("content") or "")
            base = {
                "ttft": 0.08,
                "decode_tps": 10.5,
                "completion_tokens": 24,
                "prompt_tokens": max(32, len(last.split())),
                "cached_tokens": 0,
                "sse_chunks": 24,
                "wall": 2.2,
                "t0": 0.0,
                "t_end": 2.2,
                "finish_reason": "stop",
                "content": "",
                "reasoning": "",
                "text": "",
                "tool_calls": [],
                "timings": None,
            }
            if "HELLO" in last:
                base.update(content="HELLO", text="HELLO")
            elif "27 * 43" in last:
                base.update(reasoning="27 * 43 = 1161", content="1161", text="27 * 43 = 11611161")
            elif tools is not None and len(messages) == 1:
                base.update(
                    finish_reason="tool_calls",
                    tool_calls=[
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "lookup_secret", "arguments": '{"key":"alpha"}'},
                        }
                    ],
                )
            elif tools is not None:
                base.update(content="TIBERIUS-7741", text="TIBERIUS-7741")
            elif "List every secret code number" in last:
                import re

                codes = re.findall(r"The secret code number \d+ is ([A-Z0-9]{8})", last)
                ans = " ".join(codes)
                base.update(content=ans, text=ans)
            elif "Summarize in 1 sentence." in last:
                base.update(cached_tokens=1024, content="Concise summary.", text="Concise summary.")
            elif last == PROMPTS[0]:
                base.update(content="class LRUCache: pass", text="class LRUCache: pass")
            else:
                base.update(content="ok", text="ok")
            return base

    gates, gflags = run_gates(
        _MockGlm53Client(),
        needle_contexts=[4096, 32000],
        run_anthropic=True,
        skip_greedy=False,
        run_radix=True,
        profile="qwen4",
    )
    assert gflags == [], (gates, gflags)
    assert gates["chat"]["ok"] and gates["reasoning"]["ok"] and gates["tools"]["ok"], gates
    assert gates["anthropic_sse"]["ok"] and gates["radix_cache"]["ok"] and gates["greedy_repeat"]["exact"], gates
    assert len(gates["needles"]) == 2 and all(n["ok"] for n in gates["needles"]), gates["needles"]

    # Opt-in cold-needle prefill reuse helper checks (default None = unchanged)
    mock_gates_reuse = {
        "needles": [
            {"target_tokens": 4096, "prompt_tokens": 3912, "ttft_s": 296.8, "prefill_tps": 13.2, "ok": True},
            {"target_tokens": 32000, "prompt_tokens": 30068, "ttft_s": 3238.3, "prefill_tps": 9.3, "ok": True},
        ]
    }
    assert _find_reusable_needle_prefill(mock_gates_reuse, 32000, None) is None
    assert _find_reusable_needle_prefill(mock_gates_reuse, 4096, 32000) is None
    assert _find_reusable_needle_prefill(mock_gates_reuse, 32000, 32000) == (9.3, 3238.3)
    assert (
        _find_reusable_needle_prefill(
            {"needles": [{"target_tokens": 32000, "prompt_tokens": 20000, "ttft_s": 100.0, "ok": True}]},
            32000,
            32000,
        )
        is None
    )
    assert (
        _find_reusable_needle_prefill(
            {"needles": [{"target_tokens": 32000, "prompt_tokens": 30068, "ttft_s": 3238.3, "ok": False}]},
            32000,
            32000,
        )
        is None
    )
    assert (
        _find_reusable_needle_prefill(
            {"needles": [{"target_tokens": 32000, "prompt_tokens": 30068, "ttft_s": 3238.3, "cached_tokens": 64, "ok": True}]},
            32000,
            32000,
        )
        is None
    )

    # Interleaved A/B + frontier export round-trip
    with tempfile.TemporaryDirectory(prefix="bench_glm53_test_") as td:
        tmp = Path(td)
        lp = tmp / "glm53_ledger.jsonl"
        rows = [
            {
                "name": "ctl-a",
                "track": "glm53-exlr8-bit332",
                "model": "glm-5.3",
                "ok": True,
                "c1_decode": 8.0,
                "c4_aggregate": 16.0,
                "prefill_4096": 260.0,
                "prefill_32000": 200.0,
                "ttft_short_ms": 420.0,
                "peak_vram_mib": 19200.0,
                "peak_sys_ram_gib": 124.0,
                "hw_end": {"optane_max_media_c": 66.0, "optane_all_ok": True, "ddr4_dimm_max_c": 65.0},
            },
            {
                "name": "cand-hxh",
                "track": "glm53-exlr8-hxh",
                "model": "glm-5.3",
                "ok": True,
                "c1_decode": 10.4,
                "c4_aggregate": 20.8,
                "prefill_4096": 280.0,
                "prefill_32000": 215.0,
                "ttft_short_ms": 380.0,
                "peak_vram_mib": 19400.0,
                "peak_sys_ram_gib": 125.0,
                "hw_end": {"optane_max_media_c": 67.0, "optane_all_ok": True, "ddr4_dimm_max_c": 66.0},
            },
            {
                "name": "ctl-b",
                "track": "glm53-exlr8-bit332",
                "model": "glm-5.3",
                "ok": True,
                "c1_decode": 8.1,
                "c4_aggregate": 16.1,
                "prefill_4096": 262.0,
                "prefill_32000": 201.0,
                "ttft_short_ms": 422.0,
                "peak_vram_mib": 19250.0,
                "peak_sys_ram_gib": 124.2,
                "hw_end": {"optane_max_media_c": 67.0, "optane_all_ok": True, "ddr4_dimm_max_c": 66.0},
            },
        ]
        lp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        ab = evaluate_ab(lp, "ctl-a", "cand-hxh", "ctl-b", metric="score", track="glm53-exlr8-hxh")
        assert ab["accepted"] is True and ab["candidate"] > ab["ctl_a"], ab
        assert show_ledger(lp) == 0

    print("bench_glm53 self-test PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="GLM-5.3 (EXLR8 / EXL3 / GGUF) HTTP benchmark & qualification harness")
    ap.add_argument("--self-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    p_run = sub.add_parser("run", help="Launch ti-server from config JSON, run 6-gate + perf sweep, record ledger")
    p_run.add_argument("--config", required=True)
    p_run.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    p_run.add_argument("--name", default=None)
    p_run.add_argument("--track", default=None)
    p_run.add_argument("--skip-idle-check", action="store_true")
    p_run.add_argument("--skip-gates", action="store_true")
    p_run.add_argument("--skip-greedy", action="store_true")
    p_run.add_argument("--no-sustained", action="store_true")
    p_run.add_argument("--reuse-needle-prefill-min-len", type=int, default=None)
    p_run.add_argument("--export-frontier", action="store_true")
    p_run.add_argument("--frontier", default=str(DEFAULT_FRONTIER))
    p_run.add_argument("--commit", default="HEAD")
    p_run.add_argument("--status", default="accepted")
    p_run.add_argument("--notes", default="")
    p_run.add_argument("--render", action="store_true")

    p_live = sub.add_parser("live", help="Benchmark an already-running ti-server GLM-5.3 endpoint")
    p_live.add_argument("--base-url", default="http://127.0.0.1:8080")
    p_live.add_argument("--model", default="glm-5.3")
    p_live.add_argument("--name", default="glm53-live")
    p_live.add_argument("--track", default=None)
    p_live.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    p_live.add_argument("--pid", type=int, default=None)
    p_live.add_argument("--reps", type=int, default=6)
    p_live.add_argument("--concurrencies", default="4")
    p_live.add_argument("--max-decode-tokens", type=int, default=128)
    p_live.add_argument("--temperature", type=float, default=0.6)
    p_live.add_argument("--prefill-lengths", default="4096,32000")
    p_live.add_argument("--needle-contexts", default="4096,32000,128000")
    p_live.add_argument("--no-sustained", action="store_true")
    p_live.add_argument("--skip-gates", action="store_true")
    p_live.add_argument("--skip-anthropic", action="store_true")
    p_live.add_argument("--skip-radix", action="store_true")
    p_live.add_argument("--skip-greedy", action="store_true")
    p_live.add_argument("--reuse-needle-prefill-min-len", type=int, default=None)

    p_ab = sub.add_parser("ab", help="Evaluate interleaved Control-A -> Candidate -> Control-B A/B trial")
    p_ab.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    p_ab.add_argument("--ctl-a", required=True)
    p_ab.add_argument("--cand", required=True)
    p_ab.add_argument("--ctl-b", required=True)
    p_ab.add_argument("--metric", default="score")
    p_ab.add_argument("--track", default=None)
    p_ab.add_argument("--max-regress-pct", type=float, default=3.0)

    p_show = sub.add_parser("show", help="Render tabular summary of a GLM-5.3 benchmark ledger")
    p_show.add_argument("--ledger", default=str(DEFAULT_LEDGER))

    p_ora = sub.add_parser("oracle", help="Capture deterministic greedy/chat oracle against a live GLM-5.3 server")
    p_ora.add_argument("--base-url", default="http://127.0.0.1:8080")
    p_ora.add_argument("--model", default="glm-5.3")
    p_ora.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    if args.cmd == "run":
        return cmd_run(args)
    if args.cmd == "live":
        return cmd_live(args)
    if args.cmd == "ab":
        return cmd_ab(args)
    if args.cmd == "show":
        return show_ledger(Path(args.ledger))
    if args.cmd == "oracle":
        return capture_oracle(args.base_url, Path(args.out), args.model)
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
